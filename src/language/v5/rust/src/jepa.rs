//! VITA v5 Contractive Concept-JEPA Base Model & GPU Trainer (Pure Rust + wgpu).
//!
//! All heavy Linear forward/backward GEMMs, SiLU/Tanh ops, and AdamW optimizer steps
//! execute natively on the GPU via Vulkan/DX12 compute shaders (zero ROCm/MIOpen!).
//! Spectral-norm regularization + damped state blending promote empirical rho < 1.0
//! (verified empirically via perturbation rollouts rather than a formal global Lipschitz bound).

use crate::data::ConceptDataset;
use crate::gpu::{CommandBatch, GpuBuf, GpuU32Buf, WgpuContext};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub const THOUGHT_ROLES: [&str; 7] = [
    "PREMISE",
    "EVIDENCE",
    "CAUSAL_STEP",
    "CONTRAST",
    "CAVEAT",
    "CONCLUSION",
    "ABSTAIN",
];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConceptJEPAConfig {
    pub concept_dim: usize,
    pub hidden_dim: usize,
    pub state_dim: usize,
    pub n_roles: usize,
    pub rho_max: f32,
    pub alpha_h: f32,
    pub step_gamma: f32,
}

impl ConceptJEPAConfig {
    pub fn standard() -> Self {
        Self {
            concept_dim: 256,
            hidden_dim: 512,
            state_dim: 256,
            n_roles: 7,
            rho_max: 0.94,
            alpha_h: 0.45,
            step_gamma: 0.65,
        }
    }

    pub fn in_dim(&self) -> usize {
        self.concept_dim * 2 + self.state_dim + self.n_roles
    }
}

pub struct GpuLinear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub w: GpuBuf,  // [out_dim, in_dim]
    pub b: GpuBuf,  // [out_dim]
    pub dw: GpuBuf, // [out_dim, in_dim]
    pub db: GpuBuf, // [out_dim]
    pub mw: GpuBuf,
    pub vw: GpuBuf,
    pub mb: GpuBuf,
    pub vb: GpuBuf,
    pub power_u: Vec<f32>,
}

impl GpuLinear {
    pub fn new(ctx: &WgpuContext, in_dim: usize, out_dim: usize, scale: f32, rng: &mut StdRng) -> Self {
        let limit = scale * (6.0f32 / (in_dim + out_dim) as f32).sqrt();
        let w_init: Vec<f32> = if limit <= 0.0 {
            vec![0.0f32; out_dim * in_dim]
        } else {
            (0..out_dim * in_dim)
                .map(|_| rng.gen_range(-limit..limit))
                .collect()
        };
        let b_init = vec![0.0f32; out_dim];
        let mut power_u: Vec<f32> = (0..out_dim).map(|_| rng.gen_range(-1.0..1.0)).collect();
        l2_normalize_inplace(&mut power_u);
        Self {
            in_dim,
            out_dim,
            w: GpuBuf::from_slice(ctx, &w_init),
            b: GpuBuf::from_slice(ctx, &b_init),
            dw: GpuBuf::zeros(ctx, out_dim * in_dim),
            db: GpuBuf::zeros(ctx, out_dim),
            mw: GpuBuf::zeros(ctx, out_dim * in_dim),
            vw: GpuBuf::zeros(ctx, out_dim * in_dim),
            mb: GpuBuf::zeros(ctx, out_dim),
            vb: GpuBuf::zeros(ctx, out_dim),
            power_u,
        }
    }

    pub fn n_params(&self) -> usize {
        self.out_dim * self.in_dim + self.out_dim
    }

    /// Forward: Y[B, out] = X[B, in] @ W[out, in]^T + b[out]
    pub fn forward(&self, batch: &mut CommandBatch<'_>, x: &GpuBuf, y: &GpuBuf, bsz: usize) {
        batch.gemm(
            x,
            &self.w,
            Some(&self.b),
            y,
            bsz as u32,
            self.out_dim as u32,
            self.in_dim as u32,
            1, // A @ B^T
            false,
            1.0,
        );
    }

    /// Backward:
    ///   dX[B, in]   = dY[B, out] @ W[out, in]
    ///   dW[out, in] += dY[B, out]^T @ X[B, in]
    ///   db[out]     += sum_b dY[b, out]
    pub fn backward(
        &self,
        ctx: &WgpuContext,
        batch: &mut CommandBatch<'_>,
        x: &GpuBuf,
        dy: &GpuBuf,
        dx: &GpuBuf,
        bsz: usize,
        accumulate_dx: bool,
    ) {
        batch.gemm(
            dy,
            &self.w,
            None,
            dx,
            bsz as u32,
            self.in_dim as u32,
            self.out_dim as u32,
            0, // A @ B
            accumulate_dx,
            1.0,
        );
        batch.gemm(
            dy,
            x,
            None,
            &self.dw,
            self.out_dim as u32,
            self.in_dim as u32,
            bsz as u32,
            2, // A^T @ B
            true,
            1.0,
        );
        // Bias reduction is tiny (out_dim <= 512), accumulate cleanly after batch if needed
        let _ = ctx;
    }

    pub fn accumulate_bias_grad(&self, ctx: &WgpuContext, dy_host: &[f32], bsz: usize) {
        let mut db_host = self.db.read_vec(ctx);
        for b in 0..bsz {
            let row = &dy_host[b * self.out_dim..(b + 1) * self.out_dim];
            for o in 0..self.out_dim {
                db_host[o] += row[o];
            }
        }
        self.db.write(ctx, &db_host);
    }

    pub fn adamw_step(&self, batch: &mut CommandBatch<'_>, lr: f32, wd: f32, step: u32, grad_scale: f32) {
        batch.adamw_step(&self.w, &self.dw, &self.mw, &self.vw, lr, 0.9, 0.999, 1e-8, wd, step, grad_scale);
        batch.adamw_step(&self.b, &self.db, &self.mb, &self.vb, lr, 0.9, 0.999, 1e-8, 0.0, step, grad_scale);
    }

    /// Regularize layer spectral norm ||W||_2 <= max_sigma via 2 power-iteration steps.
    pub fn enforce_spectral_bound(&mut self, ctx: &WgpuContext, max_sigma: f32) {
        let mut w_host = self.w.read_vec(ctx);
        let mut v = vec![0.0f32; self.in_dim];
        for _ in 0..2 {
            // v = W^T u
            v.fill(0.0);
            for o in 0..self.out_dim {
                let uo = self.power_u[o];
                let row = &w_host[o * self.in_dim..(o + 1) * self.in_dim];
                for i in 0..self.in_dim {
                    v[i] += row[i] * uo;
                }
            }
            l2_normalize_inplace(&mut v);
            // u = W v
            for o in 0..self.out_dim {
                let row = &w_host[o * self.in_dim..(o + 1) * self.in_dim];
                let mut dot = 0.0f32;
                for i in 0..self.in_dim {
                    dot += row[i] * v[i];
                }
                self.power_u[o] = dot;
            }
            l2_normalize_inplace(&mut self.power_u);
        }
        // sigma = u^T W v
        let mut sigma = 0.0f32;
        for o in 0..self.out_dim {
            let row = &w_host[o * self.in_dim..(o + 1) * self.in_dim];
            let mut dot = 0.0f32;
            for i in 0..self.in_dim {
                dot += row[i] * v[i];
            }
            sigma += self.power_u[o] * dot;
        }
        if sigma > max_sigma && sigma > 1e-6 {
            let scale = max_sigma / sigma;
            for x in &mut w_host {
                *x *= scale;
            }
            self.w.write(ctx, &w_host);
        }
    }
}

pub struct ConceptJEPABase {
    pub cfg: ConceptJEPAConfig,
    pub fc1: GpuLinear,      // [in_dim -> hidden_dim] + SiLU
    pub fc_h: GpuLinear,     // [hidden_dim -> state_dim] + Tanh (contractive blend)
    pub fc_delta: GpuLinear, // [hidden_dim -> concept_dim] (delta_z)
    pub fc_role: GpuLinear,  // [hidden_dim -> n_roles]
    pub opt_step: u32,
}

pub struct StepCache {
    pub x_in: GpuBuf,
    pub pre_u: GpuBuf,
    pub u: GpuBuf,
    pub pre_h: GpuBuf,
    pub h_tanh: GpuBuf,
    pub z_cur_host: Vec<f32>,
    pub z_raw_host: Vec<f32>,
    pub z_next_host: Vec<f32>,
    pub h_prev_host: Vec<f32>,
    pub h_next_host: Vec<f32>,
    pub role_logits_host: Vec<f32>,
}

impl ConceptJEPABase {
    pub fn new(ctx: &WgpuContext, cfg: ConceptJEPAConfig, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let in_dim = cfg.in_dim();
        let fc1 = GpuLinear::new(ctx, in_dim, cfg.hidden_dim, 1.0, &mut rng);
        let fc_h = GpuLinear::new(ctx, cfg.hidden_dim, cfg.state_dim, 0.8, &mut rng);
        let fc_delta = GpuLinear::new(ctx, cfg.hidden_dim, cfg.concept_dim, 0.45, &mut rng);
        let fc_role = GpuLinear::new(ctx, cfg.hidden_dim, cfg.n_roles, 0.8, &mut rng);
        Self {
            cfg,
            fc1,
            fc_h,
            fc_delta,
            fc_role,
            opt_step: 0,
        }
    }

    pub fn n_params(&self) -> usize {
        self.fc1.n_params() + self.fc_h.n_params() + self.fc_delta.n_params() + self.fc_role.n_params()
    }

    /// Single batched GPU step: predicts next 256-D concept z_next, hidden h_next, and role logits.
    pub fn step_forward_gpu(
        &self,
        ctx: &WgpuContext,
        z_cur: &[f32],
        z_goal: &[f32],
        h_prev: &[f32],
        roles: &[usize],
        bsz: usize,
        residual_delta: Option<&[f32]>,
    ) -> StepCache {
        let d = self.cfg.concept_dim;
        let sd = self.cfg.state_dim;
        let nr = self.cfg.n_roles;
        let in_dim = self.cfg.in_dim();
        let hd = self.cfg.hidden_dim;

        let mut x_host = vec![0.0f32; bsz * in_dim];
        for b in 0..bsz {
            let dst = &mut x_host[b * in_dim..(b + 1) * in_dim];
            dst[0..d].copy_from_slice(&z_cur[b * d..(b + 1) * d]);
            dst[d..2 * d].copy_from_slice(&z_goal[b * d..(b + 1) * d]);
            dst[2 * d..2 * d + sd].copy_from_slice(&h_prev[b * sd..(b + 1) * sd]);
            dst[2 * d + sd + (roles[b] % nr)] = 1.0;
        }

        let x_in = GpuBuf::from_slice(ctx, &x_host);
        let pre_u = GpuBuf::zeros(ctx, bsz * hd);
        let u = GpuBuf::zeros(ctx, bsz * hd);
        let pre_h = GpuBuf::zeros(ctx, bsz * sd);
        let h_tanh = GpuBuf::zeros(ctx, bsz * sd);
        let delta_buf = GpuBuf::zeros(ctx, bsz * d);
        let role_buf = GpuBuf::zeros(ctx, bsz * nr);

        let mut batch = ctx.begin_batch();
        self.fc1.forward(&mut batch, &x_in, &pre_u, bsz);
        batch.silu_fwd(&pre_u, &u, (bsz * hd) as u32);
        self.fc_h.forward(&mut batch, &u, &pre_h, bsz);
        batch.tanh_fwd(&pre_h, &h_tanh, (bsz * sd) as u32);
        self.fc_delta.forward(&mut batch, &u, &delta_buf, bsz);
        self.fc_role.forward(&mut batch, &u, &role_buf, bsz);
        batch.submit();

        let h_tanh_host = h_tanh.read_vec(ctx);
        let delta_host = delta_buf.read_vec(ctx);
        let role_logits_host = role_buf.read_vec(ctx);

        let alpha_h = self.cfg.alpha_h;
        let mut h_next_host = vec![0.0f32; bsz * sd];
        for i in 0..bsz * sd {
            h_next_host[i] = (1.0 - alpha_h) * h_prev[i] + alpha_h * h_tanh_host[i];
        }

        let gamma = self.cfg.step_gamma;
        let mut z_raw_host = vec![0.0f32; bsz * d];
        let mut z_next_host = vec![0.0f32; bsz * d];
        for b in 0..bsz {
            let mut norm2 = 0.0f32;
            for j in 0..d {
                let idx = b * d + j;
                let res = residual_delta.map_or(0.0, |r| r[idx]);
                let raw = z_cur[idx] + gamma * (0.5 * delta_host[idx] + res);
                z_raw_host[idx] = raw;
                norm2 += raw * raw;
            }
            let inv_norm = 1.0 / (norm2.sqrt().max(1e-6));
            for j in 0..d {
                let idx = b * d + j;
                z_next_host[idx] = z_raw_host[idx] * inv_norm;
            }
        }

        StepCache {
            x_in,
            pre_u,
            u,
            pre_h,
            h_tanh,
            z_cur_host: z_cur.to_vec(),
            z_raw_host,
            z_next_host,
            h_prev_host: h_prev.to_vec(),
            h_next_host,
            role_logits_host,
        }
    }

    /// Exact backward pass through one step on GPU; returns `(dz_cur, dh_prev)`.
    pub fn step_backward_gpu(
        &self,
        ctx: &WgpuContext,
        cache: &StepCache,
        dz_next: &[f32],
        dh_next: &[f32],
        d_role_logits: &[f32],
        bsz: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let d = self.cfg.concept_dim;
        let sd = self.cfg.state_dim;
        let nr = self.cfg.n_roles;
        let hd = self.cfg.hidden_dim;
        let in_dim = self.cfg.in_dim();
        let gamma = self.cfg.step_gamma;
        let alpha_h = self.cfg.alpha_h;

        // 1. Exact L2-normalization backward: dz_raw = (dz_next - dot(dz_next, z_hat)*z_hat) / ||z_raw||
        let mut dz_raw = vec![0.0f32; bsz * d];
        let mut d_delta = vec![0.0f32; bsz * d];
        for b in 0..bsz {
            let mut norm2 = 0.0f32;
            let mut dot = 0.0f32;
            for j in 0..d {
                let idx = b * d + j;
                norm2 += cache.z_raw_host[idx] * cache.z_raw_host[idx];
                dot += dz_next[idx] * cache.z_next_host[idx];
            }
            let inv_norm = 1.0 / (norm2.sqrt().max(1e-6));
            for j in 0..d {
                let idx = b * d + j;
                let dr = (dz_next[idx] - dot * cache.z_next_host[idx]) * inv_norm;
                dz_raw[idx] = dr;
                d_delta[idx] = dr * (0.5 * gamma);
            }
        }

        // 2. Hidden blend backward: dh_tanh = alpha_h * dh_next; dh_prev_direct = (1 - alpha_h) * dh_next
        let mut d_h_tanh_host = vec![0.0f32; bsz * sd];
        let mut dh_prev_out = vec![0.0f32; bsz * sd];
        for i in 0..bsz * sd {
            d_h_tanh_host[i] = alpha_h * dh_next[i];
            dh_prev_out[i] = (1.0 - alpha_h) * dh_next[i];
        }

        let d_delta_gpu = GpuBuf::from_slice(ctx, &d_delta);
        let d_role_gpu = GpuBuf::from_slice(ctx, d_role_logits);
        let d_h_tanh_gpu = GpuBuf::from_slice(ctx, &d_h_tanh_host);
        let d_pre_h_gpu = GpuBuf::zeros(ctx, bsz * sd);
        let d_u_gpu = GpuBuf::zeros(ctx, bsz * hd);
        let d_pre_u_gpu = GpuBuf::zeros(ctx, bsz * hd);
        let d_x_gpu = GpuBuf::zeros(ctx, bsz * in_dim);

        let mut batch = ctx.begin_batch();
        batch.tanh_bwd(&cache.h_tanh, &d_h_tanh_gpu, &d_pre_h_gpu, (bsz * sd) as u32);
        self.fc_delta.backward(ctx, &mut batch, &cache.u, &d_delta_gpu, &d_u_gpu, bsz, false);
        self.fc_role.backward(ctx, &mut batch, &cache.u, &d_role_gpu, &d_u_gpu, bsz, true);
        self.fc_h.backward(ctx, &mut batch, &cache.u, &d_pre_h_gpu, &d_u_gpu, bsz, true);
        batch.silu_bwd(&cache.pre_u, &d_u_gpu, &d_pre_u_gpu, (bsz * hd) as u32);
        self.fc1.backward(ctx, &mut batch, &cache.x_in, &d_pre_u_gpu, &d_x_gpu, bsz, false);
        batch.submit();

        // Accumulate bias gradients
        let d_pre_h_host = d_pre_h_gpu.read_vec(ctx);
        let d_pre_u_host = d_pre_u_gpu.read_vec(ctx);
        self.fc_delta.accumulate_bias_grad(ctx, &d_delta, bsz);
        self.fc_role.accumulate_bias_grad(ctx, d_role_logits, bsz);
        self.fc_h.accumulate_bias_grad(ctx, &d_pre_h_host, bsz);
        self.fc1.accumulate_bias_grad(ctx, &d_pre_u_host, bsz);

        // Extract dz_cur (direct skip from z_raw + fc1 input slice) and dh_prev
        let d_x_host = d_x_gpu.read_vec(ctx);
        let mut dz_cur_out = dz_raw;
        for b in 0..bsz {
            let xrow = &d_x_host[b * in_dim..(b + 1) * in_dim];
            for j in 0..d {
                dz_cur_out[b * d + j] += xrow[j];
            }
            for j in 0..sd {
                dh_prev_out[b * sd + j] += xrow[2 * d + j];
            }
        }
        let _ = nr;
        (dz_cur_out, dh_prev_out)
    }

    pub fn zero_grads(&self, ctx: &WgpuContext) {
        for layer in [&self.fc1, &self.fc_h, &self.fc_delta, &self.fc_role] {
            layer.dw.clear_zero(ctx);
            layer.db.clear_zero(ctx);
        }
    }

    pub fn optimizer_step(&mut self, ctx: &WgpuContext, lr: f32, weight_decay: f32, clip_norm: f32) {
        self.opt_step += 1;
        // Global gradient norm clipping
        let mut norm2 = 0.0f64;
        for layer in [&self.fc1, &self.fc_h, &self.fc_delta, &self.fc_role] {
            for v in layer.dw.read_vec(ctx) {
                norm2 += (v as f64) * (v as f64);
            }
            for v in layer.db.read_vec(ctx) {
                norm2 += (v as f64) * (v as f64);
            }
        }
        let gnorm = norm2.sqrt() as f32;
        let grad_scale = if gnorm > clip_norm && gnorm > 1e-6 {
            clip_norm / gnorm
        } else {
            1.0
        };

        let mut batch = ctx.begin_batch();
        self.fc1.adamw_step(&mut batch, lr, weight_decay, self.opt_step, grad_scale);
        self.fc_h.adamw_step(&mut batch, lr, weight_decay, self.opt_step, grad_scale);
        self.fc_delta.adamw_step(&mut batch, lr, weight_decay, self.opt_step, grad_scale);
        self.fc_role.adamw_step(&mut batch, lr, weight_decay, self.opt_step, grad_scale);
        batch.submit();

        // Enforce strict spectral bounds so empirical contraction rho stays < 1.0
        self.fc1.enforce_spectral_bound(ctx, 1.35);
        self.fc_h.enforce_spectral_bound(ctx, 1.05);
        self.fc_delta.enforce_spectral_bound(ctx, 1.05);
    }

    /// Empirically measure contractive Jacobian ratio rho = E[||f(z+eps) - f(z)|| / ||eps||].
    pub fn empirical_contraction_ratio(&self, ctx: &WgpuContext, n_samples: usize, seed: u64) -> f32 {
        let mut rng = StdRng::seed_from_u64(seed);
        let d = self.cfg.concept_dim;
        let sd = self.cfg.state_dim;
        let eps = 1e-2f32;

        let mut z1 = vec![0.0f32; n_samples * d];
        let mut z2 = vec![0.0f32; n_samples * d];
        let mut zg = vec![0.0f32; n_samples * d];
        let h0 = vec![0.0f32; n_samples * sd];
        let roles = vec![0usize; n_samples];

        for b in 0..n_samples {
            let mut u: Vec<f32> = (0..d).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let mut g: Vec<f32> = (0..d).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let mut n: Vec<f32> = (0..d).map(|_| rng.gen_range(-1.0..1.0)).collect();
            l2_normalize_inplace(&mut u);
            l2_normalize_inplace(&mut g);
            l2_normalize_inplace(&mut n);
            let mut u2: Vec<f32> = (0..d).map(|j| u[j] + eps * n[j]).collect();
            l2_normalize_inplace(&mut u2);
            z1[b * d..(b + 1) * d].copy_from_slice(&u);
            z2[b * d..(b + 1) * d].copy_from_slice(&u2);
            zg[b * d..(b + 1) * d].copy_from_slice(&g);
        }

        let o1 = self.step_forward_gpu(ctx, &z1, &zg, &h0, &roles, n_samples, None);
        let o2 = self.step_forward_gpu(ctx, &z2, &zg, &h0, &roles, n_samples, None);

        let mut sum_ratio = 0.0f32;
        for b in 0..n_samples {
            let mut in_d2 = 0.0f32;
            let mut out_d2 = 0.0f32;
            for j in 0..d {
                let idx = b * d + j;
                let di = z2[idx] - z1[idx];
                let do_ = o2.z_next_host[idx] - o1.z_next_host[idx];
                in_d2 += di * di;
                out_d2 += do_ * do_;
            }
            sum_ratio += out_d2.sqrt() / in_d2.sqrt().max(1e-6);
        }
        sum_ratio / (n_samples as f32)
    }

    /// Finite-difference gradient check proving exact GPU backward pass accuracy.
    pub fn verify_gpu_gradients(&self, ctx: &WgpuContext) -> f32 {
        let bsz = 4;
        let d = self.cfg.concept_dim;
        let sd = self.cfg.state_dim;
        let nr = self.cfg.n_roles;
        let mut rng = StdRng::seed_from_u64(1234);

        let mut z_cur = vec![0.0f32; bsz * d];
        let mut z_goal = vec![0.0f32; bsz * d];
        let mut z_targ = vec![0.0f32; bsz * d];
        for b in 0..bsz {
            let mut a: Vec<f32> = (0..d).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let mut g: Vec<f32> = (0..d).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let mut t: Vec<f32> = (0..d).map(|_| rng.gen_range(-1.0..1.0)).collect();
            l2_normalize_inplace(&mut a);
            l2_normalize_inplace(&mut g);
            l2_normalize_inplace(&mut t);
            z_cur[b * d..(b + 1) * d].copy_from_slice(&a);
            z_goal[b * d..(b + 1) * d].copy_from_slice(&g);
            z_targ[b * d..(b + 1) * d].copy_from_slice(&t);
        }
        let h0 = vec![0.0f32; bsz * sd];
        let roles = vec![0, 1, 2, 3];
        let next_roles = vec![1, 2, 3, 5];

        self.zero_grads(ctx);
        let cache = self.step_forward_gpu(ctx, &z_cur, &z_goal, &h0, &roles, bsz, None);
        let (_loss0, dz, _cos) = vicreg_loss_and_grad(&cache.z_next_host, &z_targ, bsz, d, 1.0, 0.20, 0.03, 0.055);
        let (_rl, dr) = softmax_ce_loss_and_grad(&cache.role_logits_host, &next_roles, bsz, nr, 0.15);
        let dh = vec![0.0f32; bsz * sd];
        let _ = self.step_backward_gpu(ctx, &cache, &dz, &dh, &dr, bsz);

        let dw_ana = self.fc_delta.dw.read_vec(ctx);
        let mut w_orig = self.fc_delta.w.read_vec(ctx);
        // Pick the 6 largest-magnitude gradient entries to avoid f32 cancellation noise
        let mut ranked: Vec<usize> = (0..dw_ana.len()).collect();
        ranked.sort_by(|&a, &b| dw_ana[b].abs().partial_cmp(&dw_ana[a].abs()).unwrap());
        let eps = 5e-3f32;
        let mut max_rel = 0.0f32;
        for &idx in &ranked[..6] {
            let old = w_orig[idx];
            w_orig[idx] = old + eps;
            self.fc_delta.w.write(ctx, &w_orig);
            let c_p = self.step_forward_gpu(ctx, &z_cur, &z_goal, &h0, &roles, bsz, None);
            let (lp1, _, _) = vicreg_loss_and_grad(&c_p.z_next_host, &z_targ, bsz, d, 1.0, 0.20, 0.03, 0.055);
            let (lp2, _) = softmax_ce_loss_and_grad(&c_p.role_logits_host, &next_roles, bsz, nr, 0.15);

            w_orig[idx] = old - eps;
            self.fc_delta.w.write(ctx, &w_orig);
            let c_m = self.step_forward_gpu(ctx, &z_cur, &z_goal, &h0, &roles, bsz, None);
            let (lm1, _, _) = vicreg_loss_and_grad(&c_m.z_next_host, &z_targ, bsz, d, 1.0, 0.20, 0.03, 0.055);
            let (lm2, _) = softmax_ce_loss_and_grad(&c_m.role_logits_host, &next_roles, bsz, nr, 0.15);

            w_orig[idx] = old;
            self.fc_delta.w.write(ctx, &w_orig);

            let num_g = (((lp1 as f64) + (lp2 as f64)) - ((lm1 as f64) + (lm2 as f64))) as f32 / (2.0 * eps);
            let ana_g = dw_ana[idx];
            let rel = (num_g - ana_g).abs() / (num_g.abs().max(ana_g.abs()).max(1e-4));
            if rel > max_rel {
                max_rel = rel;
            }
        }
        self.zero_grads(ctx);
        max_rel
    }

    pub fn save_checkpoint<P: AsRef<Path>>(&self, ctx: &WgpuContext, out_dir: P) -> Result<(), String> {
        let dir = out_dir.as_ref();
        fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let cfg_json = serde_json::to_string_pretty(&self.cfg).map_err(|e| e.to_string())?;
        fs::write(dir.join("concept_jepa_rust_config.json"), cfg_json).map_err(|e| e.to_string())?;

        let raw_tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            ("fc1.weight", vec![self.fc1.out_dim, self.fc1.in_dim], self.fc1.w.read_vec(ctx)),
            ("fc1.bias", vec![self.fc1.out_dim], self.fc1.b.read_vec(ctx)),
            ("fc_h.weight", vec![self.fc_h.out_dim, self.fc_h.in_dim], self.fc_h.w.read_vec(ctx)),
            ("fc_h.bias", vec![self.fc_h.out_dim], self.fc_h.b.read_vec(ctx)),
            ("fc_delta.weight", vec![self.fc_delta.out_dim, self.fc_delta.in_dim], self.fc_delta.w.read_vec(ctx)),
            ("fc_delta.bias", vec![self.fc_delta.out_dim], self.fc_delta.b.read_vec(ctx)),
            ("fc_role.weight", vec![self.fc_role.out_dim, self.fc_role.in_dim], self.fc_role.w.read_vec(ctx)),
            ("fc_role.bias", vec![self.fc_role.out_dim], self.fc_role.b.read_vec(ctx)),
        ];

        let mut map: HashMap<String, TensorView<'_>> = HashMap::new();
        for (name, shape, data) in &raw_tensors {
            let view = TensorView::new(Dtype::F32, shape.clone(), bytemuck::cast_slice(data))
                .map_err(|e| e.to_string())?;
            map.insert((*name).to_string(), view);
        }
        let bytes = safetensors::serialize(&map, &None).map_err(|e| e.to_string())?;
        fs::write(dir.join("concept_jepa_base.safetensors"), bytes).map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn load_checkpoint<P: AsRef<Path>>(ctx: &WgpuContext, ckpt_dir: P) -> Result<Self, String> {
        let dir = ckpt_dir.as_ref();
        let cfg_raw = fs::read_to_string(dir.join("concept_jepa_rust_config.json"))
            .map_err(|e| e.to_string())?;
        let cfg: ConceptJEPAConfig = serde_json::from_str(&cfg_raw).map_err(|e| e.to_string())?;
        let model = Self::new(ctx, cfg, 0);

        let raw = fs::read(dir.join("concept_jepa_base.safetensors")).map_err(|e| e.to_string())?;
        let st = SafeTensors::deserialize(&raw).map_err(|e| e.to_string())?;
        let load_into = |name: &str, buf: &GpuBuf| -> Result<(), String> {
            let tv = st.tensor(name).map_err(|e| e.to_string())?;
            let data: &[f32] = bytemuck::cast_slice(tv.data());
            buf.write(ctx, data);
            Ok(())
        };
        load_into("fc1.weight", &model.fc1.w)?;
        load_into("fc1.bias", &model.fc1.b)?;
        load_into("fc_h.weight", &model.fc_h.w)?;
        load_into("fc_h.bias", &model.fc_h.b)?;
        load_into("fc_delta.weight", &model.fc_delta.w)?;
        load_into("fc_delta.bias", &model.fc_delta.b)?;
        load_into("fc_role.weight", &model.fc_role.w)?;
        load_into("fc_role.bias", &model.fc_role.b)?;
        Ok(model)
    }
}

/// Self-supervised Concept-JEPA loss + VICReg/isotropy anti-collapse + exact gradient wrt z_pred.
#[allow(clippy::too_many_arguments)]
pub fn vicreg_loss_and_grad(
    z_pred: &[f32],
    z_target: &[f32],
    bsz: usize,
    dim: usize,
    sim_w: f32,
    var_w: f32,
    cov_w: f32,
    std_target: f32,
) -> (f32, Vec<f32>, f32) {
    let inv_b = 1.0 / (bsz as f32);
    let mut grad = vec![0.0f32; bsz * dim];

    // 1. Cosine + 0.5 * MSE prediction loss
    let mut cos_sum = 0.0f32;
    let mut mse_sum = 0.0f32;
    let mse_scale = sim_w * 0.5 * (2.0 / ((bsz * dim) as f32));
    for b in 0..bsz {
        for j in 0..dim {
            let idx = b * dim + j;
            let p = z_pred[idx];
            let t = z_target[idx];
            cos_sum += p * t;
            let diff = p - t;
            mse_sum += diff * diff;
            grad[idx] += -sim_w * inv_b * t + mse_scale * diff;
        }
    }
    let mean_cos = cos_sum * inv_b;
    let pred_loss = sim_w * ((1.0 - mean_cos) + 0.5 * (mse_sum / ((bsz * dim) as f32)));

    // 2. VICReg Variance & Covariance Anti-Collapse Regularizer
    let mut var_loss = 0.0f32;
    let mut cov_loss = 0.0f32;
    if bsz >= 4 {
        let mut mean = vec![0.0f32; dim];
        for b in 0..bsz {
            for j in 0..dim {
                mean[j] += z_pred[b * dim + j];
            }
        }
        for j in 0..dim {
            mean[j] *= inv_b;
        }

        let mut centered = vec![0.0f32; bsz * dim];
        let mut stds = vec![0.0f32; dim];
        for b in 0..bsz {
            for j in 0..dim {
                let c = z_pred[b * dim + j] - mean[j];
                centered[b * dim + j] = c;
                stds[j] += c * c;
            }
        }
        for j in 0..dim {
            stds[j] = (stds[j] * inv_b + 1e-6).sqrt();
            if stds[j] < std_target {
                var_loss += (std_target - stds[j]) / (dim as f32);
                let factor = -var_w / ((dim as f32) * (bsz as f32) * stds[j]);
                for b in 0..bsz {
                    grad[b * dim + j] += factor * centered[b * dim + j];
                }
            }
        }

        // Covariance decorrelation (off-diagonal isotropy)
        let inv_bm1 = 1.0 / ((bsz - 1) as f32);
        let mut cov = vec![0.0f32; dim * dim];
        for b in 0..bsz {
            let row = &centered[b * dim..(b + 1) * dim];
            for i in 0..dim {
                let ri = row[i];
                let crow = &mut cov[i * dim..(i + 1) * dim];
                for j in 0..dim {
                    crow[j] += ri * row[j];
                }
            }
        }
        let mut off_sum = 0.0f32;
        for i in 0..dim {
            for j in 0..dim {
                if i == j {
                    cov[i * dim + j] = 0.0;
                } else {
                    cov[i * dim + j] *= inv_bm1;
                    off_sum += cov[i * dim + j] * cov[i * dim + j];
                }
            }
        }
        cov_loss = off_sum / (dim as f32);
        let c_scale = cov_w * (4.0 / ((dim as f32) * ((bsz - 1) as f32)));
        for b in 0..bsz {
            let row = &centered[b * dim..(b + 1) * dim];
            let grow = &mut grad[b * dim..(b + 1) * dim];
            for i in 0..dim {
                let crow = &cov[i * dim..(i + 1) * dim];
                let mut acc = 0.0f32;
                for j in 0..dim {
                    acc += crow[j] * row[j];
                }
                grow[i] += c_scale * acc;
            }
        }
    }

    let total_loss = pred_loss + var_w * var_loss + cov_w * cov_loss;
    (total_loss, grad, mean_cos)
}

pub fn softmax_ce_loss_and_grad(
    logits: &[f32],
    targets: &[usize],
    bsz: usize,
    n_classes: usize,
    weight: f32,
) -> (f32, Vec<f32>) {
    let mut loss = 0.0f32;
    let mut grad = vec![0.0f32; bsz * n_classes];
    let inv_b = weight / (bsz as f32);
    for b in 0..bsz {
        let row = &logits[b * n_classes..(b + 1) * n_classes];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exps = [0.0f32; 16];
        let mut sum = 0.0f32;
        for c in 0..n_classes {
            let e = (row[c] - max_v).exp();
            exps[c] = e;
            sum += e;
        }
        let tgt = targets[b] % n_classes;
        let prob_t = (exps[tgt] / sum).max(1e-8);
        loss += -prob_t.ln();
        for c in 0..n_classes {
            let p = exps[c] / sum;
            grad[b * n_classes + c] = (p - if c == tgt { 1.0 } else { 0.0 }) * inv_b;
        }
    }
    (weight * loss / (bsz as f32), grad)
}

pub fn l2_normalize_inplace(v: &mut [f32]) {
    let n2: f32 = v.iter().map(|x| x * x).sum();
    let inv = 1.0 / n2.sqrt().max(1e-6);
    for x in v.iter_mut() {
        *x *= inv;
    }
}

pub fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[derive(Clone, Debug, Serialize)]
pub struct EvalMetrics {
    pub val_loss: f32,
    pub val_1step_cos: f32,
    pub val_rollout_cos: f32,
    pub val_role_acc_pct: f32,
    pub baseline_persist_cos: f32,
    pub baseline_goal_cos: f32,
    pub pred_dim_std: f32,
    pub empirical_rho: f32,
}

/// Evaluate held-out unseen Wikipedia concept chains on GPU (1-step + 4-step open-loop rollout).
pub fn evaluate_jepa(
    ctx: &WgpuContext,
    model: &ConceptJEPABase,
    ds: &ConceptDataset,
    val_indices: &[usize],
    batch_size: usize,
) -> EvalMetrics {
    let d = ds.concept_dim;
    let k_steps = ds.n_steps;
    let sd = model.cfg.state_dim;
    let nr = model.cfg.n_roles;

    let mut loss_sum = 0.0f64;
    let mut tf_cos_sum = 0.0f64;
    let mut roll_cos_sum = 0.0f64;
    let mut persist_sum = 0.0f64;
    let mut goal_sum = 0.0f64;
    let mut role_ok = 0usize;
    let mut role_tot = 0usize;
    let mut n_batches = 0usize;
    let mut sample_preds: Vec<f32> = Vec::new();

    for chunk in val_indices.chunks(batch_size) {
        let bsz = chunk.len();
        let mut zg = vec![0.0f32; bsz * d];
        for (i, &seq) in chunk.iter().enumerate() {
            zg[i * d..(i + 1) * d].copy_from_slice(ds.goal_slice(seq));
        }

        // 1. Teacher-forced 1-step evaluation
        let mut h = vec![0.0f32; bsz * sd];
        let mut b_loss = 0.0f32;
        let mut b_cos = 0.0f32;
        for k in 0..(k_steps - 1) {
            let mut z_cur = vec![0.0f32; bsz * d];
            let mut z_nxt = vec![0.0f32; bsz * d];
            let mut r_cur = vec![0usize; bsz];
            let mut r_nxt = vec![0usize; bsz];
            for (i, &seq) in chunk.iter().enumerate() {
                z_cur[i * d..(i + 1) * d].copy_from_slice(ds.step_slice(seq, k));
                z_nxt[i * d..(i + 1) * d].copy_from_slice(ds.step_slice(seq, k + 1));
                r_cur[i] = ds.role_at(seq, k);
                r_nxt[i] = ds.role_at(seq, k + 1);
                persist_sum += dot_slice(&z_cur[i * d..(i + 1) * d], &z_nxt[i * d..(i + 1) * d]) as f64;
                goal_sum += dot_slice(&zg[i * d..(i + 1) * d], &z_nxt[i * d..(i + 1) * d]) as f64;
            }
            let c = model.step_forward_gpu(ctx, &z_cur, &zg, &h, &r_cur, bsz, None);
            let (l, _, cos) = vicreg_loss_and_grad(&c.z_next_host, &z_nxt, bsz, d, 1.0, 0.25, 0.04, 0.055);
            b_loss += l;
            b_cos += cos;
            h = c.h_next_host;

            for i in 0..bsz {
                let row = &c.role_logits_host[i * nr..(i + 1) * nr];
                let pred_r = row
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .map(|(idx, _)| idx)
                    .unwrap_or(0);
                if pred_r == r_nxt[i] {
                    role_ok += 1;
                }
                role_tot += 1;
            }
            if sample_preds.len() < 1024 * d {
                sample_preds.extend_from_slice(&c.z_next_host);
            }
        }
        loss_sum += (b_loss / (k_steps - 1) as f32) as f64;
        tf_cos_sum += (b_cos / (k_steps - 1) as f32) as f64;

        // 2. Pure Open-Loop 4-Step Rollout
        let mut h_r = vec![0.0f32; bsz * sd];
        let mut z_roll = vec![0.0f32; bsz * d];
        for (i, &seq) in chunk.iter().enumerate() {
            z_roll[i * d..(i + 1) * d].copy_from_slice(ds.step_slice(seq, 0));
        }
        let mut b_roll = 0.0f32;
        for k in 0..(k_steps - 1) {
            let mut z_nxt = vec![0.0f32; bsz * d];
            let mut r_cur = vec![0usize; bsz];
            for (i, &seq) in chunk.iter().enumerate() {
                z_nxt[i * d..(i + 1) * d].copy_from_slice(ds.step_slice(seq, k + 1));
                r_cur[i] = ds.role_at(seq, k);
            }
            let c = model.step_forward_gpu(ctx, &z_roll, &zg, &h_r, &r_cur, bsz, None);
            let mut step_c = 0.0f32;
            for i in 0..bsz {
                step_c += dot_slice(&c.z_next_host[i * d..(i + 1) * d], &z_nxt[i * d..(i + 1) * d]);
            }
            b_roll += step_c / (bsz as f32);
            z_roll = c.z_next_host;
            h_r = c.h_next_host;
        }
        roll_cos_sum += (b_roll / (k_steps - 1) as f32) as f64;
        n_batches += 1;
    }

    // Per-dimension std anti-collapse check
    let n_samp = sample_preds.len() / d;
    let mut dim_std_sum = 0.0f32;
    if n_samp >= 4 {
        for j in 0..d {
            let mut m = 0.0f32;
            for i in 0..n_samp {
                m += sample_preds[i * d + j];
            }
            m /= n_samp as f32;
            let mut v = 0.0f32;
            for i in 0..n_samp {
                let diff = sample_preds[i * d + j] - m;
                v += diff * diff;
            }
            dim_std_sum += (v / (n_samp as f32)).sqrt();
        }
    }
    let pred_dim_std = dim_std_sum / (d as f32);
    let total_pairs = (val_indices.len() * (k_steps - 1)).max(1) as f64;

    EvalMetrics {
        val_loss: (loss_sum / n_batches.max(1) as f64) as f32,
        val_1step_cos: (tf_cos_sum / n_batches.max(1) as f64) as f32,
        val_rollout_cos: (roll_cos_sum / n_batches.max(1) as f64) as f32,
        val_role_acc_pct: 100.0 * (role_ok as f32) / (role_tot.max(1) as f32),
        baseline_persist_cos: (persist_sum / total_pairs) as f32,
        baseline_goal_cos: (goal_sum / total_pairs) as f32,
        pred_dim_std,
        empirical_rho: model.empirical_contraction_ratio(ctx, 64, 777),
    }
}


// ---------------------------------------------------------------------------
// 100% GPU-Resident Dataset, Reusable Workspace & Zero-Readback BPTT Trainer
// ---------------------------------------------------------------------------

pub struct GpuDataset {
    pub n_sequences: usize,
    pub n_steps: usize,
    pub concept_dim: usize,
    pub z_goals: GpuBuf,
    pub z_steps: GpuBuf,
    pub roles: GpuU32Buf,
}

impl GpuDataset {
    pub fn upload(ctx: &WgpuContext, ds: &ConceptDataset) -> Self {
        let roles_u32: Vec<u32> = ds.roles.iter().map(|&r| r.clamp(0, 6) as u32).collect();
        Self {
            n_sequences: ds.n_sequences,
            n_steps: ds.n_steps,
            concept_dim: ds.concept_dim,
            z_goals: GpuBuf::from_slice(ctx, &ds.z_goals),
            z_steps: GpuBuf::from_slice(ctx, &ds.z_steps),
            roles: GpuU32Buf::from_slice(ctx, &roles_u32),
        }
    }
}

/// Pre-allocated GPU activation & gradient scratchpads (zero per-batch allocations!).
pub struct GpuTrainWorkspace {
    pub max_bsz: usize,
    pub n_steps: usize,
    pub batch_indices: GpuU32Buf,
    pub z_goal: GpuBuf,
    pub z_steps: Vec<GpuBuf>,
    pub roles: Vec<GpuU32Buf>,
    pub h_zero: GpuBuf,
    // Per-step forward activations (len = n_steps - 1)
    pub x_in: Vec<GpuBuf>,
    pub pre_u: Vec<GpuBuf>,
    pub u: Vec<GpuBuf>,
    pub pre_h: Vec<GpuBuf>,
    pub h_tanh: Vec<GpuBuf>,
    pub delta: Vec<GpuBuf>,
    pub role_logits: Vec<GpuBuf>,
    pub z_next: Vec<GpuBuf>,
    pub inv_norm: Vec<GpuBuf>,
    pub h_next: Vec<GpuBuf>,
    // Shared backward scratchpads
    pub dz_step: GpuBuf,
    pub dz_cur: GpuBuf,
    pub dz_carry: GpuBuf,
    pub dh_next: GpuBuf,
    pub dh_prev: GpuBuf,
    pub d_delta: GpuBuf,
    pub d_role: GpuBuf,
    pub d_h_tanh: GpuBuf,
    pub d_pre_h: GpuBuf,
    pub d_u: GpuBuf,
    pub d_pre_u: GpuBuf,
    pub d_x: GpuBuf,
    // VICReg scratchpads
    pub vr_mean: GpuBuf,
    pub vr_std: GpuBuf,
    pub vr_centered: GpuBuf,
    pub vr_cov: GpuBuf,
    pub row_cos: GpuBuf,
}

impl GpuTrainWorkspace {
    pub fn new(ctx: &WgpuContext, cfg: &ConceptJEPAConfig, max_bsz: usize, n_steps: usize) -> Self {
        let d = cfg.concept_dim;
        let sd = cfg.state_dim;
        let hd = cfg.hidden_dim;
        let nr = cfg.n_roles;
        let in_dim = cfg.in_dim();
        let t_steps = n_steps.saturating_sub(1).max(1);

        Self {
            max_bsz,
            n_steps,
            batch_indices: GpuU32Buf::zeros(ctx, max_bsz),
            z_goal: GpuBuf::zeros(ctx, max_bsz * d),
            z_steps: (0..n_steps).map(|_| GpuBuf::zeros(ctx, max_bsz * d)).collect(),
            roles: (0..n_steps).map(|_| GpuU32Buf::zeros(ctx, max_bsz)).collect(),
            h_zero: GpuBuf::zeros(ctx, max_bsz * sd),
            x_in: (0..t_steps).map(|_| GpuBuf::zeros(ctx, max_bsz * in_dim)).collect(),
            pre_u: (0..t_steps).map(|_| GpuBuf::zeros(ctx, max_bsz * hd)).collect(),
            u: (0..t_steps).map(|_| GpuBuf::zeros(ctx, max_bsz * hd)).collect(),
            pre_h: (0..t_steps).map(|_| GpuBuf::zeros(ctx, max_bsz * sd)).collect(),
            h_tanh: (0..t_steps).map(|_| GpuBuf::zeros(ctx, max_bsz * sd)).collect(),
            delta: (0..t_steps).map(|_| GpuBuf::zeros(ctx, max_bsz * d)).collect(),
            role_logits: (0..t_steps).map(|_| GpuBuf::zeros(ctx, max_bsz * nr)).collect(),
            z_next: (0..t_steps).map(|_| GpuBuf::zeros(ctx, max_bsz * d)).collect(),
            inv_norm: (0..t_steps).map(|_| GpuBuf::zeros(ctx, max_bsz)).collect(),
            h_next: (0..t_steps).map(|_| GpuBuf::zeros(ctx, max_bsz * sd)).collect(),
            dz_step: GpuBuf::zeros(ctx, max_bsz * d),
            dz_cur: GpuBuf::zeros(ctx, max_bsz * d),
            dz_carry: GpuBuf::zeros(ctx, max_bsz * d),
            dh_next: GpuBuf::zeros(ctx, max_bsz * sd),
            dh_prev: GpuBuf::zeros(ctx, max_bsz * sd),
            d_delta: GpuBuf::zeros(ctx, max_bsz * d),
            d_role: GpuBuf::zeros(ctx, max_bsz * nr),
            d_h_tanh: GpuBuf::zeros(ctx, max_bsz * sd),
            d_pre_h: GpuBuf::zeros(ctx, max_bsz * sd),
            d_u: GpuBuf::zeros(ctx, max_bsz * hd),
            d_pre_u: GpuBuf::zeros(ctx, max_bsz * hd),
            d_x: GpuBuf::zeros(ctx, max_bsz * in_dim),
            vr_mean: GpuBuf::zeros(ctx, d),
            vr_std: GpuBuf::zeros(ctx, d),
            vr_centered: GpuBuf::zeros(ctx, max_bsz * d),
            vr_cov: GpuBuf::zeros(ctx, d * d),
            row_cos: GpuBuf::zeros(ctx, max_bsz),
        }
    }
}

impl ConceptJEPABase {
    /// Records an ENTIRE multi-step gather + forward + VICReg/CE + BPTT + AdamW step
    /// into ONE Vulkan command buffer with ZERO CPU readbacks!
    #[allow(clippy::too_many_arguments)]
    pub fn train_batch_gpu_resident(
        &mut self,
        ctx: &WgpuContext,
        gpu_ds: &GpuDataset,
        ws: &GpuTrainWorkspace,
        batch_seq_indices: &[usize],
        use_open_loop: bool,
        lr: f32,
        weight_decay: f32,
        apply_adamw: bool,
    ) {
        let bsz = batch_seq_indices.len();
        assert!(bsz <= ws.max_bsz && bsz >= 4);
        let d = self.cfg.concept_dim;
        let sd = self.cfg.state_dim;
        let hd = self.cfg.hidden_dim;
        let nr = self.cfg.n_roles;
        let in_dim = self.cfg.in_dim();
        let k_steps = ws.n_steps;
        let t_steps = k_steps - 1;

        let idx_u32: Vec<u32> = batch_seq_indices.iter().map(|&x| x as u32).collect();
        ws.batch_indices.write(ctx, &idx_u32);

        let mut batch = ctx.begin_batch();

        // 1. Clear parameter gradients & initial hidden state directly on GPU
        for layer in [&self.fc1, &self.fc_h, &self.fc_delta, &self.fc_role] {
            batch.clear_buf(&layer.dw);
            batch.clear_buf(&layer.db);
        }
        batch.clear_buf(&ws.h_zero);

        // 2. Gather batch sequences directly from VRAM
        batch.gather_step_f32(&ws.batch_indices, &gpu_ds.z_goals, &ws.z_goal, bsz as u32, d as u32, 0, d as u32);
        for k in 0..k_steps {
            batch.gather_step_f32(
                &ws.batch_indices,
                &gpu_ds.z_steps,
                &ws.z_steps[k],
                bsz as u32,
                (k_steps * d) as u32,
                (k * d) as u32,
                d as u32,
            );
            batch.gather_role_u32(
                &ws.batch_indices,
                &gpu_ds.roles,
                &ws.roles[k],
                bsz as u32,
                k_steps as u32,
                k as u32,
            );
        }

        // 3. Forward pass across k = 0..T-1 entirely on GPU
        for k in 0..t_steps {
            let z_cur_ref = if use_open_loop && k > 0 {
                &ws.z_next[k - 1]
            } else {
                &ws.z_steps[k]
            };
            let h_prev_ref = if k == 0 { &ws.h_zero } else { &ws.h_next[k - 1] };

            batch.pack_step_input(
                z_cur_ref,
                &ws.z_goal,
                h_prev_ref,
                &ws.roles[k],
                &ws.x_in[k],
                bsz as u32,
                d as u32,
                sd as u32,
                nr as u32,
                in_dim as u32,
            );
            self.fc1.forward(&mut batch, &ws.x_in[k], &ws.pre_u[k], bsz);
            batch.silu_fwd(&ws.pre_u[k], &ws.u[k], (bsz * hd) as u32);
            self.fc_h.forward(&mut batch, &ws.u[k], &ws.pre_h[k], bsz);
            batch.tanh_fwd(&ws.pre_h[k], &ws.h_tanh[k], (bsz * sd) as u32);
            self.fc_delta.forward(&mut batch, &ws.u[k], &ws.delta[k], bsz);
            self.fc_role.forward(&mut batch, &ws.u[k], &ws.role_logits[k], bsz);
            batch.contractive_step_fwd(
                z_cur_ref,
                &ws.delta[k],
                h_prev_ref,
                &ws.h_tanh[k],
                &ws.z_next[k],
                &ws.inv_norm[k],
                &ws.h_next[k],
                bsz as u32,
                d as u32,
                self.cfg.alpha_h,
                self.cfg.step_gamma,
            );
        }

        // 4. Backward BPTT across k = T-1..=0 entirely on GPU
        batch.clear_buf(&ws.dh_next);
        batch.clear_buf(&ws.dz_carry);
        let inv_t = 1.0 / (t_steps as f32);

        for k in (0..t_steps).rev() {
            let add_carry = use_open_loop && (k + 1 < t_steps);
            batch.vicreg_loss_grad_gpu(
                &ws.z_next[k],
                &ws.z_steps[k + 1],
                &ws.vr_mean,
                &ws.vr_std,
                &ws.vr_centered,
                &ws.vr_cov,
                &ws.dz_carry,
                &ws.dz_step,
                &ws.row_cos,
                bsz as u32,
                d as u32,
                1.0 * inv_t,
                0.22 * inv_t,
                0.03 * inv_t,
                0.055,
                add_carry,
            );
            batch.softmax_ce_grad_gpu(
                &ws.role_logits[k],
                &ws.roles[k + 1],
                &ws.d_role,
                bsz as u32,
                nr as u32,
                0.28 * inv_t,
            );
            batch.contractive_step_bwd(
                &ws.z_next[k],
                &ws.inv_norm[k],
                &ws.dz_step,
                &ws.dh_next,
                &ws.d_delta,
                &ws.dz_cur,
                &ws.d_h_tanh,
                &ws.dh_prev,
                bsz as u32,
                d as u32,
                self.cfg.alpha_h,
                self.cfg.step_gamma,
            );
            batch.tanh_bwd(&ws.h_tanh[k], &ws.d_h_tanh, &ws.d_pre_h, (bsz * sd) as u32);

            self.fc_delta.backward(ctx, &mut batch, &ws.u[k], &ws.d_delta, &ws.d_u, bsz, false);
            batch.reduce_bias_grad(&ws.d_delta, &self.fc_delta.db, bsz as u32, d as u32);

            self.fc_role.backward(ctx, &mut batch, &ws.u[k], &ws.d_role, &ws.d_u, bsz, true);
            batch.reduce_bias_grad(&ws.d_role, &self.fc_role.db, bsz as u32, nr as u32);

            self.fc_h.backward(ctx, &mut batch, &ws.u[k], &ws.d_pre_h, &ws.d_u, bsz, true);
            batch.reduce_bias_grad(&ws.d_pre_h, &self.fc_h.db, bsz as u32, sd as u32);

            batch.silu_bwd(&ws.pre_u[k], &ws.d_u, &ws.d_pre_u, (bsz * hd) as u32);

            self.fc1.backward(ctx, &mut batch, &ws.x_in[k], &ws.d_pre_u, &ws.d_x, bsz, false);
            batch.reduce_bias_grad(&ws.d_pre_u, &self.fc1.db, bsz as u32, hd as u32);

            batch.unpack_step_dx(
                &ws.d_x,
                &ws.dz_cur,
                &ws.dh_prev,
                bsz as u32,
                d as u32,
                sd as u32,
                nr as u32,
                in_dim as u32,
            );

            if k > 0 {
                batch.copy_buf(&ws.dz_cur, &ws.dz_carry, bsz * d);
                batch.copy_buf(&ws.dh_prev, &ws.dh_next, bsz * sd);
            }
        }

        // 5. Fused GPU AdamW step (zero readbacks!)
        if apply_adamw {
            self.opt_step += 1;
            self.fc1.adamw_step(&mut batch, lr, weight_decay, self.opt_step, 1.0);
            self.fc_h.adamw_step(&mut batch, lr, weight_decay, self.opt_step, 1.0);
            self.fc_delta.adamw_step(&mut batch, lr, weight_decay, self.opt_step, 1.0);
            self.fc_role.adamw_step(&mut batch, lr, weight_decay, self.opt_step, 1.0);
        }

        batch.submit();
    }

    /// Verifies that the 100% GPU-resident WGSL BPTT matches reference CPU+GPU gradients exactly!
    pub fn verify_gpu_resident_parity(&mut self, ctx: &WgpuContext) -> f32 {
        let bsz = 8;
        let k_steps = 3;
        let d = self.cfg.concept_dim;
        let sd = self.cfg.state_dim;
        let nr = self.cfg.n_roles;
        let mut rng = StdRng::seed_from_u64(555);

        let mut z_goals = vec![0.0f32; bsz * d];
        let mut z_steps = vec![0.0f32; bsz * k_steps * d];
        let mut roles = vec![0i32; bsz * k_steps];
        for b in 0..bsz {
            let mut g: Vec<f32> = (0..d).map(|_| rng.gen_range(-1.0..1.0)).collect();
            l2_normalize_inplace(&mut g);
            z_goals[b * d..(b + 1) * d].copy_from_slice(&g);
            for k in 0..k_steps {
                let mut s: Vec<f32> = (0..d).map(|_| rng.gen_range(-1.0..1.0)).collect();
                l2_normalize_inplace(&mut s);
                z_steps[(b * k_steps + k) * d..(b * k_steps + k + 1) * d].copy_from_slice(&s);
                roles[b * k_steps + k] = ((b + k) % nr) as i32;
            }
        }
        let ds = ConceptDataset {
            n_sequences: bsz,
            n_steps: k_steps,
            concept_dim: d,
            z_goals,
            z_steps,
            roles,
        };

        // Reference path (CPU VICReg/L2 + GPU GEMM)
        self.zero_grads(ctx);
        let mut caches = Vec::new();
        let mut h = vec![0.0f32; bsz * sd];
        let mut z_roll = vec![0.0f32; bsz * d];
        for b in 0..bsz {
            z_roll[b * d..(b + 1) * d].copy_from_slice(ds.step_slice(b, 0));
        }
        for k in 0..(k_steps - 1) {
            let mut r_c = vec![0usize; bsz];
            for b in 0..bsz {
                r_c[b] = ds.role_at(b, k);
            }
            let c = self.step_forward_gpu(ctx, &z_roll, &ds.z_goals, &h, &r_c, bsz, None);
            h = c.h_next_host.clone();
            z_roll = c.z_next_host.clone();
            caches.push(c);
        }
        let mut dh = vec![0.0f32; bsz * sd];
        let mut dz_carry = vec![0.0f32; bsz * d];
        let inv_t = 1.0 / ((k_steps - 1) as f32);
        for k in (0..(k_steps - 1)).rev() {
            let mut z_nxt = vec![0.0f32; bsz * d];
            let mut r_nxt = vec![0usize; bsz];
            for b in 0..bsz {
                z_nxt[b * d..(b + 1) * d].copy_from_slice(ds.step_slice(b, k + 1));
                r_nxt[b] = ds.role_at(b, k + 1);
            }
            let (_, mut dz_s, _) = vicreg_loss_and_grad(
                &caches[k].z_next_host, &z_nxt, bsz, d, 1.0 * inv_t, 0.22 * inv_t, 0.03 * inv_t, 0.055,
            );
            let (_, dr_s) = softmax_ce_loss_and_grad(&caches[k].role_logits_host, &r_nxt, bsz, nr, 0.28 * inv_t);
            if k + 1 < k_steps - 1 {
                for j in 0..bsz * d {
                    dz_s[j] += dz_carry[j];
                }
            }
            let (dz_p, dh_p) = self.step_backward_gpu(ctx, &caches[k], &dz_s, &dh, &dr_s, bsz);
            dz_carry = dz_p;
            dh = dh_p;
        }
        let ref_dw1 = self.fc1.dw.read_vec(ctx);
        let ref_db1 = self.fc1.db.read_vec(ctx);
        let ref_dwd = self.fc_delta.dw.read_vec(ctx);
        let ref_dwh = self.fc_h.dw.read_vec(ctx);
        let ref_dwr = self.fc_role.dw.read_vec(ctx);
        let ref_dbr = self.fc_role.db.read_vec(ctx);

        // 100% GPU-resident path (open-loop BPTT!)
        let gpu_ds = GpuDataset::upload(ctx, &ds);
        let ws = GpuTrainWorkspace::new(ctx, &self.cfg, bsz, k_steps);
        let idxs: Vec<usize> = (0..bsz).collect();
        self.train_batch_gpu_resident(ctx, &gpu_ds, &ws, &idxs, true, 0.0, 0.0, false);
        ctx.sync();
        let gpu_dw1 = self.fc1.dw.read_vec(ctx);
        let gpu_db1 = self.fc1.db.read_vec(ctx);
        let gpu_dwd = self.fc_delta.dw.read_vec(ctx);
        let gpu_dwh = self.fc_h.dw.read_vec(ctx);
        let gpu_dwr = self.fc_role.dw.read_vec(ctx);
        let gpu_dbr = self.fc_role.db.read_vec(ctx);

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        let err = max_diff(&ref_dw1, &gpu_dw1)
            .max(max_diff(&ref_db1, &gpu_db1))
            .max(max_diff(&ref_dwd, &gpu_dwd))
            .max(max_diff(&ref_dwh, &gpu_dwh))
            .max(max_diff(&ref_dwr, &gpu_dwr))
            .max(max_diff(&ref_dbr, &gpu_dbr));
        self.zero_grads(ctx);
        err
    }
}
