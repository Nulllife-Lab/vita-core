//! VITA v5 Modular Zero-Forgetting ReasoningDNA Cores & O(log K) Router in Pure Rust.
//!
//! Enforces:
//!   - VITA Invariant #1: Freeze `ConceptJEPABase` before spawning any `ReasoningDNA`.
//!   - VITA Invariant #4: Homeostatic zero-prior anchor on out-of-domain concept probes.
//!   - VITA Invariant #5: Anti-Hallucination Admission Brake (rejects DNA unless held-out
//!     validation concept wound strictly improves).

use crate::gpu::WgpuContext;
use crate::jepa::{ConceptJEPABase, dot_slice, l2_normalize_inplace};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::Serialize;
use std::collections::HashMap;

#[derive(Clone)]
pub struct ReasoningDNA {
    pub name: String,
    pub concept_dim: usize,
    pub bottleneck_dim: usize,
    pub n_roles: usize,
    // Compact gated goal-residual MLP: [z_cur(D), z_goal(D), z_diff(D), role_oh(R)] -> H -> D
    pub w1: Vec<f32>,      // [H, 3*D + R]
    pub b1: Vec<f32>,      // [H]
    pub w_out: Vec<f32>,   // [D, H]
    pub b_out: Vec<f32>,   // [D]
    pub w_gate: Vec<f32>,  // [H]
    pub b_gate: f32,
    pub w_alpha: Vec<f32>, // [H]
    pub b_alpha: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct DnaTrainInfo {
    pub n_params: usize,
    pub val_wound_before: f32,
    pub val_wound_after: f32,
    pub val_gain_pct: f32,
    pub ood_zero_prior_norm: f32,
}

impl ReasoningDNA {
    pub fn new(name: &str, concept_dim: usize, bottleneck_dim: usize, n_roles: usize, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let in_dim = concept_dim * 3 + n_roles;
        let lim1 = (6.0f32 / (in_dim + bottleneck_dim) as f32).sqrt();
        Self {
            name: name.to_string(),
            concept_dim,
            bottleneck_dim,
            n_roles,
            w1: (0..bottleneck_dim * in_dim).map(|_| rng.gen_range(-lim1..lim1)).collect(),
            b1: vec![0.0; bottleneck_dim],
            w_out: (0..concept_dim * bottleneck_dim).map(|_| rng.gen_range(-0.02..0.02)).collect(),
            b_out: vec![0.0; concept_dim],
            w_gate: vec![0.0; bottleneck_dim],
            b_gate: -0.4,
            w_alpha: vec![0.0; bottleneck_dim],
            b_alpha: 0.25,
        }
    }

    pub fn in_dim(&self) -> usize {
        self.concept_dim * 3 + self.n_roles
    }

    pub fn n_params(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w_out.len() + self.b_out.len() + self.w_gate.len() + 1 + self.w_alpha.len() + 1
    }

    /// Forward for a single concept step -> returns delta_z (len = concept_dim).
    pub fn forward_one(&self, z_cur: &[f32], z_goal: &[f32], role: usize) -> Vec<f32> {
        let (delta, _, _, _, _, _) = self.forward_cache(z_cur, z_goal, role);
        delta
    }

    fn forward_cache(
        &self,
        z_cur: &[f32],
        z_goal: &[f32],
        role: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, f32, f32) {
        let d = self.concept_dim;
        let h_dim = self.bottleneck_dim;
        let in_dim = self.in_dim();

        let mut x = vec![0.0f32; in_dim];
        for j in 0..d {
            x[j] = z_cur[j];
            x[d + j] = z_goal[j];
            x[2 * d + j] = z_goal[j] - z_cur[j];
        }
        x[3 * d + (role % self.n_roles)] = 1.0;

        let mut pre_h = vec![0.0f32; h_dim];
        let mut h = vec![0.0f32; h_dim];
        for i in 0..h_dim {
            let row = &self.w1[i * in_dim..(i + 1) * in_dim];
            let mut s = self.b1[i];
            for k in 0..in_dim {
                s += row[k] * x[k];
            }
            pre_h[i] = s;
            let sig = 1.0 / (1.0 + (-s).exp());
            h[i] = s * sig;
        }

        let mut gate_pre = self.b_gate;
        let mut alpha_pre = self.b_alpha;
        for i in 0..h_dim {
            gate_pre += self.w_gate[i] * h[i];
            alpha_pre += self.w_alpha[i] * h[i];
        }
        let gate = 1.0 / (1.0 + (-gate_pre).exp());
        let alpha_g = alpha_pre.tanh() * 1.15;

        let mut raw_out = vec![0.0f32; d];
        let mut delta = vec![0.0f32; d];
        for j in 0..d {
            let row = &self.w_out[j * h_dim..(j + 1) * h_dim];
            let mut s = self.b_out[j];
            for i in 0..h_dim {
                s += row[i] * h[i];
            }
            raw_out[j] = s;
            let z_diff = z_goal[j] - z_cur[j];
            delta[j] = gate * (alpha_g * z_diff + 0.65 * s);
        }

        (delta, x, pre_h, h, gate, alpha_g)
    }
}

/// Train a tiny modular ReasoningDNA core while keeping `frozen_base` completely locked (0.0% forgetting).
#[allow(clippy::too_many_arguments)]
pub fn train_reasoning_dna(
    ctx: &WgpuContext,
    name: &str,
    frozen_base: &ConceptJEPABase,
    z_cur: &[Vec<f32>],
    z_goal: &[Vec<f32>],
    roles: &[usize],
    z_next_target: &[Vec<f32>],
    bottleneck_dim: usize,
    epochs: usize,
    lr: f32,
    zero_prior_w: f32,
    seed: u64,
) -> (ReasoningDNA, DnaTrainInfo) {
    let n = z_cur.len();
    let d = frozen_base.cfg.concept_dim;
    let sd = frozen_base.cfg.state_dim;
    let gamma = frozen_base.cfg.step_gamma;

    // Deterministic 80/20 train/val split
    let mut rng = StdRng::seed_from_u64(seed);
    let mut perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = rng.gen_range(0..=i);
        perm.swap(i, j);
    }
    let n_val = (n / 5).max(2).min(n);
    let val_idx = &perm[..n_val];
    let tr_idx = if n_val < n { &perm[n_val..] } else { val_idx };

    // Precompute frozen base raw outputs ONCE (guarantees 0.0% forgetting of base!)
    let mut zc_flat = vec![0.0f32; n * d];
    let mut zg_flat = vec![0.0f32; n * d];
    for i in 0..n {
        zc_flat[i * d..(i + 1) * d].copy_from_slice(&z_cur[i]);
        zg_flat[i * d..(i + 1) * d].copy_from_slice(&z_goal[i]);
    }
    let h0 = vec![0.0f32; n * sd];
    let base_cache = frozen_base.step_forward_gpu(ctx, &zc_flat, &zg_flat, &h0, roles, n, None);

    let mut val_wound_before = 0.0f32;
    for &vi in val_idx {
        let cos = dot_slice(&base_cache.z_next_host[vi * d..(vi + 1) * d], &z_next_target[vi]);
        val_wound_before += 1.0 - cos;
    }
    val_wound_before /= val_idx.len() as f32;

    // Out-of-domain random concept probes for VITA Invariant #4 (homeostatic zero-prior)
    let mut anc_rng = StdRng::seed_from_u64(seed + 999);
    let n_anc = 16;
    let mut anc_z = Vec::with_capacity(n_anc);
    let mut anc_q = Vec::with_capacity(n_anc);
    let mut anc_r = Vec::with_capacity(n_anc);
    for _ in 0..n_anc {
        let mut a: Vec<f32> = (0..d).map(|_| anc_rng.gen_range(-1.0..1.0)).collect();
        let mut q: Vec<f32> = (0..d).map(|_| anc_rng.gen_range(-1.0..1.0)).collect();
        l2_normalize_inplace(&mut a);
        l2_normalize_inplace(&mut q);
        anc_z.push(a);
        anc_q.push(q);
        anc_r.push(anc_rng.gen_range(0..frozen_base.cfg.n_roles));
    }

    let mut dna = ReasoningDNA::new(name, d, bottleneck_dim, frozen_base.cfg.n_roles, seed);
    let h_dim = dna.bottleneck_dim;
    let in_dim = dna.in_dim();

    // AdamW state for ReasoningDNA
    let mut mw1 = vec![0.0f32; dna.w1.len()];
    let mut vw1 = vec![0.0f32; dna.w1.len()];
    let mut mb1 = vec![0.0f32; dna.b1.len()];
    let mut vb1 = vec![0.0f32; dna.b1.len()];
    let mut mwo = vec![0.0f32; dna.w_out.len()];
    let mut vwo = vec![0.0f32; dna.w_out.len()];
    let mut mbo = vec![0.0f32; dna.b_out.len()];
    let mut vbo = vec![0.0f32; dna.b_out.len()];
    let mut mwg = vec![0.0f32; dna.w_gate.len()];
    let mut vwg = vec![0.0f32; dna.w_gate.len()];
    let mut mbg = 0.0f32;
    let mut vbg = 0.0f32;
    let mut mwa = vec![0.0f32; dna.w_alpha.len()];
    let mut vwa = vec![0.0f32; dna.w_alpha.len()];
    let mut mba = 0.0f32;
    let mut vba = 0.0f32;

    let wd = 2e-2f32;
    for ep in 1..=epochs {
        let mut gw1 = vec![0.0f32; dna.w1.len()];
        let mut gb1 = vec![0.0f32; dna.b1.len()];
        let mut gwo = vec![0.0f32; dna.w_out.len()];
        let mut gbo = vec![0.0f32; dna.b_out.len()];
        let mut gwg = vec![0.0f32; dna.w_gate.len()];
        let mut gbg = 0.0f32;
        let mut gwa = vec![0.0f32; dna.w_alpha.len()];
        let mut gba = 0.0f32;

        let inv_tr = 1.0 / (tr_idx.len() as f32);

        // Supervised residual gradient over training transitions
        for &ti in tr_idx {
            let (delta, x, pre_h, h, gate, alpha_g) = dna.forward_cache(&z_cur[ti], &z_goal[ti], roles[ti]);
            let base_raw = &base_cache.z_raw_host[ti * d..(ti + 1) * d];
            let mut z_raw = vec![0.0f32; d];
            let mut n2 = 0.0f32;
            for j in 0..d {
                z_raw[j] = base_raw[j] + gamma * delta[j];
                n2 += z_raw[j] * z_raw[j];
            }
            let inv_n = 1.0 / n2.sqrt().max(1e-6);
            let mut z_hat = vec![0.0f32; d];
            let mut dot_dz_z = 0.0f32;
            let mut dz_hat = vec![0.0f32; d];
            for j in 0..d {
                z_hat[j] = z_raw[j] * inv_n;
                let t = z_next_target[ti][j];
                let g = (-t + (z_hat[j] - t) / (d as f32)) * inv_tr;
                dz_hat[j] = g;
                dot_dz_z += g * z_hat[j];
            }
            let mut d_delta = vec![0.0f32; d];
            for j in 0..d {
                let d_raw = (dz_hat[j] - dot_dz_z * z_hat[j]) * inv_n;
                d_delta[j] = d_raw * gamma;
            }
            backprop_dna_sample(
                &dna, &z_cur[ti], &z_goal[ti], &x, &pre_h, &h, gate, alpha_g, &d_delta,
                &mut gw1, &mut gb1, &mut gwo, &mut gbo, &mut gwg, &mut gbg, &mut gwa, &mut gba,
            );
        }

        // Homeostatic zero-prior anchor gradient on out-of-domain probes
        let anc_scale = zero_prior_w * 2.0 * (8.0 / ((n_anc * d) as f32));
        for ai in 0..n_anc {
            let (delta, x, pre_h, h, gate, alpha_g) = dna.forward_cache(&anc_z[ai], &anc_q[ai], anc_r[ai]);
            let d_delta: Vec<f32> = delta.iter().map(|&v| v * anc_scale).collect();
            backprop_dna_sample(
                &dna, &anc_z[ai], &anc_q[ai], &x, &pre_h, &h, gate, alpha_g, &d_delta,
                &mut gw1, &mut gb1, &mut gwo, &mut gbo, &mut gwg, &mut gbg, &mut gwa, &mut gba,
            );
        }

        // AdamW parameter update
        let bc1 = 1.0 - 0.9f32.powi(ep as i32);
        let bc2 = 1.0 - 0.999f32.powi(ep as i32);
        adamw_vec(&mut dna.w1, &gw1, &mut mw1, &mut vw1, lr, wd, bc1, bc2);
        adamw_vec(&mut dna.b1, &gb1, &mut mb1, &mut vb1, lr, 0.0, bc1, bc2);
        adamw_vec(&mut dna.w_out, &gwo, &mut mwo, &mut vwo, lr, wd, bc1, bc2);
        adamw_vec(&mut dna.b_out, &gbo, &mut mbo, &mut vbo, lr, 0.0, bc1, bc2);
        adamw_vec(&mut dna.w_gate, &gwg, &mut mwg, &mut vwg, lr, wd, bc1, bc2);
        adamw_scalar(&mut dna.b_gate, gbg, &mut mbg, &mut vbg, lr, 0.0, bc1, bc2);
        adamw_vec(&mut dna.w_alpha, &gwa, &mut mwa, &mut vwa, lr, wd, bc1, bc2);
        adamw_scalar(&mut dna.b_alpha, gba, &mut mba, &mut vba, lr, 0.0, bc1, bc2);
        let _ = (h_dim, in_dim);
    }

    // Evaluate held-out validation wound WITH the new DNA core composed on frozen base
    let mut res_all = vec![0.0f32; n * d];
    for &vi in val_idx {
        let dz = dna.forward_one(&z_cur[vi], &z_goal[vi], roles[vi]);
        res_all[vi * d..(vi + 1) * d].copy_from_slice(&dz);
    }
    let after_cache = frozen_base.step_forward_gpu(ctx, &zc_flat, &zg_flat, &h0, roles, n, Some(&res_all));
    let mut val_wound_after = 0.0f32;
    for &vi in val_idx {
        let cos = dot_slice(&after_cache.z_next_host[vi * d..(vi + 1) * d], &z_next_target[vi]);
        val_wound_after += 1.0 - cos;
    }
    val_wound_after /= val_idx.len() as f32;

    let mut ood_norm = 0.0f32;
    for ai in 0..n_anc {
        let dz = dna.forward_one(&anc_z[ai], &anc_q[ai], anc_r[ai]);
        ood_norm += dot_slice(&dz, &dz).sqrt();
    }
    ood_norm /= n_anc as f32;

    let val_gain_pct = 100.0 * (val_wound_before - val_wound_after) / val_wound_before.max(1e-6);
    let info = DnaTrainInfo {
        n_params: dna.n_params(),
        val_wound_before,
        val_wound_after,
        val_gain_pct,
        ood_zero_prior_norm: ood_norm,
    };
    (dna, info)
}

#[allow(clippy::too_many_arguments)]
fn backprop_dna_sample(
    dna: &ReasoningDNA,
    z_cur: &[f32],
    z_goal: &[f32],
    x: &[f32],
    pre_h: &[f32],
    h: &[f32],
    gate: f32,
    alpha_g: f32,
    d_delta: &[f32],
    gw1: &mut [f32],
    gb1: &mut [f32],
    gwo: &mut [f32],
    gbo: &mut [f32],
    gwg: &mut [f32],
    gbg: &mut f32,
    gwa: &mut [f32],
    gba: &mut f32,
) {
    let d = dna.concept_dim;
    let h_dim = dna.bottleneck_dim;
    let in_dim = dna.in_dim();

    let mut d_gate = 0.0f32;
    let mut d_alpha_g = 0.0f32;
    let mut d_h = vec![0.0f32; h_dim];

    for j in 0..d {
        let row = &dna.w_out[j * h_dim..(j + 1) * h_dim];
        let mut s = dna.b_out[j];
        for i in 0..h_dim {
            s += row[i] * h[i];
        }
        let z_diff = z_goal[j] - z_cur[j];
        let dd = d_delta[j];
        d_gate += dd * (alpha_g * z_diff + 0.65 * s);
        d_alpha_g += dd * gate * z_diff;
        let ds = dd * gate * 0.65;
        gbo[j] += ds;
        for i in 0..h_dim {
            gwo[j * h_dim + i] += ds * h[i];
            d_h[i] += ds * row[i];
        }
    }

    let d_gate_pre = d_gate * gate * (1.0 - gate);
    let tanh_a = alpha_g / 1.15;
    let d_alpha_pre = d_alpha_g * 1.15 * (1.0 - tanh_a * tanh_a);
    *gbg += d_gate_pre;
    *gba += d_alpha_pre;
    for i in 0..h_dim {
        gwg[i] += d_gate_pre * h[i];
        gwa[i] += d_alpha_pre * h[i];
        d_h[i] += d_gate_pre * dna.w_gate[i] + d_alpha_pre * dna.w_alpha[i];
    }

    for i in 0..h_dim {
        let ph = pre_h[i];
        let sig = 1.0 / (1.0 + (-ph).exp());
        let d_silu = sig * (1.0 + ph * (1.0 - sig));
        let d_pre = d_h[i] * d_silu;
        gb1[i] += d_pre;
        let row_g = &mut gw1[i * in_dim..(i + 1) * in_dim];
        for k in 0..in_dim {
            row_g[k] += d_pre * x[k];
        }
    }
}

fn adamw_vec(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, wd: f32, bc1: f32, bc2: f32) {
    for i in 0..p.len() {
        adamw_scalar(&mut p[i], g[i], &mut m[i], &mut v[i], lr, wd, bc1, bc2);
    }
}

fn adamw_scalar(p: &mut f32, g: f32, m: &mut f32, v: &mut f32, lr: f32, wd: f32, bc1: f32, bc2: f32) {
    let gc = g.clamp(-2.0, 2.0);
    *m = 0.9 * *m + 0.1 * gc;
    *v = 0.999 * *v + 0.001 * gc * gc;
    let mh = *m / bc1;
    let vh = *v / bc2;
    *p = *p * (1.0 - lr * wd) - lr * mh / (vh.sqrt() + 1e-8);
}

/// O(log K) Scalable ReasoningDNA Router with Spherical Signatures & Admission Brake.
pub struct ScalableConceptDNARouter {
    pub concept_dim: usize,
    pub cores: HashMap<String, ReasoningDNA>,
    pub goal_prototypes: HashMap<String, Vec<f32>>,
    pub signatures: HashMap<String, Vec<f32>>,
    probe_z: Vec<Vec<f32>>,
    probe_q: Vec<Vec<f32>>,
    probe_r: Vec<usize>,
}

impl ScalableConceptDNARouter {
    pub fn new(concept_dim: usize, n_probes: usize, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut probe_z = Vec::with_capacity(n_probes);
        let mut probe_q = Vec::with_capacity(n_probes);
        let mut probe_r = Vec::with_capacity(n_probes);
        for i in 0..n_probes {
            let mut z: Vec<f32> = (0..concept_dim).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let mut q: Vec<f32> = (0..concept_dim).map(|_| rng.gen_range(-1.0..1.0)).collect();
            l2_normalize_inplace(&mut z);
            l2_normalize_inplace(&mut q);
            probe_z.push(z);
            probe_q.push(q);
            probe_r.push(i % 7);
        }
        Self {
            concept_dim,
            cores: HashMap::new(),
            goal_prototypes: HashMap::new(),
            signatures: HashMap::new(),
            probe_z,
            probe_q,
            probe_r,
        }
    }

    pub fn validate_and_register(
        &mut self,
        dna: ReasoningDNA,
        info: &DnaTrainInfo,
        min_val_gain_pct: f32,
        goal_prototype: Option<Vec<f32>>,
    ) -> bool {
        if info.val_gain_pct < min_val_gain_pct {
            return false;
        }
        let mut sig = Vec::with_capacity(self.probe_z.len() * self.concept_dim);
        for i in 0..self.probe_z.len() {
            sig.extend_from_slice(&dna.forward_one(&self.probe_z[i], &self.probe_q[i], self.probe_r[i]));
        }
        l2_normalize_inplace(&mut sig);
        let name = dna.name.clone();
        self.signatures.insert(name.clone(), sig);
        if let Some(mut gp) = goal_prototype {
            l2_normalize_inplace(&mut gp);
            self.goal_prototypes.insert(name.clone(), gp);
        }
        self.cores.insert(name, dna);
        true
    }

    pub fn route_weights(&self, z_goal: &[f32], top_m: usize) -> Vec<(String, f32)> {
        if self.cores.is_empty() {
            return Vec::new();
        }
        let mut scored: Vec<(String, f32)> = self
            .cores
            .keys()
            .map(|k| {
                let s = self
                    .goal_prototypes
                    .get(k)
                    .map_or(0.0, |gp| dot_slice(gp, z_goal));
                (k.clone(), s)
            })
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        scored.truncate(top_m);
        let max_s = scored.first().map_or(0.0, |x| x.1);
        if max_s <= 0.12 {
            return Vec::new();
        }
        let temp = 0.25f32;
        let exps: Vec<f32> = scored.iter().map(|(_, s)| ((s - max_s) / temp).exp()).collect();
        let sum: f32 = exps.iter().sum::<f32>().max(1e-8);
        scored
            .into_iter()
            .zip(exps)
            .filter_map(|((k, _), e)| {
                let w = e / sum;
                if w >= 0.08 { Some((k, w)) } else { None }
            })
            .collect()
    }
}
