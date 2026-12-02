//! VITA v5 Stage-2 Concept-Broca in Pure Rust + wgpu (Native Vulkan/DX12 Mamba-130M).
//!
//! Loads `state-spaces/mamba-130m-hf/model.safetensors` directly into GPU VRAM (frozen -> 0.0%
//! forgetting of base fluency!) and attaches:
//!   1. `ConceptPrefixProjectorGpu`: Maps (256-D Wernicke concept + 7-role one-hot) ->
//!      P=4 continuous soft concept tokens [4, 768] prepended to Mamba's input embeddings.
//!   2. `MambaOutLoRA`: Rank-16 LoRA adapters on `out_proj` across all 24 Mamba layers
//!      (`~0.88M` params) trained jointly with `ConceptPrefixProjectorGpu` (`~2.6M` params)
//!      via exact 24-layer GPU backpropagation on Vulkan!
//!   3. `O(1)`-per-token cached generation (`generate_from_concept`) using per-layer
//!      `conv_state[1536x4]` and `ssm_state[1536x16]` directly on GPU.

use crate::gpu::{CommandBatch, GpuBuf, GpuI32Buf, WgpuContext};
use crate::jepa::GpuLinear;
use crate::tokenizer::BpeTokenizer;
use rand::rngs::StdRng;
use rand::SeedableRng;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const D_MODEL: usize = 768;
pub const D_INNER: usize = 1536;
pub const D_STATE: usize = 16;
pub const DT_RANK: usize = 48;
pub const CONV_K: usize = 4;
pub const N_LAYERS: usize = 24;
pub const VOCAB_SIZE: usize = 50280;
pub const RMS_EPS: f32 = 1e-5;
pub const N_TAG: usize = 2;     // 2 continuous soft tokens per concept tag (key or query)
pub const MAX_SLOTS: usize = 4; // up to 3 fact-key slots + 1 query slot in a single batched GEMM
pub const LORA_R: usize = 16;
pub const LORA_ALPHA: f32 = 32.0;

pub struct ConceptSlot<'a> {
    pub z: &'a [f32],
    pub role_id: usize,  // 0 = episodic fact-key tag, 1..6 = query thought role tag
    pub style_id: usize, // 0=concise_engineer, 1=warm_mentor, 2=socratic_tutor, 3=neutral
    pub affect_id: usize, // 0=calm, 1=curious, 2=urgent
    pub seq_pos: usize,  // starting token index in sequence where N_TAG embeddings are injected
}

pub fn find_local_mamba_snapshot() -> Result<PathBuf, String> {
    let hub = Path::new("data/hf_cache/hub/models--state-spaces--mamba-130m-hf/snapshots");
    if !hub.exists() {
        return Err(format!("Local Mamba-130M cache not found at {}", hub.display()));
    }
    let mut snaps: Vec<PathBuf> = fs::read_dir(hub)
        .map_err(|e| e.to_string())?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_dir() && p.join("model.safetensors").exists())
        .collect();
    snaps.sort();
    snaps.pop().ok_or_else(|| "No model.safetensors snapshot found".to_string())
}

pub struct MambaLayerWeights {
    pub norm_w: GpuBuf,       // [768]
    pub in_proj_w: GpuBuf,    // [3072, 768]
    pub conv_w: GpuBuf,       // [1536, 4]
    pub conv_b: GpuBuf,       // [1536]
    pub x_proj_w: GpuBuf,     // [80, 1536]
    pub dt_proj_w: GpuBuf,    // [1536, 48]
    pub dt_proj_b: GpuBuf,    // [1536]
    pub a_log: GpuBuf,        // [1536, 16]
    pub d_vec: GpuBuf,        // [1536]
    pub out_proj_w: GpuBuf,   // [768, 1536]
    // Trainable Rank-16 LoRA on out_proj: delta = (LORA_ALPHA/LORA_R) * (y @ A^T) @ B^T
    pub lora_a: GpuLinear,    // [1536 -> 16] (bias unused)
    pub lora_b: GpuLinear,    // [16 -> 768]  (bias unused, init zero!)
}

pub struct ConceptPrefixProjectorGpu {
    pub in_dim: usize,  // 256 + 7 (role) + 4 (style) + 3 (affect) = 270
    pub hid_dim: usize, // 512
    pub n_tag: usize,   // 2 soft tokens per concept slot
    pub fc1: GpuLinear, // [270 -> 512] + SiLU
    pub fc2: GpuLinear, // [512 -> 2*768 = 1536]
    // Batched reusable buffers (up to MAX_SLOTS=4 slots per sequence!)
    pub x_in: GpuBuf,
    pub pre_h: GpuBuf,
    pub h: GpuBuf,
    pub prefix_out: GpuBuf, // [MAX_SLOTS, 2 * 768]
    pub d_h: GpuBuf,
    pub d_pre_h: GpuBuf,
    pub d_x: GpuBuf,
}

impl ConceptPrefixProjectorGpu {
    pub fn new(ctx: &WgpuContext, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let in_dim = 256 + 7 + 4 + 3;
        let hid_dim = 512;
        let out_dim = N_TAG * D_MODEL;
        let fc1 = GpuLinear::new(ctx, in_dim, hid_dim, 0.9, &mut rng);
        // Distinct initial projection scale so associative key/query tags carry strong signal into Mamba
        let fc2 = GpuLinear::new(ctx, hid_dim, out_dim, 0.25, &mut rng);
        Self {
            in_dim,
            hid_dim,
            n_tag: N_TAG,
            fc1,
            fc2,
            x_in: GpuBuf::zeros(ctx, MAX_SLOTS * in_dim),
            pre_h: GpuBuf::zeros(ctx, MAX_SLOTS * hid_dim),
            h: GpuBuf::zeros(ctx, MAX_SLOTS * hid_dim),
            prefix_out: GpuBuf::zeros(ctx, MAX_SLOTS * out_dim),
            d_h: GpuBuf::zeros(ctx, MAX_SLOTS * hid_dim),
            d_pre_h: GpuBuf::zeros(ctx, MAX_SLOTS * hid_dim),
            d_x: GpuBuf::zeros(ctx, MAX_SLOTS * in_dim),
        }
    }

    pub fn n_params(&self) -> usize {
        self.fc1.n_params() + self.fc2.n_params()
    }

    pub fn upload_slots(&self, ctx: &WgpuContext, slots: &[ConceptSlot<'_>]) {
        assert!(slots.len() <= MAX_SLOTS);
        let mut x = vec![0.0f32; slots.len() * self.in_dim];
        for (i, s) in slots.iter().enumerate() {
            let base = i * self.in_dim;
            x[base..base + 256].copy_from_slice(&s.z[..256]);
            x[base + 256 + (s.role_id % 7)] = 1.0;
            if s.role_id > 0 {
                // StyleProsodyDNA + Affect modulation on query thought slots!
                x[base + 263 + (s.style_id % 4)] = 1.0;
                x[base + 267 + (s.affect_id % 3)] = 1.0;
            }
        }
        ctx.queue.write_buffer(&self.x_in.buffer, 0, bytemuck::cast_slice(&x));
    }

    pub fn encode_forward(&self, batch: &mut CommandBatch<'_>, n_slots: usize) {
        self.fc1.forward(batch, &self.x_in, &self.pre_h, n_slots);
        batch.silu_fwd(&self.pre_h, &self.h, (n_slots * self.hid_dim) as u32);
        self.fc2.forward(batch, &self.h, &self.prefix_out, n_slots);
    }

    pub fn encode_backward(&self, ctx: &WgpuContext, batch: &mut CommandBatch<'_>, d_prefix: &GpuBuf, n_slots: usize) {
        self.fc2.backward(ctx, batch, &self.h, d_prefix, &self.d_h, n_slots, false);
        batch.reduce_bias_grad(d_prefix, &self.fc2.db, n_slots as u32, (self.n_tag * D_MODEL) as u32);
        batch.silu_bwd(&self.pre_h, &self.d_h, &self.d_pre_h, (n_slots * self.hid_dim) as u32);
        self.fc1.backward(ctx, batch, &self.x_in, &self.d_pre_h, &self.d_x, n_slots, false);
        batch.reduce_bias_grad(&self.d_pre_h, &self.fc1.db, n_slots as u32, self.hid_dim as u32);
    }

    pub fn clear_grads(&self, batch: &mut CommandBatch<'_>) {
        batch.clear_buf(&self.fc1.dw);
        batch.clear_buf(&self.fc1.db);
        batch.clear_buf(&self.fc2.dw);
        batch.clear_buf(&self.fc2.db);
    }

    pub fn adamw_step(&self, batch: &mut CommandBatch<'_>, lr: f32, wd: f32, step: u32, grad_scale: f32) {
        self.fc1.adamw_step(batch, lr, wd, step, grad_scale);
        self.fc2.adamw_step(batch, lr, wd, step, grad_scale);
    }
}

/// Per-layer saved forward activations for exact 24-layer GPU backpropagation.
pub struct LayerAct {
    pub x_in: GpuBuf,     // [max_L, 768]
    pub inv_rms: GpuBuf,  // [max_L]
    pub x_norm: GpuBuf,   // [max_L, 768]
    pub conv_pre: GpuBuf, // [max_L, 1536]
    pub u_silu: GpuBuf,   // [max_L, 1536]
    pub z_gate: GpuBuf,   // [max_L, 1536]
    pub dt_raw: GpuBuf,   // [max_L, 1536]
    pub b_mat: GpuBuf,    // [max_L, 16]
    pub c_mat: GpuBuf,    // [max_L, 16]
    pub y_ssm: GpuBuf,    // [max_L, 1536]
    pub h_all: GpuBuf,    // [max_L, 1536, 16]
    pub lora_mid: GpuBuf, // [max_L, 16]
}

pub struct MambaWorkspace {
    pub max_len: usize,
    pub layers: Vec<LayerAct>,
    pub x_final_in: GpuBuf,    // [max_L, 768]
    pub inv_rms_f: GpuBuf,     // [max_L]
    pub x_final_norm: GpuBuf,  // [max_L, 768]
    pub logits: GpuBuf,        // [max_L, 50280]
    pub d_logits: GpuBuf,      // [max_L, 50280]
    pub targets: GpuI32Buf,    // [max_L]
    pub losses: GpuBuf,        // [max_L]
    // Shared layer scratchpads
    pub xz_buf: GpuBuf,        // [max_L, 3072]
    pub x_branch: GpuBuf,      // [max_L, 1536]
    pub x_dbl: GpuBuf,         // [max_L, 80]
    pub dt_in: GpuBuf,         // [max_L, 48]
    pub out_tmp: GpuBuf,       // [max_L, 768]
    // Backward scratchpads
    pub d_x_cur: GpuBuf,       // [max_L, 768]
    pub d_x_norm: GpuBuf,      // [max_L, 768]
    pub d_y_ssm: GpuBuf,       // [max_L, 1536]
    pub d_lora_mid: GpuBuf,    // [max_L, 16]
    pub d_u: GpuBuf,           // [max_L, 1536]
    pub d_dt_raw: GpuBuf,      // [max_L, 1536]
    pub d_dt_in: GpuBuf,       // [max_L, 48]
    pub d_b: GpuBuf,           // [max_L, 16]
    pub d_c: GpuBuf,           // [max_L, 16]
    pub d_x_dbl: GpuBuf,       // [max_L, 80]
    pub d_b_full: GpuBuf,      // [max_L, 1536, 16]
    pub d_x_branch: GpuBuf,    // [max_L, 1536]
    pub d_z: GpuBuf,           // [max_L, 1536]
    pub d_xz: GpuBuf,          // [max_L, 3072]
    pub d_prefix: GpuBuf,      // [4, 768]
}

impl MambaWorkspace {
    pub fn new(ctx: &WgpuContext, max_len: usize) -> Self {
        let layers = (0..N_LAYERS)
            .map(|_| LayerAct {
                x_in: GpuBuf::zeros(ctx, max_len * D_MODEL),
                inv_rms: GpuBuf::zeros(ctx, max_len),
                x_norm: GpuBuf::zeros(ctx, max_len * D_MODEL),
                conv_pre: GpuBuf::zeros(ctx, max_len * D_INNER),
                u_silu: GpuBuf::zeros(ctx, max_len * D_INNER),
                z_gate: GpuBuf::zeros(ctx, max_len * D_INNER),
                dt_raw: GpuBuf::zeros(ctx, max_len * D_INNER),
                b_mat: GpuBuf::zeros(ctx, max_len * D_STATE),
                c_mat: GpuBuf::zeros(ctx, max_len * D_STATE),
                y_ssm: GpuBuf::zeros(ctx, max_len * D_INNER),
                h_all: GpuBuf::zeros(ctx, max_len * D_INNER * D_STATE),
                lora_mid: GpuBuf::zeros(ctx, max_len * LORA_R),
            })
            .collect();
        Self {
            max_len,
            layers,
            x_final_in: GpuBuf::zeros(ctx, max_len * D_MODEL),
            inv_rms_f: GpuBuf::zeros(ctx, max_len),
            x_final_norm: GpuBuf::zeros(ctx, max_len * D_MODEL),
            logits: GpuBuf::zeros(ctx, max_len * VOCAB_SIZE),
            d_logits: GpuBuf::zeros(ctx, max_len * VOCAB_SIZE),
            targets: GpuI32Buf::zeros(ctx, max_len),
            losses: GpuBuf::zeros(ctx, max_len),
            xz_buf: GpuBuf::zeros(ctx, max_len * 2 * D_INNER),
            x_branch: GpuBuf::zeros(ctx, max_len * D_INNER),
            x_dbl: GpuBuf::zeros(ctx, max_len * (DT_RANK + 2 * D_STATE)),
            dt_in: GpuBuf::zeros(ctx, max_len * DT_RANK),
            out_tmp: GpuBuf::zeros(ctx, max_len * D_MODEL),
            d_x_cur: GpuBuf::zeros(ctx, max_len * D_MODEL),
            d_x_norm: GpuBuf::zeros(ctx, max_len * D_MODEL),
            d_y_ssm: GpuBuf::zeros(ctx, max_len * D_INNER),
            d_lora_mid: GpuBuf::zeros(ctx, max_len * LORA_R),
            d_u: GpuBuf::zeros(ctx, max_len * D_INNER),
            d_dt_raw: GpuBuf::zeros(ctx, max_len * D_INNER),
            d_dt_in: GpuBuf::zeros(ctx, max_len * DT_RANK),
            d_b: GpuBuf::zeros(ctx, max_len * D_STATE),
            d_c: GpuBuf::zeros(ctx, max_len * D_STATE),
            d_x_dbl: GpuBuf::zeros(ctx, max_len * (DT_RANK + 2 * D_STATE)),
            d_b_full: GpuBuf::zeros(ctx, max_len * D_INNER * D_STATE),
            d_x_branch: GpuBuf::zeros(ctx, max_len * D_INNER),
            d_z: GpuBuf::zeros(ctx, max_len * D_INNER),
            d_xz: GpuBuf::zeros(ctx, max_len * 2 * D_INNER),
            d_prefix: GpuBuf::zeros(ctx, MAX_SLOTS * N_TAG * D_MODEL),
        }
    }
}

pub struct RustMambaConceptBroca {
    pub emb_host: Vec<f32>, // [50280, 768] for instant CPU token gather
    pub emb_gpu: GpuBuf,    // [50280, 768] tied lm_head on GPU
    pub norm_f_w: GpuBuf,   // [768]
    pub layers: Vec<MambaLayerWeights>,
    pub projector: ConceptPrefixProjectorGpu,
    pub tokenizer: BpeTokenizer,
    pub opt_step: u32,
}

impl RustMambaConceptBroca {
    pub fn load_from_hf_snapshot(ctx: &WgpuContext, snap_dir: &Path, seed: u64) -> Result<Self, String> {
        let tokenizer = BpeTokenizer::from_hf_json(snap_dir.join("tokenizer.json"))?;
        let raw = fs::read(snap_dir.join("model.safetensors"))
            .map_err(|e| format!("Failed to read Mamba safetensors: {}", e))?;
        let st = SafeTensors::deserialize(&raw).map_err(|e| e.to_string())?;

        let get_f32 = |name: &str| -> Result<Vec<f32>, String> {
            let tv = st.tensor(name).map_err(|e| format!("Missing {}: {}", name, e))?;
            Ok(bytemuck::cast_slice(tv.data()).to_vec())
        };

        let emb_host = get_f32("backbone.embeddings.weight")?;
        let emb_gpu = GpuBuf::from_slice(ctx, &emb_host);
        let norm_f_w = GpuBuf::from_slice(ctx, &get_f32("backbone.norm_f.weight")?);

        let mut rng = StdRng::seed_from_u64(seed);
        let mut layers = Vec::with_capacity(N_LAYERS);
        for l in 0..N_LAYERS {
            let p = format!("backbone.layers.{l}");
            // Initialize LoRA_B strictly to zero so initial output matches HF Mamba-130M identically!
            let lora_a = GpuLinear::new(ctx, D_INNER, LORA_R, 0.5, &mut rng);
            let lora_b = GpuLinear::new(ctx, LORA_R, D_MODEL, 0.0, &mut rng);
            layers.push(MambaLayerWeights {
                norm_w: GpuBuf::from_slice(ctx, &get_f32(&format!("{p}.norm.weight"))?),
                in_proj_w: GpuBuf::from_slice(ctx, &get_f32(&format!("{p}.mixer.in_proj.weight"))?),
                conv_w: GpuBuf::from_slice(ctx, &get_f32(&format!("{p}.mixer.conv1d.weight"))?),
                conv_b: GpuBuf::from_slice(ctx, &get_f32(&format!("{p}.mixer.conv1d.bias"))?),
                x_proj_w: GpuBuf::from_slice(ctx, &get_f32(&format!("{p}.mixer.x_proj.weight"))?),
                dt_proj_w: GpuBuf::from_slice(ctx, &get_f32(&format!("{p}.mixer.dt_proj.weight"))?),
                dt_proj_b: GpuBuf::from_slice(ctx, &get_f32(&format!("{p}.mixer.dt_proj.bias"))?),
                a_log: GpuBuf::from_slice(ctx, &get_f32(&format!("{p}.mixer.A_log"))?),
                d_vec: GpuBuf::from_slice(ctx, &get_f32(&format!("{p}.mixer.D"))?),
                out_proj_w: GpuBuf::from_slice(ctx, &get_f32(&format!("{p}.mixer.out_proj.weight"))?),
                lora_a,
                lora_b,
            });
        }

        let projector = ConceptPrefixProjectorGpu::new(ctx, seed + 17);
        Ok(Self {
            emb_host,
            emb_gpu,
            norm_f_w,
            layers,
            projector,
            tokenizer,
            opt_step: 0,
        })
    }

    pub fn trainable_param_counts(&self) -> (usize, usize) {
        let proj = self.projector.n_params();
        let lora: usize = self
            .layers
            .iter()
            .map(|l| l.lora_a.out_dim * l.lora_a.in_dim + l.lora_b.out_dim * l.lora_b.in_dim)
            .sum();
        (proj, lora)
    }

    pub fn clear_trainable_grads(&self, ctx: &WgpuContext) {
        let mut batch = ctx.begin_batch();
        self.projector.clear_grads(&mut batch);
        for l in &self.layers {
            batch.clear_buf(&l.lora_a.dw);
            batch.clear_buf(&l.lora_b.dw);
        }
        batch.submit();
    }

    pub fn step_optimizer(&mut self, ctx: &WgpuContext, lr_proj: f32, lr_lora: f32, grad_scale: f32) {
        self.opt_step += 1;
        let mut batch = ctx.begin_batch();
        self.projector.adamw_step(&mut batch, lr_proj, 1e-4, self.opt_step, grad_scale);
        for l in &self.layers {
            batch.adamw_step(&l.lora_a.w, &l.lora_a.dw, &l.lora_a.mw, &l.lora_a.vw, lr_lora, 0.9, 0.999, 1e-8, 1e-4, self.opt_step, grad_scale);
            batch.adamw_step(&l.lora_b.w, &l.lora_b.dw, &l.lora_b.mw, &l.lora_b.vw, lr_lora, 0.9, 0.999, 1e-8, 1e-4, self.opt_step, grad_scale);
        }
        batch.submit();
    }

    /// Forward pass (and optional exact 24-layer GPU backprop) for one sequence with up to MAX_SLOTS=4
    /// continuous concept slots (`[e_key(z_0)] S_0 [e_key(z_1)] S_1 [e_key(z_2)] S_2 \nVITA: [e_query(z*)] -> S*`).
    /// Positions `[slot.seq_pos .. slot.seq_pos + N_TAG)` in `token_ids` are replaced on GPU by `ConceptPrefixProjectorGpu`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_and_maybe_backward(
        &self,
        ctx: &WgpuContext,
        ws: &MambaWorkspace,
        token_ids: &[u32],
        slots: &[ConceptSlot<'_>],
        targets_shifted: Option<&[i32]>, // len = seq_len, -100 for masked positions
        onset_pos: u32,                  // u32::MAX for unweighted NLL, or first target pos for 6x onset focus
        do_backward: bool,
        train_lora: bool,
    ) -> (f32, usize) {
        let seq_len = token_ids.len().min(ws.max_len);
        assert!(seq_len > 0 && seq_len <= ws.max_len && slots.len() <= MAX_SLOTS);

        // Gather token embeddings on CPU (instant) and write into layers[0].x_in
        let mut emb_seq = vec![0.0f32; seq_len * D_MODEL];
        for (i, &tid) in token_ids[..seq_len].iter().enumerate() {
            let tid_u = (tid as usize).min(VOCAB_SIZE - 1);
            emb_seq[i * D_MODEL..(i + 1) * D_MODEL]
                .copy_from_slice(&self.emb_host[tid_u * D_MODEL..(tid_u + 1) * D_MODEL]);
        }
        ctx.queue.write_buffer(&ws.layers[0].x_in.buffer, 0, bytemuck::cast_slice(&emb_seq));

        if !slots.is_empty() {
            self.projector.upload_slots(ctx, slots);
        }

        let lora_scale = LORA_ALPHA / (LORA_R as f32);
        let save_states = if do_backward { 1u32 } else { 0u32 };

        // --- Forward Pass across all 24 Mamba layers in ONE GPU submission ---
        let mut batch = ctx.begin_batch();
        if !slots.is_empty() {
            self.projector.encode_forward(&mut batch, slots.len());
            for (i, sl) in slots.iter().enumerate() {
                if sl.seq_pos + N_TAG <= seq_len {
                    batch.copy_buf_offset(
                        &self.projector.prefix_out,
                        i * N_TAG * D_MODEL,
                        &ws.layers[0].x_in,
                        sl.seq_pos * D_MODEL,
                        N_TAG * D_MODEL,
                    );
                }
            }
        }

        for l in 0..N_LAYERS {
            let lw = &self.layers[l];
            let act = &ws.layers[l];
            batch.rmsnorm_fwd(&act.x_in, &lw.norm_w, &act.x_norm, &act.inv_rms, seq_len as u32, D_MODEL as u32, RMS_EPS);
            batch.gemm(&act.x_norm, &lw.in_proj_w, None, &ws.xz_buf, seq_len as u32, (2 * D_INNER) as u32, D_MODEL as u32, 1, false, 1.0);
            batch.split_in_proj(&ws.xz_buf, &ws.x_branch, &act.z_gate, seq_len as u32, D_INNER as u32);
            batch.conv1d_silu_fwd(&ws.x_branch, &lw.conv_w, &lw.conv_b, &act.conv_pre, &act.u_silu, seq_len as u32, D_INNER as u32, CONV_K as u32);
            batch.gemm(&act.u_silu, &lw.x_proj_w, None, &ws.x_dbl, seq_len as u32, (DT_RANK + 2 * D_STATE) as u32, D_INNER as u32, 1, false, 1.0);
            batch.split_x_proj(&ws.x_dbl, &ws.dt_in, &act.b_mat, &act.c_mat, seq_len as u32, DT_RANK as u32, D_STATE as u32);
            batch.gemm(&ws.dt_in, &lw.dt_proj_w, Some(&lw.dt_proj_b), &act.dt_raw, seq_len as u32, D_INNER as u32, DT_RANK as u32, 1, false, 1.0);
            batch.selective_ssm_fwd(
                &act.u_silu,
                &act.dt_raw,
                &act.b_mat,
                &act.c_mat,
                &act.z_gate,
                &lw.a_log,
                &lw.d_vec,
                &act.y_ssm,
                &act.h_all,
                seq_len as u32,
                D_INNER as u32,
                save_states,
            );
            // out_proj + Rank-16 LoRA residual
            batch.gemm(&act.y_ssm, &lw.out_proj_w, None, &ws.out_tmp, seq_len as u32, D_MODEL as u32, D_INNER as u32, 1, false, 1.0);
            batch.gemm(&act.y_ssm, &lw.lora_a.w, None, &act.lora_mid, seq_len as u32, LORA_R as u32, D_INNER as u32, 1, false, 1.0);
            batch.gemm(&act.lora_mid, &lw.lora_b.w, None, &ws.out_tmp, seq_len as u32, D_MODEL as u32, LORA_R as u32, 1, true, lora_scale);

            let next_x = if l + 1 < N_LAYERS { &ws.layers[l + 1].x_in } else { &ws.x_final_in };
            batch.residual_add(&act.x_in, &ws.out_tmp, next_x, (seq_len * D_MODEL) as u32);
        }

        // Final RMSNorm + tied lm_head
        batch.rmsnorm_fwd(&ws.x_final_in, &self.norm_f_w, &ws.x_final_norm, &ws.inv_rms_f, seq_len as u32, D_MODEL as u32, RMS_EPS);
        batch.gemm(&ws.x_final_norm, &self.emb_gpu, None, &ws.logits, seq_len as u32, VOCAB_SIZE as u32, D_MODEL as u32, 1, false, 1.0);

        let mut mean_loss = 0.0f32;
        let mut n_valid = 0usize;
        let mut sum_w = 0.0f32;

        if let Some(tgts) = targets_shifted {
            let mut tgt_pad = vec![-100i32; seq_len];
            for i in 0..seq_len.min(tgts.len()) {
                tgt_pad[i] = tgts[i];
                if tgts[i] >= 0 {
                    n_valid += 1;
                    let iu = i as u32;
                    sum_w += if onset_pos < u32::MAX && iu >= onset_pos && iu < onset_pos + 8 { 6.0 } else { 1.0 };
                }
            }
            ws.targets.write(ctx, &tgt_pad);
            let inv_valid = 1.0 / sum_w.max(1.0);
            batch.vocab_ce_loss_grad(&ws.logits, &ws.targets, &ws.d_logits, &ws.losses, seq_len as u32, VOCAB_SIZE as u32, inv_valid, onset_pos);

            if do_backward && n_valid > 0 {
                // Backward through tied lm_head & norm_f
                batch.gemm(&ws.d_logits, &self.emb_gpu, None, &ws.d_x_norm, seq_len as u32, D_MODEL as u32, VOCAB_SIZE as u32, 0, false, 1.0);
                batch.clear_buf(&ws.d_x_cur);
                batch.rmsnorm_bwd(&ws.x_final_in, &self.norm_f_w, &ws.inv_rms_f, &ws.d_x_norm, &ws.d_x_cur, seq_len as u32, D_MODEL as u32, RMS_EPS);

                // Backward through all 24 Mamba layers (exact BPTT to ConceptPrefixProjector + out_proj LoRA!)
                for l in (0..N_LAYERS).rev() {
                    let lw = &self.layers[l];
                    let act = &ws.layers[l];

                    // 1. out_proj + LoRA backward: d_y_ssm = d_x_cur @ out_proj + lora_scale * (d_x_cur @ lora_b) @ lora_a
                    batch.gemm(&ws.d_x_cur, &lw.out_proj_w, None, &ws.d_y_ssm, seq_len as u32, D_INNER as u32, D_MODEL as u32, 0, false, 1.0);
                    batch.gemm(&ws.d_x_cur, &lw.lora_b.w, None, &ws.d_lora_mid, seq_len as u32, LORA_R as u32, D_MODEL as u32, 0, false, lora_scale);
                    batch.gemm(&ws.d_lora_mid, &lw.lora_a.w, None, &ws.d_y_ssm, seq_len as u32, D_INNER as u32, LORA_R as u32, 0, true, 1.0);

                    if train_lora {
                        batch.gemm(&ws.d_x_cur, &act.lora_mid, None, &lw.lora_b.dw, D_MODEL as u32, LORA_R as u32, seq_len as u32, 2, true, lora_scale);
                        batch.gemm(&ws.d_lora_mid, &act.y_ssm, None, &lw.lora_a.dw, LORA_R as u32, D_INNER as u32, seq_len as u32, 2, true, 1.0);
                    }

                    // 2. Selective SSM backward
                    batch.selective_ssm_bwd(
                        &act.u_silu,
                        &act.dt_raw,
                        &act.b_mat,
                        &act.c_mat,
                        &act.z_gate,
                        &lw.a_log,
                        &lw.d_vec,
                        &ws.d_y_ssm,
                        &act.h_all,
                        &ws.d_u,
                        &ws.d_dt_raw,
                        &ws.d_z,
                        &ws.d_b_full,
                        &ws.d_b,
                        &ws.d_c,
                        seq_len as u32,
                        D_INNER as u32,
                    );

                    // 3. dt_proj backward -> merge (d_dt_in, d_B, d_C) -> x_proj backward (accumulate into d_u)
                    batch.gemm(&ws.d_dt_raw, &lw.dt_proj_w, None, &ws.d_dt_in, seq_len as u32, DT_RANK as u32, D_INNER as u32, 0, false, 1.0);
                    batch.merge_x_proj_bwd(&ws.d_dt_in, &ws.d_b, &ws.d_c, &ws.d_x_dbl, seq_len as u32, DT_RANK as u32, D_STATE as u32);
                    batch.gemm(&ws.d_x_dbl, &lw.x_proj_w, None, &ws.d_u, seq_len as u32, D_INNER as u32, (DT_RANK + 2 * D_STATE) as u32, 0, true, 1.0);

                    // 4. Causal conv1d + SiLU backward -> merge (d_x_branch, d_z) -> in_proj backward -> rmsnorm_bwd (accumulates onto residual d_x_cur!)
                    batch.conv1d_silu_bwd(&act.conv_pre, &lw.conv_w, &ws.d_u, &ws.d_x_branch, seq_len as u32, D_INNER as u32, CONV_K as u32);
                    batch.merge_in_proj_bwd(&ws.d_x_branch, &ws.d_z, &ws.d_xz, seq_len as u32, D_INNER as u32);
                    batch.gemm(&ws.d_xz, &lw.in_proj_w, None, &ws.d_x_norm, seq_len as u32, D_MODEL as u32, (2 * D_INNER) as u32, 0, false, 1.0);
                    // Residual skip is ALREADY in ws.d_x_cur, so rmsnorm_bwd adds into ws.d_x_cur!
                    batch.rmsnorm_bwd(&act.x_in, &lw.norm_w, &act.inv_rms, &ws.d_x_norm, &ws.d_x_cur, seq_len as u32, D_MODEL as u32, RMS_EPS);
                }

                // Backprop into ConceptPrefixProjectorGpu from all concept slots!
                if !slots.is_empty() {
                    batch.clear_buf(&ws.d_prefix);
                    for (i, sl) in slots.iter().enumerate() {
                        if sl.seq_pos + N_TAG <= seq_len {
                            batch.copy_buf_offset(
                                &ws.d_x_cur,
                                sl.seq_pos * D_MODEL,
                                &ws.d_prefix,
                                i * N_TAG * D_MODEL,
                                N_TAG * D_MODEL,
                            );
                        }
                    }
                    self.projector.encode_backward(ctx, &mut batch, &ws.d_prefix, slots.len());
                }
            }
        }

        batch.submit();
        if targets_shifted.is_some() && n_valid > 0 {
            let l_vec = ws.losses.read_prefix(ctx, seq_len);
            mean_loss = l_vec.iter().sum::<f32>() / sum_w.max(1.0);
        }
        (mean_loss, n_valid)
    }

    /// Fast O(1)-per-token autoregressive generation steered by associative concept-tagged facts!
    /// Streams: `header_ids`, then `[e_key(z_k)] + fact_ids[k]` for each fact, then `footer_ids`, then `[e_query(z*)]`!
    #[allow(clippy::too_many_arguments)]
    pub fn generate_from_tagged_facts(
        &self,
        ctx: &WgpuContext,
        header_ids: &[u32],
        fact_ids: &[Vec<u32>],
        fact_zs: &[&[f32]],
        footer_ids: &[u32],
        query_z: &[f32],
        query_role: usize,
        style_id: usize,
        affect_id: usize,
        max_new_tokens: usize,
        repetition_penalty: f32,
    ) -> String {
        let lora_scale = LORA_ALPHA / (LORA_R as f32);
        let conv_states: Vec<GpuBuf> = (0..N_LAYERS).map(|_| GpuBuf::zeros(ctx, D_INNER * CONV_K)).collect();
        let ssm_states: Vec<GpuBuf> = (0..N_LAYERS).map(|_| GpuBuf::zeros(ctx, D_INNER * D_STATE)).collect();

        let x_cur = GpuBuf::zeros(ctx, D_MODEL);
        let x_norm = GpuBuf::zeros(ctx, D_MODEL);
        let inv_rms = GpuBuf::zeros(ctx, 1);
        let xz_buf = GpuBuf::zeros(ctx, 2 * D_INNER);
        let x_br = GpuBuf::zeros(ctx, D_INNER);
        let z_g = GpuBuf::zeros(ctx, D_INNER);
        let u_buf = GpuBuf::zeros(ctx, D_INNER);
        let x_dbl = GpuBuf::zeros(ctx, DT_RANK + 2 * D_STATE);
        let dt_in = GpuBuf::zeros(ctx, DT_RANK);
        let b_m = GpuBuf::zeros(ctx, D_STATE);
        let c_m = GpuBuf::zeros(ctx, D_STATE);
        let dt_raw = GpuBuf::zeros(ctx, D_INNER);
        let y_ssm = GpuBuf::zeros(ctx, D_INNER);
        let lora_mid = GpuBuf::zeros(ctx, LORA_R);
        let out_tmp = GpuBuf::zeros(ctx, D_MODEL);
        let x_next = GpuBuf::zeros(ctx, D_MODEL);
        let logits_1 = GpuBuf::zeros(ctx, VOCAB_SIZE);

        // Project all fact-key slots (role=0) + final query slot (role=1..6, style, affect) in ONE batched GEMM!
        let mut slots: Vec<ConceptSlot<'_>> = Vec::with_capacity(fact_zs.len() + 1);
        for &fz in fact_zs.iter().take(MAX_SLOTS - 1) {
            slots.push(ConceptSlot { z: fz, role_id: 0, style_id: 0, affect_id: 0, seq_pos: 0 });
        }
        slots.push(ConceptSlot { z: query_z, role_id: 1 + (query_role % 6), style_id, affect_id, seq_pos: 0 });
        let n_slots = slots.len();
        self.projector.upload_slots(ctx, &slots);
        {
            let mut b = ctx.begin_batch();
            self.projector.encode_forward(&mut b, n_slots);
            b.submit();
        }
        let tags_host = self.projector.prefix_out.read_prefix(ctx, n_slots * N_TAG * D_MODEL);

        let step_one_embed = |emb: &[f32], compute_logits: bool| -> Option<Vec<f32>> {
            x_cur.write(ctx, emb);
            let mut b = ctx.begin_batch();
            for l in 0..N_LAYERS {
                let lw = &self.layers[l];
                b.rmsnorm_fwd(&x_cur, &lw.norm_w, &x_norm, &inv_rms, 1, D_MODEL as u32, RMS_EPS);
                b.gemm(&x_norm, &lw.in_proj_w, None, &xz_buf, 1, (2 * D_INNER) as u32, D_MODEL as u32, 1, false, 1.0);
                b.split_in_proj(&xz_buf, &x_br, &z_g, 1, D_INNER as u32);
                b.conv1d_step_silu(&x_br, &lw.conv_w, &lw.conv_b, &conv_states[l], &u_buf, D_INNER as u32);
                b.gemm(&u_buf, &lw.x_proj_w, None, &x_dbl, 1, (DT_RANK + 2 * D_STATE) as u32, D_INNER as u32, 1, false, 1.0);
                b.split_x_proj(&x_dbl, &dt_in, &b_m, &c_m, 1, DT_RANK as u32, D_STATE as u32);
                b.gemm(&dt_in, &lw.dt_proj_w, Some(&lw.dt_proj_b), &dt_raw, 1, D_INNER as u32, DT_RANK as u32, 1, false, 1.0);
                b.selective_ssm_fwd(&u_buf, &dt_raw, &b_m, &c_m, &z_g, &lw.a_log, &lw.d_vec, &y_ssm, &ssm_states[l], 1, D_INNER as u32, 2);
                b.gemm(&y_ssm, &lw.out_proj_w, None, &out_tmp, 1, D_MODEL as u32, D_INNER as u32, 1, false, 1.0);
                b.gemm(&y_ssm, &lw.lora_a.w, None, &lora_mid, 1, LORA_R as u32, D_INNER as u32, 1, false, 1.0);
                b.gemm(&lora_mid, &lw.lora_b.w, None, &out_tmp, 1, D_MODEL as u32, LORA_R as u32, 1, true, lora_scale);
                b.residual_add(&x_cur, &out_tmp, &x_next, D_MODEL as u32);
                b.copy_buf(&x_next, &x_cur, D_MODEL);
            }
            if compute_logits {
                b.rmsnorm_fwd(&x_cur, &self.norm_f_w, &x_norm, &inv_rms, 1, D_MODEL as u32, RMS_EPS);
                b.gemm(&x_norm, &self.emb_gpu, None, &logits_1, 1, VOCAB_SIZE as u32, D_MODEL as u32, 1, false, 1.0);
            }
            b.submit();
            if compute_logits { Some(logits_1.read_vec(ctx)) } else { None }
        };

        // 1. Stream header, then [e_key(z_k)] + fact_ids[k], then footer, then [e_query(z*)]!
        for &tid in header_ids {
            let u = (tid as usize).min(VOCAB_SIZE - 1);
            let _ = step_one_embed(&self.emb_host[u * D_MODEL..(u + 1) * D_MODEL], false);
        }
        let n_facts = fact_ids.len().min(fact_zs.len()).min(MAX_SLOTS - 1);
        for k in 0..n_facts {
            let slot_base = k * N_TAG * D_MODEL;
            for j in 0..N_TAG {
                let _ = step_one_embed(&tags_host[slot_base + j * D_MODEL..slot_base + (j + 1) * D_MODEL], false);
            }
            for &tid in &fact_ids[k] {
                let u = (tid as usize).min(VOCAB_SIZE - 1);
                let _ = step_one_embed(&self.emb_host[u * D_MODEL..(u + 1) * D_MODEL], false);
            }
        }
        for &tid in footer_ids {
            let u = (tid as usize).min(VOCAB_SIZE - 1);
            let _ = step_one_embed(&self.emb_host[u * D_MODEL..(u + 1) * D_MODEL], false);
        }
        let mut last_logits = Vec::new();
        let q_base = (n_slots - 1) * N_TAG * D_MODEL;
        for j in 0..N_TAG {
            let need_log = j + 1 == N_TAG;
            if let Some(lg) = step_one_embed(&tags_host[q_base + j * D_MODEL..q_base + (j + 1) * D_MODEL], need_log) {
                last_logits = lg;
            }
        }

        // 2. Autoregressive O(1) decode loop
        let mut gen_ids: Vec<u32> = Vec::with_capacity(max_new_tokens);
        for _ in 0..max_new_tokens {
            if last_logits.is_empty() {
                break;
            }
            if repetition_penalty > 1.0 {
                for &prev in &gen_ids {
                    let idx = prev as usize;
                    if idx < last_logits.len() {
                        if last_logits[idx] > 0.0 {
                            last_logits[idx] /= repetition_penalty;
                        } else {
                            last_logits[idx] *= repetition_penalty;
                        }
                    }
                }
            }
            let next_tok = last_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i as u32)
                .unwrap_or(self.tokenizer.eos_id);
            if next_tok == self.tokenizer.eos_id {
                break;
            }
            gen_ids.push(next_tok);
            let cur_txt = self.tokenizer.decode(&gen_ids);
            if cur_txt.contains("\nUser:") || cur_txt.contains("\nFacts:") || cur_txt.contains("\nVITA:") {
                break;
            }
            if gen_ids.len() >= 12 && (cur_txt.ends_with('.') || cur_txt.ends_with('!') || cur_txt.ends_with('?')) {
                break;
            }
            let u = (next_tok as usize).min(VOCAB_SIZE - 1);
            if let Some(lg) = step_one_embed(&self.emb_host[u * D_MODEL..(u + 1) * D_MODEL], true) {
                last_logits = lg;
            }
        }
        let mut txt = self.tokenizer.decode(&gen_ids);
        for stop in ["\nUser:", "\nPrev:", "\nFacts:", "\n[CONCEPT", "\nVITA:"] {
            if let Some(pos) = txt.find(stop) {
                txt.truncate(pos);
            }
        }
        txt.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    /// Convenience single-prompt O(1) concept decode (used by `check-mamba`).
    pub fn generate_from_concept(
        &self,
        ctx: &WgpuContext,
        z_concept: &[f32],
        role_id: usize,
        prompt: &str,
        max_new_tokens: usize,
        repetition_penalty: f32,
    ) -> String {
        let p_ids = self.tokenizer.encode(prompt);
        self.generate_from_tagged_facts(ctx, &p_ids, &[], &[], &[], z_concept, role_id, 0, 0, max_new_tokens, repetition_penalty)
    }

    /// Finite-difference check proving exact 24-layer GPU backprop into multi-slot ConceptPrefixProjectorGpu + out_proj LoRA!
    pub fn verify_projector_gradients(&self, ctx: &WgpuContext) -> f32 {
        let ws = MambaWorkspace::new(ctx, 24);
        let p_ids = self.tokenizer.encode("Mars is a rocky planet.");
        // Build a 2-slot associative sequence: [slot0 (2 tags)] + p_ids[..3] + [slot1 (2 tags)] + p_ids[3..]
        let mut toks = Vec::new();
        let pos0 = 0usize;
        toks.extend_from_slice(&[0u32; N_TAG]);
        toks.extend_from_slice(&p_ids[..3.min(p_ids.len())]);
        let pos1 = toks.len();
        toks.extend_from_slice(&[0u32; N_TAG]);
        let tgt_start = toks.len();
        toks.extend_from_slice(&p_ids[3.min(p_ids.len())..]);

        let mut targets = vec![-100i32; toks.len()];
        for i in tgt_start..toks.len() {
            targets[i - 1] = toks[i] as i32;
        }
        let onset = (tgt_start - 1) as u32;

        let mut z0 = vec![0.0f32; 256];
        z0[0] = 0.6;
        z0[7] = 0.8;
        let mut z1 = vec![0.0f32; 256];
        z1[3] = 0.7;
        z1[11] = -0.7;
        let slots = [
            ConceptSlot { z: &z0, role_id: 0, style_id: 0, affect_id: 0, seq_pos: pos0 },
            ConceptSlot { z: &z1, role_id: 1, style_id: 1, affect_id: 1, seq_pos: pos1 },
        ];

        self.clear_trainable_grads(ctx);
        let _ = self.forward_and_maybe_backward(ctx, &ws, &toks, &slots, Some(&targets), onset, true, true);
        ctx.sync();

        let mut max_rel = 0.0f32;
        for (label, layer_idx, eps_l) in [
            ("layer23_lora_b", N_LAYERS - 1, 2e-3f32),
            ("layer22_lora_b", N_LAYERS - 2, 1e-2f32),
            ("layer0_lora_b", 0, 1e-2f32),
        ] {
            let lb_ana = self.layers[layer_idx].lora_b.dw.read_vec(ctx);
            let mut lb_w = self.layers[layer_idx].lora_b.w.read_vec(ctx);
            let idx_l = (0..lb_ana.len())
                .max_by(|&a, &b| lb_ana[a].abs().partial_cmp(&lb_ana[b].abs()).unwrap())
                .unwrap();
            let old_l = lb_w[idx_l];
            lb_w[idx_l] = old_l + eps_l;
            self.layers[layer_idx].lora_b.w.write(ctx, &lb_w);
            let (lp_l, _) = self.forward_and_maybe_backward(ctx, &ws, &toks, &slots, Some(&targets), onset, false, false);
            lb_w[idx_l] = old_l - eps_l;
            self.layers[layer_idx].lora_b.w.write(ctx, &lb_w);
            let (lm_l, _) = self.forward_and_maybe_backward(ctx, &ws, &toks, &slots, Some(&targets), onset, false, false);
            lb_w[idx_l] = old_l;
            self.layers[layer_idx].lora_b.w.write(ctx, &lb_w);
            let num_l = ((lp_l as f64 - lm_l as f64) as f32) / (2.0 * eps_l);
            let rel_l = (num_l - lb_ana[idx_l]).abs() / num_l.abs().max(lb_ana[idx_l].abs()).max(1e-4);
            println!("    {:14}: ana={:.6} num={:.6} rel={:.5}", label, lb_ana[idx_l], num_l, rel_l);
            if rel_l > max_rel {
                max_rel = rel_l;
            }
        }

        let dw_ana = self.projector.fc2.dw.read_vec(ctx);
        let mut w_orig = self.projector.fc2.w.read_vec(ctx);
        let mut ranked: Vec<usize> = (0..dw_ana.len()).collect();
        ranked.sort_by(|&a, &b| dw_ana[b].abs().partial_cmp(&dw_ana[a].abs()).unwrap());

        let eps = 5e-4f32;
        for &idx in &ranked[..4] {
            let old = w_orig[idx];
            w_orig[idx] = old + eps;
            self.projector.fc2.w.write(ctx, &w_orig);
            let (lp, _) = self.forward_and_maybe_backward(ctx, &ws, &toks, &slots, Some(&targets), onset, false, false);

            w_orig[idx] = old - eps;
            self.projector.fc2.w.write(ctx, &w_orig);
            let (lm, _) = self.forward_and_maybe_backward(ctx, &ws, &toks, &slots, Some(&targets), onset, false, false);

            w_orig[idx] = old;
            self.projector.fc2.w.write(ctx, &w_orig);

            let num_g = ((lp as f64 - lm as f64) as f32) / (2.0 * eps);
            let ana_g = dw_ana[idx];
            let rel = (num_g - ana_g).abs() / num_g.abs().max(ana_g.abs()).max(1e-4);
            if rel > max_rel {
                max_rel = rel;
            }
        }
        self.clear_trainable_grads(ctx);
        max_rel
    }

    pub fn save_concept_adapter<P: AsRef<Path>>(&self, ctx: &WgpuContext, out_dir: P) -> Result<(), String> {
        let dir = out_dir.as_ref();
        fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let mut raw_tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            ("projector.fc1.weight".into(), vec![self.projector.fc1.out_dim, self.projector.fc1.in_dim], self.projector.fc1.w.read_vec(ctx)),
            ("projector.fc1.bias".into(), vec![self.projector.fc1.out_dim], self.projector.fc1.b.read_vec(ctx)),
            ("projector.fc2.weight".into(), vec![self.projector.fc2.out_dim, self.projector.fc2.in_dim], self.projector.fc2.w.read_vec(ctx)),
            ("projector.fc2.bias".into(), vec![self.projector.fc2.out_dim], self.projector.fc2.b.read_vec(ctx)),
        ];
        for (l, lw) in self.layers.iter().enumerate() {
            raw_tensors.push((format!("layers.{l}.lora_a"), vec![LORA_R, D_INNER], lw.lora_a.w.read_vec(ctx)));
            raw_tensors.push((format!("layers.{l}.lora_b"), vec![D_MODEL, LORA_R], lw.lora_b.w.read_vec(ctx)));
        }
        let mut map: HashMap<String, TensorView<'_>> = HashMap::new();
        for (name, shape, data) in &raw_tensors {
            let tv = TensorView::new(Dtype::F32, shape.clone(), bytemuck::cast_slice(data)).map_err(|e| e.to_string())?;
            map.insert(name.clone(), tv);
        }
        let bytes = safetensors::serialize(&map, &None).map_err(|e| e.to_string())?;
        fs::write(dir.join("concept_broca.safetensors"), bytes).map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn load_concept_adapter<P: AsRef<Path>>(&self, ctx: &WgpuContext, ckpt_dir: P) -> Result<(), String> {
        let raw = fs::read(ckpt_dir.as_ref().join("concept_broca.safetensors"))
            .map_err(|e| e.to_string())?;
        let st = SafeTensors::deserialize(&raw).map_err(|e| e.to_string())?;
        let load = |name: &str, buf: &GpuBuf| -> Result<(), String> {
            let tv = st.tensor(name).map_err(|e| e.to_string())?;
            buf.write(ctx, bytemuck::cast_slice(tv.data()));
            Ok(())
        };
        // Backward-compatible loader: zero-pads fc1.weight if loading an older 263-D checkpoint into 270-D!
        let fc1_tv = st.tensor("projector.fc1.weight").map_err(|e| e.to_string())?;
        let fc1_data: &[f32] = bytemuck::cast_slice(fc1_tv.data());
        let saved_in = fc1_tv.shape().get(1).copied().unwrap_or(self.projector.in_dim);
        if saved_in == self.projector.in_dim {
            self.projector.fc1.w.write(ctx, fc1_data);
        } else {
            let out_d = self.projector.hid_dim;
            let mut padded = vec![0.0f32; out_d * self.projector.in_dim];
            let copy_cols = saved_in.min(self.projector.in_dim);
            for r in 0..out_d {
                padded[r * self.projector.in_dim..r * self.projector.in_dim + copy_cols]
                    .copy_from_slice(&fc1_data[r * saved_in..r * saved_in + copy_cols]);
            }
            self.projector.fc1.w.write(ctx, &padded);
        }
        load("projector.fc1.bias", &self.projector.fc1.b)?;
        load("projector.fc2.weight", &self.projector.fc2.w)?;
        load("projector.fc2.bias", &self.projector.fc2.b)?;
        for (l, lw) in self.layers.iter().enumerate() {
            load(&format!("layers.{l}.lora_a"), &lw.lora_a.w)?;
            load(&format!("layers.{l}.lora_b"), &lw.lora_b.w)?;
        }
        Ok(())
    }
}
