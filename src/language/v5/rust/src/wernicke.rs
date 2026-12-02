//! Pure-Rust VITA v4 Wernicke Encoder + Learned Cross-Token Polarity Head.
//!
//! Loads `data/models/vita_v4/wernicke.safetensors` + `vita_bpe_16k.json` directly with zero Python
//! dependencies, delivering bit-exact 256-D concept vectors and 3-way [SUPPORTS, CONTRADICTS, NEUTRAL]
//! polarity probabilities in ~2-4 ms per utterance on CPU!

use crate::tokenizer::BpeTokenizer;
use safetensors::SafeTensors;
use std::fs;
use std::path::Path;

const D_MODEL: usize = 256;
const GRU_HID: usize = 128;
const FF_HID: usize = 640;
const N_LAYERS: usize = 3;
const RHO_MAX: f32 = 0.95;
const LN_EPS: f32 = 1e-5;
const MAX_SEQ_LEN: usize = 64;

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn layer_norm_rows(x: &[f32], w: &[f32], b: &[f32], seq_len: usize, d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_len * d];
    for t in 0..seq_len {
        let row = &x[t * d..(t + 1) * d];
        let mean: f32 = row.iter().sum::<f32>() / (d as f32);
        let var: f32 = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (d as f32);
        let inv = 1.0 / (var + LN_EPS).sqrt();
        let o = &mut out[t * d..(t + 1) * d];
        for c in 0..d {
            o[c] = (row[c] - mean) * inv * w[c] + b[c];
        }
    }
    out
}

/// Matrix-vector / batched linear: y[t, o] = sum_i x[t, i] * w[o, i] + b[o]
fn linear_rows(x: &[f32], w: &[f32], b: Option<&[f32]>, seq_len: usize, in_d: usize, out_d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_len * out_d];
    for t in 0..seq_len {
        let xr = &x[t * in_d..(t + 1) * in_d];
        let yr = &mut out[t * out_d..(t + 1) * out_d];
        for o in 0..out_d {
            let wr = &w[o * in_d..(o + 1) * in_d];
            let mut acc = match b {
                Some(bv) => bv[o],
                None => 0.0,
            };
            for i in 0..in_d {
                acc += xr[i] * wr[i];
            }
            yr[o] = acc;
        }
    }
    out
}

struct GruDirWeights {
    w_ih: Vec<f32>, // [3*128, 256]
    w_hh: Vec<f32>, // [3*128, 128]
    b_ih: Vec<f32>, // [3*128]
    b_hh: Vec<f32>, // [3*128]
}

impl GruDirWeights {
    fn run(&self, x: &[f32], seq_len: usize, reverse: bool) -> Vec<f32> {
        let g3 = 3 * GRU_HID;
        // Precompute x_proj = x @ w_ih^T + b_ih for all timesteps
        let x_gates = linear_rows(x, &self.w_ih, Some(&self.b_ih), seq_len, D_MODEL, g3);
        let mut h_all = vec![0.0f32; seq_len * GRU_HID];
        let mut h = [0.0f32; GRU_HID];
        let mut hh = [0.0f32; 3 * GRU_HID];

        for step in 0..seq_len {
            let t = if reverse { seq_len - 1 - step } else { step };
            let xg = &x_gates[t * g3..(t + 1) * g3];

            // hh = w_hh @ h + b_hh
            for o in 0..g3 {
                let wr = &self.w_hh[o * GRU_HID..(o + 1) * GRU_HID];
                let mut acc = self.b_hh[o];
                for i in 0..GRU_HID {
                    acc += wr[i] * h[i];
                }
                hh[o] = acc;
            }

            for j in 0..GRU_HID {
                let r = sigmoid(xg[j] + hh[j]);
                let z = sigmoid(xg[GRU_HID + j] + hh[GRU_HID + j]);
                let n = (xg[2 * GRU_HID + j] + r * hh[2 * GRU_HID + j]).tanh();
                h[j] = (1.0 - z) * n + z * h[j];
            }
            h_all[t * GRU_HID..(t + 1) * GRU_HID].copy_from_slice(&h);
        }
        h_all
    }
}

struct BiGruBlock {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    fwd: GruDirWeights,
    rev: GruDirWeights,
    proj_w: Vec<f32>,
    proj_b: Vec<f32>,
    gain: Vec<f32>, // precomputed sigmoid(gate_logit) * RHO_MAX
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    w_gate: Vec<f32>, // [640, 256]
    w_up: Vec<f32>,   // [640, 256]
    w_down: Vec<f32>, // [256, 640]
}

impl BiGruBlock {
    fn forward(&self, x: &[f32], seq_len: usize) -> Vec<f32> {
        let u1 = layer_norm_rows(x, &self.ln1_w, &self.ln1_b, seq_len, D_MODEL);
        let hf = self.fwd.run(&u1, seq_len, false);
        let hr = self.rev.run(&u1, seq_len, true);

        let mut h_cat = vec![0.0f32; seq_len * D_MODEL];
        for t in 0..seq_len {
            h_cat[t * D_MODEL..t * D_MODEL + GRU_HID].copy_from_slice(&hf[t * GRU_HID..(t + 1) * GRU_HID]);
            h_cat[t * D_MODEL + GRU_HID..(t + 1) * D_MODEL].copy_from_slice(&hr[t * GRU_HID..(t + 1) * GRU_HID]);
        }
        let h_proj = linear_rows(&h_cat, &self.proj_w, Some(&self.proj_b), seq_len, D_MODEL, D_MODEL);

        let mut x1 = vec![0.0f32; seq_len * D_MODEL];
        for t in 0..seq_len {
            let base = t * D_MODEL;
            for c in 0..D_MODEL {
                x1[base + c] = x[base + c] + h_proj[base + c] * self.gain[c];
            }
        }

        let u2 = layer_norm_rows(&x1, &self.ln2_w, &self.ln2_b, seq_len, D_MODEL);
        let g_pre = linear_rows(&u2, &self.w_gate, None, seq_len, D_MODEL, FF_HID);
        let up = linear_rows(&u2, &self.w_up, None, seq_len, D_MODEL, FF_HID);
        let mut swiglu = vec![0.0f32; seq_len * FF_HID];
        for i in 0..swiglu.len() {
            swiglu[i] = silu(g_pre[i]) * up[i];
        }
        let ff = linear_rows(&swiglu, &self.w_down, None, seq_len, FF_HID, D_MODEL);
        for i in 0..x1.len() {
            x1[i] += ff[i] * RHO_MAX;
        }
        x1
    }
}

pub struct EncodedText {
    pub token_states: Vec<f32>, // [L, 256]
    pub seq_len: usize,
    pub pooled: Vec<f32>,       // [256]
    pub unit_vec: Vec<f32>,     // [256] L2-normalized concept vector
}

#[derive(Debug, Clone, Copy)]
pub struct PolarityResult {
    pub p_supports: f32,
    pub p_contradicts: f32,
    pub p_neutral: f32,
}

impl PolarityResult {
    pub fn label(&self) -> &'static str {
        if self.p_supports >= self.p_contradicts && self.p_supports >= self.p_neutral {
            "SUPPORTS"
        } else if self.p_contradicts >= self.p_supports && self.p_contradicts >= self.p_neutral {
            "CONTRADICTS"
        } else {
            "NEUTRAL"
        }
    }
}

pub struct RustWernickeEncoder {
    pub tokenizer: BpeTokenizer,
    tok_emb: Vec<f32>, // [16384, 256]
    vocab_size: usize,
    emb_ln_w: Vec<f32>,
    emb_ln_b: Vec<f32>,
    blocks: Vec<BiGruBlock>,
    final_ln_w: Vec<f32>,
    final_ln_b: Vec<f32>,
    pool_score_w: Vec<f32>, // [1, 256]
    pool_score_b: f32,
    vec_proj_w: Vec<f32>,   // [256, 256]
    cross_q_w: Vec<f32>,    // [256, 256]
    cross_k_w: Vec<f32>,    // [256, 256]
    pol0_w: Vec<f32>,       // [256, 1024]
    pol0_b: Vec<f32>,       // [256]
    pol3_w: Vec<f32>,       // [3, 256]
    pol3_b: Vec<f32>,       // [3]
}

impl RustWernickeEncoder {
    pub fn load_from_dir<P: AsRef<Path>>(ckpt_dir: P) -> Result<Self, String> {
        let dir = ckpt_dir.as_ref();
        let tokenizer = BpeTokenizer::from_hf_json(dir.join("vita_bpe_16k.json"))?;
        let raw = fs::read(dir.join("wernicke.safetensors"))
            .map_err(|e| format!("Failed to read wernicke.safetensors: {e}"))?;
        let st = SafeTensors::deserialize(&raw).map_err(|e| e.to_string())?;

        let get_f32 = |name: &str| -> Result<Vec<f32>, String> {
            let tv = st.tensor(name).map_err(|e| format!("Missing tensor {name}: {e}"))?;
            Ok(bytemuck::cast_slice::<u8, f32>(tv.data()).to_vec())
        };

        let tok_emb = get_f32("tok_emb.weight")?;
        let vocab_size = tok_emb.len() / D_MODEL;
        let emb_ln_w = get_f32("emb_ln.weight")?;
        let emb_ln_b = get_f32("emb_ln.bias")?;

        let mut blocks = Vec::with_capacity(N_LAYERS);
        for l in 0..N_LAYERS {
            let p = format!("blocks.{l}");
            let gate_logit = get_f32(&format!("{p}.gate_logit"))?;
            let gain: Vec<f32> = gate_logit.iter().map(|&g| sigmoid(g) * RHO_MAX).collect();
            blocks.push(BiGruBlock {
                ln1_w: get_f32(&format!("{p}.ln1.weight"))?,
                ln1_b: get_f32(&format!("{p}.ln1.bias"))?,
                fwd: GruDirWeights {
                    w_ih: get_f32(&format!("{p}.bigru.weight_ih_l0"))?,
                    w_hh: get_f32(&format!("{p}.bigru.weight_hh_l0"))?,
                    b_ih: get_f32(&format!("{p}.bigru.bias_ih_l0"))?,
                    b_hh: get_f32(&format!("{p}.bigru.bias_hh_l0"))?,
                },
                rev: GruDirWeights {
                    w_ih: get_f32(&format!("{p}.bigru.weight_ih_l0_reverse"))?,
                    w_hh: get_f32(&format!("{p}.bigru.weight_hh_l0_reverse"))?,
                    b_ih: get_f32(&format!("{p}.bigru.bias_ih_l0_reverse"))?,
                    b_hh: get_f32(&format!("{p}.bigru.bias_hh_l0_reverse"))?,
                },
                proj_w: get_f32(&format!("{p}.proj.weight"))?,
                proj_b: get_f32(&format!("{p}.proj.bias"))?,
                gain,
                ln2_w: get_f32(&format!("{p}.ln2.weight"))?,
                ln2_b: get_f32(&format!("{p}.ln2.bias"))?,
                w_gate: get_f32(&format!("{p}.w_gate.weight"))?,
                w_up: get_f32(&format!("{p}.w_up.weight"))?,
                w_down: get_f32(&format!("{p}.w_down.weight"))?,
            });
        }

        let final_ln_w = get_f32("final_ln.weight")?;
        let final_ln_b = get_f32("final_ln.bias")?;
        let pool_score_w = get_f32("pool_score.weight")?;
        let pool_score_b = get_f32("pool_score.bias")?[0];
        let vec_proj_w = get_f32("vec_proj.weight")?;
        let cross_q_w = get_f32("cross_q.weight")?;
        let cross_k_w = get_f32("cross_k.weight")?;
        let pol0_w = get_f32("polarity_head.0.weight")?;
        let pol0_b = get_f32("polarity_head.0.bias")?;
        let pol3_w = get_f32("polarity_head.3.weight")?;
        let pol3_b = get_f32("polarity_head.3.bias")?;

        Ok(Self {
            tokenizer,
            tok_emb,
            vocab_size,
            emb_ln_w,
            emb_ln_b,
            blocks,
            final_ln_w,
            final_ln_b,
            pool_score_w,
            pool_score_b,
            vec_proj_w,
            cross_q_w,
            cross_k_w,
            pol0_w,
            pol0_b,
            pol3_w,
            pol3_b,
        })
    }

    pub fn encode_full(&self, text: &str) -> EncodedText {
        let mut ids = self.tokenizer.encode(text);
        if ids.is_empty() {
            ids.push(self.tokenizer.pad_id);
        }
        if ids.len() > MAX_SEQ_LEN {
            ids.truncate(MAX_SEQ_LEN);
        }
        let seq_len = ids.len();

        let mut x = vec![0.0f32; seq_len * D_MODEL];
        for (t, &id) in ids.iter().enumerate() {
            let idx = (id as usize).min(self.vocab_size - 1);
            x[t * D_MODEL..(t + 1) * D_MODEL]
                .copy_from_slice(&self.tok_emb[idx * D_MODEL..(idx + 1) * D_MODEL]);
        }

        let mut cur = layer_norm_rows(&x, &self.emb_ln_w, &self.emb_ln_b, seq_len, D_MODEL);
        for blk in &self.blocks {
            cur = blk.forward(&cur, seq_len);
        }
        let h = layer_norm_rows(&cur, &self.final_ln_w, &self.final_ln_b, seq_len, D_MODEL);

        // Attentive pooling over valid tokens
        let mut scores = vec![0.0f32; seq_len];
        let mut max_s = f32::NEG_INFINITY;
        for t in 0..seq_len {
            let row = &h[t * D_MODEL..(t + 1) * D_MODEL];
            let mut s = self.pool_score_b;
            for c in 0..D_MODEL {
                s += row[c] * self.pool_score_w[c];
            }
            scores[t] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum_e = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum_e += *s;
        }
        let inv_e = 1.0 / sum_e.max(1e-12);
        let mut pooled = vec![0.0f32; D_MODEL];
        for t in 0..seq_len {
            let w = scores[t] * inv_e;
            let row = &h[t * D_MODEL..(t + 1) * D_MODEL];
            for c in 0..D_MODEL {
                pooled[c] += row[c] * w;
            }
        }

        let mut unit_vec = linear_rows(&pooled, &self.vec_proj_w, None, 1, D_MODEL, D_MODEL);
        let norm = unit_vec.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
        for v in &mut unit_vec {
            *v /= norm;
        }

        EncodedText {
            token_states: h,
            seq_len,
            pooled,
            unit_vec,
        }
    }

    pub fn encode_vec(&self, text: &str) -> Vec<f32> {
        self.encode_full(text).unit_vec
    }

    pub fn classify_polarity_encoded(&self, query: &EncodedText, passage: &EncodedText) -> PolarityResult {
        let q_proj = linear_rows(&query.pooled, &self.cross_q_w, None, 1, D_MODEL, D_MODEL);
        let k_proj = linear_rows(&passage.token_states, &self.cross_k_w, None, passage.seq_len, D_MODEL, D_MODEL);
        let scale = 1.0 / (D_MODEL as f32).sqrt();

        let mut att = vec![0.0f32; passage.seq_len];
        let mut max_a = f32::NEG_INFINITY;
        for t in 0..passage.seq_len {
            let kr = &k_proj[t * D_MODEL..(t + 1) * D_MODEL];
            let mut dot = 0.0f32;
            for c in 0..D_MODEL {
                dot += q_proj[c] * kr[c];
            }
            let v = dot * scale;
            att[t] = v;
            if v > max_a {
                max_a = v;
            }
        }
        let mut sum_a = 0.0f32;
        for v in &mut att {
            *v = (*v - max_a).exp();
            sum_a += *v;
        }
        let inv_a = 1.0 / sum_a.max(1e-12);

        let mut attended = vec![0.0f32; D_MODEL];
        for t in 0..passage.seq_len {
            let w = att[t] * inv_a;
            let row = &passage.token_states[t * D_MODEL..(t + 1) * D_MODEL];
            for c in 0..D_MODEL {
                attended[c] += row[c] * w;
            }
        }

        // Fuse global passage representation with focal attended passage span
        let mut feats = vec![0.0f32; D_MODEL * 4];
        for c in 0..D_MODEL {
            let pq = query.pooled[c];
            let pf = 0.5 * passage.pooled[c] + 0.5 * attended[c];
            feats[c] = pq;
            feats[D_MODEL + c] = pf;
            feats[2 * D_MODEL + c] = (pq - pf).abs();
            feats[3 * D_MODEL + c] = pq * pf;
        }

        let mut hid = linear_rows(&feats, &self.pol0_w, Some(&self.pol0_b), 1, D_MODEL * 4, D_MODEL);
        for v in &mut hid {
            *v = silu(*v);
        }
        let logits = linear_rows(&hid, &self.pol3_w, Some(&self.pol3_b), 1, D_MODEL, 3);
        let max_l = logits[0].max(logits[1]).max(logits[2]);
        let e0 = (logits[0] - max_l).exp();
        let e1 = (logits[1] - max_l).exp();
        let e2 = (logits[2] - max_l).exp();
        let inv = 1.0 / (e0 + e1 + e2).max(1e-12);
        PolarityResult {
            p_supports: e0 * inv,
            p_contradicts: e1 * inv,
            p_neutral: e2 * inv,
        }
    }

    pub fn classify_polarity(&self, query: &str, passage: &str) -> PolarityResult {
        let eq = self.encode_full(query);
        let ep = self.encode_full(passage);
        self.classify_polarity_encoded(&eq, &ep)
    }
}
