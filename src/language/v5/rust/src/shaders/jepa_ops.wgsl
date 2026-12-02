// GPU-resident WGSL kernels for VITA v5 Concept-JEPA (zero per-batch CPU readbacks).
// Covers:
//   1. gather_batch_f32 / gather_batch_u32  : gather shuffled sequences directly from VRAM
//   2. pack_step_input / unpack_step_dx     : assemble [z_cur, z_goal, h_prev, role_oh] on GPU
//   3. contractive_step_fwd / bwd           : contractive state blend + exact L2-norm fwd & bwd
//   4. reduce_bias_grad                     : exact column-sum bias gradient on GPU
//   5. vicreg_mean_std / vicreg_cov / vicreg_grad_loss : full VICReg + Cosine + MSE loss & grad on GPU
//   6. softmax_ce_grad                      : role classification loss & grad on GPU
//   7. add_inplace                          : z-carry gradient addition for open-loop BPTT

// ---------------------------------------------------------------------------
// 1. Gather batch sequences directly from VRAM dataset
// ---------------------------------------------------------------------------
struct GatherParams {
    bsz: u32,
    stride: u32,      // D for goals, K*D for steps, or K for roles
    step_offset: u32, // k * D for step k, or k for role k
    dim: u32,         // D (256) or 1
}

@group(0) @binding(0) var<uniform> g_p: GatherParams;
@group(0) @binding(1) var<storage, read> g_indices: array<u32>;
@group(0) @binding(2) var<storage, read> g_src_f32: array<f32>;
@group(0) @binding(3) var<storage, read_write> g_dst_f32: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn gather_step_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = g_p.bsz * g_p.dim;
    if (idx >= total) { return; }
    let b = idx / g_p.dim;
    let j = idx % g_p.dim;
    let seq = g_indices[b];
    g_dst_f32[idx] = g_src_f32[seq * g_p.stride + g_p.step_offset + j];
}

@group(0) @binding(0) var<uniform> gu_p: GatherParams;
@group(0) @binding(1) var<storage, read> gu_indices: array<u32>;
@group(0) @binding(2) var<storage, read> gu_src_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> gu_dst_u32: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn gather_role_u32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= gu_p.bsz) { return; }
    let seq = gu_indices[b];
    gu_dst_u32[b] = gu_src_u32[seq * gu_p.stride + gu_p.step_offset];
}

// ---------------------------------------------------------------------------
// 2. Pack [z_cur(D), z_goal(D), h_prev(SD), role_oh(R)] -> x_in[B, in_dim]
//    and unpack d_x[B, in_dim] -> dz_cur += d_x[:, 0..D], dh_prev += d_x[:, 2D..2D+SD]
// ---------------------------------------------------------------------------
struct PackParams {
    bsz: u32,
    d: u32,
    sd: u32,
    nr: u32,
    in_dim: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<uniform> pk_p: PackParams;
@group(0) @binding(1) var<storage, read> pk_z_cur: array<f32>;
@group(0) @binding(2) var<storage, read> pk_z_goal: array<f32>;
@group(0) @binding(3) var<storage, read> pk_h_prev: array<f32>;
@group(0) @binding(4) var<storage, read> pk_roles: array<u32>;
@group(0) @binding(5) var<storage, read_write> pk_x_out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn pack_step_input(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = pk_p.bsz * pk_p.in_dim;
    if (idx >= total) { return; }
    let b = idx / pk_p.in_dim;
    let c = idx % pk_p.in_dim;
    var val: f32 = 0.0;
    if (c < pk_p.d) {
        val = pk_z_cur[b * pk_p.d + c];
    } else if (c < 2u * pk_p.d) {
        val = pk_z_goal[b * pk_p.d + (c - pk_p.d)];
    } else if (c < 2u * pk_p.d + pk_p.sd) {
        val = pk_h_prev[b * pk_p.sd + (c - 2u * pk_p.d)];
    } else {
        let r_col = c - (2u * pk_p.d + pk_p.sd);
        if (r_col == (pk_roles[b] % pk_p.nr)) {
            val = 1.0;
        }
    }
    pk_x_out[idx] = val;
}

@group(0) @binding(0) var<uniform> up_p: PackParams;
@group(0) @binding(1) var<storage, read> up_dx: array<f32>;
@group(0) @binding(2) var<storage, read_write> up_dz_cur: array<f32>;
@group(0) @binding(3) var<storage, read_write> up_dh_prev: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn unpack_step_dx(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = up_p.bsz * up_p.d;
    if (idx >= total) { return; }
    let b = idx / up_p.d;
    let j = idx % up_p.d;
    let base = b * up_p.in_dim;
    up_dz_cur[idx] = up_dz_cur[idx] + up_dx[base + j];
    if (j < up_p.sd) {
        up_dh_prev[b * up_p.sd + j] = up_dh_prev[b * up_p.sd + j] + up_dx[base + 2u * up_p.d + j];
    }
}

// ---------------------------------------------------------------------------
// 3. Fused Contractive State Blend + L2-Normalization Forward & Backward
//    1 workgroup (256 threads) per batch item b in 0..bsz (assumes d == 256)
// ---------------------------------------------------------------------------
struct StepOpParams {
    bsz: u32,
    d: u32,
    alpha_h: f32,
    gamma: f32,
}

@group(0) @binding(0) var<uniform> sf_p: StepOpParams;
@group(0) @binding(1) var<storage, read> sf_z_cur: array<f32>;
@group(0) @binding(2) var<storage, read> sf_delta: array<f32>;
@group(0) @binding(3) var<storage, read> sf_h_prev: array<f32>;
@group(0) @binding(4) var<storage, read> sf_h_tanh: array<f32>;
@group(0) @binding(5) var<storage, read_write> sf_z_next: array<f32>;
@group(0) @binding(6) var<storage, read_write> sf_inv_norm: array<f32>;
@group(0) @binding(7) var<storage, read_write> sf_h_next: array<f32>;

var<workgroup> red_buf: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn contractive_step_fwd(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let b = wid.x;
    let j = lid.x;
    if (b >= sf_p.bsz || j >= sf_p.d) { return; }
    let idx = b * sf_p.d + j;

    // Contractive hidden blend
    sf_h_next[idx] = (1.0 - sf_p.alpha_h) * sf_h_prev[idx] + sf_p.alpha_h * sf_h_tanh[idx];

    // Residual concept step + parallel norm reduction
    let raw = sf_z_cur[idx] + sf_p.gamma * 0.5 * sf_delta[idx];
    red_buf[j] = raw * raw;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (j < stride) {
            red_buf[j] = red_buf[j] + red_buf[j + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    let inv_n = 1.0 / max(sqrt(red_buf[0]), 1e-6);
    if (j == 0u) {
        sf_inv_norm[b] = inv_n;
    }
    sf_z_next[idx] = raw * inv_n;
}

@group(0) @binding(0) var<uniform> sb_p: StepOpParams;
@group(0) @binding(1) var<storage, read> sb_z_next: array<f32>;
@group(0) @binding(2) var<storage, read> sb_inv_norm: array<f32>;
@group(0) @binding(3) var<storage, read> sb_dz_next: array<f32>;
@group(0) @binding(4) var<storage, read> sb_dh_next: array<f32>;
@group(0) @binding(5) var<storage, read_write> sb_d_delta: array<f32>;
@group(0) @binding(6) var<storage, read_write> sb_dz_cur: array<f32>;
@group(0) @binding(7) var<storage, read_write> sb_dh_tanh: array<f32>;
@group(0) @binding(8) var<storage, read_write> sb_dh_prev: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn contractive_step_bwd(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let b = wid.x;
    let j = lid.x;
    if (b >= sb_p.bsz || j >= sb_p.d) { return; }
    let idx = b * sb_p.d + j;

    let z_hat = sb_z_next[idx];
    let dz = sb_dz_next[idx];
    red_buf[j] = dz * z_hat;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (j < stride) {
            red_buf[j] = red_buf[j] + red_buf[j + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    let dot_val = red_buf[0];
    let inv_n = sb_inv_norm[b];
    let dz_raw = (dz - dot_val * z_hat) * inv_n;
    sb_dz_cur[idx] = dz_raw;
    sb_d_delta[idx] = dz_raw * (0.5 * sb_p.gamma);

    let dhn = sb_dh_next[idx];
    sb_dh_tanh[idx] = sb_p.alpha_h * dhn;
    sb_dh_prev[idx] = (1.0 - sb_p.alpha_h) * dhn;
}

// ---------------------------------------------------------------------------
// 4. Column-Sum Bias Gradient Reduction on GPU: db[col] += sum_b dy[b, col]
// ---------------------------------------------------------------------------
struct BiasParams {
    bsz: u32,
    out_dim: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<uniform> bi_p: BiasParams;
@group(0) @binding(1) var<storage, read> bi_dy: array<f32>;
@group(0) @binding(2) var<storage, read_write> bi_db: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn reduce_bias_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    if (col >= bi_p.out_dim) { return; }
    var acc: f32 = 0.0;
    for (var b: u32 = 0u; b < bi_p.bsz; b = b + 1u) {
        acc = acc + bi_dy[b * bi_p.out_dim + col];
    }
    bi_db[col] = bi_db[col] + acc;
}

// ---------------------------------------------------------------------------
// 5. GPU-Resident VICReg + Cosine + MSE Loss & Exact Gradient
//    Pass A (vicreg_stats): computes per-dim mean[D], std[D], centered[B, D]
//    Pass B (vicreg_cov):   computes off-diagonal cov[D, D] (16x16 workgroups)
//    Pass C (vicreg_grad):  computes exact grad dz_pred[B, D] + per-row loss[B]
// ---------------------------------------------------------------------------
struct VicregParams {
    bsz: u32,
    d: u32,
    sim_w: f32,
    var_w: f32,
    cov_w: f32,
    std_target: f32,
    add_carry: u32,
    _p0: u32,
}

@group(0) @binding(0) var<uniform> vs_p: VicregParams;
@group(0) @binding(1) var<storage, read> vs_pred: array<f32>;
@group(0) @binding(2) var<storage, read_write> vs_mean: array<f32>;
@group(0) @binding(3) var<storage, read_write> vs_std: array<f32>;
@group(0) @binding(4) var<storage, read_write> vs_centered: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn vicreg_stats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= vs_p.d) { return; }
    let inv_b = 1.0 / f32(vs_p.bsz);
    var m: f32 = 0.0;
    for (var b: u32 = 0u; b < vs_p.bsz; b = b + 1u) {
        m = m + vs_pred[b * vs_p.d + j];
    }
    m = m * inv_b;
    vs_mean[j] = m;

    var v: f32 = 0.0;
    for (var b: u32 = 0u; b < vs_p.bsz; b = b + 1u) {
        let c = vs_pred[b * vs_p.d + j] - m;
        vs_centered[b * vs_p.d + j] = c;
        v = v + c * c;
    }
    vs_std[j] = sqrt(v * inv_b + 1e-6);
}

@group(0) @binding(0) var<uniform> vc_p: VicregParams;
@group(0) @binding(1) var<storage, read> vc_centered: array<f32>;
@group(0) @binding(2) var<storage, read_write> vc_cov: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn vicreg_cov(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.y;
    let j = gid.x;
    if (i >= vc_p.d || j >= vc_p.d) { return; }
    if (i == j || vc_p.bsz < 4u) {
        vc_cov[i * vc_p.d + j] = 0.0;
        return;
    }
    var acc: f32 = 0.0;
    for (var b: u32 = 0u; b < vc_p.bsz; b = b + 1u) {
        acc = acc + vc_centered[b * vc_p.d + i] * vc_centered[b * vc_p.d + j];
    }
    vc_cov[i * vc_p.d + j] = acc / f32(vc_p.bsz - 1u);
}

@group(0) @binding(0) var<uniform> vg_p: VicregParams;
@group(0) @binding(1) var<storage, read> vg_pred: array<f32>;
@group(0) @binding(2) var<storage, read> vg_target: array<f32>;
@group(0) @binding(3) var<storage, read> vg_std: array<f32>;
@group(0) @binding(4) var<storage, read> vg_centered: array<f32>;
@group(0) @binding(5) var<storage, read> vg_cov: array<f32>;
@group(0) @binding(6) var<storage, read> vg_carry: array<f32>;
@group(0) @binding(7) var<storage, read_write> vg_grad: array<f32>;
@group(0) @binding(8) var<storage, read_write> vg_row_cos: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn vicreg_grad_loss(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let b = wid.x;
    let i = lid.x;
    if (b >= vg_p.bsz || i >= vg_p.d) { return; }
    let idx = b * vg_p.d + i;
    let p = vg_pred[idx];
    let t = vg_target[idx];
    let inv_b = 1.0 / f32(vg_p.bsz);
    let inv_bd = 1.0 / f32(vg_p.bsz * vg_p.d);

    // 1. Cosine + 0.5 * MSE grad
    var g = -vg_p.sim_w * inv_b * t + vg_p.sim_w * inv_bd * (p - t);

    // 2. Variance hinge grad
    if (vg_p.bsz >= 4u) {
        let sj = vg_std[i];
        if (sj < vg_p.std_target) {
            let factor = -vg_p.var_w / (f32(vg_p.d) * f32(vg_p.bsz) * sj);
            g = g + factor * vg_centered[idx];
        }

        // 3. Covariance off-diagonal grad: sum_j cov[i, j] * centered[b, j]
        var c_acc: f32 = 0.0;
        let cov_base = i * vg_p.d;
        let cen_base = b * vg_p.d;
        for (var j: u32 = 0u; j < vg_p.d; j = j + 1u) {
            c_acc = c_acc + vg_cov[cov_base + j] * vg_centered[cen_base + j];
        }
        let c_scale = vg_p.cov_w * (4.0 / (f32(vg_p.d) * f32(vg_p.bsz - 1u)));
        g = g + c_scale * c_acc;
    }

    if (vg_p.add_carry == 1u) {
        g = g + vg_carry[idx];
    }
    vg_grad[idx] = g;

    // Parallel reduction for row cosine similarity (used for fast GPU-side evaluation & logging)
    red_buf[i] = p * t;
    workgroupBarrier();
    var stride: u32 = 128u;
    while (stride > 0u) {
        if (i < stride) {
            red_buf[i] = red_buf[i] + red_buf[i + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (i == 0u) {
        vg_row_cos[b] = red_buf[0];
    }
}

// ---------------------------------------------------------------------------
// 6. Softmax Cross-Entropy Loss & Gradient for Role Head (7 classes)
// ---------------------------------------------------------------------------
struct CeParams {
    bsz: u32,
    n_classes: u32,
    weight: f32,
    _p0: u32,
}

@group(0) @binding(0) var<uniform> ce_p: CeParams;
@group(0) @binding(1) var<storage, read> ce_logits: array<f32>;
@group(0) @binding(2) var<storage, read> ce_targets: array<u32>;
@group(0) @binding(3) var<storage, read_write> ce_grad: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn softmax_ce_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= ce_p.bsz) { return; }
    let nc = ce_p.n_classes;
    let base = b * nc;
    var max_v: f32 = -1e30;
    for (var c: u32 = 0u; c < nc; c = c + 1u) {
        max_v = max(max_v, ce_logits[base + c]);
    }
    var sum_e: f32 = 0.0;
    for (var c: u32 = 0u; c < nc; c = c + 1u) {
        sum_e = sum_e + exp(ce_logits[base + c] - max_v);
    }
    let tgt = ce_targets[b] % nc;
    let scale = ce_p.weight / f32(ce_p.bsz);
    for (var c: u32 = 0u; c < nc; c = c + 1u) {
        let p = exp(ce_logits[base + c] - max_v) / sum_e;
        let y = select(0.0, 1.0, c == tgt);
        ce_grad[base + c] = (p - y) * scale;
    }
}
