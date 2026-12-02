// Native WGSL compute shaders for Mamba-130M (state-spaces/mamba-130m-hf) + Concept-Broca on wgpu.
// Exact dimensions: d_model=768, d_inner=1536, d_state=16, dt_rank=48, conv_k=4, vocab=50280.
//
// Kernels:
//   1. rmsnorm_fwd / rmsnorm_bwd            : RMSNorm over d_model=768 (1 workgroup per token)
//   2. split_in_proj / merge_in_proj_bwd    : split/merge [L, 3072] <-> x[L, 1536] & z[L, 1536]
//   3. conv1d_silu_fwd / conv1d_silu_bwd    : causal depthwise conv1d (k=4) + SiLU
//   4. split_x_proj / merge_x_proj_bwd      : split/merge [L, 80] <-> dt_in[L, 48], B[L, 16], C[L, 16]
//   5. selective_ssm_fwd / selective_ssm_bwd: register-resident 16-state Selective SSM scan (1 thread/channel!)
//   6. residual_add                         : y = a + b
//   7. vocab_ce_loss_grad                   : exact masked softmax CE loss & grad over vocab=50280
//   8. mamba_decode_step                    : O(1)-per-token cached conv1d + SSM step for fast generation

// ---------------------------------------------------------------------------
// 1. RMSNorm Forward & Backward (d_model = 768, 256 threads/wg -> 3 elems/thread)
// ---------------------------------------------------------------------------
struct RmsParams {
    seq_len: u32,
    d_model: u32,
    eps: f32,
    _p0: u32,
}

@group(0) @binding(0) var<uniform> rn_p: RmsParams;
@group(0) @binding(1) var<storage, read> rn_x: array<f32>;
@group(0) @binding(2) var<storage, read> rn_w: array<f32>;
@group(0) @binding(3) var<storage, read_write> rn_y: array<f32>;
@group(0) @binding(4) var<storage, read_write> rn_inv_rms: array<f32>;

var<workgroup> wg_red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn rmsnorm_fwd(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let t = wid.x;
    let tid = lid.x;
    if (t >= rn_p.seq_len) { return; }
    let dm = rn_p.d_model;
    let base = t * dm;

    var ss: f32 = 0.0;
    var c: u32 = tid;
    while (c < dm) {
        let v = rn_x[base + c];
        ss = ss + v * v;
        c = c + 256u;
    }
    wg_red[tid] = ss;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            wg_red[tid] = wg_red[tid] + wg_red[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let inv = 1.0 / sqrt(wg_red[0] / f32(dm) + rn_p.eps);
    if (tid == 0u) {
        rn_inv_rms[t] = inv;
    }
    c = tid;
    while (c < dm) {
        rn_y[base + c] = rn_x[base + c] * inv * rn_w[c];
        c = c + 256u;
    }
}

@group(0) @binding(0) var<uniform> rnb_p: RmsParams;
@group(0) @binding(1) var<storage, read> rnb_x: array<f32>;
@group(0) @binding(2) var<storage, read> rnb_w: array<f32>;
@group(0) @binding(3) var<storage, read> rnb_inv_rms: array<f32>;
@group(0) @binding(4) var<storage, read> rnb_dy: array<f32>;
@group(0) @binding(5) var<storage, read_write> rnb_dx: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn rmsnorm_bwd(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let t = wid.x;
    let tid = lid.x;
    if (t >= rnb_p.seq_len) { return; }
    let dm = rnb_p.d_model;
    let base = t * dm;
    let inv = rnb_inv_rms[t];

    // dot = sum_c (dy[c] * w[c] * x[c])
    var dot_acc: f32 = 0.0;
    var c: u32 = tid;
    while (c < dm) {
        dot_acc = dot_acc + rnb_dy[base + c] * rnb_w[c] * rnb_x[base + c];
        c = c + 256u;
    }
    wg_red[tid] = dot_acc;
    workgroupBarrier();
    var stride: u32 = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            wg_red[tid] = wg_red[tid] + wg_red[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let scale_c = wg_red[0] * (inv * inv * inv) / f32(dm);
    c = tid;
    while (c < dm) {
        let g = rnb_dy[base + c] * rnb_w[c] * inv - rnb_x[base + c] * scale_c;
        rnb_dx[base + c] = rnb_dx[base + c] + g;
        c = c + 256u;
    }
}

// ---------------------------------------------------------------------------
// 2. Split / Merge in_proj [L, 2*d_inner] <-> x_branch [L, d_inner] & z [L, d_inner]
// ---------------------------------------------------------------------------
struct SplitParams {
    seq_len: u32,
    d_inner: u32,
    dt_rank: u32,
    d_state: u32,
}

@group(0) @binding(0) var<uniform> sp_p: SplitParams;
@group(0) @binding(1) var<storage, read> sp_xz: array<f32>;
@group(0) @binding(2) var<storage, read_write> sp_x: array<f32>;
@group(0) @binding(3) var<storage, read_write> sp_z: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn split_in_proj(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = sp_p.seq_len * sp_p.d_inner;
    if (idx >= total) { return; }
    let t = idx / sp_p.d_inner;
    let c = idx % sp_p.d_inner;
    let row = t * (2u * sp_p.d_inner);
    sp_x[idx] = sp_xz[row + c];
    sp_z[idx] = sp_xz[row + sp_p.d_inner + c];
}

@group(0) @binding(0) var<uniform> mg_p: SplitParams;
@group(0) @binding(1) var<storage, read> mg_dx: array<f32>;
@group(0) @binding(2) var<storage, read> mg_dz: array<f32>;
@group(0) @binding(3) var<storage, read_write> mg_dxz: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn merge_in_proj_bwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = mg_p.seq_len * mg_p.d_inner;
    if (idx >= total) { return; }
    let t = idx / mg_p.d_inner;
    let c = idx % mg_p.d_inner;
    let row = t * (2u * mg_p.d_inner);
    mg_dxz[row + c] = mg_dx[idx];
    mg_dxz[row + mg_p.d_inner + c] = mg_dz[idx];
}

// ---------------------------------------------------------------------------
// 3. Causal Depthwise Conv1d (kernel=4) + SiLU Forward & Backward
//    conv_w layout: [d_inner, 4] (from HF [1536, 1, 4]), conv_b: [d_inner]
// ---------------------------------------------------------------------------
struct ConvParams {
    seq_len: u32,
    d_inner: u32,
    k_size: u32,
    _p0: u32,
}

@group(0) @binding(0) var<uniform> cv_p: ConvParams;
@group(0) @binding(1) var<storage, read> cv_x: array<f32>;
@group(0) @binding(2) var<storage, read> cv_w: array<f32>;
@group(0) @binding(3) var<storage, read> cv_b: array<f32>;
@group(0) @binding(4) var<storage, read_write> cv_pre: array<f32>;
@group(0) @binding(5) var<storage, read_write> cv_out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn conv1d_silu_fwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = cv_p.seq_len * cv_p.d_inner;
    if (idx >= total) { return; }
    let t = idx / cv_p.d_inner;
    let c = idx % cv_p.d_inner;
    let K = cv_p.k_size;
    var acc: f32 = cv_b[c];
    for (var j: u32 = 0u; j < K; j = j + 1u) {
        // Causal tap: x[t - (K - 1 - j), c] * w[c, j]
        let lag = (K - 1u) - j;
        if (t >= lag) {
            acc = acc + cv_x[(t - lag) * cv_p.d_inner + c] * cv_w[c * K + j];
        }
    }
    cv_pre[idx] = acc;
    let s = 1.0 / (1.0 + exp(-acc));
    cv_out[idx] = acc * s;
}

@group(0) @binding(0) var<uniform> cvb_p: ConvParams;
@group(0) @binding(1) var<storage, read> cvb_pre: array<f32>;
@group(0) @binding(2) var<storage, read> cvb_w: array<f32>;
@group(0) @binding(3) var<storage, read> cvb_dout: array<f32>;
@group(0) @binding(4) var<storage, read_write> cvb_dx: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn conv1d_silu_bwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = cvb_p.seq_len * cvb_p.d_inner;
    if (idx >= total) { return; }
    let t = idx / cvb_p.d_inner;
    let c = idx % cvb_p.d_inner;
    let K = cvb_p.k_size;
    var acc: f32 = 0.0;
    for (var j: u32 = 0u; j < K; j = j + 1u) {
        let lag = (K - 1u) - j;
        let t_out = t + lag;
        if (t_out < cvb_p.seq_len) {
            let o_idx = t_out * cvb_p.d_inner + c;
            let pre = cvb_pre[o_idx];
            let s = 1.0 / (1.0 + exp(-pre));
            let d_pre = cvb_dout[o_idx] * s * (1.0 + pre * (1.0 - s));
            acc = acc + d_pre * cvb_w[c * K + j];
        }
    }
    cvb_dx[idx] = acc;
}

// ---------------------------------------------------------------------------
// 4. Split / Merge x_proj [L, 80] <-> dt_in [L, 48], B [L, 16], C [L, 16]
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<uniform> sx_p: SplitParams;
@group(0) @binding(1) var<storage, read> sx_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> sx_dt: array<f32>;
@group(0) @binding(3) var<storage, read_write> sx_b: array<f32>;
@group(0) @binding(4) var<storage, read_write> sx_c: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn split_x_proj(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total_w = sx_p.dt_rank + 2u * sx_p.d_state;
    let idx = gid.x;
    if (idx >= sx_p.seq_len * total_w) { return; }
    let t = idx / total_w;
    let col = idx % total_w;
    let val = sx_in[idx];
    if (col < sx_p.dt_rank) {
        sx_dt[t * sx_p.dt_rank + col] = val;
    } else if (col < sx_p.dt_rank + sx_p.d_state) {
        sx_b[t * sx_p.d_state + (col - sx_p.dt_rank)] = val;
    } else {
        sx_c[t * sx_p.d_state + (col - sx_p.dt_rank - sx_p.d_state)] = val;
    }
}

@group(0) @binding(0) var<uniform> mx_p: SplitParams;
@group(0) @binding(1) var<storage, read> mx_ddt: array<f32>;
@group(0) @binding(2) var<storage, read> mx_db: array<f32>;
@group(0) @binding(3) var<storage, read> mx_dc: array<f32>;
@group(0) @binding(4) var<storage, read_write> mx_dxproj: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn merge_x_proj_bwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total_w = mx_p.dt_rank + 2u * mx_p.d_state;
    let idx = gid.x;
    if (idx >= mx_p.seq_len * total_w) { return; }
    let t = idx / total_w;
    let col = idx % total_w;
    var val: f32 = 0.0;
    if (col < mx_p.dt_rank) {
        val = mx_ddt[t * mx_p.dt_rank + col];
    } else if (col < mx_p.dt_rank + mx_p.d_state) {
        val = mx_db[t * mx_p.d_state + (col - mx_p.dt_rank)];
    } else {
        val = mx_dc[t * mx_p.d_state + (col - mx_p.dt_rank - mx_p.d_state)];
    }
    mx_dxproj[idx] = val;
}

// ---------------------------------------------------------------------------
// 5. Register-Resident Selective SSM Scan Forward & Backward (1 thread per channel c in 0..1536!)
//    Saves h_all[L, d_inner, 16] ONLY if save_states == 1 (used during backprop).
//    Also supports O(1) incremental decode via ssm_state_io when seq_len == 1.
// ---------------------------------------------------------------------------
struct SsmParams {
    seq_len: u32,
    d_inner: u32,
    d_state: u32,
    save_states: u32,
}

@group(0) @binding(0) var<uniform> sm_p: SsmParams;
@group(0) @binding(1) var<storage, read> sm_u: array<f32>;         // [L, 1536]
@group(0) @binding(2) var<storage, read> sm_dt_raw: array<f32>;    // [L, 1536] (after dt_proj + bias)
@group(0) @binding(3) var<storage, read> sm_B: array<f32>;         // [L, 16]
@group(0) @binding(4) var<storage, read> sm_C: array<f32>;         // [L, 16]
@group(0) @binding(5) var<storage, read> sm_z: array<f32>;         // [L, 1536]
@group(0) @binding(6) var<storage, read> sm_A_log: array<f32>;     // [1536, 16]
@group(0) @binding(7) var<storage, read> sm_D: array<f32>;         // [1536]
@group(0) @binding(8) var<storage, read_write> sm_y: array<f32>;   // [L, 1536]
@group(0) @binding(9) var<storage, read_write> sm_h_all: array<f32>; // [L, 1536, 16] or [1536, 16]

@compute @workgroup_size(128, 1, 1)
fn selective_ssm_fwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= sm_p.d_inner) { return; }

    var A_neg: array<f32, 16>;
    var h: array<f32, 16>;
    let a_base = c * 16u;
    for (var n: u32 = 0u; n < 16u; n = n + 1u) {
        A_neg[n] = -exp(sm_A_log[a_base + n]);
        if (sm_p.save_states == 2u) {
            // Incremental cached decode mode: load prior h[c, n] from sm_h_all
            h[n] = sm_h_all[a_base + n];
        } else {
            h[n] = 0.0;
        }
    }
    let D_c = sm_D[c];

    for (var t: u32 = 0u; t < sm_p.seq_len; t = t + 1u) {
        let tc = t * sm_p.d_inner + c;
        let u_val = sm_u[tc];
        let dt_r = sm_dt_raw[tc];
        // Numerically stable softplus(dt_r)
        let dt = select(dt_r, log(1.0 + exp(dt_r)), dt_r < 20.0);
        let bc_base = t * 16u;

        var y_ssm: f32 = D_c * u_val;
        for (var n: u32 = 0u; n < 16u; n = n + 1u) {
            let dA = exp(dt * A_neg[n]);
            let dB = dt * sm_B[bc_base + n];
            h[n] = dA * h[n] + dB * u_val;
            y_ssm = y_ssm + sm_C[bc_base + n] * h[n];
            if (sm_p.save_states == 1u) {
                sm_h_all[(tc * 16u) + n] = h[n];
            }
        }
        let z_val = sm_z[tc];
        let silu_z = z_val / (1.0 + exp(-z_val));
        sm_y[tc] = y_ssm * silu_z;
    }

    if (sm_p.save_states == 2u) {
        for (var n: u32 = 0u; n < 16u; n = n + 1u) {
            sm_h_all[a_base + n] = h[n];
        }
    }
}

// Backward pass for Selective SSM split into 2 clean, race-free kernels:
//   Pass A (selective_ssm_bwd): 1 thread per channel c in 0..1536, ZERO shared memory, ZERO barriers!
//     Computes exact du[L, 1536], d_dt_raw[L, 1536], dz[L, 1536], and per-channel dB_full[L, 1536, 16].
//   Pass B (reduce_ssm_bc): 1 workgroup per (t, n) in (L * 16), cleanly sums 1536 channels -> dB[L, 16] & dC[L, 16].

@group(0) @binding(0) var<uniform> smb_p: SsmParams;
@group(0) @binding(1) var<storage, read> smb_u: array<f32>;
@group(0) @binding(2) var<storage, read> smb_dt_raw: array<f32>;
@group(0) @binding(3) var<storage, read> smb_B: array<f32>;
@group(0) @binding(4) var<storage, read> smb_C: array<f32>;
@group(0) @binding(5) var<storage, read> smb_z: array<f32>;
@group(0) @binding(6) var<storage, read> smb_A_log: array<f32>;
@group(0) @binding(7) var<storage, read> smb_D: array<f32>;
@group(0) @binding(8) var<storage, read> smb_dy: array<f32>;
@group(0) @binding(9) var<storage, read> smb_h_all: array<f32>;
@group(0) @binding(10) var<storage, read_write> smb_du: array<f32>;
@group(0) @binding(11) var<storage, read_write> smb_ddt_raw: array<f32>;
@group(0) @binding(12) var<storage, read_write> smb_dz: array<f32>;
@group(0) @binding(13) var<storage, read_write> smb_dB_full: array<f32>; // [L, 1536, 16]

@compute @workgroup_size(128, 1, 1)
fn selective_ssm_bwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= smb_p.d_inner) { return; }

    var A_neg: array<f32, 16>;
    var dh: array<f32, 16>;
    let a_base = c * 16u;
    for (var n: u32 = 0u; n < 16u; n = n + 1u) {
        A_neg[n] = -exp(smb_A_log[a_base + n]);
        dh[n] = 0.0;
    }
    let D_c = smb_D[c];
    let L = smb_p.seq_len;

    for (var rev: u32 = 0u; rev < L; rev = rev + 1u) {
        let t = (L - 1u) - rev;
        let tc = t * smb_p.d_inner + c;
        let bc_base = t * 16u;

        let u_val = smb_u[tc];
        let dt_r = smb_dt_raw[tc];
        let dt = select(dt_r, log(1.0 + exp(dt_r)), dt_r < 20.0);
        let sig_dt = 1.0 / (1.0 + exp(-dt_r));
        let z_val = smb_z[tc];
        let sig_z = 1.0 / (1.0 + exp(-z_val));
        let silu_z = z_val * sig_z;
        let d_silu_z = sig_z * (1.0 + z_val * (1.0 - sig_z));

        var y_ssm: f32 = D_c * u_val;
        for (var n: u32 = 0u; n < 16u; n = n + 1u) {
            y_ssm = y_ssm + smb_C[bc_base + n] * smb_h_all[tc * 16u + n];
        }
        let dy_val = smb_dy[tc];
        smb_dz[tc] = dy_val * y_ssm * d_silu_z;
        let dy_ssm = dy_val * silu_z;

        var du_val: f32 = dy_ssm * D_c;
        var d_dt: f32 = 0.0;

        for (var n: u32 = 0u; n < 16u; n = n + 1u) {
            let t_prev = select(0u, t - 1u, t > 0u);
            let h_prev = select(0.0, smb_h_all[(t_prev * smb_p.d_inner + c) * 16u + n], t > 0u);
            let dh_tot = dh[n] + dy_ssm * smb_C[bc_base + n];
            let dA = exp(dt * A_neg[n]);
            let B_n = smb_B[bc_base + n];
            du_val = du_val + dh_tot * (dt * B_n);
            smb_dB_full[tc * 16u + n] = dh_tot * (dt * u_val);
            d_dt = d_dt + dh_tot * (dA * A_neg[n] * h_prev + B_n * u_val);
            dh[n] = dh_tot * dA;
        }

        smb_du[tc] = du_val;
        smb_ddt_raw[tc] = d_dt * sig_dt;
    }
}

// Pass B: Reduce dB_full[L, 1536, 16] and dy * silu(z) * h_all[L, 1536, 16] over c=0..1536 -> dB[L, 16], dC[L, 16].
// Dispatches (seq_len * 16) workgroups of 128 threads — one clean tree reduction per (t, n)!
@group(0) @binding(0) var<uniform> rb_p: SsmParams;
@group(0) @binding(1) var<storage, read> rb_dB_full: array<f32>;
@group(0) @binding(2) var<storage, read> rb_dy: array<f32>;
@group(0) @binding(3) var<storage, read> rb_z: array<f32>;
@group(0) @binding(4) var<storage, read> rb_h_all: array<f32>;
@group(0) @binding(5) var<storage, read_write> rb_dB_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> rb_dC_out: array<f32>;

var<workgroup> sm_b_red: array<f32, 128>;
var<workgroup> sm_c_red: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn reduce_ssm_parts(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tn = wid.x; // 0..(L * 16)
    let tid = lid.x;
    let t = tn / 16u;
    let n = tn % 16u;
    if (t >= rb_p.seq_len) { return; }

    var b_acc: f32 = 0.0;
    var c_acc: f32 = 0.0;
    var c: u32 = tid;
    while (c < rb_p.d_inner) {
        let tc = t * rb_p.d_inner + c;
        let tcn = tc * 16u + n;
        b_acc = b_acc + rb_dB_full[tcn];
        let z_val = rb_z[tc];
        let silu_z = z_val / (1.0 + exp(-z_val));
        c_acc = c_acc + (rb_dy[tc] * silu_z) * rb_h_all[tcn];
        c = c + 128u;
    }
    sm_b_red[tid] = b_acc;
    sm_c_red[tid] = c_acc;
    workgroupBarrier();

    var stride: u32 = 64u;
    while (stride > 0u) {
        if (tid < stride) {
            sm_b_red[tid] = sm_b_red[tid] + sm_b_red[tid + stride];
            sm_c_red[tid] = sm_c_red[tid] + sm_c_red[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) {
        rb_dB_out[tn] = sm_b_red[0];
        rb_dC_out[tn] = sm_c_red[0];
    }
}

// ---------------------------------------------------------------------------
// 6. Residual Add (y = a + b)
// ---------------------------------------------------------------------------
struct AddParams {
    n: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<uniform> ad_p: AddParams;
@group(0) @binding(1) var<storage, read> ad_a: array<f32>;
@group(0) @binding(2) var<storage, read> ad_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> ad_y: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn residual_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= ad_p.n) { return; }
    ad_y[i] = ad_a[i] + ad_b[i];
}

// ---------------------------------------------------------------------------
// 7. Masked Vocab Softmax Cross-Entropy Loss & Gradient (vocab = 50280)
//    1 workgroup (256 threads) per sequence position t in 0..seq_len.
//    If target[t] < 0 (masked), writes 0 gradient and 0 loss.
// ---------------------------------------------------------------------------
struct VocabCeParams {
    seq_len: u32,
    vocab: u32,
    inv_valid: f32, // 1.0 / sum_weights
    onset_pos: u32, // first target position; positions [onset_pos..onset_pos+4) get 6x onset weight!
}

@group(0) @binding(0) var<uniform> vce_p: VocabCeParams;
@group(0) @binding(1) var<storage, read> vce_logits: array<f32>;
@group(0) @binding(2) var<storage, read> vce_targets: array<i32>;
@group(0) @binding(3) var<storage, read_write> vce_dlogits: array<f32>;
@group(0) @binding(4) var<storage, read_write> vce_losses: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn vocab_ce_loss_grad(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let t = wid.x;
    let tid = lid.x;
    if (t >= vce_p.seq_len) { return; }
    let V = vce_p.vocab;
    let base = t * V;
    let tgt = vce_targets[t];
    if (tgt < 0) {
        var v: u32 = tid;
        while (v < V) {
            vce_dlogits[base + v] = 0.0;
            v = v + 256u;
        }
        if (tid == 0u) {
            vce_losses[t] = 0.0;
        }
        return;
    }

    // Pass 1: max logit
    var local_max: f32 = -1e30;
    var v: u32 = tid;
    while (v < V) {
        local_max = max(local_max, vce_logits[base + v]);
        v = v + 256u;
    }
    wg_red[tid] = local_max;
    workgroupBarrier();
    var stride: u32 = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            wg_red[tid] = max(wg_red[tid], wg_red[tid + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let max_val = wg_red[0];

    // Pass 2: sum exp
    var local_sum: f32 = 0.0;
    v = tid;
    while (v < V) {
        local_sum = local_sum + exp(vce_logits[base + v] - max_val);
        v = v + 256u;
    }
    wg_red[tid] = local_sum;
    workgroupBarrier();
    stride = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            wg_red[tid] = wg_red[tid] + wg_red[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let sum_exp = wg_red[0];
    let inv_sum = 1.0 / max(sum_exp, 1e-12);

    // Pass 3: gradient + scalar loss (optional 6x focus on first 8 tokens: style framing + fact selection onset!)
    let tgt_u = u32(tgt);
    let w_pos = select(1.0, 6.0, t >= vce_p.onset_pos && t < vce_p.onset_pos + 8u);
    if (tid == 0u) {
        let p_t = max(exp(vce_logits[base + tgt_u] - max_val) * inv_sum, 1e-12);
        vce_losses[t] = -log(p_t) * w_pos;
    }
    v = tid;
    while (v < V) {
        let p = exp(vce_logits[base + v] - max_val) * inv_sum;
        let y = select(0.0, 1.0, v == tgt_u);
        vce_dlogits[base + v] = (p - y) * (vce_p.inv_valid * w_pos);
        v = v + 256u;
    }
}

// ---------------------------------------------------------------------------
// 8. O(1) Single-Token Causal Conv1d State Update + SiLU (for fast autoregressive generation!)
//    conv_state: [d_inner, 4] shifted left by 1 each step
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<uniform> cs_p: ConvParams;
@group(0) @binding(1) var<storage, read> cs_x: array<f32>;         // [d_inner]
@group(0) @binding(2) var<storage, read> cs_w: array<f32>;         // [d_inner, 4]
@group(0) @binding(3) var<storage, read> cs_b: array<f32>;         // [d_inner]
@group(0) @binding(4) var<storage, read_write> cs_state: array<f32>; // [d_inner, 4]
@group(0) @binding(5) var<storage, read_write> cs_out: array<f32>; // [d_inner]

@compute @workgroup_size(256, 1, 1)
fn conv1d_step_silu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= cs_p.d_inner) { return; }
    let base = c * 4u;
    let s0 = cs_state[base + 1u];
    let s1 = cs_state[base + 2u];
    let s2 = cs_state[base + 3u];
    let s3 = cs_x[c];
    cs_state[base + 0u] = s0;
    cs_state[base + 1u] = s1;
    cs_state[base + 2u] = s2;
    cs_state[base + 3u] = s3;
    let acc = cs_b[c]
        + s0 * cs_w[base + 0u]
        + s1 * cs_w[base + 1u]
        + s2 * cs_w[base + 2u]
        + s3 * cs_w[base + 3u];
    cs_out[c] = acc / (1.0 + exp(-acc));
}
