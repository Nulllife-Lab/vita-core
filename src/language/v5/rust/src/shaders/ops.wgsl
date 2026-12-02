// Fused elementwise & optimizer WGSL shaders for VITA v5 Concept-JEPA on wgpu.

struct UnaryParams {
    n: u32,
    scalar: f32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<uniform> u_params: UnaryParams;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> g_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

// SiLU forward: y = x * sigmoid(x)
@compute @workgroup_size(256, 1, 1)
fn silu_fwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_params.n) { return; }
    let x = x_in[i];
    let s = 1.0 / (1.0 + exp(-x));
    y_out[i] = x * s;
}

// SiLU backward: dx = dy * (s + x * s * (1 - s))
@compute @workgroup_size(256, 1, 1)
fn silu_bwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_params.n) { return; }
    let x = x_in[i];
    let dy = g_in[i];
    let s = 1.0 / (1.0 + exp(-x));
    let ds = s * (1.0 + x * (1.0 - s));
    y_out[i] = dy * ds;
}

// Tanh forward: y = tanh(x)
@compute @workgroup_size(256, 1, 1)
fn tanh_fwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_params.n) { return; }
    y_out[i] = tanh(x_in[i]);
}

// Tanh backward: dx = dy * (1 - y^2)  where x_in stores y = tanh(pre)
@compute @workgroup_size(256, 1, 1)
fn tanh_bwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_params.n) { return; }
    let y = x_in[i];
    y_out[i] = g_in[i] * (1.0 - y * y);
}

// Fused AdamW optimizer step on GPU
struct AdamWParams {
    n: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    bc1: f32,       // 1 - beta1^t
    bc2: f32,       // 1 - beta2^t
    grad_scale: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<uniform> a_params: AdamWParams;
@group(0) @binding(1) var<storage, read_write> param_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> m_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_buf: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn adamw_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= a_params.n) { return; }
    let g = clamp(grad_buf[i] * a_params.grad_scale, -2.0, 2.0);
    var p = param_buf[i];
    let m = a_params.beta1 * m_buf[i] + (1.0 - a_params.beta1) * g;
    let v = a_params.beta2 * v_buf[i] + (1.0 - a_params.beta2) * g * g;
    m_buf[i] = m;
    v_buf[i] = v;
    let m_hat = m / a_params.bc1;
    let v_hat = v / a_params.bc2;
    p = p * (1.0 - a_params.lr * a_params.weight_decay) - a_params.lr * m_hat / (sqrt(v_hat) + a_params.eps);
    param_buf[i] = p;
    grad_buf[i] = 0.0;
}
