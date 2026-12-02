// Tiled 16x16 shared-memory GEMM compute shader (Vulkan / DX12 / Metal via wgpu).
// Supports all 3 backpropagation GEMM layouts in one kernel:
//   mode 0: C[M, N] = A[M, K] @ B[K, N]        (forward or input grad)
//   mode 1: C[M, N] = A[M, K] @ B[N, K]^T      (forward Linear: X @ W^T)
//   mode 2: C[M, N] = A[K, M]^T @ B[K, N]      (weight grad: dY^T @ X)
// Optional bias add (has_bias == 1, bias[N]) and accumulation (accumulate == 1).

struct GemmParams {
    m: u32,
    n: u32,
    k: u32,
    mode: u32,
    has_bias: u32,
    accumulate: u32,
    alpha: f32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: GemmParams;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> c: array<f32>;

const TILE: u32 = 16u;
var<workgroup> tile_a: array<f32, 256>;
var<workgroup> tile_b: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn gemm_main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = gid.y;
    let col = gid.x;
    let ly = lid.y;
    let lx = lid.x;

    var acc: f32 = 0.0;
    let num_tiles = (params.k + TILE - 1u) / TILE;

    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let a_col = t * TILE + lx;
        let b_row = t * TILE + ly;

        var va: f32 = 0.0;
        if (row < params.m && a_col < params.k) {
            if (params.mode == 2u) {
                // A^T[row, a_col] = A[a_col, row] where A is [K, M]
                va = a[a_col * params.m + row];
            } else {
                // A[row, a_col] where A is [M, K]
                va = a[row * params.k + a_col];
            }
        }
        tile_a[ly * TILE + lx] = va;

        var vb: f32 = 0.0;
        if (b_row < params.k && col < params.n) {
            if (params.mode == 1u) {
                // B^T[b_row, col] = B[col, b_row] where B is [N, K]
                vb = b[col * params.k + b_row];
            } else {
                // B[b_row, col] where B is [K, N]
                vb = b[b_row * params.n + col];
            }
        }
        tile_b[ly * TILE + lx] = vb;

        workgroupBarrier();

        for (var i: u32 = 0u; i < TILE; i = i + 1u) {
            acc = acc + tile_a[ly * TILE + i] * tile_b[i * TILE + lx];
        }

        workgroupBarrier();
    }

    if (row < params.m && col < params.n) {
        var val = acc * params.alpha;
        if (params.has_bias == 1u) {
            val = val + bias[col];
        }
        let idx = row * params.n + col;
        if (params.accumulate == 1u) {
            c[idx] = c[idx] + val;
        } else {
            c[idx] = val;
        }
    }
}
