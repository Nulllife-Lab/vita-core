// VITA Level 3 (P3.1): Workgroup-Cooperative Vulkan/WGSL 3D Life-Like Universe Evaluator
// Evaluates candidate 54-bit 3D Moore-neighborhood rules (B0..26 / S0..26, 2^54 = 1.80e16 rule space!)
//
// Architecture:
//   - 1 Workgroup (64 threads) = 1 complete 16x16x16 (4,096-voxel) periodic 3D universe in LDS shared memory!
//   - Each thread owns 4 (z, y) 16-bit X-rows (64 voxels) -> exact 16-cell-parallel 26-neighbor CSA sum.
//   - All 64 threads evaluate the SAME 54-bit rule -> 100% branch-uniform wavefront execution!
//   - Outputs 6 physical observables per 3D universe:
//       [0] density, [1] act1, [2] act2, [3] ether_frac (64 4x4x4 octants), [4] continuity, [5] particle_score

struct Params3D {
    n_rules: u32,
    steps: u32,
    measure_start: u32,
    seed_salt: u32,
};

struct Rule54 {
    born_mask: u32, // bits 0..26
    surv_mask: u32, // bits 0..26
};

@group(0) @binding(0) var<uniform> params: Params3D;
@group(0) @binding(1) var<storage, read> rules: array<Rule54>;
@group(0) @binding(2) var<storage, read_write> out_metrics: array<f32>;

var<workgroup> cur_g: array<u32, 256>;
var<workgroup> nxt_g: array<u32, 256>;
var<workgroup> prev1_g: array<u32, 256>;
var<workgroup> act2_g: array<u32, 256>;
var<workgroup> prev_act2_g: array<u32, 256>;

var<workgroup> red_dens: array<u32, 64>;
var<workgroup> red_a1: array<u32, 64>;
var<workgroup> red_a2: array<u32, 64>;
var<workgroup> red_quiet: array<u32, 64>;
var<workgroup> red_hits: array<u32, 64>;
var<workgroup> red_tot: array<u32, 64>;

fn rotl16(x: u32) -> u32 {
    return ((x << 1u) | (x >> 15u)) & 0xFFFFu;
}

fn rotr16(x: u32) -> u32 {
    return ((x >> 1u) | (x << 15u)) & 0xFFFFu;
}

fn hash_u32(x_in: u32) -> u32 {
    var x = x_in;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    x = (x >> 16u) ^ x;
    return x;
}

// Exact bit-parallel sum of 9 1-bit masks (16 cells simultaneously) -> 4-bit vector (d0, d1, d2, d3)
fn add9_bits(
    v0: u32, v1: u32, v2: u32,
    v3: u32, v4: u32, v5: u32,
    v6: u32, v7: u32, v8: u32
) -> vec4<u32> {
    let a0 = v0 ^ v1 ^ v2;
    let a1 = (v0 & v1) | (v1 & v2) | (v0 & v2);
    let b0 = v3 ^ v4 ^ v5;
    let b1 = (v3 & v4) | (v4 & v5) | (v3 & v5);
    let c0 = v6 ^ v7 ^ v8;
    let c1 = (v6 & v7) | (v7 & v8) | (v6 & v8);

    let d0 = a0 ^ b0 ^ c0;
    let k0 = (a0 & b0) | (b0 & c0) | (a0 & c0);
    let t1 = a1 ^ b1 ^ c1;
    let k1a = (a1 & b1) | (b1 & c1) | (a1 & c1);
    let d1 = t1 ^ k0;
    let k1b = t1 & k0;
    let d2 = k1a ^ k1b;
    let d3 = k1a & k1b;
    return vec4<u32>(d0, d1, d2, d3);
}

@compute @workgroup_size(64, 1, 1)
fn scan_3d_lifelike(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let univ_idx = wid.x;
    if (univ_idx >= params.n_rules) {
        return;
    }
    let tid = lid.x;
    let rule = rules[univ_idx];
    let born_mask = rule.born_mask & 0x07FFFFFFu;
    let surv_mask = rule.surv_mask & 0x07FFFFFFu;
    let any_mask = born_mask | surv_mask;

    // Deterministic ~22% random 3D soup identical across all universes in a generation
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let r_idx = tid * 4u + k;
        let h1 = hash_u32(r_idx * 2654435761u + 0x9e3779b9u + params.seed_salt);
        let h2 = hash_u32(r_idx * 2246822519u + 0x85ebca6bu + params.seed_salt);
        let h3 = hash_u32(r_idx * 3266489917u + 0xc2b2ae35u + params.seed_salt);
        // h1 & h2 gives 25%; masking slightly with h3 gives ~22% (ideal for 26-neighbor 3D rules!)
        cur_g[r_idx] = (h1 & h2 & (h3 | 0xEEEEFFFFu)) & 0xFFFFu;
        prev1_g[r_idx] = 0u;
        act2_g[r_idx] = 0u;
        prev_act2_g[r_idx] = 0u;
    }
    workgroupBarrier();

    var sum_dens: f32 = 0.0;
    var sum_a1: f32 = 0.0;
    var sum_a2: f32 = 0.0;
    var sum_quiet: f32 = 0.0;
    var sum_hits: f32 = 0.0;
    var sum_tot: f32 = 0.0;
    var n_meas: f32 = 0.0;

    let steps = params.steps;
    let m_start = params.measure_start;

    for (var t: u32 = 0u; t < steps; t = t + 1u) {
        // 1. Advance 4 (z, y) rows per thread via exact 26-neighbor bit-parallel Moore sum
        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
            let r_idx = tid * 4u + k;
            let z = r_idx >> 4u;
            let y = r_idx & 15u;
            let zm = (z + 15u) & 15u;
            let zp = (z + 1u) & 15u;
            let ym = (y + 15u) & 15u;
            let yp = (y + 1u) & 15u;

            // Load 9 neighbor rows across (zm, z, zp) x (ym, y, yp)
            let r0 = cur_g[(zm << 4u) | ym];
            let r1 = cur_g[(zm << 4u) | y];
            let r2 = cur_g[(zm << 4u) | yp];
            let r3 = cur_g[(z << 4u) | ym];
            let r4 = cur_g[r_idx];
            let r5 = cur_g[(z << 4u) | yp];
            let r6 = cur_g[(zp << 4u) | ym];
            let r7 = cur_g[(zp << 4u) | y];
            let r8 = cur_g[(zp << 4u) | yp];

            // Horizontal 3-cell sums (and 2-cell sum excluding self for center r4)
            let l0 = rotl16(r0); let rr0 = rotr16(r0);
            let p0 = l0 ^ r0 ^ rr0; let q0 = (l0 & r0) | (r0 & rr0) | (l0 & rr0);

            let l1 = rotl16(r1); let rr1 = rotr16(r1);
            let p1 = l1 ^ r1 ^ rr1; let q1 = (l1 & r1) | (r1 & rr1) | (l1 & rr1);

            let l2 = rotl16(r2); let rr2 = rotr16(r2);
            let p2 = l2 ^ r2 ^ rr2; let q2 = (l2 & r2) | (r2 & rr2) | (l2 & rr2);

            let l3 = rotl16(r3); let rr3 = rotr16(r3);
            let p3 = l3 ^ r3 ^ rr3; let q3 = (l3 & r3) | (r3 & rr3) | (l3 & rr3);

            let l4 = rotl16(r4); let rr4 = rotr16(r4);
            let p4 = l4 ^ rr4; let q4 = l4 & rr4;

            let l5 = rotl16(r5); let rr5 = rotr16(r5);
            let p5 = l5 ^ r5 ^ rr5; let q5 = (l5 & r5) | (r5 & rr5) | (l5 & rr5);

            let l6 = rotl16(r6); let rr6 = rotr16(r6);
            let p6 = l6 ^ r6 ^ rr6; let q6 = (l6 & r6) | (r6 & rr6) | (l6 & rr6);

            let l7 = rotl16(r7); let rr7 = rotr16(r7);
            let p7 = l7 ^ r7 ^ rr7; let q7 = (l7 & r7) | (r7 & rr7) | (l7 & rr7);

            let l8 = rotl16(r8); let rr8 = rotr16(r8);
            let p8 = l8 ^ r8 ^ rr8; let q8 = (l8 & r8) | (r8 & rr8) | (l8 & rr8);

            let P = add9_bits(p0, p1, p2, p3, p4, p5, p6, p7, p8);
            let Q = add9_bits(q0, q1, q2, q3, q4, q5, q6, q7, q8);

            // Exact 5-bit count S = P + 2*Q (range 0..26) for all 16 X-voxels in parallel!
            let s0 = P.x;
            let s1 = P.y ^ Q.x;
            let c1 = P.y & Q.x;
            let s2 = P.z ^ Q.y ^ c1;
            let c2 = (P.z & Q.y) | (Q.y & c1) | (P.z & c1);
            let s3 = P.w ^ Q.z ^ c2;
            let c3 = (P.w & Q.z) | (Q.z & c2) | (P.w & c2);
            let s4 = Q.w ^ c3;

            let ns0 = (~s0) & 0xFFFFu;
            let ns1 = (~s1) & 0xFFFFu;
            let ns2 = (~s2) & 0xFFFFu;
            let ns3 = (~s3) & 0xFFFFu;
            let ns4 = (~s4) & 0xFFFFu;

            var born_m: u32 = 0u;
            var surv_m: u32 = 0u;
            // Branch-uniform loop across all 64 threads (identical rule across workgroup!)
            for (var cnt: u32 = 0u; cnt < 27u; cnt = cnt + 1u) {
                let bit = 1u << cnt;
                if ((any_mask & bit) != 0u) {
                    let m0 = select(ns0, s0, (cnt & 1u) != 0u);
                    let m1 = select(ns1, s1, (cnt & 2u) != 0u);
                    let m2 = select(ns2, s2, (cnt & 4u) != 0u);
                    let m3 = select(ns3, s3, (cnt & 8u) != 0u);
                    let m4 = select(ns4, s4, (cnt & 16u) != 0u);
                    let eq = m0 & m1 & m2 & m3 & m4;
                    if ((born_mask & bit) != 0u) { born_m |= eq; }
                    if ((surv_mask & bit) != 0u) { surv_m |= eq; }
                }
            }

            nxt_g[r_idx] = ((r4 & surv_m) | ((~r4) & born_m)) & 0xFFFFu;
        }
        workgroupBarrier();

        // 2. Post-transient 3D VITA observables
        if (t >= m_start) {
            var ld: u32 = 0u;
            var la1: u32 = 0u;
            var la2: u32 = 0u;
            for (var k: u32 = 0u; k < 4u; k = k + 1u) {
                let r_idx = tid * 4u + k;
                let nv = nxt_g[r_idx];
                let a1 = nv ^ cur_g[r_idx];
                let a2 = nv ^ prev1_g[r_idx];
                act2_g[r_idx] = a2;
                ld += countOneBits(nv);
                la1 += countOneBits(a1);
                la2 += countOneBits(a2);
            }
            workgroupBarrier();

            // Each thread tid checks 1 unique 4x4x4 3D octant (64 octants total!) for quiet ether
            let oz = (tid >> 4u) * 4u;
            let oy = ((tid >> 2u) & 3u) * 4u;
            let ox_shift = (tid & 3u) * 4u;
            var oct_or: u32 = 0u;
            for (var dz: u32 = 0u; dz < 4u; dz = dz + 1u) {
                let zb = (oz + dz) << 4u;
                for (var dy: u32 = 0u; dy < 4u; dy = dy + 1u) {
                    oct_or |= act2_g[zb | (oy + dy)];
                }
            }
            let is_quiet: u32 = select(0u, 1u, ((oct_or >> ox_shift) & 0xFu) == 0u);

            // 3D 27-cell dilated particle-track continuity from prev_act2_g -> act2_g
            var lhits: u32 = 0u;
            var ltot: u32 = 0u;
            if (t > m_start) {
                for (var k: u32 = 0u; k < 4u; k = k + 1u) {
                    let r_idx = tid * 4u + k;
                    let pa = prev_act2_g[r_idx];
                    if (pa != 0u) {
                        let z = r_idx >> 4u;
                        let y = r_idx & 15u;
                        let zm = (z + 15u) & 15u;
                        let zp = (z + 1u) & 15u;
                        let ym = (y + 15u) & 15u;
                        let yp = (y + 1u) & 15u;
                        let slice_or =
                            act2_g[(zm << 4u) | ym] | act2_g[(zm << 4u) | y] | act2_g[(zm << 4u) | yp] |
                            act2_g[(z << 4u) | ym]  | act2_g[r_idx]          | act2_g[(z << 4u) | yp]  |
                            act2_g[(zp << 4u) | ym] | act2_g[(zp << 4u) | y] | act2_g[(zp << 4u) | yp];
                        let dil3d = (slice_or | rotl16(slice_or) | rotr16(slice_or)) & 0xFFFFu;
                        lhits += countOneBits(pa & dil3d);
                        ltot += countOneBits(pa);
                    }
                }
            }

            red_dens[tid] = ld;
            red_a1[tid] = la1;
            red_a2[tid] = la2;
            red_quiet[tid] = is_quiet;
            red_hits[tid] = lhits;
            red_tot[tid] = ltot;
            workgroupBarrier();

            // Parallel workgroup tree reduction (64 -> 1)
            for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
                if (tid < stride) {
                    red_dens[tid] += red_dens[tid + stride];
                    red_a1[tid] += red_a1[tid + stride];
                    red_a2[tid] += red_a2[tid + stride];
                    red_quiet[tid] += red_quiet[tid + stride];
                    red_hits[tid] += red_hits[tid + stride];
                    red_tot[tid] += red_tot[tid + stride];
                }
                workgroupBarrier();
            }

            if (tid == 0u) {
                sum_dens += f32(red_dens[0]) / 4096.0;
                sum_a1 += f32(red_a1[0]) / 4096.0;
                sum_a2 += f32(red_a2[0]) / 4096.0;
                sum_quiet += f32(red_quiet[0]) / 64.0;
                sum_hits += f32(red_hits[0]);
                sum_tot += f32(red_tot[0]);
                n_meas += 1.0;
            }

            for (var k: u32 = 0u; k < 4u; k = k + 1u) {
                let r_idx = tid * 4u + k;
                prev_act2_g[r_idx] = act2_g[r_idx];
            }
            workgroupBarrier();
        }

        // Shift 3D state history
        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
            let r_idx = tid * 4u + k;
            prev1_g[r_idx] = cur_g[r_idx];
            cur_g[r_idx] = nxt_g[r_idx];
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        let inv_n = 1.0 / max(1.0, n_meas);
        let dens = sum_dens * inv_n;
        let act1 = sum_a1 * inv_n;
        let act2 = sum_a2 * inv_n;
        let ether = sum_quiet * inv_n;
        let cont = select(0.0, sum_hits / sum_tot, sum_tot > 0.5);

        // Unsupervised 3D Class-4 Particle Richness Index (zero rule-bit peeking!)
        var pscore: f32 = 0.0;
        if (act1 < 0.35 && act2 > 0.0012 && act2 < 0.22 && ether > 0.15 && dens > 0.004 && dens < 0.45) {
            let log_a = log(max(act2, 0.0001)) / 2.302585;
            let d_a = (log_a + 1.70) / 0.65;
            let band = exp(-(d_a * d_a));
            let dens_pref = max(0.15, 1.0 - abs(dens - 0.08) * 1.8);
            pscore = ether * cont * band * dens_pref;
        }

        let base_out = univ_idx * 6u;
        out_metrics[base_out + 0u] = dens;
        out_metrics[base_out + 1u] = act1;
        out_metrics[base_out + 2u] = act2;
        out_metrics[base_out + 3u] = ether;
        out_metrics[base_out + 4u] = cont;
        out_metrics[base_out + 5u] = pscore;
    }
}
