// VITA P2.4: Native Vulkan/WGSL Bitboard Compute Shader
// Exhaustively simulates & scores ALL 262,144 2D Outer-Totalistic Life-Like Universes (B0..8 / S0..8)
//
// Each GPU invocation owns ONE complete 32x32 periodic universe (packed into 32 u32 bitboards = 128 B!),
// runs exact 32-cell-parallel bitwise full-adder 8-neighbor counting for 64 generations,
// and computes VITA W2/W3 physical observables:
//   [0] density        : mean living cell density in steady window (t = 36..63)
//   [1] act1           : mean 1-step bit-flip activity
//   [2] act2           : mean 2-step wound/motion activity (filters period-2 blinkers!)
//   [3] ether_frac     : fraction of 16 (8x8) spatial quadrants with ZERO moving activity (quiet ether!)
//   [4] continuity     : fraction of moving act2 pixels persisting into dilated neighbor at t+1 (gliders!)
//   [5] particle_score : unsupervised Class-4 glider/particle richness index

struct ScanParams {
    start_rule: u32,
    count: u32,
    steps: u32,
    measure_start: u32,
};

@group(0) @binding(0) var<uniform> params: ScanParams;
@group(0) @binding(1) var<storage, read_write> out_metrics: array<f32>;

fn rotl1(x: u32) -> u32 {
    return (x << 1u) | (x >> 31u);
}

fn rotr1(x: u32) -> u32 {
    return (x >> 1u) | (x << 31u);
}

fn hash_u32(x_in: u32) -> u32 {
    var x = x_in;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    x = (x >> 16u) ^ x;
    return x;
}

@compute @workgroup_size(64, 1, 1)
fn scan_lifelike(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_idx = gid.x;
    if (local_idx >= params.count) {
        return;
    }
    let rule_id = params.start_rule + local_idx;

    var cur: array<u32, 32>;
    var prev1: array<u32, 32>;
    var nxt: array<u32, 32>;
    var prev_act2: array<u32, 32>;

    var sum_dens: f32 = 0.0;
    var sum_act1: f32 = 0.0;
    var sum_act2: f32 = 0.0;
    var sum_quiet_quads: f32 = 0.0;
    var sum_cont_hits: f32 = 0.0;
    var sum_cont_tot: f32 = 0.0;
    var n_meas: f32 = 0.0;

    let steps = params.steps;
    let m_start = params.measure_start;

    // Average over 2 independent deterministic ~30% random soups per universe
    // (eliminates single-seed transient variance while staying <100 ms total on Vulkan!)
    for (var trial: u32 = 0u; trial < 2u; trial = trial + 1u) {
        let seed_off = trial * 0x7f4a7c15u;
        for (var y: u32 = 0u; y < 32u; y = y + 1u) {
            let h1 = hash_u32(y * 2654435761u + 0x9e3779b9u + seed_off);
            let h2 = hash_u32(y * 2246822519u + 0x85ebca6bu + seed_off);
            let h3 = hash_u32(y * 3266489917u + 0xc2b2ae35u + seed_off);
            cur[y] = (h1 & h2) | (h1 & h3 & 0x55555555u);
            prev1[y] = 0u;
            prev_act2[y] = 0u;
        }

        for (var t: u32 = 0u; t < steps; t = t + 1u) {
        // 1. Advance 32x32 periodic universe by 1 exact generation using bit-parallel full adders
        for (var y: u32 = 0u; y < 32u; y = y + 1u) {
            let up = cur[(y + 31u) & 31u];
            let mid = cur[y];
            let dn = cur[(y + 1u) & 31u];

            let n0 = rotl1(up);
            let n1 = up;
            let n2 = rotr1(up);
            let n3 = rotl1(mid);
            let n4 = rotr1(mid);
            let n5 = rotl1(dn);
            let n6 = dn;
            let n7 = rotr1(dn);

            let a0 = n0 ^ n1 ^ n2;
            let a1 = (n0 & n1) | (n1 & n2) | (n0 & n2);
            let b0 = n3 ^ n4 ^ n5;
            let b1 = (n3 & n4) | (n4 & n5) | (n3 & n5);
            let c0 = n6 ^ n7;
            let c1 = n6 & n7;

            let s0 = a0 ^ b0 ^ c0;
            let k0 = (a0 & b0) | (b0 & c0) | (a0 & c0);
            let p1 = a1 ^ b1 ^ c1;
            let k1a = (a1 & b1) | (b1 & c1) | (a1 & c1);
            let s1 = p1 ^ k0;
            let k1b = p1 & k0;
            let s2 = k1a ^ k1b;
            let s3 = k1a & k1b;

            let ns0 = ~s0;
            let ns1 = ~s1;
            let ns2 = ~s2;
            let ns3 = ~s3;

            var born_m: u32 = 0u;
            var surv_m: u32 = 0u;

            // Unrolled 0..8 neighbor count masks
            let eq0 = ns3 & ns2 & ns1 & ns0;
            let eq1 = ns3 & ns2 & ns1 & s0;
            let eq2 = ns3 & ns2 & s1 & ns0;
            let eq3 = ns3 & ns2 & s1 & s0;
            let eq4 = ns3 & s2 & ns1 & ns0;
            let eq5 = ns3 & s2 & ns1 & s0;
            let eq6 = ns3 & s2 & s1 & ns0;
            let eq7 = ns3 & s2 & s1 & s0;
            let eq8 = s3 & ns2 & ns1 & ns0;

            if ((rule_id & 1u) != 0u) { born_m |= eq0; }
            if ((rule_id & 2u) != 0u) { born_m |= eq1; }
            if ((rule_id & 4u) != 0u) { born_m |= eq2; }
            if ((rule_id & 8u) != 0u) { born_m |= eq3; }
            if ((rule_id & 16u) != 0u) { born_m |= eq4; }
            if ((rule_id & 32u) != 0u) { born_m |= eq5; }
            if ((rule_id & 64u) != 0u) { born_m |= eq6; }
            if ((rule_id & 128u) != 0u) { born_m |= eq7; }
            if ((rule_id & 256u) != 0u) { born_m |= eq8; }

            if ((rule_id & 512u) != 0u) { surv_m |= eq0; }
            if ((rule_id & 1024u) != 0u) { surv_m |= eq1; }
            if ((rule_id & 2048u) != 0u) { surv_m |= eq2; }
            if ((rule_id & 4096u) != 0u) { surv_m |= eq3; }
            if ((rule_id & 8192u) != 0u) { surv_m |= eq4; }
            if ((rule_id & 16384u) != 0u) { surv_m |= eq5; }
            if ((rule_id & 32768u) != 0u) { surv_m |= eq6; }
            if ((rule_id & 65536u) != 0u) { surv_m |= eq7; }
            if ((rule_id & 131072u) != 0u) { surv_m |= eq8; }

            nxt[y] = (mid & surv_m) | ((~mid) & born_m);
        }

        // 2. Measure post-transient VITA W2/W3 observables
        if (t >= m_start) {
            var cur_act2: array<u32, 32>;
            var step_dens: u32 = 0u;
            var step_a1: u32 = 0u;
            var step_a2: u32 = 0u;
            for (var y: u32 = 0u; y < 32u; y = y + 1u) {
                let c_row = nxt[y];
                let a1_row = c_row ^ cur[y];
                let a2_row = c_row ^ prev1[y];
                cur_act2[y] = a2_row;
                step_dens += countOneBits(c_row);
                step_a1 += countOneBits(a1_row);
                step_a2 += countOneBits(a2_row);
            }
            sum_dens += f32(step_dens) / 1024.0;
            sum_act1 += f32(step_a1) / 1024.0;
            sum_act2 += f32(step_a2) / 1024.0;

            // Quiet-ether fraction across 16 (8x8) spatial quadrants (exact wound sparsity!)
            var q_quiet: u32 = 0u;
            for (var qy: u32 = 0u; qy < 4u; qy = qy + 1u) {
                var band_or: u32 = 0u;
                for (var dy: u32 = 0u; dy < 8u; dy = dy + 1u) {
                    band_or |= cur_act2[qy * 8u + dy];
                }
                if ((band_or & 0x000000FFu) == 0u) { q_quiet += 1u; }
                if ((band_or & 0x0000FF00u) == 0u) { q_quiet += 1u; }
                if ((band_or & 0x00FF0000u) == 0u) { q_quiet += 1u; }
                if ((band_or & 0xFF000000u) == 0u) { q_quiet += 1u; }
            }
            sum_quiet_quads += f32(q_quiet) / 16.0;

            // Glider / particle track continuity from prev_act2 -> dilated cur_act2
            if (t > m_start) {
                var hits: u32 = 0u;
                var tot: u32 = 0u;
                for (var y: u32 = 0u; y < 32u; y = y + 1u) {
                    let pa = prev_act2[y];
                    if (pa != 0u) {
                        let ca_up = cur_act2[(y + 31u) & 31u];
                        let ca_mid = cur_act2[y];
                        let ca_dn = cur_act2[(y + 1u) & 31u];
                        let row_or = ca_up | ca_mid | ca_dn;
                        let dil = row_or | rotl1(row_or) | rotr1(row_or);
                        hits += countOneBits(pa & dil);
                        tot += countOneBits(pa);
                    }
                }
                sum_cont_hits += f32(hits);
                sum_cont_tot += f32(tot);
            }
            for (var y: u32 = 0u; y < 32u; y = y + 1u) {
                prev_act2[y] = cur_act2[y];
            }
            n_meas += 1.0;
        }

        // Shift state history
        for (var y: u32 = 0u; y < 32u; y = y + 1u) {
            prev1[y] = cur[y];
            cur[y] = nxt[y];
        }
        }
    }

    let inv_n = 1.0 / max(1.0, n_meas);
    let dens = sum_dens * inv_n;
    let act1 = sum_act1 * inv_n;
    let act2 = sum_act2 * inv_n;
    let ether = sum_quiet_quads * inv_n;
    let cont = select(0.0, sum_cont_hits / sum_cont_tot, sum_cont_tot > 0.5);

    // Unsupervised Class-4 Particle Richness Score (zero rule-number peeking!):
    // Purely physical vacuum-stability check: act1 < 0.45 rejects B0 vacuum-strobe universes
    // without ever inspecting rule bits!
    var pscore: f32 = 0.0;
    if (act1 < 0.45 && act2 > 0.0015 && act2 < 0.25 && ether > 0.12 && dens > 0.008 && dens < 0.68) {
        let log_a = log(max(act2, 0.0001)) / 2.302585; // log10(act2)
        let d_a = (log_a + 1.55) / 0.65;
        let band = exp(-(d_a * d_a));
        let dens_pref = max(0.15, 1.0 - abs(dens - 0.12) * 1.4);
        pscore = ether * cont * band * dens_pref;
    }

    let base_out = local_idx * 6u;
    out_metrics[base_out + 0u] = dens;
    out_metrics[base_out + 1u] = act1;
    out_metrics[base_out + 2u] = act2;
    out_metrics[base_out + 3u] = ether;
    out_metrics[base_out + 4u] = cont;
    out_metrics[base_out + 5u] = pscore;
}
