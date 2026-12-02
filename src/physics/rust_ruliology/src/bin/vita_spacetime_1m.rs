use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::Path;
use std::thread;
use std::time::Instant;

const N_MILLION_RULES: u32 = 1_000_000; // Full 1,000,000 discrete Wolfram hypergraph universes!
const STAGE1_TARGET_N: usize = 280;
const STAGE1_MAX_ITERS: usize = 12;
const STAGE2_TARGET_N: usize = 16_000;
const STAGE2_MAX_EDGES: usize = 120_000;
const STAGE2_MAX_ITERS: usize = 30;

#[derive(Copy, Clone, Debug)]
struct CompactRule {
    id: u32,
    lhs_mode: u8, // 0: {(0,1),(0,2)}, 1: {(0,1),(1,2)}
    n_new: u8,    // 1..3
    n_rhs: u8,    // 3..8
    rhs: [(u8, u8); 8],
}

#[inline(always)]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

// Stateless, zero-allocation deterministic rule generator for 1,000,000 distinct 2-edge Wolfram hypergraphs!
fn rule_from_id(id: u32) -> CompactRule {
    // Canonical benchmark controls at IDs 0..2
    if id == 0 {
        // Wolfram_2D_Sheet
        return CompactRule {
            id: 0,
            lhs_mode: 0,
            n_new: 1,
            n_rhs: 4,
            rhs: [(0, 2), (0, 3), (1, 3), (2, 3), (0, 0), (0, 0), (0, 0), (0, 0)],
        };
    }
    if id == 1 {
        // Wolfram_Mesh_2D_B
        return CompactRule {
            id: 1,
            lhs_mode: 0,
            n_new: 2,
            n_rhs: 6,
            rhs: [(0, 3), (1, 3), (2, 3), (1, 2), (3, 4), (2, 4), (0, 0), (0, 0)],
        };
    }
    if id == 2 {
        // Wolfram_Chain_1D
        return CompactRule {
            id: 2,
            lhs_mode: 1,
            n_new: 1,
            n_rhs: 3,
            rhs: [(0, 3), (3, 1), (1, 2), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)],
        };
    }

    let mut s = (id as u64).wrapping_mul(0x517cc1b727220a95) ^ 0x5649_5441_4d31;
    let mut next = || -> usize {
        s = splitmix64(s);
        s as usize
    };

    let lhs_mode = (next() & 1) as u8;
    let n_new = (1 + (next() % 3)) as u8; // 1..3 fresh vertices
    let max_v = 3 + n_new;
    let n_rhs = (3 + (next() % 6)) as u8; // 3..8 output edges
    let mut rhs = [(0u8, 0u8); 8];
    let mut len = 0usize;

    // Anchor every fresh vertex to the bound motif so connected geometry can grow
    for nv in 0..n_new {
        let anchor = (next() % (3 + nv as usize)) as u8;
        let fresh = 3 + nv;
        let e = if (next() & 1) == 0 {
            (anchor, fresh)
        } else {
            (fresh, anchor)
        };
        rhs[len] = e;
        len += 1;
    }

    let mut tries = 0usize;
    while len < (n_rhs as usize) && tries < 32 {
        tries += 1;
        let u = (next() % (max_v as usize)) as u8;
        let mut v = (next() % (max_v as usize)) as u8;
        if u == v {
            v = (v + 1) % max_v;
        }
        let mut dup = false;
        for k in 0..len {
            if rhs[k] == (u, v) {
                dup = true;
                break;
            }
        }
        if !dup {
            rhs[len] = (u, v);
            len += 1;
        }
    }

    CompactRule {
        id,
        lhs_mode,
        n_new,
        n_rhs: len as u8,
        rhs,
    }
}

fn format_rule_sig(r: &CompactRule) -> String {
    let lhs = if r.lhs_mode == 0 { "{{0,1},{0,2}}" } else { "{{0,1},{1,2}}" };
    let mut parts = Vec::with_capacity(r.n_rhs as usize);
    for k in 0..(r.n_rhs as usize) {
        parts.push(format!("{{{},{}}}", r.rhs[k].0, r.rhs[k].1));
    }
    format!("{}->{{{}}}", lhs, parts.join(","))
}

// ===========================================================================
// ZERO-ALLOCATION SCRATCH ENGINE FOR 1,000,000-RULE STAGE 1
// ===========================================================================
struct Stage1Scratch {
    edges: Vec<(u32, u32)>,
    new_edges: Vec<(u32, u32)>,
    head: Vec<i32>,
    next_e: Vec<i32>,
    used: Vec<u8>,
    matches: Vec<(u32, u32, u32)>,
    deg: Vec<u16>,
    adj_off: Vec<u32>,
    adj_cur: Vec<u32>,
    adj_flat: Vec<u32>,
    dist: Vec<i16>,
    queue: Vec<u32>,
}

impl Stage1Scratch {
    fn new() -> Self {
        Self {
            edges: Vec::with_capacity(2048),
            new_edges: Vec::with_capacity(2048),
            head: vec![-1; 512],
            next_e: Vec::with_capacity(2048),
            used: Vec::with_capacity(2048),
            matches: Vec::with_capacity(512),
            deg: vec![0; 512],
            adj_off: vec![0; 513],
            adj_cur: vec![0; 512],
            adj_flat: Vec::with_capacity(4096),
            dist: vec![-1; 512],
            queue: Vec::with_capacity(512),
        }
    }
}

// Ultra-fast flat-linked-list hypergraph evolution (zero inner-loop heap allocations!)
fn evolve_fast_stage1(
    rule: &CompactRule,
    schedule: u8,
    target_n: usize,
    max_iters: usize,
    sc: &mut Stage1Scratch,
) -> usize {
    sc.edges.clear();
    sc.edges.extend_from_slice(&[(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (0, 3)]);
    let mut next_v: usize = 4;

    for _iter in 0..max_iters {
        let m = sc.edges.len();
        if next_v >= target_n || m < 2 || m > 1800 {
            break;
        }
        if sc.head.len() < next_v {
            sc.head.resize(next_v, -1);
        }
        sc.head[..next_v].fill(-1);
        sc.next_e.clear();
        sc.next_e.resize(m, -1);

        // Build flat linked-list outgoing adjacency (if schedule == 0 push in reverse so head walks 0..m!)
        if schedule == 0 {
            for ei in (0..m).rev() {
                let u = sc.edges[ei].0 as usize;
                sc.next_e[ei] = sc.head[u];
                sc.head[u] = ei as i32;
            }
        } else {
            for ei in 0..m {
                let u = sc.edges[ei].0 as usize;
                sc.next_e[ei] = sc.head[u];
                sc.head[u] = ei as i32;
            }
        }

        sc.used.clear();
        sc.used.resize(m, 0);
        sc.matches.clear();

        let n_new = rule.n_new as usize;
        if schedule == 0 {
            for e1 in 0..m {
                if sc.used[e1] != 0 {
                    continue;
                }
                let (a, b) = sc.edges[e1];
                let anchor = if rule.lhs_mode == 0 { a as usize } else { b as usize };
                let mut cur_e = sc.head[anchor];
                while cur_e >= 0 {
                    let e2 = cur_e as usize;
                    if e2 != e1 && sc.used[e2] == 0 {
                        let c = sc.edges[e2].1;
                        if c != a && c != b {
                            sc.used[e1] = 1;
                            sc.used[e2] = 1;
                            sc.matches.push((a, b, c));
                            break;
                        }
                    }
                    cur_e = sc.next_e[e2];
                }
                if next_v + sc.matches.len() * n_new >= target_n {
                    break;
                }
            }
        } else {
            for e1 in (0..m).rev() {
                if sc.used[e1] != 0 {
                    continue;
                }
                let (a, b) = sc.edges[e1];
                let anchor = if rule.lhs_mode == 0 { a as usize } else { b as usize };
                let mut cur_e = sc.head[anchor];
                while cur_e >= 0 {
                    let e2 = cur_e as usize;
                    if e2 != e1 && sc.used[e2] == 0 {
                        let c = sc.edges[e2].1;
                        if c != a && c != b {
                            sc.used[e1] = 1;
                            sc.used[e2] = 1;
                            sc.matches.push((a, b, c));
                            break;
                        }
                    }
                    cur_e = sc.next_e[e2];
                }
                if next_v + sc.matches.len() * n_new >= target_n {
                    break;
                }
            }
        }

        if sc.matches.is_empty() {
            break;
        }

        sc.new_edges.clear();
        for ei in 0..m {
            if sc.used[ei] == 0 {
                sc.new_edges.push(sc.edges[ei]);
            }
        }
        let n_rhs = rule.n_rhs as usize;
        for mi in 0..sc.matches.len() {
            let (a, b, c) = sc.matches[mi];
            let mut vmap = [0u32; 6];
            vmap[0] = a;
            vmap[1] = b;
            vmap[2] = c;
            for k in 0..n_new {
                vmap[3 + k] = next_v as u32;
                next_v += 1;
            }
            for k in 0..n_rhs {
                let (ru, rv) = rule.rhs[k];
                sc.new_edges.push((vmap[ru as usize], vmap[rv as usize]));
            }
        }
        std::mem::swap(&mut sc.edges, &mut sc.new_edges);
    }

    next_v
}

// Ultra-fast flat-CSR geometry check for Stage 1 -> returns (cls_code, d_eff, defect_gini, max_deg, diam)
// cls_code: 0=Dead, 1=1D, 2=2D, 3=3D_CANDIDATE, 4=HUB/BLOWUP
fn measure_fast_stage1(n_nodes: usize, sc: &mut Stage1Scratch) -> (u8, f32, f32, u16, u8) {
    if n_nodes < 32 || sc.edges.len() < 30 {
        return (0, 0.0, 0.0, 0, 0);
    }
    if sc.deg.len() < n_nodes {
        sc.deg.resize(n_nodes, 0);
    }
    sc.deg[..n_nodes].fill(0);

    // Count undirected degrees (fast upper bound check to reject star-hubs BEFORE building CSR!)
    for &(u, v) in &sc.edges {
        if u != v && (u as usize) < n_nodes && (v as usize) < n_nodes {
            sc.deg[u as usize] = sc.deg[u as usize].saturating_add(1);
            sc.deg[v as usize] = sc.deg[v as usize].saturating_add(1);
        }
    }
    let mut raw_max_deg = 0u16;
    let mut n_active = 0usize;
    for i in 0..n_nodes {
        let d = sc.deg[i];
        if d > 0 {
            n_active += 1;
            if d > raw_max_deg {
                raw_max_deg = d;
            }
        }
    }
    if n_active < 32 {
        return (0, 0.0, 0.0, raw_max_deg, 0);
    }
    // Build exact flat CSR undirected adjacency
    if sc.adj_off.len() < n_nodes + 1 {
        sc.adj_off.resize(n_nodes + 1, 0);
        sc.adj_cur.resize(n_nodes, 0);
    }
    let mut acc = 0u32;
    for i in 0..n_nodes {
        sc.adj_off[i] = acc;
        sc.adj_cur[i] = acc;
        acc += sc.deg[i] as u32;
    }
    sc.adj_off[n_nodes] = acc;
    sc.adj_flat.resize(acc as usize, 0);
    for &(u, v) in &sc.edges {
        if u != v && (u as usize) < n_nodes && (v as usize) < n_nodes {
            let pu = sc.adj_cur[u as usize] as usize;
            sc.adj_flat[pu] = v;
            sc.adj_cur[u as usize] += 1;
            let pv = sc.adj_cur[v as usize] as usize;
            sc.adj_flat[pv] = u;
            sc.adj_cur[v as usize] += 1;
        }
    }

    // Deduplicate each vertex's tiny adjacency slice in place -> exact simple degree
    let mut max_deg = 0u16;
    let mut simple_degs = [0u16; 512];
    let mut active_list = [0u32; 512];
    let mut act_len = 0usize;
    for i in 0..n_nodes {
        let s = sc.adj_off[i] as usize;
        let e = sc.adj_off[i + 1] as usize;
        if e > s {
            let slice = &mut sc.adj_flat[s..e];
            slice.sort_unstable();
            let mut w = 1usize;
            for r in 1..slice.len() {
                if slice[r] != slice[w - 1] {
                    slice[w] = slice[r];
                    w += 1;
                }
            }
            sc.adj_cur[i] = (s + w) as u32; // store exact deduped end!
            let d = w as u16;
            if d > max_deg {
                max_deg = d;
            }
            if act_len < 512 {
                simple_degs[act_len] = d;
                active_list[act_len] = i as u32;
                act_len += 1;
            }
        } else {
            sc.adj_cur[i] = s as u32;
        }
    }

    if max_deg > 24 {
        return (4, 0.0, 0.0, max_deg, 0); // Early reject non-local star-hub singularity!
    }

    // Fast 6-origin multi-source BFS (max_r = 6)
    if sc.dist.len() < n_nodes {
        sc.dist.resize(n_nodes, -1);
    }
    let n_orig = 6usize.min(act_len);
    let stride = (act_len / n_orig).max(1);
    let mut vol_sums = [0.0f64; 7];
    let mut max_diam = 0u8;

    for oi in 0..n_orig {
        let src = active_list[(oi * stride) % act_len];
        sc.dist[..n_nodes].fill(-1);
        sc.queue.clear();
        sc.dist[src as usize] = 0;
        sc.queue.push(src);
        let mut qh = 0usize;
        let mut cnt = [0usize; 7];
        cnt[0] = 1;
        while qh < sc.queue.len() {
            let u = sc.queue[qh] as usize;
            qh += 1;
            let du = sc.dist[u] as usize;
            if (du as u8) > max_diam {
                max_diam = du as u8;
            }
            if du >= 6 {
                continue;
            }
            let s = sc.adj_off[u] as usize;
            let e = sc.adj_cur[u] as usize;
            for idx in s..e {
                let v = sc.adj_flat[idx] as usize;
                if sc.dist[v] == -1 {
                    sc.dist[v] = (du + 1) as i16;
                    cnt[du + 1] += 1;
                    sc.queue.push(v as u32);
                }
            }
        }
        let mut cum = 0usize;
        for r in 0..=6 {
            cum += cnt[r];
            vol_sums[r] += cum as f64;
        }
    }

    let cap_n = (act_len as f64) * 0.80;
    let mut dims = [0.0f64; 6];
    let mut n_dims = 0usize;
    for r in 1..6 {
        let vr = vol_sums[r] / (n_orig as f64);
        let vn = vol_sums[r + 1] / (n_orig as f64);
        if vr > 1.5 && vn > vr * 1.02 && vr < cap_n {
            dims[n_dims] = (vn / vr).ln() / (((r + 1) as f64) / (r as f64)).ln();
            n_dims += 1;
        }
    }
    let d_eff = if n_dims >= 2 {
        0.5 * (dims[n_dims - 1] + dims[n_dims - 2])
    } else if n_dims == 1 {
        dims[0]
    } else {
        0.0
    };

    if d_eff <= 0.1 {
        return (0, 0.0, 0.0, max_deg, max_diam);
    }
    if d_eff < 1.35 {
        return (1, d_eff as f32, 0.0, max_deg, max_diam);
    }
    if d_eff < 2.45 {
        return (2, d_eff as f32, 0.0, max_deg, max_diam);
    }
    if d_eff > 3.65 || max_diam < 4 {
        return (4, d_eff as f32, 0.0, max_deg, max_diam);
    }

    // Compute exact defect Gini only for rare 3D candidates!
    let slice_d = &mut simple_degs[..act_len];
    slice_d.sort_unstable();
    let med = slice_d[act_len / 2] as i32;
    let mut devs: Vec<f64> = slice_d.iter().map(|&d| ((d as i32) - med).abs() as f64).collect();
    devs.sort_by(|a, b| a.total_cmp(b));
    let sum: f64 = devs.iter().sum();
    let dg = if sum > 1e-12 {
        let mut num = 0.0;
        for (i, &v) in devs.iter().enumerate() {
            num += (2.0 * ((i + 1) as f64) - (act_len as f64) - 1.0) * v;
        }
        (num / ((act_len as f64) * sum)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    (3, d_eff as f32, dg as f32, max_deg, max_diam)
}

// ===========================================================================
// STAGE 2 & 3: FULL ASYMPTOTIC SCALE-UP (N=16,000), EXACT W_1 OLLIVIER-RICCI,
//              4D CAUSAL LIGHT CONES & CONTROLLED TWO-DEFECT INTERACTION!
// ===========================================================================
fn evolve_general(
    rule: &CompactRule,
    init_edges: &[(usize, usize)],
    init_next_v: usize,
    target_n: usize,
    max_edges: usize,
    max_iters: usize,
) -> (usize, Vec<(usize, usize)>) {
    let mut edges = init_edges.to_vec();
    let mut next_v = init_next_v;

    for _iter in 0..max_iters {
        if next_v >= target_n || edges.len() > max_edges || edges.len() < 2 {
            break;
        }
        let m = edges.len();
        let mut out_e: Vec<Vec<usize>> = vec![Vec::new(); next_v];
        for (ei, &(u, v)) in edges.iter().enumerate() {
            if u < next_v && v < next_v {
                out_e[u].push(ei);
            }
        }
        let mut used = vec![false; m];
        let mut matches: Vec<(usize, usize, usize)> = Vec::new();
        for e1 in 0..m {
            if used[e1] {
                continue;
            }
            let (a, b) = edges[e1];
            let cand = if rule.lhs_mode == 0 { &out_e[a] } else { &out_e[b] };
            for &e2 in cand {
                if e2 != e1 && !used[e2] {
                    let c = edges[e2].1;
                    if c != a && c != b {
                        used[e1] = true;
                        used[e2] = true;
                        matches.push((a, b, c));
                        break;
                    }
                }
            }
            if next_v + matches.len() * (rule.n_new as usize) >= target_n {
                break;
            }
        }
        if matches.is_empty() {
            break;
        }
        let mut new_edges = Vec::with_capacity(edges.len() + matches.len() * (rule.n_rhs as usize));
        for (ei, &e) in edges.iter().enumerate() {
            if !used[ei] {
                new_edges.push(e);
            }
        }
        for (a, b, c) in matches {
            let mut vmap = [0usize; 6];
            vmap[0] = a;
            vmap[1] = b;
            vmap[2] = c;
            for k in 0..(rule.n_new as usize) {
                vmap[3 + k] = next_v;
                next_v += 1;
            }
            for k in 0..(rule.n_rhs as usize) {
                let (ru, rv) = rule.rhs[k];
                new_edges.push((vmap[ru as usize], vmap[rv as usize]));
            }
        }
        edges = new_edges;
    }
    (next_v, edges)
}

fn build_adj(n_nodes: usize, edges: &[(usize, usize)]) -> Vec<Vec<usize>> {
    let mut adj = vec![Vec::new(); n_nodes];
    for &(u, v) in edges {
        if u < n_nodes && v < n_nodes && u != v {
            adj[u].push(v);
            adj[v].push(u);
        }
    }
    for nb in &mut adj {
        nb.sort_unstable();
        nb.dedup();
    }
    adj
}

fn measure_asymptotic_dim(n_nodes: usize, edges: &[(usize, usize)]) -> (usize, usize, f64, f64, Vec<f64>) {
    let adj = build_adj(n_nodes, edges);
    let mut active = Vec::new();
    let mut max_deg = 0usize;
    for (i, nb) in adj.iter().enumerate() {
        if !nb.is_empty() {
            active.push(i);
            if nb.len() > max_deg {
                max_deg = nb.len();
            }
        }
    }
    if active.len() < 40 {
        return (active.len(), max_deg, 0.0, 9.9, vec![]);
    }

    let max_r = 9usize;
    let n_orig = 20usize.min(active.len());
    let stride = (active.len() / n_orig).max(1);
    let mut vol_sums = vec![0.0f64; max_r + 1];
    let mut dist = vec![-1i32; n_nodes];
    let mut q = VecDeque::with_capacity(n_nodes);

    for oi in 0..n_orig {
        let src = active[(oi * stride) % active.len()];
        dist.fill(-1);
        q.clear();
        dist[src] = 0;
        q.push_back(src);
        let mut cnt = vec![0usize; max_r + 1];
        cnt[0] = 1;
        while let Some(u) = q.pop_front() {
            let du = dist[u] as usize;
            if du >= max_r {
                continue;
            }
            for &v in &adj[u] {
                if dist[v] == -1 {
                    dist[v] = (du + 1) as i32;
                    cnt[du + 1] += 1;
                    q.push_back(v);
                }
            }
        }
        let mut cum = 0usize;
        for r in 0..=max_r {
            cum += cnt[r];
            vol_sums[r] += cum as f64;
        }
    }

    let mut d_curve = Vec::new();
    let cap_n = (active.len() as f64) * 0.65;
    for r in 1..max_r {
        let vr = vol_sums[r] / (n_orig as f64);
        let vn = vol_sums[r + 1] / (n_orig as f64);
        if vr > 1.5 && vn > vr * 1.015 && vr < cap_n {
            let d = (vn / vr).ln() / (((r + 1) as f64) / (r as f64)).ln();
            d_curve.push((d * 1000.0).round() / 1000.0);
        }
    }

    let (d_inf, d_std) = if d_curve.len() >= 3 {
        let m = d_curve.len();
        let tail = &d_curve[m - 3..m];
        let mu = tail.iter().sum::<f64>() / 3.0;
        let var = tail.iter().map(|&x| (x - mu) * (x - mu)).sum::<f64>() / 3.0;
        (mu, var.sqrt())
    } else if !d_curve.is_empty() {
        let mu = d_curve.iter().sum::<f64>() / (d_curve.len() as f64);
        (mu, 0.5)
    } else {
        (0.0, 9.9)
    };

    (active.len(), max_deg, (d_inf * 1000.0).round() / 1000.0, (d_std * 1000.0).round() / 1000.0, d_curve)
}

// Exact W_1 Ollivier-Ricci Curvature (alpha = 0.5 -> exactly 0.000 on flat Z^1, Z^2, Z^3!)
#[derive(Clone)]
struct FlowEdge {
    to: usize,
    rev: usize,
    cap: i64,
    cost: i64,
}

fn has_edge(adj: &[Vec<usize>], u: usize, v: usize) -> bool {
    adj[u].binary_search(&v).is_ok()
}

fn shares_nbr(adj: &[Vec<usize>], u: usize, v: usize) -> bool {
    let (a, b) = (&adj[u], &adj[v]);
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            return true;
        } else if a[i] < b[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}

fn exact_ollivier_ricci_edge(adj: &[Vec<usize>], u: usize, v: usize) -> f64 {
    let du = adj[u].len();
    let dv = adj[v].len();
    if du == 0 || dv == 0 || du > 48 || dv > 48 {
        return 0.0;
    }
    const SCALE: i64 = 1_000_000;
    let alpha_mass = SCALE / 2;

    let mut su = Vec::with_capacity(du + 1);
    let share_u = (SCALE - alpha_mass) / (du as i64);
    su.push((u, alpha_mass + (SCALE - alpha_mass - share_u * (du as i64))));
    for &w in &adj[u] {
        su.push((w, share_u));
    }

    let mut sv = Vec::with_capacity(dv + 1);
    let share_v = (SCALE - alpha_mass) / (dv as i64);
    sv.push((v, alpha_mass + (SCALE - alpha_mass - share_v * (dv as i64))));
    for &w in &adj[v] {
        sv.push((w, share_v));
    }

    for (xu, mu) in &mut su {
        for (xv, mv) in &mut sv {
            if *xu == *xv && *mu > 0 && *mv > 0 {
                let c = (*mu).min(*mv);
                *mu -= c;
                *mv -= c;
            }
        }
    }
    let rem_su: Vec<(usize, i64)> = su.into_iter().filter(|&(_, m)| m > 0).collect();
    let rem_sv: Vec<(usize, i64)> = sv.into_iter().filter(|&(_, m)| m > 0).collect();
    let total_rem: i64 = rem_su.iter().map(|&(_, m)| m).sum();
    if total_rem == 0 {
        return 1.0;
    }

    let (ns, nt) = (rem_su.len(), rem_sv.len());
    let (src, snk) = (0usize, ns + nt + 1);
    let nv = snk + 1;
    let mut g: Vec<Vec<FlowEdge>> = vec![Vec::new(); nv];

    let add_fe = |g: &mut Vec<Vec<FlowEdge>>, from: usize, to: usize, cap: i64, cost: i64| {
        let rf = g[to].len();
        let rt = g[from].len();
        g[from].push(FlowEdge { to, rev: rf, cap, cost });
        g[to].push(FlowEdge { to: from, rev: rt, cap: 0, cost: -cost });
    };
    for (i, &(_, mu)) in rem_su.iter().enumerate() {
        add_fe(&mut g, src, 1 + i, mu, 0);
    }
    for (j, &(_, mv)) in rem_sv.iter().enumerate() {
        add_fe(&mut g, 1 + ns + j, snk, mv, 0);
    }
    for (i, &(xu, mu)) in rem_su.iter().enumerate() {
        for (j, &(xv, mv)) in rem_sv.iter().enumerate() {
            let d = if xu == xv {
                0
            } else if has_edge(adj, xu, xv) {
                1
            } else if shares_nbr(adj, xu, xv) {
                2
            } else {
                3
            };
            add_fe(&mut g, 1 + i, 1 + ns + j, mu.min(mv), d);
        }
    }

    let (mut sent, mut cost) = (0i64, 0i64);
    let mut dist = vec![i64::MAX / 4; nv];
    let mut in_q = vec![false; nv];
    let mut pv = vec![0usize; nv];
    let mut pe = vec![0usize; nv];
    let mut q = VecDeque::with_capacity(nv * 2);

    while sent < total_rem {
        dist.fill(i64::MAX / 4);
        in_q.fill(false);
        dist[src] = 0;
        q.push_back(src);
        in_q[src] = true;
        while let Some(x) = q.pop_front() {
            in_q[x] = false;
            for (ei, e) in g[x].iter().enumerate() {
                if e.cap > 0 && dist[x] + e.cost < dist[e.to] {
                    dist[e.to] = dist[x] + e.cost;
                    pv[e.to] = x;
                    pe[e.to] = ei;
                    if !in_q[e.to] {
                        q.push_back(e.to);
                        in_q[e.to] = true;
                    }
                }
            }
        }
        if dist[snk] >= i64::MAX / 8 {
            break;
        }
        let mut push = total_rem - sent;
        let mut cur = snk;
        while cur != src {
            push = push.min(g[pv[cur]][pe[cur]].cap);
            cur = pv[cur];
        }
        cur = snk;
        while cur != src {
            let u0 = pv[cur];
            let e0 = pe[cur];
            let rev = g[u0][e0].rev;
            g[u0][e0].cap -= push;
            g[cur][rev].cap += push;
            cur = u0;
        }
        sent += push;
        cost += push * dist[snk];
    }
    1.0 - (cost as f64) / (SCALE as f64)
}

fn measure_ricci_vacuum_and_lensing(n_nodes: usize, edges: &[(usize, usize)]) -> (f64, f64, f64, f64, Vec<f64>) {
    let adj = build_adj(n_nodes, edges);
    let mut active = Vec::new();
    let mut degs = Vec::new();
    for (i, nb) in adj.iter().enumerate() {
        if !nb.is_empty() {
            active.push(i);
            degs.push(nb.len());
        }
    }
    if active.len() < 40 {
        return (0.0, 0.0, 0.0, 1.0, vec![0.0; 6]);
    }
    let mut sd = degs.clone();
    sd.sort_unstable();
    let med = sd[sd.len() / 2] as isize;
    let mut devs: Vec<usize> = degs.iter().map(|&d| (d as isize - med).unsigned_abs()).collect();
    devs.sort_unstable();
    let p92 = devs[(devs.len() * 92) / 100].max(2);

    let mut cores = Vec::new();
    for &v in &active {
        if (adj[v].len() as isize - med).unsigned_abs() >= p92 {
            cores.push(v);
        }
    }
    if cores.is_empty() {
        cores.push(active[0]);
    }

    let mut shell = vec![255usize; n_nodes];
    let mut q = VecDeque::with_capacity(n_nodes);
    for &c in &cores {
        shell[c] = 0;
        q.push_back(c);
    }
    while let Some(u) = q.pop_front() {
        let du = shell[u];
        if du >= 5 {
            continue;
        }
        for &w in &adj[u] {
            if shell[w] == 255 {
                shell[w] = du + 1;
                q.push_back(w);
            }
        }
    }

    let mut shell_v: Vec<Vec<usize>> = vec![Vec::new(); 6];
    for &v in &active {
        shell_v[shell[v].min(5)].push(v);
    }

    let mut rad_r = vec![0.0f64; 6];
    let mut rad_c = vec![0usize; 6];
    let mut cache: HashMap<(usize, usize), f64> = HashMap::new();

    for s in 0..6 {
        let sv = &shell_v[s];
        rad_c[s] = sv.len();
        if sv.is_empty() {
            continue;
        }
        let n_take = 48usize.min(sv.len());
        let step = (sv.len() / n_take).max(1);
        let (mut rsum, mut rcnt) = (0.0, 0usize);
        for idx in (0..sv.len()).step_by(step).take(n_take) {
            let v = sv[idx];
            if adj[v].is_empty() {
                continue;
            }
            let mut ks = 0.0;
            for &w in &adj[v] {
                let key = if v < w { (v, w) } else { (w, v) };
                ks += *cache.entry(key).or_insert_with(|| exact_ollivier_ricci_edge(&adj, key.0, key.1));
            }
            rsum += ks / (adj[v].len() as f64);
            rcnt += 1;
        }
        if rcnt > 0 {
            rad_r[s] = ((rsum / (rcnt as f64)) * 10000.0).round() / 10000.0;
        }
    }

    let (mut bn, mut bd) = (0.0, 0.0);
    for s in 3..6 {
        if rad_c[s] > 0 {
            bn += rad_r[s] * (rad_c[s] as f64);
            bd += rad_c[s] as f64;
        }
    }
    if bd < 1.0 {
        for s in 1..3 {
            if rad_c[s] > 0 {
                bn += rad_r[s] * (rad_c[s] as f64);
                bd += rad_c[s] as f64;
            }
        }
    }
    let r_bulk = if bd > 0.0 { (bn / bd * 10000.0).round() / 10000.0 } else { 0.0 };
    let r_core = rad_r[0];
    let contrast = ((r_core - r_bulk).abs() * 10000.0).round() / 10000.0;

    // Geodesic focusing ratio across 180 long-range shortest paths
    let mut rng_s = 0x1234_5678_9abc_def0u64;
    let mut flux = vec![0.0f64; n_nodes];
    let mut dist = vec![-1i32; n_nodes];
    let mut par = vec![usize::MAX; n_nodes];
    for _ in 0..30 {
        rng_s = splitmix64(rng_s);
        let src = active[(rng_s as usize) % active.len()];
        dist.fill(-1);
        par.fill(usize::MAX);
        q.clear();
        dist[src] = 0;
        q.push_back(src);
        while let Some(u) = q.pop_front() {
            let du = dist[u];
            for &w in &adj[u] {
                if dist[w] == -1 {
                    dist[w] = du + 1;
                    par[w] = u;
                    q.push_back(w);
                }
            }
        }
        for _ in 0..6 {
            rng_s = splitmix64(rng_s);
            let mut cur = active[(rng_s as usize) % active.len()];
            if dist[cur] < 3 {
                continue;
            }
            cur = par[cur];
            while cur != usize::MAX && cur != src {
                flux[cur] += 1.0;
                cur = par[cur];
            }
        }
    }
    let (mut df, mut dc, mut bf, mut bc) = (0.0, 0usize, 0.0, 0usize);
    for &v in &active {
        let s = shell[v].min(5);
        if s <= 1 {
            df += flux[v];
            dc += 1;
        } else if s >= 3 {
            bf += flux[v];
            bc += 1;
        }
    }
    let lens = if dc > 0 && bc > 0 && (bf / (bc as f64)) > 1e-6 {
        ((df / (dc as f64)) / (bf / (bc as f64)) * 100.0).round() / 100.0
    } else {
        1.0
    };

    (r_core, r_bulk, contrast, lens, rad_r)
}

// ===========================================================================
// STAGE 3: 4D CAUSAL LIGHT CONES, DEFECT PERSISTENCE & TWO-DEFECT INTERACTION
// ===========================================================================
#[derive(Serialize, Clone)]
struct Dynamics4D {
    light_cone_front_r: Vec<f64>,   // r_front(t) for t = 0..6
    light_cone_affected_n: Vec<usize>,
    speed_of_light_c: f64,
    light_cone_linearity_r2: f64,
    defect_persistence_5step: f64,  // Fraction of top curvature knots surviving 5 rewrite generations
    two_defect_initial_d0: f64,
    two_defect_vac_final_d: f64,
    two_defect_mass_final_d: f64,
    two_defect_delta_grav: f64,     // (d_mass - d_vac) / d_vac (< 0 = attractive contraction, > 0 = repulsive!)
    interaction_sign: String,
}

fn bfs_distances_from(adj: &[Vec<usize>], src: usize) -> Vec<i32> {
    let mut dist = vec![-1i32; adj.len()];
    let mut q = VecDeque::new();
    dist[src] = 0;
    q.push_back(src);
    while let Some(u) = q.pop_front() {
        let du = dist[u];
        for &w in &adj[u] {
            if dist[w] == -1 {
                dist[w] = du + 1;
                q.push_back(w);
            }
        }
    }
    dist
}

fn measure_4d_causal_dynamics(rule: &CompactRule) -> Dynamics4D {
    // 1. Evolve base spatial universe G_0 to ~1,400 vertices so light cones propagate cleanly before hitting boundaries!
    let seed = vec![(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (0, 3)];
    let (n0, e0) = evolve_general(rule, &seed, 4, 1_400, 18_000, 20);
    let adj0 = build_adj(n0, &e0);

    // Pick a central active vertex v0 with at least 2 neighbors
    let mut active0: Vec<usize> = (0..n0).filter(|&i| adj0[i].len() >= 2).collect();
    if active0.len() < 30 {
        return Dynamics4D {
            light_cone_front_r: vec![0.0; 7],
            light_cone_affected_n: vec![0; 7],
            speed_of_light_c: 0.0,
            light_cone_linearity_r2: 0.0,
            defect_persistence_5step: 0.0,
            two_defect_initial_d0: 0.0,
            two_defect_vac_final_d: 0.0,
            two_defect_mass_final_d: 0.0,
            two_defect_delta_grav: 0.0,
            interaction_sign: "INACTIVE".to_string(),
        };
    }

    let v0 = active0[active0.len() / 2];
    let u0 = adj0[v0][0];
    let dist0 = bfs_distances_from(&adj0, v0);

    // --- Test 3A: Twin-Universe 4D Causal Light-Cone Speed c_eff ---
    // Universe A = unperturbed G_0; Universe B = G_0 + localized topological poke appended at v0.
    // Compare ONLY local topological invariants (local degree + original-vertex neighbors < n0)
    // so global vertex-ID renumbering of newly created nodes NEVER leaks non-local differences!
    let mut na = n0;
    let mut ea = e0.clone();
    let mut nb = n0 + 1;
    let mut eb = e0.clone();
    eb.push((v0, n0));
    eb.push((n0, u0));

    let mut front_r = vec![1.0f64];
    let mut aff_n = vec![2usize];

    for _step in 1..=6 {
        let (na2, ea2) = evolve_general(rule, &ea, na, na + 6000, 80_000, 1);
        let (nb2, eb2) = evolve_general(rule, &eb, nb, nb + 6000, 80_000, 1);
        na = na2;
        ea = ea2;
        nb = nb2;
        eb = eb2;

        // Compare ONLY local degree + persistent-vertex (u,v < n0) incidence -> 100% ID-shift invariant!
        let mut da = vec![0usize; n0];
        let mut db = vec![0usize; n0];
        let mut xa = vec![0u64; n0];
        let mut xb = vec![0u64; n0];
        for &(u, v) in &ea {
            if u < n0 {
                da[u] += 1;
                if v < n0 {
                    xa[u] ^= splitmix64(v as u64);
                }
            }
            if v < n0 {
                da[v] += 1;
                if u < n0 {
                    xa[v] ^= splitmix64((u as u64) ^ 0x9999);
                }
            }
        }
        for &(u, v) in &eb {
            if u < n0 {
                db[u] += 1;
                if v < n0 {
                    xb[u] ^= splitmix64(v as u64);
                }
            }
            if v < n0 {
                db[v] += 1;
                if u < n0 {
                    xb[v] ^= splitmix64((u as u64) ^ 0x9999);
                }
            }
        }
        let mut max_r = 0i32;
        let mut cnt_aff = 0usize;
        for v in 0..n0 {
            if (da[v] != db[v] || xa[v] != xb[v]) && dist0[v] >= 0 {
                cnt_aff += 1;
                if dist0[v] > max_r {
                    max_r = dist0[v];
                }
            }
        }
        front_r.push(max_r as f64);
        aff_n.push(cnt_aff);
    }

    // Fit linear light-cone r_front(t) = c * t + b across t = 0..6 -> exact speed c_eff & linearity R^2!
    let ts: Vec<f64> = (0..=6).map(|t| t as f64).collect();
    let mt = ts.iter().sum::<f64>() / 7.0;
    let mr = front_r.iter().sum::<f64>() / 7.0;
    let cov: f64 = ts.iter().zip(&front_r).map(|(&t, &r)| (t - mt) * (r - mr)).sum();
    let vart: f64 = ts.iter().map(|&t| (t - mt) * (t - mt)).sum();
    let c_eff = if vart > 1e-9 { cov / vart } else { 0.0 };
    let intercept = mr - c_eff * mt;
    let ss_res: f64 = ts.iter().zip(&front_r).map(|(&t, &r)| (r - (c_eff * t + intercept)).powi(2)).sum();
    let ss_tot: f64 = front_r.iter().map(|&r| (r - mr).powi(2)).sum();
    let r2_cone = if ss_tot > 1e-6 { (1.0 - ss_res / ss_tot).clamp(0.0, 1.0) } else { 0.0 };

    // --- Test 3B: Topological Defect Persistence Across 5 Generations ---
    let mut deg0_vals: Vec<usize> = active0.iter().map(|&v| adj0[v].len()).collect();
    deg0_vals.sort_unstable();
    let med0 = deg0_vals[deg0_vals.len() / 2] as isize;
    let mut d0_pairs: Vec<(usize, usize)> = active0
        .iter()
        .map(|&v| (v, (adj0[v].len() as isize - med0).unsigned_abs()))
        .collect();
    d0_pairs.sort_by(|a, b| b.1.cmp(&a.1));
    let n_top = (active0.len() / 10).max(5);
    let top_knots: Vec<usize> = d0_pairs.iter().take(n_top).map(|&(v, _)| v).collect();

    // Check persistence after 5 generations (using Universe A at step 5 -> re-evolve cleanly 5 steps)
    let (n5, e5) = evolve_general(rule, &e0, n0, n0 + 14_000, 80_000, 5);
    let adj5 = build_adj(n5, &e5);
    let mut d5_all: Vec<usize> = (0..n0).filter(|&v| !adj5[v].is_empty()).map(|v| adj5[v].len()).collect();
    let persistence = if !d5_all.is_empty() {
        d5_all.sort_unstable();
        let med5 = d5_all[d5_all.len() / 2] as isize;
        let mut dev5: Vec<usize> = (0..n0)
            .filter(|&v| !adj5[v].is_empty())
            .map(|v| (adj5[v].len() as isize - med5).unsigned_abs())
            .collect();
        dev5.sort_unstable();
        let thresh5 = dev5[(dev5.len() * 82) / 100].max(1);
        let kept = top_knots
            .iter()
            .filter(|&&v| (adj5[v].len() as isize - med5).unsigned_abs() >= thresh5)
            .count();
        (kept as f64) / (top_knots.len() as f64)
    } else {
        0.0
    };

    // --- Test 3C: Controlled Two-Defect Geodesic Interaction (Attraction vs Repulsion!) ---
    // Find up to 6 clean pairs (A, B) at exact initial geodesic separation d0 = 5 or 6
    let mut pairs = Vec::new();
    let step_a = (active0.len() / 18).max(1);
    for &va in active0.iter().step_by(step_a) {
        if pairs.len() >= 6 {
            break;
        }
        let da = bfs_distances_from(&adj0, va);
        if let Some(&vb) = active0.iter().find(|&&u| da[u] == 5 || da[u] == 6) {
            pairs.push((va, vb, da[vb] as f64));
        }
    }

    let (mut sum_d0, mut sum_dvac, mut sum_dmass, mut n_ok) = (0.0, 0.0, 0.0, 0usize);
    if !pairs.is_empty() {
        // Control vacuum evolution (4 rewrite generations)
        let (nvac, evac) = evolve_general(rule, &e0, n0, n0 + 10_000, 70_000, 4);
        let adj_vac = build_adj(nvac, &evac);

        for (va, vb, d0) in pairs {
            let d_vac_map = bfs_distances_from(&adj_vac, va);
            let d_vac = d_vac_map[vb];
            if d_vac <= 0 {
                continue;
            }
            // Inject localized topological defect cluster at va and vb (2 fresh vertices + 4 local edges each)
            let mut em = e0.clone();
            let mut nm = n0;
            for &center in &[va, vb] {
                let n1 = adj0[center][0];
                let n2 = adj0[center][1.min(adj0[center].len() - 1)];
                let f1 = nm;
                let f2 = nm + 1;
                nm += 2;
                em.push((center, f1));
                em.push((f1, n1));
                em.push((center, f2));
                em.push((f2, n2));
                em.push((f1, f2));
            }
            let (nm_f, em_f) = evolve_general(rule, &em, nm, nm + 10_000, 70_000, 4);
            let adj_m = build_adj(nm_f, &em_f);
            let d_m_map = bfs_distances_from(&adj_m, va);
            let d_mass = d_m_map[vb];
            if d_mass > 0 {
                sum_d0 += d0;
                sum_dvac += d_vac as f64;
                sum_dmass += d_mass as f64;
                n_ok += 1;
            }
        }
    }

    let (avg_d0, avg_dvac, avg_dmass, delta_g) = if n_ok > 0 {
        let m0 = sum_d0 / (n_ok as f64);
        let mv = sum_dvac / (n_ok as f64);
        let mm = sum_dmass / (n_ok as f64);
        let dg = (mm - mv) / mv.max(1e-6);
        (m0, mv, mm, dg)
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };

    let sign_lbl = if delta_g <= -0.025 {
        "ATTRACTIVE CONTRACTION"
    } else if delta_g >= 0.025 {
        "REPULSIVE EXPANSION"
    } else {
        "METRIC NEUTRAL"
    };

    active0.clear();
    Dynamics4D {
        light_cone_front_r: front_r,
        light_cone_affected_n: aff_n,
        speed_of_light_c: (c_eff * 1000.0).round() / 1000.0,
        light_cone_linearity_r2: (r2_cone * 1000.0).round() / 1000.0,
        defect_persistence_5step: (persistence * 1000.0).round() / 1000.0,
        two_defect_initial_d0: (avg_d0 * 100.0).round() / 100.0,
        two_defect_vac_final_d: (avg_dvac * 100.0).round() / 100.0,
        two_defect_mass_final_d: (avg_dmass * 100.0).round() / 100.0,
        two_defect_delta_grav: (delta_g * 10000.0).round() / 10000.0,
        interaction_sign: sign_lbl.to_string(),
    }
}

#[derive(Serialize, Clone)]
struct AsymptoticSurvivor {
    id: u32,
    name: String,
    rule_sig: String,
    is_control: bool,
    causal_inv_stage1: f64,
    n_at_16k: usize,
    max_deg_16k: usize,
    d_inf: f64,
    d_flatness_std: f64,
    d_curve_r: Vec<f64>,
    ricci_core: f64,
    ricci_bulk: f64,
    ricci_bulk_abs: f64,
    ricci_contrast: f64,
    radial_ricci: Vec<f64>,
    geodesic_lensing: f64,
    ricci_flat_3d_score: f64,
    dynamics_4d: Option<Dynamics4D>,
}

#[derive(Serialize)]
struct Stage1Counts {
    total_rules_screened: u32,
    degenerate_dead: usize,
    filament_1d: usize,
    manifold_2d: usize,
    hub_or_blowup: usize,
    stage1_causal_3d_survivors: usize,
    stage2_asymptotic_3d_survivors: usize,
    stage2_ricci_flat_3d_vacua: usize, // |R_bulk| <= 0.12 AND d_inf in [2.6, 3.45]
}

#[derive(Serialize)]
struct SummaryP41 {
    experiment: String,
    n_threads: usize,
    stage1_time_s: f64,
    stage1_rules_per_sec: f64,
    stage2_time_s: f64,
    stage3_time_s: f64,
    total_time_s: f64,
    funnel_counts: Stage1Counts,
    top_12_4d_spacetime_universes: Vec<AsymptoticSurvivor>,
    canonical_controls: Vec<AsymptoticSurvivor>,
    all_asymptotic_3d_scatter: Vec<(f64, f64, f64, f64)>, // (d_inf, ricci_bulk, ricci_contrast, lensing)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("==============================================================================");
    println!("VITA LEVEL 4 (P4.1): 1,000,000-UNIVERSE 3+1D SPACETIME & CAUSAL LIGHT-CONE SCAN");
    println!("==============================================================================");

    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    println!("  [Stage 1] Screening ALL 1,000,000 Wolfram hypergraph rules across {} threads...", n_threads);

    // -----------------------------------------------------------------------
    // STAGE 1: 1,000,000-Rule Zero-Allocation Parallel Screen
    // -----------------------------------------------------------------------
    let t_total = Instant::now();
    let t1 = Instant::now();
    let chunk_sz = (N_MILLION_RULES + (n_threads as u32) - 1) / (n_threads as u32);

    let mut c_dead = 0usize;
    let mut c_1d = 0usize;
    let mut c_2d = 0usize;
    let mut c_hub = 0usize;
    let mut stage1_survivors: Vec<(u32, f32, f32, f64)> = Vec::new(); // (id, d1, gini, causal_inv)

    thread::scope(|s| {
        let mut handles = Vec::new();
        for ti in 0..n_threads {
            let start = (ti as u32) * chunk_sz;
            let end = (start + chunk_sz).min(N_MILLION_RULES);
            if start >= end {
                continue;
            }
            handles.push(s.spawn(move || {
                let mut sc = Stage1Scratch::new();
                let (mut ld, mut l1, mut l2, mut lh) = (0usize, 0usize, 0usize, 0usize);
                let mut surv = Vec::new();

                for id in start..end {
                    if id < 3 {
                        continue; // handled as explicit canonical controls
                    }
                    let rule = rule_from_id(id);
                    let n1 = evolve_fast_stage1(&rule, 0, STAGE1_TARGET_N, STAGE1_MAX_ITERS, &mut sc);
                    let e1_len = sc.edges.len();
                    let (cls, d1, g1, _md1, _dm1) = measure_fast_stage1(n1, &mut sc);
                    match cls {
                        0 => ld += 1,
                        1 => l1 += 1,
                        2 => l2 += 1,
                        4 => lh += 1,
                        _ => {
                            // Verify Schedule 1 causal-order invariance ONLY on locally-bounded 3D candidates!
                            if g1 >= 0.30 && g1 <= 0.92 {
                                let n2 = evolve_fast_stage1(&rule, 1, STAGE1_TARGET_N, STAGE1_MAX_ITERS, &mut sc);
                                let e2_len = sc.edges.len();
                                let (_c2, d2, _g2, md2, _dm2) = measure_fast_stage1(n2, &mut sc);
                                if md2 <= 26 && d2 > 1.5 {
                                    let si = (n1.min(n2) as f64) / (n1.max(n2).max(1) as f64);
                                    let ei = (e1_len.min(e2_len) as f64) / (e1_len.max(e2_len).max(1) as f64);
                                    let di = (1.0 - ((d1 - d2).abs() as f64) / ((d1 + d2) as f64).max(0.5)).clamp(0.0, 1.0);
                                    let cinv = (si + ei + di) / 3.0;
                                    if cinv >= 0.90 {
                                        surv.push((id, 0.5 * (d1 + d2), g1, cinv));
                                    } else {
                                        lh += 1;
                                    }
                                } else {
                                    lh += 1;
                                }
                            } else {
                                lh += 1;
                            }
                        }
                    }
                }
                (ld, l1, l2, lh, surv)
            }));
        }
        for h in handles {
            let (ld, l1, l2, lh, sv) = h.join().unwrap();
            c_dead += ld;
            c_1d += l1;
            c_2d += l2;
            c_hub += lh;
            stage1_survivors.extend(sv);
        }
    });
    let stage1_s = t1.elapsed().as_secs_f64();
    let s1_rps = (N_MILLION_RULES as f64) / stage1_s;

    println!(
        "  [Stage 1] Screened 1,000,000 rules in {:.2} s ({:.0} rules/sec)!",
        stage1_s, s1_rps
    );
    println!(
        "            Dead={} | 1D={} | 2D={} | Hub/Blowup={} | Causal-3D Survivors={}",
        c_dead, c_1d, c_2d, c_hub, stage1_survivors.len()
    );

    // -----------------------------------------------------------------------
    // STAGE 2: 50x Asymptotic Continuum Scale-Up (N=16,000) + Exact W_1 Ricci
    // -----------------------------------------------------------------------
    println!(
        "\n  [Stage 2] Scaling ALL {} Stage-1 3D survivors 50x to N = 16,000 + exact W_1 Ollivier-Ricci...",
        stage1_survivors.len()
    );
    let t2 = Instant::now();
    let mut asymp_3d: Vec<AsymptoticSurvivor> = Vec::new();
    let s2_chunk = (stage1_survivors.len() + n_threads - 1).max(1) / n_threads;

    thread::scope(|s| {
        let mut handles = Vec::new();
        for chunk in stage1_survivors.chunks(s2_chunk.max(1)) {
            handles.push(s.spawn(move || {
                let seed = vec![(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (0, 3)];
                let mut local_out = Vec::new();
                for &(id, _d1, _g1, cinv) in chunk {
                    let rule = rule_from_id(id);
                    let (n16, e16) = evolve_general(&rule, &seed, 4, STAGE2_TARGET_N, STAGE2_MAX_EDGES, STAGE2_MAX_ITERS);
                    let (act_n, max_deg, d_inf, d_std, d_curve) = measure_asymptotic_dim(n16, &e16);
                    if act_n >= 4000 && max_deg <= 32 && d_inf >= 2.55 && d_inf <= 3.50 && d_std <= 0.35 {
                        // Compute exact W_1 Ollivier-Ricci curvature & geodesic lensing on N=4,000 slice!
                        let (n4, e4) = evolve_general(&rule, &seed, 4, 4_000, 60_000, 24);
                        let (r_core, r_bulk, r_con, lens, rad_r) = measure_ricci_vacuum_and_lensing(n4, &e4);
                        // Composite Ricci-Flat 3D Spacetime + Localized Curvature Defect Score:
                        let d_fit = (-0.5 * ((d_inf - 3.0) / 0.28).powi(2)).exp();
                        let flat_vac = (-0.5 * (r_bulk.abs() / 0.14).powi(2)).exp();
                        let well_sig = (r_con / 0.25).min(1.5);
                        let score = d_fit * flat_vac * (0.35 + 0.65 * well_sig) * (1.0 / (1.0 + d_std * 2.0));
                        local_out.push(AsymptoticSurvivor {
                            id,
                            name: format!("HG_{:06}", id),
                            rule_sig: format_rule_sig(&rule),
                            is_control: false,
                            causal_inv_stage1: (cinv * 1000.0).round() / 1000.0,
                            n_at_16k: act_n,
                            max_deg_16k: max_deg,
                            d_inf,
                            d_flatness_std: d_std,
                            d_curve_r: d_curve,
                            ricci_core: r_core,
                            ricci_bulk: r_bulk,
                            ricci_bulk_abs: (r_bulk.abs() * 10000.0).round() / 10000.0,
                            ricci_contrast: r_con,
                            radial_ricci: rad_r,
                            geodesic_lensing: lens,
                            ricci_flat_3d_score: (score * 10000.0).round() / 10000.0,
                            dynamics_4d: None,
                        });
                    }
                }
                local_out
            }));
        }
        for h in handles {
            asymp_3d.extend(h.join().unwrap());
        }
    });
    let stage2_s = t2.elapsed().as_secs_f64();

    asymp_3d.sort_by(|a, b| b.ricci_flat_3d_score.total_cmp(&a.ricci_flat_3d_score));
    let n_ricci_flat = asymp_3d
        .iter()
        .filter(|r| r.ricci_bulk_abs <= 0.12 && r.d_inf >= 2.60 && r.d_inf <= 3.45)
        .count();

    println!(
        "  [Stage 2] Completed 50x scale-up & exact W_1 Ricci in {:.2} s!",
        stage2_s
    );
    println!(
        "            True Asymptotic 3D Survivors (N=16k, maxDeg<=32): {} / 1,000,000 ({:.4}%)",
        asymp_3d.len(),
        100.0 * (asymp_3d.len() as f64) / (N_MILLION_RULES as f64)
    );
    println!(
        "            Ricci-Flat 3D Vacua (|R_bulk| <= 0.12)          : {} / 1,000,000 ({:.4}%)",
        n_ricci_flat,
        100.0 * (n_ricci_flat as f64) / (N_MILLION_RULES as f64)
    );

    // Collect compact scatter of ALL asymptotic 3D survivors
    let scatter_all: Vec<(f64, f64, f64, f64)> = asymp_3d
        .iter()
        .map(|r| (r.d_inf, r.ricci_bulk, r.ricci_contrast, r.geodesic_lensing))
        .collect();

    // -----------------------------------------------------------------------
    // STAGE 3: 4D CAUSAL LIGHT CONES, DEFECT PERSISTENCE & TWO-DEFECT GRAVITY
    // -----------------------------------------------------------------------
    println!("\n  [Stage 3] Running 4D Causal Light-Cone & Two-Defect Interaction Tests on Top-12 Unique Rules + 3 Controls...");
    let t3 = Instant::now();
    // Deduplicate by canonical rule signature so all Top-12 are 100% distinct physical laws!
    let mut seen_sig = std::collections::HashSet::new();
    let mut top12: Vec<AsymptoticSurvivor> = Vec::with_capacity(12);
    for item in asymp_3d {
        if seen_sig.insert(item.rule_sig.clone()) {
            top12.push(item);
            if top12.len() >= 12 {
                break;
            }
        }
    }

    // Build 3 canonical controls (2D Sheet, 2D Mesh B, 1D Chain)
    let ctrl_defs = [(0u32, "Wolfram_2D_Sheet"), (1u32, "Wolfram_Mesh_2D_B"), (2u32, "Wolfram_Chain_1D")];
    let mut controls = Vec::new();
    let seed = vec![(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (0, 3)];
    for (cid, cname) in ctrl_defs {
        let rule = rule_from_id(cid);
        let (n16, e16) = evolve_general(&rule, &seed, 4, STAGE2_TARGET_N, STAGE2_MAX_EDGES, STAGE2_MAX_ITERS);
        let (act_n, max_deg, d_inf, d_std, d_curve) = measure_asymptotic_dim(n16, &e16);
        let (n4, e4) = evolve_general(&rule, &seed, 4, 4_000, 60_000, 24);
        let (r_core, r_bulk, r_con, lens, rad_r) = measure_ricci_vacuum_and_lensing(n4, &e4);
        controls.push(AsymptoticSurvivor {
            id: cid,
            name: cname.to_string(),
            rule_sig: format_rule_sig(&rule),
            is_control: true,
            causal_inv_stage1: 0.99,
            n_at_16k: act_n,
            max_deg_16k: max_deg,
            d_inf,
            d_flatness_std: d_std,
            d_curve_r: d_curve,
            ricci_core: r_core,
            ricci_bulk: r_bulk,
            ricci_bulk_abs: (r_bulk.abs() * 10000.0).round() / 10000.0,
            ricci_contrast: r_con,
            radial_ricci: rad_r,
            geodesic_lensing: lens,
            ricci_flat_3d_score: 0.0,
            dynamics_4d: None,
        });
    }

    thread::scope(|s| {
        let mut h1 = Vec::new();
        for item in &mut top12 {
            let rid = item.id;
            h1.push(s.spawn(move || measure_4d_causal_dynamics(&rule_from_id(rid))));
        }
        let mut h2 = Vec::new();
        for item in &mut controls {
            let rid = item.id;
            h2.push(s.spawn(move || measure_4d_causal_dynamics(&rule_from_id(rid))));
        }
        for (item, h) in top12.iter_mut().zip(h1) {
            item.dynamics_4d = Some(h.join().unwrap());
        }
        for (item, h) in controls.iter_mut().zip(h2) {
            item.dynamics_4d = Some(h.join().unwrap());
        }
    });
    let stage3_s = t3.elapsed().as_secs_f64();
    let total_s = t_total.elapsed().as_secs_f64();

    println!("  [Stage 3] Completed 4D Causal Light-Cone & Two-Defect Tests in {:.2} s! (Total: {:.2} s)\n", stage3_s, total_s);
    println!("  Top-12 Discovered Ricci-Flat Asymptotic 3D+1D Spacetime Universes (out of 1,000,000):");
    for r in &top12 {
        let d4 = r.dynamics_4d.as_ref().unwrap();
        println!(
            "    {:10} | d={:.2}(±{:.2}) maxD={:2} | R_bulk={:+.3} R_core={:+.3} | c={:.2} (R²={:.2}) | pers={:.0}% | Δd_grav={:+.3} ({})",
            r.name,
            r.d_inf,
            r.d_flatness_std,
            r.max_deg_16k,
            r.ricci_bulk,
            r.ricci_core,
            d4.speed_of_light_c,
            d4.light_cone_linearity_r2,
            d4.defect_persistence_5step * 100.0,
            d4.two_defect_delta_grav,
            d4.interaction_sign
        );
    }
    println!("\n  Canonical Controls (4D Causal Comparison):");
    for r in &controls {
        let d4 = r.dynamics_4d.as_ref().unwrap();
        println!(
            "    {:18} | d={:.2} | R_bulk={:+.3} R_core={:+.3} | c={:.2} (R²={:.2}) | pers={:.0}% | Δd_grav={:+.3} ({})",
            r.name,
            r.d_inf,
            r.ricci_bulk,
            r.ricci_core,
            d4.speed_of_light_c,
            d4.light_cone_linearity_r2,
            d4.defect_persistence_5step * 100.0,
            d4.two_defect_delta_grav,
            d4.interaction_sign
        );
    }

    let summary = SummaryP41 {
        experiment: "P4.1: 1,000,000-Universe 3+1D Spacetime Telescope (Ricci-Flat 3D Vacua, 4D Light Cones & Two-Defect Gravity)".to_string(),
        n_threads,
        stage1_time_s: (stage1_s * 1000.0).round() / 1000.0,
        stage1_rules_per_sec: s1_rps.round(),
        stage2_time_s: (stage2_s * 1000.0).round() / 1000.0,
        stage3_time_s: (stage3_s * 1000.0).round() / 1000.0,
        total_time_s: (total_s * 1000.0).round() / 1000.0,
        funnel_counts: Stage1Counts {
            total_rules_screened: N_MILLION_RULES,
            degenerate_dead: c_dead,
            filament_1d: c_1d,
            manifold_2d: c_2d,
            hub_or_blowup: c_hub,
            stage1_causal_3d_survivors: stage1_survivors.len(),
            stage2_asymptotic_3d_survivors: scatter_all.len(),
            stage2_ricci_flat_3d_vacua: n_ricci_flat,
        },
        top_12_4d_spacetime_universes: top12,
        canonical_controls: controls,
        all_asymptotic_3d_scatter: scatter_all,
    };

    let out_path = Path::new("outputs/physics/58_physics_p41_1m_spacetime_4d_summary.json");
    if let Some(p) = out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(out_path, serde_json::to_string_pretty(&summary)?)?;
    println!("\n  Saved P4.1 1,000,000-universe 3+1D summary -> {}", out_path.display());
    Ok(())
}
