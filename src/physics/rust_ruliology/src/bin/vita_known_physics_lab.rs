use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::Path;
use std::thread;
use std::time::Instant;

#[derive(Clone, Debug)]
enum UniverseSpec {
    FlatCubic3D { side: usize },
    RandomER { n_nodes: usize, mean_deg: usize, seed: u64 },
    Rule2E { name: String, lhs_mode: u8, n_new: u8, rhs: Vec<(u8, u8)> },
    Rule3E { name: String, lhs_mode: u8, n_new: u8, rhs: Vec<(u8, u8)> },
}

impl UniverseSpec {
    fn name(&self) -> &str {
        match self {
            UniverseSpec::FlatCubic3D { .. } => "Flat_3D_Cubic_Z3",
            UniverseSpec::RandomER { .. } => "Random_ER_Null",
            UniverseSpec::Rule2E { name, .. } => name,
            UniverseSpec::Rule3E { name, .. } => name,
        }
    }
    fn is_dynamic(&self) -> bool {
        !matches!(self, UniverseSpec::FlatCubic3D { .. } | UniverseSpec::RandomER { .. })
    }
}

#[inline(always)]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn build_cubic_3d(side: usize) -> (usize, Vec<(usize, usize)>) {
    let n = side * side * side;
    let mut edges = Vec::with_capacity(n * 3);
    let idx = |x: usize, y: usize, z: usize| (z * side + y) * side + x;
    for z in 0..side {
        for y in 0..side {
            for x in 0..side {
                let u = idx(x, y, z);
                edges.push((u, idx((x + 1) % side, y, z)));
                edges.push((u, idx(x, (y + 1) % side, z)));
                edges.push((u, idx(x, y, (z + 1) % side)));
            }
        }
    }
    (n, edges)
}

fn build_random_er(n: usize, mean_deg: usize, seed: u64) -> (usize, Vec<(usize, usize)>) {
    let m_edges = (n * mean_deg) / 2;
    let mut edges = Vec::with_capacity(m_edges);
    let mut z = seed;
    for _ in 0..m_edges {
        z = splitmix64(z);
        let u = (z as usize) % n;
        z = splitmix64(z);
        let mut v = (z as usize) % n;
        if u == v {
            v = (v + 1) % n;
        }
        edges.push((u, v));
    }
    (n, edges)
}

fn initial_seed(spec: &UniverseSpec) -> (usize, Vec<(usize, usize)>) {
    match spec {
        UniverseSpec::FlatCubic3D { side } => build_cubic_3d(*side),
        UniverseSpec::RandomER { n_nodes, mean_deg, seed } => build_random_er(*n_nodes, *mean_deg, *seed),
        UniverseSpec::Rule2E { .. } => (4, vec![(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (0, 3)]),
        UniverseSpec::Rule3E { .. } => (
            6,
            vec![
                (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3),
                (0, 4), (1, 4), (2, 4), (3, 5), (2, 5), (1, 5),
            ],
        ),
    }
}

fn evolve_spec(
    spec: &UniverseSpec,
    init_edges: &[(usize, usize)],
    init_next_v: usize,
    target_n: usize,
    max_edges: usize,
    max_iters: usize,
) -> (usize, Vec<(usize, usize)>) {
    match spec {
        UniverseSpec::FlatCubic3D { .. } | UniverseSpec::RandomER { .. } => (init_next_v, init_edges.to_vec()),
        UniverseSpec::Rule2E { lhs_mode, n_new, rhs, .. } => {
            let mut edges = init_edges.to_vec();
            let mut next_v = init_next_v;
            for _ in 0..max_iters {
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
                let mut matches = Vec::new();
                for e1 in 0..m {
                    if used[e1] {
                        continue;
                    }
                    let (a, b) = edges[e1];
                    let cand = if *lhs_mode == 0 { &out_e[a] } else { &out_e[b] };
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
                    if next_v + matches.len() * (*n_new as usize) >= target_n {
                        break;
                    }
                }
                if matches.is_empty() {
                    break;
                }
                let mut ne = Vec::with_capacity(edges.len() + matches.len() * rhs.len());
                for (ei, &e) in edges.iter().enumerate() {
                    if !used[ei] {
                        ne.push(e);
                    }
                }
                for (a, b, c) in matches {
                    let mut vm = [0usize; 6];
                    vm[0] = a;
                    vm[1] = b;
                    vm[2] = c;
                    for k in 0..(*n_new as usize) {
                        vm[3 + k] = next_v;
                        next_v += 1;
                    }
                    for &(ru, rv) in rhs {
                        ne.push((vm[ru as usize], vm[rv as usize]));
                    }
                }
                edges = ne;
            }
            (next_v, edges)
        }
        UniverseSpec::Rule3E { lhs_mode, n_new, rhs, .. } => {
            let mut edges = init_edges.to_vec();
            let mut next_v = init_next_v;
            for _ in 0..max_iters {
                let m = edges.len();
                if next_v >= target_n || m < 3 || m > max_edges {
                    break;
                }
                let mut head = vec![-1i32; next_v];
                let mut next_e = vec![-1i32; m];
                for ei in (0..m).rev() {
                    let u = edges[ei].0;
                    if u < next_v {
                        next_e[ei] = head[u];
                        head[u] = ei as i32;
                    }
                }
                let mut used = vec![false; m];
                let mut matches = Vec::new();
                for e1 in 0..m {
                    if used[e1] {
                        continue;
                    }
                    let (a, b) = edges[e1];
                    if a == b {
                        continue;
                    }
                    let mut found: Option<(usize, usize, usize, usize)> = None;
                    match lhs_mode {
                        0 => {
                            let mut e2_opt: Option<(usize, usize)> = None;
                            let mut cur = head[a];
                            while cur >= 0 {
                                let ei = cur as usize;
                                cur = next_e[ei];
                                if ei == e1 || used[ei] {
                                    continue;
                                }
                                let w = edges[ei].1;
                                if w == a || w == b {
                                    continue;
                                }
                                if let Some((e2, c)) = e2_opt {
                                    if w != c {
                                        found = Some((e2, ei, c, w));
                                        break;
                                    }
                                } else {
                                    e2_opt = Some((ei, w));
                                }
                            }
                        }
                        1 => {
                            let mut cur2 = head[b];
                            'o1: while cur2 >= 0 {
                                let e2 = cur2 as usize;
                                cur2 = next_e[e2];
                                if e2 == e1 || used[e2] {
                                    continue;
                                }
                                let c = edges[e2].1;
                                if c == a || c == b {
                                    continue;
                                }
                                let mut cur3 = head[c];
                                while cur3 >= 0 {
                                    let e3 = cur3 as usize;
                                    cur3 = next_e[e3];
                                    if e3 == e1 || e3 == e2 || used[e3] {
                                        continue;
                                    }
                                    let d = edges[e3].1;
                                    if d != a && d != b && d != c {
                                        found = Some((e2, e3, c, d));
                                        break 'o1;
                                    }
                                }
                            }
                        }
                        _ => {
                            let mut cur2 = head[a];
                            'o2: while cur2 >= 0 {
                                let e2 = cur2 as usize;
                                cur2 = next_e[e2];
                                if e2 == e1 || used[e2] {
                                    continue;
                                }
                                let c = edges[e2].1;
                                if c == a || c == b {
                                    continue;
                                }
                                let mut cur3 = head[c];
                                while cur3 >= 0 {
                                    let e3 = cur3 as usize;
                                    cur3 = next_e[e3];
                                    if e3 == e1 || e3 == e2 || used[e3] {
                                        continue;
                                    }
                                    let d = edges[e3].1;
                                    if d != a && d != b && d != c {
                                        found = Some((e2, e3, c, d));
                                        break 'o2;
                                    }
                                }
                            }
                        }
                    }
                    if let Some((e2, e3, c, d)) = found {
                        used[e1] = true;
                        used[e2] = true;
                        used[e3] = true;
                        matches.push((a, b, c, d));
                        if next_v + matches.len() * (*n_new as usize) >= target_n {
                            break;
                        }
                    }
                }
                if matches.is_empty() {
                    break;
                }
                let mut ne = Vec::with_capacity(edges.len() + matches.len() * rhs.len());
                for (ei, &e) in edges.iter().enumerate() {
                    if !used[ei] {
                        ne.push(e);
                    }
                }
                for (a, b, c, d) in matches {
                    let mut vm = [0usize; 8];
                    vm[0] = a;
                    vm[1] = b;
                    vm[2] = c;
                    vm[3] = d;
                    for k in 0..(*n_new as usize) {
                        vm[4 + k] = next_v;
                        next_v += 1;
                    }
                    for &(ru, rv) in rhs {
                        ne.push((vm[ru as usize], vm[rv as usize]));
                    }
                }
                edges = ne;
            }
            (next_v, edges)
        }
    }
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

fn bfs_dist(adj: &[Vec<usize>], src: usize) -> Vec<i32> {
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

// ===========================================================================
// TEST 1: EXACT HEAT-KERNEL DIFFUSION & SPECTRAL DIMENSION d_s(tau)
// ===========================================================================
#[derive(Serialize)]
struct DiffusionReport {
    tau_grid: Vec<usize>,
    spectral_dim_curve: Vec<f64>,
    asymptotic_spectral_dim_ds: f64,
    walk_dimension_dw: f64, // <r^2(tau)> ~ tau^(2/dw); Einstein normal diffusion = 2.00
    hausdorff_dim_dh: f64,
}

fn run_test1_diffusion(adj: &[Vec<usize>]) -> DiffusionReport {
    let n = adj.len();
    let active: Vec<usize> = (0..n).filter(|&i| !adj[i].is_empty()).collect();
    let n_orig = 14usize.min(active.len());
    let stride = (active.len() / n_orig).max(1);
    let max_tau = 34usize;

    // Hausdorff dimension d_H on same graph
    let mut vol_s = vec![0.0f64; 9];
    let mut p_ret = vec![0.0f64; max_tau + 1];
    let mut msd = vec![0.0f64; max_tau + 1];

    let mut cur = vec![0.0f64; n];
    let mut nxt = vec![0.0f64; n];

    for oi in 0..n_orig {
        let src = active[(oi * stride) % active.len()];
        let dist = bfs_dist(adj, src);
        for &d in &dist {
            if d >= 0 && (d as usize) <= 8 {
                for r in (d as usize)..=8 {
                    vol_s[r] += 1.0;
                }
            }
        }
        cur.fill(0.0);
        cur[src] = 1.0;
        p_ret[0] += 1.0;
        for tau in 1..=max_tau {
            nxt.fill(0.0);
            for u in 0..n {
                let pu = cur[u];
                if pu > 1e-15 {
                    let du = adj[u].len() as f64;
                    nxt[u] += 0.5 * pu;
                    let share = 0.5 * pu / du;
                    for &w in &adj[u] {
                        nxt[w] += share;
                    }
                }
            }
            std::mem::swap(&mut cur, &mut nxt);
            p_ret[tau] += cur[src];
            let mut r2 = 0.0;
            for u in 0..n {
                if cur[u] > 1e-15 && dist[u] > 0 {
                    let df = dist[u] as f64;
                    r2 += cur[u] * df * df;
                }
            }
            msd[tau] += r2;
        }
    }

    for tau in 0..=max_tau {
        p_ret[tau] /= n_orig as f64;
        msd[tau] /= n_orig as f64;
    }

    let mut tau_grid = Vec::new();
    let mut ds_curve = Vec::new();
    for tau in 2..max_tau {
        if p_ret[tau] > 1e-12 && p_ret[tau + 1] > 1e-12 {
            let ds = -2.0 * (p_ret[tau + 1] / p_ret[tau]).ln() / (((tau + 1) as f64) / (tau as f64)).ln();
            tau_grid.push(tau);
            ds_curve.push((ds * 1000.0).round() / 1000.0);
        }
    }
    let mid_ds: Vec<f64> = tau_grid
        .iter()
        .zip(&ds_curve)
        .filter(|&(&t, _)| t >= 10 && t <= 24)
        .map(|(_, &d)| d)
        .collect();
    let ds_asymp = if !mid_ds.is_empty() {
        mid_ds.iter().sum::<f64>() / (mid_ds.len() as f64)
    } else {
        0.0
    };

    // Fit log(msd) vs log(tau) over tau = 4..18 -> slope = 2 / d_w
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut cnt = 0.0;
    for tau in 4..=18 {
        if msd[tau] > 1e-6 {
            let x = (tau as f64).ln();
            let y = msd[tau].ln();
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
            cnt += 1.0;
        }
    }
    let slope_msd = (cnt * sxy - sx * sy) / (cnt * sxx - sx * sx).max(1e-9);
    let dw = if slope_msd > 0.05 { 2.0 / slope_msd } else { 0.0 };

    // Hausdorff d_H
    let cap = (active.len() as f64) * 0.65;
    let mut dhs = Vec::new();
    for r in 1..8 {
        let vr = vol_s[r] / (n_orig as f64);
        let vn = vol_s[r + 1] / (n_orig as f64);
        if vr > 1.5 && vn > vr * 1.02 && vr < cap {
            dhs.push((vn / vr).ln() / (((r + 1) as f64) / (r as f64)).ln());
        }
    }
    let dh = if dhs.len() >= 3 {
        let m = dhs.len();
        (dhs[m - 1] + dhs[m - 2] + dhs[m - 3]) / 3.0
    } else if !dhs.is_empty() {
        dhs.iter().sum::<f64>() / (dhs.len() as f64)
    } else {
        0.0
    };

    DiffusionReport {
        tau_grid,
        spectral_dim_curve: ds_curve,
        asymptotic_spectral_dim_ds: (ds_asymp * 1000.0).round() / 1000.0,
        walk_dimension_dw: (dw * 1000.0).round() / 1000.0,
        hausdorff_dim_dh: (dh * 1000.0).round() / 1000.0,
    }
}

// ===========================================================================
// TEST 2: EXACT DISCRETE EINSTEIN CURVATURE-MASS COUPLING R(v) vs rho(v)
// ===========================================================================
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
    let (du, dv) = (adj[u].len(), adj[v].len());
    if du == 0 || dv == 0 || du > 48 || dv > 48 {
        return 0.0;
    }
    const SCALE: i64 = 1_000_000;
    let alpha = SCALE / 2;
    let mut su = Vec::with_capacity(du + 1);
    let sh_u = (SCALE - alpha) / (du as i64);
    su.push((u, alpha + (SCALE - alpha - sh_u * (du as i64))));
    for &w in &adj[u] {
        su.push((w, sh_u));
    }
    let mut sv = Vec::with_capacity(dv + 1);
    let sh_v = (SCALE - alpha) / (dv as i64);
    sv.push((v, alpha + (SCALE - alpha - sh_v * (dv as i64))));
    for &w in &adj[v] {
        sv.push((w, sh_v));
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
    let rsu: Vec<(usize, i64)> = su.into_iter().filter(|&(_, m)| m > 0).collect();
    let rsv: Vec<(usize, i64)> = sv.into_iter().filter(|&(_, m)| m > 0).collect();
    let tot: i64 = rsu.iter().map(|&(_, m)| m).sum();
    if tot == 0 {
        return 1.0;
    }
    let (ns, nt) = (rsu.len(), rsv.len());
    let (src, snk) = (0usize, ns + nt + 1);
    let nv = snk + 1;
    let mut g: Vec<Vec<FlowEdge>> = vec![Vec::new(); nv];
    let add_fe = |g: &mut Vec<Vec<FlowEdge>>, from: usize, to: usize, cap: i64, cost: i64| {
        let rf = g[to].len();
        let rt = g[from].len();
        g[from].push(FlowEdge { to, rev: rf, cap, cost });
        g[to].push(FlowEdge { to: from, rev: rt, cap: 0, cost: -cost });
    };
    for (i, &(_, mu)) in rsu.iter().enumerate() {
        add_fe(&mut g, src, 1 + i, mu, 0);
    }
    for (j, &(_, mv)) in rsv.iter().enumerate() {
        add_fe(&mut g, 1 + ns + j, snk, mv, 0);
    }
    for (i, &(xu, mu)) in rsu.iter().enumerate() {
        for (j, &(xv, mv)) in rsv.iter().enumerate() {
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
    while sent < tot {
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
        let mut push = tot - sent;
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

#[derive(Serialize)]
struct EinsteinCouplingReport {
    median_deg: usize,
    mean_ricci_all: f64,
    pearson_r_ricci_vs_mass: f64,
    einstein_coupling_kappa: f64, // R(v) ~ R0 - kappa * (deg(v) - med_deg)
    einstein_linear_r2: f64,
    degree_bins: Vec<usize>,
    ricci_by_degree: Vec<f64>,
}

fn run_test2_einstein_coupling(adj: &[Vec<usize>]) -> EinsteinCouplingReport {
    let active: Vec<usize> = (0..adj.len()).filter(|&i| !adj[i].is_empty()).collect();
    let mut degs: Vec<usize> = active.iter().map(|&v| adj[v].len()).collect();
    degs.sort_unstable();
    let med = degs[degs.len() / 2];

    let n_sample = 320usize.min(active.len());
    let stride = (active.len() / n_sample).max(1);
    let mut cache: HashMap<(usize, usize), f64> = HashMap::new();
    let mut xs = Vec::with_capacity(n_sample);
    let mut ys = Vec::with_capacity(n_sample);
    let mut by_deg: HashMap<usize, Vec<f64>> = HashMap::new();

    for idx in (0..active.len()).step_by(stride).take(n_sample) {
        let v = active[idx];
        let dv = adj[v].len();
        let mut ks = 0.0;
        for &w in &adj[v] {
            let key = if v < w { (v, w) } else { (w, v) };
            ks += *cache.entry(key).or_insert_with(|| exact_ollivier_ricci_edge(adj, key.0, key.1));
        }
        let rv = ks / (dv as f64);
        xs.push((dv as f64) - (med as f64));
        ys.push(rv);
        by_deg.entry(dv).or_default().push(rv);
    }

    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let cov: f64 = xs.iter().zip(&ys).map(|(&x, &y)| (x - mx) * (y - my)).sum();
    let vx: f64 = xs.iter().map(|&x| (x - mx).powi(2)).sum();
    let vy: f64 = ys.iter().map(|&y| (y - my).powi(2)).sum();

    let (pearson, kappa, r2) = if vx > 1e-9 && vy > 1e-9 {
        let r = cov / (vx * vy).sqrt();
        let slope = cov / vx;
        (r, -slope, r * r)
    } else {
        (0.0, 0.0, 0.0)
    };

    let mut d_bins: Vec<usize> = by_deg.keys().copied().collect();
    d_bins.sort_unstable();
    let r_by_d: Vec<f64> = d_bins
        .iter()
        .map(|d| {
            let v = &by_deg[d];
            ((v.iter().sum::<f64>() / (v.len() as f64)) * 10000.0).round() / 10000.0
        })
        .collect();

    EinsteinCouplingReport {
        median_deg: med,
        mean_ricci_all: (my * 10000.0).round() / 10000.0,
        pearson_r_ricci_vs_mass: (pearson * 1000.0).round() / 1000.0,
        einstein_coupling_kappa: (kappa * 10000.0).round() / 10000.0,
        einstein_linear_r2: (r2 * 1000.0).round() / 1000.0,
        degree_bins: d_bins,
        ricci_by_degree: r_by_d,
    }
}

// ===========================================================================
// TEST 3: FORCE DISTANCE-DECAY LAW Delta_d_grav(r_0) ACROSS r_0 = 2..8
// ===========================================================================
#[derive(Serialize)]
struct ForceLawReport {
    r0_values: Vec<usize>,
    delta_grav_by_r0: Vec<f64>,
    pair_counts_by_r0: Vec<usize>,
    near_field_mean: f64, // r0 = 2..3
    far_field_mean: f64,  // r0 = 6..8
    decays_with_distance: bool,
}

fn run_test3_force_distance_law(spec: &UniverseSpec) -> ForceLawReport {
    let r0_vals: Vec<usize> = (2..=8).collect();
    if !spec.is_dynamic() {
        return ForceLawReport {
            r0_values: r0_vals,
            delta_grav_by_r0: vec![0.0; 7],
            pair_counts_by_r0: vec![0; 7],
            near_field_mean: 0.0,
            far_field_mean: 0.0,
            decays_with_distance: false,
        };
    }

    let (sn, se) = initial_seed(spec);
    let (n0, e0) = evolve_spec(spec, &se, sn, 1_400, 18_000, 20);
    let adj0 = build_adj(n0, &e0);
    let active0: Vec<usize> = (0..n0).filter(|&i| adj0[i].len() >= 2).collect();
    let (nvac, evac) = evolve_spec(spec, &e0, n0, n0 + 8_000, 60_000, 4);
    let adj_vac = build_adj(nvac, &evac);

    let mut deltas = vec![0.0f64; r0_vals.len()];
    let mut counts = vec![0usize; r0_vals.len()];

    for (ri, &r0) in r0_vals.iter().enumerate() {
        let mut pairs = Vec::new();
        let step = (active0.len() / 24).max(1);
        for &va in active0.iter().step_by(step) {
            if pairs.len() >= 6 {
                break;
            }
            let da = bfs_dist(&adj0, va);
            if let Some(&vb) = active0.iter().find(|&&u| da[u] == (r0 as i32)) {
                pairs.push((va, vb));
            }
        }
        let (mut sv, mut sm, mut ok) = (0.0, 0.0, 0usize);
        for (va, vb) in pairs {
            let dv = bfs_dist(&adj_vac, va)[vb];
            if dv <= 0 {
                continue;
            }
            let mut em = e0.clone();
            let mut nm = n0;
            for &ctr in &[va, vb] {
                let x1 = adj0[ctr][0];
                let x2 = adj0[ctr][1.min(adj0[ctr].len() - 1)];
                let f1 = nm;
                let f2 = nm + 1;
                nm += 2;
                em.push((ctr, f1));
                em.push((f1, x1));
                em.push((ctr, f2));
                em.push((f2, x2));
                em.push((f1, f2));
            }
            let (nmf, emf) = evolve_spec(spec, &em, nm, nm + 8_000, 60_000, 4);
            let adj_m = build_adj(nmf, &emf);
            let dm = bfs_dist(&adj_m, va)[vb];
            if dm > 0 {
                sv += dv as f64;
                sm += dm as f64;
                ok += 1;
            }
        }
        counts[ri] = ok;
        if ok > 0 && sv > 0.0 {
            deltas[ri] = (((sm - sv) / sv) * 10000.0).round() / 10000.0;
        }
    }

    let near = 0.5 * (deltas[0] + deltas[1]);
    let far = (deltas[4] + deltas[5] + deltas[6]) / 3.0;
    let decays = near.abs() > far.abs() * 1.15;

    ForceLawReport {
        r0_values: r0_vals,
        delta_grav_by_r0: deltas,
        pair_counts_by_r0: counts,
        near_field_mean: (near * 10000.0).round() / 10000.0,
        far_field_mean: (far * 10000.0).round() / 10000.0,
        decays_with_distance: decays,
    }
}

// ===========================================================================
// TEST 4: SYMPLECTIC WAVE EQUATION & 3D INVERSE-SQUARE INTENSITY LAW I(r) ~ r^(-gamma)
// ===========================================================================
#[derive(Serialize)]
struct WaveLawReport {
    energy_drift_rel: f64,
    shell_radii: Vec<usize>,
    peak_intensity_by_r: Vec<f64>,
    intensity_decay_exponent_gamma: f64, // 3D inverse-square = 2.0, 2D = 1.0!
    power_law_r2: f64,
}

fn run_test4_wave_inverse_square(adj: &[Vec<usize>]) -> WaveLawReport {
    let n = adj.len();
    let active: Vec<usize> = (0..n).filter(|&i| !adj[i].is_empty()).collect();
    let n_orig = 6usize.min(active.len());
    let stride = (active.len() / n_orig).max(1);
    let cw2 = 0.20f64; // CFL-stable symplectic Verlet step
    let steps = 26usize;
    let max_r = 7usize;

    let mut avg_peak_i = vec![0.0f64; max_r];
    let mut max_e_drift = 0.0f64;

    let mut phi_prev = vec![0.0f64; n];
    let mut phi_cur = vec![0.0f64; n];
    let mut phi_nxt = vec![0.0f64; n];

    // Precompute 1/sqrt(deg) for exact symmetric normalized Laplacian L_sym = I - D^-1/2 A D^-1/2
    let inv_sd: Vec<f64> = adj
        .iter()
        .map(|nb| if nb.is_empty() { 0.0 } else { 1.0 / (nb.len() as f64).sqrt() })
        .collect();

    for oi in 0..n_orig {
        let src = active[(oi * stride) % active.len()];
        let dist = bfs_dist(adj, src);
        let mut shells: Vec<Vec<usize>> = vec![Vec::new(); max_r + 1];
        for (v, &d) in dist.iter().enumerate() {
            if d >= 1 && (d as usize) <= max_r {
                shells[d as usize].push(v);
            }
        }

        phi_prev.fill(0.0);
        phi_cur.fill(0.0);
        phi_cur[src] = 1.0;
        phi_prev[src] = 1.0;

        // Symplectic discrete wave energy H = 0.5*||phi_t - phi_{t-1}||^2 + 0.5*cw2*<phi_t, L_sym phi_{t-1}>
        let compute_energy = |a: &[f64], b: &[f64]| -> f64 {
            let mut kin = 0.0;
            let mut pot = 0.0;
            for u in 0..n {
                let d = a[u] - b[u];
                kin += d * d;
                if a[u].abs() > 1e-15 {
                    let mut lb = b[u];
                    let su = inv_sd[u];
                    for &w in &adj[u] {
                        lb -= su * inv_sd[w] * b[w];
                    }
                    pot += a[u] * lb;
                }
            }
            0.5 * kin + 0.5 * cw2 * pot
        };

        let e0 = compute_energy(&phi_cur, &phi_prev);
        let mut local_peak = vec![0.0f64; max_r];

        for _t in 0..steps {
            for u in 0..n {
                let pc = phi_cur[u];
                let mut lphi = pc;
                let su = inv_sd[u];
                for &w in &adj[u] {
                    lphi -= su * inv_sd[w] * phi_cur[w];
                }
                phi_nxt[u] = 2.0 * pc - phi_prev[u] - cw2 * lphi;
            }
            std::mem::swap(&mut phi_prev, &mut phi_cur);
            std::mem::swap(&mut phi_cur, &mut phi_nxt);

            for r in 1..=max_r {
                if !shells[r].is_empty() {
                    let mean_sq: f64 = shells[r].iter().map(|&v| phi_cur[v] * phi_cur[v]).sum::<f64>() / (shells[r].len() as f64);
                    if mean_sq > local_peak[r - 1] {
                        local_peak[r - 1] = mean_sq;
                    }
                }
            }
        }
        let ef = compute_energy(&phi_cur, &phi_prev);
        let drift = (ef - e0).abs() / e0.abs().max(1e-12);
        if drift > max_e_drift {
            max_e_drift = drift;
        }
        for r in 0..max_r {
            avg_peak_i[r] += local_peak[r] / (n_orig as f64);
        }
    }

    // Fit log(I_peak) vs log(r) for r = 2..6 -> slope = -gamma (3D inverse-square = 2.0, 2D = 1.0!)
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for r in 2..=6 {
        let val = avg_peak_i[r - 1];
        if val > 1e-14 {
            xs.push((r as f64).ln());
            ys.push(val.ln());
        }
    }
    let (gamma, r2) = if xs.len() >= 3 {
        let m = xs.len() as f64;
        let mx = xs.iter().sum::<f64>() / m;
        let my = ys.iter().sum::<f64>() / m;
        let cov: f64 = xs.iter().zip(&ys).map(|(&x, &y)| (x - mx) * (y - my)).sum();
        let vx: f64 = xs.iter().map(|&x| (x - mx).powi(2)).sum();
        let vy: f64 = ys.iter().map(|&y| (y - my).powi(2)).sum();
        let sl = cov / vx.max(1e-12);
        let corr = cov / (vx * vy).sqrt().max(1e-12);
        (-sl, corr * corr)
    } else {
        (0.0, 0.0)
    };

    WaveLawReport {
        energy_drift_rel: max_e_drift,
        shell_radii: (1..=max_r).collect(),
        peak_intensity_by_r: avg_peak_i,
        intensity_decay_exponent_gamma: (gamma * 1000.0).round() / 1000.0,
        power_law_r2: (r2 * 1000.0).round() / 1000.0,
    }
}

// ===========================================================================
// TEST 5: MASS-INDUCED SIGNAL TRAPPING / EVENT-HORIZON ANALOGUE
// ===========================================================================
#[derive(Serialize)]
struct HorizonReport {
    mass_levels: Vec<usize>,
    escape_prob_by_mass: Vec<f64>,   // Fraction of diffusing packet escaping past r >= 3 in 12 steps
    trapping_ratio_m18_vs_m0: f64,   // P_esc(M=18) / P_esc(M=0); < 0.5 = strong horizon-like trapping!
}

fn run_test5_horizon_trapping(base_n: usize, base_edges: &[(usize, usize)]) -> HorizonReport {
    let masses = vec![0usize, 2, 5, 10, 18];
    let adj_base = build_adj(base_n, base_edges);
    let active: Vec<usize> = (0..base_n).filter(|&i| adj_base[i].len() >= 3).collect();
    let v0 = active[active.len() / 2];

    let mut esc_probs = Vec::with_capacity(masses.len());

    for &m_add in &masses {
        let mut edges = base_edges.to_vec();
        let mut n = base_n;
        // Pack M topological mass vertices densely inside the 1-hop ball around v0
        let first_new = n;
        for k in 0..m_add {
            let fv = n;
            n += 1;
            edges.push((v0, fv));
            // Connect to a neighbor of v0 and internally to form a dense local curvature knot
            let nb = adj_base[v0][k % adj_base[v0].len()];
            edges.push((fv, nb));
            if k > 0 {
                edges.push((fv, first_new + (k - 1)));
            }
            if k > 1 {
                edges.push((fv, first_new + (k - 2)));
            }
        }
        let adj = build_adj(n, &edges);
        let dist = bfs_dist(&adj, v0);

        // Exact 12-step lazy random-walk escape probability past r >= 3
        let mut cur = vec![0.0f64; n];
        let mut nxt = vec![0.0f64; n];
        cur[v0] = 1.0;
        for _ in 0..12 {
            nxt.fill(0.0);
            for u in 0..n {
                let pu = cur[u];
                if pu > 1e-15 {
                    let du = adj[u].len() as f64;
                    nxt[u] += 0.5 * pu;
                    let sh = 0.5 * pu / du;
                    for &w in &adj[u] {
                        nxt[w] += sh;
                    }
                }
            }
            std::mem::swap(&mut cur, &mut nxt);
        }
        let p_esc: f64 = cur
            .iter()
            .enumerate()
            .filter(|&(u, _)| dist[u] >= 3)
            .map(|(_, &p)| p)
            .sum();
        esc_probs.push((p_esc * 10000.0).round() / 10000.0);
    }

    let ratio = if esc_probs[0] > 1e-6 {
        (esc_probs.last().unwrap() / esc_probs[0] * 1000.0).round() / 1000.0
    } else {
        1.0
    };

    HorizonReport {
        mass_levels: masses,
        escape_prob_by_mass: esc_probs,
        trapping_ratio_m18_vs_m0: ratio,
    }
}

#[derive(Serialize)]
struct UniversePhysicsReport {
    name: String,
    n_nodes_tested: usize,
    diffusion: DiffusionReport,
    einstein: EinsteinCouplingReport,
    force_law: ForceLawReport,
    wave_law: WaveLawReport,
    horizon: HorizonReport,
}

#[derive(Serialize)]
struct LabSummary {
    experiment: String,
    elapsed_s: f64,
    reports: Vec<UniversePhysicsReport>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("==============================================================================");
    println!("VITA LEVEL 4 (P4.1C): KNOWN-PHYSICS LABORATORY INSIDE 3+1D RULE UNIVERSES");
    println!("==============================================================================");

    let specs = vec![
        // P4.1B #1 Evolved 3-Edge Universe (out of 2.26 Trillion!)
        UniverseSpec::Rule3E {
            name: "Evo_#1 (2.26T)".to_string(),
            lhs_mode: 2,
            n_new: 4,
            rhs: vec![(0,6),(1,2),(1,4),(2,6),(3,6),(4,5),(4,7),(5,6),(6,7),(7,4)],
        },
        // P4.1B #2 Evolved 3-Edge Universe
        UniverseSpec::Rule3E {
            name: "Evo_#2 (2.26T)".to_string(),
            lhs_mode: 2,
            n_new: 4,
            rhs: vec![(0,1),(0,5),(1,2),(1,4),(2,6),(3,6),(4,5),(4,7),(6,7)],
        },
        // P4.1B #5 Evolved 3-Edge Universe (strong -13.4% attraction!)
        UniverseSpec::Rule3E {
            name: "Evo_#5 (2.26T)".to_string(),
            lhs_mode: 2,
            n_new: 4,
            rhs: vec![(0,1),(1,2),(1,4),(2,6),(3,5),(4,5),(4,7),(5,6),(7,6)],
        },
        // P4.1 #1 2-Edge Universe (out of 1,000,000: d=3.00, R_bulk=+0.003!)
        UniverseSpec::Rule2E {
            name: "HG_712519 (1M)".to_string(),
            lhs_mode: 0,
            n_new: 2,
            rhs: vec![(3,1),(4,2),(1,2),(2,4),(4,3),(0,4)],
        },
        // Exact Euclidean 3D Ground-Truth Control (20x20x20 = 8,000 vertices!)
        UniverseSpec::FlatCubic3D { side: 20 },
        // Random Erdos-Renyi Null Control (N=8,000, mean_deg=4 — exposes graph-theoretic tautologies!)
        UniverseSpec::RandomER { n_nodes: 8_000, mean_deg: 4, seed: 0x5649_5441_E401 },
        // Exact Emergent 2D Ground-Truth Control
        UniverseSpec::Rule2E {
            name: "Wolfram_2D_Sheet".to_string(),
            lhs_mode: 0,
            n_new: 1,
            rhs: vec![(0,2),(0,3),(1,3),(2,3)],
        },
    ];

    let t0 = Instant::now();
    let mut reports = Vec::with_capacity(specs.len());

    thread::scope(|s| {
        let mut hs = Vec::new();
        for sp in &specs {
            hs.push(s.spawn(move || {
                let (sn, se) = initial_seed(sp);
                let (n8, e8) = evolve_spec(sp, &se, sn, 8_000, 90_000, 26);
                let adj8 = build_adj(n8, &e8);

                let (n4, e4) = if sp.is_dynamic() {
                    evolve_spec(sp, &se, sn, 4_000, 50_000, 22)
                } else {
                    (n8, e8.clone())
                };
                let adj4 = build_adj(n4, &e4);

                let diff = run_test1_diffusion(&adj8);
                let einstein = run_test2_einstein_coupling(&adj4);
                let force_law = run_test3_force_distance_law(sp);
                let wave_law = run_test4_wave_inverse_square(&adj8);
                let horizon = run_test5_horizon_trapping(n4, &e4);

                UniversePhysicsReport {
                    name: sp.name().to_string(),
                    n_nodes_tested: n8,
                    diffusion: diff,
                    einstein,
                    force_law,
                    wave_law,
                    horizon,
                }
            }));
        }
        for h in hs {
            reports.push(h.join().unwrap());
        }
    });
    let dt_s = t0.elapsed().as_secs_f64();

    println!("  Completed ALL 5 Known-Physics Tests across {} universes in {:.2} s!\n", reports.len(), dt_s);
    for r in &reports {
        println!("  [{}]", r.name);
        println!(
            "    1. Diffusion/Spectral : d_H={:.2} | d_s={:.2} | d_w={:.2} (Einstein normal = 2.00)",
            r.diffusion.hausdorff_dim_dh, r.diffusion.asymptotic_spectral_dim_ds, r.diffusion.walk_dimension_dw
        );
        println!(
            "    2. Einstein R vs Mass : corr={:+.3} | kappa={:+.4} | R²={:.3} | mean_R={:+.4}",
            r.einstein.pearson_r_ricci_vs_mass,
            r.einstein.einstein_coupling_kappa,
            r.einstein.einstein_linear_r2,
            r.einstein.mean_ricci_all
        );
        println!(
            "    3. Force Distance Law : near(r=2..3)={:+.3} -> far(r=6..8)={:+.3} | decays={}",
            r.force_law.near_field_mean, r.force_law.far_field_mean, r.force_law.decays_with_distance
        );
        println!(
            "    4. Wave 1/r^gamma Law : gamma={:.2} (3D=2.0, 2D=1.0) | R²={:.3} | E_drift={:.2e}",
            r.wave_law.intensity_decay_exponent_gamma, r.wave_law.power_law_r2, r.wave_law.energy_drift_rel
        );
        println!(
            "    5. Horizon Trapping   : P_esc(M=0)={:.3} -> P_esc(M=18)={:.3} | ratio={:.2}x\n",
            r.horizon.escape_prob_by_mass[0],
            r.horizon.escape_prob_by_mass.last().unwrap(),
            r.horizon.trapping_ratio_m18_vs_m0
        );
    }

    let summary = LabSummary {
        experiment: "P4.1C: Known-Physics Laboratory Inside Discovered 3+1D Rule Universes".to_string(),
        elapsed_s: (dt_s * 100.0).round() / 100.0,
        reports,
    };

    let out_path = Path::new("outputs/physics/60_physics_p41c_known_physics_lab_summary.json");
    if let Some(p) = out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(out_path, serde_json::to_string_pretty(&summary)?)?;
    println!("  Saved P4.1C Known-Physics Lab summary -> {}", out_path.display());
    Ok(())
}
