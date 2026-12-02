use serde::Serialize;
use std::collections::VecDeque;
use std::fs;
use std::path::Path;
use std::thread;
use std::time::Instant;

const N_RULES: usize = 10_000;
const MAX_NODES: usize = 320;
const MAX_ITERS: usize = 14;

#[derive(Clone, Debug)]
struct HypergraphRule {
    id: usize,
    name: String,
    // LHS is always 2 connected directed edges:
    //   lhs_mode == 0: {(0, 1), (0, 2)} (star/fork)
    //   lhs_mode == 1: {(0, 1), (1, 2)} (chain)
    lhs_mode: u8,
    // RHS edges referencing bound vertices {0, 1, 2} and fresh vertices {3, 4, 5}
    rhs: Vec<(u8, u8)>,
    n_new: u8,
}

struct Rng64(u64);
impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

fn generate_10k_rules() -> Vec<HypergraphRule> {
    let mut rules = Vec::with_capacity(N_RULES);

    // Canonical Wolfram Physics Project benchmark rules (first 8)
    let canonical = vec![
        ("Wolfram_2D_Sheet", 0u8, vec![(0, 2), (0, 3), (1, 3), (2, 3)], 1u8),
        ("Wolfram_Mesh_2D_B", 0u8, vec![(0, 3), (1, 3), (2, 3), (1, 2), (3, 4), (2, 4)], 2u8),
        ("Wolfram_3D_Tetra", 0u8, vec![(0, 3), (1, 3), (2, 3), (0, 4), (1, 4), (2, 4), (3, 4)], 2u8),
        ("Wolfram_3D_Lattice", 1u8, vec![(0, 3), (1, 3), (2, 3), (0, 4), (2, 4), (3, 4)], 2u8),
        ("Wolfram_Ribbon", 1u8, vec![(0, 3), (3, 1), (1, 4), (4, 2), (3, 4)], 2u8),
        ("Wolfram_Tree_Exp", 0u8, vec![(0, 3), (3, 1), (0, 4), (4, 2)], 2u8),
        ("Wolfram_Dense_Blowup", 0u8, vec![(0, 3), (1, 3), (2, 3), (0, 4), (1, 4), (2, 4), (0, 5), (3, 5), (4, 5)], 3u8),
        ("Wolfram_Chain_1D", 1u8, vec![(0, 3), (3, 1), (1, 2)], 1u8),
    ];
    for (idx, (nm, lm, rhs, nn)) in canonical.into_iter().enumerate() {
        rules.push(HypergraphRule {
            id: idx,
            name: nm.to_string(),
            lhs_mode: lm,
            rhs,
            n_new: nn,
        });
    }

    // Systematic procedural 2-edge -> 3..8 edge Wolfram hypergraph rules (spanning 1D, 2D, 3D, high-D)
    let mut rng = Rng64::new(0x5649_5441_3332);
    while rules.len() < N_RULES {
        let id = rules.len();
        let lhs_mode = (rng.next_usize(2)) as u8;
        let n_new = (1 + rng.next_usize(3)) as u8; // 1, 2, or 3 fresh nodes
        let max_v = 3 + n_new;
        let n_rhs = 3 + rng.next_usize(6); // 3..8 output edges
        let mut rhs = Vec::with_capacity(n_rhs);
        // Guarantee connectivity to fresh vertices so non-trivial space can grow
        for nv in 0..n_new {
            let anchor = (rng.next_usize(3 + nv as usize)) as u8;
            let fresh = 3 + nv;
            if rng.next_usize(2) == 0 {
                rhs.push((anchor, fresh));
            } else {
                rhs.push((fresh, anchor));
            }
        }
        while rhs.len() < n_rhs {
            let u = (rng.next_usize(max_v as usize)) as u8;
            let mut v = (rng.next_usize(max_v as usize)) as u8;
            if u == v {
                v = (v + 1) % max_v;
            }
            if !rhs.contains(&(u, v)) {
                rhs.push((u, v));
            }
        }
        rules.push(HypergraphRule {
            id,
            name: format!("HG_{:05}", id),
            lhs_mode,
            rhs,
            n_new,
        });
    }
    rules
}

// Evolve hypergraph under Schedule 0 (FIFO canonical) or Schedule 1 (reversed/interleaved)
fn evolve_hypergraph(rule: &HypergraphRule, schedule: u8) -> (usize, Vec<(usize, usize)>) {
    let mut edges: Vec<(usize, usize)> = vec![(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (0, 3)];
    let mut next_v: usize = 4;

    for _iter in 0..MAX_ITERS {
        if next_v >= MAX_NODES || edges.len() > 2600 {
            break;
        }
        let m = edges.len();
        if m < 2 {
            break;
        }

        // Build adjacency list of edge indices per vertex
        let mut out_edges: Vec<Vec<usize>> = vec![Vec::new(); next_v];
        let mut in_edges: Vec<Vec<usize>> = vec![Vec::new(); next_v];
        for (ei, &(u, v)) in edges.iter().enumerate() {
            if u < next_v && v < next_v {
                out_edges[u].push(ei);
                in_edges[v].push(ei);
            }
        }

        let mut used = vec![false; m];
        let mut matches: Vec<(usize, usize, usize, usize, usize)> = Vec::new();

        // Traverse edge indices in distinct causal orders for Schedule 0 vs Schedule 1
        let order_iter: Vec<usize> = if schedule == 0 {
            (0..m).collect()
        } else {
            (0..m).rev().collect()
        };

        for e1 in order_iter {
            if used[e1] {
                continue;
            }
            let (a, b) = edges[e1];
            let cand_list = if rule.lhs_mode == 0 {
                &out_edges[a] // {(a, b), (a, c)}
            } else {
                &out_edges[b] // {(a, b), (b, c)}
            };

            let mut chosen: Option<(usize, usize)> = None;
            if schedule == 0 {
                for &e2 in cand_list {
                    if e2 != e1 && !used[e2] {
                        let c = edges[e2].1;
                        if c != a && c != b {
                            chosen = Some((e2, c));
                            break;
                        }
                    }
                }
            } else {
                for &e2 in cand_list.iter().rev() {
                    if e2 != e1 && !used[e2] {
                        let c = edges[e2].1;
                        if c != a && c != b {
                            chosen = Some((e2, c));
                            break;
                        }
                    }
                }
            }

            if let Some((e2, c)) = chosen {
                used[e1] = true;
                used[e2] = true;
                matches.push((e1, e2, a, b, c));
                if next_v + matches.len() * (rule.n_new as usize) >= MAX_NODES {
                    break;
                }
            }
        }

        if matches.is_empty() {
            break;
        }

        let mut new_edges = Vec::with_capacity(edges.len() + matches.len() * rule.rhs.len());
        for (ei, &e) in edges.iter().enumerate() {
            if !used[ei] {
                new_edges.push(e);
            }
        }
        for (_, _, a, b, c) in matches {
            let mut vmap = [0usize; 6];
            vmap[0] = a;
            vmap[1] = b;
            vmap[2] = c;
            for k in 0..(rule.n_new as usize) {
                vmap[3 + k] = next_v;
                next_v += 1;
            }
            for &(ru, rv) in &rule.rhs {
                new_edges.push((vmap[ru as usize], vmap[rv as usize]));
            }
        }
        edges = new_edges;
    }

    (next_v, edges)
}

fn gini(vals: &[f64]) -> f64 {
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let sum: f64 = s.iter().sum();
    if sum <= 1e-12 {
        return 0.0;
    }
    let mut num = 0.0;
    for (i, &v) in s.iter().enumerate() {
        num += (2.0 * ((i + 1) as f64) - (n as f64) - 1.0) * v;
    }
    (num / ((n as f64) * sum)).clamp(0.0, 1.0)
}

// Compute undirected adjacency, effective combinatorial Hausdorff dimension d_eff, defect Gini, mean_deg, max_deg, and BFS radius-reach
fn measure_geometry(n_nodes: usize, edges: &[(usize, usize)]) -> (f64, f64, f64, usize, usize) {
    if n_nodes < 24 || edges.len() < 24 {
        return (0.0, 0.0, 0.0, 0, 0);
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    for &(u, v) in edges {
        if u < n_nodes && v < n_nodes && u != v {
            adj[u].push(v);
            adj[v].push(u);
        }
    }
    let mut degs = Vec::with_capacity(n_nodes);
    let mut active_nodes = Vec::with_capacity(n_nodes);
    let mut max_deg = 0usize;
    for (i, nb) in adj.iter_mut().enumerate() {
        nb.sort_unstable();
        nb.dedup();
        if !nb.is_empty() {
            let d = nb.len();
            if d > max_deg {
                max_deg = d;
            }
            degs.push(d as f64);
            active_nodes.push(i);
        }
    }
    if active_nodes.len() < 24 {
        return (0.0, 0.0, 0.0, 0, 0);
    }

    let mean_deg = degs.iter().sum::<f64>() / (degs.len() as f64);
    let mut s_degs = degs.clone();
    s_degs.sort_by(|a, b| a.total_cmp(b));
    let med_deg = s_degs[s_degs.len() / 2];
    let defects: Vec<f64> = degs.iter().map(|&d| (d - med_deg).abs()).collect();
    let defect_gini = gini(&defects);

    // Multi-source BFS from 10 strided origins to measure exact ball volume scaling |B(r)| and max geodesic distance
    let max_r = 6usize;
    let n_orig = 10usize.min(active_nodes.len());
    let stride = (active_nodes.len() / n_orig).max(1);
    let mut vol_sums = [0.0f64; 7];
    let mut dist = vec![-1i32; n_nodes];
    let mut q = VecDeque::with_capacity(n_nodes);
    let mut max_dist_seen = 0usize;

    for oi in 0..n_orig {
        let src = active_nodes[(oi * stride) % active_nodes.len()];
        dist.fill(-1);
        q.clear();
        dist[src] = 0;
        q.push_back(src);
        let mut counts = [0usize; 7];
        counts[0] = 1;
        while let Some(u) = q.pop_front() {
            let du = dist[u] as usize;
            if du > max_dist_seen {
                max_dist_seen = du;
            }
            if du >= max_r {
                continue;
            }
            for &v in &adj[u] {
                if dist[v] == -1 {
                    dist[v] = (du + 1) as i32;
                    counts[du + 1] += 1;
                    q.push_back(v);
                }
            }
        }
        let mut cum = 0usize;
        for r in 0..=max_r {
            cum += counts[r];
            vol_sums[r] += cum as f64;
        }
    }

    let mut dims = Vec::new();
    let cap_n = (active_nodes.len() as f64) * 0.85;
    for r in 1..max_r {
        let v_r = vol_sums[r] / (n_orig as f64);
        let v_next = vol_sums[r + 1] / (n_orig as f64);
        // Only measure local slope before finite-size saturation!
        if v_r > 1.5 && v_next > v_r * 1.02 && v_r < cap_n {
            let d = (v_next / v_r).ln() / (((r + 1) as f64) / (r as f64)).ln();
            dims.push(d);
        }
    }

    let d_eff = if dims.len() >= 2 {
        let m = dims.len();
        0.5 * (dims[m - 1] + dims[m - 2])
    } else if !dims.is_empty() {
        dims[0]
    } else {
        0.0
    };

    (d_eff, defect_gini, mean_deg, max_deg, max_dist_seen)
}

#[derive(Serialize, Clone)]
struct RuleResult {
    id: usize,
    name: String,
    lhs_mode: u8,
    n_rhs: usize,
    n_new: u8,
    n_nodes: usize,
    n_edges: usize,
    mean_deg: f64,
    d_eff: f64,
    defect_gini: f64,
    causal_invariance: f64,
    spacetime_3d_score: f64,
    universe_class: String,
}

#[derive(Serialize)]
struct ClassBreakdown {
    degenerate_dead: usize,
    filament_1d_tree: usize,
    manifold_2d: usize,
    spacetime_3d_smooth: usize,
    spacetime_3d_with_defects: usize,
    exponential_blowup: usize,
}

#[derive(Serialize)]
struct DimHistBin {
    bin_center: f64,
    count: usize,
}

#[derive(Serialize)]
struct Top3DGraphExport {
    name: String,
    d_eff: f64,
    defect_gini: f64,
    causal_invariance: f64,
    n_nodes: usize,
    edges: Vec<(usize, usize)>,
}

#[derive(Serialize)]
struct Hypergraph10kSummary {
    experiment: String,
    n_rules_screened: usize,
    n_threads: usize,
    scan_time_s: f64,
    universes_per_sec: f64,
    class_counts: ClassBreakdown,
    dim_histogram: Vec<DimHistBin>,
    canonical_results: Vec<RuleResult>,
    top_20_3d_spacetime_defects: Vec<RuleResult>,
    atlas_sample: Vec<RuleResult>,
    hero_3d_manifold: Option<Top3DGraphExport>,
}

fn evaluate_one_rule(rule: &HypergraphRule) -> RuleResult {
    let (n1, e1) = evolve_hypergraph(rule, 0);
    let (d1, g1, md1, max_deg1, diam1) = measure_geometry(n1, &e1);

    if n1 < 32 || e1.len() < 30 || d1 <= 0.1 {
        return RuleResult {
            id: rule.id,
            name: rule.name.clone(),
            lhs_mode: rule.lhs_mode,
            n_rhs: rule.rhs.len(),
            n_new: rule.n_new,
            n_nodes: n1,
            n_edges: e1.len(),
            mean_deg: (md1 * 100.0).round() / 100.0,
            d_eff: 0.0,
            defect_gini: 0.0,
            causal_invariance: 0.0,
            spacetime_3d_score: 0.0,
            universe_class: "DEGENERATE / DEAD".to_string(),
        };
    }

    let (n2, e2) = evolve_hypergraph(rule, 1);
    let (d2, _g2, _md2, _max_deg2, _diam2) = measure_geometry(n2, &e2);

    let size_inv = (n1.min(n2) as f64) / (n1.max(n2).max(1) as f64);
    let edge_inv = (e1.len().min(e2.len()) as f64) / (e1.len().max(e2.len()).max(1) as f64);
    let dim_inv = (1.0 - (d1 - d2).abs() / (d1 + d2).max(0.5)).clamp(0.0, 1.0);
    let causal_inv = (size_inv + edge_inv + dim_inv) / 3.0;
    let d_avg = 0.5 * (d1 + d2);

    // Physical manifold locality check: true spacetime manifolds have bounded local degree
    // and extended geodesic diameter (filters out small-world star-hub singularities!).
    let is_local_manifold = max_deg1 <= 24 && diam1 >= 4;

    let ucls = if !is_local_manifold && d_avg >= 2.2 {
        "EXPONENTIAL BLOWUP" // Star-hub singularity / non-local blowup
    } else if d_avg < 1.35 {
        "1D FILAMENT / TREE"
    } else if d_avg < 2.55 {
        "2D MANIFOLD"
    } else if d_avg <= 3.55 {
        if causal_inv >= 0.88 && g1 >= 0.35 && g1 <= 0.90 {
            "3D SPACETIME + DEFECTS"
        } else {
            "3D SMOOTH MANIFOLD"
        }
    } else {
        "EXPONENTIAL BLOWUP"
    };

    // Unsupervised 3D-spacetime + localized-defect quality score (peaked at d_eff = 3.0, bounded locality!)
    let d_dist = (d_avg - 3.0) / 0.35;
    let d_gauss = (-0.5 * d_dist * d_dist).exp();
    let score_3d = if ucls == "3D SPACETIME + DEFECTS" {
        d_gauss * causal_inv * g1
    } else {
        0.0
    };

    RuleResult {
        id: rule.id,
        name: rule.name.clone(),
        lhs_mode: rule.lhs_mode,
        n_rhs: rule.rhs.len(),
        n_new: rule.n_new,
        n_nodes: n1,
        n_edges: e1.len(),
        mean_deg: (md1 * 100.0).round() / 100.0,
        d_eff: (d_avg * 1000.0).round() / 1000.0,
        defect_gini: (g1 * 1000.0).round() / 1000.0,
        causal_invariance: (causal_inv * 1000.0).round() / 1000.0,
        spacetime_3d_score: (score_3d * 10000.0).round() / 10000.0,
        universe_class: ucls.to_string(),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("==============================================================================");
    println!("VITA LEVEL 3 (P3.2): PARALLEL RUST 10,000-UNIVERSE HYPERGRAPH SPACETIME SCAN");
    println!("==============================================================================");

    let rules = generate_10k_rules();
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    println!("  Screening {} Wolfram hypergraph rules across {} CPU threads...", rules.len(), n_threads);

    let t0 = Instant::now();
    let chunk_sz = (rules.len() + n_threads - 1) / n_threads;
    let mut all_results: Vec<RuleResult> = Vec::with_capacity(rules.len());

    thread::scope(|s| {
        let mut handles = Vec::new();
        for chunk in rules.chunks(chunk_sz) {
            handles.push(s.spawn(move || {
                chunk.iter().map(evaluate_one_rule).collect::<Vec<_>>()
            }));
        }
        for h in handles {
            all_results.extend(h.join().unwrap());
        }
    });
    let dt_s = t0.elapsed().as_secs_f64();
    let ups = (rules.len() as f64) / dt_s;

    let mut c_dead = 0usize;
    let mut c_1d = 0usize;
    let mut c_2d = 0usize;
    let mut c_3d_s = 0usize;
    let mut c_3d_d = 0usize;
    let mut c_exp = 0usize;

    // Histogram of d_eff from 0.25 to 5.25 in 25 bins (width 0.2)
    let mut hist_counts = vec![0usize; 25];
    for r in &all_results {
        match r.universe_class.as_str() {
            "DEGENERATE / DEAD" => c_dead += 1,
            "1D FILAMENT / TREE" => c_1d += 1,
            "2D MANIFOLD" => c_2d += 1,
            "3D SMOOTH MANIFOLD" => c_3d_s += 1,
            "3D SPACETIME + DEFECTS" => c_3d_d += 1,
            _ => c_exp += 1,
        }
        if r.d_eff > 0.1 {
            let bi = (((r.d_eff - 0.2) / 0.2).floor() as isize).clamp(0, 24) as usize;
            hist_counts[bi] += 1;
        }
    }

    println!("  Screened {} hypergraph universes (x2 causal schedules!) in {:.3} s ({:.0} univ/s)", rules.len(), dt_s, ups);
    println!(
        "  Taxonomy    : Dead={} | 1D={} | 2D={} | 3D-Smooth={} | 3D+Defects={} | Exp-Blowup={}",
        c_dead, c_1d, c_2d, c_3d_s, c_3d_d, c_exp
    );

    println!("\n  Canonical Wolfram Hypergraph Benchmarks:");
    let canonical_results: Vec<RuleResult> = all_results.iter().take(8).cloned().collect();
    for cr in &canonical_results {
        println!(
            "    {:22} | N={:3} E={:4} | d_eff={:.2} | defect_gini={:.2} | inv={:.3} -> {}",
            cr.name, cr.n_nodes, cr.n_edges, cr.d_eff, cr.defect_gini, cr.causal_invariance, cr.universe_class
        );
    }

    let mut top_3d: Vec<RuleResult> = all_results
        .iter()
        .filter(|r| r.universe_class == "3D SPACETIME + DEFECTS")
        .cloned()
        .collect();
    top_3d.sort_by(|a, b| b.spacetime_3d_score.total_cmp(&a.spacetime_3d_score));

    println!("\n  Top-10 Discovered Rare 3D Spacetime + Matter-Defect Universes (d_eff ~ 3.0, Causal Inv >= 0.88):");
    for r in top_3d.iter().take(10) {
        println!(
            "    {:10} (id={:4}) | d_eff={:.3} | defect_gini={:.3} | inv={:.3} | score={:.4} | N={} E={}",
            r.name, r.id, r.d_eff, r.defect_gini, r.causal_invariance, r.spacetime_3d_score, r.n_nodes, r.n_edges
        );
    }

    // Re-evolve #1 discovered 3D Spacetime + Defects universe to export its exact graph topology for 3D visualization!
    let hero_3d = top_3d.first().map(|best| {
        let (hn, he) = evolve_hypergraph(&rules[best.id], 0);
        Top3DGraphExport {
            name: best.name.clone(),
            d_eff: best.d_eff,
            defect_gini: best.defect_gini,
            causal_invariance: best.causal_invariance,
            n_nodes: hn,
            edges: he,
        }
    });

    // Stratified atlas sample (~2,200 points: canonical + top 120 3D + every 5th non-dead rule)
    let mut atlas_sample = Vec::with_capacity(2400);
    let mut seen = std::collections::HashSet::new();
    for r in canonical_results.iter().chain(top_3d.iter().take(150)) {
        if seen.insert(r.id) {
            atlas_sample.push(r.clone());
        }
    }
    for r in all_results.iter().step_by(4) {
        if r.d_eff > 0.1 && seen.insert(r.id) {
            atlas_sample.push(r.clone());
        }
    }

    let dim_histogram: Vec<DimHistBin> = hist_counts
        .into_iter()
        .enumerate()
        .map(|(i, c)| DimHistBin {
            bin_center: ((0.3 + (i as f64) * 0.2) * 100.0).round() / 100.0,
            count: c,
        })
        .collect();

    let summary = Hypergraph10kSummary {
        experiment: "P3.2: Parallel Rust 10,000-Universe Wolfram Hypergraph Spacetime Screener".to_string(),
        n_rules_screened: rules.len(),
        n_threads,
        scan_time_s: (dt_s * 1000.0).round() / 1000.0,
        universes_per_sec: ups.round(),
        class_counts: ClassBreakdown {
            degenerate_dead: c_dead,
            filament_1d_tree: c_1d,
            manifold_2d: c_2d,
            spacetime_3d_smooth: c_3d_s,
            spacetime_3d_with_defects: c_3d_d,
            exponential_blowup: c_exp,
        },
        dim_histogram,
        canonical_results,
        top_20_3d_spacetime_defects: top_3d.into_iter().take(20).collect(),
        atlas_sample,
        hero_3d_manifold: hero_3d,
    };

    let out_path = Path::new("outputs/physics/56_physics_p32_10k_hypergraph_summary.json");
    if let Some(p) = out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(out_path, serde_json::to_string_pretty(&summary)?)?;
    println!("\n  Saved P3.2 10,000-hypergraph summary -> {}", out_path.display());
    Ok(())
}
