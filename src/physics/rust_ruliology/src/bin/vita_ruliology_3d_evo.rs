use bytemuck::{Pod, Zeroable};
use serde::Serialize;
use std::fs;
use std::path::Path;
use std::time::Instant;

const POP_SIZE: u32 = 4_096; // 4,096 3D universes per evolutionary generation (4,096 workgroups!)
const N_GENERATIONS: usize = 25; // 25 x 4,096 = 102,400 3D universes evaluated inside 2^54 (~1.8e16) space!
const STEPS_3D: u32 = 72;
const MEASURE_START_3D: u32 = 42;
const METRICS_PER_RULE: usize = 6; // [dens, act1, act2, ether, cont, pscore]

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct Params3D {
    n_rules: u32,
    steps: u32,
    measure_start: u32,
    seed_salt: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable, PartialEq, Eq, Hash)]
struct Rule54 {
    born_mask: u32,
    surv_mask: u32,
}

// Fast deterministic SplitMix64 PRNG (zero external crate deps)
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
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }
}

fn rule_from_bs(born: &[u32], surv: &[u32]) -> Rule54 {
    let mut b = 0u32;
    let mut s = 0u32;
    for &k in born {
        if k < 27 {
            b |= 1u32 << k;
        }
    }
    for &k in surv {
        if k < 27 {
            s |= 1u32 << k;
        }
    }
    Rule54 {
        born_mask: b,
        surv_mask: s,
    }
}

fn format_3d_bs(r: Rule54) -> String {
    let mut bs = Vec::new();
    let mut ss = Vec::new();
    for k in 0..27u32 {
        if (r.born_mask & (1u32 << k)) != 0 {
            bs.push(k.to_string());
        }
        if (r.surv_mask & (1u32 << k)) != 0 {
            ss.push(k.to_string());
        }
    }
    format!("B{}/S{}", bs.join(","), ss.join(","))
}

fn random_sparse_54bit(rng: &mut Rng64) -> Rule54 {
    // Unbiased mixture of uniform & sparse 53-bit vacuum-conserving 3D genomes (B1..26 / S0..26; B0=0 so empty vacuum stays empty!)
    let p_bit = if rng.next_f64() < 0.5 { 0.38 } else { 0.16 };
    let mut b = 0u32;
    let mut s = 0u32;
    for k in 1..27u32 {
        if rng.next_f64() < p_bit {
            b |= 1u32 << k;
        }
    }
    for k in 0..27u32 {
        if rng.next_f64() < p_bit {
            s |= 1u32 << k;
        }
    }
    Rule54 {
        born_mask: b,
        surv_mask: s,
    }
}

fn crossover_and_mutate(p1: Rule54, p2: Rule54, rng: &mut Rng64) -> Rule54 {
    let mask_b = (rng.next_u64() as u32) & 0x07FFFFFEu32;
    let mask_s = (rng.next_u64() as u32) & 0x07FFFFFFu32;
    let mut b = (p1.born_mask & mask_b) | (p2.born_mask & !mask_b);
    let mut s = (p1.surv_mask & mask_s) | (p2.surv_mask & !mask_s);
    // Flip 1..3 bits across the 53-bit vacuum-conserving genome (bits B1..26, S0..26)
    let n_mut = 1 + rng.next_usize(3);
    for _ in 0..n_mut {
        let bit = rng.next_usize(53);
        if bit < 26 {
            b ^= 1u32 << ((bit + 1) as u32);
        } else {
            s ^= 1u32 << ((bit - 26) as u32);
        }
    }
    Rule54 {
        born_mask: b & 0x07FFFFFEu32,
        surv_mask: s & 0x07FFFFFFu32,
    }
}

#[derive(Serialize)]
struct GenHistory {
    generation: usize,
    best_pscore: f32,
    top32_mean_pscore: f32,
    pop_mean_pscore: f32,
    n_class4_alive: usize,
    best_rule_str: String,
}

#[derive(Serialize)]
struct Rule3DEntry {
    rank: usize,
    name: String,
    born_mask: u32,
    surv_mask: u32,
    rule_str: String,
    density: f32,
    act1: f32,
    act2: f32,
    ether_frac: f32,
    continuity: f32,
    particle_score: f32,
}

#[derive(Serialize)]
struct Atlas3DPoint {
    phase: String, // "gen0_random" or "gen24_evolved"
    density: f32,
    act2: f32,
    ether_frac: f32,
    continuity: f32,
    particle_score: f32,
}

#[derive(Serialize)]
struct Summary3DEvo {
    experiment: String,
    adapter_name: String,
    adapter_backend: String,
    rule_space_size_str: String,
    grid_dims: String,
    steps_per_universe: u32,
    pop_size: u32,
    n_generations: usize,
    total_universes_evaluated: usize,
    total_voxel_updates: u64,
    total_gpu_time_s: f64,
    universes_per_sec: f64,
    billion_voxel_updates_per_sec: f64,
    gen0_mean_pscore: f32,
    gen_final_mean_pscore: f32,
    gen0_best_pscore: f32,
    gen_final_best_pscore: f32,
    evolutionary_mean_lift: f32,
    evolutionary_best_lift: f32,
    generation_history: Vec<GenHistory>,
    canonical_3d_benchmarks: Vec<Rule3DEntry>,
    top_15_evolved_3d_universes: Vec<Rule3DEntry>,
    atlas_points: Vec<Atlas3DPoint>,
}

async fn run_3d_evo() -> Result<(), Box<dyn std::error::Error>> {
    println!("==============================================================================");
    println!("VITA LEVEL 3 (P3.1): VULKAN 3D LIFE-LIKE EVOLUTIONARY HUNTER (2^54 SPACE!)");
    println!("==============================================================================");

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })
        .await
        .ok_or("No Vulkan GPU adapter found")?;

    let info = adapter.get_info();
    let adapter_name = info.name.clone();
    let adapter_backend = format!("{:?}", info.backend);
    println!("  GPU Adapter : {} (Backend: {})", adapter_name, adapter_backend);

    let (device, queue) = adapter
        .request_device(
            &wgpu::DeviceDescriptor {
                label: Some("VITA P3.1 3D Evo Device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        )
        .await?;

    let shader_src = include_str!("../shaders/scan_3d_lifelike.wgsl");
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("scan_3d_lifelike.wgsl"),
        source: wgpu::ShaderSource::Wgsl(shader_src.into()),
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("p31_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("p31_pl"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("scan_3d_lifelike_pipe"),
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("scan_3d_lifelike"),
        compilation_options: Default::default(),
        cache: None,
    });

    let rules_bytes = (POP_SIZE as u64) * (std::mem::size_of::<Rule54>() as u64);
    let out_bytes = (POP_SIZE as u64) * (METRICS_PER_RULE as u64) * 4;

    let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("p31_uniform"),
        size: std::mem::size_of::<Params3D>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let rules_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("p31_rules"),
        size: rules_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("p31_out"),
        size: out_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("p31_staging"),
        size: out_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("p31_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: rules_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: out_buf.as_entire_binding(),
            },
        ],
    });

    let eval_batch = |batch_rules: &[Rule54], seed_salt: u32| -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let n = batch_rules.len() as u32;
        let params = Params3D {
            n_rules: n,
            steps: STEPS_3D,
            measure_start: MEASURE_START_3D,
            seed_salt,
        };
        queue.write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&params));
        queue.write_buffer(&rules_buf, 0, bytemuck::cast_slice(batch_rules));

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("p31_enc"),
        });
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("p31_pass"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&pipeline);
            cp.set_bind_group(0, &bind_group, &[]);
            cp.dispatch_workgroups(n, 1, 1);
        }
        let copy_bytes = (n as u64) * (METRICS_PER_RULE as u64) * 4;
        enc.copy_buffer_to_buffer(&out_buf, 0, &staging_buf, 0, copy_bytes);
        queue.submit(Some(enc.finish()));

        let slice = staging_buf.slice(..copy_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            tx.send(res).unwrap();
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv()??;

        let res_vec = {
            let data = slice.get_mapped_range();
            let floats: &[f32] = bytemuck::cast_slice(&data);
            floats.to_vec()
        };
        staging_buf.unmap();
        Ok(res_vec)
    };

    // Warm-up shader compilation (excluded from benchmark timing)
    let _ = eval_batch(&[rule_from_bs(&[5], &[4, 5])], 0)?;

    // Initialize Gen 0 completely randomly inside 2^54 space (ZERO seeding of known 3D Life rules!)
    let mut rng = Rng64::new(2026_031_777);
    let mut pop: Vec<Rule54> = (0..POP_SIZE as usize).map(|_| random_sparse_54bit(&mut rng)).collect();

    let mut history = Vec::with_capacity(N_GENERATIONS);
    let mut atlas_points = Vec::with_capacity(2048);
    let mut last_metrics = Vec::new();
    let mut last_order = Vec::new();

    let t_start = Instant::now();
    for gen_idx in 0..N_GENERATIONS {
        // Rotate 3D soup seed slightly every generation to prevent single-seed overfitting!
        let salt = (gen_idx as u32).wrapping_mul(0x9e3779b9u32);
        let metrics = eval_batch(&pop, salt)?;

        let mut order: Vec<usize> = (0..POP_SIZE as usize).collect();
        order.sort_unstable_by(|&a, &b| {
            let pa = metrics[a * METRICS_PER_RULE + 5];
            let pb = metrics[b * METRICS_PER_RULE + 5];
            pb.total_cmp(&pa)
        });

        let best_idx = order[0];
        let best_ps = metrics[best_idx * METRICS_PER_RULE + 5];
        let top32_mean: f32 = order
            .iter()
            .take(32)
            .map(|&i| metrics[i * METRICS_PER_RULE + 5])
            .sum::<f32>()
            / 32.0;
        let pop_mean: f32 = (0..POP_SIZE as usize)
            .map(|i| metrics[i * METRICS_PER_RULE + 5])
            .sum::<f32>()
            / (POP_SIZE as f32);
        let n_c4 = (0..POP_SIZE as usize)
            .filter(|&i| metrics[i * METRICS_PER_RULE + 5] >= 0.03)
            .count();

        let best_str = format_3d_bs(pop[best_idx]);
        if gen_idx == 0 || gen_idx == 5 || gen_idx == 12 || gen_idx == N_GENERATIONS - 1 {
            println!(
                "  Gen {:2} | Best={:.4} | Top32={:.4} | PopMean={:.4} | Class4={:4}/4096 | Best Rule: {}",
                gen_idx, best_ps, top32_mean, pop_mean, n_c4, best_str
            );
        }

        history.push(GenHistory {
            generation: gen_idx,
            best_pscore: best_ps,
            top32_mean_pscore: top32_mean,
            pop_mean_pscore: pop_mean,
            n_class4_alive: n_c4,
            best_rule_str: best_str,
        });

        if gen_idx == 0 || gen_idx == N_GENERATIONS - 1 {
            let ph = if gen_idx == 0 { "gen0_random" } else { "gen24_evolved" };
            for i in (0..POP_SIZE as usize).step_by(4) {
                let b = i * METRICS_PER_RULE;
                atlas_points.push(Atlas3DPoint {
                    phase: ph.to_string(),
                    density: metrics[b],
                    act2: metrics[b + 2],
                    ether_frac: metrics[b + 3],
                    continuity: metrics[b + 4],
                    particle_score: metrics[b + 5],
                });
            }
        }

        if gen_idx == N_GENERATIONS - 1 {
            last_metrics = metrics;
            last_order = order;
            break;
        }

        // Evolutionary update: keep top 128 elites, breed 3,456 offspring from top 512, inject 512 fresh random explorers
        let mut next_pop = Vec::with_capacity(POP_SIZE as usize);
        for &idx in order.iter().take(128) {
            next_pop.push(pop[idx]);
        }
        let parent_pool = 512usize;
        while next_pop.len() < (POP_SIZE as usize - 512) {
            let p1 = pop[order[rng.next_usize(parent_pool)]];
            let p2 = pop[order[rng.next_usize(parent_pool)]];
            next_pop.push(crossover_and_mutate(p1, p2, &mut rng));
        }
        while next_pop.len() < POP_SIZE as usize {
            next_pop.push(random_sparse_54bit(&mut rng));
        }
        pop = next_pop;
    }
    let total_gpu_s = t_start.elapsed().as_secs_f64();

    let total_eval = (POP_SIZE as usize) * N_GENERATIONS;
    let total_voxels: u64 = (total_eval as u64) * 4096 * (STEPS_3D as u64);
    let ups = (total_eval as f64) / total_gpu_s;
    let gvups = (total_voxels as f64) / total_gpu_s / 1e9;

    println!(
        "\n  Evaluated {} 3D universes (16x16x16 x {} steps) in {:.4} s!",
        total_eval, STEPS_3D, total_gpu_s
    );
    println!(
        "  Throughput  : {:.0} 3D-universes/sec | {:.2} Billion 26-neighbor voxel-updates/sec",
        ups, gvups
    );

    // Held-out validation on 3 independent fresh 3D soups for Top-15 unique evolved rules + Canonical Carter Bays 3D Life rules!
    let mut top_unique = Vec::new();
    let mut seen_rules = std::collections::HashSet::new();
    for &idx in &last_order {
        if seen_rules.insert(pop[idx]) {
            top_unique.push(pop[idx]);
            if top_unique.len() >= 15 {
                break;
            }
        }
    }

    let canonical_specs: Vec<(&str, Rule54)> = vec![
        ("Bays 3D Life (4555)", rule_from_bs(&[5], &[4, 5])),
        ("Bays 3D Life (5766)", rule_from_bs(&[6], &[5, 6, 7])),
        ("Bays 3D Glider (6767)", rule_from_bs(&[6, 7], &[6, 7])),
        ("3D Amoeba (B5,6,7/S5,6,7,8)", rule_from_bs(&[5, 6, 7], &[5, 6, 7, 8])),
        ("3D Clouds (B13..26/S13..26)", rule_from_bs(&(13..27).collect::<Vec<_>>(), &(13..27).collect::<Vec<_>>())),
    ];

    let mut val_rules: Vec<Rule54> = Vec::new();
    val_rules.extend_from_slice(&top_unique);
    for (_, cr) in &canonical_specs {
        val_rules.push(*cr);
    }

    // Average over 4 fresh held-out 3D random soups for unbiased generalization score!
    let n_val = val_rules.len();
    let mut avg_m = vec![0.0f32; n_val * METRICS_PER_RULE];
    for tr in 0..4u32 {
        let vm = eval_batch(&val_rules, 0x55AA_1234u32 + tr * 0x1111_7777u32)?;
        for i in 0..avg_m.len() {
            avg_m[i] += vm[i] / 4.0;
        }
    }

    let mut top_15_entries = Vec::new();
    println!("\n  Top-8 GPU-Evolved 3D Particle Universes (4-Soup Held-Out Verification):");
    for i in 0..top_unique.len() {
        let b = i * METRICS_PER_RULE;
        let r = top_unique[i];
        let entry = Rule3DEntry {
            rank: i + 1,
            name: format!("Evolved_3D_#{}", i + 1),
            born_mask: r.born_mask,
            surv_mask: r.surv_mask,
            rule_str: format_3d_bs(r),
            density: avg_m[b],
            act1: avg_m[b + 1],
            act2: avg_m[b + 2],
            ether_frac: avg_m[b + 3],
            continuity: avg_m[b + 4],
            particle_score: avg_m[b + 5],
        };
        if i < 8 {
            println!(
                "    #{:2} {:28} | pscore={:.4} | dens={:.3} | act2={:.4} | ether={:.2} | cont={:.2}",
                entry.rank, entry.rule_str, entry.particle_score, entry.density, entry.act2, entry.ether_frac, entry.continuity
            );
        }
        top_15_entries.push(entry);
    }

    // Sort top_15_entries by verified 4-soup held-out particle_score
    top_15_entries.sort_by(|a, b| b.particle_score.total_cmp(&a.particle_score));
    for (idx, e) in top_15_entries.iter_mut().enumerate() {
        e.rank = idx + 1;
        e.name = format!("Evolved_3D_#{}", idx + 1);
    }

    let mut canon_entries = Vec::new();
    println!("\n  Held-Out Canonical Human-Discovered 3D Life Benchmarks (4-Soup Mean):");
    for (ci, (cname, cr)) in canonical_specs.iter().enumerate() {
        let b = (top_unique.len() + ci) * METRICS_PER_RULE;
        let entry = Rule3DEntry {
            rank: 0,
            name: cname.to_string(),
            born_mask: cr.born_mask,
            surv_mask: cr.surv_mask,
            rule_str: format_3d_bs(*cr),
            density: avg_m[b],
            act1: avg_m[b + 1],
            act2: avg_m[b + 2],
            ether_frac: avg_m[b + 3],
            continuity: avg_m[b + 4],
            particle_score: avg_m[b + 5],
        };
        println!(
            "    {:28} | pscore={:.4} | dens={:.3} | act2={:.4} | ether={:.2} | cont={:.2}",
            entry.name, entry.particle_score, entry.density, entry.act2, entry.ether_frac, entry.continuity
        );
        canon_entries.push(entry);
    }

    let g0_mean = history[0].pop_mean_pscore;
    let gf_mean = history[N_GENERATIONS - 1].pop_mean_pscore;
    let g0_best = history[0].best_pscore;
    let gf_best = history[N_GENERATIONS - 1].best_pscore;
    let _ = last_metrics;

    let summary = Summary3DEvo {
        experiment: "P3.1: Native Rust + wgpu (Vulkan) 3D Life-Like Evolutionary Hunter (2^54 Rule Space)".to_string(),
        adapter_name,
        adapter_backend,
        rule_space_size_str: "2^54 = 18,014,398,509,481,984 (1.80e16)".to_string(),
        grid_dims: "16x16x16 (4,096 voxels, 26-neighbor 3D Moore torus)".to_string(),
        steps_per_universe: STEPS_3D,
        pop_size: POP_SIZE,
        n_generations: N_GENERATIONS,
        total_universes_evaluated: total_eval,
        total_voxel_updates: total_voxels,
        total_gpu_time_s: (total_gpu_s * 10000.0).round() / 10000.0,
        universes_per_sec: ups.round(),
        billion_voxel_updates_per_sec: (gvups * 100.0).round() / 100.0,
        gen0_mean_pscore: g0_mean,
        gen_final_mean_pscore: gf_mean,
        gen0_best_pscore: g0_best,
        gen_final_best_pscore: gf_best,
        evolutionary_mean_lift: (gf_mean / g0_mean.max(1e-5) * 10.0).round() / 10.0,
        evolutionary_best_lift: (gf_best / g0_best.max(1e-5) * 100.0).round() / 100.0,
        generation_history: history,
        canonical_3d_benchmarks: canon_entries,
        top_15_evolved_3d_universes: top_15_entries,
        atlas_points,
    };

    let out_path = Path::new("outputs/physics/55_physics_p31_3d_vulkan_evo_summary.json");
    if let Some(p) = out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(out_path, serde_json::to_string_pretty(&summary)?)?;
    println!("\n  Saved P3.1 Vulkan 3D evolutionary summary -> {}", out_path.display());
    Ok(())
}

fn main() {
    if let Err(e) = pollster::block_on(run_3d_evo()) {
        eprintln!("VITA P3.1 Vulkan 3D Evo Error: {}", e);
        std::process::exit(1);
    }
}
