use bytemuck::{Pod, Zeroable};
use serde::Serialize;
use std::fs;
use std::path::Path;
use std::time::Instant;

const TOTAL_RULES: u32 = 262_144; // Exact 2^18 outer-totalistic 2D Life-like rules (B0..8 / S0..8)
const CHUNK_RULES: u32 = 65_536; // 4 chunks of 65,536 -> 1,024 workgroups/chunk (TDR-safe on Windows)
const STEPS: u32 = 200; // Full relaxation past ~120-step soup transient!
const MEASURE_START: u32 = 140;
const TRIALS_PER_RULE: u64 = 2; // 2 independent 32x32 soups per universe
const METRICS_PER_RULE: usize = 6; // [dens, act1, act2, ether, cont, pscore]

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct ScanParams {
    start_rule: u32,
    count: u32,
    steps: u32,
    measure_start: u32,
}

fn format_bs(rule_id: u32) -> String {
    let mut b = String::new();
    let mut s = String::new();
    for k in 0..9u32 {
        if (rule_id & (1u32 << k)) != 0 {
            b.push(char::from_digit(k, 10).unwrap());
        }
        if (rule_id & (1u32 << (k + 9))) != 0 {
            s.push(char::from_digit(k, 10).unwrap());
        }
    }
    format!("B{}/S{}", b, s)
}

fn rule_id_from_bs(born: &[u32], surv: &[u32]) -> u32 {
    let mut id = 0u32;
    for &b in born {
        id |= 1u32 << b;
    }
    for &s in surv {
        id |= 1u32 << (s + 9);
    }
    id
}

fn classify_rule(dens: f32, act1: f32, act2: f32, pscore: f32) -> u8 {
    if act1 < 0.0005 && (dens < 0.01 || dens > 0.99) {
        1 // Class 1: Dead / Uniform Saturated
    } else if act2 < 0.0015 {
        2 // Class 2: Frozen Still-Lifes / Period-2 Oscillators
    } else if pscore >= 0.025 {
        4 // Class 4: Localized Gliders / Sparse Particles on Quiet Ether
    } else {
        3 // Class 3: Chaotic Soup / Vacuum Strobe
    }
}

#[derive(Serialize)]
struct RuleEntry {
    rank: usize,
    rule_id: u32,
    rule_str: String,
    class_id: u8,
    density: f32,
    act1: f32,
    act2: f32,
    ether_frac: f32,
    continuity: f32,
    particle_score: f32,
}

#[derive(Serialize)]
struct IconicRank {
    name: String,
    rule_id: u32,
    rule_str: String,
    rank: usize,
    percentile: f64,
    class_id: u8,
    density: f32,
    act2: f32,
    ether_frac: f32,
    continuity: f32,
    particle_score: f32,
}

#[derive(Serialize)]
struct ClassCounts {
    class_1_dead_uniform: usize,
    class_2_frozen_periodic: usize,
    class_3_chaos_strobe: usize,
    class_4_particles_gliders: usize,
}

#[derive(Serialize)]
struct AtlasPoint {
    rule_id: u32,
    class_id: u8,
    density: f32,
    act2: f32,
    ether_frac: f32,
    continuity: f32,
    particle_score: f32,
}

#[derive(Serialize)]
struct ScanSummary {
    experiment: String,
    adapter_name: String,
    adapter_backend: String,
    total_universes_scanned: u32,
    grid_size: u32,
    steps_per_universe: u32,
    total_cell_updates: u64,
    gpu_scan_time_s: f64,
    universes_per_sec: f64,
    billion_cell_updates_per_sec: f64,
    class_counts: ClassCounts,
    iconic_blind_ranks: Vec<IconicRank>,
    top_30_discovered_universes: Vec<RuleEntry>,
    phase_atlas_sample: Vec<AtlasPoint>,
}

async fn run_gpu_scan() -> Result<(), Box<dyn std::error::Error>> {
    println!("==============================================================================");
    println!("VITA LEVEL 2 PHYSICS (P2.4): NATIVE RUST + WGPU (VULKAN) 262,144-UNIVERSE SCAN");
    println!("==============================================================================");

    // Prefer Vulkan backend explicitly; fall back to any GPU backend if needed.
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });

    let adapter = match instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })
        .await
    {
        Some(a) => a,
        None => {
            let fallback_inst = wgpu::Instance::default();
            fallback_inst
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                })
                .await
                .ok_or("No suitable GPU adapter found for wgpu compute")?
        }
    };

    let info = adapter.get_info();
    let adapter_name = info.name.clone();
    let adapter_backend = format!("{:?}", info.backend);
    println!(
        "  GPU Adapter : {} (Backend: {}, Type: {:?})",
        adapter_name, adapter_backend, info.device_type
    );

    let (device, queue) = adapter
        .request_device(
            &wgpu::DeviceDescriptor {
                label: Some("VITA Ruliology Compute Device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        )
        .await?;

    let shader_src = include_str!("shaders/scan_262k_lifelike.wgsl");
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("scan_262k_lifelike.wgsl"),
        source: wgpu::ShaderSource::Wgsl(shader_src.into()),
    });

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ruliology_bgl"),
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
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ruliology_pl"),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });

    let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("scan_lifelike_pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("scan_lifelike"),
        compilation_options: Default::default(),
        cache: None,
    });

    let out_buf_bytes = (CHUNK_RULES as u64) * (METRICS_PER_RULE as u64) * 4;
    let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("params_uniform"),
        size: std::mem::size_of::<ScanParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let storage_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("metrics_storage"),
        size: out_buf_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("metrics_staging"),
        size: out_buf_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ruliology_bg"),
        layout: &bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: storage_buf.as_entire_binding(),
            },
        ],
    });

    // Warm-up dispatch (1 workgroup) so shader compilation is excluded from GPU compute benchmark
    let warmup_params = ScanParams {
        start_rule: 0,
        count: 64,
        steps: STEPS,
        measure_start: MEASURE_START,
    };
    queue.write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&warmup_params));
    let mut enc_w = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("warmup_enc"),
    });
    {
        let mut cpass = enc_w.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("warmup_pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&compute_pipeline);
        cpass.set_bind_group(0, &bind_group, &[]);
        cpass.dispatch_workgroups(1, 1, 1);
    }
    queue.submit(Some(enc_w.finish()));
    device.poll(wgpu::Maintain::Wait);

    // Exhaustive GPU scan across ALL 262,144 2D Life-like universes in 4 TDR-safe chunks!
    let mut all_metrics = vec![0.0f32; (TOTAL_RULES as usize) * METRICS_PER_RULE];
    let n_chunks = TOTAL_RULES / CHUNK_RULES;

    let t0 = Instant::now();
    for chunk_i in 0..n_chunks {
        let start_rule = chunk_i * CHUNK_RULES;
        let params = ScanParams {
            start_rule,
            count: CHUNK_RULES,
            steps: STEPS,
            measure_start: MEASURE_START,
        };
        queue.write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&params));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("scan_encoder"),
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("scan_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&compute_pipeline);
            cpass.set_bind_group(0, &bind_group, &[]);
            cpass.dispatch_workgroups(CHUNK_RULES / 64, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&storage_buf, 0, &staging_buf, 0, out_buf_bytes);
        queue.submit(Some(encoder.finish()));

        let slice = staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            tx.send(res).unwrap();
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv()??;

        {
            let data = slice.get_mapped_range();
            let floats: &[f32] = bytemuck::cast_slice(&data);
            let dst_start = (start_rule as usize) * METRICS_PER_RULE;
            all_metrics[dst_start..dst_start + floats.len()].copy_from_slice(floats);
        }
        staging_buf.unmap();
    }
    let gpu_elapsed_s = t0.elapsed().as_secs_f64();

    let total_cell_updates: u64 = (TOTAL_RULES as u64) * 1024 * (STEPS as u64) * TRIALS_PER_RULE;
    let universes_per_sec = (TOTAL_RULES as f64) / gpu_elapsed_s;
    let gcups = (total_cell_updates as f64) / gpu_elapsed_s / 1e9;

    println!(
        "  Scanned ALL {} 2D Life-like universes (32x32 x {} steps x {} trials) in {:.4} s!",
        TOTAL_RULES, STEPS, TRIALS_PER_RULE, gpu_elapsed_s
    );
    println!(
        "  Throughput  : {:.0} universes/sec | {:.2} Billion cell-updates/sec",
        universes_per_sec, gcups
    );

    // Aggregate classes & global blind ranking across all 262,144 universes
    let mut c1 = 0usize;
    let mut c2 = 0usize;
    let mut c3 = 0usize;
    let mut c4 = 0usize;

    let mut indices: Vec<u32> = (0..TOTAL_RULES).collect();
    let mut classes = vec![0u8; TOTAL_RULES as usize];

    for rid in 0..TOTAL_RULES {
        let base = (rid as usize) * METRICS_PER_RULE;
        let dens = all_metrics[base];
        let act1 = all_metrics[base + 1];
        let act2 = all_metrics[base + 2];
        let pscore = all_metrics[base + 5];
        let cls = classify_rule(dens, act1, act2, pscore);
        classes[rid as usize] = cls;
        match cls {
            1 => c1 += 1,
            2 => c2 += 1,
            3 => c3 += 1,
            _ => c4 += 1,
        }
    }

    println!(
        "  Class Counts: C1(Dead)={} | C2(Frozen)={} | C3(Chaos)={} | C4(Particles)={}",
        c1, c2, c3, c4
    );

    indices.sort_unstable_by(|&a, &b| {
        let pa = all_metrics[(a as usize) * METRICS_PER_RULE + 5];
        let pb = all_metrics[(b as usize) * METRICS_PER_RULE + 5];
        pb.total_cmp(&pa)
    });

    let mut rank_of = vec![0usize; TOTAL_RULES as usize];
    for (pos, &rid) in indices.iter().enumerate() {
        rank_of[rid as usize] = pos + 1;
    }

    let iconic_specs: Vec<(&str, Vec<u32>, Vec<u32>)> = vec![
        ("Conway Life", vec![3], vec![2, 3]),
        ("HighLife", vec![3, 6], vec![2, 3]),
        ("Pedestrian Life", vec![3, 8], vec![2, 3]),
        ("DryLife", vec![3, 7], vec![2, 3]),
        ("Morley (Move)", vec![3, 6, 8], vec![2, 4, 5]),
        ("Day & Night", vec![3, 6, 7, 8], vec![3, 4, 6, 7, 8]),
        ("2x2", vec![3, 6], vec![1, 2, 5]),
        ("Anneal", vec![4, 6, 7, 8], vec![3, 5, 6, 7, 8]),
    ];

    println!("\n  Blind Rediscovery Ranks Out of ALL 262,144 2D Universes:");
    let mut iconic_ranks = Vec::new();
    for (name, born, surv) in iconic_specs {
        let rid = rule_id_from_bs(&born, &surv);
        let rk = rank_of[rid as usize];
        let pct = (rk as f64) / (TOTAL_RULES as f64) * 100.0;
        let base = (rid as usize) * METRICS_PER_RULE;
        println!(
            "    {:16} ({:12}) | Blind Rank #{:6} / 262,144 (Top {:5.2}%) | pscore={:.4} | act2={:.4} | ether={:.2}",
            name,
            format_bs(rid),
            rk,
            pct,
            all_metrics[base + 5],
            all_metrics[base + 2],
            all_metrics[base + 3],
        );
        iconic_ranks.push(IconicRank {
            name: name.to_string(),
            rule_id: rid,
            rule_str: format_bs(rid),
            rank: rk,
            percentile: (pct * 1000.0).round() / 1000.0,
            class_id: classes[rid as usize],
            density: all_metrics[base],
            act2: all_metrics[base + 2],
            ether_frac: all_metrics[base + 3],
            continuity: all_metrics[base + 4],
            particle_score: all_metrics[base + 5],
        });
    }

    println!("\n  Top-12 Discovered 2D Particle Universes Across All 262,144 Rules:");
    let mut top_30 = Vec::new();
    for (pos, &rid) in indices.iter().take(30).enumerate() {
        let base = (rid as usize) * METRICS_PER_RULE;
        let entry = RuleEntry {
            rank: pos + 1,
            rule_id: rid,
            rule_str: format_bs(rid),
            class_id: classes[rid as usize],
            density: all_metrics[base],
            act1: all_metrics[base + 1],
            act2: all_metrics[base + 2],
            ether_frac: all_metrics[base + 3],
            continuity: all_metrics[base + 4],
            particle_score: all_metrics[base + 5],
        };
        if pos < 12 {
            println!(
                "    #{:2} {:16} (id={:6}) | pscore={:.4} | dens={:.3} | act2={:.4} | ether={:.2} | cont={:.2}",
                entry.rank,
                entry.rule_str,
                entry.rule_id,
                entry.particle_score,
                entry.density,
                entry.act2,
                entry.ether_frac,
                entry.continuity
            );
        }
        top_30.push(entry);
    }

    // Stratified phase-atlas sample (~4,040 points: prime stride 67 coprime to 2^18 + top 128 particle rules!)
    let mut atlas = Vec::with_capacity(4200);
    let mut seen = std::collections::HashSet::new();
    for &rid in indices.iter().take(128) {
        if seen.insert(rid) {
            let base = (rid as usize) * METRICS_PER_RULE;
            atlas.push(AtlasPoint {
                rule_id: rid,
                class_id: classes[rid as usize],
                density: all_metrics[base],
                act2: all_metrics[base + 2],
                ether_frac: all_metrics[base + 3],
                continuity: all_metrics[base + 4],
                particle_score: all_metrics[base + 5],
            });
        }
    }
    for rid in (0..TOTAL_RULES).step_by(67) {
        if seen.insert(rid) {
            let base = (rid as usize) * METRICS_PER_RULE;
            atlas.push(AtlasPoint {
                rule_id: rid,
                class_id: classes[rid as usize],
                density: all_metrics[base],
                act2: all_metrics[base + 2],
                ether_frac: all_metrics[base + 3],
                continuity: all_metrics[base + 4],
                particle_score: all_metrics[base + 5],
            });
        }
    }

    let summary = ScanSummary {
        experiment: "P2.4: Native Rust + wgpu (Vulkan) Exhaustive 262,144-Universe 2D Ruliology Scanner".to_string(),
        adapter_name,
        adapter_backend,
        total_universes_scanned: TOTAL_RULES,
        grid_size: 32,
        steps_per_universe: STEPS,
        total_cell_updates,
        gpu_scan_time_s: (gpu_elapsed_s * 10000.0).round() / 10000.0,
        universes_per_sec: universes_per_sec.round(),
        billion_cell_updates_per_sec: (gcups * 100.0).round() / 100.0,
        class_counts: ClassCounts {
            class_1_dead_uniform: c1,
            class_2_frozen_periodic: c2,
            class_3_chaos_strobe: c3,
            class_4_particles_gliders: c4,
        },
        iconic_blind_ranks: iconic_ranks,
        top_30_discovered_universes: top_30,
        phase_atlas_sample: atlas,
    };

    let out_path = Path::new("outputs/physics/54_physics_p24_262k_vulkan_summary.json");
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(out_path, serde_json::to_string_pretty(&summary)?)?;
    println!("\n  Saved 262,144-universe Vulkan summary -> {}", out_path.display());
    Ok(())
}

fn main() {
    if let Err(e) = pollster::block_on(run_gpu_scan()) {
        eprintln!("VITA P2.4 Vulkan Scanner Error: {}", e);
        std::process::exit(1);
    }
}
