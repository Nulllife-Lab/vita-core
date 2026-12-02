//! Pure Rust + wgpu compute backend (Vulkan / DX12 / Metal) for VITA v5.
//!
//! Supports 100% GPU-resident Concept-JEPA training with zero per-batch CPU readbacks:
//!   - Tiled 16x16 shared-memory GEMM (`matmul.wgsl`)
//!   - Fused SiLU / Tanh / AdamW (`ops.wgsl`)
//!   - Fused VRAM gather, pack/unpack, contractive L2-norm fwd/bwd, bias reduction,
//!     VICReg anti-collapse loss+grad, and role softmax CE (`jepa_ops.wgsl`)

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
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

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct UnaryParams {
    n: u32,
    scalar: f32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct AdamWParams {
    n: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    bc1: f32,
    bc2: f32,
    grad_scale: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GatherParams {
    bsz: u32,
    stride: u32,
    step_offset: u32,
    dim: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PackParams {
    bsz: u32,
    d: u32,
    sd: u32,
    nr: u32,
    in_dim: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct StepOpParams {
    bsz: u32,
    d: u32,
    alpha_h: f32,
    gamma: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BiasParams {
    bsz: u32,
    out_dim: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct VicregParams {
    bsz: u32,
    d: u32,
    sim_w: f32,
    var_w: f32,
    cov_w: f32,
    std_target: f32,
    add_carry: u32,
    _p0: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CeParams {
    bsz: u32,
    n_classes: u32,
    weight: f32,
    _p0: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct RmsParams {
    seq_len: u32,
    d_model: u32,
    eps: f32,
    _p0: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SplitParams {
    seq_len: u32,
    d_inner: u32,
    dt_rank: u32,
    d_state: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ConvParams {
    seq_len: u32,
    d_inner: u32,
    k_size: u32,
    _p0: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SsmParams {
    seq_len: u32,
    d_inner: u32,
    d_state: u32,
    save_states: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ReducePartParams {
    n_parts: u32,
    total_elems: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct AddParams {
    n: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct VocabCeParams {
    seq_len: u32,
    vocab: u32,
    inv_valid: f32,
    _p0: u32,
}

pub struct GpuBuf {
    pub buffer: wgpu::Buffer,
    pub len: usize,
}

impl GpuBuf {
    pub fn from_slice(ctx: &WgpuContext, data: &[f32]) -> Self {
        let safe_data: &[f32] = if data.is_empty() { &[0.0] } else { data };
        let buffer = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vita_gpu_buf"),
            contents: bytemuck::cast_slice(safe_data),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        Self { buffer, len: data.len() }
    }

    pub fn zeros(ctx: &WgpuContext, len: usize) -> Self {
        let byte_size = (len.max(1) * std::mem::size_of::<f32>()) as u64;
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vita_gpu_zeros"),
            size: byte_size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { buffer, len }
    }

    pub fn write(&self, ctx: &WgpuContext, data: &[f32]) {
        assert!(data.len() <= self.len, "GpuBuf::write exceeds capacity");
        if !data.is_empty() {
            ctx.queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(data));
        }
    }

    pub fn clear_zero(&self, ctx: &WgpuContext) {
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vita_clear_buf"),
        });
        enc.clear_buffer(&self.buffer, 0, None);
        ctx.queue.submit(Some(enc.finish()));
    }

    pub fn read_vec(&self, ctx: &WgpuContext) -> Vec<f32> {
        self.read_prefix(ctx, self.len)
    }

    pub fn read_prefix(&self, ctx: &WgpuContext, count: usize) -> Vec<f32> {
        let n = count.min(self.len);
        if n == 0 {
            return Vec::new();
        }
        let byte_size = (n * std::mem::size_of::<f32>()) as u64;
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vita_staging_read"),
            size: byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vita_readback_enc"),
        });
        encoder.copy_buffer_to_buffer(&self.buffer, 0, &staging, 0, byte_size);
        ctx.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        ctx.device.poll(wgpu::Maintain::Wait);
        rx.recv().expect("map_async channel closed").expect("map_async failed");

        let mapped = slice.get_mapped_range();
        let out: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        staging.unmap();
        out
    }
}

pub struct GpuU32Buf {
    pub buffer: wgpu::Buffer,
    pub len: usize,
}

impl GpuU32Buf {
    pub fn from_slice(ctx: &WgpuContext, data: &[u32]) -> Self {
        let safe_data: &[u32] = if data.is_empty() { &[0] } else { data };
        let buffer = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vita_gpu_u32"),
            contents: bytemuck::cast_slice(safe_data),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        Self { buffer, len: data.len() }
    }

    pub fn zeros(ctx: &WgpuContext, len: usize) -> Self {
        let byte_size = (len.max(1) * std::mem::size_of::<u32>()) as u64;
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vita_gpu_u32_zeros"),
            size: byte_size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { buffer, len }
    }

    pub fn write(&self, ctx: &WgpuContext, data: &[u32]) {
        assert!(data.len() <= self.len, "GpuU32Buf::write exceeds capacity");
        if !data.is_empty() {
            ctx.queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(data));
        }
    }
}

pub struct GpuI32Buf {
    pub buffer: wgpu::Buffer,
    pub len: usize,
}

impl GpuI32Buf {
    pub fn from_slice(ctx: &WgpuContext, data: &[i32]) -> Self {
        let safe_data: &[i32] = if data.is_empty() { &[0] } else { data };
        let buffer = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vita_gpu_i32"),
            contents: bytemuck::cast_slice(safe_data),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        Self { buffer, len: data.len() }
    }

    pub fn zeros(ctx: &WgpuContext, len: usize) -> Self {
        let byte_size = (len.max(1) * std::mem::size_of::<i32>()) as u64;
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vita_gpu_i32_zeros"),
            size: byte_size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { buffer, len }
    }

    pub fn write(&self, ctx: &WgpuContext, data: &[i32]) {
        assert!(data.len() <= self.len, "GpuI32Buf::write exceeds capacity");
        if !data.is_empty() {
            ctx.queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(data));
        }
    }
}

fn make_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    entry: &str,
    layout: Option<&wgpu::PipelineLayout>,
) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout,
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });
    let bgl = pipe.get_bind_group_layout(0);
    (pipe, bgl)
}

pub struct WgpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_info: wgpu::AdapterInfo,
    gemm_pipeline: wgpu::ComputePipeline,
    gemm_bgl: wgpu::BindGroupLayout,
    silu_fwd_pipeline: wgpu::ComputePipeline,
    silu_bwd_pipeline: wgpu::ComputePipeline,
    tanh_fwd_pipeline: wgpu::ComputePipeline,
    tanh_bwd_pipeline: wgpu::ComputePipeline,
    unary_bgl: wgpu::BindGroupLayout,
    adamw_pipeline: wgpu::ComputePipeline,
    adamw_bgl: wgpu::BindGroupLayout,
    // GPU-resident Concept-JEPA pipelines
    gather_f32_pipe: wgpu::ComputePipeline,
    gather_f32_bgl: wgpu::BindGroupLayout,
    gather_u32_pipe: wgpu::ComputePipeline,
    gather_u32_bgl: wgpu::BindGroupLayout,
    pack_pipe: wgpu::ComputePipeline,
    pack_bgl: wgpu::BindGroupLayout,
    unpack_pipe: wgpu::ComputePipeline,
    unpack_bgl: wgpu::BindGroupLayout,
    step_fwd_pipe: wgpu::ComputePipeline,
    step_fwd_bgl: wgpu::BindGroupLayout,
    step_bwd_pipe: wgpu::ComputePipeline,
    step_bwd_bgl: wgpu::BindGroupLayout,
    bias_red_pipe: wgpu::ComputePipeline,
    bias_red_bgl: wgpu::BindGroupLayout,
    vicreg_stats_pipe: wgpu::ComputePipeline,
    vicreg_stats_bgl: wgpu::BindGroupLayout,
    vicreg_cov_pipe: wgpu::ComputePipeline,
    vicreg_cov_bgl: wgpu::BindGroupLayout,
    vicreg_grad_pipe: wgpu::ComputePipeline,
    vicreg_grad_bgl: wgpu::BindGroupLayout,
    softmax_ce_pipe: wgpu::ComputePipeline,
    softmax_ce_bgl: wgpu::BindGroupLayout,
    // Native Mamba-130M WGSL pipelines
    rmsnorm_fwd_pipe: wgpu::ComputePipeline,
    rmsnorm_fwd_bgl: wgpu::BindGroupLayout,
    rmsnorm_bwd_pipe: wgpu::ComputePipeline,
    rmsnorm_bwd_bgl: wgpu::BindGroupLayout,
    split_in_pipe: wgpu::ComputePipeline,
    split_in_bgl: wgpu::BindGroupLayout,
    merge_in_pipe: wgpu::ComputePipeline,
    merge_in_bgl: wgpu::BindGroupLayout,
    conv_fwd_pipe: wgpu::ComputePipeline,
    conv_fwd_bgl: wgpu::BindGroupLayout,
    conv_bwd_pipe: wgpu::ComputePipeline,
    conv_bwd_bgl: wgpu::BindGroupLayout,
    conv_step_pipe: wgpu::ComputePipeline,
    conv_step_bgl: wgpu::BindGroupLayout,
    split_xp_pipe: wgpu::ComputePipeline,
    split_xp_bgl: wgpu::BindGroupLayout,
    merge_xp_pipe: wgpu::ComputePipeline,
    merge_xp_bgl: wgpu::BindGroupLayout,
    ssm_fwd_pipe: wgpu::ComputePipeline,
    ssm_fwd_bgl: wgpu::BindGroupLayout,
    ssm_bwd_pipe: wgpu::ComputePipeline,
    ssm_bwd_bgl: wgpu::BindGroupLayout,
    ssm_red_pipe: wgpu::ComputePipeline,
    ssm_red_bgl: wgpu::BindGroupLayout,
    res_add_pipe: wgpu::ComputePipeline,
    res_add_bgl: wgpu::BindGroupLayout,
    vocab_ce_pipe: wgpu::ComputePipeline,
    vocab_ce_bgl: wgpu::BindGroupLayout,
    dummy_buf: wgpu::Buffer,
}

impl WgpuContext {
    pub fn new() -> Self {
        pollster::block_on(Self::new_async())
    }

    async fn new_async() -> Self {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
            ..Default::default()
        });

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .expect("No suitable Vulkan/DX12/Metal GPU adapter found for wgpu");

        let adapter_info = adapter.get_info();
        // Raise storage buffer limit slightly if adapter supports >128MB (our 24k dataset is ~148MB)
        let adapter_limits = adapter.limits();
        let mut req_limits = wgpu::Limits::default();
        req_limits.max_storage_buffer_binding_size = adapter_limits
            .max_storage_buffer_binding_size
            .min(512 * 1024 * 1024);
        req_limits.max_buffer_size = adapter_limits.max_buffer_size.min(512 * 1024 * 1024);
        req_limits.max_storage_buffers_per_shader_stage = adapter_limits
            .max_storage_buffers_per_shader_stage
            .min(32);

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("vita_v5_wgpu_device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: req_limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .expect("Failed to open wgpu logical device");

        let gemm_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("matmul_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/matmul.wgsl").into()),
        });
        let ops_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ops_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/ops.wgsl").into()),
        });
        let jepa_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("jepa_ops_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/jepa_ops.wgsl").into()),
        });
        let mamba_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mamba_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/mamba.wgsl").into()),
        });

        let (gemm_pipeline, gemm_bgl) = make_pipeline(&device, &gemm_shader, "gemm_main", None);

        // Explicit 4-binding layout shared by all unary fwd/bwd ops
        let unary_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("unary_bgl"),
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
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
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
        let unary_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("unary_pl"),
            bind_group_layouts: &[&unary_bgl],
            push_constant_ranges: &[],
        });

        let (silu_fwd_pipeline, _) = make_pipeline(&device, &ops_shader, "silu_fwd", Some(&unary_pl));
        let (silu_bwd_pipeline, _) = make_pipeline(&device, &ops_shader, "silu_bwd", Some(&unary_pl));
        let (tanh_fwd_pipeline, _) = make_pipeline(&device, &ops_shader, "tanh_fwd", Some(&unary_pl));
        let (tanh_bwd_pipeline, _) = make_pipeline(&device, &ops_shader, "tanh_bwd", Some(&unary_pl));
        let (adamw_pipeline, adamw_bgl) = make_pipeline(&device, &ops_shader, "adamw_step", None);

        let (gather_f32_pipe, gather_f32_bgl) = make_pipeline(&device, &jepa_shader, "gather_step_f32", None);
        let (gather_u32_pipe, gather_u32_bgl) = make_pipeline(&device, &jepa_shader, "gather_role_u32", None);
        let (pack_pipe, pack_bgl) = make_pipeline(&device, &jepa_shader, "pack_step_input", None);
        let (unpack_pipe, unpack_bgl) = make_pipeline(&device, &jepa_shader, "unpack_step_dx", None);
        let (step_fwd_pipe, step_fwd_bgl) = make_pipeline(&device, &jepa_shader, "contractive_step_fwd", None);
        let (step_bwd_pipe, step_bwd_bgl) = make_pipeline(&device, &jepa_shader, "contractive_step_bwd", None);
        let (bias_red_pipe, bias_red_bgl) = make_pipeline(&device, &jepa_shader, "reduce_bias_grad", None);
        let (vicreg_stats_pipe, vicreg_stats_bgl) = make_pipeline(&device, &jepa_shader, "vicreg_stats", None);
        let (vicreg_cov_pipe, vicreg_cov_bgl) = make_pipeline(&device, &jepa_shader, "vicreg_cov", None);
        let (vicreg_grad_pipe, vicreg_grad_bgl) = make_pipeline(&device, &jepa_shader, "vicreg_grad_loss", None);
        let (softmax_ce_pipe, softmax_ce_bgl) = make_pipeline(&device, &jepa_shader, "softmax_ce_grad", None);

        let (rmsnorm_fwd_pipe, rmsnorm_fwd_bgl) = make_pipeline(&device, &mamba_shader, "rmsnorm_fwd", None);
        let (rmsnorm_bwd_pipe, rmsnorm_bwd_bgl) = make_pipeline(&device, &mamba_shader, "rmsnorm_bwd", None);
        let (split_in_pipe, split_in_bgl) = make_pipeline(&device, &mamba_shader, "split_in_proj", None);
        let (merge_in_pipe, merge_in_bgl) = make_pipeline(&device, &mamba_shader, "merge_in_proj_bwd", None);
        let (conv_fwd_pipe, conv_fwd_bgl) = make_pipeline(&device, &mamba_shader, "conv1d_silu_fwd", None);
        let (conv_bwd_pipe, conv_bwd_bgl) = make_pipeline(&device, &mamba_shader, "conv1d_silu_bwd", None);
        let (conv_step_pipe, conv_step_bgl) = make_pipeline(&device, &mamba_shader, "conv1d_step_silu", None);
        let (split_xp_pipe, split_xp_bgl) = make_pipeline(&device, &mamba_shader, "split_x_proj", None);
        let (merge_xp_pipe, merge_xp_bgl) = make_pipeline(&device, &mamba_shader, "merge_x_proj_bwd", None);
        let (ssm_fwd_pipe, ssm_fwd_bgl) = make_pipeline(&device, &mamba_shader, "selective_ssm_fwd", None);
        let (ssm_bwd_pipe, ssm_bwd_bgl) = make_pipeline(&device, &mamba_shader, "selective_ssm_bwd", None);
        let (ssm_red_pipe, ssm_red_bgl) = make_pipeline(&device, &mamba_shader, "reduce_ssm_parts", None);
        let (res_add_pipe, res_add_bgl) = make_pipeline(&device, &mamba_shader, "residual_add", None);
        let (vocab_ce_pipe, vocab_ce_bgl) = make_pipeline(&device, &mamba_shader, "vocab_ce_loss_grad", None);

        let dummy_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vita_dummy_buf"),
            contents: bytemuck::cast_slice(&[0.0f32; 4]),
            usage: wgpu::BufferUsages::STORAGE,
        });

        Self {
            device,
            queue,
            adapter_info,
            gemm_pipeline,
            gemm_bgl,
            silu_fwd_pipeline,
            silu_bwd_pipeline,
            tanh_fwd_pipeline,
            tanh_bwd_pipeline,
            unary_bgl,
            adamw_pipeline,
            adamw_bgl,
            gather_f32_pipe,
            gather_f32_bgl,
            gather_u32_pipe,
            gather_u32_bgl,
            pack_pipe,
            pack_bgl,
            unpack_pipe,
            unpack_bgl,
            step_fwd_pipe,
            step_fwd_bgl,
            step_bwd_pipe,
            step_bwd_bgl,
            bias_red_pipe,
            bias_red_bgl,
            vicreg_stats_pipe,
            vicreg_stats_bgl,
            vicreg_cov_pipe,
            vicreg_cov_bgl,
            vicreg_grad_pipe,
            vicreg_grad_bgl,
            softmax_ce_pipe,
            softmax_ce_bgl,
            rmsnorm_fwd_pipe,
            rmsnorm_fwd_bgl,
            rmsnorm_bwd_pipe,
            rmsnorm_bwd_bgl,
            split_in_pipe,
            split_in_bgl,
            merge_in_pipe,
            merge_in_bgl,
            conv_fwd_pipe,
            conv_fwd_bgl,
            conv_bwd_pipe,
            conv_bwd_bgl,
            conv_step_pipe,
            conv_step_bgl,
            split_xp_pipe,
            split_xp_bgl,
            merge_xp_pipe,
            merge_xp_bgl,
            ssm_fwd_pipe,
            ssm_fwd_bgl,
            ssm_bwd_pipe,
            ssm_bwd_bgl,
            ssm_red_pipe,
            ssm_red_bgl,
            res_add_pipe,
            res_add_bgl,
            vocab_ce_pipe,
            vocab_ce_bgl,
            dummy_buf,
        }
    }

    pub fn begin_batch(&self) -> CommandBatch<'_> {
        let encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vita_cmd_batch"),
        });
        CommandBatch {
            ctx: self,
            encoder,
            _keep_alive: Vec::new(),
        }
    }

    pub fn gemm(
        &self,
        a: &GpuBuf,
        b: &GpuBuf,
        bias: Option<&GpuBuf>,
        c: &GpuBuf,
        m: u32,
        n: u32,
        k: u32,
        mode: u32,
        accumulate: bool,
        alpha: f32,
    ) {
        let mut batch = self.begin_batch();
        batch.gemm(a, b, bias, c, m, n, k, mode, accumulate, alpha);
        batch.submit();
    }

    pub fn sync(&self) {
        self.device.poll(wgpu::Maintain::Wait);
    }
}

/// Records an entire multi-step forward + loss + backward + AdamW pass into ONE Vulkan submission.
pub struct CommandBatch<'a> {
    ctx: &'a WgpuContext,
    encoder: wgpu::CommandEncoder,
    _keep_alive: Vec<wgpu::Buffer>,
}

impl<'a> CommandBatch<'a> {
    fn make_uniform<T: Pod>(&mut self, val: &T) -> usize {
        let buf = self.ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vita_uniform"),
            contents: bytemuck::bytes_of(val),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        self._keep_alive.push(buf);
        self._keep_alive.len() - 1
    }

    pub fn clear_buf(&mut self, buf: &GpuBuf) {
        self.encoder.clear_buffer(&buf.buffer, 0, None);
    }

    pub fn copy_buf(&mut self, src: &GpuBuf, dst: &GpuBuf, len_f32: usize) {
        let bytes = (len_f32 * std::mem::size_of::<f32>()) as u64;
        if bytes > 0 {
            self.encoder.copy_buffer_to_buffer(&src.buffer, 0, &dst.buffer, 0, bytes);
        }
    }

    pub fn copy_buf_offset(&mut self, src: &GpuBuf, src_off_f32: usize, dst: &GpuBuf, dst_off_f32: usize, len_f32: usize) {
        let sz = std::mem::size_of::<f32>() as u64;
        let bytes = (len_f32 as u64) * sz;
        if bytes > 0 {
            self.encoder.copy_buffer_to_buffer(
                &src.buffer,
                (src_off_f32 as u64) * sz,
                &dst.buffer,
                (dst_off_f32 as u64) * sz,
                bytes,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        &mut self,
        a: &GpuBuf,
        b: &GpuBuf,
        bias: Option<&GpuBuf>,
        c: &GpuBuf,
        m: u32,
        n: u32,
        k: u32,
        mode: u32,
        accumulate: bool,
        alpha: f32,
    ) {
        let p_idx = self.make_uniform(&GemmParams {
            m,
            n,
            k,
            mode,
            has_bias: u32::from(bias.is_some()),
            accumulate: u32::from(accumulate),
            alpha,
            _pad: 0,
        });
        let bias_ref = match bias {
            Some(bb) => &bb.buffer,
            None => &self.ctx.dummy_buf,
        };
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gemm_bg"),
            layout: &self.ctx.gemm_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: a.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: bias_ref.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: c.buffer.as_entire_binding() },
            ],
        });
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.ctx.gemm_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(n.div_ceil(16), m.div_ceil(16), 1);
    }

    fn unary_dispatch(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        x_in: &GpuBuf,
        g_in: Option<&GpuBuf>,
        y_out: &GpuBuf,
        n: u32,
    ) {
        let p_idx = self.make_uniform(&UnaryParams { n, scalar: 1.0, _p0: 0, _p1: 0 });
        let g_ref = match g_in {
            Some(gb) => &gb.buffer,
            None => &self.ctx.dummy_buf,
        };
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("unary_bg"),
            layout: &self.ctx.unary_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x_in.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: g_ref.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: y_out.buffer.as_entire_binding() },
            ],
        });
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(n.div_ceil(256), 1, 1);
    }

    pub fn silu_fwd(&mut self, x: &GpuBuf, y: &GpuBuf, n: u32) {
        self.unary_dispatch(&self.ctx.silu_fwd_pipeline, x, None, y, n);
    }

    pub fn silu_bwd(&mut self, pre_x: &GpuBuf, dy: &GpuBuf, dx: &GpuBuf, n: u32) {
        self.unary_dispatch(&self.ctx.silu_bwd_pipeline, pre_x, Some(dy), dx, n);
    }

    pub fn tanh_fwd(&mut self, x: &GpuBuf, y: &GpuBuf, n: u32) {
        self.unary_dispatch(&self.ctx.tanh_fwd_pipeline, x, None, y, n);
    }

    pub fn tanh_bwd(&mut self, y_tanh: &GpuBuf, dy: &GpuBuf, dx: &GpuBuf, n: u32) {
        self.unary_dispatch(&self.ctx.tanh_bwd_pipeline, y_tanh, Some(dy), dx, n);
    }

    pub fn gather_step_f32(
        &mut self,
        indices: &GpuU32Buf,
        src: &GpuBuf,
        dst: &GpuBuf,
        bsz: u32,
        stride: u32,
        step_offset: u32,
        dim: u32,
    ) {
        let p_idx = self.make_uniform(&GatherParams { bsz, stride, step_offset, dim });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gather_f32_bg"),
            layout: &self.ctx.gather_f32_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: indices.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: src.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dst.buffer.as_entire_binding() },
            ],
        });
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.ctx.gather_f32_pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups((bsz * dim).div_ceil(256), 1, 1);
    }

    pub fn gather_role_u32(
        &mut self,
        indices: &GpuU32Buf,
        src: &GpuU32Buf,
        dst: &GpuU32Buf,
        bsz: u32,
        stride: u32,
        step_offset: u32,
    ) {
        let p_idx = self.make_uniform(&GatherParams { bsz, stride, step_offset, dim: 1 });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gather_u32_bg"),
            layout: &self.ctx.gather_u32_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: indices.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: src.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dst.buffer.as_entire_binding() },
            ],
        });
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.ctx.gather_u32_pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(bsz.div_ceil(256), 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pack_step_input(
        &mut self,
        z_cur: &GpuBuf,
        z_goal: &GpuBuf,
        h_prev: &GpuBuf,
        roles: &GpuU32Buf,
        x_out: &GpuBuf,
        bsz: u32,
        d: u32,
        sd: u32,
        nr: u32,
        in_dim: u32,
    ) {
        let p_idx = self.make_uniform(&PackParams { bsz, d, sd, nr, in_dim, _p0: 0, _p1: 0, _p2: 0 });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pack_bg"),
            layout: &self.ctx.pack_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: z_cur.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: z_goal.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: h_prev.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: roles.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: x_out.buffer.as_entire_binding() },
            ],
        });
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.ctx.pack_pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups((bsz * in_dim).div_ceil(256), 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn unpack_step_dx(
        &mut self,
        dx: &GpuBuf,
        dz_cur: &GpuBuf,
        dh_prev: &GpuBuf,
        bsz: u32,
        d: u32,
        sd: u32,
        nr: u32,
        in_dim: u32,
    ) {
        let p_idx = self.make_uniform(&PackParams { bsz, d, sd, nr, in_dim, _p0: 0, _p1: 0, _p2: 0 });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("unpack_bg"),
            layout: &self.ctx.unpack_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: dx.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dz_cur.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dh_prev.buffer.as_entire_binding() },
            ],
        });
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.ctx.unpack_pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups((bsz * d).div_ceil(256), 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn contractive_step_fwd(
        &mut self,
        z_cur: &GpuBuf,
        delta: &GpuBuf,
        h_prev: &GpuBuf,
        h_tanh: &GpuBuf,
        z_next: &GpuBuf,
        inv_norm: &GpuBuf,
        h_next: &GpuBuf,
        bsz: u32,
        d: u32,
        alpha_h: f32,
        gamma: f32,
    ) {
        let p_idx = self.make_uniform(&StepOpParams { bsz, d, alpha_h, gamma });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("step_fwd_bg"),
            layout: &self.ctx.step_fwd_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: z_cur.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: delta.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: h_prev.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: h_tanh.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: z_next.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: inv_norm.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: h_next.buffer.as_entire_binding() },
            ],
        });
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.ctx.step_fwd_pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(bsz, 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn contractive_step_bwd(
        &mut self,
        z_next: &GpuBuf,
        inv_norm: &GpuBuf,
        dz_next: &GpuBuf,
        dh_next: &GpuBuf,
        d_delta: &GpuBuf,
        dz_cur: &GpuBuf,
        dh_tanh: &GpuBuf,
        dh_prev: &GpuBuf,
        bsz: u32,
        d: u32,
        alpha_h: f32,
        gamma: f32,
    ) {
        let p_idx = self.make_uniform(&StepOpParams { bsz, d, alpha_h, gamma });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("step_bwd_bg"),
            layout: &self.ctx.step_bwd_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: z_next.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: inv_norm.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dz_next.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: dh_next.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: d_delta.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: dz_cur.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: dh_tanh.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: dh_prev.buffer.as_entire_binding() },
            ],
        });
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.ctx.step_bwd_pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(bsz, 1, 1);
    }

    pub fn reduce_bias_grad(&mut self, dy: &GpuBuf, db: &GpuBuf, bsz: u32, out_dim: u32) {
        let p_idx = self.make_uniform(&BiasParams { bsz, out_dim, _p0: 0, _p1: 0 });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bias_red_bg"),
            layout: &self.ctx.bias_red_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: dy.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: db.buffer.as_entire_binding() },
            ],
        });
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.ctx.bias_red_pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(out_dim.div_ceil(256), 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vicreg_loss_grad_gpu(
        &mut self,
        pred: &GpuBuf,
        target: &GpuBuf,
        mean_buf: &GpuBuf,
        std_buf: &GpuBuf,
        centered_buf: &GpuBuf,
        cov_buf: &GpuBuf,
        carry_buf: &GpuBuf,
        grad_out: &GpuBuf,
        row_cos_out: &GpuBuf,
        bsz: u32,
        d: u32,
        sim_w: f32,
        var_w: f32,
        cov_w: f32,
        std_target: f32,
        add_carry: bool,
    ) {
        let p_idx = self.make_uniform(&VicregParams {
            bsz,
            d,
            sim_w,
            var_w,
            cov_w,
            std_target,
            add_carry: u32::from(add_carry),
            _p0: 0,
        });

        // Pass A: mean, std, centered
        let bg_s = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vicreg_stats_bg"),
            layout: &self.ctx.vicreg_stats_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: pred.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: mean_buf.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: std_buf.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: centered_buf.buffer.as_entire_binding() },
            ],
        });
        {
            let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.ctx.vicreg_stats_pipe);
            pass.set_bind_group(0, &bg_s, &[]);
            pass.dispatch_workgroups(d.div_ceil(256), 1, 1);
        }

        // Pass B: off-diagonal cov[D, D]
        let bg_c = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vicreg_cov_bg"),
            layout: &self.ctx.vicreg_cov_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: centered_buf.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cov_buf.buffer.as_entire_binding() },
            ],
        });
        {
            let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.ctx.vicreg_cov_pipe);
            pass.set_bind_group(0, &bg_c, &[]);
            pass.dispatch_workgroups(d.div_ceil(16), d.div_ceil(16), 1);
        }

        // Pass C: exact grad + row cosine
        let bg_g = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vicreg_grad_bg"),
            layout: &self.ctx.vicreg_grad_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: pred.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: target.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: std_buf.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: centered_buf.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: cov_buf.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: carry_buf.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: grad_out.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: row_cos_out.buffer.as_entire_binding() },
            ],
        });
        {
            let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.ctx.vicreg_grad_pipe);
            pass.set_bind_group(0, &bg_g, &[]);
            pass.dispatch_workgroups(bsz, 1, 1);
        }
    }

    pub fn softmax_ce_grad_gpu(
        &mut self,
        logits: &GpuBuf,
        targets: &GpuU32Buf,
        grad_out: &GpuBuf,
        bsz: u32,
        n_classes: u32,
        weight: f32,
    ) {
        let p_idx = self.make_uniform(&CeParams { bsz, n_classes, weight, _p0: 0 });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("softmax_ce_bg"),
            layout: &self.ctx.softmax_ce_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: logits.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: targets.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: grad_out.buffer.as_entire_binding() },
            ],
        });
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.ctx.softmax_ce_pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(bsz.div_ceil(64), 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn adamw_step(
        &mut self,
        param: &GpuBuf,
        grad: &GpuBuf,
        m: &GpuBuf,
        v: &GpuBuf,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        step: u32,
        grad_scale: f32,
    ) {
        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);
        let p_idx = self.make_uniform(&AdamWParams {
            n: param.len as u32,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            bc1,
            bc2,
            grad_scale,
            _p0: 0,
            _p1: 0,
            _p2: 0,
        });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("adamw_bg"),
            layout: &self.ctx.adamw_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: param.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: grad.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: m.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: v.buffer.as_entire_binding() },
            ],
        });
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.ctx.adamw_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups((param.len as u32).div_ceil(256), 1, 1);
    }

    // --- Native Mamba-130M WGSL Dispatch Helpers ---

    pub fn rmsnorm_fwd(&mut self, x: &GpuBuf, w: &GpuBuf, y: &GpuBuf, inv_rms: &GpuBuf, seq_len: u32, d_model: u32, eps: f32) {
        let p_idx = self.make_uniform(&RmsParams { seq_len, d_model, eps, _p0: 0 });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rmsnorm_fwd_bg"),
            layout: &self.ctx.rmsnorm_fwd_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: w.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: y.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: inv_rms.buffer.as_entire_binding() },
            ],
        });
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.ctx.rmsnorm_fwd_pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(seq_len, 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd(&mut self, x: &GpuBuf, w: &GpuBuf, inv_rms: &GpuBuf, dy: &GpuBuf, dx_acc: &GpuBuf, seq_len: u32, d_model: u32, eps: f32) {
        let p_idx = self.make_uniform(&RmsParams { seq_len, d_model, eps, _p0: 0 });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rmsnorm_bwd_bg"),
            layout: &self.ctx.rmsnorm_bwd_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: w.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: inv_rms.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: dy.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: dx_acc.buffer.as_entire_binding() },
            ],
        });
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.ctx.rmsnorm_bwd_pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(seq_len, 1, 1);
    }

    pub fn split_in_proj(&mut self, xz: &GpuBuf, x: &GpuBuf, z: &GpuBuf, seq_len: u32, d_inner: u32) {
        let p_idx = self.make_uniform(&SplitParams { seq_len, d_inner, dt_rank: 48, d_state: 16 });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("split_in_bg"),
            layout: &self.ctx.split_in_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: xz.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: x.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: z.buffer.as_entire_binding() },
            ],
        });
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.ctx.split_in_pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups((seq_len * d_inner).div_ceil(256), 1, 1);
    }

    pub fn merge_in_proj_bwd(&mut self, dx: &GpuBuf, dz: &GpuBuf, dxz: &GpuBuf, seq_len: u32, d_inner: u32) {
        let p_idx = self.make_uniform(&SplitParams { seq_len, d_inner, dt_rank: 48, d_state: 16 });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("merge_in_bg"),
            layout: &self.ctx.merge_in_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: dx.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dz.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dxz.buffer.as_entire_binding() },
            ],
        });
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.ctx.merge_in_pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups((seq_len * d_inner).div_ceil(256), 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_silu_fwd(&mut self, x: &GpuBuf, w: &GpuBuf, b: &GpuBuf, pre: &GpuBuf, out: &GpuBuf, seq_len: u32, d_inner: u32, k_size: u32) {
        let p_idx = self.make_uniform(&ConvParams { seq_len, d_inner, k_size, _p0: 0 });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("conv_fwd_bg"),
            layout: &self.ctx.conv_fwd_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: w.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: pre.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: out.buffer.as_entire_binding() },
            ],
        });
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.ctx.conv_fwd_pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups((seq_len * d_inner).div_ceil(256), 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_silu_bwd(&mut self, pre: &GpuBuf, w: &GpuBuf, dout: &GpuBuf, dx: &GpuBuf, seq_len: u32, d_inner: u32, k_size: u32) {
        let p_idx = self.make_uniform(&ConvParams { seq_len, d_inner, k_size, _p0: 0 });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("conv_bwd_bg"),
            layout: &self.ctx.conv_bwd_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: pre.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: w.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dout.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: dx.buffer.as_entire_binding() },
            ],
        });
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.ctx.conv_bwd_pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups((seq_len * d_inner).div_ceil(256), 1, 1);
    }

    pub fn conv1d_step_silu(&mut self, x: &GpuBuf, w: &GpuBuf, b: &GpuBuf, state: &GpuBuf, out: &GpuBuf, d_inner: u32) {
        let p_idx = self.make_uniform(&ConvParams { seq_len: 1, d_inner, k_size: 4, _p0: 0 });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("conv_step_bg"),
            layout: &self.ctx.conv_step_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: w.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: state.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: out.buffer.as_entire_binding() },
            ],
        });
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.ctx.conv_step_pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(d_inner.div_ceil(256), 1, 1);
    }

    pub fn split_x_proj(&mut self, xp: &GpuBuf, dt: &GpuBuf, b_out: &GpuBuf, c_out: &GpuBuf, seq_len: u32, dt_rank: u32, d_state: u32) {
        let p_idx = self.make_uniform(&SplitParams { seq_len, d_inner: 1536, dt_rank, d_state });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("split_xp_bg"),
            layout: &self.ctx.split_xp_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: xp.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dt.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b_out.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: c_out.buffer.as_entire_binding() },
            ],
        });
        let total = seq_len * (dt_rank + 2 * d_state);
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.ctx.split_xp_pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(total.div_ceil(256), 1, 1);
    }

    pub fn merge_x_proj_bwd(&mut self, ddt: &GpuBuf, db: &GpuBuf, dc: &GpuBuf, dxp: &GpuBuf, seq_len: u32, dt_rank: u32, d_state: u32) {
        let p_idx = self.make_uniform(&SplitParams { seq_len, d_inner: 1536, dt_rank, d_state });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("merge_xp_bg"),
            layout: &self.ctx.merge_xp_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ddt.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: db.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dc.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: dxp.buffer.as_entire_binding() },
            ],
        });
        let total = seq_len * (dt_rank + 2 * d_state);
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.ctx.merge_xp_pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(total.div_ceil(256), 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn selective_ssm_fwd(
        &mut self,
        u: &GpuBuf,
        dt_raw: &GpuBuf,
        b_mat: &GpuBuf,
        c_mat: &GpuBuf,
        z: &GpuBuf,
        a_log: &GpuBuf,
        d_vec: &GpuBuf,
        y_out: &GpuBuf,
        h_all: &GpuBuf,
        seq_len: u32,
        d_inner: u32,
        save_states: u32,
    ) {
        let p_idx = self.make_uniform(&SsmParams { seq_len, d_inner, d_state: 16, save_states });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ssm_fwd_bg"),
            layout: &self.ctx.ssm_fwd_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: u.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dt_raw.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b_mat.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: c_mat.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: z.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: a_log.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: d_vec.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: y_out.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: h_all.buffer.as_entire_binding() },
            ],
        });
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.ctx.ssm_fwd_pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(d_inner.div_ceil(128), 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn selective_ssm_bwd(
        &mut self,
        u: &GpuBuf,
        dt_raw: &GpuBuf,
        b_mat: &GpuBuf,
        c_mat: &GpuBuf,
        z: &GpuBuf,
        a_log: &GpuBuf,
        d_vec: &GpuBuf,
        dy: &GpuBuf,
        h_all: &GpuBuf,
        du: &GpuBuf,
        ddt_raw: &GpuBuf,
        dz: &GpuBuf,
        db_full: &GpuBuf,
        db_out: &GpuBuf,
        dc_out: &GpuBuf,
        seq_len: u32,
        d_inner: u32,
    ) {
        let p_idx = self.make_uniform(&SsmParams { seq_len, d_inner, d_state: 16, save_states: 1 });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ssm_bwd_bg"),
            layout: &self.ctx.ssm_bwd_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: u.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dt_raw.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b_mat.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: c_mat.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: z.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: a_log.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: d_vec.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: dy.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: h_all.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: du.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: ddt_raw.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: dz.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 13, resource: db_full.buffer.as_entire_binding() },
            ],
        });
        {
            let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.ctx.ssm_bwd_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(d_inner.div_ceil(128), 1, 1);
        }

        let rbg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ssm_red_bg"),
            layout: &self.ctx.ssm_red_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: db_full.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dy.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: z.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: h_all.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: db_out.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: dc_out.buffer.as_entire_binding() },
            ],
        });
        {
            let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.ctx.ssm_red_pipe);
            pass.set_bind_group(0, &rbg, &[]);
            pass.dispatch_workgroups(seq_len * 16, 1, 1);
        }
    }

    pub fn residual_add(&mut self, a: &GpuBuf, b: &GpuBuf, y: &GpuBuf, n: u32) {
        let p_idx = self.make_uniform(&AddParams { n, _p0: 0, _p1: 0, _p2: 0 });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("res_add_bg"),
            layout: &self.ctx.res_add_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: a.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: y.buffer.as_entire_binding() },
            ],
        });
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.ctx.res_add_pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(n.div_ceil(256), 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vocab_ce_loss_grad(&mut self, logits: &GpuBuf, targets: &GpuI32Buf, dlogits: &GpuBuf, losses: &GpuBuf, seq_len: u32, vocab: u32, inv_valid: f32, onset_pos: u32) {
        let p_idx = self.make_uniform(&VocabCeParams { seq_len, vocab, inv_valid, _p0: onset_pos });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vocab_ce_bg"),
            layout: &self.ctx.vocab_ce_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self._keep_alive[p_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: logits.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: targets.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dlogits.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: losses.buffer.as_entire_binding() },
            ],
        });
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.ctx.vocab_ce_pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(seq_len, 1, 1);
    }

    pub fn submit(self) {
        self.ctx.queue.submit(Some(self.encoder.finish()));
    }
}
