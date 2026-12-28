//! Cross-platform `wgpu` (Metal / Vulkan / DX12) GPU Compute DAG Evaluator.
//! Features:
//! - Persistent `OnceLock<GpuContext>` (zero repeated device/shader init across runs)
//! - Single unified BindGroupLayout + dynamic uniform offsets
//! - Topological GPU buffer liveness pooling (minimal VRAM footprint even at 4K)
//! - Exact periodic Jump Flooding Algorithm (JFA) for 2D Euclidean Bevel on GPU
//! - Packed f16 RGBA (vec2<u32>) for 2x memory bandwidth + full f32 scalar height precision

#[cfg(feature = "gpu")]
mod inner {
    use crate::dsl::{ArgVal, MaterialGraph, NodeDef};
    use crate::image::{ColorBuf, NormalFormat, PbrMaps, ScalarBuf};
    use std::collections::{HashMap, HashSet};
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    const UNIFORM_STRIDE: u64 = 512; // >= 336 bytes and aligned to 256-byte min_uniform_buffer_offset_alignment

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GpuParams {
        dims: [u32; 4],
        u_extra: [u32; 4],
        p0: [f32; 4],
        p1: [f32; 4],
        p2: [f32; 4],
        stops: [[f32; 4]; 16],
    }

    impl Default for GpuParams {
        fn default() -> Self {
            Self {
                dims: [0; 4],
                u_extra: [0; 4],
                p0: [0.0; 4],
                p1: [0.0; 4],
                p2: [0.0; 4],
                stops: [[0.0; 4]; 16],
            }
        }
    }

    const GPU_PARAMS_BYTES: usize = 336;
    const _: () = assert!(std::mem::size_of::<GpuParams>() == GPU_PARAMS_BYTES);

    impl GpuParams {
        fn write_le_bytes(&self, dst: &mut [u8]) {
            let mut off = 0usize;
            for v in self.dims {
                dst[off..off + 4].copy_from_slice(&v.to_le_bytes());
                off += 4;
            }
            for v in self.u_extra {
                dst[off..off + 4].copy_from_slice(&v.to_le_bytes());
                off += 4;
            }
            for arr in [self.p0, self.p1, self.p2] {
                for v in arr {
                    dst[off..off + 4].copy_from_slice(&v.to_le_bytes());
                    off += 4;
                }
            }
            for stop in self.stops {
                for v in stop {
                    dst[off..off + 4].copy_from_slice(&v.to_le_bytes());
                    off += 4;
                }
            }
        }
    }

    fn f32_slice_to_le_bytes(data: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(data.len() * 4);
        for &v in data {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn le_bytes_to_f32_vec(raw: &[u8], n_px: usize) -> Vec<f32> {
        raw.chunks_exact(4)
            .take(n_px)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    struct CachedBuffers {
        w: u32,
        h: u32,
        s_bufs: Vec<wgpu::Buffer>,
        c_bufs: Vec<wgpu::Buffer>,
        st_alb: wgpu::Buffer,
        st_nrm: wgpu::Buffer,
        st_rma: wgpu::Buffer,
        st_hgt: wgpu::Buffer,
        st_emi: Option<wgpu::Buffer>,
        st_cc: Option<wgpu::Buffer>,
        st_bn: Option<wgpu::Buffer>,
        st_aniso: Option<wgpu::Buffer>,
        st_sss: Option<wgpu::Buffer>,
        st_op: Option<wgpu::Buffer>,
    }

    struct GpuContext {
        device: wgpu::Device,
        queue: wgpu::Queue,
        backend_name: String,
        bgl: wgpu::BindGroupLayout,
        pl: wgpu::PipelineLayout,
        shader: wgpu::ShaderModule,
        pipelines: Mutex<HashMap<&'static str, wgpu::ComputePipeline>>,
        buf_cache: Mutex<Option<CachedBuffers>>,
        dummy_s_ro: wgpu::Buffer,
        dummy_s_rw: wgpu::Buffer,
        dummy_c_ro: wgpu::Buffer,
        dummy_c_rw: wgpu::Buffer,
    }

    static GPU_CTX: OnceLock<Result<GpuContext, String>> = OnceLock::new();

    fn get_ctx() -> Result<&'static GpuContext, String> {
        GPU_CTX
            .get_or_init(|| {
                let instance = wgpu::Instance::new(
                    wgpu::InstanceDescriptor::new_without_display_handle(),
                );
                let adapter = pollster::block_on(instance.request_adapter(
                    &wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        compatible_surface: None,
                        force_fallback_adapter: false,
                        ..Default::default()
                    },
                ))
                .map_err(|e| format!("no GPU adapter: {e:?}"))?;

                let info = adapter.get_info();
                let backend_name = format!("gpu-{:?}", info.backend).to_ascii_lowercase();
                let limits = adapter.limits();

                let (device, queue) = pollster::block_on(adapter.request_device(
                    &wgpu::DeviceDescriptor {
                        label: Some("rugor-gpu"),
                        required_features: wgpu::Features::empty(),
                        required_limits: limits,
                        ..Default::default()
                    },
                ))
                .map_err(|e| format!("request_device failed: {e}"))?;

                let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("rugor-bgl"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: true,
                                min_binding_size: std::num::NonZeroU64::new(
                                    std::mem::size_of::<GpuParams>() as u64,
                                ),
                            },
                            count: None,
                        },
                        storage_entry(1, true),
                        storage_entry(2, true),
                        storage_entry(3, true),
                        storage_entry(4, true),
                        storage_entry(5, true),
                        storage_entry(6, false),
                        storage_entry(7, false),
                    ],
                });

                let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("rugor-pl"),
                    bind_group_layouts: &[Some(&bgl)],
                    immediate_size: 0,
                });

                let _guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
                let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("rugor-wgsl"),
                    source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
                });
                if let Some(err) = pollster::block_on(_guard.pop()) {
                    let info = pollster::block_on(shader.get_compilation_info());
                    let mut detail = format!("WGSL shader error: {err}");
                    for m in &info.messages {
                        detail.push_str(&format!("\n  {:?}: {}", m.location, m.message));
                    }
                    return Err(detail);
                }

                let mk_dummy = |lbl: &str| {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(lbl),
                        size: 16,
                        usage: wgpu::BufferUsages::STORAGE,
                        mapped_at_creation: false,
                    })
                };
                let dummy_s_ro = mk_dummy("dummy-s-ro");
                let dummy_s_rw = mk_dummy("dummy-s-rw");
                let dummy_c_ro = mk_dummy("dummy-c-ro");
                let dummy_c_rw = mk_dummy("dummy-c-rw");

                Ok(GpuContext {
                    device,
                    queue,
                    backend_name,
                    bgl,
                    pl,
                    shader,
                    pipelines: Mutex::new(HashMap::new()),
                    buf_cache: Mutex::new(None),
                    dummy_s_ro,
                    dummy_s_rw,
                    dummy_c_ro,
                    dummy_c_rw,
                })
            })
            .as_ref()
            .map_err(|e| e.clone())
    }

    fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    impl GpuContext {
        fn get_pipeline(&self, entry: &'static str) -> wgpu::ComputePipeline {
            let mut map = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(p) = map.get(entry) {
                return p.clone();
            }
            let pipe = self
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&self.pl),
                    module: &self.shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                });
            map.insert(entry, pipe.clone());
            pipe
        }
    }

    #[derive(Clone, Copy)]
    enum SlotKind {
        Scalar,
        Color,
    }

    #[derive(Clone, Copy)]
    struct NodeSlot {
        kind: SlotKind,
        pool_idx: usize,
    }

    struct DispatchSpec {
        entry: &'static str,
        params: GpuParams,
        in_s0: Option<usize>,
        in_s1: Option<usize>,
        in_s2: Option<usize>,
        in_c0: Option<usize>,
        in_c1: Option<usize>,
        out_s: Option<usize>,
        out_c: Option<usize>,
    }

    enum FloodFillOpKind {
        Random { min_v: f32, max_v: f32, seed: u32 },
        Gradient { angle_deg: f32, angle_var: f32, min_v: f32, max_v: f32, seed: u32 },
        Bbox { mode: String, invert: bool },
    }

    enum GpuStep {
        Dispatch(Box<DispatchSpec>),
        UploadScalar { dst_s: usize, data: Vec<f32> },
        UploadColor { dst_c: usize, data: Vec<[f32; 4]> },
        FloodFill {
            src_s: usize,
            dst_s: usize,
            threshold: f32,
            connect_8: bool,
            kind: FloodFillOpKind,
        },
        AutoLevels {
            src: NodeSlot,
            dst: NodeSlot,
            low_clip: f32,
            high_clip: f32,
        },
    }

    impl GpuStep {
        #[inline]
        fn dispatch(spec: DispatchSpec) -> Self {
            GpuStep::Dispatch(Box::new(spec))
        }
    }

    struct PoolTracker {
        scalar_total: usize,
        scalar_free: Vec<usize>,
        color_total: usize,
        color_free: Vec<usize>,
    }

    impl PoolTracker {
        fn new() -> Self {
            Self {
                scalar_total: 0,
                scalar_free: Vec::new(),
                color_total: 0,
                color_free: Vec::new(),
            }
        }

        fn alloc_s(&mut self) -> usize {
            if let Some(i) = self.scalar_free.pop() {
                i
            } else {
                let i = self.scalar_total;
                self.scalar_total += 1;
                i
            }
        }

        fn free_s(&mut self, i: usize) {
            self.scalar_free.push(i);
        }

        fn alloc_c(&mut self) -> usize {
            if let Some(i) = self.color_free.pop() {
                i
            } else {
                let i = self.color_total;
                self.color_total += 1;
                i
            }
        }

        fn free_c(&mut self, i: usize) {
            self.color_free.push(i);
        }
    }

    pub fn is_available() -> bool {
        get_ctx().is_ok()
    }

    pub fn backend_label() -> String {
        match get_ctx() {
            Ok(c) => c.backend_name.clone(),
            Err(_) => "cpu-simd".to_string(),
        }
    }

    /// Evaluate the full PBR node graph natively on GPU using `wgpu` Metal/Vulkan/DX12 compute.
    pub fn evaluate_gpu(
        graph: &MaterialGraph,
        res_override: Option<u32>,
    ) -> Result<PbrMaps, String> {
        evaluate_gpu_dims(graph, res_override.map(|r| (r, r)))
    }

    /// Evaluate the full PBR node graph on GPU with optional non-square `(width, height)` override.
    pub fn evaluate_gpu_dims(
        graph: &MaterialGraph,
        dims_override: Option<(u32, u32)>,
    ) -> Result<PbrMaps, String> {
        let ctx = get_ctx()?;
        let t0 = Instant::now();

        let order = graph.topo_order()?;
        let (w, h) = dims_override.unwrap_or((graph.width, graph.height));
        let live = graph.live_nodes();

        // Filter topological order to live nodes
        let active_indices: Vec<usize> = order
            .into_iter()
            .filter(|&idx| live.contains(&graph.nodes[idx].id))
            .collect();

        // Compute last consumer step for buffer liveness pooling
        let mut out_ids: HashSet<&str> = [
            graph.output.albedo.as_str(),
            graph.output.normal.as_str(),
            graph.output.roughness.as_str(),
            graph.output.metallic.as_str(),
            graph.output.height.as_str(),
            graph.output.ao.as_str(),
        ]
        .into_iter()
        .collect();
        if let Some(ref em) = graph.output.emissive {
            out_ids.insert(em.as_str());
        }
        if let Some(ref cc) = graph.output.clearcoat {
            out_ids.insert(cc.as_str());
        }
        if let Some(ref bn) = graph.output.bent_normal {
            out_ids.insert(bn.as_str());
        }
        if let Some(ref an) = graph.output.anisotropy {
            out_ids.insert(an.as_str());
        }
        if let Some(ref sss) = graph.output.subsurface {
            out_ids.insert(sss.as_str());
        }
        if let Some(ref op) = graph.output.opacity {
            out_ids.insert(op.as_str());
        }

        let mut last_use: HashMap<&str, usize> = HashMap::new();
        for (step, &node_idx) in active_indices.iter().enumerate() {
            for dep in graph.nodes[node_idx].input_refs() {
                last_use.insert(dep, step);
            }
        }
        for &oid in &out_ids {
            last_use.insert(oid, usize::MAX);
        }

        // Plan all dispatches, host uploads (image_input), and torus flood_fill steps
        let mut pool = PoolTracker::new();
        let mut slots: HashMap<String, NodeSlot> = HashMap::new();
        let mut steps: Vec<GpuStep> = Vec::with_capacity(active_indices.len() + 12);

        for (step, &node_idx) in active_indices.iter().enumerate() {
            let node = &graph.nodes[node_idx];
            let slot = plan_node(
                node,
                w,
                h,
                graph.seed,
                graph.normal_format,
                &slots,
                &mut pool,
                &mut steps,
            )?;
            slots.insert(node.id.clone(), slot);

            // Release dead intermediate buffers immediately after their last consumer
            for dep in node.input_refs() {
                if last_use.get(dep).copied() == Some(step)
                    && let Some(s) = slots.get(dep)
                {
                    match s.kind {
                        SlotKind::Scalar => pool.free_s(s.pool_idx),
                        SlotKind::Color => pool.free_c(s.pool_idx),
                    }
                }
            }
        }

        // Ensure final outputs have the right types (Color for albedo/normal, Scalar for r/m/h/ao)
        let ensure_color = |id: &str,
                            slots: &HashMap<String, NodeSlot>,
                            pool: &mut PoolTracker,
                            steps: &mut Vec<GpuStep>|
         -> Result<usize, String> {
            let s = slots.get(id).ok_or_else(|| format!("missing output '{id}'"))?;
            match s.kind {
                SlotKind::Color => Ok(s.pool_idx),
                SlotKind::Scalar => {
                    let out_c = pool.alloc_c();
                    let params = GpuParams {
                        dims: [w, h, 0, 0],
                        ..Default::default()
                    };
                    steps.push(GpuStep::dispatch(DispatchSpec {
                        entry: "op_scalar_to_color",
                        params,
                        in_s0: Some(s.pool_idx),
                        in_s1: None,
                        in_s2: None,
                        in_c0: None,
                        in_c1: None,
                        out_s: None,
                        out_c: Some(out_c),
                    }));
                    Ok(out_c)
                }
            }
        };

        let ensure_scalar = |id: &str,
                             slots: &HashMap<String, NodeSlot>,
                             pool: &mut PoolTracker,
                             steps: &mut Vec<GpuStep>|
         -> Result<usize, String> {
            let s = slots.get(id).ok_or_else(|| format!("missing output '{id}'"))?;
            match s.kind {
                SlotKind::Scalar => Ok(s.pool_idx),
                SlotKind::Color => {
                    let out_s = pool.alloc_s();
                    let params = GpuParams {
                        dims: [w, h, 0, 0],
                        ..Default::default()
                    };
                    steps.push(GpuStep::dispatch(DispatchSpec {
                        entry: "op_color_to_scalar",
                        params,
                        in_s0: None,
                        in_s1: None,
                        in_s2: None,
                        in_c0: Some(s.pool_idx),
                        in_c1: None,
                        out_s: Some(out_s),
                        out_c: None,
                    }));
                    Ok(out_s)
                }
            }
        };

        let alb_c = ensure_color(&graph.output.albedo, &slots, &mut pool, &mut steps)?;
        let nrm_c = ensure_color(&graph.output.normal, &slots, &mut pool, &mut steps)?;
        let rgh_s = ensure_scalar(&graph.output.roughness, &slots, &mut pool, &mut steps)?;
        let met_s = ensure_scalar(&graph.output.metallic, &slots, &mut pool, &mut steps)?;
        let hgt_s = ensure_scalar(&graph.output.height, &slots, &mut pool, &mut steps)?;
        let ao_s = ensure_scalar(&graph.output.ao, &slots, &mut pool, &mut steps)?;
        let emi_c = match graph.output.emissive {
            Some(ref id) => Some(ensure_color(id, &slots, &mut pool, &mut steps)?),
            None => None,
        };
        let cc_s = match graph.output.clearcoat {
            Some(ref id) => Some(ensure_scalar(id, &slots, &mut pool, &mut steps)?),
            None => None,
        };
        let bn_c = match graph.output.bent_normal {
            Some(ref id) => Some(ensure_color(id, &slots, &mut pool, &mut steps)?),
            None => None,
        };
        let an_s = match graph.output.anisotropy {
            Some(ref id) => Some(ensure_scalar(id, &slots, &mut pool, &mut steps)?),
            None => None,
        };
        let sss_s = match graph.output.subsurface {
            Some(ref id) => Some(ensure_scalar(id, &slots, &mut pool, &mut steps)?),
            None => None,
        };
        let op_s = match graph.output.opacity {
            Some(ref id) => Some(ensure_scalar(id, &slots, &mut pool, &mut steps)?),
            None => None,
        };

        // Pack (roughness, metallic, ao) into one compact f16 RGBA buffer for fast 4K readback!
        let rma_c = pool.alloc_c();
        {
            let params = GpuParams {
                dims: [w, h, 0, 0],
                ..Default::default()
            };
            steps.push(GpuStep::dispatch(DispatchSpec {
                entry: "op_pack_rmah",
                params,
                in_s0: Some(rgh_s),
                in_s1: Some(met_s),
                in_s2: Some(ao_s),
                in_c0: None,
                in_c1: None,
                out_s: None,
                out_c: Some(rma_c),
            }));
        }

        // Reuse or grow persistent GPU buffer pool for current resolution (eliminates Metal alloc/page-fault stalls!)
        let px_count = (w as u64) * (h as u64);
        let s_bytes = px_count * 4;
        let c_bytes = px_count * 8;

        // Guard against 8K+ buffer allocations exceeding adapter storage binding / buffer limits
        let dev_limits = ctx.device.limits();
        if c_bytes > dev_limits.max_storage_buffer_binding_size
            || c_bytes > dev_limits.max_buffer_size
        {
            return Err(format!(
                "resolution {w}x{h} requires {} MiB storage binding (adapter max {} MiB); falling back to CPU SIMD",
                c_bytes / (1024 * 1024),
                dev_limits.max_storage_buffer_binding_size / (1024 * 1024)
            ));
        }

        let mk_staging = |label: &str, size: u64| {
            ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        };

        let mut cache_guard = ctx.buf_cache.lock().unwrap_or_else(|e| e.into_inner());
        let need_rebuild = match cache_guard.as_ref() {
            Some(c) => c.w != w || c.h != h,
            None => true,
        };
        if need_rebuild {
            *cache_guard = Some(CachedBuffers {
                w,
                h,
                s_bufs: Vec::new(),
                c_bufs: Vec::new(),
                st_alb: mk_staging("st-albedo", c_bytes),
                st_nrm: mk_staging("st-normal", c_bytes),
                st_rma: mk_staging("st-rma", c_bytes),
                st_hgt: mk_staging("st-height", s_bytes),
                st_emi: None,
                st_cc: None,
                st_bn: None,
                st_aniso: None,
                st_sss: None,
                st_op: None,
            });
        }
        let cached = cache_guard
            .as_mut()
            .ok_or_else(|| "gpu buffer cache missing".to_string())?;
        if emi_c.is_some() && cached.st_emi.is_none() {
            cached.st_emi = Some(mk_staging("st-emissive", c_bytes));
        }
        if cc_s.is_some() && cached.st_cc.is_none() {
            cached.st_cc = Some(mk_staging("st-clearcoat", s_bytes));
        }
        if bn_c.is_some() && cached.st_bn.is_none() {
            cached.st_bn = Some(mk_staging("st-bent-normal", c_bytes));
        }
        if an_s.is_some() && cached.st_aniso.is_none() {
            cached.st_aniso = Some(mk_staging("st-anisotropy", s_bytes));
        }
        if sss_s.is_some() && cached.st_sss.is_none() {
            cached.st_sss = Some(mk_staging("st-subsurface", s_bytes));
        }
        if op_s.is_some() && cached.st_op.is_none() {
            cached.st_op = Some(mk_staging("st-opacity", s_bytes));
        }
        while cached.s_bufs.len() < pool.scalar_total {
            let i = cached.s_bufs.len();
            cached.s_bufs.push(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("pool-s-{i}")),
                size: s_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        while cached.c_bufs.len() < pool.color_total {
            let i = cached.c_bufs.len();
            cached.c_bufs.push(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("pool-c-{i}")),
                size: c_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let s_bufs = &cached.s_bufs;
        let c_bufs = &cached.c_bufs;
        let st_alb = &cached.st_alb;
        let st_nrm = &cached.st_nrm;
        let st_rma = &cached.st_rma;
        let st_hgt = &cached.st_hgt;
        let st_emi = cached.st_emi.as_ref();
        let st_cc = cached.st_cc.as_ref();
        let st_bn = cached.st_bn.as_ref();
        let st_aniso = cached.st_aniso.as_ref();
        let st_sss = cached.st_sss.as_ref();
        let st_op = cached.st_op.as_ref();

        // Pack all dispatch uniforms into ONE contiguous buffer
        let dispatch_count = steps
            .iter()
            .filter(|s| matches!(s, GpuStep::Dispatch(_)))
            .count();
        let mut uni_bytes = vec![0u8; (dispatch_count.max(1) as u64 * UNIFORM_STRIDE) as usize];
        let mut u_cursor = 0usize;
        for step in &steps {
            if let GpuStep::Dispatch(d) = step {
                let off = u_cursor * UNIFORM_STRIDE as usize;
                d.params.write_le_bytes(&mut uni_bytes[off..off + GPU_PARAMS_BYTES]);
                u_cursor += 1;
            }
        }
        let uni_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rugor-uniforms"),
            size: uni_bytes.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.queue.write_buffer(&uni_buf, 0, &uni_bytes);

        // Execute DAG in minimal command-encoder segments (single encoder when no flood_fill/upload barriers)
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rugor-dag"),
            });
        let mut has_pending_dispatches = false;
        let mut ff_cache: HashMap<(usize, u32, bool), crate::cpu::filters::FloodFillField> =
            HashMap::new();
        let mut dispatch_idx = 0u32;

        let wg_x = w.div_ceil(16);
        let wg_y = h.div_ceil(16);

        for step in &steps {
            match step {
                GpuStep::Dispatch(d) => {
                    if let Some(os) = d.out_s {
                        ff_cache.retain(|&(src_i, _, _), _| src_i != os);
                    }
                    let pipe = ctx.get_pipeline(d.entry);
                    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &ctx.bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &uni_buf,
                                    offset: 0,
                                    size: std::num::NonZeroU64::new(
                                        std::mem::size_of::<GpuParams>() as u64,
                                    ),
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: d
                                    .in_s0
                                    .map(|idx| s_bufs[idx].as_entire_binding())
                                    .unwrap_or_else(|| ctx.dummy_s_ro.as_entire_binding()),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: d
                                    .in_s1
                                    .map(|idx| s_bufs[idx].as_entire_binding())
                                    .unwrap_or_else(|| ctx.dummy_s_ro.as_entire_binding()),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: d
                                    .in_s2
                                    .map(|idx| s_bufs[idx].as_entire_binding())
                                    .unwrap_or_else(|| ctx.dummy_s_ro.as_entire_binding()),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: d
                                    .in_c0
                                    .map(|idx| c_bufs[idx].as_entire_binding())
                                    .unwrap_or_else(|| ctx.dummy_c_ro.as_entire_binding()),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: d
                                    .in_c1
                                    .map(|idx| c_bufs[idx].as_entire_binding())
                                    .unwrap_or_else(|| ctx.dummy_c_ro.as_entire_binding()),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: d
                                    .out_s
                                    .map(|idx| s_bufs[idx].as_entire_binding())
                                    .unwrap_or_else(|| ctx.dummy_s_rw.as_entire_binding()),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: d
                                    .out_c
                                    .map(|idx| c_bufs[idx].as_entire_binding())
                                    .unwrap_or_else(|| ctx.dummy_c_rw.as_entire_binding()),
                            },
                        ],
                    });

                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(d.entry),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&pipe);
                    pass.set_bind_group(0, &bg, &[dispatch_idx * (UNIFORM_STRIDE as u32)]);
                    pass.dispatch_workgroups(wg_x, wg_y, 1);
                    dispatch_idx += 1;
                    has_pending_dispatches = true;
                }
                GpuStep::UploadScalar { dst_s, data } => {
                    if has_pending_dispatches {
                        ctx.queue.submit(std::iter::once(encoder.finish()));
                        encoder = ctx
                            .device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("rugor-dag-seg"),
                            });
                        has_pending_dispatches = false;
                    }
                    let bytes = f32_slice_to_le_bytes(data);
                    ctx.queue.write_buffer(&s_bufs[*dst_s], 0, &bytes);
                    ff_cache.retain(|&(src_i, _, _), _| src_i != *dst_s);
                }
                GpuStep::UploadColor { dst_c, data } => {
                    if has_pending_dispatches {
                        ctx.queue.submit(std::iter::once(encoder.finish()));
                        encoder = ctx
                            .device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("rugor-dag-seg"),
                            });
                        has_pending_dispatches = false;
                    }
                    let packed = pack_f16_rgba(data);
                    ctx.queue.write_buffer(&c_bufs[*dst_c], 0, &packed);
                }
                GpuStep::FloodFill {
                    src_s,
                    dst_s,
                    threshold,
                    connect_8,
                    kind,
                } => {
                    let key = (*src_s, threshold.to_bits(), *connect_8);
                    if let std::collections::hash_map::Entry::Vacant(e) = ff_cache.entry(key) {
                        // Flush pending GPU dispatches + copy src scalar buffer to st_hgt staging buffer
                        encoder.copy_buffer_to_buffer(&s_bufs[*src_s], 0, st_hgt, 0, s_bytes);
                        ctx.queue.submit(std::iter::once(encoder.finish()));
                        encoder = ctx
                            .device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("rugor-dag-seg"),
                            });
                        has_pending_dispatches = false;

                        let sl = st_hgt.slice(..);
                        sl.map_async(wgpu::MapMode::Read, |_| {});
                        ctx.device
                            .poll(wgpu::PollType::wait_indefinitely())
                            .map_err(|e| format!("gpu flood_fill poll failed: {e}"))?;
                        let view = sl
                            .get_mapped_range()
                            .map_err(|e| format!("gpu flood_fill map failed: {e}"))?;
                        let n_px = (w as usize) * (h as usize);
                        let host_s = le_bytes_to_f32_vec(&view, n_px);
                        drop(view);
                        st_hgt.unmap();

                        let src_buf = ScalarBuf {
                            width: w,
                            height: h,
                            data: host_s,
                        };
                        e.insert(crate::cpu::filters::build_flood_fill_field(
                            &src_buf,
                            *threshold,
                            *connect_8,
                        ));
                    }
                    let field = ff_cache
                        .get(&key)
                        .ok_or_else(|| "internal gpu flood_fill cache miss".to_string())?;
                    let result = match kind {
                        FloodFillOpKind::Random { min_v, max_v, seed } => {
                            crate::cpu::filters::flood_fill_random_from_field(
                                field, *min_v, *max_v, *seed,
                            )
                        }
                        FloodFillOpKind::Gradient {
                            angle_deg,
                            angle_var,
                            min_v,
                            max_v,
                            seed,
                        } => crate::cpu::filters::flood_fill_gradient_from_field(
                            field, *angle_deg, *angle_var, *min_v, *max_v, *seed,
                        ),
                        FloodFillOpKind::Bbox { mode, invert } => {
                            crate::cpu::filters::flood_fill_bbox_from_field(field, mode, *invert)
                        }
                    };
                    let out_bytes = f32_slice_to_le_bytes(&result.data);
                    ctx.queue.write_buffer(&s_bufs[*dst_s], 0, &out_bytes);
                    ff_cache.retain(|&(src_i, _, _), _| src_i != *dst_s);
                }
                GpuStep::AutoLevels {
                    src,
                    dst,
                    low_clip,
                    high_clip,
                } => {
                    let n_px = (w as usize) * (h as usize);
                    match (src.kind, dst.kind) {
                        (SlotKind::Scalar, SlotKind::Scalar) => {
                            encoder.copy_buffer_to_buffer(
                                &s_bufs[src.pool_idx],
                                0,
                                st_hgt,
                                0,
                                s_bytes,
                            );
                            ctx.queue.submit(std::iter::once(encoder.finish()));
                            encoder = ctx.device.create_command_encoder(
                                &wgpu::CommandEncoderDescriptor {
                                    label: Some("rugor-dag-seg"),
                                },
                            );
                            has_pending_dispatches = false;

                            let sl = st_hgt.slice(..);
                            sl.map_async(wgpu::MapMode::Read, |_| {});
                            ctx.device
                                .poll(wgpu::PollType::wait_indefinitely())
                                .map_err(|e| format!("gpu auto_levels poll failed: {e}"))?;
                            let view = sl
                                .get_mapped_range()
                                .map_err(|e| format!("gpu auto_levels map failed: {e}"))?;
                            let host_s = le_bytes_to_f32_vec(&view, n_px);
                            drop(view);
                            st_hgt.unmap();

                            let res = crate::cpu::filters::auto_levels(
                                &crate::image::NodeBuf::Scalar(ScalarBuf {
                                    width: w,
                                    height: h,
                                    data: host_s,
                                }),
                                *low_clip,
                                *high_clip,
                            );
                            if let crate::image::NodeBuf::Scalar(sb) = res {
                                let out_bytes = f32_slice_to_le_bytes(&sb.data);
                                ctx.queue.write_buffer(&s_bufs[dst.pool_idx], 0, &out_bytes);
                                ff_cache.retain(|&(src_i, _, _), _| src_i != dst.pool_idx);
                            }
                        }
                        (SlotKind::Color, SlotKind::Color) => {
                            encoder.copy_buffer_to_buffer(
                                &c_bufs[src.pool_idx],
                                0,
                                st_alb,
                                0,
                                c_bytes,
                            );
                            ctx.queue.submit(std::iter::once(encoder.finish()));
                            encoder = ctx.device.create_command_encoder(
                                &wgpu::CommandEncoderDescriptor {
                                    label: Some("rugor-dag-seg"),
                                },
                            );
                            has_pending_dispatches = false;

                            let sl = st_alb.slice(..);
                            sl.map_async(wgpu::MapMode::Read, |_| {});
                            ctx.device
                                .poll(wgpu::PollType::wait_indefinitely())
                                .map_err(|e| format!("gpu auto_levels color poll failed: {e}"))?;
                            let view = sl
                                .get_mapped_range()
                                .map_err(|e| format!("gpu auto_levels color map failed: {e}"))?;
                            let host_c = unpack_f16_rgba_fast(&view, n_px);
                            drop(view);
                            st_alb.unmap();

                            let res = crate::cpu::filters::auto_levels(
                                &crate::image::NodeBuf::Color(ColorBuf {
                                    width: w,
                                    height: h,
                                    data: host_c,
                                }),
                                *low_clip,
                                *high_clip,
                            );
                            if let crate::image::NodeBuf::Color(cb) = res {
                                let packed = pack_f16_rgba(&cb.data);
                                ctx.queue.write_buffer(&c_bufs[dst.pool_idx], 0, &packed);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // Copy final outputs to staging buffers
        encoder.copy_buffer_to_buffer(&c_bufs[alb_c], 0, st_alb, 0, c_bytes);
        encoder.copy_buffer_to_buffer(&c_bufs[nrm_c], 0, st_nrm, 0, c_bytes);
        encoder.copy_buffer_to_buffer(&c_bufs[rma_c], 0, st_rma, 0, c_bytes);
        encoder.copy_buffer_to_buffer(&s_bufs[hgt_s], 0, st_hgt, 0, s_bytes);
        if let (Some(ec), Some(buf)) = (emi_c, st_emi) {
            encoder.copy_buffer_to_buffer(&c_bufs[ec], 0, buf, 0, c_bytes);
        }
        if let (Some(cs), Some(buf)) = (cc_s, st_cc) {
            encoder.copy_buffer_to_buffer(&s_bufs[cs], 0, buf, 0, s_bytes);
        }
        if let (Some(bc), Some(buf)) = (bn_c, st_bn) {
            encoder.copy_buffer_to_buffer(&c_bufs[bc], 0, buf, 0, c_bytes);
        }
        if let (Some(as_i), Some(buf)) = (an_s, st_aniso) {
            encoder.copy_buffer_to_buffer(&s_bufs[as_i], 0, buf, 0, s_bytes);
        }
        if let (Some(ss_i), Some(buf)) = (sss_s, st_sss) {
            encoder.copy_buffer_to_buffer(&s_bufs[ss_i], 0, buf, 0, s_bytes);
        }
        if let (Some(op_i), Some(buf)) = (op_s, st_op) {
            encoder.copy_buffer_to_buffer(&s_bufs[op_i], 0, buf, 0, s_bytes);
        }

        ctx.queue.submit(std::iter::once(encoder.finish()));

        // Map all staging buffers concurrently & poll once!
        let sl_alb = st_alb.slice(..);
        let sl_nrm = st_nrm.slice(..);
        let sl_rma = st_rma.slice(..);
        let sl_hgt = st_hgt.slice(..);
        let sl_emi = emi_c.and_then(|_| st_emi.map(|b| b.slice(..)));
        let sl_cc = cc_s.and_then(|_| st_cc.map(|b| b.slice(..)));
        let sl_bn = bn_c.and_then(|_| st_bn.map(|b| b.slice(..)));
        let sl_an = an_s.and_then(|_| st_aniso.map(|b| b.slice(..)));
        let sl_sss = sss_s.and_then(|_| st_sss.map(|b| b.slice(..)));
        let sl_op = op_s.and_then(|_| st_op.map(|b| b.slice(..)));

        sl_alb.map_async(wgpu::MapMode::Read, |_| {});
        sl_nrm.map_async(wgpu::MapMode::Read, |_| {});
        sl_rma.map_async(wgpu::MapMode::Read, |_| {});
        sl_hgt.map_async(wgpu::MapMode::Read, |_| {});
        if let Some(ref sl) = sl_emi {
            sl.map_async(wgpu::MapMode::Read, |_| {});
        }
        if let Some(ref sl) = sl_cc {
            sl.map_async(wgpu::MapMode::Read, |_| {});
        }
        if let Some(ref sl) = sl_bn {
            sl.map_async(wgpu::MapMode::Read, |_| {});
        }
        if let Some(ref sl) = sl_an {
            sl.map_async(wgpu::MapMode::Read, |_| {});
        }
        if let Some(ref sl) = sl_sss {
            sl.map_async(wgpu::MapMode::Read, |_| {});
        }
        if let Some(ref sl) = sl_op {
            sl.map_async(wgpu::MapMode::Read, |_| {});
        }

        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("gpu poll failed: {e}"))?;
        let kernel_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let v_alb = sl_alb
            .get_mapped_range()
            .map_err(|e| format!("map albedo failed: {e}"))?;
        let v_nrm = sl_nrm
            .get_mapped_range()
            .map_err(|e| format!("map normal failed: {e}"))?;
        let v_rma = sl_rma
            .get_mapped_range()
            .map_err(|e| format!("map rma failed: {e}"))?;
        let v_hgt = sl_hgt
            .get_mapped_range()
            .map_err(|e| format!("map height failed: {e}"))?;
        let v_emi = match sl_emi {
            Some(ref sl) => Some(
                sl.get_mapped_range()
                    .map_err(|e| format!("map emissive failed: {e}"))?,
            ),
            None => None,
        };
        let v_cc = match sl_cc {
            Some(ref sl) => Some(
                sl.get_mapped_range()
                    .map_err(|e| format!("map clearcoat failed: {e}"))?,
            ),
            None => None,
        };
        let v_bn = match sl_bn {
            Some(ref sl) => Some(
                sl.get_mapped_range()
                    .map_err(|e| format!("map bent_normal failed: {e}"))?,
            ),
            None => None,
        };
        let v_an = match sl_an {
            Some(ref sl) => Some(
                sl.get_mapped_range()
                    .map_err(|e| format!("map anisotropy failed: {e}"))?,
            ),
            None => None,
        };
        let v_sss = match sl_sss {
            Some(ref sl) => Some(
                sl.get_mapped_range()
                    .map_err(|e| format!("map subsurface failed: {e}"))?,
            ),
            None => None,
        };
        let v_op = match sl_op {
            Some(ref sl) => Some(
                sl.get_mapped_range()
                    .map_err(|e| format!("map opacity failed: {e}"))?,
            ),
            None => None,
        };

        let n_px = (w as usize) * (h as usize);
        let (albedo_data, normal_data, (rough_data, metal_data, ao_data), height_data) =
            std::thread::scope(|s| -> Result<_, String> {
                let t1 = s.spawn(|| unpack_f16_rgba_fast(&v_alb, n_px));
                let t2 = s.spawn(|| unpack_f16_rgba_fast(&v_nrm, n_px));
                let t3 = s.spawn(|| unpack_f16_rma_fast(&v_rma, n_px));
                let t4 = s.spawn(|| le_bytes_to_f32_vec(&v_hgt, n_px));
                Ok((
                    t1.join().map_err(|_| "gpu albedo unpack worker panicked".to_string())?,
                    t2.join().map_err(|_| "gpu normal unpack worker panicked".to_string())?,
                    t3.join().map_err(|_| "gpu rma unpack worker panicked".to_string())?,
                    t4.join().map_err(|_| "gpu height unpack worker panicked".to_string())?,
                ))
            })?;

        let emissive = v_emi.as_ref().map(|buf| ColorBuf {
            width: w,
            height: h,
            data: unpack_f16_rgba_fast(buf, n_px),
        });
        let clearcoat = v_cc.as_ref().map(|buf| ScalarBuf {
            width: w,
            height: h,
            data: le_bytes_to_f32_vec(buf, n_px),
        });
        let bent_normal = v_bn.as_ref().map(|buf| ColorBuf {
            width: w,
            height: h,
            data: unpack_f16_rgba_fast(buf, n_px),
        });
        let anisotropy = v_an.as_ref().map(|buf| ScalarBuf {
            width: w,
            height: h,
            data: le_bytes_to_f32_vec(buf, n_px),
        });
        let subsurface = v_sss.as_ref().map(|buf| ScalarBuf {
            width: w,
            height: h,
            data: le_bytes_to_f32_vec(buf, n_px),
        });
        let opacity = v_op.as_ref().map(|buf| ScalarBuf {
            width: w,
            height: h,
            data: le_bytes_to_f32_vec(buf, n_px),
        });

        drop(v_alb);
        drop(v_nrm);
        drop(v_rma);
        drop(v_hgt);
        drop(v_emi);
        drop(v_cc);
        drop(v_bn);
        drop(v_an);
        drop(v_sss);
        drop(v_op);
        st_alb.unmap();
        st_nrm.unmap();
        st_rma.unmap();
        st_hgt.unmap();
        if emi_c.is_some()
            && let Some(buf) = st_emi
        {
            buf.unmap();
        }
        if cc_s.is_some()
            && let Some(buf) = st_cc
        {
            buf.unmap();
        }
        if bn_c.is_some()
            && let Some(buf) = st_bn
        {
            buf.unmap();
        }
        if an_s.is_some()
            && let Some(buf) = st_aniso
        {
            buf.unmap();
        }
        if sss_s.is_some()
            && let Some(buf) = st_sss
        {
            buf.unmap();
        }
        if op_s.is_some()
            && let Some(buf) = st_op
        {
            buf.unmap();
        }

        Ok(PbrMaps {
            name: graph.name.clone(),
            width: w,
            height_px: h,
            normal_format: graph.normal_format,
            albedo: ColorBuf {
                width: w,
                height: h,
                data: albedo_data,
            },
            normal: ColorBuf {
                width: w,
                height: h,
                data: normal_data,
            },
            roughness: ScalarBuf {
                width: w,
                height: h,
                data: rough_data,
            },
            metallic: ScalarBuf {
                width: w,
                height: h,
                data: metal_data,
            },
            height: ScalarBuf {
                width: w,
                height: h,
                data: height_data,
            },
            ao: ScalarBuf {
                width: w,
                height: h,
                data: ao_data,
            },
            emissive,
            clearcoat,
            bent_normal,
            anisotropy,
            subsurface,
            opacity,
            backend: ctx.backend_name.clone(),
            compute_ms: t0.elapsed().as_secs_f64() * 1000.0,
            kernel_ms,
        })
    }

    #[inline(always)]
    fn f32_to_f16(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let frac = bits & 0x007f_ffff;
        if exp == 255 {
            return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
        }
        let h_exp = exp - 127 + 15;
        if h_exp >= 31 {
            return sign | 0x7c00;
        }
        if h_exp <= 0 {
            if h_exp < -10 {
                return sign;
            }
            let m = (frac | 0x0080_0000) >> (14 - h_exp);
            return sign | (m as u16);
        }
        sign | ((h_exp as u16) << 10) | ((frac >> 13) as u16)
    }

    fn pack_f16_rgba(data: &[[f32; 4]]) -> Vec<u8> {
        let mut out = Vec::with_capacity(data.len() * 8);
        for p in data {
            out.extend_from_slice(&f32_to_f16(p[0]).to_le_bytes());
            out.extend_from_slice(&f32_to_f16(p[1]).to_le_bytes());
            out.extend_from_slice(&f32_to_f16(p[2]).to_le_bytes());
            out.extend_from_slice(&f32_to_f16(p[3]).to_le_bytes());
        }
        out
    }

    #[inline(always)]
    fn f16_to_f32(bits: u16) -> f32 {
        let sign = ((bits as u32) & 0x8000) << 16;
        let exp = ((bits as u32) >> 10) & 0x1f;
        let frac = (bits as u32) & 0x03ff;
        if exp == 0 {
            if frac == 0 {
                return f32::from_bits(sign);
            }
            let mut f = frac;
            let mut e = 127 - 14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03ff;
            return f32::from_bits(sign | (e << 23) | (f << 13));
        } else if exp == 31 {
            return f32::from_bits(sign | 0x7f80_0000 | (frac << 13));
        }
        f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (frac << 13))
    }

    fn unpack_f16_rgba_fast(raw: &[u8], n_px: usize) -> Vec<[f32; 4]> {
        let mut out: Vec<[f32; 4]> = vec![[0.0; 4]; n_px];
        let chunk = n_px.div_ceil(2);
        std::thread::scope(|s| {
            for (ci, dst) in out.chunks_mut(chunk).enumerate() {
                let start = ci * chunk;
                let src = &raw[start * 8..(start + dst.len()) * 8];
                s.spawn(move || {
                    for (slot, px) in dst.iter_mut().zip(src.chunks_exact(8)) {
                        let r = u16::from_le_bytes([px[0], px[1]]);
                        let g = u16::from_le_bytes([px[2], px[3]]);
                        let b = u16::from_le_bytes([px[4], px[5]]);
                        let a = u16::from_le_bytes([px[6], px[7]]);
                        *slot = [f16_to_f32(r), f16_to_f32(g), f16_to_f32(b), f16_to_f32(a)];
                    }
                });
            }
        });
        out
    }

    fn unpack_f16_rma_fast(raw: &[u8], n_px: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut rough: Vec<f32> = vec![0.0; n_px];
        let mut metal: Vec<f32> = vec![0.0; n_px];
        let mut ao: Vec<f32> = vec![0.0; n_px];
        let chunk = n_px.div_ceil(2);
        std::thread::scope(|s| {
            let split = chunk.min(n_px);
            let (r0, r1) = rough.split_at_mut(split);
            let (m0, m1) = metal.split_at_mut(split);
            let (a0, a1) = ao.split_at_mut(split);
            let src0 = &raw[0..r0.len() * 8];
            let src1 = &raw[r0.len() * 8..n_px * 8];
            s.spawn(move || {
                for ((r, m), (a, px)) in r0
                    .iter_mut()
                    .zip(m0.iter_mut())
                    .zip(a0.iter_mut().zip(src0.chunks_exact(8)))
                {
                    *r = f16_to_f32(u16::from_le_bytes([px[0], px[1]]));
                    *m = f16_to_f32(u16::from_le_bytes([px[2], px[3]]));
                    *a = f16_to_f32(u16::from_le_bytes([px[4], px[5]]));
                }
            });
            s.spawn(move || {
                for ((r, m), (a, px)) in r1
                    .iter_mut()
                    .zip(m1.iter_mut())
                    .zip(a1.iter_mut().zip(src1.chunks_exact(8)))
                {
                    *r = f16_to_f32(u16::from_le_bytes([px[0], px[1]]));
                    *m = f16_to_f32(u16::from_le_bytes([px[2], px[3]]));
                    *a = f16_to_f32(u16::from_le_bytes([px[4], px[5]]));
                }
            });
        });
        (rough, metal, ao)
    }

    fn get_scalar_input(
        node: &NodeDef,
        key: &str,
        slots: &HashMap<String, NodeSlot>,
        pool: &mut PoolTracker,
        dispatches: &mut Vec<GpuStep>,
        w: u32,
        h: u32,
    ) -> Result<(usize, Option<usize>), String> {
        let id = node
            .get_ref(key)
            .ok_or_else(|| format!("node '{}' ({}) requires input '{key}'", node.id, node.op))?;
        let s = slots
            .get(id)
            .ok_or_else(|| format!("node '{}' missing dep '{id}'", node.id))?;
        match s.kind {
            SlotKind::Scalar => Ok((s.pool_idx, None)),
            SlotKind::Color => {
                let tmp = pool.alloc_s();
                let params = GpuParams {
                    dims: [w, h, 0, 0],
                    ..Default::default()
                };
                dispatches.push(GpuStep::dispatch(DispatchSpec {
                    entry: "op_color_to_scalar",
                    params,
                    in_s0: None,
                    in_s1: None,
                    in_s2: None,
                    in_c0: Some(s.pool_idx),
                    in_c1: None,
                    out_s: Some(tmp),
                    out_c: None,
                }));
                Ok((tmp, Some(tmp)))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_node(
        node: &NodeDef,
        w: u32,
        h: u32,
        base_seed: u32,
        mat_nf: NormalFormat,
        slots: &HashMap<String, NodeSlot>,
        pool: &mut PoolTracker,
        dispatches: &mut Vec<GpuStep>,
    ) -> Result<NodeSlot, String> {
        let seed = base_seed.wrapping_add(node.get_u32("seed", 0));
        let mut params = GpuParams {
            dims: [w, h, seed, 0],
            ..Default::default()
        };

        fn push_s(
            entry: &'static str,
            params: GpuParams,
            in_s0: Option<usize>,
            in_s1: Option<usize>,
            in_s2: Option<usize>,
            in_c0: Option<usize>,
            pool: &mut PoolTracker,
            dispatches: &mut Vec<GpuStep>,
        ) -> NodeSlot {
            let out_s = pool.alloc_s();
            dispatches.push(GpuStep::dispatch(DispatchSpec {
                entry,
                params,
                in_s0,
                in_s1,
                in_s2,
                in_c0,
                in_c1: None,
                out_s: Some(out_s),
                out_c: None,
            }));
            NodeSlot {
                kind: SlotKind::Scalar,
                pool_idx: out_s,
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn push_c(
            entry: &'static str,
            params: GpuParams,
            in_s0: Option<usize>,
            in_s1: Option<usize>,
            in_s2: Option<usize>,
            in_c0: Option<usize>,
            in_c1: Option<usize>,
            pool: &mut PoolTracker,
            dispatches: &mut Vec<GpuStep>,
        ) -> NodeSlot {
            let out_c = pool.alloc_c();
            dispatches.push(GpuStep::dispatch(DispatchSpec {
                entry,
                params,
                in_s0,
                in_s1,
                in_s2,
                in_c0,
                in_c1,
                out_s: None,
                out_c: Some(out_c),
            }));
            NodeSlot {
                kind: SlotKind::Color,
                pool_idx: out_c,
            }
        }

        match node.op.as_str() {
            "constant" => {
                let v = match node.get_arg("value").or_else(|| node.get_arg("_0")) {
                    Some(ArgVal::Float(f)) => *f,
                    _ => 0.5,
                };
                params.p0[0] = v;
                Ok(push_s("op_constant", params, None, None, None, None, pool, dispatches))
            }
            "color" => {
                let rgb = match node.get_arg("value").or_else(|| node.get_arg("_0")) {
                    Some(ArgVal::Color(c)) => *c,
                    _ => node.get_color("value", [0.5, 0.5, 0.5]),
                };
                params.p0 = [rgb[0], rgb[1], rgb[2], 1.0];
                Ok(push_c("op_color", params, None, None, None, None, None, pool, dispatches))
            }
            "perlin" => {
                params.p0[0] = node.get_f32("scale", 8.0);
                Ok(push_s("op_perlin", params, None, None, None, None, pool, dispatches))
            }
            "simplex" => {
                params.p0[0] = node.get_f32("scale", 8.0);
                Ok(push_s("op_simplex", params, None, None, None, None, pool, dispatches))
            }
            "fbm" => {
                params.dims[3] = match node.get_str("mode", "simplex").to_ascii_lowercase().as_str() {
                    "perlin" => 0,
                    "ridged" => 2,
                    "billow" => 3,
                    _ => 1,
                };
                params.u_extra[0] = node.get_u32("octaves", 5);
                params.p0 = [
                    node.get_f32("scale", 6.0),
                    node.get_f32("lacunarity", 2.0),
                    node.get_f32("gain", 0.5),
                    node.get_f32("warp", 0.0),
                ];
                Ok(push_s("op_fbm", params, None, None, None, None, pool, dispatches))
            }
            "gabor_noise" => {
                params.u_extra[0] = node.get_u32("density", 4).clamp(1, 8);
                params.p0 = [
                    node.get_f32("freq", 12.0),
                    node.get_f32("angle", 0.0),
                    node.get_f32("anisotropy", 0.75),
                    0.0,
                ];
                Ok(push_s("op_gabor_noise", params, None, None, None, None, pool, dispatches))
            }
            "voronoi" => {
                let sc = node.get_f32("scale", 8.0);
                params.p0 = [
                    node.get_f32("scale_x", sc),
                    node.get_f32("scale_y", sc),
                    node.get_f32("jitter", 0.85),
                    0.0,
                ];
                params.dims[3] = match node.get_str("mode", "f1").to_ascii_lowercase().as_str() {
                    "f2" => 1,
                    "f2_f1" | "cracks" | "edge" | "distance_to_edge" => 2,
                    "cell_id" | "id" | "cells" => 3,
                    "smooth_f1" | "smooth" => 4,
                    _ => 0,
                };
                params.u_extra[1] = match node.get_str("metric", "euclidean").to_ascii_lowercase().as_str() {
                    "manhattan" | "l1" => 1,
                    "chebyshev" | "linf" => 2,
                    _ => 0,
                };
                Ok(push_s("op_voronoi", params, None, None, None, None, pool, dispatches))
            }
            "tile_gen" => {
                params.dims[3] = match node.get_str("pattern", "brick").to_ascii_lowercase().as_str() {
                    "herringbone" | "parquet" => 1,
                    "hex" | "hexagon" => 2,
                    "scales" | "shingles" | "fish_scales" => 3,
                    "grid" | "pavers" | "square" => 4,
                    _ => 0,
                };
                params.u_extra[0] = node.get_u32("tiles_x", 6);
                params.u_extra[1] = node.get_u32("tiles_y", 12);
                params.u_extra[2] = match node.get_str("out", "height").to_ascii_lowercase().as_str() {
                    "id" | "cell_id" => 1,
                    "mask" => 2,
                    _ => 0,
                };
                params.p0 = [
                    node.get_f32("mortar", 0.05),
                    node.get_f32("bevel", 0.06),
                    node.get_f32("offset", 0.5),
                    node.get_f32("rand_height", 0.25),
                ];
                params.p1 = [
                    node.get_f32("rand_rot", 0.0),
                    node.get_f32("rand_scale", 0.0),
                    node.get_f32("damage", 0.0),
                    0.0,
                ];
                Ok(push_s("op_tile_gen", params, None, None, None, None, pool, dispatches))
            }
            "weave" => {
                params.dims[3] = match node.get_str("pattern", "twill").to_ascii_lowercase().as_str() {
                    "plain" => 0,
                    "satin" => 2,
                    "basket" => 3,
                    "twill_3_1" | "twill31" | "denim" | "3_1" => 4,
                    _ => 1,
                };
                params.u_extra[0] = node.get_u32("warp_count", node.get_u32("threads_x", 24));
                params.u_extra[1] = node.get_u32("weft_count", node.get_u32("threads_y", 24));
                params.p0 = [
                    node.get_f32("thread_width", node.get_f32("width", 0.86)),
                    node.get_f32("crimp", node.get_f32("arch", 0.65)),
                    node.get_f32("twist", 0.2),
                    node.get_f32("gap", 0.04),
                ];
                Ok(push_s("op_weave", params, None, None, None, None, pool, dispatches))
            }
            "fabric_weave" => {
                params.dims[3] = match node.get_str("pattern", "twill").to_ascii_lowercase().as_str() {
                    "plain" => 0,
                    "satin" => 2,
                    "basket" => 3,
                    "twill_3_1" | "twill31" | "denim" | "3_1" => 4,
                    _ => 1,
                };
                params.u_extra[0] = node.get_u32("warp_count", node.get_u32("threads_x", 24));
                params.u_extra[1] = node.get_u32("weft_count", node.get_u32("threads_y", 24));
                params.u_extra[2] = match node.get_str("out", "height").to_ascii_lowercase().as_str() {
                    "warp_mask" | "warp" => 1,
                    "weft_mask" | "weft" => 2,
                    "crevice" | "gap_mask" | "ao" => 3,
                    _ => 0,
                };
                params.p0 = [
                    node.get_f32("thread_width", node.get_f32("width", 0.84)),
                    node.get_f32("crimp", node.get_f32("arch", 0.68)),
                    node.get_f32("twist", 0.22),
                    node.get_f32("gap", 0.05),
                ];
                Ok(push_s("op_fabric_weave", params, None, None, None, None, pool, dispatches))
            }
            "wood_grain" => {
                params.u_extra[0] = node.get_u32("knots", 2).min(8);
                params.p0 = [
                    node.get_f32("rings", 12.0),
                    node.get_f32("distortion", 0.35),
                    node.get_f32("fiber_scale", 28.0),
                    0.0,
                ];
                Ok(push_s("op_wood_grain", params, None, None, None, None, pool, dispatches))
            }
            "aniso_scratch" => {
                params.dims[3] = match node.get_str("mode", "linear").to_ascii_lowercase().as_str() {
                    "concentric" | "radial" | "lathe" => 1,
                    "crosshatch" | "cross" => 2,
                    _ => 0,
                };
                params.p0 = [
                    node.get_f32("scale", 24.0),
                    node.get_f32("angle", 0.0),
                    node.get_f32("density", 0.6),
                    node.get_f32("length", 0.7),
                ];
                params.p1[0] = node.get_f32("depth", 0.45);
                Ok(push_s("op_aniso_scratch", params, None, None, None, None, pool, dispatches))
            }
            "scratches" => {
                params.u_extra[0] = node.get_u32("count", 24).clamp(4, 256);
                params.p0 = [
                    node.get_f32("length", 0.22),
                    node.get_f32("width", 0.004),
                    node.get_f32("angle", 35.0),
                    node.get_f32("jitter", 0.35),
                ];
                params.p1[0] = node.get_f32("curvature", 0.18);
                Ok(push_s("op_scratches", params, None, None, None, None, pool, dispatches))
            }
            "gradient" => {
                params.dims[3] = match node.get_str("mode", "linear").to_ascii_lowercase().as_str() {
                    "radial" => 1,
                    "axial" => 2,
                    "saw" => 3,
                    "checker" => 4,
                    _ => 0,
                };
                params.p0[0] = node.get_f32("scale", 1.0);
                Ok(push_s("op_gradient", params, None, None, None, None, pool, dispatches))
            }
            "shape" => {
                params.dims[3] = match node.get_str("kind", "circle").to_ascii_lowercase().as_str() {
                    "square" | "box" => 1,
                    "polygon" => 2,
                    "star" => 3,
                    "capsule" => 4,
                    "paraboloid" => 5,
                    "thorn" => 6,
                    _ => 0,
                };
                params.u_extra[0] = node.get_u32("repeat_x", 4);
                params.u_extra[1] = node.get_u32("repeat_y", 4);
                params.u_extra[2] = node.get_u32("sides", 6);
                params.p0 = [
                    node.get_f32("radius", 0.35),
                    node.get_f32("roundness", 0.05),
                    node.get_f32("falloff", 0.04),
                    node.get_f32("rotation", 0.0),
                ];
                Ok(push_s("op_shape", params, None, None, None, None, pool, dispatches))
            }
            "splatter" => {
                params.dims[3] = match node.get_str("pattern", "splat").to_ascii_lowercase().as_str() {
                    "chip" | "chips" | "spall" => 1,
                    "flake" | "flakes" | "splinter" => 2,
                    "circle" | "dot" | "drop" => 3,
                    "square" | "box" | "tile" => 4,
                    "diamond" | "shard" => 5,
                    _ => 0,
                };
                params.u_extra[0] = node.get_u32("count", node.get_u32("grid", 6));
                params.u_extra[1] = node.get_u32("layers", 2);
                params.u_extra[2] = match node.get_str("blend_mode", "max").to_ascii_lowercase().as_str() {
                    "add" => 1,
                    "height" | "depth" | "overlap" => 2,
                    _ => 0,
                };
                params.p0 = [
                    node.get_f32("scale", 0.42),
                    node.get_f32("scale_var", 0.45),
                    node.get_f32("rot_var", 1.0),
                    node.get_f32("lum_var", 0.35),
                ];
                params.p1 = [
                    node.get_f32("jitter", 0.85),
                    node.get_f32("density", 0.85),
                    node.get_f32("softness", 0.15),
                    0.0,
                ];
                Ok(push_s("op_splatter", params, None, None, None, None, pool, dispatches))
            }
            "edge_detect" => {
                let (s0, t0) = get_scalar_input(node, "src", slots, pool, dispatches, w, h)?;
                params.dims[3] = match node.get_str("mode", "sobel").to_ascii_lowercase().as_str() {
                    "laplacian" | "ridge" => 1,
                    "morph" | "outline" | "morphological" => 2,
                    _ => 0,
                };
                params.p0 = [
                    node.get_f32("width", 0.008),
                    node.get_f32("strength", 2.5),
                    node.get_f32("roundness", 0.5),
                    0.0,
                ];
                let out = push_s("op_edge_detect", params, Some(s0), None, None, None, pool, dispatches);
                if let Some(t) = t0 { pool.free_s(t); }
                Ok(out)
            }
            "flood_fill_random" | "flood_fill_gradient" | "flood_fill_bbox" => {
                let (s0, t0) = get_scalar_input(node, "src", slots, pool, dispatches, w, h)?;
                let dst_s = pool.alloc_s();
                let threshold = node.get_f32("threshold", 0.5).clamp(0.001, 0.999);
                let connect_8 = node.get_u32("connect", 4) >= 8;
                let kind = match node.op.as_str() {
                    "flood_fill_random" => FloodFillOpKind::Random {
                        min_v: node.get_f32("min", 0.05),
                        max_v: node.get_f32("max", 1.0),
                        seed,
                    },
                    "flood_fill_gradient" => FloodFillOpKind::Gradient {
                        angle_deg: node.get_f32("angle", 0.0),
                        angle_var: node.get_f32("angle_var", 1.0),
                        min_v: node.get_f32("min", 0.0),
                        max_v: node.get_f32("max", 1.0),
                        seed,
                    },
                    _ => {
                        let inv = node.get_f32("invert", 0.0) > 0.5
                            || node.get_str("invert", "false").eq_ignore_ascii_case("true");
                        FloodFillOpKind::Bbox {
                            mode: node.get_str("mode", "radial").to_string(),
                            invert: inv,
                        }
                    }
                };
                dispatches.push(GpuStep::FloodFill {
                    src_s: s0,
                    dst_s,
                    threshold,
                    connect_8,
                    kind,
                });
                if let Some(t) = t0 { pool.free_s(t); }
                Ok(NodeSlot {
                    kind: SlotKind::Scalar,
                    pool_idx: dst_s,
                })
            }
            "image_input" => {
                let path = node
                    .get_ref("path")
                    .or_else(|| node.get_ref("_0"))
                    .ok_or_else(|| format!("node '{}' (image_input) requires 'path'", node.id))?;
                let mode = node.get_str("mode", "luma");
                let linear = node.get_str("colorspace", "srgb").eq_ignore_ascii_case("linear")
                    || mode.eq_ignore_ascii_case("luma");
                let loaded = crate::cpu::filters::load_image_input(path, mode, linear, w, h)?;
                match loaded {
                    crate::image::NodeBuf::Scalar(sb) => {
                        let dst_s = pool.alloc_s();
                        dispatches.push(GpuStep::UploadScalar {
                            dst_s,
                            data: sb.data,
                        });
                        Ok(NodeSlot {
                            kind: SlotKind::Scalar,
                            pool_idx: dst_s,
                        })
                    }
                    crate::image::NodeBuf::Color(cb) => {
                        let dst_c = pool.alloc_c();
                        dispatches.push(GpuStep::UploadColor {
                            dst_c,
                            data: cb.data,
                        });
                        Ok(NodeSlot {
                            kind: SlotKind::Color,
                            pool_idx: dst_c,
                        })
                    }
                }
            }
            "dir_warp" => {
                let src_id = node.get_ref("src").ok_or("dir_warp requires src")?;
                let src = *slots.get(src_id).ok_or("dir_warp missing src")?;
                let (wm, tmp) = get_scalar_input(node, "warp_map", slots, pool, dispatches, w, h)?;
                params.p0[0] = node.get_f32("intensity", 0.04);
                params.p0[1] = node.get_f32("angle", 0.0);
                let out = match src.kind {
                    SlotKind::Color => {
                        params.dims[3] = 1;
                        push_c("op_dir_warp", params, None, Some(wm), None, Some(src.pool_idx), None, pool, dispatches)
                    }
                    SlotKind::Scalar => {
                        params.dims[3] = 0;
                        push_s("op_dir_warp", params, Some(src.pool_idx), Some(wm), None, None, pool, dispatches)
                    }
                };
                if let Some(t) = tmp {
                    pool.free_s(t);
                }
                Ok(out)
            }
            "multi_dir_warp" => {
                let src_id = node.get_ref("src").ok_or("multi_dir_warp requires src")?;
                let src = *slots.get(src_id).ok_or("multi_dir_warp missing src")?;
                let (wm, tmp) = get_scalar_input(node, "warp_map", slots, pool, dispatches, w, h)?;
                params.u_extra[0] = node.get_u32("directions", 4);
                params.u_extra[1] = match node.get_str("mode", "avg").to_ascii_lowercase().as_str() {
                    "min" => 1,
                    "max" => 2,
                    "chain" => 3,
                    _ => 0,
                };
                params.p0[0] = node.get_f32("intensity", 0.03);
                params.p0[1] = node.get_f32("angle", 0.0);
                let out = match src.kind {
                    SlotKind::Color => {
                        params.dims[3] = 1;
                        push_c("op_multi_dir_warp", params, None, Some(wm), None, Some(src.pool_idx), None, pool, dispatches)
                    }
                    SlotKind::Scalar => {
                        params.dims[3] = 0;
                        push_s("op_multi_dir_warp", params, Some(src.pool_idx), Some(wm), None, None, pool, dispatches)
                    }
                };
                if let Some(t) = tmp {
                    pool.free_s(t);
                }
                Ok(out)
            }
            "slope_blur" => {
                let src_id = node.get_ref("src").ok_or("slope_blur requires src")?;
                let src = *slots.get(src_id).ok_or("slope_blur missing src")?;
                let slope_port = if node.get_ref("slope").is_some() { "slope" } else { "guide" };
                let (s1, t1) = get_scalar_input(node, slope_port, slots, pool, dispatches, w, h)?;
                params.p0[0] = node.get_f32("intensity", 0.02);
                params.u_extra[0] = node.get_u32("samples", 10);
                params.dims[3] = match node.get_str("mode", "min").to_ascii_lowercase().as_str() {
                    "max" => 1,
                    "blur" | "avg" => 2,
                    _ => 0,
                };
                let out = match src.kind {
                    SlotKind::Scalar => {
                        push_s("op_slope_blur", params, Some(src.pool_idx), Some(s1), None, None, pool, dispatches)
                    }
                    SlotKind::Color => {
                        push_c("op_slope_blur_color", params, None, Some(s1), None, Some(src.pool_idx), None, pool, dispatches)
                    }
                };
                if let Some(t) = t1 { pool.free_s(t); }
                Ok(out)
            }
            "non_uniform_blur" => {
                let src_id = node.get_ref("src").ok_or("non_uniform_blur requires src")?;
                let src = *slots.get(src_id).ok_or("non_uniform_blur missing src")?;
                let map_port = if node.get_ref("blur_map").is_some() { "blur_map" } else { "mask" };
                let (s1, t1) = get_scalar_input(node, map_port, slots, pool, dispatches, w, h)?;
                params.p0[0] = node.get_f32("radius", 6.0);
                let out = match src.kind {
                    SlotKind::Scalar => {
                        params.dims[3] = 0;
                        push_s("op_non_uniform_blur", params, Some(src.pool_idx), Some(s1), None, None, pool, dispatches)
                    }
                    SlotKind::Color => {
                        params.dims[3] = 1;
                        push_c("op_non_uniform_blur", params, None, Some(s1), None, Some(src.pool_idx), None, pool, dispatches)
                    }
                };
                if let Some(t) = t1 { pool.free_s(t); }
                Ok(out)
            }
            "non_uniform_dir_blur" => {
                let src_id = node.get_ref("src").ok_or("non_uniform_dir_blur requires src")?;
                let src = *slots.get(src_id).ok_or("non_uniform_dir_blur missing src")?;
                let map_port = if node.get_ref("blur_map").is_some() { "blur_map" } else { "mask" };
                let (s1, t1) = get_scalar_input(node, map_port, slots, pool, dispatches, w, h)?;
                params.p0[0] = node.get_f32("angle", 0.0);
                params.p0[1] = node.get_f32("length", 0.05);
                params.u_extra[0] = node.get_u32("samples", 12);
                let out = match src.kind {
                    SlotKind::Scalar => {
                        params.dims[3] = 0;
                        push_s("op_non_uniform_dir_blur", params, Some(src.pool_idx), Some(s1), None, None, pool, dispatches)
                    }
                    SlotKind::Color => {
                        params.dims[3] = 1;
                        push_c("op_non_uniform_dir_blur", params, None, Some(s1), None, Some(src.pool_idx), None, pool, dispatches)
                    }
                };
                if let Some(t) = t1 { pool.free_s(t); }
                Ok(out)
            }
            "histogram_scan" => {
                let (s0, t0) = get_scalar_input(node, "src", slots, pool, dispatches, w, h)?;
                params.p0[0] = node.get_f32("position", 0.5);
                params.p0[1] = node.get_f32("contrast", 0.5);
                let inv = node.get_f32("invert", 0.0) > 0.5
                    || node.get_str("invert", "false").eq_ignore_ascii_case("true");
                params.dims[3] = u32::from(inv);
                let out = push_s("op_histogram_scan", params, Some(s0), None, None, None, pool, dispatches);
                if let Some(t) = t0 { pool.free_s(t); }
                Ok(out)
            }
            "histogram_range" => {
                let (s0, t0) = get_scalar_input(node, "src", slots, pool, dispatches, w, h)?;
                params.p0[0] = node.get_f32("range", 0.5);
                params.p0[1] = node.get_f32("position", 0.5);
                let out = push_s("op_histogram_range", params, Some(s0), None, None, None, pool, dispatches);
                if let Some(t) = t0 { pool.free_s(t); }
                Ok(out)
            }
            "levels" => {
                let (s0, t0) = get_scalar_input(node, "src", slots, pool, dispatches, w, h)?;
                params.p0 = [
                    node.get_f32("in_low", 0.0),
                    node.get_f32("in_high", 1.0),
                    node.get_f32("gamma", 1.0),
                    node.get_f32("out_low", 0.0),
                ];
                params.p1[0] = node.get_f32("out_high", 1.0);
                let out = push_s("op_levels", params, Some(s0), None, None, None, pool, dispatches);
                if let Some(t) = t0 { pool.free_s(t); }
                Ok(out)
            }
            "curve" => {
                let (s0, t0) = get_scalar_input(node, "src", slots, pool, dispatches, w, h)?;
                let mut pts = node.get_curve("points");
                crate::compact_sort_by(&mut pts, |a, b| a.0.total_cmp(&b.0));
                if pts.is_empty() {
                    pts = vec![(0.0, 0.0), (1.0, 1.0)];
                }
                if let Some(&(fx, fy)) = pts.first()
                    && fx > 0.0
                {
                    pts.insert(0, (0.0, fy));
                }
                if let Some(&(lx, ly)) = pts.last()
                    && lx < 1.0
                {
                    pts.push((1.0, ly));
                }
                let n = pts.len().min(16);
                params.u_extra[3] = n as u32;
                for (i, &(x, y)) in pts.iter().take(n).enumerate() {
                    params.stops[i] = [x, y, 0.0, 0.0];
                }
                let out = push_s("op_curve", params, Some(s0), None, None, None, pool, dispatches);
                if let Some(t) = t0 { pool.free_s(t); }
                Ok(out)
            }
            "bevel" => {
                let (s0, t0) = get_scalar_input(node, "src", slots, pool, dispatches, w, h)?;
                let dist = node.get_f32("distance", 0.03);
                let smooth = node.get_f32("smoothness", 0.005);
                let prof = match node.get_str("profile", "round").to_ascii_lowercase().as_str() {
                    "round" | "smooth" => 1u32,
                    "step" => 2u32,
                    _ => 0u32,
                };
                // Periodic Jump Flooding Algorithm (JFA) on 2 ping-pong color buffers!
                let mut c_a = pool.alloc_c();
                let mut c_b = pool.alloc_c();
                dispatches.push(GpuStep::dispatch(DispatchSpec {
                    entry: "op_jfa_init",
                    params,
                    in_s0: Some(s0),
                    in_s1: None,
                    in_s2: None,
                    in_c0: None,
                    in_c1: None,
                    out_s: None,
                    out_c: Some(c_a),
                }));
                let max_r = (dist.clamp(0.002, 0.25) * w.max(h) as f32).ceil() as u32;
                let mut step = max_r.next_power_of_two().min(w.max(h) / 2).max(1);
                while step >= 1 {
                    let mut sp = params;
                    sp.u_extra[0] = step;
                    dispatches.push(GpuStep::dispatch(DispatchSpec {
                        entry: "op_jfa_step",
                        params: sp,
                        in_s0: None,
                        in_s1: None,
                        in_s2: None,
                        in_c0: Some(c_a),
                        in_c1: None,
                        out_s: None,
                        out_c: Some(c_b),
                    }));
                    std::mem::swap(&mut c_a, &mut c_b);
                    if step == 1 {
                        break;
                    }
                    step /= 2;
                }
                let mut fp = params;
                fp.p0[0] = dist;
                fp.dims[3] = prof;
                let bev_s = pool.alloc_s();
                dispatches.push(GpuStep::dispatch(DispatchSpec {
                    entry: "op_jfa_finish",
                    params: fp,
                    in_s0: None,
                    in_s1: None,
                    in_s2: None,
                    in_c0: Some(c_a),
                    in_c1: None,
                    out_s: Some(bev_s),
                    out_c: None,
                }));
                pool.free_c(c_a);
                pool.free_c(c_b);
                if let Some(t) = t0 { pool.free_s(t); }

                if smooth > 0.001 {
                    let mid = pool.alloc_s();
                    let final_s = pool.alloc_s();
                    let mut bh = params;
                    bh.p0[0] = smooth * 0.5;
                    bh.dims[3] = 0;
                    dispatches.push(GpuStep::dispatch(DispatchSpec {
                        entry: "op_blur_sep",
                        params: bh,
                        in_s0: Some(bev_s),
                        in_s1: None,
                        in_s2: None,
                        in_c0: None,
                        in_c1: None,
                        out_s: Some(mid),
                        out_c: None,
                    }));
                    let mut bv = bh;
                    bv.dims[3] = 1;
                    dispatches.push(GpuStep::dispatch(DispatchSpec {
                        entry: "op_blur_sep",
                        params: bv,
                        in_s0: Some(mid),
                        in_s1: None,
                        in_s2: None,
                        in_c0: None,
                        in_c1: None,
                        out_s: Some(final_s),
                        out_c: None,
                    }));
                    pool.free_s(bev_s);
                    pool.free_s(mid);
                    Ok(NodeSlot { kind: SlotKind::Scalar, pool_idx: final_s })
                } else {
                    Ok(NodeSlot { kind: SlotKind::Scalar, pool_idx: bev_s })
                }
            }
            "distance" => {
                let (s0, t0) = get_scalar_input(node, "src", slots, pool, dispatches, w, h)?;
                let thresh = node.get_f32("threshold", 0.5).clamp(0.001, 0.999);
                let max_dist = node.get_f32("max_dist", 0.15).clamp(0.002, 1.0);
                let mode_id: u32 = match node.get_str("mode", "outside").to_ascii_lowercase().as_str() {
                    "inside" | "in" => 1,
                    "signed" | "sdf" => 2,
                    _ => 0,
                };

                let run_jfa = |invert_fg: bool,
                               pool: &mut PoolTracker,
                               dispatches: &mut Vec<GpuStep>|
                 -> usize {
                    let mut c_a = pool.alloc_c();
                    let mut c_b = pool.alloc_c();
                    let mut ip = params;
                    ip.u_extra[0] = u32::from(invert_fg);
                    ip.p0[0] = thresh;
                    dispatches.push(GpuStep::dispatch(DispatchSpec {
                        entry: "op_dist_jfa_init",
                        params: ip,
                        in_s0: Some(s0),
                        in_s1: None,
                        in_s2: None,
                        in_c0: None,
                        in_c1: None,
                        out_s: None,
                        out_c: Some(c_a),
                    }));
                    let max_r = (max_dist * w.max(h) as f32).ceil() as u32;
                    let mut step = max_r.next_power_of_two().min(w.max(h) / 2).max(1);
                    while step >= 1 {
                        let mut sp = params;
                        sp.u_extra[0] = step;
                        dispatches.push(GpuStep::dispatch(DispatchSpec {
                            entry: "op_jfa_step",
                            params: sp,
                            in_s0: None,
                            in_s1: None,
                            in_s2: None,
                            in_c0: Some(c_a),
                            in_c1: None,
                            out_s: None,
                            out_c: Some(c_b),
                        }));
                        std::mem::swap(&mut c_a, &mut c_b);
                        if step == 1 {
                            break;
                        }
                        step /= 2;
                    }
                    for polish in [2u32, 1u32] {
                        let mut sp = params;
                        sp.u_extra[0] = polish;
                        dispatches.push(GpuStep::dispatch(DispatchSpec {
                            entry: "op_jfa_step",
                            params: sp,
                            in_s0: None,
                            in_s1: None,
                            in_s2: None,
                            in_c0: Some(c_a),
                            in_c1: None,
                            out_s: None,
                            out_c: Some(c_b),
                        }));
                        std::mem::swap(&mut c_a, &mut c_b);
                    }
                    pool.free_c(c_b);
                    c_a
                };

                let mut fp = params;
                fp.dims[3] = mode_id;
                fp.p0[0] = max_dist;
                let out = if mode_id == 2 {
                    let c_fg = run_jfa(false, pool, dispatches);
                    let c_bg = run_jfa(true, pool, dispatches);
                    let res = push_s(
                        "op_dist_jfa_finish",
                        fp,
                        None,
                        None,
                        None,
                        Some(c_fg),
                        pool,
                        dispatches,
                    );
                    if let Some(GpuStep::Dispatch(d)) = dispatches.last_mut() {
                        d.in_c1 = Some(c_bg);
                    }
                    pool.free_c(c_fg);
                    pool.free_c(c_bg);
                    res
                } else {
                    let c_seed = run_jfa(mode_id == 1, pool, dispatches);
                    let res = push_s(
                        "op_dist_jfa_finish",
                        fp,
                        None,
                        None,
                        None,
                        Some(c_seed),
                        pool,
                        dispatches,
                    );
                    pool.free_c(c_seed);
                    res
                };
                if let Some(t) = t0 { pool.free_s(t); }
                Ok(out)
            }
            "halftone" => {
                let (s0, t0) = if node.get_ref("src").is_some() {
                    let (s, t) = get_scalar_input(node, "src", slots, pool, dispatches, w, h)?;
                    (Some(s), t)
                } else {
                    (None, None)
                };
                let c_f = node.get_u32("cells", 16).clamp(2, 128) as f32;
                let (sa, ca) = node.get_f32("angle", 0.0).to_radians().sin_cos();
                let mut kx = (c_f * ca).round() as i32;
                let ky = (c_f * sa).round() as i32;
                if kx == 0 && ky == 0 {
                    kx = c_f as i32;
                }
                params.dims[3] = match node.get_str("shape", "circle").to_ascii_lowercase().as_str() {
                    "diamond" | "rhombus" => 1,
                    "line" | "lines" | "stripe" | "stripes" => 2,
                    _ => 0,
                };
                params.u_extra[0] = u32::from(s0.is_some());
                params.p0 = [
                    kx as f32,
                    ky as f32,
                    node.get_f32("softness", 0.05),
                    node.get_f32("density", 0.5),
                ];
                let out = push_s("op_halftone", params, s0, None, None, None, pool, dispatches);
                if let Some(t) = t0 { pool.free_s(t); }
                Ok(out)
            }
            "blur" => {
                let (s0, t0) = get_scalar_input(node, "src", slots, pool, dispatches, w, h)?;
                let rad = node.get_f32("radius", 0.006);
                let mid = pool.alloc_s();
                let final_s = pool.alloc_s();
                params.p0[0] = rad;
                params.dims[3] = 0;
                dispatches.push(GpuStep::dispatch(DispatchSpec {
                    entry: "op_blur_sep",
                    params,
                    in_s0: Some(s0),
                    in_s1: None,
                    in_s2: None,
                    in_c0: None,
                    in_c1: None,
                    out_s: Some(mid),
                    out_c: None,
                }));
                let mut pv = params;
                pv.dims[3] = 1;
                dispatches.push(GpuStep::dispatch(DispatchSpec {
                    entry: "op_blur_sep",
                    params: pv,
                    in_s0: Some(mid),
                    in_s1: None,
                    in_s2: None,
                    in_c0: None,
                    in_c1: None,
                    out_s: Some(final_s),
                    out_c: None,
                }));
                pool.free_s(mid);
                if let Some(t) = t0 { pool.free_s(t); }
                Ok(NodeSlot { kind: SlotKind::Scalar, pool_idx: final_s })
            }
            "morphology" => {
                let src_id = node.get_ref("src").ok_or("morphology requires src")?;
                let src = *slots.get(src_id).ok_or("morphology missing src")?;
                let rad = node.get_u32("radius", 2).clamp(1, 8);
                let is_box = node.get_str("kernel", "disk").eq_ignore_ascii_case("box");
                let mode = node.get_str("mode", "dilate").to_ascii_lowercase();
                params.u_extra[0] = rad;
                params.u_extra[2] = u32::from(is_box);

                let run_one = |in_slot: NodeSlot,
                               is_erode: bool,
                               mut p: GpuParams,
                               pool: &mut PoolTracker,
                               dispatches: &mut Vec<GpuStep>|
                 -> NodeSlot {
                    p.u_extra[1] = u32::from(is_erode);
                    match in_slot.kind {
                        SlotKind::Color => {
                            p.dims[3] = 1;
                            push_c("op_morph_pass", p, None, None, None, Some(in_slot.pool_idx), None, pool, dispatches)
                        }
                        SlotKind::Scalar => {
                            p.dims[3] = 0;
                            push_s("op_morph_pass", p, Some(in_slot.pool_idx), None, None, None, pool, dispatches)
                        }
                    }
                };

                match mode.as_str() {
                    "erode" => Ok(run_one(src, true, params, pool, dispatches)),
                    "open" => {
                        let tmp = run_one(src, true, params, pool, dispatches);
                        let out = run_one(tmp, false, params, pool, dispatches);
                        match tmp.kind {
                            SlotKind::Color => pool.free_c(tmp.pool_idx),
                            SlotKind::Scalar => pool.free_s(tmp.pool_idx),
                        }
                        Ok(out)
                    }
                    "close" => {
                        let tmp = run_one(src, false, params, pool, dispatches);
                        let out = run_one(tmp, true, params, pool, dispatches);
                        match tmp.kind {
                            SlotKind::Color => pool.free_c(tmp.pool_idx),
                            SlotKind::Scalar => pool.free_s(tmp.pool_idx),
                        }
                        Ok(out)
                    }
                    _ => Ok(run_one(src, false, params, pool, dispatches)),
                }
            }
            "height_to_normal" => {
                let (s0, t0) = get_scalar_input(node, "src", slots, pool, dispatches, w, h)?;
                params.dims[3] = u32::from(node.get_str("kernel", "scharr").eq_ignore_ascii_case("scharr"));
                params.p0[0] = node.get_f32("strength", 3.5);
                let fmt = node
                    .get_ref("format")
                    .and_then(NormalFormat::from_str_name)
                    .unwrap_or(mat_nf);
                params.p0[1] = match fmt {
                    NormalFormat::OpenGl => 1.0,
                    NormalFormat::DirectX => -1.0,
                };
                let out = push_c("op_height_to_normal", params, Some(s0), None, None, None, None, pool, dispatches);
                if let Some(t) = t0 { pool.free_s(t); }
                Ok(out)
            }
            "height_to_ao" => {
                let (s0, t0) = get_scalar_input(node, "src", slots, pool, dispatches, w, h)?;
                params.u_extra[0] = node.get_u32("directions", 10);
                params.u_extra[1] = node.get_u32("steps", 8);
                params.p0 = [
                    node.get_f32("radius", 0.03),
                    node.get_f32("strength", 1.15),
                    node.get_f32("bias", 0.02),
                    0.0,
                ];
                let out = push_s("op_height_to_ao", params, Some(s0), None, None, None, pool, dispatches);
                if let Some(t) = t0 { pool.free_s(t); }
                Ok(out)
            }
            "height_to_bent_normal" => {
                let (s0, t0) = get_scalar_input(node, "src", slots, pool, dispatches, w, h)?;
                params.u_extra[0] = node.get_u32("directions", 12);
                params.u_extra[1] = node.get_u32("steps", 8);
                let fmt = node
                    .get_ref("format")
                    .and_then(NormalFormat::from_str_name)
                    .unwrap_or(mat_nf);
                let y_sign = match fmt {
                    NormalFormat::OpenGl => 1.0,
                    NormalFormat::DirectX => -1.0,
                };
                params.p0 = [
                    node.get_f32("radius", 0.03),
                    node.get_f32("strength", 1.2),
                    node.get_f32("bias", 0.02),
                    y_sign,
                ];
                let out = push_c("op_height_to_bent_normal", params, Some(s0), None, None, None, None, pool, dispatches);
                if let Some(t) = t0 { pool.free_s(t); }
                Ok(out)
            }
            "height_to_thickness" => {
                let (s0, t0) = get_scalar_input(node, "src", slots, pool, dispatches, w, h)?;
                let inv = node.get_f32("invert", 0.0) > 0.5
                    || node.get_str("invert", "false").eq_ignore_ascii_case("true");
                params.u_extra[0] = node.get_u32("directions", 10);
                params.u_extra[1] = node.get_u32("steps", 8);
                params.u_extra[2] = u32::from(inv);
                params.p0 = [
                    node.get_f32("radius", 0.04),
                    node.get_f32("strength", 1.25),
                    node.get_f32("bias", 0.02),
                    0.0,
                ];
                let out = push_s("op_height_to_thickness", params, Some(s0), None, None, None, pool, dispatches);
                if let Some(t) = t0 { pool.free_s(t); }
                Ok(out)
            }
            "normal_blend" => {
                let base_id = node
                    .get_ref("base")
                    .or_else(|| node.get_ref("a"))
                    .ok_or("normal_blend requires base")?;
                let det_id = node
                    .get_ref("detail")
                    .or_else(|| node.get_ref("b"))
                    .ok_or("normal_blend requires detail")?;
                let sb = *slots.get(base_id).ok_or("normal_blend missing base")?;
                let sd = *slots.get(det_id).ok_or("normal_blend missing detail")?;
                let (c0, tmp0) = match sb.kind {
                    SlotKind::Color => (sb.pool_idx, None),
                    SlotKind::Scalar => {
                        let c = pool.alloc_c();
                        dispatches.push(GpuStep::dispatch(DispatchSpec {
                            entry: "op_scalar_to_color",
                            params,
                            in_s0: Some(sb.pool_idx),
                            in_s1: None,
                            in_s2: None,
                            in_c0: None,
                            in_c1: None,
                            out_s: None,
                            out_c: Some(c),
                        }));
                        (c, Some(c))
                    }
                };
                let (c1, tmp1) = match sd.kind {
                    SlotKind::Color => (sd.pool_idx, None),
                    SlotKind::Scalar => {
                        let c = pool.alloc_c();
                        dispatches.push(GpuStep::dispatch(DispatchSpec {
                            entry: "op_scalar_to_color",
                            params,
                            in_s0: Some(sd.pool_idx),
                            in_s1: None,
                            in_s2: None,
                            in_c0: None,
                            in_c1: None,
                            out_s: None,
                            out_c: Some(c),
                        }));
                        (c, Some(c))
                    }
                };
                params.p0[0] = node.get_f32("strength", 1.0);
                params.dims[3] = match node.get_str("mode", "rnm").to_ascii_lowercase().as_str() {
                    "udn" => 1,
                    "whiteout" => 2,
                    _ => 0,
                };
                let out = push_c("op_normal_blend", params, None, None, None, Some(c0), Some(c1), pool, dispatches);
                if let Some(t) = tmp0 { pool.free_c(t); }
                if let Some(t) = tmp1 { pool.free_c(t); }
                Ok(out)
            }
            "curvature" => {
                let (s0, t0) = get_scalar_input(node, "src", slots, pool, dispatches, w, h)?;
                params.p0[0] = node.get_f32("radius", 0.008);
                params.p0[1] = node.get_f32("intensity", 1.5);
                params.dims[3] = match node.get_str("mode", "laplacian").to_ascii_lowercase().as_str() {
                    "convex" | "edge_wear" => 1,
                    "cavity" | "concave" => 2,
                    _ => 0,
                };
                let out = push_s("op_curvature", params, Some(s0), None, None, None, pool, dispatches);
                if let Some(t) = t0 { pool.free_s(t); }
                Ok(out)
            }
            "curvature_ms" => {
                let (s0, t0) = get_scalar_input(node, "src", slots, pool, dispatches, w, h)?;
                params.p0[0] = node.get_f32("radius", 0.01);
                params.p0[1] = node.get_f32("strength", node.get_f32("intensity", 1.5));
                params.dims[3] = match node.get_str("mode", "both").to_ascii_lowercase().as_str() {
                    "convex" | "edge_wear" | "ridge" => 1,
                    "concave" | "cavity" | "valley" => 2,
                    _ => 0,
                };
                let out = push_s("op_curvature_ms", params, Some(s0), None, None, None, pool, dispatches);
                if let Some(t) = t0 { pool.free_s(t); }
                Ok(out)
            }
            "cracks" => {
                params.u_extra[0] = node.get_u32("octaves", 2).clamp(1, 4);
                params.p0 = [
                    node.get_f32("scale", 6.0),
                    node.get_f32("width", 0.04),
                    node.get_f32("warp", 0.15),
                    node.get_f32("taper", 0.5),
                ];
                Ok(push_s("op_cracks", params, None, None, None, None, pool, dispatches))
            }
            "marble_veins" => {
                let vf = node.get_f32("veins", 4.0).clamp(1.0, 24.0);
                let (sa, ca) = node.get_f32("angle", 35.0).to_radians().sin_cos();
                let mut kx = (vf * ca).round() as i32;
                let ky = (vf * sa).round() as i32;
                if kx == 0 && ky == 0 {
                    kx = vf.round().max(1.0) as i32;
                }
                params.u_extra[0] = node.get_u32("octaves", 4).clamp(1, 8);
                params.p0 = [
                    kx as f32,
                    ky as f32,
                    node.get_f32("turbulence", 0.65),
                    node.get_f32("sharpness", 3.0),
                ];
                Ok(push_s("op_marble_veins", params, None, None, None, None, pool, dispatches))
            }
            "shape_splatter" => {
                params.u_extra[0] = node.get_u32("count", 48).clamp(1, 256);
                params.u_extra[1] = match node.get_str("shape", "circle").to_ascii_lowercase().as_str() {
                    "square" | "box" | "tile" => 1,
                    "diamond" | "rhombus" => 2,
                    "pebble" | "stone" | "rock" | "gravel" => 3,
                    _ => 0,
                };
                params.u_extra[2] = u32::from(node.get_str("blend", "max").eq_ignore_ascii_case("add"));
                params.p0 = [
                    node.get_f32("radius", 0.06),
                    node.get_f32("scale_var", 0.4),
                    node.get_f32("softness", 0.15),
                    0.0,
                ];
                Ok(push_s("op_shape_splatter", params, None, None, None, None, pool, dispatches))
            }
            "scales" => {
                params.u_extra[0] = node.get_u32("cols", 8).clamp(2, 64);
                params.u_extra[1] = node.get_u32("rows", 8).clamp(2, 64);
                params.u_extra[2] = u32::from(node.get_str("out", "height").eq_ignore_ascii_case("id"));
                params.p0 = [
                    node.get_f32("overlap", 0.35),
                    node.get_f32("bevel", 0.25),
                    node.get_f32("jitter", 0.1),
                    0.0,
                ];
                Ok(push_s("op_scales", params, None, None, None, None, pool, dispatches))
            }
            "knurling" => {
                params.u_extra[0] = node.get_u32("cells_x", 16).clamp(2, 128);
                params.u_extra[1] = node.get_u32("cells_y", 16).clamp(2, 128);
                params.u_extra[2] = u32::from(
                    node.get_str("mode", "diamond").eq_ignore_ascii_case("straight")
                        || node.get_str("mode", "diamond").eq_ignore_ascii_case("linear"),
                );
                params.p0 = [
                    node.get_f32("flat_top", 0.15),
                    node.get_f32("bevel", 0.35),
                    0.0,
                    0.0,
                ];
                Ok(push_s("op_knurling", params, None, None, None, None, pool, dispatches))
            }
            "caustics" => {
                params.u_extra[0] = node.get_u32("octaves", 2).clamp(1, 4);
                params.p0 = [
                    node.get_f32("scale", 6.0),
                    node.get_f32("sharpness", 4.0),
                    node.get_f32("distortion", 0.35),
                    0.0,
                ];
                Ok(push_s("op_caustics", params, None, None, None, None, pool, dispatches))
            }
            "crystal_facets" => {
                params.p0 = [
                    node.get_f32("scale", 8.0),
                    node.get_f32("jitter", 0.85),
                    node.get_f32("tilt", 0.6),
                    0.0,
                ];
                Ok(push_s("op_crystal_facets", params, None, None, None, None, pool, dispatches))
            }
            "edge_mask" => {
                let src_id = node.get_ref("src").ok_or("edge_mask requires src")?;
                let src = *slots.get(src_id).ok_or("edge_mask missing src")?;
                let inv = node.get_f32("invert", 0.0) > 0.5
                    || node.get_str("invert", "false").eq_ignore_ascii_case("true");
                params.u_extra[0] = u32::from(inv);
                params.p0 = [
                    node.get_f32("width", 1.5),
                    node.get_f32("threshold", 0.08),
                    node.get_f32("softness", 0.1),
                    0.0,
                ];
                match src.kind {
                    SlotKind::Color => {
                        params.dims[3] = 1;
                        Ok(push_s("op_edge_mask", params, None, None, None, Some(src.pool_idx), pool, dispatches))
                    }
                    SlotKind::Scalar => {
                        params.dims[3] = 0;
                        Ok(push_s("op_edge_mask", params, Some(src.pool_idx), None, None, None, pool, dispatches))
                    }
                }
            }
            "kuwahara" => {
                let src_id = node.get_ref("src").ok_or("kuwahara requires src")?;
                let src = *slots.get(src_id).ok_or("kuwahara missing src")?;
                params.u_extra[0] = node.get_u32("radius", 3).clamp(1, 8);
                match src.kind {
                    SlotKind::Color => {
                        params.dims[3] = 1;
                        Ok(push_c("op_kuwahara", params, None, None, None, Some(src.pool_idx), None, pool, dispatches))
                    }
                    SlotKind::Scalar => {
                        params.dims[3] = 0;
                        Ok(push_s("op_kuwahara", params, Some(src.pool_idx), None, None, None, pool, dispatches))
                    }
                }
            }
            "weathering" => {
                let (sh, th) = get_scalar_input(node, "height", slots, pool, dispatches, w, h)?;
                let (sa, ta) = get_scalar_input(node, "ao", slots, pool, dispatches, w, h)?;
                let (sc, tc) = get_scalar_input(node, "curv", slots, pool, dispatches, w, h)?;
                params.dims[3] = match node.get_str("kind", "moss").to_ascii_lowercase().as_str() {
                    "rust" => 1,
                    "water" | "puddle" => 2,
                    "dust" | "dirt" => 3,
                    _ => 0,
                };
                params.p0[0] = node.get_f32("amount", 0.35);
                let out = push_s("op_weathering", params, Some(sh), Some(sa), Some(sc), None, pool, dispatches);
                if let Some(t) = th { pool.free_s(t); }
                if let Some(t) = ta { pool.free_s(t); }
                if let Some(t) = tc { pool.free_s(t); }
                Ok(out)
            }
            "blend" => {
                let a_id = node.get_ref("a").ok_or("blend requires a")?;
                let b_id = node.get_ref("b").ok_or("blend requires b")?;
                let sa = *slots.get(a_id).ok_or("blend missing a")?;
                let sb = *slots.get(b_id).ok_or("blend missing b")?;
                let (mask_idx, tm) = if node.get_ref("mask").is_some() {
                    let (mi, t) = get_scalar_input(node, "mask", slots, pool, dispatches, w, h)?;
                    (Some(mi), t)
                } else {
                    (None, None)
                };
                params.dims[3] = match node.get_str("mode", "mix").to_ascii_lowercase().as_str() {
                    "add" => 1,
                    "sub" | "subtract" => 2,
                    "mul" | "multiply" => 3,
                    "screen" => 4,
                    "overlay" => 5,
                    "min" | "darken" => 6,
                    "max" | "lighten" => 7,
                    "soft_light" => 8,
                    "height_blend" => 9,
                    _ => 0,
                };
                let is_col = matches!(sa.kind, SlotKind::Color) || matches!(sb.kind, SlotKind::Color);
                params.u_extra[0] = u32::from(is_col);
                params.u_extra[1] = u32::from(mask_idx.is_some());
                params.u_extra[2] = u32::from(matches!(sa.kind, SlotKind::Color))
                    | (u32::from(matches!(sb.kind, SlotKind::Color)) << 1);
                params.p0[0] = node.get_f32("opacity", 1.0);
                params.p0[1] = node.get_f32("contrast", 0.2);

                let in_s0 = matches!(sa.kind, SlotKind::Scalar).then_some(sa.pool_idx);
                let in_s1 = matches!(sb.kind, SlotKind::Scalar).then_some(sb.pool_idx);
                let in_c0 = matches!(sa.kind, SlotKind::Color).then_some(sa.pool_idx);
                let in_c1 = matches!(sb.kind, SlotKind::Color).then_some(sb.pool_idx);

                let out = if is_col {
                    push_c("op_blend", params, in_s0, in_s1, mask_idx, in_c0, in_c1, pool, dispatches)
                } else {
                    push_s("op_blend", params, in_s0, in_s1, mask_idx, None, pool, dispatches)
                };
                if let Some(t) = tm { pool.free_s(t); }
                Ok(out)
            }
            "height_blend" => {
                let a_id = node.get_ref("a").ok_or("height_blend requires a")?;
                let b_id = node.get_ref("b").ok_or("height_blend requires b")?;
                let sa = *slots.get(a_id).ok_or("height_blend missing a")?;
                let sb = *slots.get(b_id).ok_or("height_blend missing b")?;
                let (ha_s, tha) = get_scalar_input(node, "ha", slots, pool, dispatches, w, h)?;
                let (hb_s, thb) = get_scalar_input(node, "hb", slots, pool, dispatches, w, h)?;
                let (mask_idx, tm) = if node.get_ref("mask").is_some() {
                    let (mi, t) = get_scalar_input(node, "mask", slots, pool, dispatches, w, h)?;
                    (Some(mi), t)
                } else {
                    (None, None)
                };

                // Pass 1: compute physical height-competition blend mask `t_w`
                let mut mp = params;
                mp.u_extra[0] = u32::from(mask_idx.is_some());
                mp.p0[0] = node.get_f32("contrast", 0.15);
                let t_slot = push_s("op_height_blend_mask", mp, Some(ha_s), Some(hb_s), mask_idx, None, pool, dispatches);
                if let Some(t) = tha { pool.free_s(t); }
                if let Some(t) = thb { pool.free_s(t); }
                if let Some(t) = tm { pool.free_s(t); }

                // Pass 2: mix layer A and B (Scalar or Color) using `t_slot`
                let mut bp = params;
                bp.dims[3] = 0; // mix
                let is_col = matches!(sa.kind, SlotKind::Color) || matches!(sb.kind, SlotKind::Color);
                bp.u_extra[0] = u32::from(is_col);
                bp.u_extra[1] = 1; // has mask
                bp.u_extra[2] = u32::from(matches!(sa.kind, SlotKind::Color))
                    | (u32::from(matches!(sb.kind, SlotKind::Color)) << 1);
                bp.p0[0] = 1.0; // opacity = 1.0

                let in_s0 = matches!(sa.kind, SlotKind::Scalar).then_some(sa.pool_idx);
                let in_s1 = matches!(sb.kind, SlotKind::Scalar).then_some(sb.pool_idx);
                let in_c0 = matches!(sa.kind, SlotKind::Color).then_some(sa.pool_idx);
                let in_c1 = matches!(sb.kind, SlotKind::Color).then_some(sb.pool_idx);

                let out = if is_col {
                    push_c("op_blend", bp, in_s0, in_s1, Some(t_slot.pool_idx), in_c0, in_c1, pool, dispatches)
                } else {
                    push_s("op_blend", bp, in_s0, in_s1, Some(t_slot.pool_idx), None, pool, dispatches)
                };
                pool.free_s(t_slot.pool_idx);
                Ok(out)
            }
            "color_ramp" => {
                let (s0, t0) = get_scalar_input(node, "src", slots, pool, dispatches, w, h)?;
                let mut stops = node.get_stops("stops");
                crate::compact_sort_by(&mut stops, |a, b| a.0.total_cmp(&b.0));
                let n = stops.len().clamp(1, 16);
                params.u_extra[3] = n as u32;
                for (i, &(pos, rgb)) in stops.iter().take(n).enumerate() {
                    params.stops[i] = [rgb[0], rgb[1], rgb[2], pos];
                }
                let out = push_c("op_color_ramp", params, Some(s0), None, None, None, None, pool, dispatches);
                if let Some(t) = t0 { pool.free_s(t); }
                Ok(out)
            }
            "gradient_dynamic" => {
                let (s0, t0) = get_scalar_input(node, "src", slots, pool, dispatches, w, h)?;
                let grad_id = node
                    .get_ref("gradient")
                    .ok_or("gradient_dynamic requires gradient")?;
                let grad_slot = *slots
                    .get(grad_id)
                    .ok_or("gradient_dynamic missing gradient")?;
                let (c0, tmp_c) = match grad_slot.kind {
                    SlotKind::Color => (grad_slot.pool_idx, None),
                    SlotKind::Scalar => {
                        let c = pool.alloc_c();
                        dispatches.push(GpuStep::dispatch(DispatchSpec {
                            entry: "op_scalar_to_color",
                            params,
                            in_s0: Some(grad_slot.pool_idx),
                            in_s1: None,
                            in_s2: None,
                            in_c0: None,
                            in_c1: None,
                            out_s: None,
                            out_c: Some(c),
                        }));
                        (c, Some(c))
                    }
                };
                let is_v = matches!(
                    node.get_str("axis", "u").to_ascii_lowercase().as_str(),
                    "v" | "y" | "vertical"
                );
                params.dims[3] = u32::from(is_v);
                params.p0[0] = node.get_f32("v_pos", node.get_f32("pos", 0.5));
                let out = push_c(
                    "op_gradient_dynamic",
                    params,
                    Some(s0),
                    None,
                    None,
                    Some(c0),
                    None,
                    pool,
                    dispatches,
                );
                if let Some(t) = t0 { pool.free_s(t); }
                if let Some(t) = tmp_c { pool.free_c(t); }
                Ok(out)
            }
            "quantize" => {
                let src_id = node.get_ref("src").ok_or("quantize requires src")?;
                let src = *slots.get(src_id).ok_or("quantize missing src")?;
                params.u_extra[0] = node.get_u32("steps", 8).clamp(2, 256);
                params.p0 = [
                    node.get_f32("dither", 0.0).clamp(0.0, 1.0),
                    node.get_f32("softness", 0.0).clamp(0.0, 1.0),
                    0.0,
                    0.0,
                ];
                match src.kind {
                    SlotKind::Color => {
                        params.dims[3] = 1;
                        Ok(push_c("op_quantize", params, None, None, None, Some(src.pool_idx), None, pool, dispatches))
                    }
                    SlotKind::Scalar => {
                        params.dims[3] = 0;
                        Ok(push_s("op_quantize", params, Some(src.pool_idx), None, None, None, pool, dispatches))
                    }
                }
            }
            "dir_blur" => {
                let src_id = node.get_ref("src").ok_or("dir_blur requires src")?;
                let src = *slots.get(src_id).ok_or("dir_blur missing src")?;
                params.u_extra[0] = node.get_u32("samples", 16).clamp(3, 64);
                params.u_extra[1] = u32::from(node.get_str("kernel", "gaussian").eq_ignore_ascii_case("box"));
                params.p0 = [
                    node.get_f32("angle", 0.0),
                    node.get_f32("length", 0.04),
                    0.0,
                    0.0,
                ];
                match src.kind {
                    SlotKind::Color => {
                        params.dims[3] = 1;
                        Ok(push_c("op_dir_blur", params, None, None, None, Some(src.pool_idx), None, pool, dispatches))
                    }
                    SlotKind::Scalar => {
                        params.dims[3] = 0;
                        Ok(push_s("op_dir_blur", params, Some(src.pool_idx), None, None, None, pool, dispatches))
                    }
                }
            }
            "reaction_diffusion" => {
                let feed = node.get_f32("feed", 0.037).clamp(0.01, 0.09);
                let kill = node.get_f32("kill", 0.060).clamp(0.03, 0.075);
                let iters = node.get_u32("iters", 200).clamp(20, 600);
                let sc = node.get_f32("scale", 4.0).clamp(1.0, 16.0);
                let grid = (sc.round() as u32).clamp(2, 16);
                let step_px = ((w.max(h) as f32) / (sc * 32.0)).round().max(1.0) as u32;

                let mut c_a = pool.alloc_c();
                let mut c_b = pool.alloc_c();
                let mut ip = params;
                ip.u_extra[0] = grid;
                dispatches.push(GpuStep::dispatch(DispatchSpec {
                    entry: "op_rd_init",
                    params: ip,
                    in_s0: None,
                    in_s1: None,
                    in_s2: None,
                    in_c0: None,
                    in_c1: None,
                    out_s: None,
                    out_c: Some(c_a),
                }));

                let mut sp = params;
                sp.u_extra[0] = step_px;
                sp.p0 = [feed, kill, 0.0, 0.0];
                for _ in 0..iters {
                    dispatches.push(GpuStep::dispatch(DispatchSpec {
                        entry: "op_rd_step",
                        params: sp,
                        in_s0: None,
                        in_s1: None,
                        in_s2: None,
                        in_c0: Some(c_a),
                        in_c1: None,
                        out_s: None,
                        out_c: Some(c_b),
                    }));
                    std::mem::swap(&mut c_a, &mut c_b);
                }

                let out_s = pool.alloc_s();
                dispatches.push(GpuStep::dispatch(DispatchSpec {
                    entry: "op_rd_finish",
                    params,
                    in_s0: None,
                    in_s1: None,
                    in_s2: None,
                    in_c0: Some(c_a),
                    in_c1: None,
                    out_s: Some(out_s),
                    out_c: None,
                }));
                pool.free_c(c_a);
                pool.free_c(c_b);
                Ok(NodeSlot {
                    kind: SlotKind::Scalar,
                    pool_idx: out_s,
                })
            }
            "hsl_adjust" => {
                let src_id = node.get_ref("src").ok_or("hsl_adjust requires src")?;
                let src = *slots.get(src_id).ok_or("hsl_adjust missing src")?;
                let (src_c, tmp_c) = match src.kind {
                    SlotKind::Color => (src.pool_idx, None),
                    SlotKind::Scalar => {
                        let c = pool.alloc_c();
                        dispatches.push(GpuStep::dispatch(DispatchSpec {
                            entry: "op_scalar_to_color",
                            params,
                            in_s0: Some(src.pool_idx),
                            in_s1: None,
                            in_s2: None,
                            in_c0: None,
                            in_c1: None,
                            out_s: None,
                            out_c: Some(c),
                        }));
                        (c, Some(c))
                    }
                };
                params.p0 = [
                    node.get_f32("hue", 0.0),
                    node.get_f32("sat", 1.0),
                    node.get_f32("light", 0.0),
                    node.get_f32("contrast", 1.0),
                ];
                params.p1[0] = node.get_f32("exposure", 0.0);
                let out = push_c("op_hsl_adjust", params, None, None, None, Some(src_c), None, pool, dispatches);
                if let Some(t) = tmp_c { pool.free_c(t); }
                Ok(out)
            }
            "color_balance" => {
                let src_id = node.get_ref("src").ok_or("color_balance requires src")?;
                let src = *slots.get(src_id).ok_or("color_balance missing src")?;
                let (src_c, tmp_c) = match src.kind {
                    SlotKind::Color => (src.pool_idx, None),
                    SlotKind::Scalar => {
                        let c = pool.alloc_c();
                        dispatches.push(GpuStep::dispatch(DispatchSpec {
                            entry: "op_scalar_to_color",
                            params,
                            in_s0: Some(src.pool_idx),
                            in_s1: None,
                            in_s2: None,
                            in_c0: None,
                            in_c1: None,
                            out_s: None,
                            out_c: Some(c),
                        }));
                        (c, Some(c))
                    }
                };
                let preserve_luma = node.get_f32("preserve_luma", 0.0) > 0.5
                    || node
                        .get_str("preserve_luma", "false")
                        .eq_ignore_ascii_case("true");
                params.p0 = [
                    node.get_f32("shadow_r", node.get_f32("sr", 0.0)),
                    node.get_f32("shadow_g", node.get_f32("sg", 0.0)),
                    node.get_f32("shadow_b", node.get_f32("sb", 0.0)),
                    if preserve_luma { 1.0 } else { 0.0 },
                ];
                params.p1 = [
                    node.get_f32("mid_r", node.get_f32("mr", 0.0)),
                    node.get_f32("mid_g", node.get_f32("mg", 0.0)),
                    node.get_f32("mid_b", node.get_f32("mb", 0.0)),
                    0.0,
                ];
                params.p2 = [
                    node.get_f32("high_r", node.get_f32("hr", 0.0)),
                    node.get_f32("high_g", node.get_f32("hg", 0.0)),
                    node.get_f32("high_b", node.get_f32("hb", 0.0)),
                    0.0,
                ];
                let out = push_c("op_color_balance", params, None, None, None, Some(src_c), None, pool, dispatches);
                if let Some(t) = tmp_c { pool.free_c(t); }
                Ok(out)
            }
            "flow_warp" => {
                let src_id = node.get_ref("src").ok_or("flow_warp requires src")?;
                let src = *slots.get(src_id).ok_or("flow_warp missing src")?;
                let (guide_s, tmp_g) = get_scalar_input(node, "guide", slots, pool, dispatches, w, h)?;
                params.u_extra[0] = node.get_u32("steps", 4).clamp(1, 16);
                params.p0 = [
                    node.get_f32("strength", 0.04),
                    node.get_f32("gravity", 0.5),
                    0.0,
                    0.0,
                ];
                let out = match src.kind {
                    SlotKind::Color => {
                        params.dims[3] = 1;
                        push_c(
                            "op_flow_warp",
                            params,
                            None,
                            Some(guide_s),
                            None,
                            Some(src.pool_idx),
                            None,
                            pool,
                            dispatches,
                        )
                    }
                    SlotKind::Scalar => {
                        params.dims[3] = 0;
                        push_s(
                            "op_flow_warp",
                            params,
                            Some(src.pool_idx),
                            Some(guide_s),
                            None,
                            None,
                            pool,
                            dispatches,
                        )
                    }
                };
                if let Some(t) = tmp_g { pool.free_s(t); }
                Ok(out)
            }
            "transform" => {
                let src_id = node.get_ref("src").ok_or("transform requires src")?;
                let src = *slots.get(src_id).ok_or("transform missing src")?;
                params.p0 = [
                    node.get_f32("offset_x", 0.0),
                    node.get_f32("offset_y", 0.0),
                    node.get_f32("tile_x", 1.0),
                    node.get_f32("tile_y", 1.0),
                ];
                params.u_extra[0] = (node.get_f32("rot_90", 0.0).round() as i32).rem_euclid(4) as u32;
                match src.kind {
                    SlotKind::Color => {
                        params.dims[3] = 1;
                        Ok(push_c("op_transform", params, None, None, None, Some(src.pool_idx), None, pool, dispatches))
                    }
                    SlotKind::Scalar => {
                        params.dims[3] = 0;
                        Ok(push_s("op_transform", params, Some(src.pool_idx), None, None, None, pool, dispatches))
                    }
                }
            }
            "invert" => {
                let src_id = node.get_ref("src").ok_or("invert requires src")?;
                let src = *slots.get(src_id).ok_or("invert missing src")?;
                match src.kind {
                    SlotKind::Color => {
                        params.dims[3] = 1;
                        Ok(push_c("op_invert", params, None, None, None, Some(src.pool_idx), None, pool, dispatches))
                    }
                    SlotKind::Scalar => {
                        params.dims[3] = 0;
                        Ok(push_s("op_invert", params, Some(src.pool_idx), None, None, None, pool, dispatches))
                    }
                }
            }
            "math" => {
                let key_a = if node.get_ref("a").is_some() { "a" } else { "src" };
                let (s0, t0) = get_scalar_input(node, key_a, slots, pool, dispatches, w, h)?;
                let (s1, t1) = if node.get_ref("b").is_some() {
                    let (b, t) = get_scalar_input(node, "b", slots, pool, dispatches, w, h)?;
                    (Some(b), t)
                } else {
                    (None, None)
                };
                params.u_extra[0] = u32::from(s1.is_some());
                params.dims[3] = match node.get_str("op", "mul").to_ascii_lowercase().as_str() {
                    "add" => 0,
                    "sub" => 1,
                    "mul" => 2,
                    "div" => 3,
                    "pow" => 4,
                    "min" => 5,
                    "max" => 6,
                    "abs" => 7,
                    "clamp" => 8,
                    "smoothstep" => 9,
                    _ => 2,
                };
                params.p0 = [
                    node.get_f32("value", 1.0),
                    node.get_f32("min", 0.0),
                    node.get_f32("max", 1.0),
                    0.0,
                ];
                let out = push_s("op_math", params, Some(s0), s1, None, None, pool, dispatches);
                if let Some(t) = t0 { pool.free_s(t); }
                if let Some(t) = t1 { pool.free_s(t); }
                Ok(out)
            }
            "pbr_clamp" => {
                let src_id = node.get_ref("src").ok_or("pbr_clamp requires src")?;
                let src = *slots.get(src_id).ok_or("pbr_clamp missing src")?;
                let (src_c, tmp_c) = match src.kind {
                    SlotKind::Color => (src.pool_idx, None),
                    SlotKind::Scalar => {
                        let c = pool.alloc_c();
                        dispatches.push(GpuStep::dispatch(DispatchSpec {
                            entry: "op_scalar_to_color",
                            params,
                            in_s0: Some(src.pool_idx),
                            in_s1: None,
                            in_s2: None,
                            in_c0: None,
                            in_c1: None,
                            out_s: None,
                            out_c: Some(c),
                        }));
                        (c, Some(c))
                    }
                };
                let (met_s, tm) = if node.get_ref("metallic").is_some() {
                    let (m, t) = get_scalar_input(node, "metallic", slots, pool, dispatches, w, h)?;
                    (Some(m), t)
                } else {
                    (None, None)
                };
                params.u_extra[0] = u32::from(met_s.is_some());
                params.p0[0] = node.get_f32("min_luma", 0.03);
                params.p0[1] = node.get_f32("max_luma", 0.85);
                let out = push_c("op_pbr_clamp", params, met_s, None, None, Some(src_c), None, pool, dispatches);
                if let Some(t) = tmp_c { pool.free_c(t); }
                if let Some(t) = tm { pool.free_s(t); }
                Ok(out)
            }
            "normal_normalize" => {
                let src_id = node.get_ref("src").ok_or("normal_normalize requires src")?;
                let src = *slots.get(src_id).ok_or("normal_normalize missing src")?;
                params.p0[0] = node.get_f32("min_z", 0.15);
                Ok(push_c(
                    "op_normal_normalize",
                    params,
                    None,
                    None,
                    None,
                    Some(src.pool_idx),
                    None,
                    pool,
                    dispatches,
                ))
            }
            "seam_fix" => {
                let src_id = node.get_ref("src").ok_or("seam_fix requires src")?;
                let src = *slots.get(src_id).ok_or("seam_fix missing src")?;
                params.p0[0] = node.get_f32("width", 0.06);
                match src.kind {
                    SlotKind::Color => {
                        params.dims[3] = 1;
                        Ok(push_c("op_seam_fix", params, None, None, None, Some(src.pool_idx), None, pool, dispatches))
                    }
                    SlotKind::Scalar => {
                        params.dims[3] = 0;
                        Ok(push_s("op_seam_fix", params, Some(src.pool_idx), None, None, None, pool, dispatches))
                    }
                }
            }
            "spline_stroke" => {
                let pts: Vec<(f32, f32)> = match node.get_arg("points") {
                    Some(ArgVal::Curve(p)) if p.len() >= 2 => p.iter().copied().take(16).collect(),
                    _ => vec![(0.0, 0.5), (0.33, 0.72), (0.67, 0.28), (1.0, 0.5)],
                };
                for (i, &(px, py)) in pts.iter().enumerate() {
                    params.stops[i] = [px, py, 0.0, 0.0];
                }
                let closed = node.get_f32("closed", 0.0) > 0.5
                    || node.get_str("closed", "false").eq_ignore_ascii_case("true");
                let poly = node.get_str("mode", "bezier").eq_ignore_ascii_case("polyline");
                params.u_extra[0] = pts.len() as u32;
                params.u_extra[1] = u32::from(closed);
                params.u_extra[2] = u32::from(poly);
                params.p0 = [
                    node.get_f32("width", 0.035),
                    node.get_f32("softness", 0.01),
                    node.get_f32("repeat", 1.0),
                    0.0,
                ];
                Ok(push_s("op_spline_stroke", params, None, None, None, None, pool, dispatches))
            }
            "stochastic_tile" => {
                let src_id = node.get_ref("src").ok_or("stochastic_tile requires src")?;
                let src = *slots.get(src_id).ok_or("stochastic_tile missing src")?;
                let scale = node.get_f32("scale", 4.0);
                let px = (scale.round() as i32).clamp(2, 32);
                let py = (((px as f32 * 0.866_025_4).round() as i32).max(2) + 1) & !1;
                let rj = node.get_f32("rot_jitter", 0.35).clamp(0.0, 1.0);
                let blend = node.get_f32("blend", 0.38).clamp(0.05, 1.0);
                let p_exp = 1.0 + (1.0 - blend) * 3.0;
                let margin = (0.65 / px as f32).clamp(0.05, 0.38);
                let span = (1.0 - 2.0 * margin).max(0.1);
                params.u_extra[0] = px as u32;
                params.u_extra[1] = py as u32;
                params.p0 = [rj, p_exp, margin, span];
                match src.kind {
                    SlotKind::Color => {
                        params.dims[3] = 1;
                        Ok(push_c("op_stochastic_tile", params, None, None, None, Some(src.pool_idx), None, pool, dispatches))
                    }
                    SlotKind::Scalar => {
                        params.dims[3] = 0;
                        Ok(push_s("op_stochastic_tile", params, Some(src.pool_idx), None, None, None, pool, dispatches))
                    }
                }
            }
            "tile_heal" => {
                let src_id = node.get_ref("src").ok_or("tile_heal requires src")?;
                let src = *slots.get(src_id).ok_or("tile_heal missing src")?;
                params.u_extra[0] = u32::from(node.get_str("mode", "diamond").eq_ignore_ascii_case("hex"));
                params.p0[0] = node.get_f32("blend", 0.22).clamp(0.05, 0.48);
                match src.kind {
                    SlotKind::Color => {
                        params.dims[3] = 1;
                        Ok(push_c("op_tile_heal", params, None, None, None, Some(src.pool_idx), None, pool, dispatches))
                    }
                    SlotKind::Scalar => {
                        params.dims[3] = 0;
                        Ok(push_s("op_tile_heal", params, Some(src.pool_idx), None, None, None, pool, dispatches))
                    }
                }
            }
            "delight" => {
                let src_id = node.get_ref("src").ok_or("delight requires src")?;
                let src = *slots.get(src_id).ok_or("delight missing src")?;
                let r1 = node.get_f32("radius", 0.05).clamp(0.01, 0.08);
                let r2 = (r1 * 2.5).clamp(0.06, 0.1);
                let st = node.get_f32("strength", 0.7).clamp(0.0, 1.0);
                let (luma_s, tmp_luma) = get_scalar_input(node, "src", slots, pool, dispatches, w, h)?;

                // Pass 1: l_blur = gaussian_blur(luma, r1)
                let mid1 = pool.alloc_s();
                let l_blur = pool.alloc_s();
                let mut bh1 = params;
                bh1.p0[0] = r1;
                bh1.dims[3] = 0;
                dispatches.push(GpuStep::dispatch(DispatchSpec {
                    entry: "op_blur_sep",
                    params: bh1,
                    in_s0: Some(luma_s),
                    in_s1: None,
                    in_s2: None,
                    in_c0: None,
                    in_c1: None,
                    out_s: Some(mid1),
                    out_c: None,
                }));
                let mut bv1 = bh1;
                bv1.dims[3] = 1;
                dispatches.push(GpuStep::dispatch(DispatchSpec {
                    entry: "op_blur_sep",
                    params: bv1,
                    in_s0: Some(mid1),
                    in_s1: None,
                    in_s2: None,
                    in_c0: None,
                    in_c1: None,
                    out_s: Some(l_blur),
                    out_c: None,
                }));
                pool.free_s(mid1);
                if let Some(t) = tmp_luma { pool.free_s(t); }

                // Pass 2 & 3: l_wide = gaussian_blur(gaussian_blur(l_blur, r2), r2)
                let mid2 = pool.alloc_s();
                let l_wide_1 = pool.alloc_s();
                let mut bh2 = params;
                bh2.p0[0] = r2;
                bh2.dims[3] = 0;
                dispatches.push(GpuStep::dispatch(DispatchSpec {
                    entry: "op_blur_sep",
                    params: bh2,
                    in_s0: Some(l_blur),
                    in_s1: None,
                    in_s2: None,
                    in_c0: None,
                    in_c1: None,
                    out_s: Some(mid2),
                    out_c: None,
                }));
                let mut bv2 = bh2;
                bv2.dims[3] = 1;
                dispatches.push(GpuStep::dispatch(DispatchSpec {
                    entry: "op_blur_sep",
                    params: bv2,
                    in_s0: Some(mid2),
                    in_s1: None,
                    in_s2: None,
                    in_c0: None,
                    in_c1: None,
                    out_s: Some(l_wide_1),
                    out_c: None,
                }));
                let l_wide = pool.alloc_s();
                dispatches.push(GpuStep::dispatch(DispatchSpec {
                    entry: "op_blur_sep",
                    params: bh2,
                    in_s0: Some(l_wide_1),
                    in_s1: None,
                    in_s2: None,
                    in_c0: None,
                    in_c1: None,
                    out_s: Some(mid2),
                    out_c: None,
                }));
                dispatches.push(GpuStep::dispatch(DispatchSpec {
                    entry: "op_blur_sep",
                    params: bv2,
                    in_s0: Some(mid2),
                    in_s1: None,
                    in_s2: None,
                    in_c0: None,
                    in_c1: None,
                    out_s: Some(l_wide),
                    out_c: None,
                }));
                pool.free_s(mid2);
                pool.free_s(l_wide_1);

                let mut ap = params;
                ap.p0[0] = st;
                let out = match src.kind {
                    SlotKind::Color => {
                        ap.dims[3] = 1;
                        push_c(
                            "op_delight_apply",
                            ap,
                            None,
                            Some(l_blur),
                            Some(l_wide),
                            Some(src.pool_idx),
                            None,
                            pool,
                            dispatches,
                        )
                    }
                    SlotKind::Scalar => {
                        ap.dims[3] = 0;
                        push_s(
                            "op_delight_apply",
                            ap,
                            Some(src.pool_idx),
                            Some(l_blur),
                            Some(l_wide),
                            None,
                            pool,
                            dispatches,
                        )
                    }
                };
                pool.free_s(l_blur);
                pool.free_s(l_wide);
                Ok(out)
            }
            "herringbone" => {
                params.u_extra[0] = node.get_u32("scale", 4);
                params.u_extra[1] = node.get_u32("ratio", 2);
                params.u_extra[2] =
                    match node.get_str("out", "height").to_ascii_lowercase().as_str() {
                        "id" => 1,
                        "orient" | "orientation" | "dir" => 2,
                        _ => 0,
                    };
                params.p0[0] = node.get_f32("grout", 0.06);
                params.p0[1] = node.get_f32("bevel", 0.12);
                Ok(push_s("op_herringbone", params, None, None, None, None, pool, dispatches))
            }
            "chevron" => {
                params.u_extra[0] = node.get_u32("cols", 4);
                params.u_extra[1] = node.get_u32("rows", 6);
                params.u_extra[2] =
                    match node.get_str("out", "height").to_ascii_lowercase().as_str() {
                        "id" => 1,
                        "side" | "wing" | "dir" => 2,
                        _ => 0,
                    };
                params.p0[0] = node.get_f32("slope", 1.0);
                params.p0[1] = node.get_f32("grout", 0.04);
                params.p0[2] = node.get_f32("bevel", 0.12);
                Ok(push_s("op_chevron", params, None, None, None, None, pool, dispatches))
            }
            "unsharp_mask" => {
                let src_id = node.get_ref("src").ok_or("unsharp_mask requires src")?;
                let src = *slots.get(src_id).ok_or("unsharp_mask missing src")?;
                params.p0[0] = node.get_f32("radius", 3.0);
                params.p0[1] = node.get_f32("amount", 1.2);
                params.p0[2] = node.get_f32("threshold", 0.02);
                let out = match src.kind {
                    SlotKind::Scalar => {
                        params.dims[3] = 0;
                        push_s("op_unsharp_mask", params, Some(src.pool_idx), None, None, None, pool, dispatches)
                    }
                    SlotKind::Color => {
                        params.dims[3] = 1;
                        push_c("op_unsharp_mask", params, None, None, None, Some(src.pool_idx), None, pool, dispatches)
                    }
                };
                Ok(out)
            }
            "diamond_plate" => {
                params.u_extra[0] = node.get_u32("scale", 6);
                params.u_extra[1] = node.get_u32("bars", 5);
                params.p0[0] = node.get_f32("length", 0.65);
                params.p0[1] = node.get_f32("width", 0.22);
                params.p0[2] = node.get_f32("bevel", 0.25);
                Ok(push_s("op_diamond_plate", params, None, None, None, None, pool, dispatches))
            }
            "posterize_smooth" => {
                let src_id = node.get_ref("src").ok_or("posterize_smooth requires src")?;
                let src = *slots.get(src_id).ok_or("posterize_smooth missing src")?;
                params.p0[0] = node.get_f32("levels", 6.0);
                params.p0[1] = node.get_f32("softness", 0.15);
                let out = match src.kind {
                    SlotKind::Scalar => {
                        params.dims[3] = 0;
                        push_s("op_posterize_smooth", params, Some(src.pool_idx), None, None, None, pool, dispatches)
                    }
                    SlotKind::Color => {
                        params.dims[3] = 1;
                        push_c("op_posterize_smooth", params, None, None, None, Some(src.pool_idx), None, pool, dispatches)
                    }
                };
                Ok(out)
            }
            "stained_glass" => {
                params.u_extra[0] = node.get_u32("scale", 8);
                params.u_extra[1] = match node.get_str("out", "height").to_ascii_lowercase().as_str() {
                    "id" => 1,
                    "lead" | "frame" | "solder" => 2,
                    _ => 0,
                };
                params.p0[0] = node.get_f32("lead_width", 0.05);
                params.p0[1] = node.get_f32("bevel", 0.12);
                params.p0[2] = node.get_f32("jitter", 0.85);
                Ok(push_s("op_stained_glass", params, None, None, None, None, pool, dispatches))
            }
            "crosshatch" => {
                let (s0, tmp) = if node.get_ref("src").is_some() {
                    let (s, t) = get_scalar_input(node, "src", slots, pool, dispatches, w, h)?;
                    params.dims[3] = 1;
                    (Some(s), t)
                } else {
                    params.dims[3] = 0;
                    (None, None)
                };
                params.p0[0] = node.get_f32("cells", 16.0);
                params.p0[1] = node.get_f32("angle", 45.0);
                params.p0[2] = node.get_f32("line_width", 0.25);
                params.u_extra[0] = node.get_u32("layers", 3);
                let out = push_s("op_crosshatch", params, s0, None, None, None, pool, dispatches);
                if let Some(t) = tmp {
                    pool.free_s(t);
                }
                Ok(out)
            }
            "rivets" => {
                params.u_extra[0] = node.get_u32("cols", 8);
                params.u_extra[1] = node.get_u32("rows", 8);
                params.u_extra[2] = match node.get_str("shape", "dome").to_ascii_lowercase().as_str() {
                    "hex" | "bolt" => 1,
                    "slotted" | "slot" => 2,
                    "phillips" | "cross" => 3,
                    _ => 0,
                };
                params.p0[0] = node.get_f32("radius", 0.22);
                params.p0[1] = node.get_f32("recess", 0.12);
                params.p0[2] = node.get_f32("stagger", 0.0);
                Ok(push_s("op_rivets", params, None, None, None, None, pool, dispatches))
            }
            "bilateral_blur" => {
                let src_id = node.get_ref("src").ok_or("bilateral_blur requires src")?;
                let src = *slots.get(src_id).ok_or("bilateral_blur missing src")?;
                params.u_extra[0] = node.get_u32("radius", 3);
                params.p0[0] = node.get_f32("sigma_spatial", 2.0);
                params.p0[1] = node.get_f32("sigma_range", 0.15);
                let out = match src.kind {
                    SlotKind::Scalar => {
                        params.dims[3] = 0;
                        push_s("op_bilateral_blur", params, Some(src.pool_idx), None, None, None, pool, dispatches)
                    }
                    SlotKind::Color => {
                        params.dims[3] = 1;
                        push_c("op_bilateral_blur", params, None, None, None, Some(src.pool_idx), None, pool, dispatches)
                    }
                };
                Ok(out)
            }
            "carbon_fiber" => {
                params.u_extra[0] = node.get_u32("scale", 12);
                params.u_extra[1] = node.get_u32("twill", 2);
                params.u_extra[2] = match node.get_str("out", "height").to_ascii_lowercase().as_str() {
                    "orient" | "orientation" | "dir" => 1,
                    "sheen" | "gloss" => 2,
                    _ => 0,
                };
                params.p0[0] = node.get_f32("gap", 0.06);
                params.p0[1] = node.get_u32("fibers", 6) as f32;
                Ok(push_s("op_carbon_fiber", params, None, None, None, None, pool, dispatches))
            }
            "circuit_board" => {
                params.u_extra[0] = node.get_u32("cells", 8);
                params.u_extra[1] = match node.get_str("out", "height").to_ascii_lowercase().as_str() {
                    "traces" | "trace" => 1,
                    "pads" | "pad" | "vias" => 2,
                    _ => 0,
                };
                params.p0[0] = node.get_f32("trace_width", 0.18);
                params.p0[1] = node.get_f32("pad_radius", 0.24);
                Ok(push_s("op_circuit_board", params, None, None, None, None, pool, dispatches))
            }
            "tonemap" => {
                let src_id = node.get_ref("src").ok_or("tonemap requires src")?;
                let src = *slots.get(src_id).ok_or("tonemap missing src")?;
                params.u_extra[0] = match node.get_str("mode", "aces").to_ascii_lowercase().as_str() {
                    "reinhard" => 1,
                    "exposure" | "exp" => 2,
                    _ => 0,
                };
                params.p0[0] = node.get_f32("exposure", 1.0);
                params.p0[1] = node.get_f32("contrast", 1.0);
                let out = match src.kind {
                    SlotKind::Scalar => {
                        params.dims[3] = 0;
                        push_s("op_tonemap", params, Some(src.pool_idx), None, None, None, pool, dispatches)
                    }
                    SlotKind::Color => {
                        params.dims[3] = 1;
                        push_c("op_tonemap", params, None, None, None, Some(src.pool_idx), None, pool, dispatches)
                    }
                };
                Ok(out)
            }
            "chainmail" => {
                params.u_extra[0] = node.get_u32("cols", 10);
                params.u_extra[1] = node.get_u32("rows", 10);
                params.u_extra[2] = u32::from(node.get_str("out", "height").eq_ignore_ascii_case("mask"));
                params.p0[0] = node.get_f32("wire", 0.18);
                params.p0[1] = node.get_f32("tilt", 0.35);
                Ok(push_s("op_chainmail", params, None, None, None, None, pool, dispatches))
            }
            "fan_cobble" => {
                params.u_extra[0] = node.get_u32("scale", 4);
                params.u_extra[1] = node.get_u32("rings", 4);
                params.u_extra[2] = node.get_u32("stones", 7);
                params.dims[3] = u32::from(node.get_str("out", "height").eq_ignore_ascii_case("id"));
                params.p0[0] = node.get_f32("grout", 0.06);
                params.p0[1] = node.get_f32("bevel", 0.12);
                Ok(push_s("op_fan_cobble", params, None, None, None, None, pool, dispatches))
            }
            "lathe_spin" => {
                params.u_extra[0] = node.get_u32("tiles", 2);
                params.p0[0] = node.get_f32("rings", 48.0);
                params.p0[1] = node.get_f32("noise", 0.3);
                params.p0[2] = node.get_f32("radial", 0.2);
                Ok(push_s("op_lathe_spin", params, None, None, None, None, pool, dispatches))
            }
            "tufted_leather" => {
                params.u_extra[0] = node.get_u32("cols", 6);
                params.u_extra[1] = node.get_u32("rows", 6);
                params.p0[0] = node.get_f32("puff", 0.8);
                params.p0[1] = node.get_f32("crease", 0.35);
                params.p0[2] = node.get_f32("button", 0.14);
                Ok(push_s("op_tufted_leather", params, None, None, None, None, pool, dispatches))
            }
            "rattan_weave" => {
                params.u_extra[0] = node.get_u32("scale", 8);
                params.u_extra[1] = node.get_u32("over", 2);
                params.p0[0] = node.get_f32("strip", 0.65);
                params.p0[1] = node.get_f32("bevel", 0.2);
                Ok(push_s("op_rattan_weave", params, None, None, None, None, pool, dispatches))
            }
            "zellige" => {
                params.u_extra[0] = node.get_u32("scale", 4);
                params.u_extra[1] = match node.get_str("out", "height").to_ascii_lowercase().as_str() {
                    "id" => 1,
                    "mask" | "star" => 2,
                    _ => 0,
                };
                params.p0[0] = node.get_f32("grout", 0.05);
                params.p0[1] = node.get_f32("bevel", 0.12);
                Ok(push_s("op_zellige", params, None, None, None, None, pool, dispatches))
            }
            "auto_levels" => {
                let src_id = node.get_ref("src").ok_or("auto_levels requires src")?;
                let src = *slots.get(src_id).ok_or("auto_levels missing src")?;
                let dst = match src.kind {
                    SlotKind::Scalar => NodeSlot { kind: SlotKind::Scalar, pool_idx: pool.alloc_s() },
                    SlotKind::Color => NodeSlot { kind: SlotKind::Color, pool_idx: pool.alloc_c() },
                };
                dispatches.push(GpuStep::AutoLevels {
                    src,
                    dst,
                    low_clip: node.get_f32("low_clip", 0.0),
                    high_clip: node.get_f32("high_clip", 1.0),
                });
                Ok(dst)
            }
            "dust_accumulate" => {
                let (s0, t0) = get_scalar_input(node, "src", slots, pool, dispatches, w, h)?;
                params.p0[0] = node.get_f32("azimuth", 90.0);
                params.p0[1] = node.get_f32("tilt", 0.5);
                params.p0[2] = node.get_f32("contrast", 2.0);
                params.p0[3] = node.get_f32("crevice_bias", 0.4);
                let out = push_s("op_dust_accumulate", params, Some(s0), None, None, None, pool, dispatches);
                if let Some(t) = t0 {
                    pool.free_s(t);
                }
                Ok(out)
            }
            "ripple" => {
                params.u_extra[0] = node.get_u32("sources", 4);
                params.p0[0] = node.get_f32("freq", 8.0);
                params.p0[1] = node.get_f32("decay", 0.35);
                params.p0[2] = node.get_f32("phase", 0.0);
                Ok(push_s("op_ripple", params, None, None, None, None, pool, dispatches))
            }
            "crater" => {
                params.u_extra[0] = node.get_u32("count", 28);
                params.p0[0] = node.get_f32("radius", 0.08);
                params.p0[1] = node.get_f32("scale_var", 0.5);
                params.p0[2] = node.get_f32("rim_height", 0.35);
                params.p0[3] = node.get_f32("depth", 0.75);
                Ok(push_s("op_crater", params, None, None, None, None, pool, dispatches))
            }
            "hex_tile" => {
                params.u_extra[0] = node.get_u32("scale", 8);
                params.u_extra[1] =
                    match node.get_str("out", "height").to_ascii_lowercase().as_str() {
                        "id" => 1,
                        "dist" | "distance" => 2,
                        _ => 0,
                    };
                params.p0[0] = node.get_f32("grout", 0.06);
                params.p0[1] = node.get_f32("bevel", 0.14);
                Ok(push_s("op_hex_tile", params, None, None, None, None, pool, dispatches))
            }
            "tri_tile" => {
                params.u_extra[0] = node.get_u32("scale", 8);
                params.u_extra[1] =
                    match node.get_str("out", "height").to_ascii_lowercase().as_str() {
                        "id" => 1,
                        "dist" | "distance" => 2,
                        _ => 0,
                    };
                params.p0[0] = node.get_f32("grout", 0.06);
                params.p0[1] = node.get_f32("bevel", 0.14);
                Ok(push_s("op_tri_tile", params, None, None, None, None, pool, dispatches))
            }
            "chromatic_shift" => {
                let src_id = node.get_ref("src").ok_or("chromatic_shift requires src")?;
                let src = *slots.get(src_id).ok_or("chromatic_shift missing src")?;
                params.p0[0] = node.get_f32("offset", 0.008);
                params.p0[1] = node.get_f32("angle", 0.0);
                match src.kind {
                    SlotKind::Color => {
                        params.dims[3] = 1;
                        Ok(push_c("op_chromatic_shift", params, None, None, None, Some(src.pool_idx), None, pool, dispatches))
                    }
                    SlotKind::Scalar => {
                        params.dims[3] = 0;
                        Ok(push_c("op_chromatic_shift", params, Some(src.pool_idx), None, None, None, None, pool, dispatches))
                    }
                }
            }
            "swirl" => {
                let src_id = node.get_ref("src").ok_or("swirl requires src")?;
                let src = *slots.get(src_id).ok_or("swirl missing src")?;
                params.p0[0] = node.get_f32("strength", 2.5);
                params.p0[1] = node.get_f32("radius", 0.35);
                params.p0[2] = node.get_f32("cx", 0.5);
                params.p0[3] = node.get_f32("cy", 0.5);
                params.u_extra[0] = node.get_u32("tiles", 1);
                match src.kind {
                    SlotKind::Color => {
                        params.dims[3] = 1;
                        Ok(push_c("op_swirl", params, None, None, None, Some(src.pool_idx), None, pool, dispatches))
                    }
                    SlotKind::Scalar => {
                        params.dims[3] = 0;
                        Ok(push_s("op_swirl", params, Some(src.pool_idx), None, None, None, pool, dispatches))
                    }
                }
            }
            "emboss" => {
                let (s0, t0) = get_scalar_input(node, "src", slots, pool, dispatches, w, h)?;
                params.p0[0] = node.get_f32("angle", 45.0);
                params.p0[1] = node.get_f32("strength", 2.0);
                params.p0[2] = node.get_f32("bias", 0.5);
                let out = push_s("op_emboss", params, Some(s0), None, None, None, pool, dispatches);
                if let Some(t) = t0 {
                    pool.free_s(t);
                }
                Ok(out)
            }
            "channel_mix" => {
                let src_id = node.get_ref("src").ok_or("channel_mix requires src")?;
                let src = *slots.get(src_id).ok_or("channel_mix missing src")?;
                params.u_extra[0] =
                    crate::cpu::filters::parse_channel_mix_mode(node.get_str("r", "r"), 0);
                params.u_extra[1] =
                    crate::cpu::filters::parse_channel_mix_mode(node.get_str("g", "g"), 1);
                params.u_extra[2] =
                    crate::cpu::filters::parse_channel_mix_mode(node.get_str("b", "b"), 2);
                params.p0[0] = node.get_f32("gain_r", 1.0);
                params.p0[1] = node.get_f32("gain_g", 1.0);
                params.p0[2] = node.get_f32("gain_b", 1.0);
                match src.kind {
                    SlotKind::Color => {
                        params.dims[3] = 1;
                        Ok(push_c("op_channel_mix", params, None, None, None, Some(src.pool_idx), None, pool, dispatches))
                    }
                    SlotKind::Scalar => {
                        params.dims[3] = 0;
                        Ok(push_c("op_channel_mix", params, Some(src.pool_idx), None, None, None, None, pool, dispatches))
                    }
                }
            }
            other => Err(format!("unsupported gpu op '{other}'")),
        }
    }
}

#[cfg(feature = "gpu")]
pub use inner::{backend_label, evaluate_gpu, evaluate_gpu_dims, is_available};

#[cfg(not(feature = "gpu"))]
pub fn is_available() -> bool {
    false
}

#[cfg(not(feature = "gpu"))]
pub fn backend_label() -> String {
    "cpu-simd (lite)".to_string()
}

#[cfg(not(feature = "gpu"))]
pub fn evaluate_gpu(
    _graph: &crate::dsl::MaterialGraph,
    _res_override: Option<u32>,
) -> Result<crate::image::PbrMaps, String> {
    Err("built in lite mode without GPU support".to_string())
}

#[cfg(not(feature = "gpu"))]
pub fn evaluate_gpu_dims(
    _graph: &crate::dsl::MaterialGraph,
    _dims_override: Option<(u32, u32)>,
) -> Result<crate::image::PbrMaps, String> {
    Err("built in lite mode without GPU support".to_string())
}
