//! Smoke tests against a real device (Dawn's Vulkan backend; the build server sources the NVIDIA environment).

use gpu::*;
use gpu_dawn::{DawnAdapter, DawnOptions};

fn adapter() -> Option<DawnAdapter> {
    match DawnAdapter::new(&DawnOptions::default()) {
        Ok(a) => Some(a),
        Err(e) => {
            eprintln!("skipped: no Dawn adapter ({e})");
            None
        }
    }
}

const W: u32 = 4;

fn target(a: &DawnAdapter) -> (TextureId, TextureViewId) {
    let tex = a.create_texture(&TextureDesc {
        label: "target",
        size: Extent3d::d2(W, W),
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: texture_usage::RENDER_ATTACHMENT | texture_usage::COPY_SRC,
        view_formats: vec![],
    });
    let view = a.create_texture_view(tex, &TextureViewDesc::default());
    (tex, view)
}

fn color_pass(view: TextureViewId, load: LoadOp<[f64; 4]>) -> Command {
    Command::BeginRenderPass(RenderPassDesc {
        color: vec![Some(ColorAttachment { view, resolve_target: None, depth_slice: None, load, store: true })],
        depth_stencil: None,
        occlusion_query_set: None,
    })
}

fn read_texture(a: &DawnAdapter, tex: TextureId) -> Vec<u8> {
    let src = ReadSource::Texture {
        texture: tex,
        mip_level: 0,
        origin: Origin3d::default(),
        size: Extent3d::d2(W, W),
        aspect: TextureAspect::All,
        bytes_per_texel: 4,
    };
    let rb = a.readback(&src);
    assert_eq!(rb.bytes_per_row, 256);
    assert_eq!(a.wait(rb.future, u64::MAX), WaitResult::Completed);
    a.take_readback(rb.id).expect("readback data")
}

fn pixel(data: &[u8], x: u32, y: u32) -> [u8; 4] {
    let o = (y * 256 + x * 4) as usize;
    [data[o], data[o + 1], data[o + 2], data[o + 3]]
}

#[test]
fn info_and_limits() {
    let Some(a) = adapter() else { return; };
    eprintln!("adapter: {:?}; features: {:?}", a.info(), a.features().iter().collect::<Vec<_>>());
    assert_eq!(a.info().backend, "vulkan");
    eprintln!("subgroup sizes: {}..{}", a.info().subgroup_min_size, a.info().subgroup_max_size);
    // (32..32 on the NVIDIA device; asserted loosely so that other devices pass)
    assert!(a.info().subgroup_max_size >= a.info().subgroup_min_size);
    assert!(a.info().subgroup_max_size == 0 || a.info().subgroup_max_size.is_power_of_two());
    assert!(a.limits().max_texture_dimension_2d >= 8192);
    assert!(a.limits().max_buffer_size >= 268_435_456);
}

#[test]
fn clear_and_readback() {
    let Some(a) = adapter() else { return; };
    let (tex, view) = target(&a);
    let list = CommandList {
        writes: vec![],
        commands: vec![color_pass(view, LoadOp::Clear([1.0, 0.0, 0.5, 1.0])), Command::EndRenderPass],
    };
    assert_eq!(a.submit(list), SubmissionId(1));
    let data = read_texture(&a, tex);
    assert_eq!(data.len(), 256 * 4);
    for y in 0..W {
        for x in 0..W {
            // 0.5 * 255 = 127.5 rounds either way depending on the GPU (NVIDIA: 127).
            let p = pixel(&data, x, y);
            assert!(p[0] == 255 && p[1] == 0 && (127..=128).contains(&p[2]) && p[3] == 255, "pixel {x},{y}: {p:?}");
        }
    }
    assert!(a.take_errors().is_empty());
}

/// The spec's quad clear. The fragment output must be 1: the blend is src * constant + dst * 0, so the spec's
/// `vec4f(0.0)` would write zeros.
const QUAD_CLEAR: &str = "
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(p[i], 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4f { return vec4f(1.0); }
";

#[test]
fn quad_clear_with_scissor() {
    let Some(a) = adapter() else { return; };
    let (tex, view) = target(&a);
    let module = a.create_shader_module(&ShaderModuleDesc { label: "quad".into(), wgsl: QUAD_CLEAR.into() });
    let layout = a.create_pipeline_layout(&PipelineLayoutDesc { bind_group_layouts: vec![] });
    let blend = BlendComponent { operation: BlendOperation::Add, src_factor: BlendFactor::Constant, dst_factor: BlendFactor::Zero };
    let pipeline = a.create_render_pipeline(&RenderPipelineDesc {
        label: "quad".into(),
        layout,
        vertex: ProgrammableStage { module, entry_point: "vs".into() },
        vertex_buffers: vec![],
        fragment: Some(ProgrammableStage { module, entry_point: "fs".into() }),
        targets: vec![Some(ColorTargetState {
            format: TextureFormat::Rgba8Unorm,
            blend: Some(BlendState { color: blend, alpha: blend }),
            write_mask: 0xF,
        })],
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
    });
    let list = CommandList {
        writes: vec![],
        commands: vec![
            color_pass(view, LoadOp::Clear([0.0, 0.0, 0.0, 1.0])),
            Command::EndRenderPass,
            color_pass(view, LoadOp::Load),
            Command::SetRenderPipeline(pipeline),
            Command::SetScissorRect { x: 2, y: 0, width: 2, height: 2 },
            Command::SetBlendConstant([0.0, 1.0, 0.0, 1.0]),
            Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 },
            Command::EndRenderPass,
        ],
    };
    a.submit(list);
    let data = read_texture(&a, tex);
    for y in 0..W {
        for x in 0..W {
            let want = if x >= 2 && y < 2 { [0, 255, 0, 255] } else { [0, 0, 0, 255] };
            assert_eq!(pixel(&data, x, y), want, "pixel {x},{y}");
        }
    }
    assert!(a.take_errors().is_empty(), "no validation errors");
}

#[test]
fn buffer_round_trip() {
    let Some(a) = adapter() else { return; };
    let buf = a.create_buffer(&BufferDesc { label: "b", size: 16, usage: buffer_usage::COPY_DST | buffer_usage::COPY_SRC });
    let bytes: Vec<u8> = (1..=16).collect();
    a.write_buffer(buf, 0, &bytes);
    let rb = a.readback(&ReadSource::Buffer { buffer: buf, offset: 0, size: 16 });
    assert_eq!(rb.size, 16);
    assert_eq!(a.wait(rb.future, 10_000_000_000), WaitResult::Completed);
    assert_eq!(a.take_readback(rb.id).unwrap(), bytes);
    // A readback is released by taking it.
    assert_eq!(a.take_readback(rb.id), None);
    a.release(Resource::Buffer(buf));
    assert!(a.take_errors().is_empty());
}

#[test]
fn submitted_work_done() {
    let Some(a) = adapter() else { return; };
    let (_tex, view) = target(&a);
    a.submit(CommandList {
        writes: vec![],
        commands: vec![color_pass(view, LoadOp::Clear([0.0; 4])), Command::EndRenderPass],
    });
    let f = a.on_submitted_work_done();
    assert_eq!(a.wait(f, u64::MAX), WaitResult::Completed);
    assert!(a.poll(f));
    a.release_future(f);
    // A timeout of zero on a pending readback never blocks and is TimedOut or Completed.
    let buf = a.create_buffer(&BufferDesc { label: "b", size: 4, usage: buffer_usage::COPY_SRC });
    let rb = a.readback(&ReadSource::Buffer { buffer: buf, offset: 0, size: 4 });
    assert!(matches!(a.wait(rb.future, 0), WaitResult::TimedOut | WaitResult::Completed));
    a.release_readback(rb.id);
    assert!(a.device_lost().is_none());
}

#[test]
fn surface_present_is_a_readback() {
    let Some(a) = adapter() else { return; };
    let (tex, view) = target(&a);
    let s = a.create_surface(&SurfaceDesc { width: W, height: W, format: TextureFormat::Rgba8Unorm });
    a.submit(CommandList {
        writes: vec![],
        commands: vec![color_pass(view, LoadOp::Clear([0.0, 1.0, 0.0, 1.0])), Command::EndRenderPass],
    });
    let Presented::Readback(rb) = a.present(s, tex);
    assert_eq!(a.wait(rb.future, u64::MAX), WaitResult::Completed);
    let data = a.take_readback(rb.id).unwrap();
    assert_eq!(pixel(&data, 3, 3), [0, 255, 0, 255]);
    a.release_surface(s);
}

#[test]
fn errors_are_reported() {
    let Some(a) = adapter() else { return; };
    let buf = a.create_buffer(&BufferDesc { label: "ok", size: 16, usage: buffer_usage::COPY_DST });
    a.write_buffer(buf, 0, &[0; 16]);
    let f = a.on_submitted_work_done();
    assert_eq!(a.wait(f, u64::MAX), WaitResult::Completed);
    assert!(a.take_errors().is_empty(), "valid work reports nothing");

    // MAP_READ may only combine with COPY_DST: a validation error from Dawn.
    let _bad = a.create_buffer(&BufferDesc { label: "bad", size: 16, usage: buffer_usage::MAP_READ | buffer_usage::UNIFORM });
    let f = a.on_submitted_work_done();
    assert_eq!(a.wait(f, u64::MAX), WaitResult::Completed);
    a.poll(f);
    let errors = a.take_errors();
    assert!(!errors.is_empty(), "the invalid buffer must be reported");
    eprintln!("errors: {errors:?}");
    assert!(a.take_errors().is_empty(), "take_errors drains");

    // A released texture's view is reported by us, not crashed on.
    let (tex, _) = target(&a);
    a.release(Resource::Texture(tex));
    let _v = a.create_texture_view(tex, &TextureViewDesc::default());
    assert!(!a.take_errors().is_empty());
}

fn read_buffer(a: &DawnAdapter, buffer: BufferId, offset: u64, size: u64) -> Vec<u8> {
    let rb = a.readback(&ReadSource::Buffer { buffer, offset, size });
    assert_eq!(a.wait(rb.future, 10_000_000_000), WaitResult::Completed);
    a.take_readback(rb.id).expect("buffer data")
}

fn words(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Indirect draw and dispatch, and an occlusion query resolved into a buffer.
#[test]
fn indirect_and_occlusion() {
    let Some(a) = adapter() else { return; };
    let (tex, view) = target(&a);
    let module = a.create_shader_module(&ShaderModuleDesc { label: "quad".into(), wgsl: QUAD_CLEAR.into() });
    let layout = a.create_pipeline_layout(&PipelineLayoutDesc { bind_group_layouts: vec![] });
    let pipeline = a.create_render_pipeline(&RenderPipelineDesc {
        label: "quad".into(),
        layout,
        vertex: ProgrammableStage { module, entry_point: "vs".into() },
        vertex_buffers: vec![],
        fragment: Some(ProgrammableStage { module, entry_point: "fs".into() }),
        targets: vec![Some(ColorTargetState { format: TextureFormat::Rgba8Unorm, blend: None, write_mask: 0xF })],
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
    });
    let set = a.create_query_set(&QuerySetDesc { label: "occ", kind: QueryKind::Occlusion, count: 4 });
    let args = a.create_buffer(&BufferDesc { label: "args", size: 32, usage: buffer_usage::INDIRECT | buffer_usage::COPY_DST });
    let resolve = a.create_buffer(&BufferDesc {
        label: "resolve",
        size: 512,
        usage: buffer_usage::QUERY_RESOLVE | buffer_usage::COPY_SRC,
    });
    // Only the left half of the target is drawn (scissor): 2 x 4 = 8 samples pass.
    let pass = RenderPassDesc {
        color: vec![Some(ColorAttachment {
            view,
            resolve_target: None,
            depth_slice: None,
            load: LoadOp::Clear([0.0, 0.0, 0.0, 0.0]),
            store: true,
        })],
        depth_stencil: None,
        occlusion_query_set: Some(set),
    };
    a.submit(CommandList {
        writes: vec![BufferWrite { buffer: args, offset: 0, data: words(&[3, 1, 0, 0]) }],
        commands: vec![
            Command::BeginRenderPass(pass),
            Command::SetRenderPipeline(pipeline),
            Command::SetScissorRect { x: 0, y: 0, width: 2, height: 4 },
            Command::BeginOcclusionQuery(2),
            Command::DrawIndirect { buffer: args, offset: 0 },
            Command::EndOcclusionQuery,
            Command::EndRenderPass,
            Command::ResolveQuerySet { set, first: 2, count: 1, dst: resolve, dst_offset: 256 },
        ],
    });
    let data = read_texture(&a, tex);
    assert_eq!(pixel(&data, 1, 3), [255, 255, 255, 255]);
    assert_eq!(pixel(&data, 2, 0), [0, 0, 0, 0]);
    assert_eq!(read_buffer(&a, resolve, 256, 8), words(&[8, 0]));

    // Compute: the workgroup count comes from a buffer.
    let cs = a.create_shader_module(&ShaderModuleDesc {
        label: "cs".into(),
        wgsl: "@group(0) @binding(0) var<storage, read_write> d: array<u32>;\n@compute @workgroup_size(4) fn main(@builtin(global_invocation_id) id: vec3u) { d[id.x] = id.x + 1u; }\n".into(),
    });
    let bgl = a.create_bind_group_layout(&BindGroupLayoutDesc {
        entries: vec![BindGroupLayoutEntry {
            binding: 0,
            visibility: shader_stage::COMPUTE,
            ty: BindingType::Buffer { ty: BufferBindingType::Storage, has_dynamic_offset: false, min_binding_size: 0 },
        }],
    });
    let pl = a.create_pipeline_layout(&PipelineLayoutDesc { bind_group_layouts: vec![bgl] });
    let cp = a.create_compute_pipeline(&ComputePipelineDesc {
        label: "cs".into(),
        layout: pl,
        compute: ProgrammableStage { module: cs, entry_point: "main".into() },
    });
    let out = a.create_buffer(&BufferDesc { label: "out", size: 32, usage: buffer_usage::STORAGE | buffer_usage::COPY_SRC });
    let bg = a.create_bind_group(&BindGroupDesc {
        layout: bgl,
        entries: vec![BindGroupEntry { binding: 0, resource: BindingResource::Buffer { buffer: out, offset: 0, size: None } }],
    });
    a.submit(CommandList {
        writes: vec![BufferWrite { buffer: args, offset: 16, data: words(&[2, 1, 1]) }],
        commands: vec![
            Command::BeginComputePass,
            Command::SetComputePipeline(cp),
            Command::SetBindGroup { index: 0, group: bg, dynamic_offsets: vec![] },
            Command::DispatchIndirect { buffer: args, offset: 16 },
            Command::EndComputePass,
        ],
    });
    assert_eq!(read_buffer(&a, out, 0, 32), words(&[1, 2, 3, 4, 5, 6, 7, 8]));
    a.release(Resource::QuerySet(set));
    let errors = a.take_errors();
    assert!(errors.is_empty(), "no validation errors: {errors:?}");
}

/// The content-keyed object cache over a real device: equal descriptors share objects, and the shared pipeline draws.
#[test]
fn object_cache_shares_objects() {
    let Some(adapter) = adapter() else { return; };
    let d = std::sync::Arc::new(adapter);
    let a: SharedAdapter = d.clone();
    let c = ObjectCache::new();
    let m1 = c.shader_module(&a, &ShaderModuleDesc { label: "a".into(), wgsl: QUAD_CLEAR.into() });
    let m2 = c.shader_module(&a, &ShaderModuleDesc { label: "b".into(), wgsl: QUAD_CLEAR.into() });
    assert_eq!(m1.id(), m2.id());
    let layout = c.pipeline_layout(&a, &[]);
    let desc = RenderPipelineDesc {
        label: "quad".into(),
        layout: layout.id(),
        vertex: ProgrammableStage { module: m1.id(), entry_point: "vs".into() },
        vertex_buffers: vec![],
        fragment: Some(ProgrammableStage { module: m1.id(), entry_point: "fs".into() }),
        targets: vec![Some(ColorTargetState { format: TextureFormat::Rgba8Unorm, blend: None, write_mask: 0xF })],
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
    };
    let p1 = c.render_pipeline(&a, &desc, &layout, &m1, Some(&m1));
    let p2 = c.render_pipeline(&a, &RenderPipelineDesc { label: "other".into(), ..desc }, &layout, &m1, Some(&m2));
    assert_eq!(p1.id(), p2.id());
    assert_eq!((c.stats().pipeline_hits, c.stats().pipeline_misses), (1, 1));
    let (tex, view) = target(&d);
    d.submit(CommandList {
        writes: vec![],
        commands: vec![
            color_pass(view, LoadOp::Clear([0.0; 4])),
            Command::SetRenderPipeline(p1.id()),
            Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 },
            Command::EndRenderPass,
        ],
    });
    assert_eq!(pixel(&read_texture(&d, tex), 3, 3), [255, 255, 255, 255]);
    // Dropping the cache and the leases releases everything; the device stays valid.
    c.clear();
    drop((p1, p2, m1, m2, layout));
    assert!(d.take_errors().is_empty());
}

/// Block-compressed textures (the device must have `texture-compression-bc`): blocks written through a buffer copy
/// come back unchanged through a texture-to-buffer copy, with the block row layout (rows padded to 256 bytes,
/// `rows_per_image` counted in block rows).
#[test]
fn compressed_blocks_round_trip() {
    let Some(a) = adapter() else { return; };
    if !a.features().has(Feature::TextureCompressionBc) {
        eprintln!("skipped: the device has no texture-compression-bc");
        return;
    }
    // BC1: 8-byte blocks; a 5x5 texture is padded to 8x8 (2x2 blocks, two block rows).
    let (w, h) = (8u32, 8u32);
    let tex = a.create_texture(&TextureDesc {
        label: "bc1",
        size: Extent3d::d2(w, h),
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Bc1RgbaUnorm,
        usage: texture_usage::TEXTURE_BINDING | texture_usage::COPY_SRC | texture_usage::COPY_DST,
        view_formats: vec![],
    });
    let usage = buffer_usage::COPY_SRC | buffer_usage::COPY_DST;
    let (src, dst) = (a.create_buffer(&BufferDesc { label: "src", size: 512, usage }), a.create_buffer(&BufferDesc { label: "dst", size: 512, usage }));
    let mut data = vec![0u8; 512];
    for (i, b) in data.iter_mut().enumerate().take(16) {
        *b = i as u8 + 1;
    }
    for (i, b) in data[256..272].iter_mut().enumerate() {
        *b = 0x80 + i as u8;
    }
    a.write_buffer(src, 0, &data);
    let copy = TextureCopy { texture: tex, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All };
    let layout = |buffer| BufferCopy { buffer, offset: 0, bytes_per_row: 256, rows_per_image: 2 };
    let size = Extent3d { width: w, height: h, depth_or_array_layers: 1 };
    a.submit(CommandList {
        writes: vec![],
        commands: vec![
            Command::CopyBufferToTexture { src: layout(src), dst: copy, size },
            Command::CopyTextureToBuffer { src: copy, dst: layout(dst), size },
        ],
    });
    let rb = a.readback(&ReadSource::Buffer { buffer: dst, offset: 0, size: 512 });
    assert_eq!(a.wait(rb.future, u64::MAX), WaitResult::Completed);
    let out = a.take_readback(rb.id).expect("readback data");
    assert_eq!(&out[..16], &data[..16]);
    assert_eq!(&out[256..272], &data[256..272]);
    assert!(a.take_errors().is_empty(), "{:?}", a.take_errors());
}
