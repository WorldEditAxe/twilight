//! Round-trip tests through the decoders of [`super::decode`], the JS enum tables and the samples for the JS decoder test.

use super::decode::*;
use super::*;

pub(super) fn enc(f: impl FnOnce(&mut WireWriter)) -> Vec<u32> {
    let mut w = WireWriter::new();
    f(&mut w);
    w.words
}

#[test]
fn primitives() {
    let words = enc(|w| {
        w.u64(0x1_2345_6789_abcd);
        w.f64(-1.5);
        w.i32(-7);
        w.str("héllo!");
        w.str("");
        w.opt_u32(None);
        w.opt_u32(Some(9));
    });
    let mut r = WireReader::new(&words);
    assert_eq!(r.u64(), 0x1_2345_6789_abcd);
    assert_eq!(r.f64(), -1.5);
    assert_eq!(r.i32(), -7);
    assert_eq!(r.str(), "héllo!");
    assert_eq!(r.str(), "");
    assert_eq!(r.opt(|r| r.u32()), None);
    assert_eq!(r.opt(|r| r.u32()), Some(9));
    assert!(r.done());
    // "abcde" = length, then "abcd", "e\0\0\0".
    assert_eq!(enc(|w| w.str("abcde")), [5, 0x6463_6261, 0x65]);
}

#[test]
fn simple_descriptors() {
    let b = BufferDesc { label: "buf", size: 1 << 40, usage: buffer_usage::COPY_DST | buffer_usage::UNIFORM };
    let words = enc(|w| encode_buffer_desc(w, &b));
    assert_eq!(read_buffer_desc(&mut WireReader::new(&words)), b);

    let t = TextureDesc {
        label: "tex",
        size: Extent3d { width: 5, height: 6, depth_or_array_layers: 7 },
        mip_level_count: 3,
        sample_count: 1,
        dimension: TextureDimension::D3,
        format: TextureFormat::Rgba16Float,
        usage: texture_usage::TEXTURE_BINDING | texture_usage::STORAGE_BINDING,
        view_formats: vec![TextureFormat::Rgba16Float, TextureFormat::Rgba8UnormSrgb],
    };
    let words = enc(|w| encode_texture_desc(w, &t));
    assert_eq!(read_texture_desc(&mut WireReader::new(&words)), t);

    let v = TextureViewDesc {
        format: Some(TextureFormat::R32Uint),
        dimension: Some(ViewDimension::CubeArray),
        aspect: TextureAspect::StencilOnly,
        base_mip_level: 2,
        mip_level_count: Some(3),
        base_array_layer: 4,
        array_layer_count: None,
    };
    let words = enc(|w| encode_texture_view_desc(w, TextureId(9), &v));
    assert_eq!(read_view_desc(&mut WireReader::new(&words)), (TextureId(9), v));
    let words = enc(|w| encode_texture_view_desc(w, TextureId(1), &TextureViewDesc::default()));
    assert_eq!(read_view_desc(&mut WireReader::new(&words)).1, TextureViewDesc::default());

    let s = SamplerDesc {
        address_mode_u: AddressMode::Repeat,
        address_mode_v: AddressMode::MirrorRepeat,
        mag_filter: FilterMode::Linear,
        lod_min_clamp: 0.5,
        compare: Some(CompareFunction::GreaterEqual),
        max_anisotropy: 16,
        ..SamplerDesc::default()
    };
    let words = enc(|w| encode_sampler_desc(w, &s));
    assert_eq!(read_sampler_desc(&mut WireReader::new(&words)), s);

    let m = ShaderModuleDesc { label: "m".into(), wgsl: "@compute @workgroup_size(1) fn main() {} // é".into() };
    let words = enc(|w| encode_shader_module_desc(w, &m));
    let mut r = WireReader::new(&words);
    assert_eq!((r.str(), r.str()), (m.label, m.wgsl));
}

#[test]
fn layouts_and_bind_groups() {
    let l = BindGroupLayoutDesc {
        entries: vec![
            BindGroupLayoutEntry {
                binding: 0,
                visibility: shader_stage::VERTEX | shader_stage::FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::ReadOnlyStorage,
                    has_dynamic_offset: true,
                    min_binding_size: 64,
                },
            },
            BindGroupLayoutEntry {
                binding: 1,
                visibility: shader_stage::FRAGMENT,
                ty: BindingType::Sampler(SamplerBindingType::Comparison),
            },
            BindGroupLayoutEntry {
                binding: 2,
                visibility: shader_stage::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: SampleType::Depth,
                    view_dimension: ViewDimension::D2Array,
                    multisampled: false,
                },
            },
            BindGroupLayoutEntry {
                binding: 3,
                visibility: shader_stage::COMPUTE,
                ty: BindingType::StorageTexture {
                    access: StorageTextureAccess::ReadWrite,
                    format: TextureFormat::R32Float,
                    view_dimension: ViewDimension::D3,
                },
            },
        ],
    };
    let words = enc(|w| encode_bind_group_layout_desc(w, &l));
    assert_eq!(read_bgl(&mut WireReader::new(&words)), l);

    let p = PipelineLayoutDesc { bind_group_layouts: vec![BindGroupLayoutId(3), BindGroupLayoutId(1)] };
    let words = enc(|w| encode_pipeline_layout_desc(w, &p));
    let mut r = WireReader::new(&words);
    assert_eq!(r.list(|r| BindGroupLayoutId(r.u32())), p.bind_group_layouts);

    let g = BindGroupDesc {
        layout: BindGroupLayoutId(2),
        entries: vec![
            BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer { buffer: BufferId(4), offset: 256, size: Some(64) },
            },
            BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer: BufferId(5), offset: 0, size: None } },
            BindGroupEntry { binding: 2, resource: BindingResource::Sampler(SamplerId(6)) },
            BindGroupEntry { binding: 3, resource: BindingResource::TextureView(TextureViewId(7)) },
        ],
    };
    let words = enc(|w| encode_bind_group_desc(w, &g));
    assert_eq!(read_bind_group(&mut WireReader::new(&words)), g);
}

/// A render pipeline with every optional field set.
fn full_pipeline() -> RenderPipelineDesc {
    let face = StencilFaceState {
        compare: CompareFunction::NotEqual,
        fail_op: StencilOperation::Invert,
        depth_fail_op: StencilOperation::IncrementWrap,
        pass_op: StencilOperation::Replace,
    };
    let comp = BlendComponent {
        operation: BlendOperation::ReverseSubtract,
        src_factor: BlendFactor::SrcAlpha,
        dst_factor: BlendFactor::OneMinusSrc1Alpha,
    };
    RenderPipelineDesc {
        label: "pipe".into(),
        layout: PipelineLayoutId(2),
        vertex: ProgrammableStage { module: ShaderModuleId(3), entry_point: "vs_main".into() },
        vertex_buffers: vec![
            VertexBufferLayout {
                array_stride: 20,
                step_instance: false,
                attributes: vec![
                    VertexAttribute { format: VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                    VertexAttribute { format: VertexFormat::Unorm8x4Bgra, offset: 12, shader_location: 1 },
                ],
            },
            VertexBufferLayout { array_stride: 4, step_instance: true, attributes: vec![] },
        ],
        fragment: Some(ProgrammableStage { module: ShaderModuleId(4), entry_point: "fs_main".into() }),
        targets: vec![
            Some(ColorTargetState {
                format: TextureFormat::Bgra8Unorm,
                blend: Some(BlendState { color: comp, alpha: BlendComponent { operation: BlendOperation::Max, ..comp } }),
                write_mask: 0xB,
            }),
            None,
            Some(ColorTargetState { format: TextureFormat::Rgba32Uint, blend: None, write_mask: 0xF }),
        ],
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleStrip,
            strip_index_format: Some(IndexFormat::Uint32),
            front_ccw: false,
            cull_mode: CullMode::Back,
            unclipped_depth: true,
        },
        depth_stencil: Some(DepthStencilState {
            format: TextureFormat::Depth24PlusStencil8,
            depth_write_enabled: true,
            depth_compare: CompareFunction::LessEqual,
            stencil_front: face,
            stencil_back: StencilFaceState::default(),
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0x0F,
            depth_bias: -3,
            depth_bias_slope_scale: 1.5,
            depth_bias_clamp: 0.25,
        }),
        multisample: MultisampleState { count: 4, mask: 0xFFFF_FFFE, alpha_to_coverage_enabled: true },
    }
}

#[test]
fn pipelines() {
    let p = full_pipeline();
    let words = enc(|w| encode_render_pipeline_desc(w, &p));
    let mut r = WireReader::new(&words);
    assert_eq!(read_render_pipeline(&mut r), p);
    assert!(r.done());

    let minimal = RenderPipelineDesc {
        fragment: None,
        targets: vec![],
        depth_stencil: None,
        vertex_buffers: vec![],
        primitive: PrimitiveState::default(),
        multisample: MultisampleState::default(),
        ..p
    };
    let words = enc(|w| encode_render_pipeline_desc(w, &minimal));
    assert_eq!(read_render_pipeline(&mut WireReader::new(&words)), minimal);

    let c = ComputePipelineDesc {
        label: "c".into(),
        layout: PipelineLayoutId(1),
        compute: ProgrammableStage { module: ShaderModuleId(2), entry_point: "main".into() },
    };
    let words = enc(|w| encode_compute_pipeline_desc(w, &c));
    let mut r = WireReader::new(&words);
    let got = read_compute_pipeline(&mut r);
    assert_eq!(got, c);
}

#[test]
fn query_sets() {
    let q = QuerySetDesc { label: "occlusion", kind: QueryKind::Occlusion, count: 4096 };
    let words = enc(|w| encode_query_set_desc(w, &q));
    let mut r = WireReader::new(&words);
    let got = read_query_set_desc(&mut r);
    assert_eq!(got, q);
    assert!(r.done());
    let t = QuerySetDesc { kind: QueryKind::Timestamp, ..q };
    assert_eq!(enc(|w| encode_query_set_desc(w, &t))[4], QueryKind::Timestamp as u32);
}

#[test]
fn read_sources() {
    for s in [
        ReadSource::Buffer { buffer: BufferId(3), offset: 1 << 33, size: 99 },
        ReadSource::Texture {
            texture: TextureId(2),
            mip_level: 1,
            origin: Origin3d { x: 1, y: 2, z: 3 },
            size: Extent3d { width: 4, height: 5, depth_or_array_layers: 6 },
            aspect: TextureAspect::DepthOnly,
            bytes_per_texel: 4,
        },
    ] {
        let words = enc(|w| encode_read_source(w, &s));
        assert_eq!(read_source(&mut WireReader::new(&words)), s);
    }
}

/// One of every command (and both load ops, read-only aspects, absent slots).
fn every_command() -> Vec<Command> {
    let bc = BufferCopy { buffer: BufferId(1), offset: 512, bytes_per_row: 256, rows_per_image: 8 };
    let tc = TextureCopy {
        texture: TextureId(2),
        mip_level: 1,
        origin: Origin3d { x: 1, y: 2, z: 3 },
        aspect: TextureAspect::StencilOnly,
    };
    let size = Extent3d { width: 4, height: 5, depth_or_array_layers: 2 };
    vec![
        Command::BeginRenderPass(RenderPassDesc {
            color: vec![
                Some(ColorAttachment {
                    view: TextureViewId(1),
                    resolve_target: Some(TextureViewId(2)),
                    depth_slice: Some(3),
                    load: LoadOp::Clear([1.0, 0.0, 0.5, 1.0]),
                    store: true,
                }),
                None,
                Some(ColorAttachment {
                    view: TextureViewId(4),
                    resolve_target: None,
                    depth_slice: None,
                    load: LoadOp::Load,
                    store: false,
                }),
            ],
            depth_stencil: Some(DepthStencilAttachment {
                view: TextureViewId(5),
                depth: Some((LoadOp::Clear(0.75), true)),
                stencil: None,
                depth_read_only: false,
                stencil_read_only: true,
            }),
            occlusion_query_set: Some(QuerySetId(6)),
        }),
        Command::BeginRenderPass(RenderPassDesc {
            color: vec![],
            depth_stencil: Some(DepthStencilAttachment {
                view: TextureViewId(5),
                depth: None,
                stencil: Some((LoadOp::Clear(7), false)),
                depth_read_only: true,
                stencil_read_only: false,
            }),
            occlusion_query_set: None,
        }),
        Command::SetRenderPipeline(RenderPipelineId(3)),
        Command::SetBindGroup { index: 1, group: BindGroupId(2), dynamic_offsets: vec![0, 256] },
        Command::SetViewport { x: 0.5, y: 1.5, width: 64.0, height: 32.0, min_depth: 0.1, max_depth: 0.9 },
        Command::SetScissorRect { x: 1, y: 2, width: 3, height: 4 },
        Command::SetStencilReference(0x80),
        Command::SetBlendConstant([0.1, 0.2, 0.3, 0.4]),
        Command::SetVertexBuffer { slot: 2, buffer: BufferId(9), offset: 1 << 35, size: Some(64) },
        Command::SetIndexBuffer { buffer: BufferId(8), format: IndexFormat::Uint16, offset: 4, size: None },
        Command::Draw { vertex_count: 3, instance_count: 2, first_vertex: 1, first_instance: 5 },
        Command::DrawIndexed { index_count: 6, instance_count: 1, first_index: 2, base_vertex: -4, first_instance: 0 },
        Command::DrawIndirect { buffer: BufferId(4), offset: 1 << 34 },
        Command::DrawIndexedIndirect { buffer: BufferId(5), offset: 20 },
        Command::BeginOcclusionQuery(17),
        Command::EndOcclusionQuery,
        Command::EndRenderPass,
        Command::BeginComputePass,
        Command::SetComputePipeline(ComputePipelineId(7)),
        Command::SetBindGroup { index: 0, group: BindGroupId(1), dynamic_offsets: vec![] },
        Command::Dispatch { x: 8, y: 4, z: 1 },
        Command::DispatchIndirect { buffer: BufferId(6), offset: 12 },
        Command::EndComputePass,
        Command::ResolveQuerySet { set: QuerySetId(6), first: 2, count: 5, dst: BufferId(9), dst_offset: 512 },
        Command::WriteTimestamp { set: QuerySetId(6), index: 3 },
        Command::CopyBufferToBuffer { src: BufferId(1), src_offset: 4, dst: BufferId(2), dst_offset: 8, size: 16 },
        Command::CopyBufferToTexture { src: bc, dst: tc, size },
        Command::CopyTextureToBuffer { src: tc, dst: bc, size },
        Command::CopyTextureToTexture { src: tc, dst: TextureCopy { texture: TextureId(5), ..tc }, size },
        Command::ClearBuffer { buffer: BufferId(3), offset: 16, size: Some(32) },
        Command::ClearBuffer { buffer: BufferId(3), offset: 0, size: None },
    ]
}

#[test]
fn commands() {
    let cmds = every_command();
    let words = enc(|w| encode_commands(w, &cmds));
    assert_eq!(read_commands(&mut WireReader::new(&words)), cmds);
    // Every opcode is exercised.
    let used: std::collections::HashSet<u32> = cmds
        .iter()
        .map(|c| {
            let w = enc(|w| encode_commands(w, std::slice::from_ref(c)));
            w[0]
        })
        .collect();
    assert_eq!(used.len(), Opcode::ALL.len());
}

fn crate_root() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn js_enums_up_to_date() {
    let text = js_enums_module();
    let path = crate_root().join("../gpu-web/js/gen/enums.mjs");
    if std::env::var_os("TWILIGHT_BLESS").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, &text).unwrap();
    }
    let committed = std::fs::read_to_string(&path).unwrap_or_default();
    assert_eq!(committed, text, "gpu-web/js/gen/enums.mjs is stale: rerun with TWILIGHT_BLESS=1");
}

/// A reader with an [`IdMap`] translates every handle of a descriptor and of a command list (the GPU process maps
/// the client's handles to its own).
#[test]
fn handles_are_translated() {
    struct Plus(u32);
    impl IdMap for Plus {
        fn map(&self, kind: IdKind, id: u32) -> u32 {
            id + self.0 * (kind as u32 + 1)
        }
    }
    let g = BindGroupDesc {
        layout: BindGroupLayoutId(1),
        entries: vec![
            BindGroupEntry { binding: 0, resource: BindingResource::Buffer { buffer: BufferId(2), offset: 0, size: None } },
            BindGroupEntry { binding: 1, resource: BindingResource::TextureView(TextureViewId(3)) },
        ],
    };
    let words = enc(|w| encode_bind_group_desc(w, &g));
    let got = read_bind_group(&mut WireReader::with_ids(&words, &Plus(100)));
    assert_eq!(got.layout, BindGroupLayoutId(1 + 100 * (IdKind::BindGroupLayout as u32 + 1)));
    assert_eq!(got.entries[0].resource, BindingResource::Buffer { buffer: BufferId(102), offset: 0, size: None });
    assert_eq!(got.entries[1].resource, BindingResource::TextureView(TextureViewId(3 + 300)));
    let cmds = vec![Command::SetRenderPipeline(RenderPipelineId(5)), Command::DrawIndirect { buffer: BufferId(6), offset: 8 }];
    let words = enc(|w| encode_commands(w, &cmds));
    let got = read_commands(&mut WireReader::with_ids(&words, &Plus(1000)));
    assert_eq!(got[0], Command::SetRenderPipeline(RenderPipelineId(5 + 8000)));
    assert_eq!(got[1], Command::DrawIndirect { buffer: BufferId(1006), offset: 8 });
}

#[test]
fn labels_are_interned() {
    let a = intern("buffer label".to_string());
    let b = intern("buffer label".to_string());
    assert!(std::ptr::eq(a, b));
}
