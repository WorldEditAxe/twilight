//! Samples for the JS decoder test (`gpu-web/js/test-imports.mjs`).

use super::tests::enc;
use super::*;

fn json_words(w: &[u32]) -> String {
    format!("[{}]", w.iter().map(u32::to_string).collect::<Vec<_>>().join(","))
}

fn json_bytes(b: &[u8]) -> String {
    format!("[{}]", b.iter().map(u8::to_string).collect::<Vec<_>>().join(","))
}

/// With `TWILIGHT_WIRE_SAMPLES=path`, writes the encoded steps that `gpu-web/js/test-imports.mjs` replays
/// against a real WebGPU device (one JSON object per line).
#[test]
fn write_js_samples() {
    let Some(path) = std::env::var_os("TWILIGHT_WIRE_SAMPLES") else { return };
    let mut lines: Vec<String> = Vec::new();
    let create = |lines: &mut Vec<String>, kind: u32, id: u32, f: &dyn Fn(&mut WireWriter)| {
        lines.push(format!(r#"{{"op":"create","kind":{kind},"id":{id},"words":{}}}"#, json_words(&enc(|w| f(w)))));
    };
    let submit = |lines: &mut Vec<String>, cmds: &[Command], writes: &[BufferWrite]| {
        let ws: Vec<String> = writes
            .iter()
            .map(|w| format!(r#"{{"buffer":{},"offset":{},"data":{}}}"#, w.buffer.0, w.offset, json_bytes(&w.data)))
            .collect();
        lines.push(format!(
            r#"{{"op":"submit","words":{},"writes":[{}]}}"#,
            json_words(&enc(|w| encode_commands(w, cmds))),
            ws.join(",")
        ));
    };
    let readback = |lines: &mut Vec<String>, id: u32, src: &ReadSource, check: &str| {
        let (bpr, _, size) = src.layout();
        lines.push(format!(
            r#"{{"op":"readback","id":{id},"future":{id},"words":{},"size":{size},"bytes_per_row":{bpr},"check":{check}}}"#,
            json_words(&enc(|w| encode_read_source(w, src)))
        ));
    };

    // A 4x4 rgba8unorm texture cleared to (1, 0, 0.5, 1).
    create(&mut lines, 2, 1, &|w| {
        encode_texture_desc(
            w,
            &TextureDesc {
                label: "target",
                size: Extent3d::d2(4, 4),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: texture_usage::RENDER_ATTACHMENT | texture_usage::COPY_SRC,
                view_formats: vec![],
            },
        )
    });
    create(&mut lines, 3, 1, &|w| encode_texture_view_desc(w, TextureId(1), &TextureViewDesc::default()));
    let pass = |load| RenderPassDesc {
        color: vec![Some(ColorAttachment {
            view: TextureViewId(1),
            resolve_target: None,
            depth_slice: None,
            load,
            store: true,
        })],
        depth_stencil: None,
        occlusion_query_set: None,
    };
    submit(
        &mut lines,
        &[Command::BeginRenderPass(pass(LoadOp::Clear([1.0, 0.0, 0.5, 1.0]))), Command::EndRenderPass],
        &[],
    );
    let tex_src = ReadSource::Texture {
        texture: TextureId(1),
        mip_level: 0,
        origin: Origin3d::default(),
        size: Extent3d::d2(4, 4),
        aspect: TextureAspect::All,
        bytes_per_texel: 4,
    };
    readback(&mut lines, 1, &tex_src, r#"{"kind":"pixels","width":4,"height":4,"rgba":[255,0,128,255]}"#);

    // A fullscreen-triangle pipeline drawing opaque green over it.
    let wgsl = "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {\n  let p = array(vec2f(-1.0, -1.0), \
                vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n  return vec4f(p[i], 0.0, 1.0);\n}\n@fragment fn fs() -> \
                @location(0) vec4f { return vec4f(0.0, 1.0, 0.0, 1.0); }\n";
    create(&mut lines, 5, 1, &|w| encode_shader_module_desc(w, &ShaderModuleDesc { label: "tri".into(), wgsl: wgsl.into() }));
    create(&mut lines, 6, 1, &|w| encode_bind_group_layout_desc(w, &BindGroupLayoutDesc { entries: vec![] }));
    create(&mut lines, 7, 1, &|w| {
        encode_pipeline_layout_desc(w, &PipelineLayoutDesc { bind_group_layouts: vec![BindGroupLayoutId(1)] })
    });
    let stage = |entry: &str| ProgrammableStage { module: ShaderModuleId(1), entry_point: entry.into() };
    create(&mut lines, 8, 1, &|w| {
        encode_render_pipeline_desc(
            w,
            &RenderPipelineDesc {
                label: "tri".into(),
                layout: PipelineLayoutId(1),
                vertex: stage("vs"),
                vertex_buffers: vec![],
                fragment: Some(stage("fs")),
                targets: vec![Some(ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: 0xF,
                })],
                primitive: PrimitiveState::default(),
                depth_stencil: None,
                multisample: MultisampleState::default(),
            },
        )
    });
    submit(
        &mut lines,
        &[
            Command::BeginRenderPass(pass(LoadOp::Load)),
            Command::SetRenderPipeline(RenderPipelineId(1)),
            Command::SetViewport { x: 0.0, y: 0.0, width: 4.0, height: 4.0, min_depth: 0.0, max_depth: 1.0 },
            Command::SetScissorRect { x: 0, y: 0, width: 4, height: 4 },
            Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 },
            Command::EndRenderPass,
        ],
        &[],
    );
    readback(&mut lines, 2, &tex_src, r#"{"kind":"pixels","width":4,"height":4,"rgba":[0,255,0,255]}"#);

    // Depth / stencil attachments, a sampler and its bind group.
    create(&mut lines, 2, 2, &|w| {
        encode_texture_desc(
            w,
            &TextureDesc {
                label: "depth",
                size: Extent3d::d2(4, 4),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Depth24PlusStencil8,
                usage: texture_usage::RENDER_ATTACHMENT,
                view_formats: vec![],
            },
        )
    });
    create(&mut lines, 3, 2, &|w| encode_texture_view_desc(w, TextureId(2), &TextureViewDesc::default()));
    create(&mut lines, 4, 1, &|w| {
        encode_sampler_desc(w, &SamplerDesc { mag_filter: FilterMode::Linear, compare: Some(CompareFunction::Less), ..SamplerDesc::default() })
    });
    create(&mut lines, 6, 2, &|w| {
        encode_bind_group_layout_desc(
            w,
            &BindGroupLayoutDesc {
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: shader_stage::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Comparison),
                }],
            },
        )
    });
    create(&mut lines, 10, 1, &|w| {
        encode_bind_group_desc(
            w,
            &BindGroupDesc {
                layout: BindGroupLayoutId(2),
                entries: vec![BindGroupEntry { binding: 0, resource: BindingResource::Sampler(SamplerId(1)) }],
            },
        )
    });
    create(&mut lines, 8, 2, &|w| {
        encode_render_pipeline_desc(
            w,
            &RenderPipelineDesc {
                label: "tri depth".into(),
                layout: PipelineLayoutId(1),
                vertex: stage("vs"),
                vertex_buffers: vec![],
                fragment: Some(stage("fs")),
                targets: vec![Some(ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: Some(BlendState {
                        color: BlendComponent {
                            operation: BlendOperation::Add,
                            src_factor: BlendFactor::One,
                            dst_factor: BlendFactor::Zero,
                        },
                        alpha: BlendComponent {
                            operation: BlendOperation::Add,
                            src_factor: BlendFactor::One,
                            dst_factor: BlendFactor::Zero,
                        },
                    }),
                    write_mask: 0xF,
                })],
                primitive: PrimitiveState { cull_mode: CullMode::None, ..PrimitiveState::default() },
                depth_stencil: Some(DepthStencilState {
                    format: TextureFormat::Depth24PlusStencil8,
                    depth_write_enabled: true,
                    depth_compare: CompareFunction::Always,
                    stencil_front: StencilFaceState { pass_op: StencilOperation::Replace, ..StencilFaceState::default() },
                    stencil_back: StencilFaceState::default(),
                    stencil_read_mask: 0xFF,
                    stencil_write_mask: 0xFF,
                    depth_bias: 0,
                    depth_bias_slope_scale: 0.0,
                    depth_bias_clamp: 0.0,
                }),
                multisample: MultisampleState::default(),
            },
        )
    });
    submit(
        &mut lines,
        &[
            Command::BeginRenderPass(RenderPassDesc {
                color: vec![Some(ColorAttachment {
                    view: TextureViewId(1),
                    resolve_target: None,
                    depth_slice: None,
                    load: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                    store: true,
                })],
                depth_stencil: Some(DepthStencilAttachment {
                    view: TextureViewId(2),
                    depth: Some((LoadOp::Clear(1.0), true)),
                    stencil: Some((LoadOp::Clear(0), true)),
                    depth_read_only: false,
                    stencil_read_only: false,
                }),
                occlusion_query_set: None,
            }),
            Command::SetRenderPipeline(RenderPipelineId(2)),
            Command::SetBindGroup { index: 0, group: BindGroupId(1), dynamic_offsets: vec![] },
            Command::SetStencilReference(5),
            Command::SetBlendConstant([0.5; 4]),
            Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 },
            Command::EndRenderPass,
        ],
        &[],
    );
    readback(&mut lines, 4, &tex_src, r#"{"kind":"pixels","width":4,"height":4,"rgba":[0,255,0,255]}"#);

    // Compute: a storage buffer written by a dispatch.
    create(&mut lines, 5, 2, &|w| {
        encode_shader_module_desc(
            w,
            &ShaderModuleDesc {
                label: "cs".into(),
                wgsl: "@group(0) @binding(0) var<storage, read_write> d: array<u32>;\n@compute @workgroup_size(4) fn main(@builtin(global_invocation_id) id: vec3u) { d[id.x] = id.x * 3u + 1u; }\n".into(),
            },
        )
    });
    create(&mut lines, 1, 3, &|w| {
        encode_buffer_desc(w, &BufferDesc { label: "storage", size: 16, usage: buffer_usage::STORAGE | buffer_usage::COPY_SRC })
    });
    create(&mut lines, 6, 3, &|w| {
        encode_bind_group_layout_desc(
            w,
            &BindGroupLayoutDesc {
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: shader_stage::COMPUTE,
                    ty: BindingType::Buffer { ty: BufferBindingType::Storage, has_dynamic_offset: false, min_binding_size: 0 },
                }],
            },
        )
    });
    create(&mut lines, 7, 2, &|w| {
        encode_pipeline_layout_desc(w, &PipelineLayoutDesc { bind_group_layouts: vec![BindGroupLayoutId(3)] })
    });
    create(&mut lines, 9, 1, &|w| {
        encode_compute_pipeline_desc(
            w,
            &ComputePipelineDesc {
                label: "cs".into(),
                layout: PipelineLayoutId(2),
                compute: ProgrammableStage { module: ShaderModuleId(2), entry_point: "main".into() },
            },
        )
    });
    create(&mut lines, 10, 2, &|w| {
        encode_bind_group_desc(
            w,
            &BindGroupDesc {
                layout: BindGroupLayoutId(3),
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer { buffer: BufferId(3), offset: 0, size: None },
                }],
            },
        )
    });
    submit(
        &mut lines,
        &[
            Command::BeginComputePass,
            Command::SetComputePipeline(ComputePipelineId(1)),
            Command::SetBindGroup { index: 0, group: BindGroupId(2), dynamic_offsets: vec![] },
            Command::Dispatch { x: 1, y: 1, z: 1 },
            Command::EndComputePass,
        ],
        &[],
    );
    readback(
        &mut lines,
        5,
        &ReadSource::Buffer { buffer: BufferId(3), offset: 0, size: 16 },
        r#"{"kind":"bytes","bytes":[1,0,0,0,4,0,0,0,7,0,0,0,10,0,0,0]}"#,
    );

    // Buffer path: queue write, buffer-to-buffer copy, buffer readback.
    for id in [1, 2] {
        create(&mut lines, 1, id, &|w| {
            encode_buffer_desc(
                w,
                &BufferDesc { label: "b", size: 16, usage: buffer_usage::COPY_SRC | buffer_usage::COPY_DST },
            )
        });
    }
    let data: Vec<u8> = (1..=16).collect();
    submit(
        &mut lines,
        &[Command::CopyBufferToBuffer { src: BufferId(1), src_offset: 0, dst: BufferId(2), dst_offset: 0, size: 16 }],
        &[BufferWrite { buffer: BufferId(1), offset: 0, data: data.clone() }],
    );
    readback(
        &mut lines,
        6,
        &ReadSource::Buffer { buffer: BufferId(2), offset: 0, size: 16 },
        &format!(r#"{{"kind":"bytes","bytes":{}}}"#, json_bytes(&data)),
    );
    // Indirect dispatch: the arguments (1, 1, 1) come from a buffer written with the submission.
    create(&mut lines, 1, 4, &|w| {
        encode_buffer_desc(w, &BufferDesc { label: "args", size: 16, usage: buffer_usage::INDIRECT | buffer_usage::COPY_DST })
    });
    create(&mut lines, 1, 5, &|w| {
        encode_buffer_desc(w, &BufferDesc { label: "storage 2", size: 16, usage: buffer_usage::STORAGE | buffer_usage::COPY_SRC })
    });
    create(&mut lines, 10, 3, &|w| {
        encode_bind_group_desc(
            w,
            &BindGroupDesc {
                layout: BindGroupLayoutId(3),
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer { buffer: BufferId(5), offset: 0, size: None },
                }],
            },
        )
    });
    let args: Vec<u8> = [0u32, 1, 1, 1].iter().flat_map(|v| v.to_le_bytes()).collect();
    submit(
        &mut lines,
        &[
            Command::BeginComputePass,
            Command::SetComputePipeline(ComputePipelineId(1)),
            Command::SetBindGroup { index: 0, group: BindGroupId(3), dynamic_offsets: vec![] },
            Command::DispatchIndirect { buffer: BufferId(4), offset: 4 },
            Command::EndComputePass,
        ],
        &[BufferWrite { buffer: BufferId(4), offset: 0, data: args }],
    );
    readback(
        &mut lines,
        7,
        &ReadSource::Buffer { buffer: BufferId(5), offset: 0, size: 16 },
        r#"{"kind":"bytes","bytes":[1,0,0,0,4,0,0,0,7,0,0,0,10,0,0,0]}"#,
    );

    // Indirect draw and an occlusion query around it: the fullscreen triangle covers the 4x4 target (16 samples).
    create(&mut lines, 11, 1, &|w| {
        encode_query_set_desc(w, &QuerySetDesc { label: "occlusion", kind: QueryKind::Occlusion, count: 2 })
    });
    create(&mut lines, 1, 6, &|w| {
        encode_buffer_desc(w, &BufferDesc { label: "draw args", size: 16, usage: buffer_usage::INDIRECT | buffer_usage::COPY_DST })
    });
    create(&mut lines, 1, 7, &|w| {
        encode_buffer_desc(
            w,
            &BufferDesc { label: "resolve", size: 512, usage: buffer_usage::QUERY_RESOLVE | buffer_usage::COPY_SRC },
        )
    });
    let draw_args: Vec<u8> = [3u32, 1, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
    submit(
        &mut lines,
        &[
            Command::BeginRenderPass(RenderPassDesc { occlusion_query_set: Some(QuerySetId(1)), ..pass(LoadOp::Load) }),
            Command::SetRenderPipeline(RenderPipelineId(1)),
            Command::SetViewport { x: 0.0, y: 0.0, width: 4.0, height: 4.0, min_depth: 0.0, max_depth: 1.0 },
            Command::BeginOcclusionQuery(1),
            Command::DrawIndirect { buffer: BufferId(6), offset: 0 },
            Command::EndOcclusionQuery,
            Command::EndRenderPass,
            Command::ResolveQuerySet { set: QuerySetId(1), first: 1, count: 1, dst: BufferId(7), dst_offset: 256 },
        ],
        &[BufferWrite { buffer: BufferId(6), offset: 0, data: draw_args }],
    );
    readback(
        &mut lines,
        8,
        &ReadSource::Buffer { buffer: BufferId(7), offset: 256, size: 8 },
        r#"{"kind":"bytes","bytes":[16,0,0,0,0,0,0,0]}"#,
    );
    std::fs::write(path, lines.join("\n") + "\n").unwrap();
}
