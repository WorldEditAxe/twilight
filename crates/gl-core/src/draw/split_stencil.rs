//! A draw with the stencil test on `GL_DEPTH32F_STENCIL8` where the depth and the stencil are textures of their own (`gpu::with_split_stencil`).
//! A pass has one of them attached, so for each primitive, in order: a pass on the stencil marks the samples passing the stencil test, the
//! fragment shader runs for each outcome whose stencil operation writes (on the depth, with the color targets replaced by a mark of the outcome), the
//! draw runs for the marked samples, and a pass on the stencil for each outcome applies its operation to the samples marked with it.

use gl_shader::linker::EarlyMarker;
use gpu::{
    shader_stage, texture_usage, BindGroupDesc, BindGroupEntry, BindGroupLayoutEntry, BindingResource, BindingType, ColorAttachment, ColorTargetState, Command, CompareFunction, Extent3d, Origin3d, TextureAspect, TextureCopy, TextureDesc, TextureDimension, DepthStencilAttachment, DepthStencilState, LoadOp, MultisampleState, PrimitiveState,
    ProgrammableStage, RenderPassDesc, RenderPipelineDesc, Resource, SampleType, ShaderModuleDesc, StencilFaceState, StencilOperation, TextureFormat, TextureViewDesc, TextureViewId, ViewDimension,
};

use super::early_tests::early_marker_texture_n;
use super::types::{ColorKind, DrawOpts};
use super::util::ds_stencil;
use super::EarlyTestsState;
use crate::enums::*;
use crate::framebuffers::{ColorTarget, DepthTarget, DrawTargets};
use crate::mappings::stencil_op;
use crate::types::GLenum;
use crate::{Context, GlResult};

fn compare(f: GLenum) -> CompareFunction {
    match f {
        GL_NEVER => CompareFunction::Never,
        GL_LESS => CompareFunction::Less,
        GL_EQUAL => CompareFunction::Equal,
        GL_LEQUAL => CompareFunction::LessEqual,
        GL_GREATER => CompareFunction::Greater,
        GL_NOTEQUAL => CompareFunction::NotEqual,
        GL_GEQUAL => CompareFunction::GreaterEqual,
        _ => CompareFunction::Always,
    }
}

/// The function passing where `f` fails.
fn inverse(f: GLenum) -> GLenum {
    match f {
        GL_NEVER => GL_ALWAYS,
        GL_LESS => GL_GEQUAL,
        GL_EQUAL => GL_NOTEQUAL,
        GL_LEQUAL => GL_GREATER,
        GL_GREATER => GL_LEQUAL,
        GL_NOTEQUAL => GL_EQUAL,
        GL_GEQUAL => GL_LESS,
        _ => GL_NEVER,
    }
}

/// Whether a draw to `t` is one of this module's.
pub(crate) fn applies(ctx: &Context, t: &DrawTargets) -> bool {
    ctx.adapter.stencil_is_split()
        && !ctx.draw.in_split_stencil
        && ctx.state.enabled(GL_STENCIL_TEST) == Some(true)
        && ds_stencil(t.depth.as_ref())
        && t.depth.is_some_and(|d| d.format == TextureFormat::Depth32FloatStencil8)
}

/// The draw, a primitive at a time where a primitive's result decides the tests of the next.
pub(crate) fn draw(ctx: &mut Context, func: &str, mode: GLenum, opts: DrawOpts) -> GlResult<()> {
    let f = ctx.state.frag.stencil_front;
    let writes = (f.write_mask & 0xff != 0 && (f.fail != GL_KEEP || f.zfail != GL_KEEP || f.zpass != GL_KEEP)) || ctx.state.depth_mask;
    if writes && super::redirect_fetch::draw_primitive_ordered(ctx, func, mode, &opts, super::redirect_fetch::Ordered::SplitStencil)? {
        return Ok(());
    }
    draw_once(ctx, func, mode, opts)
}

pub(crate) fn draw_once(ctx: &mut Context, func: &str, mode: GLenum, opts: DrawOpts) -> GlResult<()> {
    let t = ctx.draw_render_targets()?;
    let Some(d) = t.depth else { return Ok(()) };
    ctx.end_pass();
    ctx.draw.split_marks = 0;
    let f = ctx.state.frag.stencil_front;
    let depth_cap = ctx.state.enabled(GL_DEPTH_TEST) == Some(true);
    let depth_on = depth_cap && d.depth;
    let (depth_func, depth_mask, blend, logic) = (ctx.state.frag.depth_func, ctx.state.depth_mask, ctx.state.enabled(GL_BLEND) == Some(true), ctx.state.enabled(GL_COLOR_LOGIC_OP) == Some(true));
    let (reference, value_mask) = ((f.reference.clamp(0, 255)) as u32, f.value_mask & 0xff);
    let writes = |op: GLenum| op != GL_KEEP && f.write_mask & 0xff != 0;
    let inner = DrawOpts { skip_accounting: true, ..opts };
    let split_before = ctx.draw.in_stencil_split;
    ctx.draw.in_split_stencil = true;
    ctx.draw.in_stencil_split = true;

    let passing = sample_mark(ctx, &t, &d, f.func, reference, value_mask);
    ctx.state.set_cap(GL_STENCIL_TEST, false);
    ctx.state.set_cap(GL_BLEND, false);
    ctx.state.set_cap(GL_COLOR_LOGIC_OP, false);
    ctx.state.depth_mask = false;
    ctx.draw.suppress_occlusion = true;
    let mut marks: Vec<(TextureViewId, GLenum)> = Vec::new();
    let mut r = Ok(());
    if writes(f.zpass) {
        r = r.and_then(|_| mark_outcome(ctx, func, mode, &inner, &t, passing)).map(|k| {
            marks.push((k, f.zpass));
        });
    }
    if writes(f.zfail) && depth_on {
        ctx.state.frag.depth_func = inverse(depth_func);
        r = r.and_then(|_| mark_outcome(ctx, func, mode, &inner, &t, passing)).map(|k| {
            marks.push((k, f.zfail));
        });
        ctx.state.frag.depth_func = depth_func;
    }
    if writes(f.fail) {
        let failing = sample_mark(ctx, &t, &d, inverse(f.func), reference, value_mask);
        ctx.state.set_cap(GL_DEPTH_TEST, false);
        r = r.and_then(|_| mark_outcome(ctx, func, mode, &inner, &t, failing)).map(|k| {
            marks.push((k, f.fail));
        });
        ctx.state.set_cap(GL_DEPTH_TEST, depth_cap);
    }
    ctx.draw.suppress_occlusion = false;
    ctx.state.depth_mask = depth_mask;
    ctx.state.set_cap(GL_BLEND, blend);
    ctx.state.set_cap(GL_COLOR_LOGIC_OP, logic);

    // (Without a fragment shader there is no stage to leave out the samples failing the stencil test: their depth is put back after the draw.)
    let put_back = (ctx.active_stages().fs.is_none() && depth_on && depth_mask).then(|| {
        let failing = sample_mark(ctx, &t, &d, inverse(f.func), reference, value_mask);
        (failing, depth_copy(ctx, &t, &d))
    });
    // The draw itself: the samples passing the stencil test, with the depth test of the device.
    if r.is_ok() {
        ctx.draw.early_tests_state = Some(EarlyTestsState { marker: Some(EarlyMarker { samples: i64::from(t.samples), emu: None, late: true }), marker_view: Some(passing), ..EarlyTestsState::default() });
        r = ctx.draw(func, mode, inner);
        ctx.end_pass();
        ctx.draw.early_tests_state = None;
    }
    if let Some((failing, copy)) = put_back {
        depth_back(ctx, &t, &d, failing, copy);
    }
    ctx.state.set_cap(GL_STENCIL_TEST, true);
    ctx.draw.in_split_stencil = false;
    ctx.draw.in_stencil_split = split_before;
    for (k, op) in marks {
        stencil_pass(ctx, &t, &d, None, Some(k), CompareFunction::Always, stencil_op(op), reference, 0, f.write_mask & 0xff);
    }
    r
}

/// Runs the draw with the color targets replaced by a new mark, for the samples of `only`: the view of the mark of the samples whose fragment the shader did not
/// discard and that passed the depth test as it is set.
fn mark_outcome(ctx: &mut Context, func: &str, mode: GLenum, opts: &DrawOpts, t: &DrawTargets, only: TextureViewId) -> GlResult<TextureViewId> {
    // (Without a fragment shader, its stand-in writes the first color.)
    let shaderless = ctx.active_stages().fs.is_none();
    let (view, redirected, slot) = mark_targets(ctx, t, shaderless);
    ctx.draw.early_tests_state = Some(EarlyTestsState { marker: Some(EarlyMarker { samples: i64::from(t.samples), emu: None, late: false }), marker_view: Some(only), ..EarlyTestsState::default() });
    ctx.draw.early_tests_redirect = Some(redirected);
    ctx.draw.mark_output = Some(slot);
    ctx.draw.early_marker_pass = shaderless;
    let r = ctx.draw(func, mode, opts.clone());
    ctx.end_pass();
    ctx.draw.early_marker_pass = false;
    ctx.draw.mark_output = None;
    ctx.draw.early_tests_redirect = None;
    ctx.draw.early_tests_state = None;
    r.map(|_| view)
}

/// A new mark and the targets that have it for their only color.
fn mark_targets(ctx: &mut Context, t: &DrawTargets, first: bool) -> (TextureViewId, DrawTargets, i64) {
    let tex = early_marker_texture_n(ctx, t.width, t.height, t.samples, 1, 1 + ctx.draw.split_marks);
    ctx.draw.split_marks += 1;
    let view = ctx.raw_view(tex, TextureViewDesc::default());
    let slot = if first { 0 } else { t.colors.len().min(7) };
    let mut colors = vec![None; slot];
    if let Some(info) = ctx.format_of(GL_R8) {
        colors.push(Some(ColorTarget {
            view,
            depth_slice: None,
            format: TextureFormat::R8Unorm,
            texture: tex,
            info,
            level: 0,
            layer: 0,
            no_alpha: false,
            width: t.width,
            height: t.height,
            kind: ColorKind::Float,
            blendable: true,
            norm: None,
            no_write: false,
            resolve: None,
        }));
    }
    (view, DrawTargets { key: format!("{}|smark{}", t.key, view.0), proxies: Vec::new(), colors, ..t.clone() }, slot as i64)
}

/// A copy of the attached image's depth, for [`depth_back`].
fn depth_copy(ctx: &mut Context, t: &DrawTargets, d: &DepthTarget) -> TextureViewId {
    let copy = ctx.adapter.create_texture(&TextureDesc {
        label: "depth of the draw",
        size: Extent3d { width: d.width, height: d.height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: t.samples.max(1),
        dimension: TextureDimension::D2,
        format: d.format,
        usage: texture_usage::TEXTURE_BINDING | texture_usage::COPY_DST,
        view_formats: Vec::new(),
    });
    ctx.stream.release_after_submit(Resource::Texture(copy));
    ctx.end_pass();
    ctx.stream.command(Command::CopyTextureToTexture {
        src: TextureCopy { texture: d.texture, mip_level: d.level, origin: Origin3d { x: 0, y: 0, z: d.layer }, aspect: TextureAspect::All },
        dst: TextureCopy { texture: copy, mip_level: 0, origin: Origin3d { x: 0, y: 0, z: 0 }, aspect: TextureAspect::All },
        size: Extent3d { width: d.width, height: d.height, depth_or_array_layers: 1 },
    });
    ctx.raw_view(copy, TextureViewDesc { aspect: TextureAspect::DepthOnly, ..TextureViewDesc::default() })
}

/// Puts the depth of `copy` back in the samples marked in `only`.
fn depth_back(ctx: &mut Context, t: &DrawTargets, d: &DepthTarget, only: TextureViewId, copy: TextureViewId) {
    let samples = t.samples.max(1);
    let (mark, depth, sample) = if samples > 1 { ("texture_multisampled_2d<f32>", "texture_depth_multisampled_2d", "i32(s)") } else { ("texture_2d<f32>", "texture_depth_2d", "0i") };
    let wgsl = gl_shader::tag_wgsl!(
        "restores the depth of the samples failing the stencil test after a draw without a fragment shader, on a depth and stencil format held in two textures.",
        &format!("@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{ return vec4<f32>(f32(i32(i & 1u) * 4 - 1), f32(i32(i >> 1u) * 4 - 1), 0.0f, 1.0f); }}\n@group(0) @binding(0) var k: {mark};\n@group(0) @binding(1) var z: {depth};\n@fragment fn fs(@builtin(position) p: vec4<f32>, @builtin(sample_index) s: u32) -> @builtin(frag_depth) f32 {{ if (textureLoad(k, vec2<i32>(p.xy), {sample}).x < 0.5f) {{ discard; }} return textureLoad(z, vec2<i32>(p.xy), {sample}); }}\n")
    );
    let module = ctx.draw.cache.shader_module(&ctx.adapter, &ShaderModuleDesc { label: "stencil passes".into(), wgsl });
    let entries = vec![
        BindGroupLayoutEntry { binding: 0, visibility: shader_stage::FRAGMENT, ty: BindingType::Texture { sample_type: SampleType::UnfilterableFloat, view_dimension: ViewDimension::D2, multisampled: samples > 1 } },
        BindGroupLayoutEntry { binding: 1, visibility: shader_stage::FRAGMENT, ty: BindingType::Texture { sample_type: SampleType::Depth, view_dimension: ViewDimension::D2, multisampled: samples > 1 } },
    ];
    let key = format!("depthback:{samples}");
    let bgl = ctx.bind_group_layout(entries, &key);
    let layout = ctx.pipeline_layout_of(&[bgl.clone()], &key);
    let desc = RenderPipelineDesc {
        label: "depth back".into(),
        layout: layout.id(),
        vertex: ProgrammableStage { module: module.id(), entry_point: "vs".into() },
        vertex_buffers: Vec::new(),
        fragment: Some(ProgrammableStage { module: module.id(), entry_point: "fs".into() }),
        targets: Vec::new(),
        primitive: PrimitiveState::default(),
        depth_stencil: Some(DepthStencilState {
            format: d.format,
            depth_write_enabled: true,
            depth_compare: CompareFunction::Always,
            stencil_front: StencilFaceState::default(),
            stencil_back: StencilFaceState::default(),
            stencil_read_mask: 0,
            stencil_write_mask: 0,
            depth_bias: 0,
            depth_bias_slope_scale: 0.0,
            depth_bias_clamp: 0.0,
        }),
        multisample: MultisampleState { count: samples, ..MultisampleState::default() },
    };
    let pipeline = ctx.draw.cache.render_pipeline(&ctx.adapter, &desc, &layout, &module, Some(&module));
    let group = ctx.adapter.create_bind_group(&BindGroupDesc {
        layout: bgl.id(),
        entries: vec![BindGroupEntry { binding: 0, resource: BindingResource::TextureView(only) }, BindGroupEntry { binding: 1, resource: BindingResource::TextureView(copy) }],
    });
    ctx.end_pass();
    ctx.get_encoder();
    ctx.stream.begin_render_pass(RenderPassDesc { color: Vec::new(), depth_stencil: Some(DepthStencilAttachment::new(d.view, d.format, None, None)), occlusion_query_set: None });
    ctx.stream.pass_command(Command::SetRenderPipeline(pipeline.id()));
    ctx.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
    ctx.stream.release_after_submit(Resource::BindGroup(group));
    ctx.stream.pass_command(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
    ctx.stream.end_pass();
}

/// The mark of the samples whose stencil passes `func`.
fn sample_mark(ctx: &mut Context, t: &DrawTargets, d: &DepthTarget, func: GLenum, reference: u32, read_mask: u32) -> TextureViewId {
    let tex = early_marker_texture_n(ctx, t.width, t.height, t.samples, 1, 1 + ctx.draw.split_marks);
    ctx.draw.split_marks += 1;
    let view = ctx.raw_view(tex, TextureViewDesc::default());
    stencil_pass(ctx, t, d, Some(view), None, compare(func), StencilOperation::Keep, reference, read_mask, 0);
    view
}

/// A pass over the attachment of the stencil: with `color`, writes one to it for the samples passing `func`; with `only`, applies `op` to the samples marked in it.
#[allow(clippy::too_many_arguments)]
fn stencil_pass(ctx: &mut Context, t: &DrawTargets, d: &DepthTarget, color: Option<TextureViewId>, only: Option<TextureViewId>, func: CompareFunction, op: StencilOperation, reference: u32, read_mask: u32, write_mask: u32) {
    let samples = t.samples.max(1);
    let vertex = "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(f32(i32(i & 1u) * 4 - 1), f32(i32(i >> 1u) * 4 - 1), 0.0f, 1.0f); }\n";
    let fragment = if only.is_some() {
        let (ty, sample) = if samples > 1 { ("texture_multisampled_2d<f32>", "i32(s)") } else { ("texture_2d<f32>", "0i") };
        format!("@group(0) @binding(0) var k: {ty};\n@fragment fn fs(@builtin(position) p: vec4<f32>, @builtin(sample_index) s: u32) {{ if (textureLoad(k, vec2<i32>(p.xy), {sample}).x < 0.5f) {{ discard; }} }}\n")
    } else {
        "@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0f); }\n".to_string()
    };
    let wgsl = gl_shader::tag_wgsl!("the passes on the stencil of a depth and stencil format held in two textures: mark the samples passing the stencil test, or apply a stencil operation to marked samples.", &format!("{vertex}{fragment}"));
    let module = ctx.draw.cache.shader_module(&ctx.adapter, &ShaderModuleDesc { label: "stencil passes".into(), wgsl });
    let entries: Vec<BindGroupLayoutEntry> = if only.is_some() {
        vec![BindGroupLayoutEntry { binding: 0, visibility: shader_stage::FRAGMENT, ty: BindingType::Texture { sample_type: SampleType::UnfilterableFloat, view_dimension: ViewDimension::D2, multisampled: samples > 1 } }]
    } else {
        Vec::new()
    };
    let key = format!("stencilpass:{}:{samples}", only.is_some());
    let bgl = ctx.bind_group_layout(entries, &key);
    let layout = ctx.pipeline_layout_of(&[bgl.clone()], &key);
    let face = StencilFaceState { compare: func, fail_op: StencilOperation::Keep, depth_fail_op: StencilOperation::Keep, pass_op: op };
    let desc = RenderPipelineDesc {
        label: "stencil pass".into(),
        layout: layout.id(),
        vertex: ProgrammableStage { module: module.id(), entry_point: "vs".into() },
        vertex_buffers: Vec::new(),
        fragment: Some(ProgrammableStage { module: module.id(), entry_point: "fs".into() }),
        targets: if color.is_some() { vec![Some(ColorTargetState { format: TextureFormat::R8Unorm, blend: None, write_mask: 15 })] } else { Vec::new() },
        primitive: PrimitiveState::default(),
        depth_stencil: Some(DepthStencilState {
            format: d.format,
            depth_write_enabled: false,
            depth_compare: CompareFunction::Always,
            stencil_front: face,
            stencil_back: face,
            stencil_read_mask: read_mask,
            stencil_write_mask: write_mask,
            depth_bias: 0,
            depth_bias_slope_scale: 0.0,
            depth_bias_clamp: 0.0,
        }),
        multisample: MultisampleState { count: samples, ..MultisampleState::default() },
    };
    let pipeline = ctx.draw.cache.render_pipeline(&ctx.adapter, &desc, &layout, &module, Some(&module));
    let group = only.map(|v| ctx.adapter.create_bind_group(&BindGroupDesc { layout: bgl.id(), entries: vec![BindGroupEntry { binding: 0, resource: BindingResource::TextureView(v) }] }));
    ctx.end_pass();
    ctx.get_encoder();
    let colors = color.map(|view| vec![Some(ColorAttachment { view, resolve_target: None, depth_slice: None, load: LoadOp::Load, store: true })]).unwrap_or_default();
    ctx.stream.begin_render_pass(RenderPassDesc { color: colors, depth_stencil: Some(DepthStencilAttachment::new(d.view, d.format, None, None)), occlusion_query_set: None });
    ctx.stream.pass_command(Command::SetRenderPipeline(pipeline.id()));
    ctx.stream.pass_command(Command::SetStencilReference(reference));
    if let Some(g) = group {
        ctx.stream.pass_command(Command::SetBindGroup { index: 0, group: g, dynamic_offsets: Vec::new() });
        ctx.stream.release_after_submit(Resource::BindGroup(g));
    }
    ctx.stream.pass_command(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
    ctx.stream.end_pass();
}
