//! Early fragment tests and fragment counting draws (occlusion queries with early tests, early_fragment_tests).
//! Port of `src/gl/draw/early-tests.ts`.

use std::collections::HashMap;

use gl_shader::linker::{EarlyMarker, EarlyStencil, MarkerEmu};
use gpu::{texture_usage, ColorAttachment, Extent3d, LoadOp, RenderPassDesc, Resource, TextureAspect, TextureDesc, TextureDimension, TextureFormat, TextureId, TextureViewDesc, TextureViewId, ViewDimension};

use super::types::{ColorKind, DrawOpts};
use super::util::{ds_depth, ds_stencil};
use super::EarlyTestsState;
use crate::enums::*;
use crate::framebuffers::{ColorTarget, DrawTargets};
use crate::passes::{BlitSource, BlitTarget, SampleKind};
use crate::types::GLenum;
use crate::{Context, GlResult};

/// The temporaries of the early-test emulations (TS `earlyTestsDepth`, `earlyMarkers`).
#[derive(Default, Debug)]
pub struct EarlyCaches {
    depth: HashMap<String, TextureId>,
    markers: HashMap<String, TextureId>,
}

impl EarlyCaches {
    /// Empties the caches, returning the textures to release.
    pub(crate) fn drain(&mut self) -> Vec<TextureId> {
        self.depth.drain().chain(self.markers.drain()).map(|(_, t)| t).collect()
    }
}

/// WGSL comparison operator of a GL compare function ('false' / 'true' for NEVER / ALWAYS).
fn compare_op(f: GLenum) -> &'static str {
    match f {
        GL_NEVER => "false",
        GL_LESS => "<",
        GL_EQUAL => "==",
        GL_LEQUAL => "<=",
        GL_GREATER => ">",
        GL_NOTEQUAL => "!=",
        GL_GEQUAL => ">=",
        _ => "true",
    }
}

/// Early fragment tests: (1) a depth / stencil-only pass updates the buffers as the early tests do (also for
/// fragments the shader will discard); (2) the fragment shader runs with the tests evaluated against a copy of the
/// buffers taken before the draw, without updating them. Fragments overlapping within the draw are tested against
/// the pre-draw values (GL tests later fragments against earlier ones). `false`: not applicable (the plain path
/// runs) (TS `drawEarlyTests`).
pub(crate) fn draw_early_tests(ctx: &mut Context, func: &str, mode: GLenum, opts: &DrawOpts, t: &DrawTargets) -> GlResult<bool> {
    let Some(d) = t.depth else { return Ok(false) };
    if t.samples > 1 || !t.proxies.is_empty() || t.ms_emu > 0 {
        return draw_early_marker(ctx, func, mode, opts, t);
    }
    let (w, h) = (d.width.max(1), d.height.max(1));
    let key = format!("{}:{w}x{h}", d.format.as_str());
    let tmp = match ctx.draw.redirect.early.depth.get(&key) {
        Some(&x) => x,
        None => {
            let x = ctx.adapter.create_texture(&TextureDesc {
                label: "early tests depth",
                size: Extent3d::d2(w, h),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: d.format,
                usage: texture_usage::RENDER_ATTACHMENT | texture_usage::TEXTURE_BINDING,
                view_formats: Vec::new(),
            });
            ctx.draw.redirect.early.depth.insert(key, x);
            x
        }
    };
    // Copy of the depth / stencil buffer (shader blits: depth24plus formats cannot be copied).
    ctx.end_pass();
    let stencil = d.format.has_stencil();
    let src_view = |ctx: &mut Context, aspect: TextureAspect| {
        let v = ctx.adapter.create_texture_view(
            d.texture,
            &TextureViewDesc { dimension: Some(ViewDimension::D2), base_mip_level: d.level, mip_level_count: Some(1), base_array_layer: d.layer, array_layer_count: Some(1), aspect, ..TextureViewDesc::default() },
        );
        v
    };
    // The source views are released once the blits are recorded (`release_after_submit` releases at once while the
    // stream is empty, before the blits create their bind groups).
    let mut src_views = Vec::new();
    let dst = ctx.raw_view(tmp, TextureViewDesc::default());
    let rect = [0.0, 0.0, w as f32, h as f32];
    if d.format.has_depth() {
        let sv = src_view(ctx, if stencil { TextureAspect::DepthOnly } else { TextureAspect::All });
        src_views.push(sv);
        ctx.blit(&BlitSource::new(sv, SampleKind::Depth, w, h), &BlitTarget::depth(dst, d.format, w, h), rect, rect, false, None);
    }
    if stencil {
        let sv = src_view(ctx, TextureAspect::StencilOnly);
        src_views.push(sv);
        ctx.blit_stencil(&BlitSource::new(sv, SampleKind::Uint, w, h), &BlitTarget::depth(dst, d.format, w, h), rect, rect, None);
    }
    for v in src_views {
        ctx.stream.release_after_submit(Resource::TextureView(v));
    }
    // 1) Depth / stencil updates; occlusion queries count the samples passing the tests here (before the shader).
    ctx.draw.suppress_fragment = true;
    let r = ctx.draw(func, mode, DrawOpts { skip_accounting: true, ..opts.clone() });
    ctx.draw.suppress_fragment = false;
    r?;
    ctx.end_pass();
    // 2) The fragment shader evaluates the tests against the pre-draw buffers and discards failing fragments before
    //    its side effects (the hardware would test after them); no depth / stencil writes.
    let on = |c: &Context, cap| c.state.enabled(cap) == Some(true);
    let depth_on = on(ctx, GL_DEPTH_TEST) && ds_depth(Some(&d));
    let stencil_on = on(ctx, GL_STENCIL_TEST) && ds_stencil(Some(&d));
    let f = ctx.state.frag.stencil_front;
    let depth_func = ctx.state.frag.depth_func;
    let depth_view = depth_on.then(|| ctx.raw_view(tmp, TextureViewDesc { aspect: TextureAspect::DepthOnly, ..TextureViewDesc::default() }));
    let stencil_view = stencil_on.then(|| ctx.raw_view(tmp, TextureViewDesc { aspect: TextureAspect::StencilOnly, ..TextureViewDesc::default() }));
    ctx.draw.early_tests_state = Some(EarlyTestsState {
        depth: depth_on.then(|| compare_op(depth_func).to_string()),
        stencil: stencil_on.then(|| EarlyStencil { op: compare_op(f.func).to_string(), reference: i64::from(f.reference.max(0) & 0xff), mask: i64::from(f.value_mask & 0xff) }),
        depth_view,
        stencil_view,
        ..EarlyTestsState::default()
    });
    early_tests_pass(ctx, func, mode, opts)?;
    Ok(true)
}

/// The draw of step 2 of the early tests: depth / stencil tests and depth writes off; restores the state.
fn early_tests_pass(ctx: &mut Context, func: &str, mode: GLenum, opts: &DrawOpts) -> GlResult<()> {
    let depth_mask = ctx.state.depth_mask;
    let depth = ctx.state.enabled(GL_DEPTH_TEST) == Some(true);
    let stencil = ctx.state.enabled(GL_STENCIL_TEST) == Some(true);
    ctx.state.depth_mask = false;
    ctx.state.set_cap(GL_DEPTH_TEST, false);
    ctx.state.set_cap(GL_STENCIL_TEST, false);
    ctx.draw.suppress_occlusion = true;
    let r = ctx.draw(func, mode, opts.clone());
    ctx.end_pass();
    ctx.draw.suppress_occlusion = false;
    ctx.draw.early_tests_state = None;
    ctx.state.depth_mask = depth_mask;
    ctx.state.set_cap(GL_DEPTH_TEST, depth);
    ctx.state.set_cap(GL_STENCIL_TEST, stencil);
    r
}

/// Early fragment tests where the depth / stencil buffer cannot be copied (multisampled, emulated multisampled or
/// proxied attachments) and ARB_post_depth_coverage: (1) a depth / stencil-only pass applies the tests and updates
/// as the early tests do, its fragment stage marking the samples that pass them in a marker texture (r8unorm, the
/// targets' sample count; emulated multisampling: one layer per sample, all samples marked before the first sample's
/// pass); (2) the fragment shader runs without depth / stencil tests, only for the marked samples (discarding
/// fragments without one, the output sample mask restricted to them); gl_SampleMaskIn of a post_depth_coverage
/// shader holds only the marked samples (TS `drawEarlyMarker`).
pub(crate) fn draw_early_marker(ctx: &mut Context, func: &str, mode: GLenum, opts: &DrawOpts, t: &DrawTargets) -> GlResult<bool> {
    let emu = t.ms_emu;
    let (view, marker): (TextureViewId, EarlyMarker);
    if emu > 0 {
        if ctx.draw.redirect.emu_marker.is_none() {
            let tex = early_marker_texture(ctx, t.width, t.height, 1, emu);
            let k0 = ctx.draw.ms_sample;
            let mut r = Ok(());
            for j in 0..emu {
                ctx.draw.ms_sample = Some(j);
                let Ok(tj) = ctx.draw_render_targets() else { continue };
                let v = ctx.raw_view(tex, TextureViewDesc { dimension: Some(ViewDimension::D2), base_array_layer: j, array_layer_count: Some(1), ..TextureViewDesc::default() });
                r = early_marker_draw(ctx, func, mode, opts, &tj, tex, v);
                if r.is_err() {
                    break;
                }
            }
            ctx.draw.ms_sample = k0;
            r?;
            let all = ctx.raw_view(tex, TextureViewDesc { dimension: Some(ViewDimension::D2Array), ..TextureViewDesc::default() });
            ctx.draw.redirect.emu_marker = Some(all);
        }
        view = ctx.draw.redirect.emu_marker.unwrap();
        marker = EarlyMarker { samples: 1, late: false, emu: Some(MarkerEmu { count: i64::from(emu), index: i64::from(ctx.draw.ms_sample.unwrap_or(0)) }) };
    } else {
        let tex = early_marker_texture(ctx, t.width, t.height, t.samples, 1);
        view = ctx.raw_view(tex, TextureViewDesc::default());
        early_marker_draw(ctx, func, mode, opts, t, tex, view)?;
        marker = EarlyMarker { samples: i64::from(t.samples), emu: None, late: false };
    }
    ctx.draw.early_tests_state = Some(EarlyTestsState { marker: Some(marker), marker_view: Some(view), ..EarlyTestsState::default() });
    early_tests_pass(ctx, func, mode, opts)?;
    Ok(true)
}

/// A cleared marker texture of `draw_early_marker` (TS `earlyMarkerTexture`).
fn early_marker_texture(ctx: &mut Context, w: u32, h: u32, samples: u32, layers: u32) -> TextureId {
    early_marker_texture_n(ctx, w, h, samples, layers, 0)
}

/// [`early_marker_texture`] for marks in use together: the `n`th of them.
pub(crate) fn early_marker_texture_n(ctx: &mut Context, w: u32, h: u32, samples: u32, layers: u32, n: u32) -> TextureId {
    let key = format!("{w}x{h}x{layers}:{samples}:{n}");
    let tex = match ctx.draw.redirect.early.markers.get(&key) {
        Some(&x) => x,
        None => {
            let x = ctx.adapter.create_texture(&TextureDesc {
                label: "early tests marker",
                size: Extent3d { width: w, height: h, depth_or_array_layers: layers },
                mip_level_count: 1,
                sample_count: samples,
                dimension: TextureDimension::D2,
                format: TextureFormat::R8Unorm,
                usage: texture_usage::RENDER_ATTACHMENT | texture_usage::TEXTURE_BINDING,
                view_formats: Vec::new(),
            });
            ctx.draw.redirect.early.markers.insert(key, x);
            x
        }
    };
    ctx.end_pass();
    for l in 0..layers {
        let v = ctx.raw_view(tex, TextureViewDesc { dimension: Some(ViewDimension::D2), base_array_layer: l, array_layer_count: Some(1), ..TextureViewDesc::default() });
        ctx.stream.begin_render_pass(RenderPassDesc {
            color: vec![Some(ColorAttachment { view: v, resolve_target: None, depth_slice: None, load: LoadOp::Clear([0.0; 4]), store: true })],
            depth_stencil: None,
            occlusion_query_set: None,
        });
        ctx.end_pass();
    }
    tex
}

/// Pass (1) of `draw_early_marker`: depth / stencil tests and updates, the passing samples marked in `view` (TS
/// `earlyMarkerDraw`).
fn early_marker_draw(ctx: &mut Context, func: &str, mode: GLenum, opts: &DrawOpts, t: &DrawTargets, tex: TextureId, view: TextureViewId) -> GlResult<()> {
    ctx.end_pass();
    let info = ctx.format_of(GL_R8).or_else(|| t.colors.iter().flatten().next().map(|c| c.info));
    let colors = match info {
        Some(info) => vec![Some(ColorTarget {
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
        })],
        None => return Ok(()),
    };
    ctx.draw.early_tests_redirect = Some(DrawTargets { key: format!("{}|emark{}", t.key, view.0), proxies: Vec::new(), colors, ..t.clone() });
    ctx.draw.early_marker_pass = true;
    ctx.draw.suppress_fragment = true;
    let r = ctx.draw(func, mode, DrawOpts { skip_accounting: true, ..opts.clone() });
    ctx.end_pass();
    ctx.draw.suppress_fragment = false;
    ctx.draw.early_marker_pass = false;
    ctx.draw.early_tests_redirect = None;
    r
}

/// layout(early_fragment_tests) with an occlusion query active and no depth / stencil test: every rasterized sample
/// counts, also those the shader discards. A pass without the fragment shader counts them, then the draw runs
/// without counting (TS `drawCountingEarly`).
pub(crate) fn draw_counting_early(ctx: &mut Context, func: &str, mode: GLenum, opts: DrawOpts) -> GlResult<()> {
    ctx.end_pass();
    ctx.draw.suppress_fragment = true;
    let r = ctx.draw(func, mode, DrawOpts { skip_accounting: true, ..opts.clone() });
    ctx.draw.suppress_fragment = false;
    r?;
    ctx.end_pass();
    ctx.draw.suppress_occlusion = true;
    let r = ctx.draw(func, mode, opts);
    ctx.end_pass();
    ctx.draw.suppress_occlusion = false;
    r
}
