//! Emulated multisampling: per-sample draws and clears of multisampled attachments WebGPU cannot render to. Port of
//! `src/gl/draw/ms-emulation.ts`.
//!
//! GL layer L, sample s of an emulated image is array layer `L * samples + s` (`textures/ms_emulated.rs`); a pass
//! renders one sample's layers ([`Context::fb_targets_sample`], selected by `draw.ms_sample`) with the viewport
//! moved so that pixel centers fall on the sample position (`sample_positions.rs`, `pipeline.rs`). The clears of an
//! emulated framebuffer loop over the samples in `framebuffers/clear.rs` (TS `clearEachSample`).

use gl_shader::translator::TranslatedStage;
use gpu::{
    texture_usage, ColorAttachment, Extent3d, LoadOp, RenderPassDesc, Resource, TextureAspect, TextureDesc, TextureDimension, TextureFormat, TextureId,
    TextureViewDesc, TextureViewId, ViewDimension,
};

use super::lookup::texture_root;
use super::types::{low_bits, DrawOpts};
use crate::enums::*;
use crate::framebuffers::{attachment_info, Attachment, DEPTH_STENCIL_FORMAT};
use crate::passes::{BlitSource, BlitTarget, MsBlit, SampleKind, SampleSel, SrcMs};
use crate::share::ShareTables;
use crate::textures::{MsObj, Texture};
use crate::types::GLenum;
use crate::{Context, GlResult};

/// The emulated sample count of a texture (or of the texture a view aliases); 0 when natively stored (TS
/// `msEmuOf`).
pub(crate) fn ms_emu_of(_ctx: &Context, t: &ShareTables, tex: &Texture) -> u32 {
    texture_root(t, tex).ms_emu.map_or(0, |e| e.samples)
}

/// Wrapped multisample storage (more sample slots than array layers) (TS `GLTexture.msWrap` of the root).
pub(crate) fn ms_wrap_of(_ctx: &Context, t: &ShareTables, tex: &Texture) -> bool {
    texture_root(t, tex).ms_emu.is_some_and(|e| e.wrap != 0)
}

/// The emulated sample count of a framebuffer's attachments (0: none) (TS `fbMsEmu`); natively multisampled
/// attachments sharing the framebuffer with emulated ones are converted (once).
pub(crate) fn fb_ms_emu(ctx: &mut Context, fb: u32) -> u32 {
    ctx.fb_ms_emu(fb)
}

/// GL_MULTISAMPLE disabled on a multisample framebuffer: rasterized as single-sampled, every sample of a covered
/// pixel written (GL 4.6 14.3.1, 14.6.6: the single-sample rules at the pixel center, full coverage). WebGPU cannot
/// rasterize a multisample pass that way (its coverage is the samples'): the attachments switch to the emulated
/// (per-sample) representation, whose passes then all sample at the pixel center. Also with a fragment shader with
/// side effects (atomics, image / buffer stores): it then runs once per sample pass, N invocations for the fragment,
/// which GL 4.6 7.13.1 allows on a framebuffer with a multisample buffer ("in the range [1, N] where N is the number
/// of samples covered by the fragment", every sample here); native multisample rasterization would give edge pixels
/// partial coverage and miss pixels whose center alone is covered (TS: the block in `drawBody`).
pub(crate) fn convert_for_multisample_off(ctx: &mut Context, fb: u32) {
    if ctx.state.enabled(GL_MULTISAMPLE) == Some(true) || ctx.fb_sample_info(fb).0 <= 1 || ctx.fb_ms_emu(fb) > 0 {
        return;
    }
    convert_natives(ctx, fb);
}

/// Converts the natively multisampled attachments of framebuffer object `fb` to the emulated representation.
fn convert_natives(ctx: &mut Context, fb: u32) {
    let Some(f) = ctx.framebuffers.get(fb) else { return };
    let atts: Vec<Attachment> = f.attachments().collect();
    let mut natives = Vec::new();
    {
        let t = ctx.share.lock();
        for a in &atts {
            let Some(i) = attachment_info(&t, a) else { continue };
            if i.gl_samples > 1 && i.ms_emu.is_none() {
                natives.push(match *a {
                    Attachment::Renderbuffer { name } => MsObj::Renderbuffer(name),
                    Attachment::Texture { name, .. } => MsObj::Texture(name),
                });
            }
        }
    }
    for o in natives {
        ctx.convert_to_emulated(o);
    }
}

/// Draw into an emulated multisample framebuffer: one pass per sample (skipping samples excluded by GL_SAMPLE_MASK
/// / GL_SAMPLE_COVERAGE), each rendering into the sample's layers with the viewport moved so that pixel centers fall
/// on the sample position. Transform feedback, queries and statistics are accounted once. Shaders run per sample (GL
/// permits more invocations than one per pixel) (TS `drawPerSample`).
pub(crate) fn draw_per_sample(ctx: &mut Context, func: &str, mode: GLenum, opts: DrawOpts, n: u32) -> GlResult<()> {
    let mut mask = low_bits(n);
    // GL_MULTISAMPLE disabled: the multisample fragment operations are skipped (GL 4.6 17.3.1).
    let ms_on = ctx.state.enabled(GL_MULTISAMPLE) == Some(true);
    // GL_3DFX_tbuffer: the write mask ANDs the sample mask (its bits beyond the samples are ignored by `low_bits`).
    if ms_on {
        mask &= ctx.legacy_ff.tbuffer_mask;
    }
    if ms_on && ctx.state.enabled(GL_SAMPLE_MASK) == Some(true) {
        mask &= ctx.state.frag.sample_mask;
    }
    if ms_on && ctx.state.enabled(GL_SAMPLE_COVERAGE) == Some(true) {
        let (value, invert) = ctx.state.frag.sample_coverage;
        // (JS Math.round: halves round up.)
        let mut m = low_bits((f64::from(value) * f64::from(n) + 0.5).floor() as u32);
        if invert {
            m = !m & low_bits(n);
        }
        mask &= m;
    }
    ctx.draw.ms_sample_count = n;
    ctx.draw.redirect.emu_marker = None;
    let r = (|| {
        let mut first = true;
        for k in 0..n {
            if (mask >> k) & 1 == 0 {
                continue;
            }
            ctx.draw.ms_sample = Some(k);
            ctx.draw(func, mode, if first { opts.clone() } else { DrawOpts { skip_accounting: true, ..opts.clone() } })?;
            first = false;
        }
        if first {
            // No sample is written: vertex processing, transform feedback and queries still happen.
            let had = ctx.state.enabled(GL_RASTERIZER_DISCARD) == Some(true);
            ctx.state.set_cap(GL_RASTERIZER_DISCARD, true);
            ctx.draw.ms_sample = Some(0);
            let r = ctx.draw(func, mode, opts.clone());
            if !had {
                ctx.state.set_cap(GL_RASTERIZER_DISCARD, false);
            }
            r?;
        }
        Ok(())
    })();
    ctx.draw.ms_sample = None;
    ctx.draw.redirect.emu_marker = None;
    r
}

/// Emulated multisampling: the fragment shader reads gl_SampleMaskIn and shades whole pixels (no sample shading, no
/// sample-rate built-ins), so its mask must hold every sample the primitive covers (`VaryingExtras.coverage`) (TS
/// `msCoverageNeeded`).
pub(crate) fn ms_coverage_needed(ctx: &Context, fs: Option<&TranslatedStage>) -> bool {
    // (GL_MULTISAMPLE disabled: single-sample rasterization; see sampleMaskInBit.)
    let Some(fs) = fs else { return false };
    if ctx.draw.ms_sample.is_none() || ctx.state.enabled(GL_MULTISAMPLE) != Some(true) || !fs.builtin_inputs.contains("gl_SampleMaskIn") {
        return false;
    }
    if ctx.state.enabled(GL_SAMPLE_SHADING) == Some(true) && ctx.state.frag.min_sample_shading > 0.0 {
        return false;
    }
    !fs.builtin_inputs.contains("gl_SampleID") && !fs.builtin_inputs.contains("gl_SamplePosition")
}

/// A stand-in texture of a finished per-sample draw kept for the next one (`DrawState::stand_in_pool`): a draw that needs
/// stand-ins (an inexact polygon offset on a natively multisampled target) usually comes with others, and making the
/// layered texture and its layer views per draw costs more than the draw (an allocation of the whole surface's samples).
/// Its contents do not matter: every aspect a draw reads or writes is copied in from the attachment first
/// ([`begin_stand_ins`]), the others are neither read nor written back.
pub(crate) struct PooledStandIn {
    /// The texture's format, its view format (`StandIn::twin`), size (width, height, layers) and whether it is a depth /
    /// stencil stand-in (its usage).
    format: TextureFormat,
    twin: Option<TextureFormat>,
    size: (u32, u32, u32),
    depth: bool,
    temp: TextureId,
    views: Vec<TextureViewId>,
}

impl PooledStandIn {
    /// The GPU objects of the entry, to release.
    pub(crate) fn resources(self) -> impl Iterator<Item = Resource> {
        self.views.into_iter().map(Resource::TextureView).chain(std::iter::once(Resource::Texture(self.temp)))
    }
}

/// The most stand-ins kept (the attachments of one framebuffer: a few colors and a depth / stencil buffer).
const STAND_IN_POOL: usize = 4;

/// A kept stand-in of `format` / `twin` / `size` / `depth` (see [`PooledStandIn`]); entries of another size are released
/// (the framebuffer was resized or another one is drawn: they would only hold memory).
fn take_pooled(ctx: &mut Context, format: TextureFormat, twin: Option<TextureFormat>, size: (u32, u32, u32), depth: bool) -> Option<(TextureId, Vec<TextureViewId>)> {
    let pool = &mut ctx.draw.stand_in_pool;
    if pool.iter().any(|p| p.size != size) {
        let (keep, stale): (Vec<PooledStandIn>, Vec<PooledStandIn>) = std::mem::take(pool).into_iter().partition(|p| p.size == size);
        *pool = keep;
        for r in stale.into_iter().flat_map(PooledStandIn::resources) {
            ctx.stream.release_after_submit(r);
        }
    }
    let pool = &mut ctx.draw.stand_in_pool;
    let i = pool.iter().position(|p| p.format == format && p.twin == twin && p.depth == depth)?;
    let p = pool.swap_remove(i);
    Some((p.temp, p.views))
}

/// One natively multisampled attachment drawn per sample on a stand-in (see [`begin_stand_ins`]).
pub(crate) struct StandIn {
    /// The attachment's (natively multisampled) texture and its stand-in: a single-sample 2D array texture of the same
    /// size and format with one layer per sample.
    pub real: TextureId,
    pub temp: TextureId,
    /// The render view of each sample's layer (the views the passes of that sample write).
    pub views: Vec<TextureViewId>,
    /// A view of the attachment that reads and writes its stored values (multisampled 2D; color: linear format).
    real_view: TextureViewId,
    /// Color: the format of `real_view` and of the stand-in's copy views (`Some`: an sRGB stand-in read and written
    /// through this linear twin), and the render views of a default framebuffer buffer with a resolve texture
    /// (refreshed after the copy back).
    copy_format: TextureFormat,
    twin: Option<TextureFormat>,
    resolve: Option<(TextureViewId, TextureViewId)>,
    /// The stand-in texture's format (kept with it in the pool).
    format: TextureFormat,
}

impl StandIn {
    /// The render view of sample `s`.
    pub(crate) fn view(&self, s: u32) -> TextureViewId {
        self.views.get(s as usize).copied().unwrap_or(self.views[0])
    }
}

/// The stand-ins of a framebuffer's natively multisampled attachments while a draw runs per sample on them
/// (`DrawState::ms_stand_ins`): GL_MULTISAMPLE disabled on the default framebuffer (single-sample rasterization at the
/// pixel center, every sample of a covered pixel written: GL 4.6 14.3.1 / 14.6.6), and a polygon offset WebGPU's depth
/// bias cannot represent on a draw whose fragment stage does not run per sample (each sample's depth on the polygon's
/// plane plus the offset, `Context::polygon_offset_needs_per_sample`). The stored samples are copied into the
/// stand-ins' layers before the draw and back afterwards, so the attachments keep their native representation (only
/// such draws pay for the copies).
pub(crate) struct MsStandIns {
    pub fb: u32,
    pub samples: u32,
    pub colors: Vec<StandIn>,
    pub depth: Option<StandIn>,
    size: (u32, u32),
    /// The depth / stencil aspects copied (the draw tests / writes them).
    copy_depth: bool,
    copy_stencil: bool,
    releases: Vec<Resource>,
}

impl MsStandIns {
    /// The stand-in of color texture `real`.
    pub(crate) fn color(&self, real: TextureId) -> Option<&StandIn> {
        self.colors.iter().find(|c| c.real == real)
    }

    /// The stand-in of depth / stencil texture `real`.
    pub(crate) fn depth_of(&self, real: TextureId) -> Option<&StandIn> {
        self.depth.as_ref().filter(|d| d.real == real)
    }
}

/// Whether the current draw to framebuffer `fb` runs per sample on stand-ins of its attachments (see [`MsStandIns`]).
pub(crate) fn stand_ins_wanted(ctx: &mut Context, fb: u32) -> bool {
    if ctx.draw.ms_stand_ins.is_some() || ctx.state.enabled(GL_RASTERIZER_DISCARD) == Some(true) {
        return false;
    }
    let ms_on = ctx.state.enabled(GL_MULTISAMPLE) == Some(true);
    if fb == 0 {
        let cfg = ctx.surface_config();
        if cfg.samples <= 1 || cfg.emulated_samples().is_some() {
            return false;
        }
        if !ms_on {
            return true;
        }
        return ctx.polygon_offset_cap_on() && ctx.polygon_offset_needs_per_sample(cfg.depth.then_some(DEPTH_STENCIL_FORMAT), cfg.samples);
    }
    // (Framebuffer objects with GL_MULTISAMPLE disabled are converted: `convert_for_multisample_off`.)
    if !ms_on || !ctx.polygon_offset_cap_on() || ctx.fb_sample_info(fb).0 <= 1 || ctx.fb_ms_emu(fb) > 0 {
        return false;
    }
    let Some(d) = ctx.fb_image_info(fb, GL_DEPTH_ATTACHMENT) else { return false };
    ctx.polygon_offset_needs_per_sample(d.info.map(|i| i.gpu), d.gpu_samples)
}

/// Sets up the stand-ins of the draw framebuffer `fb` (copying the stored samples into them) and returns the sample
/// count the draw runs [`draw_per_sample`] with; [`end_stand_ins`] copies them back. `None`: the targets cannot have
/// stand-ins (layered, separate depth / stencil images, sRGB attachments of a framebuffer object): a framebuffer object
/// is then converted to the emulated representation (permanently, as for GL_MULTISAMPLE disabled), the default
/// framebuffer is drawn natively.
pub(crate) fn begin_stand_ins(ctx: &mut Context, fb: u32) -> Option<u32> {
    let r = stand_ins_of(ctx, fb);
    if r.is_none() && fb != 0 && ctx.framebuffer_status_mut(fb) == GL_FRAMEBUFFER_COMPLETE {
        convert_natives(ctx, fb);
    }
    r
}

fn stand_ins_of(ctx: &mut Context, fb: u32) -> Option<u32> {
    let t = if fb == 0 {
        let split = ctx.draw.default_split.unwrap_or(0);
        ctx.fb_targets_split(0, None, 0, split).ok()?
    } else {
        ctx.fb_targets(fb, None).ok()?
    };
    if t.ms_emu > 0 || t.samples <= 1 || t.layers.is_some() || !t.proxies.is_empty() {
        return None;
    }
    let n = t.samples;
    let (w, h) = (t.width.max(1), t.height.max(1));
    // The attachments: (texture, stored-value view, its format, storage format, render views with a resolve target).
    type ColorSrc = (TextureId, TextureViewId, TextureFormat, TextureFormat, Option<(TextureViewId, TextureViewId)>);
    let mut srcs: Vec<ColorSrc> = Vec::new();
    let mut depth_src: Option<(TextureId, TextureViewId, TextureFormat)> = None;
    if fb == 0 {
        let (cs, ds) = ctx.with_default_draw(|d| {
            let mut cs: Vec<ColorSrc> = Vec::new();
            for ct in t.colors.iter().flatten() {
                if let Some(c) = d.bufs.iter().flatten().find(|c| c.texture == ct.texture) {
                    if !cs.iter().any(|x| x.0 == c.texture) {
                        let (rv, rr) = c.render_views();
                        cs.push((c.texture, c.view, d.view_format, d.render_format, rr.map(|r| (rv, r))));
                    }
                }
            }
            let ds = t.depth.as_ref().and(d.depth_stencil).map(|(tex, v)| (tex, v, DEPTH_STENCIL_FORMAT));
            (cs, ds)
        });
        if cs.len() != t.colors.iter().flatten().count() {
            return None;
        }
        srcs = cs;
        depth_src = ds;
    } else {
        for ct in t.colors.iter().flatten() {
            if ct.format.as_str().ends_with("srgb") || ct.level != 0 || ct.layer != 0 || ct.depth_slice.is_some() {
                return None;
            }
            if !srcs.iter().any(|x| x.0 == ct.texture) {
                srcs.push((ct.texture, ct.view, ct.format, ct.format, None));
            }
        }
        if let Some(d) = &t.depth {
            if d.level != 0 || d.layer != 0 {
                return None;
            }
            depth_src = Some((d.texture, d.view, d.format));
        }
    }
    let st = &ctx.state;
    let on = |cap: GLenum| st.enabled(cap) == Some(true);
    let copy_depth = depth_src.is_some_and(|d| d.2.has_depth()) && (on(GL_DEPTH_TEST) || on(GL_DEPTH_BOUNDS_TEST_EXT));
    let copy_stencil = depth_src.is_some_and(|d| d.2.has_stencil()) && on(GL_STENCIL_TEST);
    ctx.end_pass();
    let adapter = ctx.adapter.clone();
    let size = Extent3d { width: w, height: h, depth_or_array_layers: n };
    let rect = [0.0, 0.0, w as f32, h as f32];
    let layer_view = |tex: TextureId, s: u32, format: Option<TextureFormat>, aspect: TextureAspect| {
        adapter.create_texture_view(
            tex,
            &TextureViewDesc { format, dimension: Some(ViewDimension::D2), aspect, base_array_layer: s, array_layer_count: Some(1), ..TextureViewDesc::default() },
        )
    };
    let mut releases: Vec<Resource> = Vec::new();
    let mut colors: Vec<StandIn> = Vec::new();
    for (real, real_view, copy_format, storage, resolve) in srcs {
        let twin = (copy_format != storage).then_some(copy_format);
        let (temp, views) = match take_pooled(ctx, storage, twin, (w, h, n), false) {
            Some(kept) => kept,
            None => {
                let temp = adapter.create_texture(&TextureDesc {
                    label: "Twilight multisample stand-in",
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: storage,
                    usage: texture_usage::RENDER_ATTACHMENT | texture_usage::TEXTURE_BINDING | texture_usage::COPY_SRC | texture_usage::COPY_DST,
                    view_formats: twin.into_iter().collect(),
                });
                let views: Vec<TextureViewId> = (0..n).map(|s| layer_view(temp, s, None, TextureAspect::All)).collect();
                (temp, views)
            }
        };
        for s in 0..n {
            let dst = match twin {
                Some(f) => {
                    let v = layer_view(temp, s, Some(f), TextureAspect::All);
                    releases.push(Resource::TextureView(v));
                    v
                }
                None => views[s as usize],
            };
            let ms = MsBlit { src: SrcMs::Native, sel: SampleSel::Fixed, sample: s, samples: n, dst_samples: 1 };
            ctx.blit_ms(&BlitSource::new(real_view, SampleKind::of_format(copy_format), w, h), ms, &BlitTarget::color(dst, copy_format, w, h), rect, rect, false, None);
        }
        colors.push(StandIn { real, temp, views, real_view, copy_format, twin, resolve, format: storage });
    }
    let mut depth = None;
    if let Some((real, real_view, fmt)) = depth_src {
        let (temp, views) = match take_pooled(ctx, fmt, None, (w, h, n), true) {
            Some(kept) => kept,
            None => {
                let temp = adapter.create_texture(&TextureDesc {
                    label: "Twilight multisample depth stand-in",
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: fmt,
                    usage: texture_usage::RENDER_ATTACHMENT | texture_usage::TEXTURE_BINDING,
                    view_formats: Vec::new(),
                });
                let views: Vec<TextureViewId> = (0..n).map(|s| layer_view(temp, s, None, TextureAspect::All)).collect();
                (temp, views)
            }
        };
        // (Aspects the draw neither tests nor writes are left out: depth writes need the depth test, stencil writes the
        // stencil test.)
        for (copy, aspect, kind) in [(copy_depth, TextureAspect::DepthOnly, SampleKind::Depth), (copy_stencil, TextureAspect::StencilOnly, SampleKind::Uint)] {
            if !copy {
                continue;
            }
            let aspect = if aspect == TextureAspect::DepthOnly && !fmt.has_stencil() { TextureAspect::All } else { aspect };
            let src = adapter.create_texture_view(real, &TextureViewDesc { aspect, ..TextureViewDesc::default() });
            releases.push(Resource::TextureView(src));
            for s in 0..n {
                let ms = MsBlit { src: SrcMs::Native, sel: SampleSel::Fixed, sample: s, samples: n, dst_samples: 1 };
                let target = BlitTarget::depth(views[s as usize], fmt, w, h);
                if kind == SampleKind::Depth {
                    ctx.blit_ms(&BlitSource::new(src, kind, w, h), ms, &target, rect, rect, false, None);
                } else {
                    ctx.blit_stencil_ms(&BlitSource::new(src, kind, w, h), ms, &target, rect, rect, None);
                }
            }
        }
        depth = Some(StandIn { real, temp, views, real_view, copy_format: fmt, twin: None, resolve: None, format: fmt });
    }
    ctx.draw.ms_stand_ins = Some(MsStandIns { fb, samples: n, colors, depth, size: (w, h), copy_depth, copy_stencil, releases });
    Some(n)
}

/// Copies the stand-ins of [`begin_stand_ins`] back into the attachments (sample `i` of the layer `i`, every pixel)
/// and releases them; the resolve textures of default framebuffer buffers are refreshed by a pass that only resolves.
pub(crate) fn end_stand_ins(ctx: &mut Context) {
    let Some(o) = ctx.draw.ms_stand_ins.take() else { return };
    let (w, h) = o.size;
    let n = o.samples;
    let rect = [0.0, 0.0, w as f32, h as f32];
    ctx.end_pass();
    let adapter = ctx.adapter.clone();
    let array_view = |tex: TextureId, format: Option<TextureFormat>, aspect: TextureAspect| {
        adapter.create_texture_view(
            tex,
            &TextureViewDesc { format, dimension: Some(ViewDimension::D2Array), aspect, base_array_layer: 0, array_layer_count: Some(n), ..TextureViewDesc::default() },
        )
    };
    let ms = MsBlit { src: SrcMs::Layered, sel: SampleSel::PerSample, sample: 0, samples: n, dst_samples: n };
    let mut releases = o.releases;
    for c in &o.colors {
        let src = array_view(c.temp, c.twin, TextureAspect::All);
        releases.push(Resource::TextureView(src));
        ctx.blit_ms(&BlitSource::new(src, SampleKind::of_format(c.copy_format), w, h), ms, &BlitTarget::color(c.real_view, c.copy_format, w, h), rect, rect, false, None);
        if let Some((view, resolve)) = c.resolve {
            ctx.stream.begin_render_pass(RenderPassDesc {
                color: vec![Some(ColorAttachment { view, resolve_target: Some(resolve), depth_slice: None, load: LoadOp::Load, store: true })],
                depth_stencil: None,
                occlusion_query_set: None,
            });
            ctx.stream.end_pass();
        }
    }
    if let Some(d) = &o.depth {
        let fmt = d.copy_format;
        if o.copy_depth {
            let src = array_view(d.temp, None, if fmt.has_stencil() { TextureAspect::DepthOnly } else { TextureAspect::All });
            releases.push(Resource::TextureView(src));
            ctx.blit_ms(&BlitSource::new(src, SampleKind::Depth, w, h), ms, &BlitTarget::depth(d.real_view, fmt, w, h), rect, rect, false, None);
        }
        if o.copy_stencil {
            let src = array_view(d.temp, None, TextureAspect::StencilOnly);
            releases.push(Resource::TextureView(src));
            ctx.blit_stencil_ms(&BlitSource::new(src, SampleKind::Uint, w, h), ms, &BlitTarget::depth(d.real_view, fmt, w, h), rect, rect, None);
        }
    }
    for r in releases {
        ctx.stream.release_after_submit(r);
    }
    // The stand-ins are kept for the next per-sample draw (the copies above are recorded before any later use of them:
    // the stream runs in order), the oldest released beyond the pool's size.
    let kept = o.colors.into_iter().map(|c| (c, false)).chain(o.depth.into_iter().map(|d| (d, true)));
    for (c, depth) in kept {
        ctx.draw.stand_in_pool.push(PooledStandIn { format: c.format, twin: c.twin, size: (w, h, n), depth, temp: c.temp, views: c.views });
    }
    while ctx.draw.stand_in_pool.len() > STAND_IN_POOL {
        let old = ctx.draw.stand_in_pool.remove(0);
        for r in old.resources() {
            ctx.stream.release_after_submit(r);
        }
    }
}
