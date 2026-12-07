//! Draws redirected through intermediate targets: logic ops, advanced blending and image-attachment feedback loops
//! (the first part of `src/gl/draw/redirect.ts`; framebuffer fetch, interlock and primitive ordering are in
//! `redirect_fetch.rs`).
//!
//! The TS closures of `drawRedirected` (`affects`, `srcFormat`, `composite`) are the [`Redirect`] enum here.

use std::collections::HashMap;

use gpu::{texture_usage, Command, Extent3d, Origin3d, Resource, SampleType, TextureAspect, TextureCopy, TextureDesc, TextureDimension, TextureFormat, TextureId, TextureViewDesc, TextureViewId};

use super::types::{ActiveStages, ColorKind, DrawOpts, PassClears};
use crate::blend_advanced::advanced_blend_wgsl;
use crate::enums::*;
use crate::fb_fetch::Snapshots;
use crate::feedback_composite::{input_sample_type, CompositeTarget, Composites};
use crate::framebuffers::{Attachment, ColorTarget, DrawTargets, NormKind, MAX_DRAW_BUFFERS};
use crate::logicop::{attachment_logic_format, logic_op_wgsl, LogicKind};
use crate::mappings::{advanced_blend_bit, is_advanced_blend_equation, uses_dual_source};
use crate::state::fragment_ops::BlendTarget;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// A cached temporary texture of the redirections (TS `logicOpTemps` value).
#[derive(Clone, Copy, Debug)]
struct Temp {
    tex: TextureId,
    format: TextureFormat,
    width: u32,
    height: u32,
    samples: u32,
    usage: u32,
}

/// The caches of the redirected draws of a context.
#[derive(Default, Debug)]
pub struct RedirectState {
    pub(crate) composites: Composites,
    pub(crate) snapshots: Snapshots,
    temps: HashMap<String, Temp>,
    pub(crate) early: super::early_tests::EarlyCaches,
    /// Emulated multisampling: the early-test marker of all samples (TS `emuMarker`).
    pub(crate) emu_marker: Option<TextureViewId>,
}

impl RedirectState {
    /// Releases every GPU object (context destruction).
    pub(crate) fn release(ctx: &mut Context) {
        let adapter = ctx.adapter.clone();
        ctx.draw.redirect.composites.release(adapter.as_ref());
        let mut textures = ctx.draw.redirect.snapshots.release(adapter.as_ref());
        textures.extend(ctx.draw.redirect.temps.drain().map(|(_, t)| t.tex));
        textures.extend(ctx.draw.redirect.early.drain());
        for t in textures {
            ctx.retire_raw_texture(t);
        }
        ctx.draw.redirect.emu_marker = None;
    }
}

/// Which redirection a draw runs (TS closures of `drawWithLogicOp` / `drawWithAdvancedBlend` /
/// `drawWithImageFeedback`).
#[derive(Clone, Debug)]
pub(crate) enum Redirect {
    LogicOp,
    AdvancedBlend,
    /// Color attachments (draw buffer indices) the draw's images access.
    ImageFeedback(Vec<i64>),
    /// A blend with the fragment shader's second output on a device without dual-source blending: the output goes to this color location.
    DualSource(i64),
    /// A blend with an attachment of 32-bit floats on a device without `float32-blendable`.
    Float32Blend,
}

impl Redirect {
    fn what(&self) -> &'static str {
        match self {
            Redirect::LogicOp => "GL_COLOR_LOGIC_OP",
            Redirect::AdvancedBlend => "advanced blending",
            Redirect::ImageFeedback(_) => "image accesses to a color attachment",
            Redirect::DualSource(_) => "dual-source blending",
            Redirect::Float32Blend => "blending of 32-bit floats",
        }
    }

    fn affects(&self, ctx: &Context, c: &ColorTarget, i: usize) -> bool {
        match self {
            Redirect::LogicOp => attachment_logic_format(c.format, &c.info).is_some(),
            Redirect::AdvancedBlend => {
                let b = &ctx.state.frag.blend[i];
                b.enabled && is_advanced_blend_equation(b.eq_rgb) && c.kind == ColorKind::Float
            }
            Redirect::ImageFeedback(list) => list.contains(&(i as i64)),
            Redirect::Float32Blend => shader_blended(ctx, c, i),
            Redirect::DualSource(_) => {
                let b = &ctx.state.frag.blend[i];
                b.enabled && [b.src_rgb, b.dst_rgb, b.src_alpha, b.dst_alpha].into_iter().any(uses_dual_source) && c.kind == ColorKind::Float
            }
        }
    }

    fn src_format(&self, c: &ColorTarget) -> TextureFormat {
        match self {
            Redirect::Float32Blend => c.format,
            Redirect::DualSource(_) if is_float32(c.format) => c.format,
            Redirect::AdvancedBlend | Redirect::DualSource(_) => TextureFormat::Rgba16Float,
            _ => c.format,
        }
    }

    fn keep_blend(&self) -> bool {
        matches!(self, Redirect::ImageFeedback(_))
    }
}

/// The color location of the second output of the fragment shader of the draw, when it blends with it on a device without dual-source
/// blending (see [`Redirect::DualSource`]).
pub(crate) fn dual_source_location(ctx: &Context) -> Option<i64> {
    if ctx.draw.in_logic_op || ctx.adapter.features().has(gpu::Feature::DualSourceBlending) {
        return None;
    }
    let used = ctx.state.frag.blend.iter().any(|b: &BlendTarget| b.enabled && [b.src_rgb, b.dst_rgb, b.src_alpha, b.dst_alpha].into_iter().any(uses_dual_source));
    if !used {
        return None;
    }
    let fs = ctx.active_stages().fs?;
    ctx.with_layout(fs, |_, l| gl_shader::linker::fragment_outputs::dual_output_location(&l.frag_outputs)).flatten()
}

fn is_float32(f: TextureFormat) -> bool {
    matches!(f, TextureFormat::R32Float | TextureFormat::Rg32Float | TextureFormat::Rgba32Float)
}

/// The blend of a draw buffer changes what the fragment's color would write.
fn blends(b: &BlendTarget) -> bool {
    b.enabled && !(b.eq_rgb == GL_FUNC_ADD && b.eq_alpha == GL_FUNC_ADD && b.src_rgb == GL_ONE && b.src_alpha == GL_ONE && b.dst_rgb == GL_ZERO && b.dst_alpha == GL_ZERO)
}

/// Whether a blend equation keeps every result of an unsigned normalized channel in [0, 1] when the source, the
/// destination and the factors are in [0, 1]: MIN / MAX, a sum with one zero or complementary factors (x and 1 - x),
/// a difference whose subtrahend is zeroed. (The constant and SRC1 factors are not known to be in range.)
fn unorm_blend_in_range(eq: GLenum, src: GLenum, dst: GLenum) -> bool {
    let unit = |f: GLenum| {
        matches!(
            f,
            GL_ZERO
                | GL_ONE
                | GL_SRC_COLOR
                | GL_ONE_MINUS_SRC_COLOR
                | GL_DST_COLOR
                | GL_ONE_MINUS_DST_COLOR
                | GL_SRC_ALPHA
                | GL_ONE_MINUS_SRC_ALPHA
                | GL_DST_ALPHA
                | GL_ONE_MINUS_DST_ALPHA
                | GL_SRC_ALPHA_SATURATE
        )
    };
    let complement = |a: GLenum, b: GLenum| {
        [(GL_ZERO, GL_ONE), (GL_SRC_COLOR, GL_ONE_MINUS_SRC_COLOR), (GL_DST_COLOR, GL_ONE_MINUS_DST_COLOR), (GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA), (GL_DST_ALPHA, GL_ONE_MINUS_DST_ALPHA)]
            .into_iter()
            .any(|(x, y)| (a, b) == (x, y) || (a, b) == (y, x))
    };
    match eq {
        GL_MIN | GL_MAX => true,
        GL_FUNC_ADD => unit(src) && unit(dst) && (src == GL_ZERO || dst == GL_ZERO || complement(src, dst)),
        GL_FUNC_SUBTRACT => unit(src) && dst == GL_ZERO,
        GL_FUNC_REVERSE_SUBTRACT => src == GL_ZERO && unit(dst),
        _ => false,
    }
}

/// A normalized format stored as floats (`ColorTarget::norm`: RGB12 / RGBA12 in rgba16float and the 16-bit normalized
/// formats in 32-bit floats without `texture-formats-tier1`, 8-bit snorm stand-ins) that blending `b` could leave
/// outside the format's range: GL clamps the blend result of a fixed-point buffer to [0, 1] ([-1, 1] signed, GL 4.6
/// sections 17.3.6 and 17.3.7), the hardware blending into floats does not. (The fragment shader clamps its outputs
/// to the range already, and the stored values are in it.)
fn norm_blend_unclamped(c: &ColorTarget, b: &BlendTarget) -> bool {
    match c.norm {
        Some(NormKind::Unorm) => !unorm_blend_in_range(b.eq_rgb, b.src_rgb, b.dst_rgb) || (!c.no_alpha && !unorm_blend_in_range(b.eq_alpha, b.src_alpha, b.dst_alpha)),
        Some(NormKind::Snorm) => true,
        None => false,
    }
}

/// Draw buffer `i` blends onto `c` in a composite pass (see [`Redirect::Float32Blend`]): 32-bit floats on a device
/// without `float32-blendable`, or a normalized format stored as floats whose blend results need clamping.
fn shader_blended(ctx: &Context, c: &ColorTarget, i: usize) -> bool {
    let b = &ctx.state.frag.blend[i];
    blends(b) && ((is_float32(c.format) && !ctx.adapter.features().has(gpu::Feature::Float32Blendable)) || norm_blend_unclamped(c, b))
}

/// A draw buffer blends onto 32-bit floats on a device that cannot, or onto a normalized format stored as floats
/// beyond its range: a composite pass blends (and clamps) (see [`Redirect::Float32Blend`]).
pub(crate) fn float32_blend_active(ctx: &mut Context) -> bool {
    if ctx.draw.in_logic_op || !ctx.state.frag.blend.iter().any(blends) || advanced_blend_active(ctx) {
        return false;
    }
    // (With both features no normalized format is stored as floats: see `formats::table` and
    // `formats::packed_render_target`. The common case skips working out the targets.)
    let features = ctx.adapter.features();
    if features.has(gpu::Feature::Float32Blendable) && features.has(gpu::Feature::TextureFormatsTier1) {
        return false;
    }
    // (An enabled logic op replaces blending, as the pipeline of the draw has it: see `render_pipeline`.)
    if ctx.state.enabled(GL_COLOR_LOGIC_OP) == Some(true) {
        return false;
    }
    let Ok(t) = ctx.draw_render_targets() else { return false };
    let ctx: &Context = ctx;
    t.colors.iter().enumerate().any(|(i, c)| c.as_ref().is_some_and(|c| shader_blended(ctx, c, i)))
}

pub(crate) fn draw_with_float32_blend(ctx: &mut Context, func: &str, mode: GLenum, opts: DrawOpts) -> GlResult<()> {
    ctx.draw_redirected(func, mode, opts, Redirect::Float32Blend)
}

pub(crate) fn draw_with_dual_source(ctx: &mut Context, func: &str, mode: GLenum, opts: DrawOpts, location: i64) -> GlResult<()> {
    ctx.draw_redirected(func, mode, opts, Redirect::DualSource(location))
}

/// The groups of the color attachments of `t` that a pass of the device holds together: `None` when one pass holds them all (WebGPU limits the bytes of a
/// sample of a pass's color attachments, OpenGL does not).
/// Whether the draw framebuffer's draw buffers could exceed the device's color bytes per sample (see [`color_target_groups`]), without
/// working out its targets: a target costs at most 16 bytes and 3 of alignment, and one target alone is never split.
pub(crate) fn color_groups_possible(ctx: &Context) -> bool {
    color_groups_possible_reserving(ctx, 0)
}

/// [`color_groups_possible`] with `reserve` bytes of each pass taken by a target of the emulation (the r8unorm coverage
/// target of a redirected draw: 1 byte).
pub(crate) fn color_groups_possible_reserving(ctx: &Context, reserve: u64) -> bool {
    let n = ctx.framebuffers.get(ctx.framebuffers.draw).map_or(0, |f| f.draw_buffers.iter().filter(|&&b| b != GL_NONE).count()) as u64;
    n >= 2 && n * 19 + reserve > ctx.limits().max_color_attachment_bytes_per_sample
}

pub(crate) fn color_target_groups(ctx: &Context, t: &DrawTargets) -> Option<Vec<Vec<usize>>> {
    color_target_groups_reserving(ctx, t, 0)
}

/// [`color_target_groups`] with `reserve` bytes (alignment 1) of each pass kept for a target of the emulation placed after the
/// attachments (see [`color_groups_possible_reserving`]).
pub(crate) fn color_target_groups_reserving(ctx: &Context, t: &DrawTargets, reserve: u32) -> Option<Vec<Vec<usize>>> {
    let limit = (ctx.limits().max_color_attachment_bytes_per_sample as u32).saturating_sub(reserve);
    let cost = |f: TextureFormat| -> (u32, u32) {
        // (WebGPU's render target pixel byte cost and alignment.)
        let name = f.as_str();
        let bytes = f.bytes_per_texel();
        match name {
            "rgba8unorm" | "rgba8unorm-srgb" | "bgra8unorm" | "bgra8unorm-srgb" | "rgba8snorm" => (8, 1),
            "rgba8uint" | "rgba8sint" => (4, 1),
            "rgb10a2unorm" | "rgb10a2uint" | "rg11b10ufloat" => (8, 4),
            _ if name.starts_with("rgba") => (bytes, bytes / 4),
            _ if name.starts_with("rg") => (bytes, bytes / 2),
            _ => (bytes, bytes),
        }
    };
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut used = 0u32;
    for (i, c) in t.colors.iter().enumerate() {
        let Some(c) = c else { continue };
        let (bytes, align) = cost(c.format);
        let at = used.next_multiple_of(align.max(1));
        if groups.is_empty() || at + bytes > limit {
            groups.push(vec![i]);
            used = bytes;
        } else {
            groups.last_mut().unwrap_or(&mut Vec::new()).push(i);
            used = at + bytes;
        }
    }
    (groups.len() > 1).then_some(groups)
}

pub(crate) fn logic_op_active(ctx: &Context) -> bool {
    !ctx.draw.in_logic_op && ctx.state.frag.logic_op != GL_COPY && ctx.state.enabled(GL_COLOR_LOGIC_OP) == Some(true)
}

/// GL_COLOR_LOGIC_OP combines each fragment with the color stored at its location (GL 4.6 section 17.3.9), so the
/// fragments of one draw that overlap apply the op one after the other (s2 op (s1 op d)). The composite of
/// `Context::draw_redirected` combines the last fragment of each sample with the destination as it was before the
/// draw: the same result for the ops that do not read the destination (CLEAR, COPY, COPY_INVERTED, SET) and for NOOP.
/// The others need the primitives of the draw in order (`draw_primitive_ordered`: a composite per pass of primitives
/// with disjoint window-space bounds, `logic_op_batch.rs`, else per primitive), when
/// the op applies to an attachment the draw writes.
pub(crate) fn logic_op_needs_order(ctx: &mut Context) -> bool {
    if matches!(ctx.state.frag.logic_op, GL_CLEAR | GL_COPY | GL_COPY_INVERTED | GL_SET | GL_NOOP) || ctx.state.enabled(GL_RASTERIZER_DISCARD) == Some(true) {
        return false;
    }
    let Ok(t) = ctx.draw_render_targets() else { return false };
    t.colors.iter().enumerate().any(|(i, c)| c.as_ref().is_some_and(|c| attachment_logic_format(c.format, &c.info).is_some() && ctx.state.frag.blend[i].color_mask.iter().any(|&m| m)))
}

/// A logic-op draw (one primitive of it when ordered): through the composite of `Context::draw_redirected`, in
/// groups of color attachments when a pass of the device cannot hold them all together with the coverage target.
pub(crate) fn draw_with_logic_op(ctx: &mut Context, func: &str, mode: GLenum, opts: DrawOpts) -> GlResult<()> {
    if !ctx.draw.in_logic_op && ctx.limits().max_color_attachment_bytes_per_sample < 64 && color_groups_possible_reserving(ctx, 1) {
        if let Ok(t) = ctx.draw_render_targets() {
            if let Some(groups) = color_target_groups_reserving(ctx, &t, 1) {
                return ctx.draw_in_groups(func, mode, opts, &t, groups, Some(Redirect::LogicOp));
            }
        }
    }
    ctx.draw_redirected(func, mode, opts, Redirect::LogicOp)
}

/// KHR_blend_equation_advanced: an advanced equation is in use by a draw buffer with blending enabled.
pub(crate) fn advanced_blend_active(ctx: &Context) -> bool {
    if ctx.draw.in_logic_op {
        return false;
    }
    let db = ctx.draw_buffers_of_draw_fb();
    ctx.state.frag.blend.iter().enumerate().any(|(i, b)| b.enabled && is_advanced_blend_equation(b.eq_rgb) && db.get(i).copied().unwrap_or(GL_NONE) != GL_NONE)
}

/// ARB_blend_func_extended: blending with a SRC1 factor while a draw buffer at an index of
/// GL_MAX_DUAL_SOURCE_DRAW_BUFFERS or above is not NONE fails draws (and glBegin) with INVALID_OPERATION (GL 4.6 17.3.6.3).
pub(crate) fn dual_source_blend_error(ctx: &Context, func: &str) -> Option<GlError> {
    let dual = ctx.state.frag.blend.iter().any(|b: &BlendTarget| b.enabled && [b.src_rgb, b.dst_rgb, b.src_alpha, b.dst_alpha].into_iter().any(uses_dual_source));
    if !dual {
        return None;
    }
    let max = usize::from(ctx.attribs.profile != crate::context::Profile::Es || ctx.adapter.features().has(gpu::Feature::DualSourceBlending));
    if ctx.draw_buffers_of_draw_fb().iter().skip(max).all(|&b| b == GL_NONE) {
        return None;
    }
    Some(GlError::invalid_operation(format!("{func}: dual-source blending with more draw buffers than GL_MAX_DUAL_SOURCE_DRAW_BUFFERS")))
}

/// KHR_blend_equation_advanced draw errors: with an advanced equation in use, more than one active draw buffer, or a
/// fragment shader lacking the matching layout(blend_support_*) qualifier, make draws fail with INVALID_OPERATION.
pub(crate) fn advanced_blend_error(ctx: &Context, func: &str) -> Option<GlError> {
    if !advanced_blend_active(ctx) {
        return None;
    }
    let db = ctx.draw_buffers_of_draw_fb();
    let active: Vec<(usize, GLenum)> = db.iter().copied().enumerate().filter(|&(_, b)| b != GL_NONE).collect();
    if active.len() > 1 || active.first().is_some_and(|a| a.1 == GL_FRONT_AND_BACK) {
        return Some(GlError::invalid_operation(format!("{func}: advanced blend equations need a single draw buffer")));
    }
    let fs = ctx.active_stages().fs;
    if let (Some(fs), Some(&(i, _))) = (fs, active.first()) {
        let bit = i64::from(advanced_blend_bit(ctx.state.frag.blend[i].eq_rgb));
        let support = ctx.with_stage(fs, gl_shader::translator::ShaderStage::Fragment, |s| s.blend_support.unwrap_or(0));
        if let Some(sup) = support {
            if sup & bit == 0 {
                return Some(GlError::invalid_operation(format!("{func}: the fragment shader does not declare layout(blend_support_*) for the blend equation")));
            }
        }
    }
    None
}

pub(crate) fn draw_with_advanced_blend(ctx: &mut Context, func: &str, mode: GLenum, opts: DrawOpts) -> GlResult<()> {
    ctx.draw_redirected(func, mode, opts, Redirect::AdvancedBlend)
}

/// Color attachments of the draw framebuffer (draw buffer indices) whose texture level the draw's images also access:
/// images of the fragment stage (storage textures cannot be attachments of the same pass) and written buffer-backed
/// images of any stage (their copy-back would overwrite the color output). `None` when there are none (TS
/// `imageAttachmentConflicts`).
pub(crate) fn image_attachment_conflicts(ctx: &Context, stages: &ActiveStages) -> Option<Vec<i64>> {
    use gl_shader::translator::stage_types::ImageAccessKind;
    use gl_shader::translator::ShaderStage;
    // (No image uniforms in any of the programs: nothing to conflict.)
    {
        let t = ctx.share.lock();
        if !stages.graphics_programs().into_iter().any(|p| t.program_opt(p).and_then(|x| x.draw_facts()).is_none_or(|f| f.images > 0)) {
            return None;
        }
    }
    let mut units: Vec<i64> = Vec::new();
    for (prog, is_fs) in [(stages.vs, false), (stages.tcs, false), (stages.tes, false), (stages.gs, false), (stages.fs, true)] {
        let Some(prog) = prog else { continue };
        let found = ctx.with_layout(prog, |_, l| {
            l.images
                .iter()
                .filter(|im| !im.size_only)
                .filter(|im| {
                    let fs_var = is_fs && im.vars.iter().any(|v| v.stage == ShaderStage::Fragment);
                    fs_var || (im.buffered && im.access != ImageAccessKind::Read)
                })
                .map(|im| im.unit)
                .collect::<Vec<_>>()
        });
        units.extend(found.unwrap_or_default());
    }
    let fb = ctx.framebuffers.draw;
    if units.is_empty() || fb == 0 {
        return None;
    }
    let f = ctx.framebuffers.get(fb)?;
    let t = ctx.share.lock();
    let mut out = Vec::new();
    for (i, a) in f.color.iter().enumerate() {
        let Some(Attachment::Texture { name, level, .. }) = *a else { continue };
        if f.draw_buffers[i] == GL_NONE {
            continue;
        }
        let Some(tex) = t.attached_texture(name) else { continue };
        let root_name = tex.view_of.map_or(name, |v| v.parent);
        let glevel = tex.gpu_level(level);
        let hit = units.iter().any(|&u| {
            ctx.image_unit_texture(&t, u).is_some_and(|(ut, iu)| {
                let un = ut.view_of.map_or(iu.texture, |v| v.parent);
                un == root_name && ut.gpu_level(iu.level.max(0) as u32) == glevel
            })
        });
        if hit {
            if let Some(pos) = f.draw_buffers.iter().position(|&b| b == GL_COLOR_ATTACHMENT0 + i as u32) {
                out.push(pos as i64);
            }
        }
    }
    (!out.is_empty()).then_some(out)
}

pub(crate) fn draw_with_image_feedback(ctx: &mut Context, func: &str, mode: GLenum, opts: DrawOpts, conflicts: Vec<i64>) -> GlResult<()> {
    ctx.draw_redirected(func, mode, opts, Redirect::ImageFeedback(conflicts))
}

impl Context {
    /// The draw buffers of the draw framebuffer.
    fn draw_buffers_of_draw_fb(&self) -> [GLenum; MAX_DRAW_BUFFERS] {
        self.framebuffers.get(self.framebuffers.draw).map_or([GL_NONE; MAX_DRAW_BUFFERS], |f| f.draw_buffers)
    }

    /// Releases a raw GPU texture and the cached views of it.
    pub(crate) fn retire_raw_texture(&mut self, tex: TextureId) {
        let keys: Vec<_> = self.draw.view_cache.keys().filter(|k| k.0 == tex).cloned().collect();
        for k in keys {
            if let Some(v) = self.draw.view_cache.remove(&k) {
                self.stream.release_after_submit(Resource::TextureView(v));
            }
        }
        self.stream.release_after_submit(Resource::Texture(tex));
    }

    /// A cached temporary texture for the redirections (TS `logicOpTemp`) and its default view.
    fn logic_op_temp(&mut self, role: &str, format: TextureFormat, width: u32, height: u32, samples: u32, usage: u32) -> (TextureId, TextureViewId) {
        if let Some(t) = self.draw.redirect.temps.get(role).copied() {
            if (t.format, t.width, t.height, t.samples, t.usage) == (format, width, height, samples, usage) {
                let v = self.raw_view(t.tex, TextureViewDesc::default());
                return (t.tex, v);
            }
            self.retire_raw_texture(t.tex);
        }
        let tex = self.adapter.create_texture(&TextureDesc {
            label: "logic op temporary",
            size: Extent3d::d2(width, height),
            mip_level_count: 1,
            sample_count: samples,
            dimension: TextureDimension::D2,
            format,
            usage,
            view_formats: Vec::new(),
        });
        self.draw.redirect.temps.insert(role.to_string(), Temp { tex, format, width, height, samples, usage });
        let v = self.raw_view(tex, TextureViewDesc::default());
        (tex, v)
    }

    /// Runs the composite pass of `kind` for draw buffer `i` (TS `composite` callbacks).
    #[allow(clippy::too_many_arguments)]
    fn composite_redirect(&mut self, kind: &Redirect, i: usize, c: &ColorTarget, samples: u32, src: TextureViewId, dst: TextureViewId, cov: TextureViewId, second: Option<TextureViewId>) {
        let target = CompositeTarget { view: c.view, resolve: c.resolve, depth_slice: c.depth_slice, format: c.format };
        let mask = self.write_mask_of(i, Some(c));
        match kind {
            Redirect::LogicOp => {
                let Some(lf) = attachment_logic_format(c.format, &c.info) else { return };
                let op = self.state.frag.logic_op;
                let st = match lf.kind {
                    LogicKind::Sint => SampleType::Sint,
                    LogicKind::Uint => SampleType::Uint,
                    LogicKind::Unorm => SampleType::UnfilterableFloat,
                };
                let key = format!("logic:{op}:{}:{samples}:{mask}", c.format.as_str());
                let p = self.composite_pipeline(key, "logic op", || logic_op_wgsl(op, lf, samples), &[st, st, SampleType::UnfilterableFloat], c.format, samples, mask);
                self.run_composite(p, &target, &[src, dst, cov]);
            }
            Redirect::AdvancedBlend => {
                let eq = self.state.frag.blend[i].eq_rgb;
                let overlap = self.state.frag.blend_overlap;
                let premult = self.state.frag.blend_premultiplied;
                let key = format!("adv:{eq}:{overlap}:{premult}:{}:{samples}:{mask}", c.format.as_str());
                let u = SampleType::UnfilterableFloat;
                let p = self.composite_pipeline(key, "advanced blend", || advanced_blend_wgsl(eq, c.format, samples, overlap, premult).unwrap_or_default(), &[u, u, u], c.format, samples, mask);
                self.run_composite(p, &target, &[src, dst, cov]);
            }
            Redirect::DualSource(_) | Redirect::Float32Blend => {
                let (b, constant) = (self.state.frag.blend[i], self.state.frag.blend_color);
                let lo = match c.info.kind {
                    crate::formats::ComponentKind::Unorm => Some(0.0f32),
                    crate::formats::ComponentKind::Snorm => Some(-1.0f32),
                    _ => None,
                };
                let factors = [b.eq_rgb, b.eq_alpha, b.src_rgb, b.dst_rgb, b.src_alpha, b.dst_alpha];
                let key = format!("dual:{factors:?}:{constant:?}:{lo:?}:{}:{samples}:{mask}", c.format.as_str());
                let u = SampleType::UnfilterableFloat;
                let p = self.composite_pipeline(key, "dual-source blend", || crate::blend_advanced::dual_source_blend_wgsl(factors, constant, lo, samples), &[u, u, u, u], c.format, samples, mask);
                self.run_composite(p, &target, &[src, dst, cov, second.unwrap_or(src)]);
            }
            Redirect::ImageFeedback(_) => {
                let _ = input_sample_type(c.kind);
                self.composite_coverage_copy(&target, c.kind, samples, mask, src, cov);
            }
        }
    }

    /// A draw to more color attachments than a pass of the device holds: once for each group of them. Only one group
    /// (the first) updates the depth and stencil buffers and counts occlusion samples, and only the first draw made
    /// accounts for the command (transform feedback, primitive queries, statistics).
    ///
    /// Plain groups (`redirect` `None`): the first draws first, against the depth and stencil as they are; the others
    /// test against what it left (depth GL_EQUAL where it wrote depth).
    ///
    /// Redirected groups (`redirect`: each group drawn through `Context::draw_redirected` of that kind, with a free
    /// color slot and the bytes of its coverage target): the others draw first, testing against the depth and
    /// stencil as they are without updating them, and the first draws last with the updates. For one primitive (the
    /// primitive-ordered redirections), whose fragments reach each sample at most once, every group then passes and
    /// fails exactly the samples the single draw would.
    pub(crate) fn draw_in_groups(&mut self, func: &str, mode: GLenum, opts: DrawOpts, t: &DrawTargets, groups: Vec<Vec<usize>>, redirect: Option<Redirect>) -> GlResult<()> {
        let (depth_func, depth_mask) = (self.state.frag.depth_func, self.state.depth_mask);
        let (front, back) = (self.state.frag.stencil_front, self.state.frag.stencil_back);
        let saved_redirect = self.draw.logic_op_redirect.take();
        let (saved_in, saved_occlusion) = (self.draw.in_logic_op, self.draw.suppress_occlusion);
        let order: Vec<usize> = if redirect.is_some() { (1..groups.len()).chain([0]).collect() } else { (0..groups.len()).collect() };
        let mut result = Ok(());
        for (step, &n) in order.iter().enumerate() {
            let group = &groups[n];
            let mut colors = t.colors.clone();
            for (i, c) in colors.iter_mut().enumerate() {
                if !group.contains(&i) {
                    *c = None;
                }
            }
            let redirected = DrawTargets { key: format!("{}|g{n}", t.key), colors, proxies: t.proxies.iter().copied().filter(|p| p.depth || group.iter().any(|&i| t.colors[i].is_some_and(|c| c.texture == p.proxy))).collect(), ..t.clone() };
            if n > 0 {
                if redirect.is_some() {
                    self.state.depth_mask = false;
                } else if self.state.depth_mask {
                    self.state.frag.depth_func = GL_EQUAL;
                    self.state.depth_mask = false;
                }
                for s in [&mut self.state.frag.stencil_front, &mut self.state.frag.stencil_back] {
                    s.fail = GL_KEEP;
                    s.zfail = GL_KEEP;
                    s.zpass = GL_KEEP;
                }
                self.draw.suppress_occlusion = true;
            } else {
                self.state.frag.depth_func = depth_func;
                self.state.depth_mask = depth_mask;
                self.state.frag.stencil_front = front;
                self.state.frag.stencil_back = back;
                self.draw.suppress_occlusion = saved_occlusion;
            }
            let o = if step > 0 { DrawOpts { skip_accounting: true, ..opts.clone() } } else { opts.clone() };
            self.end_pass();
            self.draw.logic_op_redirect = Some(redirected);
            let r = if let Some(kind) = &redirect {
                self.draw.in_logic_op = false;
                self.draw_redirected(func, mode, o, kind.clone())
            } else {
                self.draw.in_logic_op = true;
                self.draw(func, mode, o)
            };
            self.end_pass();
            self.draw.logic_op_redirect = None;
            self.draw.in_logic_op = false;
            if r.is_err() {
                result = r;
                break;
            }
        }
        self.state.frag.depth_func = depth_func;
        self.state.depth_mask = depth_mask;
        self.state.frag.stencil_front = front;
        self.state.frag.stencil_back = back;
        self.draw.logic_op_redirect = saved_redirect;
        self.draw.in_logic_op = saved_in;
        self.draw.suppress_occlusion = saved_occlusion;
        result
    }

    /// Run a draw whose color results are combined with the destination by a composite pass (logic ops, advanced
    /// blending, image feedback): the draw renders the attachments selected by `kind` into temporary source
    /// textures (blending off, all channels written) plus an r8unorm coverage target at a free color location;
    /// each affected destination is copied, then the composite writes the combination into the attachment where
    /// coverage was recorded (TS `drawRedirected`).
    fn draw_redirected(&mut self, func: &str, mode: GLenum, opts: DrawOpts, kind: Redirect) -> GlResult<()> {
        let plain = |ctx: &mut Context, opts: DrawOpts| {
            ctx.draw.in_logic_op = true;
            let r = ctx.draw(func, mode, opts);
            ctx.draw.in_logic_op = false;
            r
        };
        if self.state.enabled(GL_RASTERIZER_DISCARD) == Some(true) || (opts.indirect.is_none() && (opts.count <= 0 || opts.instances <= 0)) || self.active_stages().fs.is_none() {
            return plain(self, opts);
        }
        let Ok(t) = self.draw_render_targets() else { return plain(self, opts) };
        let mut keep_blend = kind.keep_blend();
        let affected: Vec<usize> =
            t.colors.iter().enumerate().filter(|(i, c)| c.as_ref().is_some_and(|c| kind.affects(self, c, *i)) && self.state.frag.blend[*i].color_mask.iter().any(|&m| m)).map(|(i, _)| i).collect();
        if affected.is_empty() {
            return plain(self, opts);
        }
        let mut cov = 0;
        while cov < MAX_DRAW_BUFFERS && t.colors.get(cov).is_some_and(Option::is_some) {
            cov += 1;
        }
        if cov >= MAX_DRAW_BUFFERS.min(self.limits().max_color_attachments as usize) {
            // Every color slot holds an attachment: the coverage target needs one, so the draw is made in two groups,
            // one attachment (an unaffected one if there is one) and the others, each with a slot free (the redirected
            // draws of groups, see `draw_in_groups`).
            let present: Vec<usize> = t.colors.iter().enumerate().filter(|(_, c)| c.is_some()).map(|(i, _)| i).collect();
            let alone = present.iter().rev().copied().find(|i| !affected.contains(i)).or_else(|| present.last().copied());
            if let (Some(k), true) = (alone, present.len() >= 2) {
                let others: Vec<usize> = present.iter().copied().filter(|&i| i != k).collect();
                return self.draw_in_groups(func, mode, opts, &t, vec![others, vec![k]], Some(kind));
            }
            self.warn(&format!("{func}: {} needs a free color attachment slot; ignored", kind.what()));
            return plain(self, opts);
        }
        // (Every engine texture has COPY_SRC: the TS check of the attachment usage is not needed.)
        let samples = t.samples;
        // Multisample storage cannot be copied: the sources start cleared and replace the covered samples (no blending).
        if keep_blend && samples > 1 {
            if affected.iter().any(|&i| self.state.frag.blend[i].enabled) {
                self.warn(&format!("{func}: {}: blending is ignored on multisample attachments", kind.what()));
            }
            keep_blend = false;
        }
        let mut colors = t.colors.clone();
        let mut temps: HashMap<usize, (TextureId, TextureViewId, TextureId, TextureViewId, u32, u32)> = HashMap::new();
        for &i in &affected {
            let c = t.colors[i].unwrap();
            let (w, h) = (c.width.max(1), c.height.max(1));
            let sf = kind.src_format(&c);
            let src_usage = texture_usage::RENDER_ATTACHMENT | texture_usage::TEXTURE_BINDING | if keep_blend { texture_usage::COPY_DST } else { 0 };
            let (src, src_view) = self.logic_op_temp(&format!("src{i}"), sf, w, h, samples, src_usage);
            let (dst, dst_view) = if keep_blend {
                (src, src_view)
            } else {
                let u = texture_usage::COPY_DST | texture_usage::TEXTURE_BINDING | if samples > 1 { texture_usage::RENDER_ATTACHMENT } else { 0 };
                self.logic_op_temp(&format!("dst{i}"), c.format, w, h, samples, u)
            };
            temps.insert(i, (src, src_view, dst, dst_view, w, h));
            colors[i] = Some(ColorTarget { view: src_view, depth_slice: None, format: sf, texture: src, level: 0, layer: 0, no_alpha: false, width: w, height: h, kind: c.kind, blendable: false, norm: None, no_write: false, ..c });
        }
        let (cov_tex, cov_view) = self.logic_op_temp("cov", TextureFormat::R8Unorm, t.width, t.height, samples, texture_usage::RENDER_ATTACHMENT | texture_usage::TEXTURE_BINDING);
        while colors.len() < cov {
            colors.push(None);
        }
        let cov_info = self.format_of(GL_R8).unwrap_or_else(|| t.colors[affected[0]].unwrap().info);
        let cov_target = ColorTarget { view: cov_view, depth_slice: None, format: TextureFormat::R8Unorm, texture: cov_tex, info: cov_info, level: 0, layer: 0, no_alpha: false, width: t.width, height: t.height, kind: ColorKind::Float, blendable: true, norm: None, no_write: false, resolve: None };
        if colors.len() == cov {
            colors.push(Some(cov_target));
        } else {
            colors[cov] = Some(cov_target);
        }
        // (The second output of a dual-source blend has a target of its own.)
        let second = if let Redirect::DualSource(location) = kind {
            let location = location as usize;
            let (tex, view) = self.logic_op_temp("src1", TextureFormat::Rgba16Float, t.width, t.height, samples, texture_usage::RENDER_ATTACHMENT | texture_usage::TEXTURE_BINDING);
            while colors.len() <= location {
                colors.push(None);
            }
            colors[location] = Some(ColorTarget { view, format: TextureFormat::Rgba16Float, texture: tex, ..cov_target });
            Some((location, view))
        } else {
            None
        };
        // Attachments rendered through stand-ins: colors are composited below (they sync around the composite
        // passes), depth / stencil stand-ins sync around the redirected pass as usual.
        let color_proxies: Vec<_> = t.proxies.iter().filter(|p| !p.depth).copied().collect();
        let redirected = DrawTargets { key: format!("{}|logic", t.key), colors, proxies: t.proxies.iter().filter(|p| p.depth).copied().collect(), ..t.clone() };

        // 1) Copy the destinations.
        self.end_pass();
        if !color_proxies.is_empty() {
            self.sync_proxies_in(&color_proxies, t.width, t.height);
        }
        for &i in &affected {
            let c = t.colors[i].unwrap();
            let x = temps[&i];
            self.stream.command(Command::CopyTextureToTexture {
                src: TextureCopy { texture: c.texture, mip_level: c.level, origin: Origin3d { x: 0, y: 0, z: c.depth_slice.unwrap_or(c.layer) }, aspect: TextureAspect::All },
                dst: TextureCopy { texture: x.2, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All },
                size: Extent3d::d2(x.4, x.5),
            });
        }
        // 2) Render the draw into cleared source/coverage textures.
        let mut clears = PassClears::default();
        if !keep_blend {
            for &i in &affected {
                clears.color.push((i, [0.0; 4]));
            }
        }
        clears.color.push((cov, [0.0; 4]));
        if let Some((location, _)) = second {
            clears.color.push((location, [0.0; 4]));
        }
        let saved_blend = self.state.frag.blend;
        let masked: Vec<usize> = if keep_blend { vec![cov] } else { affected.iter().copied().chain([cov]).chain(second.map(|s| s.0)).collect() };
        for i in masked {
            let b = self.state.frag.blend[i];
            self.state.frag.blend[i] = BlendTarget { enabled: false, color_mask: [true; 4], ..b };
        }
        self.draw.logic_op_redirect = Some(redirected.clone());
        self.draw.logic_op_coverage = Some(cov as i64);
        self.draw.dual_second = second.map(|s| s.0 as i64);
        self.draw.in_logic_op = true;
        let mut r = Ok(());
        if self.begin_pass(&redirected, Some(&clears)) {
            r = self.draw(func, mode, opts);
        }
        self.end_pass();
        self.state.frag.blend = saved_blend;
        self.draw.logic_op_redirect = None;
        self.draw.logic_op_coverage = None;
        self.draw.dual_second = None;
        self.draw.in_logic_op = false;
        r?;
        // 3) Composite into the attachments.
        for &i in &affected {
            let c = t.colors[i].unwrap();
            let x = temps[&i];
            self.composite_redirect(&kind, i, &c, samples, x.1, x.3, cov_view, second.map(|s| s.1));
        }
        for cmd in self.proxy_copies(&color_proxies, t.width, t.height, true) {
            self.stream.command(cmd);
        }
        Ok(())
    }
}

#[cfg(test)]
mod dual_source_tests {
    use crate::context::test_context;
    use crate::enums::*;

    #[test]
    fn dual_source_blending_needs_the_draw_buffers_from_the_max_on_to_be_none() {
        let (mut c, _) = test_context();
        let f = c.gen_framebuffers(1).unwrap()[0];
        c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
        c.enable(GL_BLEND).unwrap();
        c.blend_func(GL_SRC1_COLOR, GL_ONE).unwrap();
        c.draw_buffers(&[GL_COLOR_ATTACHMENT0]).unwrap();
        assert!(super::dual_source_blend_error(&c, "t").is_none());
        // One active draw buffer, at index 1 (>= GL_MAX_DUAL_SOURCE_DRAW_BUFFERS).
        c.draw_buffers(&[GL_NONE, GL_COLOR_ATTACHMENT1]).unwrap();
        assert_eq!(super::dual_source_blend_error(&c, "t").map(|e| e.code), Some(GL_INVALID_OPERATION));
    }
}

#[cfg(test)]
mod norm_blend_tests {
    use super::unorm_blend_in_range;
    use crate::enums::*;

    /// Blends whose results stay in [0, 1] for in-range inputs run on the hardware; the others need the clamping
    /// composite on a normalized format stored as floats.
    #[test]
    fn unorm_blend_range() {
        assert!(unorm_blend_in_range(GL_FUNC_ADD, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA));
        assert!(unorm_blend_in_range(GL_FUNC_ADD, GL_ONE_MINUS_DST_ALPHA, GL_DST_ALPHA));
        assert!(unorm_blend_in_range(GL_FUNC_ADD, GL_ZERO, GL_SRC_COLOR));
        assert!(unorm_blend_in_range(GL_MIN, GL_ONE, GL_ONE));
        assert!(unorm_blend_in_range(GL_MAX, GL_CONSTANT_COLOR, GL_ONE));
        assert!(unorm_blend_in_range(GL_FUNC_SUBTRACT, GL_ONE, GL_ZERO));
        assert!(!unorm_blend_in_range(GL_FUNC_ADD, GL_ONE, GL_ONE));
        assert!(!unorm_blend_in_range(GL_FUNC_ADD, GL_SRC_ALPHA, GL_ONE));
        assert!(!unorm_blend_in_range(GL_FUNC_SUBTRACT, GL_ONE, GL_ONE));
        assert!(!unorm_blend_in_range(GL_FUNC_REVERSE_SUBTRACT, GL_ONE, GL_ONE));
        assert!(!unorm_blend_in_range(GL_FUNC_ADD, GL_CONSTANT_COLOR, GL_ZERO));
        assert!(!unorm_blend_in_range(GL_FUNC_ADD, GL_SRC1_COLOR, GL_ZERO));
    }
}
