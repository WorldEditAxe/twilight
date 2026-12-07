//! Layered rendering: draws repeated per layer / per view (gl_Layer, gl_ViewportIndex, multiview, stencil export).
//! Port of `src/gl/draw/layered.ts`.
//!
//! `clearEachLayer` / `clearEachSample` of the TS are not here: the clears of `framebuffers/clear.rs` loop over the
//! layers and samples themselves.

use super::types::DrawOpts;
use crate::enums::*;
use crate::framebuffers::{attachment_info, Attachment};
use crate::state::fragment_ops::StencilFace;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// OVR_multiview: the number of views of the framebuffer (0: none) (TS `fbViewCount`).
pub(crate) fn fb_view_count(ctx: &Context, fb: u32) -> u32 {
    ctx.fb_view_count(fb)
}

/// OVR_multiview: a draw into a multiview framebuffer runs once per view, with the view's layer of every attachment
/// as render target and gl_ViewID_OVR = view index (draw header). Statistics, queries and transform feedback see the
/// first view's draw only.
pub(crate) fn draw_per_view(ctx: &mut Context, func: &str, mode: GLenum, opts: DrawOpts, views: u32) -> GlResult<()> {
    let declared = ctx.active_stages().vs.and_then(|p| ctx.with_stage(p, gl_shader::translator::ShaderStage::Vertex, |s| s.num_views)).flatten().unwrap_or(1);
    if i64::from(views) != declared {
        return Err(GlError::invalid_operation(format!("{func}: the program's num_views ({declared}) differs from the framebuffer's views ({views})")));
    }
    let mut r = Ok(());
    for v in 0..views {
        ctx.draw.mv_view = Some(v);
        let o = if v > 0 { DrawOpts { skip_accounting: true, ..opts.clone() } } else { opts.clone() };
        r = ctx.with_mv_view(v, |c| c.draw(func, mode, o));
        if r.is_err() {
            break;
        }
    }
    ctx.draw.mv_view = None;
    r
}

/// A fragment shader writing gl_FragStencilRefARB (WebGPU has no stencil export): the draw runs with reference 0
/// (REPLACE clears the written bits), then once per bit of the write mask with color and depth writes off, reference
/// 0xff and that bit as the write mask, the fragments whose reference has the bit clear discarded. Exact for the
/// stencil function ALWAYS (the reference only selects the REPLACE value); other functions compare the static
/// reference. Depth tests of the bit passes accept the depth the first pass wrote (LESS: LEQUAL); fragment shader side
/// effects repeat per pass.
pub(crate) fn draw_stencil_export(ctx: &mut Context, func: &str, mode: GLenum, opts: DrawOpts) -> GlResult<()> {
    let front = ctx.state.frag.stencil_front;
    let back = ctx.state.frag.stencil_back;
    let depth_mask = ctx.state.depth_mask;
    let depth_func = ctx.state.frag.depth_func;
    let masks: Vec<[bool; 4]> = ctx.state.frag.blend.iter().map(|b| b.color_mask).collect();
    let r = (|| {
        ctx.draw.stencil_export_bit = Some(-1);
        ctx.state.frag.stencil_front = StencilFace { reference: 0, ..front };
        ctx.state.frag.stencil_back = StencilFace { reference: 0, ..back };
        ctx.draw(func, mode, opts.clone())?;
        for b in ctx.state.frag.blend.iter_mut() {
            b.color_mask = [false; 4];
        }
        ctx.state.depth_mask = false;
        ctx.state.frag.depth_func = match depth_func {
            GL_LESS => GL_LEQUAL,
            GL_GREATER => GL_GEQUAL,
            f => f,
        };
        let op = |o: GLenum| if o == GL_REPLACE { GL_REPLACE } else { GL_KEEP };
        let face = |f: StencilFace, bit: u32| StencilFace { reference: 0xff, write_mask: f.write_mask & (1 << bit), fail: op(f.fail), zfail: op(f.zfail), zpass: op(f.zpass), ..f };
        for bit in 0..8u32 {
            if (front.write_mask | back.write_mask) & (1 << bit) == 0 {
                continue;
            }
            ctx.draw.stencil_export_bit = Some(bit as i32);
            ctx.state.frag.stencil_front = face(front, bit);
            ctx.state.frag.stencil_back = face(back, bit);
            ctx.draw(func, mode, DrawOpts { skip_accounting: true, ..opts.clone() })?;
        }
        Ok(())
    })();
    ctx.draw.stencil_export_bit = None;
    ctx.state.frag.stencil_front = front;
    ctx.state.frag.stencil_back = back;
    ctx.state.depth_mask = depth_mask;
    ctx.state.frag.depth_func = depth_func;
    for (i, m) in masks.into_iter().enumerate() {
        ctx.state.frag.blend[i].color_mask = m;
    }
    r
}

/// A draw whose last vertex-processing stage writes gl_Layer and / or gl_ViewportIndex: one draw per layer and per
/// viewport, each keeping only the primitives for it (`gs_filter`).
pub(crate) fn draw_per_layer(ctx: &mut Context, func: &str, mode: GLenum, opts: DrawOpts, layer: bool, viewport: bool) -> GlResult<()> {
    let fb = ctx.framebuffers.draw;
    let layers = if layer { layered_layer_count(ctx, fb, false) } else { 0 };
    let vps = if viewport { 16 } else { 0 };
    let saved = (ctx.state.viewport, ctx.state.scissor, ctx.state.vp.depth_range, ctx.state.enabled(GL_SCISSOR_TEST) == Some(true));
    let mut first = true;
    let r = (|| {
        for l in 0..layers.max(1) {
            for v in 0..vps.max(1) {
                ctx.draw.layer_override = (layers > 0).then_some(l);
                ctx.draw.gs_filter = Some(super::GsFilter { layer: if layers > 0 { l as i32 } else { -1 }, viewport: if vps > 0 { v as i32 } else { -1 } });
                if vps > 0 {
                    ctx.state.vp.scissor_viewport = Some(v as usize);
                    ctx.select_viewport(v as usize);
                }
                ctx.draw(func, mode, if first { opts.clone() } else { DrawOpts { skip_accounting: true, ..opts.clone() } })?;
                first = false;
            }
        }
        Ok(())
    })();
    ctx.draw.layer_override = None;
    ctx.draw.gs_filter = None;
    ctx.state.vp.scissor_viewport = None;
    ctx.state.viewport = saved.0;
    ctx.state.scissor = saved.1;
    ctx.state.vp.depth_range = saved.2;
    ctx.state.set_cap(GL_SCISSOR_TEST, saved.3);
    r
}

/// Number of layers of the layered attachments of a framebuffer (the smallest, or the largest with `max`; 0 if none
/// is layered) (TS `layeredLayerCount`).
pub(crate) fn layered_layer_count(ctx: &Context, fb: u32, max: bool) -> u32 {
    let Some(f) = ctx.framebuffers.get(fb) else { return 0 };
    if fb == 0 {
        return 0;
    }
    let mut n = 0;
    for a in f.color.iter().chain([&f.depth, &f.stencil]) {
        let layers = layered_attachment_layers(ctx, a.as_ref());
        if layers == 0 {
            continue;
        }
        n = if n == 0 { layers } else if max { n.max(layers) } else { n.min(layers) };
    }
    n
}

/// Layers of a layered texture attachment (0 for other attachments) (TS `layeredAttachmentLayers`).
pub(crate) fn layered_attachment_layers(ctx: &Context, a: Option<&Attachment>) -> u32 {
    let Some(a @ Attachment::Texture { layer: None, .. }) = a else { return 0 };
    let t = ctx.share.lock();
    attachment_info(&t, a).filter(|i| i.layered).map_or(0, |i| i.layers)
}
