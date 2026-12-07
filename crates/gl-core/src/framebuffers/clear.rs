//! `glClear`, `glClearBuffer*` and `glClearNamedFramebuffer*` (port of `src/gl/framebuffers/clear.ts`).
//!
//! A buffer cleared completely (clear rectangle = whole attachment, write mask fully on) becomes the load op of
//! a render pass, which the command stream merges into an undrawn pass of the same targets. Partial clears
//! (scissor, write masks) and clears the load op cannot express draw a fullscreen quad in the pass
//! (`Context::clear_in_pass`). The pass always lists every target of the framebuffer (the others loaded), so that
//! the draws that follow continue it.
//!
//! Layered attachments are cleared layer by layer; attachments of different sizes (a pass has one size) are
//! cleared in one pass per size. Emulated multisample attachments (one array layer per sample) are cleared sample
//! by sample, so that every sample layer holds the value.

use gpu::{ColorAttachment, Command, DepthStencilAttachment, LoadOp, RenderPassDesc};

use super::targets::DrawTargets;
use crate::enums::*;
use crate::formats::{ComponentKind, FormatInfo};
use crate::passes::{ClearTargets, ClearValues};
use crate::types::{GLbitfield, GLenum};
use crate::{Context, GlError, GlResult};

/// A color clear value in the type of the target it clears.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum ClearColor {
    Float([f32; 4]),
    Int([i32; 4]),
    Uint([u32; 4]),
}

impl ClearColor {
    /// The value converted for a target of `kind` (integer targets truncate, unsigned ones clamp at 0).
    fn for_kind(kind: ComponentKind, v: [f64; 4]) -> ClearColor {
        match kind {
            ComponentKind::Sint => ClearColor::Int(v.map(|x| x as i32)),
            ComponentKind::Uint => ClearColor::Uint(v.map(|x| x as u32)),
            _ => ClearColor::Float(v.map(|x| x as f32)),
        }
    }

    /// The color of a plain `glClear` for a target of format `info`. GL leaves a float clear color on an integer buffer
    /// undefined; like Mesa the color is converted as the channel's normalized fixed-point value (an 8-bit signed channel
    /// clears 1.0 to 127, an 8-bit unsigned one to 255, 32-bit ones to the integer limit). Other targets take the value as
    /// it is.
    fn for_glclear(info: &FormatInfo, v: [f64; 4]) -> ClearColor {
        let bits = super::renderbuffers::component_sizes(info, false);
        let norm = |x: f64, b: u32, signed: bool| -> f64 {
            let b = if b == 0 { 32 } else { b.min(32) };
            if signed {
                x.clamp(-1.0, 1.0) * (2f64.powi(b as i32 - 1) - 1.0)
            } else {
                x.clamp(0.0, 1.0) * (2f64.powi(b as i32) - 1.0)
            }
        };
        match info.kind {
            ComponentKind::Sint => ClearColor::Int(std::array::from_fn(|i| norm(v[i], bits[i], true).round() as i32)),
            ComponentKind::Uint => ClearColor::Uint(std::array::from_fn(|i| norm(v[i], bits[i], false).round() as u32)),
            kind => ClearColor::for_kind(kind, v),
        }
    }

    /// The value of `glClearColorIiEXT` / `Iui` (32-bit patterns) for a target of `kind`; float targets take `float`.
    fn from_bits(kind: ComponentKind, bits: [u32; 4], float: [f64; 4]) -> ClearColor {
        match kind {
            ComponentKind::Sint => ClearColor::Int(bits.map(|x| x as i32)),
            ComponentKind::Uint => ClearColor::Uint(bits),
            _ => ClearColor::Float(float.map(|x| x as f32)),
        }
    }

    fn load(&self) -> [f64; 4] {
        match *self {
            ClearColor::Float(v) => v.map(f64::from),
            ClearColor::Int(v) => v.map(f64::from),
            ClearColor::Uint(v) => v.map(f64::from),
        }
    }

    /// `(float values, integer bit patterns)` for the clear quad.
    fn quad(&self) -> ([f32; 4], [u32; 4]) {
        match *self {
            ClearColor::Float(v) => (v, [0; 4]),
            ClearColor::Int(v) => ([0.0; 4], v.map(|x| x as u32)),
            ClearColor::Uint(v) => ([0.0; 4], v),
        }
    }

    fn with_alpha_one(self) -> ClearColor {
        match self {
            ClearColor::Float(mut v) => {
                v[3] = 1.0;
                ClearColor::Float(v)
            }
            ClearColor::Int(mut v) => {
                v[3] = 1;
                ClearColor::Int(v)
            }
            ClearColor::Uint(mut v) => {
                v[3] = 1;
                ClearColor::Uint(v)
            }
        }
    }
}

/// What to clear: color values by draw buffer index, depth, stencil.
#[derive(Clone, Debug, Default)]
pub(crate) struct ClearOps {
    pub color: Vec<(usize, ClearColor)>,
    pub depth: Option<f32>,
    pub stencil: Option<u32>,
}

/// How one buffer is cleared.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum How {
    /// The whole buffer: a load op.
    Load,
    /// Part of the buffer or some of its channels: a quad.
    Quad,
}

struct ColorItem {
    idx: usize,
    value: ClearColor,
    mask: u8,
    how: How,
}

impl Context {
    fn rasterizer_discard(&self) -> bool {
        self.state.enabled(GL_RASTERIZER_DISCARD) == Some(true)
    }

    /// Runs `ops_for` on the targets of framebuffer `fb` (once per layer of layered attachments) and clears them.
    /// A multiview framebuffer (OVR_multiview) is cleared once per view (`multiview.rs`).
    fn clear_framebuffer(&mut self, fb: u32, ops_for: impl Fn(&Context, &DrawTargets) -> ClearOps, cmd: &str) -> GlResult<()> {
        let views = self.fb_view_count(fb);
        if views == 0 || self.framebuffers.mv_view.is_some() {
            return self.clear_framebuffer_view(fb, ops_for, cmd);
        }
        let mut result = Ok(());
        for v in 0..views {
            self.framebuffers.mv_view = Some(v);
            result = self.clear_framebuffer_view(fb, &ops_for, cmd);
            if result.is_err() {
                break;
            }
        }
        self.framebuffers.mv_view = None;
        result
    }

    fn clear_framebuffer_view(&mut self, fb: u32, ops_for: impl Fn(&Context, &DrawTargets) -> ClearOps, cmd: &str) -> GlResult<()> {
        let t = self.fb_targets_for_clear(fb, None, 0).map_err(|e| GlError { message: format!("{cmd}: {}", e.message).into(), ..e })?;
        for s in 0..t.ms_emu.max(1) {
            let ts = if s == 0 { t.clone() } else { self.fb_targets_for_clear(fb, None, s)? };
            match ts.layers {
                None => {
                    let ops = ops_for(self, &ts);
                    self.clear_targets(&ts, &ops);
                }
                Some(n) => {
                    for l in 0..n {
                        let tl = self.fb_targets_for_clear(fb, Some(l), s)?;
                        let ops = ops_for(self, &tl);
                        self.clear_targets(&tl, &ops);
                    }
                }
            }
            // A default framebuffer draw buffer naming several buffers (GL_FRONT_AND_BACK, GL_LEFT, stereo GL_BACK ...):
            // the other buffers get the same clear (without depth / stencil, which the first one took). Emulated
            // samples: of every sample.
            for k in 1..t.split {
                let tk = self.fb_targets_split(fb, None, s, k)?;
                let ops = ops_for(self, &tk);
                self.clear_targets(&tk, &ops);
            }
        }
        Ok(())
    }

    /// `glClear` of the draw framebuffer.
    pub fn clear(&mut self, mask: GLbitfield) -> GlResult<()> {
        // Compatibility: the accumulation buffer bit and selection / feedback mode (`compat/accum.rs`).
        let Some(mask) = self.compat_clear_hook(mask)? else { return Ok(()) };
        const ALL: GLbitfield = GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT;
        if mask & !ALL != 0 {
            return Err(GlError::invalid_value("glClear: invalid mask bits"));
        }
        if self.rasterizer_discard() || self.blackhole() {
            return Ok(());
        }
        let fb = self.framebuffers.draw;
        self.clear_framebuffer(
            fb,
            |ctx, t| {
                let s = &ctx.state;
                let int_color = s.frag.clear_color_int;
                let mut ops = ClearOps::default();
                if mask & GL_COLOR_BUFFER_BIT != 0 {
                    let c = s.clear_color.map(f64::from);
                    for (i, ct) in t.colors.iter().enumerate() {
                        let Some(ct) = ct else { continue };
                        // Integer buffers: GL leaves glClear undefined; like other drivers the clear color is
                        // converted to integers.
                        ops.color.push((i, match int_color {
                            Some(v) => ClearColor::from_bits(ct.info.kind, v.bits(), c),
                            None => ClearColor::for_glclear(&ct.info, c),
                        }));
                    }
                }
                if let Some(d) = t.depth {
                    if mask & GL_DEPTH_BUFFER_BIT != 0 && d.depth {
                        ops.depth = Some(s.clear_depth.clamp(0.0, 1.0) as f32);
                    }
                    if mask & GL_STENCIL_BUFFER_BIT != 0 && d.stencil {
                        ops.stencil = Some((s.clear_stencil as u32) & 0xFF);
                    }
                }
                ops
            },
            "glClear",
        )
    }

    /// The common part of `glClearBuffer{f,i,ui}v`: `kind` is 0 (fv), 1 (iv), 2 (uiv). `value` has 4 values for
    /// `GL_COLOR`, 1 for depth / stencil (missing values read as 0).
    fn clear_fb_buffer(&mut self, fb: u32, buffer: GLenum, drawbuffer: i32, kind: u8, value: [f64; 4], cmd: &str) -> GlResult<()> {
        let allowed: &[GLenum] = match kind {
            0 => &[GL_COLOR, GL_DEPTH],
            1 => &[GL_COLOR, GL_STENCIL],
            _ => &[GL_COLOR],
        };
        // INTEL_blackhole_render: clears do nothing (not even validation).
        if self.blackhole() {
            return Ok(());
        }
        if !allowed.contains(&buffer) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid buffer")));
        }
        let max = self.max_color_attachments() as i32;
        if if buffer == GL_COLOR { drawbuffer < 0 || drawbuffer >= max } else { drawbuffer != 0 } {
            return Err(GlError::invalid_value(format!("{cmd}: invalid draw buffer")));
        }
        if self.rasterizer_discard() {
            return Ok(());
        }
        self.clear_framebuffer(
            fb,
            |_, t| {
                let mut ops = ClearOps::default();
                match buffer {
                    GL_COLOR => {
                        if let Some(Some(ct)) = t.colors.get(drawbuffer as usize) {
                            ops.color.push((drawbuffer as usize, ClearColor::for_kind(ct.info.kind, value)));
                        }
                    }
                    GL_DEPTH => {
                        if t.depth.is_some_and(|d| d.depth) {
                            ops.depth = Some(value[0].clamp(0.0, 1.0) as f32);
                        }
                    }
                    _ => {
                        if t.depth.is_some_and(|d| d.stencil) {
                            ops.stencil = Some((value[0] as i64 as u32) & 0xFF);
                        }
                    }
                }
                ops
            },
            cmd,
        )
    }

    fn pad4<T: Copy + Into<f64>>(v: &[T]) -> [f64; 4] {
        std::array::from_fn(|i| v.get(i).map_or(0.0, |&x| x.into()))
    }

    /// `glClearBufferfv` on the draw framebuffer.
    pub fn clear_bufferfv(&mut self, buffer: GLenum, drawbuffer: i32, value: &[f32]) -> GlResult<()> {
        self.clear_fb_buffer(self.framebuffers.draw, buffer, drawbuffer, 0, Self::pad4(value), "glClearBufferfv")
    }

    /// `glClearBufferiv` on the draw framebuffer.
    pub fn clear_bufferiv(&mut self, buffer: GLenum, drawbuffer: i32, value: &[i32]) -> GlResult<()> {
        self.clear_fb_buffer(self.framebuffers.draw, buffer, drawbuffer, 1, Self::pad4(value), "glClearBufferiv")
    }

    /// `glClearBufferuiv` on the draw framebuffer.
    pub fn clear_bufferuiv(&mut self, buffer: GLenum, drawbuffer: i32, value: &[u32]) -> GlResult<()> {
        self.clear_fb_buffer(self.framebuffers.draw, buffer, drawbuffer, 2, Self::pad4(value), "glClearBufferuiv")
    }

    /// `glClearBufferfi` on the draw framebuffer.
    pub fn clear_bufferfi(&mut self, buffer: GLenum, drawbuffer: i32, depth: f32, stencil: i32) -> GlResult<()> {
        self.clear_buffer_depth_stencil(self.framebuffers.draw, buffer, drawbuffer, depth, stencil, "glClearBufferfi")
    }

    fn clear_buffer_depth_stencil(&mut self, fb: u32, buffer: GLenum, drawbuffer: i32, depth: f32, stencil: i32, cmd: &str) -> GlResult<()> {
        if buffer != GL_DEPTH_STENCIL {
            return Err(GlError::invalid_enum(format!("{cmd}: buffer must be GL_DEPTH_STENCIL")));
        }
        if drawbuffer != 0 {
            return Err(GlError::invalid_value(format!("{cmd}: drawbuffer must be 0")));
        }
        if self.rasterizer_discard() || self.blackhole() {
            return Ok(());
        }
        self.clear_framebuffer(
            fb,
            |_, t| ClearOps {
                color: Vec::new(),
                depth: t.depth.filter(|d| d.depth).map(|_| depth.clamp(0.0, 1.0)),
                stencil: t.depth.filter(|d| d.stencil).map(|_| (stencil as u32) & 0xFF),
            },
            cmd,
        )
    }

    /// `glClearNamedFramebufferfv`.
    pub fn clear_named_framebufferfv(&mut self, framebuffer: u32, buffer: GLenum, drawbuffer: i32, value: &[f32]) -> GlResult<()> {
        let cmd = "glClearNamedFramebufferfv";
        let fb = self.fb_of_name(framebuffer, cmd)?;
        self.clear_fb_buffer(fb, buffer, drawbuffer, 0, Self::pad4(value), cmd)
    }

    /// `glClearNamedFramebufferiv`.
    pub fn clear_named_framebufferiv(&mut self, framebuffer: u32, buffer: GLenum, drawbuffer: i32, value: &[i32]) -> GlResult<()> {
        let cmd = "glClearNamedFramebufferiv";
        let fb = self.fb_of_name(framebuffer, cmd)?;
        self.clear_fb_buffer(fb, buffer, drawbuffer, 1, Self::pad4(value), cmd)
    }

    /// `glClearNamedFramebufferuiv`.
    pub fn clear_named_framebufferuiv(&mut self, framebuffer: u32, buffer: GLenum, drawbuffer: i32, value: &[u32]) -> GlResult<()> {
        let cmd = "glClearNamedFramebufferuiv";
        let fb = self.fb_of_name(framebuffer, cmd)?;
        self.clear_fb_buffer(fb, buffer, drawbuffer, 2, Self::pad4(value), cmd)
    }

    /// `glClearNamedFramebufferfi`.
    pub fn clear_named_framebufferfi(&mut self, framebuffer: u32, buffer: GLenum, drawbuffer: i32, depth: f32, stencil: i32) -> GlResult<()> {
        let cmd = "glClearNamedFramebufferfi";
        let fb = self.fb_of_name(framebuffer, cmd)?;
        self.clear_buffer_depth_stencil(fb, buffer, drawbuffer, depth, stencil, cmd)
    }

    /// Clears `ops` on the render targets `t` (one layer): the scissor box, the write masks and the load-op /
    /// quad split are applied here.
    pub(crate) fn clear_targets(&mut self, t: &DrawTargets, ops: &ClearOps) {
        // (A clear predicated by conditional rendering arms the stream's gate: disarmed when it is done.)
        self.with_gate_scope(|c| c.clear_targets_scoped(t, ops))
    }

    fn clear_targets_scoped(&mut self, t: &DrawTargets, ops: &ClearOps) {
        if self.clear_tiled(t, ops) {
            return;
        }
        // (More color attachments than a pass of the device holds: a pass for each group of them.)
        if let Some(groups) = crate::draw::redirect::color_target_groups(self, t) {
            for (n, group) in groups.iter().enumerate() {
                let mut part = t.clone();
                for (i, c) in part.colors.iter_mut().enumerate() {
                    if !group.contains(&i) {
                        *c = None;
                    }
                }
                part.key = format!("{}|g{n}", t.key);
                if n > 0 {
                    part.depth = None;
                }
                self.clear_targets(&part, ops);
            }
            return;
        }
        // Clears are rendering commands that conditional rendering discards (GL 4.6 section 10.9).
        if self.conditional_render_discards() {
            return;
        }
        // Predicated on the GPU: cleared by draws (a load op cannot be predicated).
        let gated = self.stream.gate_armed().is_some();
        let s = &self.state;
        let scissor_on = s.enabled(GL_SCISSOR_TEST) == Some(true);
        let scissor = s.scissor.map(i64::from);
        let blend = s.frag.blend;
        let depth_on = s.depth_mask;
        // The front stencil write mask applies to clears (GL 4.6 section 17.4.3).
        let smask = (s.frag.stencil_front.write_mask & 0xFF) as u8;
        // The clear rectangle: the scissor box when enabled, clipped to the framebuffer.
        let (fw, fh) = (i64::from(t.width), i64::from(t.height));
        let [mut x0, mut y0, mut x1, mut y1] = [0, 0, fw, fh];
        if scissor_on {
            let [sx, sy, sw, sh] = scissor;
            (x0, y0, x1, y1) = (sx.max(0), sy.max(0), (sx + sw).min(fw), (sy + sh).min(fh));
        }
        // GL_QCOM_tiled_rendering: the clears of a tile are restricted to it.
        if let Some([tx, ty, tw, th]) = self.legacy_hints.tile() {
            let (tx, ty) = (i64::from(tx), i64::from(ty));
            (x0, y0, x1, y1) = (x0.max(tx), y0.max(ty), x1.min(tx + i64::from(tw)), y1.min(ty + i64::from(th)));
        }
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let covers = (x0, y0, x1, y1) == (0, 0, fw, fh);

        // Plan the colors.
        let mut colors: Vec<ColorItem> = Vec::new();
        for &(idx, value) in &ops.color {
            let Some(Some(ct)) = t.colors.get(idx) else { continue };
            let need = if ct.no_alpha { 7 } else { 15 };
            // Each draw buffer's own color mask (glColorMaski).
            let color_bits = blend.get(idx).map_or(0, |b| b.write_bits() as u8);
            let mask = color_bits & need;
            if mask == 0 {
                continue;
            }
            let mut value = if ct.no_alpha { value.with_alpha_one() } else { value };
            let mut force_quad = gated;
            // Normalized formats stored as floats: the clear color is clamped to the format's range.
            if let ClearColor::Float(v) = &mut value {
                if matches!(ct.info.kind, ComponentKind::Unorm | ComponentKind::Snorm) && ct.format.as_str().ends_with("float") {
                    let lo = if ct.info.kind == ComponentKind::Snorm { -1.0 } else { 0.0 };
                    *v = v.map(|x| x.clamp(lo, 1.0));
                }
                // (Unsigned float formats held in floats, multisampled R11F_G11F_B10F and RGB9_E5: no negative values; the alpha they lack is 1.)
                if matches!(ct.info.internal, crate::enums::GL_R11F_G11F_B10F | crate::enums::GL_RGB9_E5) {
                    *v = [v[0].max(0.0), v[1].max(0.0), v[2].max(0.0), 1.0];
                }
            }
            // Dawn clamps rgb10a2uint clear values to 8 bits: those are drawn instead.
            if let (gpu::TextureFormat::Rgb10a2Uint, ClearColor::Uint(v)) = (ct.format, &mut value) {
                *v = [v[0].min(1023), v[1].min(1023), v[2].min(1023), v[3].min(3)];
                force_quad = true;
            }
            let how = if covers && mask == need && !force_quad && (ct.width, ct.height) == (t.width, t.height) { How::Load } else { How::Quad };
            colors.push(ColorItem { idx, value, mask, how });
        }
        let depth = t.depth.and_then(|d| ops.depth.filter(|_| depth_on && d.depth).map(|v| (d, v)));
        let stencil = t.depth.and_then(|d| ops.stencil.filter(|_| smask != 0 && d.stencil).map(|v| (d, v)));
        if colors.is_empty() && depth.is_none() && stencil.is_none() {
            return;
        }

        // One pass per attachment size.
        let mut sizes: Vec<(u32, u32)> = colors.iter().filter_map(|c| t.colors[c.idx].map(|ct| (ct.width, ct.height))).collect();
        sizes.extend(depth.iter().map(|(d, _)| (d.width, d.height)));
        sizes.extend(stencil.iter().map(|(d, _)| (d.width, d.height)));
        sizes.sort_unstable();
        sizes.dedup();
        for size in sizes {
            let items: Vec<&ColorItem> = colors.iter().filter(|c| t.colors[c.idx].is_some_and(|ct| (ct.width, ct.height) == size)).collect();
            let full_size = covers && size == (t.width, t.height) && !gated;
            let in_group = |d: &super::DepthTarget| (d.width, d.height) == size;
            let depth_here = depth.filter(|(d, _)| in_group(d));
            let stencil_here = stencil.filter(|(d, _)| in_group(d));
            let depth_how = if full_size { How::Load } else { How::Quad };
            let stencil_how = if full_size && smask == 0xFF { How::Load } else { How::Quad };

            // The pass: every target of this size, loaded unless cleared by its load op.
            let color_att: Vec<Option<ColorAttachment>> = t
                .colors
                .iter()
                .enumerate()
                .map(|(i, ct)| {
                    let ct = ct.filter(|ct| (ct.width, ct.height) == size)?;
                    let load = items.iter().find(|c| c.idx == i && c.how == How::Load).map_or(LoadOp::Load, |c| LoadOp::Clear(c.value.load()));
                    Some(ColorAttachment { view: ct.view, resolve_target: ct.resolve, depth_slice: ct.depth_slice, load, store: true })
                })
                .collect();
            let depth_att = t.depth.filter(|d| in_group(d)).map(|d| {
                let dop = depth_here.filter(|_| depth_how == How::Load).map(|(_, v)| LoadOp::Clear(v));
                let sop = stencil_here.filter(|_| stencil_how == How::Load).map(|(_, v)| LoadOp::Clear(v));
                DepthStencilAttachment::new(d.view, d.format, dop, sop)
            });
            // Stand-ins (GL_RGB9_E5): their contents are copied in before the pass and out after it.
            let mut epilogue = None;
            if !t.proxies.is_empty() {
                self.end_pass();
                self.sync_proxies_in(&t.proxies, t.width, t.height);
                epilogue = Some(self.proxy_copies(&t.proxies, t.width, t.height, true));
            }
            self.stream.begin_render_pass(RenderPassDesc { color: color_att, depth_stencil: depth_att, occlusion_query_set: None });
            if let Some(e) = epilogue {
                self.stream.set_pass_epilogue(e);
            }

            let quad_colors: Vec<&&ColorItem> = items.iter().filter(|c| c.how == How::Quad).collect();
            let quad_depth = depth_here.filter(|_| depth_how == How::Quad).map(|(_, v)| v);
            let quad_stencil = stencil_here.filter(|_| stencil_how == How::Quad).map(|(_, v)| v);
            if quad_colors.is_empty() && quad_depth.is_none() && quad_stencil.is_none() {
                continue;
            }
            self.stream.pass_command(Command::SetViewport { x: 0.0, y: 0.0, width: size.0 as f32, height: size.1 as f32, min_depth: 0.0, max_depth: 1.0 });
            self.stream.pass_command(Command::SetScissorRect {
                x: x0 as u32,
                y: y0 as u32,
                width: (x1 - x0) as u32,
                height: (y1 - y0) as u32,
            });
            // Color slots by distinct value: a quad writes one value to all its slots.
            let mut groups: Vec<(ClearColor, Vec<&ColorItem>)> = Vec::new();
            for c in quad_colors {
                match groups.iter_mut().find(|(v, _)| *v == c.value) {
                    Some((_, g)) => g.push(c),
                    None => groups.push((c.value, vec![c])),
                }
            }
            if groups.is_empty() {
                groups.push((ClearColor::Float([0.0; 4]), Vec::new()));
            }
            let depth_format = t.depth.filter(|d| in_group(d)).map(|d| d.format);
            let samples = t.samples;
            for (n, (value, group)) in groups.into_iter().enumerate() {
                let slots = (0..t.colors.len())
                    .map(|i| {
                        let ct = t.colors[i].filter(|ct| (ct.width, ct.height) == size)?;
                        let mask = group.iter().find(|c| c.idx == i).map_or(0, |c| c.mask);
                        Some((ct.format, mask))
                    })
                    .collect();
                let (color, icolor) = value.quad();
                self.clear_in_pass(
                    &ClearTargets { colors: slots, depth_format, stencil_write_mask: u32::from(smask), samples },
                    &ClearValues { color, icolor, depth: if n == 0 { quad_depth } else { None }, stencil: if n == 0 { quad_stencil } else { None } },
                );
            }
        }
    }
}
