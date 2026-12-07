//! Accumulation buffer (GL 4.6 compatibility 17.4.5): `glAccum`, `glClearAccum`, `GL_ACCUM_CLEAR_VALUE`,
//! `GL_ACCUM_*_BITS` and the `glClear` accumulation bit (port of `src/gl/compat/accum.ts`).
//!
//! Two RGBA32F internal textures, ping-ponged, with an internal framebuffer each; every operation is a full-screen
//! internal draw (`ACCUM` / `LOAD` / `ADD` / `MULT` / the clear write the other texture of the pair, `RETURN`
//! writes the draw framebuffer through the scissor test and the color masks).

use super::internal_draw::{InternalDrawExtra, PIXEL_VS};
use crate::enums::*;
use crate::framebuffers::read_pixels::Buffer;
use crate::framebuffers::{Attachment, Framebuffer};
use crate::query::{Value, Values};
use crate::textures::MAX_TEXTURE_UNITS;
use crate::types::{GLbitfield, GLenum};
use crate::{Context, GlError, GlResult};

/// The first name of the internal accumulation framebuffers.
const ACCUM_FB_BASE: u32 = 0xC800_0000;

/// The accumulation buffer's state.
#[derive(Clone, Debug)]
pub struct AccumState {
    /// `glClearAccum` (each component clamped to [-1, 1]).
    pub clear: [f64; 4],
    buf: Option<AccumBuf>,
}

/// The two ping-ponged textures (TS `AccumState`).
#[derive(Clone, Debug)]
struct AccumBuf {
    width: u32,
    height: u32,
    /// Internal texture names.
    tex: [u32; 2],
    /// Internal framebuffer names (color attachment 0 = the texture).
    fb: [u32; 2],
    cur: usize,
}

impl Default for AccumState {
    fn default() -> Self {
        AccumState { clear: [0.0; 4], buf: None }
    }
}

/// The accumulation operations of the shader (TS `accumPass` ops).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Op {
    Accum = 0,
    Load = 1,
    Add = 2,
    Mult = 3,
    Return = 4,
    Clear = 5,
}

/// Accumulation buffer operations (TS `ACCUM_FS`).
const ACCUM_FS: &str = r#"#version 460 core
uniform sampler2D uAcc;
uniform sampler2D uSrc;
uniform ivec4 uOp;
uniform vec4 uValue;
uniform vec4 uScissor;
layout(location = 0) out vec4 oColor[8];
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 acc = texelFetch(uAcc, p, 0);
  bool inside = uOp.y == 0 || (gl_FragCoord.x >= uScissor.x && gl_FragCoord.y >= uScissor.y && gl_FragCoord.x < uScissor.z && gl_FragCoord.y < uScissor.w);
  vec4 r = acc;
  if (inside) {
    if (uOp.x == 0) r = acc + uValue.x * texelFetch(uSrc, p, 0);
    else if (uOp.x == 1) r = uValue.x * texelFetch(uSrc, p, 0);
    else if (uOp.x == 2) r = acc + uValue.x;
    else if (uOp.x == 3) r = acc * uValue.x;
    else if (uOp.x == 4) r = clamp(uValue.x * acc, 0.0, 1.0);
    else r = uValue;
  }
  for (int k = 0; k < 8; k++) oColor[k] = r;
}"#;

/// `glGet*` of the accumulation buffer state (`None`: not one).
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    if !ctx.is_compat() {
        return None;
    }
    match pname {
        GL_ACCUM_RED_BITS | GL_ACCUM_GREEN_BITS | GL_ACCUM_BLUE_BITS | GL_ACCUM_ALPHA_BITS => {
            Some(Ok(Values::new(&[Value::Int(i64::from(ctx.accum_bits()))])))
        }
        GL_ACCUM_CLEAR_VALUE => {
            let c = ctx.compat.accum.clear;
            // (An RGBA colour: glGetIntegerv converts it as a normalized value, GL 4.6 section 2.2.2.)
            Some(Ok(Values::new(&c.map(Value::Normalized))))
        }
        _ => None,
    }
}

impl Context {
    /// Bits per accumulation buffer component of the default framebuffer (TS `accumBits`); 0 without one.
    pub(crate) fn accum_bits(&self) -> u32 {
        if self.is_compat() && self.framebuffers.draw == 0 {
            self.attribs.accum_bits
        } else {
            0
        }
    }

    /// `glClearAccum`.
    pub fn clear_accum(&mut self, r: f32, g: f32, b: f32, a: f32) -> GlResult<()> {
        self.compat_only("glClearAccum")?;
        self.compat.accum.clear = [r, g, b, a].map(|v| f64::from(v).clamp(-1.0, 1.0));
        Ok(())
    }

    /// The accumulation buffer part of `glClear` (TS `glClear` override of `context-legacy.ts`). Returns the mask
    /// left for the regular clear, or `None` when the command is done.
    pub(crate) fn compat_clear_hook(&mut self, mut mask: GLbitfield) -> GlResult<Option<GLbitfield>> {
        if !self.is_compat() {
            return Ok(Some(mask));
        }
        const ALL: GLbitfield = GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT | GL_ACCUM_BUFFER_BIT;
        if mask & GL_ACCUM_BUFFER_BIT != 0 {
            if mask & !ALL != 0 {
                return Err(GlError::invalid_value("glClear: invalid mask"));
            }
            if self.accum_bits() != 0 && self.compat.select.mode == GL_RENDER && self.state.enabled(GL_RASTERIZER_DISCARD) != Some(true) {
                let v = self.compat.accum.clear.map(|c| c as f32);
                self.accum_pass(Op::Clear, v, None)?;
            }
            mask &= !GL_ACCUM_BUFFER_BIT;
        }
        if self.compat.select.mode != GL_RENDER {
            // Selection / feedback: nothing is drawn.
            if mask & !(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT) != 0 {
                return Err(GlError::invalid_value("glClear: invalid mask"));
            }
            return Ok(None);
        }
        Ok(Some(mask))
    }

    /// `glAccum`.
    pub fn accum(&mut self, op: GLenum, value: f32) -> GlResult<()> {
        let f = "glAccum";
        self.compat_only(f)?;
        if !matches!(op, GL_ACCUM | GL_LOAD | GL_RETURN | GL_MULT | GL_ADD) {
            return Err(GlError::invalid_enum(format!("{f}: invalid operation")));
        }
        if self.accum_bits() == 0 {
            return Err(GlError::invalid_operation(format!("{f}: no accumulation buffer")));
        }
        // GL 4.6 compatibility 17.4.5: INVALID_OPERATION when the draw and read framebuffer bindings differ, for every
        // operation (the draw binding is the default framebuffer here: `accum_bits` is 0 otherwise).
        if self.framebuffers.read != self.framebuffers.draw {
            return Err(GlError::invalid_operation(format!("{f}: the draw and read framebuffer bindings differ")));
        }
        if self.compat.select.mode != GL_RENDER {
            return Ok(());
        }
        // A rendering command (GL 4.6 section 2.4): discarded by conditional rendering, leaving the accumulation
        // buffer unchanged.
        // (Decided on the CPU: the accumulation buffer's ping-pong pair is tracked here.)
        if self.queries.conditional.is_some() && !self.conditional_pass() {
            return Ok(());
        }
        let v = [value; 4];
        match op {
            GL_ACCUM | GL_LOAD => {
                let (w, h) = self.accum_size()?;
                let src = self.read_region_texture(f, Buffer::Color, 0, 0, w, h)?;
                let r = self.accum_pass(if op == GL_ACCUM { Op::Accum } else { Op::Load }, v, Some(src));
                self.release_internal_texture(src);
                r
            }
            GL_ADD => self.accum_pass(Op::Add, v, None),
            GL_MULT => self.accum_pass(Op::Mult, v, None),
            _ => self.accum_pass(Op::Return, v, None),
        }
    }

    /// The size of the default framebuffer (the accumulation buffer's size).
    fn accum_size(&mut self) -> GlResult<(u32, u32)> {
        let t = self.fb_targets(0, None)?;
        Ok((t.width.max(1), t.height.max(1)))
    }

    /// The accumulation buffer textures (two, ping-ponged), (re)created at the default framebuffer size (TS
    /// `accumBuffer`).
    fn accum_buffer(&mut self) -> GlResult<AccumBuf> {
        let (w, h) = self.accum_size()?;
        if let Some(b) = &self.compat.accum.buf {
            if b.width == w && b.height == h {
                return Ok(b.clone());
            }
        }
        if let Some(old) = self.compat.accum.buf.take() {
            for t in old.tex {
                self.release_internal_texture(t);
            }
            for f in old.fb {
                self.framebuffers.objects.remove(f);
            }
        }
        let tex = [self.internal_texture(w, h)?, self.internal_texture(w, h)?];
        let mut fb = [0u32; 2];
        for i in 0..2 {
            let name = ACCUM_FB_BASE + i as u32;
            let mut f = Framebuffer::new(name);
            f.color[0] = Some(Attachment::Texture { name: tex[i], level: 0, layer: Some(0), views: 0, msaa: 0 });
            self.framebuffers.objects.reserve(name);
            self.framebuffers.objects.insert(name, f);
            fb[i] = name;
        }
        let b = AccumBuf { width: w, height: h, tex, fb, cur: 0 };
        self.compat.accum.buf = Some(b.clone());
        Ok(b)
    }

    /// One accumulation pass (TS `accumPass`). `src`: the internal texture holding the framebuffer's RGBA groups
    /// for `ACCUM` / `LOAD`.
    fn accum_pass(&mut self, op: Op, value: [f32; 4], src: Option<u32>) -> GlResult<()> {
        // A pass discarded by conditional rendering must not flip the ping-pong pair below (the draw itself is
        // discarded, so the other texture is not written).
        // (Decided on the CPU: the accumulation buffer's ping-pong pair is tracked here.)
        if self.queries.conditional.is_some() && !self.conditional_pass() {
            return Ok(());
        }
        let a = self.accum_buffer()?;
        let samplers = [("uAcc", MAX_TEXTURE_UNITS as i32 - 1), ("uSrc", MAX_TEXTURE_UNITS as i32 - 2)];
        let p = self.internal_program("accum", PIXEL_VS, ACCUM_FS, &samplers).map_err(GlError::invalid_operation)?;
        let sc = (self.state.enabled(GL_SCISSOR_TEST) == Some(true)).then(|| self.state.scissor);
        let scissor: [f32; 4] = match sc {
            Some(s) => [s[0] as f32, s[1] as f32, (s[0] + s[2]) as f32, (s[1] + s[3]) as f32],
            None => [0.0, 0.0, a.width as f32, a.height as f32],
        };
        let cur = a.tex[a.cur];
        let textures = [cur, src.unwrap_or(cur)];
        let std_disable = [GL_BLEND, GL_DEPTH_TEST, GL_STENCIL_TEST, GL_COLOR_LOGIC_OP, GL_SAMPLE_ALPHA_TO_COVERAGE, GL_SAMPLE_COVERAGE, GL_SAMPLE_MASK];
        if op == Op::Return {
            // RETURN: only the scissor test, the color masks and dithering apply.
            let extra = InternalDrawExtra { disable: &std_disable, draw_framebuffer: None };
            return self.with_internal_draw(p, &textures, &extra, |ctx, fw, fh| {
                ctx.set_internal_uniform_i(p, "uOp", &[4, 0, 0, 0]);
                ctx.set_internal_uniform_f(p, "uValue", &value);
                ctx.set_internal_uniform_f(p, "uScissor", &scissor);
                ctx.draw_rect("glAccum", p, 0.0, 0.0, f64::from(fw), f64::from(fh), fw, fh)
            });
        }
        // The other operations write the other texture of the pair (outside the scissor: copied unchanged).
        let next = 1 - a.cur;
        let saved_masks: Vec<[bool; 4]> = self.state.frag.blend.iter().map(|b| b.color_mask).collect();
        for b in &mut self.state.frag.blend {
            b.color_mask = [true; 4];
        }
        let mut disable: Vec<GLenum> = std_disable.to_vec();
        disable.extend([GL_SCISSOR_TEST, GL_FRAMEBUFFER_SRGB, GL_RASTERIZER_DISCARD]);
        let extra = InternalDrawExtra { disable: &disable, draw_framebuffer: Some(a.fb[next]) };
        let r = self.with_internal_draw(p, &textures, &extra, |ctx, fw, fh| {
            ctx.set_internal_uniform_i(p, "uOp", &[op as i32, i32::from(sc.is_some()), 0, 0]);
            ctx.set_internal_uniform_f(p, "uValue", &value);
            ctx.set_internal_uniform_f(p, "uScissor", &scissor);
            ctx.draw_rect("glAccum", p, 0.0, 0.0, f64::from(fw), f64::from(fh), fw, fh)
        });
        for (b, m) in self.state.frag.blend.iter_mut().zip(saved_masks) {
            b.color_mask = m;
        }
        r?;
        if let Some(b) = self.compat.accum.buf.as_mut() {
            b.cur = next;
        }
        Ok(())
    }

    /// The accumulation clear value for an attribute stack entry (`GL_ACCUM_BUFFER_BIT`).
    pub(crate) fn save_accum_attrib(&self) -> [f64; 4] {
        self.compat.accum.clear
    }

    /// Counterpart of [`Context::save_accum_attrib`].
    pub(crate) fn restore_accum_attrib(&mut self, c: [f64; 4]) {
        self.compat.accum.clear = c;
    }
}
