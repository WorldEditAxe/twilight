//! Raster position (GL 4.6 compatibility 14.7): `glRasterPos*` / `glWindowPos*` (port of `src/gl/compat/raster-pos.ts`
//! and the `legacyParameter` raster pnames of `legacy-textures.ts`).
//!
//! The raster position goes through fixed-function vertex processing on the CPU: modelview and projection, user clip
//! planes, view volume, viewport and depth range, the current color / texture coordinates through the texture
//! matrices. With a vertex shader (or an ARB vertex program) one point is captured on the GPU
//! ([`Context::raster_pos_shader`]); the readback is resolved synchronously (`glRasterPos*` is a blocking command).

use super::select_feedback::{PrimitiveState, RenderModeEvent};
use crate::enums::*;
use crate::ff::math::Mat4;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::vertex::{ff_attrib, FF_MAX_TEXTURE_COORDS};
use crate::{Context, GlError, GlResult};

/// The current raster position state (TS `RasterState`).
#[derive(Clone, Debug, PartialEq)]
pub struct RasterState {
    /// Window coordinates x, y, z and clip w.
    pub pos: [f64; 4],
    pub valid: bool,
    pub color: [f64; 4],
    pub secondary: [f64; 4],
    pub index: f64,
    pub tex: Vec<[f64; 4]>,
    pub distance: f64,
}

impl Default for RasterState {
    fn default() -> Self {
        RasterState {
            pos: [0.0, 0.0, 0.0, 1.0],
            valid: true,
            color: [1.0; 4],
            secondary: [0.0, 0.0, 0.0, 1.0],
            index: 1.0,
            tex: vec![[0.0, 0.0, 0.0, 1.0]],
            distance: 0.0,
        }
    }
}

/// TS `mat4MulVec`: column-major `m` times `v`.
pub(crate) fn mat4_mul_vec(m: &Mat4, v: [f64; 4]) -> [f64; 4] {
    let mut r = [0.0; 4];
    for (i, o) in r.iter_mut().enumerate() {
        *o = m[i] * v[0] + m[4 + i] * v[1] + m[8 + i] * v[2] + m[12 + i] * v[3];
    }
    r
}

pub(crate) fn clamp01(v: f64) -> f64 {
    v.max(0.0).min(1.0)
}

/// `GL_CURRENT_RASTER_*` pnames of the compatibility profile (`None`: not one).
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    if !ctx.is_compat() {
        return None;
    }
    let r = &ctx.compat.raster;
    let fl = |v: &[f64]| Some(Ok(Values::new(&v.iter().map(|&x| Value::Float(x)).collect::<Vec<_>>())));
    match pname {
        GL_CURRENT_RASTER_POSITION => fl(&r.pos),
        GL_CURRENT_RASTER_POSITION_VALID => Some(Ok(Values::new(&[Value::Bool(r.valid)]))),
        // RGBA colours: glGetIntegerv converts them as normalized values (GL 4.6 section 2.2.2), like GL_CURRENT_COLOR.
        GL_CURRENT_RASTER_COLOR => Some(Ok(Values::new(&r.color.map(Value::Normalized)))),
        GL_CURRENT_RASTER_SECONDARY_COLOR => Some(Ok(Values::new(&r.secondary.map(Value::Normalized)))),
        GL_CURRENT_RASTER_INDEX => fl(&[r.index]),
        GL_CURRENT_RASTER_TEXTURE_COORDS => {
            let u = ctx.textures.active;
            fl(&r.tex.get(u).copied().unwrap_or([0.0, 0.0, 0.0, 1.0]))
        }
        GL_CURRENT_RASTER_DISTANCE => fl(&[r.distance]),
        _ => None,
    }
}

impl Context {
    /// The current value of a conventional attribute slot as doubles (TS `ffCurrent`).
    pub(crate) fn raster_current(&self, slot: usize) -> [f64; 4] {
        self.vertex.current.get(slot).map_or([0.0, 0.0, 0.0, 1.0], |c| c.as_doubles())
    }

    /// TS `ffCurrentFogCoord`: the current fog coordinate when `GL_FOG_COORD` is the fog source.
    fn raster_fog_coord(&self) -> Option<f64> {
        (self.compat.ff.fog.coord_src == GL_FOG_COORD).then(|| self.raster_current(ff_attrib::FOG_COORD)[0])
    }

    /// Whether the raster position runs a vertex shader / ARB vertex program (the GPU capture of one point).
    pub(crate) fn raster_pos_shader_wanted(&mut self) -> bool {
        self.core_active_stages().vs.is_some() || self.arb_vertex_program_valid()
    }

    /// TS `rasterPosShader`: the vertex is run as a one-point feedback capture; the raster state is set from its
    /// outputs once they are read back (blocking).
    fn raster_pos_shader(&mut self, x: f64, y: f64, z: f64, w: f64) -> GlResult<()> {
        let saved_mode = self.compat.select.mode;
        let saved_events = std::mem::take(&mut self.compat.select.events);
        let st = self.primitive_state();
        self.compat.select.mode = GL_FEEDBACK;
        let mut r = self.begin_cmd(GL_POINTS);
        if r.is_ok() {
            self.emit_vertex(Some([x, y, z, w]));
            r = self.end_cmd();
        }
        let resolved = if r.is_ok() { self.resolve_render_mode_draws("glRasterPos") } else { Ok(()) };
        let events = std::mem::replace(&mut self.compat.select.events, saved_events);
        self.compat.select.mode = saved_mode;
        r?;
        resolved?;
        let ev = events.into_iter().find(|e| matches!(e, RenderModeEvent::Draw { .. }));
        let Some(RenderModeEvent::Draw { mode, state, verts }) = ev else { return Ok(()) };
        // Selection: the raster position is a hit like a point.
        if saved_mode == GL_SELECT {
            self.compat.select.events.push(RenderModeEvent::Draw { mode, state, verts: verts.clone() });
        }
        let index = self.raster_current(ff_attrib::COLOR_INDEX)[0];
        let Some(v) = verts.first() else {
            self.compat.raster.valid = false;
            return Ok(());
        };
        let c = v.clip;
        let valid = self.raster_clip_valid(c);
        self.compat.raster.valid = valid;
        if !valid {
            return Ok(());
        }
        let win = self.raster_window(c, &st);
        let tex = if v.tex_all.is_empty() { vec![v.tex] } else { v.tex_all.clone() };
        let r = &mut self.compat.raster;
        r.pos = [win[0], win[1], win[2], c[3]];
        r.color = v.color;
        r.secondary = v.secondary.unwrap_or([0.0, 0.0, 0.0, 1.0]);
        r.index = index;
        r.tex = tex;
        r.distance = v.fog.unwrap_or(0.0);
        Ok(())
    }

    /// The rasterization state relevant to selection / feedback at this moment (TS `primitiveState`).
    pub(crate) fn primitive_state(&self) -> PrimitiveState {
        PrimitiveState {
            viewport: self.state.viewport.map(f64::from),
            depth_range: self.state.vp.depth_range.map(f64::from),
            zero_to_one: self.state.raster.clip_depth_mode == GL_ZERO_TO_ONE,
            cull: self.state.enabled(GL_CULL_FACE) == Some(true),
            cull_face: self.state.raster.cull_face,
            front_face: self.state.raster.front_face,
            modes: self.polygon_modes(),
            line_reset: true,
        }
    }

    /// Clip coordinates to window coordinates with the viewport and depth range of `st` (TS `clipToWindow`).
    pub(crate) fn clip_to_window(clip: [f64; 4], st: &PrimitiveState) -> [f64; 3] {
        let [vx, vy, vw, vh] = st.viewport;
        let [n, f] = st.depth_range;
        let w = clip[3];
        let (nx, ny, nz) = (clip[0] / w, clip[1] / w, clip[2] / w);
        [
            vx + (nx + 1.0) * vw / 2.0,
            vy + (ny + 1.0) * vh / 2.0,
            if st.zero_to_one { n + (f - n) * nz } else { n + (f - n) * (nz + 1.0) / 2.0 },
        ]
    }

    /// Whether a raster position's clip coordinates are inside the view volume; with `GL_DEPTH_CLAMP` the near and
    /// far planes do not clip (TS `rasterClipValid`).
    fn raster_clip_valid(&self, c: [f64; 4]) -> bool {
        let z_in = self.state.enabled(GL_DEPTH_CLAMP) == Some(true) || c[2].abs() <= c[3];
        c[3] != 0.0 && c[0].abs() <= c[3] && c[1].abs() <= c[3] && z_in
    }

    /// Window coordinates of a raster position; with `GL_DEPTH_CLAMP` its depth is clamped to the depth range.
    fn raster_window(&self, c: [f64; 4], st: &PrimitiveState) -> [f64; 3] {
        let mut win = Self::clip_to_window(c, st);
        if self.state.enabled(GL_DEPTH_CLAMP) == Some(true) {
            let [n, f] = st.depth_range;
            win[2] = n.max(f).min(n.min(f).max(win[2]));
        }
        win
    }

    /// Latches the current color, secondary color, color index and the given texture coordinates.
    fn raster_latch_current(&mut self, tex: Vec<[f64; 4]>, distance: f64) {
        let color = self.raster_current(ff_attrib::COLOR);
        let secondary = self.raster_current(ff_attrib::SECONDARY_COLOR);
        let index = self.raster_current(ff_attrib::COLOR_INDEX)[0];
        let r = &mut self.compat.raster;
        r.color = color;
        r.secondary = secondary;
        r.index = index;
        r.tex = tex;
        r.distance = distance;
    }

    /// `glRasterPos*`: the object coordinates transformed as a vertex (TS `rasterPos`).
    pub fn raster_pos(&mut self, x: f64, y: f64, z: f64, w: f64) -> GlResult<()> {
        self.compat_only("glRasterPos")?;
        // GL 4.6 compatibility section 9.4.4: RasterPos with an incomplete draw framebuffer (both paths; the raster
        // position is left unchanged).
        let fb = self.framebuffers.draw;
        if fb != 0 && self.framebuffer_status_mut(fb) != GL_FRAMEBUFFER_COMPLETE {
            return Err(GlError::invalid_framebuffer_operation("glRasterPos: draw framebuffer incomplete"));
        }
        if self.raster_pos_shader_wanted() {
            return self.raster_pos_shader(x, y, z, w);
        }
        let eye = mat4_mul_vec(self.compat.ff.modelview.top(), [x, y, z, w]);
        let clip = mat4_mul_vec(self.compat.ff.projection.top(), eye);
        let mut valid = self.raster_clip_valid(clip);
        for p in self.ff_clip_planes() {
            if p[0] * eye[0] + p[1] * eye[1] + p[2] * eye[2] + p[3] * eye[3] < 0.0 {
                valid = false;
            }
        }
        let st = self.primitive_state();
        if self.compat.select.mode == GL_SELECT && valid {
            let win = Self::clip_to_window(clip, &st);
            self.compat.select.events.push(RenderModeEvent::Hit { z: win[2] });
        }
        self.compat.raster.valid = valid;
        if !valid {
            return Ok(());
        }
        let win = self.raster_window(clip, &st);
        self.compat.raster.pos = [win[0], win[1], win[2], clip[3]];
        let tex = (0..FF_MAX_TEXTURE_COORDS)
            .map(|u| mat4_mul_vec(self.compat.ff.tex_units[u].matrix.top(), self.raster_current(ff_attrib::TEXCOORD0 + u)))
            .collect();
        let distance = self.raster_fog_coord().unwrap_or_else(|| (eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]).sqrt());
        self.raster_latch_current(tex, distance);
        Ok(())
    }

    /// `glWindowPos*`: window coordinates directly (GL 4.6 compatibility 14.7.1; TS `windowPos`).
    pub fn window_pos(&mut self, x: f64, y: f64, z: f64) -> GlResult<()> {
        self.window_pos_w("glWindowPos", x, y, z, 1.0)
    }

    /// `glWindowPos4*MESA` (MESA_window_pos): the window position with an explicit clip `w` for the raster position.
    pub fn window_pos_w(&mut self, cmd: &str, x: f64, y: f64, z: f64, w: f64) -> GlResult<()> {
        self.compat_only(cmd)?;
        let [n, f] = self.state.vp.depth_range.map(f64::from);
        self.compat.raster.pos = [x, y, n + clamp01(z) * (f - n), w];
        self.compat.raster.valid = true;
        let tex = (0..FF_MAX_TEXTURE_COORDS).map(|u| self.raster_current(ff_attrib::TEXCOORD0 + u)).collect();
        let distance = self.raster_fog_coord().unwrap_or(0.0);
        self.raster_latch_current(tex, distance);
        Ok(())
    }

    /// The feedback vertex of the current raster position (DRAW_PIXEL / COPY_PIXEL / BITMAP tokens; TS
    /// `feedbackRasterVertex`), for the pixel rectangle commands.
    #[allow(dead_code)]
    pub(crate) fn feedback_raster_vertex(&self) -> Vec<f64> {
        let r = &self.compat.raster;
        self.feedback_vertex_values(r.pos, r.color, r.tex.first().copied().unwrap_or([0.0, 0.0, 0.0, 1.0]))
    }

    /// The raster state for an attribute stack entry (`GL_CURRENT_BIT`).
    pub(crate) fn save_raster_attrib(&self) -> RasterState {
        self.compat.raster.clone()
    }

    /// Counterpart of [`Context::save_raster_attrib`].
    pub(crate) fn restore_raster_attrib(&mut self, r: RasterState) {
        self.compat.raster = r;
    }
}

#[cfg(test)]
mod tests {
    use crate::context::test_context_with;
    use crate::enums::*;
    use crate::{Context, ContextAttribs, Profile};

    fn compat() -> Context {
        test_context_with(|a: &mut ContextAttribs| a.profile = Profile::Compatibility).0
    }

    #[test]
    fn raster_pos_with_an_incomplete_draw_framebuffer_fails_and_keeps_the_position() {
        let mut c = compat();
        let before = c.compat.raster.clone();
        let f = c.gen_framebuffers(1).unwrap()[0];
        c.bind_framebuffer(GL_DRAW_FRAMEBUFFER, f).unwrap();
        assert_eq!(c.raster_pos(1.0, 2.0, 0.0, 1.0).unwrap_err().code, GL_INVALID_FRAMEBUFFER_OPERATION);
        assert_eq!(c.compat.raster, before);
    }
}
