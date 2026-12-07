//! Per-fragment operation state: clear values, write masks, depth / stencil functions, blending, logic op, sample
//! coverage and masks. Port of `src/gl/state/fragment-ops.ts` (initial values from `src/gl/context-base.ts`).

use super::MAX_DRAW_BUFFERS;
use crate::enums::*;
use crate::mappings::{is_advanced_blend_equation, is_blend_equation, is_blend_factor, is_compare_func, is_logic_op, is_stencil_op};
use crate::types::*;
use crate::{Context, GlError, GlResult};

/// The blend state and color mask of one draw buffer (TS `BlendTarget`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct BlendTarget {
    pub enabled: bool,
    pub src_rgb: GLenum,
    pub dst_rgb: GLenum,
    pub src_alpha: GLenum,
    pub dst_alpha: GLenum,
    pub eq_rgb: GLenum,
    pub eq_alpha: GLenum,
    pub color_mask: [bool; 4],
}

impl Default for BlendTarget {
    fn default() -> Self {
        BlendTarget {
            enabled: false,
            src_rgb: GL_ONE,
            dst_rgb: GL_ZERO,
            src_alpha: GL_ONE,
            dst_alpha: GL_ZERO,
            eq_rgb: GL_FUNC_ADD,
            eq_alpha: GL_FUNC_ADD,
            color_mask: [true; 4],
        }
    }
}

impl BlendTarget {
    /// The color mask as `GPUColorWrite` bits (red 1, green 2, blue 4, alpha 8).
    pub fn write_bits(&self) -> u32 {
        self.color_mask.iter().enumerate().fold(0, |m, (i, &on)| m | (u32::from(on) << i))
    }
}

/// The stencil state of one face (TS `StencilFace`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct StencilFace {
    pub func: GLenum,
    pub reference: i32,
    pub value_mask: u32,
    pub write_mask: u32,
    pub fail: GLenum,
    pub zfail: GLenum,
    pub zpass: GLenum,
}

impl Default for StencilFace {
    fn default() -> Self {
        StencilFace { func: GL_ALWAYS, reference: 0, value_mask: !0, write_mask: !0, fail: GL_KEEP, zfail: GL_KEEP, zpass: GL_KEEP }
    }
}

/// EXT_texture_integer: an integer clear color (glClearColorIiEXT / IuiEXT).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ClearColorInt {
    Sint([i32; 4]),
    Uint([u32; 4]),
}

impl ClearColorInt {
    /// The 32-bit patterns (integer draw buffers of either kind take the wrapped value, as in the TS).
    pub(crate) fn bits(self) -> [u32; 4] {
        match self {
            ClearColorInt::Sint(v) => v.map(|x| x as u32),
            ClearColorInt::Uint(v) => v,
        }
    }
}

/// Fragment-operation state of a context.
#[derive(Clone, Debug)]
pub(crate) struct FragmentOps {
    pub depth_func: GLenum,
    /// One per draw buffer (`MAX_DRAW_BUFFERS`).
    pub blend: [BlendTarget; MAX_DRAW_BUFFERS],
    pub blend_color: [f32; 4],
    pub stencil_front: StencilFace,
    pub stencil_back: StencilFace,
    /// GL_SAMPLE_COVERAGE_VALUE (clamped to [0, 1]) and _INVERT.
    pub sample_coverage: (f32, bool),
    pub sample_mask: u32,
    pub min_sample_shading: f32,
    pub logic_op: GLenum,
    /// `GL_BLEND_OVERLAP_NV` (NV_blend_equation_advanced): the overlap mode of the advanced blend equations.
    pub blend_overlap: GLenum,
    /// `GL_BLEND_PREMULTIPLIED_SRC_NV` (NV_blend_equation_advanced): whether the source color is premultiplied.
    pub blend_premultiplied: bool,
    pub clear_color_int: Option<ClearColorInt>,
    /// OpenGL ES 3.2 / EXT_primitive_bounding_box: the bounding box hint (recorded only).
    pub primitive_bounding_box: [f32; 8],
    /// NV_alpha_to_coverage_dither_control: GL_ALPHA_TO_COVERAGE_DITHER_MODE_NV.
    pub a2c_dither_mode: GLenum,
    /// EXT_stencil_two_side: GL_ACTIVE_STENCIL_FACE_EXT (GL_FRONT or GL_BACK), the face glStencilFunc / glStencilOp /
    /// glStencilMask set while GL_STENCIL_TEST_TWO_SIDE_EXT is enabled.
    pub active_stencil_face: GLenum,
}

impl Default for FragmentOps {
    fn default() -> Self {
        FragmentOps {
            depth_func: GL_LESS,
            blend: [BlendTarget::default(); MAX_DRAW_BUFFERS],
            blend_color: [0.0; 4],
            stencil_front: StencilFace::default(),
            stencil_back: StencilFace::default(),
            sample_coverage: (1.0, false),
            sample_mask: !0,
            min_sample_shading: 0.0,
            logic_op: GL_COPY,
            blend_overlap: GL_UNCORRELATED_NV,
            blend_premultiplied: true,
            clear_color_int: None,
            primitive_bounding_box: [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            a2c_dither_mode: GL_ALPHA_TO_COVERAGE_DITHER_DEFAULT_NV,
            active_stencil_face: GL_FRONT,
        }
    }
}

fn clamp01(v: f32) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(0.0, 1.0)
    }
}

impl Context {
    pub fn clear_color(&mut self, r: f32, g: f32, b: f32, a: f32) {
        self.state.clear_color = [r, g, b, a];
        self.state.frag.clear_color_int = None;
    }

    /// `glClearColorIiEXT`.
    pub fn clear_color_ii(&mut self, r: i32, g: i32, b: i32, a: i32) {
        self.state.frag.clear_color_int = Some(ClearColorInt::Sint([r, g, b, a]));
        self.state.clear_color = [r as f32, g as f32, b as f32, a as f32];
    }

    /// `glClearColorIuiEXT`.
    pub fn clear_color_iui(&mut self, r: u32, g: u32, b: u32, a: u32) {
        self.state.frag.clear_color_int = Some(ClearColorInt::Uint([r, g, b, a]));
        self.state.clear_color = [r as f32, g as f32, b as f32, a as f32];
    }

    /// `glClearDepth`: the value is clamped to [0, 1].
    pub fn clear_depth(&mut self, d: f64) {
        self.state.clear_depth = if d.is_nan() { 0.0 } else { d.clamp(0.0, 1.0) };
    }

    pub fn clear_stencil(&mut self, s: GLint) {
        self.state.clear_stencil = s;
    }

    /// `glColorMask`: every draw buffer.
    pub fn color_mask(&mut self, r: bool, g: bool, b: bool, a: bool) {
        for t in &mut self.state.frag.blend {
            t.color_mask = [r, g, b, a];
        }
    }

    /// `glColorMaski`.
    pub fn color_mask_indexed(&mut self, index: GLuint, r: bool, g: bool, b: bool, a: bool) -> GlResult<()> {
        let t = self.state.frag.blend.get_mut(index as usize).ok_or_else(|| GlError::invalid_value("glColorMaski: invalid index"))?;
        t.color_mask = [r, g, b, a];
        Ok(())
    }

    pub fn depth_mask(&mut self, m: bool) {
        self.state.depth_mask = m;
    }

    pub fn depth_func(&mut self, func: GLenum) -> GlResult<()> {
        if !is_compare_func(func) {
            return Err(GlError::invalid_enum("glDepthFunc: invalid function"));
        }
        self.state.frag.depth_func = func;
        Ok(())
    }

    pub fn blend_color(&mut self, r: f32, g: f32, b: f32, a: f32) {
        self.state.frag.blend_color = [r, g, b, a];
    }

    /// `glBlendEquation`. KHR_blend_equation_advanced: the advanced equations apply to RGB and alpha alike.
    pub fn blend_equation(&mut self, mode: GLenum) -> GlResult<()> {
        if is_advanced_blend_equation(mode) {
            for t in &mut self.state.frag.blend {
                t.eq_rgb = mode;
                t.eq_alpha = mode;
            }
            return Ok(());
        }
        self.blend_equation_separate(mode, mode)
    }

    pub fn blend_equation_separate(&mut self, rgb: GLenum, alpha: GLenum) -> GlResult<()> {
        if !is_blend_equation(rgb) || !is_blend_equation(alpha) {
            return Err(GlError::invalid_enum("glBlendEquation: invalid mode"));
        }
        for t in &mut self.state.frag.blend {
            t.eq_rgb = rgb;
            t.eq_alpha = alpha;
        }
        Ok(())
    }

    /// `glBlendEquationi`.
    pub fn blend_equation_indexed(&mut self, buf: GLuint, mode: GLenum) -> GlResult<()> {
        if is_advanced_blend_equation(mode) {
            let t = self.state.frag.blend.get_mut(buf as usize).ok_or_else(|| GlError::invalid_value("glBlendEquationi: invalid buffer"))?;
            t.eq_rgb = mode;
            t.eq_alpha = mode;
            return Ok(());
        }
        self.blend_equation_separate_indexed(buf, mode, mode)
    }

    /// `glBlendEquationSeparatei`.
    pub fn blend_equation_separate_indexed(&mut self, buf: GLuint, rgb: GLenum, alpha: GLenum) -> GlResult<()> {
        let t = self.state.frag.blend.get_mut(buf as usize).ok_or_else(|| GlError::invalid_value("glBlendEquationi: invalid buffer"))?;
        if !is_blend_equation(rgb) || !is_blend_equation(alpha) {
            return Err(GlError::invalid_enum("glBlendEquationi: invalid mode"));
        }
        t.eq_rgb = rgb;
        t.eq_alpha = alpha;
        Ok(())
    }

    pub fn blend_func(&mut self, s: GLenum, d: GLenum) -> GlResult<()> {
        self.blend_func_separate(s, d, s, d)
    }

    pub fn blend_func_separate(&mut self, src_rgb: GLenum, dst_rgb: GLenum, src_alpha: GLenum, dst_alpha: GLenum) -> GlResult<()> {
        if ![src_rgb, dst_rgb, src_alpha, dst_alpha].into_iter().all(is_blend_factor) {
            return Err(GlError::invalid_enum("glBlendFunc: invalid factor"));
        }
        for t in &mut self.state.frag.blend {
            (t.src_rgb, t.dst_rgb, t.src_alpha, t.dst_alpha) = (src_rgb, dst_rgb, src_alpha, dst_alpha);
        }
        Ok(())
    }

    /// `glBlendFunci`.
    pub fn blend_func_indexed(&mut self, buf: GLuint, s: GLenum, d: GLenum) -> GlResult<()> {
        self.blend_func_separate_indexed(buf, s, d, s, d)
    }

    /// `glBlendFuncSeparatei`.
    pub fn blend_func_separate_indexed(&mut self, buf: GLuint, src_rgb: GLenum, dst_rgb: GLenum, src_alpha: GLenum, dst_alpha: GLenum) -> GlResult<()> {
        let t = self.state.frag.blend.get_mut(buf as usize).ok_or_else(|| GlError::invalid_value("glBlendFunci: invalid buffer"))?;
        if ![src_rgb, dst_rgb, src_alpha, dst_alpha].into_iter().all(is_blend_factor) {
            return Err(GlError::invalid_enum("glBlendFunci: invalid factor"));
        }
        (t.src_rgb, t.dst_rgb, t.src_alpha, t.dst_alpha) = (src_rgb, dst_rgb, src_alpha, dst_alpha);
        Ok(())
    }

    /// The stencil faces `face` names (TS `faces`): INVALID_ENUM for anything but FRONT, BACK, FRONT_AND_BACK.
    pub(crate) fn stencil_faces(&mut self, face: GLenum) -> GlResult<Vec<&mut StencilFace>> {
        let f = &mut self.state.frag;
        Ok(match face {
            GL_FRONT => vec![&mut f.stencil_front],
            GL_BACK => vec![&mut f.stencil_back],
            GL_FRONT_AND_BACK => vec![&mut f.stencil_front, &mut f.stencil_back],
            _ => return Err(GlError::invalid_enum("invalid stencil face")),
        })
    }

    /// The face the non-separate stencil commands set: both, or with EXT_stencil_two_side enabled the active one.
    fn plain_stencil_face(&self) -> GLenum {
        if self.state.enabled(GL_STENCIL_TEST_TWO_SIDE_EXT) == Some(true) {
            self.state.frag.active_stencil_face
        } else {
            GL_FRONT_AND_BACK
        }
    }

    /// `glActiveStencilFaceEXT`.
    pub fn active_stencil_face(&mut self, face: GLenum) -> GlResult<()> {
        if face != GL_FRONT && face != GL_BACK {
            return Err(GlError::invalid_enum("glActiveStencilFaceEXT: face must be GL_FRONT or GL_BACK"));
        }
        self.state.frag.active_stencil_face = face;
        Ok(())
    }

    pub fn stencil_func(&mut self, func: GLenum, reference: GLint, mask: GLuint) -> GlResult<()> {
        let face = self.plain_stencil_face();
        self.stencil_func_separate(face, func, reference, mask)
    }

    pub fn stencil_func_separate(&mut self, face: GLenum, func: GLenum, reference: GLint, mask: GLuint) -> GlResult<()> {
        if !is_compare_func(func) {
            return Err(GlError::invalid_enum("glStencilFunc: invalid function"));
        }
        for f in self.stencil_faces(face)? {
            (f.func, f.reference, f.value_mask) = (func, reference, mask);
        }
        Ok(())
    }

    pub fn stencil_mask(&mut self, mask: GLuint) {
        let face = self.plain_stencil_face();
        let f = &mut self.state.frag;
        if face != GL_BACK {
            f.stencil_front.write_mask = mask;
        }
        if face != GL_FRONT {
            f.stencil_back.write_mask = mask;
        }
    }

    pub fn stencil_mask_separate(&mut self, face: GLenum, mask: GLuint) -> GlResult<()> {
        for f in self.stencil_faces(face)? {
            f.write_mask = mask;
        }
        Ok(())
    }

    pub fn stencil_op(&mut self, fail: GLenum, zfail: GLenum, zpass: GLenum) -> GlResult<()> {
        let face = self.plain_stencil_face();
        self.stencil_op_separate(face, fail, zfail, zpass)
    }

    pub fn stencil_op_separate(&mut self, face: GLenum, fail: GLenum, zfail: GLenum, zpass: GLenum) -> GlResult<()> {
        if ![fail, zfail, zpass].into_iter().all(is_stencil_op) {
            return Err(GlError::invalid_enum("glStencilOp: invalid operation"));
        }
        for f in self.stencil_faces(face)? {
            (f.fail, f.zfail, f.zpass) = (fail, zfail, zpass);
        }
        Ok(())
    }

    pub fn sample_coverage(&mut self, value: f32, invert: bool) {
        self.state.frag.sample_coverage = (clamp01(value), invert);
    }

    pub fn sample_mask_indexed(&mut self, mask_number: GLuint, mask: GLuint) -> GlResult<()> {
        if mask_number != 0 {
            return Err(GlError::invalid_value("glSampleMaski: invalid mask number"));
        }
        self.state.frag.sample_mask = mask;
        Ok(())
    }

    pub fn min_sample_shading(&mut self, value: f32) {
        self.state.frag.min_sample_shading = clamp01(value);
    }

    pub fn logic_op(&mut self, opcode: GLenum) -> GlResult<()> {
        if !is_logic_op(opcode) {
            return Err(GlError::invalid_enum("glLogicOp: invalid opcode"));
        }
        self.state.frag.logic_op = opcode;
        Ok(())
    }

    /// `glPrimitiveBoundingBox` (+ EXT / OES / ARB).
    #[allow(clippy::too_many_arguments)]
    pub fn primitive_bounding_box(&mut self, v: [f32; 8]) {
        self.state.frag.primitive_bounding_box = v;
    }

    /// `glAlphaToCoverageDitherControlNV`.
    pub fn alpha_to_coverage_dither_control(&mut self, mode: GLenum) -> GlResult<()> {
        if !matches!(mode, GL_ALPHA_TO_COVERAGE_DITHER_DEFAULT_NV | GL_ALPHA_TO_COVERAGE_DITHER_ENABLE_NV | GL_ALPHA_TO_COVERAGE_DITHER_DISABLE_NV) {
            return Err(GlError::invalid_enum("glAlphaToCoverageDitherControlNV: invalid mode"));
        }
        self.state.frag.a2c_dither_mode = mode;
        Ok(())
    }

    /// `glBlendBarrier(KHR)`, `glFramebufferFetchBarrierEXT`: draws already blend / fetch against the destination as of
    /// the draw (blend-advanced.ts, fb-fetch.ts), so there is no work.
    pub fn blend_barrier(&mut self) {}
}
