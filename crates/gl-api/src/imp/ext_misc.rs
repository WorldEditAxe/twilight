//! Extension commands that are thin spellings of, or small layers over, commands the engine has: EXT_stencil_two_side,
//! ATI_separate_stencil, EXT_multisample / SGIS_multisample, EXT_compiled_vertex_array, NVX_conditional_render,
//! OES_single_precision, NV_internalformat_sample_query, NV_framebuffer_multisample_coverage and the marker / buffer-hint
//! commands that have nothing to do on this engine (APPLE_flush_buffer_range, MESA_resize_buffers, GREMEDY_frame_terminator).

use std::slice;

use gl_core::enums::*;
use gl_core::types::*;
use gl_core::{Context, GlError, GlResult};

fn done(ctx: &mut Context, r: GlResult<()>) {
    ctx.record(r);
}

// -- stencil

/// `glActiveStencilFaceEXT` (EXT_stencil_two_side).
pub fn glActiveStencilFaceEXT(ctx: &mut Context, face: GLenum) {
    let r = ctx.active_stencil_face(face);
    done(ctx, r);
}

/// `glStencilFuncSeparateATI` (ATI_separate_stencil): the front and back functions with one reference and mask.
pub fn glStencilFuncSeparateATI(ctx: &mut Context, front_func: GLenum, back_func: GLenum, r: GLint, mask: GLuint) {
    let a = ctx.stencil_func_separate(GL_FRONT, front_func, r, mask);
    let b = ctx.stencil_func_separate(GL_BACK, back_func, r, mask);
    done(ctx, a.and(b));
}

// -- multisample

/// The sample patterns of EXT_multisample / SGIS_multisample (`GL_1PASS_EXT` .. `GL_4PASS_3_EXT`).
fn sample_pattern(ctx: &mut Context, pattern: GLenum, cmd: &str) {
    if !(0x80A1..=0x80A7).contains(&pattern) {
        ctx.error(GlError::invalid_enum(format!("{cmd}: invalid sample pattern 0x{pattern:X}")));
    }
    // (A hint: the engine's samples are fixed.)
}

/// `glSampleMaskEXT` (EXT_multisample): `GL_SAMPLE_MASK_EXT` is `GL_SAMPLE_COVERAGE`.
pub fn glSampleMaskEXT(ctx: &mut Context, value: GLclampf, invert: GLboolean) {
    ctx.sample_coverage(value, invert != 0);
}

/// `glSamplePatternEXT`.
pub fn glSamplePatternEXT(ctx: &mut Context, pattern: GLenum) {
    sample_pattern(ctx, pattern, "glSamplePatternEXT");
}

/// `glSampleMaskSGIS` (SGIS_multisample).
pub fn glSampleMaskSGIS(ctx: &mut Context, value: GLclampf, invert: GLboolean) {
    ctx.sample_coverage(value, invert != 0);
}

/// `glSamplePatternSGIS`.
pub fn glSamplePatternSGIS(ctx: &mut Context, pattern: GLenum) {
    sample_pattern(ctx, pattern, "glSamplePatternSGIS");
}

// -- vertex arrays, conditional rendering

/// `glLockArraysEXT` (EXT_compiled_vertex_array): a hint that the arrays do not change; every draw reads them anyway.
pub fn glLockArraysEXT(ctx: &mut Context, first: GLint, count: GLsizei) {
    if first < 0 || count < 0 {
        ctx.error(GlError::invalid_value("glLockArraysEXT: negative first or count"));
    }
}

/// `glUnlockArraysEXT`.
pub fn glUnlockArraysEXT(_ctx: &mut Context) {}

/// `glBeginConditionalRenderNVX` (NVX_conditional_render): `glBeginConditionalRender` with `GL_QUERY_WAIT`.
pub fn glBeginConditionalRenderNVX(ctx: &mut Context, id: GLuint) {
    let r = ctx.begin_conditional_render(id, GL_QUERY_WAIT);
    ctx.record(r);
}

// -- single precision matrices and clip planes (OES_single_precision)

/// `glClipPlanefOES`.
///
/// # Safety
/// `equation` is null or points to 4 values.
pub unsafe fn glClipPlanefOES(ctx: &mut Context, plane: GLenum, equation: *const GLfloat) {
    if equation.is_null() {
        return;
    }
    // SAFETY: non-null, 4 values by the contract.
    let e = unsafe { slice::from_raw_parts(equation, 4) };
    let d = [f64::from(e[0]), f64::from(e[1]), f64::from(e[2]), f64::from(e[3])];
    // SAFETY: `d` has 4 values.
    unsafe { super::glClipPlane(ctx, plane, d.as_ptr()) }
}

/// `glGetClipPlanefOES`.
///
/// # Safety
/// `equation` is null or points to room for 4 values.
pub unsafe fn glGetClipPlanefOES(ctx: &mut Context, plane: GLenum, equation: *mut GLfloat) {
    if equation.is_null() {
        return;
    }
    let mut d = [0.0f64; 4];
    // SAFETY: `d` has room for 4 values.
    unsafe { super::glGetClipPlane(ctx, plane, d.as_mut_ptr()) };
    // SAFETY: non-null, room for 4 values by the contract.
    let out = unsafe { slice::from_raw_parts_mut(equation, 4) };
    for (o, v) in out.iter_mut().zip(d) {
        *o = v as GLfloat;
    }
}

/// `glFrustumfOES`.
pub fn glFrustumfOES(ctx: &mut Context, l: GLfloat, r: GLfloat, b: GLfloat, t: GLfloat, n: GLfloat, f: GLfloat) {
    super::glFrustum(ctx, f64::from(l), f64::from(r), f64::from(b), f64::from(t), f64::from(n), f64::from(f));
}

/// `glOrthofOES`.
pub fn glOrthofOES(ctx: &mut Context, l: GLfloat, r: GLfloat, b: GLfloat, t: GLfloat, n: GLfloat, f: GLfloat) {
    super::glOrtho(ctx, f64::from(l), f64::from(r), f64::from(b), f64::from(t), f64::from(n), f64::from(f));
}

// -- renderbuffers and internal format queries

/// `glRenderbufferStorageMultisampleCoverageNV` (NV_framebuffer_multisample_coverage): the coverage samples are the
/// renderbuffer's samples, the color samples its storage (as AMD_framebuffer_multisample_advanced).
pub fn glRenderbufferStorageMultisampleCoverageNV(
    ctx: &mut Context, target: GLenum, coverage_samples: GLsizei, color_samples: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei,
) {
    let r = ctx.renderbuffer_storage_coverage(target, coverage_samples, color_samples, internalformat, width, height);
    done(ctx, r);
}

/// `glGetInternalformatSampleivNV` (NV_internalformat_sample_query): `GL_MULTISAMPLES_NV` / `GL_SUPERSAMPLES_NV` /
/// `GL_CONFORMANT_NV` of a sample count of an internal format (the engine has no coverage reduction: the multisample
/// count is the sample count, the supersample count 0, and a supported count is conformant).
///
/// # Safety
/// `params` is null or points to room for `count` values.
pub unsafe fn glGetInternalformatSampleivNV(
    ctx: &mut Context, target: GLenum, internalformat: GLenum, samples: GLsizei, pname: GLenum, count: GLsizei, params: *mut GLint,
) {
    if count < 0 {
        return ctx.error(GlError::invalid_value("glGetInternalformatSampleivNV: count < 0"));
    }
    if !matches!(pname, 0x9371 | 0x9372 | 0x9374) {
        return ctx.error(GlError::invalid_enum("glGetInternalformatSampleivNV: invalid pname"));
    }
    if samples < 0 {
        return ctx.error(GlError::invalid_value("glGetInternalformatSampleivNV: negative sample count"));
    }
    let supported = match ctx.get_internalformat(target, internalformat, GL_SAMPLES) {
        Ok(v) => {
            let mut s = vec![0i32; v.len()];
            v.write_i32(&mut s);
            s.contains(&samples)
        }
        Err(e) => return ctx.error(e),
    };
    let value = match pname {
        0x9371 if supported => samples,
        0x9374 if supported => 1,
        _ => 0,
    };
    if !params.is_null() && count > 0 {
        // SAFETY: non-null, room for `count` values by the contract.
        unsafe { *params = value };
    }
}

// -- commands without work for this engine

/// `glBufferParameteriAPPLE` (APPLE_flush_buffer_range): `GL_BUFFER_SERIALIZED_MODIFY_APPLE` / `GL_BUFFER_FLUSHING_UNMAP_APPLE`
/// only select how drivers synchronize mappings; unmapping always flushes here.
pub fn glBufferParameteriAPPLE(ctx: &mut Context, target: GLenum, pname: GLenum, _param: GLint) {
    if !matches!(pname, 0x8A12 | 0x8A13) {
        return ctx.error(GlError::invalid_enum("glBufferParameteriAPPLE: invalid pname"));
    }
    if !matches!(target, GL_ARRAY_BUFFER | GL_ELEMENT_ARRAY_BUFFER | GL_PIXEL_PACK_BUFFER | GL_PIXEL_UNPACK_BUFFER | GL_COPY_READ_BUFFER | GL_COPY_WRITE_BUFFER | GL_UNIFORM_BUFFER | GL_TRANSFORM_FEEDBACK_BUFFER | GL_TEXTURE_BUFFER | GL_SHADER_STORAGE_BUFFER | GL_ATOMIC_COUNTER_BUFFER | GL_DRAW_INDIRECT_BUFFER | GL_DISPATCH_INDIRECT_BUFFER | GL_QUERY_BUFFER | GL_PARAMETER_BUFFER)
    {
        ctx.error(GlError::invalid_enum("glBufferParameteriAPPLE: invalid target"));
    }
}

/// `glResizeBuffersMESA`: the buffers follow the surface size already.
pub fn glResizeBuffersMESA(_ctx: &mut Context) {}

/// `glFrameTerminatorGREMEDY` (a frame boundary marker for debuggers).
pub fn glFrameTerminatorGREMEDY(_ctx: &mut Context) {}
