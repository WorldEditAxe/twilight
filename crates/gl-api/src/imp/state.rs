//! Capabilities, viewports / scissors / depth ranges, clear values, write masks, blending, stencil, rasterization
//! state, pixel store and hints (gl-core `state` and its submodules).

use std::slice;


use gl_core::enums::GL_POINT_DISTANCE_ATTENUATION;
use gl_core::types::*;
use gl_core::{Context, GlResult};

fn done(ctx: &mut Context, r: GlResult<()>) {
    ctx.record(r);
}

/// Reads `n` values at `p` (null: none).
///
/// # Safety
/// `p` is null or points to `n` readable values.
unsafe fn read<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if p.is_null() || n == 0 {
        &[]
    } else {
        // SAFETY: the caller guarantees `n` values.
        unsafe { slice::from_raw_parts(p, n) }
    }
}

// -- capabilities

/// `glEnable`.
pub fn glEnable(ctx: &mut Context, cap: GLenum) {
    let r = ctx.enable(cap);
    done(ctx, r);
}

/// `glDisable`.
pub fn glDisable(ctx: &mut Context, cap: GLenum) {
    let r = ctx.disable(cap);
    done(ctx, r);
}

/// `glIsEnabled`.
pub fn glIsEnabled(ctx: &mut Context, cap: GLenum) -> GLboolean {
    match ctx.is_enabled(cap) {
        Ok(b) => GLboolean::from(b),
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

/// `glEnablei`.
pub fn glEnablei(ctx: &mut Context, target: GLenum, index: GLuint) {
    let r = ctx.enable_indexed(target, index, true);
    done(ctx, r);
}

/// `glDisablei`.
pub fn glDisablei(ctx: &mut Context, target: GLenum, index: GLuint) {
    let r = ctx.enable_indexed(target, index, false);
    done(ctx, r);
}

/// `glIsEnabledi`.
pub fn glIsEnabledi(ctx: &mut Context, target: GLenum, index: GLuint) -> GLboolean {
    match ctx.is_enabled_indexed(target, index) {
        Ok(b) => GLboolean::from(b),
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

// -- viewports, scissors, depth ranges

/// `glViewport`.
pub fn glViewport(ctx: &mut Context, x: GLint, y: GLint, width: GLsizei, height: GLsizei) {
    let r = ctx.viewport(x as f32, y as f32, width as f32, height as f32);
    done(ctx, r);
}

/// `glViewportIndexedf`.
pub fn glViewportIndexedf(ctx: &mut Context, index: GLuint, x: GLfloat, y: GLfloat, w: GLfloat, h: GLfloat) {
    let r = ctx.viewport_indexed(index, x, y, w, h);
    done(ctx, r);
}

/// `glViewportIndexedfv`.
///
/// # Safety
/// `v` is null or points to 4 floats.
pub unsafe fn glViewportIndexedfv(ctx: &mut Context, index: GLuint, v: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { read(v, 4) };
    if let [x, y, w, h] = *v {
        let r = ctx.viewport_indexed(index, x, y, w, h);
        done(ctx, r);
    }
}

/// `glViewportArrayv`.
///
/// # Safety
/// `v` is null or points to `4 * count` floats.
pub unsafe fn glViewportArrayv(ctx: &mut Context, first: GLuint, count: GLsizei, v: *const GLfloat) {
    // SAFETY: forwarded contract.
    let n = if (0..=16).contains(&count) { count as usize * 4 } else { 0 };
    let v = unsafe { read(v, n) };
    let r = ctx.viewport_array(first, count, v);
    done(ctx, r);
}

/// `glViewportSwizzleNV`.
pub fn glViewportSwizzleNV(ctx: &mut Context, index: GLuint, x: GLenum, y: GLenum, z: GLenum, w: GLenum) {
    let r = ctx.viewport_swizzle(index, x, y, z, w);
    done(ctx, r);
}

/// `glScissor`.
pub fn glScissor(ctx: &mut Context, x: GLint, y: GLint, width: GLsizei, height: GLsizei) {
    let r = ctx.scissor(x, y, width, height);
    done(ctx, r);
}

/// `glScissorIndexed`.
pub fn glScissorIndexed(ctx: &mut Context, index: GLuint, left: GLint, bottom: GLint, width: GLsizei, height: GLsizei) {
    let r = ctx.scissor_indexed(index, left, bottom, width, height);
    done(ctx, r);
}

/// `glScissorIndexedv`.
///
/// # Safety
/// `v` is null or points to 4 ints.
pub unsafe fn glScissorIndexedv(ctx: &mut Context, index: GLuint, v: *const GLint) {
    // SAFETY: forwarded contract.
    let v = unsafe { read(v, 4) };
    if let [x, y, w, h] = *v {
        let r = ctx.scissor_indexed(index, x, y, w, h);
        done(ctx, r);
    }
}

/// `glScissorArrayv`.
///
/// # Safety
/// `v` is null or points to `4 * count` ints.
pub unsafe fn glScissorArrayv(ctx: &mut Context, first: GLuint, count: GLsizei, v: *const GLint) {
    // SAFETY: forwarded contract.
    let n = if (0..=16).contains(&count) { count as usize * 4 } else { 0 };
    let v = unsafe { read(v, n) };
    let r = ctx.scissor_array(first, count, v);
    done(ctx, r);
}

/// `glDepthRange`.
pub fn glDepthRange(ctx: &mut Context, n: GLdouble, f: GLdouble) {
    ctx.depth_range(n, f);
}

/// `glDepthRangef`.
pub fn glDepthRangef(ctx: &mut Context, n: GLfloat, f: GLfloat) {
    ctx.depth_range(f64::from(n), f64::from(f));
}

/// `glDepthRangeIndexed`.
pub fn glDepthRangeIndexed(ctx: &mut Context, index: GLuint, n: GLdouble, f: GLdouble) {
    let r = ctx.depth_range_indexed(index, n, f);
    done(ctx, r);
}

/// `glDepthRangeIndexedfOES`.
pub fn glDepthRangeIndexedfOES(ctx: &mut Context, index: GLuint, n: GLfloat, f: GLfloat) {
    let r = ctx.depth_range_indexed(index, f64::from(n), f64::from(f));
    done(ctx, r);
}

/// `glDepthRangeArrayv`.
///
/// # Safety
/// `v` is null or points to `2 * count` doubles.
pub unsafe fn glDepthRangeArrayv(ctx: &mut Context, first: GLuint, count: GLsizei, v: *const GLdouble) {
    // SAFETY: forwarded contract.
    let n = if (0..=16).contains(&count) { count as usize * 2 } else { 0 };
    let v = unsafe { read(v, n) };
    let r = ctx.depth_range_array(first, count, v);
    done(ctx, r);
}

/// `glDepthRangeArrayfvOES`.
///
/// # Safety
/// `v` is null or points to `2 * count` floats.
pub unsafe fn glDepthRangeArrayfvOES(ctx: &mut Context, first: GLuint, count: GLsizei, v: *const GLfloat) {
    // SAFETY: forwarded contract.
    let n = if (0..=16).contains(&count) { count as usize * 2 } else { 0 };
    let v: Vec<f64> = unsafe { read(v, n) }.iter().map(|&x| f64::from(x)).collect();
    let r = ctx.depth_range_array(first, count, &v);
    done(ctx, r);
}

/// `glWindowRectanglesEXT`.
///
/// # Safety
/// `b` is null or points to `4 * count` ints.
pub unsafe fn glWindowRectanglesEXT(ctx: &mut Context, mode: GLenum, count: GLsizei, b: *const GLint) {
    // (count is validated before reading: at most 8 rectangles.)
    let n = if (0..=8).contains(&count) { count as usize * 4 } else { 0 };
    // SAFETY: forwarded contract.
    let b = unsafe { read(b, n) };
    let r = ctx.window_rectangles(mode, count, b);
    done(ctx, r);
}

/// `glDepthBoundsEXT`.
pub fn glDepthBoundsEXT(ctx: &mut Context, zmin: GLclampd, zmax: GLclampd) {
    let r = ctx.depth_bounds(zmin, zmax);
    done(ctx, r);
}

// -- clear values, masks, depth, blending, stencil

/// `glClearColor`.
pub fn glClearColor(ctx: &mut Context, red: GLfloat, green: GLfloat, blue: GLfloat, alpha: GLfloat) {
    ctx.clear_color(red, green, blue, alpha);
}

/// `glClearColorIiEXT`.
pub fn glClearColorIiEXT(ctx: &mut Context, red: GLint, green: GLint, blue: GLint, alpha: GLint) {
    ctx.clear_color_ii(red, green, blue, alpha);
}

/// `glClearColorIuiEXT`.
pub fn glClearColorIuiEXT(ctx: &mut Context, red: GLuint, green: GLuint, blue: GLuint, alpha: GLuint) {
    ctx.clear_color_iui(red, green, blue, alpha);
}

/// `glClearDepth`.
pub fn glClearDepth(ctx: &mut Context, depth: GLdouble) {
    ctx.clear_depth(depth);
}

/// `glClearDepthf`.
pub fn glClearDepthf(ctx: &mut Context, d: GLfloat) {
    ctx.clear_depth(f64::from(d));
}

/// `glClearStencil`.
pub fn glClearStencil(ctx: &mut Context, s: GLint) {
    ctx.clear_stencil(s);
}

/// `glColorMask`.
pub fn glColorMask(ctx: &mut Context, red: GLboolean, green: GLboolean, blue: GLboolean, alpha: GLboolean) {
    ctx.color_mask(red != 0, green != 0, blue != 0, alpha != 0);
}

/// `glColorMaski`.
pub fn glColorMaski(ctx: &mut Context, index: GLuint, r: GLboolean, g: GLboolean, b: GLboolean, a: GLboolean) {
    let res = ctx.color_mask_indexed(index, r != 0, g != 0, b != 0, a != 0);
    done(ctx, res);
}

/// `glDepthMask`.
pub fn glDepthMask(ctx: &mut Context, flag: GLboolean) {
    ctx.depth_mask(flag != 0);
}

/// `glDepthFunc`.
pub fn glDepthFunc(ctx: &mut Context, func: GLenum) {
    let r = ctx.depth_func(func);
    done(ctx, r);
}

/// `glBlendColor`.
pub fn glBlendColor(ctx: &mut Context, red: GLfloat, green: GLfloat, blue: GLfloat, alpha: GLfloat) {
    ctx.blend_color(red, green, blue, alpha);
}

/// `glBlendEquation`.
pub fn glBlendEquation(ctx: &mut Context, mode: GLenum) {
    let r = ctx.blend_equation(mode);
    done(ctx, r);
}

/// `glBlendEquationSeparate`.
pub fn glBlendEquationSeparate(ctx: &mut Context, mode_rgb: GLenum, mode_alpha: GLenum) {
    let r = ctx.blend_equation_separate(mode_rgb, mode_alpha);
    done(ctx, r);
}

/// `glBlendEquationi`.
pub fn glBlendEquationi(ctx: &mut Context, buf: GLuint, mode: GLenum) {
    let r = ctx.blend_equation_indexed(buf, mode);
    done(ctx, r);
}

/// `glBlendEquationSeparatei`.
pub fn glBlendEquationSeparatei(ctx: &mut Context, buf: GLuint, mode_rgb: GLenum, mode_alpha: GLenum) {
    let r = ctx.blend_equation_separate_indexed(buf, mode_rgb, mode_alpha);
    done(ctx, r);
}

/// `glBlendFunc`.
pub fn glBlendFunc(ctx: &mut Context, sfactor: GLenum, dfactor: GLenum) {
    let r = ctx.blend_func(sfactor, dfactor);
    done(ctx, r);
}

/// `glBlendFuncSeparate`.
pub fn glBlendFuncSeparate(ctx: &mut Context, src_rgb: GLenum, dst_rgb: GLenum, src_alpha: GLenum, dst_alpha: GLenum) {
    let r = ctx.blend_func_separate(src_rgb, dst_rgb, src_alpha, dst_alpha);
    done(ctx, r);
}

/// `glBlendFunci`.
pub fn glBlendFunci(ctx: &mut Context, buf: GLuint, src: GLenum, dst: GLenum) {
    let r = ctx.blend_func_indexed(buf, src, dst);
    done(ctx, r);
}

/// `glBlendFuncSeparatei`.
pub fn glBlendFuncSeparatei(ctx: &mut Context, buf: GLuint, src_rgb: GLenum, dst_rgb: GLenum, src_alpha: GLenum, dst_alpha: GLenum) {
    let r = ctx.blend_func_separate_indexed(buf, src_rgb, dst_rgb, src_alpha, dst_alpha);
    done(ctx, r);
}

/// `glBlendBarrier`.
pub fn glBlendBarrier(ctx: &mut Context) {
    ctx.blend_barrier();
}

/// `glBlendBarrierKHR`.
pub fn glBlendBarrierKHR(ctx: &mut Context) {
    ctx.blend_barrier();
}

/// `glFramebufferFetchBarrierEXT`.
pub fn glFramebufferFetchBarrierEXT(ctx: &mut Context) {
    ctx.blend_barrier();
}

/// `glPrimitiveBoundingBox`.
#[allow(clippy::too_many_arguments)]
pub fn glPrimitiveBoundingBox(
    ctx: &mut Context, min_x: GLfloat, min_y: GLfloat, min_z: GLfloat, min_w: GLfloat, max_x: GLfloat, max_y: GLfloat, max_z: GLfloat,
    max_w: GLfloat,
) {
    ctx.primitive_bounding_box([min_x, min_y, min_z, min_w, max_x, max_y, max_z, max_w]);
}

/// `glStencilFunc`.
pub fn glStencilFunc(ctx: &mut Context, func: GLenum, r: GLint, mask: GLuint) {
    let res = ctx.stencil_func(func, r, mask);
    done(ctx, res);
}

/// `glStencilFuncSeparate`.
pub fn glStencilFuncSeparate(ctx: &mut Context, face: GLenum, func: GLenum, r: GLint, mask: GLuint) {
    let res = ctx.stencil_func_separate(face, func, r, mask);
    done(ctx, res);
}

/// `glStencilMask`.
pub fn glStencilMask(ctx: &mut Context, mask: GLuint) {
    ctx.stencil_mask(mask);
}

/// `glStencilMaskSeparate`.
pub fn glStencilMaskSeparate(ctx: &mut Context, face: GLenum, mask: GLuint) {
    let r = ctx.stencil_mask_separate(face, mask);
    done(ctx, r);
}

/// `glStencilOp`.
pub fn glStencilOp(ctx: &mut Context, fail: GLenum, zfail: GLenum, zpass: GLenum) {
    let r = ctx.stencil_op(fail, zfail, zpass);
    done(ctx, r);
}

/// `glStencilOpSeparate`.
pub fn glStencilOpSeparate(ctx: &mut Context, face: GLenum, sfail: GLenum, dpfail: GLenum, dppass: GLenum) {
    let r = ctx.stencil_op_separate(face, sfail, dpfail, dppass);
    done(ctx, r);
}

/// `glSampleCoverage`.
pub fn glSampleCoverage(ctx: &mut Context, value: GLfloat, invert: GLboolean) {
    ctx.sample_coverage(value, invert != 0);
}

/// `glSampleMaski`.
pub fn glSampleMaski(ctx: &mut Context, mask_number: GLuint, mask: GLbitfield) {
    let r = ctx.sample_mask_indexed(mask_number, mask);
    done(ctx, r);
}

/// `glMinSampleShading`.
pub fn glMinSampleShading(ctx: &mut Context, value: GLfloat) {
    ctx.min_sample_shading(value);
}

/// `glLogicOp`.
pub fn glLogicOp(ctx: &mut Context, opcode: GLenum) {
    let r = ctx.logic_op(opcode);
    done(ctx, r);
}

/// `glAlphaToCoverageDitherControlNV`.
pub fn glAlphaToCoverageDitherControlNV(ctx: &mut Context, mode: GLenum) {
    let r = ctx.alpha_to_coverage_dither_control(mode);
    done(ctx, r);
}

// -- rasterization

/// `glCullFace`.
pub fn glCullFace(ctx: &mut Context, mode: GLenum) {
    let r = ctx.cull_face(mode);
    done(ctx, r);
}

/// `glFrontFace`.
pub fn glFrontFace(ctx: &mut Context, mode: GLenum) {
    let r = ctx.front_face(mode);
    done(ctx, r);
}

/// `glPolygonMode`.
pub fn glPolygonMode(ctx: &mut Context, face: GLenum, mode: GLenum) {
    let r = ctx.polygon_mode(face, mode);
    done(ctx, r);
}

/// `glPolygonOffset`.
pub fn glPolygonOffset(ctx: &mut Context, factor: GLfloat, units: GLfloat) {
    ctx.polygon_offset(factor, units, 0.0);
}

/// `glPolygonOffsetClamp`.
pub fn glPolygonOffsetClamp(ctx: &mut Context, factor: GLfloat, units: GLfloat, clamp: GLfloat) {
    ctx.polygon_offset(factor, units, clamp);
}

/// `glLineWidth`.
pub fn glLineWidth(ctx: &mut Context, width: GLfloat) {
    let r = ctx.line_width(width);
    done(ctx, r);
}

/// `glPointSize`.
pub fn glPointSize(ctx: &mut Context, size: GLfloat) {
    let r = ctx.point_size(size);
    done(ctx, r);
}

/// `glPointParameterf`.
pub fn glPointParameterf(ctx: &mut Context, pname: GLenum, param: GLfloat) {
    let r = ctx.point_parameter(pname, param);
    done(ctx, r);
}

/// `glPointParameteri`.
pub fn glPointParameteri(ctx: &mut Context, pname: GLenum, param: GLint) {
    let r = ctx.point_parameter(pname, param as f32);
    done(ctx, r);
}

/// `glPointParameterfv`.
///
/// # Safety
/// `params` is null or points to the values of `pname` (at least one).
pub unsafe fn glPointParameterfv(ctx: &mut Context, pname: GLenum, params: *const GLfloat) {
    // Compatibility profile: GL_POINT_DISTANCE_ATTENUATION takes 3 values.
    if pname == GL_POINT_DISTANCE_ATTENUATION && ctx.is_compat_profile() {
        // SAFETY: forwarded contract.
        let p = unsafe { read(params, 3) };
        if p.len() == 3 {
            ctx.point_distance_attenuation(&[f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
        }
        return;
    }
    // SAFETY: forwarded contract.
    if let Some(&v) = unsafe { read(params, 1) }.first() {
        let r = ctx.point_parameter(pname, v);
        done(ctx, r);
    }
}

/// `glPointParameteriv`.
///
/// # Safety
/// `params` is null or points to the values of `pname` (at least one).
pub unsafe fn glPointParameteriv(ctx: &mut Context, pname: GLenum, params: *const GLint) {
    if pname == GL_POINT_DISTANCE_ATTENUATION && ctx.is_compat_profile() {
        // SAFETY: forwarded contract.
        let p = unsafe { read(params, 3) };
        if p.len() == 3 {
            ctx.point_distance_attenuation(&[f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
        }
        return;
    }
    // SAFETY: forwarded contract.
    if let Some(&v) = unsafe { read(params, 1) }.first() {
        let r = ctx.point_parameter(pname, v as f32);
        done(ctx, r);
    }
}

/// `glGetFragmentShadingRatesEXT`.
///
/// # Safety
/// `count` is null or writable; `rates` is null or has room for `max_count` enums.
pub unsafe fn glGetFragmentShadingRatesEXT(ctx: &mut Context, samples: GLsizei, max_count: GLsizei, count: *mut GLsizei, rates: *mut GLenum) {
    match ctx.fragment_shading_rates(samples, max_count) {
        Ok(v) => {
            if !count.is_null() {
                // SAFETY: the caller guarantees a writable count.
                unsafe { *count = v.len() as GLsizei };
            }
            if !rates.is_null() {
                // SAFETY: `v.len() <= max_count`, the room the caller guarantees.
                unsafe { slice::from_raw_parts_mut(rates, v.len()) }.copy_from_slice(&v);
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glShadingRateEXT`.
pub fn glShadingRateEXT(ctx: &mut Context, rate: GLenum) {
    let r = ctx.shading_rate(rate);
    done(ctx, r);
}

/// `glShadingRateCombinerOpsEXT`.
pub fn glShadingRateCombinerOpsEXT(ctx: &mut Context, op0: GLenum, op1: GLenum) {
    let r = ctx.shading_rate_combiner_ops(op0, op1);
    done(ctx, r);
}

/// `glPrimitiveRestartIndex`.
pub fn glPrimitiveRestartIndex(ctx: &mut Context, index: GLuint) {
    ctx.primitive_restart_index(index);
}

/// `glProvokingVertex`.
pub fn glProvokingVertex(ctx: &mut Context, mode: GLenum) {
    let r = ctx.provoking_vertex(mode);
    done(ctx, r);
}

/// `glClipControl`.
pub fn glClipControl(ctx: &mut Context, origin: GLenum, depth: GLenum) {
    let r = ctx.clip_control(origin, depth);
    done(ctx, r);
}

/// `glPatchParameteri`.
pub fn glPatchParameteri(ctx: &mut Context, pname: GLenum, value: GLint) {
    let r = ctx.patch_parameteri(pname, value);
    done(ctx, r);
}

/// `glPatchParameterfv`.
///
/// # Safety
/// `values` is null or points to 4 (outer levels) or 2 (inner levels) floats.
pub unsafe fn glPatchParameterfv(ctx: &mut Context, pname: GLenum, values: *const GLfloat) {
    let n = if pname == gl_core::enums::GL_PATCH_DEFAULT_INNER_LEVEL { 2 } else if pname == gl_core::enums::GL_PATCH_DEFAULT_OUTER_LEVEL { 4 } else { 0 };
    // SAFETY: forwarded contract.
    let v = unsafe { read(values, n) };
    let r = ctx.patch_parameterfv(pname, v);
    done(ctx, r);
}

// -- pixel store, hints

/// `glPixelStorei`.
pub fn glPixelStorei(ctx: &mut Context, pname: GLenum, param: GLint) {
    let r = ctx.pixel_store(pname, param);
    done(ctx, r);
}

/// `glPixelStoref`: the parameter rounds to the nearest integer.
pub fn glPixelStoref(ctx: &mut Context, pname: GLenum, param: GLfloat) {
    let r = ctx.pixel_store(pname, param.round() as GLint);
    done(ctx, r);
}

/// `glGetMultisamplefv`: writes the two coordinates of a sample position of the draw framebuffer.
///
/// # Safety
/// `val` is null or points to room for two `GLfloat`s.
pub unsafe fn glGetMultisamplefv(ctx: &mut Context, pname: GLenum, index: GLuint, val: *mut GLfloat) {
    match ctx.multisample_position(pname, index) {
        Ok(p) => {
            if !val.is_null() {
                // SAFETY: the caller guarantees room for two floats.
                unsafe { slice::from_raw_parts_mut(val, 2) }.copy_from_slice(&p);
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glHint`.
pub fn glHint(ctx: &mut Context, target: GLenum, mode: GLenum) {
    let r = ctx.hint(target, mode);
    done(ctx, r);
}
