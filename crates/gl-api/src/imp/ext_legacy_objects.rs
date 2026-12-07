//! Extensions that are small layers over objects and commands the engine has, or that have nothing to do:
//! NV_fence and APPLE_fence (fences set and tested by name, `gl_core::legacy_fence`), NV_occlusion_query (the
//! query objects of `GL_SAMPLES_PASSED`), IBM_multimode_draw_arrays, NV_texture_multisample (coverage samples are
//! not modeled: the texture has its color samples), APPLE_framebuffer_multisample's resolve, and the
//! hint commands of IBM_static_data / SUNX_constant_data / SGIX_flush_raster.

use std::ffi::c_void;
use std::slice;

use gl_core::enums::*;
use gl_core::types::*;
use gl_core::{Context, GlError, GlResult};

fn done(ctx: &mut Context, r: GlResult<()>) {
    ctx.record(r);
}

// -- NV_fence, APPLE_fence

/// `glGenFencesNV`.
///
/// # Safety
/// `fences` is null or points to room for `n` names.
pub unsafe fn glGenFencesNV(ctx: &mut Context, n: GLsizei, fences: *mut GLuint) {
    match ctx.gen_legacy_fences(n) {
        Ok(names) => {
            if !fences.is_null() {
                // SAFETY: room for `n` names by the contract.
                unsafe { slice::from_raw_parts_mut(fences, names.len()) }.copy_from_slice(&names);
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGenFencesAPPLE`.
///
/// # Safety
/// `fences` is null or points to room for `n` names.
pub unsafe fn glGenFencesAPPLE(ctx: &mut Context, n: GLsizei, fences: *mut GLuint) {
    // SAFETY: forwarded contract.
    unsafe { glGenFencesNV(ctx, n, fences) }
}

/// `glDeleteFencesNV`.
///
/// # Safety
/// `fences` is null or points to `n` names.
pub unsafe fn glDeleteFencesNV(ctx: &mut Context, n: GLsizei, fences: *const GLuint) {
    if n < 0 {
        return ctx.error(GlError::invalid_value("glDeleteFences: n < 0"));
    }
    if fences.is_null() {
        return;
    }
    // SAFETY: `n` names by the contract.
    let names = unsafe { slice::from_raw_parts(fences, n as usize) }.to_vec();
    let r = ctx.delete_legacy_fences(&names);
    done(ctx, r);
}

/// `glDeleteFencesAPPLE`.
///
/// # Safety
/// `fences` is null or points to `n` names.
pub unsafe fn glDeleteFencesAPPLE(ctx: &mut Context, n: GLsizei, fences: *const GLuint) {
    // SAFETY: forwarded contract.
    unsafe { glDeleteFencesNV(ctx, n, fences) }
}

/// `glIsFenceNV`.
pub fn glIsFenceNV(ctx: &mut Context, fence: GLuint) -> GLboolean {
    GLboolean::from(ctx.is_legacy_fence(fence))
}

/// `glIsFenceAPPLE`.
pub fn glIsFenceAPPLE(ctx: &mut Context, fence: GLuint) -> GLboolean {
    glIsFenceNV(ctx, fence)
}

/// `glSetFenceNV`.
pub fn glSetFenceNV(ctx: &mut Context, fence: GLuint, condition: GLenum) {
    let r = ctx.set_legacy_fence(fence, Some(condition));
    done(ctx, r);
}

/// `glSetFenceAPPLE`.
pub fn glSetFenceAPPLE(ctx: &mut Context, fence: GLuint) {
    let r = ctx.set_legacy_fence(fence, None);
    done(ctx, r);
}

/// `glTestFenceNV` (blocking: the completion of the work is polled).
pub fn glTestFenceNV(ctx: &mut Context, fence: GLuint) -> GLboolean {
    match ctx.test_legacy_fence(fence) {
        Ok(b) => GLboolean::from(b),
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

/// `glTestFenceAPPLE`.
pub fn glTestFenceAPPLE(ctx: &mut Context, fence: GLuint) -> GLboolean {
    glTestFenceNV(ctx, fence)
}

/// `glFinishFenceNV` (blocking).
pub fn glFinishFenceNV(ctx: &mut Context, fence: GLuint) {
    let r = ctx.finish_legacy_fence(fence);
    done(ctx, r);
}

/// `glFinishFenceAPPLE`.
pub fn glFinishFenceAPPLE(ctx: &mut Context, fence: GLuint) {
    glFinishFenceNV(ctx, fence);
}

/// `glTestObjectAPPLE` (`GL_DRAW_PIXELS_APPLE` or `GL_FENCE_APPLE`).
pub fn glTestObjectAPPLE(ctx: &mut Context, object: GLenum, name: GLuint) -> GLboolean {
    match ctx.apple_object_fence(object, name, false) {
        Ok(b) => GLboolean::from(b),
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

/// `glFinishObjectAPPLE`.
pub fn glFinishObjectAPPLE(ctx: &mut Context, object: GLenum, name: GLint) {
    let r = ctx.apple_object_fence(object, name as GLuint, true).map(|_| ());
    done(ctx, r);
}

/// `glGetFenceivNV`.
///
/// # Safety
/// `params` is null or points to one value.
pub unsafe fn glGetFenceivNV(ctx: &mut Context, fence: GLuint, pname: GLenum, params: *mut GLint) {
    match ctx.get_legacy_fence_iv(fence, pname) {
        Ok(v) => {
            if !params.is_null() {
                // SAFETY: one value by the contract.
                unsafe { params.write(v) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

// -- NV_occlusion_query: the names are query objects, the target is `GL_SAMPLES_PASSED`

/// `glGenOcclusionQueriesNV`.
///
/// # Safety
/// `ids` is null or points to room for `n` names.
pub unsafe fn glGenOcclusionQueriesNV(ctx: &mut Context, n: GLsizei, ids: *mut GLuint) {
    if ctx.active_occlusion_query().is_some() {
        return ctx.error(GlError::invalid_operation("glGenOcclusionQueriesNV: an occlusion query is active"));
    }
    // SAFETY: forwarded contract.
    unsafe { super::glGenQueries(ctx, n, ids) }
}

/// `glDeleteOcclusionQueriesNV`.
///
/// # Safety
/// `ids` is null or points to `n` names.
pub unsafe fn glDeleteOcclusionQueriesNV(ctx: &mut Context, n: GLsizei, ids: *const GLuint) {
    if n < 0 {
        return ctx.error(GlError::invalid_value("glDeleteOcclusionQueriesNV: n < 0"));
    }
    if ctx.active_occlusion_query().is_some() {
        return ctx.error(GlError::invalid_operation("glDeleteOcclusionQueriesNV: an occlusion query is active"));
    }
    // SAFETY: forwarded contract.
    unsafe { super::glDeleteQueries(ctx, n, ids) }
}

/// `glIsOcclusionQueryNV`.
pub fn glIsOcclusionQueryNV(ctx: &mut Context, id: GLuint) -> GLboolean {
    super::glIsQuery(ctx, id)
}

/// `glBeginOcclusionQueryNV`.
pub fn glBeginOcclusionQueryNV(ctx: &mut Context, id: GLuint) {
    super::glBeginQuery(ctx, GL_SAMPLES_PASSED, id);
}

/// `glEndOcclusionQueryNV`.
pub fn glEndOcclusionQueryNV(ctx: &mut Context) {
    super::glEndQuery(ctx, GL_SAMPLES_PASSED);
}

/// `GL_PIXEL_COUNT_NV` / `GL_PIXEL_COUNT_AVAILABLE_NV` as the pname of the query object getters.
fn occlusion_pname(ctx: &mut Context, pname: GLenum) -> Option<GLenum> {
    match pname {
        0x8866 => Some(GL_QUERY_RESULT),
        0x8867 => Some(GL_QUERY_RESULT_AVAILABLE),
        _ => {
            ctx.error(GlError::invalid_enum("glGetOcclusionQuery: invalid pname"));
            None
        }
    }
}

/// `glGetOcclusionQueryivNV` (blocking).
///
/// # Safety
/// `params` is null or points to one value.
pub unsafe fn glGetOcclusionQueryivNV(ctx: &mut Context, id: GLuint, pname: GLenum, params: *mut GLint) {
    if let Some(p) = occlusion_pname(ctx, pname) {
        // SAFETY: forwarded contract.
        unsafe { super::glGetQueryObjectiv(ctx, id, p, params) };
    }
}

/// `glGetOcclusionQueryuivNV` (blocking).
///
/// # Safety
/// `params` is null or points to one value.
pub unsafe fn glGetOcclusionQueryuivNV(ctx: &mut Context, id: GLuint, pname: GLenum, params: *mut GLuint) {
    if let Some(p) = occlusion_pname(ctx, pname) {
        // SAFETY: forwarded contract.
        unsafe { super::glGetQueryObjectuiv(ctx, id, p, params) };
    }
}

// -- IBM_multimode_draw_arrays

/// The element `i` of a strided array of `GLenum` (`stride` bytes apart; 0 means tightly packed).
///
/// # Safety
/// `p` points to `i + 1` elements with that stride.
unsafe fn mode_at(p: *const GLenum, stride: GLint, i: usize) -> GLenum {
    // A stride of 0 is one mode for all primitives (IBM_multimode_draw_arrays.txt:66-68): every i reads element 0.
    let step = stride as usize;
    // SAFETY: element `i` exists by the contract.
    unsafe { p.cast::<u8>().add(i * step).cast::<GLenum>().read_unaligned() }
}

/// `glMultiModeDrawArraysIBM`.
///
/// # Safety
/// `mode`, `first` and `count` are null or point to `primcount` values (`mode` with the stride `modestride`).
pub unsafe fn glMultiModeDrawArraysIBM(ctx: &mut Context, mode: *const GLenum, first: *const GLint, count: *const GLsizei, primcount: GLsizei, modestride: GLint) {
    if primcount < 0 || modestride < 0 {
        return ctx.error(GlError::invalid_value("glMultiModeDrawArraysIBM: negative primcount or stride"));
    }
    if mode.is_null() || first.is_null() || count.is_null() {
        return;
    }
    for i in 0..primcount as usize {
        // SAFETY: `primcount` values by the contract.
        let (m, f, c) = unsafe { (mode_at(mode, modestride, i), *first.add(i), *count.add(i)) };
        ctx.set_array_list_index(i);
        super::glDrawArrays(ctx, m, f, c);
    }
    ctx.set_array_list_index(0);
}

/// `glMultiModeDrawElementsIBM`.
///
/// # Safety
/// `mode`, `count` and `indices` are null or point to `primcount` values (`mode` with the stride `modestride`); each
/// index pointer is valid as for `glDrawElements`.
pub unsafe fn glMultiModeDrawElementsIBM(ctx: &mut Context, mode: *const GLenum, count: *const GLsizei, ty: GLenum, indices: *const *const c_void, primcount: GLsizei, modestride: GLint) {
    if primcount < 0 || modestride < 0 {
        return ctx.error(GlError::invalid_value("glMultiModeDrawElementsIBM: negative primcount or stride"));
    }
    if mode.is_null() || count.is_null() || indices.is_null() {
        return;
    }
    for i in 0..primcount as usize {
        // SAFETY: `primcount` values by the contract.
        let (m, c, p) = unsafe { (mode_at(mode, modestride, i), *count.add(i), *indices.add(i)) };
        ctx.set_array_list_index(i);
        // SAFETY: forwarded contract.
        unsafe { super::glDrawElements(ctx, m, c, ty, p) };
    }
    ctx.set_array_list_index(0);
}

// -- NV_texture_multisample: the storage has the color samples; the coverage samples are kept for the query

/// `glTexImage2DMultisampleCoverageNV`.
pub fn glTexImage2DMultisampleCoverageNV(ctx: &mut Context, target: GLenum, coverage_samples: GLsizei, color_samples: GLsizei, internal_format: GLint, width: GLsizei, height: GLsizei, fixed_sample_locations: GLboolean) {
    let r = ctx.tex_image_multisample_coverage(2, target, coverage_samples, color_samples, internal_format as GLenum, width, height, 1, fixed_sample_locations != 0);
    done(ctx, r);
}

/// `glTexImage3DMultisampleCoverageNV`.
pub fn glTexImage3DMultisampleCoverageNV(ctx: &mut Context, target: GLenum, coverage_samples: GLsizei, color_samples: GLsizei, internal_format: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, fixed_sample_locations: GLboolean) {
    let r = ctx.tex_image_multisample_coverage(3, target, coverage_samples, color_samples, internal_format as GLenum, width, height, depth, fixed_sample_locations != 0);
    done(ctx, r);
}

/// `glTextureImage2DMultisampleNV` (the EXT_direct_state_access form).
pub fn glTextureImage2DMultisampleNV(ctx: &mut Context, texture: GLuint, target: GLenum, samples: GLsizei, internal_format: GLint, width: GLsizei, height: GLsizei, fixed_sample_locations: GLboolean) {
    ctx.ext_with_texture("glTextureImage2DMultisampleNV", texture, target, |ctx, _| {
        super::glTexImage2DMultisample(ctx, target, samples, internal_format as GLenum, width, height, fixed_sample_locations)
    });
}

/// `glTextureImage3DMultisampleNV`.
pub fn glTextureImage3DMultisampleNV(ctx: &mut Context, texture: GLuint, target: GLenum, samples: GLsizei, internal_format: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, fixed_sample_locations: GLboolean) {
    ctx.ext_with_texture("glTextureImage3DMultisampleNV", texture, target, |ctx, _| {
        super::glTexImage3DMultisample(ctx, target, samples, internal_format as GLenum, width, height, depth, fixed_sample_locations)
    });
}

/// `glTextureImage2DMultisampleCoverageNV`.
pub fn glTextureImage2DMultisampleCoverageNV(ctx: &mut Context, texture: GLuint, target: GLenum, coverage_samples: GLsizei, color_samples: GLsizei, internal_format: GLint, width: GLsizei, height: GLsizei, fixed_sample_locations: GLboolean) {
    ctx.ext_with_texture("glTextureImage2DMultisampleCoverageNV", texture, target, |ctx, _| {
        glTexImage2DMultisampleCoverageNV(ctx, target, coverage_samples, color_samples, internal_format, width, height, fixed_sample_locations)
    });
}

/// `glTextureImage3DMultisampleCoverageNV`.
pub fn glTextureImage3DMultisampleCoverageNV(ctx: &mut Context, texture: GLuint, target: GLenum, coverage_samples: GLsizei, color_samples: GLsizei, internal_format: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, fixed_sample_locations: GLboolean) {
    ctx.ext_with_texture("glTextureImage3DMultisampleCoverageNV", texture, target, |ctx, _| {
        glTexImage3DMultisampleCoverageNV(ctx, target, coverage_samples, color_samples, internal_format, width, height, depth, fixed_sample_locations)
    });
}

/// `glNamedRenderbufferStorageMultisampleCoverageEXT` (EXT_direct_state_access x NV_framebuffer_multisample_coverage).
pub fn glNamedRenderbufferStorageMultisampleCoverageEXT(ctx: &mut Context, renderbuffer: GLuint, coverage_samples: GLsizei, color_samples: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei) {
    let r = ctx.named_renderbuffer_storage_coverage(renderbuffer, coverage_samples, color_samples, internalformat, width, height);
    done(ctx, r);
}

// -- APPLE_framebuffer_multisample

/// `glResolveMultisampleFramebufferAPPLE`.
pub fn glResolveMultisampleFramebufferAPPLE(ctx: &mut Context) {
    let r = ctx.resolve_multisample_framebuffer_apple();
    done(ctx, r);
}

// -- hints that have nothing to do

/// `glFlushStaticDataIBM` (IBM_static_data): a hint that the static data changed.
pub fn glFlushStaticDataIBM(ctx: &mut Context, target: GLenum) {
    if !matches!(target, 103060 | 103061) {
        ctx.error(GlError::invalid_enum("glFlushStaticDataIBM: invalid target"));
    }
}

/// `glFinishTextureSUNX` (SUNX_constant_data): no texture upload is outstanding after the commands that made them.
pub fn glFinishTextureSUNX(_ctx: &mut Context) {}

/// `glFlushRasterSGIX` (SGIX_flush_raster): the raster pipeline is flushed with the command stream.
pub fn glFlushRasterSGIX(ctx: &mut Context) {
    super::glFlush(ctx);
}
