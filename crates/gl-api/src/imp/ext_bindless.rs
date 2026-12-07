//! ARB_bindless_texture (port of `src/gl/context-bindless.ts`; the state and the per-draw tables are in
//! `gl_core::bindless`).

use gl_core::types::*;
use gl_core::{Context, GlResult};

fn handle_result(ctx: &mut Context, r: GlResult<u64>) -> GLuint64 {
    match r {
        Ok(v) => v,
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

fn bool_result(ctx: &mut Context, r: GlResult<bool>) -> GLboolean {
    match r {
        Ok(v) => GLboolean::from(v),
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

/// `glGetTextureHandleARB`.
pub fn glGetTextureHandleARB(ctx: &mut Context, texture: GLuint) -> GLuint64 {
    let r = ctx.get_texture_handle(texture);
    handle_result(ctx, r)
}

/// `glGetTextureSamplerHandleARB`.
pub fn glGetTextureSamplerHandleARB(ctx: &mut Context, texture: GLuint, sampler: GLuint) -> GLuint64 {
    let r = ctx.get_texture_sampler_handle(texture, sampler);
    handle_result(ctx, r)
}

/// `glMakeTextureHandleResidentARB`.
pub fn glMakeTextureHandleResidentARB(ctx: &mut Context, handle: GLuint64) {
    let r = ctx.make_texture_handle_resident(handle, true);
    ctx.record(r);
}

/// `glMakeTextureHandleNonResidentARB`.
pub fn glMakeTextureHandleNonResidentARB(ctx: &mut Context, handle: GLuint64) {
    let r = ctx.make_texture_handle_resident(handle, false);
    ctx.record(r);
}

/// `glIsTextureHandleResidentARB`.
pub fn glIsTextureHandleResidentARB(ctx: &mut Context, handle: GLuint64) -> GLboolean {
    let r = ctx.is_texture_handle_resident(handle);
    bool_result(ctx, r)
}

/// `glGetImageHandleARB`.
pub fn glGetImageHandleARB(ctx: &mut Context, texture: GLuint, level: GLint, layered: GLboolean, layer: GLint, format: GLenum) -> GLuint64 {
    let r = ctx.get_image_handle(texture, level, layered != 0, layer, format);
    handle_result(ctx, r)
}

/// `glMakeImageHandleResidentARB`.
pub fn glMakeImageHandleResidentARB(ctx: &mut Context, handle: GLuint64, access: GLenum) {
    let r = ctx.make_image_handle_resident(handle, access);
    ctx.record(r);
}

/// `glMakeImageHandleNonResidentARB`.
pub fn glMakeImageHandleNonResidentARB(ctx: &mut Context, handle: GLuint64) {
    let r = ctx.make_image_handle_non_resident(handle);
    ctx.record(r);
}

/// `glIsImageHandleResidentARB`.
pub fn glIsImageHandleResidentARB(ctx: &mut Context, handle: GLuint64) -> GLboolean {
    let r = ctx.is_image_handle_resident(handle);
    bool_result(ctx, r)
}

/// The values of a `*Handleui64vARB` call (at most `count`).
///
/// # Safety
/// `values` is null or points to `count` values.
unsafe fn handle_values<'a>(values: *const GLuint64, count: GLsizei) -> &'a [GLuint64] {
    if values.is_null() || count <= 0 {
        return &[];
    }
    // SAFETY: per the contract.
    unsafe { std::slice::from_raw_parts(values, count as usize) }
}

/// `glUniformHandleui64ARB`.
pub fn glUniformHandleui64ARB(ctx: &mut Context, location: GLint, value: GLuint64) {
    let r = ctx.uniform_target("glUniformHandleui64ARB").and_then(|p| ctx.uniform_handles(p, location, 1, &[value], "glUniformHandleui64ARB"));
    ctx.record(r);
}

/// `glUniformHandleui64vARB`.
///
/// # Safety
/// `value` is null or points to `count` handles.
pub unsafe fn glUniformHandleui64vARB(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLuint64) {
    // SAFETY: forwarded contract.
    let v = unsafe { handle_values(value, count) };
    let r = ctx.uniform_target("glUniformHandleui64vARB").and_then(|p| ctx.uniform_handles(p, location, count, v, "glUniformHandleui64vARB"));
    ctx.record(r);
}

/// `glProgramUniformHandleui64ARB`.
pub fn glProgramUniformHandleui64ARB(ctx: &mut Context, program: GLuint, location: GLint, value: GLuint64) {
    let r = ctx.prog_u(program, "glProgramUniformHandleui64ARB").and_then(|p| ctx.uniform_handles(p, location, 1, &[value], "glProgramUniformHandleui64ARB"));
    ctx.record(r);
}

/// `glProgramUniformHandleui64vARB`.
///
/// # Safety
/// `values` is null or points to `count` handles.
pub unsafe fn glProgramUniformHandleui64vARB(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, values: *const GLuint64) {
    // SAFETY: forwarded contract.
    let v = unsafe { handle_values(values, count) };
    let r = ctx.prog_u(program, "glProgramUniformHandleui64vARB").and_then(|p| ctx.uniform_handles(p, location, count, v, "glProgramUniformHandleui64vARB"));
    ctx.record(r);
}

/// `glVertexAttribL1ui64ARB`.
pub fn glVertexAttribL1ui64ARB(ctx: &mut Context, index: GLuint, x: GLuint64) {
    let r = ctx.vertex_attrib_l1_ui64(index, x);
    ctx.record(r);
}

/// `glVertexAttribL1ui64vARB`.
///
/// # Safety
/// `v` is null or points to one value.
pub unsafe fn glVertexAttribL1ui64vARB(ctx: &mut Context, index: GLuint, v: *const GLuint64) {
    if v.is_null() {
        return;
    }
    // SAFETY: the caller guarantees one value.
    let x = unsafe { v.read() };
    glVertexAttribL1ui64ARB(ctx, index, x);
}

/// `glGetVertexAttribLui64vARB`.
///
/// # Safety
/// `params` is null or points to two values.
pub unsafe fn glGetVertexAttribLui64vARB(ctx: &mut Context, index: GLuint, pname: GLenum, params: *mut GLuint64) {
    match ctx.get_vertex_attrib_lui64(index, pname) {
        Ok(v) => {
            if !params.is_null() {
                // SAFETY: the caller guarantees room for the values.
                unsafe {
                    params.write(v[0]);
                    params.add(1).write(v[1]);
                }
            }
        }
        Err(e) => ctx.error(e),
    }
}
