//! `glGetUniform*` / `glGetnUniform*` (and the ARB_gpu_shader_int64 queries): uniform values back to the client.

use std::slice;

use gl_core::types::*;
use gl_core::{Context, GlError};

/// Writes the values of a uniform query (the GL contract gives room for the whole value).
///
/// # Safety
/// `out` is null or points to room for every value.
unsafe fn write_values<T: Copy>(ctx: &mut Context, r: Result<Vec<T>, GlError>, out: *mut T) {
    match r {
        Ok(v) => {
            if !out.is_null() && !v.is_empty() {
                // SAFETY: the caller guarantees room for the value (the size of the uniform's type).
                unsafe { slice::from_raw_parts_mut(out, v.len()) }.copy_from_slice(&v);
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetUniformfv`.
///
/// # Safety
/// `params` is null or points to room for the value of the uniform.
pub unsafe fn glGetUniformfv(ctx: &mut Context, program: GLuint, location: GLint, params: *mut GLfloat) {
    let r = ctx.get_uniform_fv(program, location);
    // SAFETY: forwarded contract.
    unsafe { write_values(ctx, r, params) }
}

/// `glGetUniformiv`.
///
/// # Safety
/// `params` is null or points to room for the value of the uniform.
pub unsafe fn glGetUniformiv(ctx: &mut Context, program: GLuint, location: GLint, params: *mut GLint) {
    let r = ctx.get_uniform_iv(program, location);
    // SAFETY: forwarded contract.
    unsafe { write_values(ctx, r, params) }
}

/// `glGetUniformuiv`.
///
/// # Safety
/// `params` is null or points to room for the value of the uniform.
pub unsafe fn glGetUniformuiv(ctx: &mut Context, program: GLuint, location: GLint, params: *mut GLuint) {
    let r = ctx.get_uniform_uiv(program, location);
    // SAFETY: forwarded contract.
    unsafe { write_values(ctx, r, params) }
}

/// `glGetUniformdv`.
///
/// # Safety
/// `params` is null or points to room for the value of the uniform.
pub unsafe fn glGetUniformdv(ctx: &mut Context, program: GLuint, location: GLint, params: *mut GLdouble) {
    let r = ctx.get_uniform_dv(program, location);
    // SAFETY: forwarded contract.
    unsafe { write_values(ctx, r, params) }
}

/// `glGetnUniformfv`.
///
/// # Safety
/// `params` is null or points to `bufSize` writable bytes.
pub unsafe fn glGetnUniformfv(ctx: &mut Context, program: GLuint, location: GLint, buf_size: GLsizei, params: *mut GLfloat) {
    let r = ctx.get_nuniform_fv(program, location, buf_size);
    // SAFETY: forwarded contract (the value fits `bufSize` bytes, which the engine checked).
    unsafe { write_values(ctx, r, params) }
}

/// `glGetnUniformiv`.
///
/// # Safety
/// `params` is null or points to `bufSize` writable bytes.
pub unsafe fn glGetnUniformiv(ctx: &mut Context, program: GLuint, location: GLint, buf_size: GLsizei, params: *mut GLint) {
    let r = ctx.get_nuniform_iv(program, location, buf_size);
    // SAFETY: forwarded contract (the value fits `bufSize` bytes, which the engine checked).
    unsafe { write_values(ctx, r, params) }
}

/// `glGetnUniformuiv`.
///
/// # Safety
/// `params` is null or points to `bufSize` writable bytes.
pub unsafe fn glGetnUniformuiv(ctx: &mut Context, program: GLuint, location: GLint, buf_size: GLsizei, params: *mut GLuint) {
    let r = ctx.get_nuniform_uiv(program, location, buf_size);
    // SAFETY: forwarded contract (the value fits `bufSize` bytes, which the engine checked).
    unsafe { write_values(ctx, r, params) }
}

/// `glGetnUniformdv`.
///
/// # Safety
/// `params` is null or points to `bufSize` writable bytes.
pub unsafe fn glGetnUniformdv(ctx: &mut Context, program: GLuint, location: GLint, buf_size: GLsizei, params: *mut GLdouble) {
    let r = ctx.get_nuniform_dv(program, location, buf_size);
    // SAFETY: forwarded contract (the value fits `bufSize` bytes, which the engine checked).
    unsafe { write_values(ctx, r, params) }
}

/// `glGetUniformi64vARB`.
///
/// # Safety
/// `params` is null or points to room for the value of the uniform.
pub unsafe fn glGetUniformi64vARB(ctx: &mut Context, program: GLuint, location: GLint, params: *mut GLint64) {
    let r = ctx.get_uniform_i64v(program, location);
    // SAFETY: forwarded contract.
    unsafe { write_values(ctx, r, params) }
}

/// `glGetUniformui64vARB`.
///
/// # Safety
/// `params` is null or points to room for the value of the uniform.
pub unsafe fn glGetUniformui64vARB(ctx: &mut Context, program: GLuint, location: GLint, params: *mut GLuint64) {
    let r = ctx.get_uniform_ui64v(program, location);
    // SAFETY: forwarded contract.
    unsafe { write_values(ctx, r, params) }
}

/// `glGetnUniformi64vARB`.
///
/// # Safety
/// `params` is null or points to `bufSize` writable bytes.
pub unsafe fn glGetnUniformi64vARB(ctx: &mut Context, program: GLuint, location: GLint, buf_size: GLsizei, params: *mut GLint64) {
    let r = ctx.get_nuniform_i64v(program, location, buf_size);
    // SAFETY: forwarded contract (the value fits `bufSize` bytes, which the engine checked).
    unsafe { write_values(ctx, r, params) }
}

/// `glGetnUniformui64vARB`.
///
/// # Safety
/// `params` is null or points to `bufSize` writable bytes.
pub unsafe fn glGetnUniformui64vARB(ctx: &mut Context, program: GLuint, location: GLint, buf_size: GLsizei, params: *mut GLuint64) {
    let r = ctx.get_nuniform_ui64v(program, location, buf_size);
    // SAFETY: forwarded contract (the value fits `bufSize` bytes, which the engine checked).
    unsafe { write_values(ctx, r, params) }
}
