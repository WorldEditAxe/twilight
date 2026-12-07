//! NV_transform_feedback: the location-based varying commands (`glActiveVaryingNV`, `glGetVaryingLocationNV`,
//! `glGetActiveVaryingNV`, `glTransformFeedbackVaryingsNV`, `glGetTransformFeedbackVaryingNV`). State and logic:
//! `gl_core::nv_transform_feedback`.

use std::slice;

use gl_core::types::*;
use gl_core::{Context, GlError};

use super::cstr::{read_cstr, write_cstr};

/// `glActiveVaryingNV`.
///
/// # Safety
/// The name is not read (see `gl_core::nv_transform_feedback::active_varying_nv`).
pub unsafe fn glActiveVaryingNV(ctx: &mut Context, program: GLuint, _name: *const GLchar) {
    let r = ctx.active_varying_nv(program);
    ctx.record(r);
}

/// `glGetVaryingLocationNV`.
///
/// # Safety
/// `name` is a NUL-terminated string.
pub unsafe fn glGetVaryingLocationNV(ctx: &mut Context, program: GLuint, name: *const GLchar) -> GLint {
    // SAFETY: forwarded contract.
    let n = unsafe { read_cstr(name) };
    match ctx.get_varying_location_nv(program, &n) {
        Ok(l) => l,
        Err(e) => {
            ctx.error(e);
            -1
        }
    }
}

/// `glGetActiveVaryingNV`.
///
/// # Safety
/// `name` is null or points to `buf_size` writable bytes; `length`, `size` and `type_` are null or writable.
pub unsafe fn glGetActiveVaryingNV(
    ctx: &mut Context,
    program: GLuint,
    index: GLuint,
    buf_size: GLsizei,
    length: *mut GLsizei,
    size: *mut GLsizei,
    type_: *mut GLenum,
    name: *mut GLchar,
) {
    if buf_size < 0 {
        return ctx.error(GlError::invalid_value("glGetActiveVaryingNV: bufSize < 0"));
    }
    match ctx.get_active_varying_nv(program, index) {
        Ok(v) => {
            // SAFETY: forwarded contract.
            unsafe {
                write_cstr(&v.name, buf_size, length, name);
                if !size.is_null() {
                    size.write(v.size);
                }
                if !type_.is_null() {
                    type_.write(v.ty);
                }
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetTransformFeedbackVaryingNV`.
///
/// # Safety
/// `location` is null or points to one writable `GLint`.
pub unsafe fn glGetTransformFeedbackVaryingNV(ctx: &mut Context, program: GLuint, index: GLuint, location: *mut GLint) {
    match ctx.get_transform_feedback_varying_nv(program, index) {
        // SAFETY: forwarded contract.
        Ok(l) => unsafe {
            if !location.is_null() {
                location.write(l);
            }
        },
        Err(e) => ctx.error(e),
    }
}

/// `glTransformFeedbackVaryingsNV`.
///
/// # Safety
/// `locations` is null or points to `count` readable `GLint`s.
pub unsafe fn glTransformFeedbackVaryingsNV(ctx: &mut Context, program: GLuint, count: GLsizei, locations: *const GLint, buffer_mode: GLenum) {
    if count < 0 {
        return ctx.error(GlError::invalid_value("glTransformFeedbackVaryingsNV: count < 0"));
    }
    let locs: &[GLint] = if locations.is_null() || count == 0 {
        &[]
    } else {
        // SAFETY: the caller guarantees `count` readable values.
        unsafe { slice::from_raw_parts(locations, count as usize) }
    };
    let r = ctx.transform_feedback_varyings_nv(program, locs, buffer_mode);
    ctx.record(r);
}
