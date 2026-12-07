//! ARB_shader_subroutine (GL 4.0 section 7.9): subroutine queries and selection.

use std::slice;

use gl_core::types::*;
use gl_core::Context;

use super::shaders::{c_string, write_string};

/// `glGetSubroutineUniformLocation`.
///
/// # Safety
/// `name` is a NUL-terminated string.
pub unsafe fn glGetSubroutineUniformLocation(ctx: &mut Context, program: GLuint, shadertype: GLenum, name: *const GLchar) -> GLint {
    // SAFETY: the caller guarantees a NUL-terminated name.
    let n = unsafe { c_string(name) }.unwrap_or_default();
    match ctx.get_subroutine_uniform_location(program, shadertype, &n) {
        Ok(l) => l,
        Err(e) => {
            ctx.error(e);
            -1
        }
    }
}

/// `glGetSubroutineIndex`.
///
/// # Safety
/// `name` is a NUL-terminated string.
pub unsafe fn glGetSubroutineIndex(ctx: &mut Context, program: GLuint, shadertype: GLenum, name: *const GLchar) -> GLuint {
    // SAFETY: the caller guarantees a NUL-terminated name.
    let n = unsafe { c_string(name) }.unwrap_or_default();
    match ctx.get_subroutine_index(program, shadertype, &n) {
        Ok(i) => i,
        Err(e) => {
            ctx.error(e);
            gl_core::enums::GL_INVALID_INDEX
        }
    }
}

/// `glGetActiveSubroutineUniformiv`.
///
/// # Safety
/// `values` is null or points to room for the values of `pname` (`GL_NUM_COMPATIBLE_SUBROUTINES` of them for
/// `GL_COMPATIBLE_SUBROUTINES`, else one).
pub unsafe fn glGetActiveSubroutineUniformiv(ctx: &mut Context, program: GLuint, shadertype: GLenum, index: GLuint, pname: GLenum, values: *mut GLint) {
    match ctx.get_active_subroutine_uniform_iv(program, shadertype, index, pname) {
        Ok(v) => {
            if !values.is_null() && !v.is_empty() {
                // SAFETY: the caller guarantees room for the values of `pname`.
                unsafe { slice::from_raw_parts_mut(values, v.len()) }.copy_from_slice(&v);
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetActiveSubroutineUniformName`.
///
/// # Safety
/// `name` is null or points to `bufSize` writable bytes; `length` is null or writable.
pub unsafe fn glGetActiveSubroutineUniformName(ctx: &mut Context, program: GLuint, shadertype: GLenum, index: GLuint, buf_size: GLsizei, length: *mut GLsizei, name: *mut GLchar) {
    match ctx.get_active_subroutine_uniform_name(program, shadertype, index) {
        // SAFETY: forwarded contract.
        Ok(s) => unsafe { write_string(ctx, &s, buf_size, length, name) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetActiveSubroutineName`.
///
/// # Safety
/// `name` is null or points to `bufSize` writable bytes; `length` is null or writable.
pub unsafe fn glGetActiveSubroutineName(ctx: &mut Context, program: GLuint, shadertype: GLenum, index: GLuint, buf_size: GLsizei, length: *mut GLsizei, name: *mut GLchar) {
    match ctx.get_active_subroutine_name(program, shadertype, index) {
        // SAFETY: forwarded contract.
        Ok(s) => unsafe { write_string(ctx, &s, buf_size, length, name) },
        Err(e) => ctx.error(e),
    }
}

/// `glUniformSubroutinesuiv`.
///
/// # Safety
/// `indices` is null or points to `count` indices.
pub unsafe fn glUniformSubroutinesuiv(ctx: &mut Context, shadertype: GLenum, count: GLsizei, indices: *const GLuint) {
    let v: &[GLuint] = if indices.is_null() || count <= 0 {
        &[]
    } else {
        // SAFETY: the caller guarantees `count` readable indices.
        unsafe { slice::from_raw_parts(indices, count as usize) }
    };
    let r = ctx.uniform_subroutines_uiv(shadertype, count, v);
    ctx.record(r);
}

/// `glGetUniformSubroutineuiv`.
///
/// # Safety
/// `params` is null or points to one `GLuint`.
pub unsafe fn glGetUniformSubroutineuiv(ctx: &mut Context, shadertype: GLenum, location: GLint, params: *mut GLuint) {
    match ctx.get_uniform_subroutine_uiv(shadertype, location) {
        Ok(v) => {
            if !params.is_null() {
                // SAFETY: the caller guarantees `params` is writable when not null.
                unsafe { *params = v };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetProgramStageiv`.
///
/// # Safety
/// `values` is null or points to one `GLint`.
pub unsafe fn glGetProgramStageiv(ctx: &mut Context, program: GLuint, shadertype: GLenum, pname: GLenum, values: *mut GLint) {
    match ctx.get_program_stage_iv(program, shadertype, pname) {
        Ok(v) => {
            if !values.is_null() {
                // SAFETY: the caller guarantees `values` is writable when not null.
                unsafe { *values = v };
            }
        }
        Err(e) => ctx.error(e),
    }
}
