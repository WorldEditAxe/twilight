//! Program introspection (GL 4.6 sections 7.3.1 and 7.6): active attributes, uniforms and blocks, and the program
//! interface query API.

use std::slice;

use gl_core::enums::GL_INVALID_INDEX;
use gl_core::types::*;
use gl_core::{Context, GlError, GlResult};

use super::shaders::{c_string, write_string};

/// Writes `v` to `out` (the GL contract gives room for every value); null does nothing.
///
/// # Safety
/// `out` is null or points to room for `v.len()` values.
unsafe fn write_slice<T: Copy>(out: *mut T, v: &[T]) {
    if !out.is_null() && !v.is_empty() {
        // SAFETY: the caller guarantees room for the values.
        unsafe { slice::from_raw_parts_mut(out, v.len()) }.copy_from_slice(v);
    }
}

/// A name argument (`NUL` terminated; null reads as the empty string).
///
/// # Safety
/// `name` is null or a NUL-terminated string.
unsafe fn name_arg(name: *const GLchar) -> String {
    // SAFETY: forwarded contract.
    unsafe { c_string(name) }.unwrap_or_default()
}

/// A result that is an `i32` location / value with `default` after an error.
fn or_default<T>(ctx: &mut Context, r: GlResult<T>, default: T) -> T {
    match r {
        Ok(v) => v,
        Err(e) => {
            ctx.error(e);
            default
        }
    }
}

/// `glGetAttribLocation`.
///
/// # Safety
/// `name` is a NUL-terminated string.
pub unsafe fn glGetAttribLocation(ctx: &mut Context, program: GLuint, name: *const GLchar) -> GLint {
    // SAFETY: forwarded contract.
    let n = unsafe { name_arg(name) };
    let r = ctx.get_attrib_location(program, &n);
    or_default(ctx, r, -1)
}

/// `glGetActiveAttrib`.
///
/// # Safety
/// `name` is null or points to `bufSize` writable bytes; `length`, `size` and `type_` are null or writable.
pub unsafe fn glGetActiveAttrib(ctx: &mut Context, program: GLuint, index: GLuint, buf_size: GLsizei, length: *mut GLsizei, size: *mut GLint, type_: *mut GLenum, name: *mut GLchar) {
    let r = ctx.get_active_attrib(program, index);
    // SAFETY: forwarded contract.
    unsafe { write_active(ctx, r, buf_size, length, size, type_, name) }
}

/// Writes an `ActiveInfo` (name / size / type) result.
///
/// # Safety
/// As [`glGetActiveAttrib`].
unsafe fn write_active(ctx: &mut Context, r: GlResult<gl_core::programs::interface::ActiveInfo>, buf_size: GLsizei, length: *mut GLsizei, size: *mut GLint, type_: *mut GLenum, name: *mut GLchar) {
    match r {
        Ok(a) => {
            if buf_size < 0 {
                return ctx.error(GlError::invalid_value("bufSize < 0"));
            }
            if !size.is_null() {
                // SAFETY: the caller guarantees `size` is writable when not null.
                unsafe { *size = a.size };
            }
            if !type_.is_null() {
                // SAFETY: the caller guarantees `type_` is writable when not null.
                unsafe { *type_ = a.ty };
            }
            // SAFETY: forwarded contract.
            unsafe { write_string(ctx, &a.name, buf_size, length, name) }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetFragDataLocation`.
///
/// # Safety
/// `name` is a NUL-terminated string.
pub unsafe fn glGetFragDataLocation(ctx: &mut Context, program: GLuint, name: *const GLchar) -> GLint {
    // SAFETY: forwarded contract.
    let n = unsafe { name_arg(name) };
    let r = ctx.get_frag_data_location(program, &n);
    or_default(ctx, r, -1)
}

/// `glGetFragDataIndex`.
///
/// # Safety
/// `name` is a NUL-terminated string.
pub unsafe fn glGetFragDataIndex(ctx: &mut Context, program: GLuint, name: *const GLchar) -> GLint {
    // SAFETY: forwarded contract.
    let n = unsafe { name_arg(name) };
    let r = ctx.get_frag_data_index(program, &n);
    or_default(ctx, r, -1)
}

/// `glGetUniformLocation`.
///
/// # Safety
/// `name` is a NUL-terminated string.
pub unsafe fn glGetUniformLocation(ctx: &mut Context, program: GLuint, name: *const GLchar) -> GLint {
    // SAFETY: forwarded contract.
    let n = unsafe { name_arg(name) };
    let r = ctx.get_uniform_location(program, &n);
    or_default(ctx, r, -1)
}

/// `glGetActiveUniform`.
///
/// # Safety
/// `name` is null or points to `bufSize` writable bytes; `length`, `size` and `type_` are null or writable.
pub unsafe fn glGetActiveUniform(ctx: &mut Context, program: GLuint, index: GLuint, buf_size: GLsizei, length: *mut GLsizei, size: *mut GLint, type_: *mut GLenum, name: *mut GLchar) {
    let r = ctx.get_active_uniform(program, index);
    // SAFETY: forwarded contract.
    unsafe { write_active(ctx, r, buf_size, length, size, type_, name) }
}

/// `glGetActiveUniformName`.
///
/// # Safety
/// `uniform_name` is null or points to `bufSize` writable bytes; `length` is null or writable.
pub unsafe fn glGetActiveUniformName(ctx: &mut Context, program: GLuint, uniform_index: GLuint, buf_size: GLsizei, length: *mut GLsizei, uniform_name: *mut GLchar) {
    match ctx.get_active_uniform_name(program, uniform_index) {
        // SAFETY: forwarded contract.
        Ok(s) => unsafe { write_string(ctx, &s, buf_size, length, uniform_name) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetUniformIndices`.
///
/// # Safety
/// `uniform_names` points to `uniformCount` NUL-terminated strings; `uniform_indices` is null or has room for
/// `uniformCount` indices.
pub unsafe fn glGetUniformIndices(ctx: &mut Context, program: GLuint, uniform_count: GLsizei, uniform_names: *const *const GLchar, uniform_indices: *mut GLuint) {
    let names: Vec<String> = if uniform_names.is_null() || uniform_count <= 0 {
        Vec::new()
    } else {
        // SAFETY: the caller guarantees `uniformCount` string pointers.
        unsafe { slice::from_raw_parts(uniform_names, uniform_count as usize) }
            .iter()
            // SAFETY: each pointer is a NUL-terminated string.
            .map(|p| unsafe { name_arg(*p) })
            .collect()
    };
    match ctx.get_uniform_indices(program, uniform_count, &names) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_slice(uniform_indices, &v) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetActiveUniformsiv`.
///
/// # Safety
/// `uniform_indices` points to `uniformCount` indices; `params` is null or has room for `uniformCount` values.
pub unsafe fn glGetActiveUniformsiv(ctx: &mut Context, program: GLuint, uniform_count: GLsizei, uniform_indices: *const GLuint, pname: GLenum, params: *mut GLint) {
    let idx: &[GLuint] = if uniform_indices.is_null() || uniform_count <= 0 {
        &[]
    } else {
        // SAFETY: the caller guarantees `uniformCount` indices.
        unsafe { slice::from_raw_parts(uniform_indices, uniform_count as usize) }
    };
    match ctx.get_active_uniforms_iv(program, uniform_count, idx, pname) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_slice(params, &v) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetUniformBlockIndex`.
///
/// # Safety
/// `uniform_block_name` is a NUL-terminated string.
pub unsafe fn glGetUniformBlockIndex(ctx: &mut Context, program: GLuint, uniform_block_name: *const GLchar) -> GLuint {
    // SAFETY: forwarded contract.
    let n = unsafe { name_arg(uniform_block_name) };
    let r = ctx.get_uniform_block_index(program, &n);
    or_default(ctx, r, GL_INVALID_INDEX)
}

/// `glGetActiveUniformBlockName`.
///
/// # Safety
/// `uniform_block_name` is null or points to `bufSize` writable bytes; `length` is null or writable.
pub unsafe fn glGetActiveUniformBlockName(ctx: &mut Context, program: GLuint, uniform_block_index: GLuint, buf_size: GLsizei, length: *mut GLsizei, uniform_block_name: *mut GLchar) {
    match ctx.get_active_uniform_block_name(program, uniform_block_index) {
        // SAFETY: forwarded contract.
        Ok(s) => unsafe { write_string(ctx, &s, buf_size, length, uniform_block_name) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetActiveUniformBlockiv`.
///
/// # Safety
/// `params` is null or has room for the values of `pname` (`GL_UNIFORM_BLOCK_ACTIVE_UNIFORMS` of them for
/// `GL_UNIFORM_BLOCK_ACTIVE_UNIFORM_INDICES`, else one).
pub unsafe fn glGetActiveUniformBlockiv(ctx: &mut Context, program: GLuint, uniform_block_index: GLuint, pname: GLenum, params: *mut GLint) {
    match ctx.get_active_uniform_block_iv(program, uniform_block_index, pname) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_slice(params, &v) },
        Err(e) => ctx.error(e),
    }
}

/// `glUniformBlockBinding`.
pub fn glUniformBlockBinding(ctx: &mut Context, program: GLuint, uniform_block_index: GLuint, uniform_block_binding: GLuint) {
    let r = ctx.uniform_block_binding(program, uniform_block_index, uniform_block_binding);
    ctx.record(r);
}

/// `glShaderStorageBlockBinding`.
pub fn glShaderStorageBlockBinding(ctx: &mut Context, program: GLuint, storage_block_index: GLuint, storage_block_binding: GLuint) {
    let r = ctx.shader_storage_block_binding(program, storage_block_index, storage_block_binding);
    ctx.record(r);
}

/// `glGetActiveAtomicCounterBufferiv`.
///
/// # Safety
/// `params` is null or has room for the values of `pname` (one, or `..._ACTIVE_ATOMIC_COUNTERS` for the indices).
pub unsafe fn glGetActiveAtomicCounterBufferiv(ctx: &mut Context, program: GLuint, buffer_index: GLuint, pname: GLenum, params: *mut GLint) {
    match ctx.get_active_atomic_counter_buffer_iv(program, buffer_index, pname) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_slice(params, &v) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetProgramInterfaceiv`.
///
/// # Safety
/// `params` is null or points to one `GLint`.
pub unsafe fn glGetProgramInterfaceiv(ctx: &mut Context, program: GLuint, program_interface: GLenum, pname: GLenum, params: *mut GLint) {
    match ctx.get_program_interface_iv(program, program_interface, pname) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_slice(params, &[v]) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetProgramResourceIndex`.
///
/// # Safety
/// `name` is a NUL-terminated string.
pub unsafe fn glGetProgramResourceIndex(ctx: &mut Context, program: GLuint, program_interface: GLenum, name: *const GLchar) -> GLuint {
    // SAFETY: forwarded contract.
    let n = unsafe { name_arg(name) };
    let r = ctx.get_program_resource_index(program, program_interface, &n);
    or_default(ctx, r, GL_INVALID_INDEX)
}

/// `glGetProgramResourceName`.
///
/// # Safety
/// `name` is null or points to `bufSize` writable bytes; `length` is null or writable.
pub unsafe fn glGetProgramResourceName(ctx: &mut Context, program: GLuint, program_interface: GLenum, index: GLuint, buf_size: GLsizei, length: *mut GLsizei, name: *mut GLchar) {
    match ctx.get_program_resource_name(program, program_interface, index) {
        // SAFETY: forwarded contract.
        Ok(s) => unsafe { write_string(ctx, &s, buf_size, length, name) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetProgramResourceiv`.
///
/// # Safety
/// `props` points to `propCount` property enums; `params` is null or has room for `bufSize` values; `length` is null
/// or writable.
pub unsafe fn glGetProgramResourceiv(ctx: &mut Context, program: GLuint, program_interface: GLenum, index: GLuint, prop_count: GLsizei, props: *const GLenum, count: GLsizei, length: *mut GLsizei, params: *mut GLint) {
    let p: &[GLenum] = if props.is_null() || prop_count <= 0 {
        &[]
    } else {
        // SAFETY: the caller guarantees `propCount` property enums.
        unsafe { slice::from_raw_parts(props, prop_count as usize) }
    };
    match ctx.get_program_resource_iv(program, program_interface, index, prop_count, p) {
        Ok(v) => {
            if count < 0 {
                return ctx.error(GlError::invalid_value("glGetProgramResourceiv: bufSize < 0"));
            }
            let n = v.len().min(count as usize);
            // SAFETY: the caller guarantees room for `bufSize` values.
            unsafe { write_slice(params, &v[..n]) };
            if !length.is_null() {
                // SAFETY: the caller guarantees `length` is writable when not null.
                unsafe { *length = n as GLsizei };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetProgramResourceLocation`.
///
/// # Safety
/// `name` is a NUL-terminated string.
pub unsafe fn glGetProgramResourceLocation(ctx: &mut Context, program: GLuint, program_interface: GLenum, name: *const GLchar) -> GLint {
    // SAFETY: forwarded contract.
    let n = unsafe { name_arg(name) };
    let r = ctx.get_program_resource_location(program, program_interface, &n);
    or_default(ctx, r, -1)
}

/// `glGetProgramResourceLocationIndex`.
///
/// # Safety
/// `name` is a NUL-terminated string.
pub unsafe fn glGetProgramResourceLocationIndex(ctx: &mut Context, program: GLuint, program_interface: GLenum, name: *const GLchar) -> GLint {
    // SAFETY: forwarded contract.
    let n = unsafe { name_arg(name) };
    let r = ctx.get_program_resource_location_index(program, program_interface, &n);
    or_default(ctx, r, -1)
}
