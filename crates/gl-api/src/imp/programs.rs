//! Program objects (GL 4.6 section 7.3), linking, `glUseProgram` and the ARB_shader_objects handle API.

use std::slice;

use gl_core::types::*;
use gl_core::{Context, GlError};

use super::shaders::{c_string, write_iv, write_string};

/// `glCreateProgram`.
pub fn glCreateProgram(ctx: &mut Context) -> GLuint {
    ctx.create_program()
}

/// `glDeleteProgram`.
pub fn glDeleteProgram(ctx: &mut Context, program: GLuint) {
    let r = ctx.delete_program(program);
    ctx.record(r);
}

/// `glIsProgram`.
pub fn glIsProgram(ctx: &mut Context, program: GLuint) -> GLboolean {
    GLboolean::from(ctx.is_program(program))
}

/// `glAttachShader`.
pub fn glAttachShader(ctx: &mut Context, program: GLuint, shader: GLuint) {
    let r = ctx.attach_shader(program, shader);
    ctx.record(r);
}

/// `glDetachShader`.
pub fn glDetachShader(ctx: &mut Context, program: GLuint, shader: GLuint) {
    let r = ctx.detach_shader(program, shader);
    ctx.record(r);
}

/// `glGetAttachedShaders`.
///
/// # Safety
/// `shaders` is null or points to room for `maxCount` names; `count` is null or writable.
pub unsafe fn glGetAttachedShaders(ctx: &mut Context, program: GLuint, max_count: GLsizei, count: *mut GLsizei, shaders: *mut GLuint) {
    // SAFETY: forwarded contract.
    unsafe { write_attached(ctx, program, max_count, count, shaders, "glGetAttachedShaders") };
}

/// # Safety
/// As `glGetAttachedShaders`.
unsafe fn write_attached(ctx: &mut Context, program: GLuint, max_count: GLsizei, count: *mut GLsizei, shaders: *mut GLuint, func: &str) {
    match ctx.get_attached_shaders(program) {
        Ok(v) => {
            if max_count < 0 {
                return ctx.error(GlError::invalid_value(format!("{func}: maxCount < 0")));
            }
            let n = v.len().min(max_count as usize);
            if !shaders.is_null() {
                // SAFETY: the caller guarantees room for `maxCount` names.
                unsafe { slice::from_raw_parts_mut(shaders, n) }.copy_from_slice(&v[..n]);
            }
            if !count.is_null() {
                // SAFETY: the caller guarantees `count` is writable when not null.
                unsafe { *count = n as GLsizei };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glBindAttribLocation`.
///
/// # Safety
/// `name` is a NUL-terminated string.
pub unsafe fn glBindAttribLocation(ctx: &mut Context, program: GLuint, index: GLuint, name: *const GLchar) {
    // SAFETY: the caller guarantees a NUL-terminated name.
    let n = unsafe { c_string(name) }.unwrap_or_default();
    let r = ctx.bind_attrib_location(program, index, &n);
    ctx.record(r);
}

/// `glBindFragDataLocation`.
///
/// # Safety
/// `name` is a NUL-terminated string.
pub unsafe fn glBindFragDataLocation(ctx: &mut Context, program: GLuint, color: GLuint, name: *const GLchar) {
    // SAFETY: the caller guarantees a NUL-terminated name.
    let n = unsafe { c_string(name) }.unwrap_or_default();
    let r = ctx.bind_frag_data_location(program, color, &n);
    ctx.record(r);
}

/// `glBindFragDataLocationIndexed`.
///
/// # Safety
/// `name` is a NUL-terminated string.
pub unsafe fn glBindFragDataLocationIndexed(ctx: &mut Context, program: GLuint, color_number: GLuint, index: GLuint, name: *const GLchar) {
    // SAFETY: the caller guarantees a NUL-terminated name.
    let n = unsafe { c_string(name) }.unwrap_or_default();
    let r = ctx.bind_frag_data_location_indexed(program, color_number, index, &n);
    ctx.record(r);
}

/// `glProgramParameteri`.
pub fn glProgramParameteri(ctx: &mut Context, program: GLuint, pname: GLenum, value: GLint) {
    let r = ctx.program_parameteri(program, pname, value);
    ctx.record(r);
}

/// `glValidateProgram`.
pub fn glValidateProgram(ctx: &mut Context, program: GLuint) {
    let r = ctx.validate_program(program);
    ctx.record(r);
}

/// `glGetProgramiv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname` (three for `GL_COMPUTE_WORK_GROUP_SIZE`, else one).
pub unsafe fn glGetProgramiv(ctx: &mut Context, program: GLuint, pname: GLenum, params: *mut GLint) {
    let r = ctx.get_program_iv(program, pname);
    // SAFETY: forwarded contract.
    unsafe { write_iv(ctx, r, params) }
}

/// `glGetProgramInfoLog`.
///
/// # Safety
/// `info_log` is null or points to `bufSize` writable bytes; `length` is null or writable.
pub unsafe fn glGetProgramInfoLog(ctx: &mut Context, program: GLuint, buf_size: GLsizei, length: *mut GLsizei, info_log: *mut GLchar) {
    match ctx.get_program_info_log(program) {
        // SAFETY: forwarded contract.
        Ok(s) => unsafe { write_string(ctx, &s, buf_size, length, info_log) },
        Err(e) => ctx.error(e),
    }
}

/// `glLinkProgram`.
pub fn glLinkProgram(ctx: &mut Context, program: GLuint) {
    let r = ctx.link_program(program);
    ctx.record(r);
}

/// `glUseProgram`.
pub fn glUseProgram(ctx: &mut Context, program: GLuint) {
    let r = ctx.use_program(program);
    ctx.record(r);
}

// -- GL_ARB_shader_objects (handles are the object names) -----------------------------------------------------------

/// `glDeleteObjectARB`.
pub fn glDeleteObjectARB(ctx: &mut Context, obj: u32) {
    let r = ctx.delete_object_arb(obj);
    ctx.record(r);
}

/// `glGetHandleARB`.
pub fn glGetHandleARB(ctx: &mut Context, pname: GLenum) -> u32 {
    match ctx.get_handle_arb(pname) {
        Ok(h) => h,
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

/// `glGetObjectParameterivARB`.
///
/// # Safety
/// `params` is null or points to room for the value of `pname`.
pub unsafe fn glGetObjectParameterivARB(ctx: &mut Context, obj: u32, pname: GLenum, params: *mut GLint) {
    let r = ctx.get_object_parameter_iv_arb(obj, pname);
    // SAFETY: forwarded contract.
    unsafe { write_iv(ctx, r, params) }
}

/// `glGetObjectParameterfvARB`.
///
/// # Safety
/// `params` is null or points to room for the value of `pname`.
pub unsafe fn glGetObjectParameterfvARB(ctx: &mut Context, obj: u32, pname: GLenum, params: *mut GLfloat) {
    let r = ctx.get_object_parameter_iv_arb(obj, pname);
    // SAFETY: forwarded contract.
    unsafe { super::textures::write_result(ctx, r, params, |v, o| v.write_f32(o)) }
}

/// `glGetInfoLogARB`.
///
/// # Safety
/// `info_log` is null or points to `maxLength` writable bytes; `length` is null or writable.
pub unsafe fn glGetInfoLogARB(ctx: &mut Context, obj: u32, max_length: GLsizei, length: *mut GLsizei, info_log: *mut GLchar) {
    match ctx.get_info_log_arb(obj) {
        // SAFETY: forwarded contract.
        Ok(s) => unsafe { write_string(ctx, &s, max_length, length, info_log) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetAttachedObjectsARB`.
///
/// # Safety
/// `obj` is null or points to room for `maxCount` handles; `count` is null or writable.
pub unsafe fn glGetAttachedObjectsARB(ctx: &mut Context, container: u32, max_count: GLsizei, count: *mut GLsizei, obj: *mut u32) {
    // SAFETY: forwarded contract.
    unsafe { write_attached(ctx, container, max_count, count, obj, "glGetAttachedObjectsARB") };
}
