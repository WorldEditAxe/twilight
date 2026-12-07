//! Program pipelines (GL 4.6 section 7.4), program binaries (section 7.5), glCreateShaderProgramv and
//! EXT_separate_shader_objects.

use std::ffi::c_void;
use std::slice;

use gl_core::types::*;
use gl_core::{Context, GlError};

use super::shaders::{c_string, string_array, write_string};

/// Writes generated names (`gen` / `create`); null does nothing.
///
/// # Safety
/// `out` is null or points to room for the names.
unsafe fn write_names(ctx: &mut Context, r: Result<Vec<u32>, GlError>, out: *mut GLuint) {
    match r {
        Ok(v) => {
            if !out.is_null() && !v.is_empty() {
                // SAFETY: the caller guarantees room for `n` names.
                unsafe { slice::from_raw_parts_mut(out, v.len()) }.copy_from_slice(&v);
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGenProgramPipelines`.
///
/// # Safety
/// `pipelines` is null or points to room for `n` names.
pub unsafe fn glGenProgramPipelines(ctx: &mut Context, n: GLsizei, pipelines: *mut GLuint) {
    let r = ctx.gen_program_pipelines(n);
    // SAFETY: forwarded contract.
    unsafe { write_names(ctx, r, pipelines) }
}

/// `glCreateProgramPipelines`.
///
/// # Safety
/// `pipelines` is null or points to room for `n` names.
pub unsafe fn glCreateProgramPipelines(ctx: &mut Context, n: GLsizei, pipelines: *mut GLuint) {
    let r = ctx.create_program_pipelines(n);
    // SAFETY: forwarded contract.
    unsafe { write_names(ctx, r, pipelines) }
}

/// `glDeleteProgramPipelines`.
///
/// # Safety
/// `pipelines` is null or points to `n` names.
pub unsafe fn glDeleteProgramPipelines(ctx: &mut Context, n: GLsizei, pipelines: *const GLuint) {
    let names: &[GLuint] = if pipelines.is_null() || n <= 0 {
        &[]
    } else {
        // SAFETY: the caller guarantees `n` names.
        unsafe { slice::from_raw_parts(pipelines, n as usize) }
    };
    let r = ctx.delete_program_pipelines(n, names);
    ctx.record(r);
}

/// `glIsProgramPipeline`.
pub fn glIsProgramPipeline(ctx: &mut Context, pipeline: GLuint) -> GLboolean {
    GLboolean::from(ctx.is_program_pipeline(pipeline))
}

/// `glBindProgramPipeline`.
pub fn glBindProgramPipeline(ctx: &mut Context, pipeline: GLuint) {
    let r = ctx.bind_program_pipeline(pipeline);
    ctx.record(r);
}

/// `glUseProgramStages`.
pub fn glUseProgramStages(ctx: &mut Context, pipeline: GLuint, stages: GLbitfield, program: GLuint) {
    let r = ctx.use_program_stages(pipeline, stages, program);
    ctx.record(r);
}

/// `glActiveShaderProgram`.
pub fn glActiveShaderProgram(ctx: &mut Context, pipeline: GLuint, program: GLuint) {
    let r = ctx.active_shader_program(pipeline, program);
    ctx.record(r);
}

/// `glGetProgramPipelineiv`.
///
/// # Safety
/// `params` is null or points to one `GLint`.
pub unsafe fn glGetProgramPipelineiv(ctx: &mut Context, pipeline: GLuint, pname: GLenum, params: *mut GLint) {
    match ctx.get_program_pipeline_iv(pipeline, pname) {
        Ok(v) => {
            if !params.is_null() {
                // SAFETY: the caller guarantees `params` is writable when not null.
                unsafe { *params = v };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glValidateProgramPipeline`.
pub fn glValidateProgramPipeline(ctx: &mut Context, pipeline: GLuint) {
    let r = ctx.validate_program_pipeline(pipeline);
    ctx.record(r);
}

/// `glGetProgramPipelineInfoLog`.
///
/// # Safety
/// `info_log` is null or points to `bufSize` writable bytes; `length` is null or writable.
pub unsafe fn glGetProgramPipelineInfoLog(ctx: &mut Context, pipeline: GLuint, buf_size: GLsizei, length: *mut GLsizei, info_log: *mut GLchar) {
    match ctx.get_program_pipeline_info_log(pipeline) {
        // SAFETY: forwarded contract.
        Ok(s) => unsafe { write_string(ctx, &s, buf_size, length, info_log) },
        Err(e) => ctx.error(e),
    }
}

// -- program binaries -------------------------------------------------------------------------------------------------

/// `glGetProgramBinary`.
///
/// # Safety
/// `binary` is null or points to `bufSize` writable bytes; `length` and `binary_format` are null or writable.
pub unsafe fn glGetProgramBinary(ctx: &mut Context, program: GLuint, buf_size: GLsizei, length: *mut GLsizei, binary_format: *mut GLenum, binary: *mut c_void) {
    match ctx.get_program_binary(program, buf_size) {
        Ok((format, bytes)) => {
            if !binary.is_null() {
                // SAFETY: the caller guarantees `bufSize` writable bytes, and `bytes.len() <= bufSize` was checked.
                unsafe { slice::from_raw_parts_mut(binary.cast::<u8>(), bytes.len()) }.copy_from_slice(&bytes);
            }
            if !length.is_null() {
                // SAFETY: the caller guarantees `length` is writable when not null.
                unsafe { *length = bytes.len() as GLsizei };
            }
            if !binary_format.is_null() {
                // SAFETY: the caller guarantees `binary_format` is writable when not null.
                unsafe { *binary_format = format };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glProgramBinary`.
///
/// # Safety
/// `binary` is null or points to `length` readable bytes.
pub unsafe fn glProgramBinary(ctx: &mut Context, program: GLuint, binary_format: GLenum, binary: *const c_void, length: GLsizei) {
    // SAFETY: the caller guarantees `length` readable bytes when the pointer is not null.
    let bin = if binary.is_null() || length <= 0 { &[][..] } else { unsafe { slice::from_raw_parts(binary.cast::<u8>(), length as usize) } };
    let r = ctx.program_binary(program, binary_format, bin, length);
    ctx.record(r);
}

// -- glCreateShaderProgramv and EXT_separate_shader_objects -----------------------------------------------------------

/// `glCreateShaderProgramv`.
///
/// # Safety
/// `strings` points to `count` NUL-terminated strings.
pub unsafe fn glCreateShaderProgramv(ctx: &mut Context, ty: GLenum, count: GLsizei, strings: *const *const GLchar) -> GLuint {
    // SAFETY: forwarded contract.
    let parts: Vec<String> = unsafe { string_array(strings, std::ptr::null(), count) }.into_iter().map(Option::unwrap_or_default).collect();
    match ctx.create_shader_programv(ty, count, &parts) {
        Ok(p) => p,
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

/// `glCreateShaderProgramEXT`.
///
/// # Safety
/// `string` is a NUL-terminated string.
pub unsafe fn glCreateShaderProgramEXT(ctx: &mut Context, ty: GLenum, string: *const GLchar) -> GLuint {
    // SAFETY: the caller guarantees a NUL-terminated string.
    let src = unsafe { c_string(string) }.unwrap_or_default();
    match ctx.create_shader_program_ext(ty, &src) {
        Ok(p) => p,
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

/// `glUseShaderProgramEXT`.
pub fn glUseShaderProgramEXT(ctx: &mut Context, ty: GLenum, program: GLuint) {
    let r = ctx.use_shader_program_ext(ty, program);
    ctx.record(r);
}

/// `glActiveProgramEXT`.
pub fn glActiveProgramEXT(ctx: &mut Context, program: GLuint) {
    let r = ctx.active_program_ext(program);
    ctx.record(r);
}
