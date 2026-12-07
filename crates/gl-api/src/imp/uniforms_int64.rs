//! GL_ARB_gpu_shader_int64: 64-bit integer uniforms (the queries are in `uniform_queries.rs`).

use gl_core::programs::uniforms::UniformValues;
use gl_core::types::*;
use gl_core::Context;

use super::uniforms::values;

/// `glUniform1i64ARB`.
pub fn glUniform1i64ARB(ctx: &mut Context, location: GLint, v0: GLint64) {
    let r = ctx.uniform(location, 1, UniformValues::I64(&[v0]), 1, "glUniform1i64ARB");
    ctx.record(r);
}

/// `glUniform1i64vARB`.
///
/// # Safety
/// `value` is null or points to `count` * 1 values.
pub unsafe fn glUniform1i64vARB(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLint64) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 1) };
    let r = ctx.uniform(location, count, UniformValues::I64(v), 1, "glUniform1i64vARB");
    ctx.record(r);
}

/// `glUniform2i64ARB`.
pub fn glUniform2i64ARB(ctx: &mut Context, location: GLint, v0: GLint64, v1: GLint64) {
    let r = ctx.uniform(location, 1, UniformValues::I64(&[v0, v1]), 2, "glUniform2i64ARB");
    ctx.record(r);
}

/// `glUniform2i64vARB`.
///
/// # Safety
/// `value` is null or points to `count` * 2 values.
pub unsafe fn glUniform2i64vARB(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLint64) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 2) };
    let r = ctx.uniform(location, count, UniformValues::I64(v), 2, "glUniform2i64vARB");
    ctx.record(r);
}

/// `glUniform3i64ARB`.
pub fn glUniform3i64ARB(ctx: &mut Context, location: GLint, v0: GLint64, v1: GLint64, v2: GLint64) {
    let r = ctx.uniform(location, 1, UniformValues::I64(&[v0, v1, v2]), 3, "glUniform3i64ARB");
    ctx.record(r);
}

/// `glUniform3i64vARB`.
///
/// # Safety
/// `value` is null or points to `count` * 3 values.
pub unsafe fn glUniform3i64vARB(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLint64) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 3) };
    let r = ctx.uniform(location, count, UniformValues::I64(v), 3, "glUniform3i64vARB");
    ctx.record(r);
}

/// `glUniform4i64ARB`.
pub fn glUniform4i64ARB(ctx: &mut Context, location: GLint, v0: GLint64, v1: GLint64, v2: GLint64, v3: GLint64) {
    let r = ctx.uniform(location, 1, UniformValues::I64(&[v0, v1, v2, v3]), 4, "glUniform4i64ARB");
    ctx.record(r);
}

/// `glUniform4i64vARB`.
///
/// # Safety
/// `value` is null or points to `count` * 4 values.
pub unsafe fn glUniform4i64vARB(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLint64) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 4) };
    let r = ctx.uniform(location, count, UniformValues::I64(v), 4, "glUniform4i64vARB");
    ctx.record(r);
}

/// `glUniform1ui64ARB`.
pub fn glUniform1ui64ARB(ctx: &mut Context, location: GLint, v0: GLuint64) {
    let r = ctx.uniform(location, 1, UniformValues::U64(&[v0]), 1, "glUniform1ui64ARB");
    ctx.record(r);
}

/// `glUniform1ui64vARB`.
///
/// # Safety
/// `value` is null or points to `count` * 1 values.
pub unsafe fn glUniform1ui64vARB(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLuint64) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 1) };
    let r = ctx.uniform(location, count, UniformValues::U64(v), 1, "glUniform1ui64vARB");
    ctx.record(r);
}

/// `glUniform2ui64ARB`.
pub fn glUniform2ui64ARB(ctx: &mut Context, location: GLint, v0: GLuint64, v1: GLuint64) {
    let r = ctx.uniform(location, 1, UniformValues::U64(&[v0, v1]), 2, "glUniform2ui64ARB");
    ctx.record(r);
}

/// `glUniform2ui64vARB`.
///
/// # Safety
/// `value` is null or points to `count` * 2 values.
pub unsafe fn glUniform2ui64vARB(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLuint64) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 2) };
    let r = ctx.uniform(location, count, UniformValues::U64(v), 2, "glUniform2ui64vARB");
    ctx.record(r);
}

/// `glUniform3ui64ARB`.
pub fn glUniform3ui64ARB(ctx: &mut Context, location: GLint, v0: GLuint64, v1: GLuint64, v2: GLuint64) {
    let r = ctx.uniform(location, 1, UniformValues::U64(&[v0, v1, v2]), 3, "glUniform3ui64ARB");
    ctx.record(r);
}

/// `glUniform3ui64vARB`.
///
/// # Safety
/// `value` is null or points to `count` * 3 values.
pub unsafe fn glUniform3ui64vARB(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLuint64) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 3) };
    let r = ctx.uniform(location, count, UniformValues::U64(v), 3, "glUniform3ui64vARB");
    ctx.record(r);
}

/// `glUniform4ui64ARB`.
pub fn glUniform4ui64ARB(ctx: &mut Context, location: GLint, v0: GLuint64, v1: GLuint64, v2: GLuint64, v3: GLuint64) {
    let r = ctx.uniform(location, 1, UniformValues::U64(&[v0, v1, v2, v3]), 4, "glUniform4ui64ARB");
    ctx.record(r);
}

/// `glUniform4ui64vARB`.
///
/// # Safety
/// `value` is null or points to `count` * 4 values.
pub unsafe fn glUniform4ui64vARB(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLuint64) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 4) };
    let r = ctx.uniform(location, count, UniformValues::U64(v), 4, "glUniform4ui64vARB");
    ctx.record(r);
}

/// `glProgramUniform1i64ARB`.
pub fn glProgramUniform1i64ARB(ctx: &mut Context, program: GLuint, location: GLint, v0: GLint64) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::I64(&[v0]), 1, "glProgramUniform1i64ARB");
    ctx.record(r);
}

/// `glProgramUniform1i64vARB`.
///
/// # Safety
/// `value` is null or points to `count` * 1 values.
pub unsafe fn glProgramUniform1i64vARB(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLint64) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 1) };
    let r = ctx.program_uniform(program, location, count, UniformValues::I64(v), 1, "glProgramUniform1i64vARB");
    ctx.record(r);
}

/// `glProgramUniform2i64ARB`.
pub fn glProgramUniform2i64ARB(ctx: &mut Context, program: GLuint, location: GLint, v0: GLint64, v1: GLint64) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::I64(&[v0, v1]), 2, "glProgramUniform2i64ARB");
    ctx.record(r);
}

/// `glProgramUniform2i64vARB`.
///
/// # Safety
/// `value` is null or points to `count` * 2 values.
pub unsafe fn glProgramUniform2i64vARB(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLint64) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 2) };
    let r = ctx.program_uniform(program, location, count, UniformValues::I64(v), 2, "glProgramUniform2i64vARB");
    ctx.record(r);
}

/// `glProgramUniform3i64ARB`.
pub fn glProgramUniform3i64ARB(ctx: &mut Context, program: GLuint, location: GLint, v0: GLint64, v1: GLint64, v2: GLint64) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::I64(&[v0, v1, v2]), 3, "glProgramUniform3i64ARB");
    ctx.record(r);
}

/// `glProgramUniform3i64vARB`.
///
/// # Safety
/// `value` is null or points to `count` * 3 values.
pub unsafe fn glProgramUniform3i64vARB(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLint64) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 3) };
    let r = ctx.program_uniform(program, location, count, UniformValues::I64(v), 3, "glProgramUniform3i64vARB");
    ctx.record(r);
}

/// `glProgramUniform4i64ARB`.
pub fn glProgramUniform4i64ARB(ctx: &mut Context, program: GLuint, location: GLint, v0: GLint64, v1: GLint64, v2: GLint64, v3: GLint64) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::I64(&[v0, v1, v2, v3]), 4, "glProgramUniform4i64ARB");
    ctx.record(r);
}

/// `glProgramUniform4i64vARB`.
///
/// # Safety
/// `value` is null or points to `count` * 4 values.
pub unsafe fn glProgramUniform4i64vARB(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLint64) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 4) };
    let r = ctx.program_uniform(program, location, count, UniformValues::I64(v), 4, "glProgramUniform4i64vARB");
    ctx.record(r);
}

/// `glProgramUniform1ui64ARB`.
pub fn glProgramUniform1ui64ARB(ctx: &mut Context, program: GLuint, location: GLint, v0: GLuint64) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::U64(&[v0]), 1, "glProgramUniform1ui64ARB");
    ctx.record(r);
}

/// `glProgramUniform1ui64vARB`.
///
/// # Safety
/// `value` is null or points to `count` * 1 values.
pub unsafe fn glProgramUniform1ui64vARB(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLuint64) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 1) };
    let r = ctx.program_uniform(program, location, count, UniformValues::U64(v), 1, "glProgramUniform1ui64vARB");
    ctx.record(r);
}

/// `glProgramUniform2ui64ARB`.
pub fn glProgramUniform2ui64ARB(ctx: &mut Context, program: GLuint, location: GLint, v0: GLuint64, v1: GLuint64) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::U64(&[v0, v1]), 2, "glProgramUniform2ui64ARB");
    ctx.record(r);
}

/// `glProgramUniform2ui64vARB`.
///
/// # Safety
/// `value` is null or points to `count` * 2 values.
pub unsafe fn glProgramUniform2ui64vARB(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLuint64) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 2) };
    let r = ctx.program_uniform(program, location, count, UniformValues::U64(v), 2, "glProgramUniform2ui64vARB");
    ctx.record(r);
}

/// `glProgramUniform3ui64ARB`.
pub fn glProgramUniform3ui64ARB(ctx: &mut Context, program: GLuint, location: GLint, v0: GLuint64, v1: GLuint64, v2: GLuint64) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::U64(&[v0, v1, v2]), 3, "glProgramUniform3ui64ARB");
    ctx.record(r);
}

/// `glProgramUniform3ui64vARB`.
///
/// # Safety
/// `value` is null or points to `count` * 3 values.
pub unsafe fn glProgramUniform3ui64vARB(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLuint64) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 3) };
    let r = ctx.program_uniform(program, location, count, UniformValues::U64(v), 3, "glProgramUniform3ui64vARB");
    ctx.record(r);
}

/// `glProgramUniform4ui64ARB`.
pub fn glProgramUniform4ui64ARB(ctx: &mut Context, program: GLuint, location: GLint, v0: GLuint64, v1: GLuint64, v2: GLuint64, v3: GLuint64) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::U64(&[v0, v1, v2, v3]), 4, "glProgramUniform4ui64ARB");
    ctx.record(r);
}

/// `glProgramUniform4ui64vARB`.
///
/// # Safety
/// `value` is null or points to `count` * 4 values.
pub unsafe fn glProgramUniform4ui64vARB(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLuint64) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 4) };
    let r = ctx.program_uniform(program, location, count, UniformValues::U64(v), 4, "glProgramUniform4ui64vARB");
    ctx.record(r);
}
