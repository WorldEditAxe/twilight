//! `glProgramUniform*`: uniform values of a named program (GL 4.1, ARB_separate_shader_objects).

use gl_core::programs::uniforms::UniformValues;
use gl_core::types::*;
use gl_core::Context;

use super::uniforms::values;

/// `glProgramUniform1f`.
pub fn glProgramUniform1f(ctx: &mut Context, program: GLuint, location: GLint, v0: GLfloat) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::F32(&[v0]), 1, "glProgramUniform1f");
    ctx.record(r);
}

/// `glProgramUniform1fv`.
///
/// # Safety
/// `value` is null or points to `count` * 1 values.
pub unsafe fn glProgramUniform1fv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 1) };
    let r = ctx.program_uniform(program, location, count, UniformValues::F32(v), 1, "glProgramUniform1fv");
    ctx.record(r);
}

/// `glProgramUniform2f`.
pub fn glProgramUniform2f(ctx: &mut Context, program: GLuint, location: GLint, v0: GLfloat, v1: GLfloat) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::F32(&[v0, v1]), 2, "glProgramUniform2f");
    ctx.record(r);
}

/// `glProgramUniform2fv`.
///
/// # Safety
/// `value` is null or points to `count` * 2 values.
pub unsafe fn glProgramUniform2fv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 2) };
    let r = ctx.program_uniform(program, location, count, UniformValues::F32(v), 2, "glProgramUniform2fv");
    ctx.record(r);
}

/// `glProgramUniform3f`.
pub fn glProgramUniform3f(ctx: &mut Context, program: GLuint, location: GLint, v0: GLfloat, v1: GLfloat, v2: GLfloat) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::F32(&[v0, v1, v2]), 3, "glProgramUniform3f");
    ctx.record(r);
}

/// `glProgramUniform3fv`.
///
/// # Safety
/// `value` is null or points to `count` * 3 values.
pub unsafe fn glProgramUniform3fv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 3) };
    let r = ctx.program_uniform(program, location, count, UniformValues::F32(v), 3, "glProgramUniform3fv");
    ctx.record(r);
}

/// `glProgramUniform4f`.
pub fn glProgramUniform4f(ctx: &mut Context, program: GLuint, location: GLint, v0: GLfloat, v1: GLfloat, v2: GLfloat, v3: GLfloat) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::F32(&[v0, v1, v2, v3]), 4, "glProgramUniform4f");
    ctx.record(r);
}

/// `glProgramUniform4fv`.
///
/// # Safety
/// `value` is null or points to `count` * 4 values.
pub unsafe fn glProgramUniform4fv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 4) };
    let r = ctx.program_uniform(program, location, count, UniformValues::F32(v), 4, "glProgramUniform4fv");
    ctx.record(r);
}

/// `glProgramUniform1i`.
pub fn glProgramUniform1i(ctx: &mut Context, program: GLuint, location: GLint, v0: GLint) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::I32(&[v0]), 1, "glProgramUniform1i");
    ctx.record(r);
}

/// `glProgramUniform1iv`.
///
/// # Safety
/// `value` is null or points to `count` * 1 values.
pub unsafe fn glProgramUniform1iv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLint) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 1) };
    let r = ctx.program_uniform(program, location, count, UniformValues::I32(v), 1, "glProgramUniform1iv");
    ctx.record(r);
}

/// `glProgramUniform2i`.
pub fn glProgramUniform2i(ctx: &mut Context, program: GLuint, location: GLint, v0: GLint, v1: GLint) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::I32(&[v0, v1]), 2, "glProgramUniform2i");
    ctx.record(r);
}

/// `glProgramUniform2iv`.
///
/// # Safety
/// `value` is null or points to `count` * 2 values.
pub unsafe fn glProgramUniform2iv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLint) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 2) };
    let r = ctx.program_uniform(program, location, count, UniformValues::I32(v), 2, "glProgramUniform2iv");
    ctx.record(r);
}

/// `glProgramUniform3i`.
pub fn glProgramUniform3i(ctx: &mut Context, program: GLuint, location: GLint, v0: GLint, v1: GLint, v2: GLint) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::I32(&[v0, v1, v2]), 3, "glProgramUniform3i");
    ctx.record(r);
}

/// `glProgramUniform3iv`.
///
/// # Safety
/// `value` is null or points to `count` * 3 values.
pub unsafe fn glProgramUniform3iv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLint) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 3) };
    let r = ctx.program_uniform(program, location, count, UniformValues::I32(v), 3, "glProgramUniform3iv");
    ctx.record(r);
}

/// `glProgramUniform4i`.
pub fn glProgramUniform4i(ctx: &mut Context, program: GLuint, location: GLint, v0: GLint, v1: GLint, v2: GLint, v3: GLint) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::I32(&[v0, v1, v2, v3]), 4, "glProgramUniform4i");
    ctx.record(r);
}

/// `glProgramUniform4iv`.
///
/// # Safety
/// `value` is null or points to `count` * 4 values.
pub unsafe fn glProgramUniform4iv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLint) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 4) };
    let r = ctx.program_uniform(program, location, count, UniformValues::I32(v), 4, "glProgramUniform4iv");
    ctx.record(r);
}

/// `glProgramUniform1ui`.
pub fn glProgramUniform1ui(ctx: &mut Context, program: GLuint, location: GLint, v0: GLuint) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::U32(&[v0]), 1, "glProgramUniform1ui");
    ctx.record(r);
}

/// `glProgramUniform1uiv`.
///
/// # Safety
/// `value` is null or points to `count` * 1 values.
pub unsafe fn glProgramUniform1uiv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLuint) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 1) };
    let r = ctx.program_uniform(program, location, count, UniformValues::U32(v), 1, "glProgramUniform1uiv");
    ctx.record(r);
}

/// `glProgramUniform2ui`.
pub fn glProgramUniform2ui(ctx: &mut Context, program: GLuint, location: GLint, v0: GLuint, v1: GLuint) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::U32(&[v0, v1]), 2, "glProgramUniform2ui");
    ctx.record(r);
}

/// `glProgramUniform2uiv`.
///
/// # Safety
/// `value` is null or points to `count` * 2 values.
pub unsafe fn glProgramUniform2uiv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLuint) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 2) };
    let r = ctx.program_uniform(program, location, count, UniformValues::U32(v), 2, "glProgramUniform2uiv");
    ctx.record(r);
}

/// `glProgramUniform3ui`.
pub fn glProgramUniform3ui(ctx: &mut Context, program: GLuint, location: GLint, v0: GLuint, v1: GLuint, v2: GLuint) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::U32(&[v0, v1, v2]), 3, "glProgramUniform3ui");
    ctx.record(r);
}

/// `glProgramUniform3uiv`.
///
/// # Safety
/// `value` is null or points to `count` * 3 values.
pub unsafe fn glProgramUniform3uiv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLuint) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 3) };
    let r = ctx.program_uniform(program, location, count, UniformValues::U32(v), 3, "glProgramUniform3uiv");
    ctx.record(r);
}

/// `glProgramUniform4ui`.
pub fn glProgramUniform4ui(ctx: &mut Context, program: GLuint, location: GLint, v0: GLuint, v1: GLuint, v2: GLuint, v3: GLuint) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::U32(&[v0, v1, v2, v3]), 4, "glProgramUniform4ui");
    ctx.record(r);
}

/// `glProgramUniform4uiv`.
///
/// # Safety
/// `value` is null or points to `count` * 4 values.
pub unsafe fn glProgramUniform4uiv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLuint) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 4) };
    let r = ctx.program_uniform(program, location, count, UniformValues::U32(v), 4, "glProgramUniform4uiv");
    ctx.record(r);
}

/// `glProgramUniform1d`.
pub fn glProgramUniform1d(ctx: &mut Context, program: GLuint, location: GLint, v0: GLdouble) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::F64(&[v0]), 1, "glProgramUniform1d");
    ctx.record(r);
}

/// `glProgramUniform1dv`.
///
/// # Safety
/// `value` is null or points to `count` * 1 values.
pub unsafe fn glProgramUniform1dv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 1) };
    let r = ctx.program_uniform(program, location, count, UniformValues::F64(v), 1, "glProgramUniform1dv");
    ctx.record(r);
}

/// `glProgramUniform2d`.
pub fn glProgramUniform2d(ctx: &mut Context, program: GLuint, location: GLint, v0: GLdouble, v1: GLdouble) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::F64(&[v0, v1]), 2, "glProgramUniform2d");
    ctx.record(r);
}

/// `glProgramUniform2dv`.
///
/// # Safety
/// `value` is null or points to `count` * 2 values.
pub unsafe fn glProgramUniform2dv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 2) };
    let r = ctx.program_uniform(program, location, count, UniformValues::F64(v), 2, "glProgramUniform2dv");
    ctx.record(r);
}

/// `glProgramUniform3d`.
pub fn glProgramUniform3d(ctx: &mut Context, program: GLuint, location: GLint, v0: GLdouble, v1: GLdouble, v2: GLdouble) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::F64(&[v0, v1, v2]), 3, "glProgramUniform3d");
    ctx.record(r);
}

/// `glProgramUniform3dv`.
///
/// # Safety
/// `value` is null or points to `count` * 3 values.
pub unsafe fn glProgramUniform3dv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 3) };
    let r = ctx.program_uniform(program, location, count, UniformValues::F64(v), 3, "glProgramUniform3dv");
    ctx.record(r);
}

/// `glProgramUniform4d`.
pub fn glProgramUniform4d(ctx: &mut Context, program: GLuint, location: GLint, v0: GLdouble, v1: GLdouble, v2: GLdouble, v3: GLdouble) {
    let r = ctx.program_uniform(program, location, 1, UniformValues::F64(&[v0, v1, v2, v3]), 4, "glProgramUniform4d");
    ctx.record(r);
}

/// `glProgramUniform4dv`.
///
/// # Safety
/// `value` is null or points to `count` * 4 values.
pub unsafe fn glProgramUniform4dv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 4) };
    let r = ctx.program_uniform(program, location, count, UniformValues::F64(v), 4, "glProgramUniform4dv");
    ctx.record(r);
}

/// `glProgramUniformMatrix2fv`.
///
/// # Safety
/// `value` is null or points to `count` * 4 values.
pub unsafe fn glProgramUniformMatrix2fv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 4) };
    let r = ctx.program_uniform_matrix(program, location, count, transpose != 0, 2, 2, UniformValues::F32(v), "glProgramUniformMatrix2fv");
    ctx.record(r);
}

/// `glProgramUniformMatrix3fv`.
///
/// # Safety
/// `value` is null or points to `count` * 9 values.
pub unsafe fn glProgramUniformMatrix3fv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 9) };
    let r = ctx.program_uniform_matrix(program, location, count, transpose != 0, 3, 3, UniformValues::F32(v), "glProgramUniformMatrix3fv");
    ctx.record(r);
}

/// `glProgramUniformMatrix4fv`.
///
/// # Safety
/// `value` is null or points to `count` * 16 values.
pub unsafe fn glProgramUniformMatrix4fv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 16) };
    let r = ctx.program_uniform_matrix(program, location, count, transpose != 0, 4, 4, UniformValues::F32(v), "glProgramUniformMatrix4fv");
    ctx.record(r);
}

/// `glProgramUniformMatrix2x3fv`.
///
/// # Safety
/// `value` is null or points to `count` * 6 values.
pub unsafe fn glProgramUniformMatrix2x3fv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 6) };
    let r = ctx.program_uniform_matrix(program, location, count, transpose != 0, 2, 3, UniformValues::F32(v), "glProgramUniformMatrix2x3fv");
    ctx.record(r);
}

/// `glProgramUniformMatrix3x2fv`.
///
/// # Safety
/// `value` is null or points to `count` * 6 values.
pub unsafe fn glProgramUniformMatrix3x2fv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 6) };
    let r = ctx.program_uniform_matrix(program, location, count, transpose != 0, 3, 2, UniformValues::F32(v), "glProgramUniformMatrix3x2fv");
    ctx.record(r);
}

/// `glProgramUniformMatrix2x4fv`.
///
/// # Safety
/// `value` is null or points to `count` * 8 values.
pub unsafe fn glProgramUniformMatrix2x4fv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 8) };
    let r = ctx.program_uniform_matrix(program, location, count, transpose != 0, 2, 4, UniformValues::F32(v), "glProgramUniformMatrix2x4fv");
    ctx.record(r);
}

/// `glProgramUniformMatrix4x2fv`.
///
/// # Safety
/// `value` is null or points to `count` * 8 values.
pub unsafe fn glProgramUniformMatrix4x2fv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 8) };
    let r = ctx.program_uniform_matrix(program, location, count, transpose != 0, 4, 2, UniformValues::F32(v), "glProgramUniformMatrix4x2fv");
    ctx.record(r);
}

/// `glProgramUniformMatrix3x4fv`.
///
/// # Safety
/// `value` is null or points to `count` * 12 values.
pub unsafe fn glProgramUniformMatrix3x4fv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 12) };
    let r = ctx.program_uniform_matrix(program, location, count, transpose != 0, 3, 4, UniformValues::F32(v), "glProgramUniformMatrix3x4fv");
    ctx.record(r);
}

/// `glProgramUniformMatrix4x3fv`.
///
/// # Safety
/// `value` is null or points to `count` * 12 values.
pub unsafe fn glProgramUniformMatrix4x3fv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 12) };
    let r = ctx.program_uniform_matrix(program, location, count, transpose != 0, 4, 3, UniformValues::F32(v), "glProgramUniformMatrix4x3fv");
    ctx.record(r);
}

/// `glProgramUniformMatrix2dv`.
///
/// # Safety
/// `value` is null or points to `count` * 4 values.
pub unsafe fn glProgramUniformMatrix2dv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 4) };
    let r = ctx.program_uniform_matrix(program, location, count, transpose != 0, 2, 2, UniformValues::F64(v), "glProgramUniformMatrix2dv");
    ctx.record(r);
}

/// `glProgramUniformMatrix3dv`.
///
/// # Safety
/// `value` is null or points to `count` * 9 values.
pub unsafe fn glProgramUniformMatrix3dv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 9) };
    let r = ctx.program_uniform_matrix(program, location, count, transpose != 0, 3, 3, UniformValues::F64(v), "glProgramUniformMatrix3dv");
    ctx.record(r);
}

/// `glProgramUniformMatrix4dv`.
///
/// # Safety
/// `value` is null or points to `count` * 16 values.
pub unsafe fn glProgramUniformMatrix4dv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 16) };
    let r = ctx.program_uniform_matrix(program, location, count, transpose != 0, 4, 4, UniformValues::F64(v), "glProgramUniformMatrix4dv");
    ctx.record(r);
}

/// `glProgramUniformMatrix2x3dv`.
///
/// # Safety
/// `value` is null or points to `count` * 6 values.
pub unsafe fn glProgramUniformMatrix2x3dv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 6) };
    let r = ctx.program_uniform_matrix(program, location, count, transpose != 0, 2, 3, UniformValues::F64(v), "glProgramUniformMatrix2x3dv");
    ctx.record(r);
}

/// `glProgramUniformMatrix3x2dv`.
///
/// # Safety
/// `value` is null or points to `count` * 6 values.
pub unsafe fn glProgramUniformMatrix3x2dv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 6) };
    let r = ctx.program_uniform_matrix(program, location, count, transpose != 0, 3, 2, UniformValues::F64(v), "glProgramUniformMatrix3x2dv");
    ctx.record(r);
}

/// `glProgramUniformMatrix2x4dv`.
///
/// # Safety
/// `value` is null or points to `count` * 8 values.
pub unsafe fn glProgramUniformMatrix2x4dv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 8) };
    let r = ctx.program_uniform_matrix(program, location, count, transpose != 0, 2, 4, UniformValues::F64(v), "glProgramUniformMatrix2x4dv");
    ctx.record(r);
}

/// `glProgramUniformMatrix4x2dv`.
///
/// # Safety
/// `value` is null or points to `count` * 8 values.
pub unsafe fn glProgramUniformMatrix4x2dv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 8) };
    let r = ctx.program_uniform_matrix(program, location, count, transpose != 0, 4, 2, UniformValues::F64(v), "glProgramUniformMatrix4x2dv");
    ctx.record(r);
}

/// `glProgramUniformMatrix3x4dv`.
///
/// # Safety
/// `value` is null or points to `count` * 12 values.
pub unsafe fn glProgramUniformMatrix3x4dv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 12) };
    let r = ctx.program_uniform_matrix(program, location, count, transpose != 0, 3, 4, UniformValues::F64(v), "glProgramUniformMatrix3x4dv");
    ctx.record(r);
}

/// `glProgramUniformMatrix4x3dv`.
///
/// # Safety
/// `value` is null or points to `count` * 12 values.
pub unsafe fn glProgramUniformMatrix4x3dv(ctx: &mut Context, program: GLuint, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 12) };
    let r = ctx.program_uniform_matrix(program, location, count, transpose != 0, 4, 3, UniformValues::F64(v), "glProgramUniformMatrix4x3dv");
    ctx.record(r);
}
