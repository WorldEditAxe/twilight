//! `glUniform*`: uniform values of the current program (GL 4.6 section 7.6.1).

use std::slice;

use gl_core::programs::uniforms::UniformValues;
use gl_core::types::*;
use gl_core::Context;

/// The `count` * `per` values at `p` (empty for a null pointer or a count that is not positive).
///
/// # Safety
/// `p` is null or points to `count` * `per` readable values.
pub(super) unsafe fn values<'a, T>(p: *const T, count: GLsizei, per: usize) -> &'a [T] {
    if p.is_null() || count <= 0 {
        return &[];
    }
    match (count as usize).checked_mul(per) {
        // SAFETY: the caller guarantees `count` * `per` readable values.
        Some(n) => unsafe { slice::from_raw_parts(p, n) },
        None => &[],
    }
}

/// `glUniform1f`.
pub fn glUniform1f(ctx: &mut Context, location: GLint, v0: GLfloat) {
    let r = ctx.uniform(location, 1, UniformValues::F32(&[v0]), 1, "glUniform1f");
    ctx.record(r);
}

/// `glUniform1fv`.
///
/// # Safety
/// `value` is null or points to `count` * 1 values.
pub unsafe fn glUniform1fv(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 1) };
    let r = ctx.uniform(location, count, UniformValues::F32(v), 1, "glUniform1fv");
    ctx.record(r);
}

/// `glUniform2f`.
pub fn glUniform2f(ctx: &mut Context, location: GLint, v0: GLfloat, v1: GLfloat) {
    let r = ctx.uniform(location, 1, UniformValues::F32(&[v0, v1]), 2, "glUniform2f");
    ctx.record(r);
}

/// `glUniform2fv`.
///
/// # Safety
/// `value` is null or points to `count` * 2 values.
pub unsafe fn glUniform2fv(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 2) };
    let r = ctx.uniform(location, count, UniformValues::F32(v), 2, "glUniform2fv");
    ctx.record(r);
}

/// `glUniform3f`.
pub fn glUniform3f(ctx: &mut Context, location: GLint, v0: GLfloat, v1: GLfloat, v2: GLfloat) {
    let r = ctx.uniform(location, 1, UniformValues::F32(&[v0, v1, v2]), 3, "glUniform3f");
    ctx.record(r);
}

/// `glUniform3fv`.
///
/// # Safety
/// `value` is null or points to `count` * 3 values.
pub unsafe fn glUniform3fv(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 3) };
    let r = ctx.uniform(location, count, UniformValues::F32(v), 3, "glUniform3fv");
    ctx.record(r);
}

/// `glUniform4f`.
pub fn glUniform4f(ctx: &mut Context, location: GLint, v0: GLfloat, v1: GLfloat, v2: GLfloat, v3: GLfloat) {
    let r = ctx.uniform_f32x4(location, [v0, v1, v2, v3], "glUniform4f");
    ctx.record(r);
}

/// `glUniform4fv`.
///
/// # Safety
/// `value` is null or points to `count` * 4 values.
pub unsafe fn glUniform4fv(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 4) };
    let r = ctx.uniform(location, count, UniformValues::F32(v), 4, "glUniform4fv");
    ctx.record(r);
}

/// `glUniform1i`.
pub fn glUniform1i(ctx: &mut Context, location: GLint, v0: GLint) {
    let r = ctx.uniform(location, 1, UniformValues::I32(&[v0]), 1, "glUniform1i");
    ctx.record(r);
}

/// `glUniform1iv`.
///
/// # Safety
/// `value` is null or points to `count` * 1 values.
pub unsafe fn glUniform1iv(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLint) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 1) };
    let r = ctx.uniform(location, count, UniformValues::I32(v), 1, "glUniform1iv");
    ctx.record(r);
}

/// `glUniform2i`.
pub fn glUniform2i(ctx: &mut Context, location: GLint, v0: GLint, v1: GLint) {
    let r = ctx.uniform(location, 1, UniformValues::I32(&[v0, v1]), 2, "glUniform2i");
    ctx.record(r);
}

/// `glUniform2iv`.
///
/// # Safety
/// `value` is null or points to `count` * 2 values.
pub unsafe fn glUniform2iv(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLint) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 2) };
    let r = ctx.uniform(location, count, UniformValues::I32(v), 2, "glUniform2iv");
    ctx.record(r);
}

/// `glUniform3i`.
pub fn glUniform3i(ctx: &mut Context, location: GLint, v0: GLint, v1: GLint, v2: GLint) {
    let r = ctx.uniform(location, 1, UniformValues::I32(&[v0, v1, v2]), 3, "glUniform3i");
    ctx.record(r);
}

/// `glUniform3iv`.
///
/// # Safety
/// `value` is null or points to `count` * 3 values.
pub unsafe fn glUniform3iv(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLint) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 3) };
    let r = ctx.uniform(location, count, UniformValues::I32(v), 3, "glUniform3iv");
    ctx.record(r);
}

/// `glUniform4i`.
pub fn glUniform4i(ctx: &mut Context, location: GLint, v0: GLint, v1: GLint, v2: GLint, v3: GLint) {
    let r = ctx.uniform(location, 1, UniformValues::I32(&[v0, v1, v2, v3]), 4, "glUniform4i");
    ctx.record(r);
}

/// `glUniform4iv`.
///
/// # Safety
/// `value` is null or points to `count` * 4 values.
pub unsafe fn glUniform4iv(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLint) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 4) };
    let r = ctx.uniform(location, count, UniformValues::I32(v), 4, "glUniform4iv");
    ctx.record(r);
}

/// `glUniform1ui`.
pub fn glUniform1ui(ctx: &mut Context, location: GLint, v0: GLuint) {
    let r = ctx.uniform(location, 1, UniformValues::U32(&[v0]), 1, "glUniform1ui");
    ctx.record(r);
}

/// `glUniform1uiv`.
///
/// # Safety
/// `value` is null or points to `count` * 1 values.
pub unsafe fn glUniform1uiv(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLuint) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 1) };
    let r = ctx.uniform(location, count, UniformValues::U32(v), 1, "glUniform1uiv");
    ctx.record(r);
}

/// `glUniform2ui`.
pub fn glUniform2ui(ctx: &mut Context, location: GLint, v0: GLuint, v1: GLuint) {
    let r = ctx.uniform(location, 1, UniformValues::U32(&[v0, v1]), 2, "glUniform2ui");
    ctx.record(r);
}

/// `glUniform2uiv`.
///
/// # Safety
/// `value` is null or points to `count` * 2 values.
pub unsafe fn glUniform2uiv(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLuint) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 2) };
    let r = ctx.uniform(location, count, UniformValues::U32(v), 2, "glUniform2uiv");
    ctx.record(r);
}

/// `glUniform3ui`.
pub fn glUniform3ui(ctx: &mut Context, location: GLint, v0: GLuint, v1: GLuint, v2: GLuint) {
    let r = ctx.uniform(location, 1, UniformValues::U32(&[v0, v1, v2]), 3, "glUniform3ui");
    ctx.record(r);
}

/// `glUniform3uiv`.
///
/// # Safety
/// `value` is null or points to `count` * 3 values.
pub unsafe fn glUniform3uiv(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLuint) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 3) };
    let r = ctx.uniform(location, count, UniformValues::U32(v), 3, "glUniform3uiv");
    ctx.record(r);
}

/// `glUniform4ui`.
pub fn glUniform4ui(ctx: &mut Context, location: GLint, v0: GLuint, v1: GLuint, v2: GLuint, v3: GLuint) {
    let r = ctx.uniform(location, 1, UniformValues::U32(&[v0, v1, v2, v3]), 4, "glUniform4ui");
    ctx.record(r);
}

/// `glUniform4uiv`.
///
/// # Safety
/// `value` is null or points to `count` * 4 values.
pub unsafe fn glUniform4uiv(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLuint) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 4) };
    let r = ctx.uniform(location, count, UniformValues::U32(v), 4, "glUniform4uiv");
    ctx.record(r);
}

/// `glUniform1d`.
pub fn glUniform1d(ctx: &mut Context, location: GLint, v0: GLdouble) {
    let r = ctx.uniform(location, 1, UniformValues::F64(&[v0]), 1, "glUniform1d");
    ctx.record(r);
}

/// `glUniform1dv`.
///
/// # Safety
/// `value` is null or points to `count` * 1 values.
pub unsafe fn glUniform1dv(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 1) };
    let r = ctx.uniform(location, count, UniformValues::F64(v), 1, "glUniform1dv");
    ctx.record(r);
}

/// `glUniform2d`.
pub fn glUniform2d(ctx: &mut Context, location: GLint, v0: GLdouble, v1: GLdouble) {
    let r = ctx.uniform(location, 1, UniformValues::F64(&[v0, v1]), 2, "glUniform2d");
    ctx.record(r);
}

/// `glUniform2dv`.
///
/// # Safety
/// `value` is null or points to `count` * 2 values.
pub unsafe fn glUniform2dv(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 2) };
    let r = ctx.uniform(location, count, UniformValues::F64(v), 2, "glUniform2dv");
    ctx.record(r);
}

/// `glUniform3d`.
pub fn glUniform3d(ctx: &mut Context, location: GLint, v0: GLdouble, v1: GLdouble, v2: GLdouble) {
    let r = ctx.uniform(location, 1, UniformValues::F64(&[v0, v1, v2]), 3, "glUniform3d");
    ctx.record(r);
}

/// `glUniform3dv`.
///
/// # Safety
/// `value` is null or points to `count` * 3 values.
pub unsafe fn glUniform3dv(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 3) };
    let r = ctx.uniform(location, count, UniformValues::F64(v), 3, "glUniform3dv");
    ctx.record(r);
}

/// `glUniform4d`.
pub fn glUniform4d(ctx: &mut Context, location: GLint, v0: GLdouble, v1: GLdouble, v2: GLdouble, v3: GLdouble) {
    let r = ctx.uniform(location, 1, UniformValues::F64(&[v0, v1, v2, v3]), 4, "glUniform4d");
    ctx.record(r);
}

/// `glUniform4dv`.
///
/// # Safety
/// `value` is null or points to `count` * 4 values.
pub unsafe fn glUniform4dv(ctx: &mut Context, location: GLint, count: GLsizei, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 4) };
    let r = ctx.uniform(location, count, UniformValues::F64(v), 4, "glUniform4dv");
    ctx.record(r);
}

/// `glUniformMatrix2fv`.
///
/// # Safety
/// `value` is null or points to `count` * 4 values.
pub unsafe fn glUniformMatrix2fv(ctx: &mut Context, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 4) };
    let r = ctx.uniform_matrix(location, count, transpose != 0, 2, 2, UniformValues::F32(v), "glUniformMatrix2fv");
    ctx.record(r);
}

/// `glUniformMatrix3fv`.
///
/// # Safety
/// `value` is null or points to `count` * 9 values.
pub unsafe fn glUniformMatrix3fv(ctx: &mut Context, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 9) };
    let r = ctx.uniform_matrix(location, count, transpose != 0, 3, 3, UniformValues::F32(v), "glUniformMatrix3fv");
    ctx.record(r);
}

/// `glUniformMatrix4fv`.
///
/// # Safety
/// `value` is null or points to `count` * 16 values.
pub unsafe fn glUniformMatrix4fv(ctx: &mut Context, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 16) };
    let r = ctx.uniform_matrix(location, count, transpose != 0, 4, 4, UniformValues::F32(v), "glUniformMatrix4fv");
    ctx.record(r);
}

/// `glUniformMatrix2x3fv`.
///
/// # Safety
/// `value` is null or points to `count` * 6 values.
pub unsafe fn glUniformMatrix2x3fv(ctx: &mut Context, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 6) };
    let r = ctx.uniform_matrix(location, count, transpose != 0, 2, 3, UniformValues::F32(v), "glUniformMatrix2x3fv");
    ctx.record(r);
}

/// `glUniformMatrix3x2fv`.
///
/// # Safety
/// `value` is null or points to `count` * 6 values.
pub unsafe fn glUniformMatrix3x2fv(ctx: &mut Context, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 6) };
    let r = ctx.uniform_matrix(location, count, transpose != 0, 3, 2, UniformValues::F32(v), "glUniformMatrix3x2fv");
    ctx.record(r);
}

/// `glUniformMatrix2x4fv`.
///
/// # Safety
/// `value` is null or points to `count` * 8 values.
pub unsafe fn glUniformMatrix2x4fv(ctx: &mut Context, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 8) };
    let r = ctx.uniform_matrix(location, count, transpose != 0, 2, 4, UniformValues::F32(v), "glUniformMatrix2x4fv");
    ctx.record(r);
}

/// `glUniformMatrix4x2fv`.
///
/// # Safety
/// `value` is null or points to `count` * 8 values.
pub unsafe fn glUniformMatrix4x2fv(ctx: &mut Context, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 8) };
    let r = ctx.uniform_matrix(location, count, transpose != 0, 4, 2, UniformValues::F32(v), "glUniformMatrix4x2fv");
    ctx.record(r);
}

/// `glUniformMatrix3x4fv`.
///
/// # Safety
/// `value` is null or points to `count` * 12 values.
pub unsafe fn glUniformMatrix3x4fv(ctx: &mut Context, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 12) };
    let r = ctx.uniform_matrix(location, count, transpose != 0, 3, 4, UniformValues::F32(v), "glUniformMatrix3x4fv");
    ctx.record(r);
}

/// `glUniformMatrix4x3fv`.
///
/// # Safety
/// `value` is null or points to `count` * 12 values.
pub unsafe fn glUniformMatrix4x3fv(ctx: &mut Context, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 12) };
    let r = ctx.uniform_matrix(location, count, transpose != 0, 4, 3, UniformValues::F32(v), "glUniformMatrix4x3fv");
    ctx.record(r);
}

/// `glUniformMatrix2dv`.
///
/// # Safety
/// `value` is null or points to `count` * 4 values.
pub unsafe fn glUniformMatrix2dv(ctx: &mut Context, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 4) };
    let r = ctx.uniform_matrix(location, count, transpose != 0, 2, 2, UniformValues::F64(v), "glUniformMatrix2dv");
    ctx.record(r);
}

/// `glUniformMatrix3dv`.
///
/// # Safety
/// `value` is null or points to `count` * 9 values.
pub unsafe fn glUniformMatrix3dv(ctx: &mut Context, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 9) };
    let r = ctx.uniform_matrix(location, count, transpose != 0, 3, 3, UniformValues::F64(v), "glUniformMatrix3dv");
    ctx.record(r);
}

/// `glUniformMatrix4dv`.
///
/// # Safety
/// `value` is null or points to `count` * 16 values.
pub unsafe fn glUniformMatrix4dv(ctx: &mut Context, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 16) };
    let r = ctx.uniform_matrix(location, count, transpose != 0, 4, 4, UniformValues::F64(v), "glUniformMatrix4dv");
    ctx.record(r);
}

/// `glUniformMatrix2x3dv`.
///
/// # Safety
/// `value` is null or points to `count` * 6 values.
pub unsafe fn glUniformMatrix2x3dv(ctx: &mut Context, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 6) };
    let r = ctx.uniform_matrix(location, count, transpose != 0, 2, 3, UniformValues::F64(v), "glUniformMatrix2x3dv");
    ctx.record(r);
}

/// `glUniformMatrix3x2dv`.
///
/// # Safety
/// `value` is null or points to `count` * 6 values.
pub unsafe fn glUniformMatrix3x2dv(ctx: &mut Context, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 6) };
    let r = ctx.uniform_matrix(location, count, transpose != 0, 3, 2, UniformValues::F64(v), "glUniformMatrix3x2dv");
    ctx.record(r);
}

/// `glUniformMatrix2x4dv`.
///
/// # Safety
/// `value` is null or points to `count` * 8 values.
pub unsafe fn glUniformMatrix2x4dv(ctx: &mut Context, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 8) };
    let r = ctx.uniform_matrix(location, count, transpose != 0, 2, 4, UniformValues::F64(v), "glUniformMatrix2x4dv");
    ctx.record(r);
}

/// `glUniformMatrix4x2dv`.
///
/// # Safety
/// `value` is null or points to `count` * 8 values.
pub unsafe fn glUniformMatrix4x2dv(ctx: &mut Context, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 8) };
    let r = ctx.uniform_matrix(location, count, transpose != 0, 4, 2, UniformValues::F64(v), "glUniformMatrix4x2dv");
    ctx.record(r);
}

/// `glUniformMatrix3x4dv`.
///
/// # Safety
/// `value` is null or points to `count` * 12 values.
pub unsafe fn glUniformMatrix3x4dv(ctx: &mut Context, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 12) };
    let r = ctx.uniform_matrix(location, count, transpose != 0, 3, 4, UniformValues::F64(v), "glUniformMatrix3x4dv");
    ctx.record(r);
}

/// `glUniformMatrix4x3dv`.
///
/// # Safety
/// `value` is null or points to `count` * 12 values.
pub unsafe fn glUniformMatrix4x3dv(ctx: &mut Context, location: GLint, count: GLsizei, transpose: GLboolean, value: *const GLdouble) {
    // SAFETY: forwarded contract.
    let v = unsafe { values(value, count, 12) };
    let r = ctx.uniform_matrix(location, count, transpose != 0, 4, 3, UniformValues::F64(v), "glUniformMatrix4x3dv");
    ctx.record(r);
}
