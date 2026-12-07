//! `glVertexAttrib*`, `glVertexAttribI*`, `glVertexAttribL*` and `glVertexAttribP*`: the current generic attribute
//! values (GL 4.6 section 10.2). Every variant ends in `Context::set_attrib_*` / `vertex_attrib_p`.
//!
//! The functions of this file follow one pattern (generated once by a small script); edit them by hand freely.

use gl_core::types::*;
use gl_core::Context;

/// `n` values at `v` (`None`: null pointer), the rest default.
///
/// # Safety
/// `v` is null or points to `n` readable values.
unsafe fn read<T: Copy + Default>(v: *const T, n: usize) -> Option<[T; 4]> {
    if v.is_null() {
        return None;
    }
    let mut out = [T::default(); 4];
    // SAFETY: the caller guarantees `n` readable values.
    out[..n].copy_from_slice(unsafe { std::slice::from_raw_parts(v, n) });
    Some(out)
}

/// `glVertexAttrib1f`.
pub fn glVertexAttrib1f(ctx: &mut Context, index: GLuint, x: GLfloat) {
    let r = ctx.set_attrib_float(index, &[f64::from(x)], 1);
    ctx.record(r);
}

/// `glVertexAttrib1fv`.
///
/// # Safety
/// `v` is null or points to 1 values.
pub unsafe fn glVertexAttrib1fv(ctx: &mut Context, index: GLuint, v: *const GLfloat) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 1) } {
        let r = ctx.set_attrib_float(index, &a.map(f64::from), 1);
        ctx.record(r);
    }
}

/// `glVertexAttrib1d`.
pub fn glVertexAttrib1d(ctx: &mut Context, index: GLuint, x: GLdouble) {
    let r = ctx.set_attrib_float(index, &[f64::from(x)], 1);
    ctx.record(r);
}

/// `glVertexAttrib1dv`.
///
/// # Safety
/// `v` is null or points to 1 values.
pub unsafe fn glVertexAttrib1dv(ctx: &mut Context, index: GLuint, v: *const GLdouble) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 1) } {
        let r = ctx.set_attrib_float(index, &a.map(f64::from), 1);
        ctx.record(r);
    }
}

/// `glVertexAttrib1s`.
pub fn glVertexAttrib1s(ctx: &mut Context, index: GLuint, x: GLshort) {
    let r = ctx.set_attrib_float(index, &[f64::from(x)], 1);
    ctx.record(r);
}

/// `glVertexAttrib1sv`.
///
/// # Safety
/// `v` is null or points to 1 values.
pub unsafe fn glVertexAttrib1sv(ctx: &mut Context, index: GLuint, v: *const GLshort) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 1) } {
        let r = ctx.set_attrib_float(index, &a.map(f64::from), 1);
        ctx.record(r);
    }
}

/// `glVertexAttrib2f`.
pub fn glVertexAttrib2f(ctx: &mut Context, index: GLuint, x: GLfloat, y: GLfloat) {
    let r = ctx.set_attrib_float(index, &[f64::from(x), f64::from(y)], 2);
    ctx.record(r);
}

/// `glVertexAttrib2fv`.
///
/// # Safety
/// `v` is null or points to 2 values.
pub unsafe fn glVertexAttrib2fv(ctx: &mut Context, index: GLuint, v: *const GLfloat) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 2) } {
        let r = ctx.set_attrib_float(index, &a.map(f64::from), 2);
        ctx.record(r);
    }
}

/// `glVertexAttrib2d`.
pub fn glVertexAttrib2d(ctx: &mut Context, index: GLuint, x: GLdouble, y: GLdouble) {
    let r = ctx.set_attrib_float(index, &[f64::from(x), f64::from(y)], 2);
    ctx.record(r);
}

/// `glVertexAttrib2dv`.
///
/// # Safety
/// `v` is null or points to 2 values.
pub unsafe fn glVertexAttrib2dv(ctx: &mut Context, index: GLuint, v: *const GLdouble) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 2) } {
        let r = ctx.set_attrib_float(index, &a.map(f64::from), 2);
        ctx.record(r);
    }
}

/// `glVertexAttrib2s`.
pub fn glVertexAttrib2s(ctx: &mut Context, index: GLuint, x: GLshort, y: GLshort) {
    let r = ctx.set_attrib_float(index, &[f64::from(x), f64::from(y)], 2);
    ctx.record(r);
}

/// `glVertexAttrib2sv`.
///
/// # Safety
/// `v` is null or points to 2 values.
pub unsafe fn glVertexAttrib2sv(ctx: &mut Context, index: GLuint, v: *const GLshort) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 2) } {
        let r = ctx.set_attrib_float(index, &a.map(f64::from), 2);
        ctx.record(r);
    }
}

/// `glVertexAttrib3f`.
pub fn glVertexAttrib3f(ctx: &mut Context, index: GLuint, x: GLfloat, y: GLfloat, z: GLfloat) {
    let r = ctx.set_attrib_float(index, &[f64::from(x), f64::from(y), f64::from(z)], 3);
    ctx.record(r);
}

/// `glVertexAttrib3fv`.
///
/// # Safety
/// `v` is null or points to 3 values.
pub unsafe fn glVertexAttrib3fv(ctx: &mut Context, index: GLuint, v: *const GLfloat) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 3) } {
        let r = ctx.set_attrib_float(index, &a.map(f64::from), 3);
        ctx.record(r);
    }
}

/// `glVertexAttrib3d`.
pub fn glVertexAttrib3d(ctx: &mut Context, index: GLuint, x: GLdouble, y: GLdouble, z: GLdouble) {
    let r = ctx.set_attrib_float(index, &[f64::from(x), f64::from(y), f64::from(z)], 3);
    ctx.record(r);
}

/// `glVertexAttrib3dv`.
///
/// # Safety
/// `v` is null or points to 3 values.
pub unsafe fn glVertexAttrib3dv(ctx: &mut Context, index: GLuint, v: *const GLdouble) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 3) } {
        let r = ctx.set_attrib_float(index, &a.map(f64::from), 3);
        ctx.record(r);
    }
}

/// `glVertexAttrib3s`.
pub fn glVertexAttrib3s(ctx: &mut Context, index: GLuint, x: GLshort, y: GLshort, z: GLshort) {
    let r = ctx.set_attrib_float(index, &[f64::from(x), f64::from(y), f64::from(z)], 3);
    ctx.record(r);
}

/// `glVertexAttrib3sv`.
///
/// # Safety
/// `v` is null or points to 3 values.
pub unsafe fn glVertexAttrib3sv(ctx: &mut Context, index: GLuint, v: *const GLshort) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 3) } {
        let r = ctx.set_attrib_float(index, &a.map(f64::from), 3);
        ctx.record(r);
    }
}

/// `glVertexAttrib4f`.
pub fn glVertexAttrib4f(ctx: &mut Context, index: GLuint, x: GLfloat, y: GLfloat, z: GLfloat, w: GLfloat) {
    let r = ctx.set_attrib_float(index, &[f64::from(x), f64::from(y), f64::from(z), f64::from(w)], 4);
    ctx.record(r);
}

/// `glVertexAttrib4fv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glVertexAttrib4fv(ctx: &mut Context, index: GLuint, v: *const GLfloat) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 4) } {
        let r = ctx.set_attrib_float(index, &a.map(f64::from), 4);
        ctx.record(r);
    }
}

/// `glVertexAttrib4d`.
pub fn glVertexAttrib4d(ctx: &mut Context, index: GLuint, x: GLdouble, y: GLdouble, z: GLdouble, w: GLdouble) {
    let r = ctx.set_attrib_float(index, &[f64::from(x), f64::from(y), f64::from(z), f64::from(w)], 4);
    ctx.record(r);
}

/// `glVertexAttrib4dv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glVertexAttrib4dv(ctx: &mut Context, index: GLuint, v: *const GLdouble) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 4) } {
        let r = ctx.set_attrib_float(index, &a.map(f64::from), 4);
        ctx.record(r);
    }
}

/// `glVertexAttrib4s`.
pub fn glVertexAttrib4s(ctx: &mut Context, index: GLuint, x: GLshort, y: GLshort, z: GLshort, w: GLshort) {
    let r = ctx.set_attrib_float(index, &[f64::from(x), f64::from(y), f64::from(z), f64::from(w)], 4);
    ctx.record(r);
}

/// `glVertexAttrib4sv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glVertexAttrib4sv(ctx: &mut Context, index: GLuint, v: *const GLshort) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 4) } {
        let r = ctx.set_attrib_float(index, &a.map(f64::from), 4);
        ctx.record(r);
    }
}

/// `glVertexAttrib4bv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glVertexAttrib4bv(ctx: &mut Context, index: GLuint, v: *const GLbyte) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 4) } {
        let r = ctx.set_attrib_float(index, &a.map(f64::from), 4);
        ctx.record(r);
    }
}

/// `glVertexAttrib4iv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glVertexAttrib4iv(ctx: &mut Context, index: GLuint, v: *const GLint) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 4) } {
        let r = ctx.set_attrib_float(index, &a.map(f64::from), 4);
        ctx.record(r);
    }
}

/// `glVertexAttrib4ubv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glVertexAttrib4ubv(ctx: &mut Context, index: GLuint, v: *const GLubyte) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 4) } {
        let r = ctx.set_attrib_float(index, &a.map(f64::from), 4);
        ctx.record(r);
    }
}

/// `glVertexAttrib4uiv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glVertexAttrib4uiv(ctx: &mut Context, index: GLuint, v: *const GLuint) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 4) } {
        let r = ctx.set_attrib_float(index, &a.map(f64::from), 4);
        ctx.record(r);
    }
}

/// `glVertexAttrib4usv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glVertexAttrib4usv(ctx: &mut Context, index: GLuint, v: *const GLushort) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 4) } {
        let r = ctx.set_attrib_float(index, &a.map(f64::from), 4);
        ctx.record(r);
    }
}

/// `glVertexAttrib4Nub`.
pub fn glVertexAttrib4Nub(ctx: &mut Context, index: GLuint, x: GLubyte, y: GLubyte, z: GLubyte, w: GLubyte) {
    let r = ctx.set_attrib_normalized(index, [f64::from(x), f64::from(y), f64::from(z), f64::from(w)], 255.0, false);
    ctx.record(r);
}

/// `glVertexAttrib4Nubv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glVertexAttrib4Nubv(ctx: &mut Context, index: GLuint, v: *const GLubyte) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 4) } {
        let r = ctx.set_attrib_normalized(index, a.map(f64::from), 255.0, false);
        ctx.record(r);
    }
}

/// `glVertexAttrib4Nbv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glVertexAttrib4Nbv(ctx: &mut Context, index: GLuint, v: *const GLbyte) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 4) } {
        let r = ctx.set_attrib_normalized(index, a.map(f64::from), 127.0, true);
        ctx.record(r);
    }
}

/// `glVertexAttrib4Nsv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glVertexAttrib4Nsv(ctx: &mut Context, index: GLuint, v: *const GLshort) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 4) } {
        let r = ctx.set_attrib_normalized(index, a.map(f64::from), 32767.0, true);
        ctx.record(r);
    }
}

/// `glVertexAttrib4Nusv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glVertexAttrib4Nusv(ctx: &mut Context, index: GLuint, v: *const GLushort) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 4) } {
        let r = ctx.set_attrib_normalized(index, a.map(f64::from), 65535.0, false);
        ctx.record(r);
    }
}

/// `glVertexAttrib4Niv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glVertexAttrib4Niv(ctx: &mut Context, index: GLuint, v: *const GLint) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 4) } {
        let r = ctx.set_attrib_normalized(index, a.map(f64::from), 2147483647.0, true);
        ctx.record(r);
    }
}

/// `glVertexAttrib4Nuiv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glVertexAttrib4Nuiv(ctx: &mut Context, index: GLuint, v: *const GLuint) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 4) } {
        let r = ctx.set_attrib_normalized(index, a.map(f64::from), 4294967295.0, false);
        ctx.record(r);
    }
}

/// `glVertexAttribI1i`.
pub fn glVertexAttribI1i(ctx: &mut Context, index: GLuint, x: GLint) {
    let r = ctx.set_attrib_int(index, &[x], 1);
    ctx.record(r);
}

/// `glVertexAttribI1iv`.
///
/// # Safety
/// `v` is null or points to 1 values.
pub unsafe fn glVertexAttribI1iv(ctx: &mut Context, index: GLuint, v: *const GLint) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 1) } {
        let r = ctx.set_attrib_int(index, &a, 1);
        ctx.record(r);
    }
}

/// `glVertexAttribI1ui`.
pub fn glVertexAttribI1ui(ctx: &mut Context, index: GLuint, x: GLuint) {
    let r = ctx.set_attrib_uint(index, &[x], 1);
    ctx.record(r);
}

/// `glVertexAttribI1uiv`.
///
/// # Safety
/// `v` is null or points to 1 values.
pub unsafe fn glVertexAttribI1uiv(ctx: &mut Context, index: GLuint, v: *const GLuint) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 1) } {
        let r = ctx.set_attrib_uint(index, &a, 1);
        ctx.record(r);
    }
}

/// `glVertexAttribI2i`.
pub fn glVertexAttribI2i(ctx: &mut Context, index: GLuint, x: GLint, y: GLint) {
    let r = ctx.set_attrib_int(index, &[x, y], 2);
    ctx.record(r);
}

/// `glVertexAttribI2iv`.
///
/// # Safety
/// `v` is null or points to 2 values.
pub unsafe fn glVertexAttribI2iv(ctx: &mut Context, index: GLuint, v: *const GLint) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 2) } {
        let r = ctx.set_attrib_int(index, &a, 2);
        ctx.record(r);
    }
}

/// `glVertexAttribI2ui`.
pub fn glVertexAttribI2ui(ctx: &mut Context, index: GLuint, x: GLuint, y: GLuint) {
    let r = ctx.set_attrib_uint(index, &[x, y], 2);
    ctx.record(r);
}

/// `glVertexAttribI2uiv`.
///
/// # Safety
/// `v` is null or points to 2 values.
pub unsafe fn glVertexAttribI2uiv(ctx: &mut Context, index: GLuint, v: *const GLuint) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 2) } {
        let r = ctx.set_attrib_uint(index, &a, 2);
        ctx.record(r);
    }
}

/// `glVertexAttribI3i`.
pub fn glVertexAttribI3i(ctx: &mut Context, index: GLuint, x: GLint, y: GLint, z: GLint) {
    let r = ctx.set_attrib_int(index, &[x, y, z], 3);
    ctx.record(r);
}

/// `glVertexAttribI3iv`.
///
/// # Safety
/// `v` is null or points to 3 values.
pub unsafe fn glVertexAttribI3iv(ctx: &mut Context, index: GLuint, v: *const GLint) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 3) } {
        let r = ctx.set_attrib_int(index, &a, 3);
        ctx.record(r);
    }
}

/// `glVertexAttribI3ui`.
pub fn glVertexAttribI3ui(ctx: &mut Context, index: GLuint, x: GLuint, y: GLuint, z: GLuint) {
    let r = ctx.set_attrib_uint(index, &[x, y, z], 3);
    ctx.record(r);
}

/// `glVertexAttribI3uiv`.
///
/// # Safety
/// `v` is null or points to 3 values.
pub unsafe fn glVertexAttribI3uiv(ctx: &mut Context, index: GLuint, v: *const GLuint) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 3) } {
        let r = ctx.set_attrib_uint(index, &a, 3);
        ctx.record(r);
    }
}

/// `glVertexAttribI4i`.
pub fn glVertexAttribI4i(ctx: &mut Context, index: GLuint, x: GLint, y: GLint, z: GLint, w: GLint) {
    let r = ctx.set_attrib_int(index, &[x, y, z, w], 4);
    ctx.record(r);
}

/// `glVertexAttribI4iv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glVertexAttribI4iv(ctx: &mut Context, index: GLuint, v: *const GLint) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 4) } {
        let r = ctx.set_attrib_int(index, &a, 4);
        ctx.record(r);
    }
}

/// `glVertexAttribI4ui`.
pub fn glVertexAttribI4ui(ctx: &mut Context, index: GLuint, x: GLuint, y: GLuint, z: GLuint, w: GLuint) {
    let r = ctx.set_attrib_uint(index, &[x, y, z, w], 4);
    ctx.record(r);
}

/// `glVertexAttribI4uiv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glVertexAttribI4uiv(ctx: &mut Context, index: GLuint, v: *const GLuint) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 4) } {
        let r = ctx.set_attrib_uint(index, &a, 4);
        ctx.record(r);
    }
}

/// `glVertexAttribI4bv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glVertexAttribI4bv(ctx: &mut Context, index: GLuint, v: *const GLbyte) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 4) } {
        let r = ctx.set_attrib_int(index, &a.map(i32::from), 4);
        ctx.record(r);
    }
}

/// `glVertexAttribI4sv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glVertexAttribI4sv(ctx: &mut Context, index: GLuint, v: *const GLshort) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 4) } {
        let r = ctx.set_attrib_int(index, &a.map(i32::from), 4);
        ctx.record(r);
    }
}

/// `glVertexAttribI4ubv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glVertexAttribI4ubv(ctx: &mut Context, index: GLuint, v: *const GLubyte) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 4) } {
        let r = ctx.set_attrib_uint(index, &a.map(u32::from), 4);
        ctx.record(r);
    }
}

/// `glVertexAttribI4usv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glVertexAttribI4usv(ctx: &mut Context, index: GLuint, v: *const GLushort) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 4) } {
        let r = ctx.set_attrib_uint(index, &a.map(u32::from), 4);
        ctx.record(r);
    }
}

/// `glVertexAttribL1d`.
pub fn glVertexAttribL1d(ctx: &mut Context, index: GLuint, x: GLdouble) {
    let r = ctx.set_attrib_double(index, &[x], 1, "glVertexAttribL1d");
    ctx.record(r);
}

/// `glVertexAttribL1dv`.
///
/// # Safety
/// `v` is null or points to 1 values.
pub unsafe fn glVertexAttribL1dv(ctx: &mut Context, index: GLuint, v: *const GLdouble) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 1) } {
        let r = ctx.set_attrib_double(index, &a, 1, "glVertexAttribL1dv");
        ctx.record(r);
    }
}

/// `glVertexAttribL2d`.
pub fn glVertexAttribL2d(ctx: &mut Context, index: GLuint, x: GLdouble, y: GLdouble) {
    let r = ctx.set_attrib_double(index, &[x, y], 2, "glVertexAttribL2d");
    ctx.record(r);
}

/// `glVertexAttribL2dv`.
///
/// # Safety
/// `v` is null or points to 2 values.
pub unsafe fn glVertexAttribL2dv(ctx: &mut Context, index: GLuint, v: *const GLdouble) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 2) } {
        let r = ctx.set_attrib_double(index, &a, 2, "glVertexAttribL2dv");
        ctx.record(r);
    }
}

/// `glVertexAttribL3d`.
pub fn glVertexAttribL3d(ctx: &mut Context, index: GLuint, x: GLdouble, y: GLdouble, z: GLdouble) {
    let r = ctx.set_attrib_double(index, &[x, y, z], 3, "glVertexAttribL3d");
    ctx.record(r);
}

/// `glVertexAttribL3dv`.
///
/// # Safety
/// `v` is null or points to 3 values.
pub unsafe fn glVertexAttribL3dv(ctx: &mut Context, index: GLuint, v: *const GLdouble) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 3) } {
        let r = ctx.set_attrib_double(index, &a, 3, "glVertexAttribL3dv");
        ctx.record(r);
    }
}

/// `glVertexAttribL4d`.
pub fn glVertexAttribL4d(ctx: &mut Context, index: GLuint, x: GLdouble, y: GLdouble, z: GLdouble, w: GLdouble) {
    let r = ctx.set_attrib_double(index, &[x, y, z, w], 4, "glVertexAttribL4d");
    ctx.record(r);
}

/// `glVertexAttribL4dv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glVertexAttribL4dv(ctx: &mut Context, index: GLuint, v: *const GLdouble) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { read(v, 4) } {
        let r = ctx.set_attrib_double(index, &a, 4, "glVertexAttribL4dv");
        ctx.record(r);
    }
}

/// `glVertexAttribP1ui`.
pub fn glVertexAttribP1ui(ctx: &mut Context, index: GLuint, type_: GLenum, normalized: GLboolean, value: GLuint) {
    let r = ctx.vertex_attrib_p(index, 1, type_, normalized != 0, value);
    ctx.record(r);
}

/// `glVertexAttribP1uiv`.
///
/// # Safety
/// `value` is null or points to one value.
pub unsafe fn glVertexAttribP1uiv(ctx: &mut Context, index: GLuint, type_: GLenum, normalized: GLboolean, value: *const GLuint) {
    if value.is_null() {
        return;
    }
    // SAFETY: the caller guarantees one readable value.
    let value = unsafe { value.read() };
    let r = ctx.vertex_attrib_p(index, 1, type_, normalized != 0, value);
    ctx.record(r);
}

/// `glVertexAttribP2ui`.
pub fn glVertexAttribP2ui(ctx: &mut Context, index: GLuint, type_: GLenum, normalized: GLboolean, value: GLuint) {
    let r = ctx.vertex_attrib_p(index, 2, type_, normalized != 0, value);
    ctx.record(r);
}

/// `glVertexAttribP2uiv`.
///
/// # Safety
/// `value` is null or points to one value.
pub unsafe fn glVertexAttribP2uiv(ctx: &mut Context, index: GLuint, type_: GLenum, normalized: GLboolean, value: *const GLuint) {
    if value.is_null() {
        return;
    }
    // SAFETY: the caller guarantees one readable value.
    let value = unsafe { value.read() };
    let r = ctx.vertex_attrib_p(index, 2, type_, normalized != 0, value);
    ctx.record(r);
}

/// `glVertexAttribP3ui`.
pub fn glVertexAttribP3ui(ctx: &mut Context, index: GLuint, type_: GLenum, normalized: GLboolean, value: GLuint) {
    let r = ctx.vertex_attrib_p(index, 3, type_, normalized != 0, value);
    ctx.record(r);
}

/// `glVertexAttribP3uiv`.
///
/// # Safety
/// `value` is null or points to one value.
pub unsafe fn glVertexAttribP3uiv(ctx: &mut Context, index: GLuint, type_: GLenum, normalized: GLboolean, value: *const GLuint) {
    if value.is_null() {
        return;
    }
    // SAFETY: the caller guarantees one readable value.
    let value = unsafe { value.read() };
    let r = ctx.vertex_attrib_p(index, 3, type_, normalized != 0, value);
    ctx.record(r);
}

/// `glVertexAttribP4ui`.
pub fn glVertexAttribP4ui(ctx: &mut Context, index: GLuint, type_: GLenum, normalized: GLboolean, value: GLuint) {
    let r = ctx.vertex_attrib_p(index, 4, type_, normalized != 0, value);
    ctx.record(r);
}

/// `glVertexAttribP4uiv`.
///
/// # Safety
/// `value` is null or points to one value.
pub unsafe fn glVertexAttribP4uiv(ctx: &mut Context, index: GLuint, type_: GLenum, normalized: GLboolean, value: *const GLuint) {
    if value.is_null() {
        return;
    }
    // SAFETY: the caller guarantees one readable value.
    let value = unsafe { value.read() };
    let r = ctx.vertex_attrib_p(index, 4, type_, normalized != 0, value);
    ctx.record(r);
}
