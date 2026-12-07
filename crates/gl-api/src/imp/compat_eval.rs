//! Evaluators (GL 4.6 compatibility 12.1): `glMap1*`, `glMap2*`, `glMapGrid*`, `glEvalCoord*`, `glEvalPoint*`,
//! `glEvalMesh*`, `glGetMap*`, `glGetnMap*`. State and logic: `gl_core::compat::evaluators`.

use gl_core::types::*;
use gl_core::Context;

/// `n` values at `p` as `f64` (`None` for a null pointer).
///
/// # Safety
/// `p` is null or points to `n` readable values.
unsafe fn points<T: Copy + Into<f64>>(p: *const T, n: usize) -> Option<Vec<f64>> {
    if p.is_null() {
        return None;
    }
    // SAFETY: non-null, and the caller guarantees `n` values.
    Some(unsafe { std::slice::from_raw_parts(p, n) }.iter().map(|&v| v.into()).collect())
}

/// `glMap1f`.
///
/// # Safety
/// `points` is null or points to the values the command reads (`(order - 1) * stride + k`).
pub unsafe fn glMap1f(ctx: &mut Context, target: GLenum, u1: GLfloat, u2: GLfloat, stride: GLint, order: GLint, p: *const GLfloat) {
    // SAFETY: forwarded contract (the closure runs only after the arguments are valid).
    let r = ctx.map1(target, f64::from(u1), f64::from(u2), stride, order, |n| unsafe { points(p, n) });
    ctx.record(r);
}

/// `glMap1d`.
///
/// # Safety
/// As [`glMap1f`].
pub unsafe fn glMap1d(ctx: &mut Context, target: GLenum, u1: GLdouble, u2: GLdouble, stride: GLint, order: GLint, p: *const GLdouble) {
    // SAFETY: forwarded contract.
    let r = ctx.map1(target, u1, u2, stride, order, |n| unsafe { points(p, n) });
    ctx.record(r);
}

/// `glMap2f`.
///
/// # Safety
/// `points` is null or points to the values the command reads.
pub unsafe fn glMap2f(
    ctx: &mut Context, target: GLenum, u1: GLfloat, u2: GLfloat, ustride: GLint, uorder: GLint, v1: GLfloat, v2: GLfloat, vstride: GLint, vorder: GLint,
    p: *const GLfloat,
) {
    // SAFETY: forwarded contract.
    let r = ctx.map2(target, f64::from(u1), f64::from(u2), ustride, uorder, f64::from(v1), f64::from(v2), vstride, vorder, |n| unsafe { points(p, n) });
    ctx.record(r);
}

/// `glMap2d`.
///
/// # Safety
/// As [`glMap2f`].
pub unsafe fn glMap2d(
    ctx: &mut Context, target: GLenum, u1: GLdouble, u2: GLdouble, ustride: GLint, uorder: GLint, v1: GLdouble, v2: GLdouble, vstride: GLint, vorder: GLint,
    p: *const GLdouble,
) {
    // SAFETY: forwarded contract.
    let r = ctx.map2(target, u1, u2, ustride, uorder, v1, v2, vstride, vorder, |n| unsafe { points(p, n) });
    ctx.record(r);
}

/// `glMapGrid1f`.
pub fn glMapGrid1f(ctx: &mut Context, un: GLint, u1: GLfloat, u2: GLfloat) {
    let r = ctx.map_grid1(un, f64::from(u1), f64::from(u2));
    ctx.record(r);
}

/// `glMapGrid1d`.
pub fn glMapGrid1d(ctx: &mut Context, un: GLint, u1: GLdouble, u2: GLdouble) {
    let r = ctx.map_grid1(un, u1, u2);
    ctx.record(r);
}

/// `glMapGrid2f`.
pub fn glMapGrid2f(ctx: &mut Context, un: GLint, u1: GLfloat, u2: GLfloat, vn: GLint, v1: GLfloat, v2: GLfloat) {
    let r = ctx.map_grid2(un, f64::from(u1), f64::from(u2), vn, f64::from(v1), f64::from(v2));
    ctx.record(r);
}

/// `glMapGrid2d`.
pub fn glMapGrid2d(ctx: &mut Context, un: GLint, u1: GLdouble, u2: GLdouble, vn: GLint, v1: GLdouble, v2: GLdouble) {
    let r = ctx.map_grid2(un, u1, u2, vn, v1, v2);
    ctx.record(r);
}

/// `glEvalCoord1f`.
pub fn glEvalCoord1f(ctx: &mut Context, u: GLfloat) {
    let r = ctx.eval_coord1(f64::from(u));
    ctx.record(r);
}

/// `glEvalCoord1d`.
pub fn glEvalCoord1d(ctx: &mut Context, u: GLdouble) {
    let r = ctx.eval_coord1(u);
    ctx.record(r);
}

/// `glEvalCoord1fv`.
///
/// # Safety
/// `u` is null or points to 1 value.
pub unsafe fn glEvalCoord1fv(ctx: &mut Context, u: *const GLfloat) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { points(u, 1) } {
        let r = ctx.eval_coord1(a[0]);
        ctx.record(r);
    }
}

/// `glEvalCoord1dv`.
///
/// # Safety
/// `u` is null or points to 1 value.
pub unsafe fn glEvalCoord1dv(ctx: &mut Context, u: *const GLdouble) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { points(u, 1) } {
        let r = ctx.eval_coord1(a[0]);
        ctx.record(r);
    }
}

/// `glEvalCoord2f`.
pub fn glEvalCoord2f(ctx: &mut Context, u: GLfloat, v: GLfloat) {
    let r = ctx.eval_coord2(f64::from(u), f64::from(v));
    ctx.record(r);
}

/// `glEvalCoord2d`.
pub fn glEvalCoord2d(ctx: &mut Context, u: GLdouble, v: GLdouble) {
    let r = ctx.eval_coord2(u, v);
    ctx.record(r);
}

/// `glEvalCoord2fv`.
///
/// # Safety
/// `u` is null or points to 2 values.
pub unsafe fn glEvalCoord2fv(ctx: &mut Context, u: *const GLfloat) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { points(u, 2) } {
        let r = ctx.eval_coord2(a[0], a[1]);
        ctx.record(r);
    }
}

/// `glEvalCoord2dv`.
///
/// # Safety
/// `u` is null or points to 2 values.
pub unsafe fn glEvalCoord2dv(ctx: &mut Context, u: *const GLdouble) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { points(u, 2) } {
        let r = ctx.eval_coord2(a[0], a[1]);
        ctx.record(r);
    }
}

/// `glEvalPoint1`.
pub fn glEvalPoint1(ctx: &mut Context, i: GLint) {
    let r = ctx.eval_point1(i);
    ctx.record(r);
}

/// `glEvalPoint2`.
pub fn glEvalPoint2(ctx: &mut Context, i: GLint, j: GLint) {
    let r = ctx.eval_point2(i, j);
    ctx.record(r);
}

/// `glEvalMesh1`.
pub fn glEvalMesh1(ctx: &mut Context, mode: GLenum, i1: GLint, i2: GLint) {
    let r = ctx.eval_mesh1(mode, i1, i2);
    ctx.record(r);
}

/// `glEvalMesh2`.
pub fn glEvalMesh2(ctx: &mut Context, mode: GLenum, i1: GLint, i2: GLint, j1: GLint, j2: GLint) {
    let r = ctx.eval_mesh2(mode, i1, i2, j1, j2);
    ctx.record(r);
}

/// Writes the values of a map query through `v` (a null pointer writes nothing).
///
/// # Safety
/// `v` is null or points to room for the values.
unsafe fn write_map<T>(ctx: &mut Context, r: gl_core::GlResult<Vec<f64>>, v: *mut T, conv: impl Fn(f64) -> T) {
    match r {
        Ok(vals) => {
            if !v.is_null() {
                for (i, x) in vals.iter().enumerate() {
                    // SAFETY: the caller guarantees room for the values.
                    unsafe { v.add(i).write(conv(*x)) };
                }
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// JS `Math.round`.
fn round(x: f64) -> GLint {
    (x + 0.5).floor() as GLint
}

/// `glGetMapfv`.
///
/// # Safety
/// `v` is null or points to room for the values.
pub unsafe fn glGetMapfv(ctx: &mut Context, target: GLenum, query: GLenum, v: *mut GLfloat) {
    let r = ctx.get_map("glGetMapfv", target, query);
    // SAFETY: forwarded contract.
    unsafe { write_map(ctx, r, v, |x| x as GLfloat) };
}

/// `glGetMapdv`.
///
/// # Safety
/// `v` is null or points to room for the values.
pub unsafe fn glGetMapdv(ctx: &mut Context, target: GLenum, query: GLenum, v: *mut GLdouble) {
    let r = ctx.get_map("glGetMapdv", target, query);
    // SAFETY: forwarded contract.
    unsafe { write_map(ctx, r, v, |x| x) };
}

/// `glGetMapiv`.
///
/// # Safety
/// `v` is null or points to room for the values.
pub unsafe fn glGetMapiv(ctx: &mut Context, target: GLenum, query: GLenum, v: *mut GLint) {
    let r = ctx.get_map("glGetMapiv", target, query);
    // SAFETY: forwarded contract.
    unsafe { write_map(ctx, r, v, round) };
}

/// `glGetnMapfv`.
///
/// # Safety
/// `v` is null or points to `buf_size` bytes.
pub unsafe fn glGetnMapfv(ctx: &mut Context, target: GLenum, query: GLenum, buf_size: GLsizei, v: *mut GLfloat) {
    let r = ctx.get_n_map("glGetnMapfv", target, query, buf_size, 4);
    // SAFETY: forwarded contract.
    unsafe { write_map(ctx, r, v, |x| x as GLfloat) };
}

/// `glGetnMapdv`.
///
/// # Safety
/// `v` is null or points to `buf_size` bytes.
pub unsafe fn glGetnMapdv(ctx: &mut Context, target: GLenum, query: GLenum, buf_size: GLsizei, v: *mut GLdouble) {
    let r = ctx.get_n_map("glGetnMapdv", target, query, buf_size, 8);
    // SAFETY: forwarded contract.
    unsafe { write_map(ctx, r, v, |x| x) };
}

/// `glGetnMapiv`.
///
/// # Safety
/// `v` is null or points to `buf_size` bytes.
pub unsafe fn glGetnMapiv(ctx: &mut Context, target: GLenum, query: GLenum, buf_size: GLsizei, v: *mut GLint) {
    let r = ctx.get_n_map("glGetnMapiv", target, query, buf_size, 4);
    // SAFETY: forwarded contract.
    unsafe { write_map(ctx, r, v, round) };
}
