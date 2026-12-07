//! Raster position commands (`glRasterPos*`, `glWindowPos*`; state and logic in `gl_core::compat::raster_pos`).
//! One literal function per command variant: `gen.mjs` only recognises literal definitions.

use std::slice;

use gl_core::types::*;
use gl_core::Context;

/// The first `n` values of a vector argument as `f64` (`None` for a null pointer); missing ones are (0, 0, 0, 1).
///
/// # Safety
/// `v` is null or points to `n` readable values.
unsafe fn vec_args<T: Copy + Into<f64>>(v: *const T, n: usize) -> Option<[f64; 4]> {
    if v.is_null() {
        return None;
    }
    // SAFETY: non-null, and the caller guarantees `n` values.
    let s = unsafe { slice::from_raw_parts(v, n) };
    let mut out = [0.0, 0.0, 0.0, 1.0];
    for (o, x) in out.iter_mut().zip(s) {
        *o = (*x).into();
    }
    Some(out)
}

fn pos(ctx: &mut Context, x: f64, y: f64, z: f64, w: f64) {
    let r = ctx.raster_pos(x, y, z, w);
    ctx.record(r);
}

fn win(ctx: &mut Context, x: f64, y: f64, z: f64) {
    let r = ctx.window_pos(x, y, z);
    ctx.record(r);
}

/// `glRasterPos2d`.
pub fn glRasterPos2d(ctx: &mut Context, x: GLdouble, y: GLdouble) {
    pos(ctx, f64::from(x), f64::from(y), 0.0, 1.0);
}

/// `glRasterPos2dv`.
///
/// # Safety
/// `v` is null or points to 2 values.
pub unsafe fn glRasterPos2dv(ctx: &mut Context, v: *const GLdouble) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { vec_args(v, 2) } {
        pos(ctx, a[0], a[1], a[2], a[3]);
    }
}

/// `glRasterPos3d`.
pub fn glRasterPos3d(ctx: &mut Context, x: GLdouble, y: GLdouble, z: GLdouble) {
    pos(ctx, f64::from(x), f64::from(y), f64::from(z), 1.0);
}

/// `glRasterPos3dv`.
///
/// # Safety
/// `v` is null or points to 3 values.
pub unsafe fn glRasterPos3dv(ctx: &mut Context, v: *const GLdouble) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { vec_args(v, 3) } {
        pos(ctx, a[0], a[1], a[2], a[3]);
    }
}

/// `glRasterPos4d`.
pub fn glRasterPos4d(ctx: &mut Context, x: GLdouble, y: GLdouble, z: GLdouble, w: GLdouble) {
    pos(ctx, f64::from(x), f64::from(y), f64::from(z), f64::from(w));
}

/// `glRasterPos4dv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glRasterPos4dv(ctx: &mut Context, v: *const GLdouble) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { vec_args(v, 4) } {
        pos(ctx, a[0], a[1], a[2], a[3]);
    }
}

/// `glRasterPos2f`.
pub fn glRasterPos2f(ctx: &mut Context, x: GLfloat, y: GLfloat) {
    pos(ctx, f64::from(x), f64::from(y), 0.0, 1.0);
}

/// `glRasterPos2fv`.
///
/// # Safety
/// `v` is null or points to 2 values.
pub unsafe fn glRasterPos2fv(ctx: &mut Context, v: *const GLfloat) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { vec_args(v, 2) } {
        pos(ctx, a[0], a[1], a[2], a[3]);
    }
}

/// `glRasterPos3f`.
pub fn glRasterPos3f(ctx: &mut Context, x: GLfloat, y: GLfloat, z: GLfloat) {
    pos(ctx, f64::from(x), f64::from(y), f64::from(z), 1.0);
}

/// `glRasterPos3fv`.
///
/// # Safety
/// `v` is null or points to 3 values.
pub unsafe fn glRasterPos3fv(ctx: &mut Context, v: *const GLfloat) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { vec_args(v, 3) } {
        pos(ctx, a[0], a[1], a[2], a[3]);
    }
}

/// `glRasterPos4f`.
pub fn glRasterPos4f(ctx: &mut Context, x: GLfloat, y: GLfloat, z: GLfloat, w: GLfloat) {
    pos(ctx, f64::from(x), f64::from(y), f64::from(z), f64::from(w));
}

/// `glRasterPos4fv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glRasterPos4fv(ctx: &mut Context, v: *const GLfloat) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { vec_args(v, 4) } {
        pos(ctx, a[0], a[1], a[2], a[3]);
    }
}

/// `glRasterPos2i`.
pub fn glRasterPos2i(ctx: &mut Context, x: GLint, y: GLint) {
    pos(ctx, f64::from(x), f64::from(y), 0.0, 1.0);
}

/// `glRasterPos2iv`.
///
/// # Safety
/// `v` is null or points to 2 values.
pub unsafe fn glRasterPos2iv(ctx: &mut Context, v: *const GLint) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { vec_args(v, 2) } {
        pos(ctx, a[0], a[1], a[2], a[3]);
    }
}

/// `glRasterPos3i`.
pub fn glRasterPos3i(ctx: &mut Context, x: GLint, y: GLint, z: GLint) {
    pos(ctx, f64::from(x), f64::from(y), f64::from(z), 1.0);
}

/// `glRasterPos3iv`.
///
/// # Safety
/// `v` is null or points to 3 values.
pub unsafe fn glRasterPos3iv(ctx: &mut Context, v: *const GLint) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { vec_args(v, 3) } {
        pos(ctx, a[0], a[1], a[2], a[3]);
    }
}

/// `glRasterPos4i`.
pub fn glRasterPos4i(ctx: &mut Context, x: GLint, y: GLint, z: GLint, w: GLint) {
    pos(ctx, f64::from(x), f64::from(y), f64::from(z), f64::from(w));
}

/// `glRasterPos4iv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glRasterPos4iv(ctx: &mut Context, v: *const GLint) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { vec_args(v, 4) } {
        pos(ctx, a[0], a[1], a[2], a[3]);
    }
}

/// `glRasterPos2s`.
pub fn glRasterPos2s(ctx: &mut Context, x: GLshort, y: GLshort) {
    pos(ctx, f64::from(x), f64::from(y), 0.0, 1.0);
}

/// `glRasterPos2sv`.
///
/// # Safety
/// `v` is null or points to 2 values.
pub unsafe fn glRasterPos2sv(ctx: &mut Context, v: *const GLshort) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { vec_args(v, 2) } {
        pos(ctx, a[0], a[1], a[2], a[3]);
    }
}

/// `glRasterPos3s`.
pub fn glRasterPos3s(ctx: &mut Context, x: GLshort, y: GLshort, z: GLshort) {
    pos(ctx, f64::from(x), f64::from(y), f64::from(z), 1.0);
}

/// `glRasterPos3sv`.
///
/// # Safety
/// `v` is null or points to 3 values.
pub unsafe fn glRasterPos3sv(ctx: &mut Context, v: *const GLshort) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { vec_args(v, 3) } {
        pos(ctx, a[0], a[1], a[2], a[3]);
    }
}

/// `glRasterPos4s`.
pub fn glRasterPos4s(ctx: &mut Context, x: GLshort, y: GLshort, z: GLshort, w: GLshort) {
    pos(ctx, f64::from(x), f64::from(y), f64::from(z), f64::from(w));
}

/// `glRasterPos4sv`.
///
/// # Safety
/// `v` is null or points to 4 values.
pub unsafe fn glRasterPos4sv(ctx: &mut Context, v: *const GLshort) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { vec_args(v, 4) } {
        pos(ctx, a[0], a[1], a[2], a[3]);
    }
}

/// `glWindowPos2d`.
pub fn glWindowPos2d(ctx: &mut Context, x: GLdouble, y: GLdouble) {
    win(ctx, f64::from(x), f64::from(y), 0.0);
}

/// `glWindowPos2dv`.
///
/// # Safety
/// `v` is null or points to 2 values.
pub unsafe fn glWindowPos2dv(ctx: &mut Context, v: *const GLdouble) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { vec_args(v, 2) } {
        win(ctx, a[0], a[1], a[2]);
    }
}

/// `glWindowPos3d`.
pub fn glWindowPos3d(ctx: &mut Context, x: GLdouble, y: GLdouble, z: GLdouble) {
    win(ctx, f64::from(x), f64::from(y), f64::from(z));
}

/// `glWindowPos3dv`.
///
/// # Safety
/// `v` is null or points to 3 values.
pub unsafe fn glWindowPos3dv(ctx: &mut Context, v: *const GLdouble) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { vec_args(v, 3) } {
        win(ctx, a[0], a[1], a[2]);
    }
}

/// `glWindowPos2f`.
pub fn glWindowPos2f(ctx: &mut Context, x: GLfloat, y: GLfloat) {
    win(ctx, f64::from(x), f64::from(y), 0.0);
}

/// `glWindowPos2fv`.
///
/// # Safety
/// `v` is null or points to 2 values.
pub unsafe fn glWindowPos2fv(ctx: &mut Context, v: *const GLfloat) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { vec_args(v, 2) } {
        win(ctx, a[0], a[1], a[2]);
    }
}

/// `glWindowPos3f`.
pub fn glWindowPos3f(ctx: &mut Context, x: GLfloat, y: GLfloat, z: GLfloat) {
    win(ctx, f64::from(x), f64::from(y), f64::from(z));
}

/// `glWindowPos3fv`.
///
/// # Safety
/// `v` is null or points to 3 values.
pub unsafe fn glWindowPos3fv(ctx: &mut Context, v: *const GLfloat) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { vec_args(v, 3) } {
        win(ctx, a[0], a[1], a[2]);
    }
}

/// `glWindowPos2i`.
pub fn glWindowPos2i(ctx: &mut Context, x: GLint, y: GLint) {
    win(ctx, f64::from(x), f64::from(y), 0.0);
}

/// `glWindowPos2iv`.
///
/// # Safety
/// `v` is null or points to 2 values.
pub unsafe fn glWindowPos2iv(ctx: &mut Context, v: *const GLint) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { vec_args(v, 2) } {
        win(ctx, a[0], a[1], a[2]);
    }
}

/// `glWindowPos3i`.
pub fn glWindowPos3i(ctx: &mut Context, x: GLint, y: GLint, z: GLint) {
    win(ctx, f64::from(x), f64::from(y), f64::from(z));
}

/// `glWindowPos3iv`.
///
/// # Safety
/// `v` is null or points to 3 values.
pub unsafe fn glWindowPos3iv(ctx: &mut Context, v: *const GLint) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { vec_args(v, 3) } {
        win(ctx, a[0], a[1], a[2]);
    }
}

/// `glWindowPos2s`.
pub fn glWindowPos2s(ctx: &mut Context, x: GLshort, y: GLshort) {
    win(ctx, f64::from(x), f64::from(y), 0.0);
}

/// `glWindowPos2sv`.
///
/// # Safety
/// `v` is null or points to 2 values.
pub unsafe fn glWindowPos2sv(ctx: &mut Context, v: *const GLshort) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { vec_args(v, 2) } {
        win(ctx, a[0], a[1], a[2]);
    }
}

/// `glWindowPos3s`.
pub fn glWindowPos3s(ctx: &mut Context, x: GLshort, y: GLshort, z: GLshort) {
    win(ctx, f64::from(x), f64::from(y), f64::from(z));
}

/// `glWindowPos3sv`.
///
/// # Safety
/// `v` is null or points to 3 values.
pub unsafe fn glWindowPos3sv(ctx: &mut Context, v: *const GLshort) {
    // SAFETY: forwarded contract.
    if let Some(a) = unsafe { vec_args(v, 3) } {
        win(ctx, a[0], a[1], a[2]);
    }
}
