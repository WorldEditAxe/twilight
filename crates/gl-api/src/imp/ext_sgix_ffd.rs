//! GL_SGIX_polynomial_ffd (`glDeformationMap3{d,f}SGIX`, `glDeformSGIX`, `glLoadIdentityDeformationMapSGIX`). State and
//! logic: `gl_core::sgix_ffd`.

use std::slice;

use gl_core::types::*;
use gl_core::Context;

/// The number of values a deformation map reads (the last control point's components included), `None` when the
/// orders or strides are invalid (the command reports the error).
pub(crate) fn points_needed(strides: [GLint; 3], orders: [GLint; 3]) -> Option<usize> {
    if orders.iter().any(|&o| o < 1) || strides.iter().any(|&s| s < 3) {
        return None;
    }
    let last: usize = (0..3).map(|d| (orders[d] as usize - 1) * strides[d] as usize).sum();
    Some(last + 3)
}

/// `glDeformationMap3dSGIX`.
///
/// # Safety
/// `points` points to the values the orders and strides address (see `points_needed`).
#[allow(clippy::too_many_arguments)]
pub unsafe fn glDeformationMap3dSGIX(
    ctx: &mut Context,
    target: GLenum,
    u1: GLdouble,
    u2: GLdouble,
    ustride: GLint,
    uorder: GLint,
    v1: GLdouble,
    v2: GLdouble,
    vstride: GLint,
    vorder: GLint,
    w1: GLdouble,
    w2: GLdouble,
    wstride: GLint,
    worder: GLint,
    points: *const GLdouble,
) {
    let n = points_needed([ustride, vstride, wstride], [uorder, vorder, worder]);
    let pts: &[f64] = match n {
        Some(n) if !points.is_null() => {
            // SAFETY: forwarded contract.
            unsafe { slice::from_raw_parts(points, n) }
        }
        _ => &[],
    };
    let r = ctx.deformation_map3(target, [u1, u2], ustride, uorder, [v1, v2], vstride, vorder, [w1, w2], wstride, worder, pts);
    ctx.record(r);
}

/// `glDeformationMap3fSGIX`.
///
/// # Safety
/// `points` points to the values the orders and strides address (see `points_needed`).
#[allow(clippy::too_many_arguments)]
pub unsafe fn glDeformationMap3fSGIX(
    ctx: &mut Context,
    target: GLenum,
    u1: GLfloat,
    u2: GLfloat,
    ustride: GLint,
    uorder: GLint,
    v1: GLfloat,
    v2: GLfloat,
    vstride: GLint,
    vorder: GLint,
    w1: GLfloat,
    w2: GLfloat,
    wstride: GLint,
    worder: GLint,
    points: *const GLfloat,
) {
    let n = points_needed([ustride, vstride, wstride], [uorder, vorder, worder]);
    let pts: Vec<f64> = match n {
        Some(n) if !points.is_null() => {
            // SAFETY: forwarded contract.
            unsafe { slice::from_raw_parts(points, n) }.iter().map(|&x| f64::from(x)).collect()
        }
        _ => Vec::new(),
    };
    let r = ctx.deformation_map3(
        target,
        [f64::from(u1), f64::from(u2)],
        ustride,
        uorder,
        [f64::from(v1), f64::from(v2)],
        vstride,
        vorder,
        [f64::from(w1), f64::from(w2)],
        wstride,
        worder,
        &pts,
    );
    ctx.record(r);
}

/// `glDeformSGIX`.
pub fn glDeformSGIX(ctx: &mut Context, mask: GLbitfield) {
    let r = ctx.deform_sgix(mask);
    ctx.record(r);
}

/// `glLoadIdentityDeformationMapSGIX`.
pub fn glLoadIdentityDeformationMapSGIX(ctx: &mut Context, mask: GLbitfield) {
    let r = ctx.load_identity_deformation_map(mask);
    ctx.record(r);
}
