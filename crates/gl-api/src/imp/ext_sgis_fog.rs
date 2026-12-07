//! GL_SGIS_fog_function (`glFogFuncSGIS`, `glGetFogFuncSGIS`). State and logic: `gl_core::compat::fog_clip`.

use std::slice;

use gl_core::types::*;
use gl_core::{Context, GlError};

/// `glFogFuncSGIS`.
///
/// # Safety
/// `points` points to `2 * n` readable floats when `n` is positive.
pub unsafe fn glFogFuncSGIS(ctx: &mut Context, n: GLsizei, points: *const GLfloat) {
    if n < 0 {
        return ctx.error(GlError::invalid_value("glFogFuncSGIS: n < 0"));
    }
    if n == 0 || points.is_null() {
        return ctx.error(GlError::invalid_value("glFogFuncSGIS: no points"));
    }
    // SAFETY: forwarded contract.
    let pts = unsafe { slice::from_raw_parts(points, 2 * n as usize) };
    let r = ctx.fog_func_sgis(pts);
    ctx.record(r);
}

/// `glGetFogFuncSGIS`.
///
/// # Safety
/// `points` points to writable floats for every point of `GL_FOG_FUNC_POINTS_SGIS` (two per point).
pub unsafe fn glGetFogFuncSGIS(ctx: &mut Context, points: *mut GLfloat) {
    match ctx.get_fog_func_sgis() {
        Ok(v) => {
            if !points.is_null() {
                // SAFETY: forwarded contract.
                unsafe { slice::from_raw_parts_mut(points, v.len()) }.copy_from_slice(&v);
            }
        }
        Err(e) => ctx.error(e),
    }
}
