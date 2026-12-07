//! GL_SGIX_sprite (`glSpriteParameter{f,i}[v]SGIX`). State and logic: `gl_core::sgix_sprite`.

use std::slice;

use gl_core::enums::GL_SPRITE_MODE_SGIX;
use gl_core::types::*;
use gl_core::{Context, GlError};

/// `glSpriteParameterfSGIX`.
pub fn glSpriteParameterfSGIX(ctx: &mut Context, pname: GLenum, param: GLfloat) {
    let r = ctx.sprite_parameter(pname, &[f64::from(param)]);
    ctx.record(r);
}

/// `glSpriteParameteriSGIX`.
pub fn glSpriteParameteriSGIX(ctx: &mut Context, pname: GLenum, param: GLint) {
    let r = ctx.sprite_parameter(pname, &[f64::from(param)]);
    ctx.record(r);
}

/// `glSpriteParameterfvSGIX`.
///
/// # Safety
/// `params` points to the values of `pname` (one for `GL_SPRITE_MODE_SGIX`, three otherwise).
pub unsafe fn glSpriteParameterfvSGIX(ctx: &mut Context, pname: GLenum, params: *const GLfloat) {
    let n = if pname == GL_SPRITE_MODE_SGIX { 1 } else { 3 };
    if params.is_null() {
        return ctx.error(GlError::invalid_value("glSpriteParameterfvSGIX: null params"));
    }
    // SAFETY: forwarded contract.
    let v: Vec<f64> = unsafe { slice::from_raw_parts(params, n) }.iter().map(|&x| f64::from(x)).collect();
    let r = ctx.sprite_parameter(pname, &v);
    ctx.record(r);
}

/// `glSpriteParameterivSGIX`.
///
/// # Safety
/// `params` points to the values of `pname` (one for `GL_SPRITE_MODE_SGIX`, three otherwise).
pub unsafe fn glSpriteParameterivSGIX(ctx: &mut Context, pname: GLenum, params: *const GLint) {
    let n = if pname == GL_SPRITE_MODE_SGIX { 1 } else { 3 };
    if params.is_null() {
        return ctx.error(GlError::invalid_value("glSpriteParameterivSGIX: null params"));
    }
    // SAFETY: forwarded contract.
    let v: Vec<f64> = unsafe { slice::from_raw_parts(params, n) }.iter().map(|&x| f64::from(x)).collect();
    let r = ctx.sprite_parameter(pname, &v);
    ctx.record(r);
}
