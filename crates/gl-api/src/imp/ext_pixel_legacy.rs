//! GL_HP_image_transform (`glImageTransformParameter*HP`, `glGetImageTransformParameter*HP`) and GL_EXT_pixel_transform
//! (`glPixelTransformParameter*EXT`, `glGetPixelTransformParameter*EXT`). State and logic: `gl_core::pixel_legacy`.

use gl_core::types::*;
use gl_core::{Context, GlError};

/// Writes the value of a `Get...` command as an integer.
///
/// # Safety
/// `params` is null or points to one writable `GLint`.
unsafe fn write_i(params: *mut GLint, v: f64) {
    if !params.is_null() {
        // SAFETY: forwarded contract.
        unsafe { params.write(v.round() as GLint) };
    }
}

/// Writes the value of a `Get...` command as a float.
///
/// # Safety
/// `params` is null or points to one writable `GLfloat`.
unsafe fn write_f(params: *mut GLfloat, v: f64) {
    if !params.is_null() {
        // SAFETY: forwarded contract.
        unsafe { params.write(v as GLfloat) };
    }
}

/// `glImageTransformParameteriHP`.
pub fn glImageTransformParameteriHP(ctx: &mut Context, target: GLenum, pname: GLenum, param: GLint) {
    let r = ctx.image_transform_parameter(target, pname, f64::from(param));
    ctx.record(r);
}

/// `glImageTransformParameterfHP`.
pub fn glImageTransformParameterfHP(ctx: &mut Context, target: GLenum, pname: GLenum, param: GLfloat) {
    let r = ctx.image_transform_parameter(target, pname, f64::from(param));
    ctx.record(r);
}

/// `glImageTransformParameterivHP`.
///
/// # Safety
/// `params` points to one readable value.
pub unsafe fn glImageTransformParameterivHP(ctx: &mut Context, target: GLenum, pname: GLenum, params: *const GLint) {
    if params.is_null() {
        return ctx.error(GlError::invalid_value("glImageTransformParameterivHP: null params"));
    }
    // SAFETY: forwarded contract.
    let v = unsafe { params.read() };
    let r = ctx.image_transform_parameter(target, pname, f64::from(v));
    ctx.record(r);
}

/// `glImageTransformParameterfvHP`.
///
/// # Safety
/// `params` points to one readable value.
pub unsafe fn glImageTransformParameterfvHP(ctx: &mut Context, target: GLenum, pname: GLenum, params: *const GLfloat) {
    if params.is_null() {
        return ctx.error(GlError::invalid_value("glImageTransformParameterfvHP: null params"));
    }
    // SAFETY: forwarded contract.
    let v = unsafe { params.read() };
    let r = ctx.image_transform_parameter(target, pname, f64::from(v));
    ctx.record(r);
}

/// `glGetImageTransformParameterivHP`.
///
/// # Safety
/// `params` is null or points to one writable value.
pub unsafe fn glGetImageTransformParameterivHP(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLint) {
    match ctx.get_image_transform_parameter(target, pname) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_i(params, v) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetImageTransformParameterfvHP`.
///
/// # Safety
/// `params` is null or points to one writable value.
pub unsafe fn glGetImageTransformParameterfvHP(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLfloat) {
    match ctx.get_image_transform_parameter(target, pname) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_f(params, v) },
        Err(e) => ctx.error(e),
    }
}

/// `glPixelTransformParameteriEXT`.
pub fn glPixelTransformParameteriEXT(ctx: &mut Context, target: GLenum, pname: GLenum, param: GLint) {
    let r = ctx.pixel_transform_parameter(target, pname, f64::from(param));
    ctx.record(r);
}

/// `glPixelTransformParameterfEXT`.
pub fn glPixelTransformParameterfEXT(ctx: &mut Context, target: GLenum, pname: GLenum, param: GLfloat) {
    let r = ctx.pixel_transform_parameter(target, pname, f64::from(param));
    ctx.record(r);
}

/// `glPixelTransformParameterivEXT`.
///
/// # Safety
/// `params` points to one readable value.
pub unsafe fn glPixelTransformParameterivEXT(ctx: &mut Context, target: GLenum, pname: GLenum, params: *const GLint) {
    if params.is_null() {
        return ctx.error(GlError::invalid_value("glPixelTransformParameterivEXT: null params"));
    }
    // SAFETY: forwarded contract.
    let v = unsafe { params.read() };
    let r = ctx.pixel_transform_parameter(target, pname, f64::from(v));
    ctx.record(r);
}

/// `glPixelTransformParameterfvEXT`.
///
/// # Safety
/// `params` points to one readable value.
pub unsafe fn glPixelTransformParameterfvEXT(ctx: &mut Context, target: GLenum, pname: GLenum, params: *const GLfloat) {
    if params.is_null() {
        return ctx.error(GlError::invalid_value("glPixelTransformParameterfvEXT: null params"));
    }
    // SAFETY: forwarded contract.
    let v = unsafe { params.read() };
    let r = ctx.pixel_transform_parameter(target, pname, f64::from(v));
    ctx.record(r);
}

/// `glGetPixelTransformParameterivEXT`.
///
/// # Safety
/// `params` is null or points to one writable value.
pub unsafe fn glGetPixelTransformParameterivEXT(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLint) {
    match ctx.get_pixel_transform_parameter(target, pname) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_i(params, v) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetPixelTransformParameterfvEXT`.
///
/// # Safety
/// `params` is null or points to one writable value.
pub unsafe fn glGetPixelTransformParameterfvEXT(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLfloat) {
    match ctx.get_pixel_transform_parameter(target, pname) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_f(params, v) },
        Err(e) => ctx.error(e),
    }
}
