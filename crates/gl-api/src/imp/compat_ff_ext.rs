//! EXT_direct_state_access commands of the fixed-function state: the matrix commands that name their matrix mode
//! and the multi-texture environment / coordinate generation commands that name their texture unit (port of
//! `withMatrix` / `withUnit` use in `src/gl/context-ext.ts`).

use gl_core::compat::{tex_env_param_count, tex_gen_param_count};
use gl_core::types::*;
use gl_core::Context;

use super::compat_ff::{ff_read, ff_read_i32, ff_write};

/// `glMatrixLoadfEXT`.
///
/// # Safety
/// `m` is null or points to 16 values.
pub unsafe fn glMatrixLoadfEXT(ctx: &mut Context, mode: GLenum, m: *const GLfloat) {
    // SAFETY: forwarded contract.
    let Some(m) = (unsafe { ff_read(m, 16) }) else { return };
    let r = ctx.with_matrix("glMatrixLoadfEXT", mode, |c| c.load_matrix("glLoadMatrixf", &m, false));
    ctx.record(r);
}

/// `glMatrixMultfEXT`.
///
/// # Safety
/// `m` is null or points to 16 values.
pub unsafe fn glMatrixMultfEXT(ctx: &mut Context, mode: GLenum, m: *const GLfloat) {
    // SAFETY: forwarded contract.
    let Some(m) = (unsafe { ff_read(m, 16) }) else { return };
    let r = ctx.with_matrix("glMatrixMultfEXT", mode, |c| c.mult_matrix("glMultMatrixf", &m, false));
    ctx.record(r);
}

/// `glMatrixLoadTransposefEXT`.
///
/// # Safety
/// `m` is null or points to 16 values.
pub unsafe fn glMatrixLoadTransposefEXT(ctx: &mut Context, mode: GLenum, m: *const GLfloat) {
    // SAFETY: forwarded contract.
    let Some(m) = (unsafe { ff_read(m, 16) }) else { return };
    let r = ctx.with_matrix("glMatrixLoadTransposefEXT", mode, |c| c.load_matrix("glLoadTransposeMatrixf", &m, true));
    ctx.record(r);
}

/// `glMatrixMultTransposefEXT`.
///
/// # Safety
/// `m` is null or points to 16 values.
pub unsafe fn glMatrixMultTransposefEXT(ctx: &mut Context, mode: GLenum, m: *const GLfloat) {
    // SAFETY: forwarded contract.
    let Some(m) = (unsafe { ff_read(m, 16) }) else { return };
    let r = ctx.with_matrix("glMatrixMultTransposefEXT", mode, |c| c.mult_matrix("glMultTransposeMatrixf", &m, true));
    ctx.record(r);
}

/// `glMatrixLoaddEXT`.
///
/// # Safety
/// `m` is null or points to 16 values.
pub unsafe fn glMatrixLoaddEXT(ctx: &mut Context, mode: GLenum, m: *const GLdouble) {
    // SAFETY: forwarded contract.
    let Some(m) = (unsafe { ff_read(m, 16) }) else { return };
    let r = ctx.with_matrix("glMatrixLoaddEXT", mode, |c| c.load_matrix("glLoadMatrixd", &m, false));
    ctx.record(r);
}

/// `glMatrixMultdEXT`.
///
/// # Safety
/// `m` is null or points to 16 values.
pub unsafe fn glMatrixMultdEXT(ctx: &mut Context, mode: GLenum, m: *const GLdouble) {
    // SAFETY: forwarded contract.
    let Some(m) = (unsafe { ff_read(m, 16) }) else { return };
    let r = ctx.with_matrix("glMatrixMultdEXT", mode, |c| c.mult_matrix("glMultMatrixd", &m, false));
    ctx.record(r);
}

/// `glMatrixLoadTransposedEXT`.
///
/// # Safety
/// `m` is null or points to 16 values.
pub unsafe fn glMatrixLoadTransposedEXT(ctx: &mut Context, mode: GLenum, m: *const GLdouble) {
    // SAFETY: forwarded contract.
    let Some(m) = (unsafe { ff_read(m, 16) }) else { return };
    let r = ctx.with_matrix("glMatrixLoadTransposedEXT", mode, |c| c.load_matrix("glLoadTransposeMatrixd", &m, true));
    ctx.record(r);
}

/// `glMatrixMultTransposedEXT`.
///
/// # Safety
/// `m` is null or points to 16 values.
pub unsafe fn glMatrixMultTransposedEXT(ctx: &mut Context, mode: GLenum, m: *const GLdouble) {
    // SAFETY: forwarded contract.
    let Some(m) = (unsafe { ff_read(m, 16) }) else { return };
    let r = ctx.with_matrix("glMatrixMultTransposedEXT", mode, |c| c.mult_matrix("glMultTransposeMatrixd", &m, true));
    ctx.record(r);
}

/// `glMatrixLoadIdentityEXT`.
pub fn glMatrixLoadIdentityEXT(ctx: &mut Context, mode: GLenum) {
    let r = ctx.with_matrix("glMatrixLoadIdentityEXT", mode, |c| c.load_identity());
    ctx.record(r);
}

/// `glMatrixRotatefEXT`.
pub fn glMatrixRotatefEXT(ctx: &mut Context, mode: GLenum, angle: GLfloat, x: GLfloat, y: GLfloat, z: GLfloat) {
    let r = ctx.with_matrix("glMatrixRotatefEXT", mode, |c| c.rotate("glRotatef", f64::from(angle), f64::from(x), f64::from(y), f64::from(z)));
    ctx.record(r);
}

/// `glMatrixScalefEXT`.
pub fn glMatrixScalefEXT(ctx: &mut Context, mode: GLenum, x: GLfloat, y: GLfloat, z: GLfloat) {
    let r = ctx.with_matrix("glMatrixScalefEXT", mode, |c| c.scale("glScalef", f64::from(x), f64::from(y), f64::from(z)));
    ctx.record(r);
}

/// `glMatrixTranslatefEXT`.
pub fn glMatrixTranslatefEXT(ctx: &mut Context, mode: GLenum, x: GLfloat, y: GLfloat, z: GLfloat) {
    let r = ctx.with_matrix("glMatrixTranslatefEXT", mode, |c| c.translate("glTranslatef", f64::from(x), f64::from(y), f64::from(z)));
    ctx.record(r);
}

/// `glMatrixRotatedEXT`.
pub fn glMatrixRotatedEXT(ctx: &mut Context, mode: GLenum, angle: GLdouble, x: GLdouble, y: GLdouble, z: GLdouble) {
    let r = ctx.with_matrix("glMatrixRotatedEXT", mode, |c| c.rotate("glRotated", angle, x, y, z));
    ctx.record(r);
}

/// `glMatrixScaledEXT`.
pub fn glMatrixScaledEXT(ctx: &mut Context, mode: GLenum, x: GLdouble, y: GLdouble, z: GLdouble) {
    let r = ctx.with_matrix("glMatrixScaledEXT", mode, |c| c.scale("glScaled", x, y, z));
    ctx.record(r);
}

/// `glMatrixTranslatedEXT`.
pub fn glMatrixTranslatedEXT(ctx: &mut Context, mode: GLenum, x: GLdouble, y: GLdouble, z: GLdouble) {
    let r = ctx.with_matrix("glMatrixTranslatedEXT", mode, |c| c.translate("glTranslated", x, y, z));
    ctx.record(r);
}

/// `glMatrixFrustumEXT`.
pub fn glMatrixFrustumEXT(ctx: &mut Context, mode: GLenum, left: GLdouble, right: GLdouble, bottom: GLdouble, top: GLdouble, z_near: GLdouble, z_far: GLdouble) {
    let r = ctx.with_matrix("glMatrixFrustumEXT", mode, |c| c.frustum(left, right, bottom, top, z_near, z_far));
    ctx.record(r);
}

/// `glMatrixOrthoEXT`.
pub fn glMatrixOrthoEXT(ctx: &mut Context, mode: GLenum, left: GLdouble, right: GLdouble, bottom: GLdouble, top: GLdouble, z_near: GLdouble, z_far: GLdouble) {
    let r = ctx.with_matrix("glMatrixOrthoEXT", mode, |c| c.ortho(left, right, bottom, top, z_near, z_far));
    ctx.record(r);
}

/// `glMatrixPushEXT`.
pub fn glMatrixPushEXT(ctx: &mut Context, mode: GLenum) {
    let r = ctx.with_matrix("glMatrixPushEXT", mode, |c| c.push_matrix());
    ctx.record(r);
}

/// `glMatrixPopEXT`.
pub fn glMatrixPopEXT(ctx: &mut Context, mode: GLenum) {
    let r = ctx.with_matrix("glMatrixPopEXT", mode, |c| c.pop_matrix());
    ctx.record(r);
}

/// `glMultiTexEnvfEXT`.
pub fn glMultiTexEnvfEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, pname: GLenum, param: GLfloat) {
    let r = ctx.with_active_unit("glMultiTexEnvfEXT", texunit, |c| c.tex_env_f(target, pname, f64::from(param)));
    ctx.record(r);
}

/// `glMultiTexEnviEXT`.
pub fn glMultiTexEnviEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, pname: GLenum, param: GLint) {
    let r = ctx.with_active_unit("glMultiTexEnviEXT", texunit, |c| c.tex_env_f(target, pname, f64::from(param)));
    ctx.record(r);
}

/// `glMultiTexEnvfvEXT`.
///
/// # Safety
/// `params` is null or points to the values of `pname`.
pub unsafe fn glMultiTexEnvfvEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, pname: GLenum, params: *const GLfloat) {
    // SAFETY: forwarded contract.
    let Some(p) = (unsafe { ff_read(params, tex_env_param_count(target, pname)) }) else { return };
    let r = ctx.with_active_unit("glMultiTexEnvfvEXT", texunit, |c| c.tex_env_fv(target, pname, &p));
    ctx.record(r);
}

/// `glMultiTexEnvivEXT`.
///
/// # Safety
/// `params` is null or points to the values of `pname`.
pub unsafe fn glMultiTexEnvivEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, pname: GLenum, params: *const GLint) {
    // SAFETY: forwarded contract.
    let Some(p) = (unsafe { ff_read_i32(params, tex_env_param_count(target, pname)) }) else { return };
    let r = ctx.with_active_unit("glMultiTexEnvivEXT", texunit, |c| c.tex_env_iv(target, pname, &p));
    ctx.record(r);
}

/// `glGetMultiTexEnvfvEXT`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetMultiTexEnvfvEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, pname: GLenum, params: *mut GLfloat) {
    let r = ctx.with_active_unit("glGetMultiTexEnvfvEXT", texunit, |c| c.get_tex_env_fv(target, pname));
    // SAFETY: forwarded contract.
    unsafe { ff_write(ctx, r, params, |v| v as f32) }
}

/// `glGetMultiTexEnvivEXT`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetMultiTexEnvivEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, pname: GLenum, params: *mut GLint) {
    let r = ctx.with_active_unit("glGetMultiTexEnvivEXT", texunit, |c| c.get_tex_env_iv(target, pname));
    // SAFETY: forwarded contract.
    unsafe { ff_write(ctx, r, params, |v| v) }
}

/// `glMultiTexGendEXT`.
pub fn glMultiTexGendEXT(ctx: &mut Context, texunit: GLenum, coord: GLenum, pname: GLenum, param: GLdouble) {
    let r = ctx.with_active_unit("glMultiTexGendEXT", texunit, |c| c.tex_gen_d(coord, pname, f64::from(param)));
    ctx.record(r);
}

/// `glMultiTexGendvEXT`.
///
/// # Safety
/// `params` is null or points to the values of `pname`.
pub unsafe fn glMultiTexGendvEXT(ctx: &mut Context, texunit: GLenum, coord: GLenum, pname: GLenum, params: *const GLdouble) {
    // SAFETY: forwarded contract.
    let Some(p) = (unsafe { ff_read(params, tex_gen_param_count(pname)) }) else { return };
    let r = ctx.with_active_unit("glMultiTexGendvEXT", texunit, |c| c.tex_gen_dv(coord, pname, &p));
    ctx.record(r);
}

/// `glGetMultiTexGendvEXT`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetMultiTexGendvEXT(ctx: &mut Context, texunit: GLenum, coord: GLenum, pname: GLenum, params: *mut GLdouble) {
    let r = ctx.with_active_unit("glGetMultiTexGendvEXT", texunit, |c| c.get_tex_gen_dv(coord, pname));
    // SAFETY: forwarded contract.
    unsafe { ff_write(ctx, r, params, |v| v) }
}

/// `glMultiTexGenfEXT`.
pub fn glMultiTexGenfEXT(ctx: &mut Context, texunit: GLenum, coord: GLenum, pname: GLenum, param: GLfloat) {
    let r = ctx.with_active_unit("glMultiTexGenfEXT", texunit, |c| c.tex_gen_d(coord, pname, f64::from(param)));
    ctx.record(r);
}

/// `glMultiTexGenfvEXT`.
///
/// # Safety
/// `params` is null or points to the values of `pname`.
pub unsafe fn glMultiTexGenfvEXT(ctx: &mut Context, texunit: GLenum, coord: GLenum, pname: GLenum, params: *const GLfloat) {
    // SAFETY: forwarded contract.
    let Some(p) = (unsafe { ff_read(params, tex_gen_param_count(pname)) }) else { return };
    let r = ctx.with_active_unit("glMultiTexGenfvEXT", texunit, |c| c.tex_gen_dv(coord, pname, &p));
    ctx.record(r);
}

/// `glGetMultiTexGenfvEXT`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetMultiTexGenfvEXT(ctx: &mut Context, texunit: GLenum, coord: GLenum, pname: GLenum, params: *mut GLfloat) {
    let r = ctx.with_active_unit("glGetMultiTexGenfvEXT", texunit, |c| c.get_tex_gen_dv(coord, pname));
    // SAFETY: forwarded contract.
    unsafe { ff_write(ctx, r, params, |v| v as f32) }
}

/// `glMultiTexGeniEXT`.
pub fn glMultiTexGeniEXT(ctx: &mut Context, texunit: GLenum, coord: GLenum, pname: GLenum, param: GLint) {
    let r = ctx.with_active_unit("glMultiTexGeniEXT", texunit, |c| c.tex_gen_d(coord, pname, f64::from(param)));
    ctx.record(r);
}

/// `glMultiTexGenivEXT`.
///
/// # Safety
/// `params` is null or points to the values of `pname`.
pub unsafe fn glMultiTexGenivEXT(ctx: &mut Context, texunit: GLenum, coord: GLenum, pname: GLenum, params: *const GLint) {
    // SAFETY: forwarded contract.
    let Some(p) = (unsafe { ff_read(params, tex_gen_param_count(pname)) }) else { return };
    let r = ctx.with_active_unit("glMultiTexGenivEXT", texunit, |c| c.tex_gen_dv(coord, pname, &p));
    ctx.record(r);
}

/// `glGetMultiTexGenivEXT`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetMultiTexGenivEXT(ctx: &mut Context, texunit: GLenum, coord: GLenum, pname: GLenum, params: *mut GLint) {
    let r = ctx.with_active_unit("glGetMultiTexGenivEXT", texunit, |c| c.get_tex_gen_iv(coord, pname));
    // SAFETY: forwarded contract.
    unsafe { ff_write(ctx, r, params, |v| v) }
}
