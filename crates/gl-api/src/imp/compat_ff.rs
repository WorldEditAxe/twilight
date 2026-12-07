//! Fixed-function state commands of the compatibility profile: matrices, lighting, materials, texture environments
//! and coordinate generation, fog, alpha test, clip planes, point parameters (state: `gl_core::compat`).

use std::slice;

use gl_core::compat::{
    fog_param_count, light_model_param_count, light_param_count, material_param_count, tex_env_param_count, tex_gen_param_count,
};
use gl_core::types::*;
use gl_core::{Context, GlResult};

/// The `n` values at `p` as `f64` (`None` for a null pointer).
///
/// # Safety
/// `p` is null or points to `n` readable values.
pub(super) unsafe fn ff_read<T: Copy + Into<f64>>(p: *const T, n: usize) -> Option<Vec<f64>> {
    if p.is_null() {
        return None;
    }
    // SAFETY: non-null, and the caller guarantees `n` values.
    Some(unsafe { slice::from_raw_parts(p, n) }.iter().map(|&v| v.into()).collect())
}

/// The `n` integers at `p` (`None` for a null pointer).
///
/// # Safety
/// `p` is null or points to `n` readable values.
pub(super) unsafe fn ff_read_i32(p: *const GLint, n: usize) -> Option<Vec<i32>> {
    if p.is_null() {
        return None;
    }
    // SAFETY: non-null, and the caller guarantees `n` values.
    Some(unsafe { slice::from_raw_parts(p, n) }.to_vec())
}

/// Writes query results through `p` (a null pointer writes nothing); errors are recorded.
///
/// # Safety
/// `p` is null or points to room for the values of the query.
pub(super) unsafe fn ff_write<T, U: Copy>(ctx: &mut Context, r: GlResult<Vec<U>>, p: *mut T, conv: impl Fn(U) -> T) {
    match r {
        Ok(v) => {
            if !p.is_null() {
                // SAFETY: non-null, and the caller guarantees room for the values the query yields.
                let out = unsafe { slice::from_raw_parts_mut(p, v.len()) };
                for (o, x) in out.iter_mut().zip(v) {
                    *o = conv(x);
                }
            }
        }
        Err(e) => ctx.error(e),
    }
}

// -- matrices

/// `glMatrixMode`.
pub fn glMatrixMode(ctx: &mut Context, mode: GLenum) {
    let r = ctx.matrix_mode(mode);
    ctx.record(r);
}

/// `glLoadIdentity`.
pub fn glLoadIdentity(ctx: &mut Context) {
    let r = ctx.load_identity();
    ctx.record(r);
}

/// Loads / multiplies the current matrix with 16 values (`gen.mjs` only sees literal `pub unsafe fn glXxx`
/// definitions, so the commands below are spelled out).
///
/// # Safety
/// `m` is null or points to 16 values.
unsafe fn matrix_op<T: Copy + Into<f64>>(ctx: &mut Context, name: &'static str, m: *const T, mult: bool, transposed: bool) {
    // SAFETY: forwarded contract.
    let Some(m) = (unsafe { ff_read(m, 16) }) else { return };
    let r = if mult { ctx.mult_matrix(name, &m, transposed) } else { ctx.load_matrix(name, &m, transposed) };
    ctx.record(r);
}

/// `glLoadMatrixf`.
///
/// # Safety
/// `m` is null or points to 16 values.
pub unsafe fn glLoadMatrixf(ctx: &mut Context, m: *const GLfloat) {
    // SAFETY: forwarded contract.
    unsafe { matrix_op(ctx, "glLoadMatrixf", m, false, false) }
}

/// `glLoadMatrixd`.
///
/// # Safety
/// `m` is null or points to 16 values.
pub unsafe fn glLoadMatrixd(ctx: &mut Context, m: *const GLdouble) {
    // SAFETY: forwarded contract.
    unsafe { matrix_op(ctx, "glLoadMatrixd", m, false, false) }
}

/// `glMultMatrixf`.
///
/// # Safety
/// `m` is null or points to 16 values.
pub unsafe fn glMultMatrixf(ctx: &mut Context, m: *const GLfloat) {
    // SAFETY: forwarded contract.
    unsafe { matrix_op(ctx, "glMultMatrixf", m, true, false) }
}

/// `glMultMatrixd`.
///
/// # Safety
/// `m` is null or points to 16 values.
pub unsafe fn glMultMatrixd(ctx: &mut Context, m: *const GLdouble) {
    // SAFETY: forwarded contract.
    unsafe { matrix_op(ctx, "glMultMatrixd", m, true, false) }
}

/// `glLoadTransposeMatrixf`.
///
/// # Safety
/// `m` is null or points to 16 values.
pub unsafe fn glLoadTransposeMatrixf(ctx: &mut Context, m: *const GLfloat) {
    // SAFETY: forwarded contract.
    unsafe { matrix_op(ctx, "glLoadTransposeMatrixf", m, false, true) }
}

/// `glLoadTransposeMatrixd`.
///
/// # Safety
/// `m` is null or points to 16 values.
pub unsafe fn glLoadTransposeMatrixd(ctx: &mut Context, m: *const GLdouble) {
    // SAFETY: forwarded contract.
    unsafe { matrix_op(ctx, "glLoadTransposeMatrixd", m, false, true) }
}

/// `glMultTransposeMatrixf`.
///
/// # Safety
/// `m` is null or points to 16 values.
pub unsafe fn glMultTransposeMatrixf(ctx: &mut Context, m: *const GLfloat) {
    // SAFETY: forwarded contract.
    unsafe { matrix_op(ctx, "glMultTransposeMatrixf", m, true, true) }
}

/// `glMultTransposeMatrixd`.
///
/// # Safety
/// `m` is null or points to 16 values.
pub unsafe fn glMultTransposeMatrixd(ctx: &mut Context, m: *const GLdouble) {
    // SAFETY: forwarded contract.
    unsafe { matrix_op(ctx, "glMultTransposeMatrixd", m, true, true) }
}

/// `glRotatef`.
pub fn glRotatef(ctx: &mut Context, angle: GLfloat, x: GLfloat, y: GLfloat, z: GLfloat) {
    let r = ctx.rotate("glRotatef", f64::from(angle), f64::from(x), f64::from(y), f64::from(z));
    ctx.record(r);
}

/// `glRotated`.
pub fn glRotated(ctx: &mut Context, angle: GLdouble, x: GLdouble, y: GLdouble, z: GLdouble) {
    let r = ctx.rotate("glRotated", angle, x, y, z);
    ctx.record(r);
}

/// `glTranslatef`.
pub fn glTranslatef(ctx: &mut Context, x: GLfloat, y: GLfloat, z: GLfloat) {
    let r = ctx.translate("glTranslatef", f64::from(x), f64::from(y), f64::from(z));
    ctx.record(r);
}

/// `glTranslated`.
pub fn glTranslated(ctx: &mut Context, x: GLdouble, y: GLdouble, z: GLdouble) {
    let r = ctx.translate("glTranslated", x, y, z);
    ctx.record(r);
}

/// `glScalef`.
pub fn glScalef(ctx: &mut Context, x: GLfloat, y: GLfloat, z: GLfloat) {
    let r = ctx.scale("glScalef", f64::from(x), f64::from(y), f64::from(z));
    ctx.record(r);
}

/// `glScaled`.
pub fn glScaled(ctx: &mut Context, x: GLdouble, y: GLdouble, z: GLdouble) {
    let r = ctx.scale("glScaled", x, y, z);
    ctx.record(r);
}

/// `glOrtho`.
pub fn glOrtho(ctx: &mut Context, left: GLdouble, right: GLdouble, bottom: GLdouble, top: GLdouble, z_near: GLdouble, z_far: GLdouble) {
    let r = ctx.ortho(left, right, bottom, top, z_near, z_far);
    ctx.record(r);
}

/// `glFrustum`.
pub fn glFrustum(ctx: &mut Context, left: GLdouble, right: GLdouble, bottom: GLdouble, top: GLdouble, z_near: GLdouble, z_far: GLdouble) {
    let r = ctx.frustum(left, right, bottom, top, z_near, z_far);
    ctx.record(r);
}

/// `glPushMatrix`.
pub fn glPushMatrix(ctx: &mut Context) {
    let r = ctx.push_matrix();
    ctx.record(r);
}

/// `glPopMatrix`.
pub fn glPopMatrix(ctx: &mut Context) {
    let r = ctx.pop_matrix();
    ctx.record(r);
}

// -- lighting

/// `glLightf`.
pub fn glLightf(ctx: &mut Context, light: GLenum, pname: GLenum, param: GLfloat) {
    let r = ctx.light_f(light, pname, f64::from(param));
    ctx.record(r);
}

/// `glLighti`.
pub fn glLighti(ctx: &mut Context, light: GLenum, pname: GLenum, param: GLint) {
    let r = ctx.light_f(light, pname, f64::from(param));
    ctx.record(r);
}

/// `glLightfv`.
///
/// # Safety
/// `params` is null or points to the values of `pname`.
pub unsafe fn glLightfv(ctx: &mut Context, light: GLenum, pname: GLenum, params: *const GLfloat) {
    // SAFETY: forwarded contract.
    let Some(p) = (unsafe { ff_read(params, light_param_count(pname)) }) else { return };
    let r = ctx.light_fv(light, pname, &p);
    ctx.record(r);
}

/// `glLightiv`.
///
/// # Safety
/// `params` is null or points to the values of `pname`.
pub unsafe fn glLightiv(ctx: &mut Context, light: GLenum, pname: GLenum, params: *const GLint) {
    // SAFETY: forwarded contract.
    let Some(p) = (unsafe { ff_read_i32(params, light_param_count(pname)) }) else { return };
    let r = ctx.light_iv(light, pname, &p);
    ctx.record(r);
}

/// `glGetLightfv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetLightfv(ctx: &mut Context, light: GLenum, pname: GLenum, params: *mut GLfloat) {
    let r = ctx.get_light_fv(light, pname);
    // SAFETY: forwarded contract.
    unsafe { ff_write(ctx, r, params, |v| v as f32) }
}

/// `glGetLightiv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetLightiv(ctx: &mut Context, light: GLenum, pname: GLenum, params: *mut GLint) {
    let r = ctx.get_light_iv(light, pname);
    // SAFETY: forwarded contract.
    unsafe { ff_write(ctx, r, params, |v| v) }
}

/// `glLightModelf`.
pub fn glLightModelf(ctx: &mut Context, pname: GLenum, param: GLfloat) {
    let r = ctx.light_model_f(pname, f64::from(param));
    ctx.record(r);
}

/// `glLightModeli`.
pub fn glLightModeli(ctx: &mut Context, pname: GLenum, param: GLint) {
    let r = ctx.light_model_f(pname, f64::from(param));
    ctx.record(r);
}

/// `glLightModelfv`.
///
/// # Safety
/// `params` is null or points to the values of `pname`.
pub unsafe fn glLightModelfv(ctx: &mut Context, pname: GLenum, params: *const GLfloat) {
    // SAFETY: forwarded contract.
    let Some(p) = (unsafe { ff_read(params, light_model_param_count(pname)) }) else { return };
    let r = ctx.light_model_fv(pname, &p);
    ctx.record(r);
}

/// `glLightModeliv`.
///
/// # Safety
/// `params` is null or points to the values of `pname`.
pub unsafe fn glLightModeliv(ctx: &mut Context, pname: GLenum, params: *const GLint) {
    // SAFETY: forwarded contract.
    let Some(p) = (unsafe { ff_read_i32(params, light_model_param_count(pname)) }) else { return };
    let r = ctx.light_model_iv(pname, &p);
    ctx.record(r);
}

/// `glMaterialf`.
pub fn glMaterialf(ctx: &mut Context, face: GLenum, pname: GLenum, param: GLfloat) {
    let r = ctx.material_fv(face, pname, &[f64::from(param), 0.0, 0.0, 0.0]);
    ctx.record(r);
}

/// `glMateriali`.
pub fn glMateriali(ctx: &mut Context, face: GLenum, pname: GLenum, param: GLint) {
    let r = ctx.material_fv(face, pname, &[f64::from(param), 0.0, 0.0, 0.0]);
    ctx.record(r);
}

/// `glMaterialfv`.
///
/// # Safety
/// `params` is null or points to the values of `pname`.
pub unsafe fn glMaterialfv(ctx: &mut Context, face: GLenum, pname: GLenum, params: *const GLfloat) {
    // SAFETY: forwarded contract.
    let Some(p) = (unsafe { ff_read(params, material_param_count(pname)) }) else { return };
    let r = ctx.material_fv(face, pname, &p);
    ctx.record(r);
}

/// `glMaterialiv`: colors map to [-1, 1]; shininess and color indexes pass as numbers.
///
/// # Safety
/// `params` is null or points to the values of `pname`.
pub unsafe fn glMaterialiv(ctx: &mut Context, face: GLenum, pname: GLenum, params: *const GLint) {
    // SAFETY: forwarded contract.
    let Some(p) = (unsafe { ff_read_i32(params, material_param_count(pname)) }) else { return };
    let p: Vec<f64> = if matches!(pname, gl_core::enums::GL_SHININESS | gl_core::enums::GL_COLOR_INDEXES) {
        p.iter().map(|&v| f64::from(v)).collect()
    } else {
        p.iter().map(|&v| gl_core::compat::ff_math::snorm(f64::from(v), 32)).collect()
    };
    let r = ctx.material_fv(face, pname, &p);
    ctx.record(r);
}

/// `glGetMaterialfv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetMaterialfv(ctx: &mut Context, face: GLenum, pname: GLenum, params: *mut GLfloat) {
    let r = ctx.get_material_fv(face, pname);
    // SAFETY: forwarded contract.
    unsafe { ff_write(ctx, r, params, |v| v as f32) }
}

/// `glGetMaterialiv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetMaterialiv(ctx: &mut Context, face: GLenum, pname: GLenum, params: *mut GLint) {
    let r = ctx.get_material_iv(face, pname);
    // SAFETY: forwarded contract.
    unsafe { ff_write(ctx, r, params, |v| v) }
}

/// `glColorMaterial`.
pub fn glColorMaterial(ctx: &mut Context, face: GLenum, mode: GLenum) {
    let r = ctx.color_material(face, mode);
    ctx.record(r);
}

/// `glShadeModel`.
pub fn glShadeModel(ctx: &mut Context, mode: GLenum) {
    let r = ctx.shade_model(mode);
    ctx.record(r);
}

// -- texture environment and coordinate generation

/// `glTexEnvf`.
pub fn glTexEnvf(ctx: &mut Context, target: GLenum, pname: GLenum, param: GLfloat) {
    let r = ctx.tex_env_f(target, pname, f64::from(param));
    ctx.record(r);
}

/// `glTexEnvi`.
pub fn glTexEnvi(ctx: &mut Context, target: GLenum, pname: GLenum, param: GLint) {
    let r = ctx.tex_env_f(target, pname, f64::from(param));
    ctx.record(r);
}

/// `glTexEnvfv`.
///
/// # Safety
/// `params` is null or points to the values of `pname`.
pub unsafe fn glTexEnvfv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *const GLfloat) {
    // SAFETY: forwarded contract.
    let Some(p) = (unsafe { ff_read(params, tex_env_param_count(target, pname)) }) else { return };
    let r = ctx.tex_env_fv(target, pname, &p);
    ctx.record(r);
}

/// `glTexEnviv`.
///
/// # Safety
/// `params` is null or points to the values of `pname`.
pub unsafe fn glTexEnviv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *const GLint) {
    // SAFETY: forwarded contract.
    let Some(p) = (unsafe { ff_read_i32(params, tex_env_param_count(target, pname)) }) else { return };
    let r = ctx.tex_env_iv(target, pname, &p);
    ctx.record(r);
}

/// `glGetTexEnvfv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetTexEnvfv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLfloat) {
    let r = ctx.get_tex_env_fv(target, pname);
    // SAFETY: forwarded contract.
    unsafe { ff_write(ctx, r, params, |v| v as f32) }
}

/// `glGetTexEnviv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetTexEnviv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLint) {
    let r = ctx.get_tex_env_iv(target, pname);
    // SAFETY: forwarded contract.
    unsafe { ff_write(ctx, r, params, |v| v) }
}

/// `glTexGend`.
pub fn glTexGend(ctx: &mut Context, coord: GLenum, pname: GLenum, param: GLdouble) {
    let r = ctx.tex_gen_d(coord, pname, param);
    ctx.record(r);
}

/// `glTexGenf`.
pub fn glTexGenf(ctx: &mut Context, coord: GLenum, pname: GLenum, param: GLfloat) {
    let r = ctx.tex_gen_d(coord, pname, f64::from(param));
    ctx.record(r);
}

/// `glTexGeni`.
pub fn glTexGeni(ctx: &mut Context, coord: GLenum, pname: GLenum, param: GLint) {
    let r = ctx.tex_gen_d(coord, pname, f64::from(param));
    ctx.record(r);
}

/// `glTexGendv`.
///
/// # Safety
/// `params` is null or points to the values of `pname`.
pub unsafe fn glTexGendv(ctx: &mut Context, coord: GLenum, pname: GLenum, params: *const GLdouble) {
    // SAFETY: forwarded contract.
    let Some(p) = (unsafe { ff_read(params, tex_gen_param_count(pname)) }) else { return };
    let r = ctx.tex_gen_dv(coord, pname, &p);
    ctx.record(r);
}

/// `glTexGenfv`.
///
/// # Safety
/// `params` is null or points to the values of `pname`.
pub unsafe fn glTexGenfv(ctx: &mut Context, coord: GLenum, pname: GLenum, params: *const GLfloat) {
    // SAFETY: forwarded contract.
    let Some(p) = (unsafe { ff_read(params, tex_gen_param_count(pname)) }) else { return };
    let r = ctx.tex_gen_dv(coord, pname, &p);
    ctx.record(r);
}

/// `glTexGeniv`.
///
/// # Safety
/// `params` is null or points to the values of `pname`.
pub unsafe fn glTexGeniv(ctx: &mut Context, coord: GLenum, pname: GLenum, params: *const GLint) {
    // SAFETY: forwarded contract.
    let Some(p) = (unsafe { ff_read(params, tex_gen_param_count(pname)) }) else { return };
    let r = ctx.tex_gen_dv(coord, pname, &p);
    ctx.record(r);
}

/// `glGetTexGendv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetTexGendv(ctx: &mut Context, coord: GLenum, pname: GLenum, params: *mut GLdouble) {
    let r = ctx.get_tex_gen_dv(coord, pname);
    // SAFETY: forwarded contract.
    unsafe { ff_write(ctx, r, params, |v| v) }
}

/// `glGetTexGenfv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetTexGenfv(ctx: &mut Context, coord: GLenum, pname: GLenum, params: *mut GLfloat) {
    let r = ctx.get_tex_gen_dv(coord, pname);
    // SAFETY: forwarded contract.
    unsafe { ff_write(ctx, r, params, |v| v as f32) }
}

/// `glGetTexGeniv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetTexGeniv(ctx: &mut Context, coord: GLenum, pname: GLenum, params: *mut GLint) {
    let r = ctx.get_tex_gen_iv(coord, pname);
    // SAFETY: forwarded contract.
    unsafe { ff_write(ctx, r, params, |v| v) }
}

/// `glTexBumpParameterfvATI`.
///
/// # Safety
/// `param` is null or points to 4 values.
pub unsafe fn glTexBumpParameterfvATI(ctx: &mut Context, pname: GLenum, param: *const GLfloat) {
    // SAFETY: forwarded contract.
    let Some(p) = (unsafe { ff_read(param, 4) }) else { return };
    let r = ctx.tex_bump_parameter_fv(pname, &p);
    ctx.record(r);
}

/// `glTexBumpParameterivATI`.
///
/// # Safety
/// `param` is null or points to 4 values.
pub unsafe fn glTexBumpParameterivATI(ctx: &mut Context, pname: GLenum, param: *const GLint) {
    // SAFETY: forwarded contract.
    let Some(p) = (unsafe { ff_read(param, 4) }) else { return };
    let r = ctx.tex_bump_parameter_fv(pname, &p);
    ctx.record(r);
}

/// `glGetTexBumpParameterfvATI`.
///
/// # Safety
/// `param` is null or points to room for the values of `pname`.
pub unsafe fn glGetTexBumpParameterfvATI(ctx: &mut Context, pname: GLenum, param: *mut GLfloat) {
    let r = ctx.get_tex_bump_parameter_fv(pname);
    // SAFETY: forwarded contract.
    unsafe { ff_write(ctx, r, param, |v| v as f32) }
}

/// `glGetTexBumpParameterivATI`.
///
/// # Safety
/// `param` is null or points to room for the values of `pname`.
pub unsafe fn glGetTexBumpParameterivATI(ctx: &mut Context, pname: GLenum, param: *mut GLint) {
    let r = ctx.get_tex_bump_parameter_fv(pname);
    // SAFETY: forwarded contract.
    unsafe { ff_write(ctx, r, param, |v| v as i32) }
}

// -- fog, alpha test, clip planes

/// `glFogf`.
pub fn glFogf(ctx: &mut Context, pname: GLenum, param: GLfloat) {
    let r = ctx.fog_f(pname, f64::from(param));
    ctx.record(r);
}

/// `glFogi`.
pub fn glFogi(ctx: &mut Context, pname: GLenum, param: GLint) {
    let r = ctx.fog_f(pname, f64::from(param));
    ctx.record(r);
}

/// `glFogfv`.
///
/// # Safety
/// `params` is null or points to the values of `pname`.
pub unsafe fn glFogfv(ctx: &mut Context, pname: GLenum, params: *const GLfloat) {
    // SAFETY: forwarded contract.
    let Some(p) = (unsafe { ff_read(params, fog_param_count(pname)) }) else { return };
    let r = ctx.fog_fv(pname, &p);
    ctx.record(r);
}

/// `glFogiv`.
///
/// # Safety
/// `params` is null or points to the values of `pname`.
pub unsafe fn glFogiv(ctx: &mut Context, pname: GLenum, params: *const GLint) {
    // SAFETY: forwarded contract.
    let Some(p) = (unsafe { ff_read_i32(params, fog_param_count(pname)) }) else { return };
    let r = ctx.fog_iv(pname, &p);
    ctx.record(r);
}

/// `glAlphaFunc`.
pub fn glAlphaFunc(ctx: &mut Context, func: GLenum, reference: GLfloat) {
    let r = ctx.alpha_func(func, f64::from(reference));
    ctx.record(r);
}

/// `glClipPlane`.
///
/// # Safety
/// `equation` is null or points to 4 values.
pub unsafe fn glClipPlane(ctx: &mut Context, plane: GLenum, equation: *const GLdouble) {
    // SAFETY: forwarded contract.
    let Some(p) = (unsafe { ff_read(equation, 4) }) else { return };
    let r = ctx.clip_plane(plane, &p);
    ctx.record(r);
}

/// `glGetClipPlane`.
///
/// # Safety
/// `equation` is null or points to room for 4 values.
pub unsafe fn glGetClipPlane(ctx: &mut Context, plane: GLenum, equation: *mut GLdouble) {
    let r = ctx.get_clip_plane(plane).map(|p| p.to_vec());
    // SAFETY: forwarded contract.
    unsafe { ff_write(ctx, r, equation, |v| v) }
}
