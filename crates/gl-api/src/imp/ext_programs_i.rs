//! NV_gpu_program4 integer program parameters and their EXT_direct_state_access forms. The integers are stored as the
//! bit patterns of the float slots of the ARB parameter storage (`gl_core::compat::arb_params`), which the spec does
//! not convert. Only the ARB vertex and fragment program targets have parameter storage.

use std::slice;

use gl_core::compat::ArbParamSet;
use gl_core::types::*;
use gl_core::{Context, GlResult};

/// The `n` values at `p` (empty for a null pointer or `n <= 0`).
///
/// # Safety
/// `p` is null or points to `n` readable values.
unsafe fn read<'a, T>(p: *const T, n: i64) -> &'a [T] {
    if p.is_null() || n <= 0 {
        return &[];
    }
    // SAFETY: `n` readable values by the contract.
    unsafe { slice::from_raw_parts(p, n as usize) }
}

/// Signed values as the bit patterns of float slots.
fn ibits(v: &[GLint]) -> Vec<f32> {
    v.iter().map(|&x| f32::from_bits(x as u32)).collect()
}

/// Unsigned values as the bit patterns of float slots.
fn ubits(v: &[GLuint]) -> Vec<f32> {
    v.iter().map(|&x| f32::from_bits(x)).collect()
}

/// Writes the four stored slots of a getter as signed values.
///
/// # Safety
/// `params` is null or points to four values.
unsafe fn write_i(ctx: &mut Context, r: GlResult<[f32; 4]>, params: *mut GLint) {
    match r {
        // SAFETY: four values by the contract.
        Ok(v) if !params.is_null() => unsafe { std::ptr::copy_nonoverlapping(v.map(|x| x.to_bits() as GLint).as_ptr(), params, 4) },
        Ok(_) => {}
        Err(e) => ctx.error(e),
    }
}

/// Writes the four stored slots of a getter as unsigned values.
///
/// # Safety
/// `params` is null or points to four values.
unsafe fn write_u(ctx: &mut Context, r: GlResult<[f32; 4]>, params: *mut GLuint) {
    match r {
        // SAFETY: four values by the contract.
        Ok(v) if !params.is_null() => unsafe { std::ptr::copy_nonoverlapping(v.map(|x| x.to_bits()).as_ptr(), params, 4) },
        Ok(_) => {}
        Err(e) => ctx.error(e),
    }
}

/// `glProgramEnvParameterI4iNV`.
pub fn glProgramEnvParameterI4iNV(ctx: &mut Context, target: GLenum, index: GLuint, x: GLint, y: GLint, z: GLint, w: GLint) {
    let r = ctx.arb_set_param(ArbParamSet::Env, "glProgramEnvParameterI4iNV", target, index, &ibits(&[x, y, z, w]), 1, None);
    ctx.record(r);
}

/// `glProgramEnvParameterI4ivNV`.
///
/// # Safety
/// `params` is null or points to four values.
pub unsafe fn glProgramEnvParameterI4ivNV(ctx: &mut Context, target: GLenum, index: GLuint, params: *const GLint) {
    // SAFETY: forwarded contract.
    let v = unsafe { read(params, 4) };
    if v.len() == 4 {
        let r = ctx.arb_set_param(ArbParamSet::Env, "glProgramEnvParameterI4ivNV", target, index, &ibits(v), 1, None);
        ctx.record(r);
    }
}

/// `glProgramEnvParametersI4ivNV`.
///
/// # Safety
/// `params` is null or points to `4 * count` values.
pub unsafe fn glProgramEnvParametersI4ivNV(ctx: &mut Context, target: GLenum, index: GLuint, count: GLsizei, params: *const GLint) {
    // SAFETY: forwarded contract.
    let v = unsafe { read(params, 4 * i64::from(count)) };
    if v.len() == 4 * count as usize {
        let r = ctx.arb_set_param(ArbParamSet::Env, "glProgramEnvParametersI4ivNV", target, index, &ibits(v), count, None);
        ctx.record(r);
    }
}

/// `glProgramEnvParameterI4uiNV`.
pub fn glProgramEnvParameterI4uiNV(ctx: &mut Context, target: GLenum, index: GLuint, x: GLuint, y: GLuint, z: GLuint, w: GLuint) {
    let r = ctx.arb_set_param(ArbParamSet::Env, "glProgramEnvParameterI4uiNV", target, index, &ubits(&[x, y, z, w]), 1, None);
    ctx.record(r);
}

/// `glProgramEnvParameterI4uivNV`.
///
/// # Safety
/// `params` is null or points to four values.
pub unsafe fn glProgramEnvParameterI4uivNV(ctx: &mut Context, target: GLenum, index: GLuint, params: *const GLuint) {
    // SAFETY: forwarded contract.
    let v = unsafe { read(params, 4) };
    if v.len() == 4 {
        let r = ctx.arb_set_param(ArbParamSet::Env, "glProgramEnvParameterI4uivNV", target, index, &ubits(v), 1, None);
        ctx.record(r);
    }
}

/// `glProgramEnvParametersI4uivNV`.
///
/// # Safety
/// `params` is null or points to `4 * count` values.
pub unsafe fn glProgramEnvParametersI4uivNV(ctx: &mut Context, target: GLenum, index: GLuint, count: GLsizei, params: *const GLuint) {
    // SAFETY: forwarded contract.
    let v = unsafe { read(params, 4 * i64::from(count)) };
    if v.len() == 4 * count as usize {
        let r = ctx.arb_set_param(ArbParamSet::Env, "glProgramEnvParametersI4uivNV", target, index, &ubits(v), count, None);
        ctx.record(r);
    }
}

/// `glProgramLocalParameterI4iNV`.
pub fn glProgramLocalParameterI4iNV(ctx: &mut Context, target: GLenum, index: GLuint, x: GLint, y: GLint, z: GLint, w: GLint) {
    let r = ctx.arb_set_param(ArbParamSet::Local, "glProgramLocalParameterI4iNV", target, index, &ibits(&[x, y, z, w]), 1, None);
    ctx.record(r);
}

/// `glProgramLocalParameterI4ivNV`.
///
/// # Safety
/// `params` is null or points to four values.
pub unsafe fn glProgramLocalParameterI4ivNV(ctx: &mut Context, target: GLenum, index: GLuint, params: *const GLint) {
    // SAFETY: forwarded contract.
    let v = unsafe { read(params, 4) };
    if v.len() == 4 {
        let r = ctx.arb_set_param(ArbParamSet::Local, "glProgramLocalParameterI4ivNV", target, index, &ibits(v), 1, None);
        ctx.record(r);
    }
}

/// `glProgramLocalParametersI4ivNV`.
///
/// # Safety
/// `params` is null or points to `4 * count` values.
pub unsafe fn glProgramLocalParametersI4ivNV(ctx: &mut Context, target: GLenum, index: GLuint, count: GLsizei, params: *const GLint) {
    // SAFETY: forwarded contract.
    let v = unsafe { read(params, 4 * i64::from(count)) };
    if v.len() == 4 * count as usize {
        let r = ctx.arb_set_param(ArbParamSet::Local, "glProgramLocalParametersI4ivNV", target, index, &ibits(v), count, None);
        ctx.record(r);
    }
}

/// `glProgramLocalParameterI4uiNV`.
pub fn glProgramLocalParameterI4uiNV(ctx: &mut Context, target: GLenum, index: GLuint, x: GLuint, y: GLuint, z: GLuint, w: GLuint) {
    let r = ctx.arb_set_param(ArbParamSet::Local, "glProgramLocalParameterI4uiNV", target, index, &ubits(&[x, y, z, w]), 1, None);
    ctx.record(r);
}

/// `glProgramLocalParameterI4uivNV`.
///
/// # Safety
/// `params` is null or points to four values.
pub unsafe fn glProgramLocalParameterI4uivNV(ctx: &mut Context, target: GLenum, index: GLuint, params: *const GLuint) {
    // SAFETY: forwarded contract.
    let v = unsafe { read(params, 4) };
    if v.len() == 4 {
        let r = ctx.arb_set_param(ArbParamSet::Local, "glProgramLocalParameterI4uivNV", target, index, &ubits(v), 1, None);
        ctx.record(r);
    }
}

/// `glProgramLocalParametersI4uivNV`.
///
/// # Safety
/// `params` is null or points to `4 * count` values.
pub unsafe fn glProgramLocalParametersI4uivNV(ctx: &mut Context, target: GLenum, index: GLuint, count: GLsizei, params: *const GLuint) {
    // SAFETY: forwarded contract.
    let v = unsafe { read(params, 4 * i64::from(count)) };
    if v.len() == 4 * count as usize {
        let r = ctx.arb_set_param(ArbParamSet::Local, "glProgramLocalParametersI4uivNV", target, index, &ubits(v), count, None);
        ctx.record(r);
    }
}

/// `glGetProgramEnvParameterIivNV`.
///
/// # Safety
/// `params` is null or points to four values.
pub unsafe fn glGetProgramEnvParameterIivNV(ctx: &mut Context, target: GLenum, index: GLuint, params: *mut GLint) {
    let r = ctx.arb_get_param(ArbParamSet::Env, "glGetProgramEnvParameterIivNV", target, index, None);
    // SAFETY: forwarded contract.
    unsafe { write_i(ctx, r, params) };
}

/// `glGetProgramEnvParameterIuivNV`.
///
/// # Safety
/// `params` is null or points to four values.
pub unsafe fn glGetProgramEnvParameterIuivNV(ctx: &mut Context, target: GLenum, index: GLuint, params: *mut GLuint) {
    let r = ctx.arb_get_param(ArbParamSet::Env, "glGetProgramEnvParameterIuivNV", target, index, None);
    // SAFETY: forwarded contract.
    unsafe { write_u(ctx, r, params) };
}

/// `glGetProgramLocalParameterIivNV`.
///
/// # Safety
/// `params` is null or points to four values.
pub unsafe fn glGetProgramLocalParameterIivNV(ctx: &mut Context, target: GLenum, index: GLuint, params: *mut GLint) {
    let r = ctx.arb_get_param(ArbParamSet::Local, "glGetProgramLocalParameterIivNV", target, index, None);
    // SAFETY: forwarded contract.
    unsafe { write_i(ctx, r, params) };
}

/// `glGetProgramLocalParameterIuivNV`.
///
/// # Safety
/// `params` is null or points to four values.
pub unsafe fn glGetProgramLocalParameterIuivNV(ctx: &mut Context, target: GLenum, index: GLuint, params: *mut GLuint) {
    let r = ctx.arb_get_param(ArbParamSet::Local, "glGetProgramLocalParameterIuivNV", target, index, None);
    // SAFETY: forwarded contract.
    unsafe { write_u(ctx, r, params) };
}

/// `glNamedProgramLocalParameterI4iEXT`.
#[allow(clippy::too_many_arguments)]
pub fn glNamedProgramLocalParameterI4iEXT(ctx: &mut Context, program: GLuint, target: GLenum, index: GLuint, x: GLint, y: GLint, z: GLint, w: GLint) {
    let r = ctx.arb_named_local("glNamedProgramLocalParameterI4iEXT", program, target, index, &ibits(&[x, y, z, w]), 1);
    ctx.record(r);
}

/// `glNamedProgramLocalParameterI4ivEXT`.
///
/// # Safety
/// `params` is null or points to four values.
pub unsafe fn glNamedProgramLocalParameterI4ivEXT(ctx: &mut Context, program: GLuint, target: GLenum, index: GLuint, params: *const GLint) {
    // SAFETY: forwarded contract.
    let v = unsafe { read(params, 4) };
    if v.len() == 4 {
        let r = ctx.arb_named_local("glNamedProgramLocalParameterI4ivEXT", program, target, index, &ibits(v), 1);
        ctx.record(r);
    }
}

/// `glNamedProgramLocalParametersI4ivEXT`.
///
/// # Safety
/// `params` is null or points to `4 * count` values.
pub unsafe fn glNamedProgramLocalParametersI4ivEXT(ctx: &mut Context, program: GLuint, target: GLenum, index: GLuint, count: GLsizei, params: *const GLint) {
    // SAFETY: forwarded contract.
    let v = unsafe { read(params, 4 * i64::from(count)) };
    if v.len() == 4 * count as usize {
        let r = ctx.arb_named_local("glNamedProgramLocalParametersI4ivEXT", program, target, index, &ibits(v), count);
        ctx.record(r);
    }
}

/// `glNamedProgramLocalParameterI4uiEXT`.
#[allow(clippy::too_many_arguments)]
pub fn glNamedProgramLocalParameterI4uiEXT(ctx: &mut Context, program: GLuint, target: GLenum, index: GLuint, x: GLuint, y: GLuint, z: GLuint, w: GLuint) {
    let r = ctx.arb_named_local("glNamedProgramLocalParameterI4uiEXT", program, target, index, &ubits(&[x, y, z, w]), 1);
    ctx.record(r);
}

/// `glNamedProgramLocalParameterI4uivEXT`.
///
/// # Safety
/// `params` is null or points to four values.
pub unsafe fn glNamedProgramLocalParameterI4uivEXT(ctx: &mut Context, program: GLuint, target: GLenum, index: GLuint, params: *const GLuint) {
    // SAFETY: forwarded contract.
    let v = unsafe { read(params, 4) };
    if v.len() == 4 {
        let r = ctx.arb_named_local("glNamedProgramLocalParameterI4uivEXT", program, target, index, &ubits(v), 1);
        ctx.record(r);
    }
}

/// `glNamedProgramLocalParametersI4uivEXT`.
///
/// # Safety
/// `params` is null or points to `4 * count` values.
pub unsafe fn glNamedProgramLocalParametersI4uivEXT(ctx: &mut Context, program: GLuint, target: GLenum, index: GLuint, count: GLsizei, params: *const GLuint) {
    // SAFETY: forwarded contract.
    let v = unsafe { read(params, 4 * i64::from(count)) };
    if v.len() == 4 * count as usize {
        let r = ctx.arb_named_local("glNamedProgramLocalParametersI4uivEXT", program, target, index, &ubits(v), count);
        ctx.record(r);
    }
}

/// `glGetNamedProgramLocalParameterIivEXT`.
///
/// # Safety
/// `params` is null or points to four values.
pub unsafe fn glGetNamedProgramLocalParameterIivEXT(ctx: &mut Context, program: GLuint, target: GLenum, index: GLuint, params: *mut GLint) {
    let r = ctx.arb_named_get_local("glGetNamedProgramLocalParameterIivEXT", program, target, index);
    // SAFETY: forwarded contract.
    unsafe { write_i(ctx, r, params) };
}

/// `glGetNamedProgramLocalParameterIuivEXT`.
///
/// # Safety
/// `params` is null or points to four values.
pub unsafe fn glGetNamedProgramLocalParameterIuivEXT(ctx: &mut Context, program: GLuint, target: GLenum, index: GLuint, params: *mut GLuint) {
    let r = ctx.arb_named_get_local("glGetNamedProgramLocalParameterIuivEXT", program, target, index);
    // SAFETY: forwarded contract.
    unsafe { write_u(ctx, r, params) };
}
