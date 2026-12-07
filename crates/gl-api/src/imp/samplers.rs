//! Sampler objects (GL 4.6 section 8.2).

use std::slice;

use gl_core::samplers::sampler_param_len;
use gl_core::textures::ParamVariant;
use gl_core::types::*;
use gl_core::{Context, GlError};

use super::textures::write_result;

fn done(ctx: &mut Context, r: Result<(), GlError>) {
    ctx.record(r);
}

/// `glGenSamplers`.
///
/// # Safety
/// `samplers` is null or points to room for `count` names.
pub unsafe fn glGenSamplers(ctx: &mut Context, count: GLsizei, samplers: *mut GLuint) {
    match ctx.gen_samplers(count) {
        Ok(v) => {
            if !samplers.is_null() {
                // SAFETY: the caller guarantees room for `count` names.
                unsafe { slice::from_raw_parts_mut(samplers, v.len()) }.copy_from_slice(&v);
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glCreateSamplers`.
///
/// # Safety
/// `samplers` is null or points to room for `n` names.
pub unsafe fn glCreateSamplers(ctx: &mut Context, n: GLsizei, samplers: *mut GLuint) {
    // SAFETY: forwarded contract.
    unsafe { glGenSamplers(ctx, n, samplers) }
}

/// `glDeleteSamplers`.
///
/// # Safety
/// `samplers` is null or points to `count` names.
pub unsafe fn glDeleteSamplers(ctx: &mut Context, count: GLsizei, samplers: *const GLuint) {
    if count < 0 {
        return ctx.error(GlError::invalid_value("glDeleteSamplers: n < 0"));
    }
    if samplers.is_null() {
        return;
    }
    // SAFETY: the caller guarantees `count` names.
    let names = unsafe { slice::from_raw_parts(samplers, count as usize) };
    let r = ctx.delete_samplers(names);
    done(ctx, r);
}

/// `glIsSampler`.
pub fn glIsSampler(ctx: &mut Context, sampler: GLuint) -> GLboolean {
    GLboolean::from(ctx.is_sampler(sampler))
}

/// `glBindSampler`.
pub fn glBindSampler(ctx: &mut Context, unit: GLuint, sampler: GLuint) {
    let r = ctx.bind_sampler(unit, sampler);
    done(ctx, r);
}

/// `glBindSamplers`.
///
/// # Safety
/// `samplers` is null or points to `count` names.
pub unsafe fn glBindSamplers(ctx: &mut Context, first: GLuint, count: GLsizei, samplers: *const GLuint) {
    // SAFETY: the caller guarantees `count` names when the pointer is not null.
    let names = (!samplers.is_null()).then(|| unsafe { slice::from_raw_parts(samplers, count.max(0) as usize) });
    let r = ctx.bind_samplers(first, count, names);
    done(ctx, r);
}

fn set(ctx: &mut Context, sampler: GLuint, pname: GLenum, values: Option<Vec<f64>>, variant: ParamVariant) {
    if let Some(v) = values {
        let r = ctx.sampler_parameter(sampler, pname, &v, variant);
        done(ctx, r);
    }
}

/// `glSamplerParameteri`.
pub fn glSamplerParameteri(ctx: &mut Context, sampler: GLuint, pname: GLenum, param: GLint) {
    set(ctx, sampler, pname, Some(vec![f64::from(param)]), ParamVariant::I);
}

/// `glSamplerParameterf`.
pub fn glSamplerParameterf(ctx: &mut Context, sampler: GLuint, pname: GLenum, param: GLfloat) {
    set(ctx, sampler, pname, Some(vec![f64::from(param)]), ParamVariant::F);
}

/// The values of a vector sampler command as `f64`. A `pname` that is no sampler parameter reads nothing: a
/// placeholder value goes to the core, which reports the error in GL's order (sampler first, then the enum).
///
/// # Safety
/// `p` is null or points to the values of `pname`.
unsafe fn read<T: Copy + Into<f64>>(p: *const T, pname: GLenum) -> Option<Vec<f64>> {
    if p.is_null() {
        return None;
    }
    let Some(n) = sampler_param_len(pname) else { return Some(vec![0.0]) };
    // SAFETY: non-null, and the caller guarantees `n` values.
    Some(unsafe { slice::from_raw_parts(p, n) }.iter().map(|&v| v.into()).collect())
}

/// `glSamplerParameteriv`.
///
/// # Safety
/// `param` points to the values of `pname`.
pub unsafe fn glSamplerParameteriv(ctx: &mut Context, sampler: GLuint, pname: GLenum, param: *const GLint) {
    // SAFETY: forwarded contract.
    set(ctx, sampler, pname, unsafe { read(param, pname) }, ParamVariant::Iv);
}

/// `glSamplerParameterfv`.
///
/// # Safety
/// `param` points to the values of `pname`.
pub unsafe fn glSamplerParameterfv(ctx: &mut Context, sampler: GLuint, pname: GLenum, param: *const GLfloat) {
    // SAFETY: forwarded contract.
    set(ctx, sampler, pname, unsafe { read(param, pname) }, ParamVariant::Fv);
}

/// `glSamplerParameterIiv`.
///
/// # Safety
/// `param` points to the values of `pname`.
pub unsafe fn glSamplerParameterIiv(ctx: &mut Context, sampler: GLuint, pname: GLenum, param: *const GLint) {
    // SAFETY: forwarded contract.
    set(ctx, sampler, pname, unsafe { read(param, pname) }, ParamVariant::Iiv);
}

/// `glSamplerParameterIuiv`.
///
/// # Safety
/// `param` points to the values of `pname`.
pub unsafe fn glSamplerParameterIuiv(ctx: &mut Context, sampler: GLuint, pname: GLenum, param: *const GLuint) {
    // SAFETY: forwarded contract.
    set(ctx, sampler, pname, unsafe { read(param, pname) }, ParamVariant::Iuiv);
}

/// `glGetSamplerParameteriv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetSamplerParameteriv(ctx: &mut Context, sampler: GLuint, pname: GLenum, params: *mut GLint) {
    let r = ctx.get_sampler_parameter(sampler, pname, ParamVariant::Iv);
    // SAFETY: forwarded contract.
    unsafe { write_result(ctx, r, params, |v, o| v.write_i32(o)) }
}

/// `glGetSamplerParameterfv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetSamplerParameterfv(ctx: &mut Context, sampler: GLuint, pname: GLenum, params: *mut GLfloat) {
    let r = ctx.get_sampler_parameter(sampler, pname, ParamVariant::Fv);
    // SAFETY: forwarded contract.
    unsafe { write_result(ctx, r, params, |v, o| v.write_f32(o)) }
}

/// `glGetSamplerParameterIiv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetSamplerParameterIiv(ctx: &mut Context, sampler: GLuint, pname: GLenum, params: *mut GLint) {
    let r = ctx.get_sampler_parameter(sampler, pname, ParamVariant::Iiv);
    // SAFETY: forwarded contract.
    unsafe { write_result(ctx, r, params, |v, o| v.write_i32(o)) }
}

/// `glGetSamplerParameterIuiv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetSamplerParameterIuiv(ctx: &mut Context, sampler: GLuint, pname: GLenum, params: *mut GLuint) {
    let r = ctx.get_sampler_parameter(sampler, pname, ParamVariant::Iuiv);
    // SAFETY: forwarded contract.
    unsafe {
        write_result(ctx, r, params, |v, o| {
            let mut tmp = vec![0i64; o.len()];
            v.write_i64(&mut tmp);
            for (x, t) in o.iter_mut().zip(tmp) {
                *x = t as u32;
            }
        })
    }
}
