//! GL_NV_register_combiners and GL_NV_register_combiners2 (the combiner commands). State and logic:
//! `gl_core::register_combiners`.

use std::slice;

use gl_core::types::*;
use gl_core::{Context, GlError};

/// Writes a query result as an integer (`GLint`), `f64` values are truncated.
///
/// # Safety
/// `params` is null or points to one writable value.
unsafe fn write_i(params: *mut GLint, v: f64) {
    if !params.is_null() {
        // SAFETY: forwarded contract.
        unsafe { params.write(v as GLint) };
    }
}

/// Writes a query result as a float.
///
/// # Safety
/// `params` is null or points to one writable value.
unsafe fn write_f(params: *mut GLfloat, v: f64) {
    if !params.is_null() {
        // SAFETY: forwarded contract.
        unsafe { params.write(v as GLfloat) };
    }
}

/// `glCombinerParameterfNV`.
pub fn glCombinerParameterfNV(ctx: &mut Context, pname: GLenum, param: GLfloat) {
    let r = ctx.combiner_parameter(pname, &[f64::from(param)]);
    ctx.record(r);
}

/// `glCombinerParameteriNV`.
pub fn glCombinerParameteriNV(ctx: &mut Context, pname: GLenum, param: GLint) {
    let r = ctx.combiner_parameter(pname, &[f64::from(param)]);
    ctx.record(r);
}

/// `glCombinerParameterfvNV`.
///
/// # Safety
/// `params` points to the values of `pname` (one, or four for the constant colors).
pub unsafe fn glCombinerParameterfvNV(ctx: &mut Context, pname: GLenum, params: *const GLfloat) {
    let n = if pname == gl_core::enums::GL_CONSTANT_COLOR0_NV || pname == gl_core::enums::GL_CONSTANT_COLOR1_NV { 4 } else { 1 };
    if params.is_null() {
        return ctx.error(GlError::invalid_value("glCombinerParameterfvNV: null params"));
    }
    // SAFETY: forwarded contract.
    let v: Vec<f64> = unsafe { slice::from_raw_parts(params, n) }.iter().map(|&x| f64::from(x)).collect();
    let r = ctx.combiner_parameter(pname, &v);
    ctx.record(r);
}

/// `glCombinerParameterivNV`.
///
/// # Safety
/// `params` points to the values of `pname` (one, or four for the constant colors).
pub unsafe fn glCombinerParameterivNV(ctx: &mut Context, pname: GLenum, params: *const GLint) {
    let n = if pname == gl_core::enums::GL_CONSTANT_COLOR0_NV || pname == gl_core::enums::GL_CONSTANT_COLOR1_NV { 4 } else { 1 };
    if params.is_null() {
        return ctx.error(GlError::invalid_value("glCombinerParameterivNV: null params"));
    }
    // SAFETY: forwarded contract.
    let v: Vec<f64> = unsafe { slice::from_raw_parts(params, n) }.iter().map(|&x| f64::from(x)).collect();
    let r = ctx.combiner_parameter(pname, &v);
    ctx.record(r);
}

/// `glCombinerInputNV`.
pub fn glCombinerInputNV(ctx: &mut Context, stage: GLenum, portion: GLenum, variable: GLenum, input: GLenum, mapping: GLenum, component_usage: GLenum) {
    let r = ctx.combiner_input(stage, portion, variable, input, mapping, component_usage);
    ctx.record(r);
}

/// `glCombinerOutputNV`.
#[allow(clippy::too_many_arguments)]
pub fn glCombinerOutputNV(
    ctx: &mut Context,
    stage: GLenum,
    portion: GLenum,
    ab_output: GLenum,
    cd_output: GLenum,
    sum_output: GLenum,
    scale: GLenum,
    bias: GLenum,
    ab_dot_product: GLboolean,
    cd_dot_product: GLboolean,
    mux_sum: GLboolean,
) {
    let r = ctx.combiner_output(stage, portion, ab_output, cd_output, sum_output, scale, bias, ab_dot_product != 0, cd_dot_product != 0, mux_sum != 0);
    ctx.record(r);
}

/// `glFinalCombinerInputNV`.
pub fn glFinalCombinerInputNV(ctx: &mut Context, variable: GLenum, input: GLenum, mapping: GLenum, component_usage: GLenum) {
    let r = ctx.final_combiner_input(variable, input, mapping, component_usage);
    ctx.record(r);
}

/// `glGetCombinerInputParameterfvNV`.
///
/// # Safety
/// `params` is null or points to one writable value.
pub unsafe fn glGetCombinerInputParameterfvNV(ctx: &mut Context, stage: GLenum, portion: GLenum, variable: GLenum, pname: GLenum, params: *mut GLfloat) {
    match ctx.get_combiner_input_parameter(stage, portion, variable, pname) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_f(params, v) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetCombinerInputParameterivNV`.
///
/// # Safety
/// `params` is null or points to one writable value.
pub unsafe fn glGetCombinerInputParameterivNV(ctx: &mut Context, stage: GLenum, portion: GLenum, variable: GLenum, pname: GLenum, params: *mut GLint) {
    match ctx.get_combiner_input_parameter(stage, portion, variable, pname) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_i(params, v) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetCombinerOutputParameterfvNV`.
///
/// # Safety
/// `params` is null or points to one writable value.
pub unsafe fn glGetCombinerOutputParameterfvNV(ctx: &mut Context, stage: GLenum, portion: GLenum, pname: GLenum, params: *mut GLfloat) {
    match ctx.get_combiner_output_parameter(stage, portion, pname) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_f(params, v) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetCombinerOutputParameterivNV`.
///
/// # Safety
/// `params` is null or points to one writable value.
pub unsafe fn glGetCombinerOutputParameterivNV(ctx: &mut Context, stage: GLenum, portion: GLenum, pname: GLenum, params: *mut GLint) {
    match ctx.get_combiner_output_parameter(stage, portion, pname) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_i(params, v) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetFinalCombinerInputParameterfvNV`.
///
/// # Safety
/// `params` is null or points to one writable value.
pub unsafe fn glGetFinalCombinerInputParameterfvNV(ctx: &mut Context, variable: GLenum, pname: GLenum, params: *mut GLfloat) {
    match ctx.get_final_combiner_input_parameter(variable, pname) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_f(params, v) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetFinalCombinerInputParameterivNV`.
///
/// # Safety
/// `params` is null or points to one writable value.
pub unsafe fn glGetFinalCombinerInputParameterivNV(ctx: &mut Context, variable: GLenum, pname: GLenum, params: *mut GLint) {
    match ctx.get_final_combiner_input_parameter(variable, pname) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_i(params, v) },
        Err(e) => ctx.error(e),
    }
}

/// `glCombinerStageParameterfvNV`.
///
/// # Safety
/// `params` points to four readable floats.
pub unsafe fn glCombinerStageParameterfvNV(ctx: &mut Context, stage: GLenum, pname: GLenum, params: *const GLfloat) {
    if params.is_null() {
        return ctx.error(GlError::invalid_value("glCombinerStageParameterfvNV: null params"));
    }
    // SAFETY: forwarded contract.
    let v: Vec<f64> = unsafe { slice::from_raw_parts(params, 4) }.iter().map(|&x| f64::from(x)).collect();
    let r = ctx.combiner_stage_parameter(stage, pname, &v);
    ctx.record(r);
}

/// `glGetCombinerStageParameterfvNV`.
///
/// # Safety
/// `params` is null or points to four writable floats.
pub unsafe fn glGetCombinerStageParameterfvNV(ctx: &mut Context, stage: GLenum, pname: GLenum, params: *mut GLfloat) {
    match ctx.get_combiner_stage_parameter(stage, pname) {
        Ok(c) => {
            if !params.is_null() {
                // SAFETY: forwarded contract.
                unsafe { slice::from_raw_parts_mut(params, 4) }.copy_from_slice(&c);
            }
        }
        Err(e) => ctx.error(e),
    }
}
