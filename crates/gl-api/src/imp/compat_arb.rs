//! ARB_vertex_program / ARB_fragment_program, EXT_gpu_program_parameters, the EXT_direct_state_access named
//! program commands and ATI_fragment_shader (state: `gl_core::compat::{arb_program, arb_params, ati}`).

use std::ffi::c_void;
use std::slice;

use gl_core::compat::ArbParamSet;
use gl_core::types::*;
use gl_core::{Context, GlResult};

use super::shaders::write_iv;

/// The `n` values at `p` (empty for a null pointer or `n <= 0`).
///
/// # Safety
/// `p` is null or points to `n` readable values.
unsafe fn read<'a, T>(p: *const T, n: i64) -> &'a [T] {
    if p.is_null() || n <= 0 {
        return &[];
    }
    // SAFETY: non-null, and the caller guarantees `n` values.
    unsafe { slice::from_raw_parts(p, n as usize) }
}

/// The 4 floats a parameter command reads, bit-exact (`None` for a null pointer).
///
/// # Safety
/// `p` is null or points to 4 readable values.
unsafe fn read4(p: *const GLfloat) -> Option<[f32; 4]> {
    // SAFETY: forwarded contract.
    let v = unsafe { read(p, 4) };
    (v.len() == 4).then(|| [v[0], v[1], v[2], v[3]])
}

/// The 4 doubles a parameter command reads, rounded to float (`None` for a null pointer).
///
/// # Safety
/// `p` is null or points to 4 readable values.
unsafe fn read4d(p: *const GLdouble) -> Option<[f32; 4]> {
    // SAFETY: forwarded contract.
    let v = unsafe { read(p, 4) };
    (v.len() == 4).then(|| [v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32])
}

/// `count` vec4s (at most the limit plus one: more is an error before the data is looked at).
///
/// # Safety
/// `p` is null or points to `count * 4` readable floats.
unsafe fn read_vec4s(p: *const GLfloat, count: GLsizei) -> Vec<f32> {
    // SAFETY: forwarded contract; the clamp only matters for counts that fail validation.
    unsafe { read(p, i64::from(count.clamp(0, 4097)) * 4) }.to_vec()
}

/// Writes 4 floats / doubles, or records the error.
///
/// # Safety
/// `p` is null or points to room for 4 values.
unsafe fn write4<T>(ctx: &mut Context, r: GlResult<[f32; 4]>, p: *mut T, conv: impl Fn(f32) -> T) {
    match r {
        Ok(v) => {
            if !p.is_null() {
                // SAFETY: non-null, and the caller guarantees room for 4 values.
                let out = unsafe { slice::from_raw_parts_mut(p, 4) };
                for (o, x) in out.iter_mut().zip(v) {
                    *o = conv(x);
                }
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// Writes the bytes of a program string (no terminator).
///
/// # Safety
/// `p` is null or points to room for the string (`GL_PROGRAM_LENGTH_ARB` bytes).
unsafe fn write_bytes(ctx: &mut Context, r: GlResult<Vec<u8>>, p: *mut c_void) {
    match r {
        Ok(v) => {
            if !p.is_null() {
                // SAFETY: non-null, and the caller guarantees room for the program string.
                unsafe { slice::from_raw_parts_mut(p.cast::<u8>(), v.len()) }.copy_from_slice(&v);
            }
        }
        Err(e) => ctx.error(e),
    }
}

// -- program objects

/// `glGenProgramsARB`.
///
/// # Safety
/// `programs` is null or points to room for `n` names.
pub unsafe fn glGenProgramsARB(ctx: &mut Context, n: GLsizei, programs: *mut GLuint) {
    match ctx.gen_programs_arb(n) {
        Ok(v) => {
            if !programs.is_null() {
                // SAFETY: the caller guarantees room for `n` names.
                unsafe { slice::from_raw_parts_mut(programs, v.len()) }.copy_from_slice(&v);
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glDeleteProgramsARB`.
///
/// # Safety
/// `programs` is null or points to `n` names.
pub unsafe fn glDeleteProgramsARB(ctx: &mut Context, n: GLsizei, programs: *const GLuint) {
    // SAFETY: forwarded contract.
    let names = unsafe { read(programs, i64::from(n)) };
    let r = ctx.delete_programs_arb(n, names);
    ctx.record(r);
}

/// `glIsProgramARB`.
pub fn glIsProgramARB(ctx: &mut Context, program: GLuint) -> GLboolean {
    GLboolean::from(ctx.is_program_arb(program))
}

/// `glBindProgramARB`.
pub fn glBindProgramARB(ctx: &mut Context, target: GLenum, program: GLuint) {
    let r = ctx.bind_program_arb(target, program);
    ctx.record(r);
}

/// `glProgramStringARB`.
///
/// # Safety
/// `string` is null or points to `len` bytes.
pub unsafe fn glProgramStringARB(ctx: &mut Context, target: GLenum, format: GLenum, len: GLsizei, string: *const c_void) {
    // SAFETY: forwarded contract.
    let bytes = unsafe { read(string.cast::<u8>(), i64::from(len)) };
    let r = ctx.program_string_arb(target, format, len, bytes);
    ctx.record(r);
}

/// `glGetProgramStringARB`.
///
/// # Safety
/// `string` is null or points to room for the program string.
pub unsafe fn glGetProgramStringARB(ctx: &mut Context, target: GLenum, pname: GLenum, string: *mut c_void) {
    let r = ctx.get_program_string_arb(target, pname);
    // SAFETY: forwarded contract.
    unsafe { write_bytes(ctx, r, string) };
}

/// `glGetProgramivARB`.
///
/// # Safety
/// `params` is null or writable.
pub unsafe fn glGetProgramivARB(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLint) {
    let r = ctx.get_program_iv_arb(target, pname);
    // SAFETY: forwarded contract.
    unsafe { write_iv(ctx, r, params) };
}

// -- parameters

/// `glProgramEnvParameter4fARB`.
pub fn glProgramEnvParameter4fARB(ctx: &mut Context, target: GLenum, index: GLuint, x: GLfloat, y: GLfloat, z: GLfloat, w: GLfloat) {
    let r = ctx.arb_set_param(ArbParamSet::Env, "glProgramEnvParameter4fARB", target, index, &[x, y, z, w], 1, None);
    ctx.record(r);
}

/// `glProgramEnvParameter4dARB`.
pub fn glProgramEnvParameter4dARB(ctx: &mut Context, target: GLenum, index: GLuint, x: GLdouble, y: GLdouble, z: GLdouble, w: GLdouble) {
    let r = ctx.arb_set_param(ArbParamSet::Env, "glProgramEnvParameter4dARB", target, index, &[x as f32, y as f32, z as f32, w as f32], 1, None);
    ctx.record(r);
}

/// `glProgramEnvParameter4fvARB`.
///
/// # Safety
/// `params` is null or points to 4 values.
pub unsafe fn glProgramEnvParameter4fvARB(ctx: &mut Context, target: GLenum, index: GLuint, params: *const GLfloat) {
    // SAFETY: forwarded contract.
    let Some(v) = (unsafe { read4(params) }) else { return };
    let r = ctx.arb_set_param(ArbParamSet::Env, "glProgramEnvParameter4fvARB", target, index, &v, 1, None);
    ctx.record(r);
}

/// `glProgramEnvParameter4dvARB`.
///
/// # Safety
/// `params` is null or points to 4 values.
pub unsafe fn glProgramEnvParameter4dvARB(ctx: &mut Context, target: GLenum, index: GLuint, params: *const GLdouble) {
    // SAFETY: forwarded contract.
    let Some(v) = (unsafe { read4d(params) }) else { return };
    let r = ctx.arb_set_param(ArbParamSet::Env, "glProgramEnvParameter4dvARB", target, index, &v, 1, None);
    ctx.record(r);
}

/// `glProgramLocalParameter4fARB`.
pub fn glProgramLocalParameter4fARB(ctx: &mut Context, target: GLenum, index: GLuint, x: GLfloat, y: GLfloat, z: GLfloat, w: GLfloat) {
    let r = ctx.arb_set_param(ArbParamSet::Local, "glProgramLocalParameter4fARB", target, index, &[x, y, z, w], 1, None);
    ctx.record(r);
}

/// `glProgramLocalParameter4dARB`.
pub fn glProgramLocalParameter4dARB(ctx: &mut Context, target: GLenum, index: GLuint, x: GLdouble, y: GLdouble, z: GLdouble, w: GLdouble) {
    let r = ctx.arb_set_param(ArbParamSet::Local, "glProgramLocalParameter4dARB", target, index, &[x as f32, y as f32, z as f32, w as f32], 1, None);
    ctx.record(r);
}

/// `glProgramLocalParameter4fvARB`.
///
/// # Safety
/// `params` is null or points to 4 values.
pub unsafe fn glProgramLocalParameter4fvARB(ctx: &mut Context, target: GLenum, index: GLuint, params: *const GLfloat) {
    // SAFETY: forwarded contract.
    let Some(v) = (unsafe { read4(params) }) else { return };
    let r = ctx.arb_set_param(ArbParamSet::Local, "glProgramLocalParameter4fvARB", target, index, &v, 1, None);
    ctx.record(r);
}

/// `glProgramLocalParameter4dvARB`.
///
/// # Safety
/// `params` is null or points to 4 values.
pub unsafe fn glProgramLocalParameter4dvARB(ctx: &mut Context, target: GLenum, index: GLuint, params: *const GLdouble) {
    // SAFETY: forwarded contract.
    let Some(v) = (unsafe { read4d(params) }) else { return };
    let r = ctx.arb_set_param(ArbParamSet::Local, "glProgramLocalParameter4dvARB", target, index, &v, 1, None);
    ctx.record(r);
}

/// `glProgramEnvParameters4fvEXT`.
///
/// # Safety
/// `params` is null or points to `count * 4` values.
pub unsafe fn glProgramEnvParameters4fvEXT(ctx: &mut Context, target: GLenum, index: GLuint, count: GLsizei, params: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { read_vec4s(params, count) };
    let r = ctx.arb_set_param(ArbParamSet::Env, "glProgramEnvParameters4fvEXT", target, index, &v, count, None);
    ctx.record(r);
}

/// `glProgramLocalParameters4fvEXT`.
///
/// # Safety
/// `params` is null or points to `count * 4` values.
pub unsafe fn glProgramLocalParameters4fvEXT(ctx: &mut Context, target: GLenum, index: GLuint, count: GLsizei, params: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { read_vec4s(params, count) };
    let r = ctx.arb_set_param(ArbParamSet::Local, "glProgramLocalParameters4fvEXT", target, index, &v, count, None);
    ctx.record(r);
}

/// `glGetProgramEnvParameterfvARB`.
///
/// # Safety
/// `params` is null or points to room for 4 values.
pub unsafe fn glGetProgramEnvParameterfvARB(ctx: &mut Context, target: GLenum, index: GLuint, params: *mut GLfloat) {
    let r = ctx.arb_get_param(ArbParamSet::Env, "glGetProgramEnvParameterfvARB", target, index, None);
    // SAFETY: forwarded contract.
    unsafe { write4(ctx, r, params, |x| x) };
}

/// `glGetProgramEnvParameterdvARB`.
///
/// # Safety
/// `params` is null or points to room for 4 values.
pub unsafe fn glGetProgramEnvParameterdvARB(ctx: &mut Context, target: GLenum, index: GLuint, params: *mut GLdouble) {
    let r = ctx.arb_get_param(ArbParamSet::Env, "glGetProgramEnvParameterdvARB", target, index, None);
    // SAFETY: forwarded contract.
    unsafe { write4(ctx, r, params, f64::from) };
}

/// `glGetProgramLocalParameterfvARB`.
///
/// # Safety
/// `params` is null or points to room for 4 values.
pub unsafe fn glGetProgramLocalParameterfvARB(ctx: &mut Context, target: GLenum, index: GLuint, params: *mut GLfloat) {
    let r = ctx.arb_get_param(ArbParamSet::Local, "glGetProgramLocalParameterfvARB", target, index, None);
    // SAFETY: forwarded contract.
    unsafe { write4(ctx, r, params, |x| x) };
}

/// `glGetProgramLocalParameterdvARB`.
///
/// # Safety
/// `params` is null or points to room for 4 values.
pub unsafe fn glGetProgramLocalParameterdvARB(ctx: &mut Context, target: GLenum, index: GLuint, params: *mut GLdouble) {
    let r = ctx.arb_get_param(ArbParamSet::Local, "glGetProgramLocalParameterdvARB", target, index, None);
    // SAFETY: forwarded contract.
    unsafe { write4(ctx, r, params, f64::from) };
}

// -- EXT_direct_state_access: named programs

/// `glNamedProgramStringEXT`.
///
/// # Safety
/// `string` is null or points to `len` bytes.
pub unsafe fn glNamedProgramStringEXT(ctx: &mut Context, program: GLuint, target: GLenum, format: GLenum, len: GLsizei, string: *const c_void) {
    // SAFETY: forwarded contract.
    let bytes = unsafe { read(string.cast::<u8>(), i64::from(len)) };
    let r = ctx.named_program_string(program, target, format, len, bytes);
    ctx.record(r);
}

/// `glGetNamedProgramStringEXT`.
///
/// # Safety
/// `string` is null or points to room for the program string.
pub unsafe fn glGetNamedProgramStringEXT(ctx: &mut Context, program: GLuint, target: GLenum, pname: GLenum, string: *mut c_void) {
    let r = ctx.get_named_program_string(program, target, pname);
    // SAFETY: forwarded contract.
    unsafe { write_bytes(ctx, r, string) };
}

/// `glGetNamedProgramivEXT`.
///
/// # Safety
/// `params` is null or writable.
pub unsafe fn glGetNamedProgramivEXT(ctx: &mut Context, program: GLuint, target: GLenum, pname: GLenum, params: *mut GLint) {
    let r = ctx.get_named_program_iv(program, target, pname);
    // SAFETY: forwarded contract.
    unsafe { write_iv(ctx, r, params) };
}

/// `glNamedProgramLocalParameter4fEXT`.
pub fn glNamedProgramLocalParameter4fEXT(ctx: &mut Context, program: GLuint, target: GLenum, index: GLuint, x: GLfloat, y: GLfloat, z: GLfloat, w: GLfloat) {
    let r = ctx.arb_named_local("glNamedProgramLocalParameter4fEXT", program, target, index, &[x, y, z, w], 1);
    ctx.record(r);
}

/// `glNamedProgramLocalParameter4dEXT`.
pub fn glNamedProgramLocalParameter4dEXT(ctx: &mut Context, program: GLuint, target: GLenum, index: GLuint, x: GLdouble, y: GLdouble, z: GLdouble, w: GLdouble) {
    let r = ctx.arb_named_local("glNamedProgramLocalParameter4dEXT", program, target, index, &[x as f32, y as f32, z as f32, w as f32], 1);
    ctx.record(r);
}

/// `glNamedProgramLocalParameter4fvEXT`.
///
/// # Safety
/// `params` is null or points to 4 values.
pub unsafe fn glNamedProgramLocalParameter4fvEXT(ctx: &mut Context, program: GLuint, target: GLenum, index: GLuint, params: *const GLfloat) {
    // SAFETY: forwarded contract.
    let Some(v) = (unsafe { read4(params) }) else { return };
    let r = ctx.arb_named_local("glNamedProgramLocalParameter4fvEXT", program, target, index, &v, 1);
    ctx.record(r);
}

/// `glNamedProgramLocalParameter4dvEXT`.
///
/// # Safety
/// `params` is null or points to 4 values.
pub unsafe fn glNamedProgramLocalParameter4dvEXT(ctx: &mut Context, program: GLuint, target: GLenum, index: GLuint, params: *const GLdouble) {
    // SAFETY: forwarded contract.
    let Some(v) = (unsafe { read4d(params) }) else { return };
    let r = ctx.arb_named_local("glNamedProgramLocalParameter4dvEXT", program, target, index, &v, 1);
    ctx.record(r);
}

/// `glNamedProgramLocalParameters4fvEXT`.
///
/// # Safety
/// `params` is null or points to `count * 4` values.
pub unsafe fn glNamedProgramLocalParameters4fvEXT(ctx: &mut Context, program: GLuint, target: GLenum, index: GLuint, count: GLsizei, params: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { read_vec4s(params, count) };
    let r = ctx.arb_named_local("glNamedProgramLocalParameters4fvEXT", program, target, index, &v, count);
    ctx.record(r);
}

/// `glGetNamedProgramLocalParameterfvEXT`.
///
/// # Safety
/// `params` is null or points to room for 4 values.
pub unsafe fn glGetNamedProgramLocalParameterfvEXT(ctx: &mut Context, program: GLuint, target: GLenum, index: GLuint, params: *mut GLfloat) {
    let r = ctx.arb_named_get_local("glGetNamedProgramLocalParameterfvEXT", program, target, index);
    // SAFETY: forwarded contract.
    unsafe { write4(ctx, r, params, |x| x) };
}

/// `glGetNamedProgramLocalParameterdvEXT`.
///
/// # Safety
/// `params` is null or points to room for 4 values.
pub unsafe fn glGetNamedProgramLocalParameterdvEXT(ctx: &mut Context, program: GLuint, target: GLenum, index: GLuint, params: *mut GLdouble) {
    let r = ctx.arb_named_get_local("glGetNamedProgramLocalParameterdvEXT", program, target, index);
    // SAFETY: forwarded contract.
    unsafe { write4(ctx, r, params, f64::from) };
}

// -- ATI_fragment_shader

/// `glGenFragmentShadersATI`.
pub fn glGenFragmentShadersATI(ctx: &mut Context, range: GLuint) -> GLuint {
    // (A range above `i32::MAX` is as out of memory as one above the cap.)
    match ctx.gen_fragment_shaders_ati(i32::try_from(range).unwrap_or(i32::MAX)) {
        Ok(first) => first,
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

/// `glBindFragmentShaderATI`.
pub fn glBindFragmentShaderATI(ctx: &mut Context, id: GLuint) {
    let r = ctx.bind_fragment_shader_ati(id);
    ctx.record(r);
}

/// `glDeleteFragmentShaderATI`.
pub fn glDeleteFragmentShaderATI(ctx: &mut Context, id: GLuint) {
    let r = ctx.delete_fragment_shader_ati(id);
    ctx.record(r);
}

/// `glBeginFragmentShaderATI`.
pub fn glBeginFragmentShaderATI(ctx: &mut Context) {
    let r = ctx.begin_fragment_shader_ati();
    ctx.record(r);
}

/// `glEndFragmentShaderATI`.
pub fn glEndFragmentShaderATI(ctx: &mut Context) {
    let r = ctx.end_fragment_shader_ati();
    ctx.record(r);
}

/// `glPassTexCoordATI`.
pub fn glPassTexCoordATI(ctx: &mut Context, dst: GLuint, coord: GLuint, swizzle: GLenum) {
    let r = ctx.ati_tex_op("glPassTexCoordATI", false, dst, coord, swizzle);
    ctx.record(r);
}

/// `glSampleMapATI`.
pub fn glSampleMapATI(ctx: &mut Context, dst: GLuint, interp: GLuint, swizzle: GLenum) {
    let r = ctx.ati_tex_op("glSampleMapATI", true, dst, interp, swizzle);
    ctx.record(r);
}

/// `glColorFragmentOp1ATI`.
pub fn glColorFragmentOp1ATI(ctx: &mut Context, op: GLenum, dst: GLuint, dst_mask: GLuint, dst_mod: GLuint, a1: GLuint, a1_rep: GLuint, a1_mod: GLuint) {
    let r = ctx.ati_alu_op("glColorFragmentOp1ATI", false, op, dst, dst_mask, dst_mod, &[[a1, a1_rep, a1_mod]]);
    ctx.record(r);
}

/// `glColorFragmentOp2ATI`.
pub fn glColorFragmentOp2ATI(
    ctx: &mut Context, op: GLenum, dst: GLuint, dst_mask: GLuint, dst_mod: GLuint, a1: GLuint, a1_rep: GLuint, a1_mod: GLuint, a2: GLuint, a2_rep: GLuint,
    a2_mod: GLuint,
) {
    let r = ctx.ati_alu_op("glColorFragmentOp2ATI", false, op, dst, dst_mask, dst_mod, &[[a1, a1_rep, a1_mod], [a2, a2_rep, a2_mod]]);
    ctx.record(r);
}

/// `glColorFragmentOp3ATI`.
pub fn glColorFragmentOp3ATI(
    ctx: &mut Context, op: GLenum, dst: GLuint, dst_mask: GLuint, dst_mod: GLuint, a1: GLuint, a1_rep: GLuint, a1_mod: GLuint, a2: GLuint, a2_rep: GLuint,
    a2_mod: GLuint, a3: GLuint, a3_rep: GLuint, a3_mod: GLuint,
) {
    let r = ctx.ati_alu_op(
        "glColorFragmentOp3ATI",
        false,
        op,
        dst,
        dst_mask,
        dst_mod,
        &[[a1, a1_rep, a1_mod], [a2, a2_rep, a2_mod], [a3, a3_rep, a3_mod]],
    );
    ctx.record(r);
}

/// `glAlphaFragmentOp1ATI`.
pub fn glAlphaFragmentOp1ATI(ctx: &mut Context, op: GLenum, dst: GLuint, dst_mod: GLuint, a1: GLuint, a1_rep: GLuint, a1_mod: GLuint) {
    let r = ctx.ati_alu_op("glAlphaFragmentOp1ATI", true, op, dst, 0, dst_mod, &[[a1, a1_rep, a1_mod]]);
    ctx.record(r);
}

/// `glAlphaFragmentOp2ATI`.
pub fn glAlphaFragmentOp2ATI(
    ctx: &mut Context, op: GLenum, dst: GLuint, dst_mod: GLuint, a1: GLuint, a1_rep: GLuint, a1_mod: GLuint, a2: GLuint, a2_rep: GLuint, a2_mod: GLuint,
) {
    let r = ctx.ati_alu_op("glAlphaFragmentOp2ATI", true, op, dst, 0, dst_mod, &[[a1, a1_rep, a1_mod], [a2, a2_rep, a2_mod]]);
    ctx.record(r);
}

/// `glAlphaFragmentOp3ATI`.
pub fn glAlphaFragmentOp3ATI(
    ctx: &mut Context, op: GLenum, dst: GLuint, dst_mod: GLuint, a1: GLuint, a1_rep: GLuint, a1_mod: GLuint, a2: GLuint, a2_rep: GLuint, a2_mod: GLuint,
    a3: GLuint, a3_rep: GLuint, a3_mod: GLuint,
) {
    let r = ctx.ati_alu_op("glAlphaFragmentOp3ATI", true, op, dst, 0, dst_mod, &[[a1, a1_rep, a1_mod], [a2, a2_rep, a2_mod], [a3, a3_rep, a3_mod]]);
    ctx.record(r);
}

/// `glSetFragmentShaderConstantATI`.
///
/// # Safety
/// `value` is null or points to 4 floats.
pub unsafe fn glSetFragmentShaderConstantATI(ctx: &mut Context, dst: GLuint, value: *const GLfloat) {
    // SAFETY: forwarded contract.
    let Some(v) = (unsafe { read4(value) }) else { return };
    let r = ctx.set_fragment_shader_constant_ati(dst, v);
    ctx.record(r);
}
