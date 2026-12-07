//! ARB program parameters and state queries (port of `setParam` / `getParam` / the named-program parameter
//! commands / the compatibility branch of `getParameter` in `src/gl/context-arbprog.ts`).
//!
//! Environment parameters live in the context (`ArbState::env`, per target), local parameters in the program
//! object. Float arrays are stored bit-exactly (NV_fragment_program_option `UP*` unpack NaN patterns); doubles
//! are rounded to float.

#![allow(dead_code)]

use gl_shader::arbprogram::{ArbKind, ARB_LIMITS};

use super::arb_program::kind_index;
use crate::enums::*;
use crate::ff::math::{identity, transpose, Mat4};
use crate::ff::MatrixStack;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// Which parameter array a command addresses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ArbParamSet {
    Env,
    Local,
}

impl ArbParamSet {
    fn max(self) -> usize {
        match self {
            ArbParamSet::Env => ARB_LIMITS.max_env,
            ArbParamSet::Local => ARB_LIMITS.max_local,
        }
    }
}

/// `GL_COLOR` (the color matrix mode).
const COLOR: u32 = 0x1800;

fn mat(m: &Mat4) -> Values {
    Values::new(&m.map(Value::Float))
}

impl Context {
    /// `setParam`: writes `count` vec4 parameters from `index` (`v` holds `count * 4` floats). `named`: the program
    /// object of an EXT_direct_state_access command (local parameters only; 0 and the default: the bound one).
    pub fn arb_set_param(&mut self, set: ArbParamSet, func: &str, target: GLenum, index: u32, v: &[f32], count: i32, named: Option<u32>) -> GlResult<()> {
        self.compat_only(func)?;
        let kind = Self::arb_kind(target, func)?;
        if count < 0 {
            return Err(GlError::invalid_value(format!("{func}: negative count")));
        }
        let count = count as usize;
        if index as usize + count > set.max() {
            return Err(GlError::invalid_value(format!("{func}: index out of range")));
        }
        if v.len() < count * 4 {
            return Err(GlError::invalid_value(format!("{func}: not enough values")));
        }
        let at = index as usize * 4;
        let src = &v[..count * 4];
        match set {
            ArbParamSet::Env => {
                let k = kind_index(kind);
                let env = &mut self.compat.arb.env[k];
                if env.len() < (ARB_LIMITS.max_env * 4) {
                    env.resize(ARB_LIMITS.max_env * 4, 0.0);
                }
                env[at..at + src.len()].copy_from_slice(src);
                self.compat.arb.env_version[k] += 1;
            }
            ArbParamSet::Local => {
                let name = named.unwrap_or_else(|| self.arb_bound(kind));
                self.arb_with(kind, name, |o| {
                    if o.local.len() < ARB_LIMITS.max_local * 4 {
                        o.local.resize(ARB_LIMITS.max_local * 4, 0.0);
                    }
                    o.local[at..at + src.len()].copy_from_slice(src);
                    o.local_version += 1;
                });
            }
        }
        Ok(())
    }

    /// `getParam`: the vec4 at `index`.
    pub fn arb_get_param(&mut self, set: ArbParamSet, func: &str, target: GLenum, index: u32, named: Option<u32>) -> GlResult<[f32; 4]> {
        self.compat_only(func)?;
        let kind = Self::arb_kind(target, func)?;
        if index as usize >= set.max() {
            return Err(GlError::invalid_value(format!("{func}: index out of range")));
        }
        let at = index as usize * 4;
        let pick = |s: &[f32]| -> [f32; 4] {
            let mut out = [0.0f32; 4];
            for (i, o) in out.iter_mut().enumerate() {
                *o = s.get(at + i).copied().unwrap_or(0.0);
            }
            out
        };
        Ok(match set {
            ArbParamSet::Env => pick(&self.compat.arb.env[kind_index(kind)]),
            ArbParamSet::Local => {
                let name = named.unwrap_or_else(|| self.arb_bound(kind));
                self.arb_with(kind, name, |o| pick(&o.local))
            }
        })
    }

    /// The commands on a named program (EXT_direct_state_access): validates and creates the object first.
    pub fn arb_named_local(&mut self, func: &str, program: u32, target: GLenum, index: u32, v: &[f32], count: i32) -> GlResult<()> {
        self.arb_named(func, program, target)?;
        self.arb_set_param(ArbParamSet::Local, func, target, index, v, count, Some(program))
    }

    /// `glGetNamedProgramLocalParameter{f,d}vEXT`.
    pub fn arb_named_get_local(&mut self, func: &str, program: u32, target: GLenum, index: u32) -> GlResult<[f32; 4]> {
        self.arb_named(func, program, target)?;
        self.arb_get_param(ArbParamSet::Local, func, target, index, Some(program))
    }

    /// The environment parameters of `kind` and their version (draw path: filled into the program's uniforms).
    pub(crate) fn arb_env(&self, kind: ArbKind) -> (&[f32], u64) {
        let k = kind_index(kind);
        (&self.compat.arb.env[k], self.compat.arb.env_version[k])
    }

    /// The matrix stack of the current matrix mode (`currentMatrixStack`; `None`: no stack).
    fn arb_current_matrix_stack(&self) -> Option<&MatrixStack> {
        let ff = &self.compat.ff;
        match ff.matrix_mode {
            GL_MODELVIEW => Some(&ff.modelview),
            GL_PROJECTION => Some(&ff.projection),
            COLOR => Some(&ff.color_matrix),
            GL_TEXTURE => ff.tex_units.get(self.textures.active).map(|u| &u.matrix),
            mode if crate::legacy_ff::is_blend_mode(mode) => crate::legacy_ff::blend_stack(&self.legacy_ff, mode),
            mode => ff.program_matrices.get(mode.wrapping_sub(super::matrices::MATRIX0_ARB) as usize),
        }
    }
}

/// `glGet*` pnames of ARB programs (the compatibility branch of the TS `getParameter` override; `None`: not one).
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    if !ctx.is_compat() {
        return None;
    }
    let int = |v: i64| Some(Ok(Values::new(&[Value::Int(v)])));
    match pname {
        GL_PROGRAM_ERROR_POSITION_ARB => int(ctx.compat.arb.error_position()),
        GL_MAX_PROGRAM_MATRICES_ARB => int(ctx.compat.ff.program_matrices.len() as i64),
        GL_MAX_PROGRAM_MATRIX_STACK_DEPTH_ARB => int(ctx.compat.ff.program_matrices.first().map_or(0, |s| s.max_depth) as i64),
        GL_CURRENT_MATRIX_ARB | GL_TRANSPOSE_CURRENT_MATRIX_ARB | GL_CURRENT_MATRIX_STACK_DEPTH_ARB => {
            let s = ctx.arb_current_matrix_stack();
            if pname == GL_CURRENT_MATRIX_STACK_DEPTH_ARB {
                return int(s.map_or(1, |s| s.stack.len()) as i64);
            }
            let top = s.map_or_else(identity, |s| *s.top());
            Some(Ok(mat(&if pname == GL_CURRENT_MATRIX_ARB { top } else { transpose(&top) })))
        }
        _ => None,
    }
}

impl Context {
    /// `glGetString` names of ARB programs (`extraString`): `GL_PROGRAM_ERROR_STRING_ARB`.
    pub(crate) fn arb_extra_string(&self, name: GLenum) -> Option<&std::ffi::CStr> {
        if self.is_compat() && name == GL_PROGRAM_ERROR_STRING_ARB {
            Some(self.compat.arb.error_string.as_c_str())
        } else {
            None
        }
    }
}
