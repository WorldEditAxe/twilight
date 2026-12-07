//! Small records of the translator state (types of `base_state.rs`: `Access`, `BindlessDefaults`, `SubFn`, ...).
use crate::ast::Qualifiers;
use crate::types::GType;

use super::symbols::{FuncOverloadRef, Handle, VarSymRef};

/// `checkBufferAccess` mode (TS `'read' | 'write'`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
}

/// `bindlessDefaults` value (`'bindless' | 'bound'`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindlessMode {
    Bindless,
    Bound,
}

/// `bindlessDefaults`: `layout(bindless_sampler) uniform;` / `layout(bindless_image) uniform;` defaults.
#[derive(Clone, Copy, Debug, Default)]
pub struct BindlessDefaults {
    pub sampler: Option<BindlessMode>,
    pub image: Option<BindlessMode>,
}

/// `defaultLayoutNames`: declared default block layouts (`layout(std140) uniform;`; GLSL's default is shared).
#[derive(Clone, Debug)]
pub struct DefaultLayoutNames {
    pub uniform: String,
    pub buffer: String,
}

/// `subTypes` value: a subroutine type's signature.
#[derive(Clone, Debug)]
pub struct SubType {
    pub ret: GType,
    pub params: Vec<super::symbols::FuncParam>,
}

/// `subFns` element.
#[derive(Clone, Debug)]
pub struct SubFn {
    pub name: String,
    pub ov: FuncOverloadRef,
    pub types: Vec<String>,
    pub index: Option<i64>,
    pub line: i64,
}

/// `clipCullUse` value: largest constant index, first dynamic index line (-1: none).
#[derive(Clone, Copy, Debug)]
pub struct ClipCullUse {
    pub max: i64,
    pub dyn_line: i64,
}

/// `legacyRedecl` value.
#[derive(Clone, Debug)]
pub struct LegacyRedecl {
    pub q: Qualifiers,
    pub t: Option<GType>,
}

/// `xfbRanges` element.
#[derive(Clone, Debug)]
pub struct XfbRange {
    pub buffer: i64,
    pub start: i64,
    pub end: i64,
    pub name: String,
    pub line: i64,
}

/// `clipUse`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClipUse {
    pub vertex: bool,
    pub distance: bool,
}

/// `globalInits` value.
#[derive(Clone, Debug)]
pub struct GlobalInit {
    pub sig: String,
    pub unit: usize,
}

/// `blockSigs` value.
#[derive(Clone, Debug)]
pub struct BlockSig {
    pub sig: String,
    pub inst: Option<String>,
    pub dims: Vec<i64>,
}

/// `callArgRoots` element.
#[derive(Clone, Debug)]
pub struct CallArgRoot {
    pub fn_: String,
    pub i: usize,
    pub root: String,
}

/// `imageParamNames` element.
#[derive(Clone, Debug)]
pub struct ImageParamName {
    pub fn_: String,
    pub i: usize,
    pub name: String,
}

/// `derivativeGroup` (GL_NV_compute_shader_derivatives arrangement).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DerivativeGroup {
    Quads,
    Linear,
}

/// `bindlessTables` value.
#[derive(Clone, Debug, Default)]
pub struct BindlessTable {
    pub slots: Vec<Handle>,
    pub syms: Vec<VarSymRef>,
}


/// The level of detail a gather is made at (`SPV_AMD_texture_gather_bias_lod`), as the code of the operand.
#[derive(Clone, Debug)]
pub enum GatherLod {
    /// The `Lod` operand: the level of detail before the sampler's bias and clamps.
    Explicit(String),
    /// The `Bias` operand: added to the level of detail the derivatives of the coordinates give.
    Bias(String),
}
