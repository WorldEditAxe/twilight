//! Types of the ARB assembly program parser. Ports `src/gl/arbprogram/parse-types.ts`.

use indexmap::{IndexMap, IndexSet};
use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArbKind {
    Vp,
    Fp,
}

impl ArbKind {
    /// The TS spelling (`'vp' | 'fp'`).
    pub fn as_str(self) -> &'static str {
        match self {
            ArbKind::Vp => "vp",
            ArbKind::Fp => "fp",
        }
    }
}

/// Implementation limits (the values glGetProgramivARB reports).
pub struct ArbLimits {
    pub max_env: usize,
    pub max_local: usize,
    pub max_attribs: usize,
    pub max_tex_coords: usize,
    pub max_tex_units: usize,
    pub max_lights: usize,
    pub max_clip_planes: usize,
    pub max_program_matrices: usize,
    pub max_program_matrix_stack_depth: usize,
    pub max_instructions: usize,
    pub max_temps: usize,
    pub max_params: usize,
    pub max_address: usize,
    pub max_tex_indirections: usize,
    pub max_draw_buffers: usize,
}

pub const ARB_LIMITS: ArbLimits = ArbLimits {
    max_env: 256,
    max_local: 4096,
    max_attribs: 16,
    max_tex_coords: 8,
    max_tex_units: 16,
    max_lights: 8,
    max_clip_planes: 8,
    max_program_matrices: 8,
    max_program_matrix_stack_depth: 4,
    max_instructions: 1024,
    max_temps: 64,
    max_params: 4096,
    max_address: 2,
    max_tex_indirections: 512,
    max_draw_buffers: 8,
};

/// A parse error. `pos` is the offset into the source in UTF-16 code units (the JS string index the GL layer
/// slices the source with to compute the line number); it equals the byte offset for ASCII sources.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArbParseError {
    pub pos: usize,
    pub message: String,
}

impl ArbParseError {
    pub fn new(pos: usize, message: impl Into<String>) -> Self {
        ArbParseError { pos, message: message.into() }
    }
}

impl fmt::Display for ArbParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ArbParseError {}

/// A parameter value: a constant, an environment / local parameter, or a GLSL expression of built-in state.
#[derive(Clone, Debug, PartialEq)]
pub enum ParamValue {
    Const([f64; 4]),
    Env(usize),
    Local(usize),
    State { expr: String, key: String },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParamArray {
    pub name: String,
    pub entries: Vec<ParamValue>,
    pub relative: bool,
}

/// Parameter arrays are shared between the declaration list, the symbol table and the operands (the parser sets
/// `relative` on the one object when a relative operand uses it).
pub type ParamArrayRef = Rc<RefCell<ParamArray>>;

#[derive(Clone, Debug)]
pub enum Operand {
    Temp(String),
    Attrib { expr: String, key: String },
    Param(ParamValue),
    Array { arr: ParamArrayRef, index: usize },
    Rel { arr: ParamArrayRef, addr: String, comp: usize, offset: i64 },
    /// An address register as the source of ARA / PUSHA (NV_vertex_program2 / 3).
    Addr(String),
}

#[derive(Clone, Debug)]
pub struct Src {
    pub op: Operand,
    pub neg: bool,
    pub swz: Vec<usize>,
    /// TS `abs?: boolean`: always set by the parser except for ARA / PUSHA address operands (`Operand::Addr`),
    /// where the TS leaves it undefined (false here).
    pub abs: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DstKind {
    Temp,
    Out,
    Addr,
}

impl DstKind {
    pub fn as_str(self) -> &'static str {
        match self {
            DstKind::Temp => "temp",
            DstKind::Out => "out",
            DstKind::Addr => "addr",
        }
    }
}

/// Destination: a temporary, an output (GLSL variable of the result binding) or an address register (ARL).
#[derive(Clone, Debug)]
pub struct Dst {
    pub k: DstKind,
    pub name: String,
    pub mask: u32,
}

/// NV condition code test (EQ, GE, GT, LE, LT, NE, TR, FL) of condition code register 0 / 1 with a swizzle.
#[derive(Clone, Debug)]
pub struct CondTest {
    pub test: String,
    pub reg: usize,
    pub swz: Vec<usize>,
}

/// SWZ components: 0-3 = x..w, 4 = zero, 5 = one.
#[derive(Clone, Copy, Debug)]
pub struct ExtSwz {
    pub c: usize,
    pub neg: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TexTarget {
    T1D,
    T2D,
    T3D,
    Cube,
    Rect,
    Shadow1D,
    Shadow2D,
    ShadowRect,
}

impl TexTarget {
    pub fn as_str(self) -> &'static str {
        match self {
            TexTarget::T1D => "1D",
            TexTarget::T2D => "2D",
            TexTarget::T3D => "3D",
            TexTarget::Cube => "CUBE",
            TexTarget::Rect => "RECT",
            TexTarget::Shadow1D => "SHADOW1D",
            TexTarget::Shadow2D => "SHADOW2D",
            TexTarget::ShadowRect => "SHADOWRECT",
        }
    }
    pub fn from_name(s: &str) -> Option<TexTarget> {
        Some(match s {
            "1D" => TexTarget::T1D,
            "2D" => TexTarget::T2D,
            "3D" => TexTarget::T3D,
            "CUBE" => TexTarget::Cube,
            "RECT" => TexTarget::Rect,
            "SHADOW1D" => TexTarget::Shadow1D,
            "SHADOW2D" => TexTarget::Shadow2D,
            "SHADOWRECT" => TexTarget::ShadowRect,
            _ => return None,
        })
    }
    pub fn is_shadow(self) -> bool {
        matches!(self, TexTarget::Shadow1D | TexTarget::Shadow2D | TexTarget::ShadowRect)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TexRef {
    pub unit: usize,
    pub target: TexTarget,
}

#[derive(Clone, Debug)]
pub struct Instr {
    pub op: String,
    pub sat: bool,
    pub dst: Option<Dst>,
    pub srcs: Vec<Src>,
    pub ext: Option<Vec<ExtSwz>>,
    pub tex: Option<TexRef>,
    /// NV options: condition code register updated (C / C0 / C1 suffix).
    pub cc: Option<usize>,
    /// NV options: conditional write mask of the destination (or the test of KIL / BRA / CAL / RET).
    pub cond: Option<CondTest>,
    /// NV options: _SSAT (clamp to [-1, 1]).
    pub ssat: bool,
    /// BRA / CAL target label.
    pub label: Option<String>,
}

/// NV option of the program: '' for plain ARB programs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvMode {
    None,
    Vp2,
    Vp3,
    Fp,
}

impl NvMode {
    pub fn as_str(self) -> &'static str {
        match self {
            NvMode::None => "",
            NvMode::Vp2 => "vp2",
            NvMode::Vp3 => "vp3",
            NvMode::Fp => "fp",
        }
    }
}

/// Counts for the GL_PROGRAM_* queries.
#[derive(Clone, Debug, Default)]
pub struct ArbCounts {
    pub instructions: usize,
    pub alu: usize,
    pub tex: usize,
    pub temps: usize,
    pub params: usize,
    pub attribs: usize,
    pub address: usize,
    pub indirections: usize,
}

#[derive(Clone, Debug)]
pub struct ArbProgram {
    pub kind: ArbKind,
    pub options: IndexSet<String>,
    pub temps: Vec<String>,
    pub addrs: Vec<String>,
    /// GLSL outputs written.
    pub outputs: IndexSet<String>,
    pub instrs: Vec<Instr>,
    pub arrays: Vec<ParamArrayRef>,
    /// Generic attributes (n >= 1) read.
    pub generic_attribs: IndexSet<usize>,
    /// Texture units sampled, with their target.
    pub tex_units: IndexMap<usize, TexTarget>,
    /// Highest env / local index + 1.
    pub env_size: usize,
    pub local_size: usize,
    /// Branch labels (NV_vertex_program2): instruction index of each.
    pub labels: IndexMap<String, usize>,
    pub nv: NvMode,
    pub counts: ArbCounts,
}

#[derive(Clone, Debug)]
pub enum Sym {
    Temp(String),
    Addr(String),
    Attrib { expr: String, key: String },
    Param(ParamValue),
    Array(ParamArrayRef),
    Out(String),
}
