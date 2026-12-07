//! Emitted values, symbols and small language tables of the translator. Ports `src/glsl/translator/symbols.ts`.
//!
//! `EV` is a plain value (`Clone`); TS spreads (`{ ...ev, code }`) become `EV { code, ..ev.clone() }`. The ad-hoc
//! extra properties the TS attaches through casts (`opaquePath`, `blockFlat`, `acFlat`, `stableLvalue`, `userCall`,
//! and the `swizzle` / `base` of `lvalue()` results) are real fields here. Shared symbols are `Rc<RefCell<..>>`.
use std::cell::RefCell;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::rc::Rc;
use std::sync::LazyLock;

use indexmap::{IndexMap, IndexSet};

use crate::ast::FunctionDecl;
use crate::consteval::ConstVal;
use crate::layout::MemRep;
use crate::types::{type_name, vec, GType, ScalarKind, FLOAT};

use super::stage_types::{BlockResourceRef, ImageResourceRef, InterfaceVarRef, SubroutineUniformDeclRef};

// ---------------------------------------------------------------------------
// Emitted values.

/// Sampler/image handle (texture variable and sampler variable names).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Handle {
    pub tex: String,
    pub smp: String,
    /// An element of a pooled array of textures (see `TranslateFeatures::pool_textures_from`): the layer of its element in the one
    /// texture array whose variable `tex` is, which every element of the array shares.
    pub layer: Option<u32>,
}

/// `EV.opaqueDyn`: dynamically indexed array of structures holding opaque members: the member paths of every element
/// (flat order) and the index of the selected one (opaque members found below resolve with a switch).
#[derive(Clone, Debug)]
pub struct OpaqueDyn {
    pub paths: Vec<String>,
    pub index: String,
}

/// `EV.blockFlat` (`{ c?: number; e?: string }`).
#[derive(Clone, Debug, Default)]
pub struct BlockFlat {
    pub c: Option<i64>,
    pub e: Option<String>,
}

/// An emitted value: WGSL code plus its GLSL type and bookkeeping.
#[derive(Clone, Debug)]
pub struct EV {
    pub code: String,
    pub ty: GType,
    /// Nesting depth of binary operators in `code` (long chains are split into temporaries: Tint limits recursion). 0 = absent.
    pub depth: i64,
    /// Stored representation when the value is a reference into a block (non-natural layout).
    pub rep: Option<MemRep>,
    /// Code is an assignable reference.
    pub lvalue: bool,
    /// Root variable of a reference (for write tracking).
    pub root: Option<VarSymRef>,
    /// Sampler/image handles; array of handles for arrays of samplers.
    pub handles: Option<Vec<Handle>>,
    /// True if evaluating the expression may have side effects (assignments or user calls).
    pub effects: bool,
    /// True if the code is trivially re-evaluable (identifier, literal, member path without calls).
    pub simple: bool,
    pub const_val: Option<ConstVal>,
    /// The value of a scalar default-block uniform (GL name), possibly converted (tessellation levels: constLevels).
    pub uniform_scalar: Option<String>,
    /// Dynamically indexed sampler/image array: index expression and handles per element.
    pub dyn_index: Option<String>,
    pub dyn_per: Option<i64>,
    pub opaque_dyn: Option<OpaqueDyn>,
    // -- properties the TS attaches through casts / lvalue() results --
    /// `userCall: true` of a user function call result (see `ast_walk::is_user_call`).
    pub user_call: bool,
    pub opaque_path: Option<String>,
    pub block_flat: Option<BlockFlat>,
    pub ac_flat: Option<String>,
    /// `lvalue()` of an out argument: the stabilised l-value (call.ts writeBacks).
    pub stable_lvalue: Option<Box<EV>>,
    /// `lvalue()` result: component indices of a swizzle target.
    pub swizzle: Option<Vec<usize>>,
    /// `lvalue()` result: the (stable) base value of a swizzle target.
    pub base: Option<Box<EV>>,
}

impl EV {
    /// `{ code, ty }`, every other property absent.
    pub fn new(code: impl Into<String>, ty: GType) -> EV {
        EV {
            code: code.into(), ty, depth: 0, rep: None, lvalue: false, root: None, handles: None, effects: false,
            simple: false, const_val: None, uniform_scalar: None, dyn_index: None, dyn_per: None, opaque_dyn: None,
            user_call: false, opaque_path: None, block_flat: None, ac_flat: None, stable_lvalue: None, swizzle: None,
            base: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Symbols.

/// TS `Storage`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Storage {
    Local,
    Param,
    Private,
    Const,
    Input,
    Output,
    Uniform,
    Block,
    BlockMember,
    Shared,
    Builtin,
    Handle,
}

impl Storage {
    /// The TS spelling ('local', ..., 'blockMember', ...).
    pub fn as_str(self) -> &'static str {
        match self {
            Storage::Local => "local",
            Storage::Param => "param",
            Storage::Private => "private",
            Storage::Const => "const",
            Storage::Input => "input",
            Storage::Output => "output",
            Storage::Uniform => "uniform",
            Storage::Block => "block",
            Storage::BlockMember => "blockMember",
            Storage::Shared => "shared",
            Storage::Builtin => "builtin",
            Storage::Handle => "handle",
        }
    }
}

/// A variable symbol (TS `VarSym`, `kind: 'var'`).
#[derive(Clone, Debug)]
pub struct VarSym {
    pub name: String,
    pub ty: GType,
    pub storage: Storage,
    /// WGSL code referencing this variable.
    pub code: String,
    pub rep: Option<MemRep>,
    pub readonly: bool,
    pub const_val: Option<ConstVal>,
    pub handles: Option<Vec<Handle>>,
    pub block: Option<BlockResourceRef>,
    pub written: bool,
    /// Image access tracking.
    pub image: Option<Vec<ImageResourceRef>>,
    /// Memory qualifiers (coherent, volatile, restrict, readonly, writeonly) of an image variable / parameter.
    pub memory: Option<IndexSet<String>>,
    /// For default uniforms of struct type containing samplers: sampler handles by member path.
    pub opaque_members: Option<IndexMap<String, VarSymRef>>,
    /// Subroutine uniform.
    pub subroutine: Option<SubroutineUniformDeclRef>,
    /// Declared `const` (with a constant initializer that may not have been folded).
    pub const_decl: bool,
    /// Shader input / output variable.
    pub iface: Option<InterfaceVarRef>,
    /// Program resources a reference to this symbol statically uses (TranslatedStage.usedResources).
    pub use_keys: Option<Vec<String>>,
    /// Atomic counter (array) symbols: offset (in counters) in the counter buffer (the TS `acOffset` cast property).
    pub ac_offset: Option<i64>,
    /// Arrays (of arrays) of blocks: the block resource of every element (the TS `blockArray` cast property).
    pub block_array: Option<Vec<BlockResourceRef>>,
    /// Atomic counter parameter of a function specialization: its flat index variable (the TS `acFlat` cast property).
    pub ac_flat: Option<String>,
}

pub type VarSymRef = Rc<RefCell<VarSym>>;

impl VarSym {
    /// `{ kind: 'var', name, type, storage, code }`, every optional property absent.
    pub fn new(name: impl Into<String>, ty: GType, storage: Storage, code: impl Into<String>) -> VarSym {
        VarSym {
            name: name.into(), ty, storage, code: code.into(), rep: None, readonly: false, const_val: None, handles: None,
            block: None, written: false, image: None, memory: None, opaque_members: None, subroutine: None,
            const_decl: false, iface: None, use_keys: None, ac_offset: None, block_array: None, ac_flat: None,
        }
    }
    pub fn into_ref(self) -> VarSymRef {
        Rc::new(RefCell::new(self))
    }
}

/// Parameter qualifier of a user function (`'in' | 'out' | 'inout'`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamQual {
    In,
    Out,
    Inout,
}

impl ParamQual {
    pub fn as_str(self) -> &'static str {
        match self {
            ParamQual::In => "in",
            ParamQual::Out => "out",
            ParamQual::Inout => "inout",
        }
    }
}

/// `FuncOverload.params` element.
#[derive(Clone, Debug)]
pub struct FuncParam {
    pub ty: GType,
    pub qual: ParamQual,
    pub memory: Option<IndexSet<String>>,
    pub is_const: bool,
}

/// `FuncOverload.imageSpecs` value.
#[derive(Clone, Debug)]
pub struct ImageSpec {
    pub wgsl: String,
    pub args: Vec<Option<EV>>,
    pub emitted: bool,
}

/// One overload of a user function (shared: scopes, call graph, `called_overloads`).
#[derive(Clone, Debug)]
pub struct FuncOverload {
    pub name: String,
    pub wgsl: String,
    pub params: Vec<FuncParam>,
    pub ret: GType,
    pub defined: bool,
    /// Functions with image parameters are emitted per call site's images (WGSL images are module-scope
    /// resources with per-resource emulation state): the definition and the specializations to emit.
    pub image_decl: Option<Rc<FunctionDecl>>,
    /// The prototype (a function declared but never defined: unreachable callers get a stub, see emitUndefinedStubs).
    pub proto_decl: Option<Rc<FunctionDecl>>,
    pub image_specs: Option<IndexMap<String, ImageSpec>>,
}

pub type FuncOverloadRef = Rc<RefCell<FuncOverload>>;

/// `{ kind: 'func', overloads, units? }` (shared between the scope maps and `function_names`).
#[derive(Clone, Debug, Default)]
pub struct FuncSym {
    pub overloads: Vec<FuncOverloadRef>,
    pub units: Option<IndexSet<usize>>,
}

pub type FuncSymRef = Rc<RefCell<FuncSym>>;

/// TS `Sym = VarSym | { kind: 'func', ... }`.
#[derive(Clone, Debug)]
pub enum Sym {
    Var(VarSymRef),
    Func(FuncSymRef),
}

impl Sym {
    /// The TS `kind` ('var' | 'func').
    pub fn kind(&self) -> &'static str {
        match self {
            Sym::Var(_) => "var",
            Sym::Func(_) => "func",
        }
    }
    pub fn as_var(&self) -> Option<&VarSymRef> {
        match self {
            Sym::Var(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_func(&self) -> Option<&FuncSymRef> {
        match self {
            Sym::Func(f) => Some(f),
            _ => None,
        }
    }
}

/// Identity key of a shared `Rc<RefCell<T>>` (TS: objects as `Map` / `Set` keys): hashes and compares by pointer.
#[derive(Debug)]
pub struct PtrKey<T>(pub Rc<RefCell<T>>);

impl<T> Clone for PtrKey<T> {
    fn clone(&self) -> Self {
        PtrKey(self.0.clone())
    }
}
impl<T> PartialEq for PtrKey<T> {
    fn eq(&self, o: &Self) -> bool {
        Rc::ptr_eq(&self.0, &o.0)
    }
}
impl<T> Eq for PtrKey<T> {}
impl<T> Hash for PtrKey<T> {
    fn hash<H: Hasher>(&self, h: &mut H) {
        (Rc::as_ptr(&self.0) as usize).hash(h)
    }
}

/// One scope: a unique `id` (the TS keys `WeakMap`s by the scope's `Map` object: `structs_by_scope`,
/// `struct_aliases`, `resizable` use this id) and its symbols in declaration order.
#[derive(Clone, Debug)]
pub struct Scope {
    pub id: u32,
    pub syms: IndexMap<String, Sym>,
}

/// Direction of an interface declaration (TS `'in' | 'out'`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dir {
    In,
    Out,
}

impl Dir {
    pub fn as_str(self) -> &'static str {
        match self {
            Dir::In => "in",
            Dir::Out => "out",
        }
    }
}

/// `LoopCtx.kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopKind {
    Loop,
    /// Inside a switch (WGSL break exits the switch).
    Switch,
}

#[derive(Clone, Copy, Debug)]
pub struct LoopCtx {
    pub kind: LoopKind,
}

pub const SWIZZLE_SETS: [&str; 3] = ["xyzw", "rgba", "stpq"];

/// Identity of a function overload in the call graph: `name(type,type)`.
pub fn overload_key(o: &FuncOverload) -> String {
    format!("{}({})", o.name, o.params.iter().map(|p| type_name(&p.ty)).collect::<Vec<_>>().join(","))
}

/// Legacy varyings in the gl_PerVertex block of the compatibility profile (GLSL 1.50 compatibility §7.1).
pub fn legacy_per_vertex() -> Vec<(&'static str, GType)> {
    vec![
        ("gl_ClipVertex", vec_f4()),
        ("gl_FrontColor", vec_f4()),
        ("gl_BackColor", vec_f4()),
        ("gl_FrontSecondaryColor", vec_f4()),
        ("gl_BackSecondaryColor", vec_f4()),
        ("gl_TexCoord", GType::array(vec_f4(), 8)),
        ("gl_FogFragCoord", FLOAT),
    ]
}

fn vec_f4() -> GType {
    vec(ScalarKind::Float, 4)
}

/// ESSL fragment sample variables of GL_OES_sample_variables (core in ESSL 3.20).
pub static ES_SAMPLE_VARIABLES: &[&str] =
    &["gl_SampleID", "gl_SamplePosition", "gl_SampleMaskIn", "gl_SampleMask", "gl_NumSamples", "gl_MaxSamples"];

pub fn is_es_sample_variable(name: &str) -> bool {
    ES_SAMPLE_VARIABLES.contains(&name)
}

/// Members of the gl_PerVertex block.
pub static PER_VERTEX_MEMBERS: &[&str] = &[
    "gl_Position", "gl_PointSize", "gl_ClipDistance", "gl_CullDistance", "gl_ClipVertex", "gl_FrontColor", "gl_BackColor",
    "gl_FrontSecondaryColor", "gl_BackSecondaryColor", "gl_TexCoord", "gl_FogFragCoord",
];

/// Scalar kind of a type name's components (`"bool"` for bool / bvecN, else `""`).
pub fn leaf_scalar_of_spec(name: &str) -> &'static str {
    match name {
        "bool" | "bvec2" | "bvec3" | "bvec4" => "bool",
        _ => "",
    }
}

/// Built-in functions of ESSL 3.00 (ESSL 3.00 chapter 8): a shader may not redefine or overload them.
pub static ESSL300_FUNCTIONS: &[&str] = &[
    "radians", "degrees", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "pow",
    "exp", "log", "exp2", "log2", "sqrt", "inversesqrt", "abs", "sign", "floor", "trunc", "round", "roundEven", "ceil", "fract",
    "mod", "modf", "min", "max", "clamp", "mix", "step", "smoothstep", "isnan", "isinf", "floatBitsToInt", "floatBitsToUint",
    "intBitsToFloat", "uintBitsToFloat", "packSnorm2x16", "unpackSnorm2x16", "packUnorm2x16", "unpackUnorm2x16", "packHalf2x16",
    "unpackHalf2x16", "length", "distance", "dot", "cross", "normalize", "faceforward", "reflect", "refract", "matrixCompMult",
    "outerProduct", "transpose", "determinant", "inverse", "lessThan", "lessThanEqual", "greaterThan", "greaterThanEqual",
    "equal", "notEqual", "any", "all", "not", "textureSize", "texture", "textureProj", "textureLod", "textureOffset", "texelFetch",
    "texelFetchOffset", "textureProjOffset", "textureLodOffset", "textureProjLod", "textureProjLodOffset", "textureGrad",
    "textureGradOffset", "textureProjGrad", "textureProjGradOffset", "dFdx", "dFdy", "fwidth",
];

static ESSL300_SET: LazyLock<HashSet<&'static str>> = LazyLock::new(|| ESSL300_FUNCTIONS.iter().copied().collect());

pub fn is_essl300_function(name: &str) -> bool {
    ESSL300_SET.contains(name)
}

/// ESSL extensions whose functionality is core in ESSL 3.20 (iteration order matters: it is the insertion order into
/// the enabled-extension set).
pub static ESSL320_CORE_EXTENSIONS: &[&str] = &[
    "GL_OES_sample_variables", "GL_OES_shader_image_atomic", "GL_OES_shader_multisample_interpolation",
    "GL_OES_texture_storage_multisample_2d_array", "GL_EXT_geometry_shader", "GL_OES_geometry_shader",
    "GL_EXT_tessellation_shader", "GL_OES_tessellation_shader", "GL_EXT_gpu_shader5", "GL_OES_gpu_shader5",
    "GL_EXT_shader_io_blocks", "GL_OES_shader_io_blocks", "GL_EXT_texture_buffer", "GL_OES_texture_buffer",
    "GL_EXT_texture_cube_map_array", "GL_OES_texture_cube_map_array", "GL_EXT_primitive_bounding_box",
    "GL_OES_primitive_bounding_box", "GL_KHR_blend_equation_advanced",
];

pub fn is_essl320_core_extension(name: &str) -> bool {
    ESSL320_CORE_EXTENSIONS.contains(&name)
}
