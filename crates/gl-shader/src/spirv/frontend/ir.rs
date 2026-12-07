//! SPIR-V frontend: internal module model types, small helpers and constant tables. Ports `src/spirv/frontend/ir.ts`.
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use indexmap::IndexMap;

use crate::consteval::ConstScalar;
use crate::error::CompileError;
use crate::layout::MemRep;
use crate::translator::stage_types::{BlockResourceRef, ImageResourceRef, ShaderStage};
use crate::translator::symbols::Handle;
use crate::types::{GType, SamplerDim};

use crate::spirv::spirv::{spirv_error, BuiltIn, ExecutionModel, Instruction, Op};

pub type R<T> = Result<T, CompileError>;

/// JS `undefined` as an id (an out-of-range `members[i]`): printed as "undefined" in messages.
pub const UNDEF: u32 = u32::MAX;

/// The pointee of an untyped pointer type (SPV_KHR_untyped_pointers): the id of an empty structure made up at parse time, so
/// that the pointer type is a `SType::Pointer` like any other and the operations retype the pointer to what they read or write.
pub const UNTYPED: u32 = u32::MAX - 1;

/// Nesting limit of the recursive type walks (the JS stack overflows; reported as an internal error).
pub const MAX_DEPTH: u32 = 400;

pub fn stack_overflow() -> CompileError {
    CompileError::internal("Maximum call stack size exceeded")
}

/// TS `fail(msg)`: throws a `SpirvError`.
pub fn fail<T>(msg: impl Into<String>) -> R<T> {
    Err(spirv_error(msg))
}

#[derive(Clone, Debug)]
pub enum SType {
    Void,
    Bool,
    Int { signed: bool, width: u32 },
    Float { width: u32 },
    Vector { comp: u32, n: i64 },
    Matrix { col: u32, n: i64 },
    Image { sampled: u32, dim: u32, depth: u32, arrayed: bool, ms: bool, mode: u32, format: u32 },
    Sampler,
    SampledImage { image: u32 },
    Array { elem: u32, len: i64 },
    RuntimeArray { elem: u32 },
    Struct { members: Vec<u32> },
    Pointer { sc: u32, pointee: u32 },
    /// SPV_KHR_cooperative_matrix: a matrix of `rows` x `cols` components of the scalar `elem` (see `coopmat.rs`).
    CoopMat { elem: u32, rows: i64, cols: i64, use_: u32 },
    Function { ret: u32, params: Vec<u32> },
    /// SPV_ARM_tensors: a tensor of `rank` dimensions of the scalar `elem` (see `tensors.rs`).
    Tensor { elem: u32, rank: u32 },
    Opaque,
}

impl SType {
    /// The TS discriminant `k`.
    pub fn k(&self) -> &'static str {
        match self {
            SType::Void => "void",
            SType::Bool => "bool",
            SType::Int { .. } => "int",
            SType::Float { .. } => "float",
            SType::Vector { .. } => "vector",
            SType::Matrix { .. } => "matrix",
            SType::Image { .. } => "image",
            SType::Sampler => "sampler",
            SType::SampledImage { .. } => "sampledImage",
            SType::Array { .. } => "array",
            SType::RuntimeArray { .. } => "runtimeArray",
            SType::Struct { .. } => "struct",
            SType::Pointer { .. } => "pointer",
            SType::Function { .. } => "function",
            SType::CoopMat { .. } => "cooperativeMatrix",
            SType::Tensor { .. } => "tensor",
            SType::Opaque => "opaque",
        }
    }
}

/// A constant value: a scalar (JS number / boolean / bigint) or a composite.
#[derive(Clone, Debug)]
pub enum CVal {
    S(ConstScalar),
    A(Vec<CVal>),
}

impl CVal {
    pub fn num(x: f64) -> CVal {
        CVal::S(ConstScalar::Num(x))
    }
}

#[derive(Clone, Debug)]
pub struct Block {
    pub label: u32,
    pub phis: Vec<Instruction>,
    pub body: Vec<Instruction>,
    pub merge: Option<Instruction>,
    pub term: Instruction,
}

/// TS `Fn`.
#[derive(Debug)]
pub struct SpvFn {
    pub id: u32,
    pub ret: u32,
    /// (id, type)
    pub params: Vec<(u32, u32)>,
    pub vars: Vec<Instruction>,
    pub blocks: Vec<Rc<Block>>,
    pub by_label: HashMap<u32, Rc<Block>>,
}

#[derive(Clone, Debug)]
pub struct Global {
    pub id: u32,
    pub ty: u32,
    pub pointee: u32,
    pub sc: u32,
    pub init: Option<u32>,
}

pub type RepRef = Rc<Rep>;

/// `{ k: 'csl' }` / `cslArr` component part of an element.
#[derive(Clone, Debug)]
pub struct CslPart {
    pub s: String,
    /// The component index as JS prints it (fractional for an odd double component).
    pub c: String,
}

#[derive(Clone, Debug)]
pub struct CslArrPart {
    pub ds: f64,
    pub c: f64,
}

/// Stored representation of a value in memory (when it differs from the natural WGSL type). Shared (`RepRef`):
/// helper functions are keyed by the identity of the representation object, as in the TS.
#[derive(Clone, Debug)]
pub enum Rep {
    Nat,
    /// JS `undefined` (an out-of-range `rep.fields[i]`): any use fails.
    Undef,
    Atomic { s: &'static str },
    /// Array whose elements are stored differently and/or padded (`wrap`: element is field `v` of a padding struct).
    Arr { elem: RepRef, wrap: bool, wgsl: String, elem_type: u32, len: i64 },
    /// Matrix stored as an array of padded column (or row, when rowMajor) vectors.
    Mat { row_major: bool, wgsl: String, cols: i64, rows: i64, padded: bool },
    /// Struct stored as a variant struct with explicit offsets.
    Struct { wgsl: String, fields: Vec<RepRef>, names: Vec<String>, ty: u32 },
    /// Default uniform block member (layout from the GLSL LayoutEmitter).
    Mem(MemRep),
    /// Builtin variable whose WGSL type differs in signedness from the SPIR-V declaration.
    Cast { from: String, to: String },
    /// A boolean kept in memory as a word (a buffer cannot hold a `bool`): 0 is false.
    Bool,
    /// Builtin array stored with a fixed length (gl_ClipDistance: array<f32, 8>) declared with length `len`.
    Alen { len: i64, wgsl: String, elem: String },
    /// Builtin block element stored as the WGSL gl_PerVertex struct: member i is field `fields[i]`.
    Pv { fields: Vec<String>, reps: Vec<RepRef> },
    /// A builtin input array outside a block (`float4 Position : SV_POSITION` of an HLSL geometry shader): element i is
    /// member `field` of `gl_in[i]`.
    PvArr { field: String, elem: RepRef },
    /// Value stored in components of a location group (Component decorations).
    Csl { parts: Vec<CslPart> },
    /// Variable of a location group starting at slot `off`.
    CslArr { off: i64, len: i64, per: i64, parts: Vec<CslArrPart> },
}

pub fn rep_nat() -> RepRef {
    Rc::new(Rep::Nat)
}

#[derive(Clone, Debug)]
pub struct Laid {
    pub rep: RepRef,
    pub wgsl: String,
    pub size: i64,
    pub align: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PKind {
    Ref,
    Members,
    Handles,
    AcArr,
    Rowcol,
    Sel,
    Texel,
    /// A byte address in a raw word-array block (see `RawPtr`).
    Raw,
}

/// A location in a raw block (Vulkan environment): the block is a plain word array whose accessors are named after
/// `var`, the location is a byte offset from its start (explicit Offset / ArrayStride / MatrixStride layout).
#[derive(Clone, Debug)]
pub struct RawPtr {
    /// The block variable: its accessors are `<var>_ld(word)`, `<var>_st(word, value)`, `<var>_and` and `<var>_or`.
    pub var: String,
    /// The byte offset (a WGSL u32 expression) and its value when it is a constant.
    pub off: String,
    pub off_c: Option<i64>,
    /// Modules translated with `TranslateFeatures::wide_indexing` (64-bit indexing, `SPV_EXT_shader_64bit_indexing`): the full 64-bit
    /// byte offset as a WGSL `vec2<u32>` expression (`x` the low word) when it is not a constant. `off` is then its low word, which is all
    /// the alignment tests and the sub-word shifts need; the word the accessors are asked for comes from [`RawPtr::word`], which gives
    /// `0xffffffff` (a word no block has) for a location past the 16 GiB a block's 32-bit word index reaches.
    pub wide: Option<String>,
    /// MatrixStride of the matrix in effect, and whether it is RowMajor (decorations of the block member).
    pub ms: Option<i64>,
    pub rm: bool,
    /// Byte distance between the components of a vector that is a column of a row-major matrix.
    pub cstride: Option<i64>,
    /// A pointer from a buffer descriptor of a descriptor heap: the WGSL values (u32) of the buffer's address (`off` counts
    /// from the start of the arena, not of the buffer) and of its range in bytes.
    pub extent: Option<(String, String)>,
    /// The bounds an access made through `OpRawAccessChainNV` is checked against (SPV_NV_raw_access_chains).
    pub guard: Option<Box<ChainGuard>>,
}

/// The robustness of a pointer made by `OpRawAccessChainNV`: the bytes of the descriptor the access may touch.
#[derive(Clone, Debug)]
pub struct ChainGuard {
    /// The byte offset (a WGSL u32 expression) of the start of the descriptor's range, in the units of the pointer's location.
    pub origin: String,
    /// The descriptor's range in bytes (a WGSL u32 expression).
    pub range: String,
    /// `RobustnessPerElementNV`: where the element the access is in ends (a WGSL u32 expression, in the units of the pointer's
    /// location). The whole access is out of bounds when it ends past the range. Without it (`RobustnessPerComponentNV`) each
    /// scalar of the value is checked by itself.
    pub element_end: Option<String>,
}

#[derive(Clone, Debug)]
pub struct RowCol {
    pub base: String,
    pub col: String,
    pub rows: i64,
    pub el: String,
}

/// Lazily created members of a builtin block (only accessed builtins are declared): the TS closure of
/// `declareInterface`, as data (see `SpirvFrontend::call_member_fn`).
#[derive(Clone, Debug)]
pub struct MemberFn {
    pub cache: Rc<RefCell<HashMap<i64, Ptr>>>,
    /// The struct type of the block.
    pub strukt: u32,
    pub dir_in: bool,
}

#[derive(Clone, Debug)]
pub struct TexelPtr {
    pub img: Ptr,
    pub coord: u32,
    pub sample: u32,
}

#[derive(Clone, Debug)]
pub struct SelPtr {
    pub idx: String,
    pub opts: Vec<Ptr>,
}

#[derive(Clone, Debug)]
pub struct Ptr {
    pub kind: PKind,
    pub ref_: String,
    pub rep: RepRef,
    /// Pointee SPIR-V type.
    pub ty: u32,
    pub readonly: bool,
    pub block: Option<BlockResourceRef>,
    pub members: Option<Vec<Ptr>>,
    pub member_fn: Option<MemberFn>,
    pub handles: Option<Vec<Handle>>,
    pub handle_type: Option<GType>,
    pub dyn_: Option<String>,
    /// Atomic counter arrays: WGSL u32 expression of the first counter's word.
    pub ac_base: Option<String>,
    pub rowcol: Option<RowCol>,
    /// Image resources reachable through this pointer (access tracking).
    pub image: Option<Vec<ImageResourceRef>>,
    pub texel: Option<Box<TexelPtr>>,
    pub sel: Option<Box<SelPtr>>,
    pub raw: Option<Box<RawPtr>>,
    /// A pointer to an element of an array: the pointer to the array and the code of the index (SPV_KHR_cooperative_matrix
    /// loads and stores address further elements of the array the pointer is into).
    pub elem_of: Option<Box<(Ptr, String)>>,
    /// A pointer to a component of a vector variable of the function, picked by an index known only at run time: the
    /// variable, the code of the index and the type of the vector (`SpirvFrontend::store` writes the whole vector).
    pub comp_of: Option<Box<(String, String, u32)>>,
    /// An array of interface blocks stored one array per member (a per-vertex block with Component decorations): the
    /// pointers to the members' arrays, which the index into the block array selects an element of.
    pub vertex_members: Option<Vec<Ptr>>,
    /// The indexes into arrays known only at run time along the access chain of the pointer: the code of each and the
    /// length of its array (the interpolation functions extrapolate every element of an array of inputs on its own).
    pub dyn_steps: Vec<(String, i64)>,
}

/// An interface block with members sharing locations (Component decorations): each member is stored as a loose variable of
/// a location group, under an id made up here.
#[derive(Clone, Debug)]
pub struct SplitBlock {
    pub members: Vec<u32>,
    pub per_vertex: bool,
}

impl Ptr {
    pub fn new(kind: PKind, ref_: impl Into<String>, rep: RepRef, ty: u32) -> Ptr {
        Ptr {
            kind, ref_: ref_.into(), rep, ty, readonly: false, block: None, members: None, member_fn: None, handles: None,
            handle_type: None, dyn_: None, ac_base: None, rowcol: None, image: None, texel: None, sel: None, raw: None, elem_of: None, comp_of: None, vertex_members: None, dyn_steps: Vec::new(),
        }
    }
    /// `{ kind: 'ref', ref, rep, type }`.
    pub fn reference(ref_: impl Into<String>, rep: RepRef, ty: u32) -> Ptr {
        Ptr::new(PKind::Ref, ref_, rep, ty)
    }
}

#[derive(Clone, Debug)]
pub struct HandleVal {
    pub gt: GType,
    pub handles: Vec<Handle>,
    pub dyn_: Option<String>,
}

#[derive(Clone, Debug)]
pub enum Val {
    Expr(String),
    Ptr(Ptr),
    Handle(HandleVal),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BKind {
    Loop,
    Switch,
}

#[derive(Clone, Debug)]
pub struct Breakable {
    pub kind: BKind,
    pub merge: u32,
    pub flag: Option<String>,
}

#[derive(Clone, Copy, Debug)]
pub struct LoopInfo {
    pub header: u32,
    pub merge: u32,
    pub cont: u32,
}

/// A selection with barriers in its arms, while the arms are emitted: an invocation that meets a barrier there sets a flag and
/// leaves the arm, and the barrier follows the selection (see `SpirvFrontend::emit_parked_selection`).
pub struct Park {
    /// The merge blocks of the selections that are open, the outermost first: the merge of the selection itself, then those of the
    /// selections inside its arms.
    pub merges: Vec<u32>,
    pub sites: Vec<ParkSite>,
}

/// A barrier an invocation parks at.
pub struct ParkSite {
    /// Set by the invocations that parked here.
    pub flag: String,
    pub block: Rc<Block>,
    /// The position of the barrier in the body of the block.
    pub at: usize,
    /// The merge blocks that were open at the barrier.
    pub merges: Vec<u32>,
}

pub struct FnState {
    pub fn_: Rc<SpvFn>,
    pub out: Vec<String>,
    pub depth: usize,
    pub hoist: HashSet<u32>,
    pub hoist_decls: IndexMap<String, String>,
    pub loops: Vec<LoopInfo>,
    pub breakables: Vec<Breakable>,
    pub in_continuing: bool,
    pub is_main: bool,
    /// Some invocations may have left the function before this point (a `return` inside a conditional, a discard).
    pub diverged: bool,
    pub ret: u32,
    pub park: Option<Park>,
    /// The function is emitted predicated (emulated subgroups: see `gl_shader::subgroup_emu`): its control flow is the same in
    /// every invocation, `_wsg_act` says which invocations run the code where it is.
    pub pred: bool,
    /// Predicated: the flag of the invocations that left each breakable construct by a break (parallel to `breakables`).
    pub pbreak: Vec<String>,
    /// Predicated: the flag of the invocations that left each loop by a break (parallel to `loops`).
    pub plb: Vec<String>,
    /// Predicated: the flag of the invocations that went on to the next iteration of each loop (parallel to `loops`).
    pub pcont: Vec<String>,
}

/// Sparse image instructions -> the plain instruction with the same operands.
pub fn sparse_op(op: u32) -> Option<u32> {
    Some(match op {
        Op::ImageSparseSampleImplicitLod => Op::ImageSampleImplicitLod,
        Op::ImageSparseSampleExplicitLod => Op::ImageSampleExplicitLod,
        Op::ImageSparseSampleDrefImplicitLod => Op::ImageSampleDrefImplicitLod,
        Op::ImageSparseSampleDrefExplicitLod => Op::ImageSampleDrefExplicitLod,
        Op::ImageSparseFetch => Op::ImageFetch,
        Op::ImageSparseGather => Op::ImageGather,
        Op::ImageSparseDrefGather => Op::ImageDrefGather,
        Op::ImageSparseRead => Op::ImageRead,
        _ => return None,
    })
}

/// `!NO_RESULT.has(op)`.
pub fn has_result(op: u32) -> bool {
    !matches!(
        op,
        Op::Store | Op::CopyMemory | Op::CopyMemorySized | Op::Nop | Op::Line | Op::NoLine | Op::ControlBarrier
            | Op::MemoryBarrier | Op::AssumeTrueKHR | Op::AtomicStore | Op::ImageWrite | Op::EmitVertex | Op::EndPrimitive | Op::LifetimeStart
            | Op::LifetimeStop | Op::SelectionMerge | Op::LoopMerge | Op::Branch | Op::BranchConditional | Op::Switch
            | Op::Kill | Op::Return | Op::ReturnValue | Op::Unreachable | Op::TerminateInvocation | Op::AbortKHR | Op::SetMeshOutputsEXT | Op::EmitMeshTasksEXT
            | Op::DemoteToHelperInvocation | Op::BeginInvocationInterlockEXT | Op::EndInvocationInterlockEXT | Op::Label | Op::FunctionEnd | Op::CooperativeMatrixStoreKHR | Op::CooperativeMatrixStoreNV | Op::UntypedPrefetchKHR
            | Op::CooperativeVectorStoreNV | Op::CooperativeVectorOuterProductAccumulateNV | Op::CooperativeVectorReduceSumAccumulateNV | Op::TensorWriteARM
    )
}

/// The barycentric built-ins of `SPV_AMD_shader_explicit_vertex_parameter` -> the variable of the weights the fragment entry computes
/// (the `gl_BaryCoord*EXT` of `VK_KHR_fragment_shader_barycentric`: three weights, the first vertex's first) and the sampling they are
/// evaluated with. The AMD value is the second and third weight, the first vertex's being what is left of one.
pub fn amd_barycentric(bi: i64) -> Option<(&'static str, &'static str)> {
    let bi = u32::try_from(bi).ok()?;
    Some(match bi {
        BuiltIn::BaryCoordSmoothAMD => ("gl_BaryCoordEXT", ""),
        BuiltIn::BaryCoordSmoothCentroidAMD => ("gl_BaryCoordEXT", "centroid"),
        BuiltIn::BaryCoordSmoothSampleAMD => ("gl_BaryCoordEXT", "sample"),
        BuiltIn::BaryCoordNoPerspAMD => ("gl_BaryCoordNoPerspEXT", ""),
        BuiltIn::BaryCoordNoPerspCentroidAMD => ("gl_BaryCoordNoPerspEXT", "centroid"),
        BuiltIn::BaryCoordNoPerspSampleAMD => ("gl_BaryCoordNoPerspEXT", "sample"),
        _ => return None,
    })
}

/// SPIR-V subgroup built-ins -> the GLSL built-in variables (GL_KHR_shader_subgroup).
pub fn subgroup_builtin(bi: i64) -> Option<&'static str> {
    let bi = u32::try_from(bi).ok()?;
    Some(match bi {
        BuiltIn::SubgroupSize => "gl_SubgroupSize",
        BuiltIn::SubgroupLocalInvocationId => "gl_SubgroupInvocationID",
        BuiltIn::NumSubgroups => "gl_NumSubgroups",
        BuiltIn::SubgroupId => "gl_SubgroupID",
        BuiltIn::SubgroupEqMask => "gl_SubgroupEqMask",
        BuiltIn::SubgroupGeMask => "gl_SubgroupGeMask",
        BuiltIn::SubgroupGtMask => "gl_SubgroupGtMask",
        BuiltIn::SubgroupLeMask => "gl_SubgroupLeMask",
        BuiltIn::SubgroupLtMask => "gl_SubgroupLtMask",
        _ => return None,
    })
}

/// OpGroupNonUniform{I,F,S,U,Bitwise,Logical}<op> -> the GLSL operation name.
pub fn subgroup_arith(op: u32) -> Option<&'static str> {
    Some(match op {
        Op::GroupNonUniformIAdd | Op::GroupNonUniformFAdd | Op::GroupIAddNonUniformAMD | Op::GroupFAddNonUniformAMD => "Add",
        Op::GroupNonUniformIMul | Op::GroupNonUniformFMul => "Mul",
        Op::GroupNonUniformSMin | Op::GroupNonUniformUMin | Op::GroupNonUniformFMin => "Min",
        Op::GroupSMinNonUniformAMD | Op::GroupUMinNonUniformAMD | Op::GroupFMinNonUniformAMD => "Min",
        Op::GroupNonUniformSMax | Op::GroupNonUniformUMax | Op::GroupNonUniformFMax => "Max",
        Op::GroupSMaxNonUniformAMD | Op::GroupUMaxNonUniformAMD | Op::GroupFMaxNonUniformAMD => "Max",
        Op::GroupNonUniformBitwiseAnd | Op::GroupNonUniformLogicalAnd => "And",
        Op::GroupNonUniformBitwiseOr | Op::GroupNonUniformLogicalOr => "Or",
        Op::GroupNonUniformBitwiseXor | Op::GroupNonUniformLogicalXor => "Xor",
        _ => return None,
    })
}

/// The locations a value of type `t` takes: a 64-bit vector of three or four components takes two (the way `linker::io_leaves`
/// numbers them).
pub fn location_count_of(t: &GType) -> i64 {
    let wide = |rows: i64, double: bool| if double && rows > 2 { 2 } else { 1 };
    match t {
        GType::Matrix(m) => m.c as i64 * wide(m.r as i64, m.d),
        GType::Array(of, n) => (*n).max(1) * location_count_of(of),
        GType::Struct(s) => s.fields.iter().map(|f| location_count_of(&f.ty)).sum(),
        GType::Vector(k, n) => wide(i64::from(*n), crate::types::is64_kind(Some(*k))),
        _ => 1,
    }
}

pub fn coord_size(d: SamplerDim) -> i64 {
    match d {
        SamplerDim::D1 | SamplerDim::Buffer => 1,
        SamplerDim::D3 | SamplerDim::Cube => 3,
        _ => 2,
    }
}

pub fn half_to_float(h: u32) -> f64 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let f = (h & 0x3ff) as f64;
    if e == 0 {
        return s * f * 2f64.powi(-24);
    }
    if e == 31 {
        // A NaN keeps its sign and payload (the f32 NaN with the same top bits, quiet), so that a constant stored back as
        // a half has the bits it was made from.
        return if f != 0.0 { f64::from(f32::from_bits(((h & 0x8000) << 16) | 0x7fc0_0000 | ((h & 0x3ff) << 13))) } else { s * f64::INFINITY };
    }
    s * (1.0 + f / 1024.0) * 2f64.powi(e - 15)
}

/// The value of a bfloat16 (the upper half of an `f32`).
pub fn bfloat16_to_float(h: u32) -> f64 {
    f64::from(f32::from_bits((h & 0xffff) << 16))
}

/// The value of an E4M3 float8 (bias 7; no infinity, the pattern `S.1111.111` is NaN).
pub fn e4m3_to_float(b: u32) -> f64 {
    let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 15) as i32;
    let m = (b & 7) as f64;
    if e == 15 && m == 7.0 {
        return f64::NAN;
    }
    if e == 0 {
        return s * m * 2f64.powi(-9);
    }
    s * (1.0 + m / 8.0) * 2f64.powi(e - 7)
}

/// `sanitize(s)`: identifier-safe spelling of a SPIR-V debug name ('' when absent).
pub fn sanitize(s: Option<&str>) -> String {
    let Some(s) = s else { return String::new() };
    if s.is_empty() {
        return String::new();
    }
    // [^A-Za-z0-9_] -> '_' per UTF-16 code unit
    let mut r = String::new();
    for c in s.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            r.push(c);
        } else {
            for _ in 0..c.len_utf16() {
                r.push('_');
            }
        }
    }
    // __+ -> _
    let mut t = String::new();
    let mut prev_us = false;
    for c in r.chars() {
        if c == '_' {
            if !prev_us {
                t.push('_');
            }
            prev_us = true;
        } else {
            t.push(c);
            prev_us = false;
        }
    }
    let mut r = t.trim_start_matches('_').trim_end_matches('_').to_string();
    if r.starts_with(|c: char| c.is_ascii_digit()) {
        r = format!("n{r}");
    }
    r
}

pub const SWZ: &str = "xyzw";

/// `SWZ[i]` as a string (empty past the end, like `undefined` interpolated... see callers).
pub fn swz(i: usize) -> &'static str {
    SWZ.get(i..i + 1).unwrap_or("undefined")
}

/// `SWZ.slice(0, n)`.
pub fn swz_prefix(n: usize) -> &'static str {
    &SWZ[..n.min(4)]
}

pub fn stage_model(s: ShaderStage) -> u32 {
    match s {
        ShaderStage::Vertex => ExecutionModel::Vertex,
        ShaderStage::Fragment => ExecutionModel::Fragment,
        ShaderStage::Compute => ExecutionModel::GLCompute,
        ShaderStage::Geometry => ExecutionModel::Geometry,
        ShaderStage::TessControl => ExecutionModel::TessellationControl,
        ShaderStage::TessEvaluation => ExecutionModel::TessellationEvaluation,
    }
}
