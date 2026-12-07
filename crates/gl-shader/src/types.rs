//! Semantic GLSL types (port of `src/glsl/types.ts`).
//!
//! Double precision values are stored as their IEEE-754 bits in `vec2<u32>` (see the TS header), 64-bit
//! integers likewise; half floats are WGSL f16 (or emulated in f32).

use std::cell::Cell;
use std::fmt;
use std::rc::Rc;

pub use crate::types_layout::*;

/// `ScalarKind` of the TS port.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalarKind {
    Float,
    Int,
    Uint,
    Bool,
    Double,
    Int64,
    Uint64,
    Float16,
}

impl ScalarKind {
    /// The TS spelling ('float', 'int', 'uint', 'bool', 'double', 'int64', 'uint64', 'float16').
    pub fn as_str(self) -> &'static str {
        match self {
            ScalarKind::Float => "float",
            ScalarKind::Int => "int",
            ScalarKind::Uint => "uint",
            ScalarKind::Bool => "bool",
            ScalarKind::Double => "double",
            ScalarKind::Int64 => "int64",
            ScalarKind::Uint64 => "uint64",
            ScalarKind::Float16 => "float16",
        }
    }
    pub fn parse(s: &str) -> Option<ScalarKind> {
        Some(match s {
            "float" => ScalarKind::Float,
            "int" => ScalarKind::Int,
            "uint" => ScalarKind::Uint,
            "bool" => ScalarKind::Bool,
            "double" => ScalarKind::Double,
            "int64" => ScalarKind::Int64,
            "uint64" => ScalarKind::Uint64,
            "float16" => ScalarKind::Float16,
            _ => return None,
        })
    }
}

impl fmt::Display for ScalarKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Sampled kind of samplers and images ('float' | 'int' | 'uint').
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SampledKind {
    Float,
    Int,
    Uint,
}

impl SampledKind {
    pub fn as_str(self) -> &'static str {
        match self {
            SampledKind::Float => "float",
            SampledKind::Int => "int",
            SampledKind::Uint => "uint",
        }
    }
    pub fn scalar(self) -> ScalarKind {
        match self {
            SampledKind::Float => ScalarKind::Float,
            SampledKind::Int => ScalarKind::Int,
            SampledKind::Uint => ScalarKind::Uint,
        }
    }
}

/// `SamplerDim`: '1D' | '2D' | '3D' | 'Cube' | 'Rect' | 'Buffer'.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SamplerDim {
    D1,
    D2,
    D3,
    Cube,
    Rect,
    Buffer,
}

impl SamplerDim {
    /// The TS spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            SamplerDim::D1 => "1D",
            SamplerDim::D2 => "2D",
            SamplerDim::D3 => "3D",
            SamplerDim::Cube => "Cube",
            SamplerDim::Rect => "Rect",
            SamplerDim::Buffer => "Buffer",
        }
    }
}

/// A member of a structure type.
#[derive(Clone, Debug, PartialEq)]
pub struct StructField {
    pub name: String,
    pub ty: GType,
    /// ESSL precision of the member.
    pub precision: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StructType {
    pub name: String,
    pub fields: Vec<StructField>,
}

/// `{ k: 'sampler', ... }`; `bh`: a bindless handle value (ARB_bindless_texture).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerType {
    pub dim: SamplerDim,
    pub arrayed: bool,
    pub shadow: bool,
    pub ms: bool,
    pub s: SampledKind,
    pub bh: bool,
}

/// `{ k: 'image', ... }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageType {
    pub dim: SamplerDim,
    pub arrayed: bool,
    pub ms: bool,
    pub s: SampledKind,
    pub bh: bool,
}

/// `{ k: 'matrix', c, r, rowMajor?, d?, h? }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MatrixType {
    pub c: u32,
    pub r: u32,
    pub row_major: bool,
    /// dmat
    pub d: bool,
    /// f16mat
    pub h: bool,
}

/// `GType`. Cheap to clone (structures and array element types are shared).
///
/// The derived `PartialEq` is structural (all fields); GLSL type identity is [`type_equals`], which is what the
/// TS code uses (`typeEquals`): structures compare by name, matrices ignore `row_major`.
#[derive(Clone, Debug, PartialEq)]
pub enum GType {
    Void,
    Scalar(ScalarKind),
    Vector(ScalarKind, u32),
    Matrix(MatrixType),
    /// Element type and length (`-1`: runtime-sized, the last member of a shader storage block).
    Array(Rc<GType>, i64),
    Struct(Rc<StructType>),
    Sampler(SamplerType),
    Image(ImageType),
    AtomicUint,
}

pub const VOID: GType = GType::Void;
pub const FLOAT: GType = GType::Scalar(ScalarKind::Float);
pub const INT: GType = GType::Scalar(ScalarKind::Int);
pub const UINT: GType = GType::Scalar(ScalarKind::Uint);
pub const BOOL: GType = GType::Scalar(ScalarKind::Bool);
pub const DOUBLE: GType = GType::Scalar(ScalarKind::Double);
pub const INT64: GType = GType::Scalar(ScalarKind::Int64);
pub const UINT64: GType = GType::Scalar(ScalarKind::Uint64);
/// The storage of a bindless sampler / image value: its 64-bit handle as (lo, hi) words.
pub const BH_VALUE: GType = GType::Vector(ScalarKind::Uint, 2);

impl GType {
    /// The TS discriminant `k` ('void', 'scalar', 'vector', 'matrix', 'array', 'struct', 'sampler', 'image', 'atomic_uint').
    pub fn k(&self) -> &'static str {
        match self {
            GType::Void => "void",
            GType::Scalar(_) => "scalar",
            GType::Vector(..) => "vector",
            GType::Matrix(_) => "matrix",
            GType::Array(..) => "array",
            GType::Struct(_) => "struct",
            GType::Sampler(_) => "sampler",
            GType::Image(_) => "image",
            GType::AtomicUint => "atomic_uint",
        }
    }
    pub fn array(of: GType, n: i64) -> GType {
        GType::Array(Rc::new(of), n)
    }
    pub fn is_array(&self) -> bool {
        matches!(self, GType::Array(..))
    }
    pub fn is_struct(&self) -> bool {
        matches!(self, GType::Struct(_))
    }
    /// Element type of an array.
    pub fn elem(&self) -> Option<&GType> {
        match self {
            GType::Array(of, _) => Some(of),
            _ => None,
        }
    }
}

/// `mat(c, r, d, h)`.
pub fn mat(c: u32, r: u32, d: bool, h: bool) -> GType {
    GType::Matrix(MatrixType { c, r, row_major: false, d, h: h && !d })
}

/// The matrix type of a component kind (float, double or float16).
pub fn mat_of(c: u32, r: u32, s: ScalarKind) -> GType {
    mat(c, r, s == ScalarKind::Double, s == ScalarKind::Float16)
}

pub fn scalar(s: ScalarKind) -> GType {
    GType::Scalar(s)
}

/// `vec(s, n)`: a scalar for n == 1.
pub fn vec(s: ScalarKind, n: u32) -> GType {
    if n == 1 {
        GType::Scalar(s)
    } else {
        GType::Vector(s, n)
    }
}

fn sampled_prefix(p: &str) -> SampledKind {
    match p {
        "i" => SampledKind::Int,
        "u" => SampledKind::Uint,
        _ => SampledKind::Float,
    }
}

fn parse_dim(d: &str) -> Option<(SamplerDim, bool)> {
    Some(match d {
        "1D" => (SamplerDim::D1, false),
        "2D" => (SamplerDim::D2, false),
        "3D" => (SamplerDim::D3, false),
        "Cube" => (SamplerDim::Cube, false),
        "2DRect" => (SamplerDim::Rect, false),
        "Buffer" => (SamplerDim::Buffer, false),
        "2DMS" => (SamplerDim::D2, true),
        _ => return None,
    })
}

fn digit(c: u8) -> Option<u32> {
    if (b'2'..=b'4').contains(&c) {
        Some((c - b'0') as u32)
    } else {
        None
    }
}

/// `matN` / `matNxM` suffix after the prefix: (c, r).
fn mat_dims(rest: &str) -> Option<(u32, u32)> {
    let b = rest.as_bytes();
    match b.len() {
        1 => digit(b[0]).map(|c| (c, c)),
        3 if b[1] == b'x' => Some((digit(b[0])?, digit(b[2])?)),
        _ => None,
    }
}

/// Parse a builtin GLSL type name. `None` if the name is not a builtin type (TS `builtinType`).
pub fn builtin_type(name: &str) -> Option<GType> {
    match name {
        "void" => return Some(VOID),
        "float" => return Some(FLOAT),
        "double" => return Some(DOUBLE),
        "int" => return Some(INT),
        "uint" => return Some(UINT),
        "bool" => return Some(BOOL),
        "atomic_uint" => return Some(GType::AtomicUint),
        "float16_t" => return Some(GType::Scalar(ScalarKind::Float16)),
        "int64_t" => return Some(INT64),
        "uint64_t" => return Some(UINT64),
        _ => {}
    }
    if let Some(rest) = name.strip_prefix("f16") {
        if let Some(n) = rest.strip_prefix("vec") {
            if n.len() == 1 {
                return digit(n.as_bytes()[0]).map(|n| GType::Vector(ScalarKind::Float16, n));
            }
            return None;
        }
        if let Some(m) = rest.strip_prefix("mat") {
            return mat_dims(m).map(|(c, r)| mat(c, r, false, true));
        }
        return None;
    }
    for (p, s) in [("i64vec", ScalarKind::Int64), ("u64vec", ScalarKind::Uint64)] {
        if let Some(n) = name.strip_prefix(p) {
            if n.len() == 1 {
                return digit(n.as_bytes()[0]).map(|n| GType::Vector(s, n));
            }
            return None;
        }
    }
    for (p, s) in [
        ("vec", ScalarKind::Float),
        ("ivec", ScalarKind::Int),
        ("uvec", ScalarKind::Uint),
        ("bvec", ScalarKind::Bool),
        ("dvec", ScalarKind::Double),
    ] {
        if let Some(n) = name.strip_prefix(p) {
            if n.len() == 1 {
                if let Some(n) = digit(n.as_bytes()[0]) {
                    return Some(GType::Vector(s, n));
                }
            }
            if p == "vec" {
                return None;
            }
        }
    }
    if let Some(m) = name.strip_prefix("dmat") {
        return mat_dims(m).map(|(c, r)| mat(c, r, true, false));
    }
    if let Some(m) = name.strip_prefix("mat") {
        return mat_dims(m).map(|(c, r)| mat(c, r, false, false));
    }
    // [iu]?sampler(1D|2D|3D|Cube|2DRect|Buffer|2DMS)(Array)?(Shadow)? and [iu]?image(...)(Array)? (the regex
    // `[iu]?` backtracks: "image2D" has an empty prefix).
    if let Some(r) = name.strip_prefix('i') {
        if let Some(t) = parse_opaque("i", r) {
            return t;
        }
    }
    if let Some(r) = name.strip_prefix('u') {
        if let Some(t) = parse_opaque("u", r) {
            return t;
        }
    }
    parse_opaque("", name).unwrap_or(None)
}

/// `Some(result)` when `rest` has the `sampler...` / `image...` shape (the result is `None` for the invalid
/// combinations), `None` when it does not match at all.
fn parse_opaque(pre: &str, rest: &str) -> Option<Option<GType>> {
    if let Some(r) = rest.strip_prefix("sampler") {
        let (r, shadow) = match r.strip_suffix("Shadow") {
            Some(r) => (r, true),
            None => (r, false),
        };
        let (r, arrayed) = match r.strip_suffix("Array") {
            Some(r) => (r, true),
            None => (r, false),
        };
        let (dim, ms) = parse_dim(r)?;
        if shadow && (!pre.is_empty() || dim == SamplerDim::D3 || dim == SamplerDim::Buffer || ms) {
            return Some(None);
        }
        if arrayed && matches!(dim, SamplerDim::D3 | SamplerDim::Rect | SamplerDim::Buffer) {
            return Some(None);
        }
        return Some(Some(GType::Sampler(SamplerType { dim, arrayed, shadow, ms, s: sampled_prefix(pre), bh: false })));
    }
    if let Some(r) = rest.strip_prefix("image") {
        let (r, arrayed) = match r.strip_suffix("Array") {
            Some(r) => (r, true),
            None => (r, false),
        };
        let (dim, ms) = parse_dim(r)?;
        return Some(Some(GType::Image(ImageType { dim, arrayed, ms, s: sampled_prefix(pre), bh: false })));
    }
    None
}

pub fn is_builtin_type_name(name: &str) -> bool {
    builtin_type(name).is_some()
}

/// GLSL type identity (TS `typeEquals`).
pub fn type_equals(a: &GType, b: &GType) -> bool {
    match (a, b) {
        (GType::Void, GType::Void) | (GType::AtomicUint, GType::AtomicUint) => true,
        (GType::Scalar(x), GType::Scalar(y)) => x == y,
        (GType::Vector(x, n), GType::Vector(y, m)) => x == y && n == m,
        (GType::Matrix(x), GType::Matrix(y)) => x.c == y.c && x.r == y.r && x.d == y.d && x.h == y.h,
        (GType::Array(x, n), GType::Array(y, m)) => n == m && type_equals(x, y),
        (GType::Struct(x), GType::Struct(y)) => x.name == y.name,
        (GType::Sampler(x), GType::Sampler(y)) => {
            x.dim == y.dim && x.arrayed == y.arrayed && x.shadow == y.shadow && x.ms == y.ms && x.s == y.s
        }
        (GType::Image(x), GType::Image(y)) => x.dim == y.dim && x.arrayed == y.arrayed && x.ms == y.ms && x.s == y.s,
        _ => false,
    }
}

/// GLSL spelling of a type, for diagnostics and reflection (TS `typeName`).
pub fn type_name(t: &GType) -> String {
    match t {
        GType::Void => "void".into(),
        GType::AtomicUint => "atomic_uint".into(),
        GType::Scalar(s) => match s {
            ScalarKind::Int64 | ScalarKind::Uint64 | ScalarKind::Float16 => format!("{}_t", s.as_str()),
            _ => s.as_str().into(),
        },
        GType::Vector(s, n) => match s {
            ScalarKind::Int64 => format!("i64vec{n}"),
            ScalarKind::Uint64 => format!("u64vec{n}"),
            ScalarKind::Float16 => format!("f16vec{n}"),
            ScalarKind::Float => format!("vec{n}"),
            _ => format!("{}vec{n}", &s.as_str()[..1]),
        },
        GType::Matrix(m) => {
            let p = if m.d { "d" } else if m.h { "f16" } else { "" };
            if m.c == m.r {
                format!("{p}mat{}", m.c)
            } else {
                format!("{p}mat{}x{}", m.c, m.r)
            }
        }
        GType::Array(of, n) => {
            if *n < 0 {
                format!("{}[]", type_name(of))
            } else {
                format!("{}[{n}]", type_name(of))
            }
        }
        GType::Struct(s) => s.name.clone(),
        GType::Sampler(x) => {
            let dim = if x.dim == SamplerDim::Rect { "2DRect" } else if x.ms { "2DMS" } else { x.dim.as_str() };
            format!(
                "{}sampler{dim}{}{}",
                prefix(x.s),
                if x.arrayed { "Array" } else { "" },
                if x.shadow { "Shadow" } else { "" }
            )
        }
        GType::Image(x) => {
            let dim = if x.dim == SamplerDim::Rect { "2DRect" } else if x.ms { "2DMS" } else { x.dim.as_str() };
            format!("{}image{dim}{}", prefix(x.s), if x.arrayed { "Array" } else { "" })
        }
    }
}

fn prefix(s: SampledKind) -> &'static str {
    match s {
        SampledKind::Int => "i",
        SampledKind::Uint => "u",
        SampledKind::Float => "",
    }
}

thread_local! {
    /// Module-level state of types.ts (`setImplicitConversions`): set by the compile entry for one translation.
    static IMPLICIT_CONVERSIONS: Cell<bool> = const { Cell::new(true) };
    static INT_TO_UINT: Cell<bool> = const { Cell::new(true) };
}

/// TS `setImplicitConversions(enabled, intToUintEnabled = true)`.
pub fn set_implicit_conversions(enabled: bool, int_to_uint: bool) {
    IMPLICIT_CONVERSIONS.with(|c| c.set(enabled));
    INT_TO_UINT.with(|c| c.set(int_to_uint));
}

pub fn implicit_conversions() -> bool {
    IMPLICIT_CONVERSIONS.with(|c| c.get())
}

pub fn int_to_uint_conversions() -> bool {
    INT_TO_UINT.with(|c| c.get())
}


/// float16_t / f16vecN / f16matCxR.
pub fn is_half_type(t: &GType) -> bool {
    match t {
        GType::Scalar(s) | GType::Vector(s, _) => *s == ScalarKind::Float16,
        GType::Matrix(m) => m.h,
        _ => false,
    }
}

/// True if a half float occurs anywhere in t.
pub fn contains_half(t: &GType) -> bool {
    match t {
        GType::Array(of, _) => contains_half(of),
        GType::Struct(s) => s.fields.iter().any(|f| contains_half(&f.ty)),
        _ => is_half_type(t),
    }
}

/// t with float components for its half float ones (emulated half floats in the default uniform block).
pub fn half_to_float(t: &GType) -> GType {
    match t {
        GType::Scalar(s) => GType::Scalar(if *s == ScalarKind::Float16 { ScalarKind::Float } else { *s }),
        GType::Vector(s, n) => GType::Vector(if *s == ScalarKind::Float16 { ScalarKind::Float } else { *s }, *n),
        GType::Matrix(m) => GType::Matrix(MatrixType { h: false, ..*m }),
        GType::Array(of, n) => {
            if contains_half(of) {
                GType::Array(Rc::new(half_to_float(of)), *n)
            } else {
                t.clone()
            }
        }
        GType::Struct(s) => {
            if contains_half(t) {
                GType::Struct(Rc::new(StructType {
                    name: s.name.clone(),
                    fields: s.fields.iter().map(|f| StructField { ty: half_to_float(&f.ty), ..f.clone() }).collect(),
                }))
            } else {
                t.clone()
            }
        }
        _ => t.clone(),
    }
}

/// Floating-point kinds (float, double, float16).
pub fn is_float_kind(s: Option<ScalarKind>) -> bool {
    matches!(s, Some(ScalarKind::Float | ScalarKind::Double | ScalarKind::Float16))
}

/// Scalar kinds stored as 64-bit values (vec2<u32>): double, int64, uint64.
pub fn is64_kind(s: Option<ScalarKind>) -> bool {
    matches!(s, Some(ScalarKind::Double | ScalarKind::Int64 | ScalarKind::Uint64))
}

/// int64 / uint64.
pub fn is_int64_kind(s: Option<ScalarKind>) -> bool {
    matches!(s, Some(ScalarKind::Int64 | ScalarKind::Uint64))
}

/// Integer scalar kinds (32 and 64 bits).
pub fn is_int_kind(s: Option<ScalarKind>) -> bool {
    matches!(s, Some(ScalarKind::Int | ScalarKind::Uint | ScalarKind::Int64 | ScalarKind::Uint64))
}

/// Scalar / vector of a 64-bit kind, or a dmat.
pub fn is64_type(t: &GType) -> bool {
    match t {
        GType::Scalar(s) | GType::Vector(s, _) => is64_kind(Some(*s)),
        GType::Matrix(m) => m.d,
        _ => false,
    }
}

/// Scalar / vector of int64 / uint64.
pub fn is_int64_type(t: &GType) -> bool {
    matches!(t, GType::Scalar(s) | GType::Vector(s, _) if is_int64_kind(Some(*s)))
}

/// True if a 64-bit component (double or 64-bit integer) occurs anywhere in t.
pub fn contains64(t: &GType) -> bool {
    match t {
        GType::Array(of, _) => contains64(of),
        GType::Struct(s) => s.fields.iter().any(|f| contains64(&f.ty)),
        _ => is64_type(t),
    }
}

pub fn contains_int64(t: &GType) -> bool {
    match t {
        GType::Array(of, _) => contains_int64(of),
        GType::Struct(s) => s.fields.iter().any(|f| contains_int64(&f.ty)),
        _ => is_int64_type(t),
    }
}

/// Structural equality including structure members and their ESSL precisions (cross-stage ESSL uniform matching).
pub fn type_equals_deep(a: &GType, b: &GType) -> bool {
    if !type_equals(a, b) {
        return false;
    }
    match (a, b) {
        (GType::Array(x, _), GType::Array(y, _)) => type_equals_deep(x, y),
        (GType::Struct(x), GType::Struct(y)) => {
            x.fields.len() == y.fields.len()
                && x.fields.iter().zip(&y.fields).all(|(f, o)| {
                    f.name == o.name && f.precision == o.precision && type_equals_deep(&f.ty, &o.ty)
                })
        }
        _ => true,
    }
}

/// True for double, dvecN, dmatCxR.
pub fn is_double_type(t: &GType) -> bool {
    match t {
        GType::Scalar(s) | GType::Vector(s, _) => *s == ScalarKind::Double,
        GType::Matrix(m) => m.d,
        _ => false,
    }
}

/// True if a double occurs anywhere in t (arrays, struct members).
pub fn contains_double(t: &GType) -> bool {
    match t {
        GType::Array(of, _) => contains_double(of),
        GType::Struct(s) => s.fields.iter().any(|f| contains_double(&f.ty)),
        _ => is_double_type(t),
    }
}

pub fn is_scalar(t: &GType) -> bool {
    matches!(t, GType::Scalar(_))
}
pub fn is_vector(t: &GType) -> bool {
    matches!(t, GType::Vector(..))
}
pub fn is_matrix(t: &GType) -> bool {
    matches!(t, GType::Matrix(_))
}
/// scalar, vector or matrix
pub fn is_numeric_or_bool(t: &GType) -> bool {
    matches!(t, GType::Scalar(_) | GType::Vector(..) | GType::Matrix(_))
}

/// A bindless handle type (sampler / image value).
pub fn is_handle_type(t: &GType) -> bool {
    match t {
        GType::Sampler(s) => s.bh,
        GType::Image(i) => i.bh,
        _ => false,
    }
}

/// `t` with its bindless handle leaves replaced by their uvec2 storage (arrays; struct types keep their name).
pub fn handle_storage(t: &GType) -> GType {
    if is_handle_type(t) {
        return BH_VALUE;
    }
    if let GType::Array(of, n) = t {
        return GType::Array(Rc::new(handle_storage(of)), *n);
    }
    t.clone()
}

/// `t` with its bindless handle samplers / images turned back into opaque (bound) ones (arrays).
pub fn unhandle(t: &GType) -> GType {
    match t {
        GType::Sampler(s) if s.bh => GType::Sampler(SamplerType { bh: false, ..*s }),
        GType::Image(i) if i.bh => GType::Image(ImageType { bh: false, ..*i }),
        GType::Array(of, n) => GType::Array(Rc::new(unhandle(of)), *n),
        _ => t.clone(),
    }
}

/// Whether a type is or contains a bindless handle (sampler / image value).
pub fn has_handle(t: &GType) -> bool {
    match t {
        _ if is_handle_type(t) => true,
        GType::Array(of, _) => has_handle(of),
        GType::Struct(s) => s.fields.iter().any(|f| has_handle(&f.ty)),
        _ => false,
    }
}

pub fn is_opaque(t: &GType) -> bool {
    if is_handle_type(t) {
        return false;
    }
    matches!(t, GType::Sampler(_) | GType::Image(_) | GType::AtomicUint)
}

pub fn contains_opaque(t: &GType) -> bool {
    if is_opaque(t) {
        return true;
    }
    match t {
        GType::Array(of, _) => contains_opaque(of),
        GType::Struct(s) => s.fields.iter().any(|f| contains_opaque(&f.ty)),
        _ => false,
    }
}

fn matrix_kind(m: &MatrixType) -> ScalarKind {
    if m.d {
        ScalarKind::Double
    } else if m.h {
        ScalarKind::Float16
    } else {
        ScalarKind::Float
    }
}

/// Scalar kind of a scalar/vector/matrix type.
pub fn scalar_kind(t: &GType) -> Option<ScalarKind> {
    match t {
        GType::Scalar(s) | GType::Vector(s, _) => Some(*s),
        GType::Matrix(m) => Some(matrix_kind(m)),
        _ => None,
    }
}

/// Number of components of a scalar/vector, columns*rows for a matrix.
pub fn component_count(t: &GType) -> u32 {
    match t {
        GType::Scalar(_) => 1,
        GType::Vector(_, n) => *n,
        GType::Matrix(m) => m.c * m.r,
        _ => 0,
    }
}

pub fn vec_size(t: &GType) -> u32 {
    match t {
        GType::Vector(_, n) => *n,
        GType::Scalar(_) => 1,
        _ => 0,
    }
}

pub fn with_scalar(t: &GType, s: ScalarKind) -> GType {
    match t {
        GType::Scalar(_) => GType::Scalar(s),
        GType::Vector(_, n) => GType::Vector(s, *n),
        _ => t.clone(),
    }
}

/// Element type when indexing with [].
pub fn indexed_type(t: &GType) -> Option<GType> {
    match t {
        GType::Array(of, _) => Some((**of).clone()),
        GType::Vector(s, _) => Some(GType::Scalar(*s)),
        GType::Matrix(m) => Some(GType::Vector(matrix_kind(m), m.r)),
        _ => None,
    }
}

/// Bits of one component of a scalar kind (bool: 32).
pub fn kind_bits(s: ScalarKind) -> u32 {
    if is64_kind(Some(s)) {
        64
    } else {
        32
    }
}

/// GLSL implicit conversion (§4.1.10).
pub fn can_implicitly_convert(from: &GType, to: &GType) -> bool {
    use ScalarKind::*;
    if type_equals(from, to) {
        return true;
    }
    if !implicit_conversions() {
        return false;
    }
    let pair = match (from, to) {
        (GType::Scalar(a), GType::Scalar(b)) => Some((*a, *b)),
        (GType::Vector(a, n), GType::Vector(b, m)) if n == m => Some((*a, *b)),
        _ => None,
    };
    if let Some((a, b)) = pair {
        if a == Int && ((b == Uint && int_to_uint_conversions()) || matches!(b, Float | Double | Int64 | Uint64)) {
            return true;
        }
        if a == Uint && matches!(b, Float | Double | Uint64) {
            return true;
        }
        if a == Float && b == Double {
            return true;
        }
        // GL_AMD_gpu_shader_half_float.
        if a == Float16 && matches!(b, Float | Double) {
            return true;
        }
        // GL_ARB_gpu_shader_int64.
        if a == Int64 && matches!(b, Uint64 | Double) {
            return true;
        }
        if a == Uint64 && b == Double {
            return true;
        }
    }
    // mat -> dmat of the same shape; f16mat -> mat / dmat.
    if let (GType::Matrix(f), GType::Matrix(t)) = (from, to) {
        if !f.d && t.d && f.c == t.c && f.r == t.r {
            return true;
        }
        if f.h && !t.h && f.c == t.c && f.r == t.r {
            return true;
        }
    }
    false
}

/// Rank of an implicit conversion, used to prefer overloads; 0 = exact (`f64::INFINITY` = not convertible).
pub fn conversion_cost(from: &GType, to: &GType) -> f64 {
    use ScalarKind::*;
    if type_equals(from, to) {
        return 0.0;
    }
    if !can_implicitly_convert(from, to) {
        return f64::INFINITY;
    }
    let a = scalar_kind(from);
    let b = scalar_kind(to);
    if a == Some(Float) && b == Some(Double) {
        return 1.0;
    }
    if a == Some(Int) && b == Some(Uint) {
        return 1.0;
    }
    if (a == Some(Int) && b == Some(Int64)) || (a == Some(Uint) && b == Some(Uint64)) || (a == Some(Float16) && b == Some(Float)) {
        return 1.0;
    }
    if b == Some(Double) {
        return 3.0;
    }
    2.0
}
