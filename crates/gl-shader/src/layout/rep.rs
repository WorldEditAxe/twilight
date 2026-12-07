//! Layout: memory representations (MemRep), block member layouts and the atomic / offset helpers
//! (port of `src/glsl/layout/rep.ts`).

use crate::types::*;
use crate::{CompileError, Result};
use std::rc::Rc;

/// TS `Layout = 'std140' | 'std430'` (only those two values occur).
pub type Layout = BlockLayout;

/// A member of a `MemRep::Struct`: `{ name, rep }`.
#[derive(Clone, Debug, PartialEq)]
pub struct MemField {
    pub name: String,
    pub rep: MemRep,
}

/// `{ k: 'raw', ... }`: a value at byte offset `off` (+ the u32 expression `dyn_`) of a block stored as 32-bit words
/// (half floats emulated in f32: no WGSL type has their 2-byte layout). The code is the array<u32> of the words, or
/// (`wrap`) the block struct holding it as _w_raw. `cs`: component stride of a vector (a column of a row-major matrix).
#[derive(Clone, Debug, PartialEq)]
pub struct RawRep {
    pub t: GType,
    pub layout: Layout,
    pub off: i64,
    /// TS `dyn`.
    pub dyn_: Option<String>,
    pub wrap: bool,
    pub cs: Option<i64>,
    pub offsets: Option<Vec<i64>>,
}

impl RawRep {
    pub fn new(t: GType, layout: Layout, off: i64) -> RawRep {
        RawRep { t, layout, off, dyn_: None, wrap: false, cs: None, offsets: None }
    }
}

/// The stored representation of a block member (TS `MemRep`, discriminant `k`).
#[derive(Clone, Debug, PartialEq)]
pub enum MemRep {
    /// Stored exactly as the natural WGSL type of `t`.
    Nat(GType),
    /// bool / bvecN stored as u32 / vecN<u32> (bool is not host-shareable in WGSL).
    Bool(GType),
    /// atomic<u32> / atomic<i32> standing for a uint/int.
    Atomic(GType),
    /// An ivecN/uvecN with atomic components, stored as array<atomic<T>, stored> (stored = 4 for vec3 array elements).
    /// `t` is the vector type `Vector(s, n)`.
    Avec { s: ScalarKind, n: u32, stored: u32 },
    /// A scalar or vec2 stored in a vec4 slot (std140 array element).
    Wrap4(GType),
    /// A matCx2 (std140) stored as array<vec4<f32>, C>.
    Mat(MatrixType),
    /// A row_major matrix stored as R row vectors (`wide`: vec2 rows padded to vec4, std140).
    Rowmat { t: MatrixType, wide: bool },
    /// Column `col` of a stored row_major matrix `base` (not addressable as one WGSL reference).
    Rmcol { t: GType, base: String, col: String },
    /// Array whose elements are not stored naturally (`t` is `Array(elem, n)`).
    Array { elem: Rc<GType>, n: i64, of: Rc<MemRep>, wgsl: String },
    /// A double / dvecN stored in a longer array<vec2<u32>, slots> (std140 double arrays, dvec3 array elements).
    Dwrap { t: GType, slots: u32 },
    /// A column-major dmatCx3 whose dvec3 columns are padded to 4 doubles (32-byte column stride).
    Dmat { t: MatrixType, slots: u32 },
    /// A scalar in a 16-byte std140 array element, as atomics (coherent members): array<atomic<T>, 4>, element 0.
    Apad(GType),
    /// A float matrix with atomic components (coherent members): array<array<atomic<u32>, stored>, C> of columns.
    Amat { t: MatrixType, stored: u32 },
    /// A double / dvecN as atomic 32-bit halves (coherent members): array<atomic<u32>, 2> for a scalar double, otherwise
    /// array<array<atomic<u32>, 2>, slots> (padded std140 double array elements and dvec3 elements included).
    Adbl { t: GType, slots: u32 },
    /// Struct stored as a layout-specific variant struct.
    Struct { t: Rc<StructType>, wgsl: String, fields: Rc<Vec<MemField>> },
    /// See [`RawRep`].
    Raw(RawRep),
}

impl MemRep {
    /// The TS discriminant `k`.
    pub fn k(&self) -> &'static str {
        match self {
            MemRep::Nat(_) => "nat",
            MemRep::Bool(_) => "bool",
            MemRep::Atomic(_) => "atomic",
            MemRep::Avec { .. } => "avec",
            MemRep::Wrap4(_) => "wrap4",
            MemRep::Mat(_) => "mat",
            MemRep::Rowmat { .. } => "rowmat",
            MemRep::Rmcol { .. } => "rmcol",
            MemRep::Array { .. } => "array",
            MemRep::Dwrap { .. } => "dwrap",
            MemRep::Dmat { .. } => "dmat",
            MemRep::Apad(_) => "apad",
            MemRep::Amat { .. } => "amat",
            MemRep::Adbl { .. } => "adbl",
            MemRep::Struct { .. } => "struct",
            MemRep::Raw(_) => "raw",
        }
    }

    /// The TS `rep.t`.
    pub fn t(&self) -> GType {
        match self {
            MemRep::Nat(t) | MemRep::Bool(t) | MemRep::Atomic(t) | MemRep::Wrap4(t) | MemRep::Apad(t) => t.clone(),
            MemRep::Dwrap { t, .. } | MemRep::Adbl { t, .. } | MemRep::Rmcol { t, .. } => t.clone(),
            MemRep::Avec { s, n, .. } => GType::Vector(*s, *n),
            MemRep::Mat(m) => GType::Matrix(*m),
            MemRep::Rowmat { t, .. } | MemRep::Dmat { t, .. } | MemRep::Amat { t, .. } => GType::Matrix(*t),
            MemRep::Array { elem, n, .. } => GType::Array(elem.clone(), *n),
            MemRep::Struct { t, .. } => GType::Struct(t.clone()),
            MemRep::Raw(r) => r.t.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BlockMemberLayout {
    pub name: String,
    pub ty: GType,
    pub rep: MemRep,
    pub offset: i64,
    /// For the WGSL declaration.
    pub wgsl_name: String,
}

pub fn is_natural(rep: &MemRep) -> bool {
    matches!(rep, MemRep::Nat(_))
}

/// Whether a representation holds atomics (atomic counters, coherent / volatile members).
pub fn is_atomic_rep(rep: &MemRep) -> bool {
    match rep {
        MemRep::Atomic(_) | MemRep::Avec { .. } | MemRep::Apad(_) | MemRep::Amat { .. } | MemRep::Adbl { .. } => true,
        MemRep::Array { of, .. } => is_atomic_rep(of),
        MemRep::Struct { fields, .. } => fields.iter().any(|f| is_atomic_rep(&f.rep)),
        _ => false,
    }
}

/// Load of an atomic word standing for a GLSL scalar of kind s (floats: their bits; bools: nonzero).
pub fn atomic_load_of(code: &str, s: Option<ScalarKind>) -> String {
    match s {
        Some(ScalarKind::Float) => format!("bitcast<f32>(atomicLoad(&{code}))"),
        Some(ScalarKind::Bool) => format!("(atomicLoad(&{code}) != 0u)"),
        _ => format!("atomicLoad(&{code})"),
    }
}

/// The atomic word of a GLSL scalar of kind s.
pub fn atomic_bits(x: &str, s: Option<ScalarKind>) -> String {
    match s {
        Some(ScalarKind::Float) => format!("bitcast<u32>({x})"),
        Some(ScalarKind::Bool) => format!("select(0u, 1u, {x})"),
        _ => x.to_string(),
    }
}

/// WGSL scalar of an atomic standing for a GLSL scalar (floats are stored as their bits).
pub fn atomic_scalar(s: Option<ScalarKind>) -> &'static str {
    if s == Some(ScalarKind::Int) {
        "i32"
    } else {
        "u32"
    }
}

/// The TS `t.s` of a scalar / vector type (`undefined` for the others).
pub(crate) fn comp_kind(t: &GType) -> Option<ScalarKind> {
    match t {
        GType::Scalar(s) | GType::Vector(s, _) => Some(*s),
        _ => None,
    }
}

/// Whether a value of type t can be stored as atomics (int / uint / float scalars, vectors and arrays of them).
pub fn atomic_capable(t: &GType) -> bool {
    match t {
        GType::Scalar(s) | GType::Vector(s, _) => {
            matches!(s, ScalarKind::Int | ScalarKind::Uint | ScalarKind::Float | ScalarKind::Int64 | ScalarKind::Uint64)
        }
        GType::Array(of, _) => atomic_capable(of) && !of.is_array(),
        _ => false,
    }
}

pub fn atomic_rep(t: &GType, in_array: bool) -> Result<MemRep> {
    use ScalarKind::*;
    // 64-bit integers (NV_shader_atomic_int64): two atomic words per component, updated under a lock (see builtins.ts).
    match t {
        GType::Scalar(Int64 | Uint64) => return Ok(MemRep::Adbl { t: t.clone(), slots: 1 }),
        GType::Vector(Int64 | Uint64, n) => {
            return Ok(MemRep::Adbl { t: t.clone(), slots: if in_array && *n == 3 { 4 } else { *n } });
        }
        GType::Scalar(Uint | Int | Float) => return Ok(MemRep::Atomic(t.clone())),
        GType::Vector(s @ (Uint | Int | Float), n) => {
            return Ok(MemRep::Avec { s: *s, n: *n, stored: if in_array && *n == 3 { 4 } else { *n } });
        }
        GType::Array(elem, n) => {
            let of = atomic_rep(elem, true)?;
            let el = match &of {
                MemRep::Adbl { t: ot, slots } => {
                    if matches!(ot, GType::Scalar(_)) && *slots == 1 {
                        "array<atomic<u32>, 2>".to_string()
                    } else {
                        format!("array<array<atomic<u32>, 2>, {slots}>")
                    }
                }
                MemRep::Avec { s, stored, .. } => format!("array<atomic<{}>, {stored}>", atomic_scalar(Some(*s))),
                _ => format!("atomic<{}>", atomic_scalar(comp_kind(elem))),
            };
            let wgsl = if *n < 0 { format!("array<{el}>") } else { format!("array<{el}, {n}>") };
            return Ok(MemRep::Array { elem: elem.clone(), n: *n, of: Rc::new(of), wgsl });
        }
        _ => {}
    }
    Err(CompileError::internal(format!("atomic operations require an int or uint member, not {}", type_name(t))))
}

pub fn make_atomic_rep(t: &GType) -> Result<MemRep> {
    atomic_rep(t, false)
}

pub fn is_opaque_deep(t: &GType) -> bool {
    match t {
        GType::Sampler(_) | GType::Image(_) | GType::AtomicUint => true,
        GType::Array(of, _) => is_opaque_deep(of),
        GType::Struct(s) => s.fields.iter().any(|f| is_opaque_deep(&f.ty)),
        _ => false,
    }
}

/// `{ offsets, size, align }` of `structOffsets` / `naturalOffsets`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructOffsets {
    pub offsets: Vec<i64>,
    pub size: i64,
    pub align: i64,
}

pub fn struct_offsets(t: &StructType, layout: Layout) -> Result<StructOffsets> {
    let mut offset = 0;
    let mut align = if layout == BlockLayout::Std140 { 16 } else { 1 };
    let mut offsets = Vec::new();
    for f in &t.fields {
        let l = layout_of(&f.ty, layout)?;
        offset = round_up(offset, l.align);
        offsets.push(offset);
        offset += l.size;
        align = align.max(l.align);
    }
    Ok(StructOffsets { offsets, size: round_up(offset, align), align })
}

pub fn natural_offsets(t: &StructType) -> Result<StructOffsets> {
    let mut offset = 0;
    let mut align = 1;
    let mut offsets = Vec::new();
    for f in &t.fields {
        let l = wgsl_layout_of(&f.ty)?;
        offset = round_up(offset, l.align);
        offsets.push(offset);
        offset += l.size;
        align = align.max(l.align);
    }
    Ok(StructOffsets { offsets, size: round_up(offset, align), align })
}

pub fn rep_key(t: &GType) -> String {
    // Struct variants differ by the matrix majorness of their members (block-level row_major reaches into structs).
    match t {
        GType::Struct(s) => {
            if has_row_major(t) {
                let fs: Vec<String> = s.fields.iter().map(|f| rep_key(&f.ty)).collect();
                format!("struct {} {{{}}}", s.name, fs.join(";"))
            } else {
                format!("struct {}", s.name)
            }
        }
        GType::Matrix(m) if m.row_major => format!("{} row_major", type_name(t)),
        GType::Array(of, n) => format!("{}[{n}]", rep_key(of)),
        _ => type_name(t),
    }
}

/// Bit string of the majorness of the matrices in a struct, in declaration order (distinguishes variants).
pub fn major_mask(t: &GType) -> String {
    fn walk(x: &GType, bits: &mut String) {
        match x {
            GType::Matrix(m) => bits.push(if m.row_major { '1' } else { '0' }),
            GType::Array(of, _) => walk(of, bits),
            GType::Struct(s) => s.fields.iter().for_each(|f| walk(&f.ty, bits)),
            _ => {}
        }
    }
    let mut bits = String::new();
    walk(t, &mut bits);
    bits
}

/// `s.replace(/[^A-Za-z0-9]+/g, '_').replace(/_+$/, '')`.
pub fn mangle(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_run = false;
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c);
            in_run = false;
        } else if !in_run {
            out.push('_');
            in_run = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    out
}

pub fn same_type(a: &GType, b: &GType) -> bool {
    type_equals(a, b)
}

/// Component kind of a matrix.
pub fn scalar_of_matrix(t: &MatrixType) -> ScalarKind {
    if t.d {
        ScalarKind::Double
    } else if t.h {
        ScalarKind::Float16
    } else {
        ScalarKind::Float
    }
}
