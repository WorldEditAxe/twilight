//! WGSL spellings and interface-block memory layouts (second half of `src/glsl/types.ts`; re-exported from
//! `crate::types`).

use crate::types::*;
use crate::{CompileError, Result};

// ---------------------------------------------------------------------------
// WGSL spellings (natural layout, i.e. function/private address space).

pub fn wgsl_scalar(s: ScalarKind) -> &'static str {
    match s {
        ScalarKind::Float => "f32",
        ScalarKind::Int => "i32",
        ScalarKind::Uint => "u32",
        ScalarKind::Double | ScalarKind::Int64 | ScalarKind::Uint64 => "vec2<u32>",
        ScalarKind::Float16 => "f16",
        ScalarKind::Bool => "bool",
    }
}

/// WGSL type of a double vector (array of raw binary64 values).
pub fn dvec_wgsl(n: u32) -> String {
    format!("array<vec2<u32>, {n}>")
}

/// WGSL type for a non-opaque value type. Struct names are mapped through `struct_name` (TS default: identity).
pub fn wgsl_type(t: &GType, struct_name: &dyn Fn(&str) -> String) -> Result<String> {
    Ok(match t {
        GType::Scalar(s) => wgsl_scalar(*s).to_string(),
        GType::Vector(s, n) => {
            if is64_kind(Some(*s)) {
                dvec_wgsl(*n)
            } else {
                format!("vec{n}<{}>", wgsl_scalar(*s))
            }
        }
        GType::Matrix(m) => {
            if m.d {
                format!("array<{}, {}>", dvec_wgsl(m.r), m.c)
            } else {
                format!("mat{}x{}<{}>", m.c, m.r, if m.h { "f16" } else { "f32" })
            }
        }
        GType::Array(of, n) => {
            if *n < 0 {
                format!("array<{}>", wgsl_type(of, struct_name)?)
            } else {
                format!("array<{}, {n}>", wgsl_type(of, struct_name)?)
            }
        }
        GType::Struct(s) => struct_name(&s.name),
        GType::AtomicUint => "atomic<u32>".to_string(),
        GType::Sampler(SamplerType { bh: true, .. }) | GType::Image(ImageType { bh: true, .. }) => "vec2<u32>".to_string(),
        _ => return Err(CompileError::internal(format!("no WGSL value type for {}", type_name(t)))),
    })
}

/// `wgslType(t)` with the default (identity) structure name mapping.
pub fn wgsl_type_default(t: &GType) -> Result<String> {
    wgsl_type(t, &|n| n.to_string())
}

// ---------------------------------------------------------------------------
// Interface-block memory layouts.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlockLayout {
    Std140,
    Std430,
    Shared,
    Packed,
}

impl BlockLayout {
    pub fn as_str(self) -> &'static str {
        match self {
            BlockLayout::Std140 => "std140",
            BlockLayout::Std430 => "std430",
            BlockLayout::Shared => "shared",
            BlockLayout::Packed => "packed",
        }
    }
    pub fn parse(s: &str) -> Option<BlockLayout> {
        Some(match s {
            "std140" => BlockLayout::Std140,
            "std430" => BlockLayout::Std430,
            "shared" => BlockLayout::Shared,
            "packed" => BlockLayout::Packed,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayoutInfo {
    pub size: i64,
    pub align: i64,
    /// Array stride when the type is an array.
    pub stride: Option<i64>,
    /// Matrix column stride.
    pub matrix_stride: Option<i64>,
}

fn sa(size: i64, align: i64) -> LayoutInfo {
    LayoutInfo { size, align, stride: None, matrix_stride: None }
}

/// Base alignment/size per the std140/std430 rules (GL 4.6 §7.6.2.2). Matrices are column-major.
/// The TS parameter is `'std140' | 'std430'`: any `layout` other than `Std140` behaves as std430.
pub fn layout_of(t: &GType, layout: BlockLayout) -> Result<LayoutInfo> {
    let std140 = layout == BlockLayout::Std140;
    if is_handle_type(t) {
        return layout_of(&BH_VALUE, layout);
    }
    Ok(match t {
        GType::Scalar(s) => {
            if is64_kind(Some(*s)) {
                sa(8, 8)
            } else if *s == ScalarKind::Float16 {
                sa(2, 2)
            } else {
                sa(4, 4)
            }
        }
        GType::Vector(s, n) => {
            let cs = if is64_kind(Some(*s)) {
                8
            } else if *s == ScalarKind::Float16 {
                2
            } else {
                4
            };
            let n = *n as i64;
            sa(cs * n, if n == 2 { 2 * cs } else { 4 * cs })
        }
        GType::Matrix(m) => {
            // Column-major: an array of C column vectors of R components. Row-major: R row vectors of C components.
            let (n, count) = if m.row_major { (m.c, m.r) } else { (m.r, m.c) };
            let k = if m.d {
                ScalarKind::Double
            } else if m.h {
                ScalarKind::Float16
            } else {
                ScalarKind::Float
            };
            let vec_l = layout_of(&GType::Vector(k, n), layout)?;
            let mut stride = round_up(vec_l.size, vec_l.align);
            if std140 {
                stride = round_up(stride, 16);
            }
            let align = if std140 { vec_l.align.max(16) } else { vec_l.align };
            LayoutInfo { size: stride * count as i64, align, stride: None, matrix_stride: Some(stride) }
        }
        GType::Array(of, n) => {
            let el = layout_of(of, layout)?;
            let mut align = el.align;
            if std140 {
                align = round_up(align, 16);
            }
            let stride = round_up(el.size, align);
            LayoutInfo { size: if *n < 0 { 0 } else { stride * n }, align, stride: Some(stride), matrix_stride: None }
        }
        GType::Struct(st) => {
            let mut offset = 0;
            let mut align = if std140 { 16 } else { 4 };
            for f in &st.fields {
                let fl = layout_of(&f.ty, layout)?;
                offset = round_up(offset, fl.align) + fl.size;
                align = align.max(fl.align);
            }
            sa(round_up(offset, align), align)
        }
        GType::AtomicUint => sa(4, 4),
        _ => return Err(CompileError::internal(format!("type {} cannot be used in a block", type_name(t)))),
    })
}

/// `Math.ceil(v / a) * a` (integers; `a` must be positive).
pub fn round_up(v: i64, a: i64) -> i64 {
    (v + a - 1).div_euclid(a) * a
}

/// The WGSL natural (storage/uniform address space) alignment and size of a WGSL-mapped type (`size`, `align`).
pub fn wgsl_layout_of(t: &GType) -> Result<LayoutInfo> {
    if is_handle_type(t) {
        return wgsl_layout_of(&BH_VALUE);
    }
    Ok(match t {
        GType::Scalar(s) => {
            if is64_kind(Some(*s)) {
                sa(8, 8)
            } else if *s == ScalarKind::Float16 {
                sa(2, 2)
            } else {
                sa(4, 4)
            }
        }
        GType::Vector(s, n) => {
            let n = *n as i64;
            if is64_kind(Some(*s)) {
                sa(8 * n, 8)
            } else if *s == ScalarKind::Float16 {
                sa(2 * n, if n == 2 { 4 } else { 8 })
            } else {
                sa(4 * n, if n == 2 { 8 } else { 16 })
            }
        }
        GType::Matrix(m) => {
            let (c, r) = (m.c as i64, m.r as i64);
            if m.d {
                sa(8 * c * r, 8)
            } else if m.h {
                sa(c * if r == 2 { 4 } else { 8 }, if r == 2 { 4 } else { 8 })
            } else {
                sa(c * if r == 2 { 8 } else { 16 }, if r == 2 { 8 } else { 16 })
            }
        }
        GType::Array(of, n) => {
            let el = wgsl_layout_of(of)?;
            let stride = round_up(el.size, el.align);
            sa(if *n < 0 { 0 } else { stride * n }, el.align)
        }
        GType::Struct(st) => {
            let mut offset = 0;
            let mut align = 1;
            for f in &st.fields {
                let fl = wgsl_layout_of(&f.ty)?;
                offset = round_up(offset, fl.align) + fl.size;
                align = align.max(fl.align);
            }
            sa(round_up(offset, align), align)
        }
        GType::AtomicUint => sa(4, 4),
        _ => return Err(CompileError::internal(format!("type {} has no WGSL layout", type_name(t)))),
    })
}

// ---------------------------------------------------------------------------
// Bindless units and block-type transforms.

use std::rc::Rc;

/// First virtual texture / image unit of the ARB_bindless_texture dispatch tables.
pub const BINDLESS_UNIT_BASE: i64 = 4096;
/// Slots of a table (at most): a type's virtual units are BINDLESS_UNIT_BASE + typeIndex * BINDLESS_TYPE_UNITS + slot.
pub const BINDLESS_TYPE_UNITS: i64 = 128;
/// Units of a stage's table within its type's range (a table holds at most 16 slots).
pub const BINDLESS_STAGE_UNITS: i64 = 16;
pub const BL_STAGES: [&str; 6] = ["vertex", "tess_control", "tess_evaluation", "geometry", "fragment", "compute"];

/// A sampler or image type (the argument of the bindless unit helpers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplerOrImage {
    Sampler(SamplerType),
    Image(ImageType),
}

impl SamplerOrImage {
    /// `None` unless `t` is a sampler or image.
    pub fn from_gtype(t: &GType) -> Option<SamplerOrImage> {
        match t {
            GType::Sampler(s) => Some(SamplerOrImage::Sampler(*s)),
            GType::Image(i) => Some(SamplerOrImage::Image(*i)),
            _ => None,
        }
    }
}

/// The first virtual unit of a stage's table of a type.
pub fn bindless_stage_unit_base(t: &SamplerOrImage, stage: &str) -> i64 {
    bindless_unit_base(t) + (BL_STAGES.iter().position(|s| *s == stage).unwrap_or(0) as i64) * BINDLESS_STAGE_UNITS
}

/// The first virtual unit of the bindless table of a sampler / image type (a fixed number per type).
pub fn bindless_unit_base(t: &SamplerOrImage) -> i64 {
    let (is_image, dim, sk, ms, arrayed, shadow) = match t {
        SamplerOrImage::Sampler(s) => (0, s.dim, s.s, s.ms, s.arrayed, s.shadow),
        SamplerOrImage::Image(i) => (1, i.dim, i.s, i.ms, i.arrayed, false),
    };
    let dim = match dim {
        SamplerDim::D1 => 0,
        SamplerDim::D2 => 1,
        SamplerDim::D3 => 2,
        SamplerDim::Cube => 3,
        SamplerDim::Rect => 4,
        SamplerDim::Buffer => 5,
    };
    let s = match sk {
        SampledKind::Int => 1,
        SampledKind::Uint => 2,
        SampledKind::Float => 0,
    };
    let idx = ((((is_image * 3 + s) * 7 + dim + ms as i64) * 2) + arrayed as i64) * 2 + shadow as i64;
    BINDLESS_UNIT_BASE + idx * BINDLESS_TYPE_UNITS
}

/// Remove opaque members (samplers/images) from a type; None if nothing remains.
pub fn strip_opaque(t: &GType) -> Option<GType> {
    if is_handle_type(t) {
        return Some(t.clone());
    }
    match t {
        GType::Sampler(_) | GType::Image(_) | GType::AtomicUint => None,
        GType::Array(of, n) => strip_opaque(of).map(|of| GType::Array(Rc::new(of), *n)),
        GType::Struct(s) => {
            let fields: Vec<StructField> = s
                .fields
                .iter()
                .filter_map(|f| strip_opaque(&f.ty).map(|ty| StructField { name: f.name.clone(), ty, precision: None }))
                .collect();
            if fields.is_empty() {
                None
            } else {
                Some(GType::Struct(Rc::new(StructType { name: s.name.clone(), fields })))
            }
        }
        _ => Some(t.clone()),
    }
}

/// Apply a row_major / column_major qualifier to every matrix in t (through arrays and struct members).
pub fn with_matrix_major(t: &GType, row_major: bool) -> GType {
    match t {
        GType::Matrix(m) => {
            if row_major {
                GType::Matrix(MatrixType { row_major: true, ..*m })
            } else {
                mat(m.c, m.r, m.d, m.h)
            }
        }
        GType::Array(of, n) => GType::Array(Rc::new(with_matrix_major(of, row_major)), *n),
        GType::Struct(s) => GType::Struct(Rc::new(StructType {
            name: s.name.clone(),
            fields: s.fields.iter().map(|f| StructField { ty: with_matrix_major(&f.ty, row_major), ..f.clone() }).collect(),
        })),
        _ => t.clone(),
    }
}

/// True if a row_major matrix occurs anywhere in t.
pub fn has_row_major(t: &GType) -> bool {
    match t {
        GType::Matrix(m) => m.row_major,
        GType::Array(of, _) => has_row_major(of),
        GType::Struct(s) => s.fields.iter().any(|f| has_row_major(&f.ty)),
        _ => false,
    }
}
