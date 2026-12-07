//! Interface I/O: link errors, GL type enums, uniform / interface leaves and slots, location allocation.
//! Ports `src/glsl/linker/io.ts` (plus `glComponents` of `stage-module.ts`, needed by `link_program`; the
//! stage-module port should re-export it).
//!
//! `LinkError` (TS: a class extending `Error`) is a struct; `BufferedImageMismatch` (extends `LinkError`) is a
//! `LinkError` whose `buffered_image_mismatch` field is set (callers test `is_buffered_image_mismatch()`).
use std::collections::HashSet;

use indexmap::IndexMap;

use crate::names::wgsl_field_name;
use crate::translator::{location_count, ShaderStage};
use crate::types::{is64_kind, layout_of, round_up, strip_opaque, type_name, BlockLayout, GType, ScalarKind};

/// TS `LinkError`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkError {
    pub message: String,
    /// `BufferedImageMismatch.stages`: images buffer-backed in some stages but not in others: the stages to
    /// retranslate with them forced buffered (stage -> image names).
    pub buffered_image_mismatch: Option<IndexMap<ShaderStage, Vec<String>>>,
}

impl LinkError {
    pub fn new(message: impl Into<String>) -> LinkError {
        LinkError { message: message.into(), buffered_image_mismatch: None }
    }
    /// `new BufferedImageMismatch(stages)`.
    pub fn buffered_image_mismatch(stages: IndexMap<ShaderStage, Vec<String>>) -> LinkError {
        LinkError {
            message: "internal: buffer-backed images differ between stages".into(),
            buffered_image_mismatch: Some(stages),
        }
    }
    /// `err instanceof BufferedImageMismatch`.
    pub fn is_buffered_image_mismatch(&self) -> bool {
        self.buffered_image_mismatch.is_some()
    }
}

impl std::fmt::Display for LinkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for LinkError {}

// ---------------------------------------------------------------------------

/// GL enum values (src/gl/constants.ts) of the sampler / image uniform types.
fn gl_sampler_enum(name: &str) -> Option<u32> {
    Some(match name {
        "GL_IMAGE_1D" => 0x904C,
        "GL_IMAGE_1D_ARRAY" => 0x9052,
        "GL_IMAGE_2D" => 0x904D,
        "GL_IMAGE_2D_ARRAY" => 0x9053,
        "GL_IMAGE_2D_MULTISAMPLE" => 0x9055,
        "GL_IMAGE_2D_MULTISAMPLE_ARRAY" => 0x9056,
        "GL_IMAGE_2D_RECT" => 0x904F,
        "GL_IMAGE_3D" => 0x904E,
        "GL_IMAGE_BINDING_ACCESS" => 0x8F3E,
        "GL_IMAGE_BINDING_FORMAT" => 0x906E,
        "GL_IMAGE_BINDING_LAYER" => 0x8F3D,
        "GL_IMAGE_BINDING_LAYERED" => 0x8F3C,
        "GL_IMAGE_BINDING_LEVEL" => 0x8F3B,
        "GL_IMAGE_BINDING_NAME" => 0x8F3A,
        "GL_IMAGE_BUFFER" => 0x9051,
        "GL_IMAGE_CLASS_10_10_10_2" => 0x82C3,
        "GL_IMAGE_CLASS_11_11_10" => 0x82C2,
        "GL_IMAGE_CLASS_1_X_16" => 0x82BE,
        "GL_IMAGE_CLASS_1_X_32" => 0x82BB,
        "GL_IMAGE_CLASS_1_X_8" => 0x82C1,
        "GL_IMAGE_CLASS_2_X_16" => 0x82BD,
        "GL_IMAGE_CLASS_2_X_32" => 0x82BA,
        "GL_IMAGE_CLASS_2_X_8" => 0x82C0,
        "GL_IMAGE_CLASS_4_X_16" => 0x82BC,
        "GL_IMAGE_CLASS_4_X_32" => 0x82B9,
        "GL_IMAGE_CLASS_4_X_8" => 0x82BF,
        "GL_IMAGE_COMPATIBILITY_CLASS" => 0x82A8,
        "GL_IMAGE_CUBE" => 0x9050,
        "GL_IMAGE_CUBE_MAP_ARRAY" => 0x9054,
        "GL_IMAGE_FORMAT_COMPATIBILITY_BY_CLASS" => 0x90C9,
        "GL_IMAGE_FORMAT_COMPATIBILITY_BY_SIZE" => 0x90C8,
        "GL_IMAGE_FORMAT_COMPATIBILITY_TYPE" => 0x90C7,
        "GL_IMAGE_PIXEL_FORMAT" => 0x82A9,
        "GL_IMAGE_PIXEL_TYPE" => 0x82AA,
        "GL_IMAGE_TEXEL_SIZE" => 0x82A7,
        "GL_INT_IMAGE_1D" => 0x9057,
        "GL_INT_IMAGE_1D_ARRAY" => 0x905D,
        "GL_INT_IMAGE_2D" => 0x9058,
        "GL_INT_IMAGE_2D_ARRAY" => 0x905E,
        "GL_INT_IMAGE_2D_MULTISAMPLE" => 0x9060,
        "GL_INT_IMAGE_2D_MULTISAMPLE_ARRAY" => 0x9061,
        "GL_INT_IMAGE_2D_RECT" => 0x905A,
        "GL_INT_IMAGE_3D" => 0x9059,
        "GL_INT_IMAGE_BUFFER" => 0x905C,
        "GL_INT_IMAGE_CUBE" => 0x905B,
        "GL_INT_IMAGE_CUBE_MAP_ARRAY" => 0x905F,
        "GL_INT_SAMPLER_1D" => 0x8DC9,
        "GL_INT_SAMPLER_1D_ARRAY" => 0x8DCE,
        "GL_INT_SAMPLER_2D" => 0x8DCA,
        "GL_INT_SAMPLER_2D_ARRAY" => 0x8DCF,
        "GL_INT_SAMPLER_2D_MULTISAMPLE" => 0x9109,
        "GL_INT_SAMPLER_2D_MULTISAMPLE_ARRAY" => 0x910C,
        "GL_INT_SAMPLER_2D_RECT" => 0x8DCD,
        "GL_INT_SAMPLER_3D" => 0x8DCB,
        "GL_INT_SAMPLER_BUFFER" => 0x8DD0,
        "GL_INT_SAMPLER_CUBE" => 0x8DCC,
        "GL_INT_SAMPLER_CUBE_MAP_ARRAY" => 0x900E,
        "GL_SAMPLER_1D" => 0x8B5D,
        "GL_SAMPLER_1D_ARRAY" => 0x8DC0,
        "GL_SAMPLER_1D_ARRAY_SHADOW" => 0x8DC3,
        "GL_SAMPLER_1D_SHADOW" => 0x8B61,
        "GL_SAMPLER_2D" => 0x8B5E,
        "GL_SAMPLER_2D_ARRAY" => 0x8DC1,
        "GL_SAMPLER_2D_ARRAY_SHADOW" => 0x8DC4,
        "GL_SAMPLER_2D_MULTISAMPLE" => 0x9108,
        "GL_SAMPLER_2D_MULTISAMPLE_ARRAY" => 0x910B,
        "GL_SAMPLER_2D_RECT" => 0x8B63,
        "GL_SAMPLER_2D_RECT_SHADOW" => 0x8B64,
        "GL_SAMPLER_2D_SHADOW" => 0x8B62,
        "GL_SAMPLER_3D" => 0x8B5F,
        "GL_SAMPLER_BINDING" => 0x8919,
        "GL_SAMPLER_BUFFER" => 0x8DC2,
        "GL_SAMPLER_CUBE" => 0x8B60,
        "GL_SAMPLER_CUBE_MAP_ARRAY" => 0x900C,
        "GL_SAMPLER_CUBE_MAP_ARRAY_SHADOW" => 0x900D,
        "GL_SAMPLER_CUBE_SHADOW" => 0x8DC5,
        "GL_UNSIGNED_INT_IMAGE_1D" => 0x9062,
        "GL_UNSIGNED_INT_IMAGE_1D_ARRAY" => 0x9068,
        "GL_UNSIGNED_INT_IMAGE_2D" => 0x9063,
        "GL_UNSIGNED_INT_IMAGE_2D_ARRAY" => 0x9069,
        "GL_UNSIGNED_INT_IMAGE_2D_MULTISAMPLE" => 0x906B,
        "GL_UNSIGNED_INT_IMAGE_2D_MULTISAMPLE_ARRAY" => 0x906C,
        "GL_UNSIGNED_INT_IMAGE_2D_RECT" => 0x9065,
        "GL_UNSIGNED_INT_IMAGE_3D" => 0x9064,
        "GL_UNSIGNED_INT_IMAGE_BUFFER" => 0x9067,
        "GL_UNSIGNED_INT_IMAGE_CUBE" => 0x9066,
        "GL_UNSIGNED_INT_IMAGE_CUBE_MAP_ARRAY" => 0x906A,
        "GL_UNSIGNED_INT_SAMPLER_1D" => 0x8DD1,
        "GL_UNSIGNED_INT_SAMPLER_1D_ARRAY" => 0x8DD6,
        "GL_UNSIGNED_INT_SAMPLER_2D" => 0x8DD2,
        "GL_UNSIGNED_INT_SAMPLER_2D_ARRAY" => 0x8DD7,
        "GL_UNSIGNED_INT_SAMPLER_2D_MULTISAMPLE" => 0x910A,
        "GL_UNSIGNED_INT_SAMPLER_2D_MULTISAMPLE_ARRAY" => 0x910D,
        "GL_UNSIGNED_INT_SAMPLER_2D_RECT" => 0x8DD5,
        "GL_UNSIGNED_INT_SAMPLER_3D" => 0x8DD3,
        "GL_UNSIGNED_INT_SAMPLER_BUFFER" => 0x8DD8,
        "GL_UNSIGNED_INT_SAMPLER_CUBE" => 0x8DD4,
        "GL_UNSIGNED_INT_SAMPLER_CUBE_MAP_ARRAY" => 0x900F,
        _ => return None,
    })
}

/// `glTypeEnum`: the GL type enum of a uniform / attribute type (0 when none).
pub fn gl_type_enum(t: &GType) -> u32 {
    match t {
        GType::Scalar(s) => match s {
            ScalarKind::Float => 0x1406,
            ScalarKind::Int => 0x1404,
            ScalarKind::Uint => 0x1405,
            ScalarKind::Double => 0x140A,
            ScalarKind::Int64 => 0x140E,
            ScalarKind::Uint64 => 0x140F,
            ScalarKind::Float16 => 0x8FF8,
            ScalarKind::Bool => 0x8B56,
        },
        GType::Vector(s, n) => {
            let tbl: [u32; 3] = match s {
                ScalarKind::Float => [0x8B50, 0x8B51, 0x8B52],
                ScalarKind::Int => [0x8B53, 0x8B54, 0x8B55],
                ScalarKind::Uint => [0x8DC6, 0x8DC7, 0x8DC8],
                ScalarKind::Bool => [0x8B57, 0x8B58, 0x8B59],
                ScalarKind::Double => [0x8FFC, 0x8FFD, 0x8FFE],
                ScalarKind::Int64 => [0x8FE9, 0x8FEA, 0x8FEB],
                ScalarKind::Uint64 => [0x8FF5, 0x8FF6, 0x8FF7],
                ScalarKind::Float16 => [0x8FF9, 0x8FFA, 0x8FFB],
            };
            (*n as usize).checked_sub(2).and_then(|i| tbl.get(i).copied()).unwrap_or(0)
        }
        GType::Matrix(m) => {
            // [2x2, 3x3, 4x4, 2x3, 2x4, 3x2, 3x4, 4x2, 4x3] (columns x rows)
            let idx = match (m.c, m.r) {
                (2, 2) => 0,
                (3, 3) => 1,
                (4, 4) => 2,
                (2, 3) => 3,
                (2, 4) => 4,
                (3, 2) => 5,
                (3, 4) => 6,
                (4, 2) => 7,
                (4, 3) => 8,
                _ => return 0,
            };
            let tbl: [u32; 9] = if m.d {
                [0x8F46, 0x8F47, 0x8F48, 0x8F49, 0x8F4A, 0x8F4B, 0x8F4C, 0x8F4D, 0x8F4E]
            } else if m.h {
                [0x91C5, 0x91C6, 0x91C7, 0x91C8, 0x91C9, 0x91CA, 0x91CB, 0x91CC, 0x91CD]
            } else {
                [0x8B5A, 0x8B5B, 0x8B5C, 0x8B65, 0x8B66, 0x8B67, 0x8B68, 0x8B69, 0x8B6A]
            };
            tbl[idx]
        }
        GType::AtomicUint => 0x92DB,
        GType::Sampler(_) | GType::Image(_) => {
            let up = type_name(t).to_uppercase();
            // `^([IU])?(SAMPLER|IMAGE)` becomes `INT_` / `UNSIGNED_INT_` and the keyword with an underscore.
            let keyword = |s: &str| ["SAMPLER", "IMAGE"].into_iter().find(|k| s.starts_with(k));
            let (prefix, at) = match up.as_bytes().first() {
                Some(b'I') if keyword(&up[1..]).is_some() => ("INT_", 1),
                Some(b'U') if keyword(&up[1..]).is_some() => ("UNSIGNED_INT_", 1),
                _ => ("", 0),
            };
            let n = match keyword(&up[at..]) {
                Some(k) => format!("{prefix}{k}_{}", &up[at + k.len()..]),
                None => up,
            };
            let n = n
                .replacen("2DRECT", "2D_RECT", 1)
                .replacen("2DMS", "2D_MULTISAMPLE", 1)
                .replacen("ARRAY", "_ARRAY", 1)
                .replacen("SHADOW", "_SHADOW", 1);
            // (`__+` becomes `_`.)
            let mut collapsed = String::with_capacity(n.len());
            for ch in n.chars() {
                if ch != '_' || !collapsed.ends_with('_') {
                    collapsed.push(ch);
                }
            }
            let n = collapsed;
            let n = n.strip_suffix('_').map(str::to_string).unwrap_or(n);
            let n = n.replacen("CUBE_ARRAY", "CUBE_MAP_ARRAY", 1);
            gl_sampler_enum(&format!("GL_{n}")).unwrap_or(0)
        }
        _ => 0,
    }
}

// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Leaf {
    pub name: String,
    pub ty: GType,
    pub size: i64,
    pub offset: i64,
    pub array_stride: i64,
    pub matrix_stride: i64,
}

/// Enumerate GL active-uniform leaves of a value of type t (std140 offsets, opaque members get offset -1).
/// Most interface / block leaves one declaration expands to (a bound for hostile array sizes; real shaders have a few thousand).
const MAX_LEAVES: usize = 1 << 20;

pub fn enumerate_leaves(name: &str, t: &GType, offset: i64, layout: BlockLayout, out: &mut Vec<Leaf>) -> Result<(), LinkError> {
    let li = |t: &GType| layout_of(t, layout).map_err(|e| LinkError::new(e.message));
    let stripped = strip_opaque(t);
    match t {
        GType::Struct(st) => {
            let mut off = offset;
            for f in &st.fields {
                if let Some(sf) = strip_opaque(&f.ty) {
                    let l = li(&sf)?;
                    off = round_up(off, l.align);
                    enumerate_leaves(&format!("{name}.{}", f.name), &f.ty, off, layout, out)?;
                    off += l.size;
                } else {
                    enumerate_leaves(&format!("{name}.{}", f.name), &f.ty, -1, layout, out)?;
                }
            }
            Ok(())
        }
        GType::Array(leaf, n) => {
            let stride = match &stripped {
                Some(s) => li(s)?.stride.unwrap_or(0),
                None => 0,
            };
            if matches!(**leaf, GType::Struct(_) | GType::Array(..)) {
                for i in 0..(*n).max(1) {
                    // (JS arrays and Sets give out at 2^24-2^32 entries; hostile array sizes must not exhaust memory.)
                    if out.len() > MAX_LEAVES {
                        return Err(LinkError::new("Invalid array length"));
                    }
                    let off = if offset < 0 { -1 } else { offset + i * stride };
                    enumerate_leaves(&format!("{name}[{i}]"), leaf, off, layout, out)?;
                }
                return Ok(());
            }
            let ms = if matches!(**leaf, GType::Matrix(_)) { li(leaf)?.matrix_stride.unwrap_or(0) } else { 0 };
            out.push(Leaf { name: format!("{name}[0]"), ty: (**leaf).clone(), size: (*n).max(1), offset, array_stride: stride, matrix_stride: ms });
            Ok(())
        }
        _ => {
            let ms = if matches!(t, GType::Matrix(_)) { li(t)?.matrix_stride.unwrap_or(0) } else { 0 };
            out.push(Leaf { name: name.to_string(), ty: t.clone(), size: 1, offset, array_stride: 0, matrix_stride: ms });
            Ok(())
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct IoLeaf {
    pub acc: String,
    pub ty: GType,
    /// Location offset from the variable's first location.
    pub loc: i64,
    /// First component within the location (double leaves).
    pub comp: Option<i64>,
}

fn dvec(out: &mut Vec<IoLeaf>, n: i64, acc: &str, loc: i64) -> i64 {
    let u2 = GType::Vector(ScalarKind::Uint, 2);
    if n == 1 {
        out.push(IoLeaf { acc: acc.to_string(), ty: u2, loc, comp: Some(0) });
        return loc + 1;
    }
    for i in 0..n {
        out.push(IoLeaf { acc: format!("{acc}[{i}]"), ty: u2.clone(), loc: loc + (i >> 1), comp: Some((i & 1) * 2) });
    }
    loc + if n > 2 { 2 } else { 1 }
}

fn io_rec(out: &mut Vec<IoLeaf>, t: &GType, acc: &str, mut loc: i64) -> i64 {
    match t {
        GType::Matrix(m) => {
            if m.d {
                for i in 0..m.c {
                    loc = dvec(out, m.r as i64, &format!("{acc}[{i}]"), loc);
                }
                return loc;
            }
            for i in 0..m.c {
                out.push(IoLeaf { acc: format!("{acc}[{i}]"), ty: GType::Vector(ScalarKind::Float, m.r), loc: loc + i as i64, comp: None });
            }
            loc + m.c as i64
        }
        GType::Scalar(s) | GType::Vector(s, _) => {
            if is64_kind(Some(*s)) {
                let n = if let GType::Vector(_, n) = t { *n as i64 } else { 1 };
                return dvec(out, n, acc, loc);
            }
            out.push(IoLeaf { acc: acc.to_string(), ty: t.clone(), loc, comp: None });
            loc + 1
        }
        GType::Array(of, n) => {
            for i in 0..*n {
                if out.len() > MAX_LEAVES {
                    break;
                }
                loc = io_rec(out, of, &format!("{acc}[{i}]"), loc);
            }
            loc
        }
        GType::Struct(st) => {
            for f in &st.fields {
                loc = io_rec(out, &f.ty, &format!("{acc}.{}", wgsl_field_name(&f.name)), loc);
            }
            loc
        }
        _ => {
            out.push(IoLeaf { acc: acc.to_string(), ty: t.clone(), loc, comp: None });
            loc + 1
        }
    }
}

/// Interface leaves of a value: scalars/vectors with their location offset. A double component is a uvec2 leaf
/// (its raw bits) with `comp` = 0 or 2: two doubles share one 4-component location (dvec3/dvec4 take two).
pub fn io_leaves(t: &GType, acc: &str) -> Vec<IoLeaf> {
    let mut out = Vec::new();
    io_rec(&mut out, t, acc, 0);
    out
}

/// One WGSL inter-stage variable: a plain leaf, or one or two double leaves packed in a uvec2 / uvec4.
#[derive(Clone, Debug)]
pub struct IoSlot {
    pub loc: i64,
    pub ty: GType,
    /// Expression of the location's value (outputs).
    pub value: String,
    /// Targets storing the location's value (inputs): `(leaf accessor, swizzle of the value)`; see [`IoSlot::assign`].
    pub targets: Vec<(String, &'static str)>,
}

impl IoSlot {
    /// TS `slot.assign(v)`: statements storing the location's value `v` into the leaves.
    pub fn assign(&self, v: &str) -> Vec<String> {
        self.targets.iter().map(|(acc, sw)| format!("{acc} = {v}{sw};")).collect()
    }
}

pub fn io_slots(leaves: &[IoLeaf]) -> Vec<IoSlot> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < leaves.len() {
        let l = &leaves[i];
        if l.comp.is_none() {
            out.push(IoSlot { loc: l.loc, ty: l.ty.clone(), value: l.acc.clone(), targets: vec![(l.acc.clone(), "")] });
            i += 1;
            continue;
        }
        let pair = match leaves.get(i + 1) {
            Some(p) if p.comp == Some(2) && p.loc == l.loc => Some(p),
            _ => None,
        };
        if let Some(p) = pair {
            i += 1;
            out.push(IoSlot {
                loc: l.loc,
                ty: GType::Vector(ScalarKind::Uint, 4),
                value: format!("vec4<u32>({}, {})", l.acc, p.acc),
                targets: vec![(l.acc.clone(), ".xy"), (p.acc.clone(), ".zw")],
            });
        } else {
            out.push(IoSlot { loc: l.loc, ty: l.ty.clone(), value: l.acc.clone(), targets: vec![(l.acc.clone(), "")] });
        }
        i += 1;
    }
    out
}

/// Allocate locations for interface variables without explicit ones. `vars`: (explicit location, type); `fixed`:
/// the keys of the TS `fixed` map (locations that are taken); `count`: locations of a type (TS default `locationCount`).
pub fn allocate(vars: &[(Option<i64>, &GType)], fixed: &[i64], count: &dyn Fn(&GType) -> i64) -> Result<Vec<i64>, LinkError> {
    // JS `Set` holds at most 2^24 entries: a larger location range throws a RangeError in the TS (hostile array sizes).
    const SET_MAX: i64 = 1 << 24;
    let too_big = || LinkError::new("Set maximum size exceeded");
    let mut used = HashSet::new();
    for (loc, ty) in vars {
        if let Some(l) = loc {
            let n = count(ty);
            if n > SET_MAX {
                return Err(too_big());
            }
            for i in 0..n {
                used.insert(l.wrapping_add(i));
            }
        }
    }
    for k in fixed {
        used.insert(*k);
    }
    let mut res = Vec::new();
    let mut next = 0i64;
    for (loc, ty) in vars {
        if let Some(l) = loc {
            res.push(*l);
            continue;
        }
        let n = count(ty);
        if n > SET_MAX || used.len() as i64 + n > SET_MAX {
            return Err(too_big());
        }
        while (0..n).any(|i| used.contains(&next.wrapping_add(i))) {
            next += 1;
        }
        res.push(next);
        for i in 0..n {
            used.insert(next + i);
        }
        next += n;
    }
    Ok(res)
}

/// `allocate` with the default `count` = `location_count`.
pub fn allocate_default(vars: &[(Option<i64>, &GType)], fixed: &[i64]) -> Result<Vec<i64>, LinkError> {
    allocate(vars, fixed, &location_count)
}

/// GL uniform components of a (non-opaque) type: doubles count twice (GL 4.6 section 7.6). (stage-module.ts)
pub fn gl_components(t: &GType) -> i64 {
    match t {
        GType::Array(of, n) => (*n).max(0) * gl_components(of),
        GType::Struct(st) => st.fields.iter().map(|f| gl_components(&f.ty)).sum(),
        GType::Scalar(s) => if is64_kind(Some(*s)) { 2 } else { 1 },
        GType::Vector(s, n) => if is64_kind(Some(*s)) { 2 * *n as i64 } else { *n as i64 },
        // (TS: `'s' in t && is64Kind(t.s)`: matrices have no `s` field, so dmats are not doubled.)
        GType::Matrix(m) => (m.c * m.r) as i64,
        _ => 0,
    }
}
