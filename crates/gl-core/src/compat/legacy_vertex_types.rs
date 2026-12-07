//! Helpers, types and constants of the compatibility profile vertex specification (port of
//! `src/gl/compat/legacy-vertex-types.ts`): attribute slot layout, array element decoding, value conversions of the
//! conventional attribute commands, the client array view over the vertex array object's slots.

use crate::enums::*;
use crate::types::GLenum;
use crate::vertex::{ff_attrib, VertexArray, S_VERTEX_ARRAY, VAO_ATTRIB_SLOTS};

pub const MAX_TEXTURE_COORDS: usize = 8;
pub const MAX_EVAL_ORDER: i32 = 30;

pub const S_COLOR: usize = ff_attrib::COLOR;
pub const S_COLOR2: usize = ff_attrib::SECONDARY_COLOR;
pub const S_NORMAL: usize = ff_attrib::NORMAL;
pub const S_FOG: usize = ff_attrib::FOG_COORD;
pub const S_TEX: usize = ff_attrib::TEXCOORD0;
pub const S_EDGE: usize = ff_attrib::EDGE_FLAG;
pub const S_INDEX: usize = ff_attrib::COLOR_INDEX;
pub const S_TANGENT: usize = ff_attrib::TANGENT;
pub const S_BINORMAL: usize = ff_attrib::BINORMAL;
pub const S_WEIGHT: usize = ff_attrib::WEIGHT;
pub const S_MATRIX_INDEX: usize = ff_attrib::MATRIX_INDEX;
/// Current value slots: generic attributes, then the conventional ones (TS `CURRENT_SLOTS`).
pub const CURRENT_SLOTS: usize = VAO_ATTRIB_SLOTS;
pub const MAX_GENERIC: usize = crate::vertex::MAX_VERTEX_ATTRIBS;

/// Built-in conventional vertex inputs of legacy GLSL / fixed-function programs, by name (TS `BUILTIN_SLOTS`).
pub fn builtin_slot(name: &str) -> Option<usize> {
    match name {
        "gl_Vertex" => Some(0),
        "gl_Color" => Some(S_COLOR),
        "gl_SecondaryColor" => Some(S_COLOR2),
        "gl_Normal" => Some(S_NORMAL),
        "gl_FogCoord" => Some(S_FOG),
        "gl_WeightARB" => Some(S_WEIGHT),
        "gl_MatrixIndexARB" => Some(S_MATRIX_INDEX),
        _ => {
            // "gl_MultiTexCoord" followed by one digit.
            let d = name.strip_prefix("gl_MultiTexCoord")?;
            let b = d.as_bytes();
            (b.len() == 1 && b[0].is_ascii_digit() && (b[0] - b'0') < MAX_TEXTURE_COORDS as u8).then(|| S_TEX + usize::from(b[0] - b'0'))
        }
    }
}

/// The kind of a value in a vertex column.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Float,
    Sint,
    Uint,
}

/// One column of per-vertex values (4 numbers per vertex), TS `ColData`.
#[derive(Clone, Debug)]
pub struct ColData {
    pub kind: Kind,
    pub data: Vec<f64>,
}

/// Initial current values of the conventional attributes (TS `initialCurrent`).
pub fn initial_current(slot: usize) -> [f64; 4] {
    match slot {
        S_COLOR => [1.0, 1.0, 1.0, 1.0],
        S_NORMAL => [0.0, 0.0, 1.0, 1.0],
        S_EDGE | S_INDEX => [1.0, 0.0, 0.0, 1.0],
        _ => [0.0, 0.0, 0.0, 1.0],
    }
}

/// JS `ToInt32` of a number (wrapping, NaN: 0).
pub fn js_i32(x: f64) -> i32 {
    if !x.is_finite() {
        return 0;
    }
    x.trunc().rem_euclid(4294967296.0) as u32 as i32
}

/// JS `x >>> 0`.
pub fn js_u32(x: f64) -> u32 {
    js_i32(x) as u32
}

// ---------------------------------------------------------------------------------------------------------------------
// Element decoding

pub fn type_bytes(ty: GLenum) -> usize {
    match ty {
        GL_BYTE | GL_UNSIGNED_BYTE => 1,
        GL_SHORT | GL_UNSIGNED_SHORT | GL_HALF_FLOAT => 2,
        GL_DOUBLE => 8,
        _ => 4,
    }
}

pub fn is_packed(ty: GLenum) -> bool {
    ty == GL_INT_2_10_10_10_REV || ty == GL_UNSIGNED_INT_2_10_10_10_REV || ty == GL_UNSIGNED_INT_10F_11F_11F_REV
}

/// Bytes of one array element (`size` may be `GL_BGRA`).
pub fn elem_bytes(size: i32, ty: GLenum) -> usize {
    if is_packed(ty) {
        return 4;
    }
    (if size as u32 == GL_BGRA { 4 } else { size.max(0) as usize }) * type_bytes(ty)
}

pub fn half_to_float(h: u32) -> f64 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = f64::from(h & 0x3ff);
    if e == 0 {
        return s * m * 2f64.powi(-24);
    }
    if e == 31 {
        return if m != 0.0 { f64::NAN } else { s * f64::INFINITY };
    }
    s * (1.0 + m / 1024.0) * 2f64.powi(e - 15)
}

fn ufloat(bits: u32, mbits: u32) -> f64 {
    let e = bits >> mbits;
    let m = bits & ((1 << mbits) - 1);
    if e == 0 {
        return f64::from(m) * 2f64.powi(-14 - mbits as i32);
    }
    if e == 31 {
        return if m != 0 { f64::NAN } else { f64::INFINITY };
    }
    (1.0 + f64::from(m) / f64::from(1u32 << mbits)) * 2f64.powi(e as i32 - 15)
}

fn rd<const N: usize>(b: &[u8], o: usize) -> [u8; N] {
    let mut a = [0u8; N];
    a.copy_from_slice(&b[o..o + N]);
    a
}

/// Decodes one array element at byte `off` into 4 components (missing ones: 0, 0, 0, 1), TS `decodeElement`.
pub fn decode_element(b: &[u8], off: i64, size: i32, ty: GLenum, normalized: bool, integer: bool) -> [f64; 4] {
    let mut out = [0.0, 0.0, 0.0, 1.0];
    if off < 0 || (off as usize).saturating_add(elem_bytes(size, ty)) > b.len() {
        return out;
    }
    let off = off as usize;
    let bgra = size as u32 == GL_BGRA;
    if is_packed(ty) {
        let v = u32::from_le_bytes(rd(b, off));
        if ty == GL_UNSIGNED_INT_10F_11F_11F_REV {
            return [ufloat(v & 0x7ff, 6), ufloat((v >> 11) & 0x7ff, 6), ufloat(v >> 22, 5), 1.0];
        }
        let comps = [v & 0x3ff, (v >> 10) & 0x3ff, (v >> 20) & 0x3ff, v >> 30];
        let n = if bgra { 4 } else { size.clamp(0, 4) as usize };
        for i in 0..n {
            let bits = if i == 3 { 2 } else { 10 };
            let mut c = i64::from(comps[i]);
            let signed = ty == GL_INT_2_10_10_10_REV;
            if signed && c >= 1 << (bits - 1) {
                c -= 1 << bits;
            }
            out[i] = if normalized {
                if signed {
                    (c as f64 / ((1i64 << (bits - 1)) - 1) as f64).max(-1.0)
                } else {
                    c as f64 / ((1i64 << bits) - 1) as f64
                }
            } else {
                c as f64
            };
        }
        if bgra {
            out.swap(0, 2);
        }
        return out;
    }
    let n = if bgra { 4 } else { size.clamp(0, 4) as usize };
    let tb = type_bytes(ty);
    let nn = normalized && !integer;
    for (i, o) in out.iter_mut().enumerate().take(n) {
        let p = off + i * tb;
        let c = match ty {
            GL_BYTE => {
                let c = f64::from(b[p] as i8);
                if nn { (c / 127.0).max(-1.0) } else { c }
            }
            GL_UNSIGNED_BYTE => {
                let c = f64::from(b[p]);
                if nn { c / 255.0 } else { c }
            }
            GL_SHORT => {
                let c = f64::from(i16::from_le_bytes(rd(b, p)));
                if nn { (c / 32767.0).max(-1.0) } else { c }
            }
            GL_UNSIGNED_SHORT => {
                let c = f64::from(u16::from_le_bytes(rd(b, p)));
                if nn { c / 65535.0 } else { c }
            }
            GL_INT => {
                let c = f64::from(i32::from_le_bytes(rd(b, p)));
                if nn { (c / 2147483647.0).max(-1.0) } else { c }
            }
            GL_UNSIGNED_INT => {
                let c = f64::from(u32::from_le_bytes(rd(b, p)));
                if nn { c / 4294967295.0 } else { c }
            }
            GL_HALF_FLOAT => half_to_float(u32::from(u16::from_le_bytes(rd(b, p)))),
            GL_DOUBLE => f64::from_le_bytes(rd(b, p)),
            GL_FIXED => f64::from(i32::from_le_bytes(rd(b, p))) / 65536.0,
            _ => f64::from(f32::from_le_bytes(rd(b, p))),
        };
        *o = c;
    }
    if bgra {
        out.swap(0, 2);
    }
    out
}

/// Normalizing conversion of the integer suffixes of the conventional attribute commands (TS `NORMALIZE`).
pub fn norm(bits: u32, signed: bool, c: f64) -> f64 {
    if signed {
        (c / (2f64.powi(bits as i32 - 1) - 1.0)).max(-1.0)
    } else {
        c / (2f64.powi(bits as i32) - 1.0)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Tables

pub fn is_client_cap(cap: GLenum) -> bool {
    matches!(
        cap,
        GL_VERTEX_ARRAY | GL_NORMAL_ARRAY | GL_COLOR_ARRAY | GL_INDEX_ARRAY | GL_TEXTURE_COORD_ARRAY | GL_EDGE_FLAG_ARRAY | GL_FOG_COORD_ARRAY
            | GL_SECONDARY_COLOR_ARRAY | GL_PRIMITIVE_RESTART_NV | GL_TANGENT_ARRAY_EXT | GL_BINORMAL_ARRAY_EXT
    )
}

pub const MAP1_TARGETS: [GLenum; 11] = [
    GL_MAP1_COLOR_4,
    GL_MAP1_INDEX,
    GL_MAP1_NORMAL,
    GL_MAP1_TEXTURE_COORD_1,
    GL_MAP1_TEXTURE_COORD_2,
    GL_MAP1_TEXTURE_COORD_3,
    GL_MAP1_TEXTURE_COORD_4,
    GL_MAP1_VERTEX_3,
    GL_MAP1_VERTEX_4,
    GL_MAP1_TANGENT_EXT,
    GL_MAP1_BINORMAL_EXT,
];

/// The MAP2 target of a MAP1 target (GL_EXT_coordinate_frame's tangent and binormal targets are not at the core
/// targets' distance: MAP1_TANGENT_EXT and MAP2_TANGENT_EXT are 1 apart).
pub fn map2_target(t1: GLenum) -> GLenum {
    match t1 {
        GL_MAP1_TANGENT_EXT => GL_MAP2_TANGENT_EXT,
        GL_MAP1_BINORMAL_EXT => GL_MAP2_BINORMAL_EXT,
        t => t + (GL_MAP2_COLOR_4 - GL_MAP1_COLOR_4),
    }
}

/// The MAP1 target of a MAP2 target (the target itself for a MAP1 target).
pub fn map1_target(t2: GLenum) -> GLenum {
    match t2 {
        GL_MAP2_TANGENT_EXT => GL_MAP1_TANGENT_EXT,
        GL_MAP2_BINORMAL_EXT => GL_MAP1_BINORMAL_EXT,
        t if (GL_MAP2_COLOR_4..GL_MAP1_TANGENT_EXT).contains(&t) => t - (GL_MAP2_COLOR_4 - GL_MAP1_COLOR_4),
        t => t,
    }
}

pub fn is_map1(t: GLenum) -> bool {
    MAP1_TARGETS.contains(&t)
}

pub fn is_map2(t: GLenum) -> bool {
    // (The core MAP2 targets lie below the tangent and binormal tokens; the MAP1 tangent token is not a MAP2 target.)
    matches!(t, GL_MAP2_TANGENT_EXT | GL_MAP2_BINORMAL_EXT)
        || ((GL_MAP2_COLOR_4..GL_MAP1_TANGENT_EXT).contains(&t) && MAP1_TARGETS.contains(&map1_target(t)))
}

/// `EVAL_CAPS`: the evaluator enables.
pub fn is_eval_cap(cap: GLenum) -> bool {
    cap == GL_AUTO_NORMAL || is_map1(cap) || is_map2(cap)
}

/// Quads, quad strips and polygons.
pub fn is_legacy_mode(mode: GLenum) -> bool {
    matches!(mode, GL_QUADS | GL_QUAD_STRIP | GL_POLYGON)
}

// ---------------------------------------------------------------------------------------------------------------------
// The conventional arrays (state in the vertex array object's slots)

/// A conventional array of a vertex array object (TS `SlotArray` as a value).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LegacyArray {
    pub slot: usize,
    pub enabled: bool,
    pub size: i32,
    pub ty: GLenum,
    /// Stride as specified (0: tightly packed).
    pub stride: i32,
    /// The buffer name bound to `GL_ARRAY_BUFFER` when the pointer was specified (0: none; the pointer is then a
    /// client address).
    pub buffer: u32,
    /// Buffer offset, or the client address.
    pub pointer: usize,
}

impl LegacyArray {
    /// The array of `slot` (`S_COLOR`, ..., `S_TEX + i`, `S_VERTEX_ARRAY`) of `vao`.
    pub fn of(vao: &VertexArray, slot: usize) -> LegacyArray {
        let a = &vao.attribs[slot];
        let b = &vao.bindings[slot];
        LegacyArray {
            slot,
            enabled: a.enabled,
            size: a.size,
            ty: a.ty,
            stride: a.pointer_stride,
            buffer: b.buffer,
            pointer: if b.buffer != 0 { b.offset.max(0) as usize } else { b.client },
        }
    }

    /// Stores a pointer specification (TS `legacyPointer`'s writes).
    pub fn set(vao: &mut VertexArray, slot: usize, size: i32, ty: GLenum, stride: i32, buffer: u32, pointer: usize) {
        let normalized = slot == S_COLOR || slot == S_COLOR2 || slot == S_NORMAL;
        let a = &mut vao.attribs[slot];
        a.size = size;
        a.ty = ty;
        a.pointer_stride = stride;
        let b = &mut vao.bindings[slot];
        b.stride = if stride != 0 { stride } else { elem_bytes(size, ty) as i32 };
        b.buffer = buffer;
        if buffer != 0 {
            b.offset = pointer as i64;
            b.client = 0;
        } else {
            b.client = pointer;
            b.offset = 0;
        }
        let a = &mut vao.attribs[slot];
        a.pointer = pointer;
        a.normalized = normalized;
        a.integer = false;
        a.long = false;
        a.relative_offset = 0;
        a.binding = slot as u32;
        vao.bindings[slot].divisor = 0;
    }
}

/// The slot of the conventional array a client-state capability names (`texture_unit`: the client active texture).
pub fn cap_slot(cap: GLenum, texture_unit: usize) -> Option<usize> {
    Some(match cap {
        GL_VERTEX_ARRAY => S_VERTEX_ARRAY,
        GL_NORMAL_ARRAY => S_NORMAL,
        GL_COLOR_ARRAY => S_COLOR,
        GL_INDEX_ARRAY => S_INDEX,
        GL_TEXTURE_COORD_ARRAY => S_TEX + texture_unit,
        GL_EDGE_FLAG_ARRAY => S_EDGE,
        GL_FOG_COORD_ARRAY => S_FOG,
        GL_SECONDARY_COLOR_ARRAY => S_COLOR2,
        GL_TANGENT_ARRAY_EXT => S_TANGENT,
        GL_BINORMAL_ARRAY_EXT => S_BINORMAL,
        GL_WEIGHT_ARRAY_ARB | GL_VERTEX_WEIGHT_ARRAY_EXT => S_WEIGHT,
        GL_MATRIX_INDEX_ARRAY_ARB => S_MATRIX_INDEX,
        _ => return None,
    })
}

/// Where the elements of one array are and how they are encoded (TS `ArraySpec`).
#[derive(Clone, Copy, Debug)]
pub struct ArraySpec {
    pub buffer: u32,
    pub pointer: usize,
    /// Byte offset added to the pointer (relative offset of a generic attribute).
    pub offset: i64,
    pub stride: i64,
    pub size: i32,
    pub ty: GLenum,
    pub normalized: bool,
}

/// An enabled source of an attribute slot: its spec, integer flag and divisor (TS `slotSource` result).
#[derive(Clone, Copy, Debug)]
pub struct SlotSource {
    pub spec: ArraySpec,
    pub integer: bool,
    pub divisor: u32,
}

/// TS `legacySpec`: colors and normals of integer types are normalized.
pub fn legacy_spec(a: &LegacyArray, slot: usize) -> ArraySpec {
    let normalized = slot == S_COLOR || slot == S_COLOR2 || slot == S_NORMAL;
    ArraySpec {
        buffer: a.buffer,
        pointer: a.pointer,
        offset: 0,
        stride: if a.stride != 0 { i64::from(a.stride) } else { elem_bytes(a.size, a.ty) as i64 },
        size: a.size,
        ty: a.ty,
        normalized,
    }
}

/// The source of an attribute slot in `vao` (`None`: the current value), TS `slotSource`.
pub fn slot_source(vao: &VertexArray, slot: usize) -> Option<SlotSource> {
    if slot < MAX_GENERIC {
        let at = vao.attribs.get(slot)?;
        if at.enabled {
            let bd = vao.bindings.get(at.binding as usize)?;
            return Some(SlotSource {
                spec: ArraySpec {
                    buffer: bd.buffer,
                    pointer: if bd.buffer != 0 { bd.offset.max(0) as usize } else { bd.client },
                    offset: i64::from(at.relative_offset),
                    stride: i64::from(bd.stride),
                    size: at.size,
                    ty: at.ty,
                    normalized: at.normalized,
                },
                integer: at.integer,
                divisor: bd.divisor,
            });
        }
        if slot != 0 {
            return None;
        }
    }
    let arr_slot = match slot {
        0 => S_VERTEX_ARRAY,
        S_COLOR | S_COLOR2 | S_NORMAL | S_FOG | S_EDGE => slot,
        s if (S_TEX..S_TEX + MAX_TEXTURE_COORDS).contains(&s) => s,
        _ => return None,
    };
    let arr = LegacyArray::of(vao, arr_slot);
    if !arr.enabled {
        return None;
    }
    // The binding's stride: a list array's stride 0 is no stride, unlike the stride of an ordinary pointer.
    let spec = ArraySpec { stride: i64::from(vao.bindings[arr_slot].stride), ..legacy_spec(&arr, slot) };
    Some(SlotSource { spec, integer: false, divisor: 0 })
}

/// Whether the type is a signed integer type (TS `signed` of the capture / plan code).
pub fn is_signed_int(ty: GLenum) -> bool {
    matches!(ty, GL_BYTE | GL_SHORT | GL_INT)
}
