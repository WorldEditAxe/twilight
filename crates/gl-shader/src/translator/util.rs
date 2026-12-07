//! Translator utilities: WGSL literals, swizzles, interface location counting, opaque WGSL types, constant code.
//! Ports `src/glsl/translator/util.ts`.
use crate::consteval::{convert_scalar, num, ConstScalar, ConstVal};
use crate::error::{CompileError, Result};
use crate::fp64::dconst;
use crate::int64::lconst;
use crate::jsnum;
use crate::types::{
    builtin_type, is64_kind, scalar_kind, type_equals, type_name, GType, SampledKind, SamplerDim, SamplerType, ScalarKind,
};

use super::symbols::{EV, SWIZZLE_SETS};

/// An array, or a structure with an array member (at any depth).
pub fn has_array_type(t: &GType) -> bool {
    match t {
        GType::Array(..) => true,
        GType::Struct(s) => s.fields.iter().any(|f| has_array_type(&f.ty)),
        _ => false,
    }
}

pub fn builtin_type_or_null(name: &str) -> Option<GType> {
    builtin_type(name)
}

pub fn indent(l: &str) -> String {
    l.split('\n').map(|x| if x.is_empty() { String::new() } else { format!("  {x}") }).collect::<Vec<_>>().join("\n")
}

/// Replaces every character outside `[A-Za-z0-9_]` with `_`, drops the leading underscores and collapses underscore runs.
pub fn sanitize(s: &str) -> String {
    let mut c = String::with_capacity(s.len());
    for ch in s.chars() {
        let ch = if ch.is_ascii_alphanumeric() || ch == '_' { ch } else { '_' };
        if ch == '_' && (c.is_empty() || c.ends_with('_')) {
            continue;
        }
        c.push(ch);
    }
    if c.is_empty() { "v".to_string() } else { c }
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// `^[A-Za-z_][A-Za-z0-9_.]*$`.
fn is_plain_path(code: &str) -> bool {
    let b = code.as_bytes();
    !b.is_empty() && is_ident_start(b[0]) && b[1..].iter().all(|&c| is_ident_char(c) || c == b'.')
}

/// `^\(.*\)$` with the JS `.` (no line terminators between the parentheses).
fn is_paren_wrapped(code: &str) -> bool {
    code.len() >= 2 && code.starts_with('(') && code.ends_with(')') && !code[1..code.len() - 1].contains(['\n', '\r', '\u{2028}', '\u{2029}'])
}

/// `^[A-Za-z_][A-Za-z0-9_]*(\[[^\]]*\]|\.[A-Za-z_][A-Za-z0-9_]*)*$`: a name followed by index and member accesses.
fn is_access_path(code: &str) -> bool {
    let b = code.as_bytes();
    if b.is_empty() || !is_ident_start(b[0]) {
        return false;
    }
    let mut i = 1;
    loop {
        while i < b.len() && is_ident_char(b[i]) {
            i += 1;
        }
        match b.get(i) {
            None => return true,
            Some(b'[') => match b[i + 1..].iter().position(|&c| c == b']') {
                Some(close) => i += close + 2,
                None => return false,
            },
            Some(b'.') if b.get(i + 1).is_some_and(|&c| is_ident_start(c)) => i += 2,
            _ => return false,
        }
    }
}

/// `^-?[0-9][A-Za-z0-9_.]*$`.
fn is_number_like(code: &str) -> bool {
    let b = code.strip_prefix('-').unwrap_or(code).as_bytes();
    !b.is_empty() && b[0].is_ascii_digit() && b[1..].iter().all(|&c| is_ident_char(c) || c == b'.')
}

/// `^[A-Za-z_][A-Za-z0-9_<>, ]*\(.*\)$` with the JS `.`: a call or constructor.
fn is_call_like(code: &str) -> bool {
    let b = code.as_bytes();
    if b.is_empty() || !is_ident_start(b[0]) {
        return false;
    }
    let mut i = 1;
    while i < b.len() && (is_ident_char(b[i]) || matches!(b[i], b'<' | b'>' | b',' | b' ')) {
        i += 1;
    }
    i < b.len() && b[i] == b'(' && code.ends_with(')') && i + 1 < b.len() && !code[i + 1..b.len() - 1].contains(['\n', '\r', '\u{2028}', '\u{2029}'])
}

pub fn parenthesize(code: &str) -> String {
    if is_plain_path(code) {
        return code.to_string();
    }
    // `^\(.*\)$` matched: first and last bytes are ASCII parentheses.
    if is_paren_wrapped(code) && balanced(&code[1..code.len() - 1]) {
        return code.to_string();
    }
    if is_access_path(code) {
        return code.to_string();
    }
    if is_number_like(code) {
        return if code.starts_with('-') { format!("({code})") } else { code.to_string() };
    }
    if is_call_like(code) {
        // `indexOf('(')` is an ASCII byte; the last byte is `)`.
        if let Some(i) = code.find('(') {
            if balanced(&code[i + 1..code.len() - 1]) {
                return code.to_string();
            }
        }
    }
    format!("({code})")
}

fn balanced(s: &str) -> bool {
    let mut d = 0i64;
    for c in s.chars() {
        if c == '(' {
            d += 1;
        } else if c == ')' {
            d -= 1;
            if d < 0 {
                return false;
            }
        }
    }
    d == 0
}

/// `s` is `Uint` for `'uint'`, anything else is `'int'`.
pub fn int_literal(v: f64, s: ScalarKind) -> String {
    if s == ScalarKind::Uint {
        return format!("{}u", jsnum::to_uint32(v));
    }
    let v = jsnum::to_int32(v) as i64;
    if v == -2147483648 {
        return "i32(-2147483648)".to_string();
    }
    if v < 0 {
        format!("({v}i)")
    } else {
        format!("{v}i")
    }
}

/// WGSL has no infinity literal and rejects overflowing constants: infinities are read from a private
/// variable (`INF_VAR`, declared by the translator when used) so they are runtime values.
pub const INF_VAR: &str = "_w_infbits";

/// WGSL literal of a half float value (infinities and NaN through f32 conversions).
pub fn half_literal(v: f64) -> String {
    // Infinities and NaN are runtime values (WGSL constant expressions cannot hold them), see float_literal.
    if !v.is_finite() {
        return format!("f16({})", float_literal(v));
    }
    if v == 0.0 && v.is_sign_negative() {
        return "-0.0h".to_string();
    }
    format!("{}h", jsnum::fmt(v))
}

fn inf_code() -> String {
    format!("bitcast<f32>({INF_VAR})")
}

pub fn float_literal(v: f64) -> String {
    if v.is_nan() {
        return format!("bitcast<f32>({INF_VAR} | 0x400000u)");
    }
    let f = jsnum::fround(v);
    // Negative infinity from its bits too (a negated runtime infinity reached sign() as 0 on NVIDIA). The sign bit is
    // flipped, not set: with every bit known (infbits | sign) NVIDIA folds the value as a constant -inf, and
    // `-inf + u` then came out finite (WebGL conformance2/glsl3/float-parsing).
    if !f.is_finite() {
        return if f > 0.0 { inf_code() } else { format!("bitcast<f32>({INF_VAR} ^ 0x80000000u)") };
    }
    let mut s = jsnum::fmt(f);
    if f.abs() != 0.0 && f.abs() < 1e-30 {
        // `f.toExponential()` (as many digits as necessary; the exponent is negative here).
        s = format!("{f:e}");
    }
    if !s.contains('.') && !s.contains('e') {
        s.push_str(".0");
    }
    if s.starts_with('-') {
        return format!("({s}f)");
    }
    s + "f"
}

/// Component indices of a swizzle `name` on a vector of `n` components, or None.
pub fn parse_swizzle(name: &str, n: usize) -> Option<Vec<usize>> {
    let len = name.chars().count();
    if !(1..=4).contains(&len) {
        return None;
    }
    for set in SWIZZLE_SETS {
        let mut idx = Vec::new();
        let mut ok = true;
        for c in name.chars() {
            match set.find(c) {
                Some(i) if i < n => idx.push(i),
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            return Some(idx);
        }
    }
    None
}

pub fn component_suffix(t: &GType, i: usize) -> String {
    match t {
        GType::Vector(s, _) if is64_kind(Some(*s)) => format!("[{i}]"),
        GType::Vector(..) => format!(".{}", ['x', 'y', 'z', 'w'].get(i).copied().map(String::from).unwrap_or_else(|| "undefined".into())),
        _ => String::new(),
    }
}

pub fn vec_of(t: &GType, s: ScalarKind) -> GType {
    match t {
        GType::Vector(_, n) => GType::Vector(s, *n),
        _ => GType::Scalar(s),
    }
}

pub fn leaf_scalar(t: &GType) -> Option<ScalarKind> {
    match t {
        GType::Array(of, _) => leaf_scalar(of),
        GType::Struct(st) => {
            for f in &st.fields {
                if leaf_scalar(&f.ty) == Some(ScalarKind::Bool) {
                    return Some(ScalarKind::Bool);
                }
            }
            Some(ScalarKind::Float)
        }
        _ => scalar_kind(t),
    }
}

/// `locationLeaves` element.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocationLeaf {
    pub acc: String,
    pub loc: i64,
    pub comp: i64,
    pub n: i64,
}

/// Location leaves of an interface value (ARB_enhanced_layouts grouping): each scalar / vector (matrix column)
/// with its location offset, first component and component count. Doubles are leaves of their own (two
/// components, vec2<u32> bits; two per location).
pub fn location_leaves(t: &GType, acc: &str) -> Vec<LocationLeaf> {
    fn vec_leaves(out: &mut Vec<LocationLeaf>, s: Option<ScalarKind>, n: i64, a: &str, loc: i64) -> i64 {
        if !is64_kind(s) {
            out.push(LocationLeaf { acc: a.to_string(), loc, comp: 0, n });
            return loc + 1;
        }
        for i in 0..n {
            out.push(LocationLeaf {
                acc: if n == 1 { a.to_string() } else { format!("{a}[{i}]") },
                loc: loc + (i >> 1),
                comp: (i & 1) * 2,
                n: 2,
            });
        }
        loc + if n > 2 { 2 } else { 1 }
    }
    fn rec(out: &mut Vec<LocationLeaf>, t: &GType, a: &str, mut loc: i64) -> i64 {
        match t {
            GType::Array(of, n) => {
                for i in 0..*n {
                    loc = rec(out, of, &format!("{a}[{i}]"), loc);
                }
                loc
            }
            GType::Matrix(m) => {
                for i in 0..m.c {
                    let s = if m.d { ScalarKind::Double } else { ScalarKind::Float };
                    loc = vec_leaves(out, Some(s), m.r as i64, &format!("{a}[{i}]"), loc);
                }
                loc
            }
            _ => {
                let n = if let GType::Vector(_, n) = t { *n as i64 } else { 1 };
                vec_leaves(out, scalar_kind(t), n, a, loc)
            }
        }
    }
    let mut out = Vec::new();
    rec(&mut out, t, acc, 0);
    out
}

pub fn array_leaf(t: &GType) -> GType {
    let mut t = t;
    while let GType::Array(of, _) = t {
        t = of;
    }
    t.clone()
}

/// Resources (handles, blocks) one declaration may create: they are expanded one by one, so a hostile
/// `sampler2D s[2147483647]` would exhaust memory (the TS runs out of heap on these); GL's real limits are
/// orders of magnitude below (and linking is quadratic in the element count).
pub const MAX_RESOURCE_ELEMENTS: i64 = 1 << 12;

pub fn array_element_count(t: &GType) -> i64 {
    let mut n = 1i64;
    let mut t = t;
    while let GType::Array(of, len) = t {
        n = n.saturating_mul((*len).max(0));
        t = of;
    }
    n
}

/// Locations consumed by a vertex shader input (generic attributes): one per scalar/vector, one per matrix
/// column; unlike other interfaces, dvec3/dvec4 inputs use a single location (GLSL 4.60 §4.4.1).
pub fn attrib_location_count(t: &GType) -> i64 {
    match t {
        GType::Matrix(m) => m.c as i64,
        GType::Array(of, n) => (*n).max(0) * attrib_location_count(of),
        _ => 1,
    }
}

pub fn location_count(t: &GType) -> i64 {
    match t {
        GType::Matrix(m) => {
            if m.d && m.r > 2 {
                2 * m.c as i64
            } else {
                m.c as i64
            }
        }
        GType::Vector(s, n) => {
            if is64_kind(Some(*s)) && *n > 2 {
                2
            } else {
                1
            }
        }
        GType::Array(of, n) => (*n).max(0) * location_count(of),
        GType::Struct(st) => st.fields.iter().map(|f| location_count(&f.ty)).sum(),
        _ => 1,
    }
}

// -- textures ------------------------------------------------------------------------

pub fn texture_wgsl_type(t: &SamplerType) -> Result<String> {
    let st = match t.s {
        SampledKind::Int => "i32",
        SampledKind::Uint => "u32",
        SampledKind::Float => "f32",
    };
    if t.shadow {
        return match t.dim {
            SamplerDim::D1 | SamplerDim::D2 | SamplerDim::Rect => {
                Ok(if t.arrayed { "texture_depth_2d_array" } else { "texture_depth_2d" }.to_string())
            }
            SamplerDim::Cube => Ok(if t.arrayed { "texture_depth_cube_array" } else { "texture_depth_cube" }.to_string()),
            _ => Err(CompileError::internal(format!("unsupported shadow sampler {}", type_name(&GType::Sampler(*t))))),
        };
    }
    if t.ms {
        return Ok(if t.arrayed { format!("texture_multisampled_2d_array<{st}>") } else { format!("texture_multisampled_2d<{st}>") });
    }
    // Integer cube maps cannot be sampled or loaded in WGSL: bound as 2D arrays (faces as layers).
    if t.dim == SamplerDim::Cube && t.s != SampledKind::Float {
        return Ok(format!("texture_2d_array<{st}>"));
    }
    Ok(match t.dim {
        SamplerDim::D1 | SamplerDim::D2 | SamplerDim::Rect | SamplerDim::Buffer => {
            if t.arrayed { format!("texture_2d_array<{st}>") } else { format!("texture_2d<{st}>") }
        }
        SamplerDim::D3 => format!("texture_3d<{st}>"),
        SamplerDim::Cube => {
            if t.arrayed { format!("texture_cube_array<{st}>") } else { format!("texture_cube<{st}>") }
        }
    })
}

pub fn sampler_wgsl_type(t: &SamplerType) -> &'static str {
    if t.shadow { "sampler_comparison" } else { "sampler" }
}

/// GLSL image format qualifier -> GPUTextureFormat.
pub static IMAGE_FORMATS: &[(&str, &str)] = &[
    ("rgba32f", "rgba32float"), ("rgba16f", "rgba16float"), ("rg32f", "rg32float"), ("r32f", "r32float"), ("rgba8", "rgba8unorm"),
    ("rgba8_snorm", "rgba8snorm"), ("rgba32i", "rgba32sint"), ("rgba16i", "rgba16sint"), ("rgba8i", "rgba8sint"), ("rg32i", "rg32sint"),
    ("r32i", "r32sint"), ("rgba32ui", "rgba32uint"), ("rgba16ui", "rgba16uint"), ("rgba8ui", "rgba8uint"), ("rg32ui", "rg32uint"),
    ("r32ui", "r32uint"), ("rg16f", "rg16float"), ("r16f", "r16float"), ("rg8", "rg8unorm"), ("r8", "r8unorm"), ("rg8i", "rg8sint"),
    ("r8i", "r8sint"), ("rg8ui", "rg8uint"), ("r8ui", "r8uint"), ("rg16i", "rg16sint"), ("r16i", "r16sint"), ("rg16ui", "rg16uint"),
    ("r16ui", "r16uint"), ("rgb10_a2", "rgb10a2unorm"), ("rgb10_a2ui", "rgb10a2uint"), ("r11f_g11f_b10f", "rg11b10ufloat"),
    ("rgba16", "rgba16unorm"), ("rg16", "rg16unorm"), ("r16", "r16unorm"), ("rgba16_snorm", "rgba16snorm"), ("rg16_snorm", "rg16snorm"),
    ("r16_snorm", "r16snorm"), ("rg8_snorm", "rg8snorm"), ("r8_snorm", "r8snorm"),
];

/// `IMAGE_FORMATS[name]`.
pub fn image_format(name: &str) -> Option<&'static str> {
    IMAGE_FORMATS.iter().find(|(n, _)| *n == name).map(|(_, v)| *v)
}

// -- constant folding ----------------------------------------------------------------

pub fn convert_const(c: &ConstVal, t: &GType) -> ConstVal {
    match scalar_kind(t) {
        Some(s) => ConstVal { ty: t.clone(), v: c.v.iter().map(|x| convert_scalar(*x, s)).collect() },
        None => ConstVal { ty: t.clone(), v: c.v.clone() },
    }
}

/// JS `String(v)` of a constant scalar.
fn scalar_string(v: &ConstScalar) -> String {
    match v {
        ConstScalar::Num(n) => jsnum::fmt(*n),
        ConstScalar::Bool(b) => b.to_string(),
        ConstScalar::Big(b) => b.to_string(),
    }
}

/// WGSL code of a folded constant; `wgsl_t` is the translator's `wgsl_type`.
pub fn const_code(c: &ConstVal, wgsl_t: &dyn Fn(&GType) -> Result<String>) -> Result<String> {
    let s = scalar_kind(&c.ty).unwrap_or(ScalarKind::Float);
    let lit = |v: &ConstScalar| -> String {
        match s {
            ScalarKind::Bool => scalar_string(v),
            ScalarKind::Float => float_literal(num(Some(v))),
            ScalarKind::Double => dconst(num(Some(v))),
            ScalarKind::Int64 | ScalarKind::Uint64 => lconst(crate::consteval::to_big(Some(v))),
            ScalarKind::Float16 => half_literal(num(Some(v))),
            _ => int_literal(num(Some(v)), s),
        }
    };
    if let GType::Scalar(_) = c.ty {
        return Ok(c.v.first().map(&lit).unwrap_or_else(|| "undefined".to_string()));
    }
    if let GType::Matrix(m) = &c.ty {
        if m.d {
            let r = m.r as usize;
            let mut cols = Vec::new();
            for i in 0..m.c as usize {
                let part: Vec<String> = c.v.iter().skip(i * r).take(r).map(&lit).collect();
                cols.push(format!("array<vec2<u32>, {}>({})", m.r, part.join(", ")));
            }
            return Ok(format!("{}({})", wgsl_t(&c.ty)?, cols.join(", ")));
        }
    }
    Ok(format!("{}({})", wgsl_t(&c.ty)?, c.v.iter().map(&lit).collect::<Vec<_>>().join(", ")))
}

/// Element `i` of a folded vector / matrix / array constant (`el`: the element type), None when out of range.
pub fn index_const(c: &ConstVal, i: i64, el: &GType) -> Option<ConstVal> {
    match &c.ty {
        GType::Vector(..) => {
            let x = usize::try_from(i).ok().and_then(|i| c.v.get(i))?;
            Some(ConstVal { ty: el.clone(), v: vec![*x] })
        }
        GType::Matrix(m) => {
            let r = m.r as usize;
            let start = usize::try_from(i).ok()?.checked_mul(r)?;
            let end = start.checked_add(r)?;
            let v: Vec<ConstScalar> = c.v.get(start.min(c.v.len())..end.min(c.v.len()))?.to_vec();
            Some(ConstVal { ty: el.clone(), v })
        }
        GType::Array(_, n) => {
            // Arrays of scalars / vectors / matrices (/ arrays of them) are flattened.
            let len = c.v.len();
            let d = (*n).max(1) as usize;
            if i < 0 || i >= *n || len % d != 0 {
                return None;
            }
            let per = len / d;
            let start = i as usize * per;
            Some(ConstVal { ty: el.clone(), v: c.v[start..start + per].to_vec() })
        }
        _ => None,
    }
}

pub fn mat_identity(c: usize, r: usize, s: f64) -> Vec<f64> {
    let mut v = Vec::new();
    for i in 0..c {
        for j in 0..r {
            v.push(if i == j { s } else { 0.0 });
        }
    }
    v
}

/// The GL name of the scalar default-block uniform an expression reads (directly or converted).
pub fn uniform_scalar_of(v: &EV) -> Option<String> {
    if let Some(u) = &v.uniform_scalar {
        return Some(u.clone());
    }
    let r = v.root.as_ref()?;
    let r = r.borrow();
    let nat = match &v.rep {
        None => true,
        Some(rep) => matches!(rep, crate::layout::MemRep::Nat(_)),
    };
    if r.storage == super::symbols::Storage::Uniform && matches!(r.ty, GType::Scalar(_)) && v.code == r.code && nat {
        Some(r.name.clone())
    } else {
        None
    }
}

/// An array type, or a structure with an array member at any depth.
pub fn contains_array_type(t: &GType) -> bool {
    has_array_type(t)
}

/// An array type with an implicitly sized dimension at any level.
pub fn has_unsized_dim(t: &GType) -> bool {
    match t {
        GType::Array(of, n) => *n < 0 || has_unsized_dim(of),
        _ => false,
    }
}

/// Array types of the same element type and dimension count whose sized dimensions agree.
pub fn same_array_shape(want: &GType, got: &GType) -> bool {
    match want {
        GType::Array(wof, wn) => match got {
            GType::Array(gof, gn) => (*wn < 0 || wn == gn) && same_array_shape(wof, gof),
            _ => false,
        },
        _ => type_equals(want, got),
    }
}
