//! 8/16-bit integers and 16-bit floats (Int8, Int16, Float16). WGSL has no such scalars the emulator can rely on (the
//! `shader-f16` feature is optional), so a narrow integer is kept as the `i32` / `u32` holding its sign- or
//! zero-extended value, and a half float as the `f32` that is exactly equal to it. Every instruction that defines a
//! narrow value normalizes its result (wraps the integer to its width, rounds the float to half precision), so the
//! 32-bit arithmetic underneath behaves like the narrow one.
use crate::types::ScalarKind;

use super::base::SpirvFrontend;
use super::ir::*;

/// OpTypeFloat's FPEncoding of Float8E4M3EXT and Float8E5M2EXT (BFloat16KHR is 0).
pub(crate) const FP_E4M3: u32 = 4214;
pub(crate) const FP_E5M2: u32 = 4215;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Narrow {
    /// An 8 or 16-bit integer.
    Int { bits: u32, signed: bool },
    F16,
    /// SPV_KHR_bfloat16: the upper half of an `f32`.
    Bf16,
    /// SPV_EXT_float8: E4M3 (no infinities, the all-ones pattern is NaN, largest finite 448) and E5M2 (a half's upper byte).
    E4m3,
    E5m2,
}

impl Narrow {
    /// The width in bits of a float format (`None` for an integer).
    pub(crate) fn float_bits(self) -> Option<u32> {
        match self {
            Narrow::F16 | Narrow::Bf16 => Some(16),
            Narrow::E4m3 | Narrow::E5m2 => Some(8),
            Narrow::Int { .. } => None,
        }
    }

    /// The prefix of the rounding helpers (`<prefix>`, `<prefix>v2` .. `<prefix>v4`) of a float format.
    pub(crate) fn round_prefix(self) -> &'static str {
        match self {
            Narrow::F16 => "spvF16",
            Narrow::Bf16 => "spvBF16",
            Narrow::E4m3 => "spvE4M3",
            Narrow::E5m2 => "spvE5M2",
            Narrow::Int { .. } => "",
        }
    }
}

/// The `f32` of the nearest half float (round to nearest even; overflow gives infinity). Integer arithmetic on the
/// bits: `pack2x16float` rounds as the adapter pleases. The range of the half denormals (the multiples of 2^-24 below 2^-14)
/// is rounded in floating point, `round` (to nearest even) of the scaled value, whose argument is cut at 2^-14 so that no
/// infinity or NaN flows into it (the compiler of one adapter dropped the whole shader where one did). A single multiplication
/// by a power of two is exact, and the scaled value is below 1024.
/// Written without a branch (every path is computed and the right one selected): a vector of a thousand components calls the
/// helpers thousands of times in one function, and a compiler that inlines each copy with its eight paths took minutes to build
/// it (NVIDIA's, for the cooperative vector tests at 1024 components); straight-line code builds in seconds.
pub const F16_ROUND: &str = "fn spvF16(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  let s = b & 0x80000000u;
  let a = b & 0x7fffffffu;
  let rs = round(bitcast<f32>(min(a, 0x38800000u)) * 16777216.0) * 5.9604644775390625e-8;
  var r = bitcast<f32>(s | ((a + 0xfffu + ((a >> 13u) & 1u)) & 0xffffe000u));
  r = select(r, select(rs, -rs, s != 0u), a < 0x38800000u);
  r = select(r, bitcast<f32>(s | 0x7f800000u), a >= 0x477ff000u);
  return select(r, x, a >= 0x7f800000u);
}";

/// `a * b + c` of narrow floats rounded to odd in an `f32`: the product of two narrow floats is exact, and a sum that is
/// not gets its last bit set, so that the rounding to the narrow format that follows is the only one (an `f32` has more
/// than two bits to spare over every narrow format). The sum is made on the bits of the operands, with the shifted-out
/// bits kept as one sticky bit: an error-free transformation in floating point (TwoSum) is not safe where the compiler
/// is free to reassociate.
const FMA_ODD: &str = "fn spvFmaOdd(a: f32, b: f32, c: f32) -> f32 {
  let p = a * b;
  let pb = bitcast<u32>(p);
  let cb = bitcast<u32>(c);
  if (((pb >> 23u) & 0xffu) == 0xffu || ((cb >> 23u) & 0xffu) == 0xffu || (pb & 0x7fffffffu) == 0u || (cb & 0x7fffffffu) == 0u) {
    return p + c;
  }
  var pe = i32((pb >> 23u) & 0xffu);
  var pm = pb & 0x7fffffu;
  if (pe == 0) {
    let z = countLeadingZeros(pm) - 8u;
    pm = pm << z;
    pe = -126 - i32(z);
  } else {
    pm = pm | 0x800000u;
    pe = pe - 127;
  }
  var ce = i32((cb >> 23u) & 0xffu);
  var cm = cb & 0x7fffffu;
  if (ce == 0) {
    let z = countLeadingZeros(cm) - 8u;
    cm = cm << z;
    ce = -126 - i32(z);
  } else {
    cm = cm | 0x800000u;
    ce = ce - 127;
  }
  let ps = (pb >> 31u) != 0u;
  let cs = (cb >> 31u) != 0u;
  let swap = ce > pe || (ce == pe && cm > pm);
  let xm = select(pm, cm, swap);
  let xe = select(pe, ce, swap);
  let xs = select(ps, cs, swap);
  let ym = select(cm, pm, swap);
  let ye = select(ce, pe, swap);
  let ys = select(cs, ps, swap);
  let d = u32(xe - ye);
  let x = xm << 5u;
  let y0 = ym << 5u;
  var y = 0u;
  var sticky = true;
  if (d < 32u) {
    y = y0 >> d;
    sticky = (y0 & ((1u << d) - 1u)) != 0u;
  }
  var sum = x + y;
  if (xs != ys) {
    sum = x - y;
    if (sticky) { sum = sum - 1u; }
  }
  if (sum == 0u) { return 0.0; }
  let q = 31u - countLeadingZeros(sum);
  var lost = sticky;
  var m = sum << (23u - min(q, 23u));
  if (q > 23u) {
    let sh = q - 23u;
    lost = lost || (sum & ((1u << sh) - 1u)) != 0u;
    m = sum >> sh;
  }
  if (lost) { m = m | 1u; }
  let e = xe - 28 + i32(q);
  let sign = select(0u, 0x80000000u, xs);
  if (e > 127) { return bitcast<f32>(sign | 0x7f800000u); }
  if (e < -126) {
    let k = u32(-126 - e);
    if (k >= 32u) { return bitcast<f32>(sign | 1u); }
    let t = (m >> k) | select(0u, 1u, (m & ((1u << k) - 1u)) != 0u);
    return bitcast<f32>(sign | t);
  }
  return bitcast<f32>(sign | (u32(e + 127) << 23u) | (m & 0x7fffffu));
}";

/// The `f32` of the nearest bfloat16 (round to nearest even; overflow gives infinity; a NaN is the quiet NaN of its sign, as a
/// payload that is only in the low 16 bits would be cut off and leave an infinity).
const BF16_ROUND: &str = "fn spvBF16(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  let r = bitcast<f32>((b + 0x7fffu + ((b >> 16u) & 1u)) & 0xffff0000u);
  return select(r, bitcast<f32>((b | 0x400000u) & 0xffff0000u), (b & 0x7fffffffu) > 0x7f800000u);
}";

/// The `f32` of the nearest E5M2 value (round to nearest even; overflow gives infinity), and the same saturating to the
/// largest finite value (SaturatedToLargestFloat8NormalConversionEXT).
const E5M2_ROUND: &str = "fn spvE5M2(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  let s = b & 0x80000000u;
  let a = b & 0x7fffffffu;
  let rs = round(abs(x) * 65536.0) * 1.52587890625e-5;
  var r = bitcast<f32>(s | ((a + 0xfffffu + ((a >> 21u) & 1u)) & 0xffe00000u));
  r = select(r, select(rs, -rs, s != 0u), a < 0x38800000u);
  r = select(r, bitcast<f32>(s | 0x7f800000u), a >= 0x47700000u);
  return select(r, bitcast<f32>(s | 0x7fc00000u), a > 0x7f800000u);
}
fn spvE5M2s(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  let s = b & 0x80000000u;
  let a = b & 0x7fffffffu;
  let r = select(spvE5M2(x), bitcast<f32>(s | 0x47600000u), a >= 0x47600000u);
  return select(r, bitcast<f32>(s | 0x7fc00000u), a > 0x7f800000u);
}";

/// The same for E4M3 (the finite range ends at 448; there is no infinity, so an overflow is NaN unless saturating).
const E4M3_ROUND: &str = "fn spvE4M3(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  let s = b & 0x80000000u;
  let a = b & 0x7fffffffu;
  let rs = round(abs(x) * 512.0) * 0.001953125;
  var r = bitcast<f32>(s | ((a + 0x7ffffu + ((a >> 20u) & 1u)) & 0xfff00000u));
  r = select(r, select(rs, -rs, s != 0u), a < 0x3c800000u);
  r = select(r, bitcast<f32>(s | 0x7fc00000u), a >= 0x43e80000u);
  return select(r, bitcast<f32>(s | 0x7fc00000u), a > 0x7f800000u);
}
fn spvE4M3s(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  let s = b & 0x80000000u;
  let a = b & 0x7fffffffu;
  let r = select(spvE4M3(x), bitcast<f32>(s | 0x43e00000u), a >= 0x43e00000u);
  return select(r, bitcast<f32>(s | 0x7fc00000u), a > 0x7f800000u);
}
fn spvE4M3Enc(x: f32) -> u32 {
  let b = bitcast<u32>(x);
  let s = (b >> 24u) & 0x80u;
  let a = b & 0x7fffffffu;
  var r = s | (((a >> 23u) - 120u) << 3u) | ((a >> 20u) & 7u);
  r = select(r, s | u32(round(abs(x) * 512.0)), a < 0x3c800000u);
  return select(r, s | 0x7fu, a > 0x7f800000u || a >= 0x43f00000u);
}
fn spvE4M3Dec(v: u32) -> f32 {
  let e = (v >> 3u) & 15u;
  let m = v & 7u;
  let s = (v & 0x80u) << 24u;
  let rs = f32(m) * 0.001953125;
  let r = select(bitcast<f32>(s | ((e + 120u) << 23u) | (m << 20u)), select(rs, -rs, s != 0u), e == 0u);
  return select(r, bitcast<f32>(s | 0x7fc00000u), e == 15u && m == 7u);
}";

/// The bits of a half float and back, with the sign, the payload and the quiet bit of a NaN kept (`pack2x16float` and
/// `unpack2x16float` make the adapter's own NaN, and a memory copy of a signaling NaN must not quiet it). The mantissa of
/// the half is the top ten bits of the single's; a single NaN whose payload lies below them keeps a non-zero mantissa.
pub(crate) const F16_BITS: &str = "fn spvF16Enc(x: f32) -> u32 {
  let b = bitcast<u32>(x);
  let s = (b >> 16u) & 0x8000u;
  let a = b & 0x7fffffffu;
  let nm = (b >> 13u) & 0x3ffu;
  let m = (a & 0x7fffffu) | 0x800000u;
  let sh = 126u - (a >> 23u);
  let q = m >> sh;
  let rem = m & ((1u << sh) - 1u);
  let hf = 1u << (sh - 1u);
  var r = s | (((a + 0xfffu + ((a >> 13u) & 1u)) >> 13u) - 0x1c000u);
  r = select(r, s | (q + select(0u, 1u, rem > hf || (rem == hf && (q & 1u) == 1u))), a < 0x38800000u);
  r = select(r, s, a <= 0x33000000u);
  r = select(r, s | 0x7c00u, a >= 0x477ff000u);
  return select(r, s | 0x7c00u | select(nm, 0x200u, nm == 0u), a > 0x7f800000u);
}
fn spvF16Dec(h: u32) -> f32 {
  let e = (h >> 10u) & 0x1fu;
  let m = h & 0x3ffu;
  let s = (h & 0x8000u) << 16u;
  let rs = f32(m) * 5.9604644775390625e-8;
  let r = select(bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u)), select(rs, -rs, s != 0u), e == 0u);
  return select(r, bitcast<f32>(s | 0x7f800000u | (m << 13u)), e == 31u);
}";

/// Two and four halves held in a word and in two words (the first half in the low bits of the first word), and back: the
/// operands of the atomics on `f16vec2` and `f16vec4` (`SPV_NV_shader_atomic_fp16_vector`). Needs [`F16_BITS`].
pub(crate) const F16_VEC_BITS: &str = "fn spvF16x2Dec(b: u32) -> vec2<f32> {
  return vec2<f32>(spvF16Dec(b & 0xffffu), spvF16Dec(b >> 16u));
}
fn spvF16x2Enc(v: vec2<f32>) -> u32 {
  return spvF16Enc(v.x) | (spvF16Enc(v.y) << 16u);
}
fn spvF16x4Dec(b: vec2<u32>) -> vec4<f32> {
  return vec4<f32>(spvF16x2Dec(b.x), spvF16x2Dec(b.y));
}
fn spvF16x4Enc(v: vec4<f32>) -> vec2<u32> {
  return vec2<u32>(spvF16x2Enc(v.xy), spvF16x2Enc(v.zw));
}";

/// A half float rounded to nearest even with a denormal flushed to a zero of its sign (DenormFlushToZero for 16 bits).
const F16_FLUSH: &str = "fn spvF16f(x: f32) -> f32 {
  let r = spvF16(x);
  let b = bitcast<u32>(r);
  return select(r, bitcast<f32>(b & 0x80000000u), (b & 0x7fffffffu) < 0x38800000u);
}";

/// A single float with a denormal flushed to a zero of its sign (DenormFlushToZero for 32 bits).
const F32_FLUSH: &str = "fn spvFtz(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  return select(x, bitcast<f32>(b & 0x80000000u), (b & 0x7f800000u) == 0u);
}";

/// The same rounded toward zero (an overflow gives the largest finite half, not infinity).
const F16_TRUNC: &str = "fn spvF16z(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  let s = b & 0x80000000u;
  let a = b & 0x7fffffffu;
  let m = (a & 0x7fffffu) | 0x800000u;
  let rs = f32(m >> (126u - (a >> 23u))) * 5.9604644775390625e-8;
  var r = bitcast<f32>(s | (a & 0xffffe000u));
  r = select(r, select(rs, -rs, s != 0u), a < 0x38800000u);
  r = select(r, bitcast<f32>(s), a < 0x33800000u);
  r = select(r, bitcast<f32>(s | 0x477fe000u), a >= 0x477fe000u);
  return select(r, x, a >= 0x7f800000u);
}";

/// Whether `code` is one call of the function `name` and nothing else: the parenthesis that closes the call is the last character.
fn is_call_of(code: &str, name: &str) -> bool {
    let Some(rest) = code.trim().strip_prefix(name) else { return false };
    if !rest.starts_with('(') {
        return false;
    }
    let mut depth = 0i32;
    for (i, c) in rest.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return i + 1 == rest.len();
                }
            }
            _ => {}
        }
    }
    false
}

impl SpirvFrontend {
    /// `code` (an `f32` value or vector) converted to half precision rounding toward zero (OpFConvert decorated with
    /// FPRoundingMode RTZ).
    pub(crate) fn f16_toward_zero(&mut self, rt: u32, code: &str) -> String {
        self.ensure_f16_helpers();
        if self.struct_done.insert("spvF16z".into()) {
            self.struct_defs.push(F16_TRUNC.to_string());
            for n in 2..=4 {
                let parts: Vec<String> = (0..n).map(|i| format!("spvF16z(v[{i}])")).collect();
                self.struct_defs.push(format!("fn spvF16zv{n}(v: vec{n}<f32>) -> vec{n}<f32> {{ return vec{n}<f32>({}); }}", parts.join(", ")));
            }
        }
        match self.comp_count(rt) {
            Ok(n) if n > 1 => format!("spvF16zv{n}({code})"),
            _ => format!("spvF16z({code})"),
        }
    }

    /// `code` (an `f32` value or vector) as OpQuantizeToF16 makes it: rounded to half precision, a half denormal flushed to
    /// zero, an infinity and a NaN kept. Not WGSL's `quantizeToF16`, which leaves a value beyond the half range (an infinity
    /// included) to the adapter.
    pub(crate) fn quantize_to_f16(&mut self, rt: u32, code: &str) -> String {
        self.ensure_f16_flush_helpers();
        match self.comp_count(rt) {
            Ok(n) if n > 1 => format!("spvF16fv{n}({code})"),
            _ => format!("spvF16f({code})"),
        }
    }

    /// The narrow scalar a type is made of (the type itself, or the components of a vector or matrix) and the number of
    /// components (columns for a matrix: the second value; 1 for a scalar).
    pub(crate) fn narrow_of(&self, ty: u32) -> Option<(Narrow, i64, i64)> {
        match self.types.get(&ty)? {
            SType::Int { width, signed } if *width == 8 || *width == 16 => Some((Narrow::Int { bits: *width, signed: *signed }, 1, 0)),
            SType::Float { width } if *width == 16 => Some((if self.fenc.get(&ty) == Some(&0) { Narrow::Bf16 } else { Narrow::F16 }, 1, 0)),
            SType::Float { width } if *width == 8 => match self.fenc.get(&ty) {
                Some(&FP_E4M3) => Some((Narrow::E4m3, 1, 0)),
                Some(&FP_E5M2) => Some((Narrow::E5m2, 1, 0)),
                _ => None,
            },
            SType::Vector { comp, n } => self.narrow_of(*comp).map(|(k, _, _)| (k, *n, 0)),
            SType::Matrix { col, n } => self.narrow_of(*col).map(|(k, r, _)| (k, r, *n)),
            _ => None,
        }
    }

    pub(crate) fn narrow_bits(&self, ty: u32) -> Option<u32> {
        match self.narrow_of(ty)? {
            (Narrow::Int { bits, .. }, _, _) => Some(bits),
            _ => None,
        }
    }

    fn ensure_f16_helpers(&mut self) {
        self.ensure_round_helpers(Narrow::F16);
    }

    /// `spvF16f` (see `F16_FLUSH`) and its vector wrappers, pushed once.
    fn ensure_f16_flush_helpers(&mut self) {
        self.ensure_round_helpers(Narrow::F16);
        if !self.struct_done.insert("spvF16f".into()) {
            return;
        }
        self.struct_defs.push(F16_FLUSH.to_string());
        for n in 2..=4 {
            let parts: Vec<String> = (0..n).map(|i| format!("spvF16f(v[{i}])")).collect();
            self.struct_defs.push(format!("fn spvF16fv{n}(v: vec{n}<f32>) -> vec{n}<f32> {{ return vec{n}<f32>({}); }}", parts.join(", ")));
        }
    }

    /// `code`, a value of the type `ty`, with the denormals of a 32-bit float (scalar, vector or matrix) flushed to zero
    /// when the entry point has DenormFlushToZero for 32 bits. The other types come out of `normalize_narrow`.
    pub(crate) fn flush_denormals(&mut self, ty: u32, code: &str) -> String {
        if !self.ftz32 {
            return code.to_string();
        }
        let (n, cols) = match self.t(ty) {
            Ok(SType::Float { width: 32 }) => (1, 0),
            Ok(SType::Vector { n, comp }) if matches!(self.t(comp), Ok(SType::Float { width: 32 })) => (n, 0),
            Ok(SType::Matrix { col, n: cols }) => match self.t(col) {
                Ok(SType::Vector { n, comp }) if matches!(self.t(comp), Ok(SType::Float { width: 32 })) => (n, cols),
                _ => return code.to_string(),
            },
            _ => return code.to_string(),
        };
        if self.struct_done.insert("spvFtz".into()) {
            self.struct_defs.push(F32_FLUSH.to_string());
        }
        if cols > 0 {
            let name = format!("spvFtzm{cols}x{n}");
            if self.struct_done.insert(name.clone()) {
                let parts: Vec<String> = (0..cols).map(|c| (0..n).map(|r| format!("spvFtz(m[{c}][{r}])")).collect::<Vec<_>>().join(", ")).collect();
                let cols_v: Vec<String> = parts.iter().map(|p| format!("vec{n}<f32>({p})")).collect();
                self.struct_defs.push(format!("fn {name}(m: mat{cols}x{n}<f32>) -> mat{cols}x{n}<f32> {{ return mat{cols}x{n}<f32>({}); }}", cols_v.join(", ")));
            }
            return format!("{name}({code})");
        }
        if n == 1 {
            return format!("spvFtz({code})");
        }
        let name = format!("spvFtzv{n}");
        if self.struct_done.insert(name.clone()) {
            let parts: Vec<String> = (0..n).map(|i| format!("spvFtz(v[{i}])")).collect();
            self.struct_defs.push(format!("fn {name}(v: vec{n}<f32>) -> vec{n}<f32> {{ return vec{n}<f32>({}); }}", parts.join(", ")));
        }
        format!("{name}({code})")
    }

    /// The rounding function of a float format and its vector wrappers (pushed once).
    pub(crate) fn ensure_round_helpers(&mut self, kind: Narrow) {
        let name = kind.round_prefix();
        if name.is_empty() || !self.struct_done.insert(name.into()) {
            return;
        }
        match kind {
            Narrow::Bf16 => self.struct_defs.push(BF16_ROUND.to_string()),
            Narrow::E5m2 => self.struct_defs.push(E5M2_ROUND.to_string()),
            Narrow::E4m3 => self.struct_defs.push(E4M3_ROUND.to_string()),
            _ => self.struct_defs.push(F16_ROUND.to_string()),
        }
        for n in 2..=4 {
            let parts: Vec<String> = (0..n).map(|i| format!("{name}(v[{i}])")).collect();
            self.struct_defs.push(format!("fn {name}v{n}(v: vec{n}<f32>) -> vec{n}<f32> {{ return vec{n}<f32>({}); }}", parts.join(", ")));
        }
    }

    /// `fma(a, b, c)` of a narrow float type: one rounding, to the format (see `FMA_ODD`).
    pub(crate) fn narrow_fma(&mut self, rt: u32, a: &str, b: &str, c: &str) -> R<String> {
        if self.struct_done.insert("spvFmaOdd".into()) {
            self.struct_defs.push(FMA_ODD.to_string());
        }
        let n = self.comp_count(rt)?;
        if n == 1 {
            return Ok(format!("spvFmaOdd({a}, {b}, {c})"));
        }
        let f = format!("spvFmaOddv{n}");
        if self.struct_done.insert(f.clone()) {
            let parts: Vec<String> = (0..n).map(|i| format!("spvFmaOdd(a[{i}], b[{i}], c[{i}])")).collect();
            self.struct_defs.push(format!("fn {f}(a: vec{n}<f32>, b: vec{n}<f32>, c: vec{n}<f32>) -> vec{n}<f32> {{ return vec{n}<f32>({}); }}", parts.join(", ")));
        }
        Ok(format!("{f}({a}, {b}, {c})"))
    }

    /// `code` (an `f32` value or vector) converted to float8 saturating to the largest finite value.
    pub(crate) fn float8_saturate(&mut self, rt: u32, code: &str) -> String {
        let name = match self.narrow_of(rt) {
            Some((Narrow::E4m3, _, _)) => "spvE4M3s",
            Some((Narrow::E5m2, _, _)) => "spvE5M2s",
            _ => return code.to_string(),
        };
        match self.comp_count(rt) {
            Ok(n) if n > 1 => {
                let parts: Vec<String> = (0..n).map(|i| format!("{name}(v[{i}])")).collect();
                let f = format!("{name}v{n}");
                if self.struct_done.insert(f.clone()) {
                    self.struct_defs.push(format!("fn {f}(v: vec{n}<f32>) -> vec{n}<f32> {{ return vec{n}<f32>({}); }}", parts.join(", ")));
                }
                format!("{f}({code})")
            }
            _ => format!("{name}({code})"),
        }
    }

    /// The `u32` holding the bits (in the low 8 or 16) of `x`, an `f32` that is exactly a value of the float format.
    pub(crate) fn float_to_bits(kind: Narrow, x: &str) -> String {
        match kind {
            Narrow::Bf16 => format!("(bitcast<u32>({x}) >> 16u)"),
            Narrow::E5m2 => format!("((pack2x16float(vec2<f32>({x}, 0.0)) >> 8u) & 0xffu)"),
            Narrow::E4m3 => format!("spvE4M3Enc({x})"),
            _ => format!("spvF16Enc({x})"),
        }
    }

    /// The `f32` of the float format whose bits are the low 8 or 16 of the `u32` expression `b`.
    pub(crate) fn float_from_bits(kind: Narrow, b: &str) -> String {
        match kind {
            Narrow::Bf16 => format!("bitcast<f32>({b} << 16u)"),
            Narrow::E5m2 => format!("unpack2x16float({b} << 8u).x"),
            Narrow::E4m3 => format!("spvE4M3Dec({b})"),
            _ => format!("spvF16Dec({b})"),
        }
    }

    /// `code` (a value of the narrow type `ty`) wrapped to the width of its type.
    pub(crate) fn normalize_narrow(&mut self, ty: u32, code: &str) -> String {
        let Some((kind, n, cols)) = self.narrow_of(ty) else { return code.to_string() };
        match kind {
            Narrow::Int { bits, signed } => {
                let (u, mask) = (if n > 1 { format!("vec{n}<u32>") } else { "u32".to_string() }, if bits == 16 { "0xffffu" } else { "0xffu" });
                if signed {
                    // (The low bits with the sign bit flipped, less the sign bit: no shift, which WebGPU refuses of a constant that
                    // changes sign or loses bits, and no sum past the range.)
                    let i = if n > 1 { format!("vec{n}<i32>") } else { "i32".to_string() };
                    let (low, sign) = if bits == 16 { ("0xffffi", "0x8000i") } else { ("0xffi", "0x80i") };
                    format!("(((({code}) & {i}({low})) ^ {i}({sign})) - {i}({sign}))")
                } else {
                    format!("(({code}) & {u}({mask}))")
                }
            }
            fk => {
                self.ensure_round_helpers(fk);
                let mut p = fk.round_prefix();
                if fk == Narrow::F16 && self.ftz16 {
                    self.ensure_f16_flush_helpers();
                    p = "spvF16f";
                }
                if cols > 0 {
                    let name = format!("{p}m{cols}x{n}");
                    if self.struct_done.insert(name.clone()) {
                        let parts: Vec<String> = (0..cols).map(|i| format!("{p}v{n}(m[{i}])")).collect();
                        self.struct_defs.push(format!("fn {name}(m: mat{cols}x{n}<f32>) -> mat{cols}x{n}<f32> {{ return mat{cols}x{n}<f32>({}); }}", parts.join(", ")));
                    }
                    format!("{name}({code})")
                } else if n > 1 {
                    format!("{p}v{n}({code})")
                } else if p == "spvF16" && is_call_of(code, "spvF16Dec") {
                    // A half decoded from its bits is a half already: rounding it again changes nothing. (A cooperative vector of a
                    // thousand components loads each from memory and rounds it, and the copies of the rounding made one adapter's
                    // compiler take half a minute over the function.)
                    code.trim().to_string()
                } else {
                    format!("{p}({code})")
                }
            }
        }
    }

    /// The value of the operand `x` of a narrow integer type, reinterpreted with the signedness `k`: widened the way
    /// that signedness reads the narrow bits (zero extension for unsigned, sign extension for signed).
    pub(crate) fn narrow_reinterpret(&self, code: &str, ty: u32, k: ScalarKind) -> Option<String> {
        let (Narrow::Int { bits, signed }, n, _) = self.narrow_of(ty)? else { return None };
        if (k == ScalarKind::Int) == signed {
            return None;
        }
        let u = if n > 1 { format!("vec{n}<u32>") } else { "u32".to_string() };
        let i = if n > 1 { format!("vec{n}<i32>") } else { "i32".to_string() };
        Some(if k == ScalarKind::Uint {
            format!("(bitcast<{u}>({code}) & {u}({}))", if bits == 16 { "0xffffu" } else { "0xffu" })
        } else {
            let sh = 32 - bits;
            format!("(bitcast<{i}>({code} << {u}({sh}u)) >> {u}({sh}u))")
        })
    }

    /// Reinterpretation of the bits of the narrow value `a` (of type `src`) as the type `rt`, when either is narrow.
    pub(crate) fn narrow_bitcast(&mut self, a: &str, src: u32, rt: u32) -> R<Option<String>> {
        let (sn, rn) = (self.narrow_of(src), self.narrow_of(rt));
        if sn.is_none() && rn.is_none() {
            return Ok(None);
        }
        let fkind = |x: Option<(Narrow, i64, i64)>| x.map(|(k, _, _)| k).filter(|k| k.float_bits().is_some());
        let bits_of = |x: Option<(Narrow, i64, i64)>| match x {
            Some((Narrow::Int { bits, .. }, _, _)) => Some(bits),
            Some((k, _, _)) => k.float_bits(),
            _ => None,
        };
        let comps = |this: &Self, t: u32| this.comp_count(t).unwrap_or(1);
        // Same shape and width (8 or 16 bits): integer <-> integer, half <-> integer.
        if bits_of(sn).is_some() && bits_of(sn) == bits_of(rn) && comps(self, src) == comps(self, rt) {
            let bits = bits_of(sn).unwrap_or(16);
            let (mask, sh) = (if bits == 16 { "0xffffu" } else { "0xffu" }, 32 - bits);
            let n = comps(self, src);
            let to_bits = |x: String| -> String {
                if let Some(k) = fkind(sn) {
                    Self::float_to_bits(k, &x)
                } else {
                    format!("(bitcast<u32>({x}) & {mask})")
                }
            };
            let from_bits = |b: String| -> String {
                if let Some(k) = fkind(rn) {
                    Self::float_from_bits(k, &b)
                } else if matches!(rn, Some((Narrow::Int { signed: true, .. }, _, _))) {
                    format!("(bitcast<i32>({b} << {sh}u) >> {sh}u)")
                } else {
                    b
                }
            };
            if n == 1 {
                return Ok(Some(from_bits(to_bits(a.to_string()))));
            }
            let t = self.tr.fresh("nb");
            self.emit(&format!("let {t} = {a};"));
            let parts: Vec<String> = (0..n).map(|i| from_bits(to_bits(format!("{t}[{i}]")))).collect();
            return Ok(Some(format!("{}({})", self.wt(rt)?, parts.join(", "))));
        }
        // Two 16-bit values <-> one 32-bit word.
        let words = |this: &Self, t: u32| -> bool { matches!(this.types.get(&t), Some(SType::Int { width: 32, .. }) | Some(SType::Float { width: 32 })) };
        if bits_of(sn) == Some(16) && comps(self, src) == 2 && words(self, rt) {
            let t = self.tr.fresh("nb");
            self.emit(&format!("let {t} = {a};"));
            let packed = if let Some(k) = fkind(sn) {
                format!("({} | ({} << 16u))", Self::float_to_bits(k, &format!("{t}.x")), Self::float_to_bits(k, &format!("{t}.y")))
            } else {
                format!("((bitcast<u32>({t}.x) & 0xffffu) | (bitcast<u32>({t}.y) << 16u))")
            };
            return Ok(Some(self.word_to(&packed, rt)));
        }
        if bits_of(rn) == Some(16) && comps(self, rt) == 2 && words(self, src) {
            let u = self.word_from(a, src);
            let t = self.tr.fresh("nb");
            self.emit(&format!("let {t} = {u};"));
            return Ok(Some(if let Some(k) = fkind(rn) {
                format!("vec2<f32>({}, {})", Self::float_from_bits(k, &format!("({t} & 0xffffu)")), Self::float_from_bits(k, &format!("({t} >> 16u)")))
            } else if matches!(rn, Some((Narrow::Int { signed: true, .. }, _, _))) {
                format!("vec2<i32>(bitcast<i32>({t} << 16u) >> 16u, bitcast<i32>({t}) >> 16u)")
            } else {
                format!("vec2<u32>({t} & 0xffffu, {t} >> 16u)")
            }));
        }
        // Four bytes <-> one word.
        if bits_of(sn) == Some(8) && comps(self, src) == 4 && words(self, rt) {
            let t = self.tr.fresh("nb");
            self.emit(&format!("let {t} = {a};"));
            let byte = |c: &str| match fkind(sn) {
                Some(k) => Self::float_to_bits(k, &format!("{t}.{c}")),
                None => format!("(bitcast<u32>({t}.{c}) & 0xffu)"),
            };
            let packed = format!("({} | ({} << 8u) | ({} << 16u) | ({} << 24u))", byte("x"), byte("y"), byte("z"), byte("w"));
            return Ok(Some(self.word_to(&packed, rt)));
        }
        if bits_of(rn) == Some(8) && comps(self, rt) == 4 && words(self, src) {
            let u = self.word_from(a, src);
            let t = self.tr.fresh("nb");
            self.emit(&format!("let {t} = {u};"));
            return Ok(Some(if let Some(k) = fkind(rn) {
                let by = |sh: u32| Self::float_from_bits(k, &format!("(({t} >> {sh}u) & 0xffu)"));
                format!("vec4<f32>({}, {}, {}, {})", by(0), by(8), by(16), by(24))
            } else if matches!(rn, Some((Narrow::Int { signed: true, .. }, _, _))) {
                format!("vec4<i32>(bitcast<i32>({t} << 24u) >> 24u, bitcast<i32>({t} << 16u) >> 24u, bitcast<i32>({t} << 8u) >> 24u, bitcast<i32>({t}) >> 24u)")
            } else {
                format!("vec4<u32>({t} & 0xffu, ({t} >> 8u) & 0xffu, ({t} >> 16u) & 0xffu, {t} >> 24u)")
            }));
        }
        // Two bytes <-> one 16-bit value.
        if bits_of(sn) == Some(8) && comps(self, src) == 2 && bits_of(rn) == Some(16) && comps(self, rt) == 1 {
            let t = self.tr.fresh("nb");
            self.emit(&format!("let {t} = {a};"));
            let byte = |c: &str| match fkind(sn) {
                Some(k) => Self::float_to_bits(k, &format!("{t}.{c}")),
                None => format!("(bitcast<u32>({t}.{c}) & 0xffu)"),
            };
            let packed = format!("({} | ({} << 8u))", byte("x"), byte("y"));
            return Ok(Some(if let Some(k) = fkind(rn) {
                Self::float_from_bits(k, &packed)
            } else if matches!(rn, Some((Narrow::Int { signed: true, .. }, _, _))) {
                format!("(bitcast<i32>({packed} << 16u) >> 16u)")
            } else {
                packed
            }));
        }
        if bits_of(sn) == Some(16) && comps(self, src) == 1 && bits_of(rn) == Some(8) && comps(self, rt) == 2 {
            let t = self.tr.fresh("nb");
            let bits = match fkind(sn) {
                Some(k) => Self::float_to_bits(k, a),
                None => format!("(bitcast<u32>({a}) & 0xffffu)"),
            };
            self.emit(&format!("let {t} = {bits};"));
            return Ok(Some(if let Some(k) = fkind(rn) {
                format!("vec2<f32>({}, {})", Self::float_from_bits(k, &format!("({t} & 0xffu)")), Self::float_from_bits(k, &format!("(({t} >> 8u) & 0xffu)")))
            } else if matches!(rn, Some((Narrow::Int { signed: true, .. }, _, _))) {
                format!("vec2<i32>(bitcast<i32>({t} << 24u) >> 24u, bitcast<i32>({t} << 16u) >> 24u)")
            } else {
                format!("vec2<u32>({t} & 0xffu, ({t} >> 8u) & 0xffu)")
            }));
        }
        fail("unsupported bitcast of a 8/16-bit value")
    }

    /// The bits of `a`, a 4-vector of 16-bit values (type `src`), as the `vec2<u32>` of a 64-bit value (OpBitcast to a 64-bit
    /// scalar: component 0 in the low half of word 0). None when `src` is not such a vector.
    pub(crate) fn narrow4x16_to_pair(&mut self, a: &str, src: u32, pre: &mut Vec<String>) -> Option<String> {
        let (k, 4, 0) = self.narrow_of(src)? else { return None };
        let fk = k.float_bits().map(|_| k);
        if !matches!(k, Narrow::Int { bits: 16, .. }) && k.float_bits() != Some(16) {
            return None;
        }
        let t = self.tr.fresh("nb");
        pre.push(format!("let {t} = {a};"));
        let h = |c: &str| match fk {
            Some(k) => Self::float_to_bits(k, &format!("{t}.{c}")),
            None => format!("(bitcast<u32>({t}.{c}) & 0xffffu)"),
        };
        Some(format!("vec2<u32>({} | ({} << 16u), {} | ({} << 16u))", h("x"), h("y"), h("z"), h("w")))
    }

    /// `pair`, the `vec2<u32>` bits of a 64-bit value, as a 4-vector of 16-bit values of type `rt`. None when `rt` is not such a
    /// vector.
    pub(crate) fn pair_to_narrow4x16(&mut self, pair: &str, rt: u32, pre: &mut Vec<String>) -> Option<String> {
        let (k, 4, 0) = self.narrow_of(rt)? else { return None };
        if !matches!(k, Narrow::Int { bits: 16, .. }) && k.float_bits() != Some(16) {
            return None;
        }
        let t = self.tr.fresh("nb");
        pre.push(format!("let {t} = {pair};"));
        let halves = [format!("({t}.x & 0xffffu)"), format!("({t}.x >> 16u)"), format!("({t}.y & 0xffffu)"), format!("({t}.y >> 16u)")];
        Some(match k {
            Narrow::Int { signed: true, .. } => {
                let p: Vec<String> = halves.iter().map(|b| format!("(bitcast<i32>({b} << 16u) >> 16u)")).collect();
                format!("vec4<i32>({})", p.join(", "))
            }
            Narrow::Int { .. } => format!("vec4<u32>({})", halves.join(", ")),
            k => {
                let p: Vec<String> = halves.iter().map(|b| Self::float_from_bits(k, b)).collect();
                format!("vec4<f32>({})", p.join(", "))
            }
        })
    }

    /// The `u32` bits `packed` as a value of the 32-bit scalar type `rt`.
    fn word_to(&self, packed: &str, rt: u32) -> String {
        match self.scalar_kind_of(rt) {
            Some(ScalarKind::Int) => format!("bitcast<i32>({packed})"),
            Some(ScalarKind::Float) => format!("bitcast<f32>({packed})"),
            _ => packed.to_string(),
        }
    }

    /// The `u32` bits of `a`, a value of the 32-bit scalar type `src`.
    fn word_from(&self, a: &str, src: u32) -> String {
        match self.scalar_kind_of(src) {
            Some(ScalarKind::Uint) => a.to_string(),
            _ => format!("bitcast<u32>({a})"),
        }
    }
}
