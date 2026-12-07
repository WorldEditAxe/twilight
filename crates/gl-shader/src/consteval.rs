//! Constant folding of built-in function calls and of matrix operators (port of `src/glsl/consteval.ts`).
//! (GLSL 4.60 §4.3.3: a constant expression may call any built-in function except the texture lookup, noise,
//! image, atomic, derivative and interpolation functions, when all its arguments are constant expressions.)
//!
//! Values are [`ConstVal`]: scalars, vectors and matrices (column-major, c * r components) of float, double,
//! int, uint or bool. Float results are rounded to single precision, integer results wrap to 32 bits.
//! 64-bit integers (int64_t / uint64_t, GL_ARB_gpu_shader_int64) are `Big` (TS bigint, here `i128`), wrapped to
//! 64 bits.
//!
//! JS number semantics are kept: f64 math, `Math.min/max/round/pow` special cases, int32 / uint32 coercions.
//! Transcendental functions (`Math.sin`, `Math.asinh`, `2 ** x`, ...) use `crate::jsmath`, a port of V8's fdlibm
//! implementation, so that the doubles are bit-identical to the TS (Rust's libm differs from V8 by an ulp).
//! Deviations from the TS: where the TS would throw (`BigInt(non-integer number)`, missing arguments) the Rust
//! code truncates / returns `None`.

use crate::jsnum::{fround, to_int32, to_uint32};
use crate::types::*;

pub use crate::consteval_builtins::{det, fold_builtin_call};

/// TS `ConstScalar = number | boolean | bigint`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConstScalar {
    Num(f64),
    Bool(bool),
    Big(i128),
}
use ConstScalar::{Big, Bool, Num};

#[derive(Clone, Debug, PartialEq)]
pub struct ConstVal {
    pub ty: GType,
    pub v: Vec<ConstScalar>,
}

/// JS `Number(x)` of a scalar (`None`: `undefined`, NaN).
pub(crate) fn num(x: Option<&ConstScalar>) -> f64 {
    match x {
        Some(Num(n)) => *n,
        Some(Bool(b)) => *b as u8 as f64,
        Some(Big(b)) => *b as f64,
        None => f64::NAN,
    }
}

/// JS truthiness (`!!x`).
pub(crate) fn truthy(x: Option<&ConstScalar>) -> bool {
    match x {
        Some(Num(n)) => *n != 0.0 && !n.is_nan(),
        Some(Bool(b)) => *b,
        Some(Big(b)) => *b != 0,
        None => false,
    }
}

/// JS `BigInt(Number(x))` (non-integers throw in JS; here they truncate). Magnitudes >= 2^127 (not representable)
/// become 0, which is right modulo 2^64 (the only way such values are used).
pub(crate) fn to_big(x: Option<&ConstScalar>) -> i128 {
    match x {
        Some(Big(b)) => *b,
        other => {
            let n = num(other);
            if n.abs() >= 1.7014118346046923e38 {
                0
            } else {
                n as i128
            }
        }
    }
}

// --- JS Math functions whose semantics differ from Rust's ---------------------------------------------

pub(crate) fn js_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() { a } else { b };
    }
    if a < b {
        a
    } else {
        b
    }
}

pub(crate) fn js_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() { b } else { a };
    }
    if a > b {
        a
    } else {
        b
    }
}

/// `Math.round`: ties toward +Infinity, keeps -0.
pub(crate) fn js_round(x: f64) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let f = x.floor();
    let r = if x - f >= 0.5 { f + 1.0 } else { f };
    if r == 0.0 && x < 0.0 {
        -0.0
    } else {
        r
    }
}

/// `Math.pow` / `**` (V8's exact algorithm, see `jsmath`).
pub(crate) fn js_pow(x: f64, y: f64) -> f64 {
    crate::jsmath::pow(x, y)
}

/// A bigint rounded to the nearest float (ties to even), without double rounding through a double.
pub fn big_to_f32(v: i128) -> f64 {
    let neg = v < 0;
    let m = v.unsigned_abs();
    let l = 128 - m.leading_zeros();
    if l <= 24 {
        let r = m as f64;
        return if neg { -r } else { r };
    }
    let shift = l - 25;
    let t = m >> shift;
    let sticky = (m & ((1u128 << shift) - 1)) != 0;
    let m = if (t & 1) != 0 && (sticky || ((t >> 1) & 1) != 0) { (t >> 1) + 1 } else { t >> 1 };
    let r = fround(m as f64 * js_pow(2.0, (l - 24) as f64));
    if neg {
        -r
    } else {
        r
    }
}

/// Wrap an integer value to a 64-bit kind (`s`: Int64 or Uint64).
pub fn to64(v: ConstScalar, s: ScalarKind) -> i128 {
    let b: i128 = match v {
        Big(b) => b,
        Bool(b) => b as i128,
        Num(n) => {
            if n.is_finite() {
                let t = n.trunc();
                // |t| >= 2^127 is a multiple of 2^75: zero modulo 2^64.
                if t.abs() >= 1.7014118346046923e38 {
                    0
                } else {
                    t as i128
                }
            } else {
                0
            }
        }
    };
    if s == ScalarKind::Int64 {
        (b as i64) as i128
    } else {
        (b as u64) as i128
    }
}

pub fn convert_scalar(v: ConstScalar, s: ScalarKind) -> ConstScalar {
    if s == ScalarKind::Int64 || s == ScalarKind::Uint64 {
        return Big(to64(v, s));
    }
    if s == ScalarKind::Float16 {
        return Num(to_half(match v {
            Big(b) => b as f64,
            Bool(b) => b as u8 as f64,
            Num(n) => n,
        }));
    }
    if let Big(b) = v {
        return match s {
            ScalarKind::Double => Num(b as f64),
            ScalarKind::Float => Num(big_to_f32(b)),
            ScalarKind::Int => Num((b as i32) as f64),
            ScalarKind::Uint => Num((b as u32) as f64),
            _ => Bool(b != 0), // bool
        };
    }
    let n = match v {
        Bool(b) => b as u8 as f64,
        Num(n) => n,
        Big(_) => unreachable!(),
    };
    match s {
        ScalarKind::Double => Num(n),
        ScalarKind::Float => Num(fround(n)),
        ScalarKind::Int => Num(to_int32(if n < 0.0 { n.ceil() } else { n.floor() }) as f64),
        ScalarKind::Uint => Num(to_uint32(if n < 0.0 { n.ceil() } else { n.floor() }) as f64),
        _ => Bool(n != 0.0),
    }
}

/// Number of scalar components of a scalar / vector / matrix type.
pub(crate) fn comps(t: &GType) -> usize {
    component_count(t) as usize
}

pub(crate) fn round_even(x: f64) -> f64 {
    let r = js_round(x);
    if r - x == 0.5 && r % 2.0 != 0.0 {
        r - 1.0
    } else {
        r
    }
}

// 32-bit float / half / double bit casts.
pub(crate) fn f32_bits(x: f64) -> u32 {
    (x as f32).to_bits()
}
pub(crate) fn bits_f32(u: f64) -> f64 {
    f32::from_bits(to_uint32(u)) as f64
}

/// Round-to-nearest-even conversion of a value to a half float, in one rounding.
pub(crate) fn f16_bits(x: f64) -> u32 {
    // From the bits of the double: rounding to a single first would round twice.
    let u = x.to_bits();
    let sign = ((u >> 48) & 0x8000) as u32;
    let e = ((u >> 52) & 0x7ff) as i32;
    let m = u & 0xf_ffff_ffff_ffff;
    if e == 0x7ff {
        return sign | 0x7c00 | if m != 0 { 0x200 } else { 0 };
    }
    let mut he = e - 1023 + 15;
    if he >= 0x1f {
        return sign | 0x7c00;
    }
    if he <= 0 {
        if he < -10 {
            return sign;
        }
        let m = m | (1u64 << 52);
        let shift = (43 - he) as u32;
        let mut hm = (m >> shift) as u32;
        let rem = m & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        if rem > half || (rem == half && (hm & 1) != 0) {
            hm += 1;
        }
        return sign | hm;
    }
    let mut hm = (m >> 42) as u32;
    let rem = m & ((1u64 << 42) - 1);
    let half = 1u64 << 41;
    if rem > half || (rem == half && (hm & 1) != 0) {
        hm += 1;
        if hm == 0x400 {
            hm = 0;
            he += 1;
            if he >= 0x1f {
                return sign | 0x7c00;
            }
        }
    }
    sign | ((he as u32) << 10) | hm
}

/// A value rounded to the nearest half float (ties to even).
pub fn to_half(x: f64) -> f64 {
    half_value(f16_bits(x))
}

/// The bits of the half float nearest to x.
pub fn half_bits(x: f64) -> u32 {
    f16_bits(x)
}

pub fn half_value(h: u32) -> f64 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f64;
    if e == 0 {
        return s * m * 2f64.powi(-24);
    }
    if e == 0x1f {
        return if m != 0.0 { f64::NAN } else { s * f64::INFINITY };
    }
    s * (1.0 + m / 1024.0) * 2f64.powi(e - 15)
}

pub(crate) fn at(v: &[f64], i: usize) -> f64 {
    v.get(i).copied().unwrap_or(f64::NAN)
}

pub(crate) fn out(ty: &GType, v: Vec<ConstScalar>) -> Option<ConstVal> {
    let s = scalar_kind(ty)?;
    // Doubles are emitted as bit patterns of finite values only.
    if s == ScalarKind::Double && v.iter().any(|x| matches!(x, Num(n) if !n.is_finite())) {
        return None;
    }
    Some(ConstVal { ty: ty.clone(), v: v.into_iter().map(|x| convert_scalar(x, s)).collect() })
}

pub(crate) fn out_nums(ty: &GType, v: Vec<f64>) -> Option<ConstVal> {
    out(ty, v.into_iter().map(Num).collect())
}

pub(crate) fn elem(c: &ConstVal, i: usize) -> Option<&ConstScalar> {
    if c.v.len() == 1 {
        c.v.first()
    } else {
        c.v.get(i)
    }
}

/// Fold a binary arithmetic/relational/bitwise operator. `rt` is the result type (after the
/// implicit conversions to a common type). Handles scalars, vectors and matrices (linear algebra
/// `*`, componentwise otherwise).
pub fn fold_binary(op: &str, a: &ConstVal, b: &ConstVal, rt: &GType) -> Option<ConstVal> {
    let s = scalar_kind(&a.ty)?;
    scalar_kind(&b.ty)?;
    if op == "==" || op == "!=" {
        let mut eq = a.v.len() == b.v.len();
        let mut i = 0;
        while i < a.v.len() && eq {
            let (x, y) = (&a.v[i], &b.v[i]);
            let differ = if matches!(x, Big(_)) || matches!(y, Big(_)) { to_big(Some(x)) != to_big(Some(y)) } else { num(Some(x)) != num(Some(y)) };
            if differ {
                eq = false;
            }
            i += 1;
        }
        return Some(ConstVal { ty: BOOL, v: vec![Bool(if op == "==" { eq } else { !eq })] });
    }
    let (ta, tb) = (&a.ty, &b.ty);
    let rs = scalar_kind(rt).unwrap_or(s);
    if is_int64_kind(Some(s)) || is_int64_kind(scalar_kind(tb)) {
        return fold64_binary(op, a, b, rt, s);
    }
    if op == "*"
        && (matches!(ta, GType::Matrix(_)) || matches!(tb, GType::Matrix(_)))
        && !matches!(ta, GType::Scalar(_))
        && !matches!(tb, GType::Scalar(_))
    {
        let mut v: Vec<f64> = Vec::new();
        let av: Vec<f64> = a.v.iter().map(|x| num(Some(x))).collect();
        let bv: Vec<f64> = b.v.iter().map(|x| num(Some(x))).collect();
        match (ta, tb) {
            (GType::Matrix(am), GType::Matrix(bm)) => {
                // (A * B)[j][i] = sum_k A[k][i] * B[j][k]
                let (ac, ar, bc, br) = (am.c as usize, am.r as usize, bm.c as usize, bm.r as usize);
                for j in 0..bc {
                    for i in 0..ar {
                        let mut x = 0.0;
                        for k in 0..ac {
                            x += at(&av, k * ar + i) * at(&bv, j * br + k);
                        }
                        v.push(x);
                    }
                }
            }
            (GType::Matrix(am), GType::Vector(..)) => {
                let (ac, ar) = (am.c as usize, am.r as usize);
                for i in 0..ar {
                    let mut x = 0.0;
                    for k in 0..ac {
                        x += at(&av, k * ar + i) * at(&bv, k);
                    }
                    v.push(x);
                }
            }
            (GType::Vector(..), GType::Matrix(bm)) => {
                let (bc, br) = (bm.c as usize, bm.r as usize);
                for j in 0..bc {
                    let mut x = 0.0;
                    for k in 0..br {
                        x += at(&av, k) * at(&bv, j * br + k);
                    }
                    v.push(x);
                }
            }
            _ => return None,
        }
        if rs == ScalarKind::Double && v.iter().any(|x| !x.is_finite()) {
            return None;
        }
        return Some(ConstVal { ty: rt.clone(), v: v.into_iter().map(|x| convert_scalar(Num(x), rs)).collect() });
    }
    let n = a.v.len().max(b.v.len());
    let mut res = Vec::with_capacity(n);
    let fl = is_float_kind(Some(s));
    for i in 0..n {
        let x = num(elem(a, i));
        let y = num(elem(b, i));
        // (JS `y === 0`: strict, so a boolean `false` is not zero.)
        let y_is_zero = matches!(elem(b, i), Some(Num(n)) if *n == 0.0);
        let r: ConstScalar = match op {
            "+" => Num(x + y),
            "-" => Num(x - y),
            "*" => Num(if fl {
                x * y
            } else if s == ScalarKind::Uint {
                (to_int32(x).wrapping_mul(to_int32(y)) as u32) as f64
            } else {
                to_int32(x).wrapping_mul(to_int32(y)) as f64
            }),
            "/" => {
                if !fl && y_is_zero {
                    return None;
                }
                Num(if fl {
                    x / y
                } else if s == ScalarKind::Uint {
                    (to_uint32(x) as f64 / to_uint32(y) as f64).floor()
                } else {
                    (x / y).trunc()
                })
            }
            "%" => {
                if y_is_zero {
                    return None;
                }
                Num(if s == ScalarKind::Uint { (to_uint32(x) as f64) % (to_uint32(y) as f64) } else { x % y })
            }
            "<" => Bool(x < y),
            ">" => Bool(x > y),
            "<=" => Bool(x <= y),
            ">=" => Bool(x >= y),
            "&" => Num((to_int32(x) & to_int32(y)) as f64),
            "|" => Num((to_int32(x) | to_int32(y)) as f64),
            "^" => Num((to_int32(x) ^ to_int32(y)) as f64),
            "<<" => Num(to_int32(x).wrapping_shl(to_uint32(y) & 31) as f64),
            ">>" => Num(if s == ScalarKind::Uint {
                (to_uint32(x) >> (to_uint32(y) & 31)) as f64
            } else {
                (to_int32(x) >> (to_uint32(y) & 31)) as f64
            }),
            "^^" => Bool((x != 0.0 && !x.is_nan()) != (y != 0.0 && !y.is_nan())),
            _ => return None,
        };
        if rs == ScalarKind::Double {
            if let Num(r) = r {
                if !r.is_finite() {
                    return None;
                }
            }
        }
        res.push(match r {
            Bool(_) => r,
            other => convert_scalar(other, rs),
        });
    }
    Some(ConstVal { ty: rt.clone(), v: res })
}

/// 64-bit integer operators (operands of the same kind, except shift counts).
fn fold64_binary(op: &str, a: &ConstVal, b: &ConstVal, rt: &GType, s: ScalarKind) -> Option<ConstVal> {
    let rs = scalar_kind(rt).unwrap_or(s);
    let n = a.v.len().max(b.v.len());
    let mut res = Vec::with_capacity(n);
    let bits: i128 = if is_int64_kind(Some(s)) { 64 } else { 32 };
    for i in 0..n {
        let x = to_big(elem(a, i));
        let y = to_big(elem(b, i));
        // Products and shifts wrap in i128: the low 64 bits (all that convert_scalar keeps) are exact.
        let r: ConstScalar = match op {
            "+" => Big(x.wrapping_add(y)),
            "-" => Big(x.wrapping_sub(y)),
            "*" => Big(x.wrapping_mul(y)),
            "/" => {
                if y == 0 {
                    return None;
                }
                Big(x.wrapping_div(y))
            }
            "%" => {
                if y == 0 {
                    return None;
                }
                Big(x.wrapping_rem(y))
            }
            "<" => Bool(x < y),
            ">" => Bool(x > y),
            "<=" => Bool(x <= y),
            ">=" => Bool(x >= y),
            "&" => Big(x & y),
            "|" => Big(x | y),
            "^" => Big(x ^ y),
            "<<" => {
                if y < 0 || y >= bits {
                    return None;
                }
                Big(x.wrapping_shl(y as u32))
            }
            ">>" => {
                if y < 0 || y >= bits {
                    return None;
                }
                Big(x >> (y as u32))
            }
            _ => return None,
        };
        res.push(match r {
            Bool(_) => r,
            other => convert_scalar(other, rs),
        });
    }
    Some(ConstVal { ty: rt.clone(), v: res })
}

pub fn fold_unary(op: &str, c: &ConstVal) -> Option<ConstVal> {
    let s = scalar_kind(&c.ty)?;
    let map = |f: &dyn Fn(ConstScalar) -> ConstScalar| ConstVal { ty: c.ty.clone(), v: c.v.iter().map(|x| convert_scalar(f(*x), s)).collect() };
    match op {
        "-" => Some(map(&|x| match x {
            Big(b) => Big(b.wrapping_neg()),
            other => Num(-num(Some(&other))),
        })),
        "+" => Some(c.clone()),
        "!" => Some(map(&|x| Bool(!truthy(Some(&x))))),
        "~" => Some(map(&|x| match x {
            Big(b) => Big(!b),
            other => Num((!to_int32(num(Some(&other)))) as f64),
        })),
        _ => None,
    }
}

/// Constant constructor of a scalar / vector / matrix (GLSL 4.60 §5.4): conversions of the first
/// component, scalar splats, matrix diagonals, matrix-from-matrix (identity outside the source), or
/// the arguments' components in order (matrices column by column).
pub fn construct_const(t: &GType, args: &[ConstVal]) -> Option<ConstVal> {
    let s = scalar_kind(t)?;
    if args.is_empty() || args.iter().any(|a| scalar_kind(&a.ty).is_none()) {
        return None;
    }
    let n = comps(t);
    let first = |i: usize| args[0].v.get(i).copied().unwrap_or(Num(f64::NAN));
    let v: Vec<ConstScalar> = if args.len() == 1 && matches!(args[0].ty, GType::Scalar(_)) && !matches!(t, GType::Scalar(_)) {
        if let GType::Matrix(m) = t {
            let mut v = Vec::new();
            for c in 0..m.c {
                for r in 0..m.r {
                    v.push(if c == r { first(0) } else { Num(0.0) });
                }
            }
            v
        } else {
            vec![first(0); n]
        }
    } else if let (1, GType::Matrix(m), GType::Matrix(tm)) = (args.len(), &args[0].ty, t) {
        let mut v = Vec::new();
        for c in 0..tm.c {
            for r in 0..tm.r {
                v.push(if c < m.c && r < m.r {
                    first((c * m.r + r) as usize)
                } else if c == r {
                    Num(1.0)
                } else {
                    Num(0.0)
                });
            }
        }
        v
    } else {
        let v: Vec<ConstScalar> = args.iter().flat_map(|a| a.v.iter().copied()).take(n).collect();
        if v.len() != n {
            return None;
        }
        v
    };
    Some(ConstVal { ty: t.clone(), v: v.into_iter().map(|x| convert_scalar(x, s)).collect() })
}
