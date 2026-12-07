//! Constant folding of built-in function calls (the `foldBuiltinCall` half of `src/glsl/consteval.ts`; see
//! `consteval.rs` for the value types and the JS-semantics notes).

use crate::consteval::ConstScalar::{Big, Bool, Num};
use crate::consteval::*;
use crate::jsmath;
use crate::jsnum::{fround, to_int32, to_uint32};
use crate::types::*;

fn clamp_n(x: f64, lo: f64, hi: f64) -> f64 {
    js_min(js_max(x, lo), hi)
}

/// Packing of one component: roundEven(f32(clamp(x, lo, 1) * scale)).
fn pk(x: f64, lo: f64, scale: f64) -> f64 {
    round_even(fround(clamp_n(fround(x), lo, 1.0) * scale))
}

/// Componentwise functions of float/double arguments (results in the same type).
fn float1(name: &str) -> Option<fn(f64) -> f64> {
    Some(match name {
        "radians" => |x| x * std::f64::consts::PI / 180.0,
        "degrees" => |x| x * 180.0 / std::f64::consts::PI,
        "sin" => jsmath::sin,
        "cos" => jsmath::cos,
        "tan" => jsmath::tan,
        "asin" => jsmath::asin,
        "acos" => jsmath::acos,
        "sinh" => jsmath::sinh,
        "cosh" => jsmath::cosh,
        "tanh" => jsmath::tanh,
        "asinh" => jsmath::asinh,
        "acosh" => jsmath::acosh,
        "atanh" => jsmath::atanh,
        "exp" => jsmath::exp,
        "log" => jsmath::log,
        "exp2" => jsmath::exp2,
        "log2" => jsmath::log2,
        "sqrt" => f64::sqrt,
        "inversesqrt" => |x| 1.0 / x.sqrt(),
        "floor" => f64::floor,
        "ceil" => f64::ceil,
        "trunc" => f64::trunc,
        "fract" => |x| x - x.floor(),
        "round" | "roundEven" => round_even,
        _ => return None,
    })
}

/// Componentwise functions valid for every numeric scalar kind (int/uint wrap is applied afterwards).
fn num1(name: &str) -> Option<fn(f64) -> f64> {
    Some(match name {
        "abs" => f64::abs,
        "sign" => |x| if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 },
        _ => return None,
    })
}

fn num2(name: &str) -> Option<fn(f64, f64) -> f64> {
    Some(match name {
        "min" => js_min,
        "max" => js_max,
        _ => return None,
    })
}

fn float2(name: &str) -> Option<fn(f64, f64) -> f64> {
    Some(match name {
        "pow" => js_pow,
        "mod" => |x, y| x - y * (x / y).floor(),
        "step" => |e, x| if x < e { 0.0 } else { 1.0 },
        "atan" => jsmath::atan2,
        _ => return None,
    })
}

/// The relational functions: (x, y) are `number | boolean | undefined` in the TS.
fn rel(name: &str, x: Option<&ConstScalar>, y: Option<&ConstScalar>) -> Option<bool> {
    let strict_eq = || match (x, y) {
        (Some(Num(a)), Some(Num(b))) => a == b,
        (Some(Bool(a)), Some(Bool(b))) => a == b,
        (None, None) => true,
        _ => false,
    };
    let (a, b) = (num(x), num(y));
    Some(match name {
        "lessThan" => a < b,
        "lessThanEqual" => a <= b,
        "greaterThan" => a > b,
        "greaterThanEqual" => a >= b,
        "equal" => strict_eq(),
        "notEqual" => !strict_eq(),
        _ => return None,
    })
}

fn find_msb(x: f64, s: ScalarKind) -> f64 {
    let mut u = to_uint32(x);
    if s == ScalarKind::Int && to_int32(x) < 0 {
        u = !u;
    }
    if u == 0 {
        -1.0
    } else {
        (31 - u.leading_zeros()) as f64
    }
}


/// Fold a built-in call whose (already converted) arguments are all constants. `ret` is the resolved
/// return type. Returns None for functions that are not constant-foldable or when the result is
/// undefined in a way that should not be folded (integer overflow traps, NaN for doubles).
pub fn fold_builtin_call(name: &str, a: &[ConstVal], ret: &GType) -> Option<ConstVal> {
    let rs = scalar_kind(ret)?;
    if a.is_empty() || a.iter().any(|c| scalar_kind(&c.ty).is_none()) {
        return None;
    }
    if is_int64_kind(Some(rs))
        || a.iter().any(|c| is_int64_kind(scalar_kind(&c.ty)) || c.v.iter().any(|x| matches!(x, Big(_))))
    {
        return fold64_builtin(name, a, ret);
    }
    let n = comps(ret);
    let get = |c: &ConstVal, i: usize| num(elem(c, i));
    let s0 = scalar_kind(&a[0].ty)?;
    let fl = is_float_kind(Some(s0));
    let cw = |f: &dyn Fn(&[f64]) -> ConstScalar| -> Option<ConstVal> {
        out(ret, (0..n).map(|i| f(&a.iter().map(|c| get(c, i)).collect::<Vec<f64>>())).collect())
    };
    let cwn = |f: &dyn Fn(&[f64]) -> f64| cw(&|x| Num(f(x)));
    let len = |c: &ConstVal| c.v.len();
    let dot = |x: &ConstVal, y: &ConstVal| {
        let mut r = 0.0;
        for i in 0..len(x) {
            r += get(x, i) * get(y, i);
        }
        r
    };
    let nums = |c: &ConstVal| -> Vec<f64> { c.v.iter().map(|x| num(Some(x))).collect() };

    // Float math is done in double precision and rounded once (at least as accurate as the GPU).
    if a.len() == 1 && fl {
        if let Some(f) = float1(name) {
            return cwn(&|x| f(x[0]));
        }
    }
    if a.len() == 1 && s0 != ScalarKind::Bool {
        if let Some(f) = num1(name) {
            return cwn(&|x| f(x[0]));
        }
    }
    if a.len() == 2 && s0 != ScalarKind::Bool {
        if let Some(f) = num2(name) {
            return cwn(&|x| f(x[0], x[1]));
        }
    }
    if name == "atan" && a.len() == 1 && fl {
        return cwn(&|x| jsmath::atan(x[0]));
    }
    if a.len() == 2 && fl {
        if let Some(f) = float2(name) {
            return cwn(&|x| f(x[0], x[1]));
        }
    }
    if a.len() == 2 && rel(name, None, None).is_some() {
        return out(ret, (0..n).map(|i| Bool(rel(name, elem(&a[0], i), elem(&a[1], i)).unwrap())).collect());
    }

    match name {
        "clamp" => {
            if s0 == ScalarKind::Bool {
                None
            } else {
                cwn(&|x| clamp_n(at(x, 0), at(x, 1), at(x, 2)))
            }
        }
        "min3" => cwn(&|x| js_min(js_min(at(x, 0), at(x, 1)), at(x, 2))),
        "countLeadingZeros" => cwn(&|x| to_uint32(x[0]).leading_zeros() as f64),
        "countTrailingZeros" => cwn(&|x| {
            let u = to_uint32(x[0]);
            if u == 0 {
                32.0
            } else {
                u.trailing_zeros() as f64
            }
        }),
        "max3" => cwn(&|x| js_max(js_max(at(x, 0), at(x, 1)), at(x, 2))),
        "mid3" => cwn(&|x| {
            let (x0, y, z) = (at(x, 0), at(x, 1), at(x, 2));
            js_max(js_min(x0, y), js_min(js_max(x0, y), z))
        }),
        "mix" => {
            if a.len() != 3 {
                return None;
            }
            if scalar_kind(&a[2].ty) == Some(ScalarKind::Bool) {
                return out(
                    ret,
                    (0..n)
                        .map(|i| {
                            let pick = if truthy(elem(&a[2], i)) { elem(&a[1], i) } else { elem(&a[0], i) };
                            pick.copied().unwrap_or(Num(f64::NAN))
                        })
                        .collect(),
                );
            }
            if fl {
                cwn(&|x| at(x, 0) * (1.0 - at(x, 2)) + at(x, 1) * at(x, 2))
            } else {
                None
            }
        }
        "smoothstep" => {
            if fl {
                cwn(&|x| {
                    let t = clamp_n((at(x, 2) - at(x, 0)) / (at(x, 1) - at(x, 0)), 0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                })
            } else {
                None
            }
        }
        "fma" => {
            if fl {
                cwn(&|x| at(x, 0) * at(x, 1) + at(x, 2))
            } else {
                None
            }
        }
        "isnan" => out(ret, (0..n).map(|i| Bool(num(elem(&a[0], i)).is_nan())).collect()),
        "isinf" => out(ret, (0..n).map(|i| Bool(num(elem(&a[0], i)).is_infinite())).collect()),
        "not" => out(ret, (0..n).map(|i| Bool(!truthy(elem(&a[0], i)))).collect()),
        "any" => out(ret, vec![Bool(a[0].v.iter().any(|x| truthy(Some(x))))]),
        "all" => out(ret, vec![Bool(a[0].v.iter().all(|x| truthy(Some(x))))]),
        "floatBitsToInt" => cwn(&|x| (f32_bits(x[0]) as i32) as f64),
        "floatBitsToUint" => cwn(&|x| f32_bits(x[0]) as f64),
        "intBitsToFloat" | "uintBitsToFloat" => out_nums(ret, (0..n).map(|i| bits_f32(get(&a[0], i))).collect()),
        // Denormal results flush to a zero of the sign of x (GLSL 4.60 section 8.3: ldexp may flush denormals; Mesa does).
        "ldexp" => {
            if fl {
                cwn(&|v| {
                    let (x, e) = (at(v, 0), at(v, 1));
                    let r = fround(x * js_pow(2.0, e));
                    if r != 0.0 && r.abs() < 1.1754943508222875e-38 {
                        if x < 0.0 {
                            -0.0
                        } else {
                            0.0
                        }
                    } else {
                        r
                    }
                })
            } else {
                None
            }
        }
        "bitCount" => cwn(&|x| to_uint32(x[0]).count_ones() as f64),
        "findLSB" => cwn(&|x| {
            let u = to_uint32(x[0]);
            if u == 0 {
                -1.0
            } else {
                u.trailing_zeros() as f64
            }
        }),
        "findMSB" => cwn(&|x| find_msb(x[0], s0)),
        "bitfieldReverse" => cwn(&|x| to_uint32(x[0]).reverse_bits() as f64),
        "bitfieldExtract" => {
            let off = get(a.get(1)?, 0);
            let bits = get(a.get(2)?, 0);
            if off < 0.0 || bits < 0.0 || off + bits > 32.0 {
                return None;
            }
            let (offs, bs) = (to_uint32(off) & 31, to_uint32(bits) & 31);
            cwn(&|x| {
                if bits == 0.0 {
                    return 0.0;
                }
                let mask: i32 = if bits == 32.0 { -1 } else { 1i32.wrapping_shl(bs).wrapping_sub(1) };
                let u: i32 = ((to_uint32(x[0]) >> offs) as i32) & mask;
                if s0 == ScalarKind::Int && bits < 32.0 && ((u as u32) >> ((bs.wrapping_sub(1)) & 31)) & 1 != 0 {
                    return (u | (-1i32).wrapping_shl(bs)) as f64;
                }
                u as f64
            })
        }
        "bitfieldInsert" => {
            let off = get(a.get(2)?, 0);
            let bits = get(a.get(3)?, 0);
            if off < 0.0 || bits < 0.0 || off + bits > 32.0 {
                return None;
            }
            let offs = to_uint32(off) & 31;
            let mask: u32 = if bits == 32.0 {
                0xffff_ffff
            } else {
                (1i32.wrapping_shl(to_uint32(bits) & 31).wrapping_sub(1)).wrapping_shl(offs) as u32
            };
            cwn(&|x| {
                let (base, ins) = (to_int32(at(x, 0)), to_int32(at(x, 1)));
                let m = mask as i32;
                (((base & !m) | (ins.wrapping_shl(offs) & m)) as u32) as f64
            })
        }
        "length" => out_nums(ret, vec![dot(&a[0], &a[0]).sqrt()]),
        "distance" => {
            let a1 = a.get(1)?;
            let mut r = 0.0;
            for i in 0..len(&a[0]) {
                let d = get(&a[0], i) - get(a1, i);
                r += d * d;
            }
            out_nums(ret, vec![r.sqrt()])
        }
        "dot" => out_nums(ret, vec![dot(&a[0], a.get(1)?)]),
        "cross" => {
            let (x, y) = (nums(&a[0]), nums(a.get(1)?));
            out_nums(
                ret,
                vec![
                    at(&x, 1) * at(&y, 2) - at(&x, 2) * at(&y, 1),
                    at(&x, 2) * at(&y, 0) - at(&x, 0) * at(&y, 2),
                    at(&x, 0) * at(&y, 1) - at(&x, 1) * at(&y, 0),
                ],
            )
        }
        "normalize" => {
            let l = dot(&a[0], &a[0]).sqrt();
            out_nums(ret, nums(&a[0]).into_iter().map(|x| x / l).collect())
        }
        "faceforward" => {
            if dot(a.get(2)?, a.get(1)?) < 0.0 {
                out_nums(ret, nums(&a[0]))
            } else {
                out_nums(ret, nums(&a[0]).into_iter().map(|x| -x).collect())
            }
        }
        "reflect" => {
            let a1 = a.get(1)?;
            let d = dot(a1, &a[0]);
            out_nums(ret, nums(&a[0]).into_iter().enumerate().map(|(i, x)| x - 2.0 * d * get(a1, i)).collect())
        }
        "refract" => {
            let a1 = a.get(1)?;
            let d = dot(a1, &a[0]);
            let eta = get(a.get(2)?, 0);
            let k = 1.0 - eta * eta * (1.0 - d * d);
            if k < 0.0 {
                return out_nums(ret, a[0].v.iter().map(|_| 0.0).collect());
            }
            out_nums(
                ret,
                nums(&a[0]).into_iter().enumerate().map(|(i, x)| eta * x - (eta * d + k.sqrt()) * get(a1, i)).collect(),
            )
        }
        "matrixCompMult" => cwn(&|x| at(x, 0) * at(x, 1)),
        "outerProduct" => {
            // c = columns (from the second vector), r = rows (first vector).
            let a1 = a.get(1)?;
            let mut v = Vec::new();
            for j in 0..len(a1) {
                for i in 0..len(&a[0]) {
                    v.push(get(&a[0], i) * get(a1, j));
                }
            }
            out_nums(ret, v)
        }
        "transpose" => {
            let GType::Matrix(m) = &a[0].ty else { return None };
            let (c, r) = (m.c as usize, m.r as usize);
            let mut v = Vec::new();
            for i in 0..r {
                for j in 0..c {
                    v.push(get(&a[0], j * r + i));
                }
            }
            let ty = GType::Matrix(MatrixType { c: m.r, r: m.c, row_major: false, d: m.d, h: false });
            out_nums(&ty, v)
        }
        "determinant" => {
            let GType::Matrix(m) = &a[0].ty else { return None };
            out_nums(ret, vec![det(&nums(&a[0]), m.c as usize)])
        }
        "inverse" => {
            let GType::Matrix(m) = &a[0].ty else { return None };
            let inv = inverse(&nums(&a[0]), m.c as usize)?;
            out_nums(ret, inv)
        }
        // round(clamp(c) * scale) evaluated in single precision (the product rounded to f32), rounding half to even.
        "packUnorm2x16" => {
            let (x0, x1) = (to_int32(pk(get(&a[0], 0), 0.0, 65535.0)), to_int32(pk(get(&a[0], 1), 0.0, 65535.0)));
            out_nums(ret, vec![((x0 | x1.wrapping_shl(16)) as u32) as f64])
        }
        "packSnorm2x16" => {
            let (x0, x1) = (to_int32(pk(get(&a[0], 0), -1.0, 32767.0)), to_int32(pk(get(&a[0], 1), -1.0, 32767.0)));
            out_nums(ret, vec![(((x0 & 0xffff) | ((x1 & 0xffff).wrapping_shl(16))) as u32) as f64])
        }
        "packUnorm4x8" => {
            let mut u = 0i32;
            for i in 0..4 {
                u |= to_int32(pk(get(&a[0], i), 0.0, 255.0)).wrapping_shl(8 * i as u32);
            }
            out_nums(ret, vec![(u as u32) as f64])
        }
        "packSnorm4x8" => {
            let mut u = 0i32;
            for i in 0..4 {
                u |= (to_int32(pk(get(&a[0], i), -1.0, 127.0)) & 0xff).wrapping_shl(8 * i as u32);
            }
            out_nums(ret, vec![(u as u32) as f64])
        }
        "packHalf2x16" | "packFloat2x16" => {
            let (h0, h1) = (f16_bits(get(&a[0], 0)), f16_bits(get(&a[0], 1)));
            out_nums(ret, vec![(h0 | (h1 << 16)) as f64])
        }
        "unpackUnorm2x16" => {
            let u = to_uint32(get(&a[0], 0));
            out_nums(ret, vec![(u & 0xffff) as f64 / 65535.0, (u >> 16) as f64 / 65535.0])
        }
        "unpackSnorm2x16" => {
            let u = to_uint32(get(&a[0], 0));
            out_nums(
                ret,
                vec![
                    clamp_n((((u as i32) << 16) >> 16) as f64 / 32767.0, -1.0, 1.0),
                    clamp_n(((u as i32) >> 16) as f64 / 32767.0, -1.0, 1.0),
                ],
            )
        }
        "unpackUnorm4x8" => {
            let u = to_uint32(get(&a[0], 0));
            out_nums(ret, (0..4).map(|i| ((u >> (8 * i)) & 0xff) as f64 / 255.0).collect())
        }
        "unpackSnorm4x8" => {
            let u = to_uint32(get(&a[0], 0));
            out_nums(ret, (0..4).map(|i| clamp_n(((((u as i32) << (24 - 8 * i)) >> 24) as f64) / 127.0, -1.0, 1.0)).collect())
        }
        "unpackHalf2x16" | "unpackFloat2x16" => {
            let u = to_uint32(get(&a[0], 0));
            out_nums(ret, vec![half_value(u & 0xffff), half_value(u >> 16)])
        }
        "packDouble2x32" => {
            let bits = (to_uint32(get(&a[0], 0)) as u64) | ((to_uint32(get(&a[0], 1)) as u64) << 32);
            out_nums(ret, vec![f64::from_bits(bits)])
        }
        "unpackDouble2x32" => {
            let bits = get(&a[0], 0).to_bits();
            out_nums(ret, vec![(bits & 0xffff_ffff) as f64, (bits >> 32) as f64])
        }
        _ => None,
    }
}

/// Built-in functions with 64-bit integer arguments or results (GL_ARB_gpu_shader_int64).
fn fold64_builtin(name: &str, a: &[ConstVal], ret: &GType) -> Option<ConstVal> {
    let n = comps(ret);
    let get = |c: &ConstVal, i: usize| -> Option<ConstScalar> { elem(c, i).copied() };
    let big = |c: &ConstVal, i: usize| to_big(elem(c, i));
    let cw = |f: &dyn Fn(&[i128]) -> ConstScalar| {
        out(ret, (0..n).map(|i| f(&a.iter().map(|c| big(c, i)).collect::<Vec<i128>>())).collect())
    };
    // (A missing operand is JS `undefined`: comparisons with it are false, so min / max keep the other operand.)
    let b = |x: &[i128], i: usize| x.get(i).copied().unwrap_or(0);
    let min = |x: i128, y: Option<i128>| match y {
        Some(y) if y < x => y,
        _ => x,
    };
    let max = |x: i128, y: Option<i128>| match y {
        Some(y) if x < y => y,
        _ => x,
    };
    let rel_out = |f: &dyn Fn(i128, i128) -> bool| -> Option<ConstVal> {
        let a1 = a.get(1)?;
        out(ret, (0..n).map(|i| Bool(f(big(&a[0], i), big(a1, i)))).collect())
    };
    match name {
        "abs" => cw(&|x| Big(if b(x, 0) < 0 { b(x, 0).wrapping_neg() } else { b(x, 0) })),
        "sign" => cw(&|x| Big(b(x, 0).signum())),
        "min" => cw(&|x| Big(min(b(x, 0), x.get(1).copied()))),
        "max" => cw(&|x| Big(max(b(x, 0), x.get(1).copied()))),
        "clamp" => cw(&|x| Big(min(max(b(x, 0), x.get(1).copied()), x.get(2).copied()))),
        "mix" => {
            let (a1, a2) = (a.get(1)?, a.get(2)?);
            out(
                ret,
                (0..n)
                    .map(|i| {
                        let pick = if truthy(get(a2, i).as_ref()) { get(a1, i) } else { get(&a[0], i) };
                        pick.unwrap_or(Num(f64::NAN))
                    })
                    .collect(),
            )
        }
        "lessThan" => rel_out(&|x, y| x < y),
        "lessThanEqual" => rel_out(&|x, y| x <= y),
        "greaterThan" => rel_out(&|x, y| x > y),
        "greaterThanEqual" => rel_out(&|x, y| x >= y),
        "equal" => rel_out(&|x, y| x == y),
        "notEqual" => rel_out(&|x, y| x != y),
        "packInt2x32" | "packUint2x32" => {
            out(ret, vec![Big((((big(&a[0], 1) as u32) as i128) << 32) | ((big(&a[0], 0) as u32) as i128))])
        }
        "unpackInt2x32" | "unpackUint2x32" => {
            let x = (big(&a[0], 0) as u64) as i128;
            out(ret, vec![Big(x & 0xffff_ffff), Big(x >> 32)])
        }
        "doubleBitsToInt64" | "doubleBitsToUint64" => {
            out(ret, (0..n).map(|i| Big(num(elem(&a[0], i)).to_bits() as i128)).collect())
        }
        "int64BitsToDouble" | "uint64BitsToDouble" => {
            let v: Vec<f64> = (0..n).map(|i| f64::from_bits(big(&a[0], i) as u64)).collect();
            if v.iter().any(|x| !x.is_finite()) {
                return None;
            }
            out_nums(ret, v)
        }
        _ => None,
    }
}

/// Determinant of a column-major n x n matrix.
pub fn det(m: &[f64], n: usize) -> f64 {
    if n == 1 {
        return at(m, 0);
    }
    if n == 2 {
        return at(m, 0) * at(m, 3) - at(m, 2) * at(m, 1);
    }
    let mut d = 0.0;
    for c in 0..n {
        let mut minor = Vec::new();
        for cc in 0..n {
            if cc == c {
                continue;
            }
            for r in 1..n {
                minor.push(at(m, cc * n + r));
            }
        }
        d += (if c % 2 != 0 { -1.0 } else { 1.0 }) * at(m, c * n) * det(&minor, n - 1);
    }
    d
}

/// Inverse of a column-major n x n matrix (adjugate / determinant); None when singular.
fn inverse(m: &[f64], n: usize) -> Option<Vec<f64>> {
    let d = det(m, n);
    if d == 0.0 {
        return None;
    }
    let mut r = vec![f64::NAN; n * n];
    for c in 0..n {
        for row in 0..n {
            // Cofactor of element (row, c) goes to (c, row) of the adjugate.
            let mut minor = Vec::new();
            for cc in 0..n {
                if cc == c {
                    continue;
                }
                for rr in 0..n {
                    if rr != row {
                        minor.push(at(m, cc * n + rr));
                    }
                }
            }
            let cof = (if (c + row) % 2 != 0 { -1.0 } else { 1.0 }) * det(&minor, n - 1);
            r[row * n + c] = cof / d;
        }
    }
    Some(r)
}

