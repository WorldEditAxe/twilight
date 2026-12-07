//! Code generation for 64-bit integers (GL_ARB_gpu_shader_int64) on top of the WGSL helpers in `fp64lib.rs`. Ports
//! `src/glsl/int64.ts`.
//!
//! Value representation (see types.rs): int64_t / uint64_t = vec2<u32> two's complement bits (x = low word),
//! i64vecN / u64vecN = array<vec2<u32>, N>, the same memory image as GL's 64-bit integers in buffers.

use crate::error::Result;
use crate::fp64::elementwise;
use crate::fp64lib::fp64_helper;
use crate::translator::symbols::EV;
use crate::translator::Translator;
use crate::types::{scalar_kind, GType, ScalarKind, BOOL};

fn ev(code: String, ty: GType, effects: bool) -> EV {
    let mut r = EV::new(code, ty);
    r.effects = effects;
    r
}

/// Register a library helper (with its dependencies); returns its name.
fn need(tr: &mut Translator, name: &str) -> Result<String> {
    fp64_helper(tr, name).map(|s| s.to_string())
}

/// WGSL literal of a 64-bit integer value (`BigInt.asUintN(64, v)`).
pub fn lconst(v: i128) -> String {
    let u = v as u64;
    format!("vec2<u32>({}u, {}u)", u & 0xffff_ffff, u >> 32)
}

/// `SIGNED_FN[op]`.
fn signed_fn(op: &str) -> Option<&'static str> {
    Some(match op {
        "/" => "_l_div",
        "%" => "_l_mod",
        "<" => "_l_lt",
        "<=" => "_l_le",
        "*" => "_l_mul",
        "+" => "_u64_add",
        "-" => "_u64_sub",
        _ => return None,
    })
}

/// `UNSIGNED_FN[op]`.
fn unsigned_fn(op: &str) -> Option<&'static str> {
    Some(match op {
        "/" => "_u64_div",
        "%" => "_u64_mod",
        "<" => "_u64_lt",
        "<=" => "_u64_le",
        "*" => "_l_mul",
        "+" => "_u64_add",
        "-" => "_u64_sub",
        _ => return None,
    })
}

/// Binary operator on operands of the same 64-bit integer kind (scalars broadcast over vectors):
/// + - * / % & | ^ and the scalar comparisons < > <= >=.
pub fn larith(tr: &mut Translator, op: &str, a: &EV, b: &EV, line: i64, pre: &mut Vec<String>) -> Result<EV> {
    let s = scalar_kind(&a.ty);
    let effects = a.effects || b.effects;
    let signed = s == Some(ScalarKind::Int64);
    let fns = |o: &str| if signed { signed_fn(o) } else { unsigned_fn(o) };
    if op == "<" || op == ">" || op == "<=" || op == ">=" {
        let key = if op == "<" || op == ">" { "<" } else { "<=" };
        let fn_ = need(tr, fns(key).unwrap_or(""))?;
        let (x, y) = if op == "<" || op == "<=" { (&a.code, &b.code) } else { (&b.code, &a.code) };
        return Ok(ev(format!("{fn_}({x}, {y})"), BOOL, effects));
    }
    let (ta, tb) = (&a.ty, &b.ty);
    if let (GType::Vector(_, na), GType::Vector(_, nb)) = (ta, tb) {
        if na != nb {
            return tr.fail(line, format!("'{op}': vector size mismatch"));
        }
    }
    let shape = if matches!(ta, GType::Scalar(_)) { tb.clone() } else { ta.clone() };
    if op == "&" || op == "|" || op == "^" {
        return elementwise(tr, &shape, &shape, &[a.clone(), b.clone()], pre, &mut |_, xs| Ok(format!("({} {op} {})", xs[0], xs[1])));
    }
    let Some(fn_) = fns(op) else {
        return tr.fail(line, format!("'{op}' is not defined for 64-bit integer operands"));
    };
    let name = need(tr, fn_)?;
    elementwise(tr, &shape, &shape, &[a.clone(), b.clone()], pre, &mut |_, xs| Ok(format!("{name}({}, {})", xs[0], xs[1])))
}

/// `a << b` / `a >> b` where at least one operand is a 64-bit integer. The result has the type of `a`; `b` is any integer
/// scalar or vector (its low word is the count).
pub fn lshift(tr: &mut Translator, op: &str, a: &EV, b: &EV, pre: &mut Vec<String>) -> Result<EV> {
    let sa = scalar_kind(&a.ty);
    let sb = scalar_kind(&b.ty);
    let effects = a.effects || b.effects;
    let count = |x: &str| -> String {
        match sb {
            Some(ScalarKind::Int64) | Some(ScalarKind::Uint64) => format!("({x}).x"),
            Some(ScalarKind::Int) => format!("bitcast<u32>({x})"),
            _ => x.to_string(),
        }
    };
    if sa == Some(ScalarKind::Int) || sa == Some(ScalarKind::Uint) {
        // A 32-bit value shifted by a 64-bit count.
        let n = if let GType::Vector(_, n) = &a.ty { *n as usize } else { 1 };
        if n == 1 {
            return Ok(ev(format!("({} {op} {})", a.code, count(&b.code)), a.ty.clone(), effects));
        }
        let bv = tr.value(b)?;
        let h = tr.hoist(&bv, pre, false)?.code;
        let b_vec = matches!(b.ty, GType::Vector(..));
        let cs: Vec<String> = (0..n).map(|i| count(&if b_vec { format!("{h}[{i}]") } else { h.clone() })).collect();
        return Ok(ev(format!("({} {op} vec{n}<u32>({}))", a.code, cs.join(", ")), a.ty.clone(), effects));
    }
    let fn_ = need(tr, if op == "<<" { "_l_shl" } else if sa == Some(ScalarKind::Int64) { "_l_sar" } else { "_u64_ushr" })?;
    let shape = a.ty.clone();
    // The count's components are accessed with its own syntax (32-bit vectors: .x, 64-bit vectors: [i]).
    elementwise(tr, &shape, &shape, &[a.clone(), b.clone()], pre, &mut |_, xs| Ok(format!("{fn_}({}, {})", xs[0], count(&xs[1]))))
}

/// Unary - and ~ on a 64-bit integer value (`op` is "-" or "~").
pub fn lunary(tr: &mut Translator, op: &str, v: &EV, pre: &mut Vec<String>) -> Result<EV> {
    if op == "~" {
        return elementwise(tr, &v.ty, &v.ty, &[v.clone()], pre, &mut |_, xs| Ok(format!("({} ^ vec2<u32>(0xffffffffu, 0xffffffffu))", xs[0])));
    }
    let fn_ = need(tr, "_l_neg")?;
    elementwise(tr, &v.ty, &v.ty, &[v.clone()], pre, &mut |_, xs| Ok(format!("{fn_}({})", xs[0])))
}

/// == / != of 64-bit integer scalars / vectors: one bool per component.
pub fn lequality_parts(t: &GType, a: &str, b: &str) -> Vec<String> {
    match t {
        GType::Scalar(_) => vec![format!("all({a} == {b})")],
        GType::Vector(_, n) => (0..*n).map(|i| format!("all({a}[{i}] == {b}[{i}])")).collect(),
        // TS: throw new Error('internal: lequalityParts'); the callers only pass 64-bit integer scalars / vectors.
        _ => Vec::new(),
    }
}

/// `call(fn)` of emitInt64Builtin: registers helper `fn_` and returns `xs => fn(xs...)`.
fn call(tr: &mut Translator, fn_: &str) -> Result<Box<dyn Fn(&[String]) -> String>> {
    let n = need(tr, fn_)?;
    Ok(Box::new(move |xs: &[String]| format!("{n}({})", xs.join(", "))))
}

/// Built-in functions on 64-bit integers (signatures resolved by builtins/signatures.rs; arguments converted).
pub fn emit_int64_builtin(tr: &mut Translator, name: &str, ret: &GType, args: &[EV], pre: &mut Vec<String>) -> Result<Option<EV>> {
    if args.is_empty() {
        return Ok(None);
    }
    let shape = args[0].ty.clone();
    let signed = scalar_kind(&shape) == Some(ScalarKind::Int64);
    let effects = args.iter().any(|a| a.effects);
    macro_rules! ew {
        ($f:expr) => {{
            let f = $f;
            elementwise(tr, &shape, ret, args, pre, &mut |_, xs| Ok(f(xs))).map(Some)
        }};
    }
    match name {
        "abs" => {
            if !signed {
                return Ok(None);
            }
            let f = call(tr, "_l_abs")?;
            ew!(f)
        }
        "sign" => {
            if !signed {
                return Ok(None);
            }
            let f = call(tr, "_l_sign")?;
            ew!(f)
        }
        "min" => {
            let f = call(tr, if signed { "_l_min" } else { "_u64_min" })?;
            ew!(f)
        }
        "max" => {
            let f = call(tr, if signed { "_l_max" } else { "_u64_max" })?;
            ew!(f)
        }
        "clamp" => {
            let f = call(tr, if signed { "_l_clamp" } else { "_u64_clamp" })?;
            ew!(f)
        }
        "mix" => ew!(|xs: &[String]| format!("select({}, {}, {})", xs[0], xs[1], xs[2])),
        "lessThan" => {
            let f = call(tr, if signed { "_l_lt" } else { "_u64_lt" })?;
            ew!(f)
        }
        "lessThanEqual" => {
            let f = call(tr, if signed { "_l_le" } else { "_u64_le" })?;
            ew!(f)
        }
        "greaterThan" => {
            let f = need(tr, if signed { "_l_lt" } else { "_u64_lt" })?;
            ew!(|xs: &[String]| format!("{f}({}, {})", xs[1], xs[0]))
        }
        "greaterThanEqual" => {
            let f = need(tr, if signed { "_l_le" } else { "_u64_le" })?;
            ew!(|xs: &[String]| format!("{f}({}, {})", xs[1], xs[0]))
        }
        // GL_INTEL_shader_integer_functions2.
        "absoluteDifference" => {
            let f = call(tr, if signed { "_l_absdiff" } else { "_u64_absdiff" })?;
            ew!(f)
        }
        "addSaturate" => {
            let f = call(tr, if signed { "_l_addsat" } else { "_u64_addsat" })?;
            ew!(f)
        }
        "subtractSaturate" => {
            let f = call(tr, if signed { "_l_subsat" } else { "_u64_subsat" })?;
            ew!(f)
        }
        "average" | "averageRounded" => {
            let f = need(tr, if signed { "_l_avg" } else { "_u64_avg" })?;
            let r = if name == "average" { "0u" } else { "1u" };
            ew!(|xs: &[String]| format!("{f}({}, {}, {r})", xs[0], xs[1]))
        }
        "equal" => ew!(|xs: &[String]| format!("all({} == {})", xs[0], xs[1])),
        "notEqual" => ew!(|xs: &[String]| format!("any({} != {})", xs[0], xs[1])),
        // Same bits: vec2<u32> <-> ivec2 / uvec2, double <-> int64.
        "packInt2x32" => Ok(Some(ev(format!("bitcast<vec2<u32>>({})", args[0].code), ret.clone(), effects))),
        "packUint2x32" => Ok(Some(ev(args[0].code.clone(), ret.clone(), effects))),
        "unpackInt2x32" => Ok(Some(ev(format!("bitcast<vec2<i32>>({})", args[0].code), ret.clone(), effects))),
        "unpackUint2x32" => Ok(Some(ev(args[0].code.clone(), ret.clone(), effects))),
        "doubleBitsToInt64" | "doubleBitsToUint64" | "int64BitsToDouble" | "uint64BitsToDouble" => {
            let v = tr.value(&args[0])?;
            Ok(Some(ev(v.code, ret.clone(), effects)))
        }
        _ => Ok(None),
    }
}
