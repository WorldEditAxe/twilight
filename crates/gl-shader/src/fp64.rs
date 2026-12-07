//! Code generation for double-precision GLSL (GL_ARB_gpu_shader_fp64) on top of the WGSL binary64 library in
//! `fp64lib.rs`. Ports `src/glsl/fp64.ts`.
//!
//! Value representation (see types.rs): double = vec2<u32> raw bits, dvecN = array<vec2<u32>, N>,
//! dmatCxR = array<array<vec2<u32>, R>, C>.

use crate::ast::Expr;
use crate::builtins::signatures::Match;
use crate::error::{CompileError, Result};
use crate::fp64lib::fp64_helper;
use crate::translator::symbols::EV;
use crate::translator::Translator;
use crate::types::{is64_kind, mat, scalar_kind, type_name, vec, wgsl_scalar, GType, MatrixType, ScalarKind, BOOL, DOUBLE};

fn ev(code: String, ty: GType, effects: bool) -> EV {
    let mut r = EV::new(code, ty);
    r.effects = effects;
    r
}

fn simple_ev(code: String, ty: GType) -> EV {
    let mut r = EV::new(code, ty);
    r.simple = true;
    r
}

/// WGSL literal of a double value.
pub fn dconst(x: f64) -> String {
    let (lo, hi) = dwords(x);
    format!("vec2<u32>({lo}u, {hi}u)")
}

/// Raw words of a double (low, high).
pub fn dwords(x: f64) -> (u32, u32) {
    let b = x.to_bits();
    (b as u32, (b >> 32) as u32)
}

pub const DZERO: &str = "vec2<u32>(0u, 0u)";
pub const DONE: &str = "vec2<u32>(0u, 1072693248u)";

/// Register a library helper (with its dependencies); returns its name.
fn need(tr: &mut Translator, name: &str) -> Result<String> {
    fp64_helper(tr, name).map(|s| s.to_string())
}

// ---------------------------------------------------------------------------
// Shapes and component access.

/// Number of scalar components of a scalar/vector/matrix type.
fn ncomp(t: &GType) -> usize {
    match t {
        GType::Scalar(_) => 1,
        GType::Vector(_, n) => *n as usize,
        GType::Matrix(m) => (m.c * m.r) as usize,
        _ => 0,
    }
}

/// One scalar component accessor of a value (`components()` element).
#[derive(Clone, Debug)]
pub struct DComponent {
    pub code: String,
    pub s: ScalarKind,
}

/// The matrix type of a value (the TS casts `as Mat`).
fn as_mat(t: &GType) -> Result<MatrixType> {
    match t {
        GType::Matrix(m) => Ok(*m),
        _ => Err(CompileError::internal(format!("internal: expected a matrix, got {}", type_name(t)))),
    }
}

/// WGSL accessors of the scalar components (column-major for matrices) of a value; hoists it if needed.
pub fn components(tr: &mut Translator, ev: &EV, pre: &mut Vec<String>) -> Result<Vec<DComponent>> {
    let v = tr.value(ev)?;
    let t = v.ty.clone();
    let s = scalar_kind(&t).unwrap_or(ScalarKind::Float);
    if let GType::Scalar(_) = t {
        return Ok(vec![DComponent { code: v.code, s }]);
    }
    let h = tr.hoist(&v, pre, false)?.code;
    match &t {
        GType::Vector(_, n) => Ok((0..*n as usize)
            .map(|i| DComponent { code: if is64_kind(Some(s)) { format!("{h}[{i}]") } else { format!("{h}.{}", ["x", "y", "z", "w"][i]) }, s })
            .collect()),
        GType::Matrix(m) => {
            let mut out = Vec::new();
            for c in 0..m.c {
                for r in 0..m.r {
                    out.push(DComponent { code: format!("{h}[{c}][{r}]"), s });
                }
            }
            Ok(out)
        }
        _ => Err(CompileError::internal(format!("internal: components of {}", type_name(&t)))),
    }
}

/// Build a value of type t from its scalar component codes (column-major).
pub fn build(tr: &mut Translator, t: &GType, comps: &[String]) -> Result<String> {
    match t {
        GType::Scalar(_) => Ok(comps.first().cloned().unwrap_or_else(|| "undefined".to_string())),
        GType::Vector(..) => Ok(format!("{}({})", tr.wgsl_type(t)?, comps.join(", "))),
        GType::Matrix(m) => {
            if !m.d {
                return Ok(format!("{}({})", tr.wgsl_type(t)?, comps.join(", ")));
            }
            let mut cols = Vec::new();
            for c in 0..m.c as usize {
                let r = m.r as usize;
                let lo = (c * r).min(comps.len());
                let hi = ((c + 1) * r).min(comps.len());
                cols.push(format!("array<vec2<u32>, {}>({})", m.r, comps[lo..hi].join(", ")));
            }
            Ok(format!("{}({})", tr.wgsl_type(t)?, cols.join(", ")))
        }
        _ => Err(CompileError::internal(format!("internal: build {}", type_name(t)))),
    }
}

/// WGSL code converting one scalar component between scalar kinds.
pub fn conv_scalar(tr: &mut Translator, code: &str, from: ScalarKind, to: ScalarKind) -> Result<String> {
    use ScalarKind as K;
    if from == to {
        return Ok(code.to_string());
    }
    // Half floats through float (exact both ways for f16 values); doubles rounded to half once (_w_dhr).
    if from == K::Float16 {
        return conv_scalar(tr, &format!("f32({code})"), K::Float, to);
    }
    if to == K::Float16 && from == K::Double {
        return Ok(format!("f16({}({code}))", need(tr, "_w_dhr")?));
    }
    if to == K::Float16 {
        let inner = conv_scalar(tr, code, from, K::Float)?;
        return tr.half_round(&format!("f16({inner})"), &GType::Scalar(K::Float16));
    }
    if to == K::Int64 || to == K::Uint64 {
        match from {
            K::Int64 | K::Uint64 => return Ok(code.to_string()),
            K::Int => return Ok(format!("{}({code})", need(tr, "_l_from_i32")?)),
            K::Uint => return Ok(format!("vec2<u32>({code}, 0u)")),
            K::Bool => return Ok(format!("vec2<u32>(select(0u, 1u, {code}), 0u)")),
            K::Float => return Ok(format!("{}({code})", need(tr, if to == K::Int64 { "_f_to_l" } else { "_f_to_u64" })?)),
            K::Double => return Ok(format!("{}({code})", need(tr, if to == K::Int64 { "_d_to_l" } else { "_d_to_u64" })?)),
            _ => {}
        }
    }
    if from == K::Int64 || from == K::Uint64 {
        match to {
            K::Int => return Ok(format!("bitcast<i32>(({code}).x)")),
            K::Uint => return Ok(format!("({code}).x")),
            K::Bool => return Ok(format!("any({code} != vec2<u32>(0u, 0u))")),
            K::Float => return Ok(format!("{}({code})", need(tr, if from == K::Int64 { "_l_to_f32" } else { "_u64_to_f32" })?)),
            K::Double => return Ok(format!("{}({code})", need(tr, if from == K::Int64 { "_l_to_d" } else { "_u64_to_d" })?)),
            _ => {}
        }
    }
    if to == K::Double {
        match from {
            K::Float => return Ok(format!("{}({code})", need(tr, "_d_from_f32")?)),
            K::Int => return Ok(format!("{}({code})", need(tr, "_d_from_i32")?)),
            K::Uint => return Ok(format!("{}({code})", need(tr, "_d_from_u32")?)),
            K::Bool => return Ok(format!("select({DZERO}, {DONE}, {code})")),
            _ => {}
        }
    }
    if from == K::Double {
        match to {
            K::Float => return Ok(format!("{}({code})", need(tr, "_d_to_f32")?)),
            K::Int => return Ok(format!("{}({code})", need(tr, "_d_to_i32")?)),
            K::Uint => return Ok(format!("{}({code})", need(tr, "_d_to_u32")?)),
            K::Bool => return Ok(format!("!{}({code}, {DZERO})", need(tr, "_d_eq")?)),
            _ => {}
        }
    }
    Ok(format!("{}({code})", wgsl_scalar(to)))
}

/// Per-component conversion of a scalar/vector/matrix value to type t (same shape), at least one side double.
/// Vectors and matrices go through a generated helper so the operand is evaluated once.
pub fn dconvert(tr: &mut Translator, e: &EV, t: &GType) -> Result<EV> {
    dconvert_impl(tr, e, t, false)
}

/// `dconvert` of doubles to the `f32` that holds a half float, for the SPIR-V frontend, which rounds it to half itself: the
/// double goes through a single rounded to odd, so that the rounding to half that follows is the only one.
pub fn dconvert_to_half(tr: &mut Translator, e: &EV, t: &GType) -> Result<EV> {
    dconvert_impl(tr, e, t, true)
}

fn dconvert_impl(tr: &mut Translator, e: &EV, t: &GType, odd: bool) -> Result<EV> {
    let to = scalar_kind(t).unwrap_or(ScalarKind::Float);
    let from = scalar_kind(&e.ty).unwrap_or(ScalarKind::Float);
    if let GType::Scalar(_) = e.ty {
        let code = if odd { format!("{}({})", need(tr, "_w_dhodd")?, e.code) } else { conv_scalar(tr, &e.code, from, to)? };
        return Ok(ev(code, t.clone(), e.effects));
    }
    let name = format!("_dcv{}_{}_{}", if odd { "h" } else { "" }, mangle(&type_name(&e.ty)), mangle(&type_name(t)));
    let cs = components(tr, &simple_ev("v".to_string(), e.ty.clone()), &mut Vec::new())?;
    let mut conv = Vec::new();
    for c in &cs {
        conv.push(if odd { format!("{}({})", need(tr, "_w_dhodd")?, c.code) } else { conv_scalar(tr, &c.code, c.s, to)? });
    }
    let text = format!(
        "fn {name}(v: {}) -> {} {{\n  return {};\n}}",
        tr.wgsl_type(&e.ty)?,
        tr.wgsl_type(t)?,
        build(tr, t, &conv)?
    );
    tr.helper(&name, &text);
    Ok(ev(format!("{name}({})", e.code), t.clone(), e.effects))
}

fn mangle(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect()
}

/// Apply `f` component-wise. Arguments are scalars (broadcast) or have the shape of `shape`; non-double
/// arguments (bool selectors, int exponents) are accessed with their own WGSL component syntax. `f` receives the
/// translator (the TS closure captured `tr`) and the component codes of one position.
pub fn elementwise(
    tr: &mut Translator,
    shape: &GType,
    rt: &GType,
    args: &[EV],
    pre: &mut Vec<String>,
    f: &mut dyn FnMut(&mut Translator, &[String]) -> Result<String>,
) -> Result<EV> {
    let n = ncomp(shape);
    let effects = args.iter().any(|a| a.effects);
    if n == 1 && matches!(shape, GType::Scalar(_)) {
        let mut codes = Vec::new();
        for a in args {
            codes.push(tr.value(a)?.code);
        }
        let code = f(tr, &codes)?;
        return Ok(ev(code, rt.clone(), effects));
    }
    // Inline per component (a helper looping with dynamic indexing compiles slower on Mesa/LLVM drivers).
    enum Acc {
        Scalar(String),
        Comps(Vec<String>),
    }
    let mut acc = Vec::new();
    for a in args {
        let v = tr.value(a)?;
        if let GType::Scalar(_) = v.ty {
            let h = tr.hoist(&v, pre, false)?.code;
            acc.push(Acc::Scalar(h));
        } else {
            let cs = components(tr, &v, pre)?.into_iter().map(|c| c.code).collect();
            acc.push(Acc::Comps(cs));
        }
    }
    let mut comps = Vec::new();
    for i in 0..n {
        let xs: Vec<String> = acc
            .iter()
            .map(|g| match g {
                Acc::Scalar(h) => h.clone(),
                Acc::Comps(c) => c.get(i).cloned().unwrap_or_else(|| "undefined".to_string()),
            })
            .collect();
        comps.push(f(tr, &xs)?);
    }
    let code = build(tr, rt, &comps)?;
    Ok(ev(code, rt.clone(), effects))
}

/// `call(tr, fn)`: registers helper `fn_` and returns the component function `xs => fn(xs...)`.
fn call(tr: &mut Translator, fn_: &str) -> Result<Box<dyn Fn(&[String]) -> String>> {
    let name = need(tr, fn_)?;
    Ok(Box::new(move |xs: &[String]| format!("{name}({})", xs.join(", "))))
}

/// `elementwise(.., call(tr, fn))`.
fn ew_call(tr: &mut Translator, shape: &GType, rt: &GType, args: &[EV], pre: &mut Vec<String>, fn_: &str) -> Result<EV> {
    let f = call(tr, fn_)?;
    elementwise(tr, shape, rt, args, pre, &mut |_, xs| Ok(f(xs)))
}

/// NMin, NMax and NClamp (`name`: `_d_nmin`, `_d_nmax`, `_d_nclamp`) of doubles: the result is not a NaN when an operand is not.
pub fn dnan_minmax(tr: &mut Translator, name: &str, args: &[EV], pre: &mut Vec<String>) -> Result<EV> {
    let shape = args[0].ty.clone();
    ew_call(tr, &shape, &shape, args, pre, name)
}

// ---------------------------------------------------------------------------
// Operators.

/// Negation: flip the sign bit of every component.
pub fn dneg(tr: &mut Translator, v: &EV, pre: &mut Vec<String>) -> Result<EV> {
    elementwise(tr, &v.ty, &v.ty, &[v.clone()], pre, &mut |_, xs| Ok(format!("({} ^ vec2<u32>(0u, 0x80000000u))", xs[0])))
}

/// `OPFN`: operator -> helper name.
fn opfn(op: &str) -> Option<&'static str> {
    Some(match op {
        "+" => "_d_add",
        "-" => "_d_sub",
        "*" => "_d_mul",
        "/" => "_d_div",
        _ => return None,
    })
}

/// Binary operator on operands already converted to a common double scalar kind.
pub fn darith(tr: &mut Translator, op: &str, a: &EV, b: &EV, line: i64, pre: &mut Vec<String>) -> Result<EV> {
    let (ta, tb) = (&a.ty, &b.ty);
    let effects = a.effects || b.effects;
    if op == "<" || op == ">" || op == "<=" || op == ">=" {
        let lt = need(tr, if op == "<" || op == ">" { "_d_lt" } else { "_d_le" })?;
        let (x, y) = if op == "<" || op == "<=" { (&a.code, &b.code) } else { (&b.code, &a.code) };
        return Ok(ev(format!("{lt}({x}, {y})"), BOOL, effects));
    }
    let Some(fn_) = opfn(op) else {
        return tr.fail(line, format!("'{op}' is not defined for double operands"));
    };
    if op == "*" {
        if let (GType::Matrix(ma), GType::Matrix(mb)) = (ta, tb) {
            if ma.c != mb.r {
                return tr.fail(line, "matrix dimensions do not match for *");
            }
            let h = mat_mul_helper(tr, ma.c as usize, ma.r as usize, mb.c as usize)?;
            return Ok(ev(format!("{h}({}, {})", a.code, b.code), mat(mb.c, ma.r, true, false), effects));
        }
        if let (GType::Matrix(ma), GType::Vector(_, nb)) = (ta, tb) {
            if ma.c != *nb {
                return tr.fail(line, "matrix/vector dimensions do not match");
            }
            let h = mat_vec_helper(tr, ma.c as usize, ma.r as usize)?;
            return Ok(ev(format!("{h}({}, {})", a.code, b.code), vec(ScalarKind::Double, ma.r), effects));
        }
        if let (GType::Vector(_, na), GType::Matrix(mb)) = (ta, tb) {
            if *na != mb.r {
                return tr.fail(line, "vector/matrix dimensions do not match");
            }
            let h = vec_mat_helper(tr, mb.r as usize, mb.c as usize)?;
            return Ok(ev(format!("{h}({}, {})", a.code, b.code), vec(ScalarKind::Double, mb.c), effects));
        }
    }
    if matches!((ta, tb), (GType::Matrix(_), GType::Vector(..)) | (GType::Vector(..), GType::Matrix(_))) {
        return tr.fail(line, format!("'{op}' between matrix and vector"));
    }
    if let (GType::Matrix(ma), GType::Matrix(mb)) = (ta, tb) {
        if ma.c != mb.c || ma.r != mb.r {
            return tr.fail(line, "matrix dimensions must match");
        }
    }
    if let (GType::Vector(_, na), GType::Vector(_, nb)) = (ta, tb) {
        if na != nb {
            return tr.fail(line, format!("'{op}': vector size mismatch"));
        }
    }
    let shape = if matches!(ta, GType::Scalar(_)) { tb.clone() } else { ta.clone() };
    ew_call(tr, &shape, &shape, &[a.clone(), b.clone()], pre, fn_)
}

fn mat_mul_helper(tr: &mut Translator, k: usize, r: usize, c: usize) -> Result<String> {
    let name = format!("_dmm{k}{r}{c}");
    let mul = need(tr, "_d_mul")?;
    let add = need(tr, "_d_add")?;
    Ok(tr.helper(
        &name,
        &format!(
            "fn {name}(a: array<array<vec2<u32>, {r}>, {k}>, b: array<array<vec2<u32>, {k}>, {c}>) -> array<array<vec2<u32>, {r}>, {c}> {{
  var r: array<array<vec2<u32>, {r}>, {c}>;
  for (var i = 0u; i < {c}u; i = i + 1u) {{
    for (var j = 0u; j < {r}u; j = j + 1u) {{
      var s = {mul}(a[0][j], b[i][0]);
      for (var k = 1u; k < {k}u; k = k + 1u) {{ s = {add}(s, {mul}(a[k][j], b[i][k])); }}
      r[i][j] = s;
    }}
  }}
  return r;
}}"
        ),
    ))
}

fn mat_vec_helper(tr: &mut Translator, c: usize, r: usize) -> Result<String> {
    let name = format!("_dmv{c}{r}");
    let mul = need(tr, "_d_mul")?;
    let add = need(tr, "_d_add")?;
    Ok(tr.helper(
        &name,
        &format!(
            "fn {name}(a: array<array<vec2<u32>, {r}>, {c}>, v: array<vec2<u32>, {c}>) -> array<vec2<u32>, {r}> {{
  var r: array<vec2<u32>, {r}>;
  for (var j = 0u; j < {r}u; j = j + 1u) {{
    var s = {mul}(a[0][j], v[0]);
    for (var k = 1u; k < {c}u; k = k + 1u) {{ s = {add}(s, {mul}(a[k][j], v[k])); }}
    r[j] = s;
  }}
  return r;
}}"
        ),
    ))
}

fn vec_mat_helper(tr: &mut Translator, r: usize, c: usize) -> Result<String> {
    let name = format!("_dvm{r}{c}");
    let dot = dot_helper(tr, r)?;
    Ok(tr.helper(
        &name,
        &format!(
            "fn {name}(v: array<vec2<u32>, {r}>, a: array<array<vec2<u32>, {r}>, {c}>) -> array<vec2<u32>, {c}> {{
  var r: array<vec2<u32>, {c}>;
  for (var i = 0u; i < {c}u; i = i + 1u) {{ r[i] = {dot}(v, a[i]); }}
  return r;
}}"
        ),
    ))
}

fn dot_helper(tr: &mut Translator, n: usize) -> Result<String> {
    let name = format!("_ddot{n}");
    let mul = need(tr, "_d_mul")?;
    let add = need(tr, "_d_add")?;
    Ok(tr.helper(
        &name,
        &format!(
            "fn {name}(a: array<vec2<u32>, {n}>, b: array<vec2<u32>, {n}>) -> vec2<u32> {{
  var s = {mul}(a[0], b[0]);
  for (var k = 1u; k < {n}u; k = k + 1u) {{ s = {add}(s, {mul}(a[k], b[k])); }}
  return s;
}}"
        ),
    ))
}

/// == / != on double scalars, vectors and matrices (all components).
pub fn dequality_parts(tr: &mut Translator, t: &GType, a: &str, b: &str) -> Result<Vec<String>> {
    let eq = need(tr, "_d_eq")?;
    match t {
        GType::Scalar(_) => Ok(vec![format!("{eq}({a}, {b})")]),
        GType::Vector(_, n) => Ok((0..*n).map(|i| format!("{eq}({a}[{i}], {b}[{i}])")).collect()),
        GType::Matrix(m) => {
            let mut r = Vec::new();
            for c in 0..m.c {
                for j in 0..m.r {
                    r.push(format!("{eq}({a}[{c}][{j}], {b}[{c}][{j}])"));
                }
            }
            Ok(r)
        }
        _ => Err(CompileError::internal("internal: dequalityParts")),
    }
}

// ---------------------------------------------------------------------------
// Constructors.

/// GLSL constructor of a scalar/vector/matrix where the target or an argument involves doubles:
/// component lists are flattened and converted one by one.
pub fn dconstruct(tr: &mut Translator, t: &GType, args: &[EV], line: i64, pre: &mut Vec<String>) -> Result<EV> {
    let effects = args.iter().any(|a| a.effects);
    let to = scalar_kind(t).unwrap_or(ScalarKind::Float);
    if let GType::Scalar(_) = t {
        if args.len() != 1 {
            return tr.fail(line, "scalar constructor takes one argument");
        }
        let c = components(tr, &args[0], pre)?.remove(0);
        return Ok(ev(conv_scalar(tr, &c.code, c.s, to)?, t.clone(), effects));
    }
    if let GType::Vector(_, n) = t {
        if args.len() == 1 && matches!(args[0].ty, GType::Scalar(_)) {
            let v = tr.value(&args[0])?;
            let code = conv_scalar(tr, &v.code, scalar_kind(&v.ty).unwrap_or(ScalarKind::Float), to)?;
            let s = tr.hoist(&ev(code, vec(to, 1), v.effects), pre, false)?.code;
            let comps = vec![s; *n as usize];
            return Ok(ev(build(tr, t, &comps)?, t.clone(), effects));
        }
    }
    if let GType::Matrix(m) = t {
        let zero = if m.d { DZERO } else { "0.0f" };
        let one = if m.d { DONE } else { "1.0f" };
        if args.len() == 1 && matches!(args[0].ty, GType::Scalar(_)) {
            let v = tr.value(&args[0])?;
            let code = conv_scalar(tr, &v.code, scalar_kind(&v.ty).unwrap_or(ScalarKind::Float), to)?;
            let s = tr.hoist(&ev(code, vec(to, 1), v.effects), pre, false)?.code;
            let mut comps = Vec::new();
            for c in 0..m.c {
                for r in 0..m.r {
                    comps.push(if c == r { s.clone() } else { zero.to_string() });
                }
            }
            return Ok(ev(build(tr, t, &comps)?, t.clone(), effects));
        }
        if args.len() == 1 {
            if let GType::Matrix(src) = &args[0].ty {
                let src = *src;
                let cs = components(tr, &args[0], pre)?;
                let mut comps = Vec::new();
                for c in 0..m.c {
                    for r in 0..m.r {
                        if c < src.c && r < src.r {
                            let x = &cs[(c * src.r + r) as usize];
                            comps.push(conv_scalar(tr, &x.code, x.s, to)?);
                        } else {
                            comps.push(if c == r { one.to_string() } else { zero.to_string() });
                        }
                    }
                }
                return Ok(ev(build(tr, t, &comps)?, t.clone(), effects));
            }
        }
    }
    let nc = ncomp(t);
    let mut comps: Vec<String> = Vec::new();
    for a in args {
        if comps.len() >= nc {
            return tr.fail(line, format!("too many arguments to {} constructor", type_name(t)));
        }
        if matches!(t, GType::Matrix(_)) && matches!(a.ty, GType::Matrix(_)) {
            return tr.fail(line, "a matrix argument must be the only argument of a matrix constructor");
        }
        let cs = components(tr, a, pre)?;
        for c in cs {
            if comps.len() < nc {
                comps.push(conv_scalar(tr, &c.code, c.s, to)?);
            }
        }
    }
    if comps.len() < nc {
        return tr.fail(line, "not enough data provided for construction");
    }
    Ok(ev(build(tr, t, &comps)?, t.clone(), effects))
}

// ---------------------------------------------------------------------------
// Builtin functions with double arguments (signatures resolved by builtins/signatures.rs).

fn unary_fn(tr: &mut Translator, fn_: &str, a: &EV, pre: &mut Vec<String>) -> Result<EV> {
    ew_call(tr, &a.ty, &a.ty, &[a.clone()], pre, fn_)
}

fn dlength(tr: &mut Translator, a: &EV, pre: &mut Vec<String>) -> Result<String> {
    let d = ddot(tr, a, a, pre)?;
    Ok(format!("{}({d})", need(tr, "_d_sqrt")?))
}

fn ddot(tr: &mut Translator, a: &EV, b: &EV, _pre: &mut Vec<String>) -> Result<String> {
    if let GType::Scalar(_) = a.ty {
        return Ok(format!("{}({}, {})", need(tr, "_d_mul")?, a.code, b.code));
    }
    let n = match &a.ty {
        GType::Vector(_, n) => n.to_string(),
        _ => "undefined".to_string(),
    };
    let name = match &a.ty {
        GType::Vector(_, n) => dot_helper(tr, *n as usize)?,
        _ => format!("_ddot{n}"),
    };
    Ok(format!("{name}({}, {})", a.code, b.code))
}

/// `UNARY`: builtin -> helper name for the component-wise unary double builtins.
fn unary_helper(name: &str) -> Option<&'static str> {
    Some(match name {
        "abs" => "_d_abs",
        "sign" => "_d_sign",
        "floor" => "_d_floor",
        "trunc" => "_d_trunc",
        "round" => "_d_round",
        "roundEven" => "_d_roundeven",
        "ceil" => "_d_ceil",
        "fract" => "_d_fract",
        "sqrt" => "_d_sqrt",
        "inversesqrt" => "_d_inversesqrt",
        _ => return None,
    })
}

/// Emit a builtin whose resolved signature involves doubles. `args` are already converted to the parameter types
/// (`m`: the TS `Resolved`, a `Match` of signatures.rs).
pub fn emit_double_builtin(tr: &mut Translator, name: &str, m: &Match, args: &[EV], line: i64, pre: &mut Vec<String>, arg_exprs: &[Expr]) -> Result<Option<EV>> {
    let ret = m.ret.clone();
    let shape = args[0].ty.clone();
    let effects = args.iter().any(|a| a.effects);
    if let Some(u) = unary_helper(name) {
        return unary_fn(tr, u, &args[0], pre).map(Some);
    }
    let arg_expr1 = |i: usize| -> Result<&Expr> {
        arg_exprs.get(i).ok_or_else(|| CompileError::internal("internal: missing argument expression"))
    };
    match name {
        "mod" => ew_call(tr, &shape, &ret, args, pre, "_d_mod").map(Some),
        "min" => ew_call(tr, &shape, &ret, args, pre, "_d_min").map(Some),
        "max" => ew_call(tr, &shape, &ret, args, pre, "_d_max").map(Some),
        "clamp" => ew_call(tr, &shape, &ret, args, pre, "_d_clamp").map(Some),
        "fma" => ew_call(tr, &shape, &ret, args, pre, "_d_fma").map(Some),
        "mix" => {
            if scalar_kind(&args[2].ty) == Some(ScalarKind::Bool) {
                return elementwise(tr, &shape, &ret, args, pre, &mut |_, xs| Ok(format!("select({}, {}, {})", xs[0], xs[1], xs[2]))).map(Some);
            }
            ew_call(tr, &shape, &ret, args, pre, "_d_mix").map(Some)
        }
        "step" => ew_call(tr, &args[1].ty, &ret, args, pre, "_d_step").map(Some),
        "smoothstep" => ew_call(tr, &args[2].ty, &ret, args, pre, "_d_smoothstep").map(Some),
        "isnan" => ew_call(tr, &shape, &ret, args, pre, "_d_isnan").map(Some),
        "isinf" => ew_call(tr, &shape, &ret, args, pre, "_d_isinf").map(Some),
        "lessThan" => ew_call(tr, &shape, &ret, args, pre, "_d_lt").map(Some),
        "lessThanEqual" => ew_call(tr, &shape, &ret, args, pre, "_d_le").map(Some),
        "greaterThan" => elementwise(tr, &shape, &ret, args, pre, &mut |tr, xs| Ok(format!("{}({}, {})", need(tr, "_d_lt")?, xs[1], xs[0]))).map(Some),
        "greaterThanEqual" => elementwise(tr, &shape, &ret, args, pre, &mut |tr, xs| Ok(format!("{}({}, {})", need(tr, "_d_le")?, xs[1], xs[0]))).map(Some),
        "equal" => ew_call(tr, &shape, &ret, args, pre, "_d_eq").map(Some),
        "notEqual" => elementwise(tr, &shape, &ret, args, pre, &mut |tr, xs| Ok(format!("!{}({}, {})", need(tr, "_d_eq")?, xs[0], xs[1]))).map(Some),
        "ldexp" => ew_call(tr, &shape, &ret, args, pre, "_d_ldexp").map(Some),
        "packDouble2x32" => Ok(Some(ev(args[0].code.clone(), DOUBLE, effects))),
        "unpackDouble2x32" => Ok(Some(ev(args[0].code.clone(), vec(ScalarKind::Uint, 2), effects))),
        "modf" => {
            let v0 = tr.value(&args[0])?;
            let x = tr.hoist(&v0, pre, false)?;
            let w0 = unary_fn(tr, "_d_trunc", &x, pre)?;
            let whole = tr.hoist(&w0, pre, false)?;
            let frac = elementwise(tr, &shape, &ret, &[x, whole.clone()], pre, &mut |tr, xs| {
                let (a, w) = (&xs[0], &xs[1]);
                Ok(format!("{}({a}, {w})", need(tr, "_d_mfrac")?))
            })?;
            let fh = tr.hoist(&frac, pre, false)?;
            tr.assign_to(arg_expr1(1)?, &whole, pre, line)?;
            Ok(Some(fh))
        }
        "frexp" => {
            let fx = need(tr, "_d_frexp")?;
            let x = tr.value(&args[0])?;
            let cs = components(tr, &x, pre)?;
            let mut tmps = Vec::new();
            for c in &cs {
                let t = tr.fresh("t");
                pre.push(format!("let {t} = {fx}({});", c.code));
                tmps.push(t);
            }
            let it = m.arg_types.get(1).cloned().unwrap_or(GType::Void);
            let exps = match &it {
                GType::Scalar(_) => format!("{}.exp", tmps.first().cloned().unwrap_or_default()),
                GType::Vector(_, n) => format!("vec{n}<i32>({})", tmps.iter().map(|t| format!("{t}.exp")).collect::<Vec<_>>().join(", ")),
                _ => format!("vec{}<i32>({})", "undefined", tmps.iter().map(|t| format!("{t}.exp")).collect::<Vec<_>>().join(", ")),
            };
            tr.assign_to(arg_expr1(1)?, &EV::new(exps, it), pre, line)?;
            let fracs: Vec<String> = tmps.iter().map(|t| format!("{t}.fract")).collect();
            let code = build(tr, &ret, &fracs)?;
            tr.hoist(&EV::new(code, ret.clone()), pre, false).map(Some)
        }
        "length" => {
            let h = tr.hoist(&args[0], pre, false)?;
            Ok(Some(ev(dlength(tr, &h, pre)?, DOUBLE, effects)))
        }
        "distance" => {
            let d0 = darith(tr, "-", &args[0], &args[1], line, pre)?;
            let d = tr.hoist(&d0, pre, false)?;
            Ok(Some(ev(dlength(tr, &d, pre)?, DOUBLE, effects)))
        }
        "dot" => Ok(Some(ev(ddot(tr, &args[0], &args[1], pre)?, DOUBLE, effects))),
        "cross" => {
            let a = tr.hoist(&args[0], pre, false)?.code;
            let b = tr.hoist(&args[1], pre, false)?.code;
            let mul = need(tr, "_d_mul")?;
            let sub = need(tr, "_d_sub")?;
            let c = |i: usize, j: usize| format!("{sub}({mul}({a}[{i}], {b}[{j}]), {mul}({b}[{i}], {a}[{j}]))");
            Ok(Some(ev(format!("array<vec2<u32>, 3>({}, {}, {})", c(1, 2), c(2, 0), c(0, 1)), vec(ScalarKind::Double, 3), effects)))
        }
        "normalize" => {
            let x = tr.hoist(&args[0], pre, false)?;
            let l = dlength(tr, &x, pre)?;
            let len = tr.hoist(&EV::new(l, DOUBLE), pre, false)?;
            darith(tr, "/", &x, &len, line, pre).map(Some)
        }
        "faceforward" => {
            let nn = tr.hoist(&args[0], pre, false)?;
            let d = ddot(tr, &args[2], &args[1], pre)?;
            let n0 = dneg(tr, &nn, pre)?;
            let neg = tr.hoist(&n0, pre, false)?;
            let tmp = tr.fresh("t");
            let lt = need(tr, "_d_lt")?;
            pre.push(format!("var {tmp} = {};", neg.code));
            pre.push(format!("if ({lt}({d}, {DZERO})) {{ {tmp} = {}; }}", nn.code));
            Ok(Some(simple_ev(tmp, ret)))
        }
        "reflect" => {
            let i = tr.hoist(&args[0], pre, false)?;
            let nn = tr.hoist(&args[1], pre, false)?;
            let dd = ddot(tr, &nn, &i, pre)?;
            let d = tr.hoist(&EV::new(dd, DOUBLE), pre, false)?;
            let mul = need(tr, "_d_mul")?;
            let two = tr.hoist(&EV::new(format!("{mul}({}, {})", dconst(2.0), d.code), DOUBLE), pre, false)?;
            let s0 = darith(tr, "*", &two, &nn, line, pre)?;
            let s = tr.hoist(&s0, pre, false)?;
            darith(tr, "-", &i, &s, line, pre).map(Some)
        }
        "refract" => {
            let i = tr.hoist(&args[0], pre, false)?;
            let nn = tr.hoist(&args[1], pre, false)?;
            let eta = tr.hoist(&args[2], pre, false)?;
            let mul = need(tr, "_d_mul")?;
            let sub = need(tr, "_d_sub")?;
            let add = need(tr, "_d_add")?;
            let dd = ddot(tr, &nn, &i, pre)?;
            let d = tr.hoist(&EV::new(dd, DOUBLE), pre, false)?;
            let k0 = EV::new(format!("{sub}({DONE}, {mul}({mul}({}, {}), {sub}({DONE}, {mul}({}, {}))))", eta.code, eta.code, d.code, d.code), DOUBLE);
            let k = tr.hoist(&k0, pre, false)?;
            let sq = need(tr, "_d_sqrt")?;
            let f0 = EV::new(format!("{add}({mul}({}, {}), {sq}({}))", eta.code, d.code, k.code), DOUBLE);
            let f = tr.hoist(&f0, pre, false)?;
            let r1 = darith(tr, "*", &eta, &i, line, pre)?;
            let r2 = darith(tr, "*", &f, &nn, line, pre)?;
            let r2h = tr.hoist(&r2, pre, false)?;
            let r = darith(tr, "-", &r1, &r2h, line, pre)?;
            let tmp = tr.fresh("t");
            let lt = need(tr, "_d_lt")?;
            pre.push(format!("var {tmp}: {};", tr.wgsl_type(&ret)?));
            pre.push(format!("if (!{lt}({}, {DZERO})) {{ {tmp} = {}; }}", k.code, r.code));
            Ok(Some(simple_ev(tmp, ret)))
        }
        "matrixCompMult" => ew_call(tr, &ret, &ret, args, pre, "_d_mul").map(Some),
        "outerProduct" => {
            let mm = as_mat(&ret)?;
            let c = tr.hoist(&args[0], pre, false)?.code;
            let r = tr.hoist(&args[1], pre, false)?.code;
            let mul = need(tr, "_d_mul")?;
            let mut comps = Vec::new();
            for i in 0..mm.c {
                for j in 0..mm.r {
                    comps.push(format!("{mul}({c}[{j}], {r}[{i}])"));
                }
            }
            Ok(Some(ev(build(tr, &ret, &comps)?, ret.clone(), effects)))
        }
        "transpose" => {
            let a = as_mat(&args[0].ty)?;
            let h = tr.hoist(&args[0], pre, false)?.code;
            let tt = mat(a.r, a.c, true, false);
            let mut comps = Vec::new();
            for i in 0..a.r {
                for j in 0..a.c {
                    comps.push(format!("{h}[{j}][{i}]"));
                }
            }
            Ok(Some(ev(build(tr, &tt, &comps)?, tt.clone(), effects)))
        }
        "determinant" => {
            let a = as_mat(&args[0].ty)?;
            let h = det_helper(tr, a.c as usize)?;
            Ok(Some(ev(format!("{h}({})", args[0].code), DOUBLE, effects)))
        }
        "inverse" => {
            let a = as_mat(&args[0].ty)?;
            let h = inverse_helper(tr, a.c as usize)?;
            Ok(Some(ev(format!("{h}({})", args[0].code), args[0].ty.clone(), effects)))
        }
        _ => Ok(None),
    }
}

/// Determinant expression of an n x n matrix given an element accessor e(column, row): Laplace expansion along the
/// first row, det2(a, b, c, d) = a * d - c * b (the operation order of the GL CTS reference, so that e.g. singular
/// matrices give an exact zero like the reference does).
fn det_expr(tr: &mut Translator, n: usize, e: &dyn Fn(usize, usize) -> String) -> Result<String> {
    let mul = need(tr, "_d_mul")?;
    let sub = need(tr, "_d_sub")?;
    let add = need(tr, "_d_add")?;
    if n == 1 {
        return Ok(e(0, 0));
    }
    if n == 2 {
        return Ok(format!("{sub}({mul}({}, {}), {mul}({}, {}))", e(0, 0), e(1, 1), e(0, 1), e(1, 0)));
    }
    let mut acc = String::new();
    for k in 0..n {
        // Minor without column k and row 0.
        let minor = det_expr(tr, n - 1, &|c, r| e(if c < k { c } else { c + 1 }, r + 1))?;
        let term = format!("{mul}({}, {minor})", e(k, 0));
        acc = if k == 0 { term } else { format!("{}({acc}, {term})", if k & 1 == 1 { &sub } else { &add }) };
    }
    Ok(acc)
}

/// Determinant of a dmatN.
fn det_helper(tr: &mut Translator, n: usize) -> Result<String> {
    let name = format!("_ddet{n}");
    let t = format!("array<array<vec2<u32>, {n}>, {n}>");
    let body = det_expr(tr, n, &|c, r| format!("m[{c}][{r}]"))?;
    Ok(tr.helper(&name, &format!("fn {name}(m: {t}) -> vec2<u32> {{\n  return {body};\n}}")))
}

/// Inverse of a dmatN: adjugate (transposed cofactors) times 1 / determinant, like the GL CTS reference.
/// dmat4 cofactors are computed in a loop over the 16 minors (one inlined 3x3 determinant instead of 16).
fn inverse_helper(tr: &mut Translator, n: usize) -> Result<String> {
    let mul = need(tr, "_d_mul")?;
    let div = need(tr, "_d_div")?;
    let name = format!("_dinv{n}");
    let t = format!("array<array<vec2<u32>, {n}>, {n}>");
    let mut lines: Vec<String> = vec![format!("fn {name}(m: {t}) -> {t} {{")];
    if n <= 3 {
        let det = det_helper(tr, n)?;
        lines.push(format!("  let id = {div}({DONE}, {det}(m));"));
        // inverse[c][r] = (-1)^(c+r) * minor(without column r, without row c) / det
        let mut cols = Vec::new();
        for c in 0..n {
            let mut rows = Vec::new();
            for r in 0..n {
                let minor = det_expr(tr, n - 1, &|cc, rr| format!("m[{}][{}]", if cc < r { cc } else { cc + 1 }, if rr < c { rr } else { rr + 1 }))?;
                let cf = if (c + r) & 1 == 1 { format!("({minor} ^ vec2<u32>(0u, 0x80000000u))") } else { minor };
                rows.push(format!("{mul}({cf}, id)"));
            }
            cols.push(format!("array<vec2<u32>, {n}>({})", rows.join(", ")));
        }
        lines.push(format!("  return {t}({});", cols.join(", ")));
        lines.push("}".to_string());
    } else {
        // The 16 cofactors in a loop (one 3x3 determinant), and the determinant from the first row's cofactors
        // (the Laplace expansion detExpr uses, with the same operation order): a separate 4x4 determinant would
        // inline four more 3x3 determinants, and driver compilers inline every emulated double operation.
        let det3 = det_helper(tr, n - 1)?;
        let add = need(tr, "_d_add")?;
        let s = format!("array<array<vec2<u32>, {}>, {}>", n - 1, n - 1);
        let (nn, n1, n2) = (n, n - 1, n * n);
        lines.push(format!("  var r: {t};"));
        lines.push(format!("  for (var k = 0u; k < {n2}u; k = k + 1u) {{"));
        lines.push(format!("    let c = k / {nn}u;"));
        lines.push(format!("    let w = k % {nn}u;"));
        lines.push(format!("    var s: {s};"));
        lines.push(format!("    for (var cc = 0u; cc < {n1}u; cc = cc + 1u) {{"));
        lines.push(format!("      for (var rr = 0u; rr < {n1}u; rr = rr + 1u) {{"));
        lines.push("        s[cc][rr] = m[cc + select(0u, 1u, cc >= w)][rr + select(0u, 1u, rr >= c)];".to_string());
        lines.push("      }".to_string());
        lines.push("    }".to_string());
        lines.push(format!("    var cf = {det3}(s);"));
        lines.push("    if (((c + w) & 1u) == 1u) { cf = cf ^ vec2<u32>(0u, 0x80000000u); }".to_string());
        lines.push("    r[c][w] = cf;".to_string());
        lines.push("  }".to_string());
        lines.push(format!("  var det = {mul}(m[0][0], r[0][0]);"));
        lines.push(format!("  for (var w = 1u; w < {nn}u; w = w + 1u) {{ det = {add}(det, {mul}(m[w][0], r[0][w])); }}"));
        lines.push(format!("  let id = {div}({DONE}, det);"));
        lines.push(format!("  for (var k = 0u; k < {n2}u; k = k + 1u) {{ r[k / {nn}u][k % {nn}u] = {mul}(r[k / {nn}u][k % {nn}u], id); }}"));
        lines.push("  return r;".to_string());
        lines.push("}".to_string());
    }
    Ok(tr.helper(&name, &lines.join("\n")))
}
