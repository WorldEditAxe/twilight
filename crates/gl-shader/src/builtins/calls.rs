//! `emit_builtin_call` and its arithmetic / atomic helpers. Ports `src/glsl/builtins/calls.ts`.

use std::sync::LazyLock;

use regex::Regex;

use crate::ast::{Expr, ExprKind};
use crate::consteval::fold_builtin_call;
use crate::error::{CompileError, Result};
use crate::fp64::emit_double_builtin;
use crate::int64::emit_int64_builtin;
use crate::subgroup::{emit_subgroup, is_subgroup_function};
use crate::translator::symbols::{Storage, EV};
use crate::translator::util::{const_code, indent, parenthesize};
use crate::translator::Translator;
use crate::types::{
    is_double_type, is_float_kind, is_half_type, is_int64_type, mat, scalar_kind, type_name, vec, with_scalar, GType, MatrixType, SamplerDim,
    ScalarKind, BOOL, FLOAT, VOID,
};

use super::signatures::{ext_builtin, is_special, legacy_texture_function, renamed, resolve, HALF_NATIVE};
pub use super::calls_wide::emit_wide_atomic;
use super::texture_dyn::DynManual;
use super::special::{emit_special, legacy_shadow_result, samples_identical};

const XYZW: [&str; 4] = ["x", "y", "z", "w"];

static RE_SWIZZLE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^([xyzw]{1,4}|[rgba]{1,4}|[stpq]{1,4})$").unwrap());
static RE_LOD_EXT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^texture(2D|2DProj|Cube)(Lod|Grad)EXT$").unwrap());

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

/// A matrix type that the TS casts (`as Extract<GType, { k: 'matrix' }>`).
fn as_mat(t: &GType) -> Result<MatrixType> {
    match t {
        GType::Matrix(m) => Ok(*m),
        _ => Err(CompileError::internal(format!("internal: expected a matrix, got {}", type_name(t)))),
    }
}

/// `args[i]` where the TS would read `undefined` (and throw a TypeError further on).
fn arg_at<T>(v: &[T], i: usize) -> Result<&T> {
    v.get(i).ok_or_else(|| CompileError::internal("Cannot read properties of undefined"))
}

/// The interpolant of interpolateAt* must be a shader input (or an element / member of one); component
/// selection is allowed since GLSL 4.40 (GLSL 4.60 section 8.13.2, ARB_gpu_shader5).
fn check_interpolant(tr: &mut Translator, name: &str, a: &EV, e: &Expr, line: i64) -> Result<()> {
    let mut x = e;
    let mut swizzle = false;
    let mut field = false;
    loop {
        match &x.kind {
            ExprKind::Index { base, .. } => {
                x = base;
            }
            ExprKind::Member { base, name: mname } => {
                if RE_SWIZZLE.is_match(mname) && matches!(base.kind, ExprKind::Ident(_)) {
                    if let Some(r) = &a.root {
                        if matches!(r.borrow().ty, GType::Vector(..) | GType::Scalar(_)) {
                            swizzle = true;
                        }
                    }
                }
                if !swizzle {
                    field = true;
                }
                x = base;
            }
            _ => break,
        }
    }
    let root = a.root.clone();
    let root_is_input = root.as_ref().map(|r| r.borrow().storage == Storage::Input).unwrap_or(false);
    if !matches!(x.kind, ExprKind::Ident(_)) || root.is_none() || !root_is_input {
        return tr.fail(line, format!("{name}: the interpolant must be a shader input"));
    }
    // ESSL 3.20 section 8.13: not a structure member (input block members are interpolants).
    let (rt_is_struct, has_iface) = match &root {
        Some(r) => {
            let r = r.borrow();
            let rt = if let GType::Array(..) = r.ty { array_leaf_type(&r.ty) } else { r.ty.clone() };
            (matches!(rt, GType::Struct(_)), r.iface.is_some())
        }
        None => (false, false),
    };
    if tr.es_version != 0 && field && has_iface && rt_is_struct {
        return tr.fail(line, format!("{name}: the interpolant cannot be a structure member"));
    }
    if swizzle && tr.es_version == 0 && tr.glsl_version() < 440 {
        return tr.fail(line, format!("{name}: component selection of the interpolant requires GLSL 4.40"));
    }
    // ESSL 3.20 section 8.13: no swizzles of the interpolant.
    if swizzle && tr.es_version != 0 {
        return tr.fail(line, format!("{name}: the interpolant cannot be swizzled"));
    }
    Ok(())
}

/// The element type of (nested) arrays.
fn array_leaf_type(t: &GType) -> GType {
    let mut t = t;
    while let GType::Array(of, _) = t {
        t = of;
    }
    t.clone()
}

/// `splat(i)` of emitBuiltinCall: a scalar argument of a vector overload as a vector.
fn splat(tr: &Translator, args: &[EV], c: &[String], n: usize, i: usize) -> Result<String> {
    if let GType::Scalar(s) = &args[i].ty {
        if n > 1 {
            return Ok(format!("{}({})", tr.wgsl_type(&vec(*s, n as u32))?, c[i]));
        }
    }
    Ok(c[i].clone())
}

/// Emit a builtin call. Returns None when no overload matches.
pub fn emit_builtin_call(tr: &mut Translator, name: &str, raw_args: &[EV], line: i64, pre: &mut Vec<String>, arg_exprs: &[Expr]) -> Result<Option<EV>> {
    // ESSL 3.10: functions of the Android extension pack extensions (core in ESSL 3.20).
    if name == "fma" || name == "textureGatherOffsets" {
        tr.require_es_extension(&["GL_EXT_gpu_shader5", "GL_OES_gpu_shader5"], &format!("{name}()"), line)?;
    }
    if name.starts_with("imageAtomic") {
        tr.require_es_extension(&["GL_OES_shader_image_atomic"], &format!("{name}()"), line)?;
    }
    // ESSL 1.00: the EXT_shader_texture_lod lookups need the extension enabled (also in WebGL 1).
    if tr.es_version == 100 && RE_LOD_EXT.is_match(name) && !tr.es_ext_enabled.contains("GL_EXT_shader_texture_lod") {
        return tr.fail(line, format!("'{name}' requires #extension GL_EXT_shader_texture_lod"));
    }
    if let Some(di) = raw_args.iter().position(|a| a.dyn_index.is_some()) {
        return emit_dynamic_opaque(tr, name, raw_args, di, line, pre, arg_exprs);
    }
    if name == "textureSamplesIdenticalEXT" {
        return samples_identical(tr, raw_args, line, pre).map(Some);
    }
    // GL_NV_compute_shader_derivatives: implicit-LOD lookups of compute shaders as gradient lookups with the
    // coordinates' derivatives (a bias scales the gradients by 2^bias: the same level of detail).
    let legacy = legacy_texture_function(name);
    let lname: &str = match legacy {
        Some(l) if l.modern == "texture" || l.modern == "textureProj" => l.modern,
        _ => name,
    };
    if ["texture", "textureOffset", "textureProj", "textureProjOffset"].contains(&lname)
        && tr.compute_derivatives()
        && matches!(raw_args.first().map(|a| &a.ty), Some(GType::Sampler(_)))
        && raw_args.len() >= 2
    {
        let GType::Sampler(st) = &raw_args[0].ty else { return Ok(None) };
        let st = *st;
        let cs: usize = match st.dim {
            SamplerDim::D1 => 1,
            SamplerDim::D3 | SamplerDim::Cube => 3,
            _ => 2,
        };
        let n_off: usize = if lname.ends_with("Offset") { 1 } else { 0 };
        let extra: usize = if st.shadow && st.dim == SamplerDim::Cube && st.arrayed { 1 } else { 0 };
        if !st.ms && st.dim != SamplerDim::Buffer && st.dim != SamplerDim::Rect && extra == 0 {
            let v1 = tr.value(&raw_args[1])?;
            let mut p = tr.hoist(&v1, pre, false)?;
            if lname.starts_with("textureProj") {
                // Projected coordinates (and reference): divided by the last component.
                let m = if let GType::Vector(_, m) = &p.ty { *m as usize } else { 1 };
                let q = format!("{}.{}", p.code, XYZW[m - 1]);
                let mut c: Vec<String> = (0..cs).map(|i| format!("{}.{} / {q}", p.code, &"xyz"[i..i + 1])).collect();
                if st.shadow {
                    if cs == 1 {
                        c.push("0.0f".to_string());
                    }
                    c.push(format!("{}.z / {q}", p.code));
                }
                // (A 1D lookup divides one coordinate: a scalar, there is no vec1 in WGSL.)
                let pc = if c.len() == 1 {
                    EV::new(format!("({})", c[0]), FLOAT)
                } else {
                    EV::new(format!("vec{}<f32>({})", c.len(), c.join(", ")), vec(ScalarKind::Float, c.len() as u32))
                };
                p = tr.hoist(&pc, pre, false)?;
            }
            let n = if let GType::Vector(_, n) = &p.ty { *n as usize } else { 1 };
            let ccode = if cs == n {
                p.code.clone()
            } else if cs == 1 {
                format!("{}.x", p.code)
            } else {
                format!("{}.{}", p.code, &"xyz"[..cs])
            };
            let c = EV::new(ccode, vec(ScalarKind::Float, cs as u32));
            let scale = match raw_args.get(2 + n_off + extra) {
                Some(b) => format!("exp2({})", tr.coerce(b, &FLOAT, line)?.code),
                None => String::new(),
            };
            let g = |tr: &mut Translator, axis: char, pre: &mut Vec<String>| -> Result<EV> {
                let d = tr.compute_derivative(&c, axis, false, pre)?;
                Ok(if !scale.is_empty() { EV::new(format!("({} * {scale})", d.code), d.ty) } else { d })
            };
            let mut gargs: Vec<EV> = vec![raw_args[0].clone(), p.clone()];
            if extra != 0 {
                gargs.push(arg_at(raw_args, 2)?.clone());
            }
            let gx = g(tr, 'x', pre)?;
            let gy = g(tr, 'y', pre)?;
            gargs.push(gx);
            gargs.push(gy);
            if n_off != 0 {
                gargs.push(arg_at(raw_args, 2 + extra)?.clone());
            }
            let r = emit_builtin_call(tr, if n_off != 0 { "textureGradOffset" } else { "textureGrad" }, &gargs, line, pre, arg_exprs)?;
            return match legacy {
                Some(l) if l.shadow => legacy_shadow_result(tr, r, &raw_args[0], pre),
                _ => Ok(r),
            };
        }
    }
    if is_special(name) {
        return emit_special(tr, name, raw_args, line, pre, arg_exprs);
    }
    if is_subgroup_function(name) {
        return emit_subgroup(tr, name, raw_args, line, pre);
    }
    // GL_AMD_gpu_shader_half_float: the genF16Type overload of a float built-in (every floating-point argument half) is
    // computed in float and rounded to half (exact for the correctly rounded operations, at least as accurate otherwise).
    if !HALF_NATIVE.contains(&name)
        && raw_args.iter().any(|a| is_half_type(&a.ty))
        && raw_args.iter().all(|a| !is_float_kind(scalar_kind(&a.ty)) || is_half_type(&a.ty))
    {
        let to_float = |t: &GType| -> GType {
            match t {
                GType::Matrix(m) => mat(m.c, m.r, false, false),
                _ => with_scalar(t, ScalarKind::Float),
            }
        };
        let mut conv: Vec<EV> = Vec::new();
        for a in raw_args {
            if is_half_type(&a.ty) {
                let mut c = tr.convert(a, &to_float(&a.ty))?;
                c.lvalue = a.lvalue;
                c.root = a.root.clone();
                conv.push(c);
            } else {
                conv.push(a.clone());
            }
        }
        let r = emit_builtin_call(tr, name, &conv, line, pre, arg_exprs)?;
        let Some(r) = r else { return Ok(None) };
        if matches!(r.ty, GType::Void) || scalar_kind(&r.ty) != Some(ScalarKind::Float) {
            return Ok(Some(r));
        }
        let target = match &r.ty {
            GType::Matrix(m) => mat(m.c, m.r, false, true),
            t => with_scalar(t, ScalarKind::Float16),
        };
        return tr.convert(&r, &target).map(Some);
    }
    if name.starts_with("interpolateAt") && !arg_exprs.is_empty() && tr.glsl_source {
        check_interpolant(tr, name, &raw_args[0], &arg_exprs[0], line)?;
    }
    let Some(m) = resolve(name, raw_args) else { return Ok(None) };
    let ret = m.ret.clone();
    // Convert inputs.
    let mut args: Vec<EV> = Vec::new();
    for (i, a) in raw_args.iter().enumerate() {
        if m.sig.args.get(i).map(|s| s.starts_with('o')).unwrap_or(false) {
            args.push(a.clone());
        } else {
            args.push(tr.coerce(a, arg_at(&m.arg_types, i)?, line)?);
        }
    }
    // Overloads newer than the shader's language version (checked before constant folding).
    // fma(double) is also part of GL_ARB_gpu_shader_fp64.
    if name == "fma" || name.starts_with("interpolateAt") {
        let also: &[&str] = if name == "fma" && scalar_kind(&ret) == Some(ScalarKind::Double) { &["GL_ARB_gpu_shader_fp64"] } else { &[] };
        tr.gs5_feature(&format!("{name}()"), line, also)?;
    }
    if name.starts_with("interpolateAt") {
        tr.require_es_extension(&["GL_OES_shader_multisample_interpolation"], &format!("{name}()"), line)?;
    }
    if let Some(req) = ext_builtin(name) {
        if tr.glsl_source && !req.iter().any(|x| tr.extension_enabled(x)) {
            return tr.fail(line, format!("'{name}' requires {}", req[0]));
        }
    }
    if name == "mix" && m.sig.args.get(2).map(|s| s == "B").unwrap_or(false) && !["F", "D", "X", "Y"].contains(&m.sig.args[0].as_str()) {
        let ok = if tr.es_version != 0 {
            tr.es_version >= 310 || tr.es_ext_enabled.contains("GL_EXT_shader_integer_mix")
        } else {
            tr.glsl_version() >= 450 || tr.extension_enabled("GL_EXT_shader_integer_mix")
        };
        if !ok {
            return tr.fail(line, "mix() with integer or bool operands requires GLSL 4.50 / ESSL 3.10 or GL_EXT_shader_integer_mix");
        }
    }
    // Constant expressions may call built-ins (GLSL 4.60 §4.3.3); functions with out parameters never fold.
    if !args.is_empty() && args.iter().all(|a| a.const_val.is_some()) && !m.sig.args.iter().any(|t| t.starts_with('o')) {
        let consts: Vec<_> = args.iter().filter_map(|a| a.const_val.clone()).collect();
        if let Some(cv) = fold_builtin_call(name, &consts, &ret) {
            let code = const_code(&cv, &|t| tr.wgsl_type(t))?;
            let mut r = EV::new(code, cv.ty.clone());
            r.simple = true;
            r.const_val = Some(cv);
            return Ok(Some(r));
        }
    }
    if is_int64_type(&ret) || m.arg_types.iter().any(is_int64_type) {
        if let Some(r) = emit_int64_builtin(tr, name, &ret, &args, pre)? {
            return Ok(Some(r));
        }
    }
    if is_double_type(&ret) || m.arg_types.iter().any(is_double_type) {
        return emit_double_builtin(tr, name, &m, &args, line, pre, arg_exprs);
    }
    let c: Vec<String> = args.iter().map(|a| a.code.clone()).collect();
    let n = m.n as usize;
    let effects = args.iter().any(|a| a.effects);
    let r = |code: String| ev(code, ret.clone(), effects);
    let is_frag = tr.stage == crate::translator::stage_types::ShaderStage::Fragment;
    let arg_expr = |i: usize| -> Result<&Expr> { arg_at(arg_exprs, i) };

    match name {
        "atan" => return Ok(Some(r(if args.len() == 2 { format!("atan2({}, {})", c[0], c[1]) } else { format!("atan({})", c[0]) }))),
        "mod" => {
            let x = tr.hoist(&args[0], pre, false)?;
            let mut a1 = args[1].clone();
            a1.code = splat(tr, &args, &c, n, 1)?;
            let y = tr.hoist(&a1, pre, false)?;
            return Ok(Some(r(format!("({} - {} * floor({} / {}))", x.code, y.code, x.code, y.code))));
        }
        "modf" => {
            let t = tr.fresh("t");
            pre.push(format!("let {t} = modf({});", c[0]));
            tr.assign_to(arg_expr(1)?, &EV::new(format!("{t}.whole"), ret.clone()), pre, line)?;
            return Ok(Some(EV::new(format!("{t}.fract"), ret.clone())));
        }
        "frexp" => {
            let t = tr.fresh("t");
            pre.push(format!("let {t} = frexp({});", c[0]));
            tr.assign_to(arg_expr(1)?, &EV::new(format!("{t}.exp"), arg_at(&m.arg_types, 1)?.clone()), pre, line)?;
            return Ok(Some(EV::new(format!("{t}.fract"), ret.clone())));
        }
        "min" | "max" => {
            if scalar_kind(&ret) == Some(ScalarKind::Float) {
                let f = nan_aware_min_max(tr, name, n)?;
                return Ok(Some(r(format!("{f}({}, {})", c[0], splat(tr, &args, &c, n, 1)?))));
            }
            return Ok(Some(r(format!("{name}({}, {})", c[0], splat(tr, &args, &c, n, 1)?))));
        }
        "helperInvocationEXT" => {
            let h = match tr.helper_invocation_code()? {
                Some(h) if !h.is_empty() => h,
                _ => return tr.fail(line, "helperInvocationEXT() is only available in fragment shaders"),
            };
            let d = tr.demoted_flag();
            return Ok(Some(EV::new(format!("({h} || {d})"), BOOL)));
        }
        "packFloat2x16" => return Ok(Some(r(format!("pack2x16float(vec2<f32>({}))", c[0])))),
        "unpackFloat2x16" => return Ok(Some(r(format!("vec2<f16>(unpack2x16float({}))", c[0])))),
        "clockARB" | "clock2x32ARB" | "clock2x32EXT" | "clockRealtimeEXT" | "clockRealtime2x32EXT" => {
            let f = tr.helper(
                "_w_clock",
                "var<private> _w_clk: vec2<u32>;\nfn _w_clock() -> vec2<u32> {\n  _w_clk.x = _w_clk.x + 1u;\n  if (_w_clk.x == 0u) { _w_clk.y = _w_clk.y + 1u; }\n  return _w_clk;\n}",
            );
            return Ok(Some(ev(format!("{f}()"), ret.clone(), true)));
        }
        // GL_ARB_shader_ballot: WGSL subgroup operations (only bits of subgroups up to 64 invocations).
        // (A device without subgroups: every invocation is a subgroup of its own, as the extension allows.)
        "ballotARB" if tr.opts.features.no_subgroups => return Ok(Some(r(format!("vec2<u32>(select(0u, 1u, {}), 0u)", c[0])))),
        "readInvocationARB" | "readFirstInvocationARB" if tr.opts.features.no_subgroups => return Ok(Some(r(format!("({})", c[0])))),
        "ballotARB" => {
            tr.use_subgroups();
            return Ok(Some(r(format!("subgroupBallot({}).xy", c[0]))));
        }
        "readInvocationARB" => {
            tr.use_subgroups();
            return Ok(Some(r(format!("subgroupShuffle({}, {})", c[0], c[1]))));
        }
        "readFirstInvocationARB" => {
            tr.use_subgroups();
            return Ok(Some(r(format!("subgroupBroadcastFirst({})", c[0]))));
        }
        // GL_INTEL_shader_integer_functions2.
        "countLeadingZeros" | "countTrailingZeros" => return Ok(Some(r(format!("{name}({})", c[0])))),
        "absoluteDifference" => {
            let x = tr.hoist(&args[0], pre, false)?.code;
            let y = tr.hoist(&args[1], pre, false)?.code;
            let ut = tr.wgsl_type(&vec(ScalarKind::Uint, n as u32))?;
            return Ok(Some(if scalar_kind(&args[0].ty) == Some(ScalarKind::Int) {
                r(format!("(bitcast<{ut}>(max({x}, {y})) - bitcast<{ut}>(min({x}, {y})))"))
            } else {
                r(format!("(max({x}, {y}) - min({x}, {y}))"))
            }));
        }
        "addSaturate" | "subtractSaturate" => {
            let x = tr.hoist(&args[0], pre, false)?.code;
            let y = tr.hoist(&args[1], pre, false)?.code;
            let t = tr.wgsl_type(&ret)?;
            let add = name == "addSaturate";
            if scalar_kind(&ret) == Some(ScalarKind::Uint) {
                return Ok(Some(r(if add {
                    format!("select({x} + {y}, {t}(0xffffffffu), {x} + {y} < {x})")
                } else {
                    format!("select({x} - {y}, {t}(0u), {y} > {x})")
                })));
            }
            let s = tr.hoist(&EV::new(format!("{x} {} {y}", if add { "+" } else { "-" }), ret.clone()), pre, false)?.code;
            let ovf = if add { format!("(({x} ^ {s}) & ({y} ^ {s})) < {t}(0i)") } else { format!("(({x} ^ {y}) & ({x} ^ {s})) < {t}(0i)") };
            return Ok(Some(r(format!("select({s}, select({t}(2147483647i), {t}(i32(-2147483647) - 1i), {x} < {t}(0i)), {ovf})"))));
        }
        "average" | "averageRounded" => {
            let x = tr.hoist(&args[0], pre, false)?.code;
            let y = tr.hoist(&args[1], pre, false)?.code;
            let t = tr.wgsl_type(&ret)?;
            let one = if scalar_kind(&ret) == Some(ScalarKind::Uint) { format!("{t}(1u)") } else { format!("{t}(1i)") };
            let sh = if n > 1 { format!("vec{n}<u32>(1u)") } else { "1u".to_string() };
            return Ok(Some(r(format!("(({x} >> {sh}) + ({y} >> {sh}) + (({x} {} {y}) & {one}))", if name == "average" { "&" } else { "|" }))));
        }
        "multiply32x16" => {
            let t = tr.wgsl_type(&ret)?;
            if scalar_kind(&ret) == Some(ScalarKind::Uint) {
                return Ok(Some(r(format!("({} * ({} & {t}(0xffffu)))", c[0], c[1]))));
            }
            let sh = if n > 1 { format!("vec{n}<u32>(16u)") } else { "16u".to_string() };
            return Ok(Some(r(format!("({} * (({} << {sh}) >> {sh}))", c[0], c[1]))));
        }
        // GL_AMD_shader_trinary_minmax.
        "min3" => return Ok(Some(r(format!("min(min({}, {}), {})", c[0], c[1], c[2])))),
        "max3" => return Ok(Some(r(format!("max(max({}, {}), {})", c[0], c[1], c[2])))),
        "mid3" => {
            let x = tr.hoist(&args[0], pre, false)?.code;
            let y = tr.hoist(&args[1], pre, false)?.code;
            return Ok(Some(r(format!("max(min({x}, {y}), min(max({x}, {y}), {}))", c[2]))));
        }
        "clamp" => {
            if scalar_kind(&ret) == Some(ScalarKind::Float) {
                let mn = nan_aware_min_max(tr, "min", n)?;
                let mx = nan_aware_min_max(tr, "max", n)?;
                return Ok(Some(r(format!("{mn}({mx}({}, {}), {})", c[0], splat(tr, &args, &c, n, 1)?, splat(tr, &args, &c, n, 2)?))));
            }
            return Ok(Some(r(format!("clamp({}, {}, {})", c[0], splat(tr, &args, &c, n, 1)?, splat(tr, &args, &c, n, 2)?))));
        }
        "mix" => {
            if scalar_kind(&args[2].ty) == Some(ScalarKind::Bool) {
                return Ok(Some(r(format!("select({}, {}, {})", c[0], c[1], c[2]))));
            }
            return Ok(Some(r(format!("mix({}, {}, {})", c[0], c[1], c[2]))));
        }
        "sign" if scalar_kind(&args[0].ty) == Some(ScalarKind::Float) => {
            // Comparisons instead of the sign() built-in: NVIDIA returned 0 for a run-time infinity (piglit glsl-1.30
            // isinf-and-isnan sign(-exp(1000.0))). Zero returns x itself so sign(-0.0) stays -0.0 (dEQP-GLES3
            // shadercommonfunction common.sign.*).
            let x = tr.hoist(&args[0], pre, false)?;
            let t = tr.wgsl_type(&ret)?;
            return Ok(Some(r(format!("select(select({}, {t}(-1.0f), {} < {t}(0.0f)), {t}(1.0f), {} > {t}(0.0f))", x.code, x.code, x.code))));
        }
        "step" => return Ok(Some(r(format!("step({}, {})", splat(tr, &args, &c, n, 0)?, c[1])))),
        "smoothstep" => return Ok(Some(r(format!("smoothstep({}, {}, {})", splat(tr, &args, &c, n, 0)?, splat(tr, &args, &c, n, 1)?, c[2])))),
        "isnan" | "isinf" => {
            let u = if n > 1 { format!("vec{n}<u32>") } else { "u32".to_string() };
            let mask = if n > 1 { format!("{u}(0x7fffffffu)") } else { "0x7fffffffu".to_string() };
            let bits = format!("(bitcast<{u}>({}) & {mask})", c[0]);
            let inf = if n > 1 { format!("{u}(0x7f800000u)") } else { "0x7f800000u".to_string() };
            return Ok(Some(r(if name == "isnan" { format!("({bits} > {inf})") } else { format!("({bits} == {inf})") })));
        }
        "floatBitsToInt" | "floatBitsToUint" | "intBitsToFloat" | "uintBitsToFloat" => {
            return Ok(Some(r(format!("bitcast<{}>({})", tr.wgsl_type(&ret)?, c[0]))));
        }
        "length" => return Ok(Some(r(format!("length({})", c[0])))),
        "distance" => return Ok(Some(r(format!("distance({}, {})", c[0], c[1])))),
        "dot" => return Ok(Some(r(if n == 1 { format!("({} * {})", c[0], c[1]) } else { format!("dot({}, {})", c[0], c[1]) }))),
        "normalize" => return Ok(Some(r(if n == 1 { format!("sign({})", c[0]) } else { format!("normalize({})", c[0]) }))),
        "faceforward" => {
            if n == 1 {
                return Ok(Some(r(format!("select(-{}, {}, ({} * {}) < 0.0f)", parenthesize(&c[0]), c[0], c[2], c[1]))));
            }
            return Ok(Some(r(format!("faceForward({}, {}, {})", c[0], c[1], c[2]))));
        }
        "reflect" => {
            if n == 1 {
                let i = tr.hoist(&args[0], pre, false)?;
                let nn = tr.hoist(&args[1], pre, false)?;
                return Ok(Some(r(format!("({} - 2.0f * {} * {} * {})", i.code, nn.code, nn.code, i.code))));
            }
            return Ok(Some(r(format!("reflect({}, {})", c[0], c[1]))));
        }
        "refract" => {
            if n == 1 {
                // The x component of the 2D refraction of (I, 0) about (N, 0) is the scalar result.
                let s = scalar_kind(&ret).unwrap_or(ScalarKind::Float);
                let v2 = tr.wgsl_type(&vec(s, 2))?;
                return Ok(Some(r(format!("refract({v2}({}, 0.0), {v2}({}, 0.0), {}).x", c[0], c[1], c[2]))));
            }
            return Ok(Some(r(format!("refract({}, {}, {})", c[0], c[1], c[2]))));
        }
        "matrixCompMult" => {
            let mm = as_mat(&ret)?;
            let a = tr.hoist(&args[0], pre, false)?;
            let b = tr.hoist(&args[1], pre, false)?;
            let cols: Vec<String> = (0..mm.c).map(|i| format!("{}[{i}] * {}[{i}]", a.code, b.code)).collect();
            return Ok(Some(r(format!("{}({})", tr.wgsl_type(&ret)?, cols.join(", ")))));
        }
        "outerProduct" => {
            let mm = as_mat(&ret)?;
            let a = tr.hoist(&args[0], pre, false)?;
            let b = tr.hoist(&args[1], pre, false)?;
            let cols: Vec<String> = (0..mm.c as usize).map(|i| format!("{} * {}.{}", a.code, b.code, XYZW.get(i).copied().unwrap_or("undefined"))).collect();
            return Ok(Some(r(format!("{}({})", tr.wgsl_type(&ret)?, cols.join(", ")))));
        }
        "transpose" => {
            let mm = as_mat(&args[0].ty)?;
            return Ok(Some(ev(format!("transpose({})", c[0]), mat(mm.r, mm.c, false, false), effects)));
        }
        "determinant" => return Ok(Some(r(format!("determinant({})", c[0])))),
        "inverse" => {
            let mm = as_mat(&ret)?;
            let h = inverse_helper(tr, mm.c as usize)?;
            return Ok(Some(r(format!("{h}({})", c[0]))));
        }
        "lessThan" => return Ok(Some(r(format!("({} < {})", c[0], c[1])))),
        "lessThanEqual" => return Ok(Some(r(format!("({} <= {})", c[0], c[1])))),
        "greaterThan" => return Ok(Some(r(format!("({} > {})", c[0], c[1])))),
        "greaterThanEqual" => return Ok(Some(r(format!("({} >= {})", c[0], c[1])))),
        "equal" => return Ok(Some(r(format!("({} == {})", c[0], c[1])))),
        "notEqual" => return Ok(Some(r(format!("({} != {})", c[0], c[1])))),
        "any" | "all" => return Ok(Some(r(format!("{name}({})", c[0])))),
        "anyInvocation" | "allInvocations" | "anyInvocationARB" | "allInvocationsARB" | "anyInvocationEXT" | "allInvocationsEXT" => {
            return Ok(Some(r(c[0].clone())));
        }
        "allInvocationsEqual" | "allInvocationsEqualARB" | "allInvocationsEqualEXT" => return Ok(Some(r(format!("({} == {})", c[0], c[0])))),
        "not" => return Ok(Some(r(format!("!{}", parenthesize(&c[0]))))),
        "uaddCarry" | "usubBorrow" => {
            let a = tr.hoist(&args[0], pre, false)?;
            let b = tr.hoist(&args[1], pre, false)?;
            let u = tr.wgsl_type(&ret)?;
            let one = if n > 1 { format!("{u}(1u)") } else { "1u".to_string() };
            let zero = if n > 1 { format!("{u}(0u)") } else { "0u".to_string() };
            let res = tr.fresh("t");
            if name == "uaddCarry" {
                pre.push(format!("let {res} = {} + {};", a.code, b.code));
                tr.assign_to(arg_expr(2)?, &EV::new(format!("select({zero}, {one}, {res} < {})", a.code), ret.clone()), pre, line)?;
            } else {
                pre.push(format!("let {res} = {} - {};", a.code, b.code));
                tr.assign_to(arg_expr(2)?, &EV::new(format!("select({zero}, {one}, {} < {})", a.code, b.code), ret.clone()), pre, line)?;
            }
            return Ok(Some(simple_ev(res, ret.clone())));
        }
        "umulExtended" | "imulExtended" => {
            let signed = name == "imulExtended";
            let f = mul_extended_helper(tr, signed)?;
            let hi = tr.fresh("t");
            let lo = tr.fresh("t");
            let t = args[0].ty.clone();
            let st = if signed { "i32" } else { "u32" };
            let wt = tr.wgsl_type(&t)?;
            pre.push(format!("var {hi}: {wt};"));
            pre.push(format!("var {lo}: {wt};"));
            if n == 1 {
                pre.push(format!("{f}({}, {}, &{hi}, &{lo});", c[0], c[1]));
            } else {
                let a = tr.hoist(&args[0], pre, false)?;
                let b = tr.hoist(&args[1], pre, false)?;
                for i in 0..n {
                    let h = tr.fresh("t");
                    let l = tr.fresh("t");
                    let x = XYZW.get(i).copied().unwrap_or("undefined");
                    pre.push(format!("var {h}: {st};"));
                    pre.push(format!("var {l}: {st};"));
                    pre.push(format!("{f}({}.{x}, {}.{x}, &{h}, &{l});", a.code, b.code));
                    pre.push(format!("{hi}.{x} = {h};"));
                    pre.push(format!("{lo}.{x} = {l};"));
                }
            }
            tr.assign_to(arg_expr(2)?, &simple_ev(hi, t.clone()), pre, line)?;
            tr.assign_to(arg_expr(3)?, &simple_ev(lo, t), pre, line)?;
            return Ok(Some(EV::new("", VOID)));
        }
        "bitfieldExtract" => return Ok(Some(r(format!("extractBits({}, u32({}), u32({}))", c[0], c[1], c[2])))),
        "bitfieldInsert" => return Ok(Some(r(format!("insertBits({}, {}, u32({}), u32({}))", c[0], c[1], c[2], c[3])))),
        "bitCount" => return Ok(Some(r(format!("{}(countOneBits({}))", tr.wgsl_type(&ret)?, c[0])))),
        "findLSB" => return Ok(Some(r(format!("{}(firstTrailingBit({}))", tr.wgsl_type(&ret)?, c[0])))),
        "findMSB" => {
            if scalar_kind(&args[0].ty) == Some(ScalarKind::Int) {
                return Ok(Some(r(format!("firstLeadingBit({})", c[0]))));
            }
            // firstLeadingBit(0u) = 0xffffffff -> -1 as int, matching GLSL.
            return Ok(Some(r(format!("bitcast<{}>(firstLeadingBit({}))", tr.wgsl_type(&ret)?, c[0]))));
        }
        "dFdx" | "dFdy" | "dFdxFine" | "dFdyFine" | "dFdxCoarse" | "dFdyCoarse" | "fwidth" | "fwidthFine" | "fwidthCoarse" => {
            if tr.compute_derivatives() {
                // GL_NV_compute_shader_derivatives.
                let v = tr.hoist(&args[0], pre, false)?;
                let coarse = name.ends_with("Coarse");
                if name.starts_with("fwidth") {
                    let dx = tr.compute_derivative(&v, 'x', coarse, pre)?.code;
                    let dy = tr.compute_derivative(&v, 'y', coarse, pre)?.code;
                    return Ok(Some(r(format!("(abs({dx}) + abs({dy}))"))));
                }
                return tr.compute_derivative(&v, if name.starts_with("dFdx") { 'x' } else { 'y' }, coarse, pre).map(Some);
            }
            // GLSL 4.60 §8.14.1: derivatives are only available in fragment shaders.
            if !is_frag {
                return tr.fail(line, format!("{name}() is only available in fragment shaders"));
            }
            return Ok(Some(r(format!("{}({})", renamed(name).unwrap_or("undefined"), c[0]))));
        }
        // Centroid offset from the pixel center (_wcofs, computed by the fragment entry from the coverage), so
        // that the result matches centroid-qualified inputs exactly (they are interpolated the same way).
        "interpolateAtCentroid" => {
            // GLSL 4.60 §8.14.2: interpolation functions are only available in fragment shaders.
            if !is_frag {
                return tr.fail(line, format!("{name}() is only available in fragment shaders"));
            }
            tr.use_default_block();
            // The weights at the centroid the rasterizer picks: the stage reads them through a centroid-sampled varying (the
            // name marks the use, the stage defines `_wbcen` and `_w_bary_c`).
            if args[0].code == "gl_BaryCoordEXT" {
                tr.builtin_inputs.insert("_w_bary_centroid".to_string());
                return Ok(Some(r("_w_bary_c()".to_string())));
            }
            if args[0].code == "gl_BaryCoordNoPerspEXT" {
                tr.builtin_inputs.insert("_w_bary_centroid".to_string());
                return Ok(Some(r("_wbcen".to_string())));
            }
            let mut a0 = args[0].clone();
            a0.code = tr.interpolant_at_center(&args[0].code)?;
            let v = tr.hoist(&a0, pre, false)?;
            return Ok(Some(r(format!("({} + dpdx({}) * _wcofs.x + dpdy({}) * _wcofs.y)", v.code, v.code, v.code))));
        }
        "interpolateAtSample" | "interpolateAtOffset" => {
            // Linear extrapolation from the pixel center with the screen-space derivatives (exact for
            // affine varyings). Sample offsets: standard 4x pattern, pixel center otherwise.
            if !is_frag {
                return tr.fail(line, format!("{name}() is only available in fragment shaders"));
            }
            if args[0].code == "gl_BaryCoordEXT" {
                // (The perspective-correct weights are not affine on the screen: the stage extrapolates the screen-linear
                // ones, which are, and corrects them for the perspective: `_w_bary_at`.)
                tr.builtin_inputs.insert("gl_BaryCoordNoPerspEXT".to_string());
                let off = if name == "interpolateAtOffset" {
                    c[1].clone()
                } else {
                    tr.use_default_block();
                    format!("_w_sofs(u32({}), _u._w_hdr.d.x)", c[1])
                };
                return Ok(Some(r(format!("_w_bary_at({off} + _W_IPOFS)"))));
            }
            let ctr = tr.interpolant_at_center(&args[0].code)?;
            let mut a0 = args[0].clone();
            a0.code = ctr.clone();
            let v = tr.hoist(&a0, pre, false)?;
            let off: String;
            if name == "interpolateAtOffset" {
                off = c[1].clone();
            } else {
                tr.use_default_block();
                off = format!("_w_sofs(u32({}), _u._w_hdr.d.x)", c[1]);
            }
            // (Sample / centroid inputs extrapolate from their pixel center copy; other inputs from where they were
            // interpolated, _W_IPOFS away from the center.)
            let oc = if ctr != args[0].code { format!("({off})") } else { format!("({off} + _W_IPOFS)") };
            let o = tr.hoist(&EV::new(oc, vec(ScalarKind::Float, 2)), pre, false)?;
            return Ok(Some(r(format!("({} + dpdx({}) * {}.x + dpdy({}) * {}.y)", v.code, v.code, o.code, v.code, o.code))));
        }
        "noise1" | "noise2" | "noise3" | "noise4" => return Ok(Some(r(format!("{}()", tr.wgsl_type(&ret)?)))),
        "round" => return Ok(Some(r(format!("round({})", c[0])))),
        _ => {}
    }
    let f = renamed(name).unwrap_or(name);
    Ok(Some(r(format!("{f}({})", c.join(", ")))))
}

/// A builtin call on a dynamically indexed sampler/image array (argument `di`): switch over the elements.
fn emit_dynamic_opaque(
    tr: &mut Translator,
    name: &str,
    raw_args: &[EV],
    di: usize,
    line: i64,
    pre: &mut Vec<String>,
    arg_exprs: &[Expr],
) -> Result<Option<EV>> {
    let a = &raw_args[di];
    let per = a.dyn_per.unwrap_or(1);
    let handles = a.handles.clone().unwrap_or_default();
    let count = if per > 0 { handles.len() / per as usize } else { 0 };
    let mut cases: Vec<(Vec<String>, EV)> = Vec::new();
    // (The lookups by hand of the elements are collected: see `texture_dyn`.)
    let outer = tr.dyn_manual.replace(DynManual::default());
    let mut made: Result<bool> = Ok(true);
    for k in 0..count {
        let mut args2 = raw_args.to_vec();
        let mut a2 = a.clone();
        a2.dyn_index = None;
        a2.dyn_per = None;
        let per = per as usize;
        a2.handles = Some(handles[k * per..((k + 1) * per).min(handles.len())].to_vec());
        args2[di] = a2;
        let mut p: Vec<String> = Vec::new();
        match emit_builtin_call(tr, name, &args2, line, &mut p, arg_exprs) {
            Ok(Some(e)) => cases.push((p, e)),
            Ok(None) => {
                made = Ok(false);
                break;
            }
            Err(e) => {
                made = Err(e);
                break;
            }
        }
    }
    let manual = std::mem::replace(&mut tr.dyn_manual, outer);
    if !made? {
        return Ok(None);
    }
    let Some(first) = cases.first() else {
        return Err(CompileError::internal("Cannot read properties of undefined (reading 'ev')"));
    };
    let ty = first.1.ty.clone();
    let mut tmp = String::new();
    if !matches!(ty, GType::Void) {
        tmp = tr.fresh("t");
        pre.push(format!("var {tmp}: {};", tr.wgsl_type(&ty)?));
    }
    let mut lines: Vec<String> = Vec::new();
    let mut bodies: Vec<Vec<String>> = Vec::with_capacity(count);
    for (k, (p, e)) in cases.iter().enumerate() {
        let mut body = p.clone();
        if !tmp.is_empty() {
            body.push(format!("{tmp} = {};", e.code));
        } else if !e.code.is_empty() {
            body.push(format!("{};", e.code));
        }
        lines.push(format!("{}: {{", if k == count - 1 { "default".to_string() } else { format!("case {k}i") }));
        lines.extend(body.iter().map(|l| indent(l)));
        lines.push("}".to_string());
        bodies.push(body);
    }
    let idx = a.dyn_index.clone().unwrap_or_else(|| "undefined".to_string());
    // The lookup by hand that the elements left out of their cases: made before the `switch`, which then only samples.
    let once = match manual {
        Some(m) if m.is_once() && !tmp.is_empty() => {
            let once = m.finish(tr, count, &idx, &tmp)?;
            // (The lines around the sampling are made once too, when the elements' lines are the same but for their names.)
            let hoisted = m.hoist(tr, &once, &bodies);
            Some((once, hoisted))
        }
        _ => None,
    };
    let mut switch = vec![format!("switch ({}) {{", once.as_ref().map_or_else(|| format!("i32({idx})"), |o| o.0.index.clone()))];
    switch.extend(lines.iter().map(|l| indent(l)));
    switch.push("}".to_string());
    match once {
        Some((o, hoisted)) => {
            pre.extend(o.head);
            pre.push(format!("if ({}) {{", o.cond));
            pre.extend(o.manual);
            pre.push("} else {".to_string());
            pre.extend(hoisted.as_ref().unwrap_or(&switch).iter().map(|l| indent(l)));
            pre.push("}".to_string());
        }
        None => pre.extend(switch),
    }
    Ok(Some(if !tmp.is_empty() { simple_ev(tmp, ty) } else { EV::new("", VOID) }))
}

fn inverse_helper(tr: &mut Translator, n: usize) -> Result<String> {
    let name = format!("_w_inverse{n}");
    let body = if n == 2 {
        format!(
            "fn {name}(m: mat2x2<f32>) -> mat2x2<f32> {{
  let d = 1.0f / determinant(m);
  return mat2x2<f32>(vec2<f32>(m[1][1], -m[0][1]) * d, vec2<f32>(-m[1][0], m[0][0]) * d);
}}"
        )
    } else if n == 3 {
        format!(
            "fn {name}(m: mat3x3<f32>) -> mat3x3<f32> {{
  let a = m[0]; let b = m[1]; let c = m[2];
  let r0 = cross(b, c); let r1 = cross(c, a); let r2 = cross(a, b);
  let d = 1.0f / dot(a, r0);
  return transpose(mat3x3<f32>(r0 * d, r1 * d, r2 * d));
}}"
        )
    } else {
        format!(
            "fn {name}(m: mat4x4<f32>) -> mat4x4<f32> {{
  let a00 = m[0][0]; let a01 = m[0][1]; let a02 = m[0][2]; let a03 = m[0][3];
  let a10 = m[1][0]; let a11 = m[1][1]; let a12 = m[1][2]; let a13 = m[1][3];
  let a20 = m[2][0]; let a21 = m[2][1]; let a22 = m[2][2]; let a23 = m[2][3];
  let a30 = m[3][0]; let a31 = m[3][1]; let a32 = m[3][2]; let a33 = m[3][3];
  let b00 = a00 * a11 - a01 * a10; let b01 = a00 * a12 - a02 * a10;
  let b02 = a00 * a13 - a03 * a10; let b03 = a01 * a12 - a02 * a11;
  let b04 = a01 * a13 - a03 * a11; let b05 = a02 * a13 - a03 * a12;
  let b06 = a20 * a31 - a21 * a30; let b07 = a20 * a32 - a22 * a30;
  let b08 = a20 * a33 - a23 * a30; let b09 = a21 * a32 - a22 * a31;
  let b10 = a21 * a33 - a23 * a31; let b11 = a22 * a33 - a23 * a32;
  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  let d = 1.0f / det;
  return mat4x4<f32>(
    vec4<f32>(a11 * b11 - a12 * b10 + a13 * b09, a02 * b10 - a01 * b11 - a03 * b09, a31 * b05 - a32 * b04 + a33 * b03, a22 * b04 - a21 * b05 - a23 * b03) * d,
    vec4<f32>(a12 * b08 - a10 * b11 - a13 * b07, a00 * b11 - a02 * b08 + a03 * b07, a32 * b02 - a30 * b05 - a33 * b01, a20 * b05 - a22 * b02 + a23 * b01) * d,
    vec4<f32>(a10 * b10 - a11 * b08 + a13 * b06, a01 * b08 - a00 * b10 - a03 * b06, a30 * b04 - a31 * b02 + a33 * b00, a21 * b02 - a20 * b04 - a23 * b00) * d,
    vec4<f32>(a11 * b07 - a10 * b09 - a12 * b06, a00 * b09 - a01 * b07 + a02 * b06, a31 * b01 - a30 * b03 - a32 * b00, a20 * b03 - a21 * b01 + a22 * b00) * d);
}}"
        )
    };
    Ok(tr.helper(&name, &body))
}

/// Float min / max returning the other operand when one is NaN (IEEE minNum / maxNum, as Mesa): Vulkan's FMin / FMax
/// leave NaN undefined, and NVIDIA's compiler folds min(max(x, 0), 1) of a NaN to 1 when range analysis proves
/// x >= 1, or a saturate of a NaN to 0 (piglit range_analysis_fsat_of_nan, precise saturate-min-nan). The NaN tests
/// use the bits, which the driver cannot fold away. `op` is "min" or "max".
fn nan_aware_min_max(tr: &mut Translator, op: &str, n: usize) -> Result<String> {
    let name = format!("_w_f{op}{}", if n > 1 { n.to_string() } else { String::new() });
    let f = if n > 1 { format!("vec{n}<f32>") } else { "f32".to_string() };
    let u = if n > 1 { format!("vec{n}<u32>") } else { "u32".to_string() };
    Ok(tr.helper(
        &name,
        &format!(
            "fn {name}(a: {f}, b: {f}) -> {f} {{
  let na = (bitcast<{u}>(a) & {u}(0x7fffffffu)) > {u}(0x7f800000u);
  let nb = (bitcast<{u}>(b) & {u}(0x7fffffffu)) > {u}(0x7f800000u);
  return select(select({op}(a, b), b, na), a, nb);
}}"
        ),
    ))
}


pub fn mul_extended_helper(tr: &mut Translator, signed: bool) -> Result<String> {
    let u = "_w_umulext";
    tr.helper(
        u,
        &format!(
            "fn {u}(a: u32, b: u32, hi: ptr<function, u32>, lo: ptr<function, u32>) {{
  let a0 = a & 0xffffu; let a1 = a >> 16u;
  let b0 = b & 0xffffu; let b1 = b >> 16u;
  let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
  let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
  *lo = (mid << 16u) | (p00 & 0xffffu);
  *hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
}}"
        ),
    );
    if !signed {
        return Ok(u.to_string());
    }
    let s = "_w_imulext";
    Ok(tr.helper(
        s,
        &format!(
            "fn {s}(a: i32, b: i32, hi: ptr<function, i32>, lo: ptr<function, i32>) {{
  var h: u32; var l: u32;
  {u}(bitcast<u32>(a), bitcast<u32>(b), &h, &l);
  var hs = bitcast<i32>(h);
  if (a < 0i) {{ hs = hs - b; }}
  if (b < 0i) {{ hs = hs - a; }}
  *hi = hs;
  *lo = bitcast<i32>(l);
}}"
        ),
    ))
}
