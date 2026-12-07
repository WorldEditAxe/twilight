//! ARB_sparse_texture2 / clamp lookups and residency codes. Ports `src/glsl/builtins/sparse.ts`.

use crate::ast::Expr;
use crate::error::{CompileError, Result};
use crate::translator::stage_types::ShaderStage;
use crate::translator::symbols::EV;
use crate::translator::Translator;
use crate::types::{vec, GType, SamplerDim, SamplerType, ScalarKind, FLOAT, INT, VOID};

use super::image::emit_image;
use super::signatures::sparse_lookup;
use super::special::coord_size;
use super::texture::emit_texture;
use super::texture_helpers::{cube_duv_helper, cube_uv_helper};

/// `clampLookup` result: the explicit-LOD lookup, its arguments and the LOD.
#[derive(Clone, Debug)]
pub struct ClampedLookup {
    pub name: String,
    pub args: Vec<EV>,
    pub lod: String,
}

/// `sparseLookupParts` result: the texel, the residency code and the position of the out argument.
#[derive(Clone, Debug)]
pub struct SparseParts {
    pub texel: EV,
    pub code: EV,
    pub out: usize,
}

fn arg_at<T>(v: &[T], i: usize) -> Result<&T> {
    v.get(i).ok_or_else(|| CompileError::internal("Cannot read properties of undefined"))
}

fn simple_ev(code: String, ty: GType) -> EV {
    let mut r = EV::new(code, ty);
    r.simple = true;
    r
}

// ---------------------------------------------------------------------------
// ARB_sparse_texture2 / ARB_sparse_texture_clamp

/// Texel-space coordinate components of a lookup's P (no layer, reference or projection).
fn lookup_coords(st: &SamplerType, p: &str) -> String {
    let cs = coord_size(st) as usize;
    if cs == 1 {
        format!("{p}.x")
    } else {
        format!("{p}.{}", &"xyz"[..cs])
    }
}

/// Level of detail of an implicit-LOD lookup (no sampler bias): from the screen-space derivatives in fragment
/// shaders (GL 4.6 §8.14.1), the base level elsewhere; from `grads` for gradient lookups.
fn lookup_lambda(tr: &mut Translator, st: &SamplerType, tex: &str, p: &str, grads: Option<(&str, &str)>) -> Result<String> {
    let frag = tr.stage == ShaderStage::Fragment;
    if grads.is_none() && !frag {
        return Ok("0.0f".to_string());
    }
    if st.dim == SamplerDim::Cube {
        cube_duv_helper(tr)?;
        let dir = format!("{p}.xyz");
        let (gx, gy) = match grads {
            Some((a, b)) => (a.to_string(), b.to_string()),
            None => (format!("dpdx({dir})"), format!("dpdy({dir})")),
        };
        return Ok(format!(
            "log2(max(max(length(_w_cubeduv({dir}, {gx})), length(_w_cubeduv({dir}, {gy}))) * f32(textureDimensions({tex}, 0i).x), 1e-30f))"
        ));
    }
    let c = lookup_coords(st, p);
    let n = coord_size(st);
    let size = if st.dim == SamplerDim::Rect {
        "vec2<f32>(1.0f)".to_string()
    } else if n == 1 {
        format!("f32(textureDimensions({tex}, 0i).x)")
    } else {
        format!("vec{n}<f32>(textureDimensions({tex}, 0i){})", if n == 2 { ".xy" } else { "" })
    };
    let (gx, gy) = match grads {
        Some((a, b)) => (a.to_string(), b.to_string()),
        None => (format!("dpdx({c})"), format!("dpdy({c})")),
    };
    // The tiny floor keeps log2 off zero: constant zero gradients would otherwise fail WGSL constant evaluation
    // (the level is clamped to the base level either way).
    Ok(if n == 1 {
        format!("log2(max(max(abs({gx} * {size}), abs({gy} * {size})), 1e-30f))")
    } else {
        format!("log2(max(max(length({gx} * {size}), length({gy} * {size})), 1e-30f))")
    })
}

/// textureClampARB / textureOffsetClampARB / textureGradClampARB / textureGradOffsetClampARB as explicit-LOD lookups
/// at max(LOD, lodClamp) (ARB_sparse_texture_clamp). Returns the lookup, its arguments and the LOD.
pub fn clamp_lookup(tr: &mut Translator, name: &str, args: &[EV], line: i64, pre: &mut Vec<String>) -> Result<ClampedLookup> {
    let s = match args.first() {
        Some(s) if matches!(s.ty, GType::Sampler(_)) && s.handles.as_ref().map(|h| !h.is_empty()).unwrap_or(false) => s,
        _ => return tr.fail(line, format!("{name}: first argument must be a sampler")),
    };
    let GType::Sampler(st) = &s.ty else { unreachable!() };
    let st = *st;
    let tex = s.handles.as_ref().map(|h| h[0].tex.clone()).unwrap_or_default();
    let grad = name.starts_with("textureGrad");
    let offset = name.contains("Offset");
    // (sampler, P, [compare,] [dPdx, dPdy,] [offset,] lodClamp [, bias])
    let cube_array_shadow = st.shadow && st.dim == SamplerDim::Cube && st.arrayed;
    let mut i = 2 + if cube_array_shadow { 1 } else { 0 };
    let p = tr.hoist(arg_at(args, 1)?, pre, false)?;
    let mut grads: Option<(String, String)> = None;
    if grad {
        let gn = match st.dim {
            SamplerDim::D1 => 1,
            SamplerDim::D3 | SamplerDim::Cube => 3,
            _ => 2,
        };
        let a = tr.coerce(arg_at(args, i)?, &vec(ScalarKind::Float, gn), line)?;
        let ga = tr.hoist(&a, pre, false)?.code;
        let b = tr.coerce(arg_at(args, i + 1)?, &vec(ScalarKind::Float, gn), line)?;
        let gb = tr.hoist(&b, pre, false)?.code;
        grads = Some((ga, gb));
        i += 2;
    }
    let off: Option<EV> = if offset {
        let o = args.get(i).cloned();
        i += 1;
        o
    } else {
        None
    };
    if args.get(i).is_none() {
        return tr.fail(line, format!("{name}: missing lodClamp argument"));
    }
    let lod_clamp = tr.coerce(&args[i], &FLOAT, line)?.code;
    i += 1;
    let bias: Option<String> = match (grad, args.get(i)) {
        (false, Some(b)) => Some(tr.coerce(b, &FLOAT, line)?.code),
        _ => None,
    };
    let pv = tr.value(&p)?;
    let pcode = if matches!(pv.ty, GType::Vector(..)) { pv.code.clone() } else { format!("vec2<f32>({}, 0.0f)", pv.code) };
    let lambda = lookup_lambda(tr, &st, &tex, &pcode, grads.as_ref().map(|(a, b)| (a.as_str(), b.as_str())))?;
    let lod_ev = EV::new(format!("max({lambda}{}, {lod_clamp})", bias.map(|b| format!(" + {b}")).unwrap_or_default()), FLOAT);
    let lod = tr.hoist(&lod_ev, pre, false)?.code;
    let mut out: Vec<EV> = vec![s.clone(), p];
    if cube_array_shadow {
        out.push(arg_at(args, 2)?.clone());
    }
    out.push(simple_ev(lod.clone(), FLOAT));
    let has_off = off.is_some();
    if let Some(o) = off {
        out.push(o);
    }
    Ok(ClampedLookup { name: if has_off { "textureLodOffset" } else { "textureLod" }.to_string(), args: out, lod })
}

/// Residency test (WGSL bool) of the texels a normalized-coordinate lookup reads at LOD `lod` (both levels around it).
fn lookup_residency(
    tr: &mut Translator,
    st: &SamplerType,
    tex: &str,
    p: &str,
    layer: &str,
    lod: &str,
    off: Option<&str>,
    pre: &mut Vec<String>,
) -> Result<String> {
    tr.note_sparse_texture(tex);
    let res = format!("_wres_{tex}");
    let is3d = st.dim == SamplerDim::D3;
    let n = if is3d { 3 } else { 2 };
    let name = format!("_wresn_{tex}");
    let iv = format!("vec{n}<i32>");
    let fv = format!("vec{n}<f32>");
    let corners: Vec<[usize; 3]> = if is3d {
        vec![[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]]
    } else {
        vec![[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]
    };
    let ab = |b: usize| if b != 0 { "b" } else { "a" };
    let pick = |c: &[usize; 3]| {
        format!("{res}(l, {}.x, {}.y, {})", ab(c[0]), ab(c[1]), if is3d { format!("{}.z", ab(c[2])) } else { "z".to_string() })
    };
    let dims = if is3d { format!("vec3<i32>(textureDimensions({tex}, l))") } else { format!("vec2<i32>(textureDimensions({tex}, l).xy)") };
    let conds: Vec<String> = corners.iter().map(pick).collect();
    tr.helper(
        &format!("{name}_l"),
        &format!(
            "fn {name}_l(u: {fv}, z: i32, l: i32, off: {iv}) -> bool {{
  let sz = {dims};
  let t = u * {fv}(sz) - {fv}(0.5f) + {fv}(off);
  let a = clamp({iv}(floor(t)), {iv}(0i), sz - {iv}(1i));
  let b = clamp({iv}(floor(t)) + {iv}(1i), {iv}(0i), sz - {iv}(1i));
  return {};
}}",
            conds.join(" && ")
        ),
    );
    tr.helper(
        &name,
        &format!(
            "fn {name}(u: {fv}, z: i32, lod: f32, off: {iv}) -> bool {{
  let nl = i32(textureNumLevels({tex}));
  let l0 = clamp(i32(floor(lod)), 0i, nl - 1i);
  let l1 = clamp(i32(ceil(lod)), 0i, nl - 1i);
  return {name}_l(u, z, l0, off) && {name}_l(u, z, l1, off);
}}"
        ),
    );
    let u: String;
    let mut z = if layer.is_empty() { "0i".to_string() } else { layer.to_string() };
    if st.dim == SamplerDim::Cube {
        cube_uv_helper(tr)?;
        let f = tr.fresh("t");
        pre.push(format!("let {f} = _w_cubeuv({p}.xyz);"));
        u = format!("{f}.xy");
        z = if !layer.is_empty() { format!("(i32({f}.z) + 6i * {layer})") } else { format!("i32({f}.z)") };
    } else if st.dim == SamplerDim::Rect {
        u = format!("({p}.xy / vec2<f32>(textureDimensions({tex})))");
    } else if st.dim == SamplerDim::D1 {
        u = format!("vec2<f32>({p}.x, 0.5f)");
    } else {
        u = format!("{p}.{}", if is3d { "xyz" } else { "xy" });
    }
    let o = off.map(|s| s.to_string()).unwrap_or_else(|| format!("{iv}(0i)"));
    Ok(format!("{name}({u}, {z}, {lod}, {o})"))
}

/// ARB_sparse_texture2 lookups: the lookup they extend, the texel in the out argument, a residency code (0: resident).
pub fn emit_sparse_lookup(tr: &mut Translator, name: &str, raw_args: &[EV], line: i64, pre: &mut Vec<String>, arg_exprs: &[Expr]) -> Result<Option<EV>> {
    let Some(r) = sparse_lookup_parts(tr, name, raw_args, line, pre, Some(arg_exprs))? else { return Ok(None) };
    tr.assign_to(arg_at(arg_exprs, r.out)?, &r.texel, pre, line)?;
    Ok(Some(r.code))
}

/// ARB_sparse_texture2 lookup `name` (arguments in GLSL order, the out texel argument included as a placeholder): the
/// texel, the residency code and the position of the out argument. `arg_exprs` is only checked when given (the SPIR-V
/// frontend has no GLSL expressions).
pub fn sparse_lookup_parts(
    tr: &mut Translator,
    name: &str,
    raw_args: &[EV],
    line: i64,
    pre: &mut Vec<String>,
    arg_exprs: Option<&[Expr]>,
) -> Result<Option<SparseParts>> {
    let (spec_base, spec_out) = sparse_lookup(name).ok_or_else(|| CompileError::internal("Cannot read properties of undefined (reading 'out')"))?;
    let s0 = match raw_args.first() {
        Some(s) if matches!(s.ty, GType::Sampler(_) | GType::Image(_)) && s.handles.as_ref().map(|h| !h.is_empty()).unwrap_or(false) => s.clone(),
        _ => return tr.fail(line, format!("{name}: first argument must be a sampler or image")),
    };
    // Position of the out argument for this sampler type.
    let mut out: i64 = spec_out;
    match &s0.ty {
        GType::Sampler(st) => {
            let gather = spec_base.starts_with("textureGather");
            if st.shadow && gather {
                out += 1;
            } else if st.shadow && st.dim == SamplerDim::Cube && st.arrayed && (spec_base == "texture" || spec_base == "textureClampARB") {
                out += 1;
            }
            // (Rectangle and buffer textures are fetched without a level.)
            if matches!(st.dim, SamplerDim::Rect | SamplerDim::Buffer) && spec_base.starts_with("texelFetch") {
                out -= 1;
            }
        }
        GType::Image(it) => {
            if it.ms {
                out += 1;
            }
        }
        _ => {}
    }
    // Without GLSL expressions (SPIR-V) the arguments come without the out texel: insert a placeholder.
    let mut raw: Vec<EV> = raw_args.to_vec();
    if arg_exprs.is_none() {
        let at = (out.max(0) as usize).min(raw.len());
        raw.insert(at, EV::new("", VOID));
    }
    let out_idx = usize::try_from(out).ok();
    let missing = match out_idx {
        None => true,
        Some(o) => o >= raw.len() || arg_exprs.map(|a| o >= a.len()).unwrap_or(false),
    };
    if missing {
        return tr.fail(line, format!("{name}: missing out argument"));
    }
    let out = out_idx.unwrap_or(0);
    // Evaluate every value argument once.
    let mut args: Vec<EV> = Vec::new();
    for (i, a) in raw.iter().enumerate() {
        if i == 0 || i == out || matches!(a.ty, GType::Sampler(_) | GType::Image(_) | GType::Array(..)) {
            args.push(a.clone());
        } else {
            args.push(tr.hoist(a, pre, false)?);
        }
    }
    let base: Vec<EV> = args.iter().enumerate().filter(|(i, _)| *i != out).map(|(_, a)| a.clone()).collect();
    let texel: Option<EV>;
    let resident: String;
    if let GType::Image(_) = s0.ty {
        let mut r = String::from("true");
        // (The images read sparsely: the Vulkan linker binds their residency records.)
        tr.note_sparse_texture(&s0.handles.as_ref().map(|h| h[0].tex.clone()).unwrap_or_default());
        texel = emit_image(tr, "imageLoad", &base, line, pre, Some(&mut r))?;
        resident = r;
    } else {
        let GType::Sampler(st) = &s0.ty else { unreachable!() };
        let st = *st;
        let tex = s0.handles.as_ref().map(|h| h[0].tex.clone()).unwrap_or_default();
        tr.note_sparse_texture(&tex);
        let pv = tr.value(arg_at(&args, 1)?)?;
        let p = pv.code.clone();
        // Float coordinates (integer P converts implicitly, e.g. rectangle lookups at integer coordinates).
        let pf = match &pv.ty {
            GType::Vector(s, n) if *s != ScalarKind::Float => format!("vec{n}<f32>({p})"),
            _ => p.clone(),
        };
        let lay = if st.arrayed && !st.ms {
            format!("i32(floor(f32({p}.{}) + 0.5f))", ["x", "y", "z", "w"][coord_size(&st) as usize])
        } else {
            String::new()
        };
        if spec_base.starts_with("texelFetch") {
            texel = emit_texture(tr, spec_base, &base, line, pre, &[], false)?;
            // Exact texel: P (+ offset) at the given level / sample.
            let cs: usize = match st.dim {
                SamplerDim::D1 | SamplerDim::Buffer => 1,
                SamplerDim::D3 => 3,
                _ => 2,
            };
            let off_idx: Option<usize> = if spec_base == "texelFetchOffset" { Some(if st.dim == SamplerDim::Rect { 2 } else { 3 }) } else { None };
            let off = match off_idx {
                Some(oi) => Some(tr.coerce(arg_at(&args, oi)?, &vec(ScalarKind::Int, cs as u32), line)?.code),
                None => None,
            };
            let scalar_p = matches!(pv.ty, GType::Scalar(_));
            let pk = |k: usize| if scalar_p { p.clone() } else { format!("{p}.{}", ["x", "y", "z", "w"].get(k).copied().unwrap_or("undefined")) };
            let x = match &off {
                Some(o) => format!("({} + {})", pk(0), if cs == 1 { o.clone() } else { format!("{o}.x") }),
                None => pk(0),
            };
            let y = if cs >= 2 {
                match &off {
                    Some(o) => format!("({} + {o}.y)", pk(1)),
                    None => pk(1),
                }
            } else {
                "0i".to_string()
            };
            let z = if cs == 3 {
                match &off {
                    Some(o) => format!("({} + {o}.z)", pk(2)),
                    None => pk(2),
                }
            } else if st.arrayed {
                pk(cs)
            } else {
                "0i".to_string()
            };
            let lvl = if st.ms || matches!(st.dim, SamplerDim::Rect | SamplerDim::Buffer) { "0i".to_string() } else { tr.coerce(arg_at(&args, 2)?, &INT, line)?.code };
            resident = format!("_wres_{tex}({lvl}, {x}, {y}, {z})");
        } else if spec_base.starts_with("textureGather") {
            texel = emit_texture(tr, spec_base, &base, line, pre, &[], false)?;
            let off_idx: Option<usize> = if spec_base == "textureGatherOffset" { Some(if st.shadow { 3 } else { 2 }) } else { None };
            let off = match off_idx {
                Some(oi) => Some(tr.coerce(arg_at(&args, oi)?, &vec(ScalarKind::Int, 2), line)?.code),
                None => None,
            };
            resident = lookup_residency(tr, &st, &tex, &pf, &lay, "0.0f", off.as_deref(), pre)?;
        } else if spec_base.ends_with("ClampARB") {
            let r = clamp_lookup(tr, spec_base, &base, line, pre)?;
            texel = emit_texture(tr, &r.name, &r.args, line, pre, &[], true)?;
            let off = if r.name == "textureLodOffset" {
                let last = arg_at(&r.args, r.args.len().wrapping_sub(1))?;
                Some(tr.coerce(last, &vec(ScalarKind::Int, if st.dim == SamplerDim::D3 { 3 } else { 2 }), line)?.code)
            } else {
                None
            };
            resident = lookup_residency(tr, &st, &tex, &pf, &lay, &r.lod, off.as_deref(), pre)?;
        } else {
            texel = emit_texture(tr, spec_base, &base, line, pre, &[], false)?;
            let cube_array_shadow = st.shadow && st.dim == SamplerDim::Cube && st.arrayed;
            let mut i = 2 + if cube_array_shadow { 1 } else { 0 };
            let mut lod: String;
            let n = if st.dim == SamplerDim::D3 { 3 } else { 2 };
            if spec_base.starts_with("textureLod") {
                lod = tr.coerce(arg_at(&args, i)?, &FLOAT, line)?.code;
                i += 1;
            } else if spec_base.starts_with("textureGrad") {
                let gn = match st.dim {
                    SamplerDim::D1 => 1,
                    SamplerDim::D3 | SamplerDim::Cube => 3,
                    _ => 2,
                };
                let ga = tr.coerce(arg_at(&args, i)?, &vec(ScalarKind::Float, gn), line)?.code;
                let gb = tr.coerce(arg_at(&args, i + 1)?, &vec(ScalarKind::Float, gn), line)?.code;
                lod = lookup_lambda(tr, &st, &tex, &pf, Some((&ga, &gb)))?;
                i += 2;
            } else {
                lod = lookup_lambda(tr, &st, &tex, &pf, None)?;
            }
            let mut off: Option<String> = None;
            if spec_base.ends_with("Offset") {
                off = Some(tr.coerce(arg_at(&args, i)?, &vec(ScalarKind::Int, n), line)?.code);
            }
            // Optional bias (implicit-LOD lookups).
            if spec_base == "texture" || spec_base == "textureOffset" {
                if let Some(b) = args.get(out + 1) {
                    lod = format!("({lod} + {})", tr.coerce(b, &FLOAT, line)?.code);
                }
            }
            resident = lookup_residency(tr, &st, &tex, &pf, &lay, &lod, off.as_deref(), pre)?;
        }
    }
    let Some(texel) = texel else { return Ok(None) };
    Ok(Some(SparseParts { texel, code: EV::new(format!("select(1i, 0i, {resident})"), INT), out }))
}
