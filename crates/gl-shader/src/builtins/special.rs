//! Atomics, barriers, texture-call parsing, legacy shadow results, sampler default state. Ports
//! `src/glsl/builtins/special.ts`.

use std::sync::LazyLock;

use regex::Regex;

use crate::ast::Expr;
use crate::error::{CompileError, Result};
use crate::layout::MemRep;
use crate::translator::stage_types::{BlockKind, ShaderStage};
use crate::translator::symbols::EV;
use crate::translator::Translator;
use crate::types::{vec, GType, SamplerDim, SamplerType, ScalarKind, BOOL, INT, UINT, VOID};

use super::calls::emit_wide_atomic;
use super::image::emit_image;
use super::signatures::{is_gpu_shader4_texture, legacy_texture_function, sparse_lookup};
use super::sparse::{clamp_lookup, emit_sparse_lookup};
use super::texture::emit_texture;

// ---------------------------------------------------------------------------
// Atomics, barriers, textures and images.

static RE_INTERLOCK: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(begin|end)InvocationInterlock(ARB|NV)$|^beginFragmentShaderOrderingINTEL$").unwrap());
static RE_CLAMP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^texture(Offset|Grad|GradOffset)?ClampARB$").unwrap());
static RE_LOD_GRAD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"Lod|Grad").unwrap());

fn ev_effects(code: String, ty: GType) -> EV {
    let mut r = EV::new(code, ty);
    r.effects = true;
    r
}

fn atomic_op(name: &str) -> bool {
    matches!(name, "atomicAdd" | "atomicMin" | "atomicMax" | "atomicAnd" | "atomicOr" | "atomicXor" | "atomicExchange")
}

pub fn emit_special(tr: &mut Translator, name: &str, args: &[EV], line: i64, pre: &mut Vec<String>, arg_exprs: &[Expr]) -> Result<Option<EV>> {
    let stage = tr.stage;
    // Atomic memory functions.
    let is_atomic = atomic_op(name) || name == "atomicCompSwap";
    if is_atomic {
        if let Some(a0) = args.first() {
            if let GType::Scalar(s) = &a0.ty {
                if matches!(s, ScalarKind::Float | ScalarKind::Int64 | ScalarKind::Uint64) {
                    return emit_wide_atomic(tr, name, args, line, pre).map(Some);
                }
            }
        }
    }
    if is_atomic {
        let target = match args.first() {
            Some(t) if matches!(t.rep, Some(MemRep::Atomic(_))) => t,
            _ => return tr.fail(line, format!("{name}: first argument must be a buffer or shared variable of type int or uint")),
        };
        let t = target.ty.clone();
        mark_written(tr, target, line)?;
        if name == "atomicCompSwap" {
            if args.len() != 3 {
                return Ok(None);
            }
            let cmp = tr.coerce(&args[1], &t, line)?.code;
            let val = tr.coerce(&args[2], &t, line)?.code;
            return Ok(Some(ev_effects(format!("atomicCompareExchangeWeak(&{}, {cmp}, {val}).old_value", target.code), t)));
        }
        if args.len() != 2 {
            return Ok(None);
        }
        let v = tr.coerce(&args[1], &t, line)?.code;
        return Ok(Some(ev_effects(format!("{name}(&{}, {v})", target.code), t)));
    }
    let mut name = name;
    if name.starts_with("atomicCounter") {
        if name.ends_with("ARB") {
            if !tr.desktop_extensions.contains("GL_ARB_shader_atomic_counter_ops") {
                return tr.fail(line, format!("'{name}' requires GL_ARB_shader_atomic_counter_ops"));
            }
            name = &name[..name.len() - 3];
        }
        let target = match args.first() {
            Some(t) if matches!(t.ty, GType::AtomicUint) => t,
            _ => return tr.fail(line, format!("{name}: argument must be an atomic_uint")),
        };
        let p = format!("&{}", target.code);
        let v = match args.get(1) {
            Some(a) => tr.coerce(a, &UINT, line)?.code,
            None => String::new(),
        };
        let r = |code: String| ev_effects(code, UINT);
        match name {
            "atomicCounterIncrement" => return Ok(Some(r(format!("atomicAdd({p}, 1u)")))),
            "atomicCounterDecrement" => return Ok(Some(r(format!("(atomicSub({p}, 1u) - 1u)")))),
            "atomicCounter" => return Ok(Some(EV::new(format!("atomicLoad({p})"), UINT))),
            "atomicCounterAdd" => return Ok(Some(r(format!("atomicAdd({p}, {v})")))),
            "atomicCounterSubtract" => return Ok(Some(r(format!("atomicSub({p}, {v})")))),
            "atomicCounterMin" => return Ok(Some(r(format!("atomicMin({p}, {v})")))),
            "atomicCounterMax" => return Ok(Some(r(format!("atomicMax({p}, {v})")))),
            "atomicCounterAnd" => return Ok(Some(r(format!("atomicAnd({p}, {v})")))),
            "atomicCounterOr" => return Ok(Some(r(format!("atomicOr({p}, {v})")))),
            "atomicCounterXor" => return Ok(Some(r(format!("atomicXor({p}, {v})")))),
            "atomicCounterExchange" => return Ok(Some(r(format!("atomicExchange({p}, {v})")))),
            "atomicCounterCompSwap" => {
                let a2 = args.get(2).ok_or_else(|| CompileError::internal("Cannot read properties of undefined (reading 'ty')"))?;
                let d = tr.coerce(a2, &UINT, line)?.code;
                return Ok(Some(r(format!("atomicCompareExchangeWeak({p}, {v}, {d}).old_value"))));
            }
            _ => {}
        }
    }
    match name {
        "barrier" => {
            if stage == ShaderStage::TessControl {
                if tr.glsl_source {
                    tr.check_barrier_placement(line)?;
                }
                pre.push("workgroupBarrier();".to_string());
            } else if stage == ShaderStage::Compute {
                pre.push("storageBarrier();".to_string());
                pre.push("workgroupBarrier();".to_string());
            } else {
                return tr.fail(line, "barrier() is only available in tessellation control and compute shaders");
            }
            return Ok(Some(EV::new("", VOID)));
        }
        "memoryBarrier" | "memoryBarrierAtomicCounter" | "memoryBarrierBuffer" | "memoryBarrierShared" | "memoryBarrierImage" | "groupMemoryBarrier" => {
            // GLSL 4.60 §8.17: memoryBarrierShared() and groupMemoryBarrier() are compute shader functions.
            if (name == "memoryBarrierShared" || name == "groupMemoryBarrier") && stage != ShaderStage::Compute {
                return tr.fail(line, format!("{name}() is only available in compute shaders"));
            }
            // WGSL has no standalone memory fences; the accompanying barrier() provides ordering. Buffer-backed images
            // (coherent / volatile ones among them) order their accesses around the barrier (image-codec.ts).
            if name != "memoryBarrierShared" && name != "memoryBarrierAtomicCounter" && (tr.has_buffered_images() || tr.coherent_fenced()) {
                pre.push("_w_fz = _w_acc * _w_fsrc();".to_string());
            }
            return Ok(Some(EV::new("", VOID)));
        }
        "EmitVertex" | "EndPrimitive" | "EmitStreamVertex" | "EndStreamPrimitive" => {
            if stage != ShaderStage::Geometry {
                return tr.fail(line, format!("{name}() is only allowed in geometry shaders"));
            }
            // Implemented by the geometry-shader emulation entry point (linker). Only vertex stream 0 is
            // rasterized; vertices of streams 1-3 (points) are recorded for transform feedback and queries.
            if name.ends_with("StreamVertex") || name.ends_with("StreamPrimitive") {
                let stream = match arg_exprs.first() {
                    Some(e) => tr.const_int(e, &format!("{name} stream"))?,
                    None => -1,
                };
                if !(0..4).contains(&stream) {
                    // A link error (as Mesa: piglit arb_gpu_shader5 stream-negative-value).
                    tr.defer_link_error(&format!("{name}: stream must be a constant in [0, gl_MaxVertexStreams)"));
                    return Ok(Some(EV::new("", VOID)));
                }
                tr.use_stream(stream);
                if stream != 0 {
                    // Points: EndStreamPrimitive has no effect.
                    if name.starts_with("Emit") {
                        pre.push(format!("_w_gs_emit_s{stream}();"));
                    }
                    return Ok(Some(EV::new("", VOID)));
                }
            }
            if name.starts_with("Emit") && tr.compat {
                // Compatibility profile: user clip planes from gl_ClipVertex and vertex color clamping, per emitted vertex.
                tr.compat_emit_used = true;
                pre.push("_w_compat_emit();".to_string());
            }
            pre.push(if name.starts_with("Emit") { "_w_gs_emit();" } else { "_w_gs_end();" }.to_string());
            return Ok(Some(EV::new("", VOID)));
        }
        _ => {}
    }
    if (name.starts_with("begin") || name.starts_with("end")) && RE_INTERLOCK.is_match(name) {
        // The critical sections are serialized by the draw (one pass per primitive and sample, see
        // GLContextDraw.drawPrimitiveOrdered): nothing to do in the shader.
        if !args.is_empty() {
            return Ok(None);
        }
        tr.interlock_call(name, line)?;
        return Ok(Some(EV::new("", VOID)));
    }
    if sparse_lookup(name).is_some() {
        return emit_sparse_lookup(tr, name, args, line, pre, arg_exprs);
    }
    if name == "sparseTexelsResidentARB" {
        if args.len() != 1 {
            return Ok(None);
        }
        let c = tr.coerce(&args[0], &INT, line)?;
        return Ok(Some(EV::new(format!("({} == 0i)", c.code), BOOL)));
    }
    if name.ends_with("ClampARB") && RE_CLAMP.is_match(name) {
        let r = clamp_lookup(tr, name, args, line, pre)?;
        return emit_texture(tr, &r.name, &r.args, line, pre, &[], true);
    }
    if name.starts_with("image") {
        return emit_image(tr, name, args, line, pre, None);
    }
    let legacy = legacy_texture_function(name);
    if legacy.is_some() && is_gpu_shader4_texture(name) && !tr.gpu_shader4() {
        return tr.fail(line, format!("'{name}' requires GL_EXT_gpu_shader4"));
    }
    if name == "texture4" && !tr.desktop_extensions.contains("GL_AMD_texture_texture4") {
        return tr.fail(line, "'texture4' requires GL_AMD_texture_texture4");
    }
    if legacy.is_some() && tr.es_version == 0 {
        let arb = name.ends_with("ARB");
        let lodish = RE_LOD_GRAD.is_match(name);
        if arb && !tr.desktop_extensions.contains("GL_ARB_shader_texture_lod") {
            return tr.fail(line, format!("'{name}' requires GL_ARB_shader_texture_lod"));
        }
        // The deprecated texture functions left the core profile with GLSL 4.20 (compatibility profile shaders keep them).
        if !arb && !tr.compat && tr.glsl_version() >= 420 {
            return tr.fail(line, format!("'{name}' is not available in GLSL {} core shaders (use texture*())", tr.glsl_version()));
        }
        // GLSL 1.10-1.30 §8.7: the Lod lookups are vertex shader only (GLSL 1.40 or GL_ARB_shader_texture_lod lift that).
        if !arb && lodish && tr.stage == ShaderStage::Fragment && tr.glsl_version() < 140 && !tr.desktop_extensions.contains("GL_ARB_shader_texture_lod") && !tr.gpu_shader4() {
            return tr.fail(line, format!("'{name}' is not available in fragment shaders before GLSL 1.40"));
        }
    }
    if legacy.map(|l| l.shadow).unwrap_or(false) {
        // shadow*(): the comparison result r as a vec4 expanded by GL_DEPTH_TEXTURE_MODE (LUMINANCE (r, r, r, 1),
        // INTENSITY (r, r, r, r), ALPHA (0, 0, 0, r), RED (r, 0, 0, 1)), which the context encodes as a
        // swizzle of (r, 0, 0, 1) in the sampler state record; LUMINANCE without one (sampler parameters).
        let r = emit_texture(tr, name, args, line, pre, arg_exprs, false)?;
        let a0 = args.first().ok_or_else(|| CompileError::internal("Cannot read properties of undefined (reading 'handles')"))?;
        return legacy_shadow_result(tr, r, a0, pre);
    }
    emit_texture(tr, name, args, line, pre, arg_exprs, false)
}

/// textureSamplesIdenticalEXT (GL_EXT_shader_samples_identical): whether every sample of the texel equals sample 0 (the
/// extension allows false for identical samples; this compares them).
pub fn samples_identical(tr: &mut Translator, args: &[EV], line: i64, pre: &mut Vec<String>) -> Result<EV> {
    if tr.glsl_source && !tr.extension_enabled("GL_EXT_shader_samples_identical") && !tr.es_ext_enabled.contains("GL_EXT_shader_samples_identical") {
        return tr.fail(line, "'textureSamplesIdenticalEXT' requires GL_EXT_shader_samples_identical");
    }
    let sampler = match (args.len(), args.first().map(|a| &a.ty)) {
        (2, Some(GType::Sampler(st))) if st.ms => Some(*st),
        _ => None,
    };
    let Some(st) = sampler else {
        return tr.fail(line, "textureSamplesIdenticalEXT requires a multisample sampler and integer coordinates");
    };
    let s = &args[0];
    let pc = tr.coerce(&args[1], &vec(ScalarKind::Int, if st.arrayed { 3 } else { 2 }), line)?;
    let p = tr.hoist(&pc, pre, false)?;
    let missing = || CompileError::internal("Cannot read properties of null (reading 'code')");
    let ns = emit_texture(tr, "textureSamples", &[s.clone()], line, pre, &[], false)?.ok_or_else(missing)?;
    let n = tr.hoist(&ns, pre, false)?;
    let mut zero = EV::new("0i", INT);
    zero.simple = true;
    let t0 = emit_texture(tr, "texelFetch", &[s.clone(), p.clone(), zero], line, pre, &[], false)?.ok_or_else(missing)?;
    let s0 = tr.hoist(&t0, pre, false)?;
    let i = tr.fresh("si");
    let r = tr.fresh("same");
    let mut body: Vec<String> = Vec::new();
    let mut iev = EV::new(i.clone(), INT);
    iev.simple = true;
    let si = emit_texture(tr, "texelFetch", &[s.clone(), p.clone(), iev], line, &mut body, &[], false)?.ok_or_else(missing)?;
    pre.push(format!("var {r} = true;"));
    pre.push(format!("for (var {i} = 1i; {i} < {}; {i} = {i} + 1i) {{", n.code));
    pre.extend(body.iter().map(|l| format!("  {l}")));
    pre.push(format!("  if (any({} != {})) {{ {r} = false; }}", si.code, s0.code));
    pre.push("}".to_string());
    let mut out = EV::new(r, BOOL);
    out.simple = true;
    Ok(out)
}

/// shadow*() results: the comparison r as a vec4 by GL_DEPTH_TEXTURE_MODE (see emitSpecial).
pub fn legacy_shadow_result(tr: &mut Translator, r: Option<EV>, sampler: &EV, pre: &mut Vec<String>) -> Result<Option<EV>> {
    let Some(r) = r else { return Ok(None) };
    if !matches!(r.ty, GType::Scalar(_)) {
        return Ok(Some(r));
    }
    let v = tr.hoist(&r, pre, false)?;
    let state = match sampler.handles.as_ref().and_then(|h| h.first()) {
        Some(h) => tr.sampler_state(&h.tex),
        None => None,
    };
    let Some(state) = state else {
        return Ok(Some(EV::new(format!("vec4<f32>({}, {}, {}, 1.0f)", v.code, v.code, v.code), vec(ScalarKind::Float, 4))));
    };
    tr.helper(
        "_w_depth_mode",
        "fn _w_depth_mode(r: f32, st: _WSmpState) -> vec4<f32> {
  if ((st.p.y & 8) == 0) { return vec4<f32>(r, r, r, 1.0f); }
  let s = st.p.x;
  let c = array<f32, 6>(r, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f);
  return vec4<f32>(c[s & 7], c[(s >> 3) & 7], c[(s >> 6) & 7], c[(s >> 9) & 7]);
}",
    );
    Ok(Some(EV::new(format!("_w_depth_mode({}, {state})", v.code), vec(ScalarKind::Float, 4))))
}

pub fn mark_written(tr: &mut Translator, target: &EV, line: i64) -> Result<()> {
    if let Some(root) = &target.root {
        let block = root.borrow().block.clone();
        if let Some(block) = block {
            if block.borrow().kind == BlockKind::Ubo {
                return tr.fail(line, "cannot modify a uniform block");
            }
            block.borrow_mut().written = true;
        }
    }
    Ok(())
}

/// `TexCall.base`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TexBase {
    Texture,
    TextureLod,
    TextureGrad,
    TexelFetch,
    TextureGather,
}

/// A parsed texture function name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TexCall {
    /// GLSL function family.
    pub base: TexBase,
    pub proj: bool,
    pub offset: bool,
}

/// `^(texture|texelFetch|textureGather)(Proj)?(Lod|Grad)?(Offset)?$`: the base, and whether Proj, Lod / Grad and Offset are
/// present. (The parts are literals that none of the later parts begins with, so taking each when it is there is the
/// only way to match.)
fn split_tex_name(name: &str) -> Option<(&str, bool, Option<&str>, bool)> {
    for base in ["texture", "texelFetch", "textureGather"] {
        let Some(mut rest) = name.strip_prefix(base) else { continue };
        let proj = if let Some(r) = rest.strip_prefix("Proj") {
            rest = r;
            true
        } else {
            false
        };
        let mut lod_grad = None;
        for g in ["Lod", "Grad"] {
            if let Some(r) = rest.strip_prefix(g) {
                rest = r;
                lod_grad = Some(g);
                break;
            }
        }
        let offset = if let Some(r) = rest.strip_prefix("Offset") {
            rest = r;
            true
        } else {
            false
        };
        if rest.is_empty() {
            return Some((base, proj, lod_grad, offset));
        }
    }
    None
}

pub fn parse_tex_name(name: &str) -> Option<TexCall> {
    let name = legacy_texture_function(name).map(|l| l.modern).unwrap_or(name);
    if !(name.starts_with("texture") || name.starts_with("texelFetch")) {
        return None;
    }
    let (base, proj, lod_grad, offset) = split_tex_name(name)?;
    let mut base = match base {
        "texture" => TexBase::Texture,
        "texelFetch" => TexBase::TexelFetch,
        _ => TexBase::TextureGather,
    };
    match lod_grad {
        Some("Lod") => base = TexBase::TextureLod,
        Some("Grad") => base = TexBase::TextureGrad,
        _ => {}
    }
    Some(TexCall { base, proj, offset })
}

pub fn coord_size(st: &SamplerType) -> i64 {
    match st.dim {
        SamplerDim::D1 | SamplerDim::Buffer => 1,
        SamplerDim::D2 | SamplerDim::Rect => 2,
        SamplerDim::D3 | SamplerDim::Cube => 3,
    }
}

/// Sampler state word p.w for non-multisample samplers (see GLContextDraw.updateSamplerStates):
///  bits 0-5 wrap S/T/R (2 bits each: 0 repeat, 1 clamp to edge, 2 mirrored repeat, 3 clamp to border),
///  bit 6 mag linear, bit 7 min linear, bits 8-9 mipmap mode (0 none, 1 nearest, 2 linear),
///  bits 10-12 compare func (GL_NEVER + n), bits 13-14 reduction mode (ARB_texture_filter_minmax: 0 weighted
///  average, 1 min, 2 max; only the manual paths of the border texel variant apply it).
/// l = (min lod, max lod).
pub const SAMPLER_DEFAULT_STATE: &str = "_WSmpState(vec4<f32>(0.0f), vec4<i32>(0i, 0i, 0i, 0xd00i), vec4<f32>(-1000.0f, 1000.0f, 0.0f, 0.0f))";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_tex_name_is_the_pattern() {
        let re = Regex::new(r"^(texture|texelFetch|textureGather)(Proj)?(Lod|Grad)?(Offset)?$").unwrap();
        let parts = ["texture", "texelFetch", "textureGather", "Gather", "Proj", "Lod", "Grad", "Offset", "Clamp", "x"];
        let mut names: Vec<String> = vec![String::new()];
        let mut level = vec![String::new()];
        for _ in 0..4 {
            level = level.iter().flat_map(|p| parts.iter().map(move |q| format!("{p}{q}"))).collect();
            names.extend(level.iter().cloned());
        }
        for n in &names {
            let want = re.captures(n).map(|m| {
                (m[1].to_string(), m.get(2).is_some(), m.get(3).map(|x| x.as_str().to_string()), m.get(4).is_some())
            });
            let got = split_tex_name(n).map(|(b, p, lg, o)| (b.to_string(), p, lg.map(str::to_string), o));
            assert_eq!(got, want, "{n:?}");
        }
    }
}
