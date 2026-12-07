//! `emit_texture` and emulated sampler state. Ports `src/glsl/builtins/texture.ts`.
//!
//! The TS function is one long body with closures over its local state; here the shared state is the `Tx` struct and the
//! closures / later sections are methods of it, in `texture_lookup.rs` (manual sampling, integer textures, gathers) and
//! `texture_sample.rs` (shadow lookups, sampler-state fixes and the final sampling calls).

use std::sync::LazyLock;

use regex::Regex;

use crate::ast::{Expr, ExprKind};
use crate::consteval::ConstScalar;
use crate::error::{CompileError, Result};
use crate::jsnum;
use crate::translator::ast_walk::expr_key;
use crate::translator::stage_types::ShaderStage;
use crate::translator::symbols::EV;
use crate::translator::Translator;
use crate::types::{type_name, vec, GType, SampledKind, SamplerDim, SamplerType, ScalarKind, FLOAT, INT};

use super::signatures::{legacy_texture_function, BUFFER_TEXTURE_WIDTH};
use super::special::{coord_size, parse_tex_name, TexBase, TexCall};
use super::texture_helpers::{check_es_texture_overload, emit_query_lod};

static RE_ES100_LOD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^texture(2D|2DProj|Cube)Lod$").unwrap());
static RE_LEGACY_DIM: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:texture|shadow|texelFetch|textureSize)(1DArray|2DArray|2DRect|1D|2D|3D|Cube|Buffer)").unwrap());

pub(super) fn arg_at<T>(v: &[T], i: usize) -> Result<&T> {
    v.get(i).ok_or_else(|| CompileError::internal("Cannot read properties of undefined"))
}

pub(super) const XYZW: &str = "xyzw";

/// What a texel outside an image or buffer view reads (Vulkan robustImageAccess2): zeros, and one in alpha for a format
/// without that channel, which the record `state` of the view flags (`p.y` bit 18).
/// A null descriptor (Vulkan nullDescriptor) is a stand-in image its sampler state record flags: every query of it
/// answers zero.
fn null_zero(tr: &mut Translator, tex: &str, e: EV) -> Result<EV> {
    if !tr.robust_images() {
        return Ok(e);
    }
    let Some(state) = tr.sampler_state(tex) else { return Ok(e) };
    let zero = tr.wgsl_type(&e.ty)?;
    Ok(EV::new(format!("select({}, {zero}(), ({state}.p.y & 524288) != 0)", e.code), e.ty))
}

fn oob_texel(tr: &mut Translator, vec4_t: &GType, state: &str) -> Result<String> {
    let wv = tr.wgsl_type(vec4_t)?;
    let sc = tr.wgsl_type(&vec(crate::types::scalar_kind(vec4_t).unwrap_or(ScalarKind::Float), 1))?;
    Ok(format!("{wv}({sc}(), {sc}(), {sc}(), {sc}(({state}.p.y >> 18) & 1))"))
}

/// The shared state of one `emitTexture` call (the TS closures' captured locals).
pub(super) struct Tx<'a> {
    pub name: String,
    pub args: &'a [EV],
    pub line: i64,
    pub st: SamplerType,
    pub tex: String,
    pub smp: String,
    pub call: TexCall,
    pub frag: bool,
    pub vec4_t: GType,
    /// `smpState`: the emulated sampler state expression of a float 2D-style texture.
    pub smp_state: Option<String>,
    // -- coordinate argument --
    pub p: EV,
    pub psize: usize,
    pub next: usize,
    pub ref_: Option<String>,
    pub coords: String,
    pub layer: String,
    pub offset_arg: Option<String>,
    /// The offset is a value WGSL cannot take as an argument (not a constant, or outside [-8, 7]): the lookup is made by hand
    /// (Vulkan, VK_KHR_maintenance8).
    pub manual_offset: bool,
    /// The hand-made lookup computes its level of detail (derivatives included) ahead of the call, in `pre`, where the
    /// control flow is uniform: its caller branches on the sampler's state around it.
    pub hoist_lambda: bool,
    // -- non-seamless cube maps --
    pub ns_state: Option<String>,
    pub ns_dir: String,
}

impl Tx<'_> {
    /// `comp(i)`.
    pub(super) fn comp(&self, i: usize) -> String {
        if self.psize == 1 {
            self.p.code.clone()
        } else {
            format!("{}.{}", self.p.code, XYZW.get(i..i + 1).unwrap_or("undefined"))
        }
    }

    /// `comps(from, n)`.
    pub(super) fn comps(&self, from: usize, n: usize) -> String {
        if n == 1 {
            self.comp(from)
        } else {
            let end = (from + n).min(4);
            format!("{}.{}", self.p.code, XYZW.get(from.min(4)..end).unwrap_or(""))
        }
    }
}

/// Emit texture sampling/query builtins. `internal`: a lookup the translator lowered another built-in to (e.g.
/// textureClampARB to textureLod), exempt from the checks that apply to user-written calls (TS default false).
pub fn emit_texture(
    tr: &mut Translator,
    name: &str,
    args: &[EV],
    line: i64,
    pre: &mut Vec<String>,
    arg_exprs: &[Expr],
    internal: bool,
) -> Result<Option<EV>> {
    // (A texture sampled with a sampler of its own takes the state of that pair, whichever lookup reads it.)
    let outer = std::mem::replace(&mut tr.lookup_smp, args.first().and_then(|a| a.handles.as_ref()).and_then(|h| h.first()).map(|h| h.smp.clone()).unwrap_or_default());
    let r = match plain_record(tr, name, args) {
        Some(guard) => plain_or_emulated(tr, &guard, name, args, line, pre, arg_exprs, internal),
        None => emit_texture_lookup(tr, name, args, line, pre, arg_exprs, internal),
    };
    tr.lookup_smp = outer;
    r
}

/// Vulkan: the condition under which a lookup can be the hardware's own (`vk_plain[<record>]`), for a float lookup of one texture
/// whose sampler state the translated code emulates (border colors, mirror clamps, swizzles, unnormalized coordinates, a LOD bias,
/// see `vk-core`'s `sampler_state`). Most samplers have none of it, and the code that emulates it (gradients and levels of detail
/// by hand, the record read for every lookup, the swizzle as an array indexed at run time) costs several times the lookup on some
/// GPUs even where it changes nothing. The pipeline knows the records of a draw before it makes the draw's WebGPU pipeline: its
/// modules declare `vk_plain` a constant array, `true` for the records that need no emulation (see `vk_shader::plain_variant`),
/// and the branch the constant does not take is dead code. None: the lookup is always emulated (a shadow lookup, a gather, an
/// integer texture, an element of an array of textures, an offset the hardware cannot take, a fetch that may fall outside).
fn plain_record(tr: &mut Translator, name: &str, args: &[EV]) -> Option<String> {
    // (The elements of a dynamically indexed array are looked up in the cases of a selection that holds the sampling calls alone,
    // the emulation made once before it: see `texture_dyn`.)
    if !tr.vulkan_env() || tr.plain_lookup || tr.pool_layer.is_some() || tr.dyn_manual.is_some() {
        return None;
    }
    let s = args.first()?;
    let GType::Sampler(st) = &s.ty else { return None };
    if st.bh || st.shadow || st.ms || st.s != SampledKind::Float || st.dim == SamplerDim::Buffer || s.dyn_index.is_some() {
        return None;
    }
    let handles = s.handles.as_ref()?;
    if handles.len() != 1 || handles[0].layer.is_some() || args.iter().any(|a| a.effects) {
        return None;
    }
    let call = parse_tex_name(name)?;
    let oi = match call.base {
        TexBase::Texture => 2,
        TexBase::TextureLod => 3,
        TexBase::TextureGrad => 4,
        // (A fetch outside the image reads zeros with the alpha of the view's format: `oob_texel`.)
        TexBase::TexelFetch if !tr.robust_images() => 0,
        _ => return None,
    };
    // (WGSL takes constant texel offsets in [-8, 7]; others are applied by the lookups by hand, which read the record.)
    if call.offset && oi > 0 {
        let cv = args.get(oi)?.const_val.as_ref()?;
        if cv.v.iter().any(|v| !(-8.0..=7.0).contains(&crate::consteval::num(Some(v)))) {
            return None;
        }
    }
    let (tex, smp) = (handles[0].tex.clone(), handles[0].smp.clone());
    let record = tr.sampler_pair_state(&tex, &smp)?;
    plain_guard(&record)
}

/// `vk_plain[<record>]` for the record `vk_state.smp[<record>]` of a lookup, if the record is one the module names (not one of an
/// element of a pooled array, which is found at run time).
pub(super) fn plain_guard(record: &str) -> Option<String> {
    let index = record.strip_prefix("vk_state.smp[")?.strip_suffix(']')?;
    (index.starts_with("0u/*@smp:") && index.ends_with("*/") && !index.contains('+')).then(|| format!("vk_plain[{index}]"))
}

/// The lookup twice, the hardware's and the emulated one, each in the branch of `guard` that takes it (see [`plain_record`]).
#[allow(clippy::too_many_arguments)]
fn plain_or_emulated(tr: &mut Translator, guard: &str, name: &str, args: &[EV], line: i64, pre: &mut Vec<String>, arg_exprs: &[Expr], internal: bool) -> Result<Option<EV>> {
    let mut emulated_pre = Vec::new();
    let Some(emulated) = emit_texture_lookup(tr, name, args, line, &mut emulated_pre, arg_exprs, internal)? else {
        pre.extend(emulated_pre);
        return Ok(None);
    };
    tr.plain_lookup = true;
    let mut plain_pre = Vec::new();
    let plain = emit_texture_lookup(tr, name, args, line, &mut plain_pre, arg_exprs, internal);
    tr.plain_lookup = false;
    let plain = match plain {
        Ok(Some(p)) if p.ty == emulated.ty && (p.code != emulated.code || plain_pre != emulated_pre) => p,
        _ => {
            pre.extend(emulated_pre);
            return Ok(Some(emulated));
        }
    };
    let v = tr.fresh("t");
    let ty = tr.wgsl_type(&emulated.ty)?;
    // (A statement of a branch may end in a comment: each is a line of its own.)
    let block = |stmts: Vec<String>, value: &str| stmts.into_iter().chain([format!("{v} = {value};")]).collect::<Vec<_>>().join("\n");
    pre.push(format!("var {v}: {ty};"));
    pre.push(format!("if ({guard}) {{\n{}\n}} else {{\n{}\n}}", block(plain_pre, &plain.code), block(emulated_pre, &emulated.code)));
    Ok(Some(EV::new(v, emulated.ty)))
}

fn emit_texture_lookup(
    tr: &mut Translator,
    name: &str,
    args: &[EV],
    line: i64,
    pre: &mut Vec<String>,
    arg_exprs: &[Expr],
    internal: bool,
) -> Result<Option<EV>> {
    if let Some(GType::Sampler(st)) = args.first().map(|a| &a.ty) {
        if st.bh {
            return tr.bindless_call(args, line, pre, &mut |tr, a, p| emit_texture(tr, name, a, line, p, arg_exprs, internal));
        }
    }
    let s = match args.first() {
        Some(s) if matches!(s.ty, GType::Sampler(_)) && s.handles.as_ref().map(|h| !h.is_empty()).unwrap_or(false) => s,
        _ => return tr.fail(line, format!("{name}: first argument must be a sampler")),
    };
    let GType::Sampler(st) = &s.ty else { unreachable!() };
    let st = *st;
    // An element of a pooled array of textures is read through the lookups of the SPIR-V front end that know its layer.
    if tr.pool_layer.is_none() && s.handles.as_ref().is_some_and(|h| h.iter().any(|h| h.layer.is_some())) {
        return tr.fail(line, format!("{name}: an element of a pooled array of textures"));
    }
    if tr.es_version != 0 {
        check_es_texture_overload(tr, name, &st, args.len(), line)?;
    }
    // textureGather*: 2D, 2D array, cube (array) and rectangle samplers only; no offsets for cube maps (GLSL 4.60 section 8.9.4).
    if name.starts_with("textureGather")
        && (st.dim == SamplerDim::D3 || st.dim == SamplerDim::D1 || st.dim == SamplerDim::Buffer || st.ms || (st.dim == SamplerDim::Cube && name != "textureGather"))
    {
        return tr.fail(line, format!("no matching overloaded function found for '{name}' with a {} sampler", st.dim.as_str()));
    }
    // ESSL 1.00 section 8.7: the Lod lookups exist in vertex shaders only (fragment shaders: EXT_shader_texture_lod's *LodEXT).
    if tr.es_version == 100 && tr.stage != ShaderStage::Vertex && RE_ES100_LOD.is_match(name) {
        return tr.fail(line, format!("'{name}' is only available in vertex shaders"));
    }
    let mut name: String = name.to_string();
    let legacy = legacy_texture_function(&name);
    if let Some(legacy) = legacy {
        // The dimension in a legacy name selects the sampler type (texture2D needs a sampler2D, shadow2D a sampler2DShadow).
        let want = RE_LEGACY_DIM.captures(&name).and_then(|m| m.get(1)).map(|m| m.as_str().to_string());
        let have = format!("{}{}", if st.dim == SamplerDim::Rect { "2DRect" } else { st.dim.as_str() }, if st.arrayed { "Array" } else { "" });
        if let Some(want) = want {
            if (want != have || (legacy.modern != "textureSize" && legacy.shadow != st.shadow)) && !st.ms {
                return tr.fail(line, format!("no matching overload for builtin '{name}({}, ...)'", type_name(&s.ty)));
            }
        }
        if legacy.modern == "textureSize" || legacy.modern.starts_with("texelFetch") {
            name = legacy.modern.to_string();
        }
    }
    let (tex, smp) = {
        let h = &s.handles.as_ref().map(|h| h[0].clone()).unwrap_or_else(|| crate::translator::symbols::Handle { tex: String::new(), smp: String::new(), layer: None });
        (h.tex.clone(), h.smp.clone())
    };
    let smp_state = if st.s == SampledKind::Float && !st.shadow && !st.ms && st.dim != SamplerDim::Buffer { tr.sampler_pair_state(&tex, &smp) } else { None };
    let frag = tr.stage == ShaderStage::Fragment;
    let result_scalar: ScalarKind = st.s.scalar();
    let vec4_t: GType = vec(result_scalar, 4);
    let cs = coord_size(&st) as usize;
    let lay: usize = if st.arrayed { 1 } else { 0 };
    let placeholder_call = TexCall { base: TexBase::Texture, proj: false, offset: false };
    let mut tx = Tx {
        name: name.clone(),
        args,
        line,
        st,
        tex: tex.clone(),
        smp,
        call: placeholder_call,
        frag,
        vec4_t: vec4_t.clone(),
        smp_state,
        p: EV::new("", GType::Void),
        psize: 0,
        next: 2,
        ref_: None,
        coords: String::new(),
        layer: String::new(),
        offset_arg: None,
        manual_offset: false,
        hoist_lambda: false,
        ns_state: None,
        ns_dir: String::new(),
    };

    if st.ms {
        // Multisample samplers go through helpers generated by the linker for the binding's representation
        // (texture_multisampled_2d, or a per-sample layered texture_2d_array; see msSamplerBinding).
        tr.sampler_state(&tex);
        if name == "textureSize" {
            if args.get(1).is_some() {
                return tr.fail(line, format!("no matching overload for 'textureSize' with a level of detail for a {}", type_name(&GType::Sampler(st))));
            }
            let c = format!("_wms_size_{tex}()");
            let size = if st.arrayed { EV::new(c, vec(ScalarKind::Int, 3)) } else { EV::new(format!("{c}.xy"), vec(ScalarKind::Int, 2)) };
            return Ok(Some(null_zero(tr, &tex, size)?));
        }
        if name == "textureSamples" {
            return Ok(Some(null_zero(tr, &tex, EV::new(format!("_wms_samples_{tex}()"), INT))?));
        }
        if name == "texelFetch" {
            if args.get(2).is_none() {
                return tr.fail(line, "texelFetch requires a sample argument");
            }
            let pc = tr.coerce(arg_at(args, 1)?, &vec(ScalarKind::Int, if st.arrayed { 3 } else { 2 }), line)?;
            let p = tr.hoist(&pc, pre, false)?;
            let smp = tr.coerce(&args[2], &INT, line)?.code;
            let code = format!(
                "_wms_load_{tex}({}, {}, {smp})",
                if st.arrayed { format!("{}.xy", p.code) } else { p.code.clone() },
                if st.arrayed { format!("{}.z", p.code) } else { "0i".to_string() }
            );
            return tx.swz(tr, EV::new(code, vec4_t)).map(Some);
        }
    }

    // Queries.
    if name == "textureSize" {
        let has_lod = !(st.ms || st.dim == SamplerDim::Rect || st.dim == SamplerDim::Buffer);
        if tr.es_version != 0 && has_lod != args.get(1).is_some() {
            return tr.fail(
                line,
                format!(
                    "no matching overload for 'textureSize' {} a level of detail for a {}",
                    if has_lod { "without" } else { "with" },
                    type_name(&GType::Sampler(st))
                ),
            );
        }
        let lod = match args.get(1) {
            Some(a) => tr.coerce(a, &INT, line)?.code,
            None => "0i".to_string(),
        };
        // Level sizes derive from the base level: the view may hold only the base level (non-mipmap
        // min filter) while GL still answers for every level.
        let uv = format!("vec{}<u32>", if st.dim == SamplerDim::D3 { 3 } else { 2 });
        let dims = if !has_lod {
            format!("textureDimensions({tex})")
        } else if lod == "0i" {
            format!("textureDimensions({tex}, 0i)")
        } else {
            format!("max(textureDimensions({tex}, 0i) >> {uv}(min(u32({lod}), 31u)), {uv}(1u))")
        };
        let (code, ty): (String, GType);
        match st.dim {
            SamplerDim::D1 => {
                if st.arrayed {
                    code = format!("vec2<i32>(i32({dims}.x), i32(textureNumLayers({tex})))");
                    ty = vec(ScalarKind::Int, 2);
                } else {
                    code = format!("i32({dims}.x)");
                    ty = INT;
                }
            }
            SamplerDim::Buffer => {
                // The texel count (clamped to GL_MAX_TEXTURE_BUFFER_SIZE) is in the sampler state: the 2D mirror has whole rows.
                let state = tr.sampler_state(&tex);
                code = match state {
                    Some(state) => format!("{state}.p.w"),
                    // A Vulkan texel buffer is a texture of its own (no sampler): its record is found by the texture's name.
                    None if tr.vulkan_env() => format!("vk_state.smp[{}].p.w", tr.smp_record(&tex)),
                    None => format!("i32({dims}.x * {dims}.y)"),
                };
                ty = INT;
            }
            SamplerDim::D3 => {
                code = format!("vec3<i32>({dims})");
                ty = vec(ScalarKind::Int, 3);
            }
            _ => {
                if st.arrayed && st.dim == SamplerDim::Cube && st.s != SampledKind::Float {
                    code = format!("vec3<i32>(vec2<i32>({dims}), i32(textureNumLayers({tex})) / 6i)");
                    ty = vec(ScalarKind::Int, 3);
                } else if st.arrayed {
                    code = format!("vec3<i32>(vec2<i32>({dims}), i32(textureNumLayers({tex})))");
                    ty = vec(ScalarKind::Int, 3);
                } else {
                    code = format!("vec2<i32>({dims})");
                    ty = vec(ScalarKind::Int, 2);
                }
            }
        }
        return null_zero(tr, &tex, EV::new(code, ty)).map(Some);
    }
    if name == "textureQueryLevels" {
        return null_zero(tr, &tex, EV::new(format!("i32(textureNumLevels({tex}))"), INT)).map(Some);
    }
    if name == "textureSamples" {
        return null_zero(tr, &tex, EV::new(format!("i32(textureNumSamples({tex}))"), INT)).map(Some);
    }
    if name == "textureQueryLod" || name == "textureQueryLOD" {
        // textureQueryLOD is the GL_ARB_texture_query_lod spelling of the GLSL 4.00 built-in.
        if name == "textureQueryLOD" && !tr.extension_enabled("GL_ARB_texture_query_lod") {
            return tr.fail(line, format!("no matching overloaded function found: {name}"));
        }
        // GLSL 4.60 section 8.9.1: "available only in fragment shaders" (implicit derivatives); GL_NV_compute_shader_derivatives.
        if tr.stage != ShaderStage::Fragment && !tr.compute_derivatives() {
            return tr.fail(line, format!("{name}() is only available in fragment shaders"));
        }
        if st.dim == SamplerDim::Rect || st.dim == SamplerDim::Buffer {
            return tr.fail(line, format!("{name}: no overload for this sampler type"));
        }
        let lod = emit_query_lod(tr, &st, &tex, args, line, pre)?;
        return null_zero(tr, &tex, lod).map(Some);
    }
    let call = if name == "textureGatherOffsets" {
        Some(TexCall { base: TexBase::TextureGather, proj: false, offset: true })
    } else {
        parse_tex_name(&name)
    };
    let Some(call) = call else { return Ok(None) };
    tx.call = call;
    tx.name = name.clone();
    // textureGrad(s, P, dFdx(P), dFdy(P)) is the implicit-derivative lookup: sampled as texture() so that the GPU selects
    // the same level (explicit gradients take another LOD formula on some GPUs; Piglit arb_shader_texture_lod texgrad
    // compares texture2DGradARB with texture2D).
    if call.base == TexBase::TextureGrad && !call.proj && tr.stage == ShaderStage::Fragment && st.dim != SamplerDim::Rect && arg_exprs.len() >= 4 && args.len() >= 4 {
        let d = |e: Option<&Expr>, f: &str| -> bool {
            match e.map(|e| &e.kind) {
                Some(ExprKind::Call { name: n, args: a, .. }) => n == f && a.len() == 1 && expr_key(&a[0]) == expr_key(&arg_exprs[1]),
                _ => false,
            }
        };
        if d(arg_exprs.get(2), "dFdx") && d(arg_exprs.get(3), "dFdy") {
            let nargs: Vec<EV> = if call.offset { vec![args[0].clone(), args[1].clone(), arg_at(args, 4)?.clone()] } else { vec![args[0].clone(), args[1].clone()] };
            return emit_texture(tr, if call.offset { "textureOffset" } else { "texture" }, &nargs, line, pre, &[], internal);
        }
    }
    // EXT_texture_shadow_lod: explicit LOD lookups of 2D array and cube shadow samplers.
    if call.base == TexBase::TextureLod
        && !call.proj
        && st.shadow
        && ((st.dim == SamplerDim::D2 && st.arrayed) || st.dim == SamplerDim::Cube)
        && legacy.is_none()
        && !internal
        && !tr.extension_enabled("GL_EXT_texture_shadow_lod")
    {
        return tr.fail(line, format!("'{name}' with a {} requires GL_EXT_texture_shadow_lod", type_name(&GType::Sampler(st))));
    }
    if call.base == TexBase::TextureGather && name != "texture4" {
        tr.gs5_feature(&format!("{name}()"), line, &["GL_ARB_texture_gather"])?;
    }
    if call.offset && call.base != TexBase::TextureGather && tr.glsl_source {
        // The offset must be a constant expression within [gl_MinProgramTexelOffset, gl_MaxProgramTexelOffset]
        // (GLSL 4.60 section 8.9.2, ESSL 3.00 section 8.8).
        let oi = match call.base {
            TexBase::TexelFetch => {
                if st.dim == SamplerDim::Rect {
                    2
                } else {
                    3
                }
            }
            TexBase::TextureLod => 3,
            TexBase::TextureGrad => 4,
            _ => 2,
        };
        if let Some(o) = args.get(oi) {
            let Some(cv) = &o.const_val else {
                return tr.fail(line, format!("{name}: offset must be a constant expression"));
            };
            let lo = tr.builtin_constant("gl_MinProgramTexelOffset");
            let hi = tr.builtin_constant("gl_MaxProgramTexelOffset");
            for v in &cv.v {
                if let ConstScalar::Num(x) = v {
                    if *x < lo as f64 || *x > hi as f64 {
                        return tr.fail(line, format!("{name}: offset value {} out of range [{lo}, {hi}]", jsnum::fmt(*x)));
                    }
                }
            }
        }
    }

    // Vulkan: WGSL takes only constant offsets in [-8, 7]; any other value (a runtime offset, VK_KHR_maintenance8) is applied by
    // the hand-made lookups, which read the texels with textureLoad.
    if call.offset && tr.vulkan_env() && st.dim != SamplerDim::Cube && !matches!(call.base, TexBase::TextureGather | TexBase::TexelFetch) {
        let oi = match call.base {
            TexBase::TextureLod => 3,
            TexBase::TextureGrad => 4,
            _ => 2,
        };
        tx.manual_offset = args.get(oi).is_none_or(|o| o.const_val.as_ref().is_none_or(|cv| cv.v.iter().any(|v| !(-8.0..=7.0).contains(&crate::consteval::num(Some(v))))));
    }

    // texelFetch
    if call.base == TexBase::TexelFetch {
        let n = if st.dim == SamplerDim::Buffer { 1 } else { cs + lay };
        let p0 = tr.coerce(arg_at(args, 1)?, &vec(ScalarKind::Int, n as u32), line)?;
        if st.dim == SamplerDim::Buffer {
            let p = tr.hoist(&p0, pre, false)?;
            let w = BUFFER_TEXTURE_WIDTH;
            // (An element of a pooled array of texel buffers is a layer of the array's mirror texture, which has its own record.)
            let layer = tr.pool_layer.as_ref().map_or(String::new(), |l| format!("{l}, "));
            let mut code = format!("textureLoad({tex}, vec2<i32>({} % {w}i, {} / {w}i), {layer}0i)", p.code, p.code);
            let record = format!("vk_state.smp[{}]", tr.smp_record(&tex));
            if tr.vulkan_env() && st.s == SampledKind::Float {
                // A format whose mirror texture has another channel order reads swizzled: its record says so.
                code = sampler_fix(tr, &code, Some(&record), None, 2, None, None)?;
            }
            if tr.robust_images() {
                // A texel past the view's count (or of a null view, whose record counts none) reads zeros.
                let oob = oob_texel(tr, &vec4_t, &record)?;
                code = format!("select({oob}, {code}, i32({}) >= 0 && {} < {record}.p.w)", p.code, p.code);
            }
            return tx.swz(tr, EV::new(code, vec4_t)).map(Some);
        }
        let mut lod_or_sample = "0i".to_string();
        let mut next = 2usize;
        if st.dim != SamplerDim::Rect {
            if args.get(2).is_none() {
                return tr.fail(line, "texelFetch requires a lod/sample argument");
            }
            lod_or_sample = tr.coerce(&args[2], &INT, line)?.code;
            next = 3;
        }
        let mut p = p0.clone();
        if call.offset {
            let off = tr.coerce(arg_at(args, next)?, &vec(ScalarKind::Int, cs as u32), line)?;
            let h = tr.hoist(&p0, pre, false)?;
            p = if st.arrayed {
                EV::new(
                    format!("{}({}.{} + {}, {}.{})", tr.wgsl_type(&p0.ty)?, h.code, &"xyz"[..cs], off.code, h.code, &XYZW[cs..cs + 1]),
                    p0.ty.clone(),
                )
            } else {
                EV::new(format!("({} + {})", h.code, off.code), p0.ty.clone())
            };
        }
        let coords: String;
        let mut layer = String::new();
        let ph = if st.arrayed || st.dim == SamplerDim::D1 { tr.hoist(&p, pre, false)? } else { p.clone() };
        if st.dim == SamplerDim::D1 {
            coords = if st.arrayed { format!("vec2<i32>({}.x, 0i)", ph.code) } else { format!("vec2<i32>({}, 0i)", ph.code) };
            if st.arrayed {
                layer = format!("{}.y", ph.code);
            }
        } else if st.arrayed {
            coords = format!("{}.{}", ph.code, &"xyz"[..cs]);
            layer = format!("{}.{}", ph.code, &XYZW[cs..cs + 1]);
        } else {
            coords = ph.code.clone();
        }
        if st.shadow {
            return tr.fail(line, "texelFetch on a shadow sampler is not allowed");
        }
        let (coords_code, layer_code) = (coords.clone(), layer.clone());
        let lod_or_sample_code = lod_or_sample.clone();
        let mut parts = vec![tex.clone(), coords];
        if !layer.is_empty() {
            parts.push(layer);
        }
        parts.push(lod_or_sample);
        let mut fetched = format!("textureLoad({})", parts.join(", "));
        if tr.robust_images() {
            // A texel outside the image (a coordinate, layer, level or sample out of range) reads zeros.
            let level = if st.ms { format!("u32({lod_or_sample_code}) < textureNumSamples({tex})") } else { format!("u32({lod_or_sample_code}) < textureNumLevels({tex})") };
            let dims = if st.ms { format!("textureDimensions({tex})") } else { format!("textureDimensions({tex}, {lod_or_sample_code})") };
            let vec_n = if st.dim == SamplerDim::D3 { 3 } else { 2 };
            let mut cond = format!("all(vec{vec_n}<u32>({coords_code}) < {dims}) && {level}");
            if !layer_code.is_empty() {
                cond.push_str(&format!(" && u32({layer_code}) < textureNumLayers({tex})"));
            }
            let state = tr.sampler_state(&tex);
            if let (Some(state), true, false) = (&state, tr.filter_minmax(), st.ms) {
                // (Vulkan, VK_EXT_image_view_min_lod) A level below the view's minimum level reads zeros too.
                cond.push_str(&format!(" && {lod_or_sample_code} >= i32(floor({state}.l.w))"));
            }
            let oob = match &state {
                Some(state) => oob_texel(tr, &vec4_t, state)?,
                None => format!("{}()", tr.wgsl_type(&vec4_t)?),
            };
            fetched = format!("select({oob}, {fetched}, {cond})");
        }
        let fstate = if st.s == SampledKind::Float && !st.ms { tr.sampler_state(&tex) } else { None };
        if let Some(fstate) = fstate {
            // EXT_texture_sRGB_decode: texelFetch decodes sRGB texels even with SKIP_DECODE_EXT (the binding is then a
            // linear view: sampler state flag 4096).
            tr.helper(
                "_w_srgb_fetch",
                "fn _w_srgb_fetch(v: vec4<f32>, st: _WSmpState) -> vec4<f32> {
  if ((st.p.y & 4096) == 0) { return v; }
  let c = clamp(v.rgb, vec3<f32>(0.0f), vec3<f32>(1.0f));
  return vec4<f32>(select(pow((c + 0.055f) / 1.055f, vec3<f32>(2.4f)), c / 12.92f, c <= vec3<f32>(0.04045f)), v.a);
}",
            );
            fetched = format!("_w_srgb_fetch({fetched}, {fstate})");
        }
        return tx.swz(tr, EV::new(fetched, vec4_t)).map(Some);
    }

    if st.ms {
        return tr.fail(line, format!("{name} is not allowed on multisample samplers"));
    }
    if st.dim == SamplerDim::Buffer {
        return tr.fail(line, format!("{name} is not allowed on buffer samplers"));
    }

    // Coordinate argument.
    let mut psize = cs + lay + if st.shadow && !(st.dim == SamplerDim::Cube && st.arrayed) { 1 } else { 0 };
    if st.shadow && st.dim == SamplerDim::D1 {
        psize = 3;
    }
    if call.proj {
        psize = if st.shadow {
            4
        } else if cs == 1 {
            2
        } else {
            cs + 1
        };
    }
    if call.base == TexBase::TextureGather {
        psize = cs + lay;
    }
    let a1 = arg_at(args, 1)?;
    if call.proj && cs == 1 && matches!(a1.ty, GType::Vector(_, 4)) {
        psize = 4;
    }
    if call.proj && cs == 2 && matches!(a1.ty, GType::Vector(_, 4)) {
        psize = 4;
    }
    let pc = tr.coerce(a1, &vec(ScalarKind::Float, psize as u32), line)?;
    let p = tr.hoist(&pc, pre, false)?;
    tx.p = p;
    tx.psize = psize;
    let mut next = 2usize;
    let mut ref_: Option<String> = None;
    let mut coords: String;
    let mut layer = String::new();
    if call.proj {
        let w = tx.comp(psize - 1);
        if st.shadow {
            ref_ = Some(format!("({} / {w})", tx.comp(2)));
        }
        coords = if cs == 1 { format!("({} / {w})", tx.comp(0)) } else { format!("({} / {w})", tx.comps(0, cs)) };
    } else {
        coords = tx.comps(0, cs);
        if st.arrayed {
            layer = format!("i32(floor({} + 0.5f))", tx.comp(cs));
        }
        if st.shadow {
            if st.dim == SamplerDim::Cube && st.arrayed {
                ref_ = Some(tr.coerce(arg_at(args, 2)?, &FLOAT, line)?.code);
                next = 3;
            } else {
                ref_ = Some(tx.comp(psize - 1));
            }
        }
    }
    // Fixed-point depth textures: the reference is clamped to [0, 1] before the comparison (GL 4.6 §8.23.1; flag 2048
    // of the sampler state, set for UNORM depth formats).
    if st.shadow {
        if let Some(r) = ref_.clone() {
            if let Some(smp) = tr.sampler_state(&tex) {
                let e = EV::new(format!("select({r}, clamp({r}, 0.0f, 1.0f), ({smp}.p.y & 2048) != 0)"), FLOAT);
                ref_ = Some(tr.hoist(&e, pre, false)?.code);
            }
        }
    }
    if call.base == TexBase::Texture && tr.stage != ShaderStage::Fragment && args.len() > (if call.offset { next + 1 } else { next }) {
        return tr.fail(line, format!("{name}: the bias parameter is only available in fragment shaders"));
    }
    if st.dim == SamplerDim::D1 {
        coords = format!("vec2<f32>({coords}, 0.5f)");
    }
    // Rectangle textures take texel coordinates: normalized for the WebGPU sampler, which scales them back. An
    // integer coordinate (a texel edge, where nearest filtering picks the texel to its right) may come back as a
    // value just below it; a 1/4096 texel nudge keeps it on the right texel (no visible effect on linear filtering).
    if st.dim == SamplerDim::Rect {
        coords = format!("(({coords} + vec2<f32>(0.000244140625f)) / vec2<f32>(textureDimensions({tex})))");
    }
    tx.next = next;
    tx.ref_ = ref_;
    tx.coords = coords;
    tx.layer = layer;

    // Integer textures cannot be filtered/sampled in WebGPU: emulate with textureLoad (see manualSampleHelper).
    if (st.s != SampledKind::Float || (tx.manual_offset && !st.shadow)) && call.base != TexBase::TextureGather {
        return tx.integer_texture(tr, pre).map(Some);
    }

    // Float cube maps: the non-seamless module variant (TEXTURE_CUBE_MAP_SEAMLESS disabled) filters each face by
    // hand (nsCubeHelpers); `_wns_<tex>` is a module constant set by the linker for the variant.
    // Vulkan cube maps are always seamless.
    // (Vulkan: a comparison of a cube map is by hand where the sampler's record says so, see `ns_wrap`; the float lookups
    // filter face by face in `cube_reduce_helper`.)
    let ns_cube = !tr.vulkan_env() || (st.shadow && tr.filter_minmax());
    tx.ns_state = if st.dim == SamplerDim::Cube && st.s == SampledKind::Float && !st.ms && ns_cube { tr.sampler_state(&tex) } else { None };
    tx.ns_dir = if tx.ns_state.is_some() { tx.comps(0, 3) } else { String::new() };

    if call.base == TexBase::TextureGather {
        return tx.gather(tr, pre).map(Some);
    }
    if st.shadow {
        return tx.shadow_lookup(tr, pre).map(Some);
    }
    // Samplers that reduce the filtered texels to their minimum or maximum, or filter cubically (Vulkan): the lookups they
    // make are by hand.
    // (A cube map is read through the 2D array of its faces, which only a float one has; the cubic filter is for 2D images.)
    let cube_ok = st.dim == SamplerDim::Cube && !st.shadow && st.s == SampledKind::Float;
    if (tr.filter_minmax() && (st.dim != SamplerDim::Cube || cube_ok) || tr.filter_cubic() && st.dim != SamplerDim::Cube)
        && tx.smp_state.is_some()
        && !matches!(st.dim, SamplerDim::Rect | SamplerDim::Buffer)
        && !st.ms
        && matches!(call.base, TexBase::Texture | TexBase::TextureLod | TexBase::TextureGrad)
    {
        return tx.reduced_lookup(tr, pre);
    }
    tx.regular_lookup(tr, pre)
}

impl Tx<'_> {
    /// GL texture swizzle (TEXTURE_SWIZZLE_*) for lookups that do not go through samplerFix.
    pub(super) fn swz(&self, tr: &mut Translator, e: EV) -> Result<EV> {
        // Buffer textures have no swizzle state; in a compatibility context their legacy formats (ALPHA8, LUMINANCE8,
        // ... of ARB_texture_buffer_object) expand through it (see legacySwizzle).
        if self.st.shadow || (self.st.dim == SamplerDim::Buffer && !tr.compat_context()) {
            return Ok(e);
        }
        let Some(state) = tr.sampler_state(&self.tex) else { return Ok(e) };
        let t = match self.st.s {
            SampledKind::Float => "f32",
            SampledKind::Int => "i32",
            SampledKind::Uint => "u32",
        };
        let fn_ = format!("_w_swz_{t}");
        tr.helper(
            &fn_,
            &format!(
                "fn {fn_}(v: vec4<{t}>, st: _WSmpState) -> vec4<{t}> {{
  if ((st.p.y & 8) == 0) {{ return v; }}
  let s = st.p.x;
  let c = array<{t}, 6>(v.x, v.y, v.z, v.w, {t}(0), {t}(1));
  let r = vec4<{t}>(c[s & 7], c[(s >> 3) & 7], c[(s >> 6) & 7], c[(s >> 9) & 7]);
{tail}
}}",
                // (The clamps of the bits above the four codes are selected, not applied as a `max` with an always-passing bound:
                // a `max` returns the other operand for a NaN texel, which a float texture holds for the bit patterns a view of
                // another format wrote, and a GL texture never sets the bits.)
                tail = if t == "f32" {
                    "  let q = select(r, max(r, vec4<f32>(-1.0f)), (s & 4096) != 0);\n  return select(q, max(q, vec4<f32>(0.0f)), (s & 8192) != 0);"
                } else {
                    "  return r;"
                }
            ),
        );
        Ok(EV::new(format!("{fn_}({}, {state})", e.code), e.ty))
    }
}

/// Apply emulated sampler state (swizzle, border color) to a sampled float result. `size`: TS default null.
/// `lam`: the level of detail of the lookup (Vulkan: the filter the border color blends under is the magnification or the
/// minification one by it; without it a sampler with one linear filter blends it everywhere).
pub(super) fn sampler_fix(tr: &mut Translator, code: &str, st: Option<&str>, coords: Option<&str>, n: usize, size: Option<&str>, lam: Option<&str>) -> Result<String> {
    let Some(st) = st else { return Ok(code.to_string()) };
    tr.helper(
        "_w_swz",
        // (The bit above the four codes says the texture holds a signed normalized format's minimum below -1, the next that
        // nothing below zero is read: see the Vulkan sampler records.)
        "fn _w_swz(v: vec4<f32>, s: i32) -> vec4<f32> {
  let c = array<f32, 6>(v.x, v.y, v.z, v.w, 0.0f, 1.0f);
  let r = vec4<f32>(c[s & 7], c[(s >> 3) & 7], c[(s >> 6) & 7], c[(s >> 9) & 7]);
  let q = select(r, max(r, vec4<f32>(-1.0f)), (s & 4096) != 0);
  return select(q, max(q, vec4<f32>(0.0f)), (s & 8192) != 0);
}",
    );
    let Some(coords) = coords else {
        tr.helper(
            "_w_tfix0",
            "fn _w_tfix0(v: vec4<f32>, st: _WSmpState) -> vec4<f32> {
  if ((st.p.y & 8) != 0) { return _w_swz(v, st.p.x); }
  return v;
}",
        );
        return Ok(format!("_w_tfix0({code}, {st})"));
    };
    let vt = format!("vec{n}<f32>");
    // Fraction of the filter footprint inside the image along one axis (CLAMP_TO_BORDER): nearest takes the
    // border outside [0, 1); linear blends the border into the taps that fall outside.
    tr.helper(
        "_w_bfrac",
        "fn _w_bfrac(u: f32, size: f32, lin: bool) -> f32 {
  if (!lin) { return select(0.0f, 1.0f, u >= 0.0f && u < 1.0f); }
  let t = u * size - 0.5f;
  let i0 = floor(t);
  let f = t - i0;
  return select(0.0f, 1.0f - f, i0 >= 0.0f && i0 < size) + select(0.0f, f, i0 >= -1.0f && i0 + 1.0f < size);
}",
    );
    let fracs: Vec<String> = ["x", "y", "z"]
        .iter()
        .take(n)
        .enumerate()
        .map(|(i, c)| {
            format!(
                "  if ((st.p.y & {}) != 0) {{ a = a * _w_bfrac(uv.{c}, sz.{c}, lin); }}\n  if ((st.p.y & {}) != 0 && lin) {{ a = a * _w_bfrac(clamp(uv.{c}, 0.0f, 1.0f), sz.{c}, true); }}",
                1 << i,
                16 << i
            )
        })
        .collect();
    let fracs = fracs.join("\n");
    tr.helper(
        &format!("_w_tfix{n}"),
        &format!(
            "fn _w_tfix{n}(v: vec4<f32>, uv: {vt}, sz: {vt}, st: _WSmpState) -> vec4<f32> {{
  if (st.p.y == 0) {{ return v; }}
  let lin = (st.p.w & 192i) != 0i;
  var a = 1.0f;
{fracs}
  // The border color replaces texels; the swizzle applies to the filtered result. A footprint inside the image keeps the
  // texel as it is: `mix` is `border + (v - border) * a` on some back ends, which rounds small float texels.
  var r = v;
  if (a < 1.0f) {{ r = mix(st.border, v, a); }}
  if ((st.p.y & 8) != 0) {{ r = _w_swz(r, st.p.x); }}
  return r;
}}"
        ),
    );
    let size_s = match size {
        Some(s) => s.to_string(),
        None => format!("{vt}(1.0f)"),
    };
    let Some(lam) = lam else { return Ok(format!("_w_tfix{n}({code}, {coords}, {size_s}, {st})")) };
    // The state with both filter flags of the filter this level of detail takes.
    tr.helper(
        "_w_stlin",
        "fn _w_stlin(st: _WSmpState, lam: f32) -> _WSmpState {
  var s = st;
  let lin = ((st.p.w >> select(6u, 7u, clamp(lam, st.l.x, st.l.y) > 0.0f)) & 1i) != 0i;
  s.p.w = (st.p.w & ~192i) | select(0i, 192i, lin);
  return s;
}",
    );
    Ok(format!("_w_tfix{n}({code}, {coords}, {size_s}, _w_stlin({st}, {lam}))"))
}
