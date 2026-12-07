//! Shadow lookups, sampler-state fixes and the final sampling calls of `emit_texture`. Ports the last part of
//! `src/glsl/builtins/texture.ts` (see `texture.rs` for the shared state `Tx`).

use crate::error::Result;
use crate::translator::symbols::EV;
use crate::translator::Translator;
use crate::types::{vec, SampledKind, SamplerDim, ScalarKind, FLOAT};

use super::clamp_lod_bias;
use super::special::TexBase;
use super::texture::{arg_at, sampler_fix, Tx};
use super::texture_helpers::{border_texel_helpers, border_texel_helpers_ext, ns_cube_helpers, unnormalized_coords};

/// The locals of the sampler-state fix section (`fixCoords`, `lodBias`, `btState`, ...).
struct Fix {
    fix_coords: Option<String>,
    fix_n: usize,
    fix_size: Option<String>,
    /// Vulkan: the level of detail, which says whether the lookup magnifies or minifies (the border blend's filter).
    fix_lam: Option<String>,
    /// Vulkan: the coordinates before a mirror clamp folds them (the fold of a lookup with a texel offset depends on the level).
    fix_unfolded: Option<String>,
    raw_coords: String,
    ns_lam: String,
    bt_state: Option<String>,
    btx_kind: Option<&'static str>,
    btx_state: Option<String>,
}

impl Tx<'_> {
    fn layer_or_zero(&self) -> String {
        if self.layer.is_empty() { "0i".to_string() } else { self.layer.clone() }
    }

    /// A Vulkan depth comparison of a 1D / 2D (array) image at an explicit level of detail (HLSL's `SampleCmpLevelZero`, PCF loops
    /// of shadow maps). WGSL's `textureSampleCompareLevel` compares level 0 of the view only, with the filter of a magnification:
    /// where the level of detail (with the sampler's bias, clamped to its range and to the view's minimum level) selects level 0
    /// without blending another level, and the filter is the magnification filter (a level of detail of 0 or below, or the same
    /// filter both ways), the hardware compares, and only elsewhere the comparison is made by hand (up to four texel loads per
    /// level, with the wrap modes and the compare operation as data: several times the cost, in loops of 16 taps; the hardware's
    /// halved the lighting pass of RBDOOM-3-BFG). A mirror-clamp address mode (which WebGPU lacks, see `samplers.rs`) is by hand
    /// too, as in [`Self::shadow_lookup`], and so is a border one where the filter's footprint reaches past the edge. The condition
    /// is sampler state (uniform across the draw) and, for a border, where the lookup is.
    fn level_compare(&mut self, tr: &mut Translator, pre: &mut Vec<String>, smp: &str, r: &str) -> Result<EV> {
        let m = self.manual_sample(tr, pre)?;
        // A lookup at level 0 (`SampleCmpLevelZero`) of a sampler with no bias, a level range that holds 0, no minimum level of the
        // view and none of the address modes made by hand is the hardware's whatever it samples: the pipeline says so for the
        // records of a draw (`vk_plain`, see `plain_record` in `texture.rs`), and the branch by hand is dead code then.
        // (The SPIR-V front end gives a constant operand as its literal.)
        let lod_arg = arg_at(self.args, self.next)?;
        let zero_lod = match &lod_arg.const_val {
            Some(cv) => cv.v.iter().all(|v| crate::consteval::num(Some(v)) == 0.0),
            None => matches!(lod_arg.code.trim(), "0.0f" | "0.0" | "0f" | "-0.0f"),
        };
        let plain = if zero_lod { super::texture::plain_guard(smp).map(|g| format!("{g} || ")) } else { None };
        let lod = tr.coerce(arg_at(self.args, self.next)?, &FLOAT, self.line)?.code;
        self.take_offset(tr, self.next + 1)?;
        let tex = self.tex.clone();
        let lam = tr.fresh("t");
        pre.push(format!("let {lam} = clamp({lod} + {}, {smp}.l.x, {smp}.l.y);", clamp_lod_bias(&format!("bitcast<f32>({smp}.p.z)"))));
        let level0 = format!("(max({lam}, {smp}.l.w) <= 0.0f || (({smp}.p.w >> 8u) & 3i) == 0i || textureNumLevels({tex}) <= 1u)");
        let mag = format!("({lam} <= 0.0f || ((({smp}.p.w >> 6u) ^ ({smp}.p.w >> 7u)) & 1i) == 0i)");
        let hw = format!("textureSampleCompareLevel({})", self.pieces(&[r], self.offset_arg.as_deref()));
        // A border address mode (flags 1, 2, 4) reads the border only where the filter's footprint leaves the image: inside it (the
        // texels of a linear filter at least half a texel from the edges) the hardware's clamp to the edge reads the same texels.
        let border_ok = if self.st.dim == SamplerDim::D2 {
            let u = tr.fresh("t");
            let off = self.offset_arg.as_deref().map(|o| format!(" + vec2<f32>({o})")).unwrap_or_default();
            pre.push(format!("let {u} = {} * vec2<f32>(textureDimensions({tex}, 0i)){off};", self.coords));
            format!(
                "(({smp}.p.y & 7i) == 0i || (({smp}.p.w & 64i) != 0i && all({u} >= vec2<f32>(0.5f)) && all({u} <= vec2<f32>(textureDimensions({tex}, 0i)) - vec2<f32>(0.5f))) || (({smp}.p.w & 64i) == 0i && all({u} >= vec2<f32>(0.0f)) && all({u} < vec2<f32>(textureDimensions({tex}, 0i)))))"
            )
        } else {
            format!("({smp}.p.y & 7i) == 0i")
        };
        let v = tr.fresh("t");
        pre.push(format!("var {v}: f32;"));
        let plain = plain.unwrap_or_default();
        pre.push(format!("if ({plain}({level0} && {mag} && ({smp}.p.y & 896i) == 0i && {border_ok})) {{ {v} = {hw}; }} else {{ {v} = {}; }}", m.code));
        Ok(EV::new(v, FLOAT))
    }

    /// The `st.shadow` branch.
    pub(super) fn shadow_lookup(&mut self, tr: &mut Translator, pre: &mut Vec<String>) -> Result<EV> {
        let (st, tex, call, frag) = (self.st, self.tex.clone(), self.call, self.frag);
        let r = self.ref_.clone().unwrap_or_else(|| "null".to_string());
        // Explicit LOD / gradients / bias: WGSL compares only at level 0 (or implicit LOD without bias).
        let bias_given = call.base == TexBase::Texture && self.args.len() > (if call.offset { self.next + 1 } else { self.next });
        let smp = tr.sampler_state(&tex);
        if st.dim != SamplerDim::Cube && call.base == TexBase::TextureLod && !self.manual_offset && tr.vulkan_env() {
            if let Some(smp) = smp.clone() {
                return self.level_compare(tr, pre, &smp, &r);
            }
        }
        if st.dim != SamplerDim::Cube && (call.base != TexBase::Texture || bias_given || self.manual_offset) {
            return self.manual_sample(tr, pre);
        }
        if st.dim != SamplerDim::Cube {
            if let Some(smp) = smp {
                // GL_TEXTURE_LOD_BIAS (sampler state) also biases the implicit LOD of texture(): the manual comparison
                // when it is nonzero. The hardware comparison is evaluated first, outside the branch (it needs uniform
                // control flow); the manual one (up to eight texel loads per level) only in the branch that uses it:
                // the condition is sampler state, uniform across the draw.
                let m = self.manual_sample(tr, pre)?;
                self.take_offset(tr, self.next)?;
                let code = if frag {
                    format!("textureSampleCompare({})", self.pieces(&[&r], self.offset_arg.as_deref()))
                } else {
                    format!("textureSampleCompareLevel({})", self.pieces(&[&r], self.offset_arg.as_deref()))
                };
                let hw = tr.hoist(&EV::new(code, FLOAT), pre, false)?;
                // A border or a mirror-clamp address mode compares the border color (its first component is the depth, GL 4.6
                // 8.14.2), or the texels mirrored once, by hand too: WebGPU has neither mode (the sampler clamps to the edge or
                // mirror-repeats, see `samplers.rs`). (Flags 1, 2: CLAMP_TO_BORDER on s, t; 128, 256: MIRROR_CLAMP_TO_EDGE;
                // a 1D image is read at t = 0.5, so only s counts. Vulkan: every axis.)
                // GL_CLAMP (flags 16, 32) with a linear filter (64, 128 of p.w: magnification, minification) takes the border
                // past the edge too (table 8.28); with nearest filtering it is the edge clamp of the hardware sampler.
                let wrap_mask = if st.dim == SamplerDim::D1 { 129 } else { 387 };
                let clamp_mask = if st.dim == SamplerDim::D1 { 16 } else { 48 };
                let by_hand = if tr.vulkan_env() {
                    format!("(bitcast<f32>({smp}.p.z) != 0.0f || ({smp}.p.y & 903i) != 0i)")
                } else {
                    format!(
                        "(bitcast<f32>({smp}.p.z) != 0.0f || ({smp}.p.y & {wrap_mask}i) != 0i || (({smp}.p.y & {clamp_mask}i) != 0i && ({smp}.p.w & 192i) != 0i))"
                    )
                };
                let v = tr.fresh("t");
                pre.push(format!("var {v}: f32;"));
                if tr.vulkan_env() {
                    pre.push(format!("if ({by_hand}) {{ {v} = {}; }} else {{ {v} = {}; }}", m.code, hw.code));
                } else {
                    // The comparison by hand only exists in the variants whose sampler has a LOD bias or a border /
                    // mirror-clamp wrap mode: the linker keeps one of the two alternatives between the markers
                    // (`select_shadow_bias`, `ModuleOptions::shadow_bias`). Those are rare, and the code by hand (texel
                    // loads, derivatives for the LOD) inflates a shader with many lookups (Stunt Rally 3's 48 PCF taps: 3x its GPU time, even never taken) and, called in
                    // non-uniform control flow, makes the NVIDIA driver (610.57) lose the device.
                    pre.push(format!(
                        "{}if ({by_hand}) {{ {v} = {}; }} else {{ {v} = {}; }}{}{v} = {};{}",
                        crate::linker::stage_module_helpers::shadow_bias_marker_open(&tex),
                        m.code,
                        hw.code,
                        crate::linker::stage_module_helpers::SHADOW_BIAS_MARKER_ELSE,
                        hw.code,
                        crate::linker::stage_module_helpers::SHADOW_BIAS_MARKER_END
                    ));
                }
                return Ok(EV::new(v, FLOAT));
            }
        }
        let mut lambda = if self.ns_state.is_some() { self.ns_lambda(tr)? } else { String::new() };
        if self.ns_state.is_some() && tr.vulkan_env() {
            // (The level of detail has derivatives: it is made before the sampler's branch.)
            let l = tr.fresh("t");
            pre.push(format!("let {l} = {lambda};"));
            lambda = l;
        }
        if call.base == TexBase::TextureGrad {
            self.next += 2;
        } else if call.base == TexBase::TextureLod {
            self.next += 1;
        }
        self.take_offset(tr, self.next)?;
        if let Some(ns_state) = self.ns_state.clone() {
            if call.base != TexBase::Texture || bias_given {
                // Cube shadow lookups at an explicit LOD / gradient / bias (EXT_texture_shadow_lod): textureSampleCompareLevel
                // only reads level 0, so the faces are compared by hand (per-face filtering, see nsCubeHelpers; Vulkan: across the
                // edges of the faces, unless the sampler says otherwise).
                ns_cube_helpers(tr, true)?;
                self.ns_cube_border(tr)?;
                pre.push(format!("/*@cubefaces:{tex}*/"));
                return Ok(EV::new(format!("_wnsc_{tex}({}, {}, {lambda}, {r}, {ns_state})", self.ns_dir, self.layer_or_zero()), FLOAT));
            }
        }
        let hw = if frag && call.base == TexBase::Texture {
            format!("textureSampleCompare({})", self.pieces(&[&r], self.offset_arg.as_deref()))
        } else {
            format!("textureSampleCompareLevel({})", self.pieces(&[&r], self.offset_arg.as_deref()))
        };
        if let Some(ns_state) = self.ns_state.clone() {
            let ns = format!("_wnsc_{tex}({}, {}, {lambda}, {r}, {ns_state})", self.ns_dir, self.layer_or_zero());
            let code = self.ns_wrap(tr, pre, &hw, &ns, "f32")?;
            return Ok(EV::new(code, FLOAT));
        }
        Ok(EV::new(hw, FLOAT))
    }

    /// Vulkan: `coords` of the sampler fix moved by the texel offset of the call (`size` texels across): the border blends by the
    /// footprint where the offset puts it, while the lookup takes the offset in the hardware.
    fn offset_uv(&self, tr: &Translator, coords: &str, size: Option<&str>, n: usize) -> String {
        match (self.offset_arg.as_deref(), size) {
            (Some(off), Some(size)) if tr.vulkan_env() => format!("({coords} + vec{n}<f32>({off}) / {size})"),
            _ => coords.to_string(),
        }
    }

    fn fix0(&self, tr: &mut Translator, pre: &mut Vec<String>, fs: &Fix, code: &str) -> Result<EV> {
        if let (Some(lam), Some(state), Some(coords)) = (fs.fix_lam.as_deref(), self.smp_state.as_deref(), fs.fix_coords.as_deref()) {
            return self.level_fix(tr, pre, fs, code, lam, state, coords);
        }
        let uv = fs.fix_coords.as_deref().map(|c| self.offset_uv(tr, c, fs.fix_size.as_deref(), fs.fix_n));
        let c = sampler_fix(tr, code, self.smp_state.as_deref(), uv.as_deref(), fs.fix_n, fs.fix_size.as_deref(), None)?;
        Ok(EV::new(c, self.vec4_t.clone()))
    }

    /// Vulkan: the sampler state fixes (border color, swizzle) of a lookup at the level of detail `lam`. The border blends
    /// into each mip level by the footprint of that level (its own size), so a trilinear lookup of a sampler with a border
    /// mode is made of two lookups at one level each, the blended results mixed by the weight of the levels.
    #[allow(clippy::too_many_arguments)]
    fn level_fix(&self, tr: &mut Translator, pre: &mut Vec<String>, fs: &Fix, code: &str, lam: &str, state: &str, coords: &str) -> Result<EV> {
        let (tex, n) = (&self.tex, fs.fix_n);
        tr.helper(
            "_w_lvl",
            "fn _w_lvl(st: _WSmpState, lam: f32, nl: i32) -> vec3<f32> {
  let mip = (st.p.w >> 8u) & 3i;
  let l = clamp(lam, st.l.x, st.l.y);
  if (l <= 0.0f || mip == 0i || nl <= 1i) { return vec3<f32>(0.0f); }
  let q = f32(nl - 1i);
  if (mip == 1i) { return vec3<f32>(clamp(ceil(l + 0.5f) - 1.0f, 0.0f, q), 0.0f, 0.0f); }
  let lc = min(l, q);
  let l0 = floor(lc);
  return vec3<f32>(l0, min(l0 + 1.0f, q), lc - l0);
}",
        );
        // (The lookup the hardware makes is unconditional: derivatives need uniform control flow.)
        let hw = tr.fresh("t");
        pre.push(format!("let {hw} = {code};"));
        let lv = tr.fresh("t");
        pre.push(format!("let {lv} = _w_lvl({state}, {lam}, i32(textureNumLevels({tex})));"));
        let size = |c: char| format!("vec{n}<f32>(textureDimensions({tex}, i32({lv}.{c})))");
        let at = |tr: &mut Translator, c: char| -> Result<String> {
            let lod = format!("{lv}.{c}");
            let sample = format!("textureSampleLevel({})", self.pieces(&[&lod], self.offset_arg.as_deref()));
            let uv = self.offset_uv(tr, coords, Some(&size(c)), n);
            sampler_fix(tr, &sample, Some(state), Some(&uv), n, Some(&size(c)), Some(lam))
        };
        let uv = self.offset_uv(tr, coords, Some(&size('x')), n);
        let one = sampler_fix(tr, &hw, Some(state), Some(&uv), n, Some(&size('x')), Some(lam))?;
        let r = tr.fresh("t");
        pre.push(format!("var {r}: vec4<f32>;"));
        // A mirror clamp folds the coordinates with the texel offset in (the hardware adds the offset in the texels of the level it
        // reads, a level of another size than the first): each level of such a lookup folds by its own size. (Without a mirror clamp
        // the fold changes nothing, so the lookups at the two levels are the border blend's as well.)
        let (Some(unfolded), Some(off), true) = (fs.fix_unfolded.as_deref(), self.offset_arg.as_deref(), tr.vulkan_env()) else {
            let (a, b) = (at(tr, 'x')?, at(tr, 'y')?);
            pre.push(format!("if ({lv}.z > 0.0f && ({state}.p.y & 7) != 0) {{ {r} = mix({a}, {b}, {lv}.z); }} else {{ {r} = {one}; }}"));
            return Ok(EV::new(r, self.vec4_t.clone()));
        };
        let fold = |tr: &mut Translator, c: char| -> Result<String> {
            let sz = size(c);
            let folded = format!("_w_mcte{n}({unfolded}, vec{n}<f32>({off}) / {sz}, {state}.p.y)");
            let lod = format!("{lv}.{c}");
            let sample = format!("textureSampleLevel({})", self.pieces_at(&folded, &[&lod], self.offset_arg.as_deref()));
            let uv = self.offset_uv(tr, &folded, Some(&sz), n);
            sampler_fix(tr, &sample, Some(state), Some(&uv), n, Some(&sz), Some(lam))
        };
        let (a, b) = (fold(tr, 'x')?, fold(tr, 'y')?);
        let (la, lb) = (tr.fresh("t"), tr.fresh("t"));
        pre.push(format!(
            "if (({state}.p.y & 896) != 0 || ({lv}.z > 0.0f && ({state}.p.y & 7) != 0)) {{ let {la} = {a}; if ({lv}.z > 0.0f) {{ let {lb} = {b}; {r} = mix({la}, {lb}, {lv}.z); }} else {{ {r} = {la}; }} }} else {{ {r} = {one}; }}"
        ));
        Ok(EV::new(r, self.vec4_t.clone()))
    }

    /// `btxSample()`: arrays, 3D textures and (non-seamless) cube maps with stored border texels.
    fn btx_sample(&self, tr: &mut Translator, fs: &Fix) -> Result<String> {
        let (st, tex, call, next, line) = (self.st, &self.tex, self.call, self.next, self.line);
        let args = self.args;
        let k = fs.btx_kind.unwrap_or("");
        let btx_state = fs.btx_state.clone().unwrap_or_else(|| "null".to_string());
        let sb_raw = format!("bitcast<f32>({btx_state}.p.z)");
        let sb = clamp_lod_bias(&sb_raw);
        let lambda: String;
        let mut off_idx = next;
        if k == "c" {
            lambda = self.ns_lambda(tr)?;
        } else {
            let n: u32 = if k == "3" { 3 } else { 2 };
            let size = if k == "3" { format!("vec3<f32>(textureDimensions({tex}, 0i))") } else { format!("vec2<f32>(textureDimensions({tex}, 0i))") };
            let rc = if k == "3" { fs.raw_coords.clone() } else { format!("{}.xy", fs.raw_coords) };
            let rho = |dx: &str, dy: &str| format!("log2(max(length({dx} * {size}), length({dy} * {size})))");
            if call.base == TexBase::TextureLod {
                lambda = format!("({} + {sb})", tr.coerce(arg_at(args, next)?, &FLOAT, line)?.code);
                off_idx = next + 1;
            } else if call.base == TexBase::TextureGrad {
                let gn: u32 = if k == "a1" { 1 } else { n };
                let gt = if gn == 1 { FLOAT } else { vec(ScalarKind::Float, gn) };
                let mut dx = tr.coerce(arg_at(args, next)?, &gt, line)?.code;
                let mut dy = tr.coerce(arg_at(args, next + 1)?, &gt, line)?.code;
                if gn == 1 {
                    dx = format!("vec2<f32>({dx}, 0.0f)");
                    dy = format!("vec2<f32>({dy}, 0.0f)");
                }
                lambda = format!("({} + {sb})", rho(&dx, &dy));
                off_idx = next + 2;
            } else {
                let bias_idx = if call.offset { next + 1 } else { next };
                let shader_bias = match args.get(bias_idx) {
                    Some(a) => format!(" + {}", tr.coerce(a, &FLOAT, line)?.code),
                    None => String::new(),
                };
                lambda = if self.frag { format!("({} + {})", rho(&format!("dpdx({rc})"), &format!("dpdy({rc})")), clamp_lod_bias(&format!("{sb_raw}{shader_bias}"))) } else { sb.clone() };
            }
        }
        let mut off = "vec3<i32>(0i)".to_string();
        if call.offset && k != "c" {
            let ot = if k == "a1" { crate::types::INT } else { vec(ScalarKind::Int, if k == "3" { 3 } else { 2 }) };
            let o = tr.coerce(arg_at(args, off_idx)?, &ot, line)?.code;
            off = if k == "a1" {
                format!("vec3<i32>({o}, 0i, 0i)")
            } else if k == "3" {
                o
            } else {
                format!("vec3<i32>({o}, 0i)")
            };
        }
        let rc = &fs.raw_coords;
        let c4 = if k == "c" {
            format!("vec4<f32>({}, 0.0f)", self.ns_dir)
        } else if k == "3" {
            format!("vec4<f32>({rc}, 0.0f)")
        } else if k == "a1" {
            format!("vec4<f32>({rc}.x, f32({}), 0.0f, 0.0f)", self.layer)
        } else {
            format!("vec4<f32>({rc}, f32({}), 0.0f)", self.layer)
        };
        let _ = st;
        border_texel_helpers_ext(tr, k)?;
        sampler_fix(tr, &format!("_wbtx_{tex}({c4}, {lambda}, {off}, {btx_state})"), Some(&btx_state), None, 2, None, None)
    }

    /// `btSample()`: float 1D / 2D textures with stored border texels.
    fn bt_sample(&self, tr: &mut Translator, fs: &Fix) -> Result<String> {
        let (st, tex, call, next, line) = (self.st, &self.tex, self.call, self.next, self.line);
        let args = self.args;
        let bt_state = fs.bt_state.clone().unwrap_or_else(|| "null".to_string());
        let sb_raw = format!("bitcast<f32>({bt_state}.p.z)");
        let sb = clamp_lod_bias(&sb_raw);
        let size = format!("vec2<f32>(textureDimensions({tex}, 0i))");
        let rho = |dx: &str, dy: &str| format!("log2(max(length({dx} * {size}), length({dy} * {size})))");
        let lambda: String;
        let off_idx: usize;
        if call.base == TexBase::TextureLod {
            lambda = format!("({} + {sb})", tr.coerce(arg_at(args, next)?, &FLOAT, line)?.code);
            off_idx = next + 1;
        } else if call.base == TexBase::TextureGrad {
            let gn: u32 = if st.dim == SamplerDim::D1 { 1 } else { 2 };
            let mut dx = tr.coerce(arg_at(args, next)?, &vec(ScalarKind::Float, gn), line)?.code;
            let mut dy = tr.coerce(arg_at(args, next + 1)?, &vec(ScalarKind::Float, gn), line)?.code;
            if gn == 1 {
                dx = format!("vec2<f32>({dx}, 0.0f)");
                dy = format!("vec2<f32>({dy}, 0.0f)");
            }
            lambda = format!("({} + {sb})", rho(&dx, &dy));
            off_idx = next + 2;
        } else {
            off_idx = next;
            let bias_idx = if call.offset { next + 1 } else { next };
            let shader_bias = match args.get(bias_idx) {
                Some(a) => format!(" + {}", tr.coerce(a, &FLOAT, line)?.code),
                None => String::new(),
            };
            lambda = if self.frag {
                format!("({} + {})", rho(&format!("dpdx({})", fs.raw_coords), &format!("dpdy({})", fs.raw_coords)), clamp_lod_bias(&format!("{sb_raw}{shader_bias}")))
            } else {
                sb.clone()
            };
        }
        let mut off = "vec2<i32>(0i)".to_string();
        if call.offset {
            let o = tr
                .coerce(arg_at(args, off_idx)?, &if st.dim == SamplerDim::D1 { crate::types::INT } else { vec(ScalarKind::Int, 2) }, line)?
                .code;
            off = if st.dim == SamplerDim::D1 { format!("vec2<i32>({o}, 0i)") } else { o };
        }
        border_texel_helpers(tr, if st.dim == SamplerDim::D1 { 1 } else { 2 })?;
        sampler_fix(tr, &format!("_wbts_{tex}({}, {lambda}, {off}, {bt_state})", fs.raw_coords), Some(&bt_state), None, 2, None, None)
    }

    /// `fix(code)`: the sampled result with the emulated sampler state (and the border texel / non-seamless variants).
    fn fix(&self, tr: &mut Translator, pre: &mut Vec<String>, fs: &Fix, code: &str) -> Result<EV> {
        let tex = &self.tex;
        let ns_wrapped = |tr: &mut Translator, pre: &mut Vec<String>| -> Result<String> {
            match &self.ns_state {
                Some(ns_state) => {
                    let ns = format!("_wnsc_{tex}({}, {}, {}, 0.0f, {ns_state})", self.ns_dir, self.layer_or_zero(), fs.ns_lam);
                    self.ns_wrap(tr, pre, code, &ns, "vec4<f32>")
                }
                None => Ok(code.to_string()),
            }
        };
        if fs.btx_state.is_some() {
            let r = tr.fresh("t");
            let manual = self.btx_sample(tr, fs)?;
            let w = ns_wrapped(tr, pre)?;
            let other = self.fix0(tr, pre, fs, &w)?.code;
            pre.push(format!("var {r}: vec4<f32>;"));
            pre.push(format!("if (_wbt_{tex}) {{ {r} = {manual}; }} else {{ {r} = {other}; }}"));
            return Ok(EV::new(r, self.vec4_t.clone()));
        }
        if fs.bt_state.is_some() {
            let r = tr.fresh("t");
            let manual = self.bt_sample(tr, fs)?;
            pre.push(format!("var {r}: vec4<f32>;"));
            let f0 = self.fix0(tr, pre, fs, code)?.code;
            pre.push(format!("if (_wbt_{tex}) {{ {r} = {manual}; }} else {{ {r} = {f0}; }}"));
            return Ok(EV::new(r, self.vec4_t.clone()));
        }
        let w = ns_wrapped(tr, pre)?;
        self.fix0(tr, pre, fs, &w)
    }

    /// A float lookup of a sampler that may take the minimum or maximum of the texels it filters (flags 1 << 20 and 1 << 21 of
    /// its state record, Vulkan's `VkSamplerReductionMode`) or filter cubically (1 << 22 and 1 << 23, magnification and
    /// minification): WebGPU's samplers only average linearly, so those are made by hand (`manualSampleHelper` reduces and
    /// weights the texels); the others are the lookups of `regular_lookup`.
    pub(super) fn reduced_lookup(&mut self, tr: &mut Translator, pre: &mut Vec<String>) -> Result<Option<EV>> {
        let state = self.smp_state.clone().unwrap_or_default();
        // The hand-made lookup is read first, as `regular_lookup` rewrites the coordinates; its level of detail is computed
        // here (derivatives need uniform control flow, the branch below is not).
        // (A cube map is read through the 2D array of its faces, and only to reduce: the cubic filter is for 2D images.)
        let cube = self.st.dim == SamplerDim::Cube;
        let entry = pre.len();
        let mut hand: Vec<String> = Vec::new();
        self.hoist_lambda = true;
        let manual = if cube { self.manual_cube_sample(tr, &mut hand) } else { self.manual_sample(tr, &mut hand) };
        self.hoist_lambda = false;
        let manual = self.swz(tr, manual?)?;
        // (Vulkan: 1 << 24 sends the samplers whose per-level border blend `level_fix` cannot make, and the views with a minimum
        // level of detail, to the hand-made lookup; 1 << 25 the samplers of cube maps filtered face by face.)
        let flags = if cube && tr.vulkan_env() { 53477376 } else if cube { 3145728 } else if tr.vulkan_env() { 32505856 } else { 15728640 };
        // An element of a dynamically indexed array leaves the lookup by hand to the code around the array's `switch`.
        let once = !cube && self.defer_manual(tr, &pre[..entry].to_vec(), &hand, &manual.code, flags)?;
        if !once {
            pre.extend(hand);
        }
        let Some(hw) = self.regular_lookup(tr, pre)? else { return Ok(None) };
        let hw = tr.hoist(&hw, pre, false)?;
        let r = tr.fresh("t");
        pre.push(format!("var {r}: vec4<f32>;"));
        if once {
            pre.push(format!("{r} = {};", hw.code));
        } else {
            pre.push(format!("if (({state}.p.y & {flags}) != 0) {{ {r} = {}; }} else {{ {r} = {}; }}", manual.code, hw.code));
        }
        Ok(Some(EV::new(r, self.vec4_t.clone())))
    }

    /// The non-shadow, non-gather float lookups (`texture`, `textureLod`, `textureGrad`).
    pub(super) fn regular_lookup(&mut self, tr: &mut Translator, pre: &mut Vec<String>) -> Result<Option<EV>> {
        let (st, tex, line, frag) = (self.st, self.tex.clone(), self.line, self.frag);
        let args = self.args;
        // Coordinates used for border-color emulation.
        let raw_coords = self.coords.clone();
        let mut fix_coords: Option<String> = None;
        let mut fix_n = 2usize;
        let mut fix_size: Option<String> = None;
        let mut fix_lam: Option<String> = None;
        // The coordinates before a mirror clamp folds them: the derivatives that choose the level are theirs.
        let mut unfolded: Option<String> = None;
        if let (Some(smp_state), true) = (self.smp_state.clone(), st.dim != SamplerDim::Cube) {
            let c = tr.fresh("t");
            fix_n = if st.dim == SamplerDim::D3 { 3 } else { 2 };
            if tr.vulkan_env() {
                self.coords = unnormalized_coords(tr, fix_n as u32, &self.coords, &smp_state, &tex);
                // (The derivatives need uniform control flow: the level is computed here, before the branches.)
                if matches!(call_base(self), TexBase::Texture | TexBase::TextureLod | TexBase::TextureGrad) && !st.shadow {
                    let (lam, _) = self.lod_lambda(tr, &self.coords, &smp_state)?;
                    let l = tr.fresh("t");
                    pre.push(format!("let {l} = {lam};"));
                    fix_lam = Some(l);
                }
            }
            // GL_MIRROR_CLAMP_TO_EDGE (sampled with a mirror-repeat sampler): coordinates clamped to [-1, 1] mirror once.
            // Vulkan's (a clamping sampler): the absolute value, which keeps the derivatives of the coordinate.
            // (Vulkan: the hardware adds the texel offset after the coordinates are folded, but the texels the offset puts below
            // zero mirror: the coordinates fold with the offset in, and give it back to the hardware.)
            let fold = if tr.vulkan_env() { "abs(r[i] + o[i]) - o[i]" } else { "clamp(r[i], -1.0f, 1.0f)" };
            tr.helper(
                &format!("_w_mcte{fix_n}"),
                &format!(
                    "fn _w_mcte{fix_n}(c: vec{fix_n}<f32>, o: vec{fix_n}<f32>, f: i32) -> vec{fix_n}<f32> {{
  var r = c;
  for (var i = 0; i < {fix_n}; i++) {{ if ((f & (128 << u32(i))) != 0) {{ r[i] = {fold}; }} }}
  return r;
}}"
                ),
            );
            let mut shift = format!("vec{fix_n}<f32>(0.0f)");
            if tr.vulkan_env() && self.call.offset {
                let idx = match call_base(self) {
                    TexBase::TextureLod => self.next + 1,
                    TexBase::TextureGrad => self.next + 2,
                    _ => self.next,
                };
                self.take_offset(tr, idx)?;
                if let Some(off) = &self.offset_arg {
                    shift = format!("(vec{fix_n}<f32>({off}) / vec{fix_n}<f32>(textureDimensions({tex}, 0i)))");
                }
            }
            pre.push(format!("let {c} = _w_mcte{fix_n}({}, {shift}, {smp_state}.p.y);", self.coords));
            unfolded = tr.vulkan_env().then(|| self.coords.clone());
            self.coords = c.clone();
            fix_coords = Some(c);
            fix_size = Some(format!("vec{fix_n}<f32>(textureDimensions({tex}, 0i))"));
        }
        // The sampler's bias (GL_TEXTURE_LOD_BIAS of the sampler / texture plus the unit's), and that clamped to the limit: a sum
        // with the shader's bias is clamped as a whole (GL 4.6 equation 8.9).
        let lod_bias_raw = self.smp_state.as_ref().map(|s| format!("bitcast<f32>({s}.p.z)"));
        let lod_bias = lod_bias_raw.as_deref().map(clamp_lod_bias);
        let ns_lam = if self.ns_state.is_some() { self.ns_lambda(tr)? } else { String::new() };
        // Stored border texels (compatibility 1D / 2D images with a border) are an OpenGL feature.
        let es = tr.es_version != 0 || tr.vulkan_env();
        // Float 1D / 2D textures: the border texel variant samples stored border texels (borderTexelHelpers).
        let bt_state = if (st.dim == SamplerDim::D1 || st.dim == SamplerDim::D2) && !st.arrayed && !es { self.smp_state.clone() } else { None };
        // Arrays, 3D textures and (non-seamless) cube maps: borderTexelHelpersExt.
        let btx_kind: Option<&'static str> = if es || st.shadow || st.s != SampledKind::Float || st.ms {
            None
        } else if st.arrayed && (st.dim == SamplerDim::D1 || st.dim == SamplerDim::D2) {
            Some(if st.dim == SamplerDim::D1 { "a1" } else { "a2" })
        } else if st.dim == SamplerDim::D3 {
            Some("3")
        } else if st.dim == SamplerDim::Cube && !st.arrayed {
            Some("c")
        } else {
            None
        };
        let btx_state = match btx_kind {
            Some("c") => self.ns_state.clone(),
            Some(_) => self.smp_state.clone(),
            None => None,
        };
        let fs = Fix { fix_coords, fix_n, fix_size, fix_lam, fix_unfolded: unfolded.clone(), raw_coords, ns_lam, bt_state, btx_kind, btx_state };
        let next = self.next;
        match call_base(self) {
            TexBase::Texture => {
                // Optional bias after the offset (or after P).
                self.take_offset(tr, next)?;
                let bias_idx = if self.call.offset { next + 1 } else { next };
                let mut bias = match args.get(bias_idx) {
                    Some(a) => Some(tr.coerce(a, &FLOAT, line)?.code),
                    None => None,
                };
                if let (Some(lb), Some(raw)) = (&lod_bias, &lod_bias_raw) {
                    bias = Some(match bias {
                        // The sum of both biases is clamped to the limit (GL 4.6 equation 8.9; Vulkan's likewise).
                        Some(b) => clamp_lod_bias(&format!("{b} + {raw}")),
                        None => lb.clone(),
                    });
                }
                if !frag {
                    let lb = lod_bias.clone().unwrap_or_else(|| "0.0f".to_string());
                    let code = format!("textureSampleLevel({})", self.pieces(&[&lb], self.offset_arg.as_deref()));
                    return self.fix(tr, pre, &fs, &code).map(Some);
                }
                if let Some(u) = unfolded {
                    // The lookup takes the gradients of the unfolded coordinates: a mirror clamp's fold (the absolute value)
                    // would shrink the finite differences of the quad that straddles zero, and with them the level.
                    let (mut dx, mut dy) = (format!("dpdx({u})"), format!("dpdy({u})"));
                    if let Some(b) = bias {
                        let k = tr.fresh("t");
                        pre.push(format!("let {k} = exp2({b});"));
                        dx = format!("({dx} * {k})");
                        dy = format!("({dy} * {k})");
                    }
                    let code = format!("textureSampleGrad({})", self.pieces(&[&dx, &dy], self.offset_arg.as_deref()));
                    return self.fix(tr, pre, &fs, &code).map(Some);
                }
                if let Some(b) = bias {
                    let code = format!("textureSampleBias({})", self.pieces(&[&b], self.offset_arg.as_deref()));
                    return self.fix(tr, pre, &fs, &code).map(Some);
                }
                let code = format!("textureSample({})", self.pieces(&[], self.offset_arg.as_deref()));
                self.fix(tr, pre, &fs, &code).map(Some)
            }
            TexBase::TextureLod => {
                let mut lod = tr.coerce(arg_at(args, next)?, &FLOAT, line)?.code;
                if let Some(lb) = &lod_bias {
                    lod = format!("({lod} + {lb})");
                }
                self.take_offset(tr, next + 1)?;
                let code = format!("textureSampleLevel({})", self.pieces(&[&lod], self.offset_arg.as_deref()));
                self.fix(tr, pre, &fs, &code).map(Some)
            }
            TexBase::TextureGrad => {
                let gn: u32 = match st.dim {
                    SamplerDim::D1 => 1,
                    SamplerDim::D3 | SamplerDim::Cube => 3,
                    _ => 2,
                };
                let mut dx = tr.coerce(arg_at(args, next)?, &vec(ScalarKind::Float, gn), line)?.code;
                let mut dy = tr.coerce(arg_at(args, next + 1)?, &vec(ScalarKind::Float, gn), line)?.code;
                if st.dim == SamplerDim::D1 {
                    dx = format!("vec2<f32>({dx}, 0.0f)");
                    dy = format!("vec2<f32>({dy}, 0.0f)");
                }
                if st.dim == SamplerDim::Rect {
                    dx = format!("({dx} / vec2<f32>(textureDimensions({tex})))");
                    dy = format!("({dy} / vec2<f32>(textureDimensions({tex})))");
                }
                if let Some(lb) = &lod_bias {
                    // GL_TEXTURE_LOD_BIAS applies to explicit gradients too (GL 4.6 §8.14.1): lambda + bias = log2(rho * 2^bias).
                    let s = tr.fresh("t");
                    pre.push(format!("let {s} = exp2({lb});"));
                    dx = format!("({dx} * {s})");
                    dy = format!("({dy} * {s})");
                }
                self.take_offset(tr, next + 2)?;
                let code = format!("textureSampleGrad({})", self.pieces(&[&dx, &dy], self.offset_arg.as_deref()));
                self.fix(tr, pre, &fs, &code).map(Some)
            }
            _ => Ok(None),
        }
    }
}

fn call_base(tx: &Tx<'_>) -> TexBase {
    tx.call.base
}
