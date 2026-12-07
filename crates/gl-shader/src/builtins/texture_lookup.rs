//! Manual sampling, integer-texture lookups and textureGather of `emit_texture`. Ports the first closures and branches of
//! `src/glsl/builtins/texture.ts` (see `texture.rs` for the shared state `Tx`).

use crate::consteval::num;
use crate::error::Result;
use crate::jsnum;
use crate::translator::base_types::GatherLod;
use crate::translator::symbols::EV;
use crate::translator::Translator;
use crate::types::{vec, GType, SampledKind, SamplerDim, ScalarKind, FLOAT, INT};

use super::clamp_lod_bias;
use super::special::{TexBase, SAMPLER_DEFAULT_STATE};
use super::texture::{arg_at, Tx};
use super::texture_helpers::{
    border_gather_helper, border_texel_depth_helpers, border_texel_helpers, border_texel_helpers_ext, cube_duv_helper, cube_uv_helper, emit_query_lod, manual_gather_helper,
    manual_gather_level_helper, manual_sample_helper, ns_cube_border_helpers, ns_cube_helpers, unnormalized_coords,
};

impl Tx<'_> {
    /// `tr.samplerState(tex) ?? SAMPLER_DEFAULT_STATE`.
    pub(super) fn state_or_default(&self, tr: &mut Translator) -> String {
        tr.sampler_state(&self.tex).unwrap_or_else(|| SAMPLER_DEFAULT_STATE.to_string())
    }

    /// `coerce(args[i], vec('float', gn))` as code.
    fn coerce_f(&self, tr: &mut Translator, i: usize, gn: u32) -> Result<String> {
        Ok(tr.coerce(arg_at(self.args, i)?, &vec(ScalarKind::Float, gn), self.line)?.code)
    }

    /// The level of detail of a lookup of coordinates `cv` (the call's lod / gradients / derivatives plus the sampler's and
    /// the shader's biases), and the index of the argument after the ones it reads.
    pub(super) fn lod_lambda(&self, tr: &mut Translator, cv: &str, state: &str) -> Result<(String, usize)> {
        let (st, tex, call, next, line) = (self.st, &self.tex, self.call, self.next, self.line);
        // (The biases are clamped to the limit as a sum, GL 4.6 equation 8.9.)
        let sampler_bias_raw = format!("bitcast<f32>({state}.p.z)");
        let sampler_bias = clamp_lod_bias(&sampler_bias_raw);
        let n = if st.dim == SamplerDim::D3 { 3 } else { 2 };
        let fv = format!("vec{n}<f32>");
        let size = format!("{fv}(textureDimensions({tex}, 0i))");
        let rho = |dx: &str, dy: &str| format!("log2(max(length({dx} * {size}), length({dy} * {size})))");
        if call.base == TexBase::TextureLod {
            return Ok((format!("({} + {sampler_bias})", tr.coerce(arg_at(self.args, next)?, &FLOAT, line)?.code), next + 1));
        }
        if call.base == TexBase::TextureGrad {
            let gn = match st.dim {
                SamplerDim::D1 => 1,
                SamplerDim::D3 => 3,
                _ => 2,
            };
            let mut dx = self.coerce_f(tr, next, gn)?;
            let mut dy = self.coerce_f(tr, next + 1, gn)?;
            if st.dim == SamplerDim::D1 {
                dx = format!("vec2<f32>({dx}, 0.0f)");
                dy = format!("vec2<f32>({dy}, 0.0f)");
            }
            return Ok((format!("({} + {sampler_bias})", rho(&dx, &dy)), next + 2));
        }
        let bias_idx = if call.offset { next + 1 } else { next };
        let shader_bias = match self.args.get(bias_idx) {
            Some(a) => Some(tr.coerce(a, &FLOAT, line)?.code),
            None => None,
        };
        let lambda = if self.frag {
            format!(
                "({} + {})",
                rho(&format!("dpdx({cv})"), &format!("dpdy({cv})")),
                clamp_lod_bias(&format!("{sampler_bias_raw}{}", shader_bias.map(|b| format!(" + {b}")).unwrap_or_default()))
            )
        } else {
            sampler_bias
        };
        Ok((lambda, next))
    }

    /// Sample through manualSampleHelper (LOD from the call's lod/gradients/derivatives plus biases).
    pub(super) fn manual_sample(&self, tr: &mut Translator, pre: &mut Vec<String>) -> Result<EV> {
        let (st, tex, call, line) = (self.st, &self.tex, self.call, self.line);
        let state = self.state_or_default(tr);
        let n = if st.dim == SamplerDim::D3 { 3 } else { 2 };
        let cv = tr.fresh("t");
        let coords = if tr.vulkan_env() { unnormalized_coords(tr, n, &self.coords, &state, tex) } else { self.coords.clone() };
        pre.push(format!("let {cv} = {coords};"));
        let (lambda, off_idx) = self.lod_lambda(tr, &cv, &state)?;
        let lambda = if self.hoist_lambda {
            let l = tr.fresh("t");
            pre.push(format!("let {l} = {lambda};"));
            l
        } else {
            lambda
        };
        let mut off = format!("vec{n}<i32>(0i)");
        if call.offset {
            let o = tr.coerce(arg_at(self.args, off_idx)?, &vec(ScalarKind::Int, if st.dim == SamplerDim::D1 { 1 } else { n }), line)?;
            off = if st.dim == SamplerDim::D1 { format!("vec2<i32>({}, 0i)", o.code) } else { o.code };
        }
        let f = manual_sample_helper(tr, &st)?;
        let ly: &str = if self.layer.is_empty() { "0i" } else { &self.layer };
        let rf = if st.shadow { self.ref_.clone().unwrap_or_else(|| "null".to_string()) } else { "0.0f".to_string() };
        // Depth comparisons of 1D / 2D (array) textures with stored border texels (compatibility images with a border,
        // GL 4.6 8.14.2, 8.23): `_wbtd_<tex>` of the linker compares the border texels (`border_texel_depth_helpers`) in the
        // module variant that binds them (`_wbt_<tex>`), and is this lookup (`f`) in the others.
        let es = tr.es_version != 0 || tr.vulkan_env();
        if st.shadow && !es && matches!(st.dim, SamplerDim::D1 | SamplerDim::D2) && tr.sampler_state(tex).is_some() {
            border_texel_depth_helpers(tr, if st.dim == SamplerDim::D1 { 1 } else { 2 }, st.arrayed)?;
            let code = format!("_wbtd_{tex}(_wbt_{tex}, {cv}, {ly}, {lambda}, {off}, {rf}, {state})");
            return Ok(EV::new(code, FLOAT));
        }
        let code = format!("{f}({tex}, {cv}, {ly}, {lambda}, {off}, {rf}, {state})");
        Ok(EV::new(code, if st.shadow { FLOAT } else { self.vec4_t.clone() }))
    }

    /// `pieces(extra, offsetCode)`.
    pub(super) fn pieces(&self, extra: &[&str], offset_code: Option<&str>) -> String {
        self.pieces_at(&self.coords, extra, offset_code)
    }

    /// `pieces` of the coordinates `coords`.
    pub(super) fn pieces_at(&self, coords: &str, extra: &[&str], offset_code: Option<&str>) -> String {
        let mut p: Vec<&str> = vec![&self.tex, &self.smp, coords];
        if !self.layer.is_empty() {
            p.push(&self.layer);
        }
        p.extend_from_slice(extra);
        if let Some(o) = offset_code {
            if !o.is_empty() {
                p.push(o);
            }
        }
        p.join(", ")
    }

    /// `nsLambda()`.
    pub(super) fn ns_lambda(&self, tr: &mut Translator) -> Result<String> {
        cube_duv_helper(tr)?;
        let ns_state = self.ns_state.clone().unwrap_or_else(|| "null".to_string());
        let sb_raw = format!("bitcast<f32>({ns_state}.p.z)");
        let sb = clamp_lod_bias(&sb_raw);
        let (dir, tex, next, line) = (&self.ns_dir, &self.tex, self.next, self.line);
        let rho = |gx: &str, gy: &str| {
            format!("log2(max(length(_w_cubeduv({dir}, {gx})), length(_w_cubeduv({dir}, {gy}))) * f32(textureDimensions({tex}, 0i).x))")
        };
        if self.call.base == TexBase::TextureLod {
            return Ok(format!("({} + {sb})", tr.coerce(arg_at(self.args, next)?, &FLOAT, line)?.code));
        }
        if self.call.base == TexBase::TextureGrad {
            let a = self.coerce_f(tr, next, 3)?;
            let b = self.coerce_f(tr, next + 1, 3)?;
            return Ok(format!("({} + {sb})", rho(&a, &b)));
        }
        if !self.frag || self.call.base != TexBase::Texture {
            return Ok(sb);
        }
        let bias = match self.args.get(next) {
            Some(a) => format!(" + {}", tr.coerce(a, &FLOAT, line)?.code),
            None => String::new(),
        };
        Ok(format!("({} + {})", rho(&format!("dpdx({dir})"), &format!("dpdy({dir})")), clamp_lod_bias(&format!("{sb_raw}{bias}"))))
    }

    /// Cube maps (not arrays) of desktop GL: the helpers of the non-seamless variant that reads stored border texels (compatibility
    /// faces with a border: `_wnsc_<tex>` / `_wnsg_<tex>` of that variant call them, see `cube_face_binding`).
    pub(super) fn ns_cube_border(&self, tr: &mut Translator) -> Result<()> {
        if self.st.dim == SamplerDim::Cube && !self.st.arrayed && tr.es_version == 0 && !tr.vulkan_env() {
            ns_cube_border_helpers(tr, self.st.shadow)?;
        }
        Ok(())
    }

    /// `nsWrap(hw, ns, T)`: `hw` in the seamless module, `ns` (manual face filtering) in the non-seamless one.
    pub(super) fn ns_wrap(&self, tr: &mut Translator, pre: &mut Vec<String>, hw: &str, ns: &str, t: &str) -> Result<String> {
        ns_cube_helpers(tr, self.st.shadow)?;
        self.ns_cube_border(tr)?;
        // (A device that cannot filter every format: the module variant may filter across the edges of the faces by hand.)
        if tr.opts.features.hand_seamless_cubes && !self.st.shadow {
            super::texture_helpers::cube_reduce_helper(tr)?;
        }
        let r = tr.fresh("t");
        pre.push(format!("var {r}: {t};"));
        if tr.vulkan_env() {
            // The sampler's record says (a runtime value): the lookup of the hardware is made before the branch, where the
            // derivatives are uniform.
            let h = tr.fresh("t");
            pre.push(format!("let {h} = {hw};"));
            let state = self.ns_state.as_deref().unwrap_or("null");
            pre.push(format!("if (({state}.p.y & 33554432i) != 0i) {{ {r} = {ns}; }} else {{ {r} = {h}; }}"));
            return Ok(r);
        }
        pre.push(format!("if (_wns_{}) {{ {r} = {ns}; }} else {{ {r} = {hw}; }}", self.tex));
        Ok(r)
    }

    /// `takeOffset(idx)`.
    pub(super) fn take_offset(&mut self, tr: &mut Translator, idx: usize) -> Result<()> {
        if !self.call.offset {
            return Ok(());
        }
        let on = if self.st.dim == SamplerDim::D3 { 3 } else { 2 };
        let o = tr.coerce(arg_at(self.args, idx)?, &vec(ScalarKind::Int, if self.st.dim == SamplerDim::D1 { 1 } else { on }), self.line)?;
        self.offset_arg = Some(if self.st.dim == SamplerDim::D1 { format!("vec2<i32>({}, 0i)", o.code) } else { o.code });
        if self.st.dim == SamplerDim::Cube {
            return tr.fail(self.line, "offsets are not allowed on cube maps");
        }
        Ok(())
    }

    /// A lookup of a float cube map by hand, from the 2D array of its faces (`{tex}_f`, which the embedder declares next to
    /// the cube map when sampler reduction modes are on): see `cube_reduce_helper`. The level of detail is computed
    /// here, ahead of the sampler's branch, where the derivatives are uniform.
    pub(super) fn manual_cube_sample(&self, tr: &mut Translator, pre: &mut Vec<String>) -> Result<EV> {
        let (st, tex, call, next, line) = (self.st, &self.tex, self.call, self.next, self.line);
        let args = self.args;
        if call.offset {
            return tr.fail(line, "offsets are not allowed on cube maps");
        }
        cube_uv_helper(tr)?;
        cube_duv_helper(tr)?;
        let state = self.state_or_default(tr);
        let sampler_bias_raw = format!("bitcast<f32>({state}.p.z)");
        let sampler_bias = clamp_lod_bias(&sampler_bias_raw);
        let dir = tr.fresh("t");
        pre.push(format!("let {dir} = {};", self.comps(0, 3)));
        let faces = format!("{tex}_f");
        let size0 = format!("f32(textureDimensions({faces}, 0i).x)");
        let rho = |gx: &str, gy: &str| format!("log2(max(length(_w_cubeduv({dir}, {gx})), length(_w_cubeduv({dir}, {gy}))) * {size0})");
        let lambda = if call.base == TexBase::TextureLod {
            format!("({} + {sampler_bias})", tr.coerce(arg_at(args, next)?, &FLOAT, line)?.code)
        } else if call.base == TexBase::TextureGrad {
            let a = self.coerce_f(tr, next, 3)?;
            let b = self.coerce_f(tr, next + 1, 3)?;
            format!("({} + {sampler_bias})", rho(&a, &b))
        } else if self.frag {
            let shader_bias = match args.get(next) {
                Some(a) => format!(" + {}", tr.coerce(a, &FLOAT, line)?.code),
                None => String::new(),
            };
            format!("({} + {})", rho(&format!("dpdx({dir})"), &format!("dpdy({dir})")), clamp_lod_bias(&format!("{sampler_bias_raw}{shader_bias}")))
        } else {
            sampler_bias.clone()
        };
        let lam = tr.fresh("t");
        pre.push(format!("let {lam} = {lambda};"));
        // (The index of the cube is clamped to the cubes of the view.)
        let cube = if st.arrayed {
            format!("clamp(i32(floor({} + 0.5f)), 0i, i32(textureNumLayers({faces})) / 6i - 1i)", self.comp(3))
        } else {
            "0i".to_string()
        };
        let f = super::texture_helpers::cube_reduce_helper(tr)?;
        Ok(EV::new(format!("{f}({faces}, {dir}, {cube}, {lam}, {state})"), self.vec4_t.clone()))
    }

    /// Integer textures cannot be filtered/sampled in WebGPU: emulate with textureLoad (see manualSampleHelper).
    pub(super) fn integer_texture(&mut self, tr: &mut Translator, pre: &mut Vec<String>) -> Result<EV> {
        let (st, tex, call, next, line) = (self.st, self.tex.clone(), self.call, self.next, self.line);
        let args = self.args;
        let _state = tr.sampler_state(&tex);
        let is_cube = st.dim == SamplerDim::Cube;
        let gn: u32 = match st.dim {
            SamplerDim::D1 => 1,
            SamplerDim::D3 | SamplerDim::Cube => 3,
            _ => 2,
        };
        // Explicit LOD / gradients / bias / offset arguments (evaluated for their checks; the manual lookups
        // re-read them).
        let off_n: u32 = match st.dim {
            SamplerDim::D3 => 3,
            SamplerDim::D1 => 1,
            _ => 2,
        };
        let take_off = |tr: &mut Translator, i: usize| -> Result<()> {
            if !call.offset {
                return Ok(());
            }
            if is_cube {
                return tr.fail(line, "offsets are not allowed on cube maps");
            }
            tr.coerce(arg_at(args, i)?, &vec(ScalarKind::Int, off_n), line)?;
            Ok(())
        };
        if call.base == TexBase::TextureLod {
            tr.coerce(arg_at(args, next)?, &FLOAT, line)?;
            take_off(tr, next + 1)?;
        } else if call.base == TexBase::TextureGrad {
            tr.coerce(arg_at(args, next)?, &vec(ScalarKind::Float, gn), line)?;
            tr.coerce(arg_at(args, next + 1)?, &vec(ScalarKind::Float, gn), line)?;
            take_off(tr, next + 2)?;
        } else {
            take_off(tr, next)?;
            let bi = if call.offset { next + 1 } else { next };
            if let Some(b) = args.get(bi) {
                tr.coerce(b, &FLOAT, line)?;
            }
        }
        if is_cube {
            cube_uv_helper(tr)?;
            // LOD: explicit, or from the face-coordinate derivatives of the gradients (GL 4.6 8.13).
            cube_duv_helper(tr)?;
            tr.helper(
                "_w_cubelvl",
                "fn _w_cubelvl(lambda: f32, nl: i32, st: _WSmpState) -> i32 {
  let mip = (st.p.w >> 8u) & 3i;
  let lam = clamp(lambda, st.l.x, st.l.y);
  let c = select(0.0f, 0.5f, (st.p.w & 64i) != 0i && mip == 1i);
  if (lam <= c || mip == 0i || nl <= 1i) { return 0i; }
  let q = f32(nl - 1i);
  if (mip == 1i) { return i32(clamp(ceil(lam + 0.5f) - 1.0f, 0.0f, q)); }
  return i32(floor(min(lam, q)));
}",
            );
            let state = self.state_or_default(tr);
            let sampler_bias_raw = format!("bitcast<f32>({state}.p.z)");
            let sampler_bias = clamp_lod_bias(&sampler_bias_raw);
            let dir = tr.fresh("t");
            pre.push(format!("let {dir} = {};", self.comps(0, 3)));
            let size0 = format!("f32(textureDimensions({tex}, 0i).x)");
            let rho = |gx: &str, gy: &str| format!("log2(max(length(_w_cubeduv({dir}, {gx})), length(_w_cubeduv({dir}, {gy}))) * {size0})");
            let lambda: String;
            if call.base == TexBase::TextureLod {
                lambda = format!("({} + {sampler_bias})", tr.coerce(arg_at(args, next)?, &FLOAT, line)?.code);
            } else if call.base == TexBase::TextureGrad {
                let a = self.coerce_f(tr, next, 3)?;
                let b = self.coerce_f(tr, next + 1, 3)?;
                lambda = format!("({} + {sampler_bias})", rho(&a, &b));
            } else if self.frag {
                let shader_bias = match args.get(next) {
                    Some(a) => format!(" + {}", tr.coerce(a, &FLOAT, line)?.code),
                    None => String::new(),
                };
                lambda = format!("({} + {})", rho(&format!("dpdx({dir})"), &format!("dpdy({dir})")), clamp_lod_bias(&format!("{sampler_bias_raw}{shader_bias}")));
            } else {
                lambda = sampler_bias.clone();
            }
            let lod = tr.fresh("t");
            pre.push(format!("let {lod} = _w_cubelvl({lambda}, i32(textureNumLevels({tex})), {state});"));
            let f = tr.fresh("t");
            pre.push(format!("let {f} = _w_cubeuv({dir});"));
            let d = tr.fresh("t");
            pre.push(format!("let {d} = vec2<i32>(textureDimensions({tex}, {lod}));"));
            let ic = format!("clamp(vec2<i32>(floor({f}.xy * vec2<f32>({d}))), vec2<i32>(0i), {d} - vec2<i32>(1i))");
            // (The index of the cube is clamped to the cubes of the view, as GL 4.6 8.14 has it.)
            let layer_idx = if st.arrayed {
                format!("i32({f}.z) + 6i * clamp(i32(floor({} + 0.5f)), 0i, i32(textureNumLayers({tex})) / 6i - 1i)", self.comp(3))
            } else {
                format!("i32({f}.z)")
            };
            let e = EV::new(format!("textureLoad({tex}, {ic}, {layer_idx}, {lod})"), self.vec4_t.clone());
            return self.swz(tr, e);
        }
        let m = self.manual_sample(tr, pre)?;
        self.swz(tr, m)
    }

    /// `borderWrap(hw, T, comp, ref)` of the textureGather branch: with GL_CLAMP_TO_BORDER or a mirror clamp on s or t (sampler
    /// state known at run time), gather manually (texels outside the texture return the border color, GL 4.6 §8.14.2).
    /// WebGPU samplers have neither.
    fn border_wrap(&self, tr: &mut Translator, pre: &mut Vec<String>, hw: &str, t: &str, comp: &str, ref_: &str) -> Result<String> {
        let state = if self.st.dim != SamplerDim::Cube { tr.sampler_state(&self.tex) } else { None };
        let Some(state) = state else { return Ok(hw.to_string()) };
        let f = manual_gather_helper(tr, &self.st)?;
        let off = self.offset_arg.clone().unwrap_or_else(|| "vec2<i32>(0i)".to_string());
        let r = tr.fresh("t");
        pre.push(format!("var {r}: {t};"));
        // A mirror clamp (mode 4) gathers by hand too: the WebGPU sampler mirror-repeats (GL_MIRROR_CLAMP_TO_EDGE mirrors
        // once, then clamps to the edge, GL 4.6 table 8.28), and a shadow gather compares the border's depth. So does
        // GL_CLAMP (compatibility profile, flags 16 and 32: a gather's footprint is the linear filter's, which reaches the
        // border past the edge, while the sampler clamps to the edge; see manual_gather_helper).
        let gl_clamp = if tr.vulkan_env() || tr.es_version != 0 { String::new() } else { format!(" || ({state}.p.y & 48i) != 0i") };
        pre.push(format!(
            "if (_w_wmode({state}, 0u) >= 3i || _w_wmode({state}, 1u) >= 3i{gl_clamp}) {{ {r} = {f}({}, {}, {}, {off}, {comp}, {ref_}, {state}); }} else {{ {r} = {hw}; }}",
            self.tex,
            self.coords,
            if self.layer.is_empty() { "0i" } else { &self.layer }
        ));
        self.border_texel_gather(tr, pre, &r, &off, comp, ref_, &state)?;
        Ok(r)
    }

    /// A gather of a float or shadow 2D (array) sampler of desktop GL: in the module variant that binds the stored border texels
    /// of its texture (compatibility images with a border, `_wbt_<tex>`), the gather reads them (`border_gather_helper`) into
    /// `r`. (The helpers of the variant's other wrappers, `border_texel_binding`, are registered too.)
    #[allow(clippy::too_many_arguments)]
    fn border_texel_gather(&self, tr: &mut Translator, pre: &mut Vec<String>, r: &str, off: &str, comp: &str, ref_: &str, state: &str) -> Result<()> {
        if !self.border_gather_helpers(tr)? {
            return Ok(());
        }
        let tex = &self.tex;
        let ly = if self.layer.is_empty() { "0i" } else { &self.layer };
        pre.push(format!("if (_wbt_{tex}) {{ {r} = _wbtg_{tex}({}, {ly}, 0i, {off}, {comp}, {ref_}, {state}); }}", self.coords));
        Ok(())
    }

    /// Registers the helpers of a gather by the stored border texels (`_wbtg_<tex>`, see [`Self::border_texel_gather`]):
    /// false when the sampler has none (not a float or shadow 2D (array) sampler of desktop GL).
    fn border_gather_helpers(&self, tr: &mut Translator) -> Result<bool> {
        let st = self.st;
        if st.dim != SamplerDim::D2 || st.s != SampledKind::Float || st.ms || tr.es_version != 0 || tr.vulkan_env() {
            return Ok(false);
        }
        border_gather_helper(tr, st.arrayed, st.shadow)?;
        if st.shadow {
            manual_sample_helper(tr, &st)?;
            border_texel_depth_helpers(tr, 2, st.arrayed)?;
        } else if st.arrayed {
            border_texel_helpers_ext(tr, "a2")?;
        } else {
            border_texel_helpers(tr, 2)?;
        }
        Ok(true)
    }

    /// The mip level a gather at the level of detail `lod` reads (`SPV_AMD_texture_gather_bias_lod`): the level of detail the sampler
    /// biases and clamps (and the view's minimum level raises), rounded to the nearest level: a gather reads the texels of one level,
    /// whatever the sampler's mipmap mode.
    fn gather_level(&self, tr: &mut Translator, pre: &mut Vec<String>, lod: &GatherLod, state: &str) -> Result<String> {
        let lam = match lod {
            GatherLod::Explicit(l) => format!("({l} + bitcast<f32>({state}.p.z))"),
            GatherLod::Bias(b) => {
                // (The level of detail of the coordinates' derivatives, with the sampler's bias in it.)
                let (n, coords) = if self.st.dim == SamplerDim::Cube { (3, self.comps(0, 3)) } else { (2, self.coords.clone()) };
                let q = emit_query_lod(tr, &self.st, &self.tex, &[self.args[0].clone(), EV::new(coords, vec(ScalarKind::Float, n))], self.line, pre)?;
                let q = tr.hoist(&q, pre, false)?;
                format!("({}.y + {b})", q.code)
            }
        };
        tr.helper(
            "_w_gath_lvl",
            "fn _w_gath_lvl(nl: i32, lam: f32, st: _WSmpState) -> i32 {
  let lc = max(clamp(lam, st.l.x, st.l.y), st.l.w);
  return i32(clamp(ceil(lc + 0.5f) - 1.0f, 0.0f, f32(max(nl, 1i) - 1i)));
}",
        );
        Ok(format!("_w_gath_lvl(i32(textureNumLevels({})), {lam}, {state})", self.tex))
    }

    /// The `call.base === 'textureGather'` branch.
    pub(super) fn gather(&mut self, tr: &mut Translator, pre: &mut Vec<String>) -> Result<EV> {
        let (st, tex, line, name) = (self.st, self.tex.clone(), self.line, self.name.clone());
        // (A gather at a level of detail reads the texels by hand: WebGPU's reads the base level.)
        let gather_lod = tr.gather_lod.take();
        let args = self.args;
        let call = self.call;
        // Offsets that WGSL cannot express (non-constant, outside [-8, 7], per-texel offsets) and integer cube maps
        // gather manually with textureLoad.
        let off_idx = if st.shadow { 3 } else { 2 };
        let off_arg: Option<&EV> = if call.offset { args.get(off_idx) } else { None };
        let const_off = match off_arg {
            Some(o) if matches!(o.ty, GType::Vector(..)) => match &o.const_val {
                Some(cv) => cv.v.iter().all(|v| {
                    let x = num(Some(v));
                    (-8.0..=7.0).contains(&x)
                }),
                None => false,
            },
            _ => false,
        };
        let multi = name == "textureGatherOffsets";
        // GLSL 4.60 section 8.9.4: the offsets of textureGatherOffsets must be a constant expression.
        if let Some(o) = off_arg {
            if multi && o.const_val.is_none() && tr.glsl_source {
                return tr.fail(line, "textureGatherOffsets: offsets must be a constant expression");
            }
            let is_ivec2x4 = matches!(&o.ty, GType::Array(of, 4) if matches!(**of, GType::Vector(ScalarKind::Int, 2)));
            if multi && !is_ivec2x4 {
                return tr.fail(line, "textureGatherOffsets: offsets must be an ivec2[4]");
            }
        }
        let int_cube = st.dim == SamplerDim::Cube && st.s != SampledKind::Float;
        if (off_arg.is_some() && !const_off) || multi || int_cube || gather_lod.is_some() {
            if st.dim == SamplerDim::Cube && !int_cube {
                return tr.fail(line, format!("{name}: manual cube map gathers are only supported for integer textures"));
            }
            let state = self.state_or_default(tr);
            let f = manual_gather_level_helper(tr, &st, gather_lod.is_some())?;
            // (The level is an argument of the helper that reads at one.)
            let level = match &gather_lod {
                Some(lod) => {
                    let e = self.gather_level(tr, pre, lod, &state)?;
                    let v = tr.fresh("t");
                    pre.push(format!("let {v} = {e};"));
                    Some(v)
                }
                None => None,
            };
            let lv = level.as_ref().map(|v| format!(", {v}")).unwrap_or_default();
            // Textures with stored border texels (compatibility images with a border): in the module variant that binds
            // them (`_wbt_<tex>`), the gather reads them like the constant-offset gather (`border_texel_gather`), at the
            // gather's level.
            let bt = !int_cube && tr.sampler_state(&tex).is_some() && self.border_gather_helpers(tr)?;
            let bt_level = level.clone().unwrap_or_else(|| "0i".to_string());
            let ref_ = if st.shadow { tr.coerce(arg_at(args, 2)?, &FLOAT, line)?.code } else { "0.0f".to_string() };
            let mut comp_idx = "0i".to_string();
            let ci: i64 = if st.shadow { -1 } else if call.offset { 3 } else { 2 };
            if ci > 0 {
                if let Some(a) = args.get(ci as usize) {
                    comp_idx = tr.coerce(a, &INT, line)?.code;
                }
            }
            let mut uv = self.coords.clone();
            let mut ly = if self.layer.is_empty() { "0i".to_string() } else { self.layer.clone() };
            if int_cube {
                let fr = tr.fresh("t");
                cube_uv_helper(tr)?;
                pre.push(format!("let {fr} = _w_cubeuv({});", self.comps(0, 3)));
                uv = format!("{fr}.xy");
                ly = if st.arrayed {
                    format!("i32({fr}.z) + 6i * clamp(i32(floor({} + 0.5f)), 0i, i32(textureNumLayers({tex})) / 6i - 1i)", self.comp(3))
                } else {
                    format!("i32({fr}.z)")
                };
            }
            let t_ty: GType = if st.shadow { vec(ScalarKind::Float, 4) } else { self.vec4_t.clone() };
            // Texture swizzle: the gathered component is the swizzled one; ZERO / ONE give constant vectors.
            let mut post: Option<(String, String, String)> = None;
            let gs = if st.shadow { None } else { tr.sampler_state(&tex) };
            if let Some(gs) = gs {
                let sc = tr.fresh("t");
                pre.push(format!("let {sc} = select({comp_idx}, ({gs}.p.x >> (3u * u32({comp_idx}))) & 7i, ({gs}.p.y & 8) != 0);"));
                comp_idx = format!("min({sc}, 3i)");
                let w = tr.wgsl_type(&t_ty)?;
                let one = match st.s {
                    SampledKind::Float => "1.0f",
                    SampledKind::Int => "1i",
                    SampledKind::Uint => "1u",
                };
                post = Some((sc, w, one.to_string()));
            }
            let apply = |code: String| -> String {
                match &post {
                    Some((sc, w, one)) => format!("select(select({code}, {w}({one}), {sc} == 5i), {w}(), {sc} == 4i)"),
                    None => code,
                }
            };
            let wt = tr.wgsl_type(&t_ty)?;
            // (The gather by the border store in the variant that binds it, the manual one otherwise: `_wbt_<tex>` is a
            // constant.)
            let with_bt = |pre: &mut Vec<String>, tr: &mut Translator, manual: String, stored: String| -> String {
                if !bt {
                    return manual;
                }
                let r = tr.fresh("t");
                pre.push(format!("var {r}: {wt};"));
                pre.push(format!("if (_wbt_{tex}) {{ {r} = {stored}; }} else {{ {r} = {manual}; }}"));
                r
            };
            if multi {
                let o = arg_at(args, off_idx)?;
                let offs = tr.hoist(o, pre, false)?;
                let g = |k: usize| format!("{f}({tex}, {uv}, {ly}{lv}, {}[{k}], {comp_idx}, {ref_}, {state}).w", offs.code);
                let gb = |k: usize| format!("_wbtg_{tex}({uv}, {ly}, {bt_level}, {}[{k}], {comp_idx}, {ref_}, {state}).w", offs.code);
                let manual = format!("{wt}({}, {}, {}, {})", g(0), g(1), g(2), g(3));
                let stored = format!("{wt}({}, {}, {}, {})", gb(0), gb(1), gb(2), gb(3));
                let code = apply(with_bt(pre, tr, manual, stored));
                return Ok(EV::new(code, t_ty));
            }
            let off = match off_arg {
                Some(o) => tr.coerce(o, &vec(ScalarKind::Int, 2), line)?.code,
                None => "vec2<i32>(0i)".to_string(),
            };
            let off = if bt { tr.hoist(&EV::new(off, vec(ScalarKind::Int, 2)), pre, false)?.code } else { off };
            let manual = format!("{f}({tex}, {uv}, {ly}{lv}, {off}, {comp_idx}, {ref_}, {state})");
            let stored = format!("_wbtg_{tex}({uv}, {ly}, {bt_level}, {off}, {comp_idx}, {ref_}, {state})");
            let code = apply(with_bt(pre, tr, manual, stored));
            return Ok(EV::new(code, t_ty));
        }
        if st.shadow {
            let r = tr.coerce(arg_at(args, 2)?, &FLOAT, line)?.code;
            self.take_offset(tr, 3)?;
            let hw = format!("textureGatherCompare({})", self.pieces(&[&r], self.offset_arg.as_deref()));
            if let Some(ns_state) = self.ns_state.clone() {
                let ns = format!("_wnsg_{tex}({}, {}, 0i, {r}, {ns_state})", self.ns_dir, if self.layer.is_empty() { "0i" } else { &self.layer });
                let code = self.ns_wrap(tr, pre, &hw, &ns, "vec4<f32>")?;
                return Ok(EV::new(code, vec(ScalarKind::Float, 4)));
            }
            let code = self.border_wrap(tr, pre, &hw, "vec4<f32>", "0i", &r)?;
            return Ok(EV::new(code, vec(ScalarKind::Float, 4)));
        }
        let mut comp_idx = 0.0f64;
        let ci = if call.offset { 3 } else { 2 };
        self.take_offset(tr, 2)?;
        if let Some(a) = args.get(ci) {
            let c = tr.coerce(a, &INT, line)?;
            let Some(cv) = &c.const_val else {
                return tr.fail(line, "textureGather component must be a constant");
            };
            comp_idx = num(cv.v.first());
        }
        let ci_s = jsnum::fmt(comp_idx);
        let mut hw = format!("textureGather({ci_s}i, {})", self.pieces(&[], self.offset_arg.as_deref()));
        // Texture swizzle (GL 4.6 §8.14.2: gathers the swizzled component; ZERO / ONE give constant vectors). The
        // gathered component must be a constant expression in WGSL: one gather per possible source component.
        let g_state = tr.sampler_state(&tex);
        let swizzled = g_state.is_some();
        let mut ns_comp = format!("{ci_s}i");
        if let Some(g_state) = g_state {
            let t = tr.wgsl_type(&self.vec4_t)?;
            let one = match st.s {
                SampledKind::Float => "1.0f",
                SampledKind::Int => "1i",
                SampledKind::Uint => "1u",
            };
            let r = tr.fresh("t");
            let sc = tr.fresh("t");
            let off = self.offset_arg.clone();
            let g = |c: u32| format!("{r} = textureGather({c}i, {});", self.pieces(&[], off.as_deref()));
            pre.push(format!("var {r}: {t};"));
            pre.push(format!("let {sc} = select({ci_s}i, ({g_state}.p.x >> {}u) & 7i, ({g_state}.p.y & 8) != 0);", jsnum::fmt(3.0 * comp_idx)));
            pre.push(format!(
                "switch ({sc}) {{ case 1i: {{ {} }} case 2i: {{ {} }} case 3i: {{ {} }} case 4i: {{ {r} = {t}(); }} case 5i: {{ {r} = {t}({one}); }} default: {{ {} }} }}",
                g(1),
                g(2),
                g(3),
                g(0)
            ));
            hw = r;
            ns_comp = sc;
        }
        if tr.filter_minmax() {
            if let Some(state) = tr.sampler_state(&tex) {
                // (Vulkan, VK_EXT_image_view_min_lod) A gather reads the base level of the view: below the view's minimum level
                // it reads zeros.
                let zero = tr.wgsl_type(&self.vec4_t)?;
                hw = format!("select({hw}, {zero}(), floor({state}.l.w) > 0.0f)");
            }
        }
        if let Some(ns_state) = self.ns_state.clone() {
            // The non-seamless (manual) gather reads the swizzled component too; ZERO / ONE are constant vectors.
            let ns = format!(
                "select(select(_wnsg_{tex}({}, {}, min({ns_comp}, 3i), 0.0f, {ns_state}), vec4<f32>(1.0f), {ns_comp} == 5i), vec4<f32>(0.0f), {ns_comp} == 4i)",
                self.ns_dir,
                if self.layer.is_empty() { "0i" } else { &self.layer }
            );
            let code = self.ns_wrap(tr, pre, &hw, &ns, "vec4<f32>")?;
            return Ok(EV::new(code, self.vec4_t.clone()));
        }
        let wt = tr.wgsl_type(&self.vec4_t)?;
        if swizzled {
            // The manual gather of the border case reads the swizzled component too; ZERO / ONE are constant vectors.
            let one = match st.s {
                SampledKind::Float => "1.0f",
                SampledKind::Int => "1i",
                SampledKind::Uint => "1u",
            };
            let code = self.border_wrap(tr, pre, &hw, &wt, &format!("min({ns_comp}, 3i)"), "0.0f")?;
            let code = format!("select(select({code}, {wt}({one}), {ns_comp} == 5i), {wt}(), {ns_comp} == 4i)");
            return Ok(EV::new(code, self.vec4_t.clone()));
        }
        let code = self.border_wrap(tr, pre, &hw, &wt, &format!("{ci_s}i"), "0.0f")?;
        Ok(EV::new(code, self.vec4_t.clone()))
    }
}
