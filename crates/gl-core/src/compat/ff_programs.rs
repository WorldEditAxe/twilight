//! The keys of the fixed-function shaders (port of the key computation of `src/gl/compat/ff-programs.ts`): the
//! state of the fixed-function pipeline as `gl_shader::ff` key structs, plus the fragment color clamping helpers.
//!
//! Program building (`buildFFProgram`, the program caches `ffVertexPrograms` / `ffFragmentPrograms`) is here too: the
//! generated shaders (`gl_shader::ff::ff_vertex_shader` / `ff_fragment_shader`) are compiled and linked as separable
//! internal programs (`draw/internal_link.rs`); `ff_draw.rs` substitutes them for the missing stages of a draw.

use gl_shader::ff::{
    combine_uniform_names, combine_uniform_values, ff_fragment_shader, ff_vertex_shader, uniform_combine_key, FFBump, FFColorMaterial, FFFragmentKey, FFLightKey, FFTarget,
    FFUnitKey, FFVertexKey, FF_COMBINE_UNIFORMS,
};

use crate::enums::*;
use crate::ff::{tex_format_class, FF_MAX_LIGHTS, FF_MAX_TEXTURE_COORDS, FF_MAX_TEXTURE_UNITS};
use crate::formats::ComponentKind;
use crate::textures::TexRef;
use crate::Context;
use gl_shader::translator::ShaderStage;

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn fixed_function_cache_eviction_releases_and_rebuilds_programs() {
        let (mut c, _) = crate::context::test_context_with(|a| a.profile = crate::Profile::Compatibility);
        c.compat.ffdraw.fragment_programs = gpu::Lru::new(1);
        let first = c.ff_fragment_program().expect("plain fragment program");
        assert_eq!(c.ff_fragment_program(), Some(first));
        c.enable(GL_FOG).unwrap();
        let fog = c.ff_fragment_program().expect("fog fragment program");
        assert_ne!(fog, first);
        assert!(!c.is_program(first), "eviction must release the linked program, not just its key");
        assert!(c.is_program(fog));
        c.disable(GL_FOG).unwrap();
        let rebuilt = c.ff_fragment_program().expect("rebuilt plain fragment program");
        assert_ne!(rebuilt, fog);
        assert!(!c.is_program(fog));
        assert!(c.is_program(rebuilt));
        assert_eq!(c.compat.ffdraw.fragment_programs.len(), 1);
    }
}

fn i(v: u32) -> i64 {
    i64::from(v)
}

impl Context {
    /// ARB_vertex_program / ARB_fragment_program are implemented (`arbProgramsSupported` of the full TS chain):
    /// the program matrices `GL_MATRIX0_ARB ..` exist.
    pub(crate) fn arb_programs_supported(&self) -> bool {
        true
    }

    /// The polygon mode of the face group being drawn (TS `polygonModeValue`).
    pub(crate) fn ff_polygon_mode(&self) -> u32 {
        self.state.raster.polygon_mode
    }

    /// GL_FEEDBACK render mode (the texture coordinates of unit 0 are returned whether or not texturing uses
    /// them).
    pub(crate) fn ff_render_mode_feedback(&self) -> bool {
        self.render_mode_is_feedback()
    }

    /// `ffFragmentProgram`: the fixed-function fragment program of the current state (cached by key); `None` when
    /// it cannot be built (a bug).
    pub(crate) fn ff_fragment_program(&mut self) -> Option<u32> {
        let state = self.ff_fragment_key();
        // GL_COMBINE units read their combiner from uniforms: one program per texturing setup, not per combiner.
        let key = uniform_combine_key(&state);
        let ks = format!("{key:?}");
        let p = match self.compat.ffdraw.fragment_programs.get(&ks) {
            Some(p) => *p,
            None => {
                let p = self.build_internal_stage_program(ShaderStage::Fragment, &ff_fragment_shader(&key), "fixed-function");
                if let Some(Some(evicted)) = self.compat.ffdraw.fragment_programs.insert(ks, p) {
                    self.release_ff_program(evicted);
                }
                p
            }
        };
        if let Some(prog) = p {
            self.write_combine_uniforms(prog, &key, &state);
            if key.global_alpha {
                let factor = [self.legacy_ff.global_alpha_factor];
                self.set_internal_uniform_f(prog, "_ff_global_alpha", &factor);
            }
            if key.fog == i64::from(GL_FOG_FUNC_SGIS) {
                let pts = &self.compat.ff.fog.func;
                let mut flat = vec![0f32; 2 * super::fog_clip::MAX_FOG_FUNC_POINTS];
                for (i, p) in pts.iter().enumerate().take(super::fog_clip::MAX_FOG_FUNC_POINTS) {
                    flat[2 * i] = p[0] as f32;
                    flat[2 * i + 1] = p[1] as f32;
                }
                let n = [pts.len().min(super::fog_clip::MAX_FOG_FUNC_POINTS) as i32];
                self.set_internal_uniform_array(prog, "_ff_fogfunc", &flat, super::fog_clip::MAX_FOG_FUNC_POINTS, 2);
                self.set_internal_uniform_i(prog, "_ff_fogfunc_n", &n);
            }
        }
        p
    }

    /// Writes the combiner uniforms of the [`FF_COMBINE_UNIFORMS`] units of `key` (the program's key) from `state`
    /// (the fragment state's own key, same units), when they changed since the last draw with `prog`.
    fn write_combine_uniforms(&mut self, prog: u32, key: &FFFragmentKey, state: &FFFragmentKey) {
        let units: Vec<&FFUnitKey> = key.units.iter().zip(&state.units).filter(|(k, _)| k.mode == FF_COMBINE_UNIFORMS).map(|(_, s)| s).collect();
        if units.is_empty() {
            return;
        }
        let values: Vec<[[f32; 4]; 4]> = units.iter().map(|u| combine_uniform_values(u)).collect();
        if self.compat.ffdraw.combine_values.get(&prog) == Some(&values) {
            return;
        }
        for (u, v) in units.iter().zip(&values) {
            for (name, x) in combine_uniform_names(u.unit).iter().zip(v) {
                self.set_internal_uniform_f(prog, name, x);
            }
        }
        self.compat.ffdraw.combine_values.insert(prog, values);
    }

    /// `ffVertexProgram`: the fixed-function vertex program of the current state, producing the texture
    /// coordinates the fragment stage `fs` (a program name) reads.
    pub(crate) fn ff_vertex_program(&mut self, fs: Option<u32>) -> Option<u32> {
        let mut needed = vec![false; FF_MAX_TEXTURE_COORDS];
        if let Some(fp) = fs {
            let names: Vec<String> = self
                .with_stage(fp, ShaderStage::Fragment, |st| st.inputs.iter().map(|v| v.borrow().name.clone()).collect())
                .unwrap_or_default();
            for n in names {
                if let Some(i) = n.strip_prefix("gl_TexCoord[").and_then(|r| r.strip_suffix(']')).and_then(|d| d.parse::<usize>().ok()) {
                    if i < needed.len() {
                        needed[i] = true;
                    }
                }
            }
        }
        // Feedback returns the texture coordinates of unit 0 whether or not texturing uses them.
        if self.ff_render_mode_feedback() {
            needed[0] = true;
        }
        let key = self.ff_vertex_key(&needed);
        let ks = format!("{key:?}");
        let p = match self.compat.ffdraw.vertex_programs.get(&ks) {
            Some(p) => *p,
            None => {
                let p = self.build_internal_stage_program(ShaderStage::Vertex, &ff_vertex_shader(&key), "fixed-function");
                if let Some(Some(evicted)) = self.compat.ffdraw.vertex_programs.insert(ks, p) {
                    self.release_ff_program(evicted);
                }
                p
            }
        };
        if let Some(prog) = p {
            self.write_blend_uniforms(prog, key.blend);
            if key.deform_geom {
                let map = self.compat.ff.ffd.geometry.clone();
                self.write_ffd_uniforms(prog, &map, "_ff_ffd_");
            }
            if key.deform_tex {
                let map = self.compat.ff.ffd.texture.clone();
                self.write_ffd_uniforms(prog, &map, "_ff_tffd_");
            }
        }
        p
    }

    /// The geometry deformation map of GL_SGIX_polynomial_ffd as the uniforms of the vertex program (`_ff_ffd_ord`,
    /// `_ff_ffd_dom`, `_ff_ffd_pts`: see `gl_shader::ff::shadergen`).
    fn write_ffd_uniforms(&mut self, prog: u32, map: &crate::sgix_ffd::DeformMap, prefix: &str) {
        let max = crate::sgix_ffd::MAX_DEFORMATION_ORDER;
        let ord = map.order.map(|o| o as i32);
        self.set_internal_uniform_i(prog, &format!("{prefix}ord"), &ord);
        let dom: Vec<f32> = map.domain.iter().flatten().map(|&v| v as f32).collect();
        self.set_internal_uniform_array(prog, &format!("{prefix}dom"), &dom, 3, 2);
        let mut pts = vec![0f32; 4 * max];
        for (i, p) in map.points.iter().enumerate().take(max) {
            pts[4 * i..4 * i + 3].copy_from_slice(&[p[0] as f32, p[1] as f32, p[2] as f32]);
        }
        self.set_internal_uniform_array(prog, &format!("{prefix}pts"), &pts, max, 4);
    }

    /// Generated fixed-function programs are private to this context. Eviction
    /// releases the linked AST and default-uniform slot; submitted draws retain
    /// their GPU modules and pipelines independently of the GL program object.
    fn release_ff_program(&mut self, program: u32) {
        self.draw.uniform_slots.remove(&program);
        self.compat.ffdraw.combine_values.remove(&program);
        let _ = self.delete_program(program);
    }

    /// `ffRasterizingPoints`: points are rasterized: `GL_POINTS`, or polygons in the `GL_POINT` polygon mode of the
    /// face group being drawn (the draw path sets `FFState::drawing_points` / `drawing_polygons`).
    pub fn ff_rasterizing_points(&self) -> bool {
        let ff = &self.compat.ff;
        ff.drawing_points || (ff.drawing_polygons && self.ff_polygon_mode() == GL_POINT)
    }

    /// `unitKey`: the effective texture target of a unit: the highest-priority enabled target with a complete
    /// texture (`None`: texturing is off for the unit).
    pub fn ff_unit_key(&mut self, unit: usize) -> Option<FFUnitKey> {
        let u = self.compat.ff.tex_units.get(unit)?.clone();
        let sprite = self.compat.ff.enabled(GL_POINT_SPRITE) && self.ff_rasterizing_points();
        let bump_matrix = self.compat.ff.bump_matrix;
        let sampler = match self.textures.sampler_name(unit) {
            0 => None,
            name => self.sampler_params(name),
        };
        let order = [
            (GL_TEXTURE_CUBE_MAP, FFTarget::Cube),
            (GL_TEXTURE_3D, FFTarget::T3D),
            (GL_TEXTURE_RECTANGLE, FFTarget::Rect),
            (GL_TEXTURE_2D, FFTarget::T2D),
            (GL_TEXTURE_1D, FFTarget::T1D),
        ];
        for (cap, target) in order {
            if !u.target_enabled(cap) {
                continue;
            }
            let e = u.env.clone();
            let found = self
                .with_texture(TexRef::Unit(unit, cap), "fixed-function texturing", |_, tex| {
                    // (A sampler object replaces only the sampling state: the levels and swizzle stay the texture's.)
                    let params = tex.sampling_params(sampler.as_ref());
                    // An incomplete texture disables texturing for the unit (GL 4.6 compatibility 8.17).
                    if !tex.is_complete_with_sampler(sampler.as_ref()) {
                        return Ok(None);
                    }
                    // Base internal format: the legacy one (ALPHA, LUMINANCE, ...) when the pixel layer emulates it.
                    let base_level = params.base_level.max(0) as u32;
                    let internal = tex
                        .format
                        .as_ref()
                        .and_then(|f| f.legacy.as_ref())
                        .map(|l| l.base)
                        .or_else(|| tex.level_info(base_level).map(|l| l.internal_format))
                        .or_else(|| tex.level_info(0).map(|l| l.internal_format))
                        .unwrap_or(GL_RGBA8);
                    let depth_mode = tex.params.depth_texture_mode.unwrap_or(GL_LUMINANCE);
                    let is_depth = tex.format.as_ref().is_some_and(|f| f.depth);
                    Ok(Some((is_depth && params.compare_mode == GL_COMPARE_REF_TO_TEXTURE, tex_format_class(internal, depth_mode))))
                })
                .ok()
                .flatten();
            let (shadow, format) = found?;
            return Some(FFUnitKey {
                unit: unit as i64,
                target,
                shadow,
                format,
                mode: i(e.mode),
                combine_rgb: i(e.combine_rgb),
                combine_alpha: i(e.combine_alpha),
                src_rgb: e.src_rgb.iter().map(|&v| i(v)).collect(),
                src_alpha: e.src_alpha.iter().map(|&v| i(v)).collect(),
                operand_rgb: e.operand_rgb.iter().map(|&v| i(v)).collect(),
                operand_alpha: e.operand_alpha.iter().map(|&v| i(v)).collect(),
                rgb_scale: e.rgb_scale,
                alpha_scale: e.alpha_scale,
                lod_bias: u.lod_bias,
                coord_replace: u.coord_replace && sprite,
                bump: (e.mode == GL_COMBINE && e.combine_rgb == 0x877b)
                    .then(|| FFBump { target: i64::from(e.bump_target) - i64::from(GL_TEXTURE0), matrix: bump_matrix.to_vec() }),
            });
        }
        None
    }

    /// `fragmentKey`.
    pub fn ff_fragment_key(&mut self) -> FFFragmentKey {
        let mut units: Vec<FFUnitKey> = Vec::new();
        for n in 0..FF_MAX_TEXTURE_UNITS {
            if let Some(k) = self.ff_unit_key(n) {
                units.push(k);
            }
        }
        // ARB_texture_env_crossbar: a combiner that references (GL_TEXTUREn) a unit without enabled, complete
        // texturing makes its own unit behave as if texturing were disabled.
        let enabled: Vec<i64> = units.iter().map(|u| u.unit).collect();
        let t0 = i64::from(GL_TEXTURE0);
        let refs_ok = |u: &FFUnitKey| {
            u.mode != i64::from(GL_COMBINE)
                || u.src_rgb.iter().chain(&u.src_alpha).all(|&s| !(s >= t0 && s < t0 + 32) || enabled.contains(&(s - t0)))
        };
        let kept: Vec<FFUnitKey> = units.iter().filter(|u| refs_ok(u)).cloned().collect();
        let extra: Vec<FFUnitKey> = units
            .iter()
            .filter(|u| !refs_ok(u) && kept.iter().any(|k| k.src_rgb.iter().chain(&k.src_alpha).any(|&s| s == t0 + u.unit)))
            .cloned()
            .collect();
        let ff = &self.compat.ff;
        let lighting = ff.enabled(GL_LIGHTING);
        FFFragmentKey {
            units: kept,
            extra_samples: extra,
            color_sum: ff.enabled(GL_COLOR_SUM) || (lighting && ff.light_model.color_control == GL_SEPARATE_SPECULAR_COLOR),
            fog: if ff.enabled(GL_FOG) { i(ff.fog.mode) } else { 0 },
            fog_depth: ff.fog.coord_src == GL_FRAGMENT_DEPTH && ff.fog.distance == 0x855c,
            global_alpha: self.legacy_ff.global_alpha_enabled,
            combiners: self.compat.ff.combiners.key(),
        }
    }

    /// `vertexKey`: `tex_coords_needed[i]` says whether texture coordinate set `i` is read (by the fragment stage).
    pub fn ff_vertex_key(&self, tex_coords_needed: &[bool]) -> FFVertexKey {
        let ff = &self.compat.ff;
        let lighting = ff.enabled(GL_LIGHTING);
        let mut lights = Vec::new();
        if lighting {
            for n in 0..FF_MAX_LIGHTS {
                if !ff.enabled(GL_LIGHT0 + n as u32) {
                    continue;
                }
                let l = &ff.lights[n];
                lights.push(FFLightKey { index: n as i64, positional: l.position[3] != 0.0, spot: l.spot_cutoff != 180.0 });
            }
        }
        let tex_coords = (0..FF_MAX_TEXTURE_COORDS)
            .map(|n| {
                if !tex_coords_needed.get(n).copied().unwrap_or(false) {
                    return None;
                }
                let u = &ff.tex_units[n];
                Some([0, 1, 2, 3].map(|c| if (u.gen_enabled >> c) & 1 != 0 { i(u.gen[c].mode) } else { 0 }))
            })
            .collect();
        let at = ff.point.distance_attenuation;
        FFVertexKey {
            lighting,
            lights,
            two_side: lighting && ff.light_model.two_side,
            local_viewer: ff.light_model.local_viewer,
            separate_specular: ff.light_model.color_control == GL_SEPARATE_SPECULAR_COLOR,
            color_material: (lighting && ff.enabled(GL_COLOR_MATERIAL))
                .then(|| FFColorMaterial { face: i(ff.color_material_face), mode: i(ff.color_material_mode) }),
            normalize: ff.enabled(GL_NORMALIZE),
            rescale_normal: ff.enabled(GL_RESCALE_NORMAL),
            tex_coords,
            fog_coord: ff.fog.coord_src == GL_FOG_COORD,
            fog_distance: (ff.fog.distance != 0x855c).then_some(i(ff.fog.distance)),
            // The derived size is also clamped to [GL_POINT_SIZE_MIN, GL_POINT_SIZE_MAX] without attenuation (as Mesa).
            point_attenuation: at[0] != 1.0 || at[1] != 0.0 || at[2] != 0.0 || ff.point.size_min > 0.0 || ff.point.size_max < 2048.0,
            vertex_materials: if lighting { ff.vertex_materials } else { None },
            deform_geom: ff.ffd.mask & crate::sgix_ffd::GEOMETRY_DEFORMATION_BIT != 0,
            deform_tex: ff.ffd.mask & crate::sgix_ffd::TEXTURE_DEFORMATION_BIT != 0,
            blend: self.legacy_ff.blend_key(),
        }
    }

    /// `fragColorClamped`: ARB_color_buffer_float fragment color clamping applies (`CLAMP_FRAGMENT_COLOR` TRUE, or
    /// FIXED_ONLY with only fixed-point color buffers). The texture environment and fog colors and the alpha test
    /// reference are then used clamped, and they, the blend and clear colors and texture border colors are queried
    /// clamped.
    pub fn frag_color_clamped(&self) -> bool {
        self.frag_color_clamped_with(None)
    }

    /// [`Self::frag_color_clamped`] for callers holding the share lock (`t`).
    pub(crate) fn frag_color_clamped_with(&self, t: Option<&crate::share::ShareTables>) -> bool {
        let c = self.state.fbops.clamp_fragment;
        c == GL_TRUE as u32 || (c == GL_FIXED_ONLY && !self.draws_to_float_color_with(t))
    }

    /// `clampQueried`.
    pub fn clamp_queried(&self, v: Vec<f64>) -> Vec<f64> {
        if self.is_compat() && self.frag_color_clamped() {
            v.into_iter().map(crate::ff::uniforms::clamp01).collect()
        } else {
            v
        }
    }

    /// Whether the draw framebuffer has a floating-point color buffer (FIXED_ONLY color clamping).
    pub fn draws_to_float_color(&self) -> bool {
        self.draws_to_float_color_with(None)
    }

    pub(crate) fn draws_to_float_color_with(&self, t: Option<&crate::share::ShareTables>) -> bool {
        let fb = self.framebuffers.draw;
        if fb == 0 {
            return false;
        }
        if let Some((_, v)) = self.draw.replay_float_color.filter(|&(f, _)| f == fb) {
            return v;
        }
        // (Inside a draw the attachments do not change: the answer is kept until the draw ends.)
        let in_draw = self.draw.draw_depth > 0;
        if let (true, Some((f, v))) = (in_draw, self.draw.float_color_memo.get()) {
            if f == fb {
                return v;
            }
        }
        let v = (0..crate::framebuffers::MAX_DRAW_BUFFERS as u32)
            .any(|k| self.fb_image_info_with(t, fb, GL_COLOR_ATTACHMENT0 + k).and_then(|ai| ai.info).is_some_and(|info| info.kind == ComponentKind::Float));
        if in_draw {
            self.draw.float_color_memo.set(Some((fb, v)));
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::test_context_with;
    use crate::Profile;

    fn compat() -> Context {
        test_context_with(|a| a.profile = Profile::Compatibility).0
    }

    #[test]
    fn initial_keys() {
        let mut c = compat();
        let v = c.ff_vertex_key(&[]);
        assert!(!v.lighting && v.lights.is_empty() && v.color_material.is_none());
        assert_eq!(v.tex_coords.len(), 8);
        assert!(v.tex_coords.iter().all(Option::is_none));
        assert!(!v.fog_coord && v.fog_distance.is_none() && !v.point_attenuation && v.vertex_materials.is_none());
        let f = c.ff_fragment_key();
        assert!(f.units.is_empty() && f.extra_samples.is_empty() && !f.color_sum);
        assert_eq!(f.fog, 0);
        assert!(f.fog_depth);
    }

    #[test]
    fn lighting_fog_and_texgen_keys() {
        let mut c = compat();
        c.enable(GL_LIGHTING).unwrap();
        c.enable(GL_LIGHT0).unwrap();
        c.enable(GL_LIGHT0 + 2).unwrap();
        c.light_fv(GL_LIGHT0 + 2, GL_POSITION, &[0.0, 0.0, 1.0, 1.0]).unwrap();
        c.light_f(GL_LIGHT0 + 2, GL_SPOT_CUTOFF, 30.0).unwrap();
        c.light_model_fv(GL_LIGHT_MODEL_TWO_SIDE, &[1.0]).unwrap();
        c.light_model_f(GL_LIGHT_MODEL_COLOR_CONTROL, f64::from(GL_SEPARATE_SPECULAR_COLOR)).unwrap();
        c.enable(GL_COLOR_MATERIAL).unwrap();
        c.enable(GL_FOG).unwrap();
        c.fog_f(GL_FOG_MODE, f64::from(GL_LINEAR)).unwrap();
        c.fog_f(GL_FOG_COORD_SRC, f64::from(GL_FOG_COORD)).unwrap();
        c.point_parameter(GL_POINT_SIZE_MIN, 1.0).unwrap();
        c.active_texture(GL_TEXTURE1).unwrap();
        c.enable(GL_TEXTURE_GEN_S).unwrap();
        c.tex_gen_d(GL_S, GL_TEXTURE_GEN_MODE, f64::from(GL_OBJECT_LINEAR)).unwrap();
        let mut needed = vec![false; 8];
        needed[1] = true;
        let v = c.ff_vertex_key(&needed);
        assert!(v.lighting && v.two_side && v.separate_specular && v.fog_coord && v.point_attenuation);
        assert_eq!(v.lights, vec![FFLightKey { index: 0, positional: false, spot: false }, FFLightKey { index: 2, positional: true, spot: true }]);
        assert_eq!(v.color_material, Some(FFColorMaterial { face: i64::from(GL_FRONT_AND_BACK), mode: i64::from(GL_AMBIENT_AND_DIFFUSE) }));
        assert_eq!(v.tex_coords[1], Some([i64::from(GL_OBJECT_LINEAR), 0, 0, 0]));
        assert!(v.tex_coords[0].is_none());
        let f = c.ff_fragment_key();
        assert!(f.color_sum);
        assert_eq!(f.fog, i64::from(GL_LINEAR));
        // The fog depth key needs depth fog (not FOG_COORD).
        assert!(!f.fog_depth);
    }

    #[test]
    fn units_without_complete_textures_are_off() {
        let mut c = compat();
        c.enable(GL_TEXTURE_2D).unwrap();
        // The default texture has no image: incomplete, texturing is off.
        assert!(c.ff_unit_key(0).is_none());
        assert!(c.ff_unit_key(1).is_none());
        assert!(c.ff_unit_key(20).is_none());
        assert!(c.ff_fragment_key().units.is_empty());
    }

    #[test]
    fn ff_programs_are_built_and_cached() {
        let mut c = compat();
        let f = c.ff_fragment_program().expect("fragment program");
        assert!(Context::is_internal_program(f));
        assert_eq!(c.ff_fragment_program(), Some(f));
        let v = c.ff_vertex_program(Some(f)).expect("vertex program");
        assert_eq!(c.ff_vertex_program(Some(f)), Some(v));
        c.enable(GL_LIGHTING).unwrap();
        c.enable(GL_LIGHT0).unwrap();
        let v2 = c.ff_vertex_program(Some(f)).expect("lit vertex program");
        assert_ne!(v, v2);
        // The substitution of a draw without a program.
        c.ff_draw_prepare();
        let st = c.active_stages();
        assert_eq!((st.vs, st.fs), (Some(v2), Some(f)));
        assert!(c.ff_vertex_active());
    }

    #[test]
    fn combiner_states_share_a_program() {
        let mut c = compat();
        c.bind_texture(GL_TEXTURE_2D, 1).unwrap();
        c.tex_storage(2, TexRef::Bound(GL_TEXTURE_2D), 1, GL_RGBA8, 4, 4, 1).unwrap();
        c.enable(GL_TEXTURE_2D).unwrap();
        c.tex_env_f(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, f64::from(GL_COMBINE)).unwrap();
        c.tex_env_f(GL_TEXTURE_ENV, GL_COMBINE_RGB, f64::from(GL_ADD)).unwrap();
        let p = c.ff_fragment_program().expect("combine program");
        let uniforms = |c: &Context| c.share.lock().program_opt(p).unwrap().uniform_data.clone();
        let add = uniforms(&c);
        c.tex_env_f(GL_TEXTURE_ENV, GL_COMBINE_RGB, f64::from(GL_INTERPOLATE)).unwrap();
        c.tex_env_f(GL_TEXTURE_ENV, GL_SOURCE0_RGB, f64::from(GL_CONSTANT)).unwrap();
        c.tex_env_f(GL_TEXTURE_ENV, GL_RGB_SCALE, 4.0).unwrap();
        assert_eq!(c.ff_fragment_program(), Some(p), "one program for both combiners");
        assert_ne!(uniforms(&c), add, "the combiner reaches the program as uniforms");
        assert_eq!(c.compat.ffdraw.fragment_programs.len(), 1);
    }

    #[test]
    fn internal_program_from_sources() {
        let mut c = compat();
        let vs = "#version 460 core\nuniform vec4 uRect;\nvoid main() { gl_Position = uRect; }";
        let fs = "#version 460 core\nuniform vec4 uColor;\nlayout(location = 0) out vec4 o;\nvoid main() { o = uColor; }";
        let p = c.internal_program("t", vs, fs, &[]).expect("links");
        assert_eq!(c.internal_program("t", vs, fs, &[]), Ok(p));
        c.set_internal_uniform_f(p, "uColor", &[1.0, 0.5, 0.25, 1.0]);
        let share = c.share.clone();
        let t = share.lock();
        let prog = t.program_opt(p).unwrap();
        assert!(prog.link_status && prog.uniform_data.iter().any(|&b| b != 0));
    }

    #[test]
    fn color_clamping() {
        let mut c = compat();
        assert!(c.frag_color_clamped());
        c.clamp_color(GL_CLAMP_FRAGMENT_COLOR, GL_FALSE).unwrap();
        assert!(!c.frag_color_clamped());
        assert_eq!(c.clamp_queried(vec![2.0, -1.0]), vec![2.0, -1.0]);
        c.clamp_color(GL_CLAMP_FRAGMENT_COLOR, GL_TRUE).unwrap();
        assert_eq!(c.clamp_queried(vec![2.0, -1.0]), vec![1.0, 0.0]);
    }
}
