//! Fixed-function processing in the draw path (port of the draw-time overrides of `src/gl/context-compat.ts`: `draw`,
//! `activeStages`, `uniformSlot`, `pointCoordReplace`, `programPointSizeEnabled`, `headerCompat`, `vertexVariant`,
//! `fragmentVariant`, `shadowResultSwizzle`, `borderQueryClamped`).
//!
//! Rust has no inheritance: `draw/draw.rs` calls [`Context::ff_draw_enter`] / [`Context::ff_draw_prepare`] /
//! [`Context::ff_draw_leave`] around the core routine, and the hooks of `draw/hooks.rs` call the functions here.
//!
//! `activeStages` of the TS builds programs (cache lookups, compiles) every time it is asked. The draw path asks
//! from `&self` functions, so the substitution is resolved once per draw by [`Context::ff_draw_prepare`] (state does
//! not change within a draw) and `hooks::active_stages` applies the stored result.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use gl_shader::linker::ModuleOptions;
use gl_shader::translator::TranslatedStage;

use crate::draw::internal_link::InternalPrograms;
use crate::draw::hooks::HeaderCompat;
use crate::enums::*;
use crate::share::ShareTables;
use crate::textures::Texture;
use crate::types::GLenum;
use crate::Context;

static NEXT_SERIAL: AtomicU64 = AtomicU64::new(1);

/// The programs substituted for the missing stages of the current draw (TS `activeStages` of the compatibility
/// profile).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResolvedStages {
    pub vs: Option<u32>,
    pub fs: Option<u32>,
}

/// What an internal ARB / ATI program needs to fill its parameters (TS `arbInternal` value).
#[derive(Clone, Debug)]
pub struct ArbInternal {
    /// `true`: vertex program.
    pub vertex: bool,
    /// The program object (0: the default object); `None` for an ATI shader.
    pub obj: Option<u32>,
    /// The ATI_fragment_shader name (the shader's constants).
    pub ati: Option<u32>,
}

/// Compatibility draw-path state of a context.
pub struct FfDrawState {
    /// Identifies the context in the keys of the parameters written into shared programs (TS `contextSerial`).
    pub(crate) serial: u64,
    /// Internal programs built from sources (`internal_link.rs`).
    pub(crate) programs: InternalPrograms,
    /// TS `ffVertexPrograms` / `ffFragmentPrograms`: by the (debug text of the) shader generator key.
    pub(crate) vertex_programs: gpu::Lru<String, Option<u32>>,
    pub(crate) fragment_programs: gpu::Lru<String, Option<u32>>,
    /// The combiner uniforms last written into each fixed-function fragment program (`ff_fragment_program`).
    pub(crate) combine_values: HashMap<u32, Vec<[[f32; 4]; 4]>>,
    /// Fixed-function vertex processing feeds the current draw (two-sided lighting selects back colors).
    pub(crate) vertex_active: bool,
    /// The substitution of the draw in progress.
    pub(crate) resolved: Option<ResolvedStages>,
    /// ARB / ATI internal programs (TS `arbInternal`).
    pub(crate) arb_info: HashMap<u32, ArbInternal>,
    /// ATI_fragment_shader programs: shader name -> (cache key, program).
    pub(crate) ati_programs: HashMap<u32, (String, Option<u32>)>,
}

impl Default for FfDrawState {
    fn default() -> Self {
        FfDrawState {
            serial: NEXT_SERIAL.fetch_add(1, Ordering::Relaxed),
            programs: InternalPrograms::default(),
            vertex_programs: gpu::Lru::new(crate::draw::RENDER_PIPELINE_CACHE),
            fragment_programs: gpu::Lru::new(crate::draw::RENDER_PIPELINE_CACHE),
            combine_values: HashMap::new(),
            vertex_active: false,
            resolved: None,
            arb_info: HashMap::new(),
            ati_programs: HashMap::new(),
        }
    }
}

/// What [`Context::ff_draw_enter`] saves for [`Context::ff_draw_leave`].
pub struct FfDrawSaved {
    points: bool,
    polygons: bool,
    resolved: Option<ResolvedStages>,
    vertex_active: bool,
}

/// Polygon-like primitive modes (GL_QUADS, GL_QUAD_STRIP, GL_POLYGON included).
const POLYGON_MODES: [GLenum; 8] = [
    GL_TRIANGLES,
    GL_TRIANGLE_STRIP,
    GL_TRIANGLE_FAN,
    GL_TRIANGLES_ADJACENCY,
    GL_TRIANGLE_STRIP_ADJACENCY,
    0x0007,
    0x0008,
    0x0009,
];

impl Context {
    /// The start of the compatibility `draw` override: records what the draw renders (points / polygons), for the
    /// point sprite coordinate replacement of `ff_unit_key`.
    pub(crate) fn ff_draw_enter(&mut self, mode: GLenum) -> FfDrawSaved {
        let d = &mut self.compat.ffdraw;
        let saved = FfDrawSaved {
            points: self.compat.ff.drawing_points,
            polygons: self.compat.ff.drawing_polygons,
            resolved: d.resolved,
            vertex_active: d.vertex_active,
        };
        if self.attribs.profile == crate::Profile::Compatibility {
            self.compat.ff.drawing_points = mode == GL_POINTS;
            self.compat.ff.drawing_polygons = POLYGON_MODES.contains(&mode);
        }
        saved
    }

    /// The end of the compatibility `draw` override.
    pub(crate) fn ff_draw_leave(&mut self, s: FfDrawSaved) {
        self.compat.ff.drawing_points = s.points;
        self.compat.ff.drawing_polygons = s.polygons;
        self.compat.ffdraw.resolved = s.resolved;
        self.compat.ffdraw.vertex_active = s.vertex_active;
    }

    /// TS `activeStages` of the compatibility profile: stages no program supplies use fixed-function processing
    /// (GL 4.6 compatibility 11.1.3, 15.1): no program at all, a program without a vertex shader, or without a
    /// fragment shader. Builds (or finds) the programs and stores the substitution for `hooks::active_stages`.
    pub(crate) fn ff_draw_prepare(&mut self) {
        self.compat.ffdraw.resolved = None;
        self.compat.ffdraw.vertex_active = false;
        if !self.is_compat() {
            return;
        }
        let res = self.core_active_stages();
        if res.cs.is_some() {
            return;
        }
        let cur = self.programs.current_program;
        // (The executable in use: a failed relink keeps the last one that linked, GL 4.6 section 7.3.)
        if cur != 0 && !self.share.lock().program_opt(cur).is_some_and(|p| p.layout.is_some()) {
            return;
        }
        let has_vertex_stage = res.vs.is_some() || res.tes.is_some() || res.gs.is_some();
        let mut out = ResolvedStages::default();
        if res.fs.is_none() {
            // An enabled ARB fragment program (or ATI fragment shader) replaces fixed-function fragment processing.
            out.fs = self.arb_fragment_program().or_else(|| self.ff_fragment_program());
        }
        if !has_vertex_stage {
            if let Some(vp) = self.arb_vertex_program() {
                out.vs = Some(vp);
            } else {
                let fs = res.fs.or(out.fs);
                out.vs = self.ff_vertex_program(fs);
                self.compat.ffdraw.vertex_active = out.vs.is_some();
            }
        }
        self.compat.ffdraw.resolved = Some(out);
    }

    /// `ffVertexActive`.
    pub(crate) fn ff_vertex_active(&self) -> bool {
        self.compat.ffdraw.vertex_active
    }

    /// TS `uniformSlot` override: writes the built-in uniforms (and the ARB / ATI program parameters) of program
    /// `prog` before its default block is uploaded. `t`: the share group's tables, locked by the caller.
    pub(crate) fn uniform_slot_pre(&mut self, t: &mut ShareTables, prog: u32) {
        if !self.is_compat() {
            return;
        }
        self.write_builtin_uniforms(t, prog);
        self.write_arb_parameters(t, prog);
    }

    fn write_builtin_uniforms(&mut self, t: &mut ShareTables, prog: u32) {
        if t.program_opt(prog).and_then(|p| p.layout.as_ref()).is_none_or(|l| l.builtin_uniforms.is_empty()) {
            return;
        }
        let clamp = self.frag_color_clamped_with(Some(&*t));
        let serial = self.compat.ffdraw.serial;
        let version = self.compat.ff.version;
        let r = &self.state.raster;
        let (point_size, fade) = (f64::from(r.point_size), f64::from(r.point_fade_threshold));
        let Some(p) = t.program_opt_mut(prog) else { return };
        let Some(layout) = p.layout.as_ref().map(|l| std::rc::Rc::clone(l)) else { return };
        if layout.builtin_uniforms.is_empty() {
            return;
        }
        // (The link generation: a relinked program has a new default uniform block to fill.)
        let key = Some(crate::programs::BuiltinKey { serial, version, point_size: point_size.to_bits(), fade: fade.to_bits(), clamp, link_generation: p.link_generation });
        if p.builtin_version == key {
            return;
        }
        self.compat.builtin.clamp_colors = clamp;
        let extras = crate::ff::BuiltinExtras { point_size, point_fade_threshold: fade };
        if self.compat.builtin.write(&self.compat.ff, &layout.builtin_uniforms, &mut p.uniform_data, &extras) {
            p.uniform_version += 1;
        }
        p.builtin_version = key;
    }

    /// `pointCoordReplace`: bit i set when GL_COORD_REPLACE replaces gl_TexCoord[i] (read by `fs`) with the point
    /// sprite coordinate for the current draw.
    pub(crate) fn ff_point_coord_replace(&self, fs: &TranslatedStage) -> u32 {
        if !self.is_compat() || !self.ff_rasterizing_points() || !self.compat.ff.enabled(GL_POINT_SPRITE) {
            return 0;
        }
        let mut mask = 0u32;
        for (i, u) in self.compat.ff.tex_units.iter().enumerate() {
            if u.coord_replace && i < 32 {
                let name = format!("gl_TexCoord[{i}]");
                if fs.inputs.iter().any(|v| v.borrow().name == name) {
                    mask |= 1 << i;
                }
            }
        }
        mask
    }

    /// `programPointSizeEnabled` of the compatibility profile: fixed-function point size distance attenuation (and
    /// the GL_POINT_SIZE_MIN / MAX clamp) writes gl_PointSize.
    pub(crate) fn ff_point_size_enabled(&self) -> bool {
        let ff = &self.compat.ff;
        let at = ff.point.distance_attenuation;
        self.is_compat()
            && self.compat.ffdraw.vertex_active
            && (at[0] != 1.0 || at[1] != 0.0 || at[2] != 0.0 || ff.point.size_min > 0.0 || ff.point.size_max < 2048.0)
    }

    /// `headerCompat`: two-sided color, vertex color clamping and the alpha test reference.
    pub(crate) fn ff_header_compat(&self) -> HeaderCompat {
        if !self.is_compat() {
            return HeaderCompat::default();
        }
        let ff = &self.compat.ff;
        let mut flags = 0u32;
        let two_side = if self.compat.ffdraw.vertex_active {
            ff.enabled(GL_LIGHTING) && ff.light_model.two_side
        } else {
            ff.enabled(GL_VERTEX_PROGRAM_TWO_SIDE)
        };
        if two_side {
            flags |= gl_shader::compat::HDR_FLAG_TWO_SIDE as u32;
        }
        let cv = self.state.fbops.clamp_vertex;
        if cv == GL_TRUE as u32 || (cv == GL_FIXED_ONLY && !self.draws_to_float_color()) {
            flags |= gl_shader::compat::HDR_FLAG_CLAMP_VERTEX_COLOR as u32;
        }
        // The alpha test reference is clamped to [0, 1] (GL 4.6 compatibility 17.3.2, whatever the color clamping); the
        // fragment stage converts it to the representation of draw buffer 0 (`ModuleOptions::alpha_test_fixed`).
        let alpha_ref = crate::ff::uniforms::clamp01(ff.alpha_ref);
        HeaderCompat { flags, alpha_ref: alpha_ref as f32 }
    }

    /// `borderQueryClamped`: border colors are queried clamped.
    pub(crate) fn border_query_clamped(&self) -> bool {
        self.is_compat() && self.frag_color_clamped()
    }

    /// `shadowResultSwizzle`: the legacy shadow*() vec4 from the comparison result, by `GL_DEPTH_TEXTURE_MODE`.
    pub(crate) fn ff_shadow_result_swizzle(&self, tex: Option<&Texture>) -> Option<u32> {
        if !self.is_compat() {
            return None;
        }
        let mode = tex.and_then(|t| t.params.depth_texture_mode).unwrap_or(GL_LUMINANCE);
        // Selectors over (r, 0, 0, 1, 0, 1): 0 = r, 4 = 0, 3 = 1.
        let sel: [u32; 4] = if mode == GL_INTENSITY {
            [0, 0, 0, 0]
        } else if mode == GL_ALPHA {
            [4, 4, 4, 0]
        } else if mode == GL_RED {
            [0, 4, 4, 3]
        } else {
            [0, 0, 0, 3]
        };
        Some(sel[0] | (sel[1] << 3) | (sel[2] << 6) | (sel[3] << 9))
    }

    /// `vertexVariant` of the compatibility profile: `glShadeModel(GL_FLAT)` makes the legacy color varyings flat.
    pub(crate) fn ff_flat_shading(&self) -> bool {
        self.is_compat() && self.compat.ff.shade_model == GL_FLAT
    }

    /// `fragmentVariant` of the compatibility profile (added to the core variant's options and key): flat legacy
    /// colors, the alpha test, point sprite coordinate replacement and fragment color clamping.
    pub(crate) fn ff_fragment_variant(&self, tables: &ShareTables, int_buffer0: bool, fs: Option<&TranslatedStage>, m: &mut ModuleOptions, key: &mut Vec<String>) {
        if !self.is_compat() {
            return;
        }
        let ff = &self.compat.ff;
        if ff.shade_model == GL_FLAT {
            m.flat_legacy_colors = true;
            key.push("flat".into());
        }
        // The alpha test is skipped when color buffer 0 holds integers (EXT_texture_integer).
        if ff.enabled(GL_ALPHA_TEST) && ff.alpha_func != GL_ALWAYS && !int_buffer0 {
            m.alpha_test = Some(i64::from(ff.alpha_func));
            key.push(format!("at{}", ff.alpha_func));
        }
        let cr = fs.map_or(0, |f| self.ff_point_coord_replace(f));
        if cr != 0 {
            m.coord_replace = Some(i64::from(cr));
            key.push(format!("cr{cr}"));
        }
        // TRUE clamps to [0, 1] for every buffer, FIXED_ONLY when all are fixed-point (unsigned normalized buffers
        // clamp anyway; signed normalized ones would keep [-1, 0)).
        if self.frag_color_clamped_with(Some(tables)) {
            m.clamp_fragment_color = true;
            key.push("cfc".into());
        }
    }
}
