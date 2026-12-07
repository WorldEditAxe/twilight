//! Per-fragment operations emulated outside the fixed-function pipeline (logic ops, alpha-to-one, shading rate):
//! vertex / fragment module variants. Port of `src/gl/draw/variants.ts`.
//!
//! The fragment variant is added to the fragment stage's [`ModuleOptions`] while the share group's tables are
//! locked (it reads the fragment stage's built-in inputs); the vertex variant and the compatibility header flags
//! come from the hooks in `hooks.rs`.

use std::collections::BTreeSet;

use gl_shader::linker::stage_module::vertex_side_effects;
use gl_shader::linker::{DepthClampEmu, DepthClip, EarlyTests, FsrOptions, ModuleOptions, MsEmuSample, WindowRects};
use gl_shader::translator::TranslatedStage;

use super::types::ColorKind;
use super::ActiveStages;
use crate::enums::*;
use crate::framebuffers::DrawTargets;
use crate::mappings::{draw_mode, is_triangle_mode};
use crate::state::raster::{SHADING_RATES, SHADING_RATE_COMBINERS};
use crate::Context;
use gpu::Feature;

/// `GL_CONSERVATIVE_RASTERIZATION_INTEL`.
pub const GL_CONSERVATIVE_RASTERIZATION_INTEL: u32 = 0x83FE;

/// The fixed-point representation the alpha test converts to (GL 4.6 compatibility 17.3.2): `(alpha bits, signed)` of
/// draw buffer 0, 8 unsigned bits without one (and for a fixed-point buffer without alpha bits); `None` for a
/// floating-point buffer (compared as floats). (Integer buffers skip the test.)
pub(crate) fn alpha_test_fixed(c: Option<&crate::framebuffers::ColorTarget>) -> Option<(u32, bool)> {
    use crate::formats::ComponentKind;
    use crate::framebuffers::NormKind;
    let Some(c) = c else { return Some((8, false)) };
    let signed = match (c.norm, c.info.kind) {
        (Some(NormKind::Unorm), _) | (None, ComponentKind::Unorm) => false,
        (Some(NormKind::Snorm), _) | (None, ComponentKind::Snorm) => true,
        _ => return None,
    };
    let bits = match c.info.internal {
        GL_RGB5_A1 => 1,
        GL_RGB10_A2 | GL_RGBA2 | GL_LUMINANCE6_ALPHA2 => 2,
        GL_RGBA4 | GL_ALPHA4 | GL_LUMINANCE4_ALPHA4 | GL_INTENSITY4 | GL_LUMINANCE12_ALPHA4 => 4,
        GL_RGBA12 | GL_ALPHA12 | GL_LUMINANCE12_ALPHA12 | GL_INTENSITY12 => 12,
        GL_RGBA16 | GL_RGBA16_SNORM | GL_ALPHA16 | GL_LUMINANCE16_ALPHA16 | GL_INTENSITY16 => 16,
        _ => 8,
    };
    Some((bits, signed))
}

impl Context {
    /// GL_DEPTH_CLAMP is on and the device cannot leave the depth unclipped (no depth-clip-control): the draw
    /// compresses the clip depth in the vertex stage and restores / clamps it in the fragment stage (the header flag
    /// `HDR_FLAG_DEPTH_CLAMP_EMU`; `gl_shader::linker::depth_clamp`). Needs the depth range applied by the viewport.
    pub(crate) fn depth_clamp_emulated(&self) -> bool {
        self.state.enabled(GL_DEPTH_CLAMP) == Some(true) && !self.adapter.features().has(Feature::DepthClipControl) && self.depth_range_viewport(None)
    }

    /// The fragment-stage options of the depth clamp emulation of a draw to `t` (see `depth_clamp_emulated`).
    pub(crate) fn depth_clamp_emulation(&self, t: &DrawTargets) -> Option<DepthClampEmu> {
        if !self.depth_clamp_emulated() {
            return None;
        }
        let [n, f] = self.state.vp.depth_range;
        let (n, f) = (f64::from(n), f64::from(f));
        // AMD_depth_clamp_separate: the plane that is not clamped is clipped (near: depth range n, far: f).
        let (near, far) = (self.state.enabled(GL_DEPTH_CLAMP_NEAR_AMD) == Some(true), self.state.enabled(GL_DEPTH_CLAMP_FAR_AMD) == Some(true));
        let clip = if near != far { Some(if near { (f, n > f) } else { (n, n <= f) }) } else { None };
        Some(DepthClampEmu { lo: n.min(f), hi: n.max(f), write: t.depth.is_some_and(|d| d.format.has_depth()), clip })
    }

    /// GL_PROGRAM_POINT_SIZE: the vertex stage's gl_PointSize is used (compatibility: also fixed-function point
    /// attenuation). OpenGL ES always takes the point size from gl_PointSize (ES 3.2 section 13.5).
    pub(crate) fn program_point_size_enabled(&self) -> bool {
        self.is_native_es() || self.state.enabled(GL_PROGRAM_POINT_SIZE) == Some(true) || self.ff_point_size_enabled()
    }

    /// Draw buffer 0 holds integers: alpha-to-coverage and alpha-to-one are skipped (GL 4.6 17.3.1).
    pub(crate) fn int_color_buffer0(t: &DrawTargets) -> bool {
        t.colors.first().copied().flatten().is_some_and(|c| c.kind != ColorKind::Float)
    }

    /// Fragment-module variant options for per-fragment emulation: the logic-op coverage output and
    /// GL_SAMPLE_ALPHA_TO_ONE (with alpha-to-coverage computed in the shader, since the fixed-function
    /// alpha-to-coverage would read the replaced alpha). May add the coverage location to `color_targets`. The
    /// options are set on `m`; the returned string is the variant's key (TS `fragmentVariant`).
    ///
    /// `fs`: the active fragment stage (under the share lock), `stages` the active stages.
    pub(crate) fn fragment_variant(
        &self,
        tables: &crate::share::ShareTables,
        t: &DrawTargets,
        stages: &ActiveStages,
        fs: Option<&TranslatedStage>,
        color_targets: &mut BTreeSet<i64>,
        m: &mut ModuleOptions,
    ) -> String {
        let mut key: Vec<String> = Vec::new();
        let on = |cap| self.state.enabled(cap) == Some(true);
        let d = &self.draw;
        let int0 = Self::int_color_buffer0(t);
        // gl_SampleMask only affects multisample rasterization (GL 4.6 section 14.9.3): ignored for single-sampled
        // targets.
        if t.samples <= 1 {
            m.single_sample = true;
            key.push("ss".into());
        }
        let ms_emu = t.ms_emu;
        let has_in = |n: &str| fs.is_some_and(|s| s.builtin_inputs.contains(n));
        if ms_emu > 0 && d.ms_sample.is_some() && !on(GL_MULTISAMPLE) && fs.is_some_and(vertex_side_effects) && has_in("gl_SampleMaskIn") {
            let s = d.ms_sample.unwrap_or(0);
            m.sample_mask_in_bit = Some(i64::from(s));
            key.push(format!("smb{s}"));
        }
        // GL_SAMPLE_MASK clears its samples from gl_SampleMaskIn (multisample targets; GL 4.6 section 14.9.3).
        if (t.samples > 1 || ms_emu > 0) && on(GL_SAMPLE_MASK) && has_in("gl_SampleMaskIn") {
            let v = self.state.frag.sample_mask;
            m.sample_mask_in = Some(i64::from(v));
            key.push(format!("smi{v}"));
        }
        if ms_emu > 0 && d.ms_sample.is_some() && on(GL_MULTISAMPLE) {
            // Emulated multisampling (one pass per sample): coverage is resolved in the shader.
            let per_sample = on(GL_SAMPLE_SHADING) && self.state.frag.min_sample_shading > 0.0;
            let idx = d.ms_sample.unwrap_or(0);
            // Programmable sample locations (ARB_sample_locations) of the draw framebuffer: the shader reports them.
            let positions = self.emulated_sample_location(self.framebuffers.draw, 0).map(|_| {
                let mut t = [(0.5, 0.5); 32];
                for (k, slot) in t.iter_mut().enumerate().take(ms_emu.min(32) as usize) {
                    let [x, y] = self.emulated_sample_location(self.framebuffers.draw, k as u32).unwrap_or([0.5, 0.5]);
                    *slot = (f64::from(x), f64::from(y));
                }
                t
            });
            m.ms_emu_sample = Some(MsEmuSample { index: i64::from(idx), count: i64::from(ms_emu), per_sample, positions });
            key.push(format!("mse{idx}/{ms_emu}{}", if per_sample { "p" } else { "" }));
            if let Some(t) = positions {
                key.push(format!("msl{:?}", &t[..ms_emu.min(32) as usize]));
            }
            if on(GL_SAMPLE_ALPHA_TO_ONE) && !int0 {
                m.alpha_to_one_samples = i64::from(ms_emu);
                key.push("a1".into());
            }
            // GL_SAMPLE_ALPHA_TO_COVERAGE reads the alpha of fragment color 0 even without a color buffer 0.
            if on(GL_SAMPLE_ALPHA_TO_COVERAGE) && !int0 {
                m.alpha_to_coverage_samples = i64::from(ms_emu);
                key.push("a2c".into());
            }
        }
        // GL_MULTISAMPLE disabled: alpha-to-coverage and alpha-to-one do not apply (GL 4.6 17.3.1: the multisample
        // fragment operations need MULTISAMPLE enabled and a multisample draw framebuffer).
        let ms_on = on(GL_MULTISAMPLE);
        if t.samples > 1 && ms_on && on(GL_SAMPLE_ALPHA_TO_ONE) && !int0 {
            m.alpha_to_one_samples = i64::from(t.samples);
            key.push("a1".into());
        }
        // Alpha-to-coverage in the shader with alpha-to-one (the fixed-function one would read the replaced alpha),
        // with gl_SampleMask written (WebGPU rejects alphaToCoverageEnabled with a sample_mask output), or without a
        // color target 0 (WebGPU reads the alpha of target 0).
        let dither_enable = self.state.frag.a2c_dither_mode == GL_ALPHA_TO_COVERAGE_DITHER_ENABLE_NV;
        if t.samples > 1
            && ms_emu == 0
            && ms_on
            && on(GL_SAMPLE_ALPHA_TO_COVERAGE)
            && !int0
            && (on(GL_SAMPLE_ALPHA_TO_ONE) || d.draw_fs_sample_mask || !color_targets.contains(&0) || dither_enable)
        {
            m.alpha_to_coverage_samples = i64::from(t.samples);
            key.push("a2c".into());
        }
        // NV_alpha_to_coverage_dither_control ENABLE: shader alpha-to-coverage with an ordered dither.
        if m.alpha_to_coverage_samples != 0 && dither_enable {
            m.alpha_to_coverage_dither = true;
            key.push("a2cd".into());
        }
        if t.depth.is_none() {
            m.no_depth_output = true;
            key.push("nd".into());
        }
        // Points and lines are front facing (GL 4.6 14.6.1): also when rasterized as quads (wide / smooth lines, sized
        // points), whose winding would decide WebGPU's front_facing.
        let pl = [GL_POINTS, GL_LINES, GL_LINE_STRIP, GL_LINE_LOOP, GL_LINES_ADJACENCY, GL_LINE_STRIP_ADJACENCY];
        if has_in("gl_FrontFacing") && stages.gs.is_none() && stages.tes.is_none() && pl.contains(&d.offset_draw_mode) {
            m.front_facing = Some(true);
            key.push("ff1".into());
        }
        // EXT_window_rectangles (application framebuffers only).
        let vp = &self.state.vp;
        if self.framebuffers.draw != 0 && (vp.window_rect_mode == GL_INCLUSIVE_EXT || !vp.window_rects.is_empty()) {
            let wr = WindowRects { inclusive: vp.window_rect_mode == GL_INCLUSIVE_EXT, rects: vp.window_rects.iter().map(|r| r.iter().map(|&v| f64::from(v)).collect()).collect() };
            key.push(format!("wr{}{:?}", wr.inclusive, wr.rects));
            m.window_rects = Some(wr);
        }
        // AMD_depth_clamp_separate: one plane clamped (unclipped depth), the other clipped in the fragment stage.
        let dc_near = on(GL_DEPTH_CLAMP_NEAR_AMD);
        let dc_far = on(GL_DEPTH_CLAMP_FAR_AMD);
        if dc_near != dc_far && self.adapter.features().has(Feature::DepthClipControl) {
            // Depth range [n, f] (n > f: reversed): the near plane is at window depth n, the far plane at f.
            let [n, f] = vp.depth_range;
            let dc = if dc_near { DepthClip { plane: f64::from(f), below: n > f } } else { DepthClip { plane: f64::from(n), below: n <= f } };
            key.push(format!("dclip{},{}", dc.plane, dc.below));
            m.depth_clip = Some(dc);
        }
        // GL_DEPTH_CLAMP without depth-clip-control: the stage restores the depth the vertex stage compressed.
        if let Some(dc) = self.depth_clamp_emulation(t) {
            key.push(format!("dcl{:?},{:?},{}", dc.lo, dc.hi, dc.write));
            m.depth_clamp = Some(dc);
        }
        // Polygon offset WebGPU's depth bias cannot represent exactly: added by the stage (see polygon_offset_fragment).
        if let Some(po) = self.polygon_offset_fragment(t, Some(tables), fs) {
            // (The factor, units and clamp are draw header words, `make_header`: one module serves every value. `r` matters
            // by its kind only, fixed or float: its value is in the constant word too.)
            key.push(format!("po{},{},{:?},{}", u8::from(po.r.is_some()), po.slope, po.range, po.per_sample));
            m.polygon_offset = Some(po);
        }
        if on(GL_CONSERVATIVE_RASTERIZATION_INTEL) && is_triangle_mode(draw_mode(d.offset_draw_mode).unwrap_or(crate::mappings::DrawMode::Points)) {
            m.conservative = true;
            key.push("cons".into());
        }
        if let Some(fs) = d.fetch_state.as_ref().filter(|f| !f.discard) {
            m.fb_fetch = Some(fs.desc.clone());
            key.push(format!("fbf{:?}", fs.desc));
        }
        if let Some(n) = d.mark_output {
            m.fragment_mark = Some(n);
            key.push(format!("fmk{n}"));
        }
        if let Some(e) = &d.early_tests_state {
            let et = EarlyTests { depth: e.depth.clone(), stencil: e.stencil.clone(), marker: e.marker };
            key.push(format!("early{et:?}"));
            m.early_tests = Some(et);
        }
        if let Some(lr) = &d.legacy_raster {
            if let (Some(apply), false) = (&lr.fs, lr.fs_key.is_empty()) {
                apply(m);
                key.push(lr.fs_key.clone());
            }
        }
        if let Some(p) = d.bindless_pass_index {
            m.bindless_pass = Some(u8::from(p != 0));
            key.push(format!("blp{}", u8::from(p != 0)));
        }
        if let Some(b) = d.stencil_export_bit.filter(|&b| b >= 0) {
            m.stencil_export_bit = Some(i64::from(b));
            key.push(format!("sx{b}"));
        }
        // Normalized formats stored as floats (RGB10, RGB12, RGBA12 ...): outputs clamped to the format's range.
        for &i in color_targets.iter() {
            let Some(n) = t.colors.get(i as usize).copied().flatten().and_then(|c| c.norm) else { continue };
            let lo = if n == crate::framebuffers::NormKind::Snorm { -1.0 } else { 0.0 };
            m.norm_clamp.get_or_insert_with(Default::default).insert(i, lo);
            key.push(format!("nc{i}{}", if n == crate::framebuffers::NormKind::Snorm { 's' } else { 'u' }));
        }
        // Source blend factors applied in the shader (see blend_constant_plan).
        for (i, x) in self.blend_constant_plan(Some(t)).shader_factors {
            if !color_targets.contains(&i) {
                continue;
            }
            key.push(format!("of{i}:{}:{}", x.f.iter().map(|v| gl_shader::jsnum::fmt(*v)).collect::<Vec<_>>().join("/"), gl_shader::jsnum::fmt(x.lo)));
            m.output_factors.get_or_insert_with(Default::default).insert(i, x);
        }
        // (A device without dual-source blending: the second output goes to a color location of its own.)
        if !self.adapter.features().has(gpu::Feature::DualSourceBlending) {
            m.dual_emulated = true;
        }
        if let Some(c) = d.logic_op_coverage {
            m.coverage_output = Some(c);
            color_targets.insert(c);
            key.push(format!("cov{c}"));
            // (A dual-source blend redirected to a composite: the second output's location is a target of the draw too, written, not blended.)
            if let Some(l) = d.dual_second {
                color_targets.insert(l);
                key.push(format!("ds{l}"));
            }
        }
        // Exact GL_SAMPLES_PASSED (`queries/exact_samples.rs`): the count target's location is written 1.
        // (Not in a pass that must not count, `suppress_occlusion`: the shader pass of the early fragment tests emulation.)
        if let Some(c) = d.sample_count_output.filter(|_| !d.suppress_occlusion) {
            m.count_output = Some(c);
            color_targets.insert(c);
            key.push(format!("cnt{c}"));
        }
        // GL_FRAGMENT_SHADER_INVOCATIONS: the fragment shader counts its invocations (helper invocations do not).
        if self.query_active(GL_FRAGMENT_SHADER_INVOCATIONS) {
            m.count_invocations = true;
            key.push("fsi".into());
        }
        if let Some(fsr) = self.fsr_state(tables, t) {
            key.push(format!(
                "fsr{}.{}{}",
                fsr.rate,
                fsr.ops.iter().map(i64::to_string).collect::<String>(),
                fsr.attachment.map_or(String::new(), |(w, h)| format!("a{w}x{h}"))
            ));
            m.fsr = Some(fsr);
        }
        // Compatibility: flat legacy colors, the alpha test, point sprites, fragment color clamping.
        self.fragment_variant_compat(tables, int0, fs, m, &mut key);
        // The alpha test compares in the representation of draw buffer 0: fixed point clamps to [0, 1]. (GL 4.6 17.3.4 quantizes
        // both values to the buffer's alpha bits; piglit fbo-alphatest-formats expects the comparison at full precision, as Mesa
        // and the hardware do, so the fixed-point compare uses 24 bits whatever the buffer has.)
        if m.alpha_test.is_some() {
            m.alpha_test_fixed = alpha_test_fixed(t.colors.first().copied().flatten().as_ref()).map(|(_, s)| (24, s));
            if let Some((b, s)) = m.alpha_test_fixed {
                key.push(format!("atf{b}{}", if s { "s" } else { "" }));
            }
        }
        key.join(",")
    }

    /// EXT_fragment_shading_rate state of a draw (`None`: every fragment is 1x1). A sample mask that is not all ones
    /// forces 1x1 (FRAGMENT_SHADING_RATE_WITH_SAMPLE_MASK_SUPPORTED_EXT is false); the fragment shader checks the
    /// other conditions (see fragmentEntry).
    pub(crate) fn fsr_state(&self, tables: &crate::share::ShareTables, t: &DrawTargets) -> Option<FsrOptions> {
        let r = &self.state.raster;
        let rate = SHADING_RATES.iter().find(|x| x.0 == r.shading_rate).map_or(0, |x| i64::from(x.1));
        let ops = r.shading_rate_combiners.map(|o| SHADING_RATE_COMBINERS.iter().position(|&c| c == o).unwrap_or(0) as i64);
        if rate == 0 && ops[0] == 0 && ops[1] == 0 {
            return None;
        }
        let on = |cap| self.state.enabled(cap) == Some(true);
        if t.samples > 1 && on(GL_SAMPLE_MASK) && (self.state.frag.sample_mask | !super::types::low_bits(t.samples)) != u32::MAX {
            return None;
        }
        if on(GL_SAMPLE_SHADING) && self.state.frag.min_sample_shading > 0.0 && t.samples > 1 {
            return None;
        }
        // The attachment only matters to the second combiner (keep ignores it).
        let attachment = if ops[1] != 0 {
            self.framebuffers.get(self.framebuffers.draw).and_then(|f| f.shading_rate).filter(|sr| tables.textures.get(sr.texture).is_some_and(|t| t.gpu.is_some())).map(|sr| (sr.texel_width as _, sr.texel_height as _))
        } else {
            None
        };
        Some(FsrOptions { rate, ops, attachment })
    }
}
