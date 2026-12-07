//! Inter-stage variables of a draw: emulation varyings and fitting the program's varyings into the limit. Port of
//! `src/gl/draw/varyings.ts`.
//!
//! The functions take gl-shader stages and varying assignments (`Rc` graphs): call them only with the share
//! group's tables locked, and keep their results inside the lock (see `CONVENTIONS.md`).

use std::rc::Rc;

use gl_shader::linker::{fit_varyings, spilled_varyings, varying_location_count, VaryingAssignment};
use gl_shader::pulling::{PullConfig, PullOutput, PullPolygon, VaryingExtras};
use gl_shader::translator::TranslatedStage;

use crate::enums::*;
use crate::Context;

impl Context {
    /// The key of the varyings of a draw (with its vertex and fragment layouts): every input of
    /// [`Context::varying_extras`] and [`Context::fit_draw_varyings`] besides the stages. `pull`: the pulled draw's
    /// configuration (its varyings may be spilled).
    pub(crate) fn spill_key(&self, fs: &TranslatedStage, clip_slots: i64, pull: Option<&PullConfig>) -> super::SpillKey {
        super::SpillKey {
            clip_slots,
            sample_shading: self.state.enabled(GL_SAMPLE_SHADING) == Some(true) && self.state.frag.min_sample_shading > 0.0,
            flat_legacy_colors: self.ff_flat_shading(),
            es: self.is_es(),
            clip_emulated: !self.adapter.features().has(gpu::Feature::ClipDistances),
            inter_stage_variables: self.adapter.limits().max_inter_stage_shader_variables,
            pull: pull.map(|p| {
                let lr = self.draw.legacy_raster.as_ref();
                super::PullVaryKey {
                    output: p.output,
                    polygon: p.polygon,
                    prim_divided: p.prim_divisor.unwrap_or(1) > 1 || p.prim_words,
                    polygon_smooth: p.polygon_smooth,
                    fill_rect: p.fill_rect,
                    pulls: p.cache || !p.attribs.is_empty(),
                    point_coord_replace: if p.output == PullOutput::PointQuads { self.point_coord_replace(fs) } else { 0 },
                    line_coord: lr.is_some_and(|l| l.line_coord),
                    point_smooth: lr.is_some_and(|l| l.point_smooth),
                    ms_coverage: super::ms_emulation::ms_coverage_needed(self, Some(fs)),
                    polygon_slope: p.polygon_slope,
                    polygon_facing: p.polygon_facing.is_some(),
                }
            }),
        }
    }

    /// Allocates locations for emulation varyings after the program's own varyings (TS `varyingExtras`).
    pub(crate) fn varying_extras(&self, vs: &TranslatedStage, fs: Option<&TranslatedStage>, varyings: &VaryingAssignment, pull: Option<&PullConfig>, primitive_id: bool) -> VaryingExtras {
        let mut extras = VaryingExtras::default();
        // Polygon offset of polygons drawn as lines / points: the source triangle's slope (flat f32, `PullConfig::polygon_slope`).
        let polygon_slope = pull.is_some_and(|p| p.polygon_slope && p.polygon != PullPolygon::Fill);
        let Some(fs) = fs else {
            // (Without a fragment stage the vertex stage writes no other varying: the polygon offset stage reads location 0.)
            if polygon_slope {
                extras.polygon_slope = Some(0);
            }
            return extras;
        };
        let mut next = varying_location_count(varyings, fs) as u32;
        let has_in = |n: &str| fs.builtin_inputs.contains(n);
        // Geometry shaders write gl_PrimitiveID themselves (the hardware index counts the emitted triangles).
        // Pulling that draws other primitives than the GL ones (polygon mode edges / vertices, wide lines and point
        // quads as triangles) numbers the GL primitives itself (piglit glsl-1.50 primitive-id-no-gs-line / -point).
        let decomposed = pull.is_some_and(|p| p.polygon != PullPolygon::Fill || p.output == PullOutput::WideLines || p.output == PullOutput::PointQuads);
        let primitive_index = self.adapter.features().has(gpu::Feature::PrimitiveIndex);
        if has_in("gl_PrimitiveID") && (primitive_id || pull.is_some_and(|p| !primitive_index || p.prim_divisor.unwrap_or(1) > 1 || p.prim_words || decomposed)) {
            extras.primitive_id = Some(next);
            next += 1;
        }
        if pull.is_some_and(|p| p.output == PullOutput::PointQuads) && (has_in("gl_PointCoord") || self.point_coord_replace(fs) != 0) {
            extras.point_coord = Some(next);
            next += 1;
        }
        let clip_emulated = !self.adapter.features().has(gpu::Feature::ClipDistances);
        if vs.builtin_outputs.contains("gl_ClipDistance") && (clip_emulated || has_in("gl_ClipDistance")) {
            extras.clip_distance = Some(next);
            // (Triangles clipped as geometry, `Context::clip_record_pass`: nothing to discard.)
            extras.clip_distance_discard = clip_emulated && !pull.is_some_and(|p| p.clipped);
            next += 2;
        }
        if has_in("gl_CullDistance") {
            extras.cull_distance = Some(next);
            next += 2;
        }
        let lr = self.draw.legacy_raster.as_ref();
        if pull.is_some_and(|p| p.output == PullOutput::WideLines) && lr.is_some_and(|l| l.line_coord) {
            extras.line_coord = Some(next);
            next += 1;
        }
        if pull.is_some_and(|p| p.output == PullOutput::PointQuads) && lr.is_some_and(|l| l.point_smooth) {
            extras.point_smooth = Some(next);
            next += 1;
        }
        if let Some(sp) = spilled_varyings(varyings) {
            extras.spill_index = Some(next);
            next += 1;
            if sp.perspective {
                extras.spill_bary = Some(next);
                next += 1;
            }
            if sp.linear {
                extras.spill_bary_linear = Some(next);
                next += 1;
            }
        }
        if pull.is_some_and(|p| p.output == PullOutput::Triangles && p.polygon_smooth) {
            extras.polygon_smooth = Some(next);
            next += 1;
        }
        if pull.is_some_and(|p| p.output == PullOutput::Triangles && p.fill_rect) {
            extras.fill_rect = Some(next);
            next += 2;
        }
        if polygon_slope {
            extras.polygon_slope = Some(next);
            next += 1;
        }
        // gl_FrontFacing of polygons drawn as lines / points: the source polygon's facing (flat u32,
        // `PullConfig::polygon_facing`).
        if has_in("gl_FrontFacing") && pull.is_some_and(|p| p.polygon_facing.is_some() && p.polygon != PullPolygon::Fill) {
            extras.polygon_facing = Some(next);
            next += 1;
        }
        // Geometry passthrough point quads have no pull records; GS/TES record draws use cache=true
        // even with no attributes. Ordinary pulls may also have no attributes (gl_VertexID only).
        if pull.is_some_and(|p| (!primitive_id || p.cache || !p.attribs.is_empty()) && matches!(p.output, PullOutput::Triangles | PullOutput::PointQuads | PullOutput::WideLines))
            && super::ms_emulation::ms_coverage_needed(self, Some(fs))
        {
            extras.coverage = Some(next);
        }
        extras
    }

    /// Inter-stage variables taken by fragment built-in inputs (WebGPU counts front_facing, sample_index,
    /// sample_mask, primitive_index) (TS `fragmentBuiltinSlots`).
    pub(crate) fn fragment_builtin_slots(&self, fs: &TranslatedStage, extras: &VaryingExtras) -> i64 {
        let bi = &fs.builtin_inputs;
        let mut n = 0;
        // (Polygons drawn as lines / points take their facing from a varying instead, counted with the extras.)
        if bi.contains("gl_FrontFacing") && extras.polygon_facing.is_none() {
            n += 1;
        }
        let sample_shading = self.state.enabled(GL_SAMPLE_SHADING) == Some(true) && self.state.frag.min_sample_shading > 0.0;
        let any_sampling = |s: &str| fs.inputs.iter().any(|i| i.borrow().sampling.as_deref() == Some(s));
        if bi.contains("gl_SampleID") || bi.contains("gl_SamplePosition") || sample_shading || any_sampling("sample") {
            n += 1;
        }
        if bi.contains("gl_SampleMaskIn") || any_sampling("centroid") || fs.uses_wcofs() {
            n += 1;
        }
        if bi.contains("gl_PrimitiveID") && fs.enables.contains("primitive_index") && extras.primitive_id.is_none() {
            n += 1;
        }
        n
    }

    /// The varyings of a draw fitted (packed, then spilled when `spill`) into the inter-stage variables the
    /// emulation varyings `extras`, the clip distances (`clip_slots` vec4s) and the fragment built-ins leave (TS
    /// `fitDrawVaryings`).
    pub(crate) fn fit_draw_varyings(&self, producer: &TranslatedStage, fs: &TranslatedStage, v: &Rc<VaryingAssignment>, extras: &VaryingExtras, clip_slots: i64, spill: bool) -> Rc<VaryingAssignment> {
        let budget = self.adapter.limits().max_inter_stage_shader_variables as i64 - extras_slots(extras) - clip_slots.max(self.fragment_builtin_slots(fs, extras));
        fit_varyings(v, producer, fs, budget, self.ff_flat_shading(), spill)
    }

    /// A location for one more flat varying of a draw whose varyings (fitted), emulation varyings and fragment built-ins
    /// are these, if the inter-stage variables leave one: the first after the varyings and the emulation varyings (which
    /// take the locations from 0 on). (Not the last of the limit: built-ins such as clip_distances take the top ones.)
    pub(crate) fn spare_varying_location(&self, fs: &TranslatedStage, v: &VaryingAssignment, extras: &VaryingExtras, clip_slots: i64) -> Option<i64> {
        let max = self.adapter.limits().max_inter_stage_shader_variables as i64;
        let location = varying_location_count(v, fs) + extras_slots(extras);
        let used = location + clip_slots.max(self.fragment_builtin_slots(fs, extras));
        (used < max && extras.spill_index.is_none() && extras.primitive_rate.is_none()).then_some(location)
    }
}

/// Inter-stage variables the emulation varyings take.
fn extras_slots(e: &VaryingExtras) -> i64 {
    i64::from(e.primitive_id.is_some())
        + i64::from(e.point_coord.is_some())
        + if e.clip_distance.is_some() { 2 } else { 0 }
        + if e.cull_distance.is_some() { 2 } else { 0 }
        + i64::from(e.line_coord.is_some())
        + i64::from(e.point_smooth.is_some())
        + i64::from(e.polygon_smooth.is_some())
        + i64::from(e.coverage.is_some())
        + i64::from(e.polygon_slope.is_some())
        + i64::from(e.polygon_facing.is_some())
        + if e.fill_rect.is_some() { 2 } else { 0 }
}
