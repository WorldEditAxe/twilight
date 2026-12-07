//! The rasterized draw of tessellated patches: the tessellation evaluation shader as the vertex stage, or (side
//! effects, spilled varyings, quads, smoothing ...) as a compute pass writing vertex records that a body-less vertex
//! stage draws. Port of the last part of `drawTessellationStages` (`src/gl/draw/tessellation.ts`).

use std::collections::{BTreeMap, BTreeSet, HashSet};

use gl_shader::linker::geometry::vertex_record_spill_words;
use gl_shader::linker::stage_module::vertex_side_effects;
use gl_shader::linker::vertex::vertex_outputs;
use gl_shader::linker::{fit_key, spilled_varyings, ModuleOptions, VaryingAssignment};
use gl_shader::pulling::{
    pull_topology, pulled_vertex_count, vertex_record_stride, write_pull_uniform, FaceFilter, PullConfig, PullIndex, PullOutput, PullPolygon, PullPrim, PullTopology, PullUniformParams, PULL_UNIFORM_BYTES,
    VERTEX_RECORD_HEADER,
};
use gl_shader::tessellation::{tess_expand_module, tess_output_prim, tess_point_count_cpu, tess_vertex_count_cpu, TesCapture, TesCaptureItem, TESS_PARAMS_BYTES};
use gl_shader::translator::ShaderStage;
use gl_shader::types::{GType, ScalarKind};
use gpu::{shader_stage, BufferId, PrimitiveTopology};

use super::bindings::{StageBindings, TsResources};
use super::emu_util::{Dispatch, PassDraw, RawBinding};
use super::tessellation::TessDraw;
use super::types::{PatchWrite, PullPlan};
use super::util::{color_targets_of, frag_output_kinds};
use crate::enums::*;
use crate::programs::stage_module::StageModuleRef;
use crate::{Context, GlError, GlResult};

/// The side-effect capture pass of the evaluation shader (vertex records).
struct Fx {
    count: i64,
    stride: u32,
    cap_buf: BufferId,
    pt_buf: Option<BufferId>,
    points_per: i64,
    per_patch: i64,
    cap_mod: StageModuleRef,
    cap_b: StageBindings,
    plan: PullPlan,
    /// The records of an earlier rasterization of the draw (`TessDraw::fx_done`): the capture pass is not run again.
    reused: bool,
}

/// Everything built under the share lock.
struct Prep {
    fx: Option<Fx>,
    tes_mod: StageModuleRef,
    fs_mod: Option<StageModuleRef>,
    vb: StageBindings,
    fbnd: Option<StageBindings>,
    color_targets: BTreeSet<i64>,
    tes_args: Option<BufferId>,
    params_offset: u64,
}

impl Context {
    /// Draws the evaluated patches (TS: from "Nothing rasterized" on; the discard check is the caller's). Tessellated
    /// triangles in groups of faces of one polygon mode (`polygon_groups`: polygon modes, culling and polygon offset apply
    /// to them, GL 4.6 14.6), the evaluation shader's records drawn once per group.
    pub(super) fn tess_rasterize(&mut self, td: &mut TessDraw, known_count: i64, bound_count: i64, known: Option<(Vec<f64>, Vec<f64>)>) -> GlResult<()> {
        let tri = td.stages.gs.is_none() && tess_output_prim(&td.ti) == "triangles";
        if tri {
            // (Both faces filled: the plain draw.)
            if let Some(groups) = self.output_polygon_groups() {
                if groups.is_empty() {
                    // Every face culled: nothing is rasterized, but an evaluation shader with side effects still runs (its
                    // capture pass runs before the discard check).
                    let saved = self.state.enabled(GL_RASTERIZER_DISCARD) == Some(true);
                    self.state.set_cap(GL_RASTERIZER_DISCARD, true);
                    let r = self.tess_rasterize_mode(td, known_count, bound_count, known);
                    self.state.set_cap(GL_RASTERIZER_DISCARD, saved);
                    return r;
                }
                for g in groups {
                    let k = known.clone();
                    self.with_polygon_group(g, |c| c.tess_rasterize_mode(td, known_count, bound_count, k))?;
                }
                return Ok(());
            }
        }
        self.tess_rasterize_mode(td, known_count, bound_count, known)
    }

    /// One rasterization of the evaluated patches (see [`Context::tess_rasterize`]).
    #[allow(clippy::too_many_lines)]
    fn tess_rasterize_mode(&mut self, td: &mut TessDraw, known_count: i64, bound_count: i64, known: Option<(Vec<f64>, Vec<f64>)>) -> GlResult<()> {
        let _ = known_count;
        let (func, stages, targets) = (td.func, td.stages, td.targets);
        let (Some(vs_prog), Some(tes_prog)) = (stages.vs, stages.tes) else { return Ok(()) };
        let fs_prog = stages.fs;
        let ti = td.ti.clone();
        let pv = td.pv;
        let total = td.total;
        let params_offset = self.tess_write_params(td, td.cp_count, td.cp_stride, td.patch_stride.unwrap_or(0), 0)?;
        self.draw.ts_res = Some(TsResources {
            params_offset,
            cache: td.cache_buf,
            cp: td.cp_buf,
            patch: td.patch_buf.unwrap_or(td.cache_buf),
            args: td.args_buf.unwrap_or(td.cache_buf),
            read_only: true,
            out: None,
            pre: None,
        });
        // Smoothing / stipple of the tessellated primitives (legacyRaster set for the output primitive): drawn from
        // vertex records.
        let lr = if stages.gs.is_some() { None } else { self.draw.legacy_raster.clone() };
        let l = lr.clone().unwrap_or_default();
        let out_prim = tess_output_prim(&ti);
        let tes_smooth = lr.is_some()
            && match out_prim {
                "triangles" => l.polygon_smooth,
                "lines" => l.line_coord,
                _ => l.point_smooth,
            };
        let tes_fill_rect = out_prim == "triangles" && self.draw.fill_rect_draw && !l.polygon_smooth;
        let tes_wide = out_prim == "lines" && self.state.raster.line_width > 1.0;
        let line_width = self.state.raster.line_width;
        let ms_target = self.state.enabled(GL_MULTISAMPLE) == Some(true) && (self.draw.ms_sample.is_some() || self.fb_sample_info(self.framebuffers.draw).0 > 1);
        let clip_feature = self.adapter.features().has(gpu::Feature::ClipDistances);
        let native_es = self.is_es();
        let header = td.header;
        let attached = Self::attached_textures(targets);
        let color_formats: Vec<_> = targets.colors.iter().map(|c| c.map(|c| c.format)).collect();
        if let Some(fp) = fs_prog {
            self.sync_sampled_buffer_textures(&[fp]);
        }
        let point_size = self.state.raster.point_size;
        let pps = self.program_point_size_enabled();
        // Polygon mode LINE / POINT of the tessellated triangles (`with_polygon_group` set the group's mode, face filter and
        // compatibility rasterization): drawn as their edges / corners from the evaluation shader's records.
        let poly = if out_prim == "triangles" {
            match self.state.raster.polygon_mode {
                GL_LINE => PullPolygon::Line,
                GL_POINT => PullPolygon::Point,
                _ => PullPolygon::Fill,
            }
        } else {
            PullPolygon::Fill
        };
        let poly_slope = poly != PullPolygon::Fill && self.polygon_slope_wanted();
        let front_ccw = self.front_ccw();
        let share = self.share_ref();
        self.draw.share_locked = true;
        let prep = (|| -> GlResult<Option<Prep>> {
            let mut guard = share.lock();
            let t: &mut crate::share::ShareTables = &mut guard;
            let tl = self.tess_local(t, stages, pv).ok_or_else(|| GlError::invalid_operation(format!("{func}: the program is not linked")))?;
            let tes = tl.tes.clone();
            let (tes_lay, fsl) = self.stage_pair(t, tes_prog, fs_prog).ok_or_else(|| GlError::invalid_operation(format!("{func}: the program is not linked")))?;
            let fs_stage = fsl.as_ref().and_then(|x| x.stages.get(&ShaderStage::Fragment).cloned());
            // Varyings: the tessellation evaluation stage feeds the fragment stage.
            let varyings0: std::rc::Rc<VaryingAssignment> = match (&fs_stage, fs_prog) {
                (Some(_), Some(_)) => {
                    self.base_varyings(tes_prog, fs_prog, &tes_lay, &tes, fs_stage.as_deref())?
                }
                _ => Default::default(),
            };
            // Varyings beyond the inter-stage variables: packed, then spilled (read from the vertex records below).
            // Point mode points larger than one pixel (or read with gl_PointCoord) are drawn as quads from vertex
            // records.
            let tes_ms_cov = super::ms_emulation::ms_coverage_needed(self, fs_stage.as_deref());
            let tes_quads = ti.point_mode
                && (tes_ms_cov
                    || point_size != 1.0
                    || (pps && tes.builtin_outputs.contains("gl_PointSize"))
                    || fs_stage.as_ref().is_some_and(|f| f.builtin_inputs.contains("gl_PointCoord"))
                    || fs_stage.as_ref().is_some_and(|f| self.point_coord_replace(f) != 0)
                    || l.point_smooth);
            // The configuration of the draw from the vertex records (when there is one, see `tes_fx`): the varyings are fitted
            // with the emulation varyings it adds (point coordinates, line coordinates, coverage, the polygon slope and facing
            // of triangles drawn as lines / points ...), and the point list's slot.
            let prim = match out_prim {
                "points" => PullPrim::Points,
                "lines" => PullPrim::Lines,
                _ => PullPrim::Triangles,
            };
            let wide_lines = out_prim == "lines" && (line_width > 1.0 || l.line_coord || tes_ms_cov);
            // Triangles drawn as edges (wide, stippled, smoothed, of the ES diamond rule like plain lines) or corners (quads
            // for sizes, gl_PointCoord, smoothing), each tested for its facing first (culling before the polygon mode).
            let pwide = poly == PullPolygon::Line && (line_width > 1.0 || l.line_coord || tes_ms_cov || (native_es && !ms_target));
            let fs_point = fs_stage.as_ref().is_some_and(|f| f.builtin_inputs.contains("gl_PointCoord") || self.point_coord_replace(f) != 0);
            let pquads = poly == PullPolygon::Point && (point_size != 1.0 || (pps && tes.builtin_outputs.contains("gl_PointSize")) || fs_point || l.point_smooth || tes_ms_cov);
            let any_wide = wide_lines || pwide;
            let rec_cfg = PullConfig {
                attribs: Vec::new(),
                slots: 0,
                index: PullIndex::None,
                prim,
                polygon: poly,
                output: if tes_quads || pquads {
                    PullOutput::PointQuads
                } else if poly == PullPolygon::Point {
                    PullOutput::Points
                } else if pwide {
                    PullOutput::WideLines
                } else if poly == PullPolygon::Line {
                    PullOutput::Lines
                } else if wide_lines {
                    PullOutput::WideLines
                } else {
                    match prim {
                        PullPrim::Points => PullOutput::Points,
                        PullPrim::Lines => PullOutput::Lines,
                        _ => PullOutput::Triangles,
                    }
                },
                provoking_last: false,
                cache: true,
                cull: tes.builtin_outputs.contains("gl_CullDistance"),
                face_filter: if poly != PullPolygon::Fill { l.face_filter.map(|f| FaceFilter { ccw: front_ccw, ..f }) } else { None },
                polygon_slope: poly_slope,
                // gl_FrontFacing: the facing of each tessellated triangle (GL 4.6 14.6.1), passed flat.
                polygon_facing: (poly != PullPolygon::Fill && fs_stage.as_ref().is_some_and(|f| f.builtin_inputs.contains("gl_FrontFacing"))).then_some(front_ccw),
                polygon_corners: poly == PullPolygon::Point,
                line_smooth: any_wide && l.line_smooth,
                point_smooth: (tes_quads || pquads) && l.point_smooth,
                polygon_smooth: prim == PullPrim::Triangles && poly == PullPolygon::Fill && l.polygon_smooth,
                fill_rect: prim == PullPrim::Triangles && poly == PullPolygon::Fill && tes_fill_rect,
                line_diamond: any_wide && !l.line_smooth && !tes_ms_cov && !ms_target,
                line_minor: any_wide && native_es && !tes_ms_cov && !ms_target,
                ..PullConfig::default()
            };
            let rec_draw = vertex_side_effects(&tes) || tes_quads || tes_smooth || tes_ms_cov || tes_fill_rect || tes_wide || poly != PullPolygon::Fill;
            let point_list = rec_cfg.output == PullOutput::Points || (!rec_draw && ti.point_mode);
            let out_slots = (if clip_feature && tes.builtin_outputs.contains("gl_ClipDistance") { 2 } else { 0 }) + i64::from(point_list);
            let varyings = match &fs_stage {
                Some(fs) => {
                    let ex = self.varying_extras(&tes, Some(fs), &varyings0, rec_draw.then_some(&rec_cfg), true);
                    self.fit_draw_varyings(&tes, fs, &varyings0, &ex, out_slots, true)
                }
                None => varyings0.clone(),
            };
            let spilled = spilled_varyings(&varyings).is_some();
            let gens: std::collections::HashMap<u32, u64> = [Some(vs_prog), Some(tes_prog), stages.tcs].into_iter().flatten().map(|p| (p, t.program_opt(p).map_or(0, |x| x.link_generation))).collect();
            let gen = |p: u32| gens.get(&p).copied().unwrap_or(0);
            let tcs_key = stages.tcs.map_or("notcs".to_string(), |p| format!("{p}:{}", gen(p)));
            let tes_key = format!("tes|{tcs_key}|{vs_prog}:{}|{pv}|{:?}|{}", gen(vs_prog), varyings.locations.iter().chain(varyings.outputs.iter()).collect::<Vec<_>>(), fit_key(&varyings));
            // A TES with side effects (storage / image writes, atomics) cannot run in the vertex stage: it runs as a
            // compute pass writing vertex records (slack slots moved outside the clip volume) that a body-less
            // vertex module draws. So do spilled varyings (the fragment stage reads the records).
            let tes_wide_lines = tes_wide;
            let tes_fx = vertex_side_effects(&tes) || spilled || tes_quads || tes_smooth || tes_ms_cov || tes_fill_rect || tes_wide_lines || poly != PullPolygon::Fill;
            let mut written: HashSet<u32> = HashSet::new();
            let mut fx: Option<Fx> = None;
            if tes_fx {
                let per_patch = bound_count;
                if per_patch == 0 {
                    return Ok(None);
                }
                let outs = vertex_outputs(&tes, &varyings).map_err(|e| GlError::invalid_operation(format!("{func}: vertex outputs: {e}")))?;
                let stride = vertex_record_stride(outs.iter().map(|o| &o.ty));
                let f4 = GType::Vector(ScalarKind::Float, 4);
                let cd = tes.builtin_outputs.contains("gl_ClipDistance");
                let cu = tes.builtin_outputs.contains("gl_CullDistance");
                let mut w = VERTEX_RECORD_HEADER;
                let mut items = vec![
                    TesCaptureItem { acc: if tes.builtin_outputs.contains("gl_Position") { "gl_Position".into() } else { "vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f)".into() }, ty: f4.clone(), word: 0 },
                    TesCaptureItem { acc: if tes.builtin_outputs.contains("gl_PointSize") { "gl_PointSize".into() } else { "1.0f".into() }, ty: GType::Scalar(ScalarKind::Float), word: 4 },
                    TesCaptureItem {
                        acc: if cd { "vec4<f32>(gl_ClipDistance[0], gl_ClipDistance[1], gl_ClipDistance[2], gl_ClipDistance[3])".into() } else { "vec4<f32>(1.0f)".into() },
                        ty: f4.clone(),
                        word: 5,
                    },
                    TesCaptureItem {
                        acc: if cd { "vec4<f32>(gl_ClipDistance[4], gl_ClipDistance[5], gl_ClipDistance[6], gl_ClipDistance[7])".into() } else { "vec4<f32>(1.0f)".into() },
                        ty: f4.clone(),
                        word: 9,
                    },
                    TesCaptureItem {
                        acc: if cu { "vec4<f32>(gl_CullDistance[0], gl_CullDistance[1], gl_CullDistance[2], gl_CullDistance[3])".into() } else { "vec4<f32>(1.0f)".into() },
                        ty: f4.clone(),
                        word: 13,
                    },
                    TesCaptureItem {
                        acc: if cu { "vec4<f32>(gl_CullDistance[4], gl_CullDistance[5], gl_CullDistance[6], gl_CullDistance[7])".into() } else { "vec4<f32>(1.0f)".into() },
                        ty: f4,
                        word: 17,
                    },
                ];
                for o in &outs {
                    items.push(TesCaptureItem { acc: o.acc.clone(), ty: o.ty.clone(), word: w });
                    w += if let GType::Vector(_, n) = &o.ty { *n } else { 1 };
                }
                let count = total * per_patch;
                // (The records of an earlier group of this draw, when they have this layout.)
                let reuse = td.fx_done.filter(|d| d.2 == stride && d.3 == count);
                let cap_buf = match reuse {
                    Some(d) => d.0,
                    None => self.scratch_storage("tess vertex records", (count * i64::from(stride) * 4) as u64),
                };
                // Side effects: the TES runs once per distinct tessellated point (records expanded per emitted vertex below).
                let (ko, ki) = known.clone().unwrap_or((vec![64.0; 4], vec![64.0; 2]));
                let points_per = if !ti.point_mode && vertex_side_effects(&tes) { tess_point_count_cpu(&ti, &ko, &ki) as i64 } else { 0 };
                let pt_buf = match reuse {
                    Some(d) => d.1,
                    None => (points_per > 0).then(|| self.scratch_storage("tess points", (total * points_per * i64::from(stride) * 4) as u64)),
                };
                self.draw.ts_res = Some(TsResources {
                    params_offset,
                    cache: td.cache_buf,
                    cp: td.cp_buf,
                    patch: td.patch_buf.unwrap_or(td.cache_buf),
                    args: td.args_buf.unwrap_or(td.cache_buf),
                    read_only: true,
                    out: Some(pt_buf.unwrap_or(cap_buf)),
                    pre: None,
                });
                let mut to = tl.tes_options();
                to.capture = Some(TesCapture { items, stride, valid_word: -1, per_patch: if points_per > 0 { points_per as u32 } else { per_patch as u32 }, points: points_per > 0 });
                let cap_mod = self.stage_module(t, tes_prog, ShaderStage::TessEvaluation, ModuleOptions { group: 0, tes: Some(to), ..ModuleOptions::default() }, &format!("tesfx|{tes_key}|{per_patch}|{points_per}"))?;
                let tuoff0 = self.uniform_slot(t, tes_prog, &header)?;
                let cap_b = self.stage_bindings(t, tes_prog, &cap_mod.info, shader_stage::COMPUTE, tuoff0, &mut written, func, None, &gpu::FxHashSet::default())?;
                self.draw.ts_res = None;
                let Some(cap_b) = cap_b else { return Ok(None) };
                let cfg = rec_cfg.clone();
                let align = 256.max(self.adapter.limits().min_uniform_buffer_offset_alignment) as usize;
                let mut bytes = vec![0u8; PULL_UNIFORM_BYTES];
                write_pull_uniform(&mut bytes, 0, &PullUniformParams { first: 0, count, index_offset: 0, base_vertex: 0, base_instance: 0, verts_per_instance: Some(count), total: Some(0), xfb_base: Vec::new(), attrs: Vec::new() })
                    .map_err(|e| GlError::invalid_operation(format!("{func}: {e}")))?;
                let uoff = self.arena_write_or_flush(&bytes, align)?;
                let plan = PullPlan {
                    key: format!("{cfg:?}"),
                    vertex_count: pulled_vertex_count(&cfg, count),
                    cfg,
                    uniform_offset: uoff,
                    slots: Vec::new(),
                    index: None,
                    capture_buffers: None,
                    cache_buffer: Some(cap_buf),
                    indirect_args: None,
                    dispatch_args: None,
                    params: None,
                };
                fx = Some(Fx { count, stride, cap_buf, pt_buf, points_per, per_patch, cap_mod, cap_b, plan, reused: reuse.is_some() });
            }
            let extras = self.varying_extras(&tes, fs_stage.as_deref(), &varyings, fx.as_ref().map(|f| &f.plan.cfg), true);
            let ex_key = extras.key();
            let tes_mod = match &fx {
                Some(f) => {
                    let o = ModuleOptions { group: 0, varyings: Some(varyings.clone()), pull: Some(f.plan.cfg.clone()), extras: Some(extras.clone()), clip_distances_builtin: clip_feature, ..ModuleOptions::default() };
                    self.stage_module(t, tes_prog, ShaderStage::TessEvaluation, o, &format!("tesfxdraw|{tes_key}|{}|{ex_key}", f.plan.key))?
                }
                None => {
                    let o = ModuleOptions { group: 0, varyings: Some(varyings.clone()), extras: Some(extras.clone()), clip_distances_builtin: clip_feature, tes: Some(tl.tes_options()), ..ModuleOptions::default() };
                    self.stage_module(t, tes_prog, ShaderStage::TessEvaluation, o, &format!("{tes_key}|{ex_key}|{clip_feature}"))?
                }
            };
            let mut out_kinds = BTreeMap::new();
            if let Some(l) = &fsl {
                frag_output_kinds(&l.frag_outputs, &mut out_kinds);
            }
            let (mut color_targets, output_cast) = color_targets_of(&color_formats, &out_kinds);
            self.draw.draw_fs_sample_mask = fs_stage.as_ref().is_some_and(|f| f.builtin_outputs.contains("gl_SampleMask"));
            let fs_mod = match (&fs_stage, fs_prog) {
                (Some(fs), Some(fp)) => {
                    let mut fopts = ModuleOptions {
                        group: 1,
                        output_cast: output_cast.clone(),
                        varyings: Some(varyings.clone()),
                        extras: Some(extras.clone()),
                        spill_words: spilled.then(|| vertex_record_spill_words(&varyings)),
                        ..ModuleOptions::default()
                    };
                    let fv_key = self.fragment_variant(t, targets, stages, Some(fs), &mut color_targets, &mut fopts);
                    fopts.color_targets = Some(color_targets.clone());
                    let ct: String = color_targets.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(",");
                    let key = format!("{ct}{}|tes{tes_prog}:{}|{}|{ex_key}|{fv_key}", output_cast.as_ref().map_or(String::new(), |c| format!("{c:?}")), gen(tes_prog), fit_key(&varyings));
                    Some(self.stage_module(t, fp, ShaderStage::Fragment, fopts, &key)?)
                }
                _ => None,
            };
            let tuoff = self.uniform_slot(t, tes_prog, &header)?;
            let fs_offset = match fs_prog {
                Some(fp) => self.uniform_slot(t, fp, &header)?,
                None => 0,
            };
            // GPU-written command: draw only the actual patch instances.
            let mut tes_args = None;
            if let (Some(ic), true) = (&td.ic, fx.is_some() || td.args_buf.is_none()) {
                let a = self.scratch_args(16, "tes draw args");
                tes_args = Some(a);
                let per_patch_v = match &fx {
                    // A GPU-written indirect count can be zero.  Keep the
                    // empty draw on the no-work path instead of dividing by
                    // zero while preparing its argument patch.
                    Some(f) => if total > 0 { f.plan.vertex_count / total } else { 0 },
                    None => tess_vertex_count_cpu(&ti, &td.def_outer.map(f64::from), &td.def_inner.map(f64::from)) as i64,
                };
                let pt = format!("(n / {pv}u * inst)");
                let writes = if fx.is_some() {
                    vec![
                        PatchWrite { dst: 1, word: 0, expr: format!("{pt} * {per_patch_v}u") },
                        PatchWrite { dst: 1, word: 1, expr: "1u".into() },
                        PatchWrite { dst: 1, word: 2, expr: "0u".into() },
                        PatchWrite { dst: 1, word: 3, expr: "0u".into() },
                    ]
                } else {
                    vec![
                        PatchWrite { dst: 1, word: 0, expr: format!("{per_patch_v}u") },
                        PatchWrite { dst: 1, word: 1, expr: pt },
                        PatchWrite { dst: 1, word: 2, expr: "0u".into() },
                        PatchWrite { dst: 1, word: 3, expr: "0u".into() },
                    ]
                };
                self.queue_indirect_patch(ic, writes, vec![a]);
            }
            // Bindings of the draw: the evaluation stage (vertex), the fragment stage.
            if fx.is_none() {
                self.draw.ts_res = Some(TsResources {
                    params_offset,
                    cache: td.cache_buf,
                    cp: td.cp_buf,
                    patch: td.patch_buf.unwrap_or(td.cache_buf),
                    args: td.args_buf.unwrap_or(td.cache_buf),
                    read_only: true,
                    out: None,
                    pre: None,
                });
            }
            let vb = self.stage_bindings(t, tes_prog, &tes_mod.info, shader_stage::VERTEX, tuoff, &mut written, func, fx.as_ref().map(|f| &f.plan), &attached)?;
            self.draw.ts_res = None;
            let Some(vb) = vb else { return Ok(None) };
            self.draw.spill_source = if spilled { fx.as_ref().and_then(|f| f.plan.cache_buffer) } else { None };
            let fbnd = match (&fs_mod, fs_prog) {
                (Some(m), Some(fp)) => self.stage_bindings(t, fp, &m.info, shader_stage::FRAGMENT, fs_offset, &mut written, func, None, &attached)?,
                _ => None,
            };
            self.draw.spill_source = None;
            if fs_mod.is_some() && fbnd.is_none() {
                return Ok(None);
            }
            td.written.extend(written);
            Ok(Some(Prep { fx, tes_mod, fs_mod, vb, fbnd, color_targets, tes_args, params_offset }))
        })();
        self.draw.share_locked = false;
        self.draw.ts_res = None;
        let Some(prep) = prep? else { return Ok(()) };
        // The capture pass of the evaluation shader and the expansion of its point records.
        if let Some(f) = prep.fx.as_ref().filter(|f| !f.reused) {
            td.fx_done = Some((f.cap_buf, f.pt_buf, f.stride, f.count));
            let d = Dispatch::Threads(if f.points_per > 0 { total * f.points_per } else { f.count }.max(1) as u64);
            self.run_stage_compute(&f.cap_mod, &f.cap_b, "tf", "tesfx", d);
            if let Some(pt) = f.pt_buf {
                let p_stride = td.patch_stride;
                let key = format!("tessexpand|{ti:?}|{p_stride:?}|{}|{}|{}", f.stride, f.points_per, f.per_patch);
                let arena = self.stream.arena_buffer();
                let mut b = vec![RawBinding::uniform(0, arena).range(prep.params_offset, TESS_PARAMS_BYTES as u64), RawBinding::ro(1, pt), RawBinding::rw(2, f.cap_buf)];
                if let (Some(_), Some(pb)) = (p_stride, td.patch_buf) {
                    b.push(RawBinding::ro(3, pb));
                }
                let (stride, pp, per) = (f.stride, f.points_per as u32, f.per_patch as u32);
                self.run_raw_compute(&key, "tess expand", || tess_expand_module(&ti, p_stride, stride, pp, per, -1), &b, Dispatch::Threads(f.count.max(1) as u64));
            }
        }
        let w = td.written.clone();
        self.mark_gpu_written(&w);
        if self.state.enabled(GL_RASTERIZER_DISCARD) == Some(true) {
            return Ok(());
        }
        // The draw.
        if !self.begin_pass(targets, None) {
            return Ok(());
        }
        let fbnd = prep.fbnd.clone().unwrap_or_default();
        let vs_lkey = format!("v:{}", prep.vb.layout_key);
        let vs_bgl = self.bind_group_layout(prep.vb.entries.clone(), &vs_lkey);
        let fs_lkey = format!("f:{}", fbnd.layout_key);
        let fs_bgl = self.bind_group_layout(fbnd.entries.clone(), &fs_lkey);
        let pl_key = format!("{}#{}", prep.vb.layout_key, fbnd.layout_key);
        let pl = self.pipeline_layout_of(&[vs_bgl.clone(), fs_bgl.clone()], &pl_key);
        let topology = match &prep.fx {
            Some(f) => match pull_topology(&f.plan.cfg) {
                PullTopology::TriangleList => PrimitiveTopology::TriangleList,
                PullTopology::LineList => PrimitiveTopology::LineList,
                PullTopology::PointList => PrimitiveTopology::PointList,
            },
            None if ti.point_mode => PrimitiveTopology::PointList,
            None if ti.domain == gl_shader::translator::stage_types::TessDomain::Isolines => PrimitiveTopology::LineList,
            None => PrimitiveTopology::TriangleList,
        };
        let pipeline = self.render_pipeline(&pl, &pl_key, &prep.tes_mod.module, prep.fs_mod.as_ref().map(|m| &m.module), &[], topology, None, targets, &prep.color_targets, topology == PrimitiveTopology::TriangleList);
        let vs_group = self.bind_group(&vs_bgl, &vs_lkey, prep.vb.resources.clone(), &prep.vb.res_key);
        let fs_group = self.bind_group(&fs_bgl, &fs_lkey, fbnd.resources.clone(), &fbnd.res_key);
        let draw = if let Some(a) = prep.tes_args {
            Some(PassDraw::Indirect(a))
        } else if let Some(f) = &prep.fx {
            Some(PassDraw::Draw { count: f.plan.vertex_count as u32, instances: 1 })
        } else if let Some(a) = td.args_buf {
            Some(PassDraw::Indirect(a))
        } else {
            let count = tess_vertex_count_cpu(&ti, &td.def_outer.map(f64::from), &td.def_inner.map(f64::from));
            (count > 0).then_some(PassDraw::Draw { count: count as u32, instances: total as u32 })
        };
        if let Some(d) = draw {
            self.record_stage_draw(targets, pipeline.id(), [(vs_group, prep.vb.dynamic_offsets.clone()), (fs_group, fbnd.dynamic_offsets.clone())], None, d);
        }
        let w = td.written.clone();
        self.mark_gpu_written(&w);
        Ok(())
    }
}
