//! Rasterizing the output of an emulated geometry shader: the passthrough draw of the output records (`renderOnce`
//! of `src/gl/draw/geometry.ts`), the per layer / viewport loop around it, and the draw by vertex pulling of
//! smoothed / stippled output (`drawGsRecords`).

use std::collections::{BTreeMap, BTreeSet, HashSet};

use gl_shader::linker::geometry::{gs_passthrough_module, gs_record_layout, spill_words_for, vertex_record_spill_words, GsPassthroughOptions};
use gl_shader::linker::vertex::{gs_record_rejected, vertex_outputs};
use gl_shader::linker::{fit_key, spilled_varyings, ModuleOptions, VaryingAssignment, DRAW_HEADER_BYTES};
use gl_shader::pulling::{pull_topology, pulled_vertex_count, write_pull_uniform, FaceFilter, PullConfig, PullIndex, PullOutput, PullPolygon, PullPrim, PullUniformParams, PULL_UNIFORM_BYTES};
use gl_shader::translator::stage_types::{GeometryInfo, GsOutput};
use gl_shader::translator::ShaderStage;
use gpu::{
    buffer_usage, shader_stage, BindGroupDesc, BindGroupEntry, BindGroupLayoutEntry, BindingResource, BindingType, BufferBindingType, BufferId, IndexFormat, PrimitiveTopology,
    Resource, TextureId,
};

use super::emu_util::{Dispatch, PassDraw, RawBinding};
use super::geometry::{prim_fn, RecInfo};
use super::types::{ActiveStages, DrawOpts, IndCtx, PatchWrite, PullPlan};
use super::util::{color_targets_of, frag_output_kinds};
use crate::enums::*;
use crate::framebuffers::DrawTargets;
use crate::{Context, GlError, GlResult};

/// What the geometry shader pass produced (the arguments of `renderOnce`).
pub(super) struct GsDraw<'a> {
    pub func: &'a str,
    pub opts: &'a DrawOpts,
    pub stages: &'a ActiveStages,
    pub gi: &'a GeometryInfo,
    pub rec: &'a RecInfo,
    pub m: gl_shader::linker::GsDrawMode,
    pub total: i64,
    pub ipi: i64,
    pub out_buf: BufferId,
    pub idx_buf: BufferId,
    pub gs_draw_args: Option<BufferId>,
    pub ic: Option<&'a IndCtx>,
    pub guoff: u64,
    pub written: &'a HashSet<u32>,
    pub gs_prog: u32,
    pub index_format: IndexFormat,
}

/// The smoothed / stippled draw by vertex pulling from gathered records.
struct Smooth {
    cfg: PullConfig,
    gather_map: Vec<i64>,
    vmod: crate::programs::stage_module::StageModuleRef,
    vb: super::bindings::StageBindings,
    plan: PullPlan,
    rec_buf: BufferId,
    args: Option<BufferId>,
}

/// Everything built under the share lock for one render of the output records.
struct Prep {
    per: u32,
    point_quads: bool,
    gs_cull: bool,
    spilled: bool,
    pt: Option<(String, String)>,
    fs_mod: Option<crate::programs::stage_module::StageModuleRef>,
    fbnd: Option<super::bindings::StageBindings>,
    color_targets: BTreeSet<i64>,
    smooth: Option<Smooth>,
    guoff: u64,
    written: HashSet<u32>,
}

impl Context {
    /// The textures attached to `targets` (feedback loop detection of the bindings).
    pub(super) fn attached_textures(t: &DrawTargets) -> gpu::FxHashSet<TextureId> {
        let mut a: gpu::FxHashSet<TextureId> = t.colors.iter().flatten().map(|c| c.texture).collect();
        if let Some(d) = &t.depth {
            a.insert(d.texture);
        }
        a.extend(t.proxies.iter().map(|p| p.real));
        a
    }

    /// Draws the generated primitives, once per layer / viewport for gl_Layer / gl_ViewportIndex (TS: the end of
    /// `drawGeometryStages`).
    pub(super) fn gs_render_layers(&mut self, gd: &GsDraw, targets: &DrawTargets, has_layer: bool, multi_vp: bool) -> GlResult<()> {
        let layered = if has_layer { super::layered::layered_layer_count(self, self.framebuffers.draw, false) } else { 0 };
        if layered == 0 && !multi_vp {
            return self.gs_render_once(gd, targets);
        }
        let saved = (self.state.viewport, self.state.scissor, self.state.vp.depth_range, self.state.enabled(GL_SCISSOR_TEST) == Some(true), self.state.vp.scissor_viewport);
        let mut result = Ok(());
        'outer: for l in 0..layered.max(1) {
            for v in 0..(if multi_vp { 16usize } else { 1 }) {
                self.draw.layer_override = (layered > 0).then_some(l);
                self.draw.gs_filter = Some(super::GsFilter { layer: if layered > 0 { l as i32 } else { -1 }, viewport: if multi_vp { v as i32 } else { -1 } });
                if multi_vp {
                    self.state.vp.scissor_viewport = Some(v);
                    self.select_viewport(v);
                }
                // (With the stand-ins of differently sized attachments, like TS `fbTargets(drawFramebuffer)`.)
                if let Ok(t) = self.draw_render_targets() {
                    if let Err(e) = self.gs_render_once(gd, &t) {
                        result = Err(e);
                        break 'outer;
                    }
                }
            }
        }
        self.draw.layer_override = None;
        self.draw.gs_filter = None;
        self.state.vp.scissor_viewport = None;
        self.state.viewport = saved.0;
        self.state.scissor = saved.1;
        self.state.vp.depth_range = saved.2;
        self.state.set_cap(GL_SCISSOR_TEST, saved.3);
        self.state.vp.scissor_viewport = saved.4;
        result
    }

    /// One render of the output records: emitted triangles in groups of faces of one polygon mode (`polygon_groups`: polygon
    /// modes, culling, polygon offset of the triangles a geometry shader emits, GL 4.6 14.6), the records drawn once per
    /// group; points and lines are rasterized as they are (no polygon mode or culling applies to them).
    fn gs_render_once(&mut self, gd: &GsDraw, targets: &DrawTargets) -> GlResult<()> {
        if gd.gi.output == GsOutput::TriangleStrip {
            // (Both faces filled: the plain draw.)
            if let Some(groups) = self.output_polygon_groups() {
                for g in groups {
                    self.with_polygon_group(g, |c| c.gs_render_mode(gd, targets))?;
                }
                return Ok(());
            }
        }
        self.gs_render_mode(gd, targets)
    }

    #[allow(clippy::too_many_lines)]
    fn gs_render_mode(&mut self, gd: &GsDraw, targets: &DrawTargets) -> GlResult<()> {
        let (func, opts, stages, gi, rec) = (gd.func, gd.opts, gd.stages, gd.gi, gd.rec);
        let gs_prog = gd.gs_prog;
        let fs_prog = stages.fs;
        let total = gd.total;
        let ipi = gd.ipi;
        let per: u32 = match gi.output {
            GsOutput::TriangleStrip => 3,
            GsOutput::LineStrip => 2,
            _ => 1,
        };
        let point_quads = self.gs_point_quads(gi, rec, fs_prog);
        let mut header = self.make_header(opts.base_vertex, opts.base_instance, opts.draw_id, targets.samples, Some(targets));
        // gl_DepthRange is the depth range of viewport 0 (GLSL 4.60 section 7.4); the vertex stage transforms with the
        // selected viewport's.
        let mut fs_header = header;
        if self.draw.gs_filter.is_some_and(|f| f.viewport >= 0) {
            fs_header[4] = self.state.vp.depth_ranges[0][0].to_bits() as i32;
            fs_header[5] = self.state.vp.depth_ranges[0][1].to_bits() as i32;
        }
        let _ = &mut header;
        if let Some(fp) = fs_prog {
            self.sync_sampled_buffer_textures(&[fp]);
        }
        let lr = self.draw.legacy_raster.clone();
        let line_width = self.state.raster.line_width;
        let ms_target = self.state.enabled(GL_MULTISAMPLE) == Some(true) && (self.draw.ms_sample.is_some() || targets.samples > 1);
        let fill_rect_draw = self.draw.fill_rect_draw;
        let clip_feature = self.adapter.features().has(gpu::Feature::ClipDistances);
        let native_es = self.is_es();
        // Polygon mode LINE / POINT of the emitted triangles (`with_polygon_group` set the group's mode, face filter and
        // compatibility rasterization): drawn as their edges / corners from the gathered records.
        let poly = if gi.output == GsOutput::TriangleStrip {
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
        let point_size = self.state.raster.point_size;
        let pps = self.program_point_size_enabled();
        let attached = Self::attached_textures(targets);
        let color_formats: Vec<_> = targets.colors.iter().map(|c| c.map(|c| c.format)).collect();
        // The rows of the passthrough draw: the arena slot of the draw header etc. come from the lock below.
        let share = self.share_ref();
        self.draw.share_locked = true;
        let prep = (|| -> GlResult<Option<Prep>> {
            let mut guard = share.lock();
            let t: &mut crate::share::ShareTables = &mut guard;
            let (gsl, fsl) = self.stage_pair(t, gs_prog, fs_prog).ok_or_else(|| GlError::invalid_operation(format!("{func}: the program is not linked")))?;
            let gst = gsl.stages.get(&ShaderStage::Geometry).cloned().ok_or_else(|| GlError::invalid_operation(format!("{func}: no geometry stage")))?;
            let fs_stage = fsl.as_ref().and_then(|l| l.stages.get(&ShaderStage::Fragment).cloned());
            let record = gs_record_layout(&gst);
            let varyings0: std::rc::Rc<VaryingAssignment> = match &fs_stage {
                Some(_) => self.base_varyings(gs_prog, fs_prog, &gsl, &gst, fs_stage.as_deref())?,
                None => Default::default(),
            };
            // Smoothing / line stipple of the emitted primitives (legacyRaster): drawn by vertex pulling from vertex
            // records gathered from the output records.
            let mut smooth_cfg: Option<PullConfig> = None;
            // Emulated multisampling with gl_SampleMaskIn of whole-pixel fragments: the emitted primitives are drawn
            // as polygons whose coverage of every sample the fragment shader tests (extras.coverage).
            let ms_cov = super::ms_emulation::ms_coverage_needed(self, fs_stage.as_deref());
            // NV_fill_rectangle: emitted triangles drawn as their bounding rectangles.
            let fill_rect = gi.output == GsOutput::TriangleStrip && fill_rect_draw && !lr.as_ref().is_some_and(|l| l.polygon_smooth);
            // Wide lines: drawn as parallelograms like those of plain draws.
            let wide = gi.output == GsOutput::LineStrip && line_width > 1.0;
            if lr.is_some() || ms_cov || fill_rect || wide || poly != PullPolygon::Fill {
                let prim = match gi.output {
                    GsOutput::TriangleStrip => PullPrim::Triangles,
                    GsOutput::LineStrip => PullPrim::Lines,
                    _ => PullPrim::Points,
                };
                let l = lr.clone().unwrap_or_default();
                let smooth = lr.is_some()
                    && match prim {
                        PullPrim::Triangles => l.polygon_smooth,
                        PullPrim::Lines => l.line_coord,
                        _ => l.point_smooth,
                    };
                let base = PullConfig { attribs: Vec::new(), slots: 0, index: PullIndex::None, prim, polygon: PullPolygon::Fill, provoking_last: false, cache: true, cull: record.cull_word >= 0, ..PullConfig::default() };
                if poly != PullPolygon::Fill {
                    // The triangles' edges as lines (wide, stippled, smoothed, of the ES diamond rule like plain lines) or their
                    // corners as points (quads for sizes, gl_PointCoord, smoothing), each triangle tested for its facing first
                    // (culling before the polygon mode); the provoking vertex is the first of each record triangle.
                    let line = poly == PullPolygon::Line;
                    let pwide = line && (line_width > 1.0 || l.line_coord || ms_cov || (native_es && !ms_target));
                    let fs_point = fs_stage.as_ref().is_some_and(|f| f.builtin_inputs.contains("gl_PointCoord") || self.point_coord_replace(f) != 0);
                    let pquads = !line && (point_size != 1.0 || (pps && gst.builtin_outputs.contains("gl_PointSize")) || fs_point || l.point_smooth || ms_cov);
                    smooth_cfg = Some(PullConfig {
                        polygon: poly,
                        output: if line {
                            if pwide {
                                PullOutput::WideLines
                            } else {
                                PullOutput::Lines
                            }
                        } else if pquads {
                            PullOutput::PointQuads
                        } else {
                            PullOutput::Points
                        },
                        face_filter: l.face_filter.map(|f| FaceFilter { ccw: front_ccw, ..f }),
                        polygon_slope: poly_slope,
                        // gl_FrontFacing: the facing of each emitted triangle (GL 4.6 14.6.1), passed flat.
                        polygon_facing: fs_stage.as_ref().is_some_and(|f| f.builtin_inputs.contains("gl_FrontFacing")).then_some(front_ccw),
                        polygon_corners: !line,
                        line_smooth: pwide && l.line_smooth,
                        line_diamond: pwide && !l.line_smooth && !ms_cov && !ms_target,
                        line_minor: pwide && native_es && !ms_cov && !ms_target,
                        point_smooth: pquads && l.point_smooth,
                        ..base
                    });
                } else if wide && !smooth && !ms_cov {
                    smooth_cfg = Some(PullConfig { output: PullOutput::WideLines, line_diamond: !ms_target, line_minor: native_es && !ms_target, ..base });
                } else if smooth || ms_cov || fill_rect {
                    smooth_cfg = Some(PullConfig {
                        output: match prim {
                            PullPrim::Triangles => PullOutput::Triangles,
                            PullPrim::Lines => PullOutput::WideLines,
                            _ => PullOutput::PointQuads,
                        },
                        polygon_smooth: smooth && prim == PullPrim::Triangles,
                        fill_rect,
                        line_smooth: smooth && prim == PullPrim::Lines && l.line_smooth,
                        point_smooth: smooth && prim == PullPrim::Points && l.point_smooth,
                        ..base
                    });
                }
            }
            let fallback = point_quads.then(|| PullConfig { output: PullOutput::PointQuads, ..PullConfig::default() });
            let mut extras = self.varying_extras(&gst, fs_stage.as_deref(), &varyings0, smooth_cfg.as_ref().or(fallback.as_ref()), true);
            // Varyings beyond the inter-stage variables: packed, then spilled (the fragment stage reads the output
            // records).
            let mut varyings = varyings0.clone();
            if let Some(fs) = &fs_stage {
                // (A point list takes a slot: the emitted points, or the corners of emitted triangles in polygon mode POINT.)
                let points = match &smooth_cfg {
                    Some(c) => c.output == PullOutput::Points,
                    None => gi.output == GsOutput::Points && !point_quads,
                };
                let out_slots = (if clip_feature && record.clip_word >= 0 { 2 } else { 0 }) + i64::from(points);
                varyings = self.fit_draw_varyings(&gst, fs, &varyings0, &extras, out_slots, true);
                if fit_key(&varyings) != fit_key(&varyings0) {
                    extras = self.varying_extras(&gst, Some(fs), &varyings, smooth_cfg.as_ref().or(fallback.as_ref()), true);
                }
            }
            let spilled = spilled_varyings(&varyings).is_some();
            // Vertex record words of the smoothed draw, gathered from the output record words (-1: a default value).
            let mut gather: Option<Vec<i64>> = None;
            if smooth_cfg.is_some() {
                let outs = vertex_outputs(&gst, &varyings).ok();
                let mut map: Vec<i64> = vec![0, 1, 2, 3, record.psize_word];
                for k in 0..8 {
                    map.push(if record.clip_word >= 0 { record.clip_word + k } else { -1 });
                }
                for k in 0..8 {
                    map.push(if record.cull_word >= 0 { record.cull_word + k } else { -1 });
                }
                let mut ok = outs.is_some();
                let leaf_word = |name: &str, leaf: usize| record.leaves.iter().find(|l| l.name == name && l.leaf == leaf as i64).map(|l| l.word);
                if varyings.packed.is_some() && outs.is_some() {
                    // Packed varyings: each vec4 location gathers the record words of the output components placed
                    // in it; the gathered records have the vertex record layout, so spilled locations are read from
                    // them (recSpill).
                    for w in spill_words_for(&varyings, &gst.outputs, &leaf_word) {
                        map.extend(w);
                    }
                } else {
                    // Each vertex output field (one interface slot of an output the fragment stage reads, in the order of
                    // `vertex_outputs`) gathers the record words of its components: a slot of double leaves (uvec2 bit
                    // pairs, two of them in a uvec4) takes the words of each leaf (`slot_words`), as the packed case does.
                    let missing = std::cell::Cell::new(false);
                    for o in &gst.outputs {
                        let o = o.borrow();
                        if !varyings.outputs.contains_key(&o.name) {
                            continue;
                        }
                        let leaves = gl_shader::linker::io::io_leaves(&o.ty, &o.accessor);
                        let word = |i: usize| {
                            leaf_word(o.name.as_str(), i).unwrap_or_else(|| {
                                missing.set(true);
                                -1
                            })
                        };
                        for w in gl_shader::linker::geometry::slot_words(&leaves, &word) {
                            map.extend(w);
                        }
                    }
                    // (The fields of `vertex_outputs`, word for word: a mismatch would shift every later field.)
                    let fields: i64 = outs.iter().flatten().map(|o| match &o.ty {
                        gl_shader::types::GType::Vector(_, n) => *n as i64,
                        _ => 1,
                    }).sum();
                    if missing.get() || map.len() as i64 != 21 + fields {
                        ok = false;
                    }
                }
                if ok {
                    gather = Some(map);
                } else {
                    smooth_cfg = None;
                    extras = self.varying_extras(&gst, fs_stage.as_deref(), &varyings, fallback.as_ref(), true);
                }
            }
            let gs_cull = record.cull_word >= 0 || point_quads || spilled || (!point_quads && per == 2);
            // The passthrough module (the index list is read as storage by culling, point quads and lines).
            let pt = if smooth_cfg.is_some() && gather.is_some() {
                None
            } else {
                let gen = t.program_opt(gs_prog).map_or(0, |p| p.link_generation);
                let key = format!(
                    "{gs_prog}:{gen}|{:?}|{}|{extras:?}|{clip_feature}|{point_quads}",
                    varyings.locations.iter().chain(varyings.outputs.iter()).collect::<Vec<_>>(),
                    fit_key(&varyings)
                );
                let wgsl = gs_passthrough_module(&gst, &record, &varyings, &extras, &GsPassthroughOptions { clip_distances: clip_feature, per: i64::from(per), point_quads })
                    .map_err(|e| GlError::invalid_operation(format!("{func}: geometry passthrough: {e}")))?;
                Some((key, wgsl))
            };
            // The fragment stage.
            let mut out_kinds = BTreeMap::new();
            if let Some(l) = &fsl {
                frag_output_kinds(&l.frag_outputs, &mut out_kinds);
            }
            let (mut color_targets, output_cast) = color_targets_of(&color_formats, &out_kinds);
            self.draw.draw_fs_sample_mask = fs_stage.as_ref().is_some_and(|f| f.builtin_outputs.contains("gl_SampleMask"));
            // Spilled varyings read from the GS output records, or (smoothed draw) from the gathered vertex records.
            let rec_spill = spilled && smooth_cfg.is_some() && gather.is_some();
            let spill_words = if !spilled {
                None
            } else if rec_spill {
                Some(vertex_record_spill_words(&varyings))
            } else {
                Some(spill_words_for(&varyings, &gst.outputs, &|name, leaf| record.leaves.iter().find(|l| l.name == name && l.leaf == leaf as i64).map(|l| l.word)))
            };
            let gen = t.program_opt(gs_prog).map_or(0, |p| p.link_generation);
            let fs_mod = match (&fs_stage, fs_prog) {
                (Some(fs), Some(fp)) => {
                    let mut fopts = ModuleOptions {
                        group: 1,
                        output_cast: output_cast.clone(),
                        varyings: Some(varyings.clone()),
                        extras: Some(extras.clone()),
                        spill_words,
                        ..ModuleOptions::default()
                    };
                    let fv_key = self.fragment_variant(t, targets, stages, Some(fs), &mut color_targets, &mut fopts);
                    fopts.color_targets = Some(color_targets.clone());
                    let ct: String = color_targets.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(",");
                    let key = format!(
                        "{ct}{}|gs{gs_prog}:{gen}|{}|{extras:?}|{fv_key}{}",
                        output_cast.as_ref().map_or(String::new(), |c| format!("{c:?}")),
                        fit_key(&varyings),
                        if rec_spill { "|recspill" } else { "" }
                    );
                    Some(self.stage_module(t, fp, ShaderStage::Fragment, fopts, &key)?)
                }
                _ => None,
            };
            let guoff = self.uniform_slot(t, gs_prog, &header)?;
            let fs_offset = match fs_prog {
                Some(fp) => self.uniform_slot(t, fp, &fs_header)?,
                None => 0,
            };
            let mut written: HashSet<u32> = HashSet::new();
            // Smoothed draw: vertex pulling from gathered records.
            let mut smooth: Option<Smooth> = None;
            if let (Some(cfg), Some(map)) = (&smooth_cfg, &gather) {
                let count = total * ipi;
                let rec_buf = self.scratch_storage("gs vertex records", (count * map.len() as i64 * 4) as u64);
                let align = 256.max(self.adapter.limits().min_uniform_buffer_offset_alignment) as usize;
                let mut bytes = vec![0u8; PULL_UNIFORM_BYTES];
                write_pull_uniform(
                    &mut bytes,
                    0,
                    &PullUniformParams { first: 0, count, index_offset: 0, base_vertex: 0, base_instance: 0, verts_per_instance: Some(count), total: Some(0), xfb_base: Vec::new(), attrs: Vec::new() },
                )
                .map_err(|e| GlError::invalid_operation(format!("{func}: {e}")))?;
                let uoff = self.arena_write_or_flush(&bytes, align)?;
                let vc = pulled_vertex_count(cfg, count);
                let plan = PullPlan {
                    cfg: cfg.clone(),
                    key: format!("{cfg:?}"),
                    vertex_count: vc,
                    uniform_offset: uoff,
                    slots: Vec::new(),
                    index: None,
                    capture_buffers: None,
                    cache_buffer: Some(rec_buf),
                    indirect_args: None,
                    dispatch_args: None,
                    params: None,
                };
                let mut args = None;
                if let (Some(ic), true) = (gd.ic, true) {
                    let a = self.scratch_args(16, "gs smooth draw args");
                    args = Some(a);
                    let args_expr = format!("({}(n) * {}u * inst * {}u)", prim_fn(gd.m), gi.invocations, ipi);
                    let mul = vc / count.max(1);
                    self.queue_indirect_patch(
                        ic,
                        vec![
                            PatchWrite { dst: 1, word: 0, expr: format!("{args_expr} * {mul}u") },
                            PatchWrite { dst: 1, word: 1, expr: "1u".into() },
                            PatchWrite { dst: 1, word: 2, expr: "0u".into() },
                            PatchWrite { dst: 1, word: 3, expr: "0u".into() },
                        ],
                        vec![a],
                    );
                }
                let vopts = ModuleOptions { group: 0, varyings: Some(varyings.clone()), pull: Some(cfg.clone()), extras: Some(extras.clone()), clip_distances_builtin: clip_feature, ..ModuleOptions::default() };
                let vkey = format!(
                    "gsrec|{}|{:?}|{}|{extras:?}|{clip_feature}",
                    plan.key,
                    varyings.locations.iter().chain(varyings.outputs.iter()).collect::<Vec<_>>(),
                    fit_key(&varyings)
                );
                let vmod = self.stage_module(t, gs_prog, ShaderStage::Geometry, vopts, &vkey)?;
                let Some(vb) = self.stage_bindings(t, gs_prog, &vmod.info, shader_stage::VERTEX, guoff, &mut written, func, Some(&plan), &attached)? else {
                    return Ok(None);
                };
                smooth = Some(Smooth { cfg: cfg.clone(), gather_map: map.clone(), vmod, vb, plan, rec_buf, args });
            }
            self.draw.spill_source = if !spilled { None } else if let Some(s) = &smooth { Some(s.rec_buf) } else { Some(gd.out_buf) };
            let fbnd = match (&fs_mod, fs_prog) {
                (Some(m), Some(fp)) => self.stage_bindings(t, fp, &m.info, shader_stage::FRAGMENT, fs_offset, &mut written, func, None, &attached)?,
                _ => None,
            };
            self.draw.spill_source = None;
            if fs_mod.is_some() && fbnd.is_none() {
                return Ok(None);
            }
            Ok(Some(Prep { per, point_quads, gs_cull, spilled, pt, fs_mod, fbnd, color_targets, smooth, guoff, written }))
        })();
        self.draw.share_locked = false;
        let Some(prep) = prep? else { return Ok(()) };
        let _ = (prep.spilled, &prep.fs_mod, prep.guoff);
        if let Some(sm) = &prep.smooth {
            return self.gs_records_draw(gd, targets, &prep, sm);
        }
        // The passthrough draw of the output records.
        let Some((pt_key, pt_wgsl)) = &prep.pt else { return Ok(()) };
        let pt_mod = match self.draw.passthrough_modules.get(pt_key) {
            Some(m) => m.clone(),
            None => {
                let m = self.draw.cache.shader_module(&self.adapter, &gpu::ShaderModuleDesc { label: "gs passthrough".into(), wgsl: pt_wgsl.clone() });
                self.draw.passthrough_modules.insert(pt_key.clone(), m.clone());
                m
            }
        };
        if !self.begin_pass(targets, None) {
            return Ok(());
        }
        let fbnd = prep.fbnd.clone().unwrap_or_default();
        // With cull distances the passthrough reads the index buffer itself (non-indexed draw).
        let mut v_entries = vec![
            BindGroupLayoutEntry { binding: 0, visibility: shader_stage::VERTEX, ty: BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: 0 } },
            BindGroupLayoutEntry { binding: 1, visibility: shader_stage::VERTEX, ty: BindingType::Buffer { ty: BufferBindingType::ReadOnlyStorage, has_dynamic_offset: false, min_binding_size: 0 } },
        ];
        if prep.gs_cull {
            v_entries.push(BindGroupLayoutEntry { binding: 2, visibility: shader_stage::VERTEX, ty: BindingType::Buffer { ty: BufferBindingType::ReadOnlyStorage, has_dynamic_offset: false, min_binding_size: 0 } });
        }
        let vkey = if prep.gs_cull { "v:gsptc" } else { "v:gspt" };
        let vs_bgl = self.bind_group_layout(v_entries, vkey);
        let fs_lkey = format!("f:{}", fbnd.layout_key);
        let fs_bgl = self.bind_group_layout(fbnd.entries.clone(), &fs_lkey);
        let pl_key = format!("{}#{}", if prep.gs_cull { "gsptc" } else { "gspt" }, fbnd.layout_key);
        let pl = self.pipeline_layout_of(&[vs_bgl.clone(), fs_bgl.clone()], &pl_key);
        let topology = if gi.output == GsOutput::TriangleStrip || prep.point_quads {
            PrimitiveTopology::TriangleList
        } else if gi.output == GsOutput::LineStrip {
            PrimitiveTopology::LineList
        } else {
            PrimitiveTopology::PointList
        };
        let pipeline = self.render_pipeline(&pl, &pl_key, &pt_mod, prep.fs_mod.as_ref().map(|m| &m.module), &[], topology, None, targets, &prep.color_targets, gi.output == GsOutput::TriangleStrip);
        let arena = self.stream.arena_buffer();
        let mut entries = vec![
            BindGroupEntry { binding: 0, resource: BindingResource::Buffer { buffer: arena, offset: 0, size: Some(DRAW_HEADER_BYTES as u64) } },
            BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer: gd.out_buf, offset: 0, size: None } },
        ];
        if prep.gs_cull {
            entries.push(BindGroupEntry { binding: 2, resource: BindingResource::Buffer { buffer: gd.idx_buf, offset: 0, size: None } });
        }
        let vgroup = self.adapter.create_bind_group(&BindGroupDesc { layout: vs_bgl.id(), entries });
        let fs_group = self.bind_group(&fs_bgl, &fs_lkey, fbnd.resources.clone(), &fbnd.res_key);
        let (draw, index) = if prep.gs_cull {
            match gd.gs_draw_args {
                Some(a) => (PassDraw::Indirect(a), None),
                None => (PassDraw::Draw { count: (total * ipi * if prep.point_quads { 6 } else { 1 }) as u32, instances: 1 }, None),
            }
        } else {
            match gd.gs_draw_args {
                Some(a) => (PassDraw::IndexedIndirect(a), Some((gd.idx_buf, IndexFormat::Uint32))),
                None => (PassDraw::DrawIndexed { count: (total * ipi) as u32, instances: 1 }, Some((gd.idx_buf, IndexFormat::Uint32))),
            }
        };
        let guoff = prep.guoff as u32;
        self.record_stage_draw(targets, pipeline.id(), [(vgroup, vec![guoff]), (fs_group, fbnd.dynamic_offsets.clone())], index, draw);
        self.stream.release_after_submit(Resource::BindGroup(vgroup));
        self.mark_gpu_written(&prep.written);
        self.mark_gpu_written(gd.written);
        let _ = buffer_usage::STORAGE;
        Ok(())
    }

    /// Geometry shader output drawn by vertex pulling (smoothing / stipple of the emitted primitives): a compute pass
    /// gathers the output records of the index list into vertex records (VERTEX_RECORD_HEADER layout), drawn like the
    /// records of a vertex shader with side effects (TS `drawGsRecords`).
    fn gs_records_draw(&mut self, gd: &GsDraw, targets: &DrawTargets, prep: &Prep, sm: &Smooth) -> GlResult<()> {
        let s = sm.gather_map.len() as i64;
        let count = gd.total * gd.ipi;
        let rec = gd.rec;
        // Layered / multi-viewport rendering (gsFilter): vertices of another layer / viewport are moved outside the
        // clip volume.
        let (lw, vw) = (rec.layer_word, rec.viewport_word);
        // Triangles drawn as edges / corners: the unused slots of the index list name the dead record (NaN position), moved
        // behind the eye (w = -1) so that no edge or corner of them is drawn.
        let dead = sm.cfg.polygon != PullPolygon::Fill;
        let gkey = format!("gsgather|{}|{}|{lw}|{vw}|{dead}", rec.stride, sm.gather_map.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
        let dead_fix = if dead {
            format!("if ((src[s + 3u] & 0x7fffffffu) > 0x7f800000u) {{ dst[i * {s}u] = 0u; dst[i * {s}u + 1u] = 0u; dst[i * {s}u + 2u] = 0u; dst[i * {s}u + 3u] = 0xbf800000u; }}")
        } else {
            String::new()
        };
        let map = sm.gather_map.iter().map(|x| format!("{x}i")).collect::<Vec<_>>().join(", ");
        let reject = if lw >= 0 && vw >= 0 {
            format!(
                "if ({}) {{ dst[i * {s}u + 3u] = 0xbf800000u; }}",
                gs_record_rejected(&format!("src[s + {lw}u]"), &format!("src[s + {vw}u]"), "(p.y & 1u) != 0u", "(p.y & 2u) != 0u", "p.z", "p.w")
            )
        } else {
            String::new()
        };
        let f = self.draw.gs_filter;
        let fl = u32::from(f.is_some_and(|f| f.layer >= 0)) | (u32::from(f.is_some_and(|f| f.viewport >= 0)) << 1);
        let ub = self.temp_words("gs gather params", buffer_usage::UNIFORM, &[count as u32, fl, f.map_or(0, |f| f.layer.max(0)) as u32, f.map_or(0, |f| f.viewport.max(0)) as u32]);
        let stride = rec.stride;
        self.run_raw_compute(
            &gkey,
            "gs record gather",
            || {
                gl_shader::tag_wgsl!(
                    "compute pass that gathers the geometry shader output records of the primitives a draw keeps (the vertices its index buffer lists) into a \
                     contiguous record buffer, marking the records of other layers or viewports so that they are not drawn.",
                    format!(
                    "@group(0) @binding(0) var<storage, read> idx: array<u32>;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@group(0) @binding(3) var<uniform> p: vec4<u32>;
const MAP = array<i32, {s}>({map});
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
  let i = gid.x + gid.y * nwg.x * 64u;
  if (i >= p.x) {{ return; }}
  let s = idx[i] * {stride}u;
  for (var w = 0u; w < {s}u; w++) {{
    let m = MAP[w];
    dst[i * {s}u + w] = select(0x3f800000u, src[s + u32(max(m, 0i))], m >= 0i);
  }}
  {dead_fix}
  {reject}
}}"
                    )
                )
            },
            &[RawBinding::ro(0, gd.idx_buf), RawBinding::ro(1, gd.out_buf), RawBinding::rw(2, sm.rec_buf), RawBinding::uniform(3, ub)],
            Dispatch::Threads(count.max(1) as u64),
        );
        // The pass.
        if !self.begin_pass(targets, None) {
            return Ok(());
        }
        let fbnd = prep.fbnd.clone().unwrap_or_default();
        let vb = &sm.vb;
        let vs_lkey = format!("v:{}", vb.layout_key);
        let vs_bgl = self.bind_group_layout(vb.entries.clone(), &vs_lkey);
        let fs_lkey = format!("f:{}", fbnd.layout_key);
        let fs_bgl = self.bind_group_layout(fbnd.entries.clone(), &fs_lkey);
        let pl_key = format!("{}#{}", vb.layout_key, fbnd.layout_key);
        let pl = self.pipeline_layout_of(&[vs_bgl.clone(), fs_bgl.clone()], &pl_key);
        let topology = match pull_topology(&sm.cfg) {
            gl_shader::pulling::PullTopology::TriangleList => PrimitiveTopology::TriangleList,
            gl_shader::pulling::PullTopology::LineList => PrimitiveTopology::LineList,
            gl_shader::pulling::PullTopology::PointList => PrimitiveTopology::PointList,
        };
        let pipeline = self.render_pipeline(&pl, &pl_key, &sm.vmod.module, prep.fs_mod.as_ref().map(|m| &m.module), &[], topology, None, targets, &prep.color_targets, sm.cfg.output == PullOutput::Triangles);
        let vs_group = self.bind_group(&vs_bgl, &vs_lkey, vb.resources.clone(), &vb.res_key);
        let fs_group = self.bind_group(&fs_bgl, &fs_lkey, fbnd.resources.clone(), &fbnd.res_key);
        let draw = match sm.args {
            Some(a) => PassDraw::Indirect(a),
            None => PassDraw::Draw { count: sm.plan.vertex_count as u32, instances: 1 },
        };
        self.record_stage_draw(targets, pipeline.id(), [(vs_group, vb.dynamic_offsets.clone()), (fs_group, fbnd.dynamic_offsets.clone())], None, draw);
        self.mark_gpu_written(&prep.written);
        self.mark_gpu_written(gd.written);
        Ok(())
    }
}
