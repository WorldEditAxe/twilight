//! Tessellation, emulated as compute: control shader, fixed-function tessellator and evaluation shader run as compute
//! passes ahead of the rasterized draw. Port of `src/gl/draw/tessellation.ts` (`drawTessellation`,
//! `drawTessellationStages`); the transform feedback / query counting is `tessellation_xfb.rs` (`tessFeedback`) and
//! the rasterized draw of the evaluated patches `tessellation_draw.rs`.

use std::collections::HashSet;

use gl_shader::linker::geometry::vertex_cache_layout;
use gl_shader::linker::stage_module::vertex_side_effects;
use gl_shader::linker::{io_leaves, match_producer, GsDrawMode, ModuleOptions, StageModule, TesModuleOptions};
use gl_shader::pulling::CaptureItem;
use gl_shader::tessellation::{
    tcs_record_layouts, tess_output_prim, tess_output_verts, tess_vertex_count_cpu, RecordLayout, TcsEntryOptions, TesCapture, TesCaptureItem, TesControlPoints, WordItem,
    TESS_PARAMS_BYTES,
};
use gl_shader::translator::stage_types::{ConstLevels, InterfaceVar, TessDomain, TessInfo};
use gl_shader::translator::{ShaderStage, TranslatedStage};
use gl_shader::types::{scalar_kind, GType, ScalarKind};
use gpu::{buffer_usage, shader_stage, BufferId};

use super::bindings::TsResources;
use super::emu_util::Dispatch;
use super::geometry::GsSource;
use super::types::{ActiveStages, DrawOpts, IndCtx, PatchWrite, INDIRECT_DEFAULT_INSTANCES, INDIRECT_DEFAULT_VERTICES};
use crate::enums::*;
use crate::framebuffers::DrawTargets;
use crate::share::ShareTables;
use crate::xfb::capture::CaptureItems;
use crate::{Context, GlError, GlResult};

/// The state of one tessellated draw (the locals of `drawTessellationStages`): plain data only.
pub(super) struct TessDraw<'a> {
    pub func: &'a str,
    pub opts: &'a DrawOpts,
    pub stages: &'a ActiveStages,
    pub targets: &'a DrawTargets,
    pub ti: TessInfo,
    pub pv: u32,
    pub total: i64,
    pub n: i64,
    pub instances: i64,
    pub ic: Option<IndCtx>,
    pub cache_buf: BufferId,
    pub cp_buf: BufferId,
    pub patch_buf: Option<BufferId>,
    pub args_buf: Option<BufferId>,
    pub cp_stride: u32,
    pub cp_count: u32,
    pub patch_stride: Option<u32>,
    pub cache_stride: u32,
    pub has_tcs: bool,
    pub header: [i32; super::stages::HEADER_WORDS],
    pub def_outer: [f32; 4],
    pub def_inner: [f32; 2],
    pub written: HashSet<u32>,
    /// The vertex records the evaluation shader's capture pass wrote for an earlier rasterization of the same draw (polygon
    /// modes per face, `polygon_groups`): (records, point records, record stride, record count); the pass runs once.
    pub fx_done: Option<(BufferId, Option<BufferId>, u32, i64)>,
}

/// Record layouts of the stages of a tessellated draw, built under the share lock (they hold gl-shader values).
pub(super) struct TessLocal {
    pub vst: std::rc::Rc<TranslatedStage>,
    pub tes: std::rc::Rc<TranslatedStage>,
    pub tcs: Option<std::rc::Rc<TranslatedStage>>,
    pub cache_items: Vec<WordItem>,
    pub cache_stride: u32,
    pub cp_items: Vec<WordItem>,
    pub cp_stride: u32,
    pub cp_count: u32,
    pub patch: Option<RecordLayout>,
}

impl TessLocal {
    /// The module options of the control point / patch sources of the evaluation shader.
    pub fn control_points(&self) -> TesControlPoints {
        TesControlPoints { stride: self.cp_stride, items: self.cp_items.clone(), from_cache: self.tcs.is_none() }
    }

    /// `tes: { cp, patch, cpCount }` of the module options.
    pub fn tes_options(&self) -> TesModuleOptions {
        TesModuleOptions { cp: self.control_points(), patch: self.patch.clone(), cp_count: self.cp_count, ..TesModuleOptions::default() }
    }
}

impl Context {
    /// The stage layouts of a tessellated draw (under the share lock).
    pub(super) fn tess_local(&self, t: &ShareTables, stages: &ActiveStages, pv: u32) -> Option<TessLocal> {
        let (vs_prog, tes_prog) = (stages.vs?, stages.tes?);
        let st = |p: u32, s: ShaderStage| t.program_opt(p).and_then(|x| x.layout.as_ref()).and_then(|l| l.stages.get(&s).cloned());
        let vst = st(vs_prog, ShaderStage::Vertex)?;
        let tes = st(tes_prog, ShaderStage::TessEvaluation)?;
        let tcs = match stages.tcs {
            Some(p) => Some((p, st(p, ShaderStage::TessControl)?)),
            None => None,
        };
        let consumer_prog = stages.tcs.unwrap_or(tes_prog);
        let consumer = tcs.as_ref().map_or(&tes, |c| &c.1);
        let cache = vertex_cache_layout(&vst, consumer, vs_prog != consumer_prog);
        let cache_items: Vec<WordItem> = cache.items.iter().map(|it| WordItem { name: it.name.clone(), acc: it.acc.clone(), ty: it.ty.clone(), word: it.word as u32 }).collect();
        let cache_stride = cache.stride as u32;
        let (cp_items, cp_stride, cp_count, patch) = match &tcs {
            Some((tcs_prog, tcs_st)) => {
                let separate = *tcs_prog != tes_prog;
                let producer = |inp: &InterfaceVar| -> Option<gl_shader::translator::stage_types::InterfaceVarRef> {
                    let r = tes.inputs.iter().find(|r| std::ptr::eq(r.as_ptr() as *const InterfaceVar, inp as *const InterfaceVar))?;
                    match_producer(&tcs_st.outputs, &tes.inputs, r, separate)
                };
                let rec = tcs_record_layouts(tcs_st, &io_leaves, Some(&tes), Some(&producer));
                let cp_count = tcs_st.tess.as_ref().map_or(pv as i64, |x| x.out_vertices) as u32;
                (rec.cp.items, rec.cp.stride, cp_count, Some(rec.patch))
            }
            None => (cache_items.clone(), cache_stride, pv, None),
        };
        Some(TessLocal { vst, tes, tcs: tcs.map(|c| c.1), cache_items, cache_stride, cp_items, cp_stride, cp_count, patch })
    }

    /// Writes the tessellation parameters (TS `writeParams`): the arena offset.
    pub(super) fn tess_write_params(&mut self, td: &TessDraw, cp_count: u32, cp_stride: u32, patch_stride: u32, patch_base: u32) -> GlResult<u64> {
        let patches = (td.n / i64::from(td.pv)) as u32;
        let words: [u32; 12] = [patches, td.instances as u32, td.pv, td.cache_stride, cp_count, cp_stride, patch_stride, td.total as u32, td.n as u32, patch_base, td.total as u32, 0];
        let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        for f in td.def_outer.iter().chain(td.def_inner.iter()).chain([0.0f32, 0.0].iter()) {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
        debug_assert_eq!(bytes.len(), TESS_PARAMS_BYTES);
        let off = self.arena_write_or_flush(&bytes, 256)?;
        if let Some(ic) = td.ic.clone() {
            let w = (off >> 2) as u32;
            let pv = td.pv;
            self.queue_indirect_patch(
                &ic,
                vec![
                    PatchWrite { dst: 0, word: w, expr: format!("n / {pv}u") },
                    PatchWrite { dst: 0, word: w + 1, expr: "inst".into() },
                    PatchWrite { dst: 0, word: w + 7, expr: format!("n / {pv}u * inst") },
                    PatchWrite { dst: 0, word: w + 8, expr: "n".into() },
                ],
                Vec::new(),
            );
        }
        Ok(off)
    }

    /// The tessellation levels known on the CPU (under the share lock): `(known levels, uniform bound)` (TS: the
    /// `known` / `uniformBound` of `drawTessellationStages`).
    fn tess_known_levels(&self, t: &ShareTables, tcs_prog: u32, ti: &TessInfo, cl: Option<&ConstLevels>, def_outer: &[f64], def_inner: &[f64]) -> (Option<(Vec<f64>, Vec<f64>)>, Option<usize>) {
        let Some(cl) = cl else { return (None, None) };
        let need: [usize; 2] = match ti.domain {
            TessDomain::Quads => [4, 2],
            TessDomain::Triangles => [3, 1],
            _ => [2, 0],
        };
        // Levels set from scalar uniforms of the TCS program: their current values (piglit tes-gs-max-output: the bound
        // for GPU-computed levels, 64, made the geometry shader pass need terabytes).
        let uval = |name: Option<&String>, x: Option<f64>| -> Option<f64> {
            let Some(name) = name.filter(|n| !n.is_empty()) else { return x };
            let p = t.program_opt(tcs_prog)?;
            let l = p.layout.as_ref()?;
            let u = l.uniforms.iter().find(|v| &v.name == name && matches!(v.ty, GType::Scalar(_)) && v.size <= 1)?;
            let o = u.offset as usize;
            let d = &p.uniform_data;
            let b4 = |o: usize| d.get(o..o + 4).map(|s| [s[0], s[1], s[2], s[3]]);
            Some(match scalar_kind(&u.ty) {
                Some(ScalarKind::Float) => f64::from(f32::from_le_bytes(b4(o)?)),
                Some(ScalarKind::Double) => f64::from_le_bytes(d.get(o..o + 8)?.try_into().ok()?),
                Some(ScalarKind::Int) => f64::from(i32::from_le_bytes(b4(o)?)),
                _ => f64::from(u32::from_le_bytes(b4(o)?)),
            })
        };
        let complete = |o: &[Option<f64>], i: &[Option<f64>]| !cl.dynamic && o.iter().take(need[0]).all(Option::is_some) && i.iter().take(need[1]).all(Option::is_some);
        let any_u = |u: &Option<Vec<Option<String>>>| u.as_ref().is_some_and(|v| v.iter().any(|x| x.as_ref().is_some_and(|s| !s.is_empty())));
        if !any_u(&cl.outer_u) && !any_u(&cl.inner_u) && complete(&cl.outer, &cl.inner) {
            let k = (cl.outer.iter().map(|x| x.unwrap_or(0.0)).collect(), cl.inner.iter().map(|x| x.unwrap_or(0.0)).collect());
            return (Some(k), None);
        }
        let _ = (def_outer, def_inner);
        if cl.outer_u.is_some() || cl.inner_u.is_some() {
            // Uniform levels bound the count only (rounded up to a power of two: few distinct shader variants when an
            // application animates them); the TCS still computes the actual levels.
            let up = |x: Option<f64>| -> Option<f64> {
                let x = x?;
                Some(if x.is_finite() { 2f64.powf(x.max(1.0).min(64.0).log2().ceil()) } else { 64.0 })
            };
            let o: Vec<Option<f64>> = cl.outer.iter().enumerate().map(|(i, x)| up(uval(cl.outer_u.as_ref().and_then(|u| u.get(i)).and_then(|s| s.as_ref()), *x))).collect();
            let i2: Vec<Option<f64>> = cl.inner.iter().enumerate().map(|(i, x)| up(uval(cl.inner_u.as_ref().and_then(|u| u.get(i)).and_then(|s| s.as_ref()), *x))).collect();
            if complete(&o, &i2) {
                let of: Vec<f64> = o.iter().map(|x| x.unwrap_or(1.0)).collect();
                let inf: Vec<f64> = i2.iter().map(|x| x.unwrap_or(1.0)).collect();
                return (None, Some(tess_vertex_count_cpu(ti, &of, &inf)));
            }
        }
        (None, None)
    }
}

/// Tessellation: vertex cache -> TCS (compute) -> TES in the vertex stage of an indirect draw (TS
/// `drawTessellation`).
pub(crate) fn draw_tessellation(ctx: &mut Context, func: &str, opts: DrawOpts, stages: &ActiveStages, t: &DrawTargets) -> GlResult<()> {
    let progs: Vec<u32> = [stages.vs, stages.tcs, stages.tes, stages.gs, stages.fs].into_iter().flatten().collect();
    let wb = ctx.prepare_buffered_images(&progs);
    if ctx.stream.arena_remaining() < 1024 * 1024 {
        ctx.submit();
    }
    let r = draw_tessellation_stages(ctx, func, &opts, stages, t);
    if let Some(w) = wb {
        ctx.finish_buffered_images(w);
    }
    r
}

#[allow(clippy::too_many_lines)]
fn draw_tessellation_stages(ctx: &mut Context, func: &str, opts: &DrawOpts, stages: &ActiveStages, targets: &DrawTargets) -> GlResult<()> {
    let (Some(vs_prog), Some(tes_prog)) = (stages.vs, stages.tes) else { return Ok(()) };
    let tcs_prog = stages.tcs;
    let pv = ctx.state.raster.patch_vertices.max(1) as u32;
    // Facts (under the lock): tessellation info, strides, side effects.
    struct Facts {
        ti: TessInfo,
        cache_stride: u32,
        tcs_out: i64,
        tes_side: bool,
        cl: Option<ConstLevels>,
        known: Option<(Vec<f64>, Vec<f64>)>,
        uniform_bound: Option<usize>,
    }
    let def_outer = ctx.state.raster.patch_default_outer;
    let def_inner = ctx.state.raster.patch_default_inner;
    let facts = {
        let share = ctx.share_ref();
        let t = share.lock();
        let Some(l) = ctx.tess_local(&t, stages, pv) else { return Err(GlError::invalid_operation(format!("{func}: the program is not linked"))) };
        let Some(ti) = l.tes.tess.clone() else { return Err(GlError::invalid_operation(format!("{func}: no tessellation info"))) };
        let cl = l.tcs.as_ref().and_then(|x| x.tess.as_ref()).and_then(|x| x.const_levels.clone());
        let tes_side = vertex_side_effects(&l.tes);
        let tcs_out = l.tcs.as_ref().and_then(|x| x.tess.as_ref()).map_or(0, |x| x.out_vertices);
        let (known, uniform_bound) = match tcs_prog {
            Some(tp) => ctx.tess_known_levels(&t, tp, &ti, cl.as_ref(), &def_outer.map(f64::from), &def_inner.map(f64::from)),
            None => (Some((def_outer.iter().map(|&x| f64::from(x)).collect(), def_inner.iter().map(|&x| f64::from(x)).collect())), None),
        };
        Facts { ti, cache_stride: l.cache_stride, tcs_out, tes_side, cl, known, uniform_bound }
    };
    let ti = facts.ti.clone();
    let _ = &facts.cl;
    // GPU-written command: buffers for CPU bounds of the command, actual counts written by the GPU.
    let ic = if opts.indirect.is_some() { ctx.draw.gpu_header.clone() } else { None };
    let mut n = opts.count;
    let mut instances = opts.instances;
    let max_levels = tess_vertex_count_cpu(&ti, &[64.0; 4], &[64.0; 2]) as i64;
    if let Some(ic) = &ic {
        let heavy = stages.gs.is_some() || facts.tes_side || ti.point_mode;
        let tcs_words = if tcs_prog.is_some() { facts.tcs_out * 32 + 16 } else { 0 };
        let bytes = i64::from(facts.cache_stride) * 4 + (tcs_words * 4 + if heavy { max_levels * 128 } else { 0 } + i64::from(pv) - 1) / i64::from(pv);
        ctx.indirect_bound(ic, bytes as u64);
        let b = ic.ind.bound().unwrap_or((INDIRECT_DEFAULT_VERTICES, INDIRECT_DEFAULT_INSTANCES));
        n = i64::from(b.0);
        instances = i64::from(b.1);
    }
    let patches = n / i64::from(pv);
    if patches == 0 || instances == 0 {
        return Ok(());
    }
    let total = patches * instances;
    // 1) Vertex shader into the vertex cache.
    let cache_stride = facts.cache_stride;
    let cache_buf = ctx.scratch_storage("tess vertex cache", (n * instances * i64::from(cache_stride) * 4) as u64);
    let vao = ctx.vao_snapshot();
    let force = super::vertex_input::ForcePull { output: gl_shader::pulling::PullOutput::Points, instances, xfb_base: vec![0] };
    let Some(mut plan) = ctx.plan_pull(func, crate::mappings::DrawMode::Points, opts, &vao, vs_prog, None, Some(&force), false)? else { return Ok(()) };
    plan.capture_buffers = Some(vec![Some(cache_buf)]);
    let consumer = match tcs_prog {
        Some(p) => CaptureItems::VertexCache { consumer: p, stage: ShaderStage::TessControl },
        None => CaptureItems::VertexCache { consumer: tes_prog, stage: ShaderStage::TessEvaluation },
    };
    if !ctx.vertex_capture_pass(func, vs_prog, &plan, consumer, &[cache_stride * 4], n * instances, (opts.base_vertex, opts.base_instance, opts.draw_id), None)? {
        return Ok(());
    }
    let known_count: i64 = facts.known.as_ref().map_or(-1, |(o, i)| tess_vertex_count_cpu(&ti, o, i) as i64);
    let bound_count: i64 = if known_count >= 0 { known_count } else { facts.uniform_bound.map_or(max_levels, |b| b as i64) };
    let header = ctx.make_header(opts.base_vertex, opts.base_instance, opts.draw_id, targets.samples, Some(targets));
    // Layout facts of the stages (plain).
    let (cp_stride0, cp_count0, patch_stride0) = {
        let share = ctx.share_ref();
        let t = share.lock();
        let l = ctx.tess_local(&t, stages, pv).ok_or_else(|| GlError::invalid_operation(format!("{func}: the program is not linked")))?;
        (l.cp_stride, l.cp_count, l.patch.as_ref().map(|p| p.stride))
    };
    let mut td = TessDraw {
        func,
        opts,
        stages,
        targets,
        ti: ti.clone(),
        pv,
        total,
        n,
        instances,
        ic: ic.clone(),
        cache_buf,
        cp_buf: cache_buf,
        patch_buf: None,
        args_buf: None,
        cp_stride: cp_stride0,
        cp_count: cp_count0,
        patch_stride: patch_stride0,
        cache_stride,
        has_tcs: tcs_prog.is_some(),
        header,
        def_outer,
        def_inner,
        written: HashSet::new(),
        fx_done: None,
    };
    if let Some(tcs_prog) = tcs_prog {
        // 2) Tessellation control shader: one workgroup per patch.
        let patch_stride = patch_stride0.unwrap_or(0);
        td.cp_buf = ctx.scratch_storage("tess control points", (total * i64::from(td.cp_count) * i64::from(td.cp_stride) * 4) as u64);
        let patch_buf = ctx.scratch_storage("tess patches", (total * i64::from(patch_stride) * 4) as u64);
        td.patch_buf = Some(patch_buf);
        let args_buf = ctx.stream.temp_buffer("tess draw args", 16, buffer_usage::STORAGE | buffer_usage::INDIRECT | buffer_usage::COPY_DST);
        ctx.adapter.write_buffer(args_buf, 0, &[0u32, total as u32, 0, 0].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
        td.args_buf = Some(args_buf);
        if let Some(ic) = &ic {
            ctx.queue_indirect_patch(ic, vec![PatchWrite { dst: 1, word: 1, expr: format!("n / {pv}u * inst") }], vec![args_buf]);
        }
        let params_offset = ctx.tess_write_params(&td, td.cp_count, td.cp_stride, patch_stride, 0)?;
        ctx.draw.ts_res = Some(TsResources { params_offset, cache: cache_buf, cp: td.cp_buf, patch: patch_buf, args: args_buf, read_only: false, out: None, pre: None });
        let share = ctx.share_ref();
        ctx.draw.share_locked = true;
        let prep = (|| -> GlResult<Option<_>> {
            let mut guard = share.lock();
            let t: &mut ShareTables = &mut guard;
            let uoff = ctx.uniform_slot(t, tcs_prog, &header)?;
            let l = ctx.tess_local(t, stages, pv).ok_or_else(|| GlError::invalid_operation(format!("{func}: the program is not linked")))?;
            let tcs_st = l.tcs.clone().ok_or_else(|| GlError::invalid_operation(format!("{func}: no control stage")))?;
            // (Layouts again for the module: the control shader writes the cp / patch records.)
            let separate = tcs_prog != tes_prog;
            let producer = |inp: &InterfaceVar| -> Option<gl_shader::translator::stage_types::InterfaceVarRef> {
                let r = l.tes.inputs.iter().find(|r| std::ptr::eq(r.as_ptr() as *const InterfaceVar, inp as *const InterfaceVar))?;
                match_producer(&tcs_st.outputs, &l.tes.inputs, r, separate)
            };
            let records = tcs_record_layouts(&tcs_st, &io_leaves, Some(&l.tes), Some(&producer));
            let o = TcsEntryOptions { cache_items: l.cache_items.clone(), cache_has_clip: false, records, tes: ti.clone() };
            let gen = |p: u32| t.program_opt(p).map_or(0, |x| x.link_generation);
            let key = format!("tcs|{vs_prog}:{}|{tes_prog}:{}", gen(vs_prog), gen(tes_prog));
            let mopts = ModuleOptions { group: 0, tcs: Some(std::rc::Rc::new(o)), ..ModuleOptions::default() };
            let m = ctx.stage_module(t, tcs_prog, ShaderStage::TessControl, mopts, &key)?;
            let b = ctx.stage_bindings(t, tcs_prog, &m.info, shader_stage::COMPUTE, uoff, &mut td.written, func, None, &gpu::FxHashSet::default())?;
            Ok(b.map(|b| (m, b)))
        })();
        ctx.draw.share_locked = false;
        ctx.draw.ts_res = None;
        let Some((m, b)) = prep? else { return Ok(()) };
        let gx = total.min(65535) as u32;
        let gy = ((total + i64::from(gx) - 1) / i64::from(gx)) as u32;
        ctx.run_stage_compute(&m, &b, "t", "tcs", Dispatch::Groups(gx, gy));
        // The control shader's buffer writes happened: mark them now (the draw may end below without rasterizing,
        // e.g. GL_RASTERIZER_DISCARD, and the later marks only cover the paths that draw).
        let w = td.written.clone();
        ctx.mark_gpu_written(&w);
    }
    // Transform feedback of the TES outputs and primitive queries.
    let params_offset = ctx.tess_write_params(&td, td.cp_count, td.cp_stride, td.patch_stride.unwrap_or(0), 0)?;
    let mut tes_captured = false;
    if !opts.skip_accounting {
        match ctx.tess_feedback(&mut td, if ic.is_some() { -1 } else { known_count }, params_offset)? {
            Some(c) => tes_captured = c,
            None => return Ok(()),
        }
    }
    if stages.gs.is_some() {
        return ctx.tess_to_geometry(&mut td, bound_count);
    }
    // Nothing rasterized: the TES only runs again for side effects the capture pass did not perform.
    if ctx.state.enabled(GL_RASTERIZER_DISCARD) == Some(true) && (!facts.tes_side || tes_captured) {
        return Ok(());
    }
    ctx.tess_rasterize(&mut td, known_count, bound_count, facts.known.as_ref().map(|k| (k.0.clone(), k.1.clone())))
}

impl Context {
    /// Geometry shader after tessellation: the TES runs as a compute shader writing every tessellated primitive
    /// corner into a vertex cache (with slack slots up to the maximum count the patch could generate, flagged
    /// invalid), which feeds the geometry shader pass.
    fn tess_to_geometry(&mut self, td: &mut TessDraw, bound_count: i64) -> GlResult<()> {
        let (func, opts, stages, targets) = (td.func, td.opts, td.stages, td.targets);
        let (Some(vs_prog), Some(tes_prog), Some(gs_prog)) = (stages.vs, stages.tes, stages.gs) else { return Ok(()) };
        let ti = td.ti.clone();
        let want = tess_output_prim(&ti);
        let gs_input = self.with_stage(gs_prog, ShaderStage::Geometry, |g| g.geometry.as_ref().map(|x| x.input.as_str())).flatten();
        if gs_input != Some(want) {
            return Err(GlError::invalid_operation(format!("{func}: the geometry shader input primitive ({}) does not match the tessellation output ({want})", gs_input.unwrap_or("?"))));
        }
        let per_patch = bound_count;
        if per_patch == 0 {
            return Ok(());
        }
        let gcache_stride = {
            let share = self.share_ref();
            let t = share.lock();
            let tes = t.program_opt(tes_prog).and_then(|p| p.layout.as_ref()).and_then(|l| l.stages.get(&ShaderStage::TessEvaluation).cloned());
            let gs = t.program_opt(gs_prog).and_then(|p| p.layout.as_ref()).and_then(|l| l.stages.get(&ShaderStage::Geometry).cloned());
            match (tes, gs) {
                (Some(tes), Some(gs)) => vertex_cache_layout(&tes, &gs, tes_prog != gs_prog).stride,
                _ => return Err(GlError::invalid_operation(format!("{func}: the program is not linked"))),
            }
        };
        let valid_word = gcache_stride;
        let stride = gcache_stride + 1;
        // The cache holds every slot the patches could generate (levels known on the GPU only: the maximum): when that
        // exceeds the buffer limits, the patches are captured and drawn in chunks.
        let patch_bytes = per_patch * stride * 4;
        let lim = self.adapter.limits().clone();
        let max_bytes = lim.max_storage_buffer_binding_size.min(lim.max_buffer_size).min(TESS_GS_CHUNK_BYTES) as i64;
        if patch_bytes > max_bytes {
            return Err(GlError::out_of_memory(format!("{func}: tessellation output too large for the geometry shader emulation")));
        }
        let chunk = 1.max(td.total.min(max_bytes / patch_bytes));
        let cap_buf = self.stream.temp_buffer("tess gs cache", ((chunk * patch_bytes).max(16)) as u64, buffer_usage::STORAGE | buffer_usage::COPY_DST);
        let mut base = 0;
        while base < td.total {
            let cn = chunk.min(td.total - base);
            // GPU-written command: patch instances beyond the actual count leave their slots invalid (cleared).
            if td.ic.is_some() {
                self.end_pass();
                self.stream.command(gpu::Command::ClearBuffer { buffer: cap_buf, offset: 0, size: None });
            }
            let params_offset = self.tess_write_params(td, td.cp_count, td.cp_stride, td.patch_stride.unwrap_or(0), base as u32)?;
            self.draw.ts_res = Some(TsResources {
                params_offset,
                cache: td.cache_buf,
                cp: td.cp_buf,
                patch: td.patch_buf.unwrap_or(td.cache_buf),
                args: td.args_buf.unwrap_or(td.cache_buf),
                read_only: true,
                out: Some(cap_buf),
                pre: None,
            });
            let share = self.share_ref();
            self.draw.share_locked = true;
            let header = td.header;
            let pv = td.pv;
            let prep = (|| -> GlResult<Option<_>> {
                let mut guard = share.lock();
                let t: &mut ShareTables = &mut guard;
                let l = self.tess_local(t, stages, pv).ok_or_else(|| GlError::invalid_operation(format!("{func}: the program is not linked")))?;
                let gs = t.program_opt(gs_prog).and_then(|p| p.layout.as_ref()).and_then(|x| x.stages.get(&ShaderStage::Geometry).cloned());
                let Some(gs) = gs else { return Ok(None) };
                let gcache = vertex_cache_layout(&l.tes, &gs, tes_prog != gs_prog);
                let items: Vec<TesCaptureItem> = gcache.items.iter().map(|it| TesCaptureItem { acc: it.acc.clone(), ty: it.ty.clone(), word: it.word as u32 }).collect();
                let mut to = l.tes_options();
                to.capture = Some(TesCapture { items, stride: stride as u32, valid_word, per_patch: per_patch as u32, points: false });
                let gen = |p: u32| t.program_opt(p).map_or(0, |x| x.link_generation);
                let tcs_key = stages.tcs.map_or("notcs".to_string(), |p| format!("{p}:{}", gen(p)));
                let key = format!("tescap|{tcs_key}|{vs_prog}:{}|{pv}|{per_patch}|{gs_prog}:{}", gen(vs_prog), gen(gs_prog));
                let mopts = ModuleOptions { group: 0, tes: Some(to), ..ModuleOptions::default() };
                let m = self.stage_module(t, tes_prog, ShaderStage::TessEvaluation, mopts, &key)?;
                let uoff = self.uniform_slot(t, tes_prog, &header)?;
                let b = self.stage_bindings(t, tes_prog, &m.info, shader_stage::COMPUTE, uoff, &mut td.written, func, None, &gpu::FxHashSet::default())?;
                Ok(b.map(|b| (m, b)))
            })();
            self.draw.share_locked = false;
            self.draw.ts_res = None;
            let Some((m, b)) = prep? else { return Ok(()) };
            self.run_stage_compute(&m, &b, "tc", "tescap", Dispatch::Threads((cn * per_patch) as u64));
            let w = td.written.clone();
            self.mark_gpu_written(&w);
            let count = cn * per_patch;
            let output_verts = i64::from(gl_shader::tessellation::tess_output_verts(&ti)).max(1);
            let src = GsSource {
                cache_buf: cap_buf,
                producer: tes_prog,
                producer_stage: ShaderStage::TessEvaluation,
                stride: stride as i64,
                count,
                prims: count / output_verts,
                mode: match want {
                    "points" => GsDrawMode::Points,
                    "lines" => GsDrawMode::Lines,
                    _ => GsDrawMode::Triangles,
                },
                valid_word: valid_word as i64,
                key: format!("tes{tes_prog}:{}|{per_patch}", self.with_layout(tes_prog, |p, _| p.link_generation).unwrap_or(0)),
            };
            super::geometry::draw_geometry_src(self, func, GL_PATCHES, opts, stages, targets, Some(&src))?;
            base += chunk;
        }
        let _ = (vs_prog, tess_output_verts(&ti));
        Ok(())
    }
}

/// Bytes of the cache of a tessellation feeding a geometry shader per chunk (TS `ctx.tessGsChunkBytes`).
pub(super) const TESS_GS_CHUNK_BYTES: u64 = 256 * 1024 * 1024;

/// Unused here: the module option type of a captured evaluation shader.
#[allow(dead_code)]
type _Unused = (CaptureItem, StageModule);
