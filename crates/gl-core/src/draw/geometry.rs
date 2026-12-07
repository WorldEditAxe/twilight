//! Geometry shaders, emulated as compute: the vertex stage and the geometry shader run as compute passes that write
//! primitive records, which a passthrough render pass rasterizes. Port of `src/gl/draw/geometry.ts` (`drawGeometry`,
//! `drawGeometryStages`); the rendering of the records is `geometry_render.rs` (`renderOnce`, `drawGsRecords`) and
//! the transform feedback / query counting of the output `geometry_xfb.rs` (`gsFeedback`).

use gl_shader::linker::geometry::{gs_record_layout, vertex_cache_layout, GS_PARAMS_BYTES};
use gl_shader::linker::{GsDrawMode, GsOptions, ModuleOptions};
use gl_shader::pulling::PullOutput;
use gl_shader::translator::stage_types::GeometryInfo;
use gl_shader::translator::ShaderStage;
use gpu::{BufferId, IndexFormat};

use super::emu_util::Dispatch;
use super::types::{ActiveStages, DrawOpts, IndCtx, PatchWrite, INDIRECT_DEFAULT_INSTANCES, INDIRECT_DEFAULT_VERTICES};
use crate::enums::*;
use crate::framebuffers::DrawTargets;
use crate::mappings::DrawMode;
use crate::types::GLenum;
use crate::xfb::capture::CaptureItems;
use crate::{Context, GlError, GlResult};

/// A vertex cache the geometry shader reads that another stage wrote (tessellation evaluation output): the TS `src`
/// argument of `drawGeometryStages`.
#[derive(Clone, Debug)]
pub(crate) struct GsSource {
    pub cache_buf: BufferId,
    /// The program and stage whose outputs the cache holds (the cache layout is derived from it).
    pub producer: u32,
    pub producer_stage: ShaderStage,
    /// Words per cache record (including a validity word).
    pub stride: i64,
    pub count: i64,
    pub prims: i64,
    pub mode: GsDrawMode,
    pub valid_word: i64,
    pub key: String,
}

/// The record layout words of a geometry shader (plain data of `GsRecordLayout`).
#[derive(Clone, Copy, Debug)]
pub(super) struct RecInfo {
    pub stride: i64,
    pub psize_word: i64,
    pub cull_word: i64,
    pub clip_word: i64,
    pub layer_word: i64,
    pub viewport_word: i64,
}

/// Facts about the geometry shader and its vertex cache, read under the share lock.
#[derive(Clone, Debug)]
pub(super) struct GsFacts {
    pub gi: GeometryInfo,
    pub cache_stride: i64,
    pub rec: RecInfo,
    pub has_layer: bool,
    pub has_viewport: bool,
}

/// Indices per geometry shader invocation (TS `ipi`).
pub(super) fn gs_ipi(gi: &GeometryInfo) -> i64 {
    use gl_shader::translator::stage_types::GsOutput;
    match gi.output {
        GsOutput::TriangleStrip => (gi.max_vertices - 2).max(0) * 3,
        GsOutput::LineStrip => (gi.max_vertices - 1).max(0) * 2,
        _ => gi.max_vertices,
    }
}

/// The geometry shader draw mode of a GL mode: (mode, the input primitive it feeds).
fn gs_mode(mode: GLenum) -> Option<(GsDrawMode, &'static str)> {
    use GsDrawMode as G;
    Some(match mode {
        GL_POINTS => (G::Points, "points"),
        GL_LINES => (G::Lines, "lines"),
        GL_LINE_STRIP => (G::LineStrip, "lines"),
        GL_LINE_LOOP => (G::LineLoop, "lines"),
        GL_LINES_ADJACENCY => (G::LinesAdjacency, "lines_adjacency"),
        GL_LINE_STRIP_ADJACENCY => (G::LineStripAdjacency, "lines_adjacency"),
        GL_TRIANGLES => (G::Triangles, "triangles"),
        GL_TRIANGLE_STRIP => (G::TriangleStrip, "triangles"),
        GL_TRIANGLE_FAN => (G::TriangleFan, "triangles"),
        GL_TRIANGLES_ADJACENCY => (G::TrianglesAdjacency, "triangles_adjacency"),
        GL_TRIANGLE_STRIP_ADJACENCY => (G::TriangleStripAdjacency, "triangles_adjacency"),
        _ => return None,
    })
}

/// Primitives of a draw of `n` sequence elements in `m`.
pub(super) fn gs_prims(m: GsDrawMode, n: i64) -> i64 {
    use GsDrawMode as G;
    match m {
        G::Points => n,
        G::Lines => n / 2,
        G::LineStrip => (n - 1).max(0),
        G::LineLoop => {
            if n >= 2 {
                n
            } else {
                0
            }
        }
        G::LinesAdjacency => n / 4,
        G::LineStripAdjacency => (n - 3).max(0),
        G::Triangles => n / 3,
        G::TriangleStrip | G::TriangleFan => (n - 2).max(0),
        G::TrianglesAdjacency => n / 6,
        G::TriangleStripAdjacency => {
            if n >= 6 {
                (n - 4) / 2
            } else {
                0
            }
        }
    }
}

/// The WGSL primitive count function of a draw mode (TS `primFn`).
pub(super) fn prim_fn(m: GsDrawMode) -> String {
    format!("_pr_{}", m.as_str())
}

/// Indirect dispatch arguments (64-wide workgroups, 2D grid as dispatch1D) for `threads`, a WGSL expression (TS
/// `dispatchWrites`).
pub(crate) fn dispatch_writes(dst: u32, threads: &str) -> Vec<PatchWrite> {
    vec![
        PatchWrite { dst, word: 0, expr: format!("_groups_x({threads})") },
        PatchWrite { dst, word: 1, expr: format!("_groups_y({threads})") },
        PatchWrite { dst, word: 2, expr: "1u".into() },
    ]
}

impl Context {
    /// The geometry shader facts (under the share lock); `producer`: the program and stage feeding the cache (the
    /// vertex shader by default).
    pub(super) fn gs_facts(&self, vs_prog: u32, gs_prog: u32, producer: Option<(u32, ShaderStage)>) -> Option<GsFacts> {
        let share = self.share_ref();
        let t = share.lock();
        let gs = t.program_opt(gs_prog)?.layout.as_ref()?.stages.get(&ShaderStage::Geometry)?.clone();
        let (pp, ps) = producer.unwrap_or((vs_prog, ShaderStage::Vertex));
        let prod = t.program_opt(pp)?.layout.as_ref()?.stages.get(&ps)?.clone();
        let gi = gs.geometry.clone()?;
        let rec = gs_record_layout(&gs);
        let cache = vertex_cache_layout(&prod, &gs, pp != gs_prog);
        Some(GsFacts {
            gi,
            cache_stride: cache.stride,
            rec: RecInfo { stride: rec.stride, psize_word: rec.psize_word, cull_word: rec.cull_word, clip_word: rec.clip_word, layer_word: rec.layer_word, viewport_word: rec.viewport_word },
            has_layer: gs.builtin_outputs.contains("gl_Layer"),
            has_viewport: gs.builtin_outputs.contains("gl_ViewportIndex") || gs.builtin_outputs.contains("gl_ViewportMask"),
        })
    }

    /// Whether the fragment stage of `fs_prog` reads `gl_PointCoord`.
    pub(super) fn fs_reads_point_coord(&self, fs_prog: Option<u32>) -> bool {
        fs_prog.and_then(|p| self.with_stage(p, ShaderStage::Fragment, |s| s.builtin_inputs.contains("gl_PointCoord"))).unwrap_or(false)
    }

    /// Output points larger than one pixel (or reading gl_PointCoord) are drawn as quads.
    pub(super) fn gs_point_quads(&self, gi: &GeometryInfo, rec: &RecInfo, fs_prog: Option<u32>) -> bool {
        use gl_shader::translator::stage_types::GsOutput;
        gi.output == GsOutput::Points
            && (self.state.raster.point_size != 1.0 || (self.program_point_size_enabled() && rec.psize_word >= 0) || self.fs_reads_point_coord(fs_prog))
    }
}

/// Draw with a geometry shader: vertex pass -> geometry compute pass -> passthrough draw (TS `drawGeometry`).
pub(crate) fn draw_geometry(ctx: &mut Context, func: &str, mode: GLenum, opts: DrawOpts, stages: &ActiveStages, t: &DrawTargets) -> GlResult<()> {
    draw_geometry_src(ctx, func, mode, &opts, stages, t, None)
}

/// [`draw_geometry`] with the vertex cache of another stage (tessellation feeding a geometry shader).
pub(crate) fn draw_geometry_src(ctx: &mut Context, func: &str, mode: GLenum, opts: &DrawOpts, stages: &ActiveStages, t: &DrawTargets, src: Option<&GsSource>) -> GlResult<()> {
    // Images emulated with storage buffers (image atomics) are shared by every stage of the draw: one copy in
    // before the vertex stage, one copy back after the last pass.
    let wb = if src.is_some() {
        None
    } else {
        let progs: Vec<u32> = [stages.vs, stages.gs, stages.fs].into_iter().flatten().collect();
        ctx.prepare_buffered_images(&progs)
    };
    // (The scratch buffers of the passes live until the next submit: room for the whole draw first.)
    if ctx.stream.arena_remaining() < 1024 * 1024 {
        ctx.submit();
    }
    let r = draw_geometry_stages(ctx, func, mode, opts, stages, t, src);
    if let Some(w) = wb {
        ctx.finish_buffered_images(w);
    }
    r
}

#[allow(clippy::too_many_lines)]
fn draw_geometry_stages(ctx: &mut Context, func: &str, mode_enum: GLenum, opts: &DrawOpts, stages: &ActiveStages, targets: &DrawTargets, src: Option<&GsSource>) -> GlResult<()> {
    let (Some(gs_prog), Some(vs_prog)) = (stages.gs, stages.vs) else { return Ok(()) };
    let Some(facts) = ctx.gs_facts(vs_prog, gs_prog, src.map(|s| (s.producer, s.producer_stage))) else {
        return Err(GlError::invalid_operation(format!("{func}: the program is not linked")));
    };
    let gi = facts.gi.clone();
    let rec = facts.rec;
    let ipi = gs_ipi(&gi);
    let n: i64;
    let instances: i64;
    let prims: i64;
    let m: GsDrawMode;
    let cache_stride: i64;
    let cache_buf: BufferId;
    if let Some(s) = src {
        m = s.mode;
        n = s.count;
        instances = 1;
        prims = s.prims;
        cache_stride = s.stride;
        cache_buf = s.cache_buf;
        if prims == 0 {
            return Ok(());
        }
    } else {
        let Some((mm, input)) = gs_mode(mode_enum) else {
            return Err(GlError::invalid_enum(format!("{func}: draw mode not supported with geometry shaders")));
        };
        if input != gi.input.as_str() {
            return Err(GlError::invalid_operation(format!("{func}: draw mode is incompatible with the geometry shader input primitive ({})", gi.input.as_str())));
        }
        m = mm;
        cache_stride = facts.cache_stride;
        let mut nn = opts.count;
        let mut inst = opts.instances;
        if opts.indirect.is_some() {
            // GPU-written command: buffers for its CPU bounds; the GPU writes the actual counts (params below).
            if let Some(ic) = ctx.draw.gpu_header.clone() {
                let bytes = cache_stride * 4 + gi.invocations * (gi.max_vertices * rec.stride * 4 + ipi * 4 * gi.streams.unwrap_or(1).min(4));
                ctx.indirect_bound(&ic, bytes as u64);
                let b = ic.ind.bound().unwrap_or((INDIRECT_DEFAULT_VERTICES, INDIRECT_DEFAULT_INSTANCES));
                nn = i64::from(b.0);
                inst = i64::from(b.1);
            }
        }
        n = nn;
        instances = inst;
        prims = gs_prims(m, n);
        if prims == 0 || instances == 0 {
            return Ok(());
        }
        // 1) Vertex shader for every sequence element into the vertex cache.
        cache_buf = ctx.scratch_storage("gs vertex cache", (n * instances * cache_stride * 4) as u64);
        let vao = ctx.vao_snapshot();
        let force = super::vertex_input::ForcePull { output: PullOutput::Points, instances, xfb_base: vec![0] };
        let Some(mut plan) = ctx.plan_pull(func, DrawMode::Points, opts, &vao, vs_prog, None, Some(&force), false)? else { return Ok(()) };
        plan.capture_buffers = Some(vec![Some(cache_buf)]);
        let hdr = (opts.base_vertex, opts.base_instance, opts.draw_id);
        if !ctx.vertex_capture_pass(func, vs_prog, &plan, CaptureItems::VertexCache { consumer: gs_prog, stage: ShaderStage::Geometry }, &[cache_stride as u32 * 4], n * instances, hdr, None)? {
            return Ok(());
        }
    }
    // 2) Geometry shader as compute.
    let total = prims * gi.invocations * instances;
    if !opts.skip_accounting {
        if src.is_none() && opts.indirect.is_some() {
            // GL_GEOMETRY_SHADER_INVOCATIONS of a GPU-written command: written by the patch below (the count
            // `tot`), read back after the submission.
        } else if let Some(q) = ctx.active_query_mut(GL_GEOMETRY_SHADER_INVOCATIONS) {
            q.cpu_count += total as u64;
        }
    }
    let out_buf = ctx.scratch_storage("gs output records", ((total * gi.max_vertices + 1) * rec.stride * 4) as u64);
    // Index buffer: stream 0 primitives, then the point lists of streams 1-3 (regions 256-byte aligned).
    let streams = gi.streams.unwrap_or(1).min(4);
    let align64 = |v: i64| (v + 63) / 64 * 64;
    let mut stream_bases: Vec<i64> = Vec::new();
    let mut idx_words = align64(total * ipi);
    for _ in 1..streams {
        stream_bases.push(idx_words);
        idx_words += align64(total * gi.max_vertices);
    }
    let idx_buf = ctx.stream.temp_buffer("gs index list", ((idx_words * 4).max(16)) as u64, gpu::buffer_usage::STORAGE | gpu::buffer_usage::INDEX);
    let sb = |i: usize| stream_bases.get(i).copied().unwrap_or(0) as u32;
    let params: [u32; 12] = [n as u32, prims as u32, instances as u32, total as u32, (total * gi.max_vertices) as u32, sb(0), sb(1), sb(2), total as u32, 0, 0, 0];
    let params_bytes: Vec<u8> = params.iter().flat_map(|w| w.to_le_bytes()).collect();
    let params_offset = ctx.arena_write_or_flush(&params_bytes, 256)?;
    debug_assert!(params_bytes.len() as i64 == GS_PARAMS_BYTES);
    // GPU-written command: the actual counts (the bounds above size the buffers), the dispatch and the draw.
    let ic: Option<IndCtx> = if src.is_none() && opts.indirect.is_some() { ctx.draw.gpu_header.clone() } else { None };
    let mut gs_dispatch: Option<BufferId> = None;
    let mut gs_draw_args: Option<BufferId> = None;
    if let Some(ic) = &ic {
        let pw = (params_offset >> 2) as u32;
        let pr = format!("{}(n)", prim_fn(m));
        let tot = format!("({pr} * {}u * inst)", gi.invocations);
        let d = ctx.scratch_args(16, "gs dispatch");
        let a = ctx.scratch_args(20, "gs draw args");
        gs_dispatch = Some(d);
        gs_draw_args = Some(a);
        let point_quads0 = ctx.gs_point_quads(&gi, &rec, stages.fs);
        let mut writes = vec![
            PatchWrite { dst: 0, word: pw, expr: "n".into() },
            PatchWrite { dst: 0, word: pw + 1, expr: pr.clone() },
            PatchWrite { dst: 0, word: pw + 2, expr: "inst".into() },
            PatchWrite { dst: 0, word: pw + 3, expr: tot.clone() },
        ];
        writes.extend(dispatch_writes(1, &tot));
        let mul = ipi * if point_quads0 { 6 } else { 1 };
        writes.extend([
            PatchWrite { dst: 2, word: 0, expr: format!("{tot} * {mul}u") },
            PatchWrite { dst: 2, word: 1, expr: "1u".into() },
            PatchWrite { dst: 2, word: 2, expr: "0u".into() },
            PatchWrite { dst: 2, word: 3, expr: "0u".into() },
            PatchWrite { dst: 2, word: 4, expr: "0u".into() },
        ]);
        let mut dsts = vec![d, a];
        if !opts.skip_accounting && ctx.query_active(GL_GEOMETRY_SHADER_INVOCATIONS) {
            let inv = ctx.adapter.create_buffer(&gpu::BufferDesc { label: "gs invocations", size: 16, usage: gpu::buffer_usage::STORAGE | gpu::buffer_usage::COPY_SRC });
            writes.push(PatchWrite { dst: 3, word: 0, expr: tot.clone() });
            dsts.push(inv);
            ctx.queue_query_read(GL_GEOMETRY_SHADER_INVOCATIONS, inv, 0, 1);
            ctx.own_query_read_buffer(inv);
        }
        ctx.queue_indirect_patch(ic, writes, dsts);
    }
    ctx.draw.gs_res = Some(super::bindings::GsResources { params_offset, cache: cache_buf, out: out_buf, idx: idx_buf });
    let header = ctx.make_header(opts.base_vertex, opts.base_instance, opts.draw_id, targets.samples, Some(targets));
    let provoking_first = ctx.state.raster.provoking_vertex == GL_FIRST_VERTEX_CONVENTION;
    let share = ctx.share_ref();
    ctx.draw.share_locked = true;
    let prep = (|| -> GlResult<Option<_>> {
        let mut guard = share.lock();
        let t: &mut crate::share::ShareTables = &mut guard;
        let guoff = ctx.uniform_slot(t, gs_prog, &header)?;
        let (gs, prod) = {
            let gs = t.program_opt(gs_prog).and_then(|p| p.layout.as_ref()).and_then(|l| l.stages.get(&ShaderStage::Geometry).cloned());
            let (pp, ps) = src.map_or((vs_prog, ShaderStage::Vertex), |s| (s.producer, s.producer_stage));
            (gs, t.program_opt(pp).and_then(|p| p.layout.as_ref()).and_then(|l| l.stages.get(&ps).cloned()))
        };
        let (Some(gs), Some(prod)) = (gs, prod) else { return Err(GlError::invalid_operation(format!("{func}: the program is not linked"))) };
        let mut cache = vertex_cache_layout(&prod, &gs, src.map_or(vs_prog, |s| s.producer) != gs_prog);
        if src.is_some() {
            cache.stride = cache_stride;
        }
        let record = gs_record_layout(&gs);
        let gs_opts = GsOptions { draw_mode: m, cache, record, indices_per_invocation: ipi, valid_word: src.map(|s| s.valid_word), streams: Some(streams), provoking_first, reverse_winding: false };
        let key = format!("gs|{}|{vs_prog}:{}|{}|{streams}|{}", m.as_str(), t.program_opt(vs_prog).map_or(0, |p| p.link_generation), src.map_or("", |s| s.key.as_str()), if provoking_first { "pvf" } else { "pvl" });
        let mopts = ModuleOptions { group: 0, gs: Some(gs_opts), ..ModuleOptions::default() };
        let module = ctx.stage_module(t, gs_prog, ShaderStage::Geometry, mopts, &key)?;
        let mut written = std::collections::HashSet::new();
        let b = ctx.stage_bindings(t, gs_prog, &module.info, gpu::shader_stage::COMPUTE, guoff, &mut written, func, None, &gpu::FxHashSet::default())?;
        Ok(b.map(|b| (module, b, written, guoff)))
    })();
    ctx.draw.share_locked = false;
    ctx.draw.gs_res = None;
    let Some((module, b, written, guoff)) = prep? else { return Ok(()) };
    let d = match gs_dispatch {
        Some(d) => Dispatch::Indirect(d, 0),
        None => Dispatch::Threads(total.max(1) as u64),
    };
    ctx.run_stage_compute(&module, &b, "g", "gs", d);
    // The geometry shader's storage writes (also when nothing is rasterized).
    ctx.mark_gpu_written(&written);
    if !opts.skip_accounting && !ctx.gs_feedback(func, gs_prog, &gi, &rec, ipi, total, params_offset, idx_buf, out_buf, &stream_bases)? {
        return Ok(());
    }
    if ctx.state.enabled(GL_RASTERIZER_DISCARD) == Some(true) {
        return Ok(());
    }
    // 3) Draw the generated primitives (once per layer / viewport for gl_Layer / gl_ViewportIndex).
    let gd = super::geometry_render::GsDraw {
        func,
        opts,
        stages,
        gi: &gi,
        rec: &rec,
        m,
        total,
        ipi,
        out_buf,
        idx_buf,
        gs_draw_args,
        ic: ic.as_ref(),
        guoff,
        written: &written,
        gs_prog,
        index_format: IndexFormat::Uint32,
    };
    ctx.gs_render_layers(&gd, targets, facts.has_layer, facts.has_viewport)
}
