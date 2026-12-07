//! Transform feedback capture of a draw: vertex records written by compute passes into the bound feedback buffers.
//! Port of `src/gl/xfb/capture.ts` (`captureTransformFeedback`, `xfbGpuBase`, `xfbGpuClamp`, `vertexCapturePass`,
//! `xfbAlias`).

use std::collections::HashSet;

use gl_shader::linker::geometry::vertex_cache_layout;
use gl_shader::linker::ModuleOptions;
use gl_shader::pulling::{CaptureConfig, CaptureItem, PullOutput};
use gl_shader::translator::ShaderStage;
use gpu::{buffer_usage, shader_stage, BufferDesc, BufferId, Command};

use super::{GpuBase, XfbProgramInfo};
use crate::draw::emu_util::{Dispatch, RawBinding};
use crate::draw::types::{ActiveStages, DrawOpts, PullPlan};
use crate::draw::vertex_input::ForcePull;
use crate::draw::vertex_records::RecordCfg;
use crate::enums::*;
use crate::mappings::{is_triangle_mode, DrawMode};
use crate::{Context, GlError, GlResult};

/// Transform feedback deferred to the vertex record pass of a draw (TS `deferredXfb`).
#[derive(Clone, Debug)]
pub struct DeferredXfb {
    pub func: String,
    pub mode: DrawMode,
    pub opts: DrawOpts,
    pub stages: ActiveStages,
}

/// The draw's vertex records a capture pass also writes (TS `rec` of `captureTransformFeedback`).
#[derive(Clone, Debug)]
pub struct RecordSpec {
    /// Rebuilds the record module's options under the share lock.
    pub cfg: RecordCfg,
    pub samples: u32,
    pub buffer: BufferId,
    /// Words per vertex record.
    pub stride: u32,
}

/// The outcome of a capture with records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Capture {
    /// `true`: captured; `false`: the draw must not go on (nothing recorded, no error).
    Done(bool),
    /// The records could not be written by this pass (TS `'fallback'`, nothing done).
    Fallback,
}

/// The capture items of a vertex capture pass (TS `items`).
pub enum CaptureItems {
    /// Only the vertex records (or nothing at all).
    None,
    /// The vertex cache words of a geometry shader / tessellation stage consuming the vertex shader's outputs.
    /// (Built under the share lock.)
    VertexCache { consumer: u32, stage: ShaderStage },
    /// Items given by the caller: their types must not hold shared `Rc`s (scalars and vectors).
    Given(Vec<CaptureItem>),
}

/// Transform feedback: run the vertex shader as a compute shader capturing its outputs (TS
/// `captureTransformFeedback` without `rec`). `false`: the draw must not go on (nothing recorded).
pub(crate) fn capture_transform_feedback(ctx: &mut Context, func: &str, mode: DrawMode, opts: &DrawOpts, stages: &ActiveStages) -> GlResult<bool> {
    match capture_impl(ctx, func, mode, opts, stages, None)? {
        Capture::Done(b) => Ok(b),
        Capture::Fallback => Ok(false),
    }
}

/// Like [`capture_transform_feedback`], the pass also writing the draw's vertex records into `rec.buffer`, so that a
/// vertex shader with side effects runs once for both; `Fallback` when that is not possible (nothing done then).
pub(crate) fn capture_with_records(ctx: &mut Context, func: &str, mode: DrawMode, opts: &DrawOpts, stages: &ActiveStages, rec: &RecordSpec) -> GlResult<Capture> {
    capture_impl(ctx, func, mode, opts, stages, Some(rec))
}

fn capture_impl(ctx: &mut Context, func: &str, mode: DrawMode, opts: &DrawOpts, stages: &ActiveStages, rec: Option<&RecordSpec>) -> GlResult<Capture> {
    let Some(vs_prog) = stages.vs else { return Ok(Capture::Done(false)) };
    let info = ctx.with_layout(vs_prog, |p, _| p.xfb.as_ref().map(|x| XfbProgramInfo { program: vs_prog, strides: x.strides.clone(), bindings: x.bindings.clone() })).flatten();
    let Some(info) = info else {
        return Err(GlError::invalid_operation(format!("{func}: the current program has no transform feedback varyings")));
    };
    let (prim_mode, written0, gpu_base, session) = {
        let x = ctx.xfb.current();
        (x.primitive_mode, x.written, x.gpu_base, x.session)
    };
    let tri = is_triangle_mode(mode);
    let line = matches!(mode, DrawMode::Lines | DrawMode::LineStrip | DrawMode::LineLoop);
    let want = match prim_mode {
        GL_TRIANGLES => tri,
        GL_LINES => line,
        _ => mode == DrawMode::Points,
    };
    if !want {
        return Err(GlError::invalid_operation(format!("{func}: draw mode does not match the transform feedback primitive mode")));
    }
    // Vertex counts known only on the GPU (GPU-written command, or earlier captures of the session counted on the
    // GPU): the capture starts at the session's GPU vertex counter and is clamped to the buffers on the GPU.
    let gpu_count = opts.indirect.is_some() || gpu_base.is_some_and(|g| g.session == session);
    if rec.is_some() && gpu_count {
        return Ok(Capture::Fallback);
    }
    let output = if tri {
        PullOutput::Triangles
    } else if line {
        PullOutput::Lines
    } else {
        PullOutput::Points
    };
    let vpp: i64 = if tri { 3 } else if line { 2 } else { 1 };
    let list_mode = matches!(mode, DrawMode::Points | DrawMode::Lines | DrawMode::Triangles);
    let instances = opts.instances;
    // Capacity of the bound buffers.
    let mut bases: Vec<i64> = Vec::new();
    let mut max_verts: Option<i64> = None;
    let mut windows: Vec<u64> = Vec::new();
    let mut placed: Vec<(usize, u64, Option<gpu::BufferId>)> = Vec::new();
    let lim = ctx.limits().clone();
    let most = binding_reach(ctx);
    {
        let share = ctx.share_ref();
        let t = share.lock();
        for (b, &stride) in info.strides.iter().enumerate() {
            let bp = info.binding_of(b);
            bases.push(0);
            if stride == 0 {
                continue;
            }
            let bound = ctx.indexed_buffer(&t, GL_TRANSFORM_FEEDBACK_BUFFER, bp as i64).filter(|(_, buf)| buf.gpu().is_some());
            let Some((bd, buf)) = bound else {
                return Err(GlError::invalid_operation(format!("{func}: no buffer bound to transform feedback binding {b}")));
            };
            let room = buf.size as i64 - bd.offset as i64;
            let size = (if bd.size < 0 { room } else { bd.size.min(room) }).max(0);
            let avail = size - written0[bp] as i64;
            let fit = avail.div_euclid(i64::from(stride));
            max_verts = Some(max_verts.map_or(fit, |m| m.min(fit)));
            let base = bd.offset + written0[bp] as u64;
            let store = buf.gpu().filter(|g| g.1 > most).map(|g| g.0);
            placed.push((b, base, store));
        }
    }
    // (A store larger than a storage binding: the binding starts at the aligned offset below the first place a capture goes in that store; bindings of one
    // buffer are one storage binding.)
    let align = lim.min_storage_buffer_offset_alignment as u64;
    let start_of = |store: Option<gpu::BufferId>| store.and_then(|s| placed.iter().filter(|p| p.2 == Some(s)).map(|p| p.1).min()).map_or(0, |m| m / align * align);
    for &(b, base, store) in &placed {
        if windows.len() <= b {
            windows.resize(b + 1, 0);
        }
        windows[b] = start_of(store);
        // (Bases follow the bindings with a stride; those without have their 0 pushed above.)
        bases[b] = (base - windows[b]) as i64;
    }
    // A capture past what the bindings reach: draws that each capture what they do.
    let reach = placed.iter().filter(|p| p.2.is_some()).map(|p| (most - (p.1 - windows[p.0]).min(most)) as i64 / i64::from(info.strides[p.0]).max(1)).min();
    ctx.draw.xfb_windows = windows;
    ctx.end_pass();
    // Buffer textures the vertex shader samples are mirrored into 2D textures by copies (TS: stageBindings).
    ctx.sync_sampled_buffer_textures(&[vs_prog]);
    let vao = ctx.vao_snapshot();
    let force = ForcePull { output, instances, xfb_base: bases };
    let Some(mut plan) = ctx.plan_pull(func, mode, opts, &vao, vs_prog, None, Some(&force), false)? else { return Ok(Capture::Done(false)) };
    let mut total: i64 = if opts.indirect.is_some() { 0x7fff_ffff } else { plan.vertex_count * instances };
    // Records of every rasterized vertex: not when the buffers overflow (the draw rasterizes more than is captured).
    if rec.is_some() && max_verts.is_some_and(|m| total > m) {
        return Ok(Capture::Fallback);
    }
    if gpu_count {
        ctx.xfb_gpu_clamp(&mut plan, &info.strides, max_verts, vpp as u32);
    } else if let Some(m) = max_verts.filter(|&m| total > m) {
        total = m.div_euclid(vpp) * vpp;
        // Not every primitive fits: the (stream 0) overflow queries become true.
        for t in [GL_TRANSFORM_FEEDBACK_OVERFLOW, GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW] {
            if let Some(q) = ctx.active_query_mut(t) {
                q.cpu_count = 1;
            }
        }
    }
    if total <= 0 {
        return Ok(Capture::Done(true));
    }
    if let Some(r) = reach.filter(|&r| total > r && rec.is_none() && !gpu_count && instances == 1 && list_mode) {
        let n = (r / vpp).max(1) * vpp;
        let (head, tail) = (split_draw(opts, 0, n), split_draw(opts, n, total - n));
        if let Capture::Fallback = capture_impl(ctx, func, mode, &head, stages, None)? {
            return Ok(Capture::Fallback);
        }
        return capture_impl(ctx, func, mode, &tail, stages, None);
    }
    // Patch the total in the pull uniform.
    ctx.stream.arena_patch(plan.uniform_offset + 24, &((total as u64 & 0xffff_ffff) as u32).to_le_bytes());
    let header = ctx.make_header(opts.base_vertex, opts.base_instance, opts.draw_id, rec.map_or(1, |r| r.samples), None);
    let alias = ctx.xfb_alias(&info.strides, info.bindings.as_deref());
    let nb = info.strides.len();
    if let Some(r) = rec {
        let mut v = vec![None; nb + 1];
        v[nb] = Some(r.buffer);
        plan.capture_buffers = Some(v);
    }
    let share = ctx.share_ref();
    ctx.draw.share_locked = true;
    let prep = (|| -> GlResult<Option<_>> {
        let mut guard = share.lock();
        let t: &mut crate::share::ShareTables = &mut guard;
        let uoff = ctx.uniform_slot(t, vs_prog, &header)?;
        let items: Vec<CaptureItem> = t.program_opt(vs_prog).and_then(|p| p.xfb.as_ref()).map(|x| (*x.items).clone()).unwrap_or_default();
        let (mut mopts, rkey) = match rec {
            Some(r) => {
                let ro = r.cfg.options(ctx, t)?;
                (ro.opts, ro.key)
            }
            None => (ModuleOptions::default(), String::new()),
        };
        let capture = match rec {
            Some(r) => {
                let mut strides = info.strides.clone();
                strides.push(r.stride * 4);
                let mut al = alias.clone();
                al.push(nb as u32);
                CaptureConfig { items, strides, alias: Some(al), vertex_record: true, record: Some(nb as u32), bindings: None }
            }
            None => CaptureConfig { items, strides: info.strides.clone(), alias: Some(alias.clone()), ..CaptureConfig::default() },
        };
        mopts.group = 0;
        mopts.pull = Some(plan.cfg.clone());
        mopts.capture = Some(capture);
        let al_key = alias.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(",");
        let key = format!("xfb|{}|{al_key}{}", plan.key, if rec.is_some() { format!("|rec|{rkey}") } else { String::new() });
        let m = ctx.stage_module(t, vs_prog, ShaderStage::Vertex, mopts, &key)?;
        let mut written: HashSet<u32> = HashSet::new();
        let b = ctx.stage_bindings(t, vs_prog, &m.info, shader_stage::COMPUTE, uoff, &mut written, func, Some(&plan), &gpu::FxHashSet::default())?;
        Ok(b.map(|b| (m, b, written)))
    })();
    ctx.draw.share_locked = false;
    let Some((m, b, written)) = prep? else { return Ok(Capture::Done(false)) };
    let d = match (gpu_count, plan.dispatch_args) {
        (true, Some(a)) => Dispatch::Indirect(a, 0),
        _ => Dispatch::Threads(total as u64),
    };
    ctx.run_stage_compute(&m, &b, "x", "xfb", d);
    // Storage buffers / atomic counters the vertex shader writes during capture.
    ctx.mark_gpu_written(&written);
    for (k, &stride) in info.strides.iter().enumerate() {
        if stride == 0 {
            continue;
        }
        let bp = info.binding_of(k);
        if !gpu_count {
            ctx.xfb.current_mut().written[bp] += total as u64 * u64::from(stride);
        }
        let name = ctx.xfb.current().bindings[bp].name;
        ctx.buffer_written_by_gpu(name);
    }
    if gpu_count {
        return Ok(Capture::Done(true));
    }
    let x = ctx.xfb.current_mut();
    x.vertices += total as u64;
    // Keep invalid/empty primitive descriptions from causing SIGFPE in the
    // native GLES path.  Valid linked programs always have vpp > 0.
    let vpp = vpp.max(1);
    x.primitives += (total / vpp) as u64;
    if let Some(q) = ctx.active_query_mut(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN) {
        q.cpu_count += (total / vpp) as u64;
    }
    Ok(Capture::Done(true))
}

/// The bytes a transform feedback binding reaches (`TWILIGHT_XFB_REACH`: a test knob, for the split draws on any adapter).
pub(crate) fn binding_reach(ctx: &Context) -> u64 {
    let most = ctx.limits().max_storage_buffer_binding_size;
    std::env::var("TWILIGHT_XFB_REACH").ok().and_then(|v| v.parse::<u64>().ok()).filter(|&v| v >= 4096).map_or(most, |v| v.min(most))
}

/// The `count` vertices from vertex `from` of a draw of a list mode.
fn split_draw(opts: &DrawOpts, from: i64, count: i64) -> DrawOpts {
    let mut o = opts.clone();
    o.count = count;
    match opts.index_type {
        None => o.first = opts.first + from,
        Some(ty) => {
            let size = match ty {
                GL_UNSIGNED_BYTE => 1,
                GL_UNSIGNED_SHORT => 2,
                _ => 4,
            };
            o.indices = opts.indices.advanced(from as usize * size);
        }
    }
    o
}

impl Context {
    /// The transform feedback object's GPU vertex counters for this capture session (cleared when a session starts)
    /// (TS `xfbGpuBase`).
    pub(crate) fn xfb_gpu_base(&mut self) -> BufferId {
        let (base, session) = {
            let x = self.xfb.current();
            (x.gpu_base, x.session)
        };
        if let Some(g) = base.filter(|g| g.session == session) {
            return g.buffer;
        }
        let buffer = match base {
            Some(g) => g.buffer,
            None => self.adapter.create_buffer(&BufferDesc { label: "xfb gpu base", size: 16, usage: buffer_usage::STORAGE | buffer_usage::COPY_DST | buffer_usage::COPY_SRC }),
        };
        self.xfb.current_mut().gpu_base = Some(GpuBase { buffer, session });
        self.end_pass();
        self.stream.command(Command::ClearBuffer { buffer, offset: 0, size: None });
        buffer
    }

    /// Vertex-stage capture whose vertex count is known on the GPU: a pass clamps the pull uniform's thread count
    /// (vertices of whole primitives) to the room left after the session's GPU counter, moves the capture bases by
    /// it, advances it and writes the capture dispatch and the written / overflow query values (TS `xfbGpuClamp`).
    pub(crate) fn xfb_gpu_clamp(&mut self, plan: &mut PullPlan, strides: &[u32], max_verts: Option<i64>, vpp: u32) {
        let base = self.xfb_gpu_base();
        let disp = match plan.dispatch_args {
            Some(d) => d,
            None => {
                let d = self.scratch_args(16, "capture dispatch args");
                plan.dispatch_args = Some(d);
                d
            }
        };
        let cap = max_verts.map_or(0xffff_ffffu32, |m| m.clamp(0, 0xffff_ffff) as u32);
        let st: Vec<u32> = (0..4).map(|k| strides.get(k).copied().unwrap_or(0)).collect();
        let ub = self.temp_words("xfb clamp params", buffer_usage::UNIFORM, &[(plan.uniform_offset >> 2) as u32, cap, vpp, 0, st[0], st[1], st[2], st[3]]);
        let queries = [GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN, GL_TRANSFORM_FEEDBACK_OVERFLOW, GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW];
        let any = queries.iter().any(|&q| self.queries.active_query(q).is_some());
        let res = if any {
            self.adapter.create_buffer(&BufferDesc { label: "xfb capture counts", size: 16, usage: buffer_usage::STORAGE | buffer_usage::COPY_SRC })
        } else {
            self.stream.temp_buffer("xfb capture counts", 16, buffer_usage::STORAGE | buffer_usage::COPY_SRC)
        };
        let arena = self.stream.arena_buffer();
        self.run_raw_compute(
            "xfbclamp",
            "xfb clamp",
            || {
                gl_shader::tag_wgsl!(
                    "single-invocation compute pass of transform feedback capture: clamps the captured vertex count to \
                     the room left in the buffers, advances the buffer offsets and writes the written / overflow results \
                     and the dispatch size of the capture.",
                    "struct P { u: u32, cap: u32, vpp: u32, pad: u32, stride: vec4<u32> }
@group(0) @binding(0) var<storage, read_write> arena: array<u32>;
@group(0) @binding(1) var<storage, read_write> base: array<u32>;
@group(0) @binding(2) var<uniform> p: P;
@group(0) @binding(3) var<storage, read_write> res: array<u32>;
@group(0) @binding(4) var<storage, read_write> disp: array<u32>;
@compute @workgroup_size(1) fn main() {
  let total = arena[p.u + 6u];
  let start = base[0];
  let fit = select(0u, min(total, p.cap - start), p.cap > start) / p.vpp * p.vpp;
  arena[p.u + 6u] = fit;
  for (var b = 0u; b < 4u; b++) { arena[p.u + 8u + b] += start * p.stride[b]; }
  base[0] = start + fit;
  res[0] = fit / p.vpp;
  res[1] = select(0u, 1u, fit < total);
  let g = (fit + 63u) / 64u;
  let gx = min(g, 65535u);
  disp[0] = gx; disp[1] = select(1u, (g + gx - 1u) / max(gx, 1u), g > 0u); disp[2] = 1u;
}"
                )
            },
            &[RawBinding::rw(0, arena), RawBinding::rw(1, base), RawBinding::uniform(2, ub), RawBinding::rw(3, res), RawBinding::rw(4, disp)],
            Dispatch::One,
        );
        if any {
            self.queue_query_read(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN, res, 0, 1);
            for t in [GL_TRANSFORM_FEEDBACK_OVERFLOW, GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW] {
                self.queue_query_read(t, res, 4, 1);
            }
            self.own_query_read_buffer(res);
        }
    }

    /// Runs the vertex stage of `vs_prog` as a compute shader writing `items` into `plan.capture_buffers` (or the
    /// transform feedback buffers) (TS `vertexCapturePass`). `hdr`: base vertex, base instance, draw id. `false`: a
    /// stage cannot be bound (nothing recorded).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn vertex_capture_pass(
        &mut self,
        func: &str,
        vs_prog: u32,
        plan: &PullPlan,
        items: CaptureItems,
        strides: &[u32],
        total: i64,
        hdr: (i32, u32, u32),
        record: Option<&RecordSpec>,
    ) -> GlResult<bool> {
        // Buffer textures the vertex shader samples are mirrored into 2D textures by copies (TS: stageBindings).
        self.sync_sampled_buffer_textures(&[vs_prog]);
        // Buffer-backed images for image atomics in the vertex shader
        let buffered = self.prepare_buffered_images(&[vs_prog]);
        self.stream.arena_patch(plan.uniform_offset + 24, &((total as u64 & 0xffff_ffff) as u32).to_le_bytes());
        let header = self.make_header(hdr.0, hdr.1, hdr.2, record.map_or(1, |r| r.samples), None);
        let share = self.share_ref();
        self.draw.share_locked = true;
        let prep = (|| -> GlResult<Option<_>> {
            let mut guard = share.lock();
            let t: &mut crate::share::ShareTables = &mut guard;
            let uoff = self.uniform_slot(t, vs_prog, &header)?;
            let items: Vec<CaptureItem> = match &items {
                CaptureItems::None => Vec::new(),
                CaptureItems::Given(v) => v.clone(),
                CaptureItems::VertexCache { consumer, stage } => {
                    let vs = t.program_opt(vs_prog).and_then(|p| p.layout.as_ref()).and_then(|l| l.stages.get(&ShaderStage::Vertex).cloned());
                    let cs = t.program_opt(*consumer).and_then(|p| p.layout.as_ref()).and_then(|l| l.stages.get(stage).cloned());
                    match (vs, cs) {
                        (Some(vs), Some(cs)) => vertex_cache_layout(&vs, &cs, vs_prog != *consumer)
                            .items
                            .into_iter()
                            .map(|it| CaptureItem { buffer: 0, offset: it.word as u32 * 4, acc: it.acc, ty: it.ty, stream: None })
                            .collect(),
                        _ => return Err(GlError::invalid_operation(format!("{func}: the program is not linked"))),
                    }
                }
            };
            let ik = format!("{:?}", items.iter().map(|i| (&i.acc, i.offset, i.buffer)).collect::<Vec<_>>());
            let (mut mopts, rkey) = match record {
                Some(r) => {
                    let ro = r.cfg.options(self, t)?;
                    (ro.opts, ro.key)
                }
                None => (ModuleOptions::default(), String::new()),
            };
            mopts.group = 0;
            mopts.pull = Some(plan.cfg.clone());
            mopts.capture = Some(CaptureConfig { items, strides: strides.to_vec(), vertex_record: record.is_some(), ..CaptureConfig::default() });
            let m = self.stage_module(t, vs_prog, ShaderStage::Vertex, mopts, &format!("cap|{}|{ik}|{rkey}", plan.key))?;
            let mut written: HashSet<u32> = HashSet::new();
            let b = self.stage_bindings(t, vs_prog, &m.info, shader_stage::COMPUTE, uoff, &mut written, func, Some(plan), &gpu::FxHashSet::default())?;
            Ok(b.map(|b| (m, b, written)))
        })();
        self.draw.share_locked = false;
        let prepared = match prep {
            Ok(prepared) => prepared,
            Err(error) => {
                if let Some(w) = buffered {
                    self.finish_buffered_images(w);
                }
                return Err(error);
            }
        };
        let Some((m, b, written)) = prepared else {
            if let Some(w) = buffered {
                self.finish_buffered_images(w);
            }
            return Ok(false)
        };
        let d = match plan.dispatch_args {
            Some(a) => Dispatch::Indirect(a, 0),
            None => Dispatch::Threads(total.max(1) as u64),
        };
        self.run_stage_compute(&m, &b, "x", "cap", d);
        self.mark_gpu_written(&written);
        if let Some(w) = buffered {
            self.finish_buffered_images(w);
        }
        Ok(true)
    }

    /// For each transform feedback binding, the first binding of the same buffer (aliased storage bindings are
    /// shared) (TS `xfbAlias`). `bindings`: the program's buffer index to binding point map.
    pub(crate) fn xfb_alias(&self, strides: &[u32], bindings: Option<&[u32]>) -> Vec<u32> {
        let binding_of = |k: usize| bindings.and_then(|b| b.get(k)).map_or(k, |&b| b as usize);
        let name = |k: usize| self.xfb.current().bindings.get(binding_of(k)).map_or(0, |b| b.name);
        let mut out = Vec::new();
        // Buffers the program does not capture into (stride 0) share the binding of the first one it does.
        let used = strides.iter().position(|&s| s > 0);
        for b in 0..strides.len() {
            if strides[b] == 0 {
                if let Some(u) = used {
                    out.push(u as u32);
                    continue;
                }
            }
            let buf = name(b);
            let mut a = b;
            for k in 0..b {
                if buf != 0 && strides[k] != 0 && name(k) == buf {
                    a = k;
                    break;
                }
            }
            out.push(a as u32);
        }
        out
    }
}
