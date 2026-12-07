//! Indirect draws whose commands were written by the GPU: queued GPU patch passes (see `../indirect.rs`). Port of
//! `src/gl/draw/indirect-patch.ts` (methods of `Context`, state in `DrawState::gpu_patches`).
//!
//! A patch is a one-thread compute dispatch that reads the command, applies the draw count of *IndirectCount draws
//! and the CPU bounds, and writes values computed from it (expressions over `n`, `inst`, `first`, `fi`, `bv`, `bi`,
//! `ioff`) into the upload arena (destination 0) and extra buffers (1..). Patches are encoded before the next pass
//! that could read them: render passes in [`Context::begin_pass`], compute passes and copies through
//! [`Context::get_encoder`], and the submission ([`Context::encode_pending_patches`], called by `before_submit`).

use gl_shader::pulling::{PullConfig, PullOutput, PullPolygon, PullPrim};
use gpu::{
    buffer_usage, shader_stage, BindGroupDesc, BindGroupEntry, BindGroupLayoutEntry, BindingResource, BindingType, BufferBindingType, BufferId,
    Command, ComputePipelineDesc, ProgrammableStage, Resource, ShaderModuleDesc,
};

use std::sync::Arc;

use super::types::{IndCtx, PatchWrite, INDIRECT_DEFAULT_INSTANCES, INDIRECT_DEFAULT_VERTICES};
use super::util::push_uint;
use crate::indirect::{
    bulk_patch_record, indirect_bulk_patch_module, indirect_patch_module, patch_uniform_bytes, PatchCommand, BULK_PATCH_HEAD_WORDS, PATCH_MAX_WRITES,
    PATCH_UNIFORM_BYTES,
};
use crate::mappings::attrib_byte_size;
use crate::Context;

/// A patch not encoded yet (TS `gpuPatches` entries).
#[derive(Clone, Debug)]
pub struct PendingPatch {
    pub ic: IndCtx,
    pub writes: Vec<PatchWrite>,
    pub dsts: Vec<BufferId>,
}

/// Records a group may hold when it is the first of its pass, and the most the groups after it grow to (each is a dispatch of one
/// invocation per record, over an arena range of that many records).
const PATCH_GROUP_MIN: usize = 128;
const PATCH_GROUP_MAX: usize = 2048;
/// Bytes of the indirect draw arguments of one chunk (the draws of a pass share them: see [`Context::args_slice`]).
const ARGS_CHUNK_BYTES: u64 = 256 * 1024;

/// Patches of one shape (the same command buffer, count buffer, destinations and writes, only their words differ) that run as
/// one dispatch in the compute pass before the open render pass: each patch is a record in the upload arena (see
/// [`Context::attach_pending_patches`]).
#[derive(Debug)]
pub(crate) struct PatchGroup {
    /// [`DrawState::arena_epoch`] and the pass the records belong to.
    epoch: u64,
    pass_serial: u64,
    cmd: BufferId,
    cnt: BufferId,
    dsts: Vec<BufferId>,
    /// The destination and the expression of each write.
    shape: Vec<(u32, String)>,
    /// Arena offset of the first record, words of a record, records the arena range has room for and holds.
    region: u64,
    stride: usize,
    cap: usize,
    used: usize,
    dispatch: gpu::PrepassPos,
}

/// A buffer the draws of a render pass take their indirect arguments from, a slice each.
#[derive(Debug)]
pub(crate) struct ArgsChunk {
    epoch: u64,
    buffer: BufferId,
    used: u64,
}

impl Context {
    /// `bytes` of indirect draw arguments written by patches (a slice of a buffer shared with the other draws of the submission; the
    /// buffer and the offset in it), released after the next submission.
    pub(crate) fn args_slice(&mut self, bytes: u64) -> (BufferId, u64) {
        let epoch = self.stream.retire_epoch();
        let bytes = bytes.next_multiple_of(4);
        if let Some(c) = self.draw.args_chunk.as_mut() {
            if c.epoch == epoch && c.used + bytes <= ARGS_CHUNK_BYTES {
                let at = c.used;
                c.used += bytes;
                return (c.buffer, at);
            }
        }
        let buffer = self.stream.temp_buffer("indirect draw args", ARGS_CHUNK_BYTES, buffer_usage::STORAGE | buffer_usage::INDIRECT | buffer_usage::COPY_SRC);
        self.draw.args_chunk = Some(ArgsChunk { epoch, buffer, used: bytes });
        (buffer, 0)
    }

    /// Hands the queued patches to the render pass that is open and about to be continued by the draw that needs them, or to the
    /// one about to begin for it: they run in the compute pass placed before it, as dispatches of many records at once, so the
    /// pass goes on instead of ending after every GPU-written draw. `false`: some could not be (the arena has no room for their
    /// records); those stay queued, for the caller to encode before the pass.
    pub(crate) fn attach_pending_patches(&mut self) -> bool {
        if !self.stream.prepass_open() {
            return false;
        }
        let mut list = merge_patches(std::mem::take(&mut self.draw.gpu_patches));
        let mut done = 0;
        while done < list.len() {
            if !self.attach_patch(&list[done]) {
                break;
            }
            done += 1;
        }
        let ok = done == list.len();
        self.draw.gpu_patches = list.split_off(done);
        ok
    }

    /// Adds `pt` as a record to the group of its shape, starting one when the open group is not of it.
    fn attach_patch(&mut self, pt: &PendingPatch) -> bool {
        let ind = &pt.ic.ind;
        let cnt = match ind.count {
            Some((_, b, _)) => b,
            None => self.dummy_buffer(16),
        };
        let serial = self.stream.next_pass_serial();
        let epoch = self.draw.arena_epoch;
        let fits = match self.draw.patch_group.as_ref() {
            Some(g) => {
                g.epoch == epoch
                    && g.pass_serial == serial
                    && g.used < g.cap
                    && g.cmd == ind.gpu
                    && g.cnt == cnt
                    && g.dsts == pt.dsts
                    && g.shape.len() == pt.writes.len()
                    && g.shape.iter().zip(&pt.writes).all(|(s, w)| s.0 == w.dst && s.1 == w.expr)
                    && self.stream.prepass_command_mut(g.dispatch).is_some()
            }
            None => false,
        };
        if !fits && !self.start_patch_group(pt, cnt) {
            return false;
        }
        let (n_max, inst_max) = ind.bound().unwrap_or((u32::MAX, u32::MAX));
        let command = PatchCommand {
            offset: ind.offset,
            indexed: pt.ic.isz > 0,
            index_size: pt.ic.isz,
            draw_id: ind.draw_index.unwrap_or(0),
            count_word: ind.count.map_or(0xffff_ffff, |c| (c.2 >> 2) as u32),
            n_max,
            inst_max,
            index_base: 0,
        };
        let Some(g) = self.draw.patch_group.as_mut() else { return false };
        let mut words = [0u32; BULK_PATCH_HEAD_WORDS + PATCH_MAX_WRITES];
        bulk_patch_record(&command, pt.writes.iter().map(|w| w.word), &mut words[..g.stride]);
        let mut bytes = [0u8; 4 * (BULK_PATCH_HEAD_WORDS + PATCH_MAX_WRITES)];
        for (b, w) in bytes.chunks_exact_mut(4).zip(&words[..g.stride]) {
            b.copy_from_slice(&w.to_le_bytes());
        }
        self.stream.arena_patch(g.region + (g.used * g.stride * 4) as u64, &bytes[..g.stride * 4]);
        g.used += 1;
        let x = g.used.div_ceil(64) as u32;
        if let Some(Command::Dispatch { x: groups, .. }) = self.stream.prepass_command_mut(g.dispatch) {
            *groups = x;
        }
        true
    }

    /// Starts a group of the shape of `pt` in the pre-pass of the open render pass: the arena range of its records (zero: no
    /// record is active yet), the dispatch over them.
    fn start_patch_group(&mut self, pt: &PendingPatch, cnt: BufferId) -> bool {
        let nd = 1 + pt.dsts.len();
        let stride = BULK_PATCH_HEAD_WORDS + pt.writes.len();
        let serial = self.stream.next_pass_serial();
        let epoch = self.draw.arena_epoch;
        let grows = self.draw.patch_group.as_ref().is_some_and(|g| g.epoch == epoch && g.pass_serial == serial);
        let cap = if grows { (self.draw.patch_group_cap * 2).min(PATCH_GROUP_MAX) } else { PATCH_GROUP_MIN };
        let Some(region) = self.stream.arena_write_with(cap * stride * 4, 4, |b| b.fill(0)) else { return false };
        let key = bulk_key(nd, &pt.writes);
        let bgl = self.patch_layout(nd);
        let pipeline = match self.draw.compute_pipelines.get(&key) {
            Some(p) => p.clone(),
            None => {
                let pl = self.pipeline_layout_of(&[bgl.clone()], &patch_layout_key(nd));
                let module = self.draw.cache.shader_module(
                    &self.adapter,
                    &ShaderModuleDesc { label: "indirect bulk patch".into(), wgsl: indirect_bulk_patch_module(&pt.writes, nd as u32) },
                );
                let desc = ComputePipelineDesc { label: "indirect bulk patch".into(), layout: pl.id(), compute: ProgrammableStage { module: module.id(), entry_point: "main".into() } };
                let p = self.draw.cache.compute_pipeline(&self.adapter, &desc, &pl, &module);
                self.draw.compute_pipelines.insert(key, p.clone());
                p
            }
        };
        let base = self.stream.temp_buffer("indirect bulk patch base", 16, buffer_usage::UNIFORM | buffer_usage::COPY_DST);
        let mut head = [0u8; 16];
        head[..4].copy_from_slice(&((region >> 2) as u32).to_le_bytes());
        self.adapter.write_buffer(base, 0, &head);
        let whole = |binding: u32, buffer: BufferId| BindGroupEntry { binding, resource: BindingResource::Buffer { buffer, offset: 0, size: None } };
        let mut entries = Vec::with_capacity(4 + pt.dsts.len());
        entries.extend([whole(0, pt.ic.ind.gpu), whole(1, cnt), whole(2, base), whole(3, self.stream.arena_buffer())]);
        for (i, d) in pt.dsts.iter().enumerate() {
            entries.push(whole(4 + i as u32, *d));
        }
        let group = self.adapter.create_bind_group(&BindGroupDesc { layout: bgl.id(), entries });
        self.stream.release_after_submit(Resource::BindGroup(group));
        if self.stream.prepass_push(Command::SetComputePipeline(pipeline.id())).is_none() {
            return false;
        }
        self.stream.prepass_push(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
        let Some(dispatch) = self.stream.prepass_push(Command::Dispatch { x: 1, y: 1, z: 1 }) else { return false };
        self.draw.patch_group_cap = cap;
        self.draw.patch_group = Some(PatchGroup {
            epoch,
            pass_serial: serial,
            cmd: pt.ic.ind.gpu,
            cnt,
            dsts: pt.dsts.clone(),
            shape: pt.writes.iter().map(|w| (w.dst, w.expr.clone())).collect(),
            region,
            stride,
            cap,
            used: 0,
            dispatch,
        });
        true
    }

    /// Have the GPU write values computed from a GPU-written indirect command (see `indirect.rs`): destination 0 is
    /// the upload arena, 1.. are `dsts`. Encoded before the next pass that could read them (TS `queueIndirectPatch`).
    pub(crate) fn queue_indirect_patch(&mut self, ic: &IndCtx, writes: Vec<PatchWrite>, dsts: Vec<BufferId>) {
        for chunk in writes.chunks(PATCH_MAX_WRITES) {
            self.draw.gpu_patches.push(PendingPatch { ic: ic.clone(), writes: chunk.to_vec(), dsts: dsts.clone() });
        }
    }

    /// The TS `getEncoder` hook: the queued patches are encoded before any pass or copy that follows (they end the
    /// open pass). Emulations that begin their own compute passes call this first.
    pub(crate) fn get_encoder(&mut self) {
        if !self.draw.gpu_patches.is_empty() && !self.draw.encoding_patches {
            self.encode_pending_patches();
        }
    }

    /// A buffer for indirect draw / dispatch arguments written by patches or shaders, released after the next
    /// submission (TS `scratchArgs` + `deferredDestroy`).
    pub(crate) fn scratch_args(&mut self, bytes: u64, label: &'static str) -> BufferId {
        self.stream.temp_buffer(label, bytes.max(16), buffer_usage::STORAGE | buffer_usage::INDIRECT | buffer_usage::COPY_SRC)
    }

    /// Encodes the queued patches in one compute pass (TS `encodePatches`; before the submission, and before any
    /// pass that reads what they write).
    pub(crate) fn encode_pending_patches(&mut self) {
        if self.draw.gpu_patches.is_empty() {
            return;
        }
        self.draw.encoding_patches = true;
        let list = merge_patches(std::mem::take(&mut self.draw.gpu_patches));
        self.end_pass();
        self.stream.begin_compute_pass();
        for pt in list {
            let nd = 1 + pt.dsts.len();
            let bgl = self.patch_layout(nd);
            let key = patch_key(nd, &pt.writes);
            let pipeline = match self.draw.compute_pipelines.get(&key) {
                Some(p) => p.clone(),
                None => {
                    let pl = self.pipeline_layout_of(&[bgl.clone()], &patch_layout_key(nd));
                    let module = self.draw.cache.shader_module(
                        &self.adapter,
                        &ShaderModuleDesc { label: "indirect patch".into(), wgsl: indirect_patch_module(&pt.writes, nd as u32) },
                    );
                    let desc = ComputePipelineDesc { label: "indirect patch".into(), layout: pl.id(), compute: ProgrammableStage { module: module.id(), entry_point: "main".into() } };
                    let p = self.draw.cache.compute_pipeline(&self.adapter, &desc, &pl, &module);
                    self.draw.compute_pipelines.insert(key, p.clone());
                    p
                }
            };
            let ind = &pt.ic.ind;
            let (n_max, inst_max) = ind.bound().unwrap_or((u32::MAX, u32::MAX));
            let bytes = patch_uniform_bytes(
                &PatchCommand {
                    offset: ind.offset,
                    indexed: pt.ic.isz > 0,
                    index_size: pt.ic.isz,
                    draw_id: ind.draw_index.unwrap_or(0),
                    count_word: ind.count.map_or(0xffff_ffff, |c| (c.2 >> 2) as u32),
                    n_max,
                    inst_max,
                    index_base: 0,
                },
                &pt.writes,
            );
            let ub = self.stream.temp_buffer("indirect patch parameters", PATCH_UNIFORM_BYTES as u64, buffer_usage::UNIFORM | buffer_usage::COPY_DST);
            self.adapter.write_buffer(ub, 0, &bytes);
            let cnt = match ind.count {
                Some((_, b, _)) => b,
                None => self.dummy_buffer(16),
            };
            let whole = |binding: u32, buffer: BufferId| BindGroupEntry { binding, resource: BindingResource::Buffer { buffer, offset: 0, size: None } };
            let mut group_entries = Vec::with_capacity(4 + pt.dsts.len());
            group_entries.extend([whole(0, ind.gpu), whole(1, cnt), whole(2, ub), whole(3, self.stream.arena_buffer())]);
            for (i, d) in pt.dsts.iter().enumerate() {
                group_entries.push(whole(4 + i as u32, *d));
            }
            let group = self.adapter.create_bind_group(&BindGroupDesc { layout: bgl.id(), entries: group_entries });
            self.stream.pass_command(Command::SetComputePipeline(pipeline.id()));
            self.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
            self.stream.pass_command(Command::Dispatch { x: 1, y: 1, z: 1 });
            self.stream.release_after_submit(Resource::BindGroup(group));
        }
        self.stream.end_pass();
        self.draw.encoding_patches = false;
    }

    /// The bind group layout of a patch with `nd` destinations (the arena and the extra buffers).
    fn patch_layout(&mut self, nd: usize) -> gpu::BindGroupLayoutRef {
        let key = patch_layout_key(nd);
        if let Some(l) = self.draw.bgls.get(key.as_str()) {
            return l.clone();
        }
        let storage = |binding: u32, ty: BufferBindingType| BindGroupLayoutEntry { binding, visibility: shader_stage::COMPUTE, ty: BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: 0 } };
        let mut entries = vec![storage(0, BufferBindingType::ReadOnlyStorage), storage(1, BufferBindingType::ReadOnlyStorage), storage(2, BufferBindingType::Uniform)];
        entries.extend((0..nd).map(|i| storage(3 + i as u32, BufferBindingType::Storage)));
        self.bind_group_layout(entries, &key)
    }

    /// CPU bounds of a GPU-written command (vertices per instance, instances) for buffers holding per-vertex data of
    /// `bytes` bytes: the element buffer / vertex buffers bound them; then a memory budget. Fixed for the draw once
    /// chosen (every patch of the draw clamps the command to it) (TS `indirectBound`).
    pub(crate) fn indirect_bound(&mut self, ic: &IndCtx, bytes: u64) -> (u32, u32) {
        if let Some(b) = ic.ind.bound() {
            return b;
        }
        let vao = self.vao_snapshot();
        let mut n = f64::INFINITY;
        let mut inst = f64::INFINITY;
        let share = self.share_ref();
        if ic.isz > 0 && vao.element_buffer != 0 {
            if let Some(b) = share.lock().buffers.get(vao.element_buffer) {
                n = (b.size / u64::from(ic.isz)) as f64;
            }
        }
        let vs = self.active_stages().vs;
        let facts = vs.map(|p| self.vertex_attrib_facts(p)).unwrap_or_default();
        for a in facts.facts.iter() {
            for k in 0..a.locations {
                let (at, _) = self.attrib_source(&vao, a.location + k, a.slot);
                if !at.enabled {
                    continue;
                }
                let bd = vao.binding(&at);
                if bd.buffer == 0 || bd.stride == 0 {
                    continue;
                }
                let size = share.lock().buffers.get(bd.buffer).map_or(0, |b| b.size);
                let avail = size as i64 - bd.offset as i64 - i64::from(at.relative_offset) - i64::from(attrib_byte_size(at.size, at.ty));
                let elems = if avail < 0 { 0 } else { avail / i64::from(bd.stride) + 1 };
                if bd.divisor > 0 {
                    inst = inst.min(elems as f64 * f64::from(bd.divisor));
                } else if ic.isz == 0 {
                    n = n.min(elems as f64);
                }
            }
        }
        if !n.is_finite() {
            n = f64::from(INDIRECT_DEFAULT_VERTICES);
        }
        if !inst.is_finite() {
            inst = f64::from(INDIRECT_DEFAULT_INSTANCES);
        }
        n = n.max(1.0);
        inst = inst.max(1.0);
        let lim = self.limits();
        let budget = (lim.max_storage_buffer_binding_size.min(lim.max_buffer_size).min(256 * 1024 * 1024)) as f64 / 2.0;
        let per = (bytes as f64).max(4.0);
        while n * inst * per > budget && inst > 1.0 {
            inst = (inst / 2.0).ceil();
        }
        while n * inst * per > budget && n > 1.0 {
            n = (n / 2.0).ceil();
        }
        let b = (n.min(f64::from(u32::MAX)) as u32, inst.min(f64::from(u32::MAX)) as u32);
        ic.ind.set_bound(b);
        b
    }

    /// Indirect dispatch arguments (64-wide workgroups, 2D grid as `dispatch_1d`) for `threads`, a WGSL expression
    /// (TS `dispatchWrites`).
    pub(crate) fn dispatch_writes(&self, dst: u32, threads: &str) -> Vec<PatchWrite> {
        vec![
            PatchWrite { dst, word: 0, expr: format!("_groups_x({threads})") },
            PatchWrite { dst, word: 1, expr: format!("_groups_y({threads})") },
            PatchWrite { dst, word: 2, expr: "1u".into() },
        ]
    }
}

/// WGSL primitive count of n sequence elements of a pulled draw (see `primitive_count`) (TS `pullPrimsWgsl`).
pub(crate) fn pull_prims_wgsl(cfg: &PullConfig) -> String {
    let tri = match cfg.prim {
        PullPrim::Triangles => Some("n / 3u"),
        PullPrim::TriangleStrip | PullPrim::TriangleFan => Some("select(0u, n - 2u, n >= 2u)"),
        _ => None,
    };
    if let Some(tri) = tri {
        return match cfg.polygon {
            PullPolygon::Line => format!("({tri}) * 3u"),
            PullPolygon::Point => {
                if cfg.cull || cfg.face_filter.is_some() || cfg.edge_mask || cfg.polygon_corners {
                    format!("({tri}) * 3u")
                } else {
                    "n".into()
                }
            }
            PullPolygon::Fill => tri.into(),
        };
    }
    match cfg.prim {
        PullPrim::Lines => "n / 2u",
        PullPrim::LineStrip => "select(0u, n - 1u, n >= 1u)",
        PullPrim::LineLoop => "select(0u, n, n >= 2u)",
        _ => "n",
    }
    .into()
}

impl Context {
    /// GPU-written indirect command of a pulled draw: the GPU fills the pull uniform (first, count, index offset, base
    /// vertex / instance, vertex count; for a capture pass the thread count) and the draw (or capture dispatch)
    /// arguments. The base instance is an instance offset of the pull uniform (first instance 0). Returns the draw
    /// arguments and, for a capture pass, the dispatch arguments (TS `pullIndirectArgs`).
    pub(crate) fn pull_indirect_args(&mut self, cfg: &PullConfig, ic: &IndCtx, uoff: u64, capture: bool) -> ((BufferId, u64), Option<BufferId>) {
        let (args, at) = self.args_slice(16);
        let w = pull_patch_writes(cfg, uoff, (at >> 2) as u32, capture);
        let mut dsts = vec![args];
        let mut dispatch = None;
        if capture {
            let d = self.scratch_args(16, "capture dispatch args");
            dsts.push(d);
            dispatch = Some(d);
        }
        self.queue_indirect_patch(ic, w, dsts);
        ((args, at), dispatch)
    }
}

/// The patch writes of a pulled draw's GPU-written command (see `Context::pull_indirect_args`): destination 0 is the
/// upload arena (the pull uniform at byte offset `uoff`), 1 the draw arguments (from the word `args_word`), 2 (capture) the dispatch
/// arguments.
pub(crate) fn pull_patch_writes(cfg: &PullConfig, uoff: u64, args_word: u32, capture: bool) -> Vec<PatchWrite> {
    let mul = match cfg.output {
        PullOutput::Triangles => 3,
        PullOutput::Lines => 2,
        PullOutput::Points => 1,
        _ => 6,
    };
    let vc = format!("(({}) * {mul}u)", pull_prims_wgsl(cfg));
    let u = (uoff >> 2) as u32;
    let pw = |dst: u32, word: u32, expr: &str| PatchWrite { dst, word, expr: expr.to_string() };
    let mut w: Vec<PatchWrite> = vec![
        pw(0, u, "first"),
        pw(0, u + 1, "n"),
        pw(0, u + 2, "ioff"),
        pw(0, u + 3, "bitcast<u32>(bv)"),
        pw(0, u + 4, "bi"),
        pw(0, u + 5, &vc),
        pw(0, u + 7, "bi"),
        pw(1, args_word, &vc),
        pw(1, args_word + 1, "inst"),
        pw(1, args_word + 2, "0u"),
        pw(1, args_word + 3, "0u"),
    ];
    if capture {
        w.push(pw(0, u + 6, &format!("{vc} * inst")));
        w.extend(super::geometry::dispatch_writes(2, &format!("{vc} * inst")));
    }
    w
}

/// The most destinations (the upload arena excluded) a patch may have after merging: the storage buffers of a compute
/// stage are limited.
const PATCH_MAX_MERGED_DSTS: usize = 3;

/// Patches of one command (the same `IndCtx`) queued one after another run as one dispatch: their writes are joined, the
/// extra destinations of a later patch shifted behind those of the earlier ones. A buffer that two patches write (the
/// draws of a pass take their arguments from slices of one buffer: [`Context::args_slice`]) is one destination of the
/// dispatch, not two: WebGPU rejects a dispatch that binds a buffer twice as writable storage.
fn merge_patches(list: Vec<PendingPatch>) -> Vec<PendingPatch> {
    let mut out: Vec<PendingPatch> = Vec::with_capacity(list.len());
    for pt in list {
        let pt = distinct_dsts(pt);
        if let Some(last) = out.last_mut() {
            let same = Arc::ptr_eq(&last.ic.ind, &pt.ic.ind) && last.ic.isz == pt.ic.isz;
            let new_dsts = pt.dsts.iter().filter(|d| !last.dsts.contains(d)).count();
            if same && last.writes.len() + pt.writes.len() <= PATCH_MAX_WRITES && last.dsts.len() + new_dsts <= PATCH_MAX_MERGED_DSTS {
                // (Where each of the patch's destinations is in the merged patch.)
                let at: Vec<u32> = pt
                    .dsts
                    .iter()
                    .map(|d| {
                        let i = last.dsts.iter().position(|x| x == d).unwrap_or_else(|| {
                            last.dsts.push(*d);
                            last.dsts.len() - 1
                        });
                        i as u32 + 1
                    })
                    .collect();
                last.writes.extend(pt.writes.into_iter().map(|w| PatchWrite { dst: if w.dst == 0 { 0 } else { at[w.dst as usize - 1] }, ..w }));
                continue;
            }
        }
        out.push(pt);
    }
    out
}

/// `pt` with each buffer once among its destinations (the writes of the later ones go to the first).
fn distinct_dsts(mut pt: PendingPatch) -> PendingPatch {
    if pt.dsts.iter().enumerate().all(|(i, d)| !pt.dsts[..i].contains(d)) {
        return pt;
    }
    let mut dsts: Vec<BufferId> = Vec::with_capacity(pt.dsts.len());
    let at: Vec<u32> = pt
        .dsts
        .iter()
        .map(|d| {
            let i = dsts.iter().position(|x| x == d).unwrap_or_else(|| {
                dsts.push(*d);
                dsts.len() - 1
            });
            i as u32 + 1
        })
        .collect();
    for w in &mut pt.writes {
        if w.dst != 0 {
            w.dst = at[w.dst as usize - 1];
        }
    }
    pt.dsts = dsts;
    pt
}

/// The cache key of a patch's bind group and pipeline layouts.
fn patch_layout_key(nd: usize) -> String {
    let mut key = String::from("ipatch:");
    push_uint(&mut key, nd as u64);
    key
}

/// The cache key of a bulk patch's compute pipeline (see [`patch_key`]).
fn bulk_key(nd: usize, writes: &[PatchWrite]) -> String {
    let mut key = patch_key(nd, writes);
    key.insert(1, 'b');
    key
}

/// The cache key of a patch's compute pipeline: the destination count and the writes' destinations and expressions
/// (their words are uniform parameters).
fn patch_key(nd: usize, writes: &[PatchWrite]) -> String {
    let mut key = String::with_capacity(16 + writes.iter().map(|w| w.expr.len() + 4).sum::<usize>());
    key.push_str("ipatch|");
    push_uint(&mut key, nd as u64);
    key.push('|');
    for (i, w) in writes.iter().enumerate() {
        if i > 0 {
            key.push(';');
        }
        push_uint(&mut key, u64::from(w.dst));
        key.push(':');
        key.push_str(&w.expr);
    }
    key
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::types::GpuIndirect;

    fn patch(ind: &Arc<GpuIndirect>, isz: u32, writes: &[(u32, u32, &str)], dsts: &[u32]) -> PendingPatch {
        PendingPatch {
            ic: IndCtx { ind: ind.clone(), isz },
            writes: writes.iter().map(|&(dst, word, expr)| PatchWrite { dst, word, expr: expr.into() }).collect(),
            dsts: dsts.iter().map(|&d| BufferId(d)).collect(),
        }
    }

    #[test]
    fn patches_of_one_command_merge_with_shifted_destinations() {
        let a = Arc::new(GpuIndirect::new(1, BufferId(10), 0));
        let b = Arc::new(GpuIndirect::new(1, BufferId(10), 20));
        let list = vec![
            patch(&a, 4, &[(0, 8, "bi")], &[]),
            patch(&a, 4, &[(1, 0, "n"), (0, 9, "inst")], &[50]),
            patch(&a, 4, &[(1, 3, "first"), (2, 1, "fi")], &[60, 61]),
            patch(&b, 4, &[(1, 0, "n")], &[70]),
        ];
        let m = merge_patches(list);
        assert_eq!(m.len(), 2, "another command is another dispatch");
        let writes: Vec<(u32, u32, &str)> = m[0].writes.iter().map(|w| (w.dst, w.word, w.expr.as_str())).collect();
        assert_eq!(writes, vec![(0, 8, "bi"), (1, 0, "n"), (0, 9, "inst"), (2, 3, "first"), (3, 1, "fi")]);
        assert_eq!(m[0].dsts, vec![BufferId(50), BufferId(60), BufferId(61)]);
        assert_eq!(m[1].dsts, vec![BufferId(70)]);
    }

    #[test]
    fn a_buffer_two_patches_write_is_one_destination() {
        let a = Arc::new(GpuIndirect::new(1, BufferId(10), 0));
        // (Two draws' argument slices of one buffer, the second patch's dispatch arguments another.)
        let list = vec![patch(&a, 0, &[(1, 0, "n"), (0, 4, "first")], &[50]), patch(&a, 0, &[(1, 4, "n"), (2, 0, "inst")], &[50, 60])];
        let m = merge_patches(list);
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].dsts, vec![BufferId(50), BufferId(60)], "one binding for the buffer");
        let writes: Vec<(u32, u32, &str)> = m[0].writes.iter().map(|w| (w.dst, w.word, w.expr.as_str())).collect();
        assert_eq!(writes, vec![(1, 0, "n"), (0, 4, "first"), (1, 4, "n"), (2, 0, "inst")]);
        // A patch that names a buffer twice is rewritten the same way, merged or not.
        let m = merge_patches(vec![patch(&a, 0, &[(1, 0, "n"), (2, 1, "inst"), (3, 2, "first")], &[50, 50, 61])]);
        assert_eq!(m[0].dsts, vec![BufferId(50), BufferId(61)]);
        let writes: Vec<(u32, u32, &str)> = m[0].writes.iter().map(|w| (w.dst, w.word, w.expr.as_str())).collect();
        assert_eq!(writes, vec![(1, 0, "n"), (1, 1, "inst"), (2, 2, "first")]);
        // The destination limit counts the distinct buffers.
        let list = vec![patch(&a, 0, &[(1, 0, "n")], &[1, 2]), patch(&a, 0, &[(1, 1, "n"), (2, 0, "n")], &[2, 3])];
        let m = merge_patches(list);
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].dsts, vec![BufferId(1), BufferId(2), BufferId(3)]);
    }

    #[test]
    fn merging_stops_at_the_destination_and_write_limits_and_at_another_index_size() {
        let a = Arc::new(GpuIndirect::new(1, BufferId(10), 0));
        let list = vec![patch(&a, 4, &[(1, 0, "n")], &[1, 2]), patch(&a, 4, &[(1, 0, "n")], &[3, 4]), patch(&a, 2, &[(1, 0, "n")], &[5])];
        let m = merge_patches(list);
        assert_eq!(m.len(), 3, "4 destinations do not fit, nor does another index size");
        let many: Vec<(u32, u32, &str)> = (0..PATCH_MAX_WRITES as u32).map(|i| (0, i, "n")).collect();
        let m = merge_patches(vec![patch(&a, 4, &many, &[]), patch(&a, 4, &[(0, 99, "n")], &[])]);
        assert_eq!(m.len(), 2, "64 writes are full");
    }

    #[test]
    fn patch_keys_are_the_destinations_and_expressions() {
        let w = |dst, expr: &str| PatchWrite { dst, word: 7, expr: expr.into() };
        assert_eq!(patch_key(2, &[w(0, "n"), w(1, "inst * 2u")]), "ipatch|2|0:n;1:inst * 2u");
        assert_eq!(patch_layout_key(3), "ipatch:3");
    }
}
