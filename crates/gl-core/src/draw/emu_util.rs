//! Helpers of the compute emulations (transform feedback capture, geometry shaders, tessellation): scratch
//! buffers, compute passes over stage modules and over the engine's own WGSL, and GPU-computed values that
//! queries read back. No TS file of its own: the TS methods are `ctx.device.createBuffer` + `deferredDestroy`,
//! `scratchArgs` (`util.ts`), `createBufferWithData` (`staging.ts`), `dispatch1D` (`vertex-input.ts`) and the
//! repeated "layout / pipeline cache / bind group / compute pass" blocks of `geometry.ts`, `tessellation.ts` and
//! `capture.ts`.
//!
//! Scratch buffers come from `CommandStream::temp_buffer` (released by the submit after the commands using them).
//! The TS `gpuReads` (copies of 4-byte GPU values into readback buffers that a query adds to its result) cannot
//! copy at record time here, because `adapter.readback` copies at call time: the request is queued
//! ([`Context::queue_query_read`]) and the readback starts right after the submission that wrote the value
//! ([`Context::start_query_reads`], from `draw::after_submit`); `end_query` submits first when the query still has
//! requests ([`Context::query_reads_pending`]).

use std::collections::HashSet;

use gpu::{
    buffer_usage, shader_stage, BindGroupDesc, BindGroupEntry, BindGroupLayoutEntry, BindingResource, BindingType, BufferBindingType, BufferId, Command,
    ComputePipelineDesc, ProgrammableStage, ReadSource, Resource, ShaderModuleDesc,
};

use super::bindings::StageBindings;
use crate::framebuffers::DrawTargets;
use gpu::{BindGroupId, IndexFormat, RenderPipelineId};
use crate::programs::stage_module::StageModuleRef;
use crate::queries::GpuRead;
use crate::Context;

/// How a compute pass is dispatched.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Dispatch {
    /// `dispatchWorkgroups(1)`.
    One,
    /// `dispatch1D(threads)`: 64-wide workgroups on a 2D grid.
    Threads(u64),
    /// `dispatchWorkgroups(x, y)`.
    Groups(u32, u32),
    /// `dispatchWorkgroups(x, y, z)`.
    Groups3(u32, u32, u32),
    /// `dispatchWorkgroupsIndirect(buffer, offset)`.
    Indirect(BufferId, u64),
}

/// The draw command of [`Context::record_stage_draw`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum PassDraw {
    Draw { count: u32, instances: u32 },
    DrawIndexed { count: u32, instances: u32 },
    Indirect(BufferId),
    IndexedIndirect(BufferId),
}

/// A buffer binding of one of the engine's own compute shaders (bind group 0, compute visibility).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RawBinding {
    pub binding: u32,
    pub ty: BufferBindingType,
    pub buffer: BufferId,
    pub offset: u64,
    pub size: Option<u64>,
}

impl RawBinding {
    /// A uniform buffer (`var<uniform>`).
    pub fn uniform(binding: u32, buffer: BufferId) -> Self {
        RawBinding { binding, ty: BufferBindingType::Uniform, buffer, offset: 0, size: None }
    }

    /// A read-only storage buffer (`var<storage, read>`).
    pub fn ro(binding: u32, buffer: BufferId) -> Self {
        RawBinding { binding, ty: BufferBindingType::ReadOnlyStorage, buffer, offset: 0, size: None }
    }

    /// A read-write storage buffer (`var<storage, read_write>`).
    pub fn rw(binding: u32, buffer: BufferId) -> Self {
        RawBinding { binding, ty: BufferBindingType::Storage, buffer, offset: 0, size: None }
    }

    /// The same binding over a range of the buffer.
    pub fn range(mut self, offset: u64, size: u64) -> Self {
        self.offset = offset;
        self.size = Some(size);
        self
    }
}

/// A GPU-computed 4-byte value a query adds to its result once read back.
#[derive(Clone, Copy, Debug)]
struct ReadRequest {
    query: u32,
    buffer: BufferId,
    offset: u64,
    scale: u32,
}

/// Pending query reads of the current submission (see the module docs).
#[derive(Debug, Default)]
pub struct QueryReads {
    pending: Vec<ReadRequest>,
    /// Buffers read by `pending`, released once the readbacks started.
    release: Vec<BufferId>,
}

impl Context {
    // -- scratch buffers

    /// A buffer holding `words`, with `usage` plus COPY_DST (TS `createBufferWithData`): written at once, which is
    /// in stream order because nothing earlier can use a new buffer.
    pub(crate) fn temp_words(&mut self, label: &'static str, usage: u32, words: &[u32]) -> BufferId {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let b = self.stream.temp_buffer(label, bytes.len() as u64, usage | buffer_usage::COPY_DST);
        self.adapter.write_buffer(b, 0, &bytes);
        b
    }

    /// Like [`Context::temp_words`] with a larger buffer of `size` bytes; `persistent`: a buffer of its own (not
    /// released by the next submit) that query reads may use: the caller hands it to
    /// [`Context::own_query_read_buffer`].
    pub(crate) fn words_buffer(&mut self, label: &'static str, usage: u32, size: u64, words: &[u32], persistent: bool) -> BufferId {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let usage = usage | buffer_usage::COPY_DST;
        let size = size.max(bytes.len() as u64).max(16).next_multiple_of(4);
        let b = if persistent { self.adapter.create_buffer(&gpu::BufferDesc { label, size, usage }) } else { self.stream.temp_buffer(label, size, usage) };
        self.adapter.write_buffer(b, 0, &bytes);
        b
    }

    /// A zeroed storage buffer of at least 16 bytes.
    pub(crate) fn scratch_storage(&mut self, label: &'static str, bytes: u64) -> BufferId {
        self.stream.temp_buffer(label, bytes.max(16), buffer_usage::STORAGE)
    }

    // -- compute passes

    fn record_dispatch(&mut self, d: Dispatch) {
        let c = match d {
            Dispatch::One => Command::Dispatch { x: 1, y: 1, z: 1 },
            Dispatch::Threads(n) => {
                let (x, y) = Self::dispatch_1d(n);
                Command::Dispatch { x, y, z: 1 }
            }
            Dispatch::Groups(x, y) => Command::Dispatch { x, y, z: 1 },
            Dispatch::Groups3(x, y, z) => Command::Dispatch { x, y, z },
            Dispatch::Indirect(buffer, offset) => Command::DispatchIndirect { buffer, offset },
        };
        self.stream.pass_command(c);
    }

    /// Runs the compute module `m` of a program stage with its bindings in a compute pass of its own: the layout,
    /// pipeline and bind group blocks of the TS emulations. `lprefix` / `kprefix` are the layout and pipeline cache
    /// key prefixes (`g:`, `gs:` ...). The caller marks the written buffers.
    pub(crate) fn run_stage_compute(&mut self, m: &StageModuleRef, b: &StageBindings, lprefix: &str, kprefix: &str, d: Dispatch) {
        let lkey = format!("{lprefix}:{}", b.layout_key);
        let bgl = self.bind_group_layout(b.entries.clone(), &lkey);
        let pl = self.pipeline_layout_of(&[bgl.clone()], &lkey);
        let key = format!("{kprefix}:{}|{}", m.module.id().0, b.layout_key);
        let pipeline = match self.draw.compute_pipelines.get(&key) {
            Some(p) => p.clone(),
            None => {
                let desc = ComputePipelineDesc { label: "Twilight emulation".into(), layout: pl.id(), compute: ProgrammableStage { module: m.module.id(), entry_point: "main".into() } };
                let p = self.draw.cache.compute_pipeline(&self.adapter, &desc, &pl, &m.module);
                self.draw.compute_pipelines.insert(key, p.clone());
                p
            }
        };
        let group = self.bind_group(&bgl, &lkey, b.resources.clone(), &b.res_key);
        self.end_pass();
        self.get_encoder();
        self.stream.begin_compute_pass();
        self.stream.pass_command(Command::SetComputePipeline(pipeline.id()));
        self.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: b.dynamic_offsets.clone() });
        self.record_dispatch(d);
        self.stream.end_pass();
    }

    /// Runs the engine's own compute shader `wgsl` (entry point `main`; built on the first use of `key`) over
    /// `bindings` in a compute pass of its own. The bind group layout holds exactly `bindings`: every binding the
    /// shader declares must be given (TS: `layout: 'auto'`, which drops what the shader does not use).
    pub(crate) fn run_raw_compute(&mut self, key: &str, label: &str, wgsl: impl FnOnce() -> String, bindings: &[RawBinding], d: Dispatch) {
        let entries: Vec<BindGroupLayoutEntry> = bindings
            .iter()
            .map(|b| BindGroupLayoutEntry { binding: b.binding, visibility: shader_stage::COMPUTE, ty: BindingType::Buffer { ty: b.ty, has_dynamic_offset: false, min_binding_size: 0 } })
            .collect();
        let lkey = format!("raw:{key}");
        let bgl = self.bind_group_layout(entries, &lkey);
        let pl = self.pipeline_layout_of(&[bgl.clone()], &lkey);
        let pipeline = match self.draw.compute_pipelines.get(key) {
            Some(p) => p.clone(),
            None => {
                let module = self.draw.cache.shader_module(&self.adapter, &ShaderModuleDesc { label: label.into(), wgsl: wgsl() });
                let desc = ComputePipelineDesc { label: label.into(), layout: pl.id(), compute: ProgrammableStage { module: module.id(), entry_point: "main".into() } };
                let p = self.draw.cache.compute_pipeline(&self.adapter, &desc, &pl, &module);
                self.draw.compute_pipelines.insert(key.to_string(), p.clone());
                p
            }
        };
        let resources: Vec<BindGroupEntry> =
            bindings.iter().map(|b| BindGroupEntry { binding: b.binding, resource: BindingResource::Buffer { buffer: b.buffer, offset: b.offset, size: b.size } }).collect();
        let group = self.adapter.create_bind_group(&BindGroupDesc { layout: bgl.id(), entries: resources });
        self.end_pass();
        self.get_encoder();
        self.stream.begin_compute_pass();
        self.stream.pass_command(Command::SetComputePipeline(pipeline.id()));
        self.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
        self.record_dispatch(d);
        self.stream.end_pass();
        // (Released after the commands that use it were recorded.)
        self.stream.release_after_submit(Resource::BindGroup(group));
    }

    /// Records the pipeline, the two bind groups, the dynamic state and a draw of an emulation into the open render
    /// pass (the pass is begun by the caller). `false`: the dynamic state could not be applied.
    pub(crate) fn record_stage_draw(
        &mut self,
        targets: &DrawTargets,
        pipeline: RenderPipelineId,
        groups: [(BindGroupId, Vec<u32>); 2],
        index: Option<(BufferId, IndexFormat)>,
        d: PassDraw,
    ) -> bool {
        self.with_pass(|c, info| -> bool {
            c.pass_cmd(info, Command::SetRenderPipeline(pipeline));
            info.pipeline = Some(pipeline);
            info.bind_groups = Default::default();
            info.bind_offsets = Default::default();
            for (i, (g, offs)) in groups.into_iter().enumerate() {
                info.bind_groups[i] = Some(g);
                info.bind_offsets[i].clone_from(&offs);
                c.pass_cmd(info, Command::SetBindGroup { index: i as u32, group: g, dynamic_offsets: offs });
            }
            if !c.apply_dynamic_state(info, targets) {
                return false;
            }
            if let Some((buffer, format)) = index {
                c.pass_cmd(info, Command::SetIndexBuffer { buffer, format, offset: 0, size: None });
                info.index_buffer = Some((buffer, format, 0));
            }
            let cmd = match d {
                PassDraw::Draw { count, instances } => Command::Draw { vertex_count: count, instance_count: instances, first_vertex: 0, first_instance: 0 },
                PassDraw::DrawIndexed { count, instances } => Command::DrawIndexed { index_count: count, instance_count: instances, first_index: 0, base_vertex: 0, first_instance: 0 },
                PassDraw::Indirect(buffer) => Command::DrawIndirect { buffer, offset: 0 },
                PassDraw::IndexedIndirect(buffer) => Command::DrawIndexedIndirect { buffer, offset: 0 },
            };
            c.pass_cmd(info, cmd);
            info.draws += 1;
            true
        })
        .unwrap_or(false)
    }

    /// Records that the GPU wrote the application buffers in `written` (their CPU shadows are stale).
    pub(crate) fn mark_gpu_written(&mut self, written: &HashSet<u32>) {
        for &w in written {
            self.buffer_written_by_gpu(w);
        }
    }

    // -- GPU-computed values of queries

    /// Queues the 4-byte value at `offset` of `buffer` to be added (times `scale`) to the result of the active
    /// query `key` (`target`, or `target + stream * 0x10000`). The value must be written by commands already
    /// recorded. `false`: no such query is active (nothing queued). The buffer must stay alive until the next
    /// submit has been followed by [`Context::start_query_reads`]: own it with [`Context::own_query_read_buffer`].
    pub(crate) fn queue_query_read(&mut self, key: u32, buffer: BufferId, offset: u64, scale: u32) -> bool {
        let Some(query) = self.queries.active_query(key) else { return false };
        self.draw.query_reads.pending.push(ReadRequest { query, buffer, offset, scale });
        // (Conditional rendering on the query reads the value on the GPU: `queries/conditional.rs`.)
        if scale != 0 {
            self.note_condition_word(query, buffer, offset);
        }
        true
    }

    /// Hands a buffer read by queued query reads to the queue: released after their readbacks started.
    pub(crate) fn own_query_read_buffer(&mut self, b: BufferId) {
        self.draw.query_reads.release.push(b);
    }

    /// Whether query `name` still has a read to start (`end_query` submits first then).
    pub(crate) fn query_reads_pending(&self, name: u32) -> bool {
        self.draw.query_reads.pending.iter().any(|r| r.query == name)
    }

    /// Starts the readback of `size` bytes of `buffer` now: the recorded work must have been submitted (the shared
    /// start of the queued query reads and of the counts of GPU-written commands, `statistics.rs`).
    pub(crate) fn start_query_read_now(&mut self, buffer: BufferId, offset: u64, size: u64) -> gpu::Readback {
        self.adapter.readback(&ReadSource::Buffer { buffer, offset, size })
    }

    /// Starts the readbacks of the queued query reads (after the submission that wrote the values).
    pub(crate) fn start_query_reads(&mut self) {
        if self.draw.query_reads.pending.is_empty() && self.draw.query_reads.release.is_empty() {
            return;
        }
        let r = std::mem::take(&mut self.draw.query_reads);
        for req in r.pending {
            let rb = self.start_query_read_now(req.buffer, req.offset, 4);
            match self.queries.objects.get_mut(req.query) {
                Some(q) => q.gpu_reads.push(GpuRead { readback: rb, scale: req.scale }),
                None => self.adapter.release_readback(rb.id),
            }
        }
        for b in r.release {
            self.adapter.release(Resource::Buffer(b));
        }
    }
}
