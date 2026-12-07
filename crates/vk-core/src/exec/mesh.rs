//! Draws with a mesh shader: the compute passes that run ahead of the draw (see [`crate::mesh`]).
//!
//! A draw is: the task shader over every task workgroup into a table of the mesh workgroups each launched and the payloads they
//! handed over, a pass that sums the table (the host reads the total back), then the mesh shader over every mesh workgroup
//! into vertex records and a list of the primitives it made, then the draw itself, a pulled vertex stage that reads the records
//! through that list. The records of a whole launch can be larger than a buffer, so the launch is made in pieces: the mesh
//! workgroups `first..first + count` of it, each a draw of its own.

use gpu::{BindGroupEntry, BindingResource};
use vk_shader::{extra, mesh_params, task_params, MeshPassOptions, MESH_GROUP_COUNT, MESH_GROUP_TOTAL};

use super::pulled::CaptureRun;
use super::tess::{grid, TessArgs};
use super::xfb::PrimitiveCounts;
use super::*;
use crate::mesh::{Mesh, MeshPass};
use crate::pipeline::Graphics;

/// The bytes of one of the buffers a piece of a launch writes (when the device allows more).
const PIECE_BYTES: u64 = 128 << 20;

/// What the task passes of a launch made: the table of the mesh workgroups each task workgroup launched (four words each: the
/// dimensions and the first mesh workgroup; one more at the end) and the payloads they handed over.
#[derive(Clone, Copy)]
pub(super) struct TaskRun {
    table: BufferId,
    payloads: Option<BufferId>,
    /// The task workgroups, and the mesh workgroups they launched.
    tasks: u32,
    total: u32,
    /// The first task workgroup of the next run of the launch's (a launch whose task workgroups' table, payloads or workgroup memory
    /// are more than a buffer binding holds runs them a part at a time, each drawn before the next runs).
    next: Option<u32>,
}

/// A piece of a launch: the mesh workgroups from `first` on.
#[derive(Clone, Copy)]
pub(super) struct MeshBatch {
    /// The workgroups of a launch without a task shader.
    pub dims: [u32; 3],
    /// The number of the launch's first workgroup in the x dimension (`firstTask`).
    pub base: u32,
    pub first: u32,
    /// The first task workgroup of the run of them this piece is of (see `TaskRun::next`).
    pub task_first: u32,
    pub tasks: Option<TaskRun>,
}

impl MeshBatch {
    pub(super) fn new(dims: [u32; 3], base: u32) -> MeshBatch {
        MeshBatch { dims, base, first: 0, task_first: 0, tasks: None }
    }
}

impl Exec<'_> {
    /// `vkCmdDrawMeshTasksEXT`: the launch of `dims` workgroups (the first of them is the one numbered `base` in the x dimension),
    /// drawn a piece at a time.
    pub(super) fn mesh_draw(&mut self, dims: [u32; 3], base: u32) {
        if dims.contains(&0) {
            return;
        }
        let draw_id = self.draw_id;
        let mut batch = Some(MeshBatch::new(dims, base));
        while let Some(b) = batch.take() {
            (self.mesh_batch, self.draw_id) = (Some(b), draw_id);
            self.draw(false, |_, _| {});
            batch = self.mesh_next.take();
        }
        self.mesh_batch = None;
    }

    /// `vkCmdDrawMeshTasksIndirectEXT`: `draw_count` launches, their dimensions read on the host (read back when the GPU wrote them).
    /// `nv`: the records are `VkDrawMeshTasksIndirectCommandNV`s, a row of workgroups from `firstTask`.
    pub(super) fn mesh_draw_indirect(&mut self, buffer: &Arc<Buffer>, offset: u64, draw_count: u32, stride: u32, nv: bool) {
        let words: usize = if nv { 2 } else { 3 };
        let step = if stride == 0 { words as u64 * 4 } else { u64::from(stride) };
        for i in 0..u64::from(draw_count) {
            let Some(w) = self.read_words(buffer, offset + i * step, words) else {
                diag("indirect mesh draws need readable draw parameters");
                return;
            };
            self.draw_id = i as u32;
            if nv {
                self.mesh_draw([w[0], 1, 1], w[1]);
            } else {
                self.mesh_draw([w[0], w[1], w[2]], 0);
            }
        }
    }

    /// `vkCmdDrawMeshTasksIndirectCountEXT`: as many launches as the count says (read on the host too).
    pub(super) fn mesh_draw_indirect_count(&mut self, buffer: &Arc<Buffer>, offset: u64, count_buffer: &Arc<Buffer>, count_offset: u64, max_draw_count: u32, stride: u32, nv: bool) {
        let Some(count) = self.read_words(count_buffer, count_offset, 1) else {
            diag("indirect mesh draws need a readable count");
            return;
        };
        self.mesh_draw_indirect(buffer, offset, count[0].min(max_draw_count), stride, nv);
    }

    /// The mesh workgroups in one piece of a launch of the pipeline `me`.
    fn piece_size(&self, me: &Mesh) -> u64 {
        let f = &me.facts;
        let limits = self.dev.adapter.limits();
        let cap = PIECE_BYTES.min(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        let record = u64::from(f.record_stride) * 4;
        // (The index list is after the records, in their buffer.)
        let per_group = u64::from(f.out_bytes).max(u64::from(f.records_per_group) * record + u64::from(f.indices_per_group) * 4).max(4);
        // (The records of a piece are one more than its workgroups make, the one the missing primitives point to: room is left for it, or
        // a piece that fills the binding with records would be one record over it.)
        (cap.saturating_sub(record) / per_group).max(1)
    }

    /// Runs the task shader over the `batch.dims` workgroups and sums what they launched (the commands so far run, the total is
    /// read back). `None` when the launch does not fit the buffers or launches nothing.
    /// `task_first`: the first of the task workgroups to run, as many from it as their storage fits a buffer binding.
    fn task_passes(&mut self, pipe: &Arc<Pipeline>, me: &Mesh, dims: [u32; 3], base: u32, task_first: u32) -> Option<TaskRun> {
        let tf = me.task_facts?;
        let all = u64::from(dims[0]) * u64::from(dims[1]) * u64::from(dims[2]);
        if all > u64::from(MESH_GROUP_TOTAL) || u64::from(task_first) >= all {
            diag(&format!("a launch of {all} task workgroups is more than the device allows"));
            return None;
        }
        let limits = self.dev.adapter.limits();
        let cap = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        let payload_bytes = u64::from(tf.payload_bytes);
        // (The table has one more entry, the total; the payloads and workgroup memory one each.)
        let room = [16, payload_bytes, u64::from(tf.shared_bytes)].iter().filter(|&&b| b > 0).map(|&b| cap / b).min().unwrap_or(0).saturating_sub(1).max(1);
        let tasks = (all - u64::from(task_first)).min(room) as u32;
        let next = (u64::from(task_first) + u64::from(tasks) < all).then_some(task_first + tasks);
        if next.is_some() || task_first > 0 {
            diag(&format!("a launch of {all} task workgroups runs {tasks} of them from {task_first} for their storage"));
        }
        let mask = self.unfilterable_mask(pipe, 0);
        let bv = (mask != 0).then(|| pipe.binding_variant(mask));
        let groups: &[GroupSpec] = match &bv {
            Some(v) => &v.groups,
            None => &pipe.groups,
        };
        let variant = me.variant(self.dev, groups, mask);
        let task_pass = variant.pass(self.dev, me, MeshPass::Task)?;
        let prefix = me.prefix(self.dev);

        let usage = buffer_usage::STORAGE | buffer_usage::COPY_SRC;
        let table = self.keep_buffer("vk task table", (u64::from(tasks) + 1) * 16, usage);
        let payloads = (payload_bytes > 0).then(|| self.keep_buffer("vk task payloads", u64::from(tasks) * payload_bytes, usage));
        let total = self.keep_buffer("vk mesh workgroups", 16, usage);
        let params = task_params(dims, base, task_first, tasks);
        let (params_buf, params_off) = self.stream.stage(&params, 256);
        let count: Vec<u8> = [tasks, 0, 0, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
        let (count_buf, count_off) = self.stream.stage(&count, 256);
        let buffer = |binding: u32, buffer: BufferId, offset: u64, size: Option<u64>| BindGroupEntry { binding, resource: BindingResource::Buffer { buffer, offset, size } };
        let mut entries = vec![buffer(extra::TASK_PARAMS, params_buf, params_off, Some(params.len() as u64)), buffer(extra::TASK_TABLE, table, 0, None)];
        if let Some(p) = payloads {
            entries.push(buffer(extra::TASK_PAY, p, 0, None));
        }
        if tf.shared_bytes > 0 {
            let memory = self.keep_buffer("vk task workgroup memory", u64::from(tasks) * u64::from(tf.shared_bytes), usage);
            entries.push(buffer(extra::TASK_SHARED, memory, 0, None));
        }
        let task_group = self.extra_group(&task_pass.bgl, entries);
        let prefix_group = self.extra_group(
            &prefix.bgl,
            vec![buffer(extra::PREP_PARAMS, count_buf, count_off, Some(16)), buffer(extra::PREP_TABLE, table, 0, None), buffer(extra::PREP_TOTAL, total, 0, None)],
        );

        self.stream.end_pass();
        self.stream.begin_compute_pass();
        self.stream.pass_command(Command::SetComputePipeline(task_pass.pipeline.id()));
        if self.bind_groups(pipe, &task_pass.groups, 0, false, super::ViewportXform::default()).is_none() {
            self.stream.end_pass();
            return None;
        }
        self.stream.pass_command(Command::SetBindGroup { index: me.extra_group, group: task_group, dynamic_offsets: Vec::new() });
        let (x, y) = grid(u64::from(tasks));
        self.stream.pass_command(Command::Dispatch { x, y, z: 1 });
        self.stream.end_pass();
        // (The prefix pass has a group of its own: a pass of its own, so that it does not take the place of the application's.)
        self.stream.begin_compute_pass();
        self.stream.pass_command(Command::SetComputePipeline(prefix.pipeline.id()));
        self.stream.pass_command(Command::SetBindGroup { index: 0, group: prefix_group, dynamic_offsets: Vec::new() });
        self.stream.pass_command(Command::Dispatch { x: 1, y: 1, z: 1 });
        self.stream.end_pass();
        let launched = self.read_first_word(total)?;
        self.count_primitives(&PrimitiveCounts { task_invocations: u64::from(tasks) * u64::from(tf.invocations()), ..PrimitiveCounts::default() });
        Some(TaskRun { table, payloads, tasks, total: launched, next })
    }

    /// Runs the task and mesh passes of the piece `batch` of a launch with the bound state; `None` when there is nothing to draw
    /// (or the state is not complete). Sets `mesh_next` to the piece after it, if there is one. Ends the open render pass: the
    /// caller resumes it.
    pub(super) fn mesh_passes(&mut self, pipe: &Arc<Pipeline>, g: &Graphics, me: &Mesh, batch: MeshBatch) -> Option<(CaptureRun, TessArgs)> {
        let f = me.facts;
        let _ = g;
        let [dx, dy, dz] = batch.dims;
        if me.task_facts.is_none() && (dx > MESH_GROUP_COUNT || dy > MESH_GROUP_COUNT || dz > MESH_GROUP_COUNT) {
            diag("a mesh draw launches more workgroups in a dimension than the device allows");
            return None;
        }
        let mut batch = batch;
        let tasks = match (batch.tasks, me.task_facts) {
            (Some(run), _) => Some(run),
            (None, Some(_)) => Some(self.task_passes(pipe, me, batch.dims, batch.base, batch.task_first)?),
            (None, None) => None,
        };
        batch.tasks = tasks;
        let total = match tasks {
            Some(run) => u64::from(run.total),
            None => u64::from(dx) * u64::from(dy) * u64::from(dz),
        };
        if total > u64::from(MESH_GROUP_TOTAL) {
            diag("a mesh draw launches more workgroups than the device allows");
            return None;
        }
        let first = u64::from(batch.first);
        // (After the last piece of a run of task workgroups, the next run.)
        let next_run = tasks.and_then(|t| t.next).map(|task_first| MeshBatch { first: 0, task_first, tasks: None, ..batch });
        if first >= total {
            self.mesh_next = next_run;
            return None;
        }
        let count = (total - first).min(self.piece_size(me));
        self.mesh_next = if first + count < total { Some(MeshBatch { first: (first + count) as u32, ..batch }) } else { next_run };

        let (stride, per_group, indices) = (u64::from(f.record_stride), u64::from(f.records_per_group), u64::from(f.indices_per_group));
        let out_bytes = count * u64::from(f.out_bytes);
        // (One more record than the workgroups make: the one with a NaN position that the primitives that are not there point to.)
        let record_bytes = (count * per_group + 1) * stride * 4;
        let index_bytes = count * indices * 4;
        // (The index list is after the records, in their buffer: see `vk_shader::mesh`.)
        let both = record_bytes + index_bytes.max(4);
        let limits = self.dev.adapter.limits();
        if out_bytes.max(both) > limits.max_storage_buffer_binding_size.min(limits.max_buffer_size) {
            diag("a mesh workgroup needs more intermediate storage than a buffer can bind");
            return None;
        }
        let params = mesh_params(batch.dims, batch.base, batch.first, count as u32, tasks.map_or(0, |t| t.tasks), (count * per_group) as u32);
        let (params_buf, params_off) = self.stream.stage(&params, 256);

        let mask = self.unfilterable_mask(pipe, 0);
        let bv = (mask != 0).then(|| pipe.binding_variant(mask));
        let groups: &[GroupSpec] = match &bv {
            Some(v) => &v.groups,
            None => &pipe.groups,
        };
        let variant = me.variant(self.dev, groups, mask);
        let counting = self.counts_primitives();
        let opts = MeshPassOptions { count: counting };
        let mesh_pass = variant.pass(self.dev, me, MeshPass::Mesh(opts))?;

        let usage = buffer_usage::STORAGE;
        let outputs = self.stream.scratch_buffer("vk mesh outputs", out_bytes.max(4), usage);
        // (A pass that counts the primitives is read back before the draw: what the draw reads stays valid when the commands so far are
        // submitted, which sends scratch buffers back to the pool, where another draw takes them or they are destroyed.)
        let records = if counting { self.keep_buffer("vk mesh records", both, usage) } else { self.stream.scratch_buffer("vk mesh records", both, usage) };
        let buffer = |binding: u32, buffer: BufferId, offset: u64, size: Option<u64>| BindGroupEntry { binding, resource: BindingResource::Buffer { buffer, offset, size } };
        let whole = |bytes: u64| Some(bytes.max(4).next_multiple_of(4));
        let mut entries = vec![
            buffer(extra::MESH_PARAMS, params_buf, params_off, Some(params.len() as u64)),
            buffer(extra::MESH_OUT, outputs, 0, whole(out_bytes)),
            buffer(extra::MESH_REC, records, 0, whole(both)),
        ];
        if let Some(run) = tasks {
            entries.push(buffer(extra::MESH_TASKS, run.table, 0, None));
            // (A mesh shader that does not declare the payload has no binding for it.)
            if let Some(p) = run.payloads.filter(|_| me.facts.payload_bytes > 0) {
                entries.push(buffer(extra::MESH_PAY, p, 0, None));
            }
        }
        // (The count of the primitives is the first word of the buffer of the workgroup memory, when the pass has one.)
        let memory = (f.shared_bytes > 0).then(|| {
            let start = if counting { u64::from(vk_shader::MESH_MEMORY_START) } else { 0 };
            self.keep_buffer("vk mesh workgroup memory", start + count * u64::from(f.shared_bytes), buffer_usage::STORAGE | buffer_usage::COPY_SRC)
        });
        let counter = counting.then(|| memory.unwrap_or_else(|| self.keep_buffer("vk mesh primitives", 16, buffer_usage::STORAGE | buffer_usage::COPY_SRC)));
        match (memory, counter) {
            (Some(m), _) => entries.push(buffer(extra::MESH_SHARED, m, 0, None)),
            (None, Some(c)) => entries.push(buffer(extra::MESH_COUNT, c, 0, None)),
            (None, None) => {}
        }
        let group = self.extra_group(&mesh_pass.bgl, entries);

        self.stream.end_pass();
        self.stream.begin_compute_pass();
        self.stream.pass_command(Command::SetComputePipeline(mesh_pass.pipeline.id()));
        if self.bind_groups(pipe, &mesh_pass.groups, 0, false, super::ViewportXform::default()).is_none() {
            self.stream.end_pass();
            return None;
        }
        self.stream.pass_command(Command::SetBindGroup { index: me.extra_group, group, dynamic_offsets: Vec::new() });
        let (x, y) = grid(count);
        self.stream.pass_command(Command::Dispatch { x, y, z: 1 });
        self.stream.end_pass();

        // The queries that count the primitives: the workgroups of the pass count them, the commands so far run first.
        let mut counts = PrimitiveCounts { mesh_invocations: count * u64::from(f.invocations()), ..PrimitiveCounts::default() };
        if let Some(c) = counter {
            counts.mesh_primitives = u64::from(self.read_first_word(c)?);
            counts.generated[0] = counts.mesh_primitives;
        }
        self.count_primitives(&counts);

        // The draw: the list of the primitives, read through the pulled vertex stage.
        // (The list starts after the records: its first index is the word after the last record.)
        let args = TessArgs { indexed: true, count: (count * indices) as u32, instances: 1, first_vertex: 0, first_instance: 0, first_index: (record_bytes / 4) as u32, vertex_offset: 0 };
        Some((CaptureRun { cache: records, list: Some((records, args)), draw: None, bytes: record_bytes }, args))
    }
}
