//! Tessellated draws: the compute passes that run ahead of the draw (see [`crate::tessellation`]).
//!
//! A draw of patches is: the vertex shader over every vertex of the draw into a cache of records, then the control
//! shader over every patch into control point and patch records (and the vertex count of the biggest patch into the
//! arguments of the indirect draw), then the draw itself, whose vertex stage is the evaluation shader.

use gpu::{BindGroupDesc, BindGroupEntry, BindGroupLayoutRef, BindGroupId, BindingResource, Resource};
use vk_shader::{extra, pull_uniform, tess_params, IndexKind, PullParams, TessParams};

use super::*;
use super::pulled::PullInputs;
use crate::pipeline::Graphics;
use crate::tessellation::{PassKey, TessVariant, Tessellation};

/// The parameters of the tessellated draw being prepared.
#[derive(Clone, Copy, Debug)]
pub(super) struct TessArgs {
    pub indexed: bool,
    /// Vertices (or indices) per instance.
    pub count: u32,
    pub instances: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
    pub first_index: u32,
    pub vertex_offset: i32,
}

/// What the draw itself needs of the passes that ran before it.
pub(super) struct TessRun {
    pub variant: Arc<TessVariant>,
    /// The evaluation stage's group (at [`Tessellation::extra_group`]).
    pub group: BindGroupId,
    /// The indirect arguments the control pass completed.
    pub args: BufferId,
    /// The buffers of the passes (a geometry shader that reads the tessellation runs the evaluation shader itself): the
    /// parameters (buffer, offset, bytes), the control points and the patch records (buffer, bytes), and the patches
    /// of all instances.
    pub params: (BufferId, u64, u64),
    pub cp: (BufferId, u64),
    pub patch: (BufferId, u64),
    pub total: u64,
    /// The vertex slots each patch instance gets in the capture passes: the vertex count of the biggest patch (read back
    /// when the draw asked for it; 0: the bound the passes were made with).
    pub per_patch: u32,
    /// The application groups the passes ran with (the draw's bound textures decide their layouts).
    pub mask: u64,
}

/// Workgroups in x and y for `n` workgroups in all (a dispatch dimension is at most 65535).
pub(super) fn grid(n: u64) -> (u32, u32) {
    let x = n.clamp(1, 65535);
    (x as u32, n.div_ceil(x).max(1) as u32)
}

impl Exec<'_> {
    /// The first word of the GPU buffer `buffer`, read once the commands recorded so far have run.
    pub(super) fn read_first_word(&mut self, buffer: BufferId) -> Option<u32> {
        self.flush_stream();
        let a = &self.dev.adapter;
        let rb = a.readback(&ReadSource::Buffer { buffer, offset: 0, size: 4 });
        a.wait(rb.future, u64::MAX);
        let data = a.take_readback(rb.id);
        a.release_future(rb.future);
        data.and_then(|d| d.get(..4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])))
    }

    pub(super) fn extra_group(&mut self, bgl: &BindGroupLayoutRef, entries: Vec<BindGroupEntry>) -> BindGroupId {
        let group = self.dev.adapter.create_bind_group(&BindGroupDesc { layout: bgl.id(), entries });
        self.stream.release_after_submit(Resource::BindGroup(group));
        group
    }

    /// Runs the vertex and control passes of the draw `a` with the bound state; `None` when there is nothing to draw
    /// (or the state is not complete). Ends the open render pass: the caller resumes it.
    /// `exact`: the draw's capture passes (a geometry shader or vertex records read the evaluation shader's output) need the
    /// vertex count of the biggest patch: it is read back once the control pass ran (the commands so far are submitted).
    pub(super) fn tess_passes(&mut self, pipe: &Arc<Pipeline>, g: &Graphics, t: &Tessellation, a: &TessArgs, exact: bool) -> Option<TessRun> {
        let patch_points = if t.dynamic_patch_points { self.patch_points } else { t.patch_points };
        if patch_points == 0 || patch_points as usize > vk_shader::MAX_PATCH_POINTS || a.count < patch_points || a.instances == 0 {
            diag(&format!("a tessellated draw of {} vertices and {} instances with {patch_points} control points per patch draws nothing", a.count, a.instances));
            return None;
        }
        let l = t.layout;
        let records = u64::from(a.count) * u64::from(a.instances);
        let total = u64::from(a.count / patch_points) * u64::from(a.instances);
        let cache_bytes = records * u64::from(l.cache_stride) * 4;
        let cp_bytes = total * u64::from(l.cp_count) * u64::from(l.cp_stride) * 4;
        let patch_bytes = total * u64::from(l.patch_stride) * 4;
        let limits = self.dev.adapter.limits();
        if cache_bytes.max(cp_bytes).max(patch_bytes) > limits.max_storage_buffer_binding_size.min(limits.max_buffer_size) {
            // (Made again as draws of fewer instances, or of fewer patches: see `Exec::draw_cut`.)
            self.draw_too_big(cache_bytes.max(cp_bytes).max(patch_bytes), a.count, a.instances);
            return None;
        }

        let dynamic = self.dynamic_fetch(g, &t.vs_inputs);
        let (fetch_attribs, fetch_slots) = match &dynamic {
            Some(f) => (&f.attribs[..], &f.slots[..]),
            None => (&t.attribs[..], &t.slots[..]),
        };
        let PullInputs { slot_buffers, attribs, index, index_limit } = self.pull_inputs(g.dynamic.vertex_stride, fetch_attribs, fetch_slots, a)?;
        let kind = index.map_or(IndexKind::None, |i| i.1);

        let pull = pull_uniform(&PullParams {
            first: a.first_vertex,
            count: a.count,
            index_offset: index.map_or(0, |i| i.2),
            base_vertex: a.vertex_offset,
            base_instance: a.first_instance,
            instances: a.instances,
            attribs,
            index_limit,
        });
        let tess_args = |slots_per_patch: u32| TessParams { patch_points, count: a.count, instances: a.instances, layout: l, slots_per_patch };
        let mut params = tess_params(&tess_args(0));
        vk_shader::set_tess_prim_base(&mut params, self.prim_base);
        let (pull_buf, pull_off) = self.stream.stage(&pull, 256);
        let (params_buf, params_off) = self.stream.stage(&params, 256);

        // The variant for the bound textures, and the layouts of the passes.
        let mask = self.unfilterable_mask(pipe, 0);
        let bv = (mask != 0).then(|| pipe.binding_variant(mask));
        let groups: &[GroupSpec] = match &bv {
            Some(v) => &v.groups,
            None => &pipe.groups,
        };
        let variant = t.variant(self.dev, mask, groups);
        let cache_key = match &dynamic {
            Some(f) => t.dynamic_cache(f, kind)?,
            None => PassKey::Cache(kind),
        };
        let cache_pass = variant.pass(self.dev, t, cache_key);
        let control_pass = variant.pass(self.dev, t, PassKey::Control);

        // The buffers between the passes.
        let usage = buffer_usage::STORAGE;
        // The counts of the primitives are read back while a draw is prepared, which submits the commands so far: what the
        // draw reads afterwards is not scratch then.
        let feedback = g.geom.is_none() && self.xfb_counting();
        let cache = self.stream.scratch_buffer("vk tessellation vertex cache", cache_bytes, usage);
        let args_usage = buffer_usage::STORAGE | buffer_usage::INDIRECT | buffer_usage::COPY_DST | buffer_usage::COPY_SRC;
        let (cp, patch, args) = if feedback || exact {
            (
                self.keep_buffer("vk tessellation control points", cp_bytes.max(4), usage),
                self.keep_buffer("vk tessellation patches", patch_bytes.max(4), usage),
                self.keep_buffer("vk tessellation draw arguments", 16, args_usage),
            )
        } else {
            (
                self.stream.scratch_buffer("vk tessellation control points", cp_bytes, usage),
                self.stream.scratch_buffer("vk tessellation patches", patch_bytes, usage),
                self.stream.temp_buffer("vk tessellation draw arguments", 16, args_usage),
            )
        };
        let buffer = |binding: u32, buffer: BufferId, offset: u64, size: Option<u64>| BindGroupEntry { binding, resource: BindingResource::Buffer { buffer, offset, size } };
        let whole = |bytes: u64| Some(bytes.max(4).next_multiple_of(4));

        let mut entries = vec![buffer(extra::PULL, pull_buf, pull_off, Some(pull.len() as u64)), buffer(extra::CACHE_OUT, cache, 0, whole(cache_bytes))];
        for (i, &b) in slot_buffers.iter().enumerate() {
            entries.push(buffer(extra::FIRST_SLOT + i as u32, b, 0, None));
        }
        if let Some((b, _, _)) = index {
            entries.push(buffer(extra::FIRST_SLOT + slot_buffers.len() as u32, b, 0, None));
        }
        let cache_group = self.extra_group(&cache_pass.bgl, entries);
        let control_group = self.extra_group(
            &control_pass.bgl,
            vec![
                buffer(extra::TCS_PARAMS, params_buf, params_off, Some(params.len() as u64)),
                buffer(extra::TCS_CACHE, cache, 0, whole(cache_bytes)),
                buffer(extra::TCS_CP, cp, 0, whole(cp_bytes)),
                buffer(extra::TCS_PATCH, patch, 0, whole(patch_bytes)),
                buffer(extra::TCS_ARGS, args, 0, Some(16)),
            ],
        );
        let eval_entries = |params_buf: BufferId, params_off: u64, params_len: u64| {
            vec![
                buffer(extra::TES_PARAMS, params_buf, params_off, Some(params_len)),
                buffer(extra::TES_CP, cp, 0, whole(cp_bytes)),
                buffer(extra::TES_PATCH, patch, 0, whole(patch_bytes)),
            ]
        };
        let mut eval_group = self.extra_group(&variant.eval_bgl, eval_entries(params_buf, params_off, params.len() as u64));

        // Vertex pass, then control pass, in one compute pass: WebGPU orders the dispatches of a pass.
        self.stream.end_pass();
        // The draw's vertex count starts at zero; the control pass raises it to the biggest patch's.
        let initial: Vec<u8> = [0u32, total as u32, 0, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
        self.stream.upload_buffer(args, 0, &initial);
        self.stream.begin_compute_pass();
        self.stream.pass_command(Command::SetComputePipeline(cache_pass.pipeline.id()));
        if self.bind_groups(pipe, &cache_pass.groups, 0, false, super::ViewportXform::default()).is_none() {
            self.stream.end_pass();
            return None;
        }
        self.stream.pass_command(Command::SetBindGroup { index: t.extra_group, group: cache_group, dynamic_offsets: Vec::new() });
        let (x, y) = grid(records.div_ceil(64));
        self.stream.pass_command(Command::Dispatch { x, y, z: 1 });
        // (The control pass binds the descriptors of its own stage.)
        self.stream.pass_command(Command::SetComputePipeline(control_pass.pipeline.id()));
        if self.bind_groups(pipe, &control_pass.groups, 0, false, super::ViewportXform::default()).is_none() {
            self.stream.end_pass();
            return None;
        }
        self.stream.pass_command(Command::SetBindGroup { index: t.extra_group, group: control_group, dynamic_offsets: Vec::new() });
        let (x, y) = grid(total);
        self.stream.pass_command(Command::Dispatch { x, y, z: 1 });
        self.stream.end_pass();
        let mut per_patch = 0;
        let (mut params_buf, mut params_off) = (params_buf, params_off);
        if exact {
            // The control pass raised the first argument to the vertex count of the biggest patch.
            per_patch = self.read_first_word(args)?;
            if per_patch == 0 {
                return None;
            }
            params = tess_params(&tess_args(per_patch));
            vk_shader::set_tess_prim_base(&mut params, self.prim_base);
            // (The submission reset the arena the first parameters were staged in.)
            (params_buf, params_off) = self.stream.stage(&params, 256);
            eval_group = self.extra_group(&variant.eval_bgl, eval_entries(params_buf, params_off, params.len() as u64));
        }
        let mut run = TessRun { variant, group: eval_group, args, params: (params_buf, params_off, params.len() as u64), cp: (cp, cp_bytes), patch: (patch, patch_bytes), total, per_patch, mask };
        if feedback && !self.tess_feedback(pipe, g, t, &mut run, &params) {
            return None;
        }
        Some(run)
    }
}
