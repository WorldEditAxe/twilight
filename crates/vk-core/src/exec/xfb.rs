//! Transform feedback (`VK_EXT_transform_feedback`) and the queries that count primitives.
//!
//! The primitives of a draw are known on the host (from the topology and the vertex count; a geometry shader's from a
//! count the GPU wrote, read back), so the queries of this module count on the host. The capture is a compute pass:
//! the vertex shader over the vertices of the primitives a draw assembles, writing the outputs the shader declares to
//! the bound buffers at the byte offset where the previous draws left off.

use gpu::{BindGroupEntry, BindingResource};
use vk_shader::{extra, pull_uniform_for, IndexKind, PullParams, PullPrim, XfbSpec};

use super::tess::{grid, TessArgs, TessRun};
use super::*;
use crate::descriptor::GroupSpec;
use crate::pipeline::Graphics;
use crate::pulled::Fetch;
use crate::tessellation::Tessellation;

/// The transform feedback buffer bindings.
pub(super) const XFB_BUFFERS: usize = 4;

/// A buffer bound for transform feedback.
#[derive(Clone)]
pub(super) struct XfbBinding {
    pub buffer: Arc<Buffer>,
    pub offset: u64,
    pub size: u64,
}

/// Transform feedback is between its begin and its end: the bytes written to each binding since its offset.
pub(super) struct XfbActive {
    pub written: [u64; XFB_BUFFERS],
}

/// A query that counts primitives and has begun.
pub(super) struct HostQuery {
    pool: Arc<QueryPool>,
    query: u32,
    stream: u32,
    first: u64,
    second: u64,
    /// The statistics of a pipeline statistics query, by bit.
    stats: [u64; STAT_BITS],
}

/// Words of the header of a geometry feedback prefix buffer (see `vk_shader::geometry_feedback_modules`).
pub(super) const FEEDBACK_HEADER: u64 = vk_shader::FEEDBACK_HEADER;

/// Words of a geometry feedback prefix buffer for `total` invocations: the header, a sum for each invocation, and four results.
pub(super) fn xfb_prefix_words(total: u64) -> u64 {
    FEEDBACK_HEADER + total + 4
}

/// What a draw made of its primitives, by vertex stream.
#[derive(Clone, Copy, Default, Debug)]
pub(super) struct PrimitiveCounts {
    pub generated: [u64; 4],
    pub written: [u64; 4],
    /// The invocations of the geometry shader, and the primitives it emitted (all streams).
    pub gs_invocations: u64,
    pub gs_primitives: u64,
    /// The invocations of the tessellation evaluation shader.
    pub tes_invocations: u64,
    /// The primitives the mesh shader output, and the invocations of the task and mesh shaders.
    pub mesh_primitives: u64,
    pub task_invocations: u64,
    pub mesh_invocations: u64,
}

/// The plain primitive a topology assembles and whether the draw's vertices have adjacency; `None` for patches.
pub(super) fn plain_prim(t: VkPrimitiveTopology) -> Option<(PullPrim, bool)> {
    Some(match t {
        VK_PRIMITIVE_TOPOLOGY_POINT_LIST => (PullPrim::Points, false),
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST => (PullPrim::Lines, false),
        VK_PRIMITIVE_TOPOLOGY_LINE_STRIP => (PullPrim::LineStrip, false),
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST => (PullPrim::Triangles, false),
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP => (PullPrim::TriangleStrip, false),
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN => (PullPrim::TriangleFan, false),
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY => (PullPrim::Lines, true),
        VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY => (PullPrim::LineStrip, true),
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY => (PullPrim::Triangles, true),
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY => (PullPrim::TriangleStrip, true),
        _ => return None,
    })
}

impl Exec<'_> {
    /// Whether a query that has begun counts the primitives of vertex stream `stream`.
    pub(super) fn counts_stream(&self, stream: u32) -> bool {
        self.host_queries.iter().any(|q| q.stream == stream)
    }

    /// For each transform feedback buffer of `used`, the first one bound to the same WebGPU buffer (the others are not
    /// bound to a capture pass: WebGPU rejects two writable bindings of one buffer, so the pass writes through the first
    /// at the offsets the others were bound at).
    pub(super) fn xfb_alias(&self, used: &[u32]) -> Vec<u32> {
        let id = |b: u32| self.xfb_bound[b as usize].as_ref().and_then(|x| x.buffer.gpu());
        (0..XFB_BUFFERS as u32).map(|b| used.iter().copied().find(|&a| a <= b && used.contains(&b) && id(a).is_some() && id(a) == id(b)).unwrap_or(b)).collect()
    }

    /// Whether a query that has begun counts the primitives a draw makes (the mesh shader's are counted by a pass of its own).
    pub(super) fn counts_primitives(&self) -> bool {
        self.host_queries.iter().any(|q| match q.pool.kind {
            VK_QUERY_TYPE_PIPELINE_STATISTICS => q.pool.counts_statistic(5) || q.pool.counts_statistic(6),
            _ => true,
        })
    }

    /// Whether draws have primitives to count or capture.
    pub(super) fn xfb_counting(&self) -> bool {
        self.xfb.is_some() || !self.host_queries.is_empty()
    }

    /// `n` words at `offset` of `buffer` as they are at this point of the submission: the application's bytes when the
    /// GPU did not write them since, else read back (the commands so far run first).
    pub(super) fn read_words(&mut self, buffer: &Arc<Buffer>, offset: u64, n: usize) -> Option<Vec<u32>> {
        let decode = |b: &[u8]| -> Vec<u32> { b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
        if let Some(b) = buffer.host_bytes(offset, n * 4) {
            return Some(decode(&b));
        }
        let (gpu, offset) = match buffer.locate(offset, n as u64 * 4) {
            Some(part) => part,
            None => {
                let (proxy, at) = self.segment_stand_in(buffer, offset, n as u64 * 4)?;
                (proxy.gpu()?, at)
            }
        };
        let resume = self.flush_stream();
        let a = &self.dev.adapter;
        let rb = a.readback(&ReadSource::Buffer { buffer: gpu, offset, size: n as u64 * 4 });
        a.wait(rb.future, u64::MAX);
        let data = a.take_readback(rb.id);
        a.release_future(rb.future);
        if resume {
            self.resume_pass();
        }
        data.map(|d| decode(&d))
    }

    pub(super) fn bind_xfb(&mut self, first: u32, buffers: &[Option<(Arc<Buffer>, u64, u64)>]) {
        for (i, b) in buffers.iter().enumerate() {
            let at = first as usize + i;
            if at < XFB_BUFFERS {
                self.xfb_bound[at] = b.as_ref().map(|(buffer, offset, size)| XfbBinding { buffer: buffer.clone(), offset: *offset, size: *size });
            }
        }
    }

    /// `vkCmdBeginTransformFeedbackEXT`: capture starts where the counter buffers say (at the start of the bindings
    /// without one).
    pub(super) fn begin_xfb(&mut self, first_counter: u32, counters: &[Option<(Arc<Buffer>, u64)>]) {
        // (A binding in a buffer of several WebGPU buffers captures to a copy of its range, which goes back when the capture ends.)
        for at in 0..XFB_BUFFERS {
            let Some(b) = self.xfb_bound[at].clone().filter(|b| b.buffer.is_segmented()) else { continue };
            let len = if b.size == VK_WHOLE_SIZE { b.buffer.size.saturating_sub(b.offset) } else { b.size };
            let Some((proxy, start)) = self.segment_stand_in(&b.buffer, b.offset, len) else { continue };
            self.xfb_bound[at] = Some(XfbBinding { buffer: proxy.clone(), offset: start, size: len });
            self.xfb_split.push((at, b, proxy, start, len));
        }
        let mut written = [0u64; XFB_BUFFERS];
        for (i, c) in counters.iter().enumerate() {
            let at = first_counter as usize + i;
            if let (Some((buffer, offset)), true) = (c, at < XFB_BUFFERS) {
                written[at] = self.read_words(buffer, *offset, 1).map_or(0, |w| u64::from(w[0]));
            }
        }
        self.xfb = Some(XfbActive { written });
    }

    /// `vkCmdEndTransformFeedbackEXT`: the counter buffers get the bytes captured so far.
    pub(super) fn end_xfb(&mut self, first_counter: u32, counters: &[Option<(Arc<Buffer>, u64)>]) {
        let Some(active) = self.xfb.take() else { return };
        for (at, real, proxy, start, len) in std::mem::take(&mut self.xfb_split) {
            self.stream.end_pass();
            self.copy_buffer(&proxy, &real.buffer, &[VkBufferCopy { srcOffset: start, dstOffset: real.offset, size: len }]);
            self.xfb_bound[at] = Some(real);
        }
        for (i, c) in counters.iter().enumerate() {
            let at = first_counter as usize + i;
            if let (Some((buffer, offset)), true) = (c, at < XFB_BUFFERS) {
                let Some((gpu, local)) = buffer.locate(*offset, 4) else { continue };
                self.stream.upload_buffer(gpu, local, &(active.written[at] as u32).to_le_bytes());
                buffer.mark_gpu_written();
            }
        }
    }

    /// A counting query begins (`stream`: the vertex stream it counts).
    pub(super) fn begin_host_query(&mut self, pool: &Arc<QueryPool>, query: u32, stream: u32) {
        pool.reset(query, 1);
        self.host_queries.push(HostQuery { pool: pool.clone(), query, stream, first: 0, second: 0, stats: [0; STAT_BITS] });
        // The fragment shader invocations of a statistics query are the samples of an occlusion query that spans its passes.
        if pool.counts_statistic(STAT_FRAGMENT) {
            // (Counted by the fragment modules into the device's invocation counter: see `crate::exact_count`.)
            self.begin_invocation_count(pool, query);
            self.stats_fragments = Some((pool.clone(), query));
            self.restart_span();
        }
    }

    pub(super) fn end_host_query(&mut self, pool: &Arc<QueryPool>, query: u32) {
        let Some(i) = self.host_queries.iter().position(|q| Arc::ptr_eq(&q.pool, pool) && q.query == query) else { return };
        let q = self.host_queries.remove(i);
        if pool.kind != VK_QUERY_TYPE_PIPELINE_STATISTICS {
            pool.finish_counted(query, q.first, q.second);
        } else {
            if self.stats_fragments.take_if(|(p, n)| Arc::ptr_eq(p, pool) && *n == query).is_some() {
                self.restart_span();
            }
            if pool.counts_statistic(STAT_FRAGMENT) {
                self.end_invocation_count(pool, query);
            }
            pool.finish_stats(query, q.stats);
        }
        // A multiview subpass takes a query for each of its views; the first holds the count of them all.
        for extra in 1..self.subpass_views().map_or(1, |v| v.len() as u32) {
            pool.mark_zero(query + extra);
        }
    }

    /// Adds the primitives of a draw to the queries that count them.
    pub(super) fn count_primitives(&mut self, counts: &PrimitiveCounts) {
        let capturing = self.xfb.is_some();
        for q in &mut self.host_queries {
            let s = (q.stream as usize).min(3);
            match q.pool.kind {
                VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT => q.first += counts.generated[s],
                VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT => q.first += counts.mesh_primitives,
                VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT if capturing => {
                    q.first += counts.written[s];
                    q.second += counts.generated[s];
                }
                // The primitives that reach the clipper are what the last stage before the rasterizer emitted.
                VK_QUERY_TYPE_PIPELINE_STATISTICS => {
                    q.stats[3] += counts.gs_invocations;
                    q.stats[4] += counts.gs_primitives;
                    q.stats[5] += counts.generated[0];
                    q.stats[6] += counts.generated[0];
                    q.stats[9] += counts.tes_invocations;
                    q.stats[11] += counts.task_invocations;
                    q.stats[12] += counts.mesh_invocations;
                }
                _ => {}
            }
        }
    }

    /// A pipeline statistics query is active (draws count into it: see `count_input`).
    /// Whether a pipeline statistics query that counts fragment shader invocations runs (see `crate::exact_count`).
    pub(super) fn counting_invocations(&self) -> bool {
        self.host_queries.iter().any(|q| q.pool.counts_statistic(STAT_FRAGMENT) && q.pool.exact.is_some())
    }

    pub(super) fn statistics_queries_active(&self) -> bool {
        self.host_queries.iter().any(|q| q.pool.kind == VK_QUERY_TYPE_PIPELINE_STATISTICS)
    }

    /// Adds what the input assembler and the vertex stage processed for a draw to the statistics queries: the vertices
    /// it read, the primitives it assembled and the patches the tessellation control shader ran for.
    pub(super) fn count_input(&mut self, g: &Graphics, a: &TessArgs) {
        if self.inputs_counted || a.count == 0 || a.instances == 0 || !self.host_queries.iter().any(|q| q.pool.kind == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
            return;
        }
        let vertices = u64::from(a.count) * u64::from(a.instances);
        let (primitives, patches) = match plain_prim(self.effective_topology(g)) {
            Some((prim, adjacency)) => {
                let probe = XfbSpec { attribs: Vec::new(), slots: 0, index: IndexKind::None, prim, adjacency, first_vertex: false, alias: Vec::new() };
                (u64::from(probe.vertex_count(a.count) / probe.verts_per_prim()) * u64::from(a.instances), 0)
            }
            None => {
                let points = g.tess.as_ref().map_or(0, |t| if t.dynamic_patch_points { self.patch_points } else { t.patch_points });
                let patches = if points == 0 { 0 } else { u64::from(a.count / points) * u64::from(a.instances) };
                (patches, patches)
            }
        };
        for q in self.host_queries.iter_mut().filter(|q| q.pool.kind == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
            q.stats[0] += vertices;
            q.stats[1] += primitives;
            q.stats[2] += vertices;
            q.stats[8] += patches;
        }
    }

    /// Adds the invocations of a dispatch to the statistics queries.
    pub(super) fn count_compute(&mut self, invocations: u64) {
        for q in self.host_queries.iter_mut().filter(|q| q.pool.counts_statistic(10)) {
            q.stats[10] += invocations;
        }
    }

    /// Whether a query that has begun counts compute shader invocations.
    pub(super) fn counts_compute(&self) -> bool {
        self.host_queries.iter().any(|q| q.pool.counts_statistic(10))
    }

    /// A draw of vertices counted by a transform feedback buffer (`vkCmdDrawIndirectByteCountEXT`).
    pub(super) fn draw_byte_count(&mut self, instance_count: u32, first_instance: u32, counter: &Arc<Buffer>, counter_offset: u64, value_offset: u32, stride: u32) {
        let Some(words) = self.read_words(counter, counter_offset, 1) else { return };
        let count = words[0].saturating_sub(value_offset) / stride.max(1);
        self.direct_draw(count, instance_count, 0, first_instance);
    }

    /// Counts the primitives of the draw `a` of a pipeline without tessellation or geometry shader and, while transform
    /// feedback is active, captures their vertices. `false` when the draw cannot go on.
    pub(super) fn xfb_plain(&mut self, pipe: &Arc<Pipeline>, g: &Graphics, a: &TessArgs) -> bool {
        if a.count == 0 || a.instances == 0 {
            return true;
        }
        // (The indices of a draw with primitive restart were rewritten as the list of its primitives.)
        let topology = self.restart_list.map_or_else(|| self.effective_topology(g), |r| r.topology);
        let Some((prim, adjacency)) = plain_prim(topology) else { return true };
        let probe = XfbSpec { attribs: Vec::new(), slots: 0, index: IndexKind::None, prim, adjacency, first_vertex: false, alias: Vec::new() };
        let (per, per_instance) = (probe.verts_per_prim(), probe.vertex_count(a.count));
        let prims = u64::from(per_instance / per) * u64::from(a.instances);
        let mut counts = PrimitiveCounts::default();
        counts.generated[0] = prims;
        if self.xfb.is_some() && !g.xfb.as_ref().is_some_and(|l| l.has_stream(0)) {
            diag(&format!("transform feedback is active but the vertex stage captures nothing to stream 0 ({:?})", g.xfb));
        }
        if self.xfb.is_some() && g.xfb.as_ref().is_some_and(|l| l.has_stream(0)) && prims > 0 {
            match self.xfb_capture(pipe, g, a, prim, adjacency, per, per_instance, prims) {
                Some(written) => counts.written[0] = written,
                None => return false,
            }
        }
        self.count_primitives(&counts);
        true
    }

    /// Runs the capture pass of the draw `a` for as many primitives as the buffers hold; the primitives written.
    #[allow(clippy::too_many_arguments)]
    fn xfb_capture(&mut self, pipe: &Arc<Pipeline>, g: &Graphics, a: &TessArgs, prim: PullPrim, adjacency: bool, per: u32, per_instance: u32, prims: u64) -> Option<u64> {
        let source = g.pull.as_ref()?;
        let layout = g.xfb.as_ref()?;
        let used: Vec<usize> = (0..layout.strides.len().min(XFB_BUFFERS)).filter(|&b| layout.strides[b] > 0 && layout.streams[b] == 0).collect();
        let written = self.xfb.as_ref()?.written;
        // The primitives that fit in every buffer (a primitive is written whole or not at all).
        let mut fit = u64::MAX;
        for &b in &used {
            fit = fit.min(match &self.xfb_bound[b] {
                Some(bound) => bound.size.saturating_sub(written[b]) / u64::from(layout.strides[b]),
                None => 0,
            });
        }
        let fit_prims = fit / u64::from(per);
        let fits = prims.min(fit_prims);
        if fits == 0 {
            return Some(0);
        }
        let total = fits * u64::from(per);

        let fetch = match self.input(g) {
            Some(vi) => Fetch::new(&g.vs_inputs, &vi.bindings, &vi.attributes, &vi.divisors, self.dev.enabled.linear_srgb_vertices(), crate::tessellation::pull_slots(self.dev.adapter.limits())),
            None => Ok(Fetch::default()),
        };
        let fetch = fetch.ok()?;
        let inputs = self.pull_inputs(g.dynamic.vertex_stride, &fetch.attribs, &fetch.slots, a)?;
        let used_numbers: Vec<u32> = used.iter().map(|&b| b as u32).collect();
        let alias = self.xfb_alias(&used_numbers);
        let spec = XfbSpec { attribs: fetch.pulled.clone(), slots: fetch.slots.len() as u32, index: inputs.index.map_or(IndexKind::None, |i| i.1), prim, adjacency, first_vertex: self.dev.enabled.has_feature("transformFeedbackPreservesProvokingVertex") && !self.effective_provoking_last(g), alias: alias.clone() };
        let module = source.xfb(self.dev, &spec)?;
        let mut bases = [0u32; XFB_BUFFERS];
        for &b in &used {
            let bound = self.xfb_bound[b].as_ref()?;
            bases[b] = u32::try_from(bound.offset + written[b]).ok()?;
        }
        let pull = pull_uniform_for(
            &PullParams {
                first: a.first_vertex,
                count: a.count,
                index_offset: inputs.index.map_or(0, |i| i.2),
                base_vertex: a.vertex_offset,
                base_instance: a.first_instance,
                instances: a.instances,
                attribs: inputs.attribs,
                index_limit: inputs.index_limit,
            },
            per_instance,
            total,
            &bases,
        );
        let (pull_buf, pull_off) = self.stream.stage(&pull, 256);
        let buffer = |binding: u32, buffer: BufferId, offset: u64, size: Option<u64>| BindGroupEntry { binding, resource: BindingResource::Buffer { buffer, offset, size } };
        let mut entries = vec![buffer(extra::PULL, pull_buf, pull_off, Some(pull.len() as u64))];
        for (i, &b) in inputs.slot_buffers.iter().enumerate() {
            entries.push(buffer(extra::FIRST_SLOT + i as u32, b, 0, None));
        }
        if let Some((b, _, _)) = inputs.index {
            entries.push(buffer(extra::FIRST_SLOT + inputs.slot_buffers.len() as u32, b, 0, None));
        }
        for b in 0..layout.strides.len().min(XFB_BUFFERS) {
            if alias[b] != b as u32 {
                continue;
            }
            let gpu = match (used.contains(&b), &self.xfb_bound[b]) {
                (true, Some(bound)) => bound.buffer.gpu(),
                _ => None,
            };
            let gpu = gpu.unwrap_or_else(|| self.stream.temp_buffer("vk null transform feedback buffer", 256, buffer_usage::STORAGE));
            entries.push(buffer(extra::XFB_FIRST + b as u32, gpu, 0, None));
        }
        let group = self.extra_group(&module.bgl, entries);

        let mask = self.unfilterable_mask(pipe, 0);
        let bv = (mask != 0).then(|| pipe.binding_variant(mask));
        let groups: &[GroupSpec] = match &bv {
            Some(v) => &v.groups,
            None => &pipe.groups,
        };
        let (pipeline, stage) = module.pipeline(self.dev, source, mask, groups);
        self.stream.end_pass();
        self.stream.begin_compute_pass();
        self.stream.pass_command(Command::SetComputePipeline(pipeline.id()));
        if self.bind_groups(pipe, &stage, 0, false, super::ViewportXform::default()).is_none() {
            self.stream.end_pass();
            return None;
        }
        self.stream.pass_command(Command::SetBindGroup { index: source.extra_group, group, dynamic_offsets: Vec::new() });
        let (x, y) = grid(total.div_ceil(64));
        self.stream.pass_command(Command::Dispatch { x, y, z: 1 });
        self.stream.end_pass();

        let active = self.xfb.as_mut()?;
        for &b in &used {
            active.written[b] += total * u64::from(layout.strides[b]);
            if let Some(bound) = &self.xfb_bound[b] {
                bound.buffer.mark_gpu_written();
            }
        }
        Some(fits)
    }
}

impl Exec<'_> {
    /// Counts the primitives the tessellator generated for the draw whose passes `run` ran (for the queries that count them)
    /// and, while transform feedback is active, captures the outputs of the ones that fit the buffers. A prefix pass gives
    /// every patch the index of its first vertex, the evaluation shader runs again over the vertex slots of the patches and
    /// writes the captured outputs there, and the counts are read back (the commands so far run first: the parameters are
    /// staged again and the group of the evaluation stage made again for the draw). `false` when the draw cannot go on.
    pub(super) fn tess_feedback(&mut self, pipe: &Arc<Pipeline>, g: &Graphics, t: &Tessellation, run: &mut TessRun, params: &[u8]) -> bool {
        let layout = g.xfb.clone().filter(|l| l.has_stream(0));
        let used: Vec<u32> = layout.as_ref().map_or_else(Vec::new, |l| (0..l.strides.len().min(XFB_BUFFERS) as u32).filter(|&b| l.strides[b as usize] > 0 && l.streams[b as usize] == 0).collect());
        let alias = self.xfb_alias(&used);
        let Some(fb) = run.variant.feedback_passes(self.dev, t, &alias) else { return false };
        let total = run.total;
        let capturing = self.xfb.is_some() && fb.capture.is_some() && layout.is_some();
        let per = u64::from(fb.per);
        let mut room = 0u64;
        let mut bases = [0u32; 4];
        if let (true, Some(l)) = (capturing, layout.as_ref()) {
            room = u64::from(u32::MAX);
            let written = self.xfb.as_ref().map_or([0; XFB_BUFFERS], |x| x.written);
            for &b in &fb.buffers {
                let (stride, bound) = (u64::from(l.strides[b as usize]), self.xfb_bound[b as usize].as_ref());
                match bound {
                    Some(bound) if stride > 0 && bound.buffer.gpu().is_some() => {
                        room = room.min(bound.size.saturating_sub(written[b as usize]) / stride);
                        bases[b as usize] = ((bound.offset + written[b as usize]) / 4) as u32;
                    }
                    _ => room = 0,
                }
            }
            room = room / per * per;
        }
        let buffer = |binding: u32, buffer: BufferId, offset: u64, size: Option<u64>| BindGroupEntry { binding, resource: BindingResource::Buffer { buffer, offset, size } };
        let whole = |bytes: u64| Some(bytes.max(4).next_multiple_of(4));
        let pre = self.keep_buffer("vk tessellation feedback prefix", xfb_prefix_words(total) * 4, buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST);
        let header: Vec<u8> = [bases[0], bases[1], bases[2], bases[3], room as u32, 0, 0, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
        self.stream.upload_buffer(pre, 0, &header);
        let counter = self.stream.temp_buffer("vk tessellation feedback counter", 16, buffer_usage::STORAGE);
        let prefix_group = self.extra_group(
            &fb.prefix.bgl,
            vec![buffer(0, run.params.0, run.params.1, Some(run.params.2)), buffer(1, pre, 0, None), buffer(2, run.patch.0, 0, whole(run.patch.1)), buffer(3, counter, 0, None)],
        );
        self.stream.begin_compute_pass();
        self.stream.pass_command(Command::SetComputePipeline(fb.prefix.pipeline.id()));
        self.stream.pass_command(Command::SetBindGroup { index: 0, group: prefix_group, dynamic_offsets: Vec::new() });
        self.stream.pass_command(Command::Dispatch { x: 1, y: 1, z: 1 });
        let mut captured = Vec::new();
        if let (true, Some(capture)) = (room > 0, fb.capture.as_ref()) {
            let mut entries = vec![
                buffer(extra::TES_PARAMS, run.params.0, run.params.1, Some(run.params.2)),
                buffer(extra::TES_CP, run.cp.0, 0, whole(run.cp.1)),
                buffer(extra::TES_PATCH, run.patch.0, 0, whole(run.patch.1)),
                buffer(extra::TES_PRE, pre, 0, None),
            ];
            for &b in &fb.buffers {
                let Some(gpu) = self.xfb_bound[b as usize].as_ref().and_then(|x| x.buffer.gpu()) else { continue };
                if fb.primaries.contains(&b) {
                    entries.push(buffer(extra::XFB_FIRST + b, gpu, 0, None));
                }
                captured.push(b);
            }
            let group = self.extra_group(&capture.bgl, entries);
            self.stream.pass_command(Command::SetComputePipeline(capture.pipeline.id()));
            if self.bind_groups(pipe, &capture.groups, 0, false, super::ViewportXform::default()).is_none() {
                self.stream.end_pass();
                return false;
            }
            self.stream.pass_command(Command::SetBindGroup { index: t.extra_group, group, dynamic_offsets: Vec::new() });
            let (x, y) = grid((total * u64::from(fb.per_patch)).div_ceil(64));
            self.stream.pass_command(Command::Dispatch { x, y, z: 1 });
        }
        self.stream.end_pass();

        // The counts: the commands so far run first.
        self.flush_stream();
        let a = &self.dev.adapter;
        let rb = a.readback(&ReadSource::Buffer { buffer: pre, offset: (FEEDBACK_HEADER + total) * 4, size: 12 });
        a.wait(rb.future, u64::MAX);
        let data = a.take_readback(rb.id).unwrap_or_default();
        a.release_future(rb.future);
        let word = |i: usize| data.get(i * 4..i * 4 + 4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        let (generated, written) = (u64::from(word(1)), u64::from(word(2)));
        let mut counts = PrimitiveCounts::default();
        counts.generated[0] = generated;
        counts.tes_invocations = generated * per;
        if !captured.is_empty() {
            counts.written[0] = written;
            for &b in &captured {
                if let Some(active) = self.xfb.as_mut() {
                    active.written[b as usize] += written * per * layout.as_ref().map_or(0, |l| u64::from(l.strides[b as usize]));
                }
                if let Some(bound) = &self.xfb_bound[b as usize] {
                    bound.buffer.mark_gpu_written();
                }
            }
        }
        self.count_primitives(&counts);

        // The draw reads the parameters again: the arena the first ones were staged in was reset.
        let (params_buf, params_off) = self.stream.stage(params, 256);
        run.params = (params_buf, params_off, params.len() as u64);
        run.group = self.extra_group(
            &run.variant.eval_bgl,
            vec![
                buffer(extra::TES_PARAMS, params_buf, params_off, Some(params.len() as u64)),
                buffer(extra::TES_CP, run.cp.0, 0, whole(run.cp.1)),
                buffer(extra::TES_PATCH, run.patch.0, 0, whole(run.patch.1)),
            ],
        );
        true
    }
}
