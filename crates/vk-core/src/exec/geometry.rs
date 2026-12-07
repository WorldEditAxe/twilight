//! Draws with a geometry shader: the compute passes that run ahead of the draw (see [`crate::geometry`]).
//!
//! A draw is: the vertex shader over every vertex of the draw into a cache of records, then the geometry shader over every
//! invocation of every input primitive into vertex records and a list of the primitives it emitted, then the draw itself,
//! a pulled vertex stage that reads the records through that list.

use gpu::{BindGroupEntry, BindingResource};
use vk_shader::{extra, geometry_uniform, input_primitives, pull_uniform, GeometryDraw, GeometryParams, IndexKind, PullParams};

use super::pulled::{CaptureRun, PullInputs};
use super::xfb::{self, xfb_prefix_words, PrimitiveCounts};
use super::tess::{grid, TessArgs};
use super::*;
use crate::geometry::{Geometry, GeometryPass, TessFeed};
use crate::tessellation::Tessellation;
use crate::pipeline::Graphics;

/// The primitives a draw of the topology `t` makes a geometry shader read; `None` for patches.
fn draw_mode(t: VkPrimitiveTopology) -> Option<GeometryDraw> {
    Some(match t {
        VK_PRIMITIVE_TOPOLOGY_POINT_LIST => GeometryDraw::Points,
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST => GeometryDraw::Lines,
        VK_PRIMITIVE_TOPOLOGY_LINE_STRIP => GeometryDraw::LineStrip,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST => GeometryDraw::Triangles,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP => GeometryDraw::TriangleStrip,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN => GeometryDraw::TriangleFan,
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY => GeometryDraw::LinesAdjacency,
        VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY => GeometryDraw::LineStripAdjacency,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY => GeometryDraw::TrianglesAdjacency,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY => GeometryDraw::TriangleStripAdjacency,
        _ => return None,
    })
}

impl Exec<'_> {
    /// Runs the vertex and geometry passes of the draw `a` with the bound state; `None` when there is nothing to draw (or
    /// the state is not complete). Ends the open render pass: the caller resumes it.
    pub(super) fn geometry_passes(&mut self, pipe: &Arc<Pipeline>, g: &Graphics, ge: &Geometry, a: &TessArgs) -> Option<CaptureRun> {
        let Some(draw) = draw_mode(self.effective_topology(g)) else {
            diag("a geometry shader draws lists and strips, not patches");
            return None;
        };
        let prims = input_primitives(draw, a.count);
        if prims == 0 || a.instances == 0 {
            return None;
        }
        let l = ge.layout;
        let params = GeometryParams { count: a.count, prims, instances: a.instances, layout: l };
        let (cache_records, total) = (u64::from(a.count) * u64::from(a.instances), params.total());
        let cache_bytes = cache_records * u64::from(l.cache_stride) * 4;
        let record_bytes = params.records() * u64::from(l.record_stride) * 4;
        let index_bytes = params.index_words() * 4;
        let limits = self.dev.adapter.limits();
        if cache_bytes.max(record_bytes).max(index_bytes) > limits.max_storage_buffer_binding_size.min(limits.max_buffer_size) {
            // (Made again as draws of fewer instances: see `Exec::draw_cut`.)
            self.draw_too_big(cache_bytes.max(record_bytes).max(index_bytes), a.count, a.instances);
            return None;
        }

        let dynamic = self.dynamic_fetch(g, &ge.vs_inputs);
        let (fetch_attribs, fetch_slots) = match &dynamic {
            Some(f) => (&f.attribs[..], &f.slots[..]),
            None => (&ge.attribs[..], &ge.slots[..]),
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
        let mut uniform = geometry_uniform(&params);
        vk_shader::set_geometry_prim_base(&mut uniform, self.prim_base);
        let (pull_buf, pull_off) = self.stream.stage(&pull, 256);
        let (params_buf, params_off) = self.stream.stage(&uniform, 256);

        // The passes for the bound textures.
        let mask = self.unfilterable_mask(pipe, 0);
        let bv = (mask != 0).then(|| pipe.binding_variant(mask));
        let groups: &[GroupSpec] = match &bv {
            Some(v) => &v.groups,
            None => &pipe.groups,
        };
        let variant = ge.variant(self.dev, groups, mask);
        let cache_key = match &dynamic {
            Some(f) => ge.dynamic_cache(f, kind)?,
            None => GeometryPass::Cache(kind),
        };
        let cache_pass = variant.pass(self.dev, ge, cache_key)?;
        // The first vertex of a primitive provokes unless the pipeline says the last one does.
        let geometry_pass = variant.pass(self.dev, ge, GeometryPass::Geometry(draw, !self.effective_provoking_last(g), false))?;

        let usage = buffer_usage::STORAGE;
        let cache = self.stream.scratch_buffer("vk geometry vertex cache", cache_bytes.max(4), usage);
        let (records, list) = self.geometry_output_buffers(record_bytes, index_bytes);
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
        let geometry_group = self.extra_group(
            &geometry_pass.bgl,
            vec![
                buffer(extra::GS_PARAMS, params_buf, params_off, Some(uniform.len() as u64)),
                buffer(extra::GS_CACHE, cache, 0, whole(cache_bytes)),
                buffer(extra::GS_OUT, records, 0, whole(record_bytes)),
                buffer(extra::GS_IDX, list, 0, whole(index_bytes)),
            ],
        );

        // Vertex pass, then geometry pass, in one compute pass: WebGPU orders the dispatches of a pass.
        self.stream.end_pass();
        self.stream.begin_compute_pass();
        self.stream.pass_command(Command::SetComputePipeline(cache_pass.pipeline.id()));
        if self.bind_groups(pipe, &cache_pass.groups, 0, false, super::ViewportXform::default()).is_none() {
            self.stream.end_pass();
            return None;
        }
        self.stream.pass_command(Command::SetBindGroup { index: ge.extra_group, group: cache_group, dynamic_offsets: Vec::new() });
        let (x, y) = grid(cache_records.div_ceil(64));
        self.stream.pass_command(Command::Dispatch { x, y, z: 1 });
        // (The geometry pass binds the descriptors of its own stage.)
        self.stream.pass_command(Command::SetComputePipeline(geometry_pass.pipeline.id()));
        if self.bind_groups(pipe, &geometry_pass.groups, 0, false, super::ViewportXform::default()).is_none() {
            self.stream.end_pass();
            return None;
        }
        self.stream.pass_command(Command::SetBindGroup { index: ge.extra_group, group: geometry_group, dynamic_offsets: Vec::new() });
        let (x, y) = grid(total.div_ceil(64));
        self.stream.pass_command(Command::Dispatch { x, y, z: 1 });
        self.stream.end_pass();
        if self.xfb_counting() && !self.geometry_feedback(g, ge, &params, (params_buf, params_off), records, list) {
            return None;
        }

        // The draw: the list of the emitted primitives, read through the pulled vertex stage.
        let args = self.geometry_list(g, &params);
        Some(CaptureRun { cache: records, list: Some((list, args)), draw: None, bytes: record_bytes.max(4) })
    }
}

impl Exec<'_> {
    /// Runs the passes of the draw `a` of a pipeline with tessellation and a geometry shader: the vertex and control passes
    /// of the tessellation, the evaluation shader over every vertex slot of every patch, then the geometry shader over the
    /// primitives of those vertices. `None` when there is nothing to draw. Ends the open render pass: the caller resumes it.
    pub(super) fn tess_geometry_passes(&mut self, pipe: &Arc<Pipeline>, g: &Graphics, t: &Tessellation, ge: &Geometry, feed: &TessFeed, a: &TessArgs) -> Option<CaptureRun> {
        let run = self.tess_passes(pipe, g, t, a, true)?;
        let l = ge.layout;
        let slots = run.total * u64::from(run.per_patch);
        let verts_per_prim = u64::from(t.layout.verts_per_prim.max(1));
        let params = GeometryParams { count: slots as u32, prims: (slots / verts_per_prim) as u32, instances: 1, layout: l };
        let (cache_bytes, record_bytes, index_bytes) = (slots * u64::from(l.cache_stride) * 4, params.records() * u64::from(l.record_stride) * 4, params.index_words() * 4);
        let limits = self.dev.adapter.limits();
        if cache_bytes.max(record_bytes).max(index_bytes) > limits.max_storage_buffer_binding_size.min(limits.max_buffer_size) || slots > u64::from(u32::MAX) {
            // (Made again as draws of fewer instances: see `Exec::draw_cut`.)
            self.draw_too_big(cache_bytes.max(record_bytes).max(index_bytes).max(slots.saturating_mul(4)), a.count, a.instances);
            return None;
        }
        let uniform = geometry_uniform(&params);
        let (params_buf, params_off) = self.stream.stage(&uniform, 256);

        // The passes for the bound textures (the tessellation passes ran with the same groups).
        let bv = (run.mask != 0).then(|| pipe.binding_variant(run.mask));
        let groups: &[GroupSpec] = match &bv {
            Some(v) => &v.groups,
            None => &pipe.groups,
        };
        let variant = ge.variant(self.dev, groups, run.mask);
        let capture_pass = variant.pass(self.dev, ge, GeometryPass::Capture)?;
        // The tessellator generates OpenGL's winding; the upper left domain origin reverses it.
        let upper_left = if t.dynamic_domain_origin { self.domain_upper_left } else { t.upper_left };
        let reverse = upper_left && feed.draw == GeometryDraw::Triangles;
        let geometry_pass = variant.pass(self.dev, ge, GeometryPass::Geometry(feed.draw, !self.effective_provoking_last(g), reverse))?;

        let usage = buffer_usage::STORAGE;
        let cache = self.stream.scratch_buffer("vk tessellation geometry cache", cache_bytes.max(4), usage);
        let (records, list) = self.geometry_output_buffers(record_bytes, index_bytes);
        let buffer = |binding: u32, buffer: BufferId, offset: u64, size: Option<u64>| BindGroupEntry { binding, resource: BindingResource::Buffer { buffer, offset, size } };
        let whole = |bytes: u64| Some(bytes.max(4).next_multiple_of(4));

        let capture_group = self.extra_group(
            &capture_pass.bgl,
            vec![
                buffer(extra::TES_PARAMS, run.params.0, run.params.1, Some(run.params.2)),
                buffer(extra::TES_CP, run.cp.0, 0, whole(run.cp.1)),
                buffer(extra::TES_PATCH, run.patch.0, 0, whole(run.patch.1)),
                buffer(extra::TES_OUT, cache, 0, whole(cache_bytes)),
            ],
        );
        let geometry_group = self.extra_group(
            &geometry_pass.bgl,
            vec![
                buffer(extra::GS_PARAMS, params_buf, params_off, Some(uniform.len() as u64)),
                buffer(extra::GS_CACHE, cache, 0, whole(cache_bytes)),
                buffer(extra::GS_OUT, records, 0, whole(record_bytes)),
                buffer(extra::GS_IDX, list, 0, whole(index_bytes)),
            ],
        );

        // Evaluation pass, then geometry pass, in one compute pass: WebGPU orders the dispatches of a pass.
        self.stream.begin_compute_pass();
        self.stream.pass_command(Command::SetComputePipeline(capture_pass.pipeline.id()));
        if self.bind_groups(pipe, &capture_pass.groups, 0, false, super::ViewportXform::default()).is_none() {
            self.stream.end_pass();
            return None;
        }
        self.stream.pass_command(Command::SetBindGroup { index: ge.extra_group, group: capture_group, dynamic_offsets: Vec::new() });
        let (x, y) = grid(slots.div_ceil(64));
        self.stream.pass_command(Command::Dispatch { x, y, z: 1 });
        self.stream.pass_command(Command::SetComputePipeline(geometry_pass.pipeline.id()));
        if self.bind_groups(pipe, &geometry_pass.groups, 0, false, super::ViewportXform::default()).is_none() {
            self.stream.end_pass();
            return None;
        }
        self.stream.pass_command(Command::SetBindGroup { index: ge.extra_group, group: geometry_group, dynamic_offsets: Vec::new() });
        let (x, y) = grid(params.total().div_ceil(64));
        self.stream.pass_command(Command::Dispatch { x, y, z: 1 });
        self.stream.end_pass();
        if self.xfb_counting() && !self.geometry_feedback(g, ge, &params, (params_buf, params_off), records, list) {
            return None;
        }

        let args = self.geometry_list(g, &params);
        Some(CaptureRun { cache: records, list: Some((list, args)), draw: None, bytes: record_bytes.max(4) })
    }

    /// The draw of the list the geometry shader made of the vertex stream the pipeline rasterizes.
    fn geometry_list(&self, g: &Graphics, params: &GeometryParams) -> TessArgs {
        let stream = if g.dynamic.raster_stream { self.dynamic.raster_stream.unwrap_or(g.raster_stream) } else { g.raster_stream };
        // (A stream the shader never emits to has nothing to rasterize.)
        let emitted = stream < params.layout.facts.streams;
        let stream = stream.min(params.layout.facts.streams.saturating_sub(1));
        TessArgs { indexed: true, count: if emitted { params.indices() as u32 } else { 0 }, instances: 1, first_vertex: 0, first_instance: 0, first_index: params.stream_base(stream) as u32, vertex_offset: 0 }
    }
}

impl Exec<'_> {
    /// Runs the evaluation shader of the draw `a` of a tessellated pipeline as a compute pass writing a vertex record for
    /// every vertex slot of every patch (after the vertex and control passes of the tessellation), for the draws the
    /// evaluation shader cannot be the vertex stage of. `None` when there is nothing to draw. Ends the open render pass:
    /// the caller resumes it.
    pub(super) fn tess_records_passes(&mut self, pipe: &Arc<Pipeline>, g: &Graphics, t: &Tessellation, a: &TessArgs) -> Option<CaptureRun> {
        let run = self.tess_passes(pipe, g, t, a, true)?;
        let bv = (run.mask != 0).then(|| pipe.binding_variant(run.mask));
        let groups: &[GroupSpec] = match &bv {
            Some(v) => &v.groups,
            None => &pipe.groups,
        };
        let (pass, records) = t.variant(self.dev, run.mask, groups).records_pass(self.dev, t)?;
        let slots = run.total * u64::from(run.per_patch);
        let bytes = slots * u64::from(records.record_words) * 4;
        let limits = self.dev.adapter.limits();
        if bytes > limits.max_storage_buffer_binding_size.min(limits.max_buffer_size) || slots > u64::from(u32::MAX) {
            // (Made again as draws of fewer instances: see `Exec::draw_cut`.)
            self.draw_too_big(bytes.max(slots.saturating_mul(4)), a.count, a.instances);
            return None;
        }
        let cache = self.stream.scratch_buffer("vk tessellation vertex records", bytes.max(4), buffer_usage::STORAGE);
        let buffer = |binding: u32, buffer: BufferId, offset: u64, size: Option<u64>| BindGroupEntry { binding, resource: BindingResource::Buffer { buffer, offset, size } };
        let whole = |bytes: u64| Some(bytes.max(4).next_multiple_of(4));
        let group = self.extra_group(
            &pass.bgl,
            vec![
                buffer(extra::TES_PARAMS, run.params.0, run.params.1, Some(run.params.2)),
                buffer(extra::TES_CP, run.cp.0, 0, whole(run.cp.1)),
                buffer(extra::TES_PATCH, run.patch.0, 0, whole(run.patch.1)),
                buffer(extra::TES_OUT, cache, 0, whole(bytes)),
            ],
        );
        self.stream.begin_compute_pass();
        self.stream.pass_command(Command::SetComputePipeline(pass.pipeline.id()));
        if self.bind_groups(pipe, &pass.groups, 0, false, super::ViewportXform::default()).is_none() {
            self.stream.end_pass();
            return None;
        }
        self.stream.pass_command(Command::SetBindGroup { index: t.extra_group, group, dynamic_offsets: Vec::new() });
        let (x, y) = grid(slots.div_ceil(64));
        self.stream.pass_command(Command::Dispatch { x, y, z: 1 });
        self.stream.end_pass();
        // The draw is the records in their order (the slots of every patch instance, one instance).
        let draw = TessArgs { indexed: false, count: slots as u32, instances: 1, first_vertex: 0, first_instance: 0, first_index: 0, vertex_offset: 0 };
        Some(CaptureRun { cache, list: None, draw: Some(draw), bytes: bytes.max(4) })
    }
}

impl Exec<'_> {
    /// The buffers a geometry shader writes (the vertex records and the index lists). The draw reads them after the
    /// counting of its primitives, which submits the commands recorded so far, so they are not scratch then.
    fn geometry_output_buffers(&mut self, record_bytes: u64, index_bytes: u64) -> (BufferId, BufferId) {
        let usage = buffer_usage::STORAGE;
        if self.xfb_counting() {
            (self.keep_buffer("vk geometry records", record_bytes, usage), self.keep_buffer("vk geometry indices", index_bytes, usage))
        } else {
            (self.stream.scratch_buffer("vk geometry records", record_bytes.max(4), usage), self.stream.scratch_buffer("vk geometry indices", index_bytes.max(4), usage))
        }
    }

    /// Counts the primitives the geometry shader emitted to each vertex stream (for the queries that count them) and,
    /// while transform feedback is active, captures the outputs of the ones that fit the buffers. The passes run after the
    /// geometry pass, the counts are read back (the commands so far run first). `false` when the draw cannot go on.
    fn geometry_feedback(&mut self, g: &Graphics, ge: &Geometry, params: &GeometryParams, params_at: (BufferId, u64), records: BufferId, list: BufferId) -> bool {
        let streams = params.layout.facts.streams;
        let total = params.total();
        let capturing = self.xfb.is_some();
        let layout = g.xfb.clone();
        let wanted: Vec<u32> = (0..streams).filter(|&s| self.counts_stream(s) || (capturing && layout.as_ref().is_some_and(|l| l.has_stream(s)))).collect();
        if wanted.is_empty() {
            return true;
        }
        let buffer = |binding: u32, buffer: BufferId, offset: u64, size: Option<u64>| BindGroupEntry { binding, resource: BindingResource::Buffer { buffer, offset, size } };
        // What each stream's passes need: the vertices its buffers have room for, and the prefix buffer (with its header).
        let mut plans = Vec::new();
        for &s in &wanted {
            let used: Vec<u32> = layout.as_ref().map_or_else(Vec::new, |l| (0..l.strides.len().min(xfb::XFB_BUFFERS) as u32).filter(|&b| l.strides[b as usize] > 0 && l.streams[b as usize] == s).collect());
            let alias = self.xfb_alias(&used);
            let Some(fb) = ge.feedback(self.dev, s, &alias) else { return false };
            let per = u64::from(fb.per);
            let mut room = u64::from(u32::MAX);
            let mut bases = [0u32; 4];
            if let (true, Some(l)) = (capturing && fb.capture.is_some(), layout.as_ref()) {
                let written = self.xfb.as_ref().map_or([0; xfb::XFB_BUFFERS], |x| x.written);
                for &b in &fb.buffers {
                    let (stride, bound) = (u64::from(l.strides[b as usize]), self.xfb_bound[b as usize].as_ref());
                    match bound {
                        Some(bound) if stride > 0 => {
                            room = room.min(bound.size.saturating_sub(written[b as usize]) / stride);
                            bases[b as usize] = ((bound.offset + written[b as usize]) / 4) as u32;
                        }
                        _ => room = 0,
                    }
                }
                room = room / per * per;
            } else {
                room = 0;
            }
            let pre = self.keep_buffer("vk geometry feedback prefix", xfb_prefix_words(total) * 4, buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST);
            let header: Vec<u8> = [bases[0], bases[1], bases[2], bases[3], room as u32, 0, 0, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
            self.stream.upload_buffer(pre, 0, &header);
            plans.push((s, fb, room, pre));
        }

        self.stream.begin_compute_pass();
        let mut pre_buffers: Vec<(u32, BufferId, u32, Vec<u32>)> = Vec::new();
        for (s, fb, room, pre) in plans {
            let per = u64::from(fb.per);
            let idx_at = params.stream_base(s) * 4;
            let idx_bytes = (total * u64::from(fb.ipi) * 4).max(4);
            let counter = self.stream.temp_buffer("vk geometry feedback counter", 16, buffer_usage::STORAGE);
            let prefix_group = self.extra_group(
                &fb.prefix.bgl,
                vec![buffer(0, params_at.0, params_at.1, Some(48)), buffer(1, list, idx_at, Some(idx_bytes)), buffer(2, pre, 0, None), buffer(3, counter, 0, None)],
            );
            self.stream.pass_command(Command::SetComputePipeline(fb.prefix.pipeline.id()));
            self.stream.pass_command(Command::SetBindGroup { index: 0, group: prefix_group, dynamic_offsets: Vec::new() });
            self.stream.pass_command(Command::Dispatch { x: 1, y: 1, z: 1 });
            let mut captured = Vec::new();
            if let (true, Some(capture)) = (capturing && room > 0, fb.capture.as_ref()) {
                let mut entries =
                    vec![buffer(0, params_at.0, params_at.1, Some(48)), buffer(1, list, idx_at, Some(idx_bytes)), buffer(2, records, 0, None), buffer(3, pre, 0, None)];
                for &b in &fb.buffers {
                    let Some(gpu) = self.xfb_bound[b as usize].as_ref().and_then(|x| x.buffer.gpu()) else { continue };
                    if fb.primaries.contains(&b) {
                        entries.push(buffer(4 + b, gpu, 0, None));
                    }
                    captured.push(b);
                }
                let group = self.extra_group(&capture.bgl, entries);
                self.stream.pass_command(Command::SetComputePipeline(capture.pipeline.id()));
                self.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
                let (x, y) = grid((total * (u64::from(fb.ipi) / per).max(1)).div_ceil(64));
                self.stream.pass_command(Command::Dispatch { x, y, z: 1 });
            }
            pre_buffers.push((s, pre, fb.per, captured));
        }
        self.stream.end_pass();

        // The counts: the commands so far run first (the render pass the caller resumes is not open).
        self.flush_stream();
        let mut counts = PrimitiveCounts { gs_invocations: total, ..PrimitiveCounts::default() };
        for (s, pre, per, captured) in pre_buffers {
            let a = &self.dev.adapter;
            let rb = a.readback(&ReadSource::Buffer { buffer: pre, offset: (xfb::FEEDBACK_HEADER + total) * 4, size: 16 });
            a.wait(rb.future, u64::MAX);
            let data = a.take_readback(rb.id).unwrap_or_default();
            a.release_future(rb.future);
            let word = |i: usize| data.get(i * 4..i * 4 + 4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            let (generated, written) = (u64::from(word(0)), u64::from(word(2)));
            counts.generated[s as usize] = generated;
            counts.gs_primitives += generated;
            if !captured.is_empty() {
                counts.written[s as usize] = written;
                for &b in &captured {
                    if let Some(active) = self.xfb.as_mut() {
                        active.written[b as usize] += written * u64::from(per) * layout.as_ref().map_or(0, |l| u64::from(l.strides[b as usize]));
                    }
                    if let Some(bound) = &self.xfb_bound[b as usize] {
                        bound.buffer.mark_gpu_written();
                    }
                }
            }
        }
        self.count_primitives(&counts);
        true
    }
}
