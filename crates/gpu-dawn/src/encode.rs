//! Submission: queue writes, then a [`gpu::CommandList`] replayed into ordered Dawn command buffers.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::ptr::{null, null_mut};

use gpu::*;

use crate::convert::*;
use crate::ffi::*;
use crate::tables::Inner;

/// The pass encoder commands currently go to.
enum Pass {
    None,
    Render(WGPURenderPassEncoder),
    Compute(WGPUComputePassEncoder),
}

impl Inner {
    /// `queue.writeBuffer`.
    pub fn write_buffer(&mut self, buffer: BufferId, offset: u64, data: &[u8]) {
        crate::create::note_event("write_buffer");
        let b = self.tables.buffers.ptr(buffer.0);
        if b.is_null() {
            self.bad_handle("write_buffer: unknown buffer");
            return;
        }
        if data.is_empty() {
            return;
        }
        // A large write, and every write while staged ones wait (the order of queue operations), is staged (see `upload`).
        #[cfg(not(feature = "browser"))]
        if data.len() >= crate::upload::STAGE_MIN || self.uploads.pending() {
            // SAFETY: device, instance and buffer are live (main lock held).
            if unsafe { self.uploads.stage(self.device, self.instance, b, offset, data) } {
                return;
            }
            self.submit_uploads();
        }
        // SAFETY: queue and buffer are live (main lock held); `data` is readable for its length.
        unsafe { wgpuQueueWriteBuffer(self.queue, b, offset, data.as_ptr() as *const c_void, data.len()) };
    }

    /// Submits the staged writes now (before a queue operation that does not go through [`Inner::queue_submit`]).
    pub(crate) fn submit_uploads(&mut self) {
        #[cfg(not(feature = "browser"))]
        // SAFETY: device and queue are live (main lock held); every destination of a staged copy is live (a buffer is released
        // only after this ran); the command buffer is submitted once and released.
        unsafe {
            if let Some(up) = self.uploads.take_command_buffer(self.device) {
                wgpuQueueSubmit(self.queue, 1, &up);
                wgpuCommandBufferRelease(up);
                self.uploads.submitted();
            }
        }
    }

    /// Submits `cb` (and releases it), after the staged writes. `errors_before`: the error count before `cb` was encoded; when it
    /// grew, `cb` may be invalid and goes alone (an invalid command buffer fails its whole `queue.submit`, and the writes are
    /// queue operations of their own).
    pub(crate) fn queue_submit(&mut self, cb: WGPUCommandBuffer, errors_before: u64) {
        // SAFETY: as in `submit_uploads`; `cb` is a finished command buffer of this device, submitted once and released.
        unsafe {
            #[cfg(not(feature = "browser"))]
            if let Some(up) = self.uploads.take_command_buffer(self.device) {
                if self.shared.reported() == errors_before {
                    let both = [up, cb];
                    wgpuQueueSubmit(self.queue, 2, both.as_ptr());
                } else {
                    wgpuQueueSubmit(self.queue, 1, &up);
                    wgpuQueueSubmit(self.queue, 1, &cb);
                }
                wgpuCommandBufferRelease(up);
                wgpuCommandBufferRelease(cb);
                self.uploads.submitted();
                return;
            }
            let _ = errors_before;
            wgpuQueueSubmit(self.queue, 1, &cb);
            wgpuCommandBufferRelease(cb);
        }
    }

    /// Executes `cmds`: its writes in order, then ordered command buffers with its commands.
    pub fn submit(&mut self, cmds: &CommandList) -> SubmissionId {
        crate::create::note_event("submit");
        for w in &cmds.writes {
            self.write_buffer(w.buffer, w.offset, &w.data);
        }
        if !cmds.commands.is_empty() {
            if self.split_interleaved_texture_copies {
                // NVIDIA Vulkan can lose an uploaded image when another image is
                // uploaded before copying the first image back to a buffer in
                // the same command buffer, and it can lose what a texture-to-buffer
                // copy wrote when other images are uploaded before the buffer is
                // copied into a texture. A queue boundary preserves the data
                // without waiting for the GPU or changing command order.
                let mut uploaded = HashSet::new();
                let mut last_upload = None;
                // Buffers written by a texture-to-buffer copy of this segment, with the number of uploads before it.
                let mut written: HashMap<BufferId, usize> = HashMap::new();
                let mut uploads = 0usize;
                let mut start = 0;
                for (i, command) in cmds.commands.iter().enumerate() {
                    let split = match command {
                        Command::CopyBufferToTexture { src, .. } => {
                            written.get(&src.buffer).is_some_and(|&n| uploads > n)
                        }
                        Command::CopyTextureToBuffer { src, .. } => {
                            uploaded.contains(&src.texture) && last_upload != Some(src.texture)
                        }
                        _ => false,
                    };
                    if split {
                        self.submit_commands(&cmds.commands[start..i]);
                        start = i;
                        uploaded.clear();
                        last_upload = None;
                        written.clear();
                        uploads = 0;
                    }
                    match command {
                        Command::CopyBufferToTexture { dst, .. } => {
                            uploaded.insert(dst.texture);
                            last_upload = Some(dst.texture);
                            uploads += 1;
                        }
                        Command::CopyTextureToBuffer { dst, .. } => {
                            written.insert(dst.buffer, uploads);
                        }
                        _ => {}
                    }
                }
                self.submit_commands(&cmds.commands[start..]);
            } else {
                self.submit_commands(&cmds.commands);
            }
        }
        self.submissions += 1;
        SubmissionId(self.submissions)
    }

    fn submit_commands(&mut self, commands: &[Command]) {
        #[cfg(not(feature = "browser"))]
        if let Some(parts) = crate::futures::sync_submit_parts(commands) {
            for part in parts {
                self.submit_commands(part);
            }
            return;
        }
        crate::create::note_event("command buffer");
        let errors_before = self.shared.reported();
        #[cfg(not(feature = "browser"))]
        let mut batch = self.gpu_profiler.as_mut().and_then(|p| p.begin(self.device, self.instance, commands));
        #[cfg(not(feature = "browser"))]
        let encode_start = batch.as_ref().map(|_| std::time::Instant::now());
        // SAFETY: the device and queue are live; the encoder is finished and released here; the command buffer is
        // submitted once and released.
        unsafe {
            let enc = wgpuDeviceCreateCommandEncoder(self.device, null());
            #[cfg(not(feature = "browser"))]
            if let Some(batch) = &batch {
                batch.start(enc);
            }
            self.replay(enc, commands, #[cfg(not(feature = "browser"))] batch.as_mut());
            #[cfg(not(feature = "browser"))]
            if let Some(batch) = &batch {
                batch.resolve(enc);
            }
            let cb = wgpuCommandEncoderFinish(enc, null());
            wgpuCommandEncoderRelease(enc);
            #[cfg(not(feature = "browser"))]
            let encode_ns = encode_start.map_or(0, |start| start.elapsed().as_nanos());
            #[cfg(not(feature = "browser"))]
            let submit_start = batch.as_ref().map(|_| std::time::Instant::now());
            self.queue_submit(cb, errors_before);
            #[cfg(not(feature = "browser"))]
            let submit_ns = submit_start.map_or(0, |start| start.elapsed().as_nanos());
            #[cfg(not(feature = "browser"))]
            if let (Some(profiler), Some(batch)) = (&mut self.gpu_profiler, batch) {
                profiler.submitted(batch, encode_ns, submit_ns);
            }
        }
        #[cfg(not(feature = "browser"))]
        self.sync_submit_check(commands);
    }

    /// Records `commands` into `enc`; commands naming unknown objects are skipped and reported.
    ///
    /// # Safety
    /// `enc` is a live command encoder of this device, with no open pass.
    unsafe fn replay(
        &self,
        enc: WGPUCommandEncoder,
        commands: &[Command],
        #[cfg(not(feature = "browser"))] mut profile: Option<&mut crate::profile::Batch>,
    ) {
        let t = &self.tables;
        let mut pass = Pass::None;
        let mut st = gpu::PassState::default();
        let mut redundant = 0u32;
        for c in commands {
            // A command that sets what the open pass already has is dropped (see `gpu::PassState`).
            let skip = st.redundant(c);
            if skip {
                redundant += 1;
                continue;
            }
            // SAFETY: `enc` and the pass encoders are live; every object pointer comes from
            // the tables under the main lock and is checked non-null before use.
            unsafe {
                match c {
                    Command::BeginRenderPass(d) => {
                        self.end_pass(&mut pass);
                        #[cfg(not(feature = "browser"))]
                        let timestamps = profile.as_mut().and_then(|p| p.next_pass());
                        #[cfg(feature = "browser")]
                        let timestamps = None;
                        pass = self.begin_render_pass(enc, d, timestamps.as_ref());
                        if matches!(pass, Pass::None) {
                            st.pass_failed();
                        }
                    }
                    Command::BeginComputePass => {
                        self.end_pass(&mut pass);
                        #[cfg(not(feature = "browser"))]
                        let timestamps = profile.as_mut().and_then(|p| p.next_pass());
                        #[cfg(feature = "browser")]
                        let timestamps = None;
                        let mut desc: WGPUComputePassDescriptor = zeroed();
                        desc.timestampWrites = timestamps.as_ref().map_or(null(), |t| t as *const _);
                        pass = Pass::Compute(wgpuCommandEncoderBeginComputePass(enc, &desc));
                    }
                    Command::EndRenderPass | Command::EndComputePass => self.end_pass(&mut pass),
                    Command::SetRenderPipeline(p) => {
                        let p = t.render_pipelines.pipeline(p.0);
                        match &pass {
                            Pass::Render(r) if !p.is_null() => wgpuRenderPassEncoderSetPipeline(*r, p),
                            _ => self.skipped("SetRenderPipeline"),
                        }
                    }
                    Command::SetComputePipeline(p) => {
                        let p = t.compute_pipelines.pipeline(p.0);
                        match &pass {
                            Pass::Compute(r) if !p.is_null() => wgpuComputePassEncoderSetPipeline(*r, p),
                            _ => self.skipped("SetComputePipeline"),
                        }
                    }
                    Command::SetBindGroup { index, group, dynamic_offsets } => {
                        let g = t.bind_groups.ptr(group.0);
                        let offs = if dynamic_offsets.is_empty() { null() } else { dynamic_offsets.as_ptr() };
                        match &pass {
                            Pass::Render(r) if !g.is_null() => {
                                wgpuRenderPassEncoderSetBindGroup(*r, *index, g, dynamic_offsets.len(), offs)
                            }
                            Pass::Compute(r) if !g.is_null() => {
                                wgpuComputePassEncoderSetBindGroup(*r, *index, g, dynamic_offsets.len(), offs)
                            }
                            _ => self.skipped("SetBindGroup"),
                        }
                    }
                    Command::SetViewport { x, y, width, height, min_depth, max_depth } => {
                        if let Pass::Render(r) = &pass {
                            wgpuRenderPassEncoderSetViewport(*r, *x, *y, *width, *height, *min_depth, *max_depth);
                        }
                    }
                    Command::SetScissorRect { x, y, width, height } => {
                        if let Pass::Render(r) = &pass {
                            wgpuRenderPassEncoderSetScissorRect(*r, *x, *y, *width, *height);
                        }
                    }
                    Command::SetStencilReference(v) => {
                        if let Pass::Render(r) = &pass {
                            wgpuRenderPassEncoderSetStencilReference(*r, *v);
                        }
                    }
                    Command::SetBlendConstant(col) => {
                        if let Pass::Render(r) = &pass {
                            let col = color(*col);
                            wgpuRenderPassEncoderSetBlendConstant(*r, &col);
                        }
                    }
                    Command::SetVertexBuffer { slot, buffer, offset, size } => {
                        let b = t.buffers.ptr(buffer.0);
                        match &pass {
                            Pass::Render(r) if !b.is_null() => {
                                wgpuRenderPassEncoderSetVertexBuffer(*r, *slot, b, *offset, whole_size(*size))
                            }
                            _ => self.skipped("SetVertexBuffer"),
                        }
                    }
                    Command::SetIndexBuffer { buffer, format, offset, size } => {
                        let b = t.buffers.ptr(buffer.0);
                        match &pass {
                            Pass::Render(r) if !b.is_null() => wgpuRenderPassEncoderSetIndexBuffer(
                                *r,
                                b,
                                index_format(*format),
                                *offset,
                                whole_size(*size),
                            ),
                            _ => self.skipped("SetIndexBuffer"),
                        }
                    }
                    Command::Draw { vertex_count, instance_count, first_vertex, first_instance } => {
                        if let Pass::Render(r) = &pass {
                            wgpuRenderPassEncoderDraw(*r, *vertex_count, *instance_count, *first_vertex, *first_instance);
                        }
                    }
                    Command::DrawIndexed { index_count, instance_count, first_index, base_vertex, first_instance } => {
                        if let Pass::Render(r) = &pass {
                            wgpuRenderPassEncoderDrawIndexed(
                                *r,
                                *index_count,
                                *instance_count,
                                *first_index,
                                *base_vertex,
                                *first_instance,
                            );
                        }
                    }
                    Command::Dispatch { x, y, z } => {
                        if let Pass::Compute(r) = &pass {
                            wgpuComputePassEncoderDispatchWorkgroups(*r, *x, *y, *z);
                        }
                    }
                    Command::DrawIndirect { buffer, offset } => {
                        let b = t.buffers.ptr(buffer.0);
                        match &pass {
                            Pass::Render(r) if !b.is_null() => wgpuRenderPassEncoderDrawIndirect(*r, b, *offset),
                            _ => self.skipped("DrawIndirect"),
                        }
                    }
                    Command::DrawIndexedIndirect { buffer, offset } => {
                        let b = t.buffers.ptr(buffer.0);
                        match &pass {
                            Pass::Render(r) if !b.is_null() => wgpuRenderPassEncoderDrawIndexedIndirect(*r, b, *offset),
                            _ => self.skipped("DrawIndexedIndirect"),
                        }
                    }
                    Command::DispatchIndirect { buffer, offset } => {
                        let b = t.buffers.ptr(buffer.0);
                        match &pass {
                            Pass::Compute(r) if !b.is_null() => {
                                wgpuComputePassEncoderDispatchWorkgroupsIndirect(*r, b, *offset)
                            }
                            _ => self.skipped("DispatchIndirect"),
                        }
                    }
                    Command::BeginOcclusionQuery(i) => {
                        if let Pass::Render(r) = &pass {
                            wgpuRenderPassEncoderBeginOcclusionQuery(*r, *i);
                        }
                    }
                    Command::EndOcclusionQuery => {
                        if let Pass::Render(r) = &pass {
                            wgpuRenderPassEncoderEndOcclusionQuery(*r);
                        }
                    }
                    Command::ResolveQuerySet { set, first, count, dst, dst_offset } => {
                        let (q, b) = (t.query_sets.ptr(set.0), t.buffers.ptr(dst.0));
                        if q.is_null() || b.is_null() {
                            self.skipped("ResolveQuerySet");
                        } else {
                            wgpuCommandEncoderResolveQuerySet(enc, q, *first, *count, b, *dst_offset);
                        }
                    }
                    Command::WriteTimestamp { set, index } => {
                        let q = t.query_sets.ptr(set.0);
                        if q.is_null() {
                            self.skipped("WriteTimestamp");
                        } else {
                            // The timestamp is written at the beginning of an empty compute pass.
                            let writes = WGPUPassTimestampWrites {
                                nextInChain: null_mut(),
                                querySet: q,
                                beginningOfPassWriteIndex: *index,
                                endOfPassWriteIndex: WGPU_QUERY_SET_INDEX_UNDEFINED,
                            };
                            let mut desc: WGPUComputePassDescriptor = zeroed();
                            desc.timestampWrites = &writes;
                            let mut empty = Pass::Compute(wgpuCommandEncoderBeginComputePass(enc, &desc));
                            self.end_pass(&mut empty);
                        }
                    }
                    Command::CopyBufferToBuffer { src, src_offset, dst, dst_offset, size } => {
                        let (s, d) = (t.buffers.ptr(src.0), t.buffers.ptr(dst.0));
                        if s.is_null() || d.is_null() {
                            self.skipped("CopyBufferToBuffer");
                        } else {
                            wgpuCommandEncoderCopyBufferToBuffer(enc, s, *src_offset, d, *dst_offset, *size);
                        }
                    }
                    Command::CopyBufferToTexture { src, dst, size } => {
                        let (b, tex) = (t.buffers.ptr(src.buffer.0), t.textures.ptr(dst.texture.0));
                        if b.is_null() || tex.is_null() {
                            self.skipped("CopyBufferToTexture");
                        } else {
                            let (s, d, e) = (buffer_info(b, src), texture_info(tex, dst), extent(*size));
                            wgpuCommandEncoderCopyBufferToTexture(enc, &s, &d, &e);
                        }
                    }
                    Command::CopyTextureToBuffer { src, dst, size } => {
                        let (tex, b) = (t.textures.ptr(src.texture.0), t.buffers.ptr(dst.buffer.0));
                        if b.is_null() || tex.is_null() {
                            self.skipped("CopyTextureToBuffer");
                        } else {
                            let (s, d, e) = (texture_info(tex, src), buffer_info(b, dst), extent(*size));
                            wgpuCommandEncoderCopyTextureToBuffer(enc, &s, &d, &e);
                        }
                    }
                    Command::CopyTextureToTexture { src, dst, size } => {
                        let (a, b) = (t.textures.ptr(src.texture.0), t.textures.ptr(dst.texture.0));
                        if a.is_null() || b.is_null() {
                            self.skipped("CopyTextureToTexture");
                        } else {
                            let (s, d, e) = (texture_info(a, src), texture_info(b, dst), extent(*size));
                            wgpuCommandEncoderCopyTextureToTexture(enc, &s, &d, &e);
                        }
                    }
                    Command::ClearBuffer { buffer, offset, size } => {
                        let b = t.buffers.ptr(buffer.0);
                        if b.is_null() {
                            self.skipped("ClearBuffer");
                        } else {
                            wgpuCommandEncoderClearBuffer(enc, b, *offset, whole_size(*size));
                        }
                    }
                }
            }
        }
        // SAFETY: a pass left open by the list is ended so that the encoder can finish.
        unsafe { self.end_pass(&mut pass) };
        if redundant > 0 {
            crate::create::note_resource("event", "redundant pass state dropped", u64::from(redundant));
        }
    }

    fn skipped(&self, what: &str) {
        self.bad_handle(&format!("{what} skipped: unknown object or no matching pass"));
    }

    /// Ends and releases the open pass encoder.
    ///
    /// # Safety
    /// The pass encoder (if any) is live.
    unsafe fn end_pass(&self, pass: &mut Pass) {
        // SAFETY: by the contract above; the encoder is ended and released once, then replaced by `None`.
        unsafe {
            match std::mem::replace(pass, Pass::None) {
                Pass::None => {}
                Pass::Render(r) => {
                    wgpuRenderPassEncoderEnd(r);
                    wgpuRenderPassEncoderRelease(r);
                }
                Pass::Compute(c) => {
                    wgpuComputePassEncoderEnd(c);
                    wgpuComputePassEncoderRelease(c);
                }
            }
        }
    }

    /// Begins a render pass (an unknown attachment view makes the pass a no-op `Pass::None`).
    ///
    /// # Safety
    /// `enc` is a live command encoder with no open pass.
    unsafe fn begin_render_pass(&self, enc: WGPUCommandEncoder, d: &RenderPassDesc, timestamps: Option<&WGPUPassTimestampWrites>) -> Pass {
        let t = &self.tables;
        let mut bad = false;
        let colors: Vec<WGPURenderPassColorAttachment> = d
            .color
            .iter()
            .map(|a| {
                let mut r: WGPURenderPassColorAttachment = zeroed();
                r.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;
                if let Some(a) = a {
                    r.view = t.views.ptr(a.view.0);
                    r.resolveTarget = a.resolve_target.map_or(null_mut(), |v| t.views.ptr(v.0));
                    bad |= r.view.is_null() || (a.resolve_target.is_some() && r.resolveTarget.is_null());
                    r.depthSlice = a.depth_slice.unwrap_or(WGPU_DEPTH_SLICE_UNDEFINED);
                    match a.load {
                        LoadOp::Load => r.loadOp = WGPULoadOp_Load,
                        LoadOp::Clear(c) => {
                            r.loadOp = WGPULoadOp_Clear;
                            r.clearValue = color(c);
                        }
                    }
                    r.storeOp = if a.store { WGPUStoreOp_Store } else { WGPUStoreOp_Discard };
                }
                r
            })
            .collect();
        let query_set = d.occlusion_query_set.map_or(null_mut(), |q| t.query_sets.ptr(q.0));
        bad |= d.occlusion_query_set.is_some() && query_set.is_null();
        let ds: Option<WGPURenderPassDepthStencilAttachment> = d.depth_stencil.as_ref().map(|a| {
            let mut r: WGPURenderPassDepthStencilAttachment = zeroed();
            r.view = t.views.ptr(a.view.0);
            bad |= r.view.is_null();
            r.depthReadOnly = bool32(a.depth_read_only);
            r.stencilReadOnly = bool32(a.stencil_read_only);
            if let (Some((load, store)), false) = (a.depth, a.depth_read_only) {
                match load {
                    LoadOp::Load => r.depthLoadOp = WGPULoadOp_Load,
                    LoadOp::Clear(v) => {
                        r.depthLoadOp = WGPULoadOp_Clear;
                        r.depthClearValue = v;
                    }
                }
                r.depthStoreOp = if store { WGPUStoreOp_Store } else { WGPUStoreOp_Discard };
            }
            if let (Some((load, store)), false) = (a.stencil, a.stencil_read_only) {
                match load {
                    LoadOp::Load => r.stencilLoadOp = WGPULoadOp_Load,
                    LoadOp::Clear(v) => {
                        r.stencilLoadOp = WGPULoadOp_Clear;
                        r.stencilClearValue = v;
                    }
                }
                r.stencilStoreOp = if store { WGPUStoreOp_Store } else { WGPUStoreOp_Discard };
            }
            r
        });
        if bad {
            self.skipped("BeginRenderPass");
            return Pass::None;
        }
        let mut desc: WGPURenderPassDescriptor = zeroed();
        desc.colorAttachmentCount = colors.len();
        desc.colorAttachments = if colors.is_empty() { null() } else { colors.as_ptr() };
        desc.depthStencilAttachment = ds.as_ref().map_or(null(), |s| s as *const _);
        desc.occlusionQuerySet = query_set;
        desc.timestampWrites = timestamps.map_or(null(), |t| t as *const _);
        // SAFETY: `enc` is live by the contract; `desc`, `colors` and `ds` outlive the call; the views are live
        // table entries.
        Pass::Render(unsafe { wgpuCommandEncoderBeginRenderPass(enc, &desc) })
    }
}

fn buffer_info(buffer: WGPUBuffer, c: &BufferCopy) -> WGPUTexelCopyBufferInfo {
    WGPUTexelCopyBufferInfo {
        layout: WGPUTexelCopyBufferLayout { offset: c.offset, bytesPerRow: c.bytes_per_row, rowsPerImage: c.rows_per_image },
        buffer,
    }
}

fn texture_info(texture: WGPUTexture, c: &TextureCopy) -> WGPUTexelCopyTextureInfo {
    WGPUTexelCopyTextureInfo { texture, mipLevel: c.mip_level, origin: origin(c.origin), aspect: texture_aspect(c.aspect) }
}
