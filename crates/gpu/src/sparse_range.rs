//! A sparse buffer of OpenGL (`GL_ARB_sparse_buffer`) is an address range, and larger than a WebGPU buffer if it wants. This adapter holds such a range as
//! pieces of the size one storage binding reaches, each a WebGPU buffer made when something first refers to it. What is committed in OpenGL is what the program
//! touches, so that a range of a terabyte costs the pieces it uses. A command on a range the pieces of which it crosses is split where it can be (copies, clears,
//! writes), and a binding ends with its piece: past a page boundary of a piece, a shader or a draw has a binding of its own to bind.

use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::adapter::*;
use crate::command::*;
use crate::desc::*;
use crate::features::*;
use crate::handles::*;
use crate::limits::*;
use crate::pipeline::*;

/// The label of a buffer that is such a range ([`GraphicsAdapter::create_buffer`]).
pub const SPARSE_RANGE_LABEL: &str = "Twilight sparse address range";

struct Range {
    usage: u32,
    pieces: HashMap<u64, BufferId>,
}

struct SparseRanges {
    inner: SharedAdapter,
    piece: u64,
    any: AtomicBool,
    ranges: Mutex<HashMap<BufferId, Range>>,
}

/// The bytes of a piece on `limits`' device.
pub fn sparse_piece_bytes(limits: &Limits) -> u64 {
    limits.max_buffer_size.min(limits.max_storage_buffer_binding_size) & !0xffff
}

/// `inner`, with the ranges of sparse buffers.
pub(crate) fn with_sparse_ranges(inner: SharedAdapter) -> SharedAdapter {
    let piece = sparse_piece_bytes(inner.limits()).max(1 << 16);
    Arc::new(SparseRanges { inner, piece, any: AtomicBool::new(false), ranges: Mutex::new(HashMap::new()) })
}

impl SparseRanges {
    fn tables(&self) -> std::sync::MutexGuard<'_, HashMap<BufferId, Range>> {
        self.ranges.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The buffer and offset of the piece holding `offset` of `buffer`, and the bytes to the end of that piece.
    fn locate(&self, t: &mut HashMap<BufferId, Range>, buffer: BufferId, offset: u64) -> (BufferId, u64, u64) {
        let Some(r) = t.get_mut(&buffer) else { return (buffer, offset, u64::MAX) };
        let k = offset / self.piece;
        let usage = r.usage;
        let inner = &self.inner;
        let piece = self.piece;
        let id = *r.pieces.entry(k).or_insert_with(|| inner.create_buffer(&BufferDesc { label: "Twilight sparse range piece", size: piece, usage }));
        (id, offset % self.piece, self.piece - offset % self.piece)
    }

    fn rewrite_writes(&self, t: &mut HashMap<BufferId, Range>, writes: Vec<BufferWrite>) -> Vec<BufferWrite> {
        let mut out = Vec::with_capacity(writes.len());
        for w in writes {
            if !t.contains_key(&w.buffer) {
                out.push(w);
                continue;
            }
            let mut at = 0usize;
            while at < w.data.len() {
                let (buffer, offset, room) = self.locate(t, w.buffer, w.offset + at as u64);
                let n = (w.data.len() - at).min(usize::try_from(room).unwrap_or(usize::MAX));
                out.push(BufferWrite { buffer, offset, data: w.data[at..at + n].to_vec() });
                at += n;
            }
        }
        out
    }

    fn rewrite(&self, commands: Vec<Command>) -> Vec<Command> {
        if !self.any.load(Ordering::Relaxed) {
            return commands;
        }
        let mut guard = self.tables();
        let t = &mut *guard;
        let mut out = Vec::with_capacity(commands.len());
        for c in commands {
            match c {
                Command::SetVertexBuffer { slot, buffer, offset, size } if t.contains_key(&buffer) => {
                    let (buffer, offset, room) = self.locate(t, buffer, offset);
                    out.push(Command::SetVertexBuffer { slot, buffer, offset, size: Some(size.unwrap_or(room).min(room)) });
                }
                Command::SetIndexBuffer { buffer, format, offset, size } if t.contains_key(&buffer) => {
                    let (buffer, offset, room) = self.locate(t, buffer, offset);
                    out.push(Command::SetIndexBuffer { buffer, format, offset, size: Some(size.unwrap_or(room).min(room)) });
                }
                Command::DrawIndirect { buffer, offset } if t.contains_key(&buffer) => {
                    let (buffer, offset, _) = self.locate(t, buffer, offset);
                    out.push(Command::DrawIndirect { buffer, offset });
                }
                Command::DrawIndexedIndirect { buffer, offset } if t.contains_key(&buffer) => {
                    let (buffer, offset, _) = self.locate(t, buffer, offset);
                    out.push(Command::DrawIndexedIndirect { buffer, offset });
                }
                Command::DispatchIndirect { buffer, offset } if t.contains_key(&buffer) => {
                    let (buffer, offset, _) = self.locate(t, buffer, offset);
                    out.push(Command::DispatchIndirect { buffer, offset });
                }
                Command::ResolveQuerySet { set, first, count, dst, dst_offset } if t.contains_key(&dst) => {
                    let (dst, dst_offset, _) = self.locate(t, dst, dst_offset);
                    out.push(Command::ResolveQuerySet { set, first, count, dst, dst_offset });
                }
                Command::CopyBufferToBuffer { src, src_offset, dst, dst_offset, size } if t.contains_key(&src) || t.contains_key(&dst) => {
                    let mut at = 0;
                    while at < size {
                        let (s, so, sr) = self.locate(t, src, src_offset + at);
                        let (d, dob, dr) = self.locate(t, dst, dst_offset + at);
                        let n = (size - at).min(sr).min(dr);
                        out.push(Command::CopyBufferToBuffer { src: s, src_offset: so, dst: d, dst_offset: dob, size: n });
                        at += n;
                    }
                }
                Command::ClearBuffer { buffer, offset, size } if t.contains_key(&buffer) => {
                    // (A piece not made yet holds zeros.)
                    let Some(end) = size.map(|s| offset + s).or_else(|| t.get(&buffer).and_then(|r| r.pieces.keys().max()).map(|k| (k + 1) * self.piece)) else { continue };
                    let mut at = offset;
                    while at < end {
                        let k = at / self.piece;
                        let next = ((k + 1) * self.piece).min(end);
                        if let Some(&id) = t.get(&buffer).and_then(|r| r.pieces.get(&k)) {
                            out.push(Command::ClearBuffer { buffer: id, offset: at % self.piece, size: Some(next - at) });
                        }
                        at = next;
                    }
                }
                Command::CopyBufferToTexture { src, dst, size } if t.contains_key(&src.buffer) => {
                    let (buffer, offset, _) = self.locate(t, src.buffer, src.offset);
                    out.push(Command::CopyBufferToTexture { src: BufferCopy { buffer, offset, ..src }, dst, size });
                }
                Command::CopyTextureToBuffer { src, dst, size } if t.contains_key(&dst.buffer) => {
                    let (buffer, offset, _) = self.locate(t, dst.buffer, dst.offset);
                    out.push(Command::CopyTextureToBuffer { src, dst: BufferCopy { buffer, offset, ..dst }, size });
                }
                other => out.push(other),
            }
        }
        out
    }
}

impl GraphicsAdapter for SparseRanges {
    fn limits(&self) -> &Limits {
        self.inner.limits()
    }
    fn features(&self) -> Features {
        self.inner.features()
    }
    fn info(&self) -> &AdapterInfo {
        self.inner.info()
    }
    fn device_limits(&self) -> &Limits {
        self.inner.device_limits()
    }
    fn texture_pieces(&self, texture: TextureId) -> Option<Vec<crate::TexturePiece>> {
        self.inner.texture_pieces(texture)
    }
    fn stencil_is_split(&self) -> bool {
        self.inner.stencil_is_split()
    }
    fn create_buffer(&self, desc: &BufferDesc) -> BufferId {
        if desc.label != SPARSE_RANGE_LABEL {
            return self.inner.create_buffer(desc);
        }
        // (The name of the range is a small buffer's.)
        let id = self.inner.create_buffer(&BufferDesc { label: "Twilight sparse range", size: 4, usage: desc.usage });
        self.tables().insert(id, Range { usage: desc.usage, pieces: HashMap::new() });
        self.any.store(true, Ordering::Relaxed);
        id
    }
    fn create_texture(&self, desc: &TextureDesc) -> TextureId {
        self.inner.create_texture(desc)
    }
    fn create_texture_view(&self, texture: TextureId, desc: &TextureViewDesc) -> TextureViewId {
        self.inner.create_texture_view(texture, desc)
    }
    fn create_sampler(&self, desc: &SamplerDesc) -> SamplerId {
        self.inner.create_sampler(desc)
    }
    fn create_shader_module(&self, desc: &ShaderModuleDesc) -> ShaderModuleId {
        self.inner.create_shader_module(desc)
    }
    fn create_bind_group_layout(&self, desc: &BindGroupLayoutDesc) -> BindGroupLayoutId {
        self.inner.create_bind_group_layout(desc)
    }
    fn create_pipeline_layout(&self, desc: &PipelineLayoutDesc) -> PipelineLayoutId {
        self.inner.create_pipeline_layout(desc)
    }
    fn create_render_pipeline(&self, desc: &RenderPipelineDesc) -> RenderPipelineId {
        self.inner.create_render_pipeline(desc)
    }
    fn create_compute_pipeline(&self, desc: &ComputePipelineDesc) -> ComputePipelineId {
        self.inner.create_compute_pipeline(desc)
    }
    fn create_bind_group(&self, desc: &BindGroupDesc) -> BindGroupId {
        if !self.any.load(Ordering::Relaxed) {
            return self.inner.create_bind_group(desc);
        }
        let mut guard = self.tables();
        let t = &mut *guard;
        let mut d = desc.clone();
        for e in &mut d.entries {
            if let BindingResource::Buffer { buffer, offset, size } = e.resource {
                if t.contains_key(&buffer) {
                    let (b, o, room) = self.locate(t, buffer, offset);
                    e.resource = BindingResource::Buffer { buffer: b, offset: o, size: Some(size.unwrap_or(room).min(room)) };
                }
            }
        }
        drop(guard);
        self.inner.create_bind_group(&d)
    }
    fn create_query_set(&self, desc: &QuerySetDesc) -> QuerySetId {
        self.inner.create_query_set(desc)
    }
    fn release(&self, resource: Resource) {
        if let Resource::Buffer(id) = resource {
            if let Some(r) = self.tables().remove(&id) {
                for (_, p) in r.pieces {
                    self.inner.release(Resource::Buffer(p));
                }
            }
        }
        self.inner.release(resource);
    }
    fn write_buffer(&self, buffer: BufferId, offset: u64, data: &[u8]) {
        if !self.any.load(Ordering::Relaxed) {
            return self.inner.write_buffer(buffer, offset, data);
        }
        let parts = {
            let mut guard = self.tables();
            if !guard.contains_key(&buffer) {
                drop(guard);
                return self.inner.write_buffer(buffer, offset, data);
            }
            self.rewrite_writes(&mut guard, vec![BufferWrite { buffer, offset, data: data.to_vec() }])
        };
        for w in parts {
            self.inner.write_buffer(w.buffer, w.offset, &w.data);
        }
    }
    fn submit(&self, mut cmds: CommandList) -> SubmissionId {
        if self.any.load(Ordering::Relaxed) {
            cmds.writes = self.rewrite_writes(&mut self.tables(), std::mem::take(&mut cmds.writes));
            cmds.commands = self.rewrite(std::mem::take(&mut cmds.commands));
        }
        self.inner.submit(cmds)
    }
    fn submit_from(&self, upload: Option<(BufferId, &[u8])>, cmds: &mut CommandList) -> SubmissionId {
        if self.any.load(Ordering::Relaxed) {
            cmds.writes = self.rewrite_writes(&mut self.tables(), std::mem::take(&mut cmds.writes));
            cmds.commands = self.rewrite(std::mem::take(&mut cmds.commands));
        }
        self.inner.submit_from(upload, cmds)
    }
    fn arena_memory(&self, len: usize) -> Option<NonNull<u8>> {
        self.inner.arena_memory(len)
    }
    fn arena_memory_unused(&self, memory: NonNull<u8>) {
        self.inner.arena_memory_unused(memory);
    }
    fn readback(&self, src: &ReadSource) -> Readback {
        if let ReadSource::Buffer { buffer, offset, size } = *src {
            let mut guard = self.tables();
            if guard.contains_key(&buffer) {
                let (b, o, room) = self.locate(&mut guard, buffer, offset);
                drop(guard);
                return self.inner.readback(&ReadSource::Buffer { buffer: b, offset: o, size: size.min(room) });
            }
        }
        self.inner.readback(src)
    }
    fn take_readback(&self, id: ReadbackId) -> Option<Vec<u8>> {
        self.inner.take_readback(id)
    }
    fn release_readback(&self, id: ReadbackId) {
        self.inner.release_readback(id);
    }
    fn on_submitted_work_done(&self) -> FutureId {
        self.inner.on_submitted_work_done()
    }
    fn poll(&self, future: FutureId) -> bool {
        self.inner.poll(future)
    }
    fn wait(&self, future: FutureId, timeout_ns: u64) -> WaitResult {
        self.inner.wait(future, timeout_ns)
    }
    fn release_future(&self, future: FutureId) {
        self.inner.release_future(future);
    }
    fn completed_at_ns(&self, future: FutureId) -> Option<u64> {
        self.inner.completed_at_ns(future)
    }
    fn device_lost(&self) -> Option<LostReason> {
        self.inner.device_lost()
    }
    fn take_errors(&self) -> Vec<String> {
        self.inner.take_errors()
    }
    fn take_errors_async(&self) -> Vec<String> {
        self.inner.take_errors_async()
    }
    fn out_of_memory_count(&self) -> u64 {
        self.inner.out_of_memory_count()
    }
    fn out_of_memory_count_async(&self) -> u64 {
        self.inner.out_of_memory_count_async()
    }
    fn create_surface(&self, desc: &SurfaceDesc) -> SurfaceId {
        self.inner.create_surface(desc)
    }
    fn present(&self, surface: SurfaceId, texture: TextureId) -> Presented {
        self.inner.present(surface, texture)
    }
    fn release_surface(&self, surface: SurfaceId) {
        self.inner.release_surface(surface);
    }
}
