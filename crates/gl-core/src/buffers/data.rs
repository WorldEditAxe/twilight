//! Buffer data transfers: sub-data writes, copies, readbacks, invalidation, and the helpers the textures and
//! framebuffers use to read and write buffers.

use gpu::{buffer_usage, BufferId, Command};

use super::bytecopy::byte_copy;
use super::{Buffer, BufRef, Env, Slot};
use crate::readback::{buffer_read_source, ClientMem, OutMem, ReadStep, StepFn};
use crate::enums::*;
use crate::{Context, GlError, GlResult};

/// Where a pixel pack operation writes: the GPU buffer bound to `GL_PIXEL_PACK_BUFFER`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PackTarget {
    /// The GL name of the buffer (for `buffer_written_by_gpu`).
    pub name: u32,
    pub gpu: BufferId,
    /// Allocated size of the GPU buffer (at least the GL size).
    pub gpu_size: u64,
    /// Byte offset of the first pixel (the `pixels` argument interpreted as an offset).
    pub offset: u64,
}

/// Writes `data` to the GPU buffer: `immediate` writes land before the commands of the next submission (the
/// persistent mapping case, see `mapping`), the others are ordered with the recorded commands.
fn put(env: &mut Env, gpu: BufferId, offset: u64, data: &[u8], immediate: bool, unsynchronized: bool) {
    if immediate {
        env.adapter.write_buffer(gpu, offset, data);
    } else if unsynchronized {
        // GL_MAP_UNSYNCHRONIZED_BIT: the commands issued before may not read the range (their results are undefined if
        // they do), so the write may land before the open render pass, which goes on, instead of ending it.
        env.stream.upload_unused_buffer(gpu, offset, data);
    } else {
        env.stream.upload_buffer(gpu, offset, data);
    }
}

/// Writes bytes into a buffer (shadow and GPU) at any alignment; the range must lie inside the buffer.
///
/// Unaligned ranges write the covering 4-byte words, completed from the shadow; without a valid shadow the bytes
/// are merged on the GPU by the byte copy shader (`immediate` does not apply to that case).
pub(super) fn write_range(env: &mut Env, b: &mut Buffer, offset: u64, src: &[u8], immediate: bool) {
    write_range_with(env, b, offset, src, immediate, false);
}

/// [`write_range`] of the writes of a mapping made with `GL_MAP_UNSYNCHRONIZED_BIT` (see `put`).
pub(super) fn write_range_unsynchronized(env: &mut Env, b: &mut Buffer, offset: u64, src: &[u8]) {
    write_range_with(env, b, offset, src, false, true);
}

fn write_range_with(env: &mut Env, b: &mut Buffer, offset: u64, src: &[u8], immediate: bool, unsynchronized: bool) {
    if src.is_empty() {
        return;
    }
    let len = src.len() as u64;
    debug_assert!(offset + len <= b.size, "buffer write out of range");
    // (Past the store of a sparse buffer no page is committed: nothing is written there.)
    if b.sparse_pages.is_some() && offset + len > b.gpu_size {
        let keep = b.gpu_size.saturating_sub(offset) as usize;
        if keep == 0 {
            return;
        }
        return write_range_with(env, b, offset, &src[..keep], immediate, unsynchronized);
    }
    if b.shadow_valid {
        b.shadow[offset as usize..(offset + len) as usize].copy_from_slice(src);
        b.shadow_dirty = b.shadow_dirty.max((offset + len) as usize);
    }
    b.version += 1;
    let Some(gpu) = b.gpu else { return };
    if gpu::command_log_on() && env.stream.render_pass_open() && !immediate {
        let bucket = |n: u64| match n { 0..=256 => "<=256", 257..=4096 => "<=4K", 4097..=65536 => "<=64K", _ => ">64K" };
        let named = if env.stream.open_pass_names_buffer(gpu) { "named in pass" } else { "not named" };
        let how = if unsynchronized { "unsynchronized map" } else { "write" };
        gpu::log_event(format!("pass:subdata in pass: buffer {} {how} {} {named}", bucket(b.size), bucket(len)));
    }
    let start = offset & !3;
    let end = (offset + len).next_multiple_of(4);
    if start == offset && end == offset + len {
        put(env, gpu, offset, src, immediate, unsynchronized);
    } else if b.shadow_valid {
        let mut tmp = vec![0u8; (end - start) as usize];
        let hi = end.min(b.size);
        tmp[..(hi - start) as usize].copy_from_slice(&b.shadow[start as usize..hi as usize]);
        put(env, gpu, start, &tmp, immediate, unsynchronized);
    } else {
        // GPU-side contents: merge the bytes on the GPU.
        let mut padded = src.to_vec();
        padded.resize(src.len().next_multiple_of(4), 0);
        let tmp = env.stream.temp_buffer("Twilight byte copy", padded.len() as u64, buffer_usage::STORAGE | buffer_usage::COPY_DST);
        env.stream.upload_buffer(tmp, 0, &padded);
        byte_copy(env.stream, env.adapter, env.byte_copy, (tmp, 0), (gpu, offset), len);
    }
}

/// What a copy needs of its source buffer, taken before the destination is borrowed (they may be the same).
struct Source {
    gpu: BufferId,
    /// The source bytes, when the shadow is valid.
    bytes: Option<Vec<u8>>,
}

impl Context {
    /// Reads the buffer `name` (no checks of mapping state or range beyond the buffer's size) for `cmd`.
    fn peek_buffer<R>(&self, name: u32, f: impl FnOnce(&Buffer) -> R) -> GlResult<R> {
        let t = self.share.lock();
        t.buffers.get(name).map(f).ok_or_else(|| GlError::invalid_operation(format!("{name} is not a buffer object")))
    }

    /// `glBufferSubData` / `glNamedBufferSubData`. `data` holds at least `size` bytes (`None`: nothing is written).
    pub fn buffer_sub_data(&mut self, r: BufRef, offset: i64, size: i64, data: Option<&[u8]>) -> GlResult<()> {
        const CMD: &str = "glBufferSubData";
        let name = self.resolve_buffer(r, CMD, GL_INVALID_OPERATION)?;
        let share = self.share_ref();
        let mut t = share.lock();
        let b = t.buffers.get_mut(name).ok_or_else(|| GlError::invalid_operation(format!("{CMD}: not a buffer")))?;
        if offset < 0 || size < 0 || (offset as u64).saturating_add(size as u64) > b.size {
            return Err(GlError::invalid_value(format!("{CMD}: range out of bounds")));
        }
        let (offset, size) = (offset as u64, size as u64);
        if b.mapped_range_overlaps(offset, size) {
            return Err(GlError::invalid_operation(format!("{CMD}: the range is mapped")));
        }
        if b.immutable && b.storage_flags & GL_DYNAMIC_STORAGE_BIT == 0 {
            return Err(GlError::invalid_operation(format!("{CMD}: immutable buffer without GL_DYNAMIC_STORAGE_BIT")));
        }
        let Some(data) = data else { return Ok(()) };
        if (data.len() as u64) < size {
            return Err(GlError::invalid_value(format!("{CMD}: data is smaller than size")));
        }
        write_range(&mut self.buffer_env(), b, offset, &data[..size as usize], false);
        Ok(())
    }

    /// `glCopyBufferSubData` / `glCopyNamedBufferSubData`.
    pub fn copy_buffer_sub_data(&mut self, read: BufRef, write: BufRef, read_offset: i64, write_offset: i64, size: i64) -> GlResult<()> {
        const CMD: &str = "glCopyBufferSubData";
        let rname = self.resolve_buffer(read, CMD, GL_INVALID_OPERATION)?;
        let wname = self.resolve_buffer(write, CMD, GL_INVALID_OPERATION)?;
        // (Only the ranges the copy reads and writes, see `sync_persistent_range`: a client write to the range it overwrites that was
        // not uploaded now would be uploaded by the next submit, over the copied bytes.)
        let (from, to, len) = (read_offset.max(0) as u64, write_offset.max(0) as u64, size.max(0) as u64);
        super::mapping::sync_persistent_range(self, rname, from, from.saturating_add(len));
        super::mapping::sync_persistent_range(self, wname, to, to.saturating_add(len));
        let share = self.share_ref();
        let mut t = share.lock();
        let src = t.buffers.get(rname).ok_or_else(|| GlError::invalid_operation(format!("{CMD}: not a buffer")))?;
        let dst = t.buffers.get(wname).ok_or_else(|| GlError::invalid_operation(format!("{CMD}: not a buffer")))?;
        let in_range = |o: i64, b: &Buffer| o >= 0 && (o as u64).saturating_add(size as u64) <= b.size;
        if read_offset < 0 || write_offset < 0 || size < 0 || !in_range(read_offset, src) || !in_range(write_offset, dst) {
            return Err(GlError::invalid_value(format!("{CMD}: range out of bounds")));
        }
        let (ro, wo, size) = (read_offset as u64, write_offset as u64, size as u64);
        if rname == wname && ro.abs_diff(wo) < size {
            return Err(GlError::invalid_value(format!("{CMD}: overlapping ranges")));
        }
        // (Past the store of a sparse buffer no page is committed: a copy there reads and writes nothing that is defined.)
        let store = |o: u64, b: &Buffer| if b.sparse_pages.is_some() { b.gpu_size.saturating_sub(o) } else { u64::MAX };
        let size = size.min(store(ro, src)).min(store(wo, dst));
        if src.is_mapped_non_persistent() || dst.is_mapped_non_persistent() {
            return Err(GlError::invalid_operation(format!("{CMD}: a buffer is mapped")));
        }
        if size == 0 {
            return Ok(());
        }
        let Some(gpu) = src.gpu else { return Ok(()) };
        let source = Source {
            gpu,
            bytes: src.shadow_valid.then(|| src.shadow[ro as usize..(ro + size) as usize].to_vec()),
        };
        let dst = t.buffers.get_mut(wname).ok_or_else(|| GlError::invalid_operation(format!("{CMD}: not a buffer")))?;
        copy_range(&mut self.buffer_env(), &source, ro, dst, wo, size, rname == wname);
        Ok(())
    }

    /// Reads `len` bytes at `offset` of the buffer `name`: from the shadow when it is valid, else by a blocking
    /// readback (which refreshes the shadow when the whole buffer was read). The range must lie inside the buffer.
    pub(crate) fn read_buffer_range(&mut self, name: u32, offset: u64, len: u64, cmd: &str) -> GlResult<Vec<u8>> {
        super::mapping::sync_persistent_range(self, name, offset, offset.saturating_add(len));
        let (gpu, gpu_size, size) = {
            let t = self.share.lock();
            let b = t.buffers.get(name).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: not a buffer")))?;
            if b.shadow_valid {
                return Ok(b.shadow[offset as usize..(offset + len) as usize].to_vec());
            }
            match b.gpu {
                Some(g) => (g, b.gpu_size, b.size),
                None => return Ok(vec![0; len as usize]),
            }
        };
        // The share lock is not held: submitting locks it (persistent mapping uploads).
        let data = self.read_buffer_now(gpu, gpu_size, offset, len, cmd)?;
        if offset == 0 && len >= size {
            if let Some(b) = self.share.lock().buffers.get_mut(name).filter(|b| b.gpu == Some(gpu) && b.sparse_pages.is_none()) {
                b.shadow = data[..size as usize].to_vec();
                b.shadow_dirty = b.shadow.len();
                b.shadow_valid = true;
            }
        }
        Ok(data)
    }

    /// `glGetBufferSubData` / `glGetNamedBufferSubData` (a blocking command): copies `size` bytes at `offset` into
    /// `out` (`None`: nothing is written). `out` holds at least `size` bytes.
    pub fn get_buffer_sub_data(&mut self, r: BufRef, offset: i64, size: i64, out: Option<&mut [u8]>) -> GlResult<()> {
        let out = out.map(|o| (OutMem::Client(ClientMem::from_slice(o)), false));
        self.get_buffer_sub_data_to(r, offset, size, out)
    }

    /// [`Context::get_buffer_sub_data`] into client memory that stays valid until the command's deferred
    /// completion: in try-sync mode, when the buffer's CPU copy is stale, the readback is deferred (see
    /// `readback.rs`) instead of reporting would-block.
    pub fn get_buffer_sub_data_deferred(&mut self, r: BufRef, offset: i64, size: i64, out: Option<ClientMem>) -> GlResult<()> {
        self.get_buffer_sub_data_to(r, offset, size, out.map(|m| (OutMem::Client(m), true)))
    }

    fn get_buffer_sub_data_to(&mut self, r: BufRef, offset: i64, size: i64, out: Option<(OutMem, bool)>) -> GlResult<()> {
        const CMD: &str = "glGetBufferSubData";
        let name = self.resolve_buffer(r, CMD, GL_INVALID_OPERATION)?;
        let (bsize, mapped) = self.peek_buffer(name, |b| (b.size, b.is_mapped_non_persistent()))?;
        if offset < 0 || size < 0 || (offset as u64).saturating_add(size as u64) > bsize {
            return Err(GlError::invalid_value(format!("{CMD}: range out of bounds")));
        }
        if mapped {
            return Err(GlError::invalid_operation(format!("{CMD}: buffer is mapped")));
        }
        let Some((out, defer)) = out else { return Ok(()) };
        if size == 0 {
            return Ok(());
        }
        let (offset, size) = (offset as u64, size as u64);
        super::mapping::sync_persistent_range(self, name, offset, offset.saturating_add(size));
        let (gpu, gpu_size, version) = {
            let t = self.share.lock();
            let b = t.buffers.get(name).ok_or_else(|| GlError::invalid_operation(format!("{CMD}: not a buffer")))?;
            if b.shadow_valid {
                out.with(size as usize, |o| o.copy_from_slice(&b.shadow[offset as usize..(offset + size) as usize]));
                return Ok(());
            }
            match b.gpu {
                Some(g) => (g, b.gpu_size, b.version),
                None => {
                    out.with(size as usize, |o| o.fill(0));
                    return Ok(());
                }
            }
        };
        let (src, skip) = buffer_read_source(gpu, gpu_size, offset, size, CMD)?;
        let whole = offset == 0 && size >= bsize;
        let apply: StepFn = Box::new(move |ctx, data| {
            let bytes = data.first().and_then(|(_, d)| d.get(skip..skip + size as usize)).ok_or_else(|| GlError::out_of_memory(format!("{CMD}: the readback failed")))?;
            out.with(size as usize, |o| o.copy_from_slice(bytes));
            if whole {
                // Refreshes the CPU copy, unless the buffer changed since the read started (a deferred read).
                let share = ctx.share_ref();
                let mut t = share.lock();
                if let Some(b) = t.buffers.get_mut(name).filter(|b| b.gpu == Some(gpu) && b.sparse_pages.is_none() && b.version == version) {
                    b.shadow = bytes[..bsize as usize].to_vec();
                    b.shadow_dirty = b.shadow.len();
                    b.shadow_valid = true;
                }
            }
            Ok(())
        });
        self.run_read_steps(vec![ReadStep { srcs: vec![src], staged: Vec::new(), apply }], CMD, defer)
    }

    /// `glInvalidateBufferData` (`length` `None`) and `glInvalidateBufferSubData`: a hint (the contents stay);
    /// only the errors of GL 4.6 section 6.5 are generated.
    pub fn invalidate_buffer(&mut self, name: u32, offset: i64, length: Option<i64>) -> GlResult<()> {
        const CMD: &str = "glInvalidateBufferSubData";
        let t = self.share.lock();
        // A name from glGenBuffers that was never bound has no buffer object yet (GL 4.6 section 6.5).
        let Some(b) = t.buffers.get(name) else {
            return Err(GlError::invalid_value(format!("{CMD}: {name} is not a buffer object")));
        };
        let len = length.unwrap_or(b.size as i64 - offset);
        if offset < 0 || len < 0 || (offset as u64).saturating_add(len as u64) > b.size {
            return Err(GlError::invalid_value(format!("{CMD}: range outside the buffer")));
        }
        if let Some(m) = b.mapping.as_ref().filter(|m| m.access & GL_MAP_PERSISTENT_BIT == 0) {
            let (o, l) = (offset as u64, len as u64);
            if length.is_none() || (o < m.offset + m.length && m.offset < o + l) {
                return Err(GlError::invalid_operation(format!("{CMD}: the buffer is mapped")));
            }
        }
        Ok(())
    }

    // -- helpers for the textures and framebuffers

    /// Checks the pixel buffer `name` against `[offset, offset + len)` of a pack or unpack operation.
    fn check_pixel_buffer(&self, name: u32, offset: u64, len: u64, cmd: &str) -> GlResult<()> {
        self.peek_buffer(name, |b| {
            if b.is_mapped_non_persistent() {
                Err(GlError::invalid_operation(format!("{cmd}: the pixel buffer is mapped")))
            } else if offset.saturating_add(len) > b.size {
                Err(GlError::invalid_operation(format!("{cmd}: the pixel range exceeds the buffer")))
            } else {
                Ok(())
            }
        })?
    }

    /// The `len` bytes at `offset` of the buffer bound to `GL_PIXEL_UNPACK_BUFFER`; `None` when none is bound.
    /// `GL_INVALID_OPERATION` when the buffer is mapped non-persistently or the range exceeds it. Reads the
    /// shadow when it is valid, else waits for a readback (callers are blocking commands).
    pub fn pixel_unpack_data(&mut self, offset: u64, len: u64, cmd: &str) -> GlResult<Option<Vec<u8>>> {
        let name = self.bound_slot_name(Slot::PixelUnpack);
        if name == 0 {
            return Ok(None);
        }
        self.check_pixel_buffer(name, offset, len, cmd)?;
        self.read_buffer_range(name, offset, len, cmd).map(Some)
    }

    /// The target of a pixel pack into the buffer bound to `GL_PIXEL_PACK_BUFFER` (`None` when none is bound):
    /// same errors as [`Context::pixel_unpack_data`]. After recording the GPU copy into `gpu`, the caller calls
    /// [`Context::buffer_written_by_gpu`].
    pub fn pixel_pack_target(&mut self, offset: u64, len: u64, cmd: &str) -> GlResult<Option<PackTarget>> {
        let name = self.bound_slot_name(Slot::PixelPack);
        if name == 0 {
            return Ok(None);
        }
        self.check_pixel_buffer(name, offset, len, cmd)?;
        let (gpu, gpu_size) = self
            .peek_buffer(name, Buffer::gpu)?
            .ok_or_else(|| GlError::invalid_operation(format!("{cmd}: the pixel buffer has no data store")))?;
        Ok(Some(PackTarget { name, gpu, gpu_size, offset }))
    }

    /// Records that the GPU wrote the buffer `name`: its shadow is stale and its version changes.
    pub fn buffer_written_by_gpu(&mut self, name: u32) {
        if let Some(b) = self.share.lock().buffers.get_mut(name) {
            b.gpu_wrote();
        }
    }

    /// Writes CPU-produced bytes into the buffer `name` (shadow and GPU, any alignment, in stream order); the part
    /// beyond the end of the buffer is dropped.
    pub fn write_buffer_bytes(&mut self, name: u32, offset: u64, data: &[u8]) {
        let share = self.share_ref();
        let mut t = share.lock();
        let Some(b) = t.buffers.get_mut(name) else { return };
        if offset >= b.size {
            return;
        }
        let n = data.len().min((b.size - offset) as usize);
        write_range(&mut self.buffer_env(), b, offset, &data[..n], false);
    }

    /// The GPU buffer, its allocated size and the GL size of the buffer `name`, once it has a data store.
    pub fn buffer_gpu(&self, name: u32) -> Option<(BufferId, u64, u64)> {
        let t = self.share.lock();
        let b = t.buffers.get(name)?;
        b.gpu.map(|g| (g, b.gpu_size, b.size))
    }
}

/// Copies `size` bytes of the source (`ro`) into `dst` at `wo`, recording GPU work; `same`: source and
/// destination are one buffer (WebGPU forbids copies within a buffer, they go through a temporary).
fn copy_range(env: &mut Env, src: &Source, ro: u64, dst: &mut Buffer, wo: u64, size: u64, same: bool) {
    let Some(dgpu) = dst.gpu else { return };
    if ro % 4 != 0 || wo % 4 != 0 || size % 4 != 0 {
        if let Some(bytes) = &src.bytes {
            write_range(env, dst, wo, bytes, false);
            return;
        }
        // GPU-side source: copy the covering aligned words to a temporary, then merge the bytes on the GPU.
        let start = ro & !3;
        let len = (ro + size).next_multiple_of(4) - start;
        let tmp = env.stream.temp_buffer("Twilight byte copy", len, buffer_usage::STORAGE | buffer_usage::COPY_DST);
        env.stream.command(Command::CopyBufferToBuffer { src: src.gpu, src_offset: start, dst: tmp, dst_offset: 0, size: len });
        byte_copy(env.stream, env.adapter, env.byte_copy, (tmp, ro - start), (dgpu, wo), size);
        if dst.shadow_valid {
            dst.gpu_wrote();
        } else {
            dst.version += 1;
        }
        return;
    }
    if same {
        let tmp = env.stream.temp_buffer("Twilight copy temp", size, buffer_usage::COPY_SRC | buffer_usage::COPY_DST);
        env.stream.command(Command::CopyBufferToBuffer { src: src.gpu, src_offset: ro, dst: tmp, dst_offset: 0, size });
        env.stream.command(Command::CopyBufferToBuffer { src: tmp, src_offset: 0, dst: dgpu, dst_offset: wo, size });
    } else {
        env.stream.command(Command::CopyBufferToBuffer { src: src.gpu, src_offset: ro, dst: dgpu, dst_offset: wo, size });
    }
    match &src.bytes {
        Some(bytes) if dst.shadow_valid => {
            dst.shadow[wo as usize..(wo + size) as usize].copy_from_slice(bytes);
            dst.shadow_dirty = dst.shadow_dirty.max((wo + size) as usize);
            dst.version += 1;
        }
        _ => dst.gpu_wrote(),
    }
}
