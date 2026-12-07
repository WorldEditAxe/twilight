//! Buffer names and objects: generation, creation, deletion, `glBufferData`, `glBufferStorage`, parameters.

use gpu::Command;

use super::{Buffer, Env, GPU_USAGE, SPARSE_BUFFER_PAGE_SIZE};
use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// How a command names its buffer: through a binding point or directly (`glNamed*`, DSA).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BufRef {
    /// The buffer bound to this target.
    Target(GLenum),
    /// The buffer with this name.
    Named(u32),
}

const USAGES: [GLenum; 9] = [
    GL_STREAM_DRAW,
    GL_STREAM_READ,
    GL_STREAM_COPY,
    GL_STATIC_DRAW,
    GL_STATIC_READ,
    GL_STATIC_COPY,
    GL_DYNAMIC_DRAW,
    GL_DYNAMIC_READ,
    GL_DYNAMIC_COPY,
];

impl Context {
    /// Whether binding a name that was never generated creates the buffer (compatibility profile, GL 4.6
    /// compatibility section 6.1.1, and native OpenGL ES, not WebGL-style ES); the core profile makes it `GL_INVALID_OPERATION`.
    pub(super) fn may_bind_unreserved(&self) -> bool {
        self.legacy_formats()
    }

    /// Makes sure `name` has a buffer object that counts as bound (`glIsBuffer`): a generated name gets its object
    /// at first bind, as GL specifies for `glBindBuffer`.
    pub(super) fn ensure_buffer_object(&mut self, name: u32, cmd: &str) -> GlResult<()> {
        let unreserved = self.may_bind_unreserved();
        let mut t = self.share.lock();
        if let Some(b) = t.buffers.get_mut(name) {
            b.ever_bound = true;
            return Ok(());
        }
        if !t.buffers.is_name(name) && !unreserved {
            return Err(GlError::invalid_operation(format!("{cmd}: {name} is not a buffer name")));
        }
        t.buffers.reserve(name);
        let mut b = Buffer::new();
        b.ever_bound = true;
        t.buffers.insert(name, b);
        Ok(())
    }

    /// EXT_direct_state_access: the `*EXT` commands create the object of any non-zero name (also a deleted one) the
    /// first time they name it. Name 0 and failures are left to the command.
    pub fn ext_buffer(&mut self, name: u32) {
        if name == 0 {
            return;
        }
        let mut t = self.share.lock();
        if !t.buffers.is_object(name) {
            t.buffers.reserve(name);
            t.buffers.insert(name, Buffer::new());
        }
        if let Some(b) = t.buffers.get_mut(name) {
            b.ever_bound = true;
        }
    }

    /// Resolves the buffer a command operates on to its name. `no_buffer` is the error of an empty binding point
    /// (`GL_INVALID_OPERATION` for most commands, `GL_INVALID_VALUE` for the clears).
    pub(super) fn resolve_buffer(&mut self, r: BufRef, cmd: &str, no_buffer: GLenum) -> GlResult<u32> {
        match r {
            BufRef::Target(target) => {
                let Some(slot) = super::Slot::from_target(target).filter(|&s| self.target_exists(s)) else {
                    return Err(GlError::invalid_enum(format!("{cmd}: invalid buffer target 0x{target:04X}")));
                };
                match self.bound_slot_name(slot) {
                    0 => Err(GlError { code: no_buffer, message: format!("{cmd}: no buffer bound to 0x{target:04X}").into() }),
                    n => Ok(n),
                }
            }
            BufRef::Named(name) => {
                // A generated name that was never bound has no object yet: "not the name of an existing buffer
                // object" (GL 4.6 sections 6.2, 6.3). glCreateBuffers and the EXT commands make the object.
                if name == 0 || !self.share.lock().buffers.is_object(name) {
                    return Err(GlError::invalid_operation(format!("{cmd}: {name} is not a buffer object")));
                }
                Ok(name)
            }
        }
    }

    /// `glGenBuffers`: reserves `n` names (their objects are created at first bind).
    pub fn gen_buffers(&mut self, n: i32) -> GlResult<Vec<u32>> {
        let n = usize::try_from(n).map_err(|_| GlError::invalid_value("glGenBuffers: n < 0"))?;
        Ok(self.share.lock().buffers.gen_names(n))
    }

    /// `glCreateBuffers`: `n` names with their objects.
    pub fn create_buffers(&mut self, n: i32) -> GlResult<Vec<u32>> {
        let n = usize::try_from(n).map_err(|_| GlError::invalid_value("glCreateBuffers: n < 0"))?;
        let mut t = self.share.lock();
        let names = t.buffers.gen_names(n);
        for &name in &names {
            let mut b = Buffer::new();
            b.ever_bound = true;
            t.buffers.insert(name, b);
        }
        Ok(names)
    }

    /// `glDeleteBuffers`: unbinds the buffers from this context's binding points and releases their GPU memory
    /// once the recorded work has been submitted. Other contexts of the share group keep stale names: a lookup that
    /// finds no object behaves as unbound.
    pub fn delete_buffers(&mut self, names: &[u32]) {
        let share = self.share_ref();
        let mut t = share.lock();
        for &name in names.iter().filter(|&&n| n != 0) {
            self.buffers.unbind(name);
            // The current vertex array's element buffer and vertex buffer bindings, and the bound transform feedback
            // object's bindings (GL 4.6 section 5.1.2).
            self.unbind_buffer_from_vertex_state(name);
            // The mapping (if any) is dropped with the buffer: deleting a mapped buffer unmaps it.
            // Kept alive while an unbound vertex array / transform feedback object still refers to it.
            if self.keep_buffer_for_containers(&mut t, name) {
                continue;
            }
            if let Some(b) = t.buffers.remove(name) {
                if let Some(gpu) = b.gpu {
                    self.stream.retire_store(gpu, b.gpu_size, store_usage(&b));
                }
            }
        }
    }

    /// `glIsBuffer`.
    pub fn is_buffer(&self, name: u32) -> bool {
        self.share.lock().buffers.get(name).is_some_and(|b| b.ever_bound)
    }

    /// `glBufferData` / `glNamedBufferData`. `data` holds at least `size` bytes, or is `None` (undefined contents,
    /// which read as zeros here).
    pub fn buffer_data(&mut self, r: BufRef, size: i64, data: Option<&[u8]>, usage: GLenum) -> GlResult<()> {
        const CMD: &str = "glBufferData";
        let name = self.resolve_buffer(r, CMD, GL_INVALID_OPERATION)?;
        if size < 0 {
            return Err(GlError::invalid_value(format!("{CMD}: size < 0")));
        }
        if !USAGES.contains(&usage) {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid usage 0x{usage:04X}")));
        }
        let size = size as u64;
        if !fits_gpu(size, self.limits().max_buffer_size) {
            return Err(GlError::out_of_memory(format!("{CMD}: {size} bytes exceed the maximum buffer size")));
        }
        if data.is_some_and(|d| (d.len() as u64) < size) {
            return Err(GlError::invalid_value(format!("{CMD}: data is smaller than size")));
        }
        let shadow = self.attribs.shadow_buffers;
        let share = self.share_ref();
        let mut t = share.lock();
        let locked = self.buffer_bindless_locked(&t.textures, name);
        let b = t.buffers.get_mut(name).ok_or_else(|| GlError::invalid_operation(format!("{CMD}: not a buffer")))?;
        if b.immutable {
            return Err(GlError::invalid_operation(format!("{CMD}: buffer has immutable storage")));
        }
        if locked {
            return Err(GlError::invalid_operation(format!("{CMD}: a bindless handle references a texture of the buffer")));
        }
        alloc_buffer(&mut self.buffer_env(), b, size, data, false, shadow).map_err(|_| oom(CMD, size))?;
        b.usage = usage;
        b.pinned = None;
        // Table 6.3: a mutable store can be mapped for reading and writing and updated, but not persistently.
        b.storage_flags = GL_MAP_READ_BIT | GL_MAP_WRITE_BIT | GL_DYNAMIC_STORAGE_BIT;
        Ok(())
    }

    /// `glBufferStorage` / `glNamedBufferStorage`.
    pub fn buffer_storage(&mut self, r: BufRef, size: i64, data: Option<&[u8]>, flags: u32) -> GlResult<()> {
        const CMD: &str = "glBufferStorage";
        let name = self.resolve_buffer(r, CMD, GL_INVALID_OPERATION)?;
        if size <= 0 {
            return Err(GlError::invalid_value(format!("{CMD}: size must be positive")));
        }
        let allowed = GL_DYNAMIC_STORAGE_BIT
            | GL_MAP_READ_BIT
            | GL_MAP_WRITE_BIT
            | GL_MAP_PERSISTENT_BIT
            | GL_MAP_COHERENT_BIT
            | GL_CLIENT_STORAGE_BIT
            | GL_SPARSE_STORAGE_BIT_ARB;
        if flags & !allowed != 0 {
            return Err(GlError::invalid_value(format!("{CMD}: invalid flags")));
        }
        let sparse = flags & GL_SPARSE_STORAGE_BIT_ARB != 0;
        let rw = GL_MAP_READ_BIT | GL_MAP_WRITE_BIT;
        if sparse && flags & rw != 0 {
            return Err(GlError::invalid_value(format!("{CMD}: sparse storage cannot be mapped")));
        }
        if flags & GL_MAP_PERSISTENT_BIT != 0 && flags & rw == 0 {
            return Err(GlError::invalid_value(format!("{CMD}: MAP_PERSISTENT_BIT requires MAP_READ_BIT or MAP_WRITE_BIT")));
        }
        if flags & GL_MAP_COHERENT_BIT != 0 && flags & GL_MAP_PERSISTENT_BIT == 0 {
            return Err(GlError::invalid_value(format!("{CMD}: MAP_COHERENT_BIT requires MAP_PERSISTENT_BIT")));
        }
        let size = size as u64;
        // (A sparse buffer is an address range, larger than a store if it wants: `gpu::SPARSE_RANGE_LABEL`.)
        if !sparse && !fits_gpu(size, self.limits().max_buffer_size) {
            return Err(GlError::out_of_memory(format!("{CMD}: {size} bytes exceed the maximum buffer size")));
        }
        if !sparse && data.is_some_and(|d| (d.len() as u64) < size) {
            return Err(GlError::invalid_value(format!("{CMD}: data is smaller than size")));
        }
        let shadow = self.attribs.shadow_buffers;
        let share = self.share_ref();
        let mut t = share.lock();
        let b = t.buffers.get_mut(name).ok_or_else(|| GlError::invalid_operation(format!("{CMD}: not a buffer")))?;
        if b.immutable {
            return Err(GlError::invalid_operation(format!("{CMD}: buffer already has immutable storage")));
        }
        alloc_buffer(&mut self.buffer_env(), b, size, if sparse { None } else { data }, sparse, shadow).map_err(|_| oom(CMD, size))?;
        b.immutable = true;
        self.share.note_immutable_buffer();
        b.storage_flags = flags;
        // Table 6.3.
        b.usage = GL_DYNAMIC_DRAW;
        Ok(())
    }

    /// `glBufferPageCommitmentARB` / `glNamedBufferPageCommitment*` (ARB_sparse_buffer): the pages are tracked;
    /// the storage stays allocated.
    pub fn buffer_page_commitment(&mut self, r: BufRef, offset: i64, size: i64, commit: bool) -> GlResult<()> {
        const CMD: &str = "glBufferPageCommitmentARB";
        let name = self.resolve_buffer(r, CMD, GL_INVALID_OPERATION)?;
        let mut t = self.share.lock();
        let b = t.buffers.get_mut(name).ok_or_else(|| GlError::invalid_operation(format!("{CMD}: not a buffer")))?;
        let buf_size = b.size;
        let Some(pages) = b.sparse_pages.as_mut() else {
            return Err(GlError::invalid_operation(format!("{CMD}: the buffer does not have sparse storage")));
        };
        if offset < 0 || size < 0 || (offset as u64).saturating_add(size as u64) > buf_size {
            return Err(GlError::invalid_value(format!("{CMD}: range out of bounds")));
        }
        let (offset, size) = (offset as u64, size as u64);
        if offset % SPARSE_BUFFER_PAGE_SIZE != 0 || (size % SPARSE_BUFFER_PAGE_SIZE != 0 && offset + size != buf_size) {
            return Err(GlError::invalid_value(format!("{CMD}: the range must be page aligned")));
        }
        let first = (offset / SPARSE_BUFFER_PAGE_SIZE) as usize;
        let end = (offset + size).div_ceil(SPARSE_BUFFER_PAGE_SIZE) as usize;
        let end = end.min(pages.len());
        pages[first..end].fill(commit);
        Ok(())
    }

    /// `glGetBufferParameteriv` / `i64v` and the named variants: the value of `pname`.
    pub fn buffer_parameter(&mut self, r: BufRef, pname: GLenum) -> GlResult<i64> {
        const CMD: &str = "glGetBufferParameter";
        let name = self.resolve_buffer(r, CMD, GL_INVALID_OPERATION)?;
        let es = self.is_native_es();
        let t = self.share.lock();
        let b = t.buffers.get(name).ok_or_else(|| GlError::invalid_operation(format!("{CMD}: not a buffer")))?;
        let m = b.mapping.as_ref();
        Ok(match pname {
            GL_BUFFER_SIZE => b.size as i64,
            GL_BUFFER_USAGE => i64::from(b.usage),
            GL_BUFFER_MAPPED => i64::from(m.is_some()),
            GL_BUFFER_ACCESS => i64::from(match m {
                // OES_mapbuffer: the initial value is the access of ES 2.0's only mapping, write-only.
                None if es => GL_WRITE_ONLY,
                None => GL_READ_WRITE,
                Some(m) => match (m.access & GL_MAP_READ_BIT != 0, m.access & GL_MAP_WRITE_BIT != 0) {
                    (true, true) => GL_READ_WRITE,
                    (true, false) => GL_READ_ONLY,
                    _ => GL_WRITE_ONLY,
                },
            }),
            GL_BUFFER_ACCESS_FLAGS => i64::from(m.map_or(0, |m| m.access)),
            GL_BUFFER_IMMUTABLE_STORAGE => i64::from(b.immutable),
            GL_BUFFER_STORAGE_FLAGS => i64::from(b.storage_flags),
            GL_BUFFER_MAP_OFFSET => m.map_or(0, |m| m.offset as i64),
            GL_BUFFER_MAP_LENGTH => m.map_or(0, |m| m.length as i64),
            _ => return Err(GlError::invalid_enum(format!("{CMD}: invalid pname 0x{pname:04X}"))),
        })
    }
}

/// Largest buffer that keeps a CPU shadow; bigger buffers start with an invalid shadow (reads then go to the GPU,
/// as after a GPU write) so that a huge `glBufferData` neither aborts nor needs that much host memory.
pub(super) const MAX_SHADOW_SIZE: u64 = 256 << 20;

/// Whether a buffer of GL size `size` keeps a CPU shadow.
pub(super) fn wants_shadow(size: u64, sparse: bool) -> bool {
    !sparse && size <= MAX_SHADOW_SIZE
}

/// The allocated GPU size of a buffer of GL size `size`: the size plus slack, rounded to 16 bytes.
pub(super) fn gpu_size_of(size: u64) -> Option<u64> {
    size.checked_add(16).and_then(|s| s.checked_next_multiple_of(16))
}

/// The size of the GPU buffer a data store of `gpu_size` bytes (`gpu_size_of`) gets: from 16 KiB to 64 MiB rounded up to a
/// size class (a power of two times 1, 1.25, 1.5 or 1.75), so that stores re-specified with slightly different sizes
/// (`glBufferData` of this frame's vertex count) reuse each other's GPU buffers (`store_buffer`) instead of making one
/// each; at most `max` (the device's buffer size limit). The bytes past the GL size are slack, zeroed like the rest.
pub(super) fn store_class(gpu_size: u64, max: u64) -> u64 {
    if !(16 << 10..=64 << 20).contains(&gpu_size) {
        return gpu_size;
    }
    let top = 1u64 << (63 - gpu_size.leading_zeros());
    let step = top / 4;
    let class = gpu_size.next_multiple_of(step);
    if class <= max { class } else { gpu_size }
}

/// The usage a retired store is pooled under. (A store that is a sparse address range is no store for a buffer of its size: the bit only keeps it out of their pool.)
fn store_usage(b: &Buffer) -> u32 {
    GPU_USAGE | if b.sparse_pages.is_some() { 0x8000_0000 } else { 0 }
}

/// Whether a buffer of GL size `size` can be allocated, judged by what is really allocated (`gpu_size_of`).
pub(super) fn fits_gpu(size: u64, max_buffer_size: u64) -> bool {
    gpu_size_of(size).is_some_and(|g| g <= max_buffer_size)
}

fn oom(cmd: &str, size: u64) -> GlError {
    GlError::out_of_memory(format!("{cmd}: cannot allocate {size} bytes"))
}

/// A zeroed shadow of `size` bytes, or `Err` when the host cannot provide it.
#[cfg(test)]
pub(super) fn alloc_shadow(size: u64) -> Result<Vec<u8>, ()> {
    alloc_shadow_from(size, &[])
}

/// A shadow of `size` bytes that starts with `src` (at most `size` bytes of it), zeros after, or `Err` when the host
/// cannot provide it. (Each byte is written once: a zeroed shadow comes from a zeroed allocation, which large ones
/// get as fresh pages without a fill.)
pub(super) fn alloc_shadow_from(size: u64, src: &[u8]) -> Result<Vec<u8>, ()> {
    let n = usize::try_from(size).map_err(|_| ())?;
    if src.is_empty() {
        if n == 0 {
            return Ok(Vec::new());
        }
        let layout = std::alloc::Layout::array::<u8>(n).map_err(|_| ())?;
        // SAFETY: `layout` has a size above 0; a zeroed allocation of the global allocator with the layout of `n` bytes
        // is the buffer of a `Vec<u8>` of length and capacity `n`, every byte initialized.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(());
        }
        return Ok(unsafe { Vec::from_raw_parts(ptr, n, n) });
    }
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| ())?;
    v.extend_from_slice(&src[..src.len().min(n)]);
    v.resize(n, 0);
    Ok(v)
}

/// (Re)allocates the data store of `b`: a new GPU buffer with `data` (at most `size` bytes of it) as contents, a
/// fresh shadow (none for sparse or very large buffers, or when the context disables shadows) and an implicit unmap. `Err` (nothing changed) when the
/// host memory for the shadow is not available: the caller reports `GL_OUT_OF_MEMORY`.
pub(super) fn alloc_buffer(env: &mut Env, b: &mut Buffer, size: u64, data: Option<&[u8]>, sparse: bool, shadow_buffers: bool) -> Result<(), ()> {
    let max = env.adapter.limits().max_buffer_size;
    let need = gpu_size_of(size).ok_or(())?;
    // (A sparse buffer larger than a piece of the adapter is an address range: `gpu::SPARSE_RANGE_LABEL`.)
    let range = sparse && need > gpu::sparse_piece_bytes(env.adapter.limits());
    let gpu_size = if range { need } else { store_class(need, max) };
    // Decided per allocation by the allocating context's `shadowBuffers` option, as in the TS engine.
    let keep_shadow = shadow_buffers && wants_shadow(size, sparse);
    let n = usize::try_from(size).unwrap_or(usize::MAX);
    let src = data.map_or(&[][..], |d| &d[..d.len().min(n)]);
    // Fallible work first, so that a failure leaves the old store alone. (A new store without data, orphaning one of
    // the same size, takes its shadow: zeros up to where it was written.)
    let reuse = keep_shadow && src.is_empty() && b.shadow.len() == n && n > 0;
    let shadow = if reuse {
        let mut old = std::mem::take(&mut b.shadow);
        old[..b.shadow_dirty.min(n)].fill(0);
        Some(old)
    } else if keep_shadow {
        Some(alloc_shadow_from(size, src)?)
    } else {
        None
    };
    b.mapping = None;
    if let Some(old) = b.gpu.take() {
        env.stream.retire_store(old, b.gpu_size, store_usage(b));
    }
    // A store of the same size retired by an earlier submit is reused (orphaning re-specifies one per frame).
    let (gpu, reused) = if range {
        (env.adapter.create_buffer(&gpu::BufferDesc { label: gpu::SPARSE_RANGE_LABEL, size: gpu_size, usage: GPU_USAGE }), false)
    } else {
        env.stream.store_buffer("Twilight buffer", gpu_size, GPU_USAGE)
    };
    let written = src.len().next_multiple_of(4) as u64;
    if !src.is_empty() {
        // (No command recorded since the last submission uses the store: an open render pass goes on.)
        if src.len() % 4 == 0 {
            env.stream.upload_unused_buffer(gpu, 0, src);
        } else {
            let mut padded = src.to_vec();
            padded.resize(src.len().next_multiple_of(4), 0);
            env.stream.upload_unused_buffer(gpu, 0, &padded);
        }
    }
    // A reused store holds stale bytes: the rest is zeroed as in a new one (the shadow is zeroed too).
    let clears = reused && written < gpu_size;
    if clears {
        env.stream.command_before_pass(Command::ClearBuffer { buffer: gpu, offset: written, size: None });
    }
    b.store_init_epoch = (clears || !src.is_empty()).then(|| env.stream.retire_epoch());
    b.gpu = Some(gpu);
    b.gpu_size = gpu_size;
    b.size = size;
    b.sparse_pages = sparse.then(|| vec![false; size.div_ceil(SPARSE_BUFFER_PAGE_SIZE) as usize]);
    match shadow {
        Some(shadow) => {
            b.shadow = shadow;
            b.shadow_dirty = src.len();
            b.shadow_valid = true;
        }
        None => {
            b.shadow = Vec::new();
            b.shadow_dirty = 0;
            b.shadow_valid = false;
        }
    }
    b.version += 1;
    Ok(())
}
