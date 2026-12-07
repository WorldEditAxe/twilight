//! Buffer objects (GL 4.6 chapter 6): objects, binding points, data, copies, clears, mappings.
//!
//! * `objects`: names, creation, deletion, binding of the generic targets, `glBufferData` / `glBufferStorage`.
//! * `bindings`: the binding points ([`BufferBindings`]), indexed bindings, binding queries.
//! * `data`: sub-data writes, copies, readbacks, invalidation, and the helpers the textures and framebuffers use.
//! * `bytecopy`: the compute shader that copies bytes at any alignment.
//! * `clear`: `glClearBuffer*Data`.
//! * `mapping`: `glMapBuffer*`, `glUnmapBuffer`, flushes, persistent and coherent mappings.
//!
//! Every non-sparse buffer keeps a CPU *shadow* of its contents while the CPU knows them (the TS engine's
//! default): reads that the shadow answers never wait for the GPU, and unaligned writes merge the covering 4-byte
//! words from it. The GPU writing the buffer (`Context::buffer_written_by_gpu`) invalidates the shadow; a blocking
//! read refreshes it. All GPU writes go through the context's `CommandStream`, so they are ordered with the
//! recorded work (the one exception is documented in `mapping`).

mod bindings;
pub(crate) mod bytecopy;
mod clear;
mod data;
mod dirty;
mod mapping;
pub use mapping::{MapMemory, ZeroPool};
mod objects;
mod pinned;

pub use bindings::{BufferBindings, IndexedBinding, Slot};
pub use data::PackTarget;
pub use objects::BufRef;

use gpu::{buffer_usage, BufferId, CommandStream, SharedAdapter};

use crate::query::Values;
use crate::types::GLenum;
use crate::{Context, GlResult};

pub(crate) use bytecopy::ByteCopy;
/// Uploads the application's writes to the persistent mapping of buffer `name` (only the bytes `[lo, hi)` of it) and to
/// pinned memory now: what a draw that reads that range of the buffer needs, before the CPU shadow or the GPU copy is read
/// (the draw is recorded before the next submit). The other mappings are looked at by the next submit.
pub(crate) fn sync_client_writes_range(ctx: &mut Context, name: u32, lo: u64, hi: u64) {
    mapping::sync_persistent_range(ctx, name, lo, hi);
    pinned::sync(ctx, true);
}

/// Uploads the application's writes to pinned memory now.
pub(crate) fn sync_pinned(ctx: &mut Context) {
    pinned::sync(ctx, false);
}

pub(crate) use mapping::{after_submit, before_submit, client_mapped_barrier, copy_back_futures, poll_copy_backs, wait_copy_backs, Mapping};

/// Usage of every GL buffer's GPU buffer: a GL buffer can be bound to any target.
pub(crate) const GPU_USAGE: u32 = buffer_usage::VERTEX
    | buffer_usage::INDEX
    | buffer_usage::UNIFORM
    | buffer_usage::STORAGE
    | buffer_usage::INDIRECT
    | buffer_usage::COPY_SRC
    | buffer_usage::COPY_DST
    | buffer_usage::QUERY_RESOLVE;

/// Indexed `GL_UNIFORM_BUFFER` binding points (`GL_MAX_UNIFORM_BUFFER_BINDINGS`, as the TS engine).
pub const MAX_UNIFORM_BUFFER_BINDINGS: usize = 84;
/// Indexed `GL_SHADER_STORAGE_BUFFER` binding points (more than the blocks a stage may use, as drivers report).
pub const MAX_SSBO_BINDINGS: usize = 96;
/// Indexed `GL_ATOMIC_COUNTER_BUFFER` binding points.
pub const MAX_ATOMIC_COUNTER_BINDINGS: usize = 8;
/// Indexed `GL_TRANSFORM_FEEDBACK_BUFFER` binding points (`GL_MAX_TRANSFORM_FEEDBACK_BUFFERS`).
pub const MAX_TRANSFORM_FEEDBACK_BUFFERS: usize = 4;
/// `GL_SPARSE_BUFFER_PAGE_SIZE_ARB`.
pub const SPARSE_BUFFER_PAGE_SIZE: u64 = 65536;

/// A buffer object (shared between the contexts of a share group).
#[derive(Debug)]
pub struct Buffer {
    /// The GPU buffer; `None` until `glBufferData` / `glBufferStorage` gives the object a data store.
    pub(crate) gpu: Option<BufferId>,
    /// Allocated size of the GPU buffer: the GL size plus slack (WebGPU bindings need at least the WGSL block
    /// size, which may exceed the GL buffer; reads past the end are undefined in GL, writes there are dropped).
    pub(crate) gpu_size: u64,
    /// The GL size (`GL_BUFFER_SIZE`).
    pub(crate) size: u64,
    pub(crate) usage: GLenum,
    pub(crate) immutable: bool,
    pub(crate) storage_flags: u32,
    /// CPU copy of the contents (`size` bytes), meaningful while `shadow_valid`; empty for sparse buffers.
    pub(crate) shadow: Vec<u8>,
    pub(crate) shadow_valid: bool,
    /// The bytes of `shadow` from here on are zeros (every write of the shadow moves it past what it wrote): a new
    /// store without data reuses the shadow of the same size, zeroing only up to here.
    pub(crate) shadow_dirty: usize,
    /// Bumped on every content change (uploads, GPU writes): derived caches and coherent copy-backs compare it.
    pub(crate) version: u64,
    /// The stream's retire epoch when the data store was allocated, if commands were recorded to initialize it (the
    /// initial data, the clear of a reused store): while the epoch is the same they are not submitted yet (see
    /// `submit_store_init`).
    pub(crate) store_init_epoch: Option<u64>,
    pub(crate) mapping: Option<Mapping>,
    /// AMD_pinned_memory: application memory backing the buffer (see `pinned`).
    pub(crate) pinned: Option<pinned::Pinned>,
    /// ARB_sparse_buffer: committed pages (`SPARSE_BUFFER_PAGE_SIZE` each) of a sparse buffer.
    pub(crate) sparse_pages: Option<Vec<bool>>,
    /// Whether the name has been bound or created (`glIsBuffer`): the core DSA commands accept a generated name
    /// and give it an object that is still not a buffer in that sense until it is bound (TS `everBound`).
    pub(crate) ever_bound: bool,
}

impl Buffer {
    /// An object without a data store.
    pub(crate) fn new() -> Self {
        Buffer {
            gpu: None,
            gpu_size: 0,
            size: 0,
            usage: crate::enums::GL_STATIC_DRAW,
            immutable: false,
            storage_flags: 0,
            shadow: Vec::new(),
            shadow_valid: true,
            shadow_dirty: 0,
            version: 0,
            store_init_epoch: None,
            mapping: None,
            pinned: None,
            sparse_pages: None,
            ever_bound: false,
        }
    }

    /// The GL size in bytes (`GL_BUFFER_SIZE`).
    pub fn size(&self) -> u64 {
        self.size
    }

    /// The GPU buffer and its allocated size (>= the GL size), once the buffer has a data store.
    pub fn gpu(&self) -> Option<(BufferId, u64)> {
        self.gpu.map(|g| (g, self.gpu_size))
    }

    /// Counts content changes: equal values mean equal contents.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Whether the buffer is mapped non-persistently (most commands then fail with `GL_INVALID_OPERATION`).
    pub fn is_mapped_non_persistent(&self) -> bool {
        self.mapping.as_ref().is_some_and(|m| m.access & crate::enums::GL_MAP_PERSISTENT_BIT == 0)
    }

    /// Whether `[offset, offset + size)` overlaps a non-persistent mapping (GL 4.6 section 6.3).
    pub(crate) fn mapped_range_overlaps(&self, offset: u64, size: u64) -> bool {
        match &self.mapping {
            Some(m) if m.access & crate::enums::GL_MAP_PERSISTENT_BIT == 0 => {
                offset < m.offset + m.length && m.offset < offset + size.max(1)
            }
            _ => false,
        }
    }

    /// Marks the contents as written by the GPU: the shadow is stale from now on.
    pub(crate) fn gpu_wrote(&mut self) {
        self.shadow_valid = false;
        self.version += 1;
    }
}

/// The parts of a [`Context`] that buffer operations record GPU work with, split off so that they can be used
/// while a buffer of the share group's table is borrowed.
pub(crate) struct Env<'a> {
    pub stream: &'a mut CommandStream,
    pub adapter: &'a SharedAdapter,
    pub byte_copy: &'a mut ByteCopy,
}

impl Context {
    /// Splits the buffer parts off the context (see [`Env`]).
    pub(crate) fn buffer_env(&mut self) -> Env<'_> {
        Env {
            stream: &mut self.stream,
            adapter: &self.adapter,
            byte_copy: &mut self.buffers.byte_copy,
        }
    }
}

/// `glGet*` of buffer state (binding points); `None`: not a buffer pname.
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    bindings::get_state(ctx, pname)
}

/// `glGet*i_v` of indexed buffer bindings; `None`: not a buffer pname.
pub(crate) fn get_indexed(ctx: &mut Context, pname: GLenum, index: u32) -> Option<GlResult<Values>> {
    bindings::get_indexed(ctx, pname, index)
}

/// Releases the context's own GPU objects when it is destroyed.
pub(crate) fn on_context_drop(ctx: &mut Context) {
    mapping::release_pending(ctx);
    let Context { stream, buffers, .. } = ctx;
    bytecopy::release(stream, &mut buffers.byte_copy);
}

#[cfg(test)]
pub(crate) mod spy;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_alloc;
