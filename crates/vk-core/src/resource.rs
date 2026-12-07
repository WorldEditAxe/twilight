//! Buffers, images, image views and samplers.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use gpu::{
    buffer_usage, texture_usage, AddressMode, BufferDesc, BufferId, CompareFunction, Extent3d, FilterMode, ReadSource,
    Resource, SamplerDesc, SamplerId, TextureAspect, TextureDesc, TextureDimension, TextureFormat, TextureId,
    TextureViewDesc, TextureViewId, ViewDimension,
};
use vk_types::*;

use crate::blocks::{BlockLayout, BlockStore};
use crate::depthrange::Range;
use crate::device::Device;
use crate::formats::{self, FormatInfo};
use crate::handle::np_handle;
use crate::memory::{diff_blocks, diff_blocks_at, refresh_blocks, BLOCK, DeviceMemory, PROTECTED_TYPE_BITS, UNPROTECTED_TYPE_BITS};
use crate::util::{align_up, diag, lock};

// ---------------------------------------------------------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------------------------------------------------------

#[derive(Clone)]
pub struct BufferBinding {
    pub memory: Arc<DeviceMemory>,
    pub offset: u64,
    pub gpu: BufferId,
    /// The other WebGPU buffers of a buffer larger than the adapter's largest (`gpu` is the first part of it, see [`Buffer::pieces`]).
    pub more: Vec<BufferId>,
}

/// The `gpu` of the binding of a sparse buffer whose WebGPU buffer is not made yet (0 is no handle, see `gpu::handles`). A sparse
/// buffer exists before any page of it does, and an application may make thousands of them and use none: the conformance tests of the
/// memory requirements make one of every size `2^n + 1` up to `maxBufferSize` for each combination of usages, and a WebGPU buffer made for
/// each at its full size is an allocation of that size in the GPU process, whose queue then takes minutes to work through (the
/// next call that waits for it, in the test after, ran into the watchdog). [`Buffer::binding`] and [`Buffer::gpu`], which every
/// user of the WebGPU buffer goes through, make it the first time they are asked; a buffer that never is does not cost one.
const NO_GPU: BufferId = BufferId(0);

/// The most separate ranges of a buffer that are remembered as written by the GPU.
const MAX_DIRTY_RANGES: usize = 16;

/// The most separate reads of a written buffer's blocks (more is one read of the span).
const MAX_READBACK_SPANS: usize = 4;
/// The bytes of mapped memory compared, uploaded or read back in one piece (a multiple of [`BLOCK`]): see
/// [`Buffer::upload_host_window`] and [`Buffer::download_gpu_writes`].
const HOST_SYNC_WINDOW: u64 = 64 << 20;

pub struct Buffer {
    pub dev: Arc<Device>,
    pub id: u64,
    pub size: u64,
    pub usage: VkBufferUsageFlags,
    /// `VK_BUFFER_CREATE_PROTECTED_BIT`.
    pub protected: bool,
    /// `VK_BUFFER_CREATE_SPARSE_BINDING_BIT`: memory comes from `vkQueueBindSparse` (see [`crate::sparse`]).
    pub sparse: bool,
    bound: Mutex<Option<BufferBinding>>,
    hashes: Mutex<Vec<u64>>,
    /// The GPU may have written the buffer since the shadow was last refreshed.
    pub gpu_dirty: AtomicBool,
    /// The byte ranges the GPU may have written since then, sorted and apart (what [`Buffer::download_gpu_writes`] reads back).
    dirty: Mutex<Vec<(u64, u64)>>,
    /// The application changed the buffer's memory since [`Buffer::take_host_dirty`] last asked.
    host_dirty: AtomicBool,
    /// Counts the changes of the contents (by the application or the GPU), for the mirrors of buffer views.
    version: AtomicU64,
    /// The parts of a sparse buffer that are bound, sorted (see [`crate::sparse_bind`]).
    sparse_segs: Mutex<Vec<crate::sparse_bind::BufferSeg>>,
    /// The stand-ins of ranges of a buffer of several WebGPU buffers that one binding has to hold: the offset, the length, the buffer.
    proxies: Mutex<Vec<(u64, u64, Arc<Buffer>)>>,
    /// The sparse buffers that hold the same contents as this one.
    alias_group: Mutex<Option<Arc<crate::sparse_bind::AliasGroup>>>,
    /// The pairs of ranges of this sparse buffer that are bound to the same memory.
    alias_ranges: Mutex<Vec<crate::sparse_bind::AliasRange>>,
    /// Whether `alias_ranges` has any: the ranges written since the last synchronization are kept in `written` then.
    intra_aliased: AtomicBool,
    /// Whether parts of the sparse buffer are not bound: what the GPU writes to them is discarded at the next synchronization
    /// point (`residencyNonResidentStrict`), so the writes are kept in `written` too.
    strict: AtomicBool,
    written: Mutex<Vec<(u64, u64)>>,
    /// The buffer over the memory of a linear image (or of one that tensors alias): the image's texels are in it, and commands
    /// that name the image do not name it (see [`crate::hostsync`]).
    image_backing: AtomicBool,
    /// What the host knows of the indices in the buffer (see [`crate::vertex_bounds`]).
    pub index_knowledge: Mutex<crate::vertex_bounds::IndexKnowledge>,
}

np_handle!(Buffer, VkBuffer);

/// WebGPU usage of a buffer created with Vulkan usage `usage`. Copies are always allowed (the engine uses them to
/// implement fills, updates and resolves).
pub fn gpu_buffer_usage(usage: VkBufferUsageFlags) -> u32 {
    let mut u = buffer_usage::COPY_SRC | buffer_usage::COPY_DST;
    // A buffer with a device address can be named by an address range of any descriptor (a descriptor heap's, a push data's), whatever
    // its usage says.
    let by_address = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT;
    if usage & (VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | by_address) != 0 {
        u |= buffer_usage::UNIFORM;
    }
    // Transfer buffers too: image transfers WebGPU cannot copy are compute passes that bind the buffer (`transfer`).
    // Transform feedback buffers are written by the compute passes that stand in for the capture.
    let storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
        | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT
        | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT
        | VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT
        | VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT
        // (Conditional rendering reads the condition in a compute pass: `exec`.)
        | VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
    // Vertex, index and indirect buffers too: draws the engine emulates (tessellation, vertex formats WebGPU cannot
    // fetch) read the vertices and indices in compute passes, and passes that patch draw commands read the commands.
    let pulled = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    if usage & (storage | pulled | by_address | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT) != 0 {
        u |= buffer_usage::STORAGE;
    }
    if usage & VK_BUFFER_USAGE_VERTEX_BUFFER_BIT != 0 {
        u |= buffer_usage::VERTEX;
    }
    if usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT != 0 {
        u |= buffer_usage::INDEX;
    }
    if usage & VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT != 0 {
        u |= buffer_usage::INDIRECT;
    }
    u
}

impl Buffer {
    /// The usage of a buffer created from a create info with the usage `usage` and the chain `p_next`: the 64-bit flags of
    /// `VkBufferUsageFlags2CreateInfo` replace it when chained (the bits no buffer of this device can use are dropped).
    ///
    /// # Safety
    /// `p_next` must be null or the head of a valid chain.
    pub unsafe fn extended_usage(usage: VkBufferUsageFlags, p_next: *const c_void) -> VkBufferUsageFlags {
        // SAFETY: a valid chain.
        match unsafe { crate::util::find::<VkBufferUsageFlags2CreateInfo>(p_next) } {
            Some(u) => (u.usage & u64::from(u32::MAX)) as VkBufferUsageFlags,
            None => usage,
        }
    }

    pub fn new(dev: &Arc<Device>, size: u64, usage: VkBufferUsageFlags) -> Result<Arc<Buffer>, VkResult> {
        Buffer::with_flags(dev, size, usage, 0)
    }

    /// A buffer created with `flags` (`VkBufferCreateFlags`).
    pub fn with_flags(dev: &Arc<Device>, size: u64, usage: VkBufferUsageFlags, flags: VkBufferCreateFlags) -> Result<Arc<Buffer>, VkResult> {
        Buffer::with_address(dev, size, usage, flags, None)
    }

    /// A buffer created with `flags`; a sparse buffer with a device address gets the address `requested` (the capture address of a replay)
    /// when there is one.
    pub fn with_address(dev: &Arc<Device>, size: u64, usage: VkBufferUsageFlags, flags: VkBufferCreateFlags, requested: Option<u64>) -> Result<Arc<Buffer>, VkResult> {
        if size == 0 || size > crate::instance::max_buffer_bytes(&dev.adapter) {
            return Err(VK_ERROR_OUT_OF_DEVICE_MEMORY);
        }
        let sparse = flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT != 0;
        let buffer = Arc::new(Buffer {
            dev: dev.clone(),
            id: dev.next_id(),
            size,
            usage,
            protected: flags & VK_BUFFER_CREATE_PROTECTED_BIT != 0,
            sparse,
            bound: Mutex::new(None),
            hashes: Mutex::new(Vec::new()),
            gpu_dirty: AtomicBool::new(false),
            dirty: Mutex::new(Vec::new()),
            host_dirty: AtomicBool::new(false),
            version: AtomicU64::new(1),
            sparse_segs: Mutex::new(Vec::new()),
            proxies: Mutex::new(Vec::new()),
            alias_group: Mutex::new(None),
            alias_ranges: Mutex::new(Vec::new()),
            intra_aliased: AtomicBool::new(false),
            // (A sparse buffer is not bound to anything yet.)
            strict: AtomicBool::new(sparse),
            written: Mutex::new(Vec::new()),
            image_backing: AtomicBool::new(false),
            index_knowledge: Mutex::new(Default::default()),
        });
        if sparse {
            dev.register_aliased_buffer(&buffer);
            // The memory bound to its pages decides what is resident and holds none of the contents. A stand-in memory keeps the
            // code that looks for the buffer's memory working.
            // (A buffer with a device address has a range of the address space of its own; the arena copies it like any other.)
            let memory = if usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT != 0 {
                let memory = DeviceMemory::with_address(buffer.gpu_size(), 0, &dev.addresses, requested)?;
                memory.add_buffer(&buffer);
                memory
            } else {
                DeviceMemory::new(buffer.gpu_size(), 0)
            };
            // (Its WebGPU buffer is made when something first asks for it, see [`NO_GPU`].)
            *lock(&buffer.bound) = Some(BufferBinding { memory, offset: 0, gpu: NO_GPU, more: Vec::new() });
        }
        Ok(buffer)
    }

    /// The range of device addresses of a sparse buffer (its stand-in memory owns it) is given back: a command buffer that recorded the
    /// buffer keeps the object alive after `vkDestroyBuffer`, but the range is free for the next buffer (a replay asks for it).
    pub fn release_sparse_address(&self) {
        if self.sparse {
            if let Some(b) = lock(&self.bound).as_ref() {
                b.memory.release_address();
            }
        }
    }

    fn create_gpu(&self) -> BufferId {
        self.create_part(self.gpu_size().min(self.dev.windows.segment))
    }

    fn create_part(&self, size: u64) -> BufferId {
        self.dev.adapter.create_buffer(&BufferDesc { label: "vk buffer", size, usage: gpu_buffer_usage(self.usage) | self.robust_storage_usage() })
    }

    /// The other parts of a buffer larger than a WebGPU buffer can be.
    fn create_more(&self) -> Vec<BufferId> {
        let segment = self.dev.windows.segment;
        if self.gpu_size() > segment {
            diag(&format!("a buffer of {} bytes is several WebGPU buffers", self.gpu_size()));
        }
        (1..self.gpu_size().div_ceil(segment)).map(|i| self.create_part((self.gpu_size() - i * segment).min(segment))).collect()
    }

    /// Whether the buffer is several WebGPU buffers (it is larger than the adapter's largest one).
    pub fn is_segmented(&self) -> bool {
        self.gpu_size() > self.dev.windows.segment
    }

    /// The WebGPU buffer of part `i` of the buffer.
    pub fn segment_gpu(&self, i: usize) -> Option<BufferId> {
        let b = self.binding()?;
        if i == 0 { Some(b.gpu) } else { b.more.get(i - 1).copied() }
    }

    /// Where the bytes `[offset, offset + len)` of the buffer are: the WebGPU buffer, the offset in it, and how many bytes, in order.
    pub fn pieces(&self, offset: u64, len: u64) -> Vec<(BufferId, u64, u64)> {
        let Some(b) = self.binding() else { return Vec::new() };
        let segment = self.dev.windows.segment;
        let mut out = Vec::with_capacity(1);
        let (mut at, end) = (offset, offset + len);
        while at < end {
            let i = at / segment;
            let n = ((i + 1) * segment).min(end) - at;
            let gpu = if i == 0 { b.gpu } else { match b.more.get(i as usize - 1) { Some(&g) => g, None => break } };
            out.push((gpu, at - i * segment, n));
            at += n;
        }
        out
    }

    /// The WebGPU buffer and the offset in it of bytes `[offset, offset + len)`, when one WebGPU buffer holds them all.
    pub fn locate(&self, offset: u64, len: u64) -> Option<(BufferId, u64)> {
        let segment = self.dev.windows.segment;
        let i = offset / segment;
        (len == 0 || (offset + len - 1) / segment == i).then(|| Some((self.segment_gpu(i as usize)?, offset - i * segment))).flatten()
    }

    /// The buffer of one piece that stands in for bytes `[offset, offset + len)` of this one (the caller copies the bytes in, and back if they
    /// are written), kept for the next use: a bind group made with it stays good.
    pub fn proxy(self: &Arc<Self>, offset: u64, len: u64) -> Option<Arc<Buffer>> {
        let mut proxies = lock(&self.proxies);
        if let Some((.., p)) = proxies.iter().find(|p| p.0 == offset && p.1 == len) {
            return Some(p.clone());
        }
        let p = Buffer::new(&self.dev, len, self.usage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT).ok()?;
        if p.bind(DeviceMemory::new(p.gpu_size(), 0), 0) != VK_SUCCESS {
            return None;
        }
        proxies.push((offset, len, p.clone()));
        Some(p)
    }

    /// The stand-in [`Buffer::proxy`] made for these bytes, if one was.
    pub fn proxy_of(&self, offset: u64, len: u64) -> Option<Arc<Buffer>> {
        lock(&self.proxies).iter().find(|p| p.0 == offset && p.1 == len).map(|p| p.2.clone())
    }

    /// `upload_chunked` to the WebGPU buffers that hold `[offset, offset + data.len())`.
    fn upload_pieces(&self, stream: &mut gpu::CommandStream, offset: u64, data: &[u8]) {
        let mut at = 0;
        for (gpu, local, n) in self.pieces(offset, data.len() as u64) {
            crate::memory::upload_chunked(stream, gpu, local, &data[at..at + n as usize]);
            at += n as usize;
        }
    }

    /// Reads bytes `[offset, offset + len)` from the WebGPU buffers that hold them.
    fn read_pieces(&self, offset: u64, len: u64) -> Option<Vec<u8>> {
        let a = &self.dev.adapter;
        let mut out = Vec::with_capacity(len as usize);
        for (gpu, local, n) in self.pieces(offset, len) {
            let rb = a.readback(&ReadSource::Buffer { buffer: gpu, offset: local, size: n });
            a.wait(rb.future, u64::MAX);
            let data = a.take_readback(rb.id);
            a.release_future(rb.future);
            let mut data = data?;
            data.resize(n as usize, 0);
            out.extend_from_slice(&data);
        }
        Some(out)
    }

    /// A number that changes whenever the buffer's contents may have.
    pub fn version(&self) -> u64 {
        self.version.load(Ordering::SeqCst)
    }

    /// Whether the application wrote the memory since the last call (the linear images use it to refresh their texture).
    pub fn mark_image_backing(&self) {
        self.image_backing.store(true, Ordering::Relaxed);
    }

    /// Whether the buffer holds the texels of an image (see the field).
    pub fn is_image_backing(&self) -> bool {
        self.image_backing.load(Ordering::Relaxed)
    }

    pub fn take_host_dirty(&self) -> bool {
        self.host_dirty.swap(false, Ordering::SeqCst)
    }

    /// Marks the memory as changed by something other than the GPU's own writes to the buffer: a linear image takes it into its
    /// texture before it is next read (see [`Buffer::take_host_dirty`]).
    pub fn mark_host_dirty(&self) {
        self.host_dirty.store(true, Ordering::SeqCst);
    }

    /// Size of the WebGPU buffer (a multiple of 16: WebGPU pads a uniform binding to 16 bytes, so a small buffer
    /// bound as a uniform buffer must have the room).
    pub fn gpu_size(&self) -> u64 {
        align_up(self.size.max(4), 16)
    }

    pub fn requirements(&self) -> VkMemoryRequirements {
        let memory_type_bits = if self.protected { PROTECTED_TYPE_BITS } else { UNPROTECTED_TYPE_BITS };
        if self.sparse {
            // (Pages of the sparse granularity: the buffer's range is bound in blocks of it.)
            return VkMemoryRequirements { size: align_up(self.size, crate::sparse::BLOCK_BYTES), alignment: crate::sparse::BLOCK_BYTES, memoryTypeBits: memory_type_bits };
        }
        VkMemoryRequirements { size: self.gpu_size(), alignment: 256, memoryTypeBits: memory_type_bits }
    }

    /// `vkBindBufferMemory`: creates the WebGPU buffer.
    /// A pipeline binds its uniform buffers as read-only storage (see `vk_shader::Robust`) when it has exact buffer checks
    /// (`robustBufferAccess2`, `pipelineRobustness`), when a shader asks for the length of a runtime array (its buffers are
    /// checked against their ranges whatever the device enabled: `vk_shader::needs_buffer_range`), and for the uniform blocks
    /// past the stage's budget (`uniform_storage_blocks`): any uniform buffer can be bound that way, so each has the usage.
    fn robust_storage_usage(&self) -> u32 {
        if self.usage & VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT != 0 {
            buffer_usage::STORAGE
        } else {
            0
        }
    }

    pub fn bind(self: &Arc<Self>, memory: Arc<DeviceMemory>, offset: u64) -> VkResult {
        let mut b = lock(&self.bound);
        if b.is_some() {
            return VK_ERROR_UNKNOWN;
        }
        if offset % 256 != 0 || offset + self.gpu_size() > memory.size {
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        // A WebGPU buffer the device has no memory for (after the adapter tried again) is an invalid object: the bind fails
        // with VK_ERROR_OUT_OF_DEVICE_MEMORY instead of the commands that use it being dropped.
        let oom = self.dev.adapter.out_of_memory_count();
        let gpu = self.create_gpu();
        let more = self.create_more();
        if self.dev.adapter.out_of_memory_count() != oom {
            for id in std::iter::once(gpu).chain(more) {
                self.dev.adapter.release(gpu::Resource::Buffer(id));
            }
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        let host = memory.is_host_visible();
        *b = Some(BufferBinding { memory: memory.clone(), offset, gpu, more });
        drop(b);
        if host {
            memory.add_buffer(self);
            self.dev.register_host_buffer(self);
        } else if memory.address.is_none() {
            // (A memory with an address lists the buffers bound to it itself, see `crate::bda::bind_buffer`.)
            memory.add_buffer(self);
        }
        self.join_aliases(&memory, offset);
        VK_SUCCESS
    }

    /// Buffers bound to the same bytes of one memory (the same offset and size) hold the same contents: they are an [`AliasGroup`]
    /// that is kept equal at the synchronization points (see `Exec::sync_alias_groups`), as the sparse buffers bound the same way are.
    /// (Buffers that overlap in part are not kept equal.)
    fn join_aliases(self: &Arc<Self>, memory: &Arc<DeviceMemory>, offset: u64) {
        let same = |other: &Arc<Buffer>| {
            !Arc::ptr_eq(other, self)
                && other.gpu_size() == self.gpu_size()
                && other.binding().is_some_and(|b| b.offset == offset && Arc::ptr_eq(&b.memory, memory))
        };
        let Some(other) = memory.buffers().into_iter().find(same) else { return };
        match other.alias_group() {
            Some(group) => {
                group.add(self);
                self.set_alias_group(Some(group));
            }
            None => {
                let group = Arc::new(crate::sparse_bind::AliasGroup::new(&[self.clone(), other.clone()]));
                self.dev.register_alias_group(&group);
                self.set_alias_group(Some(group.clone()));
                other.set_alias_group(Some(group));
            }
        }
    }

    /// The binding of `bound` with its WebGPU buffer made (see [`NO_GPU`]).
    fn made<'a>(&self, bound: &'a mut BufferBinding) -> &'a BufferBinding {
        if bound.gpu == NO_GPU {
            bound.gpu = self.create_gpu();
            bound.more = self.create_more();
        }
        bound
    }

    pub fn binding(&self) -> Option<BufferBinding> {
        lock(&self.bound).as_mut().map(|b| self.made(b).clone())
    }

    pub fn gpu(&self) -> Option<BufferId> {
        lock(&self.bound).as_mut().map(|b| self.made(b).gpu)
    }

    /// Whether the buffer's WebGPU buffer exists (a sparse buffer that nothing has used yet has none, see [`NO_GPU`]).
    pub fn has_gpu(&self) -> bool {
        lock(&self.bound).as_ref().is_some_and(|b| b.gpu != NO_GPU)
    }

    pub fn memory(&self) -> Option<Arc<DeviceMemory>> {
        lock(&self.bound).as_ref().map(|b| b.memory.clone())
    }

    /// The buffer's device address (`vkGetBufferDeviceAddress`): the address of its memory plus the bind offset. None
    /// while it is unbound or when its memory was allocated without the device address flag.
    pub fn device_address(&self) -> Option<u64> {
        let b = lock(&self.bound);
        let b = b.as_ref()?;
        b.memory.address.map(|a| a + b.offset)
    }

    /// The parts of a sparse buffer that are bound to host-visible memory (the application reads and writes those through its mapping).
    fn host_segs(&self) -> Vec<crate::sparse_bind::BufferSeg> {
        self.sparse_segs().iter().filter(|s| s.memory.is_host_visible()).cloned().collect()
    }

    /// The host-visible memories whose contents the buffer follows: the memory it is bound to, or the memories of the parts of a sparse buffer.
    pub fn host_memories(&self) -> Vec<Arc<DeviceMemory>> {
        if self.sparse {
            self.host_segs().into_iter().map(|s| s.memory).collect()
        } else {
            self.memory().into_iter().collect()
        }
    }

    /// The bytes of the host-visible memories of a sparse buffer laid out as the buffer (zeros elsewhere).
    fn host_view(&self, segs: &[crate::sparse_bind::BufferSeg]) -> Vec<u8> {
        let mut view = vec![0u8; self.gpu_size() as usize];
        for s in segs {
            let (start, len) = (s.start as usize, (s.end - s.start) as usize);
            s.memory.with_shadow(s.memory_offset, len, |d| view[start..start + len].copy_from_slice(d));
        }
        view
    }

    /// A part of a sparse buffer was bound to host-visible memory: it takes what the memory holds now (the next submission uploads only
    /// what the application changes after this).
    pub fn take_host_segment(&self, stream: &mut gpu::CommandStream, seg: &crate::sparse_bind::BufferSeg) {
        if self.gpu().is_none() {
            return;
        }
        // (A copy is a multiple of 4 bytes: the shadow reads as zeros past the end of the memory.)
        let len = (seg.end - seg.start).next_multiple_of(4) as usize;
        if let Some(bytes) = seg.memory.with_shadow(seg.memory_offset, len, |d| d.to_vec()) {
            self.upload_pieces(stream, seg.start, &bytes);
            self.host_dirty.store(true, Ordering::SeqCst);
            self.version.fetch_add(1, Ordering::SeqCst);
        }
        seg.memory.request_sync();
        diff_blocks(&self.host_view(&self.host_segs()), &mut lock(&self.hashes));
    }

    /// The parts of a sparse buffer in host-visible memory take what the application wrote there: the bytes of the memories laid out as the
    /// buffer (zeros elsewhere) are compared with what was seen last, and the changed bytes of the parts are uploaded.
    fn upload_sparse_host_changes(&self, stream: &mut gpu::CommandStream) {
        let segs = self.host_segs();
        if !segs.iter().any(|s| s.memory.needs_sync()) {
            return;
        }
        if self.gpu().is_none() {
            return;
        }
        let view = self.host_view(&segs);
        let changed = diff_blocks(&view, &mut lock(&self.hashes));
        for (offset, len) in changed {
            for s in &segs {
                // (A copy is a multiple of 4 bytes: past the end of a buffer the view holds zeros.)
                let (from, to) = ((s.start as usize).max(offset), (s.end as usize).min(offset + len).next_multiple_of(4).min(view.len()));
                if from < to {
                    self.upload_pieces(stream, from as u64, &view[from..to]);
                    self.host_dirty.store(true, Ordering::SeqCst);
                    self.version.fetch_add(1, Ordering::SeqCst);
                }
            }
        }
    }

    /// What the GPU wrote to the parts of a sparse buffer in host-visible memory goes to the shadows of those memories.
    fn download_sparse_gpu_writes(&self) {
        let segs = self.host_segs();
        let (Some(first), Some(last), Some(_)) = (segs.first(), segs.last(), self.gpu()) else { return };
        // One read for the span of the parts (they are sorted), 4-byte aligned.
        let (from, to) = (first.start & !3, ((last.end + 3) & !3).min(self.gpu_size()));
        if let Some(data) = self.read_pieces(from, to - from) {
            for s in &segs {
                let (start, len) = (s.start as usize, (s.end - s.start) as usize);
                if let Some(bytes) = data.get(start - from as usize..start - from as usize + len) {
                    s.memory.write_shadow(s.memory_offset, bytes);
                }
            }
            // What was read back is now what the GPU has: do not upload it again.
            diff_blocks(&self.host_view(&segs), &mut lock(&self.hashes));
        }
    }

    /// Uploads the blocks of the buffer the application changed through mapped memory.
    pub fn upload_host_changes(&self, stream: &mut gpu::CommandStream) {
        self.upload_host_changes_in_parts(stream, false);
    }

    /// [`Buffer::upload_host_changes`] where nothing is being executed into the stream (the sync before a batch runs): what is
    /// staged is submitted on the way once the stream holds enough (`submit_parts`), so a buffer of gigabytes the application filled
    /// costs a window of staging, not a second copy of itself.
    pub fn upload_host_changes_in_parts(&self, stream: &mut gpu::CommandStream, submit_parts: bool) {
        if self.sparse {
            return self.upload_sparse_host_changes(stream);
        }
        self.upload_host_window(stream, 0, self.gpu_size(), submit_parts);
    }

    /// Whether the next submit has to compare the memory the application maps with what the GPU has (see [`crate::hostsync`]).
    pub fn host_needs_sync(&self) -> bool {
        if self.sparse {
            return self.host_segs().iter().any(|s| s.memory.needs_sync());
        }
        self.binding().is_some_and(|b| b.memory.needs_sync())
    }

    /// [`Buffer::upload_host_changes`] for the blocks that hold bytes `[from, to)` of the buffer (`to` may be past its end): the
    /// others are looked at when something uses them.
    pub fn upload_host_range(&self, stream: &mut gpu::CommandStream, from: u64, to: u64) {
        self.upload_host_range_in_parts(stream, from, to, false);
    }

    /// [`Buffer::upload_host_range`], submitting on the way as [`Buffer::upload_host_changes_in_parts`] does.
    pub fn upload_host_range_in_parts(&self, stream: &mut gpu::CommandStream, from: u64, to: u64, submit_parts: bool) {
        if self.sparse {
            return self.upload_sparse_host_changes(stream);
        }
        self.upload_host_window(stream, from, to, submit_parts);
    }

    /// Compares the blocks that hold bytes `[from, to)` of the buffer with what the GPU has and uploads the changed ones, a window of
    /// [`HOST_SYNC_WINDOW`] bytes at a time, straight from the shadow (no copy of the changes is made). With `submit_parts` the stream
    /// is submitted between windows when it holds enough.
    fn upload_host_window(&self, stream: &mut gpu::CommandStream, from: u64, to: u64, submit_parts: bool) {
        let Some(b) = self.binding() else { return };
        if !b.memory.needs_sync() {
            return;
        }
        let (size, block) = (self.gpu_size(), BLOCK as u64);
        let (from, to) = (from / block * block, to.min(size).next_multiple_of(block).min(size));
        let mut start = from;
        while start < to {
            let end = (start + HOST_SYNC_WINDOW).min(to);
            let uploaded = b.memory.with_shadow(b.offset + start, (end - start) as usize, |data| {
                let mut hashes = lock(&self.hashes);
                let changed = diff_blocks_at(data, (start / block) as usize, size as usize, &mut hashes);
                for &(o, l) in &changed {
                    let at = o - start as usize;
                    self.upload_pieces(stream, o as u64, &data[at..at + l]);
                }
                !changed.is_empty()
            });
            if uploaded == Some(true) {
                self.host_dirty.store(true, Ordering::SeqCst);
                self.version.fetch_add(1, Ordering::SeqCst);
                // (Outside the memory's lock: a submission may release resources, and their memory with them.)
                if submit_parts && stream.flush_wanted() {
                    stream.flush_holding_transients();
                }
            }
            start = end;
        }
    }

    /// Copies what the GPU wrote into the memory's shadow (a no-op for device-local memory and unwritten buffers). Only the blocks the
    /// writes touched are read back: a buffer of a hundred megabytes that a dispatch wrote 4 KiB of costs 4 KiB.
    pub fn download_gpu_writes(&self) {
        if !self.gpu_dirty.swap(false, Ordering::SeqCst) {
            return;
        }
        let ranges = std::mem::take(&mut *lock(&self.dirty));
        // (Deferred waits, `gpu::defer`: a read that has to wait restarts the call, which is to find the ranges again.)
        if gpu::defer_active() {
            let before = gpu::defer_restarts();
            self.download_ranges(ranges.clone());
            if gpu::defer_restarts() != before {
                for (from, to) in ranges {
                    self.add_dirty(from, to);
                }
                self.gpu_dirty.store(true, Ordering::SeqCst);
            }
            return;
        }
        self.download_ranges(ranges);
    }

    /// [`Buffer::download_gpu_writes`] of `ranges`.
    fn download_ranges(&self, ranges: Vec<(u64, u64)>) {
        if self.sparse {
            return self.download_sparse_gpu_writes();
        }
        let Some(b) = self.binding() else { return };
        if !b.memory.is_host_visible() {
            return;
        }
        let size = self.gpu_size();
        let block = BLOCK as u64;
        // The blocks the ranges touch (neighbours merged); more than a few pieces are one read of the whole span.
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for (from, to) in ranges {
            let (from, to) = (from / block * block, to.next_multiple_of(block).min(size));
            if from >= to {
                continue;
            }
            match spans.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => spans.push((from, to)),
            }
        }
        if spans.len() > MAX_READBACK_SPANS {
            spans = vec![(spans[0].0, spans[spans.len() - 1].1)];
        }
        // (A span of gigabytes is read a window at a time: one read of all of it would hold it twice, in the GPU process and here.)
        let pieces = spans.into_iter().flat_map(|(from, to)| (from..to).step_by(HOST_SYNC_WINDOW as usize).map(move |s| (s, (s + HOST_SYNC_WINDOW).min(to))));
        for (from, to) in pieces {
            if let Some(data) = self.read_pieces(from, to - from) {
                b.memory.write_shadow(b.offset + from, &data);
                // What was read back is now what the GPU has: do not upload it again.
                refresh_blocks(&data, (from / block) as usize, size as usize, &mut lock(&self.hashes));
            }
        }
    }

    pub fn mark_gpu_written(&self) {
        self.mark_range_written(0, self.size);
    }

    /// The GPU wrote bytes `[offset, offset + size)`.
    pub fn mark_range_written(&self, offset: u64, size: u64) {
        if self.intra_aliased.load(Ordering::SeqCst) || self.strict.load(Ordering::SeqCst) {
            lock(&self.written).push((offset, (offset + size).min(self.size)));
        }
        self.add_dirty(offset, offset.saturating_add(size));
        self.touched();
    }

    /// Adds `[from, to)` to the ranges the GPU may have written (more than [`MAX_DIRTY_RANGES`] apart become their span).
    fn add_dirty(&self, from: u64, to: u64) {
        let to = to.min(self.size);
        if from >= to {
            return;
        }
        let mut d = lock(&self.dirty);
        let (mut lo, mut hi) = (from, to);
        d.retain(|&(a, b)| {
            let touching = a <= hi && lo <= b;
            if touching {
                lo = lo.min(a);
                hi = hi.max(b);
            }
            !touching
        });
        let at = d.partition_point(|&(a, _)| a < lo);
        d.insert(at, (lo, hi));
        if d.len() > MAX_DIRTY_RANGES {
            let span = (d[0].0, d[d.len() - 1].1);
            d.clear();
            d.push(span);
        }
    }

    fn touched(&self) {
        self.gpu_dirty.store(true, Ordering::SeqCst);
        self.version.fetch_add(1, Ordering::SeqCst);
    }

    /// The GPU changed the contents in a way that is not a write of the application's (the copy that keeps aliased ranges
    /// equal).
    pub fn mark_copied(&self) {
        self.add_dirty(0, self.size);
        self.touched();
    }

    /// The pairs of ranges of the sparse buffer that are bound to the same memory.
    pub fn alias_ranges(&self) -> Vec<crate::sparse_bind::AliasRange> {
        lock(&self.alias_ranges).clone()
    }

    pub fn set_alias_ranges(&self, ranges: Vec<crate::sparse_bind::AliasRange>) {
        self.intra_aliased.store(!ranges.is_empty(), Ordering::SeqCst);
        if ranges.is_empty() && !self.strict.load(Ordering::SeqCst) {
            lock(&self.written).clear();
        }
        *lock(&self.alias_ranges) = ranges;
    }

    /// Whether some of the sparse buffer is not bound (the writes to that are to be discarded, see [`Buffer::strict`]).
    pub fn set_strict(&self, strict: bool) {
        self.strict.store(strict, Ordering::SeqCst);
        if !strict && !self.intra_aliased.load(Ordering::SeqCst) {
            lock(&self.written).clear();
        }
    }

    /// Whether some of the sparse buffer is not bound (see [`Buffer::set_strict`]).
    pub fn has_unbound_parts(&self) -> bool {
        self.strict.load(Ordering::SeqCst)
    }

    /// The ranges written since the last call (only kept for a buffer with aliased ranges or unbound parts).
    pub fn take_written(&self) -> Vec<(u64, u64)> {
        crate::sparse_bind::merge_ranges(std::mem::take(&mut *lock(&self.written)))
    }

    /// The parts of the sparse buffer that are bound.
    pub fn sparse_segs(&self) -> std::sync::MutexGuard<'_, Vec<crate::sparse_bind::BufferSeg>> {
        lock(&self.sparse_segs)
    }

    /// The group of sparse buffers that hold the same contents as this one, if there is one.
    pub fn alias_group(&self) -> Option<Arc<crate::sparse_bind::AliasGroup>> {
        lock(&self.alias_group).clone()
    }

    pub fn set_alias_group(&self, group: Option<Arc<crate::sparse_bind::AliasGroup>>) {
        *lock(&self.alias_group) = group;
    }

    /// Bytes `[offset, offset + len)` of the buffer as the application wrote them. `None` when the buffer is not in
    /// host-visible memory or the GPU wrote it since (the shadow is stale then).
    pub fn host_bytes(&self, offset: u64, len: usize) -> Option<Vec<u8>> {
        let b = self.binding()?;
        if !b.memory.is_host_visible() || self.gpu_dirty.load(Ordering::SeqCst) {
            return None;
        }
        Some(b.memory.with_shadow(b.offset + offset, len, |d| d.to_vec()).unwrap_or_else(|| vec![0; len]))
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if let Some(b) = lock(&self.bound).take().filter(|b| b.gpu != NO_GPU) {
            self.dev.release_dropped(Resource::Buffer(b.gpu));
            for more in b.more {
                self.dev.release_dropped(Resource::Buffer(more));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Images
// ---------------------------------------------------------------------------------------------------------------

pub struct ImageBinding {
    pub memory: Option<Arc<DeviceMemory>>,
    pub offset: u64,
    pub tex: TextureId,
}

/// How a multisampled image lays its sample layers out in its texture. A texture has few array layers, so an image of more
/// layers times samples than that is folded: its layers are held in `blocks` blocks side by side in x, `per_block` layers (of every
/// sample) each, so that the samples of a layer stay in one block (see [`Image::sample_at`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SampleFold {
    pub per_block: u32,
    pub blocks: u32,
}

impl SampleFold {
    /// The layout of every other image: one block.
    pub const NONE: SampleFold = SampleFold { per_block: 0, blocks: 1 };

    /// The layout of an image of `layers` layers of `samples` samples in a texture of at most `max_layers` array layers.
    pub fn of(layers: u32, samples: u32, max_layers: u32) -> SampleFold {
        let fits = (max_layers / samples.max(1)).max(1);
        if samples <= 1 || layers <= fits {
            return SampleFold::NONE;
        }
        let blocks = layers.div_ceil(fits);
        SampleFold { per_block: layers.div_ceil(blocks), blocks }
    }

    pub fn is_folded(&self) -> bool {
        self.blocks > 1
    }
}

/// What the usage of a folded image may be: the passes that draw to the layers of a texture and the copies of its samples (the
/// resolve and the input attachment) address one block's layers, and are not made for the others.
/// The layers of an image kept in one texture when it has more than a texture can hold: a multiple of 6, so that the faces of a cube stay together.
pub fn layers_per_part(limit: u32) -> u32 {
    if limit >= 6 { limit - limit % 6 } else { limit.max(1) }
}

const FOLDED_USAGE: VkImageUsageFlags = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

pub struct Image {
    pub dev: Arc<Device>,
    pub id: u64,
    pub flags: VkImageCreateFlags,
    pub image_type: VkImageType,
    pub info: FormatInfo,
    pub extent: VkExtent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: u32,
    /// How the sample layers of a multisampled image are held by its texture.
    pub fold: SampleFold,
    pub usage: VkImageUsageFlags,
    bound: Mutex<Option<ImageBinding>>,
    views: Mutex<gpu::FxHashMap<TextureViewDesc, TextureViewId>>,
    /// The texture belongs to a swapchain, which releases it.
    pub external: bool,
    /// `VK_IMAGE_TILING_LINEAR`: the texels live in host-visible memory in the layout `vkGetImageSubresourceLayout`
    /// reports, and `backing` is the buffer over that memory. The texture is the GPU's copy of it: the execution of a
    /// command that reads the image refreshes the texture if the application wrote the memory, and one that writes
    /// the image copies the texture back.
    pub linear: bool,
    backing: std::sync::OnceLock<Arc<Buffer>>,
    /// The parts of a sparse image that are bound (see [`crate::sparse_bind`]).
    sparse_segs: Mutex<Vec<crate::sparse_bind::ImageSeg>>,
    /// A block-compressed format: the blocks as written (the texture holds the decoded texels, see [`crate::blocks`]).
    pub blocks: Option<BlockStore>,
    /// A multi-planar or packed 4:2:2 format: the image of each plane (see [`crate::ycbcr`]). The image itself has no
    /// texture; its planes' memory is one binding (offsets in plane order) or, for a disjoint image, one binding each.
    pub planes: Vec<Arc<Image>>,
    /// The images that hold the layers of an image of more layers than a texture can have, [`LAYERS_PER_PART`] each (it has no texture of its own):
    /// the commands on it are made on them, and a view of layers of one is a view of it.
    pub parts: Vec<Arc<Image>>,
    /// The images a view of another format of the same texel size reads and writes (see [`Image::alias`]).
    aliases: Mutex<Vec<(VkFormat, Arc<Image>)>>,
    /// The images that hold the same texels as this one (see [`PeerGroup`]).
    peers: Mutex<Option<Arc<PeerGroup>>>,
    /// The generation of the peer group this image's texture has the texels of.
    seen: AtomicU64,
    /// Whether parts of the sparse image are not bound: what is written to them is discarded (`residencyNonResidentStrict`).
    unbound: AtomicBool,
    /// The parts of this sparse image its peers share (`None`: all of it).
    shared: Mutex<Option<Vec<crate::sparse_bind::ImagePart>>>,
    /// The raw images of a block-compressed image's levels, or what links an image to the level it holds.
    block_views: BlockViews,
    /// The slabs of a 3D image's slices views read, or what links a slab to the slices it holds.
    slice_views: SliceViews,
    /// The range the depth of this float depth image is stored in, for `VK_EXT_depth_range_unrestricted` (see [`crate::depthrange`];
    /// [`Range::to_bits`], 0: not ranged).
    range: AtomicU64,
    /// The depth of this unorm depth image (held in a texture of other bits) may hold values rounded to the format's steps that a
    /// fragment would not hit unrounded: a clear to a depth between the steps, or texels copied in (see [`Image::holds_rounded_depth`]).
    rounded_depth: AtomicBool,
    /// The natively multisampled stand-in of a 4-sample image and where its newer texels are (see [`crate::native_ms`]).
    pub native: Mutex<crate::native_ms::NativeMs>,
}

np_handle!(Image, VkImage);

/// Images that share their texels: the aliases of an image (views of another format) and the images bound to the same
/// memory at the same offset with the same layout (`VK_IMAGE_CREATE_ALIAS_BIT`, planes viewed as images). Every image has
/// a texture of its own, so the peers are kept equal by copies: a command that writes an image makes it the writer of
/// the group (a new generation), and a command that uses a peer first copies the writer's texels into it if its
/// texture is of an older generation (see `Exec::peer_in`).
pub struct PeerGroup {
    state: Mutex<PeerState>,
}

struct PeerState {
    generation: u64,
    writer: Option<Weak<Image>>,
    members: Vec<Weak<Image>>,
}

impl PeerGroup {
    /// The generation of the texels and the image that wrote them last.
    pub fn state(&self) -> (u64, Option<Arc<Image>>) {
        let s = lock(&self.state);
        (s.generation, s.writer.as_ref().and_then(Weak::upgrade))
    }

    /// `img` wrote its texture: its texels are the group's from here.
    pub fn wrote(&self, img: &Arc<Image>) {
        let mut s = lock(&self.state);
        s.generation += 1;
        s.writer = Some(Arc::downgrade(img));
        img.seen.store(s.generation, Ordering::SeqCst);
    }
}

/// Where the texel views of a block-compressed image keep the blocks (`VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT`: a view
/// of an uncompressed format of the block's size reads each block as one texel). WebGPU's textures of compressed formats hold
/// no bytes to read, so such a view is a view of the raw image of its level ([`Image::raw_level`]): an uncompressed image of
/// the level's size in blocks whose texels are the blocks. The raw images and the blocks of the compressed image agree through
/// copies, which the commands that use either make first (`Exec::block_in`): a raw image the GPU wrote is copied to the blocks
/// before the compressed image is used, and the blocks stored since are copied to a raw image before it is.
#[derive(Default)]
pub struct BlockViews {
    /// On a block-compressed image: the raw image of each of its levels that has one.
    levels: Mutex<Vec<Option<Arc<Image>>>>,
    /// On a raw image and its aliases: the level they hold the blocks of.
    link: std::sync::OnceLock<BlockLink>,
    /// On a raw image: the number of stores into the blocks of its level that it holds (`u64::MAX`: none yet).
    synced: AtomicU64,
    /// On a raw image: the GPU wrote it (or an alias) since the blocks last took its texels.
    dirty: AtomicBool,
    /// On a block-compressed image: its texture has taken what the blocks, zeros until stored to, decode to.
    zero_blocks: AtomicBool,
    /// On an ASTC image: the image of the other flavour (sRGB for a UNORM image, UNORM for an sRGB one) that the views of that
    /// format read, made by the first such view. ASTC decodes the sRGB flavour from 8 bits and the linear one from 16, so each has
    /// a decoded texture of its own.
    twin: std::sync::OnceLock<Arc<Image>>,
    /// On that image of the other flavour: the image whose blocks it holds, and for each level how many stores into them it took.
    twin_of: std::sync::OnceLock<Weak<Image>>,
    twin_synced: Mutex<Vec<u64>>,
}

/// Where the views of some slices of a 3D image read the texels (`VK_EXT_image_sliced_view_of_3d`: a 3D view of a range of the slices
/// of a level, `VK_EXT_image_2d_view_of_3d`: a 2D view of a slice). WebGPU views a 3D texture as a whole 3D texture only, so such a
/// view is a view of an image of its own, the slab: a 3D image of the slices (a 2D array image of them, for 2D views) with a
/// texture of its own. The commands that use the view copy the slices into the slab first, and the ones that store through it
/// or render to it copy them back (see `Exec::slab_in`).
#[derive(Default)]
pub struct SliceViews {
    /// On a 3D image: the slabs made so far.
    slabs: Mutex<Vec<(SlabLink, Arc<Image>)>>,
    /// On a slab: the image and the slices it holds.
    link: std::sync::OnceLock<(Weak<Image>, SlabLink)>,
}

/// The slices of a level of a 3D image that a slab holds: `count` slices from `first` of level `mip`; `flat`: as the layers of
/// a 2D array image (else as the depth of a 3D one).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SlabLink {
    pub mip: u32,
    pub first: u32,
    pub count: u32,
    pub flat: bool,
}

/// The level of a block-compressed image that a raw image holds the blocks of.
#[derive(Clone)]
pub struct BlockLink {
    pub compressed: Weak<Image>,
    pub mip: u32,
    pub raw: Weak<Image>,
}

/// The sRGB or linear sibling of a format (the format a view of the texture may reinterpret it as).
pub fn srgb_sibling(f: TextureFormat) -> Option<TextureFormat> {
    let name = f.as_str();
    let want = match name.strip_suffix("-srgb") {
        Some(base) => base.to_string(),
        None => format!("{name}-srgb"),
    };
    TextureFormat::ALL.iter().copied().find(|t| t.as_str() == want)
}

/// The linear sibling of an sRGB format (`None` for any other).
pub fn srgb_linear_sibling(f: TextureFormat) -> Option<TextureFormat> {
    srgb_sibling(f).filter(|_| f.as_str().ends_with("-srgb"))
}

/// The slices a view of the 3D `image` reads when WebGPU cannot view them as they are, as `(first, count, flat)`: a 3D view of a range
/// of the slices of a level (`VkImageViewSlicedCreateInfoEXT`; the whole level is viewed as it is), and a 2D view of slices for
/// sampling, storing or rendering (an image of `VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT`; when the image is also
/// `VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT` a 2D view for an attachment is the texture's own slice).
fn slice_request(image: &Image, ci: &VkImageViewCreateInfo) -> Option<(u32, u32, bool)> {
    if image.image_type != VK_IMAGE_TYPE_3D || image.slice_views.link.get().is_some() || image.blocks.is_some() || image.samples != 1 {
        return None;
    }
    let r = ci.subresourceRange;
    if r.baseMipLevel >= image.mip_levels {
        return None;
    }
    let depth = image.mip_extent(r.baseMipLevel).2;
    let remaining = |first: u32, count: u32, all: u32| if count == VK_REMAINING_3D_SLICES_EXT || count == VK_REMAINING_ARRAY_LAYERS { all.saturating_sub(first) } else { count };
    match ci.viewType {
        VK_IMAGE_VIEW_TYPE_3D => {
            // SAFETY: the chain of a valid create info.
            let sliced = unsafe { crate::util::find::<VkImageViewSlicedCreateInfoEXT>(ci.pNext) }?;
            let count = remaining(sliced.sliceOffset, sliced.sliceCount, depth);
            (count > 0 && sliced.sliceOffset + count <= depth && !(sliced.sliceOffset == 0 && count == depth)).then_some((sliced.sliceOffset, count, false))
        }
        VK_IMAGE_VIEW_TYPE_2D | VK_IMAGE_VIEW_TYPE_2D_ARRAY if image.flags & VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT != 0 => {
            // SAFETY: the chain of a valid create info.
            let usage = unsafe { crate::util::find::<VkImageViewUsageCreateInfo>(ci.pNext) }.map_or(image.usage, |u| u.usage);
            let attached = usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) != 0;
            if attached && image.flags & VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT != 0 {
                return None;
            }
            let count = remaining(r.baseArrayLayer, r.layerCount, depth);
            (count > 0 && r.baseArrayLayer + count <= depth).then_some((r.baseArrayLayer, count, true))
        }
        _ => None,
    }
}

/// The WebGPU dimension of a texture backing an image. WebGPU's 1D textures have no mip chain, array layers or
/// attachment usage, so a 1D image is a 2D texture one texel high (the shader side samples it as the 2D
/// texture it is, as the OpenGL translator does for `sampler1D`).
fn gpu_dimension(t: VkImageType) -> TextureDimension {
    match t {
        VK_IMAGE_TYPE_3D => TextureDimension::D3,
        _ => TextureDimension::D2,
    }
}

impl Image {
    pub fn new(dev: &Arc<Device>, ci: &VkImageCreateInfo) -> Result<Arc<Image>, VkResult> {
        let mut info = formats::format_info(ci.format).ok_or_else(|| {
            diag(&format!("vkCreateImage: format {} has no WebGPU counterpart", ci.format));
            VK_ERROR_FORMAT_NOT_SUPPORTED
        })?;
        let props = dev.physical.image_format_properties(ci.format, ci.imageType, ci.tiling, ci.usage, ci.flags).inspect_err(|_| {
            diag(&format!(
                "vkCreateImage: format {} type {} tiling {} usage {:#x} flags {:#x} is not supported",
                ci.format, ci.imageType, ci.tiling, ci.usage, ci.flags
            ));
        })?;
        let e = ci.extent;
        if e.width == 0 || e.height == 0 || e.depth == 0 || ci.mipLevels == 0 || ci.arrayLayers == 0 {
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        if e.width > props.maxExtent.width || e.height > props.maxExtent.height || e.depth > props.maxExtent.depth
            || ci.arrayLayers > props.maxArrayLayers || ci.mipLevels > props.maxMipLevels
        {
            diag(&format!("vkCreateImage: {}x{}x{} with {} layers and {} levels exceeds the limits of format {}", e.width, e.height, e.depth, ci.arrayLayers, ci.mipLevels, ci.format));
            return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
        }
        let samples = ci.samples as u32;
        // (A layer of every sample of every layer: see `Image::sample_layer`.)
        let limits = dev.adapter.limits();
        let fold = SampleFold::of(ci.arrayLayers, samples, limits.max_texture_array_layers as u32);
        if props.sampleCounts & samples == 0 || (samples > 1 && (ci.mipLevels > 1 || ci.imageType != VK_IMAGE_TYPE_2D)) {
            diag(&format!("vkCreateImage: format {} has no {samples}-sample images (levels {}, type {}, counts {:#x})", ci.format, ci.mipLevels, ci.imageType, props.sampleCounts));
            return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
        }
        // (A folded image is as wide as its blocks side by side, and is only what the shaders and the transfers can address.)
        let sparse = ci.flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT) != 0;
        // An image of more layers than a texture can have is several images. (One of many samples whose texture would have to be folded and cannot be, too.)
        let cannot_fold = fold.is_folded()
            && (ci.usage & !FOLDED_USAGE != 0
                || sparse
                || ci.tiling != VK_IMAGE_TILING_OPTIMAL
                || info.is_depth_stencil()
                || info.conv != formats::Conv::Direct
                || info.block.is_some()
                || info.planar.is_some()
                || u64::from(e.width) * u64::from(fold.blocks) > limits.max_texture_dimension_2d as u64);
        let fold = if cannot_fold { SampleFold::NONE } else { fold };
        let parts = if matches!(ci.imageType, VK_IMAGE_TYPE_1D | VK_IMAGE_TYPE_2D) && !sparse && info.planar.is_none() && (cannot_fold || (samples == 1 && ci.arrayLayers > limits.max_texture_array_layers as u32)) {
            let per = layers_per_part(limits.max_texture_array_layers as u32 / samples.max(1));
            diag(&format!("vkCreateImage: {} layers of {samples} samples are kept in {} textures", ci.arrayLayers, ci.arrayLayers.div_ceil(per)));
            (0..ci.arrayLayers.div_ceil(per)).map(|i| Image::new(dev, &VkImageCreateInfo { arrayLayers: per.min(ci.arrayLayers - i * per), ..*ci })).collect::<Result<Vec<_>, _>>()?
        } else {
            Vec::new()
        };
        if let Some(b) = info.block {
            info.gpu = formats::decoded_format(&b);
        }
        if let Some(p) = info.planar {
            return Self::new_planar(dev, ci, info, p);
        }
        let image = Arc::new(Image {
            dev: dev.clone(),
            id: dev.next_id(),
            flags: ci.flags,
            image_type: ci.imageType,
            info,
            extent: e,
            mip_levels: ci.mipLevels,
            array_layers: ci.arrayLayers,
            samples,
            fold,
            usage: ci.usage,
            bound: Mutex::new(None),
            views: Mutex::new(Default::default()),
            // (An image made for a swapchain's image is bound to the swapchain's texture, which the swapchain releases.)
            // SAFETY: a valid chain.
            external: unsafe { crate::util::find::<VkImageSwapchainCreateInfoKHR>(ci.pNext) }.is_some_and(|s| s.swapchain.0 != 0),
            linear: ci.tiling == VK_IMAGE_TILING_LINEAR,
            backing: std::sync::OnceLock::new(),
            sparse_segs: Mutex::new(Vec::new()),
            blocks: info.block.map(|b| {
                let extent = [e.width, e.height, e.depth];
                BlockStore::new(BlockLayout::new(b, ci.imageType == VK_IMAGE_TYPE_3D, extent, ci.mipLevels, ci.arrayLayers), info.gpu)
            }),
            planes: Vec::new(),
            parts,
            aliases: Mutex::new(Vec::new()),
            peers: Mutex::new(None),
            seen: AtomicU64::new(0),
            unbound: AtomicBool::new(false),
            shared: Mutex::new(None),
            block_views: BlockViews { synced: AtomicU64::new(u64::MAX), ..BlockViews::default() },
            slice_views: SliceViews::default(),
            range: AtomicU64::new(0),
            rounded_depth: AtomicBool::new(false),
            native: Mutex::new(Default::default()),
        });
        if image.is_sparse() {
            image.bind_sparse_texture();
            // (Nothing is bound yet.)
            image.set_unbound_parts(true);
        }
        Ok(image)
    }

    /// An image created with `VK_IMAGE_CREATE_SPARSE_BINDING_BIT`: it is given memory by `vkQueueBindSparse`, not
    /// `vkBindImageMemory`.
    /// The range the depth is stored in, for `VK_EXT_depth_range_unrestricted` (see [`crate::depthrange`]); `None`: as a plain depth
    /// image stores it.
    pub fn range(&self) -> Option<Range> {
        Range::from_bits(self.range.load(Ordering::Relaxed))
    }

    /// Whether the depth may hold values rounded to the steps of the format that fragments, which a texture of other bits does not round,
    /// would not compare equal with: the draws into it round their depth (`pipeline::Graphics::round_depth`). Once set it stays: the
    /// fragments drawn after such a depth was written must keep comparing as they did.
    pub fn holds_rounded_depth(&self) -> bool {
        self.rounded_depth.load(Ordering::Relaxed)
    }

    /// The depth was written with values rounded to the format's steps (`exact`: the values are ones a fragment hits unrounded, as 0
    /// and 1 are). Only an image whose format's depth is rounded so ([`crate::formats::rounded_depth_max`]) keeps it.
    pub fn note_rounded_depth(&self, exact: bool) {
        if !exact && crate::formats::rounded_depth_max(self.info.vk).is_some() && self.info.gpu.has_depth() {
            self.rounded_depth.store(true, Ordering::Relaxed);
        }
    }

    pub fn is_ranged(&self) -> bool {
        self.range().is_some()
    }

    pub fn set_range(&self, range: Option<Range>) {
        let bits = range.map_or(0, Range::to_bits);
        if self.range.swap(bits, Ordering::Relaxed) != bits {
            IMAGE_EPOCH.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn is_sparse(&self) -> bool {
        self.flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT != 0
    }

    /// The parts of the sparse image that are bound.
    pub fn sparse_segs(&self) -> std::sync::MutexGuard<'_, Vec<crate::sparse_bind::ImageSeg>> {
        lock(&self.sparse_segs)
    }

    /// The sparse layout of the image (`None`: a format with no sparse block shape, or an image that is not sparse).
    pub fn sparse_layout(&self) -> Option<crate::sparse::Layout> {
        crate::sparse::layout(&self.info, self.image_type, self.extent, self.mip_levels, self.array_layers, self.samples)
    }

    /// An image of a multi-planar format: the parent of one image per plane.
    fn new_planar(dev: &Arc<Device>, ci: &VkImageCreateInfo, info: FormatInfo, p: crate::ycbcr::Planar) -> Result<Arc<Image>, VkResult> {
        let planes = (0..p.plane_count())
            .map(|i| {
                let (w, h) = p.plane_extent(i, ci.extent.width, ci.extent.height);
                let format = formats::format_info(p.plane_format(i)).ok_or(VK_ERROR_FORMAT_NOT_SUPPORTED)?;
                Ok(Arc::new(Image {
                    dev: dev.clone(),
                    id: dev.next_id(),
                    flags: ci.flags & !VK_IMAGE_CREATE_DISJOINT_BIT,
                    image_type: VK_IMAGE_TYPE_2D,
                    info: format,
                    extent: VkExtent3D { width: w, height: h, depth: 1 },
                    mip_levels: ci.mipLevels,
                    array_layers: ci.arrayLayers,
                    samples: 1,
                    fold: SampleFold::NONE,
                    usage: ci.usage,
                    bound: Mutex::new(None),
                    views: Mutex::new(Default::default()),
                    external: false,
                    linear: ci.tiling == VK_IMAGE_TILING_LINEAR,
                    backing: std::sync::OnceLock::new(),
                    sparse_segs: Mutex::new(Vec::new()),
                    blocks: None,
                    planes: Vec::new(),
            parts: Vec::new(),
                    aliases: Mutex::new(Vec::new()),
                    peers: Mutex::new(None),
                    seen: AtomicU64::new(0),
            unbound: AtomicBool::new(false),
                    shared: Mutex::new(None),
                    block_views: BlockViews::default(),
                    slice_views: SliceViews::default(),
            range: AtomicU64::new(0),
            rounded_depth: AtomicBool::new(false),
            native: Mutex::new(Default::default()),
                }))
            })
            .collect::<Result<Vec<_>, VkResult>>()?;
        let image = Arc::new(Image {
            dev: dev.clone(),
            id: dev.next_id(),
            flags: ci.flags,
            image_type: VK_IMAGE_TYPE_2D,
            info,
            extent: ci.extent,
            mip_levels: ci.mipLevels,
            array_layers: ci.arrayLayers,
            samples: 1,
            fold: SampleFold::NONE,
            usage: ci.usage,
            bound: Mutex::new(None),
            views: Mutex::new(Default::default()),
            external: false,
            linear: ci.tiling == VK_IMAGE_TILING_LINEAR,
            backing: std::sync::OnceLock::new(),
            sparse_segs: Mutex::new(Vec::new()),
            blocks: None,
            planes,
            parts: Vec::new(),
            aliases: Mutex::new(Vec::new()),
            peers: Mutex::new(None),
            seen: AtomicU64::new(0),
            unbound: AtomicBool::new(false),
            shared: Mutex::new(None),
            block_views: BlockViews::default(),
            slice_views: SliceViews::default(),
            range: AtomicU64::new(0),
            rounded_depth: AtomicBool::new(false),
            native: Mutex::new(Default::default()),
        });
        if image.is_sparse() {
            // (The planes are the sparse images: the binds of the image are binds of its planes, see `crate::sparse_bind::plane_ops`.)
            for plane in &image.planes {
                plane.bind_sparse_texture();
                plane.set_unbound_parts(true);
            }
        }
        Ok(image)
    }

    /// The image of the plane an aspect mask names, and the size in pixels of one texel of it: `(2, 1)` for the one
    /// plane of a packed 4:2:2 format (its offsets and extents in copies are in pixels), `(1, 1)` for the planes of the
    /// other formats (whose copy regions are in the plane's own texels). `None` for an image that is not planar and for
    /// a mask that names no plane.
    pub fn plane_target(&self, aspect: VkImageAspectFlags) -> Option<(&Arc<Image>, (u32, u32))> {
        let p = self.info.planar?;
        if p.is_packed() {
            return (aspect & VK_IMAGE_ASPECT_COLOR_BIT != 0 || aspect == VK_IMAGE_ASPECT_PLANE_0_BIT).then(|| (&self.planes[0], (2, 1)));
        }
        let i = p.plane_of_aspect(aspect)?;
        self.planes.get(i as usize).map(|plane| (plane, (1, 1)))
    }

    /// WebGPU views a texture as its own format or its sRGB sibling only, so a view of another format of the same texel
    /// size (`VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT`: `R8_UINT` over `R8_UNORM`, `R32_UINT` over `R8G8B8A8_UNORM`) is a view of
    /// an image of its own: the alias, a copy of the texels in the other format. The commands that use the view bring the
    /// alias up to date before they run and copy what they wrote back (see `Exec::sync_aliases`), so the image itself is
    /// always the one that holds the texels outside a draw, a dispatch or a render pass.
    pub fn alias(self: &Arc<Self>, format: VkFormat) -> Result<Arc<Image>, VkResult> {
        let mut list = lock(&self.aliases);
        if let Some((_, a)) = list.iter().find(|(f, _)| *f == format) {
            return Ok(a.clone());
        }
        let info = formats::format_info(format).ok_or(VK_ERROR_FORMAT_NOT_SUPPORTED)?;
        // (The alias of a linear image is a linear image over the same memory: the application sees what is drawn through it.)
        let feats = if self.linear { formats::linear_features(&info, self.dev.physical.features) } else { formats::optimal_features(&info, self.dev.physical.features) };
        let wanted = [
            (VK_IMAGE_USAGE_SAMPLED_BIT, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT),
            (VK_IMAGE_USAGE_STORAGE_BIT, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT),
            (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT),
            (VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT, VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT),
        ];
        let usage = wanted.iter().filter(|(u, f)| self.usage & u != 0 && feats & f != 0).fold(VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, |m, (u, _)| m | u);
        // SAFETY: the create info is plain data; the fields that matter are set below.
        let mut ci: VkImageCreateInfo = unsafe { std::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = self.image_type;
        ci.format = format;
        ci.extent = self.extent;
        ci.mipLevels = self.mip_levels;
        ci.arrayLayers = self.array_layers;
        ci.samples = self.samples as _;
        ci.tiling = if self.linear { VK_IMAGE_TILING_LINEAR } else { VK_IMAGE_TILING_OPTIMAL };
        ci.usage = usage;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        let a = Image::new(&self.dev, &ci)?;
        Image::link(self, &a);
        if let Some(link) = self.block_views.link.get() {
            // (An alias of a raw image stands for the same level.)
            let _ = a.block_views.link.set(link.clone());
        }
        list.push((format, a.clone()));
        drop(list);
        // (An alias is bound where its image is; the alias of a sparse image is a texture of its own, like the image.)
        let at = lock(&self.bound).as_ref().and_then(|b| b.memory.clone().map(|m| (m, b.offset)));
        if let Some((memory, offset)) = at {
            a.bind(memory, offset);
        } else if self.is_sparse() || self.block_views.link.get().is_some() || (self.external && lock(&self.bound).is_some()) {
            // (A presentable image has its texture from the swapchain, no memory: its alias is a texture of its own as well.)
            a.bind_sparse_texture();
        }
        Ok(a)
    }

    /// The raw image of mip level `mip` of a block-compressed image: an uncompressed image of the level's size in blocks whose
    /// texels are the blocks (`R32G32_UINT` for 64-bit blocks, `R32G32B32A32_UINT` for 128-bit ones), made on the first
    /// texel view of the level. It has a texture of its own; the commands that use it keep it equal to the blocks (see
    /// [`BlockViews`]).
    pub fn raw_level(self: &Arc<Self>, mip: u32) -> Result<Arc<Image>, VkResult> {
        let Some(store) = self.blocks.as_ref() else { return Err(VK_ERROR_FORMAT_NOT_SUPPORTED) };
        if mip >= self.mip_levels {
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        let mut levels = lock(&self.block_views.levels);
        levels.resize(self.mip_levels as usize, None);
        if let Some(raw) = &levels[mip as usize] {
            return Ok(raw.clone());
        }
        let format = match store.layout.block_bytes() {
            8 => VK_FORMAT_R32G32_UINT,
            16 => VK_FORMAT_R32G32B32A32_UINT,
            _ => return Err(VK_ERROR_FORMAT_NOT_SUPPORTED),
        };
        let [width, height, depth] = store.layout.mip_blocks(mip);
        let three = self.image_type == VK_IMAGE_TYPE_3D;
        // SAFETY: the create info is plain data; the fields that matter are set below.
        let mut ci: VkImageCreateInfo = unsafe { std::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT | if three { VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT } else { 0 };
        ci.imageType = self.image_type;
        ci.format = format;
        ci.extent = VkExtent3D { width, height, depth: if three { depth } else { 1 } };
        ci.mipLevels = 1;
        ci.arrayLayers = self.array_layers;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT
            | VK_IMAGE_USAGE_STORAGE_BIT
            | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
            | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT
            | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
            | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        let raw = Image::new(&self.dev, &ci)?;
        raw.bind_sparse_texture();
        let _ = raw.block_views.link.set(BlockLink { compressed: Arc::downgrade(self), mip, raw: Arc::downgrade(&raw) });
        levels[mip as usize] = Some(raw.clone());
        IMAGE_EPOCH.fetch_add(1, Ordering::Relaxed);
        Ok(raw)
    }

    /// The image of the other flavour of this ASTC image, in `format`; it takes the blocks stored here before it is used (see
    /// [`BlockViews`]).
    pub fn twin(self: &Arc<Self>, format: VkFormat) -> Result<Arc<Image>, VkResult> {
        if let Some(twin) = self.block_views.twin.get() {
            return Ok(twin.clone());
        }
        // SAFETY: the create info is plain data; the fields that matter are set below.
        let mut ci: VkImageCreateInfo = unsafe { std::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.flags = self.flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
        ci.imageType = self.image_type;
        ci.format = format;
        ci.extent = self.extent;
        ci.mipLevels = self.mip_levels;
        ci.arrayLayers = self.array_layers;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        let twin = Image::new(&self.dev, &ci)?;
        twin.bind_sparse_texture();
        let _ = twin.block_views.twin_of.set(Arc::downgrade(self));
        *lock(&twin.block_views.twin_synced) = vec![u64::MAX; self.mip_levels as usize];
        Ok(self.block_views.twin.get_or_init(|| twin).clone())
    }

    /// The slab of the slices `link` names of this 3D image: an image of its own that holds a copy of them while a command
    /// uses it (see [`SliceViews`]).
    pub fn slab(self: &Arc<Self>, link: SlabLink) -> Result<Arc<Image>, VkResult> {
        let mut list = lock(&self.slice_views.slabs);
        if let Some((_, slab)) = list.iter().find(|(l, _)| *l == link) {
            return Ok(slab.clone());
        }
        let (width, height, _) = self.mip_extent(link.mip);
        // SAFETY: the create info is plain data; the fields that matter are set below.
        let mut ci: VkImageCreateInfo = unsafe { std::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.flags = self.flags & (VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT);
        ci.imageType = if link.flat { VK_IMAGE_TYPE_2D } else { VK_IMAGE_TYPE_3D };
        ci.format = self.info.vk;
        ci.extent = VkExtent3D { width, height, depth: if link.flat { 1 } else { link.count } };
        ci.mipLevels = 1;
        ci.arrayLayers = if link.flat { link.count } else { 1 };
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = (self.usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)) | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        let slab = Image::new(&self.dev, &ci)?;
        slab.bind_sparse_texture();
        let _ = slab.slice_views.link.set((Arc::downgrade(self), link));
        list.push((link, slab.clone()));
        Ok(slab)
    }

    /// For a slab: the 3D image and the slices of it that this image holds.
    pub fn slab_link(&self) -> Option<(Arc<Image>, SlabLink)> {
        let (parent, link) = self.slice_views.link.get()?;
        Some((parent.upgrade()?, *link))
    }

    /// The ASTC image this image of the other flavour holds the blocks of.
    pub fn twin_of(&self) -> Option<Arc<Image>> {
        self.block_views.twin_of.get().and_then(Weak::upgrade)
    }

    /// For each level, the number of stores into the blocks of the image this one is the other flavour of that it has taken.
    pub fn twin_synced(&self) -> std::sync::MutexGuard<'_, Vec<u64>> {
        lock(&self.block_views.twin_synced)
    }

    /// The raw images the texel views of a block-compressed image made so far use.
    pub fn raw_levels(&self) -> Vec<Arc<Image>> {
        lock(&self.block_views.levels).iter().flatten().cloned().collect()
    }

    /// Whether a texel view of this block-compressed image was made (it has raw images).
    pub fn has_raw_levels(&self) -> bool {
        self.blocks.is_some() && lock(&self.block_views.levels).iter().any(Option::is_some)
    }

    /// The level of a block-compressed image that this raw image (or an alias of one) holds the blocks of.
    pub fn block_link(&self) -> Option<&BlockLink> {
        self.block_views.link.get()
    }

    /// The number of stores into the blocks of its level that this raw image holds (`u64::MAX`: none yet).
    pub fn raw_synced(&self) -> u64 {
        self.block_views.synced.load(Ordering::SeqCst)
    }

    pub fn set_raw_synced(&self, stores: u64) {
        self.block_views.synced.store(stores, Ordering::SeqCst);
    }

    /// Whether the GPU wrote this raw image since the blocks last took its texels.
    pub fn raw_dirty(&self) -> bool {
        self.block_views.dirty.load(Ordering::SeqCst)
    }

    pub fn set_raw_dirty(&self, dirty: bool) {
        self.block_views.dirty.store(dirty, Ordering::SeqCst);
    }

    /// Whether the texture of this block-compressed image has yet to take the texels its zero blocks decode to (a device with
    /// `zeroInitializeDeviceMemory`; see `Exec::zero_blocks_in`).
    pub fn zero_blocks_pending(&self) -> bool {
        self.blocks.is_some() && !self.block_views.zero_blocks.load(Ordering::SeqCst) && self.dev.enabled.has_feature("zeroInitializeDeviceMemory")
    }

    /// Whether this is the first time it is asked whether the texture of this block-compressed image has taken the decoded zero blocks.
    pub fn take_zero_blocks(&self) -> bool {
        !self.block_views.zero_blocks.swap(true, Ordering::SeqCst)
    }

    /// The group of images that share the texels of this one, if there are any.
    pub fn peer_group(&self) -> Option<Arc<PeerGroup>> {
        lock(&self.peers).clone()
    }

    /// Whether views of another format made images that hold this one's texels too (see [`Image::alias`]).
    pub fn has_aliases(&self) -> bool {
        !lock(&self.aliases).is_empty()
    }

    /// The natively multisampled stand-in of this 4-sample image (see [`crate::native_ms`]): an image of one sample in the books, of
    /// the same format, size and usage, whose texture is a WebGPU texture of 4 samples that is drawn to and read by the copies only.
    pub fn make_native_stand_in(self: &Arc<Self>) -> Option<Arc<Image>> {
        // SAFETY: plain data; the fields that matter are set below.
        let mut ci: VkImageCreateInfo = unsafe { std::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = self.info.vk;
        ci.extent = VkExtent3D { width: self.extent.width, height: self.extent.height, depth: 1 };
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = self.usage;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        let image = Image::new(&self.dev, &ci).ok()?;
        let mut view_formats = Vec::new();
        view_formats.extend(srgb_sibling(self.info.gpu).filter(|_| self.info.gpu.as_str().ends_with("-srgb")));
        let tex = self.dev.adapter.create_texture(&TextureDesc {
            label: "vk native multisample stand-in",
            size: Extent3d { width: self.extent.width, height: self.extent.height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: crate::native_ms::SAMPLES,
            dimension: gpu::TextureDimension::D2,
            format: self.info.gpu,
            usage: texture_usage::RENDER_ATTACHMENT | texture_usage::TEXTURE_BINDING,
            view_formats,
        });
        *lock(&image.bound) = Some(ImageBinding { memory: None, offset: 0, tex });
        Some(image)
    }

    /// The generation of the peer group this image's texture holds.
    pub fn seen(&self) -> u64 {
        self.seen.load(Ordering::SeqCst)
    }

    /// Whether some of the sparse image is not bound (see [`Image::unbound`]).
    pub fn has_unbound_parts(&self) -> bool {
        self.unbound.load(Ordering::SeqCst)
    }

    pub fn set_unbound_parts(&self, unbound: bool) {
        self.unbound.store(unbound, Ordering::SeqCst);
    }

    pub fn set_seen(&self, generation: u64) {
        self.seen.store(generation, Ordering::SeqCst);
    }

    /// The parts of this sparse image its peers share (`None`: all of it).
    pub fn shared_parts(&self) -> Option<Vec<crate::sparse_bind::ImagePart>> {
        lock(&self.shared).clone()
    }

    pub fn set_shared_parts(&self, parts: Option<Vec<crate::sparse_bind::ImagePart>>) {
        *lock(&self.shared) = parts;
    }

    /// Takes this image out of its peer group.
    pub fn unlink(&self) {
        let Some(group) = lock(&self.peers).take() else { return };
        lock(&group.state).members.retain(|m| m.as_ptr() != self as *const Image);
    }

    /// Puts `a` and `b` in one peer group.
    pub fn link(a: &Arc<Image>, b: &Arc<Image>) {
        let (ga, gb) = (a.peer_group(), b.peer_group());
        let group = match (ga, gb) {
            (Some(x), Some(y)) if Arc::ptr_eq(&x, &y) => return,
            (Some(x), Some(y)) => {
                // Two groups become one: the members of `y` join `x`.
                let moved: Vec<Weak<Image>> = std::mem::take(&mut lock(&y.state).members);
                for m in moved.iter().filter_map(Weak::upgrade) {
                    *lock(&m.peers) = Some(x.clone());
                    lock(&x.state).members.push(Arc::downgrade(&m));
                }
                return;
            }
            (Some(x), None) | (None, Some(x)) => x,
            (None, None) => Arc::new(PeerGroup { state: Mutex::new(PeerState { generation: 0, writer: None, members: Vec::new() }) }),
        };
        for img in [a, b] {
            let mut slot = lock(&img.peers);
            if slot.is_none() {
                *slot = Some(group.clone());
                lock(&group.state).members.push(Arc::downgrade(img));
            }
        }
    }

    /// Whether the texels of a bound image mean the same as those of `other` when both are bound to the same memory at
    /// the same offset: the same shape and texel size (what a view of the other format of a plane, or an image created
    /// to alias another, has).
    pub(crate) fn aliases_in_layout(&self, other: &Image) -> bool {
        let plain = |i: &Image| !i.linear && !i.external && i.blocks.is_none() && i.planes.is_empty() && !i.info.is_depth_stencil() && i.samples == 1;
        plain(self)
            && plain(other)
            && self.image_type == other.image_type
            && (self.extent.width, self.extent.height, self.extent.depth) == (other.extent.width, other.extent.height, other.extent.depth)
            && self.mip_levels == other.mip_levels
            && self.array_layers == other.array_layers
            && self.info.texel_bytes == other.info.texel_bytes
    }

    /// The index of the plane an aspect mask names, for a multi-planar image.
    pub fn plane_index(&self, aspect: VkImageAspectFlags) -> Option<usize> {
        let p = self.info.planar?;
        if p.is_packed() {
            return (aspect & VK_IMAGE_ASPECT_COLOR_BIT != 0 || aspect == VK_IMAGE_ASPECT_PLANE_0_BIT).then_some(0);
        }
        p.plane_of_aspect(aspect).map(|i| i as usize)
    }

    /// The memory requirements of one plane of a disjoint image.
    pub fn plane_requirements(&self, aspect: VkImageAspectFlags) -> Option<VkMemoryRequirements> {
        self.planes.get(self.plane_index(aspect)?).map(|p| p.requirements())
    }

    /// `vkBindImageMemory2` of one plane of a disjoint image.
    pub fn bind_plane(self: &Arc<Self>, aspect: VkImageAspectFlags, memory: Arc<DeviceMemory>, offset: u64) -> VkResult {
        // (An image of one plane, whatever its flags say, is bound whole.)
        if self.planes.is_empty() {
            return self.bind(memory, offset);
        }
        match self.planes.get(self.plane_index(aspect).unwrap_or(usize::MAX)) {
            Some(plane) => plane.bind(memory, offset),
            None => VK_ERROR_UNKNOWN,
        }
    }

    /// The offset of plane `i` in the image's memory: the sizes of the planes before it, or 0 for a disjoint image (each
    /// plane has a memory of its own).
    pub fn plane_offset(&self, i: usize) -> u64 {
        if self.flags & VK_IMAGE_CREATE_DISJOINT_BIT != 0 {
            0
        } else {
            self.planes[..i].iter().map(|p| p.requirements().size).sum()
        }
    }

    /// The create flags and usage of an image: `VkImageCreateFlags2CreateInfoKHR` and `VkImageUsageFlags2CreateInfoKHR`
    /// (`VK_KHR_extended_flags`) replace the members of the same name when they are chained. `None` when they name a bit
    /// beyond the 32 of the members, which no image has yet.
    ///
    /// # Safety
    /// `p_next` must be null or the head of a valid chain.
    pub unsafe fn extended_flags(flags: VkImageCreateFlags, usage: VkImageUsageFlags, p_next: *const c_void) -> Option<(VkImageCreateFlags, VkImageUsageFlags)> {
        // SAFETY: a valid chain.
        let (f2, u2) = unsafe { (crate::util::find::<VkImageCreateFlags2CreateInfoKHR>(p_next), crate::util::find::<VkImageUsageFlags2CreateInfoKHR>(p_next)) };
        let narrow = |v: u64| u32::try_from(v).ok();
        Some((
            match f2 {
                Some(f) => narrow(f.flags)?,
                None => flags,
            },
            match u2 {
                Some(u) => narrow(u.usage)?,
                None => usage,
            },
        ))
    }

    /// A presentable image of a swapchain: an image like any other (`ci` describes it), but with its texture from the
    /// start (there is no memory to bind) and a texture the swapchain releases, not the image.
    pub fn new_presentable(dev: &Arc<Device>, ci: &VkImageCreateInfo) -> Result<(Arc<Image>, TextureId), VkResult> {
        let mut image = Image::new(dev, ci)?;
        Arc::get_mut(&mut image).ok_or(VK_ERROR_UNKNOWN)?.external = true;
        let tex = image.make_texture();
        *lock(&image.bound) = Some(ImageBinding { memory: None, offset: 0, tex });
        Ok((image, tex))
    }

    /// An image the emulation makes for itself (the multisampled stand-in of a single-sampled attachment, see
    /// `Exec::enter_single`): it has its texture from the start, which it releases when it is dropped.
    pub fn new_transient(dev: &Arc<Device>, ci: &VkImageCreateInfo) -> Result<Arc<Image>, VkResult> {
        let image = Image::new(dev, ci)?;
        image.bind_sparse_texture();
        Ok(image)
    }

    /// Hands the texture and the views of a transient image to `stream`, which releases them once the commands recorded so far are
    /// submitted (dropping the image would destroy them while those commands still name them).
    pub fn release_with(&self, stream: &mut gpu::CommandStream) {
        for (_, v) in lock(&self.views).drain() {
            stream.release_after_submit(Resource::TextureView(v));
        }
        if let Some(b) = lock(&self.bound).take() {
            stream.release_after_submit(Resource::Texture(b.tex));
        }
    }

    /// `VkBindImageMemorySwapchainInfoKHR`: the image of an `external` image made with `VkImageSwapchainCreateInfoKHR`
    /// is the texture of a presentable image of the swapchain.
    pub fn bind_texture(&self, tex: TextureId) -> VkResult {
        let mut b = lock(&self.bound);
        if b.is_some() || !self.external {
            return VK_ERROR_UNKNOWN;
        }
        *b = Some(ImageBinding { memory: None, offset: 0, tex });
        drop(b);
        let aliases: Vec<Arc<Image>> = lock(&self.aliases).iter().map(|(_, a)| a.clone()).collect();
        for a in aliases {
            a.bind_sparse_texture();
        }
        VK_SUCCESS
    }

    pub fn mip_extent(&self, level: u32) -> (u32, u32, u32) {
        let d = |v: u32| (v >> level).max(1);
        (d(self.extent.width), d(self.extent.height), if self.image_type == VK_IMAGE_TYPE_3D { d(self.extent.depth) } else { 1 })
    }

    /// Bytes of all subresources in the Vulkan layout (tightly packed).
    pub fn byte_size(&self) -> u64 {
        if let Some(b) = &self.blocks {
            return b.layout.total_bytes();
        }
        let mut total = 0u64;
        for m in 0..self.mip_levels {
            let (w, h, d) = self.mip_extent(m);
            total += self.info.row_bytes(w) * h as u64 * d as u64 * self.array_layers as u64;
        }
        total * self.samples as u64
    }

    pub fn requirements(&self) -> VkMemoryRequirements {
        if let Some(first) = self.parts.first() {
            let size = self.parts.iter().map(|p| p.requirements().size.next_multiple_of(256)).sum();
            return VkMemoryRequirements { size, ..first.requirements() };
        }
        if let Some(first) = self.planes.first() {
            // The planes one after the other (a disjoint image is asked for each plane's: see `plane_requirements`).
            let size = self.planes.iter().map(|p| p.requirements().size).sum();
            return VkMemoryRequirements { size, ..first.requirements() };
        }
        if self.is_sparse() {
            // The opaque range every block and mip tail is bound in, in blocks of the sparse granularity.
            let size = self.sparse_layout().map_or_else(|| self.byte_size().max(1).next_multiple_of(crate::sparse::BLOCK_BYTES), |l| l.size);
            return VkMemoryRequirements { size, alignment: crate::sparse::BLOCK_BYTES, memoryTypeBits: if self.flags & VK_IMAGE_CREATE_PROTECTED_BIT != 0 { PROTECTED_TYPE_BITS } else { UNPROTECTED_TYPE_BITS } };
        }
        // Linear images are for host access: the host-visible memory types, and a device-local one (a device that shares its memory
        // with the host binds the texture whichever memory type it is of; the host reaches the texels of the host-visible types).
        VkMemoryRequirements { size: align_up(self.byte_size().max(256), 256), alignment: 256, memoryTypeBits: if self.flags & VK_IMAGE_CREATE_PROTECTED_BIT != 0 { PROTECTED_TYPE_BITS } else if self.linear { crate::memory::LINEAR_TYPE_BITS } else if self.usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT != 0 { UNPROTECTED_TYPE_BITS | crate::memory::LAZY_TYPE_BITS } else { UNPROTECTED_TYPE_BITS } }
    }

    /// The buffer over a linear image's memory.
    /// The offset in its memory the image is bound at.
    pub fn memory_offset(&self) -> Option<u64> {
        lock(&self.bound).as_ref().map(|b| b.offset)
    }

    pub fn linear_backing(&self) -> Option<&Arc<Buffer>> {
        self.backing.get()
    }

    pub fn is_depth_stencil(&self) -> bool {
        self.info.is_depth_stencil()
    }

    /// WebGPU usage for the texture: everything the format allows that Vulkan might need, because the engine
    /// implements clears, blits and resolves with passes and copies on any image.
    fn texture_usage(&self) -> u32 {
        let feats = formats::texture_features(&self.info, self.dev.physical.features);
        let mut u = texture_usage::COPY_SRC | texture_usage::COPY_DST | texture_usage::TEXTURE_BINDING;
        // The packed formats are filled by draws (see `crate::packedwrite`).
        if feats & (VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0 || self.info.conv != formats::Conv::Direct {
            u |= texture_usage::RENDER_ATTACHMENT;
        }
        if self.usage & VK_IMAGE_USAGE_STORAGE_BIT != 0 && formats::native_storage(&self.info, self.dev.physical.features) && formats::optimal_features(&self.info, self.dev.physical.features) & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT != 0 {
            u |= texture_usage::STORAGE_BINDING;
        }
        u
    }

    /// The WebGPU texture of the image (an image has one from the time it is bound to memory, a sparse one from its creation).
    fn make_texture(&self) -> TextureId {
        let mut view_formats = Vec::new();
        // (An sRGB image is resolved without its transfer function through the view of its linear sibling.)
        if self.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT != 0 || self.info.gpu.as_str().ends_with("-srgb") {
            view_formats.extend(srgb_sibling(self.info.gpu));
        }
        // The bytes of an emulated sRGB format are moved through a view of the linear sibling.
        if let Some(f) = crate::packedwrite::raw_view_format(self) {
            if !view_formats.contains(&f) {
                view_formats.push(f);
            }
        }
        // (A multisampled image is a texture of one layer per sample of each of its layers: see `Image::sample_layer`.)
        let size = Extent3d {
            width: self.extent.width * self.fold.blocks,
            height: self.extent.height,
            depth_or_array_layers: if self.image_type == VK_IMAGE_TYPE_3D { self.extent.depth } else { self.texture_layers() },
        };
        self.dev.adapter.create_texture(&TextureDesc {
            label: "vk image",
            size,
            mip_level_count: self.mip_levels,
            sample_count: 1,
            dimension: gpu_dimension(self.image_type),
            format: self.info.gpu,
            usage: self.texture_usage(),
            view_formats,
        })
    }

    /// A sparse image has its texture from the start: the memory bound to its blocks only decides what is resident, and
    /// nothing of the contents lives in it (see [`crate::sparse`]).
    fn bind_sparse_texture(self: &Arc<Self>) {
        let tex = self.make_texture();
        *lock(&self.bound) = Some(ImageBinding { memory: None, offset: 0, tex });
    }

    /// `vkBindImageMemory`: creates the WebGPU texture.
    pub fn bind(self: &Arc<Self>, memory: Arc<DeviceMemory>, offset: u64) -> VkResult {
        if !self.parts.is_empty() {
            let mut at = offset;
            for part in &self.parts {
                let r = part.bind(memory.clone(), at);
                if r != VK_SUCCESS {
                    return r;
                }
                at += part.requirements().size.next_multiple_of(256);
            }
            return VK_SUCCESS;
        }
        if !self.planes.is_empty() {
            let mut at = offset;
            for plane in &self.planes {
                let r = plane.bind(memory.clone(), at);
                if r != VK_SUCCESS {
                    return r;
                }
                at += plane.requirements().size;
            }
            return VK_SUCCESS;
        }
        let mut b = lock(&self.bound);
        if b.is_some() {
            return VK_ERROR_UNKNOWN;
        }
        if offset % 256 != 0 || offset + self.requirements().size > memory.size {
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        // (As `Buffer::bind`: a texture the device has no memory for fails the bind.)
        let oom = self.dev.adapter.out_of_memory_count();
        let tex = self.make_texture();
        if self.dev.adapter.out_of_memory_count() != oom {
            self.dev.adapter.release(gpu::Resource::Texture(tex));
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        // (An optimal image that tensors alias keeps its texels packed row by row in a buffer too: that is the layout a tensor of its
        // shape has, see `crate::tensor::Tensor::image_backing`.)
        if self.linear || self.usage & VK_IMAGE_USAGE_TENSOR_ALIASING_BIT_ARM != 0 {
            let backing = Buffer::new(&self.dev, self.byte_size().max(4), VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            match backing {
                Ok(buf) if buf.bind(memory.clone(), offset) == VK_SUCCESS => {
                    buf.mark_image_backing();
                    let _ = self.backing.set(buf);
                }
                _ => return VK_ERROR_OUT_OF_DEVICE_MEMORY,
            }
        }
        *b = Some(ImageBinding { memory: Some(memory.clone()), offset, tex });
        drop(b);
        // Images bound to the same bytes with the same layout hold the same texels; so do the aliases of this image.
        for other in memory.images() {
            let at = lock(&other.bound).as_ref().map(|b| b.offset);
            if at == Some(offset) && !Arc::ptr_eq(&other, self) && other.aliases_in_layout(self) {
                Image::link(&other, self);
            }
        }
        memory.add_image(self);
        // (The texels of a stencil-only image are zeroed before the first command names it: see `Exec::zero_fresh_stencil`.)
        if self.info.gpu == TextureFormat::Stencil8 {
            self.dev.note_fresh_stencil(self);
        }
        for tensor in memory.tensors() {
            tensor.link_image(self);
        }
        let aliases: Vec<Arc<Image>> = lock(&self.aliases).iter().map(|(_, a)| a.clone()).collect();
        for a in aliases {
            a.bind(memory.clone(), offset);
        }
        VK_SUCCESS
    }

    pub fn tex(&self) -> Option<TextureId> {
        lock(&self.bound).as_ref().map(|b| b.tex)
    }

    /// Whether the image is bound to `memory` at `offset` already.
    pub fn is_bound_to(&self, memory: &Arc<DeviceMemory>, offset: u64) -> bool {
        lock(&self.bound).as_ref().is_some_and(|b| b.offset == offset && b.memory.as_ref().is_some_and(|m| Arc::ptr_eq(m, memory)))
    }

    /// The array layer of the texture that holds sample `sample` of layer `layer` of the image. WebGPU multisamples few
    /// formats, in two counts, and no arrays, so a multisampled image is a single-sampled array texture of a layer for
    /// every sample of every layer, a draw to it one pass per sample (see `Exec::draw_once`).
    pub fn sample_layer(&self, layer: u32, sample: u32) -> u32 {
        layer * self.samples + sample
    }

    /// The array layers of the image's texture: those of every sample of every layer, or of the layers of a block of a folded image.
    pub fn texture_layers(&self) -> u32 {
        if self.fold.is_folded() { self.fold.per_block * self.samples } else { self.array_layers * self.samples }
    }

    /// The texel offset in x and the array layer of the texture that hold sample `sample` of layer `layer`
    /// ([`Image::sample_layer`] of an image that is not folded, whose blocks of layers are the columns of its texture).
    pub fn sample_at(&self, layer: u32, sample: u32) -> (u32, u32) {
        if !self.fold.is_folded() {
            return (0, self.sample_layer(layer, sample));
        }
        let per = self.fold.per_block;
        (self.extent.width * (layer / per), self.sample_layer(layer % per, sample))
    }

    /// How many layers from `layer` on (of this image's layer count) are in the block of `layer`.
    pub fn block_run(&self, layer: u32) -> u32 {
        if self.fold.is_folded() { self.fold.per_block - layer % self.fold.per_block } else { self.array_layers.saturating_sub(layer) }
    }

    /// A WebGPU view of the texture (cached; released with the image).
    pub fn gpu_view(&self, desc: TextureViewDesc) -> Option<TextureViewId> {
        let mut views = lock(&self.views);
        if let Some(v) = views.get(&desc) {
            return Some(*v);
        }
        let (tex, desc_for_gpu) = (self.tex()?, desc.clone());
        let v = self.dev.adapter.create_texture_view(tex, &desc_for_gpu);
        gpu::write_log::note_view(v, tex);
        views.insert(desc, v);
        Some(v)
    }

    /// Aspects of the image, as a Vulkan mask.
    pub fn aspects(&self) -> VkImageAspectFlags {
        self.info.aspects()
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        for (_, v) in lock(&self.views).drain() {
            self.dev.release_dropped(Resource::TextureView(v));
        }
        if !self.external {
            if let Some(b) = lock(&self.bound).take() {
                self.dev.release_dropped(Resource::Texture(b.tex));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Image views
// ---------------------------------------------------------------------------------------------------------------

pub struct ImageView {
    pub image: Arc<Image>,
    pub view_type: VkImageViewType,
    pub info: FormatInfo,
    pub aspect_mask: VkImageAspectFlags,
    pub base_mip: u32,
    pub mip_count: u32,
    pub base_layer: u32,
    pub layer_count: u32,
    /// The component mapping of the view (applied by the shaders' sampler state record).
    pub components: VkComponentMapping,
    /// `VkImageViewMinLodCreateInfoEXT::minLod`: the lowest level of detail a sampler reads through the view (0 without one).
    pub min_lod: f32,
    /// A view of a whole multi-planar image: the views of its planes (the texture of the view is those of its planes).
    pub planes: Vec<Arc<ImageView>>,
    /// The image of several parts, and its layer, that this view (of a stand-in) shows the layers of.
    pub parts_of: Option<(Arc<Image>, u32)>,
    /// How many layers of that image the view shows (more than the stand-in has, on a device whose textures have too few).
    pub parts_layers: u32,
    /// The views of those textures: the view's layer each starts at, and how many it shows.
    pub part_views: Vec<(u32, u32, Arc<ImageView>)>,
    /// A view whose format WebGPU cannot view the image's texture as: the image of that format that holds a copy of the
    /// texels while a command uses the view ([`Image::alias`]); every texture the view hands out is the alias's.
    pub alias: Option<Arc<Image>>,
    /// A view of an ASTC image with the decode mode `VK_FORMAT_E5B9G9R9_UFLOAT_PACK32` (`VK_EXT_astc_decode_mode`): the texels
    /// read are those of that format, without alpha (one) and without negative values.
    pub shared_exponent: bool,
    /// A 3D view of some of the slices of a level (`VK_EXT_image_sliced_view_of_3d`): the view of the whole level, which is what a
    /// sampler reads through it (the slices only limit the storage image).
    pub whole: Option<Arc<ImageView>>,
    /// The number descriptors of the view in a descriptor buffer hold (`VK_EXT_descriptor_buffer`): taken from the capture data
    /// the view was created with, else given when the first descriptor is made (0 until then).
    pub desc_id: AtomicU64,
    /// `VkImageViewSampleWeightCreateInfoQCOM` (`VK_QCOM_image_processing`): the record word of a sample weight view's filter (0 for
    /// any other view), see [`crate::image_processing::weight_word`].
    pub weight_word: u32,
}

np_handle!(ImageView, VkImageView);

impl ImageView {
    /// The residency record of the view (see `vk_shader::BindingEntry::residency`): which pages of its levels are bound. An
    /// image that is not sparse, or has no residency, has all of its texels resident (a record of no levels).
    pub fn residency_words(&self) -> Vec<u32> {
        let image = &self.image;
        let layout = image.sparse_layout().filter(|_| image.flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT != 0);
        let Some(a) = layout.as_ref().and_then(|l| l.aspects.iter().find(|a| a.aspect & self.aspect_mask != 0)) else { return vec![0; 8] };
        let parts: Vec<crate::sparse_bind::ImagePart> = image.sparse_segs().iter().map(|s| s.part).collect();
        let view = crate::sparse_bind::ViewPages {
            aspect: a.aspect,
            granularity: a.granularity,
            tail_first_lod: if a.mip_tail_size > 0 { a.mip_tail_first_lod } else { u32::MAX },
            three: image.image_type == VK_IMAGE_TYPE_3D,
            base_mip: self.base_mip,
            extents: (0..self.mip_count).map(|l| image.mip_extent(self.base_mip + l)).map(|(w, h, d)| [w, h, d]).collect(),
            base_layer: self.base_layer,
            layers: self.layer_count,
            samples: image.samples,
        };
        crate::sparse_bind::residency_words(&view, &parts)
    }

    pub fn new(image: &Arc<Image>, ci: &VkImageViewCreateInfo) -> Result<Arc<ImageView>, VkResult> {
        ImageView::build(image, ci, true)
    }

    /// [`ImageView::new`]; `slices` says whether the slices of a sliced view of a 3D image limit it (see [`SliceViews`]).
    fn build(image: &Arc<Image>, ci: &VkImageViewCreateInfo, slices: bool) -> Result<Arc<ImageView>, VkResult> {
        // A view of the layers of one part of an image of several is a view of that part.
        if let Some(first) = image.parts.first() {
            let per = first.array_layers;
            let r = ci.subresourceRange;
            let layers = if r.layerCount == VK_REMAINING_ARRAY_LAYERS { image.array_layers - r.baseArrayLayer } else { r.layerCount };
            let part = r.baseArrayLayer / per;
            if (r.baseArrayLayer + layers - 1) / per == part {
                let own = VkImageViewCreateInfo { subresourceRange: VkImageSubresourceRange { baseArrayLayer: r.baseArrayLayer - part * per, layerCount: layers, ..r }, ..*ci };
                return ImageView::build(&image.parts[part as usize], &own, slices);
            }
            // (A view of more than one has a stand-in, which takes their texels when it is used: see `Exec::sync_part_views`.)
            let stand_in_layers = layers.min(image.dev.adapter.limits().max_texture_array_layers as u32 / image.samples.max(1));
            let stand_in = Image::new(&image.dev, &VkImageCreateInfo {
                sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                pNext: std::ptr::null(),
                flags: image.flags,
                imageType: image.image_type,
                format: image.info.vk,
                extent: image.extent,
                mipLevels: image.mip_levels,
                arrayLayers: stand_in_layers,
                samples: image.samples as VkSampleCountFlagBits,
                tiling: VK_IMAGE_TILING_OPTIMAL,
                usage: image.usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                sharingMode: VK_SHARING_MODE_EXCLUSIVE,
                queueFamilyIndexCount: 0,
                pQueueFamilyIndices: std::ptr::null(),
                initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
            })?;
            if stand_in.bind(DeviceMemory::new(stand_in.requirements().size, 0), 0) != VK_SUCCESS {
                return Err(VK_ERROR_OUT_OF_DEVICE_MEMORY);
            }
            let own = VkImageViewCreateInfo { subresourceRange: VkImageSubresourceRange { baseArrayLayer: 0, layerCount: stand_in_layers, ..r }, ..*ci };
            let mut view = ImageView::build(&stand_in, &own, slices)?;
            // (What is drawn to the view goes to the texture of the layer.)
            let mut part_views = Vec::new();
            let mut at = r.baseArrayLayer;
            while at < r.baseArrayLayer + layers {
                let (k, local) = (at / per, at % per);
                let count = (per - local).min(r.baseArrayLayer + layers - at);
                let in_part = VkImageViewCreateInfo {
                    subresourceRange: VkImageSubresourceRange { baseArrayLayer: local, layerCount: count, ..r },
                    viewType: if image.image_type == VK_IMAGE_TYPE_1D { VK_IMAGE_VIEW_TYPE_1D_ARRAY } else { VK_IMAGE_VIEW_TYPE_2D_ARRAY },
                    ..*ci
                };
                part_views.push((at - r.baseArrayLayer, count, ImageView::build(&image.parts[k as usize], &in_part, slices)?));
                at += count;
            }
            let own_view = Arc::get_mut(&mut view).ok_or(VK_ERROR_INITIALIZATION_FAILED)?;
            own_view.parts_of = Some((image.clone(), r.baseArrayLayer));
            own_view.parts_layers = layers;
            own_view.part_views = part_views;
            own_view.layer_count = layers;
            return Ok(view);
        }
        // A view of one plane of a multi-planar image (with a format of the plane) is a view of the plane's own image.
        // (The one plane of a packed 4:2:2 image is viewed as an image of the plane's texel: `R8G8B8A8` for a texel of two pixels.)
        let packed_plane = image.info.planar.is_some_and(|p| p.is_packed()) && ci.format != image.info.vk;
        if packed_plane {
            return ImageView::new(image.planes.first().ok_or(VK_ERROR_INITIALIZATION_FAILED)?, &VkImageViewCreateInfo { subresourceRange: VkImageSubresourceRange { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, ..ci.subresourceRange }, ..*ci });
        }
        if image.info.planar.is_some_and(|p| !p.is_packed()) && ci.subresourceRange.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT == 0 {
            let plane = image.plane_index(ci.subresourceRange.aspectMask).and_then(|i| image.planes.get(i)).ok_or(VK_ERROR_INITIALIZATION_FAILED)?;
            let mut own = *ci;
            own.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            return ImageView::new(plane, &own);
        }
        let mut info = formats::format_info(ci.format).ok_or(VK_ERROR_FORMAT_NOT_SUPPORTED)?;
        // SAFETY: the chain of a valid create info.
        let min_lod = unsafe { crate::util::find::<VkImageViewMinLodCreateInfoEXT>(ci.pNext) }.map_or(0.0, |m| m.minLod.max(0.0));
        // A view of some slices of a 3D image is a view of the slab that holds them.
        if let Some((first, count, flat)) = slice_request(image, ci).filter(|_| slices) {
            let r = ci.subresourceRange;
            let slab = image.slab(SlabLink { mip: r.baseMipLevel, first, count, flat })?;
            let own = VkImageViewCreateInfo {
                subresourceRange: VkImageSubresourceRange { baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: if flat { count } else { 1 }, ..r },
                ..*ci
            };
            let mut view = ImageView::new(&slab, &own)?;
            // (A 3D view of some slices samples the whole level, as if it were not sliced.)
            if !flat {
                Arc::get_mut(&mut view).ok_or(VK_ERROR_INITIALIZATION_FAILED)?.whole = Some(ImageView::build(image, ci, false)?);
            }
            return Ok(view);
        }
        // A view of the whole of a multi-planar image (the one a sampler with a Y'CbCr conversion reads) is made of views of
        // the planes.
        if let Some(p) = image.info.planar.filter(|_| ci.subresourceRange.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT != 0) {
            if ci.format != image.info.vk {
                return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
            }
            let identity = VkComponentMapping { r: VK_COMPONENT_SWIZZLE_IDENTITY, g: VK_COMPONENT_SWIZZLE_IDENTITY, b: VK_COMPONENT_SWIZZLE_IDENTITY, a: VK_COMPONENT_SWIZZLE_IDENTITY };
            let planes = (0..p.plane_count())
                .map(|i| {
                    let mut own = *ci;
                    own.format = p.plane_format(i);
                    own.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                    own.components = identity;
                    ImageView::new(image.planes.get(i as usize).ok_or(VK_ERROR_INITIALIZATION_FAILED)?, &own)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let r = ci.subresourceRange;
            let mips = if r.levelCount == VK_REMAINING_MIP_LEVELS { image.mip_levels - r.baseMipLevel } else { r.levelCount };
            let layers = if r.layerCount == VK_REMAINING_ARRAY_LAYERS { image.array_layers - r.baseArrayLayer } else { r.layerCount };
            return Ok(Arc::new(ImageView {
                image: image.clone(),
                view_type: ci.viewType,
                info,
                aspect_mask: r.aspectMask,
                base_mip: r.baseMipLevel,
                mip_count: mips,
                base_layer: r.baseArrayLayer,
                layer_count: layers,
                components: ci.components,
                min_lod,
                planes,
                parts_of: None,
                parts_layers: 0,
                part_views: Vec::new(),
                alias: None,
                shared_exponent: false,
                whole: None,
                desc_id: AtomicU64::new(crate::descbuf::captured_id(ci.pNext)),
                weight_word: 0,
            }));
        }
        // A view of an uncompressed format of the block's size reads each block as a texel: it is a view of the raw image of the
        // level (one level: the view's size is the level's in blocks).
        if let (Some(b), None) = (image.info.block, info.block) {
            if image.flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT == 0
                || info.is_depth_stencil()
                || info.planar.is_some()
                || u64::from(info.texel_bytes) != b.block_bytes() as u64
            {
                return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
            }
            let r = ci.subresourceRange;
            let raw = image.raw_level(r.baseMipLevel)?;
            let own = VkImageViewCreateInfo { subresourceRange: VkImageSubresourceRange { baseMipLevel: 0, levelCount: 1, ..r }, ..*ci };
            return ImageView::new(&raw, &own);
        }
        // A block-compressed image is viewed as its own codec (and as the sRGB or linear flavour of it, which reads the
        // same decoded bytes), never as an uncompressed format or as another codec whose decoded texels look alike.
        let codec = |i: &FormatInfo| i.block.map(|b| vk_decode::Format { srgb: false, ..b });
        if codec(&info) != codec(&image.info) {
            return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
        }
        // A format of the same texel size is the same bytes read another way: the alias (an image of that format) holds them.
        let mut alias = None;
        if let (Some(b), Some(ib)) = (info.block, image.info.block) {
            if b.srgb == ib.srgb {
                // The view reads the image's decoded texture.
                info.gpu = image.info.gpu;
            } else if matches!(b.codec, vk_decode::Codec::Astc { .. }) && !b.hdr {
                // (ASTC decodes the sRGB flavour from 8 bits and the linear one from 16: the image of the other flavour has the
                // texture of that decode.)
                if image.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT == 0 {
                    return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
                }
                let twin = image.twin(ci.format)?;
                info.gpu = twin.info.gpu;
                alias = Some(twin);
            } else {
                // The sRGB or linear flavour of the other codecs decodes to the same bytes: the view reads them as that flavour.
                info.gpu = srgb_sibling(image.info.gpu).unwrap_or(info.gpu);
            }
        }
        // (The texture of an image of a format with no storage cannot be stored into, whichever format views it: an image of extended
        // usage that is stored into through a view of a format with storage reads the view through an alias, even when that format
        // is the sRGB flavour or the byte order of the image's.)
        let storage = |i: &FormatInfo| formats::optimal_features(i, image.dev.physical.features) & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT != 0;
        let stored_into_alias = info.vk != image.info.vk && image.info.block.is_none() && image.usage & VK_IMAGE_USAGE_STORAGE_BIT != 0 && !storage(&image.info) && storage(&info);
        if alias.is_none() && ((info.gpu != image.info.gpu && srgb_sibling(image.info.gpu) != Some(info.gpu)) || stored_into_alias) {
            let plain = |i: &FormatInfo| i.block.is_none() && !i.is_depth_stencil() && i.planar.is_none();
            if !plain(&info) || !plain(&image.info) || info.texel_bytes != image.info.texel_bytes {
                return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
            }
            alias = Some(image.alias(ci.format)?);
        }
        let r = ci.subresourceRange;
        let mips = if r.levelCount == VK_REMAINING_MIP_LEVELS { image.mip_levels - r.baseMipLevel } else { r.levelCount };
        // (The layers of a 2D view of a 3D image are the slices of its level.)
        let all_layers = if image.image_type == VK_IMAGE_TYPE_3D && ci.viewType != VK_IMAGE_VIEW_TYPE_3D { image.mip_extent(r.baseMipLevel).2 } else { image.array_layers };
        let layers = if r.layerCount == VK_REMAINING_ARRAY_LAYERS { all_layers.saturating_sub(r.baseArrayLayer) } else { r.layerCount };
        if r.baseMipLevel + mips > image.mip_levels || (image.image_type != VK_IMAGE_TYPE_3D && r.baseArrayLayer + layers > image.array_layers) {
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        Ok(Arc::new(ImageView {
            image: image.clone(),
            view_type: ci.viewType,
            info,
            aspect_mask: r.aspectMask,
            base_mip: r.baseMipLevel,
            mip_count: mips,
            base_layer: r.baseArrayLayer,
            layer_count: layers,
            components: ci.components,
            min_lod,
            planes: Vec::new(),
            parts_of: None,
            parts_layers: 0,
            part_views: Vec::new(),
            alias,
            // SAFETY: the chain of a valid create info.
            shared_exponent: info.block.is_some_and(|b| !b.srgb)
                && unsafe { crate::util::find::<VkImageViewASTCDecodeModeEXT>(ci.pNext) }.is_some_and(|d| d.decodeMode == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32),
            whole: None,
            desc_id: AtomicU64::new(crate::descbuf::captured_id(ci.pNext)),
            // SAFETY: the chain of a valid create info.
            weight_word: unsafe { crate::util::find::<VkImageViewSampleWeightCreateInfoQCOM>(ci.pNext) }.map_or(0, crate::image_processing::weight_word),
        }))
    }

    /// The image the textures of the view belong to: the alias of a view of another format, else the image.
    pub fn target(&self) -> &Arc<Image> {
        self.alias.as_ref().unwrap_or(&self.image)
    }

    fn format_override(&self) -> Option<TextureFormat> {
        (self.info.gpu != self.target().info.gpu).then_some(self.info.gpu)
    }

    fn aspect(&self) -> TextureAspect {
        formats::aspect(self.aspect_mask)
    }

    /// The WebGPU dimension a view of this type is sampled with.
    pub fn sampled_dimension(&self) -> ViewDimension {
        // (A multisampled image is read as the array of its sample layers.)
        if self.image.samples > 1 {
            return ViewDimension::D2Array;
        }
        match self.view_type {
            VK_IMAGE_VIEW_TYPE_1D | VK_IMAGE_VIEW_TYPE_2D => ViewDimension::D2,
            VK_IMAGE_VIEW_TYPE_1D_ARRAY | VK_IMAGE_VIEW_TYPE_2D_ARRAY => ViewDimension::D2Array,
            VK_IMAGE_VIEW_TYPE_CUBE => ViewDimension::Cube,
            VK_IMAGE_VIEW_TYPE_CUBE_ARRAY => ViewDimension::CubeArray,
            _ => ViewDimension::D3,
        }
    }

    /// Whether the shader's declaration `ty` of the binding fits this view: the sample type of a sampled texture, the
    /// format of a storage texture. Vulkan leaves the result of using a view the declaration does not fit undefined;
    /// WebGPU would reject the whole bind group instead.
    pub fn fits(&self, ty: gpu::BindingType) -> bool {
        use gpu::{BindingType as B, FormatKind as K, SampleType as S};
        if !self.planes.is_empty() {
            return true;
        }
        let kind = match self.aspect_mask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) {
            VK_IMAGE_ASPECT_STENCIL_BIT => K::Stencil,
            VK_IMAGE_ASPECT_DEPTH_BIT => K::Depth,
            _ => self.info.gpu.kind(),
        };
        match ty {
            B::Texture { sample_type, .. } => match sample_type {
                S::Float | S::UnfilterableFloat => matches!(kind, K::Float | K::Depth),
                S::Depth => kind == K::Depth,
                S::Sint => kind == K::Sint,
                S::Uint => matches!(kind, K::Uint | K::Stencil),
            },
            B::StorageTexture { format, .. } => self.info.gpu == format,
            _ => true,
        }
    }

    /// The dimension a shader that declares `wanted` reads this view with: its own, unless it is a single layer and the shader
    /// declares the other of the plain and the array type (`VK_KHR_maintenance11`: a descriptor of an array type holds a
    /// view of one layer of a plain image, and the other way round).
    fn dimension_for(&self, own: ViewDimension, wanted: Option<ViewDimension>) -> ViewDimension {
        match (own, wanted) {
            (ViewDimension::D2, Some(ViewDimension::D2Array)) | (ViewDimension::D2Array, Some(ViewDimension::D2)) if self.layer_count == 1 => wanted.unwrap_or(own),
            _ => own,
        }
    }

    /// The view bound as a sampled or storage texture.
    pub fn sampled(&self) -> Option<TextureViewId> {
        self.sampled_for(None)
    }

    /// [`ImageView::sampled`] for a shader that declares the texture with the dimension `wanted`.
    pub fn sampled_for(&self, wanted: Option<ViewDimension>) -> Option<TextureViewId> {
        if let Some(first) = self.planes.first() {
            return first.sampled();
        }
        let storage_like = self.image.image_type == VK_IMAGE_TYPE_3D;
        let n = self.image.samples;
        self.target().gpu_view(TextureViewDesc {
            format: self.format_override(),
            dimension: Some(self.dimension_for(self.sampled_dimension(), wanted)),
            aspect: self.aspect(),
            base_mip_level: self.base_mip,
            mip_level_count: Some(self.mip_count),
            base_array_layer: if storage_like || self.image.fold.is_folded() { 0 } else { self.base_layer * n },
            array_layer_count: Some(if storage_like { 1 } else if self.image.fold.is_folded() { self.image.texture_layers() } else { self.layer_count * n }),
        })
    }

    /// The view an integer cube map is sampled through: the array of its faces.
    pub fn sampled_faces(&self) -> Option<TextureViewId> {
        self.target().gpu_view(TextureViewDesc {
            format: self.format_override(),
            dimension: Some(ViewDimension::D2Array),
            aspect: self.aspect(),
            base_mip_level: self.base_mip,
            mip_level_count: Some(self.mip_count),
            base_array_layer: self.base_layer,
            array_layer_count: Some(self.layer_count),
        })
    }

    /// The view bound as a storage texture: a cube is bound as the array of its faces.
    pub fn storage(&self) -> Option<TextureViewId> {
        self.storage_for(None)
    }

    /// [`ImageView::storage`] for a shader that declares the texture with the dimension `wanted`.
    pub fn storage_for(&self, wanted: Option<ViewDimension>) -> Option<TextureViewId> {
        let dimension = match self.sampled_dimension() {
            ViewDimension::Cube | ViewDimension::CubeArray => ViewDimension::D2Array,
            d => self.dimension_for(d, wanted),
        };
        let storage_like = self.image.image_type == VK_IMAGE_TYPE_3D;
        // (A multisampled image is stored to as the array of its sample layers, a folded one as the array of its blocks' layers.)
        let n = self.image.samples;
        self.target().gpu_view(TextureViewDesc {
            format: self.format_override(),
            dimension: Some(dimension),
            aspect: self.aspect(),
            base_mip_level: self.base_mip,
            mip_level_count: Some(1),
            base_array_layer: if storage_like || self.image.fold.is_folded() { 0 } else { self.base_layer * n },
            array_layer_count: Some(if storage_like { 1 } else if self.image.fold.is_folded() { self.image.texture_layers() } else { self.layer_count * n }),
        })
    }

    /// The single-subresource view used as a render attachment (layer `layer` of the view).
    pub fn attachment(&self, layer: u32) -> Option<TextureViewId> {
        self.attachment_sample(layer, 0)
    }

    /// The view of sample `sample` of layer `layer` of the view as a render attachment (the sample layer of a
    /// multisampled image: the draws for each sample render to their own).
    pub fn attachment_sample(&self, layer: u32, sample: u32) -> Option<TextureViewId> {
        if let Some((v, l)) = self.in_part(layer) {
            return v.attachment_sample(l, sample);
        }
        let is_3d = self.image.image_type == VK_IMAGE_TYPE_3D;
        self.target().gpu_view(TextureViewDesc {
            format: self.format_override(),
            dimension: Some(if is_3d { ViewDimension::D3 } else { ViewDimension::D2 }),
            aspect: if self.info.is_depth_stencil() { TextureAspect::All } else { self.aspect() },
            base_mip_level: self.base_mip,
            mip_level_count: Some(1),
            base_array_layer: if is_3d { 0 } else { self.image.sample_layer(self.base_layer + layer, sample) },
            array_layer_count: Some(1),
        })
    }

    /// The texture, level and array layer that [`ImageView::attachment_sample`] views (of a view of a 2D image).
    pub fn attachment_subresource(&self, layer: u32, sample: u32) -> Option<(TextureId, u32, u32)> {
        if let Some((v, l)) = self.in_part(layer) {
            return v.attachment_subresource(l, sample);
        }
        Some((self.target().tex()?, self.base_mip, self.image.sample_layer(self.base_layer + layer, sample)))
    }

    /// The linear sibling of the view's sRGB format: the format a resolve that skips the transfer function reads and writes.
    pub fn raw_format(&self) -> Option<TextureFormat> {
        srgb_linear_sibling(self.info.gpu)
    }

    /// [`ImageView::attachment_sample`] of the view through its linear sibling format `format`.
    pub fn attachment_as(&self, layer: u32, format: TextureFormat) -> Option<TextureViewId> {
        if let Some((v, l)) = self.in_part(layer) {
            return v.attachment_as(l, format);
        }
        let is_3d = self.image.image_type == VK_IMAGE_TYPE_3D;
        self.target().gpu_view(TextureViewDesc {
            format: Some(format),
            dimension: Some(if is_3d { ViewDimension::D3 } else { ViewDimension::D2 }),
            aspect: self.aspect(),
            base_mip_level: self.base_mip,
            mip_level_count: Some(1),
            base_array_layer: if is_3d { 0 } else { self.image.sample_layer(self.base_layer + layer, 0) },
            array_layer_count: Some(1),
        })
    }

    /// [`ImageView::samples`] through the linear sibling format `format`.
    pub fn samples_as(&self, layer: u32, format: TextureFormat) -> Option<TextureViewId> {
        if let Some((v, l)) = self.in_part(layer) {
            return v.samples_as(l, format);
        }
        self.target().gpu_view(TextureViewDesc {
            format: Some(format),
            dimension: Some(ViewDimension::D2Array),
            aspect: self.aspect(),
            base_mip_level: self.base_mip,
            mip_level_count: Some(1),
            base_array_layer: self.image.sample_layer(self.base_layer + layer, 0),
            array_layer_count: Some(self.image.samples),
        })
    }

    /// The array of the sample layers of layer `layer` of the view (of one `aspect`, for a depth/stencil format): what a
    /// resolve reads.
    pub fn samples(&self, layer: u32, aspect: Option<TextureAspect>) -> Option<TextureViewId> {
        if let Some((v, l)) = self.in_part(layer) {
            return v.samples(l, aspect);
        }
        self.target().gpu_view(TextureViewDesc {
            format: self.format_override(),
            dimension: Some(ViewDimension::D2Array),
            aspect: aspect.unwrap_or_else(|| self.aspect()),
            base_mip_level: self.base_mip,
            mip_level_count: Some(1),
            base_array_layer: self.image.sample_layer(self.base_layer + layer, 0),
            array_layer_count: Some(self.image.samples),
        })
    }

    /// One aspect of `layer` of the view as a 2D view that a draw samples (the samples of a multisampled depth/stencil
    /// attachment are read through the view of one aspect).
    pub fn aspect_attachment(&self, layer: u32, sample: u32, aspect: TextureAspect) -> Option<TextureViewId> {
        if let Some((v, l)) = self.in_part(layer) {
            return v.aspect_attachment(l, sample, aspect);
        }
        self.target().gpu_view(TextureViewDesc {
            format: self.format_override(),
            dimension: Some(ViewDimension::D2),
            aspect,
            base_mip_level: self.base_mip,
            mip_level_count: Some(1),
            base_array_layer: self.image.sample_layer(self.base_layer + layer, sample),
            array_layer_count: Some(1),
        })
    }

    /// The view an input attachment of several layers is read through: a 2D view of `layer` of the view (the layer the
    /// fragment being shaded renders to).
    pub fn input_layer(&self, layer: u32) -> Option<TextureViewId> {
        if let Some((v, l)) = self.in_part(layer) {
            return v.input_layer(l);
        }
        let layer = layer.min(self.layer_count.saturating_sub(1));
        self.target().gpu_view(TextureViewDesc {
            format: self.format_override(),
            dimension: Some(ViewDimension::D2),
            aspect: self.aspect(),
            base_mip_level: self.base_mip,
            mip_level_count: Some(1),
            base_array_layer: self.base_layer + layer,
            array_layer_count: Some(1),
        })
    }

    /// The view an input attachment of a multisampled image is read through: a 2D view of the layer of sample `sample` of
    /// layer `layer` of the view (the sample the draw is made for).
    pub fn input_sample(&self, layer: u32, sample: u32) -> Option<TextureViewId> {
        if let Some((v, l)) = self.in_part(layer) {
            return v.input_sample(l, sample);
        }
        let layer = layer.min(self.layer_count.saturating_sub(1));
        self.target().gpu_view(TextureViewDesc {
            format: self.format_override(),
            dimension: Some(ViewDimension::D2),
            aspect: self.aspect(),
            base_mip_level: self.base_mip,
            mip_level_count: Some(1),
            base_array_layer: self.image.sample_layer(self.base_layer + layer, sample.min(self.image.samples.saturating_sub(1))),
            array_layer_count: Some(1),
        })
    }

    /// Whether a shader reads the view as one 2D layer though the view has several (an input attachment).
    pub fn is_layered(&self) -> bool {
        self.layer_count > 1 || matches!(self.view_type, VK_IMAGE_VIEW_TYPE_2D_ARRAY | VK_IMAGE_VIEW_TYPE_1D_ARRAY)
    }

    /// A copy of the subresources the view covers, as a view of the same kind: what a draw samples when it also renders
    /// to the image (WebGPU forbids the combination; Vulkan allows it for an input attachment read at the pixel being
    /// written). The copy is recorded on `stream` outside a pass and released after the submission.
    /// `input_layer`: the layer an input attachment of an array view is read at (the copy is then a 2D view of it).
    pub fn snapshot(&self, stream: &mut gpu::CommandStream, input_layer: Option<u32>) -> Option<gpu::TextureViewId> {
        let img = self.target();
        let src = img.tex()?;
        let a = &img.dev.adapter;
        let is_3d = img.image_type == VK_IMAGE_TYPE_3D;
        let (w, h, d) = img.mip_extent(self.base_mip);
        // (A multisampled view copies the layer of every sample, and is read as all of them.)
        let n = img.samples;
        let layers = if is_3d { d } else { self.layer_count * n };
        let flat = input_layer.is_some() && self.is_layered() && n == 1;
        let tex = a.create_texture(&TextureDesc {
            label: "vk feedback copy",
            size: Extent3d { width: w, height: h, depth_or_array_layers: layers },
            mip_level_count: self.mip_count,
            sample_count: 1,
            dimension: gpu_dimension(img.image_type),
            format: img.info.gpu,
            usage: texture_usage::COPY_DST | texture_usage::TEXTURE_BINDING,
            view_formats: self.format_override().into_iter().collect(),
        });
        for m in 0..self.mip_count {
            let size = Extent3d {
                width: (w >> m).max(1),
                height: (h >> m).max(1),
                depth_or_array_layers: if is_3d { (d >> m).max(1) } else { layers },
            };
            let origin = gpu::Origin3d { x: 0, y: 0, z: if is_3d { 0 } else { self.base_layer * n } };
            stream.command(gpu::Command::CopyTextureToTexture {
                src: gpu::TextureCopy { texture: src, mip_level: self.base_mip + m, origin, aspect: TextureAspect::All },
                dst: gpu::TextureCopy { texture: tex, mip_level: m, origin: gpu::Origin3d { x: 0, y: 0, z: 0 }, aspect: TextureAspect::All },
                size,
            });
        }
        let view = a.create_texture_view(
            tex,
            &TextureViewDesc {
                format: self.format_override(),
                dimension: Some(if flat { ViewDimension::D2 } else { self.sampled_dimension() }),
                aspect: self.aspect(),
                base_mip_level: 0,
                mip_level_count: Some(self.mip_count),
                base_array_layer: if flat { input_layer.unwrap_or(0).min(layers.saturating_sub(1)) } else { 0 },
                array_layer_count: Some(if is_3d || flat { 1 } else { layers }),
            },
        );
        stream.release_after_submit(Resource::TextureView(view));
        stream.release_after_submit(Resource::Texture(tex));
        Some(view)
    }

    /// [`ImageView::snapshot`] of the samples of layer `layer` of a multisampled view alone, as the 2D array of them (`ImageView::samples`):
    /// what an input attachment that picks its sample is read through while the draw renders to that layer.
    pub fn snapshot_samples(&self, stream: &mut gpu::CommandStream, layer: u32) -> Option<gpu::TextureViewId> {
        self.snapshot_samples_aspect(stream, layer, None)
    }

    /// [`ImageView::snapshot_samples`] read through the `aspect` of the copy (`None`: the view's own); of a single-sampled image it is
    /// the array of its one layer.
    pub fn snapshot_samples_aspect(&self, stream: &mut gpu::CommandStream, layer: u32, aspect: Option<TextureAspect>) -> Option<gpu::TextureViewId> {
        if let Some((v, l)) = self.in_part(layer) {
            return v.snapshot_samples_aspect(stream, l, aspect);
        }
        let img = self.target();
        let src = img.tex()?;
        let a = &img.dev.adapter;
        let (w, h, _) = img.mip_extent(self.base_mip);
        let n = img.samples;
        let size = Extent3d { width: w, height: h, depth_or_array_layers: n };
        let tex = a.create_texture(&TextureDesc {
            label: "vk feedback copy",
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: img.info.gpu,
            usage: texture_usage::COPY_DST | texture_usage::TEXTURE_BINDING,
            view_formats: self.format_override().into_iter().collect(),
        });
        let z = img.sample_layer(self.base_layer + layer.min(self.layer_count.saturating_sub(1)), 0);
        stream.command(gpu::Command::CopyTextureToTexture {
            src: gpu::TextureCopy { texture: src, mip_level: self.base_mip, origin: gpu::Origin3d { x: 0, y: 0, z }, aspect: TextureAspect::All },
            dst: gpu::TextureCopy { texture: tex, mip_level: 0, origin: gpu::Origin3d { x: 0, y: 0, z: 0 }, aspect: TextureAspect::All },
            size,
        });
        let view = a.create_texture_view(
            tex,
            &TextureViewDesc {
                format: self.format_override(),
                dimension: Some(ViewDimension::D2Array),
                aspect: aspect.unwrap_or_else(|| self.aspect()),
                base_mip_level: 0,
                mip_level_count: Some(1),
                base_array_layer: 0,
                array_layer_count: Some(n),
            },
        );
        stream.release_after_submit(Resource::TextureView(view));
        stream.release_after_submit(Resource::Texture(tex));
        Some(view)
    }

    /// [`ImageView::snapshot`] of the layer of sample `sample` of layer `layer` of a multisampled view alone, as a 2D view: what
    /// an input attachment is read through while the draw renders to that layer.
    pub fn snapshot_sample(&self, stream: &mut gpu::CommandStream, layer: u32, sample: u32) -> Option<gpu::TextureViewId> {
        self.snapshot_sample_aspect(stream, layer, sample, None)
    }

    /// [`ImageView::snapshot_sample`] read through the `aspect` of the copy (the depth of a depth-stencil image is sampled through a
    /// view of the depth aspect alone; `None`: the view's own).
    pub fn snapshot_sample_aspect(&self, stream: &mut gpu::CommandStream, layer: u32, sample: u32, aspect: Option<TextureAspect>) -> Option<gpu::TextureViewId> {
        if let Some((v, l)) = self.in_part(layer) {
            return v.snapshot_sample_aspect(stream, l, sample, aspect);
        }
        let img = self.target();
        let src = img.tex()?;
        let a = &img.dev.adapter;
        let (w, h, _) = img.mip_extent(self.base_mip);
        let size = Extent3d { width: w, height: h, depth_or_array_layers: 1 };
        let tex = a.create_texture(&TextureDesc {
            label: "vk feedback copy",
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: img.info.gpu,
            usage: texture_usage::COPY_DST | texture_usage::TEXTURE_BINDING,
            view_formats: self.format_override().into_iter().collect(),
        });
        let z = img.sample_layer(self.base_layer + layer.min(self.layer_count.saturating_sub(1)), sample.min(img.samples.saturating_sub(1)));
        stream.command(gpu::Command::CopyTextureToTexture {
            src: gpu::TextureCopy { texture: src, mip_level: self.base_mip, origin: gpu::Origin3d { x: 0, y: 0, z }, aspect: TextureAspect::All },
            dst: gpu::TextureCopy { texture: tex, mip_level: 0, origin: gpu::Origin3d { x: 0, y: 0, z: 0 }, aspect: TextureAspect::All },
            size,
        });
        let view = a.create_texture_view(
            tex,
            &TextureViewDesc {
                format: self.format_override(),
                dimension: Some(ViewDimension::D2),
                aspect: aspect.unwrap_or_else(|| self.aspect()),
                base_mip_level: 0,
                mip_level_count: Some(1),
                base_array_layer: 0,
                array_layer_count: Some(1),
            },
        );
        stream.release_after_submit(Resource::TextureView(view));
        stream.release_after_submit(Resource::Texture(tex));
        Some(view)
    }

    /// The `depth_slice` of a 3D attachment (None for 2D images).
    pub fn depth_slice(&self, layer: u32) -> Option<u32> {
        (self.image.image_type == VK_IMAGE_TYPE_3D).then_some(self.base_layer + layer)
    }

    /// The texture region of the view that a mirror holds, the row pitch of the mirror (rows 256-byte aligned, the layout of a texture
    /// copy), the size of the region and the bytes of the mirror; `None` when the image has no texture.
    /// The image a buffer copy of the texels of the view is made from: the view's bytes are those of the image whatever the format reads them
    /// as, so a view that has an alias for its format has its copy from the image itself, where other views of it are too.
    pub fn mirror_target(&self) -> &Arc<Image> {
        if let Some((image, _)) = &self.parts_of {
            return image;
        }
        if self.info.texel_bytes == self.image.info.texel_bytes {
            &self.image
        } else {
            self.target()
        }
    }

    /// The view of the texture that holds layer `layer` of a view across the textures of an image of several, and the layer in it.
    fn in_part(&self, layer: u32) -> Option<(&Arc<ImageView>, u32)> {
        self.part_views.iter().find(|(first, count, _)| layer >= *first && layer - *first < *count).map(|(first, _, v)| (v, layer - *first))
    }

    /// The first layer and the layers of the image that the view shows (more than its texture has, for a view across the textures of an image of several).
    pub fn shown_layers(&self) -> (u32, u32) {
        self.parts_of.as_ref().map_or((self.base_layer, self.layer_count), |p| (p.1, self.parts_layers))
    }

    /// What names the texels of the view for a mirror of them.
    pub fn mirror_key(&self) -> (u64, u32, u32, u32) {
        let (first, count) = self.shown_layers();
        (self.mirror_target().id, self.base_mip, first, count)
    }

    /// The textures of an image of several that the view shows: each with the view's layer it starts at, its own first layer, and how many.
    fn spanned_parts(&self) -> Vec<(Arc<Image>, u32, u32, u32)> {
        let Some((image, base)) = &self.parts_of else { return Vec::new() };
        let (end, mut part_first) = (*base + self.parts_layers, 0);
        let mut out = Vec::new();
        for part in &image.parts {
            let part_end = part_first + part.array_layers;
            let (from, to) = ((*base).max(part_first), end.min(part_end));
            if from < to {
                out.push((part.clone(), from - *base, from - part_first, to - from));
            }
            part_first = part_end;
        }
        out
    }

    fn mirror_shape(&self) -> Option<(gpu::TextureCopy, u32, Extent3d, u64)> {
        let img = self.mirror_target();
        let texture = if self.parts_of.is_some() { img.parts.first()?.tex()? } else { img.tex()? };
        let (width, h, d) = img.mip_extent(self.base_mip);
        let is_3d = img.image_type == VK_IMAGE_TYPE_3D;
        let height = if img.image_type == VK_IMAGE_TYPE_1D { 1 } else { h };
        // (The layers of a multisampled image are its sample layers.)
        let (first_layer, layer_count) = self.shown_layers();
        let layers = if is_3d { d } else { layer_count * img.samples };
        let pitch = (width * img.info.texel_bytes).next_multiple_of(256);
        let bytes = pitch as u64 * height as u64 * layers as u64;
        let at = gpu::TextureCopy {
            texture,
            mip_level: self.base_mip,
            origin: gpu::Origin3d { x: 0, y: 0, z: if is_3d { 0 } else { first_layer * img.samples } },
            aspect: TextureAspect::All,
        };
        Some((at, pitch, Extent3d { width, height, depth_or_array_layers: layers }, bytes))
    }

    /// The bytes [`ImageView::mirror`] takes for the texels of a 32-bit storage image (or the part of a shared buffer that
    /// [`ImageView::mirror_in`] fills).
    pub fn mirror_bytes(&self) -> Option<u64> {
        self.mirror_shape().map(|(.., bytes)| bytes)
    }

    /// Copies the texels of a 32-bit storage image into a scratch buffer on `stream` (outside a pass), for a shader
    /// that uses atomics on the image: WebGPU has none on storage textures, so the shader works on the words of the
    /// buffer (rows 256-byte aligned, the layout of a texture copy) and [`ImageMirror::write_back`] brings them back.
    pub fn mirror(&self, stream: &mut gpu::CommandStream) -> Option<ImageMirror> {
        let bytes = self.mirror_bytes()?;
        let buffer = stream.scratch_buffer("vk image mirror", bytes, buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST);
        self.mirror_in(stream, buffer, 0)
    }

    /// [`ImageView::mirror`] into the bytes of `buffer` from `offset` (a multiple of 256), where the mirrors of other images are too.
    pub fn mirror_in(&self, stream: &mut gpu::CommandStream, buffer: BufferId, offset: u64) -> Option<ImageMirror> {
        let (texture, pitch, size, bytes) = self.mirror_shape()?;
        // (A view across the textures of an image of several: each gives its layers.)
        if self.parts_of.is_some() {
            let img = self.mirror_target();
            let row_bytes = u64::from(pitch) * u64::from(size.height);
            let mut spans = Vec::new();
            for (part, view_first, part_first, count) in self.spanned_parts() {
                let span = MirrorSpan {
                    texture: gpu::TextureCopy { texture: part.tex()?, mip_level: self.base_mip, origin: gpu::Origin3d { x: 0, y: 0, z: part_first * part.samples }, aspect: TextureAspect::All },
                    copy: VkBufferImageCopy {
                        bufferOffset: offset + u64::from(view_first * part.samples) * row_bytes,
                        bufferRowLength: pitch / img.info.texel_bytes,
                        bufferImageHeight: size.height,
                        imageSubresource: VkImageSubresourceLayers { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, mipLevel: self.base_mip, baseArrayLayer: part_first, layerCount: count },
                        imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
                        imageExtent: VkExtent3D { width: size.width, height: size.height, depth: 1 },
                    },
                    size: Extent3d { width: size.width, height: size.height, depth_or_array_layers: count * part.samples },
                    part,
                };
                span.read(stream, buffer, pitch);
                spans.push(span);
            }
            return Some(ImageMirror { texture, buffer, offset, bytes, pitch, size, packed: None, image: img.clone(), spans });
        }
        // (A format held in a texture of other texels goes through the draws and passes of a transfer of the format, in its own texels.)
        let img = self.mirror_target();
        if let formats::Conv::Packed(p) = img.info.conv {
            let is_3d = img.image_type == VK_IMAGE_TYPE_3D;
            let copy = VkBufferImageCopy {
                bufferOffset: offset,
                bufferRowLength: pitch / img.info.texel_bytes,
                bufferImageHeight: size.height,
                imageSubresource: VkImageSubresourceLayers {
                    aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                    mipLevel: self.base_mip,
                    baseArrayLayer: if is_3d { 0 } else { self.base_layer },
                    layerCount: if is_3d { 1 } else { self.layer_count },
                },
                imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
                imageExtent: VkExtent3D { width: size.width, height: size.height, depth: if is_3d { size.depth_or_array_layers } else { 1 } },
            };
            crate::transfer::read_plane(&img.dev, stream, img, crate::transfer::Plane::Packed(p), &copy, buffer);
            return Some(ImageMirror { texture, buffer, offset, bytes, pitch, size, packed: Some((img.clone(), p, copy)), image: img.clone(), spans: Vec::new() });
        }
        let mirror = ImageMirror { texture, buffer, offset, bytes, pitch, size, packed: None, image: img.clone(), spans: Vec::new() };
        stream.command(gpu::Command::CopyTextureToBuffer { src: mirror.texture, dst: mirror.copy(), size: mirror.size });
        Some(mirror)
    }
}

/// The layers one texture of an image of several gives a mirror of a view across them.
struct MirrorSpan {
    part: Arc<Image>,
    texture: gpu::TextureCopy,
    copy: VkBufferImageCopy,
    size: Extent3d,
}

impl MirrorSpan {
    fn buffer_copy(&self, buffer: BufferId, pitch: u32) -> gpu::BufferCopy {
        gpu::BufferCopy { buffer, offset: self.copy.bufferOffset, bytes_per_row: pitch, rows_per_image: self.size.height }
    }

    fn read(&self, stream: &mut gpu::CommandStream, buffer: BufferId, pitch: u32) {
        if let formats::Conv::Packed(p) = self.part.info.conv {
            crate::transfer::read_plane(&self.part.dev, stream, &self.part, crate::transfer::Plane::Packed(p), &self.copy, buffer);
        } else {
            stream.command(gpu::Command::CopyTextureToBuffer { src: self.texture, dst: self.buffer_copy(buffer, pitch), size: self.size });
        }
    }

    fn write(&self, stream: &mut gpu::CommandStream, buffer: BufferId, pitch: u32) {
        if let formats::Conv::Packed(p) = self.part.info.conv {
            crate::packedwrite::write_packed(&self.part.dev, stream, &self.part, p, &self.copy, buffer);
        } else {
            stream.command(gpu::Command::CopyBufferToTexture { src: self.buffer_copy(buffer, pitch), dst: self.texture, size: self.size });
        }
    }
}

/// The texels of a storage image in a scratch buffer, for the shader's atomics (see [`ImageView::mirror`]).
pub struct ImageMirror {
    texture: gpu::TextureCopy,
    pub buffer: BufferId,
    /// Where the texels start in the buffer.
    pub offset: u64,
    /// The bound size of the buffer.
    pub bytes: u64,
    pub pitch: u32,
    pub size: Extent3d,
    /// The transfer that brings the texels of a format held in a texture of other texels back.
    packed: Option<(Arc<Image>, formats::PackedLayout, VkBufferImageCopy)>,
    /// The image: a slab of the slices of a 3D image gives them back to it after this (see [`SliceViews`]).
    pub image: Arc<Image>,
    /// A view across the textures of an image of several: what each holds.
    spans: Vec<MirrorSpan>,
}

impl ImageMirror {
    fn copy(&self) -> gpu::BufferCopy {
        gpu::BufferCopy { buffer: self.buffer, offset: self.offset, bytes_per_row: self.pitch, rows_per_image: self.size.height }
    }

    /// Copies the words the shader left in the buffer back into the image (outside a pass).
    pub fn write_back(&self, stream: &mut gpu::CommandStream) {
        if !self.spans.is_empty() {
            for s in &self.spans {
                s.write(stream, self.buffer, self.pitch);
            }
            return;
        }
        if let Some((img, p, copy)) = &self.packed {
            crate::packedwrite::write_packed(&img.dev, stream, img, *p, copy, self.buffer);
            return;
        }
        stream.command(gpu::Command::CopyBufferToTexture { src: self.copy(), dst: self.texture, size: self.size });
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Samplers
// ---------------------------------------------------------------------------------------------------------------

pub struct Sampler {
    pub dev: Arc<Device>,
    pub gpu: SamplerId,
    pub comparison: bool,
    /// What the shader-side emulation (border colors, integer textures) reads from the sampler.
    pub params: crate::sampler_state::SamplerParams,
    desc: SamplerDesc,
    /// The sampler with nearest filters, for textures that WebGPU cannot filter.
    nearest: std::sync::OnceLock<SamplerId>,
    /// A comparison sampler without its comparison, for bindings that are not comparison ones.
    plain: std::sync::OnceLock<SamplerId>,
    /// The Y'CbCr conversion the shaders apply to what the sampler reads (`VkSamplerYcbcrConversionInfo`).
    pub ycbcr: Option<vk_shader::ycbcr::Conversion>,
    /// The number descriptors of the sampler in a descriptor buffer hold (see [`ImageView::desc_id`]).
    pub desc_id: AtomicU64,
}

np_handle!(Sampler, VkSampler);

fn address_mode(m: VkSamplerAddressMode) -> AddressMode {
    match m {
        VK_SAMPLER_ADDRESS_MODE_REPEAT => AddressMode::Repeat,
        VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT => AddressMode::MirrorRepeat,
        // MIRROR_CLAMP_TO_EDGE has no WebGPU equivalent either: the shader takes the absolute value of the coordinate (the
        // texels mirror about 0, and the derivatives that pick the level of detail stay what they are), which a clamping
        // sampler then holds to the edge.
        // CLAMP_TO_BORDER: the shader blends the border color in.
        _ => AddressMode::ClampToEdge,
    }
}

fn filter(f: VkFilter) -> FilterMode {
    if f == VK_FILTER_LINEAR || f == VK_FILTER_CUBIC_EXT {
        FilterMode::Linear
    } else {
        FilterMode::Nearest
    }
}

pub fn compare_function(op: VkCompareOp) -> CompareFunction {
    match op {
        VK_COMPARE_OP_NEVER => CompareFunction::Never,
        VK_COMPARE_OP_LESS => CompareFunction::Less,
        VK_COMPARE_OP_EQUAL => CompareFunction::Equal,
        VK_COMPARE_OP_LESS_OR_EQUAL => CompareFunction::LessEqual,
        VK_COMPARE_OP_GREATER => CompareFunction::Greater,
        VK_COMPARE_OP_NOT_EQUAL => CompareFunction::NotEqual,
        VK_COMPARE_OP_GREATER_OR_EQUAL => CompareFunction::GreaterEqual,
        _ => CompareFunction::Always,
    }
}

/// The WebGPU sampler description for `ci`.
pub fn sampler_desc(ci: &VkSamplerCreateInfo) -> SamplerDesc {
    let mag = filter(ci.magFilter);
    // Anisotropic filtering needs linear filters in WebGPU, and how a sampler filters with it is up to the implementation:
    // a sampler that magnifies linearly and asks for anisotropy minifies linearly too, through the levels (trilinear).
    let anisotropic = ci.anisotropyEnable != 0 && ci.maxAnisotropy > 1.0 && mag == FilterMode::Linear;
    let (min, mip) = if anisotropic {
        (FilterMode::Linear, FilterMode::Linear)
    } else {
        (filter(ci.minFilter), if ci.mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR { FilterMode::Linear } else { FilterMode::Nearest })
    };
    let aniso = if anisotropic { ci.maxAnisotropy.clamp(1.0, 16.0) as u16 } else { 1 };
    // (No texture has 32 levels: a clamp above reads the last, and the minimum must not pass the maximum.)
    let lod_min = ci.minLod.clamp(0.0, 32.0);
    let lod_max = if ci.maxLod >= 1000.0 { 32.0 } else { ci.maxLod.clamp(lod_min, 32.0) };
    // A sampler that picked the nearest level and was held to one by its clamps (a texture whose other levels were never
    // filled) keeps to that level when its mip filter is made linear.
    let level = |lod: f32| if lod <= 0.0 { 0.0 } else { ((lod + 0.5).ceil() - 1.0).max(0.0) };
    let (lod_min, lod_max) = if anisotropic && ci.mipmapMode != VK_SAMPLER_MIPMAP_MODE_LINEAR && level(lod_min) == level(lod_max) {
        (level(lod_min), level(lod_min))
    } else {
        (lod_min, lod_max)
    };
    SamplerDesc {
        address_mode_u: address_mode(ci.addressModeU),
        address_mode_v: address_mode(ci.addressModeV),
        address_mode_w: address_mode(ci.addressModeW),
        mag_filter: mag,
        min_filter: min,
        mipmap_filter: mip,
        lod_min_clamp: lod_min,
        lod_max_clamp: lod_max,
        compare: (ci.compareEnable != 0).then(|| compare_function(ci.compareOp)),
        max_anisotropy: aniso,
    }
}

impl Sampler {
    pub fn new(dev: &Arc<Device>, ci: &VkSamplerCreateInfo) -> Arc<Sampler> {
        let desc = sampler_desc(ci);
        // SAFETY: a valid create info chain, whose conversion handle is live.
        let ycbcr = unsafe { crate::util::find::<VkSamplerYcbcrConversionInfo>(ci.pNext) }
            .filter(|i| i.conversion != VkSamplerYcbcrConversion::NULL)
            .map(|i| unsafe { crate::ycbcr::Conversion::arc_from_vk(i.conversion) }.shader(ci.minFilter == VK_FILTER_LINEAR));
        Arc::new(Sampler {
            dev: dev.clone(),
            gpu: dev.adapter.create_sampler(&desc),
            comparison: desc.compare.is_some(),
            params: crate::sampler_state::SamplerParams::from_create_info(ci),
            desc,
            nearest: std::sync::OnceLock::new(),
            plain: std::sync::OnceLock::new(),
            ycbcr,
            desc_id: AtomicU64::new(crate::descbuf::captured_id(ci.pNext)),
        })
    }

    /// The WebGPU sampler for bindings declared non-filtering: the same addressing with nearest filters.
    pub fn nearest_gpu(&self) -> SamplerId {
        *self.nearest.get_or_init(|| self.dev.adapter.create_sampler(&nearest_desc(&self.desc)))
    }

    /// The WebGPU sampler for a binding of type `ty`. In Vulkan a sampler's comparison applies only to the depth-comparing
    /// lookups (`OpImageSample*Dref*`): a plain lookup through a sampler created with `compareEnable` ignores it. WebGPU
    /// instead refuses a comparison sampler in a binding that is not a comparison one (and a filtering sampler in a
    /// non-filtering one), so such a binding takes a variant of the sampler, made once and kept: without the comparison
    /// (filtering), or with nearest filters and without it (non-filtering).
    pub fn gpu_for(&self, ty: Option<gpu::SamplerBindingType>) -> SamplerId {
        match ty {
            Some(gpu::SamplerBindingType::NonFiltering) => self.nearest_gpu(),
            Some(gpu::SamplerBindingType::Filtering) if self.comparison => {
                *self.plain.get_or_init(|| self.dev.adapter.create_sampler(&SamplerDesc { compare: None, ..self.desc.clone() }))
            }
            _ => self.gpu,
        }
    }
}

/// `desc` with nearest filters and without a comparison: a binding that is not a comparison one (the shader reads the depths of a
/// shadow sampler's image without comparing them, as `textureQueryLod` does) takes a sampler that does not compare.
fn nearest_desc(desc: &SamplerDesc) -> SamplerDesc {
    SamplerDesc { mag_filter: FilterMode::Nearest, min_filter: FilterMode::Nearest, mipmap_filter: FilterMode::Nearest, compare: None, max_anisotropy: 1, ..desc.clone() }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        if let Some(n) = self.nearest.get() {
            self.dev.adapter.release(Resource::Sampler(*n));
        }
        if let Some(p) = self.plain.get() {
            self.dev.adapter.release(Resource::Sampler(*p));
        }
        self.dev.adapter.release(Resource::Sampler(self.gpu));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buffers_released(null: &gpu::testing::NullAdapter) -> usize {
        null.released().iter().filter(|r| matches!(r, Resource::Buffer(_))).count()
    }

    #[test]
    fn a_sparse_buffer_has_no_webgpu_buffer_until_something_asks_for_it() {
        // The memory requirements tests make a sparse buffer of every size 2^n + 1 up to maxBufferSize for each usage and look at nothing
        // but the requirements: a WebGPU buffer of that size for each is minutes of allocation in the GPU process.
        let (dev, null) = crate::testutil::test_device_null();
        let made = null.created_buffers().len();
        let flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT | VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
        let buffer = Buffer::with_flags(&dev, dev.adapter.limits().max_buffer_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, flags).unwrap();
        assert!(!buffer.has_gpu());
        // (What the application can ask of a buffer before it binds memory: its requirements, its stand-in memory, its address.)
        assert!(buffer.requirements().size >= buffer.size);
        assert!(buffer.memory().is_some());
        assert!(buffer.sparse_segs().is_empty());
        assert_eq!(null.created_buffers().len(), made);
        // The first user makes it, once.
        let id = buffer.gpu().unwrap();
        assert!(buffer.has_gpu());
        assert_eq!(buffer.gpu(), Some(id));
        assert_eq!(buffer.binding().unwrap().gpu, id);
        assert_eq!(null.created_buffers().len(), made + 1);
        assert_eq!(null.created_buffers()[made], (id, buffer.gpu_size()));
        // It is released with the buffer.
        let released = buffers_released(&null);
        drop(buffer);
        lock(&dev.stream).flush();
        assert_eq!(buffers_released(&null), released + 1);
        assert!(null.released().contains(&Resource::Buffer(id)));
    }

    #[test]
    fn a_sparse_buffer_nothing_used_releases_no_webgpu_buffer() {
        let (dev, null) = crate::testutil::test_device_null();
        let released = buffers_released(&null);
        let buffer = Buffer::with_flags(&dev, 1 << 20, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_CREATE_SPARSE_BINDING_BIT).unwrap();
        drop(buffer);
        lock(&dev.stream).flush();
        assert_eq!(buffers_released(&null), released);
    }

    #[test]
    fn buffers_bound_to_the_same_bytes_of_a_memory_are_one_alias_group() {
        let dev = crate::testutil::test_device();
        let usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        let memory = DeviceMemory::new(1 << 16, 0);
        let bound = |memory: &Arc<DeviceMemory>, size, offset| {
            let b = Buffer::new(&dev, size, usage).unwrap();
            assert_eq!(b.bind(memory.clone(), offset), VK_SUCCESS);
            b
        };
        let (a, b, d) = (bound(&memory, 1000, 0), bound(&memory, 1000, 0), bound(&memory, 1000, 0));
        let group = a.alias_group().unwrap();
        assert!(Arc::ptr_eq(&group, &b.alias_group().unwrap()) && Arc::ptr_eq(&group, &d.alias_group().unwrap()));
        assert!(group.contains(&a) && group.contains(&b) && group.contains(&d));
        // Another offset, another size, another memory: not the same bytes.
        let elsewhere = [bound(&memory, 1000, 4096), bound(&memory, 2000, 0), bound(&DeviceMemory::new(1 << 16, 0), 1000, 0)];
        assert!(elsewhere.iter().all(|e| e.alias_group().is_none()));
        // Host-visible memory is no different.
        let host = DeviceMemory::new(1 << 16, 1);
        let (x, y) = (bound(&host, 100, 256), bound(&host, 100, 256));
        assert!(Arc::ptr_eq(&x.alias_group().unwrap(), &y.alias_group().unwrap()));
        assert_eq!(host.buffers().len(), 2);
    }

    #[test]
    fn a_uniform_buffer_has_the_storage_usage_pipelines_that_bind_it_as_storage_need() {
        // A pipeline binds its uniform blocks as read-only storage buffers when a shader asks for the length of a runtime array,
        // past the uniform budget of a stage, and with exact buffer checks: whatever the device enabled, as the pipeline decides
        // after the buffers exist (a WebGPU buffer bound that way without the usage makes the bind group invalid, and every
        // command that uses it).
        let (dev, _null) = crate::testutil::test_device_null();
        let memory = DeviceMemory::new(1 << 16, 0);
        let uniform = Buffer::new(&dev, 256, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT).unwrap();
        assert_eq!(uniform.bind(memory.clone(), 0), VK_SUCCESS);
        assert_ne!(uniform.robust_storage_usage() & buffer_usage::STORAGE, 0);
        assert_ne!(gpu_buffer_usage(uniform.usage) & buffer_usage::UNIFORM, 0);
        // A buffer that is no uniform buffer gets nothing it did not ask for.
        let index = Buffer::new(&dev, 256, VK_BUFFER_USAGE_INDEX_BUFFER_BIT).unwrap();
        assert_eq!(index.robust_storage_usage(), 0);
    }

    #[test]
    fn a_big_write_to_mapped_memory_goes_up_in_pieces_the_transport_takes() {
        // The guest's WebGPU transport takes at most 64 MiB in a batch and drops the whole batch (the creation of the objects the
        // next commands name too) when one write is larger: the 64 MiB of a cube map's staging buffer must not be one write.
        let (dev, _null) = crate::testutil::test_device_null();
        let chunk = crate::memory::UPLOAD_CHUNK;
        assert!(chunk % 4 == 0 && chunk <= 32 << 20);
        let size = 3 * chunk + 4096;
        let memory = DeviceMemory::new(size as u64, 1);
        let buffer = Buffer::new(&dev, size as u64, VK_BUFFER_USAGE_TRANSFER_SRC_BIT).unwrap();
        assert_eq!(buffer.bind(memory.clone(), 0), VK_SUCCESS);
        let p = memory.map(0, VK_WHOLE_SIZE).unwrap();
        // SAFETY: `size` mapped bytes.
        unsafe { core::slice::from_raw_parts_mut(p, size) }.iter_mut().enumerate().for_each(|(i, b)| *b = (i % 251) as u8 + 1);
        memory.unmap();
        let mut stream = lock(&dev.stream);
        let mark = stream.command_mark();
        buffer.upload_host_changes(&mut stream);
        let copies: Vec<(u64, u64)> = stream
            .take_commands_from(mark)
            .into_iter()
            .filter_map(|c| match c {
                gpu::Command::CopyBufferToBuffer { dst_offset, size, .. } => Some((dst_offset, size)),
                _ => None,
            })
            .collect();
        // Every piece is within the limit, they follow one another and cover everything that was written.
        assert!(copies.iter().all(|&(_, n)| n as usize <= chunk), "{copies:?}");
        assert!(copies.len() >= 4, "{copies:?}");
        let mut at = 0;
        for &(offset, n) in &copies {
            assert_eq!(offset, at, "{copies:?}");
            at += n;
        }
        assert_eq!(at as usize, size);
    }

    #[test]
    fn a_mapped_buffer_of_several_windows_goes_up_in_submitted_parts() {
        // A buffer of gigabytes the application filled through its mapping (the CTS `ssbo.*_64b` cases) must not be staged whole before
        // the batch is submitted: that held a second copy of it in the GPU process. Before a batch runs the windows go up in parts.
        let (dev, null) = crate::testutil::test_device_null();
        let size = 2 * HOST_SYNC_WINDOW as usize + 4096;
        let memory = DeviceMemory::new(size as u64, 1);
        let buffer = Buffer::new(&dev, size as u64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT).unwrap();
        assert_eq!(buffer.bind(memory.clone(), 0), VK_SUCCESS);
        let p = memory.map(0, VK_WHOLE_SIZE).unwrap();
        // SAFETY: `size` mapped bytes.
        unsafe { core::slice::from_raw_parts_mut(p, size) }.iter_mut().enumerate().for_each(|(i, b)| *b = (i % 251) as u8 + 1);
        memory.unmap();
        let mut stream = lock(&dev.stream);
        let before = null.submitted().len();
        buffer.upload_host_changes_in_parts(&mut stream, true);
        let parts = null.submitted().len() - before;
        stream.flush();
        assert!(parts >= 2, "{parts} submissions on the way");
        let copies: Vec<(u64, u64)> = null.submitted()[before..]
            .iter()
            .flat_map(|l| l.commands.iter())
            .filter_map(|c| match c {
                gpu::Command::CopyBufferToBuffer { dst, dst_offset, size, .. } if Some(*dst) == buffer.gpu() => Some((*dst_offset, *size)),
                _ => None,
            })
            .collect();
        // The pieces follow one another and cover everything that was written, once.
        let mut at = 0;
        for &(offset, n) in &copies {
            assert_eq!(offset, at, "{copies:?}");
            at += n;
        }
        assert_eq!(at as usize, size);
        // What went up is what the GPU has now: nothing is uploaded again.
        memory.request_sync();
        let mark = stream.command_mark();
        buffer.upload_host_changes_in_parts(&mut stream, true);
        assert!(stream.take_commands_from(mark).is_empty());
        // The other callers (inside an execution) never submit.
        let p = memory.map(0, VK_WHOLE_SIZE).unwrap();
        // SAFETY: `size` mapped bytes.
        unsafe { core::slice::from_raw_parts_mut(p, size) }.iter_mut().for_each(|b| *b = b.wrapping_add(1));
        memory.unmap();
        let before = null.submitted().len();
        buffer.upload_host_changes(&mut stream);
        assert_eq!(null.submitted().len(), before);
    }

    #[test]
    fn a_buffer_dropped_while_the_stream_is_locked_is_released_after_the_batch() {
        let (dev, null) = crate::testutil::test_device_null();
        let usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        let memory = DeviceMemory::new(1 << 16, 0);
        let bound = || {
            let b = Buffer::new(&dev, 256, usage).unwrap();
            assert_eq!(b.bind(memory.clone(), 0), VK_SUCCESS);
            b
        };
        // The executor drops the last reference to a sparse backing buffer while it holds the stream: the copies it recorded still name it.
        let (held, free) = (bound(), bound());
        let (held_gpu, free_gpu) = (held.gpu().unwrap(), free.gpu().unwrap());
        {
            let mut stream = lock(&dev.stream);
            drop(held);
            assert!(!null.released().contains(&Resource::Buffer(held_gpu)));
            dev.release_deferred(&mut stream);
        }
        assert!(null.released().contains(&Resource::Buffer(held_gpu)));
        // Nothing holds the stream for a buffer destroyed by the application.
        assert!(!null.released().contains(&Resource::Buffer(free_gpu)));
        drop(free);
        assert!(null.released().contains(&Resource::Buffer(free_gpu)));
    }

    #[test]
    fn buffer_usage_mapping() {
        let u = gpu_buffer_usage(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        assert_ne!(u & buffer_usage::VERTEX, 0);
        assert_ne!(u & buffer_usage::UNIFORM, 0);
        // Vertex buffers can be pulled by a compute pass.
        assert_ne!(u & buffer_usage::STORAGE, 0);
        assert_eq!(gpu_buffer_usage(VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) & buffer_usage::STORAGE, 0);
        assert_ne!(gpu_buffer_usage(VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) & buffer_usage::UNIFORM, 0);
        assert_ne!(gpu_buffer_usage(VK_BUFFER_USAGE_TRANSFER_DST_BIT) & buffer_usage::STORAGE, 0);
        assert_ne!(u & buffer_usage::COPY_DST, 0);
        assert_ne!(gpu_buffer_usage(VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT) & buffer_usage::STORAGE, 0);
        assert_ne!(gpu_buffer_usage(VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT) & buffer_usage::INDIRECT, 0);
    }

    #[test]
    fn srgb_siblings_pair_up() {
        assert_eq!(srgb_sibling(TextureFormat::Rgba8Unorm), Some(TextureFormat::Rgba8UnormSrgb));
        assert_eq!(srgb_sibling(TextureFormat::Rgba8UnormSrgb), Some(TextureFormat::Rgba8Unorm));
        assert_eq!(srgb_sibling(TextureFormat::Bc7RgbaUnorm), Some(TextureFormat::Bc7RgbaUnormSrgb));
        assert_eq!(srgb_sibling(TextureFormat::R8Unorm), None);
        assert_eq!(srgb_sibling(TextureFormat::Depth32Float), None);
    }

    fn sampler_info() -> VkSamplerCreateInfo {
        let mut ci: VkSamplerCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        ci.maxLod = VK_LOD_CLAMP_NONE;
        ci
    }

    #[test]
    fn a_comparison_sampler_in_a_plain_binding_is_a_variant_without_the_comparison() {
        // Vulkan ignores a sampler's compare for lookups that do not compare; WebGPU refuses a comparison sampler in a filtering
        // or non-filtering binding: such bindings get a variant of the sampler, made once.
        let (dev, _null) = crate::testutil::test_device_null();
        let mut ci = sampler_info();
        ci.magFilter = VK_FILTER_LINEAR;
        ci.minFilter = VK_FILTER_LINEAR;
        ci.compareEnable = 1;
        ci.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        let s = Sampler::new(&dev, &ci);
        assert!(s.comparison);
        assert_eq!(s.gpu_for(Some(gpu::SamplerBindingType::Comparison)), s.gpu);
        assert_eq!(s.gpu_for(None), s.gpu);
        let plain = s.gpu_for(Some(gpu::SamplerBindingType::Filtering));
        assert_ne!(plain, s.gpu);
        assert_eq!(s.gpu_for(Some(gpu::SamplerBindingType::Filtering)), plain);
        assert_eq!(s.gpu_for(Some(gpu::SamplerBindingType::NonFiltering)), s.nearest_gpu());
        // A sampler that does not compare is itself in a filtering binding.
        ci.compareEnable = 0;
        let t = Sampler::new(&dev, &ci);
        assert_eq!(t.gpu_for(Some(gpu::SamplerBindingType::Filtering)), t.gpu);
    }

    #[test]
    fn sampler_translation() {
        let mut ci = sampler_info();
        ci.magFilter = VK_FILTER_LINEAR;
        ci.minFilter = VK_FILTER_LINEAR;
        ci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        ci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        ci.addressModeV = VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        ci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        ci.anisotropyEnable = 1;
        ci.maxAnisotropy = 8.0;
        let d = sampler_desc(&ci);
        assert_eq!((d.address_mode_u, d.address_mode_v, d.address_mode_w), (AddressMode::Repeat, AddressMode::MirrorRepeat, AddressMode::ClampToEdge));
        assert_eq!(d.max_anisotropy, 8);
        assert_eq!(d.lod_max_clamp, 32.0);
        assert_eq!(d.compare, None);
        // The other filters follow the anisotropic one; a nearest magnification filter cannot be anisotropic.
        ci.minFilter = VK_FILTER_NEAREST;
        ci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        let d = sampler_desc(&ci);
        assert_eq!((d.min_filter, d.mipmap_filter, d.max_anisotropy), (FilterMode::Linear, FilterMode::Linear, 8));
        // A nearest mip filter that the clamps hold to level 0 stays on it; a range that reaches level 1 is left.
        ci.maxLod = 0.25;
        let d = sampler_desc(&ci);
        assert_eq!((d.lod_min_clamp, d.lod_max_clamp), (0.0, 0.0));
        ci.maxLod = 0.75;
        let d = sampler_desc(&ci);
        assert_eq!((d.lod_min_clamp, d.lod_max_clamp), (0.0, 0.75));
        // A minimum past every level reads the last one: it cannot exceed the maximum clamp.
        ci.minLod = 1000.0;
        ci.maxLod = VK_LOD_CLAMP_NONE;
        let d = sampler_desc(&ci);
        assert_eq!((d.lod_min_clamp, d.lod_max_clamp), (32.0, 32.0));
        ci.minLod = 0.0;
        ci.magFilter = VK_FILTER_NEAREST;
        let d = sampler_desc(&ci);
        assert_eq!((d.min_filter, d.mipmap_filter, d.max_anisotropy), (FilterMode::Nearest, FilterMode::Nearest, 1));
        ci.compareEnable = 1;
        ci.compareOp = VK_COMPARE_OP_GREATER;
        ci.maxLod = 4.0;
        let d = sampler_desc(&ci);
        assert_eq!((d.compare, d.lod_max_clamp), (Some(CompareFunction::Greater), 4.0));
    }

    fn color_image(dev: &Arc<Device>, format: VkFormat, extent: [u32; 2]) -> Arc<Image> {
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = format;
        ci.extent = VkExtent3D { width: extent[0], height: extent[1], depth: 1 };
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        Image::new(dev, &ci).unwrap()
    }

    fn view_of(img: &Arc<Image>, format: VkFormat) -> Result<Arc<ImageView>, VkResult> {
        let mut ci: VkImageViewCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ci.format = format;
        ci.subresourceRange = VkImageSubresourceRange { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: 1 };
        ImageView::new(img, &ci)
    }

    #[test]
    fn a_linear_image_binds_to_host_visible_memory_and_to_a_device_local_type() {
        let dev = crate::testutil::test_device();
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ci.extent = VkExtent3D { width: 8, height: 8, depth: 1 };
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_LINEAR;
        ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        let bits = Image::new(&dev, &ci).unwrap().requirements().memoryTypeBits;
        let type_of = |i: usize| crate::memory::MEMORY_TYPES[i];
        let usable: Vec<usize> = (0..crate::memory::MEMORY_TYPES.len()).filter(|i| bits & (1 << i) != 0).collect();
        // The first type is a mappable one (an allocation that asks for no property can be mapped), and one is device-local.
        assert_ne!(type_of(usable[0]) & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
        assert!(usable.iter().any(|&i| type_of(i) & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT != 0));
        assert!(usable.iter().all(|&i| type_of(i) & VK_MEMORY_PROPERTY_PROTECTED_BIT == 0));
    }

    #[test]
    fn only_a_transient_attachment_binds_to_the_lazily_allocated_memory_type() {
        let dev = crate::testutil::test_device();
        let image = |usage| {
            let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
            ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ci.imageType = VK_IMAGE_TYPE_2D;
            ci.format = VK_FORMAT_R8G8B8A8_UNORM;
            ci.extent = VkExtent3D { width: 8, height: 8, depth: 1 };
            ci.mipLevels = 1;
            ci.arrayLayers = 1;
            ci.samples = VK_SAMPLE_COUNT_1_BIT;
            ci.tiling = VK_IMAGE_TILING_OPTIMAL;
            ci.usage = usage;
            Image::new(&dev, &ci).unwrap().requirements().memoryTypeBits
        };
        let lazy = crate::memory::LAZY_TYPE_BITS;
        let transient = image(VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
        assert_eq!(transient, UNPROTECTED_TYPE_BITS | lazy);
        assert_eq!(image(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT), UNPROTECTED_TYPE_BITS);
        let lazily = crate::memory::MEMORY_TYPES[lazy.trailing_zeros() as usize];
        assert_eq!(lazily, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT);
        let buffer = Buffer::new(&dev, 256, VK_BUFFER_USAGE_TRANSFER_DST_BIT).unwrap();
        assert_eq!(buffer.requirements().memoryTypeBits & lazy, 0);
    }

    #[test]
    fn a_view_keeps_its_minimum_level_of_detail_relative_to_its_base_level() {
        let dev = crate::testutil::test_device();
        let mut ici: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_R8G8B8A8_UNORM;
        ici.extent = VkExtent3D { width: 8, height: 8, depth: 1 };
        ici.mipLevels = 4;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        let img = Image::new(&dev, &ici).unwrap();
        let min_lod = VkImageViewMinLodCreateInfoEXT { sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT, pNext: std::ptr::null(), minLod: 1.5 };
        let view = |base_mip, pnext: *const std::ffi::c_void| {
            let mut ci: VkImageViewCreateInfo = unsafe { core::mem::zeroed() };
            ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            ci.pNext = pnext;
            ci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ci.format = VK_FORMAT_R8G8B8A8_UNORM;
            ci.subresourceRange = VkImageSubresourceRange { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, baseMipLevel: base_mip, levelCount: 4 - base_mip, baseArrayLayer: 0, layerCount: 1 };
            ImageView::new(&img, &ci).unwrap()
        };
        let word = |v: &ImageView, at: usize| {
            let r = crate::sampler_state::record(Some(v), None);
            f32::from_le_bytes(r[at..at + 4].try_into().unwrap())
        };
        let flags = |v: &ImageView| i32::from_le_bytes(crate::sampler_state::record(Some(v), None)[20..24].try_into().unwrap());
        let plain = view(0, std::ptr::null());
        assert_eq!((plain.min_lod, word(&plain, 44)), (0.0, 0.0));
        assert_eq!(flags(&plain) & (1 << 24), 0);
        // The level is the image's: from the view of the second level on, it is half a level of the view.
        let whole = view(0, &min_lod as *const _ as *const _);
        assert_eq!((whole.min_lod, word(&whole, 44)), (1.5, 1.5));
        assert_ne!(flags(&whole) & (1 << 24), 0);
        let from_second = view(1, &min_lod as *const _ as *const _);
        assert_eq!(word(&from_second, 44), 0.5);
        // A level below the view's base level asks for nothing.
        let from_third = view(2, &min_lod as *const _ as *const _);
        assert_eq!(word(&from_third, 44), 0.0);
        assert_eq!(flags(&from_third) & (1 << 24), 0);
    }

    #[test]
    fn a_view_of_another_format_of_the_texel_size_is_a_view_of_a_peer_image() {
        let dev = crate::testutil::test_device();
        let img = color_image(&dev, VK_FORMAT_R8G8B8A8_UNORM, [4, 4]);
        // The sRGB flavour is a view of the texture itself; a format of another channel type is not.
        assert!(view_of(&img, VK_FORMAT_R8G8B8A8_SRGB).unwrap().alias.is_none());
        let uint = view_of(&img, VK_FORMAT_R8G8B8A8_UINT).unwrap();
        let alias = uint.alias.clone().expect("a view of another format reads an alias");
        assert_eq!(alias.info.vk, VK_FORMAT_R8G8B8A8_UINT);
        assert!(Arc::ptr_eq(&uint.target(), &alias));
        // The same alias serves every view of the format, and the two images are peers.
        assert!(Arc::ptr_eq(&view_of(&img, VK_FORMAT_R8G8B8A8_UINT).unwrap().target(), &alias));
        assert!(Arc::ptr_eq(&img.peer_group().unwrap(), &alias.peer_group().unwrap()));
        // Other texel sizes cannot be viewed.
        assert!(view_of(&img, VK_FORMAT_R8_UNORM).is_err());
        assert!(view_of(&img, VK_FORMAT_R16G16B16A16_UINT).is_err());
        // Another format of four bytes that is not a texture format at all (packed) is a view as well.
        assert!(view_of(&img, VK_FORMAT_R32_UINT).unwrap().alias.is_some());
    }

    #[test]
    fn an_alias_is_bound_where_its_image_is() {
        let dev = crate::testutil::test_device();
        let img = color_image(&dev, VK_FORMAT_R8G8B8A8_UNORM, [4, 4]);
        let early = view_of(&img, VK_FORMAT_R32_UINT).unwrap().alias.clone().unwrap();
        assert!(early.tex().is_none());
        assert_eq!(img.bind(crate::memory::DeviceMemory::new(1 << 20, 0), 256), VK_SUCCESS);
        assert!(early.tex().is_some());
        // Bound after the image, it is bound at once.
        let late = view_of(&img, VK_FORMAT_R8G8B8A8_SINT).unwrap().alias.clone().unwrap();
        assert!(late.tex().is_some());
    }

    #[test]
    fn the_sampler_of_a_non_filtering_binding_does_not_compare() {
        let mut ci: VkSamplerCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        ci.magFilter = VK_FILTER_LINEAR;
        ci.minFilter = VK_FILTER_LINEAR;
        ci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        ci.compareEnable = 1;
        ci.compareOp = VK_COMPARE_OP_LESS;
        let desc = sampler_desc(&ci);
        assert!(desc.compare.is_some());
        // (A shader that reads the image of a shadow sampler without comparing, as `textureQueryLod` does, declares no comparison.)
        let nearest = nearest_desc(&desc);
        assert!(nearest.compare.is_none());
        assert_eq!((nearest.mag_filter, nearest.min_filter, nearest.mipmap_filter), (FilterMode::Nearest, FilterMode::Nearest, FilterMode::Nearest));
        assert_eq!((nearest.address_mode_u, nearest.lod_max_clamp), (desc.address_mode_u, desc.lod_max_clamp));
    }

    #[test]
    fn the_alias_of_a_presentable_image_has_a_texture_of_its_own() {
        let dev = crate::testutil::test_device();
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = VK_FORMAT_B8G8R8A8_UNORM;
        ci.extent = VkExtent3D { width: 4, height: 4, depth: 1 };
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        let (img, tex) = Image::new_presentable(&dev, &ci).unwrap();
        // (The channel order is not a view of the texture: the view reads the alias, which has no memory to be bound to.)
        let alias = view_of(&img, VK_FORMAT_R8G8B8A8_UNORM).unwrap().alias.clone().expect("a view of another channel order reads an alias");
        assert!(alias.tex().is_some_and(|t| t != tex));
        assert!(Arc::ptr_eq(&img.peer_group().unwrap(), &alias.peer_group().unwrap()));
        // An image made for a swapchain has its texture when it is bound to an image of the swapchain: the alias made before follows.
        let chained = VkImageSwapchainCreateInfoKHR { sType: VK_STRUCTURE_TYPE_IMAGE_SWAPCHAIN_CREATE_INFO_KHR, pNext: std::ptr::null(), swapchain: VkSwapchainKHR(1) };
        let mut ci2 = ci;
        ci2.pNext = &chained as *const _ as *const _;
        let made_for = Image::new(&dev, &ci2).unwrap();
        let early = view_of(&made_for, VK_FORMAT_R8G8B8A8_UNORM).unwrap().alias.clone().unwrap();
        assert!(early.tex().is_none());
        assert_eq!(made_for.bind_texture(tex), VK_SUCCESS);
        assert!(early.tex().is_some_and(|t| t != tex));
    }

    #[test]
    fn images_bound_to_the_same_bytes_with_the_same_layout_are_peers() {
        let dev = crate::testutil::test_device();
        let memory = crate::memory::DeviceMemory::new(1 << 20, 0);
        let a = color_image(&dev, VK_FORMAT_R8G8B8A8_UNORM, [8, 8]);
        let same = color_image(&dev, VK_FORMAT_R32_UINT, [8, 8]);
        let shifted = color_image(&dev, VK_FORMAT_R32_UINT, [8, 8]);
        let other_shape = color_image(&dev, VK_FORMAT_R32_UINT, [4, 8]);
        let other_size = color_image(&dev, VK_FORMAT_R8_UNORM, [8, 8]);
        for (img, offset) in [(&a, 0), (&same, 0), (&shifted, 4096), (&other_shape, 0), (&other_size, 0)] {
            assert_eq!(img.bind(memory.clone(), offset), VK_SUCCESS);
        }
        assert!(Arc::ptr_eq(&a.peer_group().unwrap(), &same.peer_group().unwrap()));
        assert!(shifted.peer_group().is_none());
        assert!(other_shape.peer_group().is_none());
        assert!(other_size.peer_group().is_none());
    }

    #[test]
    fn the_writer_of_a_peer_group_is_the_last_image_that_wrote() {
        let dev = crate::testutil::test_device();
        let a = color_image(&dev, VK_FORMAT_R8G8B8A8_UNORM, [4, 4]);
        let b = view_of(&a, VK_FORMAT_R32_UINT).unwrap().alias.clone().unwrap();
        let group = a.peer_group().unwrap();
        assert_eq!(group.state().0, 0);
        group.wrote(&b);
        let (generation, writer) = group.state();
        assert_eq!(generation, 1);
        assert!(Arc::ptr_eq(&writer.unwrap(), &b));
        // The writer has its own texels; the other peer is a generation behind.
        assert_eq!((b.seen(), a.seen()), (1, 0));
    }

    fn volume(dev: &Arc<Device>, depth: u32, flags: VkImageCreateFlags, usage: VkImageUsageFlags) -> Arc<Image> {
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.flags = flags;
        ci.imageType = VK_IMAGE_TYPE_3D;
        ci.format = VK_FORMAT_R8G8B8A8_UINT;
        ci.extent = VkExtent3D { width: 4, height: 4, depth };
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = usage;
        Image::new(dev, &ci).unwrap()
    }

    fn slices_view(img: &Arc<Image>, view_type: VkImageViewType, first: u32, count: u32, sliced: bool) -> Arc<ImageView> {
        let sliced_info = VkImageViewSlicedCreateInfoEXT { sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT, pNext: std::ptr::null(), sliceOffset: first, sliceCount: count };
        let mut ci: VkImageViewCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ci.viewType = view_type;
        ci.format = VK_FORMAT_R8G8B8A8_UINT;
        let range = if sliced { (0, 1) } else { (first, count) };
        ci.subresourceRange = VkImageSubresourceRange { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, baseMipLevel: 0, levelCount: 1, baseArrayLayer: range.0, layerCount: range.1 };
        if sliced {
            ci.pNext = &sliced_info as *const _ as *const std::ffi::c_void;
        }
        ImageView::new(img, &ci).unwrap()
    }

    #[test]
    fn a_view_of_some_slices_of_a_volume_is_a_view_of_a_slab() {
        let dev = crate::testutil::test_device();
        let storage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        let img = volume(&dev, 4, VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT, storage);
        // Slices 1 and 2 of 4: a 3D image of two slices stands in for the view, and sampling through the view reads the whole level.
        let view = slices_view(&img, VK_IMAGE_VIEW_TYPE_3D, 1, 2, true);
        let (of, link) = view.image.slab_link().unwrap();
        assert!(Arc::ptr_eq(&of, &img));
        assert_eq!(link, SlabLink { mip: 0, first: 1, count: 2, flat: false });
        assert_eq!((view.image.image_type, view.image.extent.depth), (VK_IMAGE_TYPE_3D, 2));
        assert!(view.whole.as_ref().is_some_and(|w| Arc::ptr_eq(&w.image, &img)));
        assert!(Arc::ptr_eq(&slices_view(&img, VK_IMAGE_VIEW_TYPE_3D, 1, 2, true).image, &view.image));
        // All the remaining slices; or all of them, which needs no slab.
        assert_eq!(slices_view(&img, VK_IMAGE_VIEW_TYPE_3D, 1, VK_REMAINING_3D_SLICES_EXT, true).image.slab_link().unwrap().1.count, 3);
        let all = slices_view(&img, VK_IMAGE_VIEW_TYPE_3D, 0, 4, true);
        assert!(Arc::ptr_eq(&all.image, &img) && all.whole.is_none());
        // A 2D view of a slice, and of two as an array: 2D images of their own.
        let flat = slices_view(&img, VK_IMAGE_VIEW_TYPE_2D, 2, 1, false);
        assert_eq!(flat.image.slab_link().unwrap().1, SlabLink { mip: 0, first: 2, count: 1, flat: true });
        assert_eq!((flat.image.image_type, flat.image.array_layers), (VK_IMAGE_TYPE_2D, 1));
        let layers = slices_view(&img, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 1, 2, false);
        assert_eq!((layers.image.image_type, layers.image.array_layers, layers.layer_count), (VK_IMAGE_TYPE_2D, 2, 2));
        // Without the flag the view stays the image's own; with the array flag and an attachment usage it is a slice of the texture.
        let plain = volume(&dev, 4, 0, storage);
        assert!(Arc::ptr_eq(&slices_view(&plain, VK_IMAGE_VIEW_TYPE_2D, 2, 1, false).image, &plain));
        let attached = volume(&dev, 4, VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT | VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT, storage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
        assert!(Arc::ptr_eq(&slices_view(&attached, VK_IMAGE_VIEW_TYPE_2D, 2, 1, false).image, &attached));
    }

    #[test]
    fn the_remaining_layers_of_a_2d_array_view_of_a_volume_are_its_slices() {
        let dev = crate::testutil::test_device();
        let usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        // (The array layers of a volume are 1: its slices are what a 2D view counts.)
        let own = volume(&dev, 4, VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT, usage);
        for (base, layers) in [(0, 4), (1, 3), (2, 2), (3, 1)] {
            let view = slices_view(&own, VK_IMAGE_VIEW_TYPE_2D_ARRAY, base, VK_REMAINING_ARRAY_LAYERS, false);
            assert!(Arc::ptr_eq(&view.image, &own));
            assert_eq!((view.base_layer, view.layer_count), (base, layers), "base {base}");
        }
        // The same for the slab of an image that has no array flag.
        let flat = volume(&dev, 4, VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT, usage);
        let view = slices_view(&flat, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 1, VK_REMAINING_ARRAY_LAYERS, false);
        assert_eq!((view.image.slab_link().unwrap().1.count, view.layer_count), (3, 3));
    }

    #[test]
    fn compare_ops() {
        assert_eq!(compare_function(VK_COMPARE_OP_LESS_OR_EQUAL), CompareFunction::LessEqual);
        assert_eq!(compare_function(VK_COMPARE_OP_ALWAYS), CompareFunction::Always);
        assert_eq!(compare_function(VK_COMPARE_OP_NOT_EQUAL), CompareFunction::NotEqual);
    }

    #[test]
    fn the_layers_of_a_multisampled_image_fold_into_blocks_when_a_texture_lacks_the_array_layers() {
        assert_eq!(SampleFold::of(64, 64, 2048), SampleFold { per_block: 32, blocks: 2 });
        assert_eq!(SampleFold::of(33, 64, 2048), SampleFold { per_block: 17, blocks: 2 });
        assert_eq!(SampleFold::of(32, 64, 2048), SampleFold::NONE);
        // (An image of one sample is never folded: more layers than a texture has are refused as before.)
        assert_eq!(SampleFold::of(5000, 1, 2048), SampleFold::NONE);
        for (layers, samples) in [(129, 16), (2048, 2), (100, 64), (1000, 4), (65, 32)] {
            let f = SampleFold::of(layers, samples, 2048);
            assert!(f.per_block * samples <= 2048, "{layers} layers of {samples}: a block fits the texture, {f:?}");
            assert!(f.per_block * f.blocks >= layers && (f.blocks - 1) * f.per_block < layers, "{layers} layers of {samples}: no empty block, {f:?}");
        }
    }

    fn multisampled_image(dev: &Arc<Device>, layers: u32, samples: VkSampleCountFlagBits, usage: VkImageUsageFlags) -> Result<Arc<Image>, VkResult> {
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ci.extent = VkExtent3D { width: 16, height: 8, depth: 1 };
        ci.mipLevels = 1;
        ci.arrayLayers = layers;
        ci.samples = samples;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = usage;
        Image::new(dev, &ci)
    }

    #[test]
    fn a_folded_image_holds_the_samples_of_a_layer_in_the_columns_of_its_block() {
        let dev = crate::testutil::test_device();
        let layers = dev.adapter.limits().max_texture_array_layers as u32 / 8 * 2;
        let usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        let img = multisampled_image(&dev, layers, VK_SAMPLE_COUNT_8_BIT, usage).unwrap();
        let per = layers / 2;
        assert_eq!(img.fold, SampleFold { per_block: per, blocks: 2 });
        assert_eq!(img.texture_layers(), per * 8);
        // (The second block's layers are in the columns past the first block's.)
        assert_eq!(img.sample_at(1, 3), (0, 8 + 3));
        assert_eq!(img.sample_at(per + 1, 3), (16, 8 + 3));
        assert_eq!((img.block_run(per - 2), img.block_run(per + 5)), (2, per - 5));
        // (An image that fits is as it was.)
        let plain = multisampled_image(&dev, 2, VK_SAMPLE_COUNT_8_BIT, usage).unwrap();
        assert_eq!((plain.fold, plain.sample_at(1, 3), plain.texture_layers()), (SampleFold::NONE, (0, 11), 16));
    }

    #[test]
    fn a_folded_image_is_only_for_the_shaders_and_the_transfers() {
        let dev = crate::testutil::test_device();
        let layers = dev.adapter.limits().max_texture_array_layers as u32 / 8 * 2;
        for usage in [VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT, VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT] {
            // (An attachment cannot be folded: its layers are spread over textures.)
            let img = multisampled_image(&dev, layers, VK_SAMPLE_COUNT_8_BIT, VK_IMAGE_USAGE_SAMPLED_BIT | usage).unwrap();
            assert!(!img.parts.is_empty() && img.fold == SampleFold::NONE);
        }
    }
}

/// Moved by every change of the range of a float depth image (`Image::set_range`) and by every raw level made for a
/// block-compressed image (`Image::raw_level`): what was worked out from those of images (a draw template) holds while it stays.
pub(crate) static IMAGE_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
