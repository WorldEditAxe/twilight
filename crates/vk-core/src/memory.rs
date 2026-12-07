//! `VkDeviceMemory`. Host-visible memory has a CPU copy (the "shadow"): the application maps it and writes into
//! it; at every submit the 4 KiB blocks of the bound buffers that changed since the last upload go to the GPU
//! (block hashes, no full copy), and after the GPU may have written a buffer its contents are read back into the
//! shadow. Device-local memory has no shadow: it only decides where resources are created. A memory the host could
//! never hold in full (more than [`crate::host_budget::capacity`]) is not mapped: `VK_ERROR_OUT_OF_HOST_MEMORY`.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, Weak};

use vk_types::*;

use crate::bda::AddressSpace;
use crate::handle::np_handle;
use crate::resource::{Buffer, Image};
use crate::util::{align_up, lock};

/// Granularity of the change detection.
pub const BLOCK: usize = 4096;

/// Memory type 0: DEVICE_LOCAL; 1: HOST_VISIBLE | HOST_COHERENT; 2: HOST_VISIBLE | HOST_COHERENT | HOST_CACHED;
/// 3: DEVICE_LOCAL | PROTECTED (what protected buffers and images bind to; the memory is not isolated from the
/// application, only kept apart from the unprotected resources and the host); 4: DEVICE_LOCAL | DEVICE_COHERENT | DEVICE_UNCACHED
/// (`VK_AMD_device_coherent_memory`: the device has one cache, which the writes of an invocation reach in order, so memory is coherent
/// across the device whatever type it is of); 5: DEVICE_LOCAL | LAZILY_ALLOCATED (what the images that are transient attachments can
/// bind to: the device commits no more of it than it uses, the engine does not tell, see `vkGetDeviceMemoryCommitment`).
pub const MEMORY_TYPES: [VkMemoryPropertyFlags; 6] = [
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT,
];

/// The memory types an application's own memory can be imported as (`VK_EXT_external_memory_host`): the host-visible ones.
pub const HOST_VISIBLE_TYPE_BITS: u32 = 0b0110;
/// The alignment of the pointer and the size of memory imported from the application (`minImportedHostPointerAlignment`).
pub const HOST_POINTER_ALIGNMENT: u64 = 4096;

/// `minPlacedMemoryMapAlignment` (`VK_EXT_map_memory_placed`): the page size.
pub const PLACED_ALIGNMENT: u64 = 4096;

/// Whether memory can be mapped at an address the application chose (`VK_EXT_map_memory_placed`).
pub use placed::SUPPORTED as PLACED_MAPPING;

/// Pages at an address the application reserved (`VK_EXT_map_memory_placed`): they replace the reservation, and a mapping that
/// ends puts a reservation (no access) back or leaves the range unmapped.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod placed {
    use std::ffi::c_void;

    extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
    }

    pub const SUPPORTED: bool = true;
    const PROT_NONE: i32 = 0;
    const PROT_READ_WRITE: i32 = 3;
    const MAP_PRIVATE_ANONYMOUS: i32 = 0x02 | 0x20;
    const MAP_FIXED: i32 = 0x10;

    fn rounded(len: usize) -> usize {
        len.next_multiple_of(super::PLACED_ALIGNMENT as usize)
    }

    /// Zero-filled pages for `len` bytes at `addr`, replacing what was there.
    ///
    /// # Safety
    /// `addr` is page aligned and the range is the application's to give (it reserved it for this mapping).
    pub unsafe fn map(addr: *mut u8, len: usize) -> bool {
        // SAFETY: per the contract above; `MAP_FIXED` replaces the pages of the range and nothing else.
        let p = unsafe { mmap(addr as *mut c_void, rounded(len), PROT_READ_WRITE, MAP_PRIVATE_ANONYMOUS | MAP_FIXED, -1, 0) };
        p as usize == addr as usize
    }

    /// The range after a mapping ended: reserved with no access (`reserve`), or unmapped.
    ///
    /// # Safety
    /// The range was given by [`map`].
    pub unsafe fn release(addr: *mut u8, len: usize, reserve: bool) {
        // SAFETY: per the contract above.
        unsafe {
            if reserve {
                mmap(addr as *mut c_void, rounded(len), PROT_NONE, MAP_PRIVATE_ANONYMOUS | MAP_FIXED, -1, 0);
            } else {
                munmap(addr as *mut c_void, rounded(len));
            }
        }
    }

    /// A range of `len` bytes reserved with no access, at an address of the system's choosing (what an application does before
    /// it asks for a placed mapping).
    #[cfg(test)]
    pub fn reserve_any(len: usize) -> *mut u8 {
        // SAFETY: a fresh anonymous mapping.
        let p = unsafe { mmap(std::ptr::null_mut(), rounded(len), PROT_NONE, MAP_PRIVATE_ANONYMOUS, -1, 0) };
        assert_ne!(p as isize, -1);
        p as *mut u8
    }
}

#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
mod placed {
    pub const SUPPORTED: bool = false;

    pub unsafe fn map(_addr: *mut u8, _len: usize) -> bool {
        false
    }

    pub unsafe fn release(_addr: *mut u8, _len: usize, _reserve: bool) {}
}

/// The memory types protected resources bind to, and the others.
pub const PROTECTED_TYPE_BITS: u32 = 0b1000;
pub const UNPROTECTED_TYPE_BITS: u32 = 0b1_0111;
/// The memory type that only an image that is a transient attachment binds to, besides the unprotected ones.
pub const LAZY_TYPE_BITS: u32 = 0b10_0000;
/// The memory types a linear image binds to: the host-visible ones, which the application maps, and the device-local one that is not
/// the first type (every image can be bound to a device-local type; an allocation that asks for no property still gets a type the
/// application can map).
pub const LINEAR_TYPE_BITS: u32 = 0b1_0110;

/// The granule a shadow of this module's own is allocated in: a GPU maps host-visible memory in whole pages, so a write a little past
/// the end of an allocation (an application bug that is harmless on hardware: the CTS fragment shading rate tests copy a 64-byte quad
/// into a 24-byte vertex buffer) lands in bytes nothing reads, as it does there, instead of in the heap of the process.
const SHADOW_GRANULE: usize = 4096;

/// The bytes a shadow of `len` bytes is allocated with: whole granules, and room to align its start to 64.
fn shadow_alloc_len(len: usize) -> Option<usize> {
    len.checked_next_multiple_of(SHADOW_GRANULE)?.checked_add(64)
}

/// A zero-filled byte region whose start is 64-byte aligned (`minMemoryMapAlignment`) and whose allocation runs on to the end of a
/// [`SHADOW_GRANULE`], or the application's own memory that a memory object imported (`VK_EXT_external_memory_host`).
pub struct Shadow {
    buf: Vec<u8>,
    start: usize,
    len: usize,
    host: Option<HostBytes>,
    /// `host` is pages of this module's own at the address of a placed mapping (`VK_EXT_map_memory_placed`), not the application's memory.
    placed: bool,
}

/// Memory of the application (`VK_EXT_external_memory_host`): valid until the memory object that imported it is freed.
struct HostBytes(*mut u8);

// SAFETY: the application keeps the memory valid and accessible from every thread until `vkFreeMemory` (and the shadow is only used
// under the memory's lock).
unsafe impl Send for HostBytes {}

impl Shadow {
    pub fn new(len: usize) -> Shadow {
        // `vec![0; n]` is a lazily zeroed allocation: untouched pages cost nothing.
        let buf = vec![0u8; shadow_alloc_len(len).expect("shadow size overflow")];
        let start = (64 - (buf.as_ptr() as usize & 63)) & 63;
        Shadow { buf, start, len, host: None, placed: false }
    }

    /// [`Shadow::new`] for the memory of an application: `None` when the host cannot hold `len` bytes (more than
    /// [`crate::host_budget::capacity`], or what the allocator refuses) where `new` would stop the process.
    pub fn try_new(len: usize) -> Option<Shadow> {
        let total = shadow_alloc_len(len)?;
        if total as u64 > crate::host_budget::capacity() {
            return None;
        }
        let layout = std::alloc::Layout::array::<u8>(total).ok()?;
        // SAFETY: the layout is not empty (64 bytes at least); a refusal is a null pointer, which is handled.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return None;
        }
        // SAFETY: `ptr` is `total` zeroed bytes of the global allocator, with the layout of a `Vec<u8>` of that capacity; the vector
        // owns them from here (and, like `vec![0; n]`, leaves the pages untouched: they exist when written).
        let buf = unsafe { Vec::from_raw_parts(ptr, total, total) };
        let start = (64 - (buf.as_ptr() as usize & 63)) & 63;
        Some(Shadow { buf, start, len, host: None, placed: false })
    }

    /// The `len` bytes at `ptr`, which the application keeps valid until the memory is freed.
    fn imported(ptr: *mut u8, len: usize) -> Shadow {
        Shadow { buf: Vec::new(), start: 0, len, host: Some(HostBytes(ptr)), placed: false }
    }

    /// Fresh zero pages at `addr` for `len` bytes (the contents of a memory nothing was ever written to), or `None` when they cannot go there.
    ///
    /// # Safety
    /// `addr` is page aligned, and the application gives the range (see [`placed::map`]).
    unsafe fn placed_new(addr: *mut u8, len: usize) -> Option<Shadow> {
        // SAFETY: per the contract above.
        unsafe { placed::map(addr, len) }.then(|| Shadow { buf: Vec::new(), start: 0, len, host: Some(HostBytes(addr)), placed: true })
    }

    /// The bytes of this shadow in pages at `addr`.
    ///
    /// # Safety
    /// As for [`Shadow::placed_new`].
    unsafe fn placed_copy(&self, addr: *mut u8) -> Option<Shadow> {
        // SAFETY: per the contract above.
        let mut sh = unsafe { Shadow::placed_new(addr, self.len) }?;
        sh.bytes_mut().copy_from_slice(self.bytes());
        Some(sh)
    }

    /// The bytes of a placed shadow in memory of this module's own once the mapping ends; the range goes back to the application
    /// reserved (`reserve`) or unmapped.
    fn unplaced(&self, reserve: bool) -> Shadow {
        let owned = self.owned();
        if let (true, Some(h)) = (self.placed, &self.host) {
            // SAFETY: the range was mapped by `placed_new` and nothing refers to it any more (the copy above is the shadow now).
            unsafe { placed::release(h.0, self.len, reserve) };
        }
        owned
    }

    pub fn bytes(&self) -> &[u8] {
        match &self.host {
            // SAFETY: `len` bytes at the imported pointer are valid until the memory is freed (see `HostBytes`).
            Some(h) => unsafe { std::slice::from_raw_parts(h.0, self.len) },
            None => &self.buf[self.start..self.start + self.len],
        }
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        let (s, l) = (self.start, self.len);
        match &self.host {
            // SAFETY: as in `bytes`; the application's own writes are not synchronised with ours, as they are not with the GPU's.
            Some(h) => unsafe { std::slice::from_raw_parts_mut(h.0, l) },
            None => &mut self.buf[s..s + l],
        }
    }

    /// A copy of the bytes in memory of this module's own.
    fn owned(&self) -> Shadow {
        let mut sh = Shadow::new(self.len);
        sh.bytes_mut().copy_from_slice(self.bytes());
        sh
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.bytes_mut().as_mut_ptr()
    }
}

struct MemInner {
    shadow: Option<Shadow>,
    /// The shadow is memory of the application (`VK_EXT_external_memory_host`): it writes to it whenever it likes.
    imported: bool,
    mapped: Option<(u64, u64)>,
    /// Set while mapped and by `unmap`: the next submit still has to look at the shadow.
    sync_pending: bool,
    /// Buffers bound to this memory.
    buffers: Vec<Weak<Buffer>>,
    /// Images bound to this memory (the ones that may alias each other).
    images: Vec<Weak<Image>>,
    tensors: Vec<Weak<crate::tensor::Tensor>>,
    /// The contents of the parts of sparse resources that were bound here (see [`crate::sparse_bind`]).
    backing: Option<Arc<Buffer>>,
    /// The sparse buffers and images that have a part bound here.
    sparse_buffers: Vec<Weak<Buffer>>,
    sparse_images: Vec<Weak<Image>>,
}

pub struct DeviceMemory {
    pub size: u64,
    pub type_index: u32,
    /// What the device memory report calls the memory object (never 0).
    pub id: u64,
    /// The priority the application gave (`VK_EXT_memory_priority`), as the bits of an `f32`: kept, with no effect
    /// (nothing here is ever paged out).
    priority: AtomicU32,
    /// The device address of the first byte (`VK_KHR_buffer_device_address`): set at allocation for memory allocated
    /// with the device address flag, never changed. The range is reserved in the device's address space until the
    /// memory is freed (see [`DeviceMemory::release_address`]).
    pub address: Option<u64>,
    /// The address space the range of `address` is given back to.
    space: Option<Arc<AddressSpace>>,
    address_released: AtomicBool,
    inner: Mutex<MemInner>,
}

np_handle!(DeviceMemory, VkDeviceMemory);

impl Drop for DeviceMemory {
    fn drop(&mut self) {
        self.release_address();
        self.release_placed();
    }
}

impl DeviceMemory {
    pub fn new(size: u64, type_index: u32) -> Arc<DeviceMemory> {
        Arc::new(DeviceMemory::build(size, type_index, None))
    }

    /// A memory with a device address: reserves `size` bytes in `space` (at `requested` when given: the capture
    /// address of a replay; see [`AddressSpace::alloc`] for the errors) and names itself the owner of the range.
    pub fn with_address(size: u64, type_index: u32, space: &Arc<AddressSpace>, requested: Option<u64>) -> Result<Arc<DeviceMemory>, VkResult> {
        let address = space.alloc(size, requested).inspect_err(|_| {
            if let Some(requested) = requested {
                crate::util::diag(&format!("memory: the capture address {requested:#x} (size {size}) is refused:{}", space.describe_holders(requested, size)));
            }
        })?;
        Ok(Arc::new_cyclic(|me| {
            space.attach(address, me.clone());
            DeviceMemory::build(size, type_index, Some((space.clone(), address)))
        }))
    }

    fn build(size: u64, type_index: u32, range: Option<(Arc<AddressSpace>, u64)>) -> DeviceMemory {
        DeviceMemory {
            size,
            type_index,
            id: crate::debug_ext::next_memory_object_id(),
            priority: AtomicU32::new(0.5f32.to_bits()),
            address: range.as_ref().map(|r| r.1),
            space: range.map(|r| r.0),
            address_released: AtomicBool::new(false),
            inner: Mutex::new(MemInner { shadow: None, imported: false, mapped: None, sync_pending: false, buffers: Vec::new(), images: Vec::new(), tensors: Vec::new(), backing: None, sparse_buffers: Vec::new(), sparse_images: Vec::new() }),
        }
    }

    /// Gives the address range back (`vkFreeMemory`; also done when the memory is dropped). The memory can outlive
    /// `vkFreeMemory` as long as a buffer bound to it does, but its range must not: the next allocation may reuse it.
    /// Safe to call again.
    pub fn release_address(&self) {
        if let (Some(space), Some(address)) = (&self.space, self.address) {
            if !self.address_released.swap(true, Ordering::SeqCst) {
                space.free(address);
            }
        }
    }

    /// A memory object whose contents are the `size` bytes of the application at `ptr` (`VK_EXT_external_memory_host`): the application
    /// keeps them valid until [`DeviceMemory::detach_host`] (`vkFreeMemory`), reads what the GPU wrote there once it waited for the
    /// work, and writes there at any time.
    pub fn import_host(size: u64, type_index: u32, ptr: *mut u8) -> Result<Arc<DeviceMemory>, VkResult> {
        let len = usize::try_from(size).map_err(|_| VK_ERROR_OUT_OF_HOST_MEMORY)?;
        let m = DeviceMemory::build(size, type_index, None);
        {
            let mut inner = lock(&m.inner);
            inner.shadow = Some(Shadow::imported(ptr, len));
            inner.imported = true;
            inner.sync_pending = true;
        }
        Ok(Arc::new(m))
    }

    /// The memory object is freed: what it imported is the application's again, and buffers still bound keep a copy of it.
    pub fn detach_host(&self) {
        let mut m = lock(&self.inner);
        if m.imported {
            m.imported = false;
            m.shadow = m.shadow.as_ref().map(Shadow::owned);
        }
        drop(m);
        self.release_placed();
    }

    /// Freeing a memory that is mapped at a placed address unmaps it: the range is the application's again, unmapped.
    fn release_placed(&self) {
        let mut m = lock(&self.inner);
        if m.shadow.as_ref().is_some_and(|s| s.placed) {
            m.mapped = None;
            m.shadow = m.shadow.as_ref().map(|s| s.unplaced(false));
        }
    }

    /// Sets the priority (clamped to 0 to 1; the default is 0.5).
    pub fn set_priority(&self, p: f32) {
        self.priority.store(p.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }

    pub fn priority(&self) -> f32 {
        f32::from_bits(self.priority.load(Ordering::Relaxed))
    }

    pub fn is_host_visible(&self) -> bool {
        matches!(self.type_index, 1 | 2)
    }

    /// The bytes of this memory's shadow: `VK_ERROR_OUT_OF_HOST_MEMORY` when the host could never hold them (more than
    /// [`crate::host_budget::capacity`]: the application would fill it and the process be stopped by the kernel).
    fn shadow_len(&self) -> Result<usize, VkResult> {
        usize::try_from(self.size).ok().filter(|_| self.size <= crate::host_budget::capacity()).ok_or(VK_ERROR_OUT_OF_HOST_MEMORY)
    }

    /// The shadow of this memory (zero-filled; its pages exist when written), or `VK_ERROR_OUT_OF_HOST_MEMORY` when the host cannot
    /// give it.
    fn new_shadow(&self) -> Result<Shadow, VkResult> {
        Shadow::try_new(self.shadow_len()?).ok_or(VK_ERROR_OUT_OF_HOST_MEMORY)
    }

    /// `vkMapMemory`: the address of byte `offset` of the shadow (allocated on first use).
    pub fn map(&self, offset: u64, size: u64) -> Result<*mut u8, VkResult> {
        if !self.is_host_visible() {
            return Err(VK_ERROR_MEMORY_MAP_FAILED);
        }
        let size = if size == VK_WHOLE_SIZE { self.size.saturating_sub(offset) } else { size };
        if offset >= self.size || offset + size > self.size {
            return Err(VK_ERROR_MEMORY_MAP_FAILED);
        }
        let mut m = lock(&self.inner);
        if m.mapped.is_some() {
            return Err(VK_ERROR_MEMORY_MAP_FAILED);
        }
        if m.shadow.is_none() {
            m.shadow = Some(self.new_shadow()?);
        }
        let Some(sh) = m.shadow.as_mut() else { return Err(VK_ERROR_OUT_OF_HOST_MEMORY) };
        let base = sh.as_mut_ptr();
        m.mapped = Some((offset, size));
        m.sync_pending = true;
        // SAFETY: `offset` is inside the allocation (checked above).
        Ok(unsafe { base.add(offset as usize) })
    }

    /// `vkMapMemory2` with `VK_MEMORY_MAP_PLACED_BIT_EXT`: the memory's pages go to `addr`, which the application reserved, and the
    /// whole allocation is mapped there (`memoryMapRangePlaced` is not offered, so `offset` is 0 and `size` all of it).
    pub fn map_placed(&self, addr: *mut u8, offset: u64, size: u64) -> Result<*mut u8, VkResult> {
        if !placed::SUPPORTED
            || !self.is_host_visible()
            || addr.is_null()
            || addr as u64 % PLACED_ALIGNMENT != 0
            || offset != 0
            || (size != VK_WHOLE_SIZE && size != self.size)
        {
            return Err(VK_ERROR_MEMORY_MAP_FAILED);
        }
        let mut m = lock(&self.inner);
        if m.mapped.is_some() || m.imported {
            return Err(VK_ERROR_MEMORY_MAP_FAILED);
        }
        // (A memory with no shadow yet has to be able to take its pages: the host holds as many as it is given.)
        let len = if m.shadow.is_none() { self.shadow_len()? } else { usize::try_from(self.size).map_err(|_| VK_ERROR_OUT_OF_HOST_MEMORY)? };
        // SAFETY: the application reserved the range for this mapping (`pPlacedAddress` of the call).
        let sh = unsafe {
            match &m.shadow {
                Some(old) => old.placed_copy(addr),
                None => Shadow::placed_new(addr, len),
            }
        };
        m.shadow = Some(sh.ok_or(VK_ERROR_MEMORY_MAP_FAILED)?);
        m.mapped = Some((0, self.size));
        m.sync_pending = true;
        Ok(addr)
    }

    pub fn unmap(&self) {
        self.unmap_reserving(false);
    }

    /// `vkUnmapMemory2`: a placed mapping gives its range back (`VK_MEMORY_UNMAP_RESERVE_BIT_EXT`: reserved with no access, else
    /// unmapped); the contents stay with the memory.
    pub fn unmap_reserving(&self, reserve: bool) {
        let mut m = lock(&self.inner);
        m.mapped = None;
        if m.shadow.as_ref().is_some_and(|s| s.placed) {
            m.shadow = m.shadow.as_ref().map(|s| s.unplaced(reserve));
        }
        // Writes made while mapped still have to reach the GPU at the next submit.
        m.sync_pending = m.shadow.is_some();
    }

    pub fn is_mapped(&self) -> bool {
        lock(&self.inner).mapped.is_some()
    }

    /// Whether the next submit has to compare the shadow with what the GPU has.
    pub fn needs_sync(&self) -> bool {
        let m = lock(&self.inner);
        m.shadow.is_some() && (m.mapped.is_some() || m.sync_pending || m.imported)
    }

    /// The next submit compares the shadow with what the GPU has (a sparse buffer was bound to the memory).
    pub fn request_sync(&self) {
        let mut m = lock(&self.inner);
        m.sync_pending = m.shadow.is_some();
    }

    /// Called after a sync pass: an unmapped memory needs no further looking until it is mapped again.
    pub fn sync_done(&self) {
        let mut m = lock(&self.inner);
        if m.mapped.is_none() && !m.imported {
            m.sync_pending = false;
        }
    }

    /// Runs `f` on `len` shadow bytes at `offset` (zero-padded past the end of the allocation); `None` when the
    /// memory has no shadow yet (nothing was ever mapped: its contents are zeros).
    pub fn with_shadow<R>(&self, offset: u64, len: usize, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
        let m = lock(&self.inner);
        let sh = m.shadow.as_ref()?;
        let bytes = sh.bytes();
        let start = (offset as usize).min(bytes.len());
        let end = (start + len).min(bytes.len());
        if end - start == len {
            Some(f(&bytes[start..end]))
        } else {
            let mut padded = vec![0u8; len];
            padded[..end - start].copy_from_slice(&bytes[start..end]);
            Some(f(&padded))
        }
    }

    /// Stores data the GPU produced into the shadow (allocating it).
    pub fn write_shadow(&self, offset: u64, data: &[u8]) {
        let mut m = lock(&self.inner);
        if m.shadow.is_none() {
            match self.new_shadow() {
                Ok(sh) => m.shadow = Some(sh),
                Err(_) => {
                    crate::util::diag(&format!("memory {}: {} bytes the GPU wrote are lost: the host cannot hold the {} bytes of the memory", self.id, data.len(), self.size));
                    return;
                }
            }
        }
        let Some(sh) = m.shadow.as_mut() else { return };
        let bytes = sh.bytes_mut();
        let start = (offset as usize).min(bytes.len());
        let n = data.len().min(bytes.len() - start);
        bytes[start..start + n].copy_from_slice(&data[..n]);
    }

    pub fn add_buffer(&self, b: &Arc<Buffer>) {
        let mut m = lock(&self.inner);
        m.buffers.retain(|w| w.strong_count() > 0);
        m.buffers.push(Arc::downgrade(b));
    }

    pub fn add_image(&self, i: &Arc<Image>) {
        let mut m = lock(&self.inner);
        m.images.retain(|w| w.strong_count() > 0);
        m.images.push(Arc::downgrade(i));
    }

    pub fn add_tensor(&self, t: &Arc<crate::tensor::Tensor>) {
        let mut m = lock(&self.inner);
        m.tensors.retain(|w| w.strong_count() > 0);
        m.tensors.push(Arc::downgrade(t));
    }

    pub fn tensors(&self) -> Vec<Arc<crate::tensor::Tensor>> {
        lock(&self.inner).tensors.iter().filter_map(Weak::upgrade).collect()
    }

    pub fn images(&self) -> Vec<Arc<Image>> {
        lock(&self.inner).images.iter().filter_map(Weak::upgrade).collect()
    }

    pub fn buffers(&self) -> Vec<Arc<Buffer>> {
        lock(&self.inner).buffers.iter().filter_map(Weak::upgrade).collect()
    }

    /// The buffer that keeps the contents of the parts of sparse resources that were bound here (made when first asked
    /// for; None when the device cannot make it).
    pub fn sparse_backing(&self, dev: &Arc<crate::device::Device>) -> Option<Arc<Buffer>> {
        let mut m = lock(&self.inner);
        if m.backing.is_none() {
            let usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            m.backing = Buffer::with_flags(dev, align_up(self.size.max(4), 16), usage, VK_BUFFER_CREATE_SPARSE_BINDING_BIT).ok().inspect(|b| {
                // (It holds contents, whatever is bound to it: nothing of it is discarded.)
                b.set_strict(false);
            });
        }
        m.backing.clone()
    }

    /// Lists a sparse buffer that has a part bound here (once).
    pub fn add_sparse_buffer(&self, b: &Arc<Buffer>) {
        let mut m = lock(&self.inner);
        m.sparse_buffers.retain(|w| w.strong_count() > 0);
        if !m.sparse_buffers.iter().any(|w| w.as_ptr() == Arc::as_ptr(b)) {
            m.sparse_buffers.push(Arc::downgrade(b));
        }
    }

    pub fn sparse_buffers(&self) -> Vec<Arc<Buffer>> {
        lock(&self.inner).sparse_buffers.iter().filter_map(Weak::upgrade).collect()
    }

    /// Lists a sparse image that has a part bound here (once).
    pub fn add_sparse_image(&self, i: &Arc<Image>) {
        let mut m = lock(&self.inner);
        m.sparse_images.retain(|w| w.strong_count() > 0);
        if !m.sparse_images.iter().any(|w| w.as_ptr() == Arc::as_ptr(i)) {
            m.sparse_images.push(Arc::downgrade(i));
        }
    }

    pub fn sparse_images(&self) -> Vec<Arc<Image>> {
        lock(&self.inner).sparse_images.iter().filter_map(Weak::upgrade).collect()
    }

    /// The backing buffer, if a part of a sparse resource ever left this memory.
    pub fn existing_sparse_backing(&self) -> Option<Arc<Buffer>> {
        lock(&self.inner).backing.clone()
    }
}

fn mix(h: u64, v: u64) -> u64 {
    (h.rotate_left(5) ^ v).wrapping_mul(0x517C_C1B7_2722_0A95)
}

/// A fast 64-bit hash of a block (four independent lanes, so the multiplications overlap).
pub fn hash_block(b: &[u8]) -> u64 {
    let mut lanes = [0x9E37_79B9_7F4A_7C15u64, 0x243F_6A88_85A3_08D3, 0x1319_8A2E_0370_7344, 0xA409_3822_299F_31D0];
    let mut chunks = b.chunks_exact(32);
    for c in &mut chunks {
        for (i, lane) in lanes.iter_mut().enumerate() {
            let v = u64::from_le_bytes(c[i * 8..i * 8 + 8].try_into().unwrap());
            *lane = mix(*lane, v);
        }
    }
    let mut h = mix(mix(mix(lanes[0], lanes[1]), lanes[2]), lanes[3]);
    let rest = chunks.remainder();
    let mut words = rest.chunks_exact(8);
    for w in &mut words {
        h = mix(h, u64::from_le_bytes(w.try_into().unwrap()));
    }
    for &x in words.remainder() {
        h = mix(h, x as u64);
    }
    mix(h, b.len() as u64)
}

/// A hash of a block that is quicker than [`hash_block`] where the CPU has 256-bit vectors, and is only ever compared with itself (the blocks of the
/// memory the application maps are looked at in every submit: a 128 MiB buffer is 32768 of them). Each 128 bytes go into sixteen 64-bit lanes (as
/// XXH3's accumulator does: the lanes take the two halves of each word swapped, and the product of the halves of the word with a key that changes
/// from one 128 bytes to the next, so that the order of the pieces counts); a rest of fewer bytes goes into the scalar hash.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hash_block_avx2(b: &[u8]) -> u64 {
    use std::arch::x86_64::*;
    const STEP: u64 = 0x1D8E_4E27_C47D_124F;
    let mut chunks = b.chunks_exact(128);
    let mut acc = [_mm256_set_epi64x(1, 2, 3, 4), _mm256_set_epi64x(5, 6, 7, 8), _mm256_set_epi64x(9, 10, 11, 12), _mm256_set_epi64x(13, 14, 15, 16)];
    let mut key = _mm256_set_epi64x(0x243F_6A88_85A3_08D3u64 as i64, 0x1319_8A2E_0370_7344u64 as i64, 0xA409_3822_299F_31D0u64 as i64, 0x082E_FA98_EC4E_6C89u64 as i64);
    let step = _mm256_set1_epi64x(STEP as i64);
    for c in &mut chunks {
        for (i, a) in acc.iter_mut().enumerate() {
            // SAFETY: the chunk is 128 bytes, the four loads are 32 each (unaligned loads).
            let d = unsafe { _mm256_loadu_si256(c.as_ptr().add(32 * i) as *const __m256i) };
            let x = _mm256_xor_si256(d, key);
            let product = _mm256_mul_epu32(x, _mm256_srli_epi64(x, 32));
            let swapped = _mm256_shuffle_epi32(d, 0x4E);
            *a = _mm256_add_epi64(*a, _mm256_add_epi64(swapped, product));
        }
        key = _mm256_add_epi64(key, step);
    }
    let mut lanes = [0u64; 16];
    for (i, a) in acc.iter().enumerate() {
        // SAFETY: the lanes are 16 words, the four stores are 4 each.
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().add(4 * i) as *mut __m256i, *a) };
    }
    let mut h = 0x9E37_79B9_7F4A_7C15u64;
    for l in lanes {
        h = mix(h, l);
    }
    let rest = chunks.remainder();
    let mut words = rest.chunks_exact(8);
    for w in &mut words {
        h = mix(h, u64::from_le_bytes(w.try_into().unwrap()));
    }
    for &x in words.remainder() {
        h = mix(h, x as u64);
    }
    mix(h, b.len() as u64)
}

/// See [`hash_block_avx2`]: the same hash of the same bytes every time in a process.
pub fn hash_block_fast(b: &[u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::atomic::{AtomicU8, Ordering};
        // (0: not asked yet, 1: no 256-bit vectors, 2: there are.)
        static AVX2: AtomicU8 = AtomicU8::new(0);
        let mut known = AVX2.load(Ordering::Relaxed);
        if known == 0 {
            known = if std::arch::is_x86_feature_detected!("avx2") { 2 } else { 1 };
            AVX2.store(known, Ordering::Relaxed);
        }
        if known == 2 && b.len() >= 128 {
            // SAFETY: the CPU has AVX2.
            return unsafe { hash_block_avx2(b) };
        }
    }
    hash_block(b)
}

/// `hashes` for `len` bytes that are all zeros, when it is not already one hash per block.
fn sized_hashes(len: usize, hashes: &mut Vec<u64>) {
    let blocks = len.div_ceil(BLOCK);
    if hashes.len() != blocks {
        let zeros = [0u8; BLOCK];
        let full = hash_block_fast(&zeros);
        let tail = len % BLOCK;
        *hashes = vec![full; blocks];
        if tail != 0 && blocks > 0 {
            hashes[blocks - 1] = hash_block_fast(&zeros[..tail]);
        }
    }
}

/// Takes `data` (the bytes of a buffer of `total_len` that start at block `first_block`) as what the GPU has: the hashes of those blocks are
/// what a later [`diff_blocks`] compares with, the others are not touched.
pub fn refresh_blocks(data: &[u8], first_block: usize, total_len: usize, hashes: &mut Vec<u64>) {
    sized_hashes(total_len, hashes);
    for (i, block) in data.chunks(BLOCK).enumerate() {
        if let Some(h) = hashes.get_mut(first_block + i) {
            *h = hash_block_fast(block);
        }
    }
}

/// Compares the blocks of `data` with `hashes` (one per block; empty: nothing was uploaded yet and the GPU holds
/// zeros), updates `hashes`, and returns the changed byte ranges `(offset, len)` with adjacent blocks merged.
pub fn diff_blocks(data: &[u8], hashes: &mut Vec<u64>) -> Vec<(usize, usize)> {
    diff_blocks_at(data, 0, data.len(), hashes)
}

/// [`diff_blocks`] for the part of a buffer of `total_len` bytes that starts at block `first_block` (`data` holds whole blocks, but
/// for the buffer's last): the other blocks' hashes are not touched, and the ranges returned are offsets in the buffer.
/// Bytes of mapped memory compared with what the GPU has, and of the changed blocks found (`VK_TWILIGHT_EXEC_TIMES` prints them).
pub static HOST_COMPARED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static HOST_CHANGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn diff_blocks_at(data: &[u8], first_block: usize, total_len: usize, hashes: &mut Vec<u64>) -> Vec<(usize, usize)> {
    sized_hashes(total_len, hashes);
    HOST_COMPARED.fetch_add(data.len() as u64, std::sync::atomic::Ordering::Relaxed);
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (i, block) in data.chunks(BLOCK).enumerate() {
        let Some(known) = hashes.get_mut(first_block + i) else { break };
        let h = hash_block_fast(block);
        if h != *known {
            *known = h;
            let (off, len) = ((first_block + i) * BLOCK, block.len());
            HOST_CHANGED.fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
            match out.last_mut() {
                Some(last) if last.0 + last.1 == off => last.1 += len,
                _ => out.push((off, len)),
            }
        }
    }
    out
}

/// The most bytes one upload to the GPU carries: a changed range of a buffer (a whole texture's staging buffer, written once)
/// goes up in writes of at most this size. The adapter's queue takes a write in one piece, and the guest's WebGPU transport
/// takes at most 64 MiB in a batch (`webgpu-browser`, `/dev/webgpu`): a 64 MiB write is refused, and with it every
/// command that was recorded in the batch before it (the creation of the objects the next commands name), which the host
/// then answers with "no object N" for the rest of the program's life.
pub const UPLOAD_CHUNK: usize = 16 << 20;

/// `stream.upload_buffer(dst, offset, data)` in pieces of at most [`UPLOAD_CHUNK`] bytes (`offset` and `data.len()` must be
/// multiples of 4, as that function needs; every piece is, as the chunk is).
pub fn upload_chunked(stream: &mut gpu::CommandStream, dst: gpu::BufferId, offset: u64, data: &[u8]) {
    for (i, piece) in data.chunks(UPLOAD_CHUNK).enumerate() {
        stream.upload_buffer(dst, offset + (i * UPLOAD_CHUNK) as u64, piece);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadow_is_aligned_and_zeroed() {
        let mut s = Shadow::new(10_000);
        assert_eq!(s.bytes().len(), 10_000);
        assert_eq!(s.as_mut_ptr() as usize % 64, 0);
        assert!(s.bytes().iter().all(|&b| b == 0));
        s.bytes_mut()[9_999] = 7;
        assert_eq!(s.bytes()[9_999], 7);
    }

    #[test]
    fn shadow_runs_on_to_a_whole_granule() {
        // A write past the end of a small mapped allocation (within its page) stays in the shadow's own allocation.
        for len in [1usize, 24, 32, 4095, 4096, 4097] {
            for mut s in [Shadow::new(len), Shadow::try_new(len).unwrap()] {
                assert_eq!(s.bytes().len(), len);
                let p = s.as_mut_ptr() as usize;
                let end = s.buf.as_ptr() as usize + s.buf.len();
                assert!(end >= p + len.next_multiple_of(SHADOW_GRANULE));
            }
        }
        assert!(shadow_alloc_len(usize::MAX - 10).is_none());
    }

    #[test]
    fn imported_memory_is_the_applications_until_it_is_freed() {
        let mut app = vec![0u8; 8192];
        app[5] = 9;
        let m = DeviceMemory::import_host(8192, 1, app.as_mut_ptr()).unwrap();
        // The application's bytes are the contents, they are always looked at for changes, and what the GPU wrote goes there.
        assert_eq!(m.with_shadow(4, 3, |b| b.to_vec()), Some(vec![0, 9, 0]));
        assert!(m.needs_sync());
        m.sync_done();
        assert!(m.needs_sync());
        m.write_shadow(100, &[7, 7]);
        assert_eq!(&app[100..102], &[7, 7]);
        app[200] = 3;
        assert_eq!(m.with_shadow(200, 1, |b| b[0]), Some(3));
        // Freed: the buffers still bound keep what was there, and the application's memory is no longer touched.
        m.detach_host();
        drop(app);
        assert_eq!(m.with_shadow(100, 2, |b| b.to_vec()), Some(vec![7, 7]));
        assert_eq!(m.with_shadow(200, 1, |b| b[0]), Some(3));
        m.write_shadow(300, &[1]);
        assert_eq!(m.with_shadow(300, 1, |b| b[0]), Some(1));
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    fn a_memory_is_mapped_at_the_address_the_application_reserved() {
        let m = DeviceMemory::new(6000, 1);
        let addr = placed::reserve_any(6000);
        // Only the whole allocation, at an aligned address, of a host visible memory.
        assert!(m.map_placed(addr, 4096, VK_WHOLE_SIZE).is_err());
        assert!(m.map_placed(addr, 0, 4096).is_err());
        assert!(m.map_placed(unsafe { addr.add(64) }, 0, VK_WHOLE_SIZE).is_err());
        assert!(DeviceMemory::new(6000, 0).map_placed(addr, 0, VK_WHOLE_SIZE).is_err());
        m.write_shadow(10, &[5]);
        let p = m.map_placed(addr, 0, VK_WHOLE_SIZE).unwrap();
        assert_eq!(p, addr);
        assert!(m.is_mapped() && m.needs_sync());
        // What the memory held is there, the application's writes are the contents, and what the GPU wrote is seen by the application.
        // SAFETY: the pages of the mapping are readable and writable for 6000 bytes.
        unsafe {
            assert_eq!(*p.add(10), 5);
            *p.add(20) = 7;
        }
        assert_eq!(m.with_shadow(20, 1, |b| b[0]), Some(7));
        m.write_shadow(30, &[9]);
        // SAFETY: as above.
        assert_eq!(unsafe { *p.add(30) }, 9);
        // A second mapping of a mapped memory fails; the end of the mapping keeps the contents and reserves the range again.
        assert!(m.map(0, VK_WHOLE_SIZE).is_err());
        m.unmap_reserving(true);
        assert!(!m.is_mapped());
        assert_eq!(m.with_shadow(10, 21, |b| (b[0], b[10], b[20])), Some((5, 7, 9)));
        // The reserved range takes the memory again; an unmapped one is the application's to map again.
        let p = m.map_placed(addr, 0, VK_WHOLE_SIZE).unwrap();
        // SAFETY: as above.
        assert_eq!(unsafe { *p.add(20) }, 7);
        m.unmap_reserving(false);
        assert!(!m.is_mapped());
    }

    #[test]
    fn the_quick_hash_tells_every_change_of_a_block_and_the_order_of_its_pieces() {
        // (A generator of bytes that does not depend on the hash.)
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for len in [0usize, 1, 7, 8, 100, 127, 128, 129, 255, 4096, 4096 + 33] {
            let base: Vec<u8> = (0..len).map(|_| next() as u8).collect();
            let h = hash_block_fast(&base);
            assert_eq!(h, hash_block_fast(&base.clone()));
            for i in (0..len).step_by(if len > 300 { 7 } else { 1 }) {
                for bit in [0u8, 3, 7] {
                    let mut b = base.clone();
                    b[i] ^= 1 << bit;
                    assert_ne!(hash_block_fast(&b), h, "length {len}, byte {i}, bit {bit}");
                }
            }
        }
        // Two pieces that swap places, the same pieces in another place, and zeros that are more or fewer.
        let base: Vec<u8> = (0..4096).map(|_| next() as u8).collect();
        let h = hash_block_fast(&base);
        for (a, c) in [(0usize, 128usize), (0, 32), (128, 4096 - 128), (64, 192), (1000, 2000)] {
            let mut b = base.clone();
            let (x, y) = (b[a..a + 64].to_vec(), b[c..c + 64].to_vec());
            if x != y {
                b[a..a + 64].copy_from_slice(&y);
                b[c..c + 64].copy_from_slice(&x);
                assert_ne!(hash_block_fast(&b), h, "pieces {a} and {c}");
            }
        }
        assert_ne!(hash_block_fast(&[0u8; 4096]), hash_block_fast(&[0u8; 4032]));
        let mut once = vec![0u8; 4096];
        let z = hash_block_fast(&once);
        once[2048] = 1;
        assert_ne!(hash_block_fast(&once), z);
    }

    #[test]
    fn refreshing_some_blocks_leaves_the_changes_of_the_others_to_be_found() {
        let mut data = vec![0u8; BLOCK * 5 + 100];
        let mut hashes = Vec::new();
        assert!(diff_blocks(&data, &mut hashes).is_empty());
        // The application changed blocks 1 and 4, the GPU wrote blocks 3 and 4 (and the short block at the end).
        data[BLOCK + 3] = 1;
        data[BLOCK * 3 + 7] = 2;
        data[BLOCK * 4 + 9] = 3;
        data[BLOCK * 5 + 99] = 4;
        refresh_blocks(&data[BLOCK * 3..BLOCK * 5], 3, data.len(), &mut hashes);
        refresh_blocks(&data[BLOCK * 5..], 5, data.len(), &mut hashes);
        assert_eq!(diff_blocks(&data, &mut hashes), vec![(BLOCK, BLOCK)]);
        assert!(diff_blocks(&data, &mut hashes).is_empty());
        // (Hashes that did not exist yet are those of zeros.)
        let mut fresh = Vec::new();
        refresh_blocks(&data[BLOCK * 2..BLOCK * 3], 2, data.len(), &mut fresh);
        assert_eq!(diff_blocks(&data, &mut fresh), vec![(BLOCK, BLOCK), (BLOCK * 3, BLOCK * 2 + 100)]);
    }

    #[test]
    fn zeros_upload_nothing_and_changes_are_found_once() {
        let mut data = vec![0u8; BLOCK * 4 + 100];
        let mut hashes = Vec::new();
        assert!(diff_blocks(&data, &mut hashes).is_empty());
        data[BLOCK * 2 + 5] = 1;
        assert_eq!(diff_blocks(&data, &mut hashes), vec![(BLOCK * 2, BLOCK)]);
        assert!(diff_blocks(&data, &mut hashes).is_empty());
    }

    #[test]
    fn adjacent_blocks_merge_and_the_tail_is_short() {
        let mut data = vec![0u8; BLOCK * 3 + 100];
        let mut hashes = Vec::new();
        diff_blocks(&data, &mut hashes);
        data[5] = 1;
        data[BLOCK] = 2;
        data[BLOCK * 3 + 99] = 3;
        // blocks 0 and 1 merge; block 2 is untouched; the short tail block stands apart
        assert_eq!(diff_blocks(&data, &mut hashes), vec![(0, BLOCK * 2), (BLOCK * 3, 100)]);
        // a changed block next to the tail merges with it
        data[BLOCK * 2] = 4;
        assert_eq!(diff_blocks(&data, &mut hashes), vec![(BLOCK * 2, BLOCK)]);
    }

    #[test]
    fn writes_before_the_first_diff_are_uploaded() {
        let mut data = vec![0u8; BLOCK * 2];
        data[0] = 9;
        let mut hashes = Vec::new();
        assert_eq!(diff_blocks(&data, &mut hashes), vec![(0, BLOCK)]);
    }

    #[test]
    fn hash_sees_every_byte() {
        let base = vec![0u8; 100];
        let h = hash_block(&base);
        for i in 0..100 {
            let mut b = base.clone();
            b[i] = 1;
            assert_ne!(hash_block(&b), h, "byte {i}");
        }
        assert_ne!(hash_block(&base[..99]), h);
    }

    #[test]
    fn a_memory_the_host_cannot_hold_is_not_mapped() {
        // (A memory object is a record: its shadow is made when it is mapped, so one of any size can be made here.)
        let m = DeviceMemory::new(crate::host_budget::capacity().saturating_add(4096), 1);
        assert_eq!(m.map(0, VK_WHOLE_SIZE).unwrap_err(), VK_ERROR_OUT_OF_HOST_MEMORY);
        assert_eq!(m.map(0, 4096).unwrap_err(), VK_ERROR_OUT_OF_HOST_MEMORY);
        assert!(!m.is_mapped() && !m.needs_sync());
        // What the GPU wrote has nowhere to go (the memory has no contents to read, as before), and the call is harmless.
        m.write_shadow(0, &[1, 2, 3, 4]);
        assert!(m.with_shadow(0, 4, |b| b.to_vec()).is_none());
        // Such a shadow is refused with nothing allocated, a small one is made like `Shadow::new`'s.
        assert!(Shadow::try_new(usize::MAX).is_none());
        assert!(Shadow::try_new(crate::host_budget::capacity() as usize).is_none());
        let mut s = Shadow::try_new(10_000).unwrap();
        assert_eq!(s.bytes().len(), 10_000);
        assert_eq!(s.as_mut_ptr() as usize % 64, 0);
        assert!(s.bytes().iter().all(|&b| b == 0));
        // A memory the host can hold is mapped as ever.
        let small = DeviceMemory::new(8192, 2);
        assert!(small.map(0, VK_WHOLE_SIZE).is_ok());
    }

    #[test]
    fn map_rules() {
        let dev = DeviceMemory::new(8192, 0);
        assert_eq!(dev.map(0, VK_WHOLE_SIZE).unwrap_err(), VK_ERROR_MEMORY_MAP_FAILED);
        let m = DeviceMemory::new(8192, 1);
        assert!(!m.needs_sync());
        let p = m.map(16, 100).unwrap();
        assert_eq!(p as usize % 16, 0);
        assert_eq!(m.map(0, 10).unwrap_err(), VK_ERROR_MEMORY_MAP_FAILED);
        assert!(m.needs_sync() && m.is_mapped());
        // SAFETY: 100 mapped bytes.
        unsafe { *p = 42 };
        assert_eq!(m.with_shadow(16, 1, |b| b[0]), Some(42));
        m.unmap();
        assert!(m.needs_sync());
        m.sync_done();
        assert!(!m.needs_sync());
        assert!(m.map(8192, 1).is_err());
        assert_eq!(m.with_shadow(8190, 4, |b| b.to_vec()), Some(vec![0, 0, 0, 0]));
        m.write_shadow(8190, &[1, 2, 3, 4]);
        assert_eq!(m.with_shadow(8190, 2, |b| b.to_vec()), Some(vec![1, 2]));
    }
}
