//! Device addresses (`VK_KHR_buffer_device_address`, Vulkan 1.2 `bufferDeviceAddress`): the host-side bookkeeping.
//!
//! A device has one virtual address space. `address = BDA_BASE + arena offset`, and the arena is one range of at most
//! `BDA_ARENA_LIMIT` bytes whose offsets fit in 32 bits (shaders reach the memory with a 32-bit offset into one
//! GPU buffer, the "arena"). The first `BDA_GRANULE` bytes are never handed out: offset 0 is the null pointer.
//!
//! A range is reserved per `VkDeviceMemory` allocated with the device address flag; a buffer's address is the memory's
//! address plus its bind offset. This module knows the ranges and which memory owns each; mapping addresses back to
//! buffers is [`Device::resolve_address`]. Nothing here touches the GPU.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use vk_types::*;

use crate::device::Device;
use crate::memory::DeviceMemory;
use crate::resource::Buffer;
use crate::util::{align_up, lock};

/// The address of arena offset 0 (the null page).
pub const BDA_BASE: u64 = 0x1_0000_0000;

/// Size of the arena: the offsets handed out are below this, so that an offset fits the 32-bit word shaders use (the device's
/// limits lower it, [`AddressSpace::set_limit`]: what the arena's windows reach). An address is reserved for every memory allocated
/// with the device address flag, whether or not a shader ever uses it (NVRHI, for one, allocates all its buffers so), so the space
/// is as large as the shaders can address rather than a fixed gigabyte: an application's buffers adding up to more than that ran
/// out of addresses with memory to spare.
pub const BDA_ARENA_LIMIT: u64 = (1 << 32) - BDA_GRANULE;

/// The alignment and rounding of every range, and the size of the reserved null page at the start of the arena.
pub const BDA_GRANULE: u64 = 256;

/// The bytes a range of `size` bytes takes from the arena (never 0: an empty range still has an address).
fn reserved_len(size: u64) -> u64 {
    align_up(size.max(1), BDA_GRANULE)
}

/// Whether `[address, address + len)` lies inside `[start, start + size)`. An empty range is checked as one byte, so
/// the address one past the end is not inside.
pub fn range_covers(start: u64, size: u64, address: u64, len: u64) -> bool {
    address >= start && address.checked_add(len.max(1)).is_some_and(|end| end <= start.saturating_add(size))
}

/// The address range of one device memory object.
#[derive(Clone)]
pub struct Region {
    /// The device address of the first byte (a multiple of `BDA_GRANULE`, `BDA_BASE + arena offset`).
    pub base: u64,
    /// The size of the memory in bytes (the arena keeps `size` rounded up to `BDA_GRANULE`; the padding has no
    /// owner, [`AddressSpace::lookup`] does not find it).
    pub size: u64,
    /// The memory the range belongs to. Weak: the address space must not keep a memory alive (it is freed with it).
    /// Dangling for a range reserved without [`AddressSpace::attach`].
    pub memory: Weak<DeviceMemory>,
}

impl Region {
    /// The arena offset of the first byte (below `BDA_ARENA_LIMIT`).
    pub fn offset(&self) -> u32 {
        (self.base - BDA_BASE) as u32
    }

    /// Whether the region holds all of `[address, address + len)`.
    pub fn contains(&self, address: u64, len: u64) -> bool {
        range_covers(self.base, self.size, address, len)
    }
}

struct Inner {
    /// The live ranges by base address; they never overlap.
    regions: BTreeMap<u64, Region>,
    /// The end (an arena offset) of the highest range ever handed out.
    high_water: u64,
    /// The bytes shaders of this device reach: past them there is no address to hand out.
    limit: u64,
}

impl Inner {
    /// Whether the exact range `[address, address + len)` may be handed out.
    fn is_free(&self, address: u64, len: u64) -> bool {
        let limit = BDA_BASE + self.limit;
        if address % BDA_GRANULE != 0 || address < BDA_BASE + BDA_GRANULE || address.checked_add(len).is_none_or(|end| end > limit) {
            return false;
        }
        let below_ends_before = self.regions.range(..=address).next_back().is_none_or(|(_, r)| r.base + reserved_len(r.size) <= address);
        let above_starts_after = self.regions.range(address..).next().is_none_or(|(&base, _)| base >= address + len);
        below_ends_before && above_starts_after
    }

    /// The lowest address where `len` bytes fit between the live ranges.
    fn first_fit(&self, len: u64) -> Option<u64> {
        let mut cursor = BDA_BASE + BDA_GRANULE;
        for r in self.regions.values() {
            if r.base - cursor >= len {
                return Some(cursor);
            }
            cursor = r.base + reserved_len(r.size);
        }
        (cursor + len <= BDA_BASE + self.limit).then_some(cursor)
    }
}

/// The address space of a device: which ranges are reserved, and for which memory.
pub struct AddressSpace {
    inner: Mutex<Inner>,
    /// Counts the allocations and frees; whoever mirrors the ranges (the GPU side) compares it to know that
    /// the mirror is out of date. Bumped under the lock, so a reader that saw it change finds the new state.
    generation: AtomicU64,
}

impl Default for AddressSpace {
    fn default() -> Self {
        AddressSpace::new()
    }
}

impl AddressSpace {
    pub fn new() -> AddressSpace {
        AddressSpace { inner: Mutex::new(Inner { regions: BTreeMap::new(), high_water: BDA_GRANULE, limit: BDA_ARENA_LIMIT }), generation: AtomicU64::new(0) }
    }

    /// Reserves `size` bytes (rounded up to `BDA_GRANULE`) and returns the address of the range.
    ///
    /// Without `requested` the range is the first gap that fits (`VK_ERROR_OUT_OF_DEVICE_MEMORY` when the arena has
    /// none). With `requested` (a capture/replay address) the range must be exactly that one: it succeeds only when
    /// the range is free, aligned and inside the arena, else `VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS`.
    pub fn alloc(&self, size: u64, requested: Option<u64>) -> Result<u64, VkResult> {
        let fail = if requested.is_some() { VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS } else { VK_ERROR_OUT_OF_DEVICE_MEMORY };
        // Checked first so that rounding up cannot overflow.
        if size > BDA_ARENA_LIMIT {
            return Err(fail);
        }
        let len = reserved_len(size);
        let mut s = lock(&self.inner);
        if size > s.limit {
            return Err(fail);
        }
        let base = match requested {
            Some(address) if s.is_free(address, len) => address,
            Some(_) => return Err(fail),
            None => s.first_fit(len).ok_or(fail)?,
        };
        s.regions.insert(base, Region { base, size, memory: Weak::new() });
        s.high_water = s.high_water.max(base - BDA_BASE + len);
        self.generation.fetch_add(1, Ordering::SeqCst);
        Ok(base)
    }

    /// What stands in the way of `[address, address + len)`, for the diagnostics of a refused capture address: each live range that
    /// overlaps it, with the state of its memory object.
    pub fn describe_holders(&self, address: u64, len: u64) -> String {
        let s = lock(&self.inner);
        let len = reserved_len(len);
        let mut out = String::new();
        for r in s.regions.values().filter(|r| r.base < address + len && address < r.base + reserved_len(r.size)) {
            let memory = r.memory.upgrade();
            out += &format!(
                " [range {:#x}+{:#x}: memory {}, {} strong, buffers {:?}]",
                r.base,
                r.size,
                if memory.is_some() { "alive" } else { "gone" },
                r.memory.strong_count(),
                memory.map(|m| m.buffers().iter().map(|b| (b.size, b.usage)).collect::<Vec<_>>()).unwrap_or_default()
            );
        }
        if out.is_empty() {
            out = " [no range overlaps it: not aligned, or outside the arena]".to_string();
        }
        out
    }

    /// Records the memory object that owns the range at `base` (made after the range, which the memory needs for its
    /// own construction). Not a change of the address space: the generation stays.
    pub fn attach(&self, base: u64, memory: Weak<DeviceMemory>) {
        if let Some(r) = lock(&self.inner).regions.get_mut(&base) {
            r.memory = memory;
        }
    }

    /// Gives back the range that starts at `address`. False when no range starts there.
    pub fn free(&self, address: u64) -> bool {
        let mut s = lock(&self.inner);
        let removed = s.regions.remove(&address).is_some();
        if removed {
            self.generation.fetch_add(1, Ordering::SeqCst);
        }
        removed
    }

    /// The range that holds `address` (any byte of the memory, not only its first), or None for the null page, the
    /// padding after a memory, a free gap and everything outside the arena.
    pub fn lookup(&self, address: u64) -> Option<Region> {
        let s = lock(&self.inner);
        let (_, r) = s.regions.range(..=address).next_back()?;
        r.contains(address, 1).then(|| r.clone())
    }

    /// The live ranges in address order.
    pub fn regions(&self) -> Vec<Region> {
        lock(&self.inner).regions.values().cloned().collect()
    }

    /// How many bytes of arena are needed to hold every range handed out so far: the end of the highest one (an
    /// arena offset), rounded up to `BDA_GRANULE`. Never shrinks when ranges are freed, and is `BDA_GRANULE` (the null
    /// page) while nothing was handed out. The GPU arena is sized from it.
    /// Keeps the addresses in the `bytes` the shaders of the device reach.
    pub fn set_limit(&self, bytes: u64) {
        lock(&self.inner).limit = bytes.clamp(BDA_GRANULE, BDA_ARENA_LIMIT);
    }

    pub fn high_water(&self) -> u64 {
        lock(&self.inner).high_water
    }

    /// A number that changes whenever a range is handed out or given back.
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::SeqCst)
    }
}

/// `vkBindBufferMemory` of a buffer: binds it and, when the memory has a device address, lists the buffer under the
/// memory so that [`Device::resolve_address`] finds it (host-visible memory lists its buffers already, in `Buffer::bind`).
pub fn bind_buffer(buffer: &Arc<Buffer>, memory: Arc<DeviceMemory>, offset: u64) -> VkResult {
    let r = buffer.bind(memory.clone(), offset);
    if r == VK_SUCCESS && memory.address.is_some() && !memory.is_host_visible() {
        memory.add_buffer(buffer);
    }
    r
}

impl Device {
    /// The buffer that holds all of `[address, address + len)`, and the offset of `address` in it. The buffer must
    /// have been created with `VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT` and be bound to a memory with an address
    /// range that covers the bytes; its own range is `[memory address + bind offset, + size)`. None when the bytes
    /// are outside every such buffer or straddle two. Of buffers that alias the bytes the first bound one is found.
    pub fn resolve_address(&self, address: u64, len: u64) -> Option<(Arc<Buffer>, u64)> {
        let region = self.addresses.lookup(address)?;
        if !region.contains(address, len) {
            return None;
        }
        let memory = region.memory.upgrade()?;
        for buffer in memory.buffers() {
            if buffer.usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT == 0 {
                continue;
            }
            let Some(start) = buffer.device_address() else { continue };
            if range_covers(start, buffer.size, address, len) {
                return Some((buffer, address - start));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::test_device;

    const FIRST: u64 = BDA_BASE + BDA_GRANULE;
    const END: u64 = BDA_BASE + BDA_ARENA_LIMIT;

    #[test]
    fn the_first_range_follows_the_null_page() {
        let a = AddressSpace::new();
        assert_eq!(a.alloc(1000, None), Ok(FIRST));
        // 1000 bytes take 1024: the next range starts there, aligned
        assert_eq!(a.alloc(1, None), Ok(FIRST + 1024));
        assert_eq!(a.alloc(256, None), Ok(FIRST + 1024 + 256));
        // an empty memory still gets its own address
        assert_eq!(a.alloc(0, None), Ok(FIRST + 1024 + 512));
        assert_eq!(a.alloc(0, None), Ok(FIRST + 1024 + 768));
        for r in a.regions() {
            assert_eq!(r.base % BDA_GRANULE, 0);
            assert!(r.base >= FIRST);
        }
    }

    #[test]
    fn the_null_page_is_never_found_or_given_out() {
        let a = AddressSpace::new();
        let first = a.alloc(BDA_ARENA_LIMIT - BDA_GRANULE, None).unwrap();
        assert_eq!(first, FIRST);
        for off in [0, 1, 255] {
            assert!(a.lookup(BDA_BASE + off).is_none());
        }
        assert!(a.lookup(0).is_none());
        // the page cannot be asked for, neither whole nor in part
        let b = AddressSpace::new();
        for address in [BDA_BASE, BDA_BASE + 128, BDA_BASE + 255] {
            assert_eq!(b.alloc(256, Some(address)), Err(VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS), "{address:#x}");
        }
        assert_eq!(b.alloc(256, Some(FIRST)), Ok(FIRST));
    }

    #[test]
    fn freed_ranges_are_reused_first_fit() {
        let a = AddressSpace::new();
        let r: Vec<u64> = (0..5).map(|_| a.alloc(1024, None).unwrap()).collect();
        assert_eq!(r[1] - r[0], 1024);
        assert!(a.free(r[1]));
        assert!(a.free(r[3]));
        // a hole of 1024 at r[1] and one at r[3]: a smaller request takes the first hole, even if it leaves a gap
        assert_eq!(a.alloc(300, None), Ok(r[1]));
        // 300 bytes took 512 of the hole: the other 512 take an exact fit
        assert_eq!(a.alloc(512, None), Ok(r[1] + 512));
        // a range too big for either hole goes after the last live range
        assert_eq!(a.alloc(2048, None), Ok(r[4] + 1024));
        // the second hole is still there
        assert_eq!(a.alloc(1024, None), Ok(r[3]));
    }

    #[test]
    fn neighbouring_holes_join() {
        let a = AddressSpace::new();
        let r: Vec<u64> = (0..4).map(|_| a.alloc(1024, None).unwrap()).collect();
        a.free(r[1]);
        a.free(r[2]);
        // two freed neighbours make one gap of 2048
        assert_eq!(a.alloc(2048, None), Ok(r[1]));
        // everything freed: the arena starts over at the first address
        for x in a.regions() {
            a.free(x.base);
        }
        assert!(a.regions().is_empty());
        assert_eq!(a.alloc(10, None), Ok(FIRST));
    }

    #[test]
    fn free_only_takes_the_start_of_a_live_range() {
        let a = AddressSpace::new();
        let x = a.alloc(1024, None).unwrap();
        assert!(!a.free(x + 256));
        assert!(!a.free(x - 256));
        assert!(!a.free(0));
        assert!(a.free(x));
        assert!(!a.free(x));
    }

    #[test]
    fn a_requested_range_is_taken_only_when_exactly_free() {
        let a = AddressSpace::new();
        let want = FIRST + 4096;
        assert_eq!(a.alloc(1000, Some(want)), Ok(want));
        // the same range, or any overlap, is refused
        for (address, size) in [(want, 1000), (want, 1), (want + 512, 256), (want + 768, 256), (want - 256, 512), (want - 512, 1024), (want - 1024, 2048)] {
            assert_eq!(a.alloc(size, Some(address)), Err(VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS), "{address:#x}+{size}");
        }
        // touching it is fine, on either side (1000 bytes take 1024)
        assert_eq!(a.alloc(256, Some(want - 256)), Ok(want - 256));
        assert_eq!(a.alloc(256, Some(want + 1024)), Ok(want + 1024));
        // the first fit goes around the reserved ranges
        assert_eq!(a.alloc(4096 - 256, None), Ok(FIRST));
        assert_eq!(a.alloc(256, None), Ok(want + 1024 + 256));
        // after the range is freed, the capture address works again
        assert!(a.free(want));
        assert_eq!(a.alloc(1000, Some(want)), Ok(want));
    }

    #[test]
    fn a_requested_range_must_be_aligned_and_inside_the_arena() {
        let a = AddressSpace::new();
        let bad = [
            FIRST + 1,
            FIRST + 255,
            BDA_BASE - 256,
            0,
            u64::MAX,
            u64::MAX - 255,
            // the last 256 bytes of the arena hold at most 256 bytes
            END,
            END + 256,
        ];
        for address in bad {
            assert_eq!(a.alloc(256, Some(address)), Err(VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS), "{address:#x}");
        }
        assert_eq!(a.alloc(257, Some(END - 256)), Err(VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS));
        assert_eq!(a.alloc(BDA_ARENA_LIMIT + 1, Some(FIRST)), Err(VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS));
        assert_eq!(a.alloc(256, Some(END - 256)), Ok(END - 256));
        assert_eq!(a.generation(), 1, "refusals change nothing");
        assert_eq!(a.regions().len(), 1);
    }

    #[test]
    fn the_arena_is_limited() {
        let a = AddressSpace::new();
        let room = BDA_ARENA_LIMIT - BDA_GRANULE;
        // one byte more than the arena minus the null page does not fit, nor does anything bigger than the arena
        assert_eq!(a.alloc(room + 1, None), Err(VK_ERROR_OUT_OF_DEVICE_MEMORY));
        assert_eq!(a.alloc(BDA_ARENA_LIMIT, None), Err(VK_ERROR_OUT_OF_DEVICE_MEMORY));
        assert_eq!(a.alloc(u64::MAX, None), Err(VK_ERROR_OUT_OF_DEVICE_MEMORY));
        assert_eq!(a.generation(), 0);
        // everything but a gap fits
        let big = a.alloc(room - 4096, None).unwrap();
        assert_eq!(big, FIRST);
        assert_eq!(a.high_water(), BDA_ARENA_LIMIT - 4096);
        assert_eq!(a.alloc(4097, None), Err(VK_ERROR_OUT_OF_DEVICE_MEMORY));
        assert_eq!(a.alloc(4096, None), Ok(END - 4096));
        assert_eq!(a.high_water(), BDA_ARENA_LIMIT);
        assert_eq!(a.alloc(1, None), Err(VK_ERROR_OUT_OF_DEVICE_MEMORY));
        // freeing makes room again
        assert!(a.free(big));
        assert_eq!(a.alloc(1 << 20, None), Ok(FIRST));
        // every offset handed out fits 32 bits
        assert!(a.regions().iter().all(|r| u64::from(r.offset()) + reserved_len(r.size) <= BDA_ARENA_LIMIT));
    }

    #[test]
    fn lookup_finds_interior_addresses() {
        let a = AddressSpace::new();
        let x = a.alloc(1000, None).unwrap();
        let y = a.alloc(4096, None).unwrap();
        assert_eq!((x, y), (FIRST, FIRST + 1024));
        for address in [x, x + 1, x + 511, x + 999] {
            let r = a.lookup(address).unwrap();
            assert_eq!((r.base, r.size), (x, 1000), "{address:#x}");
        }
        // the padding after the 1000 bytes belongs to nobody
        for address in [x + 1000, x + 1023] {
            assert!(a.lookup(address).is_none(), "{address:#x}");
        }
        for address in [y, y + 2048, y + 4095] {
            assert_eq!(a.lookup(address).unwrap().base, y);
        }
        // past the end, below the first range, and the null page
        for address in [y + 4096, y + 5000, END - 1, END, u64::MAX, FIRST - 1, BDA_BASE, 0] {
            assert!(a.lookup(address).is_none(), "{address:#x}");
        }
        // a freed range is gone, its neighbour is not
        a.free(x);
        assert!(a.lookup(x + 10).is_none());
        assert!(a.lookup(y + 10).is_some());
    }

    #[test]
    fn regions_know_their_offset_and_what_they_contain() {
        let a = AddressSpace::new();
        a.alloc(256, None).unwrap();
        let r = a.lookup(a.alloc(1000, None).unwrap()).unwrap();
        assert_eq!(r.offset(), 512);
        assert!(r.contains(r.base, 1000) && r.contains(r.base + 999, 1) && r.contains(r.base + 10, 0));
        assert!(!r.contains(r.base, 1001) && !r.contains(r.base + 1000, 1) && !r.contains(r.base + 1000, 0));
        assert!(!r.contains(r.base - 1, 2) && !r.contains(r.base, u64::MAX) && !r.contains(u64::MAX, 2));
    }

    #[test]
    fn the_generation_counts_changes_only() {
        let a = AddressSpace::new();
        assert_eq!(a.generation(), 0);
        let x = a.alloc(10, None).unwrap();
        assert_eq!(a.generation(), 1);
        assert_eq!(a.alloc(BDA_ARENA_LIMIT * 2, None), Err(VK_ERROR_OUT_OF_DEVICE_MEMORY));
        assert!(!a.free(x + 1));
        a.attach(x, Weak::new());
        let _ = a.lookup(x);
        assert_eq!(a.generation(), 1);
        a.alloc(10, Some(x + 4096)).unwrap();
        assert_eq!(a.generation(), 2);
        a.free(x);
        assert_eq!(a.generation(), 3);
        assert!(!a.free(x));
        assert_eq!(a.generation(), 3);
    }

    #[test]
    fn the_high_water_only_grows() {
        let a = AddressSpace::new();
        // the null page is part of the arena
        assert_eq!(a.high_water(), 256);
        let x = a.alloc(1000, None).unwrap();
        assert_eq!(a.high_water(), 256 + 1024);
        let y = a.alloc(256, None).unwrap();
        assert_eq!(a.high_water(), 256 + 1024 + 256);
        // frees do not lower it, and a reused hole below it does not raise it
        a.free(y);
        a.free(x);
        assert_eq!(a.high_water(), 256 + 1024 + 256);
        a.alloc(512, None).unwrap();
        assert_eq!(a.high_water(), 256 + 1024 + 256);
        // an exact address higher up raises it
        a.alloc(300, Some(BDA_BASE + 8192)).unwrap();
        assert_eq!(a.high_water(), 8192 + 512);
    }

    #[test]
    fn attach_names_the_owner_of_a_range() {
        let a = AddressSpace::new();
        let x = a.alloc(4096, None).unwrap();
        assert!(a.lookup(x).unwrap().memory.upgrade().is_none());
        let m = DeviceMemory::new(4096, 0);
        a.attach(x, Arc::downgrade(&m));
        a.attach(x + 256, Weak::new());
        let owner = a.lookup(x + 100).unwrap().memory.upgrade().unwrap();
        assert!(Arc::ptr_eq(&owner, &m));
        // the address space does not keep the memory alive
        drop(owner);
        drop(m);
        assert!(a.lookup(x).unwrap().memory.upgrade().is_none());
    }

    // ---- memory objects and buffers on a device ----

    fn buffer(dev: &Arc<Device>, size: u64, usage: VkBufferUsageFlags) -> Arc<Buffer> {
        Buffer::new(dev, size, usage).unwrap()
    }

    const ADDR: VkBufferUsageFlags = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

    #[test]
    fn a_memory_owns_its_range_until_it_is_freed_or_dropped() {
        let dev = test_device();
        let m = DeviceMemory::with_address(10_000, 0, &dev.addresses, None).unwrap();
        let address = m.address.unwrap();
        assert_eq!(address, FIRST);
        assert!(Arc::ptr_eq(&dev.addresses.lookup(address + 9_999).unwrap().memory.upgrade().unwrap(), &m));
        let generation = dev.addresses.generation();
        drop(m);
        assert!(dev.addresses.lookup(address).is_none());
        assert_eq!(dev.addresses.generation(), generation + 1);
        // a memory without the flag has no range
        let plain = DeviceMemory::new(4096, 0);
        assert_eq!(plain.address, None);
        drop(plain);
        assert_eq!(dev.addresses.generation(), generation + 1);
    }

    #[test]
    fn releasing_the_address_twice_does_not_free_a_later_owner() {
        let dev = test_device();
        let a = DeviceMemory::with_address(4096, 0, &dev.addresses, None).unwrap();
        let address = a.address.unwrap();
        a.release_address();
        assert!(dev.addresses.lookup(address).is_none());
        // the range is handed out again while `a` (kept alive by a bound buffer, say) still exists
        let b = DeviceMemory::with_address(4096, 0, &dev.addresses, None).unwrap();
        assert_eq!(b.address, Some(address));
        a.release_address();
        drop(a);
        assert!(Arc::ptr_eq(&dev.addresses.lookup(address).unwrap().memory.upgrade().unwrap(), &b));
    }

    #[test]
    fn a_failed_allocation_makes_no_memory() {
        let dev = test_device();
        let x = DeviceMemory::with_address(4096, 0, &dev.addresses, None).unwrap();
        let taken = x.address.unwrap();
        assert_eq!(DeviceMemory::with_address(4096, 0, &dev.addresses, Some(taken)).err(), Some(VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS));
        assert_eq!(DeviceMemory::with_address(BDA_ARENA_LIMIT, 0, &dev.addresses, None).err(), Some(VK_ERROR_OUT_OF_DEVICE_MEMORY));
        assert_eq!(dev.addresses.regions().len(), 1);
        // replay at the address of a memory that is gone
        drop(x);
        let y = DeviceMemory::with_address(4096, 0, &dev.addresses, Some(taken)).unwrap();
        assert_eq!(y.address, Some(taken));
    }

    #[test]
    fn a_buffer_has_the_address_of_its_memory_plus_its_offset() {
        let dev = test_device();
        let with = DeviceMemory::with_address(1 << 16, 0, &dev.addresses, None).unwrap();
        let without = DeviceMemory::new(1 << 16, 0);
        let (a, b, c, d) = (buffer(&dev, 4096, ADDR), buffer(&dev, 4096, ADDR), buffer(&dev, 4096, ADDR), buffer(&dev, 4096, ADDR));
        assert_eq!(a.device_address(), None, "unbound");
        assert_eq!(bind_buffer(&a, with.clone(), 0), VK_SUCCESS);
        assert_eq!(bind_buffer(&b, with.clone(), 8192), VK_SUCCESS);
        assert_eq!(bind_buffer(&c, without.clone(), 0), VK_SUCCESS);
        assert_eq!(a.device_address(), Some(with.address.unwrap()));
        assert_eq!(b.device_address(), Some(with.address.unwrap() + 8192));
        assert_eq!(c.device_address(), None, "memory without an address");
        // host-visible memory takes the same path
        let host = DeviceMemory::with_address(1 << 16, 1, &dev.addresses, None).unwrap();
        assert_eq!(bind_buffer(&d, host.clone(), 256), VK_SUCCESS);
        assert_eq!(d.device_address(), Some(host.address.unwrap() + 256));
        assert_ne!(with.address, host.address);
        assert!(host.address.unwrap() >= with.address.unwrap() + (1 << 16));
    }

    #[test]
    fn resolving_finds_the_buffer_that_holds_all_the_bytes() {
        let dev = test_device();
        let mem = DeviceMemory::with_address(1 << 16, 0, &dev.addresses, None).unwrap();
        let base = mem.address.unwrap();
        let b1 = buffer(&dev, 4096, ADDR);
        let b2 = buffer(&dev, 1000, ADDR);
        let plain = buffer(&dev, 4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        let b4 = buffer(&dev, 2048, ADDR);
        for (b, off) in [(&b1, 0), (&b2, 4096), (&plain, 8192), (&b4, 12288)] {
            assert_eq!(bind_buffer(b, mem.clone(), off), VK_SUCCESS);
        }
        let same = |found: Option<(Arc<Buffer>, u64)>, want: &Arc<Buffer>, offset: u64| {
            let (b, o) = found.expect("found");
            assert!(Arc::ptr_eq(&b, want));
            assert_eq!(o, offset);
        };
        same(dev.resolve_address(base, 1), &b1, 0);
        same(dev.resolve_address(base, 4096), &b1, 0);
        same(dev.resolve_address(base + 4095, 1), &b1, 4095);
        same(dev.resolve_address(base + 100, 0), &b1, 100);
        same(dev.resolve_address(base + 4096 + 999, 1), &b2, 999);
        same(dev.resolve_address(base + 4096 + 8, 992), &b2, 8);
        same(dev.resolve_address(base + 12288 + 2047, 1), &b4, 2047);
        // one byte too many, or starting in the previous buffer
        assert!(dev.resolve_address(base, 4097).is_none());
        assert!(dev.resolve_address(base + 4090, 10).is_none());
        assert!(dev.resolve_address(base + 4096 + 8, 993).is_none());
        // the padding between buffers (a buffer of 1000 bytes in a slot of 4096), a buffer without the usage
        assert!(dev.resolve_address(base + 4096 + 1000, 1).is_none());
        assert!(dev.resolve_address(base + 8192, 4).is_none());
        // outside the memory, the null page, and nonsense
        assert!(dev.resolve_address(base + (1 << 16), 1).is_none());
        assert!(dev.resolve_address(base + 14336, 1).is_none());
        assert!(dev.resolve_address(BDA_BASE, 1).is_none());
        assert!(dev.resolve_address(0, 1).is_none());
        assert!(dev.resolve_address(base, u64::MAX).is_none());
        assert!(dev.resolve_address(u64::MAX, 8).is_none());
        // freed: nothing resolves, and a new memory at the same range is not confused with the old buffers
        mem.release_address();
        assert!(dev.resolve_address(base, 1).is_none());
        let next = DeviceMemory::with_address(1 << 16, 0, &dev.addresses, None).unwrap();
        assert_eq!(next.address, Some(base));
        assert!(dev.resolve_address(base, 1).is_none());
    }

    #[test]
    fn resolving_works_in_host_visible_memory_and_with_aliasing_buffers() {
        let dev = test_device();
        let mem = DeviceMemory::with_address(1 << 16, 2, &dev.addresses, None).unwrap();
        let base = mem.address.unwrap();
        // a covers [512, 1536) of the memory and b [1024, 2048): they overlap in [1024, 1536)
        let (a, b) = (buffer(&dev, 1024, ADDR), buffer(&dev, 1024, ADDR));
        assert_eq!(bind_buffer(&a, mem.clone(), 512), VK_SUCCESS);
        assert_eq!(bind_buffer(&b, mem.clone(), 1024), VK_SUCCESS);
        // host-visible memory lists a buffer once, whichever way it was bound
        assert_eq!(mem.buffers().len(), 2);
        let found = |address, len| dev.resolve_address(address, len).map(|(buf, off)| (Arc::ptr_eq(&buf, &a), Arc::ptr_eq(&buf, &b), off));
        // where both hold the bytes the first bound wins; where only one does, that one
        assert_eq!(found(base + 1100, 8), Some((true, false, 588)));
        assert_eq!(found(base + 1600, 8), Some((false, true, 576)));
        assert_eq!(found(base + 600, 8), Some((true, false, 88)));
        // bytes that stick out of a are found in b if it holds them all
        assert_eq!(found(base + 1530, 16), Some((false, true, 506)));
        assert_eq!(found(base + 500, 16), None);
        assert_eq!(found(base + 2040, 16), None);
    }

    #[test]
    fn the_range_check_does_not_overflow() {
        assert!(range_covers(100, 50, 100, 50));
        assert!(range_covers(100, 50, 149, 1));
        assert!(range_covers(100, 50, 120, 0));
        assert!(!range_covers(100, 50, 150, 0));
        assert!(!range_covers(100, 50, 99, 2));
        assert!(!range_covers(100, 50, 100, 51));
        assert!(!range_covers(u64::MAX - 10, 100, u64::MAX - 5, 20));
        assert!(!range_covers(100, u64::MAX, 100, u64::MAX));
        assert!(range_covers(100, u64::MAX, 100, 1 << 40));
    }
}
