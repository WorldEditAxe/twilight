//! What the memory extensions need beyond the allocations themselves: the bytes allocated from each heap
//! (`VK_EXT_memory_budget`) and the events of `VK_EXT_device_memory_report`.
//!
//! The usage is the emulator's own: the sizes of the `VkDeviceMemory` objects allocated and not freed, in every
//! device of the process (the budget extension asks how much the process uses of the heap). The budget is the whole
//! heap: nothing else is known to use the adapter's memory.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

use vk_types::*;

use crate::device::Device;
use crate::instance::PhysicalDevice;
use crate::memory::{DeviceMemory, MEMORY_TYPES};

/// The memory heaps (see [`PhysicalDevice::memory_properties`]).
const HEAPS: usize = 2;

/// Bytes in use per heap.
struct Usage([AtomicU64; HEAPS]);

impl Usage {
    const fn new() -> Usage {
        Usage([AtomicU64::new(0), AtomicU64::new(0)])
    }

    fn add(&self, heap: u32, size: u64) {
        self.0[heap as usize].fetch_add(size, Ordering::Relaxed);
    }

    /// (More freed than was allocated stops at zero.)
    fn sub(&self, heap: u32, size: u64) {
        let _ = self.0[heap as usize].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |u| Some(u.saturating_sub(size)));
    }

    fn get(&self, heap: usize) -> u64 {
        self.0.get(heap).map_or(0, |u| u.load(Ordering::Relaxed))
    }
}

static HEAP_USAGE: Usage = Usage::new();

/// The heap a memory type belongs to: the device-local ones (the plain, the protected, the device coherent and the lazily allocated) share heap 0.
pub fn heap_of_type(type_index: u32) -> u32 {
    let flags = MEMORY_TYPES.get(type_index as usize).copied().unwrap_or(0);
    if flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT != 0 {
        0
    } else {
        1
    }
}

/// An allocation of `size` bytes from memory type `type_index` succeeded.
pub fn allocated(type_index: u32, size: u64) {
    HEAP_USAGE.add(heap_of_type(type_index), size);
}

/// A memory object of `size` bytes from memory type `type_index` was freed.
pub fn freed(type_index: u32, size: u64) {
    HEAP_USAGE.sub(heap_of_type(type_index), size);
}

/// Bytes allocated from heap `heap` (0 for a heap that does not exist).
pub fn usage(heap: usize) -> u64 {
    HEAP_USAGE.get(heap)
}

/// Fills the `VkPhysicalDeviceMemoryBudgetPropertiesEXT` of a `vkGetPhysicalDeviceMemoryProperties2` chain.
///
/// # Safety
/// `chain` must be null or a valid output `pNext` chain.
pub unsafe fn fill_budget(pd: &PhysicalDevice, chain: *mut c_void) {
    // SAFETY: per the contract above.
    unsafe {
        let Some(b) = crate::util::find_mut::<VkPhysicalDeviceMemoryBudgetPropertiesEXT>(chain) else { return };
        let props = pd.memory_properties();
        b.heapBudget = [0; VK_MAX_MEMORY_HEAPS];
        b.heapUsage = [0; VK_MAX_MEMORY_HEAPS];
        for h in 0..props.memoryHeapCount as usize {
            let size = props.memoryHeaps[h].size;
            b.heapBudget[h] = size;
            b.heapUsage[h] = usage(h).min(size);
        }
    }
}

impl Device {
    /// Tells the device's memory report callback (if it asked for one) about `memory`.
    pub fn report_memory(&self, event: VkDeviceMemoryReportEventTypeEXT, memory: &DeviceMemory, handle: u64) {
        if let Some(sink) = &self.enabled.memory_report {
            sink.report(event, memory.id, memory.size, handle, heap_of_type(memory.type_index));
        }
    }

    /// Tells the callback that an allocation failed (no memory object exists: the id and the handle are 0).
    pub fn report_failed_allocation(&self, size: u64, type_index: u32) {
        if let Some(sink) = &self.enabled.memory_report {
            sink.report(VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_ALLOCATION_FAILED_EXT, 0, size, 0, heap_of_type(type_index));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heaps_follow_the_memory_properties() {
        let (dev, _null) = crate::testutil::test_device_null();
        let props = dev.physical.memory_properties();
        for i in 0..props.memoryTypeCount {
            assert_eq!(props.memoryTypes[i as usize].heapIndex, heap_of_type(i));
        }
    }

    #[test]
    fn the_budget_is_the_heap() {
        let (dev, _null) = crate::testutil::test_device_null();
        let mut b: VkPhysicalDeviceMemoryBudgetPropertiesEXT = unsafe { std::mem::zeroed() };
        b.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        // SAFETY: a valid output structure.
        unsafe { fill_budget(&dev.physical, &mut b as *mut _ as *mut c_void) };
        let props = dev.physical.memory_properties();
        for h in 0..props.memoryHeapCount as usize {
            assert_eq!(b.heapBudget[h], props.memoryHeaps[h].size);
            assert!(b.heapUsage[h] <= b.heapBudget[h]);
        }
        assert_eq!((b.heapBudget[props.memoryHeapCount as usize], b.heapUsage[props.memoryHeapCount as usize]), (0, 0));
    }

    #[test]
    fn the_usage_follows_allocations_and_frees() {
        let u = Usage::new();
        u.add(1, 1 << 20);
        u.add(1, 5);
        u.add(0, 7);
        assert_eq!((u.get(0), u.get(1), u.get(2)), (7, (1 << 20) + 5, 0));
        u.sub(1, 1 << 20);
        assert_eq!(u.get(1), 5);
        // more freed than allocated stops at zero
        u.sub(0, u64::MAX);
        assert_eq!(u.get(0), 0);
    }
}
