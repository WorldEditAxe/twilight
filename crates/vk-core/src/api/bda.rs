//! Device addresses (`VK_KHR_buffer_device_address`, core in Vulkan 1.2): the queries. The allocation side is in
//! `vkAllocateMemory`, the bookkeeping in [`crate::bda`]. The `KHR` and `EXT` names are shims of the same commands.

use vk_types::*;

use crate::memory::DeviceMemory;
use crate::resource::Buffer;

/// The address of the buffer's memory plus its bind offset; 0 when the buffer is not bound to memory that has an
/// address (the null pointer, which no range ever has).
pub unsafe extern "system" fn vkGetBufferDeviceAddress(device: VkDevice, pInfo: *const VkBufferDeviceAddressInfo) -> VkDeviceAddress {
    // SAFETY: valid handle and info.
    unsafe { Buffer::from_vk((*pInfo).buffer) }.device_address().unwrap_or(0)
}

/// The capture address of a buffer is its device address: a replay allocates the memory at the captured address and
/// binds the buffer at the same offset, which gives it the same address again.
pub unsafe extern "system" fn vkGetBufferOpaqueCaptureAddress(device: VkDevice, pInfo: *const VkBufferDeviceAddressInfo) -> u64 {
    // SAFETY: valid handle and info.
    unsafe { vkGetBufferDeviceAddress(device, pInfo) }
}

/// The capture address of a memory is its first address (0 for memory allocated without the device address flag).
pub unsafe extern "system" fn vkGetDeviceMemoryOpaqueCaptureAddress(device: VkDevice, pInfo: *const VkDeviceMemoryOpaqueCaptureAddressInfo) -> u64 {
    // SAFETY: valid handle and info.
    unsafe { DeviceMemory::from_vk((*pInfo).memory) }.address.unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use std::ffi::c_void;
    use std::ptr::null;
    use std::sync::Arc;

    use super::*;
    use crate::api::{vkAllocateMemory, vkBindBufferMemory, vkBindBufferMemory2, vkFreeMemory};
    use crate::bda::{BDA_ARENA_LIMIT, BDA_BASE, BDA_GRANULE};
    use crate::device::Device;
    use crate::handle::Dispatchable;
    use crate::testutil::test_device;

    /// A device handle over a null adapter, released with the value.
    struct Handle(VkDevice, Arc<Device>);

    impl Handle {
        fn new() -> Handle {
            let dev = test_device();
            Handle(VkDevice(Dispatchable::<Arc<Device>>::alloc(dev.clone())), dev)
        }
    }

    impl Drop for Handle {
        fn drop(&mut self) {
            // SAFETY: made by `Handle::new`, not used afterwards.
            unsafe { Dispatchable::<Arc<Device>>::free(self.0 .0) }
        }
    }

    /// `vkAllocateMemory` with the given allocate flags (None: no flags structure) and capture address (None: none).
    fn allocate(h: &Handle, size: u64, flags: Option<VkMemoryAllocateFlags>, replay: Option<u64>) -> Result<VkDeviceMemory, VkResult> {
        let capture = VkMemoryOpaqueCaptureAddressAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO,
            pNext: null(),
            opaqueCaptureAddress: replay.unwrap_or(0),
        };
        let flags_info = VkMemoryAllocateFlagsInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            pNext: if replay.is_some() { &capture as *const _ as *const c_void } else { null() },
            flags: flags.unwrap_or(0),
            deviceMask: 0,
        };
        let info = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: if flags.is_some() {
                &flags_info as *const _ as *const c_void
            } else if replay.is_some() {
                &capture as *const _ as *const c_void
            } else {
                null()
            },
            allocationSize: size,
            memoryTypeIndex: 0,
        };
        let mut memory = VkDeviceMemory(0);
        // SAFETY: a live device handle, and structures that outlive the call.
        match unsafe { vkAllocateMemory(h.0, &info, null(), &mut memory) } {
            VK_SUCCESS => Ok(memory),
            e => {
                assert_eq!(memory.0, 0, "a failed allocation makes no handle");
                Err(e)
            }
        }
    }

    fn free(h: &Handle, memories: &[VkDeviceMemory]) {
        for &m in memories {
            // SAFETY: handles made by `allocate`.
            unsafe { vkFreeMemory(h.0, m, null()) };
        }
    }

    fn memory_address(h: &Handle, m: VkDeviceMemory) -> u64 {
        let info = VkDeviceMemoryOpaqueCaptureAddressInfo { sType: VK_STRUCTURE_TYPE_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS_INFO, pNext: null(), memory: m };
        // SAFETY: live handles.
        unsafe { vkGetDeviceMemoryOpaqueCaptureAddress(h.0, &info) }
    }

    fn buffer_address(h: &Handle, b: &Arc<Buffer>) -> (u64, u64) {
        let info = VkBufferDeviceAddressInfo { sType: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, pNext: null(), buffer: b.clone().into_vk() };
        // SAFETY: live handles; the reference `into_vk` made is given back.
        unsafe {
            let r = (vkGetBufferDeviceAddress(h.0, &info), vkGetBufferOpaqueCaptureAddress(h.0, &info));
            Buffer::destroy_vk(info.buffer);
            r
        }
    }

    const ADDRESS: VkMemoryAllocateFlags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    const BOTH: VkMemoryAllocateFlags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT | VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;

    #[test]
    fn only_memory_with_the_flag_has_an_address() {
        let h = Handle::new();
        let plain = allocate(&h, 4096, None, None).unwrap();
        let masked = allocate(&h, 4096, Some(VK_MEMORY_ALLOCATE_DEVICE_MASK_BIT), None).unwrap();
        let flagged = allocate(&h, 10_000, Some(ADDRESS), None).unwrap();
        let both = allocate(&h, 4096, Some(BOTH), None).unwrap();
        assert_eq!(memory_address(&h, plain), 0);
        assert_eq!(memory_address(&h, masked), 0);
        assert_eq!(memory_address(&h, flagged), BDA_BASE + BDA_GRANULE);
        // 10 000 bytes take 10 240
        assert_eq!(memory_address(&h, both), BDA_BASE + BDA_GRANULE + 10_240);
        assert_eq!(h.1.addresses.regions().len(), 2);
        for m in [plain, masked, flagged, both] {
            // SAFETY: handles made above.
            unsafe { vkFreeMemory(h.0, m, null()) };
        }
        assert!(h.1.addresses.regions().is_empty());
    }

    #[test]
    fn freeing_a_memory_gives_its_range_back() {
        let h = Handle::new();
        let a = allocate(&h, 4096, Some(ADDRESS), None).unwrap();
        let b = allocate(&h, 4096, Some(ADDRESS), None).unwrap();
        let (addr_a, addr_b) = (memory_address(&h, a), memory_address(&h, b));
        assert_eq!(addr_b, addr_a + 4096);
        // SAFETY: a handle made above.
        unsafe { vkFreeMemory(h.0, a, null()) };
        assert!(h.1.addresses.lookup(addr_a).is_none());
        let c = allocate(&h, 4096, Some(ADDRESS), None).unwrap();
        assert_eq!(memory_address(&h, c), addr_a);
        // SAFETY: handles made above.
        unsafe {
            vkFreeMemory(h.0, b, null());
            vkFreeMemory(h.0, c, null());
            // a null handle is ignored
            vkFreeMemory(h.0, VkDeviceMemory(0), null());
        }
    }

    #[test]
    fn a_buffer_is_at_its_memory_address_plus_the_bind_offset() {
        let h = Handle::new();
        let usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        let with = allocate(&h, 1 << 16, Some(ADDRESS), None).unwrap();
        let without = allocate(&h, 1 << 16, None, None).unwrap();
        let base = memory_address(&h, with);
        let (a, b, c, d) = (
            Buffer::new(&h.1, 4096, usage).unwrap(),
            Buffer::new(&h.1, 4096, usage).unwrap(),
            Buffer::new(&h.1, 4096, usage).unwrap(),
            Buffer::new(&h.1, 4096, usage).unwrap(),
        );
        assert_eq!(buffer_address(&h, &a), (0, 0), "unbound");
        let handles = [a.clone().into_vk(), b.clone().into_vk(), c.clone().into_vk(), d.clone().into_vk()];
        // SAFETY: live handles; the references `into_vk` made are given back at the end.
        unsafe {
            assert_eq!(vkBindBufferMemory(h.0, handles[0], with, 0), VK_SUCCESS);
            let bind = |buffer, memory, memoryOffset| VkBindBufferMemoryInfo { sType: VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO, pNext: null(), buffer, memory, memoryOffset };
            let infos = [bind(handles[1], with, 4096), bind(handles[2], without, 0)];
            assert_eq!(vkBindBufferMemory2(h.0, 2, infos.as_ptr()), VK_SUCCESS);
            assert_eq!(vkBindBufferMemory(h.0, handles[3], with, 12_288), VK_SUCCESS);
            handles.iter().for_each(|&x| Buffer::destroy_vk(x));
        }
        assert_eq!(buffer_address(&h, &a), (base, base));
        assert_eq!(buffer_address(&h, &b), (base + 4096, base + 4096));
        assert_eq!(buffer_address(&h, &c), (0, 0), "memory without an address");
        assert_eq!(buffer_address(&h, &d), (base + 12_288, base + 12_288));
        // device-local buffers are found by address, like host-visible ones
        let (found, offset) = h.1.resolve_address(base + 4100, 8).unwrap();
        assert!(Arc::ptr_eq(&found, &b) && offset == 4);
        free(&h, &[with, without]);
    }

    #[test]
    fn a_replay_gets_the_address_it_captured() {
        let h = Handle::new();
        let first = allocate(&h, 8192, Some(BOTH), None).unwrap();
        let other = allocate(&h, 8192, Some(BOTH), None).unwrap();
        let captured = memory_address(&h, first);
        // while the range is taken, the replay fails and makes nothing
        assert_eq!(allocate(&h, 8192, Some(BOTH), Some(captured)).err(), Some(VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS));
        assert_eq!(allocate(&h, 256, Some(BOTH), Some(captured + 4096)).err(), Some(VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS));
        // SAFETY: a handle made above.
        unsafe { vkFreeMemory(h.0, first, null()) };
        // another memory takes the range meanwhile (the first fit): the replay of the first one then fails
        let squatter = allocate(&h, 256, Some(ADDRESS), None).unwrap();
        assert_eq!(memory_address(&h, squatter), captured);
        assert_eq!(allocate(&h, 8192, Some(BOTH), Some(captured)).err(), Some(VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS));
        // SAFETY: a handle made above.
        unsafe { vkFreeMemory(h.0, squatter, null()) };
        let replayed = allocate(&h, 8192, Some(BOTH), Some(captured)).unwrap();
        assert_eq!(memory_address(&h, replayed), captured);
        assert_ne!(memory_address(&h, other), captured);
        // a capture address of 0 means none; the capture address alone is taken as the flags
        // SAFETY: a handle made above.
        unsafe { vkFreeMemory(h.0, replayed, null()) };
        let again = allocate(&h, 8192, None, Some(captured)).unwrap();
        assert_eq!(memory_address(&h, again), captured);
        let zero = allocate(&h, 256, Some(BOTH), Some(0));
        assert!(zero.is_ok_and(|m| memory_address(&h, m) != 0));
    }

    #[test]
    fn the_address_space_runs_out() {
        let h = Handle::new();
        // 200 MiB each: two fit in the 512 MiB the shaders of this device reach, a third does not (memory without a range is not limited)
        let size = 200 << 20;
        let a = allocate(&h, size, Some(ADDRESS), None).unwrap();
        let b = allocate(&h, size, Some(ADDRESS), None).unwrap();
        assert_eq!(allocate(&h, size, Some(ADDRESS), None).err(), Some(VK_ERROR_OUT_OF_DEVICE_MEMORY));
        let plain = allocate(&h, size, None, None).unwrap();
        free(&h, &[plain]);
        assert_eq!(h.1.addresses.high_water(), BDA_GRANULE + 2 * size);
        assert!(h.1.addresses.high_water() < BDA_ARENA_LIMIT);
        free(&h, &[a]);
        let c = allocate(&h, size, Some(ADDRESS), None).unwrap();
        assert_eq!(memory_address(&h, c), BDA_BASE + BDA_GRANULE);
        free(&h, &[b, c]);
    }
}
