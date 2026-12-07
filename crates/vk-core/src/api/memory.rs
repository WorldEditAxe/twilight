//! Device memory and memory binding, and the resource memory queries.

use std::ffi::c_void;

use vk_types::*;

use super::{device_of, put, tri};
use crate::memory::{DeviceMemory, MEMORY_TYPES};
use crate::resource::{Buffer, Image};
use crate::util::{find, find_mut, slice};

pub unsafe extern "system" fn vkAllocateMemory(
    device: VkDevice,
    pAllocateInfo: *const VkMemoryAllocateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pMemory: *mut VkDeviceMemory,
) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        let dev = device_of(device);
        let i = &*pAllocateInfo;
        if i.memoryTypeIndex as usize >= MEMORY_TYPES.len() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        // (No more than the heap of the type holds.)
        let heap = if MEMORY_TYPES[i.memoryTypeIndex as usize] & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT != 0 {
            crate::instance::device_heap_bytes(&dev.adapter)
        } else {
            crate::instance::host_heap_bytes(&dev.adapter)
        };
        let limit = crate::instance::max_buffer_bytes(&dev.adapter).saturating_mul(2).min(heap);
        if i.allocationSize == 0 || i.allocationSize > limit {
            dev.report_failed_allocation(i.allocationSize, i.memoryTypeIndex);
            dev.report(VK_DEBUG_REPORT_ERROR_BIT_EXT, VK_OBJECT_TYPE_DEVICE, 0, &format!("vkAllocateMemory: {} bytes of memory type {} are more than the device gives", i.allocationSize, i.memoryTypeIndex));
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        // Device addresses: a range is reserved for memory allocated with the device address flag (a replay asks for
        // the range it had when captured; asking for one without the flags is taken as asking for both).
        let flags = find::<VkMemoryAllocateFlagsInfo>(i.pNext).map_or(0, |f| f.flags);
        let replay = find::<VkMemoryOpaqueCaptureAddressAllocateInfo>(i.pNext).map(|o| o.opaqueCaptureAddress).filter(|&a| a != 0);
        let wants_address = flags & (VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT | VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT) != 0 || replay.is_some();
        // Memory of the application's own (`VK_EXT_external_memory_host`): its pointer and size are aligned, and the memory type is one
        // of the host-visible ones.
        let imported = if let Some(h) = find::<VkImportMemoryHostPointerInfoEXT>(i.pNext) {
            let aligned = h.pHostPointer as u64 % crate::memory::HOST_POINTER_ALIGNMENT == 0 && i.allocationSize % crate::memory::HOST_POINTER_ALIGNMENT == 0;
            if h.handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT || h.pHostPointer.is_null() || !aligned || crate::memory::HOST_VISIBLE_TYPE_BITS >> i.memoryTypeIndex & 1 == 0 {
                return VK_ERROR_INVALID_EXTERNAL_HANDLE;
            }
            Some(h.pHostPointer as *mut u8)
        } else {
            None
        };
        let memory = if let Some(ptr) = imported {
            tri!(DeviceMemory::import_host(i.allocationSize, i.memoryTypeIndex, ptr))
        } else if wants_address {
            match DeviceMemory::with_address(i.allocationSize, i.memoryTypeIndex, &dev.addresses, replay) {
                Ok(m) => m,
                Err(e) => {
                    dev.report_failed_allocation(i.allocationSize, i.memoryTypeIndex);
                    dev.report(VK_DEBUG_REPORT_ERROR_BIT_EXT, VK_OBJECT_TYPE_DEVICE, 0, &format!("vkAllocateMemory: no device address range for {} bytes (result {e})", i.allocationSize));
                    return e;
                }
            }
        } else {
            DeviceMemory::new(i.allocationSize, i.memoryTypeIndex)
        };
        if let Some(p) = find::<VkMemoryPriorityAllocateInfoEXT>(i.pNext) {
            memory.set_priority(p.priority);
        }
        crate::memory_ext::allocated(i.memoryTypeIndex, i.allocationSize);
        let handle = memory.clone().into_vk();
        dev.report_memory(VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_ALLOCATE_EXT, &memory, handle.0);
        dev.report_binding(VK_OBJECT_TYPE_DEVICE_MEMORY, handle.0, dev.report_base(&memory), memory.size);
        put(pMemory, handle);
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkFreeMemory(device: VkDevice, memory: VkDeviceMemory, pAllocator: *const VkAllocationCallbacks) {
    if memory.0 == 0 {
        return;
    }
    // SAFETY: a handle made by vkAllocateMemory.
    unsafe {
        let m = DeviceMemory::arc_from_vk(memory);
        m.release_address();
        m.detach_host();
        crate::memory_ext::freed(m.type_index, m.size);
        device_of(device).report_memory(VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_FREE_EXT, &m, memory.0);
        device_of(device).report_unbinding(VK_OBJECT_TYPE_DEVICE_MEMORY, memory.0);
        DeviceMemory::destroy_vk(memory)
    }
}

/// The memory types the application's own memory at `pHostPointer` can be imported as (`VK_EXT_external_memory_host`).
pub unsafe extern "system" fn vkGetMemoryHostPointerPropertiesEXT(
    device: VkDevice,
    handleType: VkExternalMemoryHandleTypeFlagBits,
    pHostPointer: *const c_void,
    pMemoryHostPointerProperties: *mut VkMemoryHostPointerPropertiesEXT,
) -> VkResult {
    if handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT || pHostPointer as u64 % crate::memory::HOST_POINTER_ALIGNMENT != 0 {
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    // SAFETY: a valid output.
    unsafe { (*pMemoryHostPointerProperties).memoryTypeBits = crate::memory::HOST_VISIBLE_TYPE_BITS };
    VK_SUCCESS
}

pub unsafe extern "system" fn vkMapMemory(
    device: VkDevice,
    memory: VkDeviceMemory,
    offset: VkDeviceSize,
    size: VkDeviceSize,
    flags: VkMemoryMapFlags,
    ppData: *mut *mut c_void,
) -> VkResult {
    // SAFETY: valid handles and output.
    unsafe {
        let p = tri!(DeviceMemory::from_vk(memory).map(offset, size));
        put(ppData, p as *mut c_void);
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkUnmapMemory(device: VkDevice, memory: VkDeviceMemory) {
    // SAFETY: a mapped memory handle.
    unsafe { DeviceMemory::from_vk(memory).unmap() }
}

/// Host-visible memory is treated as coherent: writes are found by comparing at submit time.
pub unsafe extern "system" fn vkFlushMappedMemoryRanges(
    device: VkDevice,
    memoryRangeCount: u32,
    pMemoryRanges: *const VkMappedMemoryRange,
) -> VkResult {
    VK_SUCCESS
}

pub unsafe extern "system" fn vkInvalidateMappedMemoryRanges(
    device: VkDevice,
    memoryRangeCount: u32,
    pMemoryRanges: *const VkMappedMemoryRange,
) -> VkResult {
    // SAFETY: a live device handle.
    unsafe { device_of(device).sync_gpu_writes() };
    VK_SUCCESS
}

pub unsafe extern "system" fn vkGetDeviceMemoryCommitment(device: VkDevice, memory: VkDeviceMemory, pCommittedMemoryInBytes: *mut VkDeviceSize) {
    // SAFETY: valid handle and output.
    unsafe { put(pCommittedMemoryInBytes, 0) }
}

/// Binds `buffer` to `memory` and tells the address binding reports of the device.
///
/// # Safety
/// The handles must be live.
unsafe fn bind_buffer(device: VkDevice, buffer: VkBuffer, memory: VkDeviceMemory, offset: u64) -> VkResult {
    // SAFETY: per the contract above.
    unsafe {
        let (b, m) = (Buffer::arc_from_vk(buffer), DeviceMemory::arc_from_vk(memory));
        let r = crate::bda::bind_buffer(&b, m.clone(), offset);
        if r == VK_SUCCESS {
            let dev = device_of(device);
            dev.report_binding(VK_OBJECT_TYPE_BUFFER, buffer.0, dev.report_base(&m) + offset, b.size);
        }
        r
    }
}

/// Binds `image` (the plane given, or all) to `memory` and tells the address binding reports of the device.
///
/// # Safety
/// The handles must be live.
unsafe fn bind_image(device: VkDevice, image: VkImage, memory: VkDeviceMemory, offset: u64, plane: Option<VkImageAspectFlagBits>) -> VkResult {
    // SAFETY: per the contract above.
    unsafe {
        let (i, m) = (Image::arc_from_vk(image), DeviceMemory::arc_from_vk(memory));
        let r = match plane {
            Some(aspect) => i.bind_plane(aspect, m.clone(), offset),
            None => i.bind(m.clone(), offset),
        };
        if r == VK_SUCCESS && plane.is_none() {
            let dev = device_of(device);
            dev.report_binding(VK_OBJECT_TYPE_IMAGE, image.0, dev.report_base(&m) + offset, i.requirements().size);
        }
        r
    }
}

pub unsafe extern "system" fn vkBindBufferMemory(device: VkDevice, buffer: VkBuffer, memory: VkDeviceMemory, memoryOffset: VkDeviceSize) -> VkResult {
    // SAFETY: valid handles.
    unsafe { bind_buffer(device, buffer, memory, memoryOffset) }
}

/// Writes the result of one bind of a bind command to the `VkBindMemoryStatus` of its info (`VK_KHR_maintenance6`), if it has one.
///
/// # Safety
/// `p_next` must be the chain of a valid bind info, whose status (if any) points to a result.
unsafe fn report_bind(p_next: *const c_void, result: VkResult) {
    // SAFETY: per the contract above.
    unsafe {
        if let Some(s) = find::<VkBindMemoryStatus>(p_next).filter(|s| !s.pResult.is_null()) {
            *s.pResult = result;
        }
    }
}

pub unsafe extern "system" fn vkBindBufferMemory2(device: VkDevice, bindInfoCount: u32, pBindInfos: *const VkBindBufferMemoryInfo) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        // (Every bind is made, and each reports its own result; the command returns the first failure.)
        let mut first = VK_SUCCESS;
        for b in slice(pBindInfos, bindInfoCount) {
            let r = bind_buffer(device, b.buffer, b.memory, b.memoryOffset);
            report_bind(b.pNext, r);
            if first == VK_SUCCESS {
                first = r;
            }
        }
        first
    }
}

pub unsafe extern "system" fn vkBindImageMemory(device: VkDevice, image: VkImage, memory: VkDeviceMemory, memoryOffset: VkDeviceSize) -> VkResult {
    // SAFETY: valid handles.
    unsafe { bind_image(device, image, memory, memoryOffset, None) }
}

pub unsafe extern "system" fn vkBindImageMemory2(device: VkDevice, bindInfoCount: u32, pBindInfos: *const VkBindImageMemoryInfo) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        let mut first = VK_SUCCESS;
        for b in slice(pBindInfos, bindInfoCount) {
            let r = bind_image_info(device, b);
            report_bind(b.pNext, r);
            if first == VK_SUCCESS {
                first = r;
            }
        }
        first
    }
}

/// One bind of `vkBindImageMemory2`.
///
/// # Safety
/// `b` must be a valid bind info.
unsafe fn bind_image_info(device: VkDevice, b: &VkBindImageMemoryInfo) -> VkResult {
    // SAFETY: valid handles and chain.
    unsafe {
        // The image of a swapchain (VkBindImageMemorySwapchainInfoKHR) is the texture of one of the swapchain's.
        if b.memory.0 == 0 {
            return find::<VkBindImageMemorySwapchainInfoKHR>(b.pNext).map_or(VK_SUCCESS, |s| super::surface::bind_swapchain_image(b.image, s));
        }
        // The bind of an image to the memory it is bound to already, for the devices of a group (the split instance bind
        // regions of the frame the devices share, or the devices the memory is bound for): the devices of a group share
        // the memory, so the image stays as it is. (A test binds an image with `vkBindImageMemory`, and again for its regions.)
        if let Some(group) = find::<VkBindImageMemoryDeviceGroupInfo>(b.pNext) {
            let (image, memory) = (Image::arc_from_vk(b.image), DeviceMemory::arc_from_vk(b.memory));
            if (group.splitInstanceBindRegionCount > 0 || group.deviceIndexCount > 0) && image.is_bound_to(&memory, b.memoryOffset) {
                return VK_SUCCESS;
            }
        }
        // One plane of a disjoint image.
        bind_image(device, b.image, b.memory, b.memoryOffset, find::<VkBindImagePlaneMemoryInfo>(b.pNext).map(|plane| plane.planeAspect))
    }
}

pub unsafe extern "system" fn vkGetBufferMemoryRequirements(device: VkDevice, buffer: VkBuffer, pMemoryRequirements: *mut VkMemoryRequirements) {
    // SAFETY: valid handles and output.
    unsafe { put(pMemoryRequirements, Buffer::from_vk(buffer).requirements()) }
}

pub unsafe extern "system" fn vkGetBufferMemoryRequirements2(
    device: VkDevice,
    pInfo: *const VkBufferMemoryRequirementsInfo2,
    pMemoryRequirements: *mut VkMemoryRequirements2,
) {
    // SAFETY: valid handles and output chain.
    unsafe {
        (*pMemoryRequirements).memoryRequirements = Buffer::from_vk((*pInfo).buffer).requirements();
        if let Some(d) = find_mut::<VkMemoryDedicatedRequirements>((*pMemoryRequirements).pNext) {
            d.prefersDedicatedAllocation = 0;
            d.requiresDedicatedAllocation = 0;
        }
    }
}

pub unsafe extern "system" fn vkGetImageMemoryRequirements(device: VkDevice, image: VkImage, pMemoryRequirements: *mut VkMemoryRequirements) {
    // SAFETY: valid handles and output.
    unsafe { put(pMemoryRequirements, Image::from_vk(image).requirements()) }
}

pub unsafe extern "system" fn vkGetImageMemoryRequirements2(
    device: VkDevice,
    pInfo: *const VkImageMemoryRequirementsInfo2,
    pMemoryRequirements: *mut VkMemoryRequirements2,
) {
    // SAFETY: valid handles and output chain.
    unsafe {
        let image = Image::from_vk((*pInfo).image);
        // One plane of a disjoint image.
        let plane = find::<VkImagePlaneMemoryRequirementsInfo>((*pInfo).pNext).and_then(|p| image.plane_requirements(p.planeAspect));
        (*pMemoryRequirements).memoryRequirements = plane.unwrap_or_else(|| image.requirements());
        if let Some(d) = find_mut::<VkMemoryDedicatedRequirements>((*pMemoryRequirements).pNext) {
            d.prefersDedicatedAllocation = 0;
            d.requiresDedicatedAllocation = 0;
        }
    }
}

/// The sparse memory requirements of an image: one per aspect, for an image created with residency.
fn sparse_requirements(image: &Image) -> Vec<VkSparseImageMemoryRequirements> {
    if image.flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT == 0 {
        return Vec::new();
    }
    if image.info.planar.is_some() {
        return crate::sparse::plane_layouts(&image.info, image.extent, image.mip_levels, image.array_layers).map_or_else(Vec::new, |planes| planes.iter().map(|p| p.requirements()).collect());
    }
    image.sparse_layout().map_or_else(Vec::new, |l| l.aspects.iter().map(|a| a.requirements()).collect())
}

/// Writes `list` to the array of the structures that wrap them (the idiom of `enumerate`, for the `2` forms).
///
/// # Safety
/// `count` must be valid; `out`, when non-null, must have room for `*count` elements.
unsafe fn enumerate_sparse2(list: &[VkSparseImageMemoryRequirements], count: *mut u32, out: *mut VkSparseImageMemoryRequirements2) {
    // SAFETY: per the contract above.
    unsafe {
        let n = if out.is_null() { list.len() } else { (*count as usize).min(list.len()) };
        if !out.is_null() {
            for (k, r) in list.iter().take(n).enumerate() {
                (*out.add(k)).memoryRequirements = *r;
            }
        }
        *count = n as u32;
    }
}

pub unsafe extern "system" fn vkGetImageSparseMemoryRequirements(
    device: VkDevice,
    image: VkImage,
    pSparseMemoryRequirementCount: *mut u32,
    pSparseMemoryRequirements: *mut VkSparseImageMemoryRequirements,
) {
    // SAFETY: a live image and the arguments of the enumeration idiom.
    unsafe { crate::util::enumerate(&sparse_requirements(Image::from_vk(image)), pSparseMemoryRequirementCount, pSparseMemoryRequirements) };
}

pub unsafe extern "system" fn vkGetImageSparseMemoryRequirements2(
    device: VkDevice,
    pInfo: *const VkImageSparseMemoryRequirementsInfo2,
    pSparseMemoryRequirementCount: *mut u32,
    pSparseMemoryRequirements: *mut VkSparseImageMemoryRequirements2,
) {
    // SAFETY: a live image and the arguments of the enumeration idiom.
    unsafe { enumerate_sparse2(&sparse_requirements(Image::from_vk((*pInfo).image)), pSparseMemoryRequirementCount, pSparseMemoryRequirements) }
}

/// `vkGetDeviceImageSparseMemoryRequirements`: the requirements of an image that has not been created.
pub(super) unsafe fn device_image_sparse_requirements(
    ci: &VkImageCreateInfo,
    pSparseMemoryRequirementCount: *mut u32,
    pSparseMemoryRequirements: *mut VkSparseImageMemoryRequirements2,
) {
    let list = if ci.flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT == 0 {
        Vec::new()
    } else {
        crate::formats::format_info(ci.format).map_or_else(Vec::new, |info| {
            if info.planar.is_some() {
                return crate::sparse::plane_layouts(&info, ci.extent, ci.mipLevels, ci.arrayLayers).map_or_else(Vec::new, |planes| planes.iter().map(|p| p.requirements()).collect());
            }
            crate::sparse::layout(&info, ci.imageType, ci.extent, ci.mipLevels, ci.arrayLayers, ci.samples as u32).map_or_else(Vec::new, |l| l.aspects.iter().map(|a| a.requirements()).collect())
        })
    };
    // SAFETY: the arguments of the enumeration idiom.
    unsafe { enumerate_sparse2(&list, pSparseMemoryRequirementCount, pSparseMemoryRequirements) }
}

/// Images are always optimal tiling: the layout is opaque, this reports a plausible linear one.
pub unsafe extern "system" fn vkGetImageSubresourceLayout(
    device: VkDevice,
    image: VkImage,
    pSubresource: *const VkImageSubresource,
    pLayout: *mut VkSubresourceLayout,
) {
    // SAFETY: valid handles and output.
    unsafe { put(pLayout, subresource_layout(Image::from_vk(image), &*pSubresource)) }
}

/// The layout `vkGetImageSubresourceLayout` reports for `sub` of `img`.
pub(super) fn subresource_layout(img: &Image, sub: &VkImageSubresource) -> VkSubresourceLayout {
    // A plane of a multi-planar image: the layout of its image, after the planes before it.
    if let Some(i) = img.plane_index(sub.aspectMask) {
        let mut layout = subresource_layout(&img.planes[i], &VkImageSubresource { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, ..*sub });
        layout.offset += img.plane_offset(i);
        return layout;
    }
    let (w, h, d) = img.mip_extent(sub.mipLevel);
    let row = img.info.row_bytes(w);
    let (_, bh, bd) = img.info.block_dim3();
    let depth_pitch = row * h.div_ceil(bh) as u64;
    let size = depth_pitch * d.div_ceil(bd) as u64;
    VkSubresourceLayout { offset: 0, size, rowPitch: row, arrayPitch: size, depthPitch: depth_pitch }
}

#[cfg(test)]
mod tests {
    use std::ptr::null;
    use std::sync::Arc;

    use super::*;
    use crate::device::Device;
    use crate::handle::Dispatchable;
    use crate::testutil::test_device;

    #[test]
    fn a_bind_command_reports_the_result_of_each_bind() {
        let dev = test_device();
        let device = VkDevice(Dispatchable::<Arc<Device>>::alloc(dev.clone()));
        let info = VkMemoryAllocateInfo { sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, pNext: null(), allocationSize: 1 << 16, memoryTypeIndex: 0 };
        let mut memory = VkDeviceMemory(0);
        let usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        let (a, b, c) = (Buffer::new(&dev, 1024, usage).unwrap(), Buffer::new(&dev, 1024, usage).unwrap(), Buffer::new(&dev, 1024, usage).unwrap());
        let handles = [a.into_vk(), b.into_vk(), c.into_vk()];
        // SAFETY: live handles, and structures that outlive the calls; the handles are given back at the end.
        unsafe {
            assert_eq!(vkAllocateMemory(device, &info, null(), &mut memory), VK_SUCCESS);
            // The second of the binds is past the end of the memory and the third binds a buffer that is bound already: the
            // command makes all three, and says which went wrong.
            let mut results = [VK_ERROR_UNKNOWN; 3];
            let status: [VkBindMemoryStatus; 3] = std::array::from_fn(|i| VkBindMemoryStatus { sType: VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS, pNext: null(), pResult: &mut results[i] });
            let bind = |i: usize, buffer, offset| VkBindBufferMemoryInfo { sType: VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO, pNext: &status[i] as *const _ as *const c_void, buffer, memory, memoryOffset: offset };
            let infos = [bind(0, handles[0], 0), bind(1, handles[1], 1 << 20), bind(2, handles[0], 4096)];
            assert_eq!(vkBindBufferMemory2(device, 3, infos.as_ptr()), VK_ERROR_OUT_OF_DEVICE_MEMORY);
            assert_eq!(results, [VK_SUCCESS, VK_ERROR_OUT_OF_DEVICE_MEMORY, VK_ERROR_UNKNOWN]);
            // Binds without a status are made as before.
            let plain = VkBindBufferMemoryInfo { sType: VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO, pNext: null(), buffer: handles[2], memory, memoryOffset: 8192 };
            assert_eq!(vkBindBufferMemory2(device, 1, &plain), VK_SUCCESS);
            handles.iter().for_each(|&h| Buffer::destroy_vk(h));
            vkFreeMemory(device, memory, null());
            Dispatchable::<Arc<Device>>::free(device.0);
        }
    }
}
