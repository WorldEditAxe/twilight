//! `VK_EXT_descriptor_heap`: writing descriptors to the application's memory, binding the heaps, and the push data (see
//! [`crate::heap`]).

use vk_types::*;

use super::{cmd_of, device_of, put};
use crate::command::Cmd;
use crate::heap::{self, HeapBind};
use crate::resource::Image;
use crate::util::slice;

pub unsafe extern "system" fn vkWriteSamplerDescriptorsEXT(device: VkDevice, samplerCount: u32, pSamplers: *const VkSamplerCreateInfo, pDescriptors: *const VkHostAddressRangeEXT) -> VkResult {
    // SAFETY: valid create infos and host ranges that hold a descriptor each.
    unsafe {
        let dev = device_of(device);
        for (ci, range) in slice(pSamplers, samplerCount).iter().zip(slice(pDescriptors, samplerCount)) {
            if range.address.is_null() {
                continue;
            }
            heap::write_sampler(dev, ci, std::slice::from_raw_parts_mut(range.address as *mut u8, range.size));
        }
    }
    VK_SUCCESS
}

pub unsafe extern "system" fn vkWriteResourceDescriptorsEXT(device: VkDevice, resourceCount: u32, pResources: *const VkResourceDescriptorInfoEXT, pDescriptors: *const VkHostAddressRangeEXT) -> VkResult {
    // SAFETY: valid infos naming live objects, and host ranges that hold a descriptor each.
    unsafe {
        let dev = device_of(device);
        for (info, range) in slice(pResources, resourceCount).iter().zip(slice(pDescriptors, resourceCount)) {
            if range.address.is_null() {
                continue;
            }
            if let Err(e) = heap::write_resource(dev, info, std::slice::from_raw_parts_mut(range.address as *mut u8, range.size)) {
                return e;
            }
        }
    }
    VK_SUCCESS
}

/// The heap `info` binds (`None`: its address is in no buffer).
unsafe fn heap_of(cb: &crate::command::CommandBuffer, info: &VkBindHeapInfoEXT) -> Option<HeapBind> {
    let found = cb.dev.resolve_address(info.heapRange.address, 1);
    if found.is_none() {
        crate::util::diag(&format!("the descriptor heap at {:#x} is in no buffer with a device address", info.heapRange.address));
    }
    found.map(|(buffer, offset)| HeapBind { buffer, offset, size: info.heapRange.size, address: info.heapRange.address })
}

pub unsafe extern "system" fn vkCmdBindResourceHeapEXT(commandBuffer: VkCommandBuffer, pBindInfo: *const VkBindHeapInfoEXT) {
    // SAFETY: a recording command buffer and a valid bind info.
    unsafe {
        let cb = cmd_of(commandBuffer);
        let bind = heap_of(cb, &*pBindInfo);
        cb.record(Cmd::BindResourceHeap(bind));
    }
}

pub unsafe extern "system" fn vkCmdBindSamplerHeapEXT(commandBuffer: VkCommandBuffer, pBindInfo: *const VkBindHeapInfoEXT) {
    // SAFETY: a recording command buffer and a valid bind info.
    unsafe {
        let cb = cmd_of(commandBuffer);
        let bind = heap_of(cb, &*pBindInfo);
        cb.record(Cmd::BindSamplerHeap(bind));
    }
}

pub unsafe extern "system" fn vkCmdPushDataEXT(commandBuffer: VkCommandBuffer, pPushDataInfo: *const VkPushDataInfoEXT) {
    // SAFETY: a recording command buffer and a valid info whose data range is readable.
    unsafe {
        let i = &*pPushDataInfo;
        let data = if i.data.address.is_null() { Vec::new() } else { std::slice::from_raw_parts(i.data.address as *const u8, i.data.size).to_vec() };
        cmd_of(commandBuffer).record(Cmd::PushConstants { offset: i.offset, data: data.into(), bank: crate::util::push_bank(i.pNext) });
    }
}

pub unsafe extern "system" fn vkGetImageOpaqueCaptureDataEXT(device: VkDevice, imageCount: u32, pImages: *const VkImage, pDatas: *mut VkHostAddressRangeEXT) -> VkResult {
    // SAFETY: live images and host ranges of the capture data size.
    unsafe {
        for (image, range) in slice(pImages, imageCount).iter().zip(slice(pDatas as *const VkHostAddressRangeEXT, imageCount)) {
            if !range.address.is_null() && range.size >= crate::descbuf::CAPTURE_SIZE {
                (range.address as *mut u64).write_unaligned(device_of(device).heap_objects.capture_id(Image::arc_from_vk(*image).id));
            }
        }
    }
    VK_SUCCESS
}

pub unsafe extern "system" fn vkGetPhysicalDeviceDescriptorSizeEXT(_physicalDevice: VkPhysicalDevice, descriptorType: VkDescriptorType) -> VkDeviceSize {
    heap::descriptor_size(descriptorType)
}

pub unsafe extern "system" fn vkRegisterCustomBorderColorEXT(device: VkDevice, pBorderColor: *const VkSamplerCustomBorderColorCreateInfoEXT, requestIndex: VkBool32, pIndex: *mut u32) -> VkResult {
    // SAFETY: a valid color and an index output (holding the index asked for when `requestIndex` is set).
    unsafe {
        let requested = (requestIndex != 0).then(|| *pIndex);
        match device_of(device).heap_objects.register_border_color(&*pBorderColor, requested) {
            Ok(i) => {
                put(pIndex, i);
                VK_SUCCESS
            }
            Err(e) => e,
        }
    }
}

pub unsafe extern "system" fn vkUnregisterCustomBorderColorEXT(device: VkDevice, index: u32) {
    // SAFETY: a live device.
    unsafe { device_of(device) }.heap_objects.unregister_border_color(index);
}
