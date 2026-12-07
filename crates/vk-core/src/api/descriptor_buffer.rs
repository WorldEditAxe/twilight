//! `VK_EXT_descriptor_buffer`: the size and the offsets of the layouts, the descriptors, the opaque capture data and the commands
//! that bind descriptor buffers (see [`crate::descbuf`]).

use std::ffi::c_void;

use vk_types::*;

use super::v14::bind_points;
use super::{cmd_of, device_of, put};
use crate::command::Cmd;
use crate::descbuf;
use crate::descriptor::DescriptorSetLayout;
use crate::pipeline::PipelineLayout;
use crate::resource::{Buffer, Image};
use crate::util::slice;

pub unsafe extern "system" fn vkGetDescriptorSetLayoutSizeEXT(device: VkDevice, layout: VkDescriptorSetLayout, pLayoutSizeInBytes: *mut VkDeviceSize) {
    // SAFETY: a live layout and a valid output.
    unsafe { put(pLayoutSizeInBytes, descbuf::buffer_layout(&DescriptorSetLayout::arc_from_vk(layout)).size) }
}

pub unsafe extern "system" fn vkGetDescriptorSetLayoutBindingOffsetEXT(device: VkDevice, layout: VkDescriptorSetLayout, binding: u32, pOffset: *mut VkDeviceSize) {
    // SAFETY: a live layout and a valid output.
    unsafe {
        let layout = DescriptorSetLayout::arc_from_vk(layout);
        let offset = layout.find(binding).and_then(|(bi, _)| descbuf::buffer_layout(&layout).offsets.get(bi).copied()).unwrap_or(0);
        put(pOffset, offset);
    }
}

pub unsafe extern "system" fn vkGetDescriptorEXT(device: VkDevice, pDescriptorInfo: *const VkDescriptorGetInfoEXT, dataSize: usize, pDescriptor: *mut c_void) {
    // SAFETY: a valid info naming live objects; `pDescriptor` holds `dataSize` bytes.
    unsafe {
        if pDescriptor.is_null() {
            return;
        }
        descbuf::write_descriptor(device_of(device), &*pDescriptorInfo, std::slice::from_raw_parts_mut(pDescriptor as *mut u8, dataSize));
    }
}

pub unsafe extern "system" fn vkGetBufferOpaqueCaptureDescriptorDataEXT(device: VkDevice, pInfo: *const VkBufferCaptureDescriptorDataInfoEXT, pData: *mut c_void) -> VkResult {
    // SAFETY: a live buffer; `pData` holds the capture data size.
    // (A sparse buffer is replayed at its own address; any other buffer has its address from its memory.)
    unsafe {
        let buffer = Buffer::arc_from_vk((*pInfo).buffer);
        let data = if buffer.sparse { buffer.device_address().unwrap_or(0) } else { buffer.id };
        (pData as *mut u64).write_unaligned(data)
    };
    VK_SUCCESS
}

pub unsafe extern "system" fn vkGetImageOpaqueCaptureDescriptorDataEXT(device: VkDevice, pInfo: *const VkImageCaptureDescriptorDataInfoEXT, pData: *mut c_void) -> VkResult {
    // SAFETY: a live image; `pData` holds the capture data size.
    unsafe { (pData as *mut u64).write_unaligned(Image::arc_from_vk((*pInfo).image).id) };
    VK_SUCCESS
}

pub unsafe extern "system" fn vkGetImageViewOpaqueCaptureDescriptorDataEXT(device: VkDevice, pInfo: *const VkImageViewCaptureDescriptorDataInfoEXT, pData: *mut c_void) -> VkResult {
    // SAFETY: a live view; `pData` holds the capture data size.
    unsafe { descbuf::capture_view(device_of(device), (*pInfo).imageView, pData) };
    VK_SUCCESS
}

pub unsafe extern "system" fn vkGetSamplerOpaqueCaptureDescriptorDataEXT(device: VkDevice, pInfo: *const VkSamplerCaptureDescriptorDataInfoEXT, pData: *mut c_void) -> VkResult {
    // SAFETY: a live sampler; `pData` holds the capture data size.
    unsafe { descbuf::capture_sampler(device_of(device), (*pInfo).sampler, pData) };
    VK_SUCCESS
}

pub unsafe extern "system" fn vkCmdBindDescriptorBuffersEXT(commandBuffer: VkCommandBuffer, bufferCount: u32, pBindingInfos: *const VkDescriptorBufferBindingInfoEXT) {
    // SAFETY: a recording command buffer and `bufferCount` valid infos.
    unsafe {
        let cb = cmd_of(commandBuffer);
        let buffers = slice(pBindingInfos, bufferCount)
            .iter()
            .map(|i| {
                let found = cb.dev.resolve_address(i.address, 1);
                if found.is_none() {
                    crate::util::diag(&format!("the descriptor buffer at {:#x} is in no buffer with a device address", i.address));
                }
                found
            })
            .collect();
        cb.record(Cmd::BindDescriptorBuffers(buffers));
    }
}

/// # Safety
/// Valid handles; `indices` and `offsets` hold `count` elements.
unsafe fn set_offsets(commandBuffer: VkCommandBuffer, bind_point: VkPipelineBindPoint, layout: VkPipelineLayout, first: u32, count: u32, indices: *const u32, offsets: *const VkDeviceSize) {
    // SAFETY: per the contract above.
    unsafe {
        let cb = cmd_of(commandBuffer);
        let layout = PipelineLayout::arc_from_vk(layout);
        let layouts = (0..count).filter_map(|i| layout.sets.get((first + i) as usize).cloned()).collect();
        cb.set_layout(layout);
        cb.record(Cmd::SetDescriptorBufferOffsets { bind_point, first, layouts, indices: slice(indices, count).to_vec(), offsets: slice(offsets, count).to_vec() });
    }
}

pub unsafe extern "system" fn vkCmdSetDescriptorBufferOffsetsEXT(
    commandBuffer: VkCommandBuffer,
    pipelineBindPoint: VkPipelineBindPoint,
    layout: VkPipelineLayout,
    firstSet: u32,
    setCount: u32,
    pBufferIndices: *const u32,
    pOffsets: *const VkDeviceSize,
) {
    // SAFETY: valid handles and arrays.
    unsafe { set_offsets(commandBuffer, pipelineBindPoint, layout, firstSet, setCount, pBufferIndices, pOffsets) }
}

pub unsafe extern "system" fn vkCmdSetDescriptorBufferOffsets2EXT(commandBuffer: VkCommandBuffer, pSetDescriptorBufferOffsetsInfo: *const VkSetDescriptorBufferOffsetsInfoEXT) {
    // SAFETY: a valid info.
    unsafe {
        let i = &*pSetDescriptorBufferOffsetsInfo;
        for bind_point in bind_points(i.stageFlags) {
            set_offsets(commandBuffer, bind_point, i.layout, i.firstSet, i.setCount, i.pBufferIndices, i.pOffsets);
        }
    }
}

/// # Safety
/// Valid handles.
unsafe fn embedded_samplers(commandBuffer: VkCommandBuffer, bind_point: VkPipelineBindPoint, layout: VkPipelineLayout, set: u32) {
    // SAFETY: per the contract above.
    unsafe {
        let cb = cmd_of(commandBuffer);
        let layout = PipelineLayout::arc_from_vk(layout);
        if let Some(l) = layout.sets.get(set as usize).cloned() {
            cb.set_layout(layout);
            cb.record(Cmd::BindEmbeddedSamplers { bind_point, set, layout: l });
        }
    }
}

pub unsafe extern "system" fn vkCmdBindDescriptorBufferEmbeddedSamplersEXT(
    commandBuffer: VkCommandBuffer,
    pipelineBindPoint: VkPipelineBindPoint,
    layout: VkPipelineLayout,
    set: u32,
) {
    // SAFETY: valid handles.
    unsafe { embedded_samplers(commandBuffer, pipelineBindPoint, layout, set) }
}

pub unsafe extern "system" fn vkCmdBindDescriptorBufferEmbeddedSamplers2EXT(
    commandBuffer: VkCommandBuffer,
    pBindDescriptorBufferEmbeddedSamplersInfo: *const VkBindDescriptorBufferEmbeddedSamplersInfoEXT,
) {
    // SAFETY: a valid info.
    unsafe {
        let i = &*pBindDescriptorBufferEmbeddedSamplersInfo;
        for bind_point in bind_points(i.stageFlags) {
            embedded_samplers(commandBuffer, bind_point, i.layout, i.set);
        }
    }
}
