//! Vulkan 1.4 commands: push descriptors, the `*2` binding commands, memory mapping 2, subresource layout 2 and
//! index buffers with a size.

use std::ffi::c_void;

use vk_types::*;

use super::descriptors::UpdateTemplate;
use super::memory::subresource_layout;
use super::{cmd_of, device_of, put, tri};
use crate::command::Cmd;
use crate::descriptor::{update_sets, DescriptorSet};
use crate::memory::DeviceMemory;
use crate::pipeline::PipelineLayout;
use crate::resource::{Buffer, Image};
use crate::util::{find, slice};

/// The bind points a set of shader stages binds to.
pub(super) fn bind_points(stages: VkShaderStageFlags) -> impl Iterator<Item = VkPipelineBindPoint> {
    let graphics = stages & VK_SHADER_STAGE_ALL_GRAPHICS != 0;
    let compute = stages & VK_SHADER_STAGE_COMPUTE_BIT != 0;
    [(graphics, VK_PIPELINE_BIND_POINT_GRAPHICS), (compute, VK_PIPELINE_BIND_POINT_COMPUTE)].into_iter().filter(|(on, _)| *on).map(|(_, p)| p)
}

// ---- push descriptors ----

/// # Safety
/// Valid handles; `writes` valid writes.
unsafe fn push_writes(commandBuffer: VkCommandBuffer, bind_point: VkPipelineBindPoint, layout: VkPipelineLayout, set: u32, writes: &[VkWriteDescriptorSet]) {
    // SAFETY: per the contract above.
    unsafe {
        let layout = PipelineLayout::arc_from_vk(layout);
        cmd_of(commandBuffer).push_descriptors(bind_point, &layout, set, |s| {
            let handle = s.clone().into_vk();
            let writes: Vec<VkWriteDescriptorSet> = writes.iter().map(|w| VkWriteDescriptorSet { dstSet: handle, ..*w }).collect();
            update_sets(&writes, &[]);
            DescriptorSet::destroy_vk(handle);
        });
    }
}

pub unsafe extern "system" fn vkCmdPushDescriptorSet(
    commandBuffer: VkCommandBuffer,
    pipelineBindPoint: VkPipelineBindPoint,
    layout: VkPipelineLayout,
    set: u32,
    descriptorWriteCount: u32,
    pDescriptorWrites: *const VkWriteDescriptorSet,
) {
    // SAFETY: valid handles and array.
    unsafe { push_writes(commandBuffer, pipelineBindPoint, layout, set, slice(pDescriptorWrites, descriptorWriteCount)) }
}

pub unsafe extern "system" fn vkCmdPushDescriptorSet2(commandBuffer: VkCommandBuffer, pPushDescriptorSetInfo: *const VkPushDescriptorSetInfo) {
    // SAFETY: valid info.
    unsafe {
        let i = &*pPushDescriptorSetInfo;
        for bp in bind_points(i.stageFlags) {
            push_writes(commandBuffer, bp, i.layout, i.set, slice(i.pDescriptorWrites, i.descriptorWriteCount));
        }
    }
}

/// # Safety
/// Valid handles; `data` holds what the template describes.
unsafe fn push_template(commandBuffer: VkCommandBuffer, template: VkDescriptorUpdateTemplate, layout: VkPipelineLayout, set: u32, data: *const c_void) {
    // SAFETY: per the contract above.
    unsafe {
        let t = UpdateTemplate::from_vk(template);
        let bind_point = t.push.map_or(VK_PIPELINE_BIND_POINT_GRAPHICS, |(bp, _)| bp);
        let layout = PipelineLayout::arc_from_vk(layout);
        cmd_of(commandBuffer).push_descriptors(bind_point, &layout, set, |s| {
            let handle = s.clone().into_vk();
            let (writes, _inline, _tensors) = t.writes(handle, data);
            update_sets(&writes, &[]);
            DescriptorSet::destroy_vk(handle);
        });
    }
}

pub unsafe extern "system" fn vkCmdPushDescriptorSetWithTemplate(
    commandBuffer: VkCommandBuffer,
    descriptorUpdateTemplate: VkDescriptorUpdateTemplate,
    layout: VkPipelineLayout,
    set: u32,
    pData: *const c_void,
) {
    // SAFETY: valid handles and data block.
    unsafe { push_template(commandBuffer, descriptorUpdateTemplate, layout, set, pData) }
}

pub unsafe extern "system" fn vkCmdPushDescriptorSetWithTemplate2(
    commandBuffer: VkCommandBuffer,
    pPushDescriptorSetWithTemplateInfo: *const VkPushDescriptorSetWithTemplateInfo,
) {
    // SAFETY: valid info.
    unsafe {
        let i = &*pPushDescriptorSetWithTemplateInfo;
        push_template(commandBuffer, i.descriptorUpdateTemplate, i.layout, i.set, i.pData);
    }
}

// ---- the *2 binding commands ----

pub unsafe extern "system" fn vkCmdBindDescriptorSets2(commandBuffer: VkCommandBuffer, pBindDescriptorSetsInfo: *const VkBindDescriptorSetsInfo) {
    // SAFETY: valid info, handles and arrays.
    unsafe {
        let i = &*pBindDescriptorSetsInfo;
        let cb = cmd_of(commandBuffer);
        cb.set_layout(PipelineLayout::arc_from_vk(i.layout));
        for bind_point in bind_points(i.stageFlags) {
            cb.record(Cmd::BindDescriptorSets {
                bind_point,
                first: i.firstSet,
                sets: slice(i.pDescriptorSets, i.descriptorSetCount).iter().map(|&s| (s.0 != 0).then(|| DescriptorSet::arc_from_vk(s))).collect(),
                dynamic_offsets: slice(i.pDynamicOffsets, i.dynamicOffsetCount).iter().copied().collect(),
            });
        }
    }
}

pub unsafe extern "system" fn vkCmdPushConstants2(commandBuffer: VkCommandBuffer, pPushConstantsInfo: *const VkPushConstantsInfo) {
    // SAFETY: valid info; `pValues` has `size` bytes.
    unsafe {
        let i = &*pPushConstantsInfo;
        let data = std::slice::from_raw_parts(i.pValues as *const u8, i.size as usize).to_vec();
        cmd_of(commandBuffer).record(Cmd::PushConstants { offset: i.offset, data: data.into(), bank: crate::util::push_bank(i.pNext) });
    }
}

pub unsafe extern "system" fn vkCmdBindIndexBuffer2(
    commandBuffer: VkCommandBuffer,
    buffer: VkBuffer,
    offset: VkDeviceSize,
    size: VkDeviceSize,
    indexType: VkIndexType,
) {
    // SAFETY: valid handles.
    unsafe {
        let buffer = (buffer.0 != 0).then(|| Buffer::arc_from_vk(buffer));
        cmd_of(commandBuffer).record(Cmd::BindIndexBuffer { buffer, offset, size, index_type: indexType });
    }
}

/// Rendering areas have no granularity.
pub unsafe extern "system" fn vkGetRenderingAreaGranularity(
    device: VkDevice,
    pRenderingAreaInfo: *const VkRenderingAreaInfo,
    pGranularity: *mut VkExtent2D,
) {
    // SAFETY: a valid output.
    unsafe { put(pGranularity, VkExtent2D { width: 1, height: 1 }) }
}

/// The factor and pattern of the stipple of the lines drawn after it (when the pipeline stipples them).
pub unsafe extern "system" fn vkCmdSetLineStipple(commandBuffer: VkCommandBuffer, lineStippleFactor: u32, lineStipplePattern: u16) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetLineStipple { factor: lineStippleFactor, pattern: lineStipplePattern }) }
}

// ---- memory mapping 2 and subresource layout 2 ----

pub unsafe extern "system" fn vkMapMemory2(device: VkDevice, pMemoryMapInfo: *const VkMemoryMapInfo, ppData: *mut *mut c_void) -> VkResult {
    // SAFETY: valid info and output.
    unsafe {
        let i = &*pMemoryMapInfo;
        let memory = DeviceMemory::from_vk(i.memory);
        // `VK_EXT_map_memory_placed`: the memory is mapped at the address of the chain, which the call returns.
        let p = match find::<VkMemoryMapPlacedInfoEXT>(i.pNext).filter(|_| i.flags & VK_MEMORY_MAP_PLACED_BIT_EXT != 0) {
            Some(placed) => tri!(memory.map_placed(placed.pPlacedAddress as *mut u8, i.offset, i.size)),
            None => tri!(memory.map(i.offset, i.size)),
        };
        put(ppData, p as *mut c_void);
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkUnmapMemory2(device: VkDevice, pMemoryUnmapInfo: *const VkMemoryUnmapInfo) -> VkResult {
    // SAFETY: a mapped memory handle.
    unsafe {
        let i = &*pMemoryUnmapInfo;
        DeviceMemory::from_vk(i.memory).unmap_reserving(i.flags & VK_MEMORY_UNMAP_RESERVE_BIT_EXT != 0);
    }
    VK_SUCCESS
}

pub unsafe extern "system" fn vkCopyMemoryToImage(device: VkDevice, pCopyMemoryToImageInfo: *const VkCopyMemoryToImageInfo) -> VkResult {
    // SAFETY: valid info and host memory.
    unsafe { crate::host_copy::memory_to_image(device_of(device), &*pCopyMemoryToImageInfo) }
}

pub unsafe extern "system" fn vkCopyImageToMemory(device: VkDevice, pCopyImageToMemoryInfo: *const VkCopyImageToMemoryInfo) -> VkResult {
    // SAFETY: valid info and host memory.
    unsafe { crate::host_copy::image_to_memory(device_of(device), &*pCopyImageToMemoryInfo) }
}

pub unsafe extern "system" fn vkCopyImageToImage(device: VkDevice, pCopyImageToImageInfo: *const VkCopyImageToImageInfo) -> VkResult {
    // SAFETY: valid info.
    unsafe { crate::host_copy::image_to_image(device_of(device), &*pCopyImageToImageInfo) }
}

/// Layouts do not exist in WebGPU: there is nothing to transition.
pub unsafe extern "system" fn vkTransitionImageLayout(
    device: VkDevice,
    transitionCount: u32,
    pTransitions: *const VkHostImageLayoutTransitionInfo,
) -> VkResult {
    VK_SUCCESS
}

pub unsafe extern "system" fn vkGetImageSubresourceLayout2(
    device: VkDevice,
    image: VkImage,
    pSubresource: *const VkImageSubresource2,
    pLayout: *mut VkSubresourceLayout2,
) {
    // SAFETY: valid handles and output.
    unsafe {
        let img = Image::from_vk(image);
        let sub = &(*pSubresource).imageSubresource;
        (*pLayout).subresourceLayout = subresource_layout(img, sub);
        if let Some(m) = crate::util::find_mut::<VkSubresourceHostMemcpySize>((*pLayout).pNext) {
            m.size = crate::host_copy::memcpy_size(img, sub);
        }
        if let Some(c) = crate::util::find_mut::<VkImageCompressionPropertiesEXT>((*pLayout).pNext) {
            uncompressed(c);
        }
    }
}

/// What every image is (`VK_EXT_image_compression_control`): the memory of an image is laid out as the application can read it,
/// so no image is compressed, whatever the application asked for.
pub(crate) fn uncompressed(c: &mut VkImageCompressionPropertiesEXT) {
    c.imageCompressionFlags = VK_IMAGE_COMPRESSION_DISABLED_EXT;
    c.imageCompressionFixedRateFlags = VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT;
}

pub unsafe extern "system" fn vkGetDeviceImageSubresourceLayout(
    device: VkDevice,
    pInfo: *const VkDeviceImageSubresourceInfo,
    pLayout: *mut VkSubresourceLayout2,
) {
    // SAFETY: valid info and output.
    unsafe {
        let i = &*pInfo;
        if let Ok(img) = Image::new(device_of(device), &*i.pCreateInfo) {
            (*pLayout).subresourceLayout = subresource_layout(&img, &(*i.pSubresource).imageSubresource);
            if let Some(c) = crate::util::find_mut::<VkImageCompressionPropertiesEXT>((*pLayout).pNext) {
                uncompressed(c);
            }
        }
    }
}
