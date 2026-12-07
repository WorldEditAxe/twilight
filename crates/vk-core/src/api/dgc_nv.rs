//! `VK_NV_device_generated_commands` and `VK_NV_device_generated_commands_compute`.

use vk_types::*;

use super::{cmd_of, device_of, put};
use crate::command::Cmd;
use crate::dgc_nv::{self, Generated, Layout, Stream};
use crate::pipeline::Pipeline;
use crate::resource::Buffer;
use crate::util::slice;

pub unsafe extern "system" fn vkCreateIndirectCommandsLayoutNV(
    device: VkDevice,
    pCreateInfo: *const VkIndirectCommandsLayoutCreateInfoNV,
    pAllocator: *const VkAllocationCallbacks,
    pIndirectCommandsLayout: *mut VkIndirectCommandsLayoutNV,
) -> VkResult {
    // SAFETY: a valid create info whose token array and their index type arrays are readable.
    unsafe {
        match Layout::create(&*pCreateInfo) {
            Ok(layout) => {
                put(pIndirectCommandsLayout, layout.into_vk());
                VK_SUCCESS
            }
            Err(e) => {
                put(pIndirectCommandsLayout, VkIndirectCommandsLayoutNV(0));
                e
            }
        }
    }
}

pub unsafe extern "system" fn vkDestroyIndirectCommandsLayoutNV(device: VkDevice, indirectCommandsLayout: VkIndirectCommandsLayoutNV, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreateIndirectCommandsLayoutNV (or null).
    unsafe { Layout::destroy_vk(indirectCommandsLayout) }
}

pub unsafe extern "system" fn vkGetGeneratedCommandsMemoryRequirementsNV(device: VkDevice, pInfo: *const VkGeneratedCommandsMemoryRequirementsInfoNV, pMemoryRequirements: *mut VkMemoryRequirements2) {
    // SAFETY: a valid info and an output.
    unsafe { (*pMemoryRequirements).memoryRequirements = dgc_nv::memory_requirements((*pInfo).maxSequencesCount) }
}

/// Nothing is prepared ahead: the sequences are read where they are when they run.
pub unsafe extern "system" fn vkCmdPreprocessGeneratedCommandsNV(commandBuffer: VkCommandBuffer, pGeneratedCommandsInfo: *const VkGeneratedCommandsInfoNV) {}

pub unsafe extern "system" fn vkCmdExecuteGeneratedCommandsNV(commandBuffer: VkCommandBuffer, isPreprocessed: VkBool32, pGeneratedCommandsInfo: *const VkGeneratedCommandsInfoNV) {
    // SAFETY: a recording command buffer and a valid info.
    unsafe {
        let i = &*pGeneratedCommandsInfo;
        let buffer = |b: VkBuffer, offset: u64| (b.0 != 0).then(|| (Buffer::arc_from_vk(b), offset));
        cmd_of(commandBuffer).record(Cmd::ExecuteGeneratedNv(Box::new(Generated {
            layout: Layout::arc_from_vk(i.indirectCommandsLayout),
            pipeline: (i.pipeline.0 != 0).then(|| Pipeline::arc_from_vk(i.pipeline)),
            streams: slice(i.pStreams, i.streamCount).iter().map(|s| Stream { buffer: Buffer::arc_from_vk(s.buffer), offset: s.offset }).collect(),
            sequences: i.sequencesCount,
            count: buffer(i.sequencesCountBuffer, i.sequencesCountOffset),
            indices: buffer(i.sequencesIndexBuffer, i.sequencesIndexOffset),
        })));
    }
}

pub unsafe extern "system" fn vkCmdBindPipelineShaderGroupNV(commandBuffer: VkCommandBuffer, pipelineBindPoint: VkPipelineBindPoint, pipeline: VkPipeline, groupIndex: u32) {
    // SAFETY: a recording command buffer and a live graphics pipeline.
    unsafe {
        let p = Pipeline::arc_from_vk(pipeline);
        if let Some(group) = p.dev.generated_nv.group(&p, groupIndex) {
            cmd_of(commandBuffer).record(Cmd::BindPipeline(group.into()));
        }
    }
}

pub unsafe extern "system" fn vkGetPipelineIndirectMemoryRequirementsNV(device: VkDevice, pCreateInfo: *const VkComputePipelineCreateInfo, pMemoryRequirements: *mut VkMemoryRequirements2) {
    // SAFETY: an output structure.
    unsafe { (*pMemoryRequirements).memoryRequirements = dgc_nv::pipeline_memory_requirements() }
}

pub unsafe extern "system" fn vkGetPipelineIndirectDeviceAddressNV(device: VkDevice, pInfo: *const VkPipelineIndirectDeviceAddressInfoNV) -> VkDeviceAddress {
    // SAFETY: a valid info naming a live pipeline.
    unsafe { device_of(device).generated_nv.address_of(&Pipeline::arc_from_vk((*pInfo).pipeline)) }
}

/// The pipelines are named by addresses of their own: the memory the application keeps for them is not written.
pub unsafe extern "system" fn vkCmdUpdatePipelineIndirectBufferNV(commandBuffer: VkCommandBuffer, pipelineBindPoint: VkPipelineBindPoint, pipeline: VkPipeline) {}
