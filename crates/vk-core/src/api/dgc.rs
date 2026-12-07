//! `VK_EXT_device_generated_commands`.

use vk_types::*;

use super::{cmd_of, put};
use crate::command::Cmd;
use crate::dgc::{self, CommandsLayout, ExecutionSet, Generated};
use crate::pipeline::Pipeline;
use crate::shader_object::ShaderObject;
use crate::util::{find, slice};

pub unsafe extern "system" fn vkCreateIndirectCommandsLayoutEXT(
    device: VkDevice,
    pCreateInfo: *const VkIndirectCommandsLayoutCreateInfoEXT,
    pAllocator: *const VkAllocationCallbacks,
    pIndirectCommandsLayout: *mut VkIndirectCommandsLayoutEXT,
) -> VkResult {
    // SAFETY: a valid create info whose token array and token data are readable.
    unsafe {
        match CommandsLayout::create(&*pCreateInfo) {
            Ok(layout) => {
                put(pIndirectCommandsLayout, layout.into_vk());
                VK_SUCCESS
            }
            Err(e) => {
                put(pIndirectCommandsLayout, VkIndirectCommandsLayoutEXT(0));
                e
            }
        }
    }
}

pub unsafe extern "system" fn vkDestroyIndirectCommandsLayoutEXT(device: VkDevice, indirectCommandsLayout: VkIndirectCommandsLayoutEXT, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreateIndirectCommandsLayoutEXT (or null).
    unsafe { CommandsLayout::destroy_vk(indirectCommandsLayout) }
}

pub unsafe extern "system" fn vkCreateIndirectExecutionSetEXT(
    device: VkDevice,
    pCreateInfo: *const VkIndirectExecutionSetCreateInfoEXT,
    pAllocator: *const VkAllocationCallbacks,
    pIndirectExecutionSet: *mut VkIndirectExecutionSetEXT,
) -> VkResult {
    // SAFETY: a valid create info whose info is that of its type.
    unsafe {
        match ExecutionSet::create(&*pCreateInfo) {
            Ok(set) => {
                put(pIndirectExecutionSet, set.into_vk());
                VK_SUCCESS
            }
            Err(e) => {
                put(pIndirectExecutionSet, VkIndirectExecutionSetEXT(0));
                e
            }
        }
    }
}

pub unsafe extern "system" fn vkDestroyIndirectExecutionSetEXT(device: VkDevice, indirectExecutionSet: VkIndirectExecutionSetEXT, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreateIndirectExecutionSetEXT (or null).
    unsafe { ExecutionSet::destroy_vk(indirectExecutionSet) }
}

pub unsafe extern "system" fn vkUpdateIndirectExecutionSetPipelineEXT(
    device: VkDevice,
    indirectExecutionSet: VkIndirectExecutionSetEXT,
    executionSetWriteCount: u32,
    pExecutionSetWrites: *const VkWriteIndirectExecutionSetPipelineEXT,
) {
    // SAFETY: a live set and writes of live pipelines.
    unsafe {
        let set = ExecutionSet::from_vk(indirectExecutionSet);
        for w in slice(pExecutionSetWrites, executionSetWriteCount) {
            set.set_pipeline(w.index, Pipeline::arc_from_vk(w.pipeline));
        }
    }
}

pub unsafe extern "system" fn vkUpdateIndirectExecutionSetShaderEXT(
    device: VkDevice,
    indirectExecutionSet: VkIndirectExecutionSetEXT,
    executionSetWriteCount: u32,
    pExecutionSetWrites: *const VkWriteIndirectExecutionSetShaderEXT,
) {
    // SAFETY: a live set and writes of live shader objects.
    unsafe {
        let set = ExecutionSet::from_vk(indirectExecutionSet);
        for w in slice(pExecutionSetWrites, executionSetWriteCount) {
            set.set_shader(w.index, ShaderObject::arc_from_vk(w.shader));
        }
    }
}

pub unsafe extern "system" fn vkGetGeneratedCommandsMemoryRequirementsEXT(device: VkDevice, pInfo: *const VkGeneratedCommandsMemoryRequirementsInfoEXT, pMemoryRequirements: *mut VkMemoryRequirements2) {
    // SAFETY: a valid info and an output.
    unsafe {
        let i = &*pInfo;
        (*pMemoryRequirements).memoryRequirements = dgc::memory_requirements(i.maxSequenceCount, i.maxDrawCount);
    }
}

/// Nothing is prepared ahead: the sequences are read where they are when they run.
pub unsafe extern "system" fn vkCmdPreprocessGeneratedCommandsEXT(commandBuffer: VkCommandBuffer, pGeneratedCommandsInfo: *const VkGeneratedCommandsInfoEXT, stateCommandBuffer: VkCommandBuffer) {}

pub unsafe extern "system" fn vkCmdExecuteGeneratedCommandsEXT(commandBuffer: VkCommandBuffer, isPreprocessed: VkBool32, pGeneratedCommandsInfo: *const VkGeneratedCommandsInfoEXT) {
    // SAFETY: a recording command buffer and a valid info with the structures of its chain.
    unsafe {
        let i = &*pGeneratedCommandsInfo;
        let pipeline = find::<VkGeneratedCommandsPipelineInfoEXT>(i.pNext).filter(|p| p.pipeline.0 != 0).map(|p| Pipeline::arc_from_vk(p.pipeline));
        let shaders = find::<VkGeneratedCommandsShaderInfoEXT>(i.pNext)
            .map(|s| slice(s.pShaders, s.shaderCount).iter().map(|&h| ShaderObject::arc_from_vk(h)).collect())
            .unwrap_or_default();
        cmd_of(commandBuffer).record(Cmd::ExecuteGenerated(Box::new(Generated {
            layout: CommandsLayout::arc_from_vk(i.indirectCommandsLayout),
            set: (i.indirectExecutionSet.0 != 0).then(|| ExecutionSet::arc_from_vk(i.indirectExecutionSet)),
            pipeline,
            shaders,
            address: i.indirectAddress,
            size: i.indirectAddressSize,
            max_sequences: i.maxSequenceCount,
            count_address: i.sequenceCountAddress,
        })));
    }
}
