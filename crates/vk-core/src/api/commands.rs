//! Command pools, command buffers and the `vkCmd*` recording commands.
//!
//! Recording only appends to the buffer's list; nothing touches the GPU until the buffer is submitted
//! (see [`crate::exec`]). Barriers, layouts and `vkCmdWaitEvents` are no-ops: the commands of all queues execute in
//! submission order on one WebGPU queue, and WebGPU tracks resource hazards itself.

use std::ffi::c_void;

use vk_types::*;

use super::{cmd_of, device_of, put};
use crate::command::{Cmd, CommandBuffer, CommandPool, DynCmd};
use crate::descriptor::DescriptorSet;
use crate::handle::Dispatchable;
use crate::pipeline::{Pipeline, PipelineLayout};
use crate::query::QueryPool;
use crate::renderpass::{Framebuffer, RenderPass, Rendering};
use crate::resource::{Buffer, Image, ImageView};
use crate::sync::Event;
use crate::util::{find, lock, slice};

pub unsafe extern "system" fn vkCreateCommandPool(
    device: VkDevice,
    pCreateInfo: *const VkCommandPoolCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pCommandPool: *mut VkCommandPool,
) -> VkResult {
    // SAFETY: valid handles.
    unsafe {
        let ci = &*pCreateInfo;
        if ci.queueFamilyIndex >= 3 {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        put(pCommandPool, CommandPool::new(device_of(device), ci.flags, ci.queueFamilyIndex).into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroyCommandPool(device: VkDevice, commandPool: VkCommandPool, pAllocator: *const VkAllocationCallbacks) {
    if commandPool.0 == 0 {
        return;
    }
    // SAFETY: a handle made by vkCreateCommandPool; its buffers die with it.
    unsafe {
        for h in std::mem::take(&mut *lock(&CommandPool::from_vk(commandPool).buffers)) {
            Dispatchable::<CommandBuffer>::free(h as *mut c_void);
        }
        CommandPool::destroy_vk(commandPool);
    }
}

pub unsafe extern "system" fn vkResetCommandPool(device: VkDevice, commandPool: VkCommandPool, flags: VkCommandPoolResetFlags) -> VkResult {
    // SAFETY: a live pool handle whose buffers are live.
    unsafe {
        for &h in lock(&CommandPool::from_vk(commandPool).buffers).iter() {
            cmd_of(VkCommandBuffer(h as *mut c_void)).reset();
        }
    }
    VK_SUCCESS
}

pub unsafe extern "system" fn vkTrimCommandPool(device: VkDevice, commandPool: VkCommandPool, flags: VkCommandPoolTrimFlags) {}

pub unsafe extern "system" fn vkAllocateCommandBuffers(
    device: VkDevice,
    pAllocateInfo: *const VkCommandBufferAllocateInfo,
    pCommandBuffers: *mut VkCommandBuffer,
) -> VkResult {
    // SAFETY: valid handles and output array.
    unsafe {
        let i = &*pAllocateInfo;
        let pool = CommandPool::arc_from_vk(i.commandPool);
        let mut handles = lock(&pool.buffers);
        for n in 0..i.commandBufferCount as usize {
            let h = Dispatchable::<CommandBuffer>::alloc(CommandBuffer::new(&pool, i.level));
            handles.push(h as usize);
            pCommandBuffers.add(n).write(VkCommandBuffer(h));
        }
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkFreeCommandBuffers(
    device: VkDevice,
    commandPool: VkCommandPool,
    commandBufferCount: u32,
    pCommandBuffers: *const VkCommandBuffer,
) {
    // SAFETY: valid handles made by vkAllocateCommandBuffers.
    unsafe {
        let pool = CommandPool::from_vk(commandPool);
        let mut handles = lock(&pool.buffers);
        for &cb in slice(pCommandBuffers, commandBufferCount) {
            if cb.0.is_null() {
                continue;
            }
            handles.retain(|&h| h != cb.0 as usize);
            Dispatchable::<CommandBuffer>::free(cb.0);
        }
    }
}

pub unsafe extern "system" fn vkBeginCommandBuffer(commandBuffer: VkCommandBuffer, pBeginInfo: *const VkCommandBufferBeginInfo) -> VkResult {
    // SAFETY: valid handles; the begin info of a secondary command buffer names its inheritance info.
    unsafe {
        let (cb, info) = (cmd_of(commandBuffer), &*pBeginInfo);
        let r = cb.begin(info.flags);
        if r == VK_SUCCESS && cb.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY && !info.pInheritanceInfo.is_null() {
            if let Some(v) = find::<VkCommandBufferInheritanceViewportScissorInfoNV>((*info.pInheritanceInfo).pNext).filter(|v| v.viewportScissor2D != 0) {
                cb.record(Cmd::InheritViewportScissor { count: v.viewportDepthCount });
            }
        }
        r
    }
}

pub unsafe extern "system" fn vkEndCommandBuffer(commandBuffer: VkCommandBuffer) -> VkResult {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).end() }
}

pub unsafe extern "system" fn vkResetCommandBuffer(commandBuffer: VkCommandBuffer, flags: VkCommandBufferResetFlags) -> VkResult {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).reset() }
}

pub unsafe extern "system" fn vkCmdBindPipeline(commandBuffer: VkCommandBuffer, pipelineBindPoint: VkPipelineBindPoint, pipeline: VkPipeline) {
    // SAFETY: valid handles.
    // (A plain push: the pipeline is named, not referenced, see `Held`.)
    unsafe { cmd_of(commandBuffer).record(Cmd::BindPipeline(crate::command::Held::handle(Pipeline::from_vk(pipeline)))) }
}

pub unsafe extern "system" fn vkCmdSetViewport(commandBuffer: VkCommandBuffer, firstViewport: u32, viewportCount: u32, pViewports: *const VkViewport) {
    // SAFETY: valid handles and array.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetViewport { first: firstViewport, viewports: slice(pViewports, viewportCount).to_vec(), with_count: false }) }
}

pub unsafe extern "system" fn vkCmdSetScissor(commandBuffer: VkCommandBuffer, firstScissor: u32, scissorCount: u32, pScissors: *const VkRect2D) {
    // SAFETY: valid handles and array.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetScissor { first: firstScissor, scissors: slice(pScissors, scissorCount).to_vec(), with_count: false }) }
}

pub unsafe extern "system" fn vkCmdSetLineWidth(commandBuffer: VkCommandBuffer, lineWidth: f32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetLineWidth(lineWidth)) }
}

pub unsafe extern "system" fn vkCmdSetDepthBias(
    commandBuffer: VkCommandBuffer,
    depthBiasConstantFactor: f32,
    depthBiasClamp: f32,
    depthBiasSlopeFactor: f32,
) {
    // SAFETY: a live command buffer.
    unsafe {
        cmd_of(commandBuffer).record(Cmd::SetDepthBias { constant: depthBiasConstantFactor, clamp: depthBiasClamp, slope: depthBiasSlopeFactor, representation: None })
    }
}

pub unsafe extern "system" fn vkCmdSetDepthBias2EXT(commandBuffer: VkCommandBuffer, pDepthBiasInfo: *const VkDepthBiasInfoEXT) {
    // SAFETY: a live command buffer and a valid info structure.
    unsafe {
        let i = &*pDepthBiasInfo;
        let representation = find::<VkDepthBiasRepresentationInfoEXT>(i.pNext).map(crate::formats::BiasRepr::of);
        cmd_of(commandBuffer).record(Cmd::SetDepthBias { constant: i.depthBiasConstantFactor, clamp: i.depthBiasClamp, slope: i.depthBiasSlopeFactor, representation })
    }
}

pub unsafe extern "system" fn vkCmdSetBlendConstants(commandBuffer: VkCommandBuffer, blendConstants: *const f32) {
    // SAFETY: four floats.
    unsafe {
        let c = std::slice::from_raw_parts(blendConstants, 4);
        cmd_of(commandBuffer).record(Cmd::SetBlendConstants([c[0], c[1], c[2], c[3]]));
    }
}

pub unsafe extern "system" fn vkCmdSetDepthBounds(commandBuffer: VkCommandBuffer, minDepthBounds: f32, maxDepthBounds: f32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::DepthBounds(minDepthBounds, maxDepthBounds))) }
}

pub unsafe extern "system" fn vkCmdSetStencilCompareMask(commandBuffer: VkCommandBuffer, faceMask: VkStencilFaceFlags, compareMask: u32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetStencilCompareMask { faces: faceMask, value: compareMask }) }
}

pub unsafe extern "system" fn vkCmdSetStencilWriteMask(commandBuffer: VkCommandBuffer, faceMask: VkStencilFaceFlags, writeMask: u32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetStencilWriteMask { faces: faceMask, value: writeMask }) }
}

pub unsafe extern "system" fn vkCmdSetStencilReference(commandBuffer: VkCommandBuffer, faceMask: VkStencilFaceFlags, reference: u32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetStencilReference { faces: faceMask, value: reference }) }
}

pub unsafe extern "system" fn vkCmdBindDescriptorSets(
    commandBuffer: VkCommandBuffer,
    pipelineBindPoint: VkPipelineBindPoint,
    layout: VkPipelineLayout,
    firstSet: u32,
    descriptorSetCount: u32,
    pDescriptorSets: *const VkDescriptorSet,
    dynamicOffsetCount: u32,
    pDynamicOffsets: *const u32,
) {
    // SAFETY: valid handles and arrays.
    unsafe {
        cmd_of(commandBuffer).record_bind_sets(
            PipelineLayout::arc_from_vk(layout),
            pipelineBindPoint,
            firstSet,
            slice(pDescriptorSets, descriptorSetCount).iter().map(|&s| (s.0 != 0).then(|| DescriptorSet::arc_from_vk(s))),
            slice(pDynamicOffsets, dynamicOffsetCount),
        );
    }
}

pub unsafe extern "system" fn vkCmdBeginConditionalRenderingEXT(commandBuffer: VkCommandBuffer, pConditionalRenderingBegin: *const VkConditionalRenderingBeginInfoEXT) {
    // SAFETY: valid handles and info structure.
    unsafe {
        let Some(info) = pConditionalRenderingBegin.as_ref() else { return };
        let buffer = Buffer::arc_from_vk(info.buffer);
        let inverted = info.flags & VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT != 0;
        cmd_of(commandBuffer).record(Cmd::BeginConditional { buffer, offset: info.offset, inverted })
    }
}

pub unsafe extern "system" fn vkCmdEndConditionalRenderingEXT(commandBuffer: VkCommandBuffer) {
    // SAFETY: a valid command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::EndConditional) }
}

pub unsafe extern "system" fn vkCmdBindIndexBuffer(commandBuffer: VkCommandBuffer, buffer: VkBuffer, offset: VkDeviceSize, indexType: VkIndexType) {
    // SAFETY: valid handles.
    unsafe {
        let buffer = (buffer.0 != 0).then(|| Buffer::arc_from_vk(buffer));
        cmd_of(commandBuffer).record(Cmd::BindIndexBuffer { buffer, offset, size: VK_WHOLE_SIZE, index_type: indexType })
    }
}

pub unsafe extern "system" fn vkCmdBindVertexBuffers(
    commandBuffer: VkCommandBuffer,
    firstBinding: u32,
    bindingCount: u32,
    pBuffers: *const VkBuffer,
    pOffsets: *const VkDeviceSize,
) {
    // SAFETY: valid handles and arrays.
    unsafe {
        let offsets = slice(pOffsets, bindingCount);
        let buffers = slice(pBuffers, bindingCount).iter().zip(offsets).map(|(&b, &o)| (b.0 != 0).then(|| (Buffer::arc_from_vk(b), o)));
        cmd_of(commandBuffer).record_vertex_buffers(firstBinding, buffers);
    }
}

pub unsafe extern "system" fn vkCmdDraw(commandBuffer: VkCommandBuffer, vertexCount: u32, instanceCount: u32, firstVertex: u32, firstInstance: u32) {
    // SAFETY: a live command buffer.
    unsafe {
        cmd_of(commandBuffer).record(Cmd::Draw { vertex_count: vertexCount, instance_count: instanceCount, first_vertex: firstVertex, first_instance: firstInstance })
    }
}

pub unsafe extern "system" fn vkCmdDrawMultiEXT(
    commandBuffer: VkCommandBuffer,
    drawCount: u32,
    pVertexInfo: *const VkMultiDrawInfoEXT,
    instanceCount: u32,
    firstInstance: u32,
    stride: u32,
) {
    // SAFETY: a live command buffer and `drawCount` infos `stride` bytes apart (0: tightly packed).
    unsafe {
        let step = if stride == 0 { std::mem::size_of::<VkMultiDrawInfoEXT>() } else { stride as usize };
        let cmd = cmd_of(commandBuffer);
        for i in 0..drawCount as usize {
            let d = &*((pVertexInfo as *const u8).add(i * step) as *const VkMultiDrawInfoEXT);
            cmd.record(Cmd::DrawId(i as u32));
            cmd.record(Cmd::Draw { vertex_count: d.vertexCount, instance_count: instanceCount, first_vertex: d.firstVertex, first_instance: firstInstance });
        }
    }
}

pub unsafe extern "system" fn vkCmdDrawMultiIndexedEXT(
    commandBuffer: VkCommandBuffer,
    drawCount: u32,
    pIndexInfo: *const VkMultiDrawIndexedInfoEXT,
    instanceCount: u32,
    firstInstance: u32,
    stride: u32,
    pVertexOffset: *const i32,
) {
    // SAFETY: a live command buffer and `drawCount` infos `stride` bytes apart (0: tightly packed).
    unsafe {
        let step = if stride == 0 { std::mem::size_of::<VkMultiDrawIndexedInfoEXT>() } else { stride as usize };
        let cmd = cmd_of(commandBuffer);
        for i in 0..drawCount as usize {
            let d = &*((pIndexInfo as *const u8).add(i * step) as *const VkMultiDrawIndexedInfoEXT);
            // One vertex offset for every draw when given, else each draw's own.
            let vertex_offset = pVertexOffset.as_ref().copied().unwrap_or(d.vertexOffset);
            cmd.record(Cmd::DrawId(i as u32));
            cmd.record(Cmd::DrawIndexed { index_count: d.indexCount, instance_count: instanceCount, first_index: d.firstIndex, vertex_offset, first_instance: firstInstance });
        }
    }
}

pub unsafe extern "system" fn vkCmdDrawIndexed(
    commandBuffer: VkCommandBuffer,
    indexCount: u32,
    instanceCount: u32,
    firstIndex: u32,
    vertexOffset: i32,
    firstInstance: u32,
) {
    // SAFETY: a live command buffer.
    unsafe {
        cmd_of(commandBuffer).record(Cmd::DrawIndexed {
            index_count: indexCount,
            instance_count: instanceCount,
            first_index: firstIndex,
            vertex_offset: vertexOffset,
            first_instance: firstInstance,
        })
    }
}

pub unsafe extern "system" fn vkCmdDrawIndirect(
    commandBuffer: VkCommandBuffer,
    buffer: VkBuffer,
    offset: VkDeviceSize,
    drawCount: u32,
    stride: u32,
) {
    // SAFETY: valid handles.
    unsafe { cmd_of(commandBuffer).record(Cmd::DrawIndirect { buffer: Buffer::arc_from_vk(buffer), offset, draw_count: drawCount, stride }) }
}

pub unsafe extern "system" fn vkCmdDrawIndexedIndirect(
    commandBuffer: VkCommandBuffer,
    buffer: VkBuffer,
    offset: VkDeviceSize,
    drawCount: u32,
    stride: u32,
) {
    // SAFETY: valid handles.
    unsafe {
        cmd_of(commandBuffer).record(Cmd::DrawIndexedIndirect { buffer: Buffer::arc_from_vk(buffer), offset, draw_count: drawCount, stride })
    }
}

pub unsafe extern "system" fn vkCmdDrawIndirectCount(
    commandBuffer: VkCommandBuffer,
    buffer: VkBuffer,
    offset: VkDeviceSize,
    countBuffer: VkBuffer,
    countBufferOffset: VkDeviceSize,
    maxDrawCount: u32,
    stride: u32,
) {
    // SAFETY: valid handles.
    unsafe { draw_indirect_count(commandBuffer, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride, false) }
}

pub unsafe extern "system" fn vkCmdDrawIndexedIndirectCount(
    commandBuffer: VkCommandBuffer,
    buffer: VkBuffer,
    offset: VkDeviceSize,
    countBuffer: VkBuffer,
    countBufferOffset: VkDeviceSize,
    maxDrawCount: u32,
    stride: u32,
) {
    // SAFETY: valid handles.
    unsafe { draw_indirect_count(commandBuffer, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride, true) }
}

#[allow(clippy::too_many_arguments)]
unsafe fn draw_indirect_count(
    commandBuffer: VkCommandBuffer,
    buffer: VkBuffer,
    offset: VkDeviceSize,
    countBuffer: VkBuffer,
    countBufferOffset: VkDeviceSize,
    maxDrawCount: u32,
    stride: u32,
    indexed: bool,
) {
    // SAFETY: valid handles.
    unsafe {
        cmd_of(commandBuffer).record(Cmd::DrawIndirectCount {
            buffer: Buffer::arc_from_vk(buffer),
            offset,
            count_buffer: Buffer::arc_from_vk(countBuffer),
            count_offset: countBufferOffset,
            max_draw_count: maxDrawCount,
            stride,
            indexed,
        })
    }
}

pub unsafe extern "system" fn vkCmdDrawMeshTasksEXT(commandBuffer: VkCommandBuffer, groupCountX: u32, groupCountY: u32, groupCountZ: u32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::DrawMeshTasks { groups: [groupCountX, groupCountY, groupCountZ], first: 0 }) }
}

pub unsafe extern "system" fn vkCmdDrawMeshTasksIndirectEXT(commandBuffer: VkCommandBuffer, buffer: VkBuffer, offset: VkDeviceSize, drawCount: u32, stride: u32) {
    // SAFETY: valid handles.
    unsafe { cmd_of(commandBuffer).record(Cmd::DrawMeshTasksIndirect { buffer: Buffer::arc_from_vk(buffer), offset, draw_count: drawCount, stride, nv: false }) }
}

pub unsafe extern "system" fn vkCmdDrawMeshTasksIndirectCountEXT(
    commandBuffer: VkCommandBuffer,
    buffer: VkBuffer,
    offset: VkDeviceSize,
    countBuffer: VkBuffer,
    countBufferOffset: VkDeviceSize,
    maxDrawCount: u32,
    stride: u32,
) {
    // SAFETY: valid handles.
    unsafe {
        cmd_of(commandBuffer).record(Cmd::DrawMeshTasksIndirectCount {
            buffer: Buffer::arc_from_vk(buffer),
            offset,
            count_buffer: Buffer::arc_from_vk(countBuffer),
            count_offset: countBufferOffset,
            max_draw_count: maxDrawCount,
            stride,
            nv: false,
        })
    }
}

pub unsafe extern "system" fn vkCmdDrawMeshTasksNV(commandBuffer: VkCommandBuffer, taskCount: u32, firstTask: u32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::DrawMeshTasks { groups: [taskCount, 1, 1], first: firstTask }) }
}

pub unsafe extern "system" fn vkCmdDrawMeshTasksIndirectNV(commandBuffer: VkCommandBuffer, buffer: VkBuffer, offset: VkDeviceSize, drawCount: u32, stride: u32) {
    // SAFETY: valid handles.
    unsafe { cmd_of(commandBuffer).record(Cmd::DrawMeshTasksIndirect { buffer: Buffer::arc_from_vk(buffer), offset, draw_count: drawCount, stride, nv: true }) }
}

pub unsafe extern "system" fn vkCmdDrawMeshTasksIndirectCountNV(
    commandBuffer: VkCommandBuffer,
    buffer: VkBuffer,
    offset: VkDeviceSize,
    countBuffer: VkBuffer,
    countBufferOffset: VkDeviceSize,
    maxDrawCount: u32,
    stride: u32,
) {
    // SAFETY: valid handles.
    unsafe {
        cmd_of(commandBuffer).record(Cmd::DrawMeshTasksIndirectCount {
            buffer: Buffer::arc_from_vk(buffer),
            offset,
            count_buffer: Buffer::arc_from_vk(countBuffer),
            count_offset: countBufferOffset,
            max_draw_count: maxDrawCount,
            stride,
            nv: true,
        })
    }
}

pub unsafe extern "system" fn vkCmdDispatch(commandBuffer: VkCommandBuffer, groupCountX: u32, groupCountY: u32, groupCountZ: u32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dispatch { base: [0; 3], groups: [groupCountX, groupCountY, groupCountZ] }) }
}

pub unsafe extern "system" fn vkCmdDispatchBase(
    commandBuffer: VkCommandBuffer,
    baseGroupX: u32,
    baseGroupY: u32,
    baseGroupZ: u32,
    groupCountX: u32,
    groupCountY: u32,
    groupCountZ: u32,
) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dispatch { base: [baseGroupX, baseGroupY, baseGroupZ], groups: [groupCountX, groupCountY, groupCountZ] }) }
}

pub unsafe extern "system" fn vkCmdDispatchIndirect(commandBuffer: VkCommandBuffer, buffer: VkBuffer, offset: VkDeviceSize) {
    // SAFETY: valid handles.
    unsafe { cmd_of(commandBuffer).record(Cmd::DispatchIndirect { buffer: Buffer::arc_from_vk(buffer), offset }) }
}

pub unsafe extern "system" fn vkCmdCopyBuffer(
    commandBuffer: VkCommandBuffer,
    srcBuffer: VkBuffer,
    dstBuffer: VkBuffer,
    regionCount: u32,
    pRegions: *const VkBufferCopy,
) {
    // SAFETY: valid handles and arrays.
    unsafe {
        cmd_of(commandBuffer).record(Cmd::CopyBuffer {
            src: Buffer::arc_from_vk(srcBuffer),
            dst: Buffer::arc_from_vk(dstBuffer),
            regions: slice(pRegions, regionCount).to_vec(),
        })
    }
}

pub unsafe extern "system" fn vkCmdCopyImage(
    commandBuffer: VkCommandBuffer,
    srcImage: VkImage,
    srcImageLayout: VkImageLayout,
    dstImage: VkImage,
    dstImageLayout: VkImageLayout,
    regionCount: u32,
    pRegions: *const VkImageCopy,
) {
    // SAFETY: valid handles and arrays.
    unsafe {
        cmd_of(commandBuffer).record(Cmd::CopyImage {
            src: Image::arc_from_vk(srcImage),
            dst: Image::arc_from_vk(dstImage),
            regions: slice(pRegions, regionCount).to_vec(),
        })
    }
}

pub unsafe extern "system" fn vkCmdBlitImage(
    commandBuffer: VkCommandBuffer,
    srcImage: VkImage,
    srcImageLayout: VkImageLayout,
    dstImage: VkImage,
    dstImageLayout: VkImageLayout,
    regionCount: u32,
    pRegions: *const VkImageBlit,
    filter: VkFilter,
) {
    // SAFETY: valid handles and arrays.
    unsafe {
        cmd_of(commandBuffer).record(Cmd::BlitImage {
            src: Image::arc_from_vk(srcImage),
            dst: Image::arc_from_vk(dstImage),
            regions: slice(pRegions, regionCount).to_vec(),
            filter,
        })
    }
}

pub unsafe extern "system" fn vkCmdCopyBufferToImage(
    commandBuffer: VkCommandBuffer,
    srcBuffer: VkBuffer,
    dstImage: VkImage,
    dstImageLayout: VkImageLayout,
    regionCount: u32,
    pRegions: *const VkBufferImageCopy,
) {
    // SAFETY: valid handles and arrays.
    unsafe {
        cmd_of(commandBuffer).record(Cmd::CopyBufferToImage {
            src: Buffer::arc_from_vk(srcBuffer),
            dst: Image::arc_from_vk(dstImage),
            regions: slice(pRegions, regionCount).to_vec(),
        })
    }
}

pub unsafe extern "system" fn vkCmdCopyImageToBuffer(
    commandBuffer: VkCommandBuffer,
    srcImage: VkImage,
    srcImageLayout: VkImageLayout,
    dstBuffer: VkBuffer,
    regionCount: u32,
    pRegions: *const VkBufferImageCopy,
) {
    // SAFETY: valid handles and arrays.
    unsafe {
        cmd_of(commandBuffer).record(Cmd::CopyImageToBuffer {
            src: Image::arc_from_vk(srcImage),
            dst: Buffer::arc_from_vk(dstBuffer),
            regions: slice(pRegions, regionCount).to_vec(),
        })
    }
}

pub unsafe extern "system" fn vkCmdResolveImage(
    commandBuffer: VkCommandBuffer,
    srcImage: VkImage,
    srcImageLayout: VkImageLayout,
    dstImage: VkImage,
    dstImageLayout: VkImageLayout,
    regionCount: u32,
    pRegions: *const VkImageResolve,
) {
    // SAFETY: valid handles and arrays.
    unsafe {
        cmd_of(commandBuffer).record(Cmd::ResolveImage {
            src: Image::arc_from_vk(srcImage),
            dst: Image::arc_from_vk(dstImage),
            regions: slice(pRegions, regionCount).to_vec(),
            mode: Default::default(),
        })
    }
}

pub unsafe extern "system" fn vkCmdUpdateBuffer(
    commandBuffer: VkCommandBuffer,
    dstBuffer: VkBuffer,
    dstOffset: VkDeviceSize,
    dataSize: VkDeviceSize,
    pData: *const c_void,
) {
    // SAFETY: valid handles; `pData` has `dataSize` bytes.
    unsafe {
        let data = std::slice::from_raw_parts(pData as *const u8, dataSize as usize).to_vec();
        cmd_of(commandBuffer).record(Cmd::UpdateBuffer { buffer: Buffer::arc_from_vk(dstBuffer), offset: dstOffset, data });
    }
}

pub unsafe extern "system" fn vkCmdFillBuffer(
    commandBuffer: VkCommandBuffer,
    dstBuffer: VkBuffer,
    dstOffset: VkDeviceSize,
    size: VkDeviceSize,
    data: u32,
) {
    // SAFETY: valid handles.
    unsafe { cmd_of(commandBuffer).record(Cmd::FillBuffer { buffer: Buffer::arc_from_vk(dstBuffer), offset: dstOffset, size, data }) }
}

pub unsafe extern "system" fn vkCmdClearColorImage(
    commandBuffer: VkCommandBuffer,
    image: VkImage,
    imageLayout: VkImageLayout,
    pColor: *const VkClearColorValue,
    rangeCount: u32,
    pRanges: *const VkImageSubresourceRange,
) {
    // SAFETY: valid handles and arrays.
    unsafe {
        cmd_of(commandBuffer).record(Cmd::ClearColorImage { image: Image::arc_from_vk(image), color: *pColor, ranges: slice(pRanges, rangeCount).to_vec() })
    }
}

pub unsafe extern "system" fn vkCmdClearDepthStencilImage(
    commandBuffer: VkCommandBuffer,
    image: VkImage,
    imageLayout: VkImageLayout,
    pDepthStencil: *const VkClearDepthStencilValue,
    rangeCount: u32,
    pRanges: *const VkImageSubresourceRange,
) {
    // SAFETY: valid handles and arrays.
    unsafe {
        cmd_of(commandBuffer).record(Cmd::ClearDepthStencilImage {
            image: Image::arc_from_vk(image),
            value: *pDepthStencil,
            ranges: slice(pRanges, rangeCount).to_vec(),
        })
    }
}

pub unsafe extern "system" fn vkCmdClearAttachments(
    commandBuffer: VkCommandBuffer,
    attachmentCount: u32,
    pAttachments: *const VkClearAttachment,
    rectCount: u32,
    pRects: *const VkClearRect,
) {
    // SAFETY: valid arrays.
    unsafe {
        cmd_of(commandBuffer).record(Cmd::ClearAttachments {
            attachments: slice(pAttachments, attachmentCount).to_vec(),
            rects: slice(pRects, rectCount).to_vec(),
        })
    }
}

pub unsafe extern "system" fn vkCmdPushConstants(
    commandBuffer: VkCommandBuffer,
    layout: VkPipelineLayout,
    stageFlags: VkShaderStageFlags,
    offset: u32,
    size: u32,
    pValues: *const c_void,
) {
    // SAFETY: `pValues` has `size` bytes.
    unsafe {
        cmd_of(commandBuffer).record_push_constants(offset, 0, std::slice::from_raw_parts(pValues as *const u8, size as usize));
    }
}

pub unsafe extern "system" fn vkCmdSetEvent(commandBuffer: VkCommandBuffer, event: VkEvent, stageMask: VkPipelineStageFlags) {
    // SAFETY: valid handles.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetEvent { event: Event::arc_from_vk(event), value: true }) }
}

pub unsafe extern "system" fn vkCmdResetEvent(commandBuffer: VkCommandBuffer, event: VkEvent, stageMask: VkPipelineStageFlags) {
    // SAFETY: valid handles.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetEvent { event: Event::arc_from_vk(event), value: false }) }
}

pub unsafe extern "system" fn vkCmdWaitEvents(
    commandBuffer: VkCommandBuffer,
    eventCount: u32,
    pEvents: *const VkEvent,
    srcStageMask: VkPipelineStageFlags,
    dstStageMask: VkPipelineStageFlags,
    memoryBarrierCount: u32,
    pMemoryBarriers: *const VkMemoryBarrier,
    bufferMemoryBarrierCount: u32,
    pBufferMemoryBarriers: *const VkBufferMemoryBarrier,
    imageMemoryBarrierCount: u32,
    pImageMemoryBarriers: *const VkImageMemoryBarrier,
) {
    // SAFETY: a valid command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Barrier) }
}

pub unsafe extern "system" fn vkCmdPipelineBarrier(
    commandBuffer: VkCommandBuffer,
    srcStageMask: VkPipelineStageFlags,
    dstStageMask: VkPipelineStageFlags,
    dependencyFlags: VkDependencyFlags,
    memoryBarrierCount: u32,
    pMemoryBarriers: *const VkMemoryBarrier,
    bufferMemoryBarrierCount: u32,
    pBufferMemoryBarriers: *const VkBufferMemoryBarrier,
    imageMemoryBarrierCount: u32,
    pImageMemoryBarriers: *const VkImageMemoryBarrier,
) {
    // SAFETY: a valid command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Barrier) }
}

pub unsafe extern "system" fn vkCmdBeginQuery(commandBuffer: VkCommandBuffer, queryPool: VkQueryPool, query: u32, flags: VkQueryControlFlags) {
    // SAFETY: valid handles.
    unsafe { cmd_of(commandBuffer).record(Cmd::BeginQuery { pool: QueryPool::arc_from_vk(queryPool), query, flags }) }
}

pub unsafe extern "system" fn vkCmdEndQuery(commandBuffer: VkCommandBuffer, queryPool: VkQueryPool, query: u32) {
    // SAFETY: valid handles.
    unsafe { cmd_of(commandBuffer).record(Cmd::EndQuery { pool: QueryPool::arc_from_vk(queryPool), query }) }
}

pub unsafe extern "system" fn vkCmdResetQueryPool(commandBuffer: VkCommandBuffer, queryPool: VkQueryPool, firstQuery: u32, queryCount: u32) {
    // SAFETY: valid handles.
    unsafe { cmd_of(commandBuffer).record(Cmd::ResetQueryPool { pool: QueryPool::arc_from_vk(queryPool), first: firstQuery, count: queryCount }) }
}

pub unsafe extern "system" fn vkCmdWriteTimestamp(
    commandBuffer: VkCommandBuffer,
    pipelineStage: VkPipelineStageFlagBits,
    queryPool: VkQueryPool,
    query: u32,
) {
    // SAFETY: valid handles.
    unsafe { cmd_of(commandBuffer).record(Cmd::WriteTimestamp { pool: QueryPool::arc_from_vk(queryPool), query }) }
}

pub unsafe extern "system" fn vkCmdCopyQueryPoolResults(
    commandBuffer: VkCommandBuffer,
    queryPool: VkQueryPool,
    firstQuery: u32,
    queryCount: u32,
    dstBuffer: VkBuffer,
    dstOffset: VkDeviceSize,
    stride: VkDeviceSize,
    flags: VkQueryResultFlags,
) {
    // SAFETY: valid handles.
    unsafe {
        cmd_of(commandBuffer).record(Cmd::CopyQueryPoolResults {
            pool: QueryPool::arc_from_vk(queryPool),
            first: firstQuery,
            count: queryCount,
            dst: Buffer::arc_from_vk(dstBuffer),
            offset: dstOffset,
            stride,
            flags,
        })
    }
}

/// The render area of each view that a begin info's chain gives (`VkMultiviewPerViewRenderAreasRenderPassBeginInfoQCOM`; none: empty).
///
/// # Safety
/// `chain` must be the valid `pNext` chain of a begin info.
unsafe fn per_view_render_areas(chain: *const c_void) -> Vec<VkRect2D> {
    // SAFETY: a valid chain; the structure names `perViewRenderAreaCount` areas.
    unsafe {
        match find::<VkMultiviewPerViewRenderAreasRenderPassBeginInfoQCOM>(chain) {
            Some(a) => slice(a.pPerViewRenderAreas, a.perViewRenderAreaCount).to_vec(),
            None => Vec::new(),
        }
    }
}

/// # Safety
/// `info` must be a valid begin info whose handles are live.
unsafe fn begin_render_pass(commandBuffer: VkCommandBuffer, info: &VkRenderPassBeginInfo) {
    // SAFETY: per the contract above.
    unsafe {
        let views = match find::<VkRenderPassAttachmentBeginInfo>(info.pNext) {
            Some(a) => slice(a.pAttachments, a.attachmentCount).iter().map(|&v| ImageView::arc_from_vk(v)).collect(),
            None => Vec::new(),
        };
        cmd_of(commandBuffer).record(Cmd::BeginRenderPass {
            rp: RenderPass::arc_from_vk(info.renderPass),
            fb: Framebuffer::arc_from_vk(info.framebuffer),
            views,
            area: info.renderArea,
            view_areas: per_view_render_areas(info.pNext),
            clears: slice(info.pClearValues, info.clearValueCount).to_vec(),
        });
    }
}

pub unsafe extern "system" fn vkCmdBeginRenderPass(
    commandBuffer: VkCommandBuffer,
    pRenderPassBegin: *const VkRenderPassBeginInfo,
    contents: VkSubpassContents,
) {
    // SAFETY: valid begin info.
    unsafe { begin_render_pass(commandBuffer, &*pRenderPassBegin) }
}

pub unsafe extern "system" fn vkCmdBeginRenderPass2(
    commandBuffer: VkCommandBuffer,
    pRenderPassBegin: *const VkRenderPassBeginInfo,
    pSubpassBeginInfo: *const VkSubpassBeginInfo,
) {
    // SAFETY: valid begin info.
    unsafe { begin_render_pass(commandBuffer, &*pRenderPassBegin) }
}

pub unsafe extern "system" fn vkCmdNextSubpass(commandBuffer: VkCommandBuffer, contents: VkSubpassContents) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::NextSubpass) }
}

/// The offsets of the fragment density map the end info of a subpass or of a rendering states (`VK_EXT_fragment_density_map_offset`),
/// recorded before the command that ends it.
///
/// # Safety
/// `next` must be the `pNext` chain of a valid end info, and `cb` a live command buffer.
unsafe fn record_density_offsets(cb: &crate::command::CommandBuffer, next: *const std::ffi::c_void) {
    // SAFETY: a valid chain.
    if let Some(o) = unsafe { crate::util::find::<VkRenderPassFragmentDensityMapOffsetEndInfoEXT>(next) } {
        // SAFETY: the count and the pointer are the structure's.
        cb.record(Cmd::FragmentDensityOffsets(unsafe { slice(o.pFragmentDensityOffsets, o.fragmentDensityOffsetCount) }.to_vec()));
    }
}

pub unsafe extern "system" fn vkCmdNextSubpass2(
    commandBuffer: VkCommandBuffer,
    pSubpassBeginInfo: *const VkSubpassBeginInfo,
    pSubpassEndInfo: *const VkSubpassEndInfo,
) {
    // SAFETY: a live command buffer.
    unsafe {
        let cb = cmd_of(commandBuffer);
        if let Some(info) = pSubpassEndInfo.as_ref() {
            record_density_offsets(cb, info.pNext);
        }
        cb.record(Cmd::NextSubpass)
    }
}

pub unsafe extern "system" fn vkCmdEndRenderPass(commandBuffer: VkCommandBuffer) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::EndRenderPass) }
}

pub unsafe extern "system" fn vkCmdEndRenderPass2(commandBuffer: VkCommandBuffer, pSubpassEndInfo: *const VkSubpassEndInfo) {
    // SAFETY: a live command buffer.
    unsafe {
        let cb = cmd_of(commandBuffer);
        if let Some(info) = pSubpassEndInfo.as_ref() {
            record_density_offsets(cb, info.pNext);
        }
        cb.record(Cmd::EndRenderPass)
    }
}

pub unsafe extern "system" fn vkCmdBeginRendering(commandBuffer: VkCommandBuffer, pRenderingInfo: *const VkRenderingInfo) {
    // SAFETY: a valid rendering info whose views are live.
    unsafe {
        let cb = cmd_of(commandBuffer);
        let info = &*pRenderingInfo;
        match Rendering::new(&cb.dev, info) {
            Ok(r) => cb.record(Cmd::BeginRenderPass { rp: r.rp, fb: r.fb, views: r.views, area: info.renderArea, view_areas: per_view_render_areas(info.pNext), clears: r.clears }),
            Err(e) => crate::util::diag(&format!("vkCmdBeginRendering failed: {e}")),
        }
    }
}

/// `VK_EXT_custom_resolve`: the rendering goes on in the subpass of its custom resolve (see [`crate::renderpass::Rendering::new`]).
pub unsafe extern "system" fn vkCmdBeginCustomResolveEXT(commandBuffer: VkCommandBuffer, pBeginCustomResolveInfo: *const VkBeginCustomResolveInfoEXT) {
    let _ = pBeginCustomResolveInfo;
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::NextSubpass) }
}

pub unsafe extern "system" fn vkCmdEndRendering(commandBuffer: VkCommandBuffer) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::EndRenderPass) }
}

// ---- dynamic rendering local read ----

pub unsafe extern "system" fn vkCmdSetRenderingAttachmentLocations(commandBuffer: VkCommandBuffer, pLocationInfo: *const VkRenderingAttachmentLocationInfo) {
    // SAFETY: a live command buffer and a valid location info.
    unsafe {
        let info = &*pLocationInfo;
        cmd_of(commandBuffer).record(Cmd::SetAttachmentLocations(slice(info.pColorAttachmentLocations, info.colorAttachmentCount).to_vec()))
    }
}

/// The input attachments are read through their descriptors (the view bound at the binding the shader's input
/// attachment index names), so the mapping from indices to attachments needs no state of its own.
pub unsafe extern "system" fn vkCmdSetRenderingInputAttachmentIndices(commandBuffer: VkCommandBuffer, pInputAttachmentIndexInfo: *const VkRenderingInputAttachmentIndexInfo) {}

/// `VK_KHR_maintenance10`: `vkCmdEndRendering` with an extensible structure. The only structure it takes is the offsets of the
/// fragment density map (`VK_EXT_fragment_density_map_offset`).
pub unsafe extern "system" fn vkCmdEndRendering2KHR(commandBuffer: VkCommandBuffer, pRenderingEndInfo: *const VkRenderingEndInfoKHR) {
    // SAFETY: a live command buffer.
    unsafe {
        if let Some(info) = pRenderingEndInfo.as_ref() {
            record_density_offsets(cmd_of(commandBuffer), info.pNext);
        }
        vkCmdEndRendering(commandBuffer)
    }
}

// ---- extended dynamic state (Vulkan 1.3) ----

pub unsafe extern "system" fn vkCmdSetCullMode(commandBuffer: VkCommandBuffer, cullMode: VkCullModeFlags) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetCullMode(cullMode)) }
}

pub unsafe extern "system" fn vkCmdSetFrontFace(commandBuffer: VkCommandBuffer, frontFace: VkFrontFace) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetFrontFace(frontFace)) }
}

pub unsafe extern "system" fn vkCmdSetPatchControlPointsEXT(commandBuffer: VkCommandBuffer, patchControlPoints: u32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetPatchControlPoints(patchControlPoints)) }
}

pub unsafe extern "system" fn vkCmdSetTessellationDomainOriginEXT(commandBuffer: VkCommandBuffer, domainOrigin: VkTessellationDomainOrigin) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetTessellationDomainOrigin(domainOrigin)) }
}

pub unsafe extern "system" fn vkCmdSetPrimitiveTopology(commandBuffer: VkCommandBuffer, primitiveTopology: VkPrimitiveTopology) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetPrimitiveTopology(primitiveTopology)) }
}

pub unsafe extern "system" fn vkCmdSetViewportWithCount(commandBuffer: VkCommandBuffer, viewportCount: u32, pViewports: *const VkViewport) {
    // SAFETY: valid handles and array.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetViewport { first: 0, viewports: slice(pViewports, viewportCount).to_vec(), with_count: true }) }
}

pub unsafe extern "system" fn vkCmdSetScissorWithCount(commandBuffer: VkCommandBuffer, scissorCount: u32, pScissors: *const VkRect2D) {
    // SAFETY: valid handles and array.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetScissor { first: 0, scissors: slice(pScissors, scissorCount).to_vec(), with_count: true }) }
}

pub unsafe extern "system" fn vkCmdBindVertexBuffers2(
    commandBuffer: VkCommandBuffer,
    firstBinding: u32,
    bindingCount: u32,
    pBuffers: *const VkBuffer,
    pOffsets: *const VkDeviceSize,
    pSizes: *const VkDeviceSize,
    pStrides: *const VkDeviceSize,
) {
    // SAFETY: valid handles and arrays.
    unsafe {
        let offsets = slice(pOffsets, bindingCount);
        let buffers = slice(pBuffers, bindingCount)
            .iter()
            .zip(offsets)
            .map(|(&b, &o)| (b.0 != 0).then(|| (Buffer::arc_from_vk(b), o)))
            .collect();
        let strides = if pStrides.is_null() { Default::default() } else { slice(pStrides, bindingCount).iter().map(|&s| s as u32).collect() };
        let sizes = if pSizes.is_null() { Default::default() } else { slice(pSizes, bindingCount).iter().copied().collect() };
        cmd_of(commandBuffer).record(Cmd::BindVertexBuffers { first: firstBinding, buffers, strides, sizes });
    }
}

pub unsafe extern "system" fn vkCmdSetDepthTestEnable(commandBuffer: VkCommandBuffer, depthTestEnable: VkBool32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetDepthTestEnable(depthTestEnable != 0)) }
}

pub unsafe extern "system" fn vkCmdSetDepthWriteEnable(commandBuffer: VkCommandBuffer, depthWriteEnable: VkBool32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetDepthWriteEnable(depthWriteEnable != 0)) }
}

pub unsafe extern "system" fn vkCmdSetDepthCompareOp(commandBuffer: VkCommandBuffer, depthCompareOp: VkCompareOp) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetDepthCompareOp(depthCompareOp)) }
}

pub unsafe extern "system" fn vkCmdSetDepthBoundsTestEnable(commandBuffer: VkCommandBuffer, depthBoundsTestEnable: VkBool32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::DepthBoundsTestEnable(depthBoundsTestEnable != 0))) }
}

pub unsafe extern "system" fn vkCmdSetStencilTestEnable(commandBuffer: VkCommandBuffer, stencilTestEnable: VkBool32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetStencilTestEnable(stencilTestEnable != 0)) }
}

pub unsafe extern "system" fn vkCmdSetStencilOp(
    commandBuffer: VkCommandBuffer,
    faceMask: VkStencilFaceFlags,
    failOp: VkStencilOp,
    passOp: VkStencilOp,
    depthFailOp: VkStencilOp,
    compareOp: VkCompareOp,
) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetStencilOp { faces: faceMask, fail: failOp, pass: passOp, depth_fail: depthFailOp, compare: compareOp }) }
}

pub unsafe extern "system" fn vkCmdSetRasterizerDiscardEnable(commandBuffer: VkCommandBuffer, rasterizerDiscardEnable: VkBool32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetRasterizerDiscardEnable(rasterizerDiscardEnable != 0)) }
}

pub unsafe extern "system" fn vkCmdSetDepthBiasEnable(commandBuffer: VkCommandBuffer, depthBiasEnable: VkBool32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetDepthBiasEnable(depthBiasEnable != 0)) }
}

pub unsafe extern "system" fn vkCmdSetLogicOpEXT(commandBuffer: VkCommandBuffer, logicOp: VkLogicOp) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::LogicOp(logicOp))) }
}

pub unsafe extern "system" fn vkCmdSetLogicOpEnableEXT(commandBuffer: VkCommandBuffer, logicOpEnable: VkBool32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::LogicOpEnable(logicOpEnable != 0))) }
}

pub unsafe extern "system" fn vkCmdSetDepthClampEnableEXT(commandBuffer: VkCommandBuffer, depthClampEnable: VkBool32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::DepthClampEnable(depthClampEnable != 0))) }
}

pub unsafe extern "system" fn vkCmdSetDepthClipEnableEXT(commandBuffer: VkCommandBuffer, depthClipEnable: VkBool32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::DepthClipEnable(depthClipEnable != 0))) }
}

pub unsafe extern "system" fn vkCmdSetPolygonModeEXT(commandBuffer: VkCommandBuffer, polygonMode: VkPolygonMode) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::PolygonMode(polygonMode))) }
}

pub unsafe extern "system" fn vkCmdSetRasterizationSamplesEXT(commandBuffer: VkCommandBuffer, rasterizationSamples: VkSampleCountFlagBits) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::RasterizationSamples(rasterizationSamples as u32))) }
}

pub unsafe extern "system" fn vkCmdSetSampleMaskEXT(commandBuffer: VkCommandBuffer, samples: VkSampleCountFlagBits, pSampleMask: *const VkSampleMask) {
    // SAFETY: a live command buffer and a mask of ceil(samples / 32) words.
    unsafe {
        let mask = crate::gfxstate::sample_mask_of(pSampleMask, samples as u32);
        cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::SampleMask(mask)))
    }
}

pub unsafe extern "system" fn vkCmdSetAlphaToCoverageEnableEXT(commandBuffer: VkCommandBuffer, alphaToCoverageEnable: VkBool32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::AlphaToCoverageEnable(alphaToCoverageEnable != 0))) }
}

pub unsafe extern "system" fn vkCmdSetAlphaToOneEnableEXT(commandBuffer: VkCommandBuffer, alphaToOneEnable: VkBool32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::AlphaToOneEnable(alphaToOneEnable != 0))) }
}

pub unsafe extern "system" fn vkCmdSetColorBlendEnableEXT(commandBuffer: VkCommandBuffer, firstAttachment: u32, attachmentCount: u32, pColorBlendEnables: *const VkBool32) {
    // SAFETY: a live command buffer and a valid array.
    unsafe {
        let values = slice(pColorBlendEnables, attachmentCount).iter().map(|&b| b != 0).collect();
        cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::ColorBlendEnable { first: firstAttachment, values }))
    }
}

pub unsafe extern "system" fn vkCmdSetColorBlendEquationEXT(
    commandBuffer: VkCommandBuffer,
    firstAttachment: u32,
    attachmentCount: u32,
    pColorBlendEquations: *const VkColorBlendEquationEXT,
) {
    // SAFETY: a live command buffer and a valid array.
    unsafe {
        let values = slice(pColorBlendEquations, attachmentCount).to_vec();
        cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::ColorBlendEquation { first: firstAttachment, values }))
    }
}

pub unsafe extern "system" fn vkCmdSetColorWriteMaskEXT(commandBuffer: VkCommandBuffer, firstAttachment: u32, attachmentCount: u32, pColorWriteMasks: *const VkColorComponentFlags) {
    // SAFETY: a live command buffer and a valid array.
    unsafe {
        let values = slice(pColorWriteMasks, attachmentCount).to_vec();
        cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::ColorWriteMask { first: firstAttachment, values }))
    }
}

pub unsafe extern "system" fn vkCmdSetColorWriteEnableEXT(commandBuffer: VkCommandBuffer, attachmentCount: u32, pColorWriteEnables: *const VkBool32) {
    // SAFETY: a live command buffer and a valid array.
    unsafe {
        let values = slice(pColorWriteEnables, attachmentCount).iter().map(|&b| b != 0).collect();
        cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::ColorWriteEnable(values)))
    }
}

pub unsafe extern "system" fn vkCmdSetProvokingVertexModeEXT(commandBuffer: VkCommandBuffer, provokingVertexMode: VkProvokingVertexModeEXT) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::ProvokingVertexMode(provokingVertexMode))) }
}

pub unsafe extern "system" fn vkCmdSetRasterizationStreamEXT(commandBuffer: VkCommandBuffer, rasterizationStream: u32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::RasterizationStream(rasterizationStream))) }
}

pub unsafe extern "system" fn vkCmdSetConservativeRasterizationModeEXT(commandBuffer: VkCommandBuffer, conservativeRasterizationMode: VkConservativeRasterizationModeEXT) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::ConservativeRasterizationMode(conservativeRasterizationMode))) }
}

pub unsafe extern "system" fn vkCmdSetExtraPrimitiveOverestimationSizeEXT(commandBuffer: VkCommandBuffer, extraPrimitiveOverestimationSize: f32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::ExtraPrimitiveOverestimationSize(extraPrimitiveOverestimationSize))) }
}

pub unsafe extern "system" fn vkCmdSetSampleLocationsEnableEXT(commandBuffer: VkCommandBuffer, sampleLocationsEnable: VkBool32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::SampleLocationsEnable(sampleLocationsEnable != 0))) }
}

pub unsafe extern "system" fn vkCmdSetSampleLocationsEXT(commandBuffer: VkCommandBuffer, pSampleLocationsInfo: *const VkSampleLocationsInfoEXT) {
    // SAFETY: a live command buffer and a valid info.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::SampleLocations(crate::gfxstate::SampleLocations::of(&*pSampleLocationsInfo)))) }
}

pub unsafe extern "system" fn vkCmdSetColorBlendAdvancedEXT(commandBuffer: VkCommandBuffer, firstAttachment: u32, attachmentCount: u32, pColorBlendAdvanced: *const VkColorBlendAdvancedEXT) {
    // SAFETY: a live command buffer and a valid array.
    unsafe {
        let values = slice(pColorBlendAdvanced, attachmentCount).to_vec();
        cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::ColorBlendAdvanced { first: firstAttachment, values }))
    }
}

pub unsafe extern "system" fn vkCmdSetLineRasterizationModeEXT(commandBuffer: VkCommandBuffer, lineRasterizationMode: VkLineRasterizationMode) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::LineRasterizationMode(lineRasterizationMode))) }
}

pub unsafe extern "system" fn vkCmdSetLineStippleEnableEXT(commandBuffer: VkCommandBuffer, stippledLineEnable: VkBool32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::LineStippleEnable(stippledLineEnable != 0))) }
}

pub unsafe extern "system" fn vkCmdSetDepthClampRangeEXT(commandBuffer: VkCommandBuffer, depthClampMode: VkDepthClampModeEXT, pDepthClampRange: *const VkDepthClampRangeEXT) {
    // SAFETY: a live command buffer; a user-defined mode names a valid range.
    let range = unsafe { pDepthClampRange.as_ref() }.filter(|_| depthClampMode == VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT).map(|r| (r.minDepthClamp, r.maxDepthClamp));
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::DepthClampRange(range))) }
}

pub unsafe extern "system" fn vkCmdSetDiscardRectangleEXT(commandBuffer: VkCommandBuffer, firstDiscardRectangle: u32, discardRectangleCount: u32, pDiscardRectangles: *const VkRect2D) {
    // SAFETY: a live command buffer; the rectangles are valid for the count.
    let rects = unsafe { slice(pDiscardRectangles, discardRectangleCount) }.to_vec();
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::DiscardRectangle { first: firstDiscardRectangle, rects })) }
}

pub unsafe extern "system" fn vkCmdSetDiscardRectangleEnableEXT(commandBuffer: VkCommandBuffer, discardRectangleEnable: VkBool32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::DiscardRectangleEnable(discardRectangleEnable != 0))) }
}

pub unsafe extern "system" fn vkCmdSetDiscardRectangleModeEXT(commandBuffer: VkCommandBuffer, discardRectangleMode: VkDiscardRectangleModeEXT) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::DiscardRectangleMode(discardRectangleMode))) }
}

pub unsafe extern "system" fn vkCmdSetDepthClipNegativeOneToOneEXT(commandBuffer: VkCommandBuffer, negativeOneToOne: VkBool32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::DepthClipNegativeOneToOne(negativeOneToOne != 0))) }
}

pub unsafe extern "system" fn vkCmdSetFragmentShadingRateKHR(
    commandBuffer: VkCommandBuffer,
    pFragmentSize: *const VkExtent2D,
    combinerOps: *const VkFragmentShadingRateCombinerOpKHR,
) {
    // SAFETY: a live command buffer; the size and the two operations are valid per the specification.
    unsafe {
        let size = *pFragmentSize;
        let ops = [*combinerOps, *combinerOps.add(1)];
        cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::FragmentShadingRate(crate::fsr::Rate::new(size, ops))))
    }
}

pub unsafe extern "system" fn vkCmdSetFragmentShadingRateEnumNV(
    commandBuffer: VkCommandBuffer,
    shadingRate: VkFragmentShadingRateNV,
    combinerOps: *const VkFragmentShadingRateCombinerOpKHR,
) {
    // SAFETY: a live command buffer; the two operations are valid per the specification.
    unsafe {
        let ops = [*combinerOps, *combinerOps.add(1)];
        cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::FragmentShadingRate(crate::fsr::Rate::of_enum(shadingRate, ops))))
    }
}

pub unsafe extern "system" fn vkCmdSetViewportWScalingEnableNV(commandBuffer: VkCommandBuffer, viewportWScalingEnable: VkBool32) {
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::ViewportWScalingEnable(viewportWScalingEnable != 0))) }
}

pub unsafe extern "system" fn vkCmdSetViewportWScalingNV(commandBuffer: VkCommandBuffer, firstViewport: u32, viewportCount: u32, pViewportWScalings: *const VkViewportWScalingNV) {
    // SAFETY: a live command buffer; the scalings are valid for the count.
    let scalings = unsafe { slice(pViewportWScalings, viewportCount) }.iter().map(|w| (w.xcoeff, w.ycoeff)).collect();
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::ViewportWScaling { first: firstViewport, scalings })) }
}

pub unsafe extern "system" fn vkCmdSetViewportSwizzleNV(commandBuffer: VkCommandBuffer, firstViewport: u32, viewportCount: u32, pViewportSwizzles: *const VkViewportSwizzleNV) {
    // SAFETY: a live command buffer; the swizzles are valid for the count.
    let words = unsafe { slice(pViewportSwizzles, viewportCount) }.iter().map(crate::gfxstate::swizzle_word).collect();
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::ViewportSwizzle { first: firstViewport, words })) }
}

pub unsafe extern "system" fn vkCmdSetExclusiveScissorNV(commandBuffer: VkCommandBuffer, firstExclusiveScissor: u32, exclusiveScissorCount: u32, pExclusiveScissors: *const VkRect2D) {
    // SAFETY: a live command buffer; the rectangles are valid for the count.
    let rects = unsafe { slice(pExclusiveScissors, exclusiveScissorCount) }.to_vec();
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::ExclusiveScissor { first: firstExclusiveScissor, rects })) }
}

pub unsafe extern "system" fn vkCmdSetExclusiveScissorEnableNV(commandBuffer: VkCommandBuffer, firstExclusiveScissor: u32, exclusiveScissorCount: u32, pExclusiveScissorEnables: *const VkBool32) {
    // SAFETY: a live command buffer; the enables are valid for the count.
    let enables = unsafe { slice(pExclusiveScissorEnables, exclusiveScissorCount) }.iter().map(|&e| e != 0).collect();
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::ExclusiveScissorEnable { first: firstExclusiveScissor, enables })) }
}

// The other NVIDIA-only dynamic states of the extended dynamic state 3 extension: the features that need them are not
// reported, so applications never set them; the commands exist because the extension names them.
pub unsafe extern "system" fn vkCmdSetCoverageToColorEnableNV(commandBuffer: VkCommandBuffer, coverageToColorEnable: VkBool32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::CoverageToColorEnable(coverageToColorEnable != 0))) }
}

pub unsafe extern "system" fn vkCmdSetCoverageToColorLocationNV(commandBuffer: VkCommandBuffer, coverageToColorLocation: u32) {
    // SAFETY: a live command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::CoverageToColorLocation(coverageToColorLocation))) }
}

pub unsafe extern "system" fn vkCmdSetCoverageModulationModeNV(commandBuffer: VkCommandBuffer, coverageModulationMode: VkCoverageModulationModeNV) {}
pub unsafe extern "system" fn vkCmdSetCoverageModulationTableEnableNV(commandBuffer: VkCommandBuffer, coverageModulationTableEnable: VkBool32) {}
pub unsafe extern "system" fn vkCmdSetCoverageModulationTableNV(commandBuffer: VkCommandBuffer, coverageModulationTableCount: u32, pCoverageModulationTable: *const f32) {}
pub unsafe extern "system" fn vkCmdSetShadingRateImageEnableNV(commandBuffer: VkCommandBuffer, shadingRateImageEnable: VkBool32) {}
pub unsafe extern "system" fn vkCmdSetRepresentativeFragmentTestEnableNV(commandBuffer: VkCommandBuffer, representativeFragmentTestEnable: VkBool32) {}
pub unsafe extern "system" fn vkCmdSetCoverageReductionModeNV(commandBuffer: VkCommandBuffer, coverageReductionMode: VkCoverageReductionModeNV) {}

pub unsafe extern "system" fn vkCmdSetVertexInputEXT(
    commandBuffer: VkCommandBuffer,
    vertexBindingDescriptionCount: u32,
    pVertexBindingDescriptions: *const VkVertexInputBindingDescription2EXT,
    vertexAttributeDescriptionCount: u32,
    pVertexAttributeDescriptions: *const VkVertexInputAttributeDescription2EXT,
) {
    // SAFETY: a live command buffer and valid arrays.
    unsafe {
        let described = slice(pVertexBindingDescriptions, vertexBindingDescriptionCount);
        let bindings = described.iter().map(|b| VkVertexInputBindingDescription { binding: b.binding, stride: b.stride, inputRate: b.inputRate }).collect();
        let divisors = described
            .iter()
            .filter(|b| b.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE)
            .map(|b| VkVertexInputBindingDivisorDescription { binding: b.binding, divisor: b.divisor })
            .collect();
        let attributes = slice(pVertexAttributeDescriptions, vertexAttributeDescriptionCount)
            .iter()
            .map(|a| VkVertexInputAttributeDescription { location: a.location, binding: a.binding, format: a.format, offset: a.offset })
            .collect();
        cmd_of(commandBuffer).record(Cmd::Dyn(DynCmd::VertexInput(crate::gfxstate::VertexInput { bindings, attributes, divisors })))
    }
}

/// WebGPU strips always restart at the maximum index: the draws that rewrite their indices (pulled, geometry and fan
/// draws) follow the state.
pub unsafe extern "system" fn vkCmdSetPrimitiveRestartIndexEXT(commandBuffer: VkCommandBuffer, primitiveRestartIndex: u32) {
    // SAFETY: a valid command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetPrimitiveRestartIndex(primitiveRestartIndex)) }
}

/// A draw that samples an image its subpass also renders to reads a copy taken before the draw (see
/// `Exec::plan_image_feedback`), whatever the pipeline or this state says: the feedback loop is always allowed.
pub unsafe extern "system" fn vkCmdSetAttachmentFeedbackLoopEnableEXT(_commandBuffer: VkCommandBuffer, _aspectMask: VkImageAspectFlags) {}

pub unsafe extern "system" fn vkCmdSetPrimitiveRestartEnable(commandBuffer: VkCommandBuffer, primitiveRestartEnable: VkBool32) {
    // SAFETY: a valid command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetPrimitiveRestartEnable(primitiveRestartEnable != 0)) }
}

pub unsafe extern "system" fn vkCmdExecuteCommands(commandBuffer: VkCommandBuffer, commandBufferCount: u32, pCommandBuffers: *const VkCommandBuffer) {
    // SAFETY: valid handles and array.
    unsafe {
        let list: Vec<_> = slice(pCommandBuffers, commandBufferCount).iter().filter_map(|&c| cmd_of(c).recorded()).collect();
        cmd_of(commandBuffer).record(Cmd::ExecuteCommands(list));
    }
}

pub unsafe extern "system" fn vkCmdSetDeviceMask(commandBuffer: VkCommandBuffer, deviceMask: u32) {}
