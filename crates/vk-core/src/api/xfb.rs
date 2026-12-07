//! `VK_EXT_transform_feedback`: the buffers vertex outputs are captured to, and the queries that count the primitives.

use vk_types::*;

use super::cmd_of;
use crate::command::Cmd;
use crate::query::QueryPool;
use crate::resource::Buffer;
use crate::util::slice;

pub unsafe extern "system" fn vkCmdBindTransformFeedbackBuffersEXT(
    commandBuffer: VkCommandBuffer,
    firstBinding: u32,
    bindingCount: u32,
    pBuffers: *const VkBuffer,
    pOffsets: *const VkDeviceSize,
    pSizes: *const VkDeviceSize,
) {
    // SAFETY: valid handles and `bindingCount` elements of each array (the sizes may be absent).
    unsafe {
        let (buffers, offsets) = (slice(pBuffers, bindingCount), slice(pOffsets, bindingCount));
        let sizes = if pSizes.is_null() { &[][..] } else { slice(pSizes, bindingCount) };
        let bound = buffers
            .iter()
            .enumerate()
            .map(|(i, &b)| {
                if b.0 == 0 {
                    return None;
                }
                let buffer = Buffer::arc_from_vk(b);
                let offset = offsets[i];
                let size = match sizes.get(i) {
                    Some(&s) if s != VK_WHOLE_SIZE => s,
                    _ => buffer.size.saturating_sub(offset),
                };
                Some((buffer, offset, size))
            })
            .collect();
        cmd_of(commandBuffer).record(Cmd::BindXfbBuffers { first: firstBinding, buffers: bound });
    }
}

/// The counter buffers of `vkCmdBegin/EndTransformFeedbackEXT` (each may be null).
///
/// # Safety
/// The arrays have `count` elements when not null.
unsafe fn counters(count: u32, buffers: *const VkBuffer, offsets: *const VkDeviceSize) -> Vec<Option<(std::sync::Arc<Buffer>, u64)>> {
    // SAFETY: per the contract above.
    unsafe {
        if buffers.is_null() {
            return vec![None; count as usize];
        }
        slice(buffers, count)
            .iter()
            .enumerate()
            .map(|(i, &b)| (b.0 != 0).then(|| (Buffer::arc_from_vk(b), if offsets.is_null() { 0 } else { slice(offsets, count)[i] })))
            .collect()
    }
}

pub unsafe extern "system" fn vkCmdBeginTransformFeedbackEXT(
    commandBuffer: VkCommandBuffer,
    firstCounterBuffer: u32,
    counterBufferCount: u32,
    pCounterBuffers: *const VkBuffer,
    pCounterBufferOffsets: *const VkDeviceSize,
) {
    // SAFETY: valid handles and arrays.
    unsafe {
        let counters = counters(counterBufferCount, pCounterBuffers, pCounterBufferOffsets);
        cmd_of(commandBuffer).record(Cmd::BeginXfb { first_counter: firstCounterBuffer, counters });
    }
}

pub unsafe extern "system" fn vkCmdEndTransformFeedbackEXT(
    commandBuffer: VkCommandBuffer,
    firstCounterBuffer: u32,
    counterBufferCount: u32,
    pCounterBuffers: *const VkBuffer,
    pCounterBufferOffsets: *const VkDeviceSize,
) {
    // SAFETY: valid handles and arrays.
    unsafe {
        let counters = counters(counterBufferCount, pCounterBuffers, pCounterBufferOffsets);
        cmd_of(commandBuffer).record(Cmd::EndXfb { first_counter: firstCounterBuffer, counters });
    }
}

pub unsafe extern "system" fn vkCmdBeginQueryIndexedEXT(commandBuffer: VkCommandBuffer, queryPool: VkQueryPool, query: u32, flags: VkQueryControlFlags, index: u32) {
    // SAFETY: valid handles.
    unsafe { cmd_of(commandBuffer).record(Cmd::BeginQueryIndexed { pool: QueryPool::arc_from_vk(queryPool), query, index, flags }) }
}

pub unsafe extern "system" fn vkCmdEndQueryIndexedEXT(commandBuffer: VkCommandBuffer, queryPool: VkQueryPool, query: u32, index: u32) {
    // SAFETY: valid handles.
    unsafe { cmd_of(commandBuffer).record(Cmd::EndQueryIndexed { pool: QueryPool::arc_from_vk(queryPool), query, index }) }
}

pub unsafe extern "system" fn vkCmdDrawIndirectByteCountEXT(
    commandBuffer: VkCommandBuffer,
    instanceCount: u32,
    firstInstance: u32,
    counterBuffer: VkBuffer,
    counterBufferOffset: VkDeviceSize,
    counterOffset: u32,
    vertexStride: u32,
) {
    // SAFETY: valid handles.
    unsafe {
        cmd_of(commandBuffer).record(Cmd::DrawByteCount {
            instance_count: instanceCount,
            first_instance: firstInstance,
            counter: Buffer::arc_from_vk(counterBuffer),
            counter_offset: counterBufferOffset,
            counter_value_offset: counterOffset,
            vertex_stride: vertexStride,
        });
    }
}
