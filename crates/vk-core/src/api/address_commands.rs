//! `VK_KHR_device_address_commands` (and the transform feedback and conditional rendering commands of the
//! `VK_EXT_*2` spellings): commands that take device addresses in place of buffers.
//!
//! An address range names bytes of a buffer made with `VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT`
//! ([`crate::device::Device::resolve_address`] finds it), so each command records the buffer command it is a spelling
//! of. A range no buffer holds is a usage error: nothing is recorded, as for any other command with bad handles.

use std::sync::Arc;

use vk_types::*;

use super::cmd_of;
use crate::command::{Cmd, CommandBuffer};
use crate::query::QueryPool;
use crate::resource::{Buffer, Image};
use crate::util::slice;

/// The buffer holding `[address, address + len)` and the offset of `address` in it. A range is the most the command may
/// touch, and applications give the size of the whole buffer for one that starts inside it: when no buffer holds all of
/// it, the buffer holding its first byte is the one.
fn at(cb: &CommandBuffer, address: u64, len: u64) -> Option<(Arc<Buffer>, u64)> {
    cb.dev.resolve_address(address, len).or_else(|| cb.dev.resolve_address(address, 1))
}

/// The same for a range, or `None` for a range that binds nothing (address 0).
fn bound(cb: &CommandBuffer, address: u64, size: u64) -> Option<Option<(Arc<Buffer>, u64)>> {
    if address == 0 {
        return Some(None);
    }
    at(cb, address, size).map(Some)
}

// ---- bindings ----

pub unsafe extern "system" fn vkCmdBindIndexBuffer3KHR(commandBuffer: VkCommandBuffer, pInfo: *const VkBindIndexBuffer3InfoKHR) {
    // SAFETY: a valid command buffer and info.
    unsafe {
        let (cb, i) = (cmd_of(commandBuffer), &*pInfo);
        let Some(found) = bound(cb, i.addressRange.address, i.addressRange.size) else { return };
        let (buffer, offset) = match found {
            Some((buffer, offset)) => (Some(buffer), offset),
            None => (None, 0),
        };
        cb.record(Cmd::BindIndexBuffer { buffer, offset, size: i.addressRange.size, index_type: i.indexType });
    }
}

pub unsafe extern "system" fn vkCmdBindVertexBuffers3KHR(
    commandBuffer: VkCommandBuffer,
    firstBinding: u32,
    bindingCount: u32,
    pBindingInfos: *const VkBindVertexBuffer3InfoKHR,
) {
    // SAFETY: a valid command buffer and `bindingCount` infos.
    unsafe {
        let cb = cmd_of(commandBuffer);
        // (A binding may set its stride and the next not: each is bound on its own.)
        for (n, i) in slice(pBindingInfos, bindingCount).iter().enumerate() {
            let Some(found) = bound(cb, i.addressRange.address, i.addressRange.size) else { continue };
            let strides = if i.setStride != 0 { vec![i.addressRange.stride as u32] } else { Vec::new() };
            cb.record(Cmd::BindVertexBuffers { first: firstBinding + n as u32, buffers: vec![found].into(), strides: strides.into(), sizes: vec![i.addressRange.size].into() });
        }
    }
}

// ---- indirect draws and dispatches ----

unsafe fn draw_indirect(commandBuffer: VkCommandBuffer, i: &VkDrawIndirect2InfoKHR, indexed: bool) {
    // SAFETY: a valid command buffer.
    unsafe {
        let cb = cmd_of(commandBuffer);
        let Some((buffer, offset)) = at(cb, i.addressRange.address, i.addressRange.size) else { return };
        let stride = i.addressRange.stride as u32;
        cb.record(if indexed {
            Cmd::DrawIndexedIndirect { buffer, offset, draw_count: i.drawCount, stride }
        } else {
            Cmd::DrawIndirect { buffer, offset, draw_count: i.drawCount, stride }
        });
    }
}

pub unsafe extern "system" fn vkCmdDrawIndirect2KHR(commandBuffer: VkCommandBuffer, pInfo: *const VkDrawIndirect2InfoKHR) {
    // SAFETY: a valid info.
    unsafe { draw_indirect(commandBuffer, &*pInfo, false) }
}

pub unsafe extern "system" fn vkCmdDrawIndexedIndirect2KHR(commandBuffer: VkCommandBuffer, pInfo: *const VkDrawIndirect2InfoKHR) {
    // SAFETY: a valid info.
    unsafe { draw_indirect(commandBuffer, &*pInfo, true) }
}

unsafe fn draw_indirect_count(commandBuffer: VkCommandBuffer, i: &VkDrawIndirectCount2InfoKHR, indexed: bool) {
    // SAFETY: a valid command buffer.
    unsafe {
        let cb = cmd_of(commandBuffer);
        let Some((buffer, offset)) = at(cb, i.addressRange.address, i.addressRange.size) else { return };
        let Some((count_buffer, count_offset)) = at(cb, i.countAddressRange.address, i.countAddressRange.size.max(4)) else { return };
        cb.record(Cmd::DrawIndirectCount { buffer, offset, count_buffer, count_offset, max_draw_count: i.maxDrawCount, stride: i.addressRange.stride as u32, indexed });
    }
}

pub unsafe extern "system" fn vkCmdDrawMeshTasksIndirect2EXT(commandBuffer: VkCommandBuffer, pInfo: *const VkDrawIndirect2InfoKHR) {
    // SAFETY: a valid info and command buffer.
    unsafe {
        let (cb, i) = (cmd_of(commandBuffer), &*pInfo);
        let Some((buffer, offset)) = at(cb, i.addressRange.address, i.addressRange.size) else { return };
        cb.record(Cmd::DrawMeshTasksIndirect { buffer, offset, draw_count: i.drawCount, stride: i.addressRange.stride as u32, nv: false });
    }
}

pub unsafe extern "system" fn vkCmdDrawMeshTasksIndirectCount2EXT(commandBuffer: VkCommandBuffer, pInfo: *const VkDrawIndirectCount2InfoKHR) {
    // SAFETY: a valid info and command buffer.
    unsafe {
        let (cb, i) = (cmd_of(commandBuffer), &*pInfo);
        let Some((buffer, offset)) = at(cb, i.addressRange.address, i.addressRange.size) else { return };
        let Some((count_buffer, count_offset)) = at(cb, i.countAddressRange.address, i.countAddressRange.size.max(4)) else { return };
        cb.record(Cmd::DrawMeshTasksIndirectCount { buffer, offset, count_buffer, count_offset, max_draw_count: i.maxDrawCount, stride: i.addressRange.stride as u32, nv: false });
    }
}

pub unsafe extern "system" fn vkCmdDrawIndirectCount2KHR(commandBuffer: VkCommandBuffer, pInfo: *const VkDrawIndirectCount2InfoKHR) {
    // SAFETY: a valid info.
    unsafe { draw_indirect_count(commandBuffer, &*pInfo, false) }
}

pub unsafe extern "system" fn vkCmdDrawIndexedIndirectCount2KHR(commandBuffer: VkCommandBuffer, pInfo: *const VkDrawIndirectCount2InfoKHR) {
    // SAFETY: a valid info.
    unsafe { draw_indirect_count(commandBuffer, &*pInfo, true) }
}

pub unsafe extern "system" fn vkCmdDispatchIndirect2KHR(commandBuffer: VkCommandBuffer, pInfo: *const VkDispatchIndirect2InfoKHR) {
    // SAFETY: a valid command buffer and info.
    unsafe {
        let (cb, i) = (cmd_of(commandBuffer), &*pInfo);
        let Some((buffer, offset)) = at(cb, i.addressRange.address, i.addressRange.size) else { return };
        cb.record(Cmd::DispatchIndirect { buffer, offset });
    }
}

// ---- copies, fills and updates ----

pub unsafe extern "system" fn vkCmdCopyMemoryKHR(commandBuffer: VkCommandBuffer, pCopyMemoryInfo: *const VkCopyDeviceMemoryInfoKHR) {
    // SAFETY: a valid command buffer and info.
    unsafe {
        let (cb, i) = (cmd_of(commandBuffer), &*pCopyMemoryInfo);
        // (The two ranges of a region may lie in other buffers than the next region's.)
        for r in slice(i.pRegions, i.regionCount) {
            let size = r.srcRange.size.min(r.dstRange.size);
            let (Some((src, src_offset)), Some((dst, dst_offset))) = (at(cb, r.srcRange.address, size), at(cb, r.dstRange.address, size)) else { continue };
            cb.record(Cmd::CopyBuffer { src, dst, regions: vec![VkBufferCopy { srcOffset: src_offset, dstOffset: dst_offset, size }] });
        }
    }
}

/// The buffer-image copy of a region of a memory-image copy, and the buffer it reads or writes.
fn image_region(cb: &CommandBuffer, r: &VkDeviceMemoryImageCopyKHR) -> Option<(Arc<Buffer>, VkBufferImageCopy)> {
    let (buffer, offset) = at(cb, r.addressRange.address, r.addressRange.size)?;
    Some((
        buffer,
        VkBufferImageCopy {
            bufferOffset: offset,
            bufferRowLength: r.addressRowLength,
            bufferImageHeight: r.addressImageHeight,
            imageSubresource: r.imageSubresource,
            imageOffset: r.imageOffset,
            imageExtent: r.imageExtent,
        },
    ))
}

pub unsafe extern "system" fn vkCmdCopyMemoryToImageKHR(commandBuffer: VkCommandBuffer, pCopyMemoryInfo: *const VkCopyDeviceMemoryImageInfoKHR) {
    // SAFETY: a valid command buffer, image and info.
    unsafe {
        let (cb, i) = (cmd_of(commandBuffer), &*pCopyMemoryInfo);
        let dst = Image::arc_from_vk(i.image);
        for r in slice(i.pRegions, i.regionCount) {
            let Some((src, region)) = image_region(cb, r) else { continue };
            cb.record(Cmd::CopyBufferToImage { src, dst: dst.clone(), regions: vec![region] });
        }
    }
}

pub unsafe extern "system" fn vkCmdCopyImageToMemoryKHR(commandBuffer: VkCommandBuffer, pCopyMemoryInfo: *const VkCopyDeviceMemoryImageInfoKHR) {
    // SAFETY: a valid command buffer, image and info.
    unsafe {
        let (cb, i) = (cmd_of(commandBuffer), &*pCopyMemoryInfo);
        let src = Image::arc_from_vk(i.image);
        for r in slice(i.pRegions, i.regionCount) {
            let Some((dst, region)) = image_region(cb, r) else { continue };
            cb.record(Cmd::CopyImageToBuffer { src: src.clone(), dst, regions: vec![region] });
        }
    }
}

pub unsafe extern "system" fn vkCmdUpdateMemoryKHR(
    commandBuffer: VkCommandBuffer,
    pDstRange: *const VkDeviceAddressRangeKHR,
    dstFlags: VkAddressCommandFlagsKHR,
    dataSize: VkDeviceSize,
    pData: *const std::ffi::c_void,
) {
    // SAFETY: a valid command buffer and range; `pData` has `dataSize` bytes.
    unsafe {
        let (cb, range) = (cmd_of(commandBuffer), &*pDstRange);
        let Some((buffer, offset)) = at(cb, range.address, dataSize) else { return };
        let data = std::slice::from_raw_parts(pData as *const u8, dataSize as usize).to_vec();
        cb.record(Cmd::UpdateBuffer { buffer, offset, data });
    }
}

pub unsafe extern "system" fn vkCmdFillMemoryKHR(commandBuffer: VkCommandBuffer, pDstRange: *const VkDeviceAddressRangeKHR, dstFlags: VkAddressCommandFlagsKHR, data: u32) {
    // SAFETY: a valid command buffer and range.
    unsafe {
        let (cb, range) = (cmd_of(commandBuffer), &*pDstRange);
        let Some((buffer, offset)) = at(cb, range.address, range.size) else { return };
        cb.record(Cmd::FillBuffer { buffer, offset, size: range.size, data });
    }
}

pub unsafe extern "system" fn vkCmdCopyQueryPoolResultsToMemoryKHR(
    commandBuffer: VkCommandBuffer,
    queryPool: VkQueryPool,
    firstQuery: u32,
    queryCount: u32,
    pDstRange: *const VkStridedDeviceAddressRangeKHR,
    dstFlags: VkAddressCommandFlagsKHR,
    queryResultFlags: VkQueryResultFlags,
) {
    // SAFETY: a valid command buffer, pool and range.
    unsafe {
        let (cb, range) = (cmd_of(commandBuffer), &*pDstRange);
        let Some((dst, offset)) = at(cb, range.address, range.size) else { return };
        cb.record(Cmd::CopyQueryPoolResults {
            pool: QueryPool::arc_from_vk(queryPool),
            first: firstQuery,
            count: queryCount,
            dst,
            offset,
            stride: range.stride,
            flags: queryResultFlags,
        });
    }
}

// ---- VK_KHR_copy_memory_indirect ----

pub unsafe extern "system" fn vkCmdCopyMemoryIndirectKHR(commandBuffer: VkCommandBuffer, pCopyMemoryIndirectInfo: *const VkCopyMemoryIndirectInfoKHR) {
    // SAFETY: a valid command buffer and info.
    unsafe {
        let (cb, i) = (cmd_of(commandBuffer), &*pCopyMemoryIndirectInfo);
        let Some((table, offset)) = at(cb, i.copyAddressRange.address, i.copyAddressRange.size) else { return };
        cb.record(Cmd::CopyMemoryIndirect { table, offset, stride: i.copyAddressRange.stride, count: i.copyCount });
    }
}

pub unsafe extern "system" fn vkCmdCopyMemoryToImageIndirectKHR(commandBuffer: VkCommandBuffer, pCopyMemoryToImageIndirectInfo: *const VkCopyMemoryToImageIndirectInfoKHR) {
    // SAFETY: a valid command buffer, image and info; `pImageSubresources` has `copyCount` elements when not null.
    unsafe {
        let (cb, i) = (cmd_of(commandBuffer), &*pCopyMemoryToImageIndirectInfo);
        let Some((table, offset)) = at(cb, i.copyAddressRange.address, i.copyAddressRange.size) else { return };
        let subresources = if i.pImageSubresources.is_null() { Vec::new() } else { slice(i.pImageSubresources, i.copyCount).to_vec() };
        cb.record(Cmd::CopyMemoryToImageIndirect {
            table,
            offset,
            stride: i.copyAddressRange.stride,
            count: i.copyCount,
            dst: Image::arc_from_vk(i.dstImage),
            subresources,
        });
    }
}

// ---- VK_NV_copy_memory_indirect ----

/// The records of the NV spellings are those of the KHR ones, `copyCount` of them `stride` bytes apart.
fn table_span(count: u32, stride: u32, record: usize) -> u64 {
    u64::from(stride.max(record as u32)) * u64::from(count.max(1))
}

pub unsafe extern "system" fn vkCmdCopyMemoryIndirectNV(commandBuffer: VkCommandBuffer, copyBufferAddress: VkDeviceAddress, copyCount: u32, stride: u32) {
    // SAFETY: a valid command buffer.
    unsafe {
        let cb = cmd_of(commandBuffer);
        let span = table_span(copyCount, stride, std::mem::size_of::<VkCopyMemoryIndirectCommandKHR>());
        let Some((table, offset)) = at(cb, copyBufferAddress, span) else { return };
        cb.record(Cmd::CopyMemoryIndirect { table, offset, stride: u64::from(stride), count: copyCount });
    }
}

pub unsafe extern "system" fn vkCmdCopyMemoryToImageIndirectNV(
    commandBuffer: VkCommandBuffer,
    copyBufferAddress: VkDeviceAddress,
    copyCount: u32,
    stride: u32,
    dstImage: VkImage,
    _dstImageLayout: VkImageLayout,
    pImageSubresources: *const VkImageSubresourceLayers,
) {
    // SAFETY: a valid command buffer and image; `pImageSubresources` has `copyCount` elements.
    unsafe {
        let cb = cmd_of(commandBuffer);
        let span = table_span(copyCount, stride, std::mem::size_of::<VkCopyMemoryToImageIndirectCommandKHR>());
        let Some((table, offset)) = at(cb, copyBufferAddress, span) else { return };
        cb.record(Cmd::CopyMemoryToImageIndirect {
            table,
            offset,
            stride: u64::from(stride),
            count: copyCount,
            dst: Image::arc_from_vk(dstImage),
            subresources: slice(pImageSubresources, copyCount).to_vec(),
        });
    }
}

// ---- conditional rendering and transform feedback ----

pub unsafe extern "system" fn vkCmdBeginConditionalRendering2EXT(commandBuffer: VkCommandBuffer, pConditionalRenderingBegin: *const VkConditionalRenderingBeginInfo2EXT) {
    // SAFETY: a valid command buffer and info.
    unsafe {
        let (cb, i) = (cmd_of(commandBuffer), &*pConditionalRenderingBegin);
        let Some((buffer, offset)) = at(cb, i.addressRange.address, i.addressRange.size.max(4)) else { return };
        cb.record(Cmd::BeginConditional { buffer, offset, inverted: i.flags & VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT != 0 });
    }
}

pub unsafe extern "system" fn vkCmdBindTransformFeedbackBuffers2EXT(
    commandBuffer: VkCommandBuffer,
    firstBinding: u32,
    bindingCount: u32,
    pBindingInfos: *const VkBindTransformFeedbackBuffer2InfoEXT,
) {
    // SAFETY: a valid command buffer and `bindingCount` infos.
    unsafe {
        let cb = cmd_of(commandBuffer);
        let buffers = slice(pBindingInfos, bindingCount)
            .iter()
            .map(|i| {
                let found = bound(cb, i.addressRange.address, i.addressRange.size)?;
                Some(found.map(|(buffer, offset)| (buffer, offset, i.addressRange.size)))
            })
            .collect::<Option<Vec<_>>>();
        if let Some(buffers) = buffers {
            cb.record(Cmd::BindXfbBuffers { first: firstBinding, buffers });
        }
    }
}

/// The counter ranges of `vkCmdBegin/EndTransformFeedback2EXT`.
///
/// # Safety
/// `infos` has `count` elements when not null.
unsafe fn counter_ranges(cb: &CommandBuffer, count: u32, infos: *const VkBindTransformFeedbackBuffer2InfoEXT) -> Vec<Option<(Arc<Buffer>, u64)>> {
    // SAFETY: per the contract above.
    unsafe {
        if infos.is_null() {
            return vec![None; count as usize];
        }
        slice(infos, count).iter().map(|i| bound(cb, i.addressRange.address, i.addressRange.size.max(4)).flatten()).collect()
    }
}

pub unsafe extern "system" fn vkCmdBeginTransformFeedback2EXT(
    commandBuffer: VkCommandBuffer,
    firstCounterRange: u32,
    counterRangeCount: u32,
    pCounterInfos: *const VkBindTransformFeedbackBuffer2InfoEXT,
) {
    // SAFETY: a valid command buffer and infos.
    unsafe {
        let cb = cmd_of(commandBuffer);
        let counters = counter_ranges(cb, counterRangeCount, pCounterInfos);
        cb.record(Cmd::BeginXfb { first_counter: firstCounterRange, counters });
    }
}

pub unsafe extern "system" fn vkCmdEndTransformFeedback2EXT(
    commandBuffer: VkCommandBuffer,
    firstCounterRange: u32,
    counterRangeCount: u32,
    pCounterInfos: *const VkBindTransformFeedbackBuffer2InfoEXT,
) {
    // SAFETY: a valid command buffer and infos.
    unsafe {
        let cb = cmd_of(commandBuffer);
        let counters = counter_ranges(cb, counterRangeCount, pCounterInfos);
        cb.record(Cmd::EndXfb { first_counter: firstCounterRange, counters });
    }
}

pub unsafe extern "system" fn vkCmdDrawIndirectByteCount2EXT(
    commandBuffer: VkCommandBuffer,
    instanceCount: u32,
    firstInstance: u32,
    pCounterInfo: *const VkBindTransformFeedbackBuffer2InfoEXT,
    counterOffset: u32,
    vertexStride: u32,
) {
    // SAFETY: a valid command buffer and info.
    unsafe {
        let (cb, i) = (cmd_of(commandBuffer), &*pCounterInfo);
        let Some((counter, counter_offset)) = at(cb, i.addressRange.address, i.addressRange.size.max(4)) else { return };
        cb.record(Cmd::DrawByteCount { instance_count: instanceCount, first_instance: firstInstance, counter, counter_offset, counter_value_offset: counterOffset, vertex_stride: vertexStride });
    }
}
