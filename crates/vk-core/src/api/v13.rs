//! Vulkan 1.3 commands that are not new recording state: synchronization2, copy commands 2, private data, the
//! tool and maintenance4 queries.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use vk_types::*;

use super::device::submit_batches;
use super::{cmd_of, device_of, put, queue_of};
use crate::command::Cmd;
use crate::handle::np_handle;
use crate::query::QueryPool;
use crate::resource::{Buffer, Image};
use crate::sync::{Event, Fence, Semaphore, SubmitBatch};
use crate::util::{find_mut, lock, slice};

// ---- synchronization2 ----

pub unsafe extern "system" fn vkQueueSubmit2(queue: VkQueue, submitCount: u32, pSubmits: *const VkSubmitInfo2, fence: VkFence) -> VkResult {
    let _t = crate::apitime::time(crate::apitime::SUBMIT);
    // SAFETY: valid handles and arrays.
    unsafe {
        let q = queue_of(queue);
        let fence = if fence.0 == 0 { None } else { Some(Fence::arc_from_vk(fence)) };
        let semaphores = |infos: *const VkSemaphoreSubmitInfo, count: u32| {
            slice(infos, count).iter().map(|i| (Semaphore::arc_from_vk(i.semaphore), i.value)).collect::<Vec<_>>()
        };
        let batches = slice(pSubmits, submitCount)
            .iter()
            .map(|s| SubmitBatch {
                queue: q.id,
                waits: semaphores(s.pWaitSemaphoreInfos, s.waitSemaphoreInfoCount),
                buffers: slice(s.pCommandBufferInfos, s.commandBufferInfoCount).iter().filter_map(|i| cmd_of(i.commandBuffer).recorded()).collect(),
                signals: semaphores(s.pSignalSemaphoreInfos, s.signalSemaphoreInfoCount),
                fence: None,
                sparse: Vec::new(),
            })
            .collect();
        submit_batches(q, batches, fence)
    }
}

/// Barriers are no-ops: see the module documentation of [`super::commands`].
pub unsafe extern "system" fn vkCmdPipelineBarrier2(commandBuffer: VkCommandBuffer, pDependencyInfo: *const VkDependencyInfo) {
    // SAFETY: a valid command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Barrier) }
}

pub unsafe extern "system" fn vkCmdWaitEvents2(
    commandBuffer: VkCommandBuffer,
    eventCount: u32,
    pEvents: *const VkEvent,
    pDependencyInfos: *const VkDependencyInfo,
) {
    // SAFETY: a valid command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Barrier) }
}

pub unsafe extern "system" fn vkCmdSetEvent2(commandBuffer: VkCommandBuffer, event: VkEvent, pDependencyInfo: *const VkDependencyInfo) {
    // SAFETY: valid handles.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetEvent { event: Event::arc_from_vk(event), value: true }) }
}

pub unsafe extern "system" fn vkCmdResetEvent2(commandBuffer: VkCommandBuffer, event: VkEvent, stageMask: VkPipelineStageFlags2) {
    // SAFETY: valid handles.
    unsafe { cmd_of(commandBuffer).record(Cmd::SetEvent { event: Event::arc_from_vk(event), value: false }) }
}

pub unsafe extern "system" fn vkCmdWriteTimestamp2(commandBuffer: VkCommandBuffer, stage: VkPipelineStageFlags2, queryPool: VkQueryPool, query: u32) {
    // SAFETY: valid handles.
    unsafe { cmd_of(commandBuffer).record(Cmd::WriteTimestamp { pool: QueryPool::arc_from_vk(queryPool), query }) }
}

// ---- copy commands 2 ----

pub unsafe extern "system" fn vkCmdCopyBuffer2(commandBuffer: VkCommandBuffer, pCopyBufferInfo: *const VkCopyBufferInfo2) {
    // SAFETY: valid handles and arrays.
    unsafe {
        let i = &*pCopyBufferInfo;
        cmd_of(commandBuffer).record(Cmd::CopyBuffer {
            src: Buffer::arc_from_vk(i.srcBuffer),
            dst: Buffer::arc_from_vk(i.dstBuffer),
            regions: slice(i.pRegions, i.regionCount).iter().map(|r| VkBufferCopy { srcOffset: r.srcOffset, dstOffset: r.dstOffset, size: r.size }).collect(),
        })
    }
}

pub unsafe extern "system" fn vkCmdCopyImage2(commandBuffer: VkCommandBuffer, pCopyImageInfo: *const VkCopyImageInfo2) {
    // SAFETY: valid handles and arrays.
    unsafe {
        let i = &*pCopyImageInfo;
        cmd_of(commandBuffer).record(Cmd::CopyImage {
            src: Image::arc_from_vk(i.srcImage),
            dst: Image::arc_from_vk(i.dstImage),
            regions: slice(i.pRegions, i.regionCount)
                .iter()
                .map(|r| VkImageCopy {
                    srcSubresource: r.srcSubresource,
                    srcOffset: r.srcOffset,
                    dstSubresource: r.dstSubresource,
                    dstOffset: r.dstOffset,
                    extent: r.extent,
                })
                .collect(),
        })
    }
}

fn buffer_image_copy(r: &VkBufferImageCopy2) -> VkBufferImageCopy {
    VkBufferImageCopy {
        bufferOffset: r.bufferOffset,
        bufferRowLength: r.bufferRowLength,
        bufferImageHeight: r.bufferImageHeight,
        imageSubresource: r.imageSubresource,
        imageOffset: r.imageOffset,
        imageExtent: r.imageExtent,
    }
}

pub unsafe extern "system" fn vkCmdCopyBufferToImage2(commandBuffer: VkCommandBuffer, pCopyBufferToImageInfo: *const VkCopyBufferToImageInfo2) {
    // SAFETY: valid handles and arrays.
    unsafe {
        let i = &*pCopyBufferToImageInfo;
        cmd_of(commandBuffer).record(Cmd::CopyBufferToImage {
            src: Buffer::arc_from_vk(i.srcBuffer),
            dst: Image::arc_from_vk(i.dstImage),
            regions: slice(i.pRegions, i.regionCount).iter().map(buffer_image_copy).collect(),
        })
    }
}

pub unsafe extern "system" fn vkCmdCopyImageToBuffer2(commandBuffer: VkCommandBuffer, pCopyImageToBufferInfo: *const VkCopyImageToBufferInfo2) {
    // SAFETY: valid handles and arrays.
    unsafe {
        let i = &*pCopyImageToBufferInfo;
        cmd_of(commandBuffer).record(Cmd::CopyImageToBuffer {
            src: Image::arc_from_vk(i.srcImage),
            dst: Buffer::arc_from_vk(i.dstBuffer),
            regions: slice(i.pRegions, i.regionCount).iter().map(buffer_image_copy).collect(),
        })
    }
}

pub unsafe extern "system" fn vkCmdBlitImage2(commandBuffer: VkCommandBuffer, pBlitImageInfo: *const VkBlitImageInfo2) {
    // SAFETY: valid handles and arrays.
    unsafe {
        let i = &*pBlitImageInfo;
        cmd_of(commandBuffer).record(Cmd::BlitImage {
            src: Image::arc_from_vk(i.srcImage),
            dst: Image::arc_from_vk(i.dstImage),
            regions: slice(i.pRegions, i.regionCount)
                .iter()
                .map(|r| VkImageBlit { srcSubresource: r.srcSubresource, srcOffsets: r.srcOffsets, dstSubresource: r.dstSubresource, dstOffsets: r.dstOffsets })
                .collect(),
            filter: i.filter,
        })
    }
}

pub unsafe extern "system" fn vkCmdResolveImage2(commandBuffer: VkCommandBuffer, pResolveImageInfo: *const VkResolveImageInfo2) {
    // SAFETY: valid handles and arrays.
    unsafe {
        let i = &*pResolveImageInfo;
        cmd_of(commandBuffer).record(Cmd::ResolveImage {
            src: Image::arc_from_vk(i.srcImage),
            dst: Image::arc_from_vk(i.dstImage),
            regions: slice(i.pRegions, i.regionCount)
                .iter()
                .map(|r| VkImageResolve {
                    srcSubresource: r.srcSubresource,
                    srcOffset: r.srcOffset,
                    dstSubresource: r.dstSubresource,
                    dstOffset: r.dstOffset,
                    extent: r.extent,
                })
                .collect(),
            mode: crate::util::find::<VkResolveImageModeInfoKHR>(i.pNext).map_or_else(Default::default, |m| crate::command::ResolveMode {
                flags: m.flags,
                color: m.resolveMode,
                depth: m.resolveMode,
                stencil: m.stencilResolveMode,
            }),
        })
    }
}

// ---- private data ----

/// A `VkPrivateDataSlot`: one 64-bit value per object.
pub struct PrivateDataSlot {
    data: Mutex<HashMap<(VkObjectType, u64), u64>>,
}

np_handle!(PrivateDataSlot, VkPrivateDataSlot);

pub unsafe extern "system" fn vkCreatePrivateDataSlot(
    device: VkDevice,
    pCreateInfo: *const VkPrivateDataSlotCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pPrivateDataSlot: *mut VkPrivateDataSlot,
) -> VkResult {
    // SAFETY: valid output.
    unsafe { put(pPrivateDataSlot, Arc::new(PrivateDataSlot { data: Mutex::new(HashMap::new()) }).into_vk()) };
    VK_SUCCESS
}

pub unsafe extern "system" fn vkDestroyPrivateDataSlot(device: VkDevice, privateDataSlot: VkPrivateDataSlot, pAllocator: *const VkAllocationCallbacks) {
    if privateDataSlot.0 != 0 {
        // SAFETY: a handle made by vkCreatePrivateDataSlot.
        unsafe { PrivateDataSlot::destroy_vk(privateDataSlot) }
    }
}

pub unsafe extern "system" fn vkSetPrivateData(
    device: VkDevice,
    objectType: VkObjectType,
    objectHandle: u64,
    privateDataSlot: VkPrivateDataSlot,
    data: u64,
) -> VkResult {
    // SAFETY: a live slot.
    unsafe { lock(&PrivateDataSlot::from_vk(privateDataSlot).data).insert((objectType, objectHandle), data) };
    VK_SUCCESS
}

pub unsafe extern "system" fn vkGetPrivateData(device: VkDevice, objectType: VkObjectType, objectHandle: u64, privateDataSlot: VkPrivateDataSlot, pData: *mut u64) {
    // SAFETY: a live slot and a valid output.
    unsafe { put(pData, lock(&PrivateDataSlot::from_vk(privateDataSlot).data).get(&(objectType, objectHandle)).copied().unwrap_or(0)) }
}

// ---- tools and maintenance4 ----

/// No tool (layer, profiler) is part of the driver.
pub unsafe extern "system" fn vkGetPhysicalDeviceToolProperties(
    physicalDevice: VkPhysicalDevice,
    pToolCount: *mut u32,
    pToolProperties: *mut VkPhysicalDeviceToolProperties,
) -> VkResult {
    // SAFETY: a valid count output.
    unsafe { *pToolCount = 0 };
    VK_SUCCESS
}

pub unsafe extern "system" fn vkGetDeviceBufferMemoryRequirements(
    device: VkDevice,
    pInfo: *const VkDeviceBufferMemoryRequirements,
    pMemoryRequirements: *mut VkMemoryRequirements2,
) {
    // SAFETY: valid create info and output chain.
    unsafe {
        let ci = &*(*pInfo).pCreateInfo;
        if let Ok(b) = Buffer::with_flags(device_of(device), ci.size, Buffer::extended_usage(ci.usage, ci.pNext), ci.flags) {
            (*pMemoryRequirements).memoryRequirements = b.requirements();
        }
        if let Some(d) = find_mut::<VkMemoryDedicatedRequirements>((*pMemoryRequirements).pNext) {
            d.prefersDedicatedAllocation = 0;
            d.requiresDedicatedAllocation = 0;
        }
    }
}

pub unsafe extern "system" fn vkGetDeviceImageMemoryRequirements(
    device: VkDevice,
    pInfo: *const VkDeviceImageMemoryRequirements,
    pMemoryRequirements: *mut VkMemoryRequirements2,
) {
    // SAFETY: valid create info and output chain.
    unsafe {
        if let Ok(i) = Image::new(device_of(device), &*(*pInfo).pCreateInfo) {
            (*pMemoryRequirements).memoryRequirements = i.requirements();
        }
        if let Some(d) = find_mut::<VkMemoryDedicatedRequirements>((*pMemoryRequirements).pNext) {
            d.prefersDedicatedAllocation = 0;
            d.requiresDedicatedAllocation = 0;
        }
    }
}

pub unsafe extern "system" fn vkGetDeviceImageSparseMemoryRequirements(
    device: VkDevice,
    pInfo: *const VkDeviceImageMemoryRequirements,
    pSparseMemoryRequirementCount: *mut u32,
    pSparseMemoryRequirements: *mut VkSparseImageMemoryRequirements2,
) {
    // SAFETY: a valid create info and the arguments of the enumeration idiom.
    unsafe { super::memory::device_image_sparse_requirements(&*(*pInfo).pCreateInfo, pSparseMemoryRequirementCount, pSparseMemoryRequirements) }
}
