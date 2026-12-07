//! Commands of vendor extensions that no other extension of the emulator spells: `VK_AMD_buffer_marker`, `VK_AMD_anti_lag` and
//! `VK_NV_device_diagnostic_checkpoints`.

use std::ffi::c_void;

use vk_types::*;

use super::{cmd_of, device_of, queue_of};
use crate::command::Cmd;
use crate::resource::Buffer;
use crate::util::lock;

// ---- VK_AMD_buffer_marker ----

/// The marker is written where the command is in the order of the commands, which is after everything before it has been executed,
/// and so after whatever stage the application names.
pub unsafe extern "system" fn vkCmdWriteBufferMarkerAMD(
    commandBuffer: VkCommandBuffer,
    _pipelineStage: VkPipelineStageFlagBits,
    dstBuffer: VkBuffer,
    dstOffset: VkDeviceSize,
    marker: u32,
) {
    // SAFETY: a valid command buffer and buffer.
    unsafe {
        cmd_of(commandBuffer).record(Cmd::UpdateBuffer { buffer: Buffer::arc_from_vk(dstBuffer), offset: dstOffset, data: marker.to_le_bytes().to_vec() });
    }
}

pub unsafe extern "system" fn vkCmdWriteBufferMarker2AMD(
    commandBuffer: VkCommandBuffer,
    _stage: VkPipelineStageFlags2,
    dstBuffer: VkBuffer,
    dstOffset: VkDeviceSize,
    marker: u32,
) {
    // SAFETY: as for the first spelling.
    unsafe { vkCmdWriteBufferMarkerAMD(commandBuffer, 0, dstBuffer, dstOffset, marker) }
}

// ---- VK_AMD_anti_lag ----

/// Anti-lag paces the application's input against the frame the display will show; the device has no display whose frame to wait for, so
/// the call has nothing to delay.
pub unsafe extern "system" fn vkAntiLagUpdateAMD(device: VkDevice, _pData: *const VkAntiLagDataAMD) {
    // SAFETY: a live device.
    let _ = unsafe { device_of(device) };
}

// ---- VK_NV_device_diagnostic_checkpoints ----

pub unsafe extern "system" fn vkCmdSetCheckpointNV(commandBuffer: VkCommandBuffer, pCheckpointMarker: *const c_void) {
    // SAFETY: a valid command buffer.
    unsafe { cmd_of(commandBuffer).record(Cmd::Checkpoint { marker: pCheckpointMarker as usize }) }
}

/// The checkpoint the device reached last, if an application set one: the commands of a submission are replayed in order, so the last
/// marker the replay set is the last of the submission, whether or not a shader of it was lost (the device does not know where).
fn last_checkpoint(queue: VkQueue) -> Option<usize> {
    // SAFETY: a live queue.
    let q = unsafe { queue_of(queue) };
    *lock(&q.device.checkpoint)
}

pub unsafe extern "system" fn vkGetQueueCheckpointDataNV(queue: VkQueue, pCheckpointDataCount: *mut u32, pCheckpointData: *mut VkCheckpointDataNV) {
    // SAFETY: a live queue; the count and the data (when not null) are the application's, `*pCheckpointDataCount` long.
    unsafe {
        let all: Vec<usize> = last_checkpoint(queue).into_iter().collect();
        if pCheckpointData.is_null() {
            *pCheckpointDataCount = all.len() as u32;
            return;
        }
        let n = all.len().min(*pCheckpointDataCount as usize);
        for (i, marker) in all.iter().take(n).enumerate() {
            let d = &mut *pCheckpointData.add(i);
            (d.stage, d.pCheckpointMarker) = (VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, *marker as *mut c_void);
        }
        *pCheckpointDataCount = n as u32;
    }
}

pub unsafe extern "system" fn vkGetQueueCheckpointData2NV(queue: VkQueue, pCheckpointDataCount: *mut u32, pCheckpointData: *mut VkCheckpointData2NV) {
    // SAFETY: as for the first spelling.
    unsafe {
        let all: Vec<usize> = last_checkpoint(queue).into_iter().collect();
        if pCheckpointData.is_null() {
            *pCheckpointDataCount = all.len() as u32;
            return;
        }
        let n = all.len().min(*pCheckpointDataCount as usize);
        for (i, marker) in all.iter().take(n).enumerate() {
            let d = &mut *pCheckpointData.add(i);
            (d.stage, d.pCheckpointMarker) = (VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, *marker as *mut c_void);
        }
        *pCheckpointDataCount = n as u32;
    }
}
