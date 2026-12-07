//! `VK_EXT_memory_decompression` (see [`crate::decompress`]).

use vk_types::*;

use super::cmd_of;
use crate::command::Cmd;
use crate::util::slice;

pub unsafe extern "system" fn vkCmdDecompressMemoryEXT(commandBuffer: VkCommandBuffer, pDecompressMemoryInfoEXT: *const VkDecompressMemoryInfoEXT) {
    // SAFETY: a valid command buffer and info; `pRegions` has `regionCount` elements.
    unsafe {
        let (cb, i) = (cmd_of(commandBuffer), &*pDecompressMemoryInfoEXT);
        if i.decompressionMethod & VK_MEMORY_DECOMPRESSION_METHOD_GDEFLATE_1_0_BIT_EXT == 0 {
            return;
        }
        cb.record(Cmd::DecompressMemory { regions: slice(i.pRegions, i.regionCount).to_vec() });
    }
}

pub unsafe extern "system" fn vkCmdDecompressMemoryIndirectCountEXT(
    commandBuffer: VkCommandBuffer,
    decompressionMethod: VkMemoryDecompressionMethodFlagsEXT,
    indirectCommandsAddress: VkDeviceAddress,
    indirectCommandsCountAddress: VkDeviceAddress,
    maxDecompressionCount: u32,
    stride: u32,
) {
    // SAFETY: a valid command buffer; the addresses are the application's.
    unsafe {
        if decompressionMethod & VK_MEMORY_DECOMPRESSION_METHOD_GDEFLATE_1_0_BIT_EXT == 0 {
            return;
        }
        indirect_count(commandBuffer, indirectCommandsAddress, indirectCommandsCountAddress, maxDecompressionCount, stride);
    }
}

/// The records at `address` (`stride` bytes apart, the first fields of each those of [`VkDecompressMemoryRegionEXT`]), as many as the
/// 32-bit count at `count_address` says, at most `max`.
///
/// # Safety
/// `commandBuffer` must be a live command buffer.
unsafe fn indirect_count(commandBuffer: VkCommandBuffer, address: VkDeviceAddress, count_address: VkDeviceAddress, max: u32, stride: u32) {
    // SAFETY: per the contract above; the addresses are the application's.
    unsafe {
        let cb = cmd_of(commandBuffer);
        let resolve = |address, len| cb.dev.resolve_address(address, len).or_else(|| cb.dev.resolve_address(address, 1));
        let record = std::mem::size_of::<VkDecompressMemoryRegionEXT>() as u64;
        let span = u64::from(stride.max(record as u32)) * u64::from(max.max(1));
        let (Some((table, offset)), Some((count_buffer, count_offset))) = (resolve(address, span), resolve(count_address, 4)) else { return };
        cb.record(Cmd::DecompressMemoryIndirect { table, offset, stride: u64::from(stride), count_buffer, count_offset, max_count: max });
    }
}

// ---- VK_NV_memory_decompression ----

pub unsafe extern "system" fn vkCmdDecompressMemoryNV(
    commandBuffer: VkCommandBuffer,
    decompressRegionCount: u32,
    pDecompressMemoryRegions: *const VkDecompressMemoryRegionNV,
) {
    // SAFETY: a valid command buffer; the regions are `decompressRegionCount` long.
    unsafe {
        let regions = slice(pDecompressMemoryRegions, decompressRegionCount)
            .iter()
            .filter(|r| r.decompressionMethod & VK_MEMORY_DECOMPRESSION_METHOD_GDEFLATE_1_0_BIT_NV != 0)
            .map(|r| VkDecompressMemoryRegionEXT {
                srcAddress: r.srcAddress,
                dstAddress: r.dstAddress,
                compressedSize: r.compressedSize,
                decompressedSize: r.decompressedSize,
            })
            .collect();
        cmd_of(commandBuffer).record(Cmd::DecompressMemory { regions });
    }
}

/// The records are those of `VkDecompressMemoryRegionNV` (the method after the fields of the EXT region, which is the one decompression
/// the device has); the largest count is the limit's.
pub unsafe extern "system" fn vkCmdDecompressMemoryIndirectCountNV(
    commandBuffer: VkCommandBuffer,
    indirectCommandsAddress: VkDeviceAddress,
    indirectCommandsCountAddress: VkDeviceAddress,
    stride: u32,
) {
    // SAFETY: a valid command buffer; the addresses are the application's.
    unsafe { indirect_count(commandBuffer, indirectCommandsAddress, indirectCommandsCountAddress, crate::decompress::MAX_INDIRECT_COUNT as u32, stride) }
}
