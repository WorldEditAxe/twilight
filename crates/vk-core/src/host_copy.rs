//! Host image copies (`VK_EXT_host_image_copy`, core in Vulkan 1.4): the host's memory moves to and from an image
//! with no queue involved. They run as a submission of their own and wait for it: a temporary host-visible buffer
//! holds the host's data and a buffer-image copy moves it.

use std::sync::Arc;

use vk_types::*;

use crate::command::{Cmd, Recorded};
use crate::device::Device;
use crate::memory::DeviceMemory;
use crate::resource::{Buffer, Image};
use crate::sync::SubmitBatch;
use crate::util::slice;

/// Where the host's rows of a copy region are laid out: bytes of a slice, and the bytes the region spans.
struct HostLayout {
    slice_pitch: u64,
    span: u64,
}

/// The subresource with `VK_REMAINING_ARRAY_LAYERS` (host copies take it) counted out.
fn resolved(img: &Image, sub: VkImageSubresourceLayers) -> VkImageSubresourceLayers {
    if sub.layerCount == VK_REMAINING_ARRAY_LAYERS {
        VkImageSubresourceLayers { layerCount: img.array_layers.saturating_sub(sub.baseArrayLayer), ..sub }
    } else {
        sub
    }
}

fn host_layout(img: &Image, sub: &VkImageSubresourceLayers, extent: VkExtent3D, row_length: u32, image_height: u32) -> HostLayout {
    // (A plane of a multi-planar image lays its rows out in the texels of the plane's image: a texel of the one plane of a packed
    // 4:2:2 format holds two pixels, and a plane of two components has the bytes of both.)
    let (bw, bh, bd, texel) = match img.plane_target(sub.aspectMask) {
        Some((plane, (bw, bh))) => (bw, bh, 1, plane.info.texel_bytes as u64),
        None => {
            let (bw, bh, bd) = img.info.block_dim3();
            let texel = match img.info.aspects() {
                a if a == VK_IMAGE_ASPECT_COLOR_BIT => img.info.texel_bytes as u64,
                _ => img.info.aspect_bytes(sub.aspectMask) as u64,
            };
            (bw, bh, bd, texel)
        }
    };
    let row_len = if row_length == 0 { extent.width } else { row_length };
    let height = if image_height == 0 { extent.height } else { image_height };
    let row_pitch = row_len.div_ceil(bw) as u64 * texel;
    let slice_pitch = height.div_ceil(bh) as u64 * row_pitch;
    let slices = extent.depth.div_ceil(bd).max(sub.layerCount) as u64;
    let rows = extent.height.div_ceil(bh) as u64;
    let span = (slices - 1) * slice_pitch + (rows - 1) * row_pitch + extent.width.div_ceil(bw) as u64 * texel;
    HostLayout { slice_pitch, span }
}

/// Runs `cmds` as a submission of their own and waits for the GPU.
fn run_now(dev: &Arc<Device>, cmds: Vec<Cmd>) -> VkResult {
    let batch = SubmitBatch { queue: 0, waits: Vec::new(), buffers: vec![Arc::new(Recorded { cmds, secondary: false })], signals: Vec::new(), fence: None, sparse: Vec::new() };
    let r = dev.submit(vec![batch]);
    if r != VK_SUCCESS {
        return r;
    }
    dev.wait_idle()
}

/// A host-visible buffer of `size` bytes with its memory.
fn staging(dev: &Arc<Device>, size: u64, usage: VkBufferUsageFlags) -> Result<(Arc<Buffer>, Arc<DeviceMemory>), VkResult> {
    let size = size.max(4).next_multiple_of(4);
    let mem = DeviceMemory::new(size.next_multiple_of(256), 1);
    let buf = Buffer::new(dev, size, usage)?;
    match buf.bind(mem.clone(), 0) {
        VK_SUCCESS => Ok((buf, mem)),
        e => Err(e),
    }
}

/// `vkCopyMemoryToImage`.
///
/// # Safety
/// `info` must be valid and the host pointers must cover the regions.
pub unsafe fn memory_to_image(dev: &Arc<Device>, info: &VkCopyMemoryToImageInfo) -> VkResult {
    // SAFETY: a live image handle and valid regions.
    let (img, regions) = unsafe { (Image::arc_from_vk(info.dstImage), slice(info.pRegions, info.regionCount)) };
    let mut cmds = Vec::new();
    for r in regions {
        let sub = resolved(&img, r.imageSubresource);
        let l = host_layout(&img, &sub, r.imageExtent, r.memoryRowLength, r.memoryImageHeight);
        let (buf, mem) = match staging(dev, l.span, VK_BUFFER_USAGE_TRANSFER_SRC_BIT) {
            Ok(b) => b,
            Err(e) => return e,
        };
        let p = match mem.map(0, VK_WHOLE_SIZE) {
            Ok(p) => p,
            Err(e) => return e,
        };
        // SAFETY: the host memory covers `span` bytes; the shadow holds the whole buffer.
        unsafe { std::ptr::copy_nonoverlapping(r.pHostPointer as *const u8, p, l.span as usize) };
        mem.unmap();
        cmds.push(Cmd::CopyBufferToImage {
            src: buf,
            dst: img.clone(),
            regions: vec![VkBufferImageCopy {
                bufferOffset: 0,
                bufferRowLength: r.memoryRowLength,
                bufferImageHeight: r.memoryImageHeight,
                imageSubresource: sub,
                imageOffset: r.imageOffset,
                imageExtent: r.imageExtent,
            }],
        });
    }
    run_now(dev, cmds)
}

/// `vkCopyImageToMemory`.
///
/// # Safety
/// `info` must be valid and the host pointers must have room for the regions.
pub unsafe fn image_to_memory(dev: &Arc<Device>, info: &VkCopyImageToMemoryInfo) -> VkResult {
    // SAFETY: a live image handle and valid regions.
    let (img, regions) = unsafe { (Image::arc_from_vk(info.srcImage), slice(info.pRegions, info.regionCount)) };
    let mut cmds = Vec::new();
    let mut staged = Vec::new();
    for r in regions {
        let sub = resolved(&img, r.imageSubresource);
        let l = host_layout(&img, &sub, r.imageExtent, r.memoryRowLength, r.memoryImageHeight);
        let (buf, mem) = match staging(dev, l.span, VK_BUFFER_USAGE_TRANSFER_DST_BIT) {
            Ok(b) => b,
            Err(e) => return e,
        };
        cmds.push(Cmd::CopyImageToBuffer {
            src: img.clone(),
            dst: buf.clone(),
            regions: vec![VkBufferImageCopy {
                bufferOffset: 0,
                bufferRowLength: r.memoryRowLength,
                bufferImageHeight: r.memoryImageHeight,
                imageSubresource: sub,
                imageOffset: r.imageOffset,
                imageExtent: r.imageExtent,
            }],
        });
        staged.push((buf, mem, l.span));
    }
    let result = run_now(dev, cmds);
    if result != VK_SUCCESS {
        return result;
    }
    for ((_buf, mem, span), r) in staged.iter().zip(regions) {
        let p = match mem.map(0, VK_WHOLE_SIZE) {
            Ok(p) => p,
            Err(e) => return e,
        };
        // SAFETY: the host memory has room for `span` bytes; the shadow holds the whole buffer.
        unsafe { std::ptr::copy_nonoverlapping(p, r.pHostPointer as *mut u8, *span as usize) };
        mem.unmap();
    }
    VK_SUCCESS
}

/// `vkCopyImageToImage`.
///
/// # Safety
/// `info` must be valid.
pub unsafe fn image_to_image(dev: &Arc<Device>, info: &VkCopyImageToImageInfo) -> VkResult {
    // SAFETY: live image handles and valid regions.
    let (src, dst, regions) = unsafe { (Image::arc_from_vk(info.srcImage), Image::arc_from_vk(info.dstImage), slice(info.pRegions, info.regionCount)) };
    let regions = regions
        .iter()
        .map(|r| VkImageCopy {
            srcSubresource: resolved(&src, r.srcSubresource),
            srcOffset: r.srcOffset,
            dstSubresource: resolved(&dst, r.dstSubresource),
            dstOffset: r.dstOffset,
            extent: r.extent,
        })
        .collect();
    run_now(dev, vec![Cmd::CopyImage { src, dst, regions }])
}

/// The bytes `vkGetImageSubresourceLayout2` reports for a host memcpy of one subresource.
pub fn memcpy_size(img: &Image, sub: &VkImageSubresource) -> u64 {
    let (w, h, d) = img.mip_extent(sub.mipLevel);
    let l = host_layout(img, &VkImageSubresourceLayers { aspectMask: sub.aspectMask, mipLevel: sub.mipLevel, baseArrayLayer: 0, layerCount: 1 }, VkExtent3D { width: w, height: h, depth: d }, 0, 0);
    l.slice_pitch * d.div_ceil(img.info.block_dim3().2) as u64
}
