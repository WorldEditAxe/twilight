//! Buffers, images, views, samplers, query pools, render passes and framebuffers.

use std::ffi::c_void;

use vk_types::*;

use super::{device_of, put, tri};
use crate::bufview::BufferView;
use crate::query::QueryPool;
use crate::renderpass::{Framebuffer, RenderPass};
use crate::resource::{Buffer, Image, ImageView, Sampler};
use crate::util::{find, slice};

pub unsafe extern "system" fn vkCreateBuffer(
    device: VkDevice,
    pCreateInfo: *const VkBufferCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pBuffer: *mut VkBuffer,
) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        let ci = &*pCreateInfo;
        // (Residency and aliasing build on binding.)
        if ci.flags & (VK_BUFFER_CREATE_SPARSE_ALIASED_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT) != 0 && ci.flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT == 0 {
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        // (A sparse buffer's capture address is its own range: the capture data of its descriptor, or the address a replay asks for.)
        let requested = find::<VkBufferOpaqueCaptureAddressCreateInfo>(ci.pNext).map(|c| c.opaqueCaptureAddress).filter(|&a| a != 0).or_else(|| {
            let data = crate::descbuf::captured_id(ci.pNext);
            (ci.flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT != 0 && data != 0).then_some(data)
        });
        let b = tri!(Buffer::with_address(device_of(device), ci.size, Buffer::extended_usage(ci.usage, ci.pNext), ci.flags, requested));
        put(pBuffer, b.into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroyBuffer(device: VkDevice, buffer: VkBuffer, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreateBuffer.
    unsafe {
        device_of(device).report_unbinding(VK_OBJECT_TYPE_BUFFER, buffer.0);
        if buffer.0 != 0 {
            Buffer::from_vk(buffer).release_sparse_address();
        }
        Buffer::destroy_vk(buffer)
    }
}

pub unsafe extern "system" fn vkCreateImage(
    device: VkDevice,
    pCreateInfo: *const VkImageCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pImage: *mut VkImage,
) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        let mut ci = *pCreateInfo;
        (ci.flags, ci.usage) = tri!(Image::extended_flags(ci.flags, ci.usage, ci.pNext).ok_or(VK_ERROR_FEATURE_NOT_PRESENT));
        let img = tri!(Image::new(device_of(device), &ci));
        // A replayed image has the identity of the one captured in the descriptors written for it.
        if let Some(c) = find::<VkOpaqueCaptureDataCreateInfoEXT>(ci.pNext) {
            if let Some(d) = c.pData.as_ref().filter(|d| !d.address.is_null() && d.size >= 8) {
                device_of(device).heap_objects.set_capture(img.id, (d.address as *const u64).read_unaligned());
            }
        }
        put(pImage, img.into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroyImage(device: VkDevice, image: VkImage, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreateImage.
    unsafe {
        device_of(device).report_unbinding(VK_OBJECT_TYPE_IMAGE, image.0);
        if !image.is_null() {
            device_of(device).heap_objects.forget_image(Image::arc_from_vk(image).id);
        }
        Image::destroy_vk(image)
    }
}

pub unsafe extern "system" fn vkCreateImageView(
    device: VkDevice,
    pCreateInfo: *const VkImageViewCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pView: *mut VkImageView,
) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        let ci = &*pCreateInfo;
        let view = tri!(ImageView::new(&Image::arc_from_vk(ci.image), ci));
        device_of(device).desc_objects.view_replayed(&view);
        put(pView, view.into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroyImageView(device: VkDevice, imageView: VkImageView, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreateImageView.
    unsafe { ImageView::destroy_vk(imageView) }
}

pub unsafe extern "system" fn vkCreateBufferView(
    device: VkDevice,
    pCreateInfo: *const VkBufferViewCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pView: *mut VkBufferView,
) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        let view = tri!(BufferView::from_create_info(device_of(device), &*pCreateInfo));
        put(pView, view.into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroyBufferView(device: VkDevice, bufferView: VkBufferView, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreateBufferView.
    unsafe { BufferView::destroy_vk(bufferView) }
}

pub unsafe extern "system" fn vkCreateSampler(
    device: VkDevice,
    pCreateInfo: *const VkSamplerCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pSampler: *mut VkSampler,
) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        let dev = device_of(device);
        let sampler = Sampler::new(dev, &*pCreateInfo);
        dev.desc_objects.sampler_replayed(&sampler);
        put(pSampler, sampler.into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroySampler(device: VkDevice, sampler: VkSampler, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreateSampler.
    unsafe { Sampler::destroy_vk(sampler) }
}

pub unsafe extern "system" fn vkCreateSamplerYcbcrConversion(
    device: VkDevice,
    pCreateInfo: *const VkSamplerYcbcrConversionCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pYcbcrConversion: *mut VkSamplerYcbcrConversion,
) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        let ci = &*pCreateInfo;
        // (A single-plane color format converts too, with the identity of RGB.)
        if crate::ycbcr::planar(ci.format).is_none() && crate::formats::format_info(ci.format).is_none() {
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        put(pYcbcrConversion, crate::ycbcr::Conversion::new(ci).into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkCreateSamplerYcbcrConversionKHR(
    device: VkDevice,
    pCreateInfo: *const VkSamplerYcbcrConversionCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pYcbcrConversion: *mut VkSamplerYcbcrConversion,
) -> VkResult {
    // SAFETY: as vkCreateSamplerYcbcrConversion.
    unsafe { vkCreateSamplerYcbcrConversion(device, pCreateInfo, pAllocator, pYcbcrConversion) }
}

pub unsafe extern "system" fn vkDestroySamplerYcbcrConversion(device: VkDevice, ycbcrConversion: VkSamplerYcbcrConversion, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreateSamplerYcbcrConversion.
    unsafe { crate::ycbcr::Conversion::destroy_vk(ycbcrConversion) }
}

pub unsafe extern "system" fn vkDestroySamplerYcbcrConversionKHR(device: VkDevice, ycbcrConversion: VkSamplerYcbcrConversion, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: as vkDestroySamplerYcbcrConversion.
    unsafe { vkDestroySamplerYcbcrConversion(device, ycbcrConversion, pAllocator) }
}

pub unsafe extern "system" fn vkCreateQueryPool(
    device: VkDevice,
    pCreateInfo: *const VkQueryPoolCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pQueryPool: *mut VkQueryPool,
) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        let ci = &*pCreateInfo;
        let pool = if ci.queryType == VK_QUERY_TYPE_PERFORMANCE_QUERY_KHR {
            let Some(p) = find::<VkQueryPoolPerformanceCreateInfoKHR>(ci.pNext) else { return VK_ERROR_FEATURE_NOT_PRESENT };
            tri!(QueryPool::performance(device_of(device), ci.queryCount, slice(p.pCounterIndices, p.counterIndexCount)))
        } else {
            tri!(QueryPool::with_statistics(device_of(device), ci.queryType, ci.queryCount, ci.pipelineStatistics))
        };
        put(pQueryPool, pool.into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroyQueryPool(device: VkDevice, queryPool: VkQueryPool, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreateQueryPool.
    unsafe { QueryPool::destroy_vk(queryPool) }
}

pub unsafe extern "system" fn vkResetQueryPool(device: VkDevice, queryPool: VkQueryPool, firstQuery: u32, queryCount: u32) {
    // SAFETY: a live pool handle.
    unsafe { QueryPool::from_vk(queryPool).reset(firstQuery, queryCount) }
}

pub unsafe extern "system" fn vkGetQueryPoolResults(
    device: VkDevice,
    queryPool: VkQueryPool,
    firstQuery: u32,
    queryCount: u32,
    dataSize: usize,
    pData: *mut c_void,
    stride: VkDeviceSize,
    flags: VkQueryResultFlags,
) -> VkResult {
    let _t = crate::apitime::time(crate::apitime::QUERY_RESULTS);
    // SAFETY: valid handles; `pData` has `dataSize` bytes.
    unsafe {
        // (A lost device's queries never become available: the call does not wait for them.)
        if device_of(device).lost_known() {
            return VK_ERROR_DEVICE_LOST;
        }
        let pool = QueryPool::from_vk(queryPool);
        let wide = flags & VK_QUERY_RESULT_64_BIT != 0;
        let word = if wide { 8 } else { 4 };
        // (The results of a performance query are `VkPerformanceCounterResultKHR`s, a union of eight bytes, whatever the flags say.)
        let value_word = if pool.is_performance() { 8 } else { word };
        let words = pool.words() as u64;
        let mut result = VK_SUCCESS;
        let wait = flags & VK_QUERY_RESULT_WAIT_BIT != 0;
        for (i, (values, available)) in pool.result_words_with(firstQuery, queryCount, wait).into_iter().enumerate() {
            let at = i as u64 * stride;
            let used = value_word * words + word * u64::from(flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT != 0);
            if at + used > dataSize as u64 {
                break;
            }
            let p = (pData as *mut u8).add(at as usize);
            if available || flags & VK_QUERY_RESULT_PARTIAL_BIT != 0 {
                for (k, value) in values.iter().enumerate() {
                    let q = p.add(k * value_word as usize);
                    if value_word == 8 {
                        (q as *mut u64).write_unaligned(*value);
                    } else {
                        (q as *mut u32).write_unaligned(*value as u32);
                    }
                }
            } else {
                result = VK_NOT_READY;
            }
            if flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT != 0 {
                let q = p.add((words * value_word) as usize);
                if wide {
                    (q as *mut u64).write_unaligned(available as u64);
                } else {
                    (q as *mut u32).write_unaligned(available as u32);
                }
            }
        }
        result
    }
}

pub unsafe extern "system" fn vkCreateRenderPass(
    device: VkDevice,
    pCreateInfo: *const VkRenderPassCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pRenderPass: *mut VkRenderPass,
) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        let rp = tri!(RenderPass::from_create_info(device_of(device), &*pCreateInfo));
        put(pRenderPass, rp.into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkCreateRenderPass2(
    device: VkDevice,
    pCreateInfo: *const VkRenderPassCreateInfo2,
    pAllocator: *const VkAllocationCallbacks,
    pRenderPass: *mut VkRenderPass,
) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        let rp = tri!(RenderPass::from_create_info2(device_of(device), &*pCreateInfo));
        subpass_merge_feedback(&*pCreateInfo);
        put(pRenderPass, rp.into_vk());
        VK_SUCCESS
    }
}

/// `VK_EXT_subpass_merge_feedback`: every subpass runs as a WebGPU render pass of its own, so none is merged with another.
///
/// # Safety
/// `ci` must be a valid create info whose feedback structures are writable.
unsafe fn subpass_merge_feedback(ci: &VkRenderPassCreateInfo2) {
    // SAFETY: valid chains and arrays.
    unsafe {
        let Some(feedback) = find::<VkRenderPassCreationFeedbackCreateInfoEXT>(ci.pNext) else { return };
        let disallowed = |chain| find::<VkRenderPassCreationControlEXT>(chain).is_some_and(|c| c.disallowMerging != 0);
        let all_disallowed = disallowed(ci.pNext);
        if let Some(out) = feedback.pRenderPassFeedback.as_mut() {
            out.postMergeSubpassCount = ci.subpassCount;
        }
        for (i, sp) in std::slice::from_raw_parts(ci.pSubpasses, ci.subpassCount as usize).iter().enumerate() {
            let Some(out) = find::<VkRenderPassSubpassFeedbackCreateInfoEXT>(sp.pNext).and_then(|f| f.pSubpassFeedback.as_mut()) else { continue };
            out.subpassMergeStatus = if all_disallowed || disallowed(sp.pNext) {
                VK_SUBPASS_MERGE_STATUS_DISALLOWED_EXT
            } else if ci.subpassCount == 1 {
                VK_SUBPASS_MERGE_STATUS_NOT_MERGED_SINGLE_SUBPASS_EXT
            } else {
                VK_SUBPASS_MERGE_STATUS_NOT_MERGED_UNSPECIFIED_EXT
            };
            out.postMergeIndex = i as u32;
            let why = b"each subpass is a render pass of its own\0";
            out.description = [0; VK_MAX_DESCRIPTION_SIZE];
            for (d, &b) in out.description.iter_mut().zip(why) {
                *d = b as _;
            }
        }
    }
}

pub unsafe extern "system" fn vkDestroyRenderPass(device: VkDevice, renderPass: VkRenderPass, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreateRenderPass.
    unsafe { RenderPass::destroy_vk(renderPass) }
}

pub unsafe extern "system" fn vkGetRenderAreaGranularity(device: VkDevice, renderPass: VkRenderPass, pGranularity: *mut VkExtent2D) {
    // SAFETY: valid output.
    unsafe { put(pGranularity, VkExtent2D { width: 1, height: 1 }) }
}

pub unsafe extern "system" fn vkCreateFramebuffer(
    device: VkDevice,
    pCreateInfo: *const VkFramebufferCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pFramebuffer: *mut VkFramebuffer,
) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        put(pFramebuffer, Framebuffer::from_create_info(&*pCreateInfo).into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroyFramebuffer(device: VkDevice, framebuffer: VkFramebuffer, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreateFramebuffer.
    unsafe { Framebuffer::destroy_vk(framebuffer) }
}
