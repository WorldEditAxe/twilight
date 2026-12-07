//! Calibrated timestamps, validation caches, deferred host operations, device faults and the device memory
//! priority, with the property structures of these and of `VK_EXT_pci_bus_info`.

use std::ffi::c_void;
use std::time::Duration;

use crate::clock::Instant;

use vk_types::*;

use super::features::reset;
use super::{device_of, put, tri};
use crate::memory::DeviceMemory;
use crate::misc_ext::{calibrate_on, fault_description, fault_vendor_binary, time_domains, DeferredOperation, ValidationCache};
use crate::util::{enumerate, fixed_cstr, slice};

// ---- VK_KHR_calibrated_timestamps (VK_EXT_calibrated_timestamps is its alias) ----

pub unsafe extern "system" fn vkGetPhysicalDeviceCalibrateableTimeDomainsKHR(
    physicalDevice: VkPhysicalDevice,
    pTimeDomainCount: *mut u32,
    pTimeDomains: *mut VkTimeDomainKHR,
) -> VkResult {
    // SAFETY: valid per the two-call idiom.
    unsafe { enumerate(&time_domains(), pTimeDomainCount, pTimeDomains) }
}

pub unsafe extern "system" fn vkGetCalibratedTimestampsKHR(
    device: VkDevice,
    timestampCount: u32,
    pTimestampInfos: *const VkCalibratedTimestampInfoKHR,
    pTimestamps: *mut u64,
    pMaxDeviation: *mut u64,
) -> VkResult {
    // SAFETY: valid arrays and outputs.
    unsafe {
        let domains: Vec<VkTimeDomainKHR> = slice(pTimestampInfos, timestampCount).iter().map(|i| i.timeDomain).collect();
        let (stamps, deviation) = tri!(calibrate_on(device_of(device), &domains));
        std::ptr::copy_nonoverlapping(stamps.as_ptr(), pTimestamps, stamps.len());
        put(pMaxDeviation, deviation);
        VK_SUCCESS
    }
}

// ---- VK_EXT_validation_cache ----

pub unsafe extern "system" fn vkCreateValidationCacheEXT(
    device: VkDevice,
    pCreateInfo: *const VkValidationCacheCreateInfoEXT,
    pAllocator: *const VkAllocationCallbacks,
    pValidationCache: *mut VkValidationCacheEXT,
) -> VkResult {
    // SAFETY: valid create info with `initialDataSize` bytes at `pInitialData`.
    unsafe {
        let ci = &*pCreateInfo;
        let initial = if ci.pInitialData.is_null() { &[][..] } else { std::slice::from_raw_parts(ci.pInitialData as *const u8, ci.initialDataSize) };
        put(pValidationCache, ValidationCache::new(initial).into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroyValidationCacheEXT(device: VkDevice, validationCache: VkValidationCacheEXT, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreateValidationCacheEXT.
    unsafe { ValidationCache::destroy_vk(validationCache) }
}

pub unsafe extern "system" fn vkGetValidationCacheDataEXT(device: VkDevice, validationCache: VkValidationCacheEXT, pDataSize: *mut usize, pData: *mut c_void) -> VkResult {
    // SAFETY: a live cache and the two-call idiom.
    unsafe {
        let data = ValidationCache::from_vk(validationCache).data();
        if pData.is_null() {
            *pDataSize = data.len();
            return VK_SUCCESS;
        }
        let n = (*pDataSize).min(data.len());
        std::ptr::copy_nonoverlapping(data.as_ptr(), pData as *mut u8, n);
        *pDataSize = n;
        if n < data.len() {
            VK_INCOMPLETE
        } else {
            VK_SUCCESS
        }
    }
}

pub unsafe extern "system" fn vkMergeValidationCachesEXT(device: VkDevice, dstCache: VkValidationCacheEXT, srcCacheCount: u32, pSrcCaches: *const VkValidationCacheEXT) -> VkResult {
    // SAFETY: live caches.
    unsafe {
        let dst = ValidationCache::from_vk(dstCache);
        for &s in slice(pSrcCaches, srcCacheCount) {
            dst.merge(ValidationCache::from_vk(s));
        }
    }
    VK_SUCCESS
}

// ---- VK_KHR_deferred_host_operations ----

pub unsafe extern "system" fn vkCreateDeferredOperationKHR(device: VkDevice, pAllocator: *const VkAllocationCallbacks, pDeferredOperation: *mut VkDeferredOperationKHR) -> VkResult {
    // SAFETY: valid output.
    unsafe { put(pDeferredOperation, DeferredOperation::new().into_vk()) };
    VK_SUCCESS
}

pub unsafe extern "system" fn vkDestroyDeferredOperationKHR(device: VkDevice, operation: VkDeferredOperationKHR, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreateDeferredOperationKHR.
    unsafe { DeferredOperation::destroy_vk(operation) }
}

/// One thread can join: the work of an operation is done by the command that has it, before that returns, so a
/// thread that joins finds nothing left to do.
pub unsafe extern "system" fn vkGetDeferredOperationMaxConcurrencyKHR(device: VkDevice, operation: VkDeferredOperationKHR) -> u32 {
    1
}

pub unsafe extern "system" fn vkGetDeferredOperationResultKHR(device: VkDevice, operation: VkDeferredOperationKHR) -> VkResult {
    // SAFETY: a live operation.
    unsafe { DeferredOperation::from_vk(operation).result() }
}

pub unsafe extern "system" fn vkDeferredOperationJoinKHR(device: VkDevice, operation: VkDeferredOperationKHR) -> VkResult {
    // The operation is complete.
    VK_SUCCESS
}

// ---- VK_EXT_device_fault and VK_KHR_device_fault ----

/// The fault a lost device suffered: WebGPU says that the device was lost and why, nothing more, so there are no
/// address records and no vendor information; the vendor binary is the header of the device (see `fault_vendor_binary`),
/// cut to the space the application gives (`VK_INCOMPLETE`).
pub unsafe extern "system" fn vkGetDeviceFaultInfoEXT(device: VkDevice, pFaultCounts: *mut VkDeviceFaultCountsEXT, pFaultInfo: *mut VkDeviceFaultInfoEXT) -> VkResult {
    // SAFETY: a live device and valid outputs.
    unsafe {
        let dev = device_of(device);
        let counts = &mut *pFaultCounts;
        let binary = fault_vendor_binary(dev);
        let space = counts.vendorBinarySize as usize;
        (counts.addressInfoCount, counts.vendorInfoCount, counts.vendorBinarySize) = (0, 0, binary.len() as u64);
        let Some(info) = pFaultInfo.as_mut() else { return VK_SUCCESS };
        info.description = fixed_cstr(&fault_description(dev).unwrap_or_default());
        if info.pVendorBinaryData.is_null() {
            counts.vendorBinarySize = 0;
            return VK_SUCCESS;
        }
        let size = space.min(binary.len());
        std::ptr::copy_nonoverlapping(binary.as_ptr(), info.pVendorBinaryData as *mut u8, size);
        counts.vendorBinarySize = size as u64;
        if size < binary.len() { VK_INCOMPLETE } else { VK_SUCCESS }
    }
}

/// The report of a lost device, given out once.
fn fault_report(description: &str) -> VkDeviceFaultInfoKHR {
    let none = VkDeviceFaultAddressInfoKHR { addressType: VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_KHR, reportedAddress: 0, addressPrecision: 0 };
    VkDeviceFaultInfoKHR {
        sType: VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_KHR,
        pNext: std::ptr::null_mut(),
        flags: VK_DEVICE_FAULT_FLAG_DEVICE_LOST_KHR,
        groupId: 0,
        description: fixed_cstr(description),
        faultAddressInfo: none,
        instructionAddressInfo: none,
        vendorInfo: VkDeviceFaultVendorInfoKHR { description: fixed_cstr(""), vendorFaultCode: 0, vendorFaultData: 0 },
    }
}

/// With a null `pFaultInfo` the number of reports waiting is returned; otherwise up to `*pFaultCounts` reports are
/// written and taken (`VK_INCOMPLETE` when more waited). With none waiting the call waits up to `timeout` nanoseconds
/// for the device to be lost, then returns `VK_TIMEOUT` with a count of 0.
pub unsafe extern "system" fn vkGetDeviceFaultReportsKHR(device: VkDevice, timeout: u64, pFaultCounts: *mut u32, pFaultInfo: *mut VkDeviceFaultInfoKHR) -> VkResult {
    // SAFETY: a live device and valid outputs.
    unsafe {
        let dev = device_of(device);
        let start = Instant::now();
        let pending = loop {
            if !dev.faults.is_taken() {
                if let Some(d) = fault_description(dev) {
                    break Some(d);
                }
            }
            let waited = start.elapsed();
            if waited >= Duration::from_nanos(timeout) {
                break None;
            }
            crate::clock::sleep((Duration::from_nanos(timeout) - waited).min(Duration::from_millis(1)));
        };
        let Some(description) = pending else {
            *pFaultCounts = 0;
            return VK_TIMEOUT;
        };
        if pFaultInfo.is_null() {
            *pFaultCounts = 1;
            return VK_SUCCESS;
        }
        if *pFaultCounts == 0 {
            return VK_INCOMPLETE;
        }
        // (The report is the whole of the structure: the application's pNext chain stays.)
        let next = (*pFaultInfo).pNext;
        let mut report = fault_report(&description);
        report.pNext = next;
        pFaultInfo.write(report);
        dev.faults.take();
        *pFaultCounts = 1;
        VK_SUCCESS
    }
}

/// The vendor binary is the header of the device (`fault_vendor_binary`; empty while the device is not lost): without
/// space for it the size is given, with too little `VK_ERROR_NOT_ENOUGH_SPACE_KHR` and nothing written. The messages of the
/// shaders that aborted (`VK_KHR_shader_abort`) are the frames the fault buffer held: each an 8-byte length, then the
/// message padded to 8 bytes (`VK_INCOMPLETE` when the application's space is smaller).
pub unsafe extern "system" fn vkGetDeviceFaultDebugInfoKHR(device: VkDevice, pDebugInfo: *mut VkDeviceFaultDebugInfoKHR) -> VkResult {
    // SAFETY: a live device and valid outputs.
    unsafe {
        let dev = device_of(device);
        let binary = fault_vendor_binary(dev);
        let info = &mut *pDebugInfo;
        let mut result = VK_SUCCESS;
        if info.pVendorBinaryData.is_null() {
            info.vendorBinarySize = binary.len() as u32;
        } else if (info.vendorBinarySize as usize) < binary.len() {
            info.vendorBinarySize = binary.len() as u32;
            result = VK_ERROR_NOT_ENOUGH_SPACE_KHR;
        } else {
            std::ptr::copy_nonoverlapping(binary.as_ptr(), info.pVendorBinaryData as *mut u8, binary.len());
            info.vendorBinarySize = binary.len() as u32;
        }
        let mut n = (*pDebugInfo).pNext as *mut VkBaseOutStructure;
        while !n.is_null() {
            if (*n).sType == VK_STRUCTURE_TYPE_DEVICE_FAULT_SHADER_ABORT_MESSAGE_INFO_KHR {
                let info = &mut *(n as *mut VkDeviceFaultShaderAbortMessageInfoKHR);
                let messages = dev.abort_messages().unwrap_or_default();
                if info.pMessageData.is_null() {
                    info.messageDataSize = messages.len() as u64;
                } else {
                    let size = (info.messageDataSize as usize).min(messages.len());
                    std::ptr::copy_nonoverlapping(messages.as_ptr(), info.pMessageData as *mut u8, size);
                    if size < messages.len() && result == VK_SUCCESS {
                        result = VK_INCOMPLETE;
                    }
                    info.messageDataSize = size as u64;
                }
            }
            n = (*n).pNext;
        }
        result
    }
}

// ---- VK_EXT_pageable_device_local_memory ----

pub unsafe extern "system" fn vkSetDeviceMemoryPriorityEXT(device: VkDevice, memory: VkDeviceMemory, priority: f32) {
    // SAFETY: a live memory handle.
    unsafe { DeviceMemory::from_vk(memory).set_priority(priority) }
}

// ---- Properties ----

/// The property structures of the extensions of this file and of `VK_EXT_pci_bus_info`, for the structures of the chain
/// `fill_properties2` does not know.
///
/// # Safety
/// `n` must start a structure of the type its `sType` names, valid for writes.
pub(super) unsafe fn fill_extension_properties(n: *mut VkBaseOutStructure) {
    // SAFETY: per the contract above.
    unsafe {
        match (*n).sType {
            // The device is virtual: it has no place on a PCI bus.
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT => {
                reset::<VkPhysicalDevicePCIBusInfoPropertiesEXT>(n);
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_PROPERTIES_KHR => {
                reset::<VkPhysicalDeviceFaultPropertiesKHR>(n).maxDeviceFaultCount = 1;
            }
            // (The shader is rewritten with one scalar instruction per component, so a long vector has a cost the limit bounds.)
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_LONG_VECTOR_PROPERTIES_EXT => {
                reset::<VkPhysicalDeviceShaderLongVectorPropertiesEXT>(n).maxVectorComponents = 1024;
            }
            // The device is virtual: the figures of the vendor structures are those of one small unit of the size of a subgroup.
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD => {
                let p = reset::<VkPhysicalDeviceShaderCorePropertiesAMD>(n);
                (p.shaderEngineCount, p.shaderArraysPerEngineCount, p.computeUnitsPerShaderArray) = (1, 1, 1);
                (p.simdPerComputeUnit, p.wavefrontsPerSimd, p.wavefrontSize) = (4, 10, 32);
                (p.sgprsPerSimd, p.minSgprAllocation, p.maxSgprAllocation, p.sgprAllocationGranularity) = (512, 16, 104, 8);
                (p.vgprsPerSimd, p.minVgprAllocation, p.maxVgprAllocation, p.vgprAllocationGranularity) = (256, 4, 256, 4);
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_2_AMD => {
                reset::<VkPhysicalDeviceShaderCoreProperties2AMD>(n).activeComputeUnitCount = 1;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_ARM => {
                let p = reset::<VkPhysicalDeviceShaderCorePropertiesARM>(n);
                (p.pixelRate, p.texelRate, p.fmaRate) = (1, 1, 1);
            }
            // One streaming multiprocessor with one warp: every invocation is warp 0 of SM 0.
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV => {
                let p = reset::<VkPhysicalDeviceShaderSMBuiltinsPropertiesNV>(n);
                (p.shaderSMCount, p.shaderWarpsPerSM) = (1, 1);
            }
            // (Only the enumerants of a pixel's fragment of a size are rates of the device: `crate::fsr::Rate::of_enum`.)
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_ENUMS_PROPERTIES_NV => {
                reset::<VkPhysicalDeviceFragmentShadingRateEnumsPropertiesNV>(n).maxFragmentShadingRateInvocationCount = VK_SAMPLE_COUNT_1_BIT;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ALIGNMENT_CONTROL_PROPERTIES_MESA => {
                reset::<VkPhysicalDeviceImageAlignmentControlPropertiesMESA>(n).supportedImageAlignmentMask = 256;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ABORT_PROPERTIES_KHR => {
                reset::<VkPhysicalDeviceShaderAbortPropertiesKHR>(n).maxShaderAbortMessageSize = crate::abort_gpu::MAX_MESSAGE_SIZE;
            }
            // The reads are of copies of the attachments, which hold every sample of a pixel; a helper invocation reads its own pixel's.
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TILE_IMAGE_PROPERTIES_EXT => {
                let p = reset::<VkPhysicalDeviceShaderTileImagePropertiesEXT>(n);
                p.shaderTileImageReadSampleFromPixelRateInvocation = VK_TRUE;
                p.shaderTileImageReadFromHelperInvocation = VK_TRUE;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_PROPERTIES_EXT => {
                let p = reset::<VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT>(n);
                p.maxIndirectPipelineCount = crate::dgc::MAX_ENTRIES;
                p.maxIndirectShaderObjectCount = crate::dgc::MAX_ENTRIES;
                p.maxIndirectSequenceCount = crate::dgc::MAX_SEQUENCES;
                p.maxIndirectCommandsTokenCount = crate::dgc::MAX_TOKENS;
                p.maxIndirectCommandsTokenOffset = crate::dgc::MAX_TOKEN_OFFSET;
                p.maxIndirectCommandsIndirectStride = crate::dgc::MAX_STRIDE;
                p.supportedIndirectCommandsInputModes = VK_INDIRECT_COMMANDS_INPUT_MODE_VULKAN_INDEX_BUFFER_EXT | VK_INDIRECT_COMMANDS_INPUT_MODE_DXGI_INDEX_BUFFER_EXT;
                p.supportedIndirectCommandsShaderStages = crate::dgc::STAGES;
                p.supportedIndirectCommandsShaderStagesPipelineBinding = crate::dgc::STAGES;
                p.supportedIndirectCommandsShaderStagesShaderBinding = crate::dgc::STAGES;
                p.deviceGeneratedCommandsTransformFeedback = VK_TRUE;
                p.deviceGeneratedCommandsMultiDrawIndirectCount = VK_TRUE;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_PROPERTIES_NV => {
                let p = reset::<VkPhysicalDeviceDeviceGeneratedCommandsPropertiesNV>(n);
                p.maxGraphicsShaderGroupCount = crate::dgc_nv::MAX_SHADER_GROUPS;
                p.maxIndirectSequenceCount = crate::dgc::MAX_SEQUENCES;
                p.maxIndirectCommandsTokenCount = crate::dgc::MAX_TOKENS;
                p.maxIndirectCommandsStreamCount = crate::dgc_nv::MAX_STREAMS;
                p.maxIndirectCommandsTokenOffset = crate::dgc::MAX_TOKEN_OFFSET;
                p.maxIndirectCommandsStreamStride = crate::dgc::MAX_STRIDE;
                p.minSequencesCountBufferOffsetAlignment = crate::dgc_nv::MIN_ALIGNMENT;
                p.minSequencesIndexBufferOffsetAlignment = crate::dgc_nv::MIN_ALIGNMENT;
                p.minIndirectCommandsBufferOffsetAlignment = crate::dgc_nv::MIN_ALIGNMENT;
            }
            // Binaries are made of what an application kept; nothing is cached inside the driver.
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_PROPERTIES_KHR => {
                reset::<VkPhysicalDevicePipelineBinaryPropertiesKHR>(n);
            }
            _ => {}
        }
    }
}
