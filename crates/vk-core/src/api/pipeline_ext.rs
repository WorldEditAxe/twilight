//! `VK_EXT_pipeline_properties`, `VK_KHR_pipeline_executable_properties` and `VK_KHR_pipeline_binary` (see
//! [`crate::pipeline_ext`]).

use std::ffi::c_void;
use std::sync::Arc;

use vk_types::*;

use super::{device_of, tri};
use crate::device::Device;
use crate::pipeline::Pipeline;
use crate::pipeline_ext::{self as ext, BinarySource, PipelineBinary, PipelineRecord};
use crate::util::{fixed_cstr, slice};

/// The record of a pipeline (`None`: it was not made through this driver's create commands).
///
/// # Safety
/// `pipeline` must be a live pipeline handle of `dev`.
unsafe fn record_of(dev: &Device, pipeline: VkPipeline) -> Option<Arc<PipelineRecord>> {
    // SAFETY: per the contract above.
    dev.pipeline_records.get(unsafe { Pipeline::from_vk(pipeline) }.id)
}

/// # Safety
/// `out` must be a valid output structure.
unsafe fn write_module_identifier(out: *mut VkShaderModuleIdentifierEXT, id: [u8; 32]) {
    // SAFETY: per the contract above.
    unsafe {
        (*out).identifierSize = id.len() as u32;
        (*out).identifier = id;
    }
}

pub unsafe extern "system" fn vkGetShaderModuleIdentifierEXT(device: VkDevice, shaderModule: VkShaderModule, pIdentifier: *mut VkShaderModuleIdentifierEXT) {
    // SAFETY: a live module and an output structure.
    unsafe { write_module_identifier(pIdentifier, ext::module_identifier(&crate::pipeline::ShaderModule::from_vk(shaderModule).words)) }
}

pub unsafe extern "system" fn vkGetShaderModuleCreateInfoIdentifierEXT(device: VkDevice, pCreateInfo: *const VkShaderModuleCreateInfo, pIdentifier: *mut VkShaderModuleIdentifierEXT) {
    // SAFETY: a valid create info and an output structure.
    unsafe {
        let ci = &*pCreateInfo;
        write_module_identifier(pIdentifier, ext::module_identifier(&Arc::new(slice(ci.pCode, (ci.codeSize / 4) as u32).to_vec())))
    }
}

pub unsafe extern "system" fn vkGetPipelinePropertiesEXT(device: VkDevice, pPipelineInfo: *const VkPipelineInfoKHR, pPipelineProperties: *mut VkBaseOutStructure) -> VkResult {
    // SAFETY: a live device and pipeline, and an output structure.
    unsafe {
        let Some(r) = record_of(device_of(device), (*pPipelineInfo).pipeline) else { return VK_ERROR_UNKNOWN };
        if (*pPipelineProperties).sType != VK_STRUCTURE_TYPE_PIPELINE_PROPERTIES_IDENTIFIER_EXT {
            return VK_ERROR_UNKNOWN;
        }
        (*(pPipelineProperties as *mut VkPipelinePropertiesIdentifierEXT)).pipelineIdentifier = r.identifier;
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkGetPipelineExecutablePropertiesKHR(
    device: VkDevice,
    pPipelineInfo: *const VkPipelineInfoKHR,
    pExecutableCount: *mut u32,
    pProperties: *mut VkPipelineExecutablePropertiesKHR,
) -> VkResult {
    // SAFETY: a live device and pipeline, and the two-call idiom.
    unsafe {
        let executables = record_of(device_of(device), (*pPipelineInfo).pipeline).map_or(Vec::new(), |r| ext::executables(&r));
        if pProperties.is_null() {
            *pExecutableCount = executables.len() as u32;
            return VK_SUCCESS;
        }
        let n = (*pExecutableCount as usize).min(executables.len());
        for (i, e) in executables.iter().take(n).enumerate() {
            let out = &mut *pProperties.add(i);
            out.stages = e.stages;
            out.name = fixed_cstr(&e.name);
            out.description = fixed_cstr(&e.description);
            out.subgroupSize = e.subgroup_size;
        }
        *pExecutableCount = n as u32;
        if n < executables.len() {
            VK_INCOMPLETE
        } else {
            VK_SUCCESS
        }
    }
}

pub unsafe extern "system" fn vkGetPipelineExecutableStatisticsKHR(
    device: VkDevice,
    pExecutableInfo: *const VkPipelineExecutableInfoKHR,
    pStatisticCount: *mut u32,
    pStatistics: *mut VkPipelineExecutableStatisticKHR,
) -> VkResult {
    // SAFETY: a live device and pipeline, and the two-call idiom.
    unsafe {
        let info = &*pExecutableInfo;
        let stats = record_of(device_of(device), info.pipeline).map_or(Vec::new(), |r| ext::statistics(&r, info.executableIndex as usize));
        if pStatistics.is_null() {
            *pStatisticCount = stats.len() as u32;
            return VK_SUCCESS;
        }
        let n = (*pStatisticCount as usize).min(stats.len());
        for (i, s) in stats.iter().take(n).enumerate() {
            let out = &mut *pStatistics.add(i);
            out.name = fixed_cstr(s.name);
            out.description = fixed_cstr(s.description);
            out.format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
            out.value = VkPipelineExecutableStatisticValueKHR { u64: s.value };
        }
        *pStatisticCount = n as u32;
        if n < stats.len() {
            VK_INCOMPLETE
        } else {
            VK_SUCCESS
        }
    }
}

pub unsafe extern "system" fn vkGetPipelineExecutableInternalRepresentationsKHR(
    device: VkDevice,
    pExecutableInfo: *const VkPipelineExecutableInfoKHR,
    pInternalRepresentationCount: *mut u32,
    pInternalRepresentations: *mut VkPipelineExecutableInternalRepresentationKHR,
) -> VkResult {
    // SAFETY: a live device and pipeline, and the two-call idiom (twice over: a representation's data is another).
    unsafe {
        let info = &*pExecutableInfo;
        let reps = record_of(device_of(device), info.pipeline).map_or(Vec::new(), |r| ext::representations(&r, info.executableIndex as usize));
        if pInternalRepresentations.is_null() {
            *pInternalRepresentationCount = reps.len() as u32;
            return VK_SUCCESS;
        }
        let n = (*pInternalRepresentationCount as usize).min(reps.len());
        let mut result = if n < reps.len() { VK_INCOMPLETE } else { VK_SUCCESS };
        for (i, rep) in reps.iter().take(n).enumerate() {
            let out = &mut *pInternalRepresentations.add(i);
            out.name = fixed_cstr(&rep.name);
            out.description = fixed_cstr(&rep.description);
            out.isText = rep.is_text as VkBool32;
            if out.pData.is_null() {
                out.dataSize = rep.data.len();
            } else {
                let m = out.dataSize.min(rep.data.len());
                std::ptr::copy_nonoverlapping(rep.data.as_ptr(), out.pData as *mut u8, m);
                out.dataSize = m;
                if m < rep.data.len() {
                    result = VK_INCOMPLETE;
                }
            }
        }
        *pInternalRepresentationCount = n as u32;
        result
    }
}

// ---- VK_KHR_pipeline_binary ----

/// Writes a key into the application's structure (its `sType` and `pNext` stay).
///
/// # Safety
/// `out` must be valid for writes.
unsafe fn write_key(out: *mut VkPipelineBinaryKeyKHR, key: &VkPipelineBinaryKeyKHR) {
    // SAFETY: per the contract above.
    unsafe {
        (*out).keySize = key.keySize;
        (*out).key = key.key;
    }
}

pub unsafe extern "system" fn vkGetPipelineKeyKHR(device: VkDevice, pPipelineCreateInfo: *const VkPipelineCreateInfoKHR, pPipelineKey: *mut VkPipelineBinaryKeyKHR) -> VkResult {
    // SAFETY: a live device, a valid create info chain and output.
    unsafe {
        let key = tri!(ext::pipeline_key(device_of(device), pPipelineCreateInfo));
        write_key(pPipelineKey, &key);
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkCreatePipelineBinariesKHR(
    device: VkDevice,
    pCreateInfo: *const VkPipelineBinaryCreateInfoKHR,
    pAllocator: *const VkAllocationCallbacks,
    pBinaries: *mut VkPipelineBinaryHandlesInfoKHR,
) -> VkResult {
    // SAFETY: a live device, valid structures and handles.
    unsafe {
        let ci = &*pCreateInfo;
        let out = &mut *pBinaries;
        let made = if let Some(kd) = ci.pKeysAndDataInfo.as_ref() {
            let (keys, datas) = (slice(kd.pPipelineBinaryKeys, kd.binaryCount), slice(kd.pPipelineBinaryData, kd.binaryCount));
            let mut items: Vec<(&[u8], [u8; 32])> = Vec::new();
            for (k, d) in keys.iter().zip(datas) {
                let Ok(key) = <[u8; 32]>::try_from(&k.key[..(k.keySize as usize).min(VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR)]) else { return VK_ERROR_INITIALIZATION_FAILED };
                items.push((if d.pData.is_null() { &[] } else { std::slice::from_raw_parts(d.pData as *const u8, d.dataSize) }, key));
            }
            tri!(ext::create_binaries(BinarySource::Data(&items)))
        } else if ci.pipeline.0 != 0 {
            let Some(r) = record_of(device_of(device), ci.pipeline) else { return VK_ERROR_INITIALIZATION_FAILED };
            tri!(ext::create_binaries(BinarySource::Pipeline(&r)))
        } else if !ci.pPipelineCreateInfo.is_null() {
            // The driver keeps no binaries of its own (`pipelineBinaryInternalCache` is false): none is there.
            out.pipelineBinaryCount = 0;
            return VK_PIPELINE_BINARY_MISSING_KHR;
        } else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        let total = made.len();
        if out.pPipelineBinaries.is_null() {
            out.pipelineBinaryCount = total as u32;
            return VK_SUCCESS;
        }
        let n = (out.pipelineBinaryCount as usize).min(total);
        for (i, b) in made.into_iter().take(n).enumerate() {
            out.pPipelineBinaries.add(i).write(b.into_vk());
        }
        out.pipelineBinaryCount = n as u32;
        if n < total {
            VK_INCOMPLETE
        } else {
            VK_SUCCESS
        }
    }
}

pub unsafe extern "system" fn vkDestroyPipelineBinaryKHR(device: VkDevice, pipelineBinary: VkPipelineBinaryKHR, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreatePipelineBinariesKHR.
    unsafe { PipelineBinary::destroy_vk(pipelineBinary) }
}

pub unsafe extern "system" fn vkGetPipelineBinaryDataKHR(
    device: VkDevice,
    pInfo: *const VkPipelineBinaryDataInfoKHR,
    pPipelineBinaryKey: *mut VkPipelineBinaryKeyKHR,
    pPipelineBinaryDataSize: *mut usize,
    pPipelineBinaryData: *mut c_void,
) -> VkResult {
    // SAFETY: a live binary and the two-call idiom.
    unsafe {
        let b = PipelineBinary::from_vk((*pInfo).pipelineBinary);
        write_key(pPipelineBinaryKey, &b.vk_key());
        let data = b.data();
        if pPipelineBinaryData.is_null() {
            *pPipelineBinaryDataSize = data.len();
            return VK_SUCCESS;
        }
        if *pPipelineBinaryDataSize < data.len() {
            *pPipelineBinaryDataSize = data.len();
            return VK_ERROR_NOT_ENOUGH_SPACE_KHR;
        }
        std::ptr::copy_nonoverlapping(data.as_ptr(), pPipelineBinaryData as *mut u8, data.len());
        *pPipelineBinaryDataSize = data.len();
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkReleaseCapturedPipelineDataKHR(device: VkDevice, pInfo: *const VkReleaseCapturedPipelineDataInfoKHR, pAllocator: *const VkAllocationCallbacks) -> VkResult {
    // SAFETY: a live device and pipeline.
    unsafe {
        if let Some(r) = record_of(device_of(device), (*pInfo).pipeline) {
            r.release_captured_data();
        }
    }
    VK_SUCCESS
}
