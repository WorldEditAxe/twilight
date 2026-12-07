//! `VK_ARM_tensors`: tensors, their views, their memory and the copies between them (see [`crate::tensor`]).

use std::ffi::c_void;

use vk_types::*;

use super::{cmd_of, device_of, put, tri};
use crate::command::Cmd;
use crate::memory::DeviceMemory;
use crate::tensor::{Tensor, TensorView};
use crate::util::slice;

pub unsafe extern "system" fn vkCreateTensorARM(
    device: VkDevice,
    pCreateInfo: *const VkTensorCreateInfoARM,
    pAllocator: *const VkAllocationCallbacks,
    pTensor: *mut VkTensorARM,
) -> VkResult {
    // SAFETY: valid handles and a valid create info.
    unsafe {
        let tensor = tri!(Tensor::from_create_info(device_of(device), &*pCreateInfo));
        put(pTensor, tensor.into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroyTensorARM(device: VkDevice, tensor: VkTensorARM, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreateTensorARM.
    unsafe { Tensor::destroy_vk(tensor) }
}

pub unsafe extern "system" fn vkCreateTensorViewARM(
    device: VkDevice,
    pCreateInfo: *const VkTensorViewCreateInfoARM,
    pAllocator: *const VkAllocationCallbacks,
    pView: *mut VkTensorViewARM,
) -> VkResult {
    // SAFETY: valid handles and a valid create info naming a live tensor.
    unsafe {
        let view = tri!(TensorView::from_create_info(device_of(device), &*pCreateInfo));
        put(pView, view.into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroyTensorViewARM(device: VkDevice, tensorView: VkTensorViewARM, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreateTensorViewARM.
    unsafe { TensorView::destroy_vk(tensorView) }
}

pub unsafe extern "system" fn vkGetTensorMemoryRequirementsARM(
    device: VkDevice,
    pInfo: *const VkTensorMemoryRequirementsInfoARM,
    pMemoryRequirements: *mut VkMemoryRequirements2,
) {
    // SAFETY: valid handles and output chain.
    unsafe {
        (*pMemoryRequirements).memoryRequirements = Tensor::from_vk((*pInfo).tensor).requirements();
        if let Some(d) = crate::util::find_mut::<VkMemoryDedicatedRequirements>((*pMemoryRequirements).pNext) {
            d.prefersDedicatedAllocation = 0;
            d.requiresDedicatedAllocation = 0;
        }
    }
}

pub unsafe extern "system" fn vkGetDeviceTensorMemoryRequirementsARM(
    device: VkDevice,
    pInfo: *const VkDeviceTensorMemoryRequirementsARM,
    pMemoryRequirements: *mut VkMemoryRequirements2,
) {
    // SAFETY: valid handles, create info and output chain.
    unsafe {
        let requirements = match Tensor::requirements_of(device_of(device), &*(*pInfo).pCreateInfo) {
            Ok(r) => r,
            // (A description no tensor could be made from has no requirements: all zeros.)
            Err(_) => VkMemoryRequirements { size: 0, alignment: 0, memoryTypeBits: 0 },
        };
        (*pMemoryRequirements).memoryRequirements = requirements;
        if let Some(d) = crate::util::find_mut::<VkMemoryDedicatedRequirements>((*pMemoryRequirements).pNext) {
            d.prefersDedicatedAllocation = 0;
            d.requiresDedicatedAllocation = 0;
        }
    }
}

pub unsafe extern "system" fn vkBindTensorMemoryARM(device: VkDevice, bindInfoCount: u32, pBindInfos: *const VkBindTensorMemoryInfoARM) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        let dev = device_of(device);
        for b in slice(pBindInfos, bindInfoCount) {
            let (tensor, memory) = (Tensor::arc_from_vk(b.tensor), DeviceMemory::arc_from_vk(b.memory));
            let r = tensor.bind(memory.clone(), b.memoryOffset);
            if r != VK_SUCCESS {
                return r;
            }
            dev.report_binding(VK_OBJECT_TYPE_TENSOR_ARM, b.tensor.0, dev.report_base(&memory) + b.memoryOffset, tensor.shape.size);
        }
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkCmdCopyTensorARM(commandBuffer: VkCommandBuffer, pCopyTensorInfo: *const VkCopyTensorInfoARM) {
    // SAFETY: a recording command buffer and a valid copy info.
    unsafe {
        let info = &*pCopyTensorInfo;
        let src_dims = &Tensor::from_vk(info.srcTensor).shape.dims;
        // (A null offset is zero, and a null extent is the whole tensor.)
        let regions = slice(info.pRegions, info.regionCount)
            .iter()
            .map(|r| {
                let n = r.dimensionCount;
                let offset = |p: *const u64| if p.is_null() { vec![0; n as usize] } else { slice(p, n).to_vec() };
                let extent = if r.pExtent.is_null() { src_dims.clone() } else { slice(r.pExtent, n).to_vec() };
                (offset(r.pSrcOffset), offset(r.pDstOffset), extent)
            })
            .collect();
        cmd_of(commandBuffer).record(Cmd::CopyTensor { src: Tensor::arc_from_vk(info.srcTensor), dst: Tensor::arc_from_vk(info.dstTensor), regions });
    }
}

/// No handle type a tensor could be exported to or imported from is supported.
pub unsafe extern "system" fn vkGetPhysicalDeviceExternalTensorPropertiesARM(
    physicalDevice: VkPhysicalDevice,
    pExternalTensorInfo: *const VkPhysicalDeviceExternalTensorInfoARM,
    pExternalTensorProperties: *mut VkExternalTensorPropertiesARM,
) {
    // SAFETY: a valid output structure.
    unsafe {
        (*pExternalTensorProperties).externalMemoryProperties = VkExternalMemoryProperties { externalMemoryFeatures: 0, exportFromImportedHandleTypes: 0, compatibleHandleTypes: 0 };
    }
}

pub unsafe extern "system" fn vkGetTensorOpaqueCaptureDataARM(device: VkDevice, tensorCount: u32, pTensors: *const VkTensorARM, pDatas: *mut VkHostAddressRangeEXT) -> VkResult {
    // SAFETY: `tensorCount` live tensors; each range holds the capture data size.
    unsafe {
        for (i, &t) in slice(pTensors, tensorCount).iter().enumerate() {
            let range = &*pDatas.add(i);
            if range.size < 8 {
                return VK_ERROR_NOT_ENOUGH_SPACE_KHR;
            }
            (range.address as *mut u64).write_unaligned(Tensor::from_vk(t).id);
        }
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkGetTensorOpaqueCaptureDescriptorDataARM(device: VkDevice, pInfo: *const VkTensorCaptureDescriptorDataInfoARM, pData: *mut c_void) -> VkResult {
    // SAFETY: a live tensor; `pData` holds the capture data size.
    unsafe { (pData as *mut u64).write_unaligned(Tensor::from_vk((*pInfo).tensor).id) };
    VK_SUCCESS
}

pub unsafe extern "system" fn vkGetTensorViewOpaqueCaptureDescriptorDataARM(device: VkDevice, pInfo: *const VkTensorViewCaptureDescriptorDataInfoARM, pData: *mut c_void) -> VkResult {
    // SAFETY: a live view; `pData` holds the capture data size.
    unsafe { (pData as *mut u64).write_unaligned(TensorView::from_vk((*pInfo).tensorView).tensor.id) };
    VK_SUCCESS
}
