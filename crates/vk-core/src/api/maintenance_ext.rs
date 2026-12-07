//! `VK_KHR_maintenance7` to `VK_KHR_maintenance10`: the properties they add and the queries and commands of their own.

use vk_types::*;

use super::features::reset;
use crate::instance::PhysicalDevice;
use crate::maintenance_ext::layered_apis;
use crate::util::fixed_cstr;

/// The property structures of the four extensions (and the list of layered implementations of `VK_KHR_maintenance7`).
/// `false` for the structures of other extensions.
///
/// # Safety
/// `n` must start a structure of the type its `sType` names, valid for writes.
pub(super) unsafe fn fill_properties(pd: &PhysicalDevice, n: *mut VkBaseOutStructure) -> bool {
    // SAFETY: per the contract above.
    unsafe {
        match (*n).sType {
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_PROPERTIES_KHR => {
                let v = reset::<VkPhysicalDeviceMaintenance7PropertiesKHR>(n);
                // (No fragment shading rate attachments are offered.)
                v.robustFragmentShadingRateAttachmentAccess = 0;
                v.separateDepthStencilAttachmentAccess = 1;
                // The dynamic buffers of a set are counted against WebGPU's limits per pipeline layout; the set cannot
                // hold more than the layout; the ones that are updated after bind are counted the same (`indexing_limits`).
                v.maxDescriptorSetTotalUniformBuffersDynamic = pd.limits.maxDescriptorSetUniformBuffersDynamic;
                v.maxDescriptorSetTotalStorageBuffersDynamic = pd.limits.maxDescriptorSetStorageBuffersDynamic;
                v.maxDescriptorSetTotalBuffersDynamic = pd.limits.maxDescriptorSetUniformBuffersDynamic + pd.limits.maxDescriptorSetStorageBuffersDynamic;
                v.maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic = pd.limits.maxDescriptorSetUniformBuffersDynamic;
                v.maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic = pd.limits.maxDescriptorSetStorageBuffersDynamic;
                v.maxDescriptorSetUpdateAfterBindTotalBuffersDynamic = v.maxDescriptorSetTotalBuffersDynamic;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LAYERED_API_PROPERTIES_LIST_KHR => {
                let list = &mut *(n as *mut VkPhysicalDeviceLayeredApiPropertiesListKHR);
                let apis = layered_apis(pd.adapter.info());
                if list.pLayeredApis.is_null() {
                    list.layeredApiCount = apis.len() as u32;
                    return true;
                }
                let count = apis.len().min(list.layeredApiCount as usize);
                for (i, api) in apis.iter().take(count).enumerate() {
                    let out = &mut *list.pLayeredApis.add(i);
                    out.vendorID = api.vendor_id;
                    out.deviceID = api.device_id;
                    out.layeredAPI = api.api;
                    out.deviceName = fixed_cstr(&api.name);
                    if api.api != VK_PHYSICAL_DEVICE_LAYERED_API_VULKAN_KHR {
                        continue;
                    }
                    // The underlying Vulkan driver's properties are what WebGPU says of the adapter; the limits and the
                    // sparse properties are zero, as the structure requires of every layered Vulkan implementation.
                    let mut link = out.pNext as *mut VkBaseOutStructure;
                    while !link.is_null() {
                        if (*link).sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LAYERED_API_VULKAN_PROPERTIES_KHR {
                            let p = &mut (*(link as *mut VkPhysicalDeviceLayeredApiVulkanPropertiesKHR)).properties.properties;
                            *p = core::mem::zeroed();
                            p.vendorID = api.vendor_id;
                            p.deviceID = api.device_id;
                            p.deviceName = fixed_cstr(&api.name);
                        }
                        link = (*link).pNext;
                    }
                }
                list.layeredApiCount = count as u32;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_PROPERTIES_KHR => {
                let v = reset::<VkPhysicalDeviceMaintenance9PropertiesKHR>(n);
                // (The 2D view of a sparse volume is a slab: a copy of the slices, whichever of them are bound.)
                v.image2DViewOf3DSparse = 1;
                v.defaultVertexAttributeValue = VK_DEFAULT_VERTEX_ATTRIBUTE_VALUE_ZERO_ZERO_ZERO_ONE_KHR;
            }
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_10_PROPERTIES_KHR => {
                let v = reset::<VkPhysicalDeviceMaintenance10PropertiesKHR>(n);
                // The border colors are sampled by the emulation exactly as the format stores them: no swizzled
                // opaque black of the 4-bit formats (`rgba4OpaqueBlackSwizzled`).
                // Multisample resolves of sRGB images (render pass ones, draws and the resolve command) average the
                // linear values: WebGPU's own resolve does, and the draws read the texture through its sRGB view.
                v.resolveSrgbFormatAppliesTransferFunction = 1;
                v.resolveSrgbFormatSupportsTransferFunctionControl = 1;
            }
            _ => return false,
        }
        true
    }
}

/// The queue family structures of the extensions, for the structures of the chain `vkGetPhysicalDeviceQueueFamilyProperties2`
/// does not know.
///
/// # Safety
/// `n` must start a structure of the type its `sType` names, valid for writes.
pub(super) unsafe fn fill_queue_family(families: usize, n: *mut VkBaseOutStructure) {
    // SAFETY: per the contract above.
    unsafe {
        if (*n).sType == VK_STRUCTURE_TYPE_QUEUE_FAMILY_OWNERSHIP_TRANSFER_PROPERTIES_KHR {
            // The families all run on the one WebGPU queue: handing an image to any of them costs nothing.
            reset::<VkQueueFamilyOwnershipTransferPropertiesKHR>(n).optimalImageTransferToQueueFamilies = (1u32 << families) - 1;
        }
        if (*n).sType == VK_STRUCTURE_TYPE_QUEUE_FAMILY_OPTIMAL_IMAGE_TRANSFER_GRANULARITY_PROPERTIES_KHR {
            // (WebGPU copies texels in any rectangle at the same speed: no region is better than another.)
            reset::<VkQueueFamilyOptimalImageTransferGranularityPropertiesKHR>(n).optimalImageTransferGranularity = VkExtent3D { width: 1, height: 1, depth: 1 };
        }
    }
}
