//! Instance and physical device commands.

use std::ffi::c_char;
use std::sync::Arc;

use vk_types::*;

use super::features::{fill_features2, fill_properties2};
use super::{instance_of, physical_of, put};
use crate::handle::Dispatchable;
use crate::resource::Image;
use crate::instance::{device_extensions_of, extension_properties, extension_version, instance_extensions, Instance, API_VERSION};
use crate::util::{cstr, enumerate, slice};

pub unsafe extern "system" fn vkCreateInstance(
    pCreateInfo: *const VkInstanceCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pInstance: *mut VkInstance,
) -> VkResult {
    // SAFETY: valid per the Vulkan specification.
    unsafe {
        let ci = &*pCreateInfo;
        if ci.enabledLayerCount != 0 {
            return VK_ERROR_LAYER_NOT_PRESENT;
        }
        let extensions: Vec<String> = slice(ci.ppEnabledExtensionNames, ci.enabledExtensionCount).iter().map(|&p| cstr(p).to_string()).collect();
        let offered = instance_extensions();
        if extensions.iter().any(|e| extension_version(&offered, e).is_none()) {
            return VK_ERROR_EXTENSION_NOT_PRESENT;
        }
        let (name, version) = match ci.pApplicationInfo.as_ref() {
            Some(a) => (cstr(a.pApplicationName).to_string(), a.apiVersion),
            None => (String::new(), VK_API_VERSION_1_0),
        };
        // (A version newer than the implementation's is not an error: the application gets what the instance offers.)
        let instance = Instance::new(name, version, extensions, None);
        put(pInstance, VkInstance(Dispatchable::<Arc<Instance>>::alloc(Arc::new(instance))));
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroyInstance(instance: VkInstance, pAllocator: *const VkAllocationCallbacks) {
    if instance.0.is_null() {
        return;
    }
    // SAFETY: a live instance handle, destroyed once.
    unsafe {
        instance_of(instance).free_physical_devices();
        Dispatchable::<Arc<Instance>>::free(instance.0);
    }
}

pub unsafe extern "system" fn vkEnumerateInstanceVersion(pApiVersion: *mut u32) -> VkResult {
    // SAFETY: valid output.
    unsafe { put(pApiVersion, API_VERSION) };
    VK_SUCCESS
}

pub unsafe extern "system" fn vkEnumerateInstanceExtensionProperties(
    pLayerName: *const c_char,
    pPropertyCount: *mut u32,
    pProperties: *mut VkExtensionProperties,
) -> VkResult {
    if !pLayerName.is_null() {
        return VK_ERROR_LAYER_NOT_PRESENT;
    }
    // SAFETY: valid per the two-call idiom.
    unsafe { enumerate(&extension_properties(&instance_extensions()), pPropertyCount, pProperties) }
}

pub unsafe extern "system" fn vkEnumerateInstanceLayerProperties(pPropertyCount: *mut u32, pProperties: *mut VkLayerProperties) -> VkResult {
    // SAFETY: valid per the two-call idiom.
    unsafe { enumerate(&[], pPropertyCount, pProperties) }
}

pub unsafe extern "system" fn vkEnumerateDeviceExtensionProperties(
    physicalDevice: VkPhysicalDevice,
    pLayerName: *const c_char,
    pPropertyCount: *mut u32,
    pProperties: *mut VkExtensionProperties,
) -> VkResult {
    if !pLayerName.is_null() {
        return VK_ERROR_LAYER_NOT_PRESENT;
    }
    // SAFETY: valid per the two-call idiom.
    unsafe { enumerate(&extension_properties(&device_extensions_of(physical_of(physicalDevice))), pPropertyCount, pProperties) }
}

pub unsafe extern "system" fn vkEnumerateDeviceLayerProperties(
    physicalDevice: VkPhysicalDevice,
    pPropertyCount: *mut u32,
    pProperties: *mut VkLayerProperties,
) -> VkResult {
    // SAFETY: valid per the two-call idiom.
    unsafe { enumerate(&[], pPropertyCount, pProperties) }
}

pub unsafe extern "system" fn vkEnumeratePhysicalDevices(
    instance: VkInstance,
    pPhysicalDeviceCount: *mut u32,
    pPhysicalDevices: *mut VkPhysicalDevice,
) -> VkResult {
    // SAFETY: valid per the two-call idiom.
    unsafe { enumerate(&instance_of(instance).physical_devices(), pPhysicalDeviceCount, pPhysicalDevices) }
}

pub unsafe extern "system" fn vkEnumeratePhysicalDeviceGroups(
    instance: VkInstance,
    pPhysicalDeviceGroupCount: *mut u32,
    pPhysicalDeviceGroupProperties: *mut VkPhysicalDeviceGroupProperties,
) -> VkResult {
    // SAFETY: valid per the two-call idiom.
    unsafe {
        let devices = instance_of(instance).physical_devices();
        // (The devices of a group of several are all the devices there are; else every device is a group of its own.)
        let groups: Vec<Vec<VkPhysicalDevice>> = if instance_of(instance).group_size() > 1 { vec![devices] } else { devices.into_iter().map(|d| vec![d]).collect() };
        if pPhysicalDeviceGroupProperties.is_null() {
            *pPhysicalDeviceGroupCount = groups.len() as u32;
            return VK_SUCCESS;
        }
        let n = (*pPhysicalDeviceGroupCount as usize).min(groups.len());
        for (i, members) in groups.iter().take(n).enumerate() {
            let g = &mut *pPhysicalDeviceGroupProperties.add(i);
            g.physicalDeviceCount = members.len() as u32;
            g.physicalDevices = [VkPhysicalDevice(std::ptr::null_mut()); 32];
            g.physicalDevices[..members.len()].copy_from_slice(members);
            // (The devices share their memory: an allocation can be made on any subset of them.)
            g.subsetAllocation = (members.len() > 1) as VkBool32;
        }
        *pPhysicalDeviceGroupCount = n as u32;
        if n < groups.len() {
            VK_INCOMPLETE
        } else {
            VK_SUCCESS
        }
    }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceProperties(physicalDevice: VkPhysicalDevice, pProperties: *mut VkPhysicalDeviceProperties) {
    // SAFETY: valid handle and output.
    unsafe { put(pProperties, physical_of(physicalDevice).properties()) }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceProperties2(physicalDevice: VkPhysicalDevice, pProperties: *mut VkPhysicalDeviceProperties2) {
    // SAFETY: valid handle and output chain.
    unsafe { fill_properties2(physical_of(physicalDevice), pProperties) }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceFeatures(physicalDevice: VkPhysicalDevice, pFeatures: *mut VkPhysicalDeviceFeatures) {
    // SAFETY: valid handle and output.
    unsafe { put(pFeatures, physical_of(physicalDevice).features()) }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceFeatures2(physicalDevice: VkPhysicalDevice, pFeatures: *mut VkPhysicalDeviceFeatures2) {
    // SAFETY: valid handle and output chain.
    unsafe { fill_features2(physical_of(physicalDevice), pFeatures) }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceMemoryProperties(
    physicalDevice: VkPhysicalDevice,
    pMemoryProperties: *mut VkPhysicalDeviceMemoryProperties,
) {
    // SAFETY: valid handle and output.
    unsafe { put(pMemoryProperties, physical_of(physicalDevice).memory_properties()) }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceMemoryProperties2(
    physicalDevice: VkPhysicalDevice,
    pMemoryProperties: *mut VkPhysicalDeviceMemoryProperties2,
) {
    // SAFETY: valid handle and output.
    unsafe {
        let pd = physical_of(physicalDevice);
        (*pMemoryProperties).memoryProperties = pd.memory_properties();
        crate::memory_ext::fill_budget(pd, (*pMemoryProperties).pNext);
    }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceQueueFamilyProperties(
    physicalDevice: VkPhysicalDevice,
    pQueueFamilyPropertyCount: *mut u32,
    pQueueFamilyProperties: *mut VkQueueFamilyProperties,
) {
    // SAFETY: valid per the two-call idiom.
    unsafe {
        enumerate(&physical_of(physicalDevice).queue_families(), pQueueFamilyPropertyCount, pQueueFamilyProperties);
    }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceQueueFamilyProperties2(
    physicalDevice: VkPhysicalDevice,
    pQueueFamilyPropertyCount: *mut u32,
    pQueueFamilyProperties: *mut VkQueueFamilyProperties2,
) {
    // SAFETY: valid per the two-call idiom.
    unsafe {
        let families = physical_of(physicalDevice).queue_families();
        if pQueueFamilyProperties.is_null() {
            *pQueueFamilyPropertyCount = families.len() as u32;
            return;
        }
        let n = families.len().min(*pQueueFamilyPropertyCount as usize);
        for (i, f) in families.iter().take(n).enumerate() {
            let out = pQueueFamilyProperties.add(i);
            (*out).queueFamilyProperties = *f;
            let mut next = (*out).pNext as *mut VkBaseOutStructure;
            while !next.is_null() {
                if (*next).sType == VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES {
                    // Every priority is accepted and none changes anything: the queue is WebGPU's only one.
                    let p = &mut *(next as *mut VkQueueFamilyGlobalPriorityProperties);
                    p.priorityCount = 4;
                    p.priorities[..4].copy_from_slice(&[
                        VK_QUEUE_GLOBAL_PRIORITY_LOW,
                        VK_QUEUE_GLOBAL_PRIORITY_MEDIUM,
                        VK_QUEUE_GLOBAL_PRIORITY_HIGH,
                        VK_QUEUE_GLOBAL_PRIORITY_REALTIME,
                    ]);
                } else {
                    super::maintenance_ext::fill_queue_family(families.len(), next);
                }
                next = (*next).pNext;
            }
        }
        *pQueueFamilyPropertyCount = n as u32;
    }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(
    physicalDevice: VkPhysicalDevice,
    pPropertyCount: *mut u32,
    pProperties: *mut VkCooperativeMatrixPropertiesKHR,
) -> VkResult {
    let _ = physicalDevice;
    // SAFETY: valid per the two-call idiom.
    unsafe { enumerate(&crate::coopmat::properties(), pPropertyCount, pProperties) }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceCooperativeMatrixPropertiesNV(
    physicalDevice: VkPhysicalDevice,
    pPropertyCount: *mut u32,
    pProperties: *mut VkCooperativeMatrixPropertiesNV,
) -> VkResult {
    let _ = physicalDevice;
    // SAFETY: valid per the two-call idiom.
    unsafe { enumerate(&crate::coopmat::properties_nv(), pPropertyCount, pProperties) }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceCooperativeVectorPropertiesNV(
    physicalDevice: VkPhysicalDevice,
    pPropertyCount: *mut u32,
    pProperties: *mut VkCooperativeVectorPropertiesNV,
) -> VkResult {
    let _ = physicalDevice;
    // SAFETY: valid per the two-call idiom.
    unsafe { enumerate(&crate::coopvec::properties(), pPropertyCount, pProperties) }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceFragmentShadingRatesKHR(
    physicalDevice: VkPhysicalDevice,
    pFragmentShadingRateCount: *mut u32,
    pFragmentShadingRates: *mut VkPhysicalDeviceFragmentShadingRateKHR,
) -> VkResult {
    // SAFETY: a live physical device handle.
    let rates = crate::fsr::rates(unsafe { physical_of(physicalDevice) });
    // SAFETY: valid per the two-call idiom.
    unsafe { enumerate(&rates, pFragmentShadingRateCount, pFragmentShadingRates) }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceCooperativeMatrixProperties2EXT(
    physicalDevice: VkPhysicalDevice,
    pInfo: *const VkPhysicalDeviceCooperativeMatrixInfo2EXT,
    pPropertyCount: *mut u32,
    pProperties: *mut VkCooperativeMatrixProperties2EXT,
) -> VkResult {
    let _ = physicalDevice;
    // SAFETY: valid per the two-call idiom.
    unsafe { enumerate(&crate::coopmat::properties2(&*pInfo), pPropertyCount, pProperties) }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceFormatProperties(
    physicalDevice: VkPhysicalDevice,
    format: VkFormat,
    pFormatProperties: *mut VkFormatProperties,
) {
    // SAFETY: valid handle and output.
    unsafe { put(pFormatProperties, physical_of(physicalDevice).format_properties(format)) }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceFormatProperties2(
    physicalDevice: VkPhysicalDevice,
    format: VkFormat,
    pFormatProperties: *mut VkFormatProperties2,
) {
    // SAFETY: valid handle and output chain.
    unsafe {
        let pd = physical_of(physicalDevice);
        let props = pd.format_properties(format);
        (*pFormatProperties).formatProperties = props;
        let mut n = (*pFormatProperties).pNext as *mut VkBaseOutStructure;
        while !n.is_null() {
            if (*n).sType == VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3 {
                let v = &mut *(n as *mut VkFormatProperties3);
                let (linear, optimal, buffer) = pd.format_properties3(format, &props);
                (v.linearTilingFeatures, v.optimalTilingFeatures, v.bufferFeatures) = (linear, optimal, buffer);
            }
            if (*n).sType == VK_STRUCTURE_TYPE_TENSOR_FORMAT_PROPERTIES_ARM {
                let v = &mut *(n as *mut VkTensorFormatPropertiesARM);
                // (A tensor is a buffer: it can be copied, read and written by shaders, in either tiling; the optimal one is packed too.)
                let features = if crate::tensor::element_bytes(format).is_some() {
                    VK_FORMAT_FEATURE_2_TENSOR_SHADER_BIT_ARM | VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT
                } else {
                    0
                };
                // (An optimal tensor of an integer format can alias an optimal image made for `VK_IMAGE_USAGE_TENSOR_ALIASING_BIT_ARM`: both are
                // packed row by row, see `Tensor::image_backing`.)
                let integer = matches!(
                    format,
                    VK_FORMAT_R8_UINT | VK_FORMAT_R8_SINT | VK_FORMAT_R16_UINT | VK_FORMAT_R16_SINT | VK_FORMAT_R32_UINT | VK_FORMAT_R32_SINT | VK_FORMAT_R64_UINT | VK_FORMAT_R64_SINT
                );
                let aliasing = if integer { VK_FORMAT_FEATURE_2_TENSOR_IMAGE_ALIASING_BIT_ARM } else { 0 };
                (v.linearTilingTensorFeatures, v.optimalTilingTensorFeatures) = (features, features | aliasing);
            }
            // No bit beyond the 64 of the format features is defined yet.
            if (*n).sType == VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_4_KHR {
                let v = &mut *(n as *mut VkFormatProperties4KHR);
                (v.linearTilingFeatures, v.optimalTilingFeatures, v.bufferFeatures) = (0, 0, 0);
            }
            // A subpass that renders a single-sampled image with several samples resolves it with draws, not for free.
            if (*n).sType == VK_STRUCTURE_TYPE_SUBPASS_RESOLVE_PERFORMANCE_QUERY_EXT {
                (*(n as *mut VkSubpassResolvePerformanceQueryEXT)).optimal = VK_FALSE;
            }
            n = (*n).pNext;
        }
    }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceImageFormatProperties(
    physicalDevice: VkPhysicalDevice,
    format: VkFormat,
    ty: VkImageType,
    tiling: VkImageTiling,
    usage: VkImageUsageFlags,
    flags: VkImageCreateFlags,
    pImageFormatProperties: *mut VkImageFormatProperties,
) -> VkResult {
    // SAFETY: valid handle and output.
    unsafe {
        match physical_of(physicalDevice).image_format_properties(format, ty, tiling, usage, flags) {
            Ok(p) => {
                put(pImageFormatProperties, p);
                VK_SUCCESS
            }
            Err(e) => {
                std::ptr::write_bytes(pImageFormatProperties, 0, 1);
                e
            }
        }
    }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceImageFormatProperties2(
    physicalDevice: VkPhysicalDevice,
    pImageFormatInfo: *const VkPhysicalDeviceImageFormatInfo2,
    pImageFormatProperties: *mut VkImageFormatProperties2,
) -> VkResult {
    // SAFETY: valid handle, input and output.
    unsafe {
        let i = &*pImageFormatInfo;
        // (Memory of the application's own is the only external memory there is.)
        let external = crate::util::find::<VkPhysicalDeviceExternalImageFormatInfo>(i.pNext).map_or(0, |e| e.handleType);
        if external != 0 && external != VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT {
            std::ptr::write_bytes(&mut (*pImageFormatProperties).imageFormatProperties, 0, 1);
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        let Some((flags, usage)) = Image::extended_flags(i.flags, i.usage, i.pNext) else {
            std::ptr::write_bytes(&mut (*pImageFormatProperties).imageFormatProperties, 0, 1);
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        };
        match physical_of(physicalDevice).image_format_properties(i.format, i.r#type, i.tiling, usage, flags) {
            Ok(p) => {
                (*pImageFormatProperties).imageFormatProperties = p;
                let mut n = (*pImageFormatProperties).pNext as *mut VkBaseOutStructure;
                while !n.is_null() {
                    if (*n).sType == VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES {
                        (*(n as *mut VkExternalImageFormatProperties)).externalMemoryProperties = external_memory(external);
                    }
                    if (*n).sType == VK_STRUCTURE_TYPE_HOST_IMAGE_COPY_DEVICE_PERFORMANCE_QUERY {
                        let v = &mut *(n as *mut VkHostImageCopyDevicePerformanceQuery);
                        (v.optimalDeviceAccess, v.identicalMemoryLayout) = (1, 1);
                    }
                    // Cubic filtering reads the 2D view types of the colors that have the format feature.
                    if (*n).sType == VK_STRUCTURE_TYPE_FILTER_CUBIC_IMAGE_VIEW_IMAGE_FORMAT_PROPERTIES_EXT {
                        let v = &mut *(n as *mut VkFilterCubicImageViewImageFormatPropertiesEXT);
                        let view = crate::util::find::<VkPhysicalDeviceImageViewImageFormatInfoEXT>(i.pNext).map(|v| v.imageViewType);
                        let features = crate::formats::format_info(i.format).map_or(0, |f| crate::formats::optimal_features(&f, physical_of(physicalDevice).features));
                        let cubic = features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_CUBIC_BIT_EXT != 0
                            && i.r#type == VK_IMAGE_TYPE_2D
                            && matches!(view, Some(VK_IMAGE_VIEW_TYPE_2D | VK_IMAGE_VIEW_TYPE_2D_ARRAY));
                        // (Reduced to the minimum or maximum, the weights of the cubic filter only choose the texels.)
                        (v.filterCubic, v.filterCubicMinmax) = (cubic as VkBool32, cubic as VkBool32);
                    }
                    // A gather at a level of detail reads the 2D images by hand (not the cube maps, and not a multi-planar format: see
                    // `Tx::gather` of gl-shader).
                    if (*n).sType == VK_STRUCTURE_TYPE_TEXTURE_LOD_GATHER_FORMAT_PROPERTIES_AMD {
                        let info = crate::formats::format_info(i.format);
                        let features = info.as_ref().map_or(0, |f| crate::formats::optimal_features(f, physical_of(physicalDevice).features));
                        let supported = features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT != 0
                            && i.r#type == VK_IMAGE_TYPE_2D
                            && flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT == 0
                            && info.is_some_and(|f| f.planar.is_none());
                        (*(n as *mut VkTextureLODGatherFormatPropertiesAMD)).supportsTextureGatherLODBiasAMD = supported as VkBool32;
                    }
                    // Compression can be turned off (and is off whatever is asked: see `v14::uncompressed`).
                    if (*n).sType == VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT {
                        super::v14::uncompressed(&mut *(n as *mut VkImageCompressionPropertiesEXT));
                    }
                    // A combined image sampler of a multi-planar image takes a descriptor for each plane.
                    if (*n).sType == VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES {
                        let v = &mut *(n as *mut VkSamplerYcbcrConversionImageFormatProperties);
                        v.combinedImageSamplerDescriptorCount = crate::formats::format_info(i.format).and_then(|f| f.planar).map_or(1, |p| p.plane_count());
                    }
                    n = (*n).pNext;
                }
                VK_SUCCESS
            }
            Err(e) => {
                std::ptr::write_bytes(&mut (*pImageFormatProperties).imageFormatProperties, 0, 1);
                e
            }
        }
    }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceMultisamplePropertiesEXT(
    physicalDevice: VkPhysicalDevice,
    samples: VkSampleCountFlagBits,
    pMultisampleProperties: *mut VkMultisamplePropertiesEXT,
) {
    // SAFETY: a valid output.
    unsafe { (*pMultisampleProperties).maxSampleLocationGridSize = crate::instance::SAMPLE_LOCATION_GRID }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceSparseImageFormatProperties(
    physicalDevice: VkPhysicalDevice,
    format: VkFormat,
    ty: VkImageType,
    samples: VkSampleCountFlagBits,
    usage: VkImageUsageFlags,
    tiling: VkImageTiling,
    pPropertyCount: *mut u32,
    pProperties: *mut VkSparseImageFormatProperties,
) {
    // SAFETY: a valid handle and the enumeration idiom's arguments.
    unsafe { enumerate(&physical_of(physicalDevice).sparse_image_format_properties(format, ty, samples, usage, tiling), pPropertyCount, pProperties) };
}

pub unsafe extern "system" fn vkGetPhysicalDeviceSparseImageFormatProperties2(
    physicalDevice: VkPhysicalDevice,
    pFormatInfo: *const VkPhysicalDeviceSparseImageFormatInfo2,
    pPropertyCount: *mut u32,
    pProperties: *mut VkSparseImageFormatProperties2,
) {
    // SAFETY: valid handles; the output array is that of the enumeration idiom.
    unsafe {
        let i = &*pFormatInfo;
        // (`VK_KHR_extended_flags`: a chained usage replaces the member; a usage beyond the members' 32 bits is one no image has.)
        let list = match crate::resource::Image::extended_flags(0, i.usage, i.pNext) {
            Some((_, usage)) => physical_of(physicalDevice).sparse_image_format_properties(i.format, i.r#type, i.samples, usage, i.tiling),
            None => Vec::new(),
        };
        let n = if pProperties.is_null() { list.len() } else { (*pPropertyCount as usize).min(list.len()) };
        if !pProperties.is_null() {
            for (k, p) in list.iter().take(n).enumerate() {
                (*pProperties.add(k)).properties = *p;
            }
        }
        *pPropertyCount = n as u32;
    }
}

/// What can be done with memory of the external handle type `handle_type`: the application's own memory (`VK_EXT_external_memory_host`)
/// can be imported, and nothing else is supported.
fn external_memory(handle_type: VkExternalMemoryHandleTypeFlagBits) -> VkExternalMemoryProperties {
    if handle_type == VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT {
        VkExternalMemoryProperties {
            externalMemoryFeatures: VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
            exportFromImportedHandleTypes: 0,
            compatibleHandleTypes: VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
        }
    } else {
        // SAFETY: plain integers.
        unsafe { core::mem::zeroed() }
    }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceExternalBufferProperties(
    physicalDevice: VkPhysicalDevice,
    pExternalBufferInfo: *const VkPhysicalDeviceExternalBufferInfo,
    pExternalBufferProperties: *mut VkExternalBufferProperties,
) {
    // SAFETY: valid input and output.
    unsafe { (*pExternalBufferProperties).externalMemoryProperties = external_memory((*pExternalBufferInfo).handleType) }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceExternalFenceProperties(
    physicalDevice: VkPhysicalDevice,
    pExternalFenceInfo: *const VkPhysicalDeviceExternalFenceInfo,
    pExternalFenceProperties: *mut VkExternalFenceProperties,
) {
    // SAFETY: valid output; no external handle types are supported.
    unsafe {
        let p = &mut *pExternalFenceProperties;
        p.exportFromImportedHandleTypes = 0;
        p.compatibleHandleTypes = 0;
        p.externalFenceFeatures = 0;
    }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceExternalSemaphoreProperties(
    physicalDevice: VkPhysicalDevice,
    pExternalSemaphoreInfo: *const VkPhysicalDeviceExternalSemaphoreInfo,
    pExternalSemaphoreProperties: *mut VkExternalSemaphoreProperties,
) {
    // SAFETY: valid output; no external handle types are supported.
    unsafe {
        let p = &mut *pExternalSemaphoreProperties;
        p.exportFromImportedHandleTypes = 0;
        p.compatibleHandleTypes = 0;
        p.externalSemaphoreFeatures = 0;
    }
}
