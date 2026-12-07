// Hand-written tests of the generated definitions (gen.mjs does not touch this file).

use super::*;
use core::mem::{align_of, size_of};
use std::string::String;

#[test]
fn handle_sizes() {
    // dispatchable: a pointer on every target; non-dispatchable: u64 even on 32-bit targets
    assert_eq!(size_of::<VkInstance>(), size_of::<*mut core::ffi::c_void>());
    assert_eq!(size_of::<VkQueue>(), size_of::<usize>());
    assert_eq!(size_of::<VkBuffer>(), 8);
    assert_eq!(align_of::<VkBuffer>(), align_of::<u64>());
    assert_eq!(size_of::<VkDeviceMemory>(), 8);
    assert!(VkInstance::NULL.is_null() && VkInstance::default().is_null());
    assert!(VkBuffer::NULL.is_null() && VkBuffer::default() == VkBuffer(0));
    assert!(!VkBuffer(5).is_null());
    // aliases are plain type aliases
    let _: VkSamplerYcbcrConversionKHR = VkSamplerYcbcrConversion(1);
}

#[test]
fn base_types() {
    assert_eq!(size_of::<VkBool32>(), 4);
    assert_eq!(size_of::<VkFlags>(), 4);
    assert_eq!(size_of::<VkFlags64>(), 8);
    assert_eq!(size_of::<VkDeviceSize>(), 8);
    assert_eq!(size_of::<VkDeviceAddress>(), 8);
    assert_eq!(size_of::<VkSampleMask>(), 4);
    assert_eq!(size_of::<VkFormat>(), 4);
    assert_eq!(size_of::<PFN_vkVoidFunction>(), size_of::<usize>());
}

#[test]
fn enumerant_values() {
    assert_eq!(VK_FORMAT_R8G8B8A8_UNORM, 37);
    assert_eq!(VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0x1);
    assert_eq!(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, 0x80);
    // extension values: base 1000000000 + (extnumber - 1) * 1000 + offset, negative with dir="-"
    assert_eq!(VK_SUBOPTIMAL_KHR, 1000001003);
    assert_eq!(VK_ERROR_OUT_OF_DATE_KHR, -1000001004);
    assert_eq!(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, 1000059000);
    assert_eq!(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2_KHR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
    assert_eq!(VK_STRUCTURE_TYPE_APPLICATION_INFO, 0);
    assert_eq!(VK_ERROR_FEATURE_NOT_PRESENT, -8);
    assert_eq!(VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, 1000001002);
    assert_eq!(VK_IMAGE_CREATE_ALIAS_BIT, 0x400);
    // 64-bit flag bits
    assert_eq!(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0x10000);
    assert_eq!(size_of::<VkPipelineStageFlags2>(), 8);
    assert_eq!(VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, 0x4_0000_0000);
    // extension names and versions
    assert_eq!(VK_KHR_SWAPCHAIN_EXTENSION_NAME, "VK_KHR_swapchain");
    assert_eq!(VK_KHR_SURFACE_SPEC_VERSION, 25);
}

#[test]
fn api_constants() {
    assert_eq!(VK_MAX_PHYSICAL_DEVICE_NAME_SIZE, 256usize);
    assert_eq!(VK_UUID_SIZE, 16usize);
    assert_eq!(VK_LUID_SIZE, 8usize);
    assert_eq!(VK_WHOLE_SIZE, u64::MAX);
    assert_eq!(VK_QUEUE_FAMILY_IGNORED, u32::MAX);
    assert_eq!(VK_QUEUE_FAMILY_EXTERNAL, u32::MAX - 1);
    assert_eq!(VK_QUEUE_FAMILY_FOREIGN_EXT, u32::MAX - 2);
    assert_eq!(VK_REMAINING_MIP_LEVELS, !0u32);
    assert_eq!(VK_SUBPASS_EXTERNAL, !0u32);
    assert_eq!(VK_ATTACHMENT_UNUSED, !0u32);
    assert_eq!(VK_TRUE, 1);
    assert_eq!(VK_LOD_CLAMP_NONE, 1000.0f32);
    assert_eq!(VK_MAX_DEVICE_GROUP_SIZE_KHR, VK_MAX_DEVICE_GROUP_SIZE);
}

#[test]
fn versions() {
    assert_eq!(VK_MAKE_API_VERSION(0, 1, 2, 0), 0x0040_2000);
    assert_eq!(VK_API_VERSION_1_2, VK_MAKE_API_VERSION(0, 1, 2, 0));
    assert_eq!(VK_API_VERSION_1_0, 1 << 22);
    assert_eq!(VK_MAKE_VERSION(1, 3, 250), (1 << 22) | (3 << 12) | 250);
    let v = VK_MAKE_API_VERSION(0, 1, 4, 347);
    assert_eq!((VK_API_VERSION_VARIANT(v), VK_API_VERSION_MAJOR(v), VK_API_VERSION_MINOR(v), VK_API_VERSION_PATCH(v)), (0, 1, 4, 347));
    assert_eq!(VK_HEADER_VERSION_COMPLETE, VK_MAKE_API_VERSION(0, 1, 4, VK_HEADER_VERSION));
    assert_eq!(VK_VERSION_MAJOR(VK_API_VERSION_1_1), 1);
    assert_eq!(VK_VERSION_MINOR(VK_API_VERSION_1_1), 1);
    assert_eq!(VK_VERSION_PATCH(VK_MAKE_VERSION(1, 0, 7)), 7);
}

#[test]
fn structs_default_and_structure_type() {
    let info = VkBufferCreateInfo::default();
    assert_eq!(info.sType, VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
    assert!(info.pNext.is_null());
    assert_eq!((info.size, info.usage, info.flags), (0, 0, 0));
    assert_eq!(<VkBufferCreateInfo as VkStructure>::STRUCTURE_TYPE, VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
    // alias types share the implementation
    assert_eq!(<VkPhysicalDeviceFeatures2KHR as VkStructure>::STRUCTURE_TYPE, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
    // structs without a fixed sType default to all zero
    let e = VkExtent2D::default();
    assert_eq!((e.width, e.height), (0, 0));
    let p = VkPhysicalDeviceProperties::default();
    assert_eq!(p.deviceName, [0; VK_MAX_PHYSICAL_DEVICE_NAME_SIZE]);
    assert_eq!(VkBaseInStructure::default().sType, 0);
    // unions
    let mut c = VkClearColorValue::default();
    c.float32 = [1.0, 0.5, 0.25, 0.0];
    // SAFETY: all union fields are plain 4 x 32-bit data.
    assert_eq!(unsafe { c.uint32[0] }, 1.0f32.to_bits());
    assert_eq!(size_of::<VkClearColorValue>(), 16);
    let _ = std::format!("{:?} {:?}", c, info);
}

#[test]
fn bitfields_are_merged() {
    let mut i = VkAccelerationStructureInstanceKHR::default();
    i.instanceCustomIndex_mask = 0xAB00_0123;
    i.instanceShaderBindingTableRecordOffset_flags = 0x0100_0005;
    // instanceCustomIndex:24 (low) and mask:8 (high) share one u32
    assert_eq!(i.instanceCustomIndex_mask & 0x00FF_FFFF, 0x123);
    assert_eq!(i.instanceCustomIndex_mask >> 24, 0xAB);
    assert_eq!(i.instanceShaderBindingTableRecordOffset_flags >> 24, 1);
    assert_eq!(size_of::<VkAccelerationStructureInstanceKHR>(), 64);
    assert_eq!(align_of::<VkAccelerationStructureInstanceKHR>(), 8);
}

#[test]
fn function_pointers() {
    unsafe extern "system" fn alloc(_: *mut core::ffi::c_void, _: usize, _: usize, _: VkSystemAllocationScope) -> *mut core::ffi::c_void {
        core::ptr::null_mut()
    }
    let a = VkAllocationCallbacks { pfnAllocation: Some(alloc), ..Default::default() };
    assert!(a.pfnAllocation.is_some() && a.pfnFree.is_none());
    let f: PFN_vkCreateBuffer = None;
    assert!(f.is_none());
    assert_eq!(size_of::<PFN_vkCreateBuffer>(), size_of::<usize>());
}

#[test]
fn command_table() {
    let find = |n: &str| COMMANDS.iter().find(|c| c.name == n).unwrap_or_else(|| panic!("{n} missing"));
    assert!(COMMANDS.windows(2).all(|w| w[0].name < w[1].name), "COMMANDS must be sorted by name");
    let c = find("vkCreateInstance");
    assert_eq!((c.level, c.alias_of, c.extension, c.platform), (Level::Global, None, None, None));
    assert_eq!(find("vkEnumerateInstanceVersion").level, Level::Global);
    assert_eq!(find("vkGetInstanceProcAddr").level, Level::Global);
    assert_eq!(find("vkGetDeviceProcAddr").level, Level::Device);
    assert_eq!(find("vkEnumeratePhysicalDevices").level, Level::Instance);
    assert_eq!(find("vkGetPhysicalDeviceSurfaceSupportKHR").level, Level::Instance);
    assert_eq!(find("vkCreateBuffer").level, Level::Device);
    assert_eq!(find("vkCmdDraw").level, Level::Device);
    assert_eq!(find("vkQueueSubmit").level, Level::Device);
    let a = find("vkGetBufferMemoryRequirements2KHR");
    assert_eq!(a.alias_of, Some("vkGetBufferMemoryRequirements2"));
    assert_eq!(a.extension, Some("VK_KHR_get_memory_requirements2"));
    let x = find("vkCreateXcbSurfaceKHR");
    assert_eq!((x.extension, x.platform, x.level), (Some("VK_KHR_xcb_surface"), Some("xcb"), Level::Instance));
    assert_eq!(find("vkQueuePresentKHR").extension, Some("VK_KHR_swapchain"));
}

/// Prints the layout table when VK_LAYOUT_DUMP is set; tools/check-layout.mjs compares it with the C compiler's.
#[test]
fn dump_layout() {
    if std::env::var_os("VK_LAYOUT_DUMP").is_none() {
        return;
    }
    let mut out = String::new();
    for l in crate::layout::LAYOUTS {
        out.push_str(&std::format!("S {} {} {}", l.name, l.size, l.align));
        for (f, off) in l.fields {
            out.push_str(&std::format!(" {}:{}", f.trim_start_matches("r#"), off));
        }
        out.push('\n');
    }
    for (n, v) in crate::layout::CONSTANTS {
        out.push_str(&std::format!("E {n} {v}\n"));
    }
    for (n, v) in crate::layout::EXTENSION_NAMES {
        out.push_str(&std::format!("N {n} {v}\n"));
    }
    for c in COMMANDS {
        out.push_str(&std::format!("K {} {:?}\n", c.name, c.platform));
    }
    std::println!("LAYOUT-BEGIN\n{out}LAYOUT-END");
}
