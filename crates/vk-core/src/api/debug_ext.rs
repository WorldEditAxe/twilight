//! `VK_EXT_debug_report` and `VK_EXT_debug_marker`.

use std::ffi::c_char;

use vk_types::*;

use super::{device_of, instance_of, put};
use crate::debug_ext::{object_type_of_report, ReportCallback};
use crate::util::{cstr, slice};

pub unsafe extern "system" fn vkCreateDebugReportCallbackEXT(
    instance: VkInstance,
    pCreateInfo: *const VkDebugReportCallbackCreateInfoEXT,
    pAllocator: *const VkAllocationCallbacks,
    pCallback: *mut VkDebugReportCallbackEXT,
) -> VkResult {
    // SAFETY: valid handles and structures.
    unsafe {
        let ci = &*pCreateInfo;
        if ci.pfnCallback.is_none() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        let cb = ReportCallback::new(ci.flags, ci.pfnCallback, ci.pUserData);
        instance_of(instance).debug.add(cb.clone());
        put(pCallback, cb.into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroyDebugReportCallbackEXT(instance: VkInstance, callback: VkDebugReportCallbackEXT, pAllocator: *const VkAllocationCallbacks) {
    if callback.0 == 0 {
        return;
    }
    // SAFETY: a handle made by vkCreateDebugReportCallbackEXT.
    unsafe {
        instance_of(instance).debug.remove(&ReportCallback::arc_from_vk(callback));
        ReportCallback::destroy_vk(callback);
    }
}

/// The application's own message goes to the callbacks that asked for its flags.
pub unsafe extern "system" fn vkDebugReportMessageEXT(
    instance: VkInstance,
    flags: VkDebugReportFlagsEXT,
    objectType: VkDebugReportObjectTypeEXT,
    object: u64,
    location: usize,
    messageCode: i32,
    pLayerPrefix: *const c_char,
    pMessage: *const c_char,
) {
    // SAFETY: a live instance and NUL-terminated strings.
    unsafe { instance_of(instance).debug.emit(flags, objectType, object, location, messageCode, cstr(pLayerPrefix), cstr(pMessage)) }
}

pub unsafe extern "system" fn vkDebugMarkerSetObjectNameEXT(device: VkDevice, pNameInfo: *const VkDebugMarkerObjectNameInfoEXT) -> VkResult {
    // SAFETY: a live device and a valid structure.
    unsafe {
        let i = &*pNameInfo;
        device_of(device).names.set_name(object_type_of_report(i.objectType), i.object, cstr(i.pObjectName));
    }
    VK_SUCCESS
}

pub unsafe extern "system" fn vkDebugMarkerSetObjectTagEXT(device: VkDevice, pTagInfo: *const VkDebugMarkerObjectTagInfoEXT) -> VkResult {
    // SAFETY: a live device and a valid structure with `tagSize` bytes at `pTag`.
    unsafe {
        let i = &*pTagInfo;
        let data = slice(i.pTag as *const u8, u32::try_from(i.tagSize).unwrap_or(u32::MAX));
        device_of(device).names.set_tag(object_type_of_report(i.objectType), i.object, i.tagName, data);
    }
    VK_SUCCESS
}

// The markers delimit regions of a command buffer for the tools that capture one: nothing here reads them, and the
// specification gives the commands no other effect.

pub unsafe extern "system" fn vkCmdDebugMarkerBeginEXT(commandBuffer: VkCommandBuffer, pMarkerInfo: *const VkDebugMarkerMarkerInfoEXT) {}

pub unsafe extern "system" fn vkCmdDebugMarkerEndEXT(commandBuffer: VkCommandBuffer) {}

pub unsafe extern "system" fn vkCmdDebugMarkerInsertEXT(commandBuffer: VkCommandBuffer, pMarkerInfo: *const VkDebugMarkerMarkerInfoEXT) {}
