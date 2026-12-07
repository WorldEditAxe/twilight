//! The loader's ICD interface and the two `vkGet*ProcAddr` commands.
//!
//! The Vulkan loader (`libvulkan.so`) opens the driver listed in an ICD manifest JSON file, calls
//! `vk_icdNegotiateLoaderICDInterfaceVersion`, then asks `vk_icdGetInstanceProcAddr` for every command. The proc table
//! in `gen/procs.rs` (generated) is the single source of those addresses.
#![allow(non_snake_case, unused_variables)]

use core::ffi::{c_char, CStr};

use vk_types::*;

use crate::gen::procs::lookup;

/// The highest loader/ICD interface version implemented (dispatchable handles carry the loader magic slot;
/// `vk_icdGetInstanceProcAddr`, `vk_icdGetPhysicalDeviceProcAddr`).
pub const ICD_INTERFACE_VERSION: u32 = 5;

/// # Safety
/// `p` must be null or NUL-terminated.
unsafe fn name_of<'a>(p: *const c_char) -> Option<&'a [u8]> {
    if p.is_null() {
        None
    } else {
        // SAFETY: per the contract above.
        Some(unsafe { CStr::from_ptr(p) }.to_bytes())
    }
}

/// A platform's own entry points for some commands, in place of the engine's (`set_proc_override`).
static PROC_OVERRIDE: std::sync::OnceLock<fn(&[u8]) -> PFN_vkVoidFunction> = std::sync::OnceLock::new();

/// Lets the platform answer `vkGet*ProcAddr` for some commands with entry points of its own: `f` gives the function for
/// a name, or `None` for the engine's. The browser build (platform-web) gives the page's window system this way: its
/// canvas surfaces and the presentation of swapchains are JavaScript, which a C program reaches through the function
/// pointers it asked for as well as through its imports. The rules of visibility stay the engine's (the level of a
/// command, the extensions a device enabled); a name the engine does not know is an instance command of the platform.
pub fn set_proc_override(f: fn(&[u8]) -> PFN_vkVoidFunction) {
    let _ = PROC_OVERRIDE.set(f);
}

fn overridden(name: &[u8]) -> PFN_vkVoidFunction {
    PROC_OVERRIDE.get().and_then(|f| f(name))
}

/// `vkGetInstanceProcAddr`: without an instance only the global commands are returned.
///
/// # Safety
/// `pName` must be null or NUL-terminated.
#[no_mangle]
pub unsafe extern "system" fn vkGetInstanceProcAddr(instance: VkInstance, pName: *const c_char) -> PFN_vkVoidFunction {
    crate::init();
    // SAFETY: per the contract above.
    let name = unsafe { name_of(pName) }?;
    let Some((level, f)) = lookup(name) else {
        // (A command of the platform's own, such as vkCreateCanvasSurfaceTWILIGHT in the browser.)
        return if instance.0.is_null() { None } else { overridden(name) };
    };
    if instance.0.is_null() && level != Level::Global {
        return None;
    }
    overridden(name).or(f)
}

/// `vkGetDeviceProcAddr`: the device-level commands.
///
/// # Safety
/// `pName` must be null or NUL-terminated.
#[no_mangle]
pub unsafe extern "system" fn vkGetDeviceProcAddr(device: VkDevice, pName: *const c_char) -> PFN_vkVoidFunction {
    // SAFETY: per the contract above.
    let name = unsafe { name_of(pName) }?;
    let (level, f) = lookup(name)?;
    if device.0.is_null() || level != Level::Device {
        return None;
    }
    // The commands of an extension are the device's only when it enabled (one of) the extension(s) providing them.
    let at = vk_types::commands::COMMANDS.binary_search_by(|c| c.name.as_bytes().cmp(name)).ok()?;
    let providers = vk_types::commands::COMMANDS[at].extensions;
    // SAFETY: a live device handle.
    if !providers.is_empty() && !providers.iter().any(|e| unsafe { vk_core::api::device_has_extension(device, e) }) {
        return None;
    }
    overridden(name).or(f)
}

/// The loader's entry point for the driver (the same function as `vkGetInstanceProcAddr`).
///
/// # Safety
/// `pName` must be null or NUL-terminated.
#[no_mangle]
pub unsafe extern "system" fn vk_icdGetInstanceProcAddr(instance: VkInstance, pName: *const c_char) -> PFN_vkVoidFunction {
    // SAFETY: per the contract above.
    unsafe { vkGetInstanceProcAddr(instance, pName) }
}

/// The commands whose first parameter is a `VkPhysicalDevice` (the loader dispatches those itself).
///
/// # Safety
/// `pName` must be null or NUL-terminated.
#[no_mangle]
pub unsafe extern "system" fn vk_icdGetPhysicalDeviceProcAddr(instance: VkInstance, pName: *const c_char) -> PFN_vkVoidFunction {
    // SAFETY: per the contract above.
    let name = unsafe { name_of(pName) }?;
    let physical = [&b"vkGetPhysicalDevice"[..], b"vkEnumerateDevice", b"vkCreateDevice"];
    if !physical.iter().any(|p| name.starts_with(p)) {
        return None;
    }
    let (level, f) = lookup(name)?;
    if level != Level::Instance {
        return None;
    }
    f
}

/// Negotiates the interface version: the loader proposes its maximum in `*pSupportedVersion`, the driver lowers it
/// to what it implements.
///
/// # Safety
/// `pSupportedVersion` must be valid for reads and writes.
#[no_mangle]
pub unsafe extern "system" fn vk_icdNegotiateLoaderICDInterfaceVersion(pSupportedVersion: *mut u32) -> VkResult {
    crate::init();
    // SAFETY: per the contract above.
    unsafe {
        if *pSupportedVersion > ICD_INTERFACE_VERSION {
            *pSupportedVersion = ICD_INTERFACE_VERSION;
        }
    }
    VK_SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn name(s: &str) -> std::ffi::CString {
        std::ffi::CString::new(s).unwrap()
    }

    #[test]
    fn global_commands_need_no_instance() {
        let null = VkInstance(core::ptr::null_mut());
        for n in ["vkCreateInstance", "vkEnumerateInstanceVersion", "vkEnumerateInstanceExtensionProperties", "vkGetInstanceProcAddr"] {
            assert!(unsafe { vkGetInstanceProcAddr(null, name(n).as_ptr()) }.is_some(), "{n}");
        }
        for n in ["vkCreateDevice", "vkCreateBuffer", "vkEnumeratePhysicalDevices", "vkNope"] {
            assert!(unsafe { vkGetInstanceProcAddr(null, name(n).as_ptr()) }.is_none(), "{n}");
        }
        assert!(unsafe { vkGetInstanceProcAddr(null, core::ptr::null()) }.is_none());
    }

    #[test]
    fn instance_and_device_levels() {
        let inst = VkInstance(0x10 as *mut _);
        let dev = VkDevice(0x10 as *mut _);
        // an instance resolves device commands too (through the loader's dispatch)
        assert!(unsafe { vkGetInstanceProcAddr(inst, name("vkCreateBuffer").as_ptr()) }.is_some());
        assert!(unsafe { vkGetInstanceProcAddr(inst, name("vkEnumeratePhysicalDevices").as_ptr()) }.is_some());
        assert!(unsafe { vkGetDeviceProcAddr(dev, name("vkCreateBuffer").as_ptr()) }.is_some());
        assert!(unsafe { vkGetDeviceProcAddr(dev, name("vkEnumeratePhysicalDevices").as_ptr()) }.is_none());
        assert!(unsafe { vkGetDeviceProcAddr(VkDevice(core::ptr::null_mut()), name("vkCreateBuffer").as_ptr()) }.is_none());
    }

    #[test]
    fn unimplemented_extension_commands_are_not_offered_but_core_ones_are() {
        let inst = VkInstance(0x10 as *mut _);
        // an extension nothing implements
        assert!(unsafe { vkGetInstanceProcAddr(inst, name("vkCreateAccelerationStructureKHR").as_ptr()) }.is_none());
        // a core command that is stubbed still has an address (the loader fills its tables from it)
        assert!(unsafe { vkGetInstanceProcAddr(inst, name("vkCreateBufferView").as_ptr()) }.is_some());
        // the KHR alias of an implemented core command
        assert!(unsafe { vkGetInstanceProcAddr(inst, name("vkGetBufferMemoryRequirements2KHR").as_ptr()) }.is_some());
    }

    #[test]
    fn physical_device_proc_addr_only_finds_physical_device_commands() {
        let inst = VkInstance(0x10 as *mut _);
        assert!(unsafe { vk_icdGetPhysicalDeviceProcAddr(inst, name("vkGetPhysicalDeviceSurfaceFormatsKHR").as_ptr()) }.is_some());
        assert!(unsafe { vk_icdGetPhysicalDeviceProcAddr(inst, name("vkCreateBuffer").as_ptr()) }.is_none());
        assert!(unsafe { vk_icdGetPhysicalDeviceProcAddr(inst, name("vkDestroyInstance").as_ptr()) }.is_none());
    }

    #[test]
    fn interface_version_is_negotiated_down() {
        let mut v = 7u32;
        assert_eq!(unsafe { vk_icdNegotiateLoaderICDInterfaceVersion(&mut v) }, VK_SUCCESS);
        assert_eq!(v, ICD_INTERFACE_VERSION);
        let mut v = 3u32;
        unsafe { vk_icdNegotiateLoaderICDInterfaceVersion(&mut v) };
        assert_eq!(v, 3);
    }
}
