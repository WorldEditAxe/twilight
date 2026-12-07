//! The page's window system as entry points of the module's function table.
//!
//! A C program compiled to wasm that runs in this module's memory imports this module's function table (it is linked
//! with `--import-table` and a `--table-base` above the module's own entries, see `js/loader.mjs` `programTable`), so the
//! function pointers `vkGetInstanceProcAddr` returns are entries it can call, as a loader (volk, vulkan-hpp's dynamic
//! dispatcher, BlueVK) expects. The window system is the page's, in JavaScript (the canvas surfaces and the
//! presentation of swapchains of `@worldeditaxe/twilight-web/vulkan`), and a page gives its versions of those commands
//! to the program's imports; for the function pointers to be the same, the page "hooks" the commands it implements
//! (`twilight_vk_hook`), and `vkGet*ProcAddr` then return the trampolines below, which call the page's functions
//! (imports of module `twilight_vk_hooks`, JSPI-suspending: they may wait for the GPU) instead of the engine's.

use core::ffi::{c_char, c_void};
use std::sync::atomic::{AtomicU32, Ordering};

use vk_types::*;

/// The commands of the page's window system, each with its C signature: the import of the page's function, the trampoline
/// that calls it, and its bit in [`HOOKED`].
macro_rules! hooks {
    ($($bit:literal $name:ident($($a:ident: $t:ty),*) $(-> $r:ty)?;)*) => {
        #[cfg(target_arch = "wasm32")]
        mod host {
            use super::*;
            #[link(wasm_import_module = "twilight_vk_hooks")]
            extern "C" {
                $(pub fn $name($($a: $t),*) $(-> $r)?;)*
            }
        }

        #[allow(non_snake_case)]
        mod trampoline {
            use super::*;
            $(
                pub unsafe extern "system" fn $name($($a: $t),*) $(-> $r)? {
                    // SAFETY: the page's function takes the arguments of the C command.
                    #[cfg(target_arch = "wasm32")]
                    return unsafe { host::$name($($a),*) };
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        $(let _ = $a;)*
                        unreachable!("the page's window system exists in the browser build only")
                    }
                }
            )*
        }

        /// The names and bits of the hookable commands, and their trampolines.
        const HOOKS: &[(&str, u32, *const ())] = &[$((stringify!($name), $bit, trampoline::$name as *const ())),*];
    };
}

hooks! {
    0 vkCreateInstance(pCreateInfo: *const VkInstanceCreateInfo, pAllocator: *const VkAllocationCallbacks, pInstance: *mut VkInstance) -> VkResult;
    1 vkEnumerateInstanceExtensionProperties(pLayerName: *const c_char, pPropertyCount: *mut u32, pProperties: *mut VkExtensionProperties) -> VkResult;
    2 vkCreateCanvasSurfaceTWILIGHT(instance: VkInstance, pCreateInfo: *const c_void, pAllocator: *const VkAllocationCallbacks, pSurface: *mut VkSurfaceKHR) -> VkResult;
    3 vkDestroySurfaceKHR(instance: VkInstance, surface: VkSurfaceKHR, pAllocator: *const VkAllocationCallbacks);
    4 vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physicalDevice: VkPhysicalDevice, surface: VkSurfaceKHR, pSurfaceCapabilities: *mut VkSurfaceCapabilitiesKHR) -> VkResult;
    5 vkGetPhysicalDeviceSurfaceCapabilities2KHR(physicalDevice: VkPhysicalDevice, pSurfaceInfo: *const VkPhysicalDeviceSurfaceInfo2KHR, pSurfaceCapabilities: *mut VkSurfaceCapabilities2KHR) -> VkResult;
    6 vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice: VkPhysicalDevice, surface: VkSurfaceKHR, pSurfaceFormatCount: *mut u32, pSurfaceFormats: *mut VkSurfaceFormatKHR) -> VkResult;
    7 vkGetPhysicalDeviceSurfaceFormats2KHR(physicalDevice: VkPhysicalDevice, pSurfaceInfo: *const VkPhysicalDeviceSurfaceInfo2KHR, pSurfaceFormatCount: *mut u32, pSurfaceFormats: *mut VkSurfaceFormat2KHR) -> VkResult;
    8 vkCreateSwapchainKHR(device: VkDevice, pCreateInfo: *const VkSwapchainCreateInfoKHR, pAllocator: *const VkAllocationCallbacks, pSwapchain: *mut VkSwapchainKHR) -> VkResult;
    9 vkDestroySwapchainKHR(device: VkDevice, swapchain: VkSwapchainKHR, pAllocator: *const VkAllocationCallbacks);
    10 vkAcquireNextImageKHR(device: VkDevice, swapchain: VkSwapchainKHR, timeout: u64, semaphore: VkSemaphore, fence: VkFence, pImageIndex: *mut u32) -> VkResult;
    11 vkAcquireNextImage2KHR(device: VkDevice, pAcquireInfo: *const VkAcquireNextImageInfoKHR, pImageIndex: *mut u32) -> VkResult;
    12 vkQueuePresentKHR(queue: VkQueue, pPresentInfo: *const VkPresentInfoKHR) -> VkResult;
}

/// The commands the page implements (bits of [`HOOKS`]).
static HOOKED: AtomicU32 = AtomicU32::new(0);

/// `vk_api::icd::set_proc_override`'s function: the trampoline of a hooked command.
fn proc_override(name: &[u8]) -> PFN_vkVoidFunction {
    let &(_, bit, f) = HOOKS.iter().find(|h| h.0.as_bytes() == name)?;
    if HOOKED.load(Ordering::Relaxed) & (1 << bit) == 0 {
        return None;
    }
    // SAFETY: `f` was made from a function item; a data pointer and a function pointer have the same size here.
    Some(unsafe { core::mem::transmute::<*const (), unsafe extern "system" fn()>(f) })
}

/// Installs the override (from `twilight_init`).
pub(crate) fn install() {
    vk_api::icd::set_proc_override(proc_override);
}

/// The page implements the command `name` (UTF-8, `len` bytes) when `on` is 1 (the import of the same name of module
/// `twilight_vk_hooks` is its function), or no longer when 0: `vkGetInstanceProcAddr` / `vkGetDeviceProcAddr` then
/// return the page's entry point for it. Returns 1, or 0 when the command is not one the page can implement.
///
/// # Safety
/// `name` points to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn twilight_vk_hook(name: *const u8, len: u32, on: u32) -> u32 {
    if name.is_null() {
        return 0;
    }
    // SAFETY: per the contract.
    let name = unsafe { std::slice::from_raw_parts(name, len as usize) };
    let Some(&(_, bit, _)) = HOOKS.iter().find(|h| h.0.as_bytes() == name) else { return 0 };
    if on != 0 {
        HOOKED.fetch_or(1 << bit, Ordering::Relaxed);
    } else {
        HOOKED.fetch_and(!(1 << bit), Ordering::Relaxed);
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hooked_command_resolves_to_its_trampoline() {
        let name = b"vkQueuePresentKHR";
        assert!(proc_override(name).is_none());
        assert_eq!(unsafe { twilight_vk_hook(name.as_ptr(), name.len() as u32, 1) }, 1);
        assert_eq!(proc_override(name).map(|f| f as usize), Some(trampoline::vkQueuePresentKHR as usize));
        assert_eq!(unsafe { twilight_vk_hook(name.as_ptr(), name.len() as u32, 0) }, 1);
        assert!(proc_override(name).is_none());
        assert_eq!(unsafe { twilight_vk_hook(b"vkCreateBuffer".as_ptr(), 14, 1) }, 0);
    }
}
