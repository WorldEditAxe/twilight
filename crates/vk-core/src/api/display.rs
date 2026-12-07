//! Displays (`VK_KHR_display`, `VK_KHR_get_display_properties2`, `VK_EXT_direct_mode_display`, `VK_EXT_display_surface_counter`,
//! `VK_EXT_display_control`), see `crate::display`.

use vk_types::*;

use super::surface::{capabilities, new_surface};
use super::{physical_of, put};
use crate::display::{displays, entry_of, entry_of_mode, vblank_count, Entry};
use crate::sync::Fence;
use crate::util::enumerate;
use crate::wsi::SurfaceKind;

/// The extent of a mode as the Vulkan structure.
fn extent(e: &Entry) -> VkExtent2D {
    VkExtent2D { width: e.mode.extent.0, height: e.mode.extent.1 }
}

fn properties(e: &Entry) -> VkDisplayPropertiesKHR {
    let d = &e.display.desc;
    VkDisplayPropertiesKHR {
        display: e.handle,
        displayName: e.display.name.as_ptr(),
        physicalDimensions: VkExtent2D { width: d.size_mm.0, height: d.size_mm.1 },
        physicalResolution: VkExtent2D { width: d.resolution.0, height: d.resolution.1 },
        supportedTransforms: VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        planeReorderPossible: 0,
        persistentContent: 0,
    }
}

fn plane_properties(e: &Entry) -> VkDisplayPlanePropertiesKHR {
    // (Plane `i` belongs to display `i`, on top of its stack.)
    VkDisplayPlanePropertiesKHR { currentDisplay: e.handle, currentStackIndex: 0 }
}

fn mode_properties(e: &Entry) -> VkDisplayModePropertiesKHR {
    VkDisplayModePropertiesKHR {
        displayMode: e.mode_handle,
        parameters: VkDisplayModeParametersKHR { visibleRegion: extent(e), refreshRate: e.mode.refresh_mhz },
    }
}

/// What the plane of a display takes: the whole region of the mode, at the origin, neither scaled nor blended.
fn plane_capabilities(e: &Entry) -> VkDisplayPlaneCapabilitiesKHR {
    let origin = VkOffset2D { x: 0, y: 0 };
    VkDisplayPlaneCapabilitiesKHR {
        supportedAlpha: VK_DISPLAY_PLANE_ALPHA_OPAQUE_BIT_KHR,
        minSrcPosition: origin,
        maxSrcPosition: origin,
        minSrcExtent: extent(e),
        maxSrcExtent: extent(e),
        minDstPosition: origin,
        maxDstPosition: origin,
        minDstExtent: extent(e),
        maxDstExtent: extent(e),
    }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceDisplayPropertiesKHR(
    physicalDevice: VkPhysicalDevice,
    pPropertyCount: *mut u32,
    pProperties: *mut VkDisplayPropertiesKHR,
) -> VkResult {
    let list: Vec<_> = displays().iter().map(properties).collect();
    // SAFETY: valid per the two-call idiom.
    unsafe { enumerate(&list, pPropertyCount, pProperties) }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceDisplayPlanePropertiesKHR(
    physicalDevice: VkPhysicalDevice,
    pPropertyCount: *mut u32,
    pProperties: *mut VkDisplayPlanePropertiesKHR,
) -> VkResult {
    let list: Vec<_> = displays().iter().map(plane_properties).collect();
    // SAFETY: valid per the two-call idiom.
    unsafe { enumerate(&list, pPropertyCount, pProperties) }
}

pub unsafe extern "system" fn vkGetDisplayPlaneSupportedDisplaysKHR(
    physicalDevice: VkPhysicalDevice,
    planeIndex: u32,
    pDisplayCount: *mut u32,
    pDisplays: *mut VkDisplayKHR,
) -> VkResult {
    let list: Vec<_> = displays().get(planeIndex as usize).map(|e| e.handle).into_iter().collect();
    // SAFETY: valid per the two-call idiom.
    unsafe { enumerate(&list, pDisplayCount, pDisplays) }
}

pub unsafe extern "system" fn vkGetDisplayModePropertiesKHR(
    physicalDevice: VkPhysicalDevice,
    display: VkDisplayKHR,
    pPropertyCount: *mut u32,
    pProperties: *mut VkDisplayModePropertiesKHR,
) -> VkResult {
    let list: Vec<_> = entry_of(display).iter().map(mode_properties).collect();
    // SAFETY: valid per the two-call idiom.
    unsafe { enumerate(&list, pPropertyCount, pProperties) }
}

/// The display runs in the mode it has: a request for it finds it, any other is refused (`VK_ERROR_INITIALIZATION_FAILED` is the
/// result for a mode the display cannot be set to).
pub unsafe extern "system" fn vkCreateDisplayModeKHR(
    physicalDevice: VkPhysicalDevice,
    display: VkDisplayKHR,
    pCreateInfo: *const VkDisplayModeCreateInfoKHR,
    pAllocator: *const VkAllocationCallbacks,
    pMode: *mut VkDisplayModeKHR,
) -> VkResult {
    let Some(e) = entry_of(display) else { return VK_ERROR_INITIALIZATION_FAILED };
    // SAFETY: valid create info.
    let p = unsafe { (*pCreateInfo).parameters };
    if p.visibleRegion.width != e.mode.extent.0 || p.visibleRegion.height != e.mode.extent.1 || p.refreshRate != e.mode.refresh_mhz {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: valid output.
    unsafe { put(pMode, e.mode_handle) };
    VK_SUCCESS
}

pub unsafe extern "system" fn vkGetDisplayPlaneCapabilitiesKHR(
    physicalDevice: VkPhysicalDevice,
    mode: VkDisplayModeKHR,
    planeIndex: u32,
    pCapabilities: *mut VkDisplayPlaneCapabilitiesKHR,
) -> VkResult {
    match entry_of_mode(mode) {
        // SAFETY: valid output.
        Some(e) if e.display.index == planeIndex as usize => unsafe { put(pCapabilities, plane_capabilities(&e)) },
        _ => return VK_ERROR_INITIALIZATION_FAILED,
    }
    VK_SUCCESS
}

pub unsafe extern "system" fn vkCreateDisplayPlaneSurfaceKHR(
    instance: VkInstance,
    pCreateInfo: *const VkDisplaySurfaceCreateInfoKHR,
    pAllocator: *const VkAllocationCallbacks,
    pSurface: *mut VkSurfaceKHR,
) -> VkResult {
    // SAFETY: valid create info.
    let ci = unsafe { &*pCreateInfo };
    let Some(e) = entry_of_mode(ci.displayMode) else { return VK_ERROR_INITIALIZATION_FAILED };
    if e.display.index != ci.planeIndex as usize || ci.imageExtent.width != e.mode.extent.0 || ci.imageExtent.height != e.mode.extent.1 {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    new_surface(SurfaceKind::Display { display: e.display.index, extent: e.mode.extent }, pSurface)
}

pub unsafe extern "system" fn vkGetPhysicalDeviceDisplayProperties2KHR(
    physicalDevice: VkPhysicalDevice,
    pPropertyCount: *mut u32,
    pProperties: *mut VkDisplayProperties2KHR,
) -> VkResult {
    let list = displays();
    // SAFETY: valid per the two-call idiom; each element is a structure with its own chain.
    unsafe {
        if pProperties.is_null() {
            *pPropertyCount = list.len() as u32;
            return VK_SUCCESS;
        }
        let n = (*pPropertyCount as usize).min(list.len());
        for (i, e) in list.iter().take(n).enumerate() {
            (*pProperties.add(i)).displayProperties = properties(e);
        }
        *pPropertyCount = n as u32;
        if n < list.len() { VK_INCOMPLETE } else { VK_SUCCESS }
    }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceDisplayPlaneProperties2KHR(
    physicalDevice: VkPhysicalDevice,
    pPropertyCount: *mut u32,
    pProperties: *mut VkDisplayPlaneProperties2KHR,
) -> VkResult {
    let list = displays();
    // SAFETY: valid per the two-call idiom; each element is a structure with its own chain.
    unsafe {
        if pProperties.is_null() {
            *pPropertyCount = list.len() as u32;
            return VK_SUCCESS;
        }
        let n = (*pPropertyCount as usize).min(list.len());
        for (i, e) in list.iter().take(n).enumerate() {
            (*pProperties.add(i)).displayPlaneProperties = plane_properties(e);
        }
        *pPropertyCount = n as u32;
        if n < list.len() { VK_INCOMPLETE } else { VK_SUCCESS }
    }
}

pub unsafe extern "system" fn vkGetDisplayModeProperties2KHR(
    physicalDevice: VkPhysicalDevice,
    display: VkDisplayKHR,
    pPropertyCount: *mut u32,
    pProperties: *mut VkDisplayModeProperties2KHR,
) -> VkResult {
    let list: Vec<Entry> = entry_of(display).into_iter().collect();
    // SAFETY: valid per the two-call idiom; each element is a structure with its own chain.
    unsafe {
        if pProperties.is_null() {
            *pPropertyCount = list.len() as u32;
            return VK_SUCCESS;
        }
        let n = (*pPropertyCount as usize).min(list.len());
        for (i, e) in list.iter().take(n).enumerate() {
            (*pProperties.add(i)).displayModeProperties = mode_properties(e);
        }
        *pPropertyCount = n as u32;
        if n < list.len() { VK_INCOMPLETE } else { VK_SUCCESS }
    }
}

pub unsafe extern "system" fn vkGetDisplayPlaneCapabilities2KHR(
    physicalDevice: VkPhysicalDevice,
    pDisplayPlaneInfo: *const VkDisplayPlaneInfo2KHR,
    pCapabilities: *mut VkDisplayPlaneCapabilities2KHR,
) -> VkResult {
    // SAFETY: valid input and output.
    unsafe {
        let info = &*pDisplayPlaneInfo;
        match entry_of_mode(info.mode) {
            Some(e) if e.display.index == info.planeIndex as usize => (*pCapabilities).capabilities = plane_capabilities(&e),
            _ => return VK_ERROR_INITIALIZATION_FAILED,
        }
    }
    VK_SUCCESS
}

/// The screen is not taken from the system: there is nothing to release.
pub unsafe extern "system" fn vkReleaseDisplayEXT(physicalDevice: VkPhysicalDevice, display: VkDisplayKHR) -> VkResult {
    VK_SUCCESS
}

pub unsafe extern "system" fn vkGetPhysicalDeviceSurfaceCapabilities2EXT(
    physicalDevice: VkPhysicalDevice,
    surface: VkSurfaceKHR,
    pSurfaceCapabilities: *mut VkSurfaceCapabilities2EXT,
) -> VkResult {
    // SAFETY: valid handles and output.
    unsafe {
        let kind = super::surface::kind_of(surface);
        let c = capabilities(physical_of(physicalDevice), kind, None);
        let out = &mut *pSurfaceCapabilities;
        out.minImageCount = c.minImageCount;
        out.maxImageCount = c.maxImageCount;
        out.currentExtent = c.currentExtent;
        out.minImageExtent = c.minImageExtent;
        out.maxImageExtent = c.maxImageExtent;
        out.maxImageArrayLayers = c.maxImageArrayLayers;
        out.supportedTransforms = c.supportedTransforms;
        out.currentTransform = c.currentTransform;
        out.supportedCompositeAlpha = c.supportedCompositeAlpha;
        out.supportedUsageFlags = c.supportedUsageFlags;
        out.supportedSurfaceCounters = if matches!(kind, Some(SurfaceKind::Display { .. })) { VK_SURFACE_COUNTER_VBLANK_BIT_EXT } else { 0 };
    }
    VK_SUCCESS
}

/// The screen is always on; the state is accepted.
pub unsafe extern "system" fn vkDisplayPowerControlEXT(device: VkDevice, display: VkDisplayKHR, pDisplayPowerInfo: *const VkDisplayPowerInfoEXT) -> VkResult {
    if entry_of(display).is_none() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VK_SUCCESS
}

/// The one device event is a screen being plugged in: none comes, so the fence stays unsignaled.
pub unsafe extern "system" fn vkRegisterDeviceEventEXT(
    device: VkDevice,
    pDeviceEventInfo: *const VkDeviceEventInfoEXT,
    pAllocator: *const VkAllocationCallbacks,
    pFence: *mut VkFence,
) -> VkResult {
    // SAFETY: valid output.
    unsafe { put(pFence, Fence::new(false).into_vk()) };
    VK_SUCCESS
}

/// The one display event is the first pixel of a frame going out: a present has written its frame to the screen when it returns, so
/// the event has happened by the time the fence is looked at.
pub unsafe extern "system" fn vkRegisterDisplayEventEXT(
    device: VkDevice,
    display: VkDisplayKHR,
    pDisplayEventInfo: *const VkDisplayEventInfoEXT,
    pAllocator: *const VkAllocationCallbacks,
    pFence: *mut VkFence,
) -> VkResult {
    if entry_of(display).is_none() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: valid output.
    unsafe { put(pFence, Fence::new(true).into_vk()) };
    VK_SUCCESS
}

pub unsafe extern "system" fn vkGetSwapchainCounterEXT(
    device: VkDevice,
    swapchain: VkSwapchainKHR,
    counter: VkSurfaceCounterFlagBitsEXT,
    pCounterValue: *mut u64,
) -> VkResult {
    // SAFETY: valid output; a swapchain on a display surface has the display's rate.
    unsafe {
        let refresh = displays().first().map_or(60_000, |e| e.mode.refresh_mhz);
        put(pCounterValue, vblank_count(refresh));
    }
    VK_SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::display::tests::{screen, Fixed, GUARD};
    use crate::display::set_display_provider;
    use crate::util::lock;
    use std::sync::Arc;

    fn pd() -> VkPhysicalDevice {
        VkPhysicalDevice(std::ptr::null_mut())
    }

    fn with_screen(f: impl FnOnce()) {
        let _g = lock(&GUARD);
        set_display_provider(Some(Arc::new(Fixed(vec![screen("fb0", 640, 480)]))));
        f();
        set_display_provider(None);
    }

    fn one_display() -> VkDisplayKHR {
        let mut count = 0;
        // SAFETY: the two-call idiom with valid outputs.
        unsafe {
            assert_eq!(vkGetPhysicalDeviceDisplayPropertiesKHR(pd(), &mut count, std::ptr::null_mut()), VK_SUCCESS);
            assert_eq!(count, 1);
            let mut p = std::mem::zeroed::<VkDisplayPropertiesKHR>();
            assert_eq!(vkGetPhysicalDeviceDisplayPropertiesKHR(pd(), &mut count, &mut p), VK_SUCCESS);
            assert_eq!(std::ffi::CStr::from_ptr(p.displayName).to_str(), Ok("fb0"));
            assert_eq!((p.physicalResolution.width, p.physicalResolution.height), (640, 480));
            p.display
        }
    }

    #[test]
    fn a_display_has_one_mode_and_one_plane() {
        with_screen(|| {
            let display = one_display();
            // SAFETY: valid outputs.
            unsafe {
                let mut count = 0;
                assert_eq!(vkGetDisplayModePropertiesKHR(pd(), display, &mut count, std::ptr::null_mut()), VK_SUCCESS);
                assert_eq!(count, 1);
                let mut m = std::mem::zeroed::<VkDisplayModePropertiesKHR>();
                assert_eq!(vkGetDisplayModePropertiesKHR(pd(), display, &mut count, &mut m), VK_SUCCESS);
                assert_eq!((m.parameters.visibleRegion.width, m.parameters.visibleRegion.height, m.parameters.refreshRate), (640, 480, 60_000));

                let mut planes = 0;
                assert_eq!(vkGetPhysicalDeviceDisplayPlanePropertiesKHR(pd(), &mut planes, std::ptr::null_mut()), VK_SUCCESS);
                assert_eq!(planes, 1);
                let mut pl = std::mem::zeroed::<VkDisplayPlanePropertiesKHR>();
                assert_eq!(vkGetPhysicalDeviceDisplayPlanePropertiesKHR(pd(), &mut planes, &mut pl), VK_SUCCESS);
                assert_eq!(pl.currentDisplay, display);

                let mut shown = 1;
                let mut d = VkDisplayKHR(0);
                assert_eq!(vkGetDisplayPlaneSupportedDisplaysKHR(pd(), 0, &mut shown, &mut d), VK_SUCCESS);
                assert_eq!((shown, d), (1, display));
                assert_eq!(vkGetDisplayPlaneSupportedDisplaysKHR(pd(), 1, &mut shown, std::ptr::null_mut()), VK_SUCCESS);
                assert_eq!(shown, 0);

                let mut caps = std::mem::zeroed::<VkDisplayPlaneCapabilitiesKHR>();
                assert_eq!(vkGetDisplayPlaneCapabilitiesKHR(pd(), m.displayMode, 0, &mut caps), VK_SUCCESS);
                assert_eq!((caps.minSrcExtent.width, caps.maxDstExtent.height), (640, 480));
                assert_eq!(caps.supportedAlpha, VK_DISPLAY_PLANE_ALPHA_OPAQUE_BIT_KHR);
                assert_eq!(vkGetDisplayPlaneCapabilitiesKHR(pd(), m.displayMode, 1, &mut caps), VK_ERROR_INITIALIZATION_FAILED);
            }
        });
    }

    #[test]
    fn only_the_mode_the_display_runs_in_can_be_created() {
        with_screen(|| {
            let display = one_display();
            let info = |w, h, r| VkDisplayModeCreateInfoKHR {
                sType: VK_STRUCTURE_TYPE_DISPLAY_MODE_CREATE_INFO_KHR,
                pNext: std::ptr::null(),
                flags: 0,
                parameters: VkDisplayModeParametersKHR { visibleRegion: VkExtent2D { width: w, height: h }, refreshRate: r },
            };
            let mut mode = VkDisplayModeKHR(0);
            // SAFETY: valid inputs and outputs.
            unsafe {
                assert_eq!(vkCreateDisplayModeKHR(pd(), display, &info(640, 480, 60_000), std::ptr::null(), &mut mode), VK_SUCCESS);
                assert_ne!(mode.0, 0);
                assert_eq!(vkCreateDisplayModeKHR(pd(), display, &info(800, 600, 60_000), std::ptr::null(), &mut mode), VK_ERROR_INITIALIZATION_FAILED);
                assert_eq!(vkCreateDisplayModeKHR(pd(), display, &info(640, 480, 30_000), std::ptr::null(), &mut mode), VK_ERROR_INITIALIZATION_FAILED);
            }
        });
    }

    #[test]
    fn a_plane_surface_takes_the_size_of_the_mode_and_a_display_capabilities_say_so() {
        with_screen(|| {
            let display = one_display();
            let mode = displays()[0].mode_handle;
            let ci = |w, h, plane| VkDisplaySurfaceCreateInfoKHR {
                sType: VK_STRUCTURE_TYPE_DISPLAY_SURFACE_CREATE_INFO_KHR,
                pNext: std::ptr::null(),
                flags: 0,
                displayMode: mode,
                planeIndex: plane,
                planeStackIndex: 0,
                transform: VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
                globalAlpha: 1.0,
                alphaMode: VK_DISPLAY_PLANE_ALPHA_OPAQUE_BIT_KHR,
                imageExtent: VkExtent2D { width: w, height: h },
            };
            let mut surface = VkSurfaceKHR(0);
            // SAFETY: valid inputs and outputs.
            unsafe {
                let null = VkInstance(std::ptr::null_mut());
                assert_eq!(vkCreateDisplayPlaneSurfaceKHR(null, &ci(320, 200, 0), std::ptr::null(), &mut surface), VK_ERROR_INITIALIZATION_FAILED);
                assert_eq!(vkCreateDisplayPlaneSurfaceKHR(null, &ci(640, 480, 1), std::ptr::null(), &mut surface), VK_ERROR_INITIALIZATION_FAILED);
                assert_eq!(vkCreateDisplayPlaneSurfaceKHR(null, &ci(640, 480, 0), std::ptr::null(), &mut surface), VK_SUCCESS);
                let s = crate::wsi::Surface::from_vk(surface);
                assert_eq!(s.kind, SurfaceKind::Display { display: 0, extent: (640, 480) });
                crate::wsi::Surface::destroy_vk(surface);
            }
            let (dev, _null) = crate::testutil::test_device_null();
            let c = capabilities(&dev.physical, Some(SurfaceKind::Display { display: 0, extent: (640, 480) }), None);
            assert_eq!((c.currentExtent.width, c.currentExtent.height), (640, 480));
            assert_eq!((c.minImageExtent.width, c.maxImageExtent.height), (640, 480));
            assert_eq!(c.supportedTransforms, VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR);
        });
    }

    #[test]
    fn the_display_control_commands_answer_for_a_display_and_refuse_a_stranger() {
        with_screen(|| {
            let display = one_display();
            let dev = VkDevice(std::ptr::null_mut());
            let power = VkDisplayPowerInfoEXT { sType: VK_STRUCTURE_TYPE_DISPLAY_POWER_INFO_EXT, pNext: std::ptr::null(), powerState: 0 };
            let ev = VkDisplayEventInfoEXT { sType: VK_STRUCTURE_TYPE_DISPLAY_EVENT_INFO_EXT, pNext: std::ptr::null(), displayEvent: VK_DISPLAY_EVENT_TYPE_FIRST_PIXEL_OUT_EXT };
            let mut fence = VkFence(0);
            // SAFETY: valid inputs and outputs.
            unsafe {
                assert_eq!(vkDisplayPowerControlEXT(dev, display, &power), VK_SUCCESS);
                assert_eq!(vkDisplayPowerControlEXT(dev, VkDisplayKHR(7), &power), VK_ERROR_INITIALIZATION_FAILED);
                assert_eq!(vkRegisterDisplayEventEXT(dev, display, &ev, std::ptr::null(), &mut fence), VK_SUCCESS);
                crate::sync::Fence::destroy_vk(fence);
                assert_eq!(vkRegisterDisplayEventEXT(dev, VkDisplayKHR(7), &ev, std::ptr::null(), &mut fence), VK_ERROR_INITIALIZATION_FAILED);
                let mut counter = u64::MAX;
                assert_eq!(vkGetSwapchainCounterEXT(dev, VkSwapchainKHR(0), VK_SURFACE_COUNTER_VBLANK_BIT_EXT, &mut counter), VK_SUCCESS);
                assert!(counter < 1_000_000);
            }
        });
    }
}
