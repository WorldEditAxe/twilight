//! Surfaces and swapchains (`VK_KHR_surface`, `VK_KHR_swapchain`, the xcb / xlib / wayland / headless surfaces (the display ones are
//! in `display.rs`), and the
//! extensions of the presentation: `VK_KHR_surface_maintenance1`, `VK_KHR_swapchain_maintenance1`,
//! `VK_KHR_incremental_present`, `VK_KHR_shared_presentable_image`, `VK_KHR_present_id`, `VK_KHR_present_wait`, ...).

use std::sync::Arc;

use vk_types::*;

use super::{device_of, physical_of, put, queue_of, tri};
use crate::instance::PhysicalDevice;
use crate::present_timing::{self, Request};
use crate::resource::Image;
use crate::sync::{Fence, Semaphore};
use crate::util::{enumerate, find, find_mut, slice};
use crate::wsi::{
    compatible_present_modes, is_shared_mode, HdrMetadata, surface_formats, PresentArgs, Surface, SurfaceKind, Swapchain, COMPOSITE_ALPHAS, MAX_IMAGES, MIN_IMAGES, PRESENT_GRAVITIES,
    PRESENT_MODES, PRESENT_SCALINGS, SURFACE_TRANSFORMS, SURFACE_USAGE,
};

pub(super) fn new_surface(kind: SurfaceKind, out: *mut VkSurfaceKHR) -> VkResult {
    // SAFETY: valid output.
    unsafe { put(out, Arc::new(Surface { kind }).into_vk()) };
    VK_SUCCESS
}

pub unsafe extern "system" fn vkCreateXcbSurfaceKHR(
    instance: VkInstance,
    pCreateInfo: *const VkXcbSurfaceCreateInfoKHR,
    pAllocator: *const VkAllocationCallbacks,
    pSurface: *mut VkSurfaceKHR,
) -> VkResult {
    // SAFETY: valid create info.
    let ci = unsafe { &*pCreateInfo };
    new_surface(SurfaceKind::Xcb { connection: ci.connection as usize, window: ci.window }, pSurface)
}

pub unsafe extern "system" fn vkCreateXlibSurfaceKHR(
    instance: VkInstance,
    pCreateInfo: *const VkXlibSurfaceCreateInfoKHR,
    pAllocator: *const VkAllocationCallbacks,
    pSurface: *mut VkSurfaceKHR,
) -> VkResult {
    // SAFETY: valid create info.
    let ci = unsafe { &*pCreateInfo };
    new_surface(SurfaceKind::Xlib { display: ci.dpy as usize, window: ci.window as u64 }, pSurface)
}

pub unsafe extern "system" fn vkCreateWaylandSurfaceKHR(
    instance: VkInstance,
    pCreateInfo: *const VkWaylandSurfaceCreateInfoKHR,
    pAllocator: *const VkAllocationCallbacks,
    pSurface: *mut VkSurfaceKHR,
) -> VkResult {
    // SAFETY: valid create info.
    let ci = unsafe { &*pCreateInfo };
    new_surface(SurfaceKind::Wayland { display: ci.display as usize, surface: ci.surface as usize }, pSurface)
}

pub unsafe extern "system" fn vkCreateHeadlessSurfaceEXT(
    instance: VkInstance,
    pCreateInfo: *const VkHeadlessSurfaceCreateInfoEXT,
    pAllocator: *const VkAllocationCallbacks,
    pSurface: *mut VkSurfaceKHR,
) -> VkResult {
    new_surface(SurfaceKind::Headless, pSurface)
}

pub unsafe extern "system" fn vkDestroySurfaceKHR(instance: VkInstance, surface: VkSurfaceKHR, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by one of the vkCreate*SurfaceKHR commands.
    unsafe { Surface::destroy_vk(surface) }
}

// Every queue family presents: a present reads the image back and hands it to the presenter, whichever queue it came from.

pub unsafe extern "system" fn vkGetPhysicalDeviceXcbPresentationSupportKHR(
    physicalDevice: VkPhysicalDevice,
    queueFamilyIndex: u32,
    connection: *mut xcb_connection_t,
    visual_id: xcb_visualid_t,
) -> VkBool32 {
    1
}

pub unsafe extern "system" fn vkGetPhysicalDeviceXlibPresentationSupportKHR(
    physicalDevice: VkPhysicalDevice,
    queueFamilyIndex: u32,
    dpy: *mut Display,
    visualID: VisualID,
) -> VkBool32 {
    1
}

pub unsafe extern "system" fn vkGetPhysicalDeviceWaylandPresentationSupportKHR(
    physicalDevice: VkPhysicalDevice,
    queueFamilyIndex: u32,
    display: *mut wl_display,
) -> VkBool32 {
    1
}

pub unsafe extern "system" fn vkGetPhysicalDeviceSurfaceSupportKHR(
    physicalDevice: VkPhysicalDevice,
    queueFamilyIndex: u32,
    surface: VkSurfaceKHR,
    pSupported: *mut VkBool32,
) -> VkResult {
    // SAFETY: valid output.
    unsafe { put(pSupported, 1) };
    VK_SUCCESS
}

/// The kind of the surface `surface` (`None` for a null handle, which a surface query that names the surface some other way passes).
pub(super) fn kind_of(surface: VkSurfaceKHR) -> Option<SurfaceKind> {
    // SAFETY: a live surface handle when not null.
    (surface.0 != 0).then(|| unsafe { Surface::from_vk(surface) }.kind)
}

/// The capabilities of a surface of `kind` for a swapchain in `mode` (any mode: `None`). The image count is where the modes
/// differ: the image of a shared present mode is the only one.
pub(super) fn capabilities(pd: &PhysicalDevice, kind: Option<SurfaceKind>, mode: Option<VkPresentModeKHR>) -> VkSurfaceCapabilitiesKHR {
    let max = pd.adapter.limits().max_texture_dimension_2d as u32;
    let shared = mode.is_some_and(is_shared_mode);
    // A display plane shows its mode and nothing else: the swapchain is as large as the mode, and the screen takes no transform and no alpha.
    if let Some(SurfaceKind::Display { extent: (width, height), .. }) = kind {
        let extent = VkExtent2D { width, height };
        return VkSurfaceCapabilitiesKHR {
            minImageCount: if shared { 1 } else { MIN_IMAGES },
            maxImageCount: if shared { 1 } else { MAX_IMAGES },
            currentExtent: extent,
            minImageExtent: extent,
            maxImageExtent: extent,
            maxImageArrayLayers: 1,
            supportedTransforms: VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
            currentTransform: VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
            supportedCompositeAlpha: VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR | VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
            supportedUsageFlags: SURFACE_USAGE,
        };
    }
    VkSurfaceCapabilitiesKHR {
        minImageCount: if shared { 1 } else { MIN_IMAGES },
        maxImageCount: if shared { 1 } else { MAX_IMAGES },
        // The window size is not known to the emulator: the application picks it. (A headless surface has no window at all, and
        // Mesa's reports the same special value: applications that create a swapchain only when `currentExtent` is it or the size
        // of their window, as vkQuake does, would otherwise never get one on a headless surface.)
        currentExtent: VkExtent2D { width: u32::MAX, height: u32::MAX },
        minImageExtent: VkExtent2D { width: 1, height: 1 },
        maxImageExtent: VkExtent2D { width: max, height: max },
        maxImageArrayLayers: 1,
        supportedTransforms: SURFACE_TRANSFORMS,
        currentTransform: VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        supportedCompositeAlpha: COMPOSITE_ALPHAS,
        supportedUsageFlags: SURFACE_USAGE,
    }
}

/// The flags a swapchain of a headless surface can be created with: every one of the swapchain extensions the device has. (A protected
/// swapchain also takes `VkSurfaceProtectedCapabilitiesKHR::supportsProtected` and the `protectedMemory` feature, which this device
/// does not have.)
const SWAPCHAIN_FLAGS: VkSwapchainCreateFlagsKHR = VK_SWAPCHAIN_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT_KHR
    | VK_SWAPCHAIN_CREATE_PROTECTED_BIT_KHR
    | VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR
    | VK_SWAPCHAIN_CREATE_DEFERRED_MEMORY_ALLOCATION_BIT_KHR
    | VK_SWAPCHAIN_CREATE_PRESENT_ID_2_BIT_KHR
    | VK_SWAPCHAIN_CREATE_PRESENT_WAIT_2_BIT_KHR
    | VK_SWAPCHAIN_CREATE_PRESENT_TIMING_BIT_EXT
    | VK_SWAPCHAIN_CREATE_MULTISAMPLED_RENDER_TO_SINGLE_SAMPLED_BIT_EXT;

/// What a shared presentable image can be used for (an input attachment among it: the image is read as it is drawn).
const SHARED_USAGE: VkImageUsageFlags = SURFACE_USAGE | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;

pub unsafe extern "system" fn vkGetPhysicalDeviceSurfaceCapabilitiesKHR(
    physicalDevice: VkPhysicalDevice,
    surface: VkSurfaceKHR,
    pSurfaceCapabilities: *mut VkSurfaceCapabilitiesKHR,
) -> VkResult {
    // SAFETY: valid handle and output.
    unsafe { put(pSurfaceCapabilities, capabilities(physical_of(physicalDevice), kind_of(surface), None)) };
    VK_SUCCESS
}

/// Fills `list` (the array of a `Vk*Count` / `pVk*` pair in an output structure) the way the two-call idiom of a
/// structure query does: the count when the array is null, else as many as fit (the structure has no result code of its own).
///
/// # Safety
/// `out` must be valid for `*count` writes when not null.
unsafe fn fill_list<T: Copy>(items: &[T], count: &mut u32, out: *mut T) {
    if out.is_null() {
        *count = items.len() as u32;
        return;
    }
    let n = (*count as usize).min(items.len());
    for (i, item) in items.iter().take(n).enumerate() {
        // SAFETY: within the caller's array.
        unsafe { out.add(i).write(*item) };
    }
    *count = n as u32;
}

pub unsafe extern "system" fn vkGetPhysicalDeviceSurfaceCapabilities2KHR(
    physicalDevice: VkPhysicalDevice,
    pSurfaceInfo: *const VkPhysicalDeviceSurfaceInfo2KHR,
    pSurfaceCapabilities: *mut VkSurfaceCapabilities2KHR,
) -> VkResult {
    // SAFETY: valid handle, input chain and output chain.
    unsafe {
        let mode = find::<VkSurfacePresentModeKHR>((*pSurfaceInfo).pNext).map(|m| m.presentMode);
        if mode.is_some_and(|m| !PRESENT_MODES.contains(&m)) {
            return VK_ERROR_SURFACE_LOST_KHR;
        }
        let out = &mut *pSurfaceCapabilities;
        out.surfaceCapabilities = capabilities(physical_of(physicalDevice), kind_of((*pSurfaceInfo).surface), mode);
        let next = out.pNext;
        // A swapchain cannot be protected: the presented images are read back from ordinary memory.
        if let Some(p) = find_mut::<VkSurfaceProtectedCapabilitiesKHR>(next) {
            p.supportsProtected = 0;
        }
        if let Some(s) = find_mut::<VkSharedPresentSurfaceCapabilitiesKHR>(next) {
            s.sharedPresentSupportedUsageFlags = SHARED_USAGE;
        }
        if let Some(s) = find_mut::<VkSharedPresentSurfaceCapabilities2KHR>(next) {
            s.sharedPresentSupportedUsageFlags = SHARED_USAGE as VkImageUsageFlags2KHR;
        }
        // Every mode of the surface can be made for low latency (`VK_NV_low_latency2`).
        if let Some(l) = find_mut::<VkLatencySurfaceCapabilitiesNV>(next) {
            fill_list(&PRESENT_MODES, &mut l.presentModeCount, l.pPresentModes);
        }
        // The modes a swapchain of the mode asked about can be switched among (none when no mode was asked about).
        if let Some(c) = find_mut::<VkSurfacePresentModeCompatibilityKHR>(next) {
            let modes = mode.map(compatible_present_modes).unwrap_or_default();
            fill_list(&modes, &mut c.presentModeCount, c.pPresentModes);
        }
        // The window of a headless surface is any size, so every way of fitting the image to it applies, with the size
        // of the image anything a swapchain can have.
        if let Some(s) = find_mut::<VkSurfacePresentScalingCapabilitiesKHR>(next) {
            let caps = &out.surfaceCapabilities;
            s.supportedPresentScaling = PRESENT_SCALINGS;
            s.supportedPresentGravityX = PRESENT_GRAVITIES;
            s.supportedPresentGravityY = PRESENT_GRAVITIES;
            s.minScaledImageExtent = caps.minImageExtent;
            s.maxScaledImageExtent = caps.maxImageExtent;
        }
        // What a swapchain of the surface can be created with (a protected one and one that binds device group regions cannot).
        if let Some(f) = find_mut::<VkSwapchainFlagsSurfaceCapabilitiesEXT>(next) {
            f.swapchainSupportedFlags = SWAPCHAIN_FLAGS;
        }
        // The usages in the form that has bits beyond 32 (`VK_KHR_extended_flags`).
        if let Some(u) = find_mut::<VkImageUsageFlags2CreateInfoKHR>(next) {
            u.usage = out.surfaceCapabilities.supportedUsageFlags as VkImageUsageFlags2KHR;
        }
        if let Some(s) = find_mut::<VkSurfaceCapabilitiesPresentId2KHR>(next) {
            s.presentId2Supported = 1;
        }
        if let Some(s) = find_mut::<VkSurfaceCapabilitiesPresentWait2KHR>(next) {
            s.presentWait2Supported = 1;
        }
        // The virtual display times every stage of a present, and a present can target a time on it.
        if let Some(s) = find_mut::<VkPresentTimingSurfaceCapabilitiesEXT>(next) {
            s.presentTimingSupported = 1;
            s.presentAtAbsoluteTimeSupported = 1;
            s.presentAtRelativeTimeSupported = 1;
            s.presentStageQueries = present_timing::PRESENT_STAGES;
        }
    }
    VK_SUCCESS
}

/// The formats of a surface: the color spaces besides sRGB's only for an instance that enabled `VK_EXT_swapchain_colorspace`.
fn formats_of(pd: &PhysicalDevice) -> Vec<VkSurfaceFormatKHR> {
    surface_formats(pd.instance.extensions.iter().any(|e| e == "VK_EXT_swapchain_colorspace"))
}

pub unsafe extern "system" fn vkGetPhysicalDeviceSurfaceFormatsKHR(
    physicalDevice: VkPhysicalDevice,
    surface: VkSurfaceKHR,
    pSurfaceFormatCount: *mut u32,
    pSurfaceFormats: *mut VkSurfaceFormatKHR,
) -> VkResult {
    // SAFETY: valid per the two-call idiom.
    unsafe { enumerate(&formats_of(physical_of(physicalDevice)), pSurfaceFormatCount, pSurfaceFormats) }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceSurfaceFormats2KHR(
    physicalDevice: VkPhysicalDevice,
    pSurfaceInfo: *const VkPhysicalDeviceSurfaceInfo2KHR,
    pSurfaceFormatCount: *mut u32,
    pSurfaceFormats: *mut VkSurfaceFormat2KHR,
) -> VkResult {
    // SAFETY: valid per the two-call idiom.
    unsafe {
        let formats = formats_of(physical_of(physicalDevice));
        if pSurfaceFormats.is_null() {
            *pSurfaceFormatCount = formats.len() as u32;
            return VK_SUCCESS;
        }
        let n = (*pSurfaceFormatCount as usize).min(formats.len());
        for (i, f) in formats.iter().take(n).enumerate() {
            (*pSurfaceFormats.add(i)).surfaceFormat = *f;
            if let Some(c) = crate::util::find_mut::<VkImageCompressionPropertiesEXT>((*pSurfaceFormats.add(i)).pNext) {
                super::v14::uncompressed(c);
            }
        }
        *pSurfaceFormatCount = n as u32;
        if n < formats.len() {
            VK_INCOMPLETE
        } else {
            VK_SUCCESS
        }
    }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceSurfacePresentModesKHR(
    physicalDevice: VkPhysicalDevice,
    surface: VkSurfaceKHR,
    pPresentModeCount: *mut u32,
    pPresentModes: *mut VkPresentModeKHR,
) -> VkResult {
    // A query without a surface (`VK_GOOGLE_surfaceless_query`) names the modes every surface has.
    let modes: &[VkPresentModeKHR] = if surface.is_null() { &[VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_SHARED_DEMAND_REFRESH_KHR, VK_PRESENT_MODE_SHARED_CONTINUOUS_REFRESH_KHR] } else { &PRESENT_MODES };
    // SAFETY: valid per the two-call idiom.
    unsafe { enumerate(modes, pPresentModeCount, pPresentModes) }
}

/// Each physical device of a group presents its own images.
pub unsafe extern "system" fn vkGetDeviceGroupPresentCapabilitiesKHR(device: VkDevice, pDeviceGroupPresentCapabilities: *mut VkDeviceGroupPresentCapabilitiesKHR) -> VkResult {
    // SAFETY: a valid output.
    unsafe {
        let c = &mut *pDeviceGroupPresentCapabilities;
        c.presentMask = [0; 32];
        for i in 0..device_of(device).enabled.group_size() as usize {
            c.presentMask[i] = 1 << i;
        }
        c.modes = VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR;
    }
    VK_SUCCESS
}

pub unsafe extern "system" fn vkGetDeviceGroupSurfacePresentModesKHR(device: VkDevice, surface: VkSurfaceKHR, pModes: *mut VkDeviceGroupPresentModeFlagsKHR) -> VkResult {
    // SAFETY: a valid output.
    unsafe { put(pModes, VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR) };
    VK_SUCCESS
}

pub unsafe extern "system" fn vkGetPhysicalDevicePresentRectanglesKHR(
    physicalDevice: VkPhysicalDevice,
    surface: VkSurfaceKHR,
    pRectCount: *mut u32,
    pRects: *mut VkRect2D,
) -> VkResult {
    // SAFETY: a live physical device handle.
    let caps = capabilities(unsafe { physical_of(physicalDevice) }, kind_of(surface), None);
    let rect = VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: caps.currentExtent };
    // SAFETY: valid per the two-call idiom.
    unsafe { enumerate(&[rect], pRectCount, pRects) }
}

pub unsafe extern "system" fn vkCreateSwapchainKHR(
    device: VkDevice,
    pCreateInfo: *const VkSwapchainCreateInfoKHR,
    pAllocator: *const VkAllocationCallbacks,
    pSwapchain: *mut VkSwapchainKHR,
) -> VkResult {
    // SAFETY: valid handles.
    unsafe {
        let sc = tri!(Swapchain::new(device_of(device), &*pCreateInfo));
        put(pSwapchain, sc.into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroySwapchainKHR(device: VkDevice, swapchain: VkSwapchainKHR, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreateSwapchainKHR.
    unsafe { Swapchain::destroy_vk(swapchain) }
}

pub unsafe extern "system" fn vkGetSwapchainImagesKHR(
    device: VkDevice,
    swapchain: VkSwapchainKHR,
    pSwapchainImageCount: *mut u32,
    pSwapchainImages: *mut VkImage,
) -> VkResult {
    // SAFETY: valid handles and per the two-call idiom. The handle is the image's address: it stays valid while the
    // swapchain (which owns the image) lives, and asking twice yields the same handles.
    unsafe {
        let images: Vec<VkImage> = Swapchain::from_vk(swapchain).images.iter().map(|i| VkImage(Arc::as_ptr(i) as usize as u64)).collect();
        enumerate(&images, pSwapchainImageCount, pSwapchainImages)
    }
}

/// `vkAcquireNextImageKHR` and `vkAcquireNextImage2KHR` (the device mask of a group of one is always 1).
unsafe fn acquire(swapchain: VkSwapchainKHR, timeout: u64, semaphore: VkSemaphore, fence: VkFence, out: *mut u32) -> VkResult {
    // SAFETY: valid handles.
    unsafe {
        let sem = (semaphore.0 != 0).then(|| Semaphore::arc_from_vk(semaphore));
        let fen = (fence.0 != 0).then(|| Fence::arc_from_vk(fence));
        let (r, index) = Swapchain::from_vk(swapchain).acquire(timeout, sem.as_ref(), fen.as_ref());
        if r == VK_SUCCESS {
            put(out, index);
        }
        r
    }
}

pub unsafe extern "system" fn vkAcquireNextImageKHR(
    device: VkDevice,
    swapchain: VkSwapchainKHR,
    timeout: u64,
    semaphore: VkSemaphore,
    fence: VkFence,
    pImageIndex: *mut u32,
) -> VkResult {
    let _t = crate::apitime::time(crate::apitime::ACQUIRE);
    // SAFETY: valid handles.
    unsafe { acquire(swapchain, timeout, semaphore, fence, pImageIndex) }
}

pub unsafe extern "system" fn vkAcquireNextImage2KHR(
    device: VkDevice,
    pAcquireInfo: *const VkAcquireNextImageInfoKHR,
    pImageIndex: *mut u32,
) -> VkResult {
    // SAFETY: valid info.
    unsafe {
        let i = &*pAcquireInfo;
        acquire(i.swapchain, i.timeout, i.semaphore, i.fence, pImageIndex)
    }
}

/// `VkReleaseSwapchainImagesInfoKHR` (`VK_KHR_swapchain_maintenance1`).
pub unsafe extern "system" fn vkReleaseSwapchainImagesKHR(device: VkDevice, pReleaseInfo: *const VkReleaseSwapchainImagesInfoKHR) -> VkResult {
    // SAFETY: valid info.
    unsafe {
        let r = &*pReleaseInfo;
        Swapchain::from_vk(r.swapchain).release_images(slice(r.pImageIndices, r.imageIndexCount))
    }
}

/// `vkGetSwapchainStatusKHR` (`VK_KHR_shared_presentable_image`): the image of a shared swapchain is shown (as long as
/// the swapchain can still present).
pub unsafe extern "system" fn vkGetSwapchainStatusKHR(device: VkDevice, swapchain: VkSwapchainKHR) -> VkResult {
    // SAFETY: a live swapchain.
    if unsafe { Swapchain::from_vk(swapchain) }.is_retired() {
        VK_ERROR_OUT_OF_DATE_KHR
    } else {
        VK_SUCCESS
    }
}

/// `vkWaitForPresentKHR` (`VK_KHR_present_wait`).
pub unsafe extern "system" fn vkWaitForPresentKHR(device: VkDevice, swapchain: VkSwapchainKHR, presentId: u64, timeout: u64) -> VkResult {
    let _t = crate::apitime::time(crate::apitime::WAIT_PRESENT);
    // SAFETY: a live swapchain.
    unsafe { Swapchain::from_vk(swapchain) }.wait_for_present(presentId, timeout)
}

/// `vkSetSwapchainPresentTimingQueueSizeEXT` (`VK_EXT_present_timing`).
pub unsafe extern "system" fn vkSetSwapchainPresentTimingQueueSizeEXT(device: VkDevice, swapchain: VkSwapchainKHR, size: u32) -> VkResult {
    // SAFETY: a live swapchain.
    unsafe { Swapchain::from_vk(swapchain) }.timing.set_queue_size(size)
}

/// `vkGetSwapchainTimingPropertiesEXT`: the virtual display's refresh cycle (a fixed rate: the interval is the duration).
pub unsafe extern "system" fn vkGetSwapchainTimingPropertiesEXT(
    device: VkDevice,
    swapchain: VkSwapchainKHR,
    pSwapchainTimingProperties: *mut VkSwapchainTimingPropertiesEXT,
    pSwapchainTimingPropertiesCounter: *mut u64,
) -> VkResult {
    // SAFETY: valid outputs (the counter may be null).
    unsafe {
        (*pSwapchainTimingProperties).refreshDuration = present_timing::REFRESH_DURATION_NS;
        (*pSwapchainTimingProperties).refreshInterval = present_timing::REFRESH_DURATION_NS;
        if !pSwapchainTimingPropertiesCounter.is_null() {
            *pSwapchainTimingPropertiesCounter = 1;
        }
    }
    VK_SUCCESS
}

/// `vkGetSwapchainTimeDomainPropertiesEXT`: the domains a swapchain reports in, which never change.
pub unsafe extern "system" fn vkGetSwapchainTimeDomainPropertiesEXT(
    device: VkDevice,
    swapchain: VkSwapchainKHR,
    pSwapchainTimeDomainProperties: *mut VkSwapchainTimeDomainPropertiesEXT,
    pTimeDomainsCounter: *mut u64,
) -> VkResult {
    // SAFETY: valid outputs (the counter may be null); the arrays hold `timeDomainCount` entries.
    unsafe {
        let p = &mut *pSwapchainTimeDomainProperties;
        let domains = present_timing::time_domains();
        if !pTimeDomainsCounter.is_null() {
            *pTimeDomainsCounter = 1;
        }
        if p.pTimeDomains.is_null() && p.pTimeDomainIds.is_null() {
            p.timeDomainCount = domains.len() as u32;
            return VK_SUCCESS;
        }
        let n = (p.timeDomainCount as usize).min(domains.len());
        for (i, &(d, id)) in domains.iter().take(n).enumerate() {
            p.pTimeDomains.add(i).write(d);
            p.pTimeDomainIds.add(i).write(id);
        }
        p.timeDomainCount = n as u32;
        if n < domains.len() {
            VK_INCOMPLETE
        } else {
            VK_SUCCESS
        }
    }
}

/// `vkGetPastPresentationTimingEXT`: the results of the presents whose stages are over, which the application takes
/// (their slots are free for the next presents).
pub unsafe extern "system" fn vkGetPastPresentationTimingEXT(
    device: VkDevice,
    pPastPresentationTimingInfo: *const VkPastPresentationTimingInfoEXT,
    pPastPresentationTimingProperties: *mut VkPastPresentationTimingPropertiesEXT,
) -> VkResult {
    // SAFETY: valid info and output; the output's array holds `presentationTimingCount` entries, each with room for
    // `presentStageCount` stage times.
    unsafe {
        let timing = &Swapchain::from_vk((*pPastPresentationTimingInfo).swapchain).timing;
        let out = &mut *pPastPresentationTimingProperties;
        out.timingPropertiesCounter = 1;
        out.timeDomainsCounter = 1;
        let reports = timing.done();
        if out.pPresentationTimings.is_null() {
            out.presentationTimingCount = reports.len() as u32;
            return VK_SUCCESS;
        }
        let n = (out.presentationTimingCount as usize).min(reports.len());
        let mut complete = Vec::with_capacity(n);
        for (i, r) in reports.iter().take(n).enumerate() {
            let t = &mut *out.pPresentationTimings.add(i);
            t.presentId = r.present_id;
            t.targetTime = r.target_time;
            t.timeDomain = r.domain;
            t.timeDomainId = r.domain_id;
            let room = t.presentStageCount as usize;
            let written = room.min(r.stages.len());
            for (j, &(stage, time)) in r.stages.iter().take(written).enumerate() {
                t.pPresentStages.add(j).write(VkPresentStageTimeEXT { stage, time });
            }
            t.presentStageCount = written as u32;
            // (A result whose stages did not all fit is not complete; its slot stays with it.)
            t.reportComplete = (written == r.stages.len()) as VkBool32;
            complete.push(written == r.stages.len());
        }
        out.presentationTimingCount = n as u32;
        // The complete ones, in order, free their slots.
        timing.release(complete.iter().take_while(|&&c| c).count());
        if n < reports.len() {
            VK_INCOMPLETE
        } else {
            VK_SUCCESS
        }
    }
}

/// `vkGetRefreshCycleDurationGOOGLE` (`VK_GOOGLE_display_timing`).
pub unsafe extern "system" fn vkGetRefreshCycleDurationGOOGLE(device: VkDevice, swapchain: VkSwapchainKHR, pDisplayTimingProperties: *mut VkRefreshCycleDurationGOOGLE) -> VkResult {
    // SAFETY: a valid output.
    unsafe { (*pDisplayTimingProperties).refreshDuration = present_timing::REFRESH_DURATION_NS };
    VK_SUCCESS
}

/// `vkGetPastPresentationTimingGOOGLE`: the presents (of the ones that came with a `VkPresentTimeGOOGLE`) that are shown by now.
pub unsafe extern "system" fn vkGetPastPresentationTimingGOOGLE(
    device: VkDevice,
    swapchain: VkSwapchainKHR,
    pPresentationTimingCount: *mut u32,
    pPresentationTimings: *mut VkPastPresentationTimingGOOGLE,
) -> VkResult {
    // SAFETY: a live swapchain and the two-call idiom's arguments.
    unsafe {
        let timing = &Swapchain::from_vk(swapchain).timing;
        if pPresentationTimings.is_null() {
            *pPresentationTimingCount = timing.take_google(None).0.len() as u32;
            return VK_SUCCESS;
        }
        let (out, more) = timing.take_google(Some(*pPresentationTimingCount as usize));
        for (i, t) in out.iter().enumerate() {
            pPresentationTimings.add(i).write(*t);
        }
        *pPresentationTimingCount = out.len() as u32;
        if more {
            VK_INCOMPLETE
        } else {
            VK_SUCCESS
        }
    }
}

/// `vkWaitForPresent2KHR` (`VK_KHR_present_wait2`).
pub unsafe extern "system" fn vkWaitForPresent2KHR(device: VkDevice, swapchain: VkSwapchainKHR, pPresentWait2Info: *const VkPresentWait2InfoKHR) -> VkResult {
    let _t = crate::apitime::time(crate::apitime::WAIT_PRESENT);
    // SAFETY: a live swapchain and a valid info.
    unsafe {
        let i = &*pPresentWait2Info;
        Swapchain::from_vk(swapchain).wait_for_present(i.presentId, i.timeout)
    }
}

/// `vkSetHdrMetadataEXT` (`VK_EXT_hdr_metadata`): kept with the swapchain and given to the presenter with its frames.
pub unsafe extern "system" fn vkSetHdrMetadataEXT(device: VkDevice, swapchainCount: u32, pSwapchains: *const VkSwapchainKHR, pMetadata: *const VkHdrMetadataEXT) {
    // SAFETY: arrays of `swapchainCount` live handles and metadata.
    unsafe {
        for (&sc, m) in slice(pSwapchains, swapchainCount).iter().zip(slice(pMetadata, swapchainCount)) {
            Swapchain::from_vk(sc).set_hdr_metadata(HdrMetadata::from_vk(m));
        }
    }
}

pub unsafe extern "system" fn vkQueuePresentKHR(queue: VkQueue, pPresentInfo: *const VkPresentInfoKHR) -> VkResult {
    let _t = crate::apitime::time(crate::apitime::PRESENT);
    // SAFETY: valid handles and arrays.
    unsafe {
        let q = queue_of(queue);
        let info = &*pPresentInfo;
        // The wait semaphores must be signaled by earlier submissions; run anything that was waiting for them.
        for &s in slice(info.pWaitSemaphores, info.waitSemaphoreCount) {
            let sem = Semaphore::from_vk(s);
            if !sem.ready(0) {
                q.device.run_parked();
            }
            if sem.ready(0) {
                sem.consume();
            }
        }
        let count = info.swapchainCount;
        // What the chain says about each swapchain (an array has one entry for each).
        let fences = find::<VkSwapchainPresentFenceInfoKHR>(info.pNext).map(|f| slice(f.pFences, count));
        let modes = find::<VkSwapchainPresentModeInfoKHR>(info.pNext).map(|m| slice(m.pPresentModes, count));
        let regions = find::<VkPresentRegionsKHR>(info.pNext).filter(|r| !r.pRegions.is_null()).map(|r| slice(r.pRegions, r.swapchainCount.min(count)));
        let timings = find::<VkPresentTimingsInfoEXT>(info.pNext).filter(|t| !t.pTimingInfos.is_null()).map(|t| slice(t.pTimingInfos, t.swapchainCount.min(count)));
        let google = find::<VkPresentTimesInfoGOOGLE>(info.pNext).filter(|t| !t.pTimes.is_null()).map(|t| slice(t.pTimes, t.swapchainCount.min(count)));
        let ids = find::<VkPresentIdKHR>(info.pNext)
            .map(|p| slice(p.pPresentIds, p.swapchainCount.min(count)))
            .or_else(|| find::<VkPresentId2KHR>(info.pNext).map(|p| slice(p.pPresentIds, p.swapchainCount.min(count))));
        let mut overall = VK_SUCCESS;
        let results = if info.pResults.is_null() { None } else { Some(info.pResults) };
        for (i, (&sc, &index)) in slice(info.pSwapchains, count).iter().zip(slice(info.pImageIndices, count)).enumerate() {
            let swapchain = Swapchain::from_vk(sc);
            let args = PresentArgs {
                mode: modes.map(|m| m[i]),
                damage: regions
                    .and_then(|r| r.get(i))
                    .map(|r| slice(r.pRectangles, r.rectangleCount).to_vec())
                    .unwrap_or_default(),
                id: ids.and_then(|p| p.get(i)).copied().unwrap_or(0),
                fence: fences.and_then(|f| f.get(i)).filter(|f| f.0 != 0).map(|&f| Fence::arc_from_vk(f)),
                timing: {
                    let t = timings.and_then(|t| t.get(i)).map(|t| Request::from_vk(t, ids.and_then(|p| p.get(i)).copied().unwrap_or(0)));
                    let g = google.and_then(|g| g.get(i)).map(|g| (g.presentID, g.desiredPresentTime));
                    match (t, g) {
                        (None, None) => None,
                        (t, g) => Some(Request { google: g, ..t.unwrap_or_default() }),
                    }
                },
            };
            let r = swapchain.present(index, args);
            if let Some(out) = results {
                out.add(i).write(r);
            }
            if r != VK_SUCCESS && overall == VK_SUCCESS {
                overall = r;
            }
        }
        overall
    }
}

/// `VkBindImageMemorySwapchainInfoKHR`: the image (made with `VkImageSwapchainCreateInfoKHR`) becomes image
/// `imageIndex` of the swapchain.
///
/// # Safety
/// The handles must be live.
pub(crate) unsafe fn bind_swapchain_image(image: VkImage, info: &VkBindImageMemorySwapchainInfoKHR) -> VkResult {
    // SAFETY: live handles.
    unsafe { Swapchain::from_vk(info.swapchain).bind_image(&Image::arc_from_vk(image), info.imageIndex) }
}

/// `vkSetLatencySleepModeNV` (`VK_NV_low_latency2`): a null info switches the mode off.
pub unsafe extern "system" fn vkSetLatencySleepModeNV(device: VkDevice, swapchain: VkSwapchainKHR, pSleepModeInfo: *const VkLatencySleepModeInfoNV) -> VkResult {
    // SAFETY: a live swapchain and null or a valid info.
    unsafe {
        Swapchain::from_vk(swapchain).latency.set_sleep_mode(pSleepModeInfo.as_ref());
    }
    VK_SUCCESS
}

/// `vkLatencySleepNV`: keeps the minimum interval, then signals the timeline semaphore.
pub unsafe extern "system" fn vkLatencySleepNV(device: VkDevice, swapchain: VkSwapchainKHR, pSleepInfo: *const VkLatencySleepInfoNV) -> VkResult {
    // SAFETY: a live swapchain and a valid info naming a live timeline semaphore.
    unsafe {
        Swapchain::from_vk(swapchain).latency.sleep();
        let i = &*pSleepInfo;
        Semaphore::from_vk(i.signalSemaphore).signal(i.value);
        // Batches parked on this semaphore can run now.
        device_of(device).run_parked()
    }
}

/// `vkSetLatencyMarkerNV`.
pub unsafe extern "system" fn vkSetLatencyMarkerNV(device: VkDevice, swapchain: VkSwapchainKHR, pLatencyMarkerInfo: *const VkSetLatencyMarkerInfoNV) {
    // SAFETY: a live swapchain and a valid info.
    unsafe {
        let i = &*pLatencyMarkerInfo;
        Swapchain::from_vk(swapchain).latency.set_marker(i.presentID, i.marker);
    }
}

/// `vkGetLatencyTimingsNV`: without an array the count of the frames reported, else as many as fit.
pub unsafe extern "system" fn vkGetLatencyTimingsNV(device: VkDevice, swapchain: VkSwapchainKHR, pLatencyMarkerInfo: *mut VkGetLatencyMarkerInfoNV) {
    // SAFETY: a live swapchain and a valid info whose array holds `timingCount` entries.
    unsafe {
        let info = &mut *pLatencyMarkerInfo;
        let reports = Swapchain::from_vk(swapchain).latency.reports();
        if info.pTimings.is_null() {
            info.timingCount = reports.len() as u32;
            return;
        }
        let n = reports.len().min(info.timingCount as usize);
        for (i, r) in reports.into_iter().take(n).enumerate() {
            let out = &mut *info.pTimings.add(i);
            let next = out.pNext;
            *out = r;
            out.pNext = next;
        }
        info.timingCount = n as u32;
    }
}

/// `vkQueueNotifyOutOfBandNV`: the queue's work is not part of the frames the markers bracket, which is all the device keeps.
pub unsafe extern "system" fn vkQueueNotifyOutOfBandNV(queue: VkQueue, pQueueTypeInfo: *const VkOutOfBandQueueTypeInfoNV) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_surface_leaves_its_size_to_the_swapchain() {
        let (dev, _null) = crate::testutil::test_device_null();
        let size = |c: VkSurfaceCapabilitiesKHR| (c.currentExtent.width, c.currentExtent.height);
        let special = (u32::MAX, u32::MAX);
        assert_eq!(size(capabilities(&dev.physical, Some(SurfaceKind::Headless), None)), special);
        assert_eq!(size(capabilities(&dev.physical, Some(SurfaceKind::Xcb { connection: 0, window: 0 }), None)), special);
        assert_eq!(size(capabilities(&dev.physical, None, None)), special);
    }
}
