/*
 * Filament's Vulkan platform for Twilight: the window is a canvas, the surface comes from VK_TWILIGHT_canvas_surface
 * (vkCreateCanvasSurfaceTWILIGHT, the counterpart of vkCreateWin32SurfaceKHR / vkCreateMetalSurfaceEXT), and the rest
 * is Filament's own VulkanPlatform: instance, device, the standard swapchain (VulkanPlatformSwapChainImpl), which
 * Twilight shows in the canvas at vkQueuePresentKHR.
 *
 * Licensed under the Apache License, Version 2.0, as Filament.
 */
#pragma once

#include <backend/platforms/VulkanPlatform.h>

namespace twilight {

class VulkanPlatformTwilight final : public filament::backend::VulkanPlatform {
protected:
    ExtensionSet getSwapchainInstanceExtensions() const override;
    // nativeWindow: the canvas's handle, as the page registered it (filament_viewer.ts: 1 for the demo's canvas).
    SurfaceBundle createVkSurfaceKHR(void* nativeWindow, VkInstance instance,
            uint64_t flags) const noexcept override;
};

} // namespace twilight
