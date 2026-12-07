/*
 * Filament's Vulkan platform for Twilight (see VulkanPlatformTwilight.h).
 *
 * Licensed under the Apache License, Version 2.0, as Filament.
 */
#include "VulkanPlatformTwilight.h"

#include <utils/Log.h>

#include <tuple>

// VK_TWILIGHT_canvas_surface. In JavaScript, VkCanvasSurfaceCreateInfoTWILIGHT.canvas is the canvas element; a C
// program cannot hold one, so here it is a handle the page maps to its canvas (the import's JavaScript side,
// filament.ts, reads the struct and passes the element to vkCreateCanvasSurfaceTWILIGHT).
#define VK_TWILIGHT_CANVAS_SURFACE_EXTENSION_NAME "VK_TWILIGHT_canvas_surface"
#define VK_STRUCTURE_TYPE_CANVAS_SURFACE_CREATE_INFO_TWILIGHT ((VkStructureType) 1000999000)

typedef struct VkCanvasSurfaceCreateInfoTWILIGHT {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    uint32_t canvas;
} VkCanvasSurfaceCreateInfoTWILIGHT;

extern "C" VkResult vkCreateCanvasSurfaceTWILIGHT(VkInstance instance,
        const VkCanvasSurfaceCreateInfoTWILIGHT* pCreateInfo, const VkAllocationCallbacks* pAllocator,
        VkSurfaceKHR* pSurface);

namespace twilight {

using namespace filament::backend;

VulkanPlatform::ExtensionSet VulkanPlatformTwilight::getSwapchainInstanceExtensions() const {
    return { VK_TWILIGHT_CANVAS_SURFACE_EXTENSION_NAME };
}

VulkanPlatform::SurfaceBundle VulkanPlatformTwilight::createVkSurfaceKHR(void* nativeWindow,
        VkInstance instance, uint64_t) const noexcept {
    VkCanvasSurfaceCreateInfoTWILIGHT const info = {
        .sType = VK_STRUCTURE_TYPE_CANVAS_SURFACE_CREATE_INFO_TWILIGHT,
        .pNext = nullptr,
        .flags = 0,
        .canvas = (uint32_t) (uintptr_t) nativeWindow,
    };
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkResult const result = vkCreateCanvasSurfaceTWILIGHT(instance, &info, nullptr, &surface);
    if (result != VK_SUCCESS) {
        utils::slog.e << "vkCreateCanvasSurfaceTWILIGHT error=" << (int) result << utils::io::endl;
    }
    // The extent comes from the surface's capabilities (the canvas's size): none given here.
    return std::make_tuple(surface, VkExtent2D{ 0, 0 });
}

} // namespace twilight
