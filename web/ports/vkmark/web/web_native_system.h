/*
 * web_native_system.h -- vkmark's native system for a web page on Twilight: the page's canvas, as a Vulkan surface of
 * VK_TWILIGHT_canvas_surface.
 *
 * LGPL-2.1-or-later, as vkmark.
 */
#pragma once

#include "native_system.h"

class WebNativeSystem : public NativeSystem
{
public:
    VulkanWSI::Extensions required_extensions() override;
    uint32_t get_presentation_queue_family_index(vk::PhysicalDevice const& pd) override;
    bool should_quit() override;
    vk::Extent2D get_vk_extent() override;
    ManagedResource<vk::SurfaceKHR> create_vk_surface(VulkanState& vulkan) override;

private:
    bool should_quit_ = false;
};
