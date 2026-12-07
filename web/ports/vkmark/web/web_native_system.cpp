/*
 * web_native_system.cpp -- vkmark's native system for a web page on Twilight.
 *
 * The window is the page's canvas, at the drawing-buffer size the page gave it (web_canvas_size): vkmark renders at
 * that size whatever --size asked for. The surface is a VK_TWILIGHT_canvas_surface one (vkCreateCanvasSurfaceTWILIGHT,
 * canvas 0: the page's own), which Twilight makes from VK_EXT_headless_surface and shows in the canvas at each
 * vkQueuePresentKHR; any queue family that draws can present to it. Escape ends the run, as in the xcb window system.
 *
 * LGPL-2.1-or-later, as vkmark.
 */
#include "web_native_system.h"
#include "vulkan_state.h"
#include "log.h"

#include <stdexcept>

extern "C" {
#include "../../quake/web/include/vk_twilight.h"
#include "web.h"
}

/* USB HID usage of the Escape key, as web.h's key events carry it. */
static int const scancode_escape = 41;

VulkanWSI::Extensions WebNativeSystem::required_extensions()
{
    return {{VK_KHR_SURFACE_EXTENSION_NAME, VK_TWILIGHT_CANVAS_SURFACE_EXTENSION_NAME}, {}};
}

uint32_t WebNativeSystem::get_presentation_queue_family_index(vk::PhysicalDevice const& pd)
{
    auto const queue_families = pd.getQueueFamilyProperties();

    for (auto i = 0u; i < queue_families.size(); ++i)
    {
        if (queue_families[i].queueCount > 0 &&
            (queue_families[i].queueFlags & vk::QueueFlagBits::eGraphics))
            return i;
    }

    return invalid_queue_family_index;
}

bool WebNativeSystem::should_quit()
{
    web_event_t event;
    while (web_poll_event(&event))
    {
        if (event.type == WEB_EV_KEY && event.b && event.a == scancode_escape)
            should_quit_ = true;
    }
    return should_quit_;
}

vk::Extent2D WebNativeSystem::get_vk_extent()
{
    int width = 0, height = 0;
    web_canvas_size(&width, &height);
    return vk::Extent2D{static_cast<uint32_t>(width), static_cast<uint32_t>(height)};
}

ManagedResource<vk::SurfaceKHR> WebNativeSystem::create_vk_surface(VulkanState& vulkan)
{
    VkCanvasSurfaceCreateInfoTWILIGHT info{};
    info.sType = VK_STRUCTURE_TYPE_CANVAS_SURFACE_CREATE_INFO_TWILIGHT;
    info.canvas = 0;

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    auto const result = static_cast<vk::Result>(
        vkCreateCanvasSurfaceTWILIGHT(static_cast<VkInstance>(vulkan.instance()), &info, nullptr, &surface));
    if (result != vk::Result::eSuccess)
        throw std::runtime_error{"vkCreateCanvasSurfaceTWILIGHT failed: " + vk::to_string(result)};

    return ManagedResource<vk::SurfaceKHR>{
        vk::SurfaceKHR{surface},
        [vptr=&vulkan] (vk::SurfaceKHR& s) { vptr->instance().destroySurfaceKHR(s); }};
}
