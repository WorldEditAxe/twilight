/*
 * web_window_system.cpp -- vkmark's window system for a web page on Twilight, linked in instead of loaded.
 *
 * On the desktop vkmark finds its window systems as plugins (xcb.so, wayland.so, kms.so, ...) with dlopen. A page
 * has one window system, so this file gives WindowSystemLoader (window_system_loader.h) a body without dlopen: it
 * makes the web window system, upstream's SwapchainWindowSystem (a swapchain on the surface the native system makes)
 * over WebNativeSystem (the canvas). The one difference is in present: after vkQueuePresentKHR, which shows the image
 * in the canvas, the program waits for the browser's next animation frame (web_wait_frame, a suspending import), so the
 * benchmark's endless frame loop yields to the page once per frame.
 *
 * LGPL-2.1-or-later, as vkmark.
 */
#include "window_system_loader.h"
#include "window_system_plugin.h"
#include "swapchain_window_system.h"
#include "web_native_system.h"
#include "vulkan_image.h"
#include "options.h"
#include "log.h"

extern "C" {
#include "web.h"
}

namespace
{

class WebWindowSystem : public SwapchainWindowSystem
{
public:
    WebWindowSystem(Options const& options)
        : SwapchainWindowSystem{std::make_unique<WebNativeSystem>(), options.present_mode, options.pixel_format}
    {
    }

    void present_vulkan_image(VulkanImage const& image) override
    {
        SwapchainWindowSystem::present_vulkan_image(image);
        web_wait_frame();
    }
};

}

void vkmark_window_system_load_options(Options&)
{
}

int vkmark_window_system_probe(Options const&)
{
    return VKMARK_WINDOW_SYSTEM_PROBE_GOOD;
}

std::unique_ptr<WindowSystem> vkmark_window_system_create(Options const& options)
{
    return std::make_unique<WebWindowSystem>(options);
}

WindowSystemLoader::WindowSystemLoader(Options& options)
    : options{options},
      lib_handle{nullptr, [] (void*) {}}
{
}

WindowSystemLoader::~WindowSystemLoader() = default;

void WindowSystemLoader::load_window_system_options()
{
    vkmark_window_system_load_options(options);
}

WindowSystem& WindowSystemLoader::load_window_system()
{
    if (!window_system)
    {
        if (!options.window_system.empty() && options.window_system != "web")
            Log::warning("WindowSystemLoader: Only the web window system is built in, ignoring '%s'\n",
                         options.window_system.c_str());
        window_system = vkmark_window_system_create(options);
    }
    return *window_system;
}
