/* The guest driver's presenter for Wayland surfaces (libvulkan_twilight_wayland.so, opened by src/present.rs when the first
 * frame is presented to a Wayland surface): the GL front ends' WaylandPresenter (present.cpp, shared) attaches each frame as a
 * wl_shm buffer on a private event queue of the application's display. The role of the surface (an xdg_toplevel ...) is the
 * application's. Frames are B8G8R8A8 rows from the top. */
#include "present.h"

#include <map>
#include <memory>
#include <mutex>
#include <utility>

#define EXPORT extern "C" __attribute__((visibility("default")))

namespace
{
using wgpunative::WaylandPresenter;

std::mutex g_lock;
std::map<std::pair<const void *, const void *>, std::unique_ptr<WaylandPresenter>> g_surfaces;
} // namespace

// Attaches the w x h frame and commits; alpha: the compositor blends the frame's alpha, interval > 0: waits for the previous
// frame to be shown first (at most 100 ms each). False: the frame could not be given to the compositor.
EXPORT int vkt_wl_put(void *display, void *surface, const uint8_t *bgra, int w, int h, int alpha, int interval)
{
    std::lock_guard<std::mutex> g(g_lock);
    auto &p = g_surfaces[{display, surface}];
    if (!p)
    {
        p          = std::make_unique<WaylandPresenter>();
        p->display = (wl_display *)display;
        p->surface = (wl_surface *)surface;
    }
    p->alpha = alpha != 0;
    return p->put(bgra, w, h, 0, 0, interval) ? 1 : 0;
}

EXPORT void vkt_wl_forget(void *display, void *surface)
{
    std::lock_guard<std::mutex> g(g_lock);
    g_surfaces.erase({display, surface});
}
