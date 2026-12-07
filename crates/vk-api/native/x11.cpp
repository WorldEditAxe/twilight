/* The guest driver's presenter for X11 windows (libvulkan_twilight_x11.so, opened by src/present.rs when the first frame is
 * presented to an Xlib or xcb surface). Xlib windows go through the GL front ends' X11Presenter (present.cpp, shared: MIT-SHM
 * when the server has it, else XPutImage); xcb windows are drawn with xcb_put_image on the application's own connection (an
 * xcb_connection_t cannot be turned into the Display Xlib's presenter needs). Frames are B8G8R8A8 rows from the top. */
#include "present.h"

#include <xcb/xcb.h>

#include <algorithm>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

#define EXPORT extern "C" __attribute__((visibility("default")))

namespace
{
using wgpunative::X11Presenter;

std::mutex g_lock;
std::map<std::pair<const void *, uint64_t>, std::unique_ptr<X11Presenter>> g_xlib;

struct XcbWindow
{
    xcb_gcontext_t gc = 0;
    uint8_t depth     = 24;
};
std::map<std::pair<const void *, uint32_t>, XcbWindow> g_xcb;
} // namespace

// Draws the w x h frame into the Xlib window. False: the window is gone.
EXPORT int vkt_x11_put_xlib(void *display, uint64_t window, const uint8_t *bgra, int w, int h)
{
    std::lock_guard<std::mutex> g(g_lock);
    auto &p = g_xlib[{display, window}];
    if (!p)
    {
        Display *dpy = (Display *)display;
        XWindowAttributes attr;
        bool ok      = false;
        const int err = wgpunative::x11TrapErrors(dpy, [&] { ok = XGetWindowAttributes(dpy, (Window)window, &attr) != 0; });
        if (err || !ok)
        {
            g_xlib.erase({display, window});
            return 0;
        }
        p           = std::make_unique<X11Presenter>();
        p->dpy      = dpy;
        p->drawable = (Window)window;
        p->visual   = attr.visual;
        p->depth    = attr.depth;
    }
    return p->put(bgra, w, h) ? 1 : 0;
}

EXPORT void vkt_x11_forget_xlib(void *display, uint64_t window)
{
    std::lock_guard<std::mutex> g(g_lock);
    auto it = g_xlib.find({display, window});
    if (it == g_xlib.end())
        return;
    it->second->release();
    g_xlib.erase(it);
}

// Draws the w x h frame into the xcb window, in requests of whole rows as long as the server takes. False: the window is gone.
EXPORT int vkt_x11_put_xcb(void *connection, uint32_t window, const uint8_t *bgra, int w, int h)
{
    xcb_connection_t *c = (xcb_connection_t *)connection;
    std::lock_guard<std::mutex> g(g_lock);
    XcbWindow &win = g_xcb[{connection, window}];
    if (!win.gc)
    {
        xcb_generic_error_t *error = nullptr;
        xcb_get_geometry_reply_t *geometry = xcb_get_geometry_reply(c, xcb_get_geometry(c, window), &error);
        if (!geometry)
        {
            free(error);
            g_xcb.erase({connection, window});
            return 0;
        }
        win.depth = geometry->depth;
        free(geometry);
        win.gc = xcb_generate_id(c);
        xcb_create_gc(c, win.gc, window, 0, nullptr);
    }
    const size_t row  = (size_t)w * 4;
    const size_t room = (size_t)xcb_get_maximum_request_length(c) * 4 - sizeof(xcb_put_image_request_t);
    const int rows    = (int)std::max<size_t>(1, std::min<size_t>(room / row, (size_t)h));
    xcb_void_cookie_t last{};
    for (int y = 0; y < h; y += rows)
    {
        const int n = std::min(rows, h - y);
        // (The last request is checked: its reply says whether the window was there.)
        const uint8_t *data = bgra + (size_t)y * row;
        if (y + n >= h)
            last = xcb_put_image_checked(c, XCB_IMAGE_FORMAT_Z_PIXMAP, window, win.gc, (uint16_t)w, (uint16_t)n, 0, (int16_t)y, 0, win.depth,
                                         (uint32_t)(row * (size_t)n), data);
        else
            xcb_put_image(c, XCB_IMAGE_FORMAT_Z_PIXMAP, window, win.gc, (uint16_t)w, (uint16_t)n, 0, (int16_t)y, 0, win.depth,
                          (uint32_t)(row * (size_t)n), data);
    }
    xcb_generic_error_t *error = xcb_request_check(c, last);
    const bool gone = error && (error->error_code == XCB_DRAWABLE || error->error_code == XCB_WINDOW);
    free(error);
    return gone ? 0 : 1;
}

EXPORT void vkt_x11_forget_xcb(void *connection, uint32_t window)
{
    std::lock_guard<std::mutex> g(g_lock);
    auto it = g_xcb.find({connection, window});
    if (it == g_xcb.end())
        return;
    if (it->second.gc)
    {
        xcb_free_gc((xcb_connection_t *)connection, it->second.gc);
        xcb_flush((xcb_connection_t *)connection);
    }
    g_xcb.erase(it);
}
