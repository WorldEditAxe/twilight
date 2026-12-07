/* Presentation of rendered frames (BGRA rows from the top, see bridge.h readSurface) to native windows: X11 windows /
 * pixmaps (XShmPutImage or XPutImage) and Wayland surfaces (wl_shm buffers). Used by the GLX and EGL front ends. */
#pragma once

#include <cstdint>
#include <functional>

#ifdef WB_HAVE_GLX
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/extensions/XShm.h>
#undef min
#undef max
#endif

#ifdef WB_HAVE_WAYLAND
struct wl_display;
struct wl_surface;
struct wl_event_queue;
struct wl_shm;
struct wl_registry;
struct wl_buffer;
struct wl_callback;
#endif

namespace wgpunative
{

#ifdef WB_HAVE_GLX
// Runs fn with the X errors it causes caught (XSync before and after): returns the first error code, 0 for none.
int x11TrapErrors(Display *dpy, const std::function<void()> &fn);

// Draws frames into an X drawable of a TrueColor visual.
struct X11Presenter
{
    Display *dpy      = nullptr;
    Drawable drawable = None;
    Visual *visual    = nullptr;
    int depth         = 24;
    bool shmAllowed   = true; // windows: MIT-SHM when the server has it
    bool gone         = false; // the drawable was destroyed
    // Draws rectangle (sx, sy, sw, sh) of the w x h image at (dx, dy). False when the drawable is gone.
    bool put(const uint8_t *px, int w, int h, int sx = 0, int sy = 0, int sw = -1, int sh = -1, int dx = 0, int dy = 0);
    void release();

  private:
    GC gc = None;
    XShmSegmentInfo shm{};
    XImage *shmImage = nullptr;
    int shmW = 0, shmH = 0;
    void freeShm();
};
#endif

#ifdef WB_HAVE_WAYLAND
// Attaches frames to a Wayland surface as wl_shm buffers (on a private event queue of the application's display).
struct WaylandPresenter
{
    wl_display *display = nullptr;
    wl_surface *surface = nullptr;
    bool alpha          = false;
    // Attaches the image (dx, dy: the surface offset change of wl_egl_window_resize) and commits. interval > 0: waits
    // for the compositor's frame callback of the previous frame first.
    bool put(const uint8_t *px, int w, int h, int dx, int dy, int interval);
    void release();
    ~WaylandPresenter() { release(); }

    struct Buffer
    {
        wl_buffer *buffer = nullptr;
        uint8_t *data     = nullptr;
        size_t size       = 0;
        int width = 0, height = 0;
        bool busy = false;
    };

  private:
    wl_event_queue *queue = nullptr;
    wl_registry *registry = nullptr;
    wl_shm *shm           = nullptr;
    wl_callback *frame    = nullptr;
    Buffer buffers[3];
    bool init();
    Buffer *buffer(int w, int h);
};
#endif

} // namespace wgpunative
