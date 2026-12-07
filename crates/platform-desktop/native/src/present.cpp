/*-------------------------------------------------------------------------
 * Twilight native shim: presentation to X11 and Wayland (see present.h).
 *-------------------------------------------------------------------------*/

#include "present.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#ifdef WB_HAVE_GLX
#include <sys/ipc.h>
#include <sys/shm.h>
#endif
#ifdef WB_HAVE_WAYLAND
#include <wayland-client.h>
#include <poll.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#endif

namespace wgpunative
{

#ifdef WB_HAVE_GLX
namespace
{
std::recursive_mutex g_trapLock;
int g_trapDepth = 0;
int g_trapped   = 0;
int (*g_trapPrev)(Display *, XErrorEvent *) = nullptr;

int trapHandler(Display *, XErrorEvent *e)
{
    if (!g_trapped)
        g_trapped = e->error_code ? e->error_code : 1;
    return 0;
}
} // namespace

int x11TrapErrors(Display *dpy, const std::function<void()> &fn)
{
    // The X error handler is process-wide: one trap at a time (nested traps share it).
    std::lock_guard<std::recursive_mutex> g(g_trapLock);
    XSync(dpy, False);
    if (g_trapDepth++ == 0)
        g_trapPrev = XSetErrorHandler(trapHandler);
    const int saved = g_trapped;
    g_trapped       = 0;
    fn();
    XSync(dpy, False);
    const int r = g_trapped;
    g_trapped   = saved;
    if (--g_trapDepth == 0)
        XSetErrorHandler(g_trapPrev);
    return r;
}

void X11Presenter::freeShm()
{
    if (!shmImage)
        return;
    if (!gone)
        x11TrapErrors(dpy, [&] { XShmDetach(dpy, &shm); });
    shmImage->data = nullptr;
    XDestroyImage(shmImage);
    shmdt(shm.shmaddr);
    shmImage = nullptr;
}

void X11Presenter::release()
{
    if (!dpy)
        return;
    freeShm();
    if (gc != None && !gone)
        x11TrapErrors(dpy, [&] { XFreeGC(dpy, gc); });
    gc = None;
}

bool X11Presenter::put(const uint8_t *px, int w, int h, int sx, int sy, int sw, int sh, int dx, int dy)
{
    if (gone || !dpy || drawable == None || w <= 0 || h <= 0)
        return !gone;
    if (sw < 0)
        sw = w;
    if (sh < 0)
        sh = h;
    if (!visual)
        visual = DefaultVisual(dpy, DefaultScreen(dpy));
    static int shmAvailable = -1;
    if (shmAvailable < 0)
    {
        int major = 0, minor = 0;
        Bool pix  = False;
        shmAvailable = XShmQueryVersion(dpy, &major, &minor, &pix) && !getenv("TWILIGHT_NO_SHM") ? 1 : 0;
    }
    const int err = x11TrapErrors(dpy, [&] {
        if (gc == None)
            gc = XCreateGC(dpy, drawable, 0, nullptr);
        if (shmAllowed && shmAvailable)
        {
            if (!shmImage || shmW != w || shmH != h)
            {
                freeShm();
                XImage *img = XShmCreateImage(dpy, visual, (unsigned)depth, ZPixmap, nullptr, &shm, (unsigned)w, (unsigned)h);
                if (img && img->bits_per_pixel == 32)
                {
                    shm.shmid = shmget(IPC_PRIVATE, (size_t)img->bytes_per_line * (size_t)h, IPC_CREAT | 0600);
                    if (shm.shmid >= 0)
                    {
                        shm.shmaddr  = (char *)shmat(shm.shmid, nullptr, 0);
                        img->data    = shm.shmaddr;
                        shm.readOnly = False;
                        bool attached = shm.shmaddr != (char *)-1 && x11TrapErrors(dpy, [&] { XShmAttach(dpy, &shm); }) == 0;
                        shmctl(shm.shmid, IPC_RMID, nullptr); // freed once detached
                        if (attached)
                        {
                            shmImage = img;
                            shmW     = w;
                            shmH     = h;
                        }
                        else
                        {
                            if (shm.shmaddr != (char *)-1)
                                shmdt(shm.shmaddr);
                            img->data    = nullptr;
                            XDestroyImage(img);
                            shmAvailable = 0; // e.g. a remote display
                        }
                    }
                    else
                    {
                        img->data = nullptr;
                        XDestroyImage(img);
                    }
                }
                else if (img)
                    XDestroyImage(img);
            }
            if (shmImage)
            {
                for (int y = 0; y < h; y++)
                    memcpy(shmImage->data + (size_t)y * (size_t)shmImage->bytes_per_line, px + (size_t)y * (size_t)w * 4, (size_t)w * 4);
                XShmPutImage(dpy, drawable, gc, shmImage, sx, sy, dx, dy, (unsigned)sw, (unsigned)sh, False);
                return;
            }
        }
        XImage *img = XCreateImage(dpy, visual, (unsigned)depth, ZPixmap, 0, (char *)px, (unsigned)w, (unsigned)h, 32, w * 4);
        if (!img)
            return;
        img->byte_order = LSBFirst;
        XPutImage(dpy, drawable, gc, img, sx, sy, dx, dy, (unsigned)sw, (unsigned)sh);
        img->data = nullptr;
        XDestroyImage(img);
    });
    if (err == BadDrawable || err == BadWindow || err == BadPixmap || err == BadMatch)
        gone = err != BadMatch;
    return !gone;
}
#endif

#ifdef WB_HAVE_WAYLAND
namespace
{
void registryGlobal(void *data, wl_registry *registry, uint32_t name, const char *interface, uint32_t version)
{
    (void)version;
    wl_shm **shm = (wl_shm **)data;
    if (strcmp(interface, "wl_shm") == 0 && !*shm)
        *shm = (wl_shm *)wl_registry_bind(registry, name, &wl_shm_interface, 1);
}

void registryRemove(void *, wl_registry *, uint32_t)
{
}

const wl_registry_listener g_registryListener = {registryGlobal, registryRemove};

void bufferRelease(void *data, wl_buffer *)
{
    ((WaylandPresenter::Buffer *)data)->busy = false;
}

const wl_buffer_listener g_bufferListener = {bufferRelease};

void frameDone(void *data, wl_callback *cb, uint32_t)
{
    wl_callback_destroy(cb);
    *(wl_callback **)data = nullptr;
}

const wl_callback_listener g_frameListener = {frameDone};
} // namespace

bool WaylandPresenter::init()
{
    if (queue)
        return shm != nullptr;
    queue                = wl_display_create_queue(display);
    wl_display *wrapper  = (wl_display *)wl_proxy_create_wrapper(display);
    wl_proxy_set_queue((wl_proxy *)wrapper, queue);
    registry = wl_display_get_registry(wrapper);
    wl_proxy_wrapper_destroy(wrapper);
    wl_registry_add_listener(registry, &g_registryListener, &shm);
    wl_display_roundtrip_queue(display, queue);
    return shm != nullptr;
}

WaylandPresenter::Buffer *WaylandPresenter::buffer(int w, int h)
{
    for (int attempt = 0; attempt < 100; attempt++)
    {
        wl_display_dispatch_queue_pending(display, queue);
        for (Buffer &b : buffers)
        {
            if (b.busy)
                continue;
            if (b.buffer && (b.width != w || b.height != h))
            {
                wl_buffer_destroy(b.buffer);
                munmap(b.data, b.size);
                b = Buffer();
            }
            if (!b.buffer)
            {
                const size_t size = (size_t)w * (size_t)h * 4;
                const int fd      = memfd_create("twilight-wl", MFD_CLOEXEC);
                if (fd < 0 || ftruncate(fd, (off_t)size) != 0)
                {
                    if (fd >= 0)
                        close(fd);
                    return nullptr;
                }
                void *p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                if (p == MAP_FAILED)
                {
                    close(fd);
                    return nullptr;
                }
                wl_shm_pool *pool = wl_shm_create_pool(shm, fd, (int32_t)size);
                b.buffer = wl_shm_pool_create_buffer(pool, 0, w, h, w * 4, alpha ? WL_SHM_FORMAT_ARGB8888 : WL_SHM_FORMAT_XRGB8888);
                wl_shm_pool_destroy(pool);
                close(fd);
                wl_buffer_add_listener(b.buffer, &g_bufferListener, &b);
                b.data   = (uint8_t *)p;
                b.size   = size;
                b.width  = w;
                b.height = h;
            }
            return &b;
        }
        // All buffers are with the compositor: wait for a release.
        if (wl_display_roundtrip_queue(display, queue) < 0)
            return nullptr;
    }
    return nullptr;
}

bool WaylandPresenter::put(const uint8_t *px, int w, int h, int dx, int dy, int interval)
{
    if (!display || !surface || w <= 0 || h <= 0 || !init())
        return false;
    // Swap interval: the previous frame was shown (its frame callback fired). Bounded: a compositor does not call
    // back for hidden or unmapped surfaces.
    if (interval > 0 && frame)
    {
        timespec t0;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (;;)
        {
            wl_display_dispatch_queue_pending(display, queue);
            if (!frame)
                break;
            timespec t;
            clock_gettime(CLOCK_MONOTONIC, &t);
            const long ms = (t.tv_sec - t0.tv_sec) * 1000 + (t.tv_nsec - t0.tv_nsec) / 1000000;
            if (ms >= 100 * interval)
                break;
            while (wl_display_prepare_read_queue(display, queue) != 0)
                wl_display_dispatch_queue_pending(display, queue);
            wl_display_flush(display);
            pollfd pfd = {wl_display_get_fd(display), POLLIN, 0};
            if (poll(&pfd, 1, (int)(100 * interval - ms)) > 0)
                wl_display_read_events(display);
            else
                wl_display_cancel_read(display);
        }
        if (frame)
        {
            wl_callback_destroy(frame);
            frame = nullptr;
        }
    }
    Buffer *b = buffer(w, h);
    if (!b)
        return false;
    memcpy(b->data, px, b->size);
    if (!alpha)
        for (size_t i = 3; i < b->size; i += 4)
            b->data[i] = 0xff;
#ifdef __wasm__
    // (A shared mapping is the process's own copy of the file there, written back by msync: the compositor reads the file.)
    msync(b->data, b->size, MS_SYNC);
#endif
    b->busy = true;
    wl_surface_attach(surface, b->buffer, dx, dy);
    wl_surface_damage(surface, 0, 0, w, h);
    if (interval > 0)
    {
        wl_surface *ws = (wl_surface *)wl_proxy_create_wrapper(surface);
        wl_proxy_set_queue((wl_proxy *)ws, queue);
        frame = wl_surface_frame(ws);
        wl_proxy_wrapper_destroy(ws);
        wl_callback_add_listener(frame, &g_frameListener, &frame);
    }
    wl_surface_commit(surface);
    wl_display_flush(display);
    return true;
}

void WaylandPresenter::release()
{
    if (!display)
        return;
    for (Buffer &b : buffers)
        if (b.buffer)
        {
            wl_buffer_destroy(b.buffer);
            munmap(b.data, b.size);
            b = Buffer();
        }
    if (frame)
        wl_callback_destroy(frame);
    frame = nullptr;
    if (shm)
        wl_shm_destroy(shm);
    shm = nullptr;
    if (registry)
        wl_registry_destroy(registry);
    registry = nullptr;
    if (queue)
        wl_event_queue_destroy(queue);
    queue   = nullptr;
    display = nullptr;
}
#endif

} // namespace wgpunative
