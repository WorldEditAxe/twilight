// bridge.h on the Rust engine, in process: the window system front ends (egl.cpp, glx.cpp, glvnd.cpp) call the C ABI
// of the Rust library (rust/crates/platform-desktop, include/twilight.h) directly. This file is compiled into that
// library (platform-desktop/build.rs) instead of bridge.cpp / inproc.cpp: GL entry points are the Rust ones (current
// context per thread inside the library), so there is no wire format, no marshalling and no server.
#include "bridge.h"

#include <atomic>
#include <dlfcn.h>
#include <mutex>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>

#include "../../../rust/crates/platform-desktop/include/twilight.h"

namespace wgpunative
{

struct Connection
{
    uint32_t handle;
    ContextParams params;
};

static thread_local Connection *g_cur = nullptr;
// Set in a forked child (makeCurrentAfterFork): the engine's threads, Dawn and the GPU driver did not survive the fork,
// so the child gets context handles that do nothing (it can create, import and bind contexts, as GLX clients do after
// fork, but not draw).
static std::atomic<bool> g_afterFork{false};
static thread_local int t_inEngine     = 0;

// Lets realEGL recognize this library.
extern "C" {
WB_EXPORT int twilight_native_marker = 1;
// The persistent Dawn bootstrap worker is engine-owned; driver EGL calls made
// there must use the same forwarding path as engineCall on the calling thread.
void twilight_native_bootstrap_thread(void) { t_inEngine = 1; }
}

bool inEngine(void)
{
    return t_inEngine > 0;
}

// The system's libEGL (glvnd), loaded by path: the Vulkan driver of Dawn bootstraps through it while this library
// is the program's libEGL.so.1.
void (*realEGL(const char *name))(void)
{
    static void *h = nullptr;
    static bool tried = false;
    if (!tried)
    {
        tried = true;
        std::vector<std::string> paths;
        if (const char *e = getenv("TWILIGHT_SYSTEM_LIBEGL"))
            paths.push_back(e);
        for (const char *d : {"/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib", "/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu"})
            paths.push_back(std::string(d) + "/libEGL.so.1");
        for (const std::string &p : paths)
            if ((h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL)))
            {
                if (dlsym(h, "twilight_native_marker"))
                {
                    dlclose(h);
                    h = nullptr;
                    continue;
                }
                break;
            }
    }
    return h ? (void (*)(void))dlsym(h, name) : nullptr;
}

// Runs a call that may start the engine (Dawn bring-up: the Vulkan driver's own EGL calls must reach the system EGL).
template <typename F> static auto engineCall(F fn) -> decltype(fn())
{
    struct Depth
    {
        Depth() { t_inEngine++; }
        ~Depth() { t_inEngine--; }
    } depth;
    return fn();
}

void warmUp(void)
{
    engineCall([] { twilight_init(); });
}

const char *transportName(void)
{
    return "rust";
}

void (*lookup(const char *name))(void)
{
    return (void (*)(void))twilight_get_proc_address(name);
}

Connection *connect(const ContextParams &p)
{
    if (g_afterFork)
    {
        Connection *c = new Connection();
        c->handle     = 0;
        c->params     = p;
        return c;
    }
    twilight_ctx_params q;
    memset(&q, 0, sizeof(q));
    q.width          = p.width;
    q.height         = p.height;
    q.red            = p.red;
    q.green          = p.green;
    q.blue           = p.blue;
    q.alpha          = p.alpha;
    q.depth          = p.depth;
    q.stencil        = p.stencil;
    q.samples        = p.samples;
    q.major          = p.major;
    q.minor          = p.minor;
    q.profile        = p.profile;
    q.flags          = p.flags;
    q.api            = p.api;
    q.share          = p.share ? p.share->handle : 0;
    q.double_buffered = p.doubleBuffered;
    q.accum_bits     = p.accumBits;
    const uint32_t h = engineCall([&] { return twilight_ctx_create(&q); });
    if (!h)
    {
        if (getenv("TWILIGHT_NATIVE_VERBOSE"))
        {
            char msg[512];
            twilight_last_error(msg, sizeof(msg));
            fprintf(stderr, "twilight: cannot create a context: %s\n", msg);
        }
        return nullptr;
    }
    Connection *c = new Connection();
    c->handle     = h;
    c->params     = p;
    return c;
}

void disconnect(Connection *c)
{
    if (g_afterFork)
        return;
    if (!c)
        return;
    if (g_cur == c)
    {
        twilight_make_current(0);
        g_cur = nullptr;
    }
    twilight_ctx_destroy(c->handle);
    delete c;
}

void sync(Connection *c)
{
    if (g_afterFork)
        return;
    // One queue: the work of c is ordered before whatever another context submits next.
    if (c)
        twilight_ctx_flush(c->handle);
}

void makeCurrent(Connection *c)
{
    if (g_afterFork)
    {
        g_cur = c;
        return;
    }
    // Switching contexts: the commands of the previous one are submitted before the next one's.
    if (g_cur && g_cur != c)
        sync(g_cur);
    twilight_make_current(c ? c->handle : 0);
    g_cur = c;
}

void makeCurrentAfterFork(void)
{
    // The child has no engine threads: it must not touch the parent's contexts.
    g_cur = nullptr;
    g_afterFork = true;
}

Connection *getCurrent(void)
{
    return g_cur;
}

void setSurface(Connection *c, int width, int height)
{
    if (g_afterFork)
        return;
    if (c)
        twilight_surface_set(c->handle, width, height);
}

void bindSurfaces(Connection *c, int draw, int drawW, int drawH, int read, int readW, int readH, bool init, int drawCfg, int readCfg)
{
    if (!c || g_afterFork)
        return;
    twilight_surface_bind(c->handle, draw, drawW, drawH, read, readW, readH,
                          (init ? 1u : 0u) | ((unsigned)drawCfg & 0xfff) << 1 | ((unsigned)readCfg & 0xfff) << 13);
}

void destroySurface(Connection *c, int id)
{
    if (g_afterFork)
        return;
    if (c)
        twilight_drawable_destroy(c->handle, id);
}

int newSurfaceId(void)
{
    static std::atomic<int> next{1};
    return next++;
}

bool readSurface(Connection *c, int id, bool front, std::vector<uint8_t> &pixels, int *width, int *height)
{
    if (!c || g_afterFork)
        return false;
    uint8_t *data = nullptr;
    int w = 0, h = 0;
    if (!twilight_surface_read(c->handle, id, front ? 1 : 0, &data, &w, &h))
        return false;
    const size_t n = (size_t)w * (size_t)h * 4;
    pixels.assign(data, data + n);
    twilight_surface_free(data, n);
    *width  = w;
    *height = h;
    return true;
}

void writeSurface(Connection *c, int id, bool front, int width, int height, const uint8_t *pixels)
{
    if (g_afterFork)
        return;
    if (c)
        twilight_surface_write(c->handle, id, front ? 1 : 0, width, height, pixels);
}

int64_t eglImageOp(Connection *via, int op, Connection *source, unsigned target, unsigned name, int level)
{
    if (g_afterFork)
        return -0x3003; // EGL_BAD_ALLOC
    if (source && source != via)
        sync(source);
    return twilight_egl_image(op, source ? source->handle : (via ? via->handle : 0), target, name, level);
}

void swapBuffers(Connection *c, bool exchange)
{
    if (g_afterFork)
        return;
    if (c)
        twilight_swap(c->handle, exchange ? 1 : 0);
}

void finish(Connection *c)
{
    if (g_afterFork)
        return;
    if (c)
        twilight_ctx_finish(c->handle);
}

void flush(Connection *c)
{
    if (g_afterFork)
        return;
    if (c)
        twilight_ctx_flush(c->handle);
}

static void (*g_hooks[4])(int);

static void runHooks(int finish)
{
    for (auto h : g_hooks)
        if (h)
            h(finish);
}

void setFlushHook(void (*hook)(int finish))
{
    static std::once_flag once;
    std::call_once(once, [] { twilight_set_flush_hook(runHooks); });
    for (auto &h : g_hooks)
        if (!h || h == hook)
        {
            h = hook;
            return;
        }
}

} // namespace wgpunative
