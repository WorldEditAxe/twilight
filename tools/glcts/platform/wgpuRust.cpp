/*-------------------------------------------------------------------------
 * twilight glcts backend for the Rust engine (see wgpuRust.hpp).
 *-------------------------------------------------------------------------*/

#include "wgpuRust.hpp"

#include "tcuDefs.hpp"

#include <dlfcn.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace wgpurust
{

namespace
{

// Keys of twilight_context_create_attribs and flag bits (include/twilight.h).
enum
{
    ATTR_NONE         = 0,
    ATTR_WIDTH        = 1,
    ATTR_HEIGHT       = 2,
    ATTR_PROFILE      = 3,
    ATTR_MAJOR        = 4,
    ATTR_MINOR        = 5,
    ATTR_FLAGS        = 6,
    ATTR_SHARE        = 7,
    ATTR_ALPHA        = 8,
    ATTR_DEPTH        = 9,
    ATTR_STENCIL      = 10,
    ATTR_SAMPLES      = 11,
    ATTR_LOSE_CONTEXT = 16,
    ATTR_ROBUST       = 17,
    ATTR_NO_ERROR     = 18,
    PROFILE_CORE      = 0,
    PROFILE_ES        = 2,
    FLAG_DEBUG        = 1,
    FLAG_FORWARD      = 2
};

struct Api
{
    void *handle;
    int (*init)(void);
    int (*lastError)(char *, int);
    uint32_t (*createAttribs)(const int32_t *);
    int (*destroy)(uint32_t);
    int (*makeCurrent)(uint32_t);
    void *(*getProcAddress)(const char *);
};

Api g_api = {};

std::string lastError(void)
{
    char buf[512] = {0};
    if (g_api.lastError)
        g_api.lastError(buf, sizeof buf);
    return buf;
}

template <typename F>
void resolve(F &fn, const char *name, const char *path)
{
    fn = reinterpret_cast<F>(dlsym(g_api.handle, name));
    if (!fn)
        throw tcu::ResourceError(std::string("twilight: ") + path + " does not export " + name);
}

const Api &api(void)
{
    if (g_api.handle)
        return g_api;
    const char *path = std::getenv("TWILIGHT_RUST_LIBGL");
    if (!path || !*path)
        throw tcu::ResourceError("TWILIGHT_GLCTS_ENGINE=rust needs TWILIGHT_RUST_LIBGL (full path of libGL.so.1)");
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h)
        throw tcu::ResourceError(std::string("twilight: dlopen ") + path + ": " + dlerror());
    g_api.handle = h;
    resolve(g_api.init, "twilight_init", path);
    resolve(g_api.lastError, "twilight_last_error", path);
    resolve(g_api.createAttribs, "twilight_context_create_attribs", path);
    resolve(g_api.destroy, "twilight_context_destroy", path);
    resolve(g_api.makeCurrent, "twilight_make_current", path);
    resolve(g_api.getProcAddress, "twilight_get_proc_address", path);
    return g_api;
}

} // namespace

struct Context
{
    uint32_t handle;
};

bool selected(void)
{
    const char *e = std::getenv("TWILIGHT_GLCTS_ENGINE");
    return e && std::strcmp(e, "rust") == 0;
}

Context *create(const ContextParams &p, const Context *shareWith)
{
    const Api &a = api();
    if (!a.init())
        throw tcu::ResourceError("twilight: engine initialization failed: " + lastError());

    int32_t attribs[40];
    int n = 0;
    auto put = [&](int key, int value) {
        attribs[n++] = key;
        attribs[n++] = value;
    };
    put(ATTR_WIDTH, p.width);
    put(ATTR_HEIGHT, p.height);
    put(ATTR_PROFILE, p.es ? PROFILE_ES : PROFILE_CORE);
    put(ATTR_MAJOR, p.major);
    put(ATTR_MINOR, p.minor);
    put(ATTR_FLAGS, (p.debug ? FLAG_DEBUG : 0) | (p.forwardCompatible ? FLAG_FORWARD : 0));
    if (shareWith)
        put(ATTR_SHARE, (int)shareWith->handle);
    put(ATTR_ALPHA, p.alpha);
    put(ATTR_DEPTH, p.depth);
    put(ATTR_STENCIL, p.stencil);
    put(ATTR_SAMPLES, p.samples);
    put(ATTR_LOSE_CONTEXT, p.loseContextOnReset);
    put(ATTR_ROBUST, p.robust);
    put(ATTR_NO_ERROR, p.noError);
    attribs[n++] = ATTR_NONE;

    const uint32_t h = a.createAttribs(attribs);
    if (!h)
    {
        // The engine's "... not supported yet" refusals are a configuration the engine cannot provide (the test is
        // reported NotSupported); everything else is a failure.
        const std::string err = lastError();
        if (err.find("not supported") != std::string::npos)
            throw tcu::NotSupportedError(err);
        throw tcu::ResourceError("twilight: context creation failed: " + err);
    }
    Context *ctx = new Context();
    ctx->handle  = h;
    return ctx;
}

void destroy(Context *ctx)
{
    if (!ctx)
        return;
    g_api.makeCurrent(0);
    g_api.destroy(ctx->handle);
    delete ctx;
}

void makeCurrent(Context *ctx)
{
    if (!g_api.makeCurrent(ctx ? ctx->handle : 0))
        throw tcu::ResourceError("twilight: make current failed: " + lastError());
}

glw::GenericFuncType Loader::get(const char *name) const
{
    void *p = g_api.getProcAddress ? g_api.getProcAddress(name) : nullptr;
    if (!p && g_api.handle)
        p = dlsym(g_api.handle, name);
    return reinterpret_cast<glw::GenericFuncType>(p);
}

} // namespace wgpurust
