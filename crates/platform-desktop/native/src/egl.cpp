/*-------------------------------------------------------------------------
 * Twilight native shim: EGL 1.5 front end.
 *
 * One display (EGL_DEFAULT_DISPLAY, EGL_PLATFORM_SURFACELESS_MESA and
 * EGL_PLATFORM_DEVICE_EXT all return it), pbuffer surfaces and surfaceless
 * contexts. Every EGL context is one connection to a Twilight server (one GL46
 * instance), created when the context is first made current; the default
 * framebuffer of that GL46 follows the size of the bound draw surface.
 * Window and pixmap surfaces are not supported (no presentation).
 *-------------------------------------------------------------------------*/

#include "bridge.h"
#include "present.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <mutex>
#include <set>
#include <vector>

#include <time.h>
#ifdef WB_HAVE_WAYLAND
#include <wayland-client.h>
// The driver side of libwayland-egl's window (wayland-egl-backend.h, WL_EGL_WINDOW_VERSION 3), declared here so that
// only the client headers are needed.
struct wl_egl_window
{
    const intptr_t version;
    int width, height, dx, dy;
    int attached_width, attached_height;
    void *driver_private;
    void (*resize_callback)(struct wl_egl_window *, void *);
    void (*destroy_window_callback)(void *);
    struct wl_surface *surface;
};
#endif

typedef int32_t EGLint;
typedef unsigned int EGLBoolean;
typedef unsigned int EGLenum;
typedef intptr_t EGLAttrib;
typedef intptr_t EGLAttribKHR;
typedef void *EGLDisplay;
typedef void *EGLConfig;
typedef void *EGLContext;
typedef void *EGLSurface;
typedef void *EGLSync;
typedef void *EGLSyncKHR;
typedef void *EGLImage;
typedef void *EGLClientBuffer;
typedef void *EGLDeviceEXT;
typedef intptr_t EGLNativeDisplayType;
typedef uintptr_t EGLNativeWindowType;
typedef uintptr_t EGLNativePixmapType;
typedef uint64_t EGLTime;
typedef void (*EGLproc)(void);

#define EGL_FALSE 0
#define EGL_TRUE 1
#define EGL_DONT_CARE ((EGLint)-1)
#define EGL_UNKNOWN ((EGLint)-1)
#define EGL_SUCCESS 0x3000
#define EGL_NOT_INITIALIZED 0x3001
#define EGL_BAD_ACCESS 0x3002
#define EGL_BAD_ALLOC 0x3003
#define EGL_BAD_ATTRIBUTE 0x3004
#define EGL_BAD_CONFIG 0x3005
#define EGL_BAD_CONTEXT 0x3006
#define EGL_BAD_CURRENT_SURFACE 0x3007
#define EGL_BAD_DISPLAY 0x3008
#define EGL_BAD_MATCH 0x3009
#define EGL_BAD_NATIVE_PIXMAP 0x300A
#define EGL_BAD_NATIVE_WINDOW 0x300B
#define EGL_BAD_PARAMETER 0x300C
#define EGL_BAD_SURFACE 0x300D
#define EGL_BUFFER_SIZE 0x3020
#define EGL_ALPHA_SIZE 0x3021
#define EGL_BLUE_SIZE 0x3022
#define EGL_GREEN_SIZE 0x3023
#define EGL_RED_SIZE 0x3024
#define EGL_DEPTH_SIZE 0x3025
#define EGL_STENCIL_SIZE 0x3026
#define EGL_CONFIG_CAVEAT 0x3027
#define EGL_CONFIG_ID 0x3028
#define EGL_LEVEL 0x3029
#define EGL_MAX_PBUFFER_HEIGHT 0x302A
#define EGL_MAX_PBUFFER_PIXELS 0x302B
#define EGL_MAX_PBUFFER_WIDTH 0x302C
#define EGL_NATIVE_RENDERABLE 0x302D
#define EGL_NATIVE_VISUAL_ID 0x302E
#define EGL_NATIVE_VISUAL_TYPE 0x302F
#define EGL_SAMPLES 0x3031
#define EGL_SAMPLE_BUFFERS 0x3032
#define EGL_SURFACE_TYPE 0x3033
#define EGL_TRANSPARENT_TYPE 0x3034
#define EGL_TRANSPARENT_BLUE_VALUE 0x3035
#define EGL_TRANSPARENT_GREEN_VALUE 0x3036
#define EGL_TRANSPARENT_RED_VALUE 0x3037
#define EGL_NONE 0x3038
#define EGL_BIND_TO_TEXTURE_RGB 0x3039
#define EGL_BIND_TO_TEXTURE_RGBA 0x303A
#define EGL_MIN_SWAP_INTERVAL 0x303B
#define EGL_MAX_SWAP_INTERVAL 0x303C
#define EGL_LUMINANCE_SIZE 0x303D
#define EGL_ALPHA_MASK_SIZE 0x303E
#define EGL_COLOR_BUFFER_TYPE 0x303F
#define EGL_RENDERABLE_TYPE 0x3040
#define EGL_MATCH_NATIVE_PIXMAP 0x3041
#define EGL_CONFORMANT 0x3042
#define EGL_SLOW_CONFIG 0x3050
#define EGL_NON_CONFORMANT_CONFIG 0x3051
#define EGL_VENDOR 0x3053
#define EGL_VERSION 0x3054
#define EGL_EXTENSIONS 0x3055
#define EGL_HEIGHT 0x3056
#define EGL_WIDTH 0x3057
#define EGL_LARGEST_PBUFFER 0x3058
#define EGL_DRAW 0x3059
#define EGL_READ 0x305A
#define EGL_NO_TEXTURE 0x305C
#define EGL_TEXTURE_FORMAT 0x3080
#define EGL_TEXTURE_TARGET 0x3081
#define EGL_MIPMAP_TEXTURE 0x3082
#define EGL_MIPMAP_LEVEL 0x3083
#define EGL_BACK_BUFFER 0x3084
#define EGL_RENDER_BUFFER 0x3086
#define EGL_GL_COLORSPACE 0x309D
#define EGL_GL_COLORSPACE_SRGB 0x3089
#define EGL_GL_COLORSPACE_LINEAR 0x308A
#define EGL_GL_COLORSPACE_DISPLAY_P3 0x3363

// EGL_KHR_gl_colorspace and the EXT colorspaces (display P3 with or without its transfer function, scRGB, BT.2020):
// display P3 encodes like sRGB; the others store their values as rendered (no transfer function is applied).
static bool validColorspace(EGLint v)
{
    switch (v)
    {
    case EGL_GL_COLORSPACE_LINEAR:
    case EGL_GL_COLORSPACE_SRGB:
    case EGL_GL_COLORSPACE_DISPLAY_P3:
    case 0x3490: // DISPLAY_P3_PASSTHROUGH
    case 0x3350: // SCRGB_LINEAR
    case 0x3351: // SCRGB
    case 0x333F: // BT2020_LINEAR
    case 0x3340: // BT2020_PQ
    case 0x3540: // BT2020_HLG
        return true;
    default: return false;
    }
}
#define EGL_CLIENT_APIS 0x308D
#define EGL_RGB_BUFFER 0x308E
#define EGL_HORIZONTAL_RESOLUTION 0x3090
#define EGL_VERTICAL_RESOLUTION 0x3091
#define EGL_PIXEL_ASPECT_RATIO 0x3092
#define EGL_SWAP_BEHAVIOR 0x3093
#define EGL_BUFFER_PRESERVED 0x3094
#define EGL_BUFFER_DESTROYED 0x3095
#define EGL_CONTEXT_CLIENT_TYPE 0x3097
#define EGL_CONTEXT_CLIENT_VERSION 0x3098
#define EGL_CONTEXT_MAJOR_VERSION 0x3098
#define EGL_MULTISAMPLE_RESOLVE 0x3099
#define EGL_MULTISAMPLE_RESOLVE_DEFAULT 0x309A
#define EGL_OPENGL_ES_API 0x30A0
#define EGL_OPENVG_API 0x30A1
#define EGL_OPENGL_API 0x30A2
#define EGL_CONTEXT_MINOR_VERSION 0x30FB
#define EGL_CONTEXT_FLAGS_KHR 0x30FC
#define EGL_CONTEXT_OPENGL_PROFILE_MASK 0x30FD
#define EGL_CONTEXT_OPENGL_ROBUST_ACCESS_EXT 0x30BF
#define EGL_CONTEXT_OPENGL_RESET_NOTIFICATION_STRATEGY_EXT 0x3138
#define EGL_CONTEXT_OPENGL_DEBUG 0x31B0
#define EGL_CONTEXT_OPENGL_FORWARD_COMPATIBLE 0x31B1
#define EGL_CONTEXT_OPENGL_ROBUST_ACCESS 0x31B2
#define EGL_CONTEXT_OPENGL_NO_ERROR_KHR 0x31B3
#define EGL_CONTEXT_OPENGL_RESET_NOTIFICATION_STRATEGY 0x31BD
#define EGL_NO_RESET_NOTIFICATION 0x31BE
#define EGL_LOSE_CONTEXT_ON_RESET 0x31BF
#define EGL_CONTEXT_PRIORITY_LEVEL_IMG 0x3100
#define EGL_CONTEXT_RELEASE_BEHAVIOR_KHR 0x2097
#define EGL_CONTEXT_RELEASE_BEHAVIOR_NONE_KHR 0
#define EGL_CONTEXT_RELEASE_BEHAVIOR_FLUSH_KHR 0x2098
#define EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT 0x1
#define EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT 0x2
#define EGL_CONTEXT_OPENGL_DEBUG_BIT_KHR 0x1
#define EGL_CONTEXT_OPENGL_FORWARD_COMPATIBLE_BIT_KHR 0x2
#define EGL_CONTEXT_OPENGL_ROBUST_ACCESS_BIT_KHR 0x4
#define EGL_PBUFFER_BIT 0x0001
#define EGL_PIXMAP_BIT 0x0002
#define EGL_WINDOW_BIT 0x0004
#define EGL_MULTISAMPLE_RESOLVE_BOX_BIT 0x0200
#define EGL_SWAP_BEHAVIOR_PRESERVED_BIT 0x0400
#define EGL_MUTABLE_RENDER_BUFFER_BIT_KHR 0x1000
#define EGL_OPENGL_ES_BIT 0x0001
#define EGL_OPENGL_ES2_BIT 0x0004
#define EGL_OPENGL_BIT 0x0008
#define EGL_OPENGL_ES3_BIT 0x0040
#define EGL_PLATFORM_DEVICE_EXT 0x313F
#define EGL_PLATFORM_SURFACELESS_MESA 0x31DD
#define EGL_PLATFORM_X11_KHR 0x31D5
#define EGL_PLATFORM_X11_SCREEN_KHR 0x31D6
#define EGL_PLATFORM_WAYLAND_KHR 0x31D8
#define EGL_SINGLE_BUFFER 0x3085
#define EGL_DEVICE_EXT 0x322C
#define EGL_SYNC_PRIOR_COMMANDS_COMPLETE 0x30F0
#define EGL_SYNC_STATUS 0x30F1
#define EGL_SIGNALED 0x30F2
#define EGL_TIMEOUT_EXPIRED 0x30F5
#define EGL_CONDITION_SATISFIED 0x30F6
#define EGL_SYNC_TYPE 0x30F7
#define EGL_SYNC_CONDITION 0x30F8
#define EGL_SYNC_FENCE 0x30F9
#define EGL_SYNC_REUSABLE_KHR 0x30FA
#define EGL_UNSIGNALED 0x30F3
#define EGL_SYNC_FLUSH_COMMANDS_BIT 0x0001
#define EGL_FOREVER 0xFFFFFFFFFFFFFFFFull
#define EGL_BUFFER_AGE_EXT 0x313D
#define EGL_COLOR_COMPONENT_TYPE_EXT 0x3339
#define EGL_COLOR_COMPONENT_TYPE_FIXED_EXT 0x333A
#define EGL_COLOR_COMPONENT_TYPE_FLOAT_EXT 0x333B
#define EGL_LUMINANCE_BUFFER 0x308F
// HDR metadata attributes: SMPTE 2086 (0x3341 - 0x334A) and CTA 861.3 (0x3360, 0x3361), slots of Surface::hdr.
static int hdrSlot(EGLint a)
{
    if (a >= 0x3341 && a <= 0x334A)
        return a - 0x3341;
    if (a == 0x3360 || a == 0x3361)
        return 10 + (a - 0x3360);
    return -1;
}
#define EGL_TRANSPARENT_RGB 0x3052

#define EGLAPI extern "C" WB_EXPORT

typedef void *EGLObjectKHR;
typedef void *EGLLabelKHR;

// In-process mode: Dawn's Vulkan driver may use EGL itself (NVIDIA's ICD bootstraps through libEGL) and finds these
// entry points (the program loaded this library as libEGL.so.1). Calls made while the engine runs on this thread go
// to the system's libEGL.so.1 (realEGL in bridge.cpp).
#ifdef WB_GLVND
// As a libglvnd vendor, the system libEGL is the dispatcher calling this library: driver calls made inside the
// engine are answered here without touching Twilight state (glvnd sends them to every vendor, e.g. eglReleaseThread).
#define EGL_FORWARD(name, ...)                                                                                          \
    do                                                                                                                  \
    {                                                                                                                   \
        if (inEngine())                                                                                                 \
            return (decltype(name(__VA_ARGS__)))0;                                                                      \
    } while (0)
#define EGL_FORWARD0(name)                                                                                              \
    do                                                                                                                  \
    {                                                                                                                   \
        if (inEngine())                                                                                                 \
            return (decltype(name()))(intptr_t)(strcmp(#name, "eglGetError") == 0 ? 0x3000 : 0);                       \
    } while (0)
#else
#define EGL_FORWARD(name, ...)                                                                                          \
    do                                                                                                                  \
    {                                                                                                                   \
        if (inEngine())                                                                                                 \
            if (auto f = (decltype(&name))realEGL(#name))                                                               \
                return f(__VA_ARGS__);                                                                                  \
    } while (0)
#define EGL_FORWARD0(name)                                                                                              \
    do                                                                                                                  \
    {                                                                                                                   \
        if (inEngine())                                                                                                 \
            if (auto f = (decltype(&name))realEGL(#name))                                                               \
                return f();                                                                                             \
    } while (0)
#endif

using namespace wgpunative;

namespace
{

struct Config
{
    EGLint id, red, green, blue, alpha, depth, stencil, samples;
    bool fp; // EGL_COLOR_COMPONENT_TYPE_FLOAT_EXT (half float color buffers)
};

struct DisplayState
{
    bool initialized;
    // The native display of the X11 / Wayland platform (one at a time; nullptr: surfaceless / device).
    EGLenum platform;
    void *native;
};

struct Surface
{
    const Config *config;
    EGLint width, height;
    EGLint largest;
    EGLint swapBehavior;
    EGLint colorspace;
    bool destroyed;
    int bound; // contexts this surface is current to
    // Window surfaces: a drawable shared by the contexts bound to it (bridge.h bindSurfaces), presented at swaps.
    bool window       = false;
    bool pixmap       = false; // an X11 pixmap (single-buffered: presented when flushed)
    // A pbuffer: a drawable shared by the contexts bound to it, with a back buffer (EGL_RENDER_BUFFER EGL_BACK_BUFFER) and
    // a front buffer like the per-context buffers it replaced: GL_FRONT / GL_BACK stay distinct (Piglit's surfaceless
    // windows are pbuffers: drawbuffer-modes, swapbuffers-behavior, fbo-sys-blit, ...).
    bool pbuffer      = false;
    bool pixmapLoaded = false;
    int surfaceId     = 0;
    int boundW = -1, boundH = -1; // size the window drawable was last bound with (a query may see a resize first)
    int64_t swaps = 0;          // eglSwapBuffers calls (EGL_EXT_buffer_age: age 1 after the first, copy swaps keep the back buffer)
    bool ageQueried = false;    // EGL_BUFFER_AGE_EXT queried in this frame (EGL_KHR_partial_update)
    bool damageSet = false;     // eglSetDamageRegionKHR called in this frame
    EGLenum platform  = 0;
    unsigned long xid = 0; // X11 window
    void *wlwin       = nullptr; // struct wl_egl_window
    bool singleBuffer = false;
    int swapInterval  = 1;
    int64_t lastSwapNs = 0;
    Connection *lastConn = nullptr;
    // EGL_EXT_surface_SMPTE2086_metadata / EGL_EXT_surface_CTA861_3_metadata values (EGL_DONT_CARE until set).
    EGLint hdr[12] = {EGL_DONT_CARE, EGL_DONT_CARE, EGL_DONT_CARE, EGL_DONT_CARE, EGL_DONT_CARE, EGL_DONT_CARE,
                      EGL_DONT_CARE, EGL_DONT_CARE, EGL_DONT_CARE, EGL_DONT_CARE, EGL_DONT_CARE, EGL_DONT_CARE};
#ifdef WB_HAVE_GLX
    X11Presenter *x11 = nullptr;
#endif
#ifdef WB_HAVE_WAYLAND
    WaylandPresenter *wl = nullptr;
#endif
};

struct Context
{
    const Config *config;
    ContextParams params;
    EGLenum api;
    Connection *conn;
    bool connectFailed;
    bool destroyed;
    bool current;
    Surface *draw, *read;
    int surfW, surfH; // size of the default framebuffer the server has
    Context *share = nullptr; // the context whose objects this one shares (EGL share_context)
    int group      = 0;       // the share group: contexts created with a share context of the group belong to it
    bool onWindow = false;  // bound to a window surface (a shared drawable) last
    bool everBound = false; // made current to a surface before (viewport initialization)
    int esMajor    = 0;     // OpenGL ES: the requested major version (EGL_CONTEXT_CLIENT_VERSION)
};

struct Sync
{
    EGLenum type;
    EGLint status;
};
// Waits on reusable syncs (EGL_KHR_reusable_sync): signaled by eglSignalSyncKHR.
std::condition_variable g_syncCv;

struct ThreadState
{
    EGLint error  = EGL_SUCCESS;
    EGLenum api   = EGL_OPENGL_ES_API;
    Context *ctx  = nullptr;
    Surface *draw = nullptr, *read = nullptr;
    EGLDisplay dpy = nullptr;
};

std::mutex g_lock;
DisplayState g_display = {false, 0, nullptr};
int g_device      = 0; // the one EGLDeviceEXT
std::set<Context *> g_contexts;
std::set<Surface *> g_surfaces;
std::set<Sync *> g_syncs;
// EGLImage handles (server image handles).
std::set<intptr_t> g_images;
int g_nextContextGroup = 0;
std::vector<Config> g_configs;
thread_local ThreadState t_state;

const char *const CLIENT_EXTENSIONS = "EGL_EXT_client_extensions EGL_EXT_platform_base EGL_MESA_platform_surfaceless "
                                      "EGL_EXT_platform_device EGL_EXT_device_base EGL_EXT_device_enumeration "
                                      "EGL_EXT_device_query EGL_KHR_client_get_all_proc_addresses EGL_KHR_debug"
#ifdef WB_HAVE_GLX
                                      " EGL_KHR_platform_x11 EGL_EXT_platform_x11"
#endif
#ifdef WB_HAVE_WAYLAND
                                      " EGL_KHR_platform_wayland EGL_EXT_platform_wayland"
#endif
                                      ;
const char *const DISPLAY_EXTENSIONS = "EGL_KHR_create_context EGL_KHR_create_context_no_error EGL_KHR_surfaceless_context "
                                       "EGL_KHR_no_config_context EGL_KHR_get_all_proc_addresses EGL_EXT_create_context_robustness EGL_KHR_context_flush_control "
                                       "EGL_KHR_gl_colorspace EGL_KHR_fence_sync EGL_KHR_reusable_sync EGL_KHR_wait_sync "
                                       "EGL_EXT_buffer_age EGL_KHR_swap_buffers_with_damage EGL_EXT_swap_buffers_with_damage "
                                       "EGL_KHR_partial_update EGL_EXT_pixel_format_float "
                                       "EGL_KHR_image EGL_KHR_image_base EGL_KHR_gl_texture_2D_image EGL_KHR_gl_texture_cubemap_image "
                                       "EGL_KHR_gl_renderbuffer_image EGL_EXT_surface_SMPTE2086_metadata EGL_EXT_surface_CTA861_3_metadata "
                                       "EGL_KHR_mutable_render_buffer EGL_EXT_gl_colorspace_display_p3 EGL_EXT_gl_colorspace_display_p3_passthrough "
                                       "EGL_EXT_gl_colorspace_scrgb EGL_EXT_gl_colorspace_scrgb_linear EGL_EXT_gl_colorspace_bt2020_linear "
                                       "EGL_EXT_gl_colorspace_bt2020_pq EGL_EXT_gl_colorspace_bt2020_hlg";

void initConfigs(void)
{
    if (!g_configs.empty())
        return;
    EGLint id = 1;
    const int ds[4][2] = {{0, 0}, {24, 0}, {24, 8}, {0, 8}};
    // RGBA8 / RGB8; multisampled configs: 4 (native) and the emulated 2, 8, 16 and 32 sample counts.
    for (int samples : {0, 4, 2, 8, 16, 32})
        for (int alpha : {8, 0})
            for (auto &d : ds)
                g_configs.push_back(Config{id++, 8, 8, 8, alpha, d[0], d[1], samples, false});
    // RGB565 / RGBA4444 / RGBA5551 (stored with 8-bit components), RGB10_A2 and RGBA16F (EGL_EXT_pixel_format_float).
    const int colors[5][4] = {{5, 6, 5, 0}, {4, 4, 4, 4}, {5, 5, 5, 1}, {10, 10, 10, 2}, {16, 16, 16, 16}};
    for (int samples : {0, 4})
        for (auto &k : colors)
            for (auto &d : ds)
                g_configs.push_back(Config{id++, k[0], k[1], k[2], k[3], d[0], d[1], samples, k[0] == 16});
}

EGLBoolean fail(EGLint e)
{
    t_state.error = e;
    return EGL_FALSE;
}

template <typename T> T failv(EGLint e, T v)
{
    t_state.error = e;
    return v;
}

EGLBoolean ok(void)
{
    t_state.error = EGL_SUCCESS;
    return EGL_TRUE;
}

bool validDisplay(EGLDisplay dpy, bool needInit = true)
{
    if (dpy != (EGLDisplay)&g_display)
    {
        t_state.error = EGL_BAD_DISPLAY;
        return false;
    }
    if (needInit && !g_display.initialized)
    {
        t_state.error = EGL_NOT_INITIALIZED;
        return false;
    }
    return true;
}

const Config *findConfig(EGLConfig c)
{
    for (const Config &k : g_configs)
        if ((EGLConfig)&k == c)
            return &k;
    return nullptr;
}

// Window surfaces exist on the X11 and Wayland platforms (when the library is built with them).
bool windowsSupported(void)
{
#ifdef WB_HAVE_GLX
    if (g_display.platform == EGL_PLATFORM_X11_KHR)
        return true;
#endif
#ifdef WB_HAVE_WAYLAND
    if (g_display.platform == EGL_PLATFORM_WAYLAND_KHR)
        return true;
#endif
    return false;
}

EGLint nativeVisualId(void)
{
#ifdef WB_HAVE_GLX
    if (g_display.platform == EGL_PLATFORM_X11_KHR && g_display.native)
    {
        ::Display *x = (::Display *)g_display.native;
        return (EGLint)XVisualIDFromVisual(DefaultVisual(x, DefaultScreen(x)));
    }
#endif
    return 0;
}

// The current size of a window surface's native window (false: the window is gone).
bool windowSize(Surface *s, int *w, int *h)
{
#ifdef WB_HAVE_GLX
    if (s->platform == EGL_PLATFORM_X11_KHR)
    {
        ::Display *x = (::Display *)g_display.native;
        ::Window root;
        int px, py;
        unsigned int uw = 0, uh = 0, bw, depth;
        Status st = 0;
        if (x11TrapErrors(x, [&] { st = XGetGeometry(x, (Drawable)s->xid, &root, &px, &py, &uw, &uh, &bw, &depth); }) || !st)
            return false;
        *w = (int)uw;
        *h = (int)uh;
        return true;
    }
#endif
#ifdef WB_HAVE_WAYLAND
    if (s->platform == EGL_PLATFORM_WAYLAND_KHR && s->wlwin)
    {
        wl_egl_window *ww = (wl_egl_window *)s->wlwin;
        *w = ww->width;
        *h = ww->height;
        return true;
    }
#endif
    (void)s;
    (void)w;
    (void)h;
    return false;
}

bool mutableRenderBuffer(const Config *c)
{
    return c->samples == 0 && !c->fp;
}

bool configAttrib(const Config *c, EGLint attr, EGLint *v)
{
    switch (attr)
    {
    case EGL_BUFFER_SIZE: *v = c->red + c->green + c->blue + c->alpha; return true;
    case EGL_RED_SIZE: *v = c->red; return true;
    case EGL_GREEN_SIZE: *v = c->green; return true;
    case EGL_BLUE_SIZE: *v = c->blue; return true;
    case EGL_ALPHA_SIZE: *v = c->alpha; return true;
    case EGL_DEPTH_SIZE: *v = c->depth; return true;
    case EGL_STENCIL_SIZE: *v = c->stencil; return true;
    case EGL_SAMPLES: *v = c->samples; return true;
    case EGL_SAMPLE_BUFFERS: *v = c->samples ? 1 : 0; return true;
    case EGL_CONFIG_ID: *v = c->id; return true;
    case EGL_CONFIG_CAVEAT: *v = EGL_NONE; return true;
    case EGL_LEVEL: *v = 0; return true;
    case EGL_MAX_PBUFFER_WIDTH:
    case EGL_MAX_PBUFFER_HEIGHT: *v = 8192; return true;
    case EGL_MAX_PBUFFER_PIXELS: *v = 8192 * 8192; return true;
    case EGL_NATIVE_RENDERABLE: *v = EGL_FALSE; return true;
    case EGL_NATIVE_VISUAL_ID: *v = nativeVisualId(); return true;
    case EGL_NATIVE_VISUAL_TYPE: *v = g_display.platform == EGL_PLATFORM_X11_KHR ? 4 /* TrueColor */ : EGL_NONE; return true;
    case EGL_SURFACE_TYPE:
        *v = EGL_PBUFFER_BIT | EGL_SWAP_BEHAVIOR_PRESERVED_BIT | (windowsSupported() ? EGL_WINDOW_BIT : 0) |
             // X pixmaps are 24 / 32-bit: only the 8-bit fixed-point configs can render into one exactly (as a driver lists
             // only the configs of the screen's visuals).
             (g_display.platform == EGL_PLATFORM_X11_KHR && c->red == 8 && !c->fp ? EGL_PIXMAP_BIT : 0) |
             // EGL_KHR_mutable_render_buffer: single-sample fixed-point window configs.
             (windowsSupported() && mutableRenderBuffer(c) ? EGL_MUTABLE_RENDER_BUFFER_BIT_KHR : 0);
        return true;
    case EGL_TRANSPARENT_TYPE: *v = EGL_NONE; return true;
    case EGL_TRANSPARENT_RED_VALUE:
    case EGL_TRANSPARENT_GREEN_VALUE:
    case EGL_TRANSPARENT_BLUE_VALUE: *v = 0; return true;
    case EGL_BIND_TO_TEXTURE_RGB:
    case EGL_BIND_TO_TEXTURE_RGBA: *v = EGL_FALSE; return true;
    case EGL_MIN_SWAP_INTERVAL: *v = 0; return true;
    case EGL_MAX_SWAP_INTERVAL: *v = 10; return true;
    case EGL_LUMINANCE_SIZE:
    case EGL_ALPHA_MASK_SIZE: *v = 0; return true;
    case EGL_COLOR_BUFFER_TYPE: *v = EGL_RGB_BUFFER; return true;
    case EGL_COLOR_COMPONENT_TYPE_EXT: *v = c->fp ? EGL_COLOR_COMPONENT_TYPE_FLOAT_EXT : EGL_COLOR_COMPONENT_TYPE_FIXED_EXT; return true;
    case EGL_RENDERABLE_TYPE:
    case EGL_CONFORMANT: *v = EGL_OPENGL_BIT | EGL_OPENGL_ES_BIT | EGL_OPENGL_ES2_BIT | EGL_OPENGL_ES3_BIT; return true;
    default: return false;
    }
}

enum Match
{
    AT_LEAST,
    EXACT,
    MASK,
    IGNORE
};

Match matchKind(EGLint attr)
{
    switch (attr)
    {
    case EGL_BUFFER_SIZE:
    case EGL_RED_SIZE:
    case EGL_GREEN_SIZE:
    case EGL_BLUE_SIZE:
    case EGL_ALPHA_SIZE:
    case EGL_DEPTH_SIZE:
    case EGL_STENCIL_SIZE:
    case EGL_SAMPLES:
    case EGL_SAMPLE_BUFFERS:
    case EGL_LUMINANCE_SIZE:
    case EGL_ALPHA_MASK_SIZE: return AT_LEAST;
    case EGL_SURFACE_TYPE:
    case EGL_RENDERABLE_TYPE:
    case EGL_CONFORMANT: return MASK;
    case EGL_MAX_PBUFFER_WIDTH:
    case EGL_MAX_PBUFFER_HEIGHT:
    case EGL_MAX_PBUFFER_PIXELS:
    case EGL_NATIVE_VISUAL_ID:
    case EGL_TRANSPARENT_RED_VALUE:
    case EGL_TRANSPARENT_GREEN_VALUE:
    case EGL_TRANSPARENT_BLUE_VALUE: return IGNORE;
    default: return EXACT;
    }
}

Context *currentContext(void)
{
    return t_state.ctx;
}

void presentPixmap(Surface *s, Connection *c);
void loadPixmap(Surface *s, Connection *c);

// A surface with a drawable on the server (bridge.h bindSurfaces): windows, pixmaps and pbuffers, shared by the
// contexts made current to them.
bool isDrawable(const Surface *s)
{
    return s && (s->window || s->pixmap || s->pbuffer);
}

// Configuration of the drawable a binding creates (bridge.h SurfaceCfg): the surface's EGL config.
int drawableCfg(const Surface *s)
{
    const Config *c = s->config;
    int fmt         = SURFACE_FMT_RGBA8;
    if (c->fp)
        fmt = SURFACE_FMT_RGBA16F;
    else if (c->red == 5 && c->green == 6)
        fmt = SURFACE_FMT_RGB565;
    else if (c->red == 4)
        fmt = SURFACE_FMT_RGBA4;
    else if (c->red == 5)
        fmt = SURFACE_FMT_RGB5_A1;
    else if (c->red == 10)
        fmt = SURFACE_FMT_RGB10_A2;
    else if (c->alpha == 0)
        fmt = SURFACE_FMT_RGB8;
    return (s->pixmap ? SURFACE_SINGLE : 0) | (s->colorspace == EGL_GL_COLORSPACE_SRGB || s->colorspace == EGL_GL_COLORSPACE_DISPLAY_P3 ? SURFACE_SRGB : 0) |
           fmt << SURFACE_FMT_SHIFT | (c->depth ? SURFACE_DEPTH : 0) | (c->stencil ? SURFACE_STENCIL : 0) |
           (c->samples ? SURFACE_MS | ((c->samples & 63) << SURFACE_SAMPLES_SHIFT) : 0) | SURFACE_EXPLICIT;
}

// Frees a surface (window surfaces: their presenter and the server's drawable).
void releaseSurface(Surface *s)
{
    if (isDrawable(s))
    {
        Connection *c = t_state.ctx && t_state.ctx->conn ? t_state.ctx->conn : nullptr;
        if (!c)
            for (Context *k : g_contexts)
                if (k->conn == s->lastConn)
                    c = k->conn;
        if (c)
            destroySurface(c, s->surfaceId);
#ifdef WB_HAVE_GLX
        if (s->x11)
        {
            s->x11->release();
            delete s->x11;
        }
#endif
#ifdef WB_HAVE_WAYLAND
        if (s->wl)
            delete s->wl;
        if (s->wlwin)
        {
            wl_egl_window *ww = (wl_egl_window *)s->wlwin;
            if (ww->driver_private == s)
            {
                ww->driver_private          = nullptr;
                ww->destroy_window_callback = nullptr;
            }
        }
#endif
    }
    delete s;
}

// The server context ctx shares objects with: any connected context of its share group (contexts created with a share
// context, transitively), else the share context connected first (with its own share context before it: a chain of share
// contexts is one share group), or nullptr. The group outlives the share context EGL destroyed meanwhile
// (EGL 1.5 section 3.7.1: destroying a context does not destroy the objects other contexts of the group share).
Connection *shareConnection(Context *ctx, int depth = 0)
{
    if (depth > 64)
        return nullptr;
    for (Context *o : g_contexts)
        if (o != ctx && o->group == ctx->group && o->conn)
            return o->conn;
    Context *sh = ctx->share && g_contexts.count(ctx->share) && !ctx->share->destroyed ? ctx->share : nullptr;
    if (!sh)
        return nullptr;
    if (!sh->conn && !sh->connectFailed)
    {
        ContextParams sp = sh->params;
        sp.width = sp.height = 0;
        sp.share             = shareConnection(sh, depth + 1);
        sh->conn             = connect(sp);
        sh->connectFailed    = !sh->conn;
        sh->surfW = sh->surfH = 0;
    }
    return sh->conn;
}

// A context is forgotten (its server context is gone): the contexts created sharing with it share with its own share
// context from now on (the same group).
void forgetContext(Context *k)
{
    for (Context *o : g_contexts)
        if (o->share == k)
            o->share = k->share;
}

// Makes ctx (possibly null) current on this thread with the given surfaces.
EGLBoolean bind(Context *ctx, Surface *draw, Surface *read)
{
    Context *old = t_state.ctx;
    if (old && old != ctx)
    {
        if (old->draw && old->draw->pixmap && old->conn)
            presentPixmap(old->draw, old->conn);
        flush(old->conn);
        old->current = false;
        if (old->draw)
            old->draw->bound--;
        if (old->read)
            old->read->bound--;
        old->draw = old->read = nullptr;
    }
    if (!ctx)
    {
        makeCurrent(nullptr);
        t_state.ctx  = nullptr;
        t_state.draw = t_state.read = nullptr;
    }
    else
    {
        if (!ctx->conn && !ctx->connectFailed)
        {
            ContextParams p = ctx->params;
            // Shared objects: the share context's server context (connected first if it was never made current).
            p.share = shareConnection(ctx);
            // (A context bound to a drawable first: its own buffers are not used until it is bound to no surface.)
            p.width         = draw && !isDrawable(draw) ? draw->width : 0;
            p.height        = draw && !isDrawable(draw) ? draw->height : 0;
            ctx->conn       = connect(p);
            if (!ctx->conn)
            {
                ctx->connectFailed = true;
                if (getenv("TWILIGHT_NATIVE_VERBOSE"))
                    fprintf(stderr, "Twilight native shim: the server refused the context\n");
            }
            ctx->surfW = p.width;
            ctx->surfH = p.height;
        }
        if (!ctx->conn)
            return fail(EGL_BAD_ALLOC);
        if (old == ctx)
        {
            if (ctx->draw)
                ctx->draw->bound--;
            if (ctx->read)
                ctx->read->bound--;
        }
        ctx->current = true;
        ctx->draw    = draw;
        ctx->read    = read;
        if (draw)
            draw->bound++;
        if (read)
            read->bound++;
        if (isDrawable(draw))
        {
            // A window / pixmap / pbuffer: the drawable shared by the contexts bound to it, at the window's current size.
            int ww = draw->width, wh = draw->height;
            if (windowSize(draw, &ww, &wh))
            {
                draw->width  = ww;
                draw->height = wh;
            }
            Surface *r = isDrawable(read) ? read : draw;
            bindSurfaces(ctx->conn, draw->surfaceId, draw->width, draw->height, r->surfaceId, r->width, r->height, !ctx->everBound,
                         drawableCfg(draw), drawableCfg(r));
            draw->boundW = draw->width, draw->boundH = draw->height;
            r->boundW = r->width, r->boundH = r->height;
            draw->lastConn = ctx->conn;
            ctx->onWindow  = true;
            if (draw->pixmap && !draw->pixmapLoaded)
                loadPixmap(draw, ctx->conn);
            ctx->surfW = ctx->surfH = -1;
        }
        else
        {
            const int w = draw ? draw->width : 0, h = draw ? draw->height : 0;
            if (ctx->onWindow)
            {
                // Back to the context's own buffers (pbuffer / surfaceless).
                bindSurfaces(ctx->conn, 0, w, h, 0, w, h, false);
                ctx->onWindow = false;
                ctx->surfW    = w;
                ctx->surfH    = h;
            }
            else if (w != ctx->surfW || h != ctx->surfH)
            {
                setSurface(ctx->conn, w, h);
                ctx->surfW = w;
                ctx->surfH = h;
            }
        }
        if (draw)
            ctx->everBound = true;
        makeCurrent(ctx->conn);
        t_state.ctx  = ctx;
        t_state.draw = draw;
        t_state.read = read;
    }
    // Deferred destruction of objects that were current.
    if (old && old != ctx && old->destroyed)
    {
        disconnect(old->conn);
        forgetContext(old);
        g_contexts.erase(old);
        delete old;
    }
    for (auto it = g_surfaces.begin(); it != g_surfaces.end();)
    {
        Surface *s = *it;
        if (s->destroyed && s->bound == 0)
        {
            it = g_surfaces.erase(it);
            releaseSurface(s);
        }
        else
            ++it;
    }
    return ok();
}

Context *findContext(EGLContext c)
{
    Context *k = (Context *)c;
    return g_contexts.count(k) && !k->destroyed ? k : nullptr;
}

Surface *findSurface(EGLSurface s)
{
    Surface *k = (Surface *)s;
    return g_surfaces.count(k) && !k->destroyed ? k : nullptr;
}

bool validGLVersion(int major, int minor)
{
    switch (major)
    {
    case 1: return minor >= 0 && minor <= 5;
    case 2: return minor >= 0 && minor <= 1;
    case 3: return minor >= 0 && minor <= 3;
    case 4: return minor >= 0 && minor <= 6;
    default: return false;
    }
}

EGLproc eglProc(const char *name);

} // namespace

// ---------------------------------------------------------------------------
// EGL 1.0 - 1.5
// ---------------------------------------------------------------------------

EGLAPI EGLint eglGetError(void)
{
    EGL_FORWARD0(eglGetError);
    EGLint e      = t_state.error;
    t_state.error = EGL_SUCCESS;
    return e;
}

EGLAPI EGLDisplay eglGetDisplay(EGLNativeDisplayType display_id)
{
    EGL_FORWARD(eglGetDisplay, display_id);
    t_state.error = EGL_SUCCESS;
    if (display_id)
    {
        // A native display: Wayland (its first word is &wl_display_interface, as Mesa checks) or X11.
#ifdef WB_HAVE_WAYLAND
        if (*(const void *const *)display_id == &wl_display_interface)
        {
            g_display.platform = EGL_PLATFORM_WAYLAND_KHR;
            g_display.native   = (void *)display_id;
            return (EGLDisplay)&g_display;
        }
#endif
#ifdef WB_HAVE_GLX
        g_display.platform = EGL_PLATFORM_X11_KHR;
        g_display.native   = (void *)display_id;
#endif
    }
    return (EGLDisplay)&g_display;
}

EGLAPI EGLDisplay eglGetPlatformDisplay(EGLenum platform, void *native_display, const EGLAttrib *attrib_list)
{
    EGL_FORWARD(eglGetPlatformDisplay, platform, native_display, attrib_list);
    if (attrib_list)
        for (const EGLAttrib *a = attrib_list; *a != EGL_NONE; a += 2)
            if (!(platform == EGL_PLATFORM_X11_KHR && a[0] == EGL_PLATFORM_X11_SCREEN_KHR))
                return failv(EGL_BAD_ATTRIBUTE, (EGLDisplay) nullptr);
    switch (platform)
    {
#ifdef WB_HAVE_GLX
    case EGL_PLATFORM_X11_KHR:
        // (NULL: the display named by $DISPLAY, opened here.)
        g_display.platform = platform;
        g_display.native   = native_display ? native_display : (void *)XOpenDisplay(nullptr);
        if (!g_display.native)
            return failv(EGL_BAD_PARAMETER, (EGLDisplay) nullptr);
        break;
#endif
#ifdef WB_HAVE_WAYLAND
    case EGL_PLATFORM_WAYLAND_KHR:
        g_display.platform = platform;
        g_display.native   = native_display ? native_display : (void *)wl_display_connect(nullptr);
        if (!g_display.native)
            return failv(EGL_BAD_PARAMETER, (EGLDisplay) nullptr);
        break;
#endif
    case EGL_PLATFORM_SURFACELESS_MESA:
        if (native_display)
            return failv(EGL_BAD_PARAMETER, (EGLDisplay) nullptr);
        break;
    case EGL_PLATFORM_DEVICE_EXT:
        if (native_display != (void *)&g_device)
            return failv(EGL_BAD_PARAMETER, (EGLDisplay) nullptr);
        break;
    default: return failv(EGL_BAD_PARAMETER, (EGLDisplay) nullptr);
    }
    t_state.error = EGL_SUCCESS;
    return (EGLDisplay)&g_display;
}

EGLAPI EGLDisplay eglGetPlatformDisplayEXT(EGLenum platform, void *native_display, const EGLint *attrib_list)
{
    EGL_FORWARD(eglGetPlatformDisplayEXT, platform, native_display, attrib_list);
    std::vector<EGLAttrib> a;
    if (attrib_list)
    {
        for (const EGLint *p = attrib_list; *p != EGL_NONE; p += 2)
        {
            a.push_back(p[0]);
            a.push_back(p[1]);
        }
        a.push_back(EGL_NONE);
    }
    return eglGetPlatformDisplay(platform, native_display, attrib_list ? a.data() : nullptr);
}

EGLAPI EGLBoolean eglInitialize(EGLDisplay dpy, EGLint *major, EGLint *minor)
{
    EGL_FORWARD(eglInitialize, dpy, major, minor);
    std::lock_guard<std::mutex> g(g_lock);
    if (!validDisplay(dpy, false))
        return EGL_FALSE;
    initConfigs();
    g_display.initialized = true;
#ifdef WB_GLVND
    warmUp();
#endif
    if (major)
        *major = 1;
    if (minor)
        *minor = 5;
    return ok();
}

EGLAPI EGLBoolean eglTerminate(EGLDisplay dpy)
{
    EGL_FORWARD(eglTerminate, dpy);
    std::lock_guard<std::mutex> g(g_lock);
    if (!validDisplay(dpy, false))
        return EGL_FALSE;
    g_display.initialized = false;
    // Objects current to some thread stay alive until released. Surfaces and images go first, while the contexts
    // that can release their server objects are still connected.
    for (auto it = g_surfaces.begin(); it != g_surfaces.end();)
    {
        Surface *s   = *it;
        s->destroyed = true;
        if (!s->bound)
        {
            it = g_surfaces.erase(it);
            releaseSurface(s);
        }
        else
            ++it;
    }
    if (!g_images.empty())
    {
        Connection *via = t_state.ctx && t_state.ctx->conn ? t_state.ctx->conn : nullptr;
        if (!via)
            for (Context *c : g_contexts)
                if (c->conn && !c->current)
                {
                    via = c->conn;
                    break;
                }
        if (via)
            for (intptr_t image : g_images)
                eglImageOp(via, 2, nullptr, 0, (unsigned)image, 0);
        g_images.clear();
    }
    for (auto it = g_contexts.begin(); it != g_contexts.end();)
    {
        Context *c   = *it;
        c->destroyed = true;
        if (!c->current)
        {
            disconnect(c->conn);
            forgetContext(c);
            it = g_contexts.erase(it);
            delete c;
        }
        else
            ++it;
    }
    for (Sync *s : g_syncs)
        delete s;
    g_syncs.clear();
    return ok();
}

EGLAPI const char *eglQueryString(EGLDisplay dpy, EGLint name)
{
    EGL_FORWARD(eglQueryString, dpy, name);
    if (dpy == nullptr && name == EGL_EXTENSIONS)
    {
        t_state.error = EGL_SUCCESS;
        return CLIENT_EXTENSIONS;
    }
    if (dpy == nullptr && name == EGL_VERSION)
    {
        t_state.error = EGL_SUCCESS;
        return "1.5 Twilight";
    }
    if (!validDisplay(dpy))
        return nullptr;
    t_state.error = EGL_SUCCESS;
    switch (name)
    {
    case EGL_VENDOR: return "Twilight";
    case EGL_VERSION: return "1.5 Twilight";
    case EGL_CLIENT_APIS: return "OpenGL OpenGL_ES";
    case EGL_EXTENSIONS: return DISPLAY_EXTENSIONS;
    default: return failv(EGL_BAD_PARAMETER, (const char *)nullptr);
    }
}

EGLAPI EGLBoolean eglGetConfigs(EGLDisplay dpy, EGLConfig *configs, EGLint config_size, EGLint *num_config)
{
    EGL_FORWARD(eglGetConfigs, dpy, configs, config_size, num_config);
    if (!validDisplay(dpy))
        return EGL_FALSE;
    if (!num_config)
        return fail(EGL_BAD_PARAMETER);
    EGLint n = 0;
    if (!configs)
        n = (EGLint)g_configs.size();
    else
        for (const Config &c : g_configs)
        {
            if (n >= config_size)
                break;
            configs[n++] = (EGLConfig)&c;
        }
    *num_config = n;
    return ok();
}

EGLAPI EGLBoolean eglChooseConfig(EGLDisplay dpy, const EGLint *attrib_list, EGLConfig *configs, EGLint config_size,
                                  EGLint *num_config)
{
    EGL_FORWARD(eglChooseConfig, dpy, attrib_list, configs, config_size, num_config);
    if (!validDisplay(dpy))
        return EGL_FALSE;
    if (!num_config)
        return fail(EGL_BAD_PARAMETER);
    // Requested values (EGL 1.5 table 3.4 defaults).
    std::vector<std::pair<EGLint, EGLint>> req = {
        {EGL_BUFFER_SIZE, 0},      {EGL_RED_SIZE, 0},          {EGL_GREEN_SIZE, 0},           {EGL_BLUE_SIZE, 0},
        {EGL_ALPHA_SIZE, 0},       {EGL_DEPTH_SIZE, 0},        {EGL_STENCIL_SIZE, 0},         {EGL_SAMPLES, 0},
        {EGL_SAMPLE_BUFFERS, 0},   {EGL_LUMINANCE_SIZE, 0},    {EGL_ALPHA_MASK_SIZE, 0},      {EGL_CONFIG_CAVEAT, EGL_DONT_CARE},
        {EGL_CONFIG_ID, EGL_DONT_CARE}, {EGL_LEVEL, 0},        {EGL_NATIVE_RENDERABLE, EGL_DONT_CARE},
        {EGL_NATIVE_VISUAL_TYPE, EGL_DONT_CARE}, {EGL_SURFACE_TYPE, EGL_WINDOW_BIT}, {EGL_TRANSPARENT_TYPE, EGL_NONE},
        {EGL_BIND_TO_TEXTURE_RGB, EGL_DONT_CARE}, {EGL_BIND_TO_TEXTURE_RGBA, EGL_DONT_CARE},
        {EGL_MIN_SWAP_INTERVAL, EGL_DONT_CARE}, {EGL_MAX_SWAP_INTERVAL, EGL_DONT_CARE},
        {EGL_COLOR_BUFFER_TYPE, EGL_RGB_BUFFER}, {EGL_RENDERABLE_TYPE, EGL_OPENGL_ES_BIT}, {EGL_CONFORMANT, 0},
        {EGL_COLOR_COMPONENT_TYPE_EXT, EGL_COLOR_COMPONENT_TYPE_FIXED_EXT},
    };
    auto set = [&](EGLint a, EGLint v) {
        for (auto &r : req)
            if (r.first == a)
            {
                r.second = v;
                return true;
            }
        return false;
    };
    bool byId = false;
    if (attrib_list)
    {
        for (const EGLint *a = attrib_list; a[0] != EGL_NONE; a += 2)
        {
            if (a[0] == EGL_MATCH_NATIVE_PIXMAP || a[0] == EGL_MAX_PBUFFER_WIDTH || a[0] == EGL_MAX_PBUFFER_HEIGHT ||
                a[0] == EGL_MAX_PBUFFER_PIXELS || a[0] == EGL_NATIVE_VISUAL_ID || a[0] == EGL_TRANSPARENT_RED_VALUE ||
                a[0] == EGL_TRANSPARENT_GREEN_VALUE || a[0] == EGL_TRANSPARENT_BLUE_VALUE)
                continue;
            if (!set(a[0], a[1]))
                return fail(EGL_BAD_ATTRIBUTE);
            // Enumerated attributes take one of their values (or EGL_DONT_CARE where allowed).
            const EGLint v = a[1];
            bool valid     = true;
            switch (a[0])
            {
            case EGL_BIND_TO_TEXTURE_RGB:
            case EGL_BIND_TO_TEXTURE_RGBA:
            case EGL_NATIVE_RENDERABLE: valid = v == EGL_DONT_CARE || v == EGL_TRUE || v == EGL_FALSE; break;
            case EGL_COLOR_BUFFER_TYPE: valid = v == EGL_DONT_CARE || v == EGL_RGB_BUFFER || v == EGL_LUMINANCE_BUFFER; break;
            case EGL_TRANSPARENT_TYPE: valid = v == EGL_DONT_CARE || v == EGL_NONE || v == EGL_TRANSPARENT_RGB; break;
            case EGL_CONFIG_CAVEAT:
                valid = v == EGL_DONT_CARE || v == EGL_NONE || v == EGL_SLOW_CONFIG || v == EGL_NON_CONFORMANT_CONFIG;
                break;
            case EGL_COLOR_COMPONENT_TYPE_EXT:
                valid = v == EGL_DONT_CARE || v == EGL_COLOR_COMPONENT_TYPE_FIXED_EXT || v == EGL_COLOR_COMPONENT_TYPE_FLOAT_EXT;
                break;
            default: break;
            }
            if (!valid)
                return fail(EGL_BAD_ATTRIBUTE);
            if (a[0] == EGL_CONFIG_ID && a[1] != EGL_DONT_CARE)
                byId = true;
        }
    }
    // The EGL_RENDERABLE_TYPE default cannot match: we only report GL / ES2 / ES3.
    std::vector<const Config *> found;
    for (const Config &c : g_configs)
    {
        bool okc = true;
        for (auto &r : req)
        {
            if (byId && r.first != EGL_CONFIG_ID)
                continue;
            if (r.second == EGL_DONT_CARE)
                continue;
            EGLint v = 0;
            configAttrib(&c, r.first, &v);
            switch (matchKind(r.first))
            {
            case AT_LEAST: okc = okc && v >= r.second; break;
            case EXACT: okc = okc && v == r.second; break;
            case MASK: okc = okc && (v & r.second) == r.second; break;
            case IGNORE: break;
            }
        }
        if (okc)
            found.push_back(&c);
    }
    auto want = [&](EGLint a) {
        for (auto &r : req)
            if (r.first == a)
                return r.second;
        return 0;
    };
    const bool wr = want(EGL_RED_SIZE) > 0, wg = want(EGL_GREEN_SIZE) > 0, wb = want(EGL_BLUE_SIZE) > 0,
               wa = want(EGL_ALPHA_SIZE) > 0;
    std::stable_sort(found.begin(), found.end(), [&](const Config *x, const Config *y) {
        // (EGL_EXT_pixel_format_float: fixed-point configs sort before floating-point ones.)
        if (x->fp != y->fp)
            return !x->fp;
        const int bx = (wr ? x->red : 0) + (wg ? x->green : 0) + (wb ? x->blue : 0) + (wa ? x->alpha : 0);
        const int by = (wr ? y->red : 0) + (wg ? y->green : 0) + (wb ? y->blue : 0) + (wa ? y->alpha : 0);
        if (bx != by)
            return bx > by;
        const int sx = x->red + x->green + x->blue + x->alpha, sy = y->red + y->green + y->blue + y->alpha;
        if (sx != sy)
            return sx < sy;
        if ((x->samples > 0) != (y->samples > 0))
            return x->samples < y->samples;
        if (x->samples != y->samples)
            return x->samples < y->samples;
        if (x->depth != y->depth)
            return x->depth < y->depth;
        if (x->stencil != y->stencil)
            return x->stencil < y->stencil;
        return x->id < y->id;
    });
    EGLint n = 0;
    if (!configs)
        n = (EGLint)found.size();
    else
        for (const Config *c : found)
        {
            if (n >= config_size)
                break;
            configs[n++] = (EGLConfig)c;
        }
    *num_config = n;
    return ok();
}

EGLAPI EGLBoolean eglGetConfigAttrib(EGLDisplay dpy, EGLConfig config, EGLint attribute, EGLint *value)
{
    EGL_FORWARD(eglGetConfigAttrib, dpy, config, attribute, value);
    if (!validDisplay(dpy))
        return EGL_FALSE;
    const Config *c = findConfig(config);
    if (!c)
        return fail(EGL_BAD_CONFIG);
    EGLint v;
    if (!configAttrib(c, attribute, &v))
        return fail(EGL_BAD_ATTRIBUTE);
    if (value)
        *value = v;
    return ok();
}

static EGLSurface createPbuffer(EGLDisplay dpy, EGLConfig config, const EGLint *attrib_list)
{
    std::lock_guard<std::mutex> g(g_lock);
    if (!validDisplay(dpy))
        return nullptr;
    const Config *c = findConfig(config);
    if (!c)
        return failv(EGL_BAD_CONFIG, (EGLSurface) nullptr);
    Surface s = {c, 0, 0, EGL_FALSE, EGL_BUFFER_PRESERVED, EGL_GL_COLORSPACE_LINEAR, false, 0};
    if (attrib_list)
        for (const EGLint *a = attrib_list; a[0] != EGL_NONE; a += 2)
        {
            switch (a[0])
            {
            case EGL_WIDTH: s.width = a[1]; break;
            case EGL_HEIGHT: s.height = a[1]; break;
            case EGL_LARGEST_PBUFFER: s.largest = a[1]; break;
            case EGL_GL_COLORSPACE:
                if (!validColorspace(a[1]))
                    return failv(EGL_BAD_ATTRIBUTE, (EGLSurface) nullptr);
                s.colorspace = a[1];
                break;
            case EGL_TEXTURE_FORMAT:
            case EGL_TEXTURE_TARGET:
                if (a[1] != EGL_NO_TEXTURE)
                    return failv(EGL_BAD_MATCH, (EGLSurface) nullptr);
                break;
            case EGL_MIPMAP_TEXTURE: break;
            default: return failv(EGL_BAD_ATTRIBUTE, (EGLSurface) nullptr);
            }
        }
    if (s.width < 0 || s.height < 0)
        return failv(EGL_BAD_PARAMETER, (EGLSurface) nullptr);
    if (s.width > 8192 || s.height > 8192)
    {
        if (!s.largest)
            return failv(EGL_BAD_ALLOC, (EGLSurface) nullptr);
        s.width  = std::min(s.width, 8192);
        s.height = std::min(s.height, 8192);
    }
    Surface *p   = new Surface(s);
    p->pbuffer   = true;
    p->surfaceId = newSurfaceId();
    g_surfaces.insert(p);
    t_state.error = EGL_SUCCESS;
    return (EGLSurface)p;
}

EGLAPI EGLSurface eglCreatePbufferSurface(EGLDisplay dpy, EGLConfig config, const EGLint *attrib_list)
{
    EGL_FORWARD(eglCreatePbufferSurface, dpy, config, attrib_list);
    return createPbuffer(dpy, config, attrib_list);
}

namespace
{
#ifdef WB_HAVE_WAYLAND
void wlWindowDestroyed(void *data)
{
    Surface *s = (Surface *)data;
    s->wlwin   = nullptr;
}
#endif

// Window surfaces: win is the X11 Window id, or the struct wl_egl_window *.
EGLSurface createWindow(EGLDisplay dpy, EGLConfig config, uintptr_t win, const EGLint *attrib_list)
{
    std::lock_guard<std::mutex> g(g_lock);
    if (!validDisplay(dpy))
        return nullptr;
    const Config *c = findConfig(config);
    if (!c)
        return failv(EGL_BAD_CONFIG, (EGLSurface) nullptr);
    if (!windowsSupported())
        return failv(EGL_BAD_MATCH, (EGLSurface) nullptr);
    Surface *s = new Surface{c, 0, 0, EGL_FALSE, EGL_BUFFER_PRESERVED, EGL_GL_COLORSPACE_LINEAR, false, 0};
    s->window    = true;
    s->platform  = g_display.platform;
    s->surfaceId = newSurfaceId();
    if (const char *si = getenv("TWILIGHT_SWAP_INTERVAL"))
        s->swapInterval = atoi(si);
    else if (const char *vb = getenv("vblank_mode"))
        s->swapInterval = atoi(vb) == 0 ? 0 : 1;
    if (attrib_list)
        for (const EGLint *a = attrib_list; a[0] != EGL_NONE; a += 2)
        {
            switch (a[0])
            {
            case EGL_RENDER_BUFFER:
                if (a[1] != EGL_BACK_BUFFER && a[1] != EGL_SINGLE_BUFFER)
                {
                    delete s;
                    return failv(EGL_BAD_ATTRIBUTE, (EGLSurface) nullptr);
                }
                s->singleBuffer = a[1] == EGL_SINGLE_BUFFER;
                break;
            case EGL_GL_COLORSPACE:
                if (!validColorspace(a[1]))
                {
                    delete s;
                    return failv(EGL_BAD_ATTRIBUTE, (EGLSurface) nullptr);
                }
                s->colorspace = a[1];
                break;
            default:
                delete s;
                return failv(EGL_BAD_ATTRIBUTE, (EGLSurface) nullptr);
            }
        }
#ifdef WB_HAVE_GLX
    if (s->platform == EGL_PLATFORM_X11_KHR)
    {
        ::Display *x = (::Display *)g_display.native;
        s->xid       = (unsigned long)win;
        XWindowAttributes wa;
        Status st = 0;
        if (!win || x11TrapErrors(x, [&] { st = XGetWindowAttributes(x, (::Window)win, &wa); }) || !st)
        {
            delete s;
            return failv(EGL_BAD_NATIVE_WINDOW, (EGLSurface) nullptr);
        }
        s->width          = wa.width;
        s->height         = wa.height;
        s->x11            = new X11Presenter();
        s->x11->dpy       = x;
        s->x11->drawable  = (Drawable)win;
        s->x11->visual    = wa.visual;
        s->x11->depth     = wa.depth;
    }
#endif
#ifdef WB_HAVE_WAYLAND
    if (s->platform == EGL_PLATFORM_WAYLAND_KHR)
    {
        wl_egl_window *ww = (wl_egl_window *)win;
        if (!ww || ww->version < 3 || !ww->surface)
        {
            delete s;
            return failv(EGL_BAD_NATIVE_WINDOW, (EGLSurface) nullptr);
        }
        s->wlwin                    = ww;
        s->width                    = ww->width;
        s->height                   = ww->height;
        ww->driver_private          = s;
        ww->destroy_window_callback = wlWindowDestroyed;
        s->wl                       = new WaylandPresenter();
        s->wl->display              = (wl_display *)g_display.native;
        s->wl->surface              = ww->surface;
        s->wl->alpha                = c->alpha > 0;
    }
#endif
    g_surfaces.insert(s);
    t_state.error = EGL_SUCCESS;
    return (EGLSurface)s;
}

// Shows a window surface's front buffer (after a swap) or its only buffer (single-buffered).
void presentWindow(Surface *s, Connection *c, bool front)
{
    std::vector<uint8_t> px;
    int w = 0, h = 0;
    if (!readSurface(c, s->surfaceId, front, px, &w, &h))
        return;
#ifdef WB_HAVE_GLX
    if (s->x11)
        s->x11->put(px.data(), w, h);
#endif
#ifdef WB_HAVE_WAYLAND
    if (s->wl && s->wlwin)
    {
        wl_egl_window *ww = (wl_egl_window *)s->wlwin;
        s->wl->put(px.data(), w, h, ww->dx, ww->dy, s->swapInterval);
        ww->attached_width  = w;
        ww->attached_height = h;
        ww->dx = ww->dy = 0;
    }
#endif
}
} // namespace

namespace
{
// X11 pixmap surfaces: the rendering reaches the pixmap at glFlush / glFinish / eglWaitClient and when the context
// is released; the surface starts with the pixmap's contents.
void presentPixmap(Surface *s, Connection *c)
{
#ifdef WB_HAVE_GLX
    std::vector<uint8_t> px;
    int w = 0, h = 0;
    const bool rd = s->x11 && readSurface(c, s->surfaceId, false, px, &w, &h);
    if (rd)
        s->x11->put(px.data(), w, h);
#else
    (void)s;
    (void)c;
#endif
}

void loadPixmap(Surface *s, Connection *c)
{
#ifdef WB_HAVE_GLX
    s->pixmapLoaded = true;
    ::Display *x    = (::Display *)g_display.native;
    XImage *img     = nullptr;
    if (x11TrapErrors(x, [&] { img = XGetImage(x, (Drawable)s->xid, 0, 0, (unsigned)s->width, (unsigned)s->height, AllPlanes, ZPixmap); }) || !img)
    {
        if (img)
            XDestroyImage(img);
        return;
    }
    std::vector<uint8_t> px((size_t)s->width * (size_t)s->height * 4);
    for (int y = 0; y < s->height; y++)
        for (int xx = 0; xx < s->width; xx++)
        {
            const unsigned long p = XGetPixel(img, xx, y);
            uint8_t *o            = &px[((size_t)y * (size_t)s->width + (size_t)xx) * 4];
            o[0] = (uint8_t)(p & 0xff);
            o[1] = (uint8_t)((p >> 8) & 0xff);
            o[2] = (uint8_t)((p >> 16) & 0xff);
            o[3] = 0xff;
        }
    XDestroyImage(img);
    writeSurface(c, s->surfaceId, false, s->width, s->height, px.data());
#else
    (void)s;
    (void)c;
#endif
}

void onEglFlush(int finish)
{
    (void)finish;
    Context *k = t_state.ctx;
    if (k && k->conn && k->draw && k->draw->pixmap)
        presentPixmap(k->draw, k->conn);
}

struct EglFlushHook
{
    EglFlushHook() { setFlushHook(onEglFlush); }
} g_eglFlushHook;
} // namespace

EGLAPI EGLSurface eglCreateWindowSurface(EGLDisplay dpy, EGLConfig config, EGLNativeWindowType win, const EGLint *attrib_list)
{
    EGL_FORWARD(eglCreateWindowSurface, dpy, config, win, attrib_list);
    return createWindow(dpy, config, (uintptr_t)win, attrib_list);
}

EGLAPI EGLSurface eglCreatePlatformWindowSurface(EGLDisplay dpy, EGLConfig config, void *win, const EGLAttrib *attrib_list)
{
    EGL_FORWARD(eglCreatePlatformWindowSurface, dpy, config, win, attrib_list);
    std::vector<EGLint> a;
    if (attrib_list)
    {
        for (const EGLAttrib *p = attrib_list; *p != EGL_NONE; p += 2)
        {
            a.push_back((EGLint)p[0]);
            a.push_back((EGLint)p[1]);
        }
        a.push_back(EGL_NONE);
    }
    // X11: a pointer to the Window; Wayland: the wl_egl_window.
    uintptr_t w = (uintptr_t)win;
    if (g_display.platform == EGL_PLATFORM_X11_KHR)
        w = win ? (uintptr_t) * (const unsigned long *)win : 0;
    return createWindow(dpy, config, w, attrib_list ? a.data() : nullptr);
}

EGLAPI EGLSurface eglCreatePlatformWindowSurfaceEXT(EGLDisplay dpy, EGLConfig config, void *win, const EGLint *attrib_list)
{
    EGL_FORWARD(eglCreatePlatformWindowSurfaceEXT, dpy, config, win, attrib_list);
    uintptr_t w = (uintptr_t)win;
    if (g_display.platform == EGL_PLATFORM_X11_KHR)
        w = win ? (uintptr_t) * (const unsigned long *)win : 0;
    return createWindow(dpy, config, w, attrib_list);
}

EGLAPI EGLSurface eglCreatePixmapSurface(EGLDisplay dpy, EGLConfig config, EGLNativePixmapType pixmap, const EGLint *attrib_list)
{
    EGL_FORWARD(eglCreatePixmapSurface, dpy, config, pixmap, attrib_list);
    std::lock_guard<std::mutex> g(g_lock);
    if (!validDisplay(dpy))
        return nullptr;
    const Config *c = findConfig(config);
    if (!c)
        return failv(EGL_BAD_CONFIG, (EGLSurface) nullptr);
#ifdef WB_HAVE_GLX
    if (g_display.platform == EGL_PLATFORM_X11_KHR && pixmap)
    {
        ::Display *x = (::Display *)g_display.native;
        ::Window root;
        int px, py;
        unsigned int w = 0, h = 0, bw, depth = 0;
        Status st = 0;
        if (x11TrapErrors(x, [&] { st = XGetGeometry(x, (Drawable)pixmap, &root, &px, &py, &w, &h, &bw, &depth); }) || !st)
            return failv(EGL_BAD_NATIVE_PIXMAP, (EGLSurface) nullptr);
        if (depth != 24 && depth != 32)
            return failv(EGL_BAD_MATCH, (EGLSurface) nullptr);
        if (attrib_list)
            for (const EGLint *a = attrib_list; a[0] != EGL_NONE; a += 2)
                if (a[0] != EGL_GL_COLORSPACE)
                    return failv(EGL_BAD_ATTRIBUTE, (EGLSurface) nullptr);
        Surface *s = new Surface{c, (EGLint)w, (EGLint)h, EGL_FALSE, EGL_BUFFER_PRESERVED, EGL_GL_COLORSPACE_LINEAR, false, 0};
        s->pixmap          = true;
        s->platform        = EGL_PLATFORM_X11_KHR;
        s->xid             = (unsigned long)pixmap;
        s->surfaceId       = newSurfaceId();
        s->singleBuffer    = true;
        s->x11             = new X11Presenter();
        s->x11->dpy        = x;
        s->x11->drawable   = (Drawable)pixmap;
        s->x11->depth      = (int)depth;
        s->x11->shmAllowed = false;
        XVisualInfo tmpl;
        tmpl.screen = DefaultScreen(x);
        tmpl.depth  = (int)depth;
        tmpl.c_class = TrueColor;
        int n = 0;
        XVisualInfo *vi = XGetVisualInfo(x, VisualScreenMask | VisualDepthMask | VisualClassMask, &tmpl, &n);
        s->x11->visual  = vi && n ? vi[0].visual : DefaultVisual(x, DefaultScreen(x));
        if (vi)
            XFree(vi);
        g_surfaces.insert(s);
        t_state.error = EGL_SUCCESS;
        return (EGLSurface)s;
    }
#endif
    (void)attrib_list;
    return failv(EGL_BAD_MATCH, (EGLSurface) nullptr);
}

EGLAPI EGLSurface eglCreatePlatformPixmapSurface(EGLDisplay dpy, EGLConfig config, void *pixmap, const EGLAttrib *attrib_list)
{
    EGL_FORWARD(eglCreatePlatformPixmapSurface, dpy, config, pixmap, attrib_list);
    // X11: a pointer to the Pixmap (EGL_KHR_platform_x11); the attributes are EGLAttrib pairs.
    std::vector<EGLint> a;
    if (attrib_list)
    {
        for (const EGLAttrib *p = attrib_list; *p != EGL_NONE; p += 2)
        {
            a.push_back((EGLint)p[0]);
            a.push_back((EGLint)p[1]);
        }
        a.push_back(EGL_NONE);
    }
    uintptr_t px = (uintptr_t)pixmap;
    if (g_display.platform == EGL_PLATFORM_X11_KHR)
        px = pixmap ? (uintptr_t) * (const unsigned long *)pixmap : 0;
    return eglCreatePixmapSurface(dpy, config, (EGLNativePixmapType)px, attrib_list ? a.data() : nullptr);
}

EGLAPI EGLSurface eglCreatePlatformPixmapSurfaceEXT(EGLDisplay dpy, EGLConfig config, void *pixmap, const EGLint *attrib_list)
{
    EGL_FORWARD(eglCreatePlatformPixmapSurfaceEXT, dpy, config, pixmap, attrib_list);
    uintptr_t px = (uintptr_t)pixmap;
    if (g_display.platform == EGL_PLATFORM_X11_KHR)
        px = pixmap ? (uintptr_t) * (const unsigned long *)pixmap : 0;
    return eglCreatePixmapSurface(dpy, config, (EGLNativePixmapType)px, attrib_list);
}

EGLAPI EGLSurface eglCreatePbufferFromClientBuffer(EGLDisplay dpy, EGLenum buftype, EGLClientBuffer buffer, EGLConfig config,
                                                   const EGLint *attrib_list)
{
    EGL_FORWARD(eglCreatePbufferFromClientBuffer, dpy, buftype, buffer, config, attrib_list);
    (void)buftype;
    (void)buffer;
    (void)config;
    (void)attrib_list;
    if (!validDisplay(dpy))
        return nullptr;
    return failv(EGL_BAD_PARAMETER, (EGLSurface) nullptr);
}

EGLAPI EGLBoolean eglDestroySurface(EGLDisplay dpy, EGLSurface surface)
{
    EGL_FORWARD(eglDestroySurface, dpy, surface);
    std::lock_guard<std::mutex> g(g_lock);
    if (!validDisplay(dpy))
        return EGL_FALSE;
    Surface *s = findSurface(surface);
    if (!s)
        return fail(EGL_BAD_SURFACE);
    s->destroyed = true;
    if (!s->bound)
    {
        g_surfaces.erase(s);
        releaseSurface(s);
    }
    return ok();
}

EGLAPI EGLBoolean eglQuerySurface(EGLDisplay dpy, EGLSurface surface, EGLint attribute, EGLint *value)
{
    EGL_FORWARD(eglQuerySurface, dpy, surface, attribute, value);
    if (!validDisplay(dpy))
        return EGL_FALSE;
    Surface *s = findSurface(surface);
    if (!s)
        return fail(EGL_BAD_SURFACE);
    EGLint v;
    if (s->window && (attribute == EGL_WIDTH || attribute == EGL_HEIGHT))
    {
        int w, h;
        if (windowSize(s, &w, &h))
        {
            s->width  = w;
            s->height = h;
        }
        // The reported size is the size rendered to next: rebind the current context's window drawable that changed
        // (eglretrace sizes its snapshots with EGL_WIDTH / EGL_HEIGHT after resizing the window).
        Context *k = t_state.ctx;
        if (k && k->conn && t_state.draw == s && (s->width != s->boundW || s->height != s->boundH))
        {
            Surface *r = isDrawable(t_state.read) ? t_state.read : s;
            bindSurfaces(k->conn, s->surfaceId, s->width, s->height, r->surfaceId, r->width, r->height, false, drawableCfg(s),
                         drawableCfg(r));
            s->boundW = s->width, s->boundH = s->height;
        }
    }
    // Pbuffer-only attributes of other surfaces: no error, value not modified (EGL 1.5 section 3.5.6).
    if ((s->window || s->pixmap) && (attribute == EGL_LARGEST_PBUFFER || attribute == EGL_TEXTURE_FORMAT || attribute == EGL_TEXTURE_TARGET
                                     || attribute == EGL_MIPMAP_TEXTURE || attribute == EGL_MIPMAP_LEVEL))
        return ok();
    switch (attribute)
    {
    case EGL_WIDTH: v = s->width; break;
    case EGL_HEIGHT: v = s->height; break;
    case EGL_CONFIG_ID: v = s->config->id; break;
    case EGL_LARGEST_PBUFFER: v = s->largest; break;
    case EGL_TEXTURE_FORMAT:
    case EGL_TEXTURE_TARGET: v = EGL_NO_TEXTURE; break;
    case EGL_MIPMAP_TEXTURE: v = EGL_FALSE; break;
    case EGL_MIPMAP_LEVEL: v = 0; break;
    case EGL_RENDER_BUFFER: v = s->singleBuffer ? EGL_SINGLE_BUFFER : EGL_BACK_BUFFER; break;
    case EGL_SWAP_BEHAVIOR: v = s->swapBehavior; break;
    case EGL_MULTISAMPLE_RESOLVE: v = EGL_MULTISAMPLE_RESOLVE_DEFAULT; break;
    case EGL_HORIZONTAL_RESOLUTION:
    case EGL_VERTICAL_RESOLUTION:
    case EGL_PIXEL_ASPECT_RATIO: v = EGL_UNKNOWN; break;
    case EGL_GL_COLORSPACE: v = s->colorspace; break;
    case 0x3341: case 0x3342: case 0x3343: case 0x3344: case 0x3345: case 0x3346: case 0x3347: case 0x3348: case 0x3349:
    case 0x334A: case 0x3360: case 0x3361: v = s->hdr[hdrSlot(attribute)]; break;
    case 0x3088: v = 0x308B; break; // EGL_ALPHA_FORMAT (EGL_VG_ALPHA_FORMAT): EGL_ALPHA_FORMAT_NONPRE
    case 0x3087: v = 0x3089; break; // EGL_COLORSPACE (EGL_VG_COLORSPACE): EGL_COLORSPACE_sRGB
    case EGL_BUFFER_AGE_EXT:
        // EGL_EXT_buffer_age: only for the current context's draw surface (EGL_BAD_SURFACE otherwise). Swaps copy the
        // back buffer to the front and keep it: one frame old after a swap (0 before the first, and for pbuffers).
        if (!t_state.ctx || t_state.draw != s)
            return fail(EGL_BAD_SURFACE);
        // (Also with EGL_BUFFER_DESTROYED: the back buffer really holds the previous frame.)
        v = s->window && !s->singleBuffer && s->swaps > 0 ? 1 : 0;
        s->ageQueried = true;
        break;
    default: return fail(EGL_BAD_ATTRIBUTE);
    }
    if (value)
        *value = v;
    return ok();
}

EGLAPI EGLBoolean eglSurfaceAttrib(EGLDisplay dpy, EGLSurface surface, EGLint attribute, EGLint value)
{
    EGL_FORWARD(eglSurfaceAttrib, dpy, surface, attribute, value);
    if (!validDisplay(dpy))
        return EGL_FALSE;
    Surface *s = findSurface(surface);
    if (!s)
        return fail(EGL_BAD_SURFACE);
    switch (attribute)
    {
    case EGL_SWAP_BEHAVIOR:
        if (value != EGL_BUFFER_PRESERVED && value != EGL_BUFFER_DESTROYED)
            return fail(EGL_BAD_PARAMETER);
        s->swapBehavior = value;
        return ok();
    case EGL_MIPMAP_LEVEL: return ok();
    case EGL_RENDER_BUFFER:
        // EGL_KHR_mutable_render_buffer: windows of configs with EGL_MUTABLE_RENDER_BUFFER_BIT_KHR switch between back
        // and single (front) buffer rendering (single-buffered windows are presented when flushed).
        if (!s->window || !windowsSupported() || !mutableRenderBuffer(s->config))
            return fail(EGL_BAD_MATCH);
        if (value != EGL_BACK_BUFFER && value != EGL_SINGLE_BUFFER)
            return fail(EGL_BAD_PARAMETER);
        s->singleBuffer = value == EGL_SINGLE_BUFFER;
        return ok();
    case 0x3341: case 0x3342: case 0x3343: case 0x3344: case 0x3345: case 0x3346: case 0x3347: case 0x3348: case 0x3349:
    case 0x334A: case 0x3360: case 0x3361:
        s->hdr[hdrSlot(attribute)] = value;
        return ok();
    case EGL_MULTISAMPLE_RESOLVE:
        if (value != EGL_MULTISAMPLE_RESOLVE_DEFAULT)
            return fail(EGL_BAD_MATCH);
        return ok();
    default: return fail(EGL_BAD_ATTRIBUTE);
    }
}

EGLAPI EGLBoolean eglBindTexImage(EGLDisplay dpy, EGLSurface surface, EGLint buffer)
{
    EGL_FORWARD(eglBindTexImage, dpy, surface, buffer);
    (void)buffer;
    if (!validDisplay(dpy))
        return EGL_FALSE;
    if (!findSurface(surface))
        return fail(EGL_BAD_SURFACE);
    return fail(EGL_BAD_MATCH);
}

EGLAPI EGLBoolean eglReleaseTexImage(EGLDisplay dpy, EGLSurface surface, EGLint buffer)
{
    EGL_FORWARD(eglReleaseTexImage, dpy, surface, buffer);
    return eglBindTexImage(dpy, surface, buffer);
}

EGLAPI EGLBoolean eglBindAPI(EGLenum api)
{
    EGL_FORWARD(eglBindAPI, api);
    if (api != EGL_OPENGL_API && api != EGL_OPENGL_ES_API)
        return fail(EGL_BAD_PARAMETER);
    t_state.api = api;
    return ok();
}

EGLAPI EGLenum eglQueryAPI(void)
{
    EGL_FORWARD0(eglQueryAPI);
    return t_state.api;
}

EGLAPI EGLContext eglCreateContext(EGLDisplay dpy, EGLConfig config, EGLContext share_context, const EGLint *attrib_list)
{
    EGL_FORWARD(eglCreateContext, dpy, config, share_context, attrib_list);
    std::lock_guard<std::mutex> g(g_lock);
    if (!validDisplay(dpy))
        return nullptr;
    const Config *c = findConfig(config);
    if (!c && config != nullptr) // EGL_KHR_no_config_context
        return failv(EGL_BAD_CONFIG, (EGLContext) nullptr);
    if (share_context && !findContext(share_context))
        return failv(EGL_BAD_CONTEXT, (EGLContext) nullptr);
    const EGLenum api = t_state.api;
    int major = 1, minor = 0, profileMask = EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, flags = 0, esMajor = 0;
    bool profileGiven = false;
    if (attrib_list)
        for (const EGLint *a = attrib_list; a[0] != EGL_NONE; a += 2)
        {
            switch (a[0])
            {
            case EGL_CONTEXT_MAJOR_VERSION: major = a[1]; break;
            case EGL_CONTEXT_MINOR_VERSION: minor = a[1]; break;
            case EGL_CONTEXT_FLAGS_KHR:
                if (a[1] & ~7)
                    return failv(EGL_BAD_ATTRIBUTE, (EGLContext) nullptr);
                flags |= a[1];
                break;
            case EGL_CONTEXT_OPENGL_PROFILE_MASK:
                if (api != EGL_OPENGL_API)
                    return failv(EGL_BAD_ATTRIBUTE, (EGLContext) nullptr);
                profileMask  = a[1];
                profileGiven = true;
                break;
            case EGL_CONTEXT_OPENGL_DEBUG:
                if (a[1])
                    flags |= EGL_CONTEXT_OPENGL_DEBUG_BIT_KHR;
                break;
            case EGL_CONTEXT_OPENGL_FORWARD_COMPATIBLE:
                if (a[1])
                    flags |= EGL_CONTEXT_OPENGL_FORWARD_COMPATIBLE_BIT_KHR;
                break;
            case EGL_CONTEXT_OPENGL_ROBUST_ACCESS:
            case EGL_CONTEXT_OPENGL_ROBUST_ACCESS_EXT:
                if (a[1])
                    flags |= EGL_CONTEXT_OPENGL_ROBUST_ACCESS_BIT_KHR;
                break;
            case EGL_CONTEXT_OPENGL_RESET_NOTIFICATION_STRATEGY:
            case EGL_CONTEXT_OPENGL_RESET_NOTIFICATION_STRATEGY_EXT:
                if (a[1] != EGL_NO_RESET_NOTIFICATION && a[1] != EGL_LOSE_CONTEXT_ON_RESET)
                    return failv(EGL_BAD_ATTRIBUTE, (EGLContext) nullptr);
                if (a[1] == EGL_LOSE_CONTEXT_ON_RESET)
                    flags |= 0x10;
                break;
            case EGL_CONTEXT_OPENGL_NO_ERROR_KHR:
                if (a[1])
                    flags |= 0x8;
                break;
            case EGL_CONTEXT_PRIORITY_LEVEL_IMG: break;
            case EGL_CONTEXT_RELEASE_BEHAVIOR_KHR:
                // EGL_KHR_context_flush_control: flush (default) or none when the context is released.
                if (a[1] != EGL_CONTEXT_RELEASE_BEHAVIOR_NONE_KHR && a[1] != EGL_CONTEXT_RELEASE_BEHAVIOR_FLUSH_KHR)
                    return failv(EGL_BAD_ATTRIBUTE, (EGLContext) nullptr);
                if (a[1] == EGL_CONTEXT_RELEASE_BEHAVIOR_NONE_KHR)
                    flags |= 0x20;
                break;
            default: return failv(EGL_BAD_ATTRIBUTE, (EGLContext) nullptr);
            }
        }
    ContextParams p;
    memset(&p, 0, sizeof(p));
    int profile = PROFILE_CORE;
    if (api == EGL_OPENGL_API)
    {
        if (!validGLVersion(major, minor))
            return failv(EGL_BAD_MATCH, (EGLContext) nullptr);
        if (major * 10 + minor >= 32)
        {
            if (profileGiven && !(profileMask & (EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT | EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT)))
                return failv(EGL_BAD_MATCH, (EGLContext) nullptr);
            profile = (profileMask & EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT) ? PROFILE_CORE : PROFILE_COMPAT;
        }
        else if (major == 3 && (flags & EGL_CONTEXT_OPENGL_FORWARD_COMPATIBLE_BIT_KHR))
            // Forward-compatible 3.0 / 3.1: no deprecated functionality (a 4.6 core profile context).
            profile = PROFILE_CORE;
        else
            // A compatibility context. A 3.1 one reports OpenGL 3.1 with GL_ARB_compatibility (the server gets
            // version 3.1): EGL_KHR_create_context allows 3.1 with or without GL_ARB_compatibility, or a later core
            // profile, for a 3.1 request, not a later compatibility profile (dEQP-EGL create_context_ext gl_31 checks
            // the profile mask; Piglit's compat 3.1 tests, through waffle, require GL_ARB_compatibility).
            profile = PROFILE_COMPAT;
        p.api = API_GL;
    }
    else
    {
        if (flags & EGL_CONTEXT_OPENGL_FORWARD_COMPATIBLE_BIT_KHR)
            return failv(EGL_BAD_ATTRIBUTE, (EGLContext) nullptr);
        const bool okv = (major == 1 && minor >= 0 && minor <= 1) || (major == 2 && minor == 0) || (major == 3 && minor >= 0 && minor <= 2);
        if (!okv)
            return failv(EGL_BAD_MATCH, (EGLContext) nullptr);
        esMajor = major;
        if (major == 1)
        {
            // OpenGL ES 1.x: a compatibility profile context (fixed-function pipeline, the 1.x commands).
            p.api   = API_GL;
            profile = PROFILE_COMPAT;
            major   = 4;
            minor   = 6;
        }
        else
        {
            p.api = API_GLES;
            // Every ES 2.0+ context is an OpenGL ES 3.2 context: EGL may return a later version that is backward
            // compatible with the requested one (EGL 1.5 section 3.7.1.1), as Mesa does.
            major = 3;
            minor = 2;
        }
    }
    if (share_context)
    {
        // EGL 1.5 section 3.7.1.5 / EXT_create_context_robustness: the contexts of a share group have one reset
        // notification strategy.
        const Context *sh = findContext(share_context);
        if (sh && (sh->params.flags & 0x10) != (flags & 0x10))
            return failv(EGL_BAD_MATCH, (EGLContext) nullptr);
        flags |= 0x100; // (the server records shared contexts)
    }
    if (c)
    {
        p.red     = c->red;
        p.green   = c->green;
        p.blue    = c->blue;
        p.alpha   = c->alpha;
        p.depth   = c->depth;
        p.stencil = c->stencil;
        p.samples = c->samples;
    }
    else
    {
        p.red = p.green = p.blue = p.alpha = 8;
        p.depth                           = 24;
        p.stencil                         = 8;
    }
    p.major   = major;
    p.minor   = minor;
    p.profile = profile;
    p.flags   = flags;
    Context *k = new Context();
    k->config  = c;
    k->params  = p;
    k->api     = api;
    k->conn    = nullptr;
    k->connectFailed = false;
    k->destroyed     = false;
    k->current       = false;
    k->draw = k->read = nullptr;
    k->surfW = k->surfH = -1;
    k->share = share_context ? findContext(share_context) : nullptr;
    k->group = k->share ? k->share->group : ++g_nextContextGroup;
    k->esMajor = esMajor;
    g_contexts.insert(k);
    // Establish sharing at creation time. A sibling may create objects and die
    // before this context is first made current; its group must still survive.
    if (k->share)
    {
        ContextParams cp = k->params;
        cp.width = cp.height = 0;
        cp.share = shareConnection(k);
        k->conn = cp.share ? connect(cp) : nullptr;
        if (!k->conn)
        {
            g_contexts.erase(k);
            delete k;
            return failv(EGL_BAD_ALLOC, (EGLContext) nullptr);
        }
        k->surfW = k->surfH = 0;
    }
    t_state.error = EGL_SUCCESS;
    return (EGLContext)k;
}

EGLAPI EGLBoolean eglDestroyContext(EGLDisplay dpy, EGLContext ctx)
{
    EGL_FORWARD(eglDestroyContext, dpy, ctx);
    std::lock_guard<std::mutex> g(g_lock);
    if (!validDisplay(dpy))
        return EGL_FALSE;
    Context *k = findContext(ctx);
    if (!k)
        return fail(EGL_BAD_CONTEXT);
    k->destroyed = true;
    if (!k->current)
    {
        disconnect(k->conn);
        forgetContext(k);
        g_contexts.erase(k);
        delete k;
    }
    return ok();
}

EGLAPI EGLBoolean eglMakeCurrent(EGLDisplay dpy, EGLSurface draw, EGLSurface read, EGLContext ctx)
{
    EGL_FORWARD(eglMakeCurrent, dpy, draw, read, ctx);
    std::lock_guard<std::mutex> g(g_lock);
    if (ctx == nullptr && draw == nullptr && read == nullptr)
    {
        // Releasing the current context is allowed on an uninitialized (or any) display.
        if (dpy != (EGLDisplay)&g_display)
            return fail(EGL_BAD_DISPLAY);
        t_state.dpy = nullptr;
        return bind(nullptr, nullptr, nullptr);
    }
    if (!validDisplay(dpy))
        return EGL_FALSE;
    Context *k = findContext(ctx);
    if (!k)
        return fail(ctx ? EGL_BAD_CONTEXT : EGL_BAD_MATCH);
    if (k->current && t_state.ctx != k)
        return fail(EGL_BAD_ACCESS);
    if ((draw == nullptr) != (read == nullptr))
        return fail(EGL_BAD_MATCH);
    Surface *d = nullptr, *r = nullptr;
    if (draw)
    {
        d = findSurface(draw);
        r = findSurface(read);
        if (!d || !r)
            return fail(EGL_BAD_SURFACE);
        if (k->config && (d->config != k->config || r->config != k->config))
        {
            // Compatible configs: same color/depth/stencil/samples layout.
            auto same = [](const Config *a, const Config *b) {
                return a->red == b->red && a->green == b->green && a->blue == b->blue && a->alpha == b->alpha &&
                       a->depth == b->depth && a->stencil == b->stencil && a->samples == b->samples && a->fp == b->fp;
            };
            if (!same(d->config, k->config) || !same(r->config, k->config))
                return fail(EGL_BAD_MATCH);
        }
    }
    if (!k->config && d)
    {
        // A no-config context takes the layout of the first surface it is bound to.
        k->params.red     = d->config->red;
        k->params.green   = d->config->green;
        k->params.blue    = d->config->blue;
        k->params.alpha   = d->config->alpha;
        k->params.depth   = d->config->depth;
        k->params.stencil = d->config->stencil;
        k->params.samples = d->config->samples;
    }
    t_state.dpy = dpy;
    return bind(k, d, r);
}

EGLAPI EGLContext eglGetCurrentContext(void)
{
    EGL_FORWARD0(eglGetCurrentContext);
    return (EGLContext)t_state.ctx;
}

EGLAPI EGLSurface eglGetCurrentSurface(EGLint readdraw)
{
    EGL_FORWARD(eglGetCurrentSurface, readdraw);
    if (readdraw == EGL_DRAW)
        return (EGLSurface)t_state.draw;
    if (readdraw == EGL_READ)
        return (EGLSurface)t_state.read;
    return failv(EGL_BAD_PARAMETER, (EGLSurface) nullptr);
}

EGLAPI EGLDisplay eglGetCurrentDisplay(void)
{
    EGL_FORWARD0(eglGetCurrentDisplay);
    return t_state.ctx ? (EGLDisplay)&g_display : nullptr;
}

EGLAPI EGLBoolean eglQueryContext(EGLDisplay dpy, EGLContext ctx, EGLint attribute, EGLint *value)
{
    EGL_FORWARD(eglQueryContext, dpy, ctx, attribute, value);
    if (!validDisplay(dpy))
        return EGL_FALSE;
    Context *k = findContext(ctx);
    if (!k)
        return fail(EGL_BAD_CONTEXT);
    EGLint v;
    switch (attribute)
    {
    case EGL_CONFIG_ID: v = k->config ? k->config->id : 0; break;
    case EGL_CONTEXT_CLIENT_TYPE: v = (EGLint)k->api; break;
    case EGL_CONTEXT_CLIENT_VERSION: v = k->api == EGL_OPENGL_ES_API && k->esMajor == 1 ? 1 : k->params.major; break;
    case EGL_RENDER_BUFFER: v = k->draw ? (k->draw->singleBuffer ? EGL_SINGLE_BUFFER : EGL_BACK_BUFFER) : EGL_NONE; break;
    default: return fail(EGL_BAD_ATTRIBUTE);
    }
    if (value)
        *value = v;
    return ok();
}

EGLAPI EGLBoolean eglWaitClient(void)
{
    EGL_FORWARD0(eglWaitClient);
    // (glFinish presents pixmap surfaces: onEglFlush; so does this call, the way to wait for the rendering of a pixmap.)
    if (t_state.ctx)
    {
        finish(t_state.ctx->conn);
        onEglFlush(1);
    }
    return ok();
}

EGLAPI EGLBoolean eglWaitGL(void)
{
    EGL_FORWARD0(eglWaitGL);
    return eglWaitClient();
}

EGLAPI EGLBoolean eglWaitNative(EGLint engine)
{
    EGL_FORWARD(eglWaitNative, engine);
    (void)engine;
    return ok();
}

EGLAPI EGLBoolean eglSwapBuffers(EGLDisplay dpy, EGLSurface surface)
{
    EGL_FORWARD(eglSwapBuffers, dpy, surface);
    if (!validDisplay(dpy))
        return EGL_FALSE;
    Surface *s = findSurface(surface);
    if (!s)
        return fail(EGL_BAD_SURFACE);
    Context *k = t_state.ctx;
    if (!k)
        return fail(EGL_BAD_CONTEXT);
    if (k->draw != s)
        return fail(EGL_BAD_SURFACE);
    s->swaps++;
    s->ageQueried = s->damageSet = false;
    if (!s->window)
    {
        // Pbuffers / pixmaps: no visible effect (contents are preserved). A pbuffer's back buffer is copied to its
        // front buffer (as on Mesa; GL_FRONT reads see the swapped frame); pixmaps have one buffer.
        if (s->pixmap)
        {
            flush(k->conn);
            presentPixmap(s, k->conn);
        }
        else
            swapBuffers(k->conn);
        return ok();
    }
    if (s->singleBuffer)
        flush(k->conn);
    else
        swapBuffers(k->conn);
    // X11: the swap interval paces swaps on a 60 Hz virtual refresh (Wayland: the compositor's frame callbacks).
    if (s->platform == EGL_PLATFORM_X11_KHR && s->swapInterval > 0)
    {
        const int64_t period = 16666667LL * s->swapInterval;
        timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        const int64_t now = (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
        if (s->lastSwapNs && now < s->lastSwapNs + period)
        {
            const int64_t t = s->lastSwapNs + period;
            timespec until  = {(time_t)(t / 1000000000LL), (long)(t % 1000000000LL)};
            clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &until, nullptr);
            s->lastSwapNs = t;
        }
        else
            s->lastSwapNs = now;
    }
    presentWindow(s, k->conn, !s->singleBuffer);
    // A resized window: buffers of the new size for the next frame (also when eglQuerySurface saw it first).
    int w, h;
    if (windowSize(s, &w, &h))
        s->width = w, s->height = h;
    if (s->width != s->boundW || s->height != s->boundH)
    {
        bindSurfaces(k->conn, s->surfaceId, s->width, s->height, s->surfaceId, s->width, s->height, false, drawableCfg(s), drawableCfg(s));
        s->boundW = s->width, s->boundH = s->height;
    }
    return ok();
}

// EGL_KHR / EXT_swap_buffers_with_damage: the whole surface is presented (the damage is a hint).
EGLBoolean swapWithDamage(EGLDisplay dpy, EGLSurface surface, const EGLint *rects, EGLint n_rects)
{
    if (!validDisplay(dpy))
        return EGL_FALSE;
    if (!findSurface(surface))
        return fail(EGL_BAD_SURFACE);
    if (n_rects < 0 || (n_rects > 0 && !rects))
        return fail(EGL_BAD_PARAMETER);
    return eglSwapBuffers(dpy, surface);
}

EGLAPI EGLBoolean eglSwapBuffersWithDamageKHR(EGLDisplay dpy, EGLSurface surface, const EGLint *rects, EGLint n_rects)
{
    EGL_FORWARD(eglSwapBuffersWithDamageKHR, dpy, surface, rects, n_rects);
    return swapWithDamage(dpy, surface, rects, n_rects);
}

EGLAPI EGLBoolean eglSwapBuffersWithDamageEXT(EGLDisplay dpy, EGLSurface surface, const EGLint *rects, EGLint n_rects)
{
    EGL_FORWARD(eglSwapBuffersWithDamageEXT, dpy, surface, rects, n_rects);
    return swapWithDamage(dpy, surface, rects, n_rects);
}

// EGL_KHR_partial_update: the damage region is a hint (everything is kept); the errors of the extension.
EGLAPI EGLBoolean eglSetDamageRegionKHR(EGLDisplay dpy, EGLSurface surface, EGLint *rects, EGLint n_rects)
{
    EGL_FORWARD(eglSetDamageRegionKHR, dpy, surface, rects, n_rects);
    if (!validDisplay(dpy))
        return EGL_FALSE;
    Surface *s = findSurface(surface);
    if (!s)
        return fail(EGL_BAD_SURFACE);
    if (!t_state.ctx || t_state.draw != s)
        return fail(EGL_BAD_MATCH);
    if (!s->window || s->singleBuffer || s->swapBehavior == EGL_BUFFER_PRESERVED)
        return fail(EGL_BAD_MATCH);
    if (s->damageSet || !s->ageQueried)
        return fail(EGL_BAD_ACCESS);
    if (n_rects < 0 || (n_rects > 0 && !rects))
        return fail(EGL_BAD_PARAMETER);
    s->damageSet = true;
    return ok();
}

EGLAPI EGLBoolean eglCopyBuffers(EGLDisplay dpy, EGLSurface surface, EGLNativePixmapType target)
{
    EGL_FORWARD(eglCopyBuffers, dpy, surface, target);
    if (!validDisplay(dpy))
        return EGL_FALSE;
    Surface *s = findSurface(surface);
    if (!s)
        return fail(EGL_BAD_SURFACE);
#ifdef WB_HAVE_GLX
    // X11: the color buffer of a window or pbuffer surface into a pixmap (the surface is rendered by the current context).
    if (g_display.platform == EGL_PLATFORM_X11_KHR && target && !s->pixmap)
    {
        ::Display *x = (::Display *)g_display.native;
        ::Window root;
        int px, py;
        unsigned int w = 0, h = 0, bw, depth = 0;
        Status st = 0;
        if (x11TrapErrors(x, [&] { st = XGetGeometry(x, (Drawable)target, &root, &px, &py, &w, &h, &bw, &depth); }) || !st)
            return fail(EGL_BAD_NATIVE_PIXMAP);
        if (!t_state.ctx)
            return fail(EGL_BAD_CURRENT_SURFACE);
        finish(t_state.ctx->conn);
        std::vector<uint8_t> pix;
        int sw = 0, sh = 0;
        if (!readSurface(t_state.ctx->conn, s->surfaceId, false, pix, &sw, &sh))
            return fail(EGL_BAD_SURFACE);
        X11Presenter out;
        out.dpy        = x;
        out.drawable   = (Drawable)target;
        out.depth      = (int)depth;
        out.shmAllowed = false;
        XVisualInfo tmpl;
        tmpl.screen  = DefaultScreen(x);
        tmpl.depth   = (int)depth;
        tmpl.c_class = TrueColor;
        int n = 0;
        XVisualInfo *vi = XGetVisualInfo(x, VisualScreenMask | VisualDepthMask | VisualClassMask, &tmpl, &n);
        out.visual = vi && n ? vi[0].visual : DefaultVisual(x, DefaultScreen(x));
        if (vi)
            XFree(vi);
        const bool put = out.put(pix.data(), sw, sh, 0, 0, (int)std::min<unsigned>((unsigned)sw, w), (int)std::min<unsigned>((unsigned)sh, h));
        out.release();
        if (!put)
            return fail(EGL_BAD_NATIVE_PIXMAP);
        return ok();
    }
#endif
    (void)target;
    return fail(EGL_BAD_NATIVE_PIXMAP);
}

EGLAPI EGLBoolean eglSwapInterval(EGLDisplay dpy, EGLint interval)
{
    EGL_FORWARD(eglSwapInterval, dpy, interval);
    if (!validDisplay(dpy))
        return EGL_FALSE;
    if (!t_state.ctx)
        return fail(EGL_BAD_CONTEXT);
    if (!t_state.draw)
        return fail(EGL_BAD_SURFACE);
    t_state.draw->swapInterval = std::max(0, std::min(interval, 10));
    return ok();
}

EGLAPI EGLBoolean eglReleaseThread(void)
{
    EGL_FORWARD0(eglReleaseThread);
    // Driver initialization can call this from a worker while the creating
    // thread holds g_lock. With no current context there are no shared context
    // or surface references to release, so resetting this thread needs no lock.
    if (!t_state.ctx && !getCurrent())
    {
        t_state = ThreadState{};
        return EGL_TRUE;
    }
    std::lock_guard<std::mutex> g(g_lock);
    bind(nullptr, nullptr, nullptr);
    t_state.api = EGL_OPENGL_ES_API;
    return ok();
}

// --- EGL 1.5 sync objects (fences complete when created: the client waits for the GPU) ---

// Fences are signaled when created (after a glFinish of the current context: every prior command completed);
// reusable syncs (EGL_KHR_reusable_sync) start unsignaled and change with eglSignalSyncKHR.
EGLSync createSync(EGLDisplay dpy, EGLenum type, bool hasAttribs, EGLint badTypeError)
{
    if (!validDisplay(dpy))
        return nullptr;
    if (type != EGL_SYNC_FENCE && type != EGL_SYNC_REUSABLE_KHR)
        return failv(badTypeError, (EGLSync) nullptr);
    if (hasAttribs)
        return failv(EGL_BAD_ATTRIBUTE, (EGLSync) nullptr);
    if (type == EGL_SYNC_FENCE)
    {
        // A fence needs a current context (of a client API supporting fences) on this display.
        if (!t_state.ctx || t_state.dpy != dpy)
            return failv(EGL_BAD_MATCH, (EGLSync) nullptr);
        finish(t_state.ctx->conn);
    }
    std::lock_guard<std::mutex> g(g_lock);
    Sync *s = new Sync{type, type == EGL_SYNC_FENCE ? EGL_SIGNALED : EGL_UNSIGNALED};
    g_syncs.insert(s);
    t_state.error = EGL_SUCCESS;
    return (EGLSync)s;
}

EGLAPI EGLSync eglCreateSync(EGLDisplay dpy, EGLenum type, const EGLAttrib *attrib_list)
{
    EGL_FORWARD(eglCreateSync, dpy, type, attrib_list);
    return createSync(dpy, type, attrib_list && attrib_list[0] != EGL_NONE, EGL_BAD_PARAMETER);
}

EGLAPI EGLSyncKHR eglCreateSyncKHR(EGLDisplay dpy, EGLenum type, const EGLint *attrib_list)
{
    EGL_FORWARD(eglCreateSyncKHR, dpy, type, attrib_list);
    // (EGL_KHR_fence_sync / reusable_sync: an unsupported type is EGL_BAD_ATTRIBUTE.)
    return createSync(dpy, type, attrib_list && attrib_list[0] != EGL_NONE, EGL_BAD_ATTRIBUTE);
}

EGLAPI EGLBoolean eglSignalSyncKHR(EGLDisplay dpy, EGLSyncKHR sync, EGLenum mode)
{
    EGL_FORWARD(eglSignalSyncKHR, dpy, sync, mode);
    if (!validDisplay(dpy))
        return EGL_FALSE;
    std::lock_guard<std::mutex> g(g_lock);
    Sync *s = (Sync *)sync;
    if (!g_syncs.count(s))
        return fail(EGL_BAD_PARAMETER);
    if (s->type != EGL_SYNC_REUSABLE_KHR)
        return fail(EGL_BAD_MATCH);
    if (mode != EGL_SIGNALED && mode != EGL_UNSIGNALED)
        return fail(EGL_BAD_PARAMETER);
    s->status = (EGLint)mode;
    g_syncCv.notify_all();
    return ok();
}

EGLAPI EGLBoolean eglDestroySync(EGLDisplay dpy, EGLSync sync)
{
    EGL_FORWARD(eglDestroySync, dpy, sync);
    if (!validDisplay(dpy))
        return EGL_FALSE;
    std::lock_guard<std::mutex> g(g_lock);
    Sync *s = (Sync *)sync;
    if (!g_syncs.count(s))
        return fail(EGL_BAD_PARAMETER);
    g_syncs.erase(s);
    delete s;
    g_syncCv.notify_all();
    return ok();
}

EGLAPI EGLBoolean eglDestroySyncKHR(EGLDisplay dpy, EGLSyncKHR sync)
{
    EGL_FORWARD(eglDestroySyncKHR, dpy, sync);
    return eglDestroySync(dpy, sync);
}

EGLAPI EGLint eglClientWaitSync(EGLDisplay dpy, EGLSync sync, EGLint flags, EGLTime timeout)
{
    EGL_FORWARD(eglClientWaitSync, dpy, sync, flags, timeout);
    if (!validDisplay(dpy))
        return EGL_FALSE;
    std::unique_lock<std::mutex> g(g_lock);
    Sync *s = (Sync *)sync;
    if (!g_syncs.count(s))
        return fail(EGL_BAD_PARAMETER);
    if (flags & ~EGL_SYNC_FLUSH_COMMANDS_BIT)
        return fail(EGL_BAD_PARAMETER);
    if (s->status != EGL_SIGNALED && (flags & EGL_SYNC_FLUSH_COMMANDS_BIT) && t_state.ctx)
        flush(t_state.ctx->conn);
    if (s->status != EGL_SIGNALED && timeout > 0)
    {
        auto signaled = [&] { return !g_syncs.count(s) || s->status == EGL_SIGNALED; };
        if (timeout == EGL_FOREVER)
            g_syncCv.wait(g, signaled);
        else
            g_syncCv.wait_for(g, std::chrono::nanoseconds((int64_t)std::min<EGLTime>(timeout, (EGLTime)INT64_MAX)), signaled);
    }
    t_state.error = EGL_SUCCESS;
    // (A sync destroyed while waited on releases the waiter: condition satisfied.)
    return !g_syncs.count(s) || s->status == EGL_SIGNALED ? EGL_CONDITION_SATISFIED : EGL_TIMEOUT_EXPIRED;
}

EGLAPI EGLint eglClientWaitSyncKHR(EGLDisplay dpy, EGLSyncKHR sync, EGLint flags, EGLTime timeout)
{
    EGL_FORWARD(eglClientWaitSyncKHR, dpy, sync, flags, timeout);
    return eglClientWaitSync(dpy, sync, flags, timeout);
}

EGLAPI EGLBoolean eglWaitSync(EGLDisplay dpy, EGLSync sync, EGLint flags)
{
    EGL_FORWARD(eglWaitSync, dpy, sync, flags);
    if (!validDisplay(dpy))
        return EGL_FALSE;
    if (flags)
        return fail(EGL_BAD_PARAMETER);
    std::lock_guard<std::mutex> g(g_lock);
    if (!g_syncs.count((Sync *)sync))
        return fail(EGL_BAD_PARAMETER);
    // (EGL_KHR_wait_sync: server waits apply to fences only.)
    if (((Sync *)sync)->type != EGL_SYNC_FENCE)
        return fail(EGL_BAD_MATCH);
    if (!t_state.ctx)
        return fail(EGL_BAD_MATCH);
    return ok();
}

EGLAPI EGLint eglWaitSyncKHR(EGLDisplay dpy, EGLSyncKHR sync, EGLint flags)
{
    EGL_FORWARD(eglWaitSyncKHR, dpy, sync, flags);
    return eglWaitSync(dpy, sync, flags) ? EGL_TRUE : EGL_FALSE;
}

EGLAPI EGLBoolean eglGetSyncAttrib(EGLDisplay dpy, EGLSync sync, EGLint attribute, EGLAttrib *value)
{
    EGL_FORWARD(eglGetSyncAttrib, dpy, sync, attribute, value);
    if (!validDisplay(dpy))
        return EGL_FALSE;
    std::lock_guard<std::mutex> g(g_lock);
    Sync *s = (Sync *)sync;
    if (!g_syncs.count(s))
        return fail(EGL_BAD_PARAMETER);
    if (!value)
        return fail(EGL_BAD_PARAMETER);
    switch (attribute)
    {
    case EGL_SYNC_TYPE: *value = s->type; break;
    case EGL_SYNC_STATUS: *value = s->status; break;
    case EGL_SYNC_CONDITION:
        if (s->type != EGL_SYNC_FENCE)
            return fail(EGL_BAD_ATTRIBUTE);
        *value = EGL_SYNC_PRIOR_COMMANDS_COMPLETE;
        break;
    default: return fail(EGL_BAD_ATTRIBUTE);
    }
    return ok();
}

EGLAPI EGLBoolean eglGetSyncAttribKHR(EGLDisplay dpy, EGLSyncKHR sync, EGLint attribute, EGLint *value)
{
    EGL_FORWARD(eglGetSyncAttribKHR, dpy, sync, attribute, value);
    EGLAttrib v = 0;
    if (!eglGetSyncAttrib(dpy, sync, attribute, &v))
        return EGL_FALSE;
    if (value)
        *value = (EGLint)v;
    return EGL_TRUE;
}

// --- EGL images (EGL_KHR_image_base, EGL_KHR_gl_texture_2D_image / _cubemap_image / _renderbuffer_image) ---
// The image lives on the server (shared by every context of the process); its handle is the EGLImage value.

#define EGL_GL_TEXTURE_2D 0x30B1
#define EGL_GL_TEXTURE_CUBE_MAP_POSITIVE_X 0x30B3
#define EGL_GL_TEXTURE_CUBE_MAP_NEGATIVE_Z 0x30B8
#define EGL_GL_RENDERBUFFER 0x30B9
#define EGL_GL_TEXTURE_LEVEL 0x30BC
#define EGL_GL_TEXTURE_ZOFFSET 0x30BD
#define EGL_IMAGE_PRESERVED 0x30D2

namespace
{
EGLImage createImage(EGLDisplay dpy, EGLContext ctx, EGLenum target, EGLClientBuffer buffer, const EGLAttrib *attribs)
{
    std::unique_lock<std::mutex> g(g_lock);
    if (!validDisplay(dpy))
        return nullptr;
    Context *k = ctx ? findContext(ctx) : nullptr;
    if (ctx && !k)
        return failv(EGL_BAD_CONTEXT, (EGLImage) nullptr);
    const bool glTarget = target == EGL_GL_TEXTURE_2D || target == EGL_GL_RENDERBUFFER ||
                          (target >= EGL_GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= EGL_GL_TEXTURE_CUBE_MAP_NEGATIVE_Z);
    if (!glTarget)
        return failv(EGL_BAD_PARAMETER, (EGLImage) nullptr);
    // (GL sources need the client API context that owns them.)
    if (!k)
        return failv(EGL_BAD_CONTEXT, (EGLImage) nullptr);
    EGLAttrib level = 0;
    if (attribs)
        for (const EGLAttrib *a = attribs; a[0] != EGL_NONE; a += 2)
        {
            switch (a[0])
            {
            case EGL_GL_TEXTURE_LEVEL: level = a[1]; break;
            case EGL_IMAGE_PRESERVED: break; // (contents are always preserved)
            case EGL_GL_TEXTURE_ZOFFSET: break;
            default: return failv(EGL_BAD_PARAMETER, (EGLImage) nullptr);
            }
        }
    if (target == EGL_GL_RENDERBUFFER && level != 0)
        return failv(EGL_BAD_PARAMETER, (EGLImage) nullptr);
    if (!buffer)
        return failv(EGL_BAD_PARAMETER, (EGLImage) nullptr);
    if (!k->conn)
        return failv(EGL_BAD_PARAMETER, (EGLImage) nullptr); // (never current: it has no objects)
    // Sent on this thread's context (or the source context when none is current here).
    Connection *via = t_state.ctx && t_state.ctx->conn ? t_state.ctx->conn : k->conn;
    const int64_t r = eglImageOp(via, 1, k->conn, target, (unsigned)(uintptr_t)buffer, (int)level);
    if (r <= 0)
        return failv(r < 0 ? (EGLint)-r : EGL_BAD_PARAMETER, (EGLImage) nullptr);
    g_images.insert((intptr_t)r);
    t_state.error = EGL_SUCCESS;
    return (EGLImage)(intptr_t)r;
}

EGLBoolean destroyImage(EGLDisplay dpy, EGLImage image)
{
    std::unique_lock<std::mutex> g(g_lock);
    if (!validDisplay(dpy))
        return EGL_FALSE;
    if (!g_images.count((intptr_t)image))
        return fail(EGL_BAD_PARAMETER);
    g_images.erase((intptr_t)image);
    Connection *via = t_state.ctx && t_state.ctx->conn ? t_state.ctx->conn : nullptr;
    if (!via)
        for (Context *c : g_contexts)
            if (c->conn && !c->current)
            {
                via = c->conn;
                break;
            }
    if (via)
        eglImageOp(via, 2, nullptr, 0, (unsigned)(intptr_t)image, 0);
    return ok();
}
} // namespace

EGLAPI EGLImage eglCreateImage(EGLDisplay dpy, EGLContext ctx, EGLenum target, EGLClientBuffer buffer, const EGLAttrib *attrib_list)
{
    EGL_FORWARD(eglCreateImage, dpy, ctx, target, buffer, attrib_list);
    return createImage(dpy, ctx, target, buffer, attrib_list);
}

EGLAPI EGLImage eglCreateImageKHR(EGLDisplay dpy, EGLContext ctx, EGLenum target, EGLClientBuffer buffer, const EGLint *attrib_list)
{
    EGL_FORWARD(eglCreateImageKHR, dpy, ctx, target, buffer, attrib_list);
    std::vector<EGLAttrib> a;
    if (attrib_list)
    {
        for (const EGLint *p = attrib_list; *p != EGL_NONE; p += 2)
        {
            a.push_back(p[0]);
            a.push_back(p[1]);
        }
        a.push_back(EGL_NONE);
    }
    return createImage(dpy, ctx, target, buffer, attrib_list ? a.data() : nullptr);
}

EGLAPI EGLBoolean eglDestroyImage(EGLDisplay dpy, EGLImage image)
{
    EGL_FORWARD(eglDestroyImage, dpy, image);
    return destroyImage(dpy, image);
}

EGLAPI EGLBoolean eglDestroyImageKHR(EGLDisplay dpy, EGLImage image)
{
    EGL_FORWARD(eglDestroyImageKHR, dpy, image);
    return destroyImage(dpy, image);
}

// --- EGL_EXT_device_base ---

EGLAPI EGLBoolean eglQueryDevicesEXT(EGLint max_devices, EGLDeviceEXT *devices, EGLint *num_devices)
{
    EGL_FORWARD(eglQueryDevicesEXT, max_devices, devices, num_devices);
    if (!num_devices || (devices && max_devices <= 0))
        return fail(EGL_BAD_PARAMETER);
    if (devices)
        devices[0] = (EGLDeviceEXT)&g_device;
    *num_devices = 1;
    return ok();
}

EGLAPI const char *eglQueryDeviceStringEXT(EGLDeviceEXT device, EGLint name)
{
    EGL_FORWARD(eglQueryDeviceStringEXT, device, name);
    if (device != (EGLDeviceEXT)&g_device)
        return failv(EGL_BAD_PARAMETER, (const char *)nullptr); // EGL_BAD_DEVICE_EXT is not in all headers
    if (name == EGL_EXTENSIONS)
    {
        t_state.error = EGL_SUCCESS;
        return "";
    }
    return failv(EGL_BAD_PARAMETER, (const char *)nullptr);
}

EGLAPI EGLBoolean eglQueryDeviceAttribEXT(EGLDeviceEXT device, EGLint attribute, EGLAttrib *value)
{
    EGL_FORWARD(eglQueryDeviceAttribEXT, device, attribute, value);
    (void)value;
    if (device != (EGLDeviceEXT)&g_device)
        return fail(EGL_BAD_PARAMETER);
    (void)attribute;
    return fail(EGL_BAD_ATTRIBUTE);
}

EGLAPI EGLBoolean eglQueryDisplayAttribEXT(EGLDisplay dpy, EGLint attribute, EGLAttrib *value)
{
    EGL_FORWARD(eglQueryDisplayAttribEXT, dpy, attribute, value);
    if (!validDisplay(dpy))
        return EGL_FALSE;
    if (attribute != EGL_DEVICE_EXT)
        return fail(EGL_BAD_ATTRIBUTE);
    if (value)
        *value = (EGLAttrib)&g_device;
    return ok();
}

// EGL_KHR_debug (client extension): message enables and the callback are kept and queryable; no messages are generated.
namespace
{
struct EglDebug
{
    void *callback = nullptr;
    bool enabled[4] = {true, true, false, false}; // critical, error, warn, info (the defaults of the extension)
};
EglDebug g_debug;
} // namespace

EGLAPI EGLint eglDebugMessageControlKHR(void *callback, const EGLAttrib *attrib_list)
{
    EGL_FORWARD(eglDebugMessageControlKHR, callback, attrib_list);
    std::lock_guard<std::mutex> g(g_lock);
    bool enabled[4] = {g_debug.enabled[0], g_debug.enabled[1], g_debug.enabled[2], g_debug.enabled[3]};
    if (attrib_list)
        for (const EGLAttrib *a = attrib_list; a[0] != EGL_NONE; a += 2)
        {
            if (a[0] < 0x33B9 || a[0] > 0x33BC || (a[1] != EGL_TRUE && a[1] != EGL_FALSE))
            {
                fail(EGL_BAD_ATTRIBUTE);
                return EGL_BAD_ATTRIBUTE;
            }
            enabled[a[0] - 0x33B9] = a[1] == EGL_TRUE;
        }
    for (int i = 0; i < 4; i++)
        g_debug.enabled[i] = enabled[i];
    g_debug.callback = callback;
    t_state.error    = EGL_SUCCESS;
    return EGL_SUCCESS;
}

EGLAPI EGLBoolean eglQueryDebugKHR(EGLint attribute, EGLAttrib *value)
{
    EGL_FORWARD(eglQueryDebugKHR, attribute, value);
    std::lock_guard<std::mutex> g(g_lock);
    if (!value)
        return fail(EGL_BAD_PARAMETER);
    if (attribute == 0x33B8) // EGL_DEBUG_CALLBACK_KHR
        *value = (EGLAttrib)g_debug.callback;
    else if (attribute >= 0x33B9 && attribute <= 0x33BC)
        *value = g_debug.enabled[attribute - 0x33B9] ? EGL_TRUE : EGL_FALSE;
    else
        return fail(EGL_BAD_ATTRIBUTE);
    return ok();
}

EGLAPI EGLint eglLabelObjectKHR(EGLDisplay dpy, EGLenum objectType, EGLObjectKHR object, EGLLabelKHR label)
{
    EGL_FORWARD(eglLabelObjectKHR, dpy, objectType, object, label);
    (void)label;
    // The label is accepted for any known object type and discarded (no debug messages carry it).
    if (objectType < 0x33B0 /* EGL_OBJECT_THREAD_KHR */ || objectType > 0x33B6 /* EGL_OBJECT_STREAM_KHR */)
        return EGL_BAD_PARAMETER;
    if (objectType != 0x33B0 && dpy != (EGLDisplay)&g_display)
        return EGL_BAD_DISPLAY;
    return EGL_SUCCESS;
}

EGLAPI EGLproc eglGetProcAddress(const char *procname)
{
    EGL_FORWARD(eglGetProcAddress, procname);
    if (!procname)
        return nullptr;
    if (procname[0] == 'e' && procname[1] == 'g' && procname[2] == 'l')
        return eglProc(procname);
    return lookup(procname);
}

#ifndef WB_HAVE_GLX
// Programs linked against libGL may look GL functions up through GLX (glx.cpp when built with X11).
extern "C" WB_EXPORT EGLproc glXGetProcAddressARB(const unsigned char *procname)
{
    return procname ? lookup((const char *)procname) : nullptr;
}

extern "C" WB_EXPORT EGLproc glXGetProcAddress(const unsigned char *procname)
{
    return glXGetProcAddressARB(procname);
}
#endif

namespace
{
EGLproc eglProc(const char *name)
{
#define E(f) {#f, (EGLproc)f}
    static const struct
    {
        const char *name;
        EGLproc fn;
    } table[] = {
        E(eglGetError), E(eglGetDisplay), E(eglGetPlatformDisplay), E(eglGetPlatformDisplayEXT), E(eglInitialize),
        E(eglTerminate), E(eglQueryString), E(eglGetConfigs), E(eglChooseConfig), E(eglGetConfigAttrib),
        E(eglCreatePbufferSurface), E(eglCreateWindowSurface), E(eglCreatePlatformWindowSurface),
        E(eglCreatePlatformWindowSurfaceEXT), E(eglCreatePixmapSurface), E(eglCreatePlatformPixmapSurface),
        E(eglCreatePlatformPixmapSurfaceEXT), E(eglCreatePbufferFromClientBuffer), E(eglDestroySurface), E(eglQuerySurface),
        E(eglSurfaceAttrib), E(eglBindTexImage), E(eglReleaseTexImage), E(eglBindAPI), E(eglQueryAPI), E(eglCreateContext),
        E(eglDestroyContext), E(eglMakeCurrent), E(eglGetCurrentContext), E(eglGetCurrentSurface), E(eglGetCurrentDisplay),
        E(eglQueryContext), E(eglWaitClient), E(eglWaitGL), E(eglWaitNative), E(eglSwapBuffers), E(eglCopyBuffers),
        E(eglSwapInterval), E(eglReleaseThread), E(eglCreateSync), E(eglCreateSyncKHR), E(eglDestroySync), E(eglSignalSyncKHR),
        E(eglSwapBuffersWithDamageKHR), E(eglSwapBuffersWithDamageEXT), E(eglSetDamageRegionKHR), E(eglWaitSyncKHR),
        E(eglDestroySyncKHR), E(eglClientWaitSync), E(eglClientWaitSyncKHR), E(eglWaitSync), E(eglGetSyncAttrib),
        E(eglGetSyncAttribKHR), E(eglCreateImage), E(eglDestroyImage), E(eglCreateImageKHR), E(eglDestroyImageKHR), E(eglQueryDevicesEXT), E(eglQueryDeviceStringEXT),
        E(eglQueryDeviceAttribEXT), E(eglQueryDisplayAttribEXT), E(eglGetProcAddress), E(eglDebugMessageControlKHR),
        E(eglQueryDebugKHR), E(eglLabelObjectKHR),
    };
#undef E
    for (const auto &e : table)
        if (strcmp(e.name, name) == 0)
            return e.fn;
    return nullptr;
}
} // namespace
