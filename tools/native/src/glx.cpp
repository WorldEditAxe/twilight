/*-------------------------------------------------------------------------
 * twilight native shim: GLX 1.4 front end (client-side GLX, like Mesa's Xlib driver).
 *
 * The X server's GLX extension is not used: contexts are twilight GL46 contexts
 * (one connection each, see bridge.cpp) and drawables are twilight surfaces shared by
 * the contexts of the process. Presentation reads the front buffer back after
 * glXSwapBuffers (and after glFlush / glFinish for single-buffered windows and pixmaps)
 * and draws it into the X window or pixmap with XShmPutImage (MIT-SHM) or XPutImage.
 *
 * FBConfigs: RGB(A)8 with depth/stencil none, D24, D24S8, 0 / 4 / 2 / 8 / 16 / 32 samples, single or
 * double buffered, with or without a 16-bit accumulation buffer, each attached to a
 * 24-bit TrueColor visual of the screen (distinct visuals when the server has enough).
 * Errors the GLX protocol would raise (BadMatch, GLXBadContext, ...) are delivered to
 * the application's X error handler with the codes of the server's GLX extension.
 *-------------------------------------------------------------------------*/

#include "bridge.h"
#include "present.h"

#include <X11/Xlib.h>
#include <X11/Xlibint.h>
#include <X11/Xproto.h>
#include <X11/Xatom.h>
#include <X11/Xutil.h>
#include <X11/extensions/XShm.h>
#include <X11/Xlib-xcb.h>
#include <xcb/xcb.h>
#undef min
#undef max
#include <sys/ipc.h>
#include <sys/shm.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <cerrno>
#include <pthread.h>
#include <time.h>
#include <unistd.h>

using namespace wgpunative;

typedef XID GLXDrawable;
typedef XID GLXPixmap;
typedef XID GLXWindow;
typedef XID GLXPbuffer;
typedef XID GLXContextID;
typedef unsigned char GLubyte;
typedef unsigned int GLenum;
typedef int GLint;
typedef unsigned int GLuint;
typedef void (*GLXproc)(void);

#define GLXAPI extern "C" WB_EXPORT

// --- GLX tokens ---
#define GLX_USE_GL 1
#define GLX_BUFFER_SIZE 2
#define GLX_LEVEL 3
#define GLX_RGBA 4
#define GLX_DOUBLEBUFFER 5
#define GLX_STEREO 6
#define GLX_AUX_BUFFERS 7
#define GLX_RED_SIZE 8
#define GLX_GREEN_SIZE 9
#define GLX_BLUE_SIZE 10
#define GLX_ALPHA_SIZE 11
#define GLX_DEPTH_SIZE 12
#define GLX_STENCIL_SIZE 13
#define GLX_ACCUM_RED_SIZE 14
#define GLX_ACCUM_GREEN_SIZE 15
#define GLX_ACCUM_BLUE_SIZE 16
#define GLX_ACCUM_ALPHA_SIZE 17
#define GLX_BAD_SCREEN 1
#define GLX_BAD_ATTRIBUTE 2
#define GLX_NO_EXTENSION 3
#define GLX_BAD_VISUAL 4
#define GLX_BAD_CONTEXT 5
#define GLX_BAD_VALUE 6
#define GLX_BAD_ENUM 7
#define GLX_VENDOR 1
#define GLX_VERSION 2
#define GLX_EXTENSIONS 3
#define GLX_CONFIG_CAVEAT 0x20
#define GLX_DONT_CARE 0xFFFFFFFF
#define GLX_X_VISUAL_TYPE 0x22
#define GLX_TRANSPARENT_TYPE 0x23
#define GLX_TRANSPARENT_INDEX_VALUE 0x24
#define GLX_TRANSPARENT_RED_VALUE 0x25
#define GLX_TRANSPARENT_GREEN_VALUE 0x26
#define GLX_TRANSPARENT_BLUE_VALUE 0x27
#define GLX_TRANSPARENT_ALPHA_VALUE 0x28
#define GLX_WINDOW_BIT 0x00000001
#define GLX_PIXMAP_BIT 0x00000002
#define GLX_PBUFFER_BIT 0x00000004
#define GLX_NONE 0x8000
#define GLX_SLOW_CONFIG 0x8001
#define GLX_TRUE_COLOR 0x8002
#define GLX_DIRECT_COLOR 0x8003
#define GLX_PSEUDO_COLOR 0x8004
#define GLX_STATIC_COLOR 0x8005
#define GLX_GRAY_SCALE 0x8006
#define GLX_STATIC_GRAY 0x8007
#define GLX_TRANSPARENT_RGB 0x8008
#define GLX_TRANSPARENT_INDEX 0x8009
#define GLX_SHARE_CONTEXT_EXT 0x800A
#define GLX_VISUAL_ID 0x800B
#define GLX_SCREEN 0x800C
#define GLX_NON_CONFORMANT_CONFIG 0x800D
#define GLX_DRAWABLE_TYPE 0x8010
#define GLX_RENDER_TYPE 0x8011
#define GLX_X_RENDERABLE 0x8012
#define GLX_FBCONFIG_ID 0x8013
#define GLX_RGBA_TYPE 0x8014
#define GLX_COLOR_INDEX_TYPE 0x8015
#define GLX_MAX_PBUFFER_WIDTH 0x8016
#define GLX_MAX_PBUFFER_HEIGHT 0x8017
#define GLX_MAX_PBUFFER_PIXELS 0x8018
#define GLX_PRESERVED_CONTENTS 0x801B
#define GLX_LARGEST_PBUFFER 0x801C
#define GLX_WIDTH 0x801D
#define GLX_HEIGHT 0x801E
#define GLX_EVENT_MASK 0x801F
#define GLX_DAMAGED 0x8020
#define GLX_SAVED 0x8021
#define GLX_WINDOW 0x8022
#define GLX_PBUFFER 0x8023
#define GLX_PBUFFER_HEIGHT 0x8040
#define GLX_PBUFFER_WIDTH 0x8041
#define GLX_RGBA_BIT 0x00000001
#define GLX_COLOR_INDEX_BIT 0x00000002
#define GLX_PBUFFER_CLOBBER_MASK 0x08000000
#define GLX_SAMPLE_BUFFERS 100000
#define GLX_SAMPLES 100001
#define GLX_CONTEXT_DEBUG_BIT_ARB 0x0001
#define GLX_CONTEXT_FORWARD_COMPATIBLE_BIT_ARB 0x0002
#define GLX_CONTEXT_ROBUST_ACCESS_BIT_ARB 0x0004
#define GLX_CONTEXT_RESET_ISOLATION_BIT_ARB 0x0008
#define GLX_CONTEXT_MAJOR_VERSION_ARB 0x2091
#define GLX_CONTEXT_MINOR_VERSION_ARB 0x2092
#define GLX_CONTEXT_FLAGS_ARB 0x2094
#define GLX_CONTEXT_RELEASE_BEHAVIOR_ARB 0x2097
#define GLX_CONTEXT_RELEASE_BEHAVIOR_NONE_ARB 0
#define GLX_CONTEXT_RELEASE_BEHAVIOR_FLUSH_ARB 0x2098
#define GLX_CONTEXT_PROFILE_MASK_ARB 0x9126
#define GLX_CONTEXT_CORE_PROFILE_BIT_ARB 0x0001
#define GLX_CONTEXT_COMPATIBILITY_PROFILE_BIT_ARB 0x0002
#define GLX_CONTEXT_ES_PROFILE_BIT_EXT 0x0004
#define GLX_LOSE_CONTEXT_ON_RESET_ARB 0x8252
#define GLX_CONTEXT_RESET_NOTIFICATION_STRATEGY_ARB 0x8256
#define GLX_NO_RESET_NOTIFICATION_ARB 0x8261
#define GLX_CONTEXT_OPENGL_NO_ERROR_ARB 0x31B3
#define GLX_FRAMEBUFFER_SRGB_CAPABLE_ARB 0x20B2
#define GLX_TEXTURE_1D_BIT_EXT 0x00000001
#define GLX_TEXTURE_2D_BIT_EXT 0x00000002
#define GLX_TEXTURE_RECTANGLE_BIT_EXT 0x00000004
#define GLX_BIND_TO_TEXTURE_RGB_EXT 0x20D0
#define GLX_BIND_TO_TEXTURE_RGBA_EXT 0x20D1
#define GLX_BIND_TO_MIPMAP_TEXTURE_EXT 0x20D2
#define GLX_BIND_TO_TEXTURE_TARGETS_EXT 0x20D3
#define GLX_Y_INVERTED_EXT 0x20D4
#define GLX_TEXTURE_FORMAT_EXT 0x20D5
#define GLX_TEXTURE_TARGET_EXT 0x20D6
#define GLX_MIPMAP_TEXTURE_EXT 0x20D7
#define GLX_TEXTURE_FORMAT_NONE_EXT 0x20D8
#define GLX_TEXTURE_FORMAT_RGB_EXT 0x20D9
#define GLX_TEXTURE_FORMAT_RGBA_EXT 0x20DA
#define GLX_TEXTURE_1D_EXT 0x20DB
#define GLX_TEXTURE_2D_EXT 0x20DC
#define GLX_TEXTURE_RECTANGLE_EXT 0x20DD
#define GLX_FRONT_LEFT_EXT 0x20DE
#define GLX_FRONT_RIGHT_EXT 0x20DF
#define GLX_BACK_LEFT_EXT 0x20E0
#define GLX_BACK_RIGHT_EXT 0x20E1
#define GLX_SWAP_INTERVAL_EXT 0x20F1
#define GLX_MAX_SWAP_INTERVAL_EXT 0x20F2
#define GLX_LATE_SWAPS_TEAR_EXT 0x20F3
#define GLX_BACK_BUFFER_AGE_EXT 0x20F4
#define GLX_BUFFER_SWAP_COMPLETE_INTEL_MASK 0x04000000
#define GLX_EXCHANGE_COMPLETE_INTEL 0x8180
#define GLX_COPY_COMPLETE_INTEL 0x8181
#define GLX_FLIP_COMPLETE_INTEL 0x8182
#define GLX_SWAP_METHOD_OML 0x8060
#define GLX_SWAP_EXCHANGE_OML 0x8061
#define GLX_SWAP_COPY_OML 0x8062
#define GLX_SWAP_UNDEFINED_OML 0x8063
#define GLX_RENDERER_VENDOR_ID_MESA 0x8183
#define GLX_RENDERER_DEVICE_ID_MESA 0x8184
#define GLX_RENDERER_VERSION_MESA 0x8185
#define GLX_RENDERER_ACCELERATED_MESA 0x8186
#define GLX_RENDERER_VIDEO_MEMORY_MESA 0x8187
#define GLX_RENDERER_UNIFIED_MEMORY_ARCHITECTURE_MESA 0x8188
#define GLX_RENDERER_PREFERRED_PROFILE_MESA 0x8189
#define GLX_RENDERER_OPENGL_CORE_PROFILE_VERSION_MESA 0x818A
#define GLX_RENDERER_OPENGL_COMPATIBILITY_PROFILE_VERSION_MESA 0x818B
#define GLX_RENDERER_OPENGL_ES_PROFILE_VERSION_MESA 0x818C
#define GLX_RENDERER_OPENGL_ES2_PROFILE_VERSION_MESA 0x818D

// GLX errors (offsets from the extension's first error) and events (from its first event).
#define GLXBadContext 0
#define GLXBadContextState 1
#define GLXBadDrawable 2
#define GLXBadPixmap 3
#define GLXBadContextTag 4
#define GLXBadCurrentWindow 5
#define GLXBadRenderRequest 6
#define GLXBadLargeRequest 7
#define GLXUnsupportedPrivateRequest 8
#define GLXBadFBConfig 9
#define GLXBadPbuffer 10
#define GLXBadCurrentDrawable 11
#define GLXBadWindow 12
#define GLXBadProfileARB 13
#define GLX_PbufferClobber 0
#define GLX_BufferSwapComplete 1

// GLX protocol minor opcodes (reported in the errors).
#define X_GLXCreateContext 3
#define X_GLXDestroyContext 4
#define X_GLXMakeCurrent 5
#define X_GLXIsDirect 6
#define X_GLXQueryVersion 7
#define X_GLXWaitGL 8
#define X_GLXWaitX 9
#define X_GLXCopyContext 10
#define X_GLXSwapBuffers 11
#define X_GLXUseXFont 12
#define X_GLXCreateGLXPixmap 13
#define X_GLXDestroyGLXPixmap 15
#define X_GLXCreatePixmap 22
#define X_GLXDestroyPixmap 23
#define X_GLXCreateNewContext 24
#define X_GLXQueryContext 25
#define X_GLXMakeContextCurrent 26
#define X_GLXCreatePbuffer 27
#define X_GLXDestroyPbuffer 28
#define X_GLXGetDrawableAttributes 29
#define X_GLXChangeDrawableAttributes 30
#define X_GLXCreateWindow 31
#define X_GLXDestroyWindow 32
#define X_GLXCreateContextAttribsARB 34
#define X_GLXvop_BindTexImageEXT 1330

namespace
{

struct FBConfig
{
    int id;
    int screen;
    VisualID visualid;
    int visualDepth;
    int red, green, blue, alpha, depth, stencil, samples, accum;
    bool doubleBuffer;
    bool exchange; // GLX_SWAP_EXCHANGE_OML (else copy)
    bool srgb;
    XVisualInfo vinfo;
};

struct ScreenInfo
{
    std::vector<FBConfig *> configs; // in preference order
};

struct DisplayInfo
{
    Display *dpy;
    int majorOpcode, eventBase, errorBase;
    bool shm;
    std::vector<ScreenInfo> screens;
    XExtCodes *codes;
};

enum DrawableKind
{
    DRAW_WINDOW,    // an X window used directly (glXMakeCurrent) or a GLXWindow
    DRAW_PIXMAP,    // a GLX pixmap
    DRAW_PBUFFER
};


struct GLXDraw
{
    GLXDrawable id;       // the GLX name (X window id for plain windows)
    DrawableKind kind;
    bool glxWindow;       // created with glXCreateWindow
    Display *dpy;
    int screen;
    Drawable native;      // the X window / pixmap (None for pbuffers)
    const FBConfig *config;
    int width, height;
    int surfW = 0, surfH = 0; // size the surface was last bound with (a query may see a resize first)
    int surfaceId;        // twilight surface
    bool destroyed = false;
    bool nativeGone = false;
    int bound = 0;        // contexts bound to it (draw or read)
    unsigned long eventMask = 0;
    int swapInterval = 1;
    int64_t sbc = 0;       // swap buffer count
    int64_t lastSwapMsc = 0; // refresh of the last swap
    int64_t lastSwapUst = 0;
    bool preserved = true;
    bool largest = false;
    int texFormat = GLX_TEXTURE_FORMAT_NONE_EXT;
    int texTarget = GLX_NONE;
    bool mipmap = false;
    bool pixmapLoaded = false; // the X pixmap contents were copied to the surface
    bool dirty = false;        // rendered since the last presentation (front buffer drawing, pixmaps)
    X11Presenter presenter;
    Connection *lastConn = nullptr; // a context that was bound to it (presentation without a current context)
};

struct GLXCtx
{
    Display *dpy;
    int screen;
    const FBConfig *config;
    ContextParams params;
    Connection *conn = nullptr;
    GLXCtx *share = nullptr;
    int renderType = GLX_RGBA_TYPE;
    GLXContextID xid = 0;
    bool destroyed = false;
    bool current = false;
    bool everBound = false;
    bool releaseFlush = true;
    GLXDraw *draw = nullptr, *read = nullptr;
    // GLX_EXT_import_context: an "indirect" context (created with direct = False) is published on the root window so
    // that other processes can import it; `imported` handles name a context of another client (or `alias`, one of this
    // process): queries answer for it, making it current creates a GL context of its config.
    bool indirect = false;
    bool imported = false;
    GLXCtx *alias = nullptr;
};

struct ThreadState
{
    GLXCtx *ctx = nullptr;
    GLXDraw *draw = nullptr, *read = nullptr;
    Display *dpy = nullptr;
};

std::recursive_mutex g_lock;
std::vector<DisplayInfo *> g_displays;
std::set<GLXCtx *> g_contexts;
std::map<std::pair<Display *, XID>, GLXDraw *> g_drawables;
std::map<const XVisualInfo *, const FBConfig *> g_visualConfigs; // XVisualInfo we returned -> config
std::map<GLXContextID, GLXCtx *> g_contextIds;
thread_local ThreadState t_state;
int g_nextConfigId = 1;

const char *const GLX_EXTENSIONS_STRING =
    "GLX_ARB_context_flush_control GLX_ARB_create_context GLX_ARB_create_context_no_error GLX_ARB_create_context_profile "
    "GLX_ARB_create_context_robustness GLX_ARB_fbconfig_float GLX_ARB_framebuffer_sRGB GLX_ARB_get_proc_address "
    "GLX_ARB_multisample GLX_EXT_buffer_age GLX_EXT_create_context_es2_profile GLX_EXT_create_context_es_profile "
    "GLX_EXT_fbconfig_packed_float GLX_EXT_framebuffer_sRGB GLX_EXT_import_context GLX_EXT_no_config_context "
    "GLX_EXT_swap_control GLX_EXT_swap_control_tear GLX_EXT_texture_from_pixmap GLX_EXT_visual_info GLX_EXT_visual_rating "
    "GLX_INTEL_swap_event GLX_MESA_copy_sub_buffer GLX_MESA_query_renderer GLX_MESA_swap_control GLX_OML_swap_method "
    "GLX_OML_sync_control GLX_SGI_make_current_read GLX_SGI_swap_control GLX_SGI_video_sync GLX_SGIS_multisample "
    "GLX_SGIX_fbconfig GLX_SGIX_pbuffer GLX_SGIX_visual_select_group";

int64_t nowNs(void)
{
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

// A 60 Hz virtual display refresh (OML_sync_control / SGI_video_sync / swap intervals).
const int64_t REFRESH_NS = 16666667;

int64_t currentMsc(void)
{
    return nowNs() / REFRESH_NS;
}

// The UST (microseconds) of the start of refresh `msc`.
int64_t mscUst(int64_t msc)
{
    return msc * REFRESH_NS / 1000;
}

// Sleeps until the start of refresh `msc` (an absolute deadline: no drift).
void sleepUntilMsc(int64_t msc)
{
    const int64_t t = msc * REFRESH_NS;
    timespec ts     = {(time_t)(t / 1000000000LL), (long)(t % 1000000000LL)};
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR)
    {
    }
}

bool verbose(void)
{
    static int v = -1;
    if (v < 0)
        v = getenv("TWILIGHT_NATIVE_VERBOSE") ? 1 : 0;
    return v == 1;
}

// --- X errors ---

// Runs fn with X errors caught (returns the error code, 0: none). Waits for the server's answer (XSync).
template <typename F> int trapErrors(Display *dpy, F fn)
{
    return x11TrapErrors(dpy, fn);
}

DisplayInfo *displayInfo(Display *dpy);

// A new resource id of the display's client (GLX contexts, GLX pixmaps / windows / pbuffers). XAllocID cannot be
// called twice without a request in between (Xlib on XCB): ids come from xcb_generate_id, as Mesa's GLX does.
XID newXID(Display *dpy)
{
    std::lock_guard<std::recursive_mutex> g(g_lock);
    return (XID)xcb_generate_id(XGetXCBConnection(dpy));
}

// Reports an X protocol error of the GLX extension (code: an X error, or the GLX error offset + errorBase) to the
// application's error handler, as the server would.
void raiseXError(Display *dpy, int code, int minor, XID resource, bool glxError)
{
    if (!dpy)
        return;
    DisplayInfo *d = displayInfo(dpy);
    XErrorEvent ev;
    memset(&ev, 0, sizeof(ev));
    ev.type         = X_Error;
    ev.display      = dpy;
    ev.resourceid   = resource;
    ev.serial       = NextRequest(dpy) > 0 ? NextRequest(dpy) - 1 : 0;
    ev.error_code   = (unsigned char)(glxError ? d->errorBase + code : code);
    ev.request_code = (unsigned char)d->majorOpcode;
    ev.minor_code   = (unsigned char)minor;
    if (verbose())
        fprintf(stderr, "twilight GLX: X error %d (request %d.%d, resource 0x%lx)\n", ev.error_code, ev.request_code,
                ev.minor_code, (unsigned long)resource);
    int (*h)(Display *, XErrorEvent *) = XSetErrorHandler(nullptr);
    XSetErrorHandler(h);
    if (h)
        h(dpy, &ev);
}

// --- displays and configs ---

int closeDisplay(Display *dpy, XExtCodes *codes);

bool goodVisual(const XVisualInfo &v)
{
    return v.c_class == TrueColor && v.red_mask == 0xff0000 && v.green_mask == 0xff00 && v.blue_mask == 0xff &&
           (v.depth == 24 || v.depth == 32) && v.bits_per_rgb >= 8;
}

void buildConfigs(DisplayInfo *d)
{
    Display *dpy = d->dpy;
    const int nscreens = ScreenCount(dpy);
    d->screens.resize((size_t)nscreens);
    for (int s = 0; s < nscreens; s++)
    {
        XVisualInfo tmpl;
        memset(&tmpl, 0, sizeof(tmpl));
        tmpl.screen = s;
        int n = 0;
        XVisualInfo *list = XGetVisualInfo(dpy, VisualScreenMask, &tmpl, &n);
        std::vector<XVisualInfo> v24;
        const VisualID defaultId = XVisualIDFromVisual(DefaultVisual(dpy, s));
        for (int i = 0; i < n; i++)
            if (goodVisual(list[i]) && list[i].depth == 24)
            {
                // The default visual first.
                if (list[i].visualid == defaultId)
                    v24.insert(v24.begin(), list[i]);
                else
                    v24.push_back(list[i]);
            }
        if (list)
            XFree(list);
        if (v24.empty())
            continue;
        // Preference order: double buffered, RGBA, D24S8, no multisampling, no accumulation buffer first.
        size_t k = 0;
        for (int accum : {0, 16})
            for (int samples : {0, 4, 2, 8, 16, 32})
                for (int db : {1, 0})
                    for (int alpha : {8, 0})
                        for (int ds : {2, 1, 0})
                        {
                            FBConfig *c     = new FBConfig();
                            c->id           = g_nextConfigId++;
                            c->screen       = s;
                            c->red = c->green = c->blue = 8;
                            c->alpha        = alpha;
                            c->depth        = ds ? 24 : 0;
                            c->stencil      = ds == 2 ? 8 : 0;
                            c->samples      = samples;
                            c->accum        = accum;
                            c->doubleBuffer = db != 0;
                            c->exchange     = false;
                            c->srgb         = true;
                            c->vinfo        = v24[k % v24.size()];
                            c->visualid     = c->vinfo.visualid;
                            c->visualDepth  = c->vinfo.depth;
                            k++;
                            d->screens[(size_t)s].configs.push_back(c);
                        }
        // Exchange-swap variants of the plain double-buffered configs (last: chosen when asked for).
        const size_t nPlain = d->screens[(size_t)s].configs.size();
        for (size_t i = 0; i < nPlain; i++)
        {
            const FBConfig *o = d->screens[(size_t)s].configs[i];
            if (!o->doubleBuffer || o->samples || o->accum)
                continue;
            FBConfig *c   = new FBConfig(*o);
            c->id         = g_nextConfigId++;
            c->exchange   = true;
            c->vinfo      = v24[k % v24.size()];
            c->visualid   = c->vinfo.visualid;
            k++;
            d->screens[(size_t)s].configs.push_back(c);
        }
    }
}

DisplayInfo *displayInfo(Display *dpy)
{
    std::lock_guard<std::recursive_mutex> g(g_lock);
    for (DisplayInfo *d : g_displays)
        if (d->dpy == dpy)
            return d;
    DisplayInfo *d = new DisplayInfo();
    d->dpy         = dpy;
    int major = 0, ev = 0, err = 0;
    if (XQueryExtension(dpy, "GLX", &major, &ev, &err))
    {
        d->majorOpcode = major;
        d->eventBase   = ev;
        d->errorBase   = err;
    }
    else
    {
        // No GLX on the server: codes no core request / error uses.
        d->majorOpcode = 0;
        d->eventBase   = LASTEvent + 32;
        d->errorBase   = 200;
    }
    int shmMajor = 0, shmMinor = 0;
    Bool pix = False;
    d->shm = XShmQueryVersion(dpy, &shmMajor, &shmMinor, &pix) && !getenv("TWILIGHT_NO_SHM");
    // Released with the display (XCloseDisplay).
    d->codes = XAddExtension(dpy);
    if (d->codes)
        XESetCloseDisplay(dpy, d->codes->extension, closeDisplay);
    buildConfigs(d);
    g_displays.push_back(d);
    return d;
}

const FBConfig *findConfig(Display *dpy, const void *c)
{
    if (!c)
        return nullptr;
    DisplayInfo *d = displayInfo(dpy);
    for (auto &s : d->screens)
        for (FBConfig *k : s.configs)
            if (k == c)
                return k;
    return nullptr;
}

const FBConfig *configById(DisplayInfo *d, int id)
{
    for (auto &s : d->screens)
        for (FBConfig *k : s.configs)
            if (k->id == id)
                return k;
    return nullptr;
}

const FBConfig *configForVisual(Display *dpy, const XVisualInfo *vis)
{
    if (!vis)
        return nullptr;
    {
        std::lock_guard<std::recursive_mutex> g(g_lock);
        auto it = g_visualConfigs.find(vis);
        if (it != g_visualConfigs.end() && it->second->visualid == vis->visualid)
            return it->second;
    }
    DisplayInfo *d = displayInfo(dpy);
    if (vis->screen < 0 || vis->screen >= (int)d->screens.size())
        return nullptr;
    for (FBConfig *k : d->screens[(size_t)vis->screen].configs)
        if (k->visualid == vis->visualid)
            return k;
    return nullptr;
}

XVisualInfo *visualOf(const FBConfig *c)
{
    XVisualInfo *v = (XVisualInfo *)malloc(sizeof(XVisualInfo));
    *v             = c->vinfo;
    std::lock_guard<std::recursive_mutex> g(g_lock);
    g_visualConfigs[v] = c;
    return v;
}

int configAttrib(const FBConfig *c, int attr, int *value)
{
    int v = 0;
    switch (attr)
    {
    case GLX_USE_GL: v = True; break;
    case GLX_BUFFER_SIZE: v = c->red + c->green + c->blue + c->alpha; break;
    case GLX_LEVEL: v = 0; break;
    case GLX_RGBA: v = True; break;
    case GLX_DOUBLEBUFFER: v = c->doubleBuffer; break;
    case GLX_STEREO: v = False; break;
    case GLX_AUX_BUFFERS: v = 0; break;
    case GLX_RED_SIZE: v = c->red; break;
    case GLX_GREEN_SIZE: v = c->green; break;
    case GLX_BLUE_SIZE: v = c->blue; break;
    case GLX_ALPHA_SIZE: v = c->alpha; break;
    case GLX_DEPTH_SIZE: v = c->depth; break;
    case GLX_STENCIL_SIZE: v = c->stencil; break;
    case GLX_ACCUM_RED_SIZE:
    case GLX_ACCUM_GREEN_SIZE:
    case GLX_ACCUM_BLUE_SIZE:
    case GLX_ACCUM_ALPHA_SIZE: v = c->accum; break;
    case GLX_CONFIG_CAVEAT: v = GLX_NONE; break;
    case GLX_X_VISUAL_TYPE: v = GLX_TRUE_COLOR; break;
    case GLX_TRANSPARENT_TYPE: v = GLX_NONE; break;
    case GLX_TRANSPARENT_INDEX_VALUE:
    case GLX_TRANSPARENT_RED_VALUE:
    case GLX_TRANSPARENT_GREEN_VALUE:
    case GLX_TRANSPARENT_BLUE_VALUE:
    case GLX_TRANSPARENT_ALPHA_VALUE: v = 0; break;
    case GLX_VISUAL_ID: v = (int)c->visualid; break;
    case GLX_SCREEN: v = c->screen; break;
    case GLX_DRAWABLE_TYPE: v = GLX_WINDOW_BIT | GLX_PIXMAP_BIT | GLX_PBUFFER_BIT; break;
    case GLX_RENDER_TYPE: v = GLX_RGBA_BIT; break;
    case GLX_X_RENDERABLE: v = True; break;
    case GLX_FBCONFIG_ID: v = c->id; break;
    case GLX_MAX_PBUFFER_WIDTH:
    case GLX_MAX_PBUFFER_HEIGHT: v = 8192; break;
    case GLX_MAX_PBUFFER_PIXELS: v = 8192 * 8192; break;
    case GLX_SAMPLE_BUFFERS: v = c->samples ? 1 : 0; break;
    case GLX_SAMPLES: v = c->samples; break;
    case GLX_FRAMEBUFFER_SRGB_CAPABLE_ARB: v = c->srgb; break;
    case GLX_BIND_TO_TEXTURE_RGB_EXT: v = True; break;
    case GLX_BIND_TO_TEXTURE_RGBA_EXT: v = c->alpha > 0; break;
    case GLX_BIND_TO_MIPMAP_TEXTURE_EXT: v = False; break;
    case GLX_BIND_TO_TEXTURE_TARGETS_EXT: v = GLX_TEXTURE_2D_BIT_EXT | GLX_TEXTURE_RECTANGLE_BIT_EXT; break;
    case GLX_Y_INVERTED_EXT: v = True; break;
    case GLX_SWAP_METHOD_OML: v = !c->doubleBuffer ? GLX_SWAP_UNDEFINED_OML : c->exchange ? GLX_SWAP_EXCHANGE_OML : GLX_SWAP_COPY_OML; break;
    case 0x8028 /* GLX_VISUAL_SELECT_GROUP_SGIX */: v = 0; break;
    default: return GLX_BAD_ATTRIBUTE;
    }
    *value = v;
    return Success;
}

// --- drawables ---

GLXDraw *findDrawable(Display *dpy, GLXDrawable id)
{
    std::lock_guard<std::recursive_mutex> g(g_lock);
    auto it = g_drawables.find({dpy, id});
    return it != g_drawables.end() && !it->second->destroyed ? it->second : nullptr;
}

// Size of an X window / pixmap (false: not a drawable).
bool nativeGeometry(Display *dpy, Drawable d, int *w, int *h, int *depth)
{
    Window root;
    int x, y;
    unsigned int uw = 0, uh = 0, bw, dep = 0;
    Status st = 0;
    const int err = trapErrors(dpy, [&] { st = XGetGeometry(dpy, d, &root, &x, &y, &uw, &uh, &bw, &dep); });
    if (err || !st)
        return false;
    *w = (int)uw;
    *h = (int)uh;
    if (depth)
        *depth = (int)dep;
    return true;
}

// The config of an X window (by its visual) for contexts without one (GLX_EXT_no_config_context).
const FBConfig *windowConfig(Display *dpy, Window w, int screen)
{
    DisplayInfo *d = displayInfo(dpy);
    XWindowAttributes a;
    Status st = 0;
    if (!trapErrors(dpy, [&] { st = XGetWindowAttributes(dpy, w, &a); }) && st && a.visual)
    {
        const VisualID id = XVisualIDFromVisual(a.visual);
        for (FBConfig *c : d->screens[(size_t)screen].configs)
            if (c->visualid == id)
                return c;
    }
    return d->screens[(size_t)screen].configs[0];
}

bool isWindow(Display *dpy, Window w)
{
    XWindowAttributes a;
    Status st      = 0;
    const int err = trapErrors(dpy, [&] { st = XGetWindowAttributes(dpy, w, &a); });
    return !err && st;
}



void releaseDrawable(GLXDraw *d)
{
    d->presenter.gone = d->presenter.gone || d->nativeGone;
    d->presenter.release();
}

// Called with g_lock held: destroys drawables marked destroyed that no context uses.
void reapDrawables(void)
{
    for (auto it = g_drawables.begin(); it != g_drawables.end();)
    {
        GLXDraw *d = it->second;
        if (d->destroyed && d->bound == 0)
        {
            Connection *c = t_state.ctx ? t_state.ctx->conn : d->lastConn;
            bool live     = false;
            for (GLXCtx *k : g_contexts)
                if (k->conn == c)
                    live = true;
            if (c && live)
                destroySurface(c, d->surfaceId);
            releaseDrawable(d);
            it = g_drawables.erase(it);
            delete d;
        }
        else
            ++it;
    }
}

GLXDraw *newDrawable(Display *dpy, GLXDrawable id, DrawableKind kind, Drawable native, const FBConfig *config, int w, int h)
{
    GLXDraw *d    = new GLXDraw();
    d->id         = id;
    d->kind       = kind;
    d->glxWindow  = false;
    d->dpy        = dpy;
    d->screen     = config ? config->screen : DefaultScreen(dpy);
    d->native     = native;
    d->config     = config;
    d->width      = w;
    d->height     = h;
    d->surfaceId  = newSurfaceId();
    d->preserved  = true;
    if (const char *vb = getenv("vblank_mode"))
        d->swapInterval = atoi(vb) == 0 ? 0 : 1;
    if (const char *si = getenv("TWILIGHT_SWAP_INTERVAL"))
        d->swapInterval = atoi(si);
    std::lock_guard<std::recursive_mutex> g(g_lock);
    g_drawables[{dpy, id}] = d;
    return d;
}

// The current contents of an X pixmap become the surface's (GLX pixmaps start with the pixmap's image).
void loadPixmap(GLXCtx *k, GLXDraw *d)
{
    if (d->kind != DRAW_PIXMAP || d->nativeGone)
        return;
    XImage *img   = nullptr;
    const int err = trapErrors(d->dpy, [&] { img = XGetImage(d->dpy, d->native, 0, 0, (unsigned)d->width, (unsigned)d->height, AllPlanes, ZPixmap); });
    if (err || !img)
    {
        if (img)
            XDestroyImage(img);
        return;
    }
    std::vector<uint8_t> px((size_t)d->width * (size_t)d->height * 4);
    for (int y = 0; y < d->height; y++)
        for (int x = 0; x < d->width; x++)
        {
            const unsigned long p = XGetPixel(img, x, y);
            uint8_t *o            = &px[((size_t)y * (size_t)d->width + (size_t)x) * 4];
            o[0]                  = (uint8_t)(p & 0xff);
            o[1]                  = (uint8_t)((p >> 8) & 0xff);
            o[2]                  = (uint8_t)((p >> 16) & 0xff);
            o[3]                  = 0xff;
        }
    XDestroyImage(img);
    writeSurface(k->conn, d->surfaceId, false, d->width, d->height, px.data());
    if (d->config && d->config->doubleBuffer)
        writeSurface(k->conn, d->surfaceId, true, d->width, d->height, px.data());
    d->pixmapLoaded = true;
}

// Draws BGRA rows (top to bottom) into the X drawable.
void putPixels(GLXDraw *d, const uint8_t *px, int w, int h, int sx = 0, int sy = 0, int sw = -1, int sh = -1, int dx = 0, int dy = 0)
{
    if (d->nativeGone || d->native == None || w <= 0 || h <= 0)
        return;
    X11Presenter &pr = d->presenter;
    if (!pr.dpy)
    {
        pr.dpy        = d->dpy;
        pr.drawable   = d->native;
        pr.visual     = d->config ? d->config->vinfo.visual : DefaultVisual(d->dpy, d->screen);
        pr.depth      = d->config ? d->config->visualDepth : DefaultDepth(d->dpy, d->screen);
        pr.shmAllowed = d->kind == DRAW_WINDOW;
    }
    std::lock_guard<std::recursive_mutex> g(g_lock);
    if (!pr.put(px, w, h, sx, sy, sw, sh, dx, dy))
        d->nativeGone = true;
}

// Shows a color buffer of the drawable in the X window / pixmap.
void present(Connection *c, GLXDraw *d, bool front)
{
    if (!c || d->kind == DRAW_PBUFFER || d->nativeGone)
        return;
    std::vector<uint8_t> px;
    int w = 0, h = 0;
    if (!readSurface(c, d->surfaceId, front, px, &w, &h))
        return;
    putPixels(d, px.data(), w, h);
    d->dirty = false;
}

// The drawable's size follows its X window (resized windows: new buffers at the next binding / swap).
void updateSize(GLXDraw *d)
{
    if (d->kind == DRAW_PBUFFER || d->nativeGone)
        return;
    int w, h;
    if (nativeGeometry(d->dpy, d->native, &w, &h, nullptr))
    {
        if (verbose() && (w != d->width || h != d->height))
            fprintf(stderr, "twilight GLX: drawable 0x%lx resized %dx%d -> %dx%d\n", (unsigned long)d->native, d->width, d->height, w, h);
        d->width  = w;
        d->height = h;
    }
    else
        d->nativeGone = true;
}

void bindCurrent(GLXCtx *k)
{
    GLXDraw *d = k->draw, *r = k->read;
    const bool init = !k->everBound;
    bindSurfaces(k->conn, d ? d->surfaceId : 0, d ? d->width : 0, d ? d->height : 0, r ? r->surfaceId : 0, r ? r->width : 0,
                 r ? r->height : 0, init && d);
    for (GLXDraw *x : {d, r})
        if (x)
            x->surfW = x->width, x->surfH = x->height;
    if (d)
        k->everBound = true;
}

// Front buffer contents reach X: single-buffered windows and pixmaps (glFlush, glFinish, glXWaitGL, unbinding).
void flushFront(GLXCtx *k)
{
    if (!k || !k->conn)
        return;
    GLXDraw *d = k->draw;
    if (!d || d->kind == DRAW_PBUFFER)
        return;
    if (d->kind == DRAW_PIXMAP || !d->config || !d->config->doubleBuffer)
        present(k->conn, d, false);
}

void onGLFlush(int finish)
{
    (void)finish;
    GLXCtx *k = t_state.ctx;
    if (k)
        flushFront(k);
}

// --- contexts ---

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

GLXCtx *findContext(void *c)
{
    std::lock_guard<std::recursive_mutex> g(g_lock);
    GLXCtx *k = (GLXCtx *)c;
    return g_contexts.count(k) && !k->destroyed ? k : nullptr;
}

void unpublishContext(GLXCtx *k);

void deleteContext(GLXCtx *k)
{
    if (!k->imported && !k->alias)
        unpublishContext(k);
    if (k->conn && !k->alias)
        disconnect(k->conn);
    for (auto &e : g_drawables)
        if (e.second->lastConn == k->conn)
            e.second->lastConn = nullptr;
    if (!k->imported && !k->alias)
        g_contextIds.erase(k->xid);
    g_contexts.erase(k);
    delete k;
}

GLXCtx *createContext(Display *dpy, const FBConfig *config, int screen, GLXCtx *share, int major, int minor, int profile, int api,
                      int flags, int renderType, bool releaseFlush, int minorOpcode)
{
    ContextParams p;
    memset(&p, 0, sizeof(p));
    p.red = p.green = p.blue = 8;
    if (config)
    {
        p.alpha          = config->alpha;
        p.depth          = config->depth;
        p.stencil        = config->stencil;
        p.samples        = config->samples;
        p.doubleBuffered = config->doubleBuffer ? 1 : 2;
        p.accumBits      = config->accum;
    }
    else
    {
        p.alpha          = 8;
        p.depth          = 24;
        p.stencil        = 8;
        p.doubleBuffered = 1;
    }
    p.major   = major;
    p.minor   = minor;
    p.profile = profile;
    p.flags   = flags;
    p.api     = api;
    p.share   = share ? share->conn : nullptr;
    if (share)
        p.flags |= 0x100;
    Connection *c = connect(p);
    if (!c)
    {
        raiseXError(dpy, BadAlloc, minorOpcode, 0, false);
        return nullptr;
    }
    GLXCtx *k     = new GLXCtx();
    k->dpy        = dpy;
    k->screen     = config ? config->screen : screen;
    k->config     = config;
    k->params     = p;
    k->conn       = c;
    k->share      = share;
    k->renderType = renderType;
    k->releaseFlush = releaseFlush;
    std::lock_guard<std::recursive_mutex> g(g_lock);
    k->xid = newXID(dpy);
    g_contexts.insert(k);
    g_contextIds[k->xid] = k;
    return k;
}

// The profile of a legacy (glXCreateContext / glXCreateNewContext) context: the newest compatibility profile.
// --- GLX_EXT_import_context: published contexts (root window properties _TWILIGHT_GLX_CONTEXT_<id>) ---
enum
{
    PUB_CONFIG,
    PUB_SCREEN,
    PUB_SHARE,
    PUB_VISUAL,
    PUB_RENDER_TYPE,
    PUB_CURRENT,
    PUB_DIRECT,
    PUB_COUNT
};

Atom contextAtom(Display *dpy, XID id)
{
    char name[64];
    snprintf(name, sizeof(name), "_TWILIGHT_GLX_CONTEXT_%lx", (unsigned long)id);
    return XInternAtom(dpy, name, False);
}

void publishContext(GLXCtx *k, bool current)
{
    long v[PUB_COUNT] = {k->config ? k->config->id : 0, k->screen, k->share ? (long)k->share->xid : 0,
                         k->config ? (long)k->config->visualid : 0, k->renderType, current ? 1 : 0, k->indirect ? 0 : 1};
    trapErrors(k->dpy, [&] {
        XChangeProperty(k->dpy, RootWindow(k->dpy, k->screen), contextAtom(k->dpy, k->xid), XA_INTEGER, 32, PropModeReplace,
                        (unsigned char *)v, PUB_COUNT);
    });
}

void unpublishContext(GLXCtx *k)
{
    trapErrors(k->dpy, [&] { XDeleteProperty(k->dpy, RootWindow(k->dpy, k->screen), contextAtom(k->dpy, k->xid)); });
}

// The published attributes of context `id` (false: no such context).
bool publishedContext(Display *dpy, XID id, long out[PUB_COUNT])
{
    for (int s = 0; s < ScreenCount(dpy); s++)
    {
        Atom type        = None;
        int format       = 0;
        unsigned long n  = 0, after = 0;
        unsigned char *d = nullptr;
        if (XGetWindowProperty(dpy, RootWindow(dpy, s), contextAtom(dpy, id), 0, PUB_COUNT, False, XA_INTEGER, &type, &format, &n, &after,
                               &d) == Success &&
            d && type == XA_INTEGER && format == 32 && n == PUB_COUNT)
        {
            for (int i = 0; i < PUB_COUNT; i++)
                out[i] = ((long *)d)[i];
            XFree(d);
            return true;
        }
        if (d)
            XFree(d);
    }
    return false;
}

GLXCtx *createLegacyContext(Display *dpy, const FBConfig *config, int screen, GLXCtx *share, int renderType, int minorOpcode,
                            bool direct = true)
{
    int major = 4, minor = 6;
    if (const char *v = getenv("MESA_GL_VERSION_OVERRIDE"))
        sscanf(v, "%d.%d", &major, &minor);
    GLXCtx *k = createContext(dpy, config, screen, share, major, minor, PROFILE_COMPAT, API_GL, 0, renderType, true, minorOpcode);
    if (k)
    {
        // Published for other clients' glXImportContextEXT (direct contexts too: they fail to import without an error).
        k->indirect = !direct;
        publishContext(k, false);
    }
    return k;
}

void unbindDrawables(GLXCtx *k)
{
    if (k->draw)
        k->draw->bound--;
    if (k->read)
        k->read->bound--;
    k->draw = k->read = nullptr;
}

// glXMakeContextCurrent; minor: the request reported in errors.
Bool makeCurrent(Display *dpy, GLXDrawable draw, GLXDrawable read, void *ctx, int minor)
{
    std::lock_guard<std::recursive_mutex> g(g_lock);
    GLXCtx *k   = nullptr;
    GLXCtx *old = t_state.ctx;
    if (ctx)
    {
        k = findContext(ctx);
        // A context destroyed while current lives on until released (GLX 1.4 section 3.3.7).
        if (!k && old && (void *)old == ctx)
            k = old;
        if (!k)
        {
            raiseXError(dpy, GLXBadContext, minor, (XID)(uintptr_t)ctx, true);
            return False;
        }
        if (k->current && k != old)
        {
            raiseXError(dpy, BadAccess, minor, k->xid, false);
            return False;
        }
        if (k->alias && k->alias->current && k->alias != old)
        {
            raiseXError(dpy, BadAccess, minor, k->xid, false);
            return False;
        }
        long pub[PUB_COUNT];
        if (k->imported && publishedContext(dpy, k->xid, pub) && pub[PUB_CURRENT])
        {
            // Current in another client.
            raiseXError(dpy, BadAccess, minor, k->xid, false);
            return False;
        }
        if (k->imported && !k->conn)
        {
            GLXCtx *n = createLegacyContext(dpy, k->config, k->screen, nullptr, k->renderType, minor);
            if (!n)
                return False;
            k->conn   = n->conn;
            k->params = n->params;
            n->conn   = nullptr;
            g_contextIds.erase(n->xid);
            g_contexts.erase(n);
            delete n;
        }
        if ((draw == None) != (read == None))
        {
            raiseXError(dpy, BadMatch, minor, draw, false);
            return False;
        }
        if (draw == None && k->config && minor == X_GLXMakeCurrent)
        {
            // glXMakeCurrent with a context and no drawable (allowed for GL 3.0+ contexts by ARB_create_context).
            if (k->params.major < 3)
            {
                raiseXError(dpy, BadMatch, minor, draw, false);
                return False;
            }
        }
    }
    else if (draw != None || read != None)
    {
        raiseXError(dpy, BadMatch, minor, draw, false);
        return False;
    }
    // Drawables: GLX drawables, or X windows used directly.
    GLXDraw *d = nullptr, *r = nullptr;
    if (k && draw != None)
    {
        auto resolve = [&](GLXDrawable id, GLXDraw **out) -> bool {
            GLXDraw *x = findDrawable(dpy, id);
            if (!x)
            {
                // An X window: a drawable of the context's config.
                if (!isWindow(dpy, id))
                {
                    raiseXError(dpy, GLXBadDrawable, minor, id, true);
                    return false;
                }
                const FBConfig *cfg = k->config ? k->config : windowConfig(dpy, id, k->screen);
                int w = 0, h = 0;
                nativeGeometry(dpy, id, &w, &h, nullptr);
                x = newDrawable(dpy, id, DRAW_WINDOW, id, cfg, w, h);
            }
            else if (x->kind == DRAW_WINDOW)
                updateSize(x);
            // Compatible configs (GLX 1.4 section 2.1): the same screen and buffering.
            if (k->config && x->config && (x->config->screen != k->config->screen || x->config->doubleBuffer != k->config->doubleBuffer))
            {
                raiseXError(dpy, BadMatch, minor, id, false);
                return false;
            }
            *out = x;
            return true;
        };
        if (!resolve(draw, &d))
            return False;
        if (read == draw)
            r = d;
        else if (!resolve(read, &r))
            return False;
    }
    // Leaving the previous context: its rendering reaches the window system (release behaviour flush).
    if (old && old != k)
    {
        flushFront(old);
        old->current = false;
        unbindDrawables(old);
        if (old->indirect && !old->imported && !old->alias)
            publishContext(old, false);
    }
    if (k && k != old && k->indirect && !k->imported && !k->alias)
        publishContext(k, true);
    if (!k)
    {
        makeCurrent((Connection *)nullptr);
        t_state = ThreadState();
    }
    else
    {
        if (old == k)
            unbindDrawables(k);
        k->current = true;
        k->draw    = d;
        k->read    = r;
        if (d)
        {
            d->bound++;
            d->lastConn = k->conn;
        }
        if (r)
        {
            r->bound++;
            r->lastConn = k->conn;
        }
        makeCurrent(k->conn);
        bindCurrent(k);
        for (GLXDraw *x : {d, r})
            if (x && x->kind == DRAW_PIXMAP && !x->pixmapLoaded)
                loadPixmap(k, x);
        t_state.ctx  = k;
        t_state.draw = d;
        t_state.read = r;
        t_state.dpy  = dpy;
    }
    // Deferred destruction of the previous context / drawables.
    if (old && old != k && old->destroyed)
        deleteContext(old);
    reapDrawables();
    return True;
}

// The drawable glXSwapBuffers / glXQueryDrawable name: a GLX drawable or a window (not yet bound: created).
GLXDraw *drawableForWindow(Display *dpy, GLXDrawable id, bool create)
{
    GLXDraw *d = findDrawable(dpy, id);
    if (d || !create)
        return d;
    return nullptr;
}

void swapEvent(GLXDraw *d, int64_t ust, int64_t msc)
{
    if (!(d->eventMask & GLX_BUFFER_SWAP_COMPLETE_INTEL_MASK) || d->kind != DRAW_WINDOW || d->nativeGone)
        return;
    DisplayInfo *di = displayInfo(d->dpy);
    XEvent ev;
    memset(&ev, 0, sizeof(ev));
    // Sent as a client event of the GLX BufferSwapComplete type (wire layout of xGLXBufferSwapComplete2), converted back
    // by wireToEvent.
    xEvent wire;
    memset(&wire, 0, sizeof(wire));
    (void)wire;
    ev.xclient.type         = di->eventBase + GLX_BufferSwapComplete;
    ev.xclient.display      = d->dpy;
    ev.xclient.window       = d->native; // (as Mesa: the X window, also for GLX windows)
    ev.xclient.format       = 32;
    ev.xclient.data.l[0]    = GLX_COPY_COMPLETE_INTEL;
    ev.xclient.data.l[1]    = (long)(ust >> 32);
    ev.xclient.data.l[2]    = (long)(ust & 0xffffffff);
    ev.xclient.data.l[3]    = (long)msc;
    ev.xclient.data.l[4]    = (long)d->sbc;
    trapErrors(d->dpy, [&] { XSendEvent(d->dpy, d->native, False, 0, &ev); });
}

} // namespace

// GLXBufferSwapComplete as applications see it.
struct GLXBufferSwapCompleteEvent
{
    int type;
    unsigned long serial;
    Bool send_event;
    Display *display;
    GLXDrawable drawable;
    int event_type;
    int64_t ust;
    int64_t msc;
    int64_t sbc;
};

namespace
{
// Wire conversion of the swap events (sent with XSendEvent as ClientMessage-like 32-byte events).
Bool wireToEvent(Display *dpy, XEvent *re, xEvent *event)
{
    GLXBufferSwapCompleteEvent *e = (GLXBufferSwapCompleteEvent *)re;
    const uint8_t *w              = (const uint8_t *)event;
    uint32_t v[7];
    memcpy(v, w + 4, sizeof(v)); // window, then the five longs of the client message as 32-bit values
    e->type       = event->u.u.type & 0x7f;
    e->serial     = _XSetLastRequestRead(dpy, (xGenericReply *)event);
    e->send_event = (event->u.u.type & 0x80) != 0;
    e->display    = dpy;
    e->drawable   = v[0];
    e->event_type = (int)v[2];
    e->ust        = ((int64_t)v[3] << 32) | v[4];
    e->msc        = v[5];
    e->sbc        = v[6];
    return True;
}

Status eventToWire(Display *dpy, XEvent *re, xEvent *event)
{
    (void)dpy;
    XClientMessageEvent *e = &re->xclient;
    uint8_t *w             = (uint8_t *)event;
    memset(w, 0, 32);
    w[0]          = (uint8_t)e->type;
    w[1]          = 32;
    uint32_t v[7] = {(uint32_t)e->window, 0, (uint32_t)e->data.l[0], (uint32_t)e->data.l[1], (uint32_t)e->data.l[2],
                     (uint32_t)e->data.l[3], (uint32_t)e->data.l[4]};
    memcpy(w + 4, v, sizeof(v));
    return 1;
}

void registerSwapEvent(Display *dpy)
{
    DisplayInfo *di = displayInfo(dpy);
    static std::set<Display *> done;
    std::lock_guard<std::recursive_mutex> g(g_lock);
    if (done.count(dpy))
        return;
    done.insert(dpy);
    XESetWireToEvent(dpy, di->eventBase + GLX_BufferSwapComplete, wireToEvent);
    XESetEventToWire(dpy, di->eventBase + GLX_BufferSwapComplete, eventToWire);
}

int closeDisplay(Display *dpy, XExtCodes *)
{
    std::lock_guard<std::recursive_mutex> g(g_lock);
    // Contexts of this display: released (a context current on this thread is unbound first).
    if (t_state.ctx && t_state.ctx->dpy == dpy)
    {
        GLXCtx *k = t_state.ctx;
        k->current = false;
        unbindDrawables(k);
        makeCurrent((Connection *)nullptr);
        t_state = ThreadState();
    }
    for (auto it = g_drawables.begin(); it != g_drawables.end();)
    {
        if (it->first.first == dpy)
        {
            it->second->nativeGone = true;
            it->second->presenter.gone = true; // (its resources go with the connection)
            delete it->second;
            it = g_drawables.erase(it);
        }
        else
            ++it;
    }
    for (auto it = g_contexts.begin(); it != g_contexts.end();)
    {
        GLXCtx *k = *it;
        ++it;
        if (k->dpy == dpy && !k->current)
            deleteContext(k);
    }
    for (auto it = g_displays.begin(); it != g_displays.end(); ++it)
        if ((*it)->dpy == dpy)
        {
            g_displays.erase(it);
            break;
        }
    return 0;
}

// A forked child does not use the parent's contexts (their connections belong to the parent): it starts afresh.
void forgetAfterFork(void)
{
    g_contexts.clear();
    g_contextIds.clear();
    g_drawables.clear();
    g_visualConfigs.clear();
    t_state = ThreadState();
    makeCurrentAfterFork();
}

struct FlushHookInstaller
{
    FlushHookInstaller()
    {
        setFlushHook(onGLFlush);
        pthread_atfork(nullptr, nullptr, forgetAfterFork);
    }
} g_flushHookInstaller;

} // namespace

// ---------------------------------------------------------------------------
// GLX 1.0 - 1.4
// ---------------------------------------------------------------------------

GLXAPI Bool glXQueryExtension(Display *dpy, int *errorBase, int *eventBase)
{
    if (!dpy)
        return False;
    DisplayInfo *d = displayInfo(dpy);
    if (errorBase)
        *errorBase = d->errorBase;
    if (eventBase)
        *eventBase = d->eventBase;
    return True;
}

GLXAPI Bool glXQueryVersion(Display *dpy, int *major, int *minor)
{
    if (!dpy)
        return False;
    displayInfo(dpy);
    if (major)
        *major = 1;
    if (minor)
        *minor = 4;
    return True;
}

GLXAPI const char *glXQueryExtensionsString(Display *dpy, int screen)
{
    (void)screen;
    if (!dpy)
        return nullptr;
    return GLX_EXTENSIONS_STRING;
}

GLXAPI const char *glXGetClientString(Display *dpy, int name)
{
    (void)dpy;
    switch (name)
    {
    case GLX_VENDOR: return "twilight";
    case GLX_VERSION: return "1.4";
    case GLX_EXTENSIONS: return GLX_EXTENSIONS_STRING;
    default: return nullptr;
    }
}

GLXAPI const char *glXQueryServerString(Display *dpy, int screen, int name)
{
    (void)screen;
    return glXGetClientString(dpy, name);
}

GLXAPI XVisualInfo *glXChooseVisual(Display *dpy, int screen, int *attribList);
GLXAPI void **glXChooseFBConfig(Display *dpy, int screen, const int *attribList, int *nitems);

GLXAPI int glXGetConfig(Display *dpy, XVisualInfo *vis, int attrib, int *value)
{
    if (!dpy || !vis)
        return GLX_BAD_VISUAL;
    const FBConfig *c = configForVisual(dpy, vis);
    if (!c)
    {
        if (attrib == GLX_USE_GL)
        {
            *value = False;
            return Success;
        }
        return GLX_BAD_VISUAL;
    }
    int v;
    const int r = configAttrib(c, attrib, &v);
    if (r != Success)
        return GLX_BAD_ATTRIBUTE;
    *value = v;
    return Success;
}

GLXAPI void **glXGetFBConfigs(Display *dpy, int screen, int *nelements)
{
    if (nelements)
        *nelements = 0;
    if (!dpy)
        return nullptr;
    DisplayInfo *d = displayInfo(dpy);
    if (screen < 0 || screen >= (int)d->screens.size() || d->screens[(size_t)screen].configs.empty())
        return nullptr;
    const auto &list = d->screens[(size_t)screen].configs;
    void **out       = (void **)malloc(sizeof(void *) * list.size());
    for (size_t i = 0; i < list.size(); i++)
        out[i] = list[i];
    if (nelements)
        *nelements = (int)list.size();
    return out;
}

GLXAPI int glXGetFBConfigAttrib(Display *dpy, void *config, int attribute, int *value)
{
    const FBConfig *c = findConfig(dpy, config);
    if (!c)
        return GLX_BAD_VISUAL; // (GLXBadFBConfig is the protocol error; the function returns GLX_BAD_VISUAL)
    int v;
    if (configAttrib(c, attribute, &v) != Success)
        return GLX_BAD_ATTRIBUTE;
    if (value)
        *value = v;
    return Success;
}

GLXAPI XVisualInfo *glXGetVisualFromFBConfig(Display *dpy, void *config)
{
    const FBConfig *c = findConfig(dpy, config);
    return c ? visualOf(c) : nullptr;
}

namespace
{
// glXChooseFBConfig matching and sorting (GLX 1.4 section 3.3.3, table 3.4).
struct Req
{
    int attr;
    int value;
};

enum MatchRule
{
    M_MIN,     // at least
    M_EXACT,
    M_MASK,
    M_IGNORE,
    M_SMALLER  // GLX_BUFFER_SIZE / GLX_LEVEL... handled as exact or minimum
};

MatchRule ruleOf(int attr)
{
    switch (attr)
    {
    case GLX_BUFFER_SIZE:
    case GLX_RED_SIZE:
    case GLX_GREEN_SIZE:
    case GLX_BLUE_SIZE:
    case GLX_ALPHA_SIZE:
    case GLX_DEPTH_SIZE:
    case GLX_STENCIL_SIZE:
    case GLX_ACCUM_RED_SIZE:
    case GLX_ACCUM_GREEN_SIZE:
    case GLX_ACCUM_BLUE_SIZE:
    case GLX_ACCUM_ALPHA_SIZE:
    case GLX_AUX_BUFFERS:
    case GLX_SAMPLE_BUFFERS:
    case GLX_SAMPLES: return M_MIN;
    case GLX_DRAWABLE_TYPE:
    case GLX_RENDER_TYPE:
    case GLX_BIND_TO_TEXTURE_TARGETS_EXT: return M_MASK;
    case GLX_MAX_PBUFFER_WIDTH:
    case GLX_MAX_PBUFFER_HEIGHT:
    case GLX_MAX_PBUFFER_PIXELS:
    case GLX_VISUAL_ID:
    case GLX_TRANSPARENT_INDEX_VALUE:
    case GLX_TRANSPARENT_RED_VALUE:
    case GLX_TRANSPARENT_GREEN_VALUE:
    case GLX_TRANSPARENT_BLUE_VALUE:
    case GLX_TRANSPARENT_ALPHA_VALUE: return M_IGNORE;
    default: return M_EXACT;
    }
}

bool knownFBAttrib(int a)
{
    switch (a)
    {
    case GLX_BUFFER_SIZE: case GLX_LEVEL: case GLX_DOUBLEBUFFER: case GLX_STEREO: case GLX_AUX_BUFFERS: case GLX_RED_SIZE:
    case GLX_GREEN_SIZE: case GLX_BLUE_SIZE: case GLX_ALPHA_SIZE: case GLX_DEPTH_SIZE: case GLX_STENCIL_SIZE:
    case GLX_ACCUM_RED_SIZE: case GLX_ACCUM_GREEN_SIZE: case GLX_ACCUM_BLUE_SIZE: case GLX_ACCUM_ALPHA_SIZE:
    case GLX_RENDER_TYPE: case GLX_DRAWABLE_TYPE: case GLX_X_RENDERABLE: case GLX_X_VISUAL_TYPE: case GLX_CONFIG_CAVEAT:
    case GLX_TRANSPARENT_TYPE: case GLX_TRANSPARENT_INDEX_VALUE: case GLX_TRANSPARENT_RED_VALUE: case GLX_TRANSPARENT_GREEN_VALUE:
    case GLX_TRANSPARENT_BLUE_VALUE: case GLX_TRANSPARENT_ALPHA_VALUE: case GLX_FBCONFIG_ID: case GLX_MAX_PBUFFER_WIDTH:
    case GLX_MAX_PBUFFER_HEIGHT: case GLX_MAX_PBUFFER_PIXELS: case GLX_VISUAL_ID: case GLX_SAMPLE_BUFFERS: case GLX_SAMPLES:
    case GLX_FRAMEBUFFER_SRGB_CAPABLE_ARB: case GLX_BIND_TO_TEXTURE_RGB_EXT: case GLX_BIND_TO_TEXTURE_RGBA_EXT:
    case GLX_BIND_TO_MIPMAP_TEXTURE_EXT: case GLX_BIND_TO_TEXTURE_TARGETS_EXT: case GLX_Y_INVERTED_EXT: case GLX_SWAP_METHOD_OML:
    case 0x8028:
        return true;
    default: return false;
    }
}

// Returns false on a bad attribute list. legacy: glXChooseVisual semantics (booleans without values, single-buffered
// and largest-depth preferences).
bool chooseConfigs(Display *dpy, int screen, const int *attribs, bool legacy, std::vector<const FBConfig *> &out)
{
    DisplayInfo *d = displayInfo(dpy);
    if (screen < 0 || screen >= (int)d->screens.size())
        return false;
    // Defaults (table 3.4).
    std::map<int, int> req = {
        {GLX_BUFFER_SIZE, 0}, {GLX_LEVEL, 0}, {GLX_DOUBLEBUFFER, (int)GLX_DONT_CARE}, {GLX_STEREO, False}, {GLX_AUX_BUFFERS, 0},
        {GLX_RED_SIZE, 0}, {GLX_GREEN_SIZE, 0}, {GLX_BLUE_SIZE, 0}, {GLX_ALPHA_SIZE, 0}, {GLX_DEPTH_SIZE, 0}, {GLX_STENCIL_SIZE, 0},
        {GLX_ACCUM_RED_SIZE, 0}, {GLX_ACCUM_GREEN_SIZE, 0}, {GLX_ACCUM_BLUE_SIZE, 0}, {GLX_ACCUM_ALPHA_SIZE, 0},
        {GLX_RENDER_TYPE, GLX_RGBA_BIT}, {GLX_DRAWABLE_TYPE, GLX_WINDOW_BIT}, {GLX_X_RENDERABLE, (int)GLX_DONT_CARE},
        {GLX_X_VISUAL_TYPE, (int)GLX_DONT_CARE}, {GLX_CONFIG_CAVEAT, (int)GLX_DONT_CARE}, {GLX_TRANSPARENT_TYPE, GLX_NONE},
        {GLX_FBCONFIG_ID, (int)GLX_DONT_CARE}, {GLX_SAMPLE_BUFFERS, 0}, {GLX_SAMPLES, 0},
    };
    bool rgba = !legacy;
    if (legacy)
    {
        req[GLX_DOUBLEBUFFER] = False;
        req[GLX_DRAWABLE_TYPE] = GLX_WINDOW_BIT;
        req[GLX_X_RENDERABLE] = True;
    }
    if (attribs)
    {
        for (const int *a = attribs; *a != None;)
        {
            const int attr = a[0];
            if (legacy)
            {
                // Booleans without a value.
                if (attr == GLX_RGBA) { rgba = true; a++; continue; }
                if (attr == GLX_DOUBLEBUFFER) { req[GLX_DOUBLEBUFFER] = True; a++; continue; }
                if (attr == GLX_STEREO) { req[GLX_STEREO] = True; a++; continue; }
                if (attr == GLX_USE_GL) { a++; continue; }
                if (attr == GLX_LEVEL || attr == GLX_BUFFER_SIZE || attr == GLX_AUX_BUFFERS || (attr >= GLX_RED_SIZE && attr <= GLX_ACCUM_ALPHA_SIZE) ||
                    attr == GLX_SAMPLE_BUFFERS || attr == GLX_SAMPLES || attr == GLX_X_VISUAL_TYPE || attr == GLX_TRANSPARENT_TYPE ||
                    attr == GLX_CONFIG_CAVEAT || (attr >= GLX_TRANSPARENT_INDEX_VALUE && attr <= GLX_TRANSPARENT_ALPHA_VALUE) ||
                    attr == GLX_FRAMEBUFFER_SRGB_CAPABLE_ARB || attr == 0x8028)
                {
                    req[attr] = a[1];
                    a += 2;
                    continue;
                }
                return false;
            }
            if (!knownFBAttrib(attr))
                return false;
            req[attr] = a[1];
            a += 2;
        }
    }
    if (legacy && !rgba)
        return true; // color index visuals: none
    const bool byId = req[GLX_FBCONFIG_ID] != (int)GLX_DONT_CARE;
    std::vector<const FBConfig *> found;
    for (const FBConfig *c : d->screens[(size_t)screen].configs)
    {
        bool ok = true;
        for (auto &r : req)
        {
            if (byId && r.first != GLX_FBCONFIG_ID)
                continue;
            if (r.second == (int)GLX_DONT_CARE)
                continue;
            int v = 0;
            if (configAttrib(c, r.first, &v) != Success)
                continue;
            switch (ruleOf(r.first))
            {
            case M_MIN: ok = ok && v >= r.second; break;
            case M_EXACT: ok = ok && v == r.second; break;
            case M_MASK: ok = ok && (v & r.second) == r.second; break;
            default: break;
            }
            if (!ok)
                break;
        }
        if (ok)
            found.push_back(c);
    }
    const bool wr = req[GLX_RED_SIZE] > 0 && req[GLX_RED_SIZE] != (int)GLX_DONT_CARE, wg = req[GLX_GREEN_SIZE] > 0 && req[GLX_GREEN_SIZE] != (int)GLX_DONT_CARE,
               wb = req[GLX_BLUE_SIZE] > 0 && req[GLX_BLUE_SIZE] != (int)GLX_DONT_CARE, wa = req[GLX_ALPHA_SIZE] > 0 && req[GLX_ALPHA_SIZE] != (int)GLX_DONT_CARE;
    const bool wantAccum = req[GLX_ACCUM_RED_SIZE] > 0 || req[GLX_ACCUM_GREEN_SIZE] > 0 || req[GLX_ACCUM_BLUE_SIZE] > 0 || req[GLX_ACCUM_ALPHA_SIZE] > 0;
    const bool wantDepth = req[GLX_DEPTH_SIZE] > 0 && req[GLX_DEPTH_SIZE] != (int)GLX_DONT_CARE;
    std::stable_sort(found.begin(), found.end(), [&](const FBConfig *x, const FBConfig *y) {
        // 1. caveat (none), 2. color bits (larger, of the requested components), 3. buffer size (smaller),
        // 4. double buffer (single first), 5. aux, 6. sample buffers / samples (smaller), 7. depth (larger),
        // 8. stencil (smaller), 9. accumulation (larger).
        const int bx = (wr ? x->red : 0) + (wg ? x->green : 0) + (wb ? x->blue : 0) + (wa ? x->alpha : 0);
        const int by = (wr ? y->red : 0) + (wg ? y->green : 0) + (wb ? y->blue : 0) + (wa ? y->alpha : 0);
        if (bx != by)
            return bx > by;
        const int sx = x->red + x->green + x->blue + x->alpha, sy = y->red + y->green + y->blue + y->alpha;
        if (sx != sy)
            return sx < sy;
        if (x->doubleBuffer != y->doubleBuffer)
            return !x->doubleBuffer;
        if (x->samples != y->samples)
            return x->samples < y->samples;
        if (x->depth != y->depth)
            return legacy || wantDepth ? x->depth > y->depth : x->depth < y->depth;
        if (x->stencil != y->stencil)
            return x->stencil < y->stencil;
        if (x->accum != y->accum)
            return wantAccum ? x->accum > y->accum : x->accum < y->accum;
        return x->id < y->id;
    });
    out.assign(found.begin(), found.end());
    return true;
}
} // namespace

GLXAPI void **glXChooseFBConfig(Display *dpy, int screen, const int *attribList, int *nitems)
{
    if (nitems)
        *nitems = 0;
    if (!dpy)
        return nullptr;
    std::vector<const FBConfig *> found;
    if (!chooseConfigs(dpy, screen, attribList, false, found))
    {
        raiseXError(dpy, BadValue, 21 /* X_GLXGetFBConfigs */, 0, false);
        return nullptr;
    }
    if (found.empty())
        return nullptr;
    void **out = (void **)malloc(sizeof(void *) * found.size());
    for (size_t i = 0; i < found.size(); i++)
        out[i] = (void *)found[i];
    if (nitems)
        *nitems = (int)found.size();
    return out;
}

GLXAPI XVisualInfo *glXChooseVisual(Display *dpy, int screen, int *attribList)
{
    if (!dpy)
        return nullptr;
    std::vector<const FBConfig *> found;
    if (!chooseConfigs(dpy, screen, attribList, true, found) || found.empty())
        return nullptr;
    return visualOf(found[0]);
}

GLXAPI void *glXCreateContext(Display *dpy, XVisualInfo *vis, void *shareList, Bool direct)
{
    if (!dpy)
        return nullptr;
    const FBConfig *c = configForVisual(dpy, vis);
    if (!c)
    {
        raiseXError(dpy, BadValue, X_GLXCreateContext, vis ? vis->visualid : 0, false);
        return nullptr;
    }
    GLXCtx *share = nullptr;
    if (shareList && !(share = findContext(shareList)))
    {
        raiseXError(dpy, GLXBadContext, X_GLXCreateContext, 0, true);
        return nullptr;
    }
    return createLegacyContext(dpy, c, c->screen, share, GLX_RGBA_TYPE, X_GLXCreateContext, direct);
}

GLXAPI void *glXCreateNewContext(Display *dpy, void *config, int renderType, void *shareList, Bool direct)
{
    if (!dpy)
        return nullptr;
    const FBConfig *c = findConfig(dpy, config);
    if (!c)
    {
        raiseXError(dpy, GLXBadFBConfig, X_GLXCreateNewContext, 0, true);
        return nullptr;
    }
    if (renderType != GLX_RGBA_TYPE)
    {
        raiseXError(dpy, BadValue, X_GLXCreateNewContext, (XID)renderType, false);
        return nullptr;
    }
    GLXCtx *share = nullptr;
    if (shareList && !(share = findContext(shareList)))
    {
        raiseXError(dpy, GLXBadContext, X_GLXCreateNewContext, 0, true);
        return nullptr;
    }
    return createLegacyContext(dpy, c, c->screen, share, renderType, X_GLXCreateNewContext, direct);
}

GLXAPI void *glXCreateContextAttribsARB(Display *dpy, void *config, void *shareContext, Bool direct, const int *attribs)
{
    (void)direct;
    if (!dpy)
        return nullptr;
    const FBConfig *c = nullptr;
    int screen         = -1;
    int major = 1, minor = 0, flags = 0, profileMask = GLX_CONTEXT_CORE_PROFILE_BIT_ARB, renderType = GLX_RGBA_TYPE;
    bool profileGiven = false, noError = false, loseOnReset = false, releaseFlush = true, renderTypeGiven = false;
    if (attribs)
        for (const int *a = attribs; a[0] != None; a += 2)
        {
            switch (a[0])
            {
            case GLX_CONTEXT_MAJOR_VERSION_ARB: major = a[1]; break;
            case GLX_CONTEXT_MINOR_VERSION_ARB: minor = a[1]; break;
            case GLX_CONTEXT_FLAGS_ARB: flags = a[1]; break;
            case GLX_CONTEXT_PROFILE_MASK_ARB:
                profileMask  = a[1];
                profileGiven = true;
                break;
            case GLX_RENDER_TYPE:
                renderType      = a[1];
                renderTypeGiven = true;
                break;
            case GLX_SCREEN: screen = a[1]; break;
            case GLX_CONTEXT_RESET_NOTIFICATION_STRATEGY_ARB:
                if (a[1] == GLX_LOSE_CONTEXT_ON_RESET_ARB)
                    loseOnReset = true;
                else if (a[1] != GLX_NO_RESET_NOTIFICATION_ARB)
                {
                    raiseXError(dpy, BadMatch, X_GLXCreateContextAttribsARB, 0, false);
                    return nullptr;
                }
                break;
            case GLX_CONTEXT_OPENGL_NO_ERROR_ARB: noError = a[1] != 0; break;
            case GLX_CONTEXT_RELEASE_BEHAVIOR_ARB:
                if (a[1] != GLX_CONTEXT_RELEASE_BEHAVIOR_NONE_ARB && a[1] != GLX_CONTEXT_RELEASE_BEHAVIOR_FLUSH_ARB)
                {
                    raiseXError(dpy, BadValue, X_GLXCreateContextAttribsARB, 0, false);
                    return nullptr;
                }
                releaseFlush = a[1] == GLX_CONTEXT_RELEASE_BEHAVIOR_FLUSH_ARB;
                break;
            default:
                raiseXError(dpy, BadValue, X_GLXCreateContextAttribsARB, 0, false);
                return nullptr;
            }
        }
    if (config)
    {
        c = findConfig(dpy, config);
        if (!c)
        {
            raiseXError(dpy, GLXBadFBConfig, X_GLXCreateContextAttribsARB, 0, true);
            return nullptr;
        }
    }
    else
    {
        // GLX_EXT_no_config_context: the screen is named by GLX_SCREEN; no render type (any drawable).
        DisplayInfo *d = displayInfo(dpy);
        if (screen < 0 || screen >= (int)d->screens.size() || renderTypeGiven)
        {
            raiseXError(dpy, BadValue, X_GLXCreateContextAttribsARB, 0, false);
            return nullptr;
        }
    }
    // (GLX_CONTEXT_RESET_ISOLATION_BIT_ARB needs GLX_ARB_robustness_application_isolation, not exposed.)
    if (flags & ~(GLX_CONTEXT_DEBUG_BIT_ARB | GLX_CONTEXT_FORWARD_COMPATIBLE_BIT_ARB | GLX_CONTEXT_ROBUST_ACCESS_BIT_ARB))
    {
        raiseXError(dpy, BadValue, X_GLXCreateContextAttribsARB, 0, false);
        return nullptr;
    }
    if (renderType != GLX_RGBA_TYPE)
    {
        // Color index contexts: no config supports them.
        raiseXError(dpy, renderType == GLX_COLOR_INDEX_TYPE ? BadMatch : BadValue, X_GLXCreateContextAttribsARB, 0, false);
        return nullptr;
    }
    int api = API_GL, profile = PROFILE_CORE;
    // Exactly one profile (as Mesa: no bit, unknown bits or several profiles are GLXBadProfileARB at any version).
    if (profileGiven && profileMask != GLX_CONTEXT_CORE_PROFILE_BIT_ARB && profileMask != GLX_CONTEXT_COMPATIBILITY_PROFILE_BIT_ARB &&
        profileMask != GLX_CONTEXT_ES_PROFILE_BIT_EXT)
    {
        raiseXError(dpy, GLXBadProfileARB, X_GLXCreateContextAttribsARB, 0, true);
        return nullptr;
    }
    if (noError && (flags & (GLX_CONTEXT_DEBUG_BIT_ARB | GLX_CONTEXT_ROBUST_ACCESS_BIT_ARB)))
    {
        // GLX_ARB_create_context_no_error: not with debug or robust access.
        raiseXError(dpy, BadMatch, X_GLXCreateContextAttribsARB, 0, false);
        return nullptr;
    }
    if (profileGiven && (profileMask & GLX_CONTEXT_ES_PROFILE_BIT_EXT))
    {
        // GLX_EXT_create_context_es(2)_profile: OpenGL ES 2.0, 3.0 - 3.2.
        if (profileMask != GLX_CONTEXT_ES_PROFILE_BIT_EXT)
        {
            raiseXError(dpy, GLXBadProfileARB, X_GLXCreateContextAttribsARB, 0, true);
            return nullptr;
        }
        const bool okv = (major == 2 && minor == 0) || (major == 3 && minor >= 0 && minor <= 2);
        if (!okv)
        {
            raiseXError(dpy, GLXBadProfileARB, X_GLXCreateContextAttribsARB, 0, true);
            return nullptr;
        }
        if (flags & GLX_CONTEXT_FORWARD_COMPATIBLE_BIT_ARB)
        {
            raiseXError(dpy, BadMatch, X_GLXCreateContextAttribsARB, 0, false);
            return nullptr;
        }
        api = API_GLES;
        // Every ES context is an OpenGL ES 3.2 context (a backward compatible later version, as with EGL and Mesa).
        major = 3;
        minor = 2;
    }
    else
    {
        if (!validGLVersion(major, minor))
        {
            raiseXError(dpy, BadMatch, X_GLXCreateContextAttribsARB, 0, false);
            return nullptr;
        }
        if ((flags & GLX_CONTEXT_FORWARD_COMPATIBLE_BIT_ARB) && major < 3)
        {
            raiseXError(dpy, BadMatch, X_GLXCreateContextAttribsARB, 0, false);
            return nullptr;
        }
        if (major * 10 + minor >= 32)
        {
            const int known = GLX_CONTEXT_CORE_PROFILE_BIT_ARB | GLX_CONTEXT_COMPATIBILITY_PROFILE_BIT_ARB;
            if (profileGiven && ((profileMask & ~known) || !(profileMask & known)))
            {
                raiseXError(dpy, GLXBadProfileARB, X_GLXCreateContextAttribsARB, 0, true);
                return nullptr;
            }
            profile = (profileMask & GLX_CONTEXT_CORE_PROFILE_BIT_ARB) ? PROFILE_CORE : PROFILE_COMPAT;
        }
        else if (major * 10 + minor >= 30 && (flags & GLX_CONTEXT_FORWARD_COMPATIBLE_BIT_ARB))
            profile = PROFILE_CORE;
        else
            profile = PROFILE_COMPAT;
    }
    GLXCtx *share = nullptr;
    if (shareContext && !(share = findContext(shareContext)))
    {
        raiseXError(dpy, GLXBadContext, X_GLXCreateContextAttribsARB, 0, true);
        return nullptr;
    }
    // GLX_ARB_create_context_no_error: contexts sharing objects agree on it.
    if (share && ((share->params.flags & 0x8) != 0) != noError)
    {
        raiseXError(dpy, BadMatch, X_GLXCreateContextAttribsARB, 0, false);
        return nullptr;
    }
    int f = flags & 7;
    if (noError)
        f |= 0x8;
    if (loseOnReset)
        f |= 0x10;
    if (!releaseFlush)
        f |= 0x20;
    return createContext(dpy, c, c ? c->screen : screen, share, major, minor, profile, api, f, c ? renderType : (int)GLX_DONT_CARE,
                         releaseFlush, X_GLXCreateContextAttribsARB);
}

GLXAPI void glXDestroyContext(Display *dpy, void *ctx)
{
    std::lock_guard<std::recursive_mutex> g(g_lock);
    GLXCtx *k = findContext(ctx);
    if (!k && ctx && t_state.ctx == ctx)
        return; // destroyed already, released when no longer current
    if (!k)
    {
        if (ctx)
            raiseXError(dpy, GLXBadContext, X_GLXDestroyContext, (XID)(uintptr_t)ctx, true);
        return;
    }
    k->destroyed = true;
    if (!k->current)
        deleteContext(k);
}

GLXAPI Bool glXMakeCurrent(Display *dpy, GLXDrawable drawable, void *ctx)
{
    return makeCurrent(dpy, drawable, drawable, ctx, X_GLXMakeCurrent);
}

GLXAPI Bool glXMakeContextCurrent(Display *dpy, GLXDrawable draw, GLXDrawable read, void *ctx)
{
    return makeCurrent(dpy, draw, read, ctx, X_GLXMakeContextCurrent);
}

GLXAPI Bool glXMakeCurrentReadSGI(Display *dpy, GLXDrawable draw, GLXDrawable read, void *ctx)
{
    return makeCurrent(dpy, draw, read, ctx, X_GLXMakeContextCurrent);
}

GLXAPI void *glXGetCurrentContext(void)
{
    return t_state.ctx;
}

GLXAPI GLXDrawable glXGetCurrentDrawable(void)
{
    if (!t_state.ctx || !t_state.draw)
        return None;
    return t_state.draw->id;
}

GLXAPI GLXDrawable glXGetCurrentReadDrawable(void)
{
    if (!t_state.ctx || !t_state.read)
        return None;
    return t_state.read->id;
}

GLXAPI GLXDrawable glXGetCurrentReadDrawableSGI(void)
{
    return glXGetCurrentReadDrawable();
}

GLXAPI Display *glXGetCurrentDisplay(void)
{
    return t_state.ctx ? t_state.dpy : nullptr;
}

GLXAPI Display *glXGetCurrentDisplayEXT(void)
{
    return glXGetCurrentDisplay();
}

GLXAPI Bool glXIsDirect(Display *dpy, void *ctx)
{
    GLXCtx *k = findContext(ctx);
    if (!k)
    {
        raiseXError(dpy, GLXBadContext, X_GLXIsDirect, (XID)(uintptr_t)ctx, true);
        return False;
    }
    return !k->indirect;
}

GLXAPI void glXCopyContext(Display *dpy, void *src, void *dst, unsigned long mask)
{
    (void)mask;
    GLXCtx *s = findContext(src), *d = findContext(dst);
    if (!s || !d)
    {
        raiseXError(dpy, GLXBadContext, X_GLXCopyContext, 0, true);
        return;
    }
    if (d->current)
    {
        raiseXError(dpy, BadAccess, X_GLXCopyContext, 0, false);
        return;
    }
    if (s->dpy != d->dpy || (s->config && d->config && s->config->screen != d->config->screen))
    {
        raiseXError(dpy, BadMatch, X_GLXCopyContext, 0, false);
        return;
    }
    // (State copies between twilight contexts are not supported: the destination keeps its state.)
}

GLXAPI int glXQueryContext(Display *dpy, void *ctx, int attribute, int *value)
{
    GLXCtx *k = findContext(ctx);
    if (!k)
    {
        raiseXError(dpy, GLXBadContext, X_GLXQueryContext, 0, true);
        return GLX_BAD_CONTEXT;
    }
    switch (attribute)
    {
    case GLX_FBCONFIG_ID: *value = k->config ? k->config->id : 0; break;
    case GLX_RENDER_TYPE: *value = k->renderType; break;
    case GLX_SCREEN: *value = k->screen; break;
    case GLX_SHARE_CONTEXT_EXT: *value = k->share ? (int)k->share->xid : 0; break;
    case GLX_VISUAL_ID: *value = k->config ? (int)k->config->visualid : 0; break;
    default: return GLX_BAD_ATTRIBUTE;
    }
    return Success;
}

GLXAPI int glXQueryContextInfoEXT(Display *dpy, void *ctx, int attribute, int *value)
{
    return glXQueryContext(dpy, ctx, attribute, value);
}

GLXAPI GLXContextID glXGetContextIDEXT(const void *ctx)
{
    GLXCtx *k = findContext((void *)ctx);
    return k ? k->xid : None;
}

GLXAPI void *glXImportContextEXT(Display *dpy, GLXContextID id)
{
    std::lock_guard<std::recursive_mutex> g(g_lock);
    if (!dpy)
        return nullptr;
    auto local = g_contextIds.find(id);
    if (local != g_contextIds.end() && !local->second->destroyed)
    {
        GLXCtx *o = local->second;
        // Direct-rendering contexts cannot be imported (no error).
        if (!o->indirect)
            return nullptr;
        GLXCtx *k = new GLXCtx(*o);
        k->alias  = o;
        k->current = false;
        k->draw = k->read = nullptr;
        g_contexts.insert(k);
        return k;
    }
    long pub[PUB_COUNT];
    if (!publishedContext(dpy, id, pub))
    {
        raiseXError(dpy, GLXBadContext, 16 /* X_GLXVendorPrivateWithReply */, id, true);
        return nullptr;
    }
    if (pub[PUB_DIRECT])
        return nullptr;
    DisplayInfo *d    = displayInfo(dpy);
    GLXCtx *k         = new GLXCtx();
    k->dpy            = dpy;
    k->screen         = (int)pub[PUB_SCREEN];
    k->config         = configById(d, (int)pub[PUB_CONFIG]);
    k->renderType     = (int)pub[PUB_RENDER_TYPE];
    k->xid            = id;
    k->indirect       = true;
    k->imported       = true;
    memset(&k->params, 0, sizeof(k->params));
    g_contexts.insert(k);
    return k;
}

GLXAPI void glXFreeContextEXT(Display *dpy, void *ctx)
{
    (void)dpy;
    std::lock_guard<std::recursive_mutex> g(g_lock);
    GLXCtx *k = findContext(ctx);
    if (!k)
        return;
    // The client-side handle goes. A context of this process lives on (other clients may import it, and its id
    // still names it): it leaves the handle table only.
    if (k->imported || k->alias)
    {
        k->destroyed = true;
        if (!k->current)
            deleteContext(k);
        return;
    }
    g_contexts.erase(k);
}

// --- drawables ---

GLXAPI GLXPixmap glXCreateGLXPixmap(Display *dpy, XVisualInfo *vis, Pixmap pixmap)
{
    const FBConfig *c = configForVisual(dpy, vis);
    if (!c)
    {
        raiseXError(dpy, BadValue, X_GLXCreateGLXPixmap, vis ? vis->visualid : 0, false);
        return None;
    }
    int w = 0, h = 0, depth = 0;
    if (!nativeGeometry(dpy, pixmap, &w, &h, &depth))
    {
        raiseXError(dpy, BadPixmap, X_GLXCreateGLXPixmap, pixmap, false);
        return None;
    }
    if (depth != c->visualDepth)
    {
        raiseXError(dpy, BadMatch, X_GLXCreateGLXPixmap, pixmap, false);
        return None;
    }
    const GLXPixmap id = newXID(dpy);
    newDrawable(dpy, id, DRAW_PIXMAP, pixmap, c, w, h);
    return id;
}

GLXAPI GLXPixmap glXCreatePixmap(Display *dpy, void *config, Pixmap pixmap, const int *attribs)
{
    const FBConfig *c = findConfig(dpy, config);
    if (!c)
    {
        raiseXError(dpy, GLXBadFBConfig, X_GLXCreatePixmap, 0, true);
        return None;
    }
    int w = 0, h = 0, depth = 0;
    if (!nativeGeometry(dpy, pixmap, &w, &h, &depth))
    {
        raiseXError(dpy, BadPixmap, X_GLXCreatePixmap, pixmap, false);
        return None;
    }
    if (depth != c->visualDepth && !(depth == 32 && c->alpha))
    {
        raiseXError(dpy, BadMatch, X_GLXCreatePixmap, pixmap, false);
        return None;
    }
    int texFormat = GLX_TEXTURE_FORMAT_NONE_EXT, texTarget = GLX_NONE;
    bool mipmap = false;
    if (attribs)
        for (const int *a = attribs; a[0] != None; a += 2)
        {
            switch (a[0])
            {
            case GLX_TEXTURE_FORMAT_EXT: texFormat = a[1]; break;
            case GLX_TEXTURE_TARGET_EXT: texTarget = a[1]; break;
            case GLX_MIPMAP_TEXTURE_EXT: mipmap = a[1] != 0; break;
            default:
                raiseXError(dpy, BadValue, X_GLXCreatePixmap, 0, false);
                return None;
            }
        }
    const GLXPixmap id = newXID(dpy);
    GLXDraw *d         = newDrawable(dpy, id, DRAW_PIXMAP, pixmap, c, w, h);
    d->texFormat       = texFormat;
    d->texTarget       = texTarget;
    d->mipmap          = mipmap;
    return id;
}

namespace
{
void destroyDrawable(Display *dpy, XID id, DrawableKind kind, int minor, int err, bool glxErr)
{
    std::lock_guard<std::recursive_mutex> g(g_lock);
    GLXDraw *d = findDrawable(dpy, id);
    if (!d || d->kind != kind)
    {
        raiseXError(dpy, err, minor, id, glxErr);
        return;
    }
    // A GLX window whose X window was destroyed first is destroyed with an error (GLX 1.4 section 3.3.5).
    if (kind == DRAW_WINDOW && d->glxWindow && (d->nativeGone || !isWindow(dpy, d->native)))
    {
        d->nativeGone = true;
        d->destroyed  = true;
        reapDrawables();
        raiseXError(dpy, err, minor, id, glxErr);
        return;
    }
    // The X pixmap gets the final rendering.
    d->destroyed = true;
    reapDrawables();
}
} // namespace

GLXAPI void glXDestroyGLXPixmap(Display *dpy, GLXPixmap pixmap)
{
    destroyDrawable(dpy, pixmap, DRAW_PIXMAP, X_GLXDestroyGLXPixmap, GLXBadPixmap, true);
}

GLXAPI void glXDestroyPixmap(Display *dpy, GLXPixmap pixmap)
{
    destroyDrawable(dpy, pixmap, DRAW_PIXMAP, X_GLXDestroyPixmap, GLXBadPixmap, true);
}

GLXAPI GLXWindow glXCreateWindow(Display *dpy, void *config, Window win, const int *attribs)
{
    (void)attribs;
    const FBConfig *c = findConfig(dpy, config);
    if (!c)
    {
        raiseXError(dpy, GLXBadFBConfig, X_GLXCreateWindow, 0, true);
        return None;
    }
    int w = 0, h = 0;
    if (!isWindow(dpy, win) || !nativeGeometry(dpy, win, &w, &h, nullptr))
    {
        raiseXError(dpy, BadWindow, X_GLXCreateWindow, win, false);
        return None;
    }
    const GLXWindow id = newXID(dpy);
    GLXDraw *d         = newDrawable(dpy, id, DRAW_WINDOW, win, c, w, h);
    d->glxWindow       = true;
    return id;
}

GLXAPI void glXDestroyWindow(Display *dpy, GLXWindow win)
{
    destroyDrawable(dpy, win, DRAW_WINDOW, X_GLXDestroyWindow, GLXBadWindow, true);
}

GLXAPI GLXPbuffer glXCreatePbuffer(Display *dpy, void *config, const int *attribs)
{
    const FBConfig *c = findConfig(dpy, config);
    if (!c)
    {
        raiseXError(dpy, GLXBadFBConfig, X_GLXCreatePbuffer, 0, true);
        return None;
    }
    int w = 0, h = 0;
    bool preserved = true, largest = false;
    if (attribs)
        for (const int *a = attribs; a[0] != None; a += 2)
        {
            switch (a[0])
            {
            case GLX_PBUFFER_WIDTH: w = a[1]; break;
            case GLX_PBUFFER_HEIGHT: h = a[1]; break;
            case GLX_PRESERVED_CONTENTS: preserved = a[1] != 0; break;
            case GLX_LARGEST_PBUFFER: largest = a[1] != 0; break;
            default:
                raiseXError(dpy, BadValue, X_GLXCreatePbuffer, 0, false);
                return None;
            }
        }
    if (w < 0 || h < 0)
    {
        raiseXError(dpy, BadValue, X_GLXCreatePbuffer, 0, false);
        return None;
    }
    if (w > 8192 || h > 8192)
    {
        if (!largest)
        {
            raiseXError(dpy, BadAlloc, X_GLXCreatePbuffer, 0, false);
            return None;
        }
        w = std::min(w, 8192);
        h = std::min(h, 8192);
    }
    const GLXPbuffer id = newXID(dpy);
    GLXDraw *d          = newDrawable(dpy, id, DRAW_PBUFFER, None, c, w, h);
    d->preserved        = preserved;
    d->largest          = largest;
    return id;
}

GLXAPI void glXDestroyPbuffer(Display *dpy, GLXPbuffer pbuf)
{
    destroyDrawable(dpy, pbuf, DRAW_PBUFFER, X_GLXDestroyPbuffer, GLXBadPbuffer, true);
}

GLXAPI GLXPbuffer glXCreateGLXPbufferSGIX(Display *dpy, void *config, unsigned int width, unsigned int height, int *attribs)
{
    std::vector<int> a = {GLX_PBUFFER_WIDTH, (int)width, GLX_PBUFFER_HEIGHT, (int)height};
    if (attribs)
        for (const int *p = attribs; p[0] != None; p += 2)
        {
            a.push_back(p[0]);
            a.push_back(p[1]);
        }
    a.push_back(None);
    return glXCreatePbuffer(dpy, config, a.data());
}

GLXAPI void glXDestroyGLXPbufferSGIX(Display *dpy, GLXPbuffer pbuf)
{
    glXDestroyPbuffer(dpy, pbuf);
}

GLXAPI void glXQueryDrawable(Display *dpy, GLXDrawable draw, int attribute, unsigned int *value)
{
    if (!dpy || draw == None)
    {
        raiseXError(dpy, GLXBadDrawable, X_GLXGetDrawableAttributes, draw, true);
        return;
    }
    GLXDraw *d = findDrawable(dpy, draw);
    if (!d)
    {
        // A window never made current (GLX 1.3 allows windows wherever drawables are named).
        if (isWindow(dpy, draw))
        {
            int w = 0, h = 0;
            nativeGeometry(dpy, draw, &w, &h, nullptr);
            const FBConfig *cfg = displayInfo(dpy)->screens[(size_t)DefaultScreen(dpy)].configs[0];
            d = newDrawable(dpy, draw, DRAW_WINDOW, draw, cfg, w, h);
        }
        else
        {
            raiseXError(dpy, GLXBadDrawable, X_GLXGetDrawableAttributes, draw, true);
            return;
        }
    }
    if (d->kind == DRAW_WINDOW)
    {
        updateSize(d);
        // The reported size is the size of the buffers rendered to next: rebind a current drawable that changed
        // (glretrace takes its snapshot size from GLX_WIDTH / GLX_HEIGHT).
        GLXCtx *k = t_state.ctx;
        if (k && (k->draw == d || k->read == d) && (d->width != d->surfW || d->height != d->surfH))
            bindCurrent(k);
    }
    if (!value)
        return;
    switch (attribute)
    {
    case GLX_WIDTH: *value = (unsigned)d->width; break;
    case GLX_HEIGHT: *value = (unsigned)d->height; break;
    case GLX_PRESERVED_CONTENTS: *value = d->preserved; break;
    case GLX_LARGEST_PBUFFER: *value = d->largest; break;
    case GLX_FBCONFIG_ID: *value = d->config ? (unsigned)d->config->id : 0; break;
    case GLX_EVENT_MASK: *value = (unsigned)d->eventMask; break;
    case GLX_TEXTURE_FORMAT_EXT: *value = (unsigned)d->texFormat; break;
    case GLX_TEXTURE_TARGET_EXT: *value = (unsigned)d->texTarget; break;
    case GLX_MIPMAP_TEXTURE_EXT: *value = d->mipmap; break;
    case GLX_SWAP_INTERVAL_EXT: *value = (unsigned)d->swapInterval; break;
    case GLX_MAX_SWAP_INTERVAL_EXT: *value = 1000; break;
    case GLX_LATE_SWAPS_TEAR_EXT: *value = 0; break;
    case GLX_BACK_BUFFER_AGE_EXT:
        // Copy swaps keep the back buffer (one frame old after a swap); exchange swaps leave the frame before.
        if (!d->config || !d->config->doubleBuffer)
            *value = 0;
        else if (d->config->exchange)
            *value = d->sbc >= 2 ? 2 : 0;
        else
            *value = d->sbc > 0 ? 1 : 0;
        break;
    case GLX_DRAWABLE_TYPE /* GLX 1.4 internal: GLX_DRAWABLE_TYPE is not queryable */: *value = 0; break;
    default: break;
    }
}

GLXAPI void glXSelectEvent(Display *dpy, GLXDrawable draw, unsigned long mask)
{
    GLXDraw *d = findDrawable(dpy, draw);
    if (!d && isWindow(dpy, draw))
    {
        int w = 0, h = 0;
        nativeGeometry(dpy, draw, &w, &h, nullptr);
        d = newDrawable(dpy, draw, DRAW_WINDOW, draw, displayInfo(dpy)->screens[(size_t)DefaultScreen(dpy)].configs[0], w, h);
    }
    if (!d)
    {
        raiseXError(dpy, GLXBadDrawable, X_GLXChangeDrawableAttributes, draw, true);
        return;
    }
    d->eventMask = mask;
    if (mask & GLX_BUFFER_SWAP_COMPLETE_INTEL_MASK)
        registerSwapEvent(dpy);
}

GLXAPI void glXGetSelectedEvent(Display *dpy, GLXDrawable draw, unsigned long *mask)
{
    GLXDraw *d = findDrawable(dpy, draw);
    if (!d)
    {
        raiseXError(dpy, GLXBadDrawable, X_GLXGetDrawableAttributes, draw, true);
        return;
    }
    if (mask)
        *mask = d->eventMask;
}

GLXAPI void glXSelectEventSGIX(Display *dpy, GLXDrawable draw, unsigned long mask)
{
    glXSelectEvent(dpy, draw, mask);
}

GLXAPI void glXGetSelectedEventSGIX(Display *dpy, GLXDrawable draw, unsigned long *mask)
{
    glXGetSelectedEvent(dpy, draw, mask);
}

GLXAPI int glXQueryGLXPbufferSGIX(Display *dpy, GLXPbuffer pbuf, int attribute, unsigned int *value)
{
    glXQueryDrawable(dpy, pbuf, attribute, value);
    return 0;
}

// --- swapping ---

namespace
{
// The connection to use for a drawable: the current context's (bound to it), else the last context bound to it.
Connection *connectionFor(GLXDraw *d, bool *bound)
{
    GLXCtx *k = t_state.ctx;
    *bound    = k && k->draw == d;
    if (*bound)
        return k->conn;
    if (k)
        return k->conn;
    return d->lastConn;
}

// Swap intervals on the virtual refresh: the swap happens at the first refresh at least `interval` refreshes after
// the previous swap (late swaps tear with negative intervals, EXT_swap_control_tear: no wait then).
// Called after the frame was presented (so that its cost does not shift the refresh it lands on): waits for the
// refresh the swap takes effect at. minMsc >= 0: glXSwapBuffersMscOML's target.
void throttle(GLXDraw *d, int64_t minMsc)
{
    const int64_t cur = currentMsc();
    if (d->swapInterval == 0 && minMsc < 0)
    {
        d->lastSwapMsc = cur;
        d->lastSwapUst = nowNs() / 1000;
        return;
    }
    const int64_t interval = std::abs(d->swapInterval);
    int64_t target         = minMsc >= 0 ? minMsc : d->lastSwapMsc + interval;
    if (cur >= target)
        target = d->swapInterval < 0 && minMsc < 0 ? cur : cur + 1; // late: the next refresh (or tear)
    if (target > cur)
        sleepUntilMsc(target);
    d->lastSwapMsc = target;
    d->lastSwapUst = mscUst(target);
}
} // namespace

namespace
{
void swapImpl(Display *dpy, GLXDrawable drawable, int64_t minMsc);
}

GLXAPI void glXSwapBuffers(Display *dpy, GLXDrawable drawable)
{
    swapImpl(dpy, drawable, -1);
}

namespace
{
void swapImpl(Display *dpy, GLXDrawable drawable, int64_t minMsc)
{
    GLXDraw *d = findDrawable(dpy, drawable);
    if (!d)
    {
        if (drawable == None || !isWindow(dpy, drawable))
        {
            raiseXError(dpy, GLXBadDrawable, X_GLXSwapBuffers, drawable, true);
            return;
        }
        return; // a window never made current: nothing rendered
    }
    bool bound    = false;
    Connection *c = connectionFor(d, &bound);
    if (!c)
        return;
    if (d->kind == DRAW_PIXMAP)
    {
        // Pixmaps are single-buffered: an implicit flush.
        if (bound)
            present(c, d, false);
        return;
    }
    if (!d->config || !d->config->doubleBuffer)
    {
        if (bound)
            present(c, d, false);
        return;
    }
    GLXCtx *k = t_state.ctx;
    if (!bound)
    {
        // The drawable is not the current draw drawable: swap it through this context, then rebind.
        bindSurfaces(c, d->surfaceId, d->width, d->height, d->surfaceId, d->width, d->height, false);
        swapBuffers(c, d->config->exchange);
        if (k)
            bindCurrent(k);
    }
    else
        swapBuffers(c, d->config->exchange);
    d->sbc++;
    if (d->kind == DRAW_WINDOW)
        present(c, d, true);
    throttle(d, minMsc);
    if (d->kind == DRAW_WINDOW)
    {
        swapEvent(d, d->lastSwapUst, d->lastSwapMsc);
        // A resized window: buffers of the new size for the next frame (also when a glXQueryDrawable saw the
        // new size first).
        updateSize(d);
        if (bound && k && (d->width != d->surfW || d->height != d->surfH))
            bindCurrent(k);
    }
}
} // namespace

GLXAPI void glXWaitGL(void)
{
    GLXCtx *k = t_state.ctx;
    if (!k)
        return;
    finish(k->conn);
}

GLXAPI void glXWaitX(void)
{
    GLXCtx *k = t_state.ctx;
    if (!k)
        return;
    XSync(t_state.dpy, False);
    // X rendering to a pixmap drawable becomes visible to GL.
    if (k->draw && k->draw->kind == DRAW_PIXMAP)
        loadPixmap(k, k->draw);
    // X requests that resized the window take effect for GL now (glretrace resizes, then calls glXWaitX before drawing).
    for (GLXDraw *x : {k->draw, k->read})
        if (x && x->kind == DRAW_WINDOW)
            updateSize(x);
    if ((k->draw && (k->draw->width != k->draw->surfW || k->draw->height != k->draw->surfH)) ||
        (k->read && (k->read->width != k->read->surfW || k->read->height != k->read->surfH)))
        bindCurrent(k);
}

GLXAPI void glXUseXFont(Font font, int first, int count, int listBase);

GLXAPI void glXCopySubBufferMESA(Display *dpy, GLXDrawable drawable, int x, int y, int width, int height)
{
    GLXDraw *d = findDrawable(dpy, drawable);
    if (!d)
    {
        raiseXError(dpy, GLXBadDrawable, X_GLXSwapBuffers, drawable, true);
        return;
    }
    bool bound    = false;
    Connection *c = connectionFor(d, &bound);
    if (!c || d->kind != DRAW_WINDOW)
        return;
    std::vector<uint8_t> px;
    int w = 0, h = 0;
    if (!readSurface(c, d->surfaceId, false, px, &w, &h))
        return;
    // GL rectangle (origin bottom left) -> X rectangle.
    const int x0 = std::max(0, x), x1 = std::min(w, x + width);
    const int y0 = std::max(0, y), y1 = std::min(h, y + height);
    if (x1 <= x0 || y1 <= y0)
        return;
    const int top = h - y1;
    // The front buffer gets the rectangle too: copy it into the GL front buffer (read the front, patch, write back).
    std::vector<uint8_t> front;
    int fw = 0, fh = 0;
    if (readSurface(c, d->surfaceId, true, front, &fw, &fh) && fw == w && fh == h)
    {
        for (int yy = top; yy < top + (y1 - y0); yy++)
            memcpy(&front[((size_t)yy * (size_t)w + (size_t)x0) * 4], &px[((size_t)yy * (size_t)w + (size_t)x0) * 4], (size_t)(x1 - x0) * 4);
        writeSurface(c, d->surfaceId, true, w, h, front.data());
        putPixels(d, front.data(), w, h, x0, top, x1 - x0, y1 - y0, x0, top);
    }
    else
        putPixels(d, px.data(), w, h, x0, top, x1 - x0, y1 - y0, x0, top);
}

// --- swap control ---

GLXAPI void glXSwapIntervalEXT(Display *dpy, GLXDrawable drawable, int interval)
{
    GLXDraw *d = findDrawable(dpy, drawable);
    if (!d && isWindow(dpy, drawable))
    {
        int w = 0, h = 0;
        nativeGeometry(dpy, drawable, &w, &h, nullptr);
        d = newDrawable(dpy, drawable, DRAW_WINDOW, drawable, displayInfo(dpy)->screens[(size_t)DefaultScreen(dpy)].configs[0], w, h);
    }
    if (!d)
    {
        raiseXError(dpy, GLXBadDrawable, X_GLXChangeDrawableAttributes, drawable, true);
        return;
    }
    d->swapInterval = interval;
}

GLXAPI int glXSwapIntervalMESA(unsigned int interval)
{
    GLXDraw *d = t_state.draw;
    if (!t_state.ctx)
        return GLX_BAD_CONTEXT;
    if ((int)interval < 0)
        return GLX_BAD_VALUE;
    if (d)
        d->swapInterval = (int)interval;
    return 0;
}

GLXAPI int glXGetSwapIntervalMESA(void)
{
    GLXDraw *d = t_state.draw;
    return t_state.ctx && d ? std::max(0, d->swapInterval) : 0;
}

GLXAPI int glXSwapIntervalSGI(int interval)
{
    if (!t_state.ctx)
        return GLX_BAD_CONTEXT;
    if (interval <= 0)
        return GLX_BAD_VALUE;
    if (t_state.draw)
        t_state.draw->swapInterval = interval;
    return 0;
}

// --- OML_sync_control / SGI_video_sync (a virtual 60 Hz refresh) ---

GLXAPI Bool glXGetSyncValuesOML(Display *dpy, GLXDrawable drawable, int64_t *ust, int64_t *msc, int64_t *sbc)
{
    GLXDraw *d = findDrawable(dpy, drawable);
    if (!d && !isWindow(dpy, drawable))
        return False;
    const int64_t m = currentMsc();
    if (ust)
        *ust = mscUst(m);
    if (msc)
        *msc = m;
    if (sbc)
        *sbc = d ? d->sbc : 0;
    return True;
}

GLXAPI Bool glXGetMscRateOML(Display *dpy, GLXDrawable drawable, int32_t *numerator, int32_t *denominator)
{
    (void)dpy;
    (void)drawable;
    if (numerator)
        *numerator = 60;
    if (denominator)
        *denominator = 1;
    return True;
}

namespace
{
// The first msc >= now with msc % divisor == remainder (divisor > 0), or target_msc.
int64_t nextMsc(int64_t target, int64_t divisor, int64_t remainder)
{
    int64_t cur = currentMsc();
    if (divisor == 0 || cur < target)
        return std::max(cur, target);
    int64_t m = cur - (cur % divisor) + remainder;
    if (m <= cur)
        m += divisor;
    return m;
}
} // namespace

GLXAPI int64_t glXSwapBuffersMscOML(Display *dpy, GLXDrawable drawable, int64_t target_msc, int64_t divisor, int64_t remainder)
{
    GLXDraw *d = findDrawable(dpy, drawable);
    if (target_msc < 0 || divisor < 0 || remainder < 0 || (divisor > 0 && remainder >= divisor))
    {
        raiseXError(dpy, BadValue, X_GLXSwapBuffers, drawable, false);
        return -1;
    }
    if (target_msc == 0 && divisor == 0)
    {
        // As glXSwapBuffers (swap interval included).
        glXSwapBuffers(dpy, drawable);
        return d ? d->sbc : 0;
    }
    swapImpl(dpy, drawable, nextMsc(target_msc, divisor, remainder));
    return d ? d->sbc : 0;
}

GLXAPI Bool glXWaitForMscOML(Display *dpy, GLXDrawable drawable, int64_t target_msc, int64_t divisor, int64_t remainder, int64_t *ust,
                             int64_t *msc, int64_t *sbc)
{
    if (target_msc < 0 || divisor < 0 || remainder < 0 || (divisor > 0 && remainder >= divisor))
    {
        raiseXError(dpy, BadValue, X_GLXSwapBuffers, drawable, false);
        return False;
    }
    sleepUntilMsc(nextMsc(target_msc, divisor, remainder));
    return glXGetSyncValuesOML(dpy, drawable, ust, msc, sbc);
}

GLXAPI Bool glXWaitForSbcOML(Display *dpy, GLXDrawable drawable, int64_t target_sbc, int64_t *ust, int64_t *msc, int64_t *sbc)
{
    if (target_sbc < 0)
    {
        raiseXError(dpy, BadValue, X_GLXSwapBuffers, drawable, false);
        return False;
    }
    // Swaps complete when glXSwapBuffers returns: the values of the last swap.
    GLXDraw *d = findDrawable(dpy, drawable);
    if (!d)
        return glXGetSyncValuesOML(dpy, drawable, ust, msc, sbc);
    if (ust)
        *ust = d->lastSwapUst;
    if (msc)
        *msc = d->lastSwapMsc;
    if (sbc)
        *sbc = d->sbc;
    return True;
}

GLXAPI int glXGetVideoSyncSGI(unsigned int *count)
{
    if (!t_state.ctx || !t_state.draw)
        return GLX_BAD_CONTEXT;
    *count = (unsigned int)currentMsc();
    return 0;
}

GLXAPI int glXWaitVideoSyncSGI(int divisor, int remainder, unsigned int *count)
{
    if (!t_state.ctx || !t_state.draw)
        return GLX_BAD_CONTEXT;
    if (divisor <= 0 || remainder < 0 || remainder >= divisor)
        return GLX_BAD_VALUE;
    const int64_t m = nextMsc(currentMsc() + 1, divisor, remainder);
    sleepUntilMsc(m);
    *count = (unsigned int)currentMsc();
    return 0;
}

// --- EXT_texture_from_pixmap ---

typedef void (*PFNTexImage2D)(GLenum, GLint, GLint, int, int, GLint, GLenum, GLenum, const void *);
typedef void (*PFNGetIntegerv)(GLenum, GLint *);
typedef void (*PFNPixelStorei)(GLenum, GLint);

GLXAPI void glXBindTexImageEXT(Display *dpy, GLXDrawable drawable, int buffer, const int *attribs)
{
    (void)attribs;
    GLXDraw *d = findDrawable(dpy, drawable);
    if (!d || d->kind != DRAW_PIXMAP)
    {
        raiseXError(dpy, GLXBadPixmap, 16, drawable, true);
        return;
    }
    if (d->texTarget == GLX_NONE || d->texFormat == GLX_TEXTURE_FORMAT_NONE_EXT || buffer != GLX_FRONT_LEFT_EXT)
    {
        raiseXError(dpy, BadMatch, 16, drawable, false);
        return;
    }
    GLXCtx *k = t_state.ctx;
    if (!k)
        return;
    // A pixmap rendered by GL (current somewhere) has its rendering in X first.
    if (d->bound && d->lastConn)
        present(d->lastConn, d, false);
    XImage *img   = nullptr;
    const int err = trapErrors(dpy, [&] { img = XGetImage(dpy, d->native, 0, 0, (unsigned)d->width, (unsigned)d->height, AllPlanes, ZPixmap); });
    if (err || !img)
    {
        if (img)
            XDestroyImage(img);
        return;
    }
    std::vector<uint8_t> px((size_t)d->width * (size_t)d->height * 4);
    const bool rgba = d->texFormat == GLX_TEXTURE_FORMAT_RGBA_EXT && img->depth == 32;
    for (int y = 0; y < d->height; y++)
        for (int x = 0; x < d->width; x++)
        {
            const unsigned long p = XGetPixel(img, x, y);
            uint8_t *o            = &px[((size_t)y * (size_t)d->width + (size_t)x) * 4];
            o[0]                  = (uint8_t)(p & 0xff);
            o[1]                  = (uint8_t)((p >> 8) & 0xff);
            o[2]                  = (uint8_t)((p >> 16) & 0xff);
            o[3]                  = rgba ? (uint8_t)((p >> 24) & 0xff) : 0xff;
        }
    XDestroyImage(img);
    PFNTexImage2D texImage = (PFNTexImage2D)lookup("glTexImage2D");
    PFNPixelStorei store   = (PFNPixelStorei)lookup("glPixelStorei");
    PFNGetIntegerv getInt  = (PFNGetIntegerv)lookup("glGetIntegerv");
    // Unpack state for the upload (restored after): tightly packed rows, no unpack buffer.
    const GLenum pnames[] = {0x0CF2 /* UNPACK_ROW_LENGTH */, 0x0CF3 /* SKIP_ROWS */, 0x0CF4 /* SKIP_PIXELS */, 0x0CF5 /* ALIGNMENT */,
                             0x806D /* SKIP_IMAGES */, 0x806E /* IMAGE_HEIGHT */, 0x0CF0 /* SWAP_BYTES */, 0x0CF1 /* LSB_FIRST */};
    GLint saved[8];
    for (int i = 0; i < 8; i++)
    {
        saved[i] = 0;
        getInt(pnames[i], &saved[i]);
        store(pnames[i], i == 3 ? 4 : 0);
    }
    GLint unpackBuffer = 0;
    getInt(0x88EF /* PIXEL_UNPACK_BUFFER_BINDING */, &unpackBuffer);
    typedef void (*PFNBindBuffer)(GLenum, GLuint);
    PFNBindBuffer bindBuffer = (PFNBindBuffer)lookup("glBindBuffer");
    if (unpackBuffer)
        bindBuffer(0x88EC, 0);
    const GLenum target = d->texTarget == GLX_TEXTURE_RECTANGLE_EXT ? 0x84F5 /* TEXTURE_RECTANGLE */ : 0x0DE1 /* TEXTURE_2D */;
    texImage(target, 0, d->texFormat == GLX_TEXTURE_FORMAT_RGBA_EXT ? 0x8058 /* RGBA8 */ : 0x8051 /* RGB8 */, d->width, d->height, 0,
             0x80E1 /* BGRA */, 0x1401 /* UNSIGNED_BYTE */, px.data());
    if (unpackBuffer)
        bindBuffer(0x88EC, (GLuint)unpackBuffer);
    for (int i = 0; i < 8; i++)
        store(pnames[i], saved[i]);
}

GLXAPI void glXReleaseTexImageEXT(Display *dpy, GLXDrawable drawable, int buffer)
{
    (void)buffer;
    GLXDraw *d = findDrawable(dpy, drawable);
    if (!d || d->kind != DRAW_PIXMAP)
        raiseXError(dpy, GLXBadPixmap, 16, drawable, true);
}

// --- MESA_query_renderer ---

GLXAPI Bool glXQueryCurrentRendererIntegerMESA(int attribute, unsigned int *value);
GLXAPI Bool glXQueryRendererIntegerMESA(Display *dpy, int screen, int renderer, int attribute, unsigned int *value)
{
    (void)dpy;
    (void)screen;
    if (renderer != 0 || !value)
        return False;
    switch (attribute)
    {
    case GLX_RENDERER_VENDOR_ID_MESA: value[0] = 0xffffffff; return True;
    case GLX_RENDERER_DEVICE_ID_MESA: value[0] = 0xffffffff; return True;
    case GLX_RENDERER_VERSION_MESA: value[0] = 0; value[1] = 1; value[2] = 0; return True;
    case GLX_RENDERER_ACCELERATED_MESA: value[0] = 1; return True;
    case GLX_RENDERER_VIDEO_MEMORY_MESA: value[0] = 2048; return True;
    case GLX_RENDERER_UNIFIED_MEMORY_ARCHITECTURE_MESA: value[0] = 0; return True;
    case GLX_RENDERER_PREFERRED_PROFILE_MESA: value[0] = GLX_CONTEXT_CORE_PROFILE_BIT_ARB; return True;
    case GLX_RENDERER_OPENGL_CORE_PROFILE_VERSION_MESA:
    case GLX_RENDERER_OPENGL_COMPATIBILITY_PROFILE_VERSION_MESA: value[0] = 4; value[1] = 6; return True;
    case GLX_RENDERER_OPENGL_ES_PROFILE_VERSION_MESA: value[0] = 0; value[1] = 0; return True;
    case GLX_RENDERER_OPENGL_ES2_PROFILE_VERSION_MESA: value[0] = 3; value[1] = 2; return True;
    default: return False;
    }
}

GLXAPI Bool glXQueryCurrentRendererIntegerMESA(int attribute, unsigned int *value)
{
    if (!t_state.ctx)
        return False;
    return glXQueryRendererIntegerMESA(t_state.dpy, t_state.ctx->screen, 0, attribute, value);
}

GLXAPI const char *glXQueryRendererStringMESA(Display *dpy, int screen, int renderer, int attribute)
{
    (void)dpy;
    (void)screen;
    if (renderer != 0)
        return nullptr;
    switch (attribute)
    {
    case GLX_RENDERER_VENDOR_ID_MESA: return "twilight";
    case GLX_RENDERER_DEVICE_ID_MESA: return "twilight (WebGPU)";
    default: return nullptr;
    }
}

GLXAPI const char *glXQueryCurrentRendererStringMESA(int attribute)
{
    if (!t_state.ctx)
        return nullptr;
    return glXQueryRendererStringMESA(t_state.dpy, t_state.ctx->screen, 0, attribute);
}

// --- SGIX_fbconfig ---

GLXAPI int glXGetFBConfigAttribSGIX(Display *dpy, void *config, int attribute, int *value)
{
    return glXGetFBConfigAttrib(dpy, config, attribute, value);
}

GLXAPI void **glXChooseFBConfigSGIX(Display *dpy, int screen, int *attribList, int *nitems)
{
    return glXChooseFBConfig(dpy, screen, attribList, nitems);
}

GLXAPI XVisualInfo *glXGetVisualFromFBConfigSGIX(Display *dpy, void *config)
{
    return glXGetVisualFromFBConfig(dpy, config);
}

GLXAPI void *glXGetFBConfigFromVisualSGIX(Display *dpy, XVisualInfo *vis)
{
    return (void *)configForVisual(dpy, vis);
}

GLXAPI void *glXCreateContextWithConfigSGIX(Display *dpy, void *config, int renderType, void *shareList, Bool direct)
{
    return glXCreateNewContext(dpy, config, renderType, shareList, direct);
}

GLXAPI GLXPixmap glXCreateGLXPixmapWithConfigSGIX(Display *dpy, void *config, Pixmap pixmap)
{
    return glXCreatePixmap(dpy, config, pixmap, nullptr);
}

// --- glXUseXFont: display lists of glBitmap images of the font's glyphs ---

typedef void (*PFNNewList)(GLuint, GLenum);
typedef void (*PFNEndList)(void);
typedef void (*PFNBitmap)(int, int, float, float, float, float, const GLubyte *);

GLXAPI void glXUseXFont(Font font, int first, int count, int listBase)
{
    Display *dpy = t_state.dpy;
    if (!t_state.ctx || !dpy)
        return;
    XFontStruct *fs = nullptr;
    if (trapErrors(dpy, [&] { fs = XQueryFont(dpy, font); }) || !fs)
    {
        raiseXError(dpy, BadFont, X_GLXUseXFont, font, false);
        return;
    }
    PFNNewList newList  = (PFNNewList)lookup("glNewList");
    PFNEndList endList  = (PFNEndList)lookup("glEndList");
    PFNBitmap bitmap    = (PFNBitmap)lookup("glBitmap");
    PFNPixelStorei store = (PFNPixelStorei)lookup("glPixelStorei");
    PFNGetIntegerv getInt = (PFNGetIntegerv)lookup("glGetIntegerv");
    const GLenum pnames[] = {0x0CF2, 0x0CF3, 0x0CF4, 0x0CF5, 0x0CF0, 0x0CF1};
    GLint saved[6];
    for (int i = 0; i < 6; i++)
    {
        saved[i] = 0;
        getInt(pnames[i], &saved[i]);
    }
    store(0x0CF2, 0);
    store(0x0CF3, 0);
    store(0x0CF4, 0);
    store(0x0CF5, 1);
    store(0x0CF0, 0);
    store(0x0CF1, 0);
    const Window root = RootWindow(dpy, DefaultScreen(dpy));
    const int maxW = std::max(1, fs->max_bounds.rbearing - fs->min_bounds.lbearing);
    const int maxH = std::max(1, fs->max_bounds.ascent + fs->max_bounds.descent);
    Pixmap pm      = XCreatePixmap(dpy, root, (unsigned)maxW, (unsigned)maxH, 1);
    XGCValues v;
    v.foreground = 0;
    v.background = 0;
    v.font       = font;
    GC gc        = XCreateGC(dpy, pm, GCForeground | GCBackground | GCFont, &v);
    for (int i = 0; i < count; i++)
    {
        const unsigned c = (unsigned)(first + i);
        const XCharStruct *ch = nullptr;
        if (fs->per_char && c >= fs->min_char_or_byte2 && c <= fs->max_char_or_byte2)
            ch = &fs->per_char[c - fs->min_char_or_byte2];
        else if (!fs->per_char)
            ch = &fs->max_bounds;
        newList((GLuint)(listBase + i), 0x1300 /* GL_COMPILE */);
        if (ch)
        {
            const int w = ch->rbearing - ch->lbearing, h = ch->ascent + ch->descent;
            std::vector<GLubyte> bits;
            if (w > 0 && h > 0)
            {
                XSetForeground(dpy, gc, 0);
                XFillRectangle(dpy, pm, gc, 0, 0, (unsigned)maxW, (unsigned)maxH);
                XSetForeground(dpy, gc, 1);
                char s = (char)c;
                XDrawString(dpy, pm, gc, -ch->lbearing, ch->ascent, &s, 1);
                XImage *img = XGetImage(dpy, pm, 0, 0, (unsigned)w, (unsigned)h, 1, XYPixmap);
                const int stride = (w + 7) / 8;
                bits.assign((size_t)stride * (size_t)h, 0);
                if (img)
                {
                    for (int y = 0; y < h; y++)
                        for (int x = 0; x < w; x++)
                            if (XGetPixel(img, x, y))
                                bits[(size_t)(h - 1 - y) * (size_t)stride + (size_t)(x / 8)] |= (GLubyte)(0x80 >> (x % 8));
                    XDestroyImage(img);
                }
            }
            bitmap(w > 0 ? w : 0, h > 0 ? h : 0, (float)-ch->lbearing, (float)ch->descent, (float)ch->width, 0.0f,
                   bits.empty() ? nullptr : bits.data());
        }
        endList();
    }
    XFreeGC(dpy, gc);
    XFreePixmap(dpy, pm);
    XFreeFontInfo(nullptr, fs, 1);
    for (int i = 0; i < 6; i++)
        store(pnames[i], saved[i]);
}

// --- proc addresses ---

namespace
{
GLXproc glxProc(const char *name);
}

GLXAPI GLXproc glXGetProcAddressARB(const GLubyte *procname)
{
    if (!procname)
        return nullptr;
    const char *n = (const char *)procname;
    if (n[0] == 'g' && n[1] == 'l' && n[2] == 'X')
        return glxProc(n);
    return lookup(n);
}

GLXAPI GLXproc glXGetProcAddress(const GLubyte *procname)
{
    return glXGetProcAddressARB(procname);
}

namespace
{
GLXproc glxProc(const char *name)
{
#define F(f) {#f, (GLXproc)f}
    static const struct
    {
        const char *name;
        GLXproc fn;
    } table[] = {
        F(glXQueryExtension), F(glXQueryVersion), F(glXQueryExtensionsString), F(glXGetClientString), F(glXQueryServerString),
        F(glXChooseVisual), F(glXGetConfig), F(glXGetFBConfigs), F(glXGetFBConfigAttrib), F(glXGetVisualFromFBConfig),
        F(glXChooseFBConfig), F(glXCreateContext), F(glXCreateNewContext), F(glXCreateContextAttribsARB), F(glXDestroyContext),
        F(glXMakeCurrent), F(glXMakeContextCurrent), F(glXMakeCurrentReadSGI), F(glXGetCurrentContext), F(glXGetCurrentDrawable),
        F(glXGetCurrentReadDrawable), F(glXGetCurrentReadDrawableSGI), F(glXGetCurrentDisplay), F(glXGetCurrentDisplayEXT),
        F(glXIsDirect), F(glXCopyContext), F(glXQueryContext), F(glXQueryContextInfoEXT), F(glXGetContextIDEXT),
        F(glXImportContextEXT), F(glXFreeContextEXT), F(glXCreateGLXPixmap), F(glXCreatePixmap), F(glXDestroyGLXPixmap),
        F(glXDestroyPixmap), F(glXCreateWindow), F(glXDestroyWindow), F(glXCreatePbuffer), F(glXDestroyPbuffer),
        F(glXCreateGLXPbufferSGIX), F(glXDestroyGLXPbufferSGIX), F(glXQueryGLXPbufferSGIX), F(glXQueryDrawable), F(glXSelectEvent),
        F(glXGetSelectedEvent), F(glXSelectEventSGIX), F(glXGetSelectedEventSGIX), F(glXSwapBuffers), F(glXWaitGL), F(glXWaitX),
        F(glXUseXFont), F(glXCopySubBufferMESA), F(glXSwapIntervalEXT), F(glXSwapIntervalMESA), F(glXGetSwapIntervalMESA),
        F(glXSwapIntervalSGI), F(glXGetSyncValuesOML), F(glXGetMscRateOML), F(glXSwapBuffersMscOML), F(glXWaitForMscOML),
        F(glXWaitForSbcOML), F(glXGetVideoSyncSGI), F(glXWaitVideoSyncSGI), F(glXBindTexImageEXT), F(glXReleaseTexImageEXT),
        F(glXQueryRendererIntegerMESA), F(glXQueryCurrentRendererIntegerMESA), F(glXQueryRendererStringMESA),
        F(glXQueryCurrentRendererStringMESA), F(glXGetFBConfigAttribSGIX), F(glXChooseFBConfigSGIX), F(glXGetVisualFromFBConfigSGIX),
        F(glXGetFBConfigFromVisualSGIX), F(glXCreateContextWithConfigSGIX), F(glXCreateGLXPixmapWithConfigSGIX),
        F(glXGetProcAddressARB), F(glXGetProcAddress),
    };
#undef F
    for (const auto &e : table)
        if (strcmp(e.name, name) == 0)
            return e.fn;
    return nullptr;
}
} // namespace
