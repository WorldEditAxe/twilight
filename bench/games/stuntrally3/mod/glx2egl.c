/* glx2egl.c: a GLX-on-EGL shim for LD_PRELOAD, so that a GLX program renders on a GPU context without a GLX-capable X server.
 *
 * Why: Stunt Rally 3 (Ogre-Next, RenderSystem_GL3Plus) creates its OpenGL context with GLX on an X window. The shared Xvfb has
 * no DRI3, so Mesa's GLX there is software (llvmpipe), and Twilight's OpenGL library (libtwilight.so as libGL.so.1 / libGLX.so.0)
 * exports no GLX at all (only EGL and glXGetProcAddress). This shim implements the GLX entry points Ogre's GLX window code uses
 * on top of EGL, with one pbuffer per GLX drawable:
 *
 *   native:   Mesa EGL, platform "surfaceless" on the render node (radeonsi)
 *   Twilight: libEGL.so.1 -> libtwilight.so
 *
 * so both targets take the same code path. The X window (and its events) stays real; nothing is presented to the X server.
 * Self-contained: no GL / GLX / EGL / X11 headers are needed (Xlib and EGL are reached with dlopen / dlsym).
 *
 * glXSwapBuffers: eglSwapBuffers on a pbuffer does not pace anything (a window swap chain would block with two frames in
 * flight). To keep a GPU-bound program from running arbitrarily far ahead of the GPU, a fence is inserted after each swap and the
 * fence of TWB_GLX_INFLIGHT (default 2) swaps ago is waited for. TWB_GLX_INFLIGHT=0 turns that off.
 *
 * Environment: TWB_GLX_INFLIGHT (above), TWB_GLX_VERBOSE=1 (log to stderr), TWB_GLX_EGL_PLATFORM=default (use eglGetDisplay
 * instead of the surfaceless platform), TWB_GLX_SRGB=0 (create the pbuffers without EGL_GL_COLORSPACE_SRGB).
 *
 * sRGB: the one GLXFBConfig says GLX_FRAMEBUFFER_SRGB_CAPABLE, so its drawables are sRGB-capable: the pbuffers are created with
 * EGL_GL_COLORSPACE_SRGB, and GL_FRAMEBUFFER_SRGB encodes the writes to the default framebuffer (EGL_KHR_gl_colorspace). With a
 * linear pbuffer a conforming GL (Twilight) writes linear values there; NVIDIA encodes anyway, which hid the difference.
 *
 * Build: gcc -O2 -fPIC -shared -o libtwb_glx2egl.so glx2egl.c -ldl -lpthread
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EXPORT __attribute__((visibility("default")))

/* ---- minimal X11 / GLX / EGL declarations ---- */
typedef void Display;
typedef unsigned long XID, Window, VisualID;
typedef XID GLXDrawable, GLXPixmap, GLXWindow, GLXPbuffer;
typedef int Bool;
typedef struct fbconfig *GLXFBConfig;
typedef struct glxctx *GLXContext;
typedef void (*fnptr)(void);

typedef struct {
    void *visual;
    VisualID visualid;
    int screen, depth, c_class;
    unsigned long red_mask, green_mask, blue_mask;
    int colormap_size, bits_per_rgb;
} XVisualInfo;

typedef int32_t EGLint;
typedef unsigned int EGLenum, EGLBoolean;
typedef void *EGLDisplay, *EGLConfig, *EGLContext, *EGLSurface;

#define EGL_NONE 0x3038
#define EGL_SURFACE_TYPE 0x3033
#define EGL_PBUFFER_BIT 0x0001
#define EGL_RENDERABLE_TYPE 0x3040
#define EGL_OPENGL_BIT 0x0008
#define EGL_RED_SIZE 0x3024
#define EGL_GREEN_SIZE 0x3023
#define EGL_BLUE_SIZE 0x3022
#define EGL_ALPHA_SIZE 0x3021
#define EGL_DEPTH_SIZE 0x3025
#define EGL_STENCIL_SIZE 0x3026
#define EGL_WIDTH 0x3057
#define EGL_HEIGHT 0x3056
#define EGL_OPENGL_API 0x30A2
#define EGL_CONTEXT_MAJOR_VERSION 0x3098
#define EGL_CONTEXT_MINOR_VERSION 0x30FB
#define EGL_CONTEXT_OPENGL_PROFILE_MASK 0x30FD
#define EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT 0x0001
#define EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT 0x0002
#define EGL_GL_COLORSPACE 0x309D
#define EGL_GL_COLORSPACE_SRGB 0x3089
#define EGL_PLATFORM_SURFACELESS_MESA 0x31DD
#define EGL_DEFAULT_DISPLAY ((void *)0)

/* GLX tokens */
#define GLX_BUFFER_SIZE 2
#define GLX_LEVEL 3
#define GLX_DOUBLEBUFFER 5
#define GLX_STEREO 6
#define GLX_AUX_BUFFERS 7
#define GLX_RED_SIZE 8
#define GLX_GREEN_SIZE 9
#define GLX_BLUE_SIZE 10
#define GLX_ALPHA_SIZE 11
#define GLX_DEPTH_SIZE 12
#define GLX_STENCIL_SIZE 13
#define GLX_CONFIG_CAVEAT 0x20
#define GLX_X_VISUAL_TYPE 0x22
#define GLX_TRANSPARENT_TYPE 0x23
#define GLX_VISUAL_ID 0x800B
#define GLX_SCREEN 0x800C
#define GLX_DRAWABLE_TYPE 0x8010
#define GLX_RENDER_TYPE 0x8011
#define GLX_X_RENDERABLE 0x8012
#define GLX_FBCONFIG_ID 0x8013
#define GLX_MAX_PBUFFER_WIDTH 0x8016
#define GLX_MAX_PBUFFER_HEIGHT 0x8017
#define GLX_MAX_PBUFFER_PIXELS 0x8018
#define GLX_WIDTH 0x801D
#define GLX_HEIGHT 0x801E
#define GLX_SAMPLE_BUFFERS 100000
#define GLX_SAMPLES 100001
#define GLX_FRAMEBUFFER_SRGB_CAPABLE 0x20B2
#define GLX_NONE 0x8000
#define GLX_TRUE_COLOR 0x8002
#define GLX_WINDOW_BIT 1
#define GLX_PIXMAP_BIT 2
#define GLX_PBUFFER_BIT 4
#define GLX_RGBA_BIT 1
#define GLX_CONTEXT_MAJOR_VERSION_ARB 0x2091
#define GLX_CONTEXT_MINOR_VERSION_ARB 0x2092
#define GLX_CONTEXT_PROFILE_MASK_ARB 0x9126
#define GLX_CONTEXT_CORE_PROFILE_BIT_ARB 1
#define GLX_CONTEXT_COMPATIBILITY_PROFILE_BIT_ARB 2

#define FBCONFIG_ID 0x4c /* the one framebuffer configuration */

struct fbconfig { int id; };
static struct fbconfig the_fbconfig = { FBCONFIG_ID };

struct glxctx {
    EGLContext egl;
    EGLConfig cfg;
};

struct drawable {
    struct drawable *next;
    GLXDrawable id;
    EGLSurface surf;
    int w, h;
};

/* ---- lazily bound libraries ---- */
static struct {
    void *(*GetProcAddress)(const char *);
    EGLDisplay (*GetPlatformDisplayEXT)(EGLenum, void *, const EGLint *);
    EGLDisplay (*GetDisplay)(void *);
    EGLBoolean (*Initialize)(EGLDisplay, EGLint *, EGLint *);
    EGLBoolean (*BindAPI)(EGLenum);
    EGLBoolean (*ChooseConfig)(EGLDisplay, const EGLint *, EGLConfig *, EGLint, EGLint *);
    EGLContext (*CreateContext)(EGLDisplay, EGLConfig, EGLContext, const EGLint *);
    EGLBoolean (*DestroyContext)(EGLDisplay, EGLContext);
    EGLSurface (*CreatePbufferSurface)(EGLDisplay, EGLConfig, const EGLint *);
    EGLBoolean (*DestroySurface)(EGLDisplay, EGLSurface);
    EGLBoolean (*MakeCurrent)(EGLDisplay, EGLSurface, EGLSurface, EGLContext);
    EGLBoolean (*SwapBuffers)(EGLDisplay, EGLSurface);
    EGLBoolean (*SwapInterval)(EGLDisplay, EGLint);
    EGLint (*GetError)(void);
    const char *(*QueryString)(EGLDisplay, EGLint);
} egl;

static struct {
    int (*GetGeometry)(Display *, XID, Window *, int *, int *, unsigned *, unsigned *, unsigned *, unsigned *);
    int (*DefaultScreen)(Display *);
    XVisualInfo *(*GetVisualInfo)(Display *, long, XVisualInfo *, int *);
    int (*MatchVisualInfo)(Display *, int, int, int, XVisualInfo *);
} x11;

static struct {
    void *(*FenceSync)(unsigned, unsigned);
    unsigned (*ClientWaitSync)(void *, unsigned, uint64_t);
    void (*DeleteSync)(void *);
    int ok;
} gl;

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static EGLDisplay edpy;
static EGLConfig ecfg;
static int inited, verbose, inflight = 2, srgb;
static struct drawable *drawables;
static __thread struct glxctx *cur_ctx;
static __thread GLXDrawable cur_drawable;
static __thread Display *cur_display;

#define LOG(...) do { if (verbose) { fprintf(stderr, "[glx2egl] " __VA_ARGS__); fputc('\n', stderr); } } while (0)

static int init_x11(void)
{
    static int tried;
    if (tried) return x11.GetGeometry != NULL;
    tried = 1;
    void *h = dlopen("libX11.so.6", RTLD_NOW | RTLD_GLOBAL);
    if (!h) return 0;
    x11.GetGeometry = dlsym(h, "XGetGeometry");
    x11.DefaultScreen = dlsym(h, "XDefaultScreen");
    x11.GetVisualInfo = dlsym(h, "XGetVisualInfo");
    x11.MatchVisualInfo = dlsym(h, "XMatchVisualInfo");
    return x11.GetGeometry && x11.DefaultScreen && x11.GetVisualInfo && x11.MatchVisualInfo;
}

static int init_egl(void)
{
    if (inited) return inited > 0;
    pthread_mutex_lock(&lock);
    if (inited) { pthread_mutex_unlock(&lock); return inited > 0; }
    inited = -1;
    verbose = getenv("TWB_GLX_VERBOSE") != NULL;
    srgb = !getenv("TWB_GLX_SRGB") || strcmp(getenv("TWB_GLX_SRGB"), "0") != 0;
    if (getenv("TWB_GLX_INFLIGHT")) inflight = atoi(getenv("TWB_GLX_INFLIGHT"));
    void *h = dlopen("libEGL.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!h) { fprintf(stderr, "[glx2egl] cannot load libEGL.so.1: %s\n", dlerror()); goto out; }
#define S(n) egl.n = dlsym(h, "egl" #n)
    S(GetProcAddress); S(GetDisplay); S(Initialize); S(BindAPI); S(ChooseConfig); S(CreateContext); S(DestroyContext);
    S(CreatePbufferSurface); S(DestroySurface); S(MakeCurrent); S(SwapBuffers); S(SwapInterval); S(GetError); S(QueryString);
#undef S
    egl.GetPlatformDisplayEXT = dlsym(h, "eglGetPlatformDisplayEXT");
    if (!egl.GetPlatformDisplayEXT && egl.GetProcAddress) egl.GetPlatformDisplayEXT = egl.GetProcAddress("eglGetPlatformDisplayEXT");
    if (!egl.GetProcAddress || !egl.Initialize || !egl.ChooseConfig) { fprintf(stderr, "[glx2egl] incomplete EGL\n"); goto out; }
    const char *plat = getenv("TWB_GLX_EGL_PLATFORM");
    if (egl.GetPlatformDisplayEXT && !(plat && !strcmp(plat, "default")))
        edpy = egl.GetPlatformDisplayEXT(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL);
    EGLint maj = 0, min = 0;
    if (!edpy || !egl.Initialize(edpy, &maj, &min)) {
        LOG("surfaceless platform unavailable, using eglGetDisplay(EGL_DEFAULT_DISPLAY)");
        edpy = egl.GetDisplay(EGL_DEFAULT_DISPLAY);
        if (!edpy || !egl.Initialize(edpy, &maj, &min)) { fprintf(stderr, "[glx2egl] eglInitialize failed\n"); goto out; }
    }
    egl.BindAPI(EGL_OPENGL_API);
    const EGLint ca[] = { EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8,
                          EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8, EGL_DEPTH_SIZE, 24, EGL_STENCIL_SIZE, 8, EGL_NONE };
    EGLint n = 0;
    if (!egl.ChooseConfig(edpy, ca, &ecfg, 1, &n) || n < 1) { fprintf(stderr, "[glx2egl] no EGL pbuffer config\n"); goto out; }
    LOG("EGL %d.%d vendor %s, config %p", maj, min, egl.QueryString ? egl.QueryString(edpy, 0x3053) : "?", ecfg);
    inited = 1;
out:
    pthread_mutex_unlock(&lock);
    return inited > 0;
}

static void init_gl(void)
{
    if (gl.ok || !egl.GetProcAddress) return;
    gl.FenceSync = egl.GetProcAddress("glFenceSync");
    gl.ClientWaitSync = egl.GetProcAddress("glClientWaitSync");
    gl.DeleteSync = egl.GetProcAddress("glDeleteSync");
    gl.ok = gl.FenceSync && gl.ClientWaitSync && gl.DeleteSync ? 1 : -1;
    if (gl.ok < 0) LOG("no GL fence functions: swaps are not paced");
}

static struct drawable *drawable_for(Display *dpy, GLXDrawable id)
{
    struct drawable *d;
    pthread_mutex_lock(&lock);
    for (d = drawables; d; d = d->next)
        if (d->id == id) break;
    if (!d) {
        int w = 1280, h = 720;
        if (init_x11()) {
            Window root; int x, y; unsigned uw, uh, bw, dep;
            if (x11.GetGeometry(dpy, id, &root, &x, &y, &uw, &uh, &bw, &dep) && uw > 0 && uh > 0) { w = (int)uw; h = (int)uh; }
        }
        EGLint pa[8]; int n = 0;
        pa[n++] = EGL_WIDTH; pa[n++] = w; pa[n++] = EGL_HEIGHT; pa[n++] = h;
        if (srgb) { pa[n++] = EGL_GL_COLORSPACE; pa[n++] = EGL_GL_COLORSPACE_SRGB; }
        pa[n++] = EGL_NONE;
        EGLSurface s = egl.CreatePbufferSurface(edpy, ecfg, pa);
        if (!s) LOG("eglCreatePbufferSurface(%dx%d) failed: 0x%x", w, h, egl.GetError());
        d = calloc(1, sizeof *d);
        d->id = id; d->surf = s; d->w = w; d->h = h;
        d->next = drawables; drawables = d;
        LOG("drawable 0x%lx -> pbuffer %dx%d %p", id, w, h, s);
    }
    pthread_mutex_unlock(&lock);
    return d;
}

/* ---- GLX: configurations and visuals ---- */
static int fb_attrib(int attr)
{
    switch (attr) {
    case GLX_FBCONFIG_ID: return FBCONFIG_ID;
    case GLX_BUFFER_SIZE: return 32;
    case GLX_LEVEL: return 0;
    case GLX_DOUBLEBUFFER: return 1;
    case GLX_STEREO: return 0;
    case GLX_AUX_BUFFERS: return 0;
    case GLX_RED_SIZE: case GLX_GREEN_SIZE: case GLX_BLUE_SIZE: case GLX_ALPHA_SIZE: return 8;
    case GLX_DEPTH_SIZE: return 24;
    case GLX_STENCIL_SIZE: return 8;
    case GLX_CONFIG_CAVEAT: return GLX_NONE;
    case GLX_X_VISUAL_TYPE: return GLX_TRUE_COLOR;
    case GLX_TRANSPARENT_TYPE: return GLX_NONE;
    case GLX_DRAWABLE_TYPE: return GLX_WINDOW_BIT | GLX_PIXMAP_BIT | GLX_PBUFFER_BIT;
    case GLX_RENDER_TYPE: return GLX_RGBA_BIT;
    case GLX_X_RENDERABLE: return 1;
    case GLX_SAMPLE_BUFFERS: return 0;
    case GLX_SAMPLES: return 0;
    case GLX_FRAMEBUFFER_SRGB_CAPABLE: return 1;
    case GLX_MAX_PBUFFER_WIDTH: case GLX_MAX_PBUFFER_HEIGHT: return 16384;
    case GLX_MAX_PBUFFER_PIXELS: return 16384 * 16384;
    default: return 0;
    }
}

static VisualID visual_id(Display *dpy)
{
    XVisualInfo vi;
    if (init_x11() && x11.MatchVisualInfo(dpy, x11.DefaultScreen(dpy), 24, 4 /* TrueColor */, &vi)) return vi.visualid;
    return 0;
}

EXPORT GLXFBConfig *glXGetFBConfigs(Display *dpy, int screen, int *n)
{
    (void)dpy; (void)screen;
    GLXFBConfig *a = malloc(sizeof *a);
    a[0] = &the_fbconfig;
    *n = 1;
    return a;
}

EXPORT GLXFBConfig *glXChooseFBConfig(Display *dpy, int screen, const int *attribs, int *n)
{
    (void)dpy; (void)screen;
    /* a request for a specific id gets that one; the rest of the attributes are not filtered (there is one configuration) */
    for (const int *p = attribs; p && *p != 0 /* None */; p += 2)
        if (*p == GLX_FBCONFIG_ID && p[1] != FBCONFIG_ID) { *n = 0; return NULL; }
    return glXGetFBConfigs(dpy, screen, n);
}

EXPORT int glXGetFBConfigAttrib(Display *dpy, GLXFBConfig cfg, int attr, int *value)
{
    (void)cfg;
    if (attr == GLX_VISUAL_ID) { *value = (int)visual_id(dpy); return 0; }
    if (attr == GLX_SCREEN) { *value = 0; return 0; }
    *value = fb_attrib(attr);
    return 0;
}

EXPORT XVisualInfo *glXGetVisualFromFBConfig(Display *dpy, GLXFBConfig cfg)
{
    (void)cfg;
    VisualID id = visual_id(dpy);
    if (!id) return NULL;
    XVisualInfo tmpl; memset(&tmpl, 0, sizeof tmpl);
    tmpl.visualid = id;
    int n = 0;
    XVisualInfo *r = x11.GetVisualInfo(dpy, 1 /* VisualIDMask */, &tmpl, &n);
    return n > 0 ? r : NULL;
}

EXPORT GLXFBConfig glXGetFBConfigFromVisualSGIX(Display *dpy, XVisualInfo *vi)
{
    (void)dpy; (void)vi;
    return &the_fbconfig;
}

EXPORT const char *glXQueryExtensionsString(Display *dpy, int screen)
{
    (void)dpy; (void)screen;
    return "GLX_ARB_create_context GLX_ARB_create_context_profile GLX_ARB_get_proc_address GLX_ARB_multisample "
           "GLX_ARB_framebuffer_sRGB GLX_EXT_framebuffer_sRGB GLX_EXT_swap_control GLX_MESA_swap_control GLX_SGI_swap_control "
           "GLX_SGIX_fbconfig";
}

EXPORT Bool glXQueryExtension(Display *dpy, int *err, int *ev) { (void)dpy; if (err) *err = 0; if (ev) *ev = 0; return 1; }
EXPORT Bool glXQueryVersion(Display *dpy, int *maj, int *min) { (void)dpy; *maj = 1; *min = 4; return 1; }
EXPORT const char *glXGetClientString(Display *dpy, int name) { (void)dpy; (void)name; return "twb glx2egl"; }
EXPORT const char *glXQueryServerString(Display *dpy, int screen, int name) { (void)dpy; (void)screen; (void)name; return "twb glx2egl"; }
EXPORT Bool glXIsDirect(Display *dpy, GLXContext ctx) { (void)dpy; (void)ctx; return 1; }

/* ---- GLX: contexts ---- */
EXPORT GLXContext glXCreateContextAttribsARB(Display *dpy, GLXFBConfig cfg, GLXContext share, Bool direct, const int *attribs)
{
    (void)dpy; (void)cfg; (void)direct;
    if (!init_egl()) return NULL;
    EGLint ca[16]; int n = 0;
    int major = 1, minor = 0, profile = GLX_CONTEXT_CORE_PROFILE_BIT_ARB, have_profile = 0;
    for (const int *p = attribs; p && *p != 0; p += 2) {
        if (*p == GLX_CONTEXT_MAJOR_VERSION_ARB) major = p[1];
        else if (*p == GLX_CONTEXT_MINOR_VERSION_ARB) minor = p[1];
        else if (*p == GLX_CONTEXT_PROFILE_MASK_ARB) { profile = p[1]; have_profile = 1; }
    }
    ca[n++] = EGL_CONTEXT_MAJOR_VERSION; ca[n++] = major;
    ca[n++] = EGL_CONTEXT_MINOR_VERSION; ca[n++] = minor;
    if (have_profile || major >= 3) {
        ca[n++] = EGL_CONTEXT_OPENGL_PROFILE_MASK;
        ca[n++] = profile == GLX_CONTEXT_COMPATIBILITY_PROFILE_BIT_ARB ? EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT
                                                                        : EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT;
    }
    ca[n++] = EGL_NONE;
    egl.BindAPI(EGL_OPENGL_API);
    EGLContext c = egl.CreateContext(edpy, ecfg, share ? share->egl : NULL, ca);
    LOG("create context %d.%d profile %d -> %p (egl error 0x%x)", major, minor, profile, c, c ? 0 : egl.GetError());
    if (!c) return NULL;
    struct glxctx *g = calloc(1, sizeof *g);
    g->egl = c; g->cfg = ecfg;
    return g;
}

EXPORT GLXContext glXCreateNewContext(Display *dpy, GLXFBConfig cfg, int type, GLXContext share, Bool direct)
{
    (void)type;
    int a[] = { GLX_CONTEXT_MAJOR_VERSION_ARB, 3, GLX_CONTEXT_MINOR_VERSION_ARB, 3, GLX_CONTEXT_PROFILE_MASK_ARB,
                GLX_CONTEXT_CORE_PROFILE_BIT_ARB, 0 };
    return glXCreateContextAttribsARB(dpy, cfg, share, direct, a);
}

EXPORT void glXDestroyContext(Display *dpy, GLXContext ctx)
{
    (void)dpy;
    if (!ctx) return;
    if (cur_ctx == ctx) { egl.MakeCurrent(edpy, NULL, NULL, NULL); cur_ctx = NULL; }
    egl.DestroyContext(edpy, ctx->egl);
    free(ctx);
}

EXPORT Bool glXMakeCurrent(Display *dpy, GLXDrawable drawable, GLXContext ctx)
{
    if (!init_egl()) return 0;
    if (!ctx || !drawable) {
        egl.MakeCurrent(edpy, NULL, NULL, NULL);
        cur_ctx = NULL; cur_drawable = 0; cur_display = NULL;
        return 1;
    }
    struct drawable *d = drawable_for(dpy, drawable);
    if (!d->surf) return 0;
    egl.BindAPI(EGL_OPENGL_API);
    if (!egl.MakeCurrent(edpy, d->surf, d->surf, ctx->egl)) { LOG("eglMakeCurrent failed 0x%x", egl.GetError()); return 0; }
    cur_ctx = ctx; cur_drawable = drawable; cur_display = dpy;
    return 1;
}

EXPORT Bool glXMakeContextCurrent(Display *dpy, GLXDrawable draw, GLXDrawable read, GLXContext ctx) { (void)read; return glXMakeCurrent(dpy, draw, ctx); }
EXPORT GLXContext glXGetCurrentContext(void) { return cur_ctx; }
EXPORT GLXDrawable glXGetCurrentDrawable(void) { return cur_drawable; }
EXPORT Display *glXGetCurrentDisplay(void) { return cur_display; }

EXPORT int glXQueryContext(Display *dpy, GLXContext ctx, int attr, int *value)
{
    (void)dpy; (void)ctx;
    *value = attr == GLX_FBCONFIG_ID ? FBCONFIG_ID : 0;
    return 0;
}

EXPORT void glXQueryDrawable(Display *dpy, GLXDrawable drawable, int attr, unsigned int *value)
{
    if (attr == GLX_FBCONFIG_ID) { *value = FBCONFIG_ID; return; }
    if (attr == GLX_WIDTH || attr == GLX_HEIGHT) {
        if (init_x11()) {
            Window root; int x, y; unsigned uw, uh, bw, dep;
            if (x11.GetGeometry(dpy, drawable, &root, &x, &y, &uw, &uh, &bw, &dep)) { *value = attr == GLX_WIDTH ? uw : uh; return; }
        }
        *value = attr == GLX_WIDTH ? 1280 : 720;
        return;
    }
    *value = 0;
}

/* ---- GLX: swap ---- */
static void pace(void)
{
    if (inflight <= 0) return;
    if (!gl.ok) init_gl();
    if (gl.ok < 0) return;
    static __thread void *ring[8];
    static __thread unsigned head;
    if (inflight > 8) inflight = 8;
    void *f = gl.FenceSync(0x9117 /* GL_SYNC_GPU_COMMANDS_COMPLETE */, 0);
    unsigned slot = head++ % (unsigned)inflight;
    void *old = ring[slot]; /* the fence of `inflight` swaps ago */
    ring[slot] = f;
    if (old) {
        gl.ClientWaitSync(old, 1 /* SYNC_FLUSH_COMMANDS_BIT */, 1000000000ull);
        gl.DeleteSync(old);
    }
}

EXPORT void glXSwapBuffers(Display *dpy, GLXDrawable drawable)
{
    if (!inited) return;
    struct drawable *d = drawable_for(dpy, drawable);
    if (d->surf) egl.SwapBuffers(edpy, d->surf);
    pace();
}

/* vsync is always off: the pbuffers are not presented anywhere */
EXPORT void glXSwapIntervalEXT(Display *dpy, GLXDrawable drawable, int interval) { (void)dpy; (void)drawable; (void)interval; if (egl.SwapInterval && edpy) egl.SwapInterval(edpy, 0); }
EXPORT int glXSwapIntervalMESA(unsigned interval) { (void)interval; return 0; }
EXPORT int glXSwapIntervalSGI(int interval) { (void)interval; return 0; }
EXPORT void glXWaitGL(void) {}
EXPORT void glXWaitX(void) {}

/* ---- GLX: function lookup ---- */
static const struct { const char *name; fnptr fn; } own[] = {
    { "glXCreateContextAttribsARB", (fnptr)glXCreateContextAttribsARB },
    { "glXSwapIntervalEXT", (fnptr)glXSwapIntervalEXT },
    { "glXSwapIntervalMESA", (fnptr)glXSwapIntervalMESA },
    { "glXSwapIntervalSGI", (fnptr)glXSwapIntervalSGI },
    { "glXChooseFBConfig", (fnptr)glXChooseFBConfig },
    { "glXGetFBConfigs", (fnptr)glXGetFBConfigs },
    { "glXGetFBConfigAttrib", (fnptr)glXGetFBConfigAttrib },
    { "glXGetVisualFromFBConfig", (fnptr)glXGetVisualFromFBConfig },
    { "glXGetFBConfigFromVisualSGIX", (fnptr)glXGetFBConfigFromVisualSGIX },
    { "glXMakeCurrent", (fnptr)glXMakeCurrent },
    { "glXMakeContextCurrent", (fnptr)glXMakeContextCurrent },
    { "glXSwapBuffers", (fnptr)glXSwapBuffers },
    { "glXDestroyContext", (fnptr)glXDestroyContext },
    { "glXGetCurrentContext", (fnptr)glXGetCurrentContext },
    { "glXGetCurrentDrawable", (fnptr)glXGetCurrentDrawable },
    { "glXGetCurrentDisplay", (fnptr)glXGetCurrentDisplay },
    { "glXQueryExtensionsString", (fnptr)glXQueryExtensionsString },
    { "glXQueryDrawable", (fnptr)glXQueryDrawable },
    { "glXQueryContext", (fnptr)glXQueryContext },
};

EXPORT fnptr glXGetProcAddressARB(const unsigned char *name)
{
    const char *n = (const char *)name;
    if (!n) return NULL;
    for (unsigned i = 0; i < sizeof own / sizeof own[0]; i++)
        if (!strcmp(n, own[i].name)) return own[i].fn;
    if (!strncmp(n, "glX", 3)) return NULL;
    if (!init_egl()) return NULL;
    return (fnptr)egl.GetProcAddress(n);
}

EXPORT fnptr glXGetProcAddress(const unsigned char *name) { return glXGetProcAddressARB(name); }
