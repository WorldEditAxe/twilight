/* EGL on X11 through the native shim: EGL_PLATFORM_X11 display, a window surface (swaps checked with XGetImage,
 * resize) and a pixmap surface (rendering reaches the X pixmap at glFinish).
 *   cc -o eglx11 tools/native/test/eglx11.c -L<shim> -lEGL -lGL -lX11
 *   DISPLAY=:0 LD_LIBRARY_PATH=<shim> ./eglx11     -> "eglx11: ok"
 */
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <stdint.h>
#include <stdio.h>

typedef void *EGLDisplay, *EGLConfig, *EGLContext, *EGLSurface;
typedef int32_t EGLint;
typedef unsigned EGLBoolean, EGLenum;
typedef intptr_t EGLAttrib;
extern EGLDisplay eglGetPlatformDisplay(EGLenum, void *, const EGLAttrib *);
extern EGLBoolean eglInitialize(EGLDisplay, EGLint *, EGLint *);
extern EGLBoolean eglChooseConfig(EGLDisplay, const EGLint *, EGLConfig *, EGLint, EGLint *);
extern EGLBoolean eglGetConfigAttrib(EGLDisplay, EGLConfig, EGLint, EGLint *);
extern EGLBoolean eglBindAPI(EGLenum);
extern EGLContext eglCreateContext(EGLDisplay, EGLConfig, EGLContext, const EGLint *);
extern EGLSurface eglCreatePlatformWindowSurface(EGLDisplay, EGLConfig, void *, const EGLAttrib *);
extern EGLSurface eglCreatePixmapSurface(EGLDisplay, EGLConfig, unsigned long, const EGLint *);
extern EGLBoolean eglMakeCurrent(EGLDisplay, EGLSurface, EGLSurface, EGLContext);
extern EGLBoolean eglSwapBuffers(EGLDisplay, EGLSurface);
extern EGLBoolean eglQuerySurface(EGLDisplay, EGLSurface, EGLint, EGLint *);
extern EGLBoolean eglDestroySurface(EGLDisplay, EGLSurface);
extern EGLBoolean eglTerminate(EGLDisplay);
extern void glClearColor(float, float, float, float);
extern void glClear(unsigned);
extern void glFinish(void);

static int failures;
#define CHECK(c, ...)                                                                                                  \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(c))                                                                                                      \
        {                                                                                                              \
            fprintf(stderr, "FAIL %d: ", __LINE__);                                                                    \
            fprintf(stderr, __VA_ARGS__);                                                                              \
            fprintf(stderr, "\n");                                                                                     \
            failures++;                                                                                                \
        }                                                                                                              \
    } while (0)

static unsigned long pixel(Display *d, Drawable w, int x, int y)
{
    XSync(d, False);
    XImage *img = XGetImage(d, w, x, y, 1, 1, AllPlanes, ZPixmap);
    unsigned long p = img ? XGetPixel(img, 0, 0) & 0xffffff : 0xdeadbeef;
    if (img)
        XDestroyImage(img);
    return p;
}

int main(void)
{
    Display *x = XOpenDisplay(NULL);
    if (!x)
        return 2;
    EGLDisplay dpy = eglGetPlatformDisplay(0x31D5 /* EGL_PLATFORM_X11_KHR */, x, NULL);
    CHECK(dpy && eglInitialize(dpy, NULL, NULL), "initialize");
    const EGLint attrs[] = {0x3033 /* SURFACE_TYPE */, 0x4 | 0x2 /* WINDOW | PIXMAP */, 0x3040, 0x8 /* OPENGL_BIT */, 0x3024, 8, 0x3038};
    EGLConfig cfg;
    EGLint n = 0, vid = 0;
    CHECK(eglChooseConfig(dpy, attrs, &cfg, 1, &n) && n == 1, "window + pixmap config");
    eglGetConfigAttrib(dpy, cfg, 0x302E /* NATIVE_VISUAL_ID */, &vid);
    CHECK(vid != 0, "native visual id");
    eglBindAPI(0x30A2);
    EGLContext ctx = eglCreateContext(dpy, cfg, NULL, NULL);
    Window win = XCreateSimpleWindow(x, DefaultRootWindow(x), 0, 0, 64, 32, 0, 0, 0);
    XMapWindow(x, win);
    XSync(x, False);
    EGLSurface ws = eglCreatePlatformWindowSurface(dpy, cfg, &win, NULL);
    CHECK(ws != NULL, "window surface");
    CHECK(eglMakeCurrent(dpy, ws, ws, ctx), "make current (window)");
    glClearColor(1, 0, 0, 1);
    glClear(0x4000);
    CHECK(eglSwapBuffers(dpy, ws), "swap");
    unsigned long p = pixel(x, win, 60, 30);
    CHECK(p == 0xff0000, "window pixel %06lx", p);
    XResizeWindow(x, win, 100, 50);
    XSync(x, False);
    eglSwapBuffers(dpy, ws); // the new size is used from the next frame
    EGLint w = 0;
    eglQuerySurface(dpy, ws, 0x3057 /* WIDTH */, &w);
    CHECK(w == 100, "window width after resize %d", w);
    glClearColor(0, 0, 1, 1);
    glClear(0x4000);
    eglSwapBuffers(dpy, ws);
    p = pixel(x, win, 95, 45);
    CHECK(p == 0x0000ff, "resized window pixel %06lx", p);

    Pixmap pm = XCreatePixmap(x, DefaultRootWindow(x), 16, 16, (unsigned)DefaultDepth(x, DefaultScreen(x)));
    EGLSurface ps = eglCreatePixmapSurface(dpy, cfg, pm, NULL);
    CHECK(ps != NULL, "pixmap surface");
    CHECK(eglMakeCurrent(dpy, ps, ps, ctx), "make current (pixmap)");
    glClearColor(0, 1, 0, 1);
    glClear(0x4000);
    glFinish();
    p = pixel(x, pm, 8, 8);
    CHECK(p == 0x00ff00, "pixmap pixel %06lx", p);
    eglMakeCurrent(dpy, NULL, NULL, NULL);
    eglDestroySurface(dpy, ps);
    eglDestroySurface(dpy, ws);
    eglTerminate(dpy);
    printf(failures ? "eglx11: %d failure(s)\n" : "eglx11: ok\n", failures);
    return failures ? 1 : 0;
}
