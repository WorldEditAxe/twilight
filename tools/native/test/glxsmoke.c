/* GLX smoke test of the native shim: windows (presentation checked with XGetImage), resizing, pixmaps, pbuffers,
 * shared contexts, glXCreateContextAttribsARB profiles and errors. Needs an X server ($DISPLAY, e.g. Xvfb).
 *   cc -o glxsmoke tools/native/test/glxsmoke.c -L<shim> -lGL -lX11
 *   LD_LIBRARY_PATH=<shim> ./glxsmoke        -> "glxsmoke: ok"
 */
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef unsigned int GLenum;
typedef unsigned int GLuint;
typedef int GLint;
typedef int GLsizei;
typedef float GLfloat;
typedef unsigned char GLubyte;
typedef unsigned int GLbitfield;
typedef struct __GLXcontextRec *GLXContext;
typedef struct __GLXFBConfigRec *GLXFBConfig;
typedef XID GLXDrawable;
typedef XID GLXPixmap;
typedef XID GLXPbuffer;

#define GL_COLOR_BUFFER_BIT 0x4000
#define GL_RGBA 0x1908
#define GL_UNSIGNED_BYTE 0x1401
#define GL_VERSION 0x1F02
#define GL_RENDERER 0x1F01
#define GL_TEXTURE_2D 0x0DE1
#define GL_FRONT 0x0404
#define GL_BACK 0x0405
#define GL_CONTEXT_PROFILE_MASK 0x9126
#define GLX_RGBA 4
#define GLX_DOUBLEBUFFER 5
#define GLX_RED_SIZE 8
#define GLX_DEPTH_SIZE 12
#define GLX_DRAWABLE_TYPE 0x8010
#define GLX_PBUFFER_BIT 0x4
#define GLX_PIXMAP_BIT 0x2
#define GLX_WINDOW_BIT 0x1
#define GLX_PBUFFER_WIDTH 0x8041
#define GLX_PBUFFER_HEIGHT 0x8040
#define GLX_WIDTH 0x801D
#define GLX_CONTEXT_MAJOR_VERSION_ARB 0x2091
#define GLX_CONTEXT_MINOR_VERSION_ARB 0x2092
#define GLX_CONTEXT_PROFILE_MASK_ARB 0x9126
#define GLX_CONTEXT_CORE_PROFILE_BIT_ARB 1

extern Bool glXQueryVersion(Display *, int *, int *);
extern const char *glXQueryExtensionsString(Display *, int);
extern XVisualInfo *glXChooseVisual(Display *, int, int *);
extern GLXContext glXCreateContext(Display *, XVisualInfo *, GLXContext, Bool);
extern Bool glXMakeCurrent(Display *, GLXDrawable, GLXContext);
extern Bool glXMakeContextCurrent(Display *, GLXDrawable, GLXDrawable, GLXContext);
extern void glXSwapBuffers(Display *, GLXDrawable);
extern void glXDestroyContext(Display *, GLXContext);
extern GLXFBConfig *glXChooseFBConfig(Display *, int, const int *, int *);
extern GLXPbuffer glXCreatePbuffer(Display *, GLXFBConfig, const int *);
extern void glXDestroyPbuffer(Display *, GLXPbuffer);
extern GLXPixmap glXCreateGLXPixmap(Display *, XVisualInfo *, Pixmap);
extern void glXDestroyGLXPixmap(Display *, GLXPixmap);
extern void glXQueryDrawable(Display *, GLXDrawable, int, unsigned int *);
extern void (*glXGetProcAddressARB(const GLubyte *))(void);
extern void glClearColor(GLfloat, GLfloat, GLfloat, GLfloat);
extern void glClear(GLbitfield);
extern void glFinish(void);
extern void glFlush(void);
extern void glReadPixels(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void *);
extern const GLubyte *glGetString(GLenum);
extern void glGetIntegerv(GLenum, GLint *);
extern void glGenTextures(GLsizei, GLuint *);
extern GLubyte glIsTexture(GLuint);
extern void glBindTexture(GLenum, GLuint);
extern void glReadBuffer(GLenum);

typedef GLXContext (*CreateAttribs)(Display *, GLXFBConfig, GLXContext, Bool, const int *);

static int failures = 0;
#define CHECK(c, ...)                                                                                                  \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(c))                                                                                                      \
        {                                                                                                              \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                                       \
            fprintf(stderr, __VA_ARGS__);                                                                              \
            fprintf(stderr, "\n");                                                                                     \
            failures++;                                                                                                \
        }                                                                                                              \
    } while (0)

static unsigned long windowPixel(Display *dpy, Drawable w, int x, int y)
{
    XSync(dpy, False);
    XImage *img = XGetImage(dpy, w, x, y, 1, 1, AllPlanes, ZPixmap);
    if (!img)
        return 0xdeadbeef;
    unsigned long p = XGetPixel(img, 0, 0) & 0xffffff;
    XDestroyImage(img);
    return p;
}

static int lastError = 0;
static int onError(Display *dpy, XErrorEvent *e)
{
    (void)dpy;
    lastError = e->error_code;
    return 0;
}

int main(void)
{
    Display *dpy = XOpenDisplay(NULL);
    if (!dpy)
    {
        fprintf(stderr, "no X display\n");
        return 2;
    }
    int major = 0, minor = 0;
    CHECK(glXQueryVersion(dpy, &major, &minor) && major == 1 && minor >= 3, "GLX version %d.%d", major, minor);
    printf("GLX %d.%d: %s\n", major, minor, glXQueryExtensionsString(dpy, DefaultScreen(dpy)));
    int attrs[] = {GLX_RGBA, GLX_DOUBLEBUFFER, GLX_RED_SIZE, 8, GLX_DEPTH_SIZE, 16, None};
    XVisualInfo *vi = glXChooseVisual(dpy, DefaultScreen(dpy), attrs);
    CHECK(vi != NULL, "glXChooseVisual");
    if (!vi)
        return 1;
    Window root = RootWindow(dpy, vi->screen);
    XSetWindowAttributes swa;
    swa.colormap     = XCreateColormap(dpy, root, vi->visual, AllocNone);
    swa.border_pixel = 0;
    swa.event_mask   = StructureNotifyMask | ExposureMask;
    Window win = XCreateWindow(dpy, root, 0, 0, 64, 48, 0, vi->depth, InputOutput, vi->visual, CWColormap | CWBorderPixel | CWEventMask, &swa);
    XMapWindow(dpy, win);
    XSync(dpy, False);

    GLXContext ctx = glXCreateContext(dpy, vi, NULL, True);
    CHECK(ctx != NULL, "glXCreateContext");
    CHECK(glXMakeCurrent(dpy, win, ctx), "glXMakeCurrent");
    printf("GL_VERSION %s | GL_RENDERER %s\n", glGetString(GL_VERSION), glGetString(GL_RENDERER));
    GLint vp[4] = {0};
    glGetIntegerv(0x0BA2 /* GL_VIEWPORT */, vp);
    CHECK(vp[2] == 64 && vp[3] == 48, "initial viewport %dx%d", vp[2], vp[3]);

    // Clear red, swap: the window shows red.
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glXSwapBuffers(dpy, win);
    unsigned long p = windowPixel(dpy, win, 10, 10);
    CHECK(p == 0xff0000, "window after swap: %06lx", p);
    // Back buffer drawn green but not swapped: the window stays red; front buffer readback is red.
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glFinish();
    p = windowPixel(dpy, win, 10, 10);
    CHECK(p == 0xff0000, "window before swap: %06lx", p);
    unsigned char px[4] = {0};
    glReadBuffer(GL_FRONT);
    glReadPixels(5, 5, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(px[0] == 255 && px[1] == 0, "front buffer %d,%d,%d", px[0], px[1], px[2]);
    glReadBuffer(GL_BACK);
    glXSwapBuffers(dpy, win);
    p = windowPixel(dpy, win, 10, 10);
    CHECK(p == 0x00ff00, "window after 2nd swap: %06lx", p);

    // Resize: the next frame has the new size.
    XResizeWindow(dpy, win, 100, 80);
    XSync(dpy, False);
    glXSwapBuffers(dpy, win); // the size is picked up after a swap
    unsigned int w = 0;
    glXQueryDrawable(dpy, win, GLX_WIDTH, &w);
    CHECK(w == 100, "GLX_WIDTH after resize: %u", w);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glXSwapBuffers(dpy, win);
    p = windowPixel(dpy, win, 95, 75);
    CHECK(p == 0x0000ff, "resized window corner: %06lx", p);

    // Shared context: texture names are shared.
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    GLXContext ctx2 = glXCreateContext(dpy, vi, ctx, True);
    CHECK(ctx2 != NULL, "shared glXCreateContext");
    CHECK(glXMakeCurrent(dpy, win, ctx2), "glXMakeCurrent(ctx2)");
    CHECK(glIsTexture(tex), "texture %u not shared", tex);
    // Both contexts draw to the same window buffers.
    glClearColor(1, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    CHECK(glXMakeCurrent(dpy, win, ctx), "back to ctx");
    glReadPixels(5, 5, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(px[0] == 255 && px[1] == 255 && px[2] == 0, "shared back buffer %d,%d,%d", px[0], px[1], px[2]);

    // Pbuffer through FBConfigs.
    int fbattrs[] = {GLX_DRAWABLE_TYPE, GLX_PBUFFER_BIT, GLX_RED_SIZE, 8, GLX_DOUBLEBUFFER, True, None};
    int n = 0;
    GLXFBConfig *cfgs = glXChooseFBConfig(dpy, DefaultScreen(dpy), fbattrs, &n);
    CHECK(cfgs && n > 0, "glXChooseFBConfig pbuffer");
    if (cfgs && n > 0)
    {
        int pattrs[] = {GLX_PBUFFER_WIDTH, 32, GLX_PBUFFER_HEIGHT, 16, None};
        GLXPbuffer pb = glXCreatePbuffer(dpy, cfgs[0], pattrs);
        CreateAttribs create = (CreateAttribs)glXGetProcAddressARB((const GLubyte *)"glXCreateContextAttribsARB");
        int cattrs[] = {GLX_CONTEXT_MAJOR_VERSION_ARB, 3, GLX_CONTEXT_MINOR_VERSION_ARB, 3, GLX_CONTEXT_PROFILE_MASK_ARB,
                        GLX_CONTEXT_CORE_PROFILE_BIT_ARB, None};
        GLXContext core = create(dpy, cfgs[0], NULL, True, cattrs);
        CHECK(core != NULL, "glXCreateContextAttribsARB core 3.3");
        CHECK(glXMakeContextCurrent(dpy, pb, pb, core), "pbuffer current");
        GLint mask = 0;
        glGetIntegerv(GL_CONTEXT_PROFILE_MASK, &mask);
        CHECK(mask == 1, "core profile mask %d", mask);
        unsigned int pw = 0;
        glXQueryDrawable(dpy, pb, GLX_WIDTH, &pw);
        CHECK(pw == 32, "pbuffer width %u", pw);
        glClearColor(0, 0, 1, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glReadPixels(31, 15, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        CHECK(px[2] == 255 && px[0] == 0, "pbuffer %d,%d,%d", px[0], px[1], px[2]);
        // Invalid version: BadMatch through the error handler.
        int (*old)(Display *, XErrorEvent *) = XSetErrorHandler(onError);
        int bad[] = {GLX_CONTEXT_MAJOR_VERSION_ARB, 2, GLX_CONTEXT_MINOR_VERSION_ARB, 7, None};
        lastError = 0;
        GLXContext none = create(dpy, cfgs[0], NULL, True, bad);
        XSync(dpy, False);
        CHECK(none == NULL && lastError == BadMatch, "version 2.7: %p, error %d", (void *)none, lastError);
        XSetErrorHandler(old);
        glXMakeContextCurrent(dpy, None, None, NULL);
        glXDestroyContext(dpy, core);
        glXDestroyPbuffer(dpy, pb);
        XFree(cfgs);
    }

    // GLX pixmap: GL rendering reaches the X pixmap at glFinish.
    {
        int pattr[] = {GLX_RGBA, GLX_RED_SIZE, 8, None};
        XVisualInfo *pvi = glXChooseVisual(dpy, DefaultScreen(dpy), pattr);
        CHECK(pvi != NULL, "single-buffered visual");
        if (pvi)
        {
            Pixmap pm = XCreatePixmap(dpy, root, 16, 16, (unsigned)pvi->depth);
            GLXPixmap gp = glXCreateGLXPixmap(dpy, pvi, pm);
            GLXContext pc = glXCreateContext(dpy, pvi, NULL, True);
            CHECK(glXMakeCurrent(dpy, gp, pc), "pixmap current");
            glClearColor(1, 0, 1, 1);
            glClear(GL_COLOR_BUFFER_BIT);
            glFinish();
            p = windowPixel(dpy, pm, 3, 3);
            CHECK(p == 0xff00ff, "pixmap pixel %06lx", p);
            glXMakeCurrent(dpy, None, NULL);
            glXDestroyContext(dpy, pc);
            glXDestroyGLXPixmap(dpy, gp);
            XFreePixmap(dpy, pm);
            XFree(pvi);
        }
    }

    glXMakeCurrent(dpy, None, NULL);
    glXDestroyContext(dpy, ctx2);
    glXDestroyContext(dpy, ctx);
    XDestroyWindow(dpy, win);
    XFree(vi);
    XCloseDisplay(dpy);
    if (failures)
    {
        printf("glxsmoke: %d failures\n", failures);
        return 1;
    }
    printf("glxsmoke: ok\n");
    return 0;
}
