/* libtwprobe.so: LD_PRELOAD frame probe for OpenGL programs.
 *
 * Interposes the three swap entry points a GL program ends its frames with: SDL_GL_SwapWindow (SDL2 programs; SDL reaches the
 * GL library through dlsym on its own handle, so interposing glXSwapBuffers / eglSwapBuffers alone would never see it),
 * glXSwapBuffers and eglSwapBuffers(WithDamage). A call made from inside one of the hooks (SDL's swap calls GLX / EGL) is not
 * counted twice. At the frame TWB_SHOT the picture of the default framebuffer is read (glReadPixels, GL state restored) before
 * the swap. See twb_frames.h for the environment.
 */
#include <dlfcn.h>
#include <pthread.h>

#include "twb_frames.h"

typedef unsigned int GLenum;
typedef unsigned int GLuint;
typedef int GLint;
typedef int GLsizei;
typedef unsigned char GLubyte;

#define GL_RENDERER 0x1F01
#define GL_RGBA 0x1908
#define GL_UNSIGNED_BYTE 0x1401
#define GL_PACK_ROW_LENGTH 0x0D02
#define GL_PACK_SKIP_ROWS 0x0D03
#define GL_PACK_SKIP_PIXELS 0x0D04
#define GL_PACK_ALIGNMENT 0x0D05
#define GL_READ_BUFFER 0x0C02
#define GL_BACK 0x0405
#define GL_PIXEL_PACK_BUFFER 0x88EB
#define GL_PIXEL_PACK_BUFFER_BINDING 0x88ED
#define GL_READ_FRAMEBUFFER 0x8CA8
#define GL_READ_FRAMEBUFFER_BINDING 0x8CAA

struct gl_fns {
    const GLubyte *(*GetString)(GLenum);
    void (*GetIntegerv)(GLenum, GLint *);
    GLenum (*GetError)(void);
    void (*PixelStorei)(GLenum, GLint);
    void (*ReadBuffer)(GLenum);
    void (*ReadPixels)(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void *);
    void (*BindBuffer)(GLenum, GLuint);
    void (*BindFramebuffer)(GLenum, GLuint);
    int ok;
};
static struct gl_fns gl;

static __thread int in_hook;

static void *sym(const char *name)
{
    void *p = dlsym(RTLD_DEFAULT, name);
    if (p)
        return p;
    void *(*sdl_gpa)(const char *) = (void *(*)(const char *))dlsym(RTLD_DEFAULT, "SDL_GL_GetProcAddress");
    if (sdl_gpa && (p = sdl_gpa(name)))
        return p;
    void *(*egl_gpa)(const char *) = (void *(*)(const char *))dlsym(RTLD_DEFAULT, "eglGetProcAddress");
    if (egl_gpa && (p = egl_gpa(name)))
        return p;
    void *(*glx_gpa)(const char *) = (void *(*)(const char *))dlsym(RTLD_DEFAULT, "glXGetProcAddressARB");
    if (glx_gpa && (p = glx_gpa(name)))
        return p;
    return NULL;
}

static void gl_load(void)
{
    if (gl.ok)
        return;
    gl.GetString = sym("glGetString");
    gl.GetIntegerv = sym("glGetIntegerv");
    gl.GetError = sym("glGetError");
    gl.PixelStorei = sym("glPixelStorei");
    gl.ReadBuffer = sym("glReadBuffer");
    gl.ReadPixels = sym("glReadPixels");
    gl.BindBuffer = sym("glBindBuffer");
    gl.BindFramebuffer = sym("glBindFramebuffer");
    gl.ok = gl.GetString && gl.GetIntegerv && gl.PixelStorei && gl.ReadPixels ? 1 : -1;
}

/* The picture of the back buffer, w x h (the caller knows the drawable's size), as PPM. */
static void take_picture(int w, int h)
{
    gl_load();
    if (gl.ok <= 0 || w <= 0 || h <= 0)
        return;
    if (gl.GetError)
        while (gl.GetError() != 0) {
        }
    const GLubyte *r = gl.GetString(GL_RENDERER);
    if (r)
        snprintf(twb.renderer, sizeof twb.renderer, "%s", (const char *)r);
    GLint pack_align = 4, row_len = 0, skip_rows = 0, skip_px = 0, pbo = 0, read_fbo = 0, read_buf = GL_BACK;
    gl.GetIntegerv(GL_PACK_ALIGNMENT, &pack_align);
    gl.GetIntegerv(GL_PACK_ROW_LENGTH, &row_len);
    gl.GetIntegerv(GL_PACK_SKIP_ROWS, &skip_rows);
    gl.GetIntegerv(GL_PACK_SKIP_PIXELS, &skip_px);
    if (gl.BindBuffer)
        gl.GetIntegerv(GL_PIXEL_PACK_BUFFER_BINDING, &pbo);
    if (gl.BindFramebuffer)
        gl.GetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &read_fbo);
    if (gl.ReadBuffer)
        gl.GetIntegerv(GL_READ_BUFFER, &read_buf);
    gl.PixelStorei(GL_PACK_ALIGNMENT, 1);
    gl.PixelStorei(GL_PACK_ROW_LENGTH, 0);
    gl.PixelStorei(GL_PACK_SKIP_ROWS, 0);
    gl.PixelStorei(GL_PACK_SKIP_PIXELS, 0);
    if (gl.BindBuffer && pbo)
        gl.BindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    if (gl.BindFramebuffer && read_fbo)
        gl.BindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    if (gl.ReadBuffer)
        gl.ReadBuffer(GL_BACK);
    uint8_t *rgba = malloc((size_t)w * h * 4);
    uint8_t *rgb = malloc((size_t)w * h * 3);
    if (rgba && rgb) {
        gl.ReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
        for (int y = 0; y < h; y++) {
            const uint8_t *src = rgba + (size_t)(h - 1 - y) * w * 4;
            uint8_t *dst = rgb + (size_t)y * w * 3;
            for (int x = 0; x < w; x++) {
                dst[3 * x] = src[4 * x];
                dst[3 * x + 1] = src[4 * x + 1];
                dst[3 * x + 2] = src[4 * x + 2];
            }
        }
        twb_save_ppm(rgb, w, h);
    }
    free(rgba);
    free(rgb);
    if (gl.ReadBuffer)
        gl.ReadBuffer((GLenum)read_buf);
    if (gl.BindFramebuffer && read_fbo)
        gl.BindFramebuffer(GL_READ_FRAMEBUFFER, (GLuint)read_fbo);
    if (gl.BindBuffer && pbo)
        gl.BindBuffer(GL_PIXEL_PACK_BUFFER, (GLuint)pbo);
    gl.PixelStorei(GL_PACK_ALIGNMENT, pack_align);
    gl.PixelStorei(GL_PACK_ROW_LENGTH, row_len);
    gl.PixelStorei(GL_PACK_SKIP_ROWS, skip_rows);
    gl.PixelStorei(GL_PACK_SKIP_PIXELS, skip_px);
    if (gl.GetError)
        while (gl.GetError() != 0) {
        }
}

static void gl_finish(void)
{
    static void (*fin)(void);
    if (!fin)
        fin = (void (*)(void))sym("glFinish");
    if (fin)
        fin();
}

__attribute__((constructor)) static void probe_init(void)
{
    if (getenv("TWB_OUT")) {
        twb_init("gl");
        twb_sync = gl_finish;
    }
}

/* SDL2 */
void SDL_GL_SwapWindow(void *window)
{
    static void (*real)(void *);
    static void (*get_size)(void *, int *, int *);
    if (!real) {
        real = (void (*)(void *))dlsym(RTLD_NEXT, "SDL_GL_SwapWindow");
        get_size = (void (*)(void *, int *, int *))dlsym(RTLD_NEXT, "SDL_GL_GetDrawableSize");
    }
    if (!real)
        return;
    if (!twb.inited || in_hook) {
        real(window);
        return;
    }
    in_hook = 1;
    if (twb_shot_due() && get_size) {
        int w = 0, h = 0;
        get_size(window, &w, &h);
        take_picture(w, h);
    }
    real(window);
    twb_frame_done();
    in_hook = 0;
}

/* GLX */
void glXSwapBuffers(void *dpy, unsigned long drawable)
{
    static void (*real)(void *, unsigned long);
    static void (*query)(void *, unsigned long, int, unsigned int *);
    if (!real) {
        real = (void (*)(void *, unsigned long))dlsym(RTLD_NEXT, "glXSwapBuffers");
        query = (void (*)(void *, unsigned long, int, unsigned int *))dlsym(RTLD_NEXT, "glXQueryDrawable");
    }
    if (!real)
        return;
    if (!twb.inited || in_hook) {
        real(dpy, drawable);
        return;
    }
    in_hook = 1;
    if (twb_shot_due() && query) {
        unsigned int w = 0, h = 0;
        query(dpy, drawable, 0x801D /* GLX_WIDTH */, &w);
        query(dpy, drawable, 0x801E /* GLX_HEIGHT */, &h);
        take_picture((int)w, (int)h);
    }
    real(dpy, drawable);
    twb_frame_done();
    in_hook = 0;
}

/* EGL */
/* The next eglXxx: RTLD_NEXT finds it when libEGL is in the global scope; a game that dlopen()s libEGL with RTLD_LOCAL (SDL3
 * does) has it only on its own handle, which is already loaded (the game called us through it). */
static void *egl_next(const char *name)
{
    void *p = dlsym(RTLD_NEXT, name);
    if (p)
        return p;
    static const char *const libs[] = {"libEGL.so.1", "libEGL.so"};
    for (unsigned i = 0; i < sizeof libs / sizeof *libs; i++) {
        void *h = dlopen(libs[i], RTLD_NOLOAD | RTLD_LAZY);
        if (h && (p = dlsym(h, name)))
            return p;
    }
    return NULL;
}

static unsigned int egl_swap(const char *name, void *dpy, void *surface, int *rects, int n, int with_damage)
{
    static unsigned int (*real_swap)(void *, void *);
    static unsigned int (*real_damage)(void *, void *, int *, int);
    static unsigned int (*query)(void *, void *, int, int *);
    if (!real_swap) {
        real_swap = (unsigned int (*)(void *, void *))egl_next("eglSwapBuffers");
        query = (unsigned int (*)(void *, void *, int, int *))egl_next("eglQuerySurface");
    }
    if (with_damage && !real_damage)
        real_damage = (unsigned int (*)(void *, void *, int *, int))egl_next(name);
    if (!twb.inited || in_hook) {
        return with_damage && real_damage ? real_damage(dpy, surface, rects, n) : real_swap(dpy, surface);
    }
    in_hook = 1;
    if (twb_shot_due() && query) {
        int w = 0, h = 0;
        query(dpy, surface, 0x3057 /* EGL_WIDTH */, &w);
        query(dpy, surface, 0x3056 /* EGL_HEIGHT */, &h);
        take_picture(w, h);
    }
    unsigned int r = with_damage && real_damage ? real_damage(dpy, surface, rects, n) : real_swap(dpy, surface);
    twb_frame_done();
    in_hook = 0;
    return r;
}

unsigned int eglSwapBuffers(void *dpy, void *surface)
{
    return egl_swap("eglSwapBuffers", dpy, surface, NULL, 0, 0);
}

unsigned int eglSwapBuffersWithDamageKHR(void *dpy, void *surface, int *rects, int n)
{
    return egl_swap("eglSwapBuffersWithDamageKHR", dpy, surface, rects, n, 1);
}

unsigned int eglSwapBuffersWithDamageEXT(void *dpy, void *surface, int *rects, int n)
{
    return egl_swap("eglSwapBuffersWithDamageEXT", dpy, surface, rects, n, 1);
}
