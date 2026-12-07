/* diagnostic LD_PRELOAD for STK on Twilight: (1) GL_VERSION gets the word "Mesa" (see glstr.c), (2) remembers the depth24-stencil8
 * 2D array that STK uses as the cascaded shadow map and, at a few frames, reads it back with glGetTextureImage and prints
 * per-layer statistics (how many texels hold geometry, min/mean depth) plus layer 0 as a PGM. Native vs Twilight comparison. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef unsigned GLuint; typedef int GLint; typedef unsigned GLenum; typedef int GLsizei;
typedef const unsigned char *(*getstr_t)(unsigned);
static getstr_t real_gs;
static void *(*real_gpa)(const char *);
static const unsigned char *my_gs(unsigned name) {
    const unsigned char *s = real_gs(name);
    static char buf[256];
    if (name == 0x1F02 && s && !strstr((const char *)s, "Mesa")) { snprintf(buf, sizeof buf, "4.6.0 Core Profile Mesa 26.0.8 (%s)", (const char *)s); return (const unsigned char *)buf; }
    return s;
}
static void gl_getinteger(GLenum e, GLint *v) { static void (*f)(GLenum, GLint *); if (!f) f = real_gpa("glGetIntegerv"); f(e, v); }
static GLuint shadow_tex; static int shadow_w, shadow_h, shadow_layers;
static void note(GLenum target, GLenum ifmt, int w, int h, int d) {
    if (target == 0x8C1A && ifmt == 0x88F0 && d == 4) {
        GLint b = 0; gl_getinteger(0x8C1D, &b); shadow_tex = b; shadow_w = w; shadow_h = h; shadow_layers = d;
        fprintf(stderr, "glspy: shadow array tex %u %dx%dx%d\n", shadow_tex, w, h, d);
    }
}
static void (*real_storage3d)(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLsizei);
static void my_storage3d(GLenum t, GLsizei l, GLenum f, GLsizei w, GLsizei h, GLsizei d) { real_storage3d(t, l, f, w, h, d); note(t, f, w, h, d); }
static void (*real_teximage3d)(GLenum, GLint, GLint, GLsizei, GLsizei, GLsizei, GLint, GLenum, GLenum, const void *);
static void my_teximage3d(GLenum t, GLint l, GLint f, GLsizei w, GLsizei h, GLsizei d, GLint b, GLenum fm, GLenum ty, const void *p) { real_teximage3d(t, l, f, w, h, d, b, fm, ty, p); if (l == 0) note(t, f, w, h, d); }
void *SDL_GL_GetProcAddress(const char *n) {
    if (!real_gpa) real_gpa = (void *(*)(const char *))dlsym(RTLD_NEXT, "SDL_GL_GetProcAddress");
    void *p = real_gpa(n);
    if (!n || !p) return p;
    if (!strcmp(n, "glGetString")) { real_gs = (getstr_t)p; return (void *)my_gs; }
    if (!strcmp(n, "glTexStorage3D")) { real_storage3d = p; return (void *)my_storage3d; }
    if (!strcmp(n, "glTexImage3D")) { real_teximage3d = p; return (void *)my_teximage3d; }
    return p;
}
static int frame;
static void dump(void) {
    static void (*gti)(GLuint, GLint, GLenum, GLenum, GLsizei, void *);
    if (!gti) gti = real_gpa("glGetTextureImage");
    if (!gti || !shadow_tex) { fprintf(stderr, "glspy: frame %d no shadow tex (%u) or no glGetTextureImage\n", frame, shadow_tex); return; }
    size_t n = (size_t)shadow_w * shadow_h * shadow_layers;
    float *buf = malloc(n * 4); if (!buf) return;
    memset(buf, 0, n * 4);
    gti(shadow_tex, 0, 0x1902 /*DEPTH_COMPONENT*/, 0x1406 /*FLOAT*/, (GLsizei)(n * 4), buf);
    for (int l = 0; l < shadow_layers; l++) {
        float *q = buf + (size_t)l * shadow_w * shadow_h; size_t m = (size_t)shadow_w * shadow_h, cnt = 0; double sum = 0; float mn = 2, mx = -1;
        for (size_t i = 0; i < m; i++) { float v = q[i]; if (v < 0.99999f) { cnt++; sum += v; } if (v < mn) mn = v; if (v > mx) mx = v; }
        fprintf(stderr, "glspy: frame %d layer %d: min %.5f max %.5f, texels<1: %zu of %zu (%.1f%%) mean(<1) %.5f\n", frame, l, mn, mx, cnt, m, 100.0 * cnt / m, cnt ? sum / cnt : 0.0);
        char name[256]; snprintf(name, sizeof name, "%s.f%d.l%d.pgm", getenv("GLSPY_PREFIX") ? getenv("GLSPY_PREFIX") : "/tmp/glspy", frame, l);
        FILE *f = fopen(name, "wb");
        if (f) { int step = shadow_w / 512 ? shadow_w / 512 : 1; int ow = shadow_w / step, oh = shadow_h / step; fprintf(f, "P5\n%d %d\n255\n", ow, oh);
            for (int y = 0; y < oh; y++) for (int x = 0; x < ow; x++) { float v = q[(size_t)(y * step) * shadow_w + x * step]; unsigned char c = (unsigned char)(v < 0 ? 0 : v > 1 ? 255 : v * 255); fputc(c, f); } fclose(f); }
    }
    free(buf);
}
void SDL_GL_SwapWindow(void *w) {
    static void (*r)(void *);
    if (!r) r = (void (*)(void *))dlsym(RTLD_NEXT, "SDL_GL_SwapWindow");
    frame++;
    if (frame == 120 || frame == 250) dump();
    r(w);
}
