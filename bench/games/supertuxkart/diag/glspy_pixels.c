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

static int frame;
static unsigned cur_unit;
static unsigned long ntr;
#define TR(...) do { if (ntr++ < 6000) fprintf(stderr, __VA_ARGS__); } while (0)
static void (*r_gensamplers)(GLsizei, GLuint *);
static void w_gensamplers(GLsizei n, GLuint *ids) { r_gensamplers(n, ids); for (int i = 0; i < n; i++) TR("gltr: glGenSamplers -> %u\n", ids[i]); }
static void (*r_sampi)(GLuint, GLenum, GLint);
static void w_sampi(GLuint id, GLenum p, GLint v) { r_sampi(id, p, v); TR("gltr: glSamplerParameteri(%u, 0x%x, 0x%x)\n", id, p, v); }
static void (*r_sampf)(GLuint, GLenum, float);
static void w_sampf(GLuint id, GLenum p, float v) { r_sampf(id, p, v); TR("gltr: glSamplerParameterf(%u, 0x%x, %g)\n", id, p, v); }
static void (*r_bindsampler)(GLuint, GLuint);
static void w_bindsampler(GLuint u, GLuint id) { r_bindsampler(u, id); if (u >= 7 || frame > 100) TR("gltr: f%d glBindSampler(unit %u, %u)\n", frame, u, id); }
static void (*r_activetex)(GLenum);
static void w_activetex(GLenum t) { r_activetex(t); cur_unit = t - 0x84C0; }
static void (*r_bindtex)(GLenum, GLuint);
static int arr16;
static void w_bindtex(GLenum t, GLuint id) { r_bindtex(t, id); if (t == 0x8C1A && cur_unit == 16) arr16 = 1; if (t == 0x8C1A && cur_unit >= 7) TR("gltr: f%d glBindTexture(2D_ARRAY, %u) on unit %u\n", frame, id, cur_unit); }
static void (*r_texpi)(GLenum, GLenum, GLint);
static void w_texpi(GLenum t, GLenum p, GLint v) { r_texpi(t, p, v); if (t == 0x8C1A) TR("gltr: glTexParameteri(2D_ARRAY, 0x%x, 0x%x) unit %u\n", p, v, cur_unit); }
static void (*r_texpf)(GLenum, GLenum, float);
static void w_texpf(GLenum t, GLenum p, float v) { r_texpf(t, p, v); if (t == 0x8C1A) TR("gltr: glTexParameterf(2D_ARRAY, 0x%x, %g) unit %u\n", p, v, cur_unit); }
static void (*r_uniform1i)(GLint, GLint);
static GLint cur_prog;
static void (*r_useprogram)(GLuint);
static void w_useprogram(GLuint p) { r_useprogram(p); cur_prog = p; }
static void w_uniform1i(GLint loc, GLint v) { r_uniform1i(loc, v); if (v >= 8 && v < 40) TR("gltr: f%d glUniform1i(prog %d loc %d) = %d\n", frame, cur_prog, loc, v); }
static void (*r_drawarrays)(GLenum, GLint, GLsizei);
static void w_drawarrays(GLenum m, GLint f, GLsizei c) {
    r_drawarrays(m, f, c);
    if (arr16 && (frame == 150 || frame == 400)) {
        static void (*rp)(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void *); static void (*rb)(GLenum); static void (*gi)(GLenum, GLint *);
        if (!rp) { rp = real_gpa("glReadPixels"); rb = real_gpa("glReadBuffer"); gi = real_gpa("glGetIntegerv"); }
        GLint vp[4] = {0, 0, 0, 0}; gi(0x0BA2, vp);
        GLint prog = 0; gi(0x8B8D, &prog);
        fprintf(stderr, "gltr: SUNDRAW frame %d prog %d viewport %d %d %d %d\n", frame, prog, vp[0], vp[1], vp[2], vp[3]);
        for (int j = 0; j < 5; j++) for (int i = 0; i < 7; i++) {
            int x = vp[2] * (i + 1) / 8, y = vp[3] * (j + 1) / 6; float a0[4] = {-9, -9, -9, -9}, a1[4] = {-9, -9, -9, -9};
            rb(0x8CE0); rp(x, y, 1, 1, 0x1908, 0x1406, a0); rb(0x8CE1); rp(x, y, 1, 1, 0x1908, 0x1406, a1);
            fprintf(stderr, "gltr: PX %d %d  A0 %.5f %.5f %.5f %.5f  A1 %.5f %.5f %.5f %.5f\n", x, y, a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]);
        }
        rb(0x8CE0);
    }
    arr16 = 0;
}
void *SDL_GL_GetProcAddress(const char *n) {
    if (!real_gpa) real_gpa = (void *(*)(const char *))dlsym(RTLD_NEXT, "SDL_GL_GetProcAddress");
    void *p = real_gpa(n);
    if (!n || !p) return p;
    if (!strcmp(n, "glGetString")) { real_gs = (getstr_t)p; return (void *)my_gs; }
    if (!strcmp(n, "glTexStorage3D")) { real_storage3d = p; return (void *)my_storage3d; }
    if (!strcmp(n, "glTexImage3D")) { real_teximage3d = p; return (void *)my_teximage3d; }
    if (!strcmp(n, "glGenSamplers")) { r_gensamplers = p; return (void *)w_gensamplers; }
    if (!strcmp(n, "glSamplerParameteri")) { r_sampi = p; return (void *)w_sampi; }
    if (!strcmp(n, "glSamplerParameterf")) { r_sampf = p; return (void *)w_sampf; }
    if (!strcmp(n, "glBindSampler")) { r_bindsampler = p; return (void *)w_bindsampler; }
    if (!strcmp(n, "glActiveTexture")) { r_activetex = p; return (void *)w_activetex; }
    if (!strcmp(n, "glBindTexture")) { r_bindtex = p; return (void *)w_bindtex; }
    if (!strcmp(n, "glTexParameteri")) { r_texpi = p; return (void *)w_texpi; }
    if (!strcmp(n, "glTexParameterf")) { r_texpf = p; return (void *)w_texpf; }
    if (!strcmp(n, "glUniform1i")) { r_uniform1i = p; return (void *)w_uniform1i; }
    if (!strcmp(n, "glUseProgram")) { r_useprogram = p; return (void *)w_useprogram; }
    if (!strcmp(n, "glDrawArrays")) { r_drawarrays = p; return (void *)w_drawarrays; }
    return p;
}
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
    r(w);
}
