/* diagnostic LD_PRELOAD: counts the GL programs a game creates and links (for the pipeline-compile question of Red Eclipse on
 * Twilight). Hooks SDL_GL_GetProcAddress: glCreateProgram, glLinkProgram, glShaderSource (distinct source hashes) and the
 * distinct programs that are made current. Prints a line every 100 swaps (SDL_GL_SwapWindow) and at exit. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <time.h>
typedef unsigned GLuint; typedef int GLint; typedef unsigned GLenum; typedef int GLsizei; typedef char GLchar;
static void *(*real_gpa)(const char *);
static unsigned long n_create, n_link, n_shsrc, n_compile, n_use;
static unsigned char used[1 << 16]; static unsigned long n_used_distinct;
#define NH 65536
static uint64_t seen[NH]; static unsigned long n_distinct_src;
static uint64_t fnv(const char *s, size_t n) { uint64_t h = 1469598103934665603ULL; for (size_t i = 0; i < n; i++) { h ^= (unsigned char)s[i]; h *= 1099511628211ULL; } return h ? h : 1; }
static int frame;
static double rt(void) { struct timespec t; syscall(SYS_clock_gettime, CLOCK_MONOTONIC, &t); static double t0; double v = t.tv_sec + t.tv_nsec * 1e-9; if (!t0) t0 = v; return v - t0; }
static void report(const char *why) {
    fprintf(stderr, "glcount: t=%.1fs %s frame %d: glCreateProgram %lu, glLinkProgram %lu, glCompileShader %lu, glShaderSource %lu (%lu distinct GLSL texts), distinct programs used %lu\n",
            rt(), why, frame, n_create, n_link, n_compile, n_shsrc, n_distinct_src, n_used_distinct);
}
__attribute__((destructor)) static void fin(void) { report("exit"); }
static GLuint (*r_create)(void); static GLuint w_create(void) { n_create++; return r_create(); }
static void (*r_link)(GLuint); static void w_link(GLuint p) { n_link++; r_link(p); }
static void (*r_comp)(GLuint); static void w_comp(GLuint s) { n_compile++; r_comp(s); }
static void (*r_src)(GLuint, GLsizei, const GLchar *const *, const GLint *);
static void w_src(GLuint s, GLsizei n, const GLchar *const *str, const GLint *len) {
    n_shsrc++;
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < n; i++) { size_t l = len && len[i] >= 0 ? (size_t)len[i] : strlen(str[i]); h ^= fnv(str[i], l); h *= 1099511628211ULL; }
    if (!h) h = 1;
    unsigned k = h % NH; int found = 0;
    for (int probe = 0; probe < NH; probe++, k = (k + 1) % NH) { if (seen[k] == h) { found = 1; break; } if (!seen[k]) { seen[k] = h; break; } }
    if (!found) n_distinct_src++;
    r_src(s, n, str, len);
}
static void (*r_use)(GLuint); static void w_use(GLuint p) { n_use++; if (p < (1 << 16) && !used[p]) { used[p] = 1; n_used_distinct++; } r_use(p); }
static void (*r_swap)(void *);
void SDL_GL_SwapWindow(void *w) {
    if (!r_swap) r_swap = (void (*)(void *))dlsym(RTLD_NEXT, "SDL_GL_SwapWindow");
    r_swap(w); frame++;
    if (frame % 20 == 0) report("swap");
}
void *SDL_GL_GetProcAddress(const char *n) {
    if (!real_gpa) real_gpa = (void *(*)(const char *))dlsym(RTLD_NEXT, "SDL_GL_GetProcAddress");
    void *p = real_gpa(n);
    if (!n || !p) return p;
    if (!strcmp(n, "glCreateProgram")) { r_create = p; return (void *)w_create; }
    if (!strcmp(n, "glLinkProgram")) { r_link = p; return (void *)w_link; }
    if (!strcmp(n, "glCompileShader")) { r_comp = p; return (void *)w_comp; }
    if (!strcmp(n, "glShaderSource")) { r_src = p; return (void *)w_src; }
    if (!strcmp(n, "glUseProgram")) { r_use = p; return (void *)w_use; }
    return p;
}
