/* sdl_display.c: LD_PRELOAD shim for the benchmark harness.
 *
 * SDL's "offscreen" video driver (the way the benchmarks get a GPU GL context without a display server: an EGL pbuffer)
 * reports one fixed 1024x768 display. Games clamp their window to the display ("window size larger than your screen"),
 * so a 1280x720 run would silently render 1024x768. This shim makes every SDL display query report TWB_DISPLAY_W x
 * TWB_DISPLAY_H (default 1920x1080), so the window keeps the size the benchmark asked for, and a refresh rate of 0 (the
 * offscreen driver has none; Red Eclipse divides by it) reads as 60 Hz.
 * Build: cc -O2 -shared -fPIC -o libtwb_sdl_display.so sdl_display.c -ldl
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdlib.h>

typedef struct { unsigned format; int w, h, refresh_rate; void *driverdata; } DM;
typedef struct { int x, y, w, h; } RC;

static int dw(void) { const char *e = getenv("TWB_DISPLAY_W"); return e ? atoi(e) : 1920; }
static int dh(void) { const char *e = getenv("TWB_DISPLAY_H"); return e ? atoi(e) : 1080; }

#define WRAP_MODE(name, decl, call) \
  int name decl { static int (*real) decl; if (!real) real = dlsym(RTLD_NEXT, #name); \
    int r = real call; if (r == 0 && m) { if (m->w < dw()) m->w = dw(); if (m->h < dh()) m->h = dh(); if (m->refresh_rate <= 0) m->refresh_rate = 60; } return r; }
WRAP_MODE(SDL_GetDesktopDisplayMode, (int i, DM *m), (i, m))
WRAP_MODE(SDL_GetCurrentDisplayMode, (int i, DM *m), (i, m))

int SDL_GetDisplayMode(int i, int k, DM *m) {
  static int (*real)(int, int, DM *); if (!real) real = dlsym(RTLD_NEXT, "SDL_GetDisplayMode");
  int r = real(i, k, m); if (r == 0 && m) { if (m->w < dw()) m->w = dw(); if (m->h < dh()) m->h = dh(); if (m->refresh_rate <= 0) m->refresh_rate = 60; } return r;
}
int SDL_GetDisplayBounds(int i, RC *b) {
  static int (*real)(int, RC *); if (!real) real = dlsym(RTLD_NEXT, "SDL_GetDisplayBounds");
  int r = real(i, b); if (r == 0 && b) { if (b->w < dw()) b->w = dw(); if (b->h < dh()) b->h = dh(); } return r;
}
int SDL_GetDisplayUsableBounds(int i, RC *b) {
  static int (*real)(int, RC *); if (!real) real = dlsym(RTLD_NEXT, "SDL_GetDisplayUsableBounds");
  int r = real(i, b); if (r == 0 && b) { if (b->w < dw()) b->w = dw(); if (b->h < dh()) b->h = dh(); } return r;
}
