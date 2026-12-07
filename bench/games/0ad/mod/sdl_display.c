/* sdl_display.c: LD_PRELOAD shim for the benchmark harness.
 *
 * SDL's "offscreen" video driver (the way the benchmarks get a GPU GL context without a display server: an EGL pbuffer)
 * reports one fixed 1024x768 display. Games clamp their window to the display ("window size larger than your screen"),
 * so a 1280x720 run would silently render 1024x768. This shim makes every SDL display query report TWB_DISPLAY_W x
 * TWB_DISPLAY_H (default 1920x1080), so the window keeps the size the benchmark asked for.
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
    int r = real call; if (r == 0 && m) { if (m->w < dw()) m->w = dw(); if (m->h < dh()) m->h = dh(); } return r; }
WRAP_MODE(SDL_GetDesktopDisplayMode, (int i, DM *m), (i, m))
WRAP_MODE(SDL_GetCurrentDisplayMode, (int i, DM *m), (i, m))

int SDL_GetDisplayMode(int i, int k, DM *m) {
  static int (*real)(int, int, DM *); if (!real) real = dlsym(RTLD_NEXT, "SDL_GetDisplayMode");
  int r = real(i, k, m); if (r == 0 && m) { if (m->w < dw()) m->w = dw(); if (m->h < dh()) m->h = dh(); } return r;
}
int SDL_GetDisplayBounds(int i, RC *b) {
  static int (*real)(int, RC *); if (!real) real = dlsym(RTLD_NEXT, "SDL_GetDisplayBounds");
  int r = real(i, b); if (r == 0 && b) { if (b->w < dw()) b->w = dw(); if (b->h < dh()) b->h = dh(); } return r;
}
int SDL_GetDisplayUsableBounds(int i, RC *b) {
  static int (*real)(int, RC *); if (!real) real = dlsym(RTLD_NEXT, "SDL_GetDisplayUsableBounds");
  int r = real(i, b); if (r == 0 && b) { if (b->w < dw()) b->w = dw(); if (b->h < dh()) b->h = dh(); } return r;
}

/* 0 A.D.'s GL backend calls SDL_GetWindowWMInfo after creating its context and gives up ("Failed to query SDL WM info: That operation
 * is not supported") when the window has no window-manager info, which is the case for the offscreen driver. The game only needs the
 * subsystem to pick its X11/Wayland extension loaders, and takes a "default" branch for an unknown subsystem, so report success with
 * subsystem SDL_SYSWM_UNKNOWN (0). struct SDL_SysWMinfo starts with { SDL_version (3 bytes), int subsystem }. */
typedef struct { unsigned char major, minor, patch; int subsystem; } WMI;
int SDL_GetWindowWMInfo(void *window, WMI *info) {
  static int (*real)(void *, WMI *); if (!real) real = dlsym(RTLD_NEXT, "SDL_GetWindowWMInfo");
  int r = real ? real(window, info) : 0;
  if (!r && info) info->subsystem = 0;
  return 1;
}

/* An assertion (or a failed Vulkan call) of the game opens a dialog by execv("/usr/bin/xmessage", ...) in a forked child and waits for a
 * click, which would hold a benchmark run, and the GPU, until the run's timeout. Print the text of the dialog to stderr (it lands in the
 * log of the run) and answer as "Exit" would. */
#include <unistd.h>
#include <string.h>
#include <stdio.h>
int execv(const char *path, char *const argv[]) {
  static int (*real)(const char *, char *const[]); if (!real) real = dlsym(RTLD_NEXT, "execv");
  if (strstr(path, "xmessage")) {
    const char *last = ""; for (int i = 0; argv[i]; i++) last = argv[i];
    fprintf(stderr, "xmessage (replaced by the 0ad harness): %s\n", last); fflush(stderr); _exit(102);
  }
  return real(path, argv);
}
