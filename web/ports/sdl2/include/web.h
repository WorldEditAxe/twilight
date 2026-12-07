/*
 * web.h -- what a program linked with the Twilight SDL2 backend imports from the page
 * (src/lib/demos/twilight/glport/runner.ts).
 *
 * Every function here is an import of module "web". OpenGL comes from Twilight (each gl* import is Twilight's export
 * of that name, and SDL_GL_GetProcAddress returns Twilight's functions as entries of the shared function table), the C
 * library is wasi-libc over the page's in-memory file system, and this is the rest: the frame clock, the canvas, the
 * GL context, input events, the cursor and sound. The event layout is the vkQuake port's (ports/quake/web/web.h).
 *
 * GPL-2.0-or-later.
 */
#ifndef TWILIGHT_WEB_H
#define TWILIGHT_WEB_H

#include <stdint.h>

#define WEB_IMPORT(name) __attribute__((import_module("web"), import_name(#name)))

/* Shows the frame drawn since the last call (eglSwapBuffers on the canvas) and returns at the page's next animation
   frame: a suspending import (JSPI), so a program's endless loop never blocks the page. */
WEB_IMPORT(swap_and_wait) void web_swap_and_wait(void);
/* Returns at the next animation frame without showing anything (SDL_Delay of a frame or more, a loop without GL). */
WEB_IMPORT(wait_frame) void web_wait_frame(void);

/* Returns after about `ms` milliseconds (a timer on the page, suspending): SDL_Delay. */
WEB_IMPORT(sleep_ms) void web_sleep_ms(int ms);

/* The canvas's drawing-buffer size, in pixels. */
WEB_IMPORT(canvas_size) void web_canvas_size(int *width, int *height);

/* Makes the GL context on the canvas (once): profile is SDL_GLprofile's mask (1 core, 2 compatibility, 4 ES). Returns
   0 on success. */
WEB_IMPORT(gl_create) int web_gl_create(int profile, int major, int minor, int depth, int stencil, int samples);
/* The function-table index of Twilight's GL command `name`, or 0 when Twilight has none. */
WEB_IMPORT(gl_proc) int web_gl_proc(const char *name);

enum {
	WEB_EV_NONE,
	WEB_EV_KEY,    /* a = scancode (USB HID usage, as SDL_Scancode), b = down, c = the key in the current layout (ASCII) */
	WEB_EV_CHAR,   /* a = character typed (a Unicode code point) */
	WEB_EV_BUTTON, /* a = button (1 left, 2 middle, 3 right, 4, 5), b = down, x y = position in pixels */
	WEB_EV_WHEEL,  /* a = +1 (away from you) or -1 */
	WEB_EV_MOTION, /* a = 1: x y = relative motion (the pointer locked); a = 0: x y = the position */
	WEB_EV_RESIZE, /* a b = the new canvas size */
	WEB_EV_FOCUS,  /* a = has focus */
};
typedef struct web_event_s {
	int32_t type;
	int32_t a, b, c;
	float x, y;
} web_event_t;
WEB_IMPORT(poll_event) int web_poll_event(web_event_t *event);

/* 1 when the program wants relative mouse motion (the page captures the pointer at the next click), 0 to free it. */
WEB_IMPORT(relative_mouse) void web_relative_mouse(int on);
/* 0 hidden, 1 shown. */
WEB_IMPORT(show_cursor) void web_show_cursor(int shown);

/* Sound: the page's AudioContext rate; how many frames it wants now to keep its queue full; the frames to queue
   (interleaved stereo, signed 16 bit). */
WEB_IMPORT(audio_rate) int web_audio_rate(void);
WEB_IMPORT(audio_wanted) int web_audio_wanted(void);
WEB_IMPORT(audio_push) void web_audio_push(const int16_t *samples, int frames);

/* The time in milliseconds (performance.now()), for SDL_GetTicks. */
WEB_IMPORT(now_ms) double web_now_ms(void);

/* A fatal error: the message is shown on the page. */
WEB_IMPORT(fatal) void web_fatal(const char *message);

/* Called by the video driver once per frame (SDL_GL_SwapWindow), before the page's frame: mixes and queues the sound
   the page wants (SDL_twilightaudio.c). */
void TWILIGHT_PumpAudio(void);

#endif
