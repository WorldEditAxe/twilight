/*
 * web.h -- what RBDOOM-3-BFG's web platform layer imports from the page (src/lib/demos/twilight/rbdoom3/rbdoom3.ts).
 *
 * Every function here is an import of module "web". Vulkan comes from Twilight (each vk* import is Twilight's export of
 * that name), the C library is wasi-libc over the page's file system (the WASI imports), and this is the rest: the
 * frame clock, the canvas, input events, the cursor and sound. (The same protocol as the vkQuake port's web.h.)
 *
 * Copyright (C) 2026 the Spark Linux website contributors. GPL-3.0-or-later, as RBDOOM-3-BFG.
 */
#ifndef WEB_H
#define WEB_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WEB_IMPORT(name) __attribute__ ((import_module ("web"), import_name (#name)))

/* Returns at the page's next animation frame. The page imports it as WebAssembly.Suspending: the C stack is suspended
   (JSPI) and the browser runs its event loop meanwhile, so the engine's endless loop never blocks the page. */
WEB_IMPORT( wait_frame ) void web_wait_frame( void );

/* The canvas's drawing-buffer size, in pixels. */
WEB_IMPORT( canvas_size ) void web_canvas_size( int* width, int* height );

/* Input, queued by the page between frames. */
enum
{
	WEB_EV_NONE,
	WEB_EV_KEY,	   /* a = scancode (USB HID usage, as SDL_Scancode), b = down, c = the character of the key (layout) */
	WEB_EV_CHAR,   /* a = character (Unicode) typed */
	WEB_EV_BUTTON, /* a = button (1 left, 2 middle, 3 right, 4, 5), b = down, x y = position in pixels */
	WEB_EV_WHEEL,  /* a = +1 (away from you) or -1 */
	WEB_EV_MOTION, /* a = 1: x y = relative motion (pixels, the pointer locked); a = 0: x y = the position */
	WEB_EV_RESIZE, /* a b = the new canvas size */
	WEB_EV_FOCUS,  /* a = has focus */
};
typedef struct web_event_s
{
	int32_t type;
	int32_t a, b, c;
	float	x, y;
} web_event_t;
WEB_IMPORT( poll_event ) int web_poll_event( web_event_t* event );

/* Mouse look: 1 when the game wants relative motion (the page captures the pointer at the next click), 0 to free it. */
WEB_IMPORT( relative_mouse ) void web_relative_mouse( int on );

/* Sound: the page's AudioContext rate (0 while there is none); how many frames it wants now to keep its queue full;
   and the frames to queue (interleaved stereo, signed 16 bit), with the rate they were mixed at (the page checks it is
   the context's). */
WEB_IMPORT( audio_rate ) int web_audio_rate( void );
WEB_IMPORT( audio_wanted ) int web_audio_wanted( void );
WEB_IMPORT( audio_push ) void web_audio_push( const int16_t* samples, int frames, int rate );

/* A console command the page queued (its buttons, graphics settings): copied to buf (NUL-terminated); 0 when none. */
WEB_IMPORT( next_command ) int web_next_command( char* buf, int size );

/* A fatal error: the message is shown on the page; the program then exits (proc_exit). */
WEB_IMPORT( fatal ) void web_fatal( const char* message );

/* Milliseconds of the page's clock (performance.now()), which keeps counting while the program is suspended. */
WEB_IMPORT( now ) double web_now( void );

#ifdef __cplusplus
}
#endif
#endif
