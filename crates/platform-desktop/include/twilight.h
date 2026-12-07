/* Twilight headless embedding API of the desktop libGL.so.1 (the same entry points the wasm build exports).
 * GL commands themselves come from the usual GL headers / glGetProcAddress-style lookup. */
#ifndef TWILIGHT_H
#define TWILIGHT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { TWILIGHT_PROFILE_CORE = 0, TWILIGHT_PROFILE_COMPAT = 1, TWILIGHT_PROFILE_ES = 2 };
enum { TWILIGHT_FLAG_DEBUG = 1, TWILIGHT_FLAG_FORWARD_COMPATIBLE = 2 };

/* Brings up Dawn (once per process; called by context_create if needed). 1 ok, 0 failure (see last_error). */
int twilight_init(void);
/* Copies the last init/context error (NUL-terminated, truncated to cap) into dst; returns the full length. */
int twilight_last_error(char *dst, int cap);

/* Creates a context with a width x height default framebuffer; share is a context handle or 0. Returns a handle
 * >= 1, or 0 on failure. */
uint32_t twilight_context_create(int width, int height, int profile, int major, int minor, int flags, uint32_t share);
/* Keys of twilight_context_create_attribs (key, value pairs terminated by TWILIGHT_ATTR_NONE). Defaults in brackets. */
enum {
    TWILIGHT_ATTR_NONE = 0,
    TWILIGHT_ATTR_WIDTH = 1,          /* default framebuffer size [64] */
    TWILIGHT_ATTR_HEIGHT = 2,         /* [64] */
    TWILIGHT_ATTR_PROFILE = 3,        /* TWILIGHT_PROFILE_* [CORE] */
    TWILIGHT_ATTR_MAJOR = 4,          /* [4] */
    TWILIGHT_ATTR_MINOR = 5,          /* [6] */
    TWILIGHT_ATTR_FLAGS = 6,          /* TWILIGHT_FLAG_* [0] */
    TWILIGHT_ATTR_SHARE = 7,          /* context handle to share objects with [0] */
    TWILIGHT_ATTR_ALPHA = 8,          /* default framebuffer has alpha [1] */
    TWILIGHT_ATTR_DEPTH = 9,          /* has a depth buffer [1] */
    TWILIGHT_ATTR_STENCIL = 10,       /* has a stencil buffer [1] */
    TWILIGHT_ATTR_SAMPLES = 11,       /* 0/1: single-sampled, else the sample count [0] */
    TWILIGHT_ATTR_DOUBLE_BUFFER = 12, /* separate front and back buffers [0] */
    TWILIGHT_ATTR_STEREO = 13,        /* left and right buffers [0] */
    TWILIGHT_ATTR_COLOR_FORMAT = 14,  /* GL internal format of the color buffer, 0: RGBA8 / RGB8 from ALPHA [0] */
    TWILIGHT_ATTR_SHADOW_BUFFERS = 15, /* CPU copies of buffers [1] */
    TWILIGHT_ATTR_LOSE_CONTEXT_ON_RESET = 16, /* reset notification strategy [0] */
    TWILIGHT_ATTR_ROBUST_ACCESS = 17, /* GL_CONTEXT_FLAG_ROBUST_ACCESS_BIT [0] */
    TWILIGHT_ATTR_NO_ERROR = 18,      /* GL_CONTEXT_FLAG_NO_ERROR_BIT [0] */
    TWILIGHT_ATTR_PRESERVE_DRAWING_BUFFER = 19, /* swaps keep the back buffer's contents; 0: cleared after a swap [1] */
    TWILIGHT_ATTR_API_GLES = 20,      /* ES profile as a native OpenGL ES context (EGL / GLES programs) [0] */
    TWILIGHT_ATTR_CLIENT_ARRAYS = 21, /* client-side vertex / index arrays: 0 flavour default, 1 on, 2 off [0] */
    TWILIGHT_ATTR_DEFAULT_VERTEX_ARRAY = 22, /* vertex array object 0 is a default vertex array: 0 default, 1 on, 2 off [0] */
    TWILIGHT_ATTR_EGL_IMAGES = 23,    /* native ES contexts advertise GL_OES_EGL_image [0] */
    TWILIGHT_ATTR_DEFAULT_TEXTURES = 26, /* name-zero texture objects enabled [1] */
    TWILIGHT_ATTR_MAX_VERTEX_ATTRIBS = 25, /* generic vertex attribute limit (1..32) [32] */
    TWILIGHT_ATTR_ACCUM_BITS = 24,    /* bits per accumulation buffer component (compatibility profile) [0] */
};
/* Like twilight_context_create, with the full configuration. Returns 0 on failure (unknown key, unsupported value:
 * see twilight_last_error). */
uint32_t twilight_context_create_attribs(const int32_t *attribs);

/* 1 on success, 0 for an unknown handle. */
int twilight_context_destroy(uint32_t ctx);
/* Makes ctx current on the calling thread (0 releases). 1 on success, 0 on failure. */
int twilight_make_current(uint32_t ctx);
/* Reallocates the default framebuffer. 1 on success, 0 on failure. */
int twilight_resize(uint32_t ctx, int width, int height);

/* ---- Window system drawables (what the EGL / GLX front ends use) ----
 * A surface is a default framebuffer (color buffers by the configuration, depth / stencil, optionally multisampled,
 * front + back, stereo left + right) shared by every context of the process that binds it. Handles are >= 1; every
 * function returns 1 (or a handle) on success and 0 with twilight_last_error on failure. A context that draws to a
 * surface another context reads or swaps must flush (glFlush) first: the commands of a context reach the GPU when it
 * submits (glFlush, swap, bind, reads). Buffer rows are bottom-to-top in GL; pixel transfer below is top-to-bottom. */

/* Creates a width x height surface with the configuration of context ctx, changed by the (key, value) pairs of attribs
 * (NULL: none; terminated by TWILIGHT_ATTR_NONE; keys TWILIGHT_ATTR_ALPHA, _DEPTH, _STENCIL, _SAMPLES, _DOUBLE_BUFFER,
 * _STEREO, _COLOR_FORMAT). The surface is cleared (color 0, alpha 1 without alpha; depth 1; stencil 0). Returns the
 * handle, or 0. */
uint32_t twilight_surface_create(uint32_t ctx, int width, int height, const int32_t *attribs);
/* Destroys the handle; contexts still bound to the surface keep it until they bind another one. */
int twilight_surface_destroy(uint32_t surface);
/* Recreates the buffers at a new size (contents cleared). */
int twilight_surface_resize(uint32_t surface, int width, int height);
/* Makes draw (0: the context's own buffers) the draw framebuffer and read (0: the same as draw) the read framebuffer of
 * ctx (eglMakeCurrent / glXMakeContextCurrent). Submits the context's pending work. */
int twilight_bind_surface(uint32_t ctx, uint32_t draw, uint32_t read);
int twilight_surface_size(uint32_t surface, int *width, int *height);
/* Viewport and scissor box of ctx = 0, 0, width, height (the first time a window system context is made current). */
int twilight_init_viewport(uint32_t ctx, int width, int height);
/* eglSwapBuffers / glXSwapBuffers of ctx's draw framebuffer: a double-buffered one shows the back buffers in the front
 * buffers (and keeps them), or with exchange != 0 (GLX_SWAP_EXCHANGE_OML) trades them; without
 * TWILIGHT_ATTR_PRESERVE_DRAWING_BUFFER the back buffers are cleared afterwards. Submits all the work. */
int twilight_swap_buffers(uint32_t ctx, int exchange);
/* Reads a color buffer of surface (0: ctx's draw framebuffer; front != 0: the front buffer of a double-buffered one,
 * what a window shows after a swap) as 8-bit BGRA rows from top to bottom (X11 TrueColor / Wayland ARGB8888 layout)
 * into bgra (cap bytes); blocks until the GPU is done. Returns width * 65536 + height, or 0 on failure (cap too small). */
int twilight_read_surface(uint32_t ctx, uint32_t surface, int front, uint8_t *bgra, int cap);
/* Writes BGRA rows (top to bottom, width x height) into a color buffer of surface (0: ctx's draw framebuffer; front:
 * its front buffer): the initial contents of a GLX pixmap. */
int twilight_write_surface(uint32_t ctx, uint32_t surface, int front, int width, int height, const uint8_t *bgra);

/* The entry point named name (glXxx), or NULL. */
void *twilight_get_proc_address(const char *name);

/* ---- Window system support (EGL / GLX front ends: tools/native/src/bridge_rust.cpp, semantics of bridge.h) ---- */

typedef struct twilight_ctx_params {
    int width, height;
    int red, green, blue, alpha, depth, stencil, samples;
    int major, minor;
    int profile;   /* 0 core, 1 compatibility */
    int flags;     /* EGL_CONTEXT_FLAGS_KHR bits: debug 1, forward compatible 2, robust 4 */
    int api;       /* 0 OpenGL, 1 OpenGL ES */
    uint32_t share; /* context handle whose objects are shared, or 0 */
    int double_buffered; /* 0 / 1: separate front and back buffers; 2: single-buffered */
    int accum_bits;
} twilight_ctx_params;

/* Creates a context with a window system configuration (0 on failure, see last_error). Destroy with ctx_destroy. */
uint32_t twilight_ctx_create(const twilight_ctx_params *p);
int twilight_ctx_destroy(uint32_t ctx);
/* glFlush / glFinish of a context that need not be current. */
void twilight_ctx_flush(uint32_t ctx);
void twilight_ctx_finish(uint32_t ctx);
/* Drawables (ids > 0, process-wide): ctx's default framebuffer becomes drawable draw (created / resized to dw x dh),
 * reads use drawable read; 0: the context's own buffers. flags: bit 0 init viewport and scissor, bits 1-12 / 13-24
 * the configurations of the drawables created by this binding (bridge.h SurfaceCfg). */
void twilight_surface_bind(uint32_t ctx, int draw, int dw, int dh, int read, int rw, int rh, uint32_t flags);
void twilight_drawable_destroy(uint32_t ctx, int id);
/* Reads a color buffer as BGRA rows from the top (4*w*h bytes in *data, free with surface_free); 0: no such drawable. */
int twilight_surface_read(uint32_t ctx, int id, int front, uint8_t **data, int *w, int *h);
void twilight_surface_free(uint8_t *data, size_t len);
void twilight_surface_write(uint32_t ctx, int id, int front, int width, int height, const uint8_t *pixels);
/* The context's own default framebuffer takes this size. */
void twilight_surface_set(uint32_t ctx, int width, int height);
/* Swaps the drawable ctx draws to (exchange: the buffers trade places, else back is copied to front); submits. */
void twilight_swap(uint32_t ctx, int exchange);
/* EGL images: op 1 creates (returns a handle > 0 or minus the EGL error), op 2 destroys. Not supported yet. */
int64_t twilight_egl_image(int op, uint32_t src, unsigned target, unsigned name, int level);
/* Function called after glFlush / glFinish (finish = 1), on the calling thread; NULL removes it. */
void twilight_set_flush_hook(void (*hook)(int finish));

/* Commands that were called without being implemented: count, name of entry i, number of calls of entry i. */
uint32_t twilight_unimplemented_count(void);
int twilight_unimplemented_name(uint32_t i, char *dst, int cap);
uint64_t twilight_unimplemented_calls(uint32_t i);

#ifdef __cplusplus
}
#endif
#endif
