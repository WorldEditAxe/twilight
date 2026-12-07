/* Interface between the window system front ends (egl.cpp, glx.cpp) and the GL RPC transport (bridge.cpp). */
#pragma once

#include <stdint.h>
#include <vector>

#define WB_EXPORT __attribute__((visibility("default")))

namespace wgpunative
{
struct Connection;

enum Api
{
    API_GL   = 0,
    API_GLES = 1
};

enum Profile
{
    PROFILE_CORE   = 0,
    PROFILE_COMPAT = 1
};

struct ContextParams
{
    int width, height;
    int red, green, blue, alpha, depth, stencil, samples;
    int major, minor;
    int profile; // Profile
    int flags;   // EGL_CONTEXT_FLAGS_KHR bits (debug 1, forward compatible 2, robust 4)
    int api;     // Api
    // Objects shared with this context (GLX / EGL share context), or nullptr.
    Connection *share;
    // 0 (default) or 1: separate front and back buffers; 2: single-buffered. Accumulation buffer bits per component.
    int doubleBuffered;
    int accumBits;
};

// Opens a connection to a Twilight server (or the in-process engine, see inproc.cpp) and creates its GL context
// (nullptr on failure).
Connection *connect(const ContextParams &p);
void disconnect(Connection *c);
// Per-thread current connection (nullptr: none).
void makeCurrent(Connection *c);
Connection *getCurrent(void);
// In a forked child: no current connection (the parent's are not used; nothing is sent on them).
void makeCurrentAfterFork(void);
// The default framebuffer of c is now its own buffers at this size (EGL pbuffers / surfaceless: 0x0).
void setSurface(Connection *c, int width, int height);
// Drawables shared by the contexts of the process (window system drawables): the default framebuffer of c becomes
// drawable `draw` (created / resized to drawW x drawH), reads use drawable `read`. Ids are > 0; 0: c's own buffers.
// init: the context's first binding (viewport and scissor = the drawable size). drawCfg / readCfg: configuration of a
// drawable created by this binding (SURFACE_* bits).
enum SurfaceCfg
{
    SURFACE_SINGLE = 1, // one color buffer (EGL pixmaps; pbuffers have a front and a back buffer)
    SURFACE_SRGB   = 2, // sRGB color buffers (EGL_GL_COLORSPACE_SRGB)
    // Color format (bits 2-4: 0 the binding context's configuration, else SURFACE_FMT_*), and with SURFACE_EXPLICIT
    // depth / stencil / multisampling of the drawable's own configuration.
    SURFACE_FMT_SHIFT = 2,
    SURFACE_DEPTH     = 1 << 5,
    SURFACE_STENCIL   = 1 << 6,
    SURFACE_MS        = 1 << 7,
    SURFACE_EXPLICIT  = 1 << 8,
    // The sample count of a multisampled drawable (6 bits; 0 with SURFACE_MS: 4).
    SURFACE_SAMPLES_SHIFT = 9
};
enum SurfaceFormat
{
    SURFACE_FMT_RGBA8 = 1,
    SURFACE_FMT_RGB8,
    SURFACE_FMT_RGB565,
    SURFACE_FMT_RGBA4,
    SURFACE_FMT_RGB5_A1,
    SURFACE_FMT_RGB10_A2,
    SURFACE_FMT_RGBA16F
};
void bindSurfaces(Connection *c, int draw, int drawW, int drawH, int read, int readW, int readH, bool init, int drawCfg = 0,
                  int readCfg = 0);
void destroySurface(Connection *c, int id);
// Allocates a drawable id (process-wide).
int newSurfaceId(void);
// The color buffer of drawable `id` (0: the default framebuffer of c; front: the front buffer of a double-buffered
// drawable) as BGRA rows from the top. False when there is no such drawable.
bool readSurface(Connection *c, int id, bool front, std::vector<uint8_t> &pixels, int *width, int *height);
// BGRA rows from the top into a color buffer of drawable `id` (X pixmap contents).
void writeSurface(Connection *c, int id, bool front, int width, int height, const uint8_t *pixels);
// EGL images on the server: op 1 creates one from object `name` of the source context (EGL target, level): returns
// its handle (> 0) or minus the EGL error; op 2 destroys image `name` (1: done).
int64_t eglImageOp(Connection *via, int op, Connection *source, unsigned target, unsigned name, int level);
void swapBuffers(Connection *c, bool exchange = false);
void finish(Connection *c);
void flush(Connection *c);
// Sends the queued commands of c and waits until the server has executed them (ordering across contexts).
void sync(Connection *c);
// Adds a function called after glFlush / glFinish (on the calling thread; finish: 1 for glFinish): window systems present front buffer
// rendering then.
void setFlushHook(void (*hook)(int finish));
// Exported GL entry point by name (nullptr if unknown).
void (*lookup(const char *name))(void);
// In-process mode: true while the engine runs on this thread (driver code inside it calling EGL must reach the
// system's EGL, see egl.cpp), and the system's libEGL.so.1 entry point `name`.
bool inEngine(void);
void (*realEGL(const char *name))(void);
// In-process mode: starts the engine now (libglvnd vendors: before the dispatcher is inside a make-current, where
// the Vulkan driver's own EGL calls would re-enter it).
void warmUp(void);
// Statistics of the transport ("server" or "inproc" mode, round trips).
const char *transportName(void);
} // namespace wgpunative
