/*
 * gl-state-web.cpp -- glmark2's GL state for a web page on Twilight.
 *
 * The page makes one OpenGL ES 2.0 context on its canvas (web_gl_create, Twilight translating it to WebGPU), current for
 * the whole run: there is no EGL, and a page has no second context to give each scene, so the web flavour runs with
 * --reuse-context always on (main.cpp, as glmark2's Android build does), and reset() has nothing to destroy. glad
 * loads the GL ES 2.0 commands and extensions through web_gl_proc, which returns each of Twilight's functions as an
 * entry of the function table the program shares with Twilight, as eglGetProcAddress would. swap() shows the frame and
 * returns at the browser's next animation frame (a suspending import, JSPI): the browser presents at the display's
 * refresh rate, so frame rates are bounded by it, as with a swap interval of 1.
 *
 * GPL-3.0-or-later, as glmark2.
 */
#include "gl-state-web.h"
#include "gl-headers.h"
#include "log.h"
#include "options.h"

extern "C" {
#include "web.h"
}

/* SDL_GL_CONTEXT_PROFILE_ES, the profile mask web_gl_create takes. */
static const int PROFILE_ES = 4;

static GLADapiproc
load_proc(void * /*userdata*/, const char *name)
{
    int index = web_gl_proc(name);
    return index ? reinterpret_cast<GLADapiproc>(static_cast<uintptr_t>(index)) : nullptr;
}

bool
GLStateWeb::init_display(void * /*native_display*/, GLVisualConfig& config_pref)
{
    if (context_)
        return true;

    requested_ = config_pref;
    /* The visual config's 1 and -1 mean "any" and "don't care": ask for the usual 24-bit depth and no stencil then. */
    int depth = config_pref.depth > 1 ? config_pref.depth : 24;
    int stencil = config_pref.stencil > 0 ? config_pref.stencil : 0;
    int samples = config_pref.samples > 0 ? config_pref.samples : 0;

    if (web_gl_create(PROFILE_ES, 2, 0, depth, stencil, samples) != 0) {
        Log::error("Could not create an OpenGL ES 2.0 context on the canvas\n");
        return false;
    }
    context_ = true;

    Log::info("** The page presents at the display's refresh rate: results are bounded above by it.\n");
    return true;
}

bool
GLStateWeb::init_surface(void * /*native_window*/)
{
    return context_;
}

bool
GLStateWeb::init_gl_extensions()
{
    if (loaded_)
        return true;

    if (!gladLoadGLES2UserPtr(load_proc, nullptr)) {
        Log::error("Loading GLESv2 entry points failed.\n");
        return false;
    }

    GLExtensions::MapBuffer = glMapBufferOES;
    GLExtensions::UnmapBuffer = glUnmapBufferOES;

    GLExtensions::GenFramebuffers = glGenFramebuffers;
    GLExtensions::DeleteFramebuffers = glDeleteFramebuffers;
    GLExtensions::BindFramebuffer = glBindFramebuffer;
    GLExtensions::FramebufferTexture2D = glFramebufferTexture2D;
    GLExtensions::FramebufferRenderbuffer = glFramebufferRenderbuffer;
    GLExtensions::CheckFramebufferStatus = glCheckFramebufferStatus;

    GLExtensions::GenRenderbuffers = glGenRenderbuffers;
    GLExtensions::DeleteRenderbuffers = glDeleteRenderbuffers;
    GLExtensions::BindRenderbuffer = glBindRenderbuffer;
    GLExtensions::RenderbufferStorage = glRenderbufferStorage;

    GLExtensions::GenerateMipmap = glGenerateMipmap;

    loaded_ = true;
    return true;
}

bool
GLStateWeb::valid()
{
    return context_ && init_gl_extensions();
}

bool
GLStateWeb::reset()
{
    /* The one context stays (see above). */
    return context_;
}

void
GLStateWeb::swap()
{
    web_swap_and_wait();
}

bool
GLStateWeb::gotNativeConfig(intptr_t& vid, std::vector<uint64_t>& mods)
{
    vid = 0;
    mods.clear();
    return context_;
}

void
GLStateWeb::getVisualConfig(GLVisualConfig& vc)
{
    if (!loaded_) {
        vc = requested_;
        return;
    }

    /* What the context has, as GL reports it for the default framebuffer. */
    GLint bits[6] = {0};
    const GLenum names[6] = {GL_RED_BITS, GL_GREEN_BITS, GL_BLUE_BITS, GL_ALPHA_BITS, GL_DEPTH_BITS, GL_STENCIL_BITS};
    for (int i = 0; i < 6; i++)
        glGetIntegerv(names[i], &bits[i]);
    GLint samples = 0;
    glGetIntegerv(GL_SAMPLES, &samples);

    vc.id = 0;
    vc.red = bits[0];
    vc.green = bits[1];
    vc.blue = bits[2];
    vc.alpha = bits[3];
    vc.depth = bits[4];
    vc.stencil = bits[5];
    vc.buffer = bits[0] + bits[1] + bits[2] + bits[3];
    vc.samples = samples;
}

bool
GLStateWeb::supports_sync()
{
    /* glmark2's sync objects are EGL's (EGL_KHR_fence_sync); off-screen runs end each frame with glFinish instead. */
    return false;
}

std::unique_ptr<GLStateSync>
GLStateWeb::sync()
{
    return nullptr;
}
