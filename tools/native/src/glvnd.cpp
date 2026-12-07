/*-------------------------------------------------------------------------
 * twilight native shim: libglvnd vendor library (libGLX_twilight.so.0 /
 * libEGL_twilight.so.0, one file).
 *
 * The system's libGL / libGLX / libEGL (libglvnd) load this library when it is
 * selected (__GLX_VENDOR_LIBRARY_NAME=twilight, __EGL_VENDOR_LIBRARY_FILENAMES=
 * <dir>/50_twilight.json) and dispatch the GLX / EGL / GL calls of the program to
 * the same front ends as the drop-in libraries (glx.cpp, egl.cpp, bridge.cpp).
 * GLX / EGL extension functions libglvnd does not dispatch itself are dispatched to
 * this vendor (it is assumed to be the vendor of the screens / displays the program
 * uses: the one selected).
 *-------------------------------------------------------------------------*/

#include "bridge.h"

#include <glvnd/libeglabi.h>
#ifdef WB_HAVE_GLX
#include <glvnd/libglxabi.h>
#endif

#include <cstring>

using namespace wgpunative;

#define VENDOR_EXPORT extern "C" __attribute__((visibility("default")))

// --- GLX ---
#ifdef WB_HAVE_GLX
extern "C" __GLXextFuncPtr glXGetProcAddressARB(const GLubyte *);
extern "C" GLXContext glXCreateContextAttribsARB(Display *, GLXFBConfig, GLXContext, Bool, const int *);
extern "C" void glXDestroyContext(Display *, GLXContext);

namespace
{
const __GLXapiExports *g_glx = nullptr;
__GLXvendorInfo *g_glxVendor = nullptr;

// GLX extension functions the vendor-neutral libGLX does not dispatch: called through stubs that record the objects
// they create (contexts) with libGLX.
GLXContext stubCreateContextAttribsARB(Display *dpy, GLXFBConfig config, GLXContext share, Bool direct, const int *attribs)
{
    GLXContext c = glXCreateContextAttribsARB(dpy, config, share, direct, attribs);
    if (c && g_glx)
        g_glx->addVendorContextMapping(dpy, c, g_glxVendor);
    return c;
}

Bool glxIsScreenSupported(Display *dpy, int screen)
{
    (void)dpy;
    (void)screen;
    return True;
}

void *glxGetProcAddress(const GLubyte *name)
{
    return (void *)glXGetProcAddressARB(name);
}

void *glxGetDispatchAddress(const GLubyte *name)
{
    const char *n = (const char *)name;
    if (strncmp(n, "glX", 3) != 0)
        return nullptr;
    if (strcmp(n, "glXCreateContextAttribsARB") == 0)
        return (void *)stubCreateContextAttribsARB;
    return (void *)glXGetProcAddressARB(name);
}

void glxSetDispatchIndex(const GLubyte *name, int index)
{
    (void)name;
    (void)index;
}

GLboolean noPatch(int type, int stubSize)
{
    (void)type;
    (void)stubSize;
    return GL_FALSE;
}
} // namespace

VENDOR_EXPORT Bool __glx_Main(uint32_t version, const __GLXapiExports *exports, __GLXvendorInfo *vendor, __GLXapiImports *imports)
{
    if (GLX_VENDOR_ABI_GET_MAJOR_VERSION(version) != GLX_VENDOR_ABI_MAJOR_VERSION ||
        GLX_VENDOR_ABI_GET_MINOR_VERSION(version) < GLX_VENDOR_ABI_MINOR_VERSION)
        return False;
    g_glx                       = exports;
    g_glxVendor                 = vendor;
    imports->isScreenSupported  = glxIsScreenSupported;
    imports->getProcAddress     = glxGetProcAddress;
    imports->getDispatchAddress = glxGetDispatchAddress;
    imports->setDispatchIndex   = glxSetDispatchIndex;
    imports->notifyError        = nullptr;
    imports->isPatchSupported   = noPatch;
    imports->initiatePatch      = nullptr;
    imports->releasePatch       = nullptr;
    imports->patchThreadAttach  = nullptr;
    return True;
}
#endif

// --- EGL ---
extern "C" EGLDisplay eglGetPlatformDisplay(EGLenum platform, void *native, const EGLAttrib *attribs);
extern "C" __eglMustCastToProperFunctionPointerType eglGetProcAddress(const char *name);
extern "C" const char *eglQueryString(EGLDisplay dpy, EGLint name);

namespace
{
EGLDisplay eglvGetPlatformDisplay(EGLenum platform, void *native, const EGLAttrib *attribs)
{
    return eglGetPlatformDisplay(platform, native, attribs);
}

EGLBoolean eglvSupportsAPI(EGLenum api)
{
    return api == EGL_OPENGL_API || api == EGL_OPENGL_ES_API;
}

const char *eglvVendorString(int name)
{
    if (name == __EGL_VENDOR_STRING_PLATFORM_EXTENSIONS)
        return eglQueryString(EGL_NO_DISPLAY, EGL_EXTENSIONS);
    return nullptr;
}

void *eglvGetProcAddress(const char *name)
{
    return (void *)eglGetProcAddress(name);
}

// EGL extension functions: dispatched to this vendor.
void *eglvGetDispatchAddress(const char *name)
{
    if (strncmp(name, "egl", 3) != 0)
        return nullptr;
    return (void *)eglGetProcAddress(name);
}

void eglvSetDispatchIndex(const char *name, int index)
{
    (void)name;
    (void)index;
}

GLboolean eglvNoPatch(int type, int stubSize)
{
    (void)type;
    (void)stubSize;
    return GL_FALSE;
}
} // namespace

VENDOR_EXPORT EGLBoolean __egl_Main(uint32_t version, const __EGLapiExports *exports, __EGLvendorInfo *vendor, __EGLapiImports *imports)
{
    (void)exports;
    (void)vendor;
    if (EGL_VENDOR_ABI_GET_MAJOR_VERSION(version) != EGL_VENDOR_ABI_MAJOR_VERSION ||
        EGL_VENDOR_ABI_GET_MINOR_VERSION(version) < EGL_VENDOR_ABI_MINOR_VERSION)
        return EGL_FALSE;
    imports->getPlatformDisplay        = eglvGetPlatformDisplay;
    imports->getSupportsAPI            = eglvSupportsAPI;
    imports->getVendorString           = eglvVendorString;
    imports->getProcAddress            = eglvGetProcAddress;
    imports->getDispatchAddress        = eglvGetDispatchAddress;
    imports->setDispatchIndex          = eglvSetDispatchIndex;
    imports->isPatchSupported          = eglvNoPatch;
    imports->initiatePatch             = nullptr;
    imports->releasePatch              = nullptr;
    imports->patchThreadAttach         = nullptr;
    imports->findNativeDisplayPlatform = nullptr;
    return EGL_TRUE;
}
