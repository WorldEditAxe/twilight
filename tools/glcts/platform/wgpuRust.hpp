#ifndef _WGPURUST_HPP
#define _WGPURUST_HPP
/*-------------------------------------------------------------------------
 * twilight glcts backend for the Rust engine: the desktop libGL.so.1 built from rust/crates/platform-desktop is
 * loaded with dlopen ($TWILIGHT_RUST_LIBGL: its full path) and used in-process through the headless embedding API
 * of rust/crates/platform-desktop/include/twilight.h. No server process, no RPC.
 *-------------------------------------------------------------------------*/

#include "glwDefs.hpp"
#include "glwFunctionLoader.hpp"

namespace wgpurust
{

// Default framebuffer and context parameters, translated from glu::RenderConfig by the platform.
struct ContextParams
{
    int width;
    int height;
    bool alpha;
    bool depth;
    bool stencil;
    int samples;
    bool es; // OpenGL ES (profile ES), else core profile
    int major;
    int minor;
    bool debug;
    bool forwardCompatible;
    bool robust;
    bool noError;
    bool loseContextOnReset;
};

struct Context;

// True when the environment selects the Rust engine (TWILIGHT_GLCTS_ENGINE=rust).
bool selected(void);

// Loads the library (once) and creates a context; shareWith is another Rust context or null. Throws
// tcu::NotSupportedError (the engine refuses the configuration) or tcu::ResourceError.
Context *create(const ContextParams &params, const Context *shareWith);
// Destroys the context (releasing it first when it is current).
void destroy(Context *ctx);
void makeCurrent(Context *ctx);

// Entry points of the loaded library: twilight_get_proc_address, falling back to dlsym.
class Loader : public glw::FunctionLoader
{
public:
    glw::GenericFuncType get(const char *name) const;
};

} // namespace wgpurust

#endif // _WGPURUST_HPP
