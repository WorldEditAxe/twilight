/*-------------------------------------------------------------------------
 * dEQP / glcts platform for twilight. Two engines, chosen when a context is created:
 *  - RPC (default): a Node process running twilight's GL46 (WebGPU via Dawn), reached through the RPC bridge in
 *    wgpuBridge.cpp;
 *  - Rust ($TWILIGHT_GLCTS_ENGINE=rust): the Rust engine's libGL.so.1, loaded in-process (wgpuRust.cpp).
 *-------------------------------------------------------------------------*/

#include "tcuPlatform.hpp"
#include "tcuRenderTarget.hpp"
#include "tcuDefs.hpp"
#include "gluPlatform.hpp"
#include "gluRenderConfig.hpp"
#include "gluRenderContext.hpp"
#include "gluContextFactory.hpp"
#include "glwFunctions.hpp"
#include "glwEnums.hpp"

#include "wgpuBridge.hpp"
#include "wgpuRust.hpp"

#include <cstdlib>

namespace tcu
{
namespace wgpu
{

class RenderContext : public glu::RenderContext
{
public:
    RenderContext(const glu::RenderConfig &config, const glu::RenderContext *sharedContext);
    ~RenderContext(void);

    glu::ContextType getType(void) const
    {
        return m_type;
    }
    const glw::Functions &getFunctions(void) const
    {
        return m_functions;
    }
    const tcu::RenderTarget &getRenderTarget(void) const
    {
        return m_renderTarget;
    }
    void postIterate(void);
    void makeCurrent(void);
    glw::GenericFuncType getProcAddress(const char *name) const
    {
        if (m_rust)
            return wgpurust::Loader().get(name);
        return wgpubridge::StubLoader().get(name);
    }

private:
    glu::ContextType m_type;
    tcu::RenderTarget m_renderTarget;
    wgpubridge::Connection *m_conn;
    wgpurust::Context *m_rust;
    glw::Functions m_functions;

    void initRust(const glu::RenderConfig &config, const RenderContext *share);
};

static int orDefault(int v, int d)
{
    return v == glu::RenderConfig::DONT_CARE ? d : v;
}

RenderContext::RenderContext(const glu::RenderConfig &config, const glu::RenderContext *sharedContext)
    : m_type(config.type)
    , m_conn(nullptr)
    , m_rust(nullptr)
{
    const glu::ApiType api = config.type.getAPI();
    const bool es          = api.getProfile() == glu::PROFILE_ES;
    if (wgpurust::selected())
    {
        // The engine decides what it supports; the validation below is the RPC path's.
        const RenderContext *rustShare = dynamic_cast<const RenderContext *>(sharedContext);
        if (sharedContext && (!rustShare || !rustShare->m_rust))
            throw tcu::NotSupportedError("twilight: the shared context is not a Rust-engine context");
        initRust(config, rustShare);
        return;
    }
    if (es)
    {
        // OpenGL ES 2.0 - 3.2: every ES context is an ES 3.2 context (a compatible later version, as EGL allows
        // and Mesa does).
        if (api.getMajorVersion() < 2 || api.getMajorVersion() > 3 || (api.getMajorVersion() == 3 && api.getMinorVersion() > 2))
            throw tcu::NotSupportedError("twilight provides OpenGL ES contexts 2.0 - 3.2 only");
    }
    else if (api.getProfile() != glu::PROFILE_CORE || api.getMajorVersion() < 3 ||
             (api.getMajorVersion() == 4 && api.getMinorVersion() > 6) || api.getMajorVersion() > 4)
        throw tcu::NotSupportedError("twilight provides OpenGL core profile contexts up to 4.6 and OpenGL ES up to 3.2 only");
    const RenderContext *share = dynamic_cast<const RenderContext *>(sharedContext);
    if (sharedContext && !share)
        throw tcu::NotSupportedError("twilight: the shared context is not a twilight context");
    if (config.componentType == glu::RenderConfig::COMPONENT_TYPE_FLOAT)
        throw tcu::NotSupportedError("twilight: floating-point default framebuffer not supported");

    const int red     = orDefault(config.redBits, 8);
    const int green   = orDefault(config.greenBits, 8);
    const int blue    = orDefault(config.blueBits, 8);
    const int alpha   = orDefault(config.alphaBits, 8);
    const int depth   = orDefault(config.depthBits, 24);
    const int stencil = orDefault(config.stencilBits, 8);
    const int samples = orDefault(config.numSamples, 0);
    if ((red != 8 && red != 0) || green != red || blue != red || (alpha != 8 && alpha != 0) || (depth != 24 && depth != 0) ||
        (stencil != 8 && stencil != 0) || (samples != 0 && samples != 1 && samples != 4))
        throw tcu::NotSupportedError("twilight: unsupported default framebuffer configuration");

    wgpubridge::ContextParams p;
    p.width       = orDefault(config.width, 256);
    p.height      = orDefault(config.height, 256);
    p.redBits     = red;
    p.alphaBits   = alpha;
    p.depthBits   = depth;
    p.shareWith   = share ? share->m_conn : nullptr;
    p.loseContextOnReset = config.resetNotificationStrategy == glu::RESET_NOTIFICATION_STRATEGY_LOSE_CONTEXT_ON_RESET;
    p.stencilBits = stencil;
    p.samples     = samples > 1 ? samples : 0;
    p.flags       = (int)config.type.getFlags();
    p.esVersion   = es ? 32 : 0;

    m_conn = wgpubridge::connect(p);
    if (!m_conn)
        throw tcu::ResourceError("twilight: context creation failed on the server");
    wgpubridge::makeCurrent(m_conn);

    const int effectiveDepth   = depth > 0 ? 24 : 0;
    const int effectiveStencil = stencil > 0 ? 8 : 0;
    m_renderTarget             = tcu::RenderTarget(p.width, p.height, tcu::PixelFormat(8, 8, 8, alpha > 0 ? 8 : 0),
                                                   effectiveDepth, effectiveStencil, p.samples);

    wgpubridge::StubLoader loader;
    glu::initCoreFunctions(&m_functions, &loader, api);
    glu::initExtensionFunctions(&m_functions, &loader, api);
}

// Rust engine: the render config is passed through (ES contexts are 3.2, as on the RPC path) and the engine refuses
// what it does not support.
void RenderContext::initRust(const glu::RenderConfig &config, const RenderContext *share)
{
    const glu::ApiType api = config.type.getAPI();
    wgpurust::ContextParams p = {};
    p.width              = orDefault(config.width, 256);
    p.height             = orDefault(config.height, 256);
    p.alpha              = orDefault(config.alphaBits, 8) > 0;
    p.depth              = orDefault(config.depthBits, 24) > 0;
    p.stencil            = orDefault(config.stencilBits, 8) > 0;
    p.samples            = orDefault(config.numSamples, 0);
    p.es                 = api.getProfile() == glu::PROFILE_ES;
    p.major              = p.es ? 3 : api.getMajorVersion();
    p.minor              = p.es ? 2 : api.getMinorVersion();
    p.debug              = (config.type.getFlags() & glu::CONTEXT_DEBUG) != 0;
    p.forwardCompatible  = (config.type.getFlags() & glu::CONTEXT_FORWARD_COMPATIBLE) != 0;
    p.robust             = (config.type.getFlags() & glu::CONTEXT_ROBUST) != 0;
    p.noError            = (config.type.getFlags() & glu::CONTEXT_NO_ERROR) != 0;
    p.loseContextOnReset = config.resetNotificationStrategy == glu::RESET_NOTIFICATION_STRATEGY_LOSE_CONTEXT_ON_RESET;
    if (config.componentType == glu::RenderConfig::COMPONENT_TYPE_FLOAT)
        throw tcu::NotSupportedError("twilight: floating-point default framebuffer not supported");

    m_rust = wgpurust::create(p, share ? share->m_rust : nullptr);
    wgpurust::makeCurrent(m_rust);

    m_renderTarget = tcu::RenderTarget(
        p.width, p.height,
        tcu::PixelFormat(orDefault(config.redBits, 8), orDefault(config.greenBits, 8), orDefault(config.blueBits, 8),
                         p.alpha ? orDefault(config.alphaBits, 8) : 0),
        p.depth ? 24 : 0, p.stencil ? 8 : 0, p.samples > 1 ? p.samples : 0);

    wgpurust::Loader loader;
    glu::initCoreFunctions(&m_functions, &loader, api);
    glu::initExtensionFunctions(&m_functions, &loader, api);
}

RenderContext::~RenderContext(void)
{
    if (m_rust)
        wgpurust::destroy(m_rust);
    else
        wgpubridge::disconnect(m_conn);
}

void RenderContext::postIterate(void)
{
    if (m_rust)
    {
        // No swap: the default framebuffer is read back in place.
        m_functions.flush();
        return;
    }
    wgpubridge::flush(m_conn);
}

void RenderContext::makeCurrent(void)
{
    if (m_rust)
        wgpurust::makeCurrent(m_rust);
    else
        wgpubridge::makeCurrent(m_conn);
}

class ContextFactory : public glu::ContextFactory
{
public:
    ContextFactory(void) : glu::ContextFactory("twilight", "twilight GL on WebGPU (RPC bridge to the TS engine, or the in-process Rust engine)")
    {
    }
    glu::RenderContext *createContext(const glu::RenderConfig &config, const tcu::CommandLine &,
                                      const glu::RenderContext *sharedContext) const
    {
        return new RenderContext(config, sharedContext);
    }
};

class Platform : public tcu::Platform, private glu::Platform
{
public:
    Platform(void)
    {
        m_contextFactoryRegistry.registerFactory(new ContextFactory());
    }
    const glu::Platform &getGLPlatform(void) const
    {
        return static_cast<const glu::Platform &>(*this);
    }
    void getMemoryLimits(tcu::PlatformMemoryLimits &limits) const
    {
        // (64-bit arithmetic: 4096u * 1024 * 1024 wraps to 0 in 32 bits, which made tests shrink to 0x0.)
        limits.totalSystemMemory                 = std::size_t(4096) * 1024 * 1024;
        limits.totalDeviceLocalMemory            = 0;
        limits.deviceMemoryAllocationGranularity = 64 * 1024;
        limits.devicePageSize                    = 4096;
        limits.devicePageTableEntrySize          = 8;
        limits.devicePageTableHierarchyLevels    = 3;
    }
};

} // namespace wgpu
} // namespace tcu

tcu::Platform *createPlatform(void)
{
    return new tcu::wgpu::Platform();
}
