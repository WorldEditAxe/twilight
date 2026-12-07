#ifndef _WGPUBRIDGE_HPP
#define _WGPUBRIDGE_HPP
/*-------------------------------------------------------------------------
 * twilight glcts bridge: GL calls forwarded over a Unix socket to a Node
 * process running the twilight GL46 context (tools/glcts/server.mjs).
 *-------------------------------------------------------------------------*/

#include "glwDefs.hpp"
#include "glwFunctionLoader.hpp"

namespace wgpubridge
{

struct Connection;

struct ContextParams
{
    int width;
    int height;
    int redBits;
    int alphaBits;
    int depthBits;
    // Context whose objects the new context shares (glu shared contexts), or null.
    Connection *shareWith;
    // glu::RESET_NOTIFICATION_STRATEGY_LOSE_CONTEXT_ON_RESET requested.
    bool loseContextOnReset;
    int stencilBits;
    int samples;
    int flags;
    int esVersion; // OpenGL ES: major * 10 + minor; 0: desktop OpenGL
};

// Connects to the server (socket path from $TWILIGHT_GLCTS_SOCKET) and creates a GL46 context there.
Connection *connect(const ContextParams &params);
void disconnect(Connection *conn);
void makeCurrent(Connection *conn);
Connection *getCurrent(void);
// Submit batched calls without waiting.
void flush(Connection *conn);

class StubLoader : public glw::FunctionLoader
{
public:
    glw::GenericFuncType get(const char *name) const;
};

} // namespace wgpubridge

#endif // _WGPUBRIDGE_HPP
