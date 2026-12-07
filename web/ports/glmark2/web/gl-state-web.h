/*
 * gl-state-web.h -- glmark2's GL state for a web page on Twilight: one OpenGL ES context on the page's canvas.
 *
 * GPL-3.0-or-later, as glmark2.
 */
#ifndef GLMARK2_GL_STATE_WEB_H_
#define GLMARK2_GL_STATE_WEB_H_

#include "gl-state.h"
#include "gl-visual-config.h"

class GLStateWeb : public GLState
{
public:
    bool init_display(void *native_display, GLVisualConfig& config_pref) override;
    bool init_surface(void *native_window) override;
    bool init_gl_extensions() override;
    bool valid() override;
    bool reset() override;
    void swap() override;
    bool gotNativeConfig(intptr_t& vid, std::vector<uint64_t>& mods) override;
    void getVisualConfig(GLVisualConfig& vc) override;
    bool supports_sync() override;
    std::unique_ptr<GLStateSync> sync() override;

private:
    bool context_ = false;
    bool loaded_ = false;
    GLVisualConfig requested_;
};

#endif /* GLMARK2_GL_STATE_WEB_H_ */
