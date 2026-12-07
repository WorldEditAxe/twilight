/*
 * native-state-web.h -- glmark2's native window system for a web page on Twilight: the page's canvas.
 *
 * GPL-3.0-or-later, as glmark2.
 */
#ifndef GLMARK2_NATIVE_STATE_WEB_H_
#define GLMARK2_NATIVE_STATE_WEB_H_

#include "native-state.h"

class NativeStateWeb : public NativeState
{
public:
    bool init_display() override;
    void* display() override;
    bool create_window(WindowProperties const& properties) override;
    void* window(WindowProperties& properties) override;
    void visible(bool v) override;
    bool should_quit() override;
    void flip() override;

private:
    WindowProperties properties_;
    bool should_quit_ = false;
};

#endif /* GLMARK2_NATIVE_STATE_WEB_H_ */
