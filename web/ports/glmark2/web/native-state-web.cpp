/*
 * native-state-web.cpp -- glmark2's native window system for a web page on Twilight.
 *
 * The window is the page's canvas, whose drawing-buffer size the page sets (web_canvas_size): glmark2 renders at that
 * size whatever --size asked for, as its X11 flavour does in fullscreen. The frame is shown by the GL state's swap
 * (web_swap_and_wait, which also returns control to the browser until the next animation frame), so flip() has nothing
 * left to do. Escape stops the run, as in the X11 flavour: the scene being drawn ends and the score of the scenes run so
 * far is printed.
 *
 * GPL-3.0-or-later, as glmark2.
 */
#include "native-state-web.h"
#include "log.h"

extern "C" {
#include "web.h"
}

/* USB HID usage of the Escape key (SDL_SCANCODE_ESCAPE), as web.h's key events carry. */
static const int SCANCODE_ESCAPE = 41;

bool
NativeStateWeb::init_display()
{
    return true;
}

void*
NativeStateWeb::display()
{
    return nullptr;
}

bool
NativeStateWeb::create_window(WindowProperties const& properties)
{
    int width = 0, height = 0;
    web_canvas_size(&width, &height);
    if (width <= 0 || height <= 0) {
        Log::error("The canvas has no size (%dx%d)\n", width, height);
        return false;
    }
    if (!properties.fullscreen &&
        (properties.width != width || properties.height != height))
    {
        Log::info("Rendering at the canvas size, %dx%d (asked for %dx%d)\n",
                  width, height, properties.width, properties.height);
    }

    properties_ = properties;
    properties_.width = width;
    properties_.height = height;
    return true;
}

void*
NativeStateWeb::window(WindowProperties& properties)
{
    properties = properties_;
    return nullptr;
}

void
NativeStateWeb::visible(bool /*v*/)
{
}

bool
NativeStateWeb::should_quit()
{
    web_event_t event;
    while (web_poll_event(&event)) {
        if (event.type == WEB_EV_KEY && event.b && event.a == SCANCODE_ESCAPE)
            should_quit_ = true;
    }
    return should_quit_;
}

void
NativeStateWeb::flip()
{
}
