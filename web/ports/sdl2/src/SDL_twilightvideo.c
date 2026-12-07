/*
 * SDL_twilightvideo.c -- SDL2's video driver for a program running in a web page on Twilight.
 *
 * One window, the page's canvas: it always has the canvas's size (a window made at another size is resized to it at
 * once, and a resize of the canvas is a window resize). OpenGL is Twilight's: the context is made on the canvas by the
 * page (web_gl_create), SDL_GL_GetProcAddress returns Twilight's functions as entries of the function table the
 * program shares with Twilight (web_gl_proc), and SDL_GL_SwapWindow shows the frame and returns at the next animation
 * frame (web_swap_and_wait, a suspending import), after mixing the sound the page wants. Input is the page's event
 * queue (web_poll_event), turned into SDL's keyboard, text, mouse and window events.
 *
 * GPL-2.0-or-later.
 */
#include "../../SDL_internal.h"

#ifdef SDL_VIDEO_DRIVER_TWILIGHT

#include "SDL_video.h"
#include "SDL_mouse.h"
#include "SDL_hints.h"
#include "../SDL_sysvideo.h"
#include "../../events/SDL_events_c.h"
#include "../../events/SDL_keyboard_c.h"
#include "../../events/SDL_mouse_c.h"
#include "../../events/SDL_windowevents_c.h"

#include "web.h"

static SDL_Window *the_window;
static int have_context;

static void canvas_size(int *w, int *h)
{
    web_canvas_size(w, h);
    if (*w < 1) {
        *w = 1;
    }
    if (*h < 1) {
        *h = 1;
    }
}

/* -- display ---------------------------------------------------------------------------------------------------------- */

static int TWILIGHT_VideoInit(_THIS)
{
    SDL_DisplayMode mode;
    int w, h;

    canvas_size(&w, &h);
    SDL_zero(mode);
    mode.format = SDL_PIXELFORMAT_RGB888;
    mode.w = w;
    mode.h = h;
    mode.refresh_rate = 60;
    if (SDL_AddBasicVideoDisplay(&mode) < 0) {
        return -1;
    }
    SDL_AddDisplayMode(&_this->displays[0], &mode);
    return 0;
}

static void TWILIGHT_VideoQuit(_THIS)
{
}

static int TWILIGHT_GetDisplayBounds(_THIS, SDL_VideoDisplay *display, SDL_Rect *rect)
{
    rect->x = rect->y = 0;
    canvas_size(&rect->w, &rect->h);
    return 0;
}

static int TWILIGHT_SetDisplayMode(_THIS, SDL_VideoDisplay *display, SDL_DisplayMode *mode)
{
    /* The canvas's size is the page's: every mode is the one there is. */
    return 0;
}

/* -- the window ------------------------------------------------------------------------------------------------------- */

static int TWILIGHT_CreateWindow(_THIS, SDL_Window *window)
{
    int w, h;

    if (the_window) {
        return SDL_SetError("Twilight: there is only one window, the page's canvas");
    }
    the_window = window;
    canvas_size(&w, &h);
    window->x = window->y = 0;
    window->w = window->windowed.w = w;
    window->h = window->windowed.h = h;
    window->flags |= SDL_WINDOW_SHOWN | SDL_WINDOW_INPUT_FOCUS | SDL_WINDOW_MOUSE_FOCUS;
    SDL_SetMouseFocus(window);
    SDL_SetKeyboardFocus(window);
    return 0;
}

static void TWILIGHT_SetWindowSize(_THIS, SDL_Window *window)
{
    /* The size stays the canvas's: tell the program it is still that. */
    int w, h;
    canvas_size(&w, &h);
    SDL_SendWindowEvent(window, SDL_WINDOWEVENT_RESIZED, w, h);
}

static void TWILIGHT_SetWindowFullscreen(_THIS, SDL_Window *window, SDL_VideoDisplay *display, SDL_bool fullscreen)
{
    int w, h;
    canvas_size(&w, &h);
    SDL_SendWindowEvent(window, SDL_WINDOWEVENT_RESIZED, w, h);
}

static void TWILIGHT_GetWindowSizeInPixels(_THIS, SDL_Window *window, int *w, int *h)
{
    canvas_size(w, h);
}

static void TWILIGHT_DestroyWindow(_THIS, SDL_Window *window)
{
    if (window == the_window) {
        the_window = NULL;
    }
}

/* -- OpenGL ----------------------------------------------------------------------------------------------------------- */

static int TWILIGHT_GL_LoadLibrary(_THIS, const char *path)
{
    return 0;
}

static void *TWILIGHT_GL_GetProcAddress(_THIS, const char *proc)
{
    int index = web_gl_proc(proc);
    return index ? (void *)(uintptr_t)index : NULL;
}

static void TWILIGHT_GL_UnloadLibrary(_THIS)
{
}

static SDL_GLContext TWILIGHT_GL_CreateContext(_THIS, SDL_Window *window)
{
    if (have_context) {
        /* One context, shared by every SDL context the program makes (they all draw to the canvas). */
        return (SDL_GLContext)(uintptr_t)1;
    }
    if (web_gl_create(_this->gl_config.profile_mask, _this->gl_config.major_version, _this->gl_config.minor_version,
                      _this->gl_config.depth_size, _this->gl_config.stencil_size,
                      _this->gl_config.multisamplebuffers ? _this->gl_config.multisamplesamples : 0) != 0) {
        SDL_SetError("Twilight: could not make the GL context");
        return NULL;
    }
    have_context = 1;
    return (SDL_GLContext)(uintptr_t)1;
}

static int TWILIGHT_GL_MakeCurrent(_THIS, SDL_Window *window, SDL_GLContext context)
{
    return 0;
}

static void TWILIGHT_GL_GetDrawableSize(_THIS, SDL_Window *window, int *w, int *h)
{
    canvas_size(w, h);
}

static int swap_interval = 1;

static int TWILIGHT_GL_SetSwapInterval(_THIS, int interval)
{
    swap_interval = interval;
    return 0;
}

static int TWILIGHT_GL_GetSwapInterval(_THIS)
{
    return swap_interval;
}

static int TWILIGHT_GL_SwapWindow(_THIS, SDL_Window *window)
{
    TWILIGHT_PumpAudio();
    web_swap_and_wait();
    return 0;
}

static void TWILIGHT_GL_DeleteContext(_THIS, SDL_GLContext context)
{
}

static void TWILIGHT_GL_DefaultProfileConfig(_THIS, int *mask, int *major, int *minor)
{
    /* What a desktop driver gives a program that asks for nothing: a compatibility context. */
    if (*mask == 0) {
        *mask = SDL_GL_CONTEXT_PROFILE_COMPATIBILITY;
    }
}

/* -- input ------------------------------------------------------------------------------------------------------------ */

static void send_text(Uint32 c)
{
    char text[5];
    if (c < 0x20 || c == 0x7f) {
        return;
    }
    if (c < 0x80) {
        text[0] = (char)c;
        text[1] = 0;
    } else if (c < 0x800) {
        text[0] = (char)(0xc0 | (c >> 6));
        text[1] = (char)(0x80 | (c & 0x3f));
        text[2] = 0;
    } else if (c < 0x10000) {
        text[0] = (char)(0xe0 | (c >> 12));
        text[1] = (char)(0x80 | ((c >> 6) & 0x3f));
        text[2] = (char)(0x80 | (c & 0x3f));
        text[3] = 0;
    } else {
        text[0] = (char)(0xf0 | (c >> 18));
        text[1] = (char)(0x80 | ((c >> 12) & 0x3f));
        text[2] = (char)(0x80 | ((c >> 6) & 0x3f));
        text[3] = (char)(0x80 | (c & 0x3f));
        text[4] = 0;
    }
    if (SDL_EventState(SDL_TEXTINPUT, SDL_QUERY)) {
        SDL_SendKeyboardText(text);
    }
}

static void TWILIGHT_PumpEvents(_THIS)
{
    web_event_t e;
    SDL_Window *w = the_window;

    while (web_poll_event(&e)) {
        switch (e.type) {
        case WEB_EV_KEY:
            SDL_SendKeyboardKey(e.b ? SDL_PRESSED : SDL_RELEASED, (SDL_Scancode)e.a);
            break;
        case WEB_EV_CHAR:
            send_text((Uint32)e.a);
            break;
        case WEB_EV_BUTTON:
            if (w) {
                static const Uint8 buttons[] = { 0, SDL_BUTTON_LEFT, SDL_BUTTON_MIDDLE, SDL_BUTTON_RIGHT, SDL_BUTTON_X1, SDL_BUTTON_X2 };
                if (!SDL_GetMouse()->relative_mode) {
                    SDL_SendMouseMotion(w, 0, 0, (int)e.x, (int)e.y);
                }
                if (e.a >= 1 && e.a <= 5) {
                    SDL_SendMouseButton(w, 0, e.b ? SDL_PRESSED : SDL_RELEASED, buttons[e.a]);
                }
            }
            break;
        case WEB_EV_WHEEL:
            if (w) {
                SDL_SendMouseWheel(w, 0, 0.0f, (float)e.a, SDL_MOUSEWHEEL_NORMAL);
            }
            break;
        case WEB_EV_MOTION:
            if (w) {
                SDL_SendMouseMotion(w, 0, e.a ? 1 : 0, (int)e.x, (int)e.y);
            }
            break;
        case WEB_EV_RESIZE:
            if (w) {
                SDL_SendWindowEvent(w, SDL_WINDOWEVENT_RESIZED, e.a, e.b);
            }
            break;
        case WEB_EV_FOCUS:
            if (w) {
                SDL_SendWindowEvent(w, e.a ? SDL_WINDOWEVENT_FOCUS_GAINED : SDL_WINDOWEVENT_FOCUS_LOST, 0, 0);
            }
            break;
        default:
            break;
        }
    }
}

/* -- the mouse -------------------------------------------------------------------------------------------------------- */

static SDL_Cursor *TWILIGHT_CreateDefaultCursor(void)
{
    return (SDL_Cursor *)SDL_calloc(1, sizeof(SDL_Cursor));
}

static SDL_Cursor *TWILIGHT_CreateCursor(SDL_Surface *surface, int hot_x, int hot_y)
{
    return TWILIGHT_CreateDefaultCursor();
}

static SDL_Cursor *TWILIGHT_CreateSystemCursor(SDL_SystemCursor id)
{
    return TWILIGHT_CreateDefaultCursor();
}

static void TWILIGHT_FreeCursor(SDL_Cursor *cursor)
{
    SDL_free(cursor);
}

static int TWILIGHT_ShowCursor(SDL_Cursor *cursor)
{
    web_show_cursor(cursor != NULL);
    return 0;
}

static int TWILIGHT_SetRelativeMouseMode(SDL_bool enabled)
{
    web_relative_mouse(enabled ? 1 : 0);
    return 0;
}

static void TWILIGHT_WarpMouse(SDL_Window *window, int x, int y)
{
    /* A page cannot move the pointer. */
}

static void init_mouse(void)
{
    SDL_Mouse *mouse = SDL_GetMouse();
    mouse->CreateCursor = TWILIGHT_CreateCursor;
    mouse->CreateSystemCursor = TWILIGHT_CreateSystemCursor;
    mouse->ShowCursor = TWILIGHT_ShowCursor;
    mouse->FreeCursor = TWILIGHT_FreeCursor;
    mouse->WarpMouse = TWILIGHT_WarpMouse;
    mouse->SetRelativeMouseMode = TWILIGHT_SetRelativeMouseMode;
    SDL_SetDefaultCursor(TWILIGHT_CreateDefaultCursor());
}

static int TWILIGHT_VideoInitAll(_THIS)
{
    if (TWILIGHT_VideoInit(_this) < 0) {
        return -1;
    }
    init_mouse();
    return 0;
}

/* -- the device ------------------------------------------------------------------------------------------------------- */

static void TWILIGHT_DeleteDevice(SDL_VideoDevice *device)
{
    SDL_free(device);
}

static SDL_VideoDevice *TWILIGHT_CreateDevice(void)
{
    SDL_VideoDevice *device = (SDL_VideoDevice *)SDL_calloc(1, sizeof(SDL_VideoDevice));
    if (!device) {
        SDL_OutOfMemory();
        return NULL;
    }
    device->VideoInit = TWILIGHT_VideoInitAll;
    device->VideoQuit = TWILIGHT_VideoQuit;
    device->GetDisplayBounds = TWILIGHT_GetDisplayBounds;
    device->GetDisplayUsableBounds = TWILIGHT_GetDisplayBounds;
    device->SetDisplayMode = TWILIGHT_SetDisplayMode;
    device->PumpEvents = TWILIGHT_PumpEvents;
    device->CreateSDLWindow = TWILIGHT_CreateWindow;
    device->SetWindowSize = TWILIGHT_SetWindowSize;
    device->SetWindowFullscreen = TWILIGHT_SetWindowFullscreen;
    device->GetWindowSizeInPixels = TWILIGHT_GetWindowSizeInPixels;
    device->DestroyWindow = TWILIGHT_DestroyWindow;

    device->GL_LoadLibrary = TWILIGHT_GL_LoadLibrary;
    device->GL_GetProcAddress = TWILIGHT_GL_GetProcAddress;
    device->GL_UnloadLibrary = TWILIGHT_GL_UnloadLibrary;
    device->GL_CreateContext = TWILIGHT_GL_CreateContext;
    device->GL_MakeCurrent = TWILIGHT_GL_MakeCurrent;
    device->GL_GetDrawableSize = TWILIGHT_GL_GetDrawableSize;
    device->GL_SetSwapInterval = TWILIGHT_GL_SetSwapInterval;
    device->GL_GetSwapInterval = TWILIGHT_GL_GetSwapInterval;
    device->GL_SwapWindow = TWILIGHT_GL_SwapWindow;
    device->GL_DeleteContext = TWILIGHT_GL_DeleteContext;
    device->GL_DefaultProfileConfig = TWILIGHT_GL_DefaultProfileConfig;

    device->free = TWILIGHT_DeleteDevice;
    return device;
}

VideoBootStrap TWILIGHT_bootstrap = {
    "twilight", "Twilight (a web page's canvas, OpenGL over WebGPU)",
    TWILIGHT_CreateDevice,
    NULL
};

#endif /* SDL_VIDEO_DRIVER_TWILIGHT */
