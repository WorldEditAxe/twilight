/*
 * sdl_web.c -- the SDL3 subset vkQuake's engine files call (include/SDL3/SDL.h), on a browser page.
 *
 * The page has one thread: a lock is never contended, a condition that is waited on can only be one that is already
 * true (vkQuake re-checks its predicate around every wait), and a thread runs to its end when it is created (vkQuake
 * starts two: the map-description parser, which simply finishes, and the background saver, which the web build does
 * not start: patches/0002). The window is the canvas; its Vulkan surface is a VK_TWILIGHT_canvas_surface.
 *
 * Copyright (C) 2026 the Spark Linux website contributors. GPL-2.0-or-later, as vkQuake.
 */
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#include <time.h>
#include <unistd.h>
#include "vk_twilight.h"
#include "web.h"

int SDL_GetVersion (void)
{
	return SDL_VERSIONNUM (3, 2, 0);
}
bool SDL_Init (SDL_InitFlags flags)
{
	return true;
}
bool SDL_InitSubSystem (SDL_InitFlags flags)
{
	return true;
}
void SDL_QuitSubSystem (SDL_InitFlags flags) {}
void SDL_Quit (void) {}
const char *SDL_GetError (void)
{
	return "not available on the web";
}

// -- time -----------------------------------------------------------------------------------------------------------

Uint64 SDL_GetTicksNS (void)
{
	struct timespec ts;
	clock_gettime (CLOCK_MONOTONIC, &ts);
	return (Uint64)ts.tv_sec * 1000000000ull + (Uint64)ts.tv_nsec;
}
Uint64 SDL_GetTicks (void)
{
	return SDL_GetTicksNS () / 1000000ull;
}
Uint64 SDL_GetPerformanceCounter (void)
{
	return SDL_GetTicksNS ();
}
Uint64 SDL_GetPerformanceFrequency (void)
{
	return 1000000000ull;
}
/* Nothing may sleep on the page; the frame loop yields to the browser instead (main_web.c). */
void SDL_Delay (Uint32 ms) {}

// -- threads and locks ------------------------------------------------------------------------------------------------

struct SDL_Mutex
{
	int locked;
};
struct SDL_Condition
{
	int unused;
};
struct SDL_Semaphore
{
	Uint32 count;
};
struct SDL_Thread
{
	int status;
};

static void SDL_WebFatal (const char *what)
{
	web_fatal (what);
	_Exit (1);
}

SDL_Mutex *SDL_CreateMutex (void)
{
	return calloc (1, sizeof (SDL_Mutex));
}
void SDL_DestroyMutex (SDL_Mutex *m)
{
	free (m);
}
void SDL_LockMutex (SDL_Mutex *m)
{
	if (m)
		m->locked++;
}
void SDL_UnlockMutex (SDL_Mutex *m)
{
	if (m)
		m->locked--;
}
SDL_Condition *SDL_CreateCondition (void)
{
	return calloc (1, sizeof (SDL_Condition));
}
void SDL_DestroyCondition (SDL_Condition *c)
{
	free (c);
}
void SDL_SignalCondition (SDL_Condition *c) {}
void SDL_BroadcastCondition (SDL_Condition *c) {}
/* Reached only when the predicate the caller loops on is false, which no other thread can change here. */
void SDL_WaitCondition (SDL_Condition *c, SDL_Mutex *m)
{
	SDL_WebFatal ("SDL_WaitCondition: waiting for another thread, but the web build has one thread");
}
bool SDL_WaitConditionTimeout (SDL_Condition *c, SDL_Mutex *m, Sint32 ms)
{
	if (ms < 0)
		SDL_WebFatal ("SDL_WaitConditionTimeout: waiting for another thread, but the web build has one thread");
	return false;
}
SDL_Semaphore *SDL_CreateSemaphore (Uint32 initial)
{
	SDL_Semaphore *s = calloc (1, sizeof (SDL_Semaphore));
	s->count = initial;
	return s;
}
void SDL_DestroySemaphore (SDL_Semaphore *s)
{
	free (s);
}
void SDL_SignalSemaphore (SDL_Semaphore *s)
{
	s->count++;
}
bool SDL_TryWaitSemaphore (SDL_Semaphore *s)
{
	if (!s->count)
		return false;
	s->count--;
	return true;
}
void SDL_WaitSemaphore (SDL_Semaphore *s)
{
	if (!SDL_TryWaitSemaphore (s))
		SDL_WebFatal ("SDL_WaitSemaphore: waiting for another thread, but the web build has one thread");
}
/* The thread's function runs now, to its end. */
SDL_Thread *SDL_CreateThread (SDL_ThreadFunction fn, const char *name, void *data)
{
	SDL_Thread *t = calloc (1, sizeof (SDL_Thread));
	t->status = fn (data);
	return t;
}
void SDL_DetachThread (SDL_Thread *t)
{
	free (t);
}
void SDL_WaitThread (SDL_Thread *t, int *status)
{
	if (!t)
		return;
	if (status)
		*status = t->status;
	free (t);
}
int SDL_GetNumLogicalCPUCores (void)
{
	return 1;
}

// -- the window -------------------------------------------------------------------------------------------------------

struct SDL_Window
{
	SDL_WindowFlags flags;
};
static SDL_Window	   the_window;
static SDL_DisplayMode display_mode;

static const SDL_DisplayMode *SDL_WebDisplayMode (void)
{
	int w = 0, h = 0;
	web_canvas_size (&w, &h);
	display_mode.displayID = 1;
	display_mode.format = SDL_PIXELFORMAT_XRGB8888;
	display_mode.w = w;
	display_mode.h = h;
	display_mode.pixel_density = 1.0f;
	display_mode.refresh_rate = 60.0f;
	display_mode.refresh_rate_numerator = 60;
	display_mode.refresh_rate_denominator = 1;
	return &display_mode;
}

SDL_Window *SDL_CreateWindow (const char *title, int w, int h, SDL_WindowFlags flags)
{
	the_window.flags = (flags & ~SDL_WINDOW_HIDDEN) | SDL_WINDOW_INPUT_FOCUS | SDL_WINDOW_MOUSE_FOCUS;
	return &the_window;
}
void SDL_DestroyWindow (SDL_Window *window) {}
/* The canvas's size is the page's to choose (it follows its frame on the page and the device pixel ratio): set-size
   requests are ignored and every size reported is the canvas's, in pixels, one point per pixel. */
bool SDL_GetWindowSize (SDL_Window *window, int *w, int *h)
{
	web_canvas_size (w, h);
	return true;
}
bool SDL_GetWindowSizeInPixels (SDL_Window *window, int *w, int *h)
{
	web_canvas_size (w, h);
	return true;
}
bool SDL_SetWindowSize (SDL_Window *window, int w, int h)
{
	return true;
}
bool SDL_SetWindowPosition (SDL_Window *window, int x, int y)
{
	return true;
}
/* Fullscreen is the page's button (the Fullscreen API needs a user gesture), never the engine's mode. */
bool SDL_SetWindowFullscreen (SDL_Window *window, bool fullscreen)
{
	return true;
}
bool SDL_SetWindowFullscreenMode (SDL_Window *window, const SDL_DisplayMode *mode)
{
	return true;
}
const SDL_DisplayMode *SDL_GetWindowFullscreenMode (SDL_Window *window)
{
	return NULL;
}
bool SDL_SetWindowBordered (SDL_Window *window, bool bordered)
{
	return true;
}
bool SDL_ShowWindow (SDL_Window *window)
{
	return true;
}
bool SDL_RaiseWindow (SDL_Window *window)
{
	return true;
}
bool SDL_SyncWindow (SDL_Window *window)
{
	return true;
}
SDL_WindowFlags SDL_GetWindowFlags (SDL_Window *window)
{
	return window ? window->flags : 0;
}
SDL_PixelFormat SDL_GetWindowPixelFormat (SDL_Window *window)
{
	return SDL_PIXELFORMAT_XRGB8888;
}
SDL_PropertiesID SDL_GetWindowProperties (SDL_Window *window)
{
	return 0;
}
void *SDL_GetPointerProperty (SDL_PropertiesID props, const char *name, void *default_value)
{
	return default_value;
}
SDL_DisplayID SDL_GetPrimaryDisplay (void)
{
	return 1;
}
SDL_DisplayID SDL_GetDisplayForWindow (SDL_Window *window)
{
	return 1;
}
const SDL_DisplayMode *SDL_GetDesktopDisplayMode (SDL_DisplayID display)
{
	return SDL_WebDisplayMode ();
}
const SDL_DisplayMode *SDL_GetCurrentDisplayMode (SDL_DisplayID display)
{
	return SDL_WebDisplayMode ();
}
/* One mode: the canvas. The array and its modes are one allocation, as in SDL (the caller frees the array). */
SDL_DisplayMode **SDL_GetFullscreenDisplayModes (SDL_DisplayID display, int *count)
{
	SDL_DisplayMode **list = calloc (1, 2 * sizeof (SDL_DisplayMode *) + sizeof (SDL_DisplayMode));
	SDL_DisplayMode	 *mode = (SDL_DisplayMode *)(list + 2);
	*mode = *SDL_WebDisplayMode ();
	list[0] = mode;
	if (count)
		*count = 1;
	return list;
}
const char *SDL_GetCurrentVideoDriver (void)
{
	return "canvas";
}
bool SDL_SetClipboardText (const char *text)
{
	return false;
}
bool SDL_StartTextInput (SDL_Window *window)
{
	return true;
}
bool SDL_StopTextInput (SDL_Window *window)
{
	return true;
}

struct SDL_Cursor
{
	int kind;
};
static SDL_Cursor cursors[3] = {{0}, {1}, {2}};
SDL_Cursor *SDL_CreateSystemCursor (SDL_SystemCursor id)
{
	return &cursors[id == SDL_SYSTEM_CURSOR_POINTER ? 1 : id == SDL_SYSTEM_CURSOR_TEXT ? 2 : 0];
}
void SDL_DestroyCursor (SDL_Cursor *cursor) {}
bool SDL_SetCursor (SDL_Cursor *cursor)
{
	web_set_cursor (cursor ? cursor->kind : 0);
	return true;
}

// -- Vulkan -----------------------------------------------------------------------------------------------------------

bool SDL_Vulkan_LoadLibrary (const char *path)
{
	return true;
}
const char *const *SDL_Vulkan_GetInstanceExtensions (Uint32 *count)
{
	static const char *const extensions[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_TWILIGHT_CANVAS_SURFACE_EXTENSION_NAME};
	*count = 2;
	return extensions;
}
bool SDL_Vulkan_CreateSurface (SDL_Window *window, VkInstance instance, const VkAllocationCallbacks *allocator, VkSurfaceKHR *surface)
{
	VkCanvasSurfaceCreateInfoTWILIGHT info = {VK_STRUCTURE_TYPE_CANVAS_SURFACE_CREATE_INFO_TWILIGHT, NULL, 0, 0};
	return vkCreateCanvasSurfaceTWILIGHT (instance, &info, allocator, surface) == VK_SUCCESS;
}
SDL_FunctionPointerVk SDL_Vulkan_GetVkGetInstanceProcAddr (void)
{
	return (SDL_FunctionPointerVk)vkGetInstanceProcAddr;
}

// -- files ------------------------------------------------------------------------------------------------------------

SDL_IOStream *SDL_IOFromFile (const char *file, const char *mode)
{
	return (SDL_IOStream *)fopen (file, mode);
}
bool SDL_CloseIO (SDL_IOStream *context)
{
	return fclose ((FILE *)context) == 0;
}
Sint64 SDL_GetIOSize (SDL_IOStream *context)
{
	FILE *f = (FILE *)context;
	long  at = ftell (f);
	fseek (f, 0, SEEK_END);
	long size = ftell (f);
	fseek (f, at, SEEK_SET);
	return size;
}
Sint64 SDL_SeekIO (SDL_IOStream *context, Sint64 offset, SDL_IOWhence whence)
{
	if (fseek ((FILE *)context, (long)offset, whence == SDL_IO_SEEK_SET ? SEEK_SET : whence == SDL_IO_SEEK_CUR ? SEEK_CUR : SEEK_END) != 0)
		return -1;
	return ftell ((FILE *)context);
}
size_t SDL_ReadIO (SDL_IOStream *context, void *ptr, size_t size)
{
	return fread (ptr, 1, size, (FILE *)context);
}
/* The user's files (config, saves, screenshots) live in /home/quake, which the page keeps in IndexedDB. */
char *SDL_GetPrefPath (const char *org, const char *app)
{
	return strdup ("/home/quake/");
}
bool SDL_OpenURL (const char *url)
{
	return false;
}
SDL_Locale **SDL_GetPreferredLocales (int *count)
{
	if (count)
		*count = 0;
	return NULL;
}

SDL_PropertiesID SDL_CreateProperties (void)
{
	return 1;
}
void SDL_DestroyProperties (SDL_PropertiesID props) {}
bool SDL_SetStringProperty (SDL_PropertiesID props, const char *name, const char *value)
{
	return true;
}
void SDL_ShowFileDialogWithProperties (SDL_FileDialogType type, SDL_DialogFileCallback callback, void *userdata, SDL_PropertiesID props)
{
	callback (userdata, NULL, -1);
}
void SDL_PumpEvents (void) {}

SDL_SharedObject *SDL_LoadObject (const char *sofile)
{
	return NULL;
}
SDL_FunctionPointer SDL_LoadFunction (SDL_SharedObject *handle, const char *name)
{
	return NULL;
}
void SDL_UnloadObject (SDL_SharedObject *handle) {}

bool SDL_ShowMessageBox (const SDL_MessageBoxData *data, int *buttonid)
{
	fprintf (stderr, "%s: %s\n", data->title ? data->title : "", data->message ? data->message : "");
	if (buttonid)
		*buttonid = data->numbuttons > 0 ? data->buttons[0].buttonID : -1;
	return true;
}
bool SDL_ShowSimpleMessageBox (SDL_MessageBoxFlags flags, const char *title, const char *message, SDL_Window *window)
{
	fprintf (stderr, "%s: %s\n", title ? title : "", message ? message : "");
	return true;
}
