/*
 * SDL3/SDL.h for the web build of vkQuake: not SDL, but the part of SDL3's API that vkQuake's engine files call
 * (threads, locks, window, display, cursor, I/O, message boxes), declared here and implemented by sdl_web.c on the
 * browser page (one thread, a canvas as the window). The platform files that need the rest of SDL (input, sound,
 * the main loop) are replaced by in_web.c, snd_web.c and main_web.c.
 *
 * Copyright (C) 2026 the Spark Linux website contributors. GPL-2.0-or-later, as vkQuake.
 */
#ifndef SDL_WEB_SHIM_H
#define SDL_WEB_SHIM_H

#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>

#include "SDL_scancode.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SDLCALL
#define SDL_PRIu32 PRIu32
#define SDL_PRIu64 PRIu64
#define SDL_PRIs32 PRId32
#define SDL_PRIs64 PRId64

typedef uint8_t	 Uint8;
typedef int8_t	 Sint8;
typedef uint16_t Uint16;
typedef int16_t	 Sint16;
typedef uint32_t Uint32;
typedef int32_t	 Sint32;
typedef uint64_t Uint64;
typedef int64_t	 Sint64;

#define SDL_VERSIONNUM(major, minor, patch) ((major) * 1000000 + (minor) * 1000 + (patch))
#define SDL_VERSIONNUM_MAJOR(v)				((v) / 1000000)
#define SDL_VERSIONNUM_MINOR(v)				(((v) / 1000) % 1000)
#define SDL_VERSIONNUM_MICRO(v)				((v) % 1000)
int SDL_GetVersion (void);

#define SDL_INIT_AUDIO	  0x00000010u
#define SDL_INIT_VIDEO	  0x00000020u
#define SDL_INIT_GAMEPAD  0x00002000u
#define SDL_INIT_JOYSTICK 0x00000200u
#define SDL_INIT_EVENTS	  0x00004000u
typedef Uint32 SDL_InitFlags;
bool		SDL_Init (SDL_InitFlags flags);
bool		SDL_InitSubSystem (SDL_InitFlags flags);
void		SDL_QuitSubSystem (SDL_InitFlags flags);
void		SDL_Quit (void);
const char *SDL_GetError (void);

// -- memory -------------------------------------------------------------------------------------------------------
#define SDL_malloc	malloc
#define SDL_calloc	calloc
#define SDL_realloc realloc
#define SDL_free	free
#define SDL_putenv	putenv
#define SDL_strdup	strdup

// -- time -----------------------------------------------------------------------------------------------------------
Uint64 SDL_GetTicks (void);
Uint64 SDL_GetTicksNS (void);
Uint64 SDL_GetPerformanceCounter (void);
Uint64 SDL_GetPerformanceFrequency (void);
void   SDL_Delay (Uint32 ms);

// -- threads and locks: one thread on the page, so locks are free and a thread runs to its end when created -----------
typedef struct SDL_Mutex	 SDL_Mutex;
typedef struct SDL_Condition SDL_Condition;
typedef struct SDL_Semaphore SDL_Semaphore;
typedef struct SDL_Thread	 SDL_Thread;
typedef int (SDLCALL *SDL_ThreadFunction) (void *data);
typedef struct SDL_AtomicInt
{
	int value;
} SDL_AtomicInt;

SDL_Mutex	  *SDL_CreateMutex (void);
void		   SDL_DestroyMutex (SDL_Mutex *m);
void		   SDL_LockMutex (SDL_Mutex *m);
void		   SDL_UnlockMutex (SDL_Mutex *m);
SDL_Condition *SDL_CreateCondition (void);
void		   SDL_DestroyCondition (SDL_Condition *c);
void		   SDL_SignalCondition (SDL_Condition *c);
void		   SDL_BroadcastCondition (SDL_Condition *c);
void		   SDL_WaitCondition (SDL_Condition *c, SDL_Mutex *m);
bool		   SDL_WaitConditionTimeout (SDL_Condition *c, SDL_Mutex *m, Sint32 ms);
SDL_Semaphore *SDL_CreateSemaphore (Uint32 initial);
void		   SDL_DestroySemaphore (SDL_Semaphore *s);
void		   SDL_SignalSemaphore (SDL_Semaphore *s);
void		   SDL_WaitSemaphore (SDL_Semaphore *s);
bool		   SDL_TryWaitSemaphore (SDL_Semaphore *s);
SDL_Thread	  *SDL_CreateThread (SDL_ThreadFunction fn, const char *name, void *data);
void		   SDL_DetachThread (SDL_Thread *t);
void		   SDL_WaitThread (SDL_Thread *t, int *status);
int			   SDL_GetNumLogicalCPUCores (void);
static inline int  SDL_GetAtomicInt (SDL_AtomicInt *a) { return a->value; }
static inline void SDL_SetAtomicInt (SDL_AtomicInt *a, int v) { a->value = v; }
static inline bool SDL_HasSSE (void) { return false; }
static inline bool SDL_HasSSE2 (void) { return false; }

// -- the window: the page's canvas ------------------------------------------------------------------------------------
typedef struct SDL_Window SDL_Window;
typedef Uint32			  SDL_DisplayID;
typedef Uint32			  SDL_WindowID;
typedef Uint64			  SDL_WindowFlags;
typedef Uint32			  SDL_PixelFormat;
typedef Uint32			  SDL_PropertiesID;

#define SDL_WINDOW_FULLSCREEN		  0x0000000000000001ull
#define SDL_WINDOW_VULKAN			  0x0000000010000000ull
#define SDL_WINDOW_HIDDEN			  0x0000000000000008ull
#define SDL_WINDOW_BORDERLESS		  0x0000000000000010ull
#define SDL_WINDOW_RESIZABLE		  0x0000000000000020ull
#define SDL_WINDOW_MINIMIZED		  0x0000000000000040ull
#define SDL_WINDOW_INPUT_FOCUS		  0x0000000000000200ull
#define SDL_WINDOW_MOUSE_FOCUS		  0x0000000000000400ull
#define SDL_WINDOW_HIGH_PIXEL_DENSITY 0x0000000000002000ull
#define SDL_WINDOW_SHOWN			  0 /* SDL2 name; SDL3 windows are shown unless hidden */
#define SDL_WINDOWPOS_UNDEFINED		  0x1FFF0000u
#define SDL_WINDOWPOS_CENTERED		  0x2FFF0000u
#define SDL_WINDOWPOS_CENTERED_DISPLAY(X) (SDL_WINDOWPOS_CENTERED | (X))

#define SDL_BITSPERPIXEL(format) 32
#define SDL_PIXELFORMAT_XRGB8888 0x16161804u

typedef struct SDL_DisplayMode
{
	SDL_DisplayID	displayID;
	SDL_PixelFormat format;
	int				w;
	int				h;
	float			pixel_density;
	float			refresh_rate;
	int				refresh_rate_numerator;
	int				refresh_rate_denominator;
	void		   *internal;
} SDL_DisplayMode;

SDL_Window			   *SDL_CreateWindow (const char *title, int w, int h, SDL_WindowFlags flags);
void					SDL_DestroyWindow (SDL_Window *window);
bool					SDL_GetWindowSize (SDL_Window *window, int *w, int *h);
bool					SDL_GetWindowSizeInPixels (SDL_Window *window, int *w, int *h);
bool					SDL_SetWindowSize (SDL_Window *window, int w, int h);
bool					SDL_SetWindowPosition (SDL_Window *window, int x, int y);
bool					SDL_SetWindowFullscreen (SDL_Window *window, bool fullscreen);
bool					SDL_SetWindowFullscreenMode (SDL_Window *window, const SDL_DisplayMode *mode);
const SDL_DisplayMode  *SDL_GetWindowFullscreenMode (SDL_Window *window);
bool					SDL_SetWindowBordered (SDL_Window *window, bool bordered);
bool					SDL_ShowWindow (SDL_Window *window);
bool					SDL_RaiseWindow (SDL_Window *window);
bool					SDL_SyncWindow (SDL_Window *window);
SDL_WindowFlags			SDL_GetWindowFlags (SDL_Window *window);
SDL_PixelFormat			SDL_GetWindowPixelFormat (SDL_Window *window);
SDL_PropertiesID		SDL_GetWindowProperties (SDL_Window *window);
void				   *SDL_GetPointerProperty (SDL_PropertiesID props, const char *name, void *default_value);
#define SDL_PROP_WINDOW_WIN32_HWND_POINTER "SDL.window.win32.hwnd"
SDL_DisplayID			SDL_GetPrimaryDisplay (void);
SDL_DisplayID			SDL_GetDisplayForWindow (SDL_Window *window);
const SDL_DisplayMode  *SDL_GetDesktopDisplayMode (SDL_DisplayID display);
const SDL_DisplayMode  *SDL_GetCurrentDisplayMode (SDL_DisplayID display);
SDL_DisplayMode		  **SDL_GetFullscreenDisplayModes (SDL_DisplayID display, int *count);
const char			   *SDL_GetCurrentVideoDriver (void);
bool					SDL_SetClipboardText (const char *text);
bool					SDL_StartTextInput (SDL_Window *window);
bool					SDL_StopTextInput (SDL_Window *window);

typedef struct SDL_Cursor SDL_Cursor;
typedef enum SDL_SystemCursor
{
	SDL_SYSTEM_CURSOR_DEFAULT,
	SDL_SYSTEM_CURSOR_TEXT,
	SDL_SYSTEM_CURSOR_POINTER = 11,
} SDL_SystemCursor;
SDL_Cursor *SDL_CreateSystemCursor (SDL_SystemCursor id);
void		SDL_DestroyCursor (SDL_Cursor *cursor);
bool		SDL_SetCursor (SDL_Cursor *cursor);

// -- files ------------------------------------------------------------------------------------------------------------
typedef struct SDL_IOStream SDL_IOStream;
typedef enum SDL_IOWhence
{
	SDL_IO_SEEK_SET,
	SDL_IO_SEEK_CUR,
	SDL_IO_SEEK_END
} SDL_IOWhence;
SDL_IOStream *SDL_IOFromFile (const char *file, const char *mode);
bool		  SDL_CloseIO (SDL_IOStream *context);
Sint64		  SDL_GetIOSize (SDL_IOStream *context);
Sint64		  SDL_SeekIO (SDL_IOStream *context, Sint64 offset, SDL_IOWhence whence);
size_t		  SDL_ReadIO (SDL_IOStream *context, void *ptr, size_t size);
char		 *SDL_GetPrefPath (const char *org, const char *app);
bool		  SDL_OpenURL (const char *url);

typedef struct SDL_Locale
{
	const char *language;
	const char *country;
} SDL_Locale;
SDL_Locale **SDL_GetPreferredLocales (int *count);

// -- file dialogs: none (the callback hears that no dialog can be shown) -----------------------------------------------
typedef enum SDL_FileDialogType
{
	SDL_FILEDIALOG_OPENFILE,
	SDL_FILEDIALOG_SAVEFILE,
	SDL_FILEDIALOG_OPENFOLDER
} SDL_FileDialogType;
typedef void (SDLCALL *SDL_DialogFileCallback) (void *userdata, const char *const *filelist, int filter);
#define SDL_PROP_FILE_DIALOG_TITLE_STRING	 "SDL.filedialog.title"
#define SDL_PROP_FILE_DIALOG_LOCATION_STRING "SDL.filedialog.location"
SDL_PropertiesID SDL_CreateProperties (void);
void			 SDL_DestroyProperties (SDL_PropertiesID props);
bool			 SDL_SetStringProperty (SDL_PropertiesID props, const char *name, const char *value);
void			 SDL_ShowFileDialogWithProperties (SDL_FileDialogType type, SDL_DialogFileCallback callback, void *userdata, SDL_PropertiesID props);
void			 SDL_PumpEvents (void);

// -- shared objects (Steam): none ------------------------------------------------------------------------------------
typedef struct SDL_SharedObject SDL_SharedObject;
typedef void (*SDL_FunctionPointer) (void);
SDL_SharedObject   *SDL_LoadObject (const char *sofile);
SDL_FunctionPointer SDL_LoadFunction (SDL_SharedObject *handle, const char *name);
void				SDL_UnloadObject (SDL_SharedObject *handle);

// -- message boxes: written to the console -----------------------------------------------------------------------------
typedef Uint32 SDL_MessageBoxFlags;
#define SDL_MESSAGEBOX_ERROR				  0x00000010u
#define SDL_MESSAGEBOX_WARNING				  0x00000020u
#define SDL_MESSAGEBOX_INFORMATION			  0x00000040u
#define SDL_MESSAGEBOX_BUTTONS_LEFT_TO_RIGHT  0x00000080u
#define SDL_MESSAGEBOX_BUTTON_RETURNKEY_DEFAULT 0x00000001u
#define SDL_MESSAGEBOX_BUTTON_ESCAPEKEY_DEFAULT 0x00000002u
typedef struct SDL_MessageBoxButtonData
{
	Uint32		flags;
	int			buttonID;
	const char *text;
} SDL_MessageBoxButtonData;
typedef struct SDL_MessageBoxData
{
	SDL_MessageBoxFlags				flags;
	SDL_Window					   *window;
	const char					   *title;
	const char					   *message;
	int								numbuttons;
	const SDL_MessageBoxButtonData *buttons;
	const void					   *colorScheme;
} SDL_MessageBoxData;
bool SDL_ShowMessageBox (const SDL_MessageBoxData *messageboxdata, int *buttonid);
bool SDL_ShowSimpleMessageBox (SDL_MessageBoxFlags flags, const char *title, const char *message, SDL_Window *window);

#ifdef __cplusplus
}
#endif

#endif
