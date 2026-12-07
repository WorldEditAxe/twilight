/*
 * web_events.cpp -- input for the browser build (replaces sys/sdl/sdl_events.cpp).
 *
 * The page queues the canvas's keyboard, mouse and focus events (input.ts) and the engine drains them each frame with
 * web_poll_event. Keys arrive as USB HID usages (the values of SDL_Scancode) and are mapped with upstream's
 * sys/sdl/sdl2_scancode_mappings.h, so the bindings are those of the SDL build. The event flow is sdl_events.cpp's:
 * Sys_GetEvent returns one sysEvent_t at a time, and the key and mouse polls that idUsercmdGen reads are filled on the
 * way. No gamepads, no clipboard.
 *
 * Copyright (C) 2026 the Spark Linux website contributors. GPL-3.0-or-later, as RBDOOM-3-BFG.
 */
#include "precompiled.h"
#include "renderer/RenderCommon.h"
#include "imgui/ImGui_Hooks.h"
#include "tools/edit_public.h"
#include "sys/sdl/sdl_local.h"
#include "web.h"

#define SDL_NUM_SCANCODES 512
#include "sys/sdl/sdl2_scancode_mappings.h"

enum
{
	SCANCODE_GRAVE = 53,
};

static const char* kbdNames[] = { "english", NULL };
idCVar in_keyboard( "in_keyboard", "english", CVAR_SYSTEM | CVAR_ARCHIVE | CVAR_NOCHEAT, "keyboard layout (the page reports characters itself)", kbdNames, idCmdSystem::ArgCompletion_String<kbdNames> );

struct kbd_poll_t
{
	int key;
	bool state;
	kbd_poll_t() : key( 0 ), state( false ) {}
	kbd_poll_t( int k, bool s ) : key( k ), state( s ) {}
};

struct mouse_poll_t
{
	int action;
	int value;
	mouse_poll_t() : action( 0 ), value( 0 ) {}
	mouse_poll_t( int a, int v ) : action( a ), value( v ) {}
};

static idList<kbd_poll_t> kbd_polls;
static idList<mouse_poll_t> mouse_polls;

// console commands queued by the engine itself (PushConsoleEvent) or the page (web_next_command)
static idList<char*> consoleEvents;

static void PushConsoleEvent( const char* s )
{
	consoleEvents.Append( Mem_CopyString( s ) );
}

void Sys_InitInput()
{
	kbd_polls.SetGranularity( 64 );
	mouse_polls.SetGranularity( 64 );
	in_keyboard.SetModified();
}

void Sys_ShutdownInput()
{
	kbd_polls.Clear();
	mouse_polls.Clear();
}

void Sys_InitScanTable()
{
}

unsigned char Sys_GetConsoleKey( bool shifted )
{
	return shifted ? '~' : '`';
}

unsigned char Sys_MapCharForKey( int key )
{
	return key & 0xff;
}

void Sys_GrabMouseCursor( bool grabIt )
{
	VKimp_GrabInput( grabIt ? ( GRAB_ENABLE | GRAB_SETSTATE ) : GRAB_SETSTATE );
}

/*
================
Sys_GetEvent
================
*/
sysEvent_t Sys_GetEvent()
{
	sysEvent_t res = { };
	static const sysEvent_t no_more_events = { SE_NONE, 0, 0, 0, NULL };

	// sdl_events.cpp's two tricks: a wheel step is a key press followed by its release, and the console key also sends
	// a backspace so that the console's input line starts empty
	static int mwheelRel = 0;
	if( mwheelRel )
	{
		res.evType = SE_KEY;
		res.evValue = mwheelRel;
		res.evValue2 = 0;
		mwheelRel = 0;
		return res;
	}
	static int uniChar = 0;
	if( uniChar )
	{
		res.evType = SE_CHAR;
		res.evValue = uniChar;
		uniChar = 0;
		return res;
	}
	if( consoleEvents.Num() )
	{
		char* s = consoleEvents[0];
		consoleEvents.RemoveIndex( 0 );
		res.evType = SE_CONSOLE;
		res.evPtrLength = strlen( s ) + 1;
		res.evPtr = s; // freed by the event loop
		return res;
	}

	web_event_t ev;
	while( web_poll_event( &ev ) )
	{
		switch( ev.type )
		{
			case WEB_EV_FOCUS:
				// as SDL_WINDOWEVENT_FOCUS_GAINED / _LOST: losing the page's focus pauses the game and frees the mouse
				cvarSystem->SetCVarBool( "com_pause", !ev.a );
				cvarSystem->SetCVarBool( "com_activeApp", ev.a != 0 );
				continue;

			case WEB_EV_RESIZE:
				glConfig.nativeScreenWidth = ev.a;
				glConfig.nativeScreenHeight = ev.b;
				ImGuiHook::NotifyDisplaySizeChanged( glConfig.nativeScreenWidth, glConfig.nativeScreenHeight );
				continue;

			case WEB_EV_KEY:
			{
				int key;
				if( ev.a == SCANCODE_GRAVE )
				{
					key = K_GRAVE;
					uniChar = K_BACKSPACE;
				}
				else
				{
					key = ( ev.a > 0 && ev.a < SDL_NUM_SCANCODES ) ? scanCodeToKeyNum[ev.a] : 0;
					if( key == 0 )
					{
						continue;
					}
				}
				res.evType = SE_KEY;
				res.evValue = key;
				res.evValue2 = ev.b ? 1 : 0;
				kbd_polls.Append( kbd_poll_t( key, ev.b != 0 ) );
				if( key == K_BACKSPACE && ev.b )
				{
					uniChar = key;
				}
				return res;
			}

			case WEB_EV_CHAR:
				res.evType = SE_CHAR;
				res.evValue = ev.a;
				return res;

			case WEB_EV_MOTION:
				if( ev.a == 0 || ( game && ( game->Shell_IsActive() || ImGuiTools::ReleaseMouseForTools() ) ) )
				{
					// menus: the cursor's position (when the pointer is locked, the page keeps a virtual cursor)
					res.evType = SE_MOUSE_ABSOLUTE;
					res.evValue = ( int )ev.x;
					res.evValue2 = ( int )ev.y;
					if( ev.a == 0 )
					{
						return res;
					}
				}
				else
				{
					res.evType = SE_MOUSE;
					res.evValue = ( int )ev.x;
					res.evValue2 = ( int )ev.y;
				}
				mouse_polls.Append( mouse_poll_t( M_DELTAX, ( int )ev.x ) );
				mouse_polls.Append( mouse_poll_t( M_DELTAY, ( int )ev.y ) );
				return res;

			case WEB_EV_WHEEL:
				res.evType = SE_KEY;
				res.evValue = ev.a > 0 ? K_MWHEELUP : K_MWHEELDOWN;
				res.evValue2 = 1;
				mouse_polls.Append( mouse_poll_t( M_DELTAZ, ev.a ) );
				mwheelRel = res.evValue;
				return res;

			case WEB_EV_BUTTON:
			{
				// 1 left, 2 middle, 3 right, 4 and 5 the side buttons
				static const int keys[] = { 0, K_MOUSE1, K_MOUSE3, K_MOUSE2, K_MOUSE4, K_MOUSE5 };
				static const int actions[] = { 0, M_ACTION1, M_ACTION3, M_ACTION2, M_ACTION4, M_ACTION5 };
				if( ev.a < 1 || ev.a > 5 )
				{
					continue;
				}
				res.evType = SE_KEY;
				res.evValue = keys[ev.a];
				res.evValue2 = ev.b ? 1 : 0;
				mouse_polls.Append( mouse_poll_t( actions[ev.a], ev.b ? 1 : 0 ) );
				return res;
			}

			default:
				continue;
		}
	}

	return no_more_events;
}

void Sys_ClearEvents()
{
	web_event_t ev;
	while( web_poll_event( &ev ) )
	{
	}
	kbd_polls.SetNum( 0 );
	mouse_polls.SetNum( 0 );
}

// The page's queued console commands (graphics settings, buttons) enter as console events.
void Sys_GenerateEvents()
{
	char buf[1024];
	while( web_next_command( buf, sizeof( buf ) ) )
	{
		PushConsoleEvent( buf );
	}
}

int Sys_PollKeyboardInputEvents()
{
	return kbd_polls.Num();
}

int Sys_ReturnKeyboardInputEvent( const int n, int& key, bool& state )
{
	if( n >= kbd_polls.Num() )
	{
		return 0;
	}
	key = kbd_polls[n].key;
	state = kbd_polls[n].state;
	return 1;
}

void Sys_EndKeyboardInputEvents()
{
	kbd_polls.SetNum( 0 );
}

int Sys_PollMouseInputEvents( int mouseEvents[MAX_MOUSE_EVENTS][2] )
{
	int numEvents = Min( mouse_polls.Num(), ( int )MAX_MOUSE_EVENTS );
	for( int i = 0; i < numEvents; i++ )
	{
		mouseEvents[i][0] = mouse_polls[i].action;
		mouseEvents[i][1] = mouse_polls[i].value;
	}
	mouse_polls.SetNum( 0 );
	return numEvents;
}

const char* Sys_GetKeyName( keyNum_t keynum )
{
	return NULL; // the engine's own names
}

char* Sys_GetClipboardData()
{
	return NULL;
}

void Sys_SetClipboardData( const char* string )
{
}

void Sys_SetRumble( int device, int low, int hi )
{
}

int Sys_PollJoystickInputEvents( int deviceNum )
{
	return 0;
}

int Sys_ReturnJoystickInputEvent( const int n, int& action, int& value )
{
	return 0;
}

void Sys_EndJoystickInputEvents()
{
}
