/*
 * in_web.c -- keyboard, mouse and window events from the page, in place of in_sdl.c / in_sdl2.c / in_sdl3.c.
 *
 * The page (quake.ts) turns DOM events into web_event_t records (web.h): keys as SDL scancodes (USB HID usages, from
 * KeyboardEvent.code), mapped to Quake keys by in_sdl.h as upstream does, so bindings follow key positions; typed characters for the console,
 * buttons, wheel notches, relative mouse motion while the pointer is locked, and canvas resizes. Mouse look is
 * in_sdl.c's IN_MouseMove; there are no gamepads.
 *
 * Copyright (C) 1996-2001 Id Software, Inc.
 * Copyright (C) 2002-2005 John Fitzgibbons and others
 * Copyright (C) 2007-2008 Kristian Duske
 * Copyright (C) 2010-2014 QuakeSpasm developers
 * Copyright (C) 2026 the Spark Linux website contributors.
 * GPL-2.0-or-later, as vkQuake.
 */
#include "quakedef.h"
#include "in_sdl.h"
#include "web.h"

static qboolean no_mouse = false;
static qboolean ignore_mouse = false;
static float	total_dx, total_dy;
static float	mouse_x, mouse_y;

extern cvar_t cl_maxpitch;
extern cvar_t cl_minpitch;
extern cvar_t scr_fov;

void IN_BeginIgnoringMouseEvents (void)
{
	ignore_mouse = true;
}

void IN_EndIgnoringMouseEvents (void)
{
	ignore_mouse = false;
}

void IN_Activate (void)
{
	if (no_mouse)
		return;
	web_relative_mouse (1);
	IN_EndIgnoringMouseEvents ();
	total_dx = 0;
	total_dy = 0;
}

void IN_Deactivate (qboolean free_cursor)
{
	if (no_mouse)
		return;
	if (free_cursor)
		web_relative_mouse (0);
	IN_BeginIgnoringMouseEvents ();
}

void IN_DeactivateForConsole (void)
{
	IN_Deactivate (true);
}

void IN_DeactivateForMenu (void)
{
	IN_Deactivate (true);
}

void IN_ScaleMouseCoords (float x, float y, int *outx, int *outy)
{
	int w = 0, h = 0;
	web_canvas_size (&w, &h);
	if (w > 0 && h > 0)
	{
		x = x * vid.width / w;
		y = y * vid.height / h;
	}
	*outx = (int)x;
	*outy = (int)y;
}

void IN_GetMousePos (int *outx, int *outy)
{
	IN_ScaleMouseCoords (mouse_x, mouse_y, outx, outy);
}

void IN_HideCursor (void)
{
	if (!no_mouse)
		web_relative_mouse (1);
}

void IN_Init (void)
{
	if (safemode || COM_CheckParm ("-nomouse"))
	{
		no_mouse = true;
		IN_BeginIgnoringMouseEvents ();
	}
	IN_Activate ();
}

void IN_Shutdown (void)
{
	IN_Deactivate (true);
}

void IN_MouseMotion (float dx, float dy)
{
	if (cls.state != ca_connected || cls.signon != SIGNONS || key_dest != key_game || CL_AngleLocked ())
	{
		total_dx = 0;
		total_dy = 0;
		return;
	}
	total_dx += dx;
	total_dy += dy;
}

/* in_sdl.c's IN_MouseMove. */
static void IN_MouseMove (usercmd_t *cmd)
{
	float dmx, dmy;
	float sens;

	sens = tan (DEG2RAD (r_refdef.basefov) * 0.5f) / tan (DEG2RAD (scr_fov.value) * 0.5f);
	sens *= sensitivity.value;

	dmx = total_dx * sens;
	dmy = total_dy * sens;

	total_dx = 0;
	total_dy = 0;

	if (cl.paused || key_dest != key_game)
		return;

	if ((in_strafe.state & 1) || (lookstrafe.value && (in_mlook.state & 1)))
		cmd->sidemove_accumulator += m_side.value * dmx;
	else
		cl.viewangles[YAW] -= m_yaw.value * dmx;

	if (in_mlook.state & 1)
	{
		if (dmx || dmy)
			V_StopPitchDrift ();
	}

	if ((in_mlook.state & 1) && !(in_strafe.state & 1))
	{
		cl.viewangles[PITCH] += m_pitch.value * dmy;
		if (cl.viewangles[PITCH] > cl_maxpitch.value)
			cl.viewangles[PITCH] = cl_maxpitch.value;
		if (cl.viewangles[PITCH] < cl_minpitch.value)
			cl.viewangles[PITCH] = cl_minpitch.value;
	}
	else
	{
		if ((in_strafe.state & 1) && noclip_anglehack)
			cmd->upmove_accumulator -= m_forward.value * dmy;
		else
			cmd->forwardmove_accumulator -= m_forward.value * dmy;
	}
}

void IN_Move (usercmd_t *cmd)
{
	cmd->forwardmove = 0;
	cmd->sidemove = 0;
	cmd->upmove = 0;
	IN_MouseMove (cmd);
}

void IN_ClearStates (void) {}
void IN_Commands (void) {}
void IN_UpdateInputMode (void) {}

void IN_SendKeyEvents (void)
{
	web_event_t ev;
	while (web_poll_event (&ev))
	{
		switch (ev.type)
		{
		case WEB_EV_KEY:
			Key_EventWithKeycode (IN_SDL_ScancodeToQuakeKey ((SDL_Scancode)ev.a), ev.b != 0, ev.c);
			break;
		case WEB_EV_CHAR:
			if (ev.a > 0 && ev.a < 128 && Key_TextEntry ()) // SDL sends text only while text input is on
				Char_Event (ev.a);
			break;
		case WEB_EV_BUTTON:
			if (ev.a < 1 || ev.a > (int)countof (buttonremap))
				break;
			mouse_x = ev.x;
			mouse_y = ev.y;
			if (key_dest == key_console)
			{
				int x, y;
				IN_ScaleMouseCoords (ev.x, ev.y, &x, &y);
				Con_Mousemove (x, y);
			}
			Key_Event (buttonremap[ev.a - 1], ev.b != 0);
			break;
		case WEB_EV_WHEEL:
			Key_Event (ev.a > 0 ? K_MWHEELUP : K_MWHEELDOWN, true);
			Key_Event (ev.a > 0 ? K_MWHEELUP : K_MWHEELDOWN, false);
			break;
		case WEB_EV_MOTION:
			if (ev.a) // relative (pointer locked)
			{
				if (!ignore_mouse)
					IN_MouseMotion (ev.x, ev.y);
			}
			else
			{
				mouse_x = ev.x;
				mouse_y = ev.y;
				if (key_dest == key_console || key_dest == key_menu)
				{
					int x, y;
					IN_ScaleMouseCoords (ev.x, ev.y, &x, &y);
					Con_Mousemove (x, y);
				}
			}
			break;
		case WEB_EV_RESIZE:
			// as SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED in in_sdl3.c
			vid.width = ev.a;
			vid.height = ev.b;
			vid.restart_next_frame = true;
			Cvar_FindVar ("scr_conscale")->callback (NULL);
			break;
		case WEB_EV_FOCUS:
			if (ev.a)
			{
				S_UnblockSound ();
				VID_FocusGained ();
			}
			else
			{
				S_BlockSound ();
				VID_FocusLost ();
			}
			break;
		}
	}
}

// -- gamepads: none --------------------------------------------------------------------------------------------------

void IN_StartupJoystick (void) {}
void IN_ShutdownJoystick (void) {}
void IN_SetGamepadInputActive (qboolean active) {}
qboolean IN_HasRumble (void)
{
	return false;
}
void IN_Rumble (uint16_t low_frequency, uint16_t high_frequency, uint32_t duration_ms) {}
void IN_SetGyroAvailable (qboolean available) {}
void IN_GyroSample (const float sample[3]) {}
qboolean IN_HasGyro (void)
{
	return false;
}
