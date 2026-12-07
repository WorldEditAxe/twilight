/*
 * main_web.c -- vkQuake's main () on a browser page, in place of main_sdl.c.
 *
 * The same start-up as main_sdl.c, and the same endless loop of Host_Frame, but each pass ends in web_wait_frame (),
 * which the page imports as a JSPI suspending function: the C stack is put aside until the next animation frame and
 * the browser runs meanwhile (input, audio, presenting the frame Vulkan just queued). Nothing ever blocks the page.
 *
 * Copyright (C) 1996-2001 Id Software, Inc.
 * Copyright (C) 2002-2005 John Fitzgibbons and others
 * Copyright (C) 2010-2014 QuakeSpasm developers
 * Copyright (C) 2026 the Spark Linux website contributors.
 * GPL-2.0-or-later, as vkQuake.
 */
#include "quakedef.h"
#include "web.h"

static quakeparms_t parms;

int main (int argc, char *argv[])
{
	double time, oldtime, newtime;

	host_parms = &parms;
	parms.basedir = "/quake";
	parms.argc = argc;
	parms.argv = argv;
	parms.errstate = 0;

	COM_InitArgv (parms.argc, parms.argv);
	isDedicated = false;

	Sys_Init ();
	Sys_Printf ("Initializing %s (web: one thread, Vulkan through Twilight)\n", ENGINE_NAME_AND_VER);
#if defined(__clang_version__)
	Sys_Printf ("Built with Clang " __clang_version__ "\n");
#endif

	Sys_Printf ("Host_Init\n");
	Host_Init ();

	oldtime = Sys_DoubleTime ();
	while (1)
	{
		newtime = Sys_DoubleTime ();
		time = newtime - oldtime;
		char command[256];
		while (web_next_command (command, sizeof (command)))
		{
			Cbuf_AddText (command);
			Cbuf_AddText ("\n");
		}
		Host_Frame (time);
		oldtime = newtime;
		web_wait_frame ();
	}

	return 0;
}
