/*
 * sys_web.c -- vkQuake's system layer on a browser page, in place of sys_sdl_unix.c (whose portable parts it keeps).
 *
 * Files are wasi-libc's, over the page's in-memory file system: /quake/id1/pak0.pak is the game data, and what the
 * engine writes (config.cfg, saves, screenshots) the page keeps in IndexedDB. No store installs, no stdin console,
 * no stack traces; a fatal error goes to the page (web_fatal) as well as to the console.
 *
 * Copyright (C) 1996-2001 Id Software, Inc.
 * Copyright (C) 2002-2005 John Fitzgibbons and others
 * Copyright (C) 2007-2008 Kristian Duske
 * Copyright (C) 2010-2014 QuakeSpasm developers
 * Copyright (C) 2026 the Spark Linux website contributors.
 * GPL-2.0-or-later, as vkQuake.
 */
#include "arch_def.h"
#include "quakedef.h"
#include "steam.h"
#include "web.h"

#include <sys/types.h>
#include <sys/stat.h>
#include <errno.h>
#include <unistd.h>
#include <fcntl.h>
#include <dirent.h>
#include <time.h>

qboolean isDedicated;

qboolean Sys_SameFile (FILE *a, FILE *b)
{
	struct stat ainfo, binfo;
	if (fstat (fileno (a), &ainfo) || fstat (fileno (b), &binfo))
		return false;
	return ainfo.st_dev == binfo.st_dev && ainfo.st_ino == binfo.st_ino;
}

int Sys_fseek (FILE *file, qfileofs_t ofs, int origin)
{
	return fseeko (file, (off_t)ofs, origin);
}

qfileofs_t Sys_ftell (FILE *file)
{
	return (qfileofs_t)ftello (file);
}

int Sys_FileType (const char *path)
{
	struct stat st;

	if (stat (path, &st) != 0)
		return FS_ENT_NONE;
	if (S_ISDIR (st.st_mode))
		return FS_ENT_DIRECTORY;
	if (S_ISREG (st.st_mode))
		return FS_ENT_FILE;

	return FS_ENT_NONE;
}

FILE *Sys_fopen (const char *path, const char *mode)
{
	if (strchr (mode, 'w'))
	{
		char dir[MAX_OSPATH];
		int	 i, rc;
		q_strlcpy (dir, path, sizeof (dir));
		for (i = 1; dir[i]; i++)
		{
			if (dir[i] != '/')
				continue;
			dir[i] = '\0';
			rc = mkdir (dir, 0777);
			if (rc != 0 && errno == EEXIST)
			{
				struct stat st;
				if (stat (dir, &st) == 0 && S_ISDIR (st.st_mode))
					rc = 0;
			}
			if (rc != 0)
				return NULL;
			dir[i] = '/';
		}
	}

	return fopen (path, mode);
}

int Sys_remove (const char *path)
{
	return remove (path);
}

int Sys_rename (const char *from, const char *to)
{
	return rename (from, to);
}

qboolean Sys_Explore (const char *path)
{
	return false;
}

// -- store installs: none on the web ------------------------------------------------------------------------------

qboolean Sys_GetSteamDir (char *path, size_t pathsize)
{
	return false;
}
qboolean Sys_GetSteamAPILibraryPath (char *path, size_t pathsize, const steamgame_t *game)
{
	return false;
}
qboolean Sys_GetNightdiveUserDir (char *path, size_t pathsize, const char *steamlibrary)
{
	return false;
}
qboolean Sys_GetGOGQuakeDir (char *path, size_t pathsize)
{
	return false;
}
qboolean Sys_GetGOGQuakeEnhancedDir (char *path, size_t pathsize)
{
	return false;
}
qboolean Sys_GetEGSManifestDir (char *path, size_t pathsize)
{
	return false;
}
const char *Sys_GetEGSLauncherData (void)
{
	return NULL;
}

// -- directory enumeration (from sys_sdl_unix.c, from Ironwail) -----------------------------------------------------

typedef struct unixfindfile_s
{
	findfile_t	   base;
	char		   dir[MAX_OSPATH];
	DIR			  *handle;
	struct dirent *data;
	char		   filter[8];
} unixfindfile_t;

static qboolean Sys_FindDataIsDirectory (const unixfindfile_t *find)
{
	struct stat st;
	char		filepath[MAX_OSPATH];

	switch (find->data->d_type)
	{
	case DT_DIR:
		return true;
	case DT_LNK:
	case DT_UNKNOWN:
		if ((size_t)q_snprintf (filepath, sizeof (filepath), "%s/%s", find->dir, find->data->d_name) >= sizeof (filepath))
			return false;
		return stat (filepath, &st) == 0 && S_ISDIR (st.st_mode);
	default:
		return false;
	}
}

static void Sys_FillFindData (unixfindfile_t *find)
{
	q_strlcpy (find->base.name, find->data->d_name, sizeof (find->base.name));
	find->base.attribs = 0;
	if (Sys_FindDataIsDirectory (find))
		find->base.attribs |= FA_DIRECTORY;
}

static struct dirent *readdir_filtered (DIR *handle, const char *ext)
{
	while (1)
	{
		struct dirent *data = readdir (handle);
		if (!data || ext[0] == '*' || !q_strcasecmp (ext, COM_FileGetExtension (data->d_name)))
			return data;
	}
	return NULL;
}

findfile_t *Sys_FindFirst (const char *dir, const char *ext)
{
	unixfindfile_t *ret;
	DIR			   *handle;
	struct dirent  *data;

	if (!ext)
		ext = "*";
	else if (*ext == '.')
		++ext;

	if (strlen (ext) >= countof (ret->filter))
		Sys_Error ("Sys_FindFirst: extension too long '%s'", ext);

	handle = opendir (dir);
	if (!handle)
		return NULL;

	data = readdir_filtered (handle, ext);
	if (!data)
	{
		closedir (handle);
		return NULL;
	}

	ret = (unixfindfile_t *)Mem_Alloc (sizeof (unixfindfile_t));
	if (!ret)
		Sys_Error ("Sys_FindFirst: out of memory");
	if (q_strlcpy (ret->dir, dir, sizeof (ret->dir)) >= sizeof (ret->dir))
		Sys_Error ("Sys_FindFirst: directory too long '%s'", dir);
	ret->handle = handle;
	ret->data = data;
	q_strlcpy (ret->filter, ext, sizeof (ret->filter));
	Sys_FillFindData (ret);

	return (findfile_t *)ret;
}

findfile_t *Sys_FindNext (findfile_t *find)
{
	unixfindfile_t *ufind = (unixfindfile_t *)find;
	ufind->data = readdir_filtered (ufind->handle, ufind->filter);
	if (!ufind->data)
	{
		Sys_FindClose (find);
		return NULL;
	}
	Sys_FillFindData (ufind);
	return find;
}

void Sys_FindClose (findfile_t *find)
{
	if (find)
	{
		unixfindfile_t *ufind = (unixfindfile_t *)find;
		closedir (ufind->handle);
		Mem_Free (ufind);
	}
}

// -- start, errors, time ----------------------------------------------------------------------------------------------

qboolean Sys_IsStartedFromMapEditor (void)
{
	return false;
}

void Sys_Init (void)
{
	Sys_FileInit ();
	host_parms->basedir = "/quake";
	host_parms->userdir = host_parms->basedir; /* code elsewhere relies on this ! */
}

void Sys_mkdir (const char *path)
{
	int rc = mkdir (path, 0777);
	if (rc != 0 && errno == EEXIST)
	{
		struct stat st;
		if (stat (path, &st) == 0 && S_ISDIR (st.st_mode))
			rc = 0;
	}
	if (rc != 0)
	{
		rc = errno;
		Sys_Error ("Unable to create directory %s: %s", path, strerror (rc));
	}
}

static const char errortxt1[] = "\nERROR-OUT BEGIN\n\n";
static const char errortxt2[] = "\nQUAKE ERROR: ";

void Sys_Error (const char *error, ...)
{
	static int in_error;
	va_list	   argptr;
	char	  *text;

	va_start (argptr, error);
	text = q_vstrcatf (NULL, error, argptr);
	va_end (argptr);

	fputs (errortxt2, stdout);
	printf ("%s\n\n", text);
	fflush (stdout);
	web_fatal (text);

	// An error while shutting down after an error: stop here.
	if (in_error++ == 0)
	{
		host_parms->errstate++;
		if (!Tasks_IsWorker ())
		{
			PR_SwitchQCVM (NULL);
			fputs (errortxt1, stdout);
			Host_Shutdown ();
		}
	}
	exit (1);
}

void Sys_Printf (const char *fmt, ...)
{
	va_list argptr;

	va_start (argptr, fmt);
	vprintf (fmt, argptr);
	va_end (argptr);
}

void Sys_Quit (void)
{
	Host_Shutdown ();
	exit (0);
}

double Sys_DoubleTime (void)
{
	struct timespec ts;
	clock_gettime (CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

const char *Sys_ConsoleInput (void)
{
	return NULL;
}

/* Never sleeps: the frame loop yields to the browser once per frame (main_web.c). */
void Sys_Sleep (unsigned long msecs) {}

void Sys_SendKeyEvents (void)
{
	IN_Commands ();
	IN_SendKeyEvents ();
}

bool Sys_PinCurrentThread (int core_index)
{
	return false;
}

const char *Sys_StackTrace (void)
{
	return q_strcatf (NULL, "(no stack trace on the web: see the browser's console)\n");
}

bool Sys_IsInDebugger (void)
{
	return false;
}

void Sys_DebugBreak (void) {}

// -- platform (pl_linux.c) ------------------------------------------------------------------------------------------

void PL_SetWindowIcon (void) {}
void PL_VID_Shutdown (void) {}
char *PL_GetClipboardData (void)
{
	return NULL;
}
void PL_ErrorDialog (const char *text) {}
