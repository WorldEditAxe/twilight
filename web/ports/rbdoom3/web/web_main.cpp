/*
 * web_main.cpp -- main() and the system services of the browser build (replaces sys/posix/posix_main.cpp,
 * platform_linux.cpp, posix_signal.cpp and sys/sdl/sdl_cpu.cpp).
 *
 * The program is a WASI command: wasi-libc gives it files (the page's file system: the game data under /doom3, what it
 * saves under /home/doom3, kept in IndexedDB) and the clock. main() is posix_main's loop with one change: every pass
 * ends in web_wait_frame(), a JSPI import that suspends the program until the page's next animation frame, so the
 * endless loop never blocks the page. Nothing here may block: Sys_Sleep returns at once.
 *
 * Copyright (C) 2026 the Spark Linux website contributors. GPL-3.0-or-later, as RBDOOM-3-BFG.
 */
#include "precompiled.h"
#include "sys/sys_local.h"

#include <sys/types.h>
#include <sys/stat.h>
#include <dirent.h>
#include <errno.h>
#include <fnmatch.h>
#include <time.h>
#include <unistd.h>

#include "web.h"

extern "C" void web_al_mix( void );

#define BASE_PATH "/doom3"
#define SAVE_PATH "/home/doom3"

static const char** cmdargv;
static int cmdargc;

// -- paths -------------------------------------------------------------------------------------------------------------

const char* Sys_DefaultBasePath()
{
	return BASE_PATH;
}

const char* Sys_DefaultSavePath()
{
	return SAVE_PATH;
}

const char* Sys_DefaultCDPath()
{
	return "";
}

const char* Sys_EXEPath()
{
	return BASE_PATH "/rbdoom3";
}

const char* Posix_Cwd()
{
	return BASE_PATH;
}

const char* Sys_GetCmdLine()
{
	static idStr cmdline;
	cmdline.Clear();
	for( int i = 1; i < cmdargc; i++ )
	{
		if( i > 1 )
		{
			cmdline += " ";
		}
		cmdline += cmdargv[i];
	}
	return cmdline.c_str();
}

// -- files -------------------------------------------------------------------------------------------------------------

void Sys_Mkdir( const char* path )
{
	mkdir( path, 0777 );
}

bool Sys_Rmdir( const char* path )
{
	return rmdir( path ) == 0;
}

bool Sys_IsFileWritable( const char* path )
{
	struct stat st;
	if( stat( path, &st ) == -1 )
	{
		return true;
	}
	return ( st.st_mode & S_IWUSR ) != 0;
}

sysFolder_t Sys_IsFolder( const char* path )
{
	struct stat st;
	if( stat( path, &st ) < 0 )
	{
		return FOLDER_ERROR;
	}
	return S_ISDIR( st.st_mode ) ? FOLDER_YES : FOLDER_NO;
}

// As posix_main.cpp: "/" lists the folders, anything else is a shell pattern after "*" (the savegame code passes
// whole file name patterns as the "extension").
int Sys_ListFiles( const char* directory, const char* extension, idStrList& list )
{
	list.Clear();
	bool dironly = extension[0] == '/' && extension[1] == 0;
	idStr pattern( "*" );
	if( !dironly )
	{
		pattern += extension;
	}

	DIR* dir = opendir( directory );
	if( !dir )
	{
		return -1;
	}
	char path[MAX_OSPATH];
	struct dirent* d;
	while( ( d = readdir( dir ) ) != NULL )
	{
		if( !strcmp( d->d_name, "." ) || !strcmp( d->d_name, ".." ) )
		{
			continue;
		}
		idStr::snPrintf( path, sizeof( path ), "%s/%s", directory, d->d_name );
		struct stat st;
		if( stat( path, &st ) == -1 )
		{
			continue;
		}
		bool isDir = S_ISDIR( st.st_mode );
		if( dironly != isDir )
		{
			continue;
		}
		if( !dironly && fnmatch( pattern.c_str(), d->d_name, 0 ) != 0 )
		{
			continue;
		}
		list.Append( d->d_name );
	}
	closedir( dir );
	return list.Num();
}

ID_TIME_T Sys_FileTimeStamp( idFileHandle fp )
{
	struct stat st;
	if( fstat( fileno( fp ), &st ) < 0 )
	{
		return 0;
	}
	return st.st_mtime;
}

int Sys_GetDriveFreeSpace( const char* path )
{
	return 1024; // MB
}

int64 Sys_GetDriveFreeSpaceInBytes( const char* path )
{
	return int64( 1024 ) * 1024 * 1024;
}

// -- time --------------------------------------------------------------------------------------------------------------

static double startMs = -1.0;

int Sys_Milliseconds()
{
	double now = web_now();
	if( startMs < 0 )
	{
		startMs = now;
	}
	return int( now - startMs );
}

uint64 Sys_Microseconds()
{
	double now = web_now();
	if( startMs < 0 )
	{
		startMs = now;
	}
	return uint64( ( now - startMs ) * 1000.0 );
}

double Sys_GetClockTicks()
{
	return web_now() * 1000.0;
}

double Sys_ClockTicksPerSecond()
{
	return 1000000.0;
}

double MeasureClockTicks()
{
	return Sys_ClockTicksPerSecond();
}

// Nothing may block the page: a sleep returns at once (the frame loop waits for the next animation frame instead).
void Sys_Sleep( int msec )
{
}

// -- output ------------------------------------------------------------------------------------------------------------

void Sys_Printf( const char* fmt, ... )
{
	va_list argptr;
	va_start( argptr, fmt );
	vprintf( fmt, argptr );
	va_end( argptr );
}

void Sys_DebugPrintf( const char* fmt, ... )
{
	va_list argptr;
	va_start( argptr, fmt );
	vprintf( fmt, argptr );
	va_end( argptr );
}

void Sys_DebugVPrintf( const char* fmt, va_list arg )
{
	vprintf( fmt, arg );
}

void Sys_ShowConsole( int visLevel, bool quitOnClose )
{
}

void Sys_SetFatalError( const char* error )
{
}

void Sys_Error( const char* error, ... )
{
	char text[4096];
	va_list argptr;
	va_start( argptr, error );
	idStr::vsnPrintf( text, sizeof( text ), error, argptr );
	va_end( argptr );
	printf( "Sys_Error: %s\n", text );
	fflush( stdout );
	web_fatal( text );
	exit( EXIT_FAILURE );
}

void Sys_Quit()
{
	fflush( stdout );
	exit( EXIT_SUCCESS );
}

// -- the process -------------------------------------------------------------------------------------------------------

void Sys_Init()
{
}

void Sys_Shutdown()
{
}

bool Sys_AlreadyRunning()
{
	return false;
}

void Sys_ReLaunch()
{
	common->Warning( "Sys_ReLaunch: the browser build cannot restart itself" );
}

void idSysLocal::StartProcess( const char* exeName, bool quit )
{
	common->Warning( "StartProcess( %s ): no processes in the browser build", exeName );
}

void idSysLocal::OpenURL( const char* url, bool quit )
{
	common->Printf( "OpenURL( %s ): not from the browser build\n", url );
}

void Sys_DoPreferences()
{
}

extern idCVar sys_lang;

void Sys_SetLanguageFromSystem()
{
	sys_lang.SetString( Sys_DefaultLanguage() );
}

intptr_t Sys_DLL_Load( const char* path )
{
	return 0;
}

void* Sys_DLL_GetProcAddress( intptr_t handle, const char* sym )
{
	return NULL;
}

void Sys_DLL_Unload( intptr_t handle )
{
}

// -- memory --------------------------------------------------------------------------------------------------------------

void Sys_GetMemoryStatus( sysMemoryStats_t& stats )
{
	memset( &stats, 0, sizeof( stats ) );
}

void Sys_GetCurrentMemoryStatus( sysMemoryStats_t& stats )
{
	memset( &stats, 0, sizeof( stats ) );
}

void Sys_GetExeLaunchMemoryStatus( sysMemoryStats_t& stats )
{
	memset( &stats, 0, sizeof( stats ) );
}

bool Sys_LockMemory( void* ptr, int bytes )
{
	return true;
}

bool Sys_UnlockMemory( void* ptr, int bytes )
{
	return true;
}

void Sys_SetPhysicalWorkMemory( int minBytes, int maxBytes )
{
}

void Sys_FlushCacheMemory( void* base, int bytes )
{
}

// -- the processor -------------------------------------------------------------------------------------------------------

cpuid_t Sys_GetProcessorId()
{
	return CPUID_GENERIC;
}

const char* Sys_GetProcessorString()
{
	return "wasm32";
}

void Sys_CPUCount( int& numLogicalCPUCores, int& numPhysicalCPUCores, int& numCPUPackages )
{
	numLogicalCPUCores = 1;
	numPhysicalCPUCores = 1;
	numCPUPackages = 1;
}

bool Sys_FPU_StackIsEmpty()
{
	return true;
}

void Sys_FPU_ClearStack()
{
}

const char* Sys_FPU_GetState()
{
	return "";
}

void Sys_FPU_EnableExceptions( int exceptions )
{
}

void Sys_FPU_SetPrecision( int precision )
{
}

void Sys_FPU_SetRounding( int rounding )
{
}

void Sys_FPU_SetDAZ( bool enable )
{
}

void Sys_FPU_SetFTZ( bool enable )
{
}

// -- main ----------------------------------------------------------------------------------------------------------------

int main( int argc, const char** argv )
{
	cmdargc = argc;
	cmdargv = argv;
	Sys_Milliseconds(); // the base time

	if( argc > 1 )
	{
		common->Init( argc - 1, &argv[1], NULL );
	}
	else
	{
		common->Init( 0, NULL, NULL );
	}

	for( ;; )
	{
		common->Frame();
		web_al_mix();
		fflush( stdout );
		web_wait_frame();
	}
}
