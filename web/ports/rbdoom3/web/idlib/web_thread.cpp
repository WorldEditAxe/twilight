/*
 * web_thread.cpp -- idLib's threading primitives for the browser build (replaces idlib/sys/posix/posix_thread.cpp).
 *
 * The program runs on the page's one thread (no SharedArrayBuffer, no cross-origin isolation needed). idSysThread's
 * worker threads are emulated in idlib/Thread.cpp (patch 0001: the work runs where it is signalled), the job lists run
 * where they are submitted (jobs_numThreads is 0), so nothing ever waits for another thread. What is left here keeps
 * the state the engine reads: signals remember whether they are raised, mutexes whether they are held.
 *
 * Copyright (C) 2026 the Spark Linux website contributors. GPL-3.0-or-later, as RBDOOM-3-BFG.
 */
#include "precompiled.h"

uintptr_t Sys_CreateThread( xthread_t function, void* parms, xthreadPriority priority, const char* name, core_t core, int stackSize, bool suspended )
{
	idLib::Warning( "Sys_CreateThread( %s ): no threads in the browser build", name );
	return 0;
}

uintptr_t Sys_GetCurrentThreadID()
{
	return 1;
}

void Sys_DestroyThread( uintptr_t threadHandle )
{
}

void Sys_Yield()
{
}

// -- signals ---------------------------------------------------------------------------------------------------------

void Sys_SignalCreate( signalHandle_t& handle, bool manualReset )
{
	memset( &handle, 0, sizeof( handle ) );
	handle.manualReset = manualReset;
	handle.signaled = false;
}

void Sys_SignalDestroy( signalHandle_t& handle )
{
}

void Sys_SignalRaise( signalHandle_t& handle )
{
	handle.signaled = true;
}

void Sys_SignalClear( signalHandle_t& handle )
{
	handle.signaled = false;
}

// A wait for a signal that is not raised could only end if another thread raised it: there is none, so a wait with a
// timeout says "not signalled" at once, and an infinite one returns as if it had been (and says so once in the log).
bool Sys_SignalWait( signalHandle_t& handle, int timeout )
{
	if( handle.signaled )
	{
		if( !handle.manualReset )
		{
			handle.signaled = false;
		}
		return true;
	}
	if( timeout == idSysSignal::WAIT_INFINITE )
	{
		static bool told;
		if( !told )
		{
			told = true;
			idLib::Warning( "Sys_SignalWait: an infinite wait for a signal that is not raised (single-threaded build)" );
		}
		return true;
	}
	return false;
}

// -- mutexes -----------------------------------------------------------------------------------------------------------

void Sys_MutexCreate( mutexHandle_t& handle )
{
	memset( &handle, 0, sizeof( handle ) );
}

void Sys_MutexDestroy( mutexHandle_t& handle )
{
}

bool Sys_MutexLock( mutexHandle_t& handle, bool blocking )
{
	return true;
}

void Sys_MutexUnlock( mutexHandle_t& handle )
{
}

// -- interlocked operations: plain ones, on one thread ---------------------------------------------------------------

interlockedInt_t Sys_InterlockedIncrement( interlockedInt_t& value )
{
	return ++value;
}

interlockedInt_t Sys_InterlockedDecrement( interlockedInt_t& value )
{
	return --value;
}

interlockedInt_t Sys_InterlockedAdd( interlockedInt_t& value, interlockedInt_t i )
{
	return value += i;
}

interlockedInt_t Sys_InterlockedSub( interlockedInt_t& value, interlockedInt_t i )
{
	return value -= i;
}

interlockedInt_t Sys_InterlockedExchange( interlockedInt_t& value, interlockedInt_t exchange )
{
	interlockedInt_t old = value;
	value = exchange;
	return old;
}

interlockedInt_t Sys_InterlockedCompareExchange( interlockedInt_t& value, interlockedInt_t comparand, interlockedInt_t exchange )
{
	interlockedInt_t old = value;
	if( old == comparand )
	{
		value = exchange;
	}
	return old;
}

void* Sys_InterlockedExchangePointer( void*& ptr, void* exchange )
{
	void* old = ptr;
	ptr = exchange;
	return old;
}

void* Sys_InterlockedCompareExchangePointer( void*& ptr, void* comparand, void* exchange )
{
	void* old = ptr;
	if( old == comparand )
	{
		ptr = exchange;
	}
	return old;
}
