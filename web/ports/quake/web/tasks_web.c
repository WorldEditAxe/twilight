/*
 * tasks_web.c -- vkQuake's task system (tasks.h) on one thread, in place of tasks.c.
 *
 * tasks.c runs tasks on worker threads; a page has one thread (and wasm threads would need cross-origin isolation),
 * so here a task runs as soon as it is ready: when it is submitted with no dependency left, or when the last task it
 * depends on finishes. That is an order the threaded system could have chosen, so the results are the same, and
 * Task_Join never has anything to wait for. With one worker, vkQuake itself picks its serial paths where it has them
 * (Tasks_NumWorkers () > 1 checks in gl_screen.c and gl_rmain.c).
 *
 * Copyright (C) 2026 the Spark Linux website contributors. GPL-2.0-or-later, as vkQuake.
 */
#include "quakedef.h"
#include "tasks.h"

#define MAX_TASKS			 4096
#define MAX_DEPENDENT_TASKS	 16
#define MAX_PAYLOAD_SIZE	 128

typedef enum
{
	TASK_TYPE_NONE,
	TASK_TYPE_SCALAR,
	TASK_TYPE_INDEXED,
} task_type_t;

typedef struct
{
	task_type_t	  type;
	uint32_t	  epoch;			 // bumped when the task finishes: older handles name finished tasks
	uint32_t	  remaining;		 // dependencies left, plus one until submitted
	void		 *func;
	uint32_t	  limit;
	int			  num_dependents;
	task_handle_t dependents[MAX_DEPENDENT_TASKS];
	uint64_t	  payload[MAX_PAYLOAD_SIZE / sizeof (uint64_t)];
} task_t;

static task_t	tasks[MAX_TASKS];
static uint32_t free_list[MAX_TASKS];
static int		num_free;
static qboolean in_task;

// Ready tasks run from this queue, not by recursion: a long chain of dependents stays flat.
static uint32_t ready[MAX_TASKS];
static int		ready_head, ready_tail, ready_count;

static inline task_handle_t MakeHandle (uint32_t index, uint32_t epoch)
{
	return ((uint64_t)epoch << 32) | index;
}
static inline uint32_t IndexOf (task_handle_t handle)
{
	return (uint32_t)(handle & 0xFFFFFFFFu);
}
static inline uint32_t EpochOf (task_handle_t handle)
{
	return (uint32_t)(handle >> 32);
}
static inline qboolean IsFinished (task_handle_t handle)
{
	return tasks[IndexOf (handle)].epoch != EpochOf (handle);
}

void Tasks_Init (void)
{
	num_free = 0;
	for (int i = MAX_TASKS - 1; i >= 0; --i)
		free_list[num_free++] = (uint32_t)i;
}

int Tasks_NumWorkers (void)
{
	return 1;
}

qboolean Tasks_IsWorker (void)
{
	return in_task;
}

int Tasks_GetWorkerIndex (void)
{
	return 0;
}

task_handle_t Task_Allocate (void)
{
	if (num_free == 0)
		Sys_Error ("Task_Allocate: out of tasks (%d pending)", MAX_TASKS);
	uint32_t index = free_list[--num_free];
	task_t	*task = &tasks[index];
	task->type = TASK_TYPE_NONE;
	task->remaining = 1;
	task->func = NULL;
	task->limit = 0;
	task->num_dependents = 0;
	return MakeHandle (index, task->epoch);
}

void Task_AssignFunc (task_handle_t handle, task_func_t func, void *payload, size_t payload_size)
{
	assert (payload_size <= MAX_PAYLOAD_SIZE);
	task_t *task = &tasks[IndexOf (handle)];
	task->type = TASK_TYPE_SCALAR;
	task->func = (void *)func;
	if (payload)
		memcpy (task->payload, payload, payload_size);
}

void Task_AssignIndexedFunc (task_handle_t handle, task_indexed_func_t func, uint32_t limit, void *payload, size_t payload_size)
{
	assert (payload_size <= MAX_PAYLOAD_SIZE);
	task_t *task = &tasks[IndexOf (handle)];
	task->type = TASK_TYPE_INDEXED;
	task->func = (void *)func;
	task->limit = limit;
	if (payload)
		memcpy (task->payload, payload, payload_size);
}

static void Task_Release (uint32_t index);

static void Task_Run (uint32_t index)
{
	task_t	*task = &tasks[index];
	qboolean was_in_task = in_task;
	in_task = true;
	if (task->type == TASK_TYPE_SCALAR)
		((task_func_t)task->func) (task->payload);
	else if (task->type == TASK_TYPE_INDEXED)
		for (uint32_t i = 0; i < task->limit; ++i)
			((task_indexed_func_t)task->func) ((int)i, task->payload);
	in_task = was_in_task;

	// Finished: its handles now read as done, its slot is free, and its dependents lose a dependency.
	const int	  num_dependents = task->num_dependents;
	task_handle_t dependents[MAX_DEPENDENT_TASKS];
	memcpy (dependents, task->dependents, sizeof (task_handle_t) * num_dependents);
	task->epoch++;
	free_list[num_free++] = index;
	for (int i = 0; i < num_dependents; ++i)
		Task_Release (IndexOf (dependents[i]));
}

static void Task_Release (uint32_t index)
{
	if (--tasks[index].remaining != 0)
		return;
	ready[ready_tail] = index;
	ready_tail = (ready_tail + 1) % MAX_TASKS;
	ready_count++;
}

// Runs the ready tasks (re-entrant: a task may submit and join others).
static void Tasks_Drain (void)
{
	while (ready_count > 0)
	{
		uint32_t next = ready[ready_head];
		ready_head = (ready_head + 1) % MAX_TASKS;
		ready_count--;
		Task_Run (next);
	}
}

void Task_Submit (task_handle_t handle)
{
	assert (!IsFinished (handle));
	Task_Release (IndexOf (handle));
	Tasks_Drain ();
}

void Tasks_Submit (int num_handles, task_handle_t *handles)
{
	for (int i = 0; i < num_handles; ++i)
		Task_Submit (handles[i]);
}

void Task_AddDependency (task_handle_t before, task_handle_t after)
{
	if (IsFinished (before))
		return;
	task_t *before_task = &tasks[IndexOf (before)];
	if (before_task->num_dependents >= MAX_DEPENDENT_TASKS)
		Sys_Error ("Task_AddDependency: too many dependents");
	before_task->dependents[before_task->num_dependents++] = after;
	tasks[IndexOf (after)].remaining++;
}

qboolean Task_Join (task_handle_t handle, uint32_t timeout)
{
	if (IsFinished (handle))
		return true;
	if (tasks[IndexOf (handle)].remaining == 0)
		Tasks_Drain (); // ready, queued behind the task that is running
	if (IsFinished (handle))
		return true;
	// Not run yet: it waits for a task that was never submitted. With threads this would wait forever too.
	if (timeout != TASK_TIMEOUT_INFINITE)
		return false;
	Sys_Error ("Task_Join: the task waits for a dependency that was never submitted");
	return false;
}
