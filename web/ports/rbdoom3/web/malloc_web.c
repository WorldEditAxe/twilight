/*
 * malloc_web.c -- the C heap of the web build: Twilight's allocator.
 *
 * The program shares Twilight's linear memory (it is linked with --import-memory, its data and stack in a block the
 * page reserved), so wasi-libc's malloc, which would take the memory after the program's data as its own, must not
 * run: everything above the block belongs to Twilight. Each block here is asked of twilight_alloc, with a 16-byte
 * header that keeps its size for twilight_free (and its offset, for aligned blocks).
 *
 * Copyright (C) 2026 the Spark Linux website contributors. GPL-3.0-or-later, as RBDOOM-3-BFG (from the vkQuake port).
 */
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include "web.h"

__attribute__ ((import_module ("twilight"), import_name ("twilight_alloc"))) void *twilight_alloc (size_t size);
__attribute__ ((import_module ("twilight"), import_name ("twilight_free"))) void twilight_free (void *ptr, size_t size);

#define HEADER 16

typedef struct
{
	size_t size;   /* bytes asked of twilight_alloc */
	size_t offset; /* from the start of that allocation to the user's pointer */
	size_t usable;
	size_t magic;
} header_t;

#define MAGIC 0x52424433u

static void *alloc_aligned (size_t size, size_t align)
{
	if (align < HEADER)
		align = HEADER;
	/* twilight_alloc's blocks are 8-aligned: room for the header and for moving up to the alignment */
	size_t total = size + HEADER + (align - 8);
	if (total < size)
		return NULL;
	uint8_t *raw = twilight_alloc (total);
	if (!raw)
	{
		errno = ENOMEM;
		return NULL;
	}
	uintptr_t user = ((uintptr_t)raw + HEADER + align - 1) & ~(uintptr_t)(align - 1);
	header_t *h = (header_t *)(user - HEADER);
	h->size = total;
	h->offset = user - (uintptr_t)raw;
	h->usable = size;
	h->magic = MAGIC;
	return (void *)user;
}

void *malloc (size_t size)
{
	return alloc_aligned (size ? size : 1, HEADER);
}

void free (void *ptr)
{
	if (!ptr)
		return;
	header_t *h = (header_t *)((uint8_t *)ptr - HEADER);
	if (h->magic != MAGIC)
	{
		char msg[160];
		snprintf (msg, sizeof (msg), "free(%p): not a block of malloc (header %zx %zx %zx %zx)", ptr, h->size, h->offset, h->usable, h->magic);
		web_fatal (msg);
		__builtin_trap ();
	}
	h->magic = 0;
	twilight_free ((uint8_t *)ptr - h->offset, h->size);
}

void *calloc (size_t n, size_t size)
{
	if (size && n > SIZE_MAX / size)
		return NULL;
	void *p = malloc (n * size);
	if (p)
		memset (p, 0, n * size);
	return p;
}

size_t malloc_usable_size (void *ptr)
{
	return ptr ? ((header_t *)((uint8_t *)ptr - HEADER))->usable : 0;
}

void *realloc (void *ptr, size_t size)
{
	if (!ptr)
		return malloc (size);
	if (!size)
	{
		free (ptr);
		return NULL;
	}
	size_t old = malloc_usable_size (ptr);
	if (size <= old && size >= old / 2)
		return ptr;
	void *p = malloc (size);
	if (!p)
		return NULL;
	memcpy (p, ptr, old < size ? old : size);
	free (ptr);
	return p;
}

void *aligned_alloc (size_t align, size_t size)
{
	return alloc_aligned (size ? size : 1, align);
}

void *memalign (size_t align, size_t size)
{
	return alloc_aligned (size ? size : 1, align);
}

int posix_memalign (void **out, size_t align, size_t size)
{
	void *p = alloc_aligned (size ? size : 1, align);
	if (!p)
		return ENOMEM;
	*out = p;
	return 0;
}

/* wasi-libc's own allocations (the C++ runtime's, the exception objects') go through these names: they must be the
   same heap, or libc's dlmalloc is linked next to this one. */
void *__libc_malloc (size_t size)
{
	return malloc (size);
}

void __libc_free (void *ptr)
{
	free (ptr);
}

void *__libc_calloc (size_t n, size_t size)
{
	return calloc (n, size);
}
