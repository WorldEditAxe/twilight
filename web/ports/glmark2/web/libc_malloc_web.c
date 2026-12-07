/*
 * libc_malloc_web.c -- wasi-libc's internal allocator names, onto the web heap (../sdl2/src/malloc_web.c).
 *
 * Parts of wasi-libc that C++ programs pull in (atexit for static destructors, the locale functions libc++ uses) call
 * __libc_malloc, __libc_calloc and __libc_free, which only wasi-libc's dlmalloc defines: linking it would bring a
 * second malloc, one that takes the memory after the program's data, which is Twilight's. These send them to the
 * malloc of the web build.
 *
 * GPL-3.0-or-later, as glmark2.
 */
#include <stdlib.h>

void *__libc_malloc(size_t size)
{
	return malloc(size);
}

void *__libc_calloc(size_t count, size_t size)
{
	return calloc(count, size);
}

void __libc_free(void *ptr)
{
	free(ptr);
}
