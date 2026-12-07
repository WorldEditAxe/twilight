/*
 * The heap of the Filament module: it shares Twilight's linear memory (--import-memory), so its malloc is Twilight's
 * allocator (twilight_alloc / twilight_free, imports bound to Twilight's exports), as in the playground's C runtime.
 * Emscripten's dlmalloc is not linked: it would grow the memory as if it owned everything above the program's data.
 *
 * Each block has a 16-byte header before it: the size passed to twilight_alloc (twilight_free needs it) and the
 * offset back to the raw pointer (for alignments above 16).
 *
 * Licensed under the Apache License, Version 2.0, as Filament.
 */
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

__attribute__((import_module("env"), import_name("twilight_alloc"))) void* twilight_alloc(uint32_t size);
__attribute__((import_module("env"), import_name("twilight_free"))) void twilight_free(void* p, uint32_t size);

typedef struct {
    uint32_t total;   /* bytes allocated from Twilight */
    uint32_t offset;  /* user pointer - raw pointer */
    uint32_t size;    /* bytes asked for */
    uint32_t magic;
} Header;

#define MAGIC 0x46494c41u /* "FILA" */
#define HEADER 16

static void* allocate(size_t size, size_t align) {
    if (align < 16) align = 16;
    if (size > 0x7fff0000u) return NULL;
    uint32_t const total = (uint32_t) (size + HEADER + align - 8);
    uint8_t* raw = (uint8_t*) twilight_alloc(total);   /* 8-aligned */
    if (!raw) return NULL;
    uintptr_t user = ((uintptr_t) raw + HEADER + align - 1) & ~(uintptr_t) (align - 1);
    Header* h = (Header*) (user - HEADER);
    h->total = total;
    h->offset = (uint32_t) (user - (uintptr_t) raw);
    h->size = (uint32_t) size;
    h->magic = MAGIC;
    return (void*) user;
}

void* malloc(size_t size) { return allocate(size, 16); }

void free(void* p) {
    if (!p) return;
    Header* h = (Header*) ((uint8_t*) p - HEADER);
    if (h->magic != MAGIC) __builtin_trap();
    h->magic = 0;
    twilight_free((uint8_t*) p - h->offset, h->total);
}

void* calloc(size_t n, size_t size) {
    if (size && n > SIZE_MAX / size) return NULL;
    void* p = malloc(n * size);
    if (p) memset(p, 0, n * size);
    return p;
}

void* realloc(void* p, size_t size) {
    if (!p) return malloc(size);
    if (!size) { free(p); return NULL; }
    Header* h = (Header*) ((uint8_t*) p - HEADER);
    if (size <= h->size) { h->size = (uint32_t) size; return p; }
    void* q = malloc(size);
    if (!q) return NULL;
    memcpy(q, p, h->size);
    free(p);
    return q;
}

void* aligned_alloc(size_t align, size_t size) { return allocate(size, align); }
void* memalign(size_t align, size_t size) { return allocate(size, align); }

int posix_memalign(void** out, size_t align, size_t size) {
    if (align < sizeof(void*) || (align & (align - 1))) return EINVAL;
    void* p = allocate(size, align);
    if (!p) return ENOMEM;
    *out = p;
    return 0;
}

size_t malloc_usable_size(void* p) {
    return p ? ((Header*) ((uint8_t*) p - HEADER))->size : 0;
}

/* Emscripten's libc asks for these when dlmalloc is absent. */
void* emscripten_builtin_malloc(size_t size) { return malloc(size); }
void emscripten_builtin_free(void* p) { free(p); }
void* emscripten_builtin_memalign(size_t align, size_t size) { return allocate(size, align); }
void* emscripten_builtin_calloc(size_t n, size_t size) { return calloc(n, size); }
void* emscripten_builtin_realloc(void* p, size_t size) { return realloc(p, size); }
void* __libc_malloc(size_t size) { return malloc(size); }
void* __libc_calloc(size_t n, size_t size) { return calloc(n, size); }
void __libc_free(void* p) { free(p); }
