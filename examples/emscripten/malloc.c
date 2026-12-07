/* The program's heap: Twilight's allocator (build.sh links with -sMALLOC=none).
 *
 * The program runs in Twilight's linear memory (-sIMPORTED_MEMORY). Emscripten's own malloc would take the memory after
 * the program's data and stack as its heap (sbrk from __heap_base), but everything above the block Twilight reserved for
 * the program belongs to Twilight. So every block comes from twilight_alloc (an export of Twilight, imported directly),
 * with a 16-byte header that keeps what twilight_free needs: the size asked for and the offset of an aligned block.
 */
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

extern void *twilight_alloc(size_t size);
extern void twilight_free(void *ptr, size_t size);

#define HEADER 16
#define MAGIC 0x54574c54u

typedef struct {
    uint32_t size;   /* bytes asked of twilight_alloc */
    uint32_t offset; /* from that allocation to the user's pointer */
    uint32_t usable;
    uint32_t magic;
} header_t;

static void *alloc_aligned(size_t size, size_t align) {
    if (align < HEADER) align = HEADER;
    size_t total = size + HEADER + (align - 8); /* twilight_alloc's blocks are 8-aligned */
    if (total < size) return NULL;
    uint8_t *raw = twilight_alloc(total);
    if (!raw) {
        errno = ENOMEM;
        return NULL;
    }
    uintptr_t user = ((uintptr_t)raw + HEADER + align - 1) & ~(uintptr_t)(align - 1);
    header_t *h = (header_t *)(user - HEADER);
    h->size = (uint32_t)total;
    h->offset = (uint32_t)(user - (uintptr_t)raw);
    h->usable = (uint32_t)size;
    h->magic = MAGIC;
    return (void *)user;
}

void *malloc(size_t size) { return alloc_aligned(size ? size : 1, HEADER); }

void free(void *ptr) {
    if (!ptr) return;
    header_t *h = (header_t *)((uint8_t *)ptr - HEADER);
    if (h->magic != MAGIC) __builtin_trap(); /* not a block of this malloc */
    h->magic = 0;
    twilight_free((uint8_t *)ptr - h->offset, h->size);
}

void *calloc(size_t n, size_t size) {
    if (size && n > SIZE_MAX / size) {
        errno = ENOMEM;
        return NULL;
    }
    void *p = malloc(n * size);
    if (p) memset(p, 0, n * size);
    return p;
}

void *realloc(void *ptr, size_t size) {
    if (!ptr) return malloc(size);
    if (!size) {
        free(ptr);
        return NULL;
    }
    header_t *h = (header_t *)((uint8_t *)ptr - HEADER);
    if (size <= h->usable) return ptr;
    void *p = malloc(size);
    if (!p) return NULL;
    memcpy(p, ptr, h->usable);
    free(ptr);
    return p;
}

int posix_memalign(void **out, size_t align, size_t size) {
    if (align < sizeof(void *) || (align & (align - 1))) return EINVAL;
    void *p = alloc_aligned(size ? size : 1, align);
    if (!p) return ENOMEM;
    *out = p;
    return 0;
}

void *aligned_alloc(size_t align, size_t size) {
    void *p = NULL;
    return posix_memalign(&p, align, size) ? NULL : p;
}

void *memalign(size_t align, size_t size) { return aligned_alloc(align, size); }

size_t malloc_usable_size(void *ptr) { return ptr ? ((header_t *)((uint8_t *)ptr - HEADER))->usable : 0; }
