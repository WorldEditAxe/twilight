/* dlsym_hook.c: LD_PRELOAD shim that lets the frame probe (libtwprobe.so) and the frame clock (vclock.c) see the swaps of a
 * game that loads its EGL library itself (Unvanquished: SDL 3 is linked into the engine and dlopen()s libEGL.so.1 with RTLD_LOCAL).
 *
 * Two things go wrong for the hooks there, and both are dlsym:
 *  1. SDL's EGL backend fetches eglSwapBuffers with dlsym(libEGL handle, "eglSwapBuffers"): the call goes straight to libEGL, the
 *     interposed symbol is never called. Answer: a lookup of eglSwapBuffers through a library handle returns the first definition
 *     of the global scope (the probe's hook, which calls the clock's, which calls libEGL's).
 *  2. Every hook finds the next layer with dlsym(RTLD_NEXT, "eglSwapBuffers") (and eglQuerySurface). libEGL is not in the global
 *     scope (RTLD_LOCAL), so that returns NULL and the first swap calls a null pointer (segfault). Answer: when an "egl*" lookup
 *     with RTLD_NEXT finds nothing, give the next layer by hand: for a caller in libtwprobe the clock's own definition, for
 *     any other caller libEGL's. (The caller is found with dladdr on the return address.)
 * Every other lookup (other names, RTLD_DEFAULT) is forwarded unchanged. The real dlsym comes from dlvsym on first use.
 * Build: cc -O2 -Wall -shared -fPIC -o libtwb_dlsym.so dlsym_hook.c -ldl
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>

typedef void *(*dlsym_t)(void *, const char *);

static dlsym_t real_dlsym(void)
{
    static dlsym_t r;
    if (!r) {
        r = (dlsym_t)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
        if (!r)
            r = (dlsym_t)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");
    }
    return r;
}

static int is_swap(const char *n)
{
    return !strcmp(n, "eglSwapBuffers") || !strcmp(n, "eglSwapBuffersWithDamageKHR") || !strcmp(n, "eglSwapBuffersWithDamageEXT") ||
           !strcmp(n, "glXSwapBuffers");
}

/* the handle of a preloaded library (by a part of its file name in LD_PRELOAD), already loaded: RTLD_NOLOAD */
static void *preload_handle(const char *needle)
{
    const char *e = getenv("LD_PRELOAD");
    if (!e)
        return NULL;
    char buf[4096];
    strncpy(buf, e, sizeof buf - 1);
    buf[sizeof buf - 1] = 0;
    for (char *save = NULL, *t = strtok_r(buf, ": ", &save); t; t = strtok_r(NULL, ": ", &save))
        if (strstr(t, needle))
            return dlopen(t, RTLD_LAZY | RTLD_NOLOAD);
    return NULL;
}

void *dlsym(void *handle, const char *name)
{
    void *caller = __builtin_return_address(0);
    dlsym_t rd = real_dlsym();
    void *p = rd(handle, name);
    if (handle == RTLD_NEXT) {
        if (p || strncmp(name, "egl", 3) != 0)
            return p;
        Dl_info di;
        const char *who = dladdr(caller, &di) && di.dli_fname ? di.dli_fname : "";
        if (strstr(who, "libtwprobe")) {
            void *h = preload_handle("libtwb_vclock");
            void *q = h ? rd(h, name) : NULL;
            if (q)
                return q;
        }
        void *egl = dlopen("libEGL.so.1", RTLD_LAZY | RTLD_NOLOAD);
        return egl ? rd(egl, name) : NULL;
    }
    if (p && handle != RTLD_DEFAULT && is_swap(name)) {
        void *h = rd(RTLD_DEFAULT, name);   /* the first definition in the global scope: the preloaded hooks */
        return h ? h : p;
    }
    return p;
}
