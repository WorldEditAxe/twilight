/* gate.c: holds back the frame probe until the program says the scenario has started (LD_PRELOAD, first in the list).
 *
 * The probe (libtwprobe.so) counts every glXSwapBuffers from the first one, start-up included; a GUI program swaps hundreds of
 * times while it loads (35 frames on a CPU renderer, 350 on a GPU) before its scenario begins. This library sits in front of the
 * probe: until twb_gate_open() is called (FreeCAD's macro does, with ctypes, when the document is on screen) a swap goes straight
 * to the GLX shim, libtwb_glx2egl.so (named by TWB_GLX_SHIM), and the probe does not see it; after that every swap goes through the
 * probe, so its warm-up and measured frames are the scenario's. twb_gate_count() is the number of swaps since: the camera of the
 * macro is a function of it. Without TWB_GLX_SHIM or with TWB_GATE=0 the gate is open from the start.
 *
 * Build: cc -O2 -fPIC -shared -o libtwb_gate.so gate.c -ldl
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdlib.h>

#define EXPORT __attribute__((visibility("default")))

static volatile int is_open;
static volatile unsigned long count;
static void (*shim_swap)(void *, unsigned long);
static void (*next_swap)(void *, unsigned long);

__attribute__((constructor)) static void gate_init(void)
{
    const char *g = getenv("TWB_GATE"), *shim = getenv("TWB_GLX_SHIM");
    if ((g && g[0] == '0') || !shim || !*shim)
        is_open = 1;
}

EXPORT void twb_gate_open(void) { is_open = 1; }
EXPORT unsigned long twb_gate_count(void) { return count; }

EXPORT void glXSwapBuffers(void *dpy, unsigned long drawable)
{
    if (!is_open) {
        if (!shim_swap) {
            void *h = dlopen(getenv("TWB_GLX_SHIM"), RTLD_NOW | RTLD_NOLOAD);
            shim_swap = h ? (void (*)(void *, unsigned long))dlsym(h, "glXSwapBuffers") : NULL;
        }
        if (shim_swap)
            shim_swap(dpy, drawable);
        return;
    }
    if (!next_swap)
        next_swap = (void (*)(void *, unsigned long))dlsym(RTLD_NEXT, "glXSwapBuffers");
    __atomic_add_fetch(&count, 1, __ATOMIC_RELAXED);
    if (next_swap)
        next_swap(dpy, drawable);
}
