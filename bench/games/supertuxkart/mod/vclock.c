/* vclock.c: frame-locked game clock for the benchmark harness (LD_PRELOAD).
 *
 * A real-time game advances its simulation by the wall-clock time between frames, so a run at 70 fps and a run at 30 fps
 * show different parts of the scenario at frame N, and the cost of the frames that are measured differs with the speed of
 * the target. With TWB_VCLOCK_STEP_NS=<ns> set, the clocks the *game's own code* reads advance by exactly that many ns per
 * presented frame (SDL_GL_SwapWindow / glXSwapBuffers / eglSwapBuffers), starting from the real time of the first swap: the
 * same frame number shows the same simulated time on every target and in every run. The wall clock stays real for everything
 * else: calls from the GL implementation, the probe (libtwprobe.so), SDL, libc and every other library read the real time, so
 * their timeouts and the frame-time statistics are not affected. Only calls whose return address is in the main executable or
 * in a library named by TWB_VCLOCK_CALLERS (comma separated substrings of the path, default "libstdc++") see the virtual
 * clock, and only on the thread that swaps. std::chrono::steady_clock::now() and system_clock::now() are interposed as
 * symbols, for games whose C++ runtime is statically linked into some library (see below).
 *
 * The step should be shorter than the real frame time of the fastest target: the virtual clock may run at most 0.5 s ahead of
 * the real one, beyond that it follows the real clock and the run is no longer frame-locked. Without TWB_VCLOCK_STEP_NS nothing
 * is changed. TWB_VCLOCK_FIXED_TIME=<unix seconds> makes the game's time() start at that value (a game that seeds its random
 * numbers from time() then plays the same match every run). Build: cc -O2 -shared -fPIC -o libtwb_vclock.so vclock.c -ldl
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <link.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <unistd.h>
#include <time.h>

#define SLACK_NS 500000000ull            /* how far the virtual clock may run ahead of the real one */
static uint64_t step_ns;                 /* 0: disabled */
static volatile uint64_t nswaps;         /* swaps seen */
static volatile uint64_t virt_ns;        /* virtual nanoseconds elapsed since the first swap */
static volatile unsigned reads_in_frame; /* virtual clock reads since the last swap */
static pthread_t swap_thread;
static volatile int swap_thread_set;
static struct timespec base_mono, base_real, base_mono_coarse, base_real_coarse;
static int (*real_cgt)(clockid_t, struct timespec *);
static int (*real_gtod)(struct timeval *, void *);
static time_t (*real_time)(time_t *);
static __thread int in_swap;
static time_t fixed_time;                /* TWB_VCLOCK_FIXED_TIME: time() of the game starts here (seeds of its random numbers) */

__attribute__((constructor)) static void vclock_init(void)
{
    const char *e = getenv("TWB_VCLOCK_STEP_NS");
    step_ns = e ? strtoull(e, NULL, 10) : 0;
    e = getenv("TWB_VCLOCK_FIXED_TIME");
    fixed_time = e ? (time_t)strtoll(e, NULL, 10) : 0;
    real_cgt = (int (*)(clockid_t, struct timespec *))dlsym(RTLD_NEXT, "clock_gettime");
    real_gtod = (int (*)(struct timeval *, void *))dlsym(RTLD_NEXT, "gettimeofday");
    real_time = (time_t (*)(time_t *))dlsym(RTLD_NEXT, "time");
}

/* is the caller a library whose clock reads are the game's (the main executable, libstdc++)? */
#define CACHE 256
static struct { void *key; int val; } cache[CACHE];
static uintptr_t exe_lo, exe_hi;

static int find_exe(struct dl_phdr_info *info, size_t size, void *data)
{
    (void)size; (void)data;
    /* the first object the dynamic linker reports is the main program */
    for (int i = 0; i < info->dlpi_phnum; i++) {
        const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
        if (ph->p_type != PT_LOAD)
            continue;
        uintptr_t lo = info->dlpi_addr + ph->p_vaddr, hi = lo + ph->p_memsz;
        if (!exe_lo || lo < exe_lo) exe_lo = lo;
        if (hi > exe_hi) exe_hi = hi;
    }
    return 1;
}

static int game_caller(void *ret)
{
    if (!exe_hi)
        dl_iterate_phdr(find_exe, NULL);
    if ((uintptr_t)ret >= exe_lo && (uintptr_t)ret < exe_hi)
        return 1;
    unsigned h = (unsigned)(((uintptr_t)ret >> 4) * 2654435761u) % CACHE;
    if (cache[h].key == ret)
        return cache[h].val;
    Dl_info di;
    int v = 0;
    if (dladdr(ret, &di) && di.dli_fname) {
        const char *list = getenv("TWB_VCLOCK_CALLERS");      /* comma separated substrings of library paths */
        if (!list)
            list = "libstdc++";
        char buf[512];
        strncpy(buf, list, sizeof buf - 1);
        buf[sizeof buf - 1] = 0;
        for (char *tok = strtok(buf, ","); tok; tok = strtok(NULL, ","))
            if (*tok && strstr(di.dli_fname, tok))
                v = 1;
    }
    cache[h].key = ret;
    cache[h].val = v;
    return v;
}

/* Does this call see the virtual clock? A loop that waits for the clock to move ("sleep until 1 ms have passed", a frame
 * limiter) never ends when the clock only moves at a swap: after 1000 reads in one frame every further read moves it 10 us. */
static int virtual_now(void *ret)
{
    if (!(step_ns && swap_thread_set && pthread_equal(pthread_self(), swap_thread) && game_caller(ret)))
        return 0;
    if (++reads_in_frame > 1000)
        virt_ns += 10000;
    return 1;
}

/* A sleep of the game's own thread takes virtual time as well (the sleep itself is real, so other threads keep running). */
static void virtual_sleep(void *ret, uint64_t ns)
{
    if (step_ns && swap_thread_set && pthread_equal(pthread_self(), swap_thread) && game_caller(ret))
        virt_ns += ns;
}

int usleep(useconds_t us)
{
    static int (*real)(useconds_t);
    if (!real)
        real = (int (*)(useconds_t))dlsym(RTLD_NEXT, "usleep");
    virtual_sleep(__builtin_return_address(0), (uint64_t)us * 1000ull);
    return real(us);
}

int nanosleep(const struct timespec *req, struct timespec *rem)
{
    static int (*real)(const struct timespec *, struct timespec *);
    if (!real)
        real = (int (*)(const struct timespec *, struct timespec *))dlsym(RTLD_NEXT, "nanosleep");
    if (req)
        virtual_sleep(__builtin_return_address(0), (uint64_t)req->tv_sec * 1000000000ull + (uint64_t)req->tv_nsec);
    return real(req, rem);
}

void SDL_Delay(unsigned int ms)
{
    static void (*real)(unsigned int);
    if (!real)
        real = (void (*)(unsigned int))dlsym(RTLD_NEXT, "SDL_Delay");
    virtual_sleep(__builtin_return_address(0), (uint64_t)ms * 1000000ull);
    real(ms);
}

static struct timespec add_ns(struct timespec b, uint64_t ns)
{
    uint64_t t = (uint64_t)b.tv_nsec + ns;
    b.tv_sec += (time_t)(t / 1000000000ull);
    b.tv_nsec = (long)(t % 1000000000ull);
    return b;
}

int clock_gettime(clockid_t clk, struct timespec *ts)
{
    if (!real_cgt)
        real_cgt = (int (*)(clockid_t, struct timespec *))dlsym(RTLD_NEXT, "clock_gettime");
    if (!virtual_now(__builtin_return_address(0)))
        return real_cgt(clk, ts);
    struct timespec *b;
    switch (clk) {
    case CLOCK_MONOTONIC: case CLOCK_MONOTONIC_RAW: case CLOCK_BOOTTIME: b = &base_mono; break;
    case CLOCK_MONOTONIC_COARSE: b = &base_mono_coarse; break;
    case CLOCK_REALTIME: b = &base_real; break;
    case CLOCK_REALTIME_COARSE: b = &base_real_coarse; break;
    default: return real_cgt(clk, ts);
    }
    *ts = add_ns(*b, virt_ns);
    return 0;
}

int gettimeofday(struct timeval *tv, void *tz)
{
    if (!real_gtod)
        real_gtod = (int (*)(struct timeval *, void *))dlsym(RTLD_NEXT, "gettimeofday");
    if (!virtual_now(__builtin_return_address(0)))
        return real_gtod(tv, tz);
    struct timespec t = add_ns(base_real, virt_ns);
    tv->tv_sec = t.tv_sec;
    tv->tv_usec = t.tv_nsec / 1000;
    return 0;
}

time_t time(time_t *out)
{
    if (!real_time)
        real_time = (time_t (*)(time_t *))dlsym(RTLD_NEXT, "time");
    void *ret = __builtin_return_address(0);
    if (fixed_time && game_caller(ret)) {
        /* a game that seeds its random numbers from time(): the same seed on every run, then the virtual seconds */
        time_t f = fixed_time + (time_t)((step_ns && swap_thread_set ? virt_ns : 0) / 1000000000ull);
        if (out)
            *out = f;
        return f;
    }
    if (!virtual_now(ret))
        return real_time(out);
    time_t s = add_ns(base_real, virt_ns).tv_sec;
    if (out)
        *out = s;
    return s;
}

/* std::chrono::steady_clock::now() / system_clock::now(): a game that bundles a library with a statically linked libstdc++
 * (SuperTuxKart: its OpenAL) gets these from that copy, whose clock_gettime calls come from the library, not from the game.
 * The symbols are interposed too (they return the int64 nanosecond count in rax). */
long long twb_steady_now(void) __asm__("_ZNSt6chrono3_V212steady_clock3nowEv");
long long twb_system_now(void) __asm__("_ZNSt6chrono3_V212system_clock3nowEv");

long long twb_steady_now(void)
{
    static long long (*real)(void);
    if (virtual_now(__builtin_return_address(0))) {
        struct timespec t = add_ns(base_mono, virt_ns);
        return (long long)t.tv_sec * 1000000000ll + t.tv_nsec;
    }
    if (!real)
        real = (long long (*)(void))dlsym(RTLD_NEXT, "_ZNSt6chrono3_V212steady_clock3nowEv");
    if (real)
        return real();
    struct timespec t;
    real_cgt(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000000000ll + t.tv_nsec;
}

long long twb_system_now(void)
{
    static long long (*real)(void);
    if (virtual_now(__builtin_return_address(0))) {
        struct timespec t = add_ns(base_real, virt_ns);
        return (long long)t.tv_sec * 1000000000ll + t.tv_nsec;
    }
    if (!real)
        real = (long long (*)(void))dlsym(RTLD_NEXT, "_ZNSt6chrono3_V212system_clock3nowEv");
    if (real)
        return real();
    struct timespec t;
    real_cgt(CLOCK_REALTIME, &t);
    return (long long)t.tv_sec * 1000000000ll + t.tv_nsec;
}

/* SDL's own tick counters (Cube2 / Red Eclipse read time through SDL_GetTicks): interposed for the game's callers. The bases are
 * taken from the real functions at the first swap. */
static uint64_t base_ticks_ms, base_perf;
static int bases_set;
static uint64_t (*real_ticks64)(void);
static unsigned (*real_ticks)(void);
static uint64_t (*real_perf)(void);
static uint64_t (*real_perf_freq)(void);

static void set_sdl_bases(void)
{
    real_ticks64 = (uint64_t (*)(void))dlsym(RTLD_NEXT, "SDL_GetTicks64");
    real_ticks = (unsigned (*)(void))dlsym(RTLD_NEXT, "SDL_GetTicks");
    real_perf = (uint64_t (*)(void))dlsym(RTLD_NEXT, "SDL_GetPerformanceCounter");
    real_perf_freq = (uint64_t (*)(void))dlsym(RTLD_NEXT, "SDL_GetPerformanceFrequency");
    if (real_ticks64)
        base_ticks_ms = real_ticks64();
    else if (real_ticks)
        base_ticks_ms = real_ticks();
    if (real_perf)
        base_perf = real_perf();
    bases_set = 1;
}

unsigned SDL_GetTicks(void)
{
    if (!real_ticks)
        real_ticks = (unsigned (*)(void))dlsym(RTLD_NEXT, "SDL_GetTicks");
    if (bases_set && virtual_now(__builtin_return_address(0)))
        return (unsigned)(base_ticks_ms + virt_ns / 1000000ull);
    return real_ticks();
}

uint64_t SDL_GetTicks64(void)
{
    if (!real_ticks64)
        real_ticks64 = (uint64_t (*)(void))dlsym(RTLD_NEXT, "SDL_GetTicks64");
    if (bases_set && virtual_now(__builtin_return_address(0)))
        return base_ticks_ms + virt_ns / 1000000ull;
    return real_ticks64 ? real_ticks64() : 0;
}

uint64_t SDL_GetPerformanceCounter(void)
{
    if (!real_perf)
        real_perf = (uint64_t (*)(void))dlsym(RTLD_NEXT, "SDL_GetPerformanceCounter");
    if (bases_set && real_perf_freq && virtual_now(__builtin_return_address(0)))
        return base_perf + (uint64_t)((double)virt_ns * (double)real_perf_freq() / 1e9);
    return real_perf();
}

static void frame_done(void)
{
    if (!step_ns)
        return;
    if (!swap_thread_set) {
        real_cgt(CLOCK_MONOTONIC, &base_mono);   /* MONOTONIC_RAW and BOOTTIME are mapped onto the same base */
        real_cgt(CLOCK_MONOTONIC_COARSE, &base_mono_coarse);
        real_cgt(CLOCK_REALTIME, &base_real);
        real_cgt(CLOCK_REALTIME_COARSE, &base_real_coarse);
        if (fixed_time) {                         /* the game's wall clock starts at the same second on every run */
            base_real.tv_sec = base_real_coarse.tv_sec = fixed_time;
            base_real.tv_nsec = base_real_coarse.tv_nsec = 0;
        }
        set_sdl_bases();
        swap_thread = pthread_self();
        __sync_synchronize();
        swap_thread_set = 1;
        return;
    }
    nswaps++;
    reads_in_frame = 0;
    /* one step per frame, but never more than SLACK ahead of the real time: a virtual clock that runs ahead (loading screens
     * swap far faster than the step) would make every timeout the game computes from it (condition variable deadlines) far
     * too long. The slack lets frames that are faster than the step run without the clamp touching the clock. */
    struct timespec now;
    real_cgt(CLOCK_MONOTONIC, &now);
    uint64_t real_el = (uint64_t)(now.tv_sec - base_mono.tv_sec) * 1000000000ull + (uint64_t)now.tv_nsec - (uint64_t)base_mono.tv_nsec;
    uint64_t v = virt_ns + step_ns;
    virt_ns = v > real_el + SLACK_NS ? real_el + SLACK_NS : v;
}

void SDL_GL_SwapWindow(void *window)
{
    static void (*real)(void *);
    if (!real)
        real = (void (*)(void *))dlsym(RTLD_NEXT, "SDL_GL_SwapWindow");
    if (in_swap) { real(window); return; }
    in_swap = 1;
    real(window);
    frame_done();
    in_swap = 0;
}

void glXSwapBuffers(void *dpy, unsigned long drawable)
{
    static void (*real)(void *, unsigned long);
    if (!real)
        real = (void (*)(void *, unsigned long))dlsym(RTLD_NEXT, "glXSwapBuffers");
    if (in_swap) { real(dpy, drawable); return; }
    in_swap = 1;
    real(dpy, drawable);
    frame_done();
    in_swap = 0;
}

unsigned int eglSwapBuffers(void *dpy, void *surface)
{
    static unsigned int (*real)(void *, void *);
    if (!real)
        real = (unsigned int (*)(void *, void *))dlsym(RTLD_NEXT, "eglSwapBuffers");
    if (in_swap)
        return real(dpy, surface);
    in_swap = 1;
    unsigned int r = real(dpy, surface);
    frame_done();
    in_swap = 0;
    return r;
}
