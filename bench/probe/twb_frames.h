/* The frame recorder both probes share (included, not linked: each library has its own copy).
 *
 * Environment (set by twb):
 *   TWB_OUT      path prefix of the outputs: <prefix>.frames  <prefix>.json  <prefix>.ppm
 *   TWB_WARMUP   frames before the measured ones (default 120)
 *   TWB_FRAMES   measured frames (default 600)
 *   TWB_SHOT     0-based index of the frame whose picture is saved (default WARMUP + FRAMES / 2)
 *   TWB_EXIT     1 (default): _exit(0) once the measured frames are in; 0: keep running
 *   TWB_VERBOSE  1: a line on stderr per 100 frames and for the events of the probe
 *   TWILIGHT_PROFILE_GATE  path of a file that exists while the measured frames run (Twilight's sampling profiler records only
 *                then; twb profile sets it)
 *
 * The recorder keeps one CLOCK_MONOTONIC timestamp (ns) per presented frame, taken when the swap / present call returned.
 * A run is WARMUP + FRAMES + 1 stamps: the measured frame times are the FRAMES differences after the WARMUP-th stamp.
 */
#ifndef TWB_FRAMES_H
#define TWB_FRAMES_H

#define _GNU_SOURCE
#include <dirent.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

struct twb_rec {
    uint64_t *stamp;
    size_t count, total;
    long warmup, frames, shot;
    int exit_after, verbose, shot_done, inited;
    char out[480];
    char api[8];
    char renderer[256];
    char shot_file[512];
    int shot_w, shot_h;
    uint64_t first_ns;
};

static struct twb_rec twb;

/* Drains the API's queue (glFinish / vkDeviceWaitIdle): called before the stamps that open and close the measured window, so
 * frames queued ahead of the display are not counted as done (set by the probes). */
static void (*twb_sync)(void);

static uint64_t twb_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static long twb_env_long(const char *name, long def)
{
    const char *v = getenv(name);
    return v && *v ? strtol(v, NULL, 10) : def;
}

static void twb_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void twb_log(const char *fmt, ...)
{
    if (!twb.verbose)
        return;
    va_list ap;
    va_start(ap, fmt);
    fputs("[twb] ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
}

static void twb_init(const char *api)
{
    if (twb.inited)
        return;
    twb.inited = 1;
    const char *out = getenv("TWB_OUT");
    snprintf(twb.out, sizeof twb.out, "%s", out && *out ? out : "/tmp/twb-run");
    snprintf(twb.api, sizeof twb.api, "%s", api);
    twb.warmup = twb_env_long("TWB_WARMUP", 120);
    twb.frames = twb_env_long("TWB_FRAMES", 600);
    twb.shot = twb_env_long("TWB_SHOT", twb.warmup + twb.frames / 2);
    twb.exit_after = (int)twb_env_long("TWB_EXIT", 1);
    twb.verbose = (int)twb_env_long("TWB_VERBOSE", 0);
    twb.total = (size_t)(twb.warmup + twb.frames + 1);
    twb.stamp = calloc(twb.total + 1, sizeof(uint64_t));
}

/* CPU seconds (user, system) of this process and of its direct children (the GPU helper of Twilight's GL). */
static void twb_cpu(double *self_s, double *kids_s)
{
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    *self_s = ru.ru_utime.tv_sec + ru.ru_utime.tv_usec * 1e-6 + ru.ru_stime.tv_sec + ru.ru_stime.tv_usec * 1e-6;
    *kids_s = 0;
    long tck = sysconf(_SC_CLK_TCK);
    pid_t me = getpid();
    DIR *d = opendir("/proc");
    if (!d)
        return;
    struct dirent *e;
    while ((e = readdir(d))) {
        if (e->d_name[0] < '1' || e->d_name[0] > '9')
            continue;
        char path[320], buf[1024];
        snprintf(path, sizeof path, "/proc/%s/stat", e->d_name);
        int fd = open(path, O_RDONLY);
        if (fd < 0)
            continue;
        ssize_t n = read(fd, buf, sizeof buf - 1);
        close(fd);
        if (n <= 0)
            continue;
        buf[n] = 0;
        char *p = strrchr(buf, ')');
        if (!p)
            continue;
        int ppid;
        unsigned long ut, st;
        /* state ppid pgrp session tty tpgid flags minflt cminflt majflt cmajflt utime stime */
        if (sscanf(p + 2, "%*c %d %*d %*d %*d %*d %*u %*u %*u %*u %*u %lu %lu", &ppid, &ut, &st) == 3 && ppid == me)
            *kids_s += (double)(ut + st) / (double)tck;
    }
    closedir(d);
}

static void twb_gate(int open_it)
{
    const char *g = getenv("TWILIGHT_PROFILE_GATE");
    if (!g || !*g)
        return;
    if (open_it) {
        int fd = open(g, O_WRONLY | O_CREAT, 0644);
        if (fd >= 0)
            close(fd);
    } else {
        unlink(g);
    }
}

static void twb_finish(int ended)
{
    twb_gate(0);
    char path[600];
    snprintf(path, sizeof path, "%s.frames", twb.out);
    FILE *f = fopen(path, "wb");
    if (f) {
        fwrite(twb.stamp, sizeof(uint64_t), twb.count, f);
        fclose(f);
    }
    double self_s, kids_s;
    twb_cpu(&self_s, &kids_s);
    long rss_kb = 0;
    FILE *st = fopen("/proc/self/status", "r");
    if (st) {
        char line[256];
        while (fgets(line, sizeof line, st))
            if (sscanf(line, "VmHWM: %ld kB", &rss_kb) == 1)
                break;
        fclose(st);
    }
    snprintf(path, sizeof path, "%s.json", twb.out);
    f = fopen(path, "w");
    if (f) {
        fprintf(f,
                "{\"api\":\"%s\",\"count\":%zu,\"warmup\":%ld,\"frames\":%ld,\"ended\":%d,\"first_ns\":%llu,"
                "\"cpu_self_s\":%.3f,\"cpu_children_s\":%.3f,\"rss_kb\":%ld,\"shot\":%s%s%s,\"shot_w\":%d,\"shot_h\":%d,"
                "\"renderer\":\"%s\"}\n",
                twb.api, twb.count, twb.warmup, twb.frames, ended, (unsigned long long)twb.first_ns, self_s, kids_s, rss_kb,
                twb.shot_file[0] ? "\"" : "null", twb.shot_file, twb.shot_file[0] ? "\"" : "", twb.shot_w, twb.shot_h,
                twb.renderer);
        fclose(f);
    }
}

/* A frame was presented (call after the swap / present returned). Returns after recording; ends the process when done. */
static void twb_frame_done(void)
{
    if (!twb.inited || twb.count >= twb.total)
        return;
    if (twb_sync && (twb.count == (size_t)twb.warmup || twb.count + 1 == twb.total))
        twb_sync();
    uint64_t t = twb_now();
    if (twb.count == (size_t)twb.warmup)
        twb_gate(1);
    if (twb.count == 0)
        twb.first_ns = t;
    twb.stamp[twb.count++] = t;
    if (twb.verbose && twb.count % 100 == 0)
        twb_log("frame %zu of %zu", twb.count, twb.total);
    if (twb.count == twb.total) {
        twb_finish(1);
        if (twb.exit_after) {
            twb_log("done, exiting");
            _exit(0);
        }
    }
}

/* Whether the picture should be taken before presenting the next frame. */
static int twb_shot_due(void)
{
    return twb.inited && !twb.shot_done && (long)twb.count >= twb.shot;
}

/* Saves tightly packed RGB (top row first) as P6; remembers the file. */
static void twb_save_ppm(const uint8_t *rgb, int w, int h)
{
    snprintf(twb.shot_file, sizeof twb.shot_file, "%s.ppm", twb.out);
    FILE *f = fopen(twb.shot_file, "wb");
    if (!f) {
        twb.shot_file[0] = 0;
        return;
    }
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    fwrite(rgb, 3, (size_t)w * (size_t)h, f);
    fclose(f);
    twb.shot_w = w;
    twb.shot_h = h;
    twb.shot_done = 1;
    twb_log("picture %dx%d saved", w, h);
}

#endif
