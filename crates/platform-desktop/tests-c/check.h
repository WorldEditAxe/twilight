/* Tiny test framework for the desktop libGL.so.1 C tests.
 *
 * A test file includes this header, defines tests with TEST(name) { ... } and nothing else: the header provides
 * main(), which brings the headless context up (CTX_W x CTX_H default framebuffer), runs every test registered in
 * the file in definition order, prints PASS/FAIL per test and a summary, and exits nonzero on any failure.
 * To add an area, drop a new .c file next to the others; run.sh compiles every *.c here.
 *
 * Within a test: CHECK* record a failure and go on; REQUIRE* record it and return from the test.
 * Each test starts with an empty GL error queue (leftover errors are reported as a failure of the previous test).
 */
#ifndef CHECK_H
#define CHECK_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gl_decl.h"
#include "../include/twilight.h"

#define CTX_W 64
#define CTX_H 64

typedef void (*test_fn)(void);
typedef struct { const char *name; test_fn fn; } test_entry;
#define MAX_TESTS 512
static test_entry g_tests[MAX_TESTS];
static int g_ntests;
static int g_test_failures; /* failed checks of the running test */
static const char *g_current;

#define TEST(fn_name)                                                                              \
    static void fn_name(void);                                                                     \
    __attribute__((constructor)) static void register_##fn_name(void) {                            \
        g_tests[g_ntests].name = #fn_name;                                                         \
        g_tests[g_ntests++].fn = fn_name;                                                          \
    }                                                                                              \
    static void fn_name(void)

__attribute__((unused)) static void check_fail(const char *file, int line, const char *what) {
    if (g_test_failures < 40) printf("      %s:%d: %s\n", file, line, what);
    else if (g_test_failures == 40) printf("      ... more failures suppressed\n");
    g_test_failures++;
}

#define CHECK(cond)                                                                                \
    do { if (!(cond)) check_fail(__FILE__, __LINE__, "CHECK(" #cond ")"); } while (0)
#define REQUIRE(cond)                                                                              \
    do { if (!(cond)) { check_fail(__FILE__, __LINE__, "REQUIRE(" #cond ")"); return; } } while (0)

/* Failure with a printf-formatted message. */
#define FAILF(...)                                                                                 \
    do { char m_[256]; snprintf(m_, sizeof m_, __VA_ARGS__); check_fail(__FILE__, __LINE__, m_); } while (0)

#define CHECK_EQ_INT(actual, expected)                                                             \
    do {                                                                                           \
        long long a_ = (long long)(actual), e_ = (long long)(expected);                            \
        if (a_ != e_) FAILF(#actual " = %lld (0x%llx), expected %lld (0x%llx)", a_, a_, e_, e_);   \
    } while (0)

/* Pops the error queue and compares with the expected code (GL_NO_ERROR for none); drains the queue. */
__attribute__((unused)) static const char *gl_error_name(GLenum e) {
    switch (e) {
    case GL_NO_ERROR: return "GL_NO_ERROR";
    case GL_INVALID_ENUM: return "GL_INVALID_ENUM";
    case GL_INVALID_VALUE: return "GL_INVALID_VALUE";
    case GL_INVALID_OPERATION: return "GL_INVALID_OPERATION";
    case GL_OUT_OF_MEMORY: return "GL_OUT_OF_MEMORY";
    case GL_INVALID_FRAMEBUFFER_OPERATION: return "GL_INVALID_FRAMEBUFFER_OPERATION";
    case GL_CONTEXT_LOST: return "GL_CONTEXT_LOST";
    default: return "(other)";
    }
}
__attribute__((unused)) static void check_gl_error(const char *file, int line, GLenum expected, const char *expr) {
    GLenum got = glGetError();
    for (int i = 0; i < 16 && glGetError() != GL_NO_ERROR; i++) {}
    if (got != expected) {
        char m[300];
        snprintf(m, sizeof m, "%s: GL error %s (0x%x), expected %s", expr, gl_error_name(got), got, gl_error_name(expected));
        check_fail(file, line, m);
    }
}
/* CHECK_GL_ERROR(GL_INVALID_VALUE): the error generated since the last check. CHECK_GL_OK(): none. */
#define CHECK_GL_ERROR(code) check_gl_error(__FILE__, __LINE__, (code), #code)
#define CHECK_GL_OK() check_gl_error(__FILE__, __LINE__, GL_NO_ERROR, "no error")
/* Evaluates the statement, then checks the error it generated. */
#define EXPECT_ERROR(code, stmt) do { stmt; check_gl_error(__FILE__, __LINE__, (code), #stmt); } while (0)

/* Byte-array comparison with the first differing index in the message. */
__attribute__((unused)) static int check_bytes(const char *file, int line, const void *actual, const void *expected, size_t n, const char *what) {
    const unsigned char *a = actual, *e = expected;
    for (size_t i = 0; i < n; i++)
        if (a[i] != e[i]) {
            char m[300];
            snprintf(m, sizeof m, "%s: byte %zu is 0x%02x, expected 0x%02x (of %zu)", what, i, a[i], e[i], n);
            check_fail(file, line, m);
            return 0;
        }
    return 1;
}
#define CHECK_BYTES(actual, expected, n) check_bytes(__FILE__, __LINE__, (actual), (expected), (n), #actual)

/* Prints the KHR_debug message log (WebGPU validation errors arrive there): call after the commands under test. */
__attribute__((unused)) static void dump_debug_log(const char *what) {
    extern GLuint glGetDebugMessageLog(GLuint, GLsizei, GLenum *, GLenum *, GLuint *, GLenum *, GLsizei *, char *);
    extern void glEnable(GLenum);
    glEnable(0x92E0);
    GLenum src[8], type[8], sev[8]; GLuint id[8]; GLsizei len[8]; char buf[8 * 512];
    GLuint n = glGetDebugMessageLog(8, sizeof buf, src, type, id, sev, len, buf);
    size_t off = 0;
    for (GLuint i = 0; i < n; i++) { printf("      [debug %s] %.300s\n", what, buf + off); off += (size_t)len[i]; }
}

#ifndef CHECK_NO_MAIN
int main(int argc, char **argv) {
    char err[512];
    if (!twilight_init()) {
        twilight_last_error(err, sizeof err);
        printf("FAIL init: %s\n", err);
        return 2;
    }
    uint32_t ctx = twilight_context_create(CTX_W, CTX_H, TWILIGHT_PROFILE_CORE, 4, 6, 0, 0);
    if (!ctx) {
        twilight_last_error(err, sizeof err);
        printf("FAIL context_create: %s\n", err);
        return 2;
    }
    if (!twilight_make_current(ctx)) { printf("FAIL make_current\n"); return 2; }
    { extern void glEnable(GLenum); glEnable(0x92E0); } /* GL_DEBUG_OUTPUT: validation errors go to the message log */
    const char *filter = argc > 1 ? argv[1] : NULL; /* optional substring filter on test names */
    int passed = 0, failed = 0;
    for (int i = 0; i < g_ntests; i++) {
        if (filter && !strstr(g_tests[i].name, filter)) continue;
        while (glGetError() != GL_NO_ERROR) {}
        g_test_failures = 0;
        g_current = g_tests[i].name;
        g_tests[i].fn();
        GLenum e = glGetError();
        if (e != GL_NO_ERROR) FAILF("test left GL error %s (0x%x) pending", gl_error_name(e), e);
        if (g_test_failures) { printf("FAIL %s\n", g_current); failed++; }
        else { printf("PASS %s\n", g_current); passed++; }
        fflush(stdout);
    }
    printf("SUMMARY %s: %d passed, %d failed\n", argv[0], passed, failed);
    glFinish();
    twilight_make_current(0);
    twilight_context_destroy(ctx);
    return failed != 0;
}
#endif

#endif
