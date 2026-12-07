/* Smoke test of the desktop libGL.so.1: link with -L<dir> -lGL. Prints "ok ..." / "FAIL ..." per check. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "../include/twilight.h"

typedef unsigned int GLenum, GLuint, GLbitfield;
typedef int GLint, GLsizei;
typedef float GLfloat;
typedef unsigned char GLubyte;
#define GL_NO_ERROR 0
#define GL_INVALID_OPERATION 0x0502
#define GL_COLOR_BUFFER_BIT 0x4000
#define GL_SCISSOR_TEST 0x0C11
#define GL_VIEWPORT 0x0BA2
#define GL_COLOR_CLEAR_VALUE 0x0C22
#define GL_VENDOR 0x1F00
#define GL_RENDERER 0x1F01
#define GL_VERSION 0x1F02
#define GL_SHADING_LANGUAGE_VERSION 0x8B8C
#define GL_RGBA 0x1908
#define GL_UNSIGNED_BYTE 0x1401
#define GL_ARRAY_BUFFER 0x8892

GLenum glGetError(void);
const GLubyte *glGetString(GLenum);
void glClearColor(GLfloat, GLfloat, GLfloat, GLfloat);
void glClear(GLbitfield);
void glReadPixels(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void *);
void glEnable(GLenum);
void glScissor(GLint, GLint, GLsizei, GLsizei);
void glGetIntegerv(GLenum, GLint *);
void glGetFloatv(GLenum, GLfloat *);
void glResizeBuffersMESA(void);
void glFinish(void);

static int failures;
#define CHECK(cond, ...) do { if (cond) { printf("ok   "); } else { printf("FAIL "); failures++; } printf(__VA_ARGS__); printf("\n"); } while (0)

static int near(int a, int b) { return abs(a - b) <= 1; }

int main(void) {
    char err[512];
    if (!twilight_init()) {
        twilight_last_error(err, sizeof err);
        printf("FAIL init: %s\n", err);
        return 1;
    }
    uint32_t ctx = twilight_context_create(16, 16, 0, 4, 6, 0, 0);
    if (!ctx) {
        twilight_last_error(err, sizeof err);
        printf("FAIL context_create: %s\n", err);
        return 1;
    }
    CHECK(twilight_make_current(ctx) == 1, "make_current");
    CHECK(glGetError() == GL_NO_ERROR, "glGetError == 0 on a fresh context");
    const GLenum names[4] = {GL_VENDOR, GL_RENDERER, GL_VERSION, GL_SHADING_LANGUAGE_VERSION};
    const char *labels[4] = {"GL_VENDOR", "GL_RENDERER", "GL_VERSION", "GL_SHADING_LANGUAGE_VERSION"};
    for (int i = 0; i < 4; i++) {
        const char *s = (const char *)glGetString(names[i]);
        CHECK(s && *s, "%s = %s", labels[i], s ? s : "(null)");
    }

    unsigned char px[16 * 16 * 4];
    glClearColor(0.25f, 0.5f, 0.75f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    memset(px, 0, sizeof px);
    glReadPixels(0, 0, 16, 16, GL_RGBA, GL_UNSIGNED_BYTE, px);
    int bad = 0;
    for (int i = 0; i < 256; i++)
        if (!near(px[i * 4], 64) || !near(px[i * 4 + 1], 128) || !near(px[i * 4 + 2], 191) || !near(px[i * 4 + 3], 255)) bad++;
    CHECK(bad == 0 && glGetError() == GL_NO_ERROR, "clear + full readback is {64,128,191,255} (%d bad pixels)", bad);

    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 8, 8);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    memset(px, 0, sizeof px);
    glReadPixels(0, 0, 16, 16, GL_RGBA, GL_UNSIGNED_BYTE, px);
    bad = 0;
    for (int y = 0; y < 16; y++)
        for (int x = 0; x < 16; x++) {
            const unsigned char *p = px + (y * 16 + x) * 4;
            int in = x < 8 && y < 8;
            int ok = in ? (near(p[0], 255) && near(p[1], 0) && near(p[2], 0) && near(p[3], 255))
                        : (near(p[0], 64) && near(p[1], 128) && near(p[2], 191) && near(p[3], 255));
            if (!ok) bad++;
        }
    CHECK(bad == 0, "scissored clear: lower-left 8x8 red, rest unchanged (%d bad pixels)", bad);

    GLint vp[4] = {-1, -1, -1, -1};
    glGetIntegerv(GL_VIEWPORT, vp);
    CHECK(vp[0] == 0 && vp[1] == 0 && vp[2] == 16 && vp[3] == 16, "GL_VIEWPORT = {%d,%d,%d,%d}", vp[0], vp[1], vp[2], vp[3]);
    GLfloat cc[4] = {-1, -1, -1, -1};
    glGetFloatv(GL_COLOR_CLEAR_VALUE, cc);
    CHECK(cc[0] == 1 && cc[1] == 0 && cc[2] == 0 && cc[3] == 1, "GL_COLOR_CLEAR_VALUE = {%g,%g,%g,%g}", cc[0], cc[1], cc[2], cc[3]);

    glResizeBuffersMESA(); /* a command the engine does not implement */
    GLenum e = glGetError();
    CHECK(e == GL_INVALID_OPERATION, "unimplemented glResizeBuffersMESA -> GL_INVALID_OPERATION (got 0x%x)", e);
    CHECK(twilight_unimplemented_count() >= 1, "unimplemented_count = %u", twilight_unimplemented_count());
    CHECK(twilight_get_proc_address("glClear") == (void *)glClear, "get_proc_address(glClear) matches the symbol");

    glFinish();
    CHECK(glGetError() == GL_NO_ERROR, "glFinish");
    CHECK(twilight_make_current(0) == 1, "release current");
    CHECK(twilight_context_destroy(ctx) == 1, "context_destroy");
    printf(failures ? "SMOKE FAILED (%d)\n" : "SMOKE PASSED\n", failures);
    return failures != 0;
}
