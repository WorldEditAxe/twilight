/* Display lists on the compatibility profile of the desktop libGL.so.1 (Dawn). */
#define CHECK_NO_MAIN
#include "check.h"

static void pixel(int x, int y, unsigned char out[4]) {
    glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, out);
}

static int is_color(int x, int y, int r, int g, int b, int a) {
    unsigned char p[4];
    pixel(x, y, p);
    if (p[0] != r || p[1] != g || p[2] != b || p[3] != a) {
        FAILF("pixel (%d,%d) = %d,%d,%d,%d, expected %d,%d,%d,%d", x, y, p[0], p[1], p[2], p[3], r, g, b, a);
        return 0;
    }
    return 1;
}

TEST(clear_in_a_list) {
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    GLuint l = glGenLists(1);
    REQUIRE(l != 0);
    glNewList(l, GL_COMPILE);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glEndList();
    CHECK_GL_OK();
    /* GL_COMPILE: nothing executed. */
    is_color(10, 10, 0, 0, 0, 255);
    glCallList(l);
    is_color(10, 10, 255, 0, 0, 255);
    CHECK_GL_OK();
    glDeleteLists(l, 1);
    CHECK(!glIsList(l));
}

TEST(compile_and_execute) {
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glNewList(7, GL_COMPILE_AND_EXECUTE);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glEndList();
    is_color(5, 5, 0, 0, 255, 255);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    is_color(5, 5, 0, 0, 0, 255);
    glCallList(7);
    is_color(5, 5, 0, 0, 255, 255);
    CHECK_GL_OK();
}

TEST(scissor_list) {
    glDisable(GL_SCISSOR_TEST);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glNewList(1, GL_COMPILE);
    glScissor(0, 0, 8, 8);
    glEnable(GL_SCISSOR_TEST);
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glEndList();
    glCallList(1);
    is_color(2, 2, 0, 255, 0, 255);
    is_color(20, 20, 0, 0, 0, 255);
    glDisable(GL_SCISSOR_TEST);
    CHECK_GL_OK();
}

TEST(nested_lists_and_base) {
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glNewList(21, GL_COMPILE);
    glClearColor(1, 1, 0, 1);
    glEndList();
    glNewList(22, GL_COMPILE);
    glCallList(21);
    glClear(GL_COLOR_BUFFER_BIT);
    glEndList();
    glListBase(20);
    unsigned char names[1] = {2};
    glCallLists(1, GL_UNSIGNED_BYTE, names);
    is_color(30, 30, 255, 255, 0, 255);
    glListBase(0);
    CHECK_GL_OK();
}

TEST(list_errors) {
    EXPECT_ERROR(GL_INVALID_VALUE, glNewList(0, GL_COMPILE));
    EXPECT_ERROR(GL_INVALID_OPERATION, glEndList());
    glNewList(3, GL_COMPILE);
    EXPECT_ERROR(GL_INVALID_OPERATION, glNewList(4, GL_COMPILE));
    glEndList();
    CHECK_GL_OK();
}

int main(int argc, char **argv) {
    char err[512];
    if (!twilight_init()) {
        twilight_last_error(err, sizeof err);
        printf("FAIL init: %s\n", err);
        return 2;
    }
    uint32_t ctx = twilight_context_create(CTX_W, CTX_H, TWILIGHT_PROFILE_COMPAT, 4, 6, 0, 0);
    if (!ctx) {
        twilight_last_error(err, sizeof err);
        printf("FAIL context_create: %s\n", err);
        return 2;
    }
    if (!twilight_make_current(ctx)) { printf("FAIL make_current\n"); return 2; }
    const char *filter = argc > 1 ? argv[1] : NULL;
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
