/* twilight_context_create_attribs: defaults, framebuffer configuration, ES profile, rejections, sharing.
 * Each test creates its own contexts, so this file has its own main (CHECK_NO_MAIN). */
#define CHECK_NO_MAIN
#include "check.h"

#ifndef GL_VERSION
#define GL_VERSION 0x1F02
#endif
#define GL_FRAMEBUFFER 0x8D40
#define GL_BACK_LEFT 0x0402
#define GL_DEPTH 0x1801
#define GL_STENCIL 0x1802
#define GL_FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE 0x8215
#define GL_FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE 0x8216
#define GL_FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE 0x8217
#define GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE 0x8CD0
#define GL_RGB8_ 0x8051

const GLubyte *glGetString(GLenum);
void glGetFramebufferAttachmentParameteriv(GLenum, GLenum, GLenum, GLint *);

static int bits(GLenum attachment, GLenum pname) {
    GLint v = -1;
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, attachment, pname, &v);
    while (glGetError() != GL_NO_ERROR) {}
    return v;
}

static uint32_t make(const int32_t *attribs) {
    uint32_t c = twilight_context_create_attribs(attribs);
    if (c) twilight_make_current(c);
    return c;
}

static void drop(uint32_t c) {
    glFinish();
    twilight_make_current(0);
    twilight_context_destroy(c);
}

static void last_error(char *dst, int cap) { twilight_last_error(dst, cap); }

TEST(defaults) {
    uint32_t c = make(NULL);
    REQUIRE(c != 0);
    const char *v = (const char *)glGetString(GL_VERSION);
    CHECK(v && strncmp(v, "4.6", 3) == 0);
    CHECK(bits(GL_BACK_LEFT, GL_FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE) == 8);
    CHECK(bits(GL_DEPTH, GL_FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE) > 0);
    CHECK(bits(GL_STENCIL, GL_FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE) > 0);
    drop(c);
}

TEST(no_depth_stencil_alpha) {
    const int32_t a[] = {TWILIGHT_ATTR_WIDTH, 32, TWILIGHT_ATTR_HEIGHT, 16, TWILIGHT_ATTR_ALPHA, 0,
                         TWILIGHT_ATTR_DEPTH, 0, TWILIGHT_ATTR_STENCIL, 0, 0};
    uint32_t c = make(a);
    REQUIRE(c != 0);
    CHECK(bits(GL_BACK_LEFT, GL_FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE) == 0);
    CHECK(bits(GL_DEPTH, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE) == 0); /* GL_NONE: no depth buffer */
    CHECK(bits(GL_STENCIL, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE) == 0);
    drop(c);
}

TEST(rgb8_color_format_and_flags) {
    const int32_t a[] = {TWILIGHT_ATTR_COLOR_FORMAT, GL_RGB8_, TWILIGHT_ATTR_DOUBLE_BUFFER, 1,
                         TWILIGHT_ATTR_ROBUST_ACCESS, 1, TWILIGHT_ATTR_LOSE_CONTEXT_ON_RESET, 1, 0};
    uint32_t c = make(a);
    REQUIRE(c != 0);
    CHECK(bits(GL_BACK_LEFT, GL_FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE) == 0);
    drop(c);
}

TEST(es_profile_version) {
    const int32_t a[] = {TWILIGHT_ATTR_PROFILE, TWILIGHT_PROFILE_ES, TWILIGHT_ATTR_MAJOR, 3, TWILIGHT_ATTR_MINOR, 2, 0};
    uint32_t c = make(a);
    REQUIRE(c != 0);
    const char *v = (const char *)glGetString(GL_VERSION);
    CHECK(v && strstr(v, "OpenGL ES 3.2") != NULL);
    drop(c);
}

TEST(rejections) {
    char err[256];
    const int32_t unknown[] = {999, 1, 0};
    CHECK(twilight_context_create_attribs(unknown) == 0);
    last_error(err, sizeof err);
    CHECK(strstr(err, "unknown") != NULL);
    const int32_t negative[] = {TWILIGHT_ATTR_WIDTH, -5, 0};
    CHECK(twilight_context_create_attribs(negative) == 0);
    const int32_t badprofile[] = {TWILIGHT_ATTR_PROFILE, 9, 0};
    CHECK(twilight_context_create_attribs(badprofile) == 0);
    const int32_t fmt[] = {TWILIGHT_ATTR_COLOR_FORMAT, 0x1234, 0};
    CHECK(twilight_context_create_attribs(fmt) == 0);
    last_error(err, sizeof err);
    CHECK(strstr(err, "color format") != NULL);
}

TEST(multisample_stereo_and_float_formats_are_supported) {
    const int32_t ms[] = {TWILIGHT_ATTR_SAMPLES, 4, 0};
    uint32_t c = make(ms);
    CHECK(c != 0);
    if (c) drop(c);
    const int32_t stereo[] = {TWILIGHT_ATTR_STEREO, 1, TWILIGHT_ATTR_DOUBLE_BUFFER, 1, 0};
    c = make(stereo);
    CHECK(c != 0);
    if (c) drop(c);
    const int32_t fmt[] = {TWILIGHT_ATTR_COLOR_FORMAT, 0x881A /* GL_RGBA16F */, TWILIGHT_ATTR_PRESERVE_DRAWING_BUFFER, 0, 0};
    c = make(fmt);
    CHECK(c != 0);
    if (c) drop(c);
}

TEST(share_handle) {
    uint32_t a = make(NULL);
    REQUIRE(a != 0);
    const int32_t s[] = {TWILIGHT_ATTR_SHARE, (int32_t)a, 0};
    uint32_t b = twilight_context_create_attribs(s);
    CHECK(b != 0 && b != a);
    const int32_t bad[] = {TWILIGHT_ATTR_SHARE, 123456, 0};
    CHECK(twilight_context_create_attribs(bad) == 0);
    if (b) twilight_context_destroy(b);
    drop(a);
}

int main(int argc, char **argv) {
    char err[512];
    if (!twilight_init()) {
        twilight_last_error(err, sizeof err);
        printf("FAIL init: %s\n", err);
        return 2;
    }
    const char *filter = argc > 1 ? argv[1] : NULL;
    int passed = 0, failed = 0;
    for (int i = 0; i < g_ntests; i++) {
        if (filter && !strstr(g_tests[i].name, filter)) continue;
        g_test_failures = 0;
        g_current = g_tests[i].name;
        g_tests[i].fn();
        if (g_test_failures) { printf("FAIL %s\n", g_current); failed++; }
        else { printf("PASS %s\n", g_current); passed++; }
        fflush(stdout);
    }
    printf("SUMMARY %s: %d passed, %d failed\n", argv[0], passed, failed);
    return failed != 0;
}
