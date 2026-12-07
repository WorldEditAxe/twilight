/* The default framebuffer: configurations (color formats, multisampling, double buffering, stereo), front / back /
 * left / right buffer selection, swaps, and surfaces (shared drawables, BGRA pixel read / write).
 * Each test creates its own contexts, so this file has its own main (CHECK_NO_MAIN). */
#define CHECK_NO_MAIN
#include "check.h"

#define GL_FRAMEBUFFER 0x8D40
#define GL_FRONT_LEFT 0x0400
#define GL_FRONT_RIGHT 0x0401
#define GL_BACK_LEFT 0x0402
#define GL_BACK_RIGHT 0x0403
#define GL_FRONT 0x0404
#define GL_BACK 0x0405
#define GL_LEFT 0x0406
#define GL_RIGHT 0x0407
#define GL_FRONT_AND_BACK 0x0408
#define GL_DOUBLEBUFFER 0x0C32
#define GL_STEREO 0x0C33
#define GL_SAMPLE_BUFFERS 0x80A8
#define GL_FRAMEBUFFER_ATTACHMENT_RED_SIZE 0x8212
#define GL_FRAMEBUFFER_ATTACHMENT_GREEN_SIZE 0x8213
#define GL_FRAMEBUFFER_ATTACHMENT_BLUE_SIZE 0x8214
#define GL_FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE 0x8215
#define GL_FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE 0x8211
#define GL_FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING 0x8210
#define GL_RGB565_ 0x8D62
#define GL_RGB10_A2_ 0x8059
#define GL_RGBA16F_ 0x881A
#define GL_SRGB8_ALPHA8_ 0x8C43
#define GL_SRGB_ 0x8C40

void glDrawBuffer(GLenum);
void glReadBuffer(GLenum);
void glGetFramebufferAttachmentParameteriv(GLenum, GLenum, GLenum, GLint *);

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

/* A context of w x h with the given extra (key, value) pairs. */
static uint32_t make_with(int w, int h, const int32_t *extra, int n) {
    int32_t a[64];
    int k = 0;
    a[k++] = TWILIGHT_ATTR_WIDTH; a[k++] = w;
    a[k++] = TWILIGHT_ATTR_HEIGHT; a[k++] = h;
    for (int i = 0; i < n; i++) a[k++] = extra[i];
    a[k] = 0;
    return make(a);
}

static void clear_to(float r, float g, float b, float a) {
    glClearColor(r, g, b, a);
    glClear(GL_COLOR_BUFFER_BIT);
}

/* The RGBA8 pixel (x, y) of the read buffer. */
static void pixel(int x, int y, unsigned char out[4]) {
    glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, out);
}

static int is_color(GLenum read_buffer, int x, int y, int r, int g, int b, int a) {
    unsigned char p[4];
    glReadBuffer(read_buffer);
    pixel(x, y, p);
    int ok = abs(p[0] - r) <= 1 && abs(p[1] - g) <= 1 && abs(p[2] - b) <= 1 && abs(p[3] - a) <= 1;
    if (!ok) FAILF("buffer 0x%x pixel (%d,%d) = %d %d %d %d, expected %d %d %d %d", read_buffer, x, y, p[0], p[1], p[2], p[3], r, g, b, a);
    return ok;
}

static int param(GLenum attachment, GLenum pname) {
    GLint v = -1;
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, attachment, pname, &v);
    while (glGetError() != GL_NO_ERROR) {}
    return v;
}

static int geti(GLenum pname) {
    GLint v = -1;
    glGetIntegerv(pname, &v);
    return v;
}

TEST(double_buffered_front_and_back) {
    const int32_t e[] = {TWILIGHT_ATTR_DOUBLE_BUFFER, 1};
    uint32_t c = make_with(16, 16, e, 2);
    REQUIRE(c != 0);
    CHECK_EQ_INT(geti(GL_DOUBLEBUFFER), 1);
    CHECK_EQ_INT(geti(GL_STEREO), 0);
    clear_to(1, 0, 0, 1); /* the default draw buffer is GL_BACK */
    glDrawBuffer(GL_FRONT);
    clear_to(0, 1, 0, 1);
    glDrawBuffer(GL_BACK);
    CHECK(is_color(GL_BACK, 3, 3, 255, 0, 0, 255));
    CHECK(is_color(GL_FRONT, 3, 3, 0, 255, 0, 255));
    CHECK(is_color(GL_FRONT_LEFT, 5, 5, 0, 255, 0, 255));
    CHECK(is_color(GL_BACK_LEFT, 5, 5, 255, 0, 0, 255));
    /* A swap shows the back buffer in the front buffer; the back buffer keeps its contents. */
    CHECK(twilight_swap_buffers(c, 0) == 1);
    CHECK(is_color(GL_FRONT, 3, 3, 255, 0, 0, 255));
    CHECK(is_color(GL_BACK, 3, 3, 255, 0, 0, 255));
    /* An exchange trades them. */
    clear_to(0, 0, 1, 1);
    CHECK(twilight_swap_buffers(c, 1) == 1);
    CHECK(is_color(GL_FRONT, 3, 3, 0, 0, 255, 255));
    CHECK(is_color(GL_BACK, 3, 3, 255, 0, 0, 255));
    /* GL_FRONT_AND_BACK and GL_LEFT draw to both buffers. */
    glDrawBuffer(GL_FRONT_AND_BACK);
    clear_to(0.5f, 0.5f, 0, 1);
    CHECK(is_color(GL_FRONT, 1, 1, 128, 128, 0, 255));
    CHECK(is_color(GL_BACK, 1, 1, 128, 128, 0, 255));
    glDrawBuffer(GL_LEFT);
    clear_to(1, 1, 1, 1);
    CHECK(is_color(GL_FRONT, 1, 1, 255, 255, 255, 255));
    CHECK(is_color(GL_BACK, 1, 1, 255, 255, 255, 255));
    CHECK_GL_OK();
    drop(c);
}

TEST(single_buffered_names_alias) {
    uint32_t c = make_with(8, 8, NULL, 0);
    REQUIRE(c != 0);
    glDrawBuffer(GL_FRONT);
    clear_to(0, 1, 0, 1);
    CHECK(is_color(GL_BACK, 2, 2, 0, 255, 0, 255));
    CHECK(is_color(GL_FRONT, 2, 2, 0, 255, 0, 255));
    CHECK(twilight_swap_buffers(c, 0) == 1);
    CHECK(is_color(GL_BACK, 2, 2, 0, 255, 0, 255));
    glReadBuffer(GL_RIGHT);
    CHECK_GL_ERROR(GL_INVALID_OPERATION); /* a mono context has no right buffers */
    CHECK_EQ_INT(geti(GL_STEREO), 0);
    drop(c);
}

TEST(stereo_left_and_right) {
    const int32_t e[] = {TWILIGHT_ATTR_STEREO, 1, TWILIGHT_ATTR_DOUBLE_BUFFER, 1};
    uint32_t c = make_with(16, 16, e, 4);
    REQUIRE(c != 0);
    CHECK_EQ_INT(geti(GL_STEREO), 1);
    glDrawBuffer(GL_BACK_LEFT);
    clear_to(1, 0, 0, 1);
    glDrawBuffer(GL_BACK_RIGHT);
    clear_to(0, 1, 0, 1);
    glDrawBuffer(GL_FRONT_LEFT);
    clear_to(0, 0, 1, 1);
    glDrawBuffer(GL_FRONT_RIGHT);
    clear_to(1, 1, 0, 1);
    CHECK(is_color(GL_BACK_LEFT, 4, 4, 255, 0, 0, 255));
    CHECK(is_color(GL_BACK_RIGHT, 4, 4, 0, 255, 0, 255));
    CHECK(is_color(GL_FRONT_LEFT, 4, 4, 0, 0, 255, 255));
    CHECK(is_color(GL_FRONT_RIGHT, 4, 4, 255, 255, 0, 255));
    /* GL_RIGHT draws to both right buffers; GL_LEFT reads the front left buffer. */
    glDrawBuffer(GL_RIGHT);
    clear_to(1, 0, 1, 1);
    CHECK(is_color(GL_BACK_RIGHT, 4, 4, 255, 0, 255, 255));
    CHECK(is_color(GL_FRONT_RIGHT, 4, 4, 255, 0, 255, 255));
    CHECK(is_color(GL_RIGHT, 4, 4, 255, 0, 255, 255));
    CHECK(is_color(GL_LEFT, 4, 4, 0, 0, 255, 255));
    CHECK(is_color(GL_BACK_LEFT, 4, 4, 255, 0, 0, 255));
    /* GL_BACK is both back buffers. */
    glDrawBuffer(GL_BACK);
    clear_to(0.5f, 0.5f, 0.5f, 1);
    CHECK(is_color(GL_BACK_LEFT, 4, 4, 128, 128, 128, 255));
    CHECK(is_color(GL_BACK_RIGHT, 4, 4, 128, 128, 128, 255));
    CHECK(is_color(GL_FRONT_RIGHT, 4, 4, 255, 0, 255, 255));
    /* A swap copies both eyes. */
    CHECK(twilight_swap_buffers(c, 0) == 1);
    CHECK(is_color(GL_FRONT_LEFT, 4, 4, 128, 128, 128, 255));
    CHECK(is_color(GL_FRONT_RIGHT, 4, 4, 128, 128, 128, 255));
    CHECK(param(GL_BACK_RIGHT, GL_FRAMEBUFFER_ATTACHMENT_RED_SIZE) == 8);
    CHECK_GL_OK();
    drop(c);
}

TEST(multisampled_default_framebuffer) {
    const int32_t e[] = {TWILIGHT_ATTR_SAMPLES, 4};
    uint32_t c = make_with(16, 16, e, 2);
    REQUIRE(c != 0);
    CHECK_EQ_INT(geti(GL_SAMPLES), 4);
    CHECK_EQ_INT(geti(GL_SAMPLE_BUFFERS), 1);
    clear_to(0.25f, 0.5f, 0.75f, 1);
    CHECK(is_color(GL_BACK, 8, 8, 64, 128, 191, 255));
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 4, 4);
    clear_to(1, 0, 0, 1);
    glDisable(GL_SCISSOR_TEST);
    CHECK(is_color(GL_BACK, 2, 2, 255, 0, 0, 255));
    CHECK(is_color(GL_BACK, 8, 8, 64, 128, 191, 255));
    CHECK_GL_OK();
    drop(c);
    uint32_t m = make_with(8, 8, NULL, 0);
    REQUIRE(m != 0);
    CHECK_EQ_INT(geti(GL_SAMPLES), 0);
    CHECK_EQ_INT(geti(GL_SAMPLE_BUFFERS), 0);
    drop(m);
}

TEST(color_format_sizes_and_readback) {
    const int32_t f565[] = {TWILIGHT_ATTR_COLOR_FORMAT, GL_RGB565_};
    uint32_t c = make_with(8, 8, f565, 2);
    REQUIRE(c != 0);
    CHECK_EQ_INT(param(GL_BACK, GL_FRAMEBUFFER_ATTACHMENT_RED_SIZE), 5);
    CHECK_EQ_INT(param(GL_BACK, GL_FRAMEBUFFER_ATTACHMENT_GREEN_SIZE), 6);
    CHECK_EQ_INT(param(GL_BACK, GL_FRAMEBUFFER_ATTACHMENT_BLUE_SIZE), 5);
    CHECK_EQ_INT(param(GL_BACK, GL_FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE), 0);
    clear_to(1, 0.5f, 0, 0.25f);
    CHECK(is_color(GL_BACK, 1, 1, 255, 128, 0, 255)); /* no alpha channel: reads as 1 */
    drop(c);

    const int32_t f10[] = {TWILIGHT_ATTR_COLOR_FORMAT, GL_RGB10_A2_};
    c = make_with(8, 8, f10, 2);
    REQUIRE(c != 0);
    CHECK_EQ_INT(param(GL_BACK, GL_FRAMEBUFFER_ATTACHMENT_RED_SIZE), 10);
    CHECK_EQ_INT(param(GL_BACK, GL_FRAMEBUFFER_ATTACHMENT_GREEN_SIZE), 10);
    CHECK_EQ_INT(param(GL_BACK, GL_FRAMEBUFFER_ATTACHMENT_BLUE_SIZE), 10);
    CHECK_EQ_INT(param(GL_BACK, GL_FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE), 2);
    clear_to(1, 0, 0.5f, 1);
    CHECK(is_color(GL_BACK, 1, 1, 255, 0, 128, 255));
    drop(c);

    const int32_t f16[] = {TWILIGHT_ATTR_COLOR_FORMAT, GL_RGBA16F_};
    c = make_with(8, 8, f16, 2);
    REQUIRE(c != 0);
    CHECK_EQ_INT(param(GL_BACK, GL_FRAMEBUFFER_ATTACHMENT_RED_SIZE), 16);
    CHECK_EQ_INT(param(GL_BACK, GL_FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE), 16);
    CHECK_EQ_INT(param(GL_BACK, GL_FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE), GL_FLOAT);
    clear_to(2.5f, 0.25f, -1, 0.5f);
    float f[4] = {0};
    glReadPixels(1, 1, 1, 1, GL_RGBA, GL_FLOAT, f);
    CHECK(f[0] == 2.5f && f[1] == 0.25f && f[2] == -1.0f && f[3] == 0.5f);
    drop(c);

    const int32_t fs[] = {TWILIGHT_ATTR_COLOR_FORMAT, GL_SRGB8_ALPHA8_};
    c = make_with(8, 8, fs, 2);
    REQUIRE(c != 0);
    CHECK_EQ_INT(param(GL_BACK, GL_FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING), GL_SRGB_);
    drop(c);
}

TEST(surface_shared_by_two_contexts) {
    uint32_t a = make_with(8, 8, NULL, 0);
    REQUIRE(a != 0);
    uint32_t b = twilight_context_create(8, 8, TWILIGHT_PROFILE_CORE, 4, 6, 0, 0);
    REQUIRE(b != 0);
    uint32_t s = twilight_surface_create(a, 32, 16, NULL);
    REQUIRE(s != 0);
    int w = 0, h = 0;
    CHECK(twilight_surface_size(s, &w, &h) == 1 && w == 32 && h == 16);
    CHECK(twilight_bind_surface(a, s, s) == 1);
    CHECK(twilight_bind_surface(b, s, 0) == 1);
    CHECK(twilight_init_viewport(a, 32, 16) == 1);
    /* A draws, B reads. */
    twilight_make_current(a);
    clear_to(1, 0, 0, 1);
    glFlush();
    twilight_make_current(b);
    CHECK(is_color(GL_BACK, 20, 10, 255, 0, 0, 255));
    GLint vp[4];
    glGetIntegerv(0x0BA2 /* GL_VIEWPORT */, vp);
    twilight_make_current(a);
    glGetIntegerv(0x0BA2, vp);
    CHECK(vp[2] == 32 && vp[3] == 16);
    /* A's own buffers are untouched. */
    CHECK(twilight_bind_surface(a, 0, 0) == 1);
    CHECK(is_color(GL_BACK, 2, 2, 0, 0, 0, 0));
    /* A destroyed handle stays usable by the context bound to it. */
    CHECK(twilight_surface_destroy(s) == 1);
    twilight_make_current(b);
    clear_to(0, 1, 0, 1);
    CHECK(is_color(GL_BACK, 20, 10, 0, 255, 0, 255));
    CHECK(twilight_surface_destroy(s) == 0);
    CHECK(twilight_bind_surface(b, s, s) == 0); /* unknown handle */
    CHECK(twilight_bind_surface(b, 0, 0) == 1);
    drop(b);
    twilight_context_destroy(a);
}

TEST(read_surface_is_bgra_top_to_bottom) {
    const int32_t e[] = {TWILIGHT_ATTR_DOUBLE_BUFFER, 1};
    uint32_t c = make_with(4, 3, e, 2);
    REQUIRE(c != 0);
    clear_to(0, 0, 0, 1);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 4, 1); /* the bottom row (GL y = 0) */
    clear_to(1, 128.0f / 255.0f, 0, 1);
    glDisable(GL_SCISSOR_TEST);
    uint8_t px[4 * 3 * 4];
    int r = twilight_read_surface(c, 0, 0, px, sizeof px);
    REQUIRE(r == 4 * 65536 + 3);
    static const uint8_t top[4] = {0, 0, 0, 255};
    static const uint8_t bottom[4] = {0, 128, 255, 255}; /* B G R A */
    for (int x = 0; x < 4; x++) {
        CHECK_BYTES(px + x * 4, top, 4);
        CHECK_BYTES(px + (2 * 4 + x) * 4, bottom, 4);
    }
    CHECK(twilight_read_surface(c, 0, 0, px, 8) == 0); /* too small */
    /* The front buffer is what a swap showed. */
    CHECK(twilight_swap_buffers(c, 0) == 1);
    CHECK(twilight_read_surface(c, 0, 1, px, sizeof px) == r);
    CHECK_BYTES(px + (2 * 4) * 4, bottom, 4);
    CHECK_GL_OK();
    drop(c);
}

TEST(write_surface_round_trip) {
    uint32_t c = make_with(8, 8, NULL, 0);
    REQUIRE(c != 0);
    uint32_t s = twilight_surface_create(c, 4, 2, NULL);
    REQUIRE(s != 0);
    uint8_t in[4 * 2 * 4], out[4 * 2 * 4];
    for (int i = 0; i < 8; i++) {
        in[i * 4 + 0] = (uint8_t)(10 + i); /* B */
        in[i * 4 + 1] = (uint8_t)(50 + i); /* G */
        in[i * 4 + 2] = (uint8_t)(100 + i); /* R */
        in[i * 4 + 3] = 255;
    }
    CHECK(twilight_write_surface(c, s, 0, 4, 2, in) == 1);
    int r = twilight_read_surface(c, s, 0, out, sizeof out);
    REQUIRE(r == 4 * 65536 + 2);
    CHECK_BYTES(out, in, sizeof in);
    /* GL sees the image bottom-up: the first input row is the top row (GL y = 1). */
    CHECK(twilight_bind_surface(c, s, s) == 1);
    CHECK(is_color(GL_BACK, 0, 1, 100, 50, 10, 255));
    CHECK(is_color(GL_BACK, 3, 0, 100 + 7, 50 + 7, 10 + 7, 255));
    /* A resize clears. */
    CHECK(twilight_surface_resize(s, 6, 3) == 1);
    int w = 0, h = 0;
    CHECK(twilight_surface_size(s, &w, &h) == 1 && w == 6 && h == 3);
    CHECK(is_color(GL_BACK, 1, 1, 0, 0, 0, 0));
    CHECK(twilight_bind_surface(c, 0, 0) == 1);
    twilight_surface_destroy(s);
    drop(c);
}

TEST(surface_with_its_own_configuration) {
    uint32_t c = make_with(8, 8, NULL, 0);
    REQUIRE(c != 0);
    const int32_t at[] = {TWILIGHT_ATTR_SAMPLES, 4, TWILIGHT_ATTR_DOUBLE_BUFFER, 1, TWILIGHT_ATTR_ALPHA, 0, 0};
    uint32_t s = twilight_surface_create(c, 16, 16, at);
    REQUIRE(s != 0);
    CHECK(twilight_bind_surface(c, s, s) == 1);
    CHECK_EQ_INT(geti(GL_SAMPLES), 4);
    CHECK_EQ_INT(param(GL_BACK, GL_FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE), 0);
    clear_to(0, 0, 1, 0.25f);
    CHECK(is_color(GL_BACK, 5, 5, 0, 0, 255, 255));
    CHECK(twilight_bind_surface(c, 0, 0) == 1);
    CHECK_EQ_INT(geti(GL_SAMPLES), 0);
    const int32_t bad[] = {1, 5, 0};
    CHECK(twilight_surface_create(c, 4, 4, bad) == 0);
    CHECK(twilight_surface_create(c, 0, 4, NULL) == 0);
    CHECK(twilight_surface_create(9999, 4, 4, NULL) == 0);
    twilight_surface_destroy(s);
    drop(c);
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
