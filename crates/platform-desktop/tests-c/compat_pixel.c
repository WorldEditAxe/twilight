/* Compatibility pixel transfer on the desktop libGL.so.1 (Dawn): glPixelTransfer + glTexImage2D read back with
 * glGetTexImage, pixel maps with GL_MAP_COLOR, a bordered texture, glReadPixels with GL_LUMINANCE, stipple state,
 * polygon modes. */
#define CHECK_NO_MAIN
#include "check.h"

static GLuint make_texture(void) {
    GLuint t;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    return t;
}

static void reset_transfer(void) {
    glPixelTransferf(GL_RED_SCALE, 1.0f);
    glPixelTransferi(GL_MAP_COLOR, 0);
}

static int near(int a, int b) { return a - b <= 1 && b - a <= 1; }

TEST(transfer_state_round_trips) {
    GLfloat f = -1;
    GLint i = -1;
    glGetFloatv(GL_RED_SCALE, &f);
    CHECK(f == 1.0f);
    glPixelTransferf(GL_RED_SCALE, 0.5f);
    glGetFloatv(GL_RED_SCALE, &f);
    CHECK(f == 0.5f);
    glPixelTransferi(GL_INDEX_SHIFT, 3);
    glGetIntegerv(GL_INDEX_SHIFT, &i);
    CHECK_EQ_INT(i, 3);
    glPixelTransferi(GL_INDEX_SHIFT, 0);
    glPixelZoom(2.0f, -1.0f);
    glGetFloatv(GL_ZOOM_X, &f);
    CHECK(f == 2.0f);
    glPixelZoom(1.0f, 1.0f);
    glGetIntegerv(GL_MAX_PIXEL_MAP_TABLE, &i);
    CHECK_EQ_INT(i, 256);
    EXPECT_ERROR(GL_INVALID_ENUM, glPixelTransferf(0x1234, 1.0f));
    reset_transfer();
    CHECK_GL_OK();
}

TEST(scale_applies_to_texture_uploads) {
    GLuint t = make_texture();
    unsigned char px[4] = {255, 255, 255, 255}, out[4] = {0, 0, 0, 0};
    glPixelTransferf(GL_RED_SCALE, 0.5f);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    reset_transfer();
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, out);
    CHECK_GL_OK();
    CHECK(near(out[0], 128));
    CHECK_EQ_INT(out[1], 255);
    CHECK_EQ_INT(out[2], 255);
    CHECK_EQ_INT(out[3], 255);
}

TEST(map_color_applies_to_texture_uploads) {
    GLuint t = make_texture();
    GLfloat map[2] = {1.0f, 0.0f}, got[2] = {-1, -1};
    unsigned char px[4] = {0, 255, 255, 255}, out[4] = {9, 9, 9, 9};
    glPixelMapfv(GL_PIXEL_MAP_R_TO_R, 2, map);
    GLint size = 0;
    glGetIntegerv(GL_PIXEL_MAP_R_TO_R_SIZE, &size);
    CHECK_EQ_INT(size, 2);
    glGetPixelMapfv(GL_PIXEL_MAP_R_TO_R, got);
    CHECK(got[0] == 1.0f && got[1] == 0.0f);
    glPixelTransferi(GL_MAP_COLOR, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    reset_transfer();
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, out);
    CHECK_GL_OK();
    /* R takes map[0] = 1; the other channels keep their initial one-entry zero maps. */
    CHECK_EQ_INT(out[0], 255);
    CHECK_EQ_INT(out[1], 0);
    CHECK_EQ_INT(out[2], 0);
    CHECK_EQ_INT(out[3], 0);
    /* Index maps need power-of-two sizes. */
    EXPECT_ERROR(GL_INVALID_VALUE, glPixelMapfv(GL_PIXEL_MAP_I_TO_I, 3, map));
    EXPECT_ERROR(GL_INVALID_ENUM, glPixelMapfv(0x1234, 1, map));
    unsigned short us[2] = {0, 65535}, uso[2] = {7, 7};
    glPixelMapusv(GL_PIXEL_MAP_R_TO_R, 2, us);
    glGetPixelMapusv(GL_PIXEL_MAP_R_TO_R, uso);
    CHECK(uso[0] == 0 && uso[1] == 65535);
    CHECK_GL_OK();
}

TEST(bordered_texture) {
    GLuint t = make_texture();
    unsigned char img[4 * 4 * 4];
    memset(img, 0xff, sizeof img);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 1, GL_RGBA, GL_UNSIGNED_BYTE, img);
    CHECK_GL_OK();
    GLint v = -1;
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_BORDER, &v);
    CHECK_EQ_INT(v, 1);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &v);
    CHECK_EQ_INT(v, 4);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT, &v);
    CHECK_EQ_INT(v, 4);
    /* Smaller than the border, and a border other than 0 / 1. */
    EXPECT_ERROR(GL_INVALID_VALUE, glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, img));
    EXPECT_ERROR(GL_INVALID_VALUE, glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 2, GL_RGBA, GL_UNSIGNED_BYTE, img));
    /* Respecified without a border. */
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, img);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_BORDER, &v);
    CHECK_EQ_INT(v, 0);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &v);
    CHECK_EQ_INT(v, 2);
}

TEST(read_pixels_luminance) {
    glClearColor(0.25f, 0.25f, 0.25f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    unsigned char l8[1] = {0};
    glReadPixels(3, 3, 1, 1, GL_LUMINANCE, GL_UNSIGNED_BYTE, l8);
    CHECK_GL_OK();
    /* LUMINANCE is R + G + B: 0.75. */
    CHECK(near(l8[0], 191));
    float lf = 0;
    glReadPixels(3, 3, 1, 1, GL_LUMINANCE, GL_FLOAT, &lf);
    CHECK(fabsf(lf - 0.75f) < 0.01f);
    unsigned char la[2] = {0, 0};
    glReadPixels(3, 3, 1, 1, GL_LUMINANCE_ALPHA, GL_UNSIGNED_BYTE, la);
    CHECK(near(la[0], 191));
    CHECK_EQ_INT(la[1], 255);
    /* Scale and bias apply to reads as well. */
    glPixelTransferf(GL_RED_SCALE, 0.0f);
    unsigned char rgba[4] = {9, 9, 9, 9};
    glReadPixels(3, 3, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    reset_transfer();
    CHECK_GL_OK();
    CHECK_EQ_INT(rgba[0], 0);
    CHECK(near(rgba[1], 64));
    /* Color index reads have no buffer. */
    unsigned char ci[1];
    EXPECT_ERROR(GL_INVALID_OPERATION, glReadPixels(0, 0, 1, 1, GL_COLOR_INDEX, GL_UNSIGNED_BYTE, ci));
}

TEST(polygon_and_line_stipple) {
    unsigned char pat[128], got[128];
    for (int i = 0; i < 128; i++) pat[i] = (unsigned char)(i * 7 + 1);
    glPolygonStipple(pat);
    memset(got, 0, sizeof got);
    glGetPolygonStipple(got);
    CHECK_BYTES(got, pat, 128);
    glLineStipple(1000, 0x00ff);
    GLint v = 0;
    glGetIntegerv(GL_LINE_STIPPLE_REPEAT, &v);
    CHECK_EQ_INT(v, 256);
    glGetIntegerv(GL_LINE_STIPPLE_PATTERN, &v);
    CHECK_EQ_INT(v, 0xff);
    CHECK(!glIsEnabled(GL_LINE_STIPPLE));
    glEnable(GL_LINE_STIPPLE);
    glEnable(GL_POLYGON_STIPPLE);
    CHECK(glIsEnabled(GL_LINE_STIPPLE));
    CHECK(glIsEnabled(GL_POLYGON_STIPPLE));
    glDisable(GL_LINE_STIPPLE);
    glDisable(GL_POLYGON_STIPPLE);
    CHECK_GL_OK();
}

TEST(copy_tex_applies_transfer) {
    make_texture();
    unsigned char zero[4 * 4 * 4];
    memset(zero, 0, sizeof zero);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, zero);
    glClearColor(1, 1, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glPixelTransferf(GL_RED_SCALE, 0.5f);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, 4, 4);
    reset_transfer();
    CHECK_GL_OK();
    unsigned char out[4 * 4 * 4];
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, out);
    CHECK(near(out[0], 128));
    CHECK_EQ_INT(out[1], 255);
    CHECK(near(out[(3 * 4 + 3) * 4], 128));
    /* glCopyTexImage2D too. */
    glPixelTransferf(GL_RED_SCALE, 0.0f);
    glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 0, 0, 2, 2, 0);
    reset_transfer();
    CHECK_GL_OK();
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, out);
    CHECK_EQ_INT(out[0], 0);
    CHECK_EQ_INT(out[1], 255);
}

TEST(color_index_uploads_go_through_the_maps) {
    make_texture();
    GLfloat r[4] = {0, 1, 0, 0}, g[4] = {0, 0, 1, 0}, b[4] = {0, 0, 0, 1}, a[4] = {1, 1, 1, 1};
    glPixelMapfv(GL_PIXEL_MAP_I_TO_R, 4, r);
    glPixelMapfv(GL_PIXEL_MAP_I_TO_G, 4, g);
    glPixelMapfv(GL_PIXEL_MAP_I_TO_B, 4, b);
    glPixelMapfv(GL_PIXEL_MAP_I_TO_A, 4, a);
    unsigned char idx[2] = {1, 2}, out[8];
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 1, 0, GL_COLOR_INDEX, GL_UNSIGNED_BYTE, idx);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    CHECK_GL_OK();
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, out);
    unsigned char want[8] = {255, 0, 0, 255, 0, 255, 0, 255};
    CHECK_BYTES(out, want, 8);
}

TEST(polygon_mode_per_face) {
    GLint m[2] = {0, 0};
    glGetIntegerv(GL_POLYGON_MODE, m);
    CHECK(m[0] == GL_FILL && m[1] == GL_FILL);
    glPolygonMode(GL_FRONT, GL_LINE);
    glPolygonMode(GL_BACK, GL_POINT);
    glGetIntegerv(GL_POLYGON_MODE, m);
    CHECK(m[0] == GL_LINE && m[1] == GL_POINT);
    glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
    glGetIntegerv(GL_POLYGON_MODE, m);
    CHECK(m[0] == GL_FILL && m[1] == GL_FILL);
    EXPECT_ERROR(GL_INVALID_ENUM, glPolygonMode(0x1234, GL_FILL));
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
