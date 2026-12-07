/* The imaging subset (GL_ARB_imaging) on the desktop libGL.so.1 (Dawn): color tables applied to texture uploads
 * (read back with glGetTexImage), convolution of an upload, histogram and minmax of an upload, the color matrix,
 * copies from the framebuffer, proxies and errors. */
#define CHECK_NO_MAIN
#include "check.h"

static GLuint make_texture(void) {
    GLuint t;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    return t;
}

static int near(int a, int b) { return a - b <= 1 && b - a <= 1; }

TEST(color_table_inverts_texture_uploads) {
    unsigned char table[8] = {255, 255, 255, 255, 0, 0, 0, 0};
    unsigned char got[8] = {9, 9, 9, 9, 9, 9, 9, 9};
    GLint v = -1;
    glColorTable(GL_COLOR_TABLE, GL_RGBA, 2, GL_RGBA, GL_UNSIGNED_BYTE, table);
    CHECK_GL_OK();
    glGetColorTableParameteriv(GL_COLOR_TABLE, GL_COLOR_TABLE_WIDTH, &v);
    CHECK_EQ_INT(v, 2);
    glGetColorTableParameteriv(GL_COLOR_TABLE, GL_COLOR_TABLE_FORMAT, &v);
    CHECK_EQ_INT(v, GL_RGBA);
    glGetColorTable(GL_COLOR_TABLE, GL_RGBA, GL_UNSIGNED_BYTE, got);
    CHECK(memcmp(got, table, 8) == 0);
    CHECK_GL_OK();
    GLuint t = make_texture();
    (void)t;
    unsigned char src[8] = {255, 0, 255, 0, 0, 0, 0, 255}, out[8] = {0};
    glEnable(GL_COLOR_TABLE);
    CHECK(glIsEnabled(GL_COLOR_TABLE));
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, src);
    glDisable(GL_COLOR_TABLE);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, out);
    CHECK_GL_OK();
    unsigned char want[8] = {0, 255, 0, 255, 255, 255, 255, 0};
    for (int i = 0; i < 8; i++) CHECK(near(out[i], want[i]));
}

TEST(color_table_scale_sub_table_and_errors) {
    GLfloat scale[4] = {0.5f, 0.5f, 0.5f, 0.5f}, back[4] = {0, 0, 0, 0};
    unsigned char two[8] = {0, 0, 0, 0, 255, 255, 255, 255};
    glColorTableParameterfv(GL_COLOR_TABLE, GL_COLOR_TABLE_SCALE, scale);
    glGetColorTableParameterfv(GL_COLOR_TABLE, GL_COLOR_TABLE_SCALE, back);
    CHECK(back[0] == 0.5f && back[3] == 0.5f);
    glColorTable(GL_COLOR_TABLE, GL_RGBA, 2, GL_RGBA, GL_UNSIGNED_BYTE, two);
    unsigned char got[8];
    glGetColorTable(GL_COLOR_TABLE, GL_RGBA, GL_UNSIGNED_BYTE, got);
    CHECK(near(got[4], 128) && near(got[7], 128));
    glColorSubTable(GL_COLOR_TABLE, 0, 1, GL_RGBA, GL_UNSIGNED_BYTE, two + 4);
    glGetColorTable(GL_COLOR_TABLE, GL_RGBA, GL_UNSIGNED_BYTE, got);
    CHECK(near(got[0], 128));
    CHECK_GL_OK();
    scale[0] = scale[1] = scale[2] = scale[3] = 1.0f;
    glColorTableParameterfv(GL_COLOR_TABLE, GL_COLOR_TABLE_SCALE, scale);
    EXPECT_ERROR(GL_INVALID_ENUM, glColorTable(0x1234, GL_RGBA, 2, GL_RGBA, GL_UNSIGNED_BYTE, two));
    EXPECT_ERROR(GL_INVALID_VALUE, glColorTable(GL_COLOR_TABLE, GL_RGBA, 3, GL_RGBA, GL_UNSIGNED_BYTE, two));
    EXPECT_ERROR(GL_TABLE_TOO_LARGE, glColorTable(GL_COLOR_TABLE, GL_RGBA, 512, GL_RGBA, GL_UNSIGNED_BYTE, two));
    EXPECT_ERROR(GL_INVALID_VALUE, glColorSubTable(GL_COLOR_TABLE, 1, 2, GL_RGBA, GL_UNSIGNED_BYTE, two));
    /* A proxy never changes the table and reports "too large" as width 0. */
    GLint w = -1;
    glColorTable(GL_PROXY_COLOR_TABLE, GL_RGBA, 512, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glGetColorTableParameteriv(GL_PROXY_COLOR_TABLE, GL_COLOR_TABLE_WIDTH, &w);
    CHECK_EQ_INT(w, 0);
    glGetColorTableParameteriv(GL_COLOR_TABLE, GL_COLOR_TABLE_WIDTH, &w);
    CHECK_EQ_INT(w, 2);
    CHECK_GL_OK();
}

TEST(convolution_box_filter_reduces_upload) {
    GLfloat box[4] = {0.25f, 0.25f, 0.25f, 0.25f};
    glConvolutionFilter2D(GL_CONVOLUTION_2D, GL_LUMINANCE, 2, 2, GL_LUMINANCE, GL_FLOAT, box);
    CHECK_GL_OK();
    GLint v = -1;
    glGetConvolutionParameteriv(GL_CONVOLUTION_2D, GL_CONVOLUTION_WIDTH, &v);
    CHECK_EQ_INT(v, 2);
    glGetConvolutionParameteriv(GL_CONVOLUTION_2D, GL_CONVOLUTION_HEIGHT, &v);
    CHECK_EQ_INT(v, 2);
    glGetConvolutionParameteriv(GL_CONVOLUTION_2D, GL_CONVOLUTION_BORDER_MODE, &v);
    CHECK_EQ_INT(v, GL_REDUCE);
    GLfloat fgot[4] = {0, 0, 0, 0};
    glGetConvolutionFilter(GL_CONVOLUTION_2D, GL_LUMINANCE, GL_FLOAT, fgot);
    CHECK(fgot[0] == 0.25f && fgot[3] == 0.25f);
    CHECK_GL_OK();
    /* 3x3 checkerboard of 0 / 255 (alpha 255): every 2x2 window averages to 127.5. */
    unsigned char src[36];
    for (int i = 0; i < 9; i++) {
        unsigned char c = (i % 2) ? 0 : 255;
        if ((i / 3) % 2) c = (i % 2) ? 255 : 0;
        else c = (i % 2) ? 0 : 255;
        src[i * 4] = src[i * 4 + 1] = src[i * 4 + 2] = c;
        src[i * 4 + 3] = 255;
    }
    GLuint t = make_texture();
    (void)t;
    glEnable(GL_CONVOLUTION_2D);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 3, 3, 0, GL_RGBA, GL_UNSIGNED_BYTE, src);
    glDisable(GL_CONVOLUTION_2D);
    CHECK_GL_OK();
    GLint w = 0, h = 0;
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &w);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, 0x1001 /* GL_TEXTURE_HEIGHT */, &h);
    CHECK_EQ_INT(w, 2);
    CHECK_EQ_INT(h, 2);
    unsigned char out[16] = {0};
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, out);
    CHECK_GL_OK();
    for (int i = 0; i < 4; i++) {
        CHECK(near(out[i * 4], 128));
        CHECK(near(out[i * 4 + 1], 128));
        CHECK(near(out[i * 4 + 2], 128));
        CHECK_EQ_INT(out[i * 4 + 3], 255);
    }
    /* REPLICATE keeps the size. */
    glConvolutionParameteri(GL_CONVOLUTION_2D, GL_CONVOLUTION_BORDER_MODE, GL_REPLICATE_BORDER);
    glEnable(GL_CONVOLUTION_2D);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 3, 3, 0, GL_RGBA, GL_UNSIGNED_BYTE, src);
    glDisable(GL_CONVOLUTION_2D);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &w);
    CHECK_EQ_INT(w, 3);
    EXPECT_ERROR(GL_INVALID_ENUM, glConvolutionParameteri(GL_CONVOLUTION_2D, GL_CONVOLUTION_BORDER_MODE, 0x1234));
}

TEST(histogram_and_minmax_of_an_upload) {
    GLuint t = make_texture();
    (void)t;
    glHistogram(GL_HISTOGRAM, 4, GL_RGBA, GL_FALSE);
    glMinmax(GL_MINMAX, GL_RGBA, GL_FALSE);
    CHECK_GL_OK();
    GLint v = -1;
    glGetHistogramParameteriv(GL_HISTOGRAM, GL_HISTOGRAM_WIDTH, &v);
    CHECK_EQ_INT(v, 4);
    unsigned char src[8] = {255, 0, 0, 255, 0, 0, 0, 255};
    glEnable(GL_HISTOGRAM);
    glEnable(GL_MINMAX);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, src);
    glDisable(GL_HISTOGRAM);
    glDisable(GL_MINMAX);
    CHECK_GL_OK();
    unsigned int counts[16];
    memset(counts, 0xee, sizeof counts);
    glGetHistogram(GL_HISTOGRAM, GL_TRUE, GL_RGBA, GL_UNSIGNED_INT, counts);
    CHECK_GL_OK();
    CHECK_EQ_INT(counts[0], 1);      /* bin 0: red of the black pixel */
    CHECK_EQ_INT(counts[12], 1);     /* bin 3: red of the red pixel */
    CHECK_EQ_INT(counts[1], 2);      /* bin 0 green: both pixels */
    CHECK_EQ_INT(counts[15], 2);     /* bin 3 alpha: both pixels */
    glGetHistogram(GL_HISTOGRAM, GL_FALSE, GL_RGBA, GL_UNSIGNED_INT, counts);
    CHECK_EQ_INT(counts[0], 0);      /* reset by the previous get */
    GLfloat mm[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    glGetMinmax(GL_MINMAX, GL_TRUE, GL_RGBA, GL_FLOAT, mm);
    CHECK_GL_OK();
    CHECK(mm[0] == 0.0f && mm[4] == 1.0f);
    CHECK(mm[1] == 0.0f && mm[5] == 0.0f);
    CHECK(mm[3] == 1.0f && mm[7] == 1.0f);
    EXPECT_ERROR(GL_INVALID_ENUM, glHistogram(0x1234, 4, GL_RGBA, GL_FALSE));
    EXPECT_ERROR(GL_INVALID_VALUE, glHistogram(GL_HISTOGRAM, 3, GL_RGBA, GL_FALSE));
    EXPECT_ERROR(GL_TABLE_TOO_LARGE, glHistogram(GL_HISTOGRAM, 512, GL_RGBA, GL_FALSE));
}

TEST(color_matrix_and_post_bias_apply_to_uploads) {
    GLuint t = make_texture();
    (void)t;
    /* Post color matrix bias: +0.5 red. */
    glPixelTransferf(GL_POST_COLOR_MATRIX_RED_BIAS, 0.5f);
    GLfloat f = -1;
    glGetFloatv(GL_POST_COLOR_MATRIX_RED_BIAS, &f);
    CHECK(f == 0.5f);
    unsigned char src[4] = {0, 100, 100, 255}, out[4] = {0};
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, src);
    glPixelTransferf(GL_POST_COLOR_MATRIX_RED_BIAS, 0.0f);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, out);
    CHECK(near(out[0], 128));
    CHECK_EQ_INT(out[1], 100);
    /* The color matrix (GL_COLOR stack): double green. */
    glMatrixMode(GL_COLOR);
    glLoadIdentity();
    glScalef(1.0f, 2.0f, 1.0f);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, src);
    glLoadIdentity();
    glMatrixMode(0x1700 /* GL_MODELVIEW */);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, out);
    CHECK(near(out[1], 200));
    CHECK_EQ_INT(out[0], 0);
    CHECK_GL_OK();
}

TEST(copy_color_table_reads_the_framebuffer) {
    glClearColor(1.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glCopyColorTable(GL_COLOR_TABLE, GL_RGBA, 0, 0, 2);
    CHECK_GL_OK();
    unsigned char got[8] = {0};
    glGetColorTable(GL_COLOR_TABLE, GL_RGBA, GL_UNSIGNED_BYTE, got);
    CHECK_EQ_INT(got[0], 255);
    CHECK_EQ_INT(got[1], 0);
    CHECK_EQ_INT(got[3], 255);
    CHECK_EQ_INT(got[4], 255);
    EXPECT_ERROR(GL_INVALID_ENUM, glCopyColorTable(GL_PROXY_COLOR_TABLE, GL_RGBA, 0, 0, 2));
    EXPECT_ERROR(GL_INVALID_VALUE, glCopyColorTable(GL_COLOR_TABLE, GL_RGBA, 0, 0, 3));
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
