/* Texture tests: upload / download round trips of the main formats under pixel store state, PBO transfers,
 * sub-images, mipmap generation, image copies, queries and errors. */
#include "check.h"

static GLuint new_tex(GLenum target) {
    GLuint t = 0;
    glGenTextures(1, &t);
    glBindTexture(target, t);
    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    return t;
}

static void fill(uint8_t *p, size_t n, unsigned seed) {
    for (size_t i = 0; i < n; i++) p[i] = (uint8_t)(i * 37 + seed * 11 + (i >> 5) * 7 + 3);
}

/* upload then download with one (internal format, format, type) and compare exactly */
static void roundtrip(GLenum internal, GLenum format, GLenum type, int w, int h, size_t pixel, int align, const char *name) {
    glPixelStorei(GL_UNPACK_ALIGNMENT, align);
    glPixelStorei(GL_PACK_ALIGNMENT, align);
    size_t row = (w * pixel + align - 1) / align * align;
    size_t n = row * (size_t)h;
    uint8_t *src = malloc(n), *dst = malloc(n);
    fill(src, n, (unsigned)internal);
    GLuint t = new_tex(GL_TEXTURE_2D);
    glTexImage2D(GL_TEXTURE_2D, 0, (GLint)internal, w, h, 0, format, type, src);
    CHECK_GL_OK();
    memset(dst, 0x5A, n);
    glGetTexImage(GL_TEXTURE_2D, 0, format, type, dst);
    CHECK_GL_OK();
    /* compare the pixel bytes of every row (row padding keeps its contents) */
    for (int y = 0; y < h; y++) {
        if (memcmp(src + y * row, dst + y * row, w * pixel) != 0) {
            FAILF("%s: row %d differs", name, y);
            break;
        }
    }
    glDeleteTextures(1, &t);
    free(src);
    free(dst);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
}

TEST(rgba8_roundtrip) { roundtrip(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, 5, 3, 4, 4, "rgba8"); }
TEST(rgba8_roundtrip_wide) { roundtrip(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, 70, 5, 4, 1, "rgba8 wide"); }

TEST(rgb8_roundtrip_alignments) {
    for (int a = 1; a <= 8; a *= 2) roundtrip(GL_RGB8, GL_RGB, GL_UNSIGNED_BYTE, 3, 2, 3, a, "rgb8");
}

TEST(r16f_roundtrip) { roundtrip(GL_R16F, GL_RED, GL_HALF_FLOAT, 6, 3, 2, 4, "r16f"); }
TEST(rgba32f_roundtrip) {
    /* floats: avoid NaN payload changes by using finite values */
    float src[4 * 4 * 3], dst[4 * 4 * 3];
    for (int i = 0; i < 48; i++) src[i] = (float)i * 0.25f - 3.0f;
    GLuint t = new_tex(GL_TEXTURE_2D);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, 4, 3, 0, GL_RGBA, GL_FLOAT, src);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_FLOAT, dst);
    CHECK_GL_OK();
    CHECK_BYTES(dst, src, sizeof src);
    glDeleteTextures(1, &t);
}
TEST(rg16ui_roundtrip) { roundtrip(GL_RG16UI, GL_RG_INTEGER, GL_UNSIGNED_SHORT, 5, 4, 4, 4, "rg16ui"); }

TEST(depth32f_roundtrip) {
    float src[16], dst[16];
    for (int i = 0; i < 16; i++) src[i] = (float)i / 15.0f;
    GLuint t = new_tex(GL_TEXTURE_2D);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, 4, 4, 0, GL_DEPTH_COMPONENT, GL_FLOAT, src);
    CHECK_GL_OK();
    glGetTexImage(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT, GL_FLOAT, dst);
    CHECK_GL_OK();
    CHECK_BYTES(dst, src, sizeof src);
    glDeleteTextures(1, &t);
}

TEST(depth24_roundtrip) {
    float src[16], dst[16];
    for (int i = 0; i < 16; i++) src[i] = (float)i / 15.0f;
    GLuint t = new_tex(GL_TEXTURE_2D);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, 4, 4, 0, GL_DEPTH_COMPONENT, GL_FLOAT, src);
    CHECK_GL_OK();
    glGetTexImage(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT, GL_FLOAT, dst);
    CHECK_GL_OK();
    for (int i = 0; i < 16; i++)
        if (fabsf(dst[i] - src[i]) > 1e-5f) { FAILF("depth24 texel %d: %f vs %f", i, dst[i], src[i]); break; }
    glDeleteTextures(1, &t);
}

TEST(depth24_stencil8_roundtrip) {
    uint32_t src[16], dst[16];
    for (int i = 0; i < 16; i++) src[i] = ((uint32_t)(i * 0x111111) << 8) | (uint32_t)(i * 13 + 1);
    GLuint t = new_tex(GL_TEXTURE_2D);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH24_STENCIL8, 4, 4, 0, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, src);
    CHECK_GL_OK();
    glGetTexImage(GL_TEXTURE_2D, 0, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, dst);
    CHECK_GL_OK();
    for (int i = 0; i < 16; i++) {
        long dd = (long)(dst[i] >> 8) - (long)(src[i] >> 8);
        if ((dst[i] & 0xFF) != (src[i] & 0xFF) || dd > 2 || dd < -2) { FAILF("d24s8 texel %d: %08x vs %08x", i, dst[i], src[i]); break; }
    }
    /* the depth and stencil parts read separately */
    float d[16];
    uint8_t s[16];
    glGetTexImage(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT, GL_FLOAT, d);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, s);
    CHECK_GL_OK();
    for (int i = 0; i < 16; i++) CHECK_EQ_INT(s[i], (i * 13 + 1) & 0xFF);
    glDeleteTextures(1, &t);
}

TEST(depth32f_stencil8_roundtrip) {
    struct { float d; uint32_t s; } src[4], dst[4];
    for (int i = 0; i < 4; i++) { src[i].d = 0.25f * (float)i; src[i].s = (uint32_t)(i * 50 + 2); }
    GLuint t = new_tex(GL_TEXTURE_2D);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH32F_STENCIL8, 2, 2, 0, GL_DEPTH_STENCIL, GL_FLOAT_32_UNSIGNED_INT_24_8_REV, src);
    CHECK_GL_OK();
    glGetTexImage(GL_TEXTURE_2D, 0, GL_DEPTH_STENCIL, GL_FLOAT_32_UNSIGNED_INT_24_8_REV, dst);
    CHECK_GL_OK();
    for (int i = 0; i < 4; i++) {
        if (fabsf(dst[i].d - src[i].d) > 1e-6f || (dst[i].s & 0xFF) != src[i].s) { FAILF("d32fs8 texel %d: %f/%u vs %f/%u", i, dst[i].d, dst[i].s, src[i].d, src[i].s); break; }
    }
    glDeleteTextures(1, &t);
}

TEST(stencil8_roundtrip) { roundtrip(GL_STENCIL_INDEX8, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, 6, 3, 1, 1, "stencil8"); }

TEST(unpack_and_pack_state) {
    /* 4x4 source image inside rows of 8 pixels, starting at pixel (2, 1) */
    uint8_t src[8 * 6];
    fill(src, sizeof src, 5);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 8);
    glPixelStorei(GL_UNPACK_SKIP_PIXELS, 2);
    glPixelStorei(GL_UNPACK_SKIP_ROWS, 1);
    GLuint t = new_tex(GL_TEXTURE_2D);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, 4, 4, 0, GL_RED, GL_UNSIGNED_BYTE, src);
    CHECK_GL_OK();
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    glPixelStorei(GL_UNPACK_SKIP_PIXELS, 0);
    glPixelStorei(GL_UNPACK_SKIP_ROWS, 0);
    uint8_t dst[16];
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_UNSIGNED_BYTE, dst);
    CHECK_GL_OK();
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++)
            if (dst[y * 4 + x] != src[(y + 1) * 8 + x + 2]) { FAILF("texel %d,%d: %u vs %u", x, y, dst[y * 4 + x], src[(y + 1) * 8 + x + 2]); return; }
    /* download into a padded layout */
    uint8_t big[8 * 4];
    memset(big, 0xCC, sizeof big);
    glPixelStorei(GL_PACK_ROW_LENGTH, 8);
    glPixelStorei(GL_PACK_SKIP_PIXELS, 3);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_UNSIGNED_BYTE, big);
    glPixelStorei(GL_PACK_ROW_LENGTH, 0);
    glPixelStorei(GL_PACK_SKIP_PIXELS, 0);
    for (int y = 0; y < 4; y++) {
        for (int x = 0; x < 8; x++) {
            uint8_t want = (x >= 3 && x < 7) ? src[(y + 1) * 8 + (x - 3) + 2] : 0xCC;
            if (big[y * 8 + x] != want) { FAILF("padded %d,%d: %u vs %u", x, y, big[y * 8 + x], want); return; }
        }
    }
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glDeleteTextures(1, &t);
}

TEST(pbo_upload_and_download) {
    enum { W = 64, H = 4 };
    uint8_t src[W * H * 4], dst[W * H * 4], tmp[W * H * 4];
    fill(src, sizeof src, 9);
    GLuint b[2];
    glGenBuffers(2, b);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, b[0]);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, sizeof src + 16, NULL, GL_STREAM_DRAW);
    glBufferSubData(GL_PIXEL_UNPACK_BUFFER, 16, sizeof src, src);
    GLuint t = new_tex(GL_TEXTURE_2D);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, W, H, 0, GL_RGBA, GL_UNSIGNED_BYTE, (const void *)16);
    CHECK_GL_OK();
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    /* download into a pack buffer, then read the buffer */
    glBindBuffer(GL_PIXEL_PACK_BUFFER, b[1]);
    glBufferData(GL_PIXEL_PACK_BUFFER, sizeof dst + 8, NULL, GL_STREAM_READ);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, (void *)8);
    CHECK_GL_OK();
    glGetBufferSubData(GL_PIXEL_PACK_BUFFER, 8, sizeof dst, dst);
    CHECK_BYTES(dst, src, sizeof src);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    /* GPU-written unpack buffer: copy the pack buffer into the texture again through a copy buffer */
    glBindBuffer(GL_COPY_READ_BUFFER, b[1]);
    glBindBuffer(GL_COPY_WRITE_BUFFER, b[0]);
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 8, 0, sizeof src);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, b[0]);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, (const void *)0);
    CHECK_GL_OK();
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, tmp);
    CHECK_BYTES(tmp, src, sizeof src);
    glDeleteBuffers(2, b);
    glDeleteTextures(1, &t);
}

TEST(sub_image) {
    uint8_t zero[8 * 8 * 4], patch[2 * 3 * 4], dst[8 * 8 * 4];
    memset(zero, 0, sizeof zero);
    fill(patch, sizeof patch, 4);
    GLuint t = new_tex(GL_TEXTURE_2D);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, zero);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 3, 2, 2, 3, GL_RGBA, GL_UNSIGNED_BYTE, patch);
    CHECK_GL_OK();
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, dst);
    for (int y = 0; y < 8; y++)
        for (int x = 0; x < 8; x++) {
            int inside = x >= 3 && x < 5 && y >= 2 && y < 5;
            const uint8_t *want = inside ? patch + ((y - 2) * 2 + (x - 3)) * 4 : zero;
            if (memcmp(dst + (y * 8 + x) * 4, want, 4) != 0) { FAILF("texel %d,%d differs", x, y); return; }
        }
    EXPECT_ERROR(GL_INVALID_VALUE, glTexSubImage2D(GL_TEXTURE_2D, 0, 7, 0, 2, 1, GL_RGBA, GL_UNSIGNED_BYTE, patch));
    EXPECT_ERROR(GL_INVALID_OPERATION, glTexSubImage2D(GL_TEXTURE_2D, 1, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, patch));
    glDeleteTextures(1, &t);
}

TEST(depth_sub_image) {
    float full[16], patch[4] = {0.5f, 0.25f, 0.75f, 1.0f}, dst[16];
    for (int i = 0; i < 16; i++) full[i] = 0.0f;
    GLuint t = new_tex(GL_TEXTURE_2D);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, 4, 4, 0, GL_DEPTH_COMPONENT, GL_FLOAT, full);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 1, 1, 2, 2, GL_DEPTH_COMPONENT, GL_FLOAT, patch);
    CHECK_GL_OK();
    glGetTexImage(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT, GL_FLOAT, dst);
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++) {
            int inside = x >= 1 && x < 3 && y >= 1 && y < 3;
            float want = inside ? patch[(y - 1) * 2 + (x - 1)] : 0.0f;
            if (fabsf(dst[y * 4 + x] - want) > 1e-6f) { FAILF("depth texel %d,%d: %f vs %f", x, y, dst[y * 4 + x], want); return; }
        }
    glDeleteTextures(1, &t);
}

TEST(mipmap_generation) {
    uint8_t src[4 * 4], l1[4], l2[1];
    for (int i = 0; i < 16; i++) src[i] = (uint8_t)(i * 16);
    GLuint t = new_tex(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, 0x2700 /* NEAREST_MIPMAP_NEAREST */);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, 4, 4, 0, GL_RED, GL_UNSIGNED_BYTE, src);
    glGenerateMipmap(GL_TEXTURE_2D);
    CHECK_GL_OK();
    GLint w = 0;
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 1, GL_TEXTURE_WIDTH, &w);
    CHECK_EQ_INT(w, 2);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 2, GL_TEXTURE_WIDTH, &w);
    CHECK_EQ_INT(w, 1);
    glGetTexImage(GL_TEXTURE_2D, 1, GL_RED, GL_UNSIGNED_BYTE, l1);
    for (int y = 0; y < 2; y++)
        for (int x = 0; x < 2; x++) {
            int sum = src[(2 * y) * 4 + 2 * x] + src[(2 * y) * 4 + 2 * x + 1] + src[(2 * y + 1) * 4 + 2 * x] + src[(2 * y + 1) * 4 + 2 * x + 1];
            int want = (sum + 2) / 4;
            if (abs(l1[y * 2 + x] - want) > 1) FAILF("level 1 texel %d,%d: %u vs %d", x, y, l1[y * 2 + x], want);
        }
    glGetTexImage(GL_TEXTURE_2D, 2, GL_RED, GL_UNSIGNED_BYTE, l2);
    int avg = (l1[0] + l1[1] + l1[2] + l1[3] + 2) / 4;
    CHECK(abs(l2[0] - avg) <= 1);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glDeleteTextures(1, &t);
}

TEST(copy_image_region_and_reinterpretation) {
    uint8_t src[8 * 8 * 4], dst[8 * 8 * 4], out[8 * 8 * 4];
    fill(src, sizeof src, 2);
    memset(dst, 0, sizeof dst);
    GLuint a = new_tex(GL_TEXTURE_2D), b = new_tex(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, a);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, src);
    glBindTexture(GL_TEXTURE_2D, b);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, dst);
    glCopyImageSubData(a, GL_TEXTURE_2D, 0, 1, 2, 0, b, GL_TEXTURE_2D, 0, 4, 3, 0, 3, 4, 1);
    CHECK_GL_OK();
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, out);
    for (int y = 0; y < 8; y++)
        for (int x = 0; x < 8; x++) {
            int inside = x >= 4 && x < 7 && y >= 3 && y < 7;
            const uint8_t *want = inside ? src + ((y - 3 + 2) * 8 + (x - 4 + 1)) * 4 : dst;
            if (memcmp(out + (y * 8 + x) * 4, want, 4) != 0) { FAILF("copy texel %d,%d differs", x, y); goto next; }
        }
next:;
    /* RGBA8 -> R32UI keeps the bits */
    GLuint c = new_tex(GL_TEXTURE_2D);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R32UI, 8, 8, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, dst);
    glCopyImageSubData(a, GL_TEXTURE_2D, 0, 0, 0, 0, c, GL_TEXTURE_2D, 0, 0, 0, 0, 8, 8, 1);
    CHECK_GL_OK();
    uint32_t words[64];
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, words);
    CHECK_BYTES(words, src, sizeof src);
    EXPECT_ERROR(GL_INVALID_VALUE, glCopyImageSubData(a, GL_TEXTURE_2D, 0, 6, 0, 0, b, GL_TEXTURE_2D, 0, 0, 0, 0, 4, 1, 1));
    glDeleteTextures(1, &a);
    glDeleteTextures(1, &b);
    glDeleteTextures(1, &c);
}

TEST(depth_copy_image) {
    float src[16], out[16];
    for (int i = 0; i < 16; i++) src[i] = (float)i / 16.0f;
    GLuint a = new_tex(GL_TEXTURE_2D), b = new_tex(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, a);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, 4, 4, 0, GL_DEPTH_COMPONENT, GL_FLOAT, src);
    glBindTexture(GL_TEXTURE_2D, b);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, 4, 4, 0, GL_DEPTH_COMPONENT, GL_FLOAT, NULL);
    glCopyImageSubData(a, GL_TEXTURE_2D, 0, 0, 0, 0, b, GL_TEXTURE_2D, 0, 0, 0, 0, 4, 4, 1);
    CHECK_GL_OK();
    glGetTexImage(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT, GL_FLOAT, out);
    CHECK_BYTES(out, src, sizeof src);
    glDeleteTextures(1, &a);
    glDeleteTextures(1, &b);
}

TEST(queries_and_errors) {
    GLuint t = new_tex(GL_TEXTURE_2D);
    uint8_t px[16] = {0};
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    GLint v = 0;
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_INTERNAL_FORMAT, &v);
    CHECK_EQ_INT(v, GL_RGBA8);
    glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, &v);
    CHECK_EQ_INT(v, GL_NEAREST);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &v);
    CHECK_EQ_INT(v, t);
    EXPECT_ERROR(GL_INVALID_OPERATION, glBindTexture(GL_TEXTURE_3D, t));
    EXPECT_ERROR(GL_INVALID_ENUM, glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, 1));
    EXPECT_ERROR(GL_INVALID_VALUE, glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, -1, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, px));
    EXPECT_ERROR(GL_INVALID_OPERATION, glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, px));
    /* immutable storage */
    GLuint s = new_tex(GL_TEXTURE_2D);
    glTexStorage2D(GL_TEXTURE_2D, 2, GL_RGBA8, 4, 4);
    CHECK_GL_OK();
    EXPECT_ERROR(GL_INVALID_OPERATION, glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL));
    glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_IMMUTABLE_FORMAT, &v);
    CHECK_EQ_INT(v, 1);
    /* internal format queries */
    GLint n = -1, samples[8] = {0};
    glGetInternalformativ(GL_RENDERBUFFER, GL_RGBA8, GL_NUM_SAMPLE_COUNTS, 1, &n);
    CHECK_GL_OK();
    CHECK(n >= 1);
    glGetInternalformativ(GL_RENDERBUFFER, GL_RGBA8, GL_SAMPLES, 8, samples);
    CHECK(samples[0] >= 4);
    glGetInternalformativ(GL_TEXTURE_2D, GL_RGBA8, GL_INTERNALFORMAT_SUPPORTED, 1, &v);
    CHECK_EQ_INT(v, 1);
    glDeleteTextures(1, &t);
    glDeleteTextures(1, &s);
}

/* RGBA8 seen as R32UI through glTextureView: the copies of the alias group stay in sync */
#ifndef GL_FRAMEBUFFER
#define GL_FRAMEBUFFER 0x8D40
#endif
#ifndef GL_COLOR_ATTACHMENT0
#define GL_COLOR_ATTACHMENT0 0x8CE0
#endif
#ifndef GL_COLOR
#define GL_COLOR 0x1800
#endif
#ifndef GL_RED_INTEGER
#define GL_RED_INTEGER 0x8D94
#endif
void glTextureView(GLuint, GLenum, GLuint, GLenum, GLuint, GLuint, GLuint, GLuint);
void glGenFramebuffers(GLsizei, GLuint *);
void glBindFramebuffer(GLenum, GLuint);
void glDeleteFramebuffers(GLsizei, const GLuint *);
void glFramebufferTexture2D(GLenum, GLenum, GLenum, GLuint, GLint);
void glClearBufferuiv(GLenum, GLint, const GLuint *);

TEST(texture_view_alias_group_sync) {
    uint8_t src[4 * 4 * 4];
    fill(src, sizeof src, 5);
    GLuint orig = new_tex(GL_TEXTURE_2D);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 4, 4);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, src);
    CHECK_GL_OK();
    GLuint view = 0;
    glGenTextures(1, &view);
    glTextureView(view, GL_TEXTURE_2D, orig, GL_R32UI, 0, 1, 0, 1);
    CHECK_GL_OK();
    /* upload through the original, read through the view: the packed bits */
    uint32_t words[16];
    memset(words, 0, sizeof words);
    glBindTexture(GL_TEXTURE_2D, view);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, words);
    CHECK_GL_OK();
    CHECK_BYTES(words, src, sizeof src);
    /* render (clear through an FBO) into the view, read through the original */
    GLuint f = 0;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, view, 0);
    GLuint v[4] = {0x04030201u, 0, 0, 0};
    glClearBufferuiv(GL_COLOR, 0, v);
    CHECK_GL_OK();
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    uint8_t out[4 * 4 * 4];
    memset(out, 0, sizeof out);
    glBindTexture(GL_TEXTURE_2D, orig);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, out);
    CHECK_GL_OK();
    for (int i = 0; i < 16; i++) {
        CHECK_EQ_INT(out[i * 4 + 0], 1);
        CHECK_EQ_INT(out[i * 4 + 1], 2);
        CHECK_EQ_INT(out[i * 4 + 2], 3);
        CHECK_EQ_INT(out[i * 4 + 3], 4);
    }
    glDeleteFramebuffers(1, &f);
    glDeleteTextures(1, &view);
    glDeleteTextures(1, &orig);
}
