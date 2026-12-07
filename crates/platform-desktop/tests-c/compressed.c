/* Compressed texture tests: uploading BCn / ETC2 / ASTC / FXT1 blocks, block readbacks (glGetCompressedTexImage and
 * friends), partial updates, level sizes, mipmap generation, online compression, decoding through glGetTexImage,
 * PBO transfers, the compressed pixel storage state, copies and errors. */
#include "check.h"

void glCompressedTexImage2D(GLenum, GLint, GLenum, GLsizei, GLsizei, GLint, GLsizei, const void *);
void glCompressedTexImage3D(GLenum, GLint, GLenum, GLsizei, GLsizei, GLsizei, GLint, GLsizei, const void *);
void glCompressedTexSubImage2D(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLsizei, const void *);
void glGetCompressedTexImage(GLenum, GLint, void *);
void glGetnCompressedTexImage(GLenum, GLint, GLsizei, void *);
void glGetCompressedTextureImage(GLuint, GLint, GLsizei, void *);
void glGetCompressedTextureSubImage(GLuint, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLsizei, void *);
void glCompressedTextureSubImage2D(GLuint, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLsizei, const void *);
void glGetTextureSubImage(GLuint, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLenum, GLenum, GLsizei, void *);
void glCreateTextures(GLenum, GLsizei, GLuint *);
void glTextureStorage2D(GLuint, GLsizei, GLenum, GLsizei, GLsizei);

#ifndef GL_TEXTURE_2D_ARRAY
#define GL_TEXTURE_2D_ARRAY 0x8C1A
#endif
#ifndef GL_TEXTURE_HEIGHT
#define GL_TEXTURE_HEIGHT 0x1001
#endif
#ifndef GL_TEXTURE_INTERNAL_FORMAT
#define GL_TEXTURE_INTERNAL_FORMAT 0x1003
#endif
#define GL_TEXTURE_COMPRESSED 0x86A1
#define GL_TEXTURE_COMPRESSED_IMAGE_SIZE 0x86A0
#define GL_COMPRESSED_RGB_S3TC_DXT1_EXT 0x83F0
#define GL_COMPRESSED_RGBA_S3TC_DXT1_EXT 0x83F1
#define GL_COMPRESSED_RGBA_S3TC_DXT3_EXT 0x83F2
#define GL_COMPRESSED_RGBA_S3TC_DXT5_EXT 0x83F3
#define GL_COMPRESSED_RED_RGTC1 0x8DBB
#define GL_COMPRESSED_RG_RGTC2 0x8DBD
#define GL_COMPRESSED_SIGNED_RG_RGTC2 0x8DBE
#define GL_COMPRESSED_RGBA_BPTC_UNORM 0x8E8C
#define GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT 0x8E8F
#define GL_COMPRESSED_RGB8_ETC2 0x9274
#define GL_COMPRESSED_RGBA8_ETC2_EAC 0x9278
#define GL_COMPRESSED_R11_EAC 0x9270
#define GL_COMPRESSED_RGBA_ASTC_4x4_KHR 0x93B0
#define GL_COMPRESSED_RGBA_ASTC_8x8_KHR 0x93B7
#define GL_COMPRESSED_RGBA_FXT1_3DFX 0x86B1
#define GL_UNPACK_ROW_LENGTH_ 0x0CF2
#define GL_UNPACK_SKIP_PIXELS_ 0x0CF4
#define GL_UNPACK_COMPRESSED_BLOCK_WIDTH 0x9127
#define GL_UNPACK_COMPRESSED_BLOCK_HEIGHT 0x9128
#define GL_UNPACK_COMPRESSED_BLOCK_DEPTH 0x9129
#define GL_UNPACK_COMPRESSED_BLOCK_SIZE 0x912A
#define GL_PACK_COMPRESSED_BLOCK_WIDTH 0x912B
#define GL_PACK_COMPRESSED_BLOCK_HEIGHT 0x912C
#define GL_PACK_COMPRESSED_BLOCK_DEPTH 0x912D
#define GL_PACK_COMPRESSED_BLOCK_SIZE 0x912E
#define GL_PACK_ROW_LENGTH_ 0x0D02
#define GL_PACK_SKIP_PIXELS_ 0x0D04

static GLuint new_tex(GLenum target) {
    GLuint t = 0;
    glGenTextures(1, &t);
    glBindTexture(target, t);
    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    return t;
}

static void fill(uint8_t *p, size_t n, unsigned seed) {
    unsigned s = seed * 2654435761u + 12345u;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        p[i] = (uint8_t)(s >> 24);
    }
}

static int nblocks(int texels, int block) { return (texels + block - 1) / block; }

static size_t image_bytes(int w, int h, int bw, int bh, int bytes) {
    return (size_t)nblocks(w, bw) * nblocks(h, bh) * bytes;
}

/* upload random blocks, read them back as blocks and compare, check the level queries */
static void blocks_roundtrip(GLenum fmt, int w, int h, int bw, int bh, int bytes, const char *name) {
    size_t n = image_bytes(w, h, bw, bh, bytes);
    uint8_t *src = malloc(n), *dst = malloc(n + 8);
    fill(src, n, (unsigned)fmt);
    memset(dst, 0x5A, n + 8);
    GLuint t = new_tex(GL_TEXTURE_2D);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, fmt, w, h, 0, (GLsizei)n, src);
    if (glGetError() != GL_NO_ERROR) { FAILF("%s: upload failed", name); goto done; }
    glGetCompressedTexImage(GL_TEXTURE_2D, 0, dst);
    CHECK_GL_OK();
    if (!check_bytes(__FILE__, __LINE__, dst, src, n, name)) goto done;
    for (int i = 0; i < 8; i++) CHECK(dst[n + i] == 0x5A);
    GLint v = 0;
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_COMPRESSED, &v);
    CHECK_EQ_INT(v, 1);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_COMPRESSED_IMAGE_SIZE, &v);
    CHECK_EQ_INT(v, (long long)n);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &v);
    CHECK_EQ_INT(v, w);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT, &v);
    CHECK_EQ_INT(v, h);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_INTERNAL_FORMAT, &v);
    CHECK_EQ_INT(v, fmt);
    CHECK_GL_OK();
done:
    glDeleteTextures(1, &t);
    free(src);
    free(dst);
}

TEST(s3tc_blocks) {
    blocks_roundtrip(GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 16, 8, 4, 4, 8, "dxt1");
    blocks_roundtrip(GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 13, 7, 4, 4, 8, "rgb dxt1 13x7");
    blocks_roundtrip(GL_COMPRESSED_RGBA_S3TC_DXT3_EXT, 9, 9, 4, 4, 16, "dxt3 9x9");
    blocks_roundtrip(GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 5, 5, 4, 4, 16, "dxt5 5x5");
    blocks_roundtrip(GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 1, 1, 4, 4, 16, "dxt5 1x1");
}
TEST(rgtc_and_bptc_blocks) {
    blocks_roundtrip(GL_COMPRESSED_RED_RGTC1, 12, 8, 4, 4, 8, "rgtc1");
    blocks_roundtrip(GL_COMPRESSED_RG_RGTC2, 7, 5, 4, 4, 16, "rgtc2");
    blocks_roundtrip(GL_COMPRESSED_SIGNED_RG_RGTC2, 8, 4, 4, 4, 16, "signed rgtc2");
    blocks_roundtrip(GL_COMPRESSED_RGBA_BPTC_UNORM, 10, 6, 4, 4, 16, "bptc");
    blocks_roundtrip(GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT, 8, 8, 4, 4, 16, "bptc float");
}
TEST(etc2_and_astc_blocks) {
    /* the device decodes these on the CPU (NVIDIA has neither): the blocks are kept for the readback */
    blocks_roundtrip(GL_COMPRESSED_RGB8_ETC2, 9, 5, 4, 4, 8, "etc2 rgb");
    blocks_roundtrip(GL_COMPRESSED_RGBA8_ETC2_EAC, 8, 8, 4, 4, 16, "etc2 eac rgba");
    blocks_roundtrip(GL_COMPRESSED_R11_EAC, 6, 6, 4, 4, 8, "eac r11");
    blocks_roundtrip(GL_COMPRESSED_RGBA_ASTC_4x4_KHR, 10, 10, 4, 4, 16, "astc 4x4");
    blocks_roundtrip(GL_COMPRESSED_RGBA_ASTC_8x8_KHR, 20, 9, 8, 8, 16, "astc 8x8");
}
TEST(fxt1_blocks) { blocks_roundtrip(GL_COMPRESSED_RGBA_FXT1_3DFX, 17, 6, 8, 4, 16, "fxt1"); }

/* sub-image updates keep the other blocks, also at partial edge blocks */
TEST(sub_image_updates) {
    const GLenum fmt = GL_COMPRESSED_RGBA_S3TC_DXT5_EXT;
    uint8_t a[6 * 16], b[2 * 16], got[6 * 16], want[6 * 16];
    fill(a, sizeof a, 1);
    fill(b, sizeof b, 2);
    GLuint t = new_tex(GL_TEXTURE_2D);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, fmt, 12, 8, 0, sizeof a, a);
    glCompressedTexSubImage2D(GL_TEXTURE_2D, 0, 4, 4, 8, 4, fmt, sizeof b, b);
    CHECK_GL_OK();
    memcpy(want, a, sizeof a);
    memcpy(want + 4 * 16, b, sizeof b); /* second block row, blocks 1 and 2 */
    glGetCompressedTexImage(GL_TEXTURE_2D, 0, got);
    CHECK_GL_OK();
    CHECK_BYTES(got, want, sizeof want);
    glDeleteTextures(1, &t);

    /* 10x6: the last block column / row are partial; regions may end at the image edge */
    uint8_t c[6 * 16], d[2 * 16];
    fill(c, sizeof c, 3);
    fill(d, sizeof d, 4);
    t = new_tex(GL_TEXTURE_2D);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, fmt, 10, 6, 0, sizeof c, c);
    glCompressedTexSubImage2D(GL_TEXTURE_2D, 0, 8, 0, 2, 6, fmt, sizeof d, d);
    CHECK_GL_OK();
    memcpy(want, c, sizeof c);
    memcpy(want + 2 * 16, d, 16);
    memcpy(want + 5 * 16, d + 16, 16);
    glGetCompressedTexImage(GL_TEXTURE_2D, 0, got);
    CHECK_BYTES(got, want, sizeof want);
    CHECK_GL_OK();
    glDeleteTextures(1, &t);
}

/* levels of one texture, down to levels smaller than a block */
TEST(mip_levels_of_blocks) {
    const GLenum fmt = GL_COMPRESSED_RGBA_S3TC_DXT1_EXT;
    int w = 16;
    uint8_t *lv[5];
    GLuint t = new_tex(GL_TEXTURE_2D);
    for (int l = 0; l < 5; l++, w = w > 1 ? w / 2 : 1) {
        size_t n = image_bytes(w, w, 4, 4, 8);
        lv[l] = malloc(n);
        fill(lv[l], n, 10 + l);
        glCompressedTexImage2D(GL_TEXTURE_2D, l, fmt, w, w, 0, (GLsizei)n, lv[l]);
        CHECK_GL_OK();
    }
    w = 16;
    for (int l = 0; l < 5; l++, w = w > 1 ? w / 2 : 1) {
        size_t n = image_bytes(w, w, 4, 4, 8);
        uint8_t *got = malloc(n);
        glGetCompressedTexImage(GL_TEXTURE_2D, l, got);
        CHECK_GL_OK();
        if (!check_bytes(__FILE__, __LINE__, got, lv[l], n, "level")) FAILF("level %d", l);
        GLint size = 0;
        glGetTexLevelParameteriv(GL_TEXTURE_2D, l, GL_TEXTURE_COMPRESSED_IMAGE_SIZE, &size);
        CHECK_EQ_INT(size, (long long)n);
        free(got);
        free(lv[l]);
    }
    glDeleteTextures(1, &t);
}

/* a 257 wide image is padded to whole blocks on the GPU: the mip chain keeps GL's sizes */
TEST(npot_levels) {
    const GLenum fmt = GL_COMPRESSED_RGBA_S3TC_DXT1_EXT;
    GLuint t = new_tex(GL_TEXTURE_2D);
    int w = 257;
    for (int l = 0; l < 4; l++, w = w > 1 ? w / 2 : 1) {
        size_t n = image_bytes(w, w, 4, 4, 8);
        uint8_t *src = malloc(n), *got = malloc(n);
        fill(src, n, 20 + l);
        glCompressedTexImage2D(GL_TEXTURE_2D, l, fmt, w, w, 0, (GLsizei)n, src);
        CHECK_GL_OK();
        glGetCompressedTexImage(GL_TEXTURE_2D, l, got);
        CHECK_GL_OK();
        check_bytes(__FILE__, __LINE__, got, src, n, "npot level");
        free(src);
        free(got);
    }
    glDeleteTextures(1, &t);
}

/* glGenerateMipmap of a compressed texture builds the levels on the CPU: a solid red base stays solid red */
TEST(generate_mipmap_of_solid_color) {
    const GLenum fmt = GL_COMPRESSED_RGBA_S3TC_DXT1_EXT;
    uint8_t blk[8] = { 0x00, 0xF8, 0x00, 0xF8, 0, 0, 0, 0 }; /* c0 = c1 = pure red, index 0 */
    uint8_t base[16 * 8];
    for (int i = 0; i < 16; i++) memcpy(base + i * 8, blk, 8);
    GLuint t = new_tex(GL_TEXTURE_2D);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, fmt, 16, 16, 0, sizeof base, base);
    glGenerateMipmap(GL_TEXTURE_2D);
    CHECK_GL_OK();
    for (int l = 1; l <= 4; l++) {
        int w = 16 >> l;
        size_t n = image_bytes(w, w, 4, 4, 8);
        uint8_t *got = malloc(n);
        glGetCompressedTexImage(GL_TEXTURE_2D, l, got);
        CHECK_GL_OK();
        for (size_t b = 0; b < n / 8; b++)
            if (memcmp(got + b * 8, blk, 8) != 0) { FAILF("level %d block %zu is not solid red", l, b); break; }
        free(got);
    }
    glDeleteTextures(1, &t);
}

/* online compression: uncompressed data into a compressed internal format, read back as blocks and decoded */
TEST(online_compression_and_decoding) {
    uint8_t px[16 * 4], out[16 * 4];
    for (int i = 0; i < 16; i++) { px[i * 4] = 200; px[i * 4 + 1] = 100; px[i * 4 + 2] = 50; px[i * 4 + 3] = 255; }
    GLuint t = new_tex(GL_TEXTURE_2D);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_GL_OK();
    GLint v = 0;
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_COMPRESSED, &v);
    CHECK_EQ_INT(v, 1);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_COMPRESSED_IMAGE_SIZE, &v);
    CHECK_EQ_INT(v, 16);
    uint8_t blk[16];
    glGetCompressedTexImage(GL_TEXTURE_2D, 0, blk);
    CHECK_GL_OK();
    CHECK(blk[0] == 255 && blk[1] == 255); /* constant alpha: both BC4 endpoints 255 */
    /* glGetTexImage returns decoded texels of the nearest representable colors */
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, out);
    CHECK_GL_OK();
    for (int i = 0; i < 16; i++)
        if (abs(out[i * 4] - 200) > 8 || abs(out[i * 4 + 1] - 100) > 6 || abs(out[i * 4 + 2] - 50) > 8 || out[i * 4 + 3] != 255) {
            FAILF("texel %d decodes to %d %d %d %d", i, out[i * 4], out[i * 4 + 1], out[i * 4 + 2], out[i * 4 + 3]);
            break;
        }
    /* uncompressed data into a format without an encoder is an error */
    EXPECT_ERROR(GL_INVALID_OPERATION, glTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGB8_ETC2, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, px));
    glDeleteTextures(1, &t);
}

TEST(decode_known_blocks) {
    /* BC1: c0 = pure red, c1 = pure blue, indices 0 (c0), 1 (c1), 2 (2/3 c0 + 1/3 c1), 3 (1/3 c0 + 2/3 c1) */
    uint8_t blk[8] = { 0x00, 0xF8, 0x1F, 0x00, 0xE4, 0xE4, 0xE4, 0xE4 };
    uint8_t out[16 * 4];
    GLuint t = new_tex(GL_TEXTURE_2D);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 4, 4, 0, 8, blk);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, out);
    CHECK_GL_OK();
    CHECK(abs(out[0] - 255) <= 1 && out[1] <= 1 && out[2] <= 1 && out[3] == 255);     /* index 0: red */
    CHECK(out[4] <= 1 && out[5] <= 1 && abs(out[6] - 255) <= 1 && out[7] == 255);     /* index 1: blue */
    CHECK(abs(out[8] - 170) <= 2 && abs(out[10] - 85) <= 2);                           /* index 2 */
    CHECK(abs(out[12] - 85) <= 2 && abs(out[14] - 170) <= 2);                          /* index 3 */
    /* a sub-region of the decoded image */
    uint8_t part[2 * 4];
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glGetTextureSubImage(t, 0, 1, 1, 0, 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, sizeof part, part);
    CHECK_GL_OK();
    CHECK_BYTES(part, out + (4 + 1) * 4, 8);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glDeleteTextures(1, &t);
}

/* compressed data from / to pixel buffers */
TEST(pixel_buffers) {
    const GLenum fmt = GL_COMPRESSED_RGBA_S3TC_DXT3_EXT;
    uint8_t src[4 * 16 + 24], got[4 * 16];
    fill(src, sizeof src, 7);
    GLuint b[2], t = new_tex(GL_TEXTURE_2D);
    glGenBuffers(2, b);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, b[0]);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, sizeof src, src, GL_STATIC_DRAW);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, fmt, 8, 8, 0, 4 * 16, (const void *)24);
    CHECK_GL_OK();
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, b[1]);
    glBufferData(GL_PIXEL_PACK_BUFFER, sizeof got + 8, NULL, GL_STATIC_DRAW);
    glGetCompressedTexImage(GL_TEXTURE_2D, 0, (void *)8);
    CHECK_GL_OK();
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, b[1]);
    glGetBufferSubData(GL_PIXEL_PACK_BUFFER, 8, sizeof got, got);
    CHECK_BYTES(got, src + 24, sizeof got);
    /* a range past the end of the buffer */
    glGetCompressedTexImage(GL_TEXTURE_2D, 0, (void *)16);
    CHECK_GL_ERROR(GL_INVALID_OPERATION);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    glDeleteBuffers(2, b);
    glDeleteTextures(1, &t);
}

/* GL_UNPACK_COMPRESSED_BLOCK_*: take blocks out of a larger client image */
TEST(compressed_pixel_storage) {
    const GLenum fmt = GL_COMPRESSED_RGBA_S3TC_DXT1_EXT;
    uint8_t big[4 * 8 * 2]; /* 4 blocks per row, 2 block rows */
    uint8_t got[2 * 8];
    fill(big, sizeof big, 9);
    GLuint t = new_tex(GL_TEXTURE_2D);
    glPixelStorei(GL_UNPACK_COMPRESSED_BLOCK_WIDTH, 4);
    glPixelStorei(GL_UNPACK_COMPRESSED_BLOCK_HEIGHT, 4);
    glPixelStorei(GL_UNPACK_COMPRESSED_BLOCK_DEPTH, 1);
    glPixelStorei(GL_UNPACK_COMPRESSED_BLOCK_SIZE, 8);
    glPixelStorei(GL_UNPACK_ROW_LENGTH_, 16);
    glPixelStorei(GL_UNPACK_SKIP_PIXELS_, 4);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, fmt, 8, 4, 0, 16, big);
    CHECK_GL_OK();
    glPixelStorei(GL_UNPACK_COMPRESSED_BLOCK_WIDTH, 0);
    glPixelStorei(GL_UNPACK_COMPRESSED_BLOCK_HEIGHT, 0);
    glPixelStorei(GL_UNPACK_COMPRESSED_BLOCK_DEPTH, 0);
    glPixelStorei(GL_UNPACK_COMPRESSED_BLOCK_SIZE, 0);
    glPixelStorei(GL_UNPACK_ROW_LENGTH_, 0);
    glPixelStorei(GL_UNPACK_SKIP_PIXELS_, 0);
    glGetCompressedTexImage(GL_TEXTURE_2D, 0, got);
    CHECK_BYTES(got, big + 8, sizeof got); /* blocks 1 and 2 of the first block row */
    /* the pack side: write the two blocks with a row length of 4 blocks and 1 block skipped */
    uint8_t out[4 * 8];
    memset(out, 0xEE, sizeof out);
    glPixelStorei(GL_PACK_COMPRESSED_BLOCK_WIDTH, 4);
    glPixelStorei(GL_PACK_COMPRESSED_BLOCK_HEIGHT, 4);
    glPixelStorei(GL_PACK_COMPRESSED_BLOCK_DEPTH, 1);
    glPixelStorei(GL_PACK_COMPRESSED_BLOCK_SIZE, 8);
    glPixelStorei(GL_PACK_ROW_LENGTH_, 16);
    glPixelStorei(GL_PACK_SKIP_PIXELS_, 4);
    glGetCompressedTexImage(GL_TEXTURE_2D, 0, out);
    CHECK_GL_OK();
    CHECK_BYTES(out + 8, got, 16);
    for (int i = 0; i < 8; i++) CHECK(out[i] == 0xEE);
    for (int i = 24; i < 32; i++) CHECK(out[i] == 0xEE);
    glPixelStorei(GL_PACK_COMPRESSED_BLOCK_WIDTH, 0);
    glPixelStorei(GL_PACK_COMPRESSED_BLOCK_HEIGHT, 0);
    glPixelStorei(GL_PACK_COMPRESSED_BLOCK_DEPTH, 0);
    glPixelStorei(GL_PACK_COMPRESSED_BLOCK_SIZE, 0);
    glPixelStorei(GL_PACK_ROW_LENGTH_, 0);
    glPixelStorei(GL_PACK_SKIP_PIXELS_, 0);
    glDeleteTextures(1, &t);
}

TEST(arrays_cube_maps_and_3d) {
    /* 2D array: three 8x4 layers */
    uint8_t arr[3 * 2 * 8], got[3 * 2 * 8];
    fill(arr, sizeof arr, 11);
    GLuint t = new_tex(GL_TEXTURE_2D_ARRAY);
    glCompressedTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 8, 4, 3, 0, sizeof arr, arr);
    CHECK_GL_OK();
    glGetCompressedTexImage(GL_TEXTURE_2D_ARRAY, 0, got);
    CHECK_GL_OK();
    CHECK_BYTES(got, arr, sizeof arr);
    glDeleteTextures(1, &t);
    /* cube map: one block per face */
    uint8_t faces[6][8], f[8];
    t = new_tex(GL_TEXTURE_CUBE_MAP);
    for (int i = 0; i < 6; i++) {
        fill(faces[i], 8, 30 + i);
        glCompressedTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 4, 4, 0, 8, faces[i]);
    }
    CHECK_GL_OK();
    for (int i = 0; i < 6; i++) {
        glGetCompressedTexImage(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, 0, f);
        CHECK_GL_OK();
        CHECK_BYTES(f, faces[i], 8);
    }
    glDeleteTextures(1, &t);
    /* 3D: BPTC allows it */
    uint8_t vol[2 * 16], vgot[2 * 16];
    fill(vol, sizeof vol, 12);
    t = new_tex(GL_TEXTURE_3D);
    glCompressedTexImage3D(GL_TEXTURE_3D, 0, GL_COMPRESSED_RGBA_BPTC_UNORM, 4, 4, 2, 0, sizeof vol, vol);
    CHECK_GL_OK();
    glGetCompressedTexImage(GL_TEXTURE_3D, 0, vgot);
    CHECK_BYTES(vgot, vol, sizeof vol);
    glDeleteTextures(1, &t);
}

TEST(immutable_storage_and_dsa) {
    const GLenum fmt = GL_COMPRESSED_RGBA_BPTC_UNORM;
    GLuint t = 0;
    glCreateTextures(GL_TEXTURE_2D, 1, &t);
    glTextureStorage2D(t, 3, fmt, 10, 10);
    CHECK_GL_OK();
    uint8_t blk[16], got[16 * 2];
    fill(blk, sizeof blk, 13);
    glCompressedTextureSubImage2D(t, 2, 0, 0, 2, 2, fmt, 16, blk);
    CHECK_GL_OK();
    glGetCompressedTextureImage(t, 2, 16, got);
    CHECK_GL_OK();
    CHECK_BYTES(got, blk, 16);
    glGetCompressedTextureSubImage(t, 2, 0, 0, 0, 2, 2, 1, 16, got);
    CHECK_GL_OK();
    CHECK_BYTES(got, blk, 16);
    /* bufSize too small */
    glGetCompressedTextureImage(t, 2, 15, got);
    CHECK_GL_ERROR(GL_INVALID_OPERATION);
    glDeleteTextures(1, &t);
}

TEST(copy_blocks_to_texels) {
    const GLenum fmt = GL_COMPRESSED_RGBA_S3TC_DXT5_EXT;
    uint8_t blocks[4 * 16];
    fill(blocks, sizeof blocks, 14);
    GLuint a = new_tex(GL_TEXTURE_2D), u = 0;
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, fmt, 8, 8, 0, sizeof blocks, blocks);
    GLenum err = glGetError();
    CHECK(err == GL_NO_ERROR);
    glGenTextures(1, &u);
    glBindTexture(GL_TEXTURE_2D, u);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32UI, 2, 2);
    CHECK_GL_OK();
    glCopyImageSubData(a, GL_TEXTURE_2D, 0, 0, 0, 0, u, GL_TEXTURE_2D, 0, 0, 0, 0, 8, 8, 1);
    CHECK_GL_OK();
    uint32_t got[2 * 2 * 4];
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA_INTEGER, GL_UNSIGNED_INT, got);
    CHECK_GL_OK();
    CHECK_BYTES(got, blocks, sizeof blocks);
    glDeleteTextures(1, &a);
    glDeleteTextures(1, &u);
}

TEST(errors) {
    uint8_t blk[16] = { 0 };
    GLuint t = new_tex(GL_TEXTURE_2D);
    EXPECT_ERROR(GL_INVALID_VALUE, glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 4, 4, 0, 8, blk));
    EXPECT_ERROR(GL_INVALID_VALUE, glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 4, 4, 1, 16, blk));
    EXPECT_ERROR(GL_INVALID_ENUM, glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, 16, blk));
    EXPECT_ERROR(GL_INVALID_ENUM, glCompressedTexImage2D(GL_TEXTURE_3D, 0, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 4, 4, 0, 16, blk));
    EXPECT_ERROR(GL_INVALID_VALUE, glCompressedTexImage2D(GL_TEXTURE_2D, -1, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 4, 4, 0, 16, blk));
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 8, 8, 0, 64, NULL); /* storage only */
    CHECK_GL_OK();
    uint8_t big[64] = { 0 };
    EXPECT_ERROR(GL_INVALID_OPERATION, glCompressedTexSubImage2D(GL_TEXTURE_2D, 0, 2, 0, 4, 4, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 16, blk));
    EXPECT_ERROR(GL_INVALID_OPERATION, glCompressedTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 4, 4, GL_COMPRESSED_RGBA_S3TC_DXT3_EXT, 16, blk));
    EXPECT_ERROR(GL_INVALID_VALUE, glCompressedTexSubImage2D(GL_TEXTURE_2D, 0, 4, 4, 8, 8, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 64, big));
    EXPECT_ERROR(GL_INVALID_OPERATION, glCompressedTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 2, 2, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 16, blk));
    EXPECT_ERROR(GL_INVALID_VALUE, glGetCompressedTexImage(GL_TEXTURE_2D, 5, big));
    EXPECT_ERROR(GL_INVALID_OPERATION, glGetnCompressedTexImage(GL_TEXTURE_2D, 0, 63, big));
    glGetnCompressedTexImage(GL_TEXTURE_2D, 0, 64, big);
    CHECK_GL_OK();
    /* an uncompressed texture has no compressed image */
    GLuint u = new_tex(GL_TEXTURE_2D);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, big);
    EXPECT_ERROR(GL_INVALID_OPERATION, glGetCompressedTexImage(GL_TEXTURE_2D, 0, big));
    GLint v = -1;
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_COMPRESSED, &v);
    CHECK_EQ_INT(v, 0);
    EXPECT_ERROR(GL_INVALID_OPERATION, glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_COMPRESSED_IMAGE_SIZE, &v));
    glDeleteTextures(1, &t);
    glDeleteTextures(1, &u);
}
