/* Sparse resources (ARB_sparse_texture / ARB_sparse_texture2 / ARB_sparse_buffer): virtual page size queries,
 * texture parameters and storage rules, page commitment errors, committed data surviving while decommitted pages
 * read as zero, mip tails, 3D and array pages, and sparse buffer commitment. */
#include "check.h"

/* Declarations this file needs beyond gl_decl.h. */
#define GL_TEXTURE_SPARSE_ARB 0x91A6
#define GL_VIRTUAL_PAGE_SIZE_INDEX_ARB 0x91A7
#define GL_NUM_SPARSE_LEVELS_ARB 0x91AA
#define GL_NUM_VIRTUAL_PAGE_SIZES_ARB 0x91A8
#define GL_VIRTUAL_PAGE_SIZE_X_ARB 0x9195
#define GL_VIRTUAL_PAGE_SIZE_Y_ARB 0x9196
#define GL_VIRTUAL_PAGE_SIZE_Z_ARB 0x9197
#define GL_MAX_SPARSE_TEXTURE_SIZE_ARB 0x9198
#define GL_SPARSE_BUFFER_PAGE_SIZE_ARB 0x82F8
#define GL_SPARSE_STORAGE_BIT_ARB 0x0400
#ifndef GL_TEXTURE_1D
#define GL_TEXTURE_1D 0x0DE0
#endif
#ifndef GL_TEXTURE_CUBE_MAP
#define GL_TEXTURE_CUBE_MAP 0x8513
#endif
#ifndef GL_TEXTURE_2D_ARRAY
#define GL_TEXTURE_2D_ARRAY 0x8C1A
#endif
#ifndef GL_TEXTURE_3D
#define GL_TEXTURE_3D 0x806F
#endif
#ifndef GL_RGBA32F
#define GL_RGBA32F 0x8814
#endif
void glTexPageCommitmentARB(GLenum, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLboolean);
void glTexturePageCommitmentEXT(GLuint, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLboolean);
void glBufferPageCommitmentARB(GLenum, GLintptr, GLsizeiptr, GLboolean);
void glNamedBufferPageCommitmentARB(GLuint, GLintptr, GLsizeiptr, GLboolean);
void glNamedBufferPageCommitmentEXT(GLuint, GLintptr, GLsizeiptr, GLboolean);
void glTexStorage3D(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLsizei);
void glTexSubImage3D(GLenum, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLenum, GLenum, const void *);
void glGetIntegerv(GLenum, GLint *);

static GLuint sparse_tex(GLenum target) {
    GLuint t = 0;
    glGenTextures(1, &t);
    glBindTexture(target, t);
    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(target, GL_TEXTURE_SPARSE_ARB, GL_TRUE);
    return t;
}

static GLint tex_param(GLenum target, GLenum pname) {
    GLint v = -1;
    glGetTexParameteriv(target, pname, &v);
    return v;
}

static GLint ifmt_query(GLenum target, GLenum fmt, GLenum pname) {
    GLint v = -1;
    glGetInternalformativ(target, fmt, pname, 1, &v);
    return v;
}

/* Number of RGBA8 texels of the 256x256 image at (x0, y0, w, h) that equal `value` (whole texels). */
static int count_equal(const uint8_t *img, int stride_px, int x0, int y0, int w, int h, uint8_t value) {
    int n = 0;
    for (int y = y0; y < y0 + h; y++)
        for (int x = x0; x < x0 + w; x++) {
            const uint8_t *p = img + 4 * (y * stride_px + x);
            n += p[0] == value && p[1] == value && p[2] == value && p[3] == value;
        }
    return n;
}

TEST(virtual_page_size_queries) {
    CHECK_EQ_INT(ifmt_query(GL_TEXTURE_2D, GL_RGBA8, GL_NUM_VIRTUAL_PAGE_SIZES_ARB), 1);
    CHECK_EQ_INT(ifmt_query(GL_TEXTURE_2D, GL_RGBA8, GL_VIRTUAL_PAGE_SIZE_X_ARB), 128);
    CHECK_EQ_INT(ifmt_query(GL_TEXTURE_2D, GL_RGBA8, GL_VIRTUAL_PAGE_SIZE_Y_ARB), 128);
    CHECK_EQ_INT(ifmt_query(GL_TEXTURE_2D, GL_RGBA8, GL_VIRTUAL_PAGE_SIZE_Z_ARB), 1);
    CHECK_EQ_INT(ifmt_query(GL_TEXTURE_2D, GL_R8, GL_VIRTUAL_PAGE_SIZE_X_ARB), 256);
    CHECK_EQ_INT(ifmt_query(GL_TEXTURE_2D, GL_RGBA32F, GL_VIRTUAL_PAGE_SIZE_X_ARB), 64);
    CHECK_EQ_INT(ifmt_query(GL_TEXTURE_3D, GL_RGBA8, GL_VIRTUAL_PAGE_SIZE_X_ARB), 32);
    CHECK_EQ_INT(ifmt_query(GL_TEXTURE_3D, GL_RGBA8, GL_VIRTUAL_PAGE_SIZE_Z_ARB), 16);
    CHECK_EQ_INT(ifmt_query(GL_TEXTURE_2D, GL_RGB8, GL_NUM_VIRTUAL_PAGE_SIZES_ARB), 0);
    CHECK_GL_OK();
    GLint max = 0, page = 0;
    glGetIntegerv(GL_MAX_SPARSE_TEXTURE_SIZE_ARB, &max);
    glGetIntegerv(GL_SPARSE_BUFFER_PAGE_SIZE_ARB, &page);
    CHECK(max >= 1024);
    CHECK_EQ_INT(page, 65536);
    CHECK_GL_OK();
}

TEST(sparse_parameters_and_storage_rules) {
    GLuint t1 = 0;
    glGenTextures(1, &t1);
    glBindTexture(GL_TEXTURE_1D, t1);
    EXPECT_ERROR(GL_INVALID_VALUE, glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_SPARSE_ARB, GL_TRUE));
    CHECK_EQ_INT(tex_param(GL_TEXTURE_1D, GL_TEXTURE_SPARSE_ARB), 0);

    GLuint t = sparse_tex(GL_TEXTURE_2D);
    CHECK_EQ_INT(tex_param(GL_TEXTURE_2D, GL_TEXTURE_SPARSE_ARB), 1);
    CHECK_EQ_INT(tex_param(GL_TEXTURE_2D, GL_VIRTUAL_PAGE_SIZE_INDEX_ARB), 0);
    /* No page sizes for RGB8; a page size index the format does not have. */
    EXPECT_ERROR(GL_INVALID_OPERATION, glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGB8, 256, 256));
    glTexParameteri(GL_TEXTURE_2D, GL_VIRTUAL_PAGE_SIZE_INDEX_ARB, 1);
    EXPECT_ERROR(GL_INVALID_OPERATION, glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 256, 256));
    glTexParameteri(GL_TEXTURE_2D, GL_VIRTUAL_PAGE_SIZE_INDEX_ARB, 0);
    /* 512x256 RGBA8: levels 0 and 1 are whole pages, level 2 (128x64) starts the mip tail. */
    glTexStorage2D(GL_TEXTURE_2D, 5, GL_RGBA8, 512, 256);
    CHECK_GL_OK();
    CHECK_EQ_INT(tex_param(GL_TEXTURE_2D, GL_NUM_SPARSE_LEVELS_ARB), 2);
    /* Fixed once the storage exists. */
    EXPECT_ERROR(GL_INVALID_OPERATION, glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SPARSE_ARB, GL_FALSE));
    CHECK_EQ_INT(tex_param(GL_TEXTURE_2D, GL_TEXTURE_SPARSE_ARB), 1);
    glDeleteTextures(1, &t);
    glDeleteTextures(1, &t1);
}

TEST(page_commitment_errors) {
    GLuint t = sparse_tex(GL_TEXTURE_2D);
    EXPECT_ERROR(GL_INVALID_OPERATION, glTexPageCommitmentARB(GL_TEXTURE_2D, 0, 0, 0, 0, 128, 128, 1, GL_TRUE));
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 300, 200);
    EXPECT_ERROR(GL_INVALID_ENUM, glTexPageCommitmentARB(GL_TEXTURE_1D, 0, 0, 0, 0, 128, 128, 1, GL_TRUE));
    EXPECT_ERROR(GL_INVALID_VALUE, glTexPageCommitmentARB(GL_TEXTURE_2D, 1, 0, 0, 0, 128, 128, 1, GL_TRUE));
    EXPECT_ERROR(GL_INVALID_VALUE, glTexPageCommitmentARB(GL_TEXTURE_2D, 0, 64, 0, 0, 128, 128, 1, GL_TRUE));
    EXPECT_ERROR(GL_INVALID_OPERATION, glTexPageCommitmentARB(GL_TEXTURE_2D, 0, 0, 0, 0, 100, 128, 1, GL_TRUE));
    EXPECT_ERROR(GL_INVALID_OPERATION, glTexPageCommitmentARB(GL_TEXTURE_2D, 0, 256, 0, 0, 128, 128, 1, GL_TRUE));
    /* The partial pages at the edge of the level commit with a size that ends at the edge. */
    glTexPageCommitmentARB(GL_TEXTURE_2D, 0, 256, 128, 0, 44, 72, 1, GL_TRUE);
    CHECK_GL_OK();
    /* An ordinary immutable texture is not sparse. */
    GLuint p = 0;
    glGenTextures(1, &p);
    glBindTexture(GL_TEXTURE_2D, p);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 256, 256);
    EXPECT_ERROR(GL_INVALID_OPERATION, glTexPageCommitmentARB(GL_TEXTURE_2D, 0, 0, 0, 0, 128, 128, 1, GL_TRUE));
    glDeleteTextures(1, &p);
    glDeleteTextures(1, &t);
}

/* Commit one page, upload the whole texture, decommit: committed data reads back, everything else is zero. */
TEST(commit_upload_decommit_readback_2d) {
    enum { W = 256, H = 256 };
    static uint8_t src[W * H * 4], dst[W * H * 4];
    memset(src, 0xAB, sizeof src);
    GLuint t = sparse_tex(GL_TEXTURE_2D);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, W, H);
    glTexPageCommitmentARB(GL_TEXTURE_2D, 0, 0, 0, 0, 128, 128, 1, GL_TRUE);
    CHECK_GL_OK();
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, src);
    memset(dst, 0x5A, sizeof dst);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, dst);
    CHECK_GL_OK();
    CHECK_EQ_INT(count_equal(dst, W, 0, 0, 128, 128, 0xAB), 128 * 128);
    CHECK_EQ_INT(count_equal(dst, W, 128, 0, 128, 128, 0), 128 * 128);
    CHECK_EQ_INT(count_equal(dst, W, 0, 128, 256, 128, 0), 256 * 128);
    /* Commit another page: it starts as zeros (the earlier upload never reached it). */
    glTexPageCommitmentARB(GL_TEXTURE_2D, 0, 128, 128, 0, 128, 128, 1, GL_TRUE);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, dst);
    CHECK_EQ_INT(count_equal(dst, W, 128, 128, 128, 128, 0), 128 * 128);
    CHECK_EQ_INT(count_equal(dst, W, 0, 0, 128, 128, 0xAB), 128 * 128);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 128, 128, 128, 128, GL_RGBA, GL_UNSIGNED_BYTE, src);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, dst);
    CHECK_EQ_INT(count_equal(dst, W, 128, 128, 128, 128, 0xAB), 128 * 128);
    /* Decommit the first page: it reads as zero again, the other keeps its data. */
    glTexPageCommitmentARB(GL_TEXTURE_2D, 0, 0, 0, 0, 128, 128, 1, GL_FALSE);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, dst);
    CHECK_GL_OK();
    CHECK_EQ_INT(count_equal(dst, W, 0, 0, 128, 128, 0), 128 * 128);
    CHECK_EQ_INT(count_equal(dst, W, 128, 128, 128, 128, 0xAB), 128 * 128);
    glDeleteTextures(1, &t);
}

TEST(decommit_through_the_dsa_command) {
    enum { W = 128, H = 128 };
    static uint8_t src[W * H * 4], dst[W * H * 4];
    memset(src, 0x77, sizeof src);
    GLuint t = sparse_tex(GL_TEXTURE_2D);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, W, H);
    glTexturePageCommitmentEXT(t, 0, 0, 0, 0, W, H, 1, GL_TRUE);
    CHECK_GL_OK();
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, src);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, dst);
    CHECK_EQ_INT(count_equal(dst, W, 0, 0, W, H, 0x77), W * H);
    glTexturePageCommitmentEXT(t, 0, 0, 0, 0, W, H, 1, GL_FALSE);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, dst);
    CHECK_EQ_INT(count_equal(dst, W, 0, 0, W, H, 0), W * H);
    EXPECT_ERROR(GL_INVALID_OPERATION, glTexturePageCommitmentEXT(999999, 0, 0, 0, 0, W, H, 1, GL_TRUE));
    glDeleteTextures(1, &t);
}

TEST(mip_tail_is_committed_as_a_unit) {
    /* 256x256 RGBA8, 4 levels: levels 2 (64x64) and 3 (32x32) form the tail. */
    static uint8_t src[64 * 64 * 4], dst[64 * 64 * 4];
    memset(src, 0x31, sizeof src);
    GLuint t = sparse_tex(GL_TEXTURE_2D);
    glTexStorage2D(GL_TEXTURE_2D, 4, GL_RGBA8, 256, 256);
    CHECK_EQ_INT(tex_param(GL_TEXTURE_2D, GL_NUM_SPARSE_LEVELS_ARB), 2);
    glTexSubImage2D(GL_TEXTURE_2D, 2, 0, 0, 64, 64, GL_RGBA, GL_UNSIGNED_BYTE, src);
    glGetTexImage(GL_TEXTURE_2D, 2, GL_RGBA, GL_UNSIGNED_BYTE, dst);
    CHECK_EQ_INT(count_equal(dst, 64, 0, 0, 64, 64, 0), 64 * 64);
    /* Committing level 3 commits the whole tail, level 2 included. */
    glTexPageCommitmentARB(GL_TEXTURE_2D, 3, 0, 0, 0, 32, 32, 1, GL_TRUE);
    CHECK_GL_OK();
    glTexSubImage2D(GL_TEXTURE_2D, 2, 0, 0, 64, 64, GL_RGBA, GL_UNSIGNED_BYTE, src);
    glGetTexImage(GL_TEXTURE_2D, 2, GL_RGBA, GL_UNSIGNED_BYTE, dst);
    CHECK_EQ_INT(count_equal(dst, 64, 0, 0, 64, 64, 0x31), 64 * 64);
    glTexPageCommitmentARB(GL_TEXTURE_2D, 2, 0, 0, 0, 64, 64, 1, GL_FALSE);
    glGetTexImage(GL_TEXTURE_2D, 2, GL_RGBA, GL_UNSIGNED_BYTE, dst);
    CHECK_EQ_INT(count_equal(dst, 64, 0, 0, 64, 64, 0), 64 * 64);
    glDeleteTextures(1, &t);
}

TEST(array_layers_and_3d_pages) {
    /* 2D array, 3 layers of 128x128 RGBA8: one page per layer. */
    static uint8_t layer[128 * 128 * 4], out[128 * 128 * 4 * 3];
    memset(layer, 0x42, sizeof layer);
    GLuint t = sparse_tex(GL_TEXTURE_2D_ARRAY);
    glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_RGBA8, 128, 128, 3);
    CHECK_GL_OK();
    glTexPageCommitmentARB(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 1, 128, 128, 1, GL_TRUE);
    CHECK_GL_OK();
    for (int z = 0; z < 3; z++) glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, z, 128, 128, 1, GL_RGBA, GL_UNSIGNED_BYTE, layer);
    glGetTexImage(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA, GL_UNSIGNED_BYTE, out);
    CHECK_GL_OK();
    CHECK_EQ_INT(count_equal(out, 128, 0, 0, 128, 128, 0), 128 * 128);
    CHECK_EQ_INT(count_equal(out + 128 * 128 * 4, 128, 0, 0, 128, 128, 0x42), 128 * 128);
    CHECK_EQ_INT(count_equal(out + 2 * 128 * 128 * 4, 128, 0, 0, 128, 128, 0), 128 * 128);
    glDeleteTextures(1, &t);

    /* 3D: 32x32x16 pages; the second slab of a 32x32x32 texture. */
    static uint8_t vol[32 * 32 * 32 * 4], vout[32 * 32 * 32 * 4];
    memset(vol, 0x24, sizeof vol);
    t = sparse_tex(GL_TEXTURE_3D);
    glTexStorage3D(GL_TEXTURE_3D, 1, GL_RGBA8, 32, 32, 32);
    glTexPageCommitmentARB(GL_TEXTURE_3D, 0, 0, 0, 16, 32, 32, 16, GL_TRUE);
    CHECK_GL_OK();
    glTexSubImage3D(GL_TEXTURE_3D, 0, 0, 0, 0, 32, 32, 32, GL_RGBA, GL_UNSIGNED_BYTE, vol);
    glGetTexImage(GL_TEXTURE_3D, 0, GL_RGBA, GL_UNSIGNED_BYTE, vout);
    CHECK_EQ_INT(count_equal(vout, 32, 0, 0, 32, 32 * 16, 0), 32 * 32 * 16);
    CHECK_EQ_INT(count_equal(vout + 32 * 32 * 16 * 4, 32, 0, 0, 32, 32 * 16, 0x24), 32 * 32 * 16);
    glDeleteTextures(1, &t);
}

TEST(sparse_buffer_commitment) {
    enum { PAGE = 65536 };
    static uint8_t src[PAGE], dst[PAGE];
    GLint page = 0;
    glGetIntegerv(GL_SPARSE_BUFFER_PAGE_SIZE_ARB, &page);
    CHECK_EQ_INT(page, PAGE);
    GLuint b = 0;
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    /* Not sparse: no commitment. */
    glBufferStorage(GL_ARRAY_BUFFER, 3 * PAGE, NULL, GL_DYNAMIC_STORAGE_BIT);
    EXPECT_ERROR(GL_INVALID_OPERATION, glBufferPageCommitmentARB(GL_ARRAY_BUFFER, 0, PAGE, GL_TRUE));
    glDeleteBuffers(1, &b);

    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    EXPECT_ERROR(GL_INVALID_VALUE, glBufferStorage(GL_ARRAY_BUFFER, 3 * PAGE, NULL, GL_SPARSE_STORAGE_BIT_ARB | 0x0001 /* MAP_READ_BIT */));
    glBufferStorage(GL_ARRAY_BUFFER, 3 * PAGE, NULL, GL_SPARSE_STORAGE_BIT_ARB | GL_DYNAMIC_STORAGE_BIT);
    CHECK_GL_OK();
    EXPECT_ERROR(GL_INVALID_VALUE, glBufferPageCommitmentARB(GL_ARRAY_BUFFER, 100, PAGE, GL_TRUE));
    EXPECT_ERROR(GL_INVALID_VALUE, glBufferPageCommitmentARB(GL_ARRAY_BUFFER, 0, 100, GL_TRUE));
    EXPECT_ERROR(GL_INVALID_VALUE, glBufferPageCommitmentARB(GL_ARRAY_BUFFER, 0, 4 * PAGE, GL_TRUE));
    EXPECT_ERROR(GL_INVALID_VALUE, glBufferPageCommitmentARB(GL_ARRAY_BUFFER, -(GLintptr)PAGE, PAGE, GL_TRUE));
    glBufferPageCommitmentARB(GL_ARRAY_BUFFER, 0, PAGE, GL_TRUE);
    CHECK_GL_OK();
    for (int i = 0; i < PAGE; i++) src[i] = (uint8_t)(i * 7 + 1);
    glBufferSubData(GL_ARRAY_BUFFER, 0, PAGE, src);
    memset(dst, 0, sizeof dst);
    glGetBufferSubData(GL_ARRAY_BUFFER, 0, PAGE, dst);
    CHECK_GL_OK();
    CHECK_BYTES(dst, src, PAGE);
    /* The named forms (ARB and EXT) and decommit. */
    glNamedBufferPageCommitmentARB(b, PAGE, 2 * PAGE, GL_TRUE);
    CHECK_GL_OK();
    glNamedBufferPageCommitmentEXT(b, PAGE, PAGE, GL_FALSE);
    CHECK_GL_OK();
    EXPECT_ERROR(GL_INVALID_VALUE, glNamedBufferPageCommitmentEXT(b, 1, PAGE, GL_TRUE));
    EXPECT_ERROR(GL_INVALID_OPERATION, glNamedBufferPageCommitmentARB(999999, 0, PAGE, GL_TRUE));
    /* The committed page keeps its contents. */
    memset(dst, 0, sizeof dst);
    glGetBufferSubData(GL_ARRAY_BUFFER, 0, PAGE, dst);
    CHECK_BYTES(dst, src, PAGE);
    glDeleteBuffers(1, &b);
}
