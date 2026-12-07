/* Buffer object tests: data transfers, copies, clears, storage, mappings, DSA, indexed bindings, queries, errors. */
#include "check.h"

#define N 1024

static void fill(uint8_t *p, size_t n, unsigned seed) {
    for (size_t i = 0; i < n; i++) p[i] = (uint8_t)(i * 7 + seed * 13 + (i >> 8) * 31 + 1);
}

/* A buffer of n bytes bound to GL_ARRAY_BUFFER (name returned), initialised from data or left undefined. */
static GLuint make_buffer(GLenum target, size_t n, const void *data) {
    GLuint b = 0;
    glGenBuffers(1, &b);
    glBindBuffer(target, b);
    glBufferData(target, (GLsizeiptr)n, data, GL_DYNAMIC_DRAW);
    return b;
}

static void read_back(GLenum target, size_t off, size_t n, uint8_t *out) {
    glGetBufferSubData(target, (GLintptr)off, (GLsizeiptr)n, out);
}

/* ---- data round trips ---- */

TEST(gen_bind_data_roundtrip) {
    uint8_t src[N], dst[N];
    fill(src, N, 1);
    GLuint b;
    glGenBuffers(1, &b);
    CHECK(b != 0);
    CHECK(glIsBuffer(b) == GL_FALSE); /* generated, not yet bound */
    glBindBuffer(GL_ARRAY_BUFFER, b);
    CHECK(glIsBuffer(b) == GL_TRUE);
    glBufferData(GL_ARRAY_BUFFER, N, src, GL_STATIC_DRAW);
    CHECK_GL_OK();
    memset(dst, 0, N);
    read_back(GL_ARRAY_BUFFER, 0, N, dst);
    CHECK_GL_OK();
    CHECK_BYTES(dst, src, N);
    GLint v = 0;
    glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &v);
    CHECK_EQ_INT(v, b);
    glDeleteBuffers(1, &b);
    CHECK(glIsBuffer(b) == GL_FALSE);
    glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &v);
    CHECK_EQ_INT(v, 0);
    CHECK_GL_OK();
}

TEST(data_odd_sizes) {
    static const size_t sizes[] = {1, 2, 3, 4, 5, 7, 13, 255, 1001, 4099, 100003};
    for (size_t k = 0; k < sizeof sizes / sizeof *sizes; k++) {
        size_t n = sizes[k];
        uint8_t *src = malloc(n), *dst = calloc(n, 1);
        fill(src, n, (unsigned)k);
        GLuint b = make_buffer(GL_ARRAY_BUFFER, n, src);
        read_back(GL_ARRAY_BUFFER, 0, n, dst);
        if (!check_bytes(__FILE__, __LINE__, dst, src, n, "odd size round trip")) FAILF("size %zu", n);
        GLint sz = 0;
        glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_SIZE, &sz);
        CHECK_EQ_INT(sz, (long long)n);
        glDeleteBuffers(1, &b);
        free(src);
        free(dst);
    }
    CHECK_GL_OK();
}

TEST(subdata_aligned_and_unaligned) {
    static const struct { size_t off, len; } cases[] = {
        {0, N}, {0, 4}, {4, 8}, {1, 1}, {1, 5}, {2, 6}, {3, 1}, {3, 2}, {5, 100}, {6, 3}, {7, 1000}, {1023, 1}, {1020, 4}, {13, 0},
    };
    uint8_t model[N], src[N], dst[N];
    memset(model, 0xEE, N);
    GLuint b = make_buffer(GL_ARRAY_BUFFER, N, model);
    for (size_t k = 0; k < sizeof cases / sizeof *cases; k++) {
        fill(src, N, (unsigned)k + 3);
        glBufferSubData(GL_ARRAY_BUFFER, (GLintptr)cases[k].off, (GLsizeiptr)cases[k].len, src);
        memcpy(model + cases[k].off, src, cases[k].len);
        memset(dst, 0, N);
        read_back(GL_ARRAY_BUFFER, 0, N, dst);
        if (!check_bytes(__FILE__, __LINE__, dst, model, N, "buffer after glBufferSubData")) FAILF("case %zu: off %zu len %zu", k, cases[k].off, cases[k].len);
    }
    /* sub-range reads at odd offsets */
    static const size_t reads[][2] = {{1, 3}, {5, 1}, {3, 1000}, {0, 1}, {1023, 1}, {2, 0}};
    for (size_t k = 0; k < sizeof reads / sizeof *reads; k++) {
        memset(dst, 0x55, N);
        read_back(GL_ARRAY_BUFFER, reads[k][0], reads[k][1], dst);
        if (!check_bytes(__FILE__, __LINE__, dst, model + reads[k][0], reads[k][1], "sub-range read")) FAILF("read %zu+%zu", reads[k][0], reads[k][1]);
        if (reads[k][1] < N) CHECK(dst[reads[k][1]] == 0x55);
    }
    CHECK_GL_OK();
    glDeleteBuffers(1, &b);
}

TEST(subdata_after_finish_keeps_ordering) {
    /* Many small writes with a flush in between: the last write wins, in order. */
    uint8_t dst[N], model[N];
    memset(model, 0, N);
    GLuint b = make_buffer(GL_ARRAY_BUFFER, N, model);
    for (int i = 0; i < 40; i++) {
        uint8_t v[7];
        memset(v, i + 1, sizeof v);
        size_t off = (size_t)(i * 5) % (N - 7);
        glBufferSubData(GL_ARRAY_BUFFER, (GLintptr)off, 7, v);
        memcpy(model + off, v, 7);
        if (i % 9 == 0) glFlush();
    }
    glFinish();
    read_back(GL_ARRAY_BUFFER, 0, N, dst);
    CHECK_BYTES(dst, model, N);
    glDeleteBuffers(1, &b);
    CHECK_GL_OK();
}

TEST(bufferdata_respecify) {
    uint8_t a[64], b2[256], dst[256];
    fill(a, 64, 1);
    fill(b2, 256, 2);
    GLuint b = make_buffer(GL_ARRAY_BUFFER, 64, a);
    GLint v;
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_SIZE, &v);
    CHECK_EQ_INT(v, 64);
    glBufferData(GL_ARRAY_BUFFER, 256, b2, GL_STREAM_COPY);
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_SIZE, &v);
    CHECK_EQ_INT(v, 256);
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_USAGE, &v);
    CHECK_EQ_INT(v, GL_STREAM_COPY);
    read_back(GL_ARRAY_BUFFER, 0, 256, dst);
    CHECK_BYTES(dst, b2, 256);
    glBufferData(GL_ARRAY_BUFFER, 0, NULL, GL_STATIC_DRAW); /* empty store is legal */
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_SIZE, &v);
    CHECK_EQ_INT(v, 0);
    CHECK_GL_OK();
    glDeleteBuffers(1, &b);
}

/* ---- copies ---- */

TEST(copy_buffer_sub_data) {
    uint8_t s[N], d[N], model[N], out[N];
    fill(s, N, 5);
    memset(d, 0x11, N);
    GLuint a = make_buffer(GL_COPY_READ_BUFFER, N, s);
    GLuint b = make_buffer(GL_COPY_WRITE_BUFFER, N, d);
    static const size_t cases[][3] = {{0, 0, N}, {0, 16, 32}, {4, 8, 12}, {1, 0, 7}, {3, 5, 1}, {2, 3, 100}, {5, 6, 3}, {1020, 1020, 4}, {7, 1000, 24}, {1, 1, 0}};
    memcpy(model, d, N);
    for (size_t k = 0; k < sizeof cases / sizeof *cases; k++) {
        glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, (GLintptr)cases[k][0], (GLintptr)cases[k][1], (GLsizeiptr)cases[k][2]);
        memcpy(model + cases[k][1], s + cases[k][0], cases[k][2]);
        read_back(GL_COPY_WRITE_BUFFER, 0, N, out);
        if (!check_bytes(__FILE__, __LINE__, out, model, N, "dst after copy")) FAILF("case %zu: %zu -> %zu, %zu bytes", k, cases[k][0], cases[k][1], cases[k][2]);
    }
    read_back(GL_COPY_READ_BUFFER, 0, N, out);
    CHECK_BYTES(out, s, N); /* source untouched */
    CHECK_GL_OK();
    glDeleteBuffers(1, &a);
    glDeleteBuffers(1, &b);
}

TEST(copy_same_buffer_non_overlapping) {
    uint8_t s[N], model[N], out[N];
    fill(s, N, 9);
    memcpy(model, s, N);
    GLuint a = make_buffer(GL_COPY_READ_BUFFER, N, s);
    glBindBuffer(GL_COPY_WRITE_BUFFER, a);
    static const size_t cases[][3] = {{0, 512, 256}, {512, 0, 64}, {0, 700, 100}, {1, 513, 40}, {3, 600, 5}, {9, 99, 17}};
    for (size_t k = 0; k < sizeof cases / sizeof *cases; k++) {
        glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, (GLintptr)cases[k][0], (GLintptr)cases[k][1], (GLsizeiptr)cases[k][2]);
        memmove(model + cases[k][1], model + cases[k][0], cases[k][2]);
        read_back(GL_COPY_READ_BUFFER, 0, N, out);
        if (!check_bytes(__FILE__, __LINE__, out, model, N, "buffer after self copy")) FAILF("case %zu", k);
    }
    CHECK_GL_OK();
    glDeleteBuffers(1, &a);
}

TEST(copy_errors) {
    uint8_t z[N] = {0};
    GLuint a = make_buffer(GL_COPY_READ_BUFFER, N, z);
    GLuint b = make_buffer(GL_COPY_WRITE_BUFFER, 64, z);
    EXPECT_ERROR(GL_INVALID_VALUE, glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, 65));
    EXPECT_ERROR(GL_INVALID_VALUE, glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, N - 4, 0, 8));
    EXPECT_ERROR(GL_INVALID_VALUE, glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, -1, 0, 4));
    EXPECT_ERROR(GL_INVALID_VALUE, glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, -1, 4));
    EXPECT_ERROR(GL_INVALID_VALUE, glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, -4));
    glBindBuffer(GL_COPY_WRITE_BUFFER, a);
    EXPECT_ERROR(GL_INVALID_VALUE, glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 8, 16)); /* overlap */
    glBindBuffer(GL_COPY_WRITE_BUFFER, 0);
    EXPECT_ERROR(GL_INVALID_OPERATION, glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, 4));
    EXPECT_ERROR(GL_INVALID_ENUM, glCopyBufferSubData(0x1234, GL_COPY_READ_BUFFER, 0, 0, 4));
    glBindBuffer(GL_COPY_WRITE_BUFFER, b);
    /* mapped buffer */
    void *p = glMapBufferRange(GL_COPY_WRITE_BUFFER, 0, 64, GL_MAP_WRITE_BIT);
    CHECK(p != NULL);
    EXPECT_ERROR(GL_INVALID_OPERATION, glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, 4));
    CHECK(glUnmapBuffer(GL_COPY_WRITE_BUFFER) == GL_TRUE);
    CHECK_GL_OK();
    glDeleteBuffers(1, &a);
    glDeleteBuffers(1, &b);
}

/* ---- clears ---- */

TEST(clear_buffer_data_r32ui) {
    uint8_t init[64], out[64], model[64];
    fill(init, 64, 1);
    GLuint b = make_buffer(GL_ARRAY_BUFFER, 64, init);
    GLuint v = 0xDEADBEEFu;
    glClearBufferData(GL_ARRAY_BUFFER, GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, &v);
    CHECK_GL_OK();
    for (int i = 0; i < 16; i++) memcpy(model + 4 * i, &v, 4);
    read_back(GL_ARRAY_BUFFER, 0, 64, out);
    CHECK_BYTES(out, model, 64);
    glDeleteBuffers(1, &b);
}

TEST(clear_buffer_data_rgba8) {
    uint8_t out[64], model[64];
    GLuint b = make_buffer(GL_ARRAY_BUFFER, 64, NULL);
    const uint8_t px[4] = {1, 2, 3, 250};
    glClearBufferData(GL_ARRAY_BUFFER, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_GL_OK();
    for (int i = 0; i < 16; i++) memcpy(model + 4 * i, px, 4);
    read_back(GL_ARRAY_BUFFER, 0, 64, out);
    CHECK_BYTES(out, model, 64);
    glDeleteBuffers(1, &b);
}

TEST(clear_buffer_data_zero_and_float) {
    uint8_t init[64], out[64], zero[64] = {0};
    fill(init, 64, 2);
    GLuint b = make_buffer(GL_ARRAY_BUFFER, 64, init);
    glClearBufferData(GL_ARRAY_BUFFER, GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, NULL);
    CHECK_GL_OK();
    read_back(GL_ARRAY_BUFFER, 0, 64, out);
    CHECK_BYTES(out, zero, 64);
    GLfloat f = 1.5f;
    glClearBufferData(GL_ARRAY_BUFFER, GL_R32F, GL_RED, GL_FLOAT, &f);
    CHECK_GL_OK();
    read_back(GL_ARRAY_BUFFER, 0, 64, out);
    for (int i = 0; i < 16; i++) {
        float g;
        memcpy(&g, out + 4 * i, 4);
        if (g != 1.5f) { FAILF("float element %d = %g", i, g); break; }
    }
    glDeleteBuffers(1, &b);
}

TEST(clear_buffer_sub_data) {
    uint8_t init[64], out[64], model[64];
    fill(init, 64, 3);
    memcpy(model, init, 64);
    GLuint b = make_buffer(GL_ARRAY_BUFFER, 64, init);
    GLuint v = 0x01020304u;
    glClearBufferSubData(GL_ARRAY_BUFFER, GL_R32UI, 8, 16, GL_RED_INTEGER, GL_UNSIGNED_INT, &v);
    for (int i = 0; i < 4; i++) memcpy(model + 8 + 4 * i, &v, 4);
    /* RGBA8 value over the tail */
    const uint8_t px[4] = {9, 8, 7, 6};
    glClearBufferSubData(GL_ARRAY_BUFFER, GL_RGBA8, 48, 16, GL_RGBA, GL_UNSIGNED_BYTE, px);
    for (int i = 0; i < 4; i++) memcpy(model + 48 + 4 * i, px, 4);
    /* zero over an unaligned (byte) range with a one-byte format */
    const uint8_t one = 0xAB;
    glClearBufferSubData(GL_ARRAY_BUFFER, GL_R8, 1, 3, GL_RED, GL_UNSIGNED_BYTE, &one);
    memset(model + 1, 0xAB, 3);
    glClearBufferSubData(GL_ARRAY_BUFFER, GL_R8, 33, 5, GL_RED, GL_UNSIGNED_BYTE, NULL);
    memset(model + 33, 0, 5);
    CHECK_GL_OK();
    read_back(GL_ARRAY_BUFFER, 0, 64, out);
    CHECK_BYTES(out, model, 64);
    /* errors */
    EXPECT_ERROR(GL_INVALID_VALUE, glClearBufferSubData(GL_ARRAY_BUFFER, GL_R32UI, 1, 8, GL_RED_INTEGER, GL_UNSIGNED_INT, &v));
    EXPECT_ERROR(GL_INVALID_VALUE, glClearBufferSubData(GL_ARRAY_BUFFER, GL_R32UI, 0, 6, GL_RED_INTEGER, GL_UNSIGNED_INT, &v));
    EXPECT_ERROR(GL_INVALID_VALUE, glClearBufferSubData(GL_ARRAY_BUFFER, GL_R32UI, 60, 8, GL_RED_INTEGER, GL_UNSIGNED_INT, &v));
    EXPECT_ERROR(GL_INVALID_VALUE, glClearBufferSubData(GL_ARRAY_BUFFER, GL_R32UI, -4, 8, GL_RED_INTEGER, GL_UNSIGNED_INT, &v));
    EXPECT_ERROR(GL_INVALID_ENUM, glClearBufferSubData(GL_ARRAY_BUFFER, 0x1234, 0, 4, GL_RED, GL_UNSIGNED_BYTE, &v));
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    EXPECT_ERROR(GL_INVALID_VALUE, glClearBufferData(GL_ARRAY_BUFFER, GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, &v));
    glDeleteBuffers(1, &b);
}

/* ---- immutable storage ---- */

TEST(buffer_storage_immutability) {
    uint8_t src[128], out[128];
    fill(src, 128, 4);
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferStorage(GL_ARRAY_BUFFER, 128, src, GL_MAP_READ_BIT);
    CHECK_GL_OK();
    GLint v;
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_IMMUTABLE_STORAGE, &v);
    CHECK_EQ_INT(v, GL_TRUE);
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_STORAGE_FLAGS, &v);
    CHECK_EQ_INT(v, GL_MAP_READ_BIT);
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_SIZE, &v);
    CHECK_EQ_INT(v, 128);
    read_back(GL_ARRAY_BUFFER, 0, 128, out);
    CHECK_BYTES(out, src, 128);
    EXPECT_ERROR(GL_INVALID_OPERATION, glBufferData(GL_ARRAY_BUFFER, 128, src, GL_STATIC_DRAW));
    EXPECT_ERROR(GL_INVALID_OPERATION, glBufferStorage(GL_ARRAY_BUFFER, 128, src, 0));
    EXPECT_ERROR(GL_INVALID_OPERATION, glBufferSubData(GL_ARRAY_BUFFER, 0, 4, src)); /* no DYNAMIC_STORAGE_BIT */
    EXPECT_ERROR(GL_INVALID_OPERATION, glMapBufferRange(GL_ARRAY_BUFFER, 0, 16, GL_MAP_WRITE_BIT)); /* flags forbid write */
    /* contents unchanged */
    read_back(GL_ARRAY_BUFFER, 0, 128, out);
    CHECK_BYTES(out, src, 128);
    glDeleteBuffers(1, &b);

    /* dynamic storage allows glBufferSubData */
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferStorage(GL_ARRAY_BUFFER, 128, NULL, GL_DYNAMIC_STORAGE_BIT);
    glBufferSubData(GL_ARRAY_BUFFER, 3, 50, src);
    CHECK_GL_OK();
    uint8_t model[128] = {0};
    memcpy(model + 3, src, 50);
    read_back(GL_ARRAY_BUFFER, 0, 128, out);
    CHECK_BYTES(out, model, 128);
    glDeleteBuffers(1, &b);
}

TEST(buffer_storage_errors) {
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    EXPECT_ERROR(GL_INVALID_VALUE, glBufferStorage(GL_ARRAY_BUFFER, 0, NULL, 0));
    EXPECT_ERROR(GL_INVALID_VALUE, glBufferStorage(GL_ARRAY_BUFFER, -8, NULL, 0));
    EXPECT_ERROR(GL_INVALID_VALUE, glBufferStorage(GL_ARRAY_BUFFER, 64, NULL, 0x80000000u));
    EXPECT_ERROR(GL_INVALID_VALUE, glBufferStorage(GL_ARRAY_BUFFER, 64, NULL, GL_MAP_COHERENT_BIT | GL_MAP_WRITE_BIT));
    EXPECT_ERROR(GL_INVALID_VALUE, glBufferStorage(GL_ARRAY_BUFFER, 64, NULL, GL_MAP_PERSISTENT_BIT));
    EXPECT_ERROR(GL_INVALID_ENUM, glBufferStorage(0x1234, 64, NULL, 0));
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    EXPECT_ERROR(GL_INVALID_OPERATION, glBufferStorage(GL_ARRAY_BUFFER, 64, NULL, 0));
    glDeleteBuffers(1, &b);
}

/* ---- mappings ---- */

TEST(map_buffer_range_read) {
    uint8_t src[N];
    fill(src, N, 6);
    GLuint b = make_buffer(GL_ARRAY_BUFFER, N, src);
    uint8_t *p = glMapBufferRange(GL_ARRAY_BUFFER, 13, 200, GL_MAP_READ_BIT);
    REQUIRE(p != NULL);
    CHECK_BYTES(p, src + 13, 200);
    GLint v;
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_MAPPED, &v);
    CHECK_EQ_INT(v, GL_TRUE);
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_MAP_OFFSET, &v);
    CHECK_EQ_INT(v, 13);
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_MAP_LENGTH, &v);
    CHECK_EQ_INT(v, 200);
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_ACCESS_FLAGS, &v);
    CHECK_EQ_INT(v, GL_MAP_READ_BIT);
    void *q = NULL;
    glGetBufferPointerv(GL_ARRAY_BUFFER, GL_BUFFER_MAP_POINTER, &q);
    CHECK(q == p);
    CHECK(glUnmapBuffer(GL_ARRAY_BUFFER) == GL_TRUE);
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_MAPPED, &v);
    CHECK_EQ_INT(v, GL_FALSE);
    glGetBufferPointerv(GL_ARRAY_BUFFER, GL_BUFFER_MAP_POINTER, &q);
    CHECK(q == NULL);
    CHECK_GL_OK();
    glDeleteBuffers(1, &b);
}

TEST(map_buffer_range_write) {
    uint8_t src[N], model[N], out[N];
    fill(src, N, 7);
    memcpy(model, src, N);
    GLuint b = make_buffer(GL_ARRAY_BUFFER, N, src);
    uint8_t *p = glMapBufferRange(GL_ARRAY_BUFFER, 5, 301, GL_MAP_WRITE_BIT);
    REQUIRE(p != NULL);
    for (int i = 0; i < 301; i++) p[i] = (uint8_t)(0xA0 + i);
    for (int i = 0; i < 301; i++) model[5 + i] = (uint8_t)(0xA0 + i);
    CHECK(glUnmapBuffer(GL_ARRAY_BUFFER) == GL_TRUE);
    read_back(GL_ARRAY_BUFFER, 0, N, out);
    CHECK_BYTES(out, model, N);
    /* read-write mapping starts with the contents */
    p = glMapBufferRange(GL_ARRAY_BUFFER, 0, N, GL_MAP_READ_BIT | GL_MAP_WRITE_BIT);
    REQUIRE(p != NULL);
    CHECK_BYTES(p, model, N);
    p[0] ^= 0xFF;
    model[0] ^= 0xFF;
    CHECK(glUnmapBuffer(GL_ARRAY_BUFFER) == GL_TRUE);
    read_back(GL_ARRAY_BUFFER, 0, N, out);
    CHECK_BYTES(out, model, N);
    CHECK_GL_OK();
    glDeleteBuffers(1, &b);
}

TEST(map_buffer_range_invalidate) {
    uint8_t src[N], out[N];
    fill(src, N, 8);
    GLuint b = make_buffer(GL_ARRAY_BUFFER, N, src);
    uint8_t *p = glMapBufferRange(GL_ARRAY_BUFFER, 100, 64, GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_RANGE_BIT);
    REQUIRE(p != NULL);
    memset(p, 0x42, 64);
    CHECK(glUnmapBuffer(GL_ARRAY_BUFFER) == GL_TRUE);
    read_back(GL_ARRAY_BUFFER, 0, N, out);
    uint8_t model[N];
    memcpy(model, src, N); /* outside the range the contents are preserved */
    memset(model + 100, 0x42, 64);
    CHECK_BYTES(out, model, N);
    p = glMapBufferRange(GL_ARRAY_BUFFER, 0, N, GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT);
    REQUIRE(p != NULL);
    memset(p, 0x77, N);
    CHECK(glUnmapBuffer(GL_ARRAY_BUFFER) == GL_TRUE);
    memset(model, 0x77, N);
    read_back(GL_ARRAY_BUFFER, 0, N, out);
    CHECK_BYTES(out, model, N);
    CHECK_GL_OK();
    glDeleteBuffers(1, &b);
}

TEST(map_flush_explicit) {
    uint8_t src[N], out[N], model[N];
    fill(src, N, 9);
    memcpy(model, src, N);
    GLuint b = make_buffer(GL_ARRAY_BUFFER, N, src);
    uint8_t *p = glMapBufferRange(GL_ARRAY_BUFFER, 16, 128, GL_MAP_WRITE_BIT | GL_MAP_FLUSH_EXPLICIT_BIT);
    REQUIRE(p != NULL);
    memset(p, 0x31, 40);
    glFlushMappedBufferRange(GL_ARRAY_BUFFER, 0, 40);
    CHECK_GL_OK();
    memset(model + 16, 0x31, 40);
    memset(p + 64, 0x32, 64);
    glFlushMappedBufferRange(GL_ARRAY_BUFFER, 64, 64);
    memset(model + 16 + 64, 0x32, 64);
    CHECK_GL_OK();
    /* flush errors */
    EXPECT_ERROR(GL_INVALID_VALUE, glFlushMappedBufferRange(GL_ARRAY_BUFFER, 100, 64)); /* past the mapping */
    EXPECT_ERROR(GL_INVALID_VALUE, glFlushMappedBufferRange(GL_ARRAY_BUFFER, -1, 4));
    CHECK(glUnmapBuffer(GL_ARRAY_BUFFER) == GL_TRUE);
    read_back(GL_ARRAY_BUFFER, 0, N, out);
    CHECK_BYTES(out, model, N);
    /* without FLUSH_EXPLICIT: error */
    p = glMapBufferRange(GL_ARRAY_BUFFER, 0, 16, GL_MAP_WRITE_BIT);
    REQUIRE(p != NULL);
    EXPECT_ERROR(GL_INVALID_OPERATION, glFlushMappedBufferRange(GL_ARRAY_BUFFER, 0, 16));
    glUnmapBuffer(GL_ARRAY_BUFFER);
    EXPECT_ERROR(GL_INVALID_OPERATION, glFlushMappedBufferRange(GL_ARRAY_BUFFER, 0, 16)); /* not mapped */
    glDeleteBuffers(1, &b);
}

TEST(map_buffer_legacy) {
    uint8_t src[N], out[N], model[N];
    fill(src, N, 10);
    GLuint b = make_buffer(GL_ARRAY_BUFFER, N, src);
    uint8_t *p = glMapBuffer(GL_ARRAY_BUFFER, GL_READ_ONLY);
    REQUIRE(p != NULL);
    CHECK_BYTES(p, src, N);
    GLint v;
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_ACCESS, &v);
    CHECK_EQ_INT(v, GL_READ_ONLY);
    CHECK(glUnmapBuffer(GL_ARRAY_BUFFER) == GL_TRUE);
    p = glMapBuffer(GL_ARRAY_BUFFER, GL_WRITE_ONLY);
    REQUIRE(p != NULL);
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_ACCESS, &v);
    CHECK_EQ_INT(v, GL_WRITE_ONLY);
    memcpy(model, src, N);
    for (int i = 0; i < N; i += 3) { p[i] = 0x5A; model[i] = 0x5A; }
    CHECK(glUnmapBuffer(GL_ARRAY_BUFFER) == GL_TRUE);
    read_back(GL_ARRAY_BUFFER, 0, N, out);
    CHECK_BYTES(out, model, N);
    p = glMapBuffer(GL_ARRAY_BUFFER, GL_READ_WRITE);
    REQUIRE(p != NULL);
    CHECK_BYTES(p, model, N);
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_ACCESS, &v);
    CHECK_EQ_INT(v, GL_READ_WRITE);
    CHECK(glUnmapBuffer(GL_ARRAY_BUFFER) == GL_TRUE);
    EXPECT_ERROR(GL_INVALID_ENUM, glMapBuffer(GL_ARRAY_BUFFER, 0x1234));
    glDeleteBuffers(1, &b);
}

TEST(map_errors) {
    uint8_t z[N] = {0};
    GLuint b = make_buffer(GL_ARRAY_BUFFER, N, z);
    EXPECT_ERROR(GL_INVALID_VALUE, glMapBufferRange(GL_ARRAY_BUFFER, 0, N + 1, GL_MAP_READ_BIT));
    EXPECT_ERROR(GL_INVALID_VALUE, glMapBufferRange(GL_ARRAY_BUFFER, N, 1, GL_MAP_READ_BIT));
    EXPECT_ERROR(GL_INVALID_VALUE, glMapBufferRange(GL_ARRAY_BUFFER, -1, 4, GL_MAP_READ_BIT));
    EXPECT_ERROR(GL_INVALID_VALUE, glMapBufferRange(GL_ARRAY_BUFFER, 0, -4, GL_MAP_READ_BIT));
    EXPECT_ERROR(GL_INVALID_OPERATION, glMapBufferRange(GL_ARRAY_BUFFER, 0, 0, GL_MAP_READ_BIT));
    EXPECT_ERROR(GL_INVALID_OPERATION, glMapBufferRange(GL_ARRAY_BUFFER, 0, 16, 0));
    EXPECT_ERROR(GL_INVALID_OPERATION, glMapBufferRange(GL_ARRAY_BUFFER, 0, 16, GL_MAP_READ_BIT | GL_MAP_INVALIDATE_RANGE_BIT));
    EXPECT_ERROR(GL_INVALID_OPERATION, glMapBufferRange(GL_ARRAY_BUFFER, 0, 16, GL_MAP_READ_BIT | GL_MAP_FLUSH_EXPLICIT_BIT));
    EXPECT_ERROR(GL_INVALID_VALUE, glMapBufferRange(GL_ARRAY_BUFFER, 0, 16, GL_MAP_READ_BIT | 0x80000000u));
    EXPECT_ERROR(GL_INVALID_OPERATION, glUnmapBuffer(GL_ARRAY_BUFFER)); /* not mapped */
    void *p = glMapBufferRange(GL_ARRAY_BUFFER, 0, 64, GL_MAP_WRITE_BIT);
    CHECK(p != NULL);
    EXPECT_ERROR(GL_INVALID_OPERATION, glMapBufferRange(GL_ARRAY_BUFFER, 64, 64, GL_MAP_WRITE_BIT)); /* already mapped */
    EXPECT_ERROR(GL_INVALID_OPERATION, glBufferSubData(GL_ARRAY_BUFFER, 0, 4, z)); /* overlaps the mapping */
    EXPECT_ERROR(GL_INVALID_OPERATION, glGetBufferSubData(GL_ARRAY_BUFFER, 0, 4, z));
    CHECK(glUnmapBuffer(GL_ARRAY_BUFFER) == GL_TRUE);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    EXPECT_ERROR(GL_INVALID_OPERATION, glMapBufferRange(GL_ARRAY_BUFFER, 0, 16, GL_MAP_READ_BIT));
    EXPECT_ERROR(GL_INVALID_OPERATION, glUnmapBuffer(GL_ARRAY_BUFFER));
    glDeleteBuffers(1, &b);
}

/* Spin until the sync is signalled (bounded). */
static void wait_fence(void) {
    GLsync s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    GLenum r = GL_TIMEOUT_EXPIRED;
    for (int i = 0; i < 20 && r == GL_TIMEOUT_EXPIRED; i++) r = glClientWaitSync(s, GL_SYNC_FLUSH_COMMANDS_BIT, 100000000ull);
    CHECK(r == GL_ALREADY_SIGNALED || r == GL_CONDITION_SATISFIED);
    glDeleteSync(s);
}

TEST(persistent_coherent_write_mapping) {
    const GLbitfield flags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
    uint8_t out[N], model[N] = {0};
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferStorage(GL_ARRAY_BUFFER, N, NULL, flags | GL_MAP_READ_BIT);
    uint8_t *p = glMapBufferRange(GL_ARRAY_BUFFER, 0, N, flags);
    REQUIRE(p != NULL);
    CHECK_GL_OK();
    memset(p, 0x11, 100);
    memset(model, 0x11, 100);
    glFinish();
    read_back(GL_ARRAY_BUFFER, 0, N, out); /* allowed while persistently mapped */
    CHECK_BYTES(out, model, N);
    CHECK_GL_OK();
    /* write again, this time synchronise with a fence */
    for (int i = 0; i < N; i += 7) { p[i] = (uint8_t)(i + 3); model[i] = (uint8_t)(i + 3); }
    wait_fence();
    read_back(GL_ARRAY_BUFFER, 0, N, out);
    CHECK_BYTES(out, model, N);
    /* GPU use of the written bytes: copy to another buffer, read that */
    GLuint c = make_buffer(GL_COPY_WRITE_BUFFER, N, NULL);
    glBindBuffer(GL_COPY_READ_BUFFER, b);
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, N);
    glFinish();
    read_back(GL_COPY_WRITE_BUFFER, 0, N, out);
    CHECK_BYTES(out, model, N);
    CHECK(glUnmapBuffer(GL_ARRAY_BUFFER) == GL_TRUE);
    CHECK_GL_OK();
    glDeleteBuffers(1, &b);
    glDeleteBuffers(1, &c);
}

TEST(persistent_write_mapping_while_gpu_copies) {
    /* Writes made before a copy command must be seen by it (the application fences, we upload before submit). */
    const GLbitfield flags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT;
    uint8_t out[256], model[256];
    GLuint b, c;
    glGenBuffers(1, &b);
    glBindBuffer(GL_COPY_READ_BUFFER, b);
    glBufferStorage(GL_COPY_READ_BUFFER, 256, NULL, flags);
    c = make_buffer(GL_COPY_WRITE_BUFFER, 256, NULL);
    uint8_t *p = glMapBufferRange(GL_COPY_READ_BUFFER, 0, 256, flags | GL_MAP_FLUSH_EXPLICIT_BIT);
    REQUIRE(p != NULL);
    for (int round = 0; round < 3; round++) {
        memset(p, 0x20 + round, 256);
        glFlushMappedBufferRange(GL_COPY_READ_BUFFER, 0, 256);
        glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, 256);
        glFinish();
        memset(model, 0x20 + round, 256);
        read_back(GL_COPY_WRITE_BUFFER, 0, 256, out);
        if (!check_bytes(__FILE__, __LINE__, out, model, 256, "copy of a persistently mapped buffer")) FAILF("round %d", round);
    }
    glUnmapBuffer(GL_COPY_READ_BUFFER);
    CHECK_GL_OK();
    glDeleteBuffers(1, &b);
    glDeleteBuffers(1, &c);
}

TEST(persistent_coherent_read_mapping_sees_gpu_writes) {
    const GLbitfield flags = GL_MAP_READ_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
    uint8_t src[256];
    fill(src, 256, 11);
    GLuint a = make_buffer(GL_COPY_READ_BUFFER, 256, src), b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_COPY_WRITE_BUFFER, b);
    glBufferStorage(GL_COPY_WRITE_BUFFER, 256, NULL, flags | GL_DYNAMIC_STORAGE_BIT);
    uint8_t *p = glMapBufferRange(GL_COPY_WRITE_BUFFER, 0, 256, flags);
    REQUIRE(p != NULL);
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, 256);
    wait_fence();
    int ok = 0;
    for (int i = 0; i < 50 && !ok; i++) { /* the copy-back is applied when the engine polls; give it a few turns */
        ok = memcmp(p, src, 256) == 0;
        if (!ok) { GLsync s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0); glClientWaitSync(s, GL_SYNC_FLUSH_COMMANDS_BIT, 10000000ull); glDeleteSync(s); }
    }
    CHECK(ok);
    glUnmapBuffer(GL_COPY_WRITE_BUFFER);
    CHECK_GL_OK();
    glDeleteBuffers(1, &a);
    glDeleteBuffers(1, &b);
}

/* ---- DSA ---- */

TEST(dsa_buffers) {
    uint8_t src[N], out[N], model[N];
    fill(src, N, 12);
    GLuint b[2];
    glCreateBuffers(2, b);
    CHECK(b[0] && b[1] && b[0] != b[1]);
    CHECK(glIsBuffer(b[0]) == GL_TRUE); /* DSA creation makes the object immediately */
    glNamedBufferData(b[0], N, src, GL_STATIC_DRAW);
    glNamedBufferData(b[1], N, NULL, GL_DYNAMIC_DRAW);
    CHECK_GL_OK();
    glGetNamedBufferSubData(b[0], 0, N, out);
    CHECK_BYTES(out, src, N);
    uint8_t patch[50];
    fill(patch, 50, 13);
    glNamedBufferSubData(b[1], 3, 50, patch);
    memset(model, 0, N);
    memcpy(model + 3, patch, 50);
    glCopyNamedBufferSubData(b[0], b[1], 101, 200, 77);
    memcpy(model + 200, src + 101, 77);
    glGetNamedBufferSubData(b[1], 0, N, out);
    CHECK_BYTES(out, model, N);
    GLint v;
    glGetNamedBufferParameteriv(b[0], GL_BUFFER_SIZE, &v);
    CHECK_EQ_INT(v, N);
    GLint64 v64 = 0;
    glGetNamedBufferParameteri64v(b[1], GL_BUFFER_USAGE, &v64);
    CHECK_EQ_INT(v64, GL_DYNAMIC_DRAW);
    /* clear */
    GLuint word = 0x0A0B0C0Du;
    glClearNamedBufferData(b[1], GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, &word);
    glClearNamedBufferSubData(b[1], GL_R32UI, 16, 32, GL_RED_INTEGER, GL_UNSIGNED_INT, NULL);
    glGetNamedBufferSubData(b[1], 0, N, out);
    for (int i = 0; i < N / 4; i++) {
        GLuint want = (i >= 4 && i < 12) ? 0 : word, got;
        memcpy(&got, out + 4 * i, 4);
        if (got != want) { FAILF("word %d = 0x%x, expected 0x%x", i, got, want); break; }
    }
    /* mapping */
    uint8_t *p = glMapNamedBufferRange(b[0], 10, 100, GL_MAP_READ_BIT);
    REQUIRE(p != NULL);
    CHECK_BYTES(p, src + 10, 100);
    CHECK(glUnmapNamedBuffer(b[0]) == GL_TRUE);
    p = glMapNamedBufferRange(b[0], 0, 64, GL_MAP_WRITE_BIT | GL_MAP_FLUSH_EXPLICIT_BIT);
    REQUIRE(p != NULL);
    memset(p, 0x6C, 64);
    glFlushMappedNamedBufferRange(b[0], 0, 64);
    CHECK(glUnmapNamedBuffer(b[0]) == GL_TRUE);
    glGetNamedBufferSubData(b[0], 0, 64, out);
    memset(model, 0x6C, 64);
    CHECK_BYTES(out, model, 64);
    p = glMapNamedBuffer(b[0], GL_READ_ONLY);
    CHECK(p != NULL);
    void *q = NULL;
    glGetNamedBufferPointerv(b[0], GL_BUFFER_MAP_POINTER, &q);
    CHECK(q == p);
    CHECK(glUnmapNamedBuffer(b[0]) == GL_TRUE);
    /* storage */
    GLuint s;
    glCreateBuffers(1, &s);
    glNamedBufferStorage(s, 64, src, 0);
    CHECK_GL_OK();
    EXPECT_ERROR(GL_INVALID_OPERATION, glNamedBufferData(s, 64, src, GL_STATIC_DRAW));
    EXPECT_ERROR(GL_INVALID_OPERATION, glNamedBufferSubData(s, 0, 4, src));
    glGetNamedBufferSubData(s, 0, 64, out);
    CHECK_BYTES(out, src, 64);
    /* invalid names */
    EXPECT_ERROR(GL_INVALID_OPERATION, glNamedBufferData(0, 4, NULL, GL_STATIC_DRAW));
    EXPECT_ERROR(GL_INVALID_OPERATION, glNamedBufferData(123456, 4, NULL, GL_STATIC_DRAW));
    EXPECT_ERROR(GL_INVALID_OPERATION, glGetNamedBufferSubData(123456, 0, 4, out));
    EXPECT_ERROR(GL_INVALID_OPERATION, glCopyNamedBufferSubData(b[0], 123456, 0, 0, 4));
    EXPECT_ERROR(GL_INVALID_OPERATION, glMapNamedBufferRange(0, 0, 4, GL_MAP_READ_BIT));
    EXPECT_ERROR(GL_INVALID_OPERATION, glGetNamedBufferParameteriv(0, GL_BUFFER_SIZE, &v));
    EXPECT_ERROR(GL_INVALID_VALUE, glNamedBufferSubData(b[0], N - 2, 4, src));
    glDeleteBuffers(2, b);
    glDeleteBuffers(1, &s);
    CHECK_GL_OK();
}

TEST(dsa_does_not_touch_bindings) {
    GLuint a = make_buffer(GL_ARRAY_BUFFER, 16, NULL), d;
    glCreateBuffers(1, &d);
    glNamedBufferData(d, 16, NULL, GL_STATIC_DRAW);
    GLint v;
    glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &v);
    CHECK_EQ_INT(v, a);
    glDeleteBuffers(1, &a);
    glDeleteBuffers(1, &d);
}

/* ---- bindings and queries ---- */

TEST(indexed_bindings) {
    uint8_t z[1024] = {0};
    GLuint a = make_buffer(GL_UNIFORM_BUFFER, 1024, z), b = make_buffer(GL_UNIFORM_BUFFER, 1024, z);
    GLint v;
    GLint64 v64;
    glBindBufferBase(GL_UNIFORM_BUFFER, 3, a);
    CHECK_GL_OK();
    glGetIntegeri_v(GL_UNIFORM_BUFFER_BINDING, 3, &v);
    CHECK_EQ_INT(v, a);
    glGetIntegeri_v(GL_UNIFORM_BUFFER_START, 3, &v);
    CHECK_EQ_INT(v, 0);
    glGetIntegeri_v(GL_UNIFORM_BUFFER_SIZE, 3, &v);
    CHECK_EQ_INT(v, 0);
    glGetIntegerv(GL_UNIFORM_BUFFER_BINDING, &v); /* BindBufferBase also binds the generic point */
    CHECK_EQ_INT(v, a);
    glBindBufferRange(GL_UNIFORM_BUFFER, 5, b, 256, 100);
    CHECK_GL_OK();
    glGetIntegeri_v(GL_UNIFORM_BUFFER_BINDING, 5, &v);
    CHECK_EQ_INT(v, b);
    glGetIntegeri_v(GL_UNIFORM_BUFFER_START, 5, &v);
    CHECK_EQ_INT(v, 256);
    glGetIntegeri_v(GL_UNIFORM_BUFFER_SIZE, 5, &v);
    CHECK_EQ_INT(v, 100);
    glGetInteger64i_v(GL_UNIFORM_BUFFER_START, 5, &v64);
    CHECK_EQ_INT(v64, 256);
    glGetInteger64i_v(GL_UNIFORM_BUFFER_SIZE, 5, &v64);
    CHECK_EQ_INT(v64, 100);
    glGetIntegeri_v(GL_UNIFORM_BUFFER_BINDING, 3, &v); /* other points unaffected */
    CHECK_EQ_INT(v, a);
    /* shader storage and unbinding */
    glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 1, a, 512, 64);
    glGetIntegeri_v(GL_SHADER_STORAGE_BUFFER_BINDING, 1, &v);
    CHECK_EQ_INT(v, a);
    glGetIntegeri_v(GL_SHADER_STORAGE_BUFFER_START, 1, &v);
    CHECK_EQ_INT(v, 512);
    glBindBufferBase(GL_UNIFORM_BUFFER, 3, 0);
    glGetIntegeri_v(GL_UNIFORM_BUFFER_BINDING, 3, &v);
    CHECK_EQ_INT(v, 0);
    /* deleting a bound buffer unbinds it */
    glDeleteBuffers(1, &b);
    glGetIntegeri_v(GL_UNIFORM_BUFFER_BINDING, 5, &v);
    CHECK_EQ_INT(v, 0);
    CHECK_GL_OK();
    glDeleteBuffers(1, &a);
}

TEST(indexed_binding_errors) {
    GLint maxb = 0;
    glGetIntegerv(GL_MAX_UNIFORM_BUFFER_BINDINGS, &maxb);
    CHECK(maxb >= 36);
    uint8_t z[1024] = {0};
    GLuint a = make_buffer(GL_UNIFORM_BUFFER, 1024, z);
    GLint v;
    EXPECT_ERROR(GL_INVALID_VALUE, glBindBufferBase(GL_UNIFORM_BUFFER, (GLuint)maxb, a));
    EXPECT_ERROR(GL_INVALID_VALUE, glBindBufferRange(GL_UNIFORM_BUFFER, (GLuint)maxb, a, 0, 4));
    EXPECT_ERROR(GL_INVALID_ENUM, glBindBufferBase(GL_ARRAY_BUFFER, 0, a));
    EXPECT_ERROR(GL_INVALID_ENUM, glBindBufferRange(0x1234, 0, a, 0, 4));
    EXPECT_ERROR(GL_INVALID_VALUE, glBindBufferRange(GL_UNIFORM_BUFFER, 0, a, 1, 4)); /* misaligned */
    EXPECT_ERROR(GL_INVALID_VALUE, glBindBufferRange(GL_UNIFORM_BUFFER, 0, a, 0, 0)); /* size 0 */
    EXPECT_ERROR(GL_INVALID_VALUE, glBindBufferRange(GL_UNIFORM_BUFFER, 0, a, -256, 4));
    EXPECT_ERROR(GL_INVALID_VALUE, glGetIntegeri_v(GL_UNIFORM_BUFFER_BINDING, (GLuint)maxb, &v));
    EXPECT_ERROR(GL_INVALID_OPERATION, glBindBufferBase(GL_UNIFORM_BUFFER, 0, 99999)); /* never generated (core) */
    glDeleteBuffers(1, &a);
}

TEST(bind_errors) {
    EXPECT_ERROR(GL_INVALID_ENUM, glBindBuffer(0x1234, 0));
    EXPECT_ERROR(GL_INVALID_OPERATION, glBindBuffer(GL_ARRAY_BUFFER, 424242)); /* core: only generated names */
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    CHECK_GL_OK();
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    EXPECT_ERROR(GL_INVALID_OPERATION, glBufferData(GL_ARRAY_BUFFER, 4, NULL, GL_STATIC_DRAW));
    EXPECT_ERROR(GL_INVALID_OPERATION, glBufferSubData(GL_ARRAY_BUFFER, 0, 4, &b));
    EXPECT_ERROR(GL_INVALID_OPERATION, glGetBufferSubData(GL_ARRAY_BUFFER, 0, 4, &b));
    glBindBuffer(GL_ARRAY_BUFFER, b);
    EXPECT_ERROR(GL_INVALID_VALUE, glBufferData(GL_ARRAY_BUFFER, -1, NULL, GL_STATIC_DRAW));
    EXPECT_ERROR(GL_INVALID_ENUM, glBufferData(GL_ARRAY_BUFFER, 4, NULL, 0x1234));
    EXPECT_ERROR(GL_INVALID_ENUM, glBufferData(0x1234, 4, NULL, GL_STATIC_DRAW));
    EXPECT_ERROR(GL_INVALID_VALUE, glGenBuffers(-1, &b));
    glDeleteBuffers(1, &b);
    GLuint zero = 0;
    glDeleteBuffers(1, &zero); /* silently ignored */
    CHECK_GL_OK();
}

TEST(subdata_and_get_errors) {
    uint8_t z[64] = {0};
    GLuint b = make_buffer(GL_ARRAY_BUFFER, 64, z);
    EXPECT_ERROR(GL_INVALID_VALUE, glBufferSubData(GL_ARRAY_BUFFER, 60, 8, z));
    EXPECT_ERROR(GL_INVALID_VALUE, glBufferSubData(GL_ARRAY_BUFFER, -1, 4, z));
    EXPECT_ERROR(GL_INVALID_VALUE, glBufferSubData(GL_ARRAY_BUFFER, 0, -4, z));
    EXPECT_ERROR(GL_INVALID_VALUE, glGetBufferSubData(GL_ARRAY_BUFFER, 60, 8, z));
    EXPECT_ERROR(GL_INVALID_VALUE, glGetBufferSubData(GL_ARRAY_BUFFER, -1, 4, z));
    EXPECT_ERROR(GL_INVALID_VALUE, glGetBufferSubData(GL_ARRAY_BUFFER, 0, -4, z));
    glDeleteBuffers(1, &b);
}

TEST(buffer_parameters) {
    GLuint b = make_buffer(GL_ARRAY_BUFFER, 100, NULL);
    GLint v;
    GLint64 v64;
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_SIZE, &v);
    CHECK_EQ_INT(v, 100);
    glGetBufferParameteri64v(GL_ARRAY_BUFFER, GL_BUFFER_SIZE, &v64);
    CHECK_EQ_INT(v64, 100);
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_USAGE, &v);
    CHECK_EQ_INT(v, GL_DYNAMIC_DRAW);
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_MAPPED, &v);
    CHECK_EQ_INT(v, 0);
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_ACCESS, &v);
    CHECK_EQ_INT(v, GL_READ_WRITE);
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_ACCESS_FLAGS, &v);
    CHECK_EQ_INT(v, 0);
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_IMMUTABLE_STORAGE, &v);
    CHECK_EQ_INT(v, 0);
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_STORAGE_FLAGS, &v);
    CHECK_EQ_INT(v, 0);
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_MAP_OFFSET, &v);
    CHECK_EQ_INT(v, 0);
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_MAP_LENGTH, &v);
    CHECK_EQ_INT(v, 0);
    CHECK_GL_OK();
    EXPECT_ERROR(GL_INVALID_ENUM, glGetBufferParameteriv(GL_ARRAY_BUFFER, 0x1234, &v));
    EXPECT_ERROR(GL_INVALID_ENUM, glGetBufferParameteri64v(GL_ARRAY_BUFFER, 0x1234, &v64));
    EXPECT_ERROR(GL_INVALID_ENUM, glGetBufferParameteriv(0x1234, GL_BUFFER_SIZE, &v));
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    EXPECT_ERROR(GL_INVALID_OPERATION, glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_SIZE, &v));
    glDeleteBuffers(1, &b);
}

TEST(invalidate_buffer) {
    uint8_t src[64], out[64];
    fill(src, 64, 14);
    GLuint b = make_buffer(GL_ARRAY_BUFFER, 64, src);
    glInvalidateBufferSubData(b, 0, 16);
    glInvalidateBufferData(b);
    CHECK_GL_OK();
    EXPECT_ERROR(GL_INVALID_VALUE, glInvalidateBufferSubData(b, 60, 8));
    EXPECT_ERROR(GL_INVALID_VALUE, glInvalidateBufferSubData(b, -1, 8));
    EXPECT_ERROR(GL_INVALID_VALUE, glInvalidateBufferData(987654));
    /* the buffer is still usable */
    glBufferSubData(GL_ARRAY_BUFFER, 0, 64, src);
    read_back(GL_ARRAY_BUFFER, 0, 64, out);
    CHECK_BYTES(out, src, 64);
    glDeleteBuffers(1, &b);
}

TEST(large_buffer_roundtrip) {
    size_t n = 4u << 20;
    uint8_t *src = malloc(n), *dst = calloc(n, 1);
    fill(src, n, 15);
    GLuint b = make_buffer(GL_ARRAY_BUFFER, n, NULL);
    glBufferSubData(GL_ARRAY_BUFFER, 1, (GLsizeiptr)(n - 3), src + 1);
    src[0] = 0; /* undefined data store contents: only compare the written bytes */
    glFinish();
    read_back(GL_ARRAY_BUFFER, 1, n - 3, dst + 1);
    CHECK_BYTES(dst + 1, src + 1, n - 3);
    CHECK_GL_OK();
    glDeleteBuffers(1, &b);
    free(src);
    free(dst);
}
