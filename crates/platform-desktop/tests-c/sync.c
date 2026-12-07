/* Sync object tests: glFenceSync, glClientWaitSync, glWaitSync, glGetSynciv, glDeleteSync, glIsSync, errors. */
#include "check.h"

#define SEC 1000000000ull

static int is_signaled_result(GLenum r) { return r == GL_ALREADY_SIGNALED || r == GL_CONDITION_SATISFIED; }

/* Records some GPU work (a buffer copy of n bytes) so that a fence after it has something to wait for. */
static void some_gpu_work(size_t n) {
    GLuint b[2];
    glGenBuffers(2, b);
    glBindBuffer(GL_COPY_READ_BUFFER, b[0]);
    glBufferData(GL_COPY_READ_BUFFER, (GLsizeiptr)n, NULL, GL_STATIC_COPY);
    glBindBuffer(GL_COPY_WRITE_BUFFER, b[1]);
    glBufferData(GL_COPY_WRITE_BUFFER, (GLsizeiptr)n, NULL, GL_STATIC_COPY);
    for (int i = 0; i < 4; i++) glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, (GLsizeiptr)n);
    glDeleteBuffers(2, b);
}

TEST(fence_basic) {
    glClearColor(0.1f, 0.2f, 0.3f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    GLsync s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    REQUIRE(s != NULL);
    CHECK_GL_OK();
    CHECK(glIsSync(s) == GL_TRUE);
    glFinish();
    CHECK_EQ_INT(glClientWaitSync(s, 0, 0), GL_ALREADY_SIGNALED);
    CHECK_GL_OK();
    glDeleteSync(s);
    CHECK(glIsSync(s) == GL_FALSE);
    CHECK_GL_OK();
}

TEST(wait_timeout_zero_before_finish) {
    some_gpu_work(8u << 20);
    GLsync s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    REQUIRE(s != NULL);
    GLenum r = glClientWaitSync(s, 0, 0); /* either is legal: the work may or may not be done */
    CHECK(r == GL_ALREADY_SIGNALED || r == GL_TIMEOUT_EXPIRED);
    CHECK_GL_OK();
    glFinish();
    CHECK_EQ_INT(glClientWaitSync(s, 0, 0), GL_ALREADY_SIGNALED);
    glDeleteSync(s);
}

TEST(wait_with_flush_bit_and_timeout) {
    some_gpu_work(16u << 20);
    GLsync s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    REQUIRE(s != NULL);
    GLenum r = glClientWaitSync(s, GL_SYNC_FLUSH_COMMANDS_BIT, 5 * SEC);
    CHECK(is_signaled_result(r));
    CHECK_GL_OK();
    /* once signalled it stays signalled, with and without the flush bit */
    CHECK_EQ_INT(glClientWaitSync(s, GL_SYNC_FLUSH_COMMANDS_BIT, 0), GL_ALREADY_SIGNALED);
    CHECK_EQ_INT(glClientWaitSync(s, 0, 1 * SEC), GL_ALREADY_SIGNALED);
    CHECK_EQ_INT(glClientWaitSync(s, 0, GL_TIMEOUT_IGNORED), GL_ALREADY_SIGNALED);
    glDeleteSync(s);
    CHECK_GL_OK();
}

TEST(wait_one_second_after_finish) {
    GLsync s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    glFinish();
    GLenum r = glClientWaitSync(s, GL_SYNC_FLUSH_COMMANDS_BIT, 1 * SEC);
    CHECK(is_signaled_result(r));
    glDeleteSync(s);
}

TEST(wait_without_flush_bit_eventually_signals) {
    /* Without the flush bit the fence may never be submitted (GL allows a timeout); after glFlush it must finish. */
    some_gpu_work(1u << 20);
    GLsync s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    glFlush();
    GLenum r = glClientWaitSync(s, 0, 5 * SEC);
    CHECK(is_signaled_result(r));
    glDeleteSync(s);
}

TEST(get_synciv) {
    some_gpu_work(4u << 20);
    GLsync s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    GLint v = -1;
    GLsizei len = -1;
    glGetSynciv(s, GL_OBJECT_TYPE, 1, &len, &v);
    CHECK_EQ_INT(v, GL_SYNC_FENCE);
    CHECK_EQ_INT(len, 1);
    glGetSynciv(s, GL_SYNC_CONDITION, 1, &len, &v);
    CHECK_EQ_INT(v, GL_SYNC_GPU_COMMANDS_COMPLETE);
    glGetSynciv(s, GL_SYNC_FLAGS, 1, &len, &v);
    CHECK_EQ_INT(v, 0);
    glGetSynciv(s, GL_SYNC_STATUS, 1, &len, &v);
    CHECK(v == GL_SIGNALED || v == GL_UNSIGNALED);
    CHECK_GL_OK();
    /* bufSize 0 writes nothing; a null length is allowed */
    v = 1234;
    len = -1;
    glGetSynciv(s, GL_SYNC_STATUS, 0, &len, &v);
    CHECK_EQ_INT(len, 0);
    CHECK_EQ_INT(v, 1234);
    v = -1;
    glGetSynciv(s, GL_SYNC_CONDITION, 1, NULL, &v);
    CHECK_EQ_INT(v, GL_SYNC_GPU_COMMANDS_COMPLETE);
    /* the status turns SIGNALED after a finish */
    glFinish();
    glGetSynciv(s, GL_SYNC_STATUS, 1, &len, &v);
    CHECK_EQ_INT(v, GL_SIGNALED);
    CHECK_GL_OK();
    glDeleteSync(s);
}

TEST(status_polling_reaches_signaled) {
    some_gpu_work(16u << 20);
    GLsync s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    glFlush();
    GLint v = GL_UNSIGNALED;
    for (int i = 0; i < 2000 && v != GL_SIGNALED; i++) {
        glGetSynciv(s, GL_SYNC_STATUS, 1, NULL, &v);
        if (v != GL_SIGNALED) glClientWaitSync(s, 0, 1000000ull);
    }
    CHECK_EQ_INT(v, GL_SIGNALED);
    glDeleteSync(s);
}

TEST(wait_sync_server_side) {
    GLsync s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    glWaitSync(s, 0, GL_TIMEOUT_IGNORED);
    CHECK_GL_OK();
    /* commands after the wait still work */
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    unsigned char px[4] = {0};
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(px[0] == 0 && px[1] == 255 && px[2] == 0 && px[3] == 255);
    CHECK_EQ_INT(glClientWaitSync(s, 0, 1 * SEC), GL_ALREADY_SIGNALED);
    glDeleteSync(s);
    CHECK_GL_OK();
}

TEST(many_fences) {
    GLsync f[32];
    for (int i = 0; i < 32; i++) {
        glClear(GL_COLOR_BUFFER_BIT);
        f[i] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        REQUIRE(f[i] != NULL);
        for (int j = 0; j < i; j++) CHECK(f[j] != f[i]);
    }
    /* waiting on the last one signals all earlier ones */
    GLenum r = glClientWaitSync(f[31], GL_SYNC_FLUSH_COMMANDS_BIT, 5 * SEC);
    CHECK(is_signaled_result(r));
    for (int i = 0; i < 32; i++) {
        CHECK_EQ_INT(glClientWaitSync(f[i], 0, 0), GL_ALREADY_SIGNALED);
        glDeleteSync(f[i]);
    }
    CHECK_GL_OK();
}

TEST(delete_and_is_sync) {
    GLsync s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    CHECK(glIsSync(s) == GL_TRUE);
    CHECK(glIsSync(NULL) == GL_FALSE);
    CHECK(glIsSync((GLsync)(uintptr_t)0x7777) == GL_FALSE);
    glDeleteSync(NULL); /* ignored */
    CHECK_GL_OK();
    glDeleteSync(s);
    CHECK_GL_OK();
    CHECK(glIsSync(s) == GL_FALSE);
    EXPECT_ERROR(GL_INVALID_VALUE, glDeleteSync(s)); /* already deleted */
    CHECK(glIsSync((GLsync)(uintptr_t)0x7777) == GL_FALSE); /* glIsSync never errors */
    CHECK_GL_OK();
}

TEST(sync_errors) {
    EXPECT_ERROR(GL_INVALID_ENUM, (void)glFenceSync(0x1234, 0));
    EXPECT_ERROR(GL_INVALID_ENUM, (void)glFenceSync(GL_SYNC_FLUSH_COMMANDS_BIT, 0));
    EXPECT_ERROR(GL_INVALID_VALUE, (void)glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 1));
    CHECK(glFenceSync(0x1234, 0) == NULL);
    CHECK_GL_ERROR(GL_INVALID_ENUM);

    GLsync s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    GLsync bogus = (GLsync)(uintptr_t)0x7777;
    GLenum r;
    r = glClientWaitSync(bogus, 0, 0);
    CHECK_EQ_INT(r, GL_WAIT_FAILED);
    CHECK_GL_ERROR(GL_INVALID_VALUE);
    r = glClientWaitSync(NULL, 0, 0);
    CHECK_EQ_INT(r, GL_WAIT_FAILED);
    CHECK_GL_ERROR(GL_INVALID_VALUE);
    r = glClientWaitSync(s, 0x2, 0); /* only FLUSH_COMMANDS_BIT is valid */
    CHECK_EQ_INT(r, GL_WAIT_FAILED);
    CHECK_GL_ERROR(GL_INVALID_VALUE);

    EXPECT_ERROR(GL_INVALID_VALUE, glWaitSync(bogus, 0, GL_TIMEOUT_IGNORED));
    EXPECT_ERROR(GL_INVALID_VALUE, glWaitSync(s, 1, GL_TIMEOUT_IGNORED));
    EXPECT_ERROR(GL_INVALID_VALUE, glWaitSync(s, 0, 1000));

    GLint v = 77;
    EXPECT_ERROR(GL_INVALID_VALUE, glGetSynciv(bogus, GL_SYNC_STATUS, 1, NULL, &v));
    EXPECT_ERROR(GL_INVALID_ENUM, glGetSynciv(s, 0x1234, 1, NULL, &v));
    EXPECT_ERROR(GL_INVALID_VALUE, glGetSynciv(s, GL_SYNC_STATUS, -1, NULL, &v));
    CHECK_EQ_INT(v, 77);
    glDeleteSync(s);
}
