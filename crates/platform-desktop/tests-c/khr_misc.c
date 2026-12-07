/* Cases of the KHR-GL46 conformance suite that failed in the first native run: packed_depth_stencil error checks,
 * map_buffer_alignment, persistent mappings written by the GPU, GL_QUERY_BUFFER results, stale mapping pointers,
 * overflow queries. Each check reports its own failure. */
#include "check.h"

#define GL_FRAMEBUFFER 0x8D40
#define GL_COLOR_ATTACHMENT0 0x8CE0
#define GL_DEPTH_ATTACHMENT 0x8D00
#define GL_STENCIL_ATTACHMENT 0x8D20
#define GL_NONE 0
#define GL_RED 0x1903
#define GL_RG 0x8227
#define GL_RGB 0x1907
#define GL_RGBA 0x1908
#define GL_BGR 0x80E0
#define GL_BGRA 0x80E1
#define GL_GREEN 0x1904
#define GL_BLUE 0x1905
#define GL_UNSIGNED_BYTE 0x1401
#define GL_UNSIGNED_SHORT 0x1403
#define GL_FLOAT 0x1406
#define GL_UNSIGNED_INT 0x1405
#define GL_UNSIGNED_SHORT_5_6_5 0x8363
#define GL_PIXEL_PACK_BUFFER 0x88EB
#define GL_QUERY_BUFFER 0x9192
#define GL_MAP_COHERENT_BIT 0x0080
#define GL_MAP_FLUSH_EXPLICIT_BIT 0x0010
#define GL_MAP_WRITE_BIT_ 0x0002
#define GL_DYNAMIC_STORAGE_BIT 0x0100
#define GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT 0x4000
#define GL_COPY_WRITE_BUFFER 0x8F37
#define GL_ARRAY_BUFFER 0x8892
#define GL_DYNAMIC_DRAW 0x88E8
#define GL_R8UI 0x8232
#define GL_QUERY_RESULT 0x8866
#define GL_TRANSFORM_FEEDBACK_OVERFLOW 0x82EC
#define GL_ELEMENT_ARRAY_BUFFER 0x8893
#define GL_MAP_READ_BIT_ 0x0001
GLboolean glIsEnabled(GLenum);
void glGenFramebuffers(GLsizei, GLuint *);
void glBindFramebuffer(GLenum, GLuint);
void glFramebufferTexture2D(GLenum, GLenum, GLenum, GLuint, GLint);
void glMemoryBarrier(GLbitfield);
void glGenQueries(GLsizei, GLuint *);
void glDeleteQueries(GLsizei, const GLuint *);
void glBeginQuery(GLenum, GLuint);
void glEndQuery(GLenum);
void glDeleteFramebuffers(GLsizei, const GLuint *);
void glGetQueryObjectuiv(GLuint, GLenum, GLuint *);
void glCopyBufferSubData(GLenum, GLenum, GLintptr, GLintptr, GLsizeiptr);

/* The error checks of KHR-GL46.packed_depth_stencil.validate_errors. */
static void packed_errors(GLenum format, GLenum type) {
    enum { N = 8 };
    float data[4 * N * N];
    memset(data, 0, sizeof data);
    GLuint tex, fbo;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, 0x2801, 0x2600);
    glTexParameteri(GL_TEXTURE_2D, 0x2800, 0x2600);
    glTexImage2D(GL_TEXTURE_2D, 0, (GLint)format, N, N, 0, GL_DEPTH_STENCIL, type, data);
    CHECK_GL_OK();
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, tex, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_TEXTURE_2D, tex, 0);
    glDrawBuffer(GL_NONE);
    glReadBuffer(GL_NONE);
    CHECK_GL_OK();
    static const GLenum bad_types[] = {GL_UNSIGNED_BYTE, 0x1400, GL_UNSIGNED_SHORT, 0x1402, GL_UNSIGNED_INT, 0x1404, 0x140B, GL_FLOAT, GL_UNSIGNED_SHORT_5_6_5, 0x8368 /*5_9_9_9_REV*/, 0x8032 /*BYTE_3_3_2*/};
    for (unsigned i = 0; i < sizeof bad_types / sizeof *bad_types; i++) {
        glReadPixels(0, 0, N, N, GL_DEPTH_STENCIL, bad_types[i], data);
        char m[64]; snprintf(m, sizeof m, "readpixels DEPTH_STENCIL type 0x%x", bad_types[i]);
        check_gl_error(__FILE__, __LINE__, GL_INVALID_ENUM, m);
    }
    static const GLenum bad_formats[] = {GL_STENCIL_INDEX, GL_RED, GL_GREEN, GL_BLUE, GL_RG, GL_RGB, GL_RGBA, GL_BGR, GL_BGRA, GL_RED_INTEGER, 0x8D98 /*RGBA_INTEGER*/};
    for (unsigned i = 0; i < sizeof bad_formats / sizeof *bad_formats; i++) {
        glReadPixels(0, 0, N, N, bad_formats[i], type, data);
        char m[64]; snprintf(m, sizeof m, "readpixels format 0x%x with packed type", bad_formats[i]);
        check_gl_error(__FILE__, __LINE__, GL_INVALID_OPERATION, m);
    }
    /* DEPTH_STENCIL read with only a depth attachment / only a stencil attachment / no depth stencil */
    for (int i = 0; i < 2; i++) {
        GLuint t2, f2;
        glGenTextures(1, &t2);
        glGenFramebuffers(1, &f2);
        glBindFramebuffer(GL_FRAMEBUFFER, f2);
        glFramebufferTexture2D(GL_FRAMEBUFFER, i == 0 ? GL_DEPTH_ATTACHMENT : GL_STENCIL_ATTACHMENT, GL_TEXTURE_2D, tex, 0);
        glBindTexture(GL_TEXTURE_2D, t2);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, N, N, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t2, 0);
        glReadPixels(0, 0, N, N, GL_DEPTH_STENCIL, type, data);
        check_gl_error(__FILE__, __LINE__, GL_INVALID_OPERATION, i == 0 ? "readpixels depth-only fbo" : "readpixels stencil-only fbo");
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glDeleteFramebuffers(1, &f2);
        glDeleteTextures(1, &t2);
    }
    /* GetTexImage with a depth format of a color texture */
    static const GLenum bases[] = {GL_RED, GL_RG, GL_RGB, GL_RGBA};
    for (unsigned i = 0; i < 4; i++) {
        GLuint t3;
        glGenTextures(1, &t3);
        glBindTexture(GL_TEXTURE_2D, t3);
        glTexParameteri(GL_TEXTURE_2D, 0x2801, 0x2600);
        glTexParameteri(GL_TEXTURE_2D, 0x2800, 0x2600);
        glTexImage2D(GL_TEXTURE_2D, 0, (GLint)bases[i], N, N, 0, bases[i], GL_UNSIGNED_BYTE, 0);
        glGetTexImage(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, data);
        check_gl_error(__FILE__, __LINE__, GL_INVALID_OPERATION, "GetTexImage DEPTH_COMPONENT of color texture");
        glGetTexImage(GL_TEXTURE_2D, 0, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, data);
        check_gl_error(__FILE__, __LINE__, GL_INVALID_OPERATION, "GetTexImage DEPTH_STENCIL of color texture");
        glDeleteTextures(1, &t3);
    }
    /* TexImage with mismatching internal format / format */
    for (int i = 0; i < 4; i++) {
        int limit = i < 2 ? (int)(sizeof bad_formats / sizeof *bad_formats) : 4;
        for (int j = 0; j < limit; j++) {
            GLint internal; GLenum fmt;
            switch (i) {
            case 0: internal = GL_DEPTH_COMPONENT; fmt = bad_formats[j]; break;
            case 1: internal = GL_DEPTH_STENCIL; fmt = bad_formats[j]; break;
            case 2: internal = (GLint)bases[j]; fmt = GL_DEPTH_COMPONENT; break;
            default: internal = (GLint)bases[j]; fmt = GL_DEPTH_STENCIL; break;
            }
            GLuint t4;
            glGenTextures(1, &t4);
            glBindTexture(GL_TEXTURE_2D, t4);
            glTexImage2D(GL_TEXTURE_2D, 0, internal, N, N, 0, fmt, fmt == GL_DEPTH_STENCIL ? GL_UNSIGNED_INT_24_8 : GL_UNSIGNED_BYTE, 0);
            GLenum got = glGetError();
            if (!(fmt == GL_STENCIL_INDEX && i < 2) && got != GL_INVALID_OPERATION) FAILF("TexImage internal 0x%x format 0x%x: error 0x%x", internal, fmt, got);
            glDeleteTextures(1, &t4);
        }
    }
    /* CopyTexImage to DEPTH_STENCIL from a framebuffer without both */
    GLuint tex5, f5[2];
    glGenTextures(1, &tex5);
    glBindTexture(GL_TEXTURE_2D, tex5);
    glGenFramebuffers(2, f5);
    for (int i = 0; i < 2; i++) {
        glBindFramebuffer(GL_FRAMEBUFFER, f5[i]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, i == 0 ? GL_DEPTH_ATTACHMENT : GL_STENCIL_ATTACHMENT, GL_TEXTURE_2D, tex, 0);
        glDrawBuffer(GL_NONE);
        glReadBuffer(GL_NONE);
        glBindTexture(GL_TEXTURE_2D, tex5);
        glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_STENCIL, 0, 0, N, N, 0);
        GLenum e = glGetError();
        if (e != GL_INVALID_OPERATION && e != GL_INVALID_ENUM) {
            glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_STENCIL, 0, 0, N, N, 0);
            check_gl_error(__FILE__, __LINE__, GL_INVALID_OPERATION, "CopyTexImage DEPTH_STENCIL from single-aspect fbo (first returned no error)");
        }
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

TEST(packed_depth_stencil_errors_24_8) { packed_errors(GL_DEPTH24_STENCIL8, GL_UNSIGNED_INT_24_8); }
TEST(packed_depth_stencil_errors_32f_8) { packed_errors(GL_DEPTH32F_STENCIL8, GL_FLOAT_32_UNSIGNED_INT_24_8_REV); }

/* The loop of KHR-GL46.map_buffer_alignment.functional for every target. */
TEST(map_buffer_alignment) {
    static const GLenum targets[] = {GL_ARRAY_BUFFER, 0x92C0 /*ATOMIC_COUNTER*/, GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0x90EE /*DISPATCH_INDIRECT*/, 0x8F3F /*DRAW_INDIRECT*/,
        GL_ELEMENT_ARRAY_BUFFER, GL_PIXEL_PACK_BUFFER, 0x88EC, GL_QUERY_BUFFER, 0x90D2 /*SSBO*/, 0x8C2A /*TEXTURE_BUFFER*/, 0x8C8E /*TF*/, 0x8A11 /*UB*/};
    GLint align = 0;
    glGetIntegerv(0x90BC, &align);
    CHECK(align >= 64);
    size_t n = (size_t)2 * (size_t)align;
    unsigned char *data = malloc(n);
    for (size_t i = 0; i < n; i++) data[i] = (unsigned char)i;
    GLint offset = align - 1;
    static const GLbitfield flags[] = {1, 2, 3, 0x100 | 1, 0x100 | 2, 0x100 | 3, 0x40 | 1, 0x40 | 2, 0x40 | 3, 0x40 | 0x100 | 1, 0x40 | 0x100 | 2, 0x40 | 0x100 | 3,
        0xC0 | 1, 0xC0 | 2, 0xC0 | 3, 0xC0 | 0x100 | 1, 0xC0 | 0x100 | 2, 0xC0 | 0x100 | 3, 0x200 | 0xC0 | 1, 0x200 | 0xC0 | 2, 0x200 | 0xC0 | 3, 0x200 | 0xC0 | 0x100 | 1,
        0x200 | 0xC0 | 0x100 | 2, 0x200 | 0xC0 | 0x100 | 3};
    static const GLenum limits[] = {0x8B4B /*MAX_VARYING_COMPONENTS*/, 0x92D8 /*MAX_ATOMIC_COUNTER_BUFFER_SIZE*/, 0, 0, 0, 0, 0x80E9 /*MAX_ELEMENTS_INDICES*/, 0, 0, 0,
        0x90DE /*MAX_SHADER_STORAGE_BLOCK_SIZE*/, 0x8C2B /*MAX_TEXTURE_BUFFER_SIZE*/, 0x8C8A /*MAX_TF_INTERLEAVED*/, 0x8A30 /*MAX_UNIFORM_BLOCK_SIZE*/};
    for (unsigned t = 0; t < sizeof targets / sizeof *targets; t++) {
        GLint lim = (GLint)n;
        if (limits[t]) { glGetIntegerv(limits[t], &lim); CHECK_GL_OK(); }
        if (limits[t] == 0x8B4B || limits[t] == 0x8C8A) lim *= 4; else if (limits[t] == 0x80E9) lim *= 4;
        if (lim > (GLint)n) lim = (GLint)n;
        if (lim < 1) { FAILF("limit for target 0x%x is %d", targets[t], lim); continue; }
        size_t bs = (size_t)lim;
        offset = lim - 1 < align - 1 ? lim - 1 : align - 1;
        for (unsigned f = 0; f < sizeof flags / sizeof *flags; f++) {
            GLuint b;
            glGenBuffers(1, &b);
            glBindBuffer(targets[t], b);
            glBufferStorage(targets[t], (GLsizeiptr)bs, data, flags[f]);
            CHECK_GL_OK();
            GLenum acc = 0x88BA;
            if (!(flags[f] & 1)) acc = 0x88B9; else if (!(flags[f] & 2)) acc = 0x88B8;
            unsigned char *p = glMapBuffer(targets[t], acc);
            CHECK_GL_OK();
            if (p && acc != 0x88B9 && memcmp(p, data, bs)) FAILF("MapBuffer target 0x%x flags 0x%x: wrong contents", targets[t], flags[f]);
            if (p && ((uintptr_t)p % (uintptr_t)align)) FAILF("MapBuffer pointer %p is not aligned to %d", (void *)p, align);
            glUnmapBuffer(targets[t]);
            CHECK_GL_OK();
            GLbitfield ra = flags[f] & ~(0x100u | 0x200u);
            p = glMapBufferRange(targets[t], offset, (GLsizeiptr)bs - offset, ra);
            CHECK_GL_OK();
            if (p && (((uintptr_t)p - (uintptr_t)offset) % (uintptr_t)align)) FAILF("MapBufferRange pointer %p for offset %d is not aligned to %d", (void *)p, offset, align);
            if (p && (ra & 1) && memcmp(p, data + offset, bs - offset)) FAILF("MapBufferRange target 0x%x flags 0x%x: wrong contents", targets[t], flags[f]);
            glUnmapBuffer(targets[t]);
            CHECK_GL_OK();
            glBindBuffer(targets[t], 0);
            glDeleteBuffers(1, &b);
        }
    }
    free(data);
}

/* A pointer of an unmapped mapping stays readable (the stock test reads it after glUnmapBuffer). */
TEST(stale_mapping_pointer) {
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferData(GL_ARRAY_BUFFER, 40, NULL, GL_DYNAMIC_DRAW);
    int *p = glMapBufferRange(GL_ARRAY_BUFFER, 0, 4, 0x2 | 0x10);
    REQUIRE(p != NULL);
    p[0] = 100;
    glFlushMappedBufferRange(GL_ARRAY_BUFFER, 0, 4);
    glUnmapBuffer(GL_ARRAY_BUFFER);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    char junk[4096];
    for (int i = 0; i < 64; i++) { int *q = malloc(4096); memset(q, 0x55, 4096); free(q); }
    (void)junk;
    CHECK_EQ_INT(p[0], 100);
    glDeleteBuffers(1, &b);
}

/* A persistent read mapping sees the bytes of a ReadPixels into the buffer after MemoryBarrier + Finish. */
TEST(persistent_map_read_pixels) {
    enum { W = 8, H = 8 };
    unsigned char a[W * H], c[W * H];
    for (int i = 0; i < W * H; i++) { a[i] = (unsigned char)i; c[i] = (unsigned char)(W * H - i); }
    GLuint buf, tex, fbo;
    glGenBuffers(1, &buf);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, buf);
    glBufferStorage(GL_PIXEL_PACK_BUFFER, W * H, NULL, 0x40 | 1 | 2);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R8UI, W, H);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, W, H, GL_RED_INTEGER, GL_UNSIGNED_BYTE, a);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    glReadPixels(0, 0, W, H, GL_RED_INTEGER, GL_UNSIGNED_BYTE, 0);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, W, H, GL_RED_INTEGER, GL_UNSIGNED_BYTE, c);
    unsigned char *p = glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, W * H, 0x40 | 1 | 2);
    REQUIRE(p != NULL);
    glReadPixels(0, 0, W, H, GL_RED_INTEGER, GL_UNSIGNED_BYTE, 0);
    glMemoryBarrier(GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT);
    glFinish();
    CHECK_BYTES(p, c, W * H);
    glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
}

/* glGetQueryObject* with a query buffer bound writes the result at the offset (no crash on the offset as pointer). */
TEST(query_object_into_query_buffer) {
    GLuint q, b;
    glGenQueries(1, &q);
    glBeginQuery(0x8C2F /*ANY_SAMPLES_PASSED*/, q);
    glEndQuery(0x8C2F);
    glGenBuffers(1, &b);
    glBindBuffer(GL_QUERY_BUFFER, b);
    unsigned init[4] = {0xDEADBEEF, 0xDEADBEEF, 0xDEADBEEF, 0xDEADBEEF};
    glBufferData(GL_QUERY_BUFFER, sizeof init, init, 0x88E1);
    glGetQueryObjectuiv(q, GL_QUERY_RESULT, (GLuint *)(uintptr_t)4);
    CHECK_GL_OK();
    glBindBuffer(GL_QUERY_BUFFER, 0);
    unsigned out[4] = {0};
    glBindBuffer(GL_COPY_READ_BUFFER, b);
    glGetBufferSubData(GL_COPY_READ_BUFFER, 0, sizeof out, out);
    CHECK_EQ_INT(out[0], 0xDEADBEEF);
    CHECK_EQ_INT(out[1], 0);
    CHECK_EQ_INT(out[2], 0xDEADBEEF);
    glDeleteBuffers(1, &b);
    glDeleteQueries(1, &q);
}

/* Rendering into an RGB9_E5 renderbuffer with a depth renderbuffer (KHR-GL46.internalformat.renderbuffer.rgb9_e5):
 * clears and depth-tested draws must read back like the default framebuffer. */
GLuint glCreateShader(GLenum);
void glShaderSource(GLuint, GLsizei, const char *const *, const GLint *);
void glCompileShader(GLuint);
GLuint glCreateProgram(void);
void glAttachShader(GLuint, GLuint);
void glLinkProgram(GLuint);
void glUseProgram(GLuint);
void glDrawArrays(GLenum, GLint, GLsizei);
void glGenVertexArrays(GLsizei, GLuint *);
void glBindVertexArray(GLuint);
void glGenRenderbuffers(GLsizei, GLuint *);
void glBindRenderbuffer(GLenum, GLuint);
void glRenderbufferStorage(GLenum, GLenum, GLsizei, GLsizei);
void glFramebufferRenderbuffer(GLenum, GLenum, GLenum, GLuint);
GLenum glCheckFramebufferStatus(GLenum);
void glClear(GLbitfield);
void glClearColor(GLfloat, GLfloat, GLfloat, GLfloat);

void glColorMask(GLboolean, GLboolean, GLboolean, GLboolean);
void glEnable(GLenum);
void glViewport(GLint, GLint, GLsizei, GLsizei);
void glUniform1f(GLint, GLfloat);
void glUniform4f(GLint, GLfloat, GLfloat, GLfloat, GLfloat);
GLint glGetUniformLocation(GLuint, const char *);
#define GL_DEPTH_TEST 0x0B71
void glDepthFunc(GLenum);
static GLuint mkprog(const char *vs, const char *fs) {
    GLuint p = glCreateProgram();
    GLuint s = glCreateShader(0x8B31); glShaderSource(s, 1, &vs, NULL); glCompileShader(s); glAttachShader(p, s);
    s = glCreateShader(0x8B30); glShaderSource(s, 1, &fs, NULL); glCompileShader(s); glAttachShader(p, s);
    glLinkProgram(p);
    return p;
}
static void rgb9_scene(int use_fbo, unsigned char out[4], unsigned char out2[4]) {
    enum { W = 16, H = 16 };
    GLuint fbo = 0, rb[2];
    dump_debug_log("drain");
    if (use_fbo) {
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glGenRenderbuffers(2, rb);
        glBindRenderbuffer(0x8D41, rb[0]);
        glRenderbufferStorage(0x8D41, 0x8C3D /*RGB9_E5*/, W, H);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, 0x8D41, rb[0]);
        glBindRenderbuffer(0x8D41, rb[1]);
        glRenderbufferStorage(0x8D41, 0x81A5 /*DEPTH16*/, W, H);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, 0x8D41, rb[1]);
        CHECK_EQ_INT(glCheckFramebufferStatus(GL_FRAMEBUFFER), 0x8CD5);
    }
    glViewport(0, 0, W, H);
    GLuint vao; glGenVertexArrays(1, &vao); glBindVertexArray(vao);
    GLuint prog = mkprog("#version 450 core\nuniform float z;\nvoid main() { vec2 p[4] = vec2[](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,1)); gl_Position = vec4(p[gl_VertexID], z, 1); }",
        "#version 450 core\nuniform vec4 c;\nout vec4 o;\nvoid main() { o = c; }");
    glUseProgram(prog);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(0x0201);
    glUniform1f(glGetUniformLocation(prog, "z"), 0.5f);
    glUniform4f(glGetUniformLocation(prog, "c"), 1.0f, 0.5f, 0.25f, 1.0f);
    glColorMask(0, 0, 0, 0);
    glDrawArrays(0x0005, 0, 4);
    glColorMask(1, 1, 1, 1);
    glUniform1f(glGetUniformLocation(prog, "z"), 0.25f);
    glDrawArrays(0x0005, 0, 4);
    dump_debug_log(use_fbo ? "rgb9 fbo" : "default");
    glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, out);
    dump_debug_log("after readpixels");
    glUniform1f(glGetUniformLocation(prog, "z"), 0.75f);
    glUniform4f(glGetUniformLocation(prog, "c"), 0, 1, 0, 1);
    glDrawArrays(0x0005, 0, 4);
    glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, out2);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}
TEST(rgb9e5_renderbuffer_scene) {
    unsigned char a[4], a2[4], b[4], b2[4];
    rgb9_scene(0, a, a2);
    rgb9_scene(1, b, b2);
    for (int i = 0; i < 4; i++) {
        if (abs(a[i] - b[i]) > 8) FAILF("channel %d after the first draws: default %d, rgb9e5 %d", i, a[i], b[i]);
        if (abs(a2[i] - b2[i]) > 8) FAILF("channel %d after the blocked draw: default %d, rgb9e5 %d", i, a2[i], b2[i]);
    }
}
