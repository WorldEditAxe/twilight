/* Framebuffer object tests: zero-count draw buffers, EXT binds, separate depth / stencil renderbuffers, per-buffer
 * color masks, integer clear colors, INTEL_blackhole_render and depth reads into a pixel pack buffer. */
#include "check.h"

#define GL_FRAMEBUFFER 0x8D40
#define GL_COLOR_ATTACHMENT0 0x8CE0
#define GL_DEPTH_ATTACHMENT 0x8D00
#define GL_STENCIL_ATTACHMENT 0x8D20
#define GL_FRAMEBUFFER_COMPLETE 0x8CD5
#define GL_DRAW_BUFFER0 0x8825
#define GL_NONE 0
#define GL_DEPTH_BUFFER_BIT 0x0100
#define GL_STENCIL_BUFFER_BIT 0x0400
#define GL_RGBA32I 0x8D82
#define GL_BLACKHOLE_RENDER_INTEL 0x83FC
#define GL_RENDERBUFFER_STENCIL_SIZE 0x8D55
void glGetRenderbufferParameteriv(GLenum, GLenum, GLint *);

GLboolean glIsEnabled(GLenum);
void glGenFramebuffers(GLsizei, GLuint *);
void glBindFramebuffer(GLenum, GLuint);
void glBindFramebufferEXT(GLenum, GLuint);
void glDeleteFramebuffers(GLsizei, const GLuint *);
GLboolean glIsFramebuffer(GLuint);
void glFramebufferTexture2D(GLenum, GLenum, GLenum, GLuint, GLint);
void glFramebufferTextureFaceARB(GLenum, GLenum, GLuint, GLint, GLenum);
void glFramebufferRenderbuffer(GLenum, GLenum, GLenum, GLuint);
void glGenRenderbuffers(GLsizei, GLuint *);
void glBindRenderbuffer(GLenum, GLuint);
void glBindRenderbufferEXT(GLenum, GLuint);
void glRenderbufferStorage(GLenum, GLenum, GLsizei, GLsizei);
GLenum glCheckFramebufferStatus(GLenum);
void glDrawBuffers(GLsizei, const GLenum *);
void glDrawBuffer(GLenum);
void glReadBuffer(GLenum);
void glClearDepth(GLdouble);
void glClearStencil(GLint);
void glColorMaski(GLuint, GLboolean, GLboolean, GLboolean, GLboolean);
void glGetBooleani_v(GLenum, GLuint, GLboolean *);
void glClearColorIiEXT(GLint, GLint, GLint, GLint);
void glClearColorIuiEXT(GLuint, GLuint, GLuint, GLuint);

typedef struct { uint8_t r, g, b, a; } px_t;

static GLuint make_tex(GLenum target, GLenum fmt, GLenum format, GLenum type, int w, int h) {
    GLuint t;
    glGenTextures(1, &t);
    glBindTexture(target, t);
    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    if (target == GL_TEXTURE_CUBE_MAP) {
        for (int f = 0; f < 6; f++) glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + f, 0, fmt, w, h, 0, format, type, NULL);
    } else {
        glTexImage2D(target, 0, fmt, w, h, 0, format, type, NULL);
    }
    return t;
}

static GLuint make_rb(GLenum fmt, int w, int h) {
    GLuint r;
    glGenRenderbuffers(1, &r);
    glBindRenderbuffer(GL_RENDERBUFFER, r);
    glRenderbufferStorage(GL_RENDERBUFFER, fmt, w, h);
    return r;
}

static GLuint make_fbo(void) {
    GLuint f;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    return f;
}

static px_t read_px(int x, int y) {
    px_t p = {0, 0, 0, 0};
    glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &p);
    return p;
}

static int px_is(px_t p, int r, int g, int b, int a) {
    return abs(p.r - r) <= 1 && abs(p.g - g) <= 1 && abs(p.b - b) <= 1 && abs(p.a - a) <= 1;
}

static void restore(void) {
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDisable(GL_BLACKHOLE_RENDER_INTEL);
    while (glGetError() != GL_NO_ERROR) {}
}

/* glDrawBuffers(0, NULL) turns every draw buffer off. */
TEST(draw_buffers_with_zero_count) {
    GLuint f = make_fbo();
    GLuint t = make_tex(GL_TEXTURE_2D, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, 8, 8);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, 0);
    REQUIRE(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    CHECK(px_is(read_px(3, 3), 0, 0, 0, 255));
    glDrawBuffers(0, NULL);
    CHECK_GL_OK();
    GLint b = -1;
    glGetIntegerv(GL_DRAW_BUFFER0, &b);
    CHECK_EQ_INT(b, GL_NONE);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    CHECK_GL_OK();
    CHECK(px_is(read_px(3, 3), 0, 0, 0, 255)); /* nothing was drawn */
    glDrawBuffer(GL_COLOR_ATTACHMENT0);
    glClear(GL_COLOR_BUFFER_BIT);
    CHECK(px_is(read_px(3, 3), 255, 0, 0, 255));
    glDeleteFramebuffers(1, &f);
    restore();
}

/* The EXT binds and glFramebufferTextureFaceARB. */
TEST(ext_binds_and_cube_face) {
    GLuint f, r;
    glGenFramebuffers(1, &f);
    glBindFramebufferEXT(GL_FRAMEBUFFER, f);
    CHECK(glIsFramebuffer(f));
    glGenRenderbuffers(1, &r);
    glBindRenderbufferEXT(GL_RENDERBUFFER, r);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, 4, 4);
    CHECK_GL_OK();
    GLuint cube = make_tex(GL_TEXTURE_CUBE_MAP, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, 8, 8);
    EXPECT_ERROR(GL_INVALID_ENUM, glFramebufferTextureFaceARB(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, cube, 0, GL_TEXTURE_2D));
    glFramebufferTextureFaceARB(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, cube, 0, GL_TEXTURE_CUBE_MAP_POSITIVE_X + 3);
    CHECK_GL_OK();
    CHECK(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    CHECK(px_is(read_px(2, 2), 0, 255, 0, 255));
    glDeleteFramebuffers(1, &f);
    restore();
}

/* A depth renderbuffer and a separate stencil renderbuffer: complete, cleared and read back. */
TEST(separate_depth_and_stencil_renderbuffers) {
    GLuint f = make_fbo();
    GLuint c = make_rb(GL_RGBA8, 8, 8), d = make_rb(GL_DEPTH_COMPONENT24, 8, 8), s = make_rb(GL_STENCIL_INDEX8, 8, 8);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, c);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, d);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, s);
    CHECK_GL_OK();
    REQUIRE(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glClearColor(0, 0, 1, 1);
    glClearDepth(0.5);
    glClearStencil(0x5A);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    CHECK_GL_OK();
    float depth[64];
    uint8_t stencil[64];
    memset(depth, 0, sizeof depth);
    memset(stencil, 0, sizeof stencil);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, 8, 8, GL_DEPTH_COMPONENT, GL_FLOAT, depth);
    glReadPixels(0, 0, 8, 8, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, stencil);
    CHECK_GL_OK();
    int bad_d = 0, bad_s = 0;
    for (int i = 0; i < 64; i++) {
        if (fabsf(depth[i] - 0.5f) > 1e-4f) bad_d++;
        if (stencil[i] != 0x5A) bad_s++;
    }
    CHECK_EQ_INT(bad_d, 0);
    CHECK_EQ_INT(bad_s, 0);
    CHECK(px_is(read_px(1, 1), 0, 0, 255, 255));
    /* The queries report the formats of the application. */
    GLint v = -1;
    glBindRenderbuffer(GL_RENDERBUFFER, d);
    glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_STENCIL_SIZE, &v);
    CHECK_EQ_INT(v, 0);
    glBindRenderbuffer(GL_RENDERBUFFER, s);
    glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_STENCIL_SIZE, &v);
    CHECK_EQ_INT(v, 8);
    glDeleteFramebuffers(1, &f);
    restore();
}

/* Color masks are per draw buffer. */
TEST(color_mask_indexed_clear) {
    GLuint f = make_fbo();
    GLuint t0 = make_tex(GL_TEXTURE_2D, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, 8, 8);
    GLuint t1 = make_tex(GL_TEXTURE_2D, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, 8, 8);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t0, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + 1, GL_TEXTURE_2D, t1, 0);
    GLenum bufs[2] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT0 + 1};
    glDrawBuffers(2, bufs);
    REQUIRE(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    glColorMaski(1, GL_TRUE, GL_FALSE, GL_FALSE, GL_TRUE);
    CHECK_GL_OK();
    GLboolean m[4] = {9, 9, 9, 9};
    glGetBooleani_v(GL_COLOR_WRITEMASK, 1, m);
    CHECK(m[0] == 1 && m[1] == 0 && m[2] == 0 && m[3] == 1);
    glGetBooleani_v(GL_COLOR_WRITEMASK, 0, m);
    CHECK(m[0] == 1 && m[1] == 1 && m[2] == 1 && m[3] == 1);
    EXPECT_ERROR(GL_INVALID_VALUE, glColorMaski(8, 1, 1, 1, 1));
    glClearColor(1, 1, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    CHECK(px_is(read_px(4, 4), 255, 255, 255, 255));
    glReadBuffer(GL_COLOR_ATTACHMENT0 + 1);
    CHECK(px_is(read_px(4, 4), 255, 0, 0, 255));
    glDeleteFramebuffers(1, &f);
    restore();
}

/* glClearColorIuiEXT / glClearColorIiEXT feed glClear of integer buffers. */
TEST(integer_clear_colors) {
    GLuint f = make_fbo();
    GLuint t = make_tex(GL_TEXTURE_2D, GL_RGBA32UI, GL_RGBA_INTEGER, GL_UNSIGNED_INT, 4, 4);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, 0);
    REQUIRE(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glClearColorIuiEXT(7u, 300000u, 5u, 0xFFFFFFFEu);
    glClear(GL_COLOR_BUFFER_BIT);
    CHECK_GL_OK();
    GLuint u[4] = {0, 0, 0, 0};
    glReadPixels(1, 1, 1, 1, GL_RGBA_INTEGER, GL_UNSIGNED_INT, u);
    CHECK(u[0] == 7u && u[1] == 300000u && u[2] == 5u && u[3] == 0xFFFFFFFEu);
    GLuint ti = make_tex(GL_TEXTURE_2D, GL_RGBA32I, GL_RGBA_INTEGER, GL_INT, 4, 4);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, ti, 0);
    glClearColorIiEXT(-3, 4, -500000, 6);
    glClear(GL_COLOR_BUFFER_BIT);
    GLint i4[4] = {0, 0, 0, 0};
    glReadPixels(2, 2, 1, 1, GL_RGBA_INTEGER, GL_INT, i4);
    CHECK(i4[0] == -3 && i4[1] == 4 && i4[2] == -500000 && i4[3] == 6);
    CHECK_GL_OK();
    glDeleteFramebuffers(1, &f);
    restore();
}

/* While GL_BLACKHOLE_RENDER_INTEL is enabled clears do nothing. */
TEST(blackhole_render_skips_clears) {
    GLuint f = make_fbo();
    GLuint t = make_tex(GL_TEXTURE_2D, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, 4, 4);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, 0);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_BLACKHOLE_RENDER_INTEL);
    CHECK_GL_OK();
    CHECK(glIsEnabled(GL_BLACKHOLE_RENDER_INTEL));
    glClearColor(1, 1, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    CHECK(px_is(read_px(1, 1), 0, 0, 0, 255));
    glDisable(GL_BLACKHOLE_RENDER_INTEL);
    glClear(GL_COLOR_BUFFER_BIT);
    CHECK(px_is(read_px(1, 1), 255, 255, 255, 255));
    glDeleteFramebuffers(1, &f);
    restore();
}

/* Depth reads of GL_FLOAT into a pixel pack buffer, then glGetBufferSubData. */
TEST(depth_read_into_pack_buffer) {
    GLuint f = make_fbo();
    GLuint d = make_rb(GL_DEPTH_COMPONENT32F, 8, 8);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, d);
    GLuint c = make_rb(GL_RGBA8, 8, 8);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, c);
    REQUIRE(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glClearDepth(0.25);
    glClear(GL_DEPTH_BUFFER_BIT);
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, b);
    glBufferData(GL_PIXEL_PACK_BUFFER, 8 * 8 * 4 + 16, NULL, GL_STREAM_READ);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glReadPixels(0, 0, 8, 8, GL_DEPTH_COMPONENT, GL_FLOAT, (void *)(uintptr_t)16);
    CHECK_GL_OK();
    float out[64];
    memset(out, 0, sizeof out);
    glGetBufferSubData(GL_PIXEL_PACK_BUFFER, 16, sizeof out, out);
    int bad = 0;
    for (int i = 0; i < 64; i++)
        if (fabsf(out[i] - 0.25f) > 1e-6f) bad++;
    CHECK_EQ_INT(bad, 0);
    /* A partial region of the same buffer. */
    glClearDepth(0.75);
    glClear(GL_DEPTH_BUFFER_BIT);
    glReadPixels(2, 2, 4, 4, GL_DEPTH_COMPONENT, GL_FLOAT, (void *)(uintptr_t)0);
    CHECK_GL_OK();
    float part[16];
    memset(part, 0, sizeof part);
    glGetBufferSubData(GL_PIXEL_PACK_BUFFER, 0, sizeof part, part);
    bad = 0;
    for (int i = 0; i < 16; i++)
        if (fabsf(part[i] - 0.75f) > 1e-6f) bad++;
    CHECK_EQ_INT(bad, 0);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    glDeleteBuffers(1, &b);
    glDeleteFramebuffers(1, &f);
    restore();
}
