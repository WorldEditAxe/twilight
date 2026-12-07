/* Emulated multisample images on the real GPU: renderbuffers of 8 / 16 samples and of formats WebGPU cannot
 * multisample (RGBA32F, integer), multisample textures, clears, resolves (float color averaged, integer / depth
 * read sample 0), multisample-to-multisample blits and the sample counts GL reports. */
#include "check.h"

#define GL_FRAMEBUFFER 0x8D40
#define GL_READ_FRAMEBUFFER 0x8CA8
#define GL_DRAW_FRAMEBUFFER 0x8CA9
#define GL_COLOR_ATTACHMENT0 0x8CE0
#define GL_DEPTH_ATTACHMENT 0x8D00
#define GL_STENCIL_ATTACHMENT 0x8D20
#define GL_FRAMEBUFFER_COMPLETE 0x8CD5
#define GL_DEPTH_BUFFER_BIT 0x0100
#define GL_STENCIL_BUFFER_BIT 0x0400
#define GL_RENDERBUFFER_SAMPLES 0x8CAB
#define GL_TEXTURE_2D_MULTISAMPLE 0x9100
#define GL_TEXTURE_SAMPLES 0x9106
#define GL_NONE 0
#define GL_COLOR 0x1800
#define GL_STENCIL_INDEX 0x1901
#define GL_RGBA8UI 0x8D7C
#define GL_DEPTH_STENCIL 0x84F9
#define GL_DEPTH24_STENCIL8 0x88F0
#define GL_UNSIGNED_INT_24_8 0x84FA
#define GL_STENCIL_INDEX8 0x8D48
#define GL_SCALED_RESOLVE_NICEST_EXT 0x90BB

void glGenFramebuffers(GLsizei, GLuint *);
void glBindFramebuffer(GLenum, GLuint);
void glDeleteFramebuffers(GLsizei, const GLuint *);
void glFramebufferTexture2D(GLenum, GLenum, GLenum, GLuint, GLint);
void glFramebufferRenderbuffer(GLenum, GLenum, GLenum, GLuint);
void glGenRenderbuffers(GLsizei, GLuint *);
void glDeleteRenderbuffers(GLsizei, const GLuint *);
void glBindRenderbuffer(GLenum, GLuint);
void glRenderbufferStorage(GLenum, GLenum, GLsizei, GLsizei);
void glRenderbufferStorageMultisample(GLenum, GLsizei, GLenum, GLsizei, GLsizei);
void glGetRenderbufferParameteriv(GLenum, GLenum, GLint *);
GLenum glCheckFramebufferStatus(GLenum);
void glBlitFramebuffer(GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLbitfield, GLenum);
void glClearBufferuiv(GLenum, GLint, const GLuint *);
void glClearBufferfv(GLenum, GLint, const GLfloat *);
void glClearDepth(GLdouble);
void glClearStencil(GLint);
void glReadBuffer(GLenum);
void glDrawBuffer(GLenum);
void glDrawBuffers(GLsizei, const GLenum *);
void glTexImage2DMultisample(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLboolean);
void glTexStorage2DMultisample(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLboolean);
void glGetTexLevelParameteriv(GLenum, GLint, GLenum, GLint *);
void glClearTexImage(GLuint, GLint, GLenum, GLenum, const void *);

#define W 8
#define H 8

static GLuint make_tex(GLenum fmt, GLenum format, GLenum type, int w, int h) {
    GLuint t;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, fmt, w, h, 0, format, type, NULL);
    return t;
}

static GLuint make_ms_rb(GLenum fmt, int samples, int w, int h) {
    GLuint r;
    glGenRenderbuffers(1, &r);
    glBindRenderbuffer(GL_RENDERBUFFER, r);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, fmt, w, h);
    return r;
}

static GLuint fbo_with_rb(GLenum target, GLenum attachment, GLuint rb) {
    GLuint f;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(target, f);
    glFramebufferRenderbuffer(target, attachment, GL_RENDERBUFFER, rb);
    return f;
}

static GLuint fbo_with_tex(GLenum target, GLenum texture_target, GLuint tex) {
    GLuint f;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(target, f);
    glFramebufferTexture2D(target, GL_COLOR_ATTACHMENT0, texture_target, tex, 0);
    return f;
}

static void restore(void) {
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindRenderbuffer(GL_RENDERBUFFER, 0);
    while (glGetError() != GL_NO_ERROR) {}
}

static GLint rb_samples(GLuint rb) {
    GLint n = -1;
    glBindRenderbuffer(GL_RENDERBUFFER, rb);
    glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_SAMPLES, &n);
    return n;
}

static int near_u8(const uint8_t *p, int r, int g, int b, int a) {
    return abs(p[0] - r) <= 1 && abs(p[1] - g) <= 1 && abs(p[2] - b) <= 1 && abs(p[3] - a) <= 1;
}

/* The sample counts GL reports are the rounded request, native or emulated. */
TEST(renderbuffer_samples_are_reported) {
    GLuint r8 = make_ms_rb(GL_RGBA8, 8, W, H);
    CHECK_GL_OK();
    CHECK_EQ_INT(rb_samples(r8), 8);
    GLuint r3 = make_ms_rb(GL_RGBA8, 3, W, H);
    CHECK_EQ_INT(rb_samples(r3), 4);
    GLuint r5 = make_ms_rb(GL_RGBA8, 5, W, H);
    CHECK_EQ_INT(rb_samples(r5), 8);
    GLuint r16 = make_ms_rb(GL_RGBA8, 16, W, H);
    CHECK_EQ_INT(rb_samples(r16), 16);
    GLuint f32 = make_ms_rb(GL_RGBA32F, 4, W, H);
    CHECK_GL_OK();
    CHECK_EQ_INT(rb_samples(f32), 4);
    GLuint ui = make_ms_rb(GL_RGBA32UI, 8, W, H);
    CHECK_GL_OK();
    CHECK_EQ_INT(rb_samples(ui), 8);
    GLuint d = make_ms_rb(GL_DEPTH_COMPONENT24, 8, W, H);
    CHECK_GL_OK();
    CHECK_EQ_INT(rb_samples(d), 8);
    GLuint one = make_ms_rb(GL_RGBA8, 0, W, H);
    CHECK_EQ_INT(rb_samples(one), 0);
    GLuint all[] = {r8, r3, r5, r16, f32, ui, d, one};
    glDeleteRenderbuffers(8, all);
    restore();
}

/* An 8-sample renderbuffer: clear, resolve by blit into a single-sample texture, read the value. */
TEST(renderbuffer_8x_clear_and_resolve) {
    GLuint rb = make_ms_rb(GL_RGBA8, 8, W, H);
    GLuint fs = fbo_with_rb(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, rb);
    GLuint t = make_tex(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, W, H);
    GLuint fd = fbo_with_tex(GL_DRAW_FRAMEBUFFER, GL_TEXTURE_2D, t);
    REQUIRE(glCheckFramebufferStatus(GL_READ_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    REQUIRE(glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glBindFramebuffer(GL_FRAMEBUFFER, fs);
    glClearColor(0.25f, 0.5f, 0.75f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    CHECK_GL_OK();
    /* The multisample read framebuffer cannot be read directly. */
    uint8_t px[4] = {0, 0, 0, 0};
    EXPECT_ERROR(GL_INVALID_OPERATION, glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px));
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fs);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fd);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    CHECK_GL_OK();
    glBindFramebuffer(GL_FRAMEBUFFER, fd);
    glReadPixels(3, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_GL_OK();
    CHECK(near_u8(px, 64, 128, 191, 255));
    /* A second clear and a partial resolve (the rest keeps the first value). */
    glBindFramebuffer(GL_FRAMEBUFFER, fs);
    glClearColor(1.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fs);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fd);
    glBlitFramebuffer(2, 2, 6, 6, 2, 2, 6, 6, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    CHECK_GL_OK();
    glBindFramebuffer(GL_FRAMEBUFFER, fd);
    glReadPixels(3, 3, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(near_u8(px, 255, 0, 0, 255));
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(near_u8(px, 64, 128, 191, 255));
    CHECK_GL_OK();
    glDeleteFramebuffers(1, &fs);
    glDeleteFramebuffers(1, &fd);
    glDeleteRenderbuffers(1, &rb);
    glDeleteTextures(1, &t);
    restore();
}

/* RGBA32F cannot be multisampled by WebGPU: a 4-sample renderbuffer is emulated; clear + resolve. */
TEST(renderbuffer_rgba32f_4x_clear_and_resolve) {
    GLuint rb = make_ms_rb(GL_RGBA32F, 4, W, H);
    CHECK_GL_OK();
    GLuint fs = fbo_with_rb(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, rb);
    GLuint t = make_tex(GL_RGBA32F, GL_RGBA, GL_FLOAT, W, H);
    GLuint fd = fbo_with_tex(GL_DRAW_FRAMEBUFFER, GL_TEXTURE_2D, t);
    REQUIRE(glCheckFramebufferStatus(GL_READ_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    REQUIRE(glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glBindFramebuffer(GL_FRAMEBUFFER, fs);
    const GLfloat v[4] = {0.5f, 0.25f, 3.0f, -2.0f};
    glClearBufferfv(GL_COLOR, 0, v);
    CHECK_GL_OK();
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fs);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fd);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    CHECK_GL_OK();
    glBindFramebuffer(GL_FRAMEBUFFER, fd);
    float px[4] = {0, 0, 0, 0};
    glReadPixels(5, 2, 1, 1, GL_RGBA, GL_FLOAT, px);
    CHECK_GL_OK();
    CHECK(px[0] == 0.5f && px[1] == 0.25f && px[2] == 3.0f && px[3] == -2.0f);
    glDeleteFramebuffers(1, &fs);
    glDeleteFramebuffers(1, &fd);
    glDeleteRenderbuffers(1, &rb);
    glDeleteTextures(1, &t);
    restore();
}

/* Integer multisample images resolve with GL_NEAREST: sample 0 is read. */
static void integer_resolve(GLenum fmt, int samples) {
    GLuint rb = make_ms_rb(fmt, samples, W, H);
    CHECK_GL_OK();
    GLuint fs = fbo_with_rb(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, rb);
    GLuint t = make_tex(fmt, GL_RGBA_INTEGER, GL_UNSIGNED_INT, W, H);
    GLuint fd = fbo_with_tex(GL_DRAW_FRAMEBUFFER, GL_TEXTURE_2D, t);
    REQUIRE(glCheckFramebufferStatus(GL_READ_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    REQUIRE(glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glBindFramebuffer(GL_FRAMEBUFFER, fs);
    const GLuint v[4] = {7u, 8u, 9u, 10u};
    glClearBufferuiv(GL_COLOR, 0, v);
    CHECK_GL_OK();
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fs);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fd);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    CHECK_GL_OK();
    glBindFramebuffer(GL_FRAMEBUFFER, fd);
    GLuint px[4] = {0, 0, 0, 0};
    glReadPixels(2, 6, 1, 1, GL_RGBA_INTEGER, GL_UNSIGNED_INT, px);
    CHECK_GL_OK();
    CHECK(px[0] == 7u && px[1] == 8u && px[2] == 9u && px[3] == 10u);
    glDeleteFramebuffers(1, &fs);
    glDeleteFramebuffers(1, &fd);
    glDeleteRenderbuffers(1, &rb);
    glDeleteTextures(1, &t);
    restore();
}

TEST(integer_ms_resolve_rgba32ui_4x) { integer_resolve(GL_RGBA32UI, 4); }
TEST(integer_ms_resolve_rgba8ui_4x) { integer_resolve(GL_RGBA8UI, 4); }
TEST(integer_ms_resolve_rgba32ui_8x) { integer_resolve(GL_RGBA32UI, 8); }

/* Depth: clear, multisample-to-multisample blit, then resolve into a single-sample depth buffer. */
static void depth_ms_chain(int samples) {
    GLuint a = make_ms_rb(GL_DEPTH_COMPONENT24, samples, W, H);
    GLuint b = make_ms_rb(GL_DEPTH_COMPONENT24, samples, W, H);
    GLuint c = make_ms_rb(GL_DEPTH_COMPONENT24, 0, W, H);
    CHECK_GL_OK();
    GLuint fa = fbo_with_rb(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, a);
    glReadBuffer(GL_NONE);
    glDrawBuffer(GL_NONE);
    REQUIRE(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glClearDepth(0.3);
    glClear(GL_DEPTH_BUFFER_BIT);
    GLuint fb = fbo_with_rb(GL_DRAW_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, b);
    glDrawBuffer(GL_NONE);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fa);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fb);
    /* Whole image, then a displaced region of equal size. */
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_DEPTH_BUFFER_BIT, GL_NEAREST);
    CHECK_GL_OK();
    glClearDepth(0.9);
    glBindFramebuffer(GL_FRAMEBUFFER, fa);
    glClear(GL_DEPTH_BUFFER_BIT);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fa);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fb);
    glBlitFramebuffer(0, 0, 4, 4, 4, 4, 8, 8, GL_DEPTH_BUFFER_BIT, GL_NEAREST);
    CHECK_GL_OK();
    GLuint fc = fbo_with_rb(GL_DRAW_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, c);
    glDrawBuffer(GL_NONE);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fb);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fc);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_DEPTH_BUFFER_BIT, GL_NEAREST);
    CHECK_GL_OK();
    glBindFramebuffer(GL_FRAMEBUFFER, fc);
    glReadBuffer(GL_NONE);
    float d[2] = {0, 0};
    glReadPixels(1, 1, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d[0]);
    glReadPixels(6, 6, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d[1]);
    CHECK_GL_OK();
    CHECK(fabsf(d[0] - 0.3f) < 1e-4f);
    CHECK(fabsf(d[1] - 0.9f) < 1e-4f);
    glDeleteFramebuffers(1, &fa);
    glDeleteFramebuffers(1, &fb);
    glDeleteFramebuffers(1, &fc);
    glDeleteRenderbuffers(1, &a);
    glDeleteRenderbuffers(1, &b);
    glDeleteRenderbuffers(1, &c);
    restore();
}

TEST(depth_ms_blit_native_4x) { depth_ms_chain(4); }
TEST(depth_ms_blit_emulated_8x) { depth_ms_chain(8); }

/* Stencil of a depth-stencil multisample renderbuffer resolves (sample 0) into a single-sample one. */
TEST(stencil_ms_resolve) {
    GLuint a = make_ms_rb(GL_DEPTH24_STENCIL8, 8, W, H);
    GLuint c = make_ms_rb(GL_DEPTH24_STENCIL8, 0, W, H);
    GLuint fa = fbo_with_rb(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, a);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, a);
    glReadBuffer(GL_NONE);
    glDrawBuffer(GL_NONE);
    REQUIRE(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glClearDepth(0.5);
    glClearStencil(0x5A);
    glClear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    GLuint fc = fbo_with_rb(GL_DRAW_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, c);
    glFramebufferRenderbuffer(GL_DRAW_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, c);
    glDrawBuffer(GL_NONE);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fa);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT, GL_NEAREST);
    CHECK_GL_OK();
    glBindFramebuffer(GL_FRAMEBUFFER, fc);
    glReadBuffer(GL_NONE);
    float d = 0;
    uint8_t s = 0;
    glReadPixels(2, 3, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d);
    glReadPixels(2, 3, 1, 1, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, &s);
    CHECK_GL_OK();
    CHECK(fabsf(d - 0.5f) < 1e-4f);
    CHECK_EQ_INT(s, 0x5A);
    glDeleteFramebuffers(1, &fa);
    glDeleteFramebuffers(1, &fc);
    glDeleteRenderbuffers(1, &a);
    glDeleteRenderbuffers(1, &c);
    restore();
}

/* A single-sample texture blitted into a multisample renderbuffer is replicated, then resolved back. */
TEST(single_sample_replicated_into_multisample) {
    GLuint src = make_tex(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, W, H);
    GLuint fs = fbo_with_tex(GL_READ_FRAMEBUFFER, GL_TEXTURE_2D, src);
    glBindFramebuffer(GL_FRAMEBUFFER, fs);
    glClearColor(0.0f, 1.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    GLuint rb = make_ms_rb(GL_RGBA8, 8, W, H);
    GLuint fm = fbo_with_rb(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, rb);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fs);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fm);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    CHECK_GL_OK();
    GLuint t = make_tex(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, W, H);
    GLuint fd = fbo_with_tex(GL_DRAW_FRAMEBUFFER, GL_TEXTURE_2D, t);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fm);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_FRAMEBUFFER, fd);
    uint8_t px[4] = {0, 0, 0, 0};
    glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_GL_OK();
    CHECK(near_u8(px, 0, 255, 0, 255));
    glDeleteFramebuffers(1, &fs);
    glDeleteFramebuffers(1, &fm);
    glDeleteFramebuffers(1, &fd);
    glDeleteRenderbuffers(1, &rb);
    glDeleteTextures(1, &src);
    glDeleteTextures(1, &t);
    restore();
}

/* A multisample texture (8 samples): storage, TEXTURE_SAMPLES, attached, cleared, resolved. */
TEST(multisample_texture_8x_clear_and_resolve) {
    GLuint ms;
    glGenTextures(1, &ms);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, ms);
    glTexImage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 8, GL_RGBA8, W, H, GL_TRUE);
    CHECK_GL_OK();
    GLint n = -1;
    glGetTexLevelParameteriv(GL_TEXTURE_2D_MULTISAMPLE, 0, GL_TEXTURE_SAMPLES, &n);
    CHECK_EQ_INT(n, 8);
    GLuint fs = fbo_with_tex(GL_READ_FRAMEBUFFER, GL_TEXTURE_2D_MULTISAMPLE, ms);
    REQUIRE(glCheckFramebufferStatus(GL_READ_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glBindFramebuffer(GL_FRAMEBUFFER, fs);
    glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    GLuint t = make_tex(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, W, H);
    GLuint fd = fbo_with_tex(GL_DRAW_FRAMEBUFFER, GL_TEXTURE_2D, t);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fs);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    CHECK_GL_OK();
    glBindFramebuffer(GL_FRAMEBUFFER, fd);
    uint8_t px[4] = {0, 0, 0, 0};
    glReadPixels(1, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(near_u8(px, 0, 0, 255, 255));
    /* glClearTexImage writes every sample. */
    const uint8_t texel[4] = {200, 100, 50, 255};
    glClearTexImage(ms, 0, GL_RGBA, GL_UNSIGNED_BYTE, texel);
    CHECK_GL_OK();
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fs);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fd);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_FRAMEBUFFER, fd);
    glReadPixels(6, 6, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_GL_OK();
    CHECK(near_u8(px, 200, 100, 50, 255));
    glDeleteFramebuffers(1, &fs);
    glDeleteFramebuffers(1, &fd);
    glDeleteTextures(1, &ms);
    glDeleteTextures(1, &t);
    restore();
}

/* glTexStorage2DMultisample of a format WebGPU cannot multisample (RGBA32F, 4 samples). */
TEST(multisample_texture_storage_rgba32f) {
    GLuint ms;
    glGenTextures(1, &ms);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, ms);
    glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA32F, W, H, GL_TRUE);
    CHECK_GL_OK();
    GLint n = -1;
    glGetTexLevelParameteriv(GL_TEXTURE_2D_MULTISAMPLE, 0, GL_TEXTURE_SAMPLES, &n);
    CHECK_EQ_INT(n, 4);
    GLuint fs = fbo_with_tex(GL_READ_FRAMEBUFFER, GL_TEXTURE_2D_MULTISAMPLE, ms);
    REQUIRE(glCheckFramebufferStatus(GL_READ_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glBindFramebuffer(GL_FRAMEBUFFER, fs);
    const GLfloat v[4] = {1.5f, 2.5f, 3.5f, 4.5f};
    glClearBufferfv(GL_COLOR, 0, v);
    GLuint t = make_tex(GL_RGBA32F, GL_RGBA, GL_FLOAT, W, H);
    GLuint fd = fbo_with_tex(GL_DRAW_FRAMEBUFFER, GL_TEXTURE_2D, t);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fs);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    CHECK_GL_OK();
    glBindFramebuffer(GL_FRAMEBUFFER, fd);
    float px[4] = {0, 0, 0, 0};
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_FLOAT, px);
    CHECK(px[0] == 1.5f && px[1] == 2.5f && px[2] == 3.5f && px[3] == 4.5f);
    glDeleteFramebuffers(1, &fs);
    glDeleteFramebuffers(1, &fd);
    glDeleteTextures(1, &ms);
    glDeleteTextures(1, &t);
    restore();
}

/* A partial blit between natively multisampled images shades each destination sample from the same source sample. */
TEST(native_ms_to_ms_partial_blit) {
    GLuint a = make_ms_rb(GL_RGBA8, 4, W, H), b = make_ms_rb(GL_RGBA8, 4, W, H);
    GLuint fa = fbo_with_rb(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, a);
    glClearColor(1.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    GLuint fb = fbo_with_rb(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, b);
    glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fa);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fb);
    glBlitFramebuffer(0, 0, 4, 4, 4, 4, 8, 8, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    CHECK_GL_OK();
    GLuint t = make_tex(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, W, H);
    GLuint fd = fbo_with_tex(GL_DRAW_FRAMEBUFFER, GL_TEXTURE_2D, t);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fb);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_FRAMEBUFFER, fd);
    uint8_t px[4];
    glReadPixels(6, 6, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(near_u8(px, 255, 0, 0, 255));
    glReadPixels(1, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(near_u8(px, 0, 0, 255, 255));
    CHECK_GL_OK();
    glDeleteFramebuffers(1, &fa);
    glDeleteFramebuffers(1, &fb);
    glDeleteFramebuffers(1, &fd);
    glDeleteRenderbuffers(1, &a);
    glDeleteRenderbuffers(1, &b);
    glDeleteTextures(1, &t);
    restore();
}

/* GL_SCALED_RESOLVE_NICEST_EXT: resolve and scale in one pass (uniform color stays uniform). */
TEST(scaled_resolve) {
    GLuint rb = make_ms_rb(GL_RGBA8, 4, W, H);
    GLuint fs = fbo_with_rb(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, rb);
    glBindFramebuffer(GL_FRAMEBUFFER, fs);
    glClearColor(0.0f, 1.0f, 1.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    GLuint t = make_tex(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, 2 * W, 2 * H);
    GLuint fd = fbo_with_tex(GL_DRAW_FRAMEBUFFER, GL_TEXTURE_2D, t);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fs);
    glBlitFramebuffer(0, 0, W, H, 0, 0, 2 * W, 2 * H, GL_COLOR_BUFFER_BIT, GL_SCALED_RESOLVE_NICEST_EXT);
    CHECK_GL_OK();
    glBindFramebuffer(GL_FRAMEBUFFER, fd);
    uint8_t px[4];
    glReadPixels(9, 3, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(near_u8(px, 0, 255, 255, 255));
    glDeleteFramebuffers(1, &fs);
    glDeleteFramebuffers(1, &fd);
    glDeleteRenderbuffers(1, &rb);
    glDeleteTextures(1, &t);
    restore();
}

/* A native 4-sample RGBA8 attachment next to an emulated RGBA32F one: both clear and resolve. */
TEST(mixed_native_and_emulated_attachments) {
    GLuint a = make_ms_rb(GL_RGBA8, 4, W, H), b = make_ms_rb(GL_RGBA32F, 4, W, H);
    GLuint f = fbo_with_rb(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, a);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + 1, GL_RENDERBUFFER, b);
    const GLenum bufs[2] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT0 + 1};
    glDrawBuffers(2, bufs);
    REQUIRE(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glClearColor(0.5f, 0.25f, 1.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    CHECK_GL_OK();
    GLuint t0 = make_tex(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, W, H);
    GLuint t1 = make_tex(GL_RGBA32F, GL_RGBA, GL_FLOAT, W, H);
    GLuint fd0 = fbo_with_tex(GL_DRAW_FRAMEBUFFER, GL_TEXTURE_2D, t0);
    GLuint fd1 = fbo_with_tex(GL_DRAW_FRAMEBUFFER, GL_TEXTURE_2D, t1);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, f);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fd0);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, f);
    glReadBuffer(GL_COLOR_ATTACHMENT0 + 1);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fd1);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    CHECK_GL_OK();
    uint8_t px[4];
    float fx[4];
    glBindFramebuffer(GL_FRAMEBUFFER, fd0);
    glReadPixels(3, 3, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(near_u8(px, 128, 64, 255, 255));
    glBindFramebuffer(GL_FRAMEBUFFER, fd1);
    glReadPixels(3, 3, 1, 1, GL_RGBA, GL_FLOAT, fx);
    CHECK(fx[0] == 0.5f && fx[1] == 0.25f && fx[2] == 1.0f && fx[3] == 1.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glDeleteFramebuffers(1, &f);
    glDeleteFramebuffers(1, &fd0);
    glDeleteFramebuffers(1, &fd1);
    glDeleteRenderbuffers(1, &a);
    glDeleteRenderbuffers(1, &b);
    glDeleteTextures(1, &t0);
    glDeleteTextures(1, &t1);
    restore();
}

void glCopyImageSubData(GLuint, GLenum, GLint, GLint, GLint, GLint, GLuint, GLenum, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei);

/* glCopyImageSubData between 8-sample renderbuffers copies every sample (a region, then resolved to check). */
TEST(copy_image_between_multisample_renderbuffers) {
    GLuint a = make_ms_rb(GL_RGBA8, 8, W, H), b = make_ms_rb(GL_RGBA8, 8, W, H);
    GLuint fa = fbo_with_rb(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, a);
    glClearColor(1.0f, 1.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    GLuint fb = fbo_with_rb(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, b);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glCopyImageSubData(a, GL_RENDERBUFFER, 0, 0, 0, 0, b, GL_RENDERBUFFER, 0, 4, 4, 0, 4, 4, 1);
    CHECK_GL_OK();
    GLuint t = make_tex(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, W, H);
    GLuint fd = fbo_with_tex(GL_DRAW_FRAMEBUFFER, GL_TEXTURE_2D, t);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fb);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_FRAMEBUFFER, fd);
    uint8_t px[4];
    glReadPixels(5, 5, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(near_u8(px, 255, 255, 0, 255));
    glReadPixels(1, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(near_u8(px, 0, 0, 0, 255));
    CHECK_GL_OK();
    glDeleteFramebuffers(1, &fa);
    glDeleteFramebuffers(1, &fb);
    glDeleteFramebuffers(1, &fd);
    glDeleteRenderbuffers(1, &a);
    glDeleteRenderbuffers(1, &b);
    glDeleteTextures(1, &t);
    restore();
}

/* GL_R16 (an r16float fallback without the norm16 feature): a multisample renderbuffer of every sample count 0..8,
 * cleared and blitted to a single-sample one, reads back the clear value (KHR-GL46 direct_state_access
 * renderbuffers_storage_multisample). */
#define GL_R16_ 0x822A
TEST(r16_renderbuffer_storage_multisample_clear_and_blit) {
    for (int n = 0; n <= 8; n++) {
        GLuint a = make_ms_rb(GL_R16_, n, 1, 1);
        GLuint b = make_ms_rb(GL_R16_, 0, 1, 1);
        GLuint fa = fbo_with_rb(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, a);
        GLuint fb = fbo_with_rb(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, b);
        REQUIRE(glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
        glBindFramebuffer(GL_FRAMEBUFFER, fa);
        glClearColor(0.25f, 0.5f, 0.75f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, fa);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fb);
        glBlitFramebuffer(0, 0, 1, 1, 0, 0, 1, 1, GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT, GL_NEAREST);
        glBindFramebuffer(GL_FRAMEBUFFER, fb);
        float px[4] = {-1, -1, -1, -1};
        glReadPixels(0, 0, 1, 1, GL_RGBA, GL_FLOAT, px);
        CHECK_GL_OK();
        if (fabsf(px[0] - 0.25f) > 0.0625f) printf("  samples %d: red %f\n", n, px[0]);
        CHECK(fabsf(px[0] - 0.25f) <= 0.0625f);
        glDeleteFramebuffers(1, &fa);
        glDeleteFramebuffers(1, &fb);
        glDeleteRenderbuffers(1, &a);
        glDeleteRenderbuffers(1, &b);
        restore();
    }
}

/* A multisample array of more layers x samples slots than the array layer limit (KHR-GL46 direct_state_access
 * framebuffers_texture_layer_attachment): native 4x storage, one GPU texture per layer. Layers attach, clear and
 * resolve, and a shader-free blit out of one layer reads the clear value. */
#define GL_TEXTURE_2D_MULTISAMPLE_ARRAY_ 0x9102
#define GL_MAX_ARRAY_TEXTURE_LAYERS_ 0x88FF
void glTexStorage3DMultisample(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLsizei, GLboolean);
void glFramebufferTextureLayer(GLenum, GLenum, GLuint, GLint, GLint);
TEST(multisample_array_beyond_the_layer_limit_uses_per_layer_storage) {
    GLint max_layers = 0;
    glGetIntegerv(GL_MAX_ARRAY_TEXTURE_LAYERS_, &max_layers);
    GLuint ms;
    glGenTextures(1, &ms);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE_ARRAY_, ms);
    glTexStorage3DMultisample(GL_TEXTURE_2D_MULTISAMPLE_ARRAY_, 1, GL_RGBA8, 2, 2, max_layers, GL_FALSE);
    CHECK_GL_OK();
    GLuint f;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    int layers[3] = {0, 5, max_layers - 1};
    for (int i = 0; i < 3; i++) {
        glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, ms, 0, layers[i]);
        CHECK_GL_OK();
        REQUIRE(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
        glClearColor(0.25f * (i + 1), 0.5f, 0.75f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        CHECK_GL_OK();
    }
    /* Layer 5 holds the second clear color after a resolve into a plain texture. */
    GLuint t = make_tex(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, 2, 2);
    GLuint fd = fbo_with_tex(GL_DRAW_FRAMEBUFFER, GL_TEXTURE_2D, t);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, f);
    glFramebufferTextureLayer(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, ms, 0, 5);
    glBlitFramebuffer(0, 0, 2, 2, 0, 0, 2, 2, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    CHECK_GL_OK();
    glBindFramebuffer(GL_FRAMEBUFFER, fd);
    uint8_t px[4] = {0, 0, 0, 0};
    glReadPixels(1, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(near_u8(px, 128, 128, 191, 255));
    glDeleteFramebuffers(1, &f);
    glDeleteFramebuffers(1, &fd);
    glDeleteTextures(1, &ms);
    glDeleteTextures(1, &t);
    restore();
}
