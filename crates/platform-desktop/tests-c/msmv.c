/* OVR_multiview (attachments, queries, completeness, per-view clears), AMD_framebuffer_multisample_advanced,
 * glClearTexImage of multisample depth / stencil textures, copies from and clears of wrapped multisample arrays
 * (more sample slots than array layers) and views of multisample textures, on the real GPU. */
#include "check.h"

#define GL_FRAMEBUFFER 0x8D40
#define GL_READ_FRAMEBUFFER 0x8CA8
#define GL_DRAW_FRAMEBUFFER 0x8CA9
#define GL_COLOR_ATTACHMENT0 0x8CE0
#define GL_COLOR_ATTACHMENT1 0x8CE1
#define GL_COLOR 0x1800
#define GL_DEPTH_ATTACHMENT 0x8D00
#define GL_STENCIL_ATTACHMENT 0x8D20
#define GL_DEPTH_STENCIL_ATTACHMENT 0x821A
#define GL_FRAMEBUFFER_COMPLETE 0x8CD5
#define GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT 0x8CD6
#define GL_FRAMEBUFFER_UNSUPPORTED 0x8CDD
#define GL_DEPTH_BUFFER_BIT 0x0100
#define GL_STENCIL_BUFFER_BIT 0x0400
#define GL_RENDERBUFFER_SAMPLES 0x8CAB
#define GL_TEXTURE_2D_MULTISAMPLE 0x9100
#define GL_TEXTURE_2D_MULTISAMPLE_ARRAY 0x9102
#define GL_MAX_ARRAY_TEXTURE_LAYERS 0x88FF
#define GL_NONE 0
#define GL_RGBA8UI 0x8D7C
#define GL_RGBA_INTEGER 0x8D99
#define GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_NUM_VIEWS_OVR 0x9630
#define GL_MAX_VIEWS_OVR 0x9631
#define GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_BASE_VIEW_INDEX_OVR 0x9632
#define GL_FRAMEBUFFER_INCOMPLETE_VIEW_TARGETS_OVR 0x9633
#define GL_RENDERBUFFER_STORAGE_SAMPLES_AMD 0x91B2
#define GL_MAX_COLOR_FRAMEBUFFER_SAMPLES_AMD 0x91B3
#define GL_NUM_SUPPORTED_MULTISAMPLE_MODES_AMD 0x91B6
#define GL_SUPPORTED_MULTISAMPLE_MODES_AMD 0x91B7

void glGenFramebuffers(GLsizei, GLuint *);
void glBindFramebuffer(GLenum, GLuint);
void glDeleteFramebuffers(GLsizei, const GLuint *);
void glFramebufferTexture2D(GLenum, GLenum, GLenum, GLuint, GLint);
void glFramebufferTextureLayer(GLenum, GLenum, GLuint, GLint, GLint);
void glFramebufferTextureMultiviewOVR(GLenum, GLenum, GLuint, GLint, GLint, GLsizei);
void glNamedFramebufferTextureMultiviewOVR(GLuint, GLenum, GLuint, GLint, GLint, GLsizei);
void glGetFramebufferAttachmentParameteriv(GLenum, GLenum, GLenum, GLint *);
void glGenRenderbuffers(GLsizei, GLuint *);
void glDeleteRenderbuffers(GLsizei, const GLuint *);
void glBindRenderbuffer(GLenum, GLuint);
void glRenderbufferStorageMultisampleAdvancedAMD(GLenum, GLsizei, GLsizei, GLenum, GLsizei, GLsizei);
void glNamedRenderbufferStorageMultisampleAdvancedAMD(GLuint, GLsizei, GLsizei, GLenum, GLsizei, GLsizei);
void glGetRenderbufferParameteriv(GLenum, GLenum, GLint *);
GLenum glCheckFramebufferStatus(GLenum);
void glBlitFramebuffer(GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLbitfield, GLenum);
void glReadBuffer(GLenum);
void glClearBufferfv(GLenum, GLint, const GLfloat *);
void glDrawBuffer(GLenum);
void glTexStorage3D(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLsizei);
void glTexStorage2DMultisample(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLboolean);
void glTexStorage3DMultisample(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLsizei, GLboolean);
void glClearTexImage(GLuint, GLint, GLenum, GLenum, const void *);
void glClearTexSubImage(GLuint, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLenum, GLenum, const void *);
void glTextureView(GLuint, GLenum, GLuint, GLenum, GLuint, GLuint, GLuint, GLuint);

#define W 8
#define H 8

static void restore(void) {
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindRenderbuffer(GL_RENDERBUFFER, 0);
    while (glGetError() != GL_NO_ERROR) {}
}

static int near_u8(const uint8_t *p, int r, int g, int b, int a) {
    return abs(p[0] - r) <= 1 && abs(p[1] - g) <= 1 && abs(p[2] - b) <= 1 && abs(p[3] - a) <= 1;
}

static GLuint make_tex(GLenum fmt, int w, int h) {
    GLuint t;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexStorage2D(GL_TEXTURE_2D, 1, fmt, w, h);
    return t;
}

static GLuint fbo_tex(GLenum target, GLenum attachment, GLuint tex) {
    GLuint f;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(target, f);
    glFramebufferTexture2D(target, attachment, GL_TEXTURE_2D, tex, 0);
    return f;
}

static GLint attach_param(GLenum attachment, GLenum pname) {
    GLint v = -1;
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, attachment, pname, &v);
    return v;
}

static GLuint array_tex(GLenum fmt, int w, int h, int layers) {
    GLuint t;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D_ARRAY, t);
    glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, fmt, w, h, layers);
    return t;
}

TEST(multiview_attachments_queries_and_completeness) {
    GLint maxv = 0;
    glGetIntegerv(GL_MAX_VIEWS_OVR, &maxv);
    CHECK_EQ_INT(maxv, 6);
    GLuint t = array_tex(GL_RGBA8, 4, 4, 4);
    GLuint f;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTextureMultiviewOVR(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t, 0, 1, 2);
    CHECK_GL_OK();
    CHECK_EQ_INT(attach_param(GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_NUM_VIEWS_OVR), 2);
    CHECK_EQ_INT(attach_param(GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_BASE_VIEW_INDEX_OVR), 1);
    CHECK_EQ_INT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
    /* A plain layer attachment reports no views; mixing view counts is incomplete. */
    GLuint t2 = array_tex(GL_RGBA8, 4, 4, 4);
    glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, t2, 0, 0);
    CHECK_EQ_INT(attach_param(GL_COLOR_ATTACHMENT1, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_NUM_VIEWS_OVR), 0);
    CHECK_EQ_INT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_INCOMPLETE_VIEW_TARGETS_OVR);
    glNamedFramebufferTextureMultiviewOVR(f, GL_COLOR_ATTACHMENT1, t2, 0, 2, 2);
    CHECK_GL_OK();
    CHECK_EQ_INT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
    /* The views must exist in the texture. */
    glFramebufferTextureMultiviewOVR(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, t2, 0, 3, 2);
    CHECK_GL_OK();
    CHECK_EQ_INT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT);
    /* Errors. */
    EXPECT_ERROR(GL_INVALID_VALUE, glFramebufferTextureMultiviewOVR(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t, 0, 0, 0));
    EXPECT_ERROR(GL_INVALID_VALUE, glFramebufferTextureMultiviewOVR(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t, 0, 0, 7));
    GLuint plain = make_tex(GL_RGBA8, 4, 4);
    EXPECT_ERROR(GL_INVALID_OPERATION, glFramebufferTextureMultiviewOVR(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, plain, 0, 0, 2));
    glDeleteFramebuffers(1, &f);
    glDeleteTextures(1, &t);
    glDeleteTextures(1, &t2);
    glDeleteTextures(1, &plain);
    restore();
}

TEST(clearing_a_multiview_framebuffer_clears_every_view) {
    GLuint t = array_tex(GL_RGBA8, 4, 4, 4);
    const uint8_t blue[4] = {0, 0, 255, 255};
    glClearTexImage(t, 0, GL_RGBA, GL_UNSIGNED_BYTE, blue);
    GLuint f;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTextureMultiviewOVR(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t, 0, 1, 2);
    REQUIRE(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glClearColor(1.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    CHECK_GL_OK();
    uint8_t px[4 * 4 * 4 * 4];
    glBindTexture(GL_TEXTURE_2D_ARRAY, t);
    glGetTexImage(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_GL_OK();
    const int expect[4][3] = {{0, 0, 255}, {255, 0, 0}, {255, 0, 0}, {0, 0, 255}};
    for (int l = 0; l < 4; l++) {
        const uint8_t *p = px + l * 4 * 4 * 4 + 5 * 4;
        if (!near_u8(p, expect[l][0], expect[l][1], expect[l][2], 255)) FAILF("layer %d: %d %d %d %d", l, p[0], p[1], p[2], p[3]);
    }
    /* glClearBuffer on the same framebuffer: every view again. */
    const GLfloat green[4] = {0, 1, 0, 1};
    glClearBufferfv(GL_COLOR, 0, green);
    glGetTexImage(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(near_u8(px + 1 * 64 + 20, 0, 255, 0, 255));
    CHECK(near_u8(px + 2 * 64 + 20, 0, 255, 0, 255));
    CHECK(near_u8(px + 0 * 64 + 20, 0, 0, 255, 255));
    glDeleteFramebuffers(1, &f);
    glDeleteTextures(1, &t);
    restore();
}

TEST(advanced_multisample_renderbuffers_report_storage_samples) {
    GLuint r;
    glGenRenderbuffers(1, &r);
    glBindRenderbuffer(GL_RENDERBUFFER, r);
    glRenderbufferStorageMultisampleAdvancedAMD(GL_RENDERBUFFER, 8, 4, GL_RGBA8, W, H);
    CHECK_GL_OK();
    GLint s = -1, ss = -1;
    glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_SAMPLES, &s);
    glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_STORAGE_SAMPLES_AMD, &ss);
    CHECK_EQ_INT(s, 8);
    CHECK_EQ_INT(ss, 4);
    glNamedRenderbufferStorageMultisampleAdvancedAMD(r, 4, 4, GL_RGBA8, W, H);
    glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_STORAGE_SAMPLES_AMD, &ss);
    CHECK_EQ_INT(ss, 4);
    EXPECT_ERROR(GL_INVALID_OPERATION, glRenderbufferStorageMultisampleAdvancedAMD(GL_RENDERBUFFER, 4, 8, GL_RGBA8, W, H));
    EXPECT_ERROR(GL_INVALID_OPERATION, glRenderbufferStorageMultisampleAdvancedAMD(GL_RENDERBUFFER, 8, 4, GL_DEPTH24_STENCIL8, W, H));
    EXPECT_ERROR(GL_INVALID_ENUM, glRenderbufferStorageMultisampleAdvancedAMD(GL_TEXTURE_2D, 4, 4, GL_RGBA8, W, H));
    GLint lim = 0, n = 0, modes[48];
    glGetIntegerv(GL_MAX_COLOR_FRAMEBUFFER_SAMPLES_AMD, &lim);
    CHECK(lim >= 8);
    glGetIntegerv(GL_NUM_SUPPORTED_MULTISAMPLE_MODES_AMD, &n);
    CHECK(n >= 1 && n <= 16);
    memset(modes, 0, sizeof modes);
    glGetIntegerv(GL_SUPPORTED_MULTISAMPLE_MODES_AMD, modes);
    CHECK(modes[0] > 0 && modes[1] > 0 && modes[2] > 0);
    CHECK_GL_OK();
    glDeleteRenderbuffers(1, &r);
    restore();
}

/* A multisample depth texture cleared with glClearTexImage / glClearTexSubImage, resolved by a depth blit. */
static void resolve_depth_and_check(GLuint ms, GLenum fmt, GLenum attachment, GLenum aspect_bit, float want_a, float want_b) {
    GLuint single = make_tex(fmt, W, H);
    GLuint fr, fd;
    glGenFramebuffers(1, &fr);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fr);
    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, attachment, GL_TEXTURE_2D_MULTISAMPLE, ms, 0);
    glReadBuffer(GL_NONE);
    CHECK_EQ_INT(glCheckFramebufferStatus(GL_READ_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
    glGenFramebuffers(1, &fd);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fd);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, attachment, GL_TEXTURE_2D, single, 0);
    glDrawBuffer(GL_NONE);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, aspect_bit, GL_NEAREST);
    CHECK_GL_OK();
    glBindFramebuffer(GL_FRAMEBUFFER, fd);
    glReadBuffer(GL_NONE);
    float d[2] = {-1, -1};
    glReadPixels(1, 1, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d[0]);
    glReadPixels(6, 6, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d[1]);
    if (fabsf(d[0] - want_a) > 1e-4f || fabsf(d[1] - want_b) > 1e-4f) FAILF("depth %f %f, expected %f %f", d[0], d[1], want_a, want_b);
    if (aspect_bit & GL_STENCIL_BUFFER_BIT) {
        uint8_t s[2] = {0, 0};
        glReadPixels(1, 1, 1, 1, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, &s[0]);
        glReadPixels(6, 6, 1, 1, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, &s[1]);
        if (s[0] != 5 || s[1] != 9) FAILF("stencil %d %d, expected 5 9", s[0], s[1]);
    }
    CHECK_GL_OK();
    glDeleteFramebuffers(1, &fr);
    glDeleteFramebuffers(1, &fd);
    glDeleteTextures(1, &single);
}

TEST(clear_tex_image_of_multisample_depth) {
    GLuint ms;
    glGenTextures(1, &ms);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, ms);
    glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_DEPTH_COMPONENT32F, W, H, GL_TRUE);
    const float a = 0.25f, b = 0.75f;
    glClearTexImage(ms, 0, GL_DEPTH_COMPONENT, GL_FLOAT, &a);
    CHECK_GL_OK();
    glClearTexSubImage(ms, 0, 4, 4, 0, 4, 4, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &b);
    CHECK_GL_OK();
    resolve_depth_and_check(ms, GL_DEPTH_COMPONENT32F, GL_DEPTH_ATTACHMENT, GL_DEPTH_BUFFER_BIT, 0.25f, 0.75f);
    glDeleteTextures(1, &ms);
    restore();
}

TEST(clear_tex_image_of_multisample_depth_stencil) {
    GLuint ms;
    glGenTextures(1, &ms);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, ms);
    glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 8, GL_DEPTH24_STENCIL8, W, H, GL_TRUE);
    /* depth 0x400000 / 0xFFFFFF = 0.25, stencil 5; then a region of depth 0xC00000 (0.75), stencil 9. */
    const uint32_t a = (0x400000u << 8) | 5, b = (0xC00000u << 8) | 9;
    glClearTexImage(ms, 0, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, &a);
    CHECK_GL_OK();
    glClearTexSubImage(ms, 0, 4, 4, 0, 4, 4, 1, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, &b);
    CHECK_GL_OK();
    resolve_depth_and_check(ms, GL_DEPTH24_STENCIL8, GL_DEPTH_STENCIL_ATTACHMENT, GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT, 0.25f, 0.75f);
    glDeleteTextures(1, &ms);
    restore();
}

/* A multisample array of more sample slots than array layers is wrapped (slots side by side in x): it can be
 * cleared and copied from, but is no framebuffer attachment (as in the TS engine). */
TEST(wrapped_multisample_array_clear_and_copy) {
    GLint limit = 0;
    glGetIntegerv(GL_MAX_ARRAY_TEXTURE_LAYERS, &limit);
    REQUIRE(limit >= 256);
    const int layers = limit / 4 + 8; /* x 4 samples: 32 slots more than the array layers */
    GLuint wr;
    glGenTextures(1, &wr);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE_ARRAY, wr);
    glTexStorage3DMultisample(GL_TEXTURE_2D_MULTISAMPLE_ARRAY, 4, GL_RGBA8, W, H, layers, GL_TRUE);
    CHECK_GL_OK();
    const uint8_t c1[4] = {0, 200, 100, 255};
    glClearTexSubImage(wr, 0, 0, 0, layers - 1, W, H, 1, GL_RGBA, GL_UNSIGNED_BYTE, c1);
    CHECK_GL_OK();
    /* Not renderable. */
    GLuint f;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, wr, 0, layers - 1);
    CHECK_EQ_INT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_UNSUPPORTED);
    while (glGetError() != GL_NO_ERROR) {}
    /* Copy the last layer into an ordinary 4-sample array and resolve it. */
    GLuint dst;
    glGenTextures(1, &dst);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE_ARRAY, dst);
    glTexStorage3DMultisample(GL_TEXTURE_2D_MULTISAMPLE_ARRAY, 4, GL_RGBA8, W, H, 2, GL_TRUE);
    const uint8_t c0[4] = {255, 0, 0, 255};
    glClearTexImage(dst, 0, GL_RGBA, GL_UNSIGNED_BYTE, c0);
    glCopyImageSubData(wr, GL_TEXTURE_2D_MULTISAMPLE_ARRAY, 0, 0, 0, layers - 1, dst, GL_TEXTURE_2D_MULTISAMPLE_ARRAY, 0, 0, 0, 1, W, H, 1);
    CHECK_GL_OK();
    GLuint single = make_tex(GL_RGBA8, W, H);
    GLuint fr;
    glGenFramebuffers(1, &fr);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fr);
    for (int l = 0; l < 2; l++) {
        glFramebufferTextureLayer(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, dst, 0, l);
        REQUIRE(glCheckFramebufferStatus(GL_READ_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
        GLuint fd = fbo_tex(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, single);
        glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        CHECK_GL_OK();
        glBindFramebuffer(GL_FRAMEBUFFER, fd);
        uint8_t px[4];
        glReadPixels(3, 3, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        /* Layer 0 keeps the clear color, layer 1 got the copy. */
        if (l == 0 && !near_u8(px, 255, 0, 0, 255)) FAILF("layer 0: %d %d %d %d", px[0], px[1], px[2], px[3]);
        if (l == 1 && !near_u8(px, 0, 200, 100, 255)) FAILF("layer 1: %d %d %d %d", px[0], px[1], px[2], px[3]);
        glDeleteFramebuffers(1, &fd);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, fr);
    }
    glDeleteFramebuffers(1, &fr);
    glDeleteFramebuffers(1, &f);
    glDeleteTextures(1, &wr);
    glDeleteTextures(1, &dst);
    glDeleteTextures(1, &single);
    restore();
}

/* Views of a 4-sample texture: the same format (a native view), as a multisample array and as RGBA8UI (the emulated
 * layers copied bit for bit); read back through blits. */
TEST(views_of_multisample_textures) {
    GLuint ms;
    glGenTextures(1, &ms);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, ms);
    glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA8, W, H, GL_TRUE);
    const uint8_t c[4] = {10, 20, 30, 255};
    glClearTexImage(ms, 0, GL_RGBA, GL_UNSIGNED_BYTE, c);
    CHECK_GL_OK();
    /* Same format. */
    GLuint v1;
    glGenTextures(1, &v1);
    glTextureView(v1, GL_TEXTURE_2D_MULTISAMPLE, ms, GL_RGBA8, 0, 1, 0, 1);
    CHECK_GL_OK();
    GLuint single = make_tex(GL_RGBA8, W, H);
    GLuint fr, fd = fbo_tex(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, single);
    glGenFramebuffers(1, &fr);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fr);
    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D_MULTISAMPLE, v1, 0);
    CHECK_EQ_INT(glCheckFramebufferStatus(GL_READ_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    CHECK_GL_OK();
    glBindFramebuffer(GL_FRAMEBUFFER, fd);
    uint8_t px[4];
    glReadPixels(2, 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(near_u8(px, 10, 20, 30, 255));
    /* As a multisample array (the root converts to the emulated layers). */
    GLuint v2;
    glGenTextures(1, &v2);
    glTextureView(v2, GL_TEXTURE_2D_MULTISAMPLE_ARRAY, ms, GL_RGBA8, 0, 1, 0, 1);
    CHECK_GL_OK();
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fr);
    glFramebufferTextureLayer(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, v2, 0, 0);
    CHECK_EQ_INT(glCheckFramebufferStatus(GL_READ_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
    const uint8_t c2[4] = {40, 50, 60, 255};
    glClearTexImage(v2, 0, GL_RGBA, GL_UNSIGNED_BYTE, c2);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fd);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_FRAMEBUFFER, fd);
    glReadPixels(2, 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(near_u8(px, 40, 50, 60, 255));
    CHECK_GL_OK();
    /* Another format of the same size: RGBA8UI sees the bits, integer samples read sample 0. */
    GLuint v3;
    glGenTextures(1, &v3);
    glTextureView(v3, GL_TEXTURE_2D_MULTISAMPLE, ms, GL_RGBA8UI, 0, 1, 0, 1);
    CHECK_GL_OK();
    GLuint ui;
    glGenTextures(1, &ui);
    glBindTexture(GL_TEXTURE_2D, ui);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8UI, W, H);
    GLuint fu = fbo_tex(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, ui);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fr);
    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D_MULTISAMPLE, v3, 0);
    CHECK_EQ_INT(glCheckFramebufferStatus(GL_READ_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    CHECK_GL_OK();
    glBindFramebuffer(GL_FRAMEBUFFER, fu);
    uint8_t upx[4];
    glReadPixels(2, 2, 1, 1, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, upx);
    CHECK_GL_OK();
    CHECK(near_u8(upx, 10, 20, 30, 255) || near_u8(upx, 40, 50, 60, 255));
    glDeleteFramebuffers(1, &fr);
    glDeleteFramebuffers(1, &fd);
    glDeleteFramebuffers(1, &fu);
    glDeleteTextures(1, &ms);
    glDeleteTextures(1, &v1);
    glDeleteTextures(1, &v2);
    glDeleteTextures(1, &v3);
    glDeleteTextures(1, &single);
    glDeleteTextures(1, &ui);
    restore();
}
