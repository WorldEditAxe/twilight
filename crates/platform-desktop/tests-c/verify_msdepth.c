/* Multisample depth / stencil images on the real GPU, without draws: renderbuffers and textures of DEPTH_COMPONENT24 / 32F,
 * DEPTH24_STENCIL8 and DEPTH32F_STENCIL8 with sample counts 2 and 8 (not multisampleable by WebGPU: emulated, one array
 * layer per sample) and 4 (native). glClear / glClearBufferfv / glClearBufferfi of depth and stencil (masks, scissor),
 * blits MS -> single-sample (sample 0 for depth / stencil), MS -> MS of the same count (whole and partial) and
 * glCopyImageSubData between MS depth textures; the results are read with glReadPixels on the resolved framebuffer. */
#include "check.h"

#define M_FRAMEBUFFER 0x8D40
#define M_READ_FRAMEBUFFER 0x8CA8
#define M_DRAW_FRAMEBUFFER 0x8CA9
#define M_DEPTH_ATTACHMENT 0x8D00
#define M_STENCIL_ATTACHMENT 0x8D20
#define M_DEPTH_STENCIL_ATTACHMENT 0x821A
#define M_FRAMEBUFFER_COMPLETE 0x8CD5
#define M_DEPTH_BUFFER_BIT 0x0100
#define M_STENCIL_BUFFER_BIT 0x0400
#define M_DEPTH_COMPONENT 0x1902
#define M_DEPTH 0x1801
#define M_STENCIL 0x1802
#define M_STENCIL_INDEX 0x1901
#define M_DEPTH_STENCIL 0x84F9
#define M_DEPTH_COMPONENT24 0x81A6
#define M_DEPTH_COMPONENT32F 0x8CAC
#define M_DEPTH24_STENCIL8 0x88F0
#define M_DEPTH32F_STENCIL8 0x8CAD
#define M_UNSIGNED_INT_24_8 0x84FA
#define M_FLOAT_32_UNSIGNED_INT_24_8_REV 0x8DAD
#define M_TEXTURE_2D_MULTISAMPLE 0x9100
#define M_RENDERBUFFER 0x8D41
#define M_RENDERBUFFER_SAMPLES 0x8CAB
#define M_NONE 0
#define M_SCISSOR_TEST 0x0C11
#define M_NEAREST 0x2600

void glGenFramebuffers(GLsizei, GLuint *);
void glBindFramebuffer(GLenum, GLuint);
void glDeleteFramebuffers(GLsizei, const GLuint *);
void glFramebufferTexture2D(GLenum, GLenum, GLenum, GLuint, GLint);
void glFramebufferRenderbuffer(GLenum, GLenum, GLenum, GLuint);
void glGenRenderbuffers(GLsizei, GLuint *);
void glDeleteRenderbuffers(GLsizei, const GLuint *);
void glBindRenderbuffer(GLenum, GLuint);
void glRenderbufferStorageMultisample(GLenum, GLsizei, GLenum, GLsizei, GLsizei);
void glRenderbufferStorage(GLenum, GLenum, GLsizei, GLsizei);
void glGetRenderbufferParameteriv(GLenum, GLenum, GLint *);
GLenum glCheckFramebufferStatus(GLenum);
void glBlitFramebuffer(GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLbitfield, GLenum);
void glClearBufferfv(GLenum, GLint, const GLfloat *);
void glClearBufferiv(GLenum, GLint, const GLint *);
void glClearBufferfi(GLenum, GLint, GLfloat, GLint);
void glClearDepth(GLdouble);
void glClearStencil(GLint);
void glDepthMask(GLboolean);
void glStencilMask(GLuint);
void glReadBuffer(GLenum);
void glDrawBuffer(GLenum);
void glTexStorage2DMultisample(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLboolean);
void glCopyImageSubData(GLuint, GLenum, GLint, GLint, GLint, GLint, GLuint, GLenum, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei);

#define W 8
#define H 8

typedef struct {
    const char *name;
    GLenum fmt;
    int stencil;
    int f32; /* exact depth read-back (else 24-bit quantization) */
} dfmt;
static const dfmt FM[] = {
    {"D24", M_DEPTH_COMPONENT24, 0, 0},
    {"D32F", M_DEPTH_COMPONENT32F, 0, 1},
    {"D24S8", M_DEPTH24_STENCIL8, 1, 0},
    {"D32FS8", M_DEPTH32F_STENCIL8, 1, 1},
};

/* A multisample image: a renderbuffer (rb != 0) or a multisample texture. */
typedef struct {
    GLuint rb, tex;
    const dfmt *f;
    int samples;
} img_t;

static void attach(GLenum target, const dfmt *f, GLenum texture_target, GLuint tex, GLuint rb) {
    GLenum a = f->stencil ? M_DEPTH_STENCIL_ATTACHMENT : M_DEPTH_ATTACHMENT;
    if (rb) glFramebufferRenderbuffer(target, a, M_RENDERBUFFER, rb);
    else glFramebufferTexture2D(target, a, texture_target, tex, 0);
}

static img_t make_ms(const dfmt *f, int samples, int as_rb) {
    img_t i = {0, 0, f, samples};
    if (as_rb) {
        glGenRenderbuffers(1, &i.rb);
        glBindRenderbuffer(M_RENDERBUFFER, i.rb);
        glRenderbufferStorageMultisample(M_RENDERBUFFER, samples, f->fmt, W, H);
    } else {
        glGenTextures(1, &i.tex);
        glBindTexture(M_TEXTURE_2D_MULTISAMPLE, i.tex);
        glTexStorage2DMultisample(M_TEXTURE_2D_MULTISAMPLE, samples, f->fmt, W, H, GL_TRUE);
    }
    return i;
}

static GLuint fbo_of(const img_t *i) {
    GLuint fb;
    glGenFramebuffers(1, &fb);
    glBindFramebuffer(M_FRAMEBUFFER, fb);
    attach(M_FRAMEBUFFER, i->f, M_TEXTURE_2D_MULTISAMPLE, i->tex, i->rb);
    glDrawBuffer(M_NONE);
    glReadBuffer(M_NONE);
    return fb;
}

/* A single-sample depth(-stencil) texture and its framebuffer. */
static GLuint make_ss(const dfmt *f, GLuint *tex) {
    glGenTextures(1, tex);
    glBindTexture(GL_TEXTURE_2D, *tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, f->fmt, W, H);
    GLuint fb;
    glGenFramebuffers(1, &fb);
    glBindFramebuffer(M_FRAMEBUFFER, fb);
    attach(M_FRAMEBUFFER, f, GL_TEXTURE_2D, *tex, 0);
    glDrawBuffer(M_NONE);
    glReadBuffer(M_NONE);
    return fb;
}

static float depth_at(GLuint fb, int x, int y) {
    float d = -1.0f;
    glBindFramebuffer(M_FRAMEBUFFER, fb);
    glReadPixels(x, y, 1, 1, M_DEPTH_COMPONENT, GL_FLOAT, &d);
    return d;
}

static int stencil_at(GLuint fb, int x, int y) {
    uint8_t s = 0xEE;
    glBindFramebuffer(M_FRAMEBUFFER, fb);
    glReadPixels(x, y, 1, 1, M_STENCIL_INDEX, GL_UNSIGNED_BYTE, &s);
    return s;
}

static int depth_is(const dfmt *f, float got, float want) {
    return f->f32 ? got == want : fabsf(got - want) <= 1.5f / 16777215.0f;
}

static void check_depth(const char *what, const dfmt *f, int samples, int rb, GLuint fb, int x, int y, float want) {
    float g = depth_at(fb, x, y);
    if (!depth_is(f, g, want)) FAILF("%s %s x%d %s: depth at (%d,%d) is %.9g, expected %.9g", what, f->name, samples, rb ? "rb" : "tex", x, y, g, want);
}

static void check_stencil(const char *what, const dfmt *f, int samples, int rb, GLuint fb, int x, int y, int want) {
    int g = stencil_at(fb, x, y);
    if (g != want) FAILF("%s %s x%d %s: stencil at (%d,%d) is %d, expected %d", what, f->name, samples, rb ? "rb" : "tex", x, y, g, want);
}

static void blit_all(GLuint src, GLuint dst, GLbitfield mask) {
    glBindFramebuffer(M_READ_FRAMEBUFFER, src);
    glBindFramebuffer(M_DRAW_FRAMEBUFFER, dst);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, mask, M_NEAREST);
}

static void free_img(img_t *i) {
    if (i->rb) glDeleteRenderbuffers(1, &i->rb);
    if (i->tex) glDeleteTextures(1, &i->tex);
}

static void reset(void) {
    glBindFramebuffer(M_FRAMEBUFFER, 0);
    glDisable(M_SCISSOR_TEST);
    glDepthMask(GL_TRUE);
    glStencilMask(0xFFFFFFFFu);
    glClearDepth(1.0);
    glClearStencil(0);
    while (glGetError() != GL_NO_ERROR) {}
}

/* The fixture: MS image + its FBO + a single-sample target with FBO; `body` runs the scenarios. */
typedef void (*scenario)(const dfmt *f, int samples, int rb);

static void each_config(scenario s) {
    static const int counts[] = {2, 4, 8};
    const char *only_fmt = getenv("MSD_FMT"), *only_rb = getenv("MSD_RB"), *only_n = getenv("MSD_N");
    for (unsigned fi = 0; fi < sizeof FM / sizeof FM[0]; fi++)
        for (unsigned ci = 0; ci < 3; ci++)
            for (int rb = 0; rb < 2; rb++) {
                if (only_fmt && strcmp(only_fmt, FM[fi].name)) continue;
                if (only_rb && atoi(only_rb) != rb) continue;
                if (only_n && atoi(only_n) != counts[ci]) continue;
                s(&FM[fi], counts[ci], rb);
                reset();
            }
}

/* Samples are rounded up to what exists: renderbuffers report the count. */
static void sc_samples_reported(const dfmt *f, int samples, int rb) {
    if (!rb) return;
    img_t m = make_ms(f, samples, 1);
    CHECK_GL_OK();
    GLint n = -1;
    glBindRenderbuffer(M_RENDERBUFFER, m.rb);
    glGetRenderbufferParameteriv(M_RENDERBUFFER, M_RENDERBUFFER_SAMPLES, &n);
    if (n != samples) FAILF("%s x%d: RENDERBUFFER_SAMPLES %d", f->name, samples, n);
    free_img(&m);
}
TEST(samples_reported) { each_config(sc_samples_reported); }

/* glClear of depth (+ stencil), then a resolve by blit. */
static void sc_clear_resolve(const dfmt *f, int samples, int rb) {
    img_t m = make_ms(f, samples, rb);
    GLuint tex, ss = make_ss(f, &tex), mf = fbo_of(&m);
    if (glCheckFramebufferStatus(M_FRAMEBUFFER) != M_FRAMEBUFFER_COMPLETE) { FAILF("%s x%d %s: ms fbo incomplete", f->name, samples, rb ? "rb" : "tex"); return; }
    glBindFramebuffer(M_FRAMEBUFFER, mf);
    glClearDepth(0.25);
    glClearStencil(0x35);
    glClear(M_DEPTH_BUFFER_BIT | (f->stencil ? M_STENCIL_BUFFER_BIT : 0));
    CHECK_GL_OK();
    blit_all(mf, ss, M_DEPTH_BUFFER_BIT | (f->stencil ? M_STENCIL_BUFFER_BIT : 0));
    CHECK_GL_OK();
    for (int y = 0; y < H; y += 3)
        for (int x = 0; x < W; x += 3) {
            check_depth("glClear", f, samples, rb, ss, x, y, 0.25f);
            if (f->stencil) check_stencil("glClear", f, samples, rb, ss, x, y, 0x35);
        }
    /* depth and stencil masks protect the buffers */
    glBindFramebuffer(M_FRAMEBUFFER, mf);
    glDepthMask(GL_FALSE);
    glStencilMask(0);
    glClearDepth(0.75);
    glClearStencil(0x7);
    glClear(M_DEPTH_BUFFER_BIT | (f->stencil ? M_STENCIL_BUFFER_BIT : 0));
    blit_all(mf, ss, M_DEPTH_BUFFER_BIT | (f->stencil ? M_STENCIL_BUFFER_BIT : 0));
    check_depth("masked glClear", f, samples, rb, ss, 4, 4, 0.25f);
    if (f->stencil) check_stencil("masked glClear", f, samples, rb, ss, 4, 4, 0x35);
    /* depth mask only (stencil still clears) */
    glBindFramebuffer(M_FRAMEBUFFER, mf);
    glStencilMask(0xFF);
    glClear(M_DEPTH_BUFFER_BIT | (f->stencil ? M_STENCIL_BUFFER_BIT : 0));
    blit_all(mf, ss, M_DEPTH_BUFFER_BIT | (f->stencil ? M_STENCIL_BUFFER_BIT : 0));
    check_depth("depth-masked glClear", f, samples, rb, ss, 1, 6, 0.25f);
    if (f->stencil) check_stencil("depth-masked glClear", f, samples, rb, ss, 1, 6, 0x7);
    CHECK_GL_OK();
    glDeleteFramebuffers(1, &mf);
    glDeleteFramebuffers(1, &ss);
    glDeleteTextures(1, &tex);
    free_img(&m);
}
TEST(clear_and_resolve) { each_config(sc_clear_resolve); }

/* glClearBufferfv(GL_DEPTH) / glClearBufferfi / glClearBufferiv(GL_STENCIL). */
static void sc_clear_buffer(const dfmt *f, int samples, int rb) {
    img_t m = make_ms(f, samples, rb);
    GLuint tex, ss = make_ss(f, &tex), mf = fbo_of(&m);
    glBindFramebuffer(M_FRAMEBUFFER, mf);
    float d = 0.5f;
    glClearBufferfv(M_DEPTH, 0, &d);
    CHECK_GL_OK();
    blit_all(mf, ss, M_DEPTH_BUFFER_BIT);
    check_depth("glClearBufferfv", f, samples, rb, ss, 2, 5, 0.5f);
    if (f->stencil) {
        glBindFramebuffer(M_FRAMEBUFFER, mf);
        glClearBufferfi(M_DEPTH_STENCIL, 0, 0.125f, 0x5A);
        CHECK_GL_OK();
        blit_all(mf, ss, M_DEPTH_BUFFER_BIT | M_STENCIL_BUFFER_BIT);
        check_depth("glClearBufferfi", f, samples, rb, ss, 7, 7, 0.125f);
        check_stencil("glClearBufferfi", f, samples, rb, ss, 7, 7, 0x5A);
        glBindFramebuffer(M_FRAMEBUFFER, mf);
        GLint s = 0xC3;
        glClearBufferiv(M_STENCIL, 0, &s);
        CHECK_GL_OK();
        blit_all(mf, ss, M_DEPTH_BUFFER_BIT | M_STENCIL_BUFFER_BIT);
        check_depth("glClearBufferiv keeps depth", f, samples, rb, ss, 3, 3, 0.125f);
        check_stencil("glClearBufferiv", f, samples, rb, ss, 3, 3, 0xC3);
    }
    glDeleteFramebuffers(1, &mf);
    glDeleteFramebuffers(1, &ss);
    glDeleteTextures(1, &tex);
    free_img(&m);
}
TEST(clear_buffer_depth_stencil) { each_config(sc_clear_buffer); }

/* Scissored clears touch only the rectangle, in every sample. */
static void sc_scissor(const dfmt *f, int samples, int rb) {
    img_t m = make_ms(f, samples, rb);
    GLuint tex, ss = make_ss(f, &tex), mf = fbo_of(&m);
    glBindFramebuffer(M_FRAMEBUFFER, mf);
    glClearDepth(0.25);
    glClearStencil(0x11);
    glClear(M_DEPTH_BUFFER_BIT | (f->stencil ? M_STENCIL_BUFFER_BIT : 0));
    glEnable(M_SCISSOR_TEST);
    glScissor(2, 3, 4, 3);
    glClearDepth(0.75);
    glClearStencil(0x22);
    glClear(M_DEPTH_BUFFER_BIT | (f->stencil ? M_STENCIL_BUFFER_BIT : 0));
    float d = 0.625f;
    glScissor(0, 0, 2, 2);
    glClearBufferfv(M_DEPTH, 0, &d);
    glDisable(M_SCISSOR_TEST);
    CHECK_GL_OK();
    blit_all(mf, ss, M_DEPTH_BUFFER_BIT | (f->stencil ? M_STENCIL_BUFFER_BIT : 0));
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            int in = x >= 2 && x < 6 && y >= 3 && y < 6, corner = x < 2 && y < 2;
            float want = corner ? 0.625f : in ? 0.75f : 0.25f;
            check_depth("scissored clear", f, samples, rb, ss, x, y, want);
            if (f->stencil) check_stencil("scissored clear", f, samples, rb, ss, x, y, in ? 0x22 : 0x11);
            if (g_test_failures) { y = H; break; }
        }
    glDeleteFramebuffers(1, &mf);
    glDeleteFramebuffers(1, &ss);
    glDeleteTextures(1, &tex);
    free_img(&m);
}
TEST(scissored_clears) { each_config(sc_scissor); }

/* A partial resolve blit leaves the rest of the destination alone; a stencil-only / depth-only mask blits one aspect. */
static void sc_partial_blit(const dfmt *f, int samples, int rb) {
    img_t m = make_ms(f, samples, rb);
    GLuint tex, ss = make_ss(f, &tex), mf = fbo_of(&m);
    glBindFramebuffer(M_FRAMEBUFFER, ss);
    glClearDepth(0.5);
    glClearStencil(0x44);
    glClear(M_DEPTH_BUFFER_BIT | (f->stencil ? M_STENCIL_BUFFER_BIT : 0));
    glBindFramebuffer(M_FRAMEBUFFER, mf);
    glClearDepth(0.875);
    glClearStencil(0x55);
    glClear(M_DEPTH_BUFFER_BIT | (f->stencil ? M_STENCIL_BUFFER_BIT : 0));
    glBindFramebuffer(M_READ_FRAMEBUFFER, mf);
    glBindFramebuffer(M_DRAW_FRAMEBUFFER, ss);
    glBlitFramebuffer(2, 2, 6, 6, 2, 2, 6, 6, M_DEPTH_BUFFER_BIT, M_NEAREST);
    CHECK_GL_OK();
    check_depth("partial blit", f, samples, rb, ss, 3, 3, 0.875f);
    check_depth("partial blit outside", f, samples, rb, ss, 0, 0, 0.5f);
    check_depth("partial blit outside", f, samples, rb, ss, 6, 6, 0.5f);
    if (f->stencil) {
        check_stencil("depth-only blit leaves stencil", f, samples, rb, ss, 3, 3, 0x44);
        glBindFramebuffer(M_READ_FRAMEBUFFER, mf);
        glBindFramebuffer(M_DRAW_FRAMEBUFFER, ss);
        glBlitFramebuffer(0, 0, 4, 4, 0, 0, 4, 4, M_STENCIL_BUFFER_BIT, M_NEAREST);
        CHECK_GL_OK();
        check_stencil("stencil blit", f, samples, rb, ss, 1, 1, 0x55);
        check_stencil("stencil blit outside", f, samples, rb, ss, 5, 5, 0x44);
        check_depth("stencil-only blit leaves depth", f, samples, rb, ss, 1, 1, 0.5f);
    }
    glDeleteFramebuffers(1, &mf);
    glDeleteFramebuffers(1, &ss);
    glDeleteTextures(1, &tex);
    free_img(&m);
}
TEST(partial_and_aspect_blits) { each_config(sc_partial_blit); }

/* MS -> MS of the same count, whole and partial. */
static void sc_ms_to_ms(const dfmt *f, int samples, int rb) {
    img_t a = make_ms(f, samples, rb), b = make_ms(f, samples, rb);
    GLuint tex, ss = make_ss(f, &tex), fa = fbo_of(&a), fb = fbo_of(&b);
    glBindFramebuffer(M_FRAMEBUFFER, fa);
    glClearDepth(0.5);
    glClearStencil(0x66);
    glClear(M_DEPTH_BUFFER_BIT | (f->stencil ? M_STENCIL_BUFFER_BIT : 0));
    glBindFramebuffer(M_FRAMEBUFFER, fb);
    glClearDepth(0.125);
    glClearStencil(0x12);
    glClear(M_DEPTH_BUFFER_BIT | (f->stencil ? M_STENCIL_BUFFER_BIT : 0));
    GLbitfield mask = M_DEPTH_BUFFER_BIT | (f->stencil ? M_STENCIL_BUFFER_BIT : 0);
    glBindFramebuffer(M_READ_FRAMEBUFFER, fa);
    glBindFramebuffer(M_DRAW_FRAMEBUFFER, fb);
    glBlitFramebuffer(1, 1, 5, 7, 1, 1, 5, 7, mask, M_NEAREST);
    CHECK_GL_OK();
    blit_all(fb, ss, mask);
    check_depth("ms->ms partial", f, samples, rb, ss, 2, 2, 0.5f);
    check_depth("ms->ms partial outside", f, samples, rb, ss, 6, 2, 0.125f);
    check_depth("ms->ms partial outside", f, samples, rb, ss, 0, 0, 0.125f);
    if (f->stencil) {
        check_stencil("ms->ms partial", f, samples, rb, ss, 4, 6, 0x66);
        check_stencil("ms->ms partial outside", f, samples, rb, ss, 7, 7, 0x12);
    }
    blit_all(fa, fb, mask);
    blit_all(fb, ss, mask);
    check_depth("ms->ms whole", f, samples, rb, ss, 7, 7, 0.5f);
    if (f->stencil) check_stencil("ms->ms whole", f, samples, rb, ss, 7, 0, 0x66);
    CHECK_GL_OK();
    glDeleteFramebuffers(1, &fa);
    glDeleteFramebuffers(1, &fb);
    glDeleteFramebuffers(1, &ss);
    glDeleteTextures(1, &tex);
    free_img(&a);
    free_img(&b);
}
TEST(ms_to_ms_blit) { each_config(sc_ms_to_ms); }

/* glCopyImageSubData between multisample depth textures (renderbuffers are valid copy sources / destinations too). */
static int g_whole_copy;
static void sc_copy_image(const dfmt *f, int samples, int rb) {
    img_t a = make_ms(f, samples, rb), b = make_ms(f, samples, rb);
    GLuint tex, ss = make_ss(f, &tex), fa = fbo_of(&a), fb = fbo_of(&b);
    glBindFramebuffer(M_FRAMEBUFFER, fa);
    glClearDepth(0.375);
    glClearStencil(0x4D);
    glClear(M_DEPTH_BUFFER_BIT | (f->stencil ? M_STENCIL_BUFFER_BIT : 0));
    glBindFramebuffer(M_FRAMEBUFFER, fb);
    glClearDepth(0.0625);
    glClearStencil(0x01);
    glClear(M_DEPTH_BUFFER_BIT | (f->stencil ? M_STENCIL_BUFFER_BIT : 0));
    GLenum tgt = rb ? M_RENDERBUFFER : M_TEXTURE_2D_MULTISAMPLE;
    if (g_whole_copy) glCopyImageSubData(rb ? a.rb : a.tex, tgt, 0, 0, 0, 0, rb ? b.rb : b.tex, tgt, 0, 0, 0, 0, W, H, 1);
    else glCopyImageSubData(rb ? a.rb : a.tex, tgt, 0, 2, 1, 0, rb ? b.rb : b.tex, tgt, 0, 2, 1, 0, 4, 5, 1);
    CHECK_GL_OK();
    GLbitfield mask = M_DEPTH_BUFFER_BIT | (f->stencil ? M_STENCIL_BUFFER_BIT : 0);
    blit_all(fb, ss, mask);
    check_depth("copy image", f, samples, rb, ss, 3, 3, 0.375f);
    if (!g_whole_copy) {
        check_depth("copy image outside", f, samples, rb, ss, 0, 3, 0.0625f);
        check_depth("copy image outside", f, samples, rb, ss, 3, 7, 0.0625f);
    }
    if (f->stencil) {
        check_stencil("copy image", f, samples, rb, ss, 5, 5, 0x4D);
        if (!g_whole_copy) check_stencil("copy image outside", f, samples, rb, ss, 6, 5, 0x01);
    }
    /* the source is unchanged */
    blit_all(fa, ss, mask);
    check_depth("copy image source", f, samples, rb, ss, 0, 0, 0.375f);
    glDeleteFramebuffers(1, &fa);
    glDeleteFramebuffers(1, &fb);
    glDeleteFramebuffers(1, &ss);
    glDeleteTextures(1, &tex);
    free_img(&a);
    free_img(&b);
}
TEST(copy_image_between_ms_whole_image) { g_whole_copy = 1; each_config(sc_copy_image); }
/* A sub-region copy of multisample depth / stencil images: only the region changes. */
TEST(copy_image_between_ms_region) { g_whole_copy = 0; each_config(sc_copy_image); }

/* glCopyImageSubData from a single-sample depth texture cannot go into a multisample one (different sample counts). */
TEST(copy_image_sample_mismatch_is_an_error) {
    const dfmt *f = &FM[1];
    img_t a = make_ms(f, 4, 0);
    GLuint tex, ss = make_ss(f, &tex);
    glBindFramebuffer(M_FRAMEBUFFER, 0);
    EXPECT_ERROR(GL_INVALID_OPERATION, glCopyImageSubData(tex, GL_TEXTURE_2D, 0, 0, 0, 0, a.tex, M_TEXTURE_2D_MULTISAMPLE, 0, 0, 0, 0, 4, 4, 1));
    glDeleteFramebuffers(1, &ss);
    glDeleteTextures(1, &tex);
    free_img(&a);
}

/* Different multisample counts between two MS images cannot be blitted either. */
TEST(ms_blit_with_different_counts_is_an_error) {
    const dfmt *f = &FM[1];
    img_t a = make_ms(f, 4, 1), b = make_ms(f, 8, 1);
    GLuint fa = fbo_of(&a), fb = fbo_of(&b);
    blit_all(fa, fb, M_DEPTH_BUFFER_BIT);
    CHECK_GL_ERROR(GL_INVALID_OPERATION);
    glDeleteFramebuffers(1, &fa);
    glDeleteFramebuffers(1, &fb);
    free_img(&a);
    free_img(&b);
}
