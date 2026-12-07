/* glClear / glReadPixels tests on the default framebuffer: clear colors, scissor, color masks, formats, pack state. */
#include "check.h"

#define W CTX_W
#define H CTX_H

void glReadnPixels(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, GLsizei, void *);
void glClearStencil(GLint);
void glClearDepth(GLdouble);
#define GL_DEPTH_BUFFER_BIT 0x0100
#define GL_STENCIL_BUFFER_BIT 0x0400
#define GL_UNSIGNED_SHORT_5_6_5 0x8363

typedef struct { uint8_t r, g, b, a; } px_t;

static int near1(int a, int b) { return abs(a - b) <= 1; }
static int px_near(px_t p, px_t q) { return near1(p.r, q.r) && near1(p.g, q.g) && near1(p.b, q.b) && near1(p.a, q.a); }
static uint8_t unorm(float f) { f = f < 0 ? 0 : f > 1 ? 1 : f; return (uint8_t)lroundf(f * 255.0f); }

/* Back to the default state of everything these tests touch. */
static void reset_state(void) {
    glDisable(GL_SCISSOR_TEST);
    glScissor(0, 0, W, H);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glPixelStorei(GL_PACK_ROW_LENGTH, 0);
    glPixelStorei(GL_PACK_SKIP_ROWS, 0);
    glPixelStorei(GL_PACK_SKIP_PIXELS, 0);
    glPixelStorei(GL_PACK_SWAP_BYTES, 0);
    while (glGetError() != GL_NO_ERROR) {}
}

/* A CPU model of the framebuffer, rows from the bottom as GL. */
static px_t model[W * H];

static void model_fill(px_t c) { for (int i = 0; i < W * H; i++) model[i] = c; }

static void model_clear(int scissor, int sx, int sy, int sw, int sh, const int mask[4], px_t c) {
    int x0 = 0, y0 = 0, x1 = W, y1 = H;
    if (scissor) {
        x0 = sx < 0 ? 0 : sx; y0 = sy < 0 ? 0 : sy;
        x1 = sx + sw > W ? W : sx + sw; y1 = sy + sh > H ? H : sy + sh;
    }
    for (int y = y0; y < y1; y++)
        for (int x = x0; x < x1; x++) {
            px_t *p = &model[y * W + x];
            if (mask[0]) p->r = c.r;
            if (mask[1]) p->g = c.g;
            if (mask[2]) p->b = c.b;
            if (mask[3]) p->a = c.a;
        }
}

static const int ALL[4] = {1, 1, 1, 1};

/* Reads the whole framebuffer as RGBA/UNSIGNED_BYTE and compares with the model; returns the number of bad pixels. */
static int compare_model(const char *what) {
    static px_t got[W * H];
    memset(got, 0, sizeof got);
    glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, got);
    int bad = 0, first = -1;
    for (int i = 0; i < W * H; i++)
        if (!px_near(got[i], model[i])) { if (first < 0) first = i; bad++; }
    if (bad) {
        FAILF("%s: %d bad pixels, first at (%d,%d): got {%d,%d,%d,%d} expected {%d,%d,%d,%d}", what, bad, first % W, first / W,
              got[first].r, got[first].g, got[first].b, got[first].a, model[first].r, model[first].g, model[first].b, model[first].a);
    }
    return bad;
}

/* ---- clear colors ---- */

TEST(clear_colors) {
    reset_state();
    static const float colors[][4] = {
        {0, 0, 0, 0}, {1, 1, 1, 1}, {0.25f, 0.5f, 0.75f, 1}, {1, 0, 0, 0.5f}, {0, 1, 0, 0}, {0, 0, 1, 1},
        {0.1f, 0.2f, 0.3f, 0.4f}, {2.0f, -1.0f, 0.5f, 7.0f}, {0.999f, 0.001f, 0.5f, 0.5f},
    };
    for (size_t k = 0; k < sizeof colors / sizeof *colors; k++) {
        const float *c = colors[k];
        glClearColor(c[0], c[1], c[2], c[3]);
        glClear(GL_COLOR_BUFFER_BIT);
        model_fill((px_t){unorm(c[0]), unorm(c[1]), unorm(c[2]), unorm(c[3])});
        char what[64];
        snprintf(what, sizeof what, "clear color %zu", k);
        if (compare_model(what)) break;
    }
    CHECK_GL_OK();
}

TEST(clear_other_bits_and_errors) {
    reset_state();
    glClearColor(0.5f, 0.5f, 0.5f, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glClearColor(1, 0, 0, 1);
    glClear(0); /* nothing */
    model_fill((px_t){128, 128, 128, 255});
    compare_model("glClear(0)");
    glClear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT); /* does not touch color */
    CHECK_GL_OK();
    compare_model("depth/stencil clear");
    EXPECT_ERROR(GL_INVALID_VALUE, glClear(0x80000000u));
    EXPECT_ERROR(GL_INVALID_VALUE, glClear(GL_COLOR_BUFFER_BIT | 0x00010000u));
    compare_model("invalid glClear");
}

TEST(clear_color_state_queries) {
    reset_state();
    glClearColor(0.25f, 0.5f, 0.75f, 1);
    GLboolean m[4] = {0};
    glColorMask(GL_TRUE, GL_FALSE, GL_TRUE, GL_FALSE);
    glGetBooleanv(GL_COLOR_WRITEMASK, m);
    CHECK(m[0] == 1 && m[1] == 0 && m[2] == 1 && m[3] == 0);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    CHECK_GL_OK();
}

/* ---- scissor ---- */

TEST(scissored_clears) {
    reset_state();
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    model_fill((px_t){0, 0, 0, 255});
    glEnable(GL_SCISSOR_TEST);
    static const int rects[][4] = {
        {0, 0, 8, 8}, {10, 20, 5, 7}, {W - 3, H - 2, 3, 2}, {31, 31, 2, 2}, {0, 0, 1, 1}, {W - 1, 0, 1, H},
        {-5, -5, 10, 10}, {W - 4, H - 4, 20, 20}, {5, 5, 0, 10}, {5, 5, 10, 0},
    };
    static const float colors[][4] = {{1, 0, 0, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}, {1, 1, 0, 1}, {0, 1, 1, 1}, {1, 0, 1, 1}, {1, 1, 1, 0.5f}, {0.5f, 0.25f, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}};
    for (size_t k = 0; k < sizeof rects / sizeof *rects; k++) {
        const int *r = rects[k];
        const float *c = colors[k];
        glScissor(r[0], r[1], r[2], r[3]);
        glClearColor(c[0], c[1], c[2], c[3]);
        glClear(GL_COLOR_BUFFER_BIT);
        model_clear(1, r[0], r[1], r[2], r[3], ALL, (px_t){unorm(c[0]), unorm(c[1]), unorm(c[2]), unorm(c[3])});
        char what[64];
        snprintf(what, sizeof what, "scissor %zu", k);
        if (compare_model(what)) break;
    }
    CHECK_GL_OK();
    /* with the test disabled the whole buffer is cleared again */
    glDisable(GL_SCISSOR_TEST);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    model_fill((px_t){0, 0, 0, 255});
    compare_model("scissor disabled");
    EXPECT_ERROR(GL_INVALID_VALUE, glScissor(0, 0, -1, 4));
    EXPECT_ERROR(GL_INVALID_VALUE, glScissor(0, 0, 4, -1));
}

TEST(scissor_is_bottom_left_origin) {
    reset_state();
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_SCISSOR_TEST);
    glScissor(2, 3, 1, 1);
    glClearColor(1, 1, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);
    px_t p = {0};
    glReadPixels(2, 3, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &p);
    CHECK(p.r == 255 && p.g == 255 && p.b == 255);
    glReadPixels(2, H - 1 - 3, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &p); /* the vertically mirrored pixel is black */
    CHECK(p.r == 0 && p.g == 0 && p.b == 0);
    CHECK_GL_OK();
}

/* ---- color masks ---- */

TEST(color_masks_all_combinations) {
    reset_state();
    for (int m = 0; m < 16; m++) {
        int mask[4] = {m & 1, (m >> 1) & 1, (m >> 2) & 1, (m >> 3) & 1};
        glColorMask(1, 1, 1, 1);
        glClearColor(0.2f, 0.4f, 0.6f, 0.8f);
        glClear(GL_COLOR_BUFFER_BIT);
        model_fill((px_t){unorm(0.2f), unorm(0.4f), unorm(0.6f), unorm(0.8f)});
        glColorMask((GLboolean)mask[0], (GLboolean)mask[1], (GLboolean)mask[2], (GLboolean)mask[3]);
        glClearColor(1, 0, 1, 0);
        glClear(GL_COLOR_BUFFER_BIT);
        model_clear(0, 0, 0, 0, 0, mask, (px_t){255, 0, 255, 0});
        char what[64];
        snprintf(what, sizeof what, "color mask %d%d%d%d", mask[0], mask[1], mask[2], mask[3]);
        if (compare_model(what)) break;
    }
    reset_state();
    CHECK_GL_OK();
}

TEST(color_mask_with_scissor) {
    reset_state();
    glClearColor(1, 1, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    model_fill((px_t){255, 255, 255, 255});
    glEnable(GL_SCISSOR_TEST);
    glScissor(8, 8, 16, 16);
    glColorMask(GL_FALSE, GL_TRUE, GL_FALSE, GL_TRUE);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    const int mask[4] = {0, 1, 0, 1};
    model_clear(1, 8, 8, 16, 16, mask, (px_t){0, 0, 0, 0});
    compare_model("mask + scissor");
    reset_state();
}

TEST(color_mask_does_not_affect_readback) {
    reset_state();
    glClearColor(0.5f, 0.5f, 0.5f, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    px_t p = {0};
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &p);
    CHECK(px_near(p, (px_t){128, 128, 128, 255}));
    reset_state();
}

TEST(random_clear_sequence_matches_model) {
    reset_state();
    unsigned s = 12345;
#define RND() (s = s * 1103515245u + 12345u, (s >> 16) & 0x7fff)
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    model_fill((px_t){0, 0, 0, 0});
    glEnable(GL_SCISSOR_TEST);
    for (int i = 0; i < 60; i++) {
        int x = (int)(RND() % (W + 8)) - 4, y = (int)(RND() % (H + 8)) - 4, w = (int)(RND() % 40), h = (int)(RND() % 40);
        int mask[4] = {(int)(RND() & 1), (int)(RND() & 1), (int)(RND() & 1), (int)(RND() & 1)};
        float c[4] = {RND() % 256 / 255.0f, RND() % 256 / 255.0f, RND() % 256 / 255.0f, RND() % 256 / 255.0f};
        glScissor(x, y, w, h);
        glColorMask((GLboolean)mask[0], (GLboolean)mask[1], (GLboolean)mask[2], (GLboolean)mask[3]);
        glClearColor(c[0], c[1], c[2], c[3]);
        glClear(GL_COLOR_BUFFER_BIT);
        model_clear(1, x, y, w, h, mask, (px_t){unorm(c[0]), unorm(c[1]), unorm(c[2]), unorm(c[3])});
        if (i % 10 == 9) {
            char what[64];
            snprintf(what, sizeof what, "random sequence after %d clears", i + 1);
            if (compare_model(what)) break;
        }
    }
#undef RND
    reset_state();
    CHECK_GL_OK();
}

/* ---- formats and types ---- */

/* A framebuffer with a known, varied content: four quadrants plus a distinct 4x4 patch. */
static void make_pattern(void) {
    reset_state();
    glClearColor(0.2f, 0.4f, 0.6f, 0.8f);
    glClear(GL_COLOR_BUFFER_BIT);
    model_fill((px_t){unorm(0.2f), unorm(0.4f), unorm(0.6f), unorm(0.8f)});
    glEnable(GL_SCISSOR_TEST);
    static const struct { int x, y, w, h; float c[4]; } r[] = {
        {0, 0, W / 2, H / 2, {1, 0, 0, 1}}, {W / 2, 0, W / 2, H / 2, {0, 1, 0, 0.5f}}, {0, H / 2, W / 2, H / 2, {0, 0, 1, 0.25f}},
        {20, 24, 4, 4, {0.9f, 0.1f, 0.5f, 0.7f}},
    };
    for (size_t k = 0; k < 4; k++) {
        glScissor(r[k].x, r[k].y, r[k].w, r[k].h);
        glClearColor(r[k].c[0], r[k].c[1], r[k].c[2], r[k].c[3]);
        glClear(GL_COLOR_BUFFER_BIT);
        model_clear(1, r[k].x, r[k].y, r[k].w, r[k].h, ALL, (px_t){unorm(r[k].c[0]), unorm(r[k].c[1]), unorm(r[k].c[2]), unorm(r[k].c[3])});
    }
    glDisable(GL_SCISSOR_TEST);
}

static uint8_t chan(px_t p, int i) { return i == 0 ? p.r : i == 1 ? p.g : i == 2 ? p.b : p.a; }

TEST(read_formats_unsigned_byte) {
    make_pattern();
    static const struct { GLenum fmt; int n; int ch[4]; } fm[] = {
        {GL_RGBA, 4, {0, 1, 2, 3}}, {GL_RGB, 3, {0, 1, 2}}, {GL_RED, 1, {0}}, {GL_GREEN, 1, {1}}, {GL_BLUE, 1, {2}},
    };
    static uint8_t buf[W * H * 4];
    for (size_t k = 0; k < sizeof fm / sizeof *fm; k++) {
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        memset(buf, 0, sizeof buf);
        glReadPixels(0, 0, W, H, fm[k].fmt, GL_UNSIGNED_BYTE, buf);
        int bad = 0;
        for (int i = 0; i < W * H && bad < 3; i++)
            for (int c = 0; c < fm[k].n; c++)
                if (!near1(buf[i * fm[k].n + c], chan(model[i], fm[k].ch[c]))) { bad++; FAILF("format 0x%x pixel %d channel %d: got %d expected %d", fm[k].fmt, i, c, buf[i * fm[k].n + c], chan(model[i], fm[k].ch[c])); break; }
    }
    reset_state();
    CHECK_GL_OK();
}

TEST(read_formats_float) {
    make_pattern();
    static const struct { GLenum fmt; int n; int ch[4]; } fm[] = {
        {GL_RGBA, 4, {0, 1, 2, 3}}, {GL_RGB, 3, {0, 1, 2}}, {GL_RED, 1, {0}}, {GL_GREEN, 1, {1}}, {GL_BLUE, 1, {2}},
    };
    static float buf[W * H * 4];
    for (size_t k = 0; k < sizeof fm / sizeof *fm; k++) {
        memset(buf, 0, sizeof buf);
        glReadPixels(0, 0, W, H, fm[k].fmt, GL_FLOAT, buf);
        int bad = 0;
        for (int i = 0; i < W * H && bad < 3; i++)
            for (int c = 0; c < fm[k].n; c++) {
                float want = chan(model[i], fm[k].ch[c]) / 255.0f;
                if (fabsf(buf[i * fm[k].n + c] - want) > 1.5f / 255.0f) { bad++; FAILF("float format 0x%x pixel %d channel %d: got %g expected %g", fm[k].fmt, i, c, buf[i * fm[k].n + c], want); break; }
            }
    }
    reset_state();
    CHECK_GL_OK();
}

TEST(read_subregions) {
    make_pattern();
    static const int regs[][4] = {{0, 0, 1, 1}, {0, 0, W, H}, {31, 31, 2, 2}, {20, 24, 4, 4}, {17, 3, 30, 5}, {W - 1, H - 1, 1, 1}, {5, 0, 3, H}};
    static px_t buf[W * H];
    for (size_t k = 0; k < sizeof regs / sizeof *regs; k++) {
        int x = regs[k][0], y = regs[k][1], w = regs[k][2], h = regs[k][3];
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        memset(buf, 0, sizeof buf);
        glReadPixels(x, y, w, h, GL_RGBA, GL_UNSIGNED_BYTE, buf);
        int bad = 0;
        for (int j = 0; j < h; j++)
            for (int i = 0; i < w; i++)
                if (!px_near(buf[j * w + i], model[(y + j) * W + x + i])) bad++;
        if (bad) FAILF("region %zu (%d,%d %dx%d): %d bad pixels", k, x, y, w, h, bad);
    }
    reset_state();
    CHECK_GL_OK();
}

TEST(read_partly_outside_framebuffer) {
    make_pattern();
    static px_t buf[16 * 16];
    memset(buf, 0, sizeof buf);
    /* the 8x8 region at (-4,-4) overlaps the framebuffer in a 4x4 corner: those pixels land at the right place */
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(-4, -4, 8, 8, GL_RGBA, GL_UNSIGNED_BYTE, buf);
    int bad = 0;
    for (int j = 4; j < 8; j++)
        for (int i = 4; i < 8; i++)
            if (!px_near(buf[j * 8 + i], model[(j - 4) * W + (i - 4)])) bad++;
    CHECK_EQ_INT(bad, 0);
    memset(buf, 0, sizeof buf);
    glReadPixels(W - 2, H - 2, 6, 6, GL_RGBA, GL_UNSIGNED_BYTE, buf);
    bad = 0;
    for (int j = 0; j < 2; j++)
        for (int i = 0; i < 2; i++)
            if (!px_near(buf[j * 6 + i], model[(H - 2 + j) * W + (W - 2 + i)])) bad++;
    CHECK_EQ_INT(bad, 0);
    /* entirely outside: no error */
    glReadPixels(W + 10, 0, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, buf);
    CHECK_GL_OK();
    reset_state();
}

/* ---- pack state ---- */

TEST(pack_alignment) {
    make_pattern();
    static const int aligns[] = {1, 2, 4, 8};
    for (size_t k = 0; k < sizeof aligns / sizeof *aligns; k++) {
        int al = aligns[k], w = 5, h = 4, psz = 3;
        int stride = (w * psz + al - 1) / al * al;
        uint8_t buf[256];
        memset(buf, 0xCD, sizeof buf);
        glPixelStorei(GL_PACK_ALIGNMENT, al);
        GLint q = 0;
        glGetIntegerv(GL_PACK_ALIGNMENT, &q);
        CHECK_EQ_INT(q, al);
        glReadPixels(30, 28, w, h, GL_RGB, GL_UNSIGNED_BYTE, buf);
        int bad = 0;
        for (int j = 0; j < h; j++) {
            for (int i = 0; i < w; i++) {
                px_t m = model[(28 + j) * W + 30 + i];
                const uint8_t *p = buf + j * stride + i * psz;
                if (!near1(p[0], m.r) || !near1(p[1], m.g) || !near1(p[2], m.b)) bad++;
            }
            for (int i = w * psz; i < stride; i++)
                if (buf[j * stride + i] != 0xCD) { FAILF("alignment %d: padding byte of row %d overwritten", al, j); break; }
        }
        CHECK_EQ_INT(bad, 0);
        CHECK(buf[(h - 1) * stride + w * psz] == 0xCD);
    }
    reset_state();
    CHECK_GL_OK();
}

TEST(pack_row_length_and_skips) {
    make_pattern();
    int w = 4, h = 3, rowlen = 10, skip_px = 2, skip_rows = 1;
    uint8_t buf[10 * 6 * 4];
    memset(buf, 0xAB, sizeof buf);
    glPixelStorei(GL_PACK_ROW_LENGTH, rowlen);
    glPixelStorei(GL_PACK_SKIP_PIXELS, skip_px);
    glPixelStorei(GL_PACK_SKIP_ROWS, skip_rows);
    glReadPixels(18, 22, w, h, GL_RGBA, GL_UNSIGNED_BYTE, buf);
    CHECK_GL_OK();
    int bad = 0;
    for (int j = 0; j < 6; j++)
        for (int i = 0; i < 10; i++) {
            const uint8_t *p = buf + (j * rowlen + i) * 4;
            int inside = j >= skip_rows && j < skip_rows + h && i >= skip_px && i < skip_px + w;
            if (inside) {
                px_t m = model[(22 + j - skip_rows) * W + 18 + i - skip_px];
                if (!near1(p[0], m.r) || !near1(p[1], m.g) || !near1(p[2], m.b) || !near1(p[3], m.a)) bad++;
            } else if (p[0] != 0xAB || p[1] != 0xAB || p[2] != 0xAB || p[3] != 0xAB) bad++;
        }
    CHECK_EQ_INT(bad, 0);
    GLint q;
    glGetIntegerv(GL_PACK_ROW_LENGTH, &q); CHECK_EQ_INT(q, rowlen);
    glGetIntegerv(GL_PACK_SKIP_PIXELS, &q); CHECK_EQ_INT(q, skip_px);
    glGetIntegerv(GL_PACK_SKIP_ROWS, &q); CHECK_EQ_INT(q, skip_rows);
    reset_state();
}

TEST(pack_row_length_with_alignment_and_float) {
    make_pattern();
    int w = 3, h = 2, rowlen = 5;
    float buf[16 * 2 + 8];
    for (size_t i = 0; i < sizeof buf / sizeof *buf; i++) buf[i] = -7.0f;
    glPixelStorei(GL_PACK_ROW_LENGTH, rowlen);
    glPixelStorei(GL_PACK_ALIGNMENT, 8);
    glReadPixels(0, 0, w, h, GL_RGB, GL_FLOAT, buf);
    int bad = 0;
    for (int j = 0; j < h; j++)
        for (int i = 0; i < w; i++) {
            px_t m = model[j * W + i];
            const float *p = buf + j * 16 + i * 3; /* k = a/s * ceil(s*n*l/a) = 16 floats */
            if (fabsf(p[0] - m.r / 255.0f) > 0.01f || fabsf(p[1] - m.g / 255.0f) > 0.01f || fabsf(p[2] - m.b / 255.0f) > 0.01f) bad++;
        }
    CHECK_EQ_INT(bad, 0);
    CHECK(buf[15] == -7.0f); /* row padding untouched */
    reset_state();
}

TEST(pack_swap_bytes) {
    make_pattern();
    float a[4], b[4];
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_FLOAT, a);
    glPixelStorei(GL_PACK_SWAP_BYTES, 1);
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_FLOAT, b);
    const uint8_t *pa = (const uint8_t *)a, *pb = (const uint8_t *)b;
    int ok = 1;
    for (int c = 0; c < 4; c++)
        for (int i = 0; i < 4; i++)
            if (pa[c * 4 + i] != pb[c * 4 + 3 - i]) ok = 0;
    CHECK(ok);
    /* single bytes are unaffected */
    uint8_t u[4], v[4];
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, u);
    glPixelStorei(GL_PACK_SWAP_BYTES, 0);
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, v);
    CHECK_BYTES(u, v, 4);
    reset_state();
    CHECK_GL_OK();
}

/* ---- errors ---- */

TEST(read_errors) {
    reset_state();
    uint8_t buf[64 * 64 * 4];
    EXPECT_ERROR(GL_INVALID_ENUM, glReadPixels(0, 0, 1, 1, 0x1234, GL_UNSIGNED_BYTE, buf));
    EXPECT_ERROR(GL_INVALID_ENUM, glReadPixels(0, 0, 1, 1, GL_RGBA, 0x1234, buf));
    /* GL_ALPHA is a compatibility-profile format: the core context rejects it (alpha is read through GL_RGBA). */
    EXPECT_ERROR(GL_INVALID_ENUM, glReadPixels(0, 0, 1, 1, GL_ALPHA, GL_UNSIGNED_BYTE, buf));
    EXPECT_ERROR(GL_INVALID_VALUE, glReadPixels(0, 0, -1, 1, GL_RGBA, GL_UNSIGNED_BYTE, buf));
    EXPECT_ERROR(GL_INVALID_VALUE, glReadPixels(0, 0, 1, -1, GL_RGBA, GL_UNSIGNED_BYTE, buf));
    EXPECT_ERROR(GL_INVALID_OPERATION, glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_SHORT_5_6_5, buf)); /* packed type needs RGB */
    EXPECT_ERROR(GL_INVALID_VALUE, glPixelStorei(GL_PACK_ALIGNMENT, 3));
    EXPECT_ERROR(GL_INVALID_VALUE, glPixelStorei(GL_PACK_ALIGNMENT, 0));
    EXPECT_ERROR(GL_INVALID_VALUE, glPixelStorei(GL_PACK_ROW_LENGTH, -1));
    EXPECT_ERROR(GL_INVALID_VALUE, glPixelStorei(GL_PACK_SKIP_ROWS, -1));
    EXPECT_ERROR(GL_INVALID_VALUE, glPixelStorei(GL_PACK_SKIP_PIXELS, -1));
    EXPECT_ERROR(GL_INVALID_ENUM, glPixelStorei(0x1234, 1));
    /* zero-sized reads are no-ops; a null pointer without a pack buffer has nowhere to write (as the TS engine) */
    glReadPixels(0, 0, 0, 5, GL_RGBA, GL_UNSIGNED_BYTE, buf);
    glReadPixels(0, 0, 5, 0, GL_RGBA, GL_UNSIGNED_BYTE, buf);
    glReadPixels(0, 0, 0, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    CHECK_GL_OK();
    EXPECT_ERROR(GL_INVALID_OPERATION, glReadPixels(0, 0, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, NULL));
}

TEST(readn_pixels) {
    make_pattern();
    uint8_t buf[64];
    memset(buf, 0, sizeof buf);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadnPixels(0, 0, 4, 2, GL_RGBA, GL_UNSIGNED_BYTE, 32, buf);
    CHECK_GL_OK();
    px_t m = model[0];
    CHECK(near1(buf[0], m.r) && near1(buf[1], m.g) && near1(buf[2], m.b) && near1(buf[3], m.a));
    EXPECT_ERROR(GL_INVALID_OPERATION, glReadnPixels(0, 0, 4, 2, GL_RGBA, GL_UNSIGNED_BYTE, 31, buf));
    EXPECT_ERROR(GL_INVALID_OPERATION, glReadnPixels(0, 0, 4, 2, GL_RGBA, GL_UNSIGNED_BYTE, 0, buf));
    EXPECT_ERROR(GL_INVALID_ENUM, glReadnPixels(0, 0, 4, 2, 0x1234, GL_UNSIGNED_BYTE, 32, buf));
    reset_state();
}

TEST(clear_after_read_sequence) {
    /* Interleaving clears and readbacks keeps ordering: each readback sees the latest clear. */
    reset_state();
    for (int i = 0; i < 20; i++) {
        float v = (float)i / 19.0f;
        glClearColor(v, 1.0f - v, 0.5f, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        px_t p = {0};
        glReadPixels(i, i, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &p);
        if (!px_near(p, (px_t){unorm(v), unorm(1.0f - v), 128, 255})) { FAILF("iteration %d: got {%d,%d,%d,%d}", i, p.r, p.g, p.b, p.a); break; }
    }
    CHECK_GL_OK();
}
