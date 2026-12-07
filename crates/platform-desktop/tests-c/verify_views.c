/* Cross-format texture views on the real GPU (glTextureView of another format of the same view class: an alias group
 * of GPU textures kept in sync by bit copies). A reference model keeps the bytes of every level and layer of the
 * storage; writes through the parent and through views of several formats (glTexSubImage3D, glClearTexImage,
 * glCopyImageSubData, framebuffer clears with and without scissor) update the reference as a bit pattern, and every
 * read (parent, a full view, a view with level / layer offsets, a copy into a texture of the view format) must equal
 * the reference exactly. A random interleaving of writes and reads catches stale syncs. */
#include "check.h"

#define V_TEXTURE_2D_ARRAY 0x8C1A
#define V_FRAMEBUFFER 0x8D40
#define V_COLOR_ATTACHMENT0 0x8CE0
#define V_FRAMEBUFFER_COMPLETE 0x8CD5
#define V_COLOR 0x1800
#define V_SCISSOR_TEST 0x0C11
#define V_UNPACK_ALIGNMENT 0x0CF5
#define V_PACK_ALIGNMENT 0x0D05
#define V_HALF_FLOAT 0x140B
#define V_UINT_2_10_10_10_REV 0x8368
#define V_RG 0x8227
#define V_RG_INTEGER 0x8228
#define V_RED 0x1903
#define V_RGBA 0x1908
#define V_RED_INTEGER 0x8D94
#define V_RGBA_INTEGER 0x8D99

#define V_RGBA8 0x8058
#define V_R32UI 0x8236
#define V_RGBA8UI 0x8D7C
#define V_R32F 0x822E
#define V_RGB10_A2UI 0x906F
#define V_RGB10_A2 0x8059
#define V_RG16 0x822C
#define V_RGBA8I 0x8D8E
#define V_R32I 0x8235
#define V_RG16UI 0x823A
#define V_RG16F 0x822F
#define V_SRGB8_ALPHA8 0x8C43
#define V_RGBA16F 0x881A
#define V_RG32F 0x8230
#define V_RGBA16UI 0x8D76
#define V_RG32UI 0x823C
#define V_RGBA16 0x805B
#define V_RGBA16I 0x8D88
#define V_RGBA32F 0x8814
#define V_RGBA32UI 0x8D70
#define V_RGBA32I 0x8D82
#define V_RG32I 0x823B

void glTexStorage3D(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLsizei);
void glTexSubImage3D(GLenum, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLenum, GLenum, const void *);
void glTextureView(GLuint, GLenum, GLuint, GLenum, GLuint, GLuint, GLuint, GLuint);
void glClearTexImage(GLuint, GLint, GLenum, GLenum, const void *);
void glGenFramebuffers(GLsizei, GLuint *);
void glBindFramebuffer(GLenum, GLuint);
void glDeleteFramebuffers(GLsizei, const GLuint *);
void glFramebufferTextureLayer(GLenum, GLenum, GLuint, GLint, GLint);
GLenum glCheckFramebufferStatus(GLenum);
void glClearBufferuiv(GLenum, GLint, const GLuint *);
void glClearBufferiv(GLenum, GLint, const GLint *);
void glClearBufferfv(GLenum, GLint, const GLfloat *);

/* ---- formats ------------------------------------------------------------------------------------------------- */
enum { K_NONE, K_UI, K_I, K_F, K_UNORM };
typedef struct {
    const char *name;
    GLenum ifmt, format, type;
    int bpt;
    int kind;
    int comps;
    int bits[4]; /* unorm / integer component bit widths for the framebuffer clear encodings */
} fmt_t;

enum { F_RGBA8, F_R32UI, F_RGBA8UI, F_R32F, F_RGB10_A2UI, F_RG16, F_RGBA8I, F_R32I, F_RG16UI, F_RG16F, F_SRGB, F_RGB10_A2,
       F_RGBA16F, F_RG32F, F_RGBA16UI, F_RG32UI, F_RGBA16, F_RGBA16I, F_RGBA32F, F_RGBA32UI, F_RGBA32I, F_RG32I, F_COUNT };

static const fmt_t FMTS[F_COUNT] = {
    [F_RGBA8] = {"RGBA8", V_RGBA8, V_RGBA, GL_UNSIGNED_BYTE, 4, K_UNORM, 4, {8, 8, 8, 8}},
    [F_R32UI] = {"R32UI", V_R32UI, V_RED_INTEGER, GL_UNSIGNED_INT, 4, K_UI, 1, {32, 0, 0, 0}},
    [F_RGBA8UI] = {"RGBA8UI", V_RGBA8UI, V_RGBA_INTEGER, GL_UNSIGNED_BYTE, 4, K_UI, 4, {8, 8, 8, 8}},
    [F_R32F] = {"R32F", V_R32F, V_RED, GL_FLOAT, 4, K_F, 1, {32, 0, 0, 0}},
    [F_RGB10_A2UI] = {"RGB10_A2UI", V_RGB10_A2UI, V_RGBA_INTEGER, V_UINT_2_10_10_10_REV, 4, K_UI, 4, {10, 10, 10, 2}},
    [F_RG16] = {"RG16", V_RG16, V_RG, GL_UNSIGNED_SHORT, 4, K_UNORM, 2, {16, 16, 0, 0}},
    [F_RGBA8I] = {"RGBA8I", V_RGBA8I, V_RGBA_INTEGER, GL_BYTE, 4, K_I, 4, {8, 8, 8, 8}},
    [F_R32I] = {"R32I", V_R32I, V_RED_INTEGER, GL_INT, 4, K_I, 1, {32, 0, 0, 0}},
    [F_RG16UI] = {"RG16UI", V_RG16UI, V_RG_INTEGER, GL_UNSIGNED_SHORT, 4, K_UI, 2, {16, 16, 0, 0}},
    [F_RG16F] = {"RG16F", V_RG16F, V_RG, V_HALF_FLOAT, 4, K_NONE, 2, {16, 16, 0, 0}},
    [F_SRGB] = {"SRGB8_ALPHA8", V_SRGB8_ALPHA8, V_RGBA, GL_UNSIGNED_BYTE, 4, K_UNORM, 4, {8, 8, 8, 8}},
    [F_RGB10_A2] = {"RGB10_A2", V_RGB10_A2, V_RGBA, V_UINT_2_10_10_10_REV, 4, K_UNORM, 4, {10, 10, 10, 2}},
    [F_RGBA16F] = {"RGBA16F", V_RGBA16F, V_RGBA, V_HALF_FLOAT, 8, K_NONE, 4, {16, 16, 16, 16}},
    [F_RG32F] = {"RG32F", V_RG32F, V_RG, GL_FLOAT, 8, K_F, 2, {32, 32, 0, 0}},
    [F_RGBA16UI] = {"RGBA16UI", V_RGBA16UI, V_RGBA_INTEGER, GL_UNSIGNED_SHORT, 8, K_UI, 4, {16, 16, 16, 16}},
    [F_RG32UI] = {"RG32UI", V_RG32UI, V_RG_INTEGER, GL_UNSIGNED_INT, 8, K_UI, 2, {32, 32, 0, 0}},
    [F_RGBA16] = {"RGBA16", V_RGBA16, V_RGBA, GL_UNSIGNED_SHORT, 8, K_UNORM, 4, {16, 16, 16, 16}},
    [F_RGBA16I] = {"RGBA16I", V_RGBA16I, V_RGBA_INTEGER, GL_SHORT, 8, K_I, 4, {16, 16, 16, 16}},
    [F_RGBA32F] = {"RGBA32F", V_RGBA32F, V_RGBA, GL_FLOAT, 16, K_F, 4, {32, 32, 32, 32}},
    [F_RGBA32UI] = {"RGBA32UI", V_RGBA32UI, V_RGBA_INTEGER, GL_UNSIGNED_INT, 16, K_UI, 4, {32, 32, 32, 32}},
    [F_RGBA32I] = {"RGBA32I", V_RGBA32I, V_RGBA_INTEGER, GL_INT, 16, K_I, 4, {32, 32, 32, 32}},
    [F_RG32I] = {"RG32I", V_RG32I, V_RG_INTEGER, GL_INT, 8, K_I, 2, {32, 32, 0, 0}},
};

/* ---- random -------------------------------------------------------------------------------------------------- */
static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (uint32_t)(rng_state >> 16);
}

/* Random texel bytes without float / half NaN or Inf patterns (bits 14 and 30 of every 32-bit word cleared). */
static void rnd_bytes(uint8_t *p, size_t n) {
    for (size_t i = 0; i + 4 <= n; i += 4) {
        uint32_t w = rnd() & ~((1u << 14) | (1u << 30));
        memcpy(p + i, &w, 4);
    }
}

/* ---- the storage model --------------------------------------------------------------------------------------- */
#define SZ 16
#define LEVELS 3
#define LAYERS 3

typedef struct {
    int pf, vf; /* parent and view format indices */
    GLuint parent, va, vb; /* va: all levels and layers; vb: levels 1-2, layers 1-2 */
    uint8_t *ref[LEVELS];
    int bpt;
    const char *scen;
    int mismatches;
} cs_t;

static int lw(int l) { return SZ >> l; }
static size_t level_bytes(const cs_t *c, int l) { return (size_t)lw(l) * lw(l) * LAYERS * c->bpt; }
static size_t texel_off(const cs_t *c, int l, int z, int y, int x) { return (((size_t)z * lw(l) + y) * lw(l) + x) * c->bpt; }

static void fail_at(cs_t *c, const char *what, int l, size_t off, uint8_t got, uint8_t want) {
    c->mismatches++;
    int w = lw(l), bpt = c->bpt;
    size_t t = off / bpt;
    int x = (int)(t % w), y = (int)((t / w) % w), z = (int)(t / ((size_t)w * w));
    FAILF("[%s %s->%s] %s: level %d layer %d texel (%d,%d) byte %d is 0x%02x, expected 0x%02x", c->scen, FMTS[c->pf].name,
          FMTS[c->vf].name, what, l, z, x, y, (int)(off % bpt), got, want);
}

/* Compares `got` (one level of the parent's layers `lz..lz+n-1`, `n` layers) with the reference. */
static int compare_level(cs_t *c, const char *what, const uint8_t *got, int l, int z0, int n) {
    size_t layer = (size_t)lw(l) * lw(l) * c->bpt;
    const uint8_t *want = c->ref[l] + layer * z0;
    for (size_t i = 0; i < layer * n; i++)
        if (got[i] != want[i]) {
            fail_at(c, what, l, i + layer * z0, got[i], want[i]);
            return 0;
        }
    return 1;
}

static void read_tex(GLuint tex, int fi, int level, uint8_t *out) {
    glBindTexture(V_TEXTURE_2D_ARRAY, tex);
    glGetTexImage(V_TEXTURE_2D_ARRAY, level, FMTS[fi].format, FMTS[fi].type, out);
}

/* Reads the parent, view A (all) and view B (offset), each in its own format, and compares them with the model. */
static void verify(cs_t *c, const char *tag) {
    uint8_t *buf = malloc(level_bytes(c, 0));
    char what[64];
    for (int l = 0; l < LEVELS; l++) {
        snprintf(what, sizeof what, "%s parent", tag);
        read_tex(c->parent, c->pf, l, buf);
        compare_level(c, what, buf, l, 0, LAYERS);
        snprintf(what, sizeof what, "%s viewA", tag);
        read_tex(c->va, c->vf, l, buf);
        compare_level(c, what, buf, l, 0, LAYERS);
    }
    for (int l = 0; l < 2; l++) {
        snprintf(what, sizeof what, "%s viewB", tag);
        read_tex(c->vb, c->vf, l, buf);
        compare_level(c, what, buf, l + 1, 1, 2);
    }
    free(buf);
}

/* Writes a sub-rectangle `region` of level `l`, layers z0..z0+n-1 with random data through texture `tex` (format fi,
 * `lbase`/`zbase`: level / layer offsets of the texture relative to the parent) and updates the model. */
static void write_rect(cs_t *c, GLuint tex, int fi, int lbase, int zbase, int l, int x, int y, int w, int h, int z0, int n) {
    size_t bytes = (size_t)w * h * n * c->bpt;
    uint8_t *d = malloc(bytes);
    rnd_bytes(d, bytes);
    glBindTexture(V_TEXTURE_2D_ARRAY, tex);
    glTexSubImage3D(V_TEXTURE_2D_ARRAY, l, x, y, z0, w, h, n, FMTS[fi].format, FMTS[fi].type, d);
    int pl = l + lbase;
    for (int z = 0; z < n; z++)
        for (int yy = 0; yy < h; yy++)
            memcpy(c->ref[pl] + texel_off(c, pl, z + z0 + zbase, y + yy, x), d + (((size_t)z * h + yy) * w) * c->bpt, (size_t)w * c->bpt);
    free(d);
}

static void clear_level_tex(cs_t *c, GLuint tex, int fi, int lbase, int zbase, int zcount, int l) {
    uint8_t texel[16];
    rnd_bytes(texel, 16);
    glClearTexImage(tex, l, FMTS[fi].format, FMTS[fi].type, texel);
    int pl = l + lbase;
    for (int z = 0; z < zcount; z++)
        for (int y = 0; y < lw(pl); y++)
            for (int x = 0; x < lw(pl); x++) memcpy(c->ref[pl] + texel_off(c, pl, z + zbase, y, x), texel, c->bpt);
}

/* Encodes a clear colour `v` (uint / int / float / unorm 0-1 values) as the texel bytes of format fi. */
static void encode_clear(const fmt_t *f, const uint32_t v[4], uint8_t *out) {
    memset(out, 0, 16);
    if (f->ifmt == V_RGB10_A2UI || f->ifmt == V_RGB10_A2) {
        uint32_t w = 0, sh = 0;
        for (int i = 0; i < 4; i++) {
            uint32_t m = (1u << f->bits[i]) - 1;
            w |= (v[i] & m) << sh;
            sh += f->bits[i];
        }
        memcpy(out, &w, 4);
        return;
    }
    int bytes = f->bits[0] / 8;
    for (int i = 0; i < f->comps; i++) memcpy(out + i * bytes, &v[i], bytes); /* little endian: the low bytes */
}

/* A framebuffer clear of layer `z` of level `l` of `tex` (a texture of format fi; lbase / zbase: offsets from the
 * parent), optionally scissored to (sx, sy, sw, sh). Updates the model. */
static void fbo_clear(cs_t *c, GLuint tex, int fi, int lbase, int zbase, int l, int z, int scissored) {
    const fmt_t *f = &FMTS[fi];
    if (f->kind == K_NONE) return;
    GLuint fb;
    glGenFramebuffers(1, &fb);
    glBindFramebuffer(V_FRAMEBUFFER, fb);
    glFramebufferTextureLayer(V_FRAMEBUFFER, V_COLOR_ATTACHMENT0, tex, l, z);
    if (glCheckFramebufferStatus(V_FRAMEBUFFER) != V_FRAMEBUFFER_COMPLETE) {
        FAILF("[%s %s] framebuffer incomplete", c->scen, f->name);
        glBindFramebuffer(V_FRAMEBUFFER, 0);
        glDeleteFramebuffers(1, &fb);
        return;
    }
    uint32_t v[4];
    for (int i = 0; i < 4; i++) {
        v[i] = rnd();
        if (f->bits[i] > 0 && f->bits[i] < 32) v[i] &= (1u << f->bits[i]) - 1;
        if (f->kind == K_I && f->bits[i] < 32 && f->bits[i] > 0 && (v[i] >> (f->bits[i] - 1)) & 1) v[i] |= ~((1u << f->bits[i]) - 1);
    }
    uint32_t enc_v[4];
    memcpy(enc_v, v, sizeof v);
    GLfloat fv[4];
    if (f->kind == K_F) {
        for (int i = 0; i < 4; i++) {
            fv[i] = (float)((int)(v[i] % 2001) - 1000) / 8.0f;
            memcpy(&enc_v[i], &fv[i], 4);
        }
    } else if (f->kind == K_UNORM) {
        for (int i = 0; i < 4; i++) {
            enc_v[i] = (v[i] & 1) ? (f->bits[i] >= 32 ? 0xffffffffu : (1u << f->bits[i]) - 1) : 0;
            fv[i] = (v[i] & 1) ? 1.0f : 0.0f;
        }
    }
    int sx = 1, sy = 2, sw = lw(l + lbase) - 3, sh = lw(l + lbase) / 2;
    if (scissored) {
        glEnable(V_SCISSOR_TEST);
        glScissor(sx, sy, sw, sh);
    }
    if (f->kind == K_UI) glClearBufferuiv(V_COLOR, 0, v);
    else if (f->kind == K_I) glClearBufferiv(V_COLOR, 0, (const GLint *)v);
    else glClearBufferfv(V_COLOR, 0, fv);
    if (scissored) glDisable(V_SCISSOR_TEST);
    glBindFramebuffer(V_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fb);
    uint8_t texel[16];
    encode_clear(f, f->kind == K_I ? v : enc_v, texel);
    int pl = l + lbase;
    for (int y = 0; y < lw(pl); y++)
        for (int x = 0; x < lw(pl); x++) {
            if (scissored && (x < sx || x >= sx + sw || y < sy || y >= sy + sh)) continue;
            memcpy(c->ref[pl] + texel_off(c, pl, z + zbase, y, x), texel, c->bpt);
        }
}

static void setup(cs_t *c, int pf, int vf) {
    memset(c, 0, sizeof *c);
    c->pf = pf;
    c->vf = vf;
    c->bpt = FMTS[pf].bpt;
    for (int l = 0; l < LEVELS; l++) c->ref[l] = calloc(1, level_bytes(c, l));
    glPixelStorei(V_UNPACK_ALIGNMENT, 1);
    glPixelStorei(V_PACK_ALIGNMENT, 1);
    glGenTextures(1, &c->parent);
    glBindTexture(V_TEXTURE_2D_ARRAY, c->parent);
    glTexStorage3D(V_TEXTURE_2D_ARRAY, LEVELS, FMTS[pf].ifmt, SZ, SZ, LAYERS);
    glGenTextures(1, &c->va);
    glGenTextures(1, &c->vb);
    glTextureView(c->va, V_TEXTURE_2D_ARRAY, c->parent, FMTS[vf].ifmt, 0, LEVELS, 0, LAYERS);
    glTextureView(c->vb, V_TEXTURE_2D_ARRAY, c->parent, FMTS[vf].ifmt, 1, 2, 1, 2);
}

static void teardown(cs_t *c) {
    glDeleteTextures(1, &c->va);
    glDeleteTextures(1, &c->vb);
    glDeleteTextures(1, &c->parent);
    for (int l = 0; l < LEVELS; l++) free(c->ref[l]);
    glBindFramebuffer(V_FRAMEBUFFER, 0);
}

static void fill_parent(cs_t *c) {
    for (int l = 0; l < LEVELS; l++) write_rect(c, c->parent, c->pf, 0, 0, l, 0, 0, lw(l), lw(l), 0, LAYERS);
}

static void run_pair(int pf, int vf) {
    cs_t c;
    setup(&c, pf, vf);
    CHECK_GL_OK();

    c.scen = "s1 parent write";
    fill_parent(&c);
    verify(&c, "after parent write");

    c.scen = "s2 view write";
    write_rect(&c, c.vb, vf, 1, 1, 0, 2, 1, 4, 3, 0, 2); /* view B level 0 = parent level 1, layers 1-2 */
    write_rect(&c, c.vb, vf, 1, 1, 1, 0, 1, 2, 3, 1, 1);
    write_rect(&c, c.va, vf, 0, 0, 0, 3, 5, 9, 7, 0, 3);
    verify(&c, "after view writes");

    c.scen = "s3 view clear";
    clear_level_tex(&c, c.va, vf, 0, 0, LAYERS, 2);
    clear_level_tex(&c, c.vb, vf, 1, 1, 2, 0);
    verify(&c, "after view clears");
    write_rect(&c, c.parent, pf, 0, 0, 2, 1, 0, 1, 1, 1, 1); /* a parent write after view writes (stale-sync check) */
    verify(&c, "after parent write 2");

    c.scen = "s4 copy image";
    {
        GLuint src, dst;
        glGenTextures(1, &src);
        glBindTexture(V_TEXTURE_2D_ARRAY, src);
        glTexStorage3D(V_TEXTURE_2D_ARRAY, 1, FMTS[vf].ifmt, 8, 8, 2);
        size_t n = (size_t)8 * 8 * 2 * c.bpt;
        uint8_t *d = malloc(n);
        rnd_bytes(d, n);
        glTexSubImage3D(V_TEXTURE_2D_ARRAY, 0, 0, 0, 0, 8, 8, 2, FMTS[vf].format, FMTS[vf].type, d);
        /* into view A (level 1 = parent level 1, layers 1..2) */
        glCopyImageSubData(src, V_TEXTURE_2D_ARRAY, 0, 1, 2, 0, c.va, V_TEXTURE_2D_ARRAY, 1, 3, 2, 1, 4, 3, 2);
        for (int z = 0; z < 2; z++)
            for (int y = 0; y < 3; y++)
                memcpy(c.ref[1] + texel_off(&c, 1, 1 + z, 2 + y, 3), d + (((size_t)z * 8 + 2 + y) * 8 + 1) * c.bpt, (size_t)4 * c.bpt);
        /* into view B (level 0 = parent level 1, layer 0 = parent layer 1) */
        glCopyImageSubData(src, V_TEXTURE_2D_ARRAY, 0, 0, 0, 1, c.vb, V_TEXTURE_2D_ARRAY, 0, 1, 1, 0, 6, 6, 1);
        for (int y = 0; y < 6; y++)
            memcpy(c.ref[1] + texel_off(&c, 1, 1, 1 + y, 1), d + (((size_t)1 * 8 + y) * 8 + 0) * c.bpt, (size_t)6 * c.bpt);
        free(d);
        CHECK_GL_OK();
        verify(&c, "after copy into views");
        /* out of the parent into a texture of the view format, and out of view B */
        glGenTextures(1, &dst);
        glBindTexture(V_TEXTURE_2D_ARRAY, dst);
        glTexStorage3D(V_TEXTURE_2D_ARRAY, 1, FMTS[vf].ifmt, 16, 16, 3);
        glCopyImageSubData(c.parent, V_TEXTURE_2D_ARRAY, 0, 0, 0, 0, dst, V_TEXTURE_2D_ARRAY, 0, 0, 0, 0, 16, 16, 3);
        CHECK_GL_OK();
        uint8_t *buf = malloc(level_bytes(&c, 0));
        read_tex(dst, vf, 0, buf);
        compare_level(&c, "parent -> view-format texture", buf, 0, 0, LAYERS);
        glCopyImageSubData(c.vb, V_TEXTURE_2D_ARRAY, 1, 0, 0, 0, dst, V_TEXTURE_2D_ARRAY, 0, 0, 0, 0, 4, 4, 2);
        read_tex(dst, vf, 0, buf);
        for (int z = 0; z < 2; z++)
            for (int y = 0; y < 4; y++)
                if (memcmp(buf + texel_off(&c, 0, z, y, 0) - 0, c.ref[2] + texel_off(&c, 2, 1 + z, y, 0), (size_t)4 * c.bpt)) {
                    FAILF("[s4] view B -> texture mismatch at z %d y %d", z, y);
                    z = 2;
                    break;
                }
        free(buf);
        glDeleteTextures(1, &src);
        glDeleteTextures(1, &dst);
    }

    c.scen = "s5 framebuffer clear";
    if (FMTS[vf].kind != K_NONE) {
        fbo_clear(&c, c.va, vf, 0, 0, 0, 1, 0);
        verify(&c, "after fbo clear of view A");
        fbo_clear(&c, c.vb, vf, 1, 1, 0, 1, 1); /* scissored: the rest keeps the old texels */
        verify(&c, "after scissored fbo clear of view B");
        fbo_clear(&c, c.va, vf, 0, 0, 2, 0, 1);
        CHECK_GL_OK();
        write_rect(&c, c.parent, pf, 0, 0, 2, 0, 0, 4, 4, 0, 1);
        verify(&c, "after parent write following fbo clears");
    }

    c.scen = "s6 interleave";
    for (int i = 0; i < 48; i++) {
        int op = rnd() % 8;
        int l = rnd() % 2; /* a level small enough for every view */
        char tag[32];
        snprintf(tag, sizeof tag, "op %d (kind %d)", i, op);
        int w = lw(l + 1), x = rnd() % (w - 1), y = rnd() % (w - 1);
        int rw = 1 + rnd() % (w - x), rh = 1 + rnd() % (w - y);
        switch (op) {
        case 0: write_rect(&c, c.parent, pf, 0, 0, l + 1, x, y, rw, rh, rnd() % 2, 1 + rnd() % 2 ? 1 : 1); break;
        case 1: write_rect(&c, c.va, vf, 0, 0, l + 1, x, y, rw, rh, rnd() % 3, 1); break;
        case 2: write_rect(&c, c.vb, vf, 1, 1, l, x, y, rw, rh, rnd() % 2, 1); break;
        case 3: clear_level_tex(&c, c.vb, vf, 1, 1, 2, 1); break;
        case 4: if (FMTS[vf].kind != K_NONE) fbo_clear(&c, c.vb, vf, 1, 1, l, rnd() % 2, rnd() % 2); break;
        case 5: if (FMTS[pf].kind != K_NONE) fbo_clear(&c, c.parent, pf, 0, 0, l + 1, rnd() % 3, rnd() % 2); break;
        default: break;
        }
        if (op >= 6 || (rnd() & 1)) {
            if (op == 6 || (op < 6 && (rnd() & 1))) verify(&c, tag);
            else {
                /* read just one level through a random object */
                uint8_t *buf = malloc(level_bytes(&c, 0));
                int which = rnd() % 3;
                if (which == 0) { read_tex(c.parent, pf, 1, buf); compare_level(&c, tag, buf, 1, 0, LAYERS); }
                else if (which == 1) { read_tex(c.va, vf, 2, buf); compare_level(&c, tag, buf, 2, 0, LAYERS); }
                else { read_tex(c.vb, vf, 0, buf); compare_level(&c, tag, buf, 1, 1, 2); }
                free(buf);
            }
        }
        if (c.mismatches > 6) break;
    }
    verify(&c, "final");
    CHECK_GL_OK();
    teardown(&c);
    while (glGetError() != GL_NO_ERROR) {}
}

#define PAIR(nm, p, v) TEST(nm) { run_pair(p, v); }

PAIR(rgba8_as_r32ui, F_RGBA8, F_R32UI)
PAIR(rgba8_as_rgba8ui, F_RGBA8, F_RGBA8UI)
PAIR(rgba8_as_r32f, F_RGBA8, F_R32F)
PAIR(rgba8_as_rgb10a2ui, F_RGBA8, F_RGB10_A2UI)
PAIR(rgba8_as_rg16, F_RGBA8, F_RG16)
PAIR(rgba8_as_rgba8i, F_RGBA8, F_RGBA8I)
PAIR(rgba8_as_r32i, F_RGBA8, F_R32I)
PAIR(rgba8_as_rg16ui, F_RGBA8, F_RG16UI)
PAIR(rgba8_as_rg16f, F_RGBA8, F_RG16F)
PAIR(rgba8_as_rgb10a2, F_RGBA8, F_RGB10_A2)
PAIR(rgba8_as_srgb8a8, F_RGBA8, F_SRGB)
PAIR(r32ui_as_rgba8, F_R32UI, F_RGBA8)
PAIR(r32ui_as_r32f, F_R32UI, F_R32F)
PAIR(r32f_as_r32ui, F_R32F, F_R32UI)
PAIR(rg16_as_r32f, F_RG16, F_R32F)
PAIR(rg16_as_r32ui, F_RG16, F_R32UI)
PAIR(rg16f_as_rg16ui, F_RG16F, F_RG16UI)
PAIR(rgba16f_as_rg32f, F_RGBA16F, F_RG32F)
PAIR(rgba16f_as_rgba16ui, F_RGBA16F, F_RGBA16UI)
PAIR(rgba16f_as_rg32ui, F_RGBA16F, F_RG32UI)
PAIR(rgba16f_as_rgba16, F_RGBA16F, F_RGBA16)
PAIR(rg32f_as_rgba16i, F_RG32F, F_RGBA16I)
PAIR(rgba16ui_as_rg32i, F_RGBA16UI, F_RG32I)
PAIR(rgba32f_as_rgba32ui, F_RGBA32F, F_RGBA32UI)
PAIR(rgba32ui_as_rgba32i, F_RGBA32UI, F_RGBA32I)
PAIR(rgba32ui_as_rgba32f, F_RGBA32UI, F_RGBA32F)
PAIR(rgb10a2ui_as_r32ui, F_RGB10_A2UI, F_R32UI)

/* A same-format view and an sRGB pair (WebGPU view reinterpretation, no alias group) keep working with the others. */
TEST(two_views_of_different_formats_share_the_storage) {
    cs_t c;
    setup(&c, F_RGBA8, F_R32UI);
    GLuint vf2;
    glGenTextures(1, &vf2);
    glTextureView(vf2, V_TEXTURE_2D_ARRAY, c.parent, V_RGBA8UI, 0, LEVELS, 0, LAYERS);
    GLuint vf3;
    glGenTextures(1, &vf3);
    glTextureView(vf3, V_TEXTURE_2D_ARRAY, c.vb, V_R32F, 0, 2, 0, 2); /* a view of a view: another format */
    CHECK_GL_OK();
    c.scen = "multi";
    fill_parent(&c);
    verify(&c, "p");
    write_rect(&c, vf2, F_RGBA8UI, 0, 0, 1, 0, 0, 8, 8, 0, 3);
    verify(&c, "after RGBA8UI write");
    uint8_t *buf = malloc(level_bytes(&c, 0));
    read_tex(vf3, F_R32F, 0, buf);
    compare_level(&c, "view-of-view R32F level 0", buf, 1, 1, 2);
    write_rect(&c, vf3, F_R32F, 1, 1, 1, 1, 1, 2, 2, 0, 2);
    verify(&c, "after view-of-view write");
    read_tex(vf2, F_RGBA8UI, 2, buf);
    compare_level(&c, "RGBA8UI view level 2", buf, 2, 0, LAYERS);
    free(buf);
    glDeleteTextures(1, &vf2);
    glDeleteTextures(1, &vf3);
    teardown(&c);
    while (glGetError() != GL_NO_ERROR) {}
}

/* ---- compressed-class views (BC1 <-> RGTC1 <-> sRGB DXT1, BC2 / BC3 / BC5 / BC6H / BC7 of the 128-bit class) ------- */
#define V_BC1_RGBA 0x83F1
#define V_BC1_SRGB_ALPHA 0x8C4D
#define V_BC2_RGBA 0x83F2
#define V_BC3_RGBA 0x83F3
#define V_RGTC1 0x8DBB
#define V_RGTC2 0x8DBD
#define V_BC6H_UF 0x8E8F
#define V_BC7 0x8E8C
#define V_BC7_SRGB 0x8E8D

void glCompressedTexSubImage3D(GLenum, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLenum, GLsizei, const void *);
void glGetCompressedTexImage(GLenum, GLint, void *);

typedef struct {
    GLenum pf, vf;
    int bb; /* block bytes */
    GLuint parent, va, vb;
    uint8_t *ref[LEVELS];
    const char *scen;
    int mismatches;
} cc_t;

static int cbw(int l) { int w = (SZ >> l) / 4; return w ? w : 1; }
static size_t cl_bytes(const cc_t *c, int l) { return (size_t)cbw(l) * cbw(l) * LAYERS * c->bb; }
static size_t cl_off(const cc_t *c, int l, int z, int y, int x) { return (((size_t)z * cbw(l) + y) * cbw(l) + x) * c->bb; }

static void cc_read_compare(cc_t *c, const char *tag, GLuint tex, int level, int plevel, int z0, int n) {
    uint8_t *buf = malloc(cl_bytes(c, 0));
    glBindTexture(V_TEXTURE_2D_ARRAY, tex);
    glGetCompressedTexImage(V_TEXTURE_2D_ARRAY, level, buf);
    size_t layer = (size_t)cbw(plevel) * cbw(plevel) * c->bb;
    const uint8_t *want = c->ref[plevel] + layer * z0;
    for (size_t i = 0; i < layer * n; i++)
        if (buf[i] != want[i]) {
            c->mismatches++;
            FAILF("[%s %s] 0x%x->0x%x: level %d (parent level %d) byte offset %zu (layer %zu, block %zu byte %zu) is 0x%02x, expected 0x%02x",
                  c->scen, tag, c->pf, c->vf, level, plevel, i, i / layer + z0, (i % layer) / c->bb, i % c->bb, buf[i], want[i]);
            break;
        }
    free(buf);
}

static void cc_verify(cc_t *c, const char *tag) {
    for (int l = 0; l < LEVELS; l++) {
        cc_read_compare(c, tag, c->parent, l, l, 0, LAYERS);
        cc_read_compare(c, tag, c->va, l, l, 0, LAYERS);
    }
    for (int l = 0; l < 2; l++) cc_read_compare(c, tag, c->vb, l, l + 1, 1, 2);
}

/* Writes a block rectangle (bx, by, bw, bh) of layers z0..z0+n-1 of level l of `tex` (offsets lbase / zbase). */
static void cc_write(cc_t *c, GLuint tex, GLenum fmt, int lbase, int zbase, int l, int bx, int by, int bw, int bh, int z0, int n) {
    size_t bytes = (size_t)bw * bh * n * c->bb;
    uint8_t *d = malloc(bytes);
    rnd_bytes(d, bytes);
    glBindTexture(V_TEXTURE_2D_ARRAY, tex);
    glCompressedTexSubImage3D(V_TEXTURE_2D_ARRAY, l, bx * 4, by * 4, z0, bw * 4, bh * 4, n, fmt, (GLsizei)bytes, d);
    CHECK_GL_OK();
    int pl = l + lbase;
    for (int z = 0; z < n; z++)
        for (int y = 0; y < bh; y++)
            memcpy(c->ref[pl] + cl_off(c, pl, z + z0 + zbase, by + y, bx), d + (((size_t)z * bh + y) * bw) * c->bb, (size_t)bw * c->bb);
    free(d);
}

static void run_cpair(GLenum pf, GLenum vf, int bb) {
    cc_t c;
    memset(&c, 0, sizeof c);
    c.pf = pf;
    c.vf = vf;
    c.bb = bb;
    for (int l = 0; l < LEVELS; l++) c.ref[l] = calloc(1, cl_bytes(&c, l));
    glPixelStorei(V_UNPACK_ALIGNMENT, 1);
    glPixelStorei(V_PACK_ALIGNMENT, 1);
    glGenTextures(1, &c.parent);
    glBindTexture(V_TEXTURE_2D_ARRAY, c.parent);
    glTexStorage3D(V_TEXTURE_2D_ARRAY, LEVELS, pf, SZ, SZ, LAYERS);
    glGenTextures(1, &c.va);
    glGenTextures(1, &c.vb);
    glTextureView(c.va, V_TEXTURE_2D_ARRAY, c.parent, vf, 0, LEVELS, 0, LAYERS);
    glTextureView(c.vb, V_TEXTURE_2D_ARRAY, c.parent, vf, 1, 2, 1, 2);
    CHECK_GL_OK();
    c.scen = "c1 parent write";
    for (int l = 0; l < LEVELS; l++) cc_write(&c, c.parent, pf, 0, 0, l, 0, 0, cbw(l), cbw(l), 0, LAYERS);
    cc_verify(&c, "after parent write");
    c.scen = "c2 view write";
    cc_write(&c, c.vb, vf, 1, 1, 0, 1, 0, 1, 2, 0, 2); /* view B level 0 = parent level 1 (2x2 blocks), layers 1-2 */
    cc_write(&c, c.va, vf, 0, 0, 0, 1, 1, 3, 2, 0, 3);
    cc_write(&c, c.va, vf, 0, 0, 2, 0, 0, 1, 1, 2, 1);
    cc_verify(&c, "after view writes");
    cc_write(&c, c.parent, pf, 0, 0, 1, 0, 1, 2, 1, 0, 3);
    cc_verify(&c, "after parent write 2");
    c.scen = "c3 copy image";
    {
        GLuint src;
        glGenTextures(1, &src);
        glBindTexture(V_TEXTURE_2D_ARRAY, src);
        glTexStorage3D(V_TEXTURE_2D_ARRAY, 1, vf, 8, 8, 2);
        size_t n = (size_t)2 * 2 * 2 * bb;
        uint8_t *d = malloc(n);
        rnd_bytes(d, n);
        glCompressedTexSubImage3D(V_TEXTURE_2D_ARRAY, 0, 0, 0, 0, 8, 8, 2, vf, (GLsizei)n, d);
        /* whole 8x8 images into view A level 1 (parent level 1), layers 1..2 */
        glCopyImageSubData(src, V_TEXTURE_2D_ARRAY, 0, 0, 0, 0, c.va, V_TEXTURE_2D_ARRAY, 1, 0, 0, 1, 8, 8, 2);
        memcpy(c.ref[1] + cl_off(&c, 1, 1, 0, 0), d, n);
        CHECK_GL_OK();
        cc_verify(&c, "after copy into view");
        free(d);
        glDeleteTextures(1, &src);
    }
    c.scen = "c4 interleave";
    for (int i = 0; i < 30; i++) {
        int op = rnd() % 4, l = rnd() % 2;
        int w = cbw(l + 1);
        char tag[24];
        snprintf(tag, sizeof tag, "op %d (%d)", i, op);
        switch (op) {
        case 0: cc_write(&c, c.parent, pf, 0, 0, l + 1, 0, rnd() % w, w, 1, rnd() % 3, 1); break;
        case 1: cc_write(&c, c.va, vf, 0, 0, l + 1, rnd() % w, 0, 1, w, rnd() % 3, 1); break;
        case 2: cc_write(&c, c.vb, vf, 1, 1, l, 0, 0, w, w, rnd() % 2, 1); break;
        default: break;
        }
        if (op == 3 || (rnd() & 1)) {
            int which = rnd() % 3;
            if (which == 0) cc_read_compare(&c, tag, c.parent, 1, 1, 0, LAYERS);
            else if (which == 1) cc_read_compare(&c, tag, c.va, 2, 2, 0, LAYERS);
            else cc_read_compare(&c, tag, c.vb, 0, 1, 1, 2);
        }
        if (c.mismatches > 6) break;
    }
    cc_verify(&c, "final");
    CHECK_GL_OK();
    glDeleteTextures(1, &c.va);
    glDeleteTextures(1, &c.vb);
    glDeleteTextures(1, &c.parent);
    for (int l = 0; l < LEVELS; l++) free(c.ref[l]);
    while (glGetError() != GL_NO_ERROR) {}
}

#define CPAIR(nm, p, v, b) TEST(nm) { run_cpair(p, v, b); }
CPAIR(c_rgtc1_as_signed, V_RGTC1, 0x8DBC, 8)
CPAIR(c_signed_rgtc1_as_rgtc1, 0x8DBC, V_RGTC1, 8)
CPAIR(c_rgtc2_as_signed, V_RGTC2, 0x8DBE, 16)
CPAIR(c_bc6h_u_as_signed, V_BC6H_UF, 0x8E8E, 16)
CPAIR(c_bc6h_signed_as_u, 0x8E8E, V_BC6H_UF, 16)
CPAIR(c_bc1_rgba_as_srgb, V_BC1_RGBA, V_BC1_SRGB_ALPHA, 8)
CPAIR(c_bc1_rgb_as_srgb, 0x83F0, 0x8C4C, 8)
CPAIR(c_bc2_as_srgb, V_BC2_RGBA, 0x8C4E, 16)
CPAIR(c_bc3_as_srgb, V_BC3_RGBA, 0x8C4F, 16)
CPAIR(c_bc7_as_srgb, V_BC7, V_BC7_SRGB, 16)
CPAIR(c_bc7_srgb_as_bc7, V_BC7_SRGB, V_BC7, 16)

/* A compressed texture cannot be viewed as an uncompressed format (nor the reverse): INVALID_OPERATION. */
TEST(compressed_view_of_uncompressed_is_rejected) {
    GLuint t, v;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexStorage2D(GL_TEXTURE_2D, 1, V_BC1_RGBA, 16, 16);
    glGenTextures(1, &v);
    EXPECT_ERROR(GL_INVALID_OPERATION, glTextureView(v, GL_TEXTURE_2D, t, V_RG32UI, 0, 1, 0, 1));
    glDeleteTextures(1, &v);
    glDeleteTextures(1, &t);
}

/* Other combinations are different view classes: INVALID_OPERATION. */
TEST(compressed_view_of_other_class_is_rejected) {
    GLuint t, v;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexStorage2D(GL_TEXTURE_2D, 1, V_BC1_RGBA, 16, 16);
    glGenTextures(1, &v);
    EXPECT_ERROR(GL_INVALID_OPERATION, glTextureView(v, GL_TEXTURE_2D, t, V_RGTC1, 0, 1, 0, 1));
    glGenTextures(1, &v);
    EXPECT_ERROR(GL_INVALID_OPERATION, glTextureView(v, GL_TEXTURE_2D, t, 0x83F0, 0, 1, 0, 1));
    glDeleteTextures(1, &t);
}
