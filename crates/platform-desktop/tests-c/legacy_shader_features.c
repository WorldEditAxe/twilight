/* The legacy fixed-function extensions that change the generated shaders or the vertex / pixel paths, drawn on the GPU and
 * read back (the unit tests of gl-core / gl-shader only check the state and the generated text): NV_register_combiners,
 * SGIS_fog_function, SGIX_sprite, SGIX_polynomial_ffd, ARB_vertex_blend, SUN_global_alpha and EXT_pixel_transform.
 * Compatibility profile; every draw is a triangle or quad of immediate mode in a 16 x 16 RGBA8 framebuffer object, with an
 * identity projection (clip coordinates = eye coordinates), so a coordinate x of [-1, 1] covers the pixels (x + 1) * 8. */
#define CHECK_NO_MAIN
#include "check.h"

void glBegin(GLenum);
void glEnd(void);
void glVertex3f(GLfloat, GLfloat, GLfloat);
void glColor4f(GLfloat, GLfloat, GLfloat, GLfloat);
void glLoadIdentity(void);
void glTranslatef(GLfloat, GLfloat, GLfloat);
void glScalef(GLfloat, GLfloat, GLfloat);
void glMatrixMode(GLenum);
void glFogi(GLenum, GLint);
void glFogf(GLenum, GLfloat);
void glFogfv(GLenum, const GLfloat *);
void glWindowPos2i(GLint, GLint);
void glDrawPixels(GLsizei, GLsizei, GLenum, GLenum, const void *);
void glGenFramebuffers(GLsizei, GLuint *);
void glBindFramebuffer(GLenum, GLuint);
void glFramebufferTexture2D(GLenum, GLenum, GLenum, GLuint, GLint);
void glLoadMatrixf(const GLfloat *);
void glTexCoord2f(GLfloat, GLfloat);
void glTexEnvi(GLenum, GLenum, GLint);
/* NV_register_combiners */
void glCombinerParameteriNV(GLenum, GLint);
void glCombinerParameterfvNV(GLenum, const GLfloat *);
void glCombinerInputNV(GLenum, GLenum, GLenum, GLenum, GLenum, GLenum);
void glCombinerOutputNV(GLenum, GLenum, GLenum, GLenum, GLenum, GLenum, GLenum, GLboolean, GLboolean, GLboolean);
void glFinalCombinerInputNV(GLenum, GLenum, GLenum, GLenum);
/* SGIS_fog_function, SGIX_sprite, SGIX_polynomial_ffd, ARB_vertex_blend, SUN_global_alpha */
void glFogFuncSGIS(GLsizei, const GLfloat *);
void glSpriteParameteriSGIX(GLenum, GLint);
void glSpriteParameterfvSGIX(GLenum, const GLfloat *);
void glDeformationMap3fSGIX(GLenum, GLfloat, GLfloat, GLint, GLint, GLfloat, GLfloat, GLint, GLint, GLfloat, GLfloat, GLint, GLint, const GLfloat *);
void glDeformSGIX(GLbitfield);
void glLoadIdentityDeformationMapSGIX(GLbitfield);
void glVertexBlendARB(GLint);
void glWeightfvARB(GLint, const GLfloat *);
void glGlobalAlphaFactorfSUN(GLfloat);
/* EXT_pixel_transform */
void glPixelTransformParameteriEXT(GLenum, GLenum, GLint);

#define GL_FRAMEBUFFER 0x8D40
#define GL_COLOR_ATTACHMENT0 0x8CE0
#define GL_RGBA8 0x8058
#define GL_RGBA 0x1908
#define GL_RGB 0x1907
#define GL_ALPHA 0x1906
#define GL_UNSIGNED_BYTE 0x1401
#define GL_TRIANGLES 0x0004
#define GL_QUADS 0x0007
#define GL_COLOR_BUFFER_BIT 0x4000
#define GL_MODELVIEW 0x1700
#define GL_FOG 0x0B60
#define GL_FOG_MODE 0x0B65
#define GL_FOG_COLOR 0x0B66
#define GL_NEAREST 0x2600
#define GL_ZERO 0
#define GL_NONE 0
#define GL_REGISTER_COMBINERS_NV 0x8522
#define GL_NUM_GENERAL_COMBINERS_NV 0x854E
#define GL_CONSTANT_COLOR0_NV 0x852A
#define GL_PRIMARY_COLOR_NV 0x852C
#define GL_SPARE0_NV 0x852E
#define GL_DISCARD_NV 0x8530
#define GL_COMBINER0_NV 0x8550
#define GL_VARIABLE_A_NV 0x8523
#define GL_VARIABLE_B_NV 0x8524
#define GL_VARIABLE_C_NV 0x8525
#define GL_VARIABLE_D_NV 0x8526
#define GL_VARIABLE_E_NV 0x8527
#define GL_VARIABLE_F_NV 0x8528
#define GL_VARIABLE_G_NV 0x8529
#define GL_UNSIGNED_IDENTITY_NV 0x8536
#define GL_UNSIGNED_INVERT_NV 0x8537
#define GL_SCALE_BY_TWO_NV 0x853E
#define GL_FOG_FUNC_SGIS 0x812A
#define GL_SPRITE_SGIX 0x8148
#define GL_SPRITE_MODE_SGIX 0x8149
#define GL_SPRITE_AXIS_SGIX 0x814A
#define GL_SPRITE_TRANSLATION_SGIX 0x814B
#define GL_SPRITE_AXIAL_SGIX 0x814C
#define GL_SPRITE_OBJECT_ALIGNED_SGIX 0x814D
#define GL_SPRITE_EYE_ALIGNED_SGIX 0x814E
#define GL_GEOMETRY_DEFORMATION_SGIX 0x8194
#define GL_GEOMETRY_DEFORMATION_BIT_SGIX 0x00000002
#define GL_TEXTURE_DEFORMATION_SGIX 0x8195
#define GL_TEXTURE_DEFORMATION_BIT_SGIX 0x00000001
#define GL_TEXTURE_ENV 0x2300
#define GL_TEXTURE_ENV_MODE 0x2200
#define GL_REPLACE 0x1E01
#define GL_VERTEX_BLEND_ARB 0x86A7
#define GL_MODELVIEW1_ARB 0x850A
#define GL_GLOBAL_ALPHA_SUN 0x81D9
#define GL_PIXEL_TRANSFORM_2D_EXT 0x8330
#define GL_PIXEL_MAG_FILTER_EXT 0x8331
#define GL_PIXEL_MIN_FILTER_EXT 0x8332
#define GL_PIXEL_TRANSFORM_2D_MATRIX_EXT 0x8338

#define N 16

static GLuint g_fbo, g_tex;

/* The framebuffer object, cleared to transparent black, all fixed-function state at its defaults the tests need. */
static void setup(void) {
    if (!g_fbo) {
        glGenTextures(1, &g_tex);
        glBindTexture(GL_TEXTURE_2D, g_tex);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, N, N);
        glGenFramebuffers(1, &g_fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, g_fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, g_tex, 0);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, g_fbo);
    glViewport(0, 0, N, N);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
}

typedef struct { int r, g, b, a; } px;
static px pixel(int x, int y) {
    unsigned char c[4];
    glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, c);
    px p = {c[0], c[1], c[2], c[3]};
    return p;
}
static int near_to(int a, int b) { return a - b <= 2 && b - a <= 2; }
#define CHECK_PX(x, y, R, G, B, A) do { px q_ = pixel((x), (y)); \
    if (!(near_to(q_.r, (R)) && near_to(q_.g, (G)) && near_to(q_.b, (B)) && near_to(q_.a, (A)))) \
        FAILF("pixel (%d, %d) = (%d, %d, %d, %d), expected (%d, %d, %d, %d)", (x), (y), q_.r, q_.g, q_.b, q_.a, (R), (G), (B), (A)); } while (0)
#define CHECK_EMPTY(x, y) CHECK_PX((x), (y), 0, 0, 0, 0)

/* A triangle covering the whole framebuffer at eye depth z. */
static void fill(float z) {
    glBegin(GL_TRIANGLES);
    glVertex3f(-1.0f, -1.0f, z);
    glVertex3f(3.0f, -1.0f, z);
    glVertex3f(-1.0f, 3.0f, z);
    glEnd();
}

/* ---- NV_register_combiners ---- */

/* One general combiner, RGB portion: spare0 = A * B (A = constant color 0, B = the primary color) times `scale`; the alpha
 * portion passes the primary alpha; the final combiner outputs spare0 (A * 1 + (1 - A) * 0 + 0). */
static void combiner_product(GLenum scale) {
    const GLfloat constant0[4] = {0.0f, 1.0f, 0.0f, 1.0f};
    glCombinerParameteriNV(GL_NUM_GENERAL_COMBINERS_NV, 1);
    glCombinerParameterfvNV(GL_CONSTANT_COLOR0_NV, constant0);
    glCombinerInputNV(GL_COMBINER0_NV, GL_RGB, GL_VARIABLE_A_NV, GL_CONSTANT_COLOR0_NV, GL_UNSIGNED_IDENTITY_NV, GL_RGB);
    glCombinerInputNV(GL_COMBINER0_NV, GL_RGB, GL_VARIABLE_B_NV, GL_PRIMARY_COLOR_NV, GL_UNSIGNED_IDENTITY_NV, GL_RGB);
    glCombinerInputNV(GL_COMBINER0_NV, GL_RGB, GL_VARIABLE_C_NV, GL_ZERO, GL_UNSIGNED_IDENTITY_NV, GL_RGB);
    glCombinerInputNV(GL_COMBINER0_NV, GL_RGB, GL_VARIABLE_D_NV, GL_ZERO, GL_UNSIGNED_IDENTITY_NV, GL_RGB);
    glCombinerOutputNV(GL_COMBINER0_NV, GL_RGB, GL_SPARE0_NV, GL_DISCARD_NV, GL_DISCARD_NV, scale, GL_NONE, 0, 0, 0);
    glCombinerInputNV(GL_COMBINER0_NV, GL_ALPHA, GL_VARIABLE_A_NV, GL_PRIMARY_COLOR_NV, GL_UNSIGNED_IDENTITY_NV, GL_ALPHA);
    glCombinerInputNV(GL_COMBINER0_NV, GL_ALPHA, GL_VARIABLE_B_NV, GL_ZERO, GL_UNSIGNED_INVERT_NV, GL_ALPHA);
    glCombinerInputNV(GL_COMBINER0_NV, GL_ALPHA, GL_VARIABLE_C_NV, GL_ZERO, GL_UNSIGNED_IDENTITY_NV, GL_ALPHA);
    glCombinerInputNV(GL_COMBINER0_NV, GL_ALPHA, GL_VARIABLE_D_NV, GL_ZERO, GL_UNSIGNED_IDENTITY_NV, GL_ALPHA);
    glCombinerOutputNV(GL_COMBINER0_NV, GL_ALPHA, GL_SPARE0_NV, GL_DISCARD_NV, GL_DISCARD_NV, GL_NONE, GL_NONE, 0, 0, 0);
    glFinalCombinerInputNV(GL_VARIABLE_A_NV, GL_SPARE0_NV, GL_UNSIGNED_IDENTITY_NV, GL_RGB);
    glFinalCombinerInputNV(GL_VARIABLE_B_NV, GL_ZERO, GL_UNSIGNED_INVERT_NV, GL_RGB);
    glFinalCombinerInputNV(GL_VARIABLE_C_NV, GL_ZERO, GL_UNSIGNED_IDENTITY_NV, GL_RGB);
    glFinalCombinerInputNV(GL_VARIABLE_D_NV, GL_ZERO, GL_UNSIGNED_IDENTITY_NV, GL_RGB);
    glFinalCombinerInputNV(GL_VARIABLE_G_NV, GL_SPARE0_NV, GL_UNSIGNED_IDENTITY_NV, GL_ALPHA);
}

TEST(register_combiners_replace_the_fixed_function_color) {
    setup();
    combiner_product(GL_NONE);
    glColor4f(0.5f, 0.5f, 0.5f, 1.0f);
    glEnable(GL_REGISTER_COMBINERS_NV);
    fill(0.0f);
    CHECK_PX(8, 8, 0, 128, 0, 255);
    CHECK_PX(0, 0, 0, 128, 0, 255);
    CHECK_PX(15, 15, 0, 128, 0, 255);
    glDisable(GL_REGISTER_COMBINERS_NV);
    setup();
    fill(0.0f);
    CHECK_PX(8, 8, 128, 128, 128, 255);
    CHECK_GL_OK();
}

TEST(register_combiners_output_scale) {
    setup();
    combiner_product(GL_SCALE_BY_TWO_NV);
    glColor4f(0.25f, 0.25f, 0.25f, 0.5f);
    glEnable(GL_REGISTER_COMBINERS_NV);
    fill(0.0f);
    CHECK_PX(8, 8, 0, 128, 0, 128);
    glDisable(GL_REGISTER_COMBINERS_NV);
    CHECK_GL_OK();
}

/* ---- SGIS_fog_function ---- */

TEST(fog_function_blends_by_the_piecewise_linear_factor) {
    const GLfloat color[4] = {0.0f, 0.0f, 1.0f, 1.0f};
    const GLfloat points[4] = {0.1f, 1.0f, 0.6f, 0.0f}; /* (eye distance, factor): 1 up to 0.1, falling to 0 at 0.6, 0 beyond */
    setup();
    glEnable(GL_FOG);
    glFogi(GL_FOG_MODE, GL_FOG_FUNC_SGIS);
    glFogfv(GL_FOG_COLOR, color);
    glFogFuncSGIS(2, points);
    CHECK_GL_OK();
    glColor4f(1.0f, 0.0f, 0.0f, 1.0f);
    /* eye distance 0.35: factor 0.5 -> half the red, half the blue fog color */
    glTranslatef(0.0f, 0.0f, -0.35f);
    fill(0.0f);
    CHECK_PX(8, 8, 128, 0, 128, 255);
    /* eye distance 0.225: factor 0.75 */
    setup();
    glTranslatef(0.0f, 0.0f, -0.225f);
    fill(0.0f);
    CHECK_PX(8, 8, 191, 0, 64, 255);
    /* before the first point the factor is that of the first point (1): the plain color */
    setup();
    glTranslatef(0.0f, 0.0f, -0.05f);
    fill(0.0f);
    CHECK_PX(8, 8, 255, 0, 0, 255);
    /* beyond the last point the factor stays that of the last point (0): all fog color */
    setup();
    glTranslatef(0.0f, 0.0f, -0.9f);
    fill(0.0f);
    CHECK_PX(8, 8, 0, 0, 255, 255);
    glDisable(GL_FOG);
    glFogi(GL_FOG_MODE, 0x0800); /* GL_EXP: the mode the other tests expect */
    CHECK_GL_OK();
}

/* ---- SGIX_sprite ---- */

/* A quad in the object plane y = 0 (x and z in [-0.5, 0.5]): edge-on to an eye looking down the -z axis. */
static void sprite_quad(void) {
    glBegin(GL_QUADS);
    glVertex3f(-0.5f, 0.0f, -0.5f);
    glVertex3f(0.5f, 0.0f, -0.5f);
    glVertex3f(0.5f, 0.0f, 0.5f);
    glVertex3f(-0.5f, 0.0f, 0.5f);
    glEnd();
}

TEST(sprite_turns_the_geometry_to_the_eye) {
    const GLfloat axis[3] = {0.0f, 1.0f, 0.0f};
    const GLfloat where[3] = {0.0f, 0.0f, -0.5f};
    const GLint modes[3] = {GL_SPRITE_AXIAL_SGIX, GL_SPRITE_OBJECT_ALIGNED_SGIX, GL_SPRITE_EYE_ALIGNED_SGIX};
    glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
    setup();
    sprite_quad();
    CHECK_EMPTY(8, 8); /* without the sprite the quad is edge-on: no fragments */
    for (int i = 0; i < 3; i++) {
        setup();
        glSpriteParameterfvSGIX(GL_SPRITE_AXIS_SGIX, axis);
        glSpriteParameterfvSGIX(GL_SPRITE_TRANSLATION_SGIX, where);
        glSpriteParameteriSGIX(GL_SPRITE_MODE_SGIX, modes[i]);
        glEnable(GL_SPRITE_SGIX);
        sprite_quad();
        glDisable(GL_SPRITE_SGIX);
        CHECK_GL_OK();
        px c = pixel(8, 8);
        if (!(c.r == 255 && c.g == 255 && c.b == 255)) FAILF("sprite mode 0x%x: the centre is (%d, %d, %d)", modes[i], c.r, c.g, c.b);
        CHECK_PX(5, 8, 255, 255, 255, 255); /* [-0.5, 0.5] covers the pixels 4..11 */
        CHECK_PX(10, 5, 255, 255, 255, 255);
        CHECK_EMPTY(1, 8);
        CHECK_EMPTY(8, 14);
    }
}

/* ---- SGIX_polynomial_ffd ---- */

/* The left half of the framebuffer's middle band: x in [-0.5, 0], y in [-0.5, 0.5]. */
static void left_quad(void) {
    glBegin(GL_QUADS);
    glVertex3f(-0.5f, -0.5f, 0.0f);
    glVertex3f(0.0f, -0.5f, 0.0f);
    glVertex3f(0.0f, 0.5f, 0.0f);
    glVertex3f(-0.5f, 0.5f, 0.0f);
    glEnd();
}

TEST(polynomial_ffd_moves_the_vertices) {
    /* Order 2 in every direction over [-1, 1]^3 with the control points of the identity map, moved by +0.5 in x. */
    GLfloat pts[8 * 3];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            for (int k = 0; k < 2; k++) {
                GLfloat *p = pts + (i * 4 + j * 2 + k) * 3;
                p[0] = -1.0f + 2.0f * (float)i + 0.5f;
                p[1] = -1.0f + 2.0f * (float)j;
                p[2] = -1.0f + 2.0f * (float)k;
            }
    glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
    setup();
    left_quad();
    CHECK_PX(5, 8, 255, 255, 255, 255);
    CHECK_EMPTY(9, 8);
    setup();
    glDeformationMap3fSGIX(GL_GEOMETRY_DEFORMATION_SGIX, -1.0f, 1.0f, 12, 2, -1.0f, 1.0f, 6, 2, -1.0f, 1.0f, 3, 2, pts);
    glDeformSGIX(GL_GEOMETRY_DEFORMATION_BIT_SGIX);
    CHECK_GL_OK();
    left_quad(); /* x in [0, 0.5] */
    glDeformSGIX(0);
    CHECK_EMPTY(5, 8);
    CHECK_PX(9, 8, 255, 255, 255, 255);
    CHECK_PX(11, 8, 255, 255, 255, 255);
    CHECK_EMPTY(13, 8);
    glLoadIdentityDeformationMapSGIX(GL_GEOMETRY_DEFORMATION_BIT_SGIX);
    setup();
    left_quad(); /* the deformation is off again */
    CHECK_PX(5, 8, 255, 255, 255, 255);
    CHECK_EMPTY(9, 8);
    CHECK_GL_OK();
}

TEST(polynomial_ffd_deforms_texture_coordinates) {
    /* A 2 x 1 texture, red | green; every vertex has the texture coordinate (0.25, 0.5), which samples the red texel. The
     * texture deformation map moves s by +0.5: (0.75, 0.5) samples the green one. */
    const unsigned char texels[8] = {255, 0, 0, 255, 0, 255, 0, 255};
    GLfloat pts[8 * 3];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            for (int k = 0; k < 2; k++) {
                GLfloat *p = pts + (i * 4 + j * 2 + k) * 3;
                p[0] = -1.0f + 2.0f * (float)i + 0.5f;
                p[1] = -1.0f + 2.0f * (float)j;
                p[2] = -1.0f + 2.0f * (float)k;
            }
    setup();
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    glEnable(GL_TEXTURE_2D);
    glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
    glBegin(GL_QUADS);
    for (int v = 0; v < 4; v++) {
        glTexCoord2f(0.25f, 0.5f);
        glVertex3f(v == 0 || v == 3 ? -0.5f : 0.5f, v < 2 ? -0.5f : 0.5f, 0.0f);
    }
    glEnd();
    CHECK_PX(8, 8, 255, 0, 0, 255);
    setup();
    glDeformationMap3fSGIX(GL_TEXTURE_DEFORMATION_SGIX, -1.0f, 1.0f, 12, 2, -1.0f, 1.0f, 6, 2, -1.0f, 1.0f, 3, 2, pts);
    glDeformSGIX(GL_TEXTURE_DEFORMATION_BIT_SGIX);
    CHECK_GL_OK();
    glBegin(GL_QUADS);
    for (int v = 0; v < 4; v++) {
        glTexCoord2f(0.25f, 0.5f);
        glVertex3f(v == 0 || v == 3 ? -0.5f : 0.5f, v < 2 ? -0.5f : 0.5f, 0.0f);
    }
    glEnd();
    glDeformSGIX(0);
    glLoadIdentityDeformationMapSGIX(GL_TEXTURE_DEFORMATION_BIT_SGIX);
    CHECK_PX(8, 8, 0, 255, 0, 255);
    glDisable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, 0);
    CHECK_GL_OK();
}

/* ---- ARB_vertex_blend ---- */

TEST(vertex_blend_mixes_the_matrices_by_the_weights) {
    glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
    /* matrix 1 moves by +0.5 in x; the quad is x in [-0.5, 0]. */
    glMatrixMode(GL_MODELVIEW1_ARB);
    glLoadIdentity();
    glTranslatef(0.5f, 0.0f, 0.0f);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glEnable(GL_VERTEX_BLEND_ARB);
    glVertexBlendARB(2);
    CHECK_GL_OK();
    const GLfloat only0[2] = {1.0f, 0.0f}, only1[2] = {0.0f, 1.0f}, half[2] = {0.5f, 0.5f};
    setup();
    glWeightfvARB(2, only0);
    left_quad(); /* [-0.5, 0]: the pixels 4..7 */
    CHECK_PX(5, 8, 255, 255, 255, 255);
    CHECK_EMPTY(9, 8);
    setup();
    glWeightfvARB(2, only1);
    left_quad(); /* [0, 0.5]: the pixels 8..11 */
    CHECK_EMPTY(5, 8);
    CHECK_PX(9, 8, 255, 255, 255, 255);
    CHECK_EMPTY(13, 8);
    setup();
    glWeightfvARB(2, half);
    left_quad(); /* [-0.25, 0.25]: the pixels 6..9 */
    CHECK_EMPTY(4, 8);
    CHECK_PX(6, 8, 255, 255, 255, 255);
    CHECK_PX(9, 8, 255, 255, 255, 255);
    CHECK_EMPTY(11, 8);
    glDisable(GL_VERTEX_BLEND_ARB);
    setup();
    left_quad(); /* the blend is off: the plain model-view matrix */
    CHECK_PX(5, 8, 255, 255, 255, 255);
    CHECK_EMPTY(9, 8);
    CHECK_GL_OK();
}

/* ---- SUN_global_alpha ---- */

TEST(global_alpha_sets_the_fragment_alpha) {
    setup();
    glGlobalAlphaFactorfSUN(0.5f);
    glEnable(GL_GLOBAL_ALPHA_SUN);
    glColor4f(1.0f, 0.0f, 0.0f, 1.0f);
    fill(0.0f);
    CHECK_PX(8, 8, 255, 0, 0, 128);
    glDisable(GL_GLOBAL_ALPHA_SUN);
    setup();
    fill(0.0f);
    CHECK_PX(8, 8, 255, 0, 0, 255);
    glGlobalAlphaFactorfSUN(1.0f);
    CHECK_GL_OK();
}

/* ---- EXT_pixel_transform ---- */

static const unsigned char image[16] = {
    255, 0, 0, 255, /* (0, 0) red */   0, 255, 0, 255, /* (1, 0) green */
    0, 0, 255, 255, /* (0, 1) blue */  255, 255, 255, 255, /* (1, 1) white */
};

static void pixel_transform_filters(void) {
    glPixelTransformParameteriEXT(GL_PIXEL_TRANSFORM_2D_EXT, GL_PIXEL_MAG_FILTER_EXT, GL_NEAREST);
    glPixelTransformParameteriEXT(GL_PIXEL_TRANSFORM_2D_EXT, GL_PIXEL_MIN_FILTER_EXT, GL_NEAREST);
}

static void pixel_matrix_identity(void) {
    glMatrixMode(GL_PIXEL_TRANSFORM_2D_MATRIX_EXT);
    glLoadIdentity();
    glMatrixMode(GL_MODELVIEW);
}

TEST(pixel_transform_scales_a_pixel_rectangle) {
    setup();
    pixel_transform_filters();
    glMatrixMode(GL_PIXEL_TRANSFORM_2D_MATRIX_EXT);
    glLoadIdentity();
    glScalef(2.0f, 2.0f, 1.0f);
    glMatrixMode(GL_MODELVIEW);
    glWindowPos2i(2, 2);
    glDrawPixels(2, 2, GL_RGBA, GL_UNSIGNED_BYTE, image);
    pixel_matrix_identity();
    CHECK_GL_OK();
    CHECK_PX(2, 2, 255, 0, 0, 255);
    CHECK_PX(3, 3, 255, 0, 0, 255);
    CHECK_PX(4, 2, 0, 255, 0, 255);
    CHECK_PX(5, 3, 0, 255, 0, 255);
    CHECK_PX(2, 4, 0, 0, 255, 255);
    CHECK_PX(3, 5, 0, 0, 255, 255);
    CHECK_PX(4, 4, 255, 255, 255, 255);
    CHECK_PX(5, 5, 255, 255, 255, 255);
    CHECK_EMPTY(6, 6);
    CHECK_EMPTY(1, 1);
}

TEST(pixel_transform_rotates_a_pixel_rectangle) {
    setup();
    pixel_transform_filters();
    /* x' = -y, y' = x: a quarter turn. The image covers x' in [-2, 0], y' in [0, 2] around the raster position. */
    const GLfloat quarter_turn[16] = {0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    glMatrixMode(GL_PIXEL_TRANSFORM_2D_MATRIX_EXT);
    glLoadMatrixf(quarter_turn);
    glMatrixMode(GL_MODELVIEW);
    glWindowPos2i(10, 10);
    glDrawPixels(2, 2, GL_RGBA, GL_UNSIGNED_BYTE, image);
    pixel_matrix_identity();
    CHECK_GL_OK();
    /* source (sx, sy) lands on (8 + 1 - sy, 10 + sx) */
    CHECK_PX(9, 10, 255, 0, 0, 255);
    CHECK_PX(9, 11, 0, 255, 0, 255);
    CHECK_PX(8, 10, 0, 0, 255, 255);
    CHECK_PX(8, 11, 255, 255, 255, 255);
    CHECK_EMPTY(10, 10);
    CHECK_EMPTY(8, 12);
}

int main(int argc, char **argv) {
    char err[512];
    if (!twilight_init()) {
        twilight_last_error(err, sizeof err);
        printf("FAIL init: %s\n", err);
        return 2;
    }
    uint32_t ctx = twilight_context_create(CTX_W, CTX_H, TWILIGHT_PROFILE_COMPAT, 4, 6, 0, 0);
    if (!ctx) {
        twilight_last_error(err, sizeof err);
        printf("FAIL context_create: %s\n", err);
        return 2;
    }
    if (!twilight_make_current(ctx)) { printf("FAIL make_current\n"); return 2; }
    { extern void glEnable(GLenum); glEnable(0x92E0); } /* GL_DEBUG_OUTPUT: validation errors go to the message log */
    const char *filter = argc > 1 ? argv[1] : NULL;
    int passed = 0, failed = 0;
    for (int i = 0; i < g_ntests; i++) {
        if (filter && !strstr(g_tests[i].name, filter)) continue;
        while (glGetError() != GL_NO_ERROR) {}
        g_test_failures = 0;
        g_current = g_tests[i].name;
        g_tests[i].fn();
        dump_debug_log(g_tests[i].name);
        GLenum e = glGetError();
        if (e != GL_NO_ERROR) FAILF("test left GL error %s (0x%x) pending", gl_error_name(e), e);
        if (g_test_failures) { printf("FAIL %s\n", g_current); failed++; }
        else { printf("PASS %s\n", g_current); passed++; }
        fflush(stdout);
    }
    printf("SUMMARY %s: %d passed, %d failed\n", argv[0], passed, failed);
    glFinish();
    twilight_make_current(0);
    twilight_context_destroy(ctx);
    return failed != 0;
}
