/* GL_DEPTH_CLAMP: primitives beyond the near and far planes are not clipped, their fragments' depths are clamped to the
 * depth range. WebGPU does this natively with the depth-clip-control feature; without it the engine compresses the clip
 * depth in the vertex stage and restores / clamps it in the fragment stage (gl-shader linker/depth_clamp.rs).
 * depth_clamp_emulated.c compiles these tests with the feature switched off, so both paths run the same checks. */
#include "check.h"

GLuint glCreateShader(GLenum);
void glShaderSource(GLuint, GLsizei, const char *const *, const GLint *);
void glCompileShader(GLuint);
void glGetShaderiv(GLuint, GLenum, GLint *);
void glGetShaderInfoLog(GLuint, GLsizei, GLsizei *, char *);
GLuint glCreateProgram(void);
void glAttachShader(GLuint, GLuint);
void glLinkProgram(GLuint);
void glGetProgramiv(GLuint, GLenum, GLint *);
void glGetProgramInfoLog(GLuint, GLsizei, GLsizei *, char *);
void glUseProgram(GLuint);
void glDeleteProgram(GLuint);
void glDeleteShader(GLuint);
void glDrawArrays(GLenum, GLint, GLsizei);
void glGenVertexArrays(GLsizei, GLuint *);
void glBindVertexArray(GLuint);
void glGenFramebuffers(GLsizei, GLuint *);
void glBindFramebuffer(GLenum, GLuint);
void glFramebufferTexture2D(GLenum, GLenum, GLenum, GLuint, GLint);
void glDepthRange(GLdouble, GLdouble);
void glDepthFunc(GLenum);
void glClearDepth(GLdouble);
void glPointSize(GLfloat);
const GLubyte *glGetStringi(GLenum, GLuint);
void glBindImageTexture(GLuint, GLuint, GLint, GLboolean, GLint, GLenum, GLenum);
#ifndef GL_WRITE_ONLY
#define GL_WRITE_ONLY 0x88B9
#endif
#ifndef GL_VERTEX_SHADER
#define GL_VERTEX_SHADER 0x8B31
#endif
#ifndef GL_FRAGMENT_SHADER
#define GL_FRAGMENT_SHADER 0x8B30
#endif
#ifndef GL_COMPILE_STATUS
#define GL_COMPILE_STATUS 0x8B81
#endif
#ifndef GL_LINK_STATUS
#define GL_LINK_STATUS 0x8B82
#endif
#ifndef GL_TRIANGLES
#define GL_TRIANGLES 0x0004
#endif
#ifndef GL_POINTS
#define GL_POINTS 0x0000
#endif
#ifndef GL_LINES
#define GL_LINES 0x0001
#endif
#ifndef GL_FRAMEBUFFER
#define GL_FRAMEBUFFER 0x8D40
#endif
#ifndef GL_COLOR_ATTACHMENT0
#define GL_COLOR_ATTACHMENT0 0x8CE0
#endif
#ifndef GL_DEPTH_ATTACHMENT
#define GL_DEPTH_ATTACHMENT 0x8D00
#endif
#ifndef GL_RGBA8
#define GL_RGBA8 0x8058
#endif
#ifndef GL_DEPTH_COMPONENT32F
#define GL_DEPTH_COMPONENT32F 0x8CAC
#endif
#ifndef GL_DEPTH_COMPONENT
#define GL_DEPTH_COMPONENT 0x1902
#endif
#ifndef GL_RGBA
#define GL_RGBA 0x1908
#endif
#ifndef GL_FLOAT
#define GL_FLOAT 0x1406
#endif
#ifndef GL_UNSIGNED_BYTE
#define GL_UNSIGNED_BYTE 0x1401
#endif
#ifndef GL_DEPTH_TEST
#define GL_DEPTH_TEST 0x0B71
#endif
#ifndef GL_DEPTH_CLAMP
#define GL_DEPTH_CLAMP 0x864F
#endif
#ifndef GL_ALWAYS
#define GL_ALWAYS 0x0207
#endif
#ifndef GL_LESS
#define GL_LESS 0x0201
#endif
#ifndef GL_COLOR_BUFFER_BIT
#define GL_COLOR_BUFFER_BIT 0x4000
#endif
#ifndef GL_DEPTH_BUFFER_BIT
#define GL_DEPTH_BUFFER_BIT 0x0100
#endif
#ifndef GL_NUM_EXTENSIONS
#define GL_NUM_EXTENSIONS 0x821D
#endif
#ifndef GL_EXTENSIONS
#define GL_EXTENSIONS 0x1F03
#endif

#define N 8 /* the render target is N x N */

static int has_extension(const char *name) {
    GLint n = 0;
    glGetIntegerv(GL_NUM_EXTENSIONS, &n);
    for (GLint i = 0; i < n; i++)
        if (!strcmp((const char *)glGetStringi(GL_EXTENSIONS, (GLuint)i), name)) return 1;
    return 0;
}

static GLuint compile(GLenum type, const char *src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, NULL);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) { char log[1024]; glGetShaderInfoLog(s, sizeof log, NULL, log); FAILF("shader: %s", log); }
    return s;
}

/* A program whose vertex stage puts every vertex at clip depth `z` (w = 1): vertices 0..2 are a full-screen triangle, 3 and
 * 4 a horizontal line through the row N/2, 5 a point at the pixel (N/2, N/2). `fragment`: color the fragments get, or NULL
 * for a program without a fragment shader. */
static GLuint make_program_fs(float z, const char *fs_source) {
    char vs[800];
    snprintf(vs, sizeof vs,
             "#version 450 core\n"
             "const float Z = %.6f;\n"
             "void main() {\n"
             "  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)) * 2.0 - 1.0;\n"
             "  if (gl_VertexID == 3) p = vec2(-1.0, 0.125);\n"
             "  if (gl_VertexID == 4) p = vec2(1.0, 0.125);\n"
             "  if (gl_VertexID == 5) p = vec2(0.125, 0.125);\n"
             "  gl_Position = vec4(p, Z, 1.0);\n"
             "  gl_PointSize = 1.0;\n"
             "}\n",
             (double)z);
    GLuint prog = glCreateProgram();
    glAttachShader(prog, compile(GL_VERTEX_SHADER, vs));
    if (fs_source) glAttachShader(prog, compile(GL_FRAGMENT_SHADER, fs_source));
    glLinkProgram(prog);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) { char log[1024]; glGetProgramInfoLog(prog, sizeof log, NULL, log); FAILF("link: %s", log); }
    return prog;
}

/* `fragment`: color the fragments get, or NULL for a program without a fragment shader. */
static GLuint make_program(float z, const char *fragment) {
    if (!fragment) return make_program_fs(z, NULL);
    char fs[300];
    snprintf(fs, sizeof fs, "#version 450 core\nout vec4 c;\nvoid main() { c = %s; }\n", fragment);
    return make_program_fs(z, fs);
}

static GLuint g_fbo, g_color, g_depth, g_vao;
/* The bound framebuffer: RGBA8 + D32F, cleared to black and depth 0.5 (so that a write of 0 or 1 shows), depth test
 * always passes. */
static void setup(void) {
    if (!g_fbo) {
        glGenTextures(1, &g_color);
        glBindTexture(GL_TEXTURE_2D, g_color);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, N, N);
        glGenTextures(1, &g_depth);
        glBindTexture(GL_TEXTURE_2D, g_depth);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT32F, N, N);
        glGenFramebuffers(1, &g_fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, g_fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, g_color, 0);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, g_depth, 0);
        glGenVertexArrays(1, &g_vao);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, g_fbo);
    glBindVertexArray(g_vao);
    glViewport(0, 0, N, N);
    glDisable(GL_DEPTH_CLAMP);
    glDepthRange(0.0, 1.0);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_ALWAYS);
    glColorMask(1, 1, 1, 1);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClearDepth(0.5);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
}

typedef struct { unsigned char rgba[4]; float depth; } px;
static px read_px(int x, int y) {
    px p;
    glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, p.rgba);
    glReadPixels(x, y, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &p.depth);
    return p;
}

#define TOL 1e-4f
#define CHECK_DEPTH(p, want) do { if (fabsf((p).depth - (want)) > TOL) FAILF(#p ".depth = %.6f, expected %.6f", (double)(p).depth, (double)(want)); } while (0)
#define CHECK_RED(p) CHECK((p).rgba[0] == 255 && (p).rgba[1] == 0 && (p).rgba[2] == 0)
#define CHECK_UNTOUCHED(p) do { CHECK((p).rgba[0] == 0 && (p).rgba[1] == 0 && (p).rgba[2] == 0); CHECK_DEPTH(p, 0.5f); } while (0)

/* Draws the triangle at clip depth z with the color red; returns the pixel at (3, 3) (an interior pixel of the target). */
static px tri(float z, const char *fragment) {
    GLuint prog = make_program(z, fragment);
    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    px p = read_px(3, 3);
    glUseProgram(0);
    glDeleteProgram(prog);
    return p;
}

#ifdef DEPTH_CLAMP_EXPECT_EMULATED
/* The knob worked: the device has no depth-clip-control (the extension that needs it is not advertised). */
TEST(feature_is_off) { CHECK(!has_extension("GL_AMD_depth_clamp_separate")); }
#else
TEST(feature_state) { printf("      depth-clip-control: %s\n", has_extension("GL_AMD_depth_clamp_separate") ? "yes (native clamp)" : "no (emulated clamp)"); }
#endif

TEST(without_the_clamp_the_far_plane_clips) {
    setup();
    px p = tri(2.0f, "vec4(1, 0, 0, 1)");
    CHECK_UNTOUCHED(p);
    p = tri(-2.0f, "vec4(1, 0, 0, 1)");
    CHECK_UNTOUCHED(p);
    CHECK_GL_OK();
}

TEST(clamps_beyond_the_far_plane) {
    setup();
    glEnable(GL_DEPTH_CLAMP);
    px p = tri(2.0f, "vec4(1, 0, 0, 1)");
    CHECK_RED(p);
    CHECK_DEPTH(p, 1.0f);
    p = read_px(0, 0);
    CHECK_RED(p);
    CHECK_DEPTH(p, 1.0f);
    p = read_px(N - 1, N - 1);
    CHECK_RED(p);
    CHECK_DEPTH(p, 1.0f);
    CHECK_GL_OK();
}

TEST(clamps_beyond_the_near_plane) {
    setup();
    glEnable(GL_DEPTH_CLAMP);
    px p = tri(-3.0f, "vec4(1, 0, 0, 1)");
    CHECK_RED(p);
    CHECK_DEPTH(p, 0.0f);
    CHECK_GL_OK();
}

TEST(depths_inside_the_range_are_unchanged) {
    setup();
    glEnable(GL_DEPTH_CLAMP);
    const float zs[] = {-1.0f, -0.5f, 0.0f, 0.25f, 0.9f, 1.0f};
    for (size_t i = 0; i < sizeof zs / sizeof zs[0]; i++) {
        setup();
        glEnable(GL_DEPTH_CLAMP);
        px p = tri(zs[i], "vec4(1, 0, 0, 1)");
        CHECK_RED(p);
        float want = 0.5f * (zs[i] + 1.0f);
        if (fabsf(p.depth - want) > TOL) FAILF("clip z %g: depth %.6f, expected %.6f", (double)zs[i], (double)p.depth, (double)want);
    }
}

TEST(far_away_depths_clamp_too) {
    /* Seven depth ranges beyond the planes is inside what the emulation represents; both signs. */
    setup();
    glEnable(GL_DEPTH_CLAMP);
    px p = tri(13.0f, "vec4(1, 0, 0, 1)");
    CHECK_RED(p);
    CHECK_DEPTH(p, 1.0f);
    setup();
    glEnable(GL_DEPTH_CLAMP);
    p = tri(-13.0f, "vec4(1, 0, 0, 1)");
    CHECK_RED(p);
    CHECK_DEPTH(p, 0.0f);
}

TEST(clamps_to_the_depth_range) {
    setup();
    glEnable(GL_DEPTH_CLAMP);
    glDepthRange(0.25, 0.75);
    px p = tri(5.0f, "vec4(1, 0, 0, 1)");
    CHECK_RED(p);
    CHECK_DEPTH(p, 0.75f);
    setup();
    glEnable(GL_DEPTH_CLAMP);
    glDepthRange(0.25, 0.75);
    p = tri(-5.0f, "vec4(1, 0, 0, 1)");
    CHECK_RED(p);
    CHECK_DEPTH(p, 0.25f);
    setup();
    glEnable(GL_DEPTH_CLAMP);
    glDepthRange(0.25, 0.75);
    p = tri(0.0f, "vec4(1, 0, 0, 1)");
    CHECK_DEPTH(p, 0.5f);
}

TEST(clamps_to_a_reversed_depth_range) {
    /* near > far: z = +1 maps to 0.2 (far), z = -1 to 0.8 (near); beyond them the depth is clamped to those. */
    setup();
    glEnable(GL_DEPTH_CLAMP);
    glDepthRange(0.8, 0.2);
    px p = tri(4.0f, "vec4(1, 0, 0, 1)");
    CHECK_RED(p);
    CHECK_DEPTH(p, 0.2f);
    setup();
    glEnable(GL_DEPTH_CLAMP);
    glDepthRange(0.8, 0.2);
    p = tri(-4.0f, "vec4(1, 0, 0, 1)");
    CHECK_RED(p);
    CHECK_DEPTH(p, 0.8f);
    setup();
    glEnable(GL_DEPTH_CLAMP);
    glDepthRange(0.8, 0.2);
    p = tri(0.0f, "vec4(1, 0, 0, 1)");
    CHECK_DEPTH(p, 0.5f);
}

TEST(an_empty_depth_range) {
    setup();
    glEnable(GL_DEPTH_CLAMP);
    glDepthRange(0.4, 0.4);
    px p = tri(3.0f, "vec4(1, 0, 0, 1)");
    CHECK_RED(p);
    CHECK_DEPTH(p, 0.4f);
}

TEST(a_program_without_a_fragment_shader_clamps) {
    /* Depth-only draw: colors masked, the depth still stored (the emulation draws it with a depth-only fragment stage). */
    setup();
    glEnable(GL_DEPTH_CLAMP);
    glColorMask(0, 0, 0, 0);
    px p = tri(2.0f, NULL);
    CHECK_DEPTH(p, 1.0f);
    CHECK(p.rgba[0] == 0 && p.rgba[1] == 0 && p.rgba[2] == 0);
    setup();
    glEnable(GL_DEPTH_CLAMP);
    glColorMask(0, 0, 0, 0);
    p = tri(-2.0f, NULL);
    CHECK_DEPTH(p, 0.0f);
    setup();
    glEnable(GL_DEPTH_CLAMP);
    glColorMask(0, 0, 0, 0);
    p = tri(0.5f, NULL);
    CHECK_DEPTH(p, 0.75f);
    CHECK_GL_OK();
}

TEST(the_depth_test_sees_the_clamped_depth) {
    setup();
    glEnable(GL_DEPTH_CLAMP);
    glDepthFunc(GL_ALWAYS);
    px p = tri(0.5f, "vec4(1, 0, 0, 1)"); /* depth 0.75, red */
    CHECK_RED(p);
    CHECK_DEPTH(p, 0.75f);
    glDepthFunc(GL_LESS);
    p = tri(3.0f, "vec4(0, 1, 0, 1)"); /* clamped to 1.0: fails against 0.75, stays red */
    CHECK_RED(p);
    CHECK_DEPTH(p, 0.75f);
    p = tri(-4.0f, "vec4(0, 0, 1, 1)"); /* clamped to 0.0: passes */
    CHECK(p.rgba[0] == 0 && p.rgba[1] == 0 && p.rgba[2] == 255);
    CHECK_DEPTH(p, 0.0f);
    p = tri(-8.0f, "vec4(1, 1, 0, 1)"); /* 0.0 again: not less than 0.0 */
    CHECK(p.rgba[2] == 255);
    CHECK_GL_OK();
}

TEST(points_and_lines_are_clamped) {
    setup();
    glEnable(GL_DEPTH_CLAMP);
    GLuint prog = make_program(2.5f, "vec4(1, 0, 0, 1)");
    glUseProgram(prog);
    glDrawArrays(GL_POINTS, 5, 1);
    px p = read_px(N / 2, N / 2);
    CHECK_RED(p);
    CHECK_DEPTH(p, 1.0f);
    setup();
    glEnable(GL_DEPTH_CLAMP);
    glDrawArrays(GL_LINES, 3, 2);
    p = read_px(N / 2, N / 2);
    CHECK_RED(p);
    CHECK_DEPTH(p, 1.0f);
    glUseProgram(0);
    glDeleteProgram(prog);
    CHECK_GL_OK();
}

TEST(a_shader_reading_the_fragment_position_gets_a_usable_depth) {
    /* gl_FragCoord.z of a clamped fragment is within the depth range (the shader sees the restored depth, not the
     * compressed one). */
    setup();
    glEnable(GL_DEPTH_CLAMP);
    px p = tri(2.0f, "vec4(gl_FragCoord.z, 0, 0, 1)");
    CHECK_DEPTH(p, 1.0f);
    CHECK(p.rgba[0] >= 250);
    setup();
    glEnable(GL_DEPTH_CLAMP);
    p = tri(0.0f, "vec4(gl_FragCoord.z, 0, 0, 1)");
    CHECK(p.rgba[0] >= 126 && p.rgba[0] <= 129);
}

/* layout(early_fragment_tests): the rasterized, clamped depth is what is tested and stored. Without side effects the draw
 * takes the plain path; with an image store the engine emulates the early tests (a depth pass, then the shader pass). */
TEST(early_fragment_tests_store_the_clamped_depth) {
    setup();
    glEnable(GL_DEPTH_CLAMP);
    GLuint prog = make_program_fs(2.0f, "#version 450 core\nlayout(early_fragment_tests) in;\nout vec4 c;\nvoid main() { c = vec4(1, 0, 0, 1); }\n");
    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    px p = read_px(3, 3);
    CHECK_RED(p);
    CHECK_DEPTH(p, 1.0f);
    glUseProgram(0);
    glDeleteProgram(prog);
    CHECK_GL_OK();
}

TEST(early_fragment_tests_with_an_image_store_store_the_clamped_depth) {
    setup();
    glEnable(GL_DEPTH_CLAMP);
    glDepthRange(0.25, 0.75);
    GLuint img;
    glGenTextures(1, &img);
    glBindTexture(GL_TEXTURE_2D, img);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, N, N);
    glBindImageTexture(1, img, 0, 0, 0, GL_WRITE_ONLY, GL_RGBA8);
    GLuint prog = make_program_fs(-3.0f, "#version 450 core\nlayout(early_fragment_tests) in;\nlayout(rgba8, binding = 1) writeonly uniform image2D img;\n"
                                          "out vec4 c;\nvoid main() { imageStore(img, ivec2(gl_FragCoord.xy), vec4(0, 1, 0, 1)); c = vec4(1, 0, 0, 1); }\n");
    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    px p = read_px(3, 3);
    CHECK_RED(p);
    CHECK_DEPTH(p, 0.25f);
    /* the image store ran for the fragments that passed the early tests */
    unsigned char texels[N * N * 4];
    glBindTexture(GL_TEXTURE_2D, img);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels);
    CHECK(texels[(3 * N + 3) * 4 + 1] == 255 && texels[(3 * N + 3) * 4] == 0);
    /* a second draw behind the stored depth (0.25 < the clamped far depth 0.75): GL_LESS fails, nothing is stored */
    glDepthFunc(GL_LESS);
    glDeleteProgram(prog);
    prog = make_program_fs(3.0f, "#version 450 core\nlayout(early_fragment_tests) in;\nlayout(rgba8, binding = 1) writeonly uniform image2D img;\n"
                                 "out vec4 c;\nvoid main() { imageStore(img, ivec2(gl_FragCoord.xy), vec4(0, 0, 1, 1)); c = vec4(0, 0, 1, 1); }\n");
    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    p = read_px(3, 3);
    CHECK_RED(p);
    CHECK_DEPTH(p, 0.25f);
    glBindTexture(GL_TEXTURE_2D, img);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels);
    CHECK(texels[(3 * N + 3) * 4 + 1] == 255 && texels[(3 * N + 3) * 4 + 2] == 0);
    glUseProgram(0);
    glDeleteProgram(prog);
    CHECK_GL_OK();
}

TEST(the_clamp_can_be_switched_off_again) {
    setup();
    glEnable(GL_DEPTH_CLAMP);
    px p = tri(2.0f, "vec4(1, 0, 0, 1)");
    CHECK_RED(p);
    setup();
    glDisable(GL_DEPTH_CLAMP);
    p = tri(2.0f, "vec4(1, 0, 0, 1)");
    CHECK_UNTOUCHED(p);
    setup();
    glEnable(GL_DEPTH_CLAMP);
    p = tri(2.0f, "vec4(1, 0, 0, 1)");
    CHECK_RED(p);
    CHECK_DEPTH(p, 1.0f);
}
