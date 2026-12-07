/* Per-viewport depth ranges with the depth test (KHR-GL46.viewport_array.depth_range_depth_test): 16 viewports of
 * 1x2 pixels, a geometry shader with 16 invocations selecting gl_ViewportIndex, R32F color + D32F depth targets. */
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
void glDrawArrays(GLenum, GLint, GLsizei);
void glGenVertexArrays(GLsizei, GLuint *);
void glBindVertexArray(GLuint);
void glGenFramebuffers(GLsizei, GLuint *);
void glBindFramebuffer(GLenum, GLuint);
void glFramebufferTexture2D(GLenum, GLenum, GLenum, GLuint, GLint);
void glViewportArrayv(GLuint, GLsizei, const GLfloat *);
void glDepthRangeIndexed(GLuint, GLdouble, GLdouble);
void glDepthRangeArrayv(GLuint, GLsizei, const GLdouble *);
void glClearDepth(GLdouble);
void glClear(GLbitfield);
void glEnable(GLenum);
void glDisable(GLenum);
#define GL_VERTEX_SHADER 0x8B31
#define GL_FRAGMENT_SHADER 0x8B30
#define GL_GEOMETRY_SHADER 0x8DD9
#define GL_COMPILE_STATUS 0x8B81
#define GL_LINK_STATUS 0x8B82
#define GL_POINTS 0x0000
#define GL_FRAMEBUFFER 0x8D40
#define GL_COLOR_ATTACHMENT0 0x8CE0
#define GL_DEPTH_ATTACHMENT 0x8D00
#define GL_R32F 0x822E
#define GL_RED 0x1903
#define GL_FLOAT 0x1406
#define GL_DEPTH_COMPONENT32F 0x8CAC
#define GL_DEPTH_TEST 0x0B71
#define GL_DEPTH_BUFFER_BIT 0x0100

static GLuint compile(GLenum type, const char *src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, NULL);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) { char log[1024]; glGetShaderInfoLog(s, sizeof log, NULL, log); FAILF("shader: %s", log); }
    return s;
}

static int g_variant;
static void run(int use_array) {
    const char *vs = "#version 450 core\nvoid main() {}\n";
    const char *gs =
        "#version 450 core\nlayout(points, invocations = 16) in;\nlayout(triangle_strip, max_vertices = 8) out;\n"
        "void main() {\n"
        "  const float top_z = 1.0; const float bottom_z = -1.0;\n"
        "  gl_ViewportIndex = gl_InvocationID; gl_Position = vec4(-1, -1, bottom_z, 1); EmitVertex();\n"
        "  gl_ViewportIndex = gl_InvocationID; gl_Position = vec4(-1, 0, bottom_z, 1); EmitVertex();\n"
        "  gl_ViewportIndex = gl_InvocationID; gl_Position = vec4(1, -1, bottom_z, 1); EmitVertex();\n"
        "  gl_ViewportIndex = gl_InvocationID; gl_Position = vec4(1, 0, bottom_z, 1); EmitVertex();\n"
        "  gl_ViewportIndex = gl_InvocationID; gl_Position = vec4(-1, 0, top_z, 1); EmitVertex();\n"
        "  gl_ViewportIndex = gl_InvocationID; gl_Position = vec4(-1, 1, top_z, 1); EmitVertex();\n"
        "  gl_ViewportIndex = gl_InvocationID; gl_Position = vec4(1, 0, top_z, 1); EmitVertex();\n"
        "  gl_ViewportIndex = gl_InvocationID; gl_Position = vec4(1, 1, top_z, 1); EmitVertex();\n"
        "  EndPrimitive();\n}\n";
    const char *fs = "#version 450 core\nout float c;\nvoid main() { c = gl_FragCoord.z; }\n";
    GLuint prog = glCreateProgram();
    glAttachShader(prog, compile(GL_VERTEX_SHADER, vs));
    glAttachShader(prog, compile(GL_GEOMETRY_SHADER, gs));
    glAttachShader(prog, compile(GL_FRAGMENT_SHADER, fs));
    glLinkProgram(prog);
    GLint ok = 0; glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    REQUIRE(ok);
    glUseProgram(prog);
    GLuint vao; glGenVertexArrays(1, &vao); glBindVertexArray(vao);
    GLuint tex[2];
    glGenTextures(2, tex);
    static float ddata[128 * 128];
    float cdata[32];
    for (int i = 0; i < 32; i++) cdata[i] = -1.0f;
    for (int i = 0; i < 128 * 128; i++) ddata[i] = -1.0f;
    glBindTexture(GL_TEXTURE_2D, tex[0]);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32F, 16, 2);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 16, 2, GL_RED, GL_FLOAT, cdata);
    glBindTexture(GL_TEXTURE_2D, tex[1]);
    int dsz = g_variant == 5 ? 32 : 128;
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT32F, dsz, dsz);
    if (g_variant != 6) glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, dsz, dsz, GL_DEPTH_COMPONENT, GL_FLOAT, ddata);
    GLuint fbo; glGenFramebuffers(1, &fbo); glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[0], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, tex[1], 0);
    GLfloat vp[64]; GLdouble dr[32];
    for (int i = 0; i < 16; i++) {
        vp[i * 4] = (float)i; vp[i * 4 + 1] = 0; vp[i * 4 + 2] = 1; vp[i * 4 + 3] = 2;
        dr[i * 2] = i / 16.0; dr[i * 2 + 1] = 1.0 - i / 16.0;
    }
    glViewportArrayv(0, 16, vp);
    if (use_array) glDepthRangeArrayv(0, 16, dr);
    else for (int i = 0; i < 16; i++) glDepthRangeIndexed((GLuint)i, dr[i * 2], dr[i * 2 + 1]);
    glEnable(GL_DEPTH_TEST);
    CHECK_GL_OK();
    for (int call = 0; call < 18; call++) {
        float depth = call / 16.0f;
        float dbg[32];
        if (call == 0 && g_variant == 1) glFinish();
        if (call == 0 && g_variant == 2) glFlush();
        if (call == 0 && g_variant == 3) { glBindTexture(GL_TEXTURE_2D, tex[0]); glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_FLOAT, dbg); }
        if (call == 0 && g_variant == 4) { glBindTexture(GL_TEXTURE_2D, tex[1]); glGetTexImage(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT, GL_FLOAT, ddata); }
        if (call == 0) printf("      variant %d start\n", g_variant);
        glClearDepth(depth);
        glClear(GL_DEPTH_BUFFER_BIT);
        glDrawArrays(GL_POINTS, 0, 1);
        CHECK_GL_OK();
        float out[32];
        /* bottom row: near values, top row: far values; both must be less than the clear depth */
        glBindTexture(GL_TEXTURE_2D, tex[0]);
        dump_debug_log("draw");
        glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_FLOAT, out);
        dump_debug_log("after readback");
        if (call < 1) { printf("      call %d:", call); for (int i = 0; i < 32; i++) printf(" %.3g", out[i]); printf("\n"); }
        for (int i = 0; i < 16; i++) {
            float n = out[i], f = out[i + 16];
            if (depth <= n || depth <= f) { FAILF("draw %d (clear %g) viewport %d: got [%g, %g]", call, depth, i, n, f); break; }
        }
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

TEST(depth_range_indexed) { g_variant = 0; run(0); }
TEST(variant_finish) { g_variant = 1; run(0); }
TEST(variant_flush) { g_variant = 2; run(0); }
TEST(variant_color_readback) { g_variant = 3; run(0); }
TEST(variant_small_depth) { g_variant = 5; run(0); }
TEST(variant_no_depth_upload) { g_variant = 6; run(0); }
TEST(variant_depth_readback) { g_variant = 4; run(0); }
