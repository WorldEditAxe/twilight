/* Draw and dispatch tests on the default framebuffer: triangles (positions from gl_VertexID, so no vertex arrays are
 * needed), indexed draws, instancing, a UBO, a sampled texture, compute writing an SSBO, an indirect draw, depth,
 * blending, scissor and primitive restart. */
#include "check.h"

#define W CTX_W
#define H CTX_H

typedef char GLchar_t;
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
void glDrawArraysInstanced(GLenum, GLint, GLsizei, GLsizei);
void glDrawElements(GLenum, GLsizei, GLenum, const void *);
void glDrawArraysIndirect(GLenum, const void *);
void glDispatchCompute(GLuint, GLuint, GLuint);
void glMemoryBarrier(GLbitfield);
void glBlendFunc(GLenum, GLenum);
void glDepthFunc(GLenum);
void glClearDepth(GLdouble);
void glTexParameteri(GLenum, GLenum, GLint);
void glActiveTexture(GLenum);
void glGetBufferSubData(GLenum, GLintptr, GLsizeiptr, void *);
void glGenVertexArrays(GLsizei, GLuint *);
void glBindVertexArray(GLuint);
void glVertexAttribPointer(GLuint, GLint, GLenum, GLboolean, GLsizei, const void *);
void glEnableVertexAttribArray(GLuint);
void glVertexAttribDivisor(GLuint, GLuint);
void glVertexAttrib4f(GLuint, GLfloat, GLfloat, GLfloat, GLfloat);
#define GL_FLOAT 0x1406
#define GL_VERTEX_SHADER 0x8B31
#define GL_FRAGMENT_SHADER 0x8B30
#define GL_COMPUTE_SHADER 0x91B9
#define GL_COMPILE_STATUS 0x8B81
#define GL_LINK_STATUS 0x8B82
#define GL_TRIANGLES 0x0004
#define GL_TRIANGLE_STRIP 0x0005
#define GL_UNSIGNED_BYTE 0x1401
#define GL_UNSIGNED_SHORT 0x1403
#define GL_UNSIGNED_INT 0x1405
#define GL_DEPTH_BUFFER_BIT 0x0100
#define GL_DEPTH_TEST 0x0B71
#define GL_LESS 0x0201
#define GL_BLEND 0x0BE2
#define GL_SRC_ALPHA 0x0302
#define GL_ONE_MINUS_SRC_ALPHA 0x0303
#define GL_UNIFORM_BUFFER 0x8A11
#define GL_SHADER_STORAGE_BUFFER 0x90D2
#define GL_ELEMENT_ARRAY_BUFFER 0x8893
#define GL_DRAW_INDIRECT_BUFFER 0x8F3F
#define GL_STATIC_DRAW 0x88E4
#define GL_DYNAMIC_DRAW 0x88E8
#define GL_SHADER_STORAGE_BARRIER_BIT 0x2000
#define GL_PRIMITIVE_RESTART_FIXED_INDEX 0x8D69
#define GL_TEXTURE_2D 0x0DE1
#define GL_TEXTURE_MIN_FILTER 0x2801
#define GL_TEXTURE_MAG_FILTER 0x2800
#define GL_NEAREST 0x2600
#define GL_RGBA8 0x8058
#define GL_TEXTURE0 0x84C0

typedef struct { uint8_t r, g, b, a; } px_t;

static GLuint compile(GLenum type, const char *src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, NULL);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetShaderInfoLog(s, sizeof log, NULL, log);
        FAILF("shader: %s", log);
    }
    return s;
}

static GLuint program(const char *vs, const char *fs) {
    GLuint p = glCreateProgram();
    glAttachShader(p, compile(GL_VERTEX_SHADER, vs));
    glAttachShader(p, compile(GL_FRAGMENT_SHADER, fs));
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetProgramInfoLog(p, sizeof log, NULL, log);
        FAILF("link: %s", log);
    }
    return p;
}

/* A full-screen triangle at depth z with a constant color. */
static char vsbuf[512];
static const char *tri_vs(const char *z) {
    snprintf(vsbuf, sizeof vsbuf,
             "#version 450\nvoid main() {\n"
             "  vec2 p[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));\n"
             "  gl_Position = vec4(p[gl_VertexID], %s, 1.0); }\n", z);
    return vsbuf;
}

static const char *color_fs(const char *rgba) {
    static char b[256];
    snprintf(b, sizeof b, "#version 450\nlayout(location = 0) out vec4 c;\nvoid main() { c = vec4(%s); }\n", rgba);
    return b;
}

static px_t pixel(int x, int y) {
    px_t p = {0, 0, 0, 0};
    glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &p);
    return p;
}

static int near_px(px_t p, int r, int g, int b, int a) {
    return abs(p.r - r) <= 2 && abs(p.g - g) <= 2 && abs(p.b - b) <= 2 && abs(p.a - a) <= 2;
}

#define CHECK_PX(X, Y, R, G, B, A)                                                                 \
    do { px_t p_ = pixel((X), (Y)); if (!near_px(p_, (R), (G), (B), (A)))                          \
        FAILF("pixel (%d,%d) = (%d,%d,%d,%d), expected (%d,%d,%d,%d)", (X), (Y), p_.r, p_.g, p_.b, p_.a, (R), (G), (B), (A)); } while (0)

/* Core profile draws need a bound vertex array object. */
static GLuint the_vao;

static void reset(void) {
    if (!the_vao) glGenVertexArrays(1, &the_vao);
    glBindVertexArray(the_vao);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
    glUseProgram(0);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
    while (glGetError() != GL_NO_ERROR) {}
}

TEST(draw_triangle) {
    reset();
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(program(tri_vs("0.0"), color_fs("1.0, 0.0, 0.0, 1.0")));
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_GL_OK();
    CHECK_PX(1, 1, 255, 0, 0, 255);
    CHECK_PX(32, 32, 255, 0, 0, 255);
    CHECK_PX(62, 62, 255, 0, 0, 255);
}

static const char *quad_vs =
    "#version 450\nvoid main() {\n"
    "  vec2 p[4] = vec2[4](vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0), vec2(1.0, 1.0));\n"
    "  gl_Position = vec4(p[gl_VertexID & 3], 0.0, 1.0); }\n";

static void indexed_quad(GLenum type, const void *data, size_t bytes) {
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, bytes, data, GL_STATIC_DRAW);
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(program(quad_vs, color_fs("1.0, 0.0, 0.0, 1.0")));
    glDrawElements(GL_TRIANGLES, 6, type, (const void *)0);
    CHECK_GL_OK();
    CHECK_PX(2, 2, 255, 0, 0, 255);
    CHECK_PX(60, 3, 255, 0, 0, 255);
    CHECK_PX(30, 60, 255, 0, 0, 255);
}

TEST(draw_indexed_u8) {
    reset();
    const uint8_t idx[6] = {0, 1, 2, 2, 1, 3};
    indexed_quad(GL_UNSIGNED_BYTE, idx, sizeof idx);
}

TEST(draw_indexed_u16) {
    reset();
    const uint16_t idx[6] = {0, 1, 2, 2, 1, 3};
    indexed_quad(GL_UNSIGNED_SHORT, idx, sizeof idx);
}

TEST(draw_indexed_u32) {
    reset();
    const uint32_t idx[6] = {0, 1, 2, 2, 1, 3};
    indexed_quad(GL_UNSIGNED_INT, idx, sizeof idx);
}

TEST(draw_instanced) {
    reset();
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    const char *vs =
        "#version 450\nflat out int inst;\nvoid main() {\n"
        "  vec2 p[3] = vec2[3](vec2(0.0, -1.0), vec2(1.0, -1.0), vec2(0.0, 3.0));\n"
        "  gl_Position = vec4(p[gl_VertexID].x - float(gl_InstanceID), p[gl_VertexID].y, 0.0, 1.0); inst = gl_InstanceID; }\n";
    const char *fs = "#version 450\nflat in int inst;\nlayout(location = 0) out vec4 c;\nvoid main() { c = inst == 0 ? vec4(1.0, 0.0, 0.0, 1.0) : vec4(0.0, 0.0, 1.0, 1.0); }\n";
    glUseProgram(program(vs, fs));
    glDrawArraysInstanced(GL_TRIANGLES, 0, 3, 2);
    CHECK_GL_OK();
    CHECK_PX(48, 32, 255, 0, 0, 255);
    CHECK_PX(16, 32, 0, 0, 255, 255);
}

TEST(draw_uniform_block) {
    reset();
    const char *fs = "#version 450\nlayout(std140, binding = 0) uniform U { vec4 col; };\nlayout(location = 0) out vec4 c;\nvoid main() { c = col; }\n";
    float col[4] = {0.0f, 1.0f, 1.0f, 1.0f};
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_UNIFORM_BUFFER, b);
    glBufferData(GL_UNIFORM_BUFFER, sizeof col, col, GL_STATIC_DRAW);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, b);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(program(tri_vs("0.0"), fs));
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_GL_OK();
    CHECK_PX(10, 10, 0, 255, 255, 255);
}

TEST(draw_sampled_texture) {
    reset();
    const uint8_t texels[8] = {255, 0, 0, 255, 0, 0, 255, 255};
    GLuint t;
    glGenTextures(1, &t);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    const char *fs = "#version 450\nlayout(binding = 0) uniform sampler2D tex;\nlayout(location = 0) out vec4 c;\n"
                     "void main() { c = texelFetch(tex, ivec2(int(gl_FragCoord.x) / 32, 0), 0); }\n";
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(program(tri_vs("0.0"), fs));
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_GL_OK();
    CHECK_PX(8, 8, 255, 0, 0, 255);
    CHECK_PX(50, 8, 0, 0, 255, 255);
}

TEST(compute_writes_ssbo) {
    reset();
    const char *cs = "#version 450\nlayout(local_size_x = 4) in;\nlayout(std430, binding = 0) buffer B { uint d[]; };\n"
                     "void main() { d[gl_GlobalInvocationID.x] = gl_GlobalInvocationID.x * 3u + 1u; }\n";
    GLuint p = glCreateProgram();
    glAttachShader(p, compile(GL_COMPUTE_SHADER, cs));
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    REQUIRE(ok);
    uint32_t zero[4] = {0, 0, 0, 0};
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, b);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof zero, zero, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, b);
    glUseProgram(p);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    uint32_t out[4] = {9, 9, 9, 9};
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof out, out);
    CHECK_GL_OK();
    CHECK_EQ_INT(out[0], 1);
    CHECK_EQ_INT(out[1], 4);
    CHECK_EQ_INT(out[2], 7);
    CHECK_EQ_INT(out[3], 10);
}

TEST(draw_arrays_indirect) {
    reset();
    const uint32_t cmd[4] = {3, 1, 0, 0};
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, b);
    glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof cmd, cmd, GL_STATIC_DRAW);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(program(tri_vs("0.0"), color_fs("0.0, 1.0, 0.0, 1.0")));
    glDrawArraysIndirect(GL_TRIANGLES, (const void *)0);
    CHECK_GL_OK();
    CHECK_PX(30, 30, 0, 255, 0, 255);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
}

TEST(draw_depth_test) {
    reset();
    glClearColor(0, 0, 0, 1);
    glClearDepth(1.0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glUseProgram(program(tri_vs("-0.5"), color_fs("1.0, 0.0, 0.0, 1.0")));
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glUseProgram(program(tri_vs("0.5"), color_fs("0.0, 1.0, 0.0, 1.0")));
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_GL_OK();
    CHECK_PX(20, 20, 255, 0, 0, 255);
}

TEST(draw_blend) {
    reset();
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glUseProgram(program(tri_vs("0.0"), color_fs("1.0, 0.0, 0.0, 0.5")));
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_GL_OK();
    CHECK_PX(20, 20, 128, 0, 128, 191);
}

TEST(draw_scissor) {
    reset();
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_SCISSOR_TEST);
    glScissor(16, 16, 8, 8);
    glUseProgram(program(tri_vs("0.0"), color_fs("1.0, 0.0, 0.0, 1.0")));
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_GL_OK();
    CHECK_PX(20, 20, 255, 0, 0, 255);
    CHECK_PX(10, 10, 0, 0, 255, 255);
    CHECK_PX(30, 30, 0, 0, 255, 255);
}

TEST(draw_primitive_restart) {
    reset();
    const uint16_t idx[7] = {0, 1, 2, 0xffff, 2, 1, 3};
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx, idx, GL_STATIC_DRAW);
    glEnable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(program(quad_vs, color_fs("1.0, 0.0, 0.0, 1.0")));
    glDrawElements(GL_TRIANGLES, 7, GL_UNSIGNED_SHORT, (const void *)0);
    CHECK_GL_OK();
    CHECK_PX(2, 2, 255, 0, 0, 255);
    CHECK_PX(60, 60, 255, 0, 0, 255);
}

/* Positions from a vertex buffer, a per-instance color (divisor 1) from a second one, and a current attribute value
 * for a disabled array. */
TEST(draw_vertex_attribs) {
    reset();
    GLuint vao, b[2];
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    const float pos[6] = {-1.0f, -1.0f, 0.0f, -1.0f, -1.0f, 3.0f};
    const float col[8] = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f};
    glGenBuffers(2, b);
    glBindBuffer(GL_ARRAY_BUFFER, b[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof pos, pos, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, 0, 0, (const void *)0);
    glEnableVertexAttribArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, b[1]);
    glBufferData(GL_ARRAY_BUFFER, sizeof col, col, GL_STATIC_DRAW);
    glVertexAttribPointer(1, 4, GL_FLOAT, 0, 0, (const void *)0);
    glEnableVertexAttribArray(1);
    glVertexAttribDivisor(1, 1);
    glVertexAttrib4f(2, 0.0f, 1.0f, 0.0f, 0.0f);
    const char *vs =
        "#version 450\nlayout(location = 0) in vec2 p;\nlayout(location = 1) in vec4 c;\nlayout(location = 2) in vec4 g;\n"
        "out vec4 col;\nvoid main() { gl_Position = vec4(p.x + float(gl_InstanceID), p.y, 0.0, 1.0); col = c + g; }\n";
    const char *fs = "#version 450\nin vec4 col;\nlayout(location = 0) out vec4 o;\nvoid main() { o = col; }\n";
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(program(vs, fs));
    glDrawArraysInstanced(GL_TRIANGLES, 0, 3, 2);
    CHECK_GL_OK();
    CHECK_PX(16, 32, 255, 255, 0, 255);
    CHECK_PX(48, 32, 0, 255, 255, 255);
    glBindVertexArray(0);
}
