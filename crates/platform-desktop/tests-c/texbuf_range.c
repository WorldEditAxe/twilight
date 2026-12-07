/* glTexBufferRange with float formats read by a vertex shader and captured by transform feedback
 * (KHR-GL46.texture_buffer.texture_buffer_texture_buffer_range: the float formats read back 0). */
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
void glUseProgram(GLuint);
void glDrawArrays(GLenum, GLint, GLsizei);
void glTransformFeedbackVaryings(GLuint, GLsizei, const char *const *, GLenum);
void glBeginTransformFeedback(GLenum);
void glEndTransformFeedback(void);
void glGenVertexArrays(GLsizei, GLuint *);
void glBindVertexArray(GLuint);
void glBufferData(GLenum, GLsizeiptr, const void *, GLenum);
void glBindBufferBase(GLenum, GLuint, GLuint);
void glTexBufferRange(GLenum, GLenum, GLuint, GLintptr, GLsizeiptr);
void glEnable(GLenum);
void glDisable(GLenum);
void glActiveTexture(GLenum);
#define GL_VERTEX_SHADER 0x8B31
#define GL_COMPILE_STATUS 0x8B81
#define GL_LINK_STATUS 0x8B82
#define GL_POINTS 0x0000
#define GL_INTERLEAVED_ATTRIBS 0x8C8C
#define GL_TEXTURE_BUFFER 0x8C2A
#define GL_TRANSFORM_FEEDBACK_BUFFER 0x8C8E
#define GL_RASTERIZER_DISCARD 0x8C89
#define GL_STATIC_DRAW 0x88E4
#define GL_DYNAMIC_COPY 0x88EA
#define GL_R8 0x8229
#define GL_RG8 0x822B
#define GL_RGBA8 0x8058
#define GL_R16F 0x822D
#define GL_R32F 0x822E
#define GL_RG32F 0x8230

static int g_int;
static float fetch(GLenum fmt, size_t offset, const unsigned char *src, size_t srcn, int comps, float *out) {
    GLuint tbo, tex, tf, vao;
    glGenBuffers(1, &tbo);
    glBindBuffer(GL_TEXTURE_BUFFER, tbo);
    glBufferData(GL_TEXTURE_BUFFER, (GLsizeiptr)srcn, src, GL_STATIC_DRAW);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    size_t sz = fmt == GL_R8 ? 1 : fmt == GL_RG8 ? 2 : fmt == GL_RGBA8 ? 4 : fmt == GL_R16F ? 2 : fmt == GL_R32F ? 4 : 8;
    glTexBufferRange(GL_TEXTURE_BUFFER, fmt, tbo, (GLintptr)offset, (GLsizeiptr)sz);
    CHECK_GL_OK();
    glGenBuffers(1, &tf);
    glBindBuffer(0x8892, tf);
    float zero[4] = {-5, -5, -5, -5};
    glBufferData(0x8892, sizeof zero, zero, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, tf);
    glGenVertexArrays(1, &vao); glBindVertexArray(vao);
    const char *vs = g_int ? "#version 450 core\nuniform isamplerBuffer s;\nout int v;\nvoid main() { v = texelFetch(s, 0).x; gl_Position = vec4(0); }" : comps == 1 ? "#version 450 core\nuniform samplerBuffer s;\nout float v;\nvoid main() { v = texelFetch(s, 0).x; gl_Position = vec4(0); }"
        : comps == 2 ? "#version 450 core\nuniform samplerBuffer s;\nout vec2 v;\nvoid main() { v = texelFetch(s, 0).xy; gl_Position = vec4(0); }"
        : "#version 450 core\nuniform samplerBuffer s;\nout vec4 v;\nvoid main() { v = texelFetch(s, 0); gl_Position = vec4(0); }";
    GLuint sh = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(sh, 1, &vs, NULL); glCompileShader(sh);
    GLuint p = glCreateProgram(); glAttachShader(p, sh);
    const char *vars[] = {"v"};
    glTransformFeedbackVaryings(p, 1, vars, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(p);
    GLint ok = 0; glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) { FAILF("link"); return 0; }
    glUseProgram(p);
    glEnable(GL_RASTERIZER_DISCARD);
    glBeginTransformFeedback(GL_POINTS);
    glDrawArrays(GL_POINTS, 0, 1);
    glEndTransformFeedback();
    glDisable(GL_RASTERIZER_DISCARD);
    glFinish();
    dump_debug_log("after");
    float res[4] = {-9, -9, -9, -9};
    glGetBufferSubData(GL_TRANSFORM_FEEDBACK_BUFFER, 0, (GLsizeiptr)(sizeof(float) * comps), res);
    for (int i = 0; i < comps; i++) out[i] = res[i];
    return res[0];
}

TEST(float_formats_at_offsets) {
    unsigned char data[1024];
    memset(data, 0, sizeof data);
    for (size_t off = 0; off < 1024; off += 256) {
        float *f = (float *)(data + off);
        f[0] = 1.0f; f[1] = 1.0f; f[2] = 1.0f; f[3] = 1.0f;
    }
    /* R32F / RG32F with floats 1.0; R8 / RG8 / RGBA8 with 255; R16F with half 1.0 */
    GLenum fmts[] = {GL_R32F, GL_RG32F, GL_RGBA8, GL_R8, GL_RG8, GL_R16F};
    int comps[] = {1, 2, 4, 1, 2, 1};
    for (int f = 0; f < 6; f++) {
        for (size_t off = 0; off < 1024; off += 512) {
            unsigned char buf[1024];
            memcpy(buf, data, sizeof buf);
            if (fmts[f] == GL_RGBA8 || fmts[f] == GL_R8 || fmts[f] == GL_RG8) memset(buf + off, 255, 16);
            if (fmts[f] == GL_R16F) { unsigned short h = 0x3c00; for (int i = 0; i < 8; i++) memcpy(buf + off + 2 * i, &h, 2); }
            float out[4] = {0};
            fetch(fmts[f], off, buf, sizeof buf, comps[f], out);
            int bad = 0;
            for (int c = 0; c < comps[f]; c++) if (out[c] != 1.0f) bad = 1;
            if (bad) FAILF("format 0x%x offset %zu: %g %g %g %g", fmts[f], off, out[0], out[1], out[2], out[3]);
        }
    }
}

TEST(int_format_at_offsets) {
    unsigned char data[1024];
    memset(data, 0, sizeof data);
    for (size_t off = 0; off < 1024; off += 512) { int *f = (int *)(data + off); f[0] = 1; }
    g_int = 1;
    float out[4] = {0};
    fetch(0x8235 /*R32I*/, 512, data, sizeof data, 1, out);
    int bits; memcpy(&bits, &out[0], 4);
    if (bits != 1) FAILF("R32I: %d", bits);
    g_int = 0;
}
