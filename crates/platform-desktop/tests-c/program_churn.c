/* Many short-lived programs in one context, as glcts does (create, run once, delete; names are reused): every
 * program's results must be its own. KHR-GL46.constant_expressions failed after ~40 cases in compute, geometry and
 * tessellation stages (results 0) while vertex / fragment cases kept passing. */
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
void glGetBufferSubData(GLenum, GLintptr, GLsizeiptr, void *);
void glDispatchCompute(GLuint, GLuint, GLuint);
void glMemoryBarrier(GLbitfield);
void glPatchParameteri(GLenum, GLint);
void glGenVertexArrays(GLsizei, GLuint *);
void glBindVertexArray(GLuint);
void glDeleteVertexArrays(GLsizei, const GLuint *);
#define GL_VERTEX_SHADER 0x8B31
#define GL_FRAGMENT_SHADER 0x8B30
#define GL_GEOMETRY_SHADER 0x8DD9
#define GL_TESS_CONTROL_SHADER 0x8E88
#define GL_TESS_EVALUATION_SHADER 0x8E87
#define GL_COMPUTE_SHADER 0x91B9
#define GL_COMPILE_STATUS 0x8B81
#define GL_LINK_STATUS 0x8B82
#define GL_POINTS 0x0000
#define GL_PATCHES 0x000E
#define GL_PATCH_VERTICES 0x8E72
#define GL_SHADER_STORAGE_BUFFER 0x90D2
#define GL_RASTERIZER_DISCARD 0x8C89
#define GL_DYNAMIC_DRAW 0x88E8
#define GL_ALL_BARRIER_BITS 0xFFFFFFFFu

static GLuint shader(GLenum type, const char *src) {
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

static GLuint program(const GLenum *types, const char **srcs, int n) {
    GLuint p = glCreateProgram();
    GLuint sh[5];
    for (int i = 0; i < n; i++) glAttachShader(p, sh[i] = shader(types[i], srcs[i]));
    glLinkProgram(p);
    for (int i = 0; i < n; i++) glDeleteShader(sh[i]);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetProgramInfoLog(p, sizeof log, NULL, log);
        FAILF("link: %s", log);
    }
    return p;
}

#define SSBO "layout(std430, binding = 0) buffer B { int v; } b;\n"
static const char *VS_PASS = "#version 450\nvoid main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }\n";
static const char *FS = "#version 450\nlayout(location = 0) out vec4 c;\nvoid main() { c = vec4(1.0); }\n";

/* stage: 0 compute, 1 geometry, 2 tess control, 3 tess eval, 4 vertex */
static int run_once(int stage, int value) {
    char body[512];
    GLuint buf, vao, p = 0;
    int zero = 0, got = -1;
    static GLuint kept;
    if (getenv("CHURN_KEEP_BUF") && kept) buf = kept; else glGenBuffers(1, &buf);
    GLuint was_kept = kept;
    kept = buf;
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    if (!(getenv("CHURN_NODATA") && was_kept == buf)) glBufferData(GL_SHADER_STORAGE_BUFFER, 4, &zero, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    if (stage == 0) {
        snprintf(body, sizeof body, "#version 450\nlayout(local_size_x = 1) in;\n" SSBO "const int K = %d;\nvoid main() { b.v = abs(-K); }\n", value);
        const GLenum t[] = {GL_COMPUTE_SHADER};
        const char *s[] = {body};
        p = program(t, s, 1);
        glUseProgram(p);
        glDispatchCompute(1, 1, 1);
    } else if (stage == 1) {
        snprintf(body, sizeof body, "#version 450\nlayout(points) in;\nlayout(points, max_vertices = 1) out;\n" SSBO "const int K = %d;\n"
                 "void main() { b.v = abs(-K); gl_Position = vec4(0.0); EmitVertex(); }\n", value);
        const GLenum t[] = {GL_VERTEX_SHADER, GL_GEOMETRY_SHADER, GL_FRAGMENT_SHADER};
        const char *s[] = {VS_PASS, body, FS};
        p = program(t, s, 3);
        glUseProgram(p);
        glEnable(GL_RASTERIZER_DISCARD);
        glDrawArrays(GL_POINTS, 0, 1);
        glDisable(GL_RASTERIZER_DISCARD);
    } else if (stage == 2 || stage == 3) {
        char other[512];
        const char *tcs_fmt = "#version 450\nlayout(vertices = 1) out;\n%sconst int K = %d;\nvoid main() { %s gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0;"
                              " gl_TessLevelOuter[2] = 1.0; gl_TessLevelOuter[3] = 1.0; gl_TessLevelInner[0] = 1.0; gl_TessLevelInner[1] = 1.0; }\n";
        const char *tes_fmt = getenv("CHURN_TRI") ? "#version 450\nlayout(triangles, point_mode) in;\n%sconst int K = %d;\nvoid main() { %s gl_Position = vec4(0.0); }\n" : "#version 450\nlayout(isolines, point_mode) in;\n%sconst int K = %d;\nvoid main() { %s gl_Position = vec4(0.0); }\n";
        if (stage == 2) {
            snprintf(body, sizeof body, tcs_fmt, SSBO, value, "b.v = abs(-K);");
            snprintf(other, sizeof other, tes_fmt, "", value, "");
        } else {
            snprintf(other, sizeof other, tcs_fmt, "", value, "");
            snprintf(body, sizeof body, tes_fmt, SSBO, value, "b.v = abs(-K);");
        }
        const GLenum t[] = {GL_VERTEX_SHADER, GL_TESS_CONTROL_SHADER, GL_TESS_EVALUATION_SHADER, GL_FRAGMENT_SHADER};
        const char *s[] = {VS_PASS, stage == 2 ? body : other, stage == 2 ? other : body, FS};
        p = program(t, s, 4);
        glUseProgram(p);
        glPatchParameteri(GL_PATCH_VERTICES, 1);
        if (!getenv("CHURN_NODISCARD")) glEnable(GL_RASTERIZER_DISCARD);
        glDrawArrays(GL_PATCHES, 0, 1);
        glDisable(GL_RASTERIZER_DISCARD);
    } else {
        snprintf(body, sizeof body, "#version 450\n" SSBO "const int K = %d;\nvoid main() { b.v = abs(-K); gl_Position = vec4(0.0, 0.0, 0.0, 1.0); gl_PointSize = 1.0; }\n", value);
        const GLenum t[] = {GL_VERTEX_SHADER, GL_FRAGMENT_SHADER};
        const char *s[] = {body, FS};
        p = program(t, s, 2);
        glUseProgram(p);
        glEnable(GL_RASTERIZER_DISCARD);
        glDrawArrays(GL_POINTS, 0, 1);
        glDisable(GL_RASTERIZER_DISCARD);
    }
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    if (getenv("CHURN_FINISH")) glFinish();
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 4, &got);
    glUseProgram(0);
    if (!getenv("CHURN_KEEP_PROG")) glDeleteProgram(p);
    if (!getenv("CHURN_KEEP_BUF")) glDeleteBuffers(1, &buf);
    glBindVertexArray(0);
    glDeleteVertexArrays(1, &vao);
    return got;
}

/* Interleaved like glcts: compute, geometry, tess control, tess eval, vertex for each case. */
TEST(many_programs_each_see_their_own_results) {
    const char *names[] = {"compute", "geometry", "tess_control", "tess_eval", "vertex"};
    int fails = 0;
    for (int i = 0; i < 60 && fails < 12; i++) {
        for (int st = 0; st < 5; st++) {
            if (getenv("CHURN_STAGE") && atoi(getenv("CHURN_STAGE")) != st) continue;
            int want = 1000 + i * 10 + st;
            int got = run_once(st, want);
            if (got != want) { FAILF("case %d %s: got %d, expected %d", i, names[st], got, want); fails++; }
            GLenum e = glGetError();
            if (e) { FAILF("case %d %s: GL error 0x%x", i, names[st], e); fails++; }
        }
    }
}
