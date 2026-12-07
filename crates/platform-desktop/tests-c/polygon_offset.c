/* Polygon offset (GL 4.6 14.6.5), the C port of test/gl-polygon-offset.test.ts: one unit is a constant, resolvable
 * difference of fixed-point depth buffers (also near z = 0), glPolygonOffsetClamp, and GL_POLYGON_OFFSET_LINE. */
#include "check.h"
#include <math.h>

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
void glDepthFunc(GLenum);
void glClearDepth(GLdouble);
void glGenVertexArrays(GLsizei, GLuint *);
void glBindVertexArray(GLuint);
void glGenFramebuffers(GLsizei, GLuint *);
void glBindFramebuffer(GLenum, GLuint);
void glFramebufferRenderbuffer(GLenum, GLenum, GLenum, GLuint);
void glGenRenderbuffers(GLsizei, GLuint *);
void glBindRenderbuffer(GLenum, GLuint);
void glRenderbufferStorage(GLenum, GLenum, GLsizei, GLsizei);
GLint glGetUniformLocation(GLuint, const char *);
void glUniform1f(GLint, GLfloat);
void glPolygonOffset(GLfloat, GLfloat);
void glPolygonOffsetClamp(GLfloat, GLfloat, GLfloat);
void glPolygonMode(GLenum, GLenum);
void glLineWidth(GLfloat);
void glViewport(GLint, GLint, GLsizei, GLsizei);
#define GL_FLOAT 0x1406
#define GL_VERTEX_SHADER 0x8B31
#define GL_FRAGMENT_SHADER 0x8B30
#define GL_COMPILE_STATUS 0x8B81
#define GL_LINK_STATUS 0x8B82
#define GL_TRIANGLES 0x0004
#define GL_DEPTH_BUFFER_BIT 0x0100
#define GL_DEPTH_TEST 0x0B71
#define GL_ALWAYS 0x0207
#define GL_RGBA8 0x8058
#define GL_FRAMEBUFFER 0x8D40
#define GL_COLOR_ATTACHMENT0 0x8CE0
#define GL_DEPTH_ATTACHMENT 0x8D00
#define GL_POLYGON_OFFSET_POINT 0x2A01
#define GL_POLYGON_OFFSET_LINE 0x2A02
#define GL_POLYGON_OFFSET_FILL 0x8037
#define GL_FRONT_AND_BACK 0x0408
#define GL_LINE 0x1B01
#define GL_FILL 0x1B02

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

static const char *VS =
    "#version 330 core\nuniform float z;\n"
    "void main() { vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0); gl_Position = vec4(p, z, 1.0); }\n";
static const char *FS = "#version 330 core\nuniform vec4 c; out vec4 o; void main() { o = c; }\n";

static GLint zloc;

/* A 16x16 framebuffer with an RGBA8 color and a `depth_format` depth renderbuffer. */
static void setup(GLenum depth_format) {
    static GLuint vao;
    if (!vao) glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    GLuint fb, rb[2];
    glGenFramebuffers(1, &fb);
    glBindFramebuffer(GL_FRAMEBUFFER, fb);
    glGenRenderbuffers(2, rb);
    glBindRenderbuffer(GL_RENDERBUFFER, rb[0]);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, 16, 16);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb[0]);
    glBindRenderbuffer(GL_RENDERBUFFER, rb[1]);
    glRenderbufferStorage(GL_RENDERBUFFER, depth_format, 16, 16);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rb[1]);
    glViewport(0, 0, 16, 16);
    GLuint p = program(VS, FS);
    glUseProgram(p);
    zloc = glGetUniformLocation(p, "z");
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_ALWAYS);
    glDisable(GL_POLYGON_OFFSET_FILL);
    glDisable(GL_POLYGON_OFFSET_LINE);
    glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
    glClearDepth(1);
    while (glGetError() != GL_NO_ERROR) {}
}

static float depth_after(float zv) {
    glClear(GL_DEPTH_BUFFER_BIT | GL_COLOR_BUFFER_BIT);
    glUniform1f(zloc, zv);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    float d = -1;
    glReadPixels(5, 5, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d);
    return d;
}

static void units_case(GLenum fmt, double r, double q) {
    setup(fmt);
    static const float zs[] = {-0.999999f, 0.0f, 0.9f};
    for (int i = 0; i < 3; i++) {
        float zv = zs[i];
        glDisable(GL_POLYGON_OFFSET_FILL);
        float base = depth_after(zv);
        glEnable(GL_POLYGON_OFFSET_FILL);
        glPolygonOffset(0, 1);
        float up = depth_after(zv);
        glPolygonOffset(0, -2.5f);
        float down = depth_after(zv);
        double want_base = (zv * 0.5 + 0.5);
        if (fabs(base - want_base) > 2 * q) FAILF("fmt 0x%x z %g: base %.9g, expected about %.9g", fmt, zv, base, want_base);
        if (fabs(up - base - r) > q * 1.01) FAILF("fmt 0x%x units 1 at z %g: up %.9g base %.9g, |up - base - r| = %.9g > %.9g", fmt, zv, up, base, fabs(up - base - r), q * 1.01);
        double want_down = fmax(0, base - 2.5 * r);
        if (fabs(down - want_down) > q * 1.01) FAILF("fmt 0x%x units -2.5 at z %g: down %.9g, expected %.9g", fmt, zv, down, want_down);
    }
}

TEST(offset_unit_depth24) { units_case(GL_DEPTH_COMPONENT24, pow(2, -23), pow(2, -24)); }
TEST(offset_unit_depth16) { units_case(GL_DEPTH_COMPONENT16, pow(2, -16), pow(2, -16)); }

TEST(offset_clamp) {
    setup(GL_DEPTH_COMPONENT24);
    float base = depth_after(0);
    glEnable(GL_POLYGON_OFFSET_FILL);
    glPolygonOffsetClamp(0, 5000, 1e-4f);
    float a = depth_after(0);
    if (fabs(a - (base + 1e-4)) > 1e-6) FAILF("clamp +: %.9g, expected %.9g", a, base + 1e-4);
    glPolygonOffsetClamp(0, -5000, -1e-4f);
    float b = depth_after(0);
    if (fabs(b - (base - 1e-4)) > 1e-6) FAILF("clamp -: %.9g, expected %.9g", b, base - 1e-4);
    glPolygonOffsetClamp(0, 1000, 0);
    float c = depth_after(0);
    if (fabs(c - (base + 1000 * pow(2, -23))) > 1e-6) FAILF("no clamp: %.9g, expected %.9g", c, base + 1000 * pow(2, -23));
}

static float line_read(void) {
    glClear(GL_DEPTH_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    float d = -1;
    glReadPixels(5, 5, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d);
    return d;
}

TEST(offset_line_only) {
    setup(GL_DEPTH_COMPONENT24);
    glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
    glLineWidth(1);
    /* The pixel (5, 5) lies on no edge of the big triangle: draw a thin one through it instead. */
    const char *vs =
        "#version 330 core\nvoid main() { vec2 p[3] = vec2[3](vec2(-1.0, -0.34375), vec2(1.0, -0.34375), vec2(0.0, 1.0));"
        " gl_Position = vec4(p[gl_VertexID], 0.25, 1.0); }\n";
    glUseProgram(program(vs, "#version 330 core\nout vec4 o; void main() { o = vec4(1.0); }\n"));
    float base = line_read();
    if (fabs(base - 0.625) > 1e-5) FAILF("line base %.9g, expected 0.625", base);
    glPolygonOffset(0, -64);
    glEnable(GL_POLYGON_OFFSET_FILL);
    float f = line_read();
    if (f != base) FAILF("FILL offset moved a line: %.9g vs %.9g", f, base);
    glEnable(GL_POLYGON_OFFSET_LINE);
    float l = line_read();
    if (fabs(l - (base - 64 * pow(2, -23))) >= pow(2, -23)) FAILF("line offset %.9g, expected %.9g", l, base - 64 * pow(2, -23));
}
