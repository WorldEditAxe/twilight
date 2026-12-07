/* TRANSFORM_FEEDBACK_(STREAM_)OVERFLOW queries over a geometry shader that writes the four vertex streams, with
 * transform feedback paused / resumed between the draws (KHR-GL46.transform_feedback_overflow_query_ARB.
 * multiple-streams-*). The overflow results are checked directly and through conditional rendering. */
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
void glTransformFeedbackVaryings(GLuint, GLsizei, const char *const *, GLenum);
void glBeginTransformFeedback(GLenum);
void glEndTransformFeedback(void);
void glPauseTransformFeedback(void);
void glResumeTransformFeedback(void);
void glGenVertexArrays(GLsizei, GLuint *);
void glBindVertexArray(GLuint);
void glBufferData(GLenum, GLsizeiptr, const void *, GLenum);
void glGenQueries(GLsizei, GLuint *);
void glBeginQuery(GLenum, GLuint);
void glEndQuery(GLenum);
void glBeginQueryIndexed(GLenum, GLuint, GLuint);
void glEndQueryIndexed(GLenum, GLuint);
void glGetQueryObjectuiv(GLuint, GLenum, GLuint *);
void glBeginConditionalRender(GLuint, GLenum);
void glEndConditionalRender(void);
GLint glGetUniformLocation(GLuint, const char *);
void glUniform1ui(GLint, GLuint);
#define GL_VERTEX_SHADER 0x8B31
#define GL_FRAGMENT_SHADER 0x8B30
#define GL_GEOMETRY_SHADER 0x8DD9
#define GL_COMPILE_STATUS 0x8B81
#define GL_LINK_STATUS 0x8B82
#define GL_POINTS 0x0000
#define GL_TRIANGLES 0x0004
#define GL_INTERLEAVED_ATTRIBS 0x8C8C
#define GL_SEPARATE_ATTRIBS 0x8C8D
#define GL_DYNAMIC_COPY 0x88EA
#define GL_TRANSFORM_FEEDBACK_OVERFLOW 0x82EC
#define GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW 0x82ED
#define GL_PRIMITIVES_GENERATED 0x8C87
#define GL_QUERY_RESULT 0x8866
#define GL_QUERY_WAIT 0x8E13
#define GL_QUERY_WAIT_INVERTED 0x8E17
#define GL_RASTERIZER_DISCARD 0x8C89
#define GL_QUERY_BUFFER 0x9192
void glGetBufferSubData(GLenum, GLintptr, GLsizeiptr, void *);

static GLuint compile(GLenum type, const char *src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, NULL);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) { char log[1024]; glGetShaderInfoLog(s, sizeof log, NULL, log); FAILF("shader: %s", log); }
    return s;
}

static GLuint ov_any, ov_stream[4], checker, tfprog;
static int stage;

static void begin_queries(void) {
    glBeginQuery(GL_TRANSFORM_FEEDBACK_OVERFLOW, ov_any);
    for (GLuint i = 0; i < 4; i++) glBeginQueryIndexed(GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW, i, ov_stream[i]);
}
static void end_queries(void) {
    glEndQuery(GL_TRANSFORM_FEEDBACK_OVERFLOW);
    for (GLuint i = 0; i < 4; i++) glEndQueryIndexed(GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW, i);
}
static void draw_streams(int c0, int c1, int c2, int c3) {
    GLint loc = glGetUniformLocation(tfprog, "stream");
    begin_queries();
    int c[4] = {c0, c1, c2, c3};
    for (int s = 0; s < 4; s++) { glUniform1ui(loc, (GLuint)s); glDrawArrays(GL_POINTS, 0, c[s]); }
    end_queries();
}
/* The conditional-render check of the stock test: the checker draw runs iff the query is true. */
static int cond_ok(GLuint q, int expected) {
    GLuint cq, r = 7, cur;
    glGenQueries(1, &cq);
    GLint prog; glGetIntegerv(0x8B8D, &prog);
    cur = (GLuint)prog;
    glUseProgram(checker);
    glBeginConditionalRender(q, GL_QUERY_WAIT);
    glBeginQuery(GL_PRIMITIVES_GENERATED, cq);
    glDrawArrays(GL_POINTS, 0, 1);
    glEndQuery(GL_PRIMITIVES_GENERATED);
    glEndConditionalRender();
    glGetQueryObjectuiv(cq, GL_QUERY_RESULT, &r);
    int ok = r == (GLuint)expected;
    glUseProgram(cur);
    return ok;
}
/* Inverted conditional render: the checker draw runs iff the query is false. */
static int cond_inv_ok(GLuint q, int expected) {
    GLuint cq, r = 7;
    glGenQueries(1, &cq);
    GLint prog; glGetIntegerv(0x8B8D, &prog);
    glUseProgram(checker);
    glBeginConditionalRender(q, GL_QUERY_WAIT_INVERTED);
    glBeginQuery(GL_PRIMITIVES_GENERATED, cq);
    glDrawArrays(GL_POINTS, 0, 1);
    glEndQuery(GL_PRIMITIVES_GENERATED);
    glEndConditionalRender();
    glGetQueryObjectuiv(cq, GL_QUERY_RESULT, &r);
    glUseProgram((GLuint)prog);
    return r != (GLuint)expected;
}
static int qbuf_ok(GLuint q, int expected) {
    GLuint b, init = 0xDEADBEEF, actual = 0;
    glGenBuffers(1, &b);
    glBindBuffer(GL_QUERY_BUFFER, b);
    glBufferData(GL_QUERY_BUFFER, sizeof init, &init, 0x88E1);
    glGetQueryObjectuiv(q, GL_QUERY_RESULT, NULL);
    glGetBufferSubData(GL_QUERY_BUFFER, 0, sizeof actual, &actual);
    glDeleteBuffers(1, &b);
    return (GLboolean)actual == expected;
}
static void verify(int any, int s0, int s1, int s2, int s3) {
    int want[5] = {any, s0, s1, s2, s3};
    GLuint q[5] = {ov_any, ov_stream[0], ov_stream[1], ov_stream[2], ov_stream[3]};
    for (int i = 0; i < 5; i++) {
        GLuint r = 9;
        glGetQueryObjectuiv(q[i], GL_QUERY_RESULT, &r);
        if ((int)r != want[i]) FAILF("stage %d query %d: result %u, expected %d", stage, i, r, want[i]);
        if (!cond_ok(q[i], want[i])) FAILF("stage %d query %d: conditional render wrong (expected %d)", stage, i, want[i]);
        if (!cond_inv_ok(q[i], want[i])) FAILF("stage %d query %d: inverted conditional render wrong (expected %d)", stage, i, want[i]);
        if (!qbuf_ok(q[i], want[i])) FAILF("stage %d query %d: query buffer result wrong (expected %d)", stage, i, want[i]);
    }
    stage++;
}

static void setup(const char *gs, const char *const *vars, int nvars, GLenum mode, int nbufs, const int *sizes) {
    GLuint vao; glGenVertexArrays(1, &vao); glBindVertexArray(vao);
    glGenQueries(1, &ov_any);
    glGenQueries(4, ov_stream);
    GLuint vs = compile(GL_VERTEX_SHADER, "#version 150 core\nvoid main() { gl_Position = vec4(0.0); }");
    GLuint fs = compile(GL_FRAGMENT_SHADER, "#version 150 core\nout vec4 c;\nvoid main() { c = vec4(1.0); }");
    checker = glCreateProgram();
    glAttachShader(checker, vs); glAttachShader(checker, fs); glLinkProgram(checker);
    GLuint vs2 = compile(GL_VERTEX_SHADER, "#version 150 core\nvoid main() {\n}");
    GLuint g = compile(GL_GEOMETRY_SHADER, gs);
    tfprog = glCreateProgram();
    glAttachShader(tfprog, vs2); glAttachShader(tfprog, g);
    glTransformFeedbackVaryings(tfprog, nvars, vars, mode);
    glLinkProgram(tfprog);
    GLint ok = 0; glGetProgramiv(tfprog, GL_LINK_STATUS, &ok);
    if (!ok) { char log[1024]; glGetProgramInfoLog(tfprog, sizeof log, NULL, log); FAILF("link: %s", log); }
    glUseProgram(tfprog);
    GLuint bufs[4]; glGenBuffers(nbufs, bufs);
    for (int i = 0; i < nbufs; i++) {
        glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, (GLuint)i, bufs[i]);
        glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, sizes[i], NULL, GL_DYNAMIC_COPY);
    }
    stage = 0;
}

static const char *GS =
    "#version 150 core\n#extension GL_ARB_gpu_shader5 : require\n"
    "layout(points) in;\nlayout(points, max_vertices = 1) out;\n"
    "layout(stream=0) out float output1;\nlayout(stream=1) out float output2;\nlayout(stream=2) out float output3;\nlayout(stream=3) out float output4;\n"
    "uniform uint stream;\n"
    "void main() {\n"
    "    if (stream == 0u) { output1 = 1.0; EmitStreamVertex(0); EndStreamPrimitive(0); }\n"
    "    if (stream == 1u) { output2 = 2.0; EmitStreamVertex(1); EndStreamPrimitive(1); }\n"
    "    if (stream == 2u) { output3 = 3.0; EmitStreamVertex(2); EndStreamPrimitive(2); }\n"
    "    if (stream == 3u) { output4 = 4.0; EmitStreamVertex(3); EndStreamPrimitive(3); }\n"
    "}";

TEST(multiple_streams_one_buffer_per_stream) {
    static const char *vars[] = {"output4", "gl_NextBuffer", "output3", "gl_NextBuffer", "output2", "gl_NextBuffer", "output1"};
    int sizes[4] = {40, 40, 40, 40};
    setup(GS, vars, 7, GL_INTERLEAVED_ATTRIBS, 4, sizes);
    glBeginTransformFeedback(GL_POINTS);
    draw_streams(8, 8, 8, 8);
    glPauseTransformFeedback();
    verify(0, 0, 0, 0, 0);
    draw_streams(11, 11, 11, 11);
    verify(0, 0, 0, 0, 0);
    glResumeTransformFeedback();
    draw_streams(0, 3, 0, 3);
    glPauseTransformFeedback();
    verify(1, 0, 1, 0, 1);
    glResumeTransformFeedback();
    draw_streams(2, 0, 2, 0);
    glPauseTransformFeedback();
    verify(0, 0, 0, 0, 0);
    glResumeTransformFeedback();
    draw_streams(0, 0, 1, 1);
    glEndTransformFeedback();
    verify(1, 0, 0, 1, 1);
}
