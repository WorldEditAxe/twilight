/* Transform feedback capturing into a buffer that is also written through a buffer-texture image in the same draw
 * (the xfbKeep ranges of the engine; piglit arb_shader_image_load_store host-mem-barrier "Transform feedback/WaW"):
 * the captured values win in the captured range, the image writes (and the old contents) stay elsewhere. */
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
void glGetBufferSubData(GLenum, GLintptr, GLsizeiptr, void *);
void glTexBuffer(GLenum, GLenum, GLuint);
void glBindImageTexture(GLuint, GLuint, GLint, GLboolean, GLint, GLenum, GLenum);
void glTransformFeedbackVaryings(GLuint, GLsizei, const char *const *, GLenum);
void glBeginTransformFeedback(GLenum);
void glEndTransformFeedback(void);
void glMemoryBarrier(GLbitfield);
void glGenVertexArrays(GLsizei, GLuint *);
void glBindVertexArray(GLuint);
#define GL_VERTEX_SHADER 0x8B31
#define GL_FRAGMENT_SHADER 0x8B30
#define GL_COMPILE_STATUS 0x8B81
#define GL_LINK_STATUS 0x8B82
#define GL_POINTS 0x0000
#define GL_RASTERIZER_DISCARD 0x8C89
#define GL_INTERLEAVED_ATTRIBS 0x8C8C
#define GL_STATIC_DRAW 0x88E4
#define GL_ALL_BARRIER_BITS 0xFFFFFFFFu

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

static void run_case(int xfb, int discard) {
    enum { N = 64, CAP_FIRST = 32, CAP_N = 8 };
    uint32_t init[N], got[N];
    for (int i = 0; i < N; i++) init[i] = 0x11110000u + i;
    GLuint buf, tex;
    glGenBuffers(1, &buf);
    glBindBuffer(GL_ARRAY_BUFFER, buf);
    glBufferData(GL_ARRAY_BUFFER, sizeof init, init, GL_STATIC_DRAW);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_R32UI, buf);
    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
    const char *vs =
        "#version 450\nlayout(binding = 0, r32ui) uniform uimageBuffer img;\nflat out uint cap;\n"
        "void main() {\n"
        "  imageStore(img, gl_VertexID, uvec4(0xAAAA0000u + uint(gl_VertexID)));\n"
        "  imageStore(img, gl_VertexID + 32, uvec4(0xCCCC0000u + uint(gl_VertexID)));\n"
        "  cap = 0xBBBB0000u + uint(gl_VertexID);\n"
        "  gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }\n";
    const char *fs = "#version 450\nlayout(location = 0) out vec4 c;\nvoid main() { c = vec4(1.0); }\n";
    GLuint p = glCreateProgram();
    glAttachShader(p, compile(GL_VERTEX_SHADER, vs));
    glAttachShader(p, compile(GL_FRAGMENT_SHADER, fs));
    const char *vary[] = {"cap"};
    glTransformFeedbackVaryings(p, 1, vary, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetProgramInfoLog(p, sizeof log, NULL, log);
        FAILF("link: %s", log);
    }
    CHECK_GL_OK();
    glUseProgram(p);
    GLuint vao; /* core profile: drawing needs a vertex array object */
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glBindBufferRange(GL_TRANSFORM_FEEDBACK_BUFFER, 0, buf, CAP_FIRST * 4, CAP_N * 4);
    if (discard) glEnable(GL_RASTERIZER_DISCARD);
    CHECK_GL_OK();
    if (xfb) glBeginTransformFeedback(GL_POINTS);
    CHECK_GL_OK();
    glDrawArrays(GL_POINTS, 0, CAP_N);
    CHECK_GL_OK();
    if (xfb) glEndTransformFeedback();
    glDisable(GL_RASTERIZER_DISCARD);
    CHECK_GL_OK();
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    CHECK_GL_OK();
    glBindBuffer(GL_ARRAY_BUFFER, buf);
    glGetBufferSubData(GL_ARRAY_BUFFER, 0, sizeof got, got);
    for (int i = 0; i < N; i++) {
        uint32_t want = init[i];
        if (i < CAP_N) want = 0xAAAA0000u + i;
        if (i >= CAP_FIRST && i < CAP_FIRST + CAP_N) want = xfb ? 0xBBBB0000u + (i - CAP_FIRST) : 0xCCCC0000u + (i - CAP_FIRST);
        if (got[i] != want) FAILF("texel %d = %08x, expected %08x", i, got[i], want);
    }
}

TEST(captured_range_wins_over_image_writes) { run_case(1, 1); }
/* The same image writes without transform feedback (the write-back of the buffer texture alone). */
TEST(vertex_image_writes_reach_the_buffer_discard) { run_case(0, 1); }
TEST(vertex_image_writes_reach_the_buffer) { run_case(0, 0); }
