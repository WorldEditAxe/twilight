/* GPU-written draw inputs: a command buffer that a vertex shader writes through an image buffer (piglit
 * arb_shader_image_load_store host-mem-barrier Indirect/RaW), and adjacency strips with primitive restart feeding a
 * geometry shader when the indices are written by the GPU (the GPU index rewrite, which must give the picture of
 * the CPU path). */
#include "check.h"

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
void glDrawElements(GLenum, GLsizei, GLenum, const void *);
void glDispatchCompute(GLuint, GLuint, GLuint);
void glMemoryBarrier(GLbitfield);
void glGenVertexArrays(GLsizei, GLuint *);
void glBindVertexArray(GLuint);
void glTexBuffer(GLenum, GLenum, GLuint);
void glBindImageTexture(GLuint, GLuint, GLint, GLboolean, GLint, GLenum, GLenum);
void glMultiDrawArraysIndirect(GLenum, const void *, GLsizei, GLsizei);
GLint glGetUniformLocation(GLuint, const char *);
void glUniform1i(GLint, GLint);
void glDrawArraysInstanced(GLenum, GLint, GLsizei, GLsizei);
void glDrawArraysIndirect(GLenum, const void *);
void glVertexAttribPointer(GLuint, GLint, GLenum, GLboolean, GLsizei, const void *);
void glEnableVertexAttribArray(GLuint);
void glDisableVertexAttribArray(GLuint);
#define GL_FLOAT 0x1406
#define GL_ARRAY_BUFFER 0x8892
void glGetBufferSubData(GLenum, GLintptr, GLsizeiptr, void *);
#define GL_VERTEX_SHADER 0x8B31
#define GL_FRAGMENT_SHADER 0x8B30
#define GL_GEOMETRY_SHADER 0x8DD9
#define GL_COMPUTE_SHADER 0x91B9
#define GL_COMPILE_STATUS 0x8B81
#define GL_LINK_STATUS 0x8B82
#define GL_POINTS 0x0000
#define GL_TRIANGLE_STRIP_ADJACENCY 0x000D
#define GL_UNSIGNED_INT 0x1405
#define GL_ELEMENT_ARRAY_BUFFER 0x8893
#define GL_DRAW_INDIRECT_BUFFER 0x8F3F
#define GL_SHADER_STORAGE_BUFFER 0x90D2
#define GL_STATIC_DRAW 0x88E4
#define GL_DYNAMIC_DRAW 0x88E8
#define GL_PRIMITIVE_RESTART_FIXED_INDEX 0x8D69
#define GL_PROGRAM_POINT_SIZE 0x8642
#define GL_COMMAND_BARRIER_BIT 0x0040
#define GL_ELEMENT_ARRAY_BARRIER_BIT 0x0002
#define GL_SHADER_IMAGE_ACCESS_BARRIER_BIT 0x0020
#define GL_SHADER_STORAGE_BARRIER_BIT 0x2000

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

static GLuint link_program(GLuint a, GLuint b, GLuint c) {
    GLuint p = glCreateProgram();
    glAttachShader(p, a);
    if (b) glAttachShader(p, b);
    if (c) glAttachShader(p, c);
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

typedef struct { uint8_t r, g, b, a; } px_t;
static px_t g_img[CTX_W * CTX_H];

static void read_all(px_t *out) { glReadPixels(0, 0, CTX_W, CTX_H, GL_RGBA, GL_UNSIGNED_BYTE, out); }

static GLuint the_vao;
static void reset(void) {
    if (!the_vao) glGenVertexArrays(1, &the_vao);
    glBindVertexArray(the_vao);
    glUseProgram(0);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
    while (glGetError() != GL_NO_ERROR) {}
}

/* A vertex shader writes DrawArraysIndirectCommands (1 vertex, 3 instances, first = its vertex) through an image
 * buffer (or the CPU does, `cpu`); after a command barrier glMultiDrawArraysIndirect draws them: instance 2 is green,
 * the others red, so a point is green when all three instances were drawn. */
static void indirect_commands(int cpu, int readback, int how, int clean_draw_vs, int reread_each) {
    reset();
    enum { L = 4, N = L * L };
    const char *vs =
        "#version 450\n"
        "layout(rgba32ui) uniform writeonly uimageBuffer dst_img;\n"
        "uniform int pass;\n"
        "layout(location = 0) in vec2 c;\n"
        "flat out int inst;\n"
        "void main() {\n"
        "  if (pass == 0) imageStore(dst_img, gl_VertexID, uvec4(1u, 3u, uint(gl_VertexID), 0u));\n"
        "  inst = gl_InstanceID;\n"
        "  gl_PointSize = 16.0;\n"
        "  gl_Position = vec4(c, 0.0, 1.0);\n"
        "}\n";
    const char *fs =
        "#version 450\nflat in int inst;\nlayout(location = 0) out vec4 o;\n"
        "void main() { o = inst == 2 ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(1.0, 0.0, 0.0, 1.0); }\n";
    const char *plain_vs =
        "#version 450\nlayout(location = 0) in vec2 c;\nflat out int inst;\n"
        "void main() { inst = gl_InstanceID; gl_PointSize = 16.0; gl_Position = vec4(c, 0.0, 1.0); }\n";
    GLuint writer = link_program(compile(GL_VERTEX_SHADER, vs), compile(GL_FRAGMENT_SHADER, fs), 0);
    GLuint draw = clean_draw_vs ? link_program(compile(GL_VERTEX_SHADER, plain_vs), compile(GL_FRAGMENT_SHADER, fs), 0) : writer;
    GLuint buf, tex;
    uint32_t cmds[N * 4];
    for (int i = 0; i < N; i++) { cmds[i * 4] = 1; cmds[i * 4 + 1] = 3; cmds[i * 4 + 2] = i; cmds[i * 4 + 3] = 0; }
    float pos[N * 2];
    for (int i = 0; i < N; i++) {
        pos[i * 2] = ((float)(i % 4) + 0.5f) / 4.0f * 2.0f - 1.0f;
        pos[i * 2 + 1] = ((float)(i / 4) + 0.5f) / 4.0f * 2.0f - 1.0f;
    }
    GLuint vbo;
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof pos, pos, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, 0, 0, (const void *)0);
    glEnableVertexAttribArray(0);
    glGenBuffers(1, &buf);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, buf);
    glBufferData(GL_DRAW_INDIRECT_BUFFER, N * 16, cpu ? cmds : NULL, GL_DYNAMIC_DRAW);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA32UI, buf);
    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32UI);
    glUseProgram(writer);
    glUniform1i(glGetUniformLocation(writer, "dst_img"), 0);
    glEnable(GL_PROGRAM_POINT_SIZE);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    if (!cpu) {
        glUniform1i(glGetUniformLocation(writer, "pass"), 0);
        glDrawArrays(GL_POINTS, 0, N);
        glMemoryBarrier(GL_COMMAND_BARRIER_BIT);
        if (readback) {
            uint32_t got[N * 4];
            glGetBufferSubData(GL_DRAW_INDIRECT_BUFFER, 0, sizeof got, got);
            for (int i = 0; i < N; i++) {
                if (memcmp(got + i * 4, cmds + i * 4, 16)) {
                    FAILF("command %d = {%u, %u, %u, %u}", i, got[i * 4], got[i * 4 + 1], got[i * 4 + 2], got[i * 4 + 3]);
                    break;
                }
            }
        }
    }
    glUseProgram(draw);
    glUniform1i(glGetUniformLocation(draw, "pass"), 1);
    if (how == 1) {
        for (int i = 0; i < N; i++) glDrawArraysInstanced(GL_POINTS, i, 1, 3);
    } else if (how == 2) {
        for (int i = 0; i < N; i++) {
            if (reread_each) {
                uint32_t got[4];
                glGetBufferSubData(GL_DRAW_INDIRECT_BUFFER, (GLintptr)(i * 16), sizeof got, got);
                if (memcmp(got, cmds + i * 4, sizeof got)) FAILF("command %d changed before draw: {%u, %u, %u, %u}", i, got[0], got[1], got[2], got[3]);
            }
            glDrawArraysIndirect(GL_POINTS, (const void *)(uintptr_t)(i * 16));
        }
    } else {
        glMultiDrawArraysIndirect(GL_POINTS, (const void *)0, N, 0);
    }
    CHECK_GL_OK();
    read_all(g_img);
    int green = 0;
    char map[N + L + 1];
    int k = 0;
    for (int y = L - 1; y >= 0; y--) {
        for (int x = 0; x < L; x++) {
            px_t q = g_img[(y * 16 + 8) * CTX_W + x * 16 + 8];
            if (q.g == 255 && q.r == 0) { green++; map[k++] = 'G'; }
            else map[k++] = q.r == 255 ? 'R' : '.';
        }
        map[k++] = '/';
    }
    map[k] = 0;
    if (green != N) FAILF("%d of %d points drawn with all 3 instances: %s", green, N, map);
}

TEST(vertex_id_includes_the_first_vertex) {
    reset();
    const char *vs =
        "#version 450\nvoid main() {\n"
        "  gl_PointSize = 16.0;\n"
        "  gl_Position = vec4((float(gl_VertexID % 4) + 0.5) / 4.0 * 2.0 - 1.0, (float(gl_VertexID / 4) + 0.5) / 4.0 * 2.0 - 1.0, 0.0, 1.0);\n}\n";
    const char *fs = "#version 450\nlayout(location = 0) out vec4 o;\nvoid main() { o = vec4(0.0, 1.0, 0.0, 1.0); }\n";
    GLuint p = link_program(compile(GL_VERTEX_SHADER, vs), compile(GL_FRAGMENT_SHADER, fs), 0);
    glUseProgram(p);
    glEnable(GL_PROGRAM_POINT_SIZE);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_POINTS, 5, 1);
    CHECK_GL_OK();
    read_all(g_img);
    px_t q = g_img[(1 * 16 + 8) * CTX_W + 1 * 16 + 8];
    CHECK(q.g == 255);
    CHECK(g_img[8 * CTX_W + 8].g == 0);
}

TEST(instanced_draws) { indirect_commands(1, 0, 1, 0, 0); }
TEST(single_indirect_draws) { indirect_commands(1, 0, 2, 0, 0); }
TEST(indirect_commands_from_the_cpu) { indirect_commands(1, 0, 0, 0, 0); }
TEST(indirect_commands_written_by_a_vertex_shader_and_read_back) { indirect_commands(0, 1, 0, 0, 0); }
TEST(indirect_commands_written_by_a_vertex_shader) { indirect_commands(0, 0, 0, 0, 0); }
TEST(cpu_indirect_commands_read_back_before_each_draw) { indirect_commands(1, 0, 2, 0, 1); }
TEST(gpu_indirect_draws_without_vertex_side_effects) { indirect_commands(0, 0, 0, 1, 0); }
TEST(gpu_indirect_commands_read_back_before_each_draw) { indirect_commands(0, 0, 2, 0, 1); }

static const char *adj_vs =
    "#version 450\nvoid main() {\n"
    "  gl_Position = vec4(float(gl_VertexID % 4) * 0.5 - 0.75, float(gl_VertexID / 4) * 0.5 - 0.75, 0.0, 1.0); }\n";
static const char *adj_gs =
    "#version 450\nlayout(triangles_adjacency) in;\nlayout(triangle_strip, max_vertices = 3) out;\nflat out int pid;\n"
    "void main() { for (int i = 0; i < 6; i += 2) { gl_Position = gl_in[i].gl_Position; pid = gl_PrimitiveIDIn; EmitVertex(); }"
    " EndPrimitive(); }\n";
static const char *adj_fs =
    "#version 450\nflat in int pid;\nlayout(location = 0) out vec4 o;\n"
    "void main() { o = vec4(float(pid) * 0.25 + 0.1, 0.5, 0.2, 1.0); }\n";

/* Two strips of 8 vertices (each a quad of two triangles) and a strip of 5 (no primitive), separated by restarts. */
static const uint32_t adj_idx[] = {0, 8, 1, 9, 5, 10, 4, 11, 0xffffffffu, 2, 12, 3, 13, 7, 14, 6, 15,
                                   0xffffffffu, 8, 9, 10, 11, 12};
#define ADJ_N ((int)(sizeof adj_idx / sizeof adj_idx[0]))

static void draw_adjacency(GLuint prog) {
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    glEnable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
    glDrawElements(GL_TRIANGLE_STRIP_ADJACENCY, ADJ_N, GL_UNSIGNED_INT, (const void *)0);
    glDisable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
}

TEST(adjacency_strips_with_restart_and_gpu_written_indices) {
    reset();
    GLuint prog = link_program(compile(GL_VERTEX_SHADER, adj_vs), compile(GL_GEOMETRY_SHADER, adj_gs), compile(GL_FRAGMENT_SHADER, adj_fs));
    GLuint cpu, gpu;
    glGenBuffers(1, &cpu);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, cpu);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof adj_idx, adj_idx, GL_STATIC_DRAW);
    draw_adjacency(prog);
    CHECK_GL_OK();
    static px_t want[CTX_W * CTX_H];
    read_all(want);
    int lit = 0;
    for (int i = 0; i < CTX_W * CTX_H; i++) lit += want[i].r != 0 || want[i].g != 0;
    CHECK(lit > 200);

    /* The same indices written by a compute shader: the CPU does not know them. */
    const char *cs =
        "#version 450\nlayout(local_size_x = 1) in;\nlayout(std430, binding = 0) buffer B { uint d[]; };\n"
        "void main() {\n"
        "  uint v[23] = uint[23](0u, 8u, 1u, 9u, 5u, 10u, 4u, 11u, 0xffffffffu, 2u, 12u, 3u, 13u, 7u, 14u, 6u, 15u,"
        " 0xffffffffu, 8u, 9u, 10u, 11u, 12u);\n"
        "  for (int i = 0; i < 23; i++) d[i] = v[i];\n}\n";
    GLuint cp = link_program(compile(GL_COMPUTE_SHADER, cs), 0, 0);
    glGenBuffers(1, &gpu);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, gpu);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof adj_idx, NULL, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, gpu);
    glUseProgram(cp);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_ELEMENT_ARRAY_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, gpu);
    draw_adjacency(prog);
    CHECK_GL_OK();
    read_all(g_img);
    int diff = 0;
    for (int i = 0; i < CTX_W * CTX_H; i++) {
        if (abs(g_img[i].r - want[i].r) > 2 || abs(g_img[i].g - want[i].g) > 2 || abs(g_img[i].b - want[i].b) > 2) diff++;
    }
    if (diff) {
        FAILF("%d pixels differ between CPU-known and GPU-written indices", diff);
        for (int y = CTX_H - 2; y >= 0; y -= 4) {
            char a[CTX_W / 2 + 1], b[CTX_W / 2 + 1];
            int k = 0;
            for (int x = 1; x < CTX_W; x += 2, k++) {
                a[k] = want[y * CTX_W + x].r ? '0' + (want[y * CTX_W + x].r / 26) % 10 : '.';
                b[k] = g_img[y * CTX_W + x].r ? '0' + (g_img[y * CTX_W + x].r / 26) % 10 : '.';
            }
            a[k] = b[k] = 0;
            printf("      %s   %s\n", a, b);
        }
    }
}
