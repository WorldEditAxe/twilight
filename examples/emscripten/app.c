/* An OpenGL ES 3.0 program for Emscripten: a grid of lit, textured cubes (instanced), rendered through the WebGL 2
 * context that the page hands to Emscripten (Module.preinitializedWebGLContext, see twilight-webgl2.mjs). Nothing in
 * this file knows about Twilight: it is what any Emscripten GLES3 program looks like.
 *
 * ES 3.0 features it uses, one per area of the WebGL 2 API Emscripten marshals: a vertex array object, array and element
 * buffers, instanced attributes and glDrawElementsInstanced, a std140 uniform block fed through glBindBufferBase and
 * glBufferSubData, a 2D texture with generated mip levels, and glGetString for the renderer strings.
 */
#include <GLES3/gl3.h>
#include <emscripten.h>
#include <emscripten/html5.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define COLUMNS 5
#define ROWS 4
#define INSTANCES (COLUMNS * ROWS)

static const char *vertex_source =
    "#version 300 es\n"
    "layout(std140) uniform Scene { mat4 view_projection; vec4 params; };\n"
    "layout(location = 0) in vec3 position;\n"
    "layout(location = 1) in vec3 normal;\n"
    "layout(location = 2) in vec2 uv;\n"
    "layout(location = 3) in vec4 instance;\n" /* xy: offset, z: phase, w: hue */
    "out vec2 v_uv;\n"
    "out vec3 v_normal;\n"
    "out vec3 v_color;\n"
    "mat3 rotate_y(float a) { float c = cos(a), s = sin(a); return mat3(c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c); }\n"
    "mat3 rotate_x(float a) { float c = cos(a), s = sin(a); return mat3(1.0, 0.0, 0.0, 0.0, c, s, 0.0, -s, c); }\n"
    "void main() {\n"
    "  float t = params.x + instance.z;\n"
    "  mat3 r = rotate_y(t) * rotate_x(t * 0.7);\n"
    "  vec3 p = r * position * 0.38 + vec3(instance.xy, 0.0);\n"
    "  gl_Position = view_projection * vec4(p, 1.0);\n"
    "  v_normal = r * normal;\n"
    "  v_uv = uv;\n"
    "  v_color = 0.55 + 0.45 * cos(6.28318 * (instance.w + vec3(0.0, 0.33, 0.67)));\n"
    "}\n";

static const char *fragment_source =
    "#version 300 es\n"
    "precision mediump float;\n"
    "uniform sampler2D checker;\n"
    "in vec2 v_uv;\n"
    "in vec3 v_normal;\n"
    "in vec3 v_color;\n"
    "out vec4 color;\n"
    "void main() {\n"
    "  float light = 0.3 + 0.7 * max(dot(normalize(v_normal), normalize(vec3(0.4, 0.7, 0.6))), 0.0);\n"
    "  color = vec4(v_color * texture(checker, v_uv).rgb * light, 1.0);\n"
    "}\n";

/* position, normal, uv: 6 faces of 4 vertices */
static const float face_normals[6][3] = {{0, 0, 1}, {0, 0, -1}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}};
static const float face_tangents[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 0, -1}, {0, 0, 1}, {1, 0, 0}, {1, 0, 0}};
static const float face_bitangents[6][3] = {{0, 1, 0}, {0, 1, 0}, {0, 1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};

static GLuint program, vao, scene_buffer;
static int frames;
static float aspect = 1.0f;

static GLuint compile(GLenum type, const char *source) {
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, NULL);
    glCompileShader(shader);
    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetShaderInfoLog(shader, sizeof log, NULL, log);
        fprintf(stderr, "shader error: %s\n", log);
        exit(1);
    }
    return shader;
}

/* Column-major 4x4 perspective * (translate(0, 0, -distance) * rotate_x(tilt)). */
static void view_projection(float out[16], float fovy, float aspect_ratio, float distance, float tilt) {
    float f = 1.0f / tanf(fovy / 2), near = 0.1f, far = 50.0f;
    float c = cosf(tilt), s = sinf(tilt);
    float view[16] = {1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, -distance, 1};
    float proj[16] = {f / aspect_ratio, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, 2 * far * near / (near - far), 0};
    for (int col = 0; col < 4; col++)
        for (int row = 0; row < 4; row++) {
            float sum = 0;
            for (int k = 0; k < 4; k++) sum += proj[k * 4 + row] * view[col * 4 + k];
            out[col * 4 + row] = sum;
        }
}

static void frame(void) {
    int width, height;
    emscripten_get_canvas_element_size("#canvas", &width, &height);
    aspect = (float)width / (float)height;
    glViewport(0, 0, width, height);
    glClearColor(0.04f, 0.05f, 0.12f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    float scene[20];
    view_projection(scene, 0.8f, aspect, 9.5f, 0.35f);
    scene[16] = (float)(emscripten_get_now() / 1000.0);
    scene[17] = scene[18] = scene[19] = 0;
    glBindBuffer(GL_UNIFORM_BUFFER, scene_buffer);
    glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof scene, scene);

    glUseProgram(program);
    glBindVertexArray(vao);
    glDrawElementsInstanced(GL_TRIANGLES, 36, GL_UNSIGNED_SHORT, 0, INSTANCES);
    frames++;
}

/* The number of frames drawn (the page reads it). */
EMSCRIPTEN_KEEPALIVE int frame_count(void) { return frames; }

int main(void) {
    EmscriptenWebGLContextAttributes attributes;
    emscripten_webgl_init_context_attributes(&attributes);
    attributes.majorVersion = 2;
    attributes.depth = 1;
    attributes.alpha = 0;
    EMSCRIPTEN_WEBGL_CONTEXT_HANDLE context = emscripten_webgl_create_context("#canvas", &attributes);
    if (context <= 0) {
        fprintf(stderr, "no WebGL 2 context (%d)\n", (int)context);
        return 1;
    }
    emscripten_webgl_make_context_current(context);
    printf("GL_VERSION  : %s\n", glGetString(GL_VERSION));
    printf("GL_RENDERER : %s\n", glGetString(GL_RENDERER));
    printf("GLSL        : %s\n", glGetString(GL_SHADING_LANGUAGE_VERSION));

    program = glCreateProgram();
    glAttachShader(program, compile(GL_VERTEX_SHADER, vertex_source));
    glAttachShader(program, compile(GL_FRAGMENT_SHADER, fragment_source));
    glLinkProgram(program);
    GLint linked = 0;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    if (!linked) {
        char log[1024];
        glGetProgramInfoLog(program, sizeof log, NULL, log);
        fprintf(stderr, "link error: %s\n", log);
        return 1;
    }
    glUseProgram(program);
    glUniform1i(glGetUniformLocation(program, "checker"), 0);
    glUniformBlockBinding(program, glGetUniformBlockIndex(program, "Scene"), 0);

    /* The cube: 24 vertices (position, normal, uv), 36 indices. */
    float vertices[24 * 8];
    unsigned short indices[36];
    for (int f = 0; f < 6; f++)
        for (int v = 0; v < 4; v++) {
            float u = (v & 1) ? 1.0f : -1.0f, w = (v & 2) ? 1.0f : -1.0f;
            float *out = vertices + (f * 4 + v) * 8;
            for (int k = 0; k < 3; k++) {
                out[k] = face_normals[f][k] + u * face_tangents[f][k] + w * face_bitangents[f][k];
                out[3 + k] = face_normals[f][k];
            }
            out[6] = (u + 1) * 2;
            out[7] = (w + 1) * 2;
        }
    for (int f = 0; f < 6; f++) {
        unsigned short base = (unsigned short)(f * 4), quad[6] = {0, 1, 3, 0, 3, 2};
        for (int i = 0; i < 6; i++) indices[f * 6 + i] = base + quad[i];
    }

    /* Per instance: x, y, phase, hue. */
    float instances[INSTANCES * 4];
    for (int i = 0; i < INSTANCES; i++) {
        int column = i % COLUMNS, row = i / COLUMNS;
        instances[i * 4 + 0] = ((float)column - (COLUMNS - 1) / 2.0f) * 1.7f;
        instances[i * 4 + 1] = ((float)row - (ROWS - 1) / 2.0f) * 1.7f;
        instances[i * 4 + 2] = (float)i * 0.35f;
        instances[i * 4 + 3] = (float)i / INSTANCES;
    }

    GLuint buffers[3];
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(3, buffers);
    glBindBuffer(GL_ARRAY_BUFFER, buffers[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof vertices, vertices, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void *)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void *)(3 * sizeof(float)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void *)(6 * sizeof(float)));
    glBindBuffer(GL_ARRAY_BUFFER, buffers[1]);
    glBufferData(GL_ARRAY_BUFFER, sizeof instances, instances, GL_STATIC_DRAW);
    glEnableVertexAttribArray(3);
    glVertexAttribPointer(3, 4, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void *)0);
    glVertexAttribDivisor(3, 1);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, buffers[2]);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof indices, indices, GL_STATIC_DRAW);

    /* The uniform block: 80 bytes (mat4 + vec4). */
    glGenBuffers(1, &scene_buffer);
    glBindBuffer(GL_UNIFORM_BUFFER, scene_buffer);
    glBufferData(GL_UNIFORM_BUFFER, 80, NULL, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, scene_buffer);

    /* A 16x16 checkerboard with mip levels. */
    unsigned char pixels[16 * 16 * 4];
    for (int y = 0; y < 16; y++)
        for (int x = 0; x < 16; x++) {
            int on = ((x / 4) + (y / 4)) & 1;
            unsigned char *p = pixels + (y * 16 + x) * 4;
            p[0] = p[1] = p[2] = on ? 255 : 90;
            p[3] = 255;
        }
    GLuint texture;
    glGenTextures(1, &texture);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 16, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
    glGenerateMipmap(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_CULL_FACE);
    GLenum error = glGetError();
    if (error) {
        fprintf(stderr, "GL error 0x%x during setup\n", error);
        return 1;
    }
    printf("ready\n");
    emscripten_set_main_loop(frame, 0, 0);
    return 0;
}
