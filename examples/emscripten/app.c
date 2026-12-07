/* An OpenGL 4.6 core program built with Emscripten, running on Twilight: 32768 particles simulated by a compute shader
 * and drawn GPU-driven with glMultiDrawElementsIndirectCount, over an anisotropically filtered floor.
 *
 * It is a desktop OpenGL program (<GL/glcorearb.h>, #version 460 core), not an OpenGL ES / WebGL one: Emscripten's GL
 * library is not used. The program is linked into Twilight's linear memory (build.sh: -sIMPORTED_MEMORY, its data and
 * stack at -sGLOBAL_BASE, a block Twilight reserved; malloc.c takes its heap from Twilight's allocator), and each gl*
 * function it calls is Twilight's WebAssembly export of that name, imported directly (twilight-pre.js): a call is one
 * wasm-to-wasm call with the program's pointers, no JavaScript in between. Twilight translates it to WebGPU.
 *
 * What it uses from OpenGL 4.6 core (it refuses a context below 4.6 core):
 *   - GL_ARB_shader_draw_parameters (core in 4.6): gl_DrawID picks the particle class, gl_BaseInstance its list;
 *   - GL_ARB_indirect_parameters (core in 4.6): glMultiDrawElementsIndirectCount, the draw count read from a
 *     GL_PARAMETER_BUFFER;
 *   - GL_ARB_texture_filter_anisotropic (core in 4.6): GL_TEXTURE_MAX_ANISOTROPY on the floor's texture;
 * and from 4.3 to 4.5: compute shaders, shader storage buffers with atomics (the compute pass sorts the particles into
 * three classes and counts each class straight into the indirect draw commands), direct state access (glCreate*,
 * glNamed*, glVertexArray*, glTexture*), immutable storage, explicit uniform locations and bindings in GLSL,
 * glMemoryBarrier.
 */
#define GL_GLEXT_PROTOTYPES 1
#include <GL/glcorearb.h>
#include <emscripten.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The page's (main.mjs, through twilight-pre.js). */
extern void twilight_swap_and_wait(void); /* shows the frame, returns at the next animation frame */
extern void twilight_canvas_size(int *width, int *height);

#define PARTICLES 32768
#define CLASSES 3
#define LOCAL_SIZE 256

typedef struct { GLuint count, instance_count, first_index, base_vertex, base_instance; } DrawCommand;

static const char *simulate_source =
    "#version 460 core\n"
    "layout(local_size_x = 256) in;\n"
    "struct Particle { vec4 position; vec4 velocity; };\n"
    "struct DrawCommand { uint count; uint instanceCount; uint firstIndex; uint baseVertex; uint baseInstance; };\n"
    "layout(std430, binding = 0) buffer Particles { Particle particles[]; };\n"
    "layout(std430, binding = 1) writeonly buffer Lists { uint lists[]; };\n"
    "layout(std430, binding = 2) buffer Commands { DrawCommand commands[]; };\n"
    "layout(location = 0) uniform float time;\n"
    "layout(location = 1) uniform float dt;\n"
    "vec3 attractor(int i) {\n"
    "  float a = time * (0.31 + 0.07 * float(i)) + 2.094 * float(i);\n"
    "  return vec3(cos(a) * 3.2, 1.6 + sin(a * 1.7) * 1.1, sin(a) * 3.2);\n"
    "}\n"
    "void main() {\n"
    "  uint id = gl_GlobalInvocationID.x;\n"
    "  if (id >= uint(particles.length())) return;\n"
    "  Particle p = particles[id];\n"
    "  vec3 force = vec3(0.0);\n"
    "  for (int i = 0; i < 3; i++) {\n"
    "    vec3 d = attractor(i) - p.position.xyz;\n"
    "    float r2 = dot(d, d) + 0.35;\n"
    "    force += d * (3.0 / (r2 * sqrt(r2)));\n"
    "    force += cross(d, vec3(0.0, 1.0, 0.0)) * (0.9 / r2);\n"
    "  }\n"
    "  vec3 v = p.velocity.xyz + force * dt;\n"
    "  v *= exp(-0.35 * dt);\n"
    "  vec3 x = p.position.xyz + v * dt;\n"
    "  if (x.y < 0.05) { x.y = 0.05; v.y = abs(v.y) * 0.6; }\n"
    "  particles[id] = Particle(vec4(x, p.position.w), vec4(v, p.velocity.w));\n"
    "  float speed = length(v);\n"
    "  uint cls = speed < 1.6 ? 0u : (speed < 3.2 ? 1u : 2u);\n"
    "  uint slot = atomicAdd(commands[cls].instanceCount, 1u);\n"
    "  lists[commands[cls].baseInstance + slot] = id;\n"
    "}\n";

static const char *particle_vertex_source =
    "#version 460 core\n"
    "struct Particle { vec4 position; vec4 velocity; };\n"
    "layout(std140, binding = 0) uniform Frame { mat4 view_projection; vec4 eye; vec4 light; };\n"
    "layout(std430, binding = 0) readonly buffer Particles { Particle particles[]; };\n"
    "layout(std430, binding = 1) readonly buffer Lists { uint lists[]; };\n"
    "layout(location = 0) in vec3 position;\n"
    "layout(location = 1) in vec3 normal;\n"
    "out vec3 v_normal;\n"
    "out vec3 v_world;\n"
    "flat out vec3 v_color;\n"
    "const vec3 palette[3] = vec3[3](vec3(0.25, 0.55, 1.0), vec3(0.3, 1.0, 0.55), vec3(1.0, 0.45, 0.15));\n"
    "const float scale[3] = float[3](0.045, 0.055, 0.07);\n"
    "void main() {\n"
    "  Particle p = particles[lists[gl_BaseInstance + gl_InstanceID]];\n"
    "  vec3 f = normalize(p.velocity.xyz + vec3(1e-4, 0.0, 0.0));\n"
    "  vec3 s = normalize(cross(abs(f.y) > 0.95 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0), f));\n"
    "  vec3 u = cross(f, s);\n"
    "  float stretch = 1.0 + 0.25 * length(p.velocity.xyz);\n"
    "  mat3 basis = mat3(s, u, f * stretch);\n"
    "  vec3 world = p.position.xyz + basis * position * scale[gl_DrawID] * (0.7 + 0.6 * p.position.w);\n"
    "  gl_Position = view_projection * vec4(world, 1.0);\n"
    "  v_normal = mat3(s, u, f) * normal;\n"
    "  v_world = world;\n"
    "  v_color = palette[gl_DrawID] * (0.75 + 0.5 * p.velocity.w);\n"
    "}\n";

static const char *particle_fragment_source =
    "#version 460 core\n"
    "layout(std140, binding = 0) uniform Frame { mat4 view_projection; vec4 eye; vec4 light; };\n"
    "in vec3 v_normal;\n"
    "in vec3 v_world;\n"
    "flat in vec3 v_color;\n"
    "layout(location = 0) out vec4 color;\n"
    "void main() {\n"
    "  vec3 n = normalize(v_normal);\n"
    "  vec3 l = normalize(light.xyz);\n"
    "  vec3 h = normalize(l + normalize(eye.xyz - v_world));\n"
    "  float diffuse = max(dot(n, l), 0.0);\n"
    "  float specular = pow(max(dot(n, h), 0.0), 24.0);\n"
    "  color = vec4(v_color * (0.25 + 0.85 * diffuse) + vec3(0.5 * specular), 1.0);\n"
    "}\n";

static const char *floor_vertex_source =
    "#version 460 core\n"
    "layout(std140, binding = 0) uniform Frame { mat4 view_projection; vec4 eye; vec4 light; };\n"
    "out vec2 v_uv;\n"
    "out vec3 v_world;\n"
    "void main() {\n"
    "  vec2 corner = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) * 2.0 - 1.0;\n"
    "  v_world = vec3(corner.x * 40.0, 0.0, corner.y * 40.0);\n"
    "  v_uv = v_world.xz * 0.5;\n"
    "  gl_Position = view_projection * vec4(v_world, 1.0);\n"
    "}\n";

static const char *floor_fragment_source =
    "#version 460 core\n"
    "layout(binding = 0) uniform sampler2D grid;\n"
    "in vec2 v_uv;\n"
    "in vec3 v_world;\n"
    "layout(location = 0) out vec4 color;\n"
    "void main() {\n"
    "  float fade = exp(-0.0035 * dot(v_world.xz, v_world.xz));\n"
    "  vec3 sky = vec3(0.035, 0.04, 0.075);\n"
    "  color = vec4(mix(sky, texture(grid, v_uv).rgb, fade), 1.0);\n"
    "}\n";

static GLuint simulate, particles_program, floor_program;
static GLuint particle_buffer, list_buffer, command_buffer, parameter_buffer, frame_buffer;
static GLuint vao, empty_vao, grid;
static DrawCommand commands[CLASSES];
static int frames;

/* The number of frames drawn (the page and check.mjs read it). */
EMSCRIPTEN_KEEPALIVE int frame_count(void) { return frames; }

static GLuint shader(GLenum type, const char *source) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &source, NULL);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetShaderInfoLog(s, sizeof log, NULL, log);
        fprintf(stderr, "shader error: %s\n", log);
        exit(1);
    }
    return s;
}

static GLuint link_program(GLuint a, GLuint b) {
    GLuint p = glCreateProgram();
    glAttachShader(p, a);
    if (b) glAttachShader(p, b);
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetProgramInfoLog(p, sizeof log, NULL, log);
        fprintf(stderr, "link error: %s\n", log);
        exit(1);
    }
    glDeleteShader(a);
    if (b) glDeleteShader(b);
    return p;
}

/* Meshes, flat shaded (a normal per face): class 0 an octahedron, 1 a cube, 2 an elongated tetrahedron (a dart). */
static float vertices[(24 + 36 + 12) * 6];
static GLushort indices[24 + 36 + 12];
static int vertex_count, index_count;

static void triangle(const float *a, const float *b, const float *c) {
    float u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, v[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    float n[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
    float l = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    const float *p[3] = {a, b, c};
    for (int i = 0; i < 3; i++) {
        float *o = vertices + vertex_count * 6;
        memcpy(o, p[i], sizeof(float) * 3);
        o[3] = n[0] / l, o[4] = n[1] / l, o[5] = n[2] / l;
        indices[index_count++] = (GLushort)vertex_count++;
    }
}

static void build_meshes(void) {
    static const float o[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    static const int of[8][3] = {{0, 2, 4}, {2, 1, 4}, {1, 3, 4}, {3, 0, 4}, {2, 0, 5}, {1, 2, 5}, {3, 1, 5}, {0, 3, 5}};
    for (int f = 0; f < 8; f++) triangle(o[of[f][0]], o[of[f][1]], o[of[f][2]]);
    static const float c[8][3] = {{-.8f, -.8f, -.8f}, {.8f, -.8f, -.8f}, {.8f, .8f, -.8f}, {-.8f, .8f, -.8f},
                                  {-.8f, -.8f, .8f}, {.8f, -.8f, .8f}, {.8f, .8f, .8f}, {-.8f, .8f, .8f}};
    static const int cf[6][4] = {{4, 5, 6, 7}, {1, 0, 3, 2}, {5, 1, 2, 6}, {0, 4, 7, 3}, {7, 6, 2, 3}, {0, 1, 5, 4}};
    for (int f = 0; f < 6; f++) {
        triangle(c[cf[f][0]], c[cf[f][1]], c[cf[f][2]]);
        triangle(c[cf[f][0]], c[cf[f][2]], c[cf[f][3]]);
    }
    static const float t[4][3] = {{0, 0, 1.8f}, {0.9f, 0, -0.6f}, {-0.45f, 0.78f, -0.6f}, {-0.45f, -0.78f, -0.6f}};
    static const int tf[4][3] = {{0, 1, 2}, {0, 2, 3}, {0, 3, 1}, {1, 3, 2}};
    for (int f = 0; f < 4; f++) triangle(t[tf[f][0]], t[tf[f][1]], t[tf[f][2]]);
    /* Each class: its range of the index buffer, its part of the list buffer (base_instance). */
    const GLuint counts[CLASSES] = {24, 36, 12};
    GLuint first = 0;
    for (int i = 0; i < CLASSES; i++) {
        commands[i] = (DrawCommand){counts[i], 0, first, 0, (GLuint)(i * PARTICLES)};
        first += counts[i];
    }
}

static unsigned rng = 0x9e3779b9u;
static float frand(void) {
    rng ^= rng << 13, rng ^= rng >> 17, rng ^= rng << 5;
    return (float)(rng & 0xffffff) / 16777216.0f;
}

static void setup(void) {
    simulate = link_program(shader(GL_COMPUTE_SHADER, simulate_source), 0);
    particles_program = link_program(shader(GL_VERTEX_SHADER, particle_vertex_source), shader(GL_FRAGMENT_SHADER, particle_fragment_source));
    floor_program = link_program(shader(GL_VERTEX_SHADER, floor_vertex_source), shader(GL_FRAGMENT_SHADER, floor_fragment_source));

    /* Particles: position (w: size), velocity (w: brightness). */
    float *initial = malloc(sizeof(float) * 8 * PARTICLES);
    for (int i = 0; i < PARTICLES; i++) {
        float *p = initial + i * 8;
        /* Orbiting at speeds spread over the three classes (below 1.6, below 3.2, above). */
        float a = frand() * 6.2831853f, r = 1.0f + frand() * 4.0f, speed = 0.5f + frand() * 4.5f;
        p[0] = cosf(a) * r, p[1] = 0.3f + frand() * 3.0f, p[2] = sinf(a) * r, p[3] = frand();
        p[4] = -sinf(a) * speed, p[5] = (frand() - 0.5f) * 0.5f, p[6] = cosf(a) * speed, p[7] = frand();
    }
    glCreateBuffers(1, &particle_buffer);
    glNamedBufferStorage(particle_buffer, sizeof(float) * 8 * PARTICLES, initial, 0);
    free(initial);
    glCreateBuffers(1, &list_buffer);
    glNamedBufferStorage(list_buffer, sizeof(GLuint) * PARTICLES * CLASSES, NULL, 0);
    glCreateBuffers(1, &command_buffer);
    glNamedBufferStorage(command_buffer, sizeof commands, NULL, GL_DYNAMIC_STORAGE_BIT);
    const GLuint draw_count = CLASSES;
    glCreateBuffers(1, &parameter_buffer);
    glNamedBufferStorage(parameter_buffer, sizeof draw_count, &draw_count, 0);
    glCreateBuffers(1, &frame_buffer);
    glNamedBufferStorage(frame_buffer, sizeof(float) * 24, NULL, GL_DYNAMIC_STORAGE_BIT);

    build_meshes();
    GLuint vbo, ibo;
    glCreateBuffers(1, &vbo);
    glNamedBufferStorage(vbo, sizeof(float) * 6 * vertex_count, vertices, 0);
    glCreateBuffers(1, &ibo);
    glNamedBufferStorage(ibo, sizeof(GLushort) * index_count, indices, 0);
    glCreateVertexArrays(1, &vao);
    glVertexArrayVertexBuffer(vao, 0, vbo, 0, sizeof(float) * 6);
    glVertexArrayElementBuffer(vao, ibo);
    glEnableVertexArrayAttrib(vao, 0);
    glVertexArrayAttribFormat(vao, 0, 3, GL_FLOAT, GL_FALSE, 0);
    glVertexArrayAttribBinding(vao, 0, 0);
    glEnableVertexArrayAttrib(vao, 1);
    glVertexArrayAttribFormat(vao, 1, 3, GL_FLOAT, GL_FALSE, sizeof(float) * 3);
    glVertexArrayAttribBinding(vao, 1, 0);
    glCreateVertexArrays(1, &empty_vao);

    /* The floor: a grid texture with all its mip levels, filtered anisotropically (it is seen at a grazing angle). */
    enum { SIZE = 256, LEVELS = 9 };
    unsigned char *texels = malloc(SIZE * SIZE * 4);
    for (int y = 0; y < SIZE; y++)
        for (int x = 0; x < SIZE; x++) {
            unsigned char *t = texels + (y * SIZE + x) * 4;
            int line = x < 6 || y < 6, fine = (x % 32) < 2 || (y % 32) < 2;
            int checker = ((x / 128) ^ (y / 128)) & 1;
            t[0] = line ? 70 : fine ? 38 : checker ? 24 : 18;
            t[1] = line ? 110 : fine ? 52 : checker ? 28 : 21;
            t[2] = line ? 190 : fine ? 84 : checker ? 40 : 30;
            t[3] = 255;
        }
    glCreateTextures(GL_TEXTURE_2D, 1, &grid);
    glTextureStorage2D(grid, LEVELS, GL_RGBA8, SIZE, SIZE);
    glTextureSubImage2D(grid, 0, 0, 0, SIZE, SIZE, GL_RGBA, GL_UNSIGNED_BYTE, texels);
    free(texels);
    glGenerateTextureMipmap(grid);
    GLfloat max_anisotropy = 1.0f;
    glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY, &max_anisotropy);
    glTextureParameteri(grid, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTextureParameteri(grid, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTextureParameterf(grid, GL_TEXTURE_MAX_ANISOTROPY, max_anisotropy < 16.0f ? max_anisotropy : 16.0f);
    printf("GL_MAX_TEXTURE_MAX_ANISOTROPY: %g\n", max_anisotropy);

    glEnable(GL_DEPTH_TEST);
}

/* Column-major perspective * look_at(eye, (0, 1.4, 0)). */
static void view_projection(float out[16], const float eye[3], float aspect) {
    const float target[3] = {0, 1.4f, 0};
    float f[3] = {target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]};
    float l = sqrtf(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
    f[0] /= l, f[1] /= l, f[2] /= l;
    float s[3] = {-f[2], 0, f[0]}; /* f x (0, 1, 0) */
    l = sqrtf(s[0] * s[0] + s[2] * s[2]);
    s[0] /= l, s[2] /= l;
    float u[3] = {s[1] * f[2] - s[2] * f[1], s[2] * f[0] - s[0] * f[2], s[0] * f[1] - s[1] * f[0]};
    float view[16] = {s[0], u[0], -f[0], 0, s[1], u[1], -f[1], 0, s[2], u[2], -f[2], 0,
                      -(s[0] * eye[0] + s[1] * eye[1] + s[2] * eye[2]), -(u[0] * eye[0] + u[1] * eye[1] + u[2] * eye[2]),
                      f[0] * eye[0] + f[1] * eye[1] + f[2] * eye[2], 1};
    float t = 1.0f / tanf(0.9f / 2), near = 0.1f, far = 120.0f;
    float proj[16] = {t / aspect, 0, 0, 0, 0, t, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, 2 * far * near / (near - far), 0};
    for (int col = 0; col < 4; col++)
        for (int row = 0; row < 4; row++) {
            float sum = 0;
            for (int k = 0; k < 4; k++) sum += proj[k * 4 + row] * view[col * 4 + k];
            out[col * 4 + row] = sum;
        }
}

static void frame(double now, float dt) {
    int width, height;
    twilight_canvas_size(&width, &height);

    /* 1. Compute: move the particles, sort them into their classes, count each class into its draw command. */
    glNamedBufferSubData(command_buffer, 0, sizeof commands, commands); /* instance counts back to 0 */
    glUseProgram(simulate);
    glUniform1f(0, (float)now);
    glUniform1f(1, dt);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, particle_buffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, list_buffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, command_buffer);
    glDispatchCompute(PARTICLES / LOCAL_SIZE, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_COMMAND_BARRIER_BIT);

    /* 2. Draw. */
    float uniforms[24];
    float a = (float)now * 0.12f;
    const float eye[3] = {cosf(a) * 9.5f, 4.2f, sinf(a) * 9.5f};
    view_projection(uniforms, eye, (float)width / (float)height);
    uniforms[16] = eye[0], uniforms[17] = eye[1], uniforms[18] = eye[2], uniforms[19] = 1;
    uniforms[20] = 0.4f, uniforms[21] = 0.9f, uniforms[22] = 0.3f, uniforms[23] = 0;
    glNamedBufferSubData(frame_buffer, 0, sizeof uniforms, uniforms);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, frame_buffer);

    glViewport(0, 0, width, height);
    glClearColor(0.035f, 0.04f, 0.075f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glUseProgram(floor_program);
    glBindTextureUnit(0, grid);
    glBindVertexArray(empty_vao);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

    /* Three draws (one per class) in one call; their instance counts and the draw count are on the GPU. */
    glEnable(GL_CULL_FACE);
    glUseProgram(particles_program);
    glBindVertexArray(vao);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, command_buffer);
    glBindBuffer(GL_PARAMETER_BUFFER, parameter_buffer);
    glMultiDrawElementsIndirectCount(GL_TRIANGLES, GL_UNSIGNED_SHORT, (const void *)0, 0, CLASSES, sizeof(DrawCommand));
    glDisable(GL_CULL_FACE);

    frames++;
}

int main(void) {
    GLint major = 0, minor = 0, profile = 0;
    glGetIntegerv(GL_MAJOR_VERSION, &major);
    glGetIntegerv(GL_MINOR_VERSION, &minor);
    glGetIntegerv(GL_CONTEXT_PROFILE_MASK, &profile);
    printf("GL_VENDOR  : %s\n", (const char *)glGetString(GL_VENDOR));
    printf("GL_RENDERER: %s\n", (const char *)glGetString(GL_RENDERER));
    printf("GL_VERSION : %s\n", (const char *)glGetString(GL_VERSION));
    printf("GLSL       : %s\n", (const char *)glGetString(GL_SHADING_LANGUAGE_VERSION));
    if (major * 10 + minor < 46 || !(profile & GL_CONTEXT_CORE_PROFILE_BIT)) {
        fprintf(stderr, "this program needs an OpenGL 4.6 core profile context (got %d.%d, profile mask %d)\n", major, minor, profile);
        return 1;
    }

    setup();
    GLenum error = glGetError();
    if (error != GL_NO_ERROR) {
        fprintf(stderr, "GL error 0x%x after setup\n", error);
        return 1;
    }
    printf("ready: %d particles in %d classes, one glMultiDrawElementsIndirectCount per frame\n", PARTICLES, CLASSES);

    double last = emscripten_get_now() / 1000.0;
    for (;;) {
        double now = emscripten_get_now() / 1000.0;
        float dt = (float)(now - last);
        last = now;
        frame(now, dt > 0.05f ? 0.05f : dt);
        if (frames == 2 && (error = glGetError()) != GL_NO_ERROR) {
            fprintf(stderr, "GL error 0x%x in a frame\n", error);
            return 1;
        }
        twilight_swap_and_wait();
    }
}
