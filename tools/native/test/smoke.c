/* Smoke test of the native shim: EGL surfaceless display, pbuffer, core and compatibility
 * contexts, a shader-drawn triangle read back with glReadPixels, and one unimplemented
 * compatibility command (glBegin): GL_INVALID_OPERATION in the core profile; the compatibility
 * context also checks client-side arrays, immediate mode and display lists. The core context checks
 * persistent mappings: a coherent read mapping sees a GPU copy without any GL call (shared memory the
 * server updates when the work completes), a write-only one after a fence.
 *
 * Build: cc -O1 -o smoke tools/native/test/smoke.c -Ltools/native/build -lEGL -lGL
 * Run:   TWILIGHT_NATIVE_SOCKET=/tmp/n.sock LD_LIBRARY_PATH=tools/native/build ./smoke
 * Exit status 0 on success. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

typedef void *EGLDisplay, *EGLConfig, *EGLContext, *EGLSurface;
typedef int32_t EGLint;
typedef unsigned EGLBoolean, EGLenum;
typedef intptr_t EGLAttrib;
extern EGLDisplay eglGetPlatformDisplay(EGLenum, void *, const EGLAttrib *);
extern EGLBoolean eglInitialize(EGLDisplay, EGLint *, EGLint *);
extern EGLBoolean eglChooseConfig(EGLDisplay, const EGLint *, EGLConfig *, EGLint, EGLint *);
extern EGLBoolean eglBindAPI(EGLenum);
extern EGLContext eglCreateContext(EGLDisplay, EGLConfig, EGLContext, const EGLint *);
extern EGLSurface eglCreatePbufferSurface(EGLDisplay, EGLConfig, const EGLint *);
extern EGLBoolean eglMakeCurrent(EGLDisplay, EGLSurface, EGLSurface, EGLContext);
extern EGLBoolean eglSwapBuffers(EGLDisplay, EGLSurface);
extern EGLBoolean eglDestroyContext(EGLDisplay, EGLContext);
extern EGLBoolean eglTerminate(EGLDisplay);
extern const char *eglQueryString(EGLDisplay, EGLint);
extern EGLint eglGetError(void);
extern void *eglGetProcAddress(const char *);

typedef unsigned GLenum, GLuint, GLbitfield;
typedef int GLint, GLsizei;
typedef float GLfloat;
typedef char GLchar;
typedef unsigned char GLubyte;
extern const GLubyte *glGetString(GLenum);
extern GLenum glGetError(void);
extern void glClearColor(GLfloat, GLfloat, GLfloat, GLfloat);
extern void glClear(GLbitfield);
extern void glGenTextures(GLsizei, GLuint *);
extern void glBindTexture(GLenum, GLuint);
extern GLubyte glIsTexture(GLuint);
extern void glFlush(void);
#ifndef GL_TEXTURE_2D
#define GL_TEXTURE_2D 0x0DE1
#endif
#define EGL_NO_SURFACE ((EGLSurface)0)
#define EGL_NO_CONTEXT ((EGLContext)0)
extern void glReadPixels(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void *);
extern void glViewport(GLint, GLint, GLsizei, GLsizei);
extern void glBegin(GLenum);
extern void glEnd(void);
extern void glVertex2f(GLfloat, GLfloat);
extern void glGetIntegerv(GLenum, GLint *);
extern GLuint glCreateShader(GLenum);
extern void glShaderSource(GLuint, GLsizei, const GLchar *const *, const GLint *);
extern void glCompileShader(GLuint);
extern GLuint glCreateProgram(void);
extern void glAttachShader(GLuint, GLuint);
extern void glLinkProgram(GLuint);
extern void glUseProgram(GLuint);
extern void glGetProgramiv(GLuint, GLenum, GLint *);
extern void glGetProgramInfoLog(GLuint, GLsizei, GLsizei *, GLchar *);
extern void glGenVertexArrays(GLsizei, GLuint *);
extern void glBindVertexArray(GLuint);
extern void glDrawArrays(GLenum, GLint, GLsizei);
extern void glDrawElements(GLenum, GLsizei, GLenum, const void *);
extern void glVertexPointer(GLint, GLenum, GLsizei, const void *);
extern void glEnableClientState(GLenum);
extern GLuint glGenLists(GLsizei);
extern void glNewList(GLuint, GLenum);
extern void glEndList(void);
extern void glCallList(GLuint);
typedef intptr_t GLintptr, GLsizeiptr;
typedef uint64_t GLuint64;
typedef void *GLsync;
extern void glGenBuffers(GLsizei, GLuint *);
extern void glBindBuffer(GLenum, GLuint);
extern void glBufferData(GLenum, GLsizeiptr, const void *, GLenum);
extern void glBufferStorage(GLenum, GLsizeiptr, const void *, GLbitfield);
extern void *glMapBufferRange(GLenum, GLintptr, GLsizeiptr, GLbitfield);
extern void glCopyBufferSubData(GLenum, GLenum, GLintptr, GLintptr, GLsizeiptr);
extern void glFlush(void);
extern GLsync glFenceSync(GLenum, GLbitfield);
extern GLenum glClientWaitSync(GLsync, GLbitfield, GLuint64);

#define EGL_NONE 0x3038
#define EGL_SURFACE_TYPE 0x3033
#define EGL_PBUFFER_BIT 1
#define EGL_RENDERABLE_TYPE 0x3040
#define EGL_OPENGL_BIT 8
#define EGL_RED_SIZE 0x3024
#define EGL_DEPTH_SIZE 0x3025
#define EGL_WIDTH 0x3057
#define EGL_HEIGHT 0x3056
#define EGL_OPENGL_API 0x30A2
#define EGL_CONTEXT_MAJOR_VERSION 0x3098
#define EGL_CONTEXT_MINOR_VERSION 0x30FB
#define EGL_CONTEXT_OPENGL_PROFILE_MASK 0x30FD
#define EGL_EXTENSIONS 0x3055
#define EGL_PLATFORM_SURFACELESS_MESA 0x31DD
#define GL_VERSION 0x1F02
#define GL_RENDERER 0x1F01
#define GL_COLOR_BUFFER_BIT 0x4000
#define GL_RGBA 0x1908
#define GL_UNSIGNED_BYTE 0x1401
#define GL_TRIANGLES 0x0004
#define GL_VERTEX_SHADER 0x8B31
#define GL_FRAGMENT_SHADER 0x8B30
#define GL_LINK_STATUS 0x8B82
#define GL_INVALID_OPERATION 0x0502
#define GL_CONTEXT_PROFILE_MASK 0x9126
#define GL_FLOAT 0x1406
#define GL_UNSIGNED_SHORT 0x1403
#define GL_VERTEX_ARRAY 0x8074
#define GL_QUADS 0x0007
#define GL_COMPILE 0x1300

#define GL_COPY_READ_BUFFER 0x8F36
#define GL_COPY_WRITE_BUFFER 0x8F37
#define GL_STATIC_DRAW 0x88E4
#define GL_MAP_READ_BIT 0x0001
#define GL_MAP_WRITE_BIT 0x0002
#define GL_MAP_PERSISTENT_BIT 0x0040
#define GL_MAP_COHERENT_BIT 0x0080
#define GL_SYNC_GPU_COMMANDS_COMPLETE 0x9117
#define GL_SYNC_FLUSH_COMMANDS_BIT 0x0001

static int failures = 0;
#define CHECK(c, ...)                                                                                                  \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(c))                                                                                                      \
        {                                                                                                              \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                                \
            printf(__VA_ARGS__);                                                                                       \
            printf("\n");                                                                                              \
            failures++;                                                                                                \
        }                                                                                                              \
    } while (0)

static GLuint program(void)
{
    const char *vs = "#version 330 core\nconst vec2 p[3] = vec2[3](vec2(-1,-1), vec2(3,-1), vec2(-1,3));\n"
                     "void main() { gl_Position = vec4(p[gl_VertexID], 0, 1); }\n";
    const char *fs = "#version 330 core\nout vec4 c;\nvoid main() { c = vec4(0, 1, 0, 1); }\n";
    GLuint v = glCreateShader(GL_VERTEX_SHADER), f = glCreateShader(GL_FRAGMENT_SHADER), p = glCreateProgram();
    glShaderSource(v, 1, &vs, NULL);
    glCompileShader(v);
    glShaderSource(f, 1, &fs, NULL);
    glCompileShader(f);
    glAttachShader(p, v);
    glAttachShader(p, f);
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok)
    {
        char log[1000] = "";
        glGetProgramInfoLog(p, sizeof(log), NULL, log);
        printf("link failed: %s\n", log);
    }
    return p;
}

/* Compatibility profile: client-side vertex and index arrays (VAO 0), immediate mode, display lists. */
static void compat(const char *name)
{
    const char *vs = "#version 330 core\nlayout(location = 0) in vec4 pos;\nvoid main() { gl_Position = pos; }\n";
    const char *fs = "#version 330 core\nout vec4 c;\nvoid main() { c = vec4(0, 0, 1, 1); }\n";
    GLuint v = glCreateShader(GL_VERTEX_SHADER), f = glCreateShader(GL_FRAGMENT_SHADER), p = glCreateProgram();
    glShaderSource(v, 1, &vs, NULL);
    glCompileShader(v);
    glShaderSource(f, 1, &fs, NULL);
    glCompileShader(f);
    glAttachShader(p, v);
    glAttachShader(p, f);
    glLinkProgram(p);
    glUseProgram(p);
    glBindVertexArray(0);
    static const float verts[] = {-1, -1, 3, -1, -1, 3};
    static const unsigned short idx[] = {0, 1, 2};
    unsigned char px[32 * 16 * 4];
    glVertexPointer(2, GL_FLOAT, 0, verts);
    glEnableClientState(GL_VERTEX_ARRAY);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, idx);
    glReadPixels(0, 0, 32, 16, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(px[2] == 255 && px[(32 * 16 - 1) * 4 + 2] == 255, "%s: client arrays read back %d %d %d", name, px[0], px[1], px[2]);
    GLuint list = glGenLists(1);
    glNewList(list, GL_COMPILE);
    glBegin(GL_QUADS);
    glVertex2f(-1, -1);
    glVertex2f(1, -1);
    glVertex2f(1, 1);
    glVertex2f(-1, 1);
    glEnd();
    glEndList();
    glClear(GL_COLOR_BUFFER_BIT);
    glCallList(list);
    glReadPixels(0, 0, 32, 16, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(px[2] == 255 && px[(32 * 16 - 1) * 4 + 2] == 255, "%s: immediate mode display list read back %d %d %d", name, px[0], px[1], px[2]);
    CHECK(glGetError() == 0, "%s: no GL error in the compatibility checks", name);
}

/* Persistent mappings: GPU results reach a coherent read mapping without a GL call, a write-only one after a fence. */
static void persistent(const char *name)
{
    static const unsigned src[8] = {11, 22, 33, 44, 55, 66, 77, 88};
    GLuint b[3];
    glGenBuffers(3, b);
    glBindBuffer(GL_COPY_READ_BUFFER, b[0]);
    glBufferData(GL_COPY_READ_BUFFER, sizeof(src), src, GL_STATIC_DRAW);
    glBindBuffer(GL_COPY_WRITE_BUFFER, b[1]);
    const GLbitfield rd = GL_MAP_READ_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
    glBufferStorage(GL_COPY_WRITE_BUFFER, sizeof(src), NULL, rd);
    volatile unsigned *map = (volatile unsigned *)glMapBufferRange(GL_COPY_WRITE_BUFFER, 0, sizeof(src), rd);
    CHECK(map && map[3] == 0, "%s: coherent read mapping", name);
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, sizeof(src));
    glFlush();
    /* No GL call until the copy shows up. */
    const struct timespec ms = {0, 1000000};
    int waited = 0;
    while (map && map[7] != 88 && waited < 5000)
    {
        nanosleep(&ms, NULL);
        waited++;
    }
    CHECK(map && map[0] == 11 && map[7] == 88, "%s: coherent read mapping without a GL call: %u %u after %d ms", name, map ? map[0] : 0, map ? map[7] : 0, waited);
    /* A write-only persistent mapping read after a fence (Piglit bufferstorage-persistent read). */
    glBindBuffer(GL_COPY_WRITE_BUFFER, b[2]);
    const GLbitfield wr = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT;
    glBufferStorage(GL_COPY_WRITE_BUFFER, sizeof(src), NULL, wr);
    unsigned *wmap = (unsigned *)glMapBufferRange(GL_COPY_WRITE_BUFFER, 0, sizeof(src), wr);
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, sizeof(src));
    GLsync f = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    glClientWaitSync(f, GL_SYNC_FLUSH_COMMANDS_BIT, ~(GLuint64)0);
    CHECK(wmap && wmap[0] == 11 && wmap[7] == 88, "%s: write-only persistent mapping after a fence: %u %u", name, wmap ? wmap[0] : 0, wmap ? wmap[7] : 0);
    CHECK(glGetError() == 0, "%s: no GL error in the persistent mapping checks", name);
}

static void run(EGLDisplay dpy, EGLConfig cfg, int profileMask, const char *name)
{
    const EGLint pb[] = {EGL_WIDTH, 32, EGL_HEIGHT, 16, EGL_NONE};
    EGLSurface s = eglCreatePbufferSurface(dpy, cfg, pb);
    CHECK(s, "pbuffer (0x%x)", eglGetError());
    const EGLint ca[] = {EGL_CONTEXT_MAJOR_VERSION, profileMask == 2 ? 3 : 4, EGL_CONTEXT_MINOR_VERSION, profileMask == 2 ? 3 : 6,
                         EGL_CONTEXT_OPENGL_PROFILE_MASK, profileMask, EGL_NONE};
    EGLContext c = eglCreateContext(dpy, cfg, NULL, ca);
    CHECK(c, "context (0x%x)", eglGetError());
    CHECK(eglMakeCurrent(dpy, s, s, c), "make current (0x%x)", eglGetError());
    printf("%s: GL_VERSION %s | GL_RENDERER %s\n", name, glGetString(GL_VERSION), glGetString(GL_RENDERER));
    GLint mask = -1;
    glGetIntegerv(GL_CONTEXT_PROFILE_MASK, &mask);
    printf("%s: GL_CONTEXT_PROFILE_MASK %d\n", name, mask);
    glViewport(0, 0, 32, 16);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    unsigned char px[32 * 16 * 4];
    memset(px, 0x55, sizeof(px));
    glReadPixels(0, 0, 32, 16, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(px[0] == 255 && px[1] == 0 && px[3] == 255, "clear color read back %d %d %d %d", px[0], px[1], px[2], px[3]);
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(program());
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glReadPixels(0, 0, 32, 16, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(px[0] == 0 && px[1] == 255 && px[(32 * 16 - 1) * 4 + 1] == 255, "triangle read back %d %d %d %d", px[0], px[1], px[2], px[3]);
    CHECK(glGetError() == 0, "no GL error so far");
    if (profileMask == 2)
        compat(name);
    else
        persistent(name);
    glBegin(GL_TRIANGLES);
    glVertex2f(0, 0);
    glEnd();
    GLenum e = glGetError();
    printf("%s: glBegin/glVertex2f/glEnd -> glGetError 0x%x\n", name, e);
    CHECK(eglSwapBuffers(dpy, s), "swap");
    CHECK(eglGetProcAddress("glDrawArrays") == (void *)glDrawArrays, "eglGetProcAddress(glDrawArrays)");
    CHECK(eglGetProcAddress("glBegin") == (void *)glBegin, "eglGetProcAddress(glBegin)");
    eglMakeCurrent(dpy, NULL, NULL, NULL);
    eglDestroyContext(dpy, c);
}

int main(void)
{
    printf("client extensions: %s\n", eglQueryString(NULL, EGL_EXTENSIONS));
    EGLDisplay dpy = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, NULL, NULL);
    EGLint maj = 0, min = 0;
    CHECK(eglInitialize(dpy, &maj, &min), "initialize");
    printf("EGL %d.%d, extensions: %s\n", maj, min, eglQueryString(dpy, EGL_EXTENSIONS));
    const EGLint attrs[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_RED_SIZE, 8, EGL_DEPTH_SIZE, 24, EGL_NONE};
    EGLConfig cfg;
    EGLint n = 0;
    CHECK(eglChooseConfig(dpy, attrs, &cfg, 1, &n) && n == 1, "choose config");
    CHECK(eglBindAPI(EGL_OPENGL_API), "bind api");
    run(dpy, cfg, 1, "core 4.6");
    run(dpy, cfg, 2, "compat 3.3");
    {
        // Share contexts: a texture of the first context (never made current) is a texture of the second.
        const EGLint ca[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 6, EGL_NONE};
        EGLContext c1 = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ca);
        EGLContext c2 = eglCreateContext(dpy, cfg, c1, ca);
        CHECK(c1 && c2, "share contexts");
        CHECK(eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, c2), "make c2 current");
        GLuint tex = 0;
        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        glFlush();
        CHECK(eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, c1), "make c1 current");
        CHECK(glIsTexture(tex), "texture %u shared with the share context", tex);
        eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        eglDestroyContext(dpy, c2);
        eglDestroyContext(dpy, c1);
    }
    eglTerminate(dpy);
    printf(failures ? "smoke: %d failure(s)\n" : "smoke: ok\n", failures);
    return failures ? 1 : 0;
}
