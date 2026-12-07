/* EGL front end (tools/native/src/egl.cpp compiled into libGL.so.1 on the Rust engine): displays, configs, pbuffer
 * and surfaceless contexts of every API / profile, rendering and readback, swaps, sharing, proc addresses,
 * teardown. Self-contained declarations (no system EGL headers); links against the libEGL.so.1 / libGL.so.1
 * symlinks of native/build-libs.sh (tests-c/run.sh makes them). Own main (no headless context). */
#define CHECK_NO_MAIN
#include "check.h"

typedef void *EGLDisplay, *EGLConfig, *EGLContext, *EGLSurface, *EGLNativeDisplayType;
typedef int EGLint;
typedef unsigned int EGLenum, EGLBoolean;

#define EGL_DEFAULT_DISPLAY ((EGLNativeDisplayType)0)
#define EGL_NO_DISPLAY ((EGLDisplay)0)
#define EGL_NO_CONTEXT ((EGLContext)0)
#define EGL_NO_SURFACE ((EGLSurface)0)
#define EGL_NONE 0x3038
#define EGL_SUCCESS 0x3000
#define EGL_RED_SIZE 0x3024
#define EGL_GREEN_SIZE 0x3023
#define EGL_BLUE_SIZE 0x3022
#define EGL_ALPHA_SIZE 0x3021
#define EGL_DEPTH_SIZE 0x3025
#define EGL_STENCIL_SIZE 0x3026
#define EGL_SURFACE_TYPE 0x3033
#define EGL_PBUFFER_BIT 0x0001
#define EGL_RENDERABLE_TYPE 0x3040
#define EGL_OPENGL_BIT 0x0008
#define EGL_OPENGL_ES2_BIT 0x0004
#define EGL_OPENGL_ES3_BIT 0x0040
#define EGL_OPENGL_API 0x30A2
#define EGL_OPENGL_ES_API 0x30A0
#define EGL_WIDTH 0x3057
#define EGL_HEIGHT 0x3056
#define EGL_CONTEXT_MAJOR_VERSION 0x3098
#define EGL_CONTEXT_MINOR_VERSION 0x30FB
#define EGL_CONTEXT_CLIENT_VERSION 0x3098
#define EGL_CONTEXT_OPENGL_PROFILE_MASK 0x30FD
#define EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT 0x1
#define EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT 0x2
#define EGL_VENDOR 0x3053
#define EGL_VERSION 0x3054
#define EGL_EXTENSIONS 0x3055
#define EGL_PLATFORM_SURFACELESS_MESA 0x31DD

EGLDisplay eglGetDisplay(EGLNativeDisplayType);
EGLDisplay eglGetPlatformDisplay(EGLenum, void *, const EGLint *);
EGLBoolean eglInitialize(EGLDisplay, EGLint *, EGLint *);
EGLBoolean eglTerminate(EGLDisplay);
const char *eglQueryString(EGLDisplay, EGLint);
EGLBoolean eglChooseConfig(EGLDisplay, const EGLint *, EGLConfig *, EGLint, EGLint *);
EGLBoolean eglGetConfigAttrib(EGLDisplay, EGLConfig, EGLint, EGLint *);
EGLBoolean eglBindAPI(EGLenum);
EGLSurface eglCreatePbufferSurface(EGLDisplay, EGLConfig, const EGLint *);
EGLBoolean eglQuerySurface(EGLDisplay, EGLSurface, EGLint, EGLint *);
EGLContext eglCreateContext(EGLDisplay, EGLConfig, EGLContext, const EGLint *);
EGLBoolean eglMakeCurrent(EGLDisplay, EGLSurface, EGLSurface, EGLContext);
EGLBoolean eglSwapBuffers(EGLDisplay, EGLSurface);
EGLBoolean eglDestroySurface(EGLDisplay, EGLSurface);
EGLBoolean eglDestroyContext(EGLDisplay, EGLContext);
EGLContext eglGetCurrentContext(void);
EGLint eglGetError(void);
void (*eglGetProcAddress(const char *))(void);

static EGLDisplay g_dpy;

static EGLDisplay display(void) {
    if (g_dpy) return g_dpy;
    g_dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    EGLint maj = 0, min = 0;
    if (g_dpy && !eglInitialize(g_dpy, &maj, &min)) g_dpy = EGL_NO_DISPLAY;
    return g_dpy;
}

static EGLConfig config(EGLint renderable, EGLint depth) {
    EGLint attr[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, renderable, EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8,
                     EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8, EGL_DEPTH_SIZE, depth, EGL_NONE};
    EGLConfig c = 0;
    EGLint n = 0;
    if (!eglChooseConfig(display(), attr, &c, 1, &n) || n < 1) return 0;
    return c;
}

/* Clears the current pbuffer with a color and reads the center pixel. */
static void clear_and_check(float r, float g, float b, int w, int h) {
    glViewport(0, 0, w, h);
    glClearColor(r, g, b, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    uint8_t px[4] = {0};
    glReadPixels(w / 2, h / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(abs(px[0] - (int)(r * 255 + 0.5f)) <= 1);
    CHECK(abs(px[1] - (int)(g * 255 + 0.5f)) <= 1);
    CHECK(abs(px[2] - (int)(b * 255 + 0.5f)) <= 1);
    CHECK_EQ_INT(px[3], 255);
    CHECK_GL_OK();
}

static int version_has(const char *s) {
    const char *v = (const char *)glGetString(GL_VERSION);
    return v && strstr(v, s);
}

TEST(display_and_strings) {
    EGLDisplay d = display();
    REQUIRE(d != EGL_NO_DISPLAY);
    CHECK(eglQueryString(d, EGL_VENDOR) != NULL);
    const char *v = eglQueryString(d, EGL_VERSION);
    REQUIRE(v != NULL);
    CHECK(strstr(v, "1.5") != NULL);
    const char *e = eglQueryString(d, EGL_EXTENSIONS);
    CHECK(e != NULL && strstr(e, "EGL_KHR_create_context"));
    EGLint maj = 0, min = 0;
    CHECK(eglInitialize(d, &maj, &min));
    CHECK_EQ_INT(maj, 1);
    CHECK_EQ_INT(min, 5);
    /* The surfaceless platform is a display of its own. */
    EGLDisplay s = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL);
    CHECK(s != EGL_NO_DISPLAY);
    CHECK(eglInitialize(s, &maj, &min));
}

TEST(configs) {
    EGLConfig c = config(EGL_OPENGL_BIT, 24);
    REQUIRE(c != 0);
    EGLint v = 0;
    CHECK(eglGetConfigAttrib(display(), c, EGL_DEPTH_SIZE, &v));
    CHECK(v >= 24);
    CHECK(eglGetConfigAttrib(display(), c, EGL_RED_SIZE, &v));
    CHECK_EQ_INT(v, 8);
    CHECK(config(EGL_OPENGL_ES2_BIT, 0) != 0);
    CHECK(config(EGL_OPENGL_ES3_BIT, 0) != 0);
}

static void run_pbuffer_context(EGLenum api, EGLint renderable, const EGLint *ctxattr, const char *version_part, int w, int h) {
    REQUIRE(eglBindAPI(api));
    EGLConfig cfg = config(renderable, 24);
    REQUIRE(cfg != 0);
    EGLint pb[] = {EGL_WIDTH, w, EGL_HEIGHT, h, EGL_NONE};
    EGLSurface surf = eglCreatePbufferSurface(display(), cfg, pb);
    REQUIRE(surf != EGL_NO_SURFACE);
    EGLint qw = 0, qh = 0;
    CHECK(eglQuerySurface(display(), surf, EGL_WIDTH, &qw));
    CHECK(eglQuerySurface(display(), surf, EGL_HEIGHT, &qh));
    CHECK_EQ_INT(qw, w);
    CHECK_EQ_INT(qh, h);
    EGLContext ctx = eglCreateContext(display(), cfg, EGL_NO_CONTEXT, ctxattr);
    if (ctx == EGL_NO_CONTEXT) FAILF("eglCreateContext failed (0x%x)", eglGetError());
    REQUIRE(ctx != EGL_NO_CONTEXT);
    if (!eglMakeCurrent(display(), surf, surf, ctx)) FAILF("eglMakeCurrent failed (0x%x)", eglGetError());
    CHECK(eglGetCurrentContext() == ctx);
    if (version_part) CHECK(version_has(version_part));
    clear_and_check(0.0f, 1.0f, 0.0f, w, h);
    clear_and_check(1.0f, 0.0f, 0.5f, w, h);
    CHECK(eglSwapBuffers(display(), surf));
    /* The back buffer is preserved by a swap. */
    uint8_t px[4] = {0};
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(px[0] > 250);
    CHECK(eglMakeCurrent(display(), EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT));
    CHECK(eglDestroyContext(display(), ctx));
    CHECK(eglDestroySurface(display(), surf));
}

TEST(core_4_6_pbuffer) {
    EGLint a[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 6, EGL_CONTEXT_OPENGL_PROFILE_MASK,
                  EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE};
    run_pbuffer_context(EGL_OPENGL_API, EGL_OPENGL_BIT, a, "4.6", 32, 24);
}

TEST(compat_pbuffer) {
    EGLint a[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 5, EGL_CONTEXT_OPENGL_PROFILE_MASK,
                  EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT, EGL_NONE};
    run_pbuffer_context(EGL_OPENGL_API, EGL_OPENGL_BIT, a, NULL, 16, 16);
}

TEST(gles_3_2_pbuffer) {
    EGLint a[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 2, EGL_NONE};
    run_pbuffer_context(EGL_OPENGL_ES_API, EGL_OPENGL_ES3_BIT, a, "OpenGL ES", 20, 12);
}

TEST(gles_2_0_pbuffer) {
    EGLint a[] = {EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE};
    run_pbuffer_context(EGL_OPENGL_ES_API, EGL_OPENGL_ES2_BIT, a, "OpenGL ES", 8, 8);
}

TEST(pbuffer_size_changes_between_surfaces) {
    REQUIRE(eglBindAPI(EGL_OPENGL_API));
    EGLConfig cfg = config(EGL_OPENGL_BIT, 24);
    REQUIRE(cfg != 0);
    EGLint a[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 6, EGL_NONE};
    EGLContext ctx = eglCreateContext(display(), cfg, EGL_NO_CONTEXT, a);
    REQUIRE(ctx != EGL_NO_CONTEXT);
    EGLint p1[] = {EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE}, p2[] = {EGL_WIDTH, 40, EGL_HEIGHT, 8, EGL_NONE};
    EGLSurface s1 = eglCreatePbufferSurface(display(), cfg, p1), s2 = eglCreatePbufferSurface(display(), cfg, p2);
    REQUIRE(s1 && s2);
    REQUIRE(eglMakeCurrent(display(), s1, s1, ctx));
    clear_and_check(1, 0, 0, 16, 16);
    REQUIRE(eglMakeCurrent(display(), s2, s2, ctx));
    clear_and_check(0, 0, 1, 40, 8);
    /* s1 keeps its own contents. */
    REQUIRE(eglMakeCurrent(display(), s1, s1, ctx));
    uint8_t px[4] = {0};
    glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(px[0] == 255 && px[2] == 0);
    eglMakeCurrent(display(), EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(display(), ctx);
    eglDestroySurface(display(), s1);
    eglDestroySurface(display(), s2);
}

TEST(shared_contexts_see_each_others_buffers) {
    REQUIRE(eglBindAPI(EGL_OPENGL_API));
    EGLConfig cfg = config(EGL_OPENGL_BIT, 24);
    REQUIRE(cfg != 0);
    EGLint a[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 6, EGL_NONE};
    EGLContext c1 = eglCreateContext(display(), cfg, EGL_NO_CONTEXT, a);
    EGLContext c2 = eglCreateContext(display(), cfg, c1, a);
    EGLContext c3 = eglCreateContext(display(), cfg, EGL_NO_CONTEXT, a);
    REQUIRE(c1 && c2 && c3);
    EGLint pb[] = {EGL_WIDTH, 8, EGL_HEIGHT, 8, EGL_NONE};
    EGLSurface s = eglCreatePbufferSurface(display(), cfg, pb);
    REQUIRE(s);
    REQUIRE(eglMakeCurrent(display(), s, s, c1));
    GLuint buf = 0;
    glGenBuffers(1, &buf);
    glBindBuffer(GL_ARRAY_BUFFER, buf);
    const uint8_t data[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    glBufferData(GL_ARRAY_BUFFER, sizeof data, data, GL_STATIC_DRAW);
    glFinish();
    CHECK_GL_OK();
    REQUIRE(eglMakeCurrent(display(), s, s, c2));
    CHECK(glIsBuffer(buf));
    uint8_t back[8] = {0};
    glBindBuffer(GL_ARRAY_BUFFER, buf);
    glGetBufferSubData(GL_ARRAY_BUFFER, 0, sizeof back, back);
    CHECK_BYTES(back, data, 8);
    CHECK_GL_OK();
    /* An unrelated context does not see it. */
    REQUIRE(eglMakeCurrent(display(), s, s, c3));
    CHECK(!glIsBuffer(buf));
    eglMakeCurrent(display(), EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(display(), c1);
    eglDestroyContext(display(), c2);
    eglDestroyContext(display(), c3);
    eglDestroySurface(display(), s);
}

TEST(surfaceless_make_current) {
    REQUIRE(eglBindAPI(EGL_OPENGL_API));
    EGLConfig cfg = config(EGL_OPENGL_BIT, 0);
    REQUIRE(cfg != 0);
    EGLint a[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 6, EGL_NONE};
    EGLContext ctx = eglCreateContext(display(), cfg, EGL_NO_CONTEXT, a);
    REQUIRE(ctx != EGL_NO_CONTEXT);
    if (!eglMakeCurrent(display(), EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)) FAILF("surfaceless eglMakeCurrent: 0x%x", eglGetError());
    CHECK(eglGetCurrentContext() == ctx);
    GLuint b = 0;
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferData(GL_ARRAY_BUFFER, 16, NULL, GL_STATIC_DRAW);
    CHECK(glIsBuffer(b));
    CHECK_GL_OK();
    eglMakeCurrent(display(), EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(display(), ctx);
}

TEST(proc_addresses) {
    CHECK(eglGetProcAddress("glClear") != NULL);
    CHECK(eglGetProcAddress("glReadPixels") != NULL);
    CHECK(eglGetProcAddress("glBufferStorage") != NULL);
    CHECK(eglGetProcAddress("eglCreateContext") != NULL);
    CHECK(eglGetProcAddress("eglSwapBuffers") != NULL);
    CHECK(eglGetProcAddress("glNoSuchFunction") == NULL);
    /* The pointer is the library's own entry point. */
    CHECK((void *)eglGetProcAddress("glClear") == (void *)glClear);
}

TEST(terminate_last) {
    EGLDisplay d = display();
    REQUIRE(d != EGL_NO_DISPLAY);
    CHECK(eglTerminate(d));
    g_dpy = EGL_NO_DISPLAY;
    /* The display initializes again. */
    CHECK(display() != EGL_NO_DISPLAY);
}


/* ---- regressions of the dEQP-EGL / Piglit GLX rounds ---- */

#define GL_EXTENSIONS 0x1F03
#define GL_DONT_CARE 0x1100
#define GL_TRIANGLES 0x0004
const GLubyte *glGetStringi(GLenum, GLuint);
void glDebugMessageInsert(GLenum, GLenum, GLuint, GLenum, GLsizei, const char *);
void glDebugMessageCallback(void *, const void *);
void glDebugMessageControl(GLenum, GLenum, GLenum, GLsizei, const GLuint *, GLboolean);
GLuint glCreateShader(GLenum);
void glShaderSource(GLuint, GLsizei, const char *const *, const GLint *);
void glCompileShader(GLuint);
GLuint glCreateProgram(void);
void glAttachShader(GLuint, GLuint);
void glLinkProgram(GLuint);
void glUseProgram(GLuint);
GLint glGetAttribLocation(GLuint, const char *);
void glEnableVertexAttribArray(GLuint);
void glVertexAttribPointer(GLuint, GLint, GLenum, GLboolean, GLsizei, const void *);
void glDrawArrays(GLenum, GLint, GLsizei);
void glBindBufferBase(GLenum, GLuint, GLuint);
void glDispatchCompute(GLuint, GLuint, GLuint);
void glMemoryBarrier(GLbitfield);
void glFlush(void);
void glFinish(void);

static EGLContext make_ctx(EGLenum api, EGLint renderable, const EGLint *attribs, EGLContext share, EGLSurface *surf) {
    if (!eglBindAPI(api)) return 0;
    EGLConfig cfg = config(renderable, 24);
    if (!cfg) return 0;
    EGLContext c = eglCreateContext(display(), cfg, share, attribs);
    if (surf && !*surf) {
        EGLint pb[] = {EGL_WIDTH, 32, EGL_HEIGHT, 32, EGL_NONE};
        *surf = eglCreatePbufferSurface(display(), cfg, pb);
    }
    return c;
}

TEST(share_group_survives_destroyed_share_context) {
    EGLint a[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 6, EGL_NONE};
    EGLSurface s = 0;
    EGLContext c1 = make_ctx(EGL_OPENGL_API, EGL_OPENGL_BIT, a, EGL_NO_CONTEXT, &s);
    REQUIRE(c1 && s);
    EGLContext c2 = make_ctx(EGL_OPENGL_API, EGL_OPENGL_BIT, a, c1, &s);
    EGLContext c3 = make_ctx(EGL_OPENGL_API, EGL_OPENGL_BIT, a, c1, &s);
    REQUIRE(c2 && c3);
    /* c1 goes before any context of the group was made current: the others still share one group. */
    CHECK(eglDestroyContext(display(), c1));
    REQUIRE(eglMakeCurrent(display(), s, s, c2));
    GLuint buf = 0;
    glGenBuffers(1, &buf);
    glBindBuffer(GL_ARRAY_BUFFER, buf);
    glBufferData(GL_ARRAY_BUFFER, 4, NULL, GL_STATIC_DRAW);
    glFinish();
    /* Only the never-current c3 survives; the already-created objects remain shared. */
    CHECK(eglMakeCurrent(display(), EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT));
    CHECK(eglDestroyContext(display(), c2));
    REQUIRE(eglMakeCurrent(display(), s, s, c3));
    CHECK(glIsBuffer(buf));
    eglMakeCurrent(display(), EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(display(), c3);
    eglDestroySurface(display(), s);
}

TEST(gl_strings_outlive_the_context) {
    EGLint a[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 6, EGL_NONE};
    EGLSurface s = 0;
    EGLContext c = make_ctx(EGL_OPENGL_API, EGL_OPENGL_BIT, a, EGL_NO_CONTEXT, &s);
    REQUIRE(c && eglMakeCurrent(display(), s, s, c));
    const char *ext = (const char *)glGetStringi(GL_EXTENSIONS, 0);
    const char *ver = (const char *)glGetString(GL_VERSION);
    REQUIRE(ext && ver);
    char e0[256], v0[256];
    snprintf(e0, sizeof e0, "%s", ext);
    snprintf(v0, sizeof v0, "%s", ver);
    eglMakeCurrent(display(), EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(display(), c);
    /* A second context: the first one's memory is reused. */
    EGLContext c2 = make_ctx(EGL_OPENGL_API, EGL_OPENGL_BIT, a, EGL_NO_CONTEXT, &s);
    REQUIRE(c2 && eglMakeCurrent(display(), s, s, c2));
    for (int i = 0; i < 400; i++) (void)glGetStringi(GL_EXTENSIONS, i % 300);
    CHECK(strcmp(ext, e0) == 0);
    CHECK(strcmp(ver, v0) == 0);
    eglMakeCurrent(display(), EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(display(), c2);
    eglDestroySurface(display(), s);
}

TEST(debug_log_state_and_context_flags) {
    EGLint a[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 3, 0x30FC /* EGL_CONTEXT_FLAGS_KHR */, 1 | 4, EGL_NONE};
    EGLSurface s = 0;
    EGLContext c = make_ctx(EGL_OPENGL_API, EGL_OPENGL_BIT, a, EGL_NO_CONTEXT, &s);
    REQUIRE(c && eglMakeCurrent(display(), s, s, c));
    GLint flags = 0, logged = 0, max = 0, robust = 0;
    glGetIntegerv(0x821E /* GL_CONTEXT_FLAGS */, &flags);
    CHECK((flags & 2) != 0); /* debug */
    CHECK((flags & 4) != 0); /* robust access */
    glGetIntegerv(0x90F3 /* GL_CONTEXT_ROBUST_ACCESS */, &robust);
    CHECK(robust != 0);
    glGetIntegerv(0x9144 /* GL_MAX_DEBUG_LOGGED_MESSAGES */, &max);
    glDebugMessageControl(GL_DONT_CARE, GL_DONT_CARE, GL_DONT_CARE, 0, NULL, GL_TRUE);
    for (int i = 0; i < max + 1; i++) glDebugMessageInsert(0x824A, 0x824C, i, 0x9147, 3, "msg");
    glGetIntegerv(0x9145 /* GL_DEBUG_LOGGED_MESSAGES */, &logged);
    CHECK_EQ_INT(logged, max);
    eglMakeCurrent(display(), EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(display(), c);
    eglDestroySurface(display(), s);
}

TEST(es2_client_arrays_two_attributes) {
    EGLint a[] = {EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE};
    EGLSurface s = 0;
    EGLContext c = make_ctx(EGL_OPENGL_ES_API, EGL_OPENGL_ES2_BIT, a, EGL_NO_CONTEXT, &s);
    REQUIRE(c && eglMakeCurrent(display(), s, s, c));
    const char *vs = "attribute vec4 a_pos; attribute vec4 a_col; varying vec4 v; void main() { gl_Position = a_pos; v = a_col; }";
    const char *fs = "varying mediump vec4 v; void main() { gl_FragColor = v; }";
    GLuint v = glCreateShader(0x8B31), f = glCreateShader(0x8B30), p = glCreateProgram();
    glShaderSource(v, 1, &vs, NULL);
    glShaderSource(f, 1, &fs, NULL);
    glCompileShader(v);
    glCompileShader(f);
    glAttachShader(p, v);
    glAttachShader(p, f);
    glLinkProgram(p);
    glUseProgram(p);
    GLint lp = glGetAttribLocation(p, "a_pos"), lc = glGetAttribLocation(p, "a_col");
    float pos[] = {-1, -1, 0, 1, -1, 1, 0, 1, 1, 1, 0, 1};
    uint8_t col[] = {255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255};
    glViewport(0, 0, 32, 32);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnableVertexAttribArray(lp);
    glEnableVertexAttribArray(lc);
    glVertexAttribPointer(lp, 4, GL_FLOAT, GL_FALSE, 0, pos);
    glVertexAttribPointer(lc, 4, GL_UNSIGNED_BYTE, GL_TRUE, 0, col);
    /* Several draws: the arena offset of the uploads is not zero from the second on. */
    for (int i = 0; i < 3; i++) glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_GL_OK();
    uint8_t px[4] = {0};
    glReadPixels(4, 28, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(px[0] == 255 && px[1] == 0 && px[2] == 0 && px[3] == 255);
    eglMakeCurrent(display(), EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(display(), c);
    eglDestroySurface(display(), s);
}

TEST(persistent_mapping_write_reaches_earlier_recorded_dispatches) {
    EGLint a[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 6, EGL_NONE};
    EGLSurface s = 0;
    EGLContext c = make_ctx(EGL_OPENGL_API, EGL_OPENGL_BIT, a, EGL_NO_CONTEXT, &s);
    REQUIRE(c && eglMakeCurrent(display(), s, s, c));
    const char *cs = "#version 430\nlayout(local_size_x = 1) in; layout(std430, binding = 0) buffer B { int e[2]; } b;\n"
                     "void main() { b.e[0] = b.e[1] + 1; }";
    GLuint sh = glCreateShader(0x91B9), p = glCreateProgram();
    glShaderSource(sh, 1, &cs, NULL);
    glCompileShader(sh);
    glAttachShader(p, sh);
    glLinkProgram(p);
    glUseProgram(p);
    GLuint buf = 0;
    glGenBuffers(1, &buf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    GLbitfield fl = 0x1 | 0x2 | 0x40 | 0x80; /* read | write | persistent | coherent */
    glBufferStorage(GL_SHADER_STORAGE_BUFFER, 8, NULL, fl);
    volatile int *ptr = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, 8, fl);
    REQUIRE(ptr != NULL);
    ptr[0] = 0;
    ptr[1] = 50000; /* only the low two bytes differ from the initial zeros: an unaligned changed range */
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(0xFFFFFFFFu);
    glFinish();
    CHECK_EQ_INT(ptr[0], 50001);
    CHECK_GL_OK();
    eglMakeCurrent(display(), EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(display(), c);
    eglDestroySurface(display(), s);
}

int main(int argc, char **argv) {
    const char *filter = argc > 1 ? argv[1] : NULL;
    int passed = 0, failed = 0;
    for (int i = 0; i < g_ntests; i++) {
        if (filter && !strstr(g_tests[i].name, filter)) continue;
        g_test_failures = 0;
        g_current = g_tests[i].name;
        g_tests[i].fn();
        if (eglGetCurrentContext() == EGL_NO_CONTEXT) {} else {
            FAILF("test left a context current");
            eglMakeCurrent(display(), EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        }
        if (g_test_failures) { printf("FAIL %s\n", g_current); failed++; }
        else { printf("PASS %s\n", g_current); passed++; }
        fflush(stdout);
    }
    printf("SUMMARY %s: %d passed, %d failed\n", argv[0], passed, failed);
    return failed != 0;
}
