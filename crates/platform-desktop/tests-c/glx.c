/* GLX front end (tools/native/src/glx.cpp compiled into libGL.so.1 on the Rust engine): FBConfigs, contexts
 * (glXCreateNewContext, glXCreateContextAttribsARB), pbuffers and windows, make current, clear + readback, swaps,
 * sharing. Needs an X server ($DISPLAY: run.sh starts Xvfb) and libX11 (-lX11). Self-contained declarations. */
#define CHECK_NO_MAIN
#include "check.h"

typedef struct _XDisplay Display;
typedef unsigned long XID, Window, GLXDrawable, GLXPbuffer, GLXWindow;
typedef struct __GLXcontext *GLXContext;
typedef struct __GLXFBConfig *GLXFBConfig;
typedef int Bool;

Display *XOpenDisplay(const char *);
int XCloseDisplay(Display *);
Window XDefaultRootWindow(Display *);
Window XCreateSimpleWindow(Display *, Window, int, int, unsigned, unsigned, unsigned, unsigned long, unsigned long);
int XDestroyWindow(Display *, Window);
int XSync(Display *, Bool);
int XDefaultScreen(Display *);

#define GLX_DOUBLEBUFFER 5
#define GLX_RED_SIZE 8
#define GLX_GREEN_SIZE 9
#define GLX_BLUE_SIZE 10
#define GLX_ALPHA_SIZE 11
#define GLX_DEPTH_SIZE 12
#define GLX_DRAWABLE_TYPE 0x8010
#define GLX_RENDER_TYPE 0x8011
#define GLX_X_RENDERABLE 0x8012
#define GLX_RGBA_TYPE 0x8014
#define GLX_RGBA_BIT 1
#define GLX_WINDOW_BIT 1
#define GLX_PBUFFER_BIT 4
#define GLX_PBUFFER_WIDTH 0x8041
#define GLX_PBUFFER_HEIGHT 0x8040
#define GLX_CONTEXT_MAJOR_VERSION_ARB 0x2091
#define GLX_CONTEXT_MINOR_VERSION_ARB 0x2092
#define GLX_CONTEXT_PROFILE_MASK_ARB 0x9126
#define GLX_CONTEXT_CORE_PROFILE_BIT_ARB 1
#define GLX_CONTEXT_COMPATIBILITY_PROFILE_BIT_ARB 2
#define GLX_VENDOR 1
#define GLX_VERSION 2
#define GLX_EXTENSIONS 3

Bool glXQueryExtension(Display *, int *, int *);
Bool glXQueryVersion(Display *, int *, int *);
const char *glXQueryServerString(Display *, int, int);
const char *glXGetClientString(Display *, int);
const char *glXQueryExtensionsString(Display *, int);
GLXFBConfig *glXChooseFBConfig(Display *, int, const int *, int *);
int glXGetFBConfigAttrib(Display *, GLXFBConfig, int, int *);
GLXContext glXCreateNewContext(Display *, GLXFBConfig, int, GLXContext, Bool);
GLXPbuffer glXCreatePbuffer(Display *, GLXFBConfig, const int *);
void glXDestroyPbuffer(Display *, GLXPbuffer);
GLXWindow glXCreateWindow(Display *, GLXFBConfig, Window, const int *);
void glXDestroyWindow(Display *, GLXWindow);
Bool glXMakeContextCurrent(Display *, GLXDrawable, GLXDrawable, GLXContext);
void glXSwapBuffers(Display *, GLXDrawable);
void glXDestroyContext(Display *, GLXContext);
GLXContext glXGetCurrentContext(void);
void (*glXGetProcAddress(const unsigned char *))(void);
Bool glXIsDirect(Display *, GLXContext);

static Display *g_dpy;

static Display *dpy(void) {
    if (!g_dpy) g_dpy = XOpenDisplay(NULL);
    return g_dpy;
}

static GLXFBConfig fbconfig(int drawable_type, int dbl) {
    int attr[] = {GLX_X_RENDERABLE, 1, GLX_DRAWABLE_TYPE, drawable_type, GLX_RENDER_TYPE, GLX_RGBA_BIT, GLX_RED_SIZE, 8,
                  GLX_GREEN_SIZE, 8, GLX_BLUE_SIZE, 8, GLX_ALPHA_SIZE, 8, GLX_DEPTH_SIZE, 24, GLX_DOUBLEBUFFER, dbl, 0};
    int n = 0;
    GLXFBConfig *l = glXChooseFBConfig(dpy(), XDefaultScreen(dpy()), attr, &n);
    return l && n > 0 ? l[0] : NULL;
}

static void clear_and_check(float r, float g, float b, int w, int h) {
    glViewport(0, 0, w, h);
    glClearColor(r, g, b, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    uint8_t px[4] = {0};
    glReadPixels(w / 2, h / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK(abs(px[0] - (int)(r * 255 + 0.5f)) <= 1);
    CHECK(abs(px[1] - (int)(g * 255 + 0.5f)) <= 1);
    CHECK(abs(px[2] - (int)(b * 255 + 0.5f)) <= 1);
    CHECK_GL_OK();
}

typedef GLXContext (*CreateAttribs)(Display *, GLXFBConfig, GLXContext, Bool, const int *);

TEST(display_and_strings) {
    REQUIRE(dpy() != NULL);
    int eb = 0, er = 0, maj = 0, min = 0;
    CHECK(glXQueryExtension(dpy(), &eb, &er));
    CHECK(glXQueryVersion(dpy(), &maj, &min));
    CHECK_EQ_INT(maj, 1);
    CHECK(min >= 4);
    CHECK(glXGetClientString(dpy(), GLX_VENDOR) != NULL);
    const char *e = glXQueryExtensionsString(dpy(), 0);
    CHECK(e && strstr(e, "GLX_ARB_create_context"));
    CHECK(glXGetProcAddress((const unsigned char *)"glXCreateContextAttribsARB") != NULL);
    CHECK(glXGetProcAddress((const unsigned char *)"glClear") != NULL);
}

TEST(fbconfigs) {
    GLXFBConfig c = fbconfig(GLX_PBUFFER_BIT, 1);
    REQUIRE(c != NULL);
    int v = 0;
    CHECK_EQ_INT(glXGetFBConfigAttrib(dpy(), c, GLX_RED_SIZE, &v), 0);
    CHECK(v >= 8);
    CHECK(fbconfig(GLX_WINDOW_BIT, 1) != NULL);
    CHECK(fbconfig(GLX_WINDOW_BIT, 0) != NULL);
}

static void run_pbuffer(GLXContext (*mk)(GLXFBConfig), int w, int h) {
    GLXFBConfig fbc = fbconfig(GLX_PBUFFER_BIT, 1);
    REQUIRE(fbc != NULL);
    int pa[] = {GLX_PBUFFER_WIDTH, w, GLX_PBUFFER_HEIGHT, h, 0};
    GLXPbuffer pb = glXCreatePbuffer(dpy(), fbc, pa);
    REQUIRE(pb != 0);
    GLXContext ctx = mk(fbc);
    REQUIRE(ctx != NULL);
    CHECK(glXMakeContextCurrent(dpy(), pb, pb, ctx));
    CHECK(glXGetCurrentContext() == ctx);
    clear_and_check(0, 1, 0, w, h);
    clear_and_check(0.5f, 0, 1, w, h);
    glXSwapBuffers(dpy(), pb);
    CHECK_GL_OK();
    glXMakeContextCurrent(dpy(), 0, 0, NULL);
    glXDestroyContext(dpy(), ctx);
    glXDestroyPbuffer(dpy(), pb);
}

static GLXContext mk_new(GLXFBConfig c) { return glXCreateNewContext(dpy(), c, GLX_RGBA_TYPE, NULL, 1); }
static GLXContext mk_attribs_core(GLXFBConfig c) {
    int a[] = {GLX_CONTEXT_MAJOR_VERSION_ARB, 4, GLX_CONTEXT_MINOR_VERSION_ARB, 6, GLX_CONTEXT_PROFILE_MASK_ARB,
               GLX_CONTEXT_CORE_PROFILE_BIT_ARB, 0};
    CreateAttribs f = (CreateAttribs)glXGetProcAddress((const unsigned char *)"glXCreateContextAttribsARB");
    return f ? f(dpy(), c, NULL, 1, a) : NULL;
}

TEST(new_context_pbuffer) { run_pbuffer(mk_new, 32, 16); }
TEST(core_attribs_context_pbuffer) { run_pbuffer(mk_attribs_core, 24, 24); }

TEST(window_swaps) {
    GLXFBConfig fbc = fbconfig(GLX_WINDOW_BIT, 1);
    REQUIRE(fbc != NULL);
    Window w = XCreateSimpleWindow(dpy(), XDefaultRootWindow(dpy()), 0, 0, 48, 32, 0, 0, 0);
    REQUIRE(w != 0);
    GLXWindow gw = glXCreateWindow(dpy(), fbc, w, NULL);
    REQUIRE(gw != 0);
    GLXContext ctx = mk_new(fbc);
    REQUIRE(ctx != NULL);
    REQUIRE(glXMakeContextCurrent(dpy(), gw, gw, ctx));
    for (int i = 0; i < 3; i++) {
        clear_and_check(i / 2.0f, 0.25f, 0.75f, 48, 32);
        glXSwapBuffers(dpy(), gw);
    }
    XSync(dpy(), 0);
    glXMakeContextCurrent(dpy(), 0, 0, NULL);
    glXDestroyContext(dpy(), ctx);
    glXDestroyWindow(dpy(), gw);
    XDestroyWindow(dpy(), w);
}

TEST(shared_contexts) {
    GLXFBConfig fbc = fbconfig(GLX_PBUFFER_BIT, 1);
    REQUIRE(fbc != NULL);
    int pa[] = {GLX_PBUFFER_WIDTH, 8, GLX_PBUFFER_HEIGHT, 8, 0};
    GLXPbuffer pb = glXCreatePbuffer(dpy(), fbc, pa);
    GLXContext c1 = glXCreateNewContext(dpy(), fbc, GLX_RGBA_TYPE, NULL, 1);
    GLXContext c2 = glXCreateNewContext(dpy(), fbc, GLX_RGBA_TYPE, c1, 1);
    REQUIRE(pb && c1 && c2);
    REQUIRE(glXMakeContextCurrent(dpy(), pb, pb, c1));
    GLuint b = 0;
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferData(GL_ARRAY_BUFFER, 16, NULL, GL_STATIC_DRAW);
    glFinish();
    REQUIRE(glXMakeContextCurrent(dpy(), pb, pb, c2));
    CHECK(glIsBuffer(b));
    glXMakeContextCurrent(dpy(), 0, 0, NULL);
    glXDestroyContext(dpy(), c1);
    glXDestroyContext(dpy(), c2);
    glXDestroyPbuffer(dpy(), pb);
}

int main(int argc, char **argv) {
    if (!dpy()) {
        printf("SKIP glx: no X display ($DISPLAY)\n");
        return 0;
    }
    const char *filter = argc > 1 ? argv[1] : NULL;
    int passed = 0, failed = 0;
    for (int i = 0; i < g_ntests; i++) {
        if (filter && !strstr(g_tests[i].name, filter)) continue;
        g_test_failures = 0;
        g_current = g_tests[i].name;
        g_tests[i].fn();
        if (glXGetCurrentContext()) {
            FAILF("test left a context current");
            glXMakeContextCurrent(dpy(), 0, 0, NULL);
        }
        if (g_test_failures) { printf("FAIL %s\n", g_current); failed++; }
        else { printf("PASS %s\n", g_current); passed++; }
        fflush(stdout);
    }
    printf("SUMMARY %s: %d passed, %d failed\n", argv[0], passed, failed);
    return failed != 0;
}
