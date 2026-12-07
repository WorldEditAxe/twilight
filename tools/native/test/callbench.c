/* Call overhead of the native shim (server vs in-process mode): an EGL surfaceless core context, then
 *   - queued calls (no reply): glUniform1f on a bound program, glFlush'ed at the end with glFinish,
 *   - round trips: glGetIntegerv(GL_VIEWPORT) (a reply per call),
 *   - draws: glDrawArrays of one point, glFinish at the end.
 *   cc -O2 -o callbench tools/native/test/callbench.c -L<shim> -lEGL -lGL
 *   TWILIGHT_NATIVE_MODE=inproc|server ... ./callbench [iterations]
 */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef void *EGLDisplay;
typedef void *EGLContext;
typedef void *EGLConfig;
typedef int EGLint;
typedef unsigned int GLenum;
typedef unsigned int GLuint;
typedef int GLint;
typedef int GLsizei;
typedef char GLchar;
extern EGLDisplay eglGetDisplay(void *);
extern unsigned eglInitialize(EGLDisplay, EGLint *, EGLint *);
extern unsigned eglBindAPI(unsigned);
extern EGLContext eglCreateContext(EGLDisplay, EGLConfig, EGLContext, const EGLint *);
extern unsigned eglMakeCurrent(EGLDisplay, void *, void *, EGLContext);
extern void glUniform1f(GLint, float);
extern void glGetIntegerv(GLenum, GLint *);
extern void glFinish(void);
extern GLuint glCreateShader(GLenum);
extern void glShaderSource(GLuint, GLsizei, const GLchar *const *, const GLint *);
extern void glCompileShader(GLuint);
extern GLuint glCreateProgram(void);
extern void glAttachShader(GLuint, GLuint);
extern void glLinkProgram(GLuint);
extern void glUseProgram(GLuint);
extern GLint glGetUniformLocation(GLuint, const GLchar *);
extern void glGenVertexArrays(GLsizei, GLuint *);
extern void glBindVertexArray(GLuint);
extern void glDrawArrays(GLenum, GLint, GLsizei);

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    const int n = argc > 1 ? atoi(argv[1]) : 100000;
    EGLDisplay dpy = eglGetDisplay(NULL);
    eglInitialize(dpy, NULL, NULL);
    eglBindAPI(0x30A2);
    const EGLint attrs[] = {0x3098, 4, 0x30FB, 6, 0x30FD, 1, 0x3038};
    double t0 = now();
    EGLContext ctx = eglCreateContext(dpy, NULL, NULL, attrs);
    if (!ctx || !eglMakeCurrent(dpy, NULL, NULL, ctx))
    {
        fprintf(stderr, "no context\n");
        return 1;
    }
    const double tCreate = now() - t0;
    const char *vs = "#version 330 core\nuniform float u; void main() { gl_Position = vec4(u, 0.0, 0.0, 1.0); gl_PointSize = 1.0; }";
    const char *fs = "#version 330 core\nout vec4 o; void main() { o = vec4(1.0); }";
    GLuint p = glCreateProgram();
    GLuint s1 = glCreateShader(0x8B31), s2 = glCreateShader(0x8B30);
    glShaderSource(s1, 1, &vs, NULL);
    glShaderSource(s2, 1, &fs, NULL);
    glCompileShader(s1);
    glCompileShader(s2);
    glAttachShader(p, s1);
    glAttachShader(p, s2);
    glLinkProgram(p);
    glUseProgram(p);
    GLint loc = glGetUniformLocation(p, "u");
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glFinish();

    t0 = now();
    for (int i = 0; i < n; i++)
        glUniform1f(loc, (float)i);
    glFinish();
    const double tQueued = now() - t0;

    GLint vp[4];
    t0 = now();
    for (int i = 0; i < n / 10; i++)
        glGetIntegerv(0x0BA2, vp);
    const double tRound = now() - t0;

    t0 = now();
    for (int i = 0; i < n / 10; i++)
        glDrawArrays(0, 0, 1);
    glFinish();
    const double tDraw = now() - t0;

    printf("context creation %.1f ms\n", tCreate * 1e3);
    printf("queued call (glUniform1f): %.0f ns\n", tQueued / n * 1e9);
    printf("round trip (glGetIntegerv): %.0f ns\n", tRound / (n / 10) * 1e9);
    printf("draw (glDrawArrays, 1 point): %.0f ns\n", tDraw / (n / 10) * 1e9);
    return 0;
}
