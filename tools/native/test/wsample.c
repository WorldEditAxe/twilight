/* Window toolkit samples on the native shim: an SDL2 or GLFW window with a GL 3.3 core context (shader triangle on a
 * cleared background, 120 frames with vsync, a resize in between), checked with glReadPixels of the front buffer.
 *   cc -DUSE_SDL  -o sdlsample  tools/native/test/wsample.c $(pkg-config --cflags --libs sdl2)
 *   cc -DUSE_GLFW -o glfwsample tools/native/test/wsample.c $(pkg-config --cflags --libs glfw3)
 *   LD_LIBRARY_PATH=<shim> ./sdlsample      -> "sdl: ok"
 * EGL instead of GLX: SDL_VIDEO_X11_FORCE_EGL=1 (SDL) / WSAMPLE_EGL=1 (GLFW); Wayland: SDL_VIDEODRIVER=wayland (SDL) /
 * WSAMPLE_WAYLAND=1 (GLFW).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef USE_SDL
#include <SDL2/SDL.h>
#define NAME "sdl"
#else
#include <GLFW/glfw3.h>
#define NAME "glfw"
#endif

typedef unsigned int GLenum;
typedef unsigned int GLuint;
typedef int GLint;
typedef int GLsizei;
typedef char GLchar;
typedef float GLfloat;
typedef unsigned char GLubyte;
typedef void (*PFN)(void);

static PFN getProc(const char *name)
{
#ifdef USE_SDL
    return (PFN)SDL_GL_GetProcAddress(name);
#else
    return (PFN)glfwGetProcAddress(name);
#endif
}

#define GLF(ret, name, args) static ret(*p_##name) args
GLF(void, glClearColor, (GLfloat, GLfloat, GLfloat, GLfloat));
GLF(void, glClear, (GLenum));
GLF(void, glViewport, (GLint, GLint, GLsizei, GLsizei));
GLF(GLuint, glCreateShader, (GLenum));
GLF(void, glShaderSource, (GLuint, GLsizei, const GLchar *const *, const GLint *));
GLF(void, glCompileShader, (GLuint));
GLF(GLuint, glCreateProgram, (void));
GLF(void, glAttachShader, (GLuint, GLuint));
GLF(void, glLinkProgram, (GLuint));
GLF(void, glUseProgram, (GLuint));
GLF(void, glGenVertexArrays, (GLsizei, GLuint *));
GLF(void, glBindVertexArray, (GLuint));
GLF(void, glDrawArrays, (GLenum, GLint, GLsizei));
GLF(void, glReadBuffer, (GLenum));
GLF(void, glReadPixels, (GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void *));
GLF(const GLubyte *, glGetString, (GLenum));
GLF(GLenum, glGetError, (void));
#define LOAD(name) p_##name = (void *)getProc(#name)

int main(void)
{
    int w = 160, h = 120;
#ifdef USE_SDL
    if (SDL_Init(SDL_INIT_VIDEO) != 0)
    {
        fprintf(stderr, "SDL_Init: %s\n", SDL_GetError());
        return 2;
    }
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    SDL_Window *win = SDL_CreateWindow("twilight " NAME, 0, 0, w, h, SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE);
    if (!win)
    {
        fprintf(stderr, "SDL_CreateWindow: %s\n", SDL_GetError());
        return 1;
    }
    SDL_GLContext ctx = SDL_GL_CreateContext(win);
    if (!ctx)
    {
        fprintf(stderr, "SDL_GL_CreateContext: %s\n", SDL_GetError());
        return 1;
    }
    SDL_GL_SetSwapInterval(1);
#else
    if (getenv("WSAMPLE_WAYLAND"))
    {
        glfwInitHint(GLFW_PLATFORM, GLFW_PLATFORM_WAYLAND);
        glfwInitHint(GLFW_WAYLAND_LIBDECOR, GLFW_WAYLAND_DISABLE_LIBDECOR); // (headless compositors have no seat)
    }
    if (!glfwInit())
    {
        const char *e = NULL;
        glfwGetError(&e);
        fprintf(stderr, "glfwInit: %s\n", e ? e : "?");
        return 2;
    }
    if (getenv("WSAMPLE_EGL") || getenv("WSAMPLE_WAYLAND"))
        glfwWindowHint(GLFW_CONTEXT_CREATION_API, GLFW_EGL_CONTEXT_API);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    GLFWwindow *win = glfwCreateWindow(w, h, "twilight " NAME, NULL, NULL);
    if (!win)
    {
        const char *e = NULL;
        glfwGetError(&e);
        fprintf(stderr, "glfwCreateWindow: %s\n", e ? e : "?");
        return 1;
    }
    glfwMakeContextCurrent(win);
    glfwSwapInterval(1);
#endif
    LOAD(glClearColor); LOAD(glClear); LOAD(glViewport); LOAD(glCreateShader); LOAD(glShaderSource); LOAD(glCompileShader);
    LOAD(glCreateProgram); LOAD(glAttachShader); LOAD(glLinkProgram); LOAD(glUseProgram); LOAD(glGenVertexArrays);
    LOAD(glBindVertexArray); LOAD(glDrawArrays); LOAD(glReadBuffer); LOAD(glReadPixels); LOAD(glGetString); LOAD(glGetError);
    printf(NAME ": %s | %s\n", p_glGetString(0x1F02), p_glGetString(0x1F01));
    const char *vs = "#version 330 core\nvoid main() { vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);"
                     " gl_Position = vec4(p * 0.5, 0.0, 1.0); }";
    const char *fs = "#version 330 core\nout vec4 o; void main() { o = vec4(0.0, 1.0, 0.0, 1.0); }";
    GLuint p = p_glCreateProgram(), s1 = p_glCreateShader(0x8B31), s2 = p_glCreateShader(0x8B30);
    p_glShaderSource(s1, 1, &vs, NULL);
    p_glShaderSource(s2, 1, &fs, NULL);
    p_glCompileShader(s1);
    p_glCompileShader(s2);
    p_glAttachShader(p, s1);
    p_glAttachShader(p, s2);
    p_glLinkProgram(p);
    GLuint vao;
    p_glGenVertexArrays(1, &vao);
    p_glBindVertexArray(vao);
    p_glUseProgram(p);
    int failures = 0;
    for (int frame = 0; frame < 120; frame++)
    {
        if (frame == 60)
        {
            w = 200;
            h = 150;
#ifdef USE_SDL
            SDL_SetWindowSize(win, w, h);
#else
            glfwSetWindowSize(win, w, h);
#endif
        }
#ifdef USE_SDL
        SDL_Event ev;
        while (SDL_PollEvent(&ev))
        {
        }
        SDL_GL_GetDrawableSize(win, &w, &h);
#else
        glfwPollEvents();
        glfwGetFramebufferSize(win, &w, &h);
#endif
        p_glViewport(0, 0, w, h);
        p_glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
        p_glClear(0x4000);
        p_glDrawArrays(4, 0, 3);
#ifdef USE_SDL
        SDL_GL_SwapWindow(win);
#else
        glfwSwapBuffers(win);
#endif
        if (frame == 59 || frame == 119)
        {
            unsigned char bg[4] = {0}, fg[4] = {0};
            p_glReadBuffer(0x0404 /* GL_FRONT */);
            p_glReadPixels(1, 1, 1, 1, 0x1908, 0x1401, bg);
            p_glReadPixels(w / 2, h / 2, 1, 1, 0x1908, 0x1401, fg);
            p_glReadBuffer(0x0405);
            printf(NAME ": frame %d %dx%d background %d,%d,%d triangle %d,%d,%d\n", frame, w, h, bg[0], bg[1], bg[2], fg[0], fg[1], fg[2]);
            if (bg[2] != 255 || bg[1] != 0 || fg[1] != 255 || fg[2] != 0)
                failures++;
        }
    }
    if (p_glGetError() != 0)
        failures++;
#ifdef USE_SDL
    SDL_GL_DeleteContext(ctx);
    SDL_DestroyWindow(win);
    SDL_Quit();
#else
    glfwDestroyWindow(win);
    glfwTerminate();
#endif
    printf(NAME ": %s\n", failures ? "FAIL" : "ok");
    return failures ? 1 : 0;
}
