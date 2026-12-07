/* A small SDL2 OpenGL program for testing the probe and the video path: a spinning shaded triangle fan per frame, N frames.
 * usage: sdlgl [frames] ; SDL_VIDEODRIVER=offscreen|x11 */
#include <SDL.h>
typedef float GLfloat; typedef unsigned int GLuint, GLenum, GLbitfield; typedef int GLint, GLsizei; typedef unsigned char GLubyte;
#define APIENTRY
#define GL_COLOR_BUFFER_BIT 0x4000
#define GL_VERTEX_SHADER 0x8B31
#define GL_FRAGMENT_SHADER 0x8B30
#define GL_TRIANGLES 4
#define GL_RENDERER 0x1F01
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define GLF(ret, name, args) typedef ret (APIENTRY *PFN_##name) args; static PFN_##name name;
GLF(void, glClearColor, (GLfloat, GLfloat, GLfloat, GLfloat))
GLF(void, glClear, (GLbitfield))
GLF(void, glViewport, (GLint, GLint, GLsizei, GLsizei))
GLF(const GLubyte *, glGetString, (GLenum))
GLF(GLuint, glCreateShader, (GLenum))
GLF(void, glShaderSource, (GLuint, GLsizei, const char *const *, const GLint *))
GLF(void, glCompileShader, (GLuint))
GLF(GLuint, glCreateProgram, (void))
GLF(void, glAttachShader, (GLuint, GLuint))
GLF(void, glLinkProgram, (GLuint))
GLF(void, glUseProgram, (GLuint))
GLF(GLint, glGetUniformLocation, (GLuint, const char *))
GLF(void, glUniform1f, (GLint, GLfloat))
GLF(void, glDrawArrays, (GLenum, GLint, GLsizei))
GLF(void, glGenVertexArrays, (GLsizei, GLuint *))
GLF(void, glBindVertexArray, (GLuint))
#define LOAD(n) n = (PFN_##n)SDL_GL_GetProcAddress(#n)

static const char *vs = "#version 330 core\nuniform float t;\nout vec3 c;\nvoid main(){int i=gl_VertexID/3;int k=gl_VertexID%3;float a=t+float(i)*0.02;"
  "vec2 p=vec2(cos(a+float(k)*2.094),sin(a+float(k)*2.094))*(0.2+0.8*float(i)/2000.0);gl_Position=vec4(p,0.0,1.0);"
  "c=vec3(float(k==0),float(k==1),float(k==2))*0.5+0.5*vec3(sin(a),cos(a),0.5);}\n";
static const char *fs = "#version 330 core\nin vec3 c;out vec4 o;void main(){o=vec4(c,1.0);}\n";

int main(int argc, char **argv)
{
    int frames = argc > 1 ? atoi(argv[1]) : 600;
    if (SDL_Init(SDL_INIT_VIDEO) != 0) { fprintf(stderr, "SDL_Init: %s\n", SDL_GetError()); return 1; }
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_Window *w = SDL_CreateWindow("sdlgl", 0, 0, 1280, 720, SDL_WINDOW_OPENGL);
    if (!w) { fprintf(stderr, "window: %s\n", SDL_GetError()); return 1; }
    SDL_GLContext c = SDL_GL_CreateContext(w);
    if (!c) { fprintf(stderr, "context: %s\n", SDL_GetError()); return 1; }
    SDL_GL_SetSwapInterval(0);
    LOAD(glClearColor); LOAD(glClear); LOAD(glViewport); LOAD(glGetString); LOAD(glCreateShader); LOAD(glShaderSource);
    LOAD(glCompileShader); LOAD(glCreateProgram); LOAD(glAttachShader); LOAD(glLinkProgram); LOAD(glUseProgram);
    LOAD(glGetUniformLocation); LOAD(glUniform1f); LOAD(glDrawArrays); LOAD(glGenVertexArrays); LOAD(glBindVertexArray);
    fprintf(stderr, "video driver %s, GL_RENDERER %s\n", SDL_GetCurrentVideoDriver(), (const char *)glGetString(GL_RENDERER));
    GLuint v = glCreateShader(GL_VERTEX_SHADER), f = glCreateShader(GL_FRAGMENT_SHADER), p = glCreateProgram(), vao;
    glShaderSource(v, 1, &vs, NULL); glCompileShader(v); glShaderSource(f, 1, &fs, NULL); glCompileShader(f);
    glAttachShader(p, v); glAttachShader(p, f); glLinkProgram(p); glUseProgram(p);
    glGenVertexArrays(1, &vao); glBindVertexArray(vao);
    GLint t = glGetUniformLocation(p, "t");
    glViewport(0, 0, 1280, 720);
    for (int i = 0; i < frames; i++) {
        glClearColor(0.1f, 0.1f, 0.2f, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glUniform1f(t, i * 0.02f);
        glDrawArrays(GL_TRIANGLES, 0, 6000);
        SDL_GL_SwapWindow(w);
    }
    return 0;
}
