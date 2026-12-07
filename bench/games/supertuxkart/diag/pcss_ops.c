/* Constructs of STK's sunlightshadowpcss.frag: mat2 inverse(transpose()), global vec2[] array initialiser indexed by a uint loop,
 * interleaved gradient noise, dFdx of a vec3, shadow-sampler loops. Output goes to RGBA32F, read back and printed. */
#include <SDL2/SDL.h>
#include <stdio.h>
#include <stdlib.h>
typedef unsigned GLuint; typedef int GLint; typedef unsigned GLenum; typedef int GLsizei; typedef float GLfloat; typedef char GLchar;
#define F(ret, name, args) typedef ret (*name##_t) args; static name##_t name;
F(void, glGenTextures, (GLsizei, GLuint *)) F(void, glBindTexture, (GLenum, GLuint)) F(void, glTexStorage2D, (GLenum, GLsizei, GLenum, GLsizei, GLsizei))
F(void, glGenFramebuffers, (GLsizei, GLuint *)) F(void, glBindFramebuffer, (GLenum, GLuint)) F(void, glFramebufferTexture2D, (GLenum, GLenum, GLenum, GLuint, GLint))
F(void, glViewport, (GLint, GLint, GLsizei, GLsizei)) F(GLuint, glCreateShader, (GLenum)) F(void, glShaderSource, (GLuint, GLsizei, const GLchar *const *, const GLint *))
F(void, glCompileShader, (GLuint)) F(GLuint, glCreateProgram, (void)) F(void, glAttachShader, (GLuint, GLuint)) F(void, glLinkProgram, (GLuint)) F(void, glUseProgram, (GLuint))
F(void, glGetShaderiv, (GLuint, GLenum, GLint *)) F(void, glGetShaderInfoLog, (GLuint, GLsizei, GLsizei *, GLchar *)) F(void, glGetProgramiv, (GLuint, GLenum, GLint *))
F(void, glGenVertexArrays, (GLsizei, GLuint *)) F(void, glBindVertexArray, (GLuint)) F(void, glDrawArrays, (GLenum, GLint, GLsizei)) F(void, glReadPixels, (GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void *))
F(GLenum, glGetError, (void)) F(void, glDrawBuffers, (GLsizei, const GLenum *))
#define L(n) n = (n##_t)SDL_GL_GetProcAddress(#n)
static const char *VS = "#version 330 core\nvoid main(){ vec2 p = vec2((gl_VertexID<<1)&2, gl_VertexID&2); gl_Position = vec4(p*2.0-1.0, 0.0, 1.0); }\n";
static const char *FS =
"#version 330 core\n"
"out vec4 o0;\n"
"vec2 disk[4] = vec2[](vec2(0.1, 0.2), vec2(-0.3, 0.4), vec2(0.5, -0.6), vec2(-0.7, -0.8));\n"
"const float coeff[4] = float[](1.0, 2.0, 3.0, 4.0);\n"
"float ign(vec2 w){ vec3 m = vec3(0.06711056, 0.00583715, 52.9829189); return fract(m.z * fract(dot(w, m.xy))); }\n"
"vec2 recv(vec3 p){ vec3 dx = dFdx(p), dy = dFdy(p); return inverse(transpose(mat2(dx.xy, dy.xy))) * vec2(dx.z, dy.z); }\n"
"float loopsum(float s){ float acc = 0.0; for (uint i = 0u; i < 4u; i++) { vec2 d = disk[i] * s; acc += d.x * coeff[i] + d.y; } return acc; }\n"
"void main(){\n"
"  vec2 fc = gl_FragCoord.xy;\n"
"  vec3 p = vec3(fc.x * 0.01, fc.y * 0.02, fc.x * 0.3 + fc.y * 0.7);\n"
"  vec2 r = recv(p);\n"
"  float a = ign(fc) * 2.0 * 3.14159; vec2 b = vec2(cos(a), sin(a)); mat2 R = mat2(b.x, b.y, -b.y, b.x);\n"
"  vec2 rd = R * (disk[2] * vec2(0.5, 2.0));\n"
"  int k = int(fc.x) & 3;\n"
"  o0 = vec4(r.x + r.y * 1000.0, loopsum(1.5) + rd.x * 10.0 + rd.y * 100.0, ign(fc), disk[k].x + coeff[k]);\n"
"}\n";
int main(void) {
  SDL_Init(SDL_INIT_VIDEO);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3); SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
  SDL_Window *w = SDL_CreateWindow("x", 0, 0, 64, 64, SDL_WINDOW_OPENGL); SDL_GLContext c = SDL_GL_CreateContext(w);
  if (!c) { printf("no context: %s\n", SDL_GetError()); return 1; }
  L(glGenTextures); L(glBindTexture); L(glTexStorage2D); L(glGenFramebuffers); L(glBindFramebuffer); L(glFramebufferTexture2D); L(glViewport); L(glCreateShader); L(glShaderSource); L(glCompileShader);
  L(glCreateProgram); L(glAttachShader); L(glLinkProgram); L(glUseProgram); L(glGetShaderiv); L(glGetShaderInfoLog); L(glGetProgramiv); L(glGenVertexArrays); L(glBindVertexArray); L(glDrawArrays); L(glReadPixels); L(glGetError);
  GLuint vao; glGenVertexArrays(1, &vao); glBindVertexArray(vao);
  GLuint t; glGenTextures(1, &t); glBindTexture(0x0DE1, t); glTexStorage2D(0x0DE1, 1, 0x8814 /*RGBA32F*/, 8, 8);
  GLuint fb; glGenFramebuffers(1, &fb); glBindFramebuffer(0x8D40, fb); glFramebufferTexture2D(0x8D40, 0x8CE0, 0x0DE1, t, 0);
  GLuint v = glCreateShader(0x8B31), f = glCreateShader(0x8B30), p = glCreateProgram(); const char *s[1]; GLint ok; char log[4096];
  s[0] = VS; glShaderSource(v, 1, s, 0); glCompileShader(v); s[0] = FS; glShaderSource(f, 1, s, 0); glCompileShader(f);
  glGetShaderiv(f, 0x8B81, &ok); if (!ok) { glGetShaderInfoLog(f, 4096, 0, log); printf("fs: %s\n", log); return 1; }
  glAttachShader(p, v); glAttachShader(p, f); glLinkProgram(p); glGetProgramiv(p, 0x8B82, &ok); if (!ok) { printf("link failed\n"); return 1; }
  glUseProgram(p); glViewport(0, 0, 8, 8); glDrawArrays(0x0004, 0, 3);
  float px[8 * 8 * 4]; glReadPixels(0, 0, 8, 8, 0x1908, 0x1406, px);
  int pts[4][2] = { {0, 0}, {3, 3}, {4, 5}, {7, 2} };
  for (int i = 0; i < 4; i++) { float *q = px + (pts[i][1] * 8 + pts[i][0]) * 4; printf("(%d,%d): % .5f % .5f % .5f % .5f\n", pts[i][0], pts[i][1], q[0], q[1], q[2], q[3]); }
  printf("glGetError 0x%x\n", glGetError());
  return 0;
}
