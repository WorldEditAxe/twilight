/* STK deferred lighting reads the scene depth (DEPTH24_STENCIL8 2D texture, rendered through an FBO) as `uniform sampler2D dtex`
 * with a nearest sampler object. Render depth planes into the texture, then sample it as a color-style sampler2D and print. */
#include <SDL2/SDL.h>
#include <stdio.h>
#include <stdlib.h>
typedef unsigned GLuint; typedef int GLint; typedef unsigned GLenum; typedef int GLsizei; typedef float GLfloat; typedef char GLchar;
#define F(ret, name, args) typedef ret (*name##_t) args; static name##_t name;
F(void, glGenTextures, (GLsizei, GLuint *)) F(void, glBindTexture, (GLenum, GLuint)) F(void, glTexStorage2D, (GLenum, GLsizei, GLenum, GLsizei, GLsizei))
F(void, glGenFramebuffers, (GLsizei, GLuint *)) F(void, glBindFramebuffer, (GLenum, GLuint)) F(void, glFramebufferTexture2D, (GLenum, GLenum, GLenum, GLuint, GLint))
F(GLenum, glCheckFramebufferStatus, (GLenum)) F(void, glClearDepth, (double)) F(void, glClear, (GLuint)) F(void, glViewport, (GLint, GLint, GLsizei, GLsizei))
F(void, glEnable, (GLenum)) F(void, glDisable, (GLenum)) F(void, glDepthFunc, (GLenum)) F(void, glDepthMask, (unsigned char))
F(GLuint, glCreateShader, (GLenum)) F(void, glShaderSource, (GLuint, GLsizei, const GLchar *const *, const GLint *)) F(void, glCompileShader, (GLuint))
F(GLuint, glCreateProgram, (void)) F(void, glAttachShader, (GLuint, GLuint)) F(void, glLinkProgram, (GLuint)) F(void, glUseProgram, (GLuint))
F(void, glGetShaderiv, (GLuint, GLenum, GLint *)) F(void, glGetShaderInfoLog, (GLuint, GLsizei, GLsizei *, GLchar *)) F(void, glGetProgramiv, (GLuint, GLenum, GLint *))
F(GLint, glGetUniformLocation, (GLuint, const GLchar *)) F(void, glUniform1i, (GLint, GLint)) F(void, glUniform1f, (GLint, GLfloat))
F(void, glGenVertexArrays, (GLsizei, GLuint *)) F(void, glBindVertexArray, (GLuint)) F(void, glDrawArrays, (GLenum, GLint, GLsizei))
F(void, glGenSamplers, (GLsizei, GLuint *)) F(void, glSamplerParameteri, (GLuint, GLenum, GLint)) F(void, glBindSampler, (GLuint, GLuint))
F(void, glActiveTexture, (GLenum)) F(void, glReadPixels, (GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void *)) F(GLenum, glGetError, (void))
F(void, glBlendFunc, (GLenum, GLenum)) F(void, glClearColor, (float, float, float, float)) F(void, glColorMask, (unsigned char, unsigned char, unsigned char, unsigned char)) F(void, glDrawBuffers, (GLsizei, const GLenum *))
#define L(n) n = (n##_t)SDL_GL_GetProcAddress(#n)
int dummy_unused;
static GLuint prog(const char *vs, const char *fs) {
  GLuint v = glCreateShader(0x8B31), f = glCreateShader(0x8B30), p = glCreateProgram(); const char *s[1]; GLint ok; char log[2048];
  s[0] = vs; glShaderSource(v, 1, s, 0); glCompileShader(v); s[0] = fs; glShaderSource(f, 1, s, 0); glCompileShader(f);
  glGetShaderiv(f, 0x8B81, &ok); if (!ok) { glGetShaderInfoLog(f, 2048, 0, log); printf("fs: %s\n", log); }
  glAttachShader(p, v); glAttachShader(p, f); glLinkProgram(p); return p;
}
static const char *VS = "#version 330 core\nuniform float z;\nout vec2 uv;\nvoid main(){ vec2 p = vec2((gl_VertexID<<1)&2, gl_VertexID&2); uv = p; gl_Position = vec4(p*2.0-1.0, z*2.0-1.0, 1.0); }\n";
static const char *FS_COL = "#version 330 core\nout vec4 c;\nvoid main(){ c = vec4(0.25, 0.5, 0.75, 1.0); }\n";
static const char *FS_RD = "#version 330 core\nuniform sampler2D dtex;\nuniform sampler2D ctex;\nin vec2 uv;\nout vec4 c;\nvoid main(){ vec2 q = vec2(uv.x * 0.5, uv.y * 0.5); float z = texture(dtex, q).x; c = vec4(z, texture(ctex, q).r, 0.0, 1.0); }\n";
int main(void) {
  SDL_Init(SDL_INIT_VIDEO);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3); SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
  SDL_Window *w = SDL_CreateWindow("x", 0, 0, 64, 64, SDL_WINDOW_OPENGL); SDL_GLContext c = SDL_GL_CreateContext(w);
  if (!c) { printf("no context: %s\n", SDL_GetError()); return 1; }
  L(glGenTextures); L(glBindTexture); L(glTexStorage2D); L(glGenFramebuffers); L(glBindFramebuffer); L(glFramebufferTexture2D); L(glCheckFramebufferStatus); L(glClearDepth); L(glClear); L(glViewport);
  L(glEnable); L(glDisable); L(glDepthFunc); L(glDepthMask); L(glCreateShader); L(glShaderSource); L(glCompileShader); L(glCreateProgram); L(glAttachShader); L(glLinkProgram); L(glUseProgram);
  L(glGetShaderiv); L(glGetShaderInfoLog); L(glGetProgramiv); L(glGetUniformLocation); L(glUniform1i); L(glUniform1f); L(glGenVertexArrays); L(glBindVertexArray); L(glDrawArrays);
  L(glGenSamplers); L(glSamplerParameteri); L(glBindSampler); L(glActiveTexture); L(glReadPixels); L(glGetError); L(glClearColor); L(glBlendFunc); L(glColorMask); L(glDrawBuffers);
  const int N = 64;
  GLuint vao; glGenVertexArrays(1, &vao); glBindVertexArray(vao);
  GLuint dt, ct; glGenTextures(1, &dt); glBindTexture(0x0DE1, dt); glTexStorage2D(0x0DE1, 1, 0x88F0, N, N);          /* DEPTH24_STENCIL8 */
  glGenTextures(1, &ct); glBindTexture(0x0DE1, ct); glTexStorage2D(0x0DE1, 1, 0x8058, N, N);                           /* RGBA8 */
  GLuint fb; glGenFramebuffers(1, &fb); glBindFramebuffer(0x8D40, fb);
  glFramebufferTexture2D(0x8D40, 0x8CE0, 0x0DE1, ct, 0); glFramebufferTexture2D(0x8D40, 0x821A, 0x0DE1, dt, 0);
  GLenum st = glCheckFramebufferStatus(0x8D40); if (st != 0x8CD5) printf("fbo status 0x%x\n", st);
  GLuint pc = prog(VS, FS_COL);
  glViewport(0, 0, N, N); glEnable(0xB71); glDepthFunc(0x0203); glDepthMask(1); glClearColor(0, 0, 0, 1); glClearDepth(1.0); glClear(0x4100 | 0x400);
  glUseProgram(pc); glUniform1f(glGetUniformLocation(pc, "z"), 0.3f); glDrawArrays(0x0004, 0, 3);                       /* depth 0.3 everywhere the triangle covers */
  glUniform1f(glGetUniformLocation(pc, "z"), 0.7f); glDrawArrays(0x0004, 0, 3);                                          /* behind: rejected */
  GLuint t1, t2; glGenTextures(1, &t1); glBindTexture(0x0DE1, t1); glTexStorage2D(0x0DE1, 1, 0x881A /*RGBA16F*/, N, N);
  glGenTextures(1, &t2); glBindTexture(0x0DE1, t2); glTexStorage2D(0x0DE1, 1, 0x881A, N, N);
  GLuint fb2; glGenFramebuffers(1, &fb2); glBindFramebuffer(0x8D40, fb2);
  glFramebufferTexture2D(0x8D40, 0x8CE0, 0x0DE1, t1, 0); glFramebufferTexture2D(0x8D40, 0x8CE1, 0x0DE1, t2, 0); glFramebufferTexture2D(0x8D40, 0x821A, 0x0DE1, dt, 0);   /* the depth texture is also attached */
  { GLenum bufs[2] = { 0x8CE0, 0x8CE1 }; glDrawBuffers(2, bufs); }
  st = glCheckFramebufferStatus(0x8D40); if (st != 0x8CD5) printf("fbo2 status 0x%x\n", st);
  glViewport(0, 0, N, N); glDisable(0xB71); glDepthMask(0); glClearColor(0, 0, 0, 0); glClear(0x4000);
  glEnable(0x0BE2); glBlendFunc(1, 1);
  GLuint rd = prog(VS, FS_RD), smp; glGenSamplers(1, &smp);
  glSamplerParameteri(smp, 0x2800, 0x2600); glSamplerParameteri(smp, 0x2801, 0x2600); glSamplerParameteri(smp, 0x2802, 0x812F); glSamplerParameteri(smp, 0x2803, 0x812F);
  glUseProgram(rd); glUniform1f(glGetUniformLocation(rd, "z"), 0.5f);
  glActiveTexture(0x84C0 + 1); glBindTexture(0x0DE1, dt); glBindSampler(1, smp); glUniform1i(glGetUniformLocation(rd, "dtex"), 1);
  glActiveTexture(0x84C0 + 0); glBindTexture(0x0DE1, ct); glBindSampler(0, smp); glUniform1i(glGetUniformLocation(rd, "ctex"), 0);
  glDrawArrays(0x0004, 0, 3);
  { float f0[4] = {-1,-1,-1,-1}, f1[4] = {-1,-1,-1,-1}; GLenum one = 0x8CE0; (void)one;
    extern int dummy_unused; (void)dummy_unused; }
  { float f0[4] = {-1,-1,-1,-1}, f1[4] = {-1,-1,-1,-1}; static void (*rb)(GLenum); rb = (void (*)(GLenum))SDL_GL_GetProcAddress("glReadBuffer");
    rb(0x8CE0); glReadPixels(32, 32, 1, 1, 0x1908, 0x1406, f0); rb(0x8CE1); glReadPixels(32, 32, 1, 1, 0x1908, 0x1406, f1);
    printf("depth-attached sampling: target0 = (z %.4f, color r %.4f), target1 = (2z %.4f); expected z 0.3, color 0.25, 2z 0.6; glGetError 0x%x\n", f0[0], f0[1], f1[0], glGetError()); }
  return 0;
}
