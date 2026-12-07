/* Repro of SuperTuxKart's cascaded shadow map path: DEPTH24_STENCIL8 2D array, one FBO per layer (glFramebufferTextureLayer),
 * depth rendered per layer, then sampled with sampler2DArrayShadow + a sampler object (COMPARE_REF_TO_TEXTURE, LEQUAL). */
#include <SDL2/SDL.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
typedef unsigned GLuint; typedef int GLint; typedef unsigned GLenum; typedef int GLsizei; typedef float GLfloat; typedef char GLchar;
#define F(ret, name, args) typedef ret (*name##_t) args; static name##_t name;
F(void, glGenTextures, (GLsizei, GLuint *)) F(void, glBindTexture, (GLenum, GLuint)) F(void, glTexStorage3D, (GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLsizei))
F(void, glTexImage3D, (GLenum, GLint, GLint, GLsizei, GLsizei, GLsizei, GLint, GLenum, GLenum, const void *))
F(void, glTexParameteri, (GLenum, GLenum, GLint)) F(void, glGenFramebuffers, (GLsizei, GLuint *)) F(void, glBindFramebuffer, (GLenum, GLuint))
F(void, glFramebufferTextureLayer, (GLenum, GLenum, GLuint, GLint, GLint)) F(GLenum, glCheckFramebufferStatus, (GLenum))
F(void, glClearDepth, (double)) F(void, glClear, (GLuint)) F(void, glViewport, (GLint, GLint, GLsizei, GLsizei)) F(void, glEnable, (GLenum)) F(void, glDisable, (GLenum))
F(void, glDepthFunc, (GLenum)) F(void, glDepthMask, (unsigned char)) F(void, glColorMask, (unsigned char, unsigned char, unsigned char, unsigned char))
F(GLuint, glCreateShader, (GLenum)) F(void, glShaderSource, (GLuint, GLsizei, const GLchar *const *, const GLint *)) F(void, glCompileShader, (GLuint))
F(GLuint, glCreateProgram, (void)) F(void, glAttachShader, (GLuint, GLuint)) F(void, glLinkProgram, (GLuint)) F(void, glUseProgram, (GLuint))
F(void, glGetShaderiv, (GLuint, GLenum, GLint *)) F(void, glGetShaderInfoLog, (GLuint, GLsizei, GLsizei *, GLchar *)) F(void, glGetProgramiv, (GLuint, GLenum, GLint *))
F(GLint, glGetUniformLocation, (GLuint, const GLchar *)) F(void, glUniform1i, (GLint, GLint)) F(void, glUniform1f, (GLint, GLfloat))
F(void, glGenVertexArrays, (GLsizei, GLuint *)) F(void, glBindVertexArray, (GLuint)) F(void, glDrawArrays, (GLenum, GLint, GLsizei))
F(void, glGenSamplers, (GLsizei, GLuint *)) F(void, glSamplerParameteri, (GLuint, GLenum, GLint)) F(void, glSamplerParameterf, (GLuint, GLenum, GLfloat)) F(void, glBindSampler, (GLuint, GLuint))
F(void, glActiveTexture, (GLenum)) F(void, glReadPixels, (GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void *)) F(GLenum, glGetError, (void))
F(void, glGetIntegerv, (GLenum, GLint *)) F(void, glClearColor, (float, float, float, float)) F(void, glUniform4f, (GLint, float, float, float, float))
#define L(n) n = (n##_t)SDL_GL_GetProcAddress(#n)
static GLuint prog(const char *vs, const char *fs) {
  GLuint v = glCreateShader(0x8B31), f = glCreateShader(0x8B30), p = glCreateProgram(); const char *s[1]; GLint ok; char log[2048];
  s[0] = vs; glShaderSource(v, 1, s, 0); glCompileShader(v); glGetShaderiv(v, 0x8B81, &ok); if (!ok) { glGetShaderInfoLog(v, 2048, 0, log); printf("vs: %s\n", log); }
  s[0] = fs; glShaderSource(f, 1, s, 0); glCompileShader(f); glGetShaderiv(f, 0x8B81, &ok); if (!ok) { glGetShaderInfoLog(f, 2048, 0, log); printf("fs: %s\n", log); }
  glAttachShader(p, v); glAttachShader(p, f); glLinkProgram(p); glGetProgramiv(p, 0x8B82, &ok); if (!ok) printf("link failed\n");
  return p;
}
static const char *VS_DEPTH = "#version 330 core\nuniform float z;\nvoid main(){ vec2 p = vec2((gl_VertexID<<1)&2, gl_VertexID&2); gl_Position = vec4(p*2.0-1.0, z*2.0-1.0, 1.0); }\n";
static const char *FS_DEPTH = "#version 330 core\nout vec4 c;\nvoid main(){ c = vec4(0); }\n";
static const char *VS_QUAD = "#version 330 core\nout vec2 uv;\nvoid main(){ vec2 p = vec2((gl_VertexID<<1)&2, gl_VertexID&2); uv = p; gl_Position = vec4(p*2.0-1.0, 0.0, 1.0); }\n";
static const char *FS_SAMPLE = "#version 330 core\nuniform sampler2DArrayShadow tex;\nuniform sampler2DArray dtex;\nuniform int layer;\nuniform float ref;\nin vec2 uv;\nout vec4 c;\n"
  "void main(){ float s = texture(tex, vec4(uv, float(layer), ref)); float d = texture(dtex, vec3(uv, float(layer))).r; c = vec4(s, d, 0.0, 1.0); }\n";
static int UA = 3, UB = 5;
int main(int argc, char **argv) {
  if (argc > 3) { UA = atoi(argv[2]); UB = atoi(argv[3]); }
  int stencil = argc > 1 ? atoi(argv[1]) : 1;   /* 1: DEPTH24_STENCIL8 (what STK uses), 0: DEPTH_COMPONENT32F */
  SDL_Init(SDL_INIT_VIDEO);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3); SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
  SDL_Window *w = SDL_CreateWindow("x", 0, 0, 64, 64, SDL_WINDOW_OPENGL); SDL_GLContext c = SDL_GL_CreateContext(w);
  if (!c) { printf("no context: %s\n", SDL_GetError()); return 1; }
  L(glGenTextures); L(glBindTexture); L(glTexStorage3D); L(glTexImage3D); L(glTexParameteri); L(glGenFramebuffers); L(glBindFramebuffer); L(glFramebufferTextureLayer); L(glCheckFramebufferStatus);
  L(glClearDepth); L(glClear); L(glViewport); L(glEnable); L(glDisable); L(glDepthFunc); L(glDepthMask); L(glColorMask); L(glCreateShader); L(glShaderSource); L(glCompileShader);
  L(glCreateProgram); L(glAttachShader); L(glLinkProgram); L(glUseProgram); L(glGetShaderiv); L(glGetShaderInfoLog); L(glGetProgramiv); L(glGetUniformLocation); L(glUniform1i); L(glUniform1f);
  L(glGenVertexArrays); L(glBindVertexArray); L(glDrawArrays); L(glGenSamplers); L(glSamplerParameteri); L(glSamplerParameterf); L(glBindSampler); L(glActiveTexture); L(glReadPixels); L(glGetError);
  L(glClearColor); L(glGetIntegerv); L(glUniform4f);
  const int N = 64, LAYERS = 4;
  GLuint vao; glGenVertexArrays(1, &vao); glBindVertexArray(vao);
  GLuint tex; glGenTextures(1, &tex); glBindTexture(0x8C1A, tex);
  glTexStorage3D(0x8C1A, 1, stencil ? 0x88F0 /*DEPTH24_STENCIL8*/ : 0x8CAC /*DEPTH_COMPONENT32F*/, N, N, LAYERS);
  glTexParameteri(0x8C1A, 0x2801, 0x2601); glTexParameteri(0x8C1A, 0x2800, 0x2601);   /* LINEAR, like STK's texture */
  GLuint fbo[4]; glGenFramebuffers(LAYERS, fbo);
  GLuint dp = prog(VS_DEPTH, FS_DEPTH);
  /* each layer gets a constant depth plane z = 0.2 + 0.2*layer, drawn with the depth test, after a clear to 1.0 */
  for (int l = 0; l < LAYERS; l++) {
    glBindFramebuffer(0x8D40, fbo[l]);
    glFramebufferTextureLayer(0x8D40, stencil ? 0x821A /*DEPTH_STENCIL_ATTACHMENT*/ : 0x8D00, tex, 0, l);
    GLenum st = glCheckFramebufferStatus(0x8D40); if (st != 0x8CD5) printf("layer %d fbo status 0x%x\n", l, st);
    glViewport(0, 0, N, N); glEnable(0xB71); glDepthFunc(0x0203); glDepthMask(1); glColorMask(0, 0, 0, 0);
    glClearDepth(1.0); glClear(0x100 | (stencil ? 0x400 : 0));
    glUseProgram(dp); glUniform1f(glGetUniformLocation(dp, "z"), 0.2f + 0.2f * l); glDrawArrays(0x0004, 0, 3);
  }
  glColorMask(1, 1, 1, 1);
  /* sample into the default framebuffer (a 64x64 window) and read one pixel */
  GLuint sp = prog(VS_QUAD, FS_SAMPLE);
  GLuint smp; glGenSamplers(1, &smp);
  glSamplerParameteri(smp, 0x2800, 0x2601); glSamplerParameteri(smp, 0x2801, 0x2703); glSamplerParameteri(smp, 0x2802, 0x812F); glSamplerParameteri(smp, 0x2803, 0x812F);
  glSamplerParameterf(smp, 0x884C, (float)0x884E); glSamplerParameterf(smp, 0x884D, (float)0x0203);
  glBindFramebuffer(0x8D40, 0); glViewport(0, 0, 64, 64); glDisable(0xB71); glDepthMask(0);
  glUseProgram(sp); glActiveTexture(0x84C0 + UA); glBindTexture(0x8C1A, tex); glBindSampler(UA, smp);
  glUniform1i(glGetUniformLocation(sp, "tex"), UA);
  GLuint smp2; glGenSamplers(1, &smp2); glSamplerParameteri(smp2, 0x2800, 0x2600); glSamplerParameteri(smp2, 0x2801, 0x2600); glSamplerParameteri(smp2, 0x2802, 0x812F); glSamplerParameteri(smp2, 0x2803, 0x812F);
  glActiveTexture(0x84C0 + UB); glBindTexture(0x8C1A, tex); glBindSampler(UB, smp2); glUniform1i(glGetUniformLocation(sp, "dtex"), UB);
  { GLint a, b; glGetIntegerv(0x8872, &a); glGetIntegerv(0x8B4D, &b); printf("MAX_TEXTURE_IMAGE_UNITS %d, MAX_COMBINED_TEXTURE_IMAGE_UNITS %d; shadow sampler on unit %d, depth on unit %d\n", a, b, UA, UB); }
  printf("depth format: %s\n", stencil ? "DEPTH24_STENCIL8" : "DEPTH_COMPONENT32F");
  for (int l = 0; l < LAYERS; l++) {
    float refs[3] = { 0.1f, 0.5f, 0.9f };
    printf("layer %d (stored z = %.1f):", l, 0.2f + 0.2f * l);
    for (int r = 0; r < 3; r++) {
      glClearColor(0.5f, 0, 0.5f, 1); glClear(0x4000);
      glUniform1i(glGetUniformLocation(sp, "layer"), l); glUniform1f(glGetUniformLocation(sp, "ref"), refs[r]);
      glDrawArrays(0x0004, 0, 3);
      unsigned char px[4]; glReadPixels(32, 32, 1, 1, 0x1908, 0x1401, px);
      printf("  ref %.1f -> shadow %3d depth %3d", refs[r], px[0], px[1]);
    }
    printf("\n");
  }
  printf("glGetError 0x%x\n", glGetError());
  return 0;
}
