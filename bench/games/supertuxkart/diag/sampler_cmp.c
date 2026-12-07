#include <SDL2/SDL.h>
#include <stdio.h>
#include <string.h>
typedef void (*fn_gen)(int, unsigned *);
typedef void (*fn_spf)(unsigned, unsigned, float);
typedef void (*fn_spi)(unsigned, unsigned, int);
typedef void (*fn_gsp)(unsigned, unsigned, int *);
typedef const unsigned char *(*gs_t)(unsigned);
#define P(n) SDL_GL_GetProcAddress(n)
int main(void) {
  SDL_Init(SDL_INIT_VIDEO);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3); SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
  SDL_Window *w = SDL_CreateWindow("x", 0, 0, 64, 64, SDL_WINDOW_OPENGL);
  SDL_GLContext c = SDL_GL_CreateContext(w);
  if (!c) { printf("no context: %s\n", SDL_GetError()); return 1; }
  printf("RENDERER %s\n", ((gs_t)P("glGetString"))(0x1F01));
  fn_gen gen = P("glGenSamplers"); fn_spf spf = P("glSamplerParameterf"); fn_spi spi = P("glSamplerParameteri"); fn_gsp gsp = P("glGetSamplerParameteriv");
  const unsigned MODE = 0x884C, FUNC = 0x884D, REF = 0x884E, LEQUAL = 0x0203;
  unsigned s[2]; gen(2, s);
  int v;
  spf(s[0], MODE, (float)REF); spf(s[0], FUNC, (float)LEQUAL);
  gsp(s[0], MODE, &v); printf("float variant: compare_mode = 0x%x (want 0x884e)\n", v);
  gsp(s[0], FUNC, &v); printf("float variant: compare_func = 0x%x (want 0x203)\n", v);
  spi(s[1], MODE, REF); spi(s[1], FUNC, LEQUAL);
  gsp(s[1], MODE, &v); printf("int variant:   compare_mode = 0x%x (want 0x884e)\n", v);
  gsp(s[1], FUNC, &v); printf("int variant:   compare_func = 0x%x (want 0x203)\n", v);
  spf(s[0], 0x2801, (float)0x2703); gsp(s[0], 0x2801, &v); printf("float variant: min_filter = 0x%x (want 0x2703)\n", v);
  spf(s[0], 0x2802, (float)0x812F); gsp(s[0], 0x2802, &v); printf("float variant: wrap_s = 0x%x (want 0x812f)\n", v);
  return 0;
}
