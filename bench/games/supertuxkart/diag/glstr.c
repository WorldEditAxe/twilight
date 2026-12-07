/* diagnostic: make GL_VERSION look like "4.6.0 Core Profile Mesa 26.0.8 (Twilight 0.1.0)" for STK's graphical_restrictions parser */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
typedef const unsigned char *(*getstr_t)(unsigned);
static getstr_t real_gs;
static const unsigned char *my_gs(unsigned name)
{
    const unsigned char *s = real_gs(name);
    static char buf[256];
    if (name == 0x1F02 && s && !strstr((const char *)s, "Mesa")) {
        snprintf(buf, sizeof buf, "4.6.0 Core Profile Mesa 26.0.8 (%s)", (const char *)s);
        return (const unsigned char *)buf;
    }
    return s;
}
void *SDL_GL_GetProcAddress(const char *n)
{
    static void *(*r)(const char *);
    if (!r) r = (void *(*)(const char *))dlsym(RTLD_NEXT, "SDL_GL_GetProcAddress");
    void *p = r(n);
    if (n && !strcmp(n, "glGetString") && p) { real_gs = (getstr_t)p; return (void *)my_gs; }
    return p;
}
