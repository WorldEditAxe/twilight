// The EGL / GL context, the object helpers of Ctx, and the CPU side helpers shared by the benchmarks (formatting, half floats,
// the scene painter). The context setup is that of examples/drawcalls (surfaceless or a pbuffer, OpenGL 4.6 core).
#include <stdarg.h>

#include "bench.h"

GLFuncs gl;

std::vector<BenchInfo>& registry() {
  static std::vector<BenchInfo> r;
  return r;
}

std::string fmt(const char* f, ...) {
  va_list ap;
  va_start(ap, f);
  va_list ap2;
  va_copy(ap2, ap);
  int n = vsnprintf(nullptr, 0, f, ap);
  va_end(ap);
  std::string s((size_t)std::max(n, 0), '\0');
  vsnprintf(&s[0], s.size() + 1, f, ap2);
  va_end(ap2);
  return s;
}

void trace(const char* what) {
  static const bool on = getenv("GLBENCH_TRACE") != nullptr;
  static const auto t0 = Clock::now();
  if (on) fprintf(stderr, "[%8.1f ms] %s\n", ms_since(t0), what);
}

void need_check(const char* names, std::initializer_list<bool> ok) {
  std::string missing;
  std::string all(names);
  size_t pos = 0;
  for (bool b : ok) {
    size_t comma = all.find(',', pos);
    std::string n = all.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
    while (!n.empty() && n[0] == ' ') n.erase(0, 1);
    if (!b) missing += (missing.empty() ? "" : ", ") + (n.compare(0, 3, "gl.") == 0 ? "gl" + n.substr(3) : n);
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  if (!missing.empty()) throw Unsupported("missing GL entry point(s): " + missing);
}

// ---------------------------------------------------------------------------------------------------------------
// half precision
u16 f32_to_f16(float f) {
  u32 x;
  memcpy(&x, &f, 4);
  u32 sign = (x >> 16) & 0x8000;
  i32 exp = (i32)((x >> 23) & 0xFF) - 127 + 15;
  u32 man = x & 0x7FFFFF;
  if (((x >> 23) & 0xFF) == 0xFF) return (u16)(sign | 0x7C00 | (man ? 0x200 : 0));
  if (exp >= 31) return (u16)(sign | 0x7C00);
  if (exp <= 0) {
    if (exp < -10) return (u16)sign;
    man |= 0x800000;
    u32 shift = (u32)(14 - exp);
    u32 half = man >> shift;
    if ((man >> (shift - 1)) & 1) half++;
    return (u16)(sign | half);
  }
  u32 half = sign | ((u32)exp << 10) | (man >> 13);
  if (man & 0x1000) half++;   // round to nearest (ties go up: fine for the small integers used here)
  return (u16)half;
}

float f16_to_f32(u16 h) {
  u32 sign = (u32)(h & 0x8000) << 16;
  u32 exp = (h >> 10) & 0x1F;
  u32 man = h & 0x3FF;
  u32 x;
  if (exp == 0) {
    if (man == 0) x = sign;
    else {
      exp = 127 - 15 + 1;
      while (!(man & 0x400)) { man <<= 1; exp--; }
      man &= 0x3FF;
      x = sign | (exp << 23) | (man << 13);
    }
  } else if (exp == 31) x = sign | 0x7F800000 | (man << 13);
  else x = sign | ((exp + 127 - 15) << 23) | (man << 13);
  float f;
  memcpy(&f, &x, 4);
  return f;
}

// ---------------------------------------------------------------------------------------------------------------
// the scene painter
void Canvas::rect(i32 x, i32 y, i32 rw, i32 rh, float z, u32 rgba, bool depth_test) {
  i32 x0 = std::max(0, x), y0 = std::max(0, y), x1 = std::min<i32>((i32)w, x + rw), y1 = std::min<i32>((i32)h, y + rh);
  for (i32 j = y0; j < y1; j++)
    for (i32 i = x0; i < x1; i++) {
      size_t k = (size_t)j * w + i;
      if (depth_test && !(z < depth[k])) continue;
      depth[k] = z;
      color[k] = rgba;
    }
}

void compare_image(const char* what, const u32* got, const u32* want, u32 w, u32 h, int tol) {
  size_t bad = 0, first = (size_t)-1;
  for (size_t k = 0; k < (size_t)w * h; k++) {
    bool ok = true;
    for (int ch = 0; ch < 4; ch++) {
      int a = (got[k] >> (8 * ch)) & 255, b = (want[k] >> (8 * ch)) & 255;
      if (std::abs(a - b) > tol) ok = false;
    }
    if (!ok) {
      if (!bad) first = k;
      bad++;
    }
  }
  if (bad)
    throw Failure(fmt("%s: %zu of %zu pixels differ from the CPU image (first at %zu,%zu: got %08x, want %08x)", what, bad,
                      (size_t)w * h, first % w, first / w, got[first], want[first]));
}

std::vector<Inst> make_insts(u32 n, u32 W, u32 H, u32 wmin, u32 wmax, u64 seed, u32 zden, u32 xmargin) {
  Rng rng(seed);
  std::vector<Inst> v(n);
  if (!zden) zden = n + 1;
  std::vector<u32> perm(n);
  for (u32 i = 0; i < n; i++) perm[i] = i;
  for (u32 i = n; i > 1; i--) std::swap(perm[i - 1], perm[rng.below(i)]);
  for (u32 i = 0; i < n; i++) {
    u32 w = wmin + rng.below(wmax - wmin + 1), h = wmin + rng.below(wmax - wmin + 1);
    Inst& r = v[i];
    r.x = (float)rng.below(W - w - xmargin + 1);
    r.y = (float)rng.below(H - h + 1);
    r.w = (float)w;
    r.h = (float)h;
    r.z = (float)(perm[i] + 1) / (float)zden;
    r.color = rgba8(rng.next() & 255, rng.next() & 255, rng.next() & 255, 255);
    r.aux = rng.next();
    r.pad = 0;
  }
  return v;
}

const char* const GLSL_SCENE_UNPACK =
    "vec4 unpack_color(uint v) { return vec4(float(v & 255u), float((v >> 8) & 255u), float((v >> 16) & 255u), float(v >> 24)) / 255.0; }\n";

// ---------------------------------------------------------------------------------------------------------------
// EGL and the context
static EGLDisplay get_display() {
  const char* ext = eglQueryString(EGL_NO_DISPLAY, EGL_EXTENSIONS);
  if (ext && strstr(ext, "EGL_MESA_platform_surfaceless")) {
    auto get = (PFNEGLGETPLATFORMDISPLAYEXTPROC)eglGetProcAddress("eglGetPlatformDisplayEXT");
    if (get) {
      EGLDisplay d = get(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr);
      if (d != EGL_NO_DISPLAY) return d;
    }
  }
  return eglGetDisplay(EGL_DEFAULT_DISPLAY);
}

void Ctx::init() {
  EGLint emajor, eminor, n = 0;
  EGLConfig cfg;
  const EGLint cfg_attribs[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE};
  const EGLint ctx_attribs[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 6, EGL_CONTEXT_OPENGL_PROFILE_MASK,
                                EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE};
  dpy = get_display();
  if (dpy == EGL_NO_DISPLAY || !eglInitialize(dpy, &emajor, &eminor)) throw Failure(fmt("eglInitialize failed (0x%x)", eglGetError()));
  if (!eglBindAPI(EGL_OPENGL_API)) throw Failure("no OpenGL API in EGL");
  if (!eglChooseConfig(dpy, cfg_attribs, &cfg, 1, &n) || n < 1) throw Failure(fmt("no EGL config for an OpenGL pbuffer (0x%x)", eglGetError()));
  ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx_attribs);
  if (ctx == EGL_NO_CONTEXT) throw Failure(fmt("no OpenGL 4.6 core context (EGL error 0x%x)", eglGetError()));
  const char* dext = eglQueryString(dpy, EGL_EXTENSIONS);
  if (!(dext && strstr(dext, "EGL_KHR_surfaceless_context"))) {
    const EGLint pb[] = {EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE};
    surf = eglCreatePbufferSurface(dpy, cfg, pb);
    if (surf == EGL_NO_SURFACE) throw Failure(fmt("no pbuffer (0x%x)", eglGetError()));
  }
  if (!eglMakeCurrent(dpy, surf, surf, ctx)) throw Failure(fmt("eglMakeCurrent failed (0x%x)", eglGetError()));

#define X(type, name) gl.name = (type)eglGetProcAddress("gl" #name);
#include "gl_funcs.inc"
#undef X
  if (!gl.GetString || !gl.GetIntegerv || !gl.GetError || !gl.Finish || !gl.GetStringi) throw Failure("the core GL entry points are missing");
  auto str = [](GLenum e) {
    const char* s = (const char*)gl.GetString(e);
    return std::string(s ? s : "");
  };
  vendor = str(GL_VENDOR);
  renderer = str(GL_RENDERER);
  version = str(GL_VERSION);
  glsl_version = str(GL_SHADING_LANGUAGE_VERSION);
  device_name = renderer;
  twilight = renderer.find("Twilight") != std::string::npos;
  gl.GetIntegerv(GL_MAJOR_VERSION, &major);
  gl.GetIntegerv(GL_MINOR_VERSION, &minor);
  if (major < 4 || (major == 4 && minor < 6)) throw Failure(fmt("the context is OpenGL %d.%d, 4.6 is required", major, minor));
  GLint ne = 0;
  gl.GetIntegerv(GL_NUM_EXTENSIONS, &ne);
  for (GLint i = 0; i < ne; i++) {
    const char* e = (const char*)gl.GetStringi(GL_EXTENSIONS, (GLuint)i);
    if (e) exts.insert(e);
  }
  gl.GetIntegerv(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &max_ssbo_size);
  gl.GetIntegerv(GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS, &max_wg_invocations);
  gl.GetIntegerv(GL_MAX_COMPUTE_SHARED_MEMORY_SIZE, &max_shared);
  gl.GetIntegerv(GL_MAX_SAMPLES, &max_samples);
  gl.GetIntegerv(GL_MAX_COLOR_ATTACHMENTS, &max_color_attach);
  gl.GetIntegerv(GL_MAX_ARRAY_TEXTURE_LAYERS, &max_array_layers);
  for (int i = 0; i < 3; i++) {
    gl.GetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_SIZE, (GLuint)i, &max_wg_size[i]);
    gl.GetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_COUNT, (GLuint)i, &max_wg_count[i]);
  }
  if (has_ext("GL_KHR_shader_subgroup")) gl.GetIntegerv(0x9532 /* GL_SUBGROUP_SIZE_KHR */, &subgroup_size);
  while (gl.GetError() != GL_NO_ERROR) {}

  // the GPU timer: tried once, so an implementation whose GL_TIME_ELAPSED errors still runs the benchmarks (without GPU times)
  if (gl.GenQueries && gl.BeginQuery && gl.EndQuery && gl.GetQueryObjectui64v) {
    GLuint q = 0;
    gl.GenQueries(1, &q);
    gl.BeginQuery(GL_TIME_ELAPSED, q);
    gl.EndQuery(GL_TIME_ELAPSED);
    GLuint64 ns = 0;
    gl.GetQueryObjectui64v(q, GL_QUERY_RESULT, &ns);
    if (gl.GetError() == GL_NO_ERROR) timer_query = q;
    else gl.DeleteQueries(1, &q);
    while (gl.GetError() != GL_NO_ERROR) {}
  }
}

void Ctx::shutdown() {
  try {
    release();
  } catch (...) {
  }
  if (timer_query) gl.DeleteQueries(1, &timer_query);
  timer_query = 0;
  eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
  if (surf != EGL_NO_SURFACE) eglDestroySurface(dpy, surf);
  if (ctx != EGL_NO_CONTEXT) eglDestroyContext(dpy, ctx);
  if (dpy != EGL_NO_DISPLAY) eglTerminate(dpy);
}

void Ctx::release() {
  for (size_t i = cleanup.size(); i-- > 0;) cleanup[i]();
  cleanup.clear();
  while (gl.GetError() != GL_NO_ERROR) {}
}

void Ctx::require_ext(const char* n) const {
  if (!has_ext(n)) throw Unsupported(fmt("%s is not offered", n));
}

bool Ctx::has_any(std::initializer_list<const char*> l) const {
  for (const char* n : l)
    if (has_ext(n)) return true;
  return false;
}

void Ctx::check(const char* what) {
  GLenum first = GL_NO_ERROR;
  for (int i = 0; i < 64; i++) {
    GLenum e = gl.GetError();
    if (e == GL_NO_ERROR) break;
    if (first == GL_NO_ERROR) first = e;
  }
  if (first != GL_NO_ERROR) throw Failure(fmt("GL error 0x%04x after %s", first, what));
}

// ---------------------------------------------------------------------------------------------------------------
// buffers
Buf Ctx::buffer(u64 size, const void* data, GLbitfield flags) {
  Buf b;
  b.size = size;
  gl.CreateBuffers(1, &b.id);
  gl.NamedBufferStorage(b.id, (GLsizeiptr)size, data, flags);
  GLuint id = b.id;
  cleanup.push_back([id] { gl.DeleteBuffers(1, &id); });
  check("glNamedBufferStorage");
  return b;
}

void Ctx::upload(const Buf& b, const void* data, u64 size, u64 off) {
  gl.NamedBufferSubData(b.id, (GLintptr)off, (GLsizeiptr)size, data);
}

void Ctx::download(const Buf& b, void* out, u64 size, u64 off) {
  gl.GetNamedBufferSubData(b.id, (GLintptr)off, (GLsizeiptr)size, out);
}

void Ctx::zero(const Buf& b, u64 off, u64 size) {
  gl.ClearNamedBufferSubData(b.id, GL_R32UI, (GLintptr)off, (GLsizeiptr)(size ? size : b.size - off), GL_RED_INTEGER, GL_UNSIGNED_INT, nullptr);
}

// ---------------------------------------------------------------------------------------------------------------
// textures and framebuffers
static void tex_defaults(GLuint id) {
  gl.TextureParameteri(id, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  gl.TextureParameteri(id, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  gl.TextureParameteri(id, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  gl.TextureParameteri(id, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

Tex Ctx::tex2d(GLenum f, int w, int h, int levels) {
  Tex t;
  t.target = GL_TEXTURE_2D;
  t.fmt = f;
  t.w = w;
  t.h = h;
  t.levels = levels;
  gl.CreateTextures(GL_TEXTURE_2D, 1, &t.id);
  gl.TextureStorage2D(t.id, levels, f, w, h);
  if (levels == 1) tex_defaults(t.id);
  GLuint id = t.id;
  cleanup.push_back([id] { gl.DeleteTextures(1, &id); });
  check("glTextureStorage2D");
  return t;
}

Tex Ctx::tex2d_ms(GLenum f, int w, int h, int samples) {
  Tex t;
  t.target = GL_TEXTURE_2D_MULTISAMPLE;
  t.fmt = f;
  t.w = w;
  t.h = h;
  t.samples = samples;
  gl.CreateTextures(GL_TEXTURE_2D_MULTISAMPLE, 1, &t.id);
  gl.TextureStorage2DMultisample(t.id, samples, f, w, h, GL_TRUE);
  GLuint id = t.id;
  cleanup.push_back([id] { gl.DeleteTextures(1, &id); });
  check("glTextureStorage2DMultisample");
  return t;
}

Tex Ctx::tex_array(GLenum f, int w, int h, int layers) {
  Tex t;
  t.target = GL_TEXTURE_2D_ARRAY;
  t.fmt = f;
  t.w = w;
  t.h = h;
  t.d = layers;
  gl.CreateTextures(GL_TEXTURE_2D_ARRAY, 1, &t.id);
  gl.TextureStorage3D(t.id, 1, f, w, h, layers);
  tex_defaults(t.id);
  GLuint id = t.id;
  cleanup.push_back([id] { gl.DeleteTextures(1, &id); });
  check("glTextureStorage3D");
  return t;
}

void Ctx::destroy(Tex& t) {
  (void)t;   // released with everything else by `release`
}

void Ctx::upload(const Tex& t, GLenum format, GLenum type, const void* data, int layer) {
  if (t.target == GL_TEXTURE_2D_ARRAY) gl.TextureSubImage3D(t.id, 0, 0, 0, layer, t.w, t.h, 1, format, type, data);
  else gl.TextureSubImage2D(t.id, 0, 0, 0, t.w, t.h, format, type, data);
}

void Ctx::download(const Tex& t, GLenum format, GLenum type, void* out, size_t bytes, int layer) {
  gl.GetTextureSubImage(t.id, 0, 0, 0, layer, t.w, t.h, 1, format, type, (GLsizei)bytes, out);
}

void Ctx::sampler_params(const Tex& t, GLenum filter, GLenum wrap) {
  gl.TextureParameteri(t.id, GL_TEXTURE_MIN_FILTER, (GLint)filter);
  gl.TextureParameteri(t.id, GL_TEXTURE_MAG_FILTER, (GLint)filter);
  gl.TextureParameteri(t.id, GL_TEXTURE_WRAP_S, (GLint)wrap);
  gl.TextureParameteri(t.id, GL_TEXTURE_WRAP_T, (GLint)wrap);
}

GLuint Ctx::framebuffer(std::initializer_list<std::pair<GLenum, const Tex*>> attachments) {
  GLuint fbo = 0;
  gl.CreateFramebuffers(1, &fbo);
  cleanup.push_back([fbo] { GLuint f = fbo; gl.DeleteFramebuffers(1, &f); });
  std::vector<GLenum> draw;
  for (auto& a : attachments) {
    gl.NamedFramebufferTexture(fbo, a.first, a.second->id, 0);
    if (a.first >= GL_COLOR_ATTACHMENT0 && a.first < GL_COLOR_ATTACHMENT0 + 32) draw.push_back(a.first);
  }
  if (draw.empty()) {
    gl.NamedFramebufferDrawBuffer(fbo, GL_NONE);
    gl.NamedFramebufferReadBuffer(fbo, GL_NONE);
  } else {
    std::sort(draw.begin(), draw.end());
    gl.NamedFramebufferDrawBuffers(fbo, (GLsizei)draw.size(), draw.data());
  }
  GLenum st = gl.CheckNamedFramebufferStatus(fbo, GL_FRAMEBUFFER);
  if (st != GL_FRAMEBUFFER_COMPLETE) throw Failure(fmt("framebuffer incomplete (0x%04x)", st));
  check("framebuffer setup");
  return fbo;
}

GLuint Ctx::sampler(GLenum filter, GLenum wrap) {
  GLuint s = 0;
  gl.CreateSamplers(1, &s);
  gl.SamplerParameteri(s, GL_TEXTURE_MIN_FILTER, (GLint)filter);
  gl.SamplerParameteri(s, GL_TEXTURE_MAG_FILTER, (GLint)filter);
  gl.SamplerParameteri(s, GL_TEXTURE_WRAP_S, (GLint)wrap);
  gl.SamplerParameteri(s, GL_TEXTURE_WRAP_T, (GLint)wrap);
  cleanup.push_back([s] { GLuint x = s; gl.DeleteSamplers(1, &x); });
  return s;
}

// ---------------------------------------------------------------------------------------------------------------
// shaders
static const char* stage_name(GLenum t) {
  switch (t) {
    case GL_VERTEX_SHADER: return "vertex";
    case GL_FRAGMENT_SHADER: return "fragment";
    case GL_GEOMETRY_SHADER: return "geometry";
    case GL_TESS_CONTROL_SHADER: return "tess control";
    case GL_TESS_EVALUATION_SHADER: return "tess evaluation";
    case GL_COMPUTE_SHADER: return "compute";
    case 0x9559: return "mesh";   // GL_MESH_SHADER_EXT
    case 0x955A: return "task";   // GL_TASK_SHADER_EXT
    default: return "?";
  }
}

GLuint Ctx::shader(GLenum type, const std::string& src, bool owned) {
  GLuint s = gl.CreateShader(type);
  const char* p = src.c_str();
  GLint len = (GLint)src.size();
  gl.ShaderSource(s, 1, &p, &len);
  gl.CompileShader(s);
  GLint ok = 0;
  gl.GetShaderiv(s, GL_COMPILE_STATUS, &ok);
  if (!ok) {
    char log[4096] = "";
    gl.GetShaderInfoLog(s, sizeof log, nullptr, log);
    gl.DeleteShader(s);
    std::string l(log);
    for (auto& ch : l)
      if (ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
    throw Failure(fmt("%s shader does not compile: %.700s", stage_name(type), l.c_str()));
  }
  if (owned) cleanup.push_back([s] { gl.DeleteShader(s); });
  return s;
}

GLuint Ctx::program(std::initializer_list<std::pair<GLenum, std::string>> stages, bool owned) {
  GLuint prog = gl.CreateProgram();
  std::vector<GLuint> sh;
  try {
    for (auto& st : stages) {
      GLuint s = shader(st.first, st.second, false);
      sh.push_back(s);
      gl.AttachShader(prog, s);
    }
  } catch (...) {
    for (GLuint s : sh) gl.DeleteShader(s);
    gl.DeleteProgram(prog);
    throw;
  }
  gl.LinkProgram(prog);
  GLint ok = 0;
  gl.GetProgramiv(prog, GL_LINK_STATUS, &ok);
  for (GLuint s : sh) {
    gl.DetachShader(prog, s);
    gl.DeleteShader(s);
  }
  if (!ok) {
    char log[4096] = "";
    gl.GetProgramInfoLog(prog, sizeof log, nullptr, log);
    gl.DeleteProgram(prog);
    std::string l(log);
    for (auto& ch : l)
      if (ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
    throw Failure(fmt("program does not link: %.700s", l.c_str()));
  }
  if (owned) cleanup.push_back([prog] { gl.DeleteProgram(prog); });
  return prog;
}

void Ctx::destroy_program(GLuint p) { gl.DeleteProgram(p); }

// ---------------------------------------------------------------------------------------------------------------
// the GPU timer and the frame
void Ctx::gpu_begin() { gl.BeginQuery(GL_TIME_ELAPSED, timer_query); }
void Ctx::gpu_end() { gl.EndQuery(GL_TIME_ELAPSED); }

double Ctx::gpu_ms() {
  GLuint64 ns = 0;
  gl.GetQueryObjectui64v(timer_query, GL_QUERY_RESULT, &ns);
  return ns ? (double)ns / 1e6 : -1.0;
}

void Frame::end() {
  if (ts) c.gpu_end();
  s.rec_ms = ms_since(t0);
  auto t1 = Clock::now();
  gl.Finish();
  s.sub_ms = ms_since(t1);
  if (ts) s.gpu_ms = c.gpu_ms();
}
