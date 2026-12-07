// glbench: an OpenGL 4.6 benchmark suite (headless EGL), the GL counterpart of vulkan/bench (vkbench), for comparing a native
// driver with Twilight. Groups: A compute shaders, B graphics, C CPU / call overhead (the 22 call-overhead tests of
// examples/drawcalls are run by run.sh and merged by compare.py; this binary has the ones drawcalls does not have).
//
// Every benchmark validates its output against a CPU reference before anything is timed, reports wall time per iteration
// (min, median, p95 over the repeats after the warm-up; an iteration ends with glFinish), GPU time from GL_TIME_ELAPSED
// queries where the benchmark is GPU work, and a throughput number. A feature the implementation does not expose is
// "unsupported", never a failure; a GL error, a shader that does not build or a wrong result is a "fail".
#pragma once
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/glcorearb.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i32 = int32_t;
using i64 = int64_t;

// ---------------------------------------------------------------------------------------------------------------
// Errors. `Unsupported`: the implementation does not offer this (reported as "unsupported"). `Failure`: it does, and
// went wrong (a GL error, a shader that fails to build, a wrong result): reported as "fail" with the message.
struct Unsupported : std::runtime_error { using std::runtime_error::runtime_error; };
struct Failure : std::runtime_error { using std::runtime_error::runtime_error; };
std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
#define REQUIRE(cond, why) do { if (!(cond)) throw Unsupported(why); } while (0)
#define CHECK(cond, ...) do { if (!(cond)) throw Failure(fmt(__VA_ARGS__)); } while (0)

void trace(const char* what);   // GLBENCH_TRACE=1: progress lines with times on stderr
using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// ---------------------------------------------------------------------------------------------------------------
// GL entry points: every function of GL/glcorearb.h (src/gl_funcs.inc), loaded with eglGetProcAddress. A missing one is a
// null pointer; benchmarks name the ones they need with NEED(...) and are "unsupported" without them.
struct GLFuncs {
#define X(type, name) type name = nullptr;
#include "gl_funcs.inc"
#undef X
};
extern GLFuncs gl;
// Throws Unsupported naming the entry points of `names` (comma separated, as NEED wrote them) whose flag is false.
void need_check(const char* names, std::initializer_list<bool> ok);
template <class... T> void need_fns(const char* names, T... f) { need_check(names, {(f != nullptr)...}); }
#define NEED(...) need_fns(#__VA_ARGS__, __VA_ARGS__)

// ---------------------------------------------------------------------------------------------------------------
struct Opts {
  double scale = 1.0;  // problem size / call count multiplier (benchmarks clamp it to something sensible)
  int repeat = 15;     // timed iterations at most
  int warmup = 2;      // untimed iterations (the first one is validated)
  int minrep = 3;      // timed iterations at least (unless the hard cap is hit)
  double cap = 4.0;    // stop timing after this many seconds (the hard cap is 3x)
  bool timers = true;  // GL_TIME_ELAPSED around the GPU work of an iteration
};

struct Buf {
  GLuint id = 0;
  u64 size = 0;
};

struct Tex {
  GLuint id = 0;
  GLenum target = GL_TEXTURE_2D;
  GLenum fmt = 0;
  int w = 0, h = 0, d = 1, levels = 1, samples = 1;
};

struct Sample {
  double wall_ms = 0;
  double gpu_ms = -1;  // GL_TIME_ELAPSED (GPU work), -1 when the benchmark has none or the query returned 0
  double rec_ms = -1;  // CPU time spent issuing the GL commands (before glFinish)
  double sub_ms = -1;  // glFinish
};

struct Ctx {
  Opts opt;
  EGLDisplay dpy = EGL_NO_DISPLAY;
  EGLContext ctx = EGL_NO_CONTEXT;
  EGLSurface surf = EGL_NO_SURFACE;
  std::string vendor, renderer, version, glsl_version, device_name;
  std::set<std::string> exts;
  bool twilight = false;
  GLint major = 0, minor = 0;
  GLint max_ssbo_size = 0, max_wg_invocations = 0, max_shared = 0, max_samples = 0, max_color_attach = 0, max_array_layers = 0;
  GLint max_wg_size[3] = {0, 0, 0}, max_wg_count[3] = {0, 0, 0};
  GLint subgroup_size = 0;   // 0 when GL_KHR_shader_subgroup is not offered
  GLuint timer_query = 0;

  std::vector<std::function<void()>> cleanup;   // run in reverse by `release`

  void init();       // EGL display, GL 4.6 core context, entry points, strings (throws Failure when there is none)
  void shutdown();
  void release();    // deletes everything a benchmark made through the helpers below
  bool has_ext(const char* n) const { return exts.count(n) != 0; }
  void require_ext(const char* n) const;                           // Unsupported when GL_EXTENSIONS lacks it
  bool has_any(std::initializer_list<const char*> l) const;
  void check(const char* what);                                    // Failure when glGetError reports something

  // ---- buffers
  Buf buffer(u64 size, const void* data = nullptr, GLbitfield flags = GL_DYNAMIC_STORAGE_BIT | GL_MAP_READ_BIT);
  template <class T> Buf buffer_of(const std::vector<T>& v, GLbitfield flags = GL_DYNAMIC_STORAGE_BIT | GL_MAP_READ_BIT) {
    return buffer(v.size() * sizeof(T), v.data(), flags);
  }
  void destroy(Buf& b);
  void upload(const Buf& b, const void* data, u64 size, u64 off = 0);
  void download(const Buf& b, void* out, u64 size, u64 off = 0);
  template <class T> std::vector<T> download(const Buf& b, size_t count, u64 off = 0) {
    std::vector<T> v(count);
    download(b, v.data(), count * sizeof(T), off);
    return v;
  }
  void zero(const Buf& b, u64 off = 0, u64 size = 0);               // size 0: to the end
  void ssbo(u32 binding, const Buf& b, u64 off = 0, u64 size = 0) { gl.BindBufferRange(GL_SHADER_STORAGE_BUFFER, binding, b.id, off, size ? size : b.size - off); }
  void ubo(u32 binding, const Buf& b, u64 off = 0, u64 size = 0) { gl.BindBufferRange(GL_UNIFORM_BUFFER, binding, b.id, off, size ? size : b.size - off); }

  // ---- textures and framebuffers
  Tex tex2d(GLenum fmt, int w, int h, int levels = 1);
  Tex tex2d_ms(GLenum fmt, int w, int h, int samples);
  Tex tex_array(GLenum fmt, int w, int h, int layers);
  void destroy(Tex& t);
  void upload(const Tex& t, GLenum format, GLenum type, const void* data, int layer = 0);   // the whole level 0 of a 2D texture (or one layer)
  void download(const Tex& t, GLenum format, GLenum type, void* out, size_t bytes, int layer = 0);
  void sampler_params(const Tex& t, GLenum filter, GLenum wrap = GL_CLAMP_TO_EDGE);
  GLuint framebuffer(std::initializer_list<std::pair<GLenum, const Tex*>> attachments);   // complete or Failure
  GLuint sampler(GLenum filter, GLenum wrap = GL_CLAMP_TO_EDGE);

  // ---- shaders
  GLuint shader(GLenum type, const std::string& src, bool owned = true);   // Failure with the info log
  GLuint program(std::initializer_list<std::pair<GLenum, std::string>> stages, bool owned = true);
  GLuint compute(const std::string& src, bool owned = true) { return program({{GL_COMPUTE_SHADER, src}}, owned); }
  void destroy_program(GLuint p);
  void dispatch(GLuint prog, u32 gx, u32 gy = 1, u32 gz = 1) {
    gl.UseProgram(prog);
    gl.DispatchCompute(gx, gy, gz);
  }
  void barrier() { gl.MemoryBarrier(GL_ALL_BARRIER_BITS); }
  void u1(GLuint prog, int loc, u32 v) { gl.ProgramUniform1ui(prog, loc, v); }
  void f1(GLuint prog, int loc, float v) { gl.ProgramUniform1f(prog, loc, v); }

  // ---- GPU time of one iteration
  void gpu_begin();
  void gpu_end();
  double gpu_ms();   // after glFinish; -1 when the query reads 0
};

// A frame of GL work: starts the CPU clock and the GPU timer; `end` stops the timer, glFinish (the end-to-end time), and fills the sample.
struct Frame {
  Ctx& c;
  Sample& s;
  Clock::time_point t0;
  bool ts;
  Frame(Ctx& c_, Sample& s_, bool timestamps = true) : c(c_), s(s_), t0(Clock::now()), ts(timestamps && c_.opt.timers && c_.timer_query) {
    if (ts) c.gpu_begin();
  }
  void end();
};

// ---------------------------------------------------------------------------------------------------------------
struct Bench {
  virtual ~Bench() {}
  std::string unit;    // "GB/s", "GFLOP/s", ...
  double work = 0;     // units of throughput done by one iteration (throughput = work / seconds)
  std::string note;    // problem size, for the report
  virtual void setup(Ctx& c) = 0;
  virtual void iterate(Ctx& c, Sample& s) = 0;
  virtual void validate(Ctx& c) {}   // after the first iteration: throws Failure on a wrong result
};

struct BenchInfo {
  const char* name;
  char group;        // 'A' compute, 'B' graphics, 'C' cpu / call overhead
  const char* desc;
  std::function<std::unique_ptr<Bench>()> make;
};
std::vector<BenchInfo>& registry();
struct Reg { Reg(BenchInfo i) { registry().push_back(std::move(i)); } };
#define BENCH(Class, name, group, desc) static Reg reg_##Class{BenchInfo{name, group, desc, [] { return std::unique_ptr<Bench>(new Class); }}};

// ---------------------------------------------------------------------------------------------------------------
// helpers shared by the benchmarks
inline u32 div_up(u32 a, u32 b) { return (a + b - 1) / b; }
inline u64 div_up64(u64 a, u64 b) { return (a + b - 1) / b; }
// scaled count: at least `lo`, rounded up to a multiple of `mult`
inline u64 scaled(const Ctx& c, double base, u64 lo = 1, u64 mult = 1) {
  u64 v = (u64)std::max<double>((double)lo, (double)std::llround(base * c.opt.scale));
  v = div_up64(v, mult) * mult;
  return std::max<u64>(v, lo);
}
// bytes of a buffer: base_mib * scale MiB, at least 1 MiB, at most `cap_mib` (the sizes are the same on every implementation)
inline u64 mib_bytes(const Ctx& c, double base_mib, u64 cap_mib = 64) {
  u64 b = std::max<u64>(1, (u64)std::llround(base_mib * c.opt.scale)) << 20;
  return std::min(b, cap_mib << 20);
}

// deterministic generator (splitmix64) so the CPU reference and the GPU agree on the inputs
struct Rng {
  u64 s;
  explicit Rng(u64 seed = 0x9E3779B97F4A7C15ull) : s(seed) {}
  u32 next() {
    s += 0x9E3779B97F4A7C15ull;
    u64 z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return (u32)((z ^ (z >> 31)) >> 16);
  }
  u32 below(u32 n) { return next() % n; }
  float unit() { return (next() & 0xFFFFFF) / 16777216.0f; }
};

// half <-> float (for fp16 inputs; exact for the small integers the benchmarks use)
u16 f32_to_f16(float f);
float f16_to_f32(u16 h);

// A CPU framebuffer painter for the graphics benchmarks: pixel aligned rectangles with a depth test, so the rasterizer has
// nothing to disagree about and the image is checked pixel for pixel. Row 0 is the first row GL reads back (the bottom).
struct Canvas {
  u32 w, h;
  std::vector<u32> color;
  std::vector<float> depth;
  Canvas(u32 w, u32 h, u32 clear = 0xFF000000u) : w(w), h(h), color((size_t)w * h, clear), depth((size_t)w * h, 1.0f) {}
  void rect(i32 x, i32 y, i32 rw, i32 rh, float z, u32 rgba, bool depth_test = true);
};
// compares an RGBA8 readback (row pitch w) with a canvas; tolerance in 8-bit steps per channel
void compare_image(const char* what, const u32* got, const u32* want, u32 w, u32 h, int tol = 0);

// colors packed as 0xAABBGGRR (R in the low byte, the layout of GL_RGBA / GL_UNSIGNED_BYTE read back as u32 on little endian)
inline u32 rgba8(u32 r, u32 g, u32 b, u32 a = 255) { return r | (g << 8) | (b << 16) | (a << 24); }

// The scene shared by the graphics benchmarks: n pixel aligned rectangles inside W x H (leaving `xmargin` pixels on the right),
// each with a unique depth (a shuffled permutation of (i+1)/zden), a color and an aux word.
struct Inst {
  float x, y, w, h;
  float z;
  u32 color, aux, pad;
};
static_assert(sizeof(Inst) == 32, "instance layout");
std::vector<Inst> make_insts(u32 n, u32 W, u32 H, u32 wmin, u32 wmax, u64 seed, u32 zden = 0, u32 xmargin = 0);
inline void paint(Canvas& cv, const Inst& r, u32 value, i32 dx = 0) { cv.rect((i32)r.x + dx, (i32)r.y, (i32)r.w, (i32)r.h, r.z, value, true); }
// the vertex shader prelude of the scene shaders: window pixel -> clip space with the depth the painter uses
extern const char* const GLSL_SCENE_UNPACK;   // vec4 unpack_color(uint)

// run the registered benchmark `name` in this process; fills the result
struct Result {
  std::string name, group, desc, status, msg, unit, note, device;
  int n = 0;
  double wall_min = 0, wall_med = 0, wall_p95 = 0, gpu_min = -1, gpu_med = -1, rec_med = -1, sub_med = -1;
  double thr_med = 0, thr_best = 0, thr_gpu = 0, work = 0, first_ms = 0;
};
Result run_bench(Ctx& c, const BenchInfo& info);
std::string result_json(const Result& r);
