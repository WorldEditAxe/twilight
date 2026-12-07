// C (additions to examples/drawcalls): what the call-overhead tests there do not cover. Shader compile + link + first draw of a
// small / mid / large generated program, a program binary reload, a pipeline state sweep (warm, and cold with a new program), a
// framebuffer switch every draw, fence round trips, small buffer copies and small texture uploads. Each one checks its result.
#include "bench.h"

#include <unistd.h>

static const char* const V460 = "#version 460 core\n";
static std::string src(const std::string& body) { return std::string(V460) + body; }

// full screen triangle
static const char* const VS_TRI = R"GLSL(
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
)GLSL";

// A generated fragment shader: `count` functions of exact uint arithmetic called in a chain, so the CPU can evaluate the result.
// The constants differ for every seed (a new source text each time: no shader cache can answer it).
struct GenChain {
  struct Fn {
    u32 s1, s2, s3, c1, m;
  };
  std::vector<Fn> fns;
  GenChain(u32 count, u64 seed) {
    Rng r(seed);
    for (u32 i = 0; i < count; i++) {
      Fn f;
      f.s1 = 1 + r.below(15);
      f.s2 = 1 + r.below(15);
      f.s3 = 1 + r.below(15);
      f.c1 = r.next();
      f.m = r.next() | 1u;
      fns.push_back(f);
    }
  }
  std::string glsl() const {
    std::string s = "layout(location = 0) uniform uint seed;\nlayout(location = 0) out vec4 o;\n";
    char buf[256];
    for (size_t i = 0; i < fns.size(); i++) {
      const Fn& f = fns[i];
      snprintf(buf, sizeof buf, "uint f%zu(uint x) { x ^= x << %uu; x += %uu; x ^= x >> %uu; x *= %uu; return x ^ (x >> %uu); }\n", i, f.s1, f.c1, f.s2, f.m, f.s3);
      s += buf;
    }
    s += "void main() {\n  uint x = seed;\n";
    for (size_t i = 0; i < fns.size(); i++) {
      snprintf(buf, sizeof buf, "  x = f%zu(x);\n", i);
      s += buf;
    }
    s += "  o = vec4(float(x & 255u), float((x >> 8) & 255u), float((x >> 16) & 255u), float(x >> 24)) / 255.0;\n}\n";
    return src(s);
  }
  u32 eval(u32 x) const {
    for (const Fn& f : fns) {
      x ^= x << f.s1;
      x += f.c1;
      x ^= x >> f.s2;
      x *= f.m;
      x = x ^ (x >> f.s3);
    }
    return x;
  }
};

static u64 fresh_seed() {
  static u64 counter = 0;
  u64 t = (u64)std::chrono::steady_clock::now().time_since_epoch().count();
  return (t * 0x9E3779B97F4A7C15ull) ^ ((u64)getpid() << 32) ^ (++counter * 0xD1B54A32D192ED03ull);
}

// a 16x16 RGBA8 target
struct Small {
  Tex color;
  GLuint fbo = 0, vao = 0;
  void init(Ctx& c, int w = 16, int h = 16) {
    color = c.tex2d(GL_RGBA8, w, h);
    fbo = c.framebuffer({{GL_COLOR_ATTACHMENT0, &color}});
    gl.CreateVertexArrays(1, &vao);   // the core profile draws with a vertex array object bound, even an empty one
    c.cleanup.push_back([v = vao] { GLuint x = v; gl.DeleteVertexArrays(1, &x); });
  }
  void bind() {
    gl.BindVertexArray(vao);
    gl.BindFramebuffer(GL_FRAMEBUFFER, fbo);
    gl.Viewport(0, 0, color.w, color.h);
    gl.Disable(GL_DEPTH_TEST);
    gl.Disable(GL_BLEND);
    gl.ColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
  }
  // every pixel must be `want` (0xAABBGGRR)
  void expect_all(Ctx& c, u32 want, const char* what) {
    std::vector<u32> px((size_t)color.w * color.h);
    c.download(color, GL_RGBA, GL_UNSIGNED_BYTE, px.data(), px.size() * 4);
    for (size_t i = 0; i < px.size(); i++) CHECK(px[i] == want, "%s: pixel %zu = %08x, want %08x", what, i, px[i], want);
  }
};

static u32 chain_color(const GenChain& g, u32 seed) { return g.eval(seed); }   // 0xAABBGGRR as the shader writes it

// ---------------------------------------------------------------------------------------------------------------
// compile + link + first draw
struct FirstUse : Bench {
  u32 nfuncs;
  const char* size_name;
  FirstUse(u32 n, const char* name) : nfuncs(n), size_name(name) {}
  Small t;
  u64 base = 0;
  u32 round = 0, uni = 0;
  std::unique_ptr<GenChain> first;
  void setup(Ctx& c) override {
    t.init(c);
    base = fresh_seed();
    unit = "prog/s";
    work = 1;
    note = fmt("%s program: %u chained functions (%zu bytes of GLSL), compile + link + first draw + glFinish", size_name, nfuncs, GenChain(nfuncs, 1).glsl().size());
    // the generation of the source is not part of the time; the compile, the link and the first draw are
  }
  void iterate(Ctx& c, Sample& s) override {
    GenChain g(nfuncs, base + (++round) * 7919);
    std::string fs = g.glsl();
    uni = 0x12345u * round;
    Frame f(c, s, false);
    GLuint p = c.program({{GL_VERTEX_SHADER, src(VS_TRI)}, {GL_FRAGMENT_SHADER, fs}}, false);
    t.bind();
    gl.UseProgram(p);
    gl.ProgramUniform1ui(p, 0, uni);
    gl.DrawArrays(GL_TRIANGLES, 0, 3);
    f.end();
    gl.UseProgram(0);
    gl.DeleteProgram(p);
    if (round == 1) {
      first.reset(new GenChain(g));
      first_uni = uni;
    }
  }
  u32 first_uni = 0;
  void validate(Ctx& c) override { t.expect_all(c, chain_color(*first, first_uni), "first draw"); }
};
struct FirstUseSmall : FirstUse { FirstUseSmall() : FirstUse(8, "small") {} };
struct FirstUseMid : FirstUse { FirstUseMid() : FirstUse(200, "mid") {} };
struct FirstUseLarge : FirstUse { FirstUseLarge() : FirstUse(1500, "large") {} };
BENCH(FirstUseSmall, "shader_first_use_small", 'C', "compile + link + first draw of a small generated program (8 functions)")
BENCH(FirstUseMid, "shader_first_use_mid", 'C', "compile + link + first draw of a mid size generated program (200 functions)")
BENCH(FirstUseLarge, "shader_first_use_large", 'C', "compile + link + first draw of a large generated program (1500 functions)")

// ---------------------------------------------------------------------------------------------------------------
// a program binary (GL_ARB_get_program_binary) loaded again and drawn with
struct ProgramBinary : Bench {
  Small t;
  std::vector<u8> bin;
  GLenum format = 0;
  std::unique_ptr<GenChain> chain;
  u32 uni = 0x777u;
  void setup(Ctx& c) override {
    GLint nf = 0;
    gl.GetIntegerv(GL_NUM_PROGRAM_BINARY_FORMATS, &nf);
    if (nf <= 0) throw Unsupported("the implementation reports no program binary format (GL_NUM_PROGRAM_BINARY_FORMATS = 0)");
    t.init(c);
    chain.reset(new GenChain(200, fresh_seed()));
    GLuint vs = c.shader(GL_VERTEX_SHADER, src(VS_TRI), false), fs = c.shader(GL_FRAGMENT_SHADER, chain->glsl(), false);
    GLuint p = gl.CreateProgram();
    gl.AttachShader(p, vs);
    gl.AttachShader(p, fs);
    gl.ProgramParameteri(p, GL_PROGRAM_BINARY_RETRIEVABLE_HINT, GL_TRUE);
    gl.LinkProgram(p);
    GLint ok = 0;
    gl.GetProgramiv(p, GL_LINK_STATUS, &ok);
    CHECK(ok, "the program does not link");
    GLint len = 0;
    gl.GetProgramiv(p, GL_PROGRAM_BINARY_LENGTH, &len);
    CHECK(len > 0, "GL_PROGRAM_BINARY_LENGTH = %d", len);
    bin.resize(len);
    GLsizei got = 0;
    gl.GetProgramBinary(p, len, &got, &format, bin.data());
    CHECK(got > 0, "glGetProgramBinary returned %d bytes", got);
    bin.resize(got);
    gl.DeleteProgram(p);
    gl.DeleteShader(vs);
    gl.DeleteShader(fs);
    unit = "prog/s";
    work = 1;
    note = fmt("reload of a %zu byte binary of a mid size program (format 0x%x) + first draw + glFinish", bin.size(), format);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s, false);
    GLuint p = gl.CreateProgram();
    gl.ProgramBinary(p, format, bin.data(), (GLsizei)bin.size());
    GLint ok = 0;
    gl.GetProgramiv(p, GL_LINK_STATUS, &ok);
    CHECK(ok, "glProgramBinary: the binary does not load back");
    t.bind();
    gl.UseProgram(p);
    gl.ProgramUniform1ui(p, 0, uni);
    gl.DrawArrays(GL_TRIANGLES, 0, 3);
    f.end();
    gl.UseProgram(0);
    gl.DeleteProgram(p);
  }
  void validate(Ctx& c) override { t.expect_all(c, chain_color(*chain, uni), "draw with the reloaded binary"); }
};
BENCH(ProgramBinary, "program_binary", 'C', "reload a program binary (glProgramBinary) + first draw")

// ---------------------------------------------------------------------------------------------------------------
// pipeline state sweep: 64 combinations of colour mask, blend enable and depth function, drawn in a fixed order; the result of the
// sequence is simulated on the CPU. Warm: one program, 8 rounds over the combinations. Cold: every iteration a new program, 8 combinations.
struct PipelineStates : Bench {
  bool cold;
  explicit PipelineStates(bool cold) : cold(cold) {}
  Tex color, depth;
  GLuint fbo = 0, vao = 0;
  u64 base = 0;
  u32 round = 0;
  std::unique_ptr<GenChain> chain, first;
  GLuint prog = 0;
  static const u32 W = 16, H = 16, ROUNDS = 8, COLD_COMBOS = 8;
  u32 draws() const { return cold ? COLD_COMBOS : 64 * ROUNDS; }
  static u32 combo_of(bool cold, u32 k) { return cold ? (k * 9) % 64 : k % 64; }
  static u32 seed_of(u32 k) { return k * 0x9E3779B1u + 12345u; }
  void setup(Ctx& c) override {
    color = c.tex2d(GL_RGBA8, (int)W, (int)H);
    depth = c.tex2d(GL_DEPTH_COMPONENT32F, (int)W, (int)H);
    fbo = c.framebuffer({{GL_COLOR_ATTACHMENT0, &color}, {GL_DEPTH_ATTACHMENT, &depth}});
    gl.CreateVertexArrays(1, &vao);
    c.cleanup.push_back([this] { GLuint x = vao; gl.DeleteVertexArrays(1, &x); });
    base = fresh_seed();
    if (!cold) {
      chain.reset(new GenChain(4, base));
      prog = c.program({{GL_VERTEX_SHADER, src(VS_TRI)}, {GL_FRAGMENT_SHADER, chain->glsl()}});
    }
    unit = cold ? "pipe/s" : "Mdraw/s";
    work = cold ? (double)COLD_COMBOS : draws() / 1e6;
    note = cold ? fmt("a new small program per iteration, %u state combinations (colour mask x blend x depth func) drawn once each", COLD_COMBOS)
                : fmt("64 state combinations (colour mask x blend x depth func), %u rounds, one tiny draw each, a uniform per draw", ROUNDS);
  }
  static void set_state(u32 combo) {
    u32 mask = combo & 15;
    gl.ColorMask(mask & 1, (mask >> 1) & 1, (mask >> 2) & 1, (mask >> 3) & 1);
    if ((combo >> 4) & 1) {
      gl.Enable(GL_BLEND);
      gl.BlendFunc(GL_ONE, GL_ONE);
      gl.BlendEquation(GL_FUNC_ADD);
    } else {
      gl.Disable(GL_BLEND);
    }
    gl.DepthFunc(((combo >> 5) & 1) ? GL_GREATER : GL_ALWAYS);   // depth 0.5 against the cleared 1.0: GREATER never passes
  }
  void iterate(Ctx& c, Sample& s) override {
    std::unique_ptr<GenChain> g;
    std::string fs;
    if (cold) {
      g.reset(new GenChain(8, base + (++round) * 104729));
      fs = g->glsl();
    }
    Frame f(c, s, false);
    GLuint p = prog;
    if (cold) p = c.program({{GL_VERTEX_SHADER, src(VS_TRI)}, {GL_FRAGMENT_SHADER, fs}}, false);
    gl.BindVertexArray(vao);
    gl.BindFramebuffer(GL_FRAMEBUFFER, fbo);
    gl.Viewport(0, 0, (GLsizei)W, (GLsizei)H);
    gl.ColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    gl.DepthMask(GL_TRUE);
    const float cc[4] = {0, 0, 0, 1};
    const float one = 1.0f;
    gl.ClearNamedFramebufferfv(fbo, GL_COLOR, 0, cc);
    gl.ClearNamedFramebufferfv(fbo, GL_DEPTH, 0, &one);
    gl.DepthMask(GL_FALSE);
    gl.Enable(GL_DEPTH_TEST);
    gl.UseProgram(p);
    for (u32 k = 0; k < draws(); k++) {
      set_state(combo_of(cold, k));
      gl.ProgramUniform1ui(p, 0, seed_of(k));
      gl.DrawArrays(GL_TRIANGLES, 0, 3);
    }
    f.end();
    gl.DepthMask(GL_TRUE);
    gl.ColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    gl.Disable(GL_BLEND);
    gl.UseProgram(0);
    if (cold) {
      gl.DeleteProgram(p);
      if (round == 1) first = std::move(g);
    }
  }
  void validate(Ctx& c) override {
    const GenChain& g = cold ? *first : *chain;
    u32 px[4] = {0, 0, 0, 255};
    for (u32 k = 0; k < draws(); k++) {
      u32 combo = combo_of(cold, k);
      if ((combo >> 5) & 1) continue;   // GREATER fails
      u32 col = g.eval(seed_of(k));
      for (int ch = 0; ch < 4; ch++) {
        if (!((combo & 15) >> ch & 1)) continue;
        u32 v = (col >> (8 * ch)) & 255;
        px[ch] = ((combo >> 4) & 1) ? std::min<u32>(255, px[ch] + v) : v;
      }
    }
    std::vector<u32> got((size_t)W * H);
    c.download(color, GL_RGBA, GL_UNSIGNED_BYTE, got.data(), got.size() * 4);
    u32 want = rgba8(px[0], px[1], px[2], px[3]);
    for (size_t i = 0; i < got.size(); i++) CHECK(got[i] == want, "state sweep: pixel %zu = %08x, want %08x", i, got[i], want);
  }
};
struct PipelineWarm : PipelineStates { PipelineWarm() : PipelineStates(false) {} };
struct PipelineCold : PipelineStates { PipelineCold() : PipelineStates(true) {} };
BENCH(PipelineWarm, "pipeline_warm", 'C', "64 render state combinations x 8 rounds with one program (pipeline lookups)")
BENCH(PipelineCold, "pipeline_cold", 'C', "new program + 8 state combinations drawn for the first time")

// ---------------------------------------------------------------------------------------------------------------
// many tiny framebuffers: bind a different 8x8 framebuffer for every draw
struct FboSwitch : Bench {
  static const u32 NF = 64, ROUNDS = 32;
  std::vector<Tex> texs;
  std::vector<GLuint> fbos;
  GLuint prog = 0, vao = 0;
  static u32 col(u32 k, u32 r) { return rgba8((k * 3 + r) & 255, (k * 5 + r * 7) & 255, (k + r * 11) & 255, 255); }
  void setup(Ctx& c) override {
    for (u32 k = 0; k < NF; k++) {
      texs.push_back(c.tex2d(GL_RGBA8, 8, 8));
      fbos.push_back(c.framebuffer({{GL_COLOR_ATTACHMENT0, &texs.back()}}));
    }
    gl.CreateVertexArrays(1, &vao);
    c.cleanup.push_back([this] { GLuint x = vao; gl.DeleteVertexArrays(1, &x); });
    prog = c.program({{GL_VERTEX_SHADER, src(VS_TRI)}, {GL_FRAGMENT_SHADER, src(R"GLSL(
layout(location = 0) uniform uint col;
layout(location = 0) out vec4 o;
void main() { o = vec4(float(col & 255u), float((col >> 8) & 255u), float((col >> 16) & 255u), float(col >> 24)) / 255.0; }
)GLSL")}});
    unit = "Kswitch/s";
    work = NF * ROUNDS / 1e3;
    note = fmt("%u framebuffers of 8x8: glBindFramebuffer + a tiny draw each, %u rounds", NF, ROUNDS);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    gl.Disable(GL_DEPTH_TEST);
    gl.Disable(GL_BLEND);
    gl.BindVertexArray(vao);
    gl.UseProgram(prog);
    for (u32 r = 0; r < ROUNDS; r++)
      for (u32 k = 0; k < NF; k++) {
        gl.BindFramebuffer(GL_FRAMEBUFFER, fbos[k]);
        gl.Viewport(0, 0, 8, 8);
        gl.ProgramUniform1ui(prog, 0, col(k, r));
        gl.DrawArrays(GL_TRIANGLES, 0, 3);
      }
    f.end();
  }
  void validate(Ctx& c) override {
    for (u32 k = 0; k < NF; k++) {
      std::vector<u32> px(64);
      c.download(texs[k], GL_RGBA, GL_UNSIGNED_BYTE, px.data(), px.size() * 4);
      for (u32 i = 0; i < 64; i++) CHECK(px[i] == col(k, ROUNDS - 1), "framebuffer %u pixel %u = %08x, want %08x", k, i, px[i], col(k, ROUNDS - 1));
    }
  }
};
BENCH(FboSwitch, "fbo_switch_tiny", 'C', "64 tiny framebuffers, a bind + draw each (render target switches)")

// ---------------------------------------------------------------------------------------------------------------
// fences
struct FenceBench : Bench {
  bool pipelined;
  explicit FenceBench(bool p) : pipelined(p) {}
  GLuint prog = 0;
  Buf ctr;
  u32 n = 0;
  void setup(Ctx& c) override {
    c.require_ext("GL_ARB_sync");
    n = (u32)scaled(c, pipelined ? 2000 : 500, 50);
    ctr = c.buffer(16);
    prog = c.compute(src(R"GLSL(
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B { uint counter; };
void main() { atomicAdd(counter, 1u); }
)GLSL"));
    unit = "Kfence/s";
    work = n / 1e3;
    note = pipelined ? fmt("%u tiny dispatches, a fence each, at most 4 fences in flight (the oldest is waited for)", n)
                     : fmt("%u times: tiny dispatch, glFenceSync, glClientWaitSync (flush), glDeleteSync", n);
  }
  static void wait(GLsync sy) {
    GLenum w = gl.ClientWaitSync(sy, GL_SYNC_FLUSH_COMMANDS_BIT, 5000000000ull);
    CHECK(w == GL_ALREADY_SIGNALED || w == GL_CONDITION_SATISFIED, "glClientWaitSync returned 0x%04x", w);
    gl.DeleteSync(sy);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s, false);
    c.zero(ctr);
    c.ssbo(0, ctr);
    gl.UseProgram(prog);
    if (!pipelined) {
      for (u32 i = 0; i < n; i++) {
        gl.DispatchCompute(1, 1, 1);
        wait(gl.FenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0));
      }
    } else {
      GLsync ring[4] = {};
      for (u32 i = 0; i < n; i++) {
        if (ring[i & 3]) wait(ring[i & 3]);
        gl.DispatchCompute(1, 1, 1);
        ring[i & 3] = gl.FenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        gl.MemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
      }
      for (auto& sy : ring)
        if (sy) wait(sy);
    }
    f.end();
  }
  void validate(Ctx& c) override {
    auto got = c.download<u32>(ctr, 1);
    CHECK(got[0] == n, "the counter = %u after %u dispatches", got[0], n);
  }
};
struct FenceRound : FenceBench { FenceRound() : FenceBench(false) {} };
struct FencePipe : FenceBench { FencePipe() : FenceBench(true) {} };
BENCH(FenceRound, "fence_roundtrip", 'C', "dispatch + glFenceSync + glClientWaitSync round trips")
BENCH(FencePipe, "fence_pipeline", 'C', "fences with 4 in flight")

// ---------------------------------------------------------------------------------------------------------------
struct BufferCopySmall : Bench {
  Buf a, b;
  static const u32 SLOT = 256, N = 4096;
  std::vector<u8> data;
  void setup(Ctx& c) override {
    data.resize((size_t)SLOT * N);
    Rng rng(101);
    for (auto& v : data) v = (u8)(rng.next() | 1);
    a = c.buffer(data.size(), data.data());
    b = c.buffer(data.size());
    unit = "Kcopy/s";
    work = N / 1e3;
    note = fmt("%u glCopyNamedBufferSubData of %u bytes", N, SLOT);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    for (u32 i = 0; i < N; i++) gl.CopyNamedBufferSubData(a.id, b.id, (GLintptr)i * SLOT, (GLintptr)i * SLOT, SLOT);
    f.end();
  }
  void validate(Ctx& c) override {
    auto got = c.download<u8>(b, data.size());
    CHECK(memcmp(got.data(), data.data(), data.size()) == 0, "the copied buffer differs from the source");
  }
};
BENCH(BufferCopySmall, "buffer_copy_small", 'C', "4096 small buffer to buffer copies (glCopyNamedBufferSubData)")

struct TexSubImageSmall : Bench {
  Tex tex;
  static const u32 TILE = 16, TILES = 32, N = TILES * TILES;   // 512x512 atlas of 16x16 tiles
  std::vector<u32> tiles, want;
  void setup(Ctx& c) override {
    tex = c.tex2d(GL_RGBA8, (int)(TILE * TILES), (int)(TILE * TILES));
    Rng rng(103);
    tiles.resize((size_t)N * TILE * TILE);
    for (auto& v : tiles) v = rng.next() | 0xFF000000u;
    want.resize((size_t)TILE * TILES * TILE * TILES);
    for (u32 t = 0; t < N; t++)
      for (u32 y = 0; y < TILE; y++)
        for (u32 x = 0; x < TILE; x++) want[(size_t)((t / TILES) * TILE + y) * (TILE * TILES) + (t % TILES) * TILE + x] = tiles[((size_t)t * TILE + y) * TILE + x];
    unit = "Kupload/s";
    work = N / 1e3;
    note = fmt("%u glTextureSubImage2D uploads of %ux%u rgba8 from client memory", N, TILE, TILE);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    for (u32 t = 0; t < N; t++)
      gl.TextureSubImage2D(tex.id, 0, (GLint)((t % TILES) * TILE), (GLint)((t / TILES) * TILE), TILE, TILE, GL_RGBA, GL_UNSIGNED_BYTE, &tiles[(size_t)t * TILE * TILE]);
    f.end();
  }
  void validate(Ctx& c) override {
    std::vector<u32> got(want.size());
    c.download(tex, GL_RGBA, GL_UNSIGNED_BYTE, got.data(), got.size() * 4);
    for (size_t i = 0; i < got.size(); i++) CHECK(got[i] == want[i], "atlas pixel %zu = %08x, want %08x", i, got[i], want[i]);
  }
};
BENCH(TexSubImageSmall, "tex_subimage_small", 'C', "1024 small texture uploads from client memory (glTextureSubImage2D)")
