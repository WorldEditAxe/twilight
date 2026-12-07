// B: graphics: instanced draws, a deferred G-buffer pass with 4x MSAA and a resolve, a shadow map pass, GPU driven indirect (count)
// draws, mesh and task shaders, multiview, tessellation, geometry shaders, transform feedback, per-draw data (UBO ranges, SSBO with
// gl_BaseInstance, gl_DrawID), bindless textures in the fragment shader, persistently mapped uploads, texture upload / readback
// through PBOs, timer queries. The scenes are pixel aligned rectangles with unique depths, so the image is reproduced exactly by a
// CPU painter (Canvas) and compared pixel for pixel.
#include "bench.h"

static const char* const V460 = "#version 460 core\n";
static std::string src(const std::string& body) { return std::string(V460) + body; }

// The instanced rectangle vertex shader: per instance attributes (pixel rect, depth, packed color, aux word), a triangle strip of
// four vertices per instance. The depth is the painter's: window z = z (clip z = 2 z - 1 under the default depth range).
static const char* const VS_INST = R"GLSL(
layout(location = 0) in vec4 rect;
layout(location = 1) in float z;
layout(location = 2) in uint color;
layout(location = 3) in uint aux;
layout(location = 0) uniform vec2 size;
layout(location = 0) flat out uint vcolor;
layout(location = 1) flat out uint vaux;
void main() {
  vec2 c = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1));
  vec2 px = rect.xy + c * rect.zw;
  gl_Position = vec4(px.x * 2.0 / size.x - 1.0, px.y * 2.0 / size.y - 1.0, z * 2.0 - 1.0, 1.0);
  vcolor = color;
  vaux = aux;
}
)GLSL";

static const char* const FS_FLAT = R"GLSL(
layout(location = 0) flat in uint vcolor;
layout(location = 0) out vec4 o;
vec4 unpack_color(uint v) { return vec4(float(v & 255u), float((v >> 8) & 255u), float((v >> 16) & 255u), float(v >> 24)) / 255.0; }
void main() { o = unpack_color(vcolor); }
)GLSL";

// vertex attributes of the Inst layout from buffer `b`, with the given divisor (1: per instance, 0: per vertex)
static GLuint inst_vao(Ctx& c, const Buf& b, GLuint divisor) {
  GLuint vao = 0;
  gl.CreateVertexArrays(1, &vao);
  gl.VertexArrayVertexBuffer(vao, 0, b.id, 0, 32);
  gl.VertexArrayAttribFormat(vao, 0, 4, GL_FLOAT, GL_FALSE, 0);
  gl.VertexArrayAttribFormat(vao, 1, 1, GL_FLOAT, GL_FALSE, 16);
  gl.VertexArrayAttribIFormat(vao, 2, 1, GL_UNSIGNED_INT, 20);
  gl.VertexArrayAttribIFormat(vao, 3, 1, GL_UNSIGNED_INT, 24);
  for (GLuint i = 0; i < 4; i++) {
    gl.VertexArrayAttribBinding(vao, i, 0);
    gl.EnableVertexArrayAttrib(vao, i);
  }
  gl.VertexArrayBindingDivisor(vao, 0, divisor);
  c.cleanup.push_back([vao] { GLuint v = vao; gl.DeleteVertexArrays(1, &v); });
  return vao;
}

static GLuint empty_vao(Ctx& c) {
  GLuint vao = 0;
  gl.CreateVertexArrays(1, &vao);
  c.cleanup.push_back([vao] { GLuint v = vao; gl.DeleteVertexArrays(1, &v); });
  return vao;
}

// colour + depth target with the clears and the depth test state the scenes use
struct Target {
  Tex color, depth;
  GLuint fbo = 0;
  u32 W = 0, H = 0;
  void init(Ctx& c, u32 w, u32 h) {
    W = w;
    H = h;
    color = c.tex2d(GL_RGBA8, (int)w, (int)h);
    depth = c.tex2d(GL_DEPTH_COMPONENT32F, (int)w, (int)h);
    fbo = c.framebuffer({{GL_COLOR_ATTACHMENT0, &color}, {GL_DEPTH_ATTACHMENT, &depth}});
  }
  void begin() {
    gl.BindFramebuffer(GL_FRAMEBUFFER, fbo);
    gl.Viewport(0, 0, (GLsizei)W, (GLsizei)H);
    const float cc[4] = {0, 0, 0, 1};
    const float one = 1.0f;
    gl.ClearNamedFramebufferfv(fbo, GL_COLOR, 0, cc);
    gl.ClearNamedFramebufferfv(fbo, GL_DEPTH, 0, &one);
    gl.Enable(GL_DEPTH_TEST);
    gl.DepthFunc(GL_LESS);
    gl.DepthMask(GL_TRUE);
  }
  std::vector<u32> read(Ctx& c) {
    std::vector<u32> v((size_t)W * H);
    c.download(color, GL_RGBA, GL_UNSIGNED_BYTE, v.data(), v.size() * 4);
    return v;
  }
};

// A scene of n rectangles drawn into a Target: subclasses set up their programs and buffers and draw; the image is compared with the CPU painter.
struct SceneBench : Bench {
  u32 W = 1024, H = 1024, n = 0;
  std::vector<Inst> v;
  Target t;
  Buf ibuf;
  GLuint prog = 0;
  const char* what = "scene";
  virtual std::vector<u32> expect() {
    Canvas cv(W, H);
    for (auto& r : v) paint(cv, r, r.color);
    return cv.color;
  }
  virtual void draw(Ctx& c) = 0;
  void make_scene(Ctx& c, u32 base, u32 lo, u32 hi, u64 seed, u32 mult = 1, u32 maxn = 4000000) {
    n = (u32)std::min<u64>(scaled(c, base, lo, mult), maxn);
    v = make_insts(n, W, H, 6, 30, seed);
    t.init(c, W, H);
    ibuf = c.buffer_of(v);
    (void)hi;
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    t.begin();
    draw(c);
    f.end();
  }
  void validate(Ctx& c) override {
    auto got = t.read(c);
    auto want = expect();
    compare_image(what, got.data(), want.data(), W, H);
  }
};

// ---------------------------------------------------------------------------------------------------------------
struct GfxInstanced : SceneBench {
  GLuint vao = 0;
  void setup(Ctx& c) override {
    what = "instanced scene";
    make_scene(c, 100000, 1000, 0, 41);
    vao = inst_vao(c, ibuf, 1);
    prog = c.program({{GL_VERTEX_SHADER, src(VS_INST)}, {GL_FRAGMENT_SHADER, src(FS_FLAT)}});
    unit = "Minst/s";
    work = n / 1e6;
    note = fmt("%u instances (2 triangles each), %ux%u, depth test", n, W, H);
  }
  void draw(Ctx&) override {
    gl.BindVertexArray(vao);
    gl.UseProgram(prog);
    gl.ProgramUniform2f(prog, 0, (float)W, (float)H);
    gl.DrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, (GLsizei)n);
  }
};
BENCH(GfxInstanced, "gfx_instanced", 'B', "instanced rectangles, depth test (glDrawArraysInstanced)")

// ---------------------------------------------------------------------------------------------------------------
// G-buffer pass (2 colour targets + depth, 4x MSAA), resolved with glBlitFramebuffer, then a compute lighting pass
struct GfxDeferred : Bench {
  u32 W = 1024, H = 1024, n = 0;
  Tex amsaa, mmsaa, dmsaa, alb, mat, out;
  GLuint fms = 0, fa = 0, fm = 0, vao = 0, pgbuf = 0, plight = 0;
  Buf ibuf;
  std::vector<Inst> v;
  void setup(Ctx& c) override {
    REQUIRE(c.max_samples >= 4, "4x multisampling is not offered");
    n = (u32)std::min<u64>(scaled(c, 60000, 1000), 2000000);
    v = make_insts(n, W, H, 6, 30, 43);
    amsaa = c.tex2d_ms(GL_RGBA8, (int)W, (int)H, 4);
    mmsaa = c.tex2d_ms(GL_RGBA8, (int)W, (int)H, 4);
    dmsaa = c.tex2d_ms(GL_DEPTH_COMPONENT32F, (int)W, (int)H, 4);
    alb = c.tex2d(GL_RGBA8, (int)W, (int)H);
    mat = c.tex2d(GL_RGBA8, (int)W, (int)H);
    out = c.tex2d(GL_RGBA8, (int)W, (int)H);
    fms = c.framebuffer({{GL_COLOR_ATTACHMENT0, &amsaa}, {GL_COLOR_ATTACHMENT1, &mmsaa}, {GL_DEPTH_ATTACHMENT, &dmsaa}});
    fa = c.framebuffer({{GL_COLOR_ATTACHMENT0, &alb}});
    fm = c.framebuffer({{GL_COLOR_ATTACHMENT0, &mat}});
    ibuf = c.buffer_of(v);
    vao = inst_vao(c, ibuf, 1);
    pgbuf = c.program({{GL_VERTEX_SHADER, src(VS_INST)}, {GL_FRAGMENT_SHADER, src(R"GLSL(
layout(location = 0) flat in uint vcolor;
layout(location = 1) flat in uint vaux;
layout(location = 0) out vec4 o_albedo;
layout(location = 1) out vec4 o_material;
vec4 unpack_color(uint v) { return vec4(float(v & 255u), float((v >> 8) & 255u), float((v >> 16) & 255u), float(v >> 24)) / 255.0; }
void main() {
  o_albedo = unpack_color(vcolor);
  o_material = unpack_color(vaux);
}
)GLSL")}});
    plight = c.compute(src(R"GLSL(
// deferred lighting stand in: out = albedo * material per channel, integer arithmetic
layout(local_size_x = 16, local_size_y = 16) in;
layout(binding = 0) uniform sampler2D albedo;
layout(binding = 1) uniform sampler2D material;
layout(rgba8, binding = 2) uniform writeonly image2D outimg;
layout(location = 0) uniform uint w;
layout(location = 1) uniform uint h;
void main() {
  uvec2 c = gl_GlobalInvocationID.xy;
  if (c.x >= w || c.y >= h) return;
  uvec3 a = uvec3(texelFetch(albedo, ivec2(c), 0).rgb * 255.0 + 0.5);
  uvec3 m = uvec3(texelFetch(material, ivec2(c), 0).rgb * 255.0 + 0.5);
  uvec3 r = (a * m + 127u) / 255u;
  imageStore(outimg, ivec2(c), vec4(vec3(r) / 255.0, 1.0));
}
)GLSL"));
    unit = "Minst/s";
    work = n / 1e6;
    note = fmt("%u instances into a 4x MSAA G-buffer (2 colour + depth), %ux%u, blit resolve, compute lighting", n, W, H);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    gl.BindFramebuffer(GL_FRAMEBUFFER, fms);
    gl.Viewport(0, 0, (GLsizei)W, (GLsizei)H);
    const float cc[4] = {0, 0, 0, 1};
    const float one = 1.0f;
    gl.ClearNamedFramebufferfv(fms, GL_COLOR, 0, cc);
    gl.ClearNamedFramebufferfv(fms, GL_COLOR, 1, cc);
    gl.ClearNamedFramebufferfv(fms, GL_DEPTH, 0, &one);
    gl.Enable(GL_DEPTH_TEST);
    gl.DepthFunc(GL_LESS);
    gl.DepthMask(GL_TRUE);
    gl.BindVertexArray(vao);
    gl.UseProgram(pgbuf);
    gl.ProgramUniform2f(pgbuf, 0, (float)W, (float)H);
    gl.DrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, (GLsizei)n);
    gl.NamedFramebufferReadBuffer(fms, GL_COLOR_ATTACHMENT0);
    gl.BlitNamedFramebuffer(fms, fa, 0, 0, (GLint)W, (GLint)H, 0, 0, (GLint)W, (GLint)H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    gl.NamedFramebufferReadBuffer(fms, GL_COLOR_ATTACHMENT1);
    gl.BlitNamedFramebuffer(fms, fm, 0, 0, (GLint)W, (GLint)H, 0, 0, (GLint)W, (GLint)H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    gl.Disable(GL_DEPTH_TEST);
    gl.BindTextureUnit(0, alb.id);
    gl.BindTextureUnit(1, mat.id);
    gl.BindImageTexture(2, out.id, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8);
    c.u1(plight, 0, W);
    c.u1(plight, 1, H);
    c.dispatch(plight, div_up(W, 16), div_up(H, 16));
    f.end();
  }
  void validate(Ctx& c) override {
    gl.MemoryBarrier(GL_ALL_BARRIER_BITS);
    std::vector<u32> got((size_t)W * H);
    c.download(out, GL_RGBA, GL_UNSIGNED_BYTE, got.data(), got.size() * 4);
    Canvas ca(W, H), cm(W, H);
    for (auto& r : v) {
      paint(ca, r, r.color);
      cm.rect((i32)r.x, (i32)r.y, (i32)r.w, (i32)r.h, r.z, r.aux, true);
    }
    std::vector<u32> want((size_t)W * H);
    for (size_t k = 0; k < want.size(); k++) {
      u32 px[3];
      for (int ch = 0; ch < 3; ch++) px[ch] = ((((ca.color[k] >> (8 * ch)) & 255) * ((cm.color[k] >> (8 * ch)) & 255)) + 127) / 255;
      want[k] = rgba8(px[0], px[1], px[2], 255);
    }
    compare_image("deferred lighting", got.data(), want.data(), W, H);
  }
};
BENCH(GfxDeferred, "gfx_deferred_msaa", 'B', "G-buffer pass with 4x MSAA resolve (glBlitFramebuffer), then compute lighting")

// ---------------------------------------------------------------------------------------------------------------
// shadow map pass (depth only) and a pass that looks every pixel up with a comparison sampler (sampler2DShadow)
struct GfxShadow : Bench {
  u32 W = 1024, H = 1024, n = 0;
  Tex sm, color;
  GLuint fsm = 0, fview = 0, pdepth = 0, pview = 0, vao = 0, vao0 = 0;
  Buf ibuf;
  std::vector<Inst> v;
  static float level_z(u32 l) { return ((float)l + 0.5f) / 256.0f; }
  void setup(Ctx& c) override {
    n = (u32)std::min<u64>(scaled(c, 60000, 1000), 2000000);
    v = make_insts(n, W, H, 6, 30, 47);
    Rng rng(48);
    for (auto& r : v) r.z = level_z(rng.below(256));   // 256 depth levels (ties: the first rectangle drawn wins, as in the painter)
    sm = c.tex2d(GL_DEPTH_COMPONENT32F, (int)W, (int)H);
    gl.TextureParameteri(sm.id, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
    gl.TextureParameteri(sm.id, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
    color = c.tex2d(GL_RGBA8, (int)W, (int)H);
    fsm = c.framebuffer({{GL_DEPTH_ATTACHMENT, &sm}});
    fview = c.framebuffer({{GL_COLOR_ATTACHMENT0, &color}});
    ibuf = c.buffer_of(v);
    vao = inst_vao(c, ibuf, 1);
    vao0 = empty_vao(c);
    pdepth = c.program({{GL_VERTEX_SHADER, src(VS_INST)}, {GL_FRAGMENT_SHADER, src("void main() {}\n")}});
    pview = c.program({{GL_VERTEX_SHADER, src(R"GLSL(
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
)GLSL")}, {GL_FRAGMENT_SHADER, src(R"GLSL(
layout(binding = 0) uniform sampler2DShadow shadow;
layout(location = 0) out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  float ref = (float((p.x * 7 + p.y * 3) % 257) + 0.5) / 257.0;
  float lit = texture(shadow, vec3((vec2(p) + 0.5) / vec2(textureSize(shadow, 0)), ref));
  o = vec4(vec3(mix(64.0, 255.0, lit) / 255.0), 1.0);
}
)GLSL")}});
    unit = "Minst/s";
    work = n / 1e6;
    note = fmt("%u instances into a %ux%u depth map, then %ux%u comparison lookups", n, W, H, W, H);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    const float one = 1.0f;
    const float cc[4] = {0, 0, 0, 1};
    // pass 1: the shadow map
    gl.BindFramebuffer(GL_FRAMEBUFFER, fsm);
    gl.Viewport(0, 0, (GLsizei)W, (GLsizei)H);
    gl.ClearNamedFramebufferfv(fsm, GL_DEPTH, 0, &one);
    gl.Enable(GL_DEPTH_TEST);
    gl.DepthFunc(GL_LESS);
    gl.DepthMask(GL_TRUE);
    gl.BindVertexArray(vao);
    gl.UseProgram(pdepth);
    gl.ProgramUniform2f(pdepth, 0, (float)W, (float)H);
    gl.DrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, (GLsizei)n);
    // pass 2: a full screen triangle looks each pixel up in the map
    gl.BindFramebuffer(GL_FRAMEBUFFER, fview);
    gl.ClearNamedFramebufferfv(fview, GL_COLOR, 0, cc);
    gl.Disable(GL_DEPTH_TEST);
    gl.BindTextureUnit(0, sm.id);
    gl.BindVertexArray(vao0);
    gl.UseProgram(pview);
    gl.DrawArrays(GL_TRIANGLES, 0, 3);
    f.end();
  }
  void validate(Ctx& c) override {
    std::vector<u32> got((size_t)W * H);
    c.download(color, GL_RGBA, GL_UNSIGNED_BYTE, got.data(), got.size() * 4);
    Canvas cv(W, H);
    for (auto& r : v) cv.rect((i32)r.x, (i32)r.y, (i32)r.w, (i32)r.h, r.z, 0, true);
    std::vector<u32> want((size_t)W * H);
    for (u32 y = 0; y < H; y++)
      for (u32 x = 0; x < W; x++) {
        double ref = (double)((x * 7 + y * 3) % 257) + 0.5;
        ref /= 257.0;
        bool lit = ref <= (double)cv.depth[(size_t)y * W + x];
        u32 b = lit ? 255 : 64;
        want[(size_t)y * W + x] = rgba8(b, b, b, 255);
      }
    compare_image("shadow lookup", got.data(), want.data(), W, H);
  }
};
BENCH(GfxShadow, "gfx_shadow", 'B', "shadow map pass + comparison sampler (sampler2DShadow) pass")

// ---------------------------------------------------------------------------------------------------------------
// GPU driven: a compute shader culls the objects and writes indirect draw commands; one multi-draw (with or without a GPU count) draws them
struct GfxDriven : SceneBench {
  bool counted;
  explicit GfxDriven(bool counted) : counted(counted) {}
  Buf objs, cmds, count;
  GLuint cull = 0, vao0 = 0, ebo = 0;
  static bool culled(u32 i) { return (((i * 2654435761u) >> 13) & 3u) == 0; }
  std::vector<u32> expect() override {
    Canvas cv(W, H);
    for (u32 i = 0; i < n; i++)
      if (!culled(i)) paint(cv, v[i], v[i].color);
    return cv.color;
  }
  void setup(Ctx& c) override {
    what = "GPU driven scene";
    if (counted) {
      c.require_ext("GL_ARB_indirect_parameters");
      NEED(gl.MultiDrawElementsIndirectCountARB);
    } else {
      c.require_ext("GL_ARB_multi_draw_indirect");
    }
    make_scene(c, 100000, 1000, 0, 53, 1, 2000000);
    objs = ibuf;
    cmds = c.buffer((u64)n * 20);
    count = c.buffer(16);
    const u32 idx[6] = {0, 1, 2, 2, 1, 3};
    ebo = c.buffer(sizeof idx, idx).id;
    vao0 = empty_vao(c);
    gl.VertexArrayElementBuffer(vao0, ebo);
    std::string cull_src = counted ? R"GLSL(
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer Objs { uvec4 objs[]; };
layout(std430, binding = 1) writeonly buffer Cmds { uint cmds[]; };
layout(std430, binding = 2) buffer Count { uint count; };
layout(location = 0) uniform uint n;
void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i >= n) return;
  if ((((i * 2654435761u) >> 13) & 3u) == 0u) return;
  uint k = atomicAdd(count, 1u);
  cmds[k * 5u + 0u] = 6u;
  cmds[k * 5u + 1u] = 1u;
  cmds[k * 5u + 2u] = 0u;
  cmds[k * 5u + 3u] = 0u;
  cmds[k * 5u + 4u] = i;
}
)GLSL"
                                  : R"GLSL(
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer Objs { uvec4 objs[]; };
layout(std430, binding = 1) writeonly buffer Cmds { uint cmds[]; };
layout(location = 0) uniform uint n;
void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i >= n) return;
  bool cull = (((i * 2654435761u) >> 13) & 3u) == 0u;
  cmds[i * 5u + 0u] = cull ? 0u : 6u;
  cmds[i * 5u + 1u] = cull ? 0u : 1u;
  cmds[i * 5u + 2u] = 0u;
  cmds[i * 5u + 3u] = 0u;
  cmds[i * 5u + 4u] = cull ? 0u : i;
}
)GLSL";
    cull = c.compute(src(cull_src));
    prog = c.program({{GL_VERTEX_SHADER, src(R"GLSL(
struct Obj { vec4 rect; float z; uint color; uint aux; uint pad; };
layout(std430, binding = 0) readonly buffer Objs { Obj objs[]; };
layout(location = 0) uniform vec2 size;
layout(location = 0) flat out uint vcolor;
void main() {
  Obj o = objs[gl_BaseInstance];
  vec2 c = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1));
  vec2 px = o.rect.xy + c * o.rect.zw;
  gl_Position = vec4(px.x * 2.0 / size.x - 1.0, px.y * 2.0 / size.y - 1.0, o.z * 2.0 - 1.0, 1.0);
  vcolor = o.color;
}
)GLSL")}, {GL_FRAGMENT_SHADER, src(FS_FLAT)}});
    unit = "Mdraw/s";
    work = n / 1e6;   // objects submitted to the culling pass
    note = fmt("%u objects, compute culling (3/4 survive) -> %s, %ux%u", n, counted ? "glMultiDrawElementsIndirectCountARB" : "glMultiDrawElementsIndirect", W, H);
  }
  void draw(Ctx& c) override {
    c.zero(count);
    gl.UseProgram(cull);
    c.ssbo(0, objs);
    c.ssbo(1, cmds);
    c.ssbo(2, count);
    c.u1(cull, 0, n);
    gl.DispatchCompute(div_up(n, 256), 1, 1);
    gl.MemoryBarrier(GL_COMMAND_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
    gl.BindVertexArray(vao0);
    gl.UseProgram(prog);
    gl.ProgramUniform2f(prog, 0, (float)W, (float)H);
    c.ssbo(0, objs);
    gl.BindBuffer(GL_DRAW_INDIRECT_BUFFER, cmds.id);
    if (counted) {
      gl.BindBuffer(GL_PARAMETER_BUFFER, count.id);
      gl.MultiDrawElementsIndirectCountARB(GL_TRIANGLES, GL_UNSIGNED_INT, nullptr, 0, (GLsizei)n, 20);
    } else {
      gl.MultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_INT, nullptr, (GLsizei)n, 20);
    }
  }
};
struct GfxDrivenCount : GfxDriven { GfxDrivenCount() : GfxDriven(true) {} };
struct GfxDrivenPlain : GfxDriven { GfxDrivenPlain() : GfxDriven(false) {} };
BENCH(GfxDrivenCount, "gfx_gpu_driven", 'B', "compute culling + glMultiDrawElementsIndirectCountARB")
BENCH(GfxDrivenPlain, "gfx_gpu_driven_nocount", 'B', "compute culling + glMultiDrawElementsIndirect (culled draws are empty)")

// ---------------------------------------------------------------------------------------------------------------
// mesh shaders (GL_EXT_mesh_shader): a workgroup of 64 threads draws 16 rectangles; the task variant culls groups of 16
static const char* const MESH_BODY = R"GLSL(
layout(local_size_x = 64) in;
layout(triangles, max_vertices = 64, max_primitives = 32) out;
struct Obj { vec4 rect; float z; uint color; uint aux; uint pad; };
layout(std430, binding = 0) readonly buffer Objs { Obj objs[]; };
layout(location = 0) uniform vec2 size;
layout(location = 0) flat out uint vcolor[];
void main() {
  uint t = gl_LocalInvocationID.x;
  uint q = t >> 2, corner = t & 3u;
  uint base = GROUP_INDEX * 16u;
  SetMeshOutputsEXT(64u, 32u);
  Obj o = objs[base + q];
  vec2 c = vec2(float(corner & 1u), float(corner >> 1));
  vec2 px = o.rect.xy + c * o.rect.zw;
  gl_MeshVerticesEXT[t].gl_Position = vec4(px.x * 2.0 / size.x - 1.0, px.y * 2.0 / size.y - 1.0, o.z * 2.0 - 1.0, 1.0);
  vcolor[t] = o.color;
  if (t < 32u) {
    uint v0 = (t >> 1) * 4u;
    gl_PrimitiveTriangleIndicesEXT[t] = (t & 1u) == 0u ? uvec3(v0, v0 + 1u, v0 + 2u) : uvec3(v0 + 2u, v0 + 1u, v0 + 3u);
  }
}
)GLSL";

struct GfxMesh : SceneBench {
  bool task;
  explicit GfxMesh(bool task) : task(task) {}
  GLuint vao0 = 0;
  static bool group_culled(u32 g) { return (((g * 2654435761u) >> 13) & 3u) == 0; }
  std::vector<u32> expect() override {
    Canvas cv(W, H);
    for (u32 i = 0; i < n; i++)
      if (!task || !group_culled(i / 16)) paint(cv, v[i], v[i].color);
    return cv.color;
  }
  void setup(Ctx& c) override {
    what = "mesh shader scene";
    c.require_ext("GL_EXT_mesh_shader");
    NEED(gl.DrawMeshTasksEXT);
    // Mesa's radeonsi lists GL_EXT_mesh_shader, but on the Phoenix iGPU (Radeon 780M, Mesa 26.0.8, kernel 7.0) every mesh draw, even a
    // one triangle shader, ends in "amdgpu: The CS has cancelled because the context is lost" and a GPU reset. GLBENCH_FORCE_MESH=1 tries anyway.
    if (c.renderer.find("radeonsi") != std::string::npos && !getenv("GLBENCH_FORCE_MESH"))
      throw Unsupported("Mesa radeonsi: a mesh shader draw loses the context on this GPU (GLBENCH_FORCE_MESH=1 tries anyway)");
    make_scene(c, 100000, 1600, 0, task ? 61 : 59, 16, 1000000);
    vao0 = empty_vao(c);

    std::string ms = "#version 460 core\n#extension GL_EXT_mesh_shader : require\n";
    if (task) ms += "struct Payload { uint group; };\ntaskPayloadSharedEXT Payload payload;\n#define GROUP_INDEX payload.group\n";
    else ms += "#define GROUP_INDEX gl_WorkGroupID.x\n";
    ms += MESH_BODY;
    std::string ts = R"GLSL(#version 460 core
#extension GL_EXT_mesh_shader : require
// one task workgroup per group of 16 rectangles: culls three quarters of the groups, forwards the others to one mesh workgroup
layout(local_size_x = 1) in;
struct Payload { uint group; };
taskPayloadSharedEXT Payload payload;
void main() {
  uint g = gl_WorkGroupID.x;
  payload.group = g;
  EmitMeshTasksEXT((((g * 2654435761u) >> 13) & 3u) != 0u ? 1u : 0u, 1u, 1u);
}
)GLSL";
    if (task) prog = c.program({{0x955A /* GL_TASK_SHADER_EXT */, ts}, {0x9559 /* GL_MESH_SHADER_EXT */, ms}, {GL_FRAGMENT_SHADER, src(FS_FLAT)}});
    else prog = c.program({{0x9559, ms}, {GL_FRAGMENT_SHADER, src(FS_FLAT)}});
    unit = "Minst/s";
    work = n / 1e6;
    note = fmt("%u rectangles in %u mesh workgroups of 64 threads%s, %ux%u", n, n / 16, task ? ", task shader culls 1/4 of the groups" : "", W, H);
  }
  void draw(Ctx& c) override {
    gl.BindVertexArray(vao0);
    gl.UseProgram(prog);
    gl.ProgramUniform2f(prog, 0, (float)W, (float)H);
    c.ssbo(0, ibuf);
    gl.DrawMeshTasksEXT(n / 16, 1, 1);
  }
};
struct GfxMeshOnly : GfxMesh { GfxMeshOnly() : GfxMesh(false) {} };
struct GfxMeshTask : GfxMesh { GfxMeshTask() : GfxMesh(true) {} };
BENCH(GfxMeshOnly, "gfx_mesh", 'B', "mesh shader rectangles (GL_EXT_mesh_shader, glDrawMeshTasksEXT)")
BENCH(GfxMeshTask, "gfx_mesh_task", 'B', "task + mesh shader rectangles with task culling")

// ---------------------------------------------------------------------------------------------------------------
// multiview (GL_OVR_multiview2): one draw into 4 layers of an array texture
struct GfxMultiview : Bench {
  u32 W = 1024, H = 1024, n = 0;
  static const u32 VIEWS = 4;
  Tex color, depth;
  GLuint fbo = 0, prog = 0, vao = 0;
  Buf ibuf;
  std::vector<Inst> v;
  void setup(Ctx& c) override {
    c.require_ext("GL_OVR_multiview2");
    NEED(gl.NamedFramebufferTextureMultiviewOVR);
    n = (u32)std::min<u64>(scaled(c, 60000, 1000), 1000000);
    v = make_insts(n, W, H, 6, 30, 67, 0, 5 * (VIEWS - 1));
    color = c.tex_array(GL_RGBA8, (int)W, (int)H, (int)VIEWS);
    depth = c.tex_array(GL_DEPTH_COMPONENT32F, (int)W, (int)H, (int)VIEWS);
    gl.CreateFramebuffers(1, &fbo);
    c.cleanup.push_back([this] { GLuint f = fbo; gl.DeleteFramebuffers(1, &f); });
    gl.NamedFramebufferTextureMultiviewOVR(fbo, GL_COLOR_ATTACHMENT0, color.id, 0, 0, (GLsizei)VIEWS);
    gl.NamedFramebufferTextureMultiviewOVR(fbo, GL_DEPTH_ATTACHMENT, depth.id, 0, 0, (GLsizei)VIEWS);
    GLenum st = gl.CheckNamedFramebufferStatus(fbo, GL_FRAMEBUFFER);
    CHECK(st == GL_FRAMEBUFFER_COMPLETE, "the multiview framebuffer is incomplete (0x%04x)", st);
    ibuf = c.buffer_of(v);
    vao = inst_vao(c, ibuf, 1);
    prog = c.program({{GL_VERTEX_SHADER, src(R"GLSL(
#extension GL_OVR_multiview2 : require
// as the instanced scene for 4 views: view v moves the rectangle 5v pixels right and adds 64v to the red channel
layout(num_views = 4) in;
layout(location = 0) in vec4 rect;
layout(location = 1) in float z;
layout(location = 2) in uint color;
layout(location = 0) uniform vec2 size;
layout(location = 0) flat out uint vcolor;
void main() {
  vec2 c = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1));
  vec2 px = rect.xy + c * rect.zw + vec2(5.0 * float(gl_ViewID_OVR), 0.0);
  gl_Position = vec4(px.x * 2.0 / size.x - 1.0, px.y * 2.0 / size.y - 1.0, z * 2.0 - 1.0, 1.0);
  vcolor = (color & 0xFFFFFF00u) | ((color + 64u * gl_ViewID_OVR) & 255u);
}
)GLSL")}, {GL_FRAGMENT_SHADER, src(FS_FLAT)}});
    unit = "Minst/s";
    work = n * (double)VIEWS / 1e6;
    note = fmt("%u instances into %u layers with one draw, %ux%u", n, VIEWS, W, H);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    gl.BindFramebuffer(GL_FRAMEBUFFER, fbo);
    gl.Viewport(0, 0, (GLsizei)W, (GLsizei)H);
    const float cc[4] = {0, 0, 0, 1};
    const float one = 1.0f;
    gl.ClearNamedFramebufferfv(fbo, GL_COLOR, 0, cc);
    gl.ClearNamedFramebufferfv(fbo, GL_DEPTH, 0, &one);
    gl.Enable(GL_DEPTH_TEST);
    gl.DepthFunc(GL_LESS);
    gl.DepthMask(GL_TRUE);
    gl.BindVertexArray(vao);
    gl.UseProgram(prog);
    gl.ProgramUniform2f(prog, 0, (float)W, (float)H);
    gl.DrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, (GLsizei)n);
    f.end();
  }
  void validate(Ctx& c) override {
    for (u32 view = 0; view < VIEWS; view++) {
      std::vector<u32> got((size_t)W * H);
      c.download(color, GL_RGBA, GL_UNSIGNED_BYTE, got.data(), got.size() * 4, (int)view);
      Canvas cv(W, H);
      for (auto& r : v) paint(cv, r, (r.color & 0xFFFFFF00u) | ((r.color + 64u * view) & 255u), (i32)(5 * view));
      compare_image(fmt("multiview layer %u", view).c_str(), got.data(), cv.color.data(), W, H);
    }
  }
};
BENCH(GfxMultiview, "gfx_multiview", 'B', "multiview: one draw into 4 layers (GL_OVR_multiview2)")

// ---------------------------------------------------------------------------------------------------------------
// tessellation: each rectangle is a patch of one vertex; the tessellator makes a 4x4 grid of quads (32 triangles)
static const char* const VS_PASS = R"GLSL(
layout(location = 0) in vec4 rect;
layout(location = 1) in float z;
layout(location = 2) in uint color;
layout(location = 0) out vec4 v_rect;
layout(location = 1) out float v_z;
layout(location = 2) flat out uint v_color;
void main() {
  v_rect = rect;
  v_z = z;
  v_color = color;
  gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
}
)GLSL";

struct GfxTess : SceneBench {
  GLuint vao = 0;
  void setup(Ctx& c) override {
    what = "tessellated scene";
    c.require_ext("GL_ARB_tessellation_shader");
    make_scene(c, 20000, 500, 0, 71, 1, 200000);
    vao = inst_vao(c, ibuf, 0);
    prog = c.program({{GL_VERTEX_SHADER, src(VS_PASS)},
                      {GL_TESS_CONTROL_SHADER, src(R"GLSL(
layout(vertices = 1) out;
layout(location = 0) in vec4 v_rect[];
layout(location = 1) in float v_z[];
layout(location = 2) flat in uint v_color[];
layout(location = 0) patch out vec4 t_rect;
layout(location = 1) patch out float t_z;
layout(location = 2) patch out uint t_color;
void main() {
  t_rect = v_rect[0];
  t_z = v_z[0];
  t_color = v_color[0];
  gl_TessLevelOuter[0] = 4.0;
  gl_TessLevelOuter[1] = 4.0;
  gl_TessLevelOuter[2] = 4.0;
  gl_TessLevelOuter[3] = 4.0;
  gl_TessLevelInner[0] = 4.0;
  gl_TessLevelInner[1] = 4.0;
}
)GLSL")},
                      {GL_TESS_EVALUATION_SHADER, src(R"GLSL(
layout(quads, equal_spacing, ccw) in;
layout(location = 0) patch in vec4 t_rect;
layout(location = 1) patch in float t_z;
layout(location = 2) patch in uint t_color;
layout(location = 0) uniform vec2 size;
layout(location = 0) flat out uint vcolor;
layout(location = 1) flat out uint vaux;
void main() {
  vec2 px = t_rect.xy + gl_TessCoord.xy * t_rect.zw;
  gl_Position = vec4(px.x * 2.0 / size.x - 1.0, px.y * 2.0 / size.y - 1.0, t_z * 2.0 - 1.0, 1.0);
  vcolor = t_color;
  vaux = 0u;
}
)GLSL")},
                      {GL_FRAGMENT_SHADER, src(FS_FLAT)}});
    unit = "Mpatch/s";
    work = n / 1e6;
    note = fmt("%u quad patches, tessellation level 4x4 (%u triangles), %ux%u", n, n * 32, W, H);
  }
  void draw(Ctx&) override {
    gl.BindVertexArray(vao);
    gl.UseProgram(prog);
    gl.ProgramUniform2f(prog, 0, (float)W, (float)H);
    gl.PatchParameteri(GL_PATCH_VERTICES, 1);
    gl.DrawArrays(GL_PATCHES, 0, (GLsizei)n);
  }
};
BENCH(GfxTess, "gfx_tessellation", 'B', "tessellation: quad patches with a 4x4 tessellation level")

struct GfxGeom : SceneBench {
  GLuint vao = 0;
  void setup(Ctx& c) override {
    what = "geometry shader scene";
    make_scene(c, 100000, 1000, 0, 73, 1, 2000000);
    vao = inst_vao(c, ibuf, 0);
    prog = c.program({{GL_VERTEX_SHADER, src(VS_PASS)},
                      {GL_GEOMETRY_SHADER, src(R"GLSL(
layout(points) in;
layout(triangle_strip, max_vertices = 4) out;
layout(location = 0) in vec4 v_rect[];
layout(location = 1) in float v_z[];
layout(location = 2) flat in uint v_color[];
layout(location = 0) uniform vec2 size;
layout(location = 0) flat out uint vcolor;
layout(location = 1) flat out uint vaux;
void main() {
  for (int i = 0; i < 4; i++) {
    vec2 c = vec2(float(i & 1), float((i >> 1) & 1));
    vec2 px = v_rect[0].xy + c * v_rect[0].zw;
    gl_Position = vec4(px.x * 2.0 / size.x - 1.0, px.y * 2.0 / size.y - 1.0, v_z[0] * 2.0 - 1.0, 1.0);
    vcolor = v_color[0];
    vaux = 0u;
    EmitVertex();
  }
  EndPrimitive();
}
)GLSL")},
                      {GL_FRAGMENT_SHADER, src(FS_FLAT)}});
    unit = "Mprim/s";
    work = n / 1e6;
    note = fmt("%u points expanded to rectangles by a geometry shader, %ux%u", n, W, H);
  }
  void draw(Ctx&) override {
    gl.BindVertexArray(vao);
    gl.UseProgram(prog);
    gl.ProgramUniform2f(prog, 0, (float)W, (float)H);
    gl.DrawArrays(GL_POINTS, 0, (GLsizei)n);
  }
};
BENCH(GfxGeom, "gfx_geometry", 'B', "geometry shader expanding points to rectangles")

// ---------------------------------------------------------------------------------------------------------------
// transform feedback: a vertex shader's outputs captured into a buffer (rasterizer discard)
struct GfxXfb : Bench {
  GLuint prog = 0, vao = 0, tf = 0, dfbo = 0;
  Tex dummy;
  Buf in, out;
  u32 n = 0;
  std::vector<float> data;
  void setup(Ctx& c) override {
    c.require_ext("GL_ARB_enhanced_layouts");
    NEED(gl.CreateTransformFeedbacks, gl.TransformFeedbackBufferBase, gl.BeginTransformFeedback, gl.EndTransformFeedback);
    n = (u32)std::min<u64>(scaled(c, 1 << 21, 4096), 1 << 23);
    data.resize((size_t)n * 4);
    for (size_t i = 0; i < data.size(); i++) data[i] = (float)(i % 1021);
    in = c.buffer_of(data);
    out = c.buffer((u64)n * 16);
    prog = c.program({{GL_VERTEX_SHADER, src(R"GLSL(
layout(location = 0) in vec4 a;
layout(xfb_buffer = 0, xfb_offset = 0, xfb_stride = 16, location = 0) out vec4 o;
void main() {
  o = vec4(a.x * 2.0 + 1.0, a.y + float(gl_VertexID & 255), a.z - a.x, a.w * 0.5);
  gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
}
)GLSL")}});
    gl.CreateVertexArrays(1, &vao);
    c.cleanup.push_back([this] { GLuint v = vao; gl.DeleteVertexArrays(1, &v); });
    gl.VertexArrayVertexBuffer(vao, 0, in.id, 0, 16);
    gl.VertexArrayAttribFormat(vao, 0, 4, GL_FLOAT, GL_FALSE, 0);
    gl.VertexArrayAttribBinding(vao, 0, 0);
    gl.EnableVertexArrayAttrib(vao, 0);
    gl.CreateTransformFeedbacks(1, &tf);
    c.cleanup.push_back([this] { GLuint t = tf; gl.DeleteTransformFeedbacks(1, &t); });
    gl.TransformFeedbackBufferBase(tf, 0, out.id);
    dummy = c.tex2d(GL_RGBA8, 1, 1);   // a context without a surface has no complete default framebuffer to draw into
    dfbo = c.framebuffer({{GL_COLOR_ATTACHMENT0, &dummy}});
    unit = "Mvert/s";
    work = n / 1e6;
    note = fmt("%u vertices captured (vec4 in, vec4 out) with rasterizer discard", n);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    gl.BindFramebuffer(GL_FRAMEBUFFER, dfbo);
    gl.Enable(GL_RASTERIZER_DISCARD);
    gl.BindVertexArray(vao);
    gl.UseProgram(prog);
    gl.BindTransformFeedback(GL_TRANSFORM_FEEDBACK, tf);
    gl.BeginTransformFeedback(GL_POINTS);
    gl.DrawArrays(GL_POINTS, 0, (GLsizei)n);
    gl.EndTransformFeedback();
    gl.BindTransformFeedback(GL_TRANSFORM_FEEDBACK, 0);
    gl.Disable(GL_RASTERIZER_DISCARD);
    f.end();
  }
  void validate(Ctx& c) override {
    auto got = c.download<float>(out, (size_t)n * 4);
    for (u32 i = 0; i < n; i++) {
      const float* a = &data[(size_t)i * 4];
      float want[4] = {a[0] * 2.0f + 1.0f, a[1] + (float)(i & 255), a[2] - a[0], a[3] * 0.5f};
      for (int k = 0; k < 4; k++) CHECK(got[(size_t)i * 4 + k] == want[k], "captured[%u].%d = %g, want %g", i, k, got[(size_t)i * 4 + k], want[k]);
    }
  }
};
BENCH(GfxXfb, "gfx_xfb", 'B', "transform feedback capture of a vertex shader (rasterizer discard)")

// ---------------------------------------------------------------------------------------------------------------
// per-draw data: one draw per object, the object's data in a uniform block range, in a storage buffer indexed by gl_BaseInstance,
// or in a storage buffer indexed by gl_DrawID with one glMultiDrawArraysIndirect (Mesa radeonsi's gl_DrawID is wrong in the
// non-indirect glMultiDrawArrays from about the 470th draw on, so the indirect form is the one that is checked)
struct GfxPerDraw : SceneBench {
  enum Mode { UboRange, SsboBaseInstance, MultiDrawId } mode;
  explicit GfxPerDraw(Mode m) : mode(m) {}
  GLuint vao0 = 0;
  Buf ubo;
  Buf cmdbuf;
  void setup(Ctx& c) override {
    what = "per draw data scene";
    make_scene(c, 20000, 500, 0, 79, 1, 200000);
    vao0 = empty_vao(c);
    const char* head = R"GLSL(
struct Obj { vec4 rect; float z; uint color; uint aux; uint pad; };
layout(location = 0) uniform vec2 size;
layout(location = 0) flat out uint vcolor;
layout(location = 1) flat out uint vaux;
)GLSL";
    std::string vs = head;
    if (mode == UboRange) vs += "layout(std140, binding = 0) uniform ObjBlock { Obj o; };\n#define OBJ o\n";
    else vs += "layout(std430, binding = 0) readonly buffer Objs { Obj objs[]; };\n#define OBJ objs[" + std::string(mode == SsboBaseInstance ? "gl_BaseInstance" : "gl_DrawID") + "]\n";
    vs += R"GLSL(
void main() {
  Obj ob = OBJ;
  vec2 c = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1));
  vec2 px = ob.rect.xy + c * ob.rect.zw;
  gl_Position = vec4(px.x * 2.0 / size.x - 1.0, px.y * 2.0 / size.y - 1.0, ob.z * 2.0 - 1.0, 1.0);
  vcolor = ob.color;
  vaux = ob.aux;
}
)GLSL";
    prog = c.program({{GL_VERTEX_SHADER, src(vs)}, {GL_FRAGMENT_SHADER, src(FS_FLAT)}});
    if (mode == UboRange) {
      std::vector<u8> bytes((size_t)n * 256, 0);
      for (u32 i = 0; i < n; i++) memcpy(&bytes[(size_t)i * 256], &v[i], sizeof(Inst));
      ubo = c.buffer(bytes.size(), bytes.data());
    }
    if (mode == MultiDrawId) {
      std::vector<u32> cmds;
      for (u32 i = 0; i < n; i++) cmds.insert(cmds.end(), {4u, 1u, 0u, 0u});   // DrawArraysIndirectCommand: count, instanceCount, first, baseInstance
      cmdbuf = c.buffer_of(cmds);
    }
    unit = "Mdraw/s";
    work = n / 1e6;
    const char* what_mode = mode == UboRange ? "glBindBufferRange of a uniform block + glDrawArrays" : mode == SsboBaseInstance ? "storage buffer indexed by gl_BaseInstance, glDrawArraysInstancedBaseInstance" : "storage buffer indexed by gl_DrawID, one glMultiDrawArraysIndirect";
    note = fmt("%u draws of one rectangle: %s", n, what_mode);
  }
  void draw(Ctx& c) override {
    gl.BindVertexArray(vao0);
    gl.UseProgram(prog);
    gl.ProgramUniform2f(prog, 0, (float)W, (float)H);
    if (mode == UboRange) {
      for (u32 i = 0; i < n; i++) {
        gl.BindBufferRange(GL_UNIFORM_BUFFER, 0, ubo.id, (GLintptr)i * 256, 256);
        gl.DrawArrays(GL_TRIANGLE_STRIP, 0, 4);
      }
    } else if (mode == SsboBaseInstance) {
      c.ssbo(0, ibuf);
      for (u32 i = 0; i < n; i++) gl.DrawArraysInstancedBaseInstance(GL_TRIANGLE_STRIP, 0, 4, 1, i);
    } else {
      c.ssbo(0, ibuf);
      gl.BindBuffer(GL_DRAW_INDIRECT_BUFFER, cmdbuf.id);
      gl.MultiDrawArraysIndirect(GL_TRIANGLE_STRIP, nullptr, (GLsizei)n, 16);
    }
  }
};
struct GfxUboRange : GfxPerDraw { GfxUboRange() : GfxPerDraw(UboRange) {} };
struct GfxSsboBase : GfxPerDraw { GfxSsboBase() : GfxPerDraw(SsboBaseInstance) {} };
struct GfxMultiDrawId : GfxPerDraw { GfxMultiDrawId() : GfxPerDraw(MultiDrawId) {} };
BENCH(GfxUboRange, "gfx_draw_ubo_range", 'B', "a draw per object, its data in a uniform block range (glBindBufferRange)")
BENCH(GfxSsboBase, "gfx_draw_ssbo_baseinstance", 'B', "a draw per object, its data in a storage buffer indexed by gl_BaseInstance")
BENCH(GfxMultiDrawId, "gfx_multidraw_drawid", 'B', "one glMultiDrawArraysIndirect, per-draw data in a storage buffer indexed by gl_DrawID")

// ---------------------------------------------------------------------------------------------------------------
// bindless textures (GL_ARB_bindless_texture) in the fragment shader: the instance's aux word picks one of 64 resident textures
struct GfxBindless : SceneBench {
  u32 ntex;   // a power of two
  explicit GfxBindless(u32 n) : ntex(n) {}
  GLuint vao = 0;
  Buf handles;
  std::vector<Tex> texs;
  static u32 texel(u32 t, u32 x, u32 y) { return rgba8((t * 37 + x * 3 + y * 5) & 255, (x * 9 + t) & 255, (y * 11 + t * 3) & 255, 255); }
  std::vector<u32> expect() override {
    Canvas cv(W, H, 0);
    for (u32 i = 0; i < n; i++) paint(cv, v[i], i + 1);
    std::vector<u32> out((size_t)W * H);
    for (u32 y = 0; y < H; y++)
      for (u32 x = 0; x < W; x++) {
        u32 id = cv.color[(size_t)y * W + x];
        out[(size_t)y * W + x] = id == 0 ? 0xFF000000u : texel(v[id - 1].aux & (ntex - 1u), x & 31u, y & 31u);
      }
    return out;
  }
  void setup(Ctx& c) override {
    what = "bindless scene";
    c.require_ext("GL_ARB_bindless_texture");
    NEED(gl.GetTextureHandleARB, gl.MakeTextureHandleResidentARB);
    make_scene(c, 60000, 1000, 0, 83, 1, 1000000);
    vao = inst_vao(c, ibuf, 1);
    std::vector<u64> hv;
    for (u32 t = 0; t < ntex; t++) {
      Tex tx = c.tex2d(GL_RGBA8, 32, 32);
      std::vector<u32> px(32 * 32);
      for (u32 y = 0; y < 32; y++)
        for (u32 x = 0; x < 32; x++) px[y * 32 + x] = texel(t, x, y);
      c.upload(tx, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
      texs.push_back(tx);
      u64 hd = gl.GetTextureHandleARB(tx.id);
      gl.MakeTextureHandleResidentARB(hd);
      hv.push_back(hd);
    }
    handles = c.buffer(hv.size() * 8, hv.data());
    std::string fs = R"GLSL(
#extension GL_ARB_bindless_texture : require
layout(std430, binding = 0) readonly buffer Handles { sampler2D tex[NTEX]; };
layout(location = 0) flat in uint vcolor;
layout(location = 1) flat in uint vaux;
layout(location = 0) out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy) & 31;
  o = texelFetch(tex[vaux & (NTEX - 1u)], p, 0);
}
)GLSL";
    for (size_t at; (at = fs.find("NTEX")) != std::string::npos;) fs.replace(at, 4, std::to_string(ntex) + "u");
    prog = c.program({{GL_VERTEX_SHADER, src(VS_INST)}, {GL_FRAGMENT_SHADER, src(fs)}});
    unit = "Minst/s";
    work = n / 1e6;
    note = fmt("%u instances, %u resident bindless textures of 32x32 picked per instance, %ux%u", n, ntex, W, H);
  }
  void draw(Ctx& c) override {
    gl.BindVertexArray(vao);
    gl.UseProgram(prog);
    gl.ProgramUniform2f(prog, 0, (float)W, (float)H);
    c.ssbo(0, handles);
    gl.DrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, (GLsizei)n);
  }
};
struct GfxBindless64 : GfxBindless { GfxBindless64() : GfxBindless(64) {} };
struct GfxBindless16 : GfxBindless { GfxBindless16() : GfxBindless(16) {} };
BENCH(GfxBindless64, "gfx_bindless", 'B', "bindless textures in the fragment shader, 64 resident (GL_ARB_bindless_texture)")
BENCH(GfxBindless16, "gfx_bindless_16", 'B', "bindless textures in the fragment shader, 16 resident (the most Twilight's dispatch tables hold per type and stage)")

// ---------------------------------------------------------------------------------------------------------------
// streaming through a persistently mapped buffer (GL_ARB_buffer_storage): a ring of three 4 MiB segments, written by the CPU,
// summed by a compute shader, a fence per segment
struct PersistentUpload : Bench {
  GLuint p = 0;
  Buf ring, result;
  u8* ptr = nullptr;
  static const u32 SEGS = 3, FRAMES = 8;
  u32 words = 0;
  std::vector<u32> table;
  u32 base_sum = 0;
  GLsync fences[SEGS] = {};
  void setup(Ctx& c) override {
    c.require_ext("GL_ARB_buffer_storage");
    NEED(gl.MapNamedBufferRange, gl.FenceSync, gl.ClientWaitSync);
    words = (u32)(mib_bytes(c, 4, 16) / 4);
    Rng rng(91);
    table.resize(words);
    for (auto& w : table) w = rng.next() * 2654435761u + rng.next();
    for (u32 w : table) base_sum += w;
    const GLbitfield flags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
    ring = c.buffer((u64)SEGS * words * 4, nullptr, flags);
    ptr = (u8*)gl.MapNamedBufferRange(ring.id, 0, (GLsizeiptr)ring.size, flags);
    CHECK(ptr != nullptr, "glMapNamedBufferRange (persistent, coherent) returned null");
    c.cleanup.push_back([this] { gl.UnmapNamedBuffer(ring.id); });
    result = c.buffer(FRAMES * 4 * 4);
    p = c.compute(src(R"GLSL(
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer In { uvec4 src[]; };
layout(std430, binding = 1) buffer Out { uint result[]; };
layout(location = 0) uniform uint n4;
layout(location = 1) uniform uint slot;
shared uint sh[256];
void main() {
  uint sum = 0u;
  uint stride = gl_NumWorkGroups.x * 256u;
  for (uint i = gl_GlobalInvocationID.x; i < n4; i += stride) {
    uvec4 v = src[i];
    sum += v.x + v.y + v.z + v.w;
  }
  sh[gl_LocalInvocationIndex] = sum;
  memoryBarrierShared();
  barrier();
  for (uint s = 128u; s > 0u; s >>= 1) {
    if (gl_LocalInvocationIndex < s) sh[gl_LocalInvocationIndex] += sh[gl_LocalInvocationIndex + s];
    memoryBarrierShared();
    barrier();
  }
  if (gl_LocalInvocationIndex == 0u) atomicAdd(result[slot], sh[0]);
}
)GLSL"));
    unit = "GB/s";
    work = (double)FRAMES * words * 4 / 1e9;
    note = fmt("%u frames x %.0f MiB written through a persistent coherent mapping (ring of %u), summed on the GPU", FRAMES, words * 4 / 1048576.0, SEGS);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    c.zero(result);
    for (u32 fr = 0; fr < FRAMES; fr++) {
      u32 seg = fr % SEGS;
      if (fences[seg]) {
        GLenum w = gl.ClientWaitSync(fences[seg], GL_SYNC_FLUSH_COMMANDS_BIT, 2000000000ull);
        CHECK(w == GL_ALREADY_SIGNALED || w == GL_CONDITION_SATISFIED, "glClientWaitSync on a segment fence returned 0x%04x", w);
        gl.DeleteSync(fences[seg]);
        fences[seg] = nullptr;
      }
      u32* dst = (u32*)(ptr + (size_t)seg * words * 4);
      memcpy(dst, table.data(), (size_t)words * 4);
      dst[0] = fr;
      gl.BindBufferRange(GL_SHADER_STORAGE_BUFFER, 0, ring.id, (GLintptr)seg * words * 4, (GLsizeiptr)words * 4);
      c.ssbo(1, result);
      c.u1(p, 0, words / 4);
      c.u1(p, 1, fr);
      c.dispatch(p, 256);
      fences[seg] = gl.FenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    }
    f.end();
    for (auto& fn : fences)
      if (fn) {
        gl.DeleteSync(fn);
        fn = nullptr;
      }
  }
  void validate(Ctx& c) override {
    auto got = c.download<u32>(result, FRAMES);
    for (u32 fr = 0; fr < FRAMES; fr++) {
      u32 want = base_sum - table[0] + fr;
      CHECK(got[fr] == want, "frame %u checksum = %08x, want %08x", fr, got[fr], want);
    }
  }
};
BENCH(PersistentUpload, "xfer_persistent", 'B', "streaming 4 MiB per frame through a persistently mapped coherent buffer + fences")

// ---------------------------------------------------------------------------------------------------------------
// texture upload and readback: through pixel buffer objects, and from / to client memory
struct XferTex : Bench {
  bool pbo;
  explicit XferTex(bool pbo) : pbo(pbo) {}
  Tex tex;
  Buf up, down;
  u32 W = 2048, H = 2048;
  std::vector<u8> data, got;
  void setup(Ctx& c) override {
    W = H = (u32)(16 * std::llround(2048.0 / 16.0 * std::sqrt(c.opt.scale)));
    W = H = std::max(W, 256u);
    Rng rng(97);
    data.resize((size_t)W * H * 4);
    for (size_t i = 0; i < data.size(); i += 4) {
      u32 r = rng.next();
      memcpy(&data[i], &r, 4);
    }
    got.assign(data.size(), 0);
    tex = c.tex2d(GL_RGBA8, (int)W, (int)H);
    if (pbo) {
      up = c.buffer(data.size(), data.data());
      down = c.buffer(data.size(), nullptr, GL_MAP_READ_BIT | GL_DYNAMIC_STORAGE_BIT);
    }
    unit = "GB/s";
    work = 2.0 * (double)data.size() / 1e9;
    note = fmt("%ux%u rgba8 (%.0f MiB) uploaded and read back %s", W, H, data.size() / 1048576.0, pbo ? "through PBOs" : "from / to client memory");
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s, false);
    if (pbo) {
      c.upload(up, data.data(), data.size());   // the CPU side of a streaming upload
      gl.BindBuffer(GL_PIXEL_UNPACK_BUFFER, up.id);
      gl.TextureSubImage2D(tex.id, 0, 0, 0, (GLsizei)W, (GLsizei)H, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
      gl.BindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
      gl.BindBuffer(GL_PIXEL_PACK_BUFFER, down.id);
      gl.GetTextureImage(tex.id, 0, GL_RGBA, GL_UNSIGNED_BYTE, (GLsizei)data.size(), nullptr);
      gl.BindBuffer(GL_PIXEL_PACK_BUFFER, 0);
      c.download(down, got.data(), got.size());   // the CPU reads the pixels back: part of the round trip
      f.end();
    } else {
      gl.TextureSubImage2D(tex.id, 0, 0, 0, (GLsizei)W, (GLsizei)H, GL_RGBA, GL_UNSIGNED_BYTE, data.data());
      gl.GetTextureImage(tex.id, 0, GL_RGBA, GL_UNSIGNED_BYTE, (GLsizei)got.size(), got.data());
      f.end();
    }
  }
  void validate(Ctx&) override {
    CHECK(memcmp(got.data(), data.data(), data.size()) == 0, "the texture read back differs from the data uploaded");
  }
};
struct XferTexPbo : XferTex { XferTexPbo() : XferTex(true) {} };
struct XferTexDirect : XferTex { XferTexDirect() : XferTex(false) {} };
BENCH(XferTexPbo, "xfer_tex_pbo", 'B', "texture upload + readback through pixel buffer objects")
BENCH(XferTexDirect, "xfer_tex_direct", 'B', "texture upload + readback from / to client memory")

// ---------------------------------------------------------------------------------------------------------------
// timer queries: a GL_TIME_ELAPSED query around each of many small draws, all results read after glFinish
struct TimerQueries : Bench {
  GLuint prog = 0, vao = 0, fbo = 0;
  Tex color;
  std::vector<GLuint> q;
  u32 n = 0;
  u64 total_ns = 0;
  u32 zeros = 0, unavailable = 0;
  void setup(Ctx& c) override {
    c.require_ext("GL_ARB_timer_query");
    n = (u32)scaled(c, 500, 50);
    q.resize(n);
    gl.GenQueries((GLsizei)n, q.data());
    c.cleanup.push_back([this] { gl.DeleteQueries((GLsizei)q.size(), q.data()); });
    color = c.tex2d(GL_RGBA8, 64, 64);
    fbo = c.framebuffer({{GL_COLOR_ATTACHMENT0, &color}});
    vao = empty_vao(c);
    prog = c.program({{GL_VERTEX_SHADER, src(R"GLSL(
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
)GLSL")}, {GL_FRAGMENT_SHADER, src(R"GLSL(
layout(location = 0) out vec4 o;
void main() { o = vec4(0.25, 0.5, 0.75, 1.0); }
)GLSL")}});
    unit = "Kquery/s";
    work = n / 1e3;
    note = fmt("%u GL_TIME_ELAPSED queries around one small draw each, results read back", n);
  }
  double iter_ms = 0;
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s, false);   // the GL_TIME_ELAPSED of the benchmark itself is the thing measured
    gl.BindFramebuffer(GL_FRAMEBUFFER, fbo);
    gl.Viewport(0, 0, 64, 64);
    gl.BindVertexArray(vao);
    gl.UseProgram(prog);
    for (u32 i = 0; i < n; i++) {
      gl.BeginQuery(GL_TIME_ELAPSED, q[i]);
      gl.DrawArrays(GL_TRIANGLES, 0, 3);
      gl.EndQuery(GL_TIME_ELAPSED);
    }
    total_ns = 0;
    zeros = unavailable = 0;
    for (u32 i = 0; i < n; i++) {   // reading the results is the other half of what this benchmark measures
      GLuint64 ns = 0;
      gl.GetQueryObjectui64v(q[i], GL_QUERY_RESULT, &ns);   // waits for the result
      GLuint avail = 0;
      gl.GetQueryObjectuiv(q[i], GL_QUERY_RESULT_AVAILABLE, &avail);
      if (!avail) unavailable++;
      if (ns == 0) zeros++;
      total_ns += ns;
    }
    iter_ms = ms_since(f.t0);
    f.end();
  }
  void validate(Ctx&) override {
    CHECK(unavailable == 0, "%u of %u query results were not available after glFinish", unavailable, n);
    CHECK(total_ns > 0, "every GL_TIME_ELAPSED query read back 0 ns (%u queries)", n);
    // the intervals of draws that run one after the other cannot add up to more than the time the whole iteration took
    CHECK(total_ns / 1e6 <= iter_ms * 1.25 + 2, "the queries add up to %.1f ms, the whole iteration took %.1f ms", total_ns / 1e6, iter_ms);
  }
};
BENCH(TimerQueries, "timer_queries", 'B', "GL_TIME_ELAPSED queries around many small draws")
