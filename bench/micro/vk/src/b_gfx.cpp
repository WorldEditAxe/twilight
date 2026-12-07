// B: graphics: instanced scene, deferred + MSAA, GPU driven indirect count, mesh and task shaders, shadow map pass, bindless
// textures, push descriptors, multiview. The scenes are pixel aligned rectangles with unique depths, so the image is
// reproduced exactly by a CPU painter (Canvas) and compared pixel for pixel.
#include "bench.h"

struct Inst {
  float x, y, w, h;
  float z;
  u32 color, aux, pad;
};
static_assert(sizeof(Inst) == 32, "instance layout");

static const VkFormat RGBA8 = VK_FORMAT_R8G8B8A8_UNORM;
static const VkFormat D32 = VK_FORMAT_D32_SFLOAT;

// n rectangles inside W x H (leaving `xmargin` pixels on the right), depths a shuffled permutation of (i+1)/zden
static std::vector<Inst> make_insts(u32 n, u32 W, u32 H, u32 wmin, u32 wmax, u64 seed, u32 zden = 0, u32 xmargin = 0) {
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

static void paint(Canvas& cv, const Inst& r, u32 value, i32 dx = 0) {
  cv.rect((i32)r.x + dx, (i32)r.y, (i32)r.w, (i32)r.h, r.z, value, true);
}

static void inst_input(GfxDesc& d, bool aux) {
  d.binds = {{0, 32, VK_VERTEX_INPUT_RATE_INSTANCE}};
  d.attrs = {{0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0}, {1, 0, VK_FORMAT_R32_SFLOAT, 16}, {2, 0, VK_FORMAT_R32_UINT, 20}};
  if (aux) d.attrs.push_back({3, 0, VK_FORMAT_R32_UINT, 24});
  d.topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
}

static Att color_att(const Img& i, float r = 0, float g = 0, float b = 0, float a = 1) {
  Att x;
  x.view = i.view;
  x.clear.color = {{r, g, b, a}};
  return x;
}
static Att depth_att(const Img& i) {
  Att x;
  x.view = i.view;
  x.clear.depthStencil = {1.0f, 0};
  x.store = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  return x;
}

static void read_color(Ctx& cx, const Img& im, VkImageLayout from, std::vector<u32>& out, u32 layer = 0) {
  out.resize((size_t)im.w * im.hgt);
  cx.download_image(im, from, out.data(), out.size() * 4, layer);
}

// ---------------------------------------------------------------------------------------------------------------
// gfx_instanced: one instanced draw of many small rectangles with depth test, dynamic rendering
struct GfxInstanced : Bench {
  u32 W = 1024, H = 1024, n = 0;
  Img color, depth;
  Buf ibuf;
  VkPipelineLayout layout{};
  VkPipeline pipe{};
  std::vector<Inst> v;
  void setup(Ctx& cx) override {
    REQUIRE(cx.caps.dynrender, "dynamicRendering not offered");
    n = (u32)std::min<u64>(scaled(cx, 100000, 1000), 4000000);
    v = make_insts(n, W, H, 6, 30, 41);
    color = cx.image(RGBA8, W, H, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    depth = cx.image(D32, W, H, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    ibuf = cx.buffer((u64)n * 32, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    cx.upload(ibuf, v);
    layout = cx.pipeline_layout({}, 8, VK_SHADER_STAGE_VERTEX_BIT);
    GfxDesc d;
    d.vs = "inst.vert";
    d.fs = "flat.frag";
    d.layout = layout;
    d.color_formats = {RGBA8};
    d.depth_format = D32;
    d.depth_test = d.depth_write = true;
    inst_input(d, false);
    pipe = cx.graphics(d);
    unit = "Minst/s";
    work = n / 1e6;
    note = fmt("%u instances (2 triangles each), %ux%u, depth test", n, W, H);
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    cx.image_barrier(f.cb, color, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    cx.image_barrier(f.cb, depth, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    Att ca = color_att(color), da = depth_att(depth);
    cx.begin_render(f.cb, W, H, {ca}, &da);
    cx.set_viewport(f.cb, W, H);
    vkCmdBindPipeline(f.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(f.cb, 0, 1, &ibuf.h, &off);
    float pc[2] = {(float)W, (float)H};
    vkCmdPushConstants(f.cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, pc);
    vkCmdDraw(f.cb, 4, n, 0, 0);
    vkCmdEndRendering(f.cb);
    f.run();
  }
  void validate(Ctx& cx) override {
    std::vector<u32> got;
    read_color(cx, color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, got);
    Canvas cv(W, H);
    for (auto& r : v) paint(cv, r, r.color);
    compare_image("instanced scene", got.data(), cv.color.data(), W, H);
  }
};
BENCH(GfxInstanced, "gfx_instanced", 'B', "instanced rectangles, depth test, dynamic rendering")

// ---------------------------------------------------------------------------------------------------------------
// gfx_deferred_msaa: G-buffer pass (2 colour targets + depth, 4x MSAA, resolved in the pass), then a compute lighting pass
struct GfxDeferred : Bench {
  u32 W = 1024, H = 1024, n = 0;
  Img amsaa, mmsaa, dmsaa, alb, mat, out;
  Buf ibuf;
  VkPipelineLayout layout{};
  VkPipeline pipe{};
  Pipe light;
  VkDescriptorSet set{};
  std::vector<Inst> v;
  void setup(Ctx& cx) override {
    REQUIRE(cx.caps.dynrender, "dynamicRendering not offered");
    const auto& L = cx.props.limits;
    REQUIRE((L.framebufferColorSampleCounts & VK_SAMPLE_COUNT_4_BIT) && (L.framebufferDepthSampleCounts & VK_SAMPLE_COUNT_4_BIT),
            "4x multisampled framebuffers not offered");
    n = (u32)std::min<u64>(scaled(cx, 50000, 1000), 2000000);
    v = make_insts(n, W, H, 6, 30, 43);
    const VkSampleCountFlagBits S4 = VK_SAMPLE_COUNT_4_BIT;
    amsaa = cx.image(RGBA8, W, H, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 1, 1, S4);
    mmsaa = cx.image(RGBA8, W, H, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 1, 1, S4);
    dmsaa = cx.image(D32, W, H, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 1, 1, S4);
    alb = cx.image(RGBA8, W, H, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    mat = cx.image(RGBA8, W, H, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    out = cx.image(RGBA8, W, H, VK_IMAGE_USAGE_STORAGE_BIT);
    ibuf = cx.buffer((u64)n * 32, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    cx.upload(ibuf, v);
    layout = cx.pipeline_layout({}, 8, VK_SHADER_STAGE_VERTEX_BIT);
    GfxDesc d;
    d.vs = "inst_aux.vert";
    d.fs = "gbuf.frag";
    d.layout = layout;
    d.color_formats = {RGBA8, RGBA8};
    d.depth_format = D32;
    d.samples = S4;
    d.depth_test = d.depth_write = true;
    inst_input(d, true);
    pipe = cx.graphics(d);
    const VkDescriptorType SI = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, ST = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    light = cx.compute("light.comp", {SI, SI, ST}, 8);
    set = cx.make_set(light, {{0, SI, VK_NULL_HANDLE, 0, VK_WHOLE_SIZE, alb.view, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                              {1, SI, VK_NULL_HANDLE, 0, VK_WHOLE_SIZE, mat.view, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                              {2, ST, VK_NULL_HANDLE, 0, VK_WHOLE_SIZE, out.view, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL}});
    unit = "Minst/s";
    work = n / 1e6;
    note = fmt("%u instances, 2 targets + depth, 4x MSAA resolved in the pass, compute lighting, %ux%u", n, W, H);
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    for (const Img* im : {&amsaa, &mmsaa, &alb, &mat}) cx.image_barrier(f.cb, *im, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    cx.image_barrier(f.cb, dmsaa, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    Att a = color_att(amsaa), m = color_att(mmsaa, 0, 0, 0, 0), da = depth_att(dmsaa);
    a.resolve = alb.view;
    a.store = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    m.resolve = mat.view;
    m.store = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    cx.begin_render(f.cb, W, H, {a, m}, &da);
    cx.set_viewport(f.cb, W, H);
    vkCmdBindPipeline(f.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(f.cb, 0, 1, &ibuf.h, &off);
    float pc[2] = {(float)W, (float)H};
    vkCmdPushConstants(f.cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, pc);
    vkCmdDraw(f.cb, 4, n, 0, 0);
    vkCmdEndRendering(f.cb);
    cx.image_barrier(f.cb, alb, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    cx.image_barrier(f.cb, mat, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    cx.image_barrier(f.cb, out, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    u32 pcl[2] = {W, H};
    cx.dispatch(f.cb, light, set, div_up(W, 16), div_up(H, 16), 1, pcl, 8);
    f.run();
  }
  void validate(Ctx& cx) override {
    std::vector<u32> got;
    read_color(cx, out, VK_IMAGE_LAYOUT_GENERAL, got);
    Canvas cv(W, H, 0);   // 0: no instance
    for (u32 i = 0; i < n; i++) paint(cv, v[i], i + 1);
    std::vector<u32> want((size_t)W * H);
    for (size_t k = 0; k < want.size(); k++) {
      u32 id = cv.color[k];
      if (!id) { want[k] = 0xFF000000u; continue; }
      const Inst& r = v[id - 1];
      u32 res = 0xFF000000u;
      for (int ch = 0; ch < 3; ch++) {
        u32 a = (r.color >> (8 * ch)) & 255, m = (r.aux >> (8 * ch)) & 255;
        res |= ((a * m + 127) / 255) << (8 * ch);
      }
      want[k] = res;
    }
    compare_image("deferred scene", got.data(), want.data(), W, H);
  }
};
BENCH(GfxDeferred, "gfx_deferred_msaa", 'B', "G-buffer pass with 4x MSAA resolve, then compute lighting")

// ---------------------------------------------------------------------------------------------------------------
// gfx_gpu_driven: compute culling writes indirect commands, vkCmdDrawIndexedIndirectCount draws the survivors
template <bool Big>
struct GfxDrivenT : Bench {
  u32 W = 1024, H = 1024, n = 0;
  Img color, depth;
  Buf objs, cmds, count, visible, index;
  VkDescriptorSetLayout dsl{};
  Pipe cull;
  VkPipelineLayout glayout{};
  VkPipeline pipe{};
  VkDescriptorSet set{};
  bool use_drawid = false;
  std::vector<Inst> v;
  static bool kept(u32 i) { return (((i * 2654435761u) >> 13) & 3u) != 0u; }
  void setup(Ctx& cx) override {
    REQUIRE(cx.caps.dynrender, "dynamicRendering not offered");
    REQUIRE(cx.caps.drawcount, "drawIndirectCount not offered");
    use_drawid = !cx.caps.firstinstance;
    if (use_drawid) REQUIRE(cx.caps.draw_params && cx.caps.multidraw, "drawIndirectFirstInstance is off and shaderDrawParameters / multiDrawIndirect are not offered");
    // 64 k objects: about 48 k draws survive the cull; the big variant keeps more than 65535 draws (a limit of some drivers' count draw)
    n = (u32)std::min<u64>(scaled(cx, Big ? 160000 : 64000, 1000, 256), 2000000);
    v = make_insts(n, W, H, 6, 30, 47);
    color = cx.image(RGBA8, W, H, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    depth = cx.image(D32, W, H, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    const VkBufferUsageFlags SB = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    objs = cx.buffer((u64)n * 32, SB);
    cmds = cx.buffer((u64)n * 20, SB | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    count = cx.buffer(16, SB | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    visible = cx.buffer((u64)n * 4, SB);
    index = cx.buffer(16, VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    cx.upload(objs, v);
    u16 idx[6] = {0, 1, 2, 2, 1, 3};
    cx.upload(index, idx, sizeof idx);
    dsl = cx.set_layout({SSBO, SSBO, SSBO, SSBO}, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT);
    cull = cx.compute_layout("cull.comp", dsl, 4);
    glayout = cx.pipeline_layout({dsl}, 8, VK_SHADER_STAGE_VERTEX_BIT);
    GfxDesc d;
    d.vs = use_drawid ? "driven_draw.vert" : "driven_inst.vert";
    d.fs = "flat.frag";
    d.layout = glayout;
    d.color_formats = {RGBA8};
    d.depth_format = D32;
    d.depth_test = d.depth_write = true;
    pipe = cx.graphics(d);
    set = cx.make_set(cull, {{0, SSBO, objs.h}, {1, SSBO, cmds.h}, {2, SSBO, count.h}, {3, SSBO, visible.h}});
    unit = "Mobj/s";
    work = n / 1e6;
    note = fmt("%u objects culled to 75%% on the GPU, DrawIndexedIndirectCount (%s)", n, use_drawid ? "gl_DrawID" : "firstInstance");
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    vkCmdFillBuffer(f.cb, count.h, 0, 4, 0);
    cx.full_barrier(f.cb);
    cx.dispatch(f.cb, cull, set, div_up(n, 256), 1, 1, &n, 4);
    cx.full_barrier(f.cb);
    cx.image_barrier(f.cb, color, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    cx.image_barrier(f.cb, depth, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    Att ca = color_att(color), da = depth_att(depth);
    cx.begin_render(f.cb, W, H, {ca}, &da);
    cx.set_viewport(f.cb, W, H);
    vkCmdBindPipeline(f.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(f.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, glayout, 0, 1, &set, 0, nullptr);
    float pc[2] = {(float)W, (float)H};
    vkCmdPushConstants(f.cb, glayout, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, pc);
    vkCmdBindIndexBuffer(f.cb, index.h, 0, VK_INDEX_TYPE_UINT16);
    vkCmdDrawIndexedIndirectCount(f.cb, cmds.h, 0, count.h, 0, n, 20);
    vkCmdEndRendering(f.cb);
    f.run();
  }
  void validate(Ctx& cx) override {
    u32 want_count = 0;
    for (u32 i = 0; i < n; i++) want_count += kept(i);
    auto c = cx.download<u32>(count, 1);
    CHECK(c[0] == want_count, "the cull pass kept %u objects, want %u", c[0], want_count);
    std::vector<u32> got;
    read_color(cx, color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, got);
    Canvas cv(W, H);
    for (u32 i = 0; i < n; i++)
      if (kept(i)) paint(cv, v[i], v[i].color);
    compare_image("GPU driven scene", got.data(), cv.color.data(), W, H);
  }
};
using GfxDriven = GfxDrivenT<false>;
using GfxDrivenBig = GfxDrivenT<true>;
BENCH(GfxDriven, "gfx_gpu_driven", 'B', "compute culling + vkCmdDrawIndexedIndirectCount")
BENCH(GfxDrivenBig, "gfx_gpu_driven_big", 'B', "as gfx_gpu_driven with more than 65535 surviving draws")

// ---------------------------------------------------------------------------------------------------------------
// gfx_mesh / gfx_mesh_task: VK_EXT_mesh_shader, 16 rectangles per mesh workgroup (task shader culls groups)
template <bool Task>
struct GfxMeshT : Bench {
  u32 W = 1024, H = 1024, n = 0;
  Img color, depth;
  Buf objs;
  VkDescriptorSetLayout dsl{};
  VkPipelineLayout layout{};
  VkPipeline pipe{};
  VkDescriptorSet set{};
  std::vector<Inst> v;
  static bool group_kept(u32 g) { return (((g * 2654435761u) >> 13) & 3u) != 0u; }
  void setup(Ctx& cx) override {
    REQUIRE(cx.caps.dynrender, "dynamicRendering not offered");
    REQUIRE(cx.caps.mesh && cx.CmdDrawMeshTasks, "VK_EXT_mesh_shader (meshShader) not offered");
    if (Task) REQUIRE(cx.caps.task, "taskShader not offered");
    const auto& m = cx.meshprops;
    REQUIRE(m.maxMeshOutputVertices >= 64 && m.maxMeshOutputPrimitives >= 32 && m.maxMeshWorkGroupSize[0] >= 64,
            fmt("mesh limits too small (vertices %u, primitives %u, workgroup %u)", m.maxMeshOutputVertices, m.maxMeshOutputPrimitives,
                m.maxMeshWorkGroupSize[0]));
    n = (u32)std::min<u64>(scaled(cx, 100000, 1024, 16), 2000000);
    v = make_insts(n, W, H, 6, 30, Task ? 53 : 51);
    color = cx.image(RGBA8, W, H, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    depth = cx.image(D32, W, H, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    objs = cx.buffer((u64)n * 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    cx.upload(objs, v);
    dsl = cx.set_layout({SSBO}, VK_SHADER_STAGE_MESH_BIT_EXT);
    layout = cx.pipeline_layout({dsl}, 8, VK_SHADER_STAGE_MESH_BIT_EXT);
    GfxDesc d;
    d.mesh = Task ? "quads_task.mesh" : "quads.mesh";
    d.task = Task ? "quads.task" : nullptr;
    d.fs = "flat.frag";
    d.layout = layout;
    d.color_formats = {RGBA8};
    d.depth_format = D32;
    d.depth_test = d.depth_write = true;
    pipe = cx.graphics(d);
    VkDescriptorPool pool = cx.desc_pool(1, {{SSBO, 1}});
    set = cx.alloc_set(pool, dsl);
    cx.write_set(set, {{0, SSBO, objs.h}});
    unit = "Minst/s";
    work = n / 1e6;
    note = fmt("%u rectangles, %u mesh workgroups of 16%s", n, n / 16, Task ? ", task shader culls 25% of the groups" : "");
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    cx.image_barrier(f.cb, color, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    cx.image_barrier(f.cb, depth, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    Att ca = color_att(color), da = depth_att(depth);
    cx.begin_render(f.cb, W, H, {ca}, &da);
    cx.set_viewport(f.cb, W, H);
    vkCmdBindPipeline(f.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(f.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, nullptr);
    float pc[2] = {(float)W, (float)H};
    vkCmdPushConstants(f.cb, layout, VK_SHADER_STAGE_MESH_BIT_EXT, 0, 8, pc);
    cx.CmdDrawMeshTasks(f.cb, n / 16, 1, 1);
    vkCmdEndRendering(f.cb);
    f.run();
  }
  void validate(Ctx& cx) override {
    std::vector<u32> got;
    read_color(cx, color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, got);
    Canvas cv(W, H);
    for (u32 i = 0; i < n; i++)
      if (!Task || group_kept(i / 16)) paint(cv, v[i], v[i].color);
    compare_image("mesh shader scene", got.data(), cv.color.data(), W, H);
  }
};
using GfxMesh = GfxMeshT<false>;
using GfxMeshTask = GfxMeshT<true>;
BENCH(GfxMesh, "gfx_mesh", 'B', "mesh shader rectangles (VK_EXT_mesh_shader)")
BENCH(GfxMeshTask, "gfx_mesh_task", 'B', "task + mesh shader rectangles with task culling")

// ---------------------------------------------------------------------------------------------------------------
// gfx_shadow: depth only shadow map pass, then a fullscreen pass that samples the shadow map (3x3 minimum)
struct GfxShadow : Bench {
  u32 S = 2048, n = 0;
  Img shadow, color;
  Buf ibuf;
  VkPipelineLayout dlayout{}, rlayout{};
  VkPipeline dpipe{}, rpipe{};
  VkDescriptorSet set{};
  std::vector<Inst> v;
  void setup(Ctx& cx) override {
    REQUIRE(cx.caps.dynrender, "dynamicRendering not offered");
    n = (u32)std::min<u64>(scaled(cx, 2000, 8), 4000);
    v = make_insts(n, S, S, 24, 200, 57, 4096);
    shadow = cx.image(D32, S, S, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    color = cx.image(RGBA8, S, S, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    ibuf = cx.buffer((u64)n * 32, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    cx.upload(ibuf, v);
    dlayout = cx.pipeline_layout({}, 8, VK_SHADER_STAGE_VERTEX_BIT);
    GfxDesc d;
    d.vs = "inst.vert";
    d.layout = dlayout;
    d.depth_format = D32;
    d.depth_test = d.depth_write = true;
    inst_input(d, false);
    dpipe = cx.graphics(d);
    VkDescriptorSetLayout dsl = cx.set_layout({VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER}, VK_SHADER_STAGE_FRAGMENT_BIT);
    rlayout = cx.pipeline_layout({dsl}, 0);
    GfxDesc r;
    r.vs = "fullscreen.vert";
    r.fs = "shadow_resolve.frag";
    r.layout = rlayout;
    r.color_formats = {RGBA8};
    rpipe = cx.graphics(r);
    VkSampler smp = cx.sampler(VK_FILTER_NEAREST);
    VkDescriptorPool pool = cx.desc_pool(1, {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}});
    set = cx.alloc_set(pool, dsl);
    cx.write_set(set, {{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_NULL_HANDLE, 0, VK_WHOLE_SIZE, shadow.view, smp,
                        VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL}});
    unit = "Mpix/s";
    work = (double)S * S * 2 / 1e6;
    note = fmt("%u rectangles into a %ux%u depth map, then a fullscreen 3x3 min filter pass", n, S, S);
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    cx.image_barrier(f.cb, shadow, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    Att da = depth_att(shadow);
    da.store = VK_ATTACHMENT_STORE_OP_STORE;
    cx.begin_render(f.cb, S, S, {}, &da);
    cx.set_viewport(f.cb, S, S);
    vkCmdBindPipeline(f.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, dpipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(f.cb, 0, 1, &ibuf.h, &off);
    float pc[2] = {(float)S, (float)S};
    vkCmdPushConstants(f.cb, dlayout, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, pc);
    vkCmdDraw(f.cb, 4, n, 0, 0);
    vkCmdEndRendering(f.cb);
    cx.image_barrier(f.cb, shadow, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
    cx.image_barrier(f.cb, color, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    Att ca = color_att(color);
    cx.begin_render(f.cb, S, S, {ca});
    cx.set_viewport(f.cb, S, S);
    vkCmdBindPipeline(f.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, rpipe);
    vkCmdBindDescriptorSets(f.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, rlayout, 0, 1, &set, 0, nullptr);
    vkCmdDraw(f.cb, 3, 1, 0, 0);
    vkCmdEndRendering(f.cb);
    f.run();
  }
  void validate(Ctx& cx) override {
    std::vector<u32> got;
    read_color(cx, color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, got);
    Canvas cv(S, S);
    for (auto& r : v) paint(cv, r, 0);
    std::vector<u32> want((size_t)S * S);
    for (i32 y = 0; y < (i32)S; y++)
      for (i32 x = 0; x < (i32)S; x++) {
        float m = 1.0f;
        for (int dy = -1; dy <= 1; dy++)
          for (int dx = -1; dx <= 1; dx++)
            m = std::min(m, cv.depth[(size_t)std::clamp(y + dy, 0, (i32)S - 1) * S + (size_t)std::clamp(x + dx, 0, (i32)S - 1)]);
        u32 k = (u32)(m * 4096.0f + 0.5f);
        want[(size_t)y * S + x] = rgba8(k & 255, (k >> 8) & 255, 0, 255);
      }
    compare_image("shadow resolve", got.data(), want.data(), S, S);
  }
};
BENCH(GfxShadow, "gfx_shadow", 'B', "shadow map pass + depth sampling pass")

// ---------------------------------------------------------------------------------------------------------------
// gfx_bindless: fragment shader indexes an array of 64 textures with a per instance index (descriptor indexing)
struct GfxBindless : Bench {
  u32 W = 1024, H = 1024, n = 0;
  Img color, depth;
  std::vector<Img> texs;
  Buf ibuf;
  VkPipelineLayout layout{};
  VkPipeline pipe{};
  VkDescriptorSet set{};
  std::vector<Inst> v;
  static u32 texel(u32 t, u32 x, u32 y) { return rgba8((t * 3 + x * 5) & 255, (y * 7 + t * 11) & 255, ((x ^ y) * 8) & 255, 255); }
  void setup(Ctx& cx) override {
    REQUIRE(cx.caps.dynrender, "dynamicRendering not offered");
    REQUIRE(cx.caps.desc_runtime_array && cx.caps.desc_nonuniform_sampled,
            "descriptor indexing (runtimeDescriptorArray / shaderSampledImageArrayNonUniformIndexing) not offered");
    n = (u32)std::min<u64>(scaled(cx, 50000, 1000), 2000000);
    v = make_insts(n, W, H, 6, 30, 59);
    for (auto& r : v) r.aux %= 64;
    color = cx.image(RGBA8, W, H, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    depth = cx.image(D32, W, H, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    ibuf = cx.buffer((u64)n * 32, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    cx.upload(ibuf, v);
    for (u32 t = 0; t < 64; t++) {
      Img im = cx.image(RGBA8, 32, 32, VK_IMAGE_USAGE_SAMPLED_BIT);
      std::vector<u32> px(32 * 32);
      for (u32 y = 0; y < 32; y++)
        for (u32 x = 0; x < 32; x++) px[y * 32 + x] = texel(t, x, y);
      cx.upload_image(im, px.data(), px.size() * 4);
      texs.push_back(im);
    }
    VkDescriptorSetLayout dsl = cx.set_layout_ex({{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 64, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                                                  {1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}});
    layout = cx.pipeline_layout({dsl}, 8, VK_SHADER_STAGE_VERTEX_BIT);
    GfxDesc d;
    d.vs = "inst_aux.vert";
    d.fs = "bindless.frag";
    d.layout = layout;
    d.color_formats = {RGBA8};
    d.depth_format = D32;
    d.depth_test = d.depth_write = true;
    inst_input(d, true);
    pipe = cx.graphics(d);
    VkSampler smp = cx.sampler(VK_FILTER_NEAREST);
    VkDescriptorPool pool = cx.desc_pool(1, {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 64}, {VK_DESCRIPTOR_TYPE_SAMPLER, 1}});
    set = cx.alloc_set(pool, dsl);
    std::vector<::W> ws;
    for (u32 t = 0; t < 64; t++)
      ws.push_back({0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_NULL_HANDLE, 0, VK_WHOLE_SIZE, texs[t].view, VK_NULL_HANDLE,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, t});
    ws.push_back({1, VK_DESCRIPTOR_TYPE_SAMPLER, VK_NULL_HANDLE, 0, VK_WHOLE_SIZE, VK_NULL_HANDLE, smp});
    cx.write_set(set, ws);
    unit = "Minst/s";
    work = n / 1e6;
    note = fmt("%u rectangles, 64 textures indexed per instance (non-uniform)", n);
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    cx.image_barrier(f.cb, color, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    cx.image_barrier(f.cb, depth, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    Att ca = color_att(color), da = depth_att(depth);
    cx.begin_render(f.cb, W, H, {ca}, &da);
    cx.set_viewport(f.cb, W, H);
    vkCmdBindPipeline(f.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(f.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, nullptr);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(f.cb, 0, 1, &ibuf.h, &off);
    float pc[2] = {(float)W, (float)H};
    vkCmdPushConstants(f.cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, pc);
    vkCmdDraw(f.cb, 4, n, 0, 0);
    vkCmdEndRendering(f.cb);
    f.run();
  }
  void validate(Ctx& cx) override {
    std::vector<u32> got;
    read_color(cx, color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, got);
    Canvas cv(W, H, 0);
    for (u32 i = 0; i < n; i++) paint(cv, v[i], i + 1);
    std::vector<u32> want((size_t)W * H);
    for (u32 y = 0; y < H; y++)
      for (u32 x = 0; x < W; x++) {
        u32 id = cv.color[(size_t)y * W + x];
        want[(size_t)y * W + x] = id ? texel(v[id - 1].aux, x & 31, y & 31) : 0xFF000000u;
      }
    compare_image("bindless scene", got.data(), want.data(), W, H);
  }
};
BENCH(GfxBindless, "gfx_bindless", 'B', "bindless textures in the fragment shader (VK_EXT_descriptor_indexing)")

// ---------------------------------------------------------------------------------------------------------------
// gfx_push_desc: one draw per rectangle, its uniform buffer slice pushed with vkCmdPushDescriptorSetKHR
struct GfxPushDesc : Bench {
  u32 W = 1024, H = 1024, n = 0;
  VkDeviceSize stride = 256;
  Img color, depth;
  Buf ubo;
  VkPipelineLayout layout{};
  VkPipeline pipe{};
  std::vector<Inst> v;
  void setup(Ctx& cx) override {
    REQUIRE(cx.caps.dynrender, "dynamicRendering not offered");
    REQUIRE(cx.caps.push_desc && cx.CmdPushDescriptorSet, "VK_KHR_push_descriptor not offered");
    n = (u32)std::min<u64>(scaled(cx, 16384, 256), 200000);
    v = make_insts(n, W, H, 4, 20, 61);
    stride = std::max<VkDeviceSize>(256, cx.props.limits.minUniformBufferOffsetAlignment);
    color = cx.image(RGBA8, W, H, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    depth = cx.image(D32, W, H, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    ubo = cx.buffer(n * stride, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    std::vector<u8> img(n * stride, 0);
    for (u32 i = 0; i < n; i++) memcpy(&img[i * stride], &v[i], 24);   // rect, z, colour
    cx.upload(ubo, img.data(), img.size());
    VkDescriptorSetLayout dsl = cx.set_layout({UBO}, VK_SHADER_STAGE_VERTEX_BIT, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR);
    layout = cx.pipeline_layout({dsl}, 8, VK_SHADER_STAGE_VERTEX_BIT);
    GfxDesc d;
    d.vs = "ubo.vert";
    d.fs = "flat.frag";
    d.layout = layout;
    d.color_formats = {RGBA8};
    d.depth_format = D32;
    d.depth_test = d.depth_write = true;
    d.topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    pipe = cx.graphics(d);
    unit = "Mdraw/s";
    work = n / 1e6;
    note = fmt("%u draws, a push descriptor update before each", n);
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    cx.image_barrier(f.cb, color, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    cx.image_barrier(f.cb, depth, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    Att ca = color_att(color), da = depth_att(depth);
    cx.begin_render(f.cb, W, H, {ca}, &da);
    cx.set_viewport(f.cb, W, H);
    vkCmdBindPipeline(f.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    float pc[2] = {(float)W, (float)H};
    vkCmdPushConstants(f.cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, pc);
    for (u32 i = 0; i < n; i++) {
      VkDescriptorBufferInfo bi{ubo.h, i * stride, 32};
      VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      w.dstBinding = 0;
      w.descriptorCount = 1;
      w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
      w.pBufferInfo = &bi;
      cx.CmdPushDescriptorSet(f.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &w);
      vkCmdDraw(f.cb, 4, 1, 0, 0);
    }
    vkCmdEndRendering(f.cb);
    f.run();
  }
  void validate(Ctx& cx) override {
    std::vector<u32> got;
    read_color(cx, color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, got);
    Canvas cv(W, H);
    for (auto& r : v) paint(cv, r, r.color);
    compare_image("push descriptor scene", got.data(), cv.color.data(), W, H);
  }
};
BENCH(GfxPushDesc, "gfx_push_desc", 'B', "a draw per object with vkCmdPushDescriptorSet (VK_KHR_push_descriptor)")

// ---------------------------------------------------------------------------------------------------------------
// gfx_multiview: one draw renders 4 views (layers) with a per view offset and tint
struct GfxMultiview : Bench {
  u32 W = 1024, H = 1024, n = 0, views = 4;
  Img color, depth;
  Buf ibuf;
  VkPipelineLayout layout{};
  VkPipeline pipe{};
  std::vector<Inst> v;
  void setup(Ctx& cx) override {
    REQUIRE(cx.caps.dynrender, "dynamicRendering not offered");
    REQUIRE(cx.caps.multiview, "multiview not offered");
    n = (u32)std::min<u64>(scaled(cx, 50000, 1000), 2000000);
    v = make_insts(n, W, H, 6, 30, 67, 0, 16);
    color = cx.image(RGBA8, W, H, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, views);
    depth = cx.image(D32, W, H, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, views);
    ibuf = cx.buffer((u64)n * 32, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    cx.upload(ibuf, v);
    layout = cx.pipeline_layout({}, 8, VK_SHADER_STAGE_VERTEX_BIT);
    GfxDesc d;
    d.vs = "mv.vert";
    d.fs = "flat.frag";
    d.layout = layout;
    d.color_formats = {RGBA8};
    d.depth_format = D32;
    d.depth_test = d.depth_write = true;
    d.view_mask = (1u << views) - 1;
    inst_input(d, false);
    pipe = cx.graphics(d);
    unit = "Minst/s";
    work = n / 1e6;
    note = fmt("%u instances x %u views in one draw, %ux%u", n, views, W, H);
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    cx.image_barrier(f.cb, color, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    cx.image_barrier(f.cb, depth, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    Att ca = color_att(color), da = depth_att(depth);
    cx.begin_render(f.cb, W, H, {ca}, &da, (1u << views) - 1);
    cx.set_viewport(f.cb, W, H);
    vkCmdBindPipeline(f.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(f.cb, 0, 1, &ibuf.h, &off);
    float pc[2] = {(float)W, (float)H};
    vkCmdPushConstants(f.cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, pc);
    vkCmdDraw(f.cb, 4, n, 0, 0);
    vkCmdEndRendering(f.cb);
    f.run();
  }
  void validate(Ctx& cx) override {
    for (u32 l = 0; l < views; l++) {
      std::vector<u32> got;
      read_color(cx, color, l == 0 ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, got, l);
      Canvas cv(W, H);
      for (auto& r : v) paint(cv, r, (r.color & 0xFFFFFF00u) | ((r.color + 64u * l) & 255u), (i32)(5 * l));
      compare_image(fmt("multiview layer %u", l).c_str(), got.data(), cv.color.data(), W, H);
    }
  }
};
BENCH(GfxMultiview, "gfx_multiview", 'B', "multiview: one draw into 4 layers")
