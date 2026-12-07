// C: draw call overhead. Tens of thousands of draws of a 3x3 pixel cell in one frame, in several binding styles:
// push constants, descriptor set per draw, dynamic uniform offset, indirect multi draw, pipeline switch, secondary
// command buffers. The cells do not overlap, the image is checked exactly.
#include "bench.h"

namespace {

const VkFormat RGBA8 = VK_FORMAT_R8G8B8A8_UNORM;
const u32 RW = 1024, RH = 1024, GRID = 341;

u32 cell_hash(u32 c) { return 0xFF000000u | (((c * 2654435761u) >> 8) & 0xFFFFFFu); }

struct DrawBase : Bench {
  u32 n = 0;
  Img color;
  VkPipelineLayout layout{};
  VkPipeline pipe{};
  virtual double base_count() const { return 100000; }
  virtual void build(Ctx& cx) = 0;
  virtual void record(Ctx& cx, VkCommandBuffer cb) = 0;
  virtual u32 color_of(u32 i) const { return cell_hash(i); }
  virtual VkRenderingFlags render_flags() const { return 0; }
  virtual std::string what() const { return ""; }

  GfxDesc desc(const char* vs) {
    GfxDesc d;
    d.vs = vs;
    d.fs = "flat.frag";
    d.layout = layout;
    d.color_formats = {RGBA8};
    d.topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    return d;
  }
  void setup(Ctx& cx) override {
    REQUIRE(cx.caps.dynrender, "dynamicRendering not offered");
    n = (u32)std::min<u64>(scaled(cx, base_count(), 100), (u64)GRID * GRID);
    color = cx.image(RGBA8, RW, RH, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    build(cx);
    unit = "Mdraw/s";
    work = n / 1e6;
    note = fmt("%u draws of one 3x3 pixel cell%s", n, what().c_str());
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    cx.image_barrier(f.cb, color, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    Att ca;
    ca.view = color.view;
    ca.clear.color = {{0, 0, 0, 1}};
    cx.begin_render(f.cb, RW, RH, {ca}, nullptr, 0, render_flags());
    record(cx, f.cb);
    vkCmdEndRendering(f.cb);
    f.run();
  }
  void validate(Ctx& cx) override {
    std::vector<u32> got((size_t)RW * RH);
    cx.download_image(color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, got.data(), got.size() * 4);
    Canvas cv(RW, RH);
    for (u32 i = 0; i < n; i++) cv.rect((i32)(i % GRID) * 3, (i32)(i / GRID) * 3, 3, 3, 0, color_of(i), false);
    compare_image("cell grid", got.data(), cv.color.data(), RW, RH);
  }
  void begin_state(Ctx& cx, VkCommandBuffer cb) {
    cx.set_viewport(cb, RW, RH);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
  }
};

// ---- push constants only
struct DrawPushConst : DrawBase {
  void build(Ctx& cx) override {
    layout = cx.pipeline_layout({}, 8, VK_SHADER_STAGE_VERTEX_BIT);
    pipe = cx.graphics(desc("draw_pc.vert"));
  }
  void record(Ctx& cx, VkCommandBuffer cb) override {
    begin_state(cx, cb);
    for (u32 i = 0; i < n; i++) {
      u32 pc[2] = {i, color_of(i)};
      vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, pc);
      vkCmdDraw(cb, 4, 1, 0, 0);
    }
  }
  std::string what() const override { return " (vkCmdPushConstants + vkCmdDraw)"; }
};
BENCH(DrawPushConst, "draw_pushconst", 'C', "draws with push constants only")

// ---- no state change at all: the cost of vkCmdDraw itself (the cell is the first instance)
struct DrawDirect : DrawBase {
  void build(Ctx& cx) override {
    layout = cx.pipeline_layout({}, 0);
    pipe = cx.graphics(desc("draw_direct.vert"));
  }
  void record(Ctx& cx, VkCommandBuffer cb) override {
    begin_state(cx, cb);
    for (u32 i = 0; i < n; i++) vkCmdDraw(cb, 4, 1, 0, i);
  }
  std::string what() const override { return " (vkCmdDraw only, firstInstance = cell)"; }
};
BENCH(DrawDirect, "draw_direct", 'C', "bare vkCmdDraw calls, no state changes")

// ---- a descriptor set bound per draw (classic or maintenance6 entry points) / a dynamic uniform offset per draw
struct DrawDesc : DrawBase {
  enum Mode { Classic, M6, Dynamic } mode;
  static constexpr u32 K = 256;
  VkDeviceSize stride = 256;
  Buf ubo;
  std::vector<VkDescriptorSet> sets;
  VkDescriptorSet one{};
  explicit DrawDesc(Mode m) : mode(m) {}
  static u32 palette(u32 k) { return cell_hash(k * 977u + 13u); }
  u32 color_of(u32 i) const override { return palette(i % K); }
  void build(Ctx& cx) override {
    if (mode == M6) REQUIRE(cx.caps.maint6 && cx.CmdBindDescriptorSets2 && cx.CmdPushConstants2, "VK_KHR_maintenance6 entry points not offered");
    stride = std::max<VkDeviceSize>(256, cx.props.limits.minUniformBufferOffsetAlignment);
    ubo = cx.buffer(K * stride, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    std::vector<u8> img(K * stride, 0);
    for (u32 k = 0; k < K; k++) {
      u32 p[4] = {palette(k), 0, 0, 0};
      memcpy(&img[k * stride], p, 16);
    }
    cx.upload(ubo, img.data(), img.size());
    VkDescriptorType t = mode == Dynamic ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    VkDescriptorSetLayout dsl = cx.set_layout({t}, VK_SHADER_STAGE_VERTEX_BIT);
    layout = cx.pipeline_layout({dsl}, mode == Dynamic ? 0 : 4, VK_SHADER_STAGE_VERTEX_BIT);
    pipe = cx.graphics(desc(mode == Dynamic ? "draw_ubo.vert" : "draw_ubo_pc.vert"));
    if (mode == Dynamic) {
      VkDescriptorPool pool = cx.desc_pool(1, {{t, 1}});
      one = cx.alloc_set(pool, dsl);
      cx.write_set(one, {{0, t, ubo.h, 0, 16}});
    } else {
      VkDescriptorPool pool = cx.desc_pool(K, {{t, K}});
      for (u32 k = 0; k < K; k++) {
        VkDescriptorSet s = cx.alloc_set(pool, dsl);
        cx.write_set(s, {{0, t, ubo.h, k * stride, 16}});
        sets.push_back(s);
      }
    }
  }
  void record(Ctx& cx, VkCommandBuffer cb) override {
    begin_state(cx, cb);
    for (u32 i = 0; i < n; i++) {
      if (mode == Dynamic) {
        u32 off = (u32)((i % K) * stride);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &one, 1, &off);
        vkCmdDraw(cb, 4, 1, 0, i);
      } else if (mode == Classic) {
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &sets[i % K], 0, nullptr);
        vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 4, &i);
        vkCmdDraw(cb, 4, 1, 0, 0);
      } else {
        VkBindDescriptorSetsInfo bi{VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO};
        bi.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
        bi.layout = layout;
        bi.firstSet = 0;
        bi.descriptorSetCount = 1;
        bi.pDescriptorSets = &sets[i % K];
        cx.CmdBindDescriptorSets2(cb, &bi);
        VkPushConstantsInfo pi{VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO};
        pi.layout = layout;
        pi.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
        pi.offset = 0;
        pi.size = 4;
        pi.pValues = &i;
        cx.CmdPushConstants2(cb, &pi);
        vkCmdDraw(cb, 4, 1, 0, 0);
      }
    }
  }
  std::string what() const override {
    return mode == Dynamic ? " (dynamic uniform buffer offset + vkCmdDraw)"
           : mode == M6    ? " (vkCmdBindDescriptorSets2 + vkCmdPushConstants2 + vkCmdDraw)"
                           : " (vkCmdBindDescriptorSets + vkCmdPushConstants + vkCmdDraw)";
  }
};
struct DrawDescSet : DrawDesc { DrawDescSet() : DrawDesc(Classic) {} };
struct DrawDescSetM6 : DrawDesc { DrawDescSetM6() : DrawDesc(M6) {} };
struct DrawDynOffset : DrawDesc { DrawDynOffset() : DrawDesc(Dynamic) {} };
BENCH(DrawDescSet, "draw_descset", 'C', "descriptor set bound per draw + push constant")
BENCH(DrawDescSetM6, "draw_descset_m6", 'C', "as draw_descset with the maintenance6 bind / push entry points")
BENCH(DrawDynOffset, "draw_dynoffset", 'C', "dynamic uniform buffer offset per draw")

// ---- indirect multi draw: one call, n draw commands
struct DrawIndirect : DrawBase {
  Buf cmds;
  u32 chunk = 0;
  bool use_drawid = false;
  void build(Ctx& cx) override {
    REQUIRE(cx.caps.multidraw, "multiDrawIndirect not offered");
    use_drawid = !cx.caps.firstinstance;
    if (use_drawid) REQUIRE(cx.caps.draw_params, "drawIndirectFirstInstance is off and shaderDrawParameters is not offered");
    chunk = (u32)std::min<u64>(cx.props.limits.maxDrawIndirectCount, n);
    REQUIRE(chunk >= 1, "maxDrawIndirectCount is 0");
    if (use_drawid) REQUIRE(chunk == n, fmt("maxDrawIndirectCount %u is below the %u draws and gl_DrawID restarts per call", chunk, n));
    std::vector<VkDrawIndirectCommand> v(n);
    for (u32 i = 0; i < n; i++) v[i] = {4, 1, 0, use_drawid ? 0u : i};
    cmds = cx.buffer((u64)n * sizeof(VkDrawIndirectCommand), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    cx.upload(cmds, v);
    layout = cx.pipeline_layout({}, 0);
    pipe = cx.graphics(desc(use_drawid ? "draw_drawid.vert" : "draw_direct.vert"));
  }
  void record(Ctx& cx, VkCommandBuffer cb) override {
    begin_state(cx, cb);
    for (u32 off = 0; off < n; off += chunk)
      vkCmdDrawIndirect(cb, cmds.h, (VkDeviceSize)off * sizeof(VkDrawIndirectCommand), std::min(chunk, n - off), sizeof(VkDrawIndirectCommand));
  }
  std::string what() const override { return fmt(" (vkCmdDrawIndirect, %u per call, %s)", chunk, use_drawid ? "gl_DrawID" : "firstInstance"); }
};
BENCH(DrawIndirect, "draw_indirect", 'C', "indirect multi draw, one call for all draws")

// ---- pipeline switch per draw
struct DrawPipeSwitch : DrawBase {
  std::vector<VkPipeline> pipes;
  static constexpr u32 P = 16;
  u32 color_of(u32 i) const override { return cell_hash(i) ^ (((i % P) * 0x010203u) & 0xFFFFFFu); }
  double base_count() const override { return 50000; }
  void build(Ctx& cx) override {
    layout = cx.pipeline_layout({}, 0);
    for (u32 k = 0; k < P; k++) {
      GfxDesc d = desc("draw_tint.vert");
      d.vs_spec = {k * 0x010203u};
      pipes.push_back(cx.graphics(d));
    }
    pipe = pipes[0];
  }
  void record(Ctx& cx, VkCommandBuffer cb) override {
    cx.set_viewport(cb, RW, RH);
    for (u32 i = 0; i < n; i++) {
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipes[i % P]);
      vkCmdDraw(cb, 4, 1, 0, i);
    }
  }
  std::string what() const override { return " (vkCmdBindPipeline among 16 pipelines + vkCmdDraw)"; }
};
BENCH(DrawPipeSwitch, "draw_pipeline_switch", 'C', "pipeline switched per draw (16 pipelines)")

// ---- secondary command buffers: recorded every frame, executed with vkCmdExecuteCommands
struct DrawSecondary : DrawBase {
  VkCommandPool spool{};
  std::vector<VkCommandBuffer> secs;
  u32 per = 100;
  double base_count() const override { return 40000; }
  VkRenderingFlags render_flags() const override { return VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT; }
  void build(Ctx& cx) override {
    layout = cx.pipeline_layout({}, 8, VK_SHADER_STAGE_VERTEX_BIT);
    pipe = cx.graphics(desc("draw_pc.vert"));
    spool = cx.new_pool();
    u32 s = div_up(n, per);
    for (u32 i = 0; i < s; i++) secs.push_back(cx.alloc_cb(spool, VK_COMMAND_BUFFER_LEVEL_SECONDARY));
  }
  void record(Ctx& cx, VkCommandBuffer cb) override {
    VkFormat fmts[1] = {RGBA8};
    VkCommandBufferInheritanceRenderingInfo ri{VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO};
    ri.colorAttachmentCount = 1;
    ri.pColorAttachmentFormats = fmts;
    ri.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkCommandBufferInheritanceInfo ii{VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
    ii.pNext = &ri;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT | VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
    bi.pInheritanceInfo = &ii;
    for (u32 s = 0; s < secs.size(); s++) {
      VkCommandBuffer sc = secs[s];
      VK(vkBeginCommandBuffer(sc, &bi));
      begin_state(cx, sc);
      for (u32 j = 0; j < per; j++) {
        u32 i = s * per + j;
        if (i >= n) break;
        u32 pc[2] = {i, color_of(i)};
        vkCmdPushConstants(sc, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, pc);
        vkCmdDraw(sc, 4, 1, 0, 0);
      }
      VK(vkEndCommandBuffer(sc));
    }
    vkCmdExecuteCommands(cb, (u32)secs.size(), secs.data());
  }
  std::string what() const override { return fmt(" in %zu secondary command buffers of %u draws, re-recorded every frame", secs.size(), per); }
};
BENCH(DrawSecondary, "secondary_cmdbuf", 'C', "secondary command buffer recording + vkCmdExecuteCommands")

}  // namespace
