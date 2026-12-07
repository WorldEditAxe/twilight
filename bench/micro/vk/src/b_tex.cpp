// A: texture sampling throughput: one big texture with a filtering sampler, and 256 textures indexed at run time.
#include "bench.h"

static u32 tex_texel(u32 x, u32 y) { return (x * 2654435761u + y * 40503u + (x ^ (y * 3u))) >> 24; }   // 0..255

struct TexSample : Bench {
  Pipe p;
  Img tex;
  Buf out;
  VkDescriptorSet set{};
  u32 w = 0, h = 0, passes = 8;
  std::vector<u8> texels;
  struct PC { u32 w, h; } pc{};
  void setup(Ctx& cx) override {
    w = h = (u32)(16 * std::llround(2048.0 / 16.0 * std::sqrt(cx.opt.scale)));
    w = h = std::max(w, 256u);
    tex = cx.image(VK_FORMAT_R8G8B8A8_UNORM, w, h, VK_IMAGE_USAGE_SAMPLED_BIT);
    out = cx.buffer((u64)w * h * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    texels.resize((size_t)w * h * 4);
    for (u32 y = 0; y < h; y++)
      for (u32 x = 0; x < w; x++) {
        u8* t = &texels[((size_t)y * w + x) * 4];
        t[0] = (u8)tex_texel(x, y);
        t[1] = t[0] ^ 0x55;
        t[2] = (u8)(x * 3);
        t[3] = 255;
      }
    cx.upload_image(tex, texels.data(), texels.size());
    cx.fill(out, 0);
    p = cx.compute("tex_sample.comp", {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, SSBO}, 8);
    VkSampler smp = cx.sampler(VK_FILTER_LINEAR);
    set = cx.make_set(p, {{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_NULL_HANDLE, 0, VK_WHOLE_SIZE, tex.view, smp,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                          {1, SSBO, out.h}});
    pc = {w, h};
    unit = "Gsample/s";
    work = 8.0 * w * h * passes / 1e9;
    note = fmt("%ux%u rgba8, bilinear, %u passes x 8 taps", w, h, passes);
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    for (u32 k = 0; k < passes; k++) {
      cx.dispatch(f.cb, p, set, div_up(w, 16), div_up(h, 16), 1, &pc, 8);
      if (k + 1 < passes) cx.compute_barrier(f.cb);
    }
    f.run();
  }
  void validate(Ctx& cx) override {
    auto got = cx.download<float>(out, (size_t)w * h);
    Rng rng(31);
    for (int t = 0; t < 20000; t++) {
      u32 x = rng.below(w), y = rng.below(h);
      double s = 0;
      for (u32 k = 0; k < 8; k++) s += texels[(((size_t)((y * 7 + k * 3) % h)) * w + (x * 3 + k * 5) % w) * 4] / 255.0;
      CHECK(std::fabs(got[(size_t)y * w + x] - s) <= 0.05, "sample sum at (%u,%u) = %g, want %g", x, y, got[(size_t)y * w + x], s);
    }
  }
};
BENCH(TexSample, "tex_sample", 'A', "bilinear texture sampling throughput")

struct TexBindless : Bench {
  Pipe p;
  std::vector<Img> texs;
  Buf out;
  VkDescriptorSet set{};
  u32 w = 0, h = 0, passes = 8;
  struct PC { u32 w, h; } pc{};
  static u32 texel(u32 t, u32 x, u32 y) { return (t * 37 + x * 3 + y * 5) & 255; }
  void setup(Ctx& cx) override {
    REQUIRE(cx.caps.desc_runtime_array && cx.caps.desc_nonuniform_sampled,
            "descriptor indexing (runtimeDescriptorArray / shaderSampledImageArrayNonUniformIndexing) not offered");
    w = h = (u32)(16 * std::llround(2048.0 / 16.0 * std::sqrt(cx.opt.scale)));
    w = h = std::max(w, 256u);
    out = cx.buffer((u64)w * h * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    cx.fill(out, 0);
    for (u32 t = 0; t < 256; t++) {
      Img im = cx.image(VK_FORMAT_R8G8B8A8_UNORM, 64, 64, VK_IMAGE_USAGE_SAMPLED_BIT);
      std::vector<u8> v(64 * 64 * 4);
      for (u32 y = 0; y < 64; y++)
        for (u32 x = 0; x < 64; x++) {
          u8* q = &v[((size_t)y * 64 + x) * 4];
          q[0] = (u8)texel(t, x, y);
          q[1] = q[2] = 0;
          q[3] = 255;
        }
      cx.upload_image(im, v.data(), v.size());
      texs.push_back(im);
    }
    VkSampler smp = cx.sampler(VK_FILTER_NEAREST);
    VkDescriptorSetLayout dsl = cx.set_layout_ex({{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 256, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                                  {1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                                  {2, SSBO, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}});
    p = cx.compute_layout("tex_bindless.comp", dsl, 8);
    VkDescriptorPool pool = cx.desc_pool(1, {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 256}, {VK_DESCRIPTOR_TYPE_SAMPLER, 1}, {SSBO, 1}});
    set = cx.alloc_set(pool, dsl);
    std::vector<W> ws;
    for (u32 t = 0; t < 256; t++)
      ws.push_back({0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_NULL_HANDLE, 0, VK_WHOLE_SIZE, texs[t].view, VK_NULL_HANDLE,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, t});
    ws.push_back({1, VK_DESCRIPTOR_TYPE_SAMPLER, VK_NULL_HANDLE, 0, VK_WHOLE_SIZE, VK_NULL_HANDLE, smp});
    ws.push_back({2, SSBO, out.h});
    cx.write_set(set, ws);
    pc = {w, h};
    unit = "Gsample/s";
    work = 8.0 * w * h * passes / 1e9;
    note = fmt("%ux%u, 256 textures of 64x64 indexed per sample, %u passes x 8 taps", w, h, passes);
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    for (u32 k = 0; k < passes; k++) {
      cx.dispatch(f.cb, p, set, div_up(w, 16), div_up(h, 16), 1, &pc, 8);
      if (k + 1 < passes) cx.compute_barrier(f.cb);
    }
    f.run();
  }
  void validate(Ctx& cx) override {
    auto got = cx.download<float>(out, (size_t)w * h);
    Rng rng(37);
    for (int t = 0; t < 20000; t++) {
      u32 x = rng.below(w), y = rng.below(h);
      double s = 0;
      for (u32 k = 0; k < 8; k++) {
        u32 idx = (((x * 13u + y * 7u + k * 29u) * 2654435761u) >> 24) & 255u;
        u32 tx = (x * 3u + k * 5u) & 63u, ty = (y * 7u + k * 3u) & 63u;
        s += texel(idx, tx, ty) / 255.0;
      }
      CHECK(std::fabs(got[(size_t)y * w + x] - s) <= 1e-3, "bindless sum at (%u,%u) = %g, want %g", x, y, got[(size_t)y * w + x], s);
    }
  }
};
BENCH(TexBindless, "tex_bindless", 'A', "bindless texture sampling (runtime indexed descriptor array)")
