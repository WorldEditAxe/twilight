// A: memory bandwidth (copy, saxpy, strided gather).
#include "bench.h"

// ---- mem_copy: dst = src, vec4 per invocation
struct MemCopy : Bench {
  Pipe p;
  Buf src, dst;
  VkDescriptorSet set{};
  u32 n = 0, passes = 4;
  void setup(Ctx& c) override {
    u64 bytes = buf_bytes(c, 64);
    n = (u32)(bytes / 16);
    src = c.buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    dst = c.buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    std::vector<u32> v(bytes / 4);
    for (size_t i = 0; i < v.size(); i++) v[i] = (u32)(i * 2654435761u);
    c.upload(src, v);
    c.fill(dst, 0xFFFFFFFFu);
    p = c.compute("mem_copy.comp", {SSBO, SSBO}, 4);
    set = c.make_set(p, {{0, SSBO, src.h}, {1, SSBO, dst.h}});
    unit = "GB/s";
    work = 2.0 * bytes * passes / 1e9;
    note = fmt("%llu MiB x %u passes", (unsigned long long)(bytes >> 20), passes);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    for (u32 k = 0; k < passes; k++) {
      c.dispatch(f.cb, p, set, div_up(n, 256), 1, 1, &n, 4);
      if (k + 1 < passes) c.compute_barrier(f.cb);
    }
    f.run();
  }
  void validate(Ctx& c) override {
    auto v = c.download<u32>(dst, src.size / 4);
    for (size_t i = 0; i < v.size(); i++)
      CHECK(v[i] == (u32)(i * 2654435761u), "copy mismatch at word %zu: got %08x want %08x", i, v[i], (u32)(i * 2654435761u));
  }
};
BENCH(MemCopy, "mem_copy", 'A', "vec4 buffer copy (read + write bandwidth)")

// ---- mem_saxpy: out = a * x + y
struct MemSaxpy : Bench {
  Pipe p;
  Buf x, y, o;
  VkDescriptorSet set{};
  u32 n = 0, passes = 4;
  struct PC { u32 n; float a; } pc{};
  void setup(Ctx& c) override {
    u64 bytes = buf_bytes(c, 48);
    n = (u32)(bytes / 16);
    x = c.buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    y = c.buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    o = c.buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    std::vector<float> vx(bytes / 4), vy(bytes / 4);
    for (size_t i = 0; i < vx.size(); i++) { vx[i] = (float)(i & 1023); vy[i] = (float)((i >> 3) & 255); }
    c.upload(x, vx);
    c.upload(y, vy);
    c.fill(o, 0);
    p = c.compute("mem_saxpy.comp", {SSBO, SSBO, SSBO}, 8);
    set = c.make_set(p, {{0, SSBO, x.h}, {1, SSBO, y.h}, {2, SSBO, o.h}});
    pc = {n, 2.0f};
    unit = "GB/s";
    work = 3.0 * bytes * passes / 1e9;
    note = fmt("%llu MiB x 3 streams x %u passes", (unsigned long long)(bytes >> 20), passes);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    for (u32 k = 0; k < passes; k++) {
      c.dispatch(f.cb, p, set, div_up(n, 256), 1, 1, &pc, 8);
      if (k + 1 < passes) c.compute_barrier(f.cb);
    }
    f.run();
  }
  void validate(Ctx& c) override {
    auto v = c.download<float>(o, o.size / 4);
    for (size_t i = 0; i < v.size(); i++) {
      float want = 2.0f * (float)(i & 1023) + (float)((i >> 3) & 255);
      CHECK(v[i] == want, "saxpy mismatch at %zu: got %g want %g", i, v[i], want);
    }
  }
};
BENCH(MemSaxpy, "mem_saxpy", 'A', "vec4 saxpy, three streams")

// ---- mem_strided: gather with an odd stride (a permutation of the input)
struct MemStrided : Bench {
  Pipe p;
  Buf src, dst;
  VkDescriptorSet set{};
  u32 n = 0, passes = 2;
  struct PC { u32 n, stride; } pc{};
  void setup(Ctx& c) override {
    u64 words = 1;
    u64 want = buf_bytes(c, 32) / 4;
    while (words * 2 <= want) words *= 2;   // power of two: the shader masks the index
    n = (u32)words;
    src = c.buffer(words * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    dst = c.buffer(words * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    std::vector<u32> v(words);
    for (size_t i = 0; i < v.size(); i++) v[i] = (u32)(i * 40503u + 7u);
    c.upload(src, v);
    c.fill(dst, 0);
    p = c.compute("mem_strided.comp", {SSBO, SSBO}, 8);
    set = c.make_set(p, {{0, SSBO, src.h}, {1, SSBO, dst.h}});
    pc = {n, 33};
    unit = "GB/s";
    work = 8.0 * n * passes / 1e9;
    note = fmt("%llu MiB, stride 33 words, %u passes", (unsigned long long)(words * 4 >> 20), passes);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    for (u32 k = 0; k < passes; k++) {
      c.dispatch(f.cb, p, set, div_up(n, 256), 1, 1, &pc, 8);
      if (k + 1 < passes) c.compute_barrier(f.cb);
    }
    f.run();
  }
  void validate(Ctx& c) override {
    auto v = c.download<u32>(dst, n);
    for (u32 i = 0; i < n; i++) {
      u32 j = (i * 33u) & (n - 1u);
      u32 want = (u32)(j * 40503u + 7u);
      CHECK(v[i] == want, "strided mismatch at %u: got %u want %u", i, v[i], want);
    }
  }
};
BENCH(MemStrided, "mem_strided", 'A', "gather with stride 33 words (uncoalesced reads)")
