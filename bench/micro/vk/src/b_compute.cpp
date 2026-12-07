// A: GPU heavy compute: matmul, cooperative matrix GEMM, reduction, scan, n-body, mandelbrot, blur, histogram, radix sort,
// FFT, 8/16/64 bit storage and atomics, buffer device address pointer chasing.
#include "bench.h"

static u32 pow2_floor(u32 v) {
  u32 r = 1;
  while (r * 2 <= v) r *= 2;
  return r;
}

// ---------------------------------------------------------------------------------------------------------------
// matmul_tiled: fp32, shared memory tiles, register blocking
struct MatMul : Bench {
  Pipe p;
  Buf a, b, c;
  VkDescriptorSet set{};
  u32 n = 0;
  void setup(Ctx& cx) override {
    n = (u32)(64 * std::llround(2048.0 / 64.0 * std::cbrt(cx.opt.scale)));
    n = std::max(n, 256u);
    u64 bytes = (u64)n * n * 4;
    REQUIRE(bytes <= cx.props.limits.maxStorageBufferRange, "matrix larger than maxStorageBufferRange");
    a = cx.buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    b = cx.buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    c = cx.buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    std::vector<float> va((size_t)n * n), vb((size_t)n * n);
    for (u32 i = 0; i < n; i++)
      for (u32 k = 0; k < n; k++) {
        va[(size_t)i * n + k] = (float)((int)((i * 3 + k * 7) % 5) - 2);
        vb[(size_t)i * n + k] = (float)((int)((i * 5 + k * 11) % 7) - 3);
      }
    cx.upload(a, va);
    cx.upload(b, vb);
    cx.fill(c, 0xFFFFFFFFu);
    p = cx.compute("matmul.comp", {SSBO, SSBO, SSBO}, 4);
    set = cx.make_set(p, {{0, SSBO, a.h}, {1, SSBO, b.h}, {2, SSBO, c.h}});
    unit = "GFLOP/s";
    work = 2.0 * n * n * (double)n / 1e9;
    note = fmt("%ux%u fp32, 64x64 tiles", n, n);
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    cx.dispatch(f.cb, p, set, n / 64, n / 64, 1, &n, 4);
    f.run();
  }
  void validate(Ctx& cx) override {
    auto v = cx.download<float>(c, (size_t)n * n);
    Rng rng(7);
    for (int t = 0; t < 512; t++) {
      u32 i = rng.below(n), j = rng.below(n);
      double ref = 0;
      for (u32 k = 0; k < n; k++) ref += (double)((int)((i * 3 + k * 7) % 5) - 2) * (double)((int)((k * 5 + j * 11) % 7) - 3);
      CHECK(v[(size_t)i * n + j] == (float)ref, "C[%u][%u] = %g, want %g", i, j, v[(size_t)i * n + j], ref);
    }
  }
};
BENCH(MatMul, "matmul_tiled", 'A', "fp32 matrix multiply, shared memory tiles")

// ---------------------------------------------------------------------------------------------------------------
// coopmat_gemm: fp16 x fp16 -> fp32 with VK_KHR_cooperative_matrix (16x16x16, subgroup scope)
struct CoopGemm : Bench {
  Pipe p;
  Buf a, b, c;
  VkDescriptorSet set{};
  u32 n = 0, shape = 0, reps = 1;
  void setup(Ctx& cx) override {
    REQUIRE(cx.caps.coopmat && cx.GetCoopMatProps, "VK_KHR_cooperative_matrix not offered");
    REQUIRE(cx.caps.f16, "shaderFloat16 not offered");
    u32 cnt = 0;
    VK(cx.GetCoopMatProps(cx.pd, &cnt, nullptr));
    std::vector<VkCooperativeMatrixPropertiesKHR> props(cnt, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
    VK(cx.GetCoopMatProps(cx.pd, &cnt, props.data()));
    shape = 0;   // 16 (preferred) or 8: a square f16 x f16 + f32 -> f32 subgroup shape
    std::string have;
    for (auto& q : props) {
      have += fmt(" %ux%ux%u(A%d,B%d,C%d,R%d,scope%d)", q.MSize, q.NSize, q.KSize, (int)q.AType, (int)q.BType, (int)q.CType,
                  (int)q.ResultType, (int)q.scope);
      if (q.MSize == q.NSize && q.NSize == q.KSize && (q.MSize == 16 || q.MSize == 8) && q.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
          q.BType == VK_COMPONENT_TYPE_FLOAT16_KHR && q.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
          q.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR && q.scope == VK_SCOPE_SUBGROUP_KHR)
        shape = std::max(shape, q.MSize);
    }
    REQUIRE(shape != 0, "no 16x16x16 or 8x8x8 f16*f16+f32 subgroup shape; offered:" + have);
    // The size is one a slow implementation survives (a GPU's watchdog resets the device when one dispatch runs for seconds:
    // Twilight keeps a matrix per invocation in private memory and needs about 0.6 s at 448): how many dispatches go into one
    // submission is sized by a probe, so a fast GPU is timed over milliseconds.
    n = (u32)(32 * std::llround(448.0 / 32.0 * std::cbrt(cx.opt.scale)));
    n = std::max(n, 256u);
    u64 b16 = (u64)n * n * 2, b32 = (u64)n * n * 4;
    REQUIRE(b32 <= cx.props.limits.maxStorageBufferRange, "matrix larger than maxStorageBufferRange");
    a = cx.buffer(b16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    b = cx.buffer(b16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    c = cx.buffer(b32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    std::vector<u16> va((size_t)n * n), vb((size_t)n * n);
    for (u32 i = 0; i < n; i++)
      for (u32 k = 0; k < n; k++) {
        va[(size_t)i * n + k] = f32_to_f16((float)((int)((i * 3 + k * 7) % 5) - 2));
        vb[(size_t)i * n + k] = f32_to_f16((float)((int)((i * 5 + k * 11) % 7) - 3));
      }
    cx.upload(a, va);
    cx.upload(b, vb);
    cx.fill(c, 0xFFFFFFFFu);
    u32 sg = cx.caps.subgroup_size ? cx.caps.subgroup_size : 32;
    p = cx.compute(shape == 16 ? "coopmat_gemm.comp" : "coopmat_gemm8.comp", {SSBO, SSBO, SSBO}, 4, {sg});
    set = cx.make_set(p, {{0, SSBO, a.h}, {1, SSBO, b.h}, {2, SSBO, c.h}});
    auto one = [&](VkCommandBuffer cb) { cx.dispatch(cb, p, set, n / (2 * shape), n / (2 * shape), 1, &n, 4); };
    reps = reps_for(cx.probe_ms(one), 8.0, 32);
    unit = "GFLOP/s";
    work = reps * 2.0 * n * n * (double)n / 1e9;
    note = fmt("%ux%u f16 -> f32, %ux%ux%u matrices, subgroup %u, %u GEMMs per submit", n, n, shape, shape, shape, sg, reps);
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    for (u32 r = 0; r < reps; r++) {
      cx.dispatch(f.cb, p, set, n / (2 * shape), n / (2 * shape), 1, &n, 4);
      if (r + 1 < reps) cx.compute_barrier(f.cb);
    }
    f.run();
  }
  void validate(Ctx& cx) override {
    auto v = cx.download<float>(c, (size_t)n * n);
    Rng rng(9);
    // The inputs are small integers (exact in f16) and the accumulator is f32, so the exact result is an integer. A matrix unit
    // adds the K products and the running sum in one step and need not round to nearest (seen on RDNA3: an entry of -10 comes
    // out as -9.99994), so the result is allowed one f32 ulp (2^-23 relative) per accumulation step of the magnitude of the
    // running sum, bounded by sum |a*b|, over n/K steps plus the K products inside a step. A wrong element is off by whole
    // integers, far outside that.
    const double tol_rel = (n / (double)shape + shape) * 0x1p-23;
    for (int t = 0; t < 512; t++) {
      u32 i = rng.below(n), j = rng.below(n);
      double ref = 0, mag = 0;
      for (u32 k = 0; k < n; k++) {
        double pr = (double)((int)((i * 3 + k * 7) % 5) - 2) * (double)((int)((k * 5 + j * 11) % 7) - 3);
        ref += pr;
        mag += std::fabs(pr);
      }
      double got = v[(size_t)i * n + j];
      CHECK(std::fabs(got - ref) <= tol_rel * mag, "C[%u][%u] = %.7g, want %g (tolerance %.3g = %u accumulation steps of f32 x sum|a*b| %g)", i, j, got, ref,
            tol_rel * mag, (u32)(n / shape), mag);
    }
  }
};
BENCH(CoopGemm, "coopmat_gemm", 'A', "fp16 cooperative matrix GEMM (VK_KHR_cooperative_matrix)")

// ---------------------------------------------------------------------------------------------------------------
// reduce_subgroup: wrapping sum of words with subgroup arithmetic
struct Reduce : Bench {
  Pipe p;
  Buf src, res;
  VkDescriptorSet set{};
  u32 n4 = 0, groups = 0, passes = 2;
  u32 want = 0;
  void setup(Ctx& cx) override {
    REQUIRE(cx.caps.subgroup_arith && cx.caps.subgroup_basic, "subgroup arithmetic not offered for compute");
    u64 bytes = buf_bytes(cx, 128);
    n4 = (u32)(bytes / 16);
    src = cx.buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    res = cx.buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    std::vector<u32> v(bytes / 4);
    Rng rng(3);
    u32 sum = 0;
    for (auto& x : v) { x = rng.next(); sum += x; }
    want = sum;
    cx.upload(src, v);
    p = cx.compute("reduce.comp", {SSBO, SSBO}, 4);
    set = cx.make_set(p, {{0, SSBO, src.h}, {1, SSBO, res.h}});
    groups = std::min<u32>(div_up(n4, 256 * 8), 4096);
    unit = "GB/s";
    work = (double)bytes * passes / 1e9;
    note = fmt("%llu MiB x %u passes, %u groups", (unsigned long long)(bytes >> 20), passes, groups);
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    for (u32 k = 0; k < passes; k++) {
      vkCmdFillBuffer(f.cb, res.h, 0, 16, 0);
      cx.full_barrier(f.cb);
      cx.dispatch(f.cb, p, set, groups, 1, 1, &n4, 4);
      cx.full_barrier(f.cb);
    }
    f.run();
  }
  void validate(Ctx& cx) override {
    auto v = cx.download<u32>(res, 1);
    CHECK(v[0] == want, "sum = %u, want %u", v[0], want);
  }
};
BENCH(Reduce, "reduce_subgroup", 'A', "sum reduction with subgroupAdd")

// ---------------------------------------------------------------------------------------------------------------
// the three step scan: scan_block (4096 words per workgroup), scan_sums (the block sums), scan_add
struct ScanKit {
  Pipe pb, ps, pa;
  VkDescriptorSet sb{}, ss{}, sa{};
  u32 n4 = 0, blocks = 0;
  void setup(Ctx& c, const Buf& in, const Buf& out, const Buf& sums, u32 n) {
    n4 = n / 4;
    blocks = div_up(n4, 1024);
    REQUIRE(blocks <= 4096, "scan larger than 16M words");
    pb = c.compute("scan_block.comp", {SSBO, SSBO, SSBO}, 4);
    ps = c.compute("scan_sums.comp", {SSBO}, 4);
    pa = c.compute("scan_add.comp", {SSBO, SSBO}, 4);
    sb = c.make_set(pb, {{0, SSBO, in.h}, {1, SSBO, out.h}, {2, SSBO, sums.h}});
    ss = c.make_set(ps, {{0, SSBO, sums.h}});
    sa = c.make_set(pa, {{0, SSBO, out.h}, {1, SSBO, sums.h}});
  }
  void record(Ctx& c, VkCommandBuffer cb) {
    c.dispatch(cb, pb, sb, blocks, 1, 1, &n4, 4);
    c.compute_barrier(cb);
    u32 sn4 = div_up(blocks, 4);
    c.dispatch(cb, ps, ss, 1, 1, 1, &sn4, 4);
    c.compute_barrier(cb);
    c.dispatch(cb, pa, sa, blocks, 1, 1, &n4, 4);
  }
};

struct Scan : Bench {
  ScanKit kit;
  Buf in, out, sums;
  u32 n = 0;
  void setup(Ctx& cx) override {
    REQUIRE(cx.caps.subgroup_arith && cx.caps.subgroup_basic, "subgroup arithmetic not offered for compute");
    n = (u32)std::min<u64>(scaled(cx, 16u << 20, 4096, 4096), 16u << 20);
    in = cx.buffer((u64)n * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    out = cx.buffer((u64)n * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    sums = cx.buffer(4096 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    std::vector<u32> v(n);
    Rng rng(5);
    for (auto& x : v) x = rng.next() % 1000;
    cx.upload(in, v);
    cx.fill(out, 0xFFFFFFFFu);
    kit.setup(cx, in, out, sums, n);
    unit = "Gelem/s";
    work = n / 1e9;
    note = fmt("%.2f M words, inclusive, 3 dispatches", n / 1048576.0);
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    kit.record(cx, f.cb);
    f.run();
  }
  void validate(Ctx& cx) override {
    auto in_v = cx.download<u32>(in, n);
    auto got = cx.download<u32>(out, n);
    u32 acc = 0;
    for (u32 i = 0; i < n; i++) {
      acc += in_v[i];
      CHECK(got[i] == acc, "scan[%u] = %u, want %u", i, got[i], acc);
    }
  }
};
BENCH(Scan, "scan_subgroup", 'A', "inclusive prefix scan with subgroup ops (3 dispatches)")

// ---------------------------------------------------------------------------------------------------------------
// nbody: all pairs
struct NBody : Bench {
  Pipe p;
  Buf pos, acc;
  VkDescriptorSet set{};
  u32 n = 0;
  struct PC { u32 n; float eps2; } pc{};
  void setup(Ctx& cx) override {
    n = (u32)(256 * std::llround(16384.0 / 256.0 * std::sqrt(cx.opt.scale)));
    n = std::max(n, 1024u);
    pos = cx.buffer((u64)n * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    acc = cx.buffer((u64)n * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    std::vector<float> v((size_t)n * 4);
    Rng rng(11);
    for (u32 i = 0; i < n; i++) {
      v[i * 4 + 0] = rng.unit() * 2 - 1;
      v[i * 4 + 1] = rng.unit() * 2 - 1;
      v[i * 4 + 2] = rng.unit() * 2 - 1;
      v[i * 4 + 3] = 0.5f + rng.unit();
    }
    cx.upload(pos, v);
    cx.fill(acc, 0);
    p = cx.compute("nbody.comp", {SSBO, SSBO}, 8);
    set = cx.make_set(p, {{0, SSBO, pos.h}, {1, SSBO, acc.h}});
    pc = {n, 0.01f};
    unit = "GFLOP/s";
    work = (double)n * n * 20.0 / 1e9;
    note = fmt("%u bodies, 20 flop per interaction", n);
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    cx.dispatch(f.cb, p, set, n / 256, 1, 1, &pc, 8);
    f.run();
  }
  void validate(Ctx& cx) override {
    auto P = cx.download<float>(pos, (size_t)n * 4);
    auto A = cx.download<float>(acc, (size_t)n * 4);
    Rng rng(13);
    for (int t = 0; t < 64; t++) {
      u32 i = rng.below(n);
      double ax = 0, ay = 0, az = 0, mag = 0;
      for (u32 j = 0; j < n; j++) {
        double dx = (double)P[j * 4] - P[i * 4], dy = (double)P[j * 4 + 1] - P[i * 4 + 1], dz = (double)P[j * 4 + 2] - P[i * 4 + 2];
        double r2 = dx * dx + dy * dy + dz * dz + 0.01;
        double w = P[j * 4 + 3] / (r2 * std::sqrt(r2));
        ax += dx * w; ay += dy * w; az += dz * w;
        mag += std::sqrt(dx * dx + dy * dy + dz * dz) * w;
      }
      double tol = 2e-3 * mag + 1e-6;
      CHECK(std::fabs(A[i * 4] - ax) <= tol && std::fabs(A[i * 4 + 1] - ay) <= tol && std::fabs(A[i * 4 + 2] - az) <= tol,
            "body %u: got (%g %g %g), want (%g %g %g)", i, A[i * 4], A[i * 4 + 1], A[i * 4 + 2], ax, ay, az);
    }
  }
};
BENCH(NBody, "nbody", 'A', "all pairs n-body, ALU bound")

// ---------------------------------------------------------------------------------------------------------------
// mandelbrot: escape time (ALU, divergence)
struct Mandel : Bench {
  Pipe p;
  Buf out;
  VkDescriptorSet set{};
  u32 w = 0, h = 0, max_iter = 400;
  struct PC { u32 w, h, max_iter; float x0, y0, dx; } pc{};
  void setup(Ctx& cx) override {
    w = h = (u32)(16 * std::llround(2048.0 / 16.0 * std::sqrt(cx.opt.scale)));
    w = h = std::max(w, 256u);
    out = cx.buffer((u64)w * h * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    cx.fill(out, 0);
    p = cx.compute("mandelbrot.comp", {SSBO}, sizeof(PC));
    set = cx.make_set(p, {{0, SSBO, out.h}});
    float dx = 3.0f / (float)w;
    pc = {w, h, max_iter, -2.0f, -1.5f, dx};
    unit = "GFLOP/s";
    note = fmt("%ux%u, max %u iterations", w, h, max_iter);
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    cx.dispatch(f.cb, p, set, div_up(w, 16), div_up(h, 16), 1, &pc, sizeof(PC));
    f.run();
  }
  void validate(Ctx& cx) override {
    auto v = cx.download<u32>(out, (size_t)w * h);
    double total = 0;
    for (u32 x : v) total += x;
    work = total * 7.0 / 1e9;   // z = z*z + c is 7 flops, plus the escape test
    size_t bad = 0, n = 0;
    for (u32 y = 0; y < h; y += 17)
      for (u32 x = 0; x < w; x += 17) {
        volatile float cr = pc.x0 + (float)x * pc.dx, ci = pc.y0 + (float)y * pc.dx;
        float zr = 0, zi = 0;
        u32 it = 0;
        while (it < max_iter && zr * zr + zi * zi <= 4.0f) {
          float t = zr * zr - zi * zi + cr;
          zi = 2.0f * zr * zi + ci;
          zr = t;
          it++;
        }
        n++;
        u32 g = v[(size_t)y * w + x];
        if (g != it && (g > it ? g - it : it - g) > 2) bad++;
      }
    CHECK(bad * 50 <= n, "%zu of %zu sampled pixels differ from the CPU iteration count by more than 2", bad, n);
  }
};
BENCH(Mandel, "mandelbrot", 'A', "escape time fractal (ALU bound, divergent)")

// ---------------------------------------------------------------------------------------------------------------
// blur_gauss: two pass separable 9 tap filter on r32f storage images
struct Blur : Bench {
  Pipe p;
  Img a, b, c;
  VkDescriptorSet s1{}, s2{};
  u32 w = 0, h = 0;
  struct PC { i32 w, h, dx, dy; };
  void setup(Ctx& cx) override {
    w = h = (u32)(16 * std::llround(4096.0 / 16.0 * std::sqrt(cx.opt.scale)));
    w = h = std::max(w, 256u);
    const VkImageUsageFlags U = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    a = cx.image(VK_FORMAT_R32_SFLOAT, w, h, U);
    b = cx.image(VK_FORMAT_R32_SFLOAT, w, h, U);
    c = cx.image(VK_FORMAT_R32_SFLOAT, w, h, U);
    std::vector<float> v((size_t)w * h);
    for (u32 y = 0; y < h; y++)
      for (u32 x = 0; x < w; x++) v[(size_t)y * w + x] = (float)((x * 7 + y * 13 + (x ^ y)) & 255);
    cx.upload_image(a, v.data(), v.size() * 4);
    cx.to_layout(a, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
    cx.to_layout(b, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    cx.to_layout(c, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    const VkDescriptorType SI = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    p = cx.compute("blur.comp", {SI, SI}, sizeof(PC));
    s1 = cx.make_set(p, {{0, SI, VK_NULL_HANDLE, 0, VK_WHOLE_SIZE, a.view, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL},
                         {1, SI, VK_NULL_HANDLE, 0, VK_WHOLE_SIZE, b.view, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL}});
    s2 = cx.make_set(p, {{0, SI, VK_NULL_HANDLE, 0, VK_WHOLE_SIZE, b.view, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL},
                         {1, SI, VK_NULL_HANDLE, 0, VK_WHOLE_SIZE, c.view, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL}});
    unit = "Mpix/s";
    work = 2.0 * w * h / 1e6;
    note = fmt("%ux%u r32f, 2 passes (horizontal, vertical)", w, h);
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    PC h1{(i32)w, (i32)h, 1, 0}, v1{(i32)w, (i32)h, 0, 1};
    cx.dispatch(f.cb, p, s1, div_up(w, 16), div_up(h, 16), 1, &h1, sizeof h1);
    cx.compute_barrier(f.cb);
    cx.dispatch(f.cb, p, s2, div_up(w, 16), div_up(h, 16), 1, &v1, sizeof v1);
    f.run();
  }
  void validate(Ctx& cx) override {
    std::vector<float> got((size_t)w * h);
    cx.download_image(c, VK_IMAGE_LAYOUT_GENERAL, got.data(), got.size() * 4);
    static const float K[9] = {1, 8, 28, 56, 70, 56, 28, 8, 1};
    std::vector<float> src((size_t)w * h), mid((size_t)w * h);
    for (u32 y = 0; y < h; y++)
      for (u32 x = 0; x < w; x++) src[(size_t)y * w + x] = (float)((x * 7 + y * 13 + (x ^ y)) & 255);
    for (u32 y = 0; y < h; y++)
      for (u32 x = 0; x < w; x++) {
        float s = 0;
        for (int i = -4; i <= 4; i++) s += K[i + 4] * src[(size_t)y * w + (u32)std::clamp<int>((int)x + i, 0, (int)w - 1)];
        mid[(size_t)y * w + x] = s / 256.0f;
      }
    for (u32 y = 0; y < h; y++)
      for (u32 x = 0; x < w; x++) {
        float s = 0;
        for (int i = -4; i <= 4; i++) s += K[i + 4] * mid[(size_t)std::clamp<int>((int)y + i, 0, (int)h - 1) * w + x];
        s /= 256.0f;
        CHECK(std::fabs(got[(size_t)y * w + x] - s) <= 1e-3f, "blur(%u,%u) = %g, want %g", x, y, got[(size_t)y * w + x], s);
      }
  }
};
BENCH(Blur, "blur_gauss", 'A', "separable gaussian blur on storage images")

// ---------------------------------------------------------------------------------------------------------------
// histogram with shared memory and global atomics
struct Histogram : Bench {
  Pipe p;
  Buf data, bins;
  VkDescriptorSet set{};
  u32 words = 0, per_group = 4096;
  std::vector<u32> want;
  struct PC { u32 n_words, per_group; } pc{};
  void setup(Ctx& cx) override {
    u64 bytes = buf_bytes(cx, 64);
    words = (u32)(bytes / 4);
    data = cx.buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    bins = cx.buffer(256 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    std::vector<u32> v(words);
    Rng rng(17);
    want.assign(256, 0);
    for (auto& x : v) {
      u32 r = rng.next();
      // skewed bytes so some bins are hot
      x = (r & 0xFF) | ((((r >> 8) & 0xFF) & ((r >> 16) & 0xFF)) << 8) | ((r >> 4 & 0x3F) << 16) | (((r >> 24) | (r >> 28)) << 24);
      for (int k = 0; k < 4; k++) want[(x >> (8 * k)) & 255]++;
    }
    cx.upload(data, v);
    p = cx.compute("histogram.comp", {SSBO, SSBO}, 8);
    set = cx.make_set(p, {{0, SSBO, data.h}, {1, SSBO, bins.h}});
    pc = {words, per_group};
    unit = "GB/s";
    work = (double)bytes / 1e9;
    note = fmt("%llu MiB, 256 bins, shared + global atomics", (unsigned long long)(bytes >> 20));
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    vkCmdFillBuffer(f.cb, bins.h, 0, 1024, 0);
    cx.full_barrier(f.cb);
    cx.dispatch(f.cb, p, set, div_up(words, per_group), 1, 1, &pc, 8);
    f.run();
  }
  void validate(Ctx& cx) override {
    auto got = cx.download<u32>(bins, 256);
    for (int i = 0; i < 256; i++) CHECK(got[i] == want[i], "bin %d = %u, want %u", i, got[i], want[i]);
  }
};
BENCH(Histogram, "histogram", 'A', "256 bin histogram, shared and global atomics")

// ---------------------------------------------------------------------------------------------------------------
// radix_sort: LSD, 4 bit digits (8 passes), count / scan / scatter with subgroup ballots
struct RadixSort : Bench {
  Pipe pc_, ps_;
  ScanKit scan;
  Buf x0, a, b, counts, incl, sums;
  VkDescriptorSet cx0{}, cb_{}, ca_{}, sx0b{}, sba{}, sab{};
  u32 n = 0, nblocks = 0;
  std::vector<u32> keys;
  void setup(Ctx& cx) override {
    REQUIRE(cx.caps.subgroup_arith && cx.caps.subgroup_ballot && cx.caps.subgroup_basic, "subgroup ballot / arithmetic not offered for compute");
    REQUIRE(cx.caps.subgroup_size >= 4, "subgroup size below 4 (the kernels size their shared counters for 64 subgroups)");
    n = (u32)std::min<u64>(scaled(cx, 4u << 20, 4096, 256), 64u << 20);
    nblocks = n / 256;
    u32 nc = 16 * nblocks;   // counters, digit major
    u64 kb = (u64)n * 4;
    x0 = cx.buffer(kb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    a = cx.buffer(kb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    b = cx.buffer(kb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    counts = cx.buffer((u64)nc * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    incl = cx.buffer((u64)nc * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    sums = cx.buffer(4096 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    keys.resize(n);
    Rng rng(19);
    for (auto& k : keys) k = rng.next() ^ (rng.next() << 16);
    cx.upload(x0, keys);
    cx.fill(a, 0);
    cx.fill(b, 0);
    pc_ = cx.compute("rs_count.comp", {SSBO, SSBO}, 12);
    ps_ = cx.compute("rs_scatter.comp", {SSBO, SSBO, SSBO, SSBO}, 12);
    scan.setup(cx, counts, incl, sums, nc);
    cx0 = cx.make_set(pc_, {{0, SSBO, x0.h}, {1, SSBO, counts.h}});
    cb_ = cx.make_set(pc_, {{0, SSBO, b.h}, {1, SSBO, counts.h}});
    ca_ = cx.make_set(pc_, {{0, SSBO, a.h}, {1, SSBO, counts.h}});
    auto sc = [&](const Buf& in, const Buf& out) {
      return cx.make_set(ps_, {{0, SSBO, in.h}, {1, SSBO, out.h}, {2, SSBO, incl.h}, {3, SSBO, counts.h}});
    };
    sx0b = sc(x0, b);
    sba = sc(b, a);
    sab = sc(a, b);
    unit = "Mkeys/s";
    work = n / 1e6;
    note = fmt("%.2f M u32 keys, 8 passes of 4 bits", n / 1048576.0);
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    for (u32 pass = 0; pass < 8; pass++) {
      struct { u32 n, shift, nblocks; } pc{n, pass * 4, nblocks};
      VkDescriptorSet cs = pass == 0 ? cx0 : (pass & 1 ? cb_ : ca_);
      VkDescriptorSet ss = pass == 0 ? sx0b : (pass & 1 ? sba : sab);
      cx.dispatch(f.cb, pc_, cs, nblocks, 1, 1, &pc, 12);
      cx.compute_barrier(f.cb);
      scan.record(cx, f.cb);
      cx.compute_barrier(f.cb);
      cx.dispatch(f.cb, ps_, ss, nblocks, 1, 1, &pc, 12);
      if (pass < 7) cx.compute_barrier(f.cb);
    }
    f.run();
  }
  void validate(Ctx& cx) override {
    auto got = cx.download<u32>(a, n);
    std::vector<u32> want = keys;
    std::sort(want.begin(), want.end());
    for (u32 i = 0; i < n; i++) CHECK(got[i] == want[i], "sorted[%u] = %u, want %u", i, got[i], want[i]);
  }
};
BENCH(RadixSort, "radix_sort", 'A', "radix sort of u32 keys (count, scan, scatter; subgroup ballots)")

// ---------------------------------------------------------------------------------------------------------------
// fft: Stockham radix-2, one dispatch per stage, ping-pong
struct FFT : Bench {
  Pipe p;
  Buf x0, a, b;
  VkDescriptorSet s0{}, s1{}, s2{};
  u32 n = 0, L = 0;
  static constexpr u32 F[3] = {5, 12345, 1000001};
  static constexpr double AMP[3] = {1.0, 0.5, 0.25};
  void setup(Ctx& cx) override {
    L = 21;
    for (double sc = cx.opt.scale; sc >= 2 && L < 23; sc /= 2) L++;
    for (double sc = cx.opt.scale; sc <= 0.5 && L > 14; sc *= 2) L--;
    n = 1u << L;
    u64 bytes = (u64)n * 8;
    REQUIRE(bytes <= cx.props.limits.maxStorageBufferRange, "FFT buffer larger than maxStorageBufferRange");
    x0 = cx.buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    a = cx.buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    b = cx.buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    std::vector<float> v((size_t)n * 2);
    for (u32 i = 0; i < n; i++) {
      double re = 0, im = 0;
      for (int t = 0; t < 3; t++) {
        double ang = 2.0 * M_PI * (double)(((u64)F[t] * i) % n) / n;
        re += AMP[t] * std::cos(ang);
        im += AMP[t] * std::sin(ang);
      }
      v[(size_t)i * 2] = (float)re;
      v[(size_t)i * 2 + 1] = (float)im;
    }
    cx.upload(x0, v);
    cx.fill(a, 0);
    cx.fill(b, 0);
    p = cx.compute("fft.comp", {SSBO, SSBO}, 8);
    s0 = cx.make_set(p, {{0, SSBO, x0.h}, {1, SSBO, a.h}});
    s1 = cx.make_set(p, {{0, SSBO, a.h}, {1, SSBO, b.h}});
    s2 = cx.make_set(p, {{0, SSBO, b.h}, {1, SSBO, a.h}});
    unit = "GFLOP/s";
    work = 5.0 * n * L / 1e9;
    note = fmt("2^%u complex points, %u stages", L, L);
  }
  const Buf& result() const { return (L - 1 == 0 || ((L - 1) & 1)) ? (L - 1 == 0 ? a : b) : a; }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    for (u32 st = 0; st < L; st++) {
      struct { u32 n, ns; } pc{n, 1u << st};
      VkDescriptorSet set = st == 0 ? s0 : (st & 1 ? s1 : s2);
      cx.dispatch(f.cb, p, set, div_up(n / 2, 256), 1, 1, &pc, 8);
      if (st + 1 < L) cx.compute_barrier(f.cb);
    }
    f.run();
  }
  void validate(Ctx& cx) override {
    auto v = cx.download<float>(result(), (size_t)n * 2);
    for (u32 i = 0; i < n; i++) {
      double re = v[(size_t)i * 2], im = v[(size_t)i * 2 + 1];
      double wantre = 0;
      bool peak = false;
      for (int t = 0; t < 3; t++)
        if (i == F[t] % n) { wantre += AMP[t] * n; peak = true; }
      double err = std::hypot(re - wantre, im);
      double tol = (peak ? 2e-3 : 5e-4) * n;
      CHECK(err <= tol, "bin %u = (%g, %g), want (%g, 0), error %g > %g", i, re, im, wantre, err, tol);
    }
  }
};
BENCH(FFT, "fft", 'A', "Stockham radix-2 FFT, a dispatch per stage")

// ---------------------------------------------------------------------------------------------------------------
// i8_storage: 8 bit storage buffer reads
struct I8Storage : Bench {
  Pipe p;
  Buf in, out;
  VkDescriptorSet set{};
  u32 n_out = 0;
  std::vector<u32> want;
  void setup(Ctx& cx) override {
    REQUIRE(cx.caps.i8storage && cx.caps.int8, "storageBuffer8BitAccess / shaderInt8 not offered");
    u64 bytes = buf_bytes(cx, 64);
    n_out = (u32)(bytes / 16);
    in = cx.buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    out = cx.buffer((u64)n_out * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    std::vector<u8> v(bytes);
    Rng rng(23);
    for (auto& x : v) x = (u8)rng.next();
    want.assign(n_out, 0);
    for (u32 i = 0; i < n_out; i++)
      for (int k = 0; k < 16; k++) want[i] += v[(size_t)i * 16 + k];
    cx.upload(in, v.data(), v.size());
    cx.fill(out, 0xFFFFFFFFu);
    p = cx.compute("i8_storage.comp", {SSBO, SSBO}, 4);
    set = cx.make_set(p, {{0, SSBO, in.h}, {1, SSBO, out.h}});
    unit = "GB/s";
    work = (double)bytes / 1e9;
    note = fmt("%llu MiB read as uint8_t", (unsigned long long)(bytes >> 20));
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    cx.dispatch(f.cb, p, set, div_up(n_out, 256), 1, 1, &n_out, 4);
    f.run();
  }
  void validate(Ctx& cx) override {
    auto got = cx.download<u32>(out, n_out);
    for (u32 i = 0; i < n_out; i++) CHECK(got[i] == want[i], "sum[%u] = %u, want %u", i, got[i], want[i]);
  }
};
BENCH(I8Storage, "i8_storage", 'A', "8 bit storage buffer access (VK_KHR_8bit_storage)")

// ---------------------------------------------------------------------------------------------------------------
// f16_storage: 16 bit storage, f16vec4 loads and stores
struct F16Storage : Bench {
  Pipe p;
  Buf x, y, o;
  VkDescriptorSet set{};
  u32 n4 = 0;
  void setup(Ctx& cx) override {
    REQUIRE(cx.caps.f16storage && cx.caps.f16, "storageBuffer16BitAccess / shaderFloat16 not offered");
    u64 bytes = buf_bytes(cx, 32);
    n4 = (u32)(bytes / 8);
    x = cx.buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    y = cx.buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    o = cx.buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    std::vector<u16> vx(bytes / 2), vy(bytes / 2);
    for (size_t i = 0; i < vx.size(); i++) { vx[i] = f32_to_f16((float)(i & 255)); vy[i] = f32_to_f16((float)((i >> 2) & 255)); }
    cx.upload(x, vx);
    cx.upload(y, vy);
    cx.fill(o, 0);
    p = cx.compute("f16_storage.comp", {SSBO, SSBO, SSBO}, 4);
    set = cx.make_set(p, {{0, SSBO, x.h}, {1, SSBO, y.h}, {2, SSBO, o.h}});
    unit = "GB/s";
    work = 3.0 * bytes / 1e9;
    note = fmt("%llu MiB x 3 streams of f16vec4", (unsigned long long)(bytes >> 20));
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    cx.dispatch(f.cb, p, set, div_up(n4, 256), 1, 1, &n4, 4);
    f.run();
  }
  void validate(Ctx& cx) override {
    auto got = cx.download<u16>(o, (size_t)n4 * 4);
    for (size_t i = 0; i < got.size(); i++) {
      float want = 2.0f * (float)(i & 255) + (float)((i >> 2) & 255);
      CHECK(f16_to_f32(got[i]) == want, "o[%zu] = %g, want %g", i, f16_to_f32(got[i]), want);
    }
  }
};
BENCH(F16Storage, "f16_storage", 'A', "16 bit storage and f16vec4 arithmetic")

// ---------------------------------------------------------------------------------------------------------------
// i64_atomics: 64 bit atomicAdd / atomicMax on storage buffers
struct I64Atomics : Bench {
  Pipe p;
  Buf sums, maxes;
  VkDescriptorSet set{};
  u32 n = 0, reps = 1;
  struct PC { u32 n, salt; } pc{};
  void setup(Ctx& cx) override {
    REQUIRE(cx.caps.int64 && cx.caps.atomic64, "shaderInt64 / shaderBufferInt64Atomics not offered");
    // A size a slow implementation survives (64 bit atomics may be emulated with a lock per slot: Twilight needs about 0.7 s for
    // 80 k invocations and a longer dispatch gets the device reset by the GPU's watchdog); a probe sizes how many dispatches go
    // into one submission, so a fast GPU is timed over milliseconds.
    n = (u32)scaled(cx, 81920, 4096, 256);
    sums = cx.buffer(4096 * 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    maxes = cx.buffer(4096 * 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    p = cx.compute("i64_atomics.comp", {SSBO, SSBO}, 8);
    set = cx.make_set(p, {{0, SSBO, sums.h}, {1, SSBO, maxes.h}});
    pc = {n, 0x5bd1e995u};
    reps = reps_for(cx.probe_ms([&](VkCommandBuffer cb) { cx.dispatch(cb, p, set, div_up(n, 256), 1, 1, &pc, 8); }), 8.0, 256);
    unit = "Matomic/s";
    work = reps * 2.0 * n / 1e6;
    note = fmt("%.3f M invocations, 2 u64 atomics each, 4096 slots, %u dispatches per submit", n / 1048576.0, reps);
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    vkCmdFillBuffer(f.cb, sums.h, 0, 4096 * 8, 0);
    vkCmdFillBuffer(f.cb, maxes.h, 0, 4096 * 8, 0);
    cx.full_barrier(f.cb);
    for (u32 r = 0; r < reps; r++) {
      cx.dispatch(f.cb, p, set, div_up(n, 256), 1, 1, &pc, 8);
      if (r + 1 < reps) cx.compute_barrier(f.cb);
    }
    f.run();
  }
  void validate(Ctx& cx) override {
    std::vector<u64> ws(4096, 0), wm(4096, 0);
    for (u32 i = 0; i < n; i++) {
      u64 v = ((u64)i << 21) + (u64)(i ^ pc.salt);
      ws[i & 4095] += v * reps;   // every dispatch of the submit adds again; the max does not change
      u32 mi = (i * 7u) & 4095u;
      wm[mi] = std::max(wm[mi], v);
    }
    auto gs = cx.download<u64>(sums, 4096), gm = cx.download<u64>(maxes, 4096);
    for (int i = 0; i < 4096; i++) {
      CHECK(gs[i] == ws[i], "sums[%d] = %llu, want %llu", i, (unsigned long long)gs[i], (unsigned long long)ws[i]);
      CHECK(gm[i] == wm[i], "maxes[%d] = %llu, want %llu", i, (unsigned long long)gm[i], (unsigned long long)wm[i]);
    }
  }
};
BENCH(I64Atomics, "i64_atomics", 'A', "64 bit atomics on storage buffers (shaderBufferInt64Atomics)")

// ---------------------------------------------------------------------------------------------------------------
// bda_chase: pointer chasing through buffer device addresses
struct BdaChase : Bench {
  Pipe p;
  Buf nodes, starts, out;
  VkDescriptorSet set{};
  u32 threads = 0, hops = 64, m = 0;
  std::vector<u32> perm, start_idx;
  struct PC { u32 n, hops; } pc{};
  void setup(Ctx& cx) override {
    REQUIRE(cx.caps.bda, "bufferDeviceAddress not offered");
    u64 bytes = buf_bytes(cx, 64);
    m = (u32)(bytes / 16);
    threads = (u32)scaled(cx, 65536, 1024, 64);
    nodes = cx.buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Mem::Device, true);
    starts = cx.buffer((u64)threads * 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    out = cx.buffer((u64)threads * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    // a random single cycle (Sattolo)
    perm.resize(m);
    for (u32 i = 0; i < m; i++) perm[i] = i;
    Rng rng(29);
    for (u32 i = m - 1; i > 0; i--) std::swap(perm[i], perm[rng.below(i)]);
    std::vector<u32> next(m);
    for (u32 i = 0; i < m; i++) next[perm[i]] = perm[(i + 1) % m];   // cycle through the permutation order
    std::vector<u32> img((size_t)m * 4);
    for (u32 i = 0; i < m; i++) {
      u64 addr = nodes.addr + (u64)next[i] * 16;
      img[(size_t)i * 4 + 0] = (u32)addr;
      img[(size_t)i * 4 + 1] = (u32)(addr >> 32);
      img[(size_t)i * 4 + 2] = i * 7u + 1u;
      img[(size_t)i * 4 + 3] = 0;
    }
    cx.upload(nodes, img);
    next_ = next;
    std::vector<u32> st((size_t)threads * 2);
    start_idx.resize(threads);
    for (u32 t = 0; t < threads; t++) {
      u32 idx = rng.below(m);
      start_idx[t] = idx;
      u64 addr = nodes.addr + (u64)idx * 16;
      st[(size_t)t * 2] = (u32)addr;
      st[(size_t)t * 2 + 1] = (u32)(addr >> 32);
    }
    cx.upload(starts, st);
    cx.fill(out, 0xFFFFFFFFu);
    p = cx.compute("bda_chase.comp", {SSBO, SSBO}, 8);
    set = cx.make_set(p, {{0, SSBO, starts.h}, {1, SSBO, out.h}});
    pc = {threads, hops};
    unit = "Mhop/s";
    work = (double)threads * hops / 1e6;
    note = fmt("%u dependent loads x %u threads through a %llu MiB list", hops, threads, (unsigned long long)(bytes >> 20));
  }
  std::vector<u32> next_;
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    cx.dispatch(f.cb, p, set, div_up(threads, 64), 1, 1, &pc, 8);
    f.run();
  }
  void validate(Ctx& cx) override {
    auto got = cx.download<u32>(out, threads);
    for (u32 t = 0; t < threads; t++) {
      u32 idx = start_idx[t], s = 0;
      for (u32 h = 0; h < hops; h++) {
        s += idx * 7u + 1u;
        idx = next_[idx];
      }
      CHECK(got[t] == s, "chain %u sums to %u, want %u", t, got[t], s);
    }
  }
};
BENCH(BdaChase, "bda_chase", 'A', "pointer chasing through buffer device addresses (latency bound)")
