// A: compute shaders: memory bandwidth, tiled matrix multiply, subgroup reduce and scan, radix sort, histograms with shared and image
// atomics, n-body, mandelbrot, separable blur with image load / store, FFT, fp16 / int8 / int64 storage, texture sampling, bindless
// textures, atomic counters, pointer chasing. The inputs are small integers wherever the sums stay exact in float, so the
// CPU reference reproduces the result (or compares it within a stated tolerance where the arithmetic is not exact).
#include "bench.h"

static const char* const V460 = "#version 460 core\n";
static std::string src(const std::string& body) { return std::string(V460) + body; }

static u64 floor_pow2(u64 v) {
  u64 p = 1;
  while (p * 2 <= v) p *= 2;
  return p;
}

static std::vector<u32> random_words(size_t n, u64 seed) {
  Rng r(seed);
  std::vector<u32> v(n);
  for (auto& x : v) x = r.next() * 2654435761u + r.next();
  return v;
}

// ---------------------------------------------------------------------------------------------------------------
// memory bandwidth
struct MemCopy : Bench {
  GLuint p = 0;
  Buf in, out;
  u32 n4 = 0;
  std::vector<u32> data;
  void setup(Ctx& c) override {
    u64 bytes = mib_bytes(c, 64);
    n4 = (u32)(bytes / 16);
    data = random_words((size_t)n4 * 4, 1);
    in = c.buffer(bytes, data.data());
    out = c.buffer(bytes);
    p = c.compute(src(R"GLSL(
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer Src { vec4 src[]; };
layout(std430, binding = 1) writeonly buffer Dst { vec4 dst[]; };
layout(location = 0) uniform uint n;
void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i < n) dst[i] = src[i];
}
)GLSL"));
    unit = "GB/s";
    work = 2.0 * (double)bytes / 1e9;
    note = fmt("%.0f MiB read + %.0f MiB written, vec4", bytes / 1048576.0, bytes / 1048576.0);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    c.ssbo(0, in);
    c.ssbo(1, out);
    c.u1(p, 0, n4);
    c.dispatch(p, div_up(n4, 256));
    f.end();
  }
  void validate(Ctx& c) override {
    auto got = c.download<u32>(out, data.size());
    for (size_t i = 0; i < data.size(); i++) CHECK(got[i] == data[i], "word %zu = %08x, want %08x", i, got[i], data[i]);
  }
};
BENCH(MemCopy, "mem_copy", 'A', "vec4 buffer copy (read + write bandwidth)")

struct MemSaxpy : Bench {
  GLuint p = 0;
  Buf x, y, o;
  u32 n4 = 0;
  void setup(Ctx& c) override {
    u64 bytes = mib_bytes(c, 64);
    n4 = (u32)(bytes / 16);
    std::vector<float> xv((size_t)n4 * 4), yv((size_t)n4 * 4);
    for (size_t i = 0; i < xv.size(); i++) {
      xv[i] = (float)(i % 251);
      yv[i] = (float)(i % 127);
    }
    x = c.buffer(bytes, xv.data());
    y = c.buffer(bytes, yv.data());
    o = c.buffer(bytes);
    p = c.compute(src(R"GLSL(
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer X { vec4 x[]; };
layout(std430, binding = 1) readonly buffer Y { vec4 y[]; };
layout(std430, binding = 2) writeonly buffer O { vec4 o[]; };
layout(location = 0) uniform uint n;
layout(location = 1) uniform float a;
void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i < n) o[i] = a * x[i] + y[i];
}
)GLSL"));
    unit = "GB/s";
    work = 3.0 * (double)bytes / 1e9;
    note = fmt("%.0f MiB x 3 streams, vec4", bytes / 1048576.0);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    c.ssbo(0, x);
    c.ssbo(1, y);
    c.ssbo(2, o);
    c.u1(p, 0, n4);
    c.f1(p, 1, 3.0f);
    c.dispatch(p, div_up(n4, 256));
    f.end();
  }
  void validate(Ctx& c) override {
    auto got = c.download<float>(o, (size_t)n4 * 4);
    for (size_t i = 0; i < got.size(); i++) {
      float want = 3.0f * (float)(i % 251) + (float)(i % 127);
      CHECK(got[i] == want, "o[%zu] = %g, want %g", i, got[i], want);
    }
  }
};
BENCH(MemSaxpy, "mem_saxpy", 'A', "vec4 saxpy, three streams")

struct MemStrided : Bench {
  GLuint p = 0;
  Buf in, out;
  u32 n = 0;
  std::vector<u32> data;
  void setup(Ctx& c) override {
    n = (u32)floor_pow2(mib_bytes(c, 64) / 4);
    data.resize(n);
    for (u32 i = 0; i < n; i++) data[i] = i * 2654435761u;
    in = c.buffer((u64)n * 4, data.data());
    out = c.buffer((u64)n * 4);
    p = c.compute(src(R"GLSL(
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer In { uint src[]; };
layout(std430, binding = 1) writeonly buffer Out { uint dst[]; };
layout(location = 0) uniform uint n;       // a power of two
layout(location = 1) uniform uint stride;
void main() {
  // (a 2D grid: 64 MiB of words need 65536 groups, GL_MAX_COMPUTE_WORK_GROUP_COUNT is only guaranteed to be 65535)
  uint i = (gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x) * 256u + gl_LocalInvocationID.x;
  if (i < n) dst[i] = src[(i * stride) & (n - 1u)];
}
)GLSL"));
    unit = "GB/s";
    work = 2.0 * n * 4 / 1e9;
    note = fmt("%.0f MiB, stride 33 words", n * 4 / 1048576.0);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    c.ssbo(0, in);
    c.ssbo(1, out);
    c.u1(p, 0, n);
    c.u1(p, 1, 33);
    u32 groups = div_up(n, 256), gx = std::min(groups, 65535u);
    c.dispatch(p, gx, div_up(groups, gx));
    f.end();
  }
  void validate(Ctx& c) override {
    auto got = c.download<u32>(out, n);
    for (u32 i = 0; i < n; i++) {
      u32 want = data[(i * 33u) & (n - 1u)];
      CHECK(got[i] == want, "dst[%u] = %08x, want %08x", i, got[i], want);
    }
  }
};
BENCH(MemStrided, "mem_strided", 'A', "gather with stride 33 words (uncoalesced reads)")

// ---------------------------------------------------------------------------------------------------------------
struct MatMul : Bench {
  GLuint p = 0;
  Buf a, b, cbuf;
  u32 n = 0;
  std::vector<float> A, B;
  void setup(Ctx& c) override {
    n = 64 * (u32)std::min<long>(32, std::max<long>(1, std::lround(16 * std::cbrt(c.opt.scale))));
    A.resize((size_t)n * n);
    B.resize((size_t)n * n);
    for (u32 i = 0; i < n; i++)
      for (u32 j = 0; j < n; j++) {
        A[(size_t)i * n + j] = (float)((int)((i * 7 + j * 3) % 7) - 3);
        B[(size_t)i * n + j] = (float)((int)((i * 5 + j * 11) % 7) - 3);
      }
    a = c.buffer(A.size() * 4, A.data());
    b = c.buffer(B.size() * 4, B.data());
    cbuf = c.buffer(A.size() * 4);
    p = c.compute(src(R"GLSL(
// C = A * B (square, row-major), 64x64 block per workgroup, 16x16 threads each computing 4x4 outputs, shared-memory tiles.
layout(local_size_x = 16, local_size_y = 16) in;
layout(std430, binding = 0) readonly buffer A { float a[]; };
layout(std430, binding = 1) readonly buffer B { float b[]; };
layout(std430, binding = 2) writeonly buffer C { float c[]; };
layout(location = 0) uniform uint n;
const uint BM = 64u, BN = 64u, BK = 16u;
shared float As[16][65];
shared float Bs[16][64];
void main() {
  uint tx = gl_LocalInvocationID.x, ty = gl_LocalInvocationID.y;
  uint tid = ty * 16u + tx;
  uint row0 = gl_WorkGroupID.y * BM, col0 = gl_WorkGroupID.x * BN;
  float acc[4][4];
  for (uint i = 0u; i < 4u; i++)
    for (uint j = 0u; j < 4u; j++) acc[i][j] = 0.0;
  for (uint k0 = 0u; k0 < n; k0 += BK) {
    for (uint i = 0u; i < 4u; i++) {
      uint idx = tid + i * 256u;
      uint m = idx / BK, k = idx % BK;
      As[k][m] = a[(row0 + m) * n + k0 + k];
      uint kk = idx / BN, nn = idx % BN;
      Bs[kk][nn] = b[(k0 + kk) * n + col0 + nn];
    }
    memoryBarrierShared();
    barrier();
    for (uint k = 0u; k < BK; k++) {
      float ra[4], rb[4];
      for (uint i = 0u; i < 4u; i++) {
        ra[i] = As[k][ty + 16u * i];
        rb[i] = Bs[k][tx + 16u * i];
      }
      for (uint i = 0u; i < 4u; i++)
        for (uint j = 0u; j < 4u; j++) acc[i][j] += ra[i] * rb[j];
    }
    memoryBarrierShared();
    barrier();
  }
  for (uint i = 0u; i < 4u; i++)
    for (uint j = 0u; j < 4u; j++) c[(row0 + ty + 16u * i) * n + col0 + tx + 16u * j] = acc[i][j];
}
)GLSL"));
    unit = "GFLOP/s";
    work = 2.0 * n * n * (double)n / 1e9;
    note = fmt("%ux%u fp32, 64x64 tiles, 4x4 per thread", n, n);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    c.ssbo(0, a);
    c.ssbo(1, b);
    c.ssbo(2, cbuf);
    c.u1(p, 0, n);
    c.dispatch(p, n / 64, n / 64);
    f.end();
  }
  void validate(Ctx& c) override {
    auto got = c.download<float>(cbuf, (size_t)n * n);
    Rng rng(5);
    for (int t = 0; t < 12; t++) {
      u32 i = t == 0 ? 0 : t == 1 ? n - 1 : rng.below(n);
      for (u32 j = 0; j < n; j++) {
        double acc = 0;
        for (u32 k = 0; k < n; k++) acc += (double)A[(size_t)i * n + k] * (double)B[(size_t)k * n + j];
        CHECK(got[(size_t)i * n + j] == (float)acc, "C[%u][%u] = %g, want %g", i, j, got[(size_t)i * n + j], acc);
      }
    }
  }
};
BENCH(MatMul, "matmul_tiled", 'A', "fp32 matrix multiply, shared memory tiles")

// ---------------------------------------------------------------------------------------------------------------
// subgroup reduce / scan / sort (GL_KHR_shader_subgroup)
static void need_subgroups(Ctx& c, bool ballot = false) {
  c.require_ext("GL_KHR_shader_subgroup");
  (void)ballot;
}

struct Reduce : Bench {
  GLuint p = 0;
  Buf in, result;
  u32 n4 = 0;
  u32 want = 0;
  void setup(Ctx& c) override {
    need_subgroups(c);
    u64 bytes = mib_bytes(c, 64);
    n4 = (u32)(bytes / 16);
    auto data = random_words((size_t)n4 * 4, 2);
    for (u32 w : data) want += w;
    in = c.buffer(bytes, data.data());
    result = c.buffer(16);
    p = c.compute(src(R"GLSL(
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
// sum of all words (wrapping), subgroup add, one atomic per workgroup
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer In { uvec4 src[]; };
layout(std430, binding = 1) buffer Out { uint result[]; };
layout(location = 0) uniform uint n4;
shared uint sh[256];
void main() {
  uint sum = 0u;
  uint stride = gl_NumWorkGroups.x * 256u;
  for (uint i = gl_GlobalInvocationID.x; i < n4; i += stride) {
    uvec4 v = src[i];
    sum += v.x + v.y + v.z + v.w;
  }
  sum = subgroupAdd(sum);
  uint sg = gl_LocalInvocationIndex / gl_SubgroupSize;
  if (subgroupElect()) sh[sg] = sum;
  memoryBarrierShared();
  barrier();
  if (gl_LocalInvocationIndex == 0u) {
    uint t = 0u;
    uint nsg = (256u + gl_SubgroupSize - 1u) / gl_SubgroupSize;
    for (uint i = 0u; i < nsg; i++) t += sh[i];
    atomicAdd(result[0], t);
  }
}
)GLSL"));
    unit = "GB/s";
    work = (double)bytes / 1e9;
    note = fmt("%.0f MiB of words, subgroupAdd (subgroup size %d)", bytes / 1048576.0, c.subgroup_size);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    c.zero(result, 0, 4);
    c.ssbo(0, in);
    c.ssbo(1, result);
    c.u1(p, 0, n4);
    c.dispatch(p, std::min<u32>(2048, div_up(n4, 256)));
    f.end();
  }
  void validate(Ctx& c) override {
    auto got = c.download<u32>(result, 1);
    CHECK(got[0] == want, "sum = %08x, want %08x", got[0], want);
  }
};
BENCH(Reduce, "reduce_subgroup", 'A', "sum reduction with subgroupAdd")

// the three kernels of an inclusive scan of u32 words (per block scan, scan of the block sums, add of the block offsets)
static const char* const kScanBlock = R"GLSL(
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
// inclusive scan of 4096 words per workgroup (4 per thread); the block total goes to sums[block]
layout(local_size_x = 1024) in;
layout(std430, binding = 0) readonly buffer In { uvec4 src[]; };
layout(std430, binding = 1) writeonly buffer Out { uvec4 dst[]; };
layout(std430, binding = 2) writeonly buffer Sums { uint sums[]; };
layout(location = 0) uniform uint n4;
shared uint sh[1024];
void main() {
  uint gid = gl_GlobalInvocationID.x;
  uint sg = gl_LocalInvocationIndex / gl_SubgroupSize;
  uint nsg = (1024u + gl_SubgroupSize - 1u) / gl_SubgroupSize;
  uvec4 v = gid < n4 ? src[gid] : uvec4(0u);
  v.y += v.x;
  v.z += v.y;
  v.w += v.z;
  uint total = v.w;
  uint incl = subgroupInclusiveAdd(total);
  uint excl = incl - total;
  if (gl_SubgroupInvocationID == gl_SubgroupSize - 1u) sh[sg] = incl;
  memoryBarrierShared();
  barrier();
  if (gl_LocalInvocationIndex == 0u) {
    uint acc = 0u;
    for (uint i = 0u; i < nsg; i++) {
      uint t = sh[i];
      sh[i] = acc;
      acc += t;
    }
    sums[gl_WorkGroupID.x] = acc;
  }
  memoryBarrierShared();
  barrier();
  v += uvec4(sh[sg] + excl);
  if (gid < n4) dst[gid] = v;
}
)GLSL";

static const char* const kScanSums = R"GLSL(
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
// one workgroup: exclusive scan in place of up to 4096 block sums
layout(local_size_x = 1024) in;
layout(std430, binding = 0) buffer Sums { uvec4 s4[]; };
layout(location = 0) uniform uint n4;
shared uint sh[1024];
void main() {
  uint t = gl_LocalInvocationIndex;
  uint sg = t / gl_SubgroupSize;
  uint nsg = (1024u + gl_SubgroupSize - 1u) / gl_SubgroupSize;
  uvec4 v = t < n4 ? s4[t] : uvec4(0u);
  uvec4 e = uvec4(0u, v.x, v.x + v.y, v.x + v.y + v.z);
  uint total = e.w + v.w;
  uint incl = subgroupInclusiveAdd(total);
  uint excl = incl - total;
  if (gl_SubgroupInvocationID == gl_SubgroupSize - 1u) sh[sg] = incl;
  memoryBarrierShared();
  barrier();
  if (t == 0u) {
    uint acc = 0u;
    for (uint i = 0u; i < nsg; i++) {
      uint x = sh[i];
      sh[i] = acc;
      acc += x;
    }
  }
  memoryBarrierShared();
  barrier();
  e += uvec4(sh[sg] + excl);
  if (t < n4) s4[t] = e;
}
)GLSL";

static const char* const kScanAdd = R"GLSL(
layout(local_size_x = 1024) in;
layout(std430, binding = 0) buffer Data { uvec4 dst[]; };
layout(std430, binding = 1) readonly buffer Sums { uint sums[]; };
layout(location = 0) uniform uint n4;
void main() {
  uint gid = gl_GlobalInvocationID.x;
  if (gid < n4) dst[gid] += uvec4(sums[gl_WorkGroupID.x]);
}
)GLSL";

struct Scan : Bench {
  GLuint pb = 0, ps = 0, pa = 0;
  Buf in, out, sums;
  u32 n = 0;
  std::vector<u32> data;
  void setup(Ctx& c) override {
    need_subgroups(c);
    n = (u32)std::min<u64>(16u << 20, floor_pow2(mib_bytes(c, 64) / 4));   // up to 4096 blocks of 4096 words
    n = std::max<u32>(n, 4096);
    data = random_words(n, 3);
    in = c.buffer((u64)n * 4, data.data());
    out = c.buffer((u64)n * 4);
    sums = c.buffer(4096 * 4);
    pb = c.compute(src(kScanBlock));
    ps = c.compute(src(kScanSums));
    pa = c.compute(src(kScanAdd));
    unit = "GB/s";
    work = (double)n * 4 / 1e9;
    note = fmt("%.0f MiB of words, subgroup inclusive scan, 3 dispatches", n * 4 / 1048576.0);
  }
  void iterate(Ctx& c, Sample& s) override {
    u32 n4 = n / 4, blocks = n / 4096;
    Frame f(c, s);
    c.ssbo(0, in);
    c.ssbo(1, out);
    c.ssbo(2, sums);
    c.u1(pb, 0, n4);
    c.dispatch(pb, blocks);
    c.barrier();
    c.ssbo(0, sums);
    c.u1(ps, 0, div_up(blocks, 4));
    c.dispatch(ps, 1);
    c.barrier();
    c.ssbo(0, out);
    c.ssbo(1, sums);
    c.u1(pa, 0, n4);
    c.dispatch(pa, div_up(n4, 1024));
    f.end();
  }
  void validate(Ctx& c) override {
    auto got = c.download<u32>(out, n);
    u32 acc = 0;
    for (u32 i = 0; i < n; i++) {
      acc += data[i];
      CHECK(got[i] == acc, "scan[%u] = %08x, want %08x", i, got[i], acc);
    }
  }
};
BENCH(Scan, "scan_subgroup", 'A', "inclusive prefix scan with subgroup ops (3 dispatches)")

struct RadixSort : Bench {
  GLuint pc = 0, pb = 0, ps = 0, pa = 0, psc = 0;
  Buf keys[2], counts, incl, sums;
  u32 n = 0, nblocks = 0;
  std::vector<u32> data, ref;
  void setup(Ctx& c) override {
    need_subgroups(c);
    n = (u32)(scaled(c, 1 << 20, 1 << 14, 4096));
    n = std::min<u32>(n, 1u << 22);
    nblocks = n / 256;
    data = random_words(n, 4);
    ref = data;
    std::sort(ref.begin(), ref.end());
    keys[0] = c.buffer((u64)n * 4, data.data());
    keys[1] = c.buffer((u64)n * 4);
    counts = c.buffer((u64)16 * nblocks * 4);
    incl = c.buffer((u64)16 * nblocks * 4);
    sums = c.buffer(4096 * 4);
    pc = c.compute(src(R"GLSL(
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_ballot : require
// radix sort pass, step 1: per workgroup (256 keys) digit counts, 4 bit digits, written digit-major: counts[digit * nblocks + block]
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer Keys { uint keys[]; };
layout(std430, binding = 1) writeonly buffer Counts { uint counts[]; };
layout(location = 0) uniform uint shift;
layout(location = 1) uniform uint nblocks;
shared uint cnt[256][16];
void main() {
  uint t = gl_LocalInvocationIndex;
  uint sg = t / gl_SubgroupSize;
  uint nsg = (256u + gl_SubgroupSize - 1u) / gl_SubgroupSize;
  uint d = (keys[gl_GlobalInvocationID.x] >> shift) & 15u;
  for (uint k = t; k < nsg * 16u; k += 256u) cnt[k / 16u][k % 16u] = 0u;
  memoryBarrierShared();
  barrier();
  for (uint v = 0u; v < 16u; v++) {
    uvec4 m = subgroupBallot(d == v);
    uint c = subgroupBallotBitCount(m);
    if (subgroupElect()) cnt[sg][v] = c;
  }
  memoryBarrierShared();
  barrier();
  if (t < 16u) {
    uint s = 0u;
    for (uint i = 0u; i < nsg; i++) s += cnt[i][t];
    counts[t * nblocks + gl_WorkGroupID.x] = s;
  }
}
)GLSL"));
    psc = c.compute(src(R"GLSL(
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_ballot : require
// radix sort pass, step 3: stable scatter; the position is the scanned count of (digit, block) plus the rank inside the block
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer In { uint keys_in[]; };
layout(std430, binding = 1) writeonly buffer Out { uint keys_out[]; };
layout(std430, binding = 2) readonly buffer Incl { uint incl[]; };
layout(std430, binding = 3) readonly buffer Counts { uint counts[]; };
layout(location = 0) uniform uint shift;
layout(location = 1) uniform uint nblocks;
shared uint cnt[256][16];
shared uint pre[256][16];
void main() {
  uint t = gl_LocalInvocationIndex;
  uint sg = t / gl_SubgroupSize;
  uint nsg = (256u + gl_SubgroupSize - 1u) / gl_SubgroupSize;
  uint key = keys_in[gl_GlobalInvocationID.x];
  uint d = (key >> shift) & 15u;
  for (uint k = t; k < nsg * 16u; k += 256u) cnt[k / 16u][k % 16u] = 0u;
  memoryBarrierShared();
  barrier();
  uint rank = 0u;
  for (uint v = 0u; v < 16u; v++) {
    uvec4 m = subgroupBallot(d == v);
    uint c = subgroupBallotBitCount(m);
    if (d == v) rank = subgroupBallotExclusiveBitCount(m);
    if (subgroupElect()) cnt[sg][v] = c;
  }
  memoryBarrierShared();
  barrier();
  if (t < 16u) {
    uint a = 0u;
    for (uint s = 0u; s < nsg; s++) {
      uint x = cnt[s][t];
      pre[s][t] = a;
      a += x;
    }
  }
  memoryBarrierShared();
  barrier();
  uint slot = d * nblocks + gl_WorkGroupID.x;
  uint base = incl[slot] - counts[slot];
  keys_out[base + pre[sg][d] + rank] = key;
}
)GLSL"));
    pb = c.compute(src(kScanBlock));
    ps = c.compute(src(kScanSums));
    pa = c.compute(src(kScanAdd));
    unit = "Mkey/s";
    work = n / 1e6;
    note = fmt("%u u32 keys, 8 passes of 4 bits (count, 3 scan dispatches, scatter)", n);
  }
  void iterate(Ctx& c, Sample& s) override {
    u32 nc = 16 * nblocks, nc4 = nc / 4, cblocks = div_up(nc4, 1024);
    Frame f(c, s);
    c.upload(keys[0], data.data(), (u64)n * 4);
    for (u32 pass = 0; pass < 8; pass++) {
      const Buf& kin = keys[pass & 1];
      const Buf& kout = keys[(pass & 1) ^ 1];
      c.ssbo(0, kin);
      c.ssbo(1, counts);
      c.u1(pc, 0, pass * 4);
      c.u1(pc, 1, nblocks);
      c.dispatch(pc, nblocks);
      c.barrier();
      c.ssbo(0, counts);
      c.ssbo(1, incl);
      c.ssbo(2, sums);
      c.u1(pb, 0, nc4);
      c.dispatch(pb, cblocks);
      c.barrier();
      c.ssbo(0, sums);
      c.u1(ps, 0, div_up(cblocks, 4));
      c.dispatch(ps, 1);
      c.barrier();
      c.ssbo(0, incl);
      c.ssbo(1, sums);
      c.u1(pa, 0, nc4);
      c.dispatch(pa, div_up(nc4, 1024));
      c.barrier();
      c.ssbo(0, kin);
      c.ssbo(1, kout);
      c.ssbo(2, incl);
      c.ssbo(3, counts);
      c.u1(psc, 0, pass * 4);
      c.u1(psc, 1, nblocks);
      c.dispatch(psc, nblocks);
      c.barrier();
    }
    f.end();
  }
  void validate(Ctx& c) override {
    auto got = c.download<u32>(keys[0], n);
    for (u32 i = 0; i < n; i++) CHECK(got[i] == ref[i], "sorted[%u] = %08x, want %08x", i, got[i], ref[i]);
  }
};
BENCH(RadixSort, "radix_sort", 'A', "radix sort of u32 keys (count, scan, scatter; subgroup ballots)")

// ---------------------------------------------------------------------------------------------------------------
struct Histogram : Bench {
  GLuint p = 0;
  Buf in, bins;
  u32 n = 0;
  std::vector<u32> ref;
  void setup(Ctx& c) override {
    n = (u32)(mib_bytes(c, 64) / 4);
    auto data = random_words(n, 6);
    ref.assign(256, 0);
    for (u32 w : data)
      for (int k = 0; k < 4; k++) ref[(w >> (8 * k)) & 255]++;
    in = c.buffer((u64)n * 4, data.data());
    bins = c.buffer(256 * 4);
    p = c.compute(src(R"GLSL(
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer Data { uint words[]; };
layout(std430, binding = 1) buffer Hist { uint bins[256]; };
layout(location = 0) uniform uint n_words;
layout(location = 1) uniform uint per_group;   // words per workgroup
shared uint local_bins[256];
void main() {
  uint t = gl_LocalInvocationIndex;
  local_bins[t] = 0u;
  memoryBarrierShared();
  barrier();
  uint base = gl_WorkGroupID.x * per_group;
  for (uint k = t; k < per_group; k += 256u) {
    uint idx = base + k;
    if (idx < n_words) {
      uint w = words[idx];
      atomicAdd(local_bins[w & 255u], 1u);
      atomicAdd(local_bins[(w >> 8) & 255u], 1u);
      atomicAdd(local_bins[(w >> 16) & 255u], 1u);
      atomicAdd(local_bins[w >> 24], 1u);
    }
  }
  memoryBarrierShared();
  barrier();
  uint v = local_bins[t];
  if (v != 0u) atomicAdd(bins[t], v);
}
)GLSL"));
    unit = "GB/s";
    work = (double)n * 4 / 1e9;
    note = fmt("%.0f MiB of words, 256 bins, shared + global atomics", n * 4 / 1048576.0);
  }
  void iterate(Ctx& c, Sample& s) override {
    const u32 per_group = 16384;
    Frame f(c, s);
    c.zero(bins);
    c.ssbo(0, in);
    c.ssbo(1, bins);
    c.u1(p, 0, n);
    c.u1(p, 1, per_group);
    c.dispatch(p, div_up(n, per_group));
    f.end();
  }
  void validate(Ctx& c) override {
    auto got = c.download<u32>(bins, 256);
    for (int i = 0; i < 256; i++) CHECK(got[i] == ref[i], "bin %d = %u, want %u", i, got[i], ref[i]);
  }
};
BENCH(Histogram, "histogram", 'A', "256 bin histogram, shared and global atomics")

struct ImageAtomics : Bench {
  GLuint p = 0;
  Buf in;
  Tex hist;
  u32 n = 0;
  std::vector<u32> ref;
  void setup(Ctx& c) override {
    c.require_ext("GL_ARB_shader_image_load_store");
    n = (u32)(mib_bytes(c, 32) / 4);
    auto data = random_words(n, 7);
    ref.assign(65536, 0);
    for (u32 w : data) ref[(w & 255) + 256 * ((w >> 8) & 255)]++;
    in = c.buffer((u64)n * 4, data.data());
    hist = c.tex2d(GL_R32UI, 256, 256);
    p = c.compute(src(R"GLSL(
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer Data { uint words[]; };
layout(r32ui, binding = 0) uniform coherent uimage2D hist;
layout(location = 0) uniform uint n;
void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i < n) {
    uint w = words[i];
    imageAtomicAdd(hist, ivec2(int(w & 255u), int((w >> 8) & 255u)), 1u);
  }
}
)GLSL"));
    unit = "Gatomic/s";
    work = n / 1e9;
    note = fmt("%u words into a 256x256 r32ui image (imageAtomicAdd)", n);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    u32 zero = 0;
    gl.ClearTexImage(hist.id, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, &zero);
    c.ssbo(0, in);
    gl.BindImageTexture(0, hist.id, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
    c.u1(p, 0, n);
    c.dispatch(p, div_up(n, 256));
    f.end();
  }
  void validate(Ctx& c) override {
    std::vector<u32> got(65536);
    c.download(hist, GL_RED_INTEGER, GL_UNSIGNED_INT, got.data(), got.size() * 4);
    for (size_t i = 0; i < got.size(); i++) CHECK(got[i] == ref[i], "bin %zu = %u, want %u", i, got[i], ref[i]);
  }
};
BENCH(ImageAtomics, "image_atomics", 'A', "imageAtomicAdd histogram into an r32ui image")

struct AtomicCounters : Bench {
  GLuint p = 0;
  Buf ctr, out;
  u32 n = 0;
  void setup(Ctx& c) override {
    c.require_ext("GL_ARB_shader_atomic_counters");
    n = (u32)(scaled(c, 1 << 22, 4096, 256));
    ctr = c.buffer(16);
    out = c.buffer((u64)n * 4);
    p = c.compute(src(R"GLSL(
layout(local_size_x = 256) in;
layout(binding = 0, offset = 0) uniform atomic_uint ctr;
layout(std430, binding = 0) writeonly buffer Out { uint outv[]; };
layout(location = 0) uniform uint n;
void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i < n) outv[i] = atomicCounterIncrement(ctr);
}
)GLSL"));
    unit = "Gatomic/s";
    work = n / 1e9;
    note = fmt("%u invocations increment one atomic counter", n);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    c.zero(ctr, 0, 16);
    gl.BindBufferBase(GL_ATOMIC_COUNTER_BUFFER, 0, ctr.id);
    c.ssbo(0, out);
    c.u1(p, 0, n);
    c.dispatch(p, div_up(n, 256));
    f.end();
  }
  void validate(Ctx& c) override {
    auto got = c.download<u32>(out, n);
    std::vector<u8> seen(n, 0);
    for (u32 i = 0; i < n; i++) {
      CHECK(got[i] < n, "counter value %u out of range at %u", got[i], i);
      CHECK(!seen[got[i]], "counter value %u returned twice", got[i]);
      seen[got[i]] = 1;
    }
    auto cv = c.download<u32>(ctr, 1);
    CHECK(cv[0] == n, "the counter ends at %u, want %u", cv[0], n);
  }
};
BENCH(AtomicCounters, "atomic_counters", 'A', "atomicCounterIncrement from every invocation (one contended counter)")

// ---------------------------------------------------------------------------------------------------------------
struct NBody : Bench {
  GLuint p = 0;
  Buf pos, acc;
  u32 n = 0;
  std::vector<float> P;
  void setup(Ctx& c) override {
    n = (u32)scaled(c, 16384, 1024, 256);
    n = std::min<u32>(n, 65536);
    Rng rng(8);
    P.resize((size_t)n * 4);
    for (u32 i = 0; i < n; i++) {
      P[i * 4 + 0] = rng.unit() * 2 - 1;
      P[i * 4 + 1] = rng.unit() * 2 - 1;
      P[i * 4 + 2] = rng.unit() * 2 - 1;
      P[i * 4 + 3] = 0.5f + rng.unit();
    }
    pos = c.buffer(P.size() * 4, P.data());
    acc = c.buffer(P.size() * 4);
    p = c.compute(src(R"GLSL(
// all pairs, shared memory tiles, ALU bound
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer Pos { vec4 pos[]; };
layout(std430, binding = 1) writeonly buffer Acc { vec4 acc[]; };
layout(location = 0) uniform uint n;
layout(location = 1) uniform float eps2;
shared vec4 tile[256];
void main() {
  uint i = gl_GlobalInvocationID.x;
  vec4 pi = pos[i];
  vec3 a = vec3(0.0);
  for (uint base = 0u; base < n; base += 256u) {
    tile[gl_LocalInvocationID.x] = pos[base + gl_LocalInvocationID.x];
    memoryBarrierShared();
    barrier();
    for (uint j = 0u; j < 256u; j++) {
      vec4 pj = tile[j];
      vec3 d = pj.xyz - pi.xyz;
      float r2 = dot(d, d) + eps2;
      float inv = inversesqrt(r2);
      a += d * (pj.w * inv * inv * inv);
    }
    memoryBarrierShared();
    barrier();
  }
  acc[i] = vec4(a, 0.0);
}
)GLSL"));
    unit = "GFLOP/s";
    work = 20.0 * n * (double)n / 1e9;
    note = fmt("%u bodies, all pairs, 20 flops per interaction", n);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    c.ssbo(0, pos);
    c.ssbo(1, acc);
    c.u1(p, 0, n);
    c.f1(p, 1, 0.01f);
    c.dispatch(p, n / 256);
    f.end();
  }
  void validate(Ctx& c) override {
    auto got = c.download<float>(acc, (size_t)n * 4);
    Rng rng(9);
    for (int t = 0; t < 64; t++) {
      u32 i = rng.below(n);
      double ax = 0, ay = 0, az = 0;
      for (u32 j = 0; j < n; j++) {
        double dx = P[j * 4] - P[i * 4], dy = P[j * 4 + 1] - P[i * 4 + 1], dz = P[j * 4 + 2] - P[i * 4 + 2];
        double r2 = dx * dx + dy * dy + dz * dz + 0.01;
        double inv = 1.0 / std::sqrt(r2);
        double w = P[j * 4 + 3] * inv * inv * inv;
        ax += dx * w;
        ay += dy * w;
        az += dz * w;
      }
      double want[3] = {ax, ay, az};
      for (int k = 0; k < 3; k++) {
        double g = got[i * 4 + k];
        CHECK(std::fabs(g - want[k]) <= 2e-3 * std::max(1.0, std::fabs(want[k])), "acc[%u].%c = %g, want %g", i, "xyz"[k], g, want[k]);
      }
    }
  }
};
BENCH(NBody, "nbody", 'A', "all pairs n-body, ALU bound")

struct Mandelbrot : Bench {
  GLuint p = 0;
  Buf out;
  u32 w = 0, h = 0, max_iter = 256;
  float x0 = -2.2f, y0 = -1.5f, dx = 0;
  std::vector<u32> got;
  void setup(Ctx& c) override {
    w = h = (u32)(16 * std::llround(1024.0 / 16.0 * std::sqrt(c.opt.scale)));
    w = h = std::max(w, 256u);
    dx = 3.0f / (float)w;
    out = c.buffer((u64)w * h * 4);
    p = c.compute(src(R"GLSL(
// escape time iteration counts: ALU bound with divergence
layout(local_size_x = 16, local_size_y = 16) in;
layout(std430, binding = 0) writeonly buffer Out { uint iters[]; };
layout(location = 0) uniform uint w;
layout(location = 1) uniform uint h;
layout(location = 2) uniform uint max_iter;
layout(location = 3) uniform float x0;
layout(location = 4) uniform float y0;
layout(location = 5) uniform float dx;
void main() {
  uint x = gl_GlobalInvocationID.x, y = gl_GlobalInvocationID.y;
  if (x >= w || y >= h) return;
  float cr = x0 + float(x) * dx, ci = y0 + float(y) * dx;
  float zr = 0.0, zi = 0.0;
  uint it = 0u;
  while (it < max_iter && zr * zr + zi * zi <= 4.0) {
    float t = zr * zr - zi * zi + cr;
    zi = 2.0 * zr * zi + ci;
    zr = t;
    it++;
  }
  iters[y * w + x] = it;
}
)GLSL"));
    unit = "Giter/s";
    work = 1;   // refined by validate (the iterations the image needs)
    note = fmt("%ux%u, up to %u iterations", w, h, max_iter);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    c.ssbo(0, out);
    c.u1(p, 0, w);
    c.u1(p, 1, h);
    c.u1(p, 2, max_iter);
    c.f1(p, 3, x0);
    c.f1(p, 4, y0);
    c.f1(p, 5, dx);
    c.dispatch(p, div_up(w, 16), div_up(h, 16));
    f.end();
  }
  void validate(Ctx& c) override {
    got = c.download<u32>(out, (size_t)w * h);
    size_t bad = 0;
    double total = 0;
    for (u32 y = 0; y < h; y++)
      for (u32 x = 0; x < w; x++) {
        float cr = x0 + (float)x * dx, ci = y0 + (float)y * dx, zr = 0, zi = 0;
        u32 it = 0;
        while (it < max_iter && zr * zr + zi * zi <= 4.0f) {
          float t = zr * zr - zi * zi + cr;
          zi = 2.0f * zr * zi + ci;
          zr = t;
          it++;
        }
        u32 g = got[(size_t)y * w + x];
        total += g;
        if (std::abs((i32)g - (i32)it) > 2) bad++;
      }
    // fused multiply-adds change a few escape times near the set's boundary: the image must still agree almost everywhere
    CHECK(bad * 100 <= (size_t)w * h, "%zu of %zu pixels differ from the CPU escape times by more than 2", bad, (size_t)w * h);
    work = total / 1e9;
  }
};
BENCH(Mandelbrot, "mandelbrot", 'A', "escape time fractal (ALU bound, divergent)")

struct Blur : Bench {
  GLuint p = 0;
  Tex a, t, b;
  int w = 0, h = 0;
  std::vector<float> in;
  void setup(Ctx& c) override {
    c.require_ext("GL_ARB_shader_image_load_store");
    w = h = (int)(16 * std::llround(2048.0 / 16.0 * std::sqrt(c.opt.scale)));
    w = h = std::max(w, 256);
    in.resize((size_t)w * h);
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++) in[(size_t)y * w + x] = (float)((x * 7 + y * 13) & 15);
    a = c.tex2d(GL_R32F, w, h);
    t = c.tex2d(GL_R32F, w, h);
    b = c.tex2d(GL_R32F, w, h);
    c.upload(a, GL_RED, GL_FLOAT, in.data());
    p = c.compute(src(R"GLSL(
// separable 9 tap binomial filter on r32f storage images (weights are dyadic: exact for small integer inputs)
layout(local_size_x = 16, local_size_y = 16) in;
layout(r32f, binding = 0) uniform readonly image2D src;
layout(r32f, binding = 1) uniform writeonly image2D dst;
layout(location = 0) uniform int w;
layout(location = 1) uniform int h;
layout(location = 2) uniform int dx;
layout(location = 3) uniform int dy;
const float K[9] = float[](1.0, 8.0, 28.0, 56.0, 70.0, 56.0, 28.0, 8.0, 1.0);
void main() {
  ivec2 c = ivec2(gl_GlobalInvocationID.xy);
  if (c.x >= w || c.y >= h) return;
  float s = 0.0;
  for (int i = -4; i <= 4; i++) {
    ivec2 q = clamp(c + ivec2(dx, dy) * i, ivec2(0), ivec2(w - 1, h - 1));
    s += K[i + 4] * imageLoad(src, q).x;
  }
  imageStore(dst, c, vec4(s / 256.0));
}
)GLSL"));
    unit = "Gpix/s";
    work = 2.0 * w * h / 1e9;
    note = fmt("%dx%d r32f, two passes of a 9 tap filter", w, h);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    gl.UseProgram(p);
    gl.ProgramUniform1i(p, 0, w);
    gl.ProgramUniform1i(p, 1, h);
    gl.BindImageTexture(0, a.id, 0, GL_FALSE, 0, GL_READ_ONLY, GL_R32F);
    gl.BindImageTexture(1, t.id, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
    gl.ProgramUniform1i(p, 2, 1);
    gl.ProgramUniform1i(p, 3, 0);
    gl.DispatchCompute(div_up(w, 16), div_up(h, 16), 1);
    c.barrier();
    gl.BindImageTexture(0, t.id, 0, GL_FALSE, 0, GL_READ_ONLY, GL_R32F);
    gl.BindImageTexture(1, b.id, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
    gl.ProgramUniform1i(p, 2, 0);
    gl.ProgramUniform1i(p, 3, 1);
    gl.DispatchCompute(div_up(w, 16), div_up(h, 16), 1);
    f.end();
  }
  void validate(Ctx& c) override {
    static const float K[9] = {1, 8, 28, 56, 70, 56, 28, 8, 1};
    std::vector<float> tmp(in.size()), ref(in.size());
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++) {
        float s = 0;
        for (int i = -4; i <= 4; i++) s += K[i + 4] * in[(size_t)y * w + std::clamp(x + i, 0, w - 1)];
        tmp[(size_t)y * w + x] = s / 256.0f;
      }
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++) {
        float s = 0;
        for (int i = -4; i <= 4; i++) s += K[i + 4] * tmp[(size_t)std::clamp(y + i, 0, h - 1) * w + x];
        ref[(size_t)y * w + x] = s / 256.0f;
      }
    std::vector<float> got(in.size());
    c.download(b, GL_RED, GL_FLOAT, got.data(), got.size() * 4);
    for (size_t i = 0; i < got.size(); i++) CHECK(got[i] == ref[i], "blur[%zu,%zu] = %g, want %g", i % w, i / w, got[i], ref[i]);
  }
};
BENCH(Blur, "blur_gauss", 'A', "separable gaussian blur on storage images (imageLoad / imageStore)")

struct FFT : Bench {
  GLuint p = 0;
  Buf x[2];
  u32 n = 0, stages = 0;
  std::vector<float> data;
  void setup(Ctx& c) override {
    n = (u32)floor_pow2(scaled(c, 1 << 20, 1 << 12));
    n = std::min<u32>(n, 1u << 22);
    stages = 0;
    while ((1u << stages) < n) stages++;
    Rng rng(10);
    data.resize((size_t)n * 2);
    for (auto& v : data) v = rng.unit() * 2 - 1;
    x[0] = c.buffer((u64)n * 8, data.data());
    x[1] = c.buffer((u64)n * 8);
    p = c.compute(src(R"GLSL(
// one Stockham radix-2 stage (ns = 1, 2, 4, ...), forward transform, natural order output
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer In { vec2 xin[]; };
layout(std430, binding = 1) writeonly buffer Out { vec2 xout[]; };
layout(location = 0) uniform uint n;
layout(location = 1) uniform uint ns;
void main() {
  uint j = gl_GlobalInvocationID.x;
  uint half_n = n / 2u;
  if (j >= half_n) return;
  uint k = j & (ns - 1u);
  float ang = -3.14159265358979323846 * float(k) / float(ns);
  vec2 tw = vec2(cos(ang), sin(ang));
  vec2 a = xin[j];
  vec2 b = xin[j + half_n];
  vec2 bt = vec2(b.x * tw.x - b.y * tw.y, b.x * tw.y + b.y * tw.x);
  uint o0 = (j / ns) * 2u * ns + k;
  xout[o0] = a + bt;
  xout[o0 + ns] = a - bt;
}
)GLSL"));
    unit = "GFLOP/s";
    work = 5.0 * n * stages / 1e9;
    note = fmt("%u point complex FFT, %u Stockham radix-2 stages", n, stages);
  }
  const Buf& result() const { return x[stages & 1]; }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    c.upload(x[0], data.data(), (u64)n * 8);
    c.u1(p, 0, n);
    for (u32 st = 0; st < stages; st++) {
      c.ssbo(0, x[st & 1]);
      c.ssbo(1, x[(st & 1) ^ 1]);
      c.u1(p, 1, 1u << st);
      c.dispatch(p, div_up(n / 2, 256));
      if (st + 1 < stages) c.barrier();
    }
    f.end();
  }
  void validate(Ctx& c) override {
    auto got = c.download<float>(result(), (size_t)n * 2);
    double rms = 0;
    for (float v : data) rms += (double)v * v;
    rms = std::sqrt(rms);
    Rng rng(11);
    for (int t = 0; t < 8; t++) {
      u32 k = t == 0 ? 0 : t == 1 ? n / 2 : rng.below(n);
      double re = 0, im = 0;
      for (u32 j = 0; j < n; j++) {
        double ang = -2.0 * M_PI * (double)((u64)j * k % n) / n;
        double cr = std::cos(ang), ci = std::sin(ang);
        re += data[j * 2] * cr - data[j * 2 + 1] * ci;
        im += data[j * 2] * ci + data[j * 2 + 1] * cr;
      }
      double er = std::fabs(got[k * 2] - re), ei = std::fabs(got[k * 2 + 1] - im);
      CHECK(er <= 1e-4 * rms && ei <= 1e-4 * rms, "X[%u] = (%g, %g), want (%g, %g)", k, got[k * 2], got[k * 2 + 1], re, im);
    }
  }
};
BENCH(FFT, "fft", 'A', "Stockham radix-2 FFT, a dispatch per stage")

// ---------------------------------------------------------------------------------------------------------------
// reduced precision storage and 64 bit atomics
struct F16Storage : Bench {
  GLuint p = 0;
  Buf x, y, o;
  u32 n4 = 0;
  std::vector<u16> xv, yv;
  void setup(Ctx& c) override {
    std::string ext;
    if (c.has_ext("GL_AMD_gpu_shader_half_float")) ext = "#extension GL_AMD_gpu_shader_half_float : require\n";
    else if (c.has_ext("GL_EXT_shader_explicit_arithmetic_types_float16")) ext = "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n";
    else if (c.has_ext("GL_NV_gpu_shader5")) ext = "#extension GL_NV_gpu_shader5 : require\n";
    else throw Unsupported("no 16 bit float arithmetic extension (GL_AMD_gpu_shader_half_float, GL_EXT_shader_explicit_arithmetic_types_float16, GL_NV_gpu_shader5)");
    u64 bytes = mib_bytes(c, 64);
    n4 = (u32)(bytes / 8);
    xv.resize((size_t)n4 * 4);
    yv.resize((size_t)n4 * 4);
    for (size_t i = 0; i < xv.size(); i++) {
      xv[i] = f32_to_f16((float)(i % 61));
      yv[i] = f32_to_f16((float)(i % 31));
    }
    x = c.buffer(bytes, xv.data());
    y = c.buffer(bytes, yv.data());
    o = c.buffer(bytes);
    p = c.compute(src(ext + R"GLSL(
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer X { f16vec4 x[]; };
layout(std430, binding = 1) readonly buffer Y { f16vec4 y[]; };
layout(std430, binding = 2) writeonly buffer O { f16vec4 o[]; };
layout(location = 0) uniform uint n;   // vec4 count
void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i < n) o[i] = f16vec4(vec4(x[i]) * 2.0 + vec4(y[i]));
}
)GLSL"));
    unit = "GB/s";
    work = 3.0 * (double)bytes / 1e9;
    note = fmt("%.0f MiB x 3 streams of f16vec4", bytes / 1048576.0);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    c.ssbo(0, x);
    c.ssbo(1, y);
    c.ssbo(2, o);
    c.u1(p, 0, n4);
    c.dispatch(p, div_up(n4, 256));
    f.end();
  }
  void validate(Ctx& c) override {
    auto got = c.download<u16>(o, (size_t)n4 * 4);
    for (size_t i = 0; i < got.size(); i++) {
      float want = (float)(i % 61) * 2.0f + (float)(i % 31);
      CHECK(f16_to_f32(got[i]) == want, "o[%zu] = %g, want %g", i, f16_to_f32(got[i]), want);
    }
  }
};
BENCH(F16Storage, "f16_storage", 'A', "16 bit storage and f16vec4 arithmetic")

struct I8Storage : Bench {
  GLuint p = 0;
  Buf in, out;
  u32 n_out = 0;
  std::vector<u8> bytes;
  void setup(Ctx& c) override {
    std::string ext;
    if (c.has_ext("GL_EXT_shader_explicit_arithmetic_types_int8")) ext = "#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require\n";
    else if (c.has_ext("GL_NV_gpu_shader5")) ext = "#extension GL_NV_gpu_shader5 : require\n";
    else throw Unsupported("no 8 bit integer extension (GL_EXT_shader_explicit_arithmetic_types_int8, GL_NV_gpu_shader5)");
    u64 nbytes = mib_bytes(c, 64);
    n_out = (u32)(nbytes / 16);
    bytes.resize(nbytes);
    Rng rng(12);
    for (auto& b : bytes) b = (u8)rng.next();
    in = c.buffer(nbytes, bytes.data());
    out = c.buffer((u64)n_out * 4);
    p = c.compute(src(ext + R"GLSL(
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer In { uint8_t bytes[]; };
layout(std430, binding = 1) writeonly buffer Out { uint sums[]; };
layout(location = 0) uniform uint n_out;   // 16 bytes per output
void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i >= n_out) return;
  uint s = 0u;
  uint base = i * 16u;
  for (uint k = 0u; k < 16u; k++) s += uint(bytes[base + k]);
  sums[i] = s;
}
)GLSL"));
    unit = "GB/s";
    work = (double)nbytes / 1e9;
    note = fmt("%.0f MiB read as uint8_t", nbytes / 1048576.0);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    c.ssbo(0, in);
    c.ssbo(1, out);
    c.u1(p, 0, n_out);
    c.dispatch(p, div_up(n_out, 256));
    f.end();
  }
  void validate(Ctx& c) override {
    auto got = c.download<u32>(out, n_out);
    for (u32 i = 0; i < n_out; i++) {
      u32 want = 0;
      for (u32 k = 0; k < 16; k++) want += bytes[(size_t)i * 16 + k];
      CHECK(got[i] == want, "sums[%u] = %u, want %u", i, got[i], want);
    }
  }
};
BENCH(I8Storage, "i8_storage", 'A', "8 bit storage buffer access (uint8_t in a buffer block)")

struct I64Atomics : Bench {
  GLuint p = 0;
  Buf sums, maxes;
  u32 n = 0, salt = 0x5bd1e995u;
  void setup(Ctx& c) override {
    c.require_ext("GL_ARB_gpu_shader_int64");
    c.require_ext("GL_NV_shader_atomic_int64");
    n = (u32)scaled(c, 1 << 22, 4096, 256);
    sums = c.buffer(4096 * 8);
    maxes = c.buffer(4096 * 8);
    // GL_NV_shader_atomic_int64 declares the atomics for uint64_t; an implementation that only has them for int64_t gets that
    // (the values stay below 2^63, so signed and unsigned add and max agree)
    auto build = [&](const char* T) {
      std::string body = "#extension GL_ARB_gpu_shader_int64 : require\n#extension GL_NV_shader_atomic_int64 : require\n";
      body += "layout(local_size_x = 256) in;\n";
      body += std::string("layout(std430, binding = 0) buffer Add { ") + T + " sums[4096]; };\n";
      body += std::string("layout(std430, binding = 1) buffer Max { ") + T + " maxes[4096]; };\n";
      body += "layout(location = 0) uniform uint n;\nlayout(location = 1) uniform uint salt;\n";
      body += "void main() {\n  uint i = gl_GlobalInvocationID.x;\n  if (i >= n) return;\n";
      body += std::string("  ") + T + " v = (" + T + "(i) << 21) + " + T + "(i ^ salt);\n";
      body += "  atomicAdd(sums[i & 4095u], v);\n  atomicMax(maxes[(i * 7u) & 4095u], v);\n}\n";
      return c.compute(src(body));
    };
    const char* type = "uint64_t";
    try {
      p = build("uint64_t");
    } catch (const Failure&) {
      type = "int64_t";
      p = build("int64_t");
    }
    unit = "Gatomic/s";
    work = 2.0 * n / 1e9;
    note = fmt("%u invocations: 64 bit atomicAdd and atomicMax on 4096 slots (%s)", n, type);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    c.zero(sums);
    c.zero(maxes);
    c.ssbo(0, sums);
    c.ssbo(1, maxes);
    c.u1(p, 0, n);
    c.u1(p, 1, salt);
    c.dispatch(p, div_up(n, 256));
    f.end();
  }
  void validate(Ctx& c) override {
    std::vector<u64> rs(4096, 0), rm(4096, 0);
    for (u32 i = 0; i < n; i++) {
      u64 v = ((u64)i << 21) + (u64)(i ^ salt);
      rs[i & 4095u] += v;
      u32 m = (i * 7u) & 4095u;
      rm[m] = std::max(rm[m], v);
    }
    auto gs = c.download<u64>(sums, 4096), gm = c.download<u64>(maxes, 4096);
    for (int i = 0; i < 4096; i++) {
      CHECK(gs[i] == rs[i], "sums[%d] = %llu, want %llu", i, (unsigned long long)gs[i], (unsigned long long)rs[i]);
      CHECK(gm[i] == rm[i], "maxes[%d] = %llu, want %llu", i, (unsigned long long)gm[i], (unsigned long long)rm[i]);
    }
  }
};
BENCH(I64Atomics, "i64_atomics", 'A', "64 bit atomics on storage buffers (GL_NV_shader_atomic_int64)")

// ---------------------------------------------------------------------------------------------------------------
// textures in compute shaders
struct TexSample : Bench {
  GLuint p = 0;
  Tex tex;
  Buf out;
  GLuint smp = 0;
  u32 w = 0, h = 0, passes = 8;
  std::vector<u8> texels;
  static u32 texel(u32 x, u32 y) { return (x * 2654435761u + y * 40503u + (x ^ (y * 3u))) >> 24; }   // 0..255
  void setup(Ctx& c) override {
    w = h = (u32)(16 * std::llround(2048.0 / 16.0 * std::sqrt(c.opt.scale)));
    w = h = std::max(w, 256u);
    tex = c.tex2d(GL_R8, (int)w, (int)h);
    texels.resize((size_t)w * h);
    for (u32 y = 0; y < h; y++)
      for (u32 x = 0; x < w; x++) texels[(size_t)y * w + x] = (u8)texel(x, y);
    gl.PixelStorei(GL_UNPACK_ALIGNMENT, 1);
    c.upload(tex, GL_RED, GL_UNSIGNED_BYTE, texels.data());
    smp = c.sampler(GL_LINEAR);
    out = c.buffer((u64)w * h * 4);
    c.zero(out);
    p = c.compute(src(R"GLSL(
// 8 bilinear taps per invocation, each exactly between four texels (weights 1/4: exact), summed
layout(local_size_x = 16, local_size_y = 16) in;
layout(binding = 0) uniform sampler2D tex;
layout(std430, binding = 0) writeonly buffer Out { float sums[]; };
layout(location = 0) uniform uint w;
layout(location = 1) uniform uint h;
void main() {
  uint x = gl_GlobalInvocationID.x, y = gl_GlobalInvocationID.y;
  if (x >= w || y >= h) return;
  float s = 0.0;
  for (uint k = 0u; k < 8u; k++) {
    uint tx = (x * 3u + k * 5u) % w, ty = (y * 7u + k * 3u) % h;
    s += textureLod(tex, vec2(float(tx) + 1.0, float(ty) + 1.0) / vec2(float(w), float(h)), 0.0).r;
  }
  sums[y * w + x] = s;
}
)GLSL"));
    unit = "Gsample/s";
    work = 8.0 * w * h * passes / 1e9;
    note = fmt("%ux%u r8, bilinear, %u passes x 8 taps", w, h, passes);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    gl.BindTextureUnit(0, tex.id);
    gl.BindSampler(0, smp);
    c.ssbo(0, out);
    c.u1(p, 0, w);
    c.u1(p, 1, h);
    for (u32 k = 0; k < passes; k++) {
      c.dispatch(p, div_up(w, 16), div_up(h, 16));
      if (k + 1 < passes) c.barrier();
    }
    f.end();
  }
  void validate(Ctx& c) override {
    auto got = c.download<float>(out, (size_t)w * h);
    Rng rng(31);
    auto at = [&](u32 x, u32 y) { return (double)texels[(size_t)std::min(y, h - 1) * w + std::min(x, w - 1)] / 255.0; };
    for (int t = 0; t < 20000; t++) {
      u32 x = rng.below(w), y = rng.below(h);
      double s = 0;
      for (u32 k = 0; k < 8; k++) {
        u32 tx = (x * 3 + k * 5) % w, ty = (y * 7 + k * 3) % h;
        s += (at(tx, ty) + at(tx + 1, ty) + at(tx, ty + 1) + at(tx + 1, ty + 1)) / 4.0;
      }
      CHECK(std::fabs(got[(size_t)y * w + x] - s) <= 0.02, "sample sum at (%u,%u) = %g, want %g", x, y, got[(size_t)y * w + x], s);
    }
  }
};
BENCH(TexSample, "tex_sample", 'A', "bilinear texture sampling throughput")

struct TexBindless : Bench {
  u32 ntex;   // a power of two
  explicit TexBindless(u32 n) : ntex(n) {}
  GLuint p = 0;
  std::vector<Tex> texs;
  Buf handles, out;
  u32 w = 0, h = 0, passes = 8;
  static u32 texel(u32 t, u32 x, u32 y) { return (t * 37 + x * 3 + y * 5) & 255; }
  void setup(Ctx& c) override {
    c.require_ext("GL_ARB_bindless_texture");
    NEED(gl.GetTextureHandleARB, gl.MakeTextureHandleResidentARB);
    w = h = (u32)(16 * std::llround(2048.0 / 16.0 * std::sqrt(c.opt.scale)));
    w = h = std::max(w, 256u);
    out = c.buffer((u64)w * h * 4);
    c.zero(out);
    std::vector<u64> hv;
    for (u32 t = 0; t < ntex; t++) {
      Tex tx = c.tex2d(GL_R8, 64, 64);
      std::vector<u8> v(64 * 64);
      for (u32 y = 0; y < 64; y++)
        for (u32 x = 0; x < 64; x++) v[y * 64 + x] = (u8)texel(t, x, y);
      gl.PixelStorei(GL_UNPACK_ALIGNMENT, 1);
      c.upload(tx, GL_RED, GL_UNSIGNED_BYTE, v.data());
      texs.push_back(tx);
      u64 hd = gl.GetTextureHandleARB(tx.id);
      gl.MakeTextureHandleResidentARB(hd);
      hv.push_back(hd);
    }
    handles = c.buffer(hv.size() * 8, hv.data());
    std::string body = R"GLSL(
#extension GL_ARB_bindless_texture : require
layout(local_size_x = 16, local_size_y = 16) in;
layout(std430, binding = 0) readonly buffer Handles { sampler2D tex[NTEX]; };
layout(std430, binding = 1) writeonly buffer Out { float sums[]; };
layout(location = 0) uniform uint w;
layout(location = 1) uniform uint h;
void main() {
  uint x = gl_GlobalInvocationID.x, y = gl_GlobalInvocationID.y;
  if (x >= w || y >= h) return;
  float s = 0.0;
  for (uint k = 0u; k < 8u; k++) {
    uint idx = (((x * 13u + y * 7u + k * 29u) * 2654435761u) >> 24) & (NTEX - 1u);
    uint tx = (x * 3u + k * 5u) & 63u, ty = (y * 7u + k * 3u) & 63u;
    s += texelFetch(tex[idx], ivec2(int(tx), int(ty)), 0).r;
  }
  sums[y * w + x] = s;
}
)GLSL";
    for (size_t at; (at = body.find("NTEX")) != std::string::npos;) body.replace(at, 4, std::to_string(ntex) + "u");
    p = c.compute(src(body));
    unit = "Gsample/s";
    work = 8.0 * w * h * passes / 1e9;
    note = fmt("%ux%u, %u bindless textures of 64x64 indexed per sample, %u passes x 8 taps", w, h, ntex, passes);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    c.ssbo(0, handles);
    c.ssbo(1, out);
    c.u1(p, 0, w);
    c.u1(p, 1, h);
    for (u32 k = 0; k < passes; k++) {
      c.dispatch(p, div_up(w, 16), div_up(h, 16));
      if (k + 1 < passes) c.barrier();
    }
    f.end();
  }
  void validate(Ctx& c) override {
    auto got = c.download<float>(out, (size_t)w * h);
    Rng rng(37);
    for (int t = 0; t < 20000; t++) {
      u32 x = rng.below(w), y = rng.below(h);
      double s = 0;
      for (u32 k = 0; k < 8; k++) {
        u32 idx = (((x * 13u + y * 7u + k * 29u) * 2654435761u) >> 24) & (ntex - 1u);
        u32 tx = (x * 3u + k * 5u) & 63u, ty = (y * 7u + k * 3u) & 63u;
        s += texel(idx, tx, ty) / 255.0;
      }
      CHECK(std::fabs(got[(size_t)y * w + x] - s) <= 1e-3, "bindless sum at (%u,%u) = %g, want %g", x, y, got[(size_t)y * w + x], s);
    }
  }
};
struct TexBindless256 : TexBindless { TexBindless256() : TexBindless(256) {} };
struct TexBindless16 : TexBindless { TexBindless16() : TexBindless(16) {} };
BENCH(TexBindless256, "tex_bindless", 'A', "bindless texture sampling, 256 resident textures (GL_ARB_bindless_texture handles in a buffer)")
BENCH(TexBindless16, "tex_bindless_16", 'A', "bindless texture sampling, 16 resident textures (the most Twilight's dispatch tables hold per type and stage)")

// ---------------------------------------------------------------------------------------------------------------
struct SsboChase : Bench {
  GLuint p = 0;
  Buf next, starts, out;
  u32 n = 0, threads = 0, hops = 64;
  std::vector<u32> nxt, st;
  void setup(Ctx& c) override {
    n = (u32)floor_pow2(mib_bytes(c, 16) / 4);   // a cycle through every word of a 16 MiB buffer
    threads = (u32)scaled(c, 65536, 1024, 256);
    // one random cycle through all n words (Sattolo)
    nxt.resize(n);
    std::vector<u32> perm(n);
    for (u32 i = 0; i < n; i++) perm[i] = i;
    Rng rng(13);
    for (u32 i = n; i > 1; i--) std::swap(perm[i - 1], perm[rng.below(i - 1)]);
    for (u32 i = 0; i < n; i++) nxt[perm[i]] = perm[(i + 1) % n];
    st.resize(threads);
    for (u32 t = 0; t < threads; t++) st[t] = rng.below(n);
    next = c.buffer((u64)n * 4, nxt.data());
    starts = c.buffer((u64)threads * 4, st.data());
    out = c.buffer((u64)threads * 4);
    p = c.compute(src(R"GLSL(
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer Next { uint nxt[]; };
layout(std430, binding = 1) readonly buffer Starts { uint starts[]; };
layout(std430, binding = 2) writeonly buffer Out { uint sums[]; };
layout(location = 0) uniform uint threads;
layout(location = 1) uniform uint hops;
void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i >= threads) return;
  uint idx = starts[i];
  uint s = 0u;
  for (uint h = 0u; h < hops; h++) {
    s += idx * 3u + h;
    idx = nxt[idx];
  }
  sums[i] = s;
}
)GLSL"));
    unit = "Mhop/s";
    work = (double)threads * hops / 1e6;
    note = fmt("%u dependent loads per invocation, %u invocations, %.0f MiB cycle", hops, threads, n * 4 / 1048576.0);
  }
  void iterate(Ctx& c, Sample& s) override {
    Frame f(c, s);
    c.ssbo(0, next);
    c.ssbo(1, starts);
    c.ssbo(2, out);
    c.u1(p, 0, threads);
    c.u1(p, 1, hops);
    c.dispatch(p, div_up(threads, 64));
    f.end();
  }
  void validate(Ctx& c) override {
    auto got = c.download<u32>(out, threads);
    for (u32 t = 0; t < threads; t++) {
      u32 idx = st[t], s = 0;
      for (u32 h = 0; h < hops; h++) {
        s += idx * 3u + h;
        idx = nxt[idx];
      }
      CHECK(got[t] == s, "sums[%u] = %u, want %u", t, got[t], s);
    }
  }
};
BENCH(SsboChase, "ssbo_chase", 'A', "dependent loads through a random cycle in a storage buffer (latency bound)")
