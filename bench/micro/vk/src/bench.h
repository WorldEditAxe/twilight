// vkbench: a Vulkan benchmark suite (headless, Vulkan loader only) for comparing a native driver with Twilight.
//
// Every benchmark validates its output against a CPU reference before anything is timed, reports wall time per
// iteration (min, median, p95 over the repeats after the warm-up), GPU time from timestamp queries where the
// benchmark is GPU work, and a throughput number. A feature the driver lacks is "unsupported", never a failure.
#pragma once
#include "vkload.h"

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
// Errors. `Unsupported`: the device cannot do this (reported as "unsupported"). `Failure`: it can, and went wrong
// (a Vulkan error, a wrong result): reported as "fail" with the message.
struct Unsupported : std::runtime_error { using std::runtime_error::runtime_error; };
struct Failure : std::runtime_error { using std::runtime_error::runtime_error; };
const char* vk_result_name(VkResult r);
struct VkFail : Failure {
  VkResult r;
  VkFail(VkResult r, const char* what) : Failure(std::string(what) + " -> " + vk_result_name(r)), r(r) {}
};
#define VK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) throw VkFail(r_, #x); } while (0)
#define REQUIRE(cond, why) do { if (!(cond)) throw Unsupported(why); } while (0)
#define CHECK(cond, ...) do { if (!(cond)) throw Failure(fmt(__VA_ARGS__)); } while (0)
std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));

void trace(const char* what);   // VKBENCH_TRACE=1: progress lines with times on stderr
using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// ---------------------------------------------------------------------------------------------------------------
struct Opts {
  double scale = 1.0;  // problem size / call count multiplier (benchmarks clamp it to something sensible)
  int repeat = 15;     // timed iterations at most
  int warmup = 2;      // untimed iterations (the first one is validated)
  int minrep = 3;      // timed iterations at least (unless the hard cap is hit)
  double cap = 4.0;    // stop timing after this many seconds (the hard cap is 3x)
};

struct Caps {
  u32 api = 0;                      // device api version
  bool v13 = false, v14 = false;
  bool sync2 = false, dynrender = false, timeline = false, bda = false, scalar = false;
  bool int64 = false, int16 = false, int8 = false, f16 = false, i8storage = false, i16storage = false, f16storage = false;
  bool atomic64 = false, atomic64_shared = false;
  bool multidraw = false, drawcount = false, firstinstance = false;
  bool multiview = false, draw_params = false;
  bool coopmat = false, mesh = false, task = false, push_desc = false, maint5 = false, maint6 = false;
  bool desc_runtime_array = false, desc_nonuniform_sampled = false, desc_nonuniform_storage_buf = false;
  bool desc_partially_bound = false;
  bool sampler_aniso = false;
  bool subgroup_basic = false, subgroup_vote = false, subgroup_arith = false, subgroup_ballot = false, subgroup_shuffle = false;
  u32 subgroup_size = 0;
  u32 timestamp_bits = 0;
  double ts_period_ns = 0;
};

enum class Mem { Device, Upload, Readback };

struct Buf {
  VkBuffer h = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
  void* ptr = nullptr;          // mapped for Upload / Readback
  VkDeviceAddress addr = 0;     // when created with `addr`
  size_t cid = (size_t)-1;      // index of its cleanup entry
  template <class T> T* as() const { return static_cast<T*>(ptr); }
};

struct Img {
  VkImage h = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
  u32 w = 0, hgt = 0, layers = 1, levels = 1;
  VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
  VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
  size_t cid = (size_t)-1;
};

struct Pipe {
  VkPipeline pipe = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;   // set 0
  VkPipelineBindPoint bp = VK_PIPELINE_BIND_POINT_COMPUTE;
};

// One descriptor write.
struct W {
  u32 binding;
  VkDescriptorType type;
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceSize off = 0, range = VK_WHOLE_SIZE;
  VkImageView view = VK_NULL_HANDLE;
  VkSampler sampler = VK_NULL_HANDLE;
  VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL;
  u32 elem = 0;
};

// One graphics pipeline (dynamic rendering: no render pass). Viewport and scissor are dynamic.
struct GfxDesc {
  const char* vs = nullptr;        // shader names (shaders/<name>.spv); a *_words vector replaces the file
  const char* fs = nullptr;
  const char* mesh = nullptr;
  const char* task = nullptr;
  std::vector<u32> vs_words, fs_words;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  std::vector<VkFormat> color_formats;
  VkFormat depth_format = VK_FORMAT_UNDEFINED;
  VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
  u32 view_mask = 0;
  std::vector<VkVertexInputBindingDescription> binds;
  std::vector<VkVertexInputAttributeDescription> attrs;
  VkPrimitiveTopology topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  bool depth_test = false, depth_write = false;
  VkCompareOp depth_op = VK_COMPARE_OP_LESS;
  std::vector<u32> vs_spec, fs_spec;   // specialization constants (ids 0..n-1, 32 bit)
  VkPipelineCreateFlags flags = 0;
};

// A rendering attachment for begin_render.
struct Att {
  VkImageView view = VK_NULL_HANDLE;
  VkClearValue clear{};
  VkImageView resolve = VK_NULL_HANDLE;
  VkAttachmentLoadOp load = VK_ATTACHMENT_LOAD_OP_CLEAR;
  VkAttachmentStoreOp store = VK_ATTACHMENT_STORE_OP_STORE;
  VkImageLayout layout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
};

struct Sample {
  double wall_ms = 0;
  double gpu_ms = -1;  // timestamp queries (GPU work), -1 when the benchmark has none
  double rec_ms = -1;  // CPU time spent recording commands
  double sub_ms = -1;  // queue submit + wait
};

struct Ctx {
  Opts opt;
  VkInstance inst = VK_NULL_HANDLE;
  VkPhysicalDevice pd = VK_NULL_HANDLE;
  VkDevice dev = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  u32 qfam = 0;
  VkPhysicalDeviceProperties props{};
  VkPhysicalDeviceMemoryProperties memprops{};
  VkPhysicalDeviceVulkan11Properties p11{};
  VkPhysicalDeviceMeshShaderPropertiesEXT meshprops{};
  Caps caps;
  std::string device_name, driver_info, api_string;
  std::vector<std::string> dev_exts;
  bool has_ext(const char* n) const;

  // extension entry points (loaded with vkGetDeviceProcAddr)
  PFN_vkCmdPushDescriptorSetKHR CmdPushDescriptorSet = nullptr;
  PFN_vkCmdDrawMeshTasksEXT CmdDrawMeshTasks = nullptr;
  PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR GetCoopMatProps = nullptr;
  PFN_vkCmdBindDescriptorSets2KHR CmdBindDescriptorSets2 = nullptr;
  PFN_vkCmdPushConstants2KHR CmdPushConstants2 = nullptr;
  PFN_vkCmdBindIndexBuffer2KHR CmdBindIndexBuffer2 = nullptr;

  // a command pool with one primary command buffer re-recorded by `begin`, a fence, a timestamp pool
  VkCommandPool pool = VK_NULL_HANDLE;
  VkCommandBuffer cb = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  VkQueryPool qp = VK_NULL_HANDLE;

  std::vector<std::function<void()>> cleanup;  // run in reverse by `release`

  void init();       // instance, device, helpers (throws Unsupported when no Vulkan 1.3 device)
  void shutdown();
  void release();    // destroys everything a benchmark made through the helpers below

  // ---- memory
  u32 find_mem(u32 type_bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid = 0) const;
  Buf buffer(VkDeviceSize size, VkBufferUsageFlags usage, Mem kind = Mem::Device, bool addr = false);
  void destroy(Buf& b);
  Img image(VkFormat fmt, u32 w, u32 h, VkImageUsageFlags usage, u32 layers = 1, u32 levels = 1,
            VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT);
  void destroy(Img& i);
  void upload(const Buf& dst, const void* data, VkDeviceSize size, VkDeviceSize dst_off = 0);   // staging + copy + wait
  void download(const Buf& src, void* out, VkDeviceSize size, VkDeviceSize src_off = 0);
  template <class T> void upload(const Buf& dst, const std::vector<T>& v) { upload(dst, v.data(), v.size() * sizeof(T)); }
  template <class T> std::vector<T> download(const Buf& src, size_t count) {
    std::vector<T> v(count);
    download(src, v.data(), count * sizeof(T));
    return v;
  }
  void fill(const Buf& dst, u32 value, VkDeviceSize size = VK_WHOLE_SIZE);   // vkCmdFillBuffer + wait

  // ---- images
  void image_barrier(VkCommandBuffer c, const Img& i, VkImageLayout from, VkImageLayout to);   // sync2, all commands
  void to_layout(const Img& i, VkImageLayout from, VkImageLayout to);                          // one-time submit
  void upload_image(const Img& i, const void* data, VkDeviceSize size);                        // buffer -> image, ends in `to`
  void download_image(const Img& i, VkImageLayout from, void* out, VkDeviceSize size, u32 layer = 0);
  VkSampler sampler(VkFilter filter, VkSamplerAddressMode mode = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                    bool compare = false);
  VkImageView view(const Img& i, VkImageViewType type, u32 base_layer = 0, u32 layer_count = 1, VkFormat fmt = VK_FORMAT_UNDEFINED);

  // ---- shaders and pipelines
  VkShaderModule shader(const char* name);                      // shaders/<name>.spv next to the executable
  VkShaderModule shader_words(const std::vector<u32>& words);
  std::vector<u32> shader_binary(const char* name);
  VkDescriptorSetLayout set_layout(const std::vector<VkDescriptorType>& types, VkShaderStageFlags stages = VK_SHADER_STAGE_COMPUTE_BIT,
                                   VkDescriptorSetLayoutCreateFlags flags = 0);
  Pipe compute(const char* spv, const std::vector<VkDescriptorType>& bindings, u32 push_bytes = 0,
               const std::vector<u32>& spec = {}, VkDescriptorSetLayoutCreateFlags dsl_flags = 0);
  VkDescriptorSetLayout set_layout_ex(const std::vector<VkDescriptorSetLayoutBinding>& b, VkDescriptorSetLayoutCreateFlags flags = 0,
                                      const std::vector<VkDescriptorBindingFlags>* bflags = nullptr);
  Pipe compute_layout(const char* spv, VkDescriptorSetLayout dsl, u32 push_bytes = 0, const std::vector<u32>& spec = {});
  Pipe compute_words(const std::vector<u32>& spirv, VkPipelineLayout layout);                // for the pipeline creation benchmark
  VkPipeline graphics(const GfxDesc& d);                        // owned by the cleanup list
  VkPipeline graphics_unowned(const GfxDesc& d);                // the caller destroys it (pipeline creation benchmark)
  void begin_render(VkCommandBuffer c, u32 w, u32 h, const std::vector<Att>& colors, const Att* depth = nullptr, u32 view_mask = 0,
                    VkRenderingFlags flags = 0);
  void set_viewport(VkCommandBuffer c, u32 w, u32 h);
  VkPipelineLayout pipeline_layout(const std::vector<VkDescriptorSetLayout>& sets, u32 push_bytes,
                                   VkShaderStageFlags push_stages = VK_SHADER_STAGE_COMPUTE_BIT);
  VkDescriptorPool desc_pool(u32 max_sets, const std::vector<VkDescriptorPoolSize>& sizes, VkDescriptorPoolCreateFlags flags = 0);
  VkDescriptorSet alloc_set(VkDescriptorPool pool, VkDescriptorSetLayout layout);
  void write_set(VkDescriptorSet set, std::initializer_list<W> writes);
  void write_set(VkDescriptorSet set, const std::vector<W>& writes);
  VkDescriptorSet make_set(const Pipe& p, std::initializer_list<W> writes);                  // own pool of one set

  // ---- recording and submission
  VkCommandBuffer begin();                                      // `cb`, reset and begun (one time submit)
  void submit_wait(VkCommandBuffer c);                          // vkQueueSubmit2 + fence wait
  void run_once(const std::function<void(VkCommandBuffer)>& f); // record, submit, wait
  double probe_ms(const std::function<void(VkCommandBuffer)>& f); // best wall ms of three run_once calls (sizes a repeat count)
  void wait_idle();
  VkCommandPool new_pool(VkCommandPoolCreateFlags flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT);
  VkCommandBuffer alloc_cb(VkCommandPool pool, VkCommandBufferLevel level = VK_COMMAND_BUFFER_LEVEL_PRIMARY);
  void submit_cb(VkCommandBuffer c, VkSemaphore wait = VK_NULL_HANDLE, u64 wait_value = 0, VkSemaphore signal = VK_NULL_HANDLE,
                 u64 signal_value = 0, VkFence fence = VK_NULL_HANDLE);   // vkQueueSubmit2, no wait
  VkSemaphore timeline(u64 initial = 0);

  // ---- timestamps (query 0..15)
  void ts_reset(VkCommandBuffer c);
  void ts_write(VkCommandBuffer c, u32 q);
  double ts_ms(u32 q0, u32 q1);                                 // -1 when unavailable

  // ---- misc
  void dispatch(VkCommandBuffer c, const Pipe& p, VkDescriptorSet set, u32 gx, u32 gy = 1, u32 gz = 1,
                const void* push = nullptr, u32 push_bytes = 0);
  void compute_barrier(VkCommandBuffer c);                      // shader write -> shader read/write, compute to compute
  void full_barrier(VkCommandBuffer c);                         // every stage and access to every stage and access
  void host_barrier(VkCommandBuffer c);                         // device writes visible to the host
};

// A frame of GPU work: begins the command buffer and the timestamps, `run` ends, submits, waits and fills the sample.
struct Frame {
  Ctx& c;
  Sample& s;
  VkCommandBuffer cb;
  Clock::time_point t0;
  bool ts;
  Frame(Ctx& c, Sample& s, bool timestamps = true);
  void run();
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
// how many repeats of work that took probe_ms fill about target_ms of one submission (1 .. max_reps)
inline u32 reps_for(double probe_ms, double target_ms, u32 max_reps) {
  return (u32)std::min<double>(max_reps, std::max(1.0, (double)std::llround(target_ms / std::max(probe_ms, 1e-3))));
}
inline u32 div_up(u32 a, u32 b) { return (a + b - 1) / b; }
inline u64 div_up64(u64 a, u64 b) { return (a + b - 1) / b; }
// scaled count: at least `lo`, rounded to a multiple of `mult`
inline u64 scaled(const Ctx& c, double base, u64 lo = 1, u64 mult = 1) {
  u64 v = (u64)std::max<double>(lo, std::llround(base * c.opt.scale));
  v = div_up64(v, mult) * mult;
  return std::max<u64>(v, lo);
}

// bytes of a storage buffer: base_mib * scale MiB, at most `cap_mib` and what the device allows in one binding
inline u64 buf_bytes(const Ctx& c, double base_mib, u64 cap_mib = 256) {
  u64 b = scaled(c, base_mib, 1, 1) << 20;
  u64 lim = std::min<u64>(c.props.limits.maxStorageBufferRange, cap_mib << 20);
  return std::min(b, lim) & ~15ull;
}
inline const VkDescriptorType SSBO = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
inline const VkDescriptorType UBO = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;

// deterministic generator (xorshift32 / splitmix64) so the CPU reference and the GPU agree on the inputs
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

// A CPU framebuffer painter for the graphics benchmarks: pixel aligned rectangles with a depth test, so the
// rasterizer has nothing to disagree about and the image is checked pixel for pixel.
struct Canvas {
  u32 w, h;
  std::vector<u32> color;
  std::vector<float> depth;
  Canvas(u32 w, u32 h, u32 clear = 0xFF000000u) : w(w), h(h), color((size_t)w * h, clear), depth((size_t)w * h, 1.0f) {}
  void rect(i32 x, i32 y, i32 rw, i32 rh, float z, u32 rgba, bool depth_test = true);
};
// compares an RGBA8 readback (row pitch w) with a canvas; tolerance in 8-bit steps per channel
void compare_image(const char* what, const u32* got, const u32* want, u32 w, u32 h, int tol = 0);

// results of the matching GLSL: packing of colors as 0xAABBGGRR (R in the low byte, the layout of R8G8B8A8_UNORM)
inline u32 rgba8(u32 r, u32 g, u32 b, u32 a = 255) { return r | (g << 8) | (b << 16) | (a << 24); }

// run the registered benchmark `name` in this process; fills the result
struct Result {
  std::string name, group, desc, status, msg, unit, note, device;
  int n = 0;
  double wall_min = 0, wall_med = 0, wall_p95 = 0, gpu_min = -1, gpu_med = -1, rec_med = -1, sub_med = -1;
  double thr_med = 0, thr_best = 0, thr_gpu = 0, work = 0, first_ms = 0;
};
Result run_bench(Ctx& c, const BenchInfo& info);
std::string result_json(const Result& r);
