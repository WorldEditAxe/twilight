// C: CPU bound and call overhead: tiny dispatches, barriers, descriptor updates, queue submissions, host <-> device round
// trips, mapped memory, pipeline creation, object churn, many small copies.
#include "bench.h"

namespace {

const VkFormat RGBA8 = VK_FORMAT_R8G8B8A8_UNORM;

// ---------------------------------------------------------------------------------------------------------------
// dispatch_tiny: many one-workgroup dispatches, each writing its own slice
struct DispatchTiny : Bench {
  Pipe p;
  Buf data;
  VkDescriptorSet set{};
  u32 n = 0;
  void setup(Ctx& cx) override {
    n = (u32)scaled(cx, 20000, 100);
    data = cx.buffer((u64)n * 64 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    cx.fill(data, 0xFFFFFFFFu);
    p = cx.compute("tiny.comp", {SSBO}, 8);
    set = cx.make_set(p, {{0, SSBO, data.h}});
    unit = "Mdispatch/s";
    work = n / 1e6;
    note = fmt("%u dispatches of one 64 thread workgroup (push constants + vkCmdDispatch)", n);
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    vkCmdBindPipeline(f.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
    vkCmdBindDescriptorSets(f.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &set, 0, nullptr);
    for (u32 i = 0; i < n; i++) {
      u32 pc[2] = {i * 64, i * 3 + 1};
      vkCmdPushConstants(f.cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc);
      vkCmdDispatch(f.cb, 1, 1, 1);
    }
    f.run();
  }
  void validate(Ctx& cx) override {
    auto v = cx.download<u32>(data, (size_t)n * 64);
    for (u32 i = 0; i < n; i++)
      for (u32 t = 0; t < 64; t++) CHECK(v[(size_t)i * 64 + t] == i * 3 + 1 + t, "dispatch %u thread %u wrote %u", i, t, v[(size_t)i * 64 + t]);
  }
};
BENCH(DispatchTiny, "dispatch_tiny", 'C', "many tiny vkCmdDispatch calls")

// ---------------------------------------------------------------------------------------------------------------
// barrier_chain: dependent dispatches, a pipeline barrier between each (the chain only works with the barriers)
struct BarrierChain : Bench {
  Pipe p;
  Buf data;
  VkDescriptorSet set{};
  u32 n = 0;
  void setup(Ctx& cx) override {
    n = (u32)scaled(cx, 10000, 10);
    data = cx.buffer(64 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    cx.fill(data, 0xFFFFFFFFu);
    p = cx.compute("chain.comp", {SSBO}, 4);
    set = cx.make_set(p, {{0, SSBO, data.h}});
    unit = "Mbarrier/s";
    work = n / 1e6;
    note = fmt("%u dependent dispatches, vkCmdPipelineBarrier2 after each", n);
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    u32 one = 1, zero = 0;
    vkCmdBindPipeline(f.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
    vkCmdBindDescriptorSets(f.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(f.cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &one);
    vkCmdDispatch(f.cb, 1, 1, 1);
    cx.compute_barrier(f.cb);
    vkCmdPushConstants(f.cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &zero);
    for (u32 i = 0; i < n; i++) {
      vkCmdDispatch(f.cb, 1, 1, 1);
      cx.compute_barrier(f.cb);
    }
    f.run();
  }
  void validate(Ctx& cx) override {
    auto v = cx.download<u32>(data, 64);
    for (u32 t = 0; t < 64; t++) CHECK(v[t] == t + 1 + n, "data[%u] = %u, want %u", t, v[t], t + 1 + n);
  }
};
BENCH(BarrierChain, "barrier_chain", 'C', "dependent dispatch chain with a barrier between each")

// ---------------------------------------------------------------------------------------------------------------
// barrier_only: a stream of vkCmdPipelineBarrier2 calls (a memory barrier and a buffer barrier each)
struct BarrierOnly : Bench {
  Pipe p;
  Buf data;
  VkDescriptorSet set{};
  u32 n = 0;
  void setup(Ctx& cx) override {
    n = (u32)scaled(cx, 100000, 100);
    data = cx.buffer(64 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    cx.fill(data, 0xFFFFFFFFu);
    p = cx.compute("chain.comp", {SSBO}, 4);
    set = cx.make_set(p, {{0, SSBO, data.h}});
    unit = "Mbarrier/s";
    work = n / 1e6;
    note = fmt("%u vkCmdPipelineBarrier2 calls between two dispatches", n);
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    u32 one = 1, zero = 0;
    vkCmdBindPipeline(f.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
    vkCmdBindDescriptorSets(f.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(f.cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &one);
    vkCmdDispatch(f.cb, 1, 1, 1);
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkBufferMemoryBarrier2 bb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    bb.srcStageMask = bb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    bb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    bb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    bb.srcQueueFamilyIndex = bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bb.buffer = data.h;
    bb.offset = 0;
    bb.size = VK_WHOLE_SIZE;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    di.bufferMemoryBarrierCount = 1;
    di.pBufferMemoryBarriers = &bb;
    for (u32 i = 0; i < n; i++) vkCmdPipelineBarrier2(f.cb, &di);
    vkCmdPushConstants(f.cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &zero);
    vkCmdDispatch(f.cb, 1, 1, 1);
    f.run();
  }
  void validate(Ctx& cx) override {
    auto v = cx.download<u32>(data, 64);
    for (u32 t = 0; t < 64; t++) CHECK(v[t] == t + 2, "data[%u] = %u, want %u", t, v[t], t + 2);
  }
};
BENCH(BarrierOnly, "barrier_only", 'C', "stream of vkCmdPipelineBarrier2 calls")

// ---------------------------------------------------------------------------------------------------------------
// descset_update: vkUpdateDescriptorSets rate (one write per call, or 64 writes per call)
template <bool Batch>
struct DescsetUpdate : Bench {
  Pipe p;
  Buf src, out;
  VkDescriptorSet set{};
  u32 n = 0;
  std::vector<VkWriteDescriptorSet> writes;
  std::vector<VkDescriptorBufferInfo> infos;
  void setup(Ctx& cx) override {
    n = (u32)scaled(cx, 200000, 64, 64);
    src = cx.buffer(256 * 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    out = cx.buffer(8 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    std::vector<u32> v(256 * 64, 0);
    for (u32 s = 0; s < 256; s++) v[s * 64] = s * 3 + 1;
    cx.upload(src, v);
    cx.fill(out, 0xFFFFFFFFu);
    p = cx.compute("gather.comp", {SSBO, SSBO, SSBO, SSBO, SSBO, SSBO}, 0);
    set = cx.make_set(p, {{0, SSBO, src.h, 0, 256}, {1, SSBO, src.h, 0, 256}, {2, SSBO, src.h, 0, 256}, {3, SSBO, src.h, 0, 256},
                          {4, SSBO, src.h, 0, 256}, {5, SSBO, out.h}});
    infos.resize(n);
    writes.resize(n);
    for (u32 j = 0; j < n; j++) {
      infos[j] = {src.h, (VkDeviceSize)(j % 256) * 256, 256};
      writes[j] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      writes[j].dstSet = set;
      writes[j].dstBinding = j % 5;
      writes[j].descriptorCount = 1;
      writes[j].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[j].pBufferInfo = &infos[j];
    }
    unit = "Mwrite/s";
    work = n / 1e6;
    note = fmt("%u descriptor writes (storage buffer), %s", n, Batch ? "64 per vkUpdateDescriptorSets call" : "one per call");
  }
  void iterate(Ctx& cx, Sample& s) override {
    auto t0 = Clock::now();
    if (Batch)
      for (u32 j = 0; j < n; j += 64) vkUpdateDescriptorSets(cx.dev, 64, &writes[j], 0, nullptr);
    else
      for (u32 j = 0; j < n; j++) vkUpdateDescriptorSets(cx.dev, 1, &writes[j], 0, nullptr);
    double upd = ms_since(t0);
    Frame f(cx, s);
    cx.dispatch(f.cb, p, set, 1);
    f.run();
    s.rec_ms = upd;   // the update loop is the CPU time of interest
  }
  void validate(Ctx& cx) override {
    auto v = cx.download<u32>(out, 8);
    for (u32 b = 0; b < 5; b++) {
      u32 last = b;   // the last update that wrote binding b
      while (last + 5 < n) last += 5;
      u32 want = (last % 256) * 3 + 1;
      CHECK(v[b] == want, "binding %u reads %u, want %u (the last update wins)", b, v[b], want);
    }
  }
};
using DescsetUpdate1 = DescsetUpdate<false>;
using DescsetUpdate64 = DescsetUpdate<true>;
BENCH(DescsetUpdate1, "descset_update", 'C', "vkUpdateDescriptorSets, one write per call")
BENCH(DescsetUpdate64, "descset_update_batch", 'C', "vkUpdateDescriptorSets, 64 writes per call")

// ---------------------------------------------------------------------------------------------------------------
// submit_chain: many small vkQueueSubmit2 chained with a timeline semaphore, one wait at the end
struct SubmitChain : Bench {
  Pipe p;
  Buf counter;
  VkDescriptorSet set{};
  VkCommandBuffer cb{};
  VkSemaphore sem{};
  u64 base = 0;
  u32 n = 0;
  void setup(Ctx& cx) override {
    REQUIRE(cx.caps.timeline, "timelineSemaphore not offered");
    n = (u32)scaled(cx, 2000, 10);
    counter = cx.buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    p = cx.compute("inc.comp", {SSBO}, 0);
    set = cx.make_set(p, {{0, SSBO, counter.h}});
    sem = cx.timeline(0);
    VkCommandPool pool = cx.new_pool();
    cb = cx.alloc_cb(pool);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    VK(vkBeginCommandBuffer(cb, &bi));
    cx.dispatch(cb, p, set, 1);
    VK(vkEndCommandBuffer(cb));
    unit = "Msubmit/s";
    work = n / 1e6;
    note = fmt("%u vkQueueSubmit2 (one dispatch each) chained with a timeline semaphore", n);
  }
  void iterate(Ctx& cx, Sample& s) override {
    cx.fill(counter, 0);
    u64 b = base;
    for (u32 k = 0; k < n; k++) cx.submit_cb(cb, k ? sem : VK_NULL_HANDLE, b + k, sem, b + k + 1);
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    u64 target = b + n;
    wi.semaphoreCount = 1;
    wi.pSemaphores = &sem;
    wi.pValues = &target;
    VkResult r = vkWaitSemaphores(cx.dev, &wi, 120ull * 1000 * 1000 * 1000);
    if (r == VK_TIMEOUT) throw Failure("vkWaitSemaphores timed out after 120 s");
    VK(r);
    base += n;
    (void)s;
  }
  void validate(Ctx& cx) override {
    auto v = cx.download<u32>(counter, 1);
    CHECK(v[0] == n, "counter = %u after %u chained submits", v[0], n);
  }
};
BENCH(SubmitChain, "submit_chain", 'C', "many small queue submits chained with a timeline semaphore")

// ---------------------------------------------------------------------------------------------------------------
// submit_roundtrip: submit + fence wait, one at a time (latency)
struct SubmitRoundtrip : Bench {
  Pipe p;
  Buf counter;
  VkDescriptorSet set{};
  VkCommandBuffer cb{};
  u32 n = 0;
  void setup(Ctx& cx) override {
    n = (u32)scaled(cx, 400, 10);
    counter = cx.buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    p = cx.compute("inc.comp", {SSBO}, 0);
    set = cx.make_set(p, {{0, SSBO, counter.h}});
    VkCommandPool pool = cx.new_pool();
    cb = cx.alloc_cb(pool);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK(vkBeginCommandBuffer(cb, &bi));
    cx.dispatch(cb, p, set, 1);
    VK(vkEndCommandBuffer(cb));
    unit = "ksubmit/s";
    work = n / 1e3;
    note = fmt("%u x (vkQueueSubmit2 + vkWaitForFences + vkResetFences)", n);
  }
  void iterate(Ctx& cx, Sample&) override {
    cx.fill(counter, 0);
    for (u32 k = 0; k < n; k++) cx.submit_wait(cb);
  }
  void validate(Ctx& cx) override {
    auto v = cx.download<u32>(counter, 1);
    CHECK(v[0] == n, "counter = %u after %u submits", v[0], n);
  }
};
BENCH(SubmitRoundtrip, "submit_roundtrip", 'C', "submit + fence wait round trips (latency)")

// ---------------------------------------------------------------------------------------------------------------
// xfer_roundtrip: host memory -> device buffer -> host memory, with vkCmdCopyBuffer and persistently mapped memory
template <bool Large>
struct XferRoundtrip : Bench {
  Buf up, dev, down;
  u32 trips = 0, words = 0, iter = 0, last = 0;
  void setup(Ctx& cx) override {
    u64 bytes = Large ? (8ull << 20) : (256ull << 10);
    trips = (u32)scaled(cx, Large ? 16 : 200, 2);
    words = (u32)(bytes / 4);
    up = cx.buffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Mem::Upload);
    dev = cx.buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    down = cx.buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Mem::Readback);
    memset(down.ptr, 0, bytes);
    unit = "GB/s";
    work = 2.0 * bytes * trips / 1e9;
    note = fmt("%u round trips of %llu KiB: memcpy into mapped memory, copy to device, copy back, read", trips, (unsigned long long)(bytes >> 10));
  }
  void iterate(Ctx& cx, Sample&) override {
    iter++;
    for (u32 t = 0; t < trips; t++) {
      u32 v = (t + 1) * 2654435761u + iter * 7919u;
      std::fill_n(up.as<u32>(), words, v);
      cx.run_once([&](VkCommandBuffer c) {
        VkBufferCopy cp{0, 0, (VkDeviceSize)words * 4};
        vkCmdCopyBuffer(c, up.h, dev.h, 1, &cp);
        cx.full_barrier(c);
        vkCmdCopyBuffer(c, dev.h, down.h, 1, &cp);
        cx.host_barrier(c);
      });
      const u32* d = down.as<u32>();
      CHECK(d[0] == v && d[words / 2] == v && d[words - 1] == v, "trip %u read back %08x %08x %08x, want %08x", t, d[0], d[words / 2], d[words - 1], v);
      last = v;
    }
  }
  void validate(Ctx&) override {
    const u32* d = down.as<u32>();
    for (u32 i = 0; i < words; i++) CHECK(d[i] == last, "word %u = %08x, want %08x", i, d[i], last);
  }
};
using XferSmall = XferRoundtrip<false>;
using XferLarge = XferRoundtrip<true>;
BENCH(XferSmall, "xfer_roundtrip", 'C', "buffer upload + readback round trips, 256 KiB")
BENCH(XferLarge, "xfer_large", 'C', "buffer upload + readback round trips, 8 MiB")

// ---------------------------------------------------------------------------------------------------------------
// image_roundtrip: buffer -> image -> buffer
struct ImageRoundtrip : Bench {
  Buf up, down;
  Img img;
  u32 trips = 0, w = 512, h = 512, iter = 0, last = 0;
  void setup(Ctx& cx) override {
    trips = (u32)scaled(cx, 100, 2);
    u64 bytes = (u64)w * h * 4;
    up = cx.buffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Mem::Upload);
    down = cx.buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Mem::Readback);
    img = cx.image(RGBA8, w, h, VK_IMAGE_USAGE_SAMPLED_BIT);
    cx.to_layout(img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    unit = "GB/s";
    work = 2.0 * bytes * trips / 1e9;
    note = fmt("%u round trips of a %ux%u rgba8 image (vkCmdCopyBufferToImage + vkCmdCopyImageToBuffer)", trips, w, h);
  }
  void iterate(Ctx& cx, Sample&) override {
    iter++;
    for (u32 t = 0; t < trips; t++) {
      u32 v = (t + 1) * 2654435761u + iter * 104729u;
      std::fill_n(up.as<u32>(), (size_t)w * h, v);
      cx.run_once([&](VkCommandBuffer c) {
        VkBufferImageCopy cp{};
        cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cp.imageExtent = {w, h, 1};
        vkCmdCopyBufferToImage(c, up.h, img.h, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
        cx.image_barrier(c, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        vkCmdCopyImageToBuffer(c, img.h, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, down.h, 1, &cp);
        cx.image_barrier(c, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        cx.host_barrier(c);
      });
      const u32* d = down.as<u32>();
      CHECK(d[0] == v && d[(size_t)w * h / 2] == v && d[(size_t)w * h - 1] == v, "trip %u read back %08x, want %08x", t, d[0], v);
      last = v;
    }
  }
  void validate(Ctx&) override {
    const u32* d = down.as<u32>();
    for (size_t i = 0; i < (size_t)w * h; i++) CHECK(d[i] == last, "texel %zu = %08x, want %08x", i, d[i], last);
  }
};
BENCH(ImageRoundtrip, "image_roundtrip", 'C', "image upload + readback round trips")

// ---------------------------------------------------------------------------------------------------------------
// map_unmap: vkMapMemory / write / flush / invalidate / vkUnmapMemory on a host visible allocation
struct MapUnmap : Bench {
  VkBuffer buf{};
  VkDeviceMemory mem{};
  Buf rb;
  u32 n = 0;
  static u32 pat(u32 k) { return k * 2654435761u + 12345u; }
  void setup(Ctx& cx) override {
    n = (u32)scaled(cx, 50000, 256, 256);
    const VkDeviceSize size = 1 << 20;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    VK(vkCreateBuffer(cx.dev, &bi, nullptr, &buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(cx.dev, buf, &mr);
    u32 ti = cx.find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    REQUIRE(ti != ~0u, "no host visible coherent memory type");
    VkMemoryAllocateInfo mi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mi.allocationSize = mr.size;
    mi.memoryTypeIndex = ti;
    VK(vkAllocateMemory(cx.dev, &mi, nullptr, &mem));
    VK(vkBindBufferMemory(cx.dev, buf, mem, 0));
    VkDevice d = cx.dev;
    VkBuffer b = buf;
    VkDeviceMemory m = mem;
    cx.cleanup.push_back([d, b, m] {
      vkDestroyBuffer(d, b, nullptr);
      vkFreeMemory(d, m, nullptr);
    });
    rb = cx.buffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Mem::Readback);
    unit = "Mpair/s";
    work = n / 1e6;
    note = fmt("%u x (vkMapMemory, write, flush, invalidate, vkUnmapMemory) on 4 KiB ranges", n);
  }
  void iterate(Ctx& cx, Sample&) override {
    for (u32 k = 0; k < n; k++) {
      VkDeviceSize off = (VkDeviceSize)(k % 256) * 4096;
      void* p = nullptr;
      VK(vkMapMemory(cx.dev, mem, off, 4096, 0, &p));
      *(volatile u32*)p = pat(k);
      VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, mem, off, 4096};
      VK(vkFlushMappedMemoryRanges(cx.dev, 1, &r));
      VK(vkInvalidateMappedMemoryRanges(cx.dev, 1, &r));
      vkUnmapMemory(cx.dev, mem);
    }
  }
  void validate(Ctx& cx) override {
    cx.run_once([&](VkCommandBuffer c) {
      VkBufferCopy cp{0, 0, 1 << 20};
      vkCmdCopyBuffer(c, buf, rb.h, 1, &cp);
      cx.host_barrier(c);
    });
    const u32* d = rb.as<u32>();
    for (u32 s = 0; s < 256; s++) {
      u32 k = n - 256 + s;
      CHECK(d[s * 1024] == pat(k), "range %u holds %08x, want %08x", s, d[s * 1024], pat(k));
    }
  }
};
BENCH(MapUnmap, "map_unmap", 'C', "vkMapMemory / vkUnmapMemory / flush / invalidate rate")

// ---------------------------------------------------------------------------------------------------------------
// host_stream: per frame the CPU writes a 4 MiB region of persistently mapped memory and the GPU sums it
struct HostStream : Bench {
  Pipe p;
  Buf ring, res, rb;
  std::vector<VkDescriptorSet> sets;
  u32 frames = 12, words = 1 << 20, iter = 0, last = 0;
  void setup(Ctx& cx) override {
    ring = cx.buffer(8ull * words * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Mem::Upload);
    res = cx.buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    rb = cx.buffer(16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Mem::Readback);
    p = cx.compute("sum_plain.comp", {SSBO, SSBO}, 4);
    for (u32 k = 0; k < 8; k++) sets.push_back(cx.make_set(p, {{0, SSBO, ring.h, (VkDeviceSize)k * words * 4, (VkDeviceSize)words * 4}, {1, SSBO, res.h}}));
    unit = "GB/s";
    work = (double)frames * words * 4 / 1e9;
    note = fmt("%u frames: CPU fills a 4 MiB slice of a 32 MiB mapped ring, a dispatch sums it", frames);
  }
  void iterate(Ctx& cx, Sample&) override {
    iter++;
    for (u32 f = 0; f < frames; f++) {
      u32 k = f % 8;
      u32 v = (f + 1) * 2654435761u + iter * 7919u + 1;
      std::fill_n(ring.as<u32>() + (size_t)k * words, words, v);
      cx.run_once([&](VkCommandBuffer c) {
        vkCmdFillBuffer(c, res.h, 0, 16, 0);
        cx.full_barrier(c);
        cx.dispatch(c, p, sets[k], 64, 1, 1, &words, 4);
        cx.full_barrier(c);
        VkBufferCopy cp{0, 0, 16};
        vkCmdCopyBuffer(c, res.h, rb.h, 1, &cp);
        cx.host_barrier(c);
      });
      u32 want = v * words;
      u32 got = rb.as<u32>()[0];
      CHECK(got == want, "frame %u: the shader summed %08x, want %08x", f, got, want);
      last = got;
    }
  }
  void validate(Ctx&) override {}
};
BENCH(HostStream, "host_stream", 'C', "streaming 4 MiB per frame through persistently mapped memory")

// ---------------------------------------------------------------------------------------------------------------
// host_idle_map: tiny submits that bind a big host visible buffer the CPU does not touch (the per submit cost of mapped memory)
struct HostIdleMap : Bench {
  Pipe p;
  Buf big;
  VkDescriptorSet set{};
  VkCommandBuffer cb{};
  u32 n = 0;
  void setup(Ctx& cx) override {
    n = (u32)scaled(cx, 40, 4);
    u64 bytes = std::min<u64>(128ull << 20, cx.props.limits.maxStorageBufferRange);
    big = cx.buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Mem::Upload);
    memset(big.ptr, 0, 4096);
    p = cx.compute("inc.comp", {SSBO}, 0);
    set = cx.make_set(p, {{0, SSBO, big.h, 0, 4096}});
    VkCommandPool pool = cx.new_pool();
    cb = cx.alloc_cb(pool);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK(vkBeginCommandBuffer(cb, &bi));
    cx.dispatch(cb, p, set, 1);
    VK(vkEndCommandBuffer(cb));
    unit = "ksubmit/s";
    work = n / 1e3;
    note = fmt("%u submit + wait round trips with a %llu MiB host visible buffer mapped and untouched", n, (unsigned long long)(bytes >> 20));
  }
  void iterate(Ctx& cx, Sample&) override {
    *big.as<volatile u32>() = 0;
    for (u32 k = 0; k < n; k++) cx.submit_wait(cb);
  }
  void validate(Ctx&) override {
    u32 v = *big.as<volatile u32>();
    CHECK(v == n, "counter in mapped memory = %u after %u submits", v, n);
  }
};
BENCH(HostIdleMap, "host_idle_map", 'C', "submit cost with a large mapped, untouched host visible buffer")

// ---------------------------------------------------------------------------------------------------------------
// SPIR-V patching: the marker constant of the pipeline creation shaders
size_t find_marker(const std::vector<u32>& w) {
  size_t found = (size_t)-1, count = 0;
  for (size_t i = 5; i < w.size();) {
    u32 wc = w[i] >> 16, op = w[i] & 0xFFFF;
    if (wc == 0) break;
    if (op == 43 && wc >= 4 && w[i + 3] == 0x5A5A5A5Au) { found = i + 3; count++; }
    i += wc;
  }
  if (count != 1) throw Failure(fmt("marker constant found %zu times in the SPIR-V (want 1)", count));
  return found;
}

u32 hash_ref(u32 gid, u32 mark) {
  u32 x = gid * 747796405u + mark;
  for (int r = 0; r < 16; r++) {
    x ^= x >> 13;
    x *= 1597334677u;
    x ^= x << 7;
    x += mark;
  }
  return x;
}

// ---------------------------------------------------------------------------------------------------------------
// pipeline_create_compute: compile distinct small compute pipelines (create + destroy), new SPIR-V every iteration
struct PipeCreateCompute : Bench {
  std::vector<u32> words;
  size_t at = 0;
  VkDescriptorSetLayout dsl{};
  VkPipelineLayout layout{};
  std::vector<VkPipeline> live;
  std::vector<u32> marks;
  u32 n = 0, iter = 0;
  Buf out;
  void setup(Ctx& cx) override {
    n = (u32)scaled(cx, 24, 2);
    words = cx.shader_binary("pipe_marker.comp");
    at = find_marker(words);
    dsl = cx.set_layout({SSBO});
    layout = cx.pipeline_layout({dsl}, 0);
    out = cx.buffer(64 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    cx.cleanup.push_back([this, &cx] { destroy_live(cx); });
    unit = "pipeline/s";
    work = n;
    note = fmt("%u distinct compute pipelines per iteration (vkCreateShaderModule + vkCreateComputePipelines + destroy)", n);
  }
  void destroy_live(Ctx& cx) {
    for (auto p : live) vkDestroyPipeline(cx.dev, p, nullptr);
    live.clear();
  }
  void iterate(Ctx& cx, Sample&) override {
    destroy_live(cx);
    marks.clear();
    for (u32 k = 0; k < n; k++) {
      u32 mark = 0x10000000u + iter * n + k;
      words[at] = mark;
      marks.push_back(mark);
      VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
      si.codeSize = words.size() * 4;
      si.pCode = words.data();
      VkShaderModule m;
      VK(vkCreateShaderModule(cx.dev, &si, nullptr, &m));
      VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
      ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", nullptr};
      ci.layout = layout;
      VkPipeline pl = VK_NULL_HANDLE;
      VkResult r = vkCreateComputePipelines(cx.dev, VK_NULL_HANDLE, 1, &ci, nullptr, &pl);
      vkDestroyShaderModule(cx.dev, m, nullptr);
      VK(r);
      live.push_back(pl);
    }
    iter++;
  }
  void validate(Ctx& cx) override {
    Pipe pp;
    pp.dsl = dsl;
    pp.layout = layout;
    VkDescriptorSet set = cx.make_set(pp, {{0, SSBO, out.h}});
    for (u32 k = 0; k < std::min<u32>(n, 8); k++) {
      cx.fill(out, 0xFFFFFFFFu);
      cx.run_once([&](VkCommandBuffer c) {
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, live[k]);
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        vkCmdDispatch(c, 1, 1, 1);
      });
      auto v = cx.download<u32>(out, 64);
      for (u32 t = 0; t < 64; t++) CHECK(v[t] == hash_ref(t, marks[k]), "pipeline %u thread %u = %08x, want %08x", k, t, v[t], hash_ref(t, marks[k]));
    }
  }
};
BENCH(PipeCreateCompute, "pipeline_create_compute", 'C', "compile distinct small compute pipelines")

// ---------------------------------------------------------------------------------------------------------------
// pipeline_create_gfx: the same for graphics pipelines (distinct fragment shaders)
struct PipeCreateGfx : Bench {
  std::vector<u32> words;
  size_t at = 0;
  VkPipelineLayout layout{};
  std::vector<VkPipeline> live;
  std::vector<u32> marks;
  u32 n = 0, iter = 0;
  Img color;
  void setup(Ctx& cx) override {
    REQUIRE(cx.caps.dynrender, "dynamicRendering not offered");
    n = (u32)scaled(cx, 12, 2);
    words = cx.shader_binary("marker.frag");
    at = find_marker(words);
    layout = cx.pipeline_layout({}, 0);
    color = cx.image(RGBA8, 1024, 1024, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    cx.cleanup.push_back([this, &cx] {
      for (auto p : live) vkDestroyPipeline(cx.dev, p, nullptr);
      live.clear();
    });
    unit = "pipeline/s";
    work = n;
    note = fmt("%u distinct graphics pipelines per iteration (vertex + fragment, dynamic rendering, + destroy)", n);
  }
  void iterate(Ctx& cx, Sample&) override {
    for (auto p : live) vkDestroyPipeline(cx.dev, p, nullptr);
    live.clear();
    marks.clear();
    for (u32 k = 0; k < n; k++) {
      u32 mark = 0x20000000u + iter * n + k;
      words[at] = mark;
      marks.push_back(mark);
      GfxDesc d;
      d.vs = "draw_direct.vert";
      d.fs_words = words;
      d.layout = layout;
      d.color_formats = {RGBA8};
      d.topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
      live.push_back(cx.graphics_unowned(d));
    }
    iter++;
  }
  void validate(Ctx& cx) override {
    u32 m = std::min<u32>(n, 8);
    cx.run_once([&](VkCommandBuffer c) {
      cx.image_barrier(c, color, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
      Att ca;
      ca.view = color.view;
      ca.clear.color = {{0, 0, 0, 1}};
      cx.begin_render(c, 1024, 1024, {ca});
      cx.set_viewport(c, 1024, 1024);
      for (u32 k = 0; k < m; k++) {
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, live[k]);
        vkCmdDraw(c, 4, 1, 0, k);
      }
      vkCmdEndRendering(c);
    });
    std::vector<u32> got(1024 * 1024);
    cx.download_image(color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, got.data(), got.size() * 4);
    Canvas cv(1024, 1024);
    for (u32 k = 0; k < m; k++) {
      u32 h = 0xFF000000u | (((k * 2654435761u) >> 8) & 0xFFFFFFu);
      u32 c = ((h ^ marks[k]) & 0x00FFFFFFu) | 0xFF000000u;
      cv.rect((i32)(k % 341) * 3, (i32)(k / 341) * 3, 3, 3, 0, c, false);
    }
    compare_image("marker pipelines", got.data(), cv.color.data(), 1024, 1024);
  }
};
BENCH(PipeCreateGfx, "pipeline_create_gfx", 'C', "compile distinct small graphics pipelines")

// ---------------------------------------------------------------------------------------------------------------
// alloc_churn: create / allocate / bind / free / destroy buffers, images (with views) and descriptor sets
struct AllocChurn : Bench {
  u32 cycles = 0, iter = 0;
  VkDescriptorSetLayout dsl{};
  VkDescriptorPool pool{};
  Buf rb;
  void setup(Ctx& cx) override {
    cycles = (u32)scaled(cx, 400, 10);
    dsl = cx.set_layout({SSBO});
    pool = cx.desc_pool(8, {{SSBO, 8}}, VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT);
    rb = cx.buffer(65536, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Mem::Readback);
    unit = "Mcall/s";
    work = cycles * 16.0 / 1e6;
    note = fmt("%u cycles x 16 calls: buffer + memory (6), image + view + memory (8), descriptor set (2)", cycles);
  }
  void iterate(Ctx& cx, Sample&) override {
    VkDevice d = cx.dev;
    for (u32 k = 0; k < cycles; k++) {
      // buffer
      VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
      bi.size = 65536;
      bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
      VkBuffer b;
      VK(vkCreateBuffer(d, &bi, nullptr, &b));
      VkMemoryRequirements mr;
      vkGetBufferMemoryRequirements(d, b, &mr);
      VkMemoryAllocateInfo mi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
      mi.allocationSize = mr.size;
      mi.memoryTypeIndex = cx.find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
      if (mi.memoryTypeIndex == ~0u) mi.memoryTypeIndex = cx.find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      VkDeviceMemory m;
      VK(vkAllocateMemory(d, &mi, nullptr, &m));
      VK(vkBindBufferMemory(d, b, m, 0));
      if (iter == 0 && k % 100 == 0) {   // the first iteration checks that the memory is usable
        u32 v = 0xA5A5A500u + k;
        cx.run_once([&](VkCommandBuffer c) {
          vkCmdFillBuffer(c, b, 0, 65536, v);
          VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
          mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
          mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
          mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
          mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
          VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
          di.memoryBarrierCount = 1;
          di.pMemoryBarriers = &mb;
          vkCmdPipelineBarrier2(c, &di);
          VkBufferCopy cp{0, 0, 65536};
          vkCmdCopyBuffer(c, b, rb.h, 1, &cp);
          cx.host_barrier(c);
        });
        CHECK(rb.as<u32>()[0] == v && rb.as<u32>()[16383] == v, "cycle %u: buffer holds %08x, want %08x", k, rb.as<u32>()[0], v);
      }
      vkDestroyBuffer(d, b, nullptr);
      vkFreeMemory(d, m, nullptr);
      // image with a view
      VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
      ii.imageType = VK_IMAGE_TYPE_2D;
      ii.format = RGBA8;
      ii.extent = {256, 256, 1};
      ii.mipLevels = 1;
      ii.arrayLayers = 1;
      ii.samples = VK_SAMPLE_COUNT_1_BIT;
      ii.tiling = VK_IMAGE_TILING_OPTIMAL;
      ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      VkImage im;
      VK(vkCreateImage(d, &ii, nullptr, &im));
      vkGetImageMemoryRequirements(d, im, &mr);
      mi.allocationSize = mr.size;
      mi.memoryTypeIndex = cx.find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
      if (mi.memoryTypeIndex == ~0u) mi.memoryTypeIndex = cx.find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      VK(vkAllocateMemory(d, &mi, nullptr, &m));
      VK(vkBindImageMemory(d, im, m, 0));
      VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
      vi.image = im;
      vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
      vi.format = RGBA8;
      vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      VkImageView v;
      VK(vkCreateImageView(d, &vi, nullptr, &v));
      vkDestroyImageView(d, v, nullptr);
      vkDestroyImage(d, im, nullptr);
      vkFreeMemory(d, m, nullptr);
      // descriptor set
      VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
      ai.descriptorPool = pool;
      ai.descriptorSetCount = 1;
      ai.pSetLayouts = &dsl;
      VkDescriptorSet ds;
      VK(vkAllocateDescriptorSets(d, &ai, &ds));
      VK(vkFreeDescriptorSets(d, pool, 1, &ds));
    }
    iter++;
  }
};
BENCH(AllocChurn, "alloc_churn", 'C', "allocate / free memory, create / destroy buffers, images, views and descriptor sets")

// ---------------------------------------------------------------------------------------------------------------
// copy_buffer_small / copy_regions: n copies of 64 bytes, as n vkCmdCopyBuffer calls or one call with n regions
template <bool Regions>
struct CopySmall : Bench {
  Buf src, dst;
  u32 n = 0;
  std::vector<VkBufferCopy> regs;
  void setup(Ctx& cx) override {
    n = (u32)scaled(cx, 100000, 100);
    src = cx.buffer((u64)n * 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    dst = cx.buffer((u64)n * 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    std::vector<u32> v((size_t)n * 16);
    for (size_t i = 0; i < v.size(); i++) v[i] = (u32)(i * 2654435761u + 99);
    cx.upload(src, v);
    cx.fill(dst, 0xFFFFFFFFu);
    regs.resize(n);
    for (u32 i = 0; i < n; i++) regs[i] = {(VkDeviceSize)i * 64, (VkDeviceSize)i * 64, 64};
    unit = "Mcopy/s";
    work = n / 1e6;
    note = fmt("%u copies of 64 bytes, %s", n, Regions ? "one vkCmdCopyBuffer with all regions" : "one vkCmdCopyBuffer each");
  }
  void iterate(Ctx& cx, Sample& s) override {
    Frame f(cx, s);
    if (Regions) vkCmdCopyBuffer(f.cb, src.h, dst.h, n, regs.data());
    else
      for (u32 i = 0; i < n; i++) vkCmdCopyBuffer(f.cb, src.h, dst.h, 1, &regs[i]);
    f.run();
  }
  void validate(Ctx& cx) override {
    auto v = cx.download<u32>(dst, (size_t)n * 16);
    for (size_t i = 0; i < v.size(); i++) CHECK(v[i] == (u32)(i * 2654435761u + 99), "word %zu = %08x, want %08x", i, v[i], (u32)(i * 2654435761u + 99));
  }
};
using CopySmallCalls = CopySmall<false>;
using CopySmallRegions = CopySmall<true>;
BENCH(CopySmallCalls, "copy_buffer_small", 'C', "many small vkCmdCopyBuffer calls")
BENCH(CopySmallRegions, "copy_regions", 'C', "one vkCmdCopyBuffer with many regions")

}  // namespace
