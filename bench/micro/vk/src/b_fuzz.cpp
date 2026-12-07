// V: the mapped memory the application writes between submits reaches the GPU, and what the GPU writes into it comes back,
// whatever part of a large mapped buffer a submit uses. A driver that compares only the parts of the buffer a submit names (as
// Twilight's does) is wrong here when a range of a descriptor, a dynamic offset, a copy region or a block that is shared by two
// ranges is computed wrongly, or when a write into a part nothing named yet is lost.
#include "bench.h"

namespace {

// ---------------------------------------------------------------------------------------------------------------
// host_sync_fuzz: random host writes anywhere in an 8 MiB mapped buffer, then one submit that sums (or increments) a random part
struct HostSyncFuzz : Bench {
  static constexpr u32 WORDS = 1u << 21;     // 8 MiB
  static constexpr u32 DYN_WORDS = 4096;     // the range of the dynamic binding (16 KiB)
  static constexpr u32 STEPS = 100;
  Buf m, dev, res, res2, rb;
  Pipe psum, pdyn, pinc, pcnt, pubo;
  VkDescriptorSet sum_set{}, sum_set2{}, dyn_set{}, copy_set{}, inc_set{}, cnt_set{}, ubo_set{};
  std::vector<u32> model;
  Rng rng{0xC0FFEE5EEDull};
  u32 step = 0;

  void setup(Ctx& cx) override {
    const VkBufferUsageFlags U = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    m = cx.buffer((u64)WORDS * 4, U | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, Mem::Upload);
    dev = cx.buffer(64 * 1024, U);
    res = cx.buffer(16, U);
    res2 = cx.buffer(16, U);
    rb = cx.buffer(64, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Mem::Readback);
    psum = cx.compute("sum_plain.comp", {SSBO, SSBO}, 4);
    pdyn = cx.compute("sum_plain.comp", {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, SSBO}, 4);
    pinc = cx.compute("inc.comp", {SSBO}, 0);
    sum_set = cx.make_set(psum, {{0, SSBO, m.h, 0, 4096}, {1, SSBO, res.h}});
    sum_set2 = cx.make_set(psum, {{0, SSBO, m.h, 0, 4096}, {1, SSBO, res2.h}});
    copy_set = cx.make_set(psum, {{0, SSBO, dev.h}, {1, SSBO, res.h}});
    dyn_set = cx.make_set(pdyn, {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, m.h, 0, (VkDeviceSize)DYN_WORDS * 4}, {1, SSBO, res.h}});
    inc_set = cx.make_set(pinc, {{0, SSBO, m.h, 0, 4096}});
    pcnt = cx.compute("hcount.comp", {SSBO}, 0);
    cnt_set = cx.make_set(pcnt, {{0, SSBO, res.h}});
    pubo = cx.compute("hsumu.comp", {UBO, SSBO}, 0);
    ubo_set = cx.make_set(pubo, {{0, UBO, m.h, 0, 4096}, {1, SSBO, res.h}});
    model.assign(WORDS, 0);
    std::memset(m.ptr, 0, (size_t)WORDS * 4);
    unit = "ksteps/s";
    work = STEPS / 1e3;
    note = fmt("%u steps: random writes into an 8 MiB mapped buffer, then a submit that reads or writes a random part of it", STEPS);
  }

  // a random range of the buffer: byte offset (a multiple of 256) and a word count that stays inside the buffer
  void pick(u32& off, u32& words) {
    words = 1 + rng.below(4000);
    off = 256 * rng.below((WORDS * 4 - words * 4) / 256 + 1);
  }

  u32 sum_of(u32 first_word, u32 words) const {
    u32 s = 0;
    for (u32 i = 0; i < words; i++) s += model[first_word + i];
    return s;
  }

  void host_writes() {
    u32* p = m.as<u32>();
    u32 n = 1 + rng.below(4);
    for (u32 k = 0; k < n; k++) {
      u32 len = 1 + rng.below(3000);
      u32 at = rng.below(WORDS - len);
      for (u32 i = 0; i < len; i++) p[at + i] = model[at + i] = rng.next() * 2654435761u + i;
    }
  }

  void read_results(Ctx& cx, u32 slot, const char* what, u32 want) {
    u32 got = rb.as<u32>()[slot];
    CHECK(got == want, "step %u (%s): the GPU summed %08x, the host's view sums to %08x", step, what, got, want);
  }

  void iterate(Ctx& cx, Sample&) override {
    for (u32 s = 0; s < STEPS; s++, step++) {
      host_writes();
      u32 off, words, off2, words2;
      pick(off, words);
      pick(off2, words2);
      switch (step % 10) {
        case 0:   // a storage binding of a random range
          cx.write_set(sum_set, {{0, SSBO, m.h, off, (VkDeviceSize)words * 4}, {1, SSBO, res.h}});
          cx.run_once([&](VkCommandBuffer c) {
            vkCmdFillBuffer(c, res.h, 0, 16, 0);
            cx.full_barrier(c);
            cx.dispatch(c, psum, sum_set, 8, 1, 1, &words, 4);
            cx.full_barrier(c);
            VkBufferCopy cp{0, 0, 4};
            vkCmdCopyBuffer(c, res.h, rb.h, 1, &cp);
            cx.host_barrier(c);
          });
          read_results(cx, 0, "storage range", sum_of(off / 4, words));
          break;
        case 1: { // a dynamic offset of a binding that has a fixed range
          u32 doff = 256 * rng.below((WORDS * 4 - DYN_WORDS * 4) / 256 + 1);
          cx.run_once([&](VkCommandBuffer c) {
            vkCmdFillBuffer(c, res.h, 0, 16, 0);
            cx.full_barrier(c);
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pdyn.pipe);
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pdyn.layout, 0, 1, &dyn_set, 1, &doff);
            u32 n = DYN_WORDS;
            vkCmdPushConstants(c, pdyn.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &n);
            vkCmdDispatch(c, 8, 1, 1);
            cx.full_barrier(c);
            VkBufferCopy cp{0, 0, 4};
            vkCmdCopyBuffer(c, res.h, rb.h, 1, &cp);
            cx.host_barrier(c);
          });
          read_results(cx, 0, "dynamic offset", sum_of(doff / 4, DYN_WORDS));
          break;
        }
        case 2: { // a copy region of the mapped buffer to a device buffer, which a shader sums
          u32 n = std::min(words, 16384u);
          cx.run_once([&](VkCommandBuffer c) {
            VkBufferCopy region{off, 0, (VkDeviceSize)n * 4};
            vkCmdCopyBuffer(c, m.h, dev.h, 1, &region);
            vkCmdFillBuffer(c, res.h, 0, 16, 0);
            cx.full_barrier(c);
            cx.dispatch(c, psum, copy_set, 8, 1, 1, &n, 4);
            cx.full_barrier(c);
            VkBufferCopy cp{0, 0, 4};
            vkCmdCopyBuffer(c, res.h, rb.h, 1, &cp);
            cx.host_barrier(c);
          });
          read_results(cx, 0, "copy region", sum_of(off / 4, n));
          break;
        }
        case 3:   // two ranges of the same buffer in one submit
          cx.write_set(sum_set, {{0, SSBO, m.h, off, (VkDeviceSize)words * 4}, {1, SSBO, res.h}});
          cx.write_set(sum_set2, {{0, SSBO, m.h, off2, (VkDeviceSize)words2 * 4}, {1, SSBO, res2.h}});
          cx.run_once([&](VkCommandBuffer c) {
            vkCmdFillBuffer(c, res.h, 0, 16, 0);
            vkCmdFillBuffer(c, res2.h, 0, 16, 0);
            cx.full_barrier(c);
            cx.dispatch(c, psum, sum_set, 8, 1, 1, &words, 4);
            cx.dispatch(c, psum, sum_set2, 8, 1, 1, &words2, 4);
            cx.full_barrier(c);
            VkBufferCopy cp{0, 0, 4}, cp2{0, 4, 4};
            vkCmdCopyBuffer(c, res.h, rb.h, 1, &cp);
            vkCmdCopyBuffer(c, res2.h, rb.h, 1, &cp2);
            cx.host_barrier(c);
          });
          read_results(cx, 0, "first of two ranges", sum_of(off / 4, words));
          read_results(cx, 1, "second of two ranges", sum_of(off2 / 4, words2));
          break;
        case 4: { // the GPU increments the first word of a range of the mapped buffer: the host sees it, and nothing else changes
          off = std::min<u32>(off, WORDS * 4 - 4096);
          cx.write_set(inc_set, {{0, SSBO, m.h, off, 4096}});
          cx.run_once([&](VkCommandBuffer c) { cx.dispatch(c, pinc, inc_set, 1); });
          model[off / 4] += 1;
          u32 got = m.as<u32>()[off / 4];
          CHECK(got == model[off / 4], "step %u (GPU write): word %u is %08x, want %08x", step, off / 4, got, model[off / 4]);
          break;
        }
        case 5: { // an indirect dispatch whose arguments the host wrote
          u32 gx = 1 + rng.below(40), gy = 1 + rng.below(3);
          u32 at = off / 4;
          m.as<u32>()[at] = model[at] = gx;
          m.as<u32>()[at + 1] = model[at + 1] = gy;
          m.as<u32>()[at + 2] = model[at + 2] = 1;
          cx.run_once([&](VkCommandBuffer c) {
            vkCmdFillBuffer(c, res.h, 0, 16, 0);
            cx.full_barrier(c);
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pcnt.pipe);
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pcnt.layout, 0, 1, &cnt_set, 0, nullptr);
            vkCmdDispatchIndirect(c, m.h, off);
            cx.full_barrier(c);
            VkBufferCopy cp{0, 0, 4};
            vkCmdCopyBuffer(c, res.h, rb.h, 1, &cp);
            cx.host_barrier(c);
          });
          read_results(cx, 0, "indirect dispatch", gx * gy);
          break;
        }
        case 6: { // a uniform buffer binding of 4 KiB
          off = std::min<u32>(off, WORDS * 4 - 4096);
          cx.write_set(ubo_set, {{0, UBO, m.h, off, 4096}, {1, SSBO, res.h}});
          cx.run_once([&](VkCommandBuffer c) {
            vkCmdFillBuffer(c, res.h, 0, 16, 0);
            cx.full_barrier(c);
            cx.dispatch(c, pubo, ubo_set, 4);
            cx.full_barrier(c);
            VkBufferCopy cp{0, 0, 4};
            vkCmdCopyBuffer(c, res.h, rb.h, 1, &cp);
            cx.host_barrier(c);
          });
          read_results(cx, 0, "uniform buffer", sum_of(off / 4, 1024));
          break;
        }
        case 7: { // the GPU fills a range of the mapped buffer
          u32 n = std::max(4u, words & ~3u), v = rng.next();
          cx.run_once([&](VkCommandBuffer c) { vkCmdFillBuffer(c, m.h, off, (VkDeviceSize)n * 4, v); });
          for (u32 i = 0; i < n; i++) model[off / 4 + i] = v;
          u32 got = m.as<u32>()[off / 4 + n - 1];
          CHECK(got == v, "step %u (GPU fill): word %u is %08x, want %08x", step, off / 4 + n - 1, got, v);
          break;
        }
        case 8: { // vkCmdUpdateBuffer into the mapped buffer
          u32 n = std::max(4u, std::min(words, 4000u) & ~3u);
          std::vector<u32> data(n);
          for (u32 i = 0; i < n; i++) data[i] = rng.next();
          cx.run_once([&](VkCommandBuffer c) { vkCmdUpdateBuffer(c, m.h, off, (VkDeviceSize)n * 4, data.data()); });
          for (u32 i = 0; i < n; i++) model[off / 4 + i] = data[i];
          u32 got = m.as<u32>()[off / 4];
          CHECK(got == data[0], "step %u (vkCmdUpdateBuffer): word %u is %08x, want %08x", step, off / 4, got, data[0]);
          break;
        }
        default: { // a copy from a device buffer into the mapped buffer
          u32 n = std::min(words, 16384u);
          std::vector<u32> data(n);
          for (u32 i = 0; i < n; i++) data[i] = rng.next();
          cx.upload(dev, data.data(), (VkDeviceSize)n * 4);
          cx.run_once([&](VkCommandBuffer c) {
            VkBufferCopy region{0, off, (VkDeviceSize)n * 4};
            vkCmdCopyBuffer(c, dev.h, m.h, 1, &region);
          });
          for (u32 i = 0; i < n; i++) model[off / 4 + i] = data[i];
          u32 got = m.as<u32>()[off / 4];
          CHECK(got == data[0], "step %u (copy into mapped): word %u is %08x, want %08x", step, off / 4, got, data[0]);
          break;
        }
      }
    }
    // Everything the host wrote and the GPU incremented is in the mapped memory still (no write was lost to a read back).
    const u32* p = m.as<u32>();
    for (u32 i = 0; i < WORDS; i++) CHECK(p[i] == model[i], "after step %u: word %u is %08x, want %08x", step, i, p[i], model[i]);
  }
};
BENCH(HostSyncFuzz, "host_sync_fuzz", 'C', "correctness of the sync of a large mapped buffer with random ranges (not a speed test)")

}  // namespace
