// The Vulkan context and the helpers the benchmarks share.
#include <unistd.h>

#include <cstdarg>
#include <fstream>
#include <set>

#include "bench.h"

std::string fmt(const char* f, ...) {
  char buf[1024];
  va_list ap;
  va_start(ap, f);
  vsnprintf(buf, sizeof buf, f, ap);
  va_end(ap);
  return buf;
}

const char* vk_result_name(VkResult r) {
  switch (r) {
#define R(x) case x: return #x;
    R(VK_SUCCESS) R(VK_NOT_READY) R(VK_TIMEOUT) R(VK_INCOMPLETE)
    R(VK_ERROR_OUT_OF_HOST_MEMORY) R(VK_ERROR_OUT_OF_DEVICE_MEMORY) R(VK_ERROR_INITIALIZATION_FAILED)
    R(VK_ERROR_DEVICE_LOST) R(VK_ERROR_MEMORY_MAP_FAILED) R(VK_ERROR_LAYER_NOT_PRESENT)
    R(VK_ERROR_EXTENSION_NOT_PRESENT) R(VK_ERROR_FEATURE_NOT_PRESENT) R(VK_ERROR_INCOMPATIBLE_DRIVER)
    R(VK_ERROR_TOO_MANY_OBJECTS) R(VK_ERROR_FORMAT_NOT_SUPPORTED) R(VK_ERROR_FRAGMENTED_POOL)
    R(VK_ERROR_UNKNOWN) R(VK_ERROR_OUT_OF_POOL_MEMORY) R(VK_ERROR_INVALID_EXTERNAL_HANDLE)
    R(VK_ERROR_FRAGMENTATION) R(VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS) R(VK_ERROR_NOT_PERMITTED)
    R(VK_ERROR_VALIDATION_FAILED) R(VK_ERROR_INVALID_SHADER_NV)
#undef R
    default: return "VK_ERROR_(other)";
  }
}

std::vector<BenchInfo>& registry() {
  static std::vector<BenchInfo> r;
  return r;
}

// ---------------------------------------------------------------------------------------------------------------
// half precision
u16 f32_to_f16(float f) {
  u32 x;
  memcpy(&x, &f, 4);
  u32 sign = (x >> 16) & 0x8000;
  i32 exp = (i32)((x >> 23) & 0xFF) - 127 + 15;
  u32 man = x & 0x7FFFFF;
  if (((x >> 23) & 0xFF) == 0xFF) return (u16)(sign | 0x7C00 | (man ? 0x200 : 0));
  if (exp >= 31) return (u16)(sign | 0x7C00);
  if (exp <= 0) {
    if (exp < -10) return (u16)sign;
    man |= 0x800000;
    u32 shift = (u32)(14 - exp);
    u32 half = man >> shift;
    if ((man >> (shift - 1)) & 1) half++;
    return (u16)(sign | half);
  }
  u32 half = sign | ((u32)exp << 10) | (man >> 13);
  if (man & 0x1000) half++;   // round to nearest (ties go up: fine for the small integers used here)
  return (u16)half;
}

float f16_to_f32(u16 h) {
  u32 sign = (u32)(h & 0x8000) << 16;
  u32 exp = (h >> 10) & 0x1F;
  u32 man = h & 0x3FF;
  u32 x;
  if (exp == 0) {
    if (man == 0) x = sign;
    else {
      exp = 127 - 15 + 1;
      while (!(man & 0x400)) { man <<= 1; exp--; }
      man &= 0x3FF;
      x = sign | (exp << 23) | (man << 13);
    }
  } else if (exp == 31) x = sign | 0x7F800000 | (man << 13);
  else x = sign | ((exp + 127 - 15) << 23) | (man << 13);
  float f;
  memcpy(&f, &x, 4);
  return f;
}

void Canvas::rect(i32 x, i32 y, i32 rw, i32 rh, float z, u32 rgba, bool depth_test) {
  i32 x0 = std::max(0, x), y0 = std::max(0, y), x1 = std::min<i32>(w, x + rw), y1 = std::min<i32>(h, y + rh);
  for (i32 j = y0; j < y1; j++)
    for (i32 i = x0; i < x1; i++) {
      size_t k = (size_t)j * w + i;
      if (depth_test && !(z < depth[k])) continue;
      depth[k] = z;
      color[k] = rgba;
    }
}

void compare_image(const char* what, const u32* got, const u32* want, u32 w, u32 h, int tol) {
  size_t bad = 0, first = (size_t)-1;
  for (size_t k = 0; k < (size_t)w * h; k++) {
    bool ok = true;
    for (int ch = 0; ch < 4; ch++) {
      int a = (got[k] >> (8 * ch)) & 255, b = (want[k] >> (8 * ch)) & 255;
      if (std::abs(a - b) > tol) ok = false;
    }
    if (!ok) {
      if (!bad) first = k;
      bad++;
    }
  }
  if (bad)
    throw Failure(fmt("%s: %zu of %zu pixels differ from the CPU image (first at %zu,%zu: got %08x, want %08x)", what, bad,
                      (size_t)w * h, first % w, first / w, got[first], want[first]));
}

// ---------------------------------------------------------------------------------------------------------------
bool Ctx::has_ext(const char* n) const {
  for (auto& e : dev_exts)
    if (e == n) return true;
  return false;
}

static std::string shader_dir() {
  if (const char* e = getenv("VKBENCH_SHADERS")) return e;
  char buf[4096];
  ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
  std::string exe = n > 0 ? std::string(buf, n) : "./vkbench";
  return exe.substr(0, exe.rfind('/')) + "/shaders";
}

// VKBENCH_TRACE=1 prints the steps of the context set up with their times (to find where a driver stalls)
void trace(const char* what) {
  static const bool on = getenv("VKBENCH_TRACE") && *getenv("VKBENCH_TRACE");
  static const auto t0 = Clock::now();
  if (on) fprintf(stderr, "[vkbench %8.1f ms] %s\n", ms_since(t0), what);
}

void Ctx::init() {
  trace("init");
  std::string lerr;
  if (!vk_load_loader(lerr)) throw Failure(lerr);
  trace("loader loaded");
  u32 iv = VK_API_VERSION_1_0;
  if (vkEnumerateInstanceVersion) vkEnumerateInstanceVersion(&iv);
  REQUIRE(iv >= VK_API_VERSION_1_3, "the Vulkan loader is older than 1.3");
  u32 want_api = iv >= VK_API_VERSION_1_4 ? VK_API_VERSION_1_4 : VK_API_VERSION_1_3;
  VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "vkbench", 1, "vkbench", 1, want_api};
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &ai;
  trace("vkCreateInstance");
  VK(vkCreateInstance(&ici, nullptr, &inst));
  vk_load_instance(inst);
  trace("vkEnumeratePhysicalDevices");

  u32 n = 0;
  VK(vkEnumeratePhysicalDevices(inst, &n, nullptr));
  REQUIRE(n > 0, "no Vulkan device");
  std::vector<VkPhysicalDevice> devs(n);
  VK(vkEnumeratePhysicalDevices(inst, &n, devs.data()));
  const char* pick = getenv("VKBENCH_DEVICE");
  pd = VK_NULL_HANDLE;
  for (auto d : devs) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(d, &p);
    if (pick && *pick) {
      if (std::string(p.deviceName).find(pick) != std::string::npos) { pd = d; break; }
    } else if (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU && pd == VK_NULL_HANDLE) {
      pd = d;
    }
  }
  if (pd == VK_NULL_HANDLE) pd = devs[0];
  trace("properties");
  vkGetPhysicalDeviceProperties(pd, &props);
  vkGetPhysicalDeviceMemoryProperties(pd, &memprops);
  device_name = props.deviceName;
  api_string = fmt("%u.%u.%u", VK_API_VERSION_MAJOR(props.apiVersion), VK_API_VERSION_MINOR(props.apiVersion),
                   VK_API_VERSION_PATCH(props.apiVersion));
  REQUIRE(props.apiVersion >= VK_API_VERSION_1_3, "device api " + api_string + " is older than 1.3");
  caps.api = props.apiVersion;
  caps.v13 = true;
  caps.v14 = props.apiVersion >= VK_API_VERSION_1_4;

  u32 ne = 0;
  vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, nullptr);
  std::vector<VkExtensionProperties> exts(ne);
  vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, exts.data());
  for (auto& e : exts) dev_exts.push_back(e.extensionName);

  u32 nq = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
  std::vector<VkQueueFamilyProperties> qf(nq);
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf.data());
  qfam = ~0u;
  for (u32 i = 0; i < nq; i++)
    if ((qf[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)) ==
        (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)) { qfam = i; break; }
  REQUIRE(qfam != ~0u, "no graphics + compute queue family");
  caps.timestamp_bits = qf[qfam].timestampValidBits;
  caps.ts_period_ns = props.limits.timestampPeriod;
  if (!props.limits.timestampComputeAndGraphics) caps.timestamp_bits = 0;

  // features: everything the device offers (robustness off), through one chain
  VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  VkPhysicalDeviceVulkan14Features f14{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  VkPhysicalDeviceMeshShaderFeaturesEXT fmesh{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
  VkPhysicalDeviceMaintenance5FeaturesKHR fm5{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR};
  VkPhysicalDeviceMaintenance6FeaturesKHR fm6{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR};
  void** tail = &f2.pNext;
  auto link = [&](auto& s) { *tail = &s; tail = &s.pNext; };
  link(f11);
  link(f12);
  link(f13);
  if (caps.v14) link(f14);
  bool e_cm = has_ext("VK_KHR_cooperative_matrix"), e_mesh = has_ext("VK_EXT_mesh_shader");
  bool e_pd = has_ext("VK_KHR_push_descriptor"), e_m5 = has_ext("VK_KHR_maintenance5"), e_m6 = has_ext("VK_KHR_maintenance6");
  if (e_cm) link(fcm);
  if (e_mesh) link(fmesh);
  if (!caps.v14 && e_m5) link(fm5);
  if (!caps.v14 && e_m6) link(fm6);
  trace("vkGetPhysicalDeviceFeatures2");
  vkGetPhysicalDeviceFeatures2(pd, &f2);
  trace("features done");

  caps.sync2 = f13.synchronization2;
  caps.dynrender = f13.dynamicRendering;
  caps.timeline = f12.timelineSemaphore;
  caps.bda = f12.bufferDeviceAddress;
  caps.scalar = f12.scalarBlockLayout;
  caps.int64 = f2.features.shaderInt64;
  caps.int16 = f2.features.shaderInt16;
  caps.int8 = f12.shaderInt8;
  caps.f16 = f12.shaderFloat16;
  caps.i8storage = f12.storageBuffer8BitAccess;
  caps.i16storage = f11.storageBuffer16BitAccess;
  caps.f16storage = f11.storageBuffer16BitAccess;
  caps.atomic64 = f12.shaderBufferInt64Atomics;
  caps.atomic64_shared = f12.shaderSharedInt64Atomics;
  caps.multidraw = f2.features.multiDrawIndirect;
  caps.drawcount = f12.drawIndirectCount;
  caps.firstinstance = f2.features.drawIndirectFirstInstance;
  caps.multiview = f11.multiview;
  caps.draw_params = f11.shaderDrawParameters;
  caps.coopmat = e_cm && fcm.cooperativeMatrix;
  caps.mesh = e_mesh && fmesh.meshShader;
  caps.task = e_mesh && fmesh.taskShader;
  caps.push_desc = e_pd || (caps.v14 && f14.pushDescriptor);
  caps.maint5 = caps.v14 ? f14.maintenance5 : (e_m5 && fm5.maintenance5);
  caps.maint6 = caps.v14 ? f14.maintenance6 : (e_m6 && fm6.maintenance6);
  caps.desc_runtime_array = f12.runtimeDescriptorArray;
  caps.desc_nonuniform_sampled = f12.shaderSampledImageArrayNonUniformIndexing;
  caps.desc_nonuniform_storage_buf = f12.shaderStorageBufferArrayNonUniformIndexing;
  caps.desc_partially_bound = f12.descriptorBindingPartiallyBound;
  caps.sampler_aniso = f2.features.samplerAnisotropy;

  // properties
  p11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
  meshprops = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT};
  VkPhysicalDeviceVulkan12Properties p12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
  VkPhysicalDeviceProperties2 pp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  pp.pNext = &p11;
  p11.pNext = &p12;
  if (e_mesh) p12.pNext = &meshprops;
  vkGetPhysicalDeviceProperties2(pd, &pp);
  trace("properties2 done");
  driver_info = std::string(p12.driverName) + " " + p12.driverInfo;
  caps.subgroup_size = p11.subgroupSize;
  bool comp = p11.subgroupSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT;
  auto sg = [&](VkSubgroupFeatureFlagBits b) { return comp && (p11.subgroupSupportedOperations & b) != 0; };
  caps.subgroup_basic = sg(VK_SUBGROUP_FEATURE_BASIC_BIT);
  caps.subgroup_vote = sg(VK_SUBGROUP_FEATURE_VOTE_BIT);
  caps.subgroup_arith = sg(VK_SUBGROUP_FEATURE_ARITHMETIC_BIT);
  caps.subgroup_ballot = sg(VK_SUBGROUP_FEATURE_BALLOT_BIT);
  caps.subgroup_shuffle = sg(VK_SUBGROUP_FEATURE_SHUFFLE_BIT);

  // device
  f2.features.robustBufferAccess = VK_FALSE;
  f13.robustImageAccess = VK_FALSE;
  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = qfam;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;
  std::vector<const char*> en;
  if (e_cm) en.push_back("VK_KHR_cooperative_matrix");
  if (e_mesh) en.push_back("VK_EXT_mesh_shader");
  if (e_pd) en.push_back("VK_KHR_push_descriptor");
  if (e_m5) en.push_back("VK_KHR_maintenance5");
  if (e_m6) en.push_back("VK_KHR_maintenance6");
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.pNext = &f2;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = (u32)en.size();
  dci.ppEnabledExtensionNames = en.data();
  trace("vkCreateDevice");
  VK(vkCreateDevice(pd, &dci, nullptr, &dev));
  vk_load_device(dev);
  trace("device created");
  vkGetDeviceQueue(dev, qfam, 0, &queue);

  auto fn = [&](const char* a, const char* b = nullptr) -> PFN_vkVoidFunction {
    PFN_vkVoidFunction f = vkGetDeviceProcAddr(dev, a);
    if (!f && b) f = vkGetDeviceProcAddr(dev, b);
    return f;
  };
  CmdPushDescriptorSet = (PFN_vkCmdPushDescriptorSetKHR)fn("vkCmdPushDescriptorSet", "vkCmdPushDescriptorSetKHR");
  CmdDrawMeshTasks = (PFN_vkCmdDrawMeshTasksEXT)fn("vkCmdDrawMeshTasksEXT");
  CmdBindDescriptorSets2 = (PFN_vkCmdBindDescriptorSets2KHR)fn("vkCmdBindDescriptorSets2", "vkCmdBindDescriptorSets2KHR");
  CmdPushConstants2 = (PFN_vkCmdPushConstants2KHR)fn("vkCmdPushConstants2", "vkCmdPushConstants2KHR");
  CmdBindIndexBuffer2 = (PFN_vkCmdBindIndexBuffer2KHR)fn("vkCmdBindIndexBuffer2", "vkCmdBindIndexBuffer2KHR");
  GetCoopMatProps = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(
      inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");

  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pci.queueFamilyIndex = qfam;
  VK(vkCreateCommandPool(dev, &pci, nullptr, &pool));
  VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cai.commandPool = pool;
  cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cai.commandBufferCount = 1;
  VK(vkAllocateCommandBuffers(dev, &cai, &cb));
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VK(vkCreateFence(dev, &fci, nullptr, &fence));
  trace("command pool + fence done");
  if (caps.timestamp_bits) {
    VkQueryPoolCreateInfo qci2{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qci2.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qci2.queryCount = 16;
    if (vkCreateQueryPool(dev, &qci2, nullptr, &qp) != VK_SUCCESS) qp = VK_NULL_HANDLE;
  }
  trace("init done");
}

void Ctx::shutdown() {
  release();
  if (!dev) return;
  vkDeviceWaitIdle(dev);
  if (qp) vkDestroyQueryPool(dev, qp, nullptr);
  vkDestroyFence(dev, fence, nullptr);
  vkDestroyCommandPool(dev, pool, nullptr);
  vkDestroyDevice(dev, nullptr);
  vkDestroyInstance(inst, nullptr);
  dev = VK_NULL_HANDLE;
}

void Ctx::release() {
  if (dev) vkDeviceWaitIdle(dev);
  for (size_t i = cleanup.size(); i-- > 0;)
    if (cleanup[i]) cleanup[i]();
  cleanup.clear();
}

// ---------------------------------------------------------------------------------------------------------------
// memory
u32 Ctx::find_mem(u32 bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) const {
  for (u32 i = 0; i < memprops.memoryTypeCount; i++) {
    if (!(bits & (1u << i))) continue;
    auto f = memprops.memoryTypes[i].propertyFlags;
    if ((f & want) == want && !(f & avoid)) return i;
  }
  return ~0u;
}

Buf Ctx::buffer(VkDeviceSize size, VkBufferUsageFlags usage, Mem kind, bool addr) {
  Buf b;
  b.size = size;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = size;
  bi.usage = usage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
             (addr ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0);
  bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VK(vkCreateBuffer(dev, &bi, nullptr, &b.h));
  VkMemoryRequirements mr;
  vkGetBufferMemoryRequirements(dev, b.h, &mr);
  u32 ti = ~0u;
  const VkMemoryPropertyFlags HV = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, HC = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                              DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, HCa = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
  switch (kind) {
    case Mem::Device:
      ti = find_mem(mr.memoryTypeBits, DL, HV);
      if (ti == ~0u) ti = find_mem(mr.memoryTypeBits, DL);
      break;
    case Mem::Upload:
      ti = find_mem(mr.memoryTypeBits, HV | HC, DL | HCa);
      if (ti == ~0u) ti = find_mem(mr.memoryTypeBits, HV | HC);
      break;
    case Mem::Readback:
      ti = find_mem(mr.memoryTypeBits, HV | HC | HCa);
      if (ti == ~0u) ti = find_mem(mr.memoryTypeBits, HV | HC);
      break;
  }
  if (ti == ~0u) { vkDestroyBuffer(dev, b.h, nullptr); throw Unsupported("no suitable memory type"); }
  VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
  fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkMemoryAllocateInfo mi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mi.pNext = addr ? &fi : nullptr;
  mi.allocationSize = mr.size;
  mi.memoryTypeIndex = ti;
  VkResult r = vkAllocateMemory(dev, &mi, nullptr, &b.mem);
  if (r != VK_SUCCESS) { vkDestroyBuffer(dev, b.h, nullptr); throw VkFail(r, "vkAllocateMemory"); }
  VK(vkBindBufferMemory(dev, b.h, b.mem, 0));
  if (kind != Mem::Device) VK(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.ptr));
  if (addr) {
    VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    ai.buffer = b.h;
    b.addr = vkGetBufferDeviceAddress(dev, &ai);
  }
  VkBuffer h = b.h;
  VkDeviceMemory mem = b.mem;
  bool mapped = b.ptr != nullptr;
  b.cid = cleanup.size();
  cleanup.push_back([this, h, mem, mapped] {
    if (mapped) vkUnmapMemory(dev, mem);
    vkDestroyBuffer(dev, h, nullptr);
    vkFreeMemory(dev, mem, nullptr);
  });
  return b;
}

void Ctx::destroy(Buf& b) {
  if (b.cid != (size_t)-1 && cleanup[b.cid]) {
    vkDeviceWaitIdle(dev);
    cleanup[b.cid]();
    cleanup[b.cid] = nullptr;
  }
  b = Buf{};
}

static u32 fmt_bytes(VkFormat f) {
  switch (f) {
    case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_UINT: return 1;
    case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R16_SFLOAT: case VK_FORMAT_R16_UINT: case VK_FORMAT_D16_UNORM: return 2;
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R32_UINT: case VK_FORMAT_D32_SFLOAT: case VK_FORMAT_R16G16_SFLOAT: case VK_FORMAT_R8G8B8A8_UINT: return 4;
    case VK_FORMAT_R16G16B16A16_SFLOAT: case VK_FORMAT_R32G32_SFLOAT: case VK_FORMAT_R32G32_UINT: return 8;
    case VK_FORMAT_R32G32B32A32_SFLOAT: case VK_FORMAT_R32G32B32A32_UINT: return 16;
    default: throw Failure("fmt_bytes: format not in the table");
  }
}

Img Ctx::image(VkFormat fmt_, u32 w, u32 h, VkImageUsageFlags usage, u32 layers, u32 levels, VkSampleCountFlagBits samples) {
  Img im;
  im.format = fmt_;
  im.w = w;
  im.hgt = h;
  im.layers = layers;
  im.levels = levels;
  im.samples = samples;
  im.aspect = (fmt_ == VK_FORMAT_D32_SFLOAT || fmt_ == VK_FORMAT_D16_UNORM) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
  VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ii.imageType = VK_IMAGE_TYPE_2D;
  ii.format = fmt_;
  ii.extent = {w, h, 1};
  ii.mipLevels = levels;
  ii.arrayLayers = layers;
  ii.samples = samples;
  ii.tiling = VK_IMAGE_TILING_OPTIMAL;
  ii.usage = samples == VK_SAMPLE_COUNT_1_BIT ? (usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT) : usage;
  ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  VkResult r = vkCreateImage(dev, &ii, nullptr, &im.h);
  if (r == VK_ERROR_FORMAT_NOT_SUPPORTED) throw Unsupported(fmt("image format %d (usage %x, %u samples)", (int)fmt_, (u32)usage, (u32)samples));
  VK(r);
  VkMemoryRequirements mr;
  vkGetImageMemoryRequirements(dev, im.h, &mr);
  u32 ti = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
  if (ti == ~0u) ti = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  VkMemoryAllocateInfo mi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mi.allocationSize = mr.size;
  mi.memoryTypeIndex = ti;
  VK(vkAllocateMemory(dev, &mi, nullptr, &im.mem));
  VK(vkBindImageMemory(dev, im.h, im.mem, 0));
  bool sampled_or_storage = usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT);
  VkImage ih = im.h;
  VkDeviceMemory mem = im.mem;
  VkImageView iv = VK_NULL_HANDLE;
  if (sampled_or_storage) {
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = im.h;
    vi.viewType = layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt_;
    vi.subresourceRange = {im.aspect, 0, levels, 0, layers};
    VK(vkCreateImageView(dev, &vi, nullptr, &iv));
    im.view = iv;
  }
  im.cid = cleanup.size();
  cleanup.push_back([this, ih, mem, iv] {
    if (iv) vkDestroyImageView(dev, iv, nullptr);
    vkDestroyImage(dev, ih, nullptr);
    vkFreeMemory(dev, mem, nullptr);
  });
  return im;
}

static VkShaderModule gfx_module(Ctx& c, const char* name, const std::vector<u32>& words, bool owned) {
  std::vector<u32> w = words.empty() ? c.shader_binary(name) : words;
  VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  si.codeSize = w.size() * 4;
  si.pCode = w.data();
  VkShaderModule m;
  VK(vkCreateShaderModule(c.dev, &si, nullptr, &m));
  if (owned) {
    VkDevice d = c.dev;
    c.cleanup.push_back([d, m] { vkDestroyShaderModule(d, m, nullptr); });
  }
  return m;
}

VkPipeline Ctx::graphics_unowned(const GfxDesc& d) {
  std::vector<VkPipelineShaderStageCreateInfo> st;
  std::vector<VkShaderModule> mods;
  std::vector<VkSpecializationMapEntry> vme, fme;
  VkSpecializationInfo vsi{}, fsi{};
  auto add = [&](VkShaderStageFlagBits stage, const char* name, const std::vector<u32>& words, const std::vector<u32>* spec,
                 std::vector<VkSpecializationMapEntry>& me, VkSpecializationInfo& si) {
    if (!name && words.empty()) return;
    VkShaderModule m = gfx_module(*this, name, words, false);
    mods.push_back(m);
    VkPipelineShaderStageCreateInfo s{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    s.stage = stage;
    s.module = m;
    s.pName = "main";
    if (spec && !spec->empty()) {
      for (u32 i = 0; i < spec->size(); i++) me.push_back({i, i * 4, 4});
      si = {(u32)me.size(), me.data(), spec->size() * 4, spec->data()};
      s.pSpecializationInfo = &si;
    }
    st.push_back(s);
  };
  try {
    add(VK_SHADER_STAGE_TASK_BIT_EXT, d.task, {}, nullptr, vme, vsi);
    add(VK_SHADER_STAGE_MESH_BIT_EXT, d.mesh, {}, nullptr, vme, vsi);
    add(VK_SHADER_STAGE_VERTEX_BIT, d.vs, d.vs_words, &d.vs_spec, vme, vsi);
    add(VK_SHADER_STAGE_FRAGMENT_BIT, d.fs, d.fs_words, &d.fs_spec, fme, fsi);
  } catch (...) {
    for (auto m : mods) vkDestroyShaderModule(dev, m, nullptr);
    throw;
  }
  VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
  vi.vertexBindingDescriptionCount = (u32)d.binds.size();
  vi.pVertexBindingDescriptions = d.binds.data();
  vi.vertexAttributeDescriptionCount = (u32)d.attrs.size();
  vi.pVertexAttributeDescriptions = d.attrs.data();
  VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  ia.topology = d.topo;
  VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
  vp.viewportCount = vp.scissorCount = 1;
  VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  rs.polygonMode = VK_POLYGON_MODE_FILL;
  rs.cullMode = VK_CULL_MODE_NONE;
  rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
  rs.lineWidth = 1.0f;
  VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  ms.rasterizationSamples = d.samples;
  VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
  ds.depthTestEnable = d.depth_test;
  ds.depthWriteEnable = d.depth_write;
  ds.depthCompareOp = d.depth_op;
  std::vector<VkPipelineColorBlendAttachmentState> cba(d.color_formats.size());
  for (auto& a : cba) {
    a = {};
    a.colorWriteMask = 0xF;
  }
  VkPipelineColorBlendStateCreateInfo cb_{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  cb_.attachmentCount = (u32)cba.size();
  cb_.pAttachments = cba.data();
  VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
  VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  dy.dynamicStateCount = 2;
  dy.pDynamicStates = dyn;
  VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
  ri.viewMask = d.view_mask;
  ri.colorAttachmentCount = (u32)d.color_formats.size();
  ri.pColorAttachmentFormats = d.color_formats.data();
  ri.depthAttachmentFormat = d.depth_format;
  VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  gi.pNext = &ri;
  gi.flags = d.flags;
  gi.stageCount = (u32)st.size();
  gi.pStages = st.data();
  bool mesh = d.mesh != nullptr;
  gi.pVertexInputState = mesh ? nullptr : &vi;
  gi.pInputAssemblyState = mesh ? nullptr : &ia;
  gi.pViewportState = &vp;
  gi.pRasterizationState = &rs;
  gi.pMultisampleState = &ms;
  gi.pDepthStencilState = d.depth_format != VK_FORMAT_UNDEFINED ? &ds : nullptr;
  gi.pColorBlendState = cba.empty() ? nullptr : &cb_;
  gi.pDynamicState = &dy;
  gi.layout = d.layout;
  VkPipeline p = VK_NULL_HANDLE;
  VkResult r = vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gi, nullptr, &p);
  for (auto m : mods) vkDestroyShaderModule(dev, m, nullptr);
  if (r != VK_SUCCESS) throw VkFail(r, "vkCreateGraphicsPipelines");
  return p;
}

VkPipeline Ctx::graphics(const GfxDesc& d) {
  VkPipeline p = graphics_unowned(d);
  cleanup.push_back([this, p] { vkDestroyPipeline(dev, p, nullptr); });
  return p;
}

void Ctx::begin_render(VkCommandBuffer c, u32 w, u32 h, const std::vector<Att>& colors, const Att* depth, u32 view_mask,
                       VkRenderingFlags flags) {
  std::vector<VkRenderingAttachmentInfo> ca(colors.size());
  for (size_t i = 0; i < colors.size(); i++) {
    ca[i] = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    ca[i].imageView = colors[i].view;
    ca[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    if (colors[i].resolve) {
      ca[i].resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
      ca[i].resolveImageView = colors[i].resolve;
      ca[i].resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }
    ca[i].loadOp = colors[i].load;
    ca[i].storeOp = colors[i].store;
    ca[i].clearValue = colors[i].clear;
  }
  VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
  if (depth) {
    da.imageView = depth->view;
    da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    da.loadOp = depth->load;
    da.storeOp = depth->store;
    da.clearValue = depth->clear;
  }
  VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
  ri.flags = flags;
  ri.renderArea = {{0, 0}, {w, h}};
  ri.layerCount = 1;
  ri.viewMask = view_mask;
  ri.colorAttachmentCount = (u32)ca.size();
  ri.pColorAttachments = ca.data();
  ri.pDepthAttachment = depth ? &da : nullptr;
  vkCmdBeginRendering(c, &ri);
}

void Ctx::set_viewport(VkCommandBuffer c, u32 w, u32 h) {
  VkViewport vp{0, 0, (float)w, (float)h, 0.0f, 1.0f};
  VkRect2D sc{{0, 0}, {w, h}};
  vkCmdSetViewport(c, 0, 1, &vp);
  vkCmdSetScissor(c, 0, 1, &sc);
}

void Ctx::destroy(Img& i) {
  if (i.cid != (size_t)-1 && cleanup[i.cid]) {
    vkDeviceWaitIdle(dev);
    cleanup[i.cid]();
    cleanup[i.cid] = nullptr;
  }
  i = Img{};
}

VkImageView Ctx::view(const Img& i, VkImageViewType type, u32 base_layer, u32 layer_count, VkFormat f) {
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = i.h;
  vi.viewType = type;
  vi.format = f == VK_FORMAT_UNDEFINED ? i.format : f;
  vi.subresourceRange = {i.aspect, 0, i.levels, base_layer, layer_count};
  VkImageView v;
  VK(vkCreateImageView(dev, &vi, nullptr, &v));
  cleanup.push_back([this, v] { vkDestroyImageView(dev, v, nullptr); });
  return v;
}

VkSampler Ctx::sampler(VkFilter filter, VkSamplerAddressMode mode, bool compare) {
  VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  si.magFilter = si.minFilter = filter;
  si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  si.addressModeU = si.addressModeV = si.addressModeW = mode;
  si.compareEnable = compare;
  si.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
  si.maxLod = 0.25f;
  VkSampler s;
  VK(vkCreateSampler(dev, &si, nullptr, &s));
  cleanup.push_back([this, s] { vkDestroySampler(dev, s, nullptr); });
  return s;
}

void Ctx::upload(const Buf& dst, const void* data, VkDeviceSize size, VkDeviceSize dst_off) {
  Buf st = buffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Mem::Upload);
  memcpy(st.ptr, data, size);
  run_once([&](VkCommandBuffer c) {
    VkBufferCopy cp{0, dst_off, size};
    vkCmdCopyBuffer(c, st.h, dst.h, 1, &cp);
  });
  destroy(st);
}

void Ctx::download(const Buf& src, void* out, VkDeviceSize size, VkDeviceSize src_off) {
  Buf rb = buffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Mem::Readback);
  run_once([&](VkCommandBuffer c) {
    VkBufferCopy cp{src_off, 0, size};
    vkCmdCopyBuffer(c, src.h, rb.h, 1, &cp);
    // make the copy visible to the host
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(c, &di);
  });
  memcpy(out, rb.ptr, size);
  destroy(rb);
}

void Ctx::fill(const Buf& dst, u32 value, VkDeviceSize size) {
  run_once([&](VkCommandBuffer c) { vkCmdFillBuffer(c, dst.h, 0, size, value); });
}

// ---------------------------------------------------------------------------------------------------------------
// images
void Ctx::image_barrier(VkCommandBuffer c, const Img& i, VkImageLayout from, VkImageLayout to) {
  VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
  b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
  b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
  b.oldLayout = from;
  b.newLayout = to;
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = i.h;
  b.subresourceRange = {i.aspect, 0, i.levels, 0, i.layers};
  VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  di.imageMemoryBarrierCount = 1;
  di.pImageMemoryBarriers = &b;
  vkCmdPipelineBarrier2(c, &di);
}

void Ctx::to_layout(const Img& i, VkImageLayout from, VkImageLayout to) {
  run_once([&](VkCommandBuffer c) { image_barrier(c, i, from, to); });
}

void Ctx::upload_image(const Img& i, const void* data, VkDeviceSize size) {
  Buf st = buffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Mem::Upload);
  memcpy(st.ptr, data, size);
  run_once([&](VkCommandBuffer c) {
    image_barrier(c, i, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy cp{};
    cp.imageSubresource = {i.aspect, 0, 0, i.layers};
    cp.imageExtent = {i.w, i.hgt, 1};
    vkCmdCopyBufferToImage(c, st.h, i.h, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
    image_barrier(c, i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  });
  destroy(st);
}

void Ctx::download_image(const Img& i, VkImageLayout from, void* out, VkDeviceSize size, u32 layer) {
  Buf rb = buffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Mem::Readback);
  run_once([&](VkCommandBuffer c) {
    if (from != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL && from != VK_IMAGE_LAYOUT_GENERAL)
      image_barrier(c, i, from, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy cp{};
    cp.imageSubresource = {i.aspect, 0, layer, 1};
    cp.imageExtent = {i.w, i.hgt, 1};
    vkCmdCopyImageToBuffer(c, i.h, from == VK_IMAGE_LAYOUT_GENERAL ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           rb.h, 1, &cp);
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(c, &di);
  });
  memcpy(out, rb.ptr, size);
  destroy(rb);
}

// ---------------------------------------------------------------------------------------------------------------
// shaders and pipelines
std::vector<u32> Ctx::shader_binary(const char* name) {
  std::string path = shader_dir() + "/" + name + ".spv";
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw Failure("cannot open " + path + " (build the shaders: make)");
  size_t n = (size_t)f.tellg();
  std::vector<u32> w(n / 4);
  f.seekg(0);
  f.read((char*)w.data(), n);
  return w;
}

VkShaderModule Ctx::shader_words(const std::vector<u32>& words) {
  VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  si.codeSize = words.size() * 4;
  si.pCode = words.data();
  VkShaderModule m;
  VK(vkCreateShaderModule(dev, &si, nullptr, &m));
  cleanup.push_back([this, m] { vkDestroyShaderModule(dev, m, nullptr); });
  return m;
}

VkShaderModule Ctx::shader(const char* name) { return shader_words(shader_binary(name)); }

VkDescriptorSetLayout Ctx::set_layout(const std::vector<VkDescriptorType>& types, VkShaderStageFlags stages,
                                      VkDescriptorSetLayoutCreateFlags flags) {
  std::vector<VkDescriptorSetLayoutBinding> b;
  for (u32 i = 0; i < types.size(); i++) b.push_back({i, types[i], 1, stages, nullptr});
  VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  ci.flags = flags;
  ci.bindingCount = (u32)b.size();
  ci.pBindings = b.data();
  VkDescriptorSetLayout l;
  VK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &l));
  cleanup.push_back([this, l] { vkDestroyDescriptorSetLayout(dev, l, nullptr); });
  return l;
}

VkPipelineLayout Ctx::pipeline_layout(const std::vector<VkDescriptorSetLayout>& sets, u32 push_bytes, VkShaderStageFlags push_stages) {
  VkPushConstantRange pr{push_stages, 0, push_bytes};
  VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  li.setLayoutCount = (u32)sets.size();
  li.pSetLayouts = sets.data();
  li.pushConstantRangeCount = push_bytes ? 1 : 0;
  li.pPushConstantRanges = &pr;
  VkPipelineLayout l;
  VK(vkCreatePipelineLayout(dev, &li, nullptr, &l));
  cleanup.push_back([this, l] { vkDestroyPipelineLayout(dev, l, nullptr); });
  return l;
}

Pipe Ctx::compute(const char* spv, const std::vector<VkDescriptorType>& bindings, u32 push_bytes, const std::vector<u32>& spec,
                  VkDescriptorSetLayoutCreateFlags dsl_flags) {
  Pipe p;
  VkShaderModule m = shader(spv);
  p.dsl = set_layout(bindings, VK_SHADER_STAGE_COMPUTE_BIT, dsl_flags);
  p.layout = pipeline_layout({p.dsl}, push_bytes);
  std::vector<VkSpecializationMapEntry> me;
  for (u32 i = 0; i < spec.size(); i++) me.push_back({i, i * 4, 4});
  VkSpecializationInfo si{(u32)me.size(), me.data(), spec.size() * 4, spec.data()};
  VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main",
              spec.empty() ? nullptr : &si};
  ci.layout = p.layout;
  VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p.pipe);
  if (r != VK_SUCCESS) throw VkFail(r, (std::string("vkCreateComputePipelines(") + spv + ")").c_str());
  VkPipeline h = p.pipe;
  cleanup.push_back([this, h] { vkDestroyPipeline(dev, h, nullptr); });
  return p;
}

VkDescriptorSetLayout Ctx::set_layout_ex(const std::vector<VkDescriptorSetLayoutBinding>& b, VkDescriptorSetLayoutCreateFlags flags,
                                         const std::vector<VkDescriptorBindingFlags>* bflags) {
  VkDescriptorSetLayoutBindingFlagsCreateInfo bf{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
  VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  if (bflags) {
    bf.bindingCount = (u32)bflags->size();
    bf.pBindingFlags = bflags->data();
    ci.pNext = &bf;
  }
  ci.flags = flags;
  ci.bindingCount = (u32)b.size();
  ci.pBindings = b.data();
  VkDescriptorSetLayout l;
  VK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &l));
  cleanup.push_back([this, l] { vkDestroyDescriptorSetLayout(dev, l, nullptr); });
  return l;
}

Pipe Ctx::compute_layout(const char* spv, VkDescriptorSetLayout dsl, u32 push_bytes, const std::vector<u32>& spec) {
  Pipe p;
  VkShaderModule m = shader(spv);
  p.dsl = dsl;
  p.layout = pipeline_layout({dsl}, push_bytes);
  std::vector<VkSpecializationMapEntry> me;
  for (u32 i = 0; i < spec.size(); i++) me.push_back({i, i * 4, 4});
  VkSpecializationInfo si{(u32)me.size(), me.data(), spec.size() * 4, spec.data()};
  VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main",
              spec.empty() ? nullptr : &si};
  ci.layout = p.layout;
  VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p.pipe);
  if (r != VK_SUCCESS) throw VkFail(r, (std::string("vkCreateComputePipelines(") + spv + ")").c_str());
  VkPipeline h = p.pipe;
  cleanup.push_back([this, h] { vkDestroyPipeline(dev, h, nullptr); });
  return p;
}

Pipe Ctx::compute_words(const std::vector<u32>& spirv, VkPipelineLayout layout) {
  Pipe p;
  VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  si.codeSize = spirv.size() * 4;
  si.pCode = spirv.data();
  VkShaderModule m;
  VK(vkCreateShaderModule(dev, &si, nullptr, &m));
  VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", nullptr};
  ci.layout = layout;
  VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p.pipe);
  vkDestroyShaderModule(dev, m, nullptr);
  VK(r);
  p.layout = layout;
  VkPipeline h = p.pipe;
  cleanup.push_back([this, h] { vkDestroyPipeline(dev, h, nullptr); });
  return p;
}

VkDescriptorPool Ctx::desc_pool(u32 max_sets, const std::vector<VkDescriptorPoolSize>& sizes, VkDescriptorPoolCreateFlags flags) {
  VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pi.flags = flags;
  pi.maxSets = max_sets;
  pi.poolSizeCount = (u32)sizes.size();
  pi.pPoolSizes = sizes.data();
  VkDescriptorPool p;
  VK(vkCreateDescriptorPool(dev, &pi, nullptr, &p));
  cleanup.push_back([this, p] { vkDestroyDescriptorPool(dev, p, nullptr); });
  return p;
}

VkDescriptorSet Ctx::alloc_set(VkDescriptorPool pool_, VkDescriptorSetLayout layout) {
  VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  ai.descriptorPool = pool_;
  ai.descriptorSetCount = 1;
  ai.pSetLayouts = &layout;
  VkDescriptorSet s;
  VK(vkAllocateDescriptorSets(dev, &ai, &s));
  return s;
}

void Ctx::write_set(VkDescriptorSet set, const std::vector<W>& ws) {
  std::vector<VkWriteDescriptorSet> out(ws.size());
  std::vector<VkDescriptorBufferInfo> bi(ws.size());
  std::vector<VkDescriptorImageInfo> ii(ws.size());
  for (size_t k = 0; k < ws.size(); k++) {
    const W& w = ws[k];
    out[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    out[k].dstSet = set;
    out[k].dstBinding = w.binding;
    out[k].dstArrayElement = w.elem;
    out[k].descriptorCount = 1;
    out[k].descriptorType = w.type;
    switch (w.type) {
      case VK_DESCRIPTOR_TYPE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
        ii[k] = {w.sampler, w.view, w.layout};
        out[k].pImageInfo = &ii[k];
        break;
      default:
        bi[k] = {w.buf, w.off, w.range};
        out[k].pBufferInfo = &bi[k];
    }
  }
  vkUpdateDescriptorSets(dev, (u32)out.size(), out.data(), 0, nullptr);
}

void Ctx::write_set(VkDescriptorSet set, std::initializer_list<W> ws) { write_set(set, std::vector<W>(ws)); }

VkDescriptorSet Ctx::make_set(const Pipe& p, std::initializer_list<W> writes) {
  std::map<VkDescriptorType, u32> cnt;
  for (auto& w : writes) cnt[w.type]++;
  std::vector<VkDescriptorPoolSize> sz;
  for (auto& kv : cnt) sz.push_back({kv.first, kv.second});
  VkDescriptorPool pl = desc_pool(1, sz);
  VkDescriptorSet s = alloc_set(pl, p.dsl);
  write_set(s, writes);
  return s;
}

// ---------------------------------------------------------------------------------------------------------------
// recording and submission
VkCommandBuffer Ctx::begin() {
  VK(vkResetCommandBuffer(cb, 0));
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VK(vkBeginCommandBuffer(cb, &bi));
  return cb;
}

void Ctx::submit_wait(VkCommandBuffer c) {
  VkCommandBufferSubmitInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
  ci.commandBuffer = c;
  VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
  si.commandBufferInfoCount = 1;
  si.pCommandBufferInfos = &ci;
  VK(vkQueueSubmit2(queue, 1, &si, fence));
  VkResult r = vkWaitForFences(dev, 1, &fence, VK_TRUE, 120ull * 1000 * 1000 * 1000);
  if (r == VK_TIMEOUT) throw Failure("vkWaitForFences timed out after 120 s");
  VK(r);
  VK(vkResetFences(dev, 1, &fence));
}

void Ctx::run_once(const std::function<void(VkCommandBuffer)>& f) {
  VkCommandBuffer c = begin();
  f(c);
  VK(vkEndCommandBuffer(c));
  submit_wait(c);
}

double Ctx::probe_ms(const std::function<void(VkCommandBuffer)>& f) {
  double best = 1e18;
  for (int k = 0; k < 3; k++) {
    auto t0 = Clock::now();
    run_once(f);
    best = std::min(best, ms_since(t0));
  }
  return best;
}

void Ctx::wait_idle() { VK(vkDeviceWaitIdle(dev)); }

VkCommandPool Ctx::new_pool(VkCommandPoolCreateFlags flags) {
  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.flags = flags;
  pci.queueFamilyIndex = qfam;
  VkCommandPool p;
  VK(vkCreateCommandPool(dev, &pci, nullptr, &p));
  cleanup.push_back([this, p] { vkDestroyCommandPool(dev, p, nullptr); });
  return p;
}

VkCommandBuffer Ctx::alloc_cb(VkCommandPool p, VkCommandBufferLevel level) {
  VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cai.commandPool = p;
  cai.level = level;
  cai.commandBufferCount = 1;
  VkCommandBuffer c;
  VK(vkAllocateCommandBuffers(dev, &cai, &c));
  return c;
}

void Ctx::submit_cb(VkCommandBuffer c, VkSemaphore wait, u64 wait_value, VkSemaphore signal, u64 signal_value, VkFence fence_) {
  VkCommandBufferSubmitInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
  ci.commandBuffer = c;
  VkSemaphoreSubmitInfo ws{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO}, ss{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
  ws.semaphore = wait;
  ws.value = wait_value;
  ws.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  ss.semaphore = signal;
  ss.value = signal_value;
  ss.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
  si.commandBufferInfoCount = 1;
  si.pCommandBufferInfos = &ci;
  if (wait) { si.waitSemaphoreInfoCount = 1; si.pWaitSemaphoreInfos = &ws; }
  if (signal) { si.signalSemaphoreInfoCount = 1; si.pSignalSemaphoreInfos = &ss; }
  VK(vkQueueSubmit2(queue, 1, &si, fence_));
}

VkSemaphore Ctx::timeline(u64 initial) {
  VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
  ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  ti.initialValue = initial;
  VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ti};
  VkSemaphore s;
  VK(vkCreateSemaphore(dev, &si, nullptr, &s));
  cleanup.push_back([this, s] { vkDestroySemaphore(dev, s, nullptr); });
  return s;
}

void Ctx::ts_reset(VkCommandBuffer c) {
  if (qp) vkCmdResetQueryPool(c, qp, 0, 16);
}

void Ctx::ts_write(VkCommandBuffer c, u32 q) {
  if (qp) vkCmdWriteTimestamp2(c, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, q);
}

double Ctx::ts_ms(u32 q0, u32 q1) {
  if (!qp) return -1;
  u64 t[2] = {0, 0};
  if (vkGetQueryPoolResults(dev, qp, q0, 1, 8, &t[0], 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) return -1;
  if (vkGetQueryPoolResults(dev, qp, q1, 1, 8, &t[1], 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) return -1;
  u64 mask = caps.timestamp_bits >= 64 ? ~0ull : ((1ull << caps.timestamp_bits) - 1);
  u64 d = (t[1] - t[0]) & mask;
  double ms = d * caps.ts_period_ns / 1e6;
  return ms > 0 ? ms : -1;
}

void Ctx::dispatch(VkCommandBuffer c, const Pipe& p, VkDescriptorSet set, u32 gx, u32 gy, u32 gz, const void* push, u32 push_bytes) {
  vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
  if (set) vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &set, 0, nullptr);
  if (push_bytes) vkCmdPushConstants(c, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
  vkCmdDispatch(c, gx, gy, gz);
}

void Ctx::compute_barrier(VkCommandBuffer c) {
  VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
  mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
  mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
  mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
  VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  di.memoryBarrierCount = 1;
  di.pMemoryBarriers = &mb;
  vkCmdPipelineBarrier2(c, &di);
}

void Ctx::full_barrier(VkCommandBuffer c) {
  VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
  mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
  VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  di.memoryBarrierCount = 1;
  di.pMemoryBarriers = &mb;
  vkCmdPipelineBarrier2(c, &di);
}

void Ctx::host_barrier(VkCommandBuffer c) {
  VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
  mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
  mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
  VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  di.memoryBarrierCount = 1;
  di.pMemoryBarriers = &mb;
  vkCmdPipelineBarrier2(c, &di);
}

Frame::Frame(Ctx& c, Sample& s, bool timestamps) : c(c), s(s), t0(Clock::now()), ts(timestamps && c.qp) {
  cb = c.begin();
  if (ts) {
    c.ts_reset(cb);
    c.ts_write(cb, 0);
  }
}

void Frame::run() {
  if (ts) c.ts_write(cb, 1);
  VK(vkEndCommandBuffer(cb));
  s.rec_ms = ms_since(t0);
  auto t1 = Clock::now();
  c.submit_wait(cb);
  s.sub_ms = ms_since(t1);
  if (ts) s.gpu_ms = c.ts_ms(0, 1);
}
