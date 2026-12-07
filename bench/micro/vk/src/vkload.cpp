#include "vkload.h"

#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>

#define VKBENCH_DEF(n) PFN_##n n = nullptr;
VKBENCH_BOOT_FUNCS(VKBENCH_DEF)
VKBENCH_GLOBAL_FUNCS(VKBENCH_DEF)
VKBENCH_INSTANCE_FUNCS(VKBENCH_DEF)
VKBENCH_DEVICE_FUNCS(VKBENCH_DEF)
#undef VKBENCH_DEF

static void* g_lib = nullptr;

bool vk_load_loader(std::string& err) {
  if (g_lib) return true;
  const char* path = getenv("VKBENCH_LOADER");
  if (!path || !*path) path = "libvulkan.so.1";
  g_lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!g_lib) {
    err = std::string("cannot load the Vulkan loader ") + path + ": " + dlerror();
    return false;
  }
  vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)dlsym(g_lib, "vkGetInstanceProcAddr");
  if (!vkGetInstanceProcAddr) {
    err = std::string(path) + " has no vkGetInstanceProcAddr";
    return false;
  }
#define VKBENCH_LOAD(n) n = (PFN_##n)vkGetInstanceProcAddr(nullptr, #n);
  VKBENCH_GLOBAL_FUNCS(VKBENCH_LOAD)
#undef VKBENCH_LOAD
  return true;
}

void vk_load_instance(VkInstance inst) {
#define VKBENCH_LOAD(n) n = (PFN_##n)vkGetInstanceProcAddr(inst, #n);
  VKBENCH_INSTANCE_FUNCS(VKBENCH_LOAD)
#undef VKBENCH_LOAD
}

void vk_load_device(VkDevice dev) {
  // the device commands from the driver (through the loader's dispatch table, no trampoline); a command the device does not
  // have (an extension that is off) stays null and the benchmark that needs it checks for that
#define VKBENCH_LOAD(n) n = (PFN_##n)vkGetDeviceProcAddr(dev, #n);
  VKBENCH_DEVICE_FUNCS(VKBENCH_LOAD)
#undef VKBENCH_LOAD
}
