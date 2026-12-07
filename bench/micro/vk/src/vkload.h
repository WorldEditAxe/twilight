// The Vulkan commands as function pointers (VK_NO_PROTOTYPES). vkbench does not link libvulkan: it dlopens the loader
// privately (RTLD_LOCAL) and takes every command from vkGetInstanceProcAddr / vkGetDeviceProcAddr, as the Vulkan CTS does.
// Linking the loader puts its exported vkCreateInstance, vkCreateBuffer, ... in the global symbol scope; a driver that hands
// out the address of its own exported command through the GOT (a cdylib without -Bsymbolic) then hands out the loader's
// trampoline, and the loader calls itself (a self deadlock in vkCreateInstance seen with the Twilight driver). Loading the
// device commands with vkGetDeviceProcAddr also skips the loader trampoline, as an engine using volk does.
#pragma once
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <string>

#include "vkfuncs.inc"

#define VKBENCH_DECL(n) extern PFN_##n n;
VKBENCH_BOOT_FUNCS(VKBENCH_DECL)
VKBENCH_GLOBAL_FUNCS(VKBENCH_DECL)
VKBENCH_INSTANCE_FUNCS(VKBENCH_DECL)
VKBENCH_DEVICE_FUNCS(VKBENCH_DECL)
#undef VKBENCH_DECL

// dlopen the loader (VKBENCH_LOADER, default libvulkan.so.1) and load the global commands; false and a message on failure
bool vk_load_loader(std::string& err);
void vk_load_instance(VkInstance inst);   // the instance level commands
void vk_load_device(VkDevice dev);        // the device level commands (the driver's own entry points)
