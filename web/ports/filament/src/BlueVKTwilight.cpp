/*
 * BlueVK's platform half for Twilight (WebAssembly), next to BlueVKLinuxAndroid.cpp and the others. Copied into
 * libs/bluevk/src by ports/filament/build.sh.
 *
 * There is no Vulkan library to dlopen: Twilight is the driver, and the program, which runs in Twilight's memory and
 * function table, imports its vkGetInstanceProcAddr (the page binds the import to Twilight's export). That is the
 * loader's entry point, as dlsym(libvulkan, "vkGetInstanceProcAddr") is on Linux: BlueVK loads every other command
 * through it, and the function pointers Twilight returns are entries of the shared table that this module calls.
 *
 * Licensed under the Apache License, Version 2.0, as Filament.
 */

#include <bluevk/BlueVK.h>

// Twilight's export, imported under another C++ name (bluevk::vkGetInstanceProcAddr is BlueVK's function pointer).
extern "C" __attribute__((import_module("env"), import_name("vkGetInstanceProcAddr")))
PFN_vkVoidFunction twilight_vkGetInstanceProcAddr(VkInstance instance, char const* name);

namespace bluevk {

bool loadLibrary() {
    return true;
}

void* getInstanceProcAddr() {
    return (void*) &twilight_vkGetInstanceProcAddr;
}

} // namespace bluevk
