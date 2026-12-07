#!/usr/bin/env python3
"""Loads the emulator through the system Vulkan loader: one instance, its physical device, its extensions.
   VK_DRIVER_FILES=$VK_TARGET/twilight_icd.json python3 smoke.py"""
import ctypes as C, sys

vk = C.CDLL("libvulkan.so.1")
VK_STRUCTURE_TYPE_APPLICATION_INFO, VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 0, 1

class AppInfo(C.Structure):
    _fields_ = [("sType", C.c_int), ("pNext", C.c_void_p), ("pApplicationName", C.c_char_p), ("applicationVersion", C.c_uint),
                ("pEngineName", C.c_char_p), ("engineVersion", C.c_uint), ("apiVersion", C.c_uint)]

class InstanceInfo(C.Structure):
    _fields_ = [("sType", C.c_int), ("pNext", C.c_void_p), ("flags", C.c_uint), ("pApplicationInfo", C.POINTER(AppInfo)),
                ("enabledLayerCount", C.c_uint), ("ppEnabledLayerNames", C.c_void_p),
                ("enabledExtensionCount", C.c_uint), ("ppEnabledExtensionNames", C.c_void_p)]

def check(r, what):
    if r != 0:
        sys.exit(f"{what} failed: VkResult {r}")

ver = C.c_uint()
check(vk.vkEnumerateInstanceVersion(C.byref(ver)), "vkEnumerateInstanceVersion")
print("loader instance version %d.%d.%d" % (ver.value >> 22, (ver.value >> 12) & 0x3FF, ver.value & 0xFFF))
app = AppInfo(VK_STRUCTURE_TYPE_APPLICATION_INFO, None, b"smoke", 1, b"none", 1, (1 << 22) | (2 << 12))
ci = InstanceInfo(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, None, 0, C.pointer(app), 0, None, 0, None)
inst = C.c_void_p()
check(vk.vkCreateInstance(C.byref(ci), None, C.byref(inst)), "vkCreateInstance")
n = C.c_uint()
check(vk.vkEnumeratePhysicalDevices(inst, C.byref(n), None), "vkEnumeratePhysicalDevices")
print("physical devices:", n.value)
devs = (C.c_void_p * max(n.value, 1))()
check(vk.vkEnumeratePhysicalDevices(inst, C.byref(n), devs), "vkEnumeratePhysicalDevices")
for i in range(n.value):
    props = C.create_string_buffer(1024)
    vk.vkGetPhysicalDeviceProperties(devs[i], props)
    api, drv, vendor, device, dtype = (int.from_bytes(props.raw[o:o + 4], "little") for o in (0, 4, 8, 12, 16))
    print(f"  [{i}] {props.raw[20:276].split(b'\0')[0].decode()}  api {api >> 22}.{(api >> 12) & 0x3FF}.{api & 0xFFF}  type {dtype}  vendor {vendor:#x}")
    ne = C.c_uint()
    check(vk.vkEnumerateDeviceExtensionProperties(devs[i], None, C.byref(ne), None), "vkEnumerateDeviceExtensionProperties")
    print("  device extensions:", ne.value)
vk.vkDestroyInstance(inst, None)
print("ok")
