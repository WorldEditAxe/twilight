/*
 * SDL3/SDL_vulkan.h for the web build of vkQuake (see SDL.h): the window's Vulkan surface is a
 * VK_TWILIGHT_canvas_surface on the page's canvas (sdl_web.c).
 *
 * Copyright (C) 2026 the Spark Linux website contributors. GPL-2.0-or-later, as vkQuake.
 */
#ifndef SDL_WEB_VULKAN_H
#define SDL_WEB_VULKAN_H

#include "SDL.h"
#include <vulkan/vulkan.h>

typedef void (*SDL_FunctionPointerVk) (void);

bool			   SDL_Vulkan_LoadLibrary (const char *path);
const char *const *SDL_Vulkan_GetInstanceExtensions (Uint32 *count);
bool			   SDL_Vulkan_CreateSurface (SDL_Window *window, VkInstance instance, const VkAllocationCallbacks *allocator, VkSurfaceKHR *surface);
/* No loader: function pointers from Twilight's vkGetInstanceProcAddr index Twilight's table, not this program's, so
   gl_vidsdl.c takes the prototypes' addresses instead (patches/0001). This returns vkGetInstanceProcAddr's. */
SDL_FunctionPointerVk SDL_Vulkan_GetVkGetInstanceProcAddr (void);

#endif
