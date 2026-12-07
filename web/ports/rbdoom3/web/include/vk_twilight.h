/*
 * VK_TWILIGHT_canvas_surface for C programs: the instance extension of @worldeditaxe/twilight-web 0.4 that makes a
 * VkSurfaceKHR from a canvas of the page, as vkCreateMetalSurfaceEXT makes one from a CAMetalLayer. The JavaScript API
 * takes the canvas itself; a C program cannot hold a canvas, so here `canvas` is a number the page gives meaning to
 * (rbdoom3.ts binds 0 to the demo's canvas) and the page's import of vkCreateCanvasSurfaceTWILIGHT passes the canvas on
 * to Twilight's vkCreateCanvasSurfaceTWILIGHT.
 *
 * Copyright (C) 2026 the Spark Linux website contributors. GPL-2.0-or-later (from the vkQuake port).
 */
#ifndef VK_TWILIGHT_H
#define VK_TWILIGHT_H

#include <vulkan/vulkan.h>

#define VK_TWILIGHT_canvas_surface						  1
#define VK_TWILIGHT_CANVAS_SURFACE_SPEC_VERSION			  1
#define VK_TWILIGHT_CANVAS_SURFACE_EXTENSION_NAME		  "VK_TWILIGHT_canvas_surface"
#define VK_STRUCTURE_TYPE_CANVAS_SURFACE_CREATE_INFO_TWILIGHT ((VkStructureType)1000999000)

typedef VkFlags VkCanvasSurfaceCreateFlagsTWILIGHT;
typedef struct VkCanvasSurfaceCreateInfoTWILIGHT
{
	VkStructureType					   sType;
	const void						  *pNext;
	VkCanvasSurfaceCreateFlagsTWILIGHT flags;
	uint32_t						   canvas; /* which canvas of the page: 0 is the program's own */
} VkCanvasSurfaceCreateInfoTWILIGHT;

VkResult vkCreateCanvasSurfaceTWILIGHT (
	VkInstance instance, const VkCanvasSurfaceCreateInfoTWILIGHT *pCreateInfo, const VkAllocationCallbacks *pAllocator, VkSurfaceKHR *pSurface);

#endif
