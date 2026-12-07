// The Vulkan side of runner.ts (startGLPort({ vulkan: true })), for a C program that calls Vulkan directly, as
// vkQuake's page does it (../quake/quake.ts): each env.vk* import is Twilight's export of that name, called directly
// (a wait for the GPU suspends the C stack, the program running in Twilight's blocking scope), except the window-system
// commands, which go through createVk (@worldeditaxe/twilight-web/vulkan): it owns the canvas surfaces
// (VK_TWILIGHT_canvas_surface) and the swapchains shown in them. Those are suspending imports, and are hooked into
// Twilight (loaded.hookVulkan) so that their function pointers (vkGetInstanceProcAddr) reach them too. The program makes
// its surface with vkCreateCanvasSurfaceTWILIGHT (ports/quake/web/include/vk_twilight.h), canvas 0 being the page's.
import { createVk, type Vk } from '@worldeditaxe/twilight-web/vulkan';
import type { Loaded } from '@worldeditaxe/twilight-web';

const JSPI = WebAssembly as unknown as { Suspending: new (f: (...args: any[]) => any) => (...args: any[]) => any };

/** The function to import for each vk* name, or null when Twilight has no such command. */
export function vulkanImports(loaded: Loaded, canvas: HTMLCanvasElement, memory: WebAssembly.Memory): (name: string) => ((...a: any[]) => any) | null {
	const x = loaded.instance.exports as Record<string, any>;
	const vk: Vk = createVk(loaded);
	const dv = () => new DataView(memory.buffer);
	const u32 = (p: number) => dv().getUint32(p, true);
	const cstr = (p: number) => {
		const b = new Uint8Array(memory.buffer, p);
		const n = b.indexOf(0);
		return new TextDecoder().decode(b.slice(0, n < 0 ? 0 : n));
	};
	const strings = (p: number, n: number) => Array.from({ length: n }, (_, i) => cstr(u32(p + 4 * i)));
	const wsi: Record<string, (...a: any[]) => Promise<any>> = {
		// VkInstanceCreateInfo on wasm32: pNext 4, flags 8, pApplicationInfo 12, layers 16/20, extensions 24/28. Given to
		// createVk as an object so that it sees VK_TWILIGHT_canvas_surface among the extensions.
		vkCreateInstance: (info: number, _alloc: number, out: number) =>
			vk.vkCreateInstance(
				{
					pNext: u32(info + 4) || undefined,
					flags: u32(info + 8),
					pApplicationInfo: u32(info + 12) || undefined,
					ppEnabledLayerNames: strings(u32(info + 20), u32(info + 16)),
					ppEnabledExtensionNames: strings(u32(info + 28), u32(info + 24))
				} as any,
				null,
				out
			),
		vkEnumerateInstanceExtensionProperties: (layer: number, count: number, props: number) => vk.vkEnumerateInstanceExtensionProperties(layer || null, count, props || null),
		// VkCanvasSurfaceCreateInfoTWILIGHT: canvas at 12, a number this page gives meaning to (0: the program's canvas).
		vkCreateCanvasSurfaceTWILIGHT: (instance: number, info: number, _alloc: number, out: number) => {
			if (u32(info + 12) !== 0) return Promise.resolve(-7); // VK_ERROR_EXTENSION_NOT_PRESENT: no such canvas
			return vk.vkCreateCanvasSurfaceTWILIGHT(instance as any, { canvas }, null, out);
		},
		vkDestroySurfaceKHR: (instance: number, surface: bigint) => vk.vkDestroySurfaceKHR(instance as any, surface as any, null),
		vkGetPhysicalDeviceSurfaceCapabilitiesKHR: (pd: number, surface: bigint, out: number) => vk.vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd as any, surface as any, out as any),
		vkGetPhysicalDeviceSurfaceFormatsKHR: (pd: number, surface: bigint, count: number, formats: number) =>
			vk.vkGetPhysicalDeviceSurfaceFormatsKHR(pd as any, surface as any, count as any, (formats || null) as any),
		vkCreateSwapchainKHR: (device: number, info: number, _alloc: number, out: number) => vk.vkCreateSwapchainKHR(device as any, info as any, null, out as any),
		vkDestroySwapchainKHR: (device: number, swapchain: bigint) => vk.vkDestroySwapchainKHR(device as any, swapchain as any, null),
		vkAcquireNextImageKHR: (device: number, swapchain: bigint, timeout: bigint, semaphore: bigint, fence: bigint, out: number) =>
			vk.vkAcquireNextImageKHR(device as any, swapchain as any, timeout as any, semaphore as any, fence as any, out as any),
		vkQueuePresentKHR: (queue: number, info: number) => vk.vkQueuePresentKHR(queue as any, info as any)
	};
	for (const [name, f] of Object.entries(wsi)) {
		if (!loaded.hookVulkan(name, f)) throw new Error(`Twilight cannot take the page's ${name}`);
	}
	return (name) => {
		if (wsi[name]) return new JSPI.Suspending(wsi[name]);
		return typeof x[name] === 'function' ? x[name] : null;
	};
}
