// The Vulkan a program sets up before it draws anything: instance, physical device, device and queue, the surface and
// its swapchain, a command pool, and the frames in flight. Written against the C API (createVk: C names, C parameters,
// structures as objects, vk.out() where C passes &variable), in the order the C tutorial does it.
//
// The canvas is the window: VK_TWILIGHT_canvas_surface makes a VkSurfaceKHR for it, and what the swapchain presents
// (vkQueuePresentKHR) is what the canvas shows. Its size is the surface's current extent.

import { loadTwilight, type Loaded } from '@worldeditaxe/twilight-web';
import {
	createVk, vulkanSupport,
	VK_API_VERSION_1_3, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
	VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR, VK_PRESENT_MODE_FIFO_KHR,
	VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR, VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
	VK_SHARING_MODE_EXCLUSIVE, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, VK_QUEUE_GRAPHICS_BIT,
	VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, VK_COMMAND_BUFFER_LEVEL_PRIMARY, VK_FENCE_CREATE_SIGNALED_BIT,
	VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_SUBOPTIMAL_KHR,
	VK_ERROR_OUT_OF_DATE_KHR,
	type Vk, type VkInstance, type VkPhysicalDevice, type VkDevice, type VkQueue, type VkSurfaceKHR, type VkSwapchainKHR,
	type VkImage, type VkImageView, type VkCommandPool, type VkCommandBuffer, type VkFence, type VkSemaphore, type VkFormat
} from '@worldeditaxe/twilight-web/vulkan';

export const FRAMES_IN_FLIGHT = 2;
const UINT64_MAX = 0xffffffffffffffffn;

/** What one frame in flight owns. */
export interface FrameSlot {
	commandBuffer: VkCommandBuffer;
	/** Signaled when the GPU has finished this slot's last frame. */
	inFlight: VkFence;
	imageAvailable: VkSemaphore;
}

export interface Swapchain {
	handle: VkSwapchainKHR;
	format: VkFormat;
	width: number;
	height: number;
	images: VkImage[];
	views: VkImageView[];
	/** One per image: signaled when rendering to it is done, waited for by the present. */
	renderFinished: VkSemaphore[];
}

export interface Gpu {
	vk: Vk;
	loaded: Loaded;
	canvas: HTMLCanvasElement;
	mode: 'jspi' | 'deferred';
	instance: VkInstance;
	physicalDevice: VkPhysicalDevice;
	deviceName: string;
	/** propertyFlags of each memory type. */
	memoryTypes: number[];
	maxAnisotropy: number;
	device: VkDevice;
	queueFamily: number;
	queue: VkQueue;
	surface: VkSurfaceKHR;
	surfaceFormat: VkFormat;
	swapchain: Swapchain | null;
	commandPool: VkCommandPool;
	frames: FrameSlot[];
	/** The slot the next frame is recorded in. */
	frame: number;
}

/** Twilight could not give this page Vulkan (no WebGPU, no device): the message is for the viewer. */
export class Unsupported extends Error {}

let module: Promise<Loaded> | null = null;

/** Loads Twilight once per page (the module, with its WebGPU device, is shared by whoever asks). */
export function loadModule(): Promise<Loaded> {
	if (!('gpu' in navigator)) return Promise.reject(new Unsupported('This browser has no WebGPU.'));
	module ??= loadTwilight().catch((e: unknown) => {
		module = null;
		throw new Unsupported(`WebGPU is here, but no device could be made: ${e instanceof Error ? e.message : String(e)}`);
	});
	return module;
}

export async function createGpu(canvas: HTMLCanvasElement): Promise<Gpu> {
	const loaded = await loadModule();
	// With JSPI a Vulkan call that waits for the GPU suspends the wasm stack; without it (Safari, Firefox) Twilight
	// returns early and runs the call again when the GPU is done ("deferred waits"). The API is the same.
	const support = vulkanSupport(loaded);
	if (!support.ok || !support.mode) throw new Unsupported(support.reason ?? 'Vulkan cannot run in this browser.');
	const vk = createVk(loaded);

	// -- instance ---------------------------------------------------------------------------------------------------
	const pInstance = vk.out<VkInstance>();
	vk.check(await vk.vkCreateInstance({
		pApplicationInfo: { pApplicationName: 'Neon Rain', applicationVersion: 1, pEngineName: 'neon-rain', apiVersion: VK_API_VERSION_1_3 },
		ppEnabledExtensionNames: ['VK_KHR_surface', 'VK_TWILIGHT_canvas_surface']
	}, null, pInstance));
	const instance = pInstance.value;

	// -- physical device: the two calls of every Vulkan enumeration ----------------------------------------------------
	const deviceCount = vk.out(0), pPhysicalDevices = vk.out<VkPhysicalDevice[]>();
	vk.check(await vk.vkEnumeratePhysicalDevices(instance, deviceCount, null));
	if (!deviceCount.value) throw new Unsupported('Twilight reports no Vulkan device.');
	vk.check(await vk.vkEnumeratePhysicalDevices(instance, deviceCount, pPhysicalDevices));
	const physicalDevice = pPhysicalDevices.value[0];

	const properties = vk.out();
	await vk.vkGetPhysicalDeviceProperties(physicalDevice, properties);
	const memoryProperties = vk.out();
	await vk.vkGetPhysicalDeviceMemoryProperties(physicalDevice, memoryProperties);
	const memoryTypes: number[] = memoryProperties.value.memoryTypes
		.slice(0, memoryProperties.value.memoryTypeCount).map((t: { propertyFlags: number }) => t.propertyFlags);

	// A queue family that draws.
	const familyCount = vk.out(0), families = vk.out();
	await vk.vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, familyCount, null);
	await vk.vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, familyCount, families);
	const queueFamily = (families.value as { queueFlags: number }[]).findIndex((f) => f.queueFlags & VK_QUEUE_GRAPHICS_BIT);
	if (queueFamily < 0) throw new Unsupported('No graphics queue.');

	const features = vk.out();
	await vk.vkGetPhysicalDeviceFeatures(physicalDevice, features);
	const anisotropy = !!features.value.samplerAnisotropy;

	// -- surface ------------------------------------------------------------------------------------------------------
	const pSurface = vk.out<VkSurfaceKHR>();
	vk.check(await vk.vkCreateCanvasSurfaceTWILIGHT(instance, { canvas }, null, pSurface));
	const surface = pSurface.value;
	const formatCount = vk.out(0), surfaceFormats = vk.out();
	vk.check(await vk.vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice, surface, formatCount, null));
	vk.check(await vk.vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice, surface, formatCount, surfaceFormats));
	// An 8-bit UNORM format in the sRGB colour space (the composite pass encodes sRGB itself); the first offered wins.
	const offered = surfaceFormats.value as { format: VkFormat; colorSpace: number }[];
	const chosen = offered.find((f) => (f.format === VK_FORMAT_B8G8R8A8_UNORM || f.format === VK_FORMAT_R8G8B8A8_UNORM) && f.colorSpace === VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) ?? offered[0];
	const surfaceFormat = chosen.format;

	// -- device and queue -----------------------------------------------------------------------------------------------
	const pDevice = vk.out<VkDevice>();
	vk.check(await vk.vkCreateDevice(physicalDevice, {
		pNext: {
			sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
			features: { samplerAnisotropy: anisotropy ? 1 : 0 },
			pNext: { sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, dynamicRendering: 1, synchronization2: 1 }
		},
		pQueueCreateInfos: [{ queueFamilyIndex: queueFamily, pQueuePriorities: [1] }],
		ppEnabledExtensionNames: ['VK_KHR_swapchain']
	}, null, pDevice));
	const device = pDevice.value;
	const pQueue = vk.out<VkQueue>();
	await vk.vkGetDeviceQueue(device, queueFamily, 0, pQueue);

	// -- command pool, and per frame in flight: a command buffer, a fence, a semaphore -----------------------------------
	const pPool = vk.out<VkCommandPool>();
	vk.check(await vk.vkCreateCommandPool(device, { flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, queueFamilyIndex: queueFamily }, null, pPool));
	const pCommandBuffers = vk.out<VkCommandBuffer[]>();
	vk.check(await vk.vkAllocateCommandBuffers(device, {
		commandPool: pPool.value, level: VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount: FRAMES_IN_FLIGHT
	}, pCommandBuffers));
	const frames: FrameSlot[] = [];
	for (let i = 0; i < FRAMES_IN_FLIGHT; i++) {
		const fence = vk.out<VkFence>(), semaphore = vk.out<VkSemaphore>();
		vk.check(await vk.vkCreateFence(device, { flags: VK_FENCE_CREATE_SIGNALED_BIT }, null, fence));
		vk.check(await vk.vkCreateSemaphore(device, {}, null, semaphore));
		frames.push({ commandBuffer: pCommandBuffers.value[i], inFlight: fence.value, imageAvailable: semaphore.value });
	}

	return {
		vk, loaded, canvas, mode: support.mode, instance, physicalDevice, deviceName: String(properties.value.deviceName), memoryTypes,
		maxAnisotropy: anisotropy ? Math.min(8, Number(properties.value.limits.maxSamplerAnisotropy) || 1) : 1,
		device, queueFamily, queue: pQueue.value, surface, surfaceFormat, swapchain: null, commandPool: pPool.value, frames, frame: 0
	};
}

/** A swapchain at the surface's current extent (the canvas's size), with a view and a semaphore per image. */
export async function createSwapchain(gpu: Gpu): Promise<Swapchain> {
	const { vk, device } = gpu;
	const capabilities = vk.out();
	vk.check(await vk.vkGetPhysicalDeviceSurfaceCapabilitiesKHR(gpu.physicalDevice, gpu.surface, capabilities));
	const minImages: number = capabilities.value.minImageCount, maxImages: number = capabilities.value.maxImageCount;
	const { width, height }: { width: number; height: number } = capabilities.value.currentExtent;

	const pSwapchain = vk.out<VkSwapchainKHR>();
	vk.check(await vk.vkCreateSwapchainKHR(device, {
		surface: gpu.surface, minImageCount: Math.max(minImages, Math.min(3, maxImages || 3)),
		imageFormat: gpu.surfaceFormat, imageColorSpace: VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
		imageExtent: { width, height }, imageArrayLayers: 1, imageUsage: VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
		imageSharingMode: VK_SHARING_MODE_EXCLUSIVE, preTransform: VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
		compositeAlpha: VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, presentMode: VK_PRESENT_MODE_FIFO_KHR, clipped: true
	}, null, pSwapchain));

	const imageCount = vk.out(0), pImages = vk.out<VkImage[]>();
	vk.check(await vk.vkGetSwapchainImagesKHR(device, pSwapchain.value, imageCount, null));
	vk.check(await vk.vkGetSwapchainImagesKHR(device, pSwapchain.value, imageCount, pImages));
	const swapchain: Swapchain = { handle: pSwapchain.value, format: gpu.surfaceFormat, width, height, images: pImages.value, views: [], renderFinished: [] };
	for (const image of swapchain.images) {
		const view = vk.out<VkImageView>(), semaphore = vk.out<VkSemaphore>();
		vk.check(await vk.vkCreateImageView(device, {
			image, viewType: VK_IMAGE_VIEW_TYPE_2D, format: swapchain.format,
			subresourceRange: { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: 1 }
		}, null, view));
		vk.check(await vk.vkCreateSemaphore(device, {}, null, semaphore));
		swapchain.views.push(view.value);
		swapchain.renderFinished.push(semaphore.value);
	}
	gpu.swapchain = swapchain;
	return swapchain;
}

export async function destroySwapchain(gpu: Gpu): Promise<void> {
	const { vk, device, swapchain } = gpu;
	if (!swapchain) return;
	gpu.swapchain = null;
	for (const view of swapchain.views) await vk.vkDestroyImageView(device, view, null);
	for (const semaphore of swapchain.renderFinished) await vk.vkDestroySemaphore(device, semaphore, null);
	await vk.vkDestroySwapchainKHR(device, swapchain.handle, null);
}

/** Waits until the slot's previous frame is done, acquires an image and begins the slot's command buffer.
 *  Returns null when the swapchain no longer fits the surface (recreate it and try again). */
export async function beginFrame(gpu: Gpu): Promise<{ slot: FrameSlot; index: number; imageIndex: number; cmd: VkCommandBuffer } | null> {
	const { vk, device } = gpu;
	const slot = gpu.frames[gpu.frame], swapchain = gpu.swapchain!;
	vk.check(await vk.vkWaitForFences(device, 1, [slot.inFlight], true, UINT64_MAX));
	const imageIndex = vk.out(0);
	const acquired = await vk.vkAcquireNextImageKHR(device, swapchain.handle, UINT64_MAX, slot.imageAvailable, null, imageIndex);
	if (acquired === VK_ERROR_OUT_OF_DATE_KHR) return null;
	vk.check(acquired);
	vk.check(await vk.vkResetFences(device, 1, [slot.inFlight]));
	vk.check(await vk.vkResetCommandBuffer(slot.commandBuffer, 0));
	vk.check(await vk.vkBeginCommandBuffer(slot.commandBuffer, { flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT }));
	return { slot, index: gpu.frame, imageIndex: imageIndex.value, cmd: slot.commandBuffer };
}

/** Ends the command buffer, submits it and presents the image. False: the swapchain should be recreated. */
export async function endFrame(gpu: Gpu, imageIndex: number): Promise<boolean> {
	const { vk } = gpu;
	const slot = gpu.frames[gpu.frame], swapchain = gpu.swapchain!;
	vk.check(await vk.vkEndCommandBuffer(slot.commandBuffer));
	const renderFinished = swapchain.renderFinished[imageIndex];
	vk.check(await vk.vkQueueSubmit(gpu.queue, 1, [{
		pWaitSemaphores: [slot.imageAvailable], pWaitDstStageMask: [VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT],
		pCommandBuffers: [slot.commandBuffer], pSignalSemaphores: [renderFinished]
	}], slot.inFlight));
	const presented = await vk.vkQueuePresentKHR(gpu.queue, { pWaitSemaphores: [renderFinished], pSwapchains: [swapchain.handle], pImageIndices: [imageIndex] });
	gpu.frame = (gpu.frame + 1) % FRAMES_IN_FLIGHT;
	if (presented === VK_ERROR_OUT_OF_DATE_KHR || presented === VK_SUBOPTIMAL_KHR) return false;
	vk.check(presented);
	return true;
}

/** Records `record` into a temporary command buffer, submits it and waits for the queue (uploads, one-off passes). */
export async function submitOnce(gpu: Gpu, record: (cmd: VkCommandBuffer) => void): Promise<void> {
	const { vk, device } = gpu;
	const pCommandBuffers = vk.out<VkCommandBuffer[]>();
	vk.check(await vk.vkAllocateCommandBuffers(device, { commandPool: gpu.commandPool, level: VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount: 1 }, pCommandBuffers));
	const [cmd] = pCommandBuffers.value;
	vk.check(await vk.vkBeginCommandBuffer(cmd, { flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT }));
	record(cmd);
	vk.check(await vk.vkEndCommandBuffer(cmd));
	vk.check(await vk.vkQueueSubmit(gpu.queue, 1, [{ pCommandBuffers: [cmd] }], null));
	vk.check(await vk.vkQueueWaitIdle(gpu.queue));
	await vk.vkFreeCommandBuffers(device, gpu.commandPool, 1, [cmd]);
}

/** Everything createGpu made, in reverse. The objects the renderer made on the device must be gone already. */
export async function destroyGpu(gpu: Gpu): Promise<void> {
	const { vk, device } = gpu;
	await vk.vkDeviceWaitIdle(device);
	await destroySwapchain(gpu);
	for (const slot of gpu.frames) {
		await vk.vkDestroyFence(device, slot.inFlight, null);
		await vk.vkDestroySemaphore(device, slot.imageAvailable, null);
	}
	await vk.vkDestroyCommandPool(device, gpu.commandPool, null);
	await vk.vkDestroyDevice(device, null);
	await vk.vkDestroySurfaceKHR(gpu.instance, gpu.surface, null);
	await vk.vkDestroyInstance(gpu.instance, null);
}
