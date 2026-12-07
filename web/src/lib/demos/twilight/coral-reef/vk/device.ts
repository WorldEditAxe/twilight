// The reef's Vulkan objects: the instance, the device, the swapchain on the page's canvas, and the handful of object
// kinds the reef needs (buffers, images, samplers, shader modules, descriptor sets, pipelines).
//
// Plain Vulkan, as a C program writes it, through Twilight's createVk (@worldeditaxe/twilight-web/vulkan): C's commands
// and parameters, structures as objects with their C member names (sType and counts filled in), outputs in vk.out()
// boxes, VkResult numbers checked with vk.check. vkCmd* record synchronously; every other command returns a Promise (it
// may wait for the GPU: with JSPI, or with deferred waits without it).
// The window system is the page: the surface is a canvas (VK_TWILIGHT_canvas_surface, as VK_EXT_metal_surface names a
// layer), and from there on it is the usual swapchain: its extent from the surface's capabilities, its format from the
// surface's formats, vkAcquireNextImageKHR and vkQueuePresentKHR, and recreating it when either says it is out of date.

import type { Loaded } from '@worldeditaxe/twilight-web';
import {
	createVk,
	type Vk, type VkOut, type Ptr, type VkInstance, type VkPhysicalDevice, type VkDevice, type VkQueue, type VkCommandBuffer,
	type VkSurfaceKHR, type VkSwapchainKHR, type VkImage, type VkImageView, type VkSemaphore, type VkFence, type VkCommandPool,
	type VkDescriptorPool, type VkBuffer, type VkDeviceMemory, type VkSampler, type VkShaderModule, type VkDescriptorSetLayout,
	type VkPipelineLayout, type VkDescriptorSet, type VkPipeline, type VkFormat, type VkImageLayout, type VkDescriptorType,
	type VkCullModeFlags, type VkCompareOp, type VkFilter, type VkSamplerAddressMode, type VkWriteDescriptorSet,
	type VkRenderingAttachmentInfo, type VkColorSpaceKHR
} from '@worldeditaxe/twilight-web/vulkan';
import * as V from '@worldeditaxe/twilight-web/vulkan';

const UINT64_MAX = 0xffff_ffff_ffff_ffffn;
export const FRAMES_IN_FLIGHT = 2;

export interface Buffer {
	handle: VkBuffer;
	memory: VkDeviceMemory;
	size: number;
	/** The address of the mapped memory (host-visible buffers), or 0. */
	mapped: Ptr;
}

export interface Image {
	handle: VkImage;
	memory: VkDeviceMemory;
	view: VkImageView;
	format: VkFormat;
	width: number;
	height: number;
	mips: number;
	aspect: number;
	/** The layout the commands recorded so far leave it in. */
	layout: VkImageLayout;
}

export interface ImageDesc {
	width: number;
	height: number;
	format: VkFormat;
	usage: number;
	mips?: number;
}

export type BindingKind = 'uniform' | 'storage' | 'texture';
export interface BindingDesc {
	binding: number;
	kind: BindingKind;
	stages: number;
}

export type DescriptorWrite =
	| { binding: number; buffer: Buffer; range?: number }
	| { binding: number; image: Image; sampler: VkSampler };

export interface VertexBinding {
	stride: number;
	perInstance?: boolean;
	attributes: { location: number; format: VkFormat; offset: number }[];
}

export type Blend = 'none' | 'alpha' | 'additive' | 'premultiplied';

export interface GraphicsPipelineDesc {
	vertex: VkShaderModule;
	fragment: VkShaderModule;
	layout: VkPipelineLayout;
	bindings?: VertexBinding[];
	colorFormats: VkFormat[];
	depthFormat?: VkFormat;
	depthTest?: boolean;
	depthWrite?: boolean;
	depthCompare?: VkCompareOp;
	cull?: VkCullModeFlags;
	blend?: Blend;
	/** Constant and slope factors (shadow maps). */
	depthBias?: [number, number];
}

export interface ColorTarget {
	view: VkImageView;
	image?: Image;
	/** Clear to this color; without it the previous contents are kept (`load`) or undefined (`discard`). */
	clear?: [number, number, number, number];
	load?: boolean;
}

export interface DepthTarget {
	image: Image;
	clear?: number;
	store?: boolean;
}

const KIND_TYPE: Record<BindingKind, VkDescriptorType> = {
	// Dynamic: the offset is given when the set is bound, so that one set serves both frames in flight.
	uniform: V.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
	storage: V.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	texture: V.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
};

const isDepth = (format: VkFormat): boolean => format === V.VK_FORMAT_D32_SFLOAT;

export class Gpu {
	readonly vk: Vk;
	readonly canvas: HTMLCanvasElement;

	instance = 0 as VkInstance;
	physical = 0 as VkPhysicalDevice;
	device = 0 as VkDevice;
	queue = 0 as VkQueue;
	surface = 0n as VkSurfaceKHR;

	swapchain = 0n as VkSwapchainKHR;
	swapFormat: VkFormat = V.VK_FORMAT_B8G8R8A8_UNORM;
	swapWidth = 0;
	swapHeight = 0;
	swapViews: VkImageView[] = [];
	#swapImages: VkImage[] = [];
	#rendered: VkSemaphore[] = [];
	#imageIndex = 0;
	#colorSpace: VkColorSpaceKHR = V.VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
	/** vkQueuePresentKHR said the swapchain no longer matches the surface: recreate it before the next frame. */
	#stale = false;

	#pool = 0n as VkCommandPool;
	/**
	 * Two frames in flight: while the GPU draws one frame the next is recorded. Each has its command buffer, the fence
	 * that tells when the GPU has finished it, and the semaphore its swapchain image is acquired with; `frame` is the one
	 * being recorded. What the CPU rewrites every frame (uniforms, instances) therefore exists twice too: see reef.ts.
	 */
	frame = 0;
	#cmds: VkCommandBuffer[] = [];
	#fences: VkFence[] = [];
	#acquired: VkSemaphore[] = [];
	/** A command buffer for uploads and one-time passes. */
	#setupCmd = 0 as VkCommandBuffer;
	#descriptorPool = 0n as VkDescriptorPool;
	#memoryTypes: number[] = [];
	/** Destructors of everything created, run in reverse by dispose(). */
	#cleanup: (() => Promise<unknown>)[] = [];
	#images = new Set<Image>();

	private constructor(loaded: Loaded, canvas: HTMLCanvasElement) {
		this.vk = createVk(loaded);
		this.canvas = canvas;
	}

	/** `canvas`: where the surface presents. Its width and height are the surface's extent. */
	static async create(loaded: Loaded, canvas: HTMLCanvasElement): Promise<Gpu> {
		const gpu = new Gpu(loaded, canvas);
		await gpu.#init();
		return gpu;
	}

	// -- instance, device, frame objects --------------------------------------------------------------------------------

	async #init(): Promise<void> {
		const vk = this.vk;

		const pInstance = vk.out<VkInstance>();
		vk.check(await vk.vkCreateInstance({
			pApplicationInfo: { pApplicationName: 'Coral Reef', pEngineName: 'reef.ts', apiVersion: V.VK_API_VERSION_1_3 },
			ppEnabledExtensionNames: ['VK_KHR_surface', 'VK_TWILIGHT_canvas_surface']
		}, null, pInstance));
		this.instance = pInstance.value;

		const count = vk.out(1), physicalDevices = vk.out<VkPhysicalDevice[]>();
		vk.check(await vk.vkEnumeratePhysicalDevices(this.instance, count, physicalDevices));
		if (count.value < 1) throw new Error('Twilight reports no Vulkan device.');
		this.physical = physicalDevices.value[0];

		const memory = vk.out<VkOut<'VkPhysicalDeviceMemoryProperties'>>();
		await vk.vkGetPhysicalDeviceMemoryProperties(this.physical, memory);
		for (let i = 0; i < memory.value.memoryTypeCount; i++) this.#memoryTypes.push(memory.value.memoryTypes[i].propertyFlags);

		const pSurface = vk.out<VkSurfaceKHR>();
		vk.check(await vk.vkCreateCanvasSurfaceTWILIGHT(this.instance, { canvas: this.canvas }, null, pSurface));
		this.surface = pSurface.value;
		// The swapchain's format: the surface's first 8-bit UNORM one (the composite pass encodes for display itself, so
		// not an sRGB format), or failing that whatever it lists first.
		const formatCount = vk.out(16), formats = vk.out<VkOut<'VkSurfaceFormatKHR'>[]>();
		vk.check(await vk.vkGetPhysicalDeviceSurfaceFormatsKHR(this.physical, this.surface, formatCount, formats));
		const plain = formats.value.find((f) => f.format === V.VK_FORMAT_B8G8R8A8_UNORM || f.format === V.VK_FORMAT_R8G8B8A8_UNORM) ?? formats.value[0];
		if (!plain) throw new Error('The canvas surface offers no format.');
		this.swapFormat = plain.format;
		this.#colorSpace = plain.colorSpace;

		// Vulkan 1.3's dynamic rendering: render passes without VkRenderPass and VkFramebuffer objects.
		const pDevice = vk.out<VkDevice>();
		vk.check(await vk.vkCreateDevice(this.physical, {
			pNext: { sType: V.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, dynamicRendering: 1 },
			pQueueCreateInfos: [{ queueFamilyIndex: 0, queueCount: 1, pQueuePriorities: [1] }],
			ppEnabledExtensionNames: ['VK_KHR_swapchain']
		}, null, pDevice));
		this.device = pDevice.value;
		const pQueue = vk.out<VkQueue>();
		await vk.vkGetDeviceQueue(this.device, 0, 0, pQueue);
		this.queue = pQueue.value;

		const pPool = vk.out<VkCommandPool>();
		vk.check(await vk.vkCreateCommandPool(this.device, {
			flags: V.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
			queueFamilyIndex: 0
		}, null, pPool));
		this.#pool = pPool.value;
		const commandBuffers = vk.out<VkCommandBuffer[]>();
		vk.check(await vk.vkAllocateCommandBuffers(this.device, {
			commandPool: this.#pool,
			level: V.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
			commandBufferCount: FRAMES_IN_FLIGHT + 1
		}, commandBuffers));
		this.#cmds = commandBuffers.value.slice(0, FRAMES_IN_FLIGHT);
		this.#setupCmd = commandBuffers.value[FRAMES_IN_FLIGHT];
		for (let i = 0; i < FRAMES_IN_FLIGHT; i++) {
			const pFence = vk.out<VkFence>();
			vk.check(await vk.vkCreateFence(this.device, { flags: V.VK_FENCE_CREATE_SIGNALED_BIT }, null, pFence));
			this.#fences.push(pFence.value);
			this.#acquired.push(await this.#semaphore());
		}

		const pDescriptorPool = vk.out<VkDescriptorPool>();
		vk.check(await vk.vkCreateDescriptorPool(this.device, {
			maxSets: 64,
			pPoolSizes: [
				{ type: V.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, descriptorCount: 64 },
				{ type: V.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount: 16 },
				{ type: V.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, descriptorCount: 256 }
			]
		}, null, pDescriptorPool));
		this.#descriptorPool = pDescriptorPool.value;

	}

	async #semaphore(): Promise<VkSemaphore> {
		const pSemaphore = this.vk.out<VkSemaphore>();
		this.vk.check(await this.vk.vkCreateSemaphore(this.device, {}, null, pSemaphore));
		return pSemaphore.value;
	}

	// -- swapchain ------------------------------------------------------------------------------------------------------

	/** (Re)creates the swapchain at the canvas's size. Nothing may be in flight: call waitIdle() first. */
	async createSwapchain(): Promise<void> {
		const vk = this.vk;
		await this.#destroySwapchain();
		const capabilities = vk.out<VkOut<'VkSurfaceCapabilitiesKHR'>>();
		vk.check(await vk.vkGetPhysicalDeviceSurfaceCapabilitiesKHR(this.physical, this.surface, capabilities));
		this.swapWidth = capabilities.value.currentExtent.width;
		this.swapHeight = capabilities.value.currentExtent.height;
		this.#stale = false;
		const pSwapchain = vk.out<VkSwapchainKHR>();
		vk.check(await vk.vkCreateSwapchainKHR(this.device, {
			surface: this.surface,
			minImageCount: 3,
			imageFormat: this.swapFormat,
			imageColorSpace: this.#colorSpace,
			imageExtent: { width: this.swapWidth, height: this.swapHeight },
			imageArrayLayers: 1,
			imageUsage: V.VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
			imageSharingMode: V.VK_SHARING_MODE_EXCLUSIVE,
			preTransform: V.VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
			compositeAlpha: V.VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
			presentMode: V.VK_PRESENT_MODE_FIFO_KHR,
			clipped: V.VK_TRUE
		}, null, pSwapchain));
		this.swapchain = pSwapchain.value;

		const count = vk.out(8), images = vk.out<VkImage[]>();
		vk.check(await vk.vkGetSwapchainImagesKHR(this.device, this.swapchain, count, images));
		this.#swapImages = images.value;
		for (const image of this.#swapImages) {
			this.swapViews.push(await this.#view(image, this.swapFormat, V.VK_IMAGE_ASPECT_COLOR_BIT, 1));
			this.#rendered.push(await this.#semaphore());
		}
	}

	async #destroySwapchain(): Promise<void> {
		const vk = this.vk;
		for (const view of this.swapViews) await vk.vkDestroyImageView(this.device, view, null);
		for (const s of this.#rendered) await vk.vkDestroySemaphore(this.device, s, null);
		if (this.swapchain) await vk.vkDestroySwapchainKHR(this.device, this.swapchain, null);
		this.swapViews = [];
		this.#swapImages = [];
		this.#rendered = [];
		this.swapchain = 0n as VkSwapchainKHR;
	}

	// -- frames ---------------------------------------------------------------------------------------------------------

	/** The command buffer of the frame being recorded. */
	get cmd(): VkCommandBuffer {
		return this.#cmds[this.frame];
	}

	/**
	 * Waits until the GPU has finished the frame that last used this frame's slot (two frames ago), acquires a swapchain
	 * image and starts recording. Returns the image's view; or null when the swapchain had to be recreated (the surface
	 * changed size): the caller remakes what depends on its extent and draws the next frame.
	 */
	async beginFrame(): Promise<VkImageView | null> {
		const vk = this.vk, fence = this.#fences[this.frame];
		vk.check(await vk.vkWaitForFences(this.device, 1, [fence], V.VK_TRUE, UINT64_MAX));
		const imageIndex = vk.out<number>();
		const acquired = this.#stale ? V.VK_ERROR_OUT_OF_DATE_KHR
			: await vk.vkAcquireNextImageKHR(this.device, this.swapchain, UINT64_MAX, this.#acquired[this.frame], null, imageIndex);
		if (acquired === V.VK_ERROR_OUT_OF_DATE_KHR) {
			await this.waitIdle();
			await this.createSwapchain();
			return null;                                         // (the fence is still signaled: nothing was submitted)
		}
		vk.check(acquired);                                      // (VK_SUBOPTIMAL_KHR is a success: draw, and recreate after)
		vk.check(await vk.vkResetFences(this.device, 1, [fence]));
		this.#imageIndex = imageIndex.value;
		vk.check(await vk.vkResetCommandBuffer(this.cmd, 0));
		vk.check(await vk.vkBeginCommandBuffer(this.cmd, { flags: V.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT }));
		return this.swapViews[this.#imageIndex];
	}

	/** Ends recording, submits and presents. */
	async endFrame(): Promise<void> {
		const vk = this.vk;
		const image = this.#swapImages[this.#imageIndex];
		this.#barrier(this.cmd, image, V.VK_IMAGE_ASPECT_COLOR_BIT, V.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, V.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
		vk.check(await vk.vkEndCommandBuffer(this.cmd));
		const rendered = this.#rendered[this.#imageIndex];
		vk.check(await vk.vkQueueSubmit(this.queue, 1, {
			pWaitSemaphores: [this.#acquired[this.frame]],
			pWaitDstStageMask: [V.VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT],
			pCommandBuffers: [this.cmd],
			pSignalSemaphores: [rendered]
		}, this.#fences[this.frame]));
		const presented = await vk.vkQueuePresentKHR(this.queue, {
			pWaitSemaphores: [rendered],
			pSwapchains: [this.swapchain],
			pImageIndices: [this.#imageIndex]
		});
		if (presented === V.VK_SUBOPTIMAL_KHR || presented === V.VK_ERROR_OUT_OF_DATE_KHR) this.#stale = true;
		else vk.check(presented);
		this.frame = (this.frame + 1) % FRAMES_IN_FLIGHT;
	}

	async waitIdle(): Promise<void> {
		this.vk.check(await this.vk.vkDeviceWaitIdle(this.device));
	}

	/** Records commands with `record`, submits them and waits (uploads, one-time passes). */
	async once(record: (cmd: VkCommandBuffer) => void): Promise<void> {
		const vk = this.vk;
		const cmd = this.#setupCmd;
		vk.check(await vk.vkResetCommandBuffer(cmd, 0));
		vk.check(await vk.vkBeginCommandBuffer(cmd, { flags: V.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT }));
		record(cmd);
		vk.check(await vk.vkEndCommandBuffer(cmd));
		vk.check(await vk.vkQueueSubmit(this.queue, 1, { pCommandBuffers: [cmd] }, null));
		vk.check(await vk.vkQueueWaitIdle(this.queue));
	}

	// -- memory, buffers ------------------------------------------------------------------------------------------------

	#memoryType(bits: number, flags: number): number {
		for (let i = 0; i < this.#memoryTypes.length; i++) if (bits & (1 << i) && (this.#memoryTypes[i] & flags) === flags) return i;
		throw new Error(`no Vulkan memory type with flags 0x${flags.toString(16)}`);
	}

	async #allocate(requirements: VkOut<'VkMemoryRequirements'>, flags: number): Promise<VkDeviceMemory> {
		const pMemory = this.vk.out<VkDeviceMemory>();
		this.vk.check(await this.vk.vkAllocateMemory(this.device, {
			allocationSize: requirements.size,
			memoryTypeIndex: this.#memoryType(requirements.memoryTypeBits, flags)
		}, null, pMemory));
		return pMemory.value;
	}

	/** A buffer with its own memory. A host-visible one stays mapped: write with vk.mem.write at `buffer.mapped`. */
	async createBuffer(size: number, usage: number, hostVisible = false, keep = true): Promise<Buffer> {
		const vk = this.vk;
		const pBuffer = vk.out<VkBuffer>();
		vk.check(await vk.vkCreateBuffer(this.device, { size, usage, sharingMode: V.VK_SHARING_MODE_EXCLUSIVE }, null, pBuffer));
		const handle = pBuffer.value;
		const requirements = vk.out<VkOut<'VkMemoryRequirements'>>();
		await vk.vkGetBufferMemoryRequirements(this.device, handle, requirements);
		const memory = await this.#allocate(requirements.value, hostVisible
			? V.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | V.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
			: V.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
		vk.check(await vk.vkBindBufferMemory(this.device, handle, memory, 0));
		let mapped: Ptr = 0;
		if (hostVisible) {
			const ppData = vk.out<Ptr>();
			vk.check(await vk.vkMapMemory(this.device, memory, 0, V.VK_WHOLE_SIZE, 0, ppData));
			mapped = ppData.value;
		}
		const buffer: Buffer = { handle, memory, size, mapped };
		if (keep) this.#cleanup.push(() => this.destroyBuffer(buffer));
		return buffer;
	}

	async destroyBuffer(buffer: Buffer): Promise<void> {
		if (!buffer.handle) return;
		await this.vk.vkDestroyBuffer(this.device, buffer.handle, null);
		await this.vk.vkFreeMemory(this.device, buffer.memory, null);
		buffer.handle = 0n as VkBuffer;
	}

	/** A device-local buffer holding `data`, filled through a staging buffer and vkCmdCopyBuffer. */
	async createBufferWith(data: ArrayBufferView, usage: number): Promise<Buffer> {
		const size = Math.max(16, (data.byteLength + 3) & ~3);
		const staging = await this.createBuffer(size, V.VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, false);
		this.vk.mem.write(staging.mapped, data);
		const buffer = await this.createBuffer(size, usage | V.VK_BUFFER_USAGE_TRANSFER_DST_BIT);
		await this.once((cmd) => {
			this.vk.vkCmdCopyBuffer(cmd, staging.handle, buffer.handle, 1, { srcOffset: 0, dstOffset: 0, size });
		});
		await this.destroyBuffer(staging);
		return buffer;
	}

	// -- images ---------------------------------------------------------------------------------------------------------

	async #view(image: VkImage, format: VkFormat, aspect: number, mips: number): Promise<VkImageView> {
		const pView = this.vk.out<VkImageView>();
		this.vk.check(await this.vk.vkCreateImageView(this.device, {
			image,
			viewType: V.VK_IMAGE_VIEW_TYPE_2D,
			format,
			subresourceRange: { aspectMask: aspect, baseMipLevel: 0, levelCount: mips, baseArrayLayer: 0, layerCount: 1 }
		}, null, pView));
		return pView.value;
	}

	/** A 2D image with its memory and a view of all its levels. Destroy with destroyImage (or dispose()). */
	async createImage(desc: ImageDesc): Promise<Image> {
		const vk = this.vk;
		const mips = desc.mips ?? 1;
		const pImage = vk.out<VkImage>();
		vk.check(await vk.vkCreateImage(this.device, {
			imageType: V.VK_IMAGE_TYPE_2D,
			format: desc.format,
			extent: { width: desc.width, height: desc.height, depth: 1 },
			mipLevels: mips,
			arrayLayers: 1,
			samples: V.VK_SAMPLE_COUNT_1_BIT,
			tiling: V.VK_IMAGE_TILING_OPTIMAL,
			usage: desc.usage,
			sharingMode: V.VK_SHARING_MODE_EXCLUSIVE,
			initialLayout: V.VK_IMAGE_LAYOUT_UNDEFINED
		}, null, pImage));
		const handle = pImage.value;
		const requirements = vk.out<VkOut<'VkMemoryRequirements'>>();
		await vk.vkGetImageMemoryRequirements(this.device, handle, requirements);
		const memory = await this.#allocate(requirements.value, V.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
		vk.check(await vk.vkBindImageMemory(this.device, handle, memory, 0));
		const aspect = isDepth(desc.format) ? V.VK_IMAGE_ASPECT_DEPTH_BIT : V.VK_IMAGE_ASPECT_COLOR_BIT;
		const view = await this.#view(handle, desc.format, aspect, mips);
		const image: Image = { handle, memory, view, format: desc.format, width: desc.width, height: desc.height, mips, aspect, layout: V.VK_IMAGE_LAYOUT_UNDEFINED };
		this.#images.add(image);
		return image;
	}

	async destroyImage(image: Image): Promise<void> {
		if (!this.#images.delete(image)) return;
		await this.vk.vkDestroyImageView(this.device, image.view, null);
		await this.vk.vkDestroyImage(this.device, image.handle, null);
		await this.vk.vkFreeMemory(this.device, image.memory, null);
	}

	/** A sampled image filled with `levels` (level 0 first; tightly packed texels). */
	async createTexture(width: number, height: number, format: VkFormat, levels: ArrayBufferView[]): Promise<Image> {
		const image = await this.createImage({
			width, height, format, mips: levels.length,
			usage: V.VK_IMAGE_USAGE_SAMPLED_BIT | V.VK_IMAGE_USAGE_TRANSFER_DST_BIT
		});
		const total = levels.reduce((n, l) => n + ((l.byteLength + 3) & ~3), 0);
		const staging = await this.createBuffer(total, V.VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, false);
		const offsets: number[] = [];
		let at = 0;
		for (const level of levels) {
			this.vk.mem.write(staging.mapped, level, at);
			offsets.push(at);
			at += (level.byteLength + 3) & ~3;
		}
		await this.once((cmd) => {
			this.transition(cmd, image, V.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
			this.vk.vkCmdCopyBufferToImage(cmd, staging.handle, image.handle, V.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, levels.length, levels.map((_, level) => ({
				bufferOffset: offsets[level],
				imageSubresource: { aspectMask: V.VK_IMAGE_ASPECT_COLOR_BIT, mipLevel: level, baseArrayLayer: 0, layerCount: 1 },
				imageExtent: { width: Math.max(1, width >> level), height: Math.max(1, height >> level), depth: 1 }
			})));
			this.transition(cmd, image, V.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		});
		await this.destroyBuffer(staging);
		return image;
	}

	async createSampler(opts: { filter?: VkFilter; address?: VkSamplerAddressMode; mips?: boolean; compare?: VkCompareOp; anisotropy?: number } = {}): Promise<VkSampler> {
		const filter = opts.filter ?? V.VK_FILTER_LINEAR;
		const address = opts.address ?? V.VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
		const pSampler = this.vk.out<VkSampler>();
		this.vk.check(await this.vk.vkCreateSampler(this.device, {
			magFilter: filter,
			minFilter: filter,
			mipmapMode: opts.mips ? V.VK_SAMPLER_MIPMAP_MODE_LINEAR : V.VK_SAMPLER_MIPMAP_MODE_NEAREST,
			addressModeU: address,
			addressModeV: address,
			addressModeW: address,
			anisotropyEnable: opts.anisotropy ? V.VK_TRUE : V.VK_FALSE,
			maxAnisotropy: opts.anisotropy ?? 1,
			compareEnable: opts.compare === undefined ? V.VK_FALSE : V.VK_TRUE,
			compareOp: opts.compare ?? V.VK_COMPARE_OP_ALWAYS,
			minLod: 0,
			maxLod: opts.mips ? 16 : 0,
			borderColor: V.VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE
		}, null, pSampler));
		const sampler = pSampler.value;
		this.#cleanup.push(() => this.vk.vkDestroySampler(this.device, sampler, null));
		return sampler;
	}

	// -- shaders, descriptors, pipelines --------------------------------------------------------------------------------

	async createShader(words: Uint32Array): Promise<VkShaderModule> {
		const pShader = this.vk.out<VkShaderModule>();
		this.vk.check(await this.vk.vkCreateShaderModule(this.device, { codeSize: words.byteLength, pCode: words }, null, pShader));
		const shader = pShader.value;
		this.#cleanup.push(() => this.vk.vkDestroyShaderModule(this.device, shader, null));
		return shader;
	}

	async createSetLayout(bindings: BindingDesc[]): Promise<VkDescriptorSetLayout> {
		const pLayout = this.vk.out<VkDescriptorSetLayout>();
		this.vk.check(await this.vk.vkCreateDescriptorSetLayout(this.device, {
			pBindings: bindings.map((b) => ({ binding: b.binding, descriptorType: KIND_TYPE[b.kind], descriptorCount: 1, stageFlags: b.stages }))
		}, null, pLayout));
		const layout = pLayout.value;
		this.#cleanup.push(() => this.vk.vkDestroyDescriptorSetLayout(this.device, layout, null));
		return layout;
	}

	async createPipelineLayout(setLayouts: VkDescriptorSetLayout[], pushConstants?: { stages: number; size: number }): Promise<VkPipelineLayout> {
		const pLayout = this.vk.out<VkPipelineLayout>();
		this.vk.check(await this.vk.vkCreatePipelineLayout(this.device, {
			pSetLayouts: setLayouts,
			pPushConstantRanges: pushConstants ? [{ stageFlags: pushConstants.stages, offset: 0, size: pushConstants.size }] : null
		}, null, pLayout));
		const layout = pLayout.value;
		this.#cleanup.push(() => this.vk.vkDestroyPipelineLayout(this.device, layout, null));
		return layout;
	}

	async allocateSet(layout: VkDescriptorSetLayout): Promise<VkDescriptorSet> {
		const sets = this.vk.out<VkDescriptorSet[]>();
		this.vk.check(await this.vk.vkAllocateDescriptorSets(this.device, {
			descriptorPool: this.#descriptorPool,
			descriptorSetCount: 1,
			pSetLayouts: [layout]
		}, sets));
		return sets.value[0];
	}

	/** vkUpdateDescriptorSets: buffers (whole) and combined image samplers. */
	async writeSet(set: VkDescriptorSet, layout: BindingDesc[], writes: DescriptorWrite[]): Promise<void> {
		const items = writes.map((w): VkWriteDescriptorSet => {
			const kind = layout.find((b) => b.binding === w.binding)?.kind;
			if (!kind) throw new Error(`reef: no binding ${w.binding} in the set layout`);
			const base = { dstSet: set, dstBinding: w.binding, descriptorCount: 1, descriptorType: KIND_TYPE[kind] };
			if ('buffer' in w) return { ...base, pBufferInfo: { buffer: w.buffer.handle, offset: 0, range: w.range ?? V.VK_WHOLE_SIZE } };
			return {
				...base,
				pImageInfo: {
					sampler: w.sampler,
					imageView: w.image.view,
					imageLayout: isDepth(w.image.format) ? V.VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : V.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
				}
			};
		});
		await this.vk.vkUpdateDescriptorSets(this.device, items.length, items, 0, null);
	}

	async createGraphicsPipeline(desc: GraphicsPipelineDesc): Promise<VkPipeline> {
		const bindings = desc.bindings ?? [];
		const blend = desc.blend ?? 'none';
		const attachment = {
			blendEnable: blend === 'none' ? V.VK_FALSE : V.VK_TRUE,
			srcColorBlendFactor: blend === 'alpha' ? V.VK_BLEND_FACTOR_SRC_ALPHA : V.VK_BLEND_FACTOR_ONE,
			dstColorBlendFactor: blend === 'additive' ? V.VK_BLEND_FACTOR_ONE : V.VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
			colorBlendOp: V.VK_BLEND_OP_ADD,
			srcAlphaBlendFactor: V.VK_BLEND_FACTOR_ONE,
			dstAlphaBlendFactor: blend === 'additive' ? V.VK_BLEND_FACTOR_ONE : V.VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
			alphaBlendOp: V.VK_BLEND_OP_ADD,
			colorWriteMask: V.VK_COLOR_COMPONENT_R_BIT | V.VK_COLOR_COMPONENT_G_BIT | V.VK_COLOR_COMPONENT_B_BIT | V.VK_COLOR_COMPONENT_A_BIT
		};
		const pipelines = this.vk.out<VkPipeline[]>();
		this.vk.check(await this.vk.vkCreateGraphicsPipelines(this.device, null, 1, {
			// Dynamic rendering: the attachment formats come here instead of a VkRenderPass.
			pNext: {
				sType: V.VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
				colorAttachmentCount: desc.colorFormats.length,
				pColorAttachmentFormats: desc.colorFormats,
				depthAttachmentFormat: desc.depthFormat ?? V.VK_FORMAT_UNDEFINED
			},
			pStages: [
				{ stage: V.VK_SHADER_STAGE_VERTEX_BIT, module: desc.vertex, pName: 'main' },
				{ stage: V.VK_SHADER_STAGE_FRAGMENT_BIT, module: desc.fragment, pName: 'main' }
			],
			pVertexInputState: {
				pVertexBindingDescriptions: bindings.map((b, binding) => ({
					binding,
					stride: b.stride,
					inputRate: b.perInstance ? V.VK_VERTEX_INPUT_RATE_INSTANCE : V.VK_VERTEX_INPUT_RATE_VERTEX
				})),
				pVertexAttributeDescriptions: bindings.flatMap((b, binding) => b.attributes.map((a) => ({ ...a, binding })))
			},
			pInputAssemblyState: { topology: V.VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST },
			pViewportState: { viewportCount: 1, scissorCount: 1 },
			pRasterizationState: {
				polygonMode: V.VK_POLYGON_MODE_FILL,
				cullMode: desc.cull ?? V.VK_CULL_MODE_NONE,
				frontFace: V.VK_FRONT_FACE_COUNTER_CLOCKWISE,
				depthBiasEnable: desc.depthBias ? V.VK_TRUE : V.VK_FALSE,
				depthBiasConstantFactor: desc.depthBias?.[0] ?? 0,
				depthBiasSlopeFactor: desc.depthBias?.[1] ?? 0,
				lineWidth: 1
			},
			pMultisampleState: { rasterizationSamples: V.VK_SAMPLE_COUNT_1_BIT },
			pDepthStencilState: {
				depthTestEnable: desc.depthTest ? V.VK_TRUE : V.VK_FALSE,
				depthWriteEnable: desc.depthWrite ? V.VK_TRUE : V.VK_FALSE,
				depthCompareOp: desc.depthCompare ?? V.VK_COMPARE_OP_LESS_OR_EQUAL,
				minDepthBounds: 0,
				maxDepthBounds: 1
			},
			pColorBlendState: { pAttachments: desc.colorFormats.map(() => attachment) },
			pDynamicState: { pDynamicStates: [V.VK_DYNAMIC_STATE_VIEWPORT, V.VK_DYNAMIC_STATE_SCISSOR] },
			layout: desc.layout
		}, null, pipelines));
		const pipeline = pipelines.value[0];
		this.#cleanup.push(() => this.vk.vkDestroyPipeline(this.device, pipeline, null));
		return pipeline;
	}

	async createComputePipeline(shader: VkShaderModule, layout: VkPipelineLayout): Promise<VkPipeline> {
		const pipelines = this.vk.out<VkPipeline[]>();
		this.vk.check(await this.vk.vkCreateComputePipelines(this.device, null, 1, {
			stage: { stage: V.VK_SHADER_STAGE_COMPUTE_BIT, module: shader, pName: 'main' },
			layout
		}, null, pipelines));
		const pipeline = pipelines.value[0];
		this.#cleanup.push(() => this.vk.vkDestroyPipeline(this.device, pipeline, null));
		return pipeline;
	}

	// -- recording (synchronous) ----------------------------------------------------------------------------------------

	#barrier(cmd: VkCommandBuffer, image: VkImage, aspect: number, from: VkImageLayout, to: VkImageLayout): void {
		const all = V.VK_ACCESS_SHADER_READ_BIT | V.VK_ACCESS_SHADER_WRITE_BIT | V.VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
			V.VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | V.VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
			V.VK_ACCESS_TRANSFER_READ_BIT | V.VK_ACCESS_TRANSFER_WRITE_BIT;
		this.vk.vkCmdPipelineBarrier(cmd, V.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, V.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, null, 0, null, 1, {
			srcAccessMask: from === V.VK_IMAGE_LAYOUT_UNDEFINED ? 0 : all,
			dstAccessMask: to === V.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR ? 0 : all,
			oldLayout: from,
			newLayout: to,
			srcQueueFamilyIndex: V.VK_QUEUE_FAMILY_IGNORED,
			dstQueueFamilyIndex: V.VK_QUEUE_FAMILY_IGNORED,
			image,
			subresourceRange: { aspectMask: aspect, baseMipLevel: 0, levelCount: V.VK_REMAINING_MIP_LEVELS, baseArrayLayer: 0, layerCount: V.VK_REMAINING_ARRAY_LAYERS }
		});
	}

	/** An image layout transition, when the image is not already in `layout`. `discard`: its contents are not needed. */
	transition(cmd: VkCommandBuffer, image: Image, layout: VkImageLayout, discard = false): void {
		if (image.layout === layout) return;
		this.#barrier(cmd, image.handle, image.aspect, discard ? V.VK_IMAGE_LAYOUT_UNDEFINED : image.layout, layout);
		image.layout = layout;
	}

	/** vkCmdCopyImage of the whole of `from` into `to` (same size and format); both end up readable by shaders. */
	copyImage(cmd: VkCommandBuffer, from: Image, to: Image): void {
		this.transition(cmd, from, V.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
		this.transition(cmd, to, V.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, true);
		const layers = { aspectMask: from.aspect, mipLevel: 0, baseArrayLayer: 0, layerCount: 1 };
		this.vk.vkCmdCopyImage(cmd, from.handle, V.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, to.handle, V.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, [{
			srcSubresource: layers, srcOffset: { x: 0, y: 0, z: 0 }, dstSubresource: layers, dstOffset: { x: 0, y: 0, z: 0 },
			extent: { width: from.width, height: from.height, depth: 1 }
		}]);
		this.sampled(cmd, from);
		this.sampled(cmd, to);
	}

	/** Makes `image` readable by the shaders of the passes that follow. */
	sampled(cmd: VkCommandBuffer, image: Image): void {
		this.transition(cmd, image, isDepth(image.format) ? V.VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : V.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	}

	/** vkCmdBeginRendering on these attachments (after their layout transitions), with the viewport and scissor on the whole area. */
	beginRendering(cmd: VkCommandBuffer, width: number, height: number, colors: ColorTarget[], depth?: DepthTarget): void {
		const vk = this.vk;
		for (const c of colors) {
			if (c.image) this.transition(cmd, c.image, V.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, !c.load);
			else this.#barrier(cmd, this.#swapImages[this.#imageIndex], V.VK_IMAGE_ASPECT_COLOR_BIT, V.VK_IMAGE_LAYOUT_UNDEFINED, V.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
		}
		if (depth) this.transition(cmd, depth.image, V.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, depth.clear !== undefined);
		vk.vkCmdBeginRendering(cmd, {
			renderArea: { offset: { x: 0, y: 0 }, extent: { width, height } },
			layerCount: 1,
			pColorAttachments: colors.map((c): VkRenderingAttachmentInfo => ({
				imageView: c.view,
				imageLayout: V.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
				loadOp: c.clear ? V.VK_ATTACHMENT_LOAD_OP_CLEAR : c.load ? V.VK_ATTACHMENT_LOAD_OP_LOAD : V.VK_ATTACHMENT_LOAD_OP_DONT_CARE,
				storeOp: V.VK_ATTACHMENT_STORE_OP_STORE,
				clearValue: { color: { float32: c.clear ?? [0, 0, 0, 0] } }
			})),
			pDepthAttachment: depth ? {
				imageView: depth.image.view,
				imageLayout: V.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
				loadOp: depth.clear !== undefined ? V.VK_ATTACHMENT_LOAD_OP_CLEAR : V.VK_ATTACHMENT_LOAD_OP_LOAD,
				storeOp: depth.store === false ? V.VK_ATTACHMENT_STORE_OP_DONT_CARE : V.VK_ATTACHMENT_STORE_OP_STORE,
				clearValue: { depthStencil: { depth: depth.clear ?? 1, stencil: 0 } }
			} : null
		});
		vk.vkCmdSetViewport(cmd, 0, 1, { x: 0, y: 0, width, height, minDepth: 0, maxDepth: 1 });
		vk.vkCmdSetScissor(cmd, 0, 1, { offset: { x: 0, y: 0 }, extent: { width, height } });
	}

	// -- teardown -------------------------------------------------------------------------------------------------------

	/** Destroys everything, in reverse order of creation. */
	async dispose(): Promise<void> {
		if (!this.device) return;
		const vk = this.vk;
		try {
			await this.waitIdle();
			for (const image of [...this.#images]) await this.destroyImage(image);
			for (const destroy of this.#cleanup.reverse()) await destroy();
			this.#cleanup = [];
			await this.#destroySwapchain();
			await vk.vkDestroyDescriptorPool(this.device, this.#descriptorPool, null);
			for (const s of this.#acquired) await vk.vkDestroySemaphore(this.device, s, null);
			for (const f of this.#fences) await vk.vkDestroyFence(this.device, f, null);
			await vk.vkDestroyCommandPool(this.device, this.#pool, null);
			await vk.vkDestroyDevice(this.device, null);
			await vk.vkDestroySurfaceKHR(this.instance, this.surface, null);
			await vk.vkDestroyInstance(this.instance, null);
		} finally {
			this.device = 0 as VkDevice;
		}
	}
}
