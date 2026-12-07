// Buffers, images, samplers, shader modules, descriptor sets and pipelines: each function is the handful of Vulkan
// calls a C program makes for that object.

import {
	VK_SHARING_MODE_EXCLUSIVE, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
	VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_WHOLE_SIZE, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	VK_IMAGE_TYPE_2D, VK_IMAGE_TYPE_3D, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_VIEW_TYPE_3D, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
	VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
	VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT,
	VK_QUEUE_FAMILY_IGNORED, VK_REMAINING_MIP_LEVELS, VK_REMAINING_ARRAY_LAYERS,
	VK_PIPELINE_STAGE_2_NONE, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
	VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
	VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, VK_ACCESS_2_NONE, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT,
	VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
	VK_ACCESS_2_SHADER_READ_BIT, VK_FILTER_LINEAR, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST,
	VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_COMPARE_OP_LESS_OR_EQUAL, VK_COMPARE_OP_GREATER_OR_EQUAL,
	VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
	VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_FRAGMENT_BIT,
	VK_VERTEX_INPUT_RATE_VERTEX, VK_VERTEX_INPUT_RATE_INSTANCE, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_POLYGON_MODE_FILL,
	VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_SRC_ALPHA,
	VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
	VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_STORE,
	type VkBuffer, type VkDeviceMemory, type VkImage, type VkImageView, type VkSampler, type VkShaderModule, type VkFormat,
	type VkDescriptorSetLayout, type VkDescriptorPool, type VkDescriptorSet, type VkPipelineLayout, type VkPipeline,
	type VkCommandBuffer, type VkImageLayout, type VkCullModeFlagBits, type VkFrontFace, type VkWriteDescriptorSet, type VkBufferImageCopy, type Ptr
} from '@worldeditaxe/twilight-web/vulkan';
import { submitOnce, type Gpu } from './gpu';

// -- memory -------------------------------------------------------------------------------------------------------------

/** The index of a memory type allowed by `typeBits` that has all of `properties` (findMemoryType of every tutorial). */
function findMemoryType(gpu: Gpu, typeBits: number, properties: number): number {
	const index = gpu.memoryTypes.findIndex((flags, i) => typeBits & (1 << i) && (flags & properties) === properties);
	if (index < 0) throw new Error(`no Vulkan memory type with properties 0x${properties.toString(16)}`);
	return index;
}

async function allocate(gpu: Gpu, requirements: { size: bigint; memoryTypeBits: number }, properties: number): Promise<VkDeviceMemory> {
	const memory = gpu.vk.out<VkDeviceMemory>();
	gpu.vk.check(await gpu.vk.vkAllocateMemory(gpu.device, {
		allocationSize: requirements.size, memoryTypeIndex: findMemoryType(gpu, requirements.memoryTypeBits, properties)
	}, null, memory));
	return memory.value;
}

// -- buffers ------------------------------------------------------------------------------------------------------------

export interface Buffer {
	handle: VkBuffer;
	memory: VkDeviceMemory;
	size: number;
	/** Address of the mapping (host-visible buffers stay mapped), or 0. */
	mapped: Ptr;
}

/** A buffer with its own memory. `host`: host-visible and coherent, mapped for its whole life. */
export async function createBuffer(gpu: Gpu, size: number, usage: number, host = false): Promise<Buffer> {
	const { vk, device } = gpu;
	const pBuffer = vk.out<VkBuffer>();
	vk.check(await vk.vkCreateBuffer(device, { size: BigInt(size), usage, sharingMode: VK_SHARING_MODE_EXCLUSIVE }, null, pBuffer));
	const requirements = vk.out();
	await vk.vkGetBufferMemoryRequirements(device, pBuffer.value, requirements);
	const memory = await allocate(gpu, requirements.value, host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	vk.check(await vk.vkBindBufferMemory(device, pBuffer.value, memory, 0n));
	let mapped: Ptr = 0;
	if (host) {
		const ppData = vk.out<Ptr>();
		vk.check(await vk.vkMapMemory(device, memory, 0n, VK_WHOLE_SIZE, 0, ppData));
		mapped = ppData.value;
	}
	return { handle: pBuffer.value, memory, size, mapped };
}

export async function destroyBuffer(gpu: Gpu, buffer: Buffer | null | undefined): Promise<void> {
	if (!buffer) return;
	await gpu.vk.vkDestroyBuffer(gpu.device, buffer.handle, null);
	await gpu.vk.vkFreeMemory(gpu.device, buffer.memory, null);
}

/** A device-local buffer holding `data`, filled through a staging buffer. */
export async function createBufferWith(gpu: Gpu, data: ArrayBufferView, usage: number): Promise<Buffer> {
	const size = Math.max(16, (data.byteLength + 3) & ~3);
	const buffer = await createBuffer(gpu, size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
	const staging = await createBuffer(gpu, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
	gpu.vk.mem.write(staging.mapped, data);
	await submitOnce(gpu, (cmd) => gpu.vk.vkCmdCopyBuffer(cmd, staging.handle, buffer.handle, 1, [{ srcOffset: 0n, dstOffset: 0n, size: BigInt(size) }]));
	await destroyBuffer(gpu, staging);
	return buffer;
}

// -- images -------------------------------------------------------------------------------------------------------------

export interface Image {
	handle: VkImage;
	memory: VkDeviceMemory;
	view: VkImageView;
	format: VkFormat;
	width: number;
	height: number;
	depth: number;
	mipLevels: number;
	aspect: number;
	/** The layout the image was left in by the last barrier recorded for it. */
	layout: VkImageLayout;
}

export interface ImageDesc {
	width: number;
	height: number;
	/** More than 1: a 3D image. */
	depth?: number;
	format: VkFormat;
	usage: number;
	mipLevels?: number;
	aspect?: number;
}

export async function createImage(gpu: Gpu, desc: ImageDesc): Promise<Image> {
	const { vk, device } = gpu;
	const depth = desc.depth ?? 1, mipLevels = desc.mipLevels ?? 1, aspect = desc.aspect ?? VK_IMAGE_ASPECT_COLOR_BIT;
	const pImage = vk.out<VkImage>();
	vk.check(await vk.vkCreateImage(device, {
		imageType: depth > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D, format: desc.format,
		extent: { width: desc.width, height: desc.height, depth }, mipLevels, arrayLayers: 1,
		samples: VK_SAMPLE_COUNT_1_BIT, tiling: VK_IMAGE_TILING_OPTIMAL, usage: desc.usage,
		sharingMode: VK_SHARING_MODE_EXCLUSIVE, initialLayout: VK_IMAGE_LAYOUT_UNDEFINED
	}, null, pImage));
	const requirements = vk.out();
	await vk.vkGetImageMemoryRequirements(device, pImage.value, requirements);
	const memory = await allocate(gpu, requirements.value, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	vk.check(await vk.vkBindImageMemory(device, pImage.value, memory, 0n));
	const pView = vk.out<VkImageView>();
	vk.check(await vk.vkCreateImageView(device, {
		image: pImage.value, viewType: depth > 1 ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D, format: desc.format,
		subresourceRange: { aspectMask: aspect, baseMipLevel: 0, levelCount: mipLevels, baseArrayLayer: 0, layerCount: 1 }
	}, null, pView));
	return { handle: pImage.value, memory, view: pView.value, format: desc.format, width: desc.width, height: desc.height, depth, mipLevels, aspect, layout: VK_IMAGE_LAYOUT_UNDEFINED };
}

export async function destroyImage(gpu: Gpu, image: Image | null | undefined): Promise<void> {
	if (!image) return;
	await gpu.vk.vkDestroyImageView(gpu.device, image.view, null);
	await gpu.vk.vkDestroyImage(gpu.device, image.handle, null);
	await gpu.vk.vkFreeMemory(gpu.device, image.memory, null);
}

/** A sampled image filled from memory: `levels[i]` is mip level i (texels of `format`, rows top to bottom, slices front to back). */
export async function createTexture(gpu: Gpu, desc: Omit<ImageDesc, 'usage' | 'mipLevels'>, levels: ArrayBufferView[]): Promise<Image> {
	const { vk } = gpu;
	const image = await createImage(gpu, { ...desc, usage: VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, mipLevels: levels.length });
	const total = levels.reduce((n, l) => n + ((l.byteLength + 7) & ~7), 0);
	const staging = await createBuffer(gpu, total, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
	const regions: VkBufferImageCopy[] = [];
	let offset = 0;
	for (let level = 0; level < levels.length; level++) {
		vk.mem.write(staging.mapped, levels[level], offset);
		regions.push({
			bufferOffset: BigInt(offset), bufferRowLength: 0, bufferImageHeight: 0,
			imageSubresource: { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, mipLevel: level, baseArrayLayer: 0, layerCount: 1 },
			imageOffset: { x: 0, y: 0, z: 0 },
			imageExtent: { width: Math.max(1, image.width >> level), height: Math.max(1, image.height >> level), depth: Math.max(1, image.depth >> level) }
		});
		offset += (levels[level].byteLength + 7) & ~7;
	}
	await submitOnce(gpu, (cmd) => {
		transition(gpu, cmd, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
		vk.vkCmdCopyBufferToImage(cmd, staging.handle, image.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, regions.length, regions);
		transition(gpu, cmd, image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	});
	await destroyBuffer(gpu, staging);
	return image;
}

/** The pipeline stages and accesses that use an image in a given layout (what a barrier names on each side). */
function layoutUse(layout: VkImageLayout): [bigint, bigint] {
	switch (layout) {
		case VK_IMAGE_LAYOUT_UNDEFINED: return [VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE];
		case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
			return [VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT];
		case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
			return [VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
				VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT];
		case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:      // tested against and sampled, never written
			return [VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
				VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT];
		case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
			return [VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT];
		case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: return [VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT];
		case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: return [VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT];
		case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR: return [VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_NONE];
		default: throw new Error(`layoutUse: layout ${layout}`);
	}
}

/** vkCmdPipelineBarrier2 for one image: from `oldLayout` to `newLayout`. */
export function imageBarrier(gpu: Gpu, cmd: VkCommandBuffer, image: VkImage, aspectMask: number, oldLayout: VkImageLayout, newLayout: VkImageLayout): void {
	const [srcStageMask, srcAccessMask] = layoutUse(oldLayout), [dstStageMask, dstAccessMask] = layoutUse(newLayout);
	gpu.vk.vkCmdPipelineBarrier2(cmd, {
		pImageMemoryBarriers: [{
			srcStageMask, srcAccessMask, dstStageMask, dstAccessMask, oldLayout, newLayout,
			srcQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED, dstQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED, image,
			subresourceRange: { aspectMask, baseMipLevel: 0, levelCount: VK_REMAINING_MIP_LEVELS, baseArrayLayer: 0, layerCount: VK_REMAINING_ARRAY_LAYERS }
		}]
	});
}

/** Moves `image` to `layout` from the layout it was left in (`discard`: its contents are not needed). */
export function transition(gpu: Gpu, cmd: VkCommandBuffer, image: Image, layout: VkImageLayout, discard = false): void {
	if (image.layout === layout) return;
	imageBarrier(gpu, cmd, image.handle, image.aspect, discard ? VK_IMAGE_LAYOUT_UNDEFINED : image.layout, layout);
	image.layout = layout;
}

// -- rendering ----------------------------------------------------------------------------------------------------------

export interface Target {
	view: VkImageView;
	/** Clear to this colour; undefined: keep nothing (the pass covers every pixel); 'load': keep what is there. */
	clear?: [number, number, number, number] | 'load';
}

/** vkCmdBeginRendering on colour views (and a depth view, cleared to 0: depth is reversed, 0 is infinitely far), with viewport and scissor covering them. */
/** (`origin`: the corner of the part of the images drawn to, when it is not the whole of them: a tile of an atlas) */
export function beginRendering(gpu: Gpu, cmd: VkCommandBuffer, width: number, height: number, colors: Target[], depth?: VkImageView | null, depthMode: 'clear' | 'load' | 'readonly' = 'clear', origin: { x: number; y: number } = { x: 0, y: 0 }): void {
	const { vk } = gpu;
	vk.vkCmdBeginRendering(cmd, {
		renderArea: { offset: origin, extent: { width, height } },
		layerCount: 1,
		pColorAttachments: colors.map((c) => ({
			imageView: c.view, imageLayout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			loadOp: c.clear === 'load' ? VK_ATTACHMENT_LOAD_OP_LOAD : c.clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_DONT_CARE,
			storeOp: VK_ATTACHMENT_STORE_OP_STORE,
			clearValue: { color: { float32: Array.isArray(c.clear) ? c.clear : [0, 0, 0, 0] } }
		})),
		pDepthAttachment: depth ? {
			imageView: depth, imageLayout: depthMode === 'readonly' ? VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
			loadOp: depthMode === 'clear' ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD, storeOp: VK_ATTACHMENT_STORE_OP_STORE, clearValue: { depthStencil: { depth: 0, stencil: 0 } }
		} : null
	});
	vk.vkCmdSetViewport(cmd, 0, 1, [{ x: origin.x, y: origin.y, width, height, minDepth: 0, maxDepth: 1 }]);
	vk.vkCmdSetScissor(cmd, 0, 1, [{ offset: origin, extent: { width, height } }]);
}

// -- samplers and shaders -------------------------------------------------------------------------------------------------

export async function createSampler(gpu: Gpu, o: { nearest?: boolean; repeat?: boolean; mips?: boolean; anisotropy?: number } = {}): Promise<VkSampler> {
	const filter = o.nearest ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
	const address = o.repeat ? VK_SAMPLER_ADDRESS_MODE_REPEAT : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
	const anisotropy = Math.min(o.anisotropy ?? 1, gpu.maxAnisotropy);
	const pSampler = gpu.vk.out<VkSampler>();
	gpu.vk.check(await gpu.vk.vkCreateSampler(gpu.device, {
		magFilter: filter, minFilter: filter, mipmapMode: o.mips ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST,
		addressModeU: address, addressModeV: address, addressModeW: address, mipLodBias: 0,
		anisotropyEnable: anisotropy > 1, maxAnisotropy: anisotropy, compareEnable: false, compareOp: VK_COMPARE_OP_LESS_OR_EQUAL,
		minLod: 0, maxLod: o.mips ? 1000 : 0, unnormalizedCoordinates: false
	}, null, pSampler));
	return pSampler.value;
}

export async function createShaderModule(gpu: Gpu, spirv: Uint32Array): Promise<VkShaderModule> {
	const pModule = gpu.vk.out<VkShaderModule>();
	gpu.vk.check(await gpu.vk.vkCreateShaderModule(gpu.device, { pCode: spirv }, null, pModule));
	return pModule.value;
}

// -- descriptors ----------------------------------------------------------------------------------------------------------

export type BindingKind = 'uniform' | 'storage' | 'texture';
export interface Binding { binding: number; kind: BindingKind; stages: number }

const descriptorType = (kind: BindingKind) =>
	kind === 'uniform' ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : kind === 'storage' ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;

export async function createSetLayout(gpu: Gpu, bindings: Binding[]): Promise<VkDescriptorSetLayout> {
	const pLayout = gpu.vk.out<VkDescriptorSetLayout>();
	gpu.vk.check(await gpu.vk.vkCreateDescriptorSetLayout(gpu.device, {
		pBindings: bindings.map((b) => ({ binding: b.binding, descriptorType: descriptorType(b.kind), descriptorCount: 1, stageFlags: b.stages }))
	}, null, pLayout));
	return pLayout.value;
}

export async function createPipelineLayout(gpu: Gpu, setLayouts: VkDescriptorSetLayout[], pushConstants?: { stages: number; size: number }): Promise<VkPipelineLayout> {
	const pLayout = gpu.vk.out<VkPipelineLayout>();
	gpu.vk.check(await gpu.vk.vkCreatePipelineLayout(gpu.device, {
		pSetLayouts: setLayouts,
		pPushConstantRanges: pushConstants ? [{ stageFlags: pushConstants.stages, offset: 0, size: pushConstants.size }] : []
	}, null, pLayout));
	return pLayout.value;
}

export async function createDescriptorPool(gpu: Gpu, maxSets: number, uniforms: number, storages: number, textures: number): Promise<VkDescriptorPool> {
	const pPool = gpu.vk.out<VkDescriptorPool>();
	gpu.vk.check(await gpu.vk.vkCreateDescriptorPool(gpu.device, {
		maxSets,
		pPoolSizes: [
			{ type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, descriptorCount: uniforms },
			{ type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount: storages },
			{ type: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, descriptorCount: textures }
		]
	}, null, pPool));
	return pPool.value;
}

export async function allocateSet(gpu: Gpu, pool: VkDescriptorPool, layout: VkDescriptorSetLayout): Promise<VkDescriptorSet> {
	const pSets = gpu.vk.out<VkDescriptorSet[]>();
	gpu.vk.check(await gpu.vk.vkAllocateDescriptorSets(gpu.device, { descriptorPool: pool, pSetLayouts: [layout] }, pSets));
	return pSets.value[0];
}

export type SetWrite =
	| { binding: number; uniform: Buffer; range?: number }
	| { binding: number; storage: Buffer }
	| { binding: number; view: VkImageView; sampler: VkSampler; layout?: VkImageLayout };

/** vkUpdateDescriptorSets for one set. */
export async function writeSet(gpu: Gpu, set: VkDescriptorSet, writes: SetWrite[]): Promise<void> {
	const pDescriptorWrites: VkWriteDescriptorSet[] = writes.map((w) => {
		const common = { dstSet: set, dstBinding: w.binding, dstArrayElement: 0, descriptorCount: 1 };
		if ('uniform' in w) return { ...common, descriptorType: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, pBufferInfo: [{ buffer: w.uniform.handle, offset: 0n, range: BigInt(w.range ?? w.uniform.size) }] };
		if ('storage' in w) return { ...common, descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, pBufferInfo: [{ buffer: w.storage.handle, offset: 0n, range: VK_WHOLE_SIZE }] };
		return { ...common, descriptorType: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, pImageInfo: [{ sampler: w.sampler, imageView: w.view, imageLayout: w.layout ?? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL }] };
	});
	await gpu.vk.vkUpdateDescriptorSets(gpu.device, pDescriptorWrites.length, pDescriptorWrites, 0, null);
}

// -- pipelines ------------------------------------------------------------------------------------------------------------

export interface VertexBinding {
	stride: number;
	perInstance?: boolean;
	attributes: { location: number; format: VkFormat; offset: number }[];
}

export interface PipelineDesc {
	layout: VkPipelineLayout;
	vertex: VkShaderModule;
	fragment: VkShaderModule;
	colorFormats: VkFormat[];
	depthFormat?: VkFormat;
	depthWrite?: boolean;
	cullMode?: VkCullModeFlagBits;
	frontFace?: VkFrontFace;
	/** 'alpha': over; 'add': src.rgb * src.a added; 'premultiplied': src + dst * (1 - src.a). */
	blend?: 'alpha' | 'add' | 'premultiplied';
	vertexBindings?: VertexBinding[];
}

/** A graphics pipeline for dynamic rendering; viewport and scissor are dynamic state. */
export async function createGraphicsPipeline(gpu: Gpu, d: PipelineDesc): Promise<VkPipeline> {
	const bindings = d.vertexBindings ?? [];
	const src = d.blend === 'premultiplied' ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_SRC_ALPHA;
	const dst = d.blend === 'add' ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
	const pPipelines = gpu.vk.out<VkPipeline[]>();
	gpu.vk.check(await gpu.vk.vkCreateGraphicsPipelines(gpu.device, null, 1, [{
		pNext: {
			sType: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
			pColorAttachmentFormats: d.colorFormats, depthAttachmentFormat: d.depthFormat ?? 0
		},
		pStages: [
			{ stage: VK_SHADER_STAGE_VERTEX_BIT, module: d.vertex, pName: 'main' },
			{ stage: VK_SHADER_STAGE_FRAGMENT_BIT, module: d.fragment, pName: 'main' }
		],
		pVertexInputState: {
			pVertexBindingDescriptions: bindings.map((b, binding) => ({ binding, stride: b.stride, inputRate: b.perInstance ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX })),
			pVertexAttributeDescriptions: bindings.flatMap((b, binding) => b.attributes.map((a) => ({ ...a, binding })))
		},
		pInputAssemblyState: { topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, primitiveRestartEnable: false },
		pViewportState: { viewportCount: 1, scissorCount: 1 },
		pRasterizationState: {
			depthClampEnable: false, rasterizerDiscardEnable: false, polygonMode: VK_POLYGON_MODE_FILL,
			cullMode: d.cullMode ?? VK_CULL_MODE_NONE, frontFace: d.frontFace ?? VK_FRONT_FACE_COUNTER_CLOCKWISE, depthBiasEnable: false, lineWidth: 1
		},
		pMultisampleState: { rasterizationSamples: VK_SAMPLE_COUNT_1_BIT },
		pDepthStencilState: {
			depthTestEnable: !!d.depthFormat, depthWriteEnable: !!d.depthFormat && (d.depthWrite ?? true),
			depthCompareOp: VK_COMPARE_OP_GREATER_OR_EQUAL, depthBoundsTestEnable: false, stencilTestEnable: false, minDepthBounds: 0, maxDepthBounds: 1
		},
		pColorBlendState: {
			logicOpEnable: false,
			pAttachments: d.colorFormats.map(() => ({
				blendEnable: !!d.blend, srcColorBlendFactor: src, dstColorBlendFactor: dst, colorBlendOp: VK_BLEND_OP_ADD,
				srcAlphaBlendFactor: d.blend === 'add' ? VK_BLEND_FACTOR_ZERO : VK_BLEND_FACTOR_ONE,
				dstAlphaBlendFactor: d.blend === 'add' ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
				alphaBlendOp: VK_BLEND_OP_ADD, colorWriteMask: 0xf
			}))
		},
		pDynamicState: { pDynamicStates: [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR] },
		layout: d.layout, basePipelineIndex: -1
	}], null, pPipelines));
	return pPipelines.value[0];
}

export { VK_IMAGE_ASPECT_DEPTH_BIT };
