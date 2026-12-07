// @worldeditaxe/twilight-web/vk: a Vulkan context on a canvas, and the objects every Vulkan program makes before it gets to
// its own subject. NOT the C API: this is convenience on top of it. Each method is the Vulkan calls a C program makes
// for that object, written with the C-faithful core (createVk: C names and parameters, structures as JS objects, vk.out()
// for outputs, vk.check for results), so it reads like the C Vulkan tutorial code.
//
//   const v = await createVkContext({ canvas, depth: true, glslang: (src, stage) => compile(src, stage) });
//   const vert = await v.shader(vertexGlsl, 'vertex'), frag = await v.shader(fragmentGlsl, 'fragment');
//   const pipeline = await v.graphicsPipeline({ layout: await v.pipelineLayout([]), vertex: vert, fragment: frag });
//   for (;;) {                                         // each frame
//     const f = await v.beginFrame();                  // waits for the frame slot, acquires an image, begins recording
//     v.beginRendering(f.cmd, { clear: [0, 0, 0, 1] });
//     v.vk.vkCmdBindPipeline(f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
//     v.vk.vkCmdDraw(f.cmd, 3, 1, 0, 0);
//     await v.endFrame();                              // submits and presents: the canvas shows it
//   }
//
// The canvas is the window: the surface comes from vkCreateCanvasSurfaceTWILIGHT (VK_TWILIGHT_canvas_surface), the
// swapchain follows its currentExtent, and VK_ERROR_OUT_OF_DATE_KHR / VK_SUBOPTIMAL_KHR after a resize recreate it, as
// on any desktop WSI.
import { loadTwilight, type Loaded } from './index.js';
import type { CanvasView, CanvasViewOptions } from './canvas.js';
import type { Stage, StageContext } from './stage.js';
import {
  createVk, type Vk, type Ptr, type VkBuffer, type VkCommandBuffer, type VkDescriptorPool, type VkDescriptorSet,
  type VkDescriptorSetLayout, type VkDescriptorType, type VkDevice, type VkDeviceMemory, type VkFence, type VkFormat,
  type VkImage, type VkImageLayout, type VkImageView, type VkInstance, type VkPhysicalDevice, type VkPipeline,
  type VkPipelineLayout, type VkQueue, type VkSampler, type VkSemaphore, type VkShaderModule, type VkSurfaceKHR,
  type VkSwapchainKHR, type VkPrimitiveTopology, type VkCompareOp, type VkFilter, type VkSamplerAddressMode,
  type VkVertexInputAttributeDescription, type VkPhysicalDeviceVulkan13Features, type VkCommandPool, type VkOut, type VkOutBox,
  VK_INCOMPLETE, VK_ERROR_OUT_OF_DATE_KHR, VK_SUBOPTIMAL_KHR, VK_TWILIGHT_CANVAS_SURFACE_EXTENSION_NAME, type VkPipelineColorBlendAttachmentState, type VkBlendFactor, type VkSamplerMipmapMode, type VkBorderColor,
  VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT, VK_FORMAT_FEATURE_BLIT_SRC_BIT,
  VK_FORMAT_FEATURE_BLIT_DST_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
  VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, VK_IMAGE_LAYOUT_GENERAL,
  VK_API_VERSION_1_3, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
  VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
  VK_PRESENT_MODE_FIFO_KHR, VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR, VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_USAGE_SAMPLED_BIT,
  VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT,
  VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
  VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
  VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
  VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE,
  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
  VK_WHOLE_SIZE, VK_QUEUE_FAMILY_IGNORED, VK_REMAINING_MIP_LEVELS, VK_REMAINING_ARRAY_LAYERS,
  VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, VK_COMMAND_BUFFER_LEVEL_PRIMARY, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
  VK_FENCE_CREATE_SIGNALED_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
  VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
  VK_PIPELINE_STAGE_2_NONE, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
  VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
  VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, VK_ACCESS_2_NONE, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
  VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
  VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_COMPUTE_BIT,
  VK_VERTEX_INPUT_RATE_VERTEX, VK_VERTEX_INPUT_RATE_INSTANCE, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_POLYGON_MODE_FILL,
  VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_COMPARE_OP_LESS_OR_EQUAL, VK_BLEND_FACTOR_SRC_ALPHA,
  VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD, VK_DYNAMIC_STATE_VIEWPORT,
  VK_DYNAMIC_STATE_SCISSOR, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT,
  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
} from './vulkan.js';

export * from './vulkan.js';

const UINT64_MAX = 0xffff_ffff_ffff_ffffn;
/** Whether a format is a depth (or depth-stencil) format. */
const isDepthFormat = (format: number) => format === 124 || format === 125 || format === 126 || (format >= 127 && format <= 130);
const ALL_USE: [bigint, bigint] = [0x10000n /* VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT */, 0x8000n | 0x10000n /* MEMORY_READ | MEMORY_WRITE */];
/** The stages and accesses an image in a layout is used by (for transition()). */
const LAYOUT_USE: Partial<Record<number, [bigint, bigint]>> = {
  0: [0n, 0n],                                                     // UNDEFINED
  2: [0x400n, 0x100n | 0x80n],                                     // COLOR_ATTACHMENT_OPTIMAL: output, write | read
  1000241000: [0x100n | 0x200n, 0x400n | 0x200n],                  // DEPTH_ATTACHMENT_OPTIMAL: fragment tests
  5: [0x80n | 0x800n, 0x20n],                                      // SHADER_READ_ONLY_OPTIMAL: fragment/compute, shader read
  1000241001: [0x80n | 0x800n, 0x20n],                             // DEPTH_READ_ONLY_OPTIMAL (sampled shadow map)
  7: [0x1000n, 0x1000n],                                           // TRANSFER_DST_OPTIMAL
  6: [0x1000n, 0x800n],                                            // TRANSFER_SRC_OPTIMAL
  1: [0x800n | 0x80n, 0x20n | 0x40n],                              // GENERAL (storage images): shader read | write
};

export type ShaderStage = 'vertex' | 'fragment' | 'compute';
/** GLSL to SPIR-V (e.g. @webgpu/glslang's compileGLSL): what VkContext.shader uses for source text. */
export type GlslCompiler = (source: string, stage: ShaderStage) => Uint32Array | Promise<Uint32Array>;
type Rgba = readonly [number, number, number, number];

export interface VkContextOptions {
  /** Where the swapchain is shown (the canvas surface's canvas). (A CanvasView is deprecated.) */
  canvas: HTMLCanvasElement | OffscreenCanvas | CanvasView;
  /** A loaded module (default: loadTwilight()). */
  loaded?: Loaded;
  /** @deprecated 0.4: size the canvas yourself (canvas.width / height). */
  canvasOptions?: CanvasViewOptions;
  /** A D32 depth image the size of the swapchain, cleared to 1 by beginRendering. */
  depth?: boolean;
  /** beginRendering's default clear color. */
  clear?: Rgba;
  /** Frames in flight (default 2). */
  frames?: number;
  /** GLSL to SPIR-V for shader(source, stage): a function, or the glslang flavor (loadGlslang() of
   *  @worldeditaxe/twilight-web/glslang). Without it, a compiler set by useGlslang() is used. */
  glslang?: GlslCompiler | { compileGLSL: GlslCompiler };
  appName?: string;
  instanceExtensions?: string[];
  deviceExtensions?: string[];
  /** Wait for the GPU without JSPI (deferred waits; default: when the runtime has no JSPI). See vulkanSupport. */
  deferWaits?: boolean;
  /** Vulkan 1.3 features to enable (dynamicRendering and synchronization2 always are). */
  features13?: Omit<VkPhysicalDeviceVulkan13Features, 'sType' | 'pNext'>;
}

/** A buffer with its own memory; host-visible ones stay mapped. */
export interface Buffer {
  buffer: VkBuffer;
  memory: VkDeviceMemory;
  size: number;
  /** Address of the mapping (host-visible buffers), else 0. */
  mapped: Ptr;
  /** Copies `data` into the mapping at `offset` (host-visible buffers). */
  write(data: ArrayBufferView | ArrayBuffer, offset?: number): void;
}

/** A 2D image with its memory and a view. */
export interface Image {
  image: VkImage;
  memory: VkDeviceMemory;
  view: VkImageView;
  format: VkFormat;
  width: number;
  height: number;
  /** VK_IMAGE_ASPECT_* of the view. */
  aspect: number;
  /** Mip levels (the view covers them all). */
  mips: number;
  /** The layout the commands recorded so far leave it in (transition() keeps it). */
  layout: VkImageLayout;
}

/** A color attachment for renderTo(): an image (transitioned for you), or a view (a swapchain image's: the caller has
 *  transitioned it). Cleared when `clear` is given; otherwise its contents are kept (`load`, the default) or discarded
 *  (`load: false`: VK_ATTACHMENT_LOAD_OP_DONT_CARE, and the transition does not keep them either). */
export interface ColorTarget { image?: Image; view?: VkImageView; clear?: Rgba | null; load?: boolean }
/** The depth attachment for renderTo(): cleared to `clear` when given (its contents discarded), else loaded. */
export interface DepthTarget { image: Image; clear?: number | null; store?: boolean }

/** How a pipeline blends: none, alpha (src alpha / one minus), add (src alpha / one), additive (one / one),
 *  premultiplied (one / one minus src alpha), or the attachment state itself. */
export type Blend = 'none' | 'alpha' | 'add' | 'additive' | 'premultiplied' | VkPipelineColorBlendAttachmentState;
const BLEND_FACTORS: Record<string, [VkBlendFactor, VkBlendFactor, VkBlendFactor]> = {   // src color, dst color, dst alpha
  alpha: [VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA],
  add: [VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA],
  additive: [VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE],
  premultiplied: [VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA],
};
/** The color blend attachment state of a Blend. */
export function blendState(blend: Blend): VkPipelineColorBlendAttachmentState {
  if (typeof blend === 'object') return blend;
  const [src, dst, dstAlpha] = BLEND_FACTORS[blend] ?? BLEND_FACTORS.alpha;
  return {
    blendEnable: blend !== 'none', srcColorBlendFactor: src, dstColorBlendFactor: dst, colorBlendOp: VK_BLEND_OP_ADD,
    srcAlphaBlendFactor: VK_BLEND_FACTOR_ONE, dstAlphaBlendFactor: dstAlpha, alphaBlendOp: VK_BLEND_OP_ADD, colorWriteMask: 0xf,
  };
}

/** What beginFrame gives: the command buffer to record into and the frame's facts. */
export interface Frame {
  cmd: VkCommandBuffer;
  /** The frame slot (0 .. frames-1): index per-frame resources (uniform buffers, descriptor sets) with it. */
  index: number;
  /** The swapchain image acquired. */
  image: number;
  width: number;
  height: number;
}

export interface Binding {
  type: VkDescriptorType;
  /** VK_SHADER_STAGE_*_BIT flags. */
  stages: number;
  count?: number;
}

export type DescriptorWrite = { set: VkDescriptorSet; binding: number; type: VkDescriptorType; arrayElement?: number } & (
  | { buffer: Buffer | VkBuffer; offset?: number; range?: number }
  | { image: Image | VkImageView; sampler?: VkSampler | null; layout?: VkImageLayout }
);

export interface GraphicsPipelineOptions {
  layout: VkPipelineLayout;
  vertex: VkShaderModule;
  fragment: VkShaderModule;
  vertexBindings?: { binding: number; stride: number; instance?: boolean }[];
  vertexAttributes?: VkVertexInputAttributeDescription[];
  topology?: VkPrimitiveTopology;
  /** VK_CULL_MODE_* (default none). */
  cullMode?: number;
  frontFace?: 0 | 1;
  depthTest?: boolean;
  depthWrite?: boolean;
  depthCompare?: VkCompareOp;
  /** Constant and slope depth bias (shadow maps). */
  depthBias?: [number, number];
  blend?: Blend;
  /** Default: the swapchain's format, and the depth format when the context has depth. */
  colorFormats?: VkFormat[];
  depthFormat?: VkFormat | 0;
}

type Destroy = () => Promise<unknown>;

export class VkContext {
  readonly vk: Vk;
  readonly loaded: Loaded;
  /** The canvas the surface presents in. */
  readonly canvas: HTMLCanvasElement | OffscreenCanvas;
  readonly options: VkContextOptions & { frames: number; clear: Rgba };
  instance: VkInstance | null = null;
  physicalDevice: VkPhysicalDevice | null = null;
  device: VkDevice | null = null;
  queue: VkQueue | null = null;
  readonly queueFamily = 0;
  surface: VkSurfaceKHR | null = null;
  deviceName = '';
  swapchain: VkSwapchainKHR | null = null;
  format: VkFormat = VK_FORMAT_B8G8R8A8_UNORM;
  extent = { width: 0, height: 0 };
  images: VkImage[] = [];
  imageViews: VkImageView[] = [];
  depth: Image | null = null;
  /** The frame slot being recorded, and the swapchain image it renders to. */
  frame = 0;
  imageIndex = 0;
  commandPool: VkCommandPool | null = null;
  #commandBuffers: VkCommandBuffer[] = [];
  #inFlight: VkFence[] = [];
  #imageAvailable: VkSemaphore[] = [];
  #renderFinished: VkSemaphore[] = [];
  #memoryTypes: number[] = [];
  #setLayouts = new Map<VkDescriptorSetLayout, Binding[]>();
  #destroy: Destroy[] = [];
  /** Images and buffers that can also be destroyed before the context. */
  #owned = new Map<object, Destroy>();
  #rendering = false;
  /** The swapchain must be recreated (VK_SUBOPTIMAL_KHR from the last present). */
  #stale = false;

  private constructor(loaded: Loaded, canvas: HTMLCanvasElement | OffscreenCanvas, options: VkContextOptions) {
    this.loaded = loaded;
    this.vk = createVk(loaded, { deferWaits: options.deferWaits ?? !loaded.jspi });
    this.canvas = canvas;
    this.options = { ...options, frames: options.frames ?? 2, clear: options.clear ?? [0, 0, 0, 1] };
  }

  static async create(options: VkContextOptions): Promise<VkContext> {
    const loaded = options.loaded ?? (await loadTwilight());
    const canvas = 'presenter' in options.canvas ? options.canvas.canvas : options.canvas;
    const v = new VkContext(loaded, canvas, options);
    try {
      await v.#init();
    } catch (e) {
      await v.destroy().catch(() => {});
      throw e;
    }
    return v;
  }

  /** Throws a VkError for an error VkResult. */
  #check = (result: number) => this.vk.check(result);

  // -- setup -----------------------------------------------------------------------------------------------------------

  async #init() {
    const { vk, options } = this;
    const check = this.#check;
    // The instance, with the canvas surface extension: the canvas is where a swapchain is shown.
    const instance = vk.out<VkInstance>();
    check(await vk.vkCreateInstance({
      pApplicationInfo: { pApplicationName: options.appName ?? 'twilight-web', apiVersion: VK_API_VERSION_1_3 },
      ppEnabledExtensionNames: ['VK_KHR_surface', VK_TWILIGHT_CANVAS_SURFACE_EXTENSION_NAME, ...(options.instanceExtensions ?? [])],
    }, null, instance));
    this.instance = instance.value;

    // The physical device: the first one (Twilight has one, over the page's WebGPU device).
    const [physical] = await enumerate(vk, vk.vkEnumeratePhysicalDevices, this.instance);
    if (!physical) throw new Error('Twilight reports no Vulkan device');
    this.physicalDevice = physical;
    const properties = vk.out<VkOut<'VkPhysicalDeviceProperties'>>();
    await vk.vkGetPhysicalDeviceProperties(physical, properties);
    this.deviceName = properties.value.deviceName;
    const memoryProperties = vk.out<VkOut<'VkPhysicalDeviceMemoryProperties'>>();
    await vk.vkGetPhysicalDeviceMemoryProperties(physical, memoryProperties);
    const { memoryTypes, memoryTypeCount } = memoryProperties.value;
    this.#memoryTypes = memoryTypes.slice(0, memoryTypeCount).map((t) => t.propertyFlags);

    const surface = vk.out<VkSurfaceKHR>();
    check(await vk.vkCreateCanvasSurfaceTWILIGHT(this.instance, { canvas: this.canvas }, null, surface));
    this.surface = surface.value;

    // The logical device: one queue of family 0, Vulkan 1.3's dynamic rendering and synchronization2, the swapchain.
    const device = vk.out<VkDevice>();
    check(await vk.vkCreateDevice(physical, {
      pNext: { sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, ...options.features13, dynamicRendering: 1, synchronization2: 1 },
      pQueueCreateInfos: [{ queueFamilyIndex: this.queueFamily, pQueuePriorities: [1] }],
      ppEnabledExtensionNames: ['VK_KHR_swapchain', ...(options.deviceExtensions ?? [])],
    }, null, device));
    this.device = device.value;
    const queue = vk.out<VkQueue>();
    await vk.vkGetDeviceQueue(this.device, this.queueFamily, 0, queue);
    this.queue = queue.value;

    // The surface's first format (the canvas's own: drawn straight into it), if it is an 8-bit UNORM one.
    const formats = await enumerate(vk, vk.vkGetPhysicalDeviceSurfaceFormatsKHR, physical, this.surface);
    this.format = formats.map((f) => f.format).find((f) => f === VK_FORMAT_B8G8R8A8_UNORM || f === VK_FORMAT_R8G8B8A8_UNORM) ?? VK_FORMAT_B8G8R8A8_UNORM;
    await this.#createSwapchain();

    // Frames in flight: a command buffer, an "in flight" fence and an "image available" semaphore each.
    const pool = vk.out<VkCommandPool>();
    check(await vk.vkCreateCommandPool(this.device, { flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, queueFamilyIndex: this.queueFamily }, null, pool));
    this.commandPool = pool.value;
    const commandBuffers = vk.out<VkCommandBuffer[]>();
    check(await vk.vkAllocateCommandBuffers(this.device, {
      commandPool: this.commandPool, level: VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount: options.frames,
    }, commandBuffers));
    this.#commandBuffers = commandBuffers.value;
    for (let i = 0; i < options.frames; i++) {
      const fence = vk.out<VkFence>(), semaphore = vk.out<VkSemaphore>();
      check(await vk.vkCreateFence(this.device, { flags: VK_FENCE_CREATE_SIGNALED_BIT }, null, fence));
      check(await vk.vkCreateSemaphore(this.device, {}, null, semaphore));
      this.#inFlight.push(fence.value);
      this.#imageAvailable.push(semaphore.value);
    }
  }

  /** A swapchain at the surface's current extent (the canvas's size). */
  async #createSwapchain() {
    const { vk } = this;
    const check = this.#check;
    const device = this.device!;
    const capabilities = vk.out<VkOut<'VkSurfaceCapabilitiesKHR'>>();
    check(await vk.vkGetPhysicalDeviceSurfaceCapabilitiesKHR(this.physicalDevice!, this.surface, capabilities));
    const { width, height } = capabilities.value.currentExtent;
    this.extent = { width, height };
    const swapchain = vk.out<VkSwapchainKHR>();
    check(await vk.vkCreateSwapchainKHR(device, {
      surface: this.surface, minImageCount: 3, imageFormat: this.format, imageColorSpace: VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
      imageExtent: { width, height }, imageArrayLayers: 1,
      imageUsage: VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, imageSharingMode: VK_SHARING_MODE_EXCLUSIVE,
      preTransform: VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR, compositeAlpha: VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
      presentMode: VK_PRESENT_MODE_FIFO_KHR, clipped: true,
    }, null, swapchain));
    this.swapchain = swapchain.value;
    this.images = await enumerate(vk, vk.vkGetSwapchainImagesKHR, device, this.swapchain);
    for (const image of this.images) {
      this.imageViews.push(await this.#imageView(image, this.format, VK_IMAGE_ASPECT_COLOR_BIT));
      const semaphore = vk.out<VkSemaphore>();
      check(await vk.vkCreateSemaphore(device, {}, null, semaphore));
      this.#renderFinished.push(semaphore.value);
    }
    if (this.options.depth) this.depth = await this.#image(width, height, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
  }

  async #destroySwapchain() {
    const { vk } = this;
    const device = this.device!;
    for (const view of this.imageViews) await vk.vkDestroyImageView(device, view, null);
    for (const s of this.#renderFinished) await vk.vkDestroySemaphore(device, s, null);
    if (this.depth) await this.#destroyImage(this.depth);
    if (this.swapchain) await vk.vkDestroySwapchainKHR(device, this.swapchain, null);
    this.imageViews = [];
    this.#renderFinished = [];
    this.images = [];
    this.depth = null;
    this.swapchain = null;
  }

  /** A new swapchain (and depth image) at the canvas's size: beginFrame calls it on VK_ERROR_OUT_OF_DATE_KHR or after a
   *  VK_SUBOPTIMAL_KHR present. */
  async recreateSwapchain() {
    await this.vk.vkDeviceWaitIdle(this.device!);
    await this.#destroySwapchain();
    await this.#createSwapchain();
    this.#stale = false;
  }
  /** @deprecated 0.4: set the canvas's size; the swapchain follows (recreateSwapchain). */
  async resize(_width?: number, _height?: number) {
    await this.recreateSwapchain();
  }

  // -- memory and images ---------------------------------------------------------------------------------------------

  /** The index of a memory type allowed by `typeBits` that has all of `properties`. */
  memoryType(typeBits: number, properties: number): number {
    const i = this.#memoryTypes.findIndex((f, i) => typeBits & (1 << i) && (f & properties) === properties);
    if (i < 0) throw new Error(`no Vulkan memory type with properties 0x${properties.toString(16)}`);
    return i;
  }

  /** vkAllocateMemory for `requirements` with `properties`. */
  async #allocate(requirements: VkOut<'VkMemoryRequirements'>, properties: number): Promise<VkDeviceMemory> {
    const memory = this.vk.out<VkDeviceMemory>();
    this.#check(await this.vk.vkAllocateMemory(this.device!, {
      allocationSize: requirements.size, memoryTypeIndex: this.memoryType(requirements.memoryTypeBits, properties),
    }, null, memory));
    return memory.value;
  }

  async #imageView(image: VkImage, format: VkFormat, aspectMask: number, levelCount = 1): Promise<VkImageView> {
    const view = this.vk.out<VkImageView>();
    this.#check(await this.vk.vkCreateImageView(this.device!, {
      image, viewType: VK_IMAGE_VIEW_TYPE_2D, format, subresourceRange: { aspectMask, levelCount, layerCount: 1 },
    }, null, view));
    return view.value;
  }

  /** A 2D device-local image with its memory and a view (not destroyed with the context: see image()). */
  async #image(width: number, height: number, format: VkFormat, usage: number, aspect: number, mips = 1): Promise<Image> {
    const { vk } = this;
    const device = this.device!;
    const image = vk.out<VkImage>();
    this.#check(await vk.vkCreateImage(device, {
      imageType: VK_IMAGE_TYPE_2D, format, extent: { width, height, depth: 1 }, mipLevels: mips, arrayLayers: 1,
      samples: VK_SAMPLE_COUNT_1_BIT, tiling: VK_IMAGE_TILING_OPTIMAL, usage, sharingMode: VK_SHARING_MODE_EXCLUSIVE,
      initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
    }, null, image));
    const requirements = vk.out<VkOut<'VkMemoryRequirements'>>();
    await vk.vkGetImageMemoryRequirements(device, image.value, requirements);
    const memory = await this.#allocate(requirements.value, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    this.#check(await vk.vkBindImageMemory(device, image.value, memory, 0n));
    const view = await this.#imageView(image.value, format, aspect, mips);
    return { image: image.value, memory, view, format, width, height, aspect, mips, layout: VK_IMAGE_LAYOUT_UNDEFINED };
  }

  async #destroyImage(img: Image) {
    await this.vk.vkDestroyImageView(this.device!, img.view, null);
    await this.vk.vkDestroyImage(this.device!, img.image, null);
    await this.vk.vkFreeMemory(this.device!, img.memory, null);
  }

  /** A 2D image (render target, storage image ...) destroyed with the context, or earlier with destroyImage(). The
   *  aspect defaults to depth for depth formats, color otherwise. */
  async image(width: number, height: number, format: VkFormat, usage: number, aspect = isDepthFormat(format) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT as number, mips = 1): Promise<Image> {
    const img = await this.#image(width, height, format, usage, aspect, mips);
    this.#owned.set(img, () => this.#destroyImage(img));
    return img;
  }

  /** Destroys a buffer of this context now (see destroyImage). */
  destroyBuffer(buffer: Buffer) {
    return this.destroyImage(buffer);
  }

  /** Destroys an image or buffer of this context now (after the device is idle: call it between frames). */
  async destroyImage(img: Image | Buffer) {
    const destroy = this.#owned.get(img);
    if (!destroy) return;
    this.#owned.delete(img);
    await this.vk.vkDeviceWaitIdle(this.device!);
    await destroy();
  }

  /** A buffer and its memory. */
  async #buffer(size: number, usage: number, properties: number) {
    const { vk } = this;
    const device = this.device!;
    const buffer = vk.out<VkBuffer>();
    this.#check(await vk.vkCreateBuffer(device, { size, usage, sharingMode: VK_SHARING_MODE_EXCLUSIVE }, null, buffer));
    const requirements = vk.out<VkOut<'VkMemoryRequirements'>>();
    await vk.vkGetBufferMemoryRequirements(device, buffer.value, requirements);
    const memory = await this.#allocate(requirements.value, properties);
    this.#check(await vk.vkBindBufferMemory(device, buffer.value, memory, 0n));
    let mapped: Ptr = 0;
    if (properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
      const data = vk.out<Ptr>();
      this.#check(await vk.vkMapMemory(device, memory, 0n, VK_WHOLE_SIZE, 0, data));
      mapped = data.value;
    }
    return { buffer: buffer.value, memory, mapped };
  }

  /** A buffer with its own memory. `host`: host-visible and coherent, mapped for its whole life. `data`: the initial
   *  contents (a device-local buffer is filled through a staging buffer). */
  async buffer(size: number, usage: number, { host = false, data }: { host?: boolean; data?: ArrayBufferView | ArrayBuffer } = {}): Promise<Buffer> {
    const { vk } = this;
    const device = this.device!;
    if (data && !host) usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const { buffer, memory, mapped } = await this.#buffer(size, usage,
      host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    const result: Buffer = {
      buffer, memory, size, mapped,
      write(bytes, offset = 0) {
        if (!mapped) throw new Error('write() needs a host-visible buffer');
        vk.mem.write(mapped, bytes, offset);
      },
    };
    this.#owned.set(result, async () => { await vk.vkDestroyBuffer(device, buffer, null); await vk.vkFreeMemory(device, memory, null); });
    if (data && host) result.write(data);
    else if (data) {
      const staging = await this.#staging(data);
      await this.oneTime((cmd) => vk.vkCmdCopyBuffer(cmd, staging.buffer, buffer, 1, [{ size: data.byteLength }]));
      await staging.free();
    }
    return result;
  }

  /** A temporary host-visible buffer holding `data`. */
  async #staging(data: ArrayBufferView | ArrayBuffer) {
    const { vk } = this;
    const device = this.device!;
    const { buffer, memory, mapped } = await this.#buffer(data.byteLength, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    vk.mem.write(mapped, data);
    return { buffer, free: async () => { await vk.vkDestroyBuffer(device, buffer, null); await vk.vkFreeMemory(device, memory, null); } };
  }

  /**
   * A sampled texture uploaded through a staging buffer. `data`: width * height texels of `format` (top row first), or its
   * mip chain (level 0 first, each level tightly packed). `generateMips`: build the other levels on the GPU from level 0
   * with vkCmdBlitImage (when the format can be filtered linearly; otherwise the texture keeps one level).
   */
  async texture(width: number, height: number, data: ArrayBufferView | ArrayBuffer | (ArrayBufferView | ArrayBuffer)[],
    format: VkFormat = VK_FORMAT_R8G8B8A8_UNORM, { generateMips = false } = {}): Promise<Image> {
    const { vk } = this;
    const levels = Array.isArray(data) ? data : [data];
    let mips = levels.length;
    if (generateMips && levels.length === 1 && await this.#canBlitLinear(format)) mips = Math.floor(Math.log2(Math.max(width, height))) + 1;
    const generate = mips > levels.length;
    const usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | (generate ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0);
    const img = await this.image(width, height, format, usage, VK_IMAGE_ASPECT_COLOR_BIT, mips);
    // One staging buffer for every level (offsets 4-aligned, as vkCmdCopyBufferToImage wants for these formats).
    const offsets: number[] = [];
    let total = 0;
    for (const l of levels) { offsets.push(total); total += (l.byteLength + 3) & ~3; }
    const staging = await this.#buffer(Math.max(4, total), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    levels.forEach((l, i) => vk.mem.write(staging.mapped, l, offsets[i]));
    const size = (level: number) => ({ width: Math.max(1, width >> level), height: Math.max(1, height >> level) });
    await this.oneTime((cmd) => {
      this.transition(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, true);
      vk.vkCmdCopyBufferToImage(cmd, staging.buffer, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, null, levels.map((_, level) => ({
        bufferOffset: offsets[level],
        imageSubresource: { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, mipLevel: level, baseArrayLayer: 0, layerCount: 1 },
        imageExtent: { ...size(level), depth: 1 },
      })));
      if (generate) this.#blitMips(cmd, img);
      else this.transition(cmd, img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    });
    await vk.vkDestroyBuffer(this.device!, staging.buffer, null);
    await vk.vkFreeMemory(this.device!, staging.memory, null);
    return img;
  }

  /** Whether images of `format` (optimal tiling) can be blitted with linear filtering. */
  async #canBlitLinear(format: VkFormat): Promise<boolean> {
    const properties = this.vk.out<VkOut<'VkFormatProperties'>>();
    await this.vk.vkGetPhysicalDeviceFormatProperties(this.physicalDevice!, format, properties);
    const need = VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
    return (properties.value.optimalTilingFeatures & need) === need;
  }

  /** Records the mip chain of `img` from its level 0 (in TRANSFER_DST): each level blitted from the one before, which is
   *  then moved to SHADER_READ_ONLY; the image ends there. */
  #blitMips(cmd: VkCommandBuffer, img: Image) {
    const level = (i: number, oldLayout: VkImageLayout, newLayout: VkImageLayout, src: [bigint, bigint], dst: [bigint, bigint]) =>
      this.vk.vkCmdPipelineBarrier2(cmd, {
        pImageMemoryBarriers: [{
          srcStageMask: src[0], srcAccessMask: src[1], dstStageMask: dst[0], dstAccessMask: dst[1], oldLayout, newLayout,
          srcQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED, dstQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED, image: img.image,
          subresourceRange: { aspectMask: img.aspect, baseMipLevel: i, levelCount: 1, layerCount: 1 },
        }],
      });
    const transfer = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    const sampled: [bigint, bigint] = [VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT];
    for (let i = 1; i < img.mips; i++) {
      // level i-1 (just written) becomes the blit's source, level i its destination
      level(i - 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, [transfer, VK_ACCESS_2_TRANSFER_WRITE_BIT], [transfer, VK_ACCESS_2_TRANSFER_READ_BIT]);
      level(i, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, [VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE], [transfer, VK_ACCESS_2_TRANSFER_WRITE_BIT]);
      const from = { x: Math.max(1, img.width >> (i - 1)), y: Math.max(1, img.height >> (i - 1)), z: 1 };
      const to = { x: Math.max(1, img.width >> i), y: Math.max(1, img.height >> i), z: 1 };
      this.vk.vkCmdBlitImage(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, [{
        srcSubresource: { aspectMask: img.aspect, mipLevel: i - 1, baseArrayLayer: 0, layerCount: 1 }, srcOffsets: [{ x: 0, y: 0, z: 0 }, from],
        dstSubresource: { aspectMask: img.aspect, mipLevel: i, baseArrayLayer: 0, layerCount: 1 }, dstOffsets: [{ x: 0, y: 0, z: 0 }, to],
      }], VK_FILTER_LINEAR);
      level(i - 1, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, [transfer, VK_ACCESS_2_TRANSFER_READ_BIT], sampled);
    }
    level(img.mips - 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, [transfer, VK_ACCESS_2_TRANSFER_WRITE_BIT], sampled);
    img.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  }

  /** A sampler: `compare` makes a shadow-map sampler (VK_COMPARE_OP_*), `anisotropy` > 1 enables anisotropic filtering;
   *  `mipmapMode` (default linear), `maxLod` (default 1000: every level; 0 samples level 0 only), `borderColor`. */
  async sampler({ filter = VK_FILTER_LINEAR as VkFilter, address = VK_SAMPLER_ADDRESS_MODE_REPEAT as VkSamplerAddressMode,
    compare = null as VkCompareOp | null, anisotropy = 1, maxLod = 1000, mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR as VkSamplerMipmapMode,
    borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK as VkBorderColor } = {}): Promise<VkSampler> {
    const sampler = this.vk.out<VkSampler>();
    this.#check(await this.vk.vkCreateSampler(this.device!, {
      magFilter: filter, minFilter: filter, mipmapMode,
      addressModeU: address, addressModeV: address, addressModeW: address, minLod: 0, maxLod, borderColor,
      anisotropyEnable: anisotropy > 1, maxAnisotropy: anisotropy, compareEnable: compare !== null, compareOp: compare ?? 0,
    }, null, sampler));
    this.#destroy.push(() => this.vk.vkDestroySampler(this.device!, sampler.value, null));
    return sampler.value;
  }

  /** A shader module from SPIR-V words, or from GLSL source (with the `glslang` option, or a compiler set by useGlslang). */
  async shader(code: Uint32Array | string, stage?: ShaderStage): Promise<VkShaderModule> {
    let words: Uint32Array;
    if (typeof code === 'string') {
      const glslang = this.options.glslang ?? registered;
      if (!glslang || !stage) throw new Error('shader(source, stage) needs a GLSL compiler: the `glslang` option or useGlslang() (@worldeditaxe/twilight-web/glslang); or pass SPIR-V words');
      words = await (typeof glslang === 'function' ? glslang(code, stage) : glslang.compileGLSL(code, stage));
    } else words = code;
    const module = this.vk.out<VkShaderModule>();
    this.#check(await this.vk.vkCreateShaderModule(this.device!, { pCode: words }, null, module));
    this.#destroy.push(() => this.vk.vkDestroyShaderModule(this.device!, module.value, null));
    return module.value;
  }

  // -- descriptors and pipelines ---------------------------------------------------------------------------------------

  /** A descriptor set layout: `bindings[i]` is binding i. */
  async setLayout(bindings: Binding[]): Promise<VkDescriptorSetLayout> {
    const layout = this.vk.out<VkDescriptorSetLayout>();
    this.#check(await this.vk.vkCreateDescriptorSetLayout(this.device!, {
      pBindings: bindings.map((b, i) => ({ binding: i, descriptorType: b.type, descriptorCount: b.count ?? 1, stageFlags: b.stages })),
    }, null, layout));
    this.#destroy.push(() => this.vk.vkDestroyDescriptorSetLayout(this.device!, layout.value, null));
    this.#setLayouts.set(layout.value, bindings);
    return layout.value;
  }

  async pipelineLayout(setLayouts: VkDescriptorSetLayout[], pushConstants?: { stages: number; size: number }): Promise<VkPipelineLayout> {
    const layout = this.vk.out<VkPipelineLayout>();
    this.#check(await this.vk.vkCreatePipelineLayout(this.device!, {
      pSetLayouts: setLayouts,
      pPushConstantRanges: pushConstants ? [{ stageFlags: pushConstants.stages, offset: 0, size: pushConstants.size }] : [],
    }, null, layout));
    this.#destroy.push(() => this.vk.vkDestroyPipelineLayout(this.device!, layout.value, null));
    return layout.value;
  }

  /** A descriptor pool sized for `count` sets of `layout` (made by setLayout), and the sets. */
  async descriptorSets(layout: VkDescriptorSetLayout, count: number): Promise<VkDescriptorSet[]> {
    const bindings = this.#setLayouts.get(layout);
    if (!bindings) throw new Error('descriptorSets() takes a layout made by setLayout()');
    const pool = this.vk.out<VkDescriptorPool>();
    this.#check(await this.vk.vkCreateDescriptorPool(this.device!, {
      maxSets: count, pPoolSizes: bindings.map((b) => ({ type: b.type, descriptorCount: (b.count ?? 1) * count })),
    }, null, pool));
    this.#destroy.push(() => this.vk.vkDestroyDescriptorPool(this.device!, pool.value, null));
    const sets = this.vk.out<VkDescriptorSet[]>();
    this.#check(await this.vk.vkAllocateDescriptorSets(this.device!, { descriptorPool: pool.value, pSetLayouts: new Array(count).fill(layout) }, sets));
    return sets.value;
  }

  /** vkUpdateDescriptorSets: buffers (the whole buffer unless `range`), images with an optional sampler. */
  async writeSets(writes: DescriptorWrite[]) {
    await this.vk.vkUpdateDescriptorSets(this.device!, null, writes.map((w) => {
      const common = { dstSet: w.set, dstBinding: w.binding, dstArrayElement: w.arrayElement ?? 0, descriptorType: w.type };
      if ('buffer' in w) {
        const buffer = typeof w.buffer === 'bigint' ? w.buffer : w.buffer.buffer;
        const range = w.range ?? (typeof w.buffer === 'bigint' ? VK_WHOLE_SIZE : w.buffer.size);
        return { ...common, pBufferInfo: [{ buffer, offset: w.offset ?? 0, range }] };
      }
      const imageView = typeof w.image === 'bigint' ? w.image : w.image.view;
      const general = w.type === VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
      return { ...common, pImageInfo: [{ sampler: w.sampler ?? null, imageView, imageLayout: w.layout ?? (general ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) }] };
    }), null, null);
  }

  /** A graphics pipeline for dynamic rendering on the swapchain (and its depth image); viewport and scissor are dynamic. */
  async graphicsPipeline(o: GraphicsPipelineOptions): Promise<VkPipeline> {
    const blend = o.blend ?? 'none';
    const depthFormat = o.depthFormat ?? (this.options.depth ? VK_FORMAT_D32_SFLOAT : 0);
    const depthTest = !!depthFormat && (o.depthTest ?? false);
    const pipelines = this.vk.out<VkPipeline[]>();
    this.#check(await this.vk.vkCreateGraphicsPipelines(this.device!, null, 1, [{
      pNext: { sType: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, pColorAttachmentFormats: o.colorFormats ?? [this.format], depthAttachmentFormat: depthFormat },
      pStages: [
        { stage: VK_SHADER_STAGE_VERTEX_BIT, module: o.vertex, pName: 'main' },
        { stage: VK_SHADER_STAGE_FRAGMENT_BIT, module: o.fragment, pName: 'main' },
      ],
      pVertexInputState: {
        pVertexBindingDescriptions: (o.vertexBindings ?? []).map((b) => ({
          binding: b.binding, stride: b.stride, inputRate: b.instance ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX,
        })),
        pVertexAttributeDescriptions: o.vertexAttributes ?? [],
      },
      pInputAssemblyState: { topology: o.topology ?? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST },
      pViewportState: { viewportCount: 1, scissorCount: 1 },
      pRasterizationState: {
        polygonMode: VK_POLYGON_MODE_FILL, cullMode: o.cullMode ?? VK_CULL_MODE_NONE, frontFace: o.frontFace ?? VK_FRONT_FACE_COUNTER_CLOCKWISE, lineWidth: 1,
        depthBiasEnable: !!o.depthBias, depthBiasConstantFactor: o.depthBias?.[0] ?? 0, depthBiasSlopeFactor: o.depthBias?.[1] ?? 0,
      },
      pMultisampleState: { rasterizationSamples: VK_SAMPLE_COUNT_1_BIT },
      pDepthStencilState: {
        depthTestEnable: depthTest, depthWriteEnable: depthTest && (o.depthWrite ?? true),
        depthCompareOp: o.depthCompare ?? VK_COMPARE_OP_LESS_OR_EQUAL, maxDepthBounds: 1,
      },
      pColorBlendState: {
        pAttachments: (o.colorFormats ?? [this.format]).map(() => blendState(blend)),
      },
      pDynamicState: { pDynamicStates: [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR] },
      layout: o.layout,
      basePipelineIndex: -1,
    }], null, pipelines));
    const [pipeline] = pipelines.value;
    this.#destroy.push(() => this.vk.vkDestroyPipeline(this.device!, pipeline, null));
    return pipeline;
  }

  /** A compute pipeline. */
  async computePipeline(layout: VkPipelineLayout, module: VkShaderModule): Promise<VkPipeline> {
    const pipelines = this.vk.out<VkPipeline[]>();
    this.#check(await this.vk.vkCreateComputePipelines(this.device!, null, 1, [{
      stage: { stage: VK_SHADER_STAGE_COMPUTE_BIT, module, pName: 'main' }, layout, basePipelineIndex: -1,
    }], null, pipelines));
    const [pipeline] = pipelines.value;
    this.#destroy.push(() => this.vk.vkDestroyPipeline(this.device!, pipeline, null));
    return pipeline;
  }

  // -- commands --------------------------------------------------------------------------------------------------------

  /** An image layout transition in synchronization2 terms: `src` / `dst` are [stage mask, access mask]. */
  imageBarrier(cmd: VkCommandBuffer, image: VkImage, oldLayout: VkImageLayout, newLayout: VkImageLayout,
    src: [bigint, bigint], dst: [bigint, bigint], aspectMask: number = VK_IMAGE_ASPECT_COLOR_BIT) {
    this.vk.vkCmdPipelineBarrier2(cmd, {
      pImageMemoryBarriers: [{
        srcStageMask: src[0], srcAccessMask: src[1], dstStageMask: dst[0], dstAccessMask: dst[1], oldLayout, newLayout,
        srcQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED, dstQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED, image,
        subresourceRange: { aspectMask, levelCount: VK_REMAINING_MIP_LEVELS, layerCount: VK_REMAINING_ARRAY_LAYERS },
      }],
    });
  }

  /** Moves `img` to `layout`, from the layout it was left in (stages and accesses follow from the two layouts).
   *  `discard`: its contents are not needed (the old layout is given as UNDEFINED). */
  transition(cmd: VkCommandBuffer, img: Image, layout: VkImageLayout, discard = false) {
    if (img.layout === layout) return;
    const from = discard ? VK_IMAGE_LAYOUT_UNDEFINED : img.layout;
    this.imageBarrier(cmd, img.image, from, layout, from === VK_IMAGE_LAYOUT_UNDEFINED ? [ALL_USE[0], 0n] : LAYOUT_USE[from] ?? ALL_USE, LAYOUT_USE[layout] ?? ALL_USE, img.aspect);
    img.layout = layout;
  }

  /** Dynamic rendering into offscreen images (transitioned to attachment layouts) or views; viewport and scissor cover
   *  `area` (default: the first image's size, else the swapchain's). */
  renderTo(cmd: VkCommandBuffer, colors: ColorTarget[], depth?: DepthTarget, area?: { width: number; height: number }) {
    const { vk } = this;
    const first = colors.find((c) => c.image)?.image ?? depth?.image;
    const { width, height } = area ?? first ?? this.extent;
    for (const c of colors) if (c.image) this.transition(cmd, c.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, !c.clear && c.load === false);
    if (depth) this.transition(cmd, depth.image, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, depth.clear != null);
    vk.vkCmdBeginRendering(cmd, {
      renderArea: { offset: { x: 0, y: 0 }, extent: { width, height } },
      layerCount: 1,
      pColorAttachments: colors.map((c) => ({
        imageView: c.view ?? c.image!.view, imageLayout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        loadOp: c.clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : c.load === false ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_LOAD,
        storeOp: VK_ATTACHMENT_STORE_OP_STORE,
        clearValue: c.clear ? { color: { float32: c.clear } } : undefined,
      })),
      pDepthAttachment: depth ? {
        imageView: depth.image.view, imageLayout: VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        loadOp: depth.clear == null ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR,
        storeOp: depth.store === false ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE,
        clearValue: { depthStencil: { depth: depth.clear ?? 1, stencil: 0 } },
      } : null,
    });
    vk.vkCmdSetViewport(cmd, 0, 1, [{ x: 0, y: 0, width, height, minDepth: 0, maxDepth: 1 }]);
    vk.vkCmdSetScissor(cmd, 0, 1, [{ offset: { x: 0, y: 0 }, extent: { width, height } }]);
  }

  /** Records a push constant update of float `values` at `offset`. */
  pushConstants(cmd: VkCommandBuffer, layout: VkPipelineLayout, stages: number, values: ArrayLike<number>, offset = 0) {
    const data = values instanceof Float32Array ? values : new Float32Array(values);
    this.vk.vkCmdPushConstants(cmd, layout, stages, offset, data.byteLength, data);
  }

  /** Records `record` into a fresh command buffer, submits it and waits for the queue. */
  async oneTime(record: (cmd: VkCommandBuffer) => void) {
    const { vk } = this;
    const check = this.#check;
    const device = this.device!;
    const commandBuffers = vk.out<VkCommandBuffer[]>();
    check(await vk.vkAllocateCommandBuffers(device, { commandPool: this.commandPool, level: VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount: 1 }, commandBuffers));
    const [cmd] = commandBuffers.value;
    check(await vk.vkBeginCommandBuffer(cmd, { flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT }));
    record(cmd);
    check(await vk.vkEndCommandBuffer(cmd));
    check(await vk.vkQueueSubmit(this.queue!, 1, [{ pCommandBuffers: [cmd] }], null));
    check(await vk.vkQueueWaitIdle(this.queue!));
    await vk.vkFreeCommandBuffers(device, this.commandPool, 1, [cmd]);
  }

  /** Waits for this frame slot's fence, acquires the next image (recreating the swapchain when it is out of date: the
   *  canvas was resized) and begins the slot's command buffer. */
  async beginFrame(): Promise<Frame> {
    const { vk } = this;
    const check = this.#check;
    const device = this.device!;
    if (this.#stale) await this.recreateSwapchain();
    const fence = this.#inFlight[this.frame];
    check(await vk.vkWaitForFences(device, 1, [fence], true, UINT64_MAX));
    const imageIndex = vk.out<number>();
    for (;;) {
      const r = await vk.vkAcquireNextImageKHR(device, this.swapchain, UINT64_MAX, this.#imageAvailable[this.frame], null, imageIndex);
      if (r === VK_ERROR_OUT_OF_DATE_KHR) { await this.recreateSwapchain(); continue; }
      check(r);
      if (r === VK_SUBOPTIMAL_KHR) this.#stale = true;
      break;
    }
    // (Reset only now: a fence reset before an acquire that fails would never be signaled.)
    check(await vk.vkResetFences(device, 1, [fence]));
    this.imageIndex = imageIndex.value;
    const cmd = this.#commandBuffers[this.frame];
    check(await vk.vkResetCommandBuffer(cmd, 0));
    check(await vk.vkBeginCommandBuffer(cmd, { flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT }));
    return { cmd, index: this.frame, image: this.imageIndex, ...this.extent };
  }

  /** Dynamic rendering on the acquired image (and the depth image, cleared to 1); viewport and scissor cover it.
   *  `clear: null` keeps what the image holds. */
  beginRendering(cmd: VkCommandBuffer, { clear = this.options.clear as Rgba | null } = {}) {
    const { vk } = this;
    const { width, height } = this.extent;
    this.imageBarrier(cmd, this.images[this.imageIndex], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      [VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_NONE], [VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT]);
    const tests = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    if (this.depth) {
      this.imageBarrier(cmd, this.depth.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        [tests, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT], [tests, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT], VK_IMAGE_ASPECT_DEPTH_BIT);
    }
    vk.vkCmdBeginRendering(cmd, {
      renderArea: { offset: { x: 0, y: 0 }, extent: { width, height } },
      layerCount: 1,
      pColorAttachments: [{
        imageView: this.imageViews[this.imageIndex], imageLayout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        loadOp: clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD, storeOp: VK_ATTACHMENT_STORE_OP_STORE,
        clearValue: clear ? { color: { float32: clear } } : undefined,
      }],
      pDepthAttachment: this.depth ? {
        imageView: this.depth.view, imageLayout: VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        loadOp: VK_ATTACHMENT_LOAD_OP_CLEAR, storeOp: VK_ATTACHMENT_STORE_OP_DONT_CARE, clearValue: { depthStencil: { depth: 1, stencil: 0 } },
      } : null,
    });
    vk.vkCmdSetViewport(cmd, 0, 1, [{ x: 0, y: 0, width, height, minDepth: 0, maxDepth: 1 }]);
    vk.vkCmdSetScissor(cmd, 0, 1, [{ offset: { x: 0, y: 0 }, extent: { width, height } }]);
    this.#rendering = true;
  }

  /** Ends rendering, submits the frame and presents it: the canvas shows it. */
  async endFrame() {
    const { vk } = this;
    const check = this.#check;
    const cmd = this.#commandBuffers[this.frame];
    if (this.#rendering) vk.vkCmdEndRendering(cmd);
    this.#rendering = false;
    this.imageBarrier(cmd, this.images[this.imageIndex], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
      [VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT], [VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, VK_ACCESS_2_NONE]);
    check(await vk.vkEndCommandBuffer(cmd));
    const renderFinished = this.#renderFinished[this.imageIndex];
    check(await vk.vkQueueSubmit(this.queue!, 1, [{
      pWaitSemaphores: [this.#imageAvailable[this.frame]], pWaitDstStageMask: [VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT],
      pCommandBuffers: [cmd], pSignalSemaphores: [renderFinished],
    }], this.#inFlight[this.frame]));
    const presented = await vk.vkQueuePresentKHR(this.queue!, { pWaitSemaphores: [renderFinished], pSwapchains: [this.swapchain!], pImageIndices: [this.imageIndex] });
    if (presented === VK_SUBOPTIMAL_KHR || presented === VK_ERROR_OUT_OF_DATE_KHR) this.#stale = true;
    else check(presented);
    this.frame = (this.frame + 1) % this.options.frames;
  }

  /** Waits for the device and destroys everything the context made, in reverse order. */
  async destroy() {
    const { vk } = this;
    if (this.device) {
      await vk.vkDeviceWaitIdle(this.device);
      await this.#destroySwapchain();
      for (const d of [...this.#owned.values()].reverse()) await d();
      this.#owned.clear();
      for (const d of this.#destroy.splice(0).reverse()) await d();
      for (const f of this.#inFlight) await vk.vkDestroyFence(this.device, f, null);
      for (const s of this.#imageAvailable) await vk.vkDestroySemaphore(this.device, s, null);
      if (this.commandPool) await vk.vkDestroyCommandPool(this.device, this.commandPool, null);
      await vk.vkDestroyDevice(this.device, null);
      this.device = null;
    }
    if (this.instance) {
      if (this.surface) await vk.vkDestroySurfaceKHR(this.instance, this.surface, null);
      await vk.vkDestroyInstance(this.instance, null);
      this.instance = null;
    }
  }
}

/** What vkStage gives a scene each frame. */
export interface VkFrame extends Frame { time: number; dt: number }

export interface VkScene {
  /** Before recording (this slot's previous frame is done): write uniforms. */
  update?(f: VkFrame): void | Promise<void>;
  /** Commands outside the swapchain pass (compute, offscreen passes with renderTo) before it. */
  prepare?(cmd: VkCommandBuffer, f: VkFrame): void;
  /** Commands inside dynamic rendering on the swapchain image. */
  render(cmd: VkCommandBuffer, f: VkFrame): void;
  resize?(width: number, height: number): void | Promise<void>;
  destroy?(): void | Promise<void>;
}

/**
 * A stage (for run() of ./stage, with requiresVulkan) from a Vulkan scene: creates the VkContext on the stage's canvas,
 * runs `setup` once, and each frame does beginFrame / update / prepare / beginRendering / render / endFrame.
 */
export function vkStage(options: Omit<VkContextOptions, 'canvas' | 'loaded'>, setup: (v: VkContext, ctx: StageContext) => VkScene | Promise<VkScene>): (ctx: StageContext) => Promise<Stage> {
  return async (ctx) => {
    const v = await createVkContext({ ...options, canvas: ctx.canvas, loaded: ctx.loaded });
    let scene: VkScene;
    try {
      scene = await setup(v, ctx);
    } catch (e) {
      await v.destroy().catch(() => {});
      throw e;
    }
    return {
      info: () => `Vulkan 1.4 · ${v.vk.mode === 'deferred' ? 'deferred waits (no JSPI) · ' : ''}${v.deviceName}`,
      async frame(time, dt) {
        const frame = await v.beginFrame();
        const f: VkFrame = { ...frame, time, dt };
        await scene.update?.(f);
        scene.prepare?.(f.cmd, f);
        v.beginRendering(f.cmd);
        scene.render(f.cmd, f);
        await v.endFrame();
      },
      async resize(width, height) { await scene.resize?.(width, height); },
      async destroy() {
        try { await scene.destroy?.(); } finally { await v.destroy(); }
      },
    };
  };
}

/** A Vulkan 1.3 context presenting on a canvas (see VkContext). */
export function createVkContext(options: VkContextOptions): Promise<VkContext> {
  return VkContext.create(options);
}

/** A command with a count + array output pair as its last two parameters. */
type Enumerator<A extends unknown[], T> = (...args: [...A, VkOutBox<number>, VkOutBox<T[]> | null]) => Promise<unknown>;

/**
 * The two-call enumeration of C in one call (helper sugar, not C): `fn(...args, &count, NULL)`, then
 * `fn(...args, &count, items)`, repeated while it returns VK_INCOMPLETE. Returns the items.
 *   const devices = await enumerate(vk, vk.vkEnumeratePhysicalDevices, instance);
 */
export async function enumerate<A extends unknown[], T>(vk: Vk, fn: Enumerator<A, T>, ...args: A): Promise<T[]> {
  for (;;) {
    const count = vk.out<number>(0);
    vk.check(Number(await fn(...args, count, null)));
    const items = vk.out<T[]>();
    const result = Number(await fn(...args, count, items));
    if (result === VK_INCOMPLETE) continue;
    vk.check(result);
    return items.value;
  }
}

let registered: GlslCompiler | { compileGLSL: GlslCompiler } | null = null;
/** Sets the GLSL compiler VkContext.shader uses for source text when the context has no `glslang` option:
 *  `useGlslang(await loadGlslang())` with @worldeditaxe/twilight-web/glslang. */
export function useGlslang(compiler: GlslCompiler | { compileGLSL: GlslCompiler } | null): void {
  registered = compiler;
}
