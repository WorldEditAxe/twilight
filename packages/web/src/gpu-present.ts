// Shipped as @worldeditaxe/twilight-web/gpu-present.
// Presents Twilight's default framebuffer on a WebGPU canvas without leaving the GPU.
//
// The readback presenter (glReadPixels -> JS -> putImageData) costs time proportional to the pixels: a GPU -> CPU copy,
// two more copies into JS memory, a row flip and an alpha pass in JS, an upload, and the next frame waits for all of it.
// On a HiDPI screen in fullscreen that is 6-8 million pixels (24-31 MB) per frame, which is why even a triangle slows down
// there. This presenter draws the framebuffer's texture into the canvas with one render pass instead: nothing is read
// back, nothing waits, and the cost does not depend on what the program draws.
//
// Twilight's default framebuffer is an ordinary WebGPU texture ("default framebuffer color", or "... resolve" for a
// multisampled one) created through `device.createTexture` with TEXTURE_BINDING usage. `trackDefaultFramebuffers` wraps
// `device.createTexture` before the context is created and remembers those textures; `GpuPresenter` draws the newest one
// that has the canvas's size. The textures hold GL's rows bottom-up and straight (not premultiplied) alpha; the canvas is
// opaque, as the readback presenter showed it (alpha ignored, color as stored), and the pass flips the rows.
//
// Limits: a canvas has one context type for its life, so a canvas given to a GpuPresenter is never a 2D canvas (use
// `Runner.snapshot()` for pixels); and the default framebuffer's labels are the contract with gl-core (framebuffers/default.rs).

/** A default framebuffer texture the GL context created, with the view and bind group the presenter made for it. */
export interface Entry {
  texture: GPUTexture;
  dead: boolean;
  /** Who created it (`setOwner` at the time: the canvas view of a context made with `createGL({ canvas })`), or null. */
  owner: unknown;
  view: GPUTextureView | null;
  bindGroup: GPUBindGroup | null;
}

/** A view of a swapchain image, as the encoder meets it. */
export interface SwapchainView { image: GPUTexture; format: GPUTextureFormat }
/** Rendering to a swapchain image directly in the canvas (GpuPresenter). */
export interface SwapchainRedirect {
  /** The view to render to instead, or null to render to the image. */
  attachment(view: SwapchainView, loadOp: GPULoadOp | undefined): GPUTextureView | null;
  /** The image is read, sampled or written other than by a render pass: its texture must hold the picture. */
  otherUse(what: string): void;
}

/** The default framebuffer textures `trackDefaultFramebuffers` remembers. */
export interface DefaultFramebuffers {
  /** Between `captureImages()` and the returned stop function, the 'vk image' textures created (a swapchain's, in order). */
  captureImages(): () => GPUTexture[];
  /** Who answers for render passes on swapchain images, and is told of any other use of them. */
  setRedirect(redirect: SwapchainRedirect | null): void;
  /** Forgets the bind groups made for the textures (the presenter's pipeline changed). */
  forgetBindGroups(): void;
  /** Forgets every texture (a context was destroyed: none of them is the default framebuffer any more). */
  reset(): void;
  /** The newest live default framebuffer texture of this size (the resolve texture of a multisampled one). */
  find(width: number, height: number): Entry | null;
  /** The newest live default framebuffer texture of `owner` (any size), else the newest of any owner. */
  newest(owner?: unknown): Entry | null;
  /** Tags the default framebuffer textures created from now on (a context being created or resized) with `owner`. */
  setOwner(owner: unknown): void;
}

const SHADER = /* wgsl */ `
@group(0) @binding(0) var framebuffer: texture_2d<f32>;
struct Out { @builtin(position) position: vec4<f32>, @location(0) uv: vec2<f32> }

@vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return Out(vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0), vec2<f32>(p.x, 1.0 - p.y));
}

// One framebuffer texel per canvas pixel when the sizes agree (nearest texel otherwise, while a resize catches up);
// GL's row 0 is the bottom of the picture. textureLoad: any color format, filterable or not.
@fragment fn fs(in: Out) -> @location(0) vec4<f32> {
  let size = vec2<i32>(textureDimensions(framebuffer));
  let x = clamp(i32(floor(in.uv.x * f32(size.x))), 0, size.x - 1);
  let y = clamp(i32(floor(in.uv.y * f32(size.y))), 0, size.y - 1);
  let texel = textureLoad(framebuffer, vec2<i32>(x, size.y - 1 - y), 0);
  return vec4<f32>(texel.rgb, 1.0);
}
`;

// A Vulkan swapchain image: top row first, stretched to the canvas if the sizes differ for a frame.
const VULKAN_SHADER = /* wgsl */ `
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var linear: sampler;
struct Out { @builtin(position) position: vec4<f32>, @location(0) uv: vec2<f32> }

@vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return Out(vec4<f32>(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0), p);
}

@fragment fn fs(in: Out) -> @location(0) vec4<f32> {
  return vec4<f32>(textureSampleLevel(image, linear, in.uv, 0.0).rgb, 1.0);
}
`;

const MAX_TRACKED = 32;

const trackers = new WeakMap<GPUDevice, DefaultFramebuffers>();

/**
 * Remembers the default framebuffer textures of the contexts created on `device` from now on. Once per device: a
 * second call returns the same tracker (loadTwilight of @worldeditaxe/twilight-web starts it for its device).
 */
export function trackDefaultFramebuffers(device: GPUDevice): DefaultFramebuffers {
  const known = trackers.get(device);
  if (known) return known;
  const entries: Entry[] = [];
  let owner: unknown = null;
  const create = device.createTexture.bind(device);
  let captured: GPUTexture[] | null = null;
  let redirect: SwapchainRedirect | null = null;
  const swapchainImages = new WeakSet<GPUTexture>();
  const swapchainViews = new WeakMap<object, SwapchainView>();
  // Twilight's commands are decoded in JavaScript, so a render pass on a swapchain image can go to the canvas's own texture
  // here: the picture is drawn where it is shown, and there is nothing to copy.
  const createEncoder = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = (desc?: GPUCommandEncoderDescriptor) => {
    const encoder = createEncoder(desc);
    const begin = encoder.beginRenderPass.bind(encoder);
    encoder.beginRenderPass = (pass: GPURenderPassDescriptor) => {
      if (redirect) {
        for (const a of pass.colorAttachments as Iterable<GPURenderPassColorAttachment | null>) {
          if (!a) continue;
          const resolve = a.resolveTarget && swapchainViews.get(a.resolveTarget as object);
          const view = swapchainViews.get(a.view as object);
          if (resolve) {
            const target = redirect.attachment(resolve, 'clear');
            if (target) a.resolveTarget = target;
          } else if (view) {
            const target = redirect.attachment(view, a.loadOp);
            if (target) a.view = target;
          }
        }
      }
      return begin(pass);
    };
    const copies = ['copyTextureToTexture', 'copyTextureToBuffer', 'copyBufferToTexture'] as const;
    for (const name of copies) {
      const copy = (encoder[name] as (...args: any[]) => void).bind(encoder);
      (encoder as any)[name] = (a: any, b: any, c: any) => {
        if (redirect && (swapchainImages.has(a?.texture) || swapchainImages.has(b?.texture))) redirect.otherUse(`the image is used by ${name}`);
        copy(a, b, c);
      };
    }
    return encoder;
  };
  const createBindGroup = device.createBindGroup.bind(device);
  device.createBindGroup = (desc: GPUBindGroupDescriptor) => {
    if (redirect) for (const e of desc.entries) if (swapchainViews.has(e.resource as object)) redirect.otherUse('the image is sampled');
    return createBindGroup(desc);
  };
  device.createTexture = (desc: GPUTextureDescriptor) => {
    if (captured && desc?.label === 'vk image') {
      // A swapchain image: the presenter samples it, as the bytes it holds.
      const linear = String(desc.format).replace(/-srgb$/, '') as GPUTextureFormat;
      const viewFormats = [...new Set([...(desc.viewFormats ?? []), linear])];
      const texture = create({ ...desc, usage: Number(desc.usage) | GPUTextureUsage.TEXTURE_BINDING, viewFormats });
      captured.push(texture);
      swapchainImages.add(texture);
      const createView = texture.createView.bind(texture);
      texture.createView = (d?: GPUTextureViewDescriptor) => {
        const view = createView(d);
        swapchainViews.set(view, { image: texture, format: (d?.format ?? texture.format) as GPUTextureFormat });
        return view;
      };
      return texture;
    }
    const texture = create(desc);
    if (typeof desc?.label === 'string' && (desc.label === 'default framebuffer color' || desc.label === 'default framebuffer resolve')) {
      const entry: Entry = { texture, dead: false, owner, view: null, bindGroup: null };
      const destroy = texture.destroy.bind(texture);
      texture.destroy = () => { entry.dead = true; destroy(); };
      entries.push(entry);
      while (entries.length > MAX_TRACKED) entries.shift();
    }
    return texture;
  };
  const tracker: DefaultFramebuffers = {
    setRedirect(r) { redirect = r; },
    setOwner(o) { owner = o; },
    newest(o) {
      let any: Entry | null = null;
      for (let i = entries.length - 1; i >= 0; i--) {
        const e = entries[i];
        if (e.dead) { entries.splice(i, 1); continue; }
        if (e.texture.dimension !== '2d') continue;
        if (o === undefined || e.owner === o) return e;
        any ??= e;
      }
      return any;
    },
    forgetBindGroups() { for (const e of entries) e.bindGroup = null; },
    captureImages() {
      const mine: GPUTexture[] = [];
      captured = mine;
      return () => { captured = null; return mine; };
    },
    /** Forgets every texture (a context was destroyed: none of them is the default framebuffer any more). */
    reset() { entries.length = 0; },
    /** The newest live default framebuffer texture of this size (the resolve texture of a multisampled one). */
    find(width, height) {
      for (let i = entries.length - 1; i >= 0; i--) {
        const e = entries[i];
        if (e.dead) { entries.splice(i, 1); continue; }
        const t = e.texture;
        if (t.width === width && t.height === height && t.dimension === '2d') return e;
      }
      return null;
    },
  };
  trackers.set(device, tracker);
  return tracker;
}

export class GpuPresenter {
  device: GPUDevice;
  canvas: HTMLCanvasElement;
  context: GPUCanvasContext;
  framebuffers: DefaultFramebuffers;
  format: GPUTextureFormat;
  pipeline: GPURenderPipeline;
  presented: number;
  /** What a Vulkan program presented last: while there is one, it is the picture, not GL's default framebuffer. */
  vulkanImage: GPUTexture | null = null;
  /** Frames a Vulkan program drew directly in the canvas, and those that had to be copied there. */
  directFrames = 0;
  copiedFrames = 0;
  /** Why the last frame was not drawn directly. */
  directBlocked = '';
  #frameTexture: GPUTexture | null = null;
  #direct = true;
  #drawing = false;
  #directImage: GPUTexture | null = null;
  #captures: ((canvas: HTMLCanvasElement) => void)[] = [];
  #vulkanPipeline: GPURenderPipeline | null = null;
  #vulkanSampler: GPUSampler | null = null;
  #began = false;

  /**
   * @param device
   * @param canvas  must not have a context yet
   * @param framebuffers from trackDefaultFramebuffers(device)
   * @returns null when the canvas cannot give a WebGPU context
   */
  static create(device: GPUDevice, canvas: HTMLCanvasElement, framebuffers: DefaultFramebuffers): GpuPresenter | null {
    const context = canvas.getContext('webgpu');
    if (!context) return null;
    return new GpuPresenter(device, canvas, context, framebuffers);
  }

  constructor(device: GPUDevice, canvas: HTMLCanvasElement, context: GPUCanvasContext, framebuffers: DefaultFramebuffers) {
    this.device = device;
    this.canvas = canvas;
    this.context = context;
    this.framebuffers = framebuffers;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device, format: this.format, alphaMode: 'opaque' });
    const module = device.createShaderModule({ label: 'Twilight present', code: SHADER });
    this.pipeline = device.createRenderPipeline({
      label: 'Twilight present',
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list' },
    });
    this.presented = 0;
  }

  /** The bind group that samples `entry`'s texture (a linear view of an sRGB texture: the bytes as stored). */
  #bindGroup(entry: Entry): GPUBindGroup {
    if (entry.bindGroup) return entry.bindGroup;
    const t = entry.texture;
    const format = (t.format.endsWith('-srgb') ? t.format.slice(0, -5) : t.format) as GPUTextureFormat;
    entry.view = t.createView({ format, dimension: '2d', baseArrayLayer: 0, arrayLayerCount: 1 });
    entry.bindGroup = this.device.createBindGroup({ layout: this.pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: entry.view }] });
    return entry.bindGroup;
  }

  /**
   * Draws the default framebuffer of size `width` x `height` into the canvas. The GL work must have been submitted
   * (glFlush): the draw goes to the same queue behind it. Returns false when there is no texture of that size (the
   * canvas and the framebuffer are resized one after the other).
   */
  present(width: number, height: number): boolean {
    if (this.vulkanImage) {
      // (Drawn in the canvas, the image holds nothing: `captureVulkan` is how to read that picture.)
      if (!this.directFrames) this.#drawVulkan(this.vulkanImage);
      return true;
    }
    const entry = this.framebuffers.find(width, height);
    if (!entry) return false;
    this.presentEntry(entry);
    return true;
  }

  /** Draws `entry`'s texture into the canvas, scaled to it (nearest texel) when the sizes differ. */
  presentEntry(entry: Entry): void {
    const target = this.context.getCurrentTexture();
    const encoder = this.device.createCommandEncoder({ label: 'Twilight present' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: target.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.#bindGroup(entry));
    pass.draw(3);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    this.presented++;
  }

  /** Gives the canvas back (unconfigures its context) and stops redirecting swapchain rendering into it. */
  destroy(): void {
    if (this.#began) this.framebuffers.setRedirect(null);
    this.vulkanImage = null;
    this.context.unconfigure();
  }

  /** Configures the canvas for `format`, and the presenter's pipelines with it. */
  #useFormat(format: GPUTextureFormat) {
    this.format = format;
    this.context.configure({ device: this.device, format, alphaMode: 'opaque' });
    const module = this.device.createShaderModule({ label: 'Twilight present', code: SHADER });
    this.pipeline = this.device.createRenderPipeline({
      label: 'Twilight present',
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
    });
    this.#vulkanPipeline = null;
    this.framebuffers.forgetBindGroups();  // (made for the old pipeline's layout)
  }

  /** A Vulkan program starts: nothing it presented yet, and its swapchain images may go straight to the canvas. */
  beginVulkan() {
    this.#began = true;
    this.#frameTexture = null;
    const preferred = navigator.gpu.getPreferredCanvasFormat();
    if (this.format !== preferred) this.#useFormat(preferred);
    this.vulkanImage = null;
    this.#directImage = null;
    this.#direct = new URLSearchParams(location.search).get('vulkan-present') !== 'copy';
    this.directFrames = this.copiedFrames = 0;
    this.framebuffers.setRedirect({
      attachment: (view, loadOp) => this.#attachment(view, loadOp),
      otherUse: (what) => {
        if (this.#drawing) return;  // the presenter's own copy to the canvas
        this.#direct = false;
        this.directBlocked = what;
      },
    });
  }

  /** The canvas's texture for a render pass on a swapchain image, when that is the same as drawing to the image. */
  #attachment(view: SwapchainView, loadOp: GPULoadOp | undefined): GPUTextureView | null {
    if (!this.#direct || this.#captures.length) return null;
    const { image, format } = view;
    if (image.width !== this.canvas.width || image.height !== this.canvas.height) {
      this.directBlocked = `the image is ${image.width}x${image.height}, the canvas ${this.canvas.width}x${this.canvas.height}`;
      return null;
    }
    // The canvas takes the image's format where a canvas can have it (not the -srgb ones).
    if (format !== this.format) {
      if (format !== 'bgra8unorm' && format !== 'rgba8unorm' && format !== 'rgba16float') {
        this.directBlocked = `the image is ${format}, the canvas ${this.format}`;
        return null;
      }
      this.#useFormat(format);
    }
    // A first pass that keeps what the image held needs the image: the canvas's texture starts cleared each frame.
    if (loadOp === 'load' && this.#directImage !== image) { this.#direct = false; this.directBlocked = 'its first pass loads'; return null; }
    // The canvas shows its texture when the task ends. A frame that waits between its passes (the mesh shader path does) would
    // show a part of its picture and start the rest on a new, empty texture: that program needs the image.
    const current = this.context.getCurrentTexture();
    if (this.#frameTexture && this.#frameTexture !== current) {
      this.#direct = false;
      this.directBlocked = 'its frame waits between passes';
      return null;
    }
    this.#frameTexture = current;
    this.#directImage = image;
    return current.createView();
  }

  /** vkQueuePresentKHR of a Vulkan program. Its rendering went to the canvas, or is copied there now, on the same queue. */
  presentVulkan(image: GPUTexture) {
    this.vulkanImage = image;
    this.#frameTexture = null;
    if (this.#directImage === image) {
      this.#directImage = null;
      this.directFrames++;
      this.presented++;
      return;
    }
    this.#directImage = null;
    this.copiedFrames++;
    this.#drawVulkan(image);
    if (this.#captures.length) {
      const copy = document.createElement('canvas');
      copy.width = this.canvas.width;
      copy.height = this.canvas.height;
      copy.getContext('2d')!.drawImage(this.canvas, 0, 0);
      for (const resolve of this.#captures.splice(0)) resolve(copy);
    }
  }

  /** The picture of a running Vulkan program, for reading: its next frame goes through the image, and that one is copied. */
  captureVulkan(): Promise<HTMLCanvasElement> {
    return new Promise((resolve) => { this.#captures.push(resolve); });
  }

  #drawVulkan(image: GPUTexture) {
    if (!this.#vulkanPipeline) {
      const module = this.device.createShaderModule({ label: 'Twilight Vulkan present', code: VULKAN_SHADER });
      this.#vulkanPipeline = this.device.createRenderPipeline({
        label: 'Twilight Vulkan present',
        layout: 'auto',
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format: this.format }] },
        primitive: { topology: 'triangle-list' },
      });
      this.#vulkanSampler = this.device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    }
    const format = image.format.replace(/-srgb$/, '') as GPUTextureFormat;
    const view = image.createView({ format, dimension: '2d', baseArrayLayer: 0, arrayLayerCount: 1, baseMipLevel: 0, mipLevelCount: 1 });
    this.#drawing = true;
    const bindGroup = this.device.createBindGroup({
      layout: this.#vulkanPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: view }, { binding: 1, resource: this.#vulkanSampler! }],
    });
    this.#drawing = false;
    const encoder = this.device.createCommandEncoder({ label: 'Twilight Vulkan present' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: this.context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
    });
    pass.setPipeline(this.#vulkanPipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(3);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    this.presented++;
  }
}
