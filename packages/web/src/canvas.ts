// Canvas presentation for GL and Vulkan alike: what a context renders is drawn into a WebGPU canvas on the GPU (no
// readback), and the canvas's drawing-buffer size is managed in one place.
//
//   const tw = await loadTwilight();                  // starts tracking Twilight's textures on its device
//   const view = attachCanvas(tw, canvas, { fit: true, maxPixels: 2e6 });
//   const gl = await createGL({ canvas: view }, tw);   // the default framebuffer follows the view's size
//   ... draw ...; gl.present();                        // glFlush + view.present()
//
// Vulkan: a swapchain created with the typed layer (createVk / @worldeditaxe/twilight-web/vk) while a view is attached
// is shown in that view: vkQueuePresentKHR draws the presented image (or rendering went straight to the canvas).
//
// How: loadTwilight wraps the device's createTexture before any context exists (trackDefaultFramebuffers), so the
// default framebuffer textures and swapchain images are known; GpuPresenter draws them into the canvas.
import { GpuPresenter, trackDefaultFramebuffers, type DefaultFramebuffers } from './gpu-present.js';
import type { Loaded } from './index.js';

export interface CanvasViewOptions {
  /** Device pixels per CSS pixel for fit(): true (default) uses devicePixelRatio (at most `maxDpr`), false 1, or a number. */
  dpr?: boolean | number;
  /** Highest devicePixelRatio fit() uses (default 2). */
  maxDpr?: number;
  /** Most device pixels fit() gives the drawing buffer (default: no limit); a larger size is scaled down to fit. */
  maxPixels?: number;
  /** Smallest side fit() gives the drawing buffer (default 16). */
  minSize?: number;
  /** fit() once now, from the canvas's CSS size (default false: keep canvas.width / canvas.height). */
  fit?: boolean;
  /** fit() whenever the canvas's CSS size changes (a ResizeObserver; implies `fit`). */
  observe?: boolean;
  /** Show Vulkan swapchains in this view (default true: the newest view of a module that says so does). */
  vulkan?: boolean;
}

/** A canvas showing what Twilight renders. */
export interface CanvasView {
  readonly canvas: HTMLCanvasElement;
  readonly loaded: Loaded;
  readonly device: GPUDevice;
  readonly presenter: GpuPresenter;
  readonly framebuffers: DefaultFramebuffers;
  /** The drawing-buffer size (canvas.width x canvas.height) in device pixels. */
  readonly width: number;
  readonly height: number;
  /**
   * Draws the newest default framebuffer of the view's GL context (any context when none is bound to it), or what a
   * Vulkan swapchain presented last, into the canvas. Submit the GL work first (glFlush; gl.present() does both).
   * Returns false when there is nothing to show yet.
   */
  present(): boolean;
  /** Sets the drawing-buffer size in device pixels; GL contexts made for the view resize with it, onResize listeners run. */
  resize(width: number, height: number): void;
  /** Sizes the drawing buffer from a CSS size (default: the canvas's) x the device pixel ratio, within `maxPixels`.
   *  Returns whether the size changed. */
  fit(cssWidth?: number, cssHeight?: number): boolean;
  /** Called after each size change; returns a function that removes the listener. */
  onResize(listener: (width: number, height: number) => void): () => void;
  /** Stops presenting: unconfigures the canvas's WebGPU context, stops observing. */
  destroy(): void;
}

const vulkanViews = new WeakMap<object, CanvasView>();
const ownedViews = new WeakSet<CanvasView>();

/** Marks `view` as showing the context whose textures are tagged with it (createGL({ canvas })), not the newest of any. */
export function ownView(view: CanvasView): void {
  ownedViews.add(view);
}

/** The view that shows the Vulkan swapchains of `loaded` (the newest attached one), if any. */
export function vulkanViewOf(loaded: Loaded): CanvasView | null {
  return vulkanViews.get(loaded) ?? null;
}

/** The default framebuffer tracker of a loaded module (started by loadTwilight; started here for a module loaded otherwise). */
export function framebuffersOf(loaded: Loaded): DefaultFramebuffers {
  const l = loaded as Loaded & { framebuffers?: DefaultFramebuffers };
  l.framebuffers ??= trackDefaultFramebuffers(loaded.device as GPUDevice);
  return l.framebuffers;
}

/**
 * Presents what Twilight renders in `canvas` (which must not have a 2D or WebGL context). Call it any time after
 * loadTwilight: GL contexts and swapchains created before it are found too.
 */
export function attachCanvas(loaded: Loaded, canvas: HTMLCanvasElement, options: CanvasViewOptions = {}): CanvasView {
  const device = loaded.device as GPUDevice;
  const framebuffers = framebuffersOf(loaded);
  const presenter = GpuPresenter.create(device, canvas, framebuffers);
  if (!presenter) throw new Error('Twilight: this canvas cannot give a WebGPU context (it already has a 2d or webgl one?)');
  const listeners = new Set<(w: number, h: number) => void>();
  let observer: ResizeObserver | null = null;
  let css: [number, number] | null = null;
  let destroyed = false;

  const view: CanvasView = {
    canvas, loaded, device, presenter, framebuffers,
    get width() { return canvas.width; },
    get height() { return canvas.height; },
    present() {
      if (destroyed) return false;
      if (presenter.vulkanImage) return presenter.present(canvas.width, canvas.height);
      const entry = framebuffers.newest(ownedViews.has(view) ? view : undefined);
      if (!entry) return false;
      presenter.presentEntry(entry);
      return true;
    },
    resize(width, height) {
      width = Math.max(1, Math.round(width));
      height = Math.max(1, Math.round(height));
      if (width === canvas.width && height === canvas.height) return;
      canvas.width = width;
      canvas.height = height;
      for (const l of [...listeners]) l(width, height);
    },
    fit(cssWidth, cssHeight) {
      const w0 = canvas.width, h0 = canvas.height;
      const [w, h] = fitSize(cssWidth ?? css?.[0] ?? canvas.clientWidth, cssHeight ?? css?.[1] ?? canvas.clientHeight, options);
      view.resize(w, h);
      return canvas.width !== w0 || canvas.height !== h0;
    },
    onResize(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      observer?.disconnect();
      listeners.clear();
      if (vulkanViews.get(loaded) === view) vulkanViews.delete(loaded);
      presenter.destroy();
    },
  };
  if (options.vulkan !== false) vulkanViews.set(loaded, view);
  if (options.fit || options.observe) view.fit();
  if (options.observe && typeof ResizeObserver !== 'undefined') {
    observer = new ResizeObserver(([e]) => {
      css = [e.contentRect.width, e.contentRect.height];
      view.fit();
    });
    observer.observe(canvas);
  }
  return view;
}

/** The drawing-buffer size for a CSS size: times the pixel ratio, scaled into the pixel budget, at least `minSize`. */
export function fitSize(cssWidth: number, cssHeight: number, options: CanvasViewOptions = {}): [number, number] {
  const dpr = options.dpr === false ? 1 : typeof options.dpr === 'number' ? options.dpr
    : Math.min(globalThis.devicePixelRatio || 1, options.maxDpr ?? 2);
  const min = options.minSize ?? 16;
  let w = Math.max(min, (cssWidth || 300) * dpr), h = Math.max(min, (cssHeight || 150) * dpr);
  const budget = options.maxPixels ?? Infinity;
  if (w * h > budget) {
    const k = Math.sqrt(budget / (w * h));
    w = Math.max(min, w * k);
    h = Math.max(min, h * k);
  }
  return [Math.round(w), Math.round(h)];
}
