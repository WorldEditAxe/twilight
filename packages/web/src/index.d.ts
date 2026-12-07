// Types of @worldeditaxe/twilight-web.
import type { GLCommands } from './gl.js';
import type { CanvasView, CanvasViewOptions } from './canvas.js';
import type { DefaultFramebuffers } from './gpu-present.js';
export type { GLCommands, U64, Pointer, PixelData, BufferData, ClientPointer, ActiveInfo, DebugCallback } from './gl.js';
export type { CanvasView, CanvasViewOptions } from './canvas.js';
export type { DefaultFramebuffers } from './gpu-present.js';
export { vulkanSupport, type VulkanSupport } from './support.js';
export * from './gl-enums.js';
/** The GL_* constants as members (gl.GL_ARRAY_BUFFER ...). */
export type GLConstants = typeof import('./gl-enums.js');

/** A `GPUDevice` / `GPUAdapter` / `navigator.gpu` (typed as `object` here so that no WebGPU type package is needed; with
 *  `@webgpu/types` the real types fit). */
export type WebGPUDevice = object;
export type WebGPUAdapter = object;
export type WebGPU = object;

/** Where the wasm module comes from: a URL, its bytes, a fetch Response, or a compiled module. */
export type WasmSource = string | URL | ArrayBuffer | ArrayBufferView | Response | WebAssembly.Module;

export interface LoadOptions {
  /** Default: the platform_web.wasm of this package (`wasmUrl`). */
  wasm?: WasmSource;
  /** A device to use; otherwise one is requested from `gpu` (default `navigator.gpu`) with the features Twilight wants. */
  device?: WebGPUDevice;
  gpu?: WebGPU;
  /** Use JavaScript Promise Integration when the runtime has it (default true). Vulkan needs it. */
  jspi?: boolean;
  /** Reads client memory at an address of the module's memory (client-side vertex arrays of a program that has its own memory). */
  readClientMemory?: (addr: number, len: number) => Uint8Array | null;
  /** Bytes to allocate before anything else (the same address in every page): `reserved` in the result. */
  reserve?: number;
  /** Track the textures Twilight creates on the device (default true): what attachCanvas / createGL({ canvas }) present. */
  trackFramebuffers?: boolean;
}

/** A loaded Twilight module: one wasm instance that every context and the Vulkan API share. */
export interface Loaded {
  instance: WebAssembly.Instance;
  /** The module's exports, the blocking ones wrapped for JSPI. */
  exports: Record<string, any>;
  device: WebGPUDevice;
  adapter: WebGPUAdapter | null;
  jspi: boolean;
  /** Names of the exports that may wait for the GPU. */
  blocking: Set<string>;
  waitFuture(future: number): Promise<number>;
  reserved?: number;
  setReadClientMemory(callback: ((addr: number, len: number) => Uint8Array | null) | undefined): void;
  current: number;
  pending: boolean;
  /** The device's default framebuffer / swapchain image tracker (loadTwilight starts it). */
  framebuffers?: DefaultFramebuffers;
  /** The module's function table (exported, growable): C programs that run in its memory import it (`programTable`). */
  table: WebAssembly.Table | null;
  /**
   * The page implements the window-system command `name` (vkCreateInstance, vkEnumerateInstanceExtensionProperties,
   * vkCreateCanvasSurfaceTWILIGHT, vkDestroySurfaceKHR, vkGetPhysicalDeviceSurfaceCapabilities(2)KHR,
   * vkGetPhysicalDeviceSurfaceFormats(2)KHR, vkCreateSwapchainKHR, vkDestroySwapchainKHR, vkAcquireNextImage(2)KHR,
   * vkQueuePresentKHR) with `f` (C arguments; may return a Promise; null: no longer): the function pointers
   * vkGetInstanceProcAddr / vkGetDeviceProcAddr return for it call `f`. False when `name` is not such a command.
   */
  hookVulkan(name: string, f: ((...args: any[]) => any) | null): boolean;
  /**
   * For a C program (its wasm bytes) linked to import the module's function table (`--import-table
   * --table-base=PROGRAM_TABLE_BASE`): grows the table to what it declares and returns it, for its import
   * `env.__indirect_function_table`; null when the program does not import it.
   */
  programTable(bytes: BufferSource): WebAssembly.Table | null;
  /** Opens the "blocking allowed" scope a C program runs in (it calls the entry points directly); returns its end. */
  beginProgram(): () => void;
}

export interface SurfaceConfig { colorFormat?: number; depth?: boolean; stencil?: boolean; antialias?: boolean; doubleBuffered?: boolean; samples?: number; stereo?: boolean; alpha?: boolean }
export interface Surface { handle: number; config: SurfaceConfig }
export interface Pixels { width: number; height: number; /** 8-bit BGRA rows, top to bottom. */ data: Uint8Array }

export interface GLOptions extends Omit<LoadOptions, 'reserve' | 'trackFramebuffers'> {
  /** Size of the default framebuffer (default 64 x 64, or the canvas's drawing-buffer size with `canvas`). */
  width?: number; height?: number;
  /** Default 'core'. 'es' is an OpenGL ES context (`api: 'gles'`, version [3, 2] unless given). */
  profile?: 'core' | 'compatibility' | 'es';
  /** 'gles' for OpenGL ES; implied by `profile: 'es'` (pass 'gl' for a desktop context with the ES profile bit). */
  api?: 'gl' | 'gles';
  /** Default [4, 6] ([3, 2] for profile 'es'). */
  version?: [number, number];
  /** The canvas whose drawing buffer is the default framebuffer (an EGL window surface): it has the canvas's size and
   *  follows it (set canvas.width / height: the new size is taken when the next frame starts, at its first glViewport,
   *  glClear or glBindFramebuffer, or at swapBuffers), and `gl.swapBuffers()` shows what was drawn.
   *  (A CanvasView from attachCanvas is deprecated.) */
  canvas?: HTMLCanvasElement | OffscreenCanvas | CanvasView;
  /** @deprecated 0.4: size the canvas yourself (canvas.width / height). */
  canvasOptions?: CanvasViewOptions;
  debug?: boolean; forwardCompatible?: boolean; robust?: boolean; noError?: boolean; loseContextOnReset?: boolean;
  clientArrays?: boolean; defaultVertexArray?: boolean; eglImages?: boolean; maxVertexAttribs?: number; defaultTextures?: boolean;
  depth?: boolean; stencil?: boolean; alpha?: boolean; antialias?: boolean; samples?: number; doubleBuffered?: boolean; stereo?: boolean;
  colorFormat?: number; preserveDrawingBuffer?: boolean; shadowBuffers?: boolean;
  /** Throw a GLError when a command sets an error (default false: read it with glGetError). */
  throwOnError?: boolean;
  /** A context (or its handle) to share objects with. */
  share?: TwilightGL | number;
  /** Lower device limits (never raises), by WebGPU limit name. */
  limits?: Record<string, number>;
  accumBits?: number;
}

/** A GL context: every GL / GLES command (GLCommands) and the context's own operations. */
export interface TwilightGL extends GLCommands, GLConstants {
  readonly handle: number;
  readonly loaded: Loaded;
  readonly device: WebGPUDevice;
  readonly profile: string;
  readonly drawingBufferWidth: number;
  readonly drawingBufferHeight: number;
  readonly submitCount: number;
  features: Set<string>;
  hasFeature(name: string): boolean;
  resize(width: number, height: number): void;
  /**
   * eglSwapBuffers: submits the frame and shows it (contexts made with `canvas`: in the canvas; the default framebuffer
   * keeps its contents). An addition to eglSwapBuffers: the returned Promise resolves when the GPU has finished the frame
   * before this one. Awaiting it is optional; it keeps the CPU at most one frame ahead, as a blocking swap does in C.
   */
  swapBuffers(exchange?: boolean): Promise<void>;
  createSurface(width: number, height: number, config?: SurfaceConfig): Surface;
  resizeSurface(surface: Surface | null, width: number, height: number): void;
  destroySurface(surface: Surface): void;
  /** Makes `draw` (null: the context's own buffers) the draw framebuffer and `read` (default `draw`) the read framebuffer. */
  bindSurface(draw: Surface | null, read?: Surface | null): void;
  surfaceSize(surface?: Surface | null): [number, number];
  initViewport(width: number, height: number): void;
  /** The color buffer of a surface (null: the draw framebuffer) as BGRA rows. */
  readSurfacePixels(surface?: Surface | null, front?: boolean): Promise<Pixels>;
  /** @deprecated 0.4: the canvas itself is the drawable (set canvas.width / height). */
  readonly view: CanvasView | null;
  /** @deprecated 0.4: gl.swapBuffers(). */
  present(): boolean;
  writeSurfacePixels(surface: Surface | null, front: boolean, width: number, height: number, data: ArrayBufferView | ArrayBuffer): void;
  destroy(): void;
  // TS-engine conveniences
  glGenBuffer(): number;
  glGenTexture(): number;
  glGenVertexArray(): number;
  glGetInteger(pname: number): number;
  glGetBufferSubDataAsync(...args: any[]): Promise<any>;
  glGetNamedBufferSubDataAsync(...args: any[]): Promise<any>;
  glMapBufferRangeAsync(...args: any[]): Promise<any>;
  glClientWaitSyncAsync(sync: number, flags?: number, timeout?: number): Promise<number>;
  glGetQueryObjectAsync(id: number): Promise<any>;
  /** Called with the changed bytes of a coherent persistent mapping the GPU wrote. */
  onCoherentMapUpdate?: (buffer: number, offset: number, bytes: Uint8Array) => void;
  [extra: string]: any;
}

/** The Vulkan API: `vk.vkXxx(...)` (commands that may wait return Promises), and helpers for C structures in the module's memory. */
export interface TwilightVulkan {
  vk: Record<string, (...args: any[]) => any>;
  mem: {
    alloc(size: number): number; free(p: number): void; cstr(s: string): number; readCStr(p: number, max?: number): string;
    bytes(p: number, len: number): Uint8Array;
    u32(p: number): number; i32(p: number): number; u64(p: number): bigint; f32(p: number): number;
    setU32(p: number, v: number): void; setI32(p: number, v: number): void; setU64(p: number, v: number | bigint): void; setF32(p: number, v: number): void;
    write(p: number, fields: [offset: number, type: 'u32' | 'i32' | 'u64' | 'f32' | 'ptr', value: number | bigint][]): number;
  };
  commands: string[];
  /** Every non-recording command, Promise-returning, without the one-call-at-a-time check (for wrappers that queue). */
  calls: Record<string, (...args: any[]) => Promise<any>>;
  /** Whether calls wait with deferred waits rather than JSPI. */
  deferred: boolean;
}

/** URL of the platform_web.wasm in this package. */
export const wasmUrl: URL;
/** The WebGPU features Twilight asks for when the adapter has them. */
export const WANTED_FEATURES: readonly string[];
/** The first entry of a C program that imports the module's function table: link it with --table-base=PROGRAM_TABLE_BASE. */
export const PROGRAM_TABLE_BASE: 65536;
/** Whether this runtime has JSPI (WebAssembly.Suspending / WebAssembly.promising). */
export function hasJspi(): boolean;
/** Loads the module (once per page is enough: contexts and Vulkan share it). */
export function loadTwilight(opts?: LoadOptions): Promise<Loaded>;
/** Creates a GL context, loading the module first unless `loaded` is given (then destroy() frees that module too). */
export function createGL(opts?: GLOptions, loaded?: Loaded): Promise<TwilightGL>;
/** Frees a module: its GPU device and everything made on it. */
export function unloadTwilight(loaded: Loaded): void;
/** The wasm's default URL: the bundler's asset for `new URL('./platform_web.wasm', import.meta.url)`, or the package's
 *  file under Vite's dev server (whose dependency pre-bundle has no wasm next to it). */
export function defaultWasmUrl(file?: string): URL;
/** createGL on an already loaded module, without a Promise. */
export function createGLSync(opts: GLOptions, loaded: Loaded): TwilightGL;
/** @deprecated 0.4: contexts made with { canvas } and Vulkan canvas surfaces (vkCreateCanvasSurfaceTWILIGHT) present by themselves. */
export function attachCanvas(loaded: Loaded, canvas: HTMLCanvasElement, options?: CanvasViewOptions): CanvasView;
/** The drawing-buffer size for a CSS size (times devicePixelRatio, within a pixel budget): a canvas sizing helper. */
export function fitSize(cssWidth: number, cssHeight: number, options?: CanvasViewOptions): [number, number];
/** The raw Vulkan API over a loaded module (JSPI, or deferred waits: `deferWaits`, the default without JSPI). */
export function createVulkan(loaded: Loaded, options?: { deferWaits?: boolean }): TwilightVulkan;
/** Copies the context's draw framebuffer (or `surface`) into a 2D canvas (readback: the fallback when a WebGPU canvas
 *  is not wanted; attachCanvas / createGL({ canvas }) present on the GPU). */
export function presentToCanvas(gl: TwilightGL, canvas: HTMLCanvasElement | OffscreenCanvas, opts?: { surface?: Surface | null; front?: boolean }): Promise<{ width: number; height: number }>;
export class GLError extends Error { constructor(code: number, message?: string); code: number }
