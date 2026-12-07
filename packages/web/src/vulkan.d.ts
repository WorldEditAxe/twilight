// Types of @worldeditaxe/twilight-web/vulkan: the Vulkan API as in C (see vulkan.js).
import type { Loaded } from './index.js';
import type { Ptr, PNext, VkCommands, VkInstance, VkOutBox, VkResult, VkStructs, VkStructsOut, VkSurfaceKHR } from './vk/types.js';

export type * from './vk/types.js';
export * from './vk/constants.js';
export { vulkanSupport, type VulkanSupport } from './support.js';

/**
 * VK_TWILIGHT_canvas_surface (instance extension, spec version 1; requires VK_KHR_surface): surfaces for canvases.
 * Listed by vkEnumerateInstanceExtensionProperties; enable it in VkInstanceCreateInfo.ppEnabledExtensionNames (given as
 * an array of names) together with VK_KHR_surface. Its command, vkCreateCanvasSurfaceTWILIGHT, is vk.vkCreate...
 * and what vkGetInstanceProcAddr(instance, 'vkCreateCanvasSurfaceTWILIGHT') returns; on an instance without the
 * extension it returns VK_ERROR_EXTENSION_NOT_PRESENT.
 */
export const VK_TWILIGHT_CANVAS_SURFACE_EXTENSION_NAME: 'VK_TWILIGHT_canvas_surface';
export const VK_TWILIGHT_CANVAS_SURFACE_SPEC_VERSION: 1;
/** sType of VkCanvasSurfaceCreateInfoTWILIGHT: 1000999000 (extension number 1000, offset 0; not in the Khronos registry's
 *  assigned range). Filled in when omitted. */
export const VK_STRUCTURE_TYPE_CANVAS_SURFACE_CREATE_INFO_TWILIGHT: 1000999000;
/** PFN_vkCreateCanvasSurfaceTWILIGHT. */
export type PFN_vkCreateCanvasSurfaceTWILIGHT = Vk['vkCreateCanvasSurfaceTWILIGHT'];

/** VkCanvasSurfaceCreateInfoTWILIGHT: the canvas a surface presents in (as VkMetalSurfaceCreateInfoEXT names a layer). */
export interface VkCanvasSurfaceCreateInfoTWILIGHT {
  sType?: 1000999000;
  pNext?: PNext;
  flags?: number;
  canvas: HTMLCanvasElement | OffscreenCanvas;
}

/** The module's linear memory, for code that works with addresses as C does. */
export interface VkMemory {
  readonly memory: WebAssembly.Memory;
  /** A DataView of the module's memory (made anew after the memory grows: do not keep it across a call). */
  view(): DataView;
  bytes(p: Ptr, length: number): Uint8Array;
  /** Persistent zeroed memory, 8-aligned; free with free(). */
  alloc(size: number): Ptr;
  free(p: Ptr): void;
  /** Scratch memory: reused once the current task ends with no Vulkan call pending. */
  scratch(size: number, align?: number): Ptr;
  cstr(s: string): Ptr;
  /** Copies `data` to p + offset (a mapped buffer, say). */
  write(p: Ptr, data: ArrayBufferView | ArrayBuffer, offset?: number): void;
  u32(p: Ptr): number;
  u64(p: Ptr): bigint;
  f32(p: Ptr): number;
  sizeof(struct: keyof VkStructs): number;
  offsetof<K extends keyof VkStructs>(struct: K, member: keyof VkStructs[K] & string): number;
  /** Writes a structure from a JS object to scratch memory, as the commands do with an object argument; its address. */
  writeStruct<K extends keyof VkStructs>(struct: K, value?: VkStructs[K]): Ptr;
  /** Decodes the structure at p. */
  readStruct<K extends keyof VkStructsOut>(struct: K, p: Ptr): VkStructsOut[K];
}

/**
 * The Vulkan API of a loaded module: every command of vulkan_core.h with its C name and parameters (VkCommands).
 * Non-recording commands return a Promise of the C result (they run one at a time, in call order).
 */
export interface Vk extends Omit<VkCommands, 'vkGetInstanceProcAddr'> {
  /** As in C (a function pointer, as an address); for 'vkCreateCanvasSurfaceTWILIGHT', the function itself. */
  vkGetInstanceProcAddr(instance: VkInstance | null, pName: string | Ptr | null): Promise<Ptr | PFN_vkCreateCanvasSurfaceTWILIGHT>;
  /**
   * VK_TWILIGHT_canvas_surface: a surface presenting in `canvas`. Its capabilities' currentExtent is the canvas's size
   * (set canvas.width / height); vkQueuePresentKHR shows the swapchain's image there. After a resize,
   * vkAcquireNextImageKHR returns VK_ERROR_OUT_OF_DATE_KHR and vkQueuePresentKHR VK_SUBOPTIMAL_KHR until the swapchain
   * is recreated at the new extent.
   */
  vkCreateCanvasSurfaceTWILIGHT(instance: VkInstance, pCreateInfo: VkCanvasSurfaceCreateInfoTWILIGHT, pAllocator: Ptr | null, pSurface: VkOutBox<VkSurfaceKHR> | Ptr | null): Promise<VkResult>;
  readonly loaded: Loaded;
  /** The vk* exports of the module. */
  readonly commands: readonly string[];
  /** How calls wait for the GPU: 'jspi' (suspending wasm) or 'deferred' (returning early and run again; no JSPI). */
  readonly mode: 'jspi' | 'deferred';
  /** An output parameter, where C passes &variable: `.value` after the call. vk.out(n) passes n in (an in/out count). */
  out<T = any>(value?: T): VkOutBox<T>;
  /** Throws a VkError when `result` is an error code (negative); returns it otherwise. */
  check<R extends number>(result: R, command?: string): R;
  resultName(result: number): string;
  /** Resolves when no call is queued or pending. */
  idle(): Promise<void>;
  readonly mem: VkMemory;
}

/** The Vulkan API over a loaded module: with JSPI, or with deferred waits (`deferWaits`, the default without JSPI;
 *  see vulkanSupport). The same object for the same module and mode. */
export function createVk(loaded: Loaded, options?: { deferWaits?: boolean }): Vk;

/** A Vulkan command returned a negative VkResult. */
export class VkError extends Error {
  constructor(command: string, result: number);
  readonly command: string;
  readonly result: VkResult;
  /** 'VK_ERROR_OUT_OF_DATE_KHR' ... */
  readonly resultName: string;
}

/** The name of a VkResult value. */
export function resultName(result: number): string;
/** Size in bytes of a structure on wasm32. */
export function sizeOf(struct: keyof VkStructs): number;
/** The layout of a structure as the writers use it. */
export function layoutOf(struct: keyof VkStructs): StructLayout;
/** 1: a dispatchable handle type (a 32-bit address), 2: non-dispatchable (64-bit), undefined: not a handle. */
export function handleKind(type: string): 1 | 2 | undefined;

export interface StructLayout {
  readonly name: string;
  readonly size: number;
  readonly align: number;
  /** VkStructureType written to sType, or -1. */
  readonly sType: number;
  readonly union: boolean;
  readonly fields: readonly FieldLayout[];
  readonly field: ReadonlyMap<string, FieldLayout>;
}
export interface FieldLayout {
  readonly name: string;
  readonly offset: number;
  /** A scalar kind (u8 i8 u16 i16 u32 i32 f32 f64 u64 i64 char ptr) or a structure name. */
  readonly kind: string;
  /** Array length (0: not an array). */
  readonly count: number;
  /** For pointers: cstr, cstr*, void, ptr, a scalar kind or a structure name (0 otherwise). */
  readonly elem: string | 0;
  /** The member that counts what this pointer points to ('name*4': in bytes of 4-byte elements; '?': not a member). */
  readonly len: string | 0;
  readonly konst: boolean;
  /** A bit-field: [bit offset from `offset`, width]. */
  readonly bits: readonly [number, number] | null;
}

/** Structures in a plain WebAssembly.Memory, without a Twilight module (tests and tools). */
export function structWriter(memory?: WebAssembly.Memory): {
  readonly memory: WebAssembly.Memory;
  reset(): void;
  struct<K extends keyof VkStructs>(name: K, value?: VkStructs[K]): Ptr;
  read<K extends keyof VkStructsOut>(name: K, p: Ptr): VkStructsOut[K];
  bytes(p: Ptr, length: number): Uint8Array;
  view(): DataView;
};
