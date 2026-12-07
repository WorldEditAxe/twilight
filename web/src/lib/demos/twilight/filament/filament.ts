/*
 * Filament on Twilight: the page side of ports/filament.
 *
 * filament.wasm is Google Filament (its Vulkan backend, gltfio, camutils) and the viewer of ports/filament/src, compiled
 * to wasm32 with Emscripten's clang and libc++ but none of its JavaScript runtime. It runs inside Twilight's module as
 * the playground's C programs do:
 *   - its memory is Twilight's linear memory (--import-memory): its data and stack sit in the block loadTwilight
 *     reserves ({ reserve }), at the address it was linked for (--global-base), and its heap is Twilight's allocator;
 *   - its functions are entries of Twilight's function table (--import-table, after Twilight's own: programTable), so
 *     the function pointers Twilight's vkGetInstanceProcAddr returns are callable from it. BlueVK (Filament's Vulkan
 *     loader) loads every command through vkGetInstanceProcAddr, as on Linux; its one import is Twilight's export of
 *     that name (and vkCreateCanvasSurfaceTWILIGHT, which the platform code calls by name), called wasm to wasm;
 *   - the window-system commands go through createVk (@worldeditaxe/twilight-web/vulkan), which implements
 *     VK_TWILIGHT_canvas_surface: vkCreateCanvasSurfaceTWILIGHT binds a surface to the canvas, the swapchain's images
 *     are shown in it at vkQueuePresentKHR, and a resized canvas makes the swapchain out of date. They are hooked into
 *     Twilight (loaded.hookVulkan): the pointers vkGetInstanceProcAddr returns for them call these functions;
 *   - waits for the GPU (vkWaitForFences ...) suspend the module through JSPI: the fv_* entries are called through
 *     WebAssembly.promising, one at a time.
 * Filament runs single-threaded, as its own web build does (no SharedArrayBuffer, no cross-origin isolation).
 */
import { base } from '#lib/base.ts';
import { loadTwilight, vulkanSupport, type Loaded } from '@worldeditaxe/twilight-web';
import { createVk, type Vk } from '@worldeditaxe/twilight-web/vulkan';
import { openPortStore, type PortStore } from '../port-store';

/**
 * The build's output (ports/filament/build.sh) packed into a FragmentedFS store (ports/pack-store.mjs): every file in
 * blobs of at most 4 MiB, each verified (SHA-256) and kept in the Cache Storage. A model or an environment is fetched
 * when it is first selected.
 */
export const BASE = `${base}/ports/filament/store/`;

export interface ModelInfo { id: string; name: string; file: string; bytes: number; credit: string; license: string; url: string }
export interface IblInfo { id: string; name: string; ibl: string; skybox: string; bytes: number; credit: string; license: string; url: string; intensity: number }
export interface Manifest {
  filament: { commit: string; version: string };
  wasm: { file: string; bytes: number; globalBase: number; heapBase: number; reserve: number };
  uberz: { file: string; bytes: number };
  ground: { file: string; bytes: number };
  models: ModelInfo[];
  ibls: IblInfo[];
}

/** fv_set options (viewer.cpp). */
export const OPTION = {
  shadows: 0, ssao: 1, bloom: 2, taa: 3, ssr: 4, fxaa: 5, iblIntensity: 6, sunIntensity: 7, spin: 8, skybox: 9,
  ground: 10, vignette: 11, home: 12
} as const;

export interface FilamentOptions {
  onProgress?: (fraction: number, label: string) => void;
  onLog?: (line: string) => void;
}

export interface FilamentViewer {
  manifest: Manifest;
  loaded: Loaded;
  /** Loads a model of the manifest (downloads it once). */
  loadModel(id: string, onProgress?: (fraction: number) => void): Promise<void>;
  loadIbl(id: string, onProgress?: (fraction: number) => void): Promise<void>;
  set(option: number, value: number | boolean): Promise<void>;
  resize(width: number, height: number): void;
  pointer(kind: 0 | 1 | 2, x: number, y: number, strafe?: boolean): void;
  scroll(x: number, y: number, delta: number): void;
  /** Renders one frame; resolves with its CPU time in ms (the wasm call, waits for the GPU included). */
  frame(time: number): Promise<number>;
  loadProgress(): number;
  busy(): boolean;
  destroy(): void;
}

const WSI = new Set([
  'vkEnumerateInstanceExtensionProperties', 'vkCreateSwapchainKHR', 'vkDestroySwapchainKHR', 'vkDestroySurfaceKHR',
  'vkAcquireNextImageKHR', 'vkQueuePresentKHR', 'vkGetPhysicalDeviceSurfaceCapabilitiesKHR',
  'vkGetPhysicalDeviceSurfaceFormatsKHR'
]);

/** The canvases the module may make surfaces for, by the handle it passes (VkCanvasSurfaceCreateInfoTWILIGHT.canvas). */
const CANVAS_HANDLE = 1;

/** A file of the store, reporting its bytes as they arrive (as a total so far). */
async function fetchBytes(store: PortStore, file: string, onProgress?: (read: number, total: number) => void): Promise<Uint8Array> {
  const { size } = await store.stat(file);
  let read = 0;
  return store.readFile(file, { onBytes: (n) => onProgress?.((read += n), size) });
}

export async function createFilament(canvas: HTMLCanvasElement, opts: FilamentOptions = {}): Promise<FilamentViewer> {
  const progress = opts.onProgress ?? (() => {});
  const log = opts.onLog ?? ((line: string) => console.log(`[filament] ${line}`));
  if (typeof (WebAssembly as unknown as { Suspending?: unknown }).Suspending !== 'function') {
    throw new Error('This demo needs JavaScript Promise Integration (Chrome or Edge 137+): Filament calls Vulkan synchronously from C++.');
  }

  progress(0.02, 'Loading the manifest');
  const store = await openPortStore(BASE, { cachePrefix: 'filament-store-' });
  const manifest = await store.readJson<Manifest>('manifest.json');

  progress(0.05, 'Loading Twilight');
  const loaded = await loadTwilight({ reserve: manifest.wasm.reserve });
  const support = vulkanSupport(loaded);
  if (!support.ok || !loaded.jspi) throw new Error(`Vulkan through Twilight is not available here: ${support.reason ?? 'no JSPI'}`);
  const base = ((loaded.reserved ?? 0) + 15) & ~15;
  if (base !== manifest.wasm.globalBase) {
    throw new Error(`filament.wasm is linked at ${manifest.wasm.globalBase} but Twilight reserved ${base}: rebuild it for this Twilight`);
  }
  if (manifest.wasm.heapBase > base + manifest.wasm.reserve - 16) throw new Error('filament.wasm does not fit in the reserved block');
  const vk: Vk = createVk(loaded);
  const x = loaded.instance.exports as Record<string, any>;
  const memory = x.memory as WebAssembly.Memory;
  const view = () => new DataView(memory.buffer);
  const bytes = (p: number, n: number) => new Uint8Array(memory.buffer, p, n);
  const cstr = (p: number): string => {
    const m = new Uint8Array(memory.buffer);
    let e = p;
    while (m[e]) e++;
    return new TextDecoder().decode(m.subarray(p, e));
  };
  const strings = (pp: number, n: number): string[] => Array.from({ length: n }, (_, i) => cstr(view().getUint32(pp + i * 4, true)));

  // -- downloads ------------------------------------------------------------------------------------------------------
  const sizes = manifest.wasm.bytes + manifest.uberz.bytes + manifest.ground.bytes;
  let done = 0;
  const files = new Map<string, number>();
  const track = (file: string) => (read: number) => {
    files.set(file, read);
    done = [...files.values()].reduce((a, b) => a + b, 0);
    progress(0.1 + 0.6 * Math.min(1, done / sizes), `Downloading Filament · ${(done / 1048576).toFixed(1)} / ${(sizes / 1048576).toFixed(1)} MB`);
  };
  const [wasmBytes, uberz, ground] = await Promise.all([
    fetchBytes(store, manifest.wasm.file, track('wasm')),
    fetchBytes(store, manifest.uberz.file, track('uberz')),
    fetchBytes(store, manifest.ground.file, track('ground'))
  ]);
  progress(0.72, 'Compiling filament.wasm');
  const module = await WebAssembly.compile(wasmBytes as BufferSource);

  // -- imports --------------------------------------------------------------------------------------------------------
  const Suspending = (WebAssembly as unknown as { Suspending: new (f: (...a: any[]) => any) => any }).Suspending;
  const wsi: Record<string, (...a: any[]) => any> = {
    // The instance enables VK_TWILIGHT_canvas_surface: createVk reads the extension list (it replaces the extension by
    // what implements it), so the structure is decoded here; other pointers are passed as addresses.
    vkCreateInstance: (pInfo: number, _pAllocator: number, pInstance: number) => {
      const d = view();
      const info = {
        pNext: d.getUint32(pInfo + 4, true) || undefined,
        flags: d.getUint32(pInfo + 8, true),
        pApplicationInfo: d.getUint32(pInfo + 12, true) || null,
        ppEnabledLayerNames: strings(d.getUint32(pInfo + 20, true), d.getUint32(pInfo + 16, true)),
        ppEnabledExtensionNames: strings(d.getUint32(pInfo + 28, true), d.getUint32(pInfo + 24, true))
      };
      log(`vkCreateInstance: ${info.ppEnabledExtensionNames.join(', ')}`);
      return (vk as any).vkCreateInstance(info, null, pInstance);
    },
    vkCreateCanvasSurfaceTWILIGHT: (instance: number, pInfo: number, _pAllocator: number, pSurface: number) => {
      const handle = view().getUint32(pInfo + 12, true);
      if (handle !== CANVAS_HANDLE) return -3; // VK_ERROR_INITIALIZATION_FAILED: no such canvas
      return (vk as any).vkCreateCanvasSurfaceTWILIGHT(instance, { canvas }, null, pSurface);
    }
  };
  for (const name of WSI) wsi[name] = (...a: unknown[]) => (vk as any)[name](...a);

  const wasi = {
    fd_write: (fd: number, iovs: number, n: number, pWritten: number) => {
      const d = view();
      let text = '', total = 0;
      for (let i = 0; i < n; i++) {
        const p = d.getUint32(iovs + i * 8, true), len = d.getUint32(iovs + i * 8 + 4, true);
        text += new TextDecoder().decode(bytes(p, len));
        total += len;
      }
      d.setUint32(pWritten, total, true);
      pending[fd === 2 ? 1 : 0] += text;
      for (const k of [0, 1]) {
        const lines = pending[k].split('\n');
        pending[k] = lines.pop() ?? '';
        for (const line of lines) if (line.trim()) log(line);
      }
      return 0;
    },
    clock_time_get: (_id: number, _precision: bigint, pTime: number) => {
      view().setBigUint64(pTime, BigInt(Math.round((performance.timeOrigin + performance.now()) * 1e6)), true);
      return 0;
    },
    fd_close: () => 0,
    fd_read: () => 8,
    fd_seek: () => 8,
    environ_sizes_get: (pCount: number, pSize: number) => { view().setUint32(pCount, 0, true); view().setUint32(pSize, 0, true); return 0; },
    environ_get: () => 0
  };
  const pending = ['', ''];

  // The window system behind the function pointers too, and the program's functions in Twilight's table.
  for (const [name, f] of Object.entries(wsi)) if (!loaded.hookVulkan(name, f)) throw new Error(`Twilight cannot take the page's ${name}`);
  const table = loaded.programTable(wasmBytes as BufferSource);
  if (!table) throw new Error('filament.wasm does not import Twilight\'s function table: rebuild it for this Twilight');
  const env: Record<string, WebAssembly.ImportValue> = { memory, __indirect_function_table: table };
  const missing: string[] = [];
  for (const imp of WebAssembly.Module.imports(module)) {
    if (imp.module !== 'env' || imp.kind !== 'function') continue;
    if (wsi[imp.name]) env[imp.name] = new Suspending(wsi[imp.name]);
    else if (typeof x[imp.name] === 'function') env[imp.name] = x[imp.name]; // Twilight's export itself: wasm to wasm
    else missing.push(imp.name);
  }
  if (missing.length) throw new Error(`filament.wasm imports what Twilight does not export: ${missing.join(', ')}`);

  // The block is the module's data, bss and stack: data segments fill it at instantiation, the rest must be zero.
  bytes(base, manifest.wasm.heapBase - base).fill(0);
  const instance = await WebAssembly.instantiate(module, { env, wasi_snapshot_preview1: wasi });
  const ex = instance.exports as Record<string, any>;
  ex.__wasm_call_ctors();

  // Entries that may reach the driver run through JSPI, one at a time, inside Twilight's blocking scope.
  const promising = (f: (...a: any[]) => any) => (WebAssembly as unknown as { promising: (f: any) => (...a: any[]) => Promise<any> }).promising(f);
  const entries = {
    init: promising(ex.fv_init), loadModel: promising(ex.fv_load_model), loadIbl: promising(ex.fv_load_ibl),
    frame: promising(ex.fv_frame), set: promising(ex.fv_set)
  };
  let tail: Promise<unknown> = Promise.resolve();
  let inFlight = 0;
  let destroyed = false;
  const serial = <T>(task: () => Promise<T> | T): Promise<T> => {
    inFlight++;
    const run = async () => {
      if (destroyed) throw new Error('destroyed');
      x.twilight_blocking_begin();
      try { return await task(); } finally { x.twilight_blocking_end(); inFlight--; }
    };
    const p = tail.then(run, run);
    tail = p.catch(() => {});
    return p;
  };
  /** Copies data into the module's heap (freed by the caller). */
  const copyIn = (data: Uint8Array): number => {
    const p = ex.fv_malloc(data.length) as number;
    if (!p) throw new Error('out of memory');
    bytes(p, data.length).set(data);
    return p;
  };

  progress(0.8, 'Starting Filament (Vulkan backend)');
  const uberPtr = copyIn(uberz);        // kept: the material provider reads the archive
  const groundPtr = copyIn(ground);
  const status = await serial(() => entries.init(canvas.width, canvas.height, uberPtr, uberz.length, groundPtr, ground.length));
  if (status !== 0) throw new Error(`fv_init failed (${status})`);

  let modelPtr = 0;
  // Fetched when first selected; again, from the store's memory (64 MB of blobs) or the Cache Storage.
  const download = (file: string, onProgress?: (f: number) => void) =>
    fetchBytes(store, file, (read, total) => onProgress?.(read / (total || read)));

  const viewer: FilamentViewer = {
    manifest,
    loaded,
    async loadModel(id, onProgress) {
      const m = manifest.models.find((e) => e.id === id);
      if (!m) throw new Error(`no model ${id}`);
      const data = await download(m.file, onProgress);
      const p = copyIn(data);
      // The asset may point into the glb until its resources are loaded: the copy lives until the next model.
      const r = await serial(() => entries.loadModel(p, data.length));
      if (modelPtr) ex.fv_free(modelPtr);
      modelPtr = p;
      if (r !== 0) throw new Error(`fv_load_model(${id}) failed (${r})`);
    },
    async loadIbl(id, onProgress) {
      const e = manifest.ibls.find((i) => i.id === id);
      if (!e) throw new Error(`no environment ${id}`);
      const [ibl, sky] = await Promise.all([download(e.ibl, onProgress), download(e.skybox)]);
      // Ktx1Bundle copies the blobs.
      const pi = copyIn(ibl), ps = copyIn(sky);
      try {
        const r = await serial(() => entries.loadIbl(pi, ibl.length, ps, sky.length));
        if (r !== 0) throw new Error(`fv_load_ibl(${id}) failed (${r})`);
        await serial(() => entries.set(OPTION.iblIntensity, e.intensity));
      } finally {
        ex.fv_free(pi);
        ex.fv_free(ps);
      }
    },
    set: (option, value) => serial(() => entries.set(option, typeof value === 'boolean' ? (value ? 1 : 0) : value)),
    resize(width, height) {
      void serial(() => ex.fv_resize(width, height));
    },
    pointer(kind, px, py, strafe = false) {
      void serial(() => ex.fv_pointer(kind, Math.round(px), Math.round(py), strafe ? 1 : 0));
    },
    scroll(px, py, delta) {
      void serial(() => ex.fv_scroll(Math.round(px), Math.round(py), delta));
    },
    frame: (time) => serial(async () => {
      const t0 = performance.now();
      await entries.frame(time);
      return performance.now() - t0;
    }),
    loadProgress: () => ex.fv_load_progress() as number,
    busy: () => inFlight > 0,
    destroy() {
      destroyed = true;
      loaded.device && (loaded.device as { destroy?: () => void }).destroy?.();
    }
  };
  return viewer;
}
