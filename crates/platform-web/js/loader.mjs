// Loader of the Twilight wasm module (OpenGL and Vulkan in one module): obtains a GPUDevice, instantiates the module with
// the `twilight_gpu` imports (gpu-web/js/gpu-imports.mjs) and wraps the blocking GL and Vulkan exports for JSPI (JavaScript
// Promise Integration). facade.mjs is the GL API over it, vulkan.mjs the Vulkan one.
//
//   const loaded = await loadTwilight({ wasm, device?, gpu? });
//   // -> { instance, exports, device, adapter, jspi, blocking: Set<string>, waitFuture, current: 0, pending: false }
//
// `loaded.current` / `loaded.pending` are the facade's bookkeeping (the context made current last, and whether a
// blocking call is suspended).
import * as gpuImports from '../../gpu-web/js/gpu-imports.mjs';
import { COMMANDS } from './gen/commands.mjs';
import { isRecording } from './vulkan.mjs';

const { createGpuImports } = gpuImports;

/** The WebGPU features Twilight wants (gpu/src/features.rs WANTED_FEATURES, and `timestamp-query`, which gpu-dawn asks for
 *  separately: Vulkan timestamps and GL timer queries on the GPU's clock); those the adapter has are requested. */
export const WANTED_FEATURES = [
  'depth-clip-control', 'depth32float-stencil8', 'texture-compression-bc', 'texture-compression-bc-sliced-3d',
  'texture-compression-etc2', 'texture-compression-astc', 'texture-compression-astc-sliced-3d', 'float32-filterable', 'float32-blendable', 'rg11b10ufloat-renderable',
  'bgra8unorm-storage', 'clip-distances', 'dual-source-blending', 'texture-formats-tier1',
  'texture-formats-tier2', 'indirect-first-instance', 'primitive-index', 'subgroups', 'shader-f16', 'timestamp-query',
];

/** Where the entries of a C program that imports the module's function table start (its `--table-base`): the module's own
 *  are below it. */
export const PROGRAM_TABLE_BASE = 65536;

/** The minimum size of the function table a wasm module imports as `env.__indirect_function_table`, or null. */
export function tableImportMinimum(bytes) {
  const d = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes instanceof ArrayBuffer ? bytes : bytes.buffer, bytes.byteOffset ?? 0, bytes.byteLength);
  let i = 8;
  const leb = () => { let v = 0, s = 0, b; do { b = d[i++]; v += (b & 0x7f) * 2 ** s; s += 7; } while (b & 0x80); return v; };
  const name = () => { const n = leb(); const t = new TextDecoder().decode(d.subarray(i, i + n)); i += n; return t; };
  const limits = () => { const flags = d[i++]; const min = leb(); if (flags & 1) leb(); return min; };
  while (i < d.length) {
    const id = d[i++];
    const size = leb();
    const end = i + size;
    if (id === 2) {
      for (let n = leb(); n > 0; n--) {
        const mod = name(), field = name(), kind = d[i++];
        if (kind === 0) leb();
        else if (kind === 1) { i++; const min = limits(); if (mod === 'env' && field === '__indirect_function_table') return min; }
        else if (kind === 2) limits();
        else if (kind === 3) i += 2;
        else if (kind === 4) { i++; leb(); }
      }
      return null;
    }
    i = end;
  }
  return null;
}

/** Whether this runtime has JSPI. */
export function hasJspi() {
  return typeof WebAssembly.Suspending === 'function' && typeof WebAssembly.promising === 'function';
}

/** The numeric limits of a GPUSupportedLimits (own or prototype getters). */
function limitsOf(supported) {
  const out = {};
  const names = new Set();
  for (const k in supported) names.add(k);
  for (let o = Object.getPrototypeOf(supported); o && o !== Object.prototype; o = Object.getPrototypeOf(o)) {
    for (const k of Object.getOwnPropertyNames(o)) names.add(k);
  }
  for (const k of names) {
    let v;
    try { v = supported[k]; } catch { continue; }
    if (typeof v === 'number') out[k] = v;
  }
  return out;
}

/** Requests an adapter and a device with the wanted features and the adapter's full limits. */
async function requestDevice(gpu) {
  gpu ??= globalThis.navigator?.gpu;
  if (!gpu) throw new Error('Twilight: no WebGPU (pass `device` or `gpu`)');
  const adapter = await gpu.requestAdapter();
  if (!adapter) throw new Error('Twilight: no WebGPU adapter');
  const requiredFeatures = WANTED_FEATURES.filter((f) => adapter.features.has(f));
  const requiredLimits = limitsOf(adapter.limits);
  const device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
  return { adapter, device };
}

/** The wasm bytes / module from a URL, BufferSource, Response or WebAssembly.Module. */
async function compile(wasm) {
  if (wasm instanceof WebAssembly.Module) return wasm;
  if (ArrayBuffer.isView(wasm) || wasm instanceof ArrayBuffer) return WebAssembly.compile(wasm);
  if (typeof Response !== 'undefined' && wasm instanceof Response) return WebAssembly.compileStreaming(wasm);
  const url = new URL(wasm, globalThis.location?.href ?? 'file:///');
  if (url.protocol === 'file:') {
    const { readFile } = await import('node:fs/promises');
    return WebAssembly.compile(await readFile(url));
  }
  return WebAssembly.compileStreaming(fetch(url));
}

/**
 * @param {{ wasm: URL | string | BufferSource | WebAssembly.Module | Response,
 *           device?: GPUDevice, gpu?: object, jspi?: boolean, readClientMemory?: (addr: number, len: number) => Uint8Array | null, reserve?: number }} opts
 *   `jspi: false` forces the no-JSPI path: readbacks still work (deferred completion), commands that must block (maps,
 *   glFinish, glClientWaitSync with a timeout ...) fail with GL_INVALID_OPERATION.
 *   Vulkan (vulkan.mjs) then uses deferred waits: its commands complete, awaited in JavaScript.
 *   `readClientMemory`: callback to read client memory at address `addr` (linear memory offset), used for client-side vertex arrays.
 *   `reserve`: bytes to allocate before anything else: `reserved` in the result has the same address in every page.
 */
export async function loadTwilight({ wasm, device, gpu, jspi: wantJspi = true, readClientMemory, reserve } = {}) {
  if (!wasm) throw new Error('Twilight: `wasm` is required');
  let adapter = null;
  if (!device) ({ adapter, device } = await requestDevice(gpu));
  const jspi = wantJspi && hasJspi();
  const module = await compile(wasm);

  let instance;
  let currentReadClientMemory = readClientMemory;
  const { imports, waitAsync, waitNoJspi } = createGpuImports(device, { memory: () => instance.exports.memory });
  const gpuObject = { ...imports };
  if (jspi) gpuObject.wait = new WebAssembly.Suspending(waitAsync);
  else if (typeof waitNoJspi === 'function') gpuObject.wait = waitNoJspi;
  else if (typeof gpuImports.waitNoJspi === 'function') gpuObject.wait = gpuImports.waitNoJspi;
  // Browser clock of the timer queries (gl-core clock.rs): milliseconds since the epoch.
  const platformObject = {
    now_ms: () => (globalThis.performance?.timeOrigin ?? 0) + (globalThis.performance?.now?.() ?? Date.now()),
    read_client_memory: (addr, len, dst) => {
      const data = currentReadClientMemory?.(addr, len);
      if (!data) return 0;
      const view = new Uint8Array(instance.exports.memory.buffer, dst, len);
      const toCopy = Math.min(data.length, len);
      view.set(data.subarray(0, toCopy));
      return toCopy;
    },
    // The Vulkan engine's polling waits (fences armed later, timeline semaphores): the event loop runs meanwhile.
    sleep_ms: jspi ? new WebAssembly.Suspending((ms) => new Promise((res) => { setTimeout(res, ms); })) : () => {},
  };
  // The page's window system for the function pointers of vkGet*ProcAddr (hooks.rs, `hookVulkan` below): each import
  // of `twilight_vk_hooks` calls the page's function of that name, which may wait (JSPI-suspending).
  const hooks = new Map();
  const hookObject = {};
  for (const imp of WebAssembly.Module.imports(module)) {
    if (imp.module !== 'twilight_vk_hooks' || imp.kind !== 'function') continue;
    const name = imp.name;
    const call = (...args) => {
      const f = hooks.get(name);
      if (!f) throw new Error(`Twilight: ${name} was called through a function pointer of the page's window system, but the page does not implement it`);
      return f(...args);
    };
    hookObject[name] = jspi ? new WebAssembly.Suspending(call) : call;
  }
  instance = await WebAssembly.instantiate(module, { twilight_gpu: gpuObject, twilight_platform: platformObject, twilight_vk_hooks: hookObject });

  const exports = { ...instance.exports };
  const blocking = new Set();
  for (const c of COMMANDS) {
    if (!c.blocking || typeof exports[c.name] !== 'function') continue;
    blocking.add(c.name);
    if (jspi) exports[c.name] = WebAssembly.promising(exports[c.name]);
  }
  // Every Vulkan command but the recording ones (vkCmd*) may wait for the GPU (vulkan.mjs).
  // Each runs in a "blocking allowed" scope (twilight_blocking_begin / _end), as every Vulkan command may over Dawn.
  const x = instance.exports;
  for (const name of Object.keys(exports)) {
    if (!/^vk[A-Z]/.test(name) || isRecording(name) || typeof exports[name] !== 'function') continue;
    blocking.add(name);
    if (!jspi) continue;
    const raw = WebAssembly.promising(exports[name]);
    exports[name] = async (...args) => {
      x.twilight_blocking_begin();
      try { return await raw(...args); } finally { x.twilight_blocking_end(); }
    };
  }
  // Not a GL command, but it waits for the GPU as the blocking commands do (gl.readSurfacePixels).
  if (jspi && typeof exports.twilight_read_surface === 'function') exports.twilight_read_surface = WebAssembly.promising(exports.twilight_read_surface);
  // Before anything else is allocated: the block's address is the same in every page.
  const reserved = reserve ? instance.exports.twilight_alloc(reserve) : undefined;
  if (instance.exports.twilight_init() !== 1) throw new Error('Twilight: twilight_init failed');
  // Awaits a GPU future (a deferred readback's mapAsync) without suspending wasm: 0 completed, 3 device lost.
  const waitFuture = (future) => waitAsync(future, Infinity);
  // The module's function table (exported and growable): a C program that runs in this memory imports it, so that the
  // function pointers vkGetInstanceProcAddr returns are entries of its own table too (`programTable`).
  const table = instance.exports.__indirect_function_table ?? null;
  return { instance, exports, device, adapter, jspi, blocking, waitFuture, reserved, table,
    setReadClientMemory(callback) { currentReadClientMemory = callback; },
    /**
     * The page implements the Vulkan command `name` (one of the window system's: vkCreateInstance,
     * vkEnumerateInstanceExtensionProperties, vkCreateCanvasSurfaceTWILIGHT, the surface queries, the swapchain commands,
     * vkQueuePresentKHR) with `f` (C arguments, may return a Promise; null: no longer): vkGetInstanceProcAddr and
     * vkGetDeviceProcAddr then return an entry point that calls `f`, as the program's import of that name does.
     * Returns false when the command is not one the page can implement.
     */
    hookVulkan(name, f) {
      if (typeof instance.exports.twilight_vk_hook !== 'function' || !(name in hookObject)) return false;
      const bytes = new TextEncoder().encode(name);
      const p = instance.exports.twilight_alloc(bytes.length);
      new Uint8Array(instance.exports.memory.buffer, p, bytes.length).set(bytes);
      const ok = instance.exports.twilight_vk_hook(p, bytes.length, f ? 1 : 0) === 1;
      instance.exports.twilight_free(p, bytes.length);
      if (ok && f) hooks.set(name, f);
      else hooks.delete(name);
      return ok;
    },
    /**
     * Prepares the function table for a C program (wasm bytes) that runs in this module's memory and imports the table
     * (linked with `--import-table --table-base=${PROGRAM_TABLE_BASE}`): grows it to what the program declares and returns
     * the table, for its import `env.__indirect_function_table`. A program that does not import the table gets null.
     */
    programTable(bytes) {
      const min = tableImportMinimum(bytes);
      if (min === null) return null;
      if (!table) throw new Error('Twilight: this platform_web.wasm does not export its function table (rebuild it)');
      if (table.length > PROGRAM_TABLE_BASE) throw new Error(`Twilight: the module's function table (${table.length}) reaches into the programs' part (${PROGRAM_TABLE_BASE})`);
      if (min < PROGRAM_TABLE_BASE) throw new Error(`Twilight: the program's table must start at ${PROGRAM_TABLE_BASE} (link it with --table-base=${PROGRAM_TABLE_BASE}); it asks for ${min} entries`);
      if (table.length < min) table.grow(min - table.length);
      return table;
    },
    /**
     * Runs a C program's calls in one "blocking allowed" scope: the program calls the module's entry points directly
     * (through its imports and through function pointers) inside its WebAssembly.promising entry, and a wait for the GPU
     * suspends its stack. Returns the function that ends the scope.
     */
    beginProgram() {
      instance.exports.twilight_blocking_begin();
      let open = true;
      return () => { if (open) { open = false; instance.exports.twilight_blocking_end(); } };
    },
    current: 0, pending: false };
}
