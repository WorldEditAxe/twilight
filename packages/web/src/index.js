// @worldeditaxe/twilight-web: OpenGL 4.6, OpenGL ES 3.2 and Vulkan in the browser, over WebGPU (Twilight's platform-web).
// A thin layer over the runtime in ./platform-web and ./gpu-web: the wasm defaults to the one in this package.
import { loadTwilight as loadRaw, hasJspi, WANTED_FEATURES, PROGRAM_TABLE_BASE } from './platform-web/js/loader.mjs';
import { createGLSync as createGLSyncRaw, GLError } from './platform-web/js/facade.mjs';
import { createVulkan } from './platform-web/js/vulkan.mjs';
import { trackDefaultFramebuffers } from './gpu-present.js';
import { attachCanvas, framebuffersOf, ownView, fitSize } from './canvas.js';
import { vulkanSupport } from './support.js';
import * as GL_ENUMS from './gl-enums.js';

/** The GL_* constants, on every context too (gl.GL_ARRAY_BUFFER): code ported from C or the playground's JS works as is. */
export * from './gl-enums.js';
const ENUMS = Object.freeze({ ...GL_ENUMS });

/** URL of the platform_web.wasm shipped in this package. */
export const wasmUrl = new URL('./platform_web.wasm', import.meta.url);

/**
 * Where the wasm is fetched from by default. Bundlers turn `new URL('./platform_web.wasm', import.meta.url)` into an
 * emitted asset (Vite's build, webpack 5, Rollup with its URL plugin). Vite's dev server serves dependencies from a
 * pre-bundle in node_modules/.vite/deps, next to which the wasm is not: there the package's own file is used.
 */
export function defaultWasmUrl(file = 'platform_web.wasm') {
  const here = import.meta.url;
  if (/\/node_modules\/\.vite\/deps(_[^/]*)?\//.test(here)) return new URL(`/node_modules/@worldeditaxe/twilight-web/dist/${file}`, here);
  return file === 'platform_web.wasm' ? wasmUrl : new URL(`./${file}`, here);
}

/**
 * Loads the module. Also starts tracking the textures Twilight creates on its device (default framebuffers, swapchain
 * images): what a canvas-bound context or a canvas surface shows.
 */
export async function loadTwilight(opts = {}) {
  const loaded = await loadRaw({ ...opts, wasm: opts.wasm ?? defaultWasmUrl() });
  if (opts.trackFramebuffers !== false && typeof loaded.device?.createTexture === 'function') loaded.framebuffers = trackDefaultFramebuffers(loaded.device);
  return loaded;
}

/** Frees a module: its GPU device and everything made on it (contexts, Vulkan objects). */
export function unloadTwilight(loaded) {
  loaded.device?.destroy?.();
}

let warned = new Set();
const deprecated = (what) => { if (!warned.has(what)) { warned.add(what); console.warn(`@worldeditaxe/twilight-web: ${what} is deprecated (0.4)`); } };

/** The GL options as the runtime takes them: `profile: 'es'` means an OpenGL ES context (api 'gles', version 3.2 by default). */
function glOptions(opts) {
  if (opts.profile !== 'es') return opts;
  return { ...opts, api: opts.api ?? 'gles', version: opts.version ?? [3, 2] };
}

/** gl.GL_* through the prototype: one shared object, nothing copied per context. */
function withEnums(gl) {
  if (Object.getPrototypeOf(gl) === Object.prototype) Object.setPrototypeOf(gl, ENUMS);
  return gl;
}

export async function createGL(opts = {}, loaded) {
  const own = !loaded;
  loaded ??= await loadTwilight({ wasm: opts.wasm, jspi: opts.jspi, gpu: opts.gpu, device: opts.device, readClientMemory: opts.readClientMemory });
  let gl;
  try { gl = createGLSync(opts, loaded); } catch (e) { if (own) unloadTwilight(loaded); throw e; }
  if (own) {
    // A module this call loaded is this context's own (eglTerminate with the display): destroy() frees it too.
    const destroy = gl.destroy;
    gl.destroy = () => { destroy(); unloadTwilight(loaded); };
  }
  return gl;
}

/**
 * createGL on a loaded module, without a Promise. With `canvas`, the context's default framebuffer is the canvas's, as
 * an EGL window surface is a window's: it has the canvas's size and follows it, and `gl.swapBuffers()` shows what was
 * drawn (eglSwapBuffers; the contents are preserved). Like EGL (and WebGL) the drawable's size is read lazily: when the
 * frame starts (the first glViewport, glClear or glBindFramebuffer after a swap) and at swapBuffers, a canvas whose
 * width / height changed gets a default framebuffer of its new size.
 */
export function createGLSync(opts = {}, loaded) {
  const { canvas: target, canvasOptions, ...rest } = opts;
  if (!target) {
    const gl = withEnums(createGLSyncRaw(glOptions(rest), loaded));
    gl.view = null;
    gl.present = () => { throw new Error('Twilight: this context has no canvas (createGL({ canvas }), or presentToCanvas)'); };
    return gl;
  }
  // (0.3: a CanvasView from attachCanvas, deprecated.)
  const isView = typeof target.present === 'function' && 'presenter' in target;
  if (isView || canvasOptions) deprecated(isView ? 'createGL({ canvas: view })' : 'createGL({ canvasOptions })');
  const canvas = isView ? target.canvas : target;
  const view = isView ? target : attachCanvas(loaded, canvas, { ...canvasOptions, vulkan: false });
  const framebuffers = framebuffersOf(loaded);
  if (rest.width !== undefined || rest.height !== undefined) {
    // (A size given with a canvas sizes the canvas: the drawable's size is the canvas's.)
    canvas.width = rest.width ?? canvas.width;
    canvas.height = rest.height ?? canvas.height;
  }
  const width = canvas.width, height = canvas.height;
  // The default framebuffer textures made while the context is created or resized belong to this canvas.
  const owned = (fn) => { framebuffers.setOwner(view); try { return fn(); } finally { framebuffers.setOwner(null); } };
  let gl;
  try {
    gl = withEnums(owned(() => createGLSyncRaw(glOptions({ ...rest, width, height }), loaded)));
  } catch (e) {
    if (!isView) view.destroy();
    throw e;
  }
  ownView(view);
  const resize = gl.resize;
  let size = [width, height];
  gl.resize = (w, h) => { owned(() => resize(w, h)); size = [w, h]; };
  const sync = () => { if (canvas.width !== size[0] || canvas.height !== size[1]) gl.resize(canvas.width, canvas.height); };
  // The drawable's size, resolved when a frame starts: the first of these calls after a swap (or creation) checks it.
  let check = false;
  for (const name of ['glViewport', 'glClear', 'glBindFramebuffer']) {
    const f = gl[name];
    gl[name] = (...args) => { if (check) { check = false; sync(); } return f(...args); };
  }
  const device = loaded.device;
  let previous = Promise.resolve();
  const swap = gl.swapBuffers;
  /**
   * eglSwapBuffers: submits the frame and shows it in the canvas. In addition to EGL, it returns a Promise that resolves
   * when the GPU has finished the frame before this one: awaiting it (optional) keeps the CPU at most a frame ahead, as
   * a blocking swap with a swap interval does in C.
   */
  gl.swapBuffers = (exchange = false) => {
    swap(exchange);
    view.present();
    sync();
    check = true;
    const done = previous;
    previous = typeof device?.queue?.onSubmittedWorkDone === 'function' ? device.queue.onSubmittedWorkDone() : Promise.resolve();
    return done.then(() => {});
  };
  /** @deprecated 0.4: gl.swapBuffers(). */
  gl.present = () => {
    deprecated('gl.present()');
    gl.glFlush();
    const shown = view.present();
    sync();
    check = true;
    return shown;
  };
  Object.defineProperty(gl, 'view', { configurable: true, get() { deprecated('gl.view'); return view; } });
  const destroy = gl.destroy;
  gl.destroy = () => {
    destroy();
    if (!isView) view.destroy();
  };
  return gl;
}

/** Copies the context's draw framebuffer (or `surface`) into a 2D canvas: `readSurfacePixels`, BGRA to RGBA, `putImageData`.
 *  The fallback presenter (no WebGPU canvas needed); attachCanvas / createGL({ canvas }) draw on the GPU instead. */
export async function presentToCanvas(gl, canvas, { surface = null, front = false } = {}) {
  const { width, height, data } = await gl.readSurfacePixels(surface, front);
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  for (let i = 0; i < data.length; i += 4) { const b = data[i]; data[i] = data[i + 2]; data[i + 2] = b; }
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Twilight: the canvas has no 2d context');
  ctx.putImageData(new ImageData(new Uint8ClampedArray(data.buffer, data.byteOffset, data.length), width, height), 0, 0);
  return { width, height };
}

/** @deprecated 0.4: GL contexts made with { canvas } and Vulkan canvas surfaces present by themselves. */
function attachCanvasDeprecated(loaded, canvas, options) {
  deprecated('attachCanvas()');
  return attachCanvas(loaded, canvas, options);
}

export { createVulkan, hasJspi, WANTED_FEATURES, PROGRAM_TABLE_BASE, GLError, attachCanvasDeprecated as attachCanvas, fitSize, vulkanSupport };
