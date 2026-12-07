// @worldeditaxe/twilight-web/stage: the life of a GL or Vulkan program on a canvas, without UI. Optional: built on the
// public API (loadTwilight, attachCanvas), so it doubles as an example of it.
//
//   const runner = run(canvas, glStage({ profile: 'es' }, setup), { onState: (s) => show(s), maxPixels: 2e6 });
//   ...
//   runner.destroy();
//
// run() starts when the canvas first scrolls into view, follows its CSS size (times devicePixelRatio, within a pixel
// budget), pauses while it is offscreen or the tab is hidden, and reports its state: unsupported (no WebGPU; a Vulkan stage the module cannot run),
// loading (with the wasm download's progress), running, error. A stage is `(ctx) => Promise<Stage>`; glStage
// (@worldeditaxe/twilight-web/gl-utils) and vkStage (@worldeditaxe/twilight-web/vk) make them for GL and Vulkan scenes.
// Each runner loads its own module and GPUDevice (the wasm download is shared by the HTTP cache), so destroying one
// gives back all of its GPU memory.
import { loadTwilight, unloadTwilight, defaultWasmUrl, type Loaded, type LoadOptions } from './index.js';
import { vulkanSupport } from './support.js';
import { fitSize } from './canvas.js';
import { Orbit, type OrbitOptions } from './orbit.js';

export { Orbit, type OrbitOptions };

export interface StageContext {
  canvas: HTMLCanvasElement;
  loaded: Loaded;
  /** The canvas's drawing-buffer size in device pixels at creation (Stage.resize tells of changes; the runner sets
   *  canvas.width / height, which a canvas-bound GL context and a canvas surface follow). */
  width: number;
  height: number;
  /** Reports a loading step ("Compiling shaders"). */
  status(text: string): void;
  /** An orbit camera on the canvas, removed with the stage. */
  orbit(options?: OrbitOptions): Orbit;
  /** Runs `fn` when the stage goes. */
  onCleanup(fn: () => void): void;
}

export interface Stage {
  /** Draws and presents one frame; `time` (s) only advances while the stage runs. */
  frame(time: number, dt: number): void | Promise<void>;
  /** The canvas's drawing buffer changed size. */
  resize?(width: number, height: number): void | Promise<void>;
  destroy?(): void | Promise<void>;
  /** One line about the context (the GL version, the Vulkan device). */
  info?(): string;
}

export type StartStage = (ctx: StageContext) => Promise<Stage>;

export type StageState =
  | { kind: 'idle' }
  | { kind: 'unsupported'; message: string }
  /** (0.2; no longer reported: Vulkan runs without JSPI, see vulkanSupport) */
  | { kind: 'nojspi'; message: string }
  | { kind: 'loading'; message: string; progress?: number }
  | { kind: 'running'; info: string }
  | { kind: 'error'; message: string };

export interface RunnerOptions {
  /** Vulkan stages: report 'unsupported' when the module cannot run Vulkan here (vulkanSupport). */
  requiresVulkan?: boolean;
  /** @deprecated 0.2: the same as requiresVulkan (Vulkan no longer needs JSPI). */
  requiresJspi?: boolean;
  /** Most device pixels for the drawing buffer (default 1.6 M). */
  maxPixels?: number;
  /** Highest devicePixelRatio used (default 2). */
  maxDpr?: number;
  /** The wasm's URL (default: defaultWasmUrl(), which works with bundlers and Vite's dev server). */
  wasm?: string | URL;
  /** More loadTwilight options. */
  load?: Omit<LoadOptions, 'wasm'>;
  onState?(state: StageState): void;
  onFps?(fps: number): void;
}

const errorText = (e: unknown) => (e instanceof Error ? e.message : String(e));
export const hasWebGPU = (): boolean => typeof navigator !== 'undefined' && 'gpu' in navigator;

/** The wasm's bytes, reporting the download's progress (0..1, when the server gives its length). */
export async function fetchWasm(url: string | URL, onProgress?: (fraction: number) => void): Promise<ArrayBuffer> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Twilight: ${url} gave HTTP ${response.status}`);
  const total = Number(response.headers.get('content-length')) || 0;
  if (!response.body || !total || !onProgress) return response.arrayBuffer();
  const bytes = new Uint8Array(total);
  const reader = response.body.getReader();
  let at = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (at + value.length > bytes.length) return concat([bytes.subarray(0, at), value, ...(await rest(reader))]);   // longer than said
    bytes.set(value, at);
    at += value.length;
    onProgress(Math.min(1, at / total));
  }
  return bytes.buffer.slice(0, at);
}
function concat(chunks: Uint8Array[]): ArrayBuffer {
  const out = new Uint8Array(chunks.reduce((n, c) => n + c.length, 0));
  let at = 0;
  for (const c of chunks) { out.set(c, at); at += c.length; }
  return out.buffer;
}
async function rest(reader: ReadableStreamDefaultReader<Uint8Array>): Promise<Uint8Array[]> {
  const chunks: Uint8Array[] = [];
  for (;;) { const { done, value } = await reader.read(); if (done) return chunks; chunks.push(value); }
}

export class StageRunner {
  state: StageState = { kind: 'idle' };
  #canvas: HTMLCanvasElement;
  #start: StartStage;
  #opts: RunnerOptions;
  #loaded: Loaded | null = null;
  #stage: Stage | null = null;
  #cleanups: (() => void)[] = [];
  #run = 0;
  #visible = true;
  #raf = 0;
  #frame: Promise<void> | null = null;
  #time = 0;
  #last = 0;
  #css: [number, number] = [0, 0];
  #size: [number, number] = [0, 0];
  #pendingSize: [number, number] | null = null;
  #fps = { frames: 0, since: 0 };
  #onVisibility = () => this.#schedule();

  constructor(canvas: HTMLCanvasElement, start: StartStage, options: RunnerOptions = {}) {
    this.#canvas = canvas;
    this.#start = start;
    this.#opts = options;
    document.addEventListener('visibilitychange', this.#onVisibility);
  }

  #set(state: StageState) {
    this.state = state;
    this.#opts.onState?.(state);
  }

  #bufferSize(css: [number, number]): [number, number] {
    return fitSize(css[0], css[1], { maxPixels: this.#opts.maxPixels ?? 1.6e6, maxDpr: this.#opts.maxDpr ?? 2 });
  }

  /** The canvas's CSS size changed: the drawing buffer follows before the next frame. */
  resize(cssWidth: number, cssHeight: number) {
    this.#css = [cssWidth, cssHeight];
    const next = this.#bufferSize(this.#css);
    if (next[0] !== this.#size[0] || next[1] !== this.#size[1]) this.#pendingSize = next;
  }

  setVisible(visible: boolean) {
    this.#visible = visible;
    this.#schedule();
  }

  async start(): Promise<void> {
    if (this.state.kind === 'loading' || this.state.kind === 'running') return;
    await this.#teardown();
    const run = ++this.#run;
    if (!hasWebGPU()) return this.#set({ kind: 'unsupported', message: 'This browser has no WebGPU. Twilight needs it: try a recent Chrome, Edge or Safari 26.' });
    const loading = 'Loading Twilight: 15 MB of WebAssembly';
    this.#set({ kind: 'loading', message: loading, progress: 0 });
    try {
      const wasm = await fetchWasm(this.#opts.wasm ?? defaultWasmUrl(), (progress) => run === this.#run && this.#set({ kind: 'loading', message: loading, progress }));
      const loaded = await loadTwilight({ ...this.#opts.load, wasm });
      const device = loaded.device as GPUDevice;
      if (run !== this.#run) return void device.destroy();
      this.#loaded = loaded;
      const support = vulkanSupport(loaded);
      if ((this.#opts.requiresVulkan || this.#opts.requiresJspi) && !support.ok) {
        this.#run++;
        await this.#teardown();
        return this.#set({ kind: 'unsupported', message: `${support.reason}. Try Chrome or Edge 137 or newer.` });
      }
      device.lost.then((info) => { if (run === this.#run && info.reason !== 'destroyed') this.#fail(run, `WebGPU device lost: ${info.message}`); });
      device.addEventListener('uncapturederror', (e) => console.warn('[twilight] WebGPU error:', (e as GPUUncapturedErrorEvent).error.message));
      if (!this.#css[0]) this.#css = [this.#canvas.clientWidth || 640, this.#canvas.clientHeight || 400];
      this.#size = this.#bufferSize(this.#css);
      this.#pendingSize = null;
      [this.#canvas.width, this.#canvas.height] = this.#size;
      this.#set({ kind: 'loading', message: 'Compiling shaders' });
      const stage = await this.#start({
        canvas: this.#canvas, loaded,
        width: this.#size[0], height: this.#size[1],
        status: (message) => run === this.#run && this.#set({ kind: 'loading', message }),
        orbit: (o) => { const orbit = new Orbit(this.#canvas, o); this.#cleanups.push(() => orbit.destroy()); return orbit; },
        onCleanup: (fn) => this.#cleanups.push(fn),
      });
      if (run !== this.#run) return void (await stage.destroy?.());
      this.#stage = stage;
      this.#time = 0;
      this.#last = 0;
      this.#set({ kind: 'running', info: stage.info?.() ?? '' });
      this.#schedule();
    } catch (e) {
      console.error('[twilight]', e);
      this.#fail(run, errorText(e));
    }
  }

  #fail(run: number, message: string) {
    if (run !== this.#run) return;
    this.#run++;
    cancelAnimationFrame(this.#raf);
    this.#raf = 0;
    this.#set({ kind: 'error', message });
    void this.#teardown();
  }

  #schedule() {
    const go = this.#stage && this.#visible && !document.hidden && this.state.kind === 'running';
    if (go && !this.#raf && !this.#frame) {
      // #last is NOT reset here: this runs after every frame, and resetting it to "now" (after the frame's work) made the next
      // dt leave that work out, so animation ran slow and stepped unevenly. It is cleared only when the loop stops.
      this.#raf = requestAnimationFrame((now) => this.#tick(now, this.#run));
    } else if (!go) {
      if (this.#raf) cancelAnimationFrame(this.#raf);
      this.#raf = 0;
      this.#last = 0; // paused (hidden, offscreen, stopped): the first frame after resuming has dt = 0, not the pause's length
    }
  }

  #tick(now: number, run: number) {
    this.#raf = 0;
    const stage = this.#stage;
    if (!stage || run !== this.#run) return;
    // dt: between the starts of consecutive animation frames (rAF timestamps), so a frame's own work is counted.
    const dt = this.#last ? Math.min(0.1, Math.max(0, (now - this.#last) / 1000)) : 0;
    this.#last = now;
    this.#time += dt;
    this.#frame = (async () => {
      if (this.#pendingSize) {
        const [w, h] = (this.#size = this.#pendingSize);
        this.#pendingSize = null;
        this.#canvas.width = w;
        this.#canvas.height = h;
        await stage.resize?.(w, h);
      }
      await stage.frame(this.#time, dt);
    })();
    this.#frame.then(() => {
      this.#frame = null;
      if (run !== this.#run) return;
      const f = this.#fps;
      f.frames++;
      if (now - f.since > 1000) {
        this.#opts.onFps?.((f.frames * 1000) / (now - f.since));
        f.frames = 0;
        f.since = now;
      }
      this.#schedule();
    }, (e) => {
      this.#frame = null;
      console.error('[twilight]', e);
      this.#fail(run, errorText(e));
    });
  }

  async #teardown() {
    cancelAnimationFrame(this.#raf);
    this.#raf = 0;
    if (this.#frame) await this.#frame.catch(() => {});
    const stage = this.#stage, loaded = this.#loaded;
    this.#stage = this.#loaded = null;
    try { await stage?.destroy?.(); } catch (e) { console.warn('[twilight] destroying the stage:', e); }
    for (const fn of this.#cleanups.splice(0)) { try { fn(); } catch { /* already gone */ } }
    if (loaded) unloadTwilight(loaded);
  }

  /** Stops and frees everything; the runner can be started again. */
  async stop() {
    this.#run++;
    await this.#teardown();
    this.#set({ kind: 'idle' });
  }

  async destroy() {
    document.removeEventListener('visibilitychange', this.#onVisibility);
    this.#run++;
    await this.#teardown();
  }
}

export interface RunOptions extends RunnerOptions {
  /** 'visible' (default): start when the canvas first scrolls into view; 'manual': call runner.start(). */
  autostart?: 'visible' | 'manual';
}

/**
 * Runs a stage on a canvas: a StageRunner whose drawing buffer follows the canvas's CSS size and that pauses while the
 * canvas is offscreen. destroy() also stops observing.
 */
export function run(canvas: HTMLCanvasElement, start: StartStage, options: RunOptions = {}): StageRunner {
  const runner = new StageRunner(canvas, start, options);
  const ro = new ResizeObserver(([e]) => runner.resize(e.contentRect.width, e.contentRect.height));
  ro.observe(canvas);
  let started = false;
  const io = new IntersectionObserver(([e]) => {
    runner.setVisible(e.isIntersecting);
    if (e.isIntersecting && !started && options.autostart !== 'manual') { started = true; void runner.start(); }
  }, { rootMargin: '80px' });
  io.observe(canvas);
  const destroy = runner.destroy.bind(runner);
  runner.destroy = async () => { ro.disconnect(); io.disconnect(); await destroy(); };
  return runner;
}
