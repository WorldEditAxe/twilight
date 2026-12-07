// The page of the demo: loads Twilight, makes an OpenGL 4.6 core context on the canvas, and starts the Emscripten
// program (app.c, built by build.sh as app.mjs + app.wasm) in Twilight's memory, calling Twilight's GL directly.
import { loadTwilight, createGLSync, hasJspi } from './twilight-web/index.js';

const canvas = document.getElementById('canvas');
const statusEl = document.getElementById('status');
const fpsEl = document.getElementById('fps');
const logEl = document.getElementById('log');

function log(text, kind = 'info') {
  const line = document.createElement('div');
  if (kind === 'error') line.className = 'error';
  line.textContent = text;
  logEl.append(line);
  logEl.scrollTop = logEl.scrollHeight;
}

/** For tests and the console: the Emscripten module, the GL context and the frame counters. */
const demo = { module: null, gl: null, presented: 0, error: null };
window.demo = demo;

function fail(message) {
  demo.error ??= message;
  statusEl.textContent = 'Failed';
  log(message, 'error');
}

/** The canvas's size in device pixels (its CSS size times the pixel ratio, at most 1920x1200 worth of pixels). */
function fitCanvas() {
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(canvas.clientWidth * ratio));
  const h = Math.max(1, Math.round(canvas.clientHeight * ratio));
  const scale = Math.min(1, Math.sqrt((1920 * 1200) / (w * h)));
  return [Math.round(w * scale), Math.round(h * scale)];
}

async function main() {
  if (!navigator.gpu) throw new Error('This browser has no WebGPU (navigator.gpu): Twilight renders through WebGPU.');
  if (!hasJspi()) throw new Error('This browser has no JavaScript Promise Integration (WebAssembly.Suspending): the program waits for the GPU and for the next frame through it.');
  const app = await (await fetch(new URL('./app.json', import.meta.url))).json();

  statusEl.textContent = 'Loading Twilight…';
  const [loaded, module] = await Promise.all([
    loadTwilight({ reserve: app.region + 16 }),
    WebAssembly.compileStreaming(fetch(new URL('./app.wasm', import.meta.url))),
  ]);
  const x = loaded.instance.exports;
  const memory = x.memory;
  // The program was linked for the block's address (build.sh: REGION_BASE): check it before anything is written there.
  const base = ((loaded.reserved ?? 0) + 15) & ~15;
  if (base !== app.regionBase) throw new Error(`Twilight reserved the program's memory at ${base}, but app.wasm was linked for ${app.regionBase} (rebuild it with REGION_BASE=${base})`);
  if (memory.buffer.byteLength < app.initialMemory) memory.grow(Math.ceil((app.initialMemory - memory.buffer.byteLength) / 65536));
  // Data segments fill the block as the module is instantiated; the rest (bss, stack) must be zero.
  new Uint8Array(memory.buffer, base, app.region).fill(0);

  [canvas.width, canvas.height] = fitCanvas();
  const gl = createGLSync({ canvas, profile: 'core', version: [4, 6], depth: true, stencil: false, alpha: false }, loaded);
  gl.resize(canvas.width, canvas.height);
  demo.gl = gl;

  let count = 0, last = performance.now();
  const nextFrame = () => new Promise((resolve) => requestAnimationFrame(() => {
    const [w, h] = fitCanvas();
    if (w !== canvas.width || h !== canvas.height) {
      canvas.width = w;
      canvas.height = h;
      gl.resize(w, h);
    }
    count++;
    const now = performance.now();
    if (now - last >= 1000) {
      fpsEl.textContent = `${Math.round((count * 1000) / (now - last))} fps (${canvas.width}×${canvas.height})`;
      last = now;
      count = 0;
    }
    resolve();
  }));
  // The page's imports of the program (twilight-pre.js adds Twilight's GL exports to them).
  const page = {
    // The frame goes to the canvas (a WebGPU swap chain); the program goes on at the next animation frame.
    twilight_swap_and_wait: new WebAssembly.Suspending(async () => {
      if (!demo.presented && !demo.error) statusEl.textContent = 'Running';
      gl.swapBuffers().then(() => { demo.presented++; }, (e) => fail(`presenting: ${e.message}`));
      await nextFrame();
    }),
    twilight_canvas_size(pw, ph) {
      const dv = new DataView(memory.buffer);
      dv.setInt32(pw, canvas.width, true);
      dv.setInt32(ph, canvas.height, true);
    },
  };

  statusEl.textContent = 'Starting the program…';
  // The program's GL calls may wait for the GPU: they run in one "blocking allowed" scope, under main's
  // WebAssembly.promising (-sJSPI), for as long as it runs.
  const endProgram = loaded.beginProgram();
  const { default: createApp } = await import('./app.mjs');
  // The options object becomes the module (Module._frame_count ...). createApp's promise settles only when main
  // returns, and main loops for as long as the page is open: it is not awaited.
  const options = {
    canvas,
    wasmMemory: memory,
    twilight: { exports: x, module, page },
    print: (text) => log(text),
    printErr: (text) => log(text, 'error'),
    onExit: (code) => { endProgram(); if (code) fail(`the program exited with status ${code}`); },
    onAbort: (what) => { endProgram(); fail(`the program stopped: ${what}`); },
  };
  demo.module = options;
  createApp(options).catch((e) => { endProgram(); fail(`the program stopped: ${e.stack || e.message || e}`); });
}

main().catch((e) => fail(e.stack || e.message));
