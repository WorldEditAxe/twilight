// The page of the demo: loads Twilight's WebAssembly build, makes its WebGL 2 context, and starts the Emscripten program
// (app.c, built by build.sh as app.mjs + app.wasm) on it.
import { loadTwilight } from '../../crates/platform-web/js/loader.mjs';
import { createTwilightWebGL2, presentToCanvas } from './twilight-webgl2.mjs';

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

/** For tests and the console: the Emscripten module, the WebGL object and the frame counters. */
const demo = { module: null, webgl: null, presented: 0, error: null };
window.demo = demo;

async function main() {
  if (!navigator.gpu) throw new Error('This browser has no WebGPU (navigator.gpu): Twilight renders through WebGPU.');
  statusEl.textContent = 'Loading Twilight…';
  const loaded = await loadTwilight({ wasm: new URL('./platform_web.wasm', import.meta.url).href });
  demo.webgl = await createTwilightWebGL2(canvas, loaded, { depth: true, alpha: false });

  statusEl.textContent = 'Starting the program…';
  const { default: createApp } = await import('./app.mjs');
  // The program asks Emscripten for a WebGL 2 context on #canvas: Emscripten's GL library finds ours here instead of
  // calling canvas.getContext('webgl2').
  demo.module = await createApp({
    canvas,
    preinitializedWebGLContext: demo.webgl,
    print: (text) => log(text),
    printErr: (text) => log(text, 'error'),
  });

  // Presentation: Twilight's default framebuffer is read back into the canvas (a 2D context) once per animation frame.
  let busy = false;
  let last = performance.now(), count = 0;
  const tick = () => {
    requestAnimationFrame(tick);
    if (busy) return;
    busy = true;
    presentToCanvas(demo.webgl).then(() => {
      demo.presented++;
      count++;
      const now = performance.now();
      if (now - last >= 1000) {
        fpsEl.textContent = `${Math.round((count * 1000) / (now - last))} fps (${canvas.width}×${canvas.height})`;
        last = now;
        count = 0;
      }
    }, (e) => { demo.error = e.message; log(`presenting: ${e.message}`, 'error'); }).finally(() => { busy = false; });
  };
  requestAnimationFrame(tick);
  statusEl.textContent = 'Running';
}

main().catch((e) => {
  demo.error = e.message;
  statusEl.textContent = 'Failed';
  log(e.stack || e.message, 'error');
});
