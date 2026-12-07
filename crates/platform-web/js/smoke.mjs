// Smoke test of the browser build under Node (Dawn through the `webgpu` npm package as navigator.gpu).
//   node smoke.mjs <platform_web.wasm> [--no-jspi]
// Prints one line per check; exits non-zero when one fails. With `--no-jspi` the loader is forced off JSPI:
// readbacks work all the same (deferred completion), only commands that must block would fail.
import { create, globals } from 'webgpu';
import { loadTwilight } from './loader.mjs';
import { createGL } from './facade.mjs';

Object.assign(globalThis, globals);

const GL_COLOR_BUFFER_BIT = 0x4000, GL_RGBA = 0x1908, GL_UNSIGNED_BYTE = 0x1401, GL_SCISSOR_TEST = 0xc11;
const GL_VENDOR = 0x1f00, GL_VERSION = 0x1f02, GL_VIEWPORT = 0xba2, GL_ARRAY_BUFFER = 0x8892;
const GL_INVALID_OPERATION = 0x502;

const wasm = process.argv[2];
if (!wasm) { console.error('usage: smoke.mjs <platform_web.wasm> [--no-jspi]'); process.exit(2); }
const forceNoJspi = process.argv.includes('--no-jspi');

let failures = 0;
const check = (name, ok, detail = '') => {
  if (!ok) failures++;
  console.log(`${ok ? 'PASS' : 'FAIL'} ${name}${detail ? ` (${detail})` : ''}`);
};
const hex = (n) => `0x${n.toString(16)}`;

// Dawn's Node bindings segfault when the instance or adapter is collected: keep both for the whole run.
const instance = create([]);
const adapter = await instance.requestAdapter();
globalThis.__keepAlive = [instance, adapter];

const loaded = await loadTwilight({ wasm, gpu: instance, jspi: !forceNoJspi });
const jspi = loaded.jspi;
console.log(`# JSPI: ${jspi ? 'on' : 'off'} (WebAssembly.Suspending is ${typeof WebAssembly.Suspending}; forced off: ${forceNoJspi})`);
console.log(`# wasm exports: ${Object.keys(loaded.exports).filter((n) => n.startsWith('gl')).length} gl* entry points, ${loaded.blocking.size} blocking`);
const gl = await createGL({ width: 16, height: 16 }, loaded);

check('glGetError() == 0 at start', gl.glGetError() === 0);
check('GL_VENDOR is Twilight', gl.glGetString(GL_VENDOR) === 'Twilight', gl.glGetString(GL_VENDOR));
const version = gl.glGetString(GL_VERSION);
check('GL_VERSION starts with 4.6.0 Core Profile', version?.startsWith('4.6.0 Core Profile'), version);
check('glGetIntegerv(GL_VIEWPORT) == [0,0,16,16]', JSON.stringify(gl.glGetIntegerv(GL_VIEWPORT)) === '[0,0,16,16]',
  JSON.stringify(gl.glGetIntegerv(GL_VIEWPORT)));

gl.glClearColor(0.25, 0.5, 0.75, 1);
gl.glClear(GL_COLOR_BUFFER_BIT);
check('glGetError() == 0 after glClear', gl.glGetError() === 0);

const out = new Uint8Array(16 * 16 * 4);
{
  // Readbacks complete asynchronously (deferred completion), with and without JSPI: the call validates and
  // records errors at once, other GL calls are allowed meanwhile, the data arrives when the Promise resolves.
  const p = gl.glReadPixels(0, 0, 16, 16, GL_RGBA, GL_UNSIGNED_BYTE, out);
  check('glReadPixels returns a Promise', p instanceof Promise);
  let threw = null;
  let err = -1;
  try { err = gl.glGetError(); } catch (e) { threw = e.message; }
  check('glGetError() right after the un-awaited glReadPixels works', threw === null && err === 0, threw ?? hex(err));
  await p;
  const near = (a, b) => Math.abs(a - b) <= 1;
  let bad = 0;
  for (let i = 0; i < 256; i++) {
    if (!(near(out[i * 4], 64) && near(out[i * 4 + 1], 128) && near(out[i * 4 + 2], 191) && near(out[i * 4 + 3], 255))) bad++;
  }
  check('cleared framebuffer is [64,128,191,255] everywhere', bad === 0, `${bad} bad pixels, first [${out.slice(0, 4)}]`);

  // Two reads in flight, a draw-state change between them: each gets its own snapshot.
  const first = new Uint8Array(4);
  const second = new Uint8Array(4);
  const p1 = gl.glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, first);
  gl.glClearColor(0, 1, 0, 1);
  gl.glClear(GL_COLOR_BUFFER_BIT);
  const p2 = gl.glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, second);
  await Promise.all([p1, p2]);
  check('overlapping reads see the framebuffer as of their call',
    Math.abs(first[0] - 64) <= 1 && Math.abs(first[1] - 128) <= 1 && second[0] === 0 && second[1] === 255, `[${first}] [${second}]`);

  gl.glEnable(GL_SCISSOR_TEST);
  gl.glScissor(0, 0, 8, 8);
  gl.glClearColor(0.25, 0.5, 0.75, 1);
  gl.glClear(GL_COLOR_BUFFER_BIT);
  gl.glClearColor(1, 0, 0, 1);
  gl.glClear(GL_COLOR_BUFFER_BIT);
  gl.glDisable(GL_SCISSOR_TEST);
  await gl.glReadPixels(0, 0, 16, 16, GL_RGBA, GL_UNSIGNED_BYTE, out);
  bad = 0;
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 16; x++) {
      const o = (y * 16 + x) * 4;
      const want = x < 8 && y < 8 ? [255, 0, 0, 255] : [0, 255, 0, 255];
      for (let c = 0; c < 4; c++) if (Math.abs(out[o + c] - want[c]) > 1) { bad++; break; }
    }
  }
  check('scissored clear: bottom-left 8x8 red, rest unchanged', bad === 0, `${bad} bad pixels`);
  check('glGetError() == 0 after glReadPixels', gl.glGetError() === 0);
  const bd = gl.glReadPixels(0, 0, 1, 1, 0xffff, GL_UNSIGNED_BYTE, new Uint8Array(4));
  check('an invalid read records its error synchronously', gl.glGetError() === 0x500);
  await bd;
}

// A command the engine does not implement (SGIX_tag_sample_buffer).
gl.glTagSampleBufferSGIX();
const e = gl.glGetError();
check('unimplemented glTagSampleBufferSGIX -> GL_INVALID_OPERATION', e === GL_INVALID_OPERATION, hex(e));
check('unimplementedCalls() lists glTagSampleBufferSGIX', gl.unimplementedCalls().glTagSampleBufferSGIX >= 1, JSON.stringify(gl.unimplementedCalls()));
// A pointer-argument command is marshalled and reaches the engine (here: not implemented -> GL_INVALID_OPERATION).
gl.glBufferData(GL_ARRAY_BUFFER, new Uint8Array(4), 0x88e4);
const be = gl.glGetError();
check('pointer-argument command reaches the engine', be === GL_INVALID_OPERATION || be === 0, hex(be));
check('glGenBuffers(2) returns an array of 2', Array.isArray(gl.glGenBuffers(2)) && gl.glGenBuffers(2).length === 2);
gl.glGetError();

const f = gl.glFinish();
check('glFinish returns a Promise', f instanceof Promise);
// glFinish is deferred (no JSPI, no pending guard): another call before the await works.
let threw = null;
try { gl.glGetError(); } catch (e2) { threw = e2.message; }
check('a call while glFinish is un-awaited does not throw', threw === null, threw ?? '');
await f;
const fe = gl.glGetError();
check('glFinish completes with no error', fe === 0, hex(fe));

gl.destroy();
console.log(failures ? `FAILED: ${failures} check(s)` : 'ALL CHECKS PASSED');
process.exit(failures ? 1 : 0);
