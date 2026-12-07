// GL worker: owns the WebGPU device and the GL contexts; executes WebGL calls in order.
// Engine: the TypeScript GL46 (default) or the Rust engine's wasm build through the JS facade (TWILIGHT_ENGINE=rust,
// TWILIGHT_WASM=<platform_web.wasm>; run-all.mjs --engine=rust --wasm=<path>).
import { parentPort, workerData } from 'node:worker_threads';
import v8 from 'node:v8';
import { create, globals } from 'webgpu';
Object.assign(globalThis, globals);
const rustEngine = process.env.TWILIGHT_ENGINE === 'rust';
const { WebGL2Adapter } = await import('./webgl2-adapter.mjs');

let GL46;
let device;
let createRustContext;
if (rustEngine) {
  const wasmPath = process.env.TWILIGHT_WASM;
  if (!wasmPath) throw new Error('TWILIGHT_ENGINE=rust needs TWILIGHT_WASM (the path of platform_web.wasm)');
  const { readFileSync } = await import('node:fs');
  const { loadTwilight } = await import('../../crates/platform-web/js/loader.mjs');
  const { createGL } = await import('../../crates/platform-web/js/facade.mjs');
  const { wrapFacade } = await import('./rust-gl.mjs');
  // Dawn's Node bindings need the GPU instance and the adapter to outlive the device: referenced globally.
  const gpu = create([]);
  const gpuAdapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (process.env.CTS_ADAPTER_INFO) console.error('adapter:', gpuAdapter.info.vendor, gpuAdapter.info.description, [...gpuAdapter.features].join(','));
  // One wasm instance (one device) per worker, one facade context per WebGL context. (The loader requests the device
  // from this gpu with the wanted features.)
  const rustLoaded = await loadTwilight({ wasm: readFileSync(wasmPath), gpu });
  device = rustLoaded.device;
  globalThis.__wgpuKeepAlive = [gpu, gpuAdapter, rustLoaded];
  createRustContext = async (w, h, attrs, limits) => {
    // profile 'es': the ES layer under a WebGL implementation (the adapter supplies the WebGL strings); every ES context
    // implements ES 3.2, a superset of WebGL 2's ES 3.0.
    const facade = await createGL({
      profile: 'es', version: [3, 2], width: w, height: h, alpha: attrs.alpha !== false, depth: attrs.depth !== false, stencil: !!attrs.stencil,
      antialias: !!attrs.antialias, limits, shadowBuffers: true, throwOnError: false, defaultVertexArray: true,
    }, rustLoaded);
    return wrapFacade(facade, { alpha: attrs.alpha !== false, maxVertexAttribs: facade.glGetInteger(0x8869) });
  };
} else {
  const { GL46: G, requestGL46Device } = await import('../../dist/index.js');
  GL46 = G;
  const gpu = create([]);
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (process.env.CTS_ADAPTER_INFO) console.error('adapter:', adapter.info.vendor, adapter.info.description, [...adapter.features].join(','));
  device = await requestGL46Device(adapter);
  globalThis.__wgpuKeepAlive = [gpu, adapter, device];
}

const errors = [];
device.addEventListener('uncapturederror', (e) => {
  errors.push(e.error.message);
  // With CTS_TRACE, WebGPU errors are logged where they surface in the call trace.
  if (traceFd !== null) fs.writeSync(traceFd, `  !! WebGPU: ${e.error.message.split('\n')[0]}\n`);
});

const ctrl = new Int32Array(workerData.sab, 0, 4);
const data = new Uint8Array(workerData.sab, 16, 64 * 1024 * 1024);
// Synchronous requests in shared memory (see GLBridge): [seq, length, batches posted before it] + call.
const REQ_OFFSET = 16 + 64 * 1024 * 1024;
const req = new Int32Array(workerData.sab, REQ_OFFSET, 4);
const reqData = new Uint8Array(workerData.sab, REQ_OFFSET + 16, 1024 * 1024);
let batchesDone = 0;
let lastReq = 0;
/** The shared-memory request, once the batches posted before it have run. */
function takeRequest() {
  const seq = Atomics.load(req, 0);
  if (seq === lastReq || Atomics.load(req, 2) > batchesDone) return null;
  lastReq = seq;
  return v8.deserialize(reqData.subarray(0, Atomics.load(req, 1)));
}
const contexts = new Map();
const queue = [];
let running = false;

function respond(value, seq) {
  let bytes;
  try {
    bytes = v8.serialize(value);
  } catch (e) {
    bytes = v8.serialize({ __err: `unserializable result: ${e.message}` });
  }
  if (bytes.length > data.length) bytes = v8.serialize({ __err: 'result too large' });
  data.set(bytes);
  Atomics.store(ctrl, 1, bytes.length);
  Atomics.store(ctrl, 2, seq);
  Atomics.notify(ctrl, 2);
}

import fs from 'node:fs';
const traceFd = process.env.CTS_TRACE ? fs.openSync(process.env.CTS_TRACE.replaceAll('%p', String(process.pid)), 'w') : null;
const traceFull = !!process.env.CTS_TRACE_FULL; // don't truncate strings/lines (full shader sources)
// CTS_SLOW=ms logs calls that take longer (stderr).
const slowMs = +(process.env.CTS_SLOW ?? 0);
async function exec(c) {
  if (traceFd !== null) fs.writeSync(traceFd, `${c.m}(${JSON.stringify(c.a, (k, v) => (ArrayBuffer.isView(v) ? `<${v.constructor.name}:${v.length}>` : typeof v === 'string' && v.length > 300 && !process.env.CTS_TRACE_FULL ? v.slice(0, 300) + '…' : v))?.slice(0, process.env.CTS_TRACE_FULL ? 1e6 : 600)})\n`);
  if (c.m === '__create') {
    const attrs = c.a[2] ?? {};
    // Cap the limits the tests allocate up to (memory), and the color attachment count (bytes-per-sample limit).
    const limits = { maxTextureDimension2D: 4096, maxTextureDimension3D: 2048, maxTextureArrayLayers: 256, maxColorAttachments: 4 };
    // The bridge implements WebGL's present-then-clear itself (WebGL2Adapter.composite).
    // Rust exposes its actual attribute limit; oversized upstream input layouts
    // are repacked by deqp-fixtures.mjs without changing reference comparisons.
    if (rustEngine) {
      const rgl = await createRustContext(c.a[0], c.a[1], attrs, limits);
      contexts.set(c.ctx, new WebGL2Adapter(rgl, attrs));
      return true;
    }
    const gl = new GL46(device, { profile: 'es', width: c.a[0], height: c.a[1], preserveDrawingBuffer: true, antialias: !!attrs.antialias, alpha: attrs.alpha !== false, depth: attrs.depth !== false, stencil: !!attrs.stencil, limits, defaultTextures: false, defaultVertexArray: true, maxVertexAttribs: 16 });
    contexts.set(c.ctx, new WebGL2Adapter(gl, attrs));
    return true;
  }
  if (c.m === '__errors') return errors.splice(0);
  if (c.m === '__barrier') return true;
  if (c.m === '__frame') {
    // Submit each frame before scheduling another. The producer must not time
    // only enqueueing draws while the worker accumulates an unbounded backlog.
    for (const ctx of contexts.values()) if (!ctx.__lost) ctx.gl.flush();
    return true;
  }
  if (c.m === '__lose') {
    const ad = contexts.get(c.ctx);
    ad.__lost = true;
    ad.__lossError = true;
    return true;
  }
  if (c.m === '__extensionError') {
    const ad = contexts.get(c.ctx);
    if (ad.__lost) (ad.__extensionErrors ??= []).push(c.a[0]);
    else ad.gl.error(c.a[0], 'WEBGL_lose_context: invalid lifecycle operation');
    return true;
  }
  if (c.m === '__invalidatedObject') {
    const ad = contexts.get(c.ctx);
    const h = ad.handle(c.a[0], -1, undefined, true);
    ad.obj(h).invalidated = true;
    return h;
  }
  if (c.m === '__destroy') {
    const context = contexts.get(c.ctx);
    if (!context) return true;
    context.gl.flush();
    await device.queue.onSubmittedWorkDone();
    context.gl.destroy();
    contexts.delete(c.ctx);
    return true;
  }
  // Before the worker is terminated: the submitted GPU work completes first (terminating with Dawn callbacks still
  // pending makes dawn.node raise a JS exception in a dying environment: a fatal napi_throw abort).
  if (c.m === '__idle') {
    for (const ctx of contexts.values()) { try { ctx.gl.flush(); } catch { /* ignore */ } }
    await device.queue.onSubmittedWorkDone();
    await new Promise((r) => setTimeout(r, 0));
    return true;
  }
  if (c.m === '__resize') {
    // WebGL 1.0 section 2.2: a drawing buffer larger than the implementation supports keeps the canvas's aspect ratio
    // within MAX_VIEWPORT_DIMS.
    const ad = contexts.get(c.ctx);
    if (ad.__lost) return;
    let [w, h] = c.a;
    const max = ad.getParameter?.(0x0D3A);
    if (max && (w > max[0] || h > max[1])) {
      const f = Math.min(max[0] / w, max[1] / h);
      w = Math.max(1, Math.floor(w * f));
      h = Math.max(1, Math.floor(h * f));
    }
    return ad.gl.resize(w, h);
  }
  const ad = contexts.get(c.ctx);
  if (ad.__lost) {
    // Current WebGL object creation is infallible, including during loss.
    // These handles own no GPU resource and remain invalid after restoration.
    const kind = ({ createBuffer: 'buffer', createTexture: 'texture', createFramebuffer: 'framebuffer', createRenderbuffer: 'renderbuffer', createShader: 'shader', createProgram: 'program', createVertexArray: 'vao', createQuery: 'query', createSampler: 'sampler', createTransformFeedback: 'xfb' })[c.m]
      ?? (c.m === 'extCall' && c.a[1] === 'createVertexArrayOES' ? 'vao' : undefined);
    if (kind) {
      const handle = ad.handle(kind, -1, undefined, true);
      ad.obj(handle).invalidated = true;
      return handle;
    }
    if (c.m === 'getError') {
      if (ad.__extensionErrors?.length) return ad.__extensionErrors.shift();
      const error = ad.__lossError ? 0x9242 : 0;
      ad.__lossError = false;
      return error;
    }
    if (c.m === 'isContextLost') return true;
    if (c.m === 'extCall' && /^is/.test(c.a[1])) return false;
    if (/^is[A-Z]/.test(c.m)) return false;
    if (c.m === 'checkFramebufferStatus') return 0x8CDD;
    if (c.m === 'getAttribLocation' || c.m === 'getFragDataLocation') return -1;
    if (c.m === 'getVertexAttribOffset') return 0;
    if (c.m === 'clientWaitSync') return 0x911D;
    if (/^(get|create)/.test(c.m) || c.m === 'extCall') return null;
    return;
  }
  // WebGL objects of another context: INVALID_OPERATION (is*: false, location queries: -1).
  if (c.a.some((a) => a && typeof a === 'object' && a.__h !== undefined && (!ad.byId.has(a.__h) || ad.obj(a)?.invalidated))) {
    if (/^is[A-Z]/.test(c.m)) return false;
    ad.gl.error(0x0502, `${c.m}: object does not belong to this context`);
    return c.m === 'getFragDataLocation' || c.m === 'getAttribLocation' ? -1 : null;
  }
  const fn = ad[c.m];
  if (typeof fn !== 'function') throw new Error(`WebGL method not implemented by the bridge: ${c.m}`);
  const t0 = slowMs ? performance.now() : 0;
  let r = fn.apply(ad, c.a);
  if (r instanceof Promise) r = await r;
  if (slowMs && performance.now() - t0 > slowMs) console.error(`[slow ${(performance.now() - t0).toFixed(0)}ms] ${c.m}(${JSON.stringify(c.a)?.slice(0, 200)})`);
  if (traceFd !== null && c.m === 'readPixels' && r?.__out) fs.writeSync(traceFd, `  -> px ${[...r.__out.slice(0, 4)]}\n`);
  if (traceFd !== null && c.m === 'getError' && r) fs.writeSync(traceFd, `  -> 0x${r.toString(16)} (${ad.lastErrorMessage})\n`);
  return r;
}

async function pump() {
  if (running) return;
  running = true;
  for (;;) {
    let batch;
    const r = takeRequest();
    if (r) batch = { calls: [r], shared: true };
    else if (queue.length) batch = queue.shift();
    else break;
    for (const c of batch.calls) {
      let result;
      try {
        result = await exec(c);
      } catch (e) {
        result = { __err: `${c.m}: ${e?.stack ?? e}` };
        if (!c.sync) errors.push(result.__err);
      }
      if (c.sync) respond(result === undefined ? null : result, c.seq);
    }
    if (!batch.shared) batchesDone++;
    else {
      // The page is blocked on synchronous calls in a row (e.g. get* + getError): wait briefly for the
      // next one instead of going through the event loop.
      for (let i = 0; i < 20000 && Atomics.load(req, 0) === lastReq; i++);
    }
  }
  running = false;
}

// Wake up for shared-memory requests.
(async () => {
  for (;;) {
    const seq = Atomics.load(req, 0);
    if (seq === lastReq) await Atomics.waitAsync(req, 0, seq).value;
    void pump();
    // (pump consumes the request; if it is waiting for earlier batches, they trigger pump.)
    if (Atomics.load(req, 0) !== lastReq) await new Promise((r) => setImmediate(r));
  }
})();

parentPort.on('message', (batch) => {
  queue.push(batch);
  void pump();
});
parentPort.postMessage('ready');
