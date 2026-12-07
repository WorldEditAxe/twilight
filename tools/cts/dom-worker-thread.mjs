// Classic browser-worker scripts executed in an actual isolated Node worker.
import { parentPort, workerData } from 'node:worker_threads';
import fs from 'node:fs';
import vm from 'node:vm';
import { JSDOM } from 'jsdom';
import { installWebGL } from './proxy.mjs';
import v8 from 'node:v8';

const scriptURL = new URL(workerData.url);
const baseURL = new URL(workerData.baseURL ?? workerData.url);
// Each worker has an independent response slot. The owning realm serializes
// requests onto its actual GL bridge; nested workers use the same protocol.
const control = new Int32Array(workerData.response, 0, 4);
const response = new Uint8Array(workerData.response, 16);
let sequence = 0;
const bridge = {
  get nextCtx() { return this.call(0, '__allocateContext', [], true); },
  set nextCtx(value) {},
  call(ctx, m, a, sync) {
    const seq = sync ? ++sequence : 0;
    parentPort.postMessage({ __ctsGLRequest: { ctx, m, a, sync, seq } });
    if (!sync) return;
    for (let current; (current = Atomics.load(control, 0)) !== seq;) {
      if (Atomics.wait(control, 0, current, 120000) === 'timed-out') throw new Error(`Worker GL bridge timed out on ${m}`);
    }
    return v8.deserialize(response.subarray(0, Atomics.load(control, 1)));
  },
  flush() {},
  terminate() { this.call(0, '__idle', [], true); },
};
const dom = new JSDOM('', { url: baseURL.href, pretendToBeVisual: true });
installWebGL(dom.window, bridge);
for (const name of Object.getOwnPropertyNames(dom.window)) {
  if (/^(?:WebGL|OffscreenCanvas$|ImageBitmap$|ImageData$|Worker$|Blob$|FileReader$)/.test(name)) globalThis[name] = dom.window[name];
}
globalThis.URL = dom.window.URL;
globalThis.requestAnimationFrame = (callback) => dom.window.requestAnimationFrame((timestamp) => {
  dom.window.__ctsComposite?.();
  callback(timestamp);
});
globalThis.cancelAnimationFrame = dom.window.cancelAnimationFrame.bind(dom.window);
const listeners = new Map();
globalThis.self = globalThis;
globalThis.location = scriptURL;
globalThis.postMessage = (data, transfer = []) => {
  const bitmaps = transfer.filter((value) => value instanceof dom.window.ImageBitmap);
  parentPort.postMessage(data, transfer.filter((value) => !bitmaps.includes(value)));
  for (const bitmap of bitmaps) bitmap.close();
};
globalThis.close = async () => {
  dom.window.close();
  await bridge.terminate();
  process.exit(0);
};
globalThis.addEventListener = (name, callback) => {
  const callbacks = listeners.get(name) ?? new Set();
  callbacks.add(callback);
  listeners.set(name, callbacks);
};
globalThis.removeEventListener = (name, callback) => listeners.get(name)?.delete(callback);
globalThis.importScripts = (...urls) => {
  for (const url of urls) {
    const resolved = new URL(url, baseURL);
    if (resolved.protocol !== 'file:') throw new Error('CTS workers require local scripts');
    vm.runInThisContext(fs.readFileSync(resolved, 'utf8'), { filename: resolved.href });
  }
};
parentPort.on('message', (data) => {
  const event = { data, type: 'message', target: globalThis };
  globalThis.onmessage?.(event);
  for (const callback of listeners.get('message') ?? []) callback(event);
});
if (workerData.script !== undefined) vm.runInThisContext(workerData.script, { filename: scriptURL.href });
else importScripts(scriptURL.href);
