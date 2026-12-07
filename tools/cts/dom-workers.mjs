import { Worker } from 'node:worker_threads';
import { randomUUID } from 'node:crypto';
import v8 from 'node:v8';

export function installWorkers(window, bridge) {
  const workers = new Set();
  const blobs = new Map();
  const restoreBitmaps = (value, seen = new Set()) => {
    if (!value || typeof value !== 'object' || seen.has(value) || ArrayBuffer.isView(value)) return value;
    seen.add(value);
    if (value.__bitmap) Object.setPrototypeOf(value, window.ImageBitmap.prototype);
    else for (const child of Object.values(value)) restoreBitmaps(child, seen);
    return value;
  };
  window.URL.createObjectURL = (blob) => {
    if (!(blob instanceof window.Blob)) throw new window.TypeError('Expected a Blob');
    const url = `blob:${window.location.origin}/${randomUUID()}`;
    const text = typeof blob.text === 'function' ? blob.text() : new Promise((resolve, reject) => {
      const reader = new window.FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(reader.error);
      reader.readAsText(blob);
    });
    blobs.set(url, text);
    return url;
  };
  window.URL.revokeObjectURL = (url) => blobs.delete(String(url));
  window.Worker = class extends window.EventTarget {
    constructor(url, options = {}) {
      super();
      if (options.type === 'module') throw new Error('CTS module workers are not implemented');
      const resolved = new URL(url, window.document.baseURI);
      if (resolved.protocol !== 'file:' && !blobs.has(resolved.href)) throw new Error('CTS workers require local or owned blob scripts');
      workers.add(this);
      this.ready = (async () => {
        const script = blobs.has(resolved.href) ? await blobs.get(resolved.href) : undefined;
        if (this.terminated) return;
        const response = new SharedArrayBuffer(16 + 64 * 1024 * 1024);
        const control = new Int32Array(response, 0, 4);
        const bytes = new Uint8Array(response, 16);
        this.contexts = new Set();
        this.worker = new Worker(new URL('./dom-worker-thread.mjs', import.meta.url), {
          workerData: { url: resolved.href, baseURL: resolved.protocol === 'file:' ? resolved.href : window.document.baseURI, script, response }, name: options.name,
        });
        this.worker.on('message', (data) => {
        if (this.terminated) return;
        if (data?.__ctsGLRequest) {
          const { ctx, m, a, sync, seq } = data.__ctsGLRequest;
          let result;
          try {
            if (m === '__allocateContext') {
              result = bridge.nextCtx++;
              this.contexts.add(result);
            } else {
              result = bridge.call(ctx, m, a, sync);
              if (m === '__destroy') this.contexts.delete(ctx);
            }
          } catch (error) { result = { __err: error.message }; }
          if (sync) {
            let encoded = v8.serialize(result);
            if (encoded.length > bytes.length) encoded = v8.serialize({ __err: 'Worker GL response exceeds bridge capacity' });
            bytes.set(encoded);
            Atomics.store(control, 1, encoded.length);
            Atomics.store(control, 0, seq);
            Atomics.notify(control, 0);
          }
          return;
        }
        const event = new window.MessageEvent('message', { data: restoreBitmaps(data) });
        this.onmessage?.(event);
        this.dispatchEvent(event);
      });
      this.worker.on('error', (error) => {
        const event = new window.ErrorEvent('error', { message: error.message, error });
        this.onerror?.(event);
        this.dispatchEvent(event);
        if (!event.defaultPrevented) window.dispatchEvent(new window.ErrorEvent('error', { message: error.message, error }));
      });
      this.worker.on('exit', () => {
        workers.delete(this);
        for (const context of this.contexts) bridge.call(context, '__destroy', [], true);
        this.contexts.clear();
      });
      })();
    }
    postMessage(data, transfer = []) {
      // Clone at the call boundary even when a blob-backed worker is still
      // starting, so subsequent caller mutations cannot change the message.
      const cloned = structuredClone(data, { transfer });
      this.ready.then(() => { if (!this.terminated) this.worker.postMessage(cloned); });
    }
    terminate() {
      this.terminated = true;
      workers.delete(this);
      this.worker?.terminate();
      for (const context of this.contexts ?? []) bridge.call(context, '__destroy', [], true);
      this.contexts?.clear();
    }
  };
  return () => { for (const worker of workers) worker.terminate(); };
}
