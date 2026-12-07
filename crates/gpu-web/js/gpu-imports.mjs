// The `twilight_gpu` wasm import module implemented over WebGPU (the counterpart of rust/crates/gpu-web).
//
// Object ids and future ids are chosen by Rust, so no import returns a handle. Descriptors and command lists
// arrive as word buffers in linear memory (decoded by gpu-decode.mjs; format documented in gpu/src/wire/mod.rs).

import * as E from './gen/enums.mjs';
import {
  WordReader, KIND, decodeBuffer, decodeTexture, decodeTextureView, decodeSampler, decodeShaderModule,
  decodeBindGroupLayout, decodePipelineLayout, decodeQuerySet, decodeRenderPipeline, decodeComputePipeline, decodeBindGroup,
  decodeReadSource, executeCommands,
} from './gpu-decode.mjs';

const MAP_READ = 0x1;
const COPY_DST = 0x8;
const align = (n, a) => Math.ceil(n / a) * a;
const enc = new TextEncoder();

/**
 * @param {GPUDevice} device
 * @param {{ memory: () => WebAssembly.Memory, adapterInfo?: object }} opts `memory()` returns the module's memory
 * (re-read on every call: it can grow). `adapterInfo`: GPUAdapterInfo (default `device.adapterInfo`).
 * @returns {{ imports: object, waitAsync: (future: number, timeoutMs: number) => Promise<number>,
 *   waitNoJspi: (future: number) => number }}
 *   `imports.wait` is the non-JSPI version; with JSPI the loader installs `new WebAssembly.Suspending(waitAsync)`.
 */
// "Chrome 143", "Firefox 150", "Safari 26": the engine running the page, from navigator ('' when unknown).
function browserName() {
  const nav = globalThis.navigator;
  const major = (v) => String(v).split('.')[0];
  const brands = (nav?.userAgentData?.brands ?? []).filter((b) => !/not.?.?a.?.?brand/i.test(b.brand));
  const b = brands.find((x) => x.brand !== 'Chromium') ?? brands[0];
  if (b) return `${b.brand.replace(/^Google |^Headless/, '')} ${major(b.version)}`;
  const ua = nav?.userAgent ?? '';
  for (const [re, name] of [[/\bEdg\/([\d.]+)/, 'Edge'], [/\bFirefox\/([\d.]+)/, 'Firefox'],
    [/\b(?:Headless)?Chrome\/([\d.]+)/, 'Chrome'], [/\bVersion\/([\d.]+).*Safari\//, 'Safari']]) {
    const m = re.exec(ua);
    if (m) return `${name} ${major(m[1])}`;
  }
  return '';
}

export function createGpuImports(device, { memory, adapterInfo } = {}) {
  /** kind -> Map(id -> object) */
  const tables = Array.from({ length: 12 }, () => new Map());
  /** future id -> { state: 0 pending | 1 completed | 2 failed, promise } */
  const futures = new Map();
  /** readback id -> { staging, size, future } */
  const readbacks = new Map();
  const errors = [];
  let lost = null;

  device.addEventListener('uncapturederror', (e) => errors.push(e.error?.message ?? String(e.error)));
  const lostPromise = device.lost.then((info) => { lost = info; return 3; });
  const info = () => adapterInfo ?? device.adapterInfo ?? {};

  const objs = {
    get(kind, id) {
      const o = tables[kind].get(id);
      if (o === undefined) throw new Error(`Twilight: unknown object ${id} of kind ${kind}`);
      return o;
    },
  };
  const words = (ptr, n) => new WordReader(new Uint32Array(memory().buffer, ptr, n));
  /** Runs `f`; an exception (a bad id, a malformed buffer) becomes an uncaptured error instead of a wasm trap. */
  const guard = (what, f) => {
    try { return f(); } catch (e) { errors.push(`${what}: ${e?.message ?? e}`); return undefined; }
  };
  const writeString = (dst, cap, text) => {
    const bytes = enc.encode(text).subarray(0, cap);
    new Uint8Array(memory().buffer, dst, bytes.length).set(bytes);
    return bytes.length;
  };
  /** The page's clock in milliseconds since the epoch (the platform's clock, twilight_platform.now_ms). */
  const clockMs = () => (globalThis.performance?.timeOrigin ?? 0) + (globalThis.performance?.now?.() ?? Date.now());
  const track = (id, promise) => {
    const f = { state: 0, promise: null };
    // (`at`: when it completed, on the page's clock: the time of Vulkan's emulated timestamps, future_time.)
    f.promise = promise.then(() => { f.state = 1; f.at = clockMs(); }, () => { f.state = 2; });
    futures.set(id, f);
  };

  const create = (kind, id, ptr, n) => guard(`create(${kind})`, () => {
    const r = words(ptr, n);
    let obj;
    switch (kind) {
      case KIND.buffer: obj = device.createBuffer(decodeBuffer(r)); break;
      case KIND.texture: obj = device.createTexture(decodeTexture(r)); break;
      case KIND.textureView: {
        const { texture, desc } = decodeTextureView(r);
        const parent = objs.get(KIND.texture, texture);
        // Alternate-format views cannot inherit storage usage (e.g. sRGB views of RGBA8).
        if (desc.format && desc.format !== parent.format && (parent.usage & 0x8)) desc.usage = parent.usage & ~0x8;
        obj = parent.createView(desc);
        break;
      }
      case KIND.sampler: obj = device.createSampler(decodeSampler(r)); break;
      case KIND.shaderModule: obj = device.createShaderModule(decodeShaderModule(r)); break;
      case KIND.bindGroupLayout: obj = device.createBindGroupLayout(decodeBindGroupLayout(r)); break;
      case KIND.pipelineLayout:
        obj = device.createPipelineLayout({ bindGroupLayouts: decodePipelineLayout(r).map((l) => objs.get(KIND.bindGroupLayout, l)) });
        break;
      case KIND.renderPipeline: obj = device.createRenderPipeline(decodeRenderPipeline(r, objs)); break;
      case KIND.computePipeline: obj = device.createComputePipeline(decodeComputePipeline(r, objs)); break;
      case KIND.bindGroup: obj = device.createBindGroup(decodeBindGroup(r, objs)); break;
      case KIND.querySet: obj = device.createQuerySet(decodeQuerySet(r)); break;
      default: throw new Error(`unknown kind ${kind}`);
    }
    tables[kind].set(id, obj);
  });

  const release = (kind, id) => {
    const o = tables[kind]?.get(id);
    if (o === undefined) return;
    if (kind === KIND.buffer || kind === KIND.texture || kind === KIND.querySet) o.destroy();
    tables[kind].delete(id);
  };

  const write = (buffer, offset, ptr, len) => guard('write_buffer', () => {
    device.queue.writeBuffer(objs.get(KIND.buffer, buffer), offset, new Uint8Array(memory().buffer, ptr, len));
  });

  const submit = (ptr, n, nwrites, writesPtr) => guard('submit', () => {
    // Queue writes first (in order), then the commands in one command buffer.
    const table = nwrites > 0 ? new Uint32Array(memory().buffer, writesPtr, nwrites * 5) : null;
    for (let i = 0; i < nwrites; i++) {
      const o = i * 5;
      write(table[o], table[o + 1] + table[o + 2] * 4294967296, table[o + 3], table[o + 4]);
    }
    if (n === 0) return;
    const encoder = device.createCommandEncoder();
    executeCommands(words(ptr, n), encoder, objs);
    device.queue.submit([encoder.finish()]);
  });

  const readback = (id, future, ptr, n) => {
    const state = { state: 0, promise: null };
    futures.set(future, state);
    guard('readback', () => {
      const src = decodeReadSource(words(ptr, n));
      let size;
      const encoder = device.createCommandEncoder();
      let staging;
      if (src.kind === 'buffer') {
        size = align(src.size, 4);
        staging = device.createBuffer({ size, usage: MAP_READ | COPY_DST });
        encoder.copyBufferToBuffer(objs.get(KIND.buffer, src.buffer), src.offset, staging, 0, size);
      } else {
        const [w, h, d] = src.size;
        const bytesPerRow = align(w * src.bytesPerTexel, 256);
        size = bytesPerRow * h * d;
        staging = device.createBuffer({ size, usage: MAP_READ | COPY_DST });
        encoder.copyTextureToBuffer(
          { texture: objs.get(KIND.texture, src.texture), mipLevel: src.mipLevel, origin: src.origin, aspect: src.aspect },
          { buffer: staging, bytesPerRow, rowsPerImage: h }, src.size);
      }
      device.queue.submit([encoder.finish()]);
      readbacks.set(id, { staging, size, future });
      state.promise = staging.mapAsync(GPUMapMode.READ).then(() => { state.state = 1; }, () => { state.state = 2; });
    });
    // A failed setup completes the future as failed, so a wait on it ends.
    if (state.promise === null) state.state = 2;
  };

  const readbackTake = (id, dst, len) => {
    const rec = readbacks.get(id);
    if (rec === undefined || futures.get(rec.future)?.state !== 1) return 0;
    const n = Math.min(len, rec.size);
    new Uint8Array(memory().buffer, dst, n).set(new Uint8Array(rec.staging.getMappedRange(), 0, n));
    rec.staging.unmap();
    rec.staging.destroy();
    readbacks.delete(id);
    return 1;
  };

  const readbackRelease = (id) => {
    const rec = readbacks.get(id);
    if (rec === undefined) return;
    rec.staging.destroy();
    readbacks.delete(id);
  };

  const futureState = (f) => futures.get(f)?.state ?? 2;
  const futureTime = (f) => { const e = futures.get(f); return e?.state === 1 && typeof e.at === 'number' ? e.at : NaN; };

  /** The JSPI wait: 0 completed, 1 timed out, 3 device lost. Always returns a promise. */
  const waitAsync = async (future, timeoutMs) => {
    const f = futures.get(future);
    if (f === undefined || f.state !== 0) return 0;
    if (lost) return 3;
    let timer;
    const racers = [f.promise.then(() => 0), lostPromise];
    if (Number.isFinite(timeoutMs)) racers.push(new Promise((res) => { timer = setTimeout(() => res(1), Math.max(0, timeoutMs)); }));
    try {
      const code = await Promise.race(racers);
      // A completed future wins over a loss that raced it.
      return code === 3 && f.state !== 0 ? 0 : code;
    } finally {
      clearTimeout(timer);
    }
  };

  /** Without JSPI: 0 if the future is complete (or failed), else 2 (would block). */
  const waitNoJspi = (future) => (futureState(future) === 0 ? 2 : 0);

  const imports = {
    create, release,
    write_buffer: write,
    submit,
    readback,
    readback_take: readbackTake,
    readback_release: readbackRelease,
    on_submitted_work_done: (future) => track(future, device.queue.onSubmittedWorkDone()),
    future_state: futureState,
    future_time: futureTime,
    wait: (future) => waitNoJspi(future),
    future_release: (future) => { futures.delete(future); },
    device_lost: () => (lost === null ? 0 : lost.reason === 'destroyed' ? 2 : 1),
    lost_message: (dst, cap) => writeString(dst, cap, lost?.message ?? ''),
    take_error: (dst, cap) => (errors.length === 0 ? -1 : writeString(dst, cap, errors.shift())),
    limit: (index) => { const v = device.limits[E.LimitNames[index]]; return v === undefined ? NaN : Number(v); },
    has_feature: (feature) => (device.features.has(E.Feature[feature]) ? 1 : 0),
    adapter_info: (field, dst, cap) => {
      const i = info();
      const size = (v) => (typeof v === 'number' && v > 0 ? String(v) : '');
      const text = [i.vendor, i.architecture, i.device, i.description, 'webgpu', browserName(), size(i.subgroupMinSize), size(i.subgroupMaxSize)][field];
      return writeString(dst, cap, text ?? '');
    },
  };
  return { imports, waitAsync, waitNoJspi };
}
