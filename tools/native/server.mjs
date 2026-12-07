// twilight native server: executes the GL calls of native programs that loaded the shim
// (tools/native: libEGL.so.1 / libGL.so.1 / libOpenGL.so.0) on twilight GL46 contexts
// (WebGPU through Dawn). One connection = one EGL context.
//
// Usage: node tools/native/server.mjs [--socket /tmp/twilight-native.sock] [--stats file.jsonl]
//                                     [--max-clients N]
//   --stats        append one JSON line per context: the program, the requested API/version/
//                  profile, the GL commands it called that twilight does not implement (and how
//                  often), the most frequent GL errors twilight raised
//   --max-clients  exit (code 0) once N connections have closed and none is open (pool.mjs
//                  restarts the server: bounds leaks across many short test processes)
//   --recycle-rss-mb  likewise once the resident memory exceeds this when idle (default 1536)
// Environment:
//   TWILIGHT_ROOT              repository root holding dist/ (default: ../.. from this file)
//   TWILIGHT_NATIVE_TRACE=file log every call (TWILIGHT_NATIVE_TRACE_ERRORS=1: GL errors only)
//   TWILIGHT_NATIVE_DUMP=dir   write the default framebuffer as PPM on the first swaps (smoke tests)
//   TWILIGHT_ADAPTER_INFO=1    print the adapter in use
//
// The marshalling and the JS adaptations (`special`) follow tools/glcts/server.mjs; this file is a
// separate copy so the glcts bridge protocol can evolve independently.
import net from 'node:net';
import events from 'node:events';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { create, globals } from 'webgpu';

Object.assign(globalThis, globals);
const here = path.dirname(fileURLToPath(import.meta.url));
const root = process.env.TWILIGHT_ROOT ?? path.resolve(here, '../..');
const imp = (p) => import(pathToFileURL(path.join(root, p)).href);
const { GL46, requestGL46Device } = await imp('dist/index.js');
const GL = await imp('dist/gl/constants.js');
const { clientImageSize, clientImageSegments, defaultPixelStore } = await imp('dist/gl/formats.js');
const { defaultGPUObjectCache } = await imp('dist/gl/gpu-cache.js');
const { compressedPackDims } = await imp('dist/gl/context.js');

/** In-process mode: set by the embedder (tools/native/src/inproc.cpp) before this module is imported. */
const inproc = globalThis.__twilightInproc ?? null;
const argv = process.argv.slice(2);
const arg = (name, dflt) => (argv.includes(name) ? argv[argv.indexOf(name) + 1] : dflt);
const socketPath = arg('--socket', process.env.TWILIGHT_NATIVE_SOCKET ?? '/tmp/twilight-native.sock');
const statsPath = arg('--stats', process.env.TWILIGHT_NATIVE_STATS_FILE ?? null);
const maxClients = Number(arg('--max-clients', '0'));
const recycleRss = Number(arg('--recycle-rss-mb', '1536')) * 1048576;
const dumpDir = process.env.TWILIGHT_NATIVE_DUMP ?? null;

// --- WebGPU device (the instance and adapter must stay referenced or Dawn crashes on GC) ---
const gpu = create([]);
const keepAlive = (globalThis.__wgpuKeepAlive = [gpu]);
async function newDevice() {
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('no WebGPU adapter');
  if (process.env.TWILIGHT_ADAPTER_INFO) console.error('adapter:', adapter.info.vendor, adapter.info.architecture, adapter.info.description);
  const d = await requestGL46Device(adapter);
  keepAlive.push(adapter, d);
  events.setMaxListeners(0, d);
  d.addEventListener('uncapturederror', (e) => {
    if (/OUT_OF_(DEVICE|HOST)_MEMORY|out of memory/i.test(e.error.message) && !poisoned) {
      // Dawn devices do not recover reliably from an allocation failure: restart once idle.
      poisoned = true;
      console.error('[native] GPU out of memory: this server exits once its clients are gone');
    }
    if (currentCtx) {
      currentCtx.gpuErrors++;
      if (currentCtx.gpuErrorMsgs.size < 3) currentCtx.gpuErrorMsgs.add(e.error.message.split('\n')[0].slice(0, 200));
    }
    if (gpuErrors++ < 50) console.error('[webgpu error]', e.error.message.slice(0, 2000));
  });
  // A lost device (a GPU hang reset by the driver: VK_ERROR_DEVICE_LOST) loses the contexts created on it: GL46 reports
  // GL_UNKNOWN_CONTEXT_RESET to them and skips their work until their clients disconnect. The server stays up and
  // creates the contexts of new clients on a new device (it exited before, resetting every client's connection).
  d.lost.then(async (info) => {
    console.error('[webgpu] device lost:', info.reason, info.message);
    if (device !== d || exiting) return;
    devicesLost++;
    replacing = newDevice();
    try {
      device = await replacing;
      console.error('[native] new contexts use a new device');
    } catch (e) {
      console.error('[native] cannot create a new device after a device loss:', e);
      if (!inproc) process.exit(3);
    } finally {
      replacing = null;
    }
  });
  return d;
}
let gpuErrors = 0;
let currentCtx = null; // context whose call is executing (attributes WebGPU errors)
let poisoned = false;
let exiting = false;
let devicesLost = 0;
/** The replacement of a lost device being created (new contexts wait for it). */
let replacing = null;
/** The device of new contexts (replaced after a device loss: contexts keep the device they were created on). */
let device = await newDevice();

// --- command table ---
const commands = JSON.parse(fs.readFileSync(path.join(here, 'gen/commands.json'), 'utf8'));
for (const c of commands) {
  c.jsIdx = [];
  c.outIdx = [];
  c.params.forEach((p, i) => {
    if (p.kind === 'out' || p.kind === 'pout') c.outIdx.push(i);
    else if (p.kind !== 'x') c.jsIdx.push(i);
  });
  c.nOutBlobs = c.nOuts || c.outIdx.length;
  c.bufSizeIdx = c.params.findIndex((p) => p.name === 'bufSize' || p.name === 'bufsize' || p.name === 'maxLength');
}
const byName = new Map(commands.map((c) => [c.name, c]));

const traceFd = process.env.TWILIGHT_NATIVE_TRACE ? fs.openSync(process.env.TWILIGHT_NATIVE_TRACE, 'w') : null;
const traceErrorsOnly = !!process.env.TWILIGHT_NATIVE_TRACE_ERRORS;
const warned = new Map();
function warnOnce(key, msg) {
  const n = warned.get(key) ?? 0;
  warned.set(key, n + 1);
  if (n < 3) console.error(msg);
}

// --- decoding ---
const ELEM_ARRAY = { GLfloat: Float32Array, GLclampf: Float32Array, GLdouble: Float64Array, GLclampd: Float64Array, GLint: Int32Array,
  GLsizei: Int32Array, GLfixed: Int32Array, GLclampx: Int32Array, GLuint: Uint32Array, GLenum: Uint32Array, GLbitfield: Uint32Array,
  GLhandleARB: Uint32Array, GLshort: Int16Array, GLushort: Uint16Array, GLhalf: Uint16Array, GLhalfNV: Uint16Array, GLbyte: Int8Array,
  GLubyte: Uint8Array, GLboolean: Uint8Array, GLchar: Uint8Array, GLcharARB: Uint8Array, void: Uint8Array };
const ELEM64 = new Set(['GLint64', 'GLint64EXT', 'GLintptr', 'GLintptrARB', 'GLsizeiptr', 'GLsizeiptrARB', 'ptr', 'GLuint64', 'GLuint64EXT',
  'GLvdpauSurfaceNV', 'GLsync', 'GLeglImageOES', 'GLeglClientBufferEXT', 'struct']);

function u64(buf, o) { return buf.readUInt32LE(o + 4) * 4294967296 + buf.readUInt32LE(o); }
function i64(buf, o) { return buf.readInt32LE(o + 4) * 4294967296 + buf.readUInt32LE(o); }

function bytesToTyped(bytes, elem) {
  // 64-bit integer arrays (glUniform*i64vARB ...): exact bigints.
  if (elem === 'GLint64' || elem === 'GLint64EXT' || elem === 'GLuint64' || elem === 'GLuint64EXT') {
    const n = bytes.length >> 3;
    const copy = new Uint8Array(n * 8);
    copy.set(bytes.subarray(0, n * 8));
    return elem === 'GLint64' || elem === 'GLint64EXT' ? new BigInt64Array(copy.buffer) : new BigUint64Array(copy.buffer);
  }
  if (ELEM64.has(elem)) {
    const n = bytes.length >> 3;
    const out = new Array(n);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, n * 8);
    const unsigned = elem === 'GLuint64' || elem === 'GLuint64EXT';
    for (let i = 0; i < n; i++) out[i] = unsigned ? Number(dv.getBigUint64(i * 8, true)) : Number(dv.getBigInt64(i * 8, true));
    return out;
  }
  const T = ELEM_ARRAY[elem] ?? Uint8Array;
  return new T(bytes.buffer, bytes.byteOffset, Math.floor(bytes.length / T.BYTES_PER_ELEMENT));
}

function decode(cmd, buf, o) {
  const a = new Array(cmd.params.length);
  const blob = () => {
    const kind = buf.readUInt32LE(o);
    const len = buf.readUInt32LE(o + 4);
    const value = u64(buf, o + 8);
    o += 16;
    let bytes = null;
    if (kind === 2) {
      bytes = new Uint8Array(len);
      bytes.set(buf.subarray(o, o + len));
      o += (len + 7) & ~7;
    }
    return { kind, value, bytes };
  };
  for (let i = 0; i < cmd.params.length; i++) {
    const p = cmd.params[i];
    switch (p.kind) {
    case 'i': a[i] = p.w64 ? buf.readBigInt64LE(o) : i64(buf, o); o += 8; break;
    case 'u': case 'h': case 'o': case 'out': case 'pout': a[i] = p.w64 ? buf.readBigUInt64LE(o) : u64(buf, o); o += 8; break;
    case 'b': a[i] = u64(buf, o) !== 0; o += 8; break;
    case 'f': a[i] = buf.readDoubleLE(o); o += 8; break;
    case 's': { const b = blob(); a[i] = b.kind === 2 ? Buffer.from(b.bytes).toString('latin1') : null; break; }
    case 'sv': {
      const n = i64(buf, o); o += 8;
      const list = [];
      for (let k = 0; k < n; k++) { const b = blob(); list.push(b.kind === 2 ? Buffer.from(b.bytes).toString('latin1') : ''); }
      a[i] = list;
      break;
    }
    case 'a': { const b = blob(); a[i] = b.kind === 2 ? bytesToTyped(b.bytes, p.elem) : null; break; }
    case 'pix': case 'cpix': case 'texel': { const b = blob(); a[i] = b.kind === 1 ? b.value : b.kind === 2 ? b.bytes : null; break; }
    case 'x': a[i] = undefined; break;
    default: throw new Error(`bad kind ${p.kind}`);
    }
  }
  return [a, o];
}

// --- encoding of results ---
function toList(r) {
  if (r === null || r === undefined) return [];
  if (typeof r === 'number' || typeof r === 'boolean' || typeof r === 'bigint') return [r];
  if (ArrayBuffer.isView(r) || Array.isArray(r)) return r;
  return [];
}
function encodeOut(r, elem) {
  if (r === null || r === undefined) return null;
  if (elem === 'void' || elem === 'GLchar' || elem === 'GLcharARB' || elem === 'GLubyte') {
    if (typeof r === 'string') return Buffer.from(r, 'latin1');
    if (r instanceof Uint8Array) return r;
    if (ArrayBuffer.isView(r)) return new Uint8Array(r.buffer, r.byteOffset, r.byteLength);
  }
  const list = toList(r);
  const size = ELEM64.has(elem) || elem === 'GLdouble' || elem === 'GLclampd' ? 8
    : elem === 'GLshort' || elem === 'GLushort' || elem === 'GLhalf' || elem === 'GLhalfNV' ? 2
      : (elem === 'GLboolean' || elem === 'GLubyte' || elem === 'GLbyte') ? 1 : 4;
  const out = Buffer.alloc(list.length * size);
  for (let i = 0; i < list.length; i++) {
    let v = list[i];
    if (typeof v === 'boolean') v = v ? 1 : 0;
    if (typeof v === 'bigint' && size === 8 && elem !== 'GLdouble' && elem !== 'GLclampd') {
      out.writeBigUInt64LE(BigInt.asUintN(64, v), i * size);
      continue;
    }
    if (typeof v === 'bigint') v = Number(v);
    if (typeof v !== 'number' || Number.isNaN(v) && elem !== 'GLfloat' && elem !== 'GLdouble') v = 0;
    const o = i * size;
    switch (elem) {
    case 'GLfloat': case 'GLclampf': out.writeFloatLE(v, o); break;
    case 'GLdouble': case 'GLclampd': out.writeDoubleLE(v, o); break;
    case 'GLboolean': out.writeUInt8(v ? 1 : 0, o); break;
    case 'GLbyte': case 'GLubyte': out.writeUInt8(Math.round(v) & 0xff, o); break;
    case 'GLshort': case 'GLushort': case 'GLhalf': case 'GLhalfNV': out.writeUInt16LE(Math.round(v) & 0xffff, o); break;
    default:
      if (size === 8) {
        let b = BigInt(Math.round(Math.max(Math.min(v, 1.8446744073709552e19), -9.223372036854776e18)));
        if (b > 0x7fffffffffffffffn) b -= 0x10000000000000000n;
        out.writeBigInt64LE(b, o);
      } else out.writeInt32LE(Math.round(v) | 0, o);
    }
  }
  return out;
}
function encodeRet(r, type) {
  const b = Buffer.alloc(8);
  if (r === null || r === undefined) return b;
  if (typeof r === 'boolean') r = r ? 1 : 0;
  if (typeof r === 'bigint') r = Number(r);
  if (typeof r !== 'number') return b;
  if (type === 'GLfloat' || type === 'GLdouble') { b.writeDoubleLE(r, 0); return b; }
  r = Math.round(r);
  b.writeUInt32LE(r >>> 0, 0);
  b.writeInt32LE(Math.floor(r / 4294967296) | 0, 4);
  return b;
}

// --- per-context state ---
let nextCtxId = 1;
const EMPTY = Buffer.alloc(0);
class Ctx {
  constructor(sock) {
    this.id = nextCtxId++;
    this.sock = sock;
    this.gl = null;
    this.debugQueue = [];
    this.errorCount = 0;
    this.lastError = '';
    this.buf = Buffer.alloc(1 << 22);
    this.len = 0;
    this.pos = 0;
    this.busy = false;
    this.closed = false;
    this.errorStats = new Map();
    this.unimpl = new Map();   // command name -> calls (not implemented by twilight)
    this.unmarsh = new Map();  // command name -> calls (cannot be marshalled by the shim)
    this.exceptions = new Map(); // command name -> JS exceptions thrown by twilight
    this.calls = 0;
    this.swaps = 0;
    this.gpuErrors = 0;
    this.gpuErrorMsgs = new Set();
    this.info = null;
    this.notes = [];
    this.clientMem = []; // client memory sent for the next command
    this.probeMissing = null;
  }
}

const PACK = () => GL.GL_PIXEL_PACK_BUFFER;
// GL_ELEMENT_ARRAY_BUFFER is vertex array object state in GL46 (not in bufferBindings).
const bound = (gl, target) => (target === GL.GL_ELEMENT_ARRAY_BUFFER ? gl.currentVertexArray?.elementBuffer ?? null : gl.bufferBindings.get(target) ?? null);

function errorsDuring(ctx, fn) {
  const before = ctx.errorCount;
  const r = fn();
  if (r instanceof Promise) return r.then((v) => [v, ctx.errorCount !== before]);
  return [r, ctx.errorCount !== before];
}

function quietly(ctx, fn) {
  const gl = ctx.gl;
  const flags = [...gl.errorFlags];
  const cb = gl.debugCallback;
  const count = ctx.errorCount;
  gl.debugCallback = null;
  try {
    return fn();
  } catch {
    return null;
  } finally {
    gl.errorFlags = flags;
    gl.debugCallback = cb;
    ctx.errorCount = count;
  }
}

async function ensureShadow(gl, b) {
  if (!b || !b.gpu || b.size === 0 || (b.shadow && b.shadowValid) || b.mapped) return;
  const data = await gl.readGPUBuffer(b.gpu, 0, Math.ceil(b.size / 4) * 4);
  if (!b.shadow || b.shadow.length !== b.size) b.shadow = new Uint8Array(b.size);
  b.shadow.set(data.subarray(0, b.size));
  b.shadowValid = true;
}

const isCubeFace = (t) => t >= GL.GL_TEXTURE_CUBE_MAP_POSITIVE_X && t <= GL.GL_TEXTURE_CUBE_MAP_NEGATIVE_Z;

function texReadSize(gl, t, target, w, h, d, format, type) {
  const layers = isCubeFace(target) ? 1 : d;
  const store = { ...gl.packStore };
  if (t.target !== GL.GL_TEXTURE_3D && t.target !== GL.GL_TEXTURE_2D_ARRAY && t.target !== GL.GL_TEXTURE_CUBE_MAP_ARRAY && !(t.target === GL.GL_TEXTURE_CUBE_MAP && !isCubeFace(target))) {
    store.imageHeight = 0;
    store.skipImages = 0;
  }
  return w > 0 && h > 0 && layers > 0 ? clientImageSize(w, h, layers, format, type, store) : 0;
}
/**
 * Client memory of a compressed readback of `level` (region x/y/w/h/d; omitted: the whole level image, or one face
 * for a cube map face target): { size, segs } with the pack state's row length / skips (GL46.compressedPackRows).
 */
function compressedRead(gl, t, target, level, region = null) {
  const c = t?.info?.compressed;
  if (!c || !t.levelInfo?.[level]) return { size: 0, segs: null };
  const lw = Math.max(1, t.width >> level), lh = Math.max(1, t.height >> level);
  const layers = isCubeFace(target) ? 1 : t.target === GL.GL_TEXTURE_CUBE_MAP ? 6 : t.target === GL.GL_TEXTURE_3D ? Math.max(1, t.depth >> level)
    : t.target === GL.GL_TEXTURE_2D_ARRAY || t.target === GL.GL_TEXTURE_CUBE_MAP_ARRAY ? t.depth : 1;
  const [w, h, d] = region ?? [lw, lh, layers];
  if (w <= 0 || h <= 0 || d <= 0) return { size: 0, segs: null };
  const { rows, end } = gl.compressedPackRows(c, w, h, d, compressedPackDims(t, target));
  return { size: end, segs: rows };
}

/**
 * A pixel pack into client memory: `sizeOf` gives the bytes touched, `segsOf` (optional) the byte ranges written
 * (null: all of them) so that skipped pixels / rows and row padding of the client buffer keep their contents.
 */
async function packedRead(ctx, ptr, sizeOf, run, segsOf = null) {
  const gl = ctx.gl;
  if (bound(gl, PACK())) {
    await run(ptr);
    return { outs: [null] };
  }
  const n = quietly(ctx, sizeOf) ?? 0;
  const segs = segsOf ? quietly(ctx, segsOf) ?? null : null;
  const dst = new Uint8Array(Math.max(0, n));
  const [, err] = await errorsDuring(ctx, () => run(dst));
  return { outs: [err ? null : dst], segs: [segs] };
}
/** Byte ranges written by a w x h x d pack with the current pack state (see clientImageSegments). */
function packSegs(gl, t, target, w, h, d, format, type) {
  const layers = isCubeFace(target) ? 1 : d;
  const store = { ...gl.packStore };
  if (t && t.target !== GL.GL_TEXTURE_3D && t.target !== GL.GL_TEXTURE_2D_ARRAY && t.target !== GL.GL_TEXTURE_CUBE_MAP_ARRAY && !(t.target === GL.GL_TEXTURE_CUBE_MAP && !isCubeFace(target))) {
    store.imageHeight = 0;
    store.skipImages = 0;
  }
  return w > 0 && h > 0 && layers > 0 ? clientImageSegments(w, h, layers, format, type, store) : null;
}

function bufSizeError(ctx, bufSize, fn) {
  if (bufSize < 0) { ctx.gl.error(GL.GL_INVALID_VALUE, `${fn}: negative bufSize`); return true; }
  return false;
}

function stringOut(s, bufSize) {
  if (s === null || s === undefined) return [null, null];
  const bytes = Buffer.from(String(s), 'latin1');
  const n = Math.max(0, Math.min(bytes.length, bufSize - 1));
  if (bufSize <= 0) return [encodeOut([0], 'GLsizei'), null];
  const out = Buffer.alloc(n + 1);
  bytes.copy(out, 0, 0, n);
  return [encodeOut([n], 'GLsizei'), out];
}

const STRING_OUT = ['glGetShaderInfoLog', 'glGetProgramInfoLog', 'glGetProgramPipelineInfoLog', 'glGetShaderSource', 'glGetActiveUniformBlockName',
  'glGetActiveUniformName', 'glGetProgramResourceName', 'glGetActiveSubroutineName', 'glGetActiveSubroutineUniformName', 'glGetObjectLabel', 'glGetObjectLabelEXT', 'glGetObjectPtrLabel',
  'glGetNamedStringARB',
  // ARB_shader_objects
  'glGetInfoLogARB'];

const PROFILE_NAMES = ['core', 'compat'];

// GL46 keeps a device 'uncapturederror' listener until destroy() (its device.lost watcher holds it
// weakly), so a long-running server would keep every context's GPU memory and soon hit
// VK_ERROR_OUT_OF_DEVICE_MEMORY (which also poisons the device for later contexts). Each context
// therefore gets a view of the device that records the GPU objects and listeners it creates;
// they are destroyed / removed when the client disconnects.
// Per-context GPU memory budget (MiB): a context that keeps more GPU memory alive gets an
// exception from createTexture/createBuffer instead of exhausting the GPU shared by all servers
// (and other users). Reported in the statistics notes. 0 disables it.
const GPU_BUDGET = Number(process.env.TWILIGHT_NATIVE_GPU_BUDGET_MB ?? '2048') * 1048576;

function texelBytes(format) {
  const f = String(format);
  if (/^(bc|etc2|eac|astc)/.test(f)) return 1;
  if (f === 'depth32float-stencil8') return 8;
  if (/^rgba32/.test(f)) return 16;
  if (/^(rg32|rgba16)/.test(f)) return 8;
  if (/^(r32|rg16|rgba8|bgra8|rgb10a2|rg11b10|rgb9e5|depth32|depth24)/.test(f)) return 4;
  if (/^(r16|rg8|depth16)/.test(f)) return 2;
  return 1;
}
function textureBytes(d) {
  const s = d.size ?? {};
  let w = s.width ?? s[0] ?? 1, h = s.height ?? s[1] ?? 1;
  const layers = s.depthOrArrayLayers ?? s[2] ?? 1;
  const is3d = d.dimension === '3d';
  let depth = layers, total = 0;
  for (let l = 0; l < (d.mipLevelCount ?? 1); l++) {
    total += w * h * depth;
    w = Math.max(1, w >> 1); h = Math.max(1, h >> 1); if (is3d) depth = Math.max(1, depth >> 1);
  }
  return total * texelBytes(d.format) * (d.sampleCount ?? 1);
}

/** The device for a new context (a function: `device` is reassigned after a device loss). */
const currentDevice = () => device;

function contextDevice(ctx) {
  const device = (ctx.device = ctx.shareWith?.device ?? currentDevice());
  // GPU objects belong to the share group (contexts sharing objects: destroyed with the last of them), or to the
  // drawable being created (ctx.trackTarget, see __bindSurface).
  ctx.owner = ctx.shareWith?.owner ?? { objects: [], members: 0 };
  ctx.owner.members++;
  ctx.listeners = [];
  ctx.gpuBytes = 0;
  ctx.gpuPeak = 0;
  ctx.pendingBytes = 0;
  const realQueue = device.queue;
  const queueOverrides = {
    submit: (list) => { ctx.pendingBytes = 0; return realQueue.submit(list); },
    writeBuffer: (b, off, data, dataOff, size) => {
      const n = size ?? (data.byteLength ?? 0);
      budget(n, 'queue.writeBuffer staging');
      ctx.pendingBytes += n;
      return realQueue.writeBuffer(b, off, data, dataOff, size);
    },
    writeTexture: (dst, data, layout, size) => {
      const n = data.byteLength ?? 0;
      budget(n, 'queue.writeTexture staging');
      ctx.pendingBytes += n;
      return realQueue.writeTexture(dst, data, layout, size);
    },
  };
  const queue = new Proxy(realQueue, {
    get(target, prop) {
      if (Object.hasOwn(queueOverrides, prop)) return queueOverrides[prop];
      const v = Reflect.get(target, prop);
      return typeof v === 'function' ? v.bind(target) : v;
    },
  });
  const track = (r, bytes) => {
    (ctx.trackTarget ?? ctx.owner.objects).push(r);
    ctx.gpuBytes += bytes;
    ctx.gpuPeak = Math.max(ctx.gpuPeak, ctx.gpuBytes);
    const destroy = r.destroy;
    let live = true;
    try {
      // Dawn frees the memory of destroyed objects only once the queue work submitted before
      // has completed: until the next submit it still counts (pendingBytes).
      r.destroy = function () { if (live) { live = false; ctx.gpuBytes -= bytes; ctx.pendingBytes += bytes; } return destroy.call(r); };
    } catch { /* not patchable: no accounting */ }
    return r;
  };
  const budget = (bytes, what) => {
    // Objects destroyed since the last submit: an (empty) submit releases them before the budget is declared exceeded.
    if (GPU_BUDGET > 0 && ctx.gpuBytes + ctx.pendingBytes + bytes > GPU_BUDGET && ctx.pendingBytes > 0) {
      realQueue.submit([]);
      ctx.pendingBytes = 0;
    }
    if (GPU_BUDGET > 0 && ctx.gpuBytes + ctx.pendingBytes + bytes > GPU_BUDGET) {
      if (!ctx.budgetHit) {
        ctx.notes.push(`GPU memory budget exceeded: ${Math.round(ctx.gpuBytes / 1048576)} MiB live + ${Math.round(ctx.pendingBytes / 1048576)} MiB ` +
          `destroyed/uploaded without a queue submit + ${Math.round(bytes / 1048576)} MiB (${what})`);
      }
      ctx.budgetHit = (ctx.budgetHit ?? 0) + 1;
      throw new Error(`twilight native server: per-context GPU memory budget (${GPU_BUDGET / 1048576} MiB) exceeded`);
    }
  };
  const overrides = {
    createTexture: (d) => { const b = textureBytes(d); budget(b, `texture ${d.format}`); return track(device.createTexture(d), b); },
    createBuffer: (d) => { const b = d.size ?? 0; budget(b, 'buffer'); return track(device.createBuffer(d), b); },
    createQuerySet: (d) => track(device.createQuerySet(d), (d.count ?? 0) * 8),
    addEventListener: (type, fn, o) => { ctx.listeners.push([type, fn, o]); return device.addEventListener(type, fn, o); },
    queue,
  };
  return new Proxy(device, {
    get(target, prop) {
      if (Object.hasOwn(overrides, prop)) return overrides[prop];
      const v = Reflect.get(target, prop);
      return typeof v === 'function' ? v.bind(target) : v;
    },
  });
}

function releaseContext(ctx) {
  const gl = ctx.gl;
  ctx.gl = null;
  if (!gl) return;
  try { gl.flush(); } catch { /* ignore */ }
  for (const [type, fn, o] of ctx.listeners ?? []) ctx.device.removeEventListener(type, fn, o);
  if (ctx.owner && --ctx.owner.members <= 0) {
    for (const r of ctx.owner.objects) { try { r.destroy(); } catch { /* ignore */ } }
    ctx.owner.objects = [];
  }
  contexts.delete(ctx.id);
  // Drawables of the process this context was bound to (destroyed with the process's last context).
  const proc = ctx.proc;
  if (proc) {
    for (const surf of [ctx.drawSurf, ctx.readSurf]) if (surf) surf.users.delete(ctx);
    if (--proc.contexts <= 0) {
      for (const surf of proc.surfaces.values()) destroySurfaceRecord(surf);
      proc.surfaces.clear();
      processes.delete(proc.key);
    } else reapSurfaces(proc);
  }
  ctx.listeners = [];
  // Whatever may still reference the GL46 object (a pending promise) must not keep its contents (CPU shadows, ...).
  for (const k of Object.keys(gl)) { try { gl[k] = null; } catch { /* ignore */ } }
}

// The default framebuffer as a binary PPM (rows top to bottom).
async function dumpDefaultFramebuffer(ctx, file) {
  const gl = ctx.gl;
  gl.flush();
  const tex = gl.defaultColorTexture;
  const w = tex.width, h = tex.height;
  const bpr = Math.ceil((w * 4) / 256) * 256;
  const device = ctx.device;
  const buf = device.createBuffer({ size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture: tex }, { buffer: buf, bytesPerRow: bpr }, { width: w, height: h });
  device.queue.submit([enc.finish()]);
  await buf.mapAsync(GPUMapMode.READ);
  const src = new Uint8Array(buf.getMappedRange());
  const bgra = tex.format.startsWith('bgra');
  const out = Buffer.alloc(w * h * 3);
  for (let y = 0; y < h; y++) {
    const row = src.subarray(y * bpr, y * bpr + w * 4);
    // GL orientation: texture row 0 is the bottom of the image.
    const o = (h - 1 - y) * w * 3;
    for (let x = 0; x < w; x++) {
      out[o + x * 3] = row[x * 4 + (bgra ? 2 : 0)];
      out[o + x * 3 + 1] = row[x * 4 + 1];
      out[o + x * 3 + 2] = row[x * 4 + (bgra ? 0 : 2)];
    }
  }
  buf.unmap();
  buf.destroy();
  fs.writeFileSync(file, Buffer.concat([Buffer.from(`P6\n${w} ${h}\n255\n`), out]));
}

function closeShared(ctx, name) {
  const sh = ctx.shared?.get(name);
  if (!sh) return;
  ctx.shared.delete(name);
  try { fs.closeSync(sh.fd); } catch { /* ignore */ }
}

// --- contexts and drawables ---
/** Contexts by id (share contexts are named by id). */
const contexts = new Map();
/** Client processes (by pid): their drawables, shared by the contexts of the process. */
const processes = new Map();

/**
 * The GL internal format of the default framebuffer for an EGL / GLX config's color sizes: small configs (RGB565, RGBA4,
 * RGB5_A1) are stored with 8-bit components and report their nominal sizes; 16-bit configs are half float
 * (EGL_EXT_pixel_format_float).
 */
function configColorFormat(r, g, b, a) {
  if (r === 5 && g === 6 && b === 5) return GL.GL_RGB565;
  if (r === 4 && g === 4 && b === 4) return GL.GL_RGBA4;
  if (r === 5 && g === 5 && b === 5) return GL.GL_RGB5_A1;
  if (r === 10) return GL.GL_RGB10_A2;
  if (r === 16) return a > 0 ? GL.GL_RGBA16F : GL.GL_RGB16F;
  return a > 0 ? GL.GL_RGBA8 : GL.GL_RGB8;
}

const SURFACE_FORMATS = [0, GL.GL_RGBA8, GL.GL_RGB8, GL.GL_RGB565, GL.GL_RGBA4, GL.GL_RGB5_A1, GL.GL_RGB10_A2, GL.GL_RGBA16F];

/**
 * The drawable configuration bits of __bindSurface (bridge.h SurfaceCfg: 1 single-buffered, 2 sRGB, bits 2-4 color
 * format, 32 depth, 64 stencil, 128 multisampled, 256 explicit depth / stencil / samples) for GL46.createSurface.
 */
function drawableConfig(ctx, bits) {
  const cfg = {};
  if (bits & 1) cfg.doubleBuffered = false;
  const fmt = SURFACE_FORMATS[(bits >> 2) & 7];
  if (fmt) cfg.colorFormat = fmt;
  if (bits & 256) { cfg.depth = !!(bits & 32); cfg.stencil = !!(bits & 64); cfg.antialias = !!(bits & 128); }
  if (bits & 2) {
    const f = cfg.colorFormat ?? ctx.gl.surfaceColorFormat?.() ?? GL.GL_RGBA8;
    if (f === GL.GL_RGBA8) cfg.colorFormat = GL.GL_SRGB8_ALPHA8;
    else if (f === GL.GL_RGB8) cfg.colorFormat = GL.GL_SRGB8;
  }
  return cfg;
}

/** The drawable `id` of the context's process, created or resized (contents lost) to w x h by this context. */
function surfaceFor(ctx, id, w, h, cfgBits = 0) {
  const proc = ctx.proc;
  let surf = proc.surfaces.get(id);
  w = Math.max(1, w);
  h = Math.max(1, h);
  if (surf && surf.device !== ctx.device) { destroySurfaceRecord(surf); proc.surfaces.delete(id); surf = null; }
  if (!surf) {
    surf = { id, device: ctx.device, objects: [], users: new Set(), dead: false, surface: null };
    ctx.trackTarget = surf.objects;
    try { surf.surface = ctx.gl.createSurface(w, h, drawableConfig(ctx, cfgBits)); } finally { ctx.trackTarget = null; }
    proc.surfaces.set(id, surf);
  } else {
    const [cw, ch] = ctx.gl.surfaceSize(surf.surface);
    if (cw !== w || ch !== h) {
      // The old buffers are destroyed after the work using them (retired by the resizing context): their objects
      // stay in the list until the drawable is destroyed.
      ctx.trackTarget = surf.objects;
      try { ctx.gl.resizeSurface(surf.surface, w, h); } finally { ctx.trackTarget = null; }
    }
  }
  return surf;
}

function destroySurfaceRecord(surf) {
  for (const r of surf.objects) { try { r.destroy(); } catch { /* ignore */ } }
  surf.objects = [];
}

/** Destroys the drawables the client destroyed that no context is bound to any more. */
function reapSurfaces(proc) {
  if (!proc) return;
  for (const [id, surf] of proc.surfaces) {
    if (!surf.dead || surf.users.size) continue;
    // Pending work of the contexts that drew to it is submitted first.
    for (const c of contexts.values()) if (c.proc === proc && c.gl) { try { c.gl.flush(); } catch { /* ignore */ } }
    destroySurfaceRecord(surf);
    proc.surfaces.delete(id);
  }
}

/** A NUL-terminated string output of AMD_performance_monitor (length: the characters written, or all without a buffer). */
function perfString(s, bufSize, strPtr) {
  if (s === null || s === undefined) return [null, null];
  const bytes = Buffer.from(String(s), 'latin1');
  if (!strPtr || bufSize <= 0) return [encodeOut([bytes.length], 'GLsizei'), null];
  const n = Math.min(bytes.length, bufSize - 1);
  const out = Buffer.alloc(n + 1);
  bytes.copy(out, 0, 0, n);
  return [encodeOut([n], 'GLsizei'), out];
}

const special = {
  // AMD_performance_monitor / INTEL_performance_query: several outputs each.
  glGetPerfMonitorGroupsAMD(ctx, [, groupsSize]) {
    const [g, err] = errorsDuring(ctx, () => ctx.gl.glGetPerfMonitorGroupsAMD());
    if (err) return { outs: [null, null] };
    return { outs: [encodeOut([g.length], 'GLint'), groupsSize > 0 ? encodeOut(g.slice(0, groupsSize), 'GLuint') : null] };
  },
  glGetPerfMonitorCountersAMD(ctx, [group, , , counterSize]) {
    const [r, err] = errorsDuring(ctx, () => ctx.gl.glGetPerfMonitorCountersAMD(group));
    if (err || !r) return { outs: [null, null, null] };
    return { outs: [encodeOut([r.counters.length], 'GLint'), encodeOut([r.maxActive], 'GLint'), counterSize > 0 ? encodeOut(r.counters.slice(0, counterSize), 'GLuint') : null] };
  },
  glGetPerfMonitorGroupStringAMD(ctx, [group, bufSize, , strPtr]) {
    const [s, err] = errorsDuring(ctx, () => ctx.gl.glGetPerfMonitorGroupStringAMD(group));
    return { outs: err ? [null, null] : perfString(s, bufSize, strPtr) };
  },
  glGetPerfMonitorCounterStringAMD(ctx, [group, counter, bufSize, , strPtr]) {
    const [s, err] = errorsDuring(ctx, () => ctx.gl.glGetPerfMonitorCounterStringAMD(group, counter));
    return { outs: err ? [null, null] : perfString(s, bufSize, strPtr) };
  },
  glGetPerfMonitorCounterInfoAMD(ctx, [group, counter, pname]) {
    const [r, err] = errorsDuring(ctx, () => ctx.gl.glGetPerfMonitorCounterInfoAMD(group, counter, pname));
    return { outs: [err || !r ? null : Buffer.from(r)] };
  },
  glGetPerfMonitorCounterDataAMD(ctx, [monitor, pname, dataSize, dataPtr]) {
    // "It is an INVALID_OPERATION error for <data> to be NULL."
    if (!dataPtr && ctx.gl.perfMonitorExists?.(monitor)) {
      ctx.gl.error(GL.GL_INVALID_OPERATION, 'glGetPerfMonitorCounterDataAMD: data is NULL');
      return { outs: [null, null] };
    }
    const [r, err] = errorsDuring(ctx, () => ctx.gl.glGetPerfMonitorCounterDataAMD(monitor, pname, dataSize));
    if (err || !r) return { outs: [null, null] };
    return { outs: [r.length ? Buffer.from(r) : null, encodeOut([r.length], 'GLint')] };
  },
  glGetPerfQueryInfoINTEL(ctx, [queryId, nameLength]) {
    const [r, err] = errorsDuring(ctx, () => ctx.gl.glGetPerfQueryInfoINTEL(queryId));
    if (err || !r) return { outs: [null, null, null, null, null] };
    return { outs: [perfString(r.name, nameLength, 1)[1], encodeOut([r.dataSize], 'GLuint'), encodeOut([r.noCounters], 'GLuint'),
      encodeOut([r.noInstances], 'GLuint'), encodeOut([r.capsMask], 'GLuint')] };
  },
  glGetPerfCounterInfoINTEL(ctx, [queryId, counterId, nameLength, , descLength]) {
    const [r, err] = errorsDuring(ctx, () => ctx.gl.glGetPerfCounterInfoINTEL(queryId, counterId));
    if (err || !r) return { outs: [null, null, null, null, null, null, null] };
    return { outs: [perfString(r.name, nameLength, 1)[1], perfString(r.desc, descLength, 1)[1], encodeOut([r.offset], 'GLuint'),
      encodeOut([r.dataSize], 'GLuint'), encodeOut([r.type], 'GLuint'), encodeOut([r.dataType], 'GLuint'), encodeOut([r.rawMax], 'GLuint64')] };
  },
  glGetPerfQueryDataINTEL(ctx, [handle, flags, dataSize]) {
    const [r, err] = errorsDuring(ctx, () => ctx.gl.glGetPerfQueryDataINTEL(handle, flags, dataSize));
    if (err || !r) return { outs: [null, null] };
    return { outs: [r.length ? Buffer.from(r) : null, encodeOut([r.length], 'GLuint')] };
  },
  glGetPerfQueryIdByNameINTEL(ctx, [name]) {
    const [r, err] = errorsDuring(ctx, () => ctx.gl.glGetPerfQueryIdByNameINTEL(name ?? ''));
    return { outs: [err ? null : encodeOut([r], 'GLuint')] };
  },
  async __create(ctx, a) {
    if (replacing) await replacing.catch(() => {});
    const [width, height, red, green, blue, alpha, depth, stencil, samples, major, minor, profile, flags, api, info, share, doubleBuffered, accum] = a;
    const compat = profile === 1 && api === 0;
    if (share) {
      // Shared objects: the context the client names must be one of this server's, on the current device.
      const other = contexts.get(share);
      if (!other?.gl || other.device !== currentDevice()) return { ret: 0, outs: [null] };
      ctx.shareWith = other;
    }
    ctx.pid = /pid=(\d+)/.exec(info ?? '')?.[1] ?? `conn${ctx.id}`;
    if (!inproc) { try { fs.writeFileSync(`${socketPath}.client`, `${info}\n`); } catch { /* ignore */ } }
    ctx.info = { info, api: api === 1 ? 'gles' : 'gl', version: `${major}.${minor}`, profile: api === 1 ? 'es' : PROFILE_NAMES[profile] ?? String(profile),
      flags, width, height, config: { alpha, depth, stencil, samples } };
    if (flags & 0x100 && !share) ctx.notes.push('shared context requested: objects are not shared');
    const options = {
      width: Math.max(1, width), height: Math.max(1, height), alpha: alpha > 0, depth: depth > 0, stencil: stencil > 0,
      antialias: samples > 1, preserveDrawingBuffer: true, colorFormat: configColorFormat(red, green, blue, alpha), eglImages: true,
      // EGL window-like surfaces: separate front and back buffers (GL_FRONT drawing / reading, swaps copy back to front).
      doubleBuffered: doubleBuffered !== 0,
      accumBits: compat ? accum ?? 0 : 0,
      // The compatibility profile and OpenGL ES have a default vertex array object.
      defaultVertexArray: compat || api === 1,
      // api 'gles': a native OpenGL ES context (ES strings, extensions, client-side arrays).
      profile: api === 1 ? 'es' : compat ? 'compatibility' : 'core', version: [major, minor], api: api === 1 ? 'gles' : 'gl',
      readClientMemory: (addr, len) => readClientMemory(ctx, addr, len),
      contextFlags: { debug: !!(flags & 1), forwardCompatible: !!(flags & 2), robust: !!(flags & 4), noError: !!(flags & 8), loseContextOnReset: !!(flags & 0x10),
        releaseNone: !!(flags & 0x20) },
    };
    // Modules and pipelines are shared with the server's other contexts (keyed by the real device:
    // each context sees its own wrapper of it).
    const cdev = contextDevice(ctx);
    options.gpuCache = defaultGPUObjectCache(ctx.device);
    if (ctx.shareWith) options.shareContext = ctx.shareWith.gl;
    const gl = new GL46(cdev, options);
    const origError = gl.error;
    gl.error = function (code, message) {
      ctx.errorCount++;
      ctx.lastError = message;
      const key = `0x${code.toString(16)} ${String(message).replace(/0x[0-9a-f]+|\d+/gi, '#').slice(0, 160)}`;
      ctx.errorStats.set(key, (ctx.errorStats.get(key) ?? 0) + 1);
      if (traceFd !== null) fs.writeSync(traceFd, `  !! 0x${code.toString(16)} ${message}\n`);
      return origError.call(this, code, message);
    };
    ctx.gl = gl;
    ctx.rawError = (code, message) => { ctx.errorCount++; return origError.call(gl, code, message); };
    // Persistent coherent read mappings shared with the client (__shareMapped): GPU results are written into the
    // client's memory when the work completes, visible without a GL call.
    gl.onCoherentMapUpdate = (name, offset, data) => {
      const sh = ctx.shared?.get(name);
      if (!sh) return;
      try { fs.writeSync(sh.fd, data, 0, data.length, sh.pos + offset); } catch { closeShared(ctx, name); }
    };
    // Which commands the client may send: the ones twilight implements (or that have a handler here).
    const bitmap = Buffer.alloc(Math.ceil(commands.length / 8));
    for (const c of commands) {
      if (c.internal || c.unmarshalable) continue;
      if (special[c.name] || typeof gl[c.name] === 'function') bitmap[c.id >> 3] |= 1 << (c.id & 7);
    }
    contexts.set(ctx.id, ctx);
    let proc = processes.get(ctx.pid);
    if (!proc) processes.set(ctx.pid, (proc = { key: ctx.pid, surfaces: new Map(), contexts: 0 }));
    proc.contexts++;
    ctx.proc = proc;
    return { ret: ctx.id, outs: [bitmap] };
  },
  // --- window system drawables ---
  __bindSurface(ctx, [draw, dw, dh, read, rw, rh, flags]) {
    const init = flags & 1;
    const d = draw ? surfaceFor(ctx, draw, dw, dh, (flags >> 1) & 0xfff) : null;
    const r = read === draw ? d : read ? surfaceFor(ctx, read, rw, rh, (flags >> 13) & 0xfff) : null;
    for (const surf of [ctx.drawSurf, ctx.readSurf]) if (surf) surf.users.delete(ctx);
    ctx.drawSurf = d;
    ctx.readSurf = r;
    if (d) d.users.add(ctx);
    if (r) r.users.add(ctx);
    ctx.gl.bindSurface(d?.surface ?? null, r?.surface ?? d?.surface ?? null);
    if (!d && draw === 0 && dw > 0 && dh > 0) {
      // The context's own buffers (surfaceless / EGL pbuffer path): follow the given size.
      const gl = ctx.gl;
      if (dw !== gl.drawingBufferWidth || dh !== gl.drawingBufferHeight) gl.resize(dw, dh);
    }
    if (init && dw > 0 && dh > 0) ctx.gl.initViewport(dw, dh);
    reapSurfaces(ctx.proc);
    return {};
  },
  __destroySurface(ctx, [id]) {
    const surf = ctx.proc.surfaces.get(id);
    if (surf) { surf.dead = true; reapSurfaces(ctx.proc); }
    return {};
  },
  async __readSurface(ctx, [id, front]) {
    const surf = id ? ctx.proc.surfaces.get(id) : null;
    if (id && !surf) return { ret: 0, outs: [null] };
    const { width, height, data } = await ctx.gl.readSurfacePixels(surf?.surface ?? null, !!front);
    return { ret: width * 65536 + height, outs: [data] };
  },
  __writeSurface(ctx, [id, front, w, h, data]) {
    const surf = id ? ctx.proc.surfaces.get(id) : null;
    if ((id && !surf) || !data || data.length < w * h * 4) return {};
    ctx.gl.writeSurfacePixels(surf?.surface ?? null, !!front, w, h, data);
    return {};
  },
  // (Switching contexts: the work of the previous one is submitted, GLX / EGL make current flushes.)
  __sync(ctx) { ctx.gl.flush(); return { ret: 1 }; },
  __eglImage(ctx, [op, src, target, name, level]) {
    if (op === 1) {
      const s = src ? contexts.get(src) : ctx;
      if (!s?.gl || s.device !== ctx.device) return { ret: -0x3006 }; // EGL_BAD_CONTEXT
      const r = s.gl.createEGLImage(target, name, level);
      // (The image's copy is submitted before another context uses it.)
      s.gl.flush();
      return { ret: r };
    }
    if (op === 2) return { ret: ctx.gl.destroyEGLImage(name) ? 1 : 0 };
    return { ret: 0 };
  },
  __raise(ctx, [code, what]) {
    if (ctx.rawError) ctx.rawError(code, what ?? 'error');
    return {};
  },
  __unimpl(ctx, [id, why]) {
    const c = commands[id];
    const name = c?.name ?? `#${id}`;
    const m = why === 2 ? ctx.unmarsh : ctx.unimpl;
    m.set(name, (m.get(name) ?? 0) + 1);
    // GL_INVALID_OPERATION (not counted in the glErrors statistics: they are reported separately).
    if (ctx.rawError) ctx.rawError(GL.GL_INVALID_OPERATION, `${name}: ${why === 2 ? 'cannot be marshalled by the native shim' : 'not implemented by twilight'}`);
    return {};
  },
  __surface(ctx, [w, h]) {
    const gl = ctx.gl;
    if (w > 0 && h > 0 && (w !== gl.drawingBufferWidth || h !== gl.drawingBufferHeight)) gl.resize(w, h);
    return {};
  },
  async __swap(ctx, [exchange]) {
    ctx.swaps++;
    ctx.gl.swapBuffers(!!exchange);
    if (dumpDir && (ctx.swaps <= 3 || (ctx.swaps % 1000 === 0 && ctx.swaps <= 5000))) {
      const pid = /pid=(\d+)/.exec(ctx.info?.info ?? '')?.[1] ?? 'x';
      try { await dumpDefaultFramebuffer(ctx, path.join(dumpDir, `${pid}-ctx${ctx.id}-swap${ctx.swaps}.ppm`)); } catch (e) { warnOnce('dump', `[native] dump failed: ${e}`); }
    }
    return {};
  },
  __note(ctx, [text]) { ctx.notes.push(String(text).slice(0, 500)); return {}; },
  // Selection / feedback: the client keeps its buffer pointers; glRenderMode returns the values written.
  glSelectBuffer(ctx, [size]) {
    const before = ctx.errorCount;
    ctx.gl.glSelectBuffer(size, null);
    return { ret: ctx.errorCount === before ? 1 : 0, outs: [null] };
  },
  glFeedbackBuffer(ctx, [size, type]) {
    const before = ctx.errorCount;
    ctx.gl.glFeedbackBuffer(size, type, null);
    return { ret: ctx.errorCount === before ? 1 : 0, outs: [null] };
  },
  async glRenderMode(ctx, [mode]) {
    const gl = ctx.gl;
    gl.lastRenderModeOutput = null;
    const r = await gl.glRenderMode(mode);
    const o = gl.lastRenderModeOutput;
    if (!o) return { ret: r ?? 0, outs: [null] };
    const buf = Buffer.alloc(4 + o.values.length * 4);
    buf.writeUInt32LE(o.kind === 'select' ? 1 : 2, 0);
    o.values.forEach((v, i) => (o.kind === 'select' ? buf.writeUInt32LE(v >>> 0, 4 + i * 4) : buf.writeFloatLE(v, 4 + i * 4)));
    return { ret: r ?? 0, outs: [buf] };
  },
  __clientData(ctx, [address, data]) {
    if (data) ctx.clientMem.push({ addr: address, bytes: new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice() });
    return {};
  },
  async __pixelSize(ctx, [dims, w, h, d, format, type]) {
    const gl = ctx.gl;
    // ATI_envmap_bumpmap: GL_DUDV_ATI client data has two components.
    if (format === 0x8779) format = GL.GL_RG;
    if (dims === 0) return { ret: clientImageSize(1, 1, 1, format, type, { ...defaultPixelStore(), alignment: 1 }) };
    const ub = bound(gl, GL.GL_PIXEL_UNPACK_BUFFER);
    if (ub) { await ensureShadow(gl, ub); return { ret: -1 }; }
    if (w <= 0 || h <= 0 || d <= 0) return { ret: 0 };
    const store = dims === 3 ? gl.unpackStore : { ...gl.unpackStore, imageHeight: 0, skipImages: 0 };
    return { ret: quietly(ctx, () => clientImageSize(w, dims === 1 ? 1 : h, dims === 3 ? d : 1, format, type, store)) ?? 0 };
  },
  async __unpackBound(ctx) {
    const ub = bound(ctx.gl, GL.GL_PIXEL_UNPACK_BUFFER);
    if (ub) await ensureShadow(ctx.gl, ub);
    return { ret: ub ? 1 : 0 };
  },
  __bufName(ctx, [target]) {
    return { ret: bound(ctx.gl, target)?.name ?? 0 };
  },
  __shareMapped(ctx, [name, pid, fd, pos]) {
    const b = ctx.gl.buffers.get(name);
    if (!b?.mapped) return { ret: 0 };
    closeShared(ctx, name);
    try {
      const sh = { fd: fs.openSync(`/proc/${pid}/fd/${fd}`, 'r+'), pos, mapping: b.mapped };
      (ctx.shared ??= new Map()).set(name, sh);
      // Copy-backs that completed since the mapping was returned.
      fs.writeSync(sh.fd, b.mapped.data, 0, b.mapped.data.length, pos);
      return { ret: 1 };
    } catch {
      return { ret: 0 };
    }
  },
  async __map(ctx, [named, object, offset, length, access, whole]) {
    const gl = ctx.gl;
    // Shared mappings of buffers no longer mapped (unmapped, deleted, respecified).
    for (const [n, sh] of ctx.shared ?? []) if (gl.buffers.get(n)?.mapped !== sh.mapping) closeShared(ctx, n);
    // named 2: EXT_direct_state_access (an unused name creates the buffer object).
    let b = named ? gl.buffers.get(object) : bound(gl, object);
    let bits = access;
    if (whole) bits = access === GL.GL_READ_ONLY ? GL.GL_MAP_READ_BIT : access === GL.GL_WRITE_ONLY ? GL.GL_MAP_WRITE_BIT : GL.GL_MAP_READ_BIT | GL.GL_MAP_WRITE_BIT;
    if (b && !(bits & (GL.GL_MAP_INVALIDATE_RANGE_BIT | GL.GL_MAP_INVALIDATE_BUFFER_BIT))) await ensureShadow(gl, b);
    let m;
    if (named === 2) m = whole ? gl.glMapNamedBufferEXT(object, access) : gl.glMapNamedBufferRangeEXT(object, offset, length, access);
    else if (whole) m = named ? gl.glMapNamedBuffer(object, access) : gl.glMapBuffer(object, access);
    else m = named ? gl.glMapNamedBufferRange(object, offset, length, access) : gl.glMapBufferRange(object, offset, length, access);
    if (!m) return { ret: -1, outs: [null, null] };
    b ??= gl.buffers.get(object);
    (ctx.pulled ??= new Map()).set(b.name, b.version);
    const info = Buffer.alloc(24);
    info.writeBigUInt64LE(BigInt(b.name), 0);
    info.writeBigUInt64LE(BigInt(b.mapped?.offset ?? offset), 8);
    info.writeBigUInt64LE(BigInt(b.mapped?.access ?? bits), 16);
    return { ret: m.length, outs: [info, m] };
  },
  __writeMapped(ctx, [name, offset, data, persistent]) {
    const b = ctx.gl.buffers.get(name);
    const m = b?.mapped;
    if (!m || !data) return {};
    const n = Math.max(0, Math.min(data.length, m.data.length - offset));
    m.data.set(data.subarray(0, n), offset);
    if (persistent && n > 0) {
      // The client's mapping already holds these bytes: unchanged for __readMapped unless something else wrote.
      const synced = ctx.pulled?.get(name) === b.version;
      quietly(ctx, () => ctx.gl.writeBufferRange(b, m.offset + offset, data.subarray(0, n)));
      if (synced) ctx.pulled.set(name, b.version);
    }
    return {};
  },
  async __readMapped(ctx, [name]) {
    const gl = ctx.gl;
    const b = gl.buffers.get(name);
    const m = b?.mapped;
    if (!m || !b.gpu || m.length === 0) return { outs: [null] };
    // Unchanged since the mapping / the last pull (the client's own writes do not count, see __writeMapped).
    if (ctx.pulled?.get(name) === b.version) return { outs: [null] };
    (ctx.pulled ??= new Map()).set(name, b.version);
    const start = m.offset & ~3;
    const end = Math.min(Math.ceil((m.offset + m.length) / 4) * 4, b.gpu.size);
    const bytes = await gl.readGPUBuffer(b.gpu, start, end - start);
    const view = bytes.subarray(m.offset - start, m.offset - start + m.length);
    m.data.set(view);
    if (b.shadow && b.shadowValid) b.shadow.set(view, m.offset);
    return { ret: 1, outs: [view] };
  },
  __stats(ctx) { return { ret: ctx.errorCount }; },

  glGetString(ctx, [name]) {
    const s = ctx.gl.glGetString(name);
    // Errors (e.g. between glBegin and glEnd) return no string.
    return typeof s === 'string' ? { ret: 1, outs: [Buffer.from(s, 'latin1')] } : { ret: 0, outs: [null] };
  },
  glGetStringi(ctx, [name, index]) {
    const s = ctx.gl.glGetStringi(name, index);
    return typeof s === 'string' ? { ret: 1, outs: [Buffer.from(s, 'latin1')] } : { ret: 0, outs: [null] };
  },
  glGetBufferPointerv(ctx, [target, pname]) {
    ctx.gl.glGetBufferPointerv(target, pname);
    return { ret: bound(ctx.gl, target)?.name ?? 0 };
  },
  glGetNamedBufferPointerv(ctx, [buffer, pname]) {
    ctx.gl.glGetNamedBufferPointerv(buffer, pname);
    return { ret: buffer };
  },
  glGetNamedBufferPointervEXT(ctx, [buffer, pname]) {
    ctx.gl.glGetNamedBufferPointervEXT(buffer, pname);
    return { ret: buffer };
  },
  glGetPointerv(ctx, [pname]) {
    if (pname === GL.GL_DEBUG_CALLBACK_FUNCTION || pname === GL.GL_DEBUG_CALLBACK_USER_PARAM) return { ret: 0 };
    const r = ctx.gl.glGetPointerv(pname);
    return { ret: typeof r === 'number' ? r : 0 };
  },
  glDebugMessageCallback(ctx, [enabled]) {
    ctx.gl.glDebugMessageCallback(enabled ? (source, type, id, severity, message) => ctx.debugQueue.push({ source, type, id, severity, message }) : null);
    return {};
  },
  async glFinish(ctx) { await ctx.gl.glFinish(); return {}; },
  // The *_WAIT modes wait for the query result (twilight renders unconditionally while it is unavailable).
  async glBeginConditionalRender(ctx, [id, mode]) {
    const gl = ctx.gl;
    const q = gl.queries.get(id);
    const wait = mode === GL.GL_QUERY_WAIT || mode === GL.GL_QUERY_BY_REGION_WAIT || mode === GL.GL_QUERY_WAIT_INVERTED || mode === GL.GL_QUERY_BY_REGION_WAIT_INVERTED;
    if (wait && q && q.everBound && !q.active && !q.available && (q.pending || q.slots?.length)) {
      await Promise.race([gl.glGetQueryObjectAsync(id), new Promise((r) => setTimeout(r, 20000))]);
    }
    gl.glBeginConditionalRender(id, mode);
    return {};
  },
  async glClientWaitSync(ctx, [sync, flags, timeout]) {
    let r = ctx.gl.glClientWaitSync(sync, flags, timeout);
    if (r === GL.GL_TIMEOUT_EXPIRED && timeout > 0) r = await ctx.gl.glClientWaitSyncAsync(sync, flags, timeout);
    return { ret: r };
  },
  glGetSynciv(ctx, [sync, pname, count]) {
    const [r, err] = errorsDuring(ctx, () => ctx.gl.glGetSynciv(sync, pname));
    if (err) return { outs: [null, null] };
    if (count < 0) return (bufSizeError(ctx, count, 'glGetSynciv'), { outs: [null, null] });
    if (count < 1) return { outs: [encodeOut([0], 'GLsizei'), null] };
    return { outs: [encodeOut([1], 'GLsizei'), encodeOut([r], 'GLint')] };
  },
  async glGetBufferSubData(ctx, [target, offset, size]) {
    const dst = new Uint8Array(Math.max(0, size));
    const [, err] = await errorsDuring(ctx, () => ctx.gl.glGetBufferSubDataAsync(target, offset, size, dst));
    return { outs: [err ? null : dst] };
  },
  async glGetNamedBufferSubData(ctx, [buffer, offset, size]) {
    const dst = new Uint8Array(Math.max(0, size));
    const [, err] = await errorsDuring(ctx, () => ctx.gl.glGetNamedBufferSubDataAsync(buffer, offset, size, dst));
    return { outs: [err ? null : dst] };
  },
  glReadPixels(ctx, [x, y, w, h, format, type, ptr]) {
    return packedRead(ctx, ptr, () => (w > 0 && h > 0 ? clientImageSize(w, h, 1, format, type, ctx.gl.packStore) : 0),
      (dst) => ctx.gl.glReadPixels(x, y, w, h, format, type, dst), () => packSegs(ctx.gl, null, 0, w, h, 1, format, type));
  },
  glReadnPixels(ctx, [x, y, w, h, format, type, bufSize, ptr]) {
    return packedRead(ctx, ptr, () => (w > 0 && h > 0 ? clientImageSize(w, h, 1, format, type, ctx.gl.packStore) : 0),
      (dst) => ctx.gl.glReadnPixels(x, y, w, h, format, type, bufSize, dst), () => packSegs(ctx.gl, null, 0, w, h, 1, format, type));
  },
  glGetTexImage(ctx, [target, level, format, type, ptr], _cmd, bufSize) {
    const gl = ctx.gl;
    const dims = () => {
      const t = gl.boundTexture(target, 'size');
      // A cube map face has its own size (an incomplete cube map's faces may differ).
      const face = t && isCubeFace(target) ? t.cubeFaces?.get(level * 6 + target - GL.GL_TEXTURE_CUBE_MAP_POSITIVE_X) : undefined;
      const li = face ?? t?.levelInfo[level] ?? t?.orphanLevels?.get(level);
      if (!li) return null;
      const d = t.target === GL.GL_TEXTURE_2D_ARRAY || t.target === GL.GL_TEXTURE_CUBE_MAP_ARRAY ? t.depth : t.target === GL.GL_TEXTURE_3D ? Math.max(1, t.depth >> level) : 1;
      // As GL46.glGetTexImage: a 1D array's rows are its layers; a 1D texture has one row.
      return [t, li.width, t.target === GL.GL_TEXTURE_1D ? 1 : t.target === GL.GL_TEXTURE_1D_ARRAY ? t.depth : li.height, isCubeFace(target) ? 1 : d];
    };
    return packedRead(ctx, ptr, () => {
      const m = dims();
      return m ? texReadSize(gl, m[0], target, m[1], m[2], m[3], format, type) : 0;
    }, (dst) => (bufSize === undefined ? gl.glGetTexImage(target, level, format, type, dst) : gl.glGetnTexImage(target, level, format, type, bufSize, dst)),
    () => {
      const m = dims();
      return m ? packSegs(gl, m[0], target, m[1], m[2], m[3], format, type) : null;
    });
  },
  glGetnTexImage(ctx, [target, level, format, type, bufSize, ptr]) {
    return special.glGetTexImage(ctx, [target, level, format, type, ptr], null, bufSize);
  },
  glGetTextureImage(ctx, [texture, level, format, type, bufSize, ptr]) {
    const gl = ctx.gl;
    const dims = () => {
      const t = gl.textures.get(texture);
      const li = t?.levelInfo?.[level];
      if (!li) return null;
      const d = t.target === GL.GL_TEXTURE_CUBE_MAP ? 6 : t.target === GL.GL_TEXTURE_2D_ARRAY || t.target === GL.GL_TEXTURE_CUBE_MAP_ARRAY ? t.depth
        : t.target === GL.GL_TEXTURE_3D ? Math.max(1, t.depth >> level) : 1;
      const h = t.target === GL.GL_TEXTURE_1D ? 1 : t.target === GL.GL_TEXTURE_1D_ARRAY ? t.depth : li.height;
      return [t, li.width, h, d];
    };
    return packedRead(ctx, ptr, () => {
      const m = dims();
      return m ? texReadSize(gl, m[0], m[0].target, m[1], m[2], m[3], format, type) : 0;
    }, (dst) => gl.glGetTextureImage(texture, level, format, type, bufSize, dst), () => {
      const m = dims();
      return m ? packSegs(gl, m[0], m[0].target, m[1], m[2], m[3], format, type) : null;
    });
  },
  glGetTextureSubImage(ctx, [texture, level, x, y, z, w, h, d, format, type, bufSize, ptr]) {
    const gl = ctx.gl;
    const t = gl.textures.get(texture);
    return packedRead(ctx, ptr, () => (t ? texReadSize(gl, t, t.target, w, h, d, format, type) : 0),
      (dst) => gl.glGetTextureSubImage(texture, level, x, y, z, w, h, d, format, type, bufSize, dst),
      () => (t ? packSegs(gl, t, t.target, w, h, d, format, type) : null));
  },
  glGetCompressedTexImage(ctx, [target, level, ptr]) {
    const gl = ctx.gl;
    const m = () => compressedRead(gl, gl.boundTexture(target, 'size'), target, level);
    return packedRead(ctx, ptr, () => m().size, (dst) => gl.glGetCompressedTexImage(target, level, dst), () => m().segs);
  },
  glGetnCompressedTexImage(ctx, [target, level, bufSize, ptr]) {
    return special.glGetCompressedTexImage(ctx, [target, level, ptr]);
  },
  glGetCompressedTextureImage(ctx, [texture, level, bufSize, ptr]) {
    const gl = ctx.gl;
    const t = gl.textures.get(texture);
    const m = () => compressedRead(gl, t, t?.target ?? 0, level);
    return packedRead(ctx, ptr, () => m().size, (dst) => gl.glGetCompressedTextureImage(texture, level, bufSize, dst), () => m().segs);
  },
  glGetCompressedTextureSubImage(ctx, [texture, level, x, y, z, w, h, d, bufSize, ptr]) {
    const gl = ctx.gl;
    const t = gl.textures.get(texture);
    const m = () => compressedRead(gl, t, t?.target ?? 0, level, [w, h, d]);
    return packedRead(ctx, ptr, () => m().size, (dst) => gl.glGetCompressedTextureSubImage(texture, level, x, y, z, w, h, d, bufSize, dst), () => m().segs);
  },
  // EXT_direct_state_access readbacks: the core command with the texture (unit) made current.
  glGetTextureImageEXT(ctx, [texture, target, level, format, type, ptr]) {
    return ctx.gl.withTexture('glGetTextureImageEXT', texture, target, () => special.glGetTexImage(ctx, [target, level, format, type, ptr])) ?? { outs: [null] };
  },
  glGetMultiTexImageEXT(ctx, [texunit, target, level, format, type, ptr]) {
    return ctx.gl.withUnit('glGetMultiTexImageEXT', texunit, () => special.glGetTexImage(ctx, [target, level, format, type, ptr])) ?? { outs: [null] };
  },
  glGetCompressedTextureImageEXT(ctx, [texture, target, level, ptr]) {
    return ctx.gl.withTexture('glGetCompressedTextureImageEXT', texture, target, () => special.glGetCompressedTexImage(ctx, [target, level, ptr])) ?? { outs: [null] };
  },
  glGetCompressedMultiTexImageEXT(ctx, [texunit, target, level, ptr]) {
    return ctx.gl.withUnit('glGetCompressedMultiTexImageEXT', texunit, () => special.glGetCompressedTexImage(ctx, [target, level, ptr])) ?? { outs: [null] };
  },
  async glGetNamedBufferSubDataEXT(ctx, [buffer, offset, size]) {
    if (!ctx.gl.extBuffer('glGetNamedBufferSubDataEXT', buffer)) return { outs: [null] };
    return special.glGetNamedBufferSubData(ctx, [buffer, offset, size]);
  },
  glGetActiveAttrib(ctx, a) { return activeInfo(ctx, a, 'glGetActiveAttrib'); },
  glGetActiveUniform(ctx, a) { return activeInfo(ctx, a, 'glGetActiveUniform'); },
  glGetTransformFeedbackVarying(ctx, a) { return activeInfo(ctx, a, 'glGetTransformFeedbackVarying'); },
  glGetProgramBinary(ctx, [program, bufSize]) {
    if (bufSizeError(ctx, bufSize, 'glGetProgramBinary')) return { outs: [null, null, null] };
    const [r, err] = errorsDuring(ctx, () => ctx.gl.glGetProgramBinary(program, bufSize));
    if (err || !r) return { outs: [null, null, null] };
    return { outs: [encodeOut([r.binary.length], 'GLsizei'), encodeOut([r.format], 'GLenum'), r.binary] };
  },
  glGetAttachedShaders(ctx, [program, maxCount]) {
    if (bufSizeError(ctx, maxCount, 'glGetAttachedShaders')) return { outs: [null, null] };
    const [r, err] = errorsDuring(ctx, () => ctx.gl.glGetAttachedShaders(program));
    if (err || !r) return { outs: [null, null] };
    const list = r.slice(0, maxCount);
    return { outs: [encodeOut([list.length], 'GLsizei'), encodeOut(list, 'GLuint')] };
  },
  glGetAttachedObjectsARB(ctx, [container, maxCount]) {
    if (bufSizeError(ctx, maxCount, 'glGetAttachedObjectsARB')) return { outs: [null, null] };
    const [r, err] = errorsDuring(ctx, () => ctx.gl.glGetAttachedObjectsARB(container));
    if (err || !r) return { outs: [null, null] };
    const list = r.slice(0, maxCount);
    return { outs: [encodeOut([list.length], 'GLsizei'), encodeOut(list, 'GLuint')] };
  },
  glGetShaderPrecisionFormat(ctx, [st, pt]) {
    const [r, err] = errorsDuring(ctx, () => ctx.gl.glGetShaderPrecisionFormat(st, pt));
    if (err || !r) return { outs: [null, null] };
    return { outs: [encodeOut(r.range, 'GLint'), encodeOut([r.precision], 'GLint')] };
  },
  glGetProgramResourceiv(ctx, [program, iface, index, propCount, props, count]) {
    if (bufSizeError(ctx, count, 'glGetProgramResourceiv')) return { outs: [null, null] };
    const [r, err] = errorsDuring(ctx, () => ctx.gl.glGetProgramResourceiv(program, iface, index, propCount, props));
    if (err || !r) return { outs: [null, null] };
    const list = toList(r).slice(0, count);
    return { outs: [encodeOut([list.length], 'GLsizei'), encodeOut(list, 'GLint')] };
  },
  glGetDebugMessageLog(ctx, [count, bufSize, , , , , , logPtr]) {
    if (bufSizeError(ctx, bufSize, 'glGetDebugMessageLog')) return { ret: 0, outs: [null, null, null, null, null, null] };
    const msgs = ctx.gl.glGetDebugMessageLog(count, logPtr ? bufSize : undefined) ?? [];
    const cols = [[], [], [], [], []];
    const log = [];
    let used = 0;
    for (const m of msgs.slice(0, Math.max(0, count))) {
      const bytes = Buffer.from(m.message + '\0', 'latin1');
      if (logPtr && used + bytes.length > bufSize) break;
      cols[0].push(m.source); cols[1].push(m.type); cols[2].push(m.id); cols[3].push(m.severity); cols[4].push(bytes.length);
      if (logPtr) { log.push(bytes); used += bytes.length; }
    }
    return { ret: cols[0].length, outs: [encodeOut(cols[0], 'GLenum'), encodeOut(cols[1], 'GLenum'), encodeOut(cols[2], 'GLuint'), encodeOut(cols[3], 'GLenum'), encodeOut(cols[4], 'GLsizei'), Buffer.concat(log)] };
  },
};

function activeInfo(ctx, [program, index, bufSize], fn) {
  if (bufSizeError(ctx, bufSize, fn)) return { outs: [null, null, null, null] };
  const [r, err] = errorsDuring(ctx, () => ctx.gl[fn](program, index));
  if (err || !r) return { outs: [null, null, null, null] };
  const [len, name] = stringOut(r.name, bufSize);
  return { outs: [len, encodeOut([r.size], 'GLint'), encodeOut([r.type], 'GLenum'), name] };
}

// Compatibility profile queries that write client memory or, with a pixel pack buffer bound, the
// buffer at the offset passed as the pointer (glGet[n]PolygonStipple, glGet[n]PixelMap*).
function packedQuery(ctx, ptr, elem, call) {
  const gl = ctx.gl;
  if (bound(gl, PACK())) {
    call(ptr);
    return { outs: [null] };
  }
  const [r, err] = errorsDuring(ctx, () => call(undefined));
  return { outs: [err || r === undefined ? null : encodeOut(r, elem)] };
}
special.glGetPolygonStipple = (ctx, [ptr]) => packedQuery(ctx, ptr, 'GLubyte', (p) => ctx.gl.glGetPolygonStipple(p));
special.glGetnPolygonStipple = (ctx, [bufSize, ptr]) => packedQuery(ctx, ptr, 'GLubyte', (p) => ctx.gl.glGetnPolygonStipple(bufSize, p));
for (const [sfx, elem] of [['fv', 'GLfloat'], ['uiv', 'GLuint'], ['usv', 'GLushort']]) {
  special[`glGetPixelMap${sfx}`] = (ctx, [map, ptr]) => packedQuery(ctx, ptr, elem, (p) => ctx.gl[`glGetPixelMap${sfx}`](map, p));
  special[`glGetnPixelMap${sfx}`] = (ctx, [map, bufSize, ptr]) => packedQuery(ctx, ptr, elem, (p) => ctx.gl[`glGetnPixelMap${sfx}`](map, bufSize, p));
}

// Imaging subset (ARB_imaging) images: client memory or a pixel pack buffer offset.
special.glGetColorTable = (ctx, [target, format, type, ptr]) => packedQuery(ctx, ptr, 'GLubyte', (p) => ctx.gl.glGetColorTable(target, format, type, p));
special.glGetnColorTable = (ctx, [target, format, type, bufSize, ptr]) => packedQuery(ctx, ptr, 'GLubyte', (p) => ctx.gl.glGetnColorTable(target, format, type, bufSize, p));
special.glGetConvolutionFilter = (ctx, [target, format, type, ptr]) => packedQuery(ctx, ptr, 'GLubyte', (p) => ctx.gl.glGetConvolutionFilter(target, format, type, p));
special.glGetnConvolutionFilter = (ctx, [target, format, type, bufSize, ptr]) => packedQuery(ctx, ptr, 'GLubyte', (p) => ctx.gl.glGetnConvolutionFilter(target, format, type, bufSize, p));
special.glGetHistogram = (ctx, [target, reset, format, type, ptr]) => packedQuery(ctx, ptr, 'GLubyte', (p) => ctx.gl.glGetHistogram(target, !!reset, format, type, p));
special.glGetnHistogram = (ctx, [target, reset, format, type, bufSize, ptr]) => packedQuery(ctx, ptr, 'GLubyte', (p) => ctx.gl.glGetnHistogram(target, !!reset, format, type, bufSize, p));
special.glGetMinmax = (ctx, [target, reset, format, type, ptr]) => packedQuery(ctx, ptr, 'GLubyte', (p) => ctx.gl.glGetMinmax(target, !!reset, format, type, p));
special.glGetnMinmax = (ctx, [target, reset, format, type, bufSize, ptr]) => packedQuery(ctx, ptr, 'GLubyte', (p) => ctx.gl.glGetnMinmax(target, !!reset, format, type, bufSize, p));
function separableFilter(ctx, rowPtr, colPtr, call) {
  if (bound(ctx.gl, PACK())) {
    call(rowPtr, colPtr);
    return { outs: [null, null, null] };
  }
  const [r, err] = errorsDuring(ctx, () => call(undefined, undefined));
  return { outs: err || !r ? [null, null, null] : [r.row ?? null, r.column ?? null, null] };
}
special.glGetSeparableFilter = (ctx, [target, format, type, rowPtr, colPtr]) =>
  separableFilter(ctx, rowPtr, colPtr, (r, c) => ctx.gl.glGetSeparableFilter(target, format, type, r, c));
special.glGetnSeparableFilter = (ctx, [target, format, type, rowBufSize, rowPtr, columnBufSize, colPtr]) =>
  separableFilter(ctx, rowPtr, colPtr, (r, c) => ctx.gl.glGetnSeparableFilter(target, format, type, rowBufSize, r, columnBufSize, c));

// ARB_robustness / KHR_robustness names of the GL 4.5 robust queries (gl.xml does not alias most of them).
for (const n of Object.keys(special)) {
  if (/^gl(Getn|Readn)/.test(n)) for (const sfx of ['ARB', 'KHR']) special[`${n}${sfx}`] ??= special[n];
}

for (const n of STRING_OUT) {
  special[n] = (ctx, a) => {
    const cmd = byName.get(n);
    const bufSize = a[cmd.bufSizeIdx];
    if (bufSizeError(ctx, bufSize, n)) return { outs: [null, null] };
    const args = cmd.jsIdx.filter((i) => i !== cmd.bufSizeIdx).map((i) => a[i]);
    const [r, err] = errorsDuring(ctx, () => ctx.gl[n](...args));
    if (err) return { outs: [null, null] };
    // KHR_debug: a label query without a buffer (bufSize 0, label NULL) returns the label's length.
    if (bufSize === 0 && (n === 'glGetObjectLabel' || n === 'glGetObjectPtrLabel')) return { outs: [encodeOut([Buffer.byteLength(r ?? '', 'latin1')], 'GLsizei'), null] };
    return { outs: stringOut(r ?? '', bufSize) };
  };
}

for (const [n, sfx] of [['glGetQueryObjectiv', 'iv'], ['glGetQueryObjectuiv', 'uiv'], ['glGetQueryObjecti64v', 'i64v'], ['glGetQueryObjectui64v', 'ui64v']]) {
  special[n] = async (ctx, [id, pname, ptr]) => {
    const gl = ctx.gl;
    const q = gl.queries.get(id);
    if (pname === GL.GL_QUERY_RESULT && q && q.everBound && !q.active && !q.available && (q.pending || q.slots?.length)) {
      await Promise.race([gl.glGetQueryObjectAsync(id), new Promise((r) => setTimeout(r, 20000))]);
    }
    const qb = bound(gl, GL.GL_QUERY_BUFFER);
    if (qb) {
      gl[`glGetQueryBufferObject${sfx}`](id, qb.name, pname, ptr);
      return { outs: [null] };
    }
    const [r, err] = errorsDuring(ctx, () => gl[n](id, pname));
    return { outs: [err ? null : encodeOut(r, byName.get(n).params[2].elem)] };
  };
}

// --- client memory (compatibility profile client-side arrays) ---
const PROBE_REPLY = { nOutBlobs: 1, ret: 'GLint' };
function readClientMemory(ctx, addr, len) {
  for (const m of ctx.clientMem) {
    if (addr >= m.addr && addr + len <= m.addr + m.bytes.length) return m.bytes.subarray(addr - m.addr, addr - m.addr + len);
  }
  if (ctx.probeMissing) ctx.probeMissing.push([addr, len]);
  return null;
}
function clientProbe(ctx, cmd, a) {
  const gl = ctx.gl;
  if (!gl?.clientMemoryProbe) return { ret: 0, outs: [null] };
  ctx.probeMissing = [];
  quietly(ctx, () => gl.clientMemoryProbe(cmd.name, cmd.jsIdx.map((i) => a[i])));
  const missing = ctx.probeMissing;
  ctx.probeMissing = null;
  const out = Buffer.alloc(missing.length * 16);
  missing.forEach(([addr, len], i) => { out.writeBigUInt64LE(BigInt(addr), i * 16); out.writeBigUInt64LE(BigInt(len), i * 16 + 8); });
  return { ret: missing.length, outs: [out] };
}

// --- dispatch ---
async function execute(ctx, cmd, a) {
  const h = special[cmd.name];
  if (h) {
    if (!ctx.gl && cmd.name !== '__create') throw new Error('no context');
    let r = h(ctx, a, cmd);
    if (r instanceof Promise) r = await r;
    return r;
  }
  const gl = ctx.gl;
  const f = gl[cmd.name];
  if (typeof f !== 'function') {
    // (The client only sends implemented commands; kept for robustness.)
    ctx.unimpl.set(cmd.name, (ctx.unimpl.get(cmd.name) ?? 0) + 1);
    gl.error(GL.GL_INVALID_OPERATION, `${cmd.name}: not implemented`);
    return {};
  }
  const args = cmd.jsIdx.map((i) => a[i]);
  if (cmd.outIdx.length === 0) {
    let r = f.apply(gl, args);
    if (r instanceof Promise) r = await r;
    return { ret: r };
  }
  const before = ctx.errorCount;
  let r = f.apply(gl, args);
  if (r instanceof Promise) r = await r;
  if (cmd.outIdx.length > 1) throw new Error(`${cmd.name}: several outputs need a dedicated handler`);
  return { outs: [ctx.errorCount !== before ? null : encodeOut(r, cmd.params[cmd.outIdx[0]].elem)] };
}

// Program interface queries whose result the client may reuse (reply flag REPLY_CACHEABLE) until it sends a command
// outside this set: their result depends only on program objects, which only other commands change. Piglit
// shader_runner checks every "active uniform" line by fetching each active uniform in turn (and glGetError after
// each), O(uniforms^2) round trips for the generated UBO tests.
const CACHEABLE_QUERIES = new Set(['glGetActiveUniform', 'glGetActiveUniformName', 'glGetActiveUniformsiv', 'glGetUniformLocation',
  'glGetActiveAttrib', 'glGetAttribLocation', 'glGetUniformIndices', 'glGetActiveUniformBlockiv', 'glGetActiveUniformBlockName',
  'glGetUniformBlockIndex', 'glGetProgramResourceIndex', 'glGetProgramResourceName', 'glGetProgramResourceiv',
  'glGetProgramResourceLocation', 'glGetProgramResourceLocationIndex', 'glGetProgramInterfaceiv', 'glGetFragDataLocation',
  'glGetFragDataIndex', 'glGetProgramiv']);
const GL_COMPLETION_STATUS = 0x91b1;
/** Reply flags (second header word, with the debug message count), for clients that set REQUEST_FLAGS_OK. */
const REPLY_CACHEABLE = 0x80000000;
const REPLY_ERRORS_CLEAR = 0x40000000;
const REQUEST_FLAGS_OK = 0x20000000;

const REPLY_COPY_MAX = 1 << 20;

function reply(ctx, cmd, res, flags = 0) {
  const outs = res?.outs ?? [];
  const parts = [];
  let size = 16;
  // A blob may come with the byte ranges of it to store (res.segs[i], pixel packs with gaps): the shim then leaves
  // the other client bytes alone. The count goes in the blob header's second word, the ranges after the bytes.
  const segs = [];
  for (let i = 0; i < cmd.nOutBlobs; i++) {
    let o = outs[i];
    if (o && !(o instanceof Uint8Array)) o = new Uint8Array(o.buffer, o.byteOffset, o.byteLength);
    parts.push(o ?? null);
    const sg = o ? res?.segs?.[i] ?? null : null;
    segs.push(sg);
    size += 8 + (o ? (o.length + 7) & ~7 : 0) + (sg ? sg.length * 8 : 0);
  }
  const dbg = ctx.debugQueue.splice(0);
  const dbgBytes = dbg.map((m) => Buffer.from(m.message, 'latin1'));
  for (const b of dbgBytes) size += 24 + ((b.length + 7) & ~7);
  // Large blobs (texture readbacks of up to 1 GiB) are written as they are, not copied into the reply buffer.
  let bigBytes = 0;
  for (const p of parts) if (p && p.length >= REPLY_COPY_MAX) bigBytes += (p.length + 7) & ~7;
  const out = Buffer.alloc(size - bigBytes);
  const pieces = [];
  let start = 0;
  out.writeUInt32LE(size, 0);
  out.writeUInt32LE((dbg.length | (dbg.length ? flags & ~REPLY_CACHEABLE : flags)) >>> 0, 4);
  encodeRet(res?.ret, cmd.ret).copy(out, 8);
  let o = 16;
  parts.forEach((p, i) => {
    const sg = segs[i];
    out.writeUInt32LE(p ? p.length : 0xffffffff, o);
    out.writeUInt32LE(sg ? sg.length : 0, o + 4);
    o += 8;
    if (p && p.length >= REPLY_COPY_MAX) {
      pieces.push(out.subarray(start, o), p);
      if (p.length & 7) pieces.push(Buffer.alloc(8 - (p.length & 7)));
      start = o;
    } else if (p) { out.set(p, o); o += (p.length + 7) & ~7; }
    if (sg) for (const [off, len] of sg) { out.writeUInt32LE(off, o); out.writeUInt32LE(len, o + 4); o += 8; }
  });
  dbg.forEach((m, i) => {
    out.writeUInt32LE(m.source >>> 0, o); out.writeUInt32LE(m.type >>> 0, o + 4); out.writeUInt32LE(m.id >>> 0, o + 8); out.writeUInt32LE(m.severity >>> 0, o + 12);
    out.writeUInt32LE(dbgBytes[i].length, o + 16);
    o += 24;
    out.set(dbgBytes[i], o);
    o += (dbgBytes[i].length + 7) & ~7;
  });
  if (!pieces.length) {
    ctx.sock.write(out);
    return;
  }
  pieces.push(out.subarray(start, o));
  ctx.sock.cork();
  for (const x of pieces) if (x.length) ctx.sock.write(x);
  ctx.sock.uncork();
}

function trace(cmd, a) {
  const s = a.map((v, i) => {
    const p = cmd.params[i];
    if (v === undefined) return '_';
    if (ArrayBuffer.isView(v)) return `<${v.constructor.name}:${v.length}${v.length <= 16 ? ' ' + Array.from(v).join(',') : ''}>`;
    if (typeof v === 'string') return JSON.stringify(v.length > 200 ? v.slice(0, 200) + '...' : v);
    if (Array.isArray(v)) return `[${v.length}]`;
    if (p.kind === 'u' && typeof v === 'number' && v > 255) return `0x${v.toString(16)}`;
    return String(v);
  });
  fs.writeSync(traceFd, `${cmd.name}(${s.join(', ')})\n`);
}

async function pump(ctx) {
  if (ctx.busy) return;
  ctx.busy = true;
  try {
    while (!ctx.closed && ctx.len - ctx.pos >= 8) {
      const buf = ctx.buf;
      const head = buf.readUInt32LE(ctx.pos);
      const total = buf.readUInt32LE(ctx.pos + 4);
      if (ctx.len - ctx.pos < total) break;
      const id = head & 0x1fffffff;
      const flagsOk = (head & REQUEST_FLAGS_OK) !== 0;
      const sync = (head & 0x80000000) !== 0;
      const probe = (head & 0x40000000) !== 0;
      const cmd = commands[id];
      if (!cmd) throw new Error(`unknown command id ${id}`);
      const [a] = decode(cmd, buf, ctx.pos + 8);
      ctx.pos += total;
      ctx.calls++;
      if (traceFd !== null && !traceErrorsOnly) trace(cmd, a);
      let res = null;
      let replyFlags = 0;
      currentCtx = ctx;
      try {
        if (probe) {
          res = clientProbe(ctx, cmd, a);
          reply(ctx, PROBE_REPLY, res);
          continue;
        }
        const before = ctx.errorCount;
        res = await execute(ctx, cmd, a);
        if (!cmd.internal && ctx.clientMem.length) ctx.clientMem = [];
        if (sync && flagsOk) {
          if (CACHEABLE_QUERIES.has(cmd.name) && ctx.errorCount === before && !(cmd.name === 'glGetProgramiv' && a[1] === GL_COMPLETION_STATUS)) replyFlags = REPLY_CACHEABLE;
          if (ctx.gl && !ctx.gl.errorFlags?.length) replyFlags |= REPLY_ERRORS_CLEAR;
        }
      } catch (e) {
        ctx.exceptions.set(cmd.name, (ctx.exceptions.get(cmd.name) ?? 0) + 1);
        warnOnce(cmd.name, `[native] ${cmd.name} threw: ${e?.stack ?? e}`);
        if (traceFd !== null) fs.writeSync(traceFd, `  !! exception ${e?.message ?? e}\n`);
      }
      if (sync) reply(ctx, cmd, res, replyFlags);
    }
  } catch (e) {
    console.error('[native] protocol error:', e);
    ctx.sock.destroy();
  } finally {
    ctx.busy = false;
  }
  if (ctx.paused && (ctx.len - ctx.pos < MAX_QUEUED / 2 || !headComplete(ctx))) { ctx.paused = false; ctx.sock.resume(); }
  if (!ctx.closed && ctx.len - ctx.pos >= 8) {
    const total = ctx.buf.readUInt32LE(ctx.pos + 4);
    if (ctx.len - ctx.pos >= total) void pump(ctx);
  }
}

function onData(ctx, chunk) {
  if (ctx.len + chunk.length > ctx.buf.length) {
    const live = ctx.len - ctx.pos;
    if (!ctx.busy && live + chunk.length <= ctx.buf.length) {
      ctx.buf.copy(ctx.buf, 0, ctx.pos, ctx.len);
    } else {
      const nb = Buffer.alloc(Math.max(ctx.buf.length * 2, live + chunk.length + (1 << 20)));
      ctx.buf.copy(nb, 0, ctx.pos, ctx.len);
      ctx.buf = nb;
    }
    ctx.len = live;
    ctx.pos = 0;
  }
  chunk.copy(ctx.buf, ctx.len);
  ctx.len += chunk.length;
  // Backpressure: a client that never waits (no round trips) must not grow the queue without bound. Only while
  // the first queued message is complete: a single message larger than the limit (a 128 MiB glUnmapBuffer write)
  // must still arrive, or neither side ever proceeds (piglit max-ssbo-size timed out).
  if (ctx.len - ctx.pos > MAX_QUEUED && !ctx.paused && headComplete(ctx)) { ctx.paused = true; ctx.sock.pause(); }
  void pump(ctx);
}
const MAX_QUEUED = 64 << 20;
/** The first queued message has arrived completely. */
function headComplete(ctx) {
  return ctx.len - ctx.pos >= 8 && ctx.len - ctx.pos >= ctx.buf.readUInt32LE(ctx.pos + 4);
}

const top = (m, n) => Object.fromEntries([...m].sort((a, b) => b[1] - a[1]).slice(0, n));
function writeStats(ctx) {
  if (!statsPath || !ctx.info) return;
  const rec = { time: new Date().toISOString(), server: process.pid, ctx: ctx.id, ...ctx.info, calls: ctx.calls, swaps: ctx.swaps,
    unimplemented: Object.fromEntries(ctx.unimpl), unmarshalable: Object.fromEntries(ctx.unmarsh), exceptions: Object.fromEntries(ctx.exceptions),
    glErrors: top(ctx.errorStats, 20), gpuErrors: ctx.gpuErrors, gpuErrorMessages: [...ctx.gpuErrorMsgs],
    gpuPeakMiB: Math.round((ctx.gpuPeak ?? 0) / 1048576), notes: ctx.notes };
  fs.appendFileSync(statsPath, JSON.stringify(rec) + '\n');
}

// TWILIGHT_NATIVE_MEMLOG=<file>: one line per closed connection with the process memory (RSS, V8 heap, external),
// the live contexts / client processes and drawables (leak hunting). TWILIGHT_NATIVE_MEMLOG_GC=1 collects garbage first.
const memLogFd = process.env.TWILIGHT_NATIVE_MEMLOG ? fs.openSync(process.env.TWILIGHT_NATIVE_MEMLOG, 'a') : null;
const forceGc = process.env.TWILIGHT_NATIVE_MEMLOG_GC
  ? (await import('node:v8')).default.setFlagsFromString('--expose-gc') ?? (await import('node:vm')).default.runInNewContext('gc')
  : null;
function memLog(what, ctx) {
  forceGc?.();
  const m = process.memoryUsage();
  const mb = (n) => Math.round(n / 1048576);
  let surfaces = 0;
  for (const p of processes.values()) surfaces += p.surfaces.size;
  fs.writeSync(memLogFd, `${Date.now()} ${what} ctx=${ctx.id} open=${open} contexts=${contexts.size} processes=${processes.size} surfaces=${surfaces} ` +
    `rss=${mb(m.rss)} heapUsed=${mb(m.heapUsed)} heapTotal=${mb(m.heapTotal)} external=${mb(m.external)} arrayBuffers=${mb(m.arrayBuffers)}\n`);
}

let open = 0;
let closedCount = 0;
let exitPending = false;
/**
 * Exit an idle server (recycling). The socket path goes first (new clients wait for the restarted server); a
 * client that connected just before (pool lease handed over as the previous client exited, its connection still
 * in the backlog) is served instead of being reset ("read from server failed: Connection reset by peer").
 */
function exitWhenIdle() {
  if (exitPending || inproc) return;
  exitPending = true;
  try { fs.unlinkSync(socketPath); } catch { /* ignore */ }
  setTimeout(() => {
    if (open === 0) process.exit(0);
    exitPending = false; // the clients that came in exit it when they leave
  }, 250);
}
/** Serves one client connection (a socket, or the in-process transport). */
function attach(sock) {
  open++;
  const ctx = new Ctx(sock);
  sock.on('data', (chunk) => onData(ctx, chunk));
  let done = false;
  const finish = () => {
    if (done) return;
    done = true;
    ctx.closed = true;
    try { writeStats(ctx); } catch (e) { console.error('[native] stats:', e); }
    for (const n of [...(ctx.shared?.keys() ?? [])]) closeShared(ctx, n);
    if (ctx.gl) ctx.gl.onCoherentMapUpdate = null;
    releaseContext(ctx);
    // The connection's buffers go now: whatever may still reference the record (a pending promise) keeps a few bytes.
    ctx.buf = EMPTY;
    ctx.len = ctx.pos = 0;
    ctx.clientMem = [];
    ctx.pulled = null;
    open--;
    closedCount++;
    if (memLogFd !== null) memLog('close', ctx);
    // Recycle a server that holds much memory once it is idle (V8 / Tint caches, leaks).
    const big = recycleRss > 0 && process.memoryUsage().rss > recycleRss;
    if (((maxClients > 0 && closedCount >= maxClients) || poisoned || big) && open === 0) exitWhenIdle();
  };
  sock.on('close', finish);
  sock.on('error', () => { ctx.closed = true; });
}

if (inproc) {
  // In-process mode (tools/native/src/inproc.cpp embeds Node in the program): each GL context is a connection whose
  // bytes the shim hands over with data() and whose replies reach it through write() calls, synchronously.
  inproc.connect = (write) => {
    const sock = new events.EventEmitter();
    sock.write = (b) => { write(b); return true; };
    sock.cork = sock.uncork = sock.pause = sock.resume = () => {};
    sock.destroy = () => sock.emit('close');
    attach(sock);
    return { data: (bytes) => sock.emit('data', bytes), close: () => sock.emit('close') };
  };
  inproc.ready = true;
} else {
  const server = net.createServer(attach);
  try { fs.unlinkSync(socketPath); } catch { /* not there */ }
  server.listen(socketPath, () => {
    console.error(`[native] listening on ${socketPath}`);
    if (process.send) process.send('ready');
  });
  for (const sig of ['SIGINT', 'SIGTERM']) process.on(sig, () => { try { fs.unlinkSync(socketPath); } catch { /* ignore */ } process.exit(0); });
}
process.on('exit', () => {
  if (inproc && !process.env.TWILIGHT_NATIVE_VERBOSE) return;
  exiting = true;
  if (devicesLost) console.error(`[server] devices lost: ${devicesLost}`);
  const c = defaultGPUObjectCache(device);
  console.error(`[server] shared GPU objects: ${JSON.stringify(c.stats)} ${JSON.stringify(c.size)}`);
});
