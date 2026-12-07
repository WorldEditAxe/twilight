// twilight glcts server: executes the GL calls forwarded by the glcts "wgpu" platform
// (tools/glcts/platform) on twilight GL46 contexts (WebGPU through Dawn).
//
// Usage: node tools/glcts/server.mjs [--socket /tmp/twilight-glcts.sock]
// Environment:
//   TWILIGHT_ROOT        repository root holding dist/ (default: ../.. from this file)
//   GLCTS_TRACE=file     log every call (GLCTS_TRACE_ERRORS=1: GL errors with messages only)
//   GLCTS_ADAPTER_INFO=1 print the adapter in use
// One connection = one GL context. Calls run strictly in order; asynchronous twilight
// entry points (readbacks, maps, query results, fences) are awaited before replying.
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
const { clientImageSize, clientPixelSize, defaultPixelStore } = await imp('dist/gl/formats.js');

const argv = process.argv.slice(2);
const socketPath = argv.includes('--socket') ? argv[argv.indexOf('--socket') + 1] : (process.env.TWILIGHT_GLCTS_SOCKET ?? '/tmp/twilight-glcts.sock');

// --- WebGPU device (the instance and adapter must stay referenced or Dawn crashes on GC) ---
const gpu = create([]);
const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
if (!adapter) throw new Error('no WebGPU adapter');
if (process.env.GLCTS_ADAPTER_INFO) console.error('adapter:', adapter.info.vendor, adapter.info.architecture, adapter.info.description);
const device = await requestGL46Device(adapter);
globalThis.__wgpuKeepAlive = [gpu, adapter, device];
events.setMaxListeners(0, device); // one uncapturederror listener per GL46 context
let gpuErrors = 0;
device.addEventListener('uncapturederror', (e) => {
  if (gpuErrors++ < 50) console.error('[webgpu error]', e.error.message.slice(0, 2000));
});
device.lost.then((info) => {
  console.error('[webgpu] device lost:', info.reason, info.message);
  process.exit(3);
});

// --- command table ---
const commands = JSON.parse(fs.readFileSync(path.join(here, 'commands.json'), 'utf8'));
for (const c of commands) {
  c.jsIdx = [];
  c.outIdx = [];
  c.params.forEach((p, i) => {
    if (p.kind === 'out' || p.kind === 'pout') c.outIdx.push(i);
    else if (p.kind !== 'x') c.jsIdx.push(i);
  });
  c.nOutBlobs = c.nOuts || c.outIdx.length;
  c.bufSizeIdx = c.params.findIndex((p) => p.name === 'bufSize' || p.name === 'bufsize');
}
const byName = new Map(commands.map((c) => [c.name, c]));

const traceFd = process.env.GLCTS_TRACE ? fs.openSync(process.env.GLCTS_TRACE, 'w') : null;
const traceErrorsOnly = !!process.env.GLCTS_TRACE_ERRORS;
const warned = new Map();
function warnOnce(key, msg) {
  const n = warned.get(key) ?? 0;
  warned.set(key, n + 1);
  if (n < 3) console.error(msg);
}

// --- decoding ---
const ELEM_ARRAY = { GLfloat: Float32Array, GLdouble: Float64Array, GLint: Int32Array, GLsizei: Int32Array, GLuint: Uint32Array, GLenum: Uint32Array,
  GLbitfield: Uint32Array, GLshort: Int16Array, GLushort: Uint16Array, GLbyte: Int8Array, GLubyte: Uint8Array, GLboolean: Uint8Array, GLchar: Uint8Array, void: Uint8Array };
const ELEM64 = new Set(['GLint64', 'GLintptr', 'GLsizeiptr', 'ptr', 'GLuint64']);

function u64(buf, o) { return buf.readUInt32LE(o + 4) * 4294967296 + buf.readUInt32LE(o); }
function i64(buf, o) { return buf.readInt32LE(o + 4) * 4294967296 + buf.readUInt32LE(o); }

function bytesToTyped(bytes, elem) {
  // 64-bit integer arrays (glUniform*i64vARB ...): exact bigints.
  if (elem === 'GLint64' || elem === 'GLuint64') {
    const n = bytes.length >> 3;
    const copy = new Uint8Array(n * 8);
    copy.set(bytes.subarray(0, n * 8));
    return elem === 'GLint64' ? new BigInt64Array(copy.buffer) : new BigUint64Array(copy.buffer);
  }
  if (ELEM64.has(elem)) {
    const n = bytes.length >> 3;
    const out = new Array(n);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, n * 8);
    for (let i = 0; i < n; i++) out[i] = elem === 'GLuint64' ? Number(dv.getBigUint64(i * 8, true)) : Number(dv.getBigInt64(i * 8, true));
    return out;
  }
  const T = ELEM_ARRAY[elem] ?? Uint8Array;
  return new T(bytes.buffer, bytes.byteOffset, Math.floor(bytes.length / T.BYTES_PER_ELEMENT));
}

// Decodes one message's parameters. Returns [values, nextOffset].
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
  if (elem === 'void' || elem === 'GLchar' || elem === 'GLubyte') {
    if (typeof r === 'string') return Buffer.from(r, 'latin1');
    if (r instanceof Uint8Array) return r;
    if (ArrayBuffer.isView(r)) return new Uint8Array(r.buffer, r.byteOffset, r.byteLength);
  }
  const list = toList(r);
  const size = ELEM64.has(elem) || elem === 'GLdouble' ? 8 : elem === 'GLshort' || elem === 'GLushort' ? 2 : (elem === 'GLboolean' || elem === 'GLubyte' || elem === 'GLbyte') ? 1 : 4;
  const out = Buffer.alloc(list.length * size);
  for (let i = 0; i < list.length; i++) {
    let v = list[i];
    if (typeof v === 'boolean') v = v ? 1 : 0;
    if (typeof v === 'bigint' && size === 8 && elem !== 'GLdouble') {
      out.writeBigUInt64LE(BigInt.asUintN(64, v), i * size);
      continue;
    }
    if (typeof v === 'bigint') v = Number(v);
    if (typeof v !== 'number' || Number.isNaN(v) && elem !== 'GLfloat' && elem !== 'GLdouble') v = 0;
    const o = i * size;
    switch (elem) {
    case 'GLfloat': out.writeFloatLE(v, o); break;
    case 'GLdouble': out.writeDoubleLE(v, o); break;
    case 'GLboolean': out.writeUInt8(v ? 1 : 0, o); break;
    case 'GLbyte': case 'GLubyte': out.writeUInt8(Math.round(v) & 0xff, o); break;
    case 'GLshort': case 'GLushort': out.writeUInt16LE(Math.round(v) & 0xffff, o); break;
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
  if (r === null || r === undefined) return b; // (hand-written handlers may return values for void GL calls)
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
class Ctx {
  constructor(sock) {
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
    this.clientMem = []; // OpenGL ES client memory sent for the next command (__clientData)
    this.probeMissing = null;
  }
}

// --- OpenGL ES client-side arrays ---
const PROBE_REPLY = { nOutBlobs: 1, ret: 'GLint' };
function readClientMemory(ctx, addr, len) {
  for (const m of ctx.clientMem) {
    if (addr >= m.addr && addr + len <= m.addr + m.bytes.length) return m.bytes.subarray(addr - m.addr, addr - m.addr + len);
  }
  if (ctx.probeMissing) ctx.probeMissing.push([addr, len]);
  return null;
}
// The client memory ranges a draw would read that were not sent yet (u64 address, u64 length pairs).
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

const PACK = () => GL.GL_PIXEL_PACK_BUFFER;
// GL_ELEMENT_ARRAY_BUFFER is vertex array object state in GL46 (not in bufferBindings).
const bound = (gl, target) => (target === GL.GL_ELEMENT_ARRAY_BUFFER ? gl.currentVertexArray?.elementBuffer ?? null : gl.bufferBindings.get(target) ?? null);

// Runs fn and reports whether it generated a GL error.
function errorsDuring(ctx, fn) {
  const before = ctx.errorCount;
  const r = fn();
  if (r instanceof Promise) return r.then((v) => [v, ctx.errorCount !== before]);
  return [r, ctx.errorCount !== before];
}

// Evaluate state queries without leaving errors behind (used to size readbacks).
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

// GPU-produced buffer contents must be read back before synchronous CPU-side use by twilight.
async function ensureShadow(gl, b) {
  if (!b || !b.gpu || b.size === 0 || (b.shadow && b.shadowValid) || b.mapped) return;
  const data = await gl.readGPUBuffer(b.gpu, 0, Math.ceil(b.size / 4) * 4);
  if (!b.shadow || b.shadow.length !== b.size) b.shadow = new Uint8Array(b.size);
  b.shadow.set(data.subarray(0, b.size));
  b.shadowValid = true;
}

const isCubeFace = (t) => t >= GL.GL_TEXTURE_CUBE_MAP_POSITIVE_X && t <= GL.GL_TEXTURE_CUBE_MAP_NEGATIVE_Z;

// Pack layout of a texture image readback (mirrors getTexImageImpl): extent and pack store.
function texReadLayout(gl, t, target, w, h, d, format, type) {
  const layers = isCubeFace(target) || t.target === GL.GL_TEXTURE_1D_ARRAY ? 1 : d;
  const store = { ...gl.packStore };
  if (t.target !== GL.GL_TEXTURE_3D && t.target !== GL.GL_TEXTURE_2D_ARRAY && t.target !== GL.GL_TEXTURE_CUBE_MAP_ARRAY && !(t.target === GL.GL_TEXTURE_CUBE_MAP && !isCubeFace(target))) {
    store.imageHeight = 0;
    store.skipImages = 0;
  }
  return { w, h, d: layers, format, type, store };
}
// Bytes twilight writes for a texture image readback.
function texReadSize(gl, t, target, w, h, d, format, type) {
  const L = texReadLayout(gl, t, target, w, h, d, format, type);
  return L.w > 0 && L.h > 0 && L.d > 0 ? clientImageSize(L.w, L.h, L.d, format, type, L.store) : 0;
}
// Client bytes of a compressed upload: imageSize, or the span the unpack state selects when the compressed
// block parameters are set (mirrors compressedUpload in context-resources.ts).
function compressedClientSize(st, dims, w, h, d, imageSize) {
  const [cbw, cbh, cbd, cbs] = st.compressedBlock ?? [0, 0, 0, 0];
  if (!cbs || !cbw || (dims >= 2 && !cbh) || (dims === 3 && !cbd) || w <= 0 || h <= 0 || d <= 0) return imageSize;
  const bh = cbh || 1;
  const rowBytes = Math.ceil((st.rowLength || w) / cbw) * cbs;
  const imageBytes = Math.ceil(((dims === 3 && st.imageHeight) || h) / bh) * rowBytes;
  const start = Math.floor(st.skipPixels / cbw) * cbs + Math.floor(st.skipRows / bh) * rowBytes + (dims === 3 ? Math.floor(st.skipImages / cbd) * imageBytes : 0);
  const span = start + (Math.ceil(d / (dims === 3 ? cbd : 1)) - 1) * imageBytes + (Math.ceil(h / bh) - 1) * rowBytes + Math.ceil(w / cbw) * cbs;
  return Math.max(imageSize, span);
}
// Pack layout of a glReadPixels: only the part of the rectangle inside the read buffer is written.
function readLayout(gl, x, y, w, h, format, type) {
  const c = gl.lastReadClip;
  const store = { ...gl.packStore, imageHeight: 0, skipImages: 0 };
  if (!c) return { w, h, d: 1, format, type, store };
  return { w: c.w, h: c.h, d: 1, format, type, store: { ...store, skipPixels: store.skipPixels + c.dx, skipRows: store.skipRows + c.dy, rowLength: store.rowLength || w } };
}
// Byte ranges a pack operation writes (GL 4.6 §8.4.4.1 layout): the rows of every image.
function packSegments({ w, h, d, format, type, store }) {
  const ps = clientPixelSize(format, type);
  if (!ps || w <= 0 || h <= 0 || d <= 0) return [];
  const a = store.alignment > 0 ? store.alignment : 1;
  const rowStride = Math.ceil((ps * (store.rowLength > 0 ? store.rowLength : w)) / a) * a;
  const imageStride = rowStride * (store.imageHeight > 0 ? store.imageHeight : h);
  const start = store.skipPixels * ps + store.skipRows * rowStride + store.skipImages * imageStride;
  const segs = [];
  for (let z = 0; z < d; z++) {
    for (let y = 0; y < h; y++) {
      const off = start + z * imageStride + y * rowStride;
      const last = segs[segs.length - 1];
      if (last && last[0] + last[1] === off) last[1] += w * ps;
      else segs.push([off, w * ps]);
    }
  }
  return segs;
}
// Bytes of a compressed readback: a region (w, h, d) or, without one, the whole level of the target
// (every layer / slice / face; one face for a cube map face target).
function compressedReadSize(gl, t, level, target = t?.target, region = null) {
  const c = t?.info?.compressed;
  if (!c) return 0;
  if (region) return Math.ceil(region[0] / c.blockWidth) * Math.ceil(region[1] / c.blockHeight) * Math.max(0, region[2]) * c.blockBytes;
  const lw = Math.max(1, t.width >> level), lh = Math.max(1, t.height >> level);
  const layers = isCubeFace(target) ? 1 : t.target === GL.GL_TEXTURE_CUBE_MAP ? 6 : t.target === GL.GL_TEXTURE_3D ? Math.max(1, t.depth >> level)
    : t.target === GL.GL_TEXTURE_2D_ARRAY || t.target === GL.GL_TEXTURE_CUBE_MAP_ARRAY ? t.depth : 1;
  return Math.ceil(lw / c.blockWidth) * Math.ceil(lh / c.blockHeight) * layers * c.blockBytes;
}

// Pixel-pack readback helper: `sizeOf()` gives the client byte count when no pack buffer is bound. With
// `layoutOf()` (the pack extent and store) and a bridge that supports it, only the bytes the pack layout
// writes are sent back as segments, so skipped / padding bytes keep their client contents.
async function packedRead(ctx, ptr, sizeOf, run, layoutOf = null) {
  const gl = ctx.gl;
  if (bound(gl, PACK())) {
    await run(ptr);
    return { outs: [null] };
  }
  const n = quietly(ctx, sizeOf) ?? 0;
  const dst = new Uint8Array(Math.max(0, n));
  const [, err] = await errorsDuring(ctx, () => run(dst));
  if (err) return { outs: [null] };
  const layout = layoutOf && ctx.segmentedOut ? quietly(ctx, layoutOf) : null;
  return { outs: [layout ? { segments: packSegments(layout), data: dst } : dst] };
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
  'glGetActiveUniformName', 'glGetProgramResourceName', 'glGetActiveSubroutineName', 'glGetActiveSubroutineUniformName', 'glGetObjectLabel', 'glGetObjectPtrLabel',
  'glGetNamedStringARB'];

const special = {
  // Compatibility profile robust query with three outputs (GL_INVALID_OPERATION in the core contexts glcts creates).
  glGetnSeparableFilter(ctx, [target, format, type, rowBufSize, , columnBufSize]) {
    ctx.gl.glGetnSeparableFilter(target, format, type, rowBufSize, undefined, columnBufSize, undefined);
    return { outs: [null, null, null] };
  },
  __create(ctx, a) {
    const [width, height, , alpha, depth, stencil, samples, flags] = a;
    // Bit 30 of the context flags: the bridge accepts segmented output blobs (only listed byte ranges are written).
    ctx.segmentedOut = (Number(flags) & (1 << 30)) !== 0;
    // glu::ContextFlags: ROBUST 1, DEBUG 2, FORWARD_COMPATIBLE 4, NO_ERROR 8 (a debug context starts with GL_DEBUG_OUTPUT enabled).
    // Bit 8: GL_LOSE_CONTEXT_ON_RESET strategy; bits 32+: id of the context whose objects this one shares.
    const f = Number(flags);
    const contextFlags = { robust: !!(f & 1), debug: !!(f & 2), forwardCompatible: !!(f & 4), noError: !!(f & 8), loseContextOnReset: !!(f & 0x100) };
    const shareId = Math.floor(f / 2 ** 32);
    const share = shareId ? contexts.get(shareId) : null;
    if (shareId && !share?.gl) return { ret: 0 };
    // Bits 16-23: OpenGL ES version (major * 10 + minor), 0 for desktop GL.
    const es = (f >> 16) & 0xff;
    const esOptions = es ? { profile: 'es', api: 'gles', version: [Math.floor(es / 10), es % 10], readClientMemory: (addr, len) => readClientMemory(ctx, addr, len) } : {};
    const gl = new GL46(device, { width, height, alpha: alpha > 0, depth: depth > 0, stencil: stencil > 0, antialias: samples > 1, preserveDrawingBuffer: true,
      contextFlags, shareContext: share?.gl, ...esOptions });
    // Count errors (and record their messages) so outputs are left untouched on error, like GL does.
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
    contexts.set(ctx.id, ctx);
    return { ret: ctx.id };
  },
  async __pixelSize(ctx, [dims, w, h, d, format, type]) {
    const gl = ctx.gl;
    if (dims === 0) return { ret: clientImageSize(1, 1, 1, format, type, { ...defaultPixelStore(), alignment: 1 }) };
    const ub = bound(gl, GL.GL_PIXEL_UNPACK_BUFFER);
    if (ub) { await ensureShadow(gl, ub); return { ret: -1 }; }
    if (dims & 0x100) return { ret: compressedClientSize(gl.unpackStore, dims & 3, w, h, d, format) };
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
  async __map(ctx, [named, object, offset, length, access, whole]) {
    const gl = ctx.gl;
    const b = named ? gl.buffers.get(object) : bound(gl, object);
    let bits = access;
    if (whole) bits = access === GL.GL_READ_ONLY ? GL.GL_MAP_READ_BIT : access === GL.GL_WRITE_ONLY ? GL.GL_MAP_WRITE_BIT : GL.GL_MAP_READ_BIT | GL.GL_MAP_WRITE_BIT;
    // Read back GPU-written contents first so the mapping (and the client's copy) start with the real data.
    if (b && !(bits & (GL.GL_MAP_INVALIDATE_RANGE_BIT | GL.GL_MAP_INVALIDATE_BUFFER_BIT))) await ensureShadow(gl, b);
    let m;
    if (whole) m = named ? gl.glMapNamedBuffer(object, access) : gl.glMapBuffer(object, access);
    else m = named ? gl.glMapNamedBufferRange(object, offset, length, access) : gl.glMapBufferRange(object, offset, length, access);
    if (!m) return { ret: -1, outs: [null, null] };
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
    // Persistent mappings: the client's writes reach the GPU buffer right away (coherent behaviour); the client's
    // copy already holds them (unchanged for __readMapped unless something else wrote).
    if (persistent && n > 0) {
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
    // Unchanged since the mapping / the last pull.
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
  __clientData(ctx, [address, data]) {
    if (data) ctx.clientMem.push({ addr: Number(address), bytes: new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice() });
    return {};
  },

  glGetString(ctx, [name]) {
    const s = ctx.gl.glGetString(name);
    return { ret: s == null ? 0 : 1, outs: [s == null ? null : Buffer.from(s, 'latin1')] };
  },
  glGetStringi(ctx, [name, index]) {
    const s = ctx.gl.glGetStringi(name, index);
    return { ret: s == null ? 0 : 1, outs: [s == null ? null : Buffer.from(s, 'latin1')] };
  },
  glGetBufferPointerv(ctx, [target, pname]) {
    ctx.gl.glGetBufferPointerv(target, pname);
    return { ret: bound(ctx.gl, target)?.name ?? 0 };
  },
  glGetNamedBufferPointerv(ctx, [buffer, pname]) {
    ctx.gl.glGetNamedBufferPointerv(buffer, pname);
    return { ret: buffer };
  },
  glGetPointerv(ctx, [pname]) {
    if (pname !== GL.GL_DEBUG_CALLBACK_FUNCTION && pname !== GL.GL_DEBUG_CALLBACK_USER_PARAM) ctx.gl.glGetPointerv(pname);
    return { ret: 0 };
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
  glGetFragmentShadingRatesEXT(ctx, [samples, maxCount]) {
    const [r, err] = errorsDuring(ctx, () => ctx.gl.glGetFragmentShadingRatesEXT(samples, maxCount));
    if (err || !r) return { outs: [null, null] };
    return { outs: [encodeOut([r.length], 'GLsizei'), encodeOut(r, 'GLenum')] };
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
      (dst) => ctx.gl.glReadPixels(x, y, w, h, format, type, dst), () => readLayout(ctx.gl, x, y, w, h, format, type));
  },
  glReadnPixels(ctx, [x, y, w, h, format, type, bufSize, ptr]) {
    return packedRead(ctx, ptr, () => (w > 0 && h > 0 ? clientImageSize(w, h, 1, format, type, ctx.gl.packStore) : 0),
      (dst) => ctx.gl.glReadnPixels(x, y, w, h, format, type, bufSize, dst), () => readLayout(ctx.gl, x, y, w, h, format, type));
  },
  glGetTexImage(ctx, [target, level, format, type, ptr], _cmd, bufSize) {
    const gl = ctx.gl;
    return packedRead(ctx, ptr, () => {
      const t = gl.boundTexture(target, 'size');
      const li = t?.levelInfo[level];
      if (!li) return 0;
      const d = t.target === GL.GL_TEXTURE_2D_ARRAY || t.target === GL.GL_TEXTURE_CUBE_MAP_ARRAY ? t.depth : t.target === GL.GL_TEXTURE_3D ? Math.max(1, t.depth >> level) : 1;
      const h = t.target === GL.GL_TEXTURE_1D ? 1 : t.target === GL.GL_TEXTURE_1D_ARRAY ? t.depth : li.height;
      return texReadSize(gl, t, target, li.width, h, isCubeFace(target) ? 1 : d, format, type);
    }, (dst) => (bufSize === undefined ? gl.glGetTexImage(target, level, format, type, dst) : gl.glGetnTexImage(target, level, format, type, bufSize, dst)), () => {
      const t = gl.boundTexture(target, 'size');
      const li = t?.levelInfo[level];
      if (!li) return null;
      const d = t.target === GL.GL_TEXTURE_2D_ARRAY || t.target === GL.GL_TEXTURE_CUBE_MAP_ARRAY ? t.depth : t.target === GL.GL_TEXTURE_3D ? Math.max(1, t.depth >> level) : 1;
      const h = t.target === GL.GL_TEXTURE_1D ? 1 : t.target === GL.GL_TEXTURE_1D_ARRAY ? t.depth : li.height;
      return texReadLayout(gl, t, target, li.width, h, isCubeFace(target) ? 1 : d, format, type);
    });
  },
  glGetnTexImage(ctx, [target, level, format, type, bufSize, ptr]) {
    return special.glGetTexImage(ctx, [target, level, format, type, ptr], null, bufSize);
  },
  glGetTextureImage(ctx, [texture, level, format, type, bufSize, ptr]) {
    const gl = ctx.gl;
    return packedRead(ctx, ptr, () => {
      const t = gl.textures.get(texture);
      const li = t?.levelInfo?.[level];
      if (!li) return 0;
      const d = t.target === GL.GL_TEXTURE_CUBE_MAP ? 6 : t.target === GL.GL_TEXTURE_2D_ARRAY || t.target === GL.GL_TEXTURE_CUBE_MAP_ARRAY ? t.depth
        : t.target === GL.GL_TEXTURE_3D ? Math.max(1, t.depth >> level) : 1;
      const h = t.target === GL.GL_TEXTURE_1D ? 1 : t.target === GL.GL_TEXTURE_1D_ARRAY ? t.depth : li.height;
      return texReadSize(gl, t, t.target, li.width, h, d, format, type);
    }, (dst) => gl.glGetTextureImage(texture, level, format, type, bufSize, dst), () => {
      const t = gl.textures.get(texture);
      const li = t?.levelInfo?.[level];
      if (!li) return null;
      const d = t.target === GL.GL_TEXTURE_CUBE_MAP ? 6 : t.target === GL.GL_TEXTURE_2D_ARRAY || t.target === GL.GL_TEXTURE_CUBE_MAP_ARRAY ? t.depth
        : t.target === GL.GL_TEXTURE_3D ? Math.max(1, t.depth >> level) : 1;
      const h = t.target === GL.GL_TEXTURE_1D ? 1 : t.target === GL.GL_TEXTURE_1D_ARRAY ? t.depth : li.height;
      return texReadLayout(gl, t, t.target, li.width, h, d, format, type);
    });
  },
  glGetTextureSubImage(ctx, [texture, level, x, y, z, w, h, d, format, type, bufSize, ptr]) {
    const gl = ctx.gl;
    return packedRead(ctx, ptr, () => {
      const t = gl.textures.get(texture);
      return t ? texReadSize(gl, t, t.target, w, h, d, format, type) : 0;
    }, (dst) => gl.glGetTextureSubImage(texture, level, x, y, z, w, h, d, format, type, bufSize, dst), () => {
      const t = gl.textures.get(texture);
      return t ? texReadLayout(gl, t, t.target, w, h, d, format, type) : null;
    });
  },
  glGetCompressedTexImage(ctx, [target, level, ptr]) {
    const gl = ctx.gl;
    return packedRead(ctx, ptr, () => compressedReadSize(gl, gl.boundTexture(target, 'size'), level, target), (dst) => gl.glGetCompressedTexImage(target, level, dst));
  },
  glGetnCompressedTexImage(ctx, [target, level, bufSize, ptr]) {
    return special.glGetCompressedTexImage(ctx, [target, level, ptr]);
  },
  glGetCompressedTextureImage(ctx, [texture, level, bufSize, ptr]) {
    const gl = ctx.gl;
    return packedRead(ctx, ptr, () => compressedReadSize(gl, gl.textures.get(texture), level), (dst) => gl.glGetCompressedTextureImage(texture, level, bufSize, dst));
  },
  glGetCompressedTextureSubImage(ctx, [texture, level, x, y, z, w, h, d, bufSize, ptr]) {
    const gl = ctx.gl;
    return packedRead(ctx, ptr, () => compressedReadSize(gl, gl.textures.get(texture), level, undefined, [w, h, d]),
      (dst) => gl.glGetCompressedTextureSubImage(texture, level, x, y, z, w, h, d, bufSize, dst));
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

// glGetQueryObject*: GL_QUERY_RESULT blocks; with a query buffer bound the result goes to the buffer.
for (const [n, sfx] of [['glGetQueryObjectiv', 'iv'], ['glGetQueryObjectuiv', 'uiv'], ['glGetQueryObjecti64v', 'i64v'], ['glGetQueryObjectui64v', 'ui64v']]) {
  special[n] = async (ctx, [id, pname, ptr]) => {
    const gl = ctx.gl;
    const q = gl.queries.get(id);
    // Only wait for queries that have work in flight (a never-begun query has no pending result),
    // and never longer than 20 s.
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

// --- dispatch ---
const missing = new Set();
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
    if (!missing.has(cmd.name)) { missing.add(cmd.name); console.error(`[bridge] not implemented by twilight: ${cmd.name}`); }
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
  // GL leaves outputs untouched when the call generates an error.
  return { outs: [ctx.errorCount !== before ? null : encodeOut(r, cmd.params[cmd.outIdx[0]].elem)] };
}

function reply(ctx, cmd, res) {
  const outs = res?.outs ?? [];
  const parts = [];
  let size = 16;
  const flags = [];
  for (let i = 0; i < cmd.nOutBlobs; i++) {
    let o = outs[i];
    let f = 0;
    if (o && o.segments) {
      // [u32 n, u32 0, n x (u32 offset, u32 length), data]
      const head = new Uint32Array(2 + 2 * o.segments.length);
      head[0] = o.segments.length;
      o.segments.forEach(([off, len], k) => { head[2 + 2 * k] = off; head[3 + 2 * k] = len; });
      const blob = new Uint8Array(head.byteLength + o.data.length);
      blob.set(new Uint8Array(head.buffer), 0);
      blob.set(o.data, head.byteLength);
      o = blob;
      f = 1;
    } else if (o && !(o instanceof Uint8Array)) o = new Uint8Array(o.buffer, o.byteOffset, o.byteLength);
    parts.push(o ?? null);
    flags.push(f);
    size += 8 + (o ? (o.length + 7) & ~7 : 0);
  }
  const dbg = ctx.debugQueue.splice(0);
  const dbgBytes = dbg.map((m) => Buffer.from(m.message, 'latin1'));
  for (const b of dbgBytes) size += 24 + ((b.length + 7) & ~7);
  const out = Buffer.alloc(size);
  out.writeUInt32LE(size, 0);
  out.writeUInt32LE(dbg.length, 4);
  encodeRet(res?.ret, cmd.ret).copy(out, 8);
  let o = 16;
  for (const [k, p] of parts.entries()) {
    out.writeUInt32LE(p ? p.length : 0xffffffff, o);
    out.writeUInt32LE(flags[k], o + 4);
    o += 8;
    if (p) { out.set(p, o); o += (p.length + 7) & ~7; }
  }
  dbg.forEach((m, i) => {
    out.writeUInt32LE(m.source >>> 0, o); out.writeUInt32LE(m.type >>> 0, o + 4); out.writeUInt32LE(m.id >>> 0, o + 8); out.writeUInt32LE(m.severity >>> 0, o + 12);
    out.writeUInt32LE(dbgBytes[i].length, o + 16);
    o += 24;
    out.set(dbgBytes[i], o);
    o += (dbgBytes[i].length + 7) & ~7;
  });
  ctx.sock.write(out);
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

// GLCTS_TRACE: failed compiles / links are logged with the shader source and the info log.
function traceBuildFailure(ctx, name, obj) {
  quietly(ctx, () => {
    const gl = ctx.gl;
    if (name === 'glCompileShader' || name === 'glSpecializeShader') {
      if (gl.glGetShaderiv(obj, GL.GL_COMPILE_STATUS)) return;
      fs.writeSync(traceFd, `  !! compile failed:\n${gl.glGetShaderSource(obj)}\n  --- log:\n${gl.glGetShaderInfoLog(obj)}\n`);
    } else {
      if (gl.glGetProgramiv(obj, GL.GL_LINK_STATUS)) return;
      fs.writeSync(traceFd, `  !! link failed:\n${gl.glGetProgramInfoLog(obj)}\n`);
    }
  });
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
      const id = head & 0x3fffffff;
      const sync = (head & 0x80000000) !== 0;
      const probe = (head & 0x40000000) !== 0;
      const cmd = commands[id];
      if (!cmd) throw new Error(`unknown command id ${id}`);
      const [a] = decode(cmd, buf, ctx.pos + 8);
      ctx.pos += total;
      if (traceFd !== null && !traceErrorsOnly) trace(cmd, a);
      let res = null;
      if (probe) {
        try {
          res = clientProbe(ctx, cmd, a);
        } catch (e) {
          warnOnce('probe', `[bridge] probe of ${cmd.name} threw: ${e?.stack ?? e}`);
          res = { ret: 0, outs: [null] };
        }
        reply(ctx, PROBE_REPLY, res);
        continue;
      }
      try {
        res = await execute(ctx, cmd, a);
        if (ctx.clientMem.length && !cmd.name.startsWith('__')) ctx.clientMem = [];
      } catch (e) {
        warnOnce(cmd.name, `[bridge] ${cmd.name} threw: ${e?.stack ?? e}`);
        if (traceFd !== null) fs.writeSync(traceFd, `  !! exception ${e?.message ?? e}\n`);
      }
      if (traceFd !== null && (cmd.name === 'glCompileShader' || cmd.name === 'glSpecializeShader' || cmd.name === 'glLinkProgram')) traceBuildFailure(ctx, cmd.name, a[0]);
      if (sync) reply(ctx, cmd, res);
    }
  } catch (e) {
    console.error('[bridge] protocol error:', e);
    ctx.sock.destroy();
  } finally {
    ctx.busy = false;
  }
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
      // Grow (and compact). Messages already being decoded hold copies of their data.
      const nb = Buffer.alloc(Math.max(ctx.buf.length * 2, live + chunk.length + (1 << 20)));
      ctx.buf.copy(nb, 0, ctx.pos, ctx.len);
      ctx.buf = nb;
    }
    ctx.len = live;
    ctx.pos = 0;
  }
  chunk.copy(ctx.buf, ctx.len);
  ctx.len += chunk.length;
  void pump(ctx);
}

let nConns = 0;
/** Contexts by id (share contexts name the context they share objects with). */
const contexts = new Map();
const server = net.createServer((sock) => {
  nConns++;
  const ctx = new Ctx(sock);
  ctx.id = nConns;
  sock.on('data', (chunk) => onData(ctx, chunk));
  sock.on('close', () => {
    ctx.closed = true;
    contexts.delete(ctx.id);
    // Release the context's GPU objects and device listeners now (the device is shared by all contexts).
    try { ctx.gl?.destroy(); } catch { /* ignore */ }
    ctx.gl = null;
    // GL errors raised during this context's life (the run script aggregates them).
    if (ctx.errorStats.size) console.error([...ctx.errorStats].map(([k, n]) => `[glerr] ${n}\t${k}`).join('\n'));
  });
  sock.on('error', () => { ctx.closed = true; });
});
try { fs.unlinkSync(socketPath); } catch { /* not there */ }
server.listen(socketPath, () => {
  console.error(`[bridge] listening on ${socketPath}`);
  if (process.send) process.send('ready');
});
for (const sig of ['SIGINT', 'SIGTERM']) process.on(sig, () => { try { fs.unlinkSync(socketPath); } catch { /* ignore */ } process.exit(0); });
