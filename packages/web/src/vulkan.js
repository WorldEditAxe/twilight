// The Vulkan API of Twilight's module, as in C, with JS-natural marshalling of the C signatures.
//
//   import { createVk, VK_SUCCESS, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT } from '@worldeditaxe/twilight-web/vulkan';
//   const vk = createVk(loaded);
//   const pBuffer = vk.out();
//   vk.check(await vk.vkCreateBuffer(device, { size: 1024n, usage: VK_BUFFER_USAGE_VERTEX_BUFFER_BIT }, null, pBuffer));
//   const buffer = pBuffer.value;                       // a VkBuffer (bigint)
//   vk.vkCmdBindVertexBuffers(cmd, 0, 1, [buffer], [0n]);
//
// Commands, structures, members and constants have their C names; parameters are in C's order. What JS adds:
//  * A pointer to input data takes the data: a structure as an object with its C member names (nested structs and arrays
//    as objects and arrays, char * as strings, pNext as a structure with its sType or an array of them, sType filled in
//    from the type), an array for a counted pointer (its count member, or a count parameter given as null, is the
//    array's length: vk.xml's `len`), bytes as a typed array. Every pointer also takes an address, as in C.
//    Layouts: src/vk/layout.js, every struct of vulkan_core.h as clang lays it out for wasm32 (scripts/gen-vk.mjs).
//  * An output takes vk.out(): `.value` holds what the command wrote (handles typed per their C type; an array for a
//    counted output, sized from its count as it is before the call, as C's second enumeration call is).
//  * The result is C's: the VkResult number. vk.check(result) throws a VkError naming an error code.
//  * Non-recording commands return Promises (they may wait for the GPU under JSPI) and run one after the other however
//    they are called; vkCmd* record synchronously (in order behind a pending call, if any).
//  * Swapchains are shown in the module's canvas view (attachCanvas): vkCreateSwapchainKHR captures the images'
//    textures and vkQueuePresentKHR draws the presented one.
//
// Scratch memory (marshalled arguments, vk.mem.scratch) is reused once the event loop's task ends with no Vulkan call
// pending; vk.mem.alloc is for memory that must stay.
import { STRUCTS, ALIASES, HANDLES, COMMANDS, RESULTS } from './vk/layout.js';
import { vulkanViewOf, framebuffersOf, attachCanvas } from './canvas.js';
import { createVulkan } from './platform-web/js/vulkan.mjs';

export * from './vk/constants.js';
export { vulkanSupport } from './support.js';

const CHUNK = 1 << 18;
/** The instance extension of canvas surfaces (vkCreateCanvasSurfaceTWILIGHT). */
export const VK_TWILIGHT_CANVAS_SURFACE_EXTENSION_NAME = 'VK_TWILIGHT_canvas_surface';
const CANVAS_SURFACE = VK_TWILIGHT_CANVAS_SURFACE_EXTENSION_NAME;
export const VK_TWILIGHT_CANVAS_SURFACE_SPEC_VERSION = 1;
/** sType of VkCanvasSurfaceCreateInfoTWILIGHT (extension number 1000, offset 0: outside the registry's assigned range). */
export const VK_STRUCTURE_TYPE_CANVAS_SURFACE_CREATE_INFO_TWILIGHT = 1000999000;
const SCALAR_SIZE = { char: 1, u8: 1, i8: 1, u16: 2, i16: 2, u32: 4, i32: 4, f32: 4, f64: 8, u64: 8, i64: 8, ptr: 4 };
const utf8 = new TextEncoder();
const fromUtf8 = new TextDecoder();

/** A Vulkan command returned a negative VkResult. */
export class VkError extends Error {
  constructor(command, result) {
    const name = RESULTS[result] ?? `VkResult ${result}`;
    super(`${command} failed: ${name} (${result})`);
    this.name = 'VkError';
    this.command = command;
    this.result = result;
    this.resultName = name;
  }
}

/** The name of a VkResult value ('VK_ERROR_OUT_OF_DATE_KHR'). */
export const resultName = (result) => RESULTS[result] ?? `VkResult ${result}`;

// ---- layouts ------------------------------------------------------------------------------------------------------------
const layouts = new Map();
let byStype = null;
/** The parsed layout of a structure (or alias): { name, size, align, sType, union, fields, field: Map }. */
export function layoutOf(name) {
  const real = ALIASES[name] ?? name;
  let L = layouts.get(real);
  if (L) return L;
  const raw = STRUCTS[real];
  if (!raw) throw new Error(`Twilight: no Vulkan structure ${name}`);
  const [size, align, sType, union, rows] = raw;
  const fields = rows.map(([name, offset, kind, count, elem = 0, len = 0, konst = 0, bits = null]) => ({ name, offset, kind, count, elem, len, konst: !!konst, bits }));
  L = { name: real, size, align, sType, union: !!union, fields, field: new Map(fields.map((f) => [f.name, f])) };
  layouts.set(real, L);
  return L;
}
const isRecord = (kind) => kind in STRUCTS;
const structOfStype = (sType) => {
  if (!byStype) {
    byStype = new Map();
    for (const [name, [, , s]] of Object.entries(STRUCTS)) if (s >= 0 && !byStype.has(s)) byStype.set(s, name);
  }
  const name = byStype.get(sType);
  if (!name) throw new Error(`Twilight: no Vulkan structure has sType ${sType}`);
  return layoutOf(name);
};
/** Size and alignment of a structure. */
export const sizeOf = (name) => layoutOf(name).size;

const isArrayLike = (v) => Array.isArray(v) || ArrayBuffer.isView(v);
/** Whether typed array v holds `kind` values as the module does (then it is copied as bytes). */
const sameRepresentation = (kind, v) =>
  (kind === 'f32' && v instanceof Float32Array) || (kind === 'f64' && v instanceof Float64Array) ||
  ((kind === 'u32' || kind === 'i32') && (v instanceof Uint32Array || v instanceof Int32Array)) ||
  ((kind === 'u64' || kind === 'i64') && (v instanceof BigUint64Array || v instanceof BigInt64Array)) ||
  ((kind === 'u16' || kind === 'i16') && (v instanceof Uint16Array || v instanceof Int16Array)) ||
  ((kind === 'u8' || kind === 'i8' || kind === 'char') && (v instanceof Uint8Array || v instanceof Int8Array || v instanceof Uint8ClampedArray));
const elemSize = (elem) => (isRecord(elem) ? layoutOf(elem).size : elem === 'cstr' || elem === 'void' ? 1 : SCALAR_SIZE[elem] ?? 4);

// ---- memory -------------------------------------------------------------------------------------------------------------
function memoryOf(loaded) {
  const x = loaded.instance.exports;
  let dv = new DataView(x.memory.buffer);
  const view = () => (dv.buffer === x.memory.buffer ? dv : (dv = new DataView(x.memory.buffer)));
  const sizes = new Map();
  const alloc = (size) => {
    const p = x.twilight_alloc(Math.max(8, size));
    if (!p) throw new Error(`Twilight: out of memory (${size} bytes)`);
    new Uint8Array(x.memory.buffer, p, size).fill(0);
    sizes.set(p, Math.max(8, size));
    return p;
  };
  const free = (p) => { if (p) { x.twilight_free(p, sizes.get(p) ?? 0); sizes.delete(p); } };
  // The scratch arena: chunks of linear memory, bump-allocated, reset as a whole.
  const chunks = [];
  let chunk = 0, top = 0;
  const scratch = (size, align = 8) => {
    size = Math.max(size, 1);
    for (;;) {
      if (chunk >= chunks.length) chunks.push({ p: alloc(Math.max(CHUNK, size + 8)), size: Math.max(CHUNK, size + 8) });
      const c = chunks[chunk];
      const at = (top + align - 1) & ~(align - 1);
      if (at + size <= c.size) {
        top = at + size;
        new Uint8Array(x.memory.buffer, c.p + at, size).fill(0);
        return c.p + at;
      }
      chunk++;
      top = 0;
    }
  };
  const mark = () => [chunk, top];
  const release = ([c, t]) => { chunk = c; top = t; };
  const reset = () => {
    chunk = 0; top = 0;
    // keep the first few chunks for the next frame; give back what a burst took
    while (chunks.length > 4) free(chunks.pop().p);
  };
  return { x, view, alloc, free, scratch, mark, release, reset, bytes: (p, n) => new Uint8Array(x.memory.buffer, p, n) };
}

// ---- writing ------------------------------------------------------------------------------------------------------------
function writeScalar(dv, p, kind, v) {
  if (v === undefined || v === null) v = 0;
  if (typeof v === 'boolean') v = v ? 1 : 0;
  switch (kind) {
    case 'u64': case 'i64': dv.setBigUint64(p, BigInt.asUintN(64, BigInt(v)), true); break;
    case 'f32': dv.setFloat32(p, Number(v), true); break;
    case 'f64': dv.setFloat64(p, Number(v), true); break;
    case 'i32': dv.setInt32(p, Number(v) | 0, true); break;
    case 'u16': case 'i16': dv.setUint16(p, Number(v) & 0xffff, true); break;
    case 'u8': case 'i8': case 'char': dv.setUint8(p, Number(v) & 0xff); break;
    default: dv.setUint32(p, typeof v === 'bigint' ? Number(BigInt.asUintN(32, v)) : Number(v) >>> 0, true);
  }
}
function readScalar(dv, p, kind) {
  switch (kind) {
    case 'u64': return dv.getBigUint64(p, true);
    case 'i64': return dv.getBigInt64(p, true);
    case 'f32': return dv.getFloat32(p, true);
    case 'f64': return dv.getFloat64(p, true);
    case 'i32': return dv.getInt32(p, true);
    case 'u16': return dv.getUint16(p, true);
    case 'i16': return dv.getInt16(p, true);
    case 'u8': case 'char': return dv.getUint8(p);
    case 'i8': return dv.getInt8(p);
    default: return dv.getUint32(p, true);
  }
}
function writeBits(m, p, [bit, width], v) {
  let value = BigInt.asUintN(width, BigInt(typeof v === 'boolean' ? +v : v ?? 0));
  const bytes = m.bytes(p, Math.ceil((bit + width) / 8));
  for (let i = 0; i < width; i++, value >>= 1n) {
    const b = bit + i, mask = 1 << (b & 7);
    if (value & 1n) bytes[b >> 3] |= mask; else bytes[b >> 3] &= ~mask;
  }
}
function readBits(m, p, [bit, width]) {
  const bytes = m.bytes(p, Math.ceil((bit + width) / 8));
  let v = 0;
  for (let i = width - 1; i >= 0; i--) v = v * 2 + ((bytes[(bit + i) >> 3] >> ((bit + i) & 7)) & 1);
  return v;
}

/** Writers bound to a module's memory: structs, pointees, chains. */
function writers(m) {
  /** Writes `value` (an object; an array for a union's first member) as structure L at p. */
  function writeStruct(p, L, value) {
    if (value === undefined || value === null) { if (L.sType >= 0) m.view().setInt32(p, L.sType, true); return; }
    if (L.union && isArrayLike(value)) return writeMember(p, L.fields[0], value, null);
    if (typeof value !== 'object') throw new TypeError(`Twilight: ${L.name} must be an object`);
    if (L.sType >= 0) m.view().setInt32(p, value.sType ?? L.sType, true);
    const counts = [];
    for (const key in value) {
      const v = value[key];
      if (v === undefined || key === 'sType') continue;
      const f = L.field.get(key);
      if (!f) throw new TypeError(`Twilight: ${L.name} has no member ${key}`);
      const n = writeMember(p, f, v, L);
      // A count member left out is the length of the array it counts (vk.xml `len`).
      if (n >= 0 && f.len && typeof f.len === 'string' && f.len !== '?') {
        const [name, scale] = f.len.split('*');
        if (value[name] === undefined && L.field.has(name)) counts.push([L.field.get(name), n * (scale ? Number(scale) : 1)]);
      }
    }
    for (const [cf, n] of counts) writeScalar(m.view(), p + cf.offset, cf.kind, n);
  }
  /** One member; returns the element count written through a pointer (or -1). */
  function writeMember(p, f, v, L) {
    const at = p + f.offset;
    if (f.bits) { writeBits(m, at, f.bits, v); return -1; }
    if (f.kind === 'ptr') {
      if (f.name === 'pNext' && !f.count) { m.view().setUint32(at, chain(v), true); return -1; }
      const [ptr, n] = pointee(f.elem, v, `${L?.name ?? ''}.${f.name}`);
      m.view().setUint32(at, ptr, true);
      return n;
    }
    if (isRecord(f.kind)) {
      const R = layoutOf(f.kind);
      if (f.count) { for (let i = 0; i < Math.min(f.count, v.length); i++) writeStruct(at + i * R.size, R, v[i]); }
      else writeStruct(at, R, v);
      return -1;
    }
    if (f.count) {
      if (typeof v === 'string') {           // char name[N]
        const b = utf8.encode(v).subarray(0, f.count - 1);
        m.bytes(at, b.length).set(b);
        return -1;
      }
      const size = SCALAR_SIZE[f.kind];
      const dv = m.view();
      for (let i = 0; i < Math.min(f.count, v.length); i++) writeScalar(dv, at + i * size, f.kind, v[i]);
      return -1;
    }
    writeScalar(m.view(), at, f.kind, v);
    return -1;
  }
  /** A pNext chain: an address, an object with an sType, or an array of them (linked in order). */
  function chain(v) {
    if (v === undefined || v === null || v === 0) return 0;
    if (typeof v === 'number') return v;
    const list = Array.isArray(v) ? v : [v];
    let next = 0;
    for (let i = list.length - 1; i >= 0; i--) {
      const item = list[i];
      if (typeof item === 'number') { next = item; continue; }
      if (typeof item?.sType !== 'number') throw new TypeError('Twilight: a pNext structure needs its sType');
      if (item.pNext && next) throw new TypeError('Twilight: give a pNext chain as an array, or nest it, not both');
      const L = structOfStype(item.sType);
      const p = m.scratch(L.size, L.align);
      writeStruct(p, L, next ? { ...item, pNext: next } : item);
      next = p;
    }
    return next;
  }
  /** What a pointer of element type `elem` points to, written to scratch memory: [address, element count]. */
  function pointee(elem, v, what) {
    if (v === undefined || v === null) return [0, -1];
    if (typeof v === 'number') return [v, -1];
    if (typeof v === 'bigint') throw new TypeError(`Twilight: ${what} is a pointer, not a 64-bit value`);
    if (elem === 'cstr') {
      if (typeof v !== 'string') throw new TypeError(`Twilight: ${what} must be a string`);
      return [cstr(v), -1];
    }
    if (elem === 'cstr*') {
      const list = Array.from(v, (s) => (typeof s === 'number' ? s : cstr(s)));
      return [u32s(list), list.length];
    }
    if (elem === 'void') {
      const bytes = v instanceof ArrayBuffer ? new Uint8Array(v) : ArrayBuffer.isView(v) ? new Uint8Array(v.buffer, v.byteOffset, v.byteLength) : null;
      if (!bytes) throw new TypeError(`Twilight: ${what} takes bytes (an ArrayBuffer or a typed array)`);
      const p = m.scratch(bytes.length);
      m.bytes(p, bytes.length).set(bytes);
      return [p, bytes.length];
    }
    if (isRecord(elem)) {
      const L = layoutOf(elem);
      const list = Array.isArray(v) ? v : [v];
      const p = m.scratch(L.size * Math.max(1, list.length), L.align);
      list.forEach((item, i) => writeStruct(p + i * L.size, L, item));
      return [p, list.length];
    }
    if (!isArrayLike(v) && !(typeof v === 'object' && 'length' in v)) throw new TypeError(`Twilight: ${what} takes an array`);
    const kind = elem === 'ptr' ? 'u32' : elem;
    const size = SCALAR_SIZE[kind] ?? 4;
    const p = m.scratch(size * Math.max(1, v.length), Math.min(8, size));
    if (sameRepresentation(kind, v)) {
      m.bytes(p, v.byteLength).set(new Uint8Array(v.buffer, v.byteOffset, v.byteLength));
    } else {
      const dv = m.view();
      for (let i = 0; i < v.length; i++) writeScalar(dv, p + i * size, kind, v[i]);
    }
    return [p, v.length];
  }
  const cstr = (s) => {
    const b = utf8.encode(s);
    const p = m.scratch(b.length + 1, 1);
    m.bytes(p, b.length).set(b);
    return p;
  };
  const u32s = (list) => pointee('u32', list, 'u32s')[0];
  return { writeStruct, pointee, chain, cstr };
}

/** Decodes structure L at p into an object: numbers, bigints (64-bit), strings (char arrays), nested objects, arrays. */
function readStruct(m, p, L) {
  const out = {};
  const dv = m.view();
  for (const f of L.fields) {
    const at = p + f.offset;
    if (f.bits) out[f.name] = readBits(m, at, f.bits);
    else if (isRecord(f.kind)) {
      const R = layoutOf(f.kind);
      out[f.name] = f.count ? Array.from({ length: f.count }, (_, i) => readStruct(m, at + i * R.size, R)) : readStruct(m, at, R);
    } else if (f.count && f.kind === 'char') {
      const b = m.bytes(at, f.count);
      const end = b.indexOf(0);
      out[f.name] = fromUtf8.decode(b.subarray(0, end < 0 ? f.count : end));
    } else if (f.count) {
      const size = SCALAR_SIZE[f.kind];
      out[f.name] = Array.from({ length: f.count }, (_, i) => readScalar(dv, at + i * size, f.kind));
    } else out[f.name] = readScalar(dv, at, f.kind);
  }
  return out;
}

// ---- the API ------------------------------------------------------------------------------------------------------------
const isRecording = (name) => name.startsWith('vkCmd');
const ALLOCATOR = /^pAllocator$/;

/** An output parameter (vk.out()): where C passes &variable. `value` is what the command wrote, after the call. */
export class VkOutBox {
  constructor(value) { this.value = value; }
}

/**
 * The Vulkan API of a loaded module (needs JSPI), as in C: vk.vkCreateBuffer(device, pCreateInfo, pAllocator, pBuffer).
 * One per module; calling it again returns the same object.
 */
export function createVk(loaded, { deferWaits = !loaded.jspi } = {}) {
  const key = deferWaits ? '__vkDeferred' : '__vk';
  if (loaded[key]) return loaded[key];
  // The runtime's calls: JSPI-suspending, or deferred waits (it throws when the module can do neither here).
  const runtime = createVulkan(loaded, { deferWaits });
  const m = memoryOf(loaded);
  const w = writers(m);
  const x = m.x;

  // -- the call queue (internal: the surface is C's; a call while another is pending waits instead of throwing) -------
  let tail = Promise.resolve();
  let queued = 0;
  let deferredError = null;
  let resetTimer = 0;
  const idleWaiters = [];
  const settle = () => {
    if (--queued) return;
    for (const r of idleWaiters.splice(0)) r();
    if (!resetTimer) resetTimer = setTimeout(() => { resetTimer = 0; if (!queued) m.reset(); }, 0);
  };
  const waitGl = async () => { while (loaded.pending) await new Promise((r) => setTimeout(r, 0)); };
  const enqueue = (task) => {
    queued++;
    const run = async () => {
      if (loaded.pending) await waitGl();
      if (deferredError) { const e = deferredError; deferredError = null; throw e; }
      return task();
    };
    const p = tail.then(run, run);
    tail = p.then(settle, settle);
    return p;
  };
  /** A blocking export, with loaded.pending set while it is suspended (the GL facade and createVulkan check it). */
  const callAsync = async (name, args) => {
    loaded.pending = true;
    try { return await runtime.calls[name](...args); } finally { loaded.pending = false; }
  };

  // -- arguments -----------------------------------------------------------------------------------------------------
  const outSize = (elem) => elemSize(elem === 'void' ? 'ptr' : elem);
  /**
   * C arguments for a command: input pointers written to scratch memory, counts given as null filled in from their
   * arrays, out-boxes given storage (sized from their count as it is before the call), 64-bit values as BigInts.
   * Returns [args, outs]: outs lists the boxes to fill after the call.
   */
  function marshal(name, params, args) {
    const c = new Array(params.length);
    const counts = new Map();
    const outs = [];
    params.forEach(([pname, kind, elem, len, konst], i) => {
      const v = args[i];
      if (kind === 'ptr' && elem) {
        if (v instanceof VkOutBox) { outs.push(i); return; }
        if (ALLOCATOR.test(pname)) { c[i] = typeof v === 'number' ? v : 0; return; }
        if (!konst && v !== null && v !== undefined && typeof v !== 'number') throw new TypeError(`Twilight: ${name}(${pname}) is an output: pass vk.out() or an address`);
        const [p, n] = w.pointee(elem, v, `${name}(${pname})`);
        c[i] = p;
        if (n >= 0 && len && /^\w+$/.test(len)) counts.set(len, Math.max(counts.get(len) ?? 0, n));
      } else if (kind === 'u64') c[i] = BigInt.asUintN(64, BigInt(v ?? 0));
      else if (kind === 'f32') c[i] = Number(v ?? 0);
      else if (kind === 'ptr') c[i] = typeof v === 'number' ? v : v ? Number(v) : 0;
      else c[i] = typeof v === 'boolean' ? +v : v ?? null;
    });
    params.forEach(([pname, kind], i) => {
      if (c[i] === null || c[i] === undefined) c[i] = counts.get(pname) ?? 0;
      if (kind === 'i32' || kind === 'u32') c[i] = Number(c[i]) | 0;
    });
    // Out-boxes: counts and single values first (an array's size may be one of them), then the arrays.
    const fill = [];
    const order = [...outs].sort((a, b) => (params[a][3] ? 1 : 0) - (params[b][3] ? 1 : 0));
    for (const i of order) {
      const [pname, , elem, len] = params[i];
      const box = args[i];
      let n = 1;
      if (len) {
        const deref = /^(\w+)->(\w+)$/.exec(len);
        if (deref) {
          const pi = params.findIndex((p) => p[0] === deref[1]);
          const f = layoutOf(params[pi][2]).field.get(deref[2]);
          n = readScalar(m.view(), c[pi] + f.offset, f.kind);
        } else {
          const pi = params.findIndex((p) => p[0] === len.split('*')[0]);
          n = pi < 0 ? 1 : args[pi] instanceof VkOutBox ? Number(args[pi].value ?? 0) : Number(c[pi]);
        }
      }
      const size = outSize(elem);
      const p = m.scratch(size * Math.max(1, n));
      if (isRecord(elem)) {
        const L = layoutOf(elem);
        if (L.sType >= 0) for (let k = 0; k < Math.max(1, n); k++) m.view().setInt32(p + k * L.size, L.sType, true);
      } else if (!len && box.value !== undefined && box.value !== null && typeof box.value !== 'object') {
        writeScalar(m.view(), p, elem === 'void' || elem === 'ptr' ? 'u32' : elem, box.value);   // in/out (a count)
      }
      c[i] = p;
      fill.push({ i, box, elem, len, n, p, pname });
    }
    return [c, fill];
  }
  /** After the call: each box gets what the command wrote (arrays as long as their count says now). */
  function unbox(params, args, c, fill) {
    const read = (elem, p) => (isRecord(elem) ? readStruct(m, p, layoutOf(elem)) : readScalar(m.view(), p, elem === 'ptr' || elem === 'void' ? 'u32' : elem));
    for (const o of fill) if (!o.len) o.box.value = read(o.elem, o.p);
    for (const o of fill) {
      if (!o.len) continue;
      let n = o.n;
      const pi = params.findIndex((p) => p[0] === o.len);
      if (pi >= 0 && args[pi] instanceof VkOutBox) n = Math.min(n, Number(args[pi].value));
      const size = outSize(o.elem);
      o.box.value = Array.from({ length: n }, (_, k) => read(o.elem, o.p + k * size));
    }
  }

  // -- WSI: canvas surfaces (VK_TWILIGHT_canvas_surface), swapchains shown in their canvas -------------------------------
  // A canvas surface is Twilight's headless surface (Twilight's WSI underneath) bound to a canvas: its capabilities'
  // currentExtent is the canvas's size, its first format the one the canvas shows without conversion; the swapchain's
  // images are drawn into the canvas by vkQueuePresentKHR. A resize works as on a desktop WSI: vkAcquireNextImageKHR
  // answers VK_ERROR_OUT_OF_DATE_KHR and vkQueuePresentKHR VK_SUBOPTIMAL_KHR once the canvas no longer has the
  // swapchain's size, and the application recreates the swapchain at the new currentExtent.
  const canvasSurfaces = new Map();   // VkSurfaceKHR -> { canvas, view }
  const canvasInstances = new Set();  // VkInstances created with VK_TWILIGHT_canvas_surface enabled
  const swapchains = new Map();       // VkSwapchainKHR -> { textures, view, canvas, width, height }
  const viewsBegun = new WeakSet();
  const u64 = (v) => BigInt.asUintN(64, BigInt(v ?? 0));
  const fieldAt = (struct, member) => layoutOf(struct).field.get(member).offset;
  const preferredFormat = () => {
    const f = globalThis.navigator?.gpu?.getPreferredCanvasFormat?.();
    return f === 'rgba8unorm' ? 37 /* VK_FORMAT_R8G8B8A8_UNORM */ : 44 /* VK_FORMAT_B8G8R8A8_UNORM */;
  };
  const outOfDate = (sc) => sc?.canvas && (sc.canvas.width !== sc.width || sc.canvas.height !== sc.height);

  async function invoke(name, params, args) {
    let enablesCanvas = false;
    if (name === 'vkCreateInstance') {
      const names = args[0]?.ppEnabledExtensionNames;
      enablesCanvas = Array.isArray(names) && names.includes(CANVAS_SURFACE);
      if (enablesCanvas && !names.includes('VK_KHR_surface')) return -7; // VK_ERROR_EXTENSION_NOT_PRESENT: it requires VK_KHR_surface
      if (enablesCanvas) args = [withCanvasSurface(args[0]), ...args.slice(1)];
    }
    if (name === 'vkGetInstanceProcAddr' && args[1] === 'vkCreateCanvasSurfaceTWILIGHT') return vk.vkCreateCanvasSurfaceTWILIGHT;
    if (name === 'vkAcquireNextImageKHR' && outOfDate(swapchains.get(u64(args[1])))) return -1000001004; // VK_ERROR_OUT_OF_DATE_KHR
    const [c, fill] = marshal(name, params, args);
    let r;
    if (name === 'vkCreateSwapchainKHR') {
      // The images are textures created inside this call: the canvas's presenter must know them.
      const surface = m.view().getBigUint64(c[1] + fieldAt('VkSwapchainCreateInfoKHR', 'surface'), true);
      const bound = canvasSurfaces.get(surface);
      const view = bound?.view ?? vulkanViewOf(loaded);   // (0.3: the module's attachCanvas view, deprecated)
      if (view && !viewsBegun.has(view)) { view.presenter.beginVulkan(); viewsBegun.add(view); }
      const stop = view ? framebuffersOf(loaded).captureImages() : null;
      try { r = await callAsync(name, c); } finally {
        const textures = stop?.();
        if (textures && r >= 0 && c[3]) {
          const extent = c[1] + fieldAt('VkSwapchainCreateInfoKHR', 'imageExtent');
          swapchains.set(m.view().getBigUint64(c[3], true), {
            textures, view, canvas: bound?.canvas ?? null, width: m.view().getUint32(extent, true), height: m.view().getUint32(extent + 4, true),
          });
        }
      }
    } else if (name === 'vkEnumerateInstanceExtensionProperties' && !c[0]) {
      r = await enumerateWithCanvas(c);
    } else r = await callAsync(name, c);
    if (name === 'vkCreateInstance' && r >= 0 && enablesCanvas && c[2]) canvasInstances.add(m.view().getUint32(c[2], true));
    if (r >= 0 || r === undefined) afterCall(name, c);
    if (name === 'vkQueuePresentKHR' && r >= 0) r = present(c[1]) || r;
    if (!(typeof r === 'number' && r < 0)) unbox(params, args, c, fill);
    return r;
  }
  /** An instance that enables VK_TWILIGHT_canvas_surface gets what it is made of from the runtime: VK_EXT_headless_surface. */
  function withCanvasSurface(info) {
    const list = [...new Set(info.ppEnabledExtensionNames.map((n) => (n === CANVAS_SURFACE ? 'VK_EXT_headless_surface' : n)))];
    return { ...info, ppEnabledExtensionNames: list, enabledExtensionCount: undefined };
  }
  /** vkEnumerateInstanceExtensionProperties(NULL, ...): the runtime's extensions, and VK_TWILIGHT_canvas_surface. */
  async function enumerateWithCanvas(c) {
    const dv = () => m.view();
    const asked = c[1] ? dv().getUint32(c[1], true) : 0;
    if (!c[2]) {
      const r = await callAsync('vkEnumerateInstanceExtensionProperties', c);
      if (r >= 0 && c[1]) dv().setUint32(c[1], dv().getUint32(c[1], true) + 1, true);
      return r;
    }
    if (asked === 0) return 5; // VK_INCOMPLETE
    dv().setUint32(c[1], asked - 1, true);
    let r = await callAsync('vkEnumerateInstanceExtensionProperties', c);
    if (r < 0) return r;
    const got = dv().getUint32(c[1], true), L = layoutOf('VkExtensionProperties');
    if (r === 5) return 5;   // (the runtime's own list did not fit: ours comes after it)
    const at = c[2] + got * L.size;
    m.bytes(at, L.size).fill(0);
    m.bytes(at, CANVAS_SURFACE.length).set(new TextEncoder().encode(CANVAS_SURFACE));
    dv().setUint32(at + L.field.get('specVersion').offset, VK_TWILIGHT_CANVAS_SURFACE_SPEC_VERSION, true);
    dv().setUint32(c[1], got + 1, true);
    return 0;
  }
  /** What a canvas surface answers differently, written into the outputs before they are read. */
  function afterCall(name, c) {
    const dv = m.view();
    if (name === 'vkDestroySwapchainKHR') swapchains.delete(u64(c[1]));
    else if (name === 'vkDestroySurfaceKHR') {
      const bound = canvasSurfaces.get(u64(c[1]));
      if (bound) { bound.view.destroy(); canvasSurfaces.delete(u64(c[1])); }
    } else if (name === 'vkGetPhysicalDeviceSurfaceCapabilitiesKHR' && c[2]) {
      const bound = canvasSurfaces.get(u64(c[1]));
      if (!bound) return;
      const w = Math.max(1, bound.canvas.width), h = Math.max(1, bound.canvas.height);
      for (const member of ['currentExtent', 'minImageExtent', 'maxImageExtent']) {
        const at = c[2] + fieldAt('VkSurfaceCapabilitiesKHR', member);
        dv.setUint32(at, w, true);
        dv.setUint32(at + 4, h, true);
      }
    } else if (name === 'vkGetPhysicalDeviceSurfaceFormatsKHR' && c[3] && canvasSurfaces.has(u64(c[1]))) {
      // The canvas's own format first: a swapchain of it is drawn straight into the canvas.
      const n = dv.getUint32(c[2], true), want = preferredFormat();
      for (let i = 1; i < n; i++) {
        if (dv.getUint32(c[3] + i * 8, true) !== want) continue;
        const a = dv.getBigUint64(c[3], true);
        dv.setBigUint64(c[3], dv.getBigUint64(c[3] + i * 8, true), true);
        dv.setBigUint64(c[3] + i * 8, a, true);
        break;
      }
    }
  }
  /** After vkQueuePresentKHR: each presented image is drawn in its canvas. VK_SUBOPTIMAL_KHR when a canvas was resized. */
  function present(info) {
    if (!info) return 0;
    const dv = m.view(), L = layoutOf('VkPresentInfoKHR');
    const count = dv.getUint32(info + L.field.get('swapchainCount').offset, true);
    const list = dv.getUint32(info + L.field.get('pSwapchains').offset, true);
    const indices = dv.getUint32(info + L.field.get('pImageIndices').offset, true);
    let suboptimal = false;
    for (let i = 0; i < count; i++) {
      const sc = swapchains.get(dv.getBigUint64(list + i * 8, true));
      const texture = sc?.textures[dv.getUint32(indices + i * 4, true)];
      if (texture && sc.view) sc.view.presenter.presentVulkan(texture);
      if (outOfDate(sc)) suboptimal = true;
    }
    return suboptimal ? 1000001003 /* VK_SUBOPTIMAL_KHR */ : 0;
  }
  /** vkCreateCanvasSurfaceTWILIGHT(instance, { canvas }, pAllocator, pSurface): a surface whose swapchains show in `canvas`. */
  const createCanvasSurface = async (instance, info, pAllocator, pSurface) => {
    if (!canvasInstances.has(Number(instance))) return -7; // VK_ERROR_EXTENSION_NOT_PRESENT: enable VK_TWILIGHT_canvas_surface on the instance
    if (info?.sType !== undefined && info.sType !== VK_STRUCTURE_TYPE_CANVAS_SURFACE_CREATE_INFO_TWILIGHT) throw new TypeError('Twilight: pCreateInfo.sType is not VK_STRUCTURE_TYPE_CANVAS_SURFACE_CREATE_INFO_TWILIGHT');
    const canvas = info?.canvas;
    if (!canvas || typeof canvas.getContext !== 'function') throw new TypeError('Twilight: vkCreateCanvasSurfaceTWILIGHT needs pCreateInfo.canvas (a canvas element or OffscreenCanvas)');
    const params = COMMANDS.vkCreateHeadlessSurfaceEXT[1];
    const box = new VkOutBox();
    const [c, fill] = marshal('vkCreateHeadlessSurfaceEXT', params, [instance, { flags: 0 }, null, box]);
    const r = await callAsync('vkCreateHeadlessSurfaceEXT', c);
    if (r < 0) return r;
    unbox(params, [instance, null, null, box], c, fill);
    canvasSurfaces.set(u64(box.value), { canvas, view: attachCanvas(loaded, canvas, { vulkan: false }) });
    if (pSurface instanceof VkOutBox) pSurface.value = box.value;
    else if (typeof pSurface === 'number' && pSurface) m.view().setBigUint64(pSurface, u64(box.value), true);
    return r;
  };

  // -- the commands ----------------------------------------------------------------------------------------------------
  const vk = {};
  const commands = Object.keys(x).filter((n) => /^vk[A-Z]/.test(n) && typeof x[n] === 'function').sort();
  for (const name of commands) {
    const params = COMMANDS[name]?.[1];
    if (isRecording(name)) {
      const f = x[name];
      const run = params
        ? (args) => { const mk = m.mark(); try { return f(...marshal(name, params, args)[0]); } finally { m.release(mk); } }
        : (args) => f(...args);
      vk[name] = (...args) => {
        if (!queued && !loaded.pending) return run(args);
        // Behind a pending call: recorded in order once it is done (the arguments are written then).
        enqueue(() => { try { run(args); } catch (e) { deferredError = e; } });
        return undefined;
      };
    } else if (params) {
      vk[name] = (...args) => enqueue(() => invoke(name, params, args));
    } else {
      // (an export this header does not declare: C arguments as they are)
      vk[name] = (...args) => enqueue(() => callAsync(name, args));
    }
  }

  vk.vkCreateCanvasSurfaceTWILIGHT = (...args) => enqueue(() => createCanvasSurface(...args));
  const api = Object.assign(vk, {
    loaded,
    commands,
    /** How calls wait for the GPU: 'jspi' (suspending wasm) or 'deferred' (returning early, run again; no JSPI). */
    mode: runtime.deferred ? 'deferred' : 'jspi',
    /** An output parameter: pass it where C passes &variable; read .value after the call. vk.out(n) passes n in. */
    out: (value) => new VkOutBox(value),
    /** Throws a VkError when `result` is an error code (negative); returns it otherwise. */
    check(result, command = 'Vulkan') {
      if (typeof result === 'number' && result < 0) throw new VkError(command, result);
      return result;
    },
    resultName,
    /** Resolves when no call is queued or pending. */
    idle: () => (queued ? new Promise((r) => idleWaiters.push(r)) : Promise.resolve()),
    /** The module's linear memory, for code that works with addresses as C does. */
    mem: {
      get memory() { return x.memory; },
      /** A DataView of the module's memory (made anew after the memory grows). */
      view: () => m.view(),
      bytes: (p, length) => m.bytes(p, length),
      /** Persistent zeroed memory (8-aligned); free with mem.free. */
      alloc: (size) => m.alloc(size),
      free: (p) => m.free(p),
      /** Scratch memory: valid until the current task ends with no Vulkan call pending. */
      scratch: (size, align = 8) => m.scratch(size, align),
      cstr: (s) => w.cstr(s),
      /** Copies `data` to address p + offset (a mapped buffer, say). */
      write(p, data, offset = 0) {
        const b = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        m.bytes(p + offset, b.length).set(b);
      },
      u32: (p) => m.view().getUint32(p, true),
      u64: (p) => m.view().getBigUint64(p, true),
      f32: (p) => m.view().getFloat32(p, true),
      /** sizeof(struct) and offsetof(struct, member) on wasm32. */
      sizeof: (name) => layoutOf(name).size,
      offsetof: (name, member) => { const f = layoutOf(name).field.get(member); if (!f) throw new Error(`Twilight: ${name} has no member ${member}`); return f.offset; },
      /** Writes a structure from a JS object at a new scratch address (what the commands do with an object argument). */
      writeStruct: (name, value) => { const L = layoutOf(name); const p = m.scratch(L.size, L.align); w.writeStruct(p, L, value); return p; },
      /** Decodes the structure at p. */
      readStruct: (name, p) => readStruct(m, p, layoutOf(name)),
    },
  });
  Object.defineProperty(loaded, key, { value: api, configurable: true });
  return api;
}

/** Whether a handle type is dispatchable (a 32-bit address) or not (64-bit): 1 / 2, undefined if not a handle. */
export const handleKind = (type) => HANDLES[type];
/** Writes structures into an ArrayBuffer-backed memory without a Twilight module (tests, tooling): { struct, read, memory }. */
export function structWriter(memory = new WebAssembly.Memory({ initial: 4 })) {
  let top = 64;
  const x = {
    memory,
    twilight_alloc: (n) => { const p = (top + 7) & ~7; top = p + n; while (top > memory.buffer.byteLength) memory.grow(1); return p; },
    twilight_free: () => {},
  };
  const m = memoryOf({ instance: { exports: x } });
  const w = writers(m);
  return {
    memory,
    reset() { m.reset(); },
    struct(name, value) { const L = layoutOf(name); const p = m.scratch(L.size, L.align); w.writeStruct(p, L, value); return p; },
    read(name, p) { return readStruct(m, p, layoutOf(name)); },
    bytes: (p, n) => m.bytes(p, n),
    view: () => m.view(),
  };
}
