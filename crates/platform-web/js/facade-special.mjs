// Commands whose TypeScript calling convention differs from the C one (see facade.mjs for the conventions).
//
// `buildCommand(env, c)` picks the wrapper of command `c` (an entry of gen/commands.mjs):
//   1. hand-written wrappers (`HAND`): buffer data shorthands, shader sources, maps, getters sized by the engine ...
//   2. shape wrappers, when the TS method takes fewer parameters than the C function (gen/ts-sigs.mjs): the missing
//      trailing parameters are outputs the TS method returns instead (names from glGen*, strings with a length,
//      value arrays), recognised from the C parameter list and the TS return type;
//   3. the generic marshaller (facade-marshal.mjs).
import { TS_SIGS } from './gen/ts-sigs.mjs';
import { perfCommand } from './facade-perf.mjs';
import { Frame, ELEM, elemOf, genericCommand, ptrDesc, scalarConv, retConv, toPtr } from './facade-marshal.mjs';

const dec = new TextDecoder();
const GL_INVALID_VALUE = 0x501;
const GL_INVALID_OPERATION = 0x502;
const GL_STATIC_DRAW = 0x88e4;
const GL_BUFFER_MAP_LENGTH = 0x9120;
const GL_BUFFER_MAP_POINTER = 0x88bd;
const GL_PROGRAM_BINARY_LENGTH = 0x8741;
/** Filler of output arrays: values the engine did not write keep it, so the written count can be found. */
const SENTINEL = 0xa5;

const isOutPtr = (p) => p[1] === 'ptr' && !p[3] && p[4] === 1;
const isChar = (p) => p[2] === 'GLchar' || p[2] === 'GLcharARB';

/** Classifies a TS return type text. */
export function retKind(r) {
  r = r.replace(/\s+/g, ' ');
  if (/^(Promise<)?string( \| null)?>?$/.test(r)) return 'string';
  if (r.startsWith('bigint[]')) return 'bigints';
  if (r === 'U64[]') return 'u64s';
  if (r === 'boolean | boolean[]') return 'bools';
  if (r === 'number') return 'scalar';
  if (r === 'number | number[]') return 'auto';
  if (/^(number\[\]|\[number, number\])/.test(r)) return 'array';
  if (r === 'Uint8Array' || r === 'Uint8Array | void') return 'bytes';
  return 'other';
}

const unsupported = (name, why) => () => {
  throw new Error(`${name}: ${why} (not supported by the Rust engine facade yet)`);
};

/** Reads `n` elements of `e` at wasm address `p` as numbers (BigInt for 64-bit when `big`). */
function readElems(env, p, n, e, big) {
  const a = new e.ctor(env.mem().slice(p, p + n * e.size));
  return Array.from(a, (v) => (e.big && !big ? Number(v) : v));
}

// -- hand-written wrappers ----------------------------------------------------------------------------------------

/** `glBufferData` / `glNamedBufferData`: (target, size | data, data?, usage) or the WebGL shorthand (target, data, usage). */
function bufferDataNorm(args) {
  const [t, size, data, usage] = args;
  if (typeof size === 'number' || typeof size === 'bigint') return [t, size, data, usage ?? GL_STATIC_DRAW];
  return [t, size == null ? 0 : size.byteLength, size, data ?? GL_STATIC_DRAW];
}

/** `glBufferSubData` / `glNamedBufferSubData`: (target, offset, size | data, data?). */
function bufferSubDataNorm(args) {
  const [t, off, size, data] = args;
  if (typeof size === 'number' || typeof size === 'bigint') return [t, off, size, data];
  return [t, off, size == null ? 0 : size.byteLength, size];
}

const byteLength = (d) => (d == null || typeof d === 'number' ? Infinity : d.byteLength);

/** Wraps a buffer-data command: a `data` array shorter than `size` raises GL_INVALID_VALUE (the TS engine's check). */
function bufferData(env, c, norm, sizeIdx, dataIdx) {
  const gen = genericCommand(env, c);
  return (...args) => {
    const a = norm(args);
    if (a[dataIdx] != null && typeof a[dataIdx] !== 'number' && byteLength(a[dataIdx]) < Number(a[sizeIdx])) {
      env.enter();
      env.raise(GL_INVALID_VALUE, `${c.name}: data is smaller than size`);
      return undefined;
    }
    return gen(...a);
  };
}

/** `glShaderSource(shader, source | sources)` and the C form `(shader, count, strings, lengths)`. */
function shaderSourceNorm(args) {
  const [shader, second, strings, lengths] = args;
  if (typeof second === 'number') return [shader, second, typeof strings === 'string' ? [strings] : strings, lengths ?? null];
  const list = Array.isArray(second) ? second : [second];
  return [shader, list.length, list, null];
}

/** `glCreateShaderProgramv(type, count, strings: string[] | string)`. */
const strArrayNorm = (idx) => (args) => {
  let a = [...args];
  // The TS also takes (type, source) and (type, [sources]).
  if (typeof a[idx - 1] === 'string') a = [...a.slice(0, idx - 1), 1, [a[idx - 1]]];
  else if (Array.isArray(a[idx - 1])) a = [...a.slice(0, idx - 1), a[idx - 1].length, a[idx - 1]];
  if (typeof a[idx] === 'string') a[idx] = [a[idx]];
  return a;
};

/** `glShaderBinary` / `glProgramBinary`: `length` defaults to the binary's byte length. */
const binaryNorm = (binIdx, lenIdx) => (args) => {
  const a = [...args];
  if (a[lenIdx] == null || a[lenIdx] < 0) a[lenIdx] = a[binIdx] == null ? 0 : a[binIdx].byteLength;
  return a;
};

/**
 * `glCallLists(n, type, lists)`: a plain array holds one name per element (one element per byte for the
 * GL_n_BYTES types); the C ABI takes the bytes of an array of `type`. Views and buffers pass through.
 */
const CALL_LISTS_ARRAYS = { 0x1400: Int8Array, 0x1401: Uint8Array, 0x1402: Int16Array, 0x1403: Uint16Array, 0x1404: Int32Array, 0x1405: Uint32Array, 0x1406: Float32Array, 0x1407: Uint8Array, 0x1408: Uint8Array, 0x1409: Uint8Array };
const callListsNorm = (args) => {
  const a = [...args];
  const lists = a[2];
  const ctor = CALL_LISTS_ARRAYS[a[1]];
  if (ctor && Array.isArray(lists)) a[2] = ctor.from(lists);
  return a;
};

/** `glObjectPtrLabel`: the TS `ptr` may be an object (a sync); only numbers cross into the engine. */
const objectPtrNorm = (args) => [typeof args[0] === 'number' ? args[0] : 0, ...args.slice(1)];

/** glMapBuffer*: a Uint8Array view of the mapped range in wasm memory (it detaches if the memory grows). */
function mapCommand(env, c, ranged, named) {
  const gen = genericCommand(env, c);
  const lenCmd = named ? 'glGetNamedBufferParameteri64v' : 'glGetBufferParameteri64v';
  const f = (...args) => {
    // The generic wrapper returns the address (a number), possibly through a Promise (JSPI).
    const r = gen(...args);
    const finish = (ptr) => {
      if (!ptr) return null;
      const len = ranged ? Number(args[2]) : env.mapLength(lenCmd, args[0]);
      return env.mappedView ? env.mappedView(ptr, len) : new Uint8Array(env.mem(), ptr, len);
    };
    return r instanceof Promise ? r.then(finish) : finish(r);
  };
  return f;
}

/** `glGetBufferPointerv(target | buffer, pname)`: the mapped range as a Uint8Array, or null. */
function bufferPointer(env, c, named) {
  return (id, pname) => {
    env.enter();
    const frame = new Frame(env);
    try {
      const p = frame.alloc(8);
      new Uint32Array(env.mem(), p, 1)[0] = 0;
      return env.exec(c.name, [id, pname, p], () => {
        const ptr = new Uint32Array(env.mem(), p, 1)[0];
        if (!ptr || pname !== GL_BUFFER_MAP_POINTER) return null;
        const len = env.mapLength(named ? 'glGetNamedBufferParameteri64v' : 'glGetBufferParameteri64v', id);
        return env.mappedView ? env.mappedView(ptr, len) : new Uint8Array(env.mem(), ptr, len);
      }, () => frame.free());
    } catch (e) { frame.free(); throw e; }
  };
}

/** `glGetVertexAttribPointerv(index, pname)`: the pointer (a buffer offset or a client address) as a number. */
function attribPointer(env, c) {
  return (...args) => {
    env.enter();
    const frame = new Frame(env);
    try {
      const p = frame.alloc(8);
      new Uint32Array(env.mem(), p, 2).fill(0);
      return env.exec(c.name, [...args, p], () => {
        const value = new Uint32Array(env.mem(), p, 1)[0];
        return env.clientPointerValue?.(value) ?? value;
      }, () => frame.free());
    } catch (e) { frame.free(); throw e; }
  };
}

// -- shape wrappers -----------------------------------------------------------------------------------------------

/** The first `k` parameters of C command `c` as converters: JS value (+frame) -> wasm argument. */
function prefixConverters(c, k) {
  return c.params.slice(0, k).map((p) => {
    if (p[1] === 'ptr') { const d = ptrDesc(p); return (v, frame) => toPtr(frame, v, d); }
    const sc = scalarConv(p[1]);
    return sc ?? ((v) => v);
  });
}

/** glGen* / glCreate*: (n) -> number[] of n names. */
function genShape(env, c, k) {
  const conv = prefixConverters(c, k);
  return (...args) => {
    env.enter();
    const n = Math.max(0, Math.trunc(Number(args[k - 1])) || 0);
    const frame = new Frame(env);
    try {
      const raw = conv.map((f, i) => f(args[i], frame));
      const out = frame.alloc(Math.max(n, 1) * 4);
      new Uint8Array(env.mem(), out, Math.max(n, 1) * 4).fill(0);
      return env.exec(c.name, [...raw, out], () => Array.from(new Uint32Array(env.mem().slice(out, out + n * 4))), () => frame.free());
    } catch (e) { frame.free(); throw e; }
  };
}

/** The index of a buffer-size parameter (`bufSize`, `maxLength`) of `c`, or -1. */
const bufSizeIndex = (c) => c.params.findIndex((p) => /^(bufSize|bufsize|maxLength)$/.test(p[0]));

/** Strings returned through (bufSize, length*, char*): the buffer grows until the whole string fits. */
function stringShape(env, c, k, nullable) {
  const conv = prefixConverters(c, k);
  const bufIdx = bufSizeIndex(c);
  const n = c.params.length;
  const lenIdx = c.params.findIndex((p, i) => i > bufIdx && isOutPtr(p) && !isChar(p));
  const strIdx = n - 1;
  return (...args) => {
    env.enter();
    const explicit = bufIdx >= 0 && bufIdx < k && args[bufIdx] != null ? Number(args[bufIdx]) : null;
    let size = explicit ?? 4096;
    const frame = new Frame(env);
    try {
      const raw = new Array(n).fill(0);
      conv.forEach((f, i) => { raw[i] = f(args[i], frame); });
      const lenP = lenIdx >= 0 ? frame.alloc(4) : 0;
      for (;;) {
        const buf = frame.alloc(Math.max(size, 1));
        if (bufIdx >= 0) raw[bufIdx] = size;
        if (lenIdx >= 0) { raw[lenIdx] = lenP; new Int32Array(env.mem(), lenP, 1)[0] = -1; }
        raw[strIdx] = buf;
        new Uint8Array(env.mem(), buf, 1)[0] = 0;
        const r = env.exec(c.name, raw, (_, err) => {
          if (err) return nullable ? null : '';
          let len = lenIdx >= 0 ? new Int32Array(env.mem(), lenP, 1)[0] : -1;
          const u8 = new Uint8Array(env.mem(), buf, Math.max(size, 1));
          if (len < 0) { len = u8.indexOf(0); if (len < 0) len = u8.length; }
          if (explicit === null && len >= size - 1 && size < (1 << 26)) return RETRY;
          return dec.decode(u8.subarray(0, Math.min(len, u8.length)));
        });
        if (r !== RETRY) return r;
        size *= 16;
      }
    } finally { frame.free(); }
  };
}
const RETRY = Symbol('retry');

/**
 * Values through a trailing output pointer: (…) -> number | number[] | boolean[] | ... by the TS return type. The
 * output array is filled with a sentinel; the number of values written is the length-out parameter when there is
 * one (glGetSynciv, glGetAttachedShaders ...), else the last non-sentinel element.
 */
function valuesShape(env, c, k, rk, countArg, nullable = false) {
  const conv = prefixConverters(c, k);
  const n = c.params.length;
  const valIdx = n - 1;
  const e = elemOf(c.params[valIdx][2]) ?? elemOf('GLubyte');
  const bufIdx = bufSizeIndex(c);
  const lenIdx = c.params.findIndex((p, i) => i >= k && i < valIdx && isOutPtr(p));
  const wantBig = rk === 'bigints' || rk === 'u64s';
  const asBool = rk === 'bools';
  return (...args) => {
    env.enter();
    const frame = new Frame(env);
    try {
      const raw = new Array(n).fill(0);
      conv.forEach((f, i) => { raw[i] = f(args[i], frame); });
      let slots = countArg !== undefined ? Math.max(0, Number(args[countArg]) || 0) : 1024;
      if (countArg === undefined && bufIdx >= 0 && bufIdx < k && args[bufIdx] != null) slots = Math.max(slots, Math.ceil(Number(args[bufIdx]) / e.size) || 0);
      slots = Math.max(slots, 1);
      // An omitted optional size (glGetInternalformativ's bufSize) is the capacity of the output array.
      for (let i = 0; i < k; i++) if (args[i] == null && /^(count|bufSize)$/.test(c.params[i][0])) raw[i] = slots;
      for (let i = k; i < n; i++) {
        const p = c.params[i];
        if (i === valIdx) continue;
        if (isOutPtr(p)) { raw[i] = frame.alloc(16); new Uint8Array(env.mem(), raw[i], 16).fill(0); } else if (p[1] !== 'ptr' && /^(count|maxCount|bufSize|size)$/.test(p[0])) raw[i] = slots;
      }
      const vals = frame.alloc(slots * e.size);
      new Uint8Array(env.mem(), vals, slots * e.size).fill(SENTINEL);
      raw[valIdx] = vals;
      return env.exec(c.name, raw, (_, err) => {
        if (err && nullable) return null;
        const u8 = new Uint8Array(env.mem(), vals, slots * e.size);
        let cnt;
        if (countArg !== undefined) cnt = slots;
        else if (lenIdx >= 0) cnt = Math.max(0, Math.min(slots, new Int32Array(env.mem(), raw[lenIdx], 1)[0]));
        else {
          cnt = slots;
          outer: while (cnt > 0) {
            for (let b = (cnt - 1) * e.size; b < cnt * e.size; b++) if (u8[b] !== SENTINEL) break outer;
            cnt--;
          }
        }
        const v = readElems(env, vals, cnt, e, wantBig);
        // SAMPLES is a list even when the query writes zero or one sample counts.
        if ((c.name === 'glGetInternalformativ' || c.name === 'glGetInternalformati64v') && args[2] === 0x80a9) return err ? 0 : v;
        switch (rk) {
          case 'scalar': return cnt ? Number(v[0]) : 0;
          case 'auto': return cnt === 1 ? v[0] : cnt === 0 ? 0 : v;
          case 'array': case 'bigints': return v;
          case 'u64s': return v.map((x) => Number.isSafeInteger(Number(x)) ? Number(x) : x);
          case 'bools': return cnt === 1 ? v[0] !== 0 : v.map((x) => x !== 0);
          case 'bytes': return Uint8Array.from(v);
          default: return v;
        }
      }, () => frame.free());
    } catch (err) { frame.free(); throw err; }
  };
}

/** glGetActiveAttrib / glGetActiveUniform / glGetTransformFeedbackVarying: { name, size, type } | null. */
function activeInfo(env, c) {
  const n = c.params.length; // (program, index, bufSize, length*, size*, type*, name*)
  return (a0, a1) => {
    env.enter();
    let size = 256;
    const frame = new Frame(env);
    try {
      for (;;) {
        const lenP = frame.alloc(16);
        const buf = frame.alloc(size);
        new Uint8Array(env.mem(), lenP, 16).fill(0);
        const raw = [a0, a1, size, lenP, lenP + 4, lenP + 8, buf];
        if (raw.length !== n) throw new Error(`${c.name}: unexpected parameters`);
        const r = env.exec(c.name, raw, (_, err) => {
          if (err) return null;
          const [len, sz, type] = new Int32Array(env.mem(), lenP, 3);
          if (len >= size - 1 && size < (1 << 20)) return RETRY;
          return { name: dec.decode(new Uint8Array(env.mem(), buf, Math.min(len, size))), size: sz, type: type >>> 0 };
        });
        if (r !== RETRY) return r;
        size *= 16;
      }
    } finally { frame.free(); }
  };
}

/** glGetShaderPrecisionFormat(shadertype, precisiontype): { range: [min, max], precision }. */
function precisionFormat(env, c) {
  return (st, pt) => {
    env.enter();
    const frame = new Frame(env);
    try {
      const p = frame.alloc(12);
      new Int32Array(env.mem(), p, 3).fill(0);
      return env.exec(c.name, [st, pt, p, p + 8], () => {
        const [lo, hi, prec] = new Int32Array(env.mem(), p, 3);
        return { range: [lo, hi], precision: prec };
      }, () => frame.free());
    } catch (e) { frame.free(); throw e; }
  };
}

/** glGetDebugMessageLog(count, bufSize?): the logged messages as objects. */
function debugMessageLog(env, c) {
  return (count, bufSize) => {
    env.enter();
    const cnt = Math.max(0, Number(count) >>> 0);
    const size = bufSize == null ? 1 << 16 : Number(bufSize);
    const frame = new Frame(env);
    try {
      const arr = frame.alloc(Math.max(cnt, 1) * 20);
      const log = frame.alloc(Math.max(size, 1));
      const m = Math.max(cnt, 1) * 4;
      return env.exec(c.name, [count, size, arr, arr + m, arr + 2 * m, arr + 3 * m, arr + 4 * m, log], (got) => {
        const g = got >>> 0;
        const u = new Uint32Array(env.mem(), arr, Math.max(cnt, 1) * 5);
        const out = [];
        let off = 0;
        for (let i = 0; i < g; i++) {
          const len = u[4 * Math.max(cnt, 1) + i];
          out.push({ source: u[i], type: u[Math.max(cnt, 1) + i], id: u[2 * Math.max(cnt, 1) + i], severity: u[3 * Math.max(cnt, 1) + i],
            message: dec.decode(new Uint8Array(env.mem(), log + off, Math.max(len - 1, 0))) });
          off += len;
        }
        return out;
      }, () => frame.free());
    } catch (e) { frame.free(); throw e; }
  };
}

/** glGetProgramBinary(program, bufSize?): { format, binary } | null. */
function programBinary(env, c) {
  return (program, bufSize) => {
    env.enter();
    let size = bufSize == null ? null : Number(bufSize);
    if (size === null) {
      const f = new Frame(env);
      try {
        const p = f.alloc(4);
        new Int32Array(env.mem(), p, 1)[0] = 0;
        env.x.glGetProgramiv(program, GL_PROGRAM_BINARY_LENGTH, p);
        size = new Int32Array(env.mem(), p, 1)[0];
      } finally { f.free(); }
    }
    const frame = new Frame(env);
    try {
      const meta = frame.alloc(8);
      const buf = frame.alloc(Math.max(size, 1));
      return env.exec(c.name, [program, size, meta, meta + 4, buf], (_, err) => {
        if (err) return null;
        const [len, format] = new Uint32Array(env.mem(), meta, 2);
        return { format, binary: new Uint8Array(env.mem().slice(buf, buf + len)) };
      }, () => frame.free());
    } catch (e) { frame.free(); throw e; }
  };
}

/** glGetProgramStringARB(target, pname) / glGetNamedProgramStringEXT(program, target, pname): the source (Latin-1) as a string. */
function programString(env, c) {
  const named = c.name === 'glGetNamedProgramStringEXT';
  return (...a) => {
    env.enter();
    const lead = named ? [a[0], a[1]] : [a[0]];
    const frame = new Frame(env);
    try {
      const p = frame.alloc(4);
      new Int32Array(env.mem(), p, 1)[0] = 0;
      if (named) env.x.glGetNamedProgramivEXT(lead[0], lead[1], 0x8627 /* PROGRAM_LENGTH_ARB */, p);
      else env.x.glGetProgramivARB(lead[0], 0x8627, p);
      const size = Math.max(new Int32Array(env.mem(), p, 1)[0], 0);
      const buf = frame.alloc(Math.max(size, 1));
      const ok = a[named ? 2 : 1] === 0x8628; // GL_PROGRAM_STRING_ARB: any other pname is an error (nothing is written)
      return env.exec(c.name, [...a, buf], () => {
        if (!ok) return '';
        let out = '';
        const bytes = new Uint8Array(env.mem(), buf, size);
        for (let i = 0; i < size; i += 8192) out += String.fromCharCode(...bytes.subarray(i, Math.min(size, i + 8192)));
        return out;
      }, () => frame.free());
    } catch (e) { frame.free(); throw e; }
  };
}

/** glAreTexturesResident: true when all are resident, otherwise the per-texture results. */
function texturesResident(env, c) {
  return (n, textures) => {
    env.enter();
    const frame = new Frame(env);
    try {
      const cnt = Math.max(0, Number(n) | 0);
      const tex = frame.buffer(Uint32Array.from(textures ?? [], Number), { base: 'GLuint', isConst: true });
      const res = frame.alloc(Math.max(cnt, 1));
      return env.exec(c.name, [n, tex, res], (r, err) => err ? false : r !== 0 ? true : ({
        resident: false, residences: Array.from(new Uint8Array(env.mem(), res, cnt), (b) => b !== 0),
      }), () => frame.free());
    } catch (e) { frame.free(); throw e; }
  };
}

/** `glReadPixels(x, y, w, h, format, type, data)` / `glReadnPixels(..., bufSize, data)` into a view or a PBO offset. */
function readPixels(env, c, withSize) {
  const dataIdx = withSize ? 7 : 6;
  return (...a) => {
    env.enter();
    const out = a[dataIdx];
    if (out == null || typeof out === 'number') {
      const raw = a.slice(0, dataIdx + 1).map((v, i) => (i === dataIdx ? (out ?? 0) : v));
      return env.exec(c.name, raw);
    }
    const bytes = ArrayBuffer.isView(out) ? new Uint8Array(out.buffer, out.byteOffset, out.byteLength) : new Uint8Array(out);
    const len = bytes.byteLength;
    const [, , w, h] = a;
    // The scratch block is exactly what the caller's destination provides, and both variants go to glReadnPixels
    // with that size (never more than `bufSize` the caller states), so the engine's "destination too small" check
    // sees the real size and a pack state that needs more cannot overrun the block.
    const given = withSize && a[6] != null ? Math.min(Number(a[6]), len) : len;
    const frame = new Frame(env);
    try {
      const p = frame.alloc(Math.max(len, 1));
      new Uint8Array(env.mem(), p, len).set(bytes); // keeps `out` intact when the call fails
      return env.exec('glReadnPixels', [a[0], a[1], w, h, a[4], a[5], given, p], () => { bytes.set(new Uint8Array(env.mem(), p, len)); }, () => frame.free());
    } catch (e) { frame.free(); throw e; }
  };
}

// -- pixel maps and polygon stipple (TS getters that return engine-sized arrays) ----------------------------------

const GL_PIXEL_PACK_BUFFER_BINDING = 0x88ed;
/** `GL_PIXEL_MAP_*_SIZE` of a map is `GL_PIXEL_MAP_* + 0x40`. */
const PIXEL_MAP_SIZE_DELTA = 0x40;
/** Upper bound of a pixel map's entries (GL_MAX_PIXEL_MAP_TABLE) for the scratch block. */
const MAX_PIXEL_MAP_TABLE = 256;

/** One `glGetIntegerv` value (no error is recorded for the pnames used here). */
function getInt(env, pname) {
  const p = env.alloc(4);
  try {
    new Int32Array(env.mem(), p, 1)[0] = 0;
    env.x.glGetIntegerv(pname, p);
    return new Int32Array(env.mem(), p, 1)[0];
  } finally { env.free(p, 4); }
}

const bytesOf = (o) => (ArrayBuffer.isView(o) ? new Uint8Array(o.buffer, o.byteOffset, o.byteLength) : new Uint8Array(o));

/** Imaging readbacks allocate the exact layout reported by the engine, preserving pack gaps. */
function imagingRead(env, c, kind) {
  const bounded = c.name.startsWith('glGetn');
  const histogram = kind === 3 || kind === 4;
  const leadCount = histogram ? 4 : 3;
  return (...a) => {
    env.enter();
    const frame = new Frame(env);
    const raw = a.slice(0, leadCount);
    if (histogram) raw[1] = raw[1] ? 1 : 0;
    const format = a[histogram ? 2 : 1], type = a[histogram ? 3 : 2];
    const pack = getInt(env, GL_PIXEL_PACK_BUFFER_BINDING) !== 0;
    const outputs = [];
    try {
      for (let column = 0; column < (kind === 2 ? 2 : 1); column++) {
        const sizeIdx = leadCount + column * (bounded ? 2 : 1);
        const outIdx = sizeIdx + (bounded ? 1 : 0);
        const out = a[outIdx];
        if (bounded) raw.push(a[sizeIdx]);
        if (pack) { raw.push(typeof out === 'number' ? out : 0); continue; }
        const need = env.x.twilight_imaging_pack_bytes(kind, a[0], format, type, column);
        const view = out != null && typeof out === 'object' ? bytesOf(out) : null;
        if (view && view.byteLength < need) {
          frame.free();
          env.raise(GL_INVALID_OPERATION, `${c.name}: destination too small`);
          return undefined;
        }
        const p = frame.alloc(Math.max(need, 1));
        const scratch = new Uint8Array(env.mem(), p, need);
        scratch.fill(0);
        if (view) scratch.set(view.subarray(0, need));
        raw.push(p);
        outputs.push({ p, need, view });
      }
      if (kind === 2) raw.push(0); // span is unused.
      return env.exec(c.name, raw, (_, err) => {
        if (err || pack) return undefined;
        const values = outputs.map(({ p, need, view }) => {
          const bytes = new Uint8Array(env.mem().slice(p, p + need));
          if (view) { view.set(bytes); return undefined; }
          return bytes;
        });
        return kind === 2 ? { row: values[0], column: values[1] } : values[0];
      }, () => frame.free());
    } catch (e) { frame.free(); throw e; }
  };
}

/**
 * `glGetPixelMap{fv,uiv,usv}(map, values?)` and `glGetnPixelMap*(map, bufSize, values?)`: the engine writes the whole
 * map (its `GL_PIXEL_MAP_*_SIZE` entries) into a scratch block; the TS result is the array (and the entries that fit
 * are copied into `values`). A bound pixel pack buffer takes the data at the offset `values` and nothing returns.
 */
function pixelMap(env, c, withSize) {
  const kind = /(fv|uiv|usv)(ARB|EXT|KHR)?$/.exec(c.name)[1];
  const elem = kind === 'usv' ? 2 : 4;
  const Ctor = kind === 'fv' ? Float32Array : kind === 'uiv' ? Uint32Array : Uint16Array;
  return (...a) => {
    env.enter();
    const map = a[0];
    const out = a[withSize ? 2 : 1];
    const lead = withSize ? [map, a[1]] : [map];
    if (getInt(env, GL_PIXEL_PACK_BUFFER_BINDING) !== 0) return env.exec(c.name, [...lead, typeof out === 'number' ? out : 0]);
    const bytes = MAX_PIXEL_MAP_TABLE * elem;
    const p = env.alloc(bytes);
    new Uint8Array(env.mem(), p, bytes).fill(0);
    return env.exec(c.name, [...lead, p], (_, err) => {
      if (err) return undefined;
      const n = Math.min(getInt(env, map + PIXEL_MAP_SIZE_DELTA), MAX_PIXEL_MAP_TABLE);
      const vals = new Ctor(env.mem().slice(p, p + n * elem));
      if (out && typeof out === 'object') {
        const b = bytesOf(out);
        const k = Math.min(n * elem, b.byteLength - (b.byteLength % elem));
        b.set(new Uint8Array(vals.buffer, 0, k));
      }
      return Array.from(vals);
    }, () => env.free(p, bytes));
  };
}

/** Bytes of a pack of the 32x32 polygon stipple bitmap with the current pack state (TS `bitmapImageSize`). */
function stippleBytes(env) {
  const align = Math.max(getInt(env, 0xd05) /* PACK_ALIGNMENT */, 1);
  const rowLength = getInt(env, 0xd02);
  const skipRows = getInt(env, 0xd03);
  const skipPixels = getInt(env, 0xd04);
  const l = rowLength > 0 ? rowLength : 32;
  const rowStride = Math.ceil(l / (8 * align)) * align;
  return Math.floor(skipPixels / 8) + skipRows * rowStride + 31 * rowStride + Math.ceil(((skipPixels % 8) + 32) / 8);
}

/** `glGetPolygonStipple(mask?)` / `glGetnPolygonStipple(bufSize, pattern?)`: the packed pattern as a Uint8Array. */
function polygonStipple(env, c, withSize) {
  return (...a) => {
    env.enter();
    const out = a[withSize ? 1 : 0];
    const lead = withSize ? [a[0]] : [];
    if (getInt(env, GL_PIXEL_PACK_BUFFER_BINDING) !== 0) return env.exec(c.name, [...lead, typeof out === 'number' ? out : 0]);
    const need = stippleBytes(env);
    const view = out && typeof out === 'object' ? bytesOf(out) : null;
    const size = Math.max(need, 1);
    const p = env.alloc(size);
    new Uint8Array(env.mem(), p, size).fill(0);
    return env.exec(c.name, [...lead, p], (_, err) => {
      if (err) return undefined;
      if (view && view.byteLength < need) { env.raise(GL_INVALID_OPERATION, `${c.name}: destination too small`); return undefined; }
      const res = view ?? new Uint8Array(need);
      res.set(new Uint8Array(env.mem(), p, need));
      return res;
    }, () => env.free(p, size));
  };
}

/** glGetIntegerv & co: the value count comes from the engine (`twilight_value_count*`). */
/** Queries whose TS result is an array even when it has one element (GL_PROGRAM_BINARY_FORMATS, GL_SHADER_BINARY_FORMATS). */
const ARRAY_PNAMES = new Set([0x87ff, 0x8df8]);

export function stateGetter(env, c, indexed) {
  const bytes = { glGetIntegerv: 4, glGetInteger64v: 8, glGetFloatv: 4, glGetDoublev: 8, glGetBooleanv: 1 };
  const base = c.name.replace('i_v', 'v');
  const size = bytes[base];
  const ctor = { 4: base.includes('Float') ? Float32Array : Int32Array, 8: base.includes('Double') ? Float64Array : BigInt64Array, 1: Uint8Array }[size];
  const bool = base === 'glGetBooleanv';
  const conv = bool ? (b) => b !== 0 : Number;
  return (a, b) => {
    env.enter();
    const n = indexed ? env.x.twilight_value_count_indexed(a, b) : env.x.twilight_value_count(a);
    // An invalid pname is still sent (a scratch slot) so that GL records the error.
    const slots = n < 0 ? 16 : Math.max(n, 1);
    const p = env.alloc(slots * size);
    try {
      new Uint8Array(env.mem(), p, slots * size).fill(0);
      return env.exec(c.name, indexed ? [a, b, p] : [a, p], () => {
        if (n < 0) return bool ? false : 0;
        const v = Array.from(new ctor(env.mem(), p, n), conv);
        return n === 1 && !ARRAY_PNAMES.has(a) ? v[0] : v;
      });
    } finally { env.free(p, slots * size); }
  };
}

/** External-memory UUID queries always write sixteen bytes. */
function unsignedByteState(env, c) {
  const indexed = c.name === 'glGetUnsignedBytei_vEXT';
  return (...args) => {
    env.enter();
    const frame = new Frame(env);
    try {
      const p = frame.alloc(16);
      new Uint8Array(env.mem(), p, 16).fill(0);
      const out = args[indexed ? 2 : 1];
      return env.exec(c.name, indexed ? [args[0], args[1], p] : [args[0], p], (_, err) => {
        const bytes = new Uint8Array(env.mem().slice(p, p + 16));
        if (out != null) {
          if (!err) out.set(bytes);
          return;
        }
        return bytes;
      }, () => frame.free());
    } catch (e) { frame.free(); throw e; }
  };
}
const CALLBACKS = /^glDebugMessageCallback|^glDebugMessageCallbackAMD$/;

/**
 * `glDebugMessageCallback*(callback, userParam)`: a JS function cannot be a wasm function pointer. The engine is told
 * a callback exists (a non-zero marker) so that it queues the messages; the facade delivers them after each command
 * (`callback(source, type, id, severity, message, userParam)`; the AMD form `(id, category, severity, message, user)`).
 */
function debugCallback(env, c) {
  return (callback, userParam) => {
    env.enter();
    const cb = typeof callback === 'function' ? callback : null;
    env.dbg.cb = cb;
    env.dbg.user = userParam;
    env.dbg.amd = /AMD$/.test(c.name);
    return env.exec(c.name, [cb ? 1 : 0, 0]);
  };
}

/**
 * `glSelectBuffer(size, array?)` / `glFeedbackBuffer(size, type, array?)`: the engine keeps the client pointer and
 * writes the records at `glRenderMode`, so the buffer lives in a block of wasm memory that stays allocated (initialised
 * from the array). `renderMode` copies the words the engine changed back into the caller's array. The block of the
 * previous call is kept one more call (a rejected call leaves the older pointer in the engine); older ones are freed.
 */
function renderBuffer(env, c) {
  const select = c.name === 'glSelectBuffer';
  return (...a) => {
    env.enter();
    const size = Number(a[0]) || 0;
    const type = select ? undefined : a[1];
    const arr = select ? a[1] : a[2];
    const st = (env.rmBuffers ??= { select: [], feedback: [], curSelect: null, curFeedback: null });
    const words = Math.max(0, size);
    let p = 0;
    let region = null;
    if (arr && typeof arr === 'object' && words > 0) {
      p = env.alloc(words * 4);
      const Ctor = select ? Uint32Array : Float32Array;
      const view = new Ctor(env.mem(), p, words);
      for (let i = 0; i < words; i++) view[i] = i < arr.length ? arr[i] : 0;
      region = { p, words, arr, Ctor };
    }
    const kind = select ? st.select : st.feedback;
    if (region) kind.push(region);
    while (kind.length > 2) { const o = kind.shift(); env.free(o.p, o.words * 4); }
    if (select) st.curSelect = region; else st.curFeedback = region;
    return env.exec(c.name, select ? [size, p] : [size, type, p]);
  };
}

/** `glRenderMode(mode)`: after the engine wrote the select / feedback buffer, its changed words go to the array. */
function renderMode(env, c) {
  return (mode) => {
    env.enter();
    const st = env.rmBuffers;
    const regs = st ? [st.curSelect, st.curFeedback].filter(Boolean) : [];
    const before = regs.map((r) => new r.Ctor(env.mem().slice(r.p, r.p + r.words * 4)));
    return env.exec(c.name, [mode], (r) => {
      regs.forEach((reg, k) => {
        const now = new reg.Ctor(env.mem(), reg.p, reg.words);
        for (let i = 0; i < reg.words && i < reg.arr.length; i++) {
          if (!Object.is(now[i], before[k][i])) reg.arr[i] = now[i];
        }
      });
      return r;
    });
  };
}

/** The wrapper of command `c`. */
export function buildCommand(env, c) {
  const name = c.name;
  const t = TS_SIGS[name];
  const n = c.params.length;
  // Hand-written.
  const imaging = /^glGet(n)?(ColorTable|ConvolutionFilter|SeparableFilter|Histogram|Minmax)$/.exec(name);
  if (imaging) return imagingRead(env, c, ['ColorTable', 'ConvolutionFilter', 'SeparableFilter', 'Histogram', 'Minmax'].indexOf(imaging[2]));
  if (/^glGet(Integer|Integer64|Float|Double|Boolean)v$/.test(name)) return stateGetter(env, c, false);
  if (/^glGet(Integer|Integer64|Float|Double|Boolean)i_v$/.test(name)) return stateGetter(env, c, true);
  if (name === 'glReadPixels') return readPixels(env, c, false);
  if (/^glReadnPixels(ARB|EXT|KHR)?$/.test(name)) return readPixels(env, c, true);
  if (/^gl(Named)?BufferData(ARB|EXT)?$/.test(name)) return bufferData(env, c, bufferDataNorm, 1, 2);
  if (/^gl(Named)?BufferSubData(ARB|EXT)?$/.test(name)) return bufferData(env, c, bufferSubDataNorm, 2, 3);
  if (name === 'glGetProgramStringARB' || name === 'glGetNamedProgramStringEXT') return programString(env, c);
  if (name === 'glShaderSource' || name === 'glShaderSourceARB') return genericCommand(env, c, shaderSourceNorm);
  if (name === 'glCreateShaderProgramv') return genericCommand(env, c, strArrayNorm(2));
  if (name === 'glShaderBinary') return genericCommand(env, c, binaryNorm(3, 4));
  if (name === 'glProgramBinary') return genericCommand(env, c, binaryNorm(2, 3));
  if (name === 'glCallLists') return genericCommand(env, c, callListsNorm);
  if (name === 'glObjectPtrLabel') return genericCommand(env, c, objectPtrNorm);
  if (/^glMapBuffer(ARB|OES)?$/.test(name)) return mapCommand(env, c, false, false);
  if (/^glMapBufferRange(EXT|ARB)?$/.test(name)) return mapCommand(env, c, true, false);
  if (/^glMapNamedBuffer(EXT)?$/.test(name)) return mapCommand(env, c, false, true);
  if (/^glMapNamedBufferRange(EXT)?$/.test(name)) return mapCommand(env, c, true, true);
  if (/^glGetBufferPointerv(ARB|OES|KHR)?$/.test(name)) return bufferPointer(env, c, false);
  if (/^glGetNamedBufferPointerv(EXT)?$/.test(name)) return bufferPointer(env, c, true);
  if (/^glGetVertexAttribPointerv(ARB|NV)?$/.test(name)) return attribPointer(env, c);
  if (/^glGetVertexArrayPointer(i_)?vEXT$/.test(name)) return attribPointer(env, c);
  if (/^glGetPixelMap(fv|uiv|usv)$/.test(name)) return pixelMap(env, c, false);
  if (/^glGetnPixelMap(fv|uiv|usv)(ARB|EXT|KHR)?$/.test(name)) return pixelMap(env, c, true);
  if (name === 'glGetPolygonStipple') return polygonStipple(env, c, false);
  if (/^glGetnPolygonStipple(ARB|EXT|KHR)?$/.test(name)) return polygonStipple(env, c, true);
  if (/^glGetUnsignedByte(i_)?vEXT$/.test(name)) return unsignedByteState(env, c);
  const perf = perfCommand(env, c);
  if (perf) return perf;
  if (CALLBACKS.test(name)) return debugCallback(env, c);
  if (name === 'glFeedbackBuffer' || name === 'glSelectBuffer') return renderBuffer(env, c);
  if (name === 'glRenderMode') return renderMode(env, c);
  if (name === 'glGetPointerv') {
    return (pname) => {
      env.enter();
      const frame = new Frame(env);
      try {
        const p = frame.alloc(4);
        new Uint32Array(env.mem(), p, 1)[0] = 0;
        return env.exec(name, [pname, p], (_, err) => {
          if (err) return null;
          if (pname === 0x8244) return env.dbg.cb;
          if (pname === 0x8245) return env.dbg.user;
          if (pname === 0x0df0) return env.rmBuffers?.curFeedback?.arr ?? null;
          if (pname === 0x0df3) return env.rmBuffers?.curSelect?.arr ?? null;
          const value = new Uint32Array(env.mem(), p, 1)[0];
          return env.clientPointerValue?.(value) ?? value;
        }, () => frame.free());
      } catch (e) { frame.free(); throw e; }
    };
  }
  if (t && t.p.length < n) {
    const k = t.p.length;
    const outs = c.params.slice(k).filter(isOutPtr);
    const rk = retKind(t.r);
    if (/^glGet(ActiveAttrib|ActiveUniform|ActiveAttribARB|ActiveUniformARB|TransformFeedbackVarying|TransformFeedbackVaryingEXT)$/.test(name) && n === 7) return activeInfo(env, c);
    if (name === 'glGetShaderPrecisionFormat') return precisionFormat(env, c);
    if (name === 'glGetDebugMessageLog') return debugMessageLog(env, c);
    if (name === 'glGetProgramBinary') return programBinary(env, c);
    if (name === 'glAreTexturesResident') return texturesResident(env, c);
    if (/^gl(Gen|Create)/.test(name) && outs.length === 1 && c.params[n - 1][2] === 'GLuint' && k >= 1 && c.params[k - 1][1] === 'i32') return genShape(env, c, k);
    if (outs.length >= 1 && isChar(c.params[n - 1]) && isOutPtr(c.params[n - 1]) && rk === 'string') return stringShape(env, c, k, t.r.includes('null'));
    if (outs.length >= 1 && isOutPtr(c.params[n - 1]) && rk !== 'other' && rk !== 'string') {
      const countArg = name === 'glGetUniformIndices' || name === 'glGetActiveUniformsiv' ? 1 : undefined;
      return valuesShape(env, c, k, rk, countArg, t.r.includes('null'));
    }
  }
  const persistent = (!!t && t.p.some((p) => p[1].includes('ClientPointer')))
    || /^glVertexAttrib(I|L)?Pointer(ARB|EXT|NV)?$/.test(name);
  const generic = genericCommand(env, c, null, persistent);
  // Bindless handles are 64-bit at the C ABI, but the TS API exposes its handles as numbers.
  if (t?.r === 'number' && (c.ret === 'u64' || c.ret === 'i64')) {
    return (...args) => {
      const result = generic(...args);
      return result instanceof Promise ? result.then(Number) : Number(result);
    };
  }
  return generic;
}

/** TS-only conveniences and the `...Async` variants of the blocking commands. */
export function extras(env, gl) {
  const GL_TIMEOUT_EXPIRED = 0x911b;
  const GL_CONDITION_SATISFIED = 0x911c;
  const GL_WAIT_FAILED = 0x911d;
  const GL_QUERY_RESULT = 0x8866;
  const one = (gen) => () => gl[gen](1)[0];
  gl.glGenBuffer = one('glGenBuffers');
  gl.glGenTexture = one('glGenTextures');
  gl.glGenVertexArray = one('glGenVertexArrays');
  gl.glGetInteger = (pname) => { const v = gl.glGetIntegerv(pname); return Array.isArray(v) ? v[0] : v; };
  // The Rust commands that wait return Promises already: the Async variants are the same calls.
  gl.glGetBufferSubDataAsync = (...a) => Promise.resolve(gl.glGetBufferSubData(...a));
  gl.glGetNamedBufferSubDataAsync = (...a) => Promise.resolve(gl.glGetNamedBufferSubData(...a));
  gl.glMapBufferRangeAsync = (...a) => Promise.resolve(gl.glMapBufferRange(...a));
  // As the TS engine: resolves once the fence is signaled (the timeout is ignored), without suspending the wasm
  // stack, so other GL calls may run meanwhile. The non-blocking call (timeout 0) validates and polls.
  gl.glClientWaitSyncAsync = async (sync, flags = 0, _timeout = 0) => {
    const r = gl.glClientWaitSync(sync, flags, 0);
    if (r !== GL_TIMEOUT_EXPIRED) return r;
    for (;;) {
      env.enter();
      const f = env.x.twilight_sync_future(env.handle, sync);
      if (f < 0) return GL_CONDITION_SATISFIED;
      if (await env.loaded.waitFuture(f) === 3) return GL_WAIT_FAILED;
    }
  };
  gl.glGetQueryObjectAsync = (id) => Promise.resolve(gl.glGetQueryObjectui64v(id, GL_QUERY_RESULT));
  // The fixed-function attribute hook of the TS engine: saves the groups of `mask`, returns the restore function (here
  // the attribute stack, which saves the other groups of the mask too).
  gl.ffSaveAttrib = (mask) => { gl.glPushAttrib(mask); return () => { gl.glPopAttrib(); }; };
  gl.glslOptions = unsupported('glslOptions', 'the GLSL translator lives in Rust');
  gl.glslVersions = unsupported('glslVersions', 'the GLSL translator lives in Rust');
}

export { ELEM, retConv };
