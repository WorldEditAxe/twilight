// Argument marshalling of the facade: copies JS values into the wasm linear memory for pointer parameters and back.
//
// A `Frame` owns the wasm blocks of one command call: `frame.buffer(value, desc)` copies a TypedArray / ArrayBuffer /
// Array / string into a fresh block and returns its address; for a non-const pointer the bytes are copied back by
// `frame.finish()` after the call. All blocks are released by `frame.free()`.
//
// Rules of the generic pointer path (`toPtr`), by the JS value passed for a pointer parameter:
//   null / undefined          -> 0 (no data)
//   number / bigint           -> passed as is (a buffer offset, a client address)
//   string                    -> UTF-8 + NUL
//   ArrayBuffer / TypedArray  -> its bytes (`void*`, or the same element type); another element type is converted
//                                element-wise to the C element type
//   Array / array-like        -> converted element-wise to the C element type (booleans as 0/1, BigInt for 64-bit)
//   depth-2 pointers (`char**`, `void**`) take an array of strings / views / numbers.

/** C element type of a pointee -> [typed array constructor, size in bytes]. */
export const ELEM = {
  GLbyte: ['i8'], GLubyte: ['u8'], GLboolean: ['u8'], GLchar: ['u8'], GLcharARB: ['u8'],
  GLshort: ['i16'], GLushort: ['u16'], GLhalf: ['u16'], GLhalfNV: ['u16'], GLhalfARB: ['u16'],
  GLint: ['i32'], GLsizei: ['i32'], GLfixed: ['i32'], GLclampx: ['i32'],
  GLenum: ['u32'], GLuint: ['u32'], GLbitfield: ['u32'], GLhandleARB: ['u32'],
  // wasm32: pointer-sized integers are 32-bit.
  GLintptr: ['i32'], GLsizeiptr: ['i32'], GLintptrARB: ['i32'], GLsizeiptrARB: ['i32'], GLvdpauSurfaceNV: ['i32'],
  GLfloat: ['f32'], GLclampf: ['f32'], GLdouble: ['f64'], GLclampd: ['f64'],
  GLint64: ['i64'], GLint64EXT: ['i64'], GLuint64: ['u64'], GLuint64EXT: ['u64'],
};
export const CTORS = {
  i8: Int8Array, u8: Uint8Array, i16: Int16Array, u16: Uint16Array, i32: Int32Array, u32: Uint32Array,
  f32: Float32Array, f64: Float64Array, i64: BigInt64Array, u64: BigUint64Array,
};
const enc = new TextEncoder();

/** `{ t, ctor, size }` of a C base type name, or null for `void` / unknown (raw bytes). */
export function elemOf(base) {
  const e = ELEM[base];
  if (!e) return null;
  const ctor = CTORS[e[0]];
  return { t: e[0], ctor, size: ctor.BYTES_PER_ELEMENT, big: e[0] === 'i64' || e[0] === 'u64' };
}

/** A JS value as an element of a typed array of `e` (BigInt for 64-bit, 0/1 for booleans). */
const toElem = (e, v) => (e.big ? BigInt.asUintN(64, BigInt(v ?? 0)) : typeof v === 'boolean' ? (v ? 1 : 0) : v);

/** Extra bytes allocated after an output `void*` array: pack state (row length, alignment) may need more room. */
const OUT_PAD = 65536;

/** The wasm blocks of one command call. */
export class Frame {
  constructor(env) {
    this.env = env;
    this.blocks = [];
    this.after = [];
  }

  /** Allocates `n` bytes (released by `free`). */
  alloc(n) {
    const p = this.env.alloc(n);
    this.blocks.push([p, n]);
    return p;
  }

  /** Copies `bytes` into a new block (`extra` more bytes are allocated after them). */
  bytes(bytes, extra = 0) {
    const p = this.alloc(bytes.byteLength + extra);
    new Uint8Array(this.env.mem(), p, bytes.byteLength).set(bytes);
    return p;
  }

  /** A NUL-terminated UTF-8 copy of `s`. */
  cstr(s) {
    const b = enc.encode(s);
    const p = this.alloc(b.byteLength + 1);
    const u8 = new Uint8Array(this.env.mem(), p, b.byteLength + 1);
    u8.set(b);
    u8[b.byteLength] = 0;
    return p;
  }

  /**
   * Copies a JS array / view into a block for the pointee `d` ({ base, isConst }); `minBytes` is the least size to
   * allocate for an output array (the engine writes as much as the GL state says, not what the JS array holds).
   */
  buffer(v, d, minBytes = 0) {
    const out = !d.isConst;
    const e = elemOf(d.base);
    if (v instanceof ArrayBuffer || (typeof SharedArrayBuffer !== 'undefined' && v instanceof SharedArrayBuffer)) v = new Uint8Array(v);
    if (ArrayBuffer.isView(v)) {
      const bytes = new Uint8Array(v.buffer, v.byteOffset, v.byteLength);
      if (!e || v.constructor === e.ctor || (e.size === 1 && bytes.byteLength === v.length)) {
        const len = bytes.byteLength;
        const size = Math.max(len + (out ? (e ? 256 : OUT_PAD + (len >> 1)) : 0), minBytes);
        const p = this.bytes(bytes, size - len);
        if (out) this.after.push(() => bytes.set(new Uint8Array(this.env.mem(), p, len)));
        return p;
      }
      return this.elements(v, e, out, minBytes);
    }
    if (typeof v === 'object' && typeof v.length === 'number') {
      if (!e) {
        const p = this.bytes(Uint8Array.from(v, Number), out ? OUT_PAD : 0);
        if (out) this.after.push(() => { const b = new Uint8Array(this.env.mem(), p, v.length); for (let i = 0; i < b.length; i++) v[i] = b[i]; });
        return p;
      }
      return this.elements(v, e, out, minBytes);
    }
    throw new TypeError(`Twilight: cannot pass a ${typeof v} for a ${d.base}* parameter`);
  }

  /** Element-wise conversion of `src` (an array or a view of another element type) to typed array `e`. */
  elements(src, e, out, minBytes) {
    const n = src.length;
    const typed = new e.ctor(n);
    for (let i = 0; i < n; i++) typed[i] = toElem(e, src[i]);
    const len = typed.byteLength;
    const p = this.bytes(new Uint8Array(typed.buffer), Math.max(len + (out ? 256 : 0), minBytes) - len);
    if (out) {
      this.after.push(() => {
        const back = new e.ctor(this.env.mem().slice(p, p + len));
        const keepBig = e.big && (src instanceof BigInt64Array || src instanceof BigUint64Array);
        for (let i = 0; i < n; i++) src[i] = e.big && !keepBig ? Number(back[i]) : back[i];
      });
    }
    return p;
  }

  /** A table of pointers (`char**`, `void**`): elements are strings, views / arrays (copied) or numbers (as is). */
  table(arr, d) {
    if (!arr || typeof arr.length !== 'number') throw new TypeError('Twilight: an array is required for a pointer-to-pointer parameter');
    const n = arr.length;
    const ptrs = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
      const v = arr[i];
      ptrs[i] = v == null ? 0 : typeof v === 'number' ? v
        : typeof v === 'string' ? this.cstr(v)
          : this.buffer(v, { base: d.base, isConst: true });
    }
    return this.bytes(new Uint8Array(ptrs.buffer));
  }

  /** Copies the output arrays back into the JS arrays (after the call). */
  finish() {
    for (const f of this.after) f();
    this.after.length = 0;
  }

  free() {
    for (const [p, n] of this.blocks) this.env.free(p, n);
    this.blocks.length = 0;
  }
}

/** The wasm address / value for a pointer parameter `d` ({ base, depth, isConst }) given JS value `v`. */
export function toPtr(frame, v, d, minBytes = 0) {
  if (v == null) return 0;
  switch (typeof v) {
    case 'number': return v;
    case 'bigint': return Number(v);
    case 'boolean': return v ? 1 : 0;
    case 'function': throw new Error('Twilight: callbacks cannot be passed to the Rust engine yet');
    case 'string': return d.depth >= 2 ? frame.table([v], d) : frame.cstr(v);
    default:
  }
  if (d.depth === 0) throw new TypeError(`Twilight: expected a number for the ${d.base} parameter`);
  if (d.depth >= 2) return frame.table(v, d);
  return frame.buffer(v, d, minBytes);
}

/** Describes a `["name", "ptr", base, const, depth]` parameter of gen/commands.mjs. */
export function ptrDesc(p) {
  return { base: p[2], isConst: p[3] === 1, depth: p[4] };
}

/** Converter of a scalar parameter of `kind`, or null when the value is passed unchanged. */
export function scalarConv(kind) {
  switch (kind) {
    case 'bool': return (v) => (v ? 1 : 0);
    case 'i64': return (v) => BigInt.asIntN(64, BigInt(v ?? 0));
    case 'u64': return (v) => BigInt.asUintN(64, BigInt(v ?? 0));
    default: return null;
  }
}

/** Post-processing of a command's return value by kind, or null. */
export function retConv(kind) {
  return kind === 'bool' ? (v) => v !== 0 : kind === 'u32' ? (v) => v >>> 0 : null;
}

/** Commands whose last output `void*` parameter can be written up to `size` bytes (the index of the size argument). */
const OUT_SIZE_ARG = {
  glGetBufferSubData: 2, glGetBufferSubDataARB: 2, glGetNamedBufferSubData: 2, glGetNamedBufferSubDataEXT: 2,
  glGetnTexImage: 4, glGetnTexImageARB: 4, glGetTextureImage: 4, glGetTextureImageEXT: 4, glGetTextureSubImage: 10,
  glGetnCompressedTexImage: 2, glGetnCompressedTexImageARB: 2, glGetCompressedTextureImage: 2, glGetCompressedTextureSubImage: 10,
  glGetnColorTable: 3, glGetnConvolutionFilter: 4, glGetnHistogram: 5, glGetnMinmax: 4, glGetnSeparableFilter: 4,
};

/**
 * The generic wrapper of command `c` (an entry of gen/commands.mjs): scalars are converted, pointers marshalled by
 * `toPtr`, outputs copied back, blocking commands return a Promise. `norm(args)` may rewrite the JS arguments first.
 */
export function genericCommand(env, c, norm = null, persistent = false) {
  const n = c.params.length;
  const sconv = c.params.map((p) => (p[1] === 'ptr' ? null : scalarConv(p[1])));
  const pdesc = c.params.map((p) => (p[1] === 'ptr' ? ptrDesc(p) : null));
  const hasPtr = pdesc.some((d) => d);
  const post = retConv(c.ret);
  const sizeArg = OUT_SIZE_ARG[c.name];
  return (...args0) => {
    env.enter();
    const args = norm ? norm(args0) : args0;
    const frame = hasPtr ? new Frame(env) : null;
    const raw = new Array(n);
    try {
      for (let i = 0; i < n; i++) {
        const d = pdesc[i];
        if (d) {
          const v = args[i];
          if (persistent && ArrayBuffer.isView(v) && env.clientPointer) {
            raw[i] = env.clientPointer(v);
            continue;
          }
          if (persistent && ArrayBuffer.isView(v) && !env.hasReadClientMemory) {
            throw new Error(`${c.name}: client-memory arrays are not supported by the Rust engine facade yet (pass a buffer offset)`);
          }
          const need = sizeArg !== undefined && !d.isConst && d.depth === 1 ? Number(args[sizeArg]) || 0 : 0;
          raw[i] = toPtr(frame, v, d, need);
        } else raw[i] = sconv[i] ? sconv[i](args[i]) : args[i];
      }
    } catch (e) {
      frame?.free();
      throw e;
    }
    return env.exec(c.name, raw, (r) => { frame?.finish(); return post ? post(r) : r; }, frame ? () => frame.free() : null);
  };
}
