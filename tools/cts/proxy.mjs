// Main-thread WebGL2RenderingContext proxy over the GL worker (synchronous calls via Atomics.wait).
import { Worker } from 'node:worker_threads';
import v8 from 'node:v8';
import fs from 'node:fs';
import { WebGL2Adapter, C, sourceOffset } from './webgl2-adapter.mjs';
import { flipRows, installMedia, premultiply, toRGBA, unpremultiply } from './dom-media.mjs';
import { WEBGL1_CONSTANTS, WEBGL2_CONSTANTS } from './webgl-constants.mjs';
import { installWorkers } from './dom-workers.mjs';

// WebIDL: required argument counts of overloaded entry points (fewer arguments throw a TypeError).
/** The methods only WebGL2RenderingContext has (WebGL 2.0 IDL); a WebGL 1 context gets the others (and the bridge's own). */
const WEBGL2_ONLY_METHODS = new Set(`copyBufferSubData getBufferSubData blitFramebuffer framebufferTextureLayer invalidateFramebuffer
  invalidateSubFramebuffer readBuffer getInternalformatParameter renderbufferStorageMultisample texStorage2D texStorage3D texImage3D
  texSubImage3D copyTexSubImage3D compressedTexImage3D compressedTexSubImage3D getFragDataLocation uniform1ui uniform2ui uniform3ui
  uniform4ui uniform1uiv uniform2uiv uniform3uiv uniform4uiv uniformMatrix2x3fv uniformMatrix3x2fv uniformMatrix2x4fv uniformMatrix4x2fv
  uniformMatrix3x4fv uniformMatrix4x3fv vertexAttribI4i vertexAttribI4iv vertexAttribI4ui vertexAttribI4uiv vertexAttribIPointer
  vertexAttribDivisor drawArraysInstanced drawElementsInstanced drawRangeElements drawBuffers clearBufferfv clearBufferiv clearBufferuiv
  clearBufferfi createQuery deleteQuery isQuery beginQuery endQuery getQuery getQueryParameter createSampler deleteSampler isSampler
  bindSampler samplerParameteri samplerParameterf getSamplerParameter fenceSync isSync deleteSync clientWaitSync waitSync
  getSyncParameter createTransformFeedback deleteTransformFeedback isTransformFeedback bindTransformFeedback beginTransformFeedback
  endTransformFeedback transformFeedbackVaryings getTransformFeedbackVarying pauseTransformFeedback resumeTransformFeedback
  bindBufferBase bindBufferRange getIndexedParameter getUniformIndices getActiveUniforms getUniformBlockIndex
  getActiveUniformBlockParameter getActiveUniformBlockName uniformBlockBinding createVertexArray deleteVertexArray isVertexArray
  bindVertexArray`.split(/\s+/));
const MIN_ARGS = { compressedTexImage2D: 7, compressedTexSubImage2D: 8, compressedTexImage3D: 8, compressedTexSubImage3D: 10 };
const SYNC_PREFIX = /^(create|get|is|check|fenceSync|clientWaitSync|readPixels|finish)/;
// WebGL IDL: arguments declared non-nullable (passing null throws a TypeError before reaching GL).
const NON_NULL = {
  attachShader: [0, 1], detachShader: [0, 1], bindAttribLocation: [0], compileShader: [0], getActiveAttrib: [0], getActiveUniform: [0],
  getAttachedShaders: [0], getAttribLocation: [0], getProgramParameter: [0], getProgramInfoLog: [0], getShaderParameter: [0],
  getShaderInfoLog: [0], getShaderSource: [0], getUniform: [0, 1], getUniformLocation: [0], linkProgram: [0], shaderSource: [0],
  validateProgram: [0], getFragDataLocation: [0], getUniformIndices: [0], getActiveUniforms: [0], getUniformBlockIndex: [0],
  getActiveUniformBlockParameter: [0], getActiveUniformBlockName: [0], uniformBlockBinding: [0], transformFeedbackVaryings: [0],
  getTransformFeedbackVarying: [0], getQueryParameter: [0], getSyncParameter: [0], clientWaitSync: [0], waitSync: [0],
  samplerParameteri: [0], samplerParameterf: [0], getSamplerParameter: [0], bufferSubData: [2], getBufferSubData: [2], beginQuery: [1],
};
// WebIDL interface-typed arguments: an object of another interface throws a TypeError.
const PROGRAM_FIRST = ['attachShader', 'detachShader', 'bindAttribLocation', 'getActiveAttrib', 'getActiveUniform', 'getAttachedShaders',
  'getAttribLocation', 'getProgramParameter', 'getProgramInfoLog', 'getUniform', 'getUniformLocation', 'linkProgram', 'validateProgram',
  'useProgram', 'deleteProgram', 'isProgram', 'getFragDataLocation', 'getUniformIndices', 'getActiveUniforms', 'getUniformBlockIndex',
  'getActiveUniformBlockParameter', 'getActiveUniformBlockName', 'uniformBlockBinding', 'transformFeedbackVaryings', 'getTransformFeedbackVarying'];
const SHADER_FIRST = ['compileShader', 'getShaderParameter', 'getShaderInfoLog', 'getShaderSource', 'shaderSource', 'deleteShader', 'isShader'];
const TYPED_ARGS = Object.fromEntries([
  ...PROGRAM_FIRST.map((m) => [m, { 0: 'WebGLProgram' }]),
  ...SHADER_FIRST.map((m) => [m, { 0: 'WebGLShader' }]),
]);
TYPED_ARGS.attachShader[1] = 'WebGLShader';
TYPED_ARGS.detachShader[1] = 'WebGLShader';
TYPED_ARGS.getUniform[1] = 'WebGLUniformLocation';
for (const n of [1, 2, 3, 4]) {
  for (const t of ['f', 'i', 'ui', 'fv', 'iv', 'uiv']) TYPED_ARGS[`uniform${n}${t}`] = { 0: 'WebGLUniformLocation' };
}
Object.assign(TYPED_ARGS, {
  bindBuffer: { 1: 'WebGLBuffer' }, bindBufferBase: { 2: 'WebGLBuffer' }, bindBufferRange: { 2: 'WebGLBuffer' },
  bindFramebuffer: { 1: 'WebGLFramebuffer' }, bindRenderbuffer: { 1: 'WebGLRenderbuffer' }, bindTexture: { 1: 'WebGLTexture' },
  framebufferRenderbuffer: { 3: 'WebGLRenderbuffer' }, framebufferTexture2D: { 3: 'WebGLTexture' }, framebufferTextureLayer: { 2: 'WebGLTexture' },
  bindSampler: { 1: 'WebGLSampler' }, bindVertexArray: { 0: 'WebGLVertexArrayObject' }, bindTransformFeedback: { 1: 'WebGLTransformFeedback' },
  beginQuery: { 1: 'WebGLQuery' },
});
for (const m of ['2', '3', '4', '2x3', '3x2', '2x4', '4x2', '3x4', '4x3']) TYPED_ARGS[`uniformMatrix${m}fv`] = { 0: 'WebGLUniformLocation' };
// WebIDL BufferSource / ArrayBufferView arguments (anything else throws a TypeError).
const BUFFER_SOURCE_ARGS = { bufferSubData: 2, getBufferSubData: 2 };
// WebIDL (Float32List / Int32List / Uint32List) sequence-or-view arguments: anything not iterable throws a TypeError.
const SEQUENCE_ARGS = {};
for (const n of [1, 2, 3, 4]) for (const t of ['fv', 'iv', 'uiv']) SEQUENCE_ARGS[`uniform${n}${t}`] = 1;
for (const m of ['2', '3', '4', '2x3', '3x2', '2x4', '4x2', '3x4', '4x3']) SEQUENCE_ARGS[`uniformMatrix${m}fv`] = 2;
// WebIDL pixel / data arguments: compressed image data is a non-null ArrayBufferView (or a pixel unpack buffer offset);
// the TexImageSource of the DOM overloads is non-null; WebGL 1 texImage2D / texSubImage2D take an ArrayBufferView
// (nullable) only.
function pixelArgError(m, args, webgl1) {
  const compressed = { compressedTexImage2D: 6, compressedTexSubImage2D: 7, compressedTexImage3D: 7, compressedTexSubImage3D: 9 }[m];
  if (compressed !== undefined && args.length > compressed && (args[compressed] === null || args[compressed] === undefined)) return `${m}: data is null`;
  if ((m === 'texImage2D' && args.length === 6) || (m === 'texSubImage2D' && args.length === 7)) {
    if (args[args.length - 1] === null || args[args.length - 1] === undefined) return `${m}: the source is null`;
  }
  if (webgl1 && (m === 'texImage2D' || m === 'texSubImage2D') && args.length === 9) {
    const v = args[8];
    if (v !== null && v !== undefined && !ArrayBuffer.isView(v)) return `${m}: pixels is not an ArrayBufferView`;
  }
  return null;
}
const isSequence = (v) => ArrayBuffer.isView(v) || (v !== null && typeof v === 'object' && typeof v[Symbol.iterator] === 'function');
const DOM_STRING_ARGS = { shaderSource: 1, bindAttribLocation: 2, getAttribLocation: 1, getUniformLocation: 1,
  getUniformBlockIndex: 1, getFragDataLocation: 1, getExtension: 0 };
const DOM_STRING_SEQUENCE_ARGS = { getUniformIndices: 1, transformFeedbackVaryings: 1 };
const isBufferSource = (v) => ArrayBuffer.isView(v) || /^\[object (Shared)?ArrayBuffer\]$/.test(Object.prototype.toString.call(v));
// Adapter implementation helpers are not WebGL interface operations.
const PRIVATE_ADAPTER_METHODS = new Set(`constructor enumOk quiet failed handle obj name drop live composite clearDrawingBuffer
  getCanvasPixels extEnabled extOfEnum extCall instancedOk blendFactorsOk capOk param bits blendModes bufferTypeConflict
  setBufferType srcBytes boundBuffer boundXfb xfbBindingLocked boundAsNonXfb xfbBufferConflict xfbTargetConflict xfbDrawOk
  xfbDrawCommit texTargets texParamOk noStencilTexture esTexCombinationInvalid texLevelFormat arrayTypeInvalid
  unpackParamsInvalid clientUploadInvalid unpackTransform withTightUnpack webgl1TexInvalid boundTex legacyUpload
  compressedSource compressedFormatOk copyOk copyComponentSizesInvalid copyFeedback copySubComponentsInvalid copyDepthInvalid
  recordDepthStencilPoint syncDepthStencilPoints dropDepthStencilPoints fbAttachmentParam attachmentOk blitMultisampleError
  blitSameImage clearBufferOk drawBufferKind colorRenderable renderbufferFormatValid rbStorage readPixelsInvalid nameTooLong
  nameInvalid builtinUniforms staleLocation loc uniformValues uv um attribPointerError attribArrayOk attribsOk drawFeedback
  xfbBlocksIndexed drawOk withIncomplete indexTypeOk domUpload domUploadAllowed`.split(/\s+/));
const ADAPTER_METHODS = Object.getOwnPropertyNames(WebGL2Adapter.prototype).filter((n) => !PRIVATE_ADAPTER_METHODS.has(n));

// Shared memory: response control + data, then the synchronous-request control + data.
const RESP_BYTES = 64 * 1024 * 1024;
const REQ_OFFSET = 16 + RESP_BYTES;
const REQ_BYTES = 1024 * 1024;
const SAB_BYTES = REQ_OFFSET + 16 + REQ_BYTES;

export class GLBridge {
  static async create() {
    const sab = new SharedArrayBuffer(SAB_BYTES);
    const worker = new Worker(new URL('./gl-worker.mjs', import.meta.url), { workerData: { sab } });
    await new Promise((res, rej) => {
      worker.once('message', res);
      worker.once('error', rej);
    });
    return new GLBridge(worker, sab);
  }
  constructor(worker, sab) {
    this.worker = worker;
    this.ctrl = new Int32Array(sab, 0, 4);
    this.data = new Uint8Array(sab, 16, RESP_BYTES);
    // Synchronous calls go through shared memory (no postMessage round trip): [seq, length, batches
    // posted before it] + the serialized call.
    this.req = new Int32Array(sab, REQ_OFFSET, 4);
    this.reqData = new Uint8Array(sab, REQ_OFFSET + 16, REQ_BYTES);
    this.batches = 0;
    this.pending = [];
    this.scheduled = false;
    this.nextCtx = 1;
    this.seq = 0;
  }
  flush() {
    if (!this.pending.length) return;
    this.worker.postMessage({ calls: this.pending });
    this.pending = [];
    this.batches++;
  }
  call(ctx, m, a, sync) {
    const seq = sync ? (this.seq = (this.seq % 0x7fffffff) + 1) : 0;
    if (sync) {
      let bytes = null;
      try { bytes = v8.serialize({ ctx, m, a, sync, seq }); } catch { /* sent by message */ }
      if (bytes && bytes.length <= this.reqData.length) {
        this.flush();
        this.reqData.set(bytes);
        Atomics.store(this.req, 1, bytes.length);
        Atomics.store(this.req, 2, this.batches);
        Atomics.store(this.req, 0, seq);
        Atomics.notify(this.req, 0);
        return this.response(seq, m);
      }
    }
    this.pending.push({ ctx, m, a, sync, seq });
    if (!sync) {
      // Bound queued work even inside a long synchronous script. Otherwise
      // performance timers measure enqueueing and teardown drains minutes of
      // draws after the page has already finished.
      if (this.pending.length >= 128) this.call(0, '__barrier', [], true);
      else if (!this.scheduled) {
        this.scheduled = true;
        setImmediate(() => { this.scheduled = false; this.flush(); });
      }
      return undefined;
    }
    this.flush();
    return this.response(seq, m);
  }
  response(seq, m) {
    // Wait for the response carrying this call's sequence number (ctrl[2]).
    // (Spin briefly first: most calls answer within microseconds, and sleeping costs a futex round trip.)
    for (let i = 0; i < 20000 && Atomics.load(this.ctrl, 2) !== seq; i++);
    for (let cur; (cur = Atomics.load(this.ctrl, 2)) !== seq;) {
      if (Atomics.wait(this.ctrl, 2, cur, 120000) === 'timed-out') throw new Error(`GL worker timed out on ${m}`);
    }
    const len = Atomics.load(this.ctrl, 1);
    return v8.deserialize(this.data.subarray(0, len));
  }
  terminate() {
    // (Let the GPU work and Dawn's callbacks finish before the worker goes: see __idle in gl-worker.mjs.)
    try { this.call(0, '__idle', [], true); } catch { /* the worker may be gone */ }
    return this.worker.terminate();
  }
}

/** Install WebGL classes and a webgl2 getContext on a (jsdom) window. */
export function installWebGL(window, bridge) {
  const closeWorkers = installWorkers(window, bridge);
  const close = window.close.bind(window);
  window.close = () => {
    closeWorkers();
    for (const context of window.__glContexts ?? []) bridge.call(context.__ctx, '__destroy', [], true);
    window.__glContexts = [];
    close();
  };
  const classes = {};
  for (const n of ['WebGLBuffer', 'WebGLTexture', 'WebGLFramebuffer', 'WebGLRenderbuffer', 'WebGLProgram', 'WebGLShader', 'WebGLVertexArrayObject',
    'WebGLQuery', 'WebGLSampler', 'WebGLSync', 'WebGLTransformFeedback', 'WebGLUniformLocation', 'WebGLActiveInfo', 'WebGLShaderPrecisionFormat']) {
    // WebGL interfaces have no constructor: `new WebGLBuffer()` throws (instances are made with Object.create).
    classes[n] = { [n]: class { constructor() { throw new TypeError('Illegal constructor'); } } }[n];
    window[n] = classes[n];
  }
  class WebGL2RenderingContext { constructor() { throw new TypeError('Illegal constructor'); } }
  class WebGLRenderingContext { constructor() { throw new TypeError('Illegal constructor'); } }
  window.WebGL2RenderingContext = WebGL2RenderingContext;
  window.WebGLRenderingContext = WebGLRenderingContext;
  // The page's Object.prototype (not this realm's) is the only prototype above them (context-type-test).
  for (const c of [WebGL2RenderingContext, WebGLRenderingContext]) if (window.Object?.prototype) Object.setPrototypeOf(c.prototype, window.Object.prototype);
  // Exactly the constants of each API version (as checked by the conformance tests).
  for (const [k, v] of Object.entries(WEBGL2_CONSTANTS)) {
    WebGL2RenderingContext.prototype[k] = v;
    WebGL2RenderingContext[k] = v;
  }
  for (const [k, v] of Object.entries(WEBGL1_CONSTANTS)) {
    WebGLRenderingContext.prototype[k] = v;
    WebGLRenderingContext[k] = v;
  }
  const handles = new Map();
  const encode = (v) => {
    // Functions cannot be cloned; WebIDL converts them like any object (number: NaN -> 0, boolean: true).
    if (typeof v === 'function') return {};
    if (v && typeof v === 'object' && v.__h !== undefined) return { __h: v.__h };
    if (Array.isArray(v)) return v.map(encode);
    // jsdom/window typed arrays may come from another realm: copy into this realm.
    if (v && typeof v === 'object' && ArrayBuffer.isView(v) && v.constructor?.name === 'DataView') {
      return new DataView(new Uint8Array(new Uint8Array(v.buffer, v.byteOffset, v.byteLength)).buffer);
    }
    if (v && typeof v === 'object' && ArrayBuffer.isView(v) && !(v instanceof Uint8Array || v instanceof Float32Array || v instanceof Int32Array || v instanceof Uint32Array || v instanceof Int16Array || v instanceof Uint16Array || v instanceof Int8Array || v instanceof Float64Array || v instanceof Uint8ClampedArray)) {
      const Ctor = globalThis[v.constructor.name];
      return Ctor ? new Ctor(v) : v;
    }
    // Calls are batched and serialized at flush time: snapshot client memory now, or a page that
    // reuses one array for several uploads would send its last contents for all of them.
    if (v && typeof v === 'object' && ArrayBuffer.isView(v)) return v.slice ? v.slice() : new DataView(v.buffer.slice(v.byteOffset, v.byteOffset + v.byteLength));
    if (v && typeof v === 'object' && !ArrayBuffer.isView(v) && Object.values(v).some((x) => typeof x === 'function')) return {};
    if (v && /^\[object (Shared)?ArrayBuffer\]$/.test(Object.prototype.toString.call(v))) return new Uint8Array(new Uint8Array(v)).buffer;
    return v;
  };
  const decode = (v) => {
    if (v && typeof v === 'object') {
      if (v.__h !== undefined && v.__t) {
        if (v.__t === 'WebGLUniformLocation') {
          const o = Object.create(classes.WebGLUniformLocation.prototype);
          o.__h = v.__h;
          return o;
        }
        let o = handles.get(v.__h);
        if (!o) {
          o = Object.create(classes[v.__t].prototype);
          o.__h = v.__h;
          handles.set(v.__h, o);
        }
        return o;
      }
      // Arrays are created in the page realm (tests compare constructors).
      if (Array.isArray(v)) return window.Array.from(v, decode);
      if (v.name !== undefined && v.size !== undefined && v.type !== undefined && Object.keys(v).length === 3) {
        const o = Object.create(classes.WebGLActiveInfo.prototype);
        Object.assign(o, v);
        return o;
      }
      if (v.rangeMin !== undefined) {
        const o = Object.create(classes.WebGLShaderPrecisionFormat.prototype);
        Object.assign(o, v);
        return o;
      }
      if (ArrayBuffer.isView(v)) {
        const Ctor = window[v.constructor.name] ?? globalThis[v.constructor.name];
        return new Ctor(v);
      }
    }
    return v;
  };
  const domString = (v) => {
    if (typeof v === 'symbol') throw new window.TypeError('Cannot convert a Symbol to a DOMString');
    return window.String(v);
  };
  for (const m of ADAPTER_METHODS) {
    const sync = SYNC_PREFIX.test(m);
    const nonNull = NON_NULL[m];
    WebGL2RenderingContext.prototype[m] = function (...args) {
      if (nonNull) for (const i of nonNull) if (args[i] === null || args[i] === undefined) throw new window.TypeError(`${m}: argument ${i + 1} is null`);
      if (MIN_ARGS[m] && args.length < MIN_ARGS[m]) throw new window.TypeError(`${m}: ${MIN_ARGS[m]} arguments required, but only ${args.length} present`);
      const pe = pixelArgError(m, args, this instanceof window.WebGLRenderingContext);
      if (pe) throw new window.TypeError(pe);
      const typed = TYPED_ARGS[m];
      if (typed) for (const [i, t] of Object.entries(typed)) {
        const v = args[i];
        if (v !== null && v !== undefined && !(v instanceof classes[t])) throw new window.TypeError(`${m}: argument ${+i + 1} is not a ${t}`);
      }
      const sq = SEQUENCE_ARGS[m];
      if (sq !== undefined && !isSequence(args[sq])) throw new window.TypeError(`${m}: argument ${sq + 1} is not a sequence or typed array`);
      const bs = BUFFER_SOURCE_ARGS[m];
      if (bs !== undefined && !isBufferSource(args[bs])) throw new window.TypeError(`${m}: argument ${bs + 1} is not a BufferSource`);
      // WebIDL converts strings in the caller's realm, before structured cloning
      // loses custom toString/valueOf methods or a typed array's string value.
      const si = DOM_STRING_ARGS[m];
      if (si !== undefined) args[si] = domString(args[si]);
      const ssi = DOM_STRING_SEQUENCE_ARGS[m];
      if (ssi !== undefined) {
        if (!isSequence(args[ssi])) throw new window.TypeError(`${m}: argument ${ssi + 1} is not a sequence`);
        args[ssi] = Array.from(args[ssi], domString);
      }
      let outputView, outputOffset = 0;
      const pixelSourceIndex = ({ texImage2D: 8, texSubImage2D: 8, texImage3D: 9, texSubImage3D: 10 })[m];
      const destinationIndex = m === 'getBufferSubData' ? 2 : m === 'readPixels' ? 6 : undefined;
      const rangeIndex = destinationIndex ?? pixelSourceIndex;
      if (rangeIndex !== undefined && ArrayBuffer.isView(args[rangeIndex])) {
        const view = args[rangeIndex], el = view.BYTES_PER_ELEMENT ?? 1;
        const n = view.BYTES_PER_ELEMENT ? view.length : view.byteLength;
        const oi = rangeIndex + 1, offset = sourceOffset(args[oi]);
        const length = m === 'getBufferSubData' ? args[oi + 1] >>> 0 : 0;
        if (offset <= n && (!length || offset + length <= n)) {
          const count = length || n - offset;
          if (destinationIndex !== undefined) { outputView = view; outputOffset = offset * el; }
          args[rangeIndex] = view.BYTES_PER_ELEMENT
            ? view.subarray(offset, offset + count)
            : new DataView(view.buffer, view.byteOffset + offset, count);
          args[oi] = 0;
          if (m === 'getBufferSubData') args[oi + 1] = 0;
        } else {
          args[rangeIndex] = view.BYTES_PER_ELEMENT ? view.subarray(0, 0) : new DataView(new ArrayBuffer(0));
          args[oi] = offset;
        }
      }
      if ((m === 'bufferData' || m === 'bufferSubData') && !(this instanceof window.WebGLRenderingContext)) {
        const i = m === 'bufferData' ? 1 : 2;
        const source = args[i];
        if (ArrayBuffer.isView(source)) {
          const el = source.BYTES_PER_ELEMENT ?? 1;
          const n = source.BYTES_PER_ELEMENT ? source.length : source.byteLength;
          const offset = sourceOffset(args[3]), length = args[4] >>> 0;
          if (offset <= n && (!length || offset + length <= n)) {
            // Marshal only the requested range: a four-byte upload can come
            // from the end of a 16 GiB WebAssembly memory.
            args[i] = new Uint8Array(source.buffer, source.byteOffset + offset * el, (length || n - offset) * el);
            args[3] = args[4] = 0;
          } else {
            // Preserve range validation in the worker without cloning a
            // source that the call cannot legally access.
            args[i] = new Uint8Array(0);
            args[3] = offset;
            args[4] = length;
          }
        }
      }
      const r = bridge.call(this.__ctx, m, args.map(encode), sync);
      if (r && typeof r === 'object' && r.__err) throw new Error(r.__err);
      if (r && typeof r === 'object' && r.__out) {
        const dst = outputView ?? args.find((a) => a && typeof a === 'object' && ArrayBuffer.isView(a));
        if (dst) new Uint8Array(dst.buffer, dst.byteOffset + outputOffset, dst.byteLength - outputOffset).set(r.__out.subarray(0, dst.byteLength - outputOffset - r.offset), r.offset);
        return undefined;
      }
      return decode(r);
    };
  }
  installCompositing(window, WebGL2RenderingContext.prototype, bridge);
  const media = installMedia(window);
  installDomUploads(window, WebGL2RenderingContext.prototype, bridge);
  // WebGL 2.0 §5.15.12: a query's result must not become available before control returns to the
  // event loop. Queries ended in the current task report QUERY_RESULT_AVAILABLE = false until a
  // macrotask passes; afterwards the real (GL46) availability/result is returned.
  const P = WebGL2RenderingContext.prototype;
  // Extension objects: one per context and name (names match case-insensitively; pages attach
  // properties and expect them back), with the constants and methods described by the adapter.
  const getExtension = P.getExtension;
  const getSupportedExtensions = P.getSupportedExtensions;
  P.getSupportedExtensions = function () {
    const names = getSupportedExtensions.call(this);
    return names && [...names, 'WEBGL_lose_context'];
  };
  P.getExtension = function (name) {
    name = domString(name);
    if (this.__lost) return null;
    const cache = this.__exts ??= new Map();
    const key = name.toLowerCase();
    if (cache.has(key)) return cache.get(key);
    if (key === 'webgl_lose_context') {
      const ctx = this;
      const ext = {
        loseContext() {
          if (ctx.__lost) { bridge.call(ctx.__ctx, '__extensionError', [0x0502], true); return; }
          ctx.__lost = true;
          ctx.__dirty = false;
          ctx.__lossDelivered = false;
          bridge.call(ctx.__ctx, '__lose', [], true);
          window.setTimeout(() => {
            const event = new window.Event('webglcontextlost', { cancelable: true });
            Object.defineProperty(event, 'statusMessage', { value: '' });
            ctx.canvas.dispatchEvent(event);
            ctx.__canRestore = event.defaultPrevented;
            ctx.__lossDelivered = true;
          }, 0);
        },
        restoreContext() {
          if (!ctx.__lost || (ctx.__lossDelivered && !ctx.__canRestore)) { bridge.call(ctx.__ctx, '__extensionError', [0x0502], true); return; }
          if (!ctx.__lossDelivered) { window.setTimeout(() => ext.restoreContext(), 0); return; }
          if (ctx.__restoring) return;
          ctx.__restoring = true;
          window.setTimeout(() => {
            bridge.call(ctx.__ctx, '__destroy', [], true);
            bridge.call(ctx.__ctx, '__create', [Math.max(1, ctx.canvas.width), Math.max(1, ctx.canvas.height), ctx.__creationAttrs], true);
            ctx.__lost = false;
            ctx.__restoring = false;
            ctx.__drawDefault = true;
            ctx.__dirty = false;
            ctx.__presented = null;
            ctx.__exts = new Map([['webgl_lose_context', ext]]);
            ctx.__extensionEpoch = (ctx.__extensionEpoch ?? 0) + 1;
            ctx.__activeQueries = new Map();
            ctx.__unpack = undefined;
            ctx.canvas.dispatchEvent(new window.Event('webglcontextrestored'));
          }, 0);
        },
      };
      cache.set(key, ext);
      return ext;
    }
    const d = getExtension.call(this, name);
    if (!d) return null;
    const ctx = this;
    const epoch = ctx.__extensionEpoch ?? 0;
    const ext = new ({ [d.__ext]: class {} })[d.__ext]();
    Object.assign(ext, d.consts);
    for (const m of d.methods) {
      ext[m] = (...args) => {
        if (epoch !== (ctx.__extensionEpoch ?? 0)) {
          if (m === 'createVertexArrayOES') return decode(bridge.call(ctx.__ctx, '__invalidatedObject', ['vao'], true));
          return /^is/.test(m) ? false : undefined;
        }
        // Extension draws (ANGLE_instanced_arrays, WEBGL_multi_draw, ...) draw to the canvas too (compositing).
        if (/^(draw|multiDraw)/.test(m) && ctx.__drawDefault) ctx.__dirty = true;
        const r = bridge.call(ctx.__ctx, 'extCall', [d.__ext, m, args.map(encode)], /^(is|get|create)/.test(m));
        if (r && typeof r === 'object' && r.__err) throw new Error(r.__err);
        return decode(r);
      };
    }
    cache.set(key, ext);
    return ext;
  };
  const { beginQuery, endQuery, getQueryParameter, deleteQuery } = P;
  P.beginQuery = function (t, q) {
    (this.__activeQueries ??= new Map()).set(t, q);
    if (q) q.__fresh = false;
    return beginQuery.call(this, t, q);
  };
  P.endQuery = function (t) {
    const q = this.__activeQueries?.get(t);
    if (q) {
      this.__activeQueries.delete(t);
      q.__fresh = true;
      const gen = (q.__gen = (q.__gen ?? 0) + 1);
      setTimeout(() => { if (q.__gen === gen) q.__fresh = false; }, 0);
    }
    return endQuery.call(this, t);
  };
  P.deleteQuery = function (q) {
    if (q && this.__activeQueries) for (const [t, a] of this.__activeQueries) if (a === q) this.__activeQueries.delete(t);
    return deleteQuery.call(this, q);
  };
  P.getQueryParameter = function (q, p) {
    if (q && q.__fresh && p === C.QUERY_RESULT_AVAILABLE) return false;
    return getQueryParameter.call(this, q, p);
  };
  // Likewise (WebGL 2.0 section 5.15.13) a fence must not become signaled before control returns to the event loop.
  const { fenceSync, getSyncParameter, clientWaitSync } = P;
  P.fenceSync = function (...a) {
    const s = fenceSync.apply(this, a);
    if (s) {
      s.__fresh = true;
      setTimeout(() => { s.__fresh = false; }, 0);
    }
    return s;
  };
  P.getSyncParameter = function (s, p) {
    const r = getSyncParameter.call(this, s, p);
    return s && s.__fresh && p === C.SYNC_STATUS && r === C.SIGNALED ? C.UNSIGNALED : r;
  };
  P.clientWaitSync = function (s, flags, timeout) {
    const r = clientWaitSync.call(this, s, flags, timeout);
    return s && s.__fresh && (r === C.ALREADY_SIGNALED || r === C.CONDITION_SATISFIED) ? C.TIMEOUT_EXPIRED : r;
  };

  // Resizing a canvas resizes (and clears) its drawing buffer.
  for (const dim of ['width', 'height']) {
    const d = Object.getOwnPropertyDescriptor(window.HTMLCanvasElement.prototype, dim);
    Object.defineProperty(window.HTMLCanvasElement.prototype, dim, {
      configurable: true, enumerable: true,
      get() { return d.get.call(this); },
      set(v) {
        const before = d.get.call(this);
        d.set.call(this, v);
        if (this.__2d) {
          this.__2d._buf = undefined;
          this.__originClean = true;
        }
        // (Assigning the current size again keeps the drawing buffer: render-after-resize-test "no-op resize".)
        if (this.__gl && d.get.call(this) !== before) bridge.call(this.__gl.__ctx, '__resize', [this.width || 1, this.height || 1], false);
      },
    });
  }
  // WebGL 1 contexts are served by the same bridge (WebGL 2 is nearly a superset).
  // Only the WebGL 1 methods: pages detect WebGL 2 by duck typing (wtu.isWebGL2: `!!gl.drawArraysInstanced`).
  for (const k of Object.getOwnPropertyNames(WebGL2RenderingContext.prototype)) {
    if (!(k in WebGLRenderingContext.prototype) && !WEBGL2_ONLY_METHODS.has(k) && !/^[A-Z][A-Za-z0-9_]*$/.test(k)) Object.defineProperty(WebGLRenderingContext.prototype, k, Object.getOwnPropertyDescriptor(WebGL2RenderingContext.prototype, k));
  }
  window.HTMLCanvasElement.prototype.getContext = function (type, attrs) {
    if (this.__offscreenPlaceholder) return null;
    if (type === 'webgl' || type === 'experimental-webgl') type = this.__glType === 'webgl2' ? 'none' : (this.__glType = 'webgl1', 'webgl2-as-1');
    else if (type === 'webgl2' && this.__glType === 'webgl1') return null;
    if (type === 'webgl2' || type === 'webgl2-as-1') {
      if (type === 'webgl2') this.__glType = 'webgl2';
      if (!this.__gl) {
        const ctx = Object.create(type === 'webgl2' ? WebGL2RenderingContext.prototype : WebGLRenderingContext.prototype);
        // Bridge bookkeeping stays non-enumerable (pages enumerate the context's properties).
        for (const k of ['__ctx', '__drawDefault', '__dirty', '__unpack', '__activeQueries', '__exts', '__presented', '__maxDims', '__creationAttrs', '__lost', '__lossDelivered', '__canRestore', '__restoring', '__extensionEpoch']) Object.defineProperty(ctx, k, { value: undefined, writable: true, enumerable: false });
        ctx.__ctx = bridge.nextCtx++;
        ctx.canvas = this;
        // A zero-sized canvas has a 1x1 drawing buffer (WebGL 2.15 "zero-sized-canvas").
        const w = Math.max(1, this.width | 0);
        const h = Math.max(1, this.height | 0);
        // (Larger than MAX_VIEWPORT_DIMS: scaled down keeping the aspect ratio, as the worker's __resize does.)
        const size = () => {
          let bw = Math.max(1, this.width | 0), bh = Math.max(1, this.height | 0);
          const max = ctx.__maxDims ??= ctx.getParameter(0x0D3A);
          if (max && (bw > max[0] || bh > max[1])) {
            const f = Math.min(max[0] / bw, max[1] / bh);
            bw = Math.max(1, Math.floor(bw * f));
            bh = Math.max(1, Math.floor(bh * f));
          }
          return [bw, bh];
        };
        Object.defineProperty(ctx, 'drawingBufferWidth', { get: () => ctx.__lost ? 0 : size()[0] });
        Object.defineProperty(ctx, 'drawingBufferHeight', { get: () => ctx.__lost ? 0 : size()[1] });
        const a = attrs && typeof attrs === 'object' ? attrs : {};
        ctx.__creationAttrs = {
          alpha: a.alpha !== false, depth: a.depth !== false, stencil: !!a.stencil, antialias: a.antialias !== false,
          premultipliedAlpha: a.premultipliedAlpha !== false, preserveDrawingBuffer: !!a.preserveDrawingBuffer,
          webgl1: type !== 'webgl2',
        };
        bridge.call(ctx.__ctx, '__create', [w, h, ctx.__creationAttrs], true);
        ctx.__drawDefault = true;
        // A canvas larger than MAX_VIEWPORT_DIMS: the drawing buffer (and the initial viewport / scissor box) is the
        // scaled-down size.
        const [bw, bh] = size();
        if (bw !== w || bh !== h) {
          bridge.call(ctx.__ctx, '__resize', [w, h], false);
          ctx.viewport(0, 0, bw, bh);
          ctx.scissor(0, 0, bw, bh);
        }
        (window.__glContexts ??= []).push(ctx);
        this.__gl = ctx;
      }
      return this.__gl;
    }
    if (type === 'none') return null;
    if (type === '2d') return media.context2d(this);
    // Unsupported context identifiers return null, as required by HTML.
    return null;
  };
}

// ---------------------------------------------------------------------------
// Texture uploads from DOM sources (images, canvases, ImageData, ImageBitmap).

const UNPACK = { ROW_LENGTH: 0x0cf2, SKIP_ROWS: 0x0cf3, SKIP_PIXELS: 0x0cf4, IMAGE_HEIGHT: 0x806e, SKIP_IMAGES: 0x806d, FLIP_Y: 0x9240, PREMULTIPLY: 0x9241 };

function installDomUploads(window, proto, bridge) {
  const state = (ctx) => (ctx.__unpack ??= { [UNPACK.ROW_LENGTH]: 0, [UNPACK.SKIP_ROWS]: 0, [UNPACK.SKIP_PIXELS]: 0, [UNPACK.IMAGE_HEIGHT]: 0, [UNPACK.SKIP_IMAGES]: 0, [UNPACK.FLIP_Y]: false, [UNPACK.PREMULTIPLY]: false });
  const origStore = proto.pixelStorei;
  proto.pixelStorei = function (pname, param) {
    const st = state(this);
    if (pname in st) st[pname] = typeof st[pname] === 'boolean' ? !!param : Math.trunc(+param) || 0;
    return origStore.call(this, pname, param);
  };
  // Reading a WebGL canvas (its default framebuffer) as a source.
  window.__readGLCanvas = (canvas, live = false) => {
    const gl = canvas.__gl;
    if (gl.__lost) return { width: canvas.width, height: canvas.height, data: new Uint8Array(canvas.width * canvas.height * 4) };
    canvas.__glSource = true;
    // After compositing (preserveDrawingBuffer: false) the drawing buffer is cleared, but the canvas still
    // shows (and sources) the presented frame until it is drawn to again.
    if (!live && !gl.__dirty && gl.__presented) return gl.__presented;
    const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
    // Read without the application's pack state or bindings (and without touching its GL errors).
    const buf = bridge.call(gl.__ctx, 'getCanvasPixels', [w, h], true);
    const data = flipRows(buf, w, h);
    // A premultipliedAlpha canvas holds premultiplied colors: as an image source it gives straight ones (the 2D
    // context's storage, texture uploads without UNPACK_PREMULTIPLY_ALPHA_WEBGL).
    if (gl.getContextAttributes?.()?.premultipliedAlpha !== false) unpremultiply(data);
    return { width: w, height: h, data };
  };
  // Pixel types with more than 8 bits per channel: 16-bit sources are uploaded as floats into them.
  const HIGH_PRECISION_TYPES = new Set([0x1406 /* FLOAT */, 0x140b /* HALF_FLOAT */, 0x8368 /* UNSIGNED_INT_2_10_10_10_REV */,
    0x8c3b /* UNSIGNED_INT_10F_11F_11F_REV */, 0x8c3e /* UNSIGNED_INT_5_9_9_9_REV */]);
  const pixels = (ctx, src, w, h, d, long, type) => {
    const p = toRGBA(src, window, window.__readGLCanvas);
    if (!p) return null;
    const st = state(ctx);
    let data = p.data16 && HIGH_PRECISION_TYPES.has(type) ? Float32Array.from(p.data16, (v) => v / 65535) : p.data;
    if (!p.bitmap) {
      if (st[UNPACK.FLIP_Y]) data = flipRows(data, p.width, p.height);
      if (st[UNPACK.PREMULTIPLY]) { data = new data.constructor(data); premultiply(data); }
    }
    if (!long) return { data: new data.constructor(data), w: p.width, h: p.height, d: 1 };
    // WebGL 2: the sub-rectangle is selected with the UNPACK_* parameters, row length defaulting to the source width.
    const rowLen = st[UNPACK.ROW_LENGTH] || p.width;
    const imgH = d > 1 ? st[UNPACK.IMAGE_HEIGHT] || h : h;
    const skipI = d > 1 ? st[UNPACK.SKIP_IMAGES] : 0;
    const out = new data.constructor(w * h * d * 4);
    for (let z = 0; z < d; z++) {
      for (let y = 0; y < h; y++) {
        const sy = st[UNPACK.SKIP_ROWS] + y + (skipI + z) * imgH;
        for (let x = 0; x < w; x++) {
          const sx = st[UNPACK.SKIP_PIXELS] + x;
          if (sx >= rowLen || sx >= p.width || sy >= p.height) continue;
          const si = (sy * p.width + sx) * 4;
          out.set(data.subarray(si, si + 4), ((z * h + y) * w + x) * 4);
        }
      }
    }
    return { data: out, w, h, d };
  };
  const upload = (ctx, kind, params, px) => {
    const r = bridge.call(ctx.__ctx, 'domUpload', [kind, params, px.data, px.w, px.h, px.d], false);
    if (r && typeof r === 'object' && r.__err) throw new Error(r.__err);
  };
  const wrap = (name, parse) => {
    const orig = proto[name];
    proto[name] = function (...args) {
      // WebIDL integer conversion (GLint / GLsizei / GLenum truncate fractional values).
      const a = args.map((v) => (typeof v === 'number' && Number.isFinite(v) ? Math.trunc(v) : v));
      const q = parse(a);
      if (this.__lost && q) {
        const error = pixelArgError(name, args, this instanceof window.WebGLRenderingContext);
        if (error) throw new window.TypeError(error);
        return;
      }
      // Reject DOM uploads with an unpack buffer before reading or decoding the source.
      // Numeric offsets and typed-array overloads retain their ordinary validation.
      const src = q?.src;
      const domSource = src && typeof src === 'object' && !ArrayBuffer.isView(src) && (
        ['HTMLImageElement', 'HTMLCanvasElement', 'HTMLVideoElement', 'OffscreenCanvas', 'ImageData', 'ImageBitmap']
          .some((name) => window[name] && src instanceof window[name]) || src.__bitmap || src.__offscreenPlaceholder);
      if (domSource) {
        const error = pixelArgError(name, args, this instanceof window.WebGLRenderingContext);
        if (error) throw new window.TypeError(error);
        if (!bridge.call(this.__ctx, 'domUploadAllowed', [], true)) return;
      }
      const px = q && pixels(this, q.src, q.w, q.h, q.d, q.long, q.params[q.params.length - 1]);
      if (!px) return orig.apply(this, a);
      return upload(this, name, q.params, px);
    };
  };
  wrap('texImage2D', (a) => (a.length === 6 ? { src: a[5], params: [a[0], a[1], a[2], a[3], a[4]] }
    : a.length === 9 ? { src: a[8], params: [a[0], a[1], a[2], a[6], a[7]], w: a[3], h: a[4], d: 1, long: true } : null));
  wrap('texSubImage2D', (a) => (a.length === 7 ? { src: a[6], params: [a[0], a[1], a[2], a[3], a[4], a[5]] }
    : a.length === 9 ? { src: a[8], params: [a[0], a[1], a[2], a[3], a[6], a[7]], w: a[4], h: a[5], d: 1, long: true } : null));
  wrap('texImage3D', (a) => (a.length === 10 ? { src: a[9], params: [a[0], a[1], a[2], a[7], a[8]], w: a[3], h: a[4], d: a[5], long: true } : null));
  wrap('texSubImage3D', (a) => (a.length === 11 ? { src: a[10], params: [a[0], a[1], a[2], a[3], a[4], a[8], a[9]], w: a[5], h: a[6], d: a[7], long: true } : null));
}

// ---------------------------------------------------------------------------
// Compositing: after a frame in which the default framebuffer was drawn to, the canvas is presented
// and (preserveDrawingBuffer: false) the drawing buffer is cleared. A frame ends at each
// requestAnimationFrame tick (the runner calls window.__ctsComposite()).

function installCompositing(window, proto, bridge) {
  const DRAWS = ['drawArrays', 'drawElements', 'drawArraysInstanced', 'drawElementsInstanced', 'drawRangeElements', 'clear',
    'clearBufferfv', 'clearBufferiv', 'clearBufferuiv', 'clearBufferfi', 'blitFramebuffer'];
  for (const m of DRAWS) {
    const orig = proto[m];
    proto[m] = function (...a) {
      if (this.__drawDefault) this.__dirty = true;
      return orig.apply(this, a);
    };
  }
  const bind = proto.bindFramebuffer;
  proto.bindFramebuffer = function (target, fb) {
    if (target === 0x8d40 || target === 0x8ca9) this.__drawDefault = !fb;
    return bind.call(this, target, fb);
  };
  window.__ctsComposite = () => {
    for (const ctx of window.__glContexts ?? []) {
      if (ctx.__lost) continue;
      if (!ctx.__dirty) continue;
      // Only canvases in the document are composited (an off-screen canvas keeps its drawing buffer).
      if (ctx.canvas && ctx.canvas.isConnected === false) continue;
      ctx.__dirty = false;
      const placeholder = ctx.canvas?.__placeholder;
      if (placeholder) {
        // Publish the real drawing store before the browser clears an
        // unpreserved buffer at the end of the rendering opportunity.
        ctx.canvas.__glSource = true;
        placeholder.__offscreenPresented = window.__readGLCanvas(ctx.canvas.__canvas, true);
        placeholder.width = ctx.canvas.width;
        placeholder.height = ctx.canvas.height;
      }
      // Keep the presented frame of canvases used as image sources (see __readGLCanvas).
      ctx.__presented = ctx.canvas?.__glSource && !ctx.getContextAttributes().preserveDrawingBuffer ? window.__readGLCanvas(ctx.canvas, true) : null;
      bridge.call(ctx.__ctx, 'composite', [], false);
    }
    // Detached canvases also render during animation frames, although their
    // drawing buffers are not composited or cleared.
    bridge.call(0, '__frame', [], true);
  };
}
