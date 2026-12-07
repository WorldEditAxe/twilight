// A WebGL 2 context (the WebGL2RenderingContext interface) on top of a Twilight OpenGL ES 3.0 context.
//
// Emscripten's GL library (`-sMAX_WEBGL_VERSION=2`, the glXxx functions of <GLES3/gl3.h>) talks to a WebGL2 context
// object: it marshals the C arguments out of the wasm heap and calls `GLctx.bindBuffer(...)`, `GLctx.bufferData(...)`
// and so on. `Module.preinitializedWebGLContext` (with `-sGL_PREINITIALIZED_CONTEXT`) lets the page hand it any object
// of that shape instead of a context made by `canvas.getContext('webgl2')`. This module builds that object over the
// JS facade of Twilight (crates/platform-web/js/facade.mjs): every WebGL call becomes the glXxx call of an ES 3.0
// context that renders through the page's WebGPU. The C program, Emscripten's runtime and its GL library stay as they are.
//
//   const loaded = await loadTwilight({ wasm });
//   const webgl = await createTwilightWebGL2(canvas, loaded);   // canvas: the element the Emscripten app draws to
//   Module.preinitializedWebGLContext = webgl;                  // before the module starts
//   ... each frame:  await presentToCanvas(webgl);              // the default framebuffer -> the canvas (see below)
//
// What differs from a browser's WebGL 2 context:
//  * Presentation. Twilight's default framebuffer is not a canvas surface: `presentToCanvas(webgl)` reads it back
//    (glReadPixels, completes asynchronously) and draws it into the canvas with a 2D context. A canvas that is given to
//    this context therefore has a 2D context, never a WebGL one.
//  * Readbacks (readPixels, getBufferSubData) complete asynchronously when the data is not on the CPU yet: the call
//    returns, the data lands in the destination array later (`await webgl.idle()` waits for all of them). C code that
//    reads pixels and uses them in the same frame needs JSPI/Asyncify around the call; see README.md.
//  * Not implemented: image sources (HTMLImageElement, ImageBitmap, video, canvas) for texImage2D (decode to pixels
//    and pass them as typed arrays), UNPACK_FLIP_Y / PREMULTIPLY_ALPHA / COLORSPACE_CONVERSION (accepted, no effect),
//    context loss (the context never is lost), getExtension() for extensions Twilight does not have.
//  * The WebGL validation rules that differ from OpenGL ES 3.0 (a few error conditions, ESSL restrictions) are the ones of
//    the ES context: the WebGL conformance run of Twilight (tools/cts) goes through a fuller adapter.
import { WEBGL2_CONSTANTS } from '../../tools/cts/webgl-constants.mjs';
import { createGL } from '../../crates/platform-web/js/facade.mjs';

const WEBGL_VERSION = 'WebGL 2.0 (OpenGL ES 3.0 Twilight)';
const WEBGL_GLSL_VERSION = 'WebGL GLSL ES 3.00 (OpenGL ES GLSL ES 3.00 Twilight)';

// Enums of the queries below.
const E = {
  VENDOR: 0x1f00, RENDERER: 0x1f01, VERSION: 0x1f02, SHADING_LANGUAGE_VERSION: 0x8b8c,
  FRAMEBUFFER: 0x8d40, READ_FRAMEBUFFER: 0x8ca8, DRAW_FRAMEBUFFER: 0x8ca9, PIXEL_PACK_BUFFER_BINDING: 0x88ed,
  READ_FRAMEBUFFER_BINDING: 0x8caa, PIXEL_PACK_BUFFER: 0x88eb, COLOR_ATTACHMENT0: 0x8ce0,
  COMPILE_STATUS: 0x8b81, DELETE_STATUS: 0x8b80, LINK_STATUS: 0x8b82, VALIDATE_STATUS: 0x8b83,
  EXTENSIONS: 0x1f03, NUM_EXTENSIONS: 0x821d, CURRENT_VERTEX_ATTRIB: 0x8626,
  FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE: 0x8cd0, FRAMEBUFFER_ATTACHMENT_OBJECT_NAME: 0x8cd1, TEXTURE: 0x1702, RENDERBUFFER: 0x8d41,
  QUERY_RESULT_AVAILABLE: 0x8867, SYNC_STATUS: 0x9114, UNPACK_ROW_LENGTH: 0xcf2,
};

/** Result types of getParameter(pname) that are not a plain number. */
const BOOLEAN_PARAMS = new Set([0xbe2, 0xb44, 0xb71, 0xb72, 0xbd0, 0x8037, 0x809e, 0x80a0, 0x80ab, 0xc11, 0xb90, 0x8c89, 0x8e24, 0x8e23]);
const BOOLEAN_ARRAY_PARAMS = new Set([0xc23]);
const INT_ARRAY_PARAMS = new Set([0xba2, 0xc10, 0xd3a]);
const FLOAT_ARRAY_PARAMS = new Set([0x846e, 0x846d, 0xb70, 0x8005, 0xc22]);
const FLOAT_PARAMS = new Set([0xb21, 0x8038, 0x2a00, 0x80aa, 0xb73, 0x84fd, 0x84ff]);
const STRING_PARAMS = new Set([E.VENDOR, E.RENDERER, E.VERSION, E.SHADING_LANGUAGE_VERSION]);
/** getParameter(pname) of an object binding -> the kind of the object (the registry of wrappers). */
const BINDING_KIND = {
  0x8894: 'buffer', 0x8895: 'buffer', 0x8f36: 'buffer', 0x8f37: 'buffer', 0x88ed: 'buffer', 0x88ef: 'buffer', 0x8a28: 'buffer', 0x8c8f: 'buffer',
  0x8ca6: 'framebuffer', 0x8caa: 'framebuffer', 0x8ca7: 'renderbuffer',
  0x8069: 'texture', 0x8514: 'texture', 0x806a: 'texture', 0x8c1d: 'texture', 0x8b8d: 'program', 0x85b5: 'vertexArray',
  0x8e25: 'transformFeedback', 0x8919: 'sampler',
};
const CLASS_NAME = {
  buffer: 'WebGLBuffer', texture: 'WebGLTexture', framebuffer: 'WebGLFramebuffer', renderbuffer: 'WebGLRenderbuffer', program: 'WebGLProgram',
  shader: 'WebGLShader', vertexArray: 'WebGLVertexArrayObject', query: 'WebGLQuery', sampler: 'WebGLSampler', sync: 'WebGLSync',
  transformFeedback: 'WebGLTransformFeedback', location: 'WebGLUniformLocation',
};
const CLASSES = Object.fromEntries(Object.entries(CLASS_NAME).map(([kind, name]) => [kind, { [name]: class { constructor(id) { this._id = id; } } }[name]]));

/** WebGL extension name -> the ES extension string that provides it. */
const EXTENSIONS = {
  EXT_color_buffer_float: 'GL_EXT_color_buffer_float',
  EXT_color_buffer_half_float: 'GL_EXT_color_buffer_half_float',
  OES_texture_float_linear: 'GL_OES_texture_float_linear',
  EXT_texture_filter_anisotropic: 'GL_EXT_texture_filter_anisotropic',
  EXT_texture_compression_bptc: 'GL_EXT_texture_compression_bptc',
  EXT_texture_compression_rgtc: 'GL_EXT_texture_compression_rgtc',
  WEBGL_compressed_texture_s3tc: 'GL_EXT_texture_compression_s3tc',
  WEBGL_compressed_texture_s3tc_srgb: 'GL_EXT_texture_compression_s3tc_srgb',
  WEBGL_compressed_texture_etc: 'GL_ANDROID_extension_pack_es31a',
  WEBGL_compressed_texture_astc: 'GL_KHR_texture_compression_astc_ldr',
};

/** Typed-array element sizes of the sources `readPixels` / `texImage2D` accept. */
const isView = (v) => ArrayBuffer.isView(v);

/** The `srcOffset` / `srcLength` overloads of WebGL 2 (in elements of `data`). */
function slice(data, offset = 0, length = 0) {
  if (!isView(data)) return data;
  if (!offset && !length) return data;
  return data.subarray(offset, length ? offset + length : undefined);
}

export class TwilightWebGL2 {
  #gl;
  #objects = Object.fromEntries(Object.keys(CLASS_NAME).map((k) => [k, new Map()]));
  #pending = new Set();
  #extensions = null;
  #size;
  #contextAttributes;

  /** @param gl a facade context (createGL) with the 'es' profile */
  constructor(gl, canvas, attributes = {}) {
    this.#gl = gl;
    this.canvas = canvas;
    this.#size = [canvas.width, canvas.height];
    this.#contextAttributes = {
      alpha: attributes.alpha !== false, depth: attributes.depth !== false, stencil: !!attributes.stencil, antialias: !!attributes.antialias,
      premultipliedAlpha: attributes.premultipliedAlpha !== false, preserveDrawingBuffer: true, powerPreference: 'default',
      failIfMajorPerformanceCaveat: false, desynchronized: false,
    };
    Object.assign(this, WEBGL2_CONSTANTS);
    // WebGL 2 always takes the point size from gl_PointSize.
    gl.glEnable(0x8642);
  }

  /** The facade context underneath (for the page: presentation, glFinish, debugging). */
  get gl() { return this.#gl; }

  get drawingBufferWidth() { return this.#size[0]; }
  get drawingBufferHeight() { return this.#size[1]; }
  get drawingBufferColorSpace() { return 'srgb'; }
  getContextAttributes() { return { ...this.#contextAttributes }; }
  isContextLost() { return false; }

  /** Resizes the default framebuffer to the canvas, when the program changed the canvas size. */
  syncSize() {
    const w = this.canvas.width, h = this.canvas.height;
    if (w === this.#size[0] && h === this.#size[1]) return;
    this.#gl.resize(w, h);
    this.#size = [w, h];
  }

  /** Resolves when the readbacks started by readPixels / getBufferSubData so far have completed. */
  async idle() {
    while (this.#pending.size) await Promise.all([...this.#pending]);
  }

  // -- objects ----------------------------------------------------------------------------------------------------

  /** The wrapper of GL object `id` (the same object each time, so `getParameter` returns what the program bound). */
  #wrap(kind, id) {
    if (!id || id < 0) return null;
    const map = this.#objects[kind];
    let o = map.get(id);
    if (!o) {
      o = new CLASSES[kind](id);
      map.set(id, o);
    }
    return o;
  }

  #id(o) { return o ? o._id : 0; }

  #forget(kind, o) {
    if (!o) return;
    this.#objects[kind].delete(o._id);
  }

  #track(promise) {
    if (!promise || typeof promise.then !== 'function') return;
    const p = promise.then(() => {}, (e) => { console.error('Twilight WebGL2: readback failed:', e); });
    this.#pending.add(p);
    p.then(() => this.#pending.delete(p));
  }

  // -- state queries ------------------------------------------------------------------------------------------------

  getError() { return this.#gl.glGetError(); }

  getParameter(pname) {
    const gl = this.#gl;
    if (STRING_PARAMS.has(pname)) {
      if (pname === E.VERSION) return WEBGL_VERSION;
      if (pname === E.SHADING_LANGUAGE_VERSION) return WEBGL_GLSL_VERSION;
      return gl.glGetString(pname);
    }
    if (pname in BINDING_KIND) {
      const id = gl.glGetIntegerv(pname);
      return this.#wrap(BINDING_KIND[pname], Array.isArray(id) ? id[0] : id);
    }
    if (BOOLEAN_PARAMS.has(pname)) return !!gl.glGetBooleanv(pname);
    if (BOOLEAN_ARRAY_PARAMS.has(pname)) return [].concat(gl.glGetBooleanv(pname)).map(Boolean);
    if (INT_ARRAY_PARAMS.has(pname)) return Int32Array.from([].concat(gl.glGetIntegerv(pname)));
    if (FLOAT_ARRAY_PARAMS.has(pname)) return Float32Array.from([].concat(gl.glGetFloatv(pname)));
    if (FLOAT_PARAMS.has(pname)) return [].concat(gl.glGetFloatv(pname))[0];
    if (pname === 0x86a3) return Uint32Array.from([].concat(gl.glGetIntegerv(pname)));
    if (pname === 0x9240 || pname === 0x9241) return false;
    if (pname === 0x9243) return 0x9244;
    const v = gl.glGetIntegerv(pname);
    return Array.isArray(v) ? v[0] : v;
  }

  getSupportedExtensions() {
    if (!this.#extensions) {
      const gl = this.#gl;
      const have = new Set();
      const n = gl.glGetInteger(E.NUM_EXTENSIONS);
      for (let i = 0; i < n; i++) have.add(gl.glGetStringi(E.EXTENSIONS, i));
      this.#extensions = Object.keys(EXTENSIONS).filter((name) => have.has(EXTENSIONS[name]));
    }
    return [...this.#extensions];
  }

  getExtension(name) {
    // Only extensions the program may use as plain flags / constants: Twilight's ES context has them in core (or
    // as the ES extension), so the object only has to exist.
    return this.getSupportedExtensions().includes(name) ? {} : null;
  }

  getShaderPrecisionFormat(shaderType, precisionType) {
    const f = this.#gl.glGetShaderPrecisionFormat(shaderType, precisionType);
    return { rangeMin: f.range[0], rangeMax: f.range[1], precision: f.precision };
  }

  isEnabled(cap) { return !!this.#gl.glIsEnabled(cap); }

  // -- creation and deletion -------------------------------------------------------------------------------------------

  createBuffer() { return this.#wrap('buffer', this.#gl.glGenBuffers(1)[0]); }
  createTexture() { return this.#wrap('texture', this.#gl.glGenTextures(1)[0]); }
  createFramebuffer() { return this.#wrap('framebuffer', this.#gl.glGenFramebuffers(1)[0]); }
  createRenderbuffer() { return this.#wrap('renderbuffer', this.#gl.glGenRenderbuffers(1)[0]); }
  createVertexArray() { return this.#wrap('vertexArray', this.#gl.glGenVertexArrays(1)[0]); }
  createQuery() { return this.#wrap('query', this.#gl.glGenQueries(1)[0]); }
  createSampler() { return this.#wrap('sampler', this.#gl.glGenSamplers(1)[0]); }
  createTransformFeedback() { return this.#wrap('transformFeedback', this.#gl.glGenTransformFeedbacks(1)[0]); }
  createShader(type) { return this.#wrap('shader', this.#gl.glCreateShader(type)); }
  createProgram() { return this.#wrap('program', this.#gl.glCreateProgram()); }

  deleteBuffer(o) { if (o) { this.#gl.glDeleteBuffers(1, [o._id]); this.#forget('buffer', o); } }
  deleteTexture(o) { if (o) { this.#gl.glDeleteTextures(1, [o._id]); this.#forget('texture', o); } }
  deleteFramebuffer(o) { if (o) { this.#gl.glDeleteFramebuffers(1, [o._id]); this.#forget('framebuffer', o); } }
  deleteRenderbuffer(o) { if (o) { this.#gl.glDeleteRenderbuffers(1, [o._id]); this.#forget('renderbuffer', o); } }
  deleteVertexArray(o) { if (o) { this.#gl.glDeleteVertexArrays(1, [o._id]); this.#forget('vertexArray', o); } }
  deleteQuery(o) { if (o) { this.#gl.glDeleteQueries(1, [o._id]); this.#forget('query', o); } }
  deleteSampler(o) { if (o) { this.#gl.glDeleteSamplers(1, [o._id]); this.#forget('sampler', o); } }
  deleteTransformFeedback(o) { if (o) { this.#gl.glDeleteTransformFeedbacks(1, [o._id]); this.#forget('transformFeedback', o); } }
  deleteShader(o) { if (o) { this.#gl.glDeleteShader(o._id); this.#forget('shader', o); } }
  deleteProgram(o) { if (o) { this.#gl.glDeleteProgram(o._id); this.#forget('program', o); } }

  isBuffer(o) { return !!o && !!this.#gl.glIsBuffer(o._id); }
  isTexture(o) { return !!o && !!this.#gl.glIsTexture(o._id); }
  isFramebuffer(o) { return !!o && !!this.#gl.glIsFramebuffer(o._id); }
  isRenderbuffer(o) { return !!o && !!this.#gl.glIsRenderbuffer(o._id); }
  isVertexArray(o) { return !!o && !!this.#gl.glIsVertexArray(o._id); }
  isQuery(o) { return !!o && !!this.#gl.glIsQuery(o._id); }
  isSampler(o) { return !!o && !!this.#gl.glIsSampler(o._id); }
  isTransformFeedback(o) { return !!o && !!this.#gl.glIsTransformFeedback(o._id); }
  isShader(o) { return !!o && !!this.#gl.glIsShader(o._id); }
  isProgram(o) { return !!o && !!this.#gl.glIsProgram(o._id); }
  isSync(o) { return !!o && !!this.#gl.glIsSync(o._id); }

  // -- binding ----------------------------------------------------------------------------------------------------------

  bindBuffer(target, b) { this.#gl.glBindBuffer(target, this.#id(b)); }
  bindBufferBase(target, index, b) { this.#gl.glBindBufferBase(target, index, this.#id(b)); }
  bindBufferRange(target, index, b, offset, size) { this.#gl.glBindBufferRange(target, index, this.#id(b), offset, size); }
  bindTexture(target, t) { this.#gl.glBindTexture(target, this.#id(t)); }
  bindRenderbuffer(target, r) { this.#gl.glBindRenderbuffer(target, this.#id(r)); }
  bindVertexArray(v) { this.#gl.glBindVertexArray(this.#id(v)); }
  bindSampler(unit, s) { this.#gl.glBindSampler(unit, this.#id(s)); }
  bindTransformFeedback(target, t) { this.#gl.glBindTransformFeedback(target, this.#id(t)); }
  useProgram(p) { this.#gl.glUseProgram(this.#id(p)); }
  bindFramebuffer(target, f) {
    if (!f) this.syncSize();
    this.#gl.glBindFramebuffer(target, this.#id(f));
  }

  // -- buffers ----------------------------------------------------------------------------------------------------------

  /** bufferData(target, size | data, usage[, srcOffset, length]) */
  bufferData(target, data, usage, srcOffset = 0, length = 0) {
    if (typeof data === 'number') this.#gl.glBufferData(target, data, usage);
    else if (data === null) this.#gl.glBufferData(target, 0, usage);
    else this.#gl.glBufferData(target, bytes(data, srcOffset, length), usage);
  }

  /** bufferSubData(target, dstByteOffset, data[, srcOffset, length]) */
  bufferSubData(target, offset, data, srcOffset = 0, length = 0) {
    this.#gl.glBufferSubData(target, offset, bytes(data, srcOffset, length));
  }

  copyBufferSubData(readTarget, writeTarget, readOffset, writeOffset, size) {
    this.#gl.glCopyBufferSubData(readTarget, writeTarget, readOffset, writeOffset, size);
  }

  /** getBufferSubData(target, srcByteOffset, dstBuffer[, dstOffset, length]): completes asynchronously when needed. */
  getBufferSubData(target, srcOffset, dst, dstOffset = 0, length = 0) {
    const view = slice(dst, dstOffset, length);
    this.#track(this.#gl.glGetBufferSubData(target, srcOffset, view.byteLength, view));
  }

  getBufferParameter(target, pname) { return this.#gl.glGetBufferParameteriv(target, pname); }

  // -- vertex arrays ------------------------------------------------------------------------------------------------------

  enableVertexAttribArray(i) { this.#gl.glEnableVertexAttribArray(i); }
  disableVertexAttribArray(i) { this.#gl.glDisableVertexAttribArray(i); }
  vertexAttribPointer(i, size, type, normalized, stride, offset) { this.#gl.glVertexAttribPointer(i, size, type, !!normalized, stride, offset); }
  vertexAttribIPointer(i, size, type, stride, offset) { this.#gl.glVertexAttribIPointer(i, size, type, stride, offset); }
  vertexAttribDivisor(i, d) { this.#gl.glVertexAttribDivisor(i, d); }
  vertexAttrib1f(i, x) { this.#gl.glVertexAttrib1f(i, x); }
  vertexAttrib2f(i, x, y) { this.#gl.glVertexAttrib2f(i, x, y); }
  vertexAttrib3f(i, x, y, z) { this.#gl.glVertexAttrib3f(i, x, y, z); }
  vertexAttrib4f(i, x, y, z, w) { this.#gl.glVertexAttrib4f(i, x, y, z, w); }
  vertexAttrib1fv(i, v) { this.#gl.glVertexAttrib4f(i, v[0], 0, 0, 1); }
  vertexAttrib2fv(i, v) { this.#gl.glVertexAttrib4f(i, v[0], v[1], 0, 1); }
  vertexAttrib3fv(i, v) { this.#gl.glVertexAttrib4f(i, v[0], v[1], v[2], 1); }
  vertexAttrib4fv(i, v) { this.#gl.glVertexAttrib4f(i, v[0], v[1], v[2], v[3]); }
  vertexAttribI4i(i, x, y, z, w) { this.#gl.glVertexAttribI4i(i, x, y, z, w); }
  vertexAttribI4ui(i, x, y, z, w) { this.#gl.glVertexAttribI4ui(i, x, y, z, w); }
  vertexAttribI4iv(i, v) { this.#gl.glVertexAttribI4i(i, v[0], v[1], v[2], v[3]); }
  vertexAttribI4uiv(i, v) { this.#gl.glVertexAttribI4ui(i, v[0], v[1], v[2], v[3]); }

  getVertexAttrib(index, pname) {
    const gl = this.#gl;
    if (pname === 0x8626) return Float32Array.from([].concat(gl.glGetVertexAttribfv(index, pname)));
    const v = gl.glGetVertexAttribiv(index, pname);
    const n = Array.isArray(v) ? v[0] : v;
    if (pname === 0x889f) return this.#wrap('buffer', n);
    if (pname === 0x8622 || pname === 0x886a || pname === 0x88fd) return !!n;
    return n;
  }

  getVertexAttribOffset(index, pname) { return Number(this.#gl.glGetVertexAttribPointerv(index, pname)); }

  // -- drawing --------------------------------------------------------------------------------------------------------

  drawArrays(mode, first, count) { this.#gl.glDrawArrays(mode, first, count); }
  drawElements(mode, count, type, offset) { this.#gl.glDrawElements(mode, count, type, offset); }
  drawArraysInstanced(mode, first, count, instances) { this.#gl.glDrawArraysInstanced(mode, first, count, instances); }
  drawElementsInstanced(mode, count, type, offset, instances) { this.#gl.glDrawElementsInstanced(mode, count, type, offset, instances); }
  drawRangeElements(mode, start, end, count, type, offset) { this.#gl.glDrawRangeElements(mode, start, end, count, type, offset); }
  drawBuffers(bufs) { this.#gl.glDrawBuffers(bufs.length, bufs); }
  readBuffer(src) { this.#gl.glReadBuffer(src); }

  clear(mask) { this.syncSize(); this.#gl.glClear(mask); }
  clearColor(r, g, b, a) { this.#gl.glClearColor(r, g, b, a); }
  clearDepth(d) { this.#gl.glClearDepthf(d); }
  clearStencil(s) { this.#gl.glClearStencil(s); }
  clearBufferfv(buffer, drawbuffer, value, srcOffset = 0) { this.#gl.glClearBufferfv(buffer, drawbuffer, slice(value, srcOffset)); }
  clearBufferiv(buffer, drawbuffer, value, srcOffset = 0) { this.#gl.glClearBufferiv(buffer, drawbuffer, slice(value, srcOffset)); }
  clearBufferuiv(buffer, drawbuffer, value, srcOffset = 0) { this.#gl.glClearBufferuiv(buffer, drawbuffer, slice(value, srcOffset)); }
  clearBufferfi(buffer, drawbuffer, depth, stencil) { this.#gl.glClearBufferfi(buffer, drawbuffer, depth, stencil); }
  flush() { this.#gl.glFlush(); }
  finish() { this.#track(this.#gl.glFinish()); }

  // -- fixed state --------------------------------------------------------------------------------------------------------

  enable(cap) { this.#gl.glEnable(cap); }
  disable(cap) { this.#gl.glDisable(cap); }
  viewport(x, y, w, h) { this.syncSize(); this.#gl.glViewport(x, y, w, h); }
  scissor(x, y, w, h) { this.#gl.glScissor(x, y, w, h); }
  blendColor(r, g, b, a) { this.#gl.glBlendColor(r, g, b, a); }
  blendEquation(mode) { this.#gl.glBlendEquation(mode); }
  blendEquationSeparate(rgb, alpha) { this.#gl.glBlendEquationSeparate(rgb, alpha); }
  blendFunc(s, d) { this.#gl.glBlendFunc(s, d); }
  blendFuncSeparate(srgb, drgb, sa, da) { this.#gl.glBlendFuncSeparate(srgb, drgb, sa, da); }
  colorMask(r, g, b, a) { this.#gl.glColorMask(!!r, !!g, !!b, !!a); }
  cullFace(mode) { this.#gl.glCullFace(mode); }
  frontFace(mode) { this.#gl.glFrontFace(mode); }
  depthFunc(f) { this.#gl.glDepthFunc(f); }
  depthMask(m) { this.#gl.glDepthMask(!!m); }
  depthRange(n, f) { this.#gl.glDepthRangef(n, f); }
  stencilFunc(func, ref, mask) { this.#gl.glStencilFunc(func, ref, mask); }
  stencilFuncSeparate(face, func, ref, mask) { this.#gl.glStencilFuncSeparate(face, func, ref, mask); }
  stencilMask(mask) { this.#gl.glStencilMask(mask); }
  stencilMaskSeparate(face, mask) { this.#gl.glStencilMaskSeparate(face, mask); }
  stencilOp(fail, zfail, zpass) { this.#gl.glStencilOp(fail, zfail, zpass); }
  stencilOpSeparate(face, fail, zfail, zpass) { this.#gl.glStencilOpSeparate(face, fail, zfail, zpass); }
  lineWidth(w) { this.#gl.glLineWidth(w); }
  polygonOffset(factor, units) { this.#gl.glPolygonOffset(factor, units); }
  sampleCoverage(value, invert) { this.#gl.glSampleCoverage(value, !!invert); }
  hint(target, mode) { this.#gl.glHint(target, mode); }

  /** UNPACK_FLIP_Y_WEBGL & co. are accepted without effect (there are no image sources to convert). */
  pixelStorei(pname, param) {
    if (pname === 0x9240 || pname === 0x9241 || pname === 0x9243) return;
    this.#gl.glPixelStorei(pname, typeof param === 'boolean' ? +param : param);
  }

  // -- shaders and programs -----------------------------------------------------------------------------------------------------

  shaderSource(shader, source) { this.#gl.glShaderSource(shader._id, source); }
  getShaderSource(shader) { return this.#gl.glGetShaderSource(shader._id); }
  compileShader(shader) { this.#gl.glCompileShader(shader._id); }
  getShaderInfoLog(shader) { return this.#gl.glGetShaderInfoLog(shader._id); }
  getShaderParameter(shader, pname) {
    const v = this.#gl.glGetShaderiv(shader._id, pname);
    return pname === E.COMPILE_STATUS || pname === E.DELETE_STATUS ? !!v : v;
  }
  attachShader(p, s) { this.#gl.glAttachShader(p._id, s._id); }
  detachShader(p, s) { this.#gl.glDetachShader(p._id, s._id); }
  getAttachedShaders(p) { return this.#gl.glGetAttachedShaders(p._id).map((id) => this.#wrap('shader', id)); }
  bindAttribLocation(p, index, name) { this.#gl.glBindAttribLocation(p._id, index, name); }
  linkProgram(p) { this.#gl.glLinkProgram(p._id); }
  validateProgram(p) { this.#gl.glValidateProgram(p._id); }
  getProgramInfoLog(p) { return this.#gl.glGetProgramInfoLog(p._id); }
  getProgramParameter(p, pname) {
    const v = this.#gl.glGetProgramiv(p._id, pname);
    const n = Array.isArray(v) ? v[0] : v;
    return pname === E.LINK_STATUS || pname === E.DELETE_STATUS || pname === E.VALIDATE_STATUS ? !!n : n;
  }
  getActiveAttrib(p, index) { return this.#gl.glGetActiveAttrib(p._id, index); }
  getActiveUniform(p, index) { return this.#gl.glGetActiveUniform(p._id, index); }
  getAttribLocation(p, name) { return this.#gl.glGetAttribLocation(p._id, name); }
  getFragDataLocation(p, name) { return this.#gl.glGetFragDataLocation(p._id, name); }
  getUniformLocation(p, name) {
    const loc = this.#gl.glGetUniformLocation(p._id, name);
    return loc < 0 ? null : new CLASSES.location(loc);
  }

  /** The value of a uniform: a number for a scalar, a typed array for vectors and matrices. */
  getUniform(p, location) {
    const v = this.#gl.glGetUniformfv(p._id, location._id);
    return v.length === 1 ? v[0] : Float32Array.from(v);
  }

  transformFeedbackVaryings(p, varyings, mode) { this.#gl.glTransformFeedbackVaryings(p._id, varyings.length, varyings, mode); }
  getTransformFeedbackVarying(p, index) { return this.#gl.glGetTransformFeedbackVarying(p._id, index); }
  beginTransformFeedback(mode) { this.#gl.glBeginTransformFeedback(mode); }
  endTransformFeedback() { this.#gl.glEndTransformFeedback(); }
  pauseTransformFeedback() { this.#gl.glPauseTransformFeedback(); }
  resumeTransformFeedback() { this.#gl.glResumeTransformFeedback(); }

  getUniformBlockIndex(p, name) { return this.#gl.glGetUniformBlockIndex(p._id, name); }
  getActiveUniformBlockName(p, index) { return this.#gl.glGetActiveUniformBlockName(p._id, index); }
  uniformBlockBinding(p, index, binding) { this.#gl.glUniformBlockBinding(p._id, index, binding); }
  getUniformIndices(p, names) { return this.#gl.glGetUniformIndices(p._id, names.length, names); }
  getActiveUniforms(p, indices, pname) { return this.#gl.glGetActiveUniformsiv(p._id, indices.length, indices, pname); }
  getActiveUniformBlockParameter(p, index, pname) {
    const v = this.#gl.glGetActiveUniformBlockiv(p._id, index, pname);
    return pname === 0x8a43 ? Uint32Array.from(v) : (Array.isArray(v) ? v[0] : v);
  }

  // -- uniforms ---------------------------------------------------------------------------------------------------------------

  uniform1f(l, x) { if (l) this.#gl.glUniform1f(l._id, x); }
  uniform2f(l, x, y) { if (l) this.#gl.glUniform2f(l._id, x, y); }
  uniform3f(l, x, y, z) { if (l) this.#gl.glUniform3f(l._id, x, y, z); }
  uniform4f(l, x, y, z, w) { if (l) this.#gl.glUniform4f(l._id, x, y, z, w); }
  uniform1i(l, x) { if (l) this.#gl.glUniform1i(l._id, x); }
  uniform2i(l, x, y) { if (l) this.#gl.glUniform2i(l._id, x, y); }
  uniform3i(l, x, y, z) { if (l) this.#gl.glUniform3i(l._id, x, y, z); }
  uniform4i(l, x, y, z, w) { if (l) this.#gl.glUniform4i(l._id, x, y, z, w); }
  uniform1ui(l, x) { if (l) this.#gl.glUniform1ui(l._id, x); }
  uniform2ui(l, x, y) { if (l) this.#gl.glUniform2ui(l._id, x, y); }
  uniform3ui(l, x, y, z) { if (l) this.#gl.glUniform3ui(l._id, x, y, z); }
  uniform4ui(l, x, y, z, w) { if (l) this.#gl.glUniform4ui(l._id, x, y, z, w); }
  uniform1fv(l, v, o, n) { this.#uniformv('glUniform1fv', 1, l, v, o, n); }
  uniform2fv(l, v, o, n) { this.#uniformv('glUniform2fv', 2, l, v, o, n); }
  uniform3fv(l, v, o, n) { this.#uniformv('glUniform3fv', 3, l, v, o, n); }
  uniform4fv(l, v, o, n) { this.#uniformv('glUniform4fv', 4, l, v, o, n); }
  uniform1iv(l, v, o, n) { this.#uniformv('glUniform1iv', 1, l, v, o, n); }
  uniform2iv(l, v, o, n) { this.#uniformv('glUniform2iv', 2, l, v, o, n); }
  uniform3iv(l, v, o, n) { this.#uniformv('glUniform3iv', 3, l, v, o, n); }
  uniform4iv(l, v, o, n) { this.#uniformv('glUniform4iv', 4, l, v, o, n); }
  uniform1uiv(l, v, o, n) { this.#uniformv('glUniform1uiv', 1, l, v, o, n); }
  uniform2uiv(l, v, o, n) { this.#uniformv('glUniform2uiv', 2, l, v, o, n); }
  uniform3uiv(l, v, o, n) { this.#uniformv('glUniform3uiv', 3, l, v, o, n); }
  uniform4uiv(l, v, o, n) { this.#uniformv('glUniform4uiv', 4, l, v, o, n); }
  uniformMatrix2fv(l, t, v, o, n) { this.#uniformMatrix('glUniformMatrix2fv', 4, l, t, v, o, n); }
  uniformMatrix3fv(l, t, v, o, n) { this.#uniformMatrix('glUniformMatrix3fv', 9, l, t, v, o, n); }
  uniformMatrix4fv(l, t, v, o, n) { this.#uniformMatrix('glUniformMatrix4fv', 16, l, t, v, o, n); }
  uniformMatrix2x3fv(l, t, v, o, n) { this.#uniformMatrix('glUniformMatrix2x3fv', 6, l, t, v, o, n); }
  uniformMatrix3x2fv(l, t, v, o, n) { this.#uniformMatrix('glUniformMatrix3x2fv', 6, l, t, v, o, n); }
  uniformMatrix2x4fv(l, t, v, o, n) { this.#uniformMatrix('glUniformMatrix2x4fv', 8, l, t, v, o, n); }
  uniformMatrix4x2fv(l, t, v, o, n) { this.#uniformMatrix('glUniformMatrix4x2fv', 8, l, t, v, o, n); }
  uniformMatrix3x4fv(l, t, v, o, n) { this.#uniformMatrix('glUniformMatrix3x4fv', 12, l, t, v, o, n); }
  uniformMatrix4x3fv(l, t, v, o, n) { this.#uniformMatrix('glUniformMatrix4x3fv', 12, l, t, v, o, n); }

  #uniformv(command, size, location, data, srcOffset = 0, srcLength = 0) {
    if (!location) return;
    const v = slice(data, srcOffset, srcLength);
    this.#gl[command](location._id, Math.floor(v.length / size), v);
  }

  #uniformMatrix(command, size, location, transpose, data, srcOffset = 0, srcLength = 0) {
    if (!location) return;
    const v = slice(data, srcOffset, srcLength);
    this.#gl[command](location._id, Math.floor(v.length / size), !!transpose, v);
  }

  // -- textures -------------------------------------------------------------------------------------------------------------

  activeTexture(unit) { this.#gl.glActiveTexture(unit); }
  generateMipmap(target) { this.#gl.glGenerateMipmap(target); }
  texParameteri(target, pname, param) { this.#gl.glTexParameteri(target, pname, param); }
  texParameterf(target, pname, param) { this.#gl.glTexParameterf(target, pname, param); }
  getTexParameter(target, pname) {
    const v = this.#gl.glGetTexParameteriv(target, pname);
    return Array.isArray(v) ? v[0] : v;
  }
  texStorage2D(target, levels, format, w, h) { this.#gl.glTexStorage2D(target, levels, format, w, h); }
  texStorage3D(target, levels, format, w, h, d) { this.#gl.glTexStorage3D(target, levels, format, w, h, d); }

  /**
   * texImage2D(target, level, internalformat, width, height, border, format, type, pixels | offset | (view, srcOffset)):
   * pixel data from the typed array (the srcOffset in elements of the array), a PBO offset or null.
   */
  texImage2D(target, level, internalformat, width, height, border, format, type, source, srcOffset = 0) {
    if (arguments.length < 9) throw new Error('Twilight WebGL2: texImage2D with an image source (HTMLImageElement, canvas, ImageBitmap...) is not supported; pass decoded pixels');
    this.#gl.glTexImage2D(target, level, internalformat, width, height, border, format, type, slice(source, srcOffset));
  }

  texSubImage2D(target, level, xoffset, yoffset, width, height, format, type, source, srcOffset = 0) {
    if (arguments.length < 9) throw new Error('Twilight WebGL2: texSubImage2D with an image source is not supported; pass decoded pixels');
    this.#gl.glTexSubImage2D(target, level, xoffset, yoffset, width, height, format, type, slice(source, srcOffset));
  }

  texImage3D(target, level, internalformat, width, height, depth, border, format, type, source, srcOffset = 0) {
    this.#gl.glTexImage3D(target, level, internalformat, width, height, depth, border, format, type, slice(source, srcOffset));
  }

  texSubImage3D(target, level, xoffset, yoffset, zoffset, width, height, depth, format, type, source, srcOffset = 0) {
    this.#gl.glTexSubImage3D(target, level, xoffset, yoffset, zoffset, width, height, depth, format, type, slice(source, srcOffset));
  }

  /** compressedTexImage2D(target, level, format, width, height, border, view[, srcOffset, srcLength] | imageSize, offset) */
  compressedTexImage2D(target, level, format, width, height, border, a, b, c) {
    if (typeof a === 'number') this.#gl.glCompressedTexImage2D(target, level, format, width, height, border, a, b);
    else {
      const data = slice(a, b, c);
      this.#gl.glCompressedTexImage2D(target, level, format, width, height, border, data.byteLength, data);
    }
  }

  compressedTexSubImage2D(target, level, xoffset, yoffset, width, height, format, a, b, c) {
    if (typeof a === 'number') this.#gl.glCompressedTexSubImage2D(target, level, xoffset, yoffset, width, height, format, a, b);
    else {
      const data = slice(a, b, c);
      this.#gl.glCompressedTexSubImage2D(target, level, xoffset, yoffset, width, height, format, data.byteLength, data);
    }
  }

  copyTexImage2D(target, level, format, x, y, w, h, border) { this.#gl.glCopyTexImage2D(target, level, format, x, y, w, h, border); }
  copyTexSubImage2D(target, level, xo, yo, x, y, w, h) { this.#gl.glCopyTexSubImage2D(target, level, xo, yo, x, y, w, h); }
  copyTexSubImage3D(target, level, xo, yo, zo, x, y, w, h) { this.#gl.glCopyTexSubImage3D(target, level, xo, yo, zo, x, y, w, h); }

  samplerParameteri(s, pname, param) { this.#gl.glSamplerParameteri(s._id, pname, param); }
  samplerParameterf(s, pname, param) { this.#gl.glSamplerParameterf(s._id, pname, param); }
  getSamplerParameter(s, pname) {
    const v = this.#gl.glGetSamplerParameteriv(s._id, pname);
    return Array.isArray(v) ? v[0] : v;
  }

  // -- framebuffers and renderbuffers ----------------------------------------------------------------------------------------------

  framebufferTexture2D(target, attachment, textarget, texture, level) { this.#gl.glFramebufferTexture2D(target, attachment, textarget, this.#id(texture), level); }
  framebufferTextureLayer(target, attachment, texture, level, layer) { this.#gl.glFramebufferTextureLayer(target, attachment, this.#id(texture), level, layer); }
  framebufferRenderbuffer(target, attachment, rbTarget, rb) { this.#gl.glFramebufferRenderbuffer(target, attachment, rbTarget, this.#id(rb)); }
  checkFramebufferStatus(target) { return this.#gl.glCheckFramebufferStatus(target); }
  renderbufferStorage(target, format, w, h) { this.#gl.glRenderbufferStorage(target, format, w, h); }
  renderbufferStorageMultisample(target, samples, format, w, h) { this.#gl.glRenderbufferStorageMultisample(target, samples, format, w, h); }
  getRenderbufferParameter(target, pname) { return this.#gl.glGetRenderbufferParameteriv(target, pname); }
  invalidateFramebuffer(target, attachments) { this.#gl.glInvalidateFramebuffer(target, attachments.length, attachments); }
  getInternalformatParameter(target, format, pname) {
    const v = this.#gl.glGetInternalformativ(target, format, pname, 64);
    return Int32Array.from([].concat(v));
  }
  blitFramebuffer(sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1, mask, filter) { this.#gl.glBlitFramebuffer(sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1, mask, filter); }
  getFramebufferAttachmentParameter(target, attachment, pname) {
    const v = this.#gl.glGetFramebufferAttachmentParameteriv(target, attachment, pname);
    if (pname === E.FRAMEBUFFER_ATTACHMENT_OBJECT_NAME) {
      const type = this.#gl.glGetFramebufferAttachmentParameteriv(target, attachment, E.FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE);
      return this.#wrap(type === E.TEXTURE ? 'texture' : 'renderbuffer', v);
    }
    return v;
  }

  /** readPixels(x, y, w, h, format, type, view[, dstOffset]) | readPixels(..., pboOffset): asynchronous when the data is not ready. */
  readPixels(x, y, w, h, format, type, dst, dstOffset = 0) {
    this.syncSize();
    if (typeof dst === 'number') this.#gl.glReadPixels(x, y, w, h, format, type, dst);
    else this.#track(this.#gl.glReadPixels(x, y, w, h, format, type, slice(dst, dstOffset)));
  }

  // -- queries and sync --------------------------------------------------------------------------------------------------------------

  beginQuery(target, q) { this.#gl.glBeginQuery(target, q._id); }
  endQuery(target) { this.#gl.glEndQuery(target); }
  getQuery(target, pname) { return this.#wrap('query', this.#gl.glGetQueryiv(target, pname)); }
  getQueryParameter(q, pname) {
    const v = this.#gl.glGetQueryObjectuiv(q._id, pname);
    return pname === E.QUERY_RESULT_AVAILABLE ? !!v : v;
  }

  fenceSync(condition, flags) { return this.#wrap('sync', this.#gl.glFenceSync(condition, flags)); }
  deleteSync(s) { if (s) { this.#gl.glDeleteSync(s._id); this.#forget('sync', s); } }
  clientWaitSync(s, flags, timeout) { return this.#gl.glClientWaitSync(s._id, flags, timeout); }
  waitSync(s, flags, timeout) { this.#gl.glWaitSync(s._id, flags, timeout); }
  getSyncParameter(s, pname) {
    const v = this.#gl.glGetSynciv(s._id, pname);
    return v;
  }

  // -- unsupported ---------------------------------------------------------------------------------------------------------------------

  getExtensionNames() { return this.getSupportedExtensions(); }
  makeXRCompatible() { return Promise.reject(new Error('Twilight WebGL2: XR is not supported')); }
}

/** The bytes of `data` (any typed array, DataView or ArrayBuffer) from `srcOffset` (elements) for `length` elements. */
function bytes(data, srcOffset = 0, length = 0) {
  if (data instanceof ArrayBuffer) return new Uint8Array(data);
  if (!isView(data)) throw new TypeError('Twilight WebGL2: buffer data must be an ArrayBuffer or a typed array');
  const part = slice(data, srcOffset, length);
  return new Uint8Array(part.buffer, part.byteOffset, part.byteLength);
}

/**
 * Creates the Twilight ES 3.0 context for `canvas` and returns the WebGL2 object over it.
 * @param canvas the element the Emscripten program draws to (its `width` / `height` size the default framebuffer)
 * @param loaded the result of loadTwilight (one wasm instance and WebGPU device may serve several contexts)
 * @param attributes the WebGL context attributes (alpha, depth, stencil, antialias)
 */
export async function createTwilightWebGL2(canvas, loaded, attributes = {}) {
  const gl = await createGL({
    profile: 'es', version: [3, 0], width: canvas.width, height: canvas.height,
    alpha: attributes.alpha !== false, depth: attributes.depth !== false, stencil: !!attributes.stencil, antialias: !!attributes.antialias,
    shadowBuffers: true, throwOnError: false, defaultVertexArray: true,
  }, loaded);
  return new TwilightWebGL2(gl, canvas, attributes);
}

/**
 * Draws the default framebuffer into the canvas (a 2D context): reads it back and flips the rows. Call once per frame
 * after the program's frame; the returned promise resolves when the pixels are on the canvas. Leaves the GL state as
 * it was.
 */
export async function presentToCanvas(webgl, ctx2d = webgl.canvas.getContext('2d')) {
  const gl = webgl.gl;
  webgl.syncSize();
  const canvas = webgl.canvas;
  const w = canvas.width, h = canvas.height;
  const present = (webgl._present ??= { pixels: new Uint8Array(0), image: null });
  if (present.pixels.length !== w * h * 4) {
    present.pixels = new Uint8Array(w * h * 4);
    present.image = ctx2d.createImageData(w, h);
  }
  // The program may have left a framebuffer or a pixel pack buffer bound: read the default framebuffer into memory.
  const readFb = gl.glGetInteger(E.READ_FRAMEBUFFER_BINDING);
  const packBuffer = gl.glGetInteger(E.PIXEL_PACK_BUFFER_BINDING);
  if (readFb) gl.glBindFramebuffer(E.READ_FRAMEBUFFER, 0);
  if (packBuffer) gl.glBindBuffer(E.PIXEL_PACK_BUFFER, 0);
  const { pixels, image } = present;
  const done = gl.glReadPixels(0, 0, w, h, 0x1908, 0x1401, pixels);
  if (readFb) gl.glBindFramebuffer(E.READ_FRAMEBUFFER, readFb);
  if (packBuffer) gl.glBindBuffer(E.PIXEL_PACK_BUFFER, packBuffer);
  await done;
  if (canvas.width !== w || canvas.height !== h) return; // resized meanwhile
  const row = w * 4;
  for (let y = 0; y < h; y++) image.data.set(pixels.subarray((h - 1 - y) * row, (h - y) * row), y * row);
  // Shown as an opaque window: the alpha channel is the program's business.
  const words = new Uint32Array(image.data.buffer);
  for (let i = 0; i < words.length; i++) words[i] |= 0xff000000;
  ctx2d.putImageData(image, 0, 0);
}
