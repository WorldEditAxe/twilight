// WebGL 2.0 API implemented on top of the twilight GL46 context.
// Runs inside the GL worker (tools/cts/gl-worker.mjs). Objects crossing the thread boundary are
// referenced by handle ids ({ __h: id, __t: 'WebGLBuffer' }); everything else is structured-cloned.
// Methods may be async (readback): the worker awaits them before processing the next call.
// (dist/ in TS mode, src/ in Rust mode: gl-lib.mjs)
import { GL, formatTypeError, clientImageSize, clientPixelSize, isKnownInternalFormat, samplerTarget, compileGLSL } from './gl-lib.mjs';
import { WEBGL1_CONSTANTS, WEBGL2_CONSTANTS } from './webgl-constants.mjs';
import { checkWebGLShader, linkWebGLShaders } from './webgl-glsl.mjs';

const C = Object.fromEntries(Object.entries(GL).map(([k, v]) => [k.replace(/^GL_/, ''), v]));
// ES / WebGL enums that GL 4.6 core does not define.
C.ALIASED_POINT_SIZE_RANGE = 0x846D;
export const WEBGL_EXTRA_CONSTANTS = {
  UNPACK_FLIP_Y_WEBGL: 0x9240, UNPACK_PREMULTIPLY_ALPHA_WEBGL: 0x9241, CONTEXT_LOST_WEBGL: 0x9242,
  UNPACK_COLORSPACE_CONVERSION_WEBGL: 0x9243, BROWSER_DEFAULT_WEBGL: 0x9244, MAX_CLIENT_WAIT_TIMEOUT_WEBGL: 0x9247,
  RGBA4: 0x8056, RGB5_A1: 0x8057, RGB565: 0x8D62, DEPTH_STENCIL: 0x84F9, DEPTH_STENCIL_ATTACHMENT: 0x821A,
  RED_BITS: 0x0D52, GREEN_BITS: 0x0D53, BLUE_BITS: 0x0D54, ALPHA_BITS: 0x0D55, DEPTH_BITS: 0x0D56, STENCIL_BITS: 0x0D57,
  ALPHA: 0x1906, LUMINANCE: 0x1909, LUMINANCE_ALPHA: 0x190A, GENERATE_MIPMAP_HINT: 0x8192,
  FRAMEBUFFER_INCOMPLETE_DIMENSIONS: 0x8CD9, SHADER_COMPILER: 0x8DFA, NUM_SHADER_BINARY_FORMATS: 0x8DF9,
  IMPLEMENTATION_COLOR_READ_TYPE: 0x8B9A, IMPLEMENTATION_COLOR_READ_FORMAT: 0x8B9B, MAX_VERTEX_UNIFORM_VECTORS: 0x8DFB,
  MAX_FRAGMENT_UNIFORM_VECTORS: 0x8DFD, MAX_VARYING_VECTORS: 0x8DFC, LOW_FLOAT: 0x8DF0, MEDIUM_FLOAT: 0x8DF1, HIGH_FLOAT: 0x8DF2,
  LOW_INT: 0x8DF3, MEDIUM_INT: 0x8DF4, HIGH_INT: 0x8DF5,
};

/** WebIDL unsigned long long conversion for source offsets, including memory64 views. */
export function sourceOffset(value) {
  const n = +value;
  return Number.isFinite(n) ? Number(BigInt.asUintN(64, BigInt(Math.trunc(n)))) : 0;
}

const TYPE_OF = {
  buffer: 'WebGLBuffer', texture: 'WebGLTexture', framebuffer: 'WebGLFramebuffer', renderbuffer: 'WebGLRenderbuffer',
  program: 'WebGLProgram', shader: 'WebGLShader', vao: 'WebGLVertexArrayObject', query: 'WebGLQuery', sampler: 'WebGLSampler',
  sync: 'WebGLSync', xfb: 'WebGLTransformFeedback', location: 'WebGLUniformLocation',
};

// Object handle ids are unique across all contexts, so an object of another context is recognized.
let nextHandleId = 1;

export class WebGL2Adapter {
  constructor(gl, attrs = {}) {
    this.attrs = { alpha: true, depth: true, stencil: false, antialias: false, premultipliedAlpha: true, preserveDrawingBuffer: false, ...attrs };
    this.gl = gl;
    // WebGL 2 / ES 3.0 always take the point size from gl_PointSize.
    gl.glEnable(C.PROGRAM_POINT_SIZE);
    // WebGL 2.0 section 5.18: primitive restart with the fixed index is always enabled.
    if (!attrs.webgl1) gl.glEnable(C.PRIMITIVE_RESTART_FIXED_INDEX);
    this.constants = new Set(Object.values(attrs.webgl1 ? WEBGL1_CONSTANTS : WEBGL2_CONSTANTS));
    this.byId = new Map(); // id -> { kind, name, extra }
    this.byName = new Map(); // `${kind}:${name}` -> id
    this.unpackFlipY = false;
    this.unpackPremultiply = false;
    // ES 3.0 / WebGL 2 always encode to sRGB when writing an sRGB color attachment; desktop GL
    // only does so with GL_FRAMEBUFFER_SRGB enabled (not a valid WebGL capability, so never toggled).
    gl.glEnable(C.FRAMEBUFFER_SRGB);
    // Count recorded GL errors so wrappers can tell whether a call failed without consuming the error.
    this.errSeq = 0;
    const origError = gl.error.bind(gl);
    gl.error = (code, msg) => { this.errSeq++; this.lastErrorMessage = msg; return origError(code, msg); };
    this.enabledExtensions = new Set();
    /** Link count per program name (uniform locations of an earlier link are invalid). */
    this.linkCounts = new Map();
    // ES 3.0 framebuffer completeness: only the ES color-renderable formats (plus the float formats of an
    // enabled EXT_color_buffer_float) may be color attachments; GL 4.6 accepts more (RGB16F, snorm, ...).
    const origStatus = gl.checkFramebufferStatus.bind(gl);
    gl.checkFramebufferStatus = (fb) => {
      const st = origStatus(fb);
      if (fb.name === 0 || (st !== C.FRAMEBUFFER_COMPLETE && st !== C.FRAMEBUFFER_UNSUPPORTED)) return st;
      const all = [...fb.color, fb.depth, fb.stencil].filter(Boolean);
      for (const a of fb.color) {
        if (!a) continue;
        if (!this.colorRenderable(attachmentFormat(a))) return C.FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
      }
      for (const a of [...fb.color, fb.depth, fb.stencil]) if (a && !attachmentLevelOk(a)) return C.FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
      // WebGL: a cube map face is attachable only while the cube map is cube complete at that level (all faces
      // specified alike), as browsers implement it.
      for (const a of all) {
        const t = a.kind === 'texture' ? a.texture : null;
        if (!t || t.target !== C.TEXTURE_CUBE_MAP || t.immutable) continue;
        const faces = [0, 1, 2, 3, 4, 5].map((f) => t.cubeFaces?.get(a.level * 6 + f));
        const f0 = faces[0];
        if (faces.some((f) => !f || !f.width || f.width !== f0.width || f.height !== f0.height || f.internalFormat !== f0.internalFormat)) return C.FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
      }
      // WebGL 1.0 section 6.6: DEPTH_ATTACHMENT takes depth-only images, STENCIL_ATTACHMENT stencil-only ones and
      // DEPTH_STENCIL_ATTACHMENT depth-stencil ones; more than one of these points in use is UNSUPPORTED.
      const ds = this.attrs.webgl1 ? fb.webglDS : null;
      if (ds && Object.keys(ds).length) {
        if (Object.keys(ds).length > 1) return C.FRAMEBUFFER_UNSUPPORTED;
        const info = (x) => (x ? (x.kind === 'renderbuffer' ? x.renderbuffer.info : x.texture.info) : null);
        const di = info(fb.depth), si = info(fb.stencil);
        if (ds.depth && di && di.stencil) return C.FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
        if (ds.stencil && si && si.depth) return C.FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
        if (ds.depthStencil && di && !(di.depth && di.stencil)) return C.FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
      }
      // WebGL: attachments must all have the same size.
      const sizes = all.map(attachmentSize).filter(Boolean);
      if (sizes.some(([w, h]) => w !== sizes[0][0] || h !== sizes[0][1])) return 0x8CD9; // FRAMEBUFFER_INCOMPLETE_DIMENSIONS
      // WebGL 2.0: depth and stencil attachments must be the same image; an image may be attached to one color
      // attachment only.
      if (fb.depth && fb.stencil && !sameImage(fb.depth, fb.stencil)) return C.FRAMEBUFFER_UNSUPPORTED;
      const colors = fb.color.filter(Boolean);
      for (let i = 0; i < colors.length; i++) for (let j = i + 1; j < colors.length; j++) if (sameImage(colors[i], colors[j])) return C.FRAMEBUFFER_UNSUPPORTED;
      return st;
    };
    // WebGL shaders are ESSL (no #version: ESSL 1.00); WebGL limits identifiers to 256 (WebGL 1) or
    // 1024 (WebGL 2) characters and restricts some ESSL constructs (WebGL 2.0 sections 5.26, 5.27).
    this.maxNameLength = this.attrs.webgl1 ? 256 : 1024;
    // WebGL 2 blocks are std140 unless declared otherwise (shared / packed are not supported, WebGL 2.0 section 5.27).
    gl.glslCompileOptions = { defaultES: true, esExtensions: [], maxIdentifierLength: this.maxNameLength, hooks: webglShaderHooks(!!this.attrs.webgl1), defaultBlockLayout: 'std140' };
    // GLSL built-in constants must agree with the (reduced) limits this layer reports.
    for (const [name, pname, div] of [
      ['gl_MaxVertexAttribs', C.MAX_VERTEX_ATTRIBS],
      ['gl_MaxVertexUniformVectors', C.MAX_VERTEX_UNIFORM_VECTORS], ['gl_MaxFragmentUniformVectors', C.MAX_FRAGMENT_UNIFORM_VECTORS],
      ['gl_MaxVertexUniformComponents', C.MAX_VERTEX_UNIFORM_COMPONENTS], ['gl_MaxFragmentUniformComponents', C.MAX_FRAGMENT_UNIFORM_COMPONENTS],
      ['gl_MaxTextureImageUnits', C.MAX_TEXTURE_IMAGE_UNITS], ['gl_MaxVertexTextureImageUnits', C.MAX_VERTEX_TEXTURE_IMAGE_UNITS],
      ['gl_MaxCombinedTextureImageUnits', C.MAX_COMBINED_TEXTURE_IMAGE_UNITS], ['gl_MaxDrawBuffers', C.MAX_DRAW_BUFFERS],
      ['gl_MaxVaryingComponents', C.MAX_VARYING_COMPONENTS], ['gl_MaxVaryingVectors', C.MAX_VARYING_VECTORS],
      ['gl_MaxVertexOutputComponents', C.MAX_VERTEX_OUTPUT_COMPONENTS], ['gl_MaxFragmentInputComponents', C.MAX_FRAGMENT_INPUT_COMPONENTS],
      ['gl_MaxVertexOutputVectors', C.MAX_VERTEX_OUTPUT_COMPONENTS, 4], ['gl_MaxFragmentInputVectors', C.MAX_FRAGMENT_INPUT_COMPONENTS, 4],
      ['gl_MaxSamples', C.MAX_SAMPLES], ['gl_MaxTransformFeedbackInterleavedComponents', C.MAX_TRANSFORM_FEEDBACK_INTERLEAVED_COMPONENTS],
    ]) {
      // (Raw values: in WebGL 1 MAX_DRAW_BUFFERS is an enum of WEBGL_draw_buffers, not enabled yet.)
      const v = EXT_ENUMS_WEBGL1[pname] ? gl.glGetInteger(pname) : this.param(pname);
      if (typeof v === 'number') gl.glslConstantOverrides[name] = div ? Math.floor(v / div) : v;
    }
    // WebGL 1: gl_FragData has one element until WEBGL_draw_buffers is enabled (getExtension raises it).
    if (this.attrs.webgl1) gl.glslConstantOverrides.gl_MaxDrawBuffers = 1;
    // WebGL shaders see no desktop GL extension macros.
    gl.glslExtensionMacros = [];
  }
  /** WebGL accepts only its own enums: true if `v` is in `valid`, else INVALID_ENUM. */
  enumOk(fn, v, valid, what = 'pname') {
    if (valid.has(v)) return true;
    this.gl.error(C.INVALID_ENUM, `${fn}: invalid ${what} 0x${Number(v).toString(16)}`);
    return false;
  }
  /** Run internal GL calls without touching the application-visible GL error state. */
  quiet(fn) {
    const flags = [...this.gl.errorFlags];
    const seq = this.errSeq;
    try { return fn(); } finally { this.gl.errorFlags = flags; this.errSeq = seq; }
  }
  /** Run a GL call; returns [value, failed]. */
  failed(fn) {
    const seq = this.errSeq;
    const v = fn();
    return [v, this.errSeq !== seq];
  }

  // -- handles -------------------------------------------------------------------
  /**
   * Handle for a GL object name. Deleted objects keep their handle (queries on containers that still
   * reference them return the same WebGL object); `fresh` (create*) always makes a new handle.
   */
  handle(kind, name, extra, fresh = false) {
    if (!name && kind !== 'location') return null;
    const key = `${kind}:${name}`;
    let id = kind === 'location' || fresh ? undefined : this.byName.get(key);
    if (id === undefined) {
      id = nextHandleId++;
      this.byId.set(id, { kind, name, extra });
      if (kind !== 'location') this.byName.set(key, id);
    }
    return { __h: id, __t: TYPE_OF[kind] };
  }
  obj(h) {
    if (h === null || h === undefined) return null;
    return this.byId.get(h.__h) ?? null;
  }
  name(h) {
    return this.obj(h)?.name ?? 0;
  }
  drop(h) {
    const o = this.obj(h);
    if (o) o.deleted = true;
  }
  live(h) { const o = this.obj(h); return !!o && !o.deleted && !o.invalidated; }

  // -- context -------------------------------------------------------------------
  getContextAttributes() {
    const { webgl1, ...attrs } = this.attrs;
    void webgl1;
    return { ...attrs, powerPreference: 'default', failIfMajorPerformanceCaveat: false, desynchronized: false, xrCompatible: false };
  }
  isContextLost() { return false; }
  /** Frame presented: with preserveDrawingBuffer false the drawing buffer becomes cleared (ignoring scissor / masks). */
  composite() {
    if (!this.attrs.preserveDrawingBuffer) this.quiet(() => this.clearDrawingBuffer());
  }
  clearDrawingBuffer() {
    const gl = this.gl;
    const fb = gl.glGetInteger(C.DRAW_FRAMEBUFFER_BINDING);
    const scissor = gl.glIsEnabled(C.SCISSOR_TEST);
    // Per draw buffer color masks (OES_draw_buffers_indexed) survive the present-clear.
    const cms = Array.from({ length: 8 }, (_, i) => gl.glGetBooleani_v(C.COLOR_WRITEMASK, i));
    const cc = gl.glGetFloatv(C.COLOR_CLEAR_VALUE);
    const dm = gl.glGetBooleanv(C.DEPTH_WRITEMASK);
    const dc = gl.glGetFloatv(C.DEPTH_CLEAR_VALUE);
    const sm = gl.glGetInteger(C.STENCIL_WRITEMASK);
    const sc = gl.glGetInteger(C.STENCIL_CLEAR_VALUE);
    const db = gl.glGetInteger(C.DRAW_BUFFER0);
    const rd = gl.glIsEnabled(C.RASTERIZER_DISCARD);
    gl.glBindFramebuffer(C.DRAW_FRAMEBUFFER, 0);
    gl.glDrawBuffers(1, [C.BACK]);
    gl.glDisable(C.SCISSOR_TEST);
    gl.glDisable(C.RASTERIZER_DISCARD);
    gl.glColorMask(true, true, true, true);
    gl.glDepthMask(true);
    gl.glStencilMask(0xff);
    gl.glClearColor(0, 0, 0, 0);
    gl.glClearDepth(1);
    gl.glClearStencil(0);
    gl.glClear(C.COLOR_BUFFER_BIT | C.DEPTH_BUFFER_BIT | C.STENCIL_BUFFER_BIT);
    gl.glClearColor(cc[0], cc[1], cc[2], cc[3]);
    gl.glClearDepth(dc[0] ?? dc);
    gl.glClearStencil(sc);
    gl.glStencilMask(sm);
    gl.glDepthMask(!!(dm[0] ?? dm));
    cms.forEach((cm, i) => gl.glColorMaski(i, !!cm[0], !!cm[1], !!cm[2], !!cm[3]));
    if (rd) gl.glEnable(C.RASTERIZER_DISCARD);
    if (scissor) gl.glEnable(C.SCISSOR_TEST);
    gl.glDrawBuffers(1, [db]);
    gl.glBindFramebuffer(C.DRAW_FRAMEBUFFER, fb);
  }
  /** RGBA8 pixels of the drawing buffer (bottom row first), independent of the application's read / pack state. */
  async getCanvasPixels(w, h) {
    const gl = this.gl;
    const flags = [...gl.errorFlags];
    const seq = this.errSeq;
    const pack = [C.PACK_ALIGNMENT, C.PACK_ROW_LENGTH, C.PACK_SKIP_PIXELS, C.PACK_SKIP_ROWS].map((p) => [p, gl.glGetInteger(p)]);
    const pbo = gl.glGetInteger(C.PIXEL_PACK_BUFFER_BINDING);
    const rfb = gl.glGetInteger(C.READ_FRAMEBUFFER_BINDING);
    gl.glBindFramebuffer(C.READ_FRAMEBUFFER, 0);
    const rb = gl.glGetInteger(C.READ_BUFFER);
    for (const [p] of pack) gl.glPixelStorei(p, p === C.PACK_ALIGNMENT ? 1 : 0);
    gl.glBindBuffer(C.PIXEL_PACK_BUFFER, 0);
    gl.glReadBuffer(C.BACK);
    const out = new Uint8Array(w * h * 4);
    try {
      await gl.glReadPixels(0, 0, w, h, C.RGBA, C.UNSIGNED_BYTE, out);
    } finally {
      gl.glReadBuffer(rb);
      gl.glBindFramebuffer(C.READ_FRAMEBUFFER, rfb);
      gl.glBindBuffer(C.PIXEL_PACK_BUFFER, pbo);
      for (const [p, v] of pack) gl.glPixelStorei(p, v);
      gl.errorFlags = flags;
      this.errSeq = seq;
    }
    return out;
  }
  getSupportedExtensions() {
    return Object.entries(EXTENSIONS).filter(([, e]) => (!e.webgl2 || !this.attrs.webgl1) && (!e.webgl1 || this.attrs.webgl1)
      && (!e.feature || this.gl.hasFeature(e.feature))).map(([n]) => n);
  }
  /**
   * Enable an extension. Returns its description ({ __ext, consts, methods }); the proxy builds (and
   * caches) the extension object, whose methods call extCall.
   */
  getExtension(name) {
    // Extension names match case-insensitively.
    name = this.getSupportedExtensions().find((n) => n.toLowerCase() === String(name).toLowerCase());
    if (!name) return null;
    this.enabledExtensions.add(name);
    const e = EXTENSIONS[name];
    if (name === 'WEBGL_draw_buffers') this.gl.glslConstantOverrides.gl_MaxDrawBuffers = this.getParameter(0x8824);
    if (e.glsl) {
      const o = this.gl.glslCompileOptions;
      o.esExtensions = [...new Set([...(o.esExtensions ?? []), ...e.glsl])];
    }
    return { __ext: name, consts: e.consts ?? {}, methods: e.methods ?? [] };
  }
  /** True if `name` is enabled; otherwise records INVALID_ENUM (an enum of a disabled extension). */
  extEnabled(name, fn) {
    if (this.enabledExtensions.has(name)) return true;
    this.gl.error(C.INVALID_ENUM, `${fn}: enum requires ${name}`);
    return false;
  }
  /** Extension whose enabling makes `pname` a valid getParameter / capability enum (or undefined). */
  extOfEnum(pname) {
    if (pname >= 0x3000 && pname <= 0x3007) return 'WEBGL_clip_cull_distance';
    if (this.attrs.webgl1 && EXT_ENUMS_WEBGL1[pname]) return EXT_ENUMS_WEBGL1[pname];
    if (!this.attrs.webgl1 && (pname === 0x85B5 || pname === 0x8B8B)) return undefined; // core in WebGL 2
    return EXT_ENUMS[pname];
  }
  /** Extension object method call (from the proxy). */
  extCall(name, method, args) {
    const gl = this.gl;
    if (!this.enabledExtensions.has(name)) {
      // An old extension object remains callable after restoration. Creation
      // is infallible even before the extension is enabled again, but the
      // resulting object is invalidated and owns no backend resource.
      if (name === 'OES_vertex_array_object' && method === 'createVertexArrayOES') {
        const h = this.handle('vao', -1, undefined, true);
        this.obj(h).invalidated = true;
        return h;
      }
      return undefined;
    }
    if (name === 'OES_draw_buffers_indexed') {
      const index = /^(enable|disable|isEnabled)/.test(method) ? args[1] : args[0];
      if (index < 0 || index >= gl.glGetInteger(C.MAX_DRAW_BUFFERS)) {
        gl.error(C.INVALID_VALUE, `${method}: invalid draw buffer index`);
        return method === 'isEnablediOES' ? false : undefined;
      }
    }
    // WebGL objects of another context: INVALID_OPERATION (handle ids are unique across contexts).
    if (/VertexArrayOES$/.test(method) && method !== 'createVertexArrayOES' && args[0] && typeof args[0] === 'object' && (!this.byId.has(args[0].__h) || this.obj(args[0])?.invalidated)) {
      // (isVertexArrayOES: false, without an error.)
      if (method === 'isVertexArrayOES') return false;
      gl.error(C.INVALID_OPERATION, `${method}: object of another context`);
      return undefined;
    }
    switch (method) {
      case 'drawArraysInstancedANGLE': return this.instancedOk(method, args[3]) ? this.drawArraysInstanced(...args) : undefined;
      case 'drawElementsInstancedANGLE': return this.instancedOk(method, args[4]) ? this.drawElementsInstanced(...args) : undefined;
      case 'vertexAttribDivisorANGLE': return this.vertexAttribDivisor(args[0], args[1]);
      case 'createVertexArrayOES': return this.createVertexArray();
      case 'deleteVertexArrayOES': return this.deleteVertexArray(args[0]);
      case 'isVertexArrayOES': return this.isVertexArray(args[0]);
      case 'bindVertexArrayOES': return this.bindVertexArray(args[0]);
      case 'drawBuffersWEBGL': return this.drawBuffers(args[0]);
      case 'provokingVertexWEBGL': return gl.glProvokingVertex(args[0]);
      case 'enableiOES': return gl.glEnablei(args[0], args[1]);
      case 'disableiOES': return gl.glDisablei(args[0], args[1]);
      case 'isEnablediOES': return gl.glIsEnabledi(args[0], args[1]);
      case 'blendEquationiOES': if (this.enumOk('blendEquationiOES', args[1], this.blendModes(), 'mode')) gl.glBlendEquationi(args[0], args[1]); return undefined;
      case 'blendEquationSeparateiOES': return gl.glBlendEquationSeparatei(args[0], args[1], args[2]);
      case 'blendFunciOES': if (this.blendFactorsOk('blendFunciOES', args.slice(1))) gl.glBlendFunci(args[0], args[1], args[2]); return undefined;
      case 'blendFuncSeparateiOES': if (this.blendFactorsOk('blendFuncSeparateiOES', args.slice(1))) gl.glBlendFuncSeparatei(args[0], args[1], args[2], args[3], args[4]); return undefined;
      case 'colorMaskiOES': return gl.glColorMaski(args[0], !!args[1], !!args[2], !!args[3], !!args[4]);
    }
    throw new Error(`extension method not implemented: ${name}.${method}`);
  }
  /**
   * ANGLE_instanced_arrays: an instanced draw needs an enabled vertex attribute array with divisor 0 bound to an active
   * attribute of the program (INVALID_OPERATION), and the instanced arrays must hold the attributes of every instance
   * (WebGL 1 out-of-range vertex fetches are INVALID_OPERATION).
   */
  instancedOk(fn, primcount) {
    const gl = this.gl;
    const vao = gl.currentVertexArray;
    const attribs = vao?.attribs ?? [];
    const divisor = (a) => vao.bindings?.[a.binding]?.divisor ?? 0;
    const prog = gl.currentProgram;
    const layout = prog?.linkStatus ? prog.layout : null;
    const active = new Set();
    for (const a of layout?.attributes ?? []) {
      if (a.location < 0 || a.name.startsWith('gl_')) continue;
      for (let l = a.location; l < a.location + attribLocations(a.type) * (a.size || 1); l++) active.add(l);
    }
    const isActive = (i) => !layout || active.has(i);
    if (!attribs.some((a, i) => a.enabled && !divisor(a) && isActive(i))) {
      gl.error(C.INVALID_OPERATION, `${fn}: every enabled attribute has a non-zero divisor`);
      return false;
    }
    if (primcount > 0) {
      const typeBytes = { [C.BYTE]: 1, [C.UNSIGNED_BYTE]: 1, [C.SHORT]: 2, [C.UNSIGNED_SHORT]: 2, [C.HALF_FLOAT]: 2, [0x8D61]: 2 };
      for (let i = 0; i < attribs.length; i++) {
        const a = attribs[i], d = divisor(a);
        if (!a.enabled || !d || !isActive(i)) continue;
        const b = vao.bindings[a.binding];
        if (!b?.buffer) continue;
        const elem = (typeBytes[a.type] ?? 4) * (a.size || 4);
        const last = (Math.ceil(primcount / d) - 1) * (b.stride || elem) + b.offset + a.relativeOffset + elem;
        if (last > b.buffer.size) {
          gl.error(C.INVALID_OPERATION, `${fn}: instanced attribute ${i} reads past the end of its buffer`);
          return false;
        }
      }
    }
    return true;
  }
  /**
   * SRC1 blend factors need WEBGL_blend_func_extended; WebGL (section 6.13) forbids combining a constant
   * color factor with a constant alpha factor for source and destination (factors: src, dst, ...).
   */
  blendFactorsOk(fn, factors) {
    // ES 2.0: SRC_ALPHA_SATURATE is a source factor only (WebGL 2 / ES 3.0 accept it as a destination factor).
    if (this.attrs.webgl1 && factors.some((f, i) => i % 2 === 1 && f === C.SRC_ALPHA_SATURATE)) {
      this.gl.error(C.INVALID_ENUM, `${fn}: SRC_ALPHA_SATURATE is not a destination factor`);
      return false;
    }
    if (factors.some((f) => SRC1_FACTORS.has(f)) && !this.extEnabled('WEBGL_blend_func_extended', fn)) return false;
    const color = (f) => f === C.CONSTANT_COLOR || f === C.ONE_MINUS_CONSTANT_COLOR;
    const alpha = (f) => f === C.CONSTANT_ALPHA || f === C.ONE_MINUS_CONSTANT_ALPHA;
    const [src, dst] = factors;
    if ((color(src) && alpha(dst)) || (alpha(src) && color(dst))) {
      this.gl.error(C.INVALID_OPERATION, `${fn}: constant color and constant alpha factors cannot be combined`);
      return false;
    }
    return true;
  }
  getError() {
    const e = this.pendingError;
    if (e) {
      this.pendingError = 0;
      return e;
    }
    return this.gl.glGetError();
  }
  async finish() { await this.gl.glFinish(); }
  flush() { this.gl.glFlush(); }

  // -- state -------------------------------------------------------------------
  capOk(fn, cap) {
    const x = this.extOfEnum(cap);
    if (x && EXT_CAPS.has(cap)) return this.extEnabled(x, fn);
    return this.enumOk(fn, cap, this.attrs.webgl1 ? WEBGL1_CAPS : WEBGL2_CAPS, 'capability');
  }
  enable(cap) { if (this.capOk('enable', cap)) this.gl.glEnable(cap); }
  disable(cap) { if (this.capOk('disable', cap)) this.gl.glDisable(cap); }
  isEnabled(cap) { return this.capOk('isEnabled', cap) ? this.gl.glIsEnabled(cap) : false; }
  pixelStorei(pname, param) {
    if (!this.enumOk('pixelStorei', pname, this.attrs.webgl1 ? WEBGL1_PIXEL_STORE : WEBGL2_PIXEL_STORE)) return;
    if (pname === 0x9240) { this.unpackFlipY = !!param; return; }
    if (pname === 0x9241) { this.unpackPremultiply = !!param; return; }
    if (pname === 0x9243) {
      if (param !== 0 && param !== 0x9244) return this.gl.error(C.INVALID_ENUM, 'pixelStorei: invalid UNPACK_COLORSPACE_CONVERSION_WEBGL');
      this.colorspaceConversion = param;
      return;
    }
    this.gl.glPixelStorei(pname, Number(param));
  }
  getParameter(pname) {
    // Enabled extensions add pnames (anisotropy, provoking vertex, clip distances, ...).
    const ext = this.extOfEnum(pname) !== undefined; // checked (enabled or INVALID_ENUM) by param()
    if (!ext && (!this.constants.has(pname) || NOT_GET_PARAMETER.has(pname))) {
      this.gl.error(C.INVALID_ENUM, `getParameter: invalid pname 0x${Number(pname).toString(16)}`);
      return null;
    }
    // The implementation read format / type of an incomplete read framebuffer: INVALID_OPERATION (WebGL §5.14.12).
    if ((pname === 0x8B9A || pname === 0x8B9B) && this.gl.glCheckFramebufferStatus(C.READ_FRAMEBUFFER) !== C.FRAMEBUFFER_COMPLETE) {
      this.gl.error(C.INVALID_OPERATION, 'getParameter: the read framebuffer is incomplete');
      return null;
    }
    return this.param(pname);
  }
  /** getParameter without WebGL enum validation. */
  param(pname) {
    const gl = this.gl;
    const ext = this.extOfEnum(pname);
    if (ext && !this.extEnabled(ext, 'getParameter')) return null;
    if (pname >= 0x3000 && pname <= 0x3007) return gl.glIsEnabled(pname);
    switch (pname) {
      case 0x9245: return 'twilight'; // UNMASKED_VENDOR_WEBGL
      case 0x9246: return 'twilight (WebGPU)'; // UNMASKED_RENDERER_WEBGL
      case 0x8E5B: return -0.5; // MIN_FRAGMENT_INTERPOLATION_OFFSET_OES
      case 0x8E5C: return 0.5 - 1 / 16; // MAX_FRAGMENT_INTERPOLATION_OFFSET_OES
      case 0x8E5D: return 4; // FRAGMENT_INTERPOLATION_OFFSET_BITS_OES
      case 0x82F9: case 0x82FA: return 0; // MAX_CULL_DISTANCES / MAX_COMBINED_CLIP_AND_CULL_DISTANCES (no cull distances)
      case C.VENDOR: return 'twilight';
      case C.RENDERER: return 'twilight (WebGPU)';
      case C.VERSION: return this.attrs.webgl1 ? 'WebGL 1.0 (twilight OpenGL 4.6 on WebGPU)' : 'WebGL 2.0 (twilight OpenGL 4.6 on WebGPU)';
      case C.SHADING_LANGUAGE_VERSION: return this.attrs.webgl1 ? 'WebGL GLSL ES 1.0 (twilight)' : 'WebGL GLSL ES 3.00 (twilight)';
      case 0x9240: return this.unpackFlipY;
      case 0x9241: return this.unpackPremultiply;
      case 0x9243: return this.colorspaceConversion ?? 0x9244;
      case 0x9247: return 0;
      case 0x0D52: case 0x0D53: case 0x0D54: case 0x0D55: case 0x0D56: case 0x0D57: return this.bits(pname);
      case 0x8DFA: return true;
      case 0x8192: return gl.hints?.get?.(0x8192) ?? C.DONT_CARE;
      case C.ARRAY_BUFFER_BINDING: case C.ELEMENT_ARRAY_BUFFER_BINDING: case C.UNIFORM_BUFFER_BINDING: case C.COPY_READ_BUFFER_BINDING:
      case C.COPY_WRITE_BUFFER_BINDING: case C.PIXEL_PACK_BUFFER_BINDING: case C.PIXEL_UNPACK_BUFFER_BINDING: case C.TRANSFORM_FEEDBACK_BUFFER_BINDING:
        return this.handle('buffer', gl.glGetInteger(pname));
      case C.TEXTURE_BINDING_2D: case C.TEXTURE_BINDING_3D: case C.TEXTURE_BINDING_CUBE_MAP: case C.TEXTURE_BINDING_2D_ARRAY:
        return this.handle('texture', gl.glGetInteger(pname));
      case C.DRAW_FRAMEBUFFER_BINDING: case C.READ_FRAMEBUFFER_BINDING: return this.handle('framebuffer', gl.glGetInteger(pname));
      case C.RENDERBUFFER_BINDING: return this.handle('renderbuffer', gl.glGetInteger(pname));
      case C.CURRENT_PROGRAM: return this.handle('program', gl.glGetInteger(pname));
      case C.VERTEX_ARRAY_BINDING: return this.handle('vao', gl.glGetInteger(pname));
      case C.SAMPLER_BINDING: return this.handle('sampler', gl.glGetInteger(pname));
      case C.TRANSFORM_FEEDBACK_BINDING: return this.handle('xfb', gl.glGetInteger(pname));
      case C.VIEWPORT: case C.SCISSOR_BOX: case C.MAX_VIEWPORT_DIMS: return new Int32Array(gl.glGetIntegerv(pname));
      case C.COLOR_CLEAR_VALUE: case C.BLEND_COLOR: case C.DEPTH_RANGE: case C.ALIASED_LINE_WIDTH_RANGE: case 0x846D:
        return new Float32Array(pname === C.ALIASED_LINE_WIDTH_RANGE ? [1, 1] : pname === 0x846D ? [1, 256] : gl.glGetFloatv(pname));
      case C.COLOR_WRITEMASK: return gl.glGetBooleanv(pname);
      case C.DEPTH_WRITEMASK: case C.SAMPLE_COVERAGE_INVERT: case C.UNPACK_SWAP_BYTES: case C.PACK_SWAP_BYTES:
      case C.TRANSFORM_FEEDBACK_ACTIVE: case C.TRANSFORM_FEEDBACK_PAUSED:
        return !!gl.glGetInteger(pname);
      case C.COMPRESSED_TEXTURE_FORMATS: return new Uint32Array([...this.enabledExtensions].flatMap((n) => EXTENSIONS[n].formats ?? []));
      case C.SAMPLE_COVERAGE_VALUE: case C.DEPTH_CLEAR_VALUE: case C.LINE_WIDTH: case C.POLYGON_OFFSET_FACTOR: case C.POLYGON_OFFSET_UNITS:
      case C.MAX_TEXTURE_LOD_BIAS:
        return gl.glGetFloatv(pname);
      case C.MAX_SAMPLES: return WEBGL_MAX_SAMPLES;
      case C.MAX_SERVER_WAIT_TIMEOUT: return 0;
      case C.MAX_ELEMENT_INDEX: return 0xffffffff;
      case C.MAX_FRAGMENT_UNIFORM_COMPONENTS: case C.MAX_VERTEX_UNIFORM_COMPONENTS: return 4096;
      case C.MAX_FRAGMENT_UNIFORM_VECTORS: case C.MAX_VERTEX_UNIFORM_VECTORS: return 1024;
      case C.MAX_UNIFORM_BLOCK_SIZE: return 16384;
      case C.MAX_VARYING_COMPONENTS: return 60;
      case C.MAX_VARYING_VECTORS: return 15;
      case C.MAX_VERTEX_OUTPUT_COMPONENTS: return 64;
      case C.MAX_FRAGMENT_INPUT_COMPONENTS: return 60;
      case C.MAX_TRANSFORM_FEEDBACK_INTERLEAVED_COMPONENTS: return 64;
      case C.MAX_TRANSFORM_FEEDBACK_SEPARATE_COMPONENTS: return 4;
      case C.MAX_TRANSFORM_FEEDBACK_SEPARATE_ATTRIBS: return 4;
      case C.MAX_COMBINED_UNIFORM_BLOCKS: return 24;
      case C.MAX_VERTEX_UNIFORM_BLOCKS: case C.MAX_FRAGMENT_UNIFORM_BLOCKS: return 12;
      case C.MAX_TEXTURE_IMAGE_UNITS: case C.MAX_VERTEX_TEXTURE_IMAGE_UNITS: return 16;
      case C.MAX_COMBINED_VERTEX_UNIFORM_COMPONENTS: case C.MAX_COMBINED_FRAGMENT_UNIFORM_COMPONENTS: return 4096 + 12 * 4096;
    }
    const [v, bad] = this.failed(() => gl.glGetIntegerv(pname));
    if (bad) return null;
    // Capabilities report booleans.
    if ([C.BLEND, C.CULL_FACE, C.DEPTH_TEST, C.DITHER, C.POLYGON_OFFSET_FILL, C.SAMPLE_ALPHA_TO_COVERAGE, C.SAMPLE_COVERAGE, C.SCISSOR_TEST,
      C.STENCIL_TEST, C.RASTERIZER_DISCARD, C.PRIMITIVE_RESTART_FIXED_INDEX].includes(pname)) return !!v;
    return v;
  }
  /** RED_BITS ... STENCIL_BITS of the current draw framebuffer. */
  bits(pname) {
    const gl = this.gl;
    const fb = gl.glGetInteger(C.DRAW_FRAMEBUFFER_BINDING);
    const map = { 0x0D52: C.FRAMEBUFFER_ATTACHMENT_RED_SIZE, 0x0D53: C.FRAMEBUFFER_ATTACHMENT_GREEN_SIZE, 0x0D54: C.FRAMEBUFFER_ATTACHMENT_BLUE_SIZE,
      0x0D55: C.FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE, 0x0D56: C.FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE, 0x0D57: C.FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE };
    let att;
    if (pname === 0x0D56) att = fb ? C.DEPTH_ATTACHMENT : C.DEPTH;
    else if (pname === 0x0D57) att = fb ? C.STENCIL_ATTACHMENT : C.STENCIL;
    else att = fb ? C.COLOR_ATTACHMENT0 : C.BACK;
    return this.quiet(() => {
      if (gl.glGetFramebufferAttachmentParameteriv(C.DRAW_FRAMEBUFFER, att, C.FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE) === C.NONE) return 0;
      return gl.glGetFramebufferAttachmentParameteriv(C.DRAW_FRAMEBUFFER, att, map[pname]);
    });
  }

  getIndexedParameter(target, index) {
    const gl = this.gl;
    const ok = [C.UNIFORM_BUFFER_BINDING, C.UNIFORM_BUFFER_START, C.UNIFORM_BUFFER_SIZE, C.TRANSFORM_FEEDBACK_BUFFER_BINDING,
      C.TRANSFORM_FEEDBACK_BUFFER_START, C.TRANSFORM_FEEDBACK_BUFFER_SIZE].includes(target);
    const indexedBlend = [C.BLEND_EQUATION_RGB, C.BLEND_EQUATION_ALPHA, C.BLEND_SRC_RGB, C.BLEND_SRC_ALPHA, C.BLEND_DST_RGB,
      C.BLEND_DST_ALPHA, C.COLOR_WRITEMASK].includes(target);
    if (indexedBlend && this.enabledExtensions.has('OES_draw_buffers_indexed')) {
      if (index < 0 || index >= gl.glGetInteger(C.MAX_DRAW_BUFFERS)) { gl.error(C.INVALID_VALUE, 'getIndexedParameter: invalid index'); return null; }
      if (target === C.COLOR_WRITEMASK) return Array.from(gl.glGetBooleani_v(target, index), (x) => !!x);
      return gl.glGetIntegeri_v(target, index);
    }
    if (!ok) { gl.error(C.INVALID_ENUM, 'getIndexedParameter: invalid target'); return null; }
    if (target === C.TRANSFORM_FEEDBACK_BUFFER_BINDING || target === C.UNIFORM_BUFFER_BINDING) return this.handle('buffer', gl.glGetIntegeri_v(target, index));
    return gl.glGetIntegeri_v(target, index);
  }
  viewport(x, y, w, h) { this.gl.glViewport(x, y, w, h); }
  scissor(x, y, w, h) { this.gl.glScissor(x, y, w, h); }
  clearColor(r, g, b, a) { this.gl.glClearColor(r, g, b, a); }
  clearDepth(d) { this.gl.glClearDepth(d); }
  clearStencil(s) { this.gl.glClearStencil(s); }
  clear(mask) {
    const gl = this.gl;
    // WebGL 2.0: clear() of an integer color buffer is INVALID_OPERATION.
    if (mask & C.COLOR_BUFFER_BIT) {
      const fb = gl.drawFramebuffer;
      for (let i = 0; i < fb.drawBuffers.length; i++) {
        const k = this.drawBufferKind(fb, i);
        if (k && k !== 'float') return gl.error(C.INVALID_OPERATION, 'clear: an enabled draw buffer has an integer format');
      }
    }
    gl.glClear(mask);
  }
  colorMask(r, g, b, a) { this.gl.glColorMask(!!r, !!g, !!b, !!a); }
  depthMask(f) { this.gl.glDepthMask(!!f); }
  depthFunc(f) { this.gl.glDepthFunc(f); }
  depthRange(n, f) {
    if (n > f) { this.gl.error?.(C.INVALID_OPERATION, 'depthRange'); return; }
    this.gl.glDepthRange(n, f);
  }
  stencilFunc(f, r, m) { this.gl.glStencilFunc(f, r, m); }
  stencilFuncSeparate(face, f, r, m) { this.gl.glStencilFuncSeparate(face, f, r, m); }
  stencilMask(m) { this.gl.glStencilMask(m); }
  stencilMaskSeparate(face, m) { this.gl.glStencilMaskSeparate(face, m); }
  stencilOp(a, b, c) { this.gl.glStencilOp(a, b, c); }
  stencilOpSeparate(face, a, b, c) { this.gl.glStencilOpSeparate(face, a, b, c); }
  // (WebIDL GLclampf: unrestricted float, ToNumber; NaN blends as 0 here.)
  blendColor(r, g, b, a) {
    let v = [r, g, b, a].map((x) => Number(x) || 0);
    // WebGL 1.0: clamped to [0, 1] unless a float color buffer extension is enabled.
    if (this.attrs.webgl1 && !this.enabledExtensions.has('EXT_color_buffer_half_float') && !this.enabledExtensions.has('WEBGL_color_buffer_float')) {
      v = v.map((x) => Math.min(1, Math.max(0, x)));
    }
    this.gl.glBlendColor(...v);
  }
  blendModes() {
    if (!this.attrs.webgl1) return WEBGL2_BLEND_EQUATIONS;
    // EXT_blend_minmax adds MIN / MAX to WebGL 1.
    return this.enabledExtensions.has('EXT_blend_minmax') ? new Set([...WEBGL1_BLEND_EQUATIONS, C.MIN, C.MAX]) : WEBGL1_BLEND_EQUATIONS;
  }
  blendEquation(m) { if (this.enumOk('blendEquation', m, this.blendModes(), 'mode')) this.gl.glBlendEquation(m); }
  blendEquationSeparate(a, b) {
    if (this.enumOk('blendEquationSeparate', a, this.blendModes(), 'mode') && this.enumOk('blendEquationSeparate', b, this.blendModes(), 'mode')) this.gl.glBlendEquationSeparate(a, b);
  }
  blendFunc(s, d) { if (this.blendFactorsOk('blendFunc', [s, d])) this.gl.glBlendFunc(s, d); }
  blendFuncSeparate(a, b, c, d) { if (this.blendFactorsOk('blendFuncSeparate', [a, b, c, d])) this.gl.glBlendFuncSeparate(a, b, c, d); }
  cullFace(m) { this.gl.glCullFace(m); }
  frontFace(m) { this.gl.glFrontFace(m); }
  lineWidth(w) {
    if (!(Number(w) > 0)) return this.gl.error(C.INVALID_VALUE, 'lineWidth: width must be positive');
    this.gl.glLineWidth(w);
  }
  polygonOffset(f, u) { this.gl.glPolygonOffset(f, u); }
  sampleCoverage(v, inv) { this.gl.glSampleCoverage(v, !!inv); }
  hint(t, m) {
    const derivHint = !this.attrs.webgl1 || this.enabledExtensions.has('OES_standard_derivatives');
    if (!this.enumOk('hint', t, new Set(derivHint ? [0x8192, C.FRAGMENT_SHADER_DERIVATIVE_HINT] : [0x8192]), 'target')) return;
    // GENERATE_MIPMAP_HINT is not a GL 4.6 core hint: kept here.
    if (t !== 0x8192) return this.gl.glHint(t, m);
    if (this.enumOk('hint', m, new Set([C.FASTEST, C.NICEST, C.DONT_CARE]), 'mode')) this.gl.hints.set(t, m);
  }

  // -- buffers -------------------------------------------------------------------
  createBuffer() { return this.handle('buffer', this.gl.glGenBuffers(1)[0], undefined, true); }
  deleteBuffer(h) { if (h) { this.gl.glDeleteBuffers(1, [this.name(h)]); this.drop(h); } }
  isBuffer(h) { return this.live(h) && this.gl.glIsBuffer(this.name(h)); }
  /**
   * WebGL 2.0 §5.1: a buffer gets the "element array" or "other data" WebGL buffer type on its first
   * binding (COPY_READ/COPY_WRITE give an untyped buffer "other data" but accept both types) and can
   * never be bound to a binding point of the other type. True after generating INVALID_OPERATION.
   */
  bufferTypeConflict(fn, target, h) {
    const o = this.obj(h);
    if (!o || !BUFFER_TARGETS.has(target)) return false;
    if (o.deleted) { this.gl.error(C.INVALID_OPERATION, `${fn}: buffer was deleted`); return true; }
    const copy = target === C.COPY_READ_BUFFER || target === C.COPY_WRITE_BUFFER;
    const want = target === C.ELEMENT_ARRAY_BUFFER ? 'element' : 'other';
    if (o.bufType && !copy && o.bufType !== want) {
      this.gl.error(C.INVALID_OPERATION, `${fn}: an ${o.bufType === 'element' ? 'element array' : 'other data'} buffer cannot be bound to this target`);
      return true;
    }
    return false;
  }
  setBufferType(target, h, failed) {
    const o = this.obj(h);
    if (o && !failed && !o.bufType) o.bufType = target === C.ELEMENT_ARRAY_BUFFER ? 'element' : 'other';
  }
  bindBuffer(t, h) {
    if (this.bufferTypeConflict('bindBuffer', t, h)) return;
    this.setBufferType(t, h, this.failed(() => this.gl.glBindBuffer(t, this.name(h)))[1]);
  }
  bindBufferBase(t, i, h) {
    if (this.bufferTypeConflict('bindBufferBase', t, h) || this.xfbBindingLocked('bindBufferBase', t)) return;
    this.setBufferType(t, h, this.failed(() => this.gl.glBindBufferBase(t, i, this.name(h)))[1]);
  }
  bindBufferRange(t, i, h, o, s) {
    if (this.bufferTypeConflict('bindBufferRange', t, h) || this.xfbBindingLocked('bindBufferRange', t)) return;
    this.setBufferType(t, h, this.failed(() => this.gl.glBindBufferRange(t, i, this.name(h), o, s))[1]);
  }
  /** Source bytes of bufferData/bufferSubData (srcOffset/length in elements); null after INVALID_VALUE. */
  srcBytes(fn, a, srcOffset = 0, length = 0) {
    if (!ArrayBuffer.isView(a)) return viewBytes(a); // ArrayBuffer: the WebGL 1 overload (no offset/length)
    const el = a.BYTES_PER_ELEMENT ?? 1;
    const n = a.BYTES_PER_ELEMENT ? a.length : a.byteLength;
    srcOffset = sourceOffset(srcOffset); length >>>= 0;
    if (srcOffset > n || (length && srcOffset + length > n)) { this.gl.error(C.INVALID_VALUE, `${fn}: srcOffset + length exceeds the source size`); return null; }
    return viewBytes(a, srcOffset, length || n - srcOffset, el);
  }
  bufferData(target, a, usage, srcOffset, length) {
    if (this.attrs.webgl1 && !this.enumOk('bufferData', usage, WEBGL1_USAGES, 'usage')) return;
    if (a === null || a === undefined) return this.gl.error(C.INVALID_VALUE, 'bufferData: data is null');
    if (!this.attrs.webgl1 && this.xfbTargetConflict('bufferData', target)) return;
    // WebIDL overload resolution: anything but a BufferSource is converted to the GLsizeiptr size.
    if (!(a instanceof ArrayBuffer) && !ArrayBuffer.isView(a)) return this.gl.glBufferData(target, Math.trunc(Number(a)) || 0, null, usage);
    const bytes = this.srcBytes('bufferData', a, srcOffset, length);
    if (bytes) this.gl.glBufferData(target, bytes.byteLength, bytes, usage);
  }
  bufferSubData(target, off, src, srcOffset, length) {
    const bytes = this.srcBytes('bufferSubData', src, srcOffset, length);
    if (bytes && !this.attrs.webgl1 && this.xfbTargetConflict('bufferSubData', target)) return;
    if (bytes) this.gl.glBufferSubData(target, off, bytes.byteLength, bytes);
  }
  /** Buffer handle bound to a buffer target (indexed targets: the generic binding). */
  boundBuffer(target) {
    const pname = BUFFER_TARGET_BINDING[target];
    return pname ? this.obj(this.handle('buffer', this.gl.glGetInteger(pname))) : null;
  }
  copyBufferSubData(a, b, c, d, e) {
    const src = this.boundBuffer(a), dst = this.boundBuffer(b);
    if (src?.bufType && dst?.bufType && src.bufType !== dst.bufType) {
      return this.gl.error(C.INVALID_OPERATION, 'copyBufferSubData: cannot copy between element array and other data buffers');
    }
    if (this.xfbTargetConflict('copyBufferSubData', a) || this.xfbTargetConflict('copyBufferSubData', b)) return;
    this.gl.glCopyBufferSubData(a, b, c, d, e);
  }
  // -- transform feedback buffer rules (WebGL 2.0 section 5.1 / ES 3.0 section 2.15) ----------------------
  /** The bound transform feedback object (library state). */
  get boundXfb() { return this.gl.currentTransformFeedback ?? this.gl.defaultTransformFeedback; }
  /** ES 3.0: the indexed TRANSFORM_FEEDBACK_BUFFER bindings cannot change while transform feedback is active. */
  xfbBindingLocked(fn, target) {
    if (target !== C.TRANSFORM_FEEDBACK_BUFFER || !this.boundXfb.active) return false;
    this.gl.error(C.INVALID_OPERATION, `${fn}: transform feedback buffer bindings cannot change while transform feedback is active`);
    return true;
  }
  /** Whether a library buffer is bound to a non-transform-feedback binding point (generic or indexed). */
  boundAsNonXfb(buf) {
    const gl = this.gl;
    for (const t of [C.ARRAY_BUFFER, C.COPY_READ_BUFFER, C.COPY_WRITE_BUFFER, C.PIXEL_PACK_BUFFER, C.PIXEL_UNPACK_BUFFER, C.UNIFORM_BUFFER]) {
      if (gl.bufferBindings.get(t) === buf) return true;
    }
    return gl.currentVertexArray?.elementBuffer === buf || gl.uniformBufferBindings.some((b) => b?.buffer === buf);
  }
  /**
   * WebGL 2.0 section 5.1: a buffer bound to the bound transform feedback object and also to another
   * binding point, or bound to any active transform feedback object, cannot be read or written by
   * buffer / pixel transfer calls (INVALID_OPERATION).
   */
  xfbBufferConflict(fn, buf) {
    if (!buf) return false;
    const gl = this.gl;
    const inBound = this.boundXfb.bindings.some((b) => b.buffer === buf);
    const inActive = [gl.defaultTransformFeedback, ...gl.transformFeedbacks.values()].some((x) => x.active && x.bindings.some((b) => b.buffer === buf));
    if (!(inBound && this.boundAsNonXfb(buf)) && !inActive) return false;
    gl.error(C.INVALID_OPERATION, `${fn}: the buffer is bound for transform feedback and to another binding point`);
    return true;
  }
  /** xfbBufferConflict for the buffer bound to a target. */
  xfbTargetConflict(fn, target) { return this.xfbBufferConflict(fn, this.gl.bufferBindings.get(target) ?? null); }
  /** ES 3.0: beginTransformFeedback fails when one buffer is bound to several transform feedback binding points. */
  beginTransformFeedback(m) {
    const bufs = this.boundXfb.active ? [] : this.boundXfb.bindings.map((b) => b.buffer).filter(Boolean);
    if (new Set(bufs).size !== bufs.length) return this.gl.error(C.INVALID_OPERATION, 'beginTransformFeedback: a buffer is bound to several transform feedback binding points');
    this.gl.glBeginTransformFeedback(m);
  }
  /**
   * Draw-time transform feedback rules: a transform feedback buffer may not be a vertex attribute or
   * uniform buffer source of the draw, nor (while capturing) bound anywhere else; the draw mode must be
   * the capture mode; and (ES 3.0 section 2.15.2) the buffers need room for all captured vertices.
   */
  xfbDrawOk(fn, mode, count, instances) {
    const gl = this.gl;
    const x = this.boundXfb;
    const capturing = x.active && !x.paused;
    const fail = (msg) => { gl.error(C.INVALID_OPERATION, `${fn}: ${msg}`); return false; };
    const xbufs = new Set(x.bindings.map((b) => b.buffer).filter(Boolean));
    if (!xbufs.size) return true;
    const vao = gl.currentVertexArray;
    for (const a of vao.attribs) {
      const b = a.enabled ? vao.bindings[a.binding]?.buffer : null;
      if (b && xbufs.has(b)) return fail('a transform feedback buffer is also a vertex attribute source');
    }
    const prog = gl.currentProgram;
    const layout = prog?.linkStatus ? prog.layout : null;
    if (layout) {
      for (let i = 0; i < layout.uniformBlocks.length; i++) {
        const b = gl.uniformBufferBindings[prog.uboBindings[i] ?? layout.uniformBlocks[i].binding]?.buffer;
        if (b && xbufs.has(b)) return fail('a transform feedback buffer is also a uniform buffer source');
      }
    }
    if (!capturing) return true;
    for (const b of xbufs) if (this.boundAsNonXfb(b)) return fail('a transform feedback buffer is also bound to another binding point');
    if (mode === undefined) return true;
    if (mode !== x.primitiveMode) return fail('draw mode does not match the transform feedback primitive mode');
    const xfb = prog?.xfb;
    if (!xfb) return true;
    const per = mode === C.TRIANGLES ? 3 : mode === C.LINES ? 2 : 1;
    const verts = Math.floor(Math.max(0, count) / per) * per * Math.max(0, instances);
    for (let i = 0; i < xfb.strides.length; i++) {
      const bd = x.bindings[i];
      if (!bd?.buffer) continue; // (the library reports a missing buffer)
      const end = bd.buffer.size - bd.offset;
      const size = bd.size < 0 ? end : Math.min(bd.size, end);
      if (verts * xfb.strides[i] > size - (x.written[i] ?? 0)) return fail(`transform feedback buffer ${i} is too small for the captured vertices`);
    }
    return true;
  }
  /** Commit transform-feedback byte accounting after all draw validation has passed. */
  xfbDrawCommit(count, instances) {
    if (!this.gl.rustEngine) return;
    const x = this.boundXfb;
    if (!(x.active && !x.paused)) return;
    const prog = this.gl.currentProgram;
    const strides = prog?.xfb?.strides;
    if (!strides) return;
    const per = x.primitiveMode === C.TRIANGLES ? 3 : x.primitiveMode === C.LINES ? 2 : 1;
    const verts = Math.floor(Math.max(0, count) / per) * per * Math.max(0, instances);
    for (let i = 0; i < strides.length; i++) x.written[i] = (x.written[i] ?? 0) + verts * strides[i];
  }
  async getBufferSubData(target, srcByteOffset, dst, dstOffset = 0, length = 0) {
    if (!ArrayBuffer.isView(dst)) throw new TypeError('getBufferSubData: dstBuffer is not an ArrayBufferView');
    const el = dst.BYTES_PER_ELEMENT ?? 1;
    const n = dst.BYTES_PER_ELEMENT ? dst.length : dst.byteLength;
    dstOffset = sourceOffset(dstOffset); length >>>= 0;
    if (dstOffset > n || (length && dstOffset + length > n)) { this.gl.error(C.INVALID_VALUE, 'getBufferSubData: dstOffset + length exceeds the destination size'); return undefined; }
    if (this.xfbTargetConflict('getBufferSubData', target)) return undefined;
    const count = length || (n - dstOffset);
    const out = new Uint8Array(count * el);
    await this.gl.glGetBufferSubDataAsync(target, srcByteOffset, out.byteLength, out);
    return { __out: out, offset: dstOffset * el };
  }
  getBufferParameter(t, p) {
    if (!this.enumOk('getBufferParameter', t, this.attrs.webgl1 ? WEBGL1_BUFFER_TARGETS : BUFFER_TARGETS, 'target') || !this.enumOk('getBufferParameter', p, BUFFER_PARAMS)) return null;
    const [v, bad] = this.failed(() => this.gl.glGetBufferParameteriv(t, p));
    return bad ? null : v;
  }

  // -- textures ------------------------------------------------------------------
  createTexture() { return this.handle('texture', this.gl.glGenTextures(1)[0], undefined, true); }
  deleteTexture(h) { if (h) { const n = this.name(h); this.gl.glDeleteTextures(1, [n]); this.dropDepthStencilPoints(n, 'texture'); this.drop(h); } }
  isTexture(h) { return this.live(h) && this.gl.glIsTexture(this.name(h)); }
  texTargets() { return this.attrs.webgl1 ? WEBGL1_TEX_TARGETS : WEBGL2_TEX_TARGETS; }
  bindTexture(t, h) { if (this.enumOk('bindTexture', t, this.texTargets(), 'target')) this.gl.glBindTexture(t, this.name(h)); }
  activeTexture(u) { this.gl.glActiveTexture(u); }
  /** Texture / sampler parameter names and enum values WebGL accepts. */
  texParamOk(fn, p, v, sampler, get = false) {
    const names = new Set(sampler ? SAMPLER_PARAMS : this.attrs.webgl1 ? WEBGL1_TEX_PARAMS : WEBGL2_TEX_PARAMS);
    if (get && !sampler && !this.attrs.webgl1) for (const x of TEX_GET_ONLY) names.add(x);
    // Extension parameters: anisotropy (textures and samplers), stencil texturing (textures only).
    if (this.enabledExtensions.has('EXT_texture_filter_anisotropic')) names.add(ANISOTROPY);
    if (!sampler && this.enabledExtensions.has('WEBGL_stencil_texturing')) names.add(DEPTH_STENCIL_TEXTURE_MODE);
    if (!this.enumOk(fn, p, names)) return false;
    const values = TEX_PARAM_VALUES[p];
    if (!get && values && !this.enumOk(fn, Math.trunc(Number(v)), values, 'param')) return false;
    return true;
  }
  texParameteri(t, p, v) {
    if (this.enumOk('texParameteri', t, this.texTargets(), 'target') && this.texParamOk('texParameteri', p, v, false)) {
      if (!this.boundTex(t)) return this.gl.error(C.INVALID_OPERATION, 'texParameteri: no texture bound');
      this.gl.glTexParameteri(t, p, Math.trunc(Number(v)) || 0);
    }
  }
  texParameterf(t, p, v) {
    if (this.enumOk('texParameterf', t, this.texTargets(), 'target') && this.texParamOk('texParameterf', p, v, false)) {
      if (!this.boundTex(t)) return this.gl.error(C.INVALID_OPERATION, 'texParameterf: no texture bound');
      this.gl.glTexParameterf(t, p, Number(v) || 0);
    }
  }
  getTexParameter(t, p) {
    if (!this.enumOk('getTexParameter', t, this.texTargets(), 'target') || !this.texParamOk('getTexParameter', p, 0, false, true)) return null;
    if (!this.boundTex(t)) { this.gl.error(C.INVALID_OPERATION, 'getTexParameter: no texture bound'); return null; }
    const isFloat = p === C.TEXTURE_MIN_LOD || p === C.TEXTURE_MAX_LOD || p === ANISOTROPY;
    const [v, bad] = this.failed(() => (isFloat ? this.gl.glGetTexParameterfv(t, p) : this.gl.glGetTexParameteriv(t, p)));
    if (bad) return null;
    const x = Array.isArray(v) || ArrayBuffer.isView(v) ? v[0] : v;
    if (p === C.TEXTURE_IMMUTABLE_FORMAT) return !!x;
    return x;
  }
  generateMipmap(t) {
    // WebGL 1: no mipmaps for non-power-of-two textures.
    const bt = this.attrs.webgl1 && [C.TEXTURE_2D, C.TEXTURE_CUBE_MAP].includes(t) ? this.boundTex(t) : null;
    const l0 = bt?.levelInfo?.[0];
    if (l0 && (!isPow2(l0.width) || !isPow2(l0.height))) return this.gl.error(C.INVALID_OPERATION, 'generateMipmap: non-power-of-two texture');
    // EXT_sRGB: no mipmap generation for sRGB textures.
    const baseFormat = bt && this.texLevelFormat(t === C.TEXTURE_CUBE_MAP ? C.TEXTURE_CUBE_MAP_POSITIVE_X : t, 0);
    if (bt && [0x8C40, 0x8C42, C.SRGB8, C.SRGB8_ALPHA8].includes(baseFormat)) return this.gl.error(C.INVALID_OPERATION, 'generateMipmap: sRGB texture (EXT_sRGB)');
    // ES 3.0 §3.8.10: a sized base level format must be color-renderable and texture-filterable.
    if ([C.TEXTURE_2D, C.TEXTURE_CUBE_MAP, C.TEXTURE_3D, C.TEXTURE_2D_ARRAY].includes(t) && this.boundTex(t)) {
      const base = this.boundTex(t).params?.baseLevel ?? 0;
      const f = this.texLevelFormat(t === C.TEXTURE_CUBE_MAP ? C.TEXTURE_CUBE_MAP_POSITIVE_X : t, base);
      const float32 = [C.R32F, C.RG32F, C.RGB32F, C.RGBA32F].includes(f);
      if (f && !LEGACY_FORMATS.has(f) && (!this.colorRenderable(f) || ES_INTEGER_FORMATS.has(f) || (float32 && !this.enabledExtensions.has('OES_texture_float_linear')))) {
        return this.gl.error(C.INVALID_OPERATION, 'generateMipmap: the base level format is not color-renderable and filterable');
      }
    }
    this.gl.glGenerateMipmap(t);
  }
  // WebGL 2 has no stencil-only textures (OES_texture_stencil8 is not exposed).
  noStencilTexture(fn, f) {
    if (f === C.STENCIL_INDEX8 || f === C.STENCIL_INDEX) { this.gl.error(C.INVALID_ENUM, `${fn}: stencil textures are not supported`); return true; }
    return false;
  }
  texStorage2D(t, l, f, w, h) {
    if (!this.enumOk('texStorage2D', t, new Set([C.TEXTURE_2D, C.TEXTURE_CUBE_MAP]), 'target')) return;
    if (!this.noStencilTexture('texStorage2D', f) && this.compressedFormatOk(f, 'texStorage2D')) {
      if (!this.boundTex(t)) return this.gl.error(C.INVALID_OPERATION, 'texStorage2D: no texture bound');
      this.gl.glTexStorage2D(t, l, f, w, h);
    }
  }
  texStorage3D(t, l, f, w, h, d) {
    if (!this.enumOk('texStorage3D', t, new Set([C.TEXTURE_3D, C.TEXTURE_2D_ARRAY]), 'target')) return;
    if (!this.noStencilTexture('texStorage3D', f) && this.compressedFormatOk(f, 'texStorage3D', t)) {
      if (!this.boundTex(t)) return this.gl.error(C.INVALID_OPERATION, 'texStorage3D: no texture bound');
      this.gl.glTexStorage3D(t, l, f, w, h, d);
    }
  }
  /**
   * ES 3.0 tables 3.2/3.3: only listed (internalformat, format, type) combinations are valid (GL 4.6 converts more).
   * Returns true after generating INVALID_OPERATION; leaves enum/value errors to the library.
   */
  esTexCombinationInvalid(fn, internalformat, format, type) {
    // WebGL 1: validated by webgl1TexInvalid (ES 2.0 rules: unsized formats with the extension types).
    if (this.attrs.webgl1) return false;
    // Desktop-only client formats / types (BGR, UNSIGNED_BYTE_3_3_2, ...) are not WebGL enums.
    // (WebGL 2 only: the WebGL 1 contexts of this bridge expose WebGL 2 entry points, and pages that detect
    // WebGL 2 by duck typing then pass WebGL 2-only enums, undefined on a WebGL 1 context.)
    if (!this.attrs.webgl1 && (!ES_CLIENT_FORMATS.has(format) || !ES_CLIENT_TYPES.has(type))) {
      this.gl.error(C.INVALID_ENUM, `${fn}: invalid format or type`);
      return true;
    }
    if (formatTypeError(format, type) && !LEGACY_FORMATS.has(format)) return false;
    if (!isKnownInternalFormat(internalformat) && !LEGACY_FORMATS.has(internalformat)) return false;
    let ok = ES_TEX_COMBOS.get(internalformat)?.some(([f, t]) => f === format && t === type);
    // Float LUMINANCE / ALPHA textures exist only through WebGL 1's OES_texture_(half_)float.
    if (ok && LEGACY_FORMATS.has(format) && type !== C.UNSIGNED_BYTE && !this.attrs.webgl1) ok = false;
    if (ok) return false;
    this.gl.error(C.INVALID_OPERATION, `${fn}: invalid internalformat/format/type combination`);
    return true;
  }
  /** Effective internal format of a texture level, for texSubImage checks. */
  texLevelFormat(target, level) {
    const t = this.boundTex(target >= C.TEXTURE_CUBE_MAP_POSITIVE_X && target <= C.TEXTURE_CUBE_MAP_NEGATIVE_Z ? C.TEXTURE_CUBE_MAP : target);
    if (!t) return 0;
    return t.webglFormat ?? t.levelInfo?.[level]?.internalFormat ?? 0;
  }
  /** WebGL §5.14.8 / WebGL 2 §3.7.6: an ArrayBufferView source must be of the array type matching `type`. */
  arrayTypeInvalid(fn, type, src) {
    if (!src || typeof src !== 'object' || !ArrayBuffer.isView(src)) return false;
    const want = ARRAY_TYPE_FOR[type];
    if (want === undefined || want.includes(src.constructor.name)) return false;
    this.gl.error(C.INVALID_OPERATION, `${fn}: ${src.constructor.name} does not match type 0x${type.toString(16)}`);
    return true;
  }
  /** WebGL 2 §5.35: UNPACK_ROW_LENGTH / UNPACK_IMAGE_HEIGHT smaller than the region (with skips) are INVALID_OPERATION. */
  unpackParamsInvalid(fn, w, h, is3D, src) {
    const gl = this.gl;
    // The constraints apply only when data are uploaded (client data or a pixel unpack buffer).
    if ((src === null || src === undefined) && !gl.glGetInteger(C.PIXEL_UNPACK_BUFFER_BINDING)) return false;
    const rowLength = gl.glGetInteger(C.UNPACK_ROW_LENGTH), skipPixels = gl.glGetInteger(C.UNPACK_SKIP_PIXELS);
    // A zero ROW_LENGTH / IMAGE_HEIGHT means the width / height of the region.
    let bad = skipPixels + w > (rowLength || w);
    if (is3D) {
      const imageHeight = gl.glGetInteger(C.UNPACK_IMAGE_HEIGHT), skipRows = gl.glGetInteger(C.UNPACK_SKIP_ROWS);
      bad ||= skipRows + h > (imageHeight || h);
    }
    if (bad) gl.error(C.INVALID_OPERATION, `${fn}: invalid unpack parameters for the region`);
    return bad;
  }
  /** Validate the original client view before repacking; native pointers carry no byte length. */
  clientUploadInvalid(fn, src, srcOffset, w, h, d, format, type, is3D) {
    if (!ArrayBuffer.isView(src)) return false;
    const offset = sourceOffset(srcOffset) * (src.BYTES_PER_ELEMENT ?? 1);
    const store = is3D ? this.gl.unpackStore : { ...this.gl.unpackStore, imageHeight: 0, skipImages: 0 };
    const required = clientImageSize(w, h, d, format, type, store);
    if (offset <= src.byteLength && required <= src.byteLength - offset) return false;
    this.gl.error(C.INVALID_OPERATION, `${fn}: client data too small for the upload`);
    return true;
  }
  /**
   * UNPACK_FLIP_Y_WEBGL / UNPACK_PREMULTIPLY_ALPHA_WEBGL for client data: returns the region repacked tightly
   * (rows flipped per image, colors premultiplied) or null when no transform applies. With a pixel unpack
   * buffer the flags are an INVALID_OPERATION (WebGL 2 §5.35); `false` is returned after reporting it.
   */
  unpackTransform(fn, src, srcOffset, w, h, d, format, type, is3D) {
    const data = src && typeof src === 'object' ? pixelSource(src, srcOffset) : src;
    if ((!this.unpackFlipY && !this.unpackPremultiply) || this.tightUpload) return null;
    const gl = this.gl;
    // ... and with any data for 3D uploads (WebGL 2 §5.14.8 / 5.35).
    const pbo = typeof data === 'number' || ((data === null || data === undefined) && gl.glGetInteger(C.PIXEL_UNPACK_BUFFER_BINDING));
    if (pbo || (is3D && data && typeof data === 'object')) {
      gl.error(C.INVALID_OPERATION, `${fn}: UNPACK_FLIP_Y / UNPACK_PREMULTIPLY_ALPHA with a pixel unpack buffer or 3D client data`);
      return false;
    }
    if (!data || !ArrayBuffer.isView(data) || w <= 0 || h <= 0 || d <= 0) return null;
    const ps = clientPixelSize(format, type);
    if (!ps) return null;
    const st = gl.unpackStore;
    const store = is3D ? st : { ...st, imageHeight: 0, skipImages: 0 };
    const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    if (clientImageSize(w, h, d, format, type, store) > bytes.length) return null; // clientUploadInvalid reports undersized views before transformation
    const a = store.alignment > 0 ? store.alignment : 1;
    const rowStride = Math.ceil((ps * (store.rowLength > 0 ? store.rowLength : w)) / a) * a;
    const imageStride = rowStride * (store.imageHeight > 0 ? store.imageHeight : h);
    const start = store.skipPixels * ps + store.skipRows * rowStride + store.skipImages * imageStride;
    const row = w * ps;
    const out = new Uint8Array(row * h * d);
    for (let z = 0; z < d; z++) {
      for (let y = 0; y < h; y++) {
        const src = start + z * imageStride + y * rowStride;
        const dy = this.unpackFlipY ? h - 1 - y : y;
        out.set(bytes.subarray(src, src + row), (z * h + dy) * row);
      }
    }
    if (this.unpackPremultiply) premultiplyClient(out, format, type);
    // Same array type as the caller's (the array type is validated against `type`).
    const el = src.BYTES_PER_ELEMENT ?? 1;
    return el > 1 && out.byteLength % el === 0 ? new src.constructor(out.buffer) : out;
  }
  /** Run `fn` with tightly packed unpack parameters (for data repacked by unpackTransform). */
  withTightUnpack(fn) {
    const gl = this.gl;
    const saved = [C.UNPACK_ALIGNMENT, C.UNPACK_ROW_LENGTH, C.UNPACK_IMAGE_HEIGHT, C.UNPACK_SKIP_PIXELS, C.UNPACK_SKIP_ROWS, C.UNPACK_SKIP_IMAGES]
      .map((p) => [p, gl.glGetInteger(p)]);
    for (const [p] of saved) gl.glPixelStorei(p, p === C.UNPACK_ALIGNMENT ? 1 : 0);
    this.tightUpload = true;
    try { fn(); } finally { this.tightUpload = false; for (const [p, v] of saved) gl.glPixelStorei(p, v); }
  }
  /**
   * WebGL 1 (ES 2.0 + the WebGL 1 extensions) texture image arguments: formats ALPHA / LUMINANCE / LUMINANCE_ALPHA / RGB
   * / RGBA (depth with WEBGL_depth_texture, sRGB with EXT_sRGB), internalformat equal to format, the types of
   * ES 2.0 and of the enabled extensions, and no mipmap levels above 0 for non-power-of-two images.
   * Returns true after recording the error.
   */
  webgl1TexInvalid(fn, level, internalformat, format, type, w, h, sub, target = C.TEXTURE_2D, src = null) {
    if (!this.attrs.webgl1 || this.webgl1Mapped) return false;
    // WEBGL_depth_texture: 2D textures only, level 0, no data, no sub-image updates (INVALID_OPERATION).
    if ((format === C.DEPTH_COMPONENT || format === C.DEPTH_STENCIL) && this.enabledExtensions.has('WEBGL_depth_texture')
      && (sub || target !== C.TEXTURE_2D || level !== 0 || (src !== null && src !== undefined))) {
      this.gl.error(C.INVALID_OPERATION, `${fn}: invalid use of a depth texture`);
      return true;
    }
    const gl = this.gl;
    const ext = (n) => this.enabledExtensions.has(n);
    const formats = [C.ALPHA, 0x1909 /* LUMINANCE */, 0x190A /* LUMINANCE_ALPHA */, C.RGB, C.RGBA];
    if (ext('WEBGL_depth_texture')) formats.push(C.DEPTH_COMPONENT, C.DEPTH_STENCIL);
    if (ext('EXT_sRGB')) formats.push(0x8C40, 0x8C42); // SRGB_EXT, SRGB_ALPHA_EXT
    const types = [C.UNSIGNED_BYTE, C.UNSIGNED_SHORT_5_6_5, C.UNSIGNED_SHORT_4_4_4_4, C.UNSIGNED_SHORT_5_5_5_1];
    if (ext('OES_texture_float')) types.push(C.FLOAT);
    if (ext('OES_texture_half_float')) types.push(0x8D61); // HALF_FLOAT_OES
    if (ext('WEBGL_depth_texture')) types.push(C.UNSIGNED_SHORT, C.UNSIGNED_INT, C.UNSIGNED_INT_24_8);
    if (!types.includes(type)) { gl.error(C.INVALID_ENUM, `${fn}: invalid type`); return true; }
    if (!formats.includes(format)) { gl.error(C.INVALID_ENUM, `${fn}: invalid format`); return true; }
    // ES 2.0 table 3.4 (+ OES_texture_(half_)float, WEBGL_depth_texture): valid format / type pairs, else INVALID_OPERATION.
    const depthTypes = { [C.DEPTH_COMPONENT]: [C.UNSIGNED_SHORT, C.UNSIGNED_INT], [C.DEPTH_STENCIL]: [C.UNSIGNED_INT_24_8] };
    const pairOk = depthTypes[format] ? depthTypes[format].includes(type)
      : type === C.UNSIGNED_SHORT_5_6_5 ? format === C.RGB
        : type === C.UNSIGNED_SHORT_4_4_4_4 || type === C.UNSIGNED_SHORT_5_5_5_1 ? format === C.RGBA
          : ![C.UNSIGNED_SHORT, C.UNSIGNED_INT, C.UNSIGNED_INT_24_8].includes(type);
    if (!pairOk) { gl.error(C.INVALID_OPERATION, `${fn}: invalid format / type combination`); return true; }
    // ES 2.0: a sub-image update has the format and type of the level's image (recorded by texImage2D).
    const tex = this.boundTex(target >= C.TEXTURE_CUBE_MAP_POSITIVE_X && target <= C.TEXTURE_CUBE_MAP_NEGATIVE_Z ? C.TEXTURE_CUBE_MAP : target);
    const key = `${target}:${level}`;
    if (!sub) {
      if (!formats.includes(internalformat)) { gl.error(C.INVALID_VALUE, `${fn}: invalid internalformat`); return true; }
      if (internalformat !== format) { gl.error(C.INVALID_OPERATION, `${fn}: internalformat and format differ`); return true; }
      if (level > 0 && (!isPow2(w) || !isPow2(h))) { gl.error(C.INVALID_VALUE, `${fn}: mipmap levels of non-power-of-two images`); return true; }
      if (tex) (tex.webgl1Images ??= new Map()).set(key, { format, type });
    } else {
      const img = tex?.webgl1Images?.get(key);
      if (img && (img.format !== format || img.type !== type)) { gl.error(C.INVALID_OPERATION, `${fn}: format / type differ from the image's`); return true; }
    }
    return false;
  }
  texImage2D(target, level, internalformat, ...rest) {
    if (rest.length <= 3) throw new Error('texImage2D with a DOM source is not supported by the CTS bridge');
    const [width, height, border, format, type, src, srcOffset] = rest;
    const bindingTarget = target >= C.TEXTURE_CUBE_MAP_POSITIVE_X && target <= C.TEXTURE_CUBE_MAP_NEGATIVE_Z ? C.TEXTURE_CUBE_MAP : target;
    if ((target === C.TEXTURE_2D || bindingTarget !== target) && !this.boundTex(bindingTarget)) return this.gl.error(C.INVALID_OPERATION, 'texImage2D: no texture bound');
    if (this.webgl1TexInvalid('texImage2D', level, internalformat, format, type, width, height, false, target, src)) return;
    if (this.attrs.webgl1) {
      // WebGL 1 extension enums: HALF_FLOAT_OES is HALF_FLOAT; EXT_sRGB's unsized SRGB_EXT / SRGB_ALPHA_EXT.
      const gt = type === 0x8D61 ? C.HALF_FLOAT : type;
      const mapped = (f) => { this.webgl1Mapped = true; try { return f(); } finally { this.webgl1Mapped = false; } };
      if (internalformat === 0x8C40 || internalformat === 0x8C42) {
        return mapped(() => this.texImage2D(target, level, internalformat === 0x8C40 ? C.SRGB8 : C.SRGB8_ALPHA8, width, height, border, internalformat === 0x8C40 ? C.RGB : C.RGBA, gt, src, srcOffset));
      }
      if (gt !== type) return mapped(() => this.texImage2D(target, level, internalformat, width, height, border, format, gt, src, srcOffset));
    }
    if (typeof src === 'number' && this.xfbTargetConflict('texImage2D', C.PIXEL_UNPACK_BUFFER)) return;
    if (this.arrayTypeInvalid('texImage2D', type, src) || this.unpackParamsInvalid('texImage2D', width, height, false, src)) return;
    if (this.noStencilTexture('texImage2D', internalformat) || this.noStencilTexture('texImage2D', format)) return;
    if (this.esTexCombinationInvalid('texImage2D', internalformat, format, type)) return;
    if (this.clientUploadInvalid('texImage2D', src, srcOffset, width, height, 1, format, type, false)) return;
    const xf = this.unpackTransform('texImage2D', src, srcOffset, width, height, 1, legacyUploadFormat(format), type, false);
    if (xf === false) return;
    if (xf) return this.withTightUnpack(() => this.texImage2D(target, level, internalformat, width, height, border, format, type, xf));
    const legacy = legacyFormat(internalformat, format);
    if (legacy) {
      // LUMINANCE / ALPHA / LUMINANCE_ALPHA: stored as RGBA (L in red, A in alpha) and swizzled on
      // sampling, so copies from an RGBA framebuffer (copyTex[Sub]Image) land in the right channels.
      this.legacyUpload(format, type, width, height, 1, src, srcOffset,
        (data) => this.gl.glTexImage2D(target, level, legacy.internal(type), width, height, border, C.RGBA, type, data));
      const t = target >= C.TEXTURE_CUBE_MAP_POSITIVE_X && target <= C.TEXTURE_CUBE_MAP_NEGATIVE_Z ? C.TEXTURE_CUBE_MAP : target;
      this.quiet(() => this.gl.glTexParameteriv(t, C.TEXTURE_SWIZZLE_RGBA, legacy.swizzle));
      const tex = this.boundTex(t);
      if (tex) { tex.webglFormat = internalformat; tex.webglType = type; }
      setLevelFormat(tex, level, internalformat);
      return;
    }
    const tex = this.boundTex(target >= C.TEXTURE_CUBE_MAP_POSITIVE_X && target <= C.TEXTURE_CUBE_MAP_NEGATIVE_Z ? C.TEXTURE_CUBE_MAP : target);
    // (A texture that was LUMINANCE / ALPHA before: its swizzle goes back to the identity.)
    if (tex && LEGACY_FORMATS.has(tex.webglFormat)) this.quiet(() => this.gl.glTexParameteriv(target >= C.TEXTURE_CUBE_MAP_POSITIVE_X && target <= C.TEXTURE_CUBE_MAP_NEGATIVE_Z ? C.TEXTURE_CUBE_MAP : target, C.TEXTURE_SWIZZLE_RGBA, [C.RED, C.GREEN, C.BLUE, C.ALPHA]));
    if (tex) tex.webglFormat = undefined;
    setLevelFormat(tex, level, undefined);
    this.gl.glTexImage2D(target, level, internalformat, width, height, border, format, type, pixelSource(src, srcOffset));
  }
  /** Library texture object bound to `target` on the active unit. */
  boundTex(target) { return this.gl.textureUnits?.[this.gl.activeTextureUnit]?.get(target) ?? null; }
  texSubImage2D(target, level, x, y, ...rest) {
    if (rest.length <= 3) throw new Error('texSubImage2D with a DOM source is not supported by the CTS bridge');
    const [w, h, format, type, src, srcOffset] = rest;
    if (this.webgl1TexInvalid('texSubImage2D', level, format, format, type, w, h, true, target)) return;
    // WebGL 1.0 §5.14.8: null pixels are INVALID_VALUE.
    if (this.attrs.webgl1 && !this.webgl1Mapped && (src === null || src === undefined)) { this.gl.error(C.INVALID_VALUE, 'texSubImage2D: null pixels'); return; }
    if (this.attrs.webgl1 && !this.webgl1Mapped && (type === 0x8D61 || format === 0x8C40 || format === 0x8C42)) {
      this.webgl1Mapped = true;
      try {
        return this.texSubImage2D(target, level, x, y, w, h, format === 0x8C40 ? C.RGB : format === 0x8C42 ? C.RGBA : format, type === 0x8D61 ? C.HALF_FLOAT : type, src, srcOffset);
      } finally { this.webgl1Mapped = false; }
    }
    if (typeof src === 'number' && this.xfbTargetConflict('texSubImage2D', C.PIXEL_UNPACK_BUFFER)) return;
    if (this.arrayTypeInvalid('texSubImage2D', type, src) || this.unpackParamsInvalid('texSubImage2D', w, h, false, src)) return;
    const f = this.texLevelFormat(target, level);
    if (f && this.esTexCombinationInvalid('texSubImage2D', f, format, type)) return;
    if (this.clientUploadInvalid('texSubImage2D', src, srcOffset, w, h, 1, format, type, false)) return;
    if (LEGACY_FORMATS.has(format)) {
      // (UNPACK_FLIP_Y / PREMULTIPLY first, as for texImage2D.)
      const lx = this.unpackTransform('texSubImage2D', src, srcOffset, w, h, 1, legacyUploadFormat(format), type, false);
      if (lx === false) return;
      if (lx) return this.withTightUnpack(() => this.texSubImage2D(target, level, x, y, w, h, format, type, lx));
      return this.legacyUpload(format, type, w, h, 1, src, srcOffset, (data) => this.gl.glTexSubImage2D(target, level, x, y, w, h, C.RGBA, type, data));
    }
    const xf = this.unpackTransform('texSubImage2D', src, srcOffset, w, h, 1, format, type, false);
    if (xf === false) return;
    if (xf) return this.withTightUnpack(() => this.gl.glTexSubImage2D(target, level, x, y, w, h, format, type, xf));
    this.gl.glTexSubImage2D(target, level, x, y, w, h, format, type, pixelSource(src, srcOffset));
  }
  /**
   * Upload client data of a legacy format expanded to RGBA (L -> red, A -> alpha, other channels 0 / 1),
   * honoring the unpack parameters; `upload(data)` is called with the unpack state reset to tight packing.
   * Data in a pixel unpack buffer is read back from the library's buffer contents.
   */
  legacyUpload(format, type, w, h, d, src, srcOffset, upload) {
    const gl = this.gl;
    const P = [C.UNPACK_ALIGNMENT, C.UNPACK_ROW_LENGTH, C.UNPACK_IMAGE_HEIGHT, C.UNPACK_SKIP_PIXELS, C.UNPACK_SKIP_ROWS, C.UNPACK_SKIP_IMAGES];
    const saved = P.map((p) => [p, gl.glGetInteger(p)]);
    const st = Object.fromEntries(saved);
    let bytes = null;
    const pbo = gl.glGetInteger(C.PIXEL_UNPACK_BUFFER_BINDING);
    if (pbo && typeof src === 'number') {
      const b = gl.buffers?.get(pbo);
      const all = b?.shadowValid ? b.shadow : null;
      if (!all || src > all.byteLength) return upload(src); // no CPU copy: upload as-is (sizes are validated by GL)
      bytes = all.subarray(src);
    } else if (src && typeof src === 'object') {
      const v = pixelSource(src, srcOffset);
      bytes = new Uint8Array(v.buffer, v.byteOffset, v.byteLength);
    }
    let data = null;
    if (bytes) {
      const bpc = type === C.FLOAT ? 4 : type === C.UNSIGNED_BYTE ? 1 : 2;
      const comps = format === 0x190A ? 2 : 1;
      const px = comps * bpc;
      const rowLen = st[C.UNPACK_ROW_LENGTH] || w;
      const align = st[C.UNPACK_ALIGNMENT];
      const rowBytes = Math.ceil((rowLen * px) / align) * align;
      const imgH = d > 1 || st[C.UNPACK_IMAGE_HEIGHT] ? st[C.UNPACK_IMAGE_HEIGHT] || h : h;
      const skipImages = d > 1 ? st[C.UNPACK_SKIP_IMAGES] : 0;
      // Last byte the unpack parameters address: too little data is INVALID_OPERATION.
      const need = w && h && d ? ((skipImages + d - 1) * imgH + st[C.UNPACK_SKIP_ROWS] + h - 1) * rowBytes + (st[C.UNPACK_SKIP_PIXELS] + w) * px : 0;
      if (need > bytes.byteLength) { gl.error(C.INVALID_OPERATION, 'texture upload: not enough data for the unpack parameters'); return; }
      const one = type === C.FLOAT ? [0, 0, 0x80, 0x3f] : type === C.UNSIGNED_BYTE ? [0xff] : [0x00, 0x3c];
      const src4 = format === 0x1909 ? [0, -1, -1, -2] : format === 0x1906 ? [-1, -1, -1, 0] : [0, -1, -1, 1]; // -1: zero, -2: one
      data = new Uint8Array(w * h * d * 4 * bpc);
      let o = 0;
      for (let z = 0; z < d; z++) {
        for (let y = 0; y < h; y++) {
          const row = ((skipImages + z) * imgH + st[C.UNPACK_SKIP_ROWS] + y) * rowBytes + st[C.UNPACK_SKIP_PIXELS] * px;
          for (let x = 0; x < w; x++) {
            const p = row + x * px;
            for (const k of src4) {
              if (k >= 0) for (let i = 0; i < bpc; i++) data[o + i] = bytes[p + k * bpc + i];
              else if (k === -2) for (let i = 0; i < bpc; i++) data[o + i] = one[i];
              o += bpc;
            }
          }
        }
      }
    }
    for (const [p] of saved) gl.glPixelStorei(p, p === C.UNPACK_ALIGNMENT ? 1 : 0);
    if (pbo) gl.glBindBuffer(C.PIXEL_UNPACK_BUFFER, 0);
    try {
      upload(data);
    } finally {
      if (pbo) gl.glBindBuffer(C.PIXEL_UNPACK_BUFFER, pbo);
      for (const [p, v] of saved) gl.glPixelStorei(p, v);
    }
  }
  texImage3D(target, level, internalformat, w, h, d, border, format, type, src, srcOffset) {
    if (typeof src === 'number' && this.xfbTargetConflict('texImage3D', C.PIXEL_UNPACK_BUFFER)) return;
    if (this.arrayTypeInvalid('texImage3D', type, src) || this.unpackParamsInvalid('texImage3D', w, h, true, src)) return;
    if (this.esTexCombinationInvalid('texImage3D', internalformat, format, type)) return;
    if (this.clientUploadInvalid('texImage3D', src, srcOffset, w, h, d, format, type, true)) return;
    const xf = this.unpackTransform('texImage3D', src, srcOffset, w, h, d, legacyUploadFormat(format), type, true);
    if (xf === false) return;
    if (xf) return this.withTightUnpack(() => this.texImage3D(target, level, internalformat, w, h, d, border, format, type, xf));
    const legacy = legacyFormat(internalformat, format);
    if (legacy) {
      this.legacyUpload(format, type, w, h, d, src, srcOffset,
        (data) => this.gl.glTexImage3D(target, level, legacy.internal(type), w, h, d, border, C.RGBA, type, data));
      this.quiet(() => this.gl.glTexParameteriv(target, C.TEXTURE_SWIZZLE_RGBA, legacy.swizzle));
      const tex = this.boundTex(target);
      if (tex) tex.webglFormat = internalformat;
      setLevelFormat(tex, level, internalformat);
      return;
    }
    const tex = this.boundTex(target);
    if (tex && LEGACY_FORMATS.has(tex.webglFormat)) this.quiet(() => this.gl.glTexParameteriv(target, C.TEXTURE_SWIZZLE_RGBA, [C.RED, C.GREEN, C.BLUE, C.ALPHA]));
    if (tex) tex.webglFormat = undefined;
    setLevelFormat(tex, level, undefined);
    this.gl.glTexImage3D(target, level, internalformat, w, h, d, border, format, type, pixelSource(src, srcOffset));
  }
  texSubImage3D(target, level, x, y, z, w, h, d, format, type, src, srcOffset) {
    if (typeof src === 'number' && this.xfbTargetConflict('texSubImage3D', C.PIXEL_UNPACK_BUFFER)) return;
    if (this.arrayTypeInvalid('texSubImage3D', type, src) || this.unpackParamsInvalid('texSubImage3D', w, h, true, src)) return;
    const f = this.texLevelFormat(target, level);
    if (f && this.esTexCombinationInvalid('texSubImage3D', f, format, type)) return;
    if (this.clientUploadInvalid('texSubImage3D', src, srcOffset, w, h, d, format, type, true)) return;
    if (LEGACY_FORMATS.has(format)) {
      return this.legacyUpload(format, type, w, h, d, src, srcOffset, (data) => this.gl.glTexSubImage3D(target, level, x, y, z, w, h, d, C.RGBA, type, data));
    }
    const xf = this.unpackTransform('texSubImage3D', src, srcOffset, w, h, d, format, type, true);
    if (xf === false) return;
    if (xf) return this.withTightUnpack(() => this.gl.glTexSubImage3D(target, level, x, y, z, w, h, d, format, type, xf));
    this.gl.glTexSubImage3D(target, level, x, y, z, w, h, d, format, type, pixelSource(src, srcOffset));
  }
  /** WebGL 2: compressed data view with srcOffset / srcLengthOverride (in elements); INVALID_VALUE when out of bounds. */
  compressedSource(fn, view, off = 0, len = 0) {
    const n = view.length ?? view.byteLength;
    const o = off >>> 0, l = len >>> 0;
    if (o > n || (l && o + l > n)) { this.gl.error(C.INVALID_VALUE, `${fn}: srcOffset / srcLengthOverride out of bounds`); return null; }
    return viewBytes(view, o, l || n - o);
  }
  /** Compressed formats exist only once their extension is enabled. */
  compressedFormatOk(f, fn, target) {
    const x = COMPRESSED_FORMAT_EXT.get(f);
    if (!x) return true;
    if (!this.extEnabled(x, fn)) return false;
    // S3TC / RGTC images are 2D (2D, cube map and 2D array textures, not 3D textures).
    if (target === C.TEXTURE_3D) { this.gl.error(C.INVALID_OPERATION, `${fn}: format not supported for 3D textures`); return false; }
    return true;
  }
  compressedTexImage2D(target, level, f, w, h, border, a, b, c) {
    if (!this.compressedFormatOk(f, 'compressedTexImage2D')) return;
    if (typeof a === 'number' && typeof b === 'number') return this.gl.glCompressedTexImage2D(target, level, f, w, h, border, a, b);
    const bytes = this.compressedSource('compressedTexImage2D', a, b, c);
    if (bytes) this.gl.glCompressedTexImage2D(target, level, f, w, h, border, bytes.byteLength, bytes);
  }
  compressedTexSubImage2D(target, level, x, y, w, h, f, a, b, c) {
    if (!this.compressedFormatOk(f, 'compressedTexSubImage2D')) return;
    if (typeof a === 'number' && typeof b === 'number') return this.gl.glCompressedTexSubImage2D(target, level, x, y, w, h, f, a, b);
    const bytes = this.compressedSource('compressedTexSubImage2D', a, b, c);
    if (bytes) this.gl.glCompressedTexSubImage2D(target, level, x, y, w, h, f, bytes.byteLength, bytes);
  }
  compressedTexImage3D(target, level, f, w, h, d, border, a, b, c) {
    if (!this.compressedFormatOk(f, 'compressedTexImage3D', target)) return;
    if (typeof a === 'number' && typeof b === 'number') return this.gl.glCompressedTexImage3D(target, level, f, w, h, d, border, a, b);
    const bytes = this.compressedSource('compressedTexImage3D', a, b, c);
    if (bytes) this.gl.glCompressedTexImage3D(target, level, f, w, h, d, border, bytes.byteLength, bytes);
  }
  compressedTexSubImage3D(target, level, x, y, z, w, h, d, f, a, b, c) {
    if (!this.compressedFormatOk(f, 'compressedTexSubImage3D', target)) return;
    if (typeof a === 'number' && typeof b === 'number') return this.gl.glCompressedTexSubImage3D(target, level, x, y, z, w, h, d, f, a, b);
    const bytes = this.compressedSource('compressedTexSubImage3D', a, b, c);
    if (bytes) this.gl.glCompressedTexSubImage3D(target, level, x, y, z, w, h, d, f, bytes.byteLength, bytes);
  }
  /**
   * Copies read from a complete read framebuffer (INVALID_FRAMEBUFFER_OPERATION, with ES color-renderability),
   * and (ES 3.0 table 3.15) the destination format takes a subset of the source components of the same kind.
   */
  copyOk(fn, dest) {
    const gl = this.gl;
    const fb = gl.readFramebuffer;
    if (gl.checkFramebufferStatus(fb) !== C.FRAMEBUFFER_COMPLETE) { gl.error(C.INVALID_FRAMEBUFFER_OPERATION, `${fn}: read framebuffer incomplete`); return false; }
    if (dest === undefined || fb.name === 0 || fb.readBuffer === C.NONE) return true;
    const a = fb.color[fb.readBuffer - C.COLOR_ATTACHMENT0];
    if (!a) return true;
    const src = attachmentFormat(a);
    const sc = FORMAT_CHANNELS[channelKey(src)];
    const dc = FORMAT_CHANNELS[channelKey(dest)];
    if (!sc || !dc) return true;
    const sameKind = isFloatFormat(src) === isFloatFormat(dest) || !isSized(dest);
    if (![...dc].every((c) => sc.includes(c)) || !sameKind) { gl.error(C.INVALID_OPERATION, `${fn}: destination format incompatible with the read buffer`); return false; }
    return true;
  }
  /** ES 3.0 §3.8.5: a sized copyTexImage2D internalformat must match the read buffer's component sizes. */
  copyComponentSizesInvalid(f) {
    const gl = this.gl;
    const fb = gl.readFramebuffer;
    if (fb.name !== 0 && (fb.readBuffer === C.NONE || gl.checkFramebufferStatus(fb) !== C.FRAMEBUFFER_COMPLETE)) return false;
    const img = gl.fbImage(fb, fb.name === 0 ? C.BACK : fb.readBuffer);
    // ES 3.0 table 3.15: the destination's components must be present in the read buffer.
    const srcComps = fb.name === 0 ? (this.attrs.alpha === false ? 3 : 4) : img?.info?.components ?? 4;
    const dstNeeds = COPY_DEST_CHANNELS.get(f) ?? COPY_DEST_CHANNELS.get(baseFormatOf(f));
    if (dstNeeds && dstNeeds.some((c) => c >= srcComps)) {
      gl.error(C.INVALID_OPERATION, 'copyTexImage: the read buffer lacks components of the texture format');
      return true;
    }
    const dst = COLOR_BITS.get(f);
    if (!dst) return false;
    const src = img && COLOR_BITS.get(fb.name === 0 ? C.RGBA8 : img.internalFormat);
    if (!src) return false;
    if (dst.every((bits, i) => !bits || !src[i] || bits === src[i])) return false;
    gl.error(C.INVALID_OPERATION, 'copyTexImage2D: internalformat component sizes do not match the read buffer');
    return true;
  }
  copyTexImage2D(t, l, f, x, y, w, h, b) {
    // (WebIDL integer arguments: ToNumber, truncated; NaN is 0.)
    [t, l, f, x, y, w, h, b] = [t, l, f, x, y, w, h, b].map((v) => Math.trunc(Number(v)) || 0);
    // (A copied image replaces the format / type recorded for WebGL 1 sub-image checks.)
    this.boundTex(t >= C.TEXTURE_CUBE_MAP_POSITIVE_X && t <= C.TEXTURE_CUBE_MAP_NEGATIVE_Z ? C.TEXTURE_CUBE_MAP : t)?.webgl1Images?.delete(`${t}:${l}`);
    if (this.attrs.webgl1) {
      if (![C.ALPHA, 0x1909, 0x190A, C.RGB, C.RGBA].includes(f)) return this.gl.error(C.INVALID_ENUM, 'copyTexImage2D: invalid internalformat');
      if (l > 0 && (!isPow2(w) || !isPow2(h))) return this.gl.error(C.INVALID_VALUE, 'copyTexImage2D: mipmap levels of non-power-of-two images');
    }
    if (!ES_TEX_COMBOS.has(f) || ES_DEPTH_STENCIL.has(f) || f === C.DEPTH_COMPONENT || f === C.DEPTH_STENCIL) {
      return this.gl.error(ES_TEX_COMBOS.has(f) ? C.INVALID_OPERATION : C.INVALID_ENUM, 'copyTexImage2D: invalid internalformat');
    }
    // Read-buffer checks only for valid arguments (the library reports INVALID_VALUE first).
    if (b === 0 && w >= 0 && h >= 0 && l >= 0
      && (!this.copyOk('copyTexImage2D', f) || this.copyComponentSizesInvalid(f) || this.copyFeedback('copyTexImage2D', t, l, 0))) return;
    const legacy = legacyFormat(f, f);
    if (legacy) {
      // LUMINANCE / ALPHA / LUMINANCE_ALPHA: copy all channels into RGBA8, swizzle on sampling.
      this.gl.glCopyTexImage2D(t, l, C.RGBA8, x, y, w, h, b);
      const tt = t >= C.TEXTURE_CUBE_MAP_POSITIVE_X && t <= C.TEXTURE_CUBE_MAP_NEGATIVE_Z ? C.TEXTURE_CUBE_MAP : t;
      const sw = f === 0x1906 ? [C.ZERO, C.ZERO, C.ZERO, 0x1906] : f === 0x1909 ? [C.RED, C.RED, C.RED, C.ONE] : [C.RED, C.RED, C.RED, 0x1906];
      this.quiet(() => this.gl.glTexParameteriv(tt, C.TEXTURE_SWIZZLE_RGBA, sw));
      const tex = this.boundTex(tt);
      if (tex) tex.webglFormat = f;
      setLevelFormat(tex, l, f);
      return;
    }
    const tex = this.boundTex(t >= C.TEXTURE_CUBE_MAP_POSITIVE_X && t <= C.TEXTURE_CUBE_MAP_NEGATIVE_Z ? C.TEXTURE_CUBE_MAP : t);
    if (tex && LEGACY_FORMATS.has(tex.webglFormat)) this.quiet(() => this.gl.glTexParameteriv(t >= C.TEXTURE_CUBE_MAP_POSITIVE_X && t <= C.TEXTURE_CUBE_MAP_NEGATIVE_Z ? C.TEXTURE_CUBE_MAP : t, C.TEXTURE_SWIZZLE_RGBA, [C.RED, C.GREEN, C.BLUE, C.ALPHA]));
    if (tex) tex.webglFormat = undefined;
    setLevelFormat(tex, l, undefined);
    this.gl.glCopyTexImage2D(t, l, f, x, y, w, h, b);
  }
  /** WebGL §5.14.8 / WebGL 2 §5.33: copying from the very image being written is a feedback loop (INVALID_OPERATION). */
  copyFeedback(fn, t, l, layer) {
    const gl = this.gl;
    const fb = gl.readFramebuffer;
    if (fb.name === 0 || fb.readBuffer === C.NONE) return false;
    const a = fb.color[fb.readBuffer - C.COLOR_ATTACHMENT0];
    const cube = t >= C.TEXTURE_CUBE_MAP_POSITIVE_X && t <= C.TEXTURE_CUBE_MAP_NEGATIVE_Z;
    const tex = this.boundTex(cube ? C.TEXTURE_CUBE_MAP : t);
    if (!a || a.kind !== 'texture' || !tex || a.texture !== tex || a.level !== l) return false;
    const z = cube ? t - C.TEXTURE_CUBE_MAP_POSITIVE_X : layer;
    if (Math.max(0, a.layer) !== z) return false;
    gl.error(C.INVALID_OPERATION, `${fn}: the read buffer is the destination image (feedback loop)`);
    return true;
  }
  /** Components check of copyTexSubImage* against the destination level's format. */
  copySubComponentsInvalid(t, l) {
    const f = this.texLevelFormat(t, l);
    if (!f) return false;
    const gl = this.gl;
    const fb = gl.readFramebuffer;
    if (fb.name !== 0 && (fb.readBuffer === C.NONE || gl.checkFramebufferStatus(fb) !== C.FRAMEBUFFER_COMPLETE)) return false;
    const img = gl.fbImage(fb, fb.name === 0 ? C.BACK : fb.readBuffer);
    const srcComps = fb.name === 0 ? (this.attrs.alpha === false ? 3 : 4) : img?.info?.components ?? 4;
    const dstNeeds = COPY_DEST_CHANNELS.get(f) ?? COPY_DEST_CHANNELS.get(baseFormatOf(f));
    if (!dstNeeds || !dstNeeds.some((c) => c >= srcComps)) return false;
    gl.error(C.INVALID_OPERATION, 'copyTexSubImage: the read buffer lacks components of the texture format');
    return true;
  }
  /** ES 2.0 / 3.0 (table 3.15): there is no copy into depth / stencil images (WEBGL_depth_texture: INVALID_OPERATION). */
  copyDepthInvalid(fn, t, l) {
    const tex = this.boundTex(t >= C.TEXTURE_CUBE_MAP_POSITIVE_X && t <= C.TEXTURE_CUBE_MAP_NEGATIVE_Z ? C.TEXTURE_CUBE_MAP : t);
    const info = tex?.info;
    const f = this.texLevelFormat(t, l);
    if (!(info?.depth || info?.stencil || f === C.DEPTH_COMPONENT || f === C.DEPTH_STENCIL || ES_DEPTH_STENCIL.has(f))) return false;
    this.gl.error(C.INVALID_OPERATION, `${fn}: the texture has a depth / stencil format`);
    return true;
  }
  copyTexSubImage2D(t, l, xo, yo, x, y, w, h) {
    [t, l, xo, yo, x, y, w, h] = [t, l, xo, yo, x, y, w, h].map((v) => Math.trunc(Number(v)) || 0);
    if (this.copyDepthInvalid('copyTexSubImage2D', t, l)) return undefined;
    if (!this.copyOk('copyTexSubImage2D') || this.copySubComponentsInvalid(t, l) || this.copyFeedback('copyTexSubImage2D', t, l, 0)) return undefined;
    this.gl.glCopyTexSubImage2D(t, l, xo, yo, x, y, w, h);
    return undefined;
  }
  copyTexSubImage3D(t, l, xo, yo, zo, x, y, w, h) {
    if (!this.copyOk('copyTexSubImage3D') || this.copySubComponentsInvalid(t, l) || this.copyFeedback('copyTexSubImage3D', t, l, zo)) return undefined;
    this.gl.glCopyTexSubImage3D(t, l, xo, yo, zo, x, y, w, h);
    return undefined;
  }


  // -- samplers ------------------------------------------------------------------
  createSampler() { return this.handle('sampler', this.gl.glGenSamplers(1)[0], undefined, true); }
  deleteSampler(h) { if (h) { this.gl.glDeleteSamplers(1, [this.name(h)]); this.drop(h); } }
  isSampler(h) { return this.live(h) && this.gl.glIsSampler(this.name(h)); }
  bindSampler(u, h) { this.gl.glBindSampler(u, this.name(h)); }
  samplerParameteri(h, p, v) { if (this.texParamOk('samplerParameteri', p, v, true)) this.gl.glSamplerParameteri(this.name(h), p, Math.trunc(Number(v)) || 0); }
  samplerParameterf(h, p, v) { if (this.texParamOk('samplerParameterf', p, v, true)) this.gl.glSamplerParameterf(this.name(h), p, Number(v) || 0); }
  getSamplerParameter(h, p) {
    if (!this.texParamOk('getSamplerParameter', p, 0, true, true)) return null;
    const isFloat = p === C.TEXTURE_MIN_LOD || p === C.TEXTURE_MAX_LOD || p === ANISOTROPY;
    const [v, bad] = this.failed(() => (isFloat ? this.gl.glGetSamplerParameterfv(this.name(h), p) : this.gl.glGetSamplerParameteriv(this.name(h), p)));
    if (bad) return null;
    return Array.isArray(v) || ArrayBuffer.isView(v) ? v[0] : v;
  }

  // -- framebuffers ----------------------------------------------------------------
  createFramebuffer() { return this.handle('framebuffer', this.gl.glGenFramebuffers(1)[0], undefined, true); }
  deleteFramebuffer(h) { if (h) { this.gl.glDeleteFramebuffers(1, [this.name(h)]); this.drop(h); } }
  isFramebuffer(h) { return this.live(h) && this.gl.glIsFramebuffer(this.name(h)); }
  bindFramebuffer(t, h) {
    if (this.attrs.webgl1 && t !== C.FRAMEBUFFER) return this.gl.error(C.INVALID_ENUM, 'bindFramebuffer: invalid target');
    this.gl.glBindFramebuffer(t, this.name(h));
  }
  framebufferTexture2D(t, a, tt, h, l) {
    if (!this.attachmentOk('framebufferTexture2D', a)) return;
    // WebGL 1: only level 0 without OES_fbo_render_mipmap; FRAMEBUFFER is the only target.
    if (this.attrs.webgl1 && t !== C.FRAMEBUFFER) return this.gl.error(C.INVALID_ENUM, 'framebufferTexture2D: invalid target');
    if (this.attrs.webgl1 && l !== 0 && !this.enabledExtensions.has('OES_fbo_render_mipmap')) return this.gl.error(C.INVALID_VALUE, 'framebufferTexture2D: level must be 0');
    this.gl.glFramebufferTexture2D(t, a, tt, this.name(h), l);
    const name = this.name(h);
    this.recordDepthStencilPoint(a, h, Object.assign(() => this.gl.glFramebufferTexture2D(t, a, tt, name, l), { kind: 'texture' }));
  }
  /**
   * WebGL 1.0 section 6.6: DEPTH_ATTACHMENT, STENCIL_ATTACHMENT and DEPTH_STENCIL_ATTACHMENT are separate attachment
   * points (the GL framebuffer only has a depth and a stencil image, which DEPTH_STENCIL_ATTACHMENT sets both of):
   * the images attached at each point are kept here; when one point remains in use its image is attached to the GL
   * framebuffer again (removing a conflicting attachment restores the other one). checkFramebufferStatus applies the
   * format rules and reports more than one point in use as UNSUPPORTED.
   */
  recordDepthStencilPoint(a, h, reattach) {
    if (!this.attrs.webgl1) return;
    const key = a === C.DEPTH_ATTACHMENT ? 'depth' : a === C.STENCIL_ATTACHMENT ? 'stencil' : a === C.DEPTH_STENCIL_ATTACHMENT ? 'depthStencil' : null;
    const fb = this.gl.drawFramebuffer;
    if (!key || !fb || fb.name === 0) return;
    fb.webglDS ??= {};
    if (h) fb.webglDS[key] = { name: this.name(h), kind: reattachKind(a, reattach), reattach };
    else delete fb.webglDS[key];
    this.syncDepthStencilPoints(fb);
  }
  /** Attach the image of the only depth / stencil attachment point in use (see recordDepthStencilPoint). */
  syncDepthStencilPoints(fb) {
    const used = Object.values(fb.webglDS ?? {});
    if (used.length === 1) used[0].reattach();
  }
  /** A deleted renderbuffer / texture leaves the attachment points of the bound framebuffer (GL detached it). */
  dropDepthStencilPoints(name, kind) {
    const fb = this.gl.drawFramebuffer;
    if (!this.attrs.webgl1 || !fb?.webglDS) return;
    let changed = false;
    for (const k of Object.keys(fb.webglDS)) if (fb.webglDS[k].name === name && fb.webglDS[k].kind === kind) { delete fb.webglDS[k]; changed = true; }
    if (changed) this.syncDepthStencilPoints(fb);
  }
  framebufferTextureLayer(t, a, h, l, layer) { if (this.attachmentOk('framebufferTextureLayer', a)) this.gl.glFramebufferTextureLayer(t, a, this.name(h), l, layer); }
  framebufferRenderbuffer(t, a, rt, h) {
    if (this.attrs.webgl1 && t !== C.FRAMEBUFFER) { this.gl.error(C.INVALID_ENUM, 'framebufferRenderbuffer: invalid target'); return; }
    if (!this.attachmentOk('framebufferRenderbuffer', a)) return;
    this.gl.glFramebufferRenderbuffer(t, a, rt, this.name(h));
    const name = this.name(h);
    this.recordDepthStencilPoint(a, h, Object.assign(() => this.gl.glFramebufferRenderbuffer(t, a, rt, name), { kind: 'renderbuffer' }));
  }
  checkFramebufferStatus(t) {
    if (this.attrs.webgl1 && t !== C.FRAMEBUFFER) { this.gl.error(C.INVALID_ENUM, 'checkFramebufferStatus: invalid target'); return 0; }
    return this.gl.glCheckFramebufferStatus(t);
  }
  getFramebufferAttachmentParameter(t, a, p) {
    const gl = this.gl;
    const fn = 'getFramebufferAttachmentParameter';
    const targets = new Set(this.attrs.webgl1 ? [C.FRAMEBUFFER] : [C.FRAMEBUFFER, C.READ_FRAMEBUFFER, C.DRAW_FRAMEBUFFER]);
    if (!this.enumOk(fn, t, targets, 'target')) return null;
    const pnames = new Set(this.attrs.webgl1 ? FB_ATTACHMENT_PARAMS1 : FB_ATTACHMENT_PARAMS2);
    if (this.attrs.webgl1 && this.enabledExtensions.has('EXT_sRGB')) pnames.add(0x8210);
    if (this.attrs.webgl1 && (this.enabledExtensions.has('WEBGL_color_buffer_float') || this.enabledExtensions.has('EXT_color_buffer_half_float'))) pnames.add(0x8211);
    const fb = gl.glGetInteger(t === C.READ_FRAMEBUFFER ? C.READ_FRAMEBUFFER_BINDING : C.DRAW_FRAMEBUFFER_BINDING);
    // WebGL 1: the default framebuffer has no queryable attachments (INVALID_OPERATION).
    if (this.attrs.webgl1 && !fb) { gl.error(C.INVALID_OPERATION, `${fn}: the default framebuffer is bound`); return null; }
    // WebGL 1: one color attachment, and the default framebuffer cannot be queried.
    const atts = fb ? [C.DEPTH_ATTACHMENT, C.STENCIL_ATTACHMENT, C.DEPTH_STENCIL_ATTACHMENT] : this.attrs.webgl1 ? [] : [C.BACK, C.DEPTH, C.STENCIL];
    // (WebGL 1 with WEBGL_draw_buffers: its color attachments.)
    const nColor = this.attrs.webgl1 && !this.enabledExtensions.has('WEBGL_draw_buffers') ? 1 : gl.glGetInteger(C.MAX_COLOR_ATTACHMENTS);
    if (fb) for (let i = 0; i < nColor; i++) atts.push(C.COLOR_ATTACHMENT0 + i);
    // WebGL 2 (as native implementations and the library order it): with nothing attached to a framebuffer
    // object's attachment, any pname but OBJECT_TYPE / OBJECT_NAME, even an unknown one, is INVALID_OPERATION.
    if (!pnames.has(p) && !this.attrs.webgl1 && fb && atts.includes(a)
      && this.quiet(() => gl.glGetFramebufferAttachmentParameteriv(t, a, C.FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE)) === C.NONE) {
      gl.error(C.INVALID_OPERATION, `${fn}: no attachment`);
      return null;
    }
    if (!this.enumOk(fn, p, pnames)) return null;
    if (!this.enumOk(fn, a, new Set(atts), 'attachment')) return null;
    // WebGL forbids querying a single component type for combined depth/stencil.
    if (a === C.DEPTH_STENCIL_ATTACHMENT && p === C.FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE) {
      gl.error(C.INVALID_OPERATION, `${fn}: component type of a combined depth-stencil attachment`);
      return null;
    }
    // ES 2.0: with no attachment, only OBJECT_TYPE may be queried.
    if (this.attrs.webgl1 && p !== C.FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE
      && this.quiet(() => gl.glGetFramebufferAttachmentParameteriv(t, a, C.FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE)) === C.NONE) {
      gl.error(C.INVALID_ENUM, `${fn}: no attachment`);
      return null;
    }
    const [v, bad] = this.failed(() => this.fbAttachmentParam(t, a, p));
    return bad ? null : v;
  }
  fbAttachmentParam(t, a, p) {
    const gl = this.gl;
    if (p === C.FRAMEBUFFER_ATTACHMENT_OBJECT_NAME) {
      if (this.failed(() => gl.glGetFramebufferAttachmentParameteriv(t, a, C.FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE))[1]) return null;
      const type = gl.glGetFramebufferAttachmentParameteriv(t, a, C.FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE);
      const name = gl.glGetFramebufferAttachmentParameteriv(t, a, p);
      return type === C.TEXTURE ? this.handle('texture', name) : type === C.RENDERBUFFER ? this.handle('renderbuffer', name) : null;
    }
    const [v, bad] = this.failed(() => gl.glGetFramebufferAttachmentParameteriv(t, a, p));
    return bad ? null : v;
  }
  /** WebGL: COLOR_ATTACHMENTi beyond MAX_COLOR_ATTACHMENTS is an unknown enum (WebGL 1: beyond 0 without WEBGL_draw_buffers). */
  attachmentOk(fn, a) {
    if (this.attrs.webgl1 && a > C.COLOR_ATTACHMENT0 && a <= C.COLOR_ATTACHMENT0 + 31 && !this.enabledExtensions.has('WEBGL_draw_buffers')) {
      this.gl.error(C.INVALID_ENUM, `${fn}: invalid attachment`);
      return false;
    }
    if (a >= C.COLOR_ATTACHMENT0 && a <= C.COLOR_ATTACHMENT0 + 31 && a >= C.COLOR_ATTACHMENT0 + this.gl.glGetInteger(C.MAX_COLOR_ATTACHMENTS)) {
      this.gl.error(C.INVALID_ENUM, `${fn}: invalid attachment`);
      return false;
    }
    return true;
  }
  drawBuffers(bufs) {
    const gl = this.gl;
    // WebIDL sequence<GLenum>: undefined/NaN entries convert to 0 (NONE).
    bufs = Array.from(bufs, (b) => Number(b) >>> 0);
    const isColor = (b) => b >= C.COLOR_ATTACHMENT0 && b <= C.COLOR_ATTACHMENT0 + 31;
    // ES 3.0: an FBO's i-th draw buffer must be NONE or COLOR_ATTACHMENTi; the default framebuffer takes one of NONE/BACK.
    if (bufs.every((b) => b === C.NONE || b === C.BACK || isColor(b))) {
      const fbo = gl.drawFramebuffer.name !== 0;
      const bad = fbo ? bufs.some((b, i) => b !== C.NONE && b !== C.COLOR_ATTACHMENT0 + i && !(isColor(b) && b >= C.COLOR_ATTACHMENT0 + gl.maxColorAttachments))
        : bufs.length !== 1;
      if (bad && bufs.length <= gl.maxColorAttachments) return gl.error(C.INVALID_OPERATION, 'drawBuffers: invalid buffer order or count');
    }
    gl.glDrawBuffers(bufs.length, bufs);
  }
  readBuffer(b) {
    // ES 3.0: only BACK / NONE / COLOR_ATTACHMENTi are read buffer enums (GL's FRONT, LEFT, ... are not).
    if ([C.FRONT_LEFT, C.FRONT_RIGHT, C.BACK_LEFT, C.BACK_RIGHT, C.FRONT, C.LEFT, C.RIGHT, C.FRONT_AND_BACK].includes(b)) {
      return this.gl.error(C.INVALID_ENUM, 'readBuffer: invalid buffer');
    }
    this.gl.glReadBuffer(b);
  }
  blitFramebuffer(sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1, mask, filter) {
    const gl = this.gl;
    // WebGL 2: region extents must fit in a 32-bit signed integer.
    const big = (a, b) => Math.abs(b - a) > 0x7fffffff;
    if (big(sx0, sx1) || big(sy0, sy1) || big(dx0, dx1) || big(dy0, dy1)) return gl.error(C.INVALID_VALUE, 'blitFramebuffer: region size overflows');
    const rf = gl.readFramebuffer, df = gl.drawFramebuffer;
    if (rf.name !== 0 && df.name !== 0) {
      // WebGL 2.0: a missing source image is INVALID_OPERATION when the destination has one; with neither
      // there is nothing to copy.
      const readImg = rf.readBuffer !== C.NONE && !!rf.color[rf.readBuffer - C.COLOR_ATTACHMENT0];
      const drawImgs = df.drawBuffers.some((b, i) => b !== C.NONE && !!df.color[b - C.COLOR_ATTACHMENT0] && i < 8);
      if (mask & C.COLOR_BUFFER_BIT && !readImg) {
        if (drawImgs) return gl.error(C.INVALID_OPERATION, 'blitFramebuffer: read buffer has no image');
        mask &= ~C.COLOR_BUFFER_BIT;
      }
      for (const [bit, key] of [[C.DEPTH_BUFFER_BIT, 'depth'], [C.STENCIL_BUFFER_BIT, 'stencil']]) {
        if (mask & bit && !rf[key] && df[key]) return gl.error(C.INVALID_OPERATION, `blitFramebuffer: read framebuffer has no ${key} image`);
      }
    }
    if (this.blitSameImage(mask)) return gl.error(C.INVALID_OPERATION, 'blitFramebuffer: source and destination images are identical');
    if (this.blitMultisampleError(mask)) return gl.error(C.INVALID_OPERATION, 'blitFramebuffer: ES 3.0 multisample blit rules');
    gl.glBlitFramebuffer(sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1, mask, filter);
  }
  /**
   * ES 3.0 §4.3.3 (stricter than GL 4.6, which GL46 implements): the draw framebuffer may not be
   * multisampled, and a resolve needs identical read / draw color formats.
   */
  blitMultisampleError(mask) {
    const gl = this.gl;
    const r = gl.readFramebuffer, d = gl.drawFramebuffer;
    if (gl.checkFramebufferStatus(r) !== C.FRAMEBUFFER_COMPLETE || gl.checkFramebufferStatus(d) !== C.FRAMEBUFFER_COMPLETE) return false;
    if (gl.fbSamples(d) > 1) return true;
    if (gl.fbSamples(r) > 1 && (mask & C.COLOR_BUFFER_BIT) && r.readBuffer !== C.NONE) {
      const src = gl.fbImage(r, r.readBuffer);
      for (const b of d.drawBuffers) {
        if (b === C.NONE) continue;
        const dst = gl.fbImage(d, b);
        if (src && dst && src.internalFormat !== dst.internalFormat) return true;
      }
    }
    return false;
  }
  /** WebGL 2: blitting between the same image (same level/layer of an object) is INVALID_OPERATION. */
  blitSameImage(mask) {
    const gl = this.gl;
    const r = gl.readFramebuffer, d = gl.drawFramebuffer;
    if (gl.checkFramebufferStatus(r) !== C.FRAMEBUFFER_COMPLETE || gl.checkFramebufferStatus(d) !== C.FRAMEBUFFER_COMPLETE) return false;
    const same = (a, b) => !!a && !!b && (a.texture ?? a.renderbuffer) === (b.texture ?? b.renderbuffer) && a.level === b.level && a.layer === b.layer;
    if (mask & C.COLOR_BUFFER_BIT) {
      if (r.name === 0 && d.name === 0) return r.readBuffer !== C.NONE && d.drawBuffers.some((b) => b !== C.NONE);
      if (r.name !== 0 && d.name !== 0 && r.readBuffer !== C.NONE) {
        const src = r.color[r.readBuffer - C.COLOR_ATTACHMENT0];
        if (d.drawBuffers.some((b) => b !== C.NONE && same(src, d.color[b - C.COLOR_ATTACHMENT0]))) return true;
      }
    }
    if (r.name === 0 || d.name === 0) return false;
    if ((mask & C.DEPTH_BUFFER_BIT) && same(r.depth, d.depth)) return true;
    if ((mask & C.STENCIL_BUFFER_BIT) && same(r.stencil, d.stencil)) return true;
    return false;
  }
  invalidateFramebuffer(t, atts) { this.gl.glInvalidateFramebuffer(t, atts.length, atts); }
  invalidateSubFramebuffer(t, atts, x, y, w, h) { this.gl.glInvalidateSubFramebuffer(t, atts.length, atts, x, y, w, h); }
  /**
   * WebGL 2.0 section 5.x: clearBuffer source arrays must hold enough values after srcOffset, and a color
   * clear must match the draw buffer's type (float / signed / unsigned integer).
   */
  clearBufferOk(fn, kind, b, d, v, o) {
    const gl = this.gl;
    const need = b === C.COLOR ? 4 : 1;
    if (v.length - o < need) { gl.error(C.INVALID_VALUE, `${fn}: source array too small for srcOffset ${o}`); return false; }
    if (b !== C.COLOR) return true;
    const fb = gl.drawFramebuffer;
    const db = fb.drawBuffers?.[d];
    if (d < 0 || d >= gl.glGetInteger(C.MAX_DRAW_BUFFERS) || !db || db === C.NONE) return true; // the library reports invalid indices
    const k = this.drawBufferKind(fb, d);
    if (k && k !== kind) { gl.error(C.INVALID_OPERATION, `${fn}: draw buffer ${d} is not a ${kind} buffer`); return false; }
    return true;
  }
  /** Component kind ('float' | 'sint' | 'uint') of the image of draw buffer i, or null without one. */
  drawBufferKind(fb, i) {
    if (fb.name === 0) return fb.drawBuffers[i] === C.NONE ? null : 'float';
    const db = fb.drawBuffers[i];
    if (db === C.NONE || db === undefined) return null;
    const a = fb.color[db - C.COLOR_ATTACHMENT0];
    return a ? formatKind(attachmentFormat(a)) : null;
  }
  clearBufferfv(b, d, v, o = 0) { if (this.clearBufferOk('clearBufferfv', 'float', b, d, v, o)) this.gl.glClearBufferfv(b, d, Array.from(v).slice(o)); }
  clearBufferiv(b, d, v, o = 0) { if (this.clearBufferOk('clearBufferiv', 'sint', b, d, v, o)) this.gl.glClearBufferiv(b, d, Array.from(v).slice(o)); }
  clearBufferuiv(b, d, v, o = 0) { if (this.clearBufferOk('clearBufferuiv', 'uint', b, d, v, o)) this.gl.glClearBufferuiv(b, d, Array.from(v).slice(o)); }
  clearBufferfi(b, d, depth, s) { this.gl.glClearBufferfi(b, d, depth, s); }
  createRenderbuffer() { return this.handle('renderbuffer', this.gl.glGenRenderbuffers(1)[0], undefined, true); }
  deleteRenderbuffer(h) { if (h) { const n = this.name(h); this.gl.glDeleteRenderbuffers(1, [n]); this.dropDepthStencilPoints(n, 'renderbuffer'); this.drop(h); } }
  isRenderbuffer(h) { return this.live(h) && this.gl.glIsRenderbuffer(this.name(h)); }
  bindRenderbuffer(t, h) { this.gl.glBindRenderbuffer(t, this.name(h)); }
  /** ES 3.0 color-renderable internal format (with the enabled color-buffer extensions). */
  colorRenderable(f) {
    if (ES_COLOR_RENDERABLE.has(f)) return true;
    // WebGL 1: WEBGL_color_buffer_float (RGBA32F, the RGB / RGBA FLOAT textures of OES_texture_float), and
    // EXT_color_buffer_half_float (RGBA16F / RGB16F).
    // (Enabling OES_texture_(half_)float enables the color-buffer extension implicitly, as browsers do: the
    // conformance test requires RGBA half-float textures to be renderable when EXT_color_buffer_half_float is offered.)
    const e = (n) => this.enabledExtensions.has(n);
    if (this.attrs.webgl1 && (e('WEBGL_color_buffer_float') || e('OES_texture_float')) && (f === C.RGBA32F || f === C.RGB32F)) return true;
    if (this.attrs.webgl1 && (e('EXT_color_buffer_half_float') || e('OES_texture_half_float')) && (f === C.RGBA16F || f === C.RGB16F)) return true;
    if (this.enabledExtensions.has('EXT_color_buffer_float') && FLOAT_COLOR_RENDERABLE.has(f)) return true;
    if (this.enabledExtensions.has('EXT_color_buffer_half_float') && HALF_COLOR_RENDERABLE.has(f)) return true;
    return false;
  }
  renderbufferFormatValid(f) { return this.colorRenderable(f) || ES_DEPTH_STENCIL.has(f) || f === C.DEPTH_STENCIL; }
  rbStorage(fn, t, s, f, w, h) {
    const gl = this.gl;
    // WebGL 1's DEPTH_STENCIL renderbuffer format is DEPTH24_STENCIL8, single-sampled only.
    if (f === C.DEPTH_STENCIL && t === C.RENDERBUFFER) {
      if (s > 0) return gl.error(C.INVALID_OPERATION, `${fn}: DEPTH_STENCIL cannot be multisampled`);
      f = C.DEPTH24_STENCIL8;
      this.rbWebglFormat = C.DEPTH_STENCIL;
    } else this.rbWebglFormat = undefined;
    // WebGL 1 (ES 2.0) renderbuffer formats: RGBA4, RGB565, RGB5_A1, DEPTH_COMPONENT16, STENCIL_INDEX8, DEPTH_STENCIL
    // (+ SRGB8_ALPHA8_EXT with EXT_sRGB, float formats with the color buffer extensions).
    if (this.attrs.webgl1 && t === C.RENDERBUFFER && ![C.RGBA4, C.RGB565, C.RGB5_A1, C.DEPTH_COMPONENT16, C.STENCIL_INDEX8, C.DEPTH24_STENCIL8].includes(f)
      && !(f === C.SRGB8_ALPHA8 && this.enabledExtensions.has('EXT_sRGB'))
      && !((f === C.RGBA32F || f === C.RGB32F) && this.enabledExtensions.has('WEBGL_color_buffer_float'))
      && !((f === C.RGBA16F || f === C.RGB16F) && this.enabledExtensions.has('EXT_color_buffer_half_float'))) {
      return gl.error(C.INVALID_ENUM, `${fn}: invalid WebGL 1 renderbuffer format`);
    }
    if (t !== C.RENDERBUFFER) return gl.error(C.INVALID_ENUM, `${fn}: invalid target`);
    if (!this.renderbufferFormatValid(f)) return gl.error(C.INVALID_ENUM, `${fn}: format is not renderable`);
    if (s < 0 || w < 0 || h < 0) return gl.error(C.INVALID_VALUE, `${fn}: invalid size or samples`);
    if (s > 0 && ES_INTEGER_FORMATS.has(f)) return gl.error(C.INVALID_OPERATION, `${fn}: integer formats cannot be multisampled`);
    if (s > WEBGL_MAX_SAMPLES) return gl.error(C.INVALID_OPERATION, `${fn}: samples exceeds the maximum for the format (${WEBGL_MAX_SAMPLES})`);
    if (f === C.DEPTH_STENCIL) f = C.DEPTH24_STENCIL8; // WebGL's unsized DEPTH_STENCIL renderbuffer format
    const rb = gl.glGetInteger(C.RENDERBUFFER_BINDING);
    if (s === null) gl.glRenderbufferStorage(t, f, w, h);
    else gl.glRenderbufferStorageMultisample(t, s, f, w, h);
    if (rb) (this.rbFormats ??= new Map()).set(rb, this.rbWebglFormat);
  }
  renderbufferStorage(t, f, w, h) { this.rbStorage('renderbufferStorage', t, null, f, w, h); }
  renderbufferStorageMultisample(t, s, f, w, h) { this.rbStorage('renderbufferStorageMultisample', t, s, f, w, h); }
  getRenderbufferParameter(t, p) {
    const fn = 'getRenderbufferParameter';
    if (!this.enumOk(fn, t, new Set([C.RENDERBUFFER]), 'target') || !this.enumOk(fn, p, new Set(this.attrs.webgl1 ? RENDERBUFFER_PARAMS1 : RENDERBUFFER_PARAMS2))) return null;
    const [v, bad] = this.failed(() => this.gl.glGetRenderbufferParameteriv(t, p));
    if (!bad && p === C.RENDERBUFFER_INTERNAL_FORMAT && this.attrs.webgl1) return this.rbFormats?.get(this.gl.glGetInteger(C.RENDERBUFFER_BINDING)) ?? v;
    return bad ? null : v;
  }
  getInternalformatParameter(t, f, p) {
    if (t !== C.RENDERBUFFER || p !== C.SAMPLES || !(this.renderbufferFormatValid(f) || f === C.RGBA || f === C.RGB)) {
      this.gl.error(C.INVALID_ENUM, 'getInternalformatParameter: invalid target, pname or format');
      return null;
    }
    if (ES_INTEGER_FORMATS.has(f)) return new Int32Array(0);
    const v = this.gl.glGetInternalformativ(t, f === C.RGBA ? C.RGBA8 : f === C.RGB ? C.RGB8 : f, p);
    return new Int32Array((Array.isArray(v) ? v : [v]).filter((n) => n <= WEBGL_MAX_SAMPLES));
  }
  /** WebGL 2 / ES 3.0 readPixels restrictions on top of GL 4.6; true if an error was generated. */
  readPixelsInvalid(w, h, format, type, dst, dstOffset) {
    const gl = this.gl;
    // WebGL 1.0 §5.14.12: null pixels are INVALID_VALUE.
    if (this.attrs.webgl1 && (dst === null || dst === undefined)) { gl.error(C.INVALID_VALUE, 'readPixels: null pixels'); return true; }
    // WebGL 2 readPixels enums (GL 4.6 also takes depth/stencil formats, packed depth types, BGRA, ...).
    if (!READ_FORMATS.has(format) || !READ_TYPES.has(type)) { gl.error(C.INVALID_ENUM, 'readPixels: invalid format or type'); return true; }
    const pack = gl.bufferBindings.get(C.PIXEL_PACK_BUFFER);
    if (pack && typeof dst !== 'number') { gl.error(C.INVALID_OPERATION, 'readPixels: a pixel pack buffer is bound'); return true; }
    if (!pack && typeof dst === 'number') { gl.error(C.INVALID_OPERATION, 'readPixels: no pixel pack buffer bound'); return true; }
    if (typeof dst === 'number' && dst < 0) { gl.error(C.INVALID_VALUE, 'readPixels: negative offset'); return true; }
    if (w < 0 || h < 0) return false;
    // WebGL 2: pack rows may not overlap (PACK_ROW_LENGTH < width) nor skip past the row length.
    const ps = gl.packStore;
    if ((ps.rowLength > 0 && ps.rowLength < w) || ps.skipPixels + w > (ps.rowLength || w)) {
      gl.error(C.INVALID_OPERATION, 'readPixels: invalid pack parameters');
      return true;
    }
    // ALPHA is a WebGL read format but never matches a read buffer.
    if (format === 0x1906) { gl.error(C.INVALID_OPERATION, 'readPixels: invalid format'); return true; }
    if (formatTypeError(format, type)) return false; // the library reports these
    const fb = gl.readFramebuffer;
    if (gl.checkFramebufferStatus(fb) !== C.FRAMEBUFFER_COMPLETE) return false;
    if (fb.readBuffer === C.NONE) return false;
    const img = gl.fbImage(fb, fb.readBuffer);
    if (!img) return false;
    const kind = img.info.kind;
    const allowed = kind === 'sint' ? [[C.RGBA_INTEGER, C.INT]] : kind === 'uint' ? [[C.RGBA_INTEGER, C.UNSIGNED_INT]]
      : kind === 'float' ? [[C.RGBA, C.FLOAT]] : [[C.RGBA, C.UNSIGNED_BYTE]];
    if (img.internalFormat === C.RGB10_A2) allowed.push([C.RGBA, C.UNSIGNED_INT_2_10_10_10_REV]);
    // Plus the implementation-chosen pair (IMPLEMENTATION_COLOR_READ_FORMAT/TYPE).
    allowed.push([gl.glGetInteger(C.IMPLEMENTATION_COLOR_READ_FORMAT), gl.glGetInteger(C.IMPLEMENTATION_COLOR_READ_TYPE)]);
    if (!allowed.some(([f, t]) => f === format && t === type)) {
      gl.error(C.INVALID_OPERATION, 'readPixels: format/type not allowed for this read buffer');
      return true;
    }
    if (dst && typeof dst === 'object') {
      const ctor = dst.constructor?.name;
      const want = type === C.UNSIGNED_BYTE ? ['Uint8Array', 'Uint8ClampedArray'] : type === C.BYTE ? ['Int8Array'] : type === C.SHORT ? ['Int16Array']
        : type === C.INT ? ['Int32Array'] : type === C.FLOAT ? ['Float32Array']
        : [C.UNSIGNED_SHORT, C.HALF_FLOAT, C.UNSIGNED_SHORT_5_6_5, C.UNSIGNED_SHORT_4_4_4_4, C.UNSIGNED_SHORT_5_5_5_1].includes(type) ? ['Uint16Array'] : ['Uint32Array'];
      if (!want.includes(ctor)) {
        gl.error(C.INVALID_OPERATION, `readPixels: ${ctor} does not match the type`);
        return true;
      }
      const need = clientImageSize(w, h, 1, format, type, { ...gl.packStore, imageHeight: 0, skipImages: 0 });
      if (need > dst.byteLength - dstOffset * (dst.BYTES_PER_ELEMENT ?? 1)) {
        gl.error(C.INVALID_OPERATION, 'readPixels: destination too small');
        return true;
      }
    }
    return false;
  }
  async readPixels(x, y, w, h, format, type, dst, dstOffset = 0) {
    if (dst && typeof dst === 'object') {
      dstOffset = sourceOffset(dstOffset);
      if (dstOffset > (dst.BYTES_PER_ELEMENT ? dst.length : dst.byteLength)) { this.gl.error(C.INVALID_VALUE, 'readPixels: dstOffset is past the end of the view'); return undefined; }
    }
    if (this.readPixelsInvalid(w, h, format, type, dst, dstOffset)) return undefined;
    if (typeof dst === 'number') {
      if (this.xfbTargetConflict('readPixels', C.PIXEL_PACK_BUFFER)) return undefined;
      await this.gl.glReadPixels(x, y, w, h, format, type, dst);
      // The library copies identity-layout readbacks into the pack buffer on the GPU, which leaves the
      // buffer's CPU shadow stale (later PIXEL_UNPACK uploads from it then fail): the call is
      // asynchronous here anyway, so refresh the shadow from the GPU (a whole-buffer read does).
      const pb = this.gl.bufferBindings.get(C.PIXEL_PACK_BUFFER);
      if (pb?.shadow && !pb.shadowValid && pb.size && !pb.mapped) await this.gl.glGetBufferSubDataAsync(C.PIXEL_PACK_BUFFER, 0, pb.size, new Uint8Array(pb.size));
      return undefined;
    }
    const el = dst.BYTES_PER_ELEMENT ?? 1;
    // Bytes readPixels does not write (padding, skipped and out-of-framebuffer pixels) keep their values.
    const out = new Uint8Array(dst.buffer, dst.byteOffset + dstOffset * el, dst.byteLength - dstOffset * el).slice();
    await this.gl.glReadPixels(x, y, w, h, format, type, out);
    return { __out: out, offset: dstOffset * el };
  }

  // -- shaders & programs --------------------------------------------------------------
  createShader(type) {
    // WebGL has vertex and fragment shaders only.
    if (type !== C.VERTEX_SHADER && type !== C.FRAGMENT_SHADER) { this.gl.error(C.INVALID_ENUM, 'createShader: invalid shader type'); return null; }
    return this.handle('shader', this.gl.glCreateShader(type), undefined, true);
  }
  deleteShader(h) { if (h) this.gl.glDeleteShader(this.name(h)); }
  isShader(h) { return !!h && this.gl.glIsShader(this.name(h)); }
  shaderSource(h, src) { this.gl.glShaderSource(this.name(h), src); }
  compileShader(h) {
    const gl = this.gl;
    gl.glCompileShader(this.name(h));
    // WebGL's own shader restrictions (webgl-glsl.mjs), on shaders the ESSL compiler accepted.
    const s = gl.shadersAndPrograms?.get(this.name(h));
    if (!s) return;
    s.webgl = null;
    if (!s.compileStatus) return;
    const r = checkWebGLShader(s.source, { webgl1: !!this.attrs.webgl1, stage: s.type === C.VERTEX_SHADER ? 'vertex' : 'fragment', extensions: this.enabledExtensions,
      maxVertexUniformVectors: this.getParameter(0x8DFB), maxFragmentUniformVectors: this.getParameter(0x8DFD), maxVaryingVectors: this.getParameter(0x8DFC) });
    // Rust's compiler does not consume JavaScript validation hooks. Use the shared
    // type checker to enforce operator restrictions, retaining only hook errors.
    if (!r.error && gl.rustEngine && /[?,]/.test(s.source)) {
      const hooks = webglShaderHooks(!!this.attrs.webgl1);
      let operatorError;
      compileGLSL(s.source, s.type === C.VERTEX_SHADER ? 'vertex' : 'fragment', {
        defaultES: true,
        hooks: { operator(...args) {
          const error = hooks.operator(...args);
          if (error) operatorError = error;
          return error;
        } },
      });
      if (operatorError) r.error = `ERROR: ${operatorError}`;
    }
    if (r.error) {
      s.compileStatus = false;
      s.compiled = null;
      s.infoLog = `${r.error}\n`;
      return;
    }
    s.webgl = r;
  }
  getShaderParameter(h, p) {
    if (!this.enumOk('getShaderParameter', p, SHADER_PARAMS)) return null;
    const [v, bad] = this.failed(() => this.gl.glGetShaderiv(this.name(h), p));
    if (bad) return null;
    return p === C.COMPILE_STATUS || p === C.DELETE_STATUS ? !!v : v;
  }
  getShaderInfoLog(h) { return this.gl.glGetShaderInfoLog(this.name(h)); }
  getShaderSource(h) { return this.gl.glGetShaderSource(this.name(h)); }
  getShaderPrecisionFormat(st, pt) {
    const r = this.gl.glGetShaderPrecisionFormat(st, pt);
    return { rangeMin: r.range[0], rangeMax: r.range[1], precision: r.precision };
  }
  createProgram() { return this.handle('program', this.gl.glCreateProgram(), undefined, true); }
  deleteProgram(h) { if (h) this.gl.glDeleteProgram(this.name(h)); }
  isProgram(h) { return !!h && this.gl.glIsProgram(this.name(h)); }
  attachShader(p, s) { this.gl.glAttachShader(this.name(p), this.name(s)); }
  detachShader(p, s) { this.gl.glDetachShader(this.name(p), this.name(s)); }
  getAttachedShaders(p) { return this.gl.glGetAttachedShaders(this.name(p)).map((n) => this.handle('shader', n)); }
  linkProgram(p) {
    const gl = this.gl;
    if (p) this.linkCounts.set(this.name(p), (this.linkCounts.get(this.name(p)) ?? 0) + 1);
    gl.glLinkProgram(this.name(p));
    // WebGL: a program needs a vertex and a fragment shader (GL links vertex-only programs).
    const prog = gl.shadersAndPrograms?.get(this.name(p));
    // (The fragment shader source of the link: the shader may be detached / deleted afterwards.)
    if (prog) prog.webglFragSource = [...(prog.shaders ?? [])].find((x) => x.type === C.FRAGMENT_SHADER)?.source;
    if (prog?.linkStatus && prog.shaders) {
      // ESSL 1.00 section 4.6.4: varyings (and gl_FragCoord / gl_PointCoord) match the vertex shader's invariance.
      const sh = [...prog.shaders];
      const why = linkWebGLShaders(sh.find((x) => x.type === C.VERTEX_SHADER)?.webgl, sh.find((x) => x.type === C.FRAGMENT_SHADER)?.webgl);
      if (why) {
        prog.linkStatus = false;
        prog.infoLog = `WebGL: ${why}`;
      }
    }
    if (prog?.linkStatus && prog.shaders) {
      const types = new Set([...prog.shaders].map((s) => s.type));
      if (!types.has(C.VERTEX_SHADER) || !types.has(C.FRAGMENT_SHADER)) {
        prog.linkStatus = false;
        prog.infoLog = 'WebGL: a program needs a vertex shader and a fragment shader';
      }
    }
    // WebGL 1.0 §6.3 / 2.0: active attributes may not alias (bindAttribLocation onto the same location fails the
    // link, although ES 2.0 lets ESSL 1.00 vertex inputs alias).
    if (prog?.linkStatus && prog.layout?.attributes) {
      const used = new Map();
      for (const at of prog.layout.attributes) {
        if (at.location < 0 || at.name.startsWith('gl_') || at.referenced === false) continue;
        for (let l = at.location; l < at.location + attribLocations(at.type) * (at.size || 1); l++) {
          if (used.has(l)) {
            prog.linkStatus = false;
            prog.infoLog = `WebGL: attributes '${used.get(l)}' and '${at.name}' alias location ${l}`;
            return;
          }
          used.set(l, at.name);
        }
      }
    }
  }
  validateProgram(p) { this.gl.glValidateProgram(this.name(p)); }
  useProgram(p) { this.gl.glUseProgram(this.name(p)); }
  getProgramParameter(h, p) {
    if (!this.enumOk('getProgramParameter', p, new Set(this.attrs.webgl1 ? PROGRAM_PARAMS1 : PROGRAM_PARAMS2))) return null;
    const [v, bad] = this.failed(() => this.gl.glGetProgramiv(this.name(h), p));
    if (bad) return null;
    if (p === C.ACTIVE_UNIFORMS && typeof v === 'number') return v + this.builtinUniforms(h).length;
    return [C.LINK_STATUS, C.DELETE_STATUS, C.VALIDATE_STATUS].includes(p) ? !!v : v;
  }
  getProgramInfoLog(h) { return this.gl.glGetProgramInfoLog(this.name(h)); }
  /** WebGL: names longer than the identifier limit are INVALID_VALUE. */
  nameTooLong(fn, n) {
    if (String(n).length <= this.maxNameLength) return false;
    this.gl.error(C.INVALID_VALUE, `${fn}: name longer than ${this.maxNameLength} characters`);
    return true;
  }
  /** WebGL §6.20: names with characters outside the ESSL source character set are INVALID_VALUE. */
  nameInvalid(fn, n) {
    if (this.nameTooLong(fn, n)) return true;
    if (!/^[A-Za-z0-9_.+\-/*%<>[\](){}^|&~=!:;,? \t\n\v\f\r#]*$/.test(String(n))) {
      this.gl.error(C.INVALID_VALUE, `${fn}: name contains a character outside the ESSL character set`);
      return true;
    }
    return false;
  }
  bindAttribLocation(p, i, n) {
    if ((i >>> 0) >= this.param(C.MAX_VERTEX_ATTRIBS)) return this.gl.error(C.INVALID_VALUE, 'bindAttribLocation: index out of range');
    if (this.nameInvalid('bindAttribLocation', n)) return;
    // WebGL §6.21 / 2.0 §5.16: attributes cannot be bound to names with the reserved prefixes.
    if (/^(webgl_|_webgl_)/.test(String(n))) return this.gl.error(C.INVALID_OPERATION, 'bindAttribLocation: reserved name prefix');
    this.gl.glBindAttribLocation(this.name(p), i >>> 0, n);
  }
  getAttribLocation(p, n) { return this.nameInvalid('getAttribLocation', n) ? -1 : this.gl.glGetAttribLocation(this.name(p), n); }
  getFragDataLocation(p, n) { return this.gl.glGetFragDataLocation(this.name(p), n); }
  // (WebIDL GLuint arguments: ToNumber, then modulo 2^32.)
  getActiveAttrib(p, i) { return this.gl.glGetActiveAttrib(this.name(p), Number(i) >>> 0); }
  getActiveUniform(p, i) {
    i = Number(i) >>> 0;
    // ESSL built-in uniforms the program uses (gl_DepthRange) are active uniforms after the program's own.
    const extra = this.builtinUniforms(p);
    const own = extra.length ? this.gl.glGetProgramiv(this.name(p), C.ACTIVE_UNIFORMS) : 0;
    if (extra.length && typeof own === 'number' && i >= own && i < own + extra.length) return { name: extra[i - own], type: C.FLOAT, size: 1 };
    return this.gl.glGetActiveUniform(this.name(p), i);
  }
  /** The built-in uniforms a linked program's shaders use (ESSL 1.00 section 7.5: gl_DepthRange's members). */
  builtinUniforms(p) {
    const prog = p && this.gl.shadersAndPrograms?.get(this.name(p));
    if (!prog?.linkStatus || !prog.shaders) return [];
    const uses = [...prog.shaders].some((s) => /\bgl_DepthRange\b/.test(String(s.source).replace(/\/\/[^\n]*|\/\*[\s\S]*?\*\//g, '')));
    return uses ? ['gl_DepthRange.near', 'gl_DepthRange.far', 'gl_DepthRange.diff'] : [];
  }
  getUniformLocation(p, n) {
    if (this.nameInvalid('getUniformLocation', n)) return null;
    const loc = this.gl.glGetUniformLocation(this.name(p), n);
    if (loc < 0) return null;
    return this.handle('location', loc, { program: this.name(p), name: n, link: this.linkCounts.get(this.name(p)) ?? 0 });
  }
  getUniform(p, h) {
    const o = this.obj(h);
    const prog = this.name(p);
    // A location of another context or program: INVALID_OPERATION.
    if (!o || (o.extra?.program !== undefined && o.extra.program !== prog) || this.staleLocation(o)) { this.gl.error(C.INVALID_OPERATION, 'getUniform: location of another program'); return null; }
    const idx = this.gl.glGetProgramiv(prog, C.ACTIVE_UNIFORMS);
    const v = this.gl.glGetUniformfv(prog, o.name);
    // Determine the type for WebGL return conventions.
    let type = 0;
    for (let i = 0; i < idx; i++) {
      const a = this.gl.glGetActiveUniform(prog, i);
      const base = a.name.replace(/\[0\]$/, '');
      const nm = o.extra.name.replace(/\[0\]$/, '');
      if (a.name === o.extra.name || base === nm || (nm.startsWith(base + '[') && a.size > 1)) { type = a.type; break; }
    }
    const isInt = [C.INT, C.INT_VEC2, C.INT_VEC3, C.INT_VEC4].includes(type) || /SAMPLER/.test(constName(type));
    const isUint = [C.UNSIGNED_INT, C.UNSIGNED_INT_VEC2, C.UNSIGNED_INT_VEC3, C.UNSIGNED_INT_VEC4].includes(type);
    const isBool = [C.BOOL, C.BOOL_VEC2, C.BOOL_VEC3, C.BOOL_VEC4].includes(type);
    if (isBool) return v.length === 1 ? !!v[0] : v.map((x) => !!x);
    if (isInt) { const iv = this.gl.glGetUniformiv(prog, o.name); return iv.length === 1 ? iv[0] : new Int32Array(iv); }
    if (isUint) { const uv = this.gl.glGetUniformuiv(prog, o.name); return uv.length === 1 ? uv[0] : new Uint32Array(uv); }
    return v.length === 1 ? v[0] : new Float32Array(v);
  }
  getUniformIndices(p, names) { return this.gl.glGetUniformIndices(this.name(p), names.length, names); }
  getActiveUniforms(p, idx, pname) {
    if (!this.enumOk('getActiveUniforms', pname, ACTIVE_UNIFORM_PARAMS)) return null;
    const [v, bad] = this.failed(() => this.gl.glGetActiveUniformsiv(this.name(p), idx.length, idx, pname));
    if (bad) return null;
    return pname === C.UNIFORM_IS_ROW_MAJOR ? v.map((x) => !!x) : v;
  }
  getUniformBlockIndex(p, n) { return this.gl.glGetUniformBlockIndex(this.name(p), n); }
  getActiveUniformBlockName(p, i) {
    const prog = this.name(p);
    const [linked, notProgram] = this.failed(() => this.gl.glGetProgramiv(prog, C.LINK_STATUS));
    if (notProgram) return null;
    if (!linked) { this.gl.error(C.INVALID_OPERATION, 'getActiveUniformBlockName: program is not linked'); return null; }
    if (i >>> 0 !== i || i >= this.gl.glGetProgramiv(prog, C.ACTIVE_UNIFORM_BLOCKS)) { this.gl.error(C.INVALID_VALUE, 'getActiveUniformBlockName: invalid block index'); return null; }
    const [v, bad] = this.failed(() => this.gl.glGetActiveUniformBlockName(prog, i));
    return bad ? null : v;
  }
  getActiveUniformBlockParameter(p, i, pname) {
    if (!this.enumOk('getActiveUniformBlockParameter', pname, UNIFORM_BLOCK_PARAMS)) return null;
    const [v, bad] = this.failed(() => this.gl.glGetActiveUniformBlockiv(this.name(p), i, pname));
    if (bad) return null;
    if (pname === C.UNIFORM_BLOCK_ACTIVE_UNIFORM_INDICES) {
      // (a Rust-engine facade result is a bare number for a single index, and 0 for none)
      if (typeof v === 'number' && this.gl.rustEngine) return new Uint32Array(this.gl.glGetActiveUniformBlockiv(this.name(p), i, C.UNIFORM_BLOCK_ACTIVE_UNIFORMS) ? [v] : []);
      return new Uint32Array(v);
    }
    if (pname === C.UNIFORM_BLOCK_REFERENCED_BY_VERTEX_SHADER || pname === C.UNIFORM_BLOCK_REFERENCED_BY_FRAGMENT_SHADER) return !!v;
    return v;
  }
  uniformBlockBinding(p, i, b) { this.gl.glUniformBlockBinding(this.name(p), i, b); }
  transformFeedbackVaryings(p, v, mode) { this.gl.glTransformFeedbackVaryings(this.name(p), v.length, v, mode); }
  getTransformFeedbackVarying(p, i) { return this.gl.glGetTransformFeedbackVarying(this.name(p), i); }

  // -- uniforms -------------------------------------------------------------------------
  /** WebGL 1.0 section 5.14.10: locations of a program become invalid when it is linked again. */
  staleLocation(o) {
    return o.extra?.link !== undefined && o.extra.link !== (this.linkCounts.get(o.extra.program) ?? 0);
  }
  loc(h) {
    if (!h) return -1;
    const o = this.obj(h);
    // A location of another context, or of another program than the current one: INVALID_OPERATION (nothing set).
    if (!o || (o.extra?.program !== undefined && o.extra.program !== (this.gl.currentProgram?.name ?? 0)) || this.staleLocation(o)) {
      this.gl.error(C.INVALID_OPERATION, 'uniform: location of another program');
      return -2;
    }
    return o.name;
  }
  uniform1f(h, x) { this.gl.glUniform1f(this.loc(h), x); }
  uniform2f(h, x, y) { this.gl.glUniform2f(this.loc(h), x, y); }
  uniform3f(h, x, y, z) { this.gl.glUniform3f(this.loc(h), x, y, z); }
  uniform4f(h, x, y, z, w) { this.gl.glUniform4f(this.loc(h), x, y, z, w); }
  uniform1i(h, x) { this.gl.glUniform1i(this.loc(h), x); }
  uniform2i(h, x, y) { this.gl.glUniform2i(this.loc(h), x, y); }
  uniform3i(h, x, y, z) { this.gl.glUniform3i(this.loc(h), x, y, z); }
  uniform4i(h, x, y, z, w) { this.gl.glUniform4i(this.loc(h), x, y, z, w); }
  uniform1ui(h, x) { this.gl.glUniform1ui(this.loc(h), x); }
  uniform2ui(h, x, y) { this.gl.glUniform2ui(this.loc(h), x, y); }
  uniform3ui(h, x, y, z) { this.gl.glUniform3ui(this.loc(h), x, y, z); }
  uniform4ui(h, x, y, z, w) { this.gl.glUniform4ui(this.loc(h), x, y, z, w); }
  /**
   * WebGL uniform*v argument checks, in the order WebGL implementations apply them: a null location
   * is a no-op, a location of another program INVALID_OPERATION, then srcOffset / srcLength out of
   * bounds and an empty or non-multiple data size INVALID_VALUE. Returns the values or null.
   */
  uniformValues(fn, n, h, data, off = 0, len = 0, transpose = false) {
    if (!h) return null;
    const o = this.obj(h);
    if (!o || o.extra?.program !== this.gl.glGetInteger(C.CURRENT_PROGRAM)) {
      this.gl.error(C.INVALID_OPERATION, `${fn}: location is not from the current program`);
      return null;
    }
    if (transpose && this.attrs.webgl1) { this.gl.error(C.INVALID_VALUE, `${fn}: transpose must be false in WebGL 1`); return null; }
    const total = data.length ?? 0;
    off >>>= 0; len >>>= 0;
    if (off > total || (len && off + len > total)) { this.gl.error(C.INVALID_VALUE, `${fn}: srcOffset / srcLength out of bounds`); return null; }
    const arr = sliceArr(data, off, len);
    if (!arr.length || arr.length % n) { this.gl.error(C.INVALID_VALUE, `${fn}: data size is not a positive multiple of ${n}`); return null; }
    return arr;
  }
  uv(fn, n, h, data, off, len) {
    const arr = this.uniformValues(fn, n, h, data, off, len);
    if (arr) this.gl[fn](this.loc(h), arr.length / n, arr);
  }
  uniform1fv(h, d, o, l) { this.uv('glUniform1fv', 1, h, d, o, l); }
  uniform2fv(h, d, o, l) { this.uv('glUniform2fv', 2, h, d, o, l); }
  uniform3fv(h, d, o, l) { this.uv('glUniform3fv', 3, h, d, o, l); }
  uniform4fv(h, d, o, l) { this.uv('glUniform4fv', 4, h, d, o, l); }
  uniform1iv(h, d, o, l) { this.uv('glUniform1iv', 1, h, d, o, l); }
  uniform2iv(h, d, o, l) { this.uv('glUniform2iv', 2, h, d, o, l); }
  uniform3iv(h, d, o, l) { this.uv('glUniform3iv', 3, h, d, o, l); }
  uniform4iv(h, d, o, l) { this.uv('glUniform4iv', 4, h, d, o, l); }
  uniform1uiv(h, d, o, l) { this.uv('glUniform1uiv', 1, h, d, o, l); }
  uniform2uiv(h, d, o, l) { this.uv('glUniform2uiv', 2, h, d, o, l); }
  uniform3uiv(h, d, o, l) { this.uv('glUniform3uiv', 3, h, d, o, l); }
  uniform4uiv(h, d, o, l) { this.uv('glUniform4uiv', 4, h, d, o, l); }
  um(fn, n, h, t, data, off, len) {
    const arr = this.uniformValues(fn, n, h, data, off, len, !!t);
    if (arr) this.gl[fn](this.loc(h), arr.length / n, !!t, arr);
  }
  uniformMatrix2fv(h, t, d, o, l) { this.um('glUniformMatrix2fv', 4, h, t, d, o, l); }
  uniformMatrix3fv(h, t, d, o, l) { this.um('glUniformMatrix3fv', 9, h, t, d, o, l); }
  uniformMatrix4fv(h, t, d, o, l) { this.um('glUniformMatrix4fv', 16, h, t, d, o, l); }
  uniformMatrix2x3fv(h, t, d, o, l) { this.um('glUniformMatrix2x3fv', 6, h, t, d, o, l); }
  uniformMatrix3x2fv(h, t, d, o, l) { this.um('glUniformMatrix3x2fv', 6, h, t, d, o, l); }
  uniformMatrix2x4fv(h, t, d, o, l) { this.um('glUniformMatrix2x4fv', 8, h, t, d, o, l); }
  uniformMatrix4x2fv(h, t, d, o, l) { this.um('glUniformMatrix4x2fv', 8, h, t, d, o, l); }
  uniformMatrix3x4fv(h, t, d, o, l) { this.um('glUniformMatrix3x4fv', 12, h, t, d, o, l); }
  uniformMatrix4x3fv(h, t, d, o, l) { this.um('glUniformMatrix4x3fv', 12, h, t, d, o, l); }

  // -- vertex arrays & attributes ----------------------------------------------------------
  createVertexArray() { return this.handle('vao', this.gl.glGenVertexArrays(1)[0], undefined, true); }
  deleteVertexArray(h) { if (h) { this.gl.glDeleteVertexArrays(1, [this.name(h)]); this.drop(h); } }
  isVertexArray(h) { return this.live(h) && this.gl.glIsVertexArray(this.name(h)); }
  bindVertexArray(h) { this.gl.glBindVertexArray(this.name(h)); }
  // WebIDL GLuint index conversion (-1 -> 4294967295, NaN -> 0).
  enableVertexAttribArray(i) { this.gl.glEnableVertexAttribArray(i >>> 0); }
  disableVertexAttribArray(i) { this.gl.glDisableVertexAttribArray(i >>> 0); }
  /** WebGL 2 (section 6.4): stride and offset are multiples of the type size, stride <= 255. */
  attribPointerError(type, stride, offset) {
    const size = { [C.BYTE]: 1, [C.UNSIGNED_BYTE]: 1, [C.SHORT]: 2, [C.UNSIGNED_SHORT]: 2, [C.HALF_FLOAT]: 2 }[type] ?? 4;
    if (stride < 0 || stride > 255 || offset < 0) return C.INVALID_VALUE;
    if (stride % size || offset % size) return C.INVALID_OPERATION;
    return 0;
  }
  vertexAttribPointer(i, s, t, n, st, o) {
    i >>>= 0;
    // WebGL 1 (ES 2.0): BYTE, UNSIGNED_BYTE, SHORT, UNSIGNED_SHORT and FLOAT only.
    if (this.attrs.webgl1 && ![C.BYTE, C.UNSIGNED_BYTE, C.SHORT, C.UNSIGNED_SHORT, C.FLOAT].includes(t)) return this.gl.error(C.INVALID_ENUM, 'vertexAttribPointer: invalid type');
    const e = this.attribPointerError(t, st, o);
    if (e) return this.gl.error?.(e, 'vertexAttribPointer: invalid stride or offset');
    this.gl.glVertexAttribPointer(i, s, t, !!n, st, o);
  }
  vertexAttribIPointer(i, s, t, st, o) {
    i >>>= 0;
    const e = this.attribPointerError(t, st, o);
    if (e) return this.gl.error?.(e, 'vertexAttribIPointer: invalid stride or offset');
    this.gl.glVertexAttribIPointer(i, s, t, st, o);
  }
  vertexAttribDivisor(i, d) { this.gl.glVertexAttribDivisor(i, d); }
  vertexAttrib1f(i, x) { this.gl.glVertexAttrib1f(i, x); }
  vertexAttrib2f(i, x, y) { this.gl.glVertexAttrib2f(i, x, y); }
  vertexAttrib3f(i, x, y, z) { this.gl.glVertexAttrib3f(i, x, y, z); }
  vertexAttrib4f(i, x, y, z, w) { this.gl.glVertexAttrib4f(i, x, y, z, w); }
  /** WebGL: a vertexAttrib*v array shorter than the attribute size is INVALID_VALUE. */
  attribArrayOk(fn, v, n) {
    if (v && v.length >= n) return true;
    this.gl.error(C.INVALID_VALUE, `${fn}: array has fewer than ${n} elements`);
    return false;
  }
  vertexAttrib1fv(i, v) { if (this.attribArrayOk('vertexAttrib1fv', v, 1)) this.gl.glVertexAttrib1fv(i, v); }
  vertexAttrib2fv(i, v) { if (this.attribArrayOk('vertexAttrib2fv', v, 2)) this.gl.glVertexAttrib2fv(i, v); }
  vertexAttrib3fv(i, v) { if (this.attribArrayOk('vertexAttrib3fv', v, 3)) this.gl.glVertexAttrib3fv(i, v); }
  vertexAttrib4fv(i, v) { if (this.attribArrayOk('vertexAttrib4fv', v, 4)) this.gl.glVertexAttrib4fv(i, v); }
  vertexAttribI4i(i, x, y, z, w) { this.gl.glVertexAttribI4i(i, x, y, z, w); }
  vertexAttribI4ui(i, x, y, z, w) { this.gl.glVertexAttribI4ui(i, x, y, z, w); }
  vertexAttribI4iv(i, v) { if (this.attribArrayOk('vertexAttribI4iv', v, 4)) this.gl.glVertexAttribI4iv(i, v); }
  vertexAttribI4uiv(i, v) { if (this.attribArrayOk('vertexAttribI4uiv', v, 4)) this.gl.glVertexAttribI4uiv(i, v); }
  getVertexAttrib(i, p) {
    i = i === undefined ? 0 : i; // WebGL IDL: undefined -> GLuint 0
    if (i >= this.param(C.MAX_VERTEX_ATTRIBS)) { this.gl.error(C.INVALID_VALUE, 'getVertexAttrib: index out of range'); return null; }
    const vaParams = new Set(this.attrs.webgl1 ? VERTEX_ATTRIB_PARAMS1 : VERTEX_ATTRIB_PARAMS2);
    if (this.attrs.webgl1 && this.enabledExtensions.has('ANGLE_instanced_arrays')) vaParams.add(0x88FE);
    if (!this.enumOk('getVertexAttrib', p, vaParams)) return null;
    const kind = this.gl.currentAttribs?.[i]?.kind ?? 'float';
    const [v, bad] = this.failed(() => p === C.CURRENT_VERTEX_ATTRIB
      ? kind === 'sint' ? this.gl.glGetVertexAttribIiv(i, p)
        : kind === 'uint' ? this.gl.glGetVertexAttribIuiv(i, p)
          : this.gl.glGetVertexAttribfv(i, p)
      : this.gl.glGetVertexAttribiv(i, p));
    if (bad) return null;
    if (p === C.VERTEX_ATTRIB_ARRAY_BUFFER_BINDING) return this.handle('buffer', v);
    if ([C.VERTEX_ATTRIB_ARRAY_ENABLED, C.VERTEX_ATTRIB_ARRAY_NORMALIZED, C.VERTEX_ATTRIB_ARRAY_INTEGER].includes(p)) return !!v;
    if (p === C.CURRENT_VERTEX_ATTRIB) {
      return kind === 'sint' ? new Int32Array(v) : kind === 'uint' ? new Uint32Array(v.map((x) => x >>> 0)) : new Float32Array(v);
    }
    return v;
  }
  getVertexAttribOffset(i, p) { return this.gl.glGetVertexAttribPointerv(i, p); }

  // -- drawing ---------------------------------------------------------------------------
  /** WebGL: drawing with an enabled attribute array that has no buffer bound is INVALID_OPERATION. */
  attribsOk() {
    const gl = this.gl;
    for (let i = 0; i < 16; i++) {
      if (gl.glGetVertexAttribiv(i, C.VERTEX_ATTRIB_ARRAY_ENABLED) && !gl.glGetVertexAttribiv(i, C.VERTEX_ATTRIB_ARRAY_BUFFER_BINDING)) {
        this.pendingError ||= C.INVALID_OPERATION;
        return false;
      }
    }
    if (this.drawFeedback()) return false;
    return true;
  }
  /**
   * WebGL 2 §5.26 (ES 3.0 §4.4.3): sampling a texture level range [level_base, max sampled level] that contains
   * an image attached to the draw framebuffer is a feedback loop: INVALID_OPERATION.
   */
  drawFeedback() {
    const gl = this.gl;
    const fb = gl.drawFramebuffer;
    if (fb.name === 0) return false;
    const layout = gl.currentProgram?.layout;
    if (!layout || !layout.samplers.length) return false;
    // (Every attachment counts, whatever the draw buffers.)
    const atts = [...fb.color, fb.depth, fb.stencil].filter((a) => a && a.kind === 'texture');
    if (!atts.length) return false;
    for (const s of layout.samplers) {
      const tex = gl.textureUnits[s.unit]?.get(samplerTarget(s.type.dim, s.type.arrayed, s.type.ms));
      if (!tex || !atts.some((a) => a.texture === tex)) continue;
      const smp = gl.samplerUnits[s.unit];
      const params = smp ? { ...tex.params, ...smp.params, baseLevel: tex.params.baseLevel, maxLevel: tex.params.maxLevel } : tex.params;
      if (!gl.textureComplete(tex, params)) continue;
      const levels = tex.immutable ? (tex.immutableLevels || tex.levels) : Infinity;
      const base = tex.immutable ? Math.min(params.baseLevel, levels - 1) : params.baseLevel;
      const levelMax = tex.immutable ? Math.min(Math.max(base, params.maxLevel), levels - 1) : params.maxLevel;
      const b = tex.levelInfo[base];
      if (!b?.width) continue;
      const p = Math.floor(Math.log2(Math.max(b.width, b.height, tex.target === C.TEXTURE_3D ? b.depth : 1))) + base;
      const useMips = ![C.NEAREST, C.LINEAR].includes(params.minFilter);
      const maxSampled = useMips ? Math.min(p, levelMax) : base;
      if (atts.some((a) => a.texture === tex && a.level >= base && a.level <= maxSampled) && gl.checkFramebufferStatus(fb) === C.FRAMEBUFFER_COMPLETE) {
        gl.error(C.INVALID_OPERATION, 'draw: a texture being sampled is attached to the draw framebuffer (feedback loop)');
        return true;
      }
    }
    return false;
  }
  /** ES 3.0: indexed draws are not allowed while transform feedback is active and not paused. */
  xfbBlocksIndexed(fn) {
    const x = this.gl.currentTransformFeedback ?? this.gl.defaultTransformFeedback;
    if (x?.active && !x.paused) { this.gl.error(C.INVALID_OPERATION, `${fn}: indexed draw during transform feedback`); return true; }
    return false;
  }
  /**
   * WebGL 2.0 draw-time validation (sections 5.x) on top of GL: attribute types match their sources,
   * fragment outputs match the draw buffers, uniform blocks are backed by large enough buffers, and no
   * sampled texture image is also attached to the draw framebuffer (feedback loop).
   */
  drawOk(fn) {
    if (!this.attribsOk()) return false;
    const gl = this.gl;
    const prog = gl.currentProgram;
    // WebGL: drawing with a current program whose last link failed is INVALID_OPERATION (GL keeps the old executable).
    if (prog && !prog.linkStatus) { gl.error(C.INVALID_OPERATION, `${fn}: the current program failed to link`); return false; }
    const layout = prog?.linkStatus ? prog.layout : null;
    if (!layout) return true; // the library reports a missing / unlinked program
    const fail = (msg) => { gl.error(C.INVALID_OPERATION, `${fn}: ${msg}`); return false; };
    // WEBGL_draw_buffers: every enabled draw buffer with an image needs a fragment output (gl_FragColor writes buffer 0
    // only, unless the shader enables GL_EXT_draw_buffers, which broadcasts it).
    const dfb = gl.drawFramebuffer;
    // (Also the default framebuffer's back buffer.)
    if (this.attrs.webgl1 && dfb && this.enabledExtensions.has('WEBGL_draw_buffers') && [...(gl.glGetBooleanv?.(C.COLOR_WRITEMASK) ?? [1])].some(Boolean)) {
      const outs = fragOutputs(prog);
      if (outs !== 'all') {
        for (let i = 0; i < (dfb.drawBuffers?.length ?? 0); i++) {
          const b = dfb.drawBuffers[i];
          const has = dfb.name ? !!dfb.color[b - C.COLOR_ATTACHMENT0] : b === C.BACK;
          if (b !== C.NONE && has && !outs.has(i)) return fail(`draw buffer ${i} has no fragment shader output`);
        }
      }
    }
    // WebGL 1.0 §6.11 / 2.0 §5.x: with the stencil test on a framebuffer with stencil bits, the front and back
    // reference values (clamped), value masks and write masks must agree in those bits.
    if (gl.glIsEnabled(C.STENCIL_TEST)) {
      const sb = this.bits(0x0D57);
      if (sb > 0) {
        const m = (1 << sb) - 1;
        const ref = (pn) => Math.min(Math.max(gl.glGetInteger(pn), 0), m);
        if (ref(C.STENCIL_REF) !== ref(C.STENCIL_BACK_REF) || ((gl.glGetInteger(C.STENCIL_VALUE_MASK) ^ gl.glGetInteger(C.STENCIL_BACK_VALUE_MASK)) & m)
          || ((gl.glGetInteger(C.STENCIL_WRITEMASK) ^ gl.glGetInteger(C.STENCIL_BACK_WRITEMASK)) & m)) {
          return fail('front and back stencil references / masks differ');
        }
      }
    }
    const vao = gl.currentVertexArray;
    // The Rust facade queries all attributes for this getter. Snapshot once
    // while validating a draw; no vertex-array state changes inside this loop.
    const attribs = vao.attribs;
    for (const a of layout.attributes) {
      if (a.location < 0 || a.name.startsWith('gl_') || a.referenced === false) continue;
      const want = typeKind(a.type);
      for (let l = a.location; l < a.location + attribLocations(a.type) * (a.size || 1) && l < attribs.length; l++) {
        const at = attribs[l];
        const have = at.enabled ? (at.integer ? (UNSIGNED_TYPES.has(at.type) ? 'uint' : 'sint') : 'float') : gl.currentAttribs[l].kind;
        if (have !== want) return fail(`attribute '${a.name}' does not match the type of its vertex attribute source`);
      }
    }
    for (let i = 0; i < layout.uniformBlocks.length; i++) {
      const blk = layout.uniformBlocks[i];
      const bind = gl.uniformBufferBindings[prog.uboBindings[i] ?? blk.binding];
      if (!bind?.buffer) return fail(`uniform block '${blk.name}' is not backed by a buffer`);
      const avail = bind.size < 0 ? bind.buffer.size - bind.offset : Math.min(bind.size, bind.buffer.size - bind.offset);
      if (avail < blk.size) return fail(`uniform block '${blk.name}' is backed by a buffer that is too small`);
    }
    const fb = gl.drawFramebuffer;
    if (!this.attrs.webgl1 && !gl.glIsEnabled(C.RASTERIZER_DISCARD)) {
      const outs = new Map();
      for (const o of layout.fragOutputs) {
        const n = o.type.k === 'array' ? o.type.n : 1;
        for (let j = 0; j < n; j++) outs.set(o.location + j, typeKind(o.type.k === 'array' ? o.type.of : o.type));
      }
      for (let i = 0; i < fb.drawBuffers.length; i++) {
        const k = this.drawBufferKind(fb, i);
        if (!k) continue;
        const out = outs.get(i);
        if (out === k) continue;
        if (!out && !gl.blend[i].colorMask.some(Boolean)) continue;
        return fail(out ? `fragment output ${i} type does not match the draw buffer` : `draw buffer ${i} has no fragment shader output`);
      }
    }
    this.incompleteUnits = [];
    for (const smp of layout.samplers) {
      const target = smp.type.dim === '3D' ? C.TEXTURE_3D : smp.type.dim === 'Cube' ? C.TEXTURE_CUBE_MAP : smp.type.arrayed ? C.TEXTURE_2D_ARRAY : C.TEXTURE_2D;
      const tex = gl.textureUnits[smp.unit]?.get(target);
      if (!tex) continue;
      const p = tex.params;
      const sp = gl.samplerUnits[smp.unit]?.params;
      const minFilter = sp?.minFilter ?? p.minFilter;
      const magFilter = sp?.magFilter ?? p.magFilter;
      const compare = sp?.compareMode ?? p.compareMode;
      // WebGL 2.0 section 5.x: the sampler type must match the texture's component type.
      const f = tex.webglFormat ?? tex.levelInfo?.[p.baseLevel]?.internalFormat;
      if (!f) continue;
      // OES_texture_float_linear (WebGL 1 and 2) / OES_texture_half_float_linear (WebGL 1): float textures sampled with a
      // linear filter are incomplete without them.
      const linear = magFilter !== C.NEAREST || (minFilter !== C.NEAREST && minFilter !== C.NEAREST_MIPMAP_NEAREST);
      const f32 = [C.R32F, C.RG32F, C.RGB32F, C.RGBA32F].includes(f) || (LEGACY_FORMATS.has(f) && tex.webglType === C.FLOAT);
      const f16 = this.attrs.webgl1 && ([C.R16F, C.RG16F, C.RGB16F, C.RGBA16F].includes(f) || (LEGACY_FORMATS.has(f) && tex.webglType === C.HALF_FLOAT));
      if (linear && ((f32 && !this.enabledExtensions.has('OES_texture_float_linear')) || (f16 && !this.enabledExtensions.has('OES_texture_half_float_linear')))) {
        this.incompleteUnits.push([smp.unit, target]);
        continue;
      }
      // WebGL 1 (ES 2.0 §3.8.2): a non-power-of-two texture with a mipmap minification filter or a wrap mode other
      // than CLAMP_TO_EDGE is incomplete (samples as (0, 0, 0, 1)).
      const l0 = tex.levelInfo?.[0];
      if (this.attrs.webgl1 && l0 && (!isPow2(l0.width) || !isPow2(l0.height))
        && (![C.NEAREST, C.LINEAR].includes(minFilter) || (sp?.wrapS ?? p.wrapS) !== C.CLAMP_TO_EDGE || (sp?.wrapT ?? p.wrapT) !== C.CLAMP_TO_EDGE)) {
        this.incompleteUnits.push([smp.unit, target]);
        continue;
      }
      const ds = DEPTH_STENCIL_FORMATS.has(f);
      const stencilMode = ds && p.depthStencilMode === C.STENCIL_INDEX;
      const texKind = stencilMode ? 'uint' : DEPTH_FORMATS.has(f) || ds ? 'float' : formatKind(f);
      const smpKind = smp.type.s === 'int' ? 'sint' : smp.type.s;
      if (texKind !== smpKind) return fail(`sampler '${smp.glName}' type does not match the texture format`);
      // Shadow samplers sample only depth textures with TEXTURE_COMPARE_MODE COMPARE_REF_TO_TEXTURE, and
      // such textures only through shadow samplers.
      const comparing = (DEPTH_FORMATS.has(f) || ds) && !stencilMode && compare !== C.NONE;
      if (!!smp.type.shadow !== comparing) {
        return fail(smp.type.shadow ? `shadow sampler '${smp.glName}' needs a depth texture with COMPARE_REF_TO_TEXTURE`
          : `sampler '${smp.glName}' samples a depth texture with COMPARE_REF_TO_TEXTURE (needs a shadow sampler)`);
      }
      // ES 3.0 section 3.8.13: depth (without compare) and stencil textures are only complete with NEAREST filtering.
      // (WebGL 1 / WEBGL_depth_texture filters depth textures with LINEAR too.)
      const nearest = magFilter === C.NEAREST && (minFilter === C.NEAREST || minFilter === C.NEAREST_MIPMAP_NEAREST);
      if (!this.attrs.webgl1 && (stencilMode || ((DEPTH_FORMATS.has(f) || ds) && compare === C.NONE)) && !nearest) this.incompleteUnits.push([smp.unit, target]);
    }
    return true;
  }
  /** Run a draw with the textures of incompleteUnits unbound (sampled as incomplete textures). */
  withIncomplete(draw) {
    const units = this.incompleteUnits ?? [];
    if (!units.length) return draw();
    const gl = this.gl;
    const active = gl.glGetInteger(C.ACTIVE_TEXTURE);
    const saved = units.map(([u, t]) => [u, t, gl.textureUnits[u].get(t)]);
    for (const [u, t] of units) { gl.glActiveTexture(C.TEXTURE0 + u); gl.glBindTexture(t, 0); }
    try {
      draw();
    } finally {
      for (const [u, t, tex] of saved) { gl.glActiveTexture(C.TEXTURE0 + u); gl.glBindTexture(t, tex?.name ?? 0); }
      gl.glActiveTexture(active);
      this.incompleteUnits = [];
    }
  }
  // WebIDL: GLenum / GLint arguments convert undefined to 0.
  drawArrays(m, f, c) { if (this.xfbDrawOk('drawArrays', m >>> 0, c | 0, 1) && this.drawOk('drawArrays')) this.withIncomplete(() => { this.gl.glDrawArrays(m >>> 0, f | 0, c | 0); this.xfbDrawCommit(c | 0, 1); }); }
  /**
   * Index arguments: UNSIGNED_INT indices need OES_element_index_uint (WebGL 1); a negative offset is INVALID_VALUE;
   * with no ELEMENT_ARRAY_BUFFER bound or an offset that is not a multiple of the index size, INVALID_OPERATION.
   */
  indexTypeOk(fn, t, o = 0, c = 0) {
    const gl = this.gl;
    if (this.attrs.webgl1 && t === C.UNSIGNED_INT && !this.enabledExtensions.has('OES_element_index_uint')) {
      gl.error(C.INVALID_ENUM, `${fn}: UNSIGNED_INT indices need OES_element_index_uint`);
      return false;
    }
    const size = { [C.UNSIGNED_BYTE]: 1, [C.UNSIGNED_SHORT]: 2, [C.UNSIGNED_INT]: 4 }[t];
    if (!size) return true; // the library reports the type
    if (c < 0 || o < 0) { gl.error(C.INVALID_VALUE, `${fn}: negative count or offset`); return false; }
    if (!gl.currentVertexArray?.elementBuffer) { gl.error(C.INVALID_OPERATION, `${fn}: no element array buffer bound`); return false; }
    if (o % size) { gl.error(C.INVALID_OPERATION, `${fn}: offset is not a multiple of the index size`); return false; }
    return true;
  }
  drawElements(m, c, t, o) { if (this.indexTypeOk('drawElements', t >>> 0, o ?? 0, c | 0) && !this.xfbBlocksIndexed('drawElements') && this.xfbDrawOk('drawElements') && this.drawOk('drawElements')) this.withIncomplete(() => { this.gl.glDrawElements(m >>> 0, c | 0, t >>> 0, o ?? 0); this.xfbDrawCommit(c | 0, 1); }); }
  drawArraysInstanced(m, f, c, n) { if (this.xfbDrawOk('drawArraysInstanced', m >>> 0, c | 0, n | 0) && this.drawOk('drawArraysInstanced')) this.withIncomplete(() => { this.gl.glDrawArraysInstanced(m >>> 0, f | 0, c | 0, n | 0); this.xfbDrawCommit(c | 0, n | 0); }); }
  drawElementsInstanced(m, c, t, o, n) { if (this.indexTypeOk('drawElementsInstanced', t >>> 0, o ?? 0, c | 0) && !this.xfbBlocksIndexed('drawElementsInstanced') && this.xfbDrawOk('drawElementsInstanced') && this.drawOk('drawElementsInstanced')) this.withIncomplete(() => { this.gl.glDrawElementsInstanced(m >>> 0, c | 0, t >>> 0, o ?? 0, n | 0); this.xfbDrawCommit(c | 0, n | 0); }); }
  drawRangeElements(m, s, e, c, t, o) { if (!this.xfbBlocksIndexed('drawRangeElements') && this.xfbDrawOk('drawRangeElements') && this.drawOk('drawRangeElements')) this.withIncomplete(() => { this.gl.glDrawRangeElements(m >>> 0, s >>> 0, e >>> 0, c | 0, t >>> 0, o ?? 0); this.xfbDrawCommit(c | 0, 1); }); }

  // -- queries, sync, transform feedback ------------------------------------------------------
  createQuery() { return this.handle('query', this.gl.glGenQueries(1)[0], undefined, true); }
  deleteQuery(h) { if (h) { this.gl.glDeleteQueries(1, [this.name(h)]); this.drop(h); } }
  isQuery(h) { return this.live(h) && this.gl.glIsQuery(this.name(h)); }
  beginQuery(t, h) { this.gl.glBeginQuery(t, this.name(h)); }
  endQuery(t) { this.gl.glEndQuery(t); }
  getQuery(t, p) {
    if (![C.ANY_SAMPLES_PASSED, C.ANY_SAMPLES_PASSED_CONSERVATIVE, C.TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN].includes(t) || p !== C.CURRENT_QUERY) {
      this.gl.error(C.INVALID_ENUM, 'getQuery: invalid target or pname');
      return null;
    }
    return this.handle('query', this.gl.glGetQueryiv(t, p));
  }
  async getQueryParameter(h, p) {
    if (!h) throw new TypeError('getQueryParameter: query is null');
    const n = this.name(h);
    if (p !== C.QUERY_RESULT && p !== C.QUERY_RESULT_AVAILABLE) { this.gl.error(C.INVALID_ENUM, 'getQueryParameter: invalid pname'); return null; }
    const [qv, qbad] = this.failed(() => this.gl.glGetQueryObjectuiv(n, p));
    const value = qv instanceof Promise ? await qv : qv;
    if (qbad) return null;
    // WebGL 2: QUERY_RESULT is a GLuint; QUERY_RESULT_AVAILABLE is a boolean derived from the same value.
    return p === C.QUERY_RESULT_AVAILABLE ? !!Number(value) : Number(value);
  }
  fenceSync(c, f) { return this.handle('sync', this.gl.glFenceSync(c, f), undefined, true); }
  deleteSync(h) { if (h) { this.gl.glDeleteSync(this.name(h)); this.drop(h); } }
  isSync(h) { return this.live(h) && this.gl.glIsSync(this.name(h)); }
  async clientWaitSync(h, flags, timeout) {
    const n = this.name(h);
    // MAX_CLIENT_WAIT_TIMEOUT_WEBGL is 0.
    if (timeout > 0) { this.gl.error(C.INVALID_OPERATION, 'clientWaitSync: timeout exceeds MAX_CLIENT_WAIT_TIMEOUT_WEBGL'); return C.WAIT_FAILED; }
    const now = this.gl.glClientWaitSync(n, flags, 0);
    if (now === C.ALREADY_SIGNALED || timeout === 0) return now;
    return this.gl.glClientWaitSyncAsync(n);
  }
  waitSync(h, f, t) { this.gl.glWaitSync(this.name(h), f, t); }
  getSyncParameter(h, p) {
    if (!this.enumOk('getSyncParameter', p, SYNC_PARAMS)) return null;
    const [v, bad] = this.failed(() => this.gl.glGetSynciv(this.name(h), p));
    return bad ? null : v;
  }
  createTransformFeedback() { return this.handle('xfb', this.gl.glGenTransformFeedbacks(1)[0], undefined, true); }
  deleteTransformFeedback(h) { if (h && !this.failed(() => this.gl.glDeleteTransformFeedbacks(1, [this.name(h)]))[1]) this.drop(h); }
  isTransformFeedback(h) { return this.live(h) && this.gl.glIsTransformFeedback(this.name(h)); }
  bindTransformFeedback(t, h) { this.gl.glBindTransformFeedback(t, this.name(h)); }
  endTransformFeedback() { this.gl.glEndTransformFeedback(); }
  pauseTransformFeedback() { this.gl.glPauseTransformFeedback(); }
  resumeTransformFeedback() { this.gl.glResumeTransformFeedback(); }

  /**
   * Texture upload from a DOM source, already decoded to RGBA8 (top row first) by the proxy, with the
   * UNPACK_FLIP_Y / PREMULTIPLY / sub-rectangle rules applied. params: texImage2D [target, level,
   * internalformat, format, type], texSubImage2D [target, level, x, y, format, type], texImage3D
   * [target, level, internalformat, format, type], texSubImage3D [target, level, x, y, z, format, type].
   * The call is first validated / allocated with the original format and type; the pixels are then
   * written as RGBA / UNSIGNED_BYTE (GL converts to the texture's format).
   */
  domUploadAllowed() {
    if (this.gl.glGetInteger(C.PIXEL_UNPACK_BUFFER_BINDING)) {
      this.pendingError ||= C.INVALID_OPERATION;
      return false;
    }
    return true;
  }
  domUpload(kind, params, data, w, h, d) {
    const gl = this.gl;
    if (!this.domUploadAllowed()) return;
    if (!this.attrs.webgl1) {
      // WebGL 2.0 §3.7.6 table: the internalformat/format/type combinations allowed with DOM sources.
      const sub = kind.startsWith('texSub');
      const [tgt, lvl] = params;
      const internal = sub ? this.texLevelFormat(tgt, lvl) : params[2];
      const format = params[params.length - 2], type = params[params.length - 1];
      if (internal && this.esTexCombinationInvalid(kind, internal, format, type)) return;
      const listed = (i) => DOM_TEX_COMBOS.get(i)?.some(([f, t]) => f === format && t === type);
      // (Sub-uploads: the level's format may be the sized form of an unsized internalformat.)
      if (internal && isKnownInternalFormat(internal) && !listed(internal) && !(sub && (listed(C.RGBA) || listed(C.RGB)))) {
        gl.error(C.INVALID_VALUE, `${kind}: internalformat/format/type combination not allowed with a DOM source`);
        return;
      }
    }
    let target, level, x = 0, y = 0, z = 0, format, type;
    if (kind === 'texImage2D') {
      let internal;
      [target, level, internal, format, type] = params;
      this.texImage2D(target, level, internal, w, h, 0, format, type, null);
    } else if (kind === 'texImage3D') {
      let internal;
      [target, level, internal, format, type] = params;
      this.texImage3D(target, level, internal, w, h, d, 0, format, type, null);
    } else if (kind === 'texSubImage2D') {
      [target, level, x, y, format, type] = params;
      if (this.webgl1TexInvalid('texSubImage2D', level, format, format, type, w, h, true, target)) return;
      // WebGL 1 extension enums (HALF_FLOAT_OES, EXT_sRGB formats).
      if (type === 0x8D61) type = C.HALF_FLOAT;
      if (format === 0x8C40 || format === 0x8C42) format = format === 0x8C40 ? C.RGB : C.RGBA;
      gl.glTexSubImage2D(target, level, x, y, 0, 0, LEGACY_FORMATS.has(format) ? C.RGBA : format, type, null);
    } else {
      [target, level, x, y, z, format, type] = params;
      gl.glTexSubImage3D(target, level, x, y, z, 0, 0, 0, LEGACY_FORMATS.has(format) ? C.RGBA : format, type, null);
    }
    const err = gl.glGetError();
    if (err) { this.pendingError ||= err; return; }
    if (!w || !h || !d) return;
    // Pixels as RGBA / UNSIGNED_BYTE, or the component subset of a legacy LUMINANCE/ALPHA texture.
    let upFormat = C.RGBA;
    let px = data;
    // 16-bit sources arrive as floats (for formats with more than 8 bits per channel).
    const upType = data instanceof Float32Array ? C.FLOAT : C.UNSIGNED_BYTE;
    if (format === 0x1909 || format === 0x1906 || format === 0x190A) {
      // Legacy textures are stored as RGBA with L in red and A in alpha (see legacyUpload).
      const one = upType === C.FLOAT ? 1 : 255;
      px = new data.constructor(data.length);
      for (let i = 0; i < data.length; i += 4) {
        px[i] = format === 0x1906 ? 0 : data[i];
        px[i + 3] = format === 0x1909 ? one : data[i + 3];
      }
    } else if ([0x8d94, 0x8228, 0x8d98, 0x8d99].includes(format)) {
      upFormat = 0x8d99; // RGBA_INTEGER
    }
    // Packed 16-bit types: the browser converts the source to that type, dropping the low bits of each channel.
    const bits = type === C.UNSIGNED_SHORT_4_4_4_4 ? [4, 4, 4, 4] : type === C.UNSIGNED_SHORT_5_5_5_1 ? [5, 5, 5, 1]
      : type === C.UNSIGNED_SHORT_5_6_5 ? [5, 6, 5, 0] : null;
    if (bits) {
      px = px === data ? new data.constructor(data) : px;
      const full = upType === C.FLOAT ? 1 : 255;
      for (let i = 0; i < px.length; i += 4) {
        for (let k = 0; k < 4; k++) {
          if (!bits[k]) continue;
          const m = (1 << bits[k]) - 1;
          const q = Math.round((px[i + k] / full) * m);
          px[i + k] = upType === C.FLOAT ? q / m : Math.round((q * 255) / m);
        }
      }
    }
    const saved = [C.UNPACK_ALIGNMENT, C.UNPACK_ROW_LENGTH, C.UNPACK_IMAGE_HEIGHT, C.UNPACK_SKIP_PIXELS, C.UNPACK_SKIP_ROWS, C.UNPACK_SKIP_IMAGES]
      .map((p) => [p, gl.glGetInteger(p)]);
    for (const [p] of saved) gl.glPixelStorei(p, p === C.UNPACK_ALIGNMENT ? 1 : 0);
    if (kind.endsWith('3D')) gl.glTexSubImage3D(target, level, x, y, z, w, h, d, upFormat, upType, px);
    else gl.glTexSubImage2D(target, level, x, y, w, h, upFormat, upType, px);
    for (const [p, v] of saved) gl.glPixelStorei(p, v);
    const e2 = gl.glGetError();
    if (e2) this.pendingError ||= e2;
  }
}

// -- WebGL enum tables (WebGL accepts only ES enums; GL 4.6 accepts many more) ---------------
const WEBGL1_CAPS = new Set([C.BLEND, C.CULL_FACE, C.DEPTH_TEST, C.DITHER, C.POLYGON_OFFSET_FILL, C.SAMPLE_ALPHA_TO_COVERAGE, C.SAMPLE_COVERAGE,
  C.SCISSOR_TEST, C.STENCIL_TEST]);
const WEBGL2_CAPS = new Set([...WEBGL1_CAPS, C.RASTERIZER_DISCARD]);
const WEBGL1_PIXEL_STORE = new Set([C.PACK_ALIGNMENT, C.UNPACK_ALIGNMENT, 0x9240, 0x9241, 0x9243]);
const WEBGL2_PIXEL_STORE = new Set([...WEBGL1_PIXEL_STORE, C.PACK_ROW_LENGTH, C.PACK_SKIP_PIXELS, C.PACK_SKIP_ROWS, C.UNPACK_ROW_LENGTH,
  C.UNPACK_IMAGE_HEIGHT, C.UNPACK_SKIP_PIXELS, C.UNPACK_SKIP_ROWS, C.UNPACK_SKIP_IMAGES]);
/** WebGL constants that are not getParameter pnames although GL 4.6 accepts them. */
const NOT_GET_PARAMETER = new Set([C.TEXTURE_2D, C.TEXTURE_CUBE_MAP, C.TEXTURE_3D, C.TEXTURE_2D_ARRAY]);
const WEBGL1_TEX_TARGETS = new Set([C.TEXTURE_2D, C.TEXTURE_CUBE_MAP]);
const WEBGL2_TEX_TARGETS = new Set([...WEBGL1_TEX_TARGETS, C.TEXTURE_3D, C.TEXTURE_2D_ARRAY]);
const SAMPLER_PARAMS = [C.TEXTURE_MAG_FILTER, C.TEXTURE_MIN_FILTER, C.TEXTURE_WRAP_S, C.TEXTURE_WRAP_T, C.TEXTURE_WRAP_R,
  C.TEXTURE_MIN_LOD, C.TEXTURE_MAX_LOD, C.TEXTURE_COMPARE_MODE, C.TEXTURE_COMPARE_FUNC];
const WEBGL1_TEX_PARAMS = [C.TEXTURE_MAG_FILTER, C.TEXTURE_MIN_FILTER, C.TEXTURE_WRAP_S, C.TEXTURE_WRAP_T];
const WEBGL2_TEX_PARAMS = [...SAMPLER_PARAMS, C.TEXTURE_BASE_LEVEL, C.TEXTURE_MAX_LEVEL];
const TEX_GET_ONLY = [C.TEXTURE_IMMUTABLE_FORMAT, C.TEXTURE_IMMUTABLE_LEVELS];
const ANISOTROPY = 0x84FE;
const DEPTH_STENCIL_TEXTURE_MODE = 0x90EA; // WEBGL_stencil_texturing
const COMPARE_FUNCS = [C.NEVER, C.LESS, C.EQUAL, C.LEQUAL, C.GREATER, C.NOTEQUAL, C.GEQUAL, C.ALWAYS];
/** Valid values of the enum-valued texture/sampler parameters. */
const TEX_PARAM_VALUES = {
  [C.TEXTURE_MAG_FILTER]: new Set([C.NEAREST, C.LINEAR]),
  [C.TEXTURE_MIN_FILTER]: new Set([C.NEAREST, C.LINEAR, C.NEAREST_MIPMAP_NEAREST, C.LINEAR_MIPMAP_NEAREST, C.NEAREST_MIPMAP_LINEAR, C.LINEAR_MIPMAP_LINEAR]),
  [C.TEXTURE_WRAP_S]: new Set([C.REPEAT, C.CLAMP_TO_EDGE, C.MIRRORED_REPEAT]),
  [C.TEXTURE_WRAP_T]: new Set([C.REPEAT, C.CLAMP_TO_EDGE, C.MIRRORED_REPEAT]),
  [C.TEXTURE_WRAP_R]: new Set([C.REPEAT, C.CLAMP_TO_EDGE, C.MIRRORED_REPEAT]),
  [C.TEXTURE_COMPARE_MODE]: new Set([C.NONE, C.COMPARE_REF_TO_TEXTURE]),
  [C.TEXTURE_COMPARE_FUNC]: new Set(COMPARE_FUNCS),
  [DEPTH_STENCIL_TEXTURE_MODE]: new Set([0x1902 /* DEPTH_COMPONENT */, 0x1901 /* STENCIL_INDEX */]),
};
const PROGRAM_PARAMS1 = [C.DELETE_STATUS, C.LINK_STATUS, C.VALIDATE_STATUS, C.ATTACHED_SHADERS, C.ACTIVE_ATTRIBUTES, C.ACTIVE_UNIFORMS];
const PROGRAM_PARAMS2 = [...PROGRAM_PARAMS1, C.ACTIVE_UNIFORM_BLOCKS, C.TRANSFORM_FEEDBACK_VARYINGS, C.TRANSFORM_FEEDBACK_BUFFER_MODE];
const SHADER_PARAMS = new Set([C.DELETE_STATUS, C.COMPILE_STATUS, C.SHADER_TYPE]);
const RENDERBUFFER_PARAMS1 = [C.RENDERBUFFER_WIDTH, C.RENDERBUFFER_HEIGHT, C.RENDERBUFFER_INTERNAL_FORMAT, C.RENDERBUFFER_RED_SIZE,
  C.RENDERBUFFER_GREEN_SIZE, C.RENDERBUFFER_BLUE_SIZE, C.RENDERBUFFER_ALPHA_SIZE, C.RENDERBUFFER_DEPTH_SIZE, C.RENDERBUFFER_STENCIL_SIZE];
const RENDERBUFFER_PARAMS2 = [...RENDERBUFFER_PARAMS1, C.RENDERBUFFER_SAMPLES];
const VERTEX_ATTRIB_PARAMS1 = [C.VERTEX_ATTRIB_ARRAY_BUFFER_BINDING, C.VERTEX_ATTRIB_ARRAY_ENABLED, C.VERTEX_ATTRIB_ARRAY_SIZE,
  C.VERTEX_ATTRIB_ARRAY_STRIDE, C.VERTEX_ATTRIB_ARRAY_TYPE, C.VERTEX_ATTRIB_ARRAY_NORMALIZED, C.CURRENT_VERTEX_ATTRIB];
const VERTEX_ATTRIB_PARAMS2 = [...VERTEX_ATTRIB_PARAMS1, C.VERTEX_ATTRIB_ARRAY_DIVISOR, C.VERTEX_ATTRIB_ARRAY_INTEGER];
const SYNC_PARAMS = new Set([C.OBJECT_TYPE, C.SYNC_STATUS, C.SYNC_CONDITION, C.SYNC_FLAGS]);
const ACTIVE_UNIFORM_PARAMS = new Set([C.UNIFORM_TYPE, C.UNIFORM_SIZE, C.UNIFORM_BLOCK_INDEX, C.UNIFORM_OFFSET, C.UNIFORM_ARRAY_STRIDE,
  C.UNIFORM_MATRIX_STRIDE, C.UNIFORM_IS_ROW_MAJOR]);
const UNIFORM_BLOCK_PARAMS = new Set([C.UNIFORM_BLOCK_BINDING, C.UNIFORM_BLOCK_DATA_SIZE, C.UNIFORM_BLOCK_ACTIVE_UNIFORMS,
  C.UNIFORM_BLOCK_ACTIVE_UNIFORM_INDICES, C.UNIFORM_BLOCK_REFERENCED_BY_VERTEX_SHADER, C.UNIFORM_BLOCK_REFERENCED_BY_FRAGMENT_SHADER]);
const BUFFER_PARAMS = new Set([C.BUFFER_SIZE, C.BUFFER_USAGE]);
const FB_ATTACHMENT_PARAMS1 = [C.FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE, C.FRAMEBUFFER_ATTACHMENT_OBJECT_NAME, C.FRAMEBUFFER_ATTACHMENT_TEXTURE_LEVEL,
  C.FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE];
const FB_ATTACHMENT_PARAMS2 = [...FB_ATTACHMENT_PARAMS1, C.FRAMEBUFFER_ATTACHMENT_RED_SIZE, C.FRAMEBUFFER_ATTACHMENT_GREEN_SIZE,
  C.FRAMEBUFFER_ATTACHMENT_BLUE_SIZE, C.FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE, C.FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE, C.FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE,
  C.FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE, C.FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING, C.FRAMEBUFFER_ATTACHMENT_TEXTURE_LAYER];

/** WebGL 2 buffer binding points -> their binding query. */
const BUFFER_TARGET_BINDING = {
  [C.ARRAY_BUFFER]: C.ARRAY_BUFFER_BINDING, [C.ELEMENT_ARRAY_BUFFER]: C.ELEMENT_ARRAY_BUFFER_BINDING,
  [C.COPY_READ_BUFFER]: C.COPY_READ_BUFFER_BINDING, [C.COPY_WRITE_BUFFER]: C.COPY_WRITE_BUFFER_BINDING,
  [C.PIXEL_PACK_BUFFER]: C.PIXEL_PACK_BUFFER_BINDING, [C.PIXEL_UNPACK_BUFFER]: C.PIXEL_UNPACK_BUFFER_BINDING,
  [C.TRANSFORM_FEEDBACK_BUFFER]: C.TRANSFORM_FEEDBACK_BUFFER_BINDING, [C.UNIFORM_BUFFER]: C.UNIFORM_BUFFER_BINDING,
};
const BUFFER_TARGETS = new Set(Object.keys(BUFFER_TARGET_BINDING).map(Number));
const WEBGL1_BUFFER_TARGETS = new Set([C.ARRAY_BUFFER, C.ELEMENT_ARRAY_BUFFER]);
const WEBGL1_USAGES = new Set([C.STREAM_DRAW, C.STATIC_DRAW, C.DYNAMIC_DRAW]);
const WEBGL1_BLEND_EQUATIONS = new Set([C.FUNC_ADD, C.FUNC_SUBTRACT, C.FUNC_REVERSE_SUBTRACT]);
const WEBGL2_BLEND_EQUATIONS = new Set([...WEBGL1_BLEND_EQUATIONS, C.MIN, C.MAX]);
/**
 * WebGL extensions layered on GL46 features: constants and methods of the extension object, the ESSL
 * extensions they enable (`glsl`), the WebGPU feature they need, and compressed formats they add.
 */
const S3TC = [0x83F0, 0x83F1, 0x83F2, 0x83F3];
const S3TC_SRGB = [0x8C4C, 0x8C4D, 0x8C4E, 0x8C4F];
const RGTC = [0x8DBB, 0x8DBC, 0x8DBD, 0x8DBE];
const EXTENSIONS = {
  // WebGL 1 only (core in WebGL 2).
  ANGLE_instanced_arrays: { webgl1: true, consts: { VERTEX_ATTRIB_ARRAY_DIVISOR_ANGLE: 0x88FE },
    methods: ['drawArraysInstancedANGLE', 'drawElementsInstancedANGLE', 'vertexAttribDivisorANGLE'] },
  OES_vertex_array_object: { webgl1: true, consts: { VERTEX_ARRAY_BINDING_OES: 0x85B5 },
    methods: ['createVertexArrayOES', 'deleteVertexArrayOES', 'isVertexArrayOES', 'bindVertexArrayOES'] },
  OES_element_index_uint: { webgl1: true },
  OES_standard_derivatives: { webgl1: true, glsl: ['GL_OES_standard_derivatives'], consts: { FRAGMENT_SHADER_DERIVATIVE_HINT_OES: 0x8B8B } },
  OES_texture_float: { webgl1: true },
  OES_texture_half_float: { webgl1: true, consts: { HALF_FLOAT_OES: 0x8D61 } },
  OES_texture_half_float_linear: { webgl1: true },
  OES_fbo_render_mipmap: { webgl1: true },
  WEBGL_depth_texture: { webgl1: true, consts: { UNSIGNED_INT_24_8_WEBGL: 0x84FA } },
  EXT_sRGB: { webgl1: true, consts: { SRGB_EXT: 0x8C40, SRGB_ALPHA_EXT: 0x8C42, SRGB8_ALPHA8_EXT: 0x8C43, FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING_EXT: 0x8210 } },
  EXT_blend_minmax: { webgl1: true, consts: { MIN_EXT: 0x8007, MAX_EXT: 0x8008 } },
  EXT_frag_depth: { webgl1: true, glsl: ['GL_EXT_frag_depth'] },
  EXT_shader_texture_lod: { webgl1: true, glsl: ['GL_EXT_shader_texture_lod'] },
  WEBGL_color_buffer_float: { webgl1: true, consts: { RGBA32F_EXT: 0x8814, FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE_EXT: 0x8211, UNSIGNED_NORMALIZED_EXT: 0x8C17 } },
  WEBGL_draw_buffers: { webgl1: true, glsl: ['GL_EXT_draw_buffers'], methods: ['drawBuffersWEBGL'],
    consts: { MAX_COLOR_ATTACHMENTS_WEBGL: 0x8CDF, MAX_DRAW_BUFFERS_WEBGL: 0x8824,
      ...Object.fromEntries(Array.from({ length: 16 }, (_, i) => [[`COLOR_ATTACHMENT${i}_WEBGL`, 0x8CE0 + i], [`DRAW_BUFFER${i}_WEBGL`, 0x8825 + i]]).flat()) } },
  WEBGL_debug_renderer_info: { consts: { UNMASKED_VENDOR_WEBGL: 0x9245, UNMASKED_RENDERER_WEBGL: 0x9246 } },
  EXT_color_buffer_float: { webgl2: true },
  EXT_color_buffer_half_float: { consts: { RGBA16F_EXT: 0x881A, RGB16F_EXT: 0x881B, FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE_EXT: 0x8211, UNSIGNED_NORMALIZED_EXT: 0x8C17 } },
  EXT_float_blend: {},
  OES_texture_float_linear: {},
  EXT_texture_filter_anisotropic: { consts: { TEXTURE_MAX_ANISOTROPY_EXT: 0x84FE, MAX_TEXTURE_MAX_ANISOTROPY_EXT: 0x84FF } },
  WEBGL_provoking_vertex: { webgl2: true, consts: { FIRST_VERTEX_CONVENTION_WEBGL: 0x8E4D, LAST_VERTEX_CONVENTION_WEBGL: 0x8E4E, PROVOKING_VERTEX_WEBGL: 0x8E4F }, methods: ['provokingVertexWEBGL'] },
  WEBGL_stencil_texturing: { webgl2: true, consts: { DEPTH_STENCIL_TEXTURE_MODE_WEBGL: 0x90EA, STENCIL_INDEX_WEBGL: 0x1901 } },
  OES_draw_buffers_indexed: { webgl2: true, methods: ['enableiOES', 'disableiOES', 'blendEquationiOES', 'blendEquationSeparateiOES', 'blendFunciOES', 'blendFuncSeparateiOES', 'colorMaskiOES', 'isEnablediOES'] },
  EXT_conservative_depth: { webgl2: true, glsl: ['GL_EXT_conservative_depth'] },
  NV_shader_noperspective_interpolation: { webgl2: true, glsl: ['GL_NV_shader_noperspective_interpolation'] },
  OES_shader_multisample_interpolation: { webgl2: true, glsl: ['GL_OES_shader_multisample_interpolation'],
    consts: { MIN_FRAGMENT_INTERPOLATION_OFFSET_OES: 0x8E5B, MAX_FRAGMENT_INTERPOLATION_OFFSET_OES: 0x8E5C, FRAGMENT_INTERPOLATION_OFFSET_BITS_OES: 0x8E5D } },
  WEBGL_clip_cull_distance: { webgl2: true, feature: 'clip-distances', glsl: ['GL_ANGLE_clip_cull_distance'],
    consts: { MAX_CLIP_DISTANCES_WEBGL: 0x0D32, MAX_CULL_DISTANCES_WEBGL: 0x82F9, MAX_COMBINED_CLIP_AND_CULL_DISTANCES_WEBGL: 0x82FA,
      ...Object.fromEntries([0, 1, 2, 3, 4, 5, 6, 7].map((i) => [`CLIP_DISTANCE${i}_WEBGL`, 0x3000 + i])) } },
  WEBGL_compressed_texture_s3tc: { webgl2: true, feature: 'texture-compression-bc', formats: S3TC,
    consts: { COMPRESSED_RGB_S3TC_DXT1_EXT: S3TC[0], COMPRESSED_RGBA_S3TC_DXT1_EXT: S3TC[1], COMPRESSED_RGBA_S3TC_DXT3_EXT: S3TC[2], COMPRESSED_RGBA_S3TC_DXT5_EXT: S3TC[3] } },
  WEBGL_compressed_texture_s3tc_srgb: { webgl2: true, feature: 'texture-compression-bc', formats: S3TC_SRGB,
    consts: { COMPRESSED_SRGB_S3TC_DXT1_EXT: S3TC_SRGB[0], COMPRESSED_SRGB_ALPHA_S3TC_DXT1_EXT: S3TC_SRGB[1], COMPRESSED_SRGB_ALPHA_S3TC_DXT3_EXT: S3TC_SRGB[2], COMPRESSED_SRGB_ALPHA_S3TC_DXT5_EXT: S3TC_SRGB[3] } },
  EXT_texture_compression_rgtc: { webgl2: true, feature: 'texture-compression-bc', formats: RGTC,
    consts: { COMPRESSED_RED_RGTC1_EXT: RGTC[0], COMPRESSED_SIGNED_RED_RGTC1_EXT: RGTC[1], COMPRESSED_RED_GREEN_RGTC2_EXT: RGTC[2], COMPRESSED_SIGNED_RED_GREEN_RGTC2_EXT: RGTC[3] } },
};
/** getParameter / capability enums that exist only with an extension enabled. */
const EXT_ENUMS = {
  0x84FF: 'EXT_texture_filter_anisotropic', 0x8E4F: 'WEBGL_provoking_vertex',
  0x8E5B: 'OES_shader_multisample_interpolation', 0x8E5C: 'OES_shader_multisample_interpolation', 0x8E5D: 'OES_shader_multisample_interpolation',
  0x0D32: 'WEBGL_clip_cull_distance', 0x82F9: 'WEBGL_clip_cull_distance', 0x82FA: 'WEBGL_clip_cull_distance',
  0x88FC: 'WEBGL_blend_func_extended',
  0x85B5: 'OES_vertex_array_object', 0x8B8B: 'OES_standard_derivatives', 0x9245: 'WEBGL_debug_renderer_info', 0x9246: 'WEBGL_debug_renderer_info',
};
/** Extension enums of WebGL 1 that are core in WebGL 2. */
const EXT_ENUMS_WEBGL1 = { 0x8CDF: 'WEBGL_draw_buffers', 0x8824: 'WEBGL_draw_buffers',
  ...Object.fromEntries(Array.from({ length: 16 }, (_, i) => [0x8825 + i, 'WEBGL_draw_buffers'])) };
/** Capabilities that exist only with an extension enabled. */
const EXT_CAPS = new Set([0x3000, 0x3001, 0x3002, 0x3003, 0x3004, 0x3005, 0x3006, 0x3007]);
const SRC1_FACTORS = new Set([0x88F9, 0x8589, 0x88FA, 0x88FB]);
/** Compressed formats of extensions (INVALID_ENUM until the extension is enabled). */
const COMPRESSED_FORMAT_EXT = new Map(Object.entries(EXTENSIONS).flatMap(([n, e]) => (e.formats ?? []).map((f) => [f, n])));
for (const f of [0x8E8C, 0x8E8D, 0x8E8E, 0x8E8F]) COMPRESSED_FORMAT_EXT.set(f, 'EXT_texture_compression_bptc');
for (let f = 0x9270; f <= 0x9279; f++) COMPRESSED_FORMAT_EXT.set(f, 'WEBGL_compressed_texture_etc');
COMPRESSED_FORMAT_EXT.set(0x8D64, 'WEBGL_compressed_texture_etc1');
// ASTC: the library decodes it on devices without the feature, but WEBGL_compressed_texture_astc is not exposed.
for (let i = 0; i < 14; i++) for (const base of [0x93B0, 0x93D0]) COMPRESSED_FORMAT_EXT.set(base + i, 'WEBGL_compressed_texture_astc');

const isPow2 = (n) => n > 0 && (n & (n - 1)) === 0;

/** GLSL validation hooks for WebGL's restrictions on ESSL (see GLSLValidationHooks in the library). */
function webglShaderHooks(webgl1) {
  const hasArray = (t) => t.k === 'array' || (t.k === 'struct' && t.fields.some((f) => hasArray(f.type)));
  return {
    // WebGL 2.0 section 5.26: no ternary / sequence operators on arrays, structs containing arrays or void
    // (ESSL 1.00 already forbids arrays as ternary operands).
    operator(op, types) {
      if (op === ',' && webgl1) return undefined;
      const bad = types.find((t) => t.k === 'void' || hasArray(t));
      if (!bad) return undefined;
      const what = bad.k === 'void' ? 'void' : bad.k === 'array' ? 'arrays' : 'structs containing arrays';
      return `'${op === ',' ? 'sequence' : 'ternary'}' operator is not allowed on ${what} in WebGL`;
    },
    // WebGL 2.0 section 5.27: only std140 uniform blocks (no shared / packed layouts).
    blockLayout(layout) {
      return layout === 'shared' || layout === 'packed' ? `'${layout}' block layout is not supported in WebGL` : undefined;
    },
  };
}

/**
 * MAX_SAMPLES of WebGL contexts (and the largest sample count getInternalformatParameter lists): a browser-realistic
 * value below twilight's 32. Counts other than 4 render one pass per sample, and dEQP's multisample tests scale their
 * work with the sample count (fbo_max_samples constancy: (4 * samples)^2 * 2 draws of one pass per sample, 1M passes at
 * 32 samples, ~220 s per page against ~36 s at 16).
 */
const WEBGL_MAX_SAMPLES = 16;
const ES_INTEGER_FORMATS = new Set([C.RGB10_A2UI, C.R8I, C.R8UI, C.R16I, C.R16UI, C.R32I, C.R32UI, C.RG8I, C.RG8UI, C.RG16I, C.RG16UI,
  C.RG32I, C.RG32UI, C.RGBA8I, C.RGBA8UI, C.RGBA16I, C.RGBA16UI, C.RGBA32I, C.RGBA32UI]);
const ES_COLOR_RENDERABLE = new Set([C.R8, C.RG8, C.RGB8, 0x8D62 /* RGB565 */, C.RGBA4, C.RGB5_A1, C.RGBA8, C.RGB10_A2, C.SRGB8_ALPHA8,
  ...ES_INTEGER_FORMATS]);
const FLOAT_COLOR_RENDERABLE = new Set([C.R16F, C.RG16F, C.RGBA16F, C.R32F, C.RG32F, C.RGBA32F, C.R11F_G11F_B10F]);
// WebGL 2: EXT_color_buffer_half_float does not make RGB16F color-renderable.
const HALF_COLOR_RENDERABLE = new Set([C.R16F, C.RG16F, C.RGBA16F]);
const ES_DEPTH_STENCIL = new Set([C.DEPTH_COMPONENT16, C.DEPTH_COMPONENT24, C.DEPTH_COMPONENT32F, C.DEPTH24_STENCIL8, C.DEPTH32F_STENCIL8, C.STENCIL_INDEX8]);

const READ_FORMATS = new Set([C.RED, C.RED_INTEGER, C.RG, C.RG_INTEGER, C.RGB, C.RGB_INTEGER, C.RGBA, C.RGBA_INTEGER, 0x1906 /* ALPHA */]);
const READ_TYPES = new Set([C.UNSIGNED_BYTE, C.BYTE, C.UNSIGNED_SHORT, C.SHORT, C.UNSIGNED_INT, C.INT, C.HALF_FLOAT, C.FLOAT,
  C.UNSIGNED_SHORT_5_6_5, C.UNSIGNED_SHORT_4_4_4_4, C.UNSIGNED_SHORT_5_5_5_1, C.UNSIGNED_INT_2_10_10_10_REV,
  C.UNSIGNED_INT_10F_11F_11F_REV, C.UNSIGNED_INT_5_9_9_9_REV]);
const LEGACY_FORMATS = new Set([0x1906, 0x1909, 0x190A]); // ALPHA, LUMINANCE, LUMINANCE_ALPHA
/** ES 3.0 valid texture (internalformat -> [format, type][]) combinations (tables 3.2 and 3.3). */
const ES_TEX_COMBOS = (() => {
  const m = new Map();
  const add = (internal, format, ...types) => {
    if (!m.has(internal)) m.set(internal, []);
    for (const t of types) m.get(internal).push([format, t]);
  };
  const UB = C.UNSIGNED_BYTE, B = C.BYTE, US = C.UNSIGNED_SHORT, S = C.SHORT, UI = C.UNSIGNED_INT, I = C.INT, HF = C.HALF_FLOAT, F = C.FLOAT;
  add(C.RGBA, C.RGBA, UB, C.UNSIGNED_SHORT_4_4_4_4, C.UNSIGNED_SHORT_5_5_5_1);
  add(C.RGB, C.RGB, UB, C.UNSIGNED_SHORT_5_6_5);
  for (const l of LEGACY_FORMATS) add(l, l, UB, HF, F, 0x8D61 /* HALF_FLOAT_OES */);
  add(C.DEPTH_COMPONENT, C.DEPTH_COMPONENT, US, UI);
  add(C.DEPTH_STENCIL, C.DEPTH_STENCIL, C.UNSIGNED_INT_24_8);
  add(C.R8, C.RED, UB); add(C.R8_SNORM, C.RED, B); add(C.R16F, C.RED, HF, F); add(C.R32F, C.RED, F);
  add(C.R8UI, C.RED_INTEGER, UB); add(C.R8I, C.RED_INTEGER, B); add(C.R16UI, C.RED_INTEGER, US); add(C.R16I, C.RED_INTEGER, S);
  add(C.R32UI, C.RED_INTEGER, UI); add(C.R32I, C.RED_INTEGER, I);
  add(C.RG8, C.RG, UB); add(C.RG8_SNORM, C.RG, B); add(C.RG16F, C.RG, HF, F); add(C.RG32F, C.RG, F);
  add(C.RG8UI, C.RG_INTEGER, UB); add(C.RG8I, C.RG_INTEGER, B); add(C.RG16UI, C.RG_INTEGER, US); add(C.RG16I, C.RG_INTEGER, S);
  add(C.RG32UI, C.RG_INTEGER, UI); add(C.RG32I, C.RG_INTEGER, I);
  add(C.RGB8, C.RGB, UB); add(C.SRGB8, C.RGB, UB); add(C.RGB565, C.RGB, UB, C.UNSIGNED_SHORT_5_6_5); add(C.RGB8_SNORM, C.RGB, B);
  add(C.R11F_G11F_B10F, C.RGB, C.UNSIGNED_INT_10F_11F_11F_REV, HF, F); add(C.RGB9_E5, C.RGB, C.UNSIGNED_INT_5_9_9_9_REV, HF, F);
  add(C.RGB16F, C.RGB, HF, F); add(C.RGB32F, C.RGB, F);
  add(C.RGB8UI, C.RGB_INTEGER, UB); add(C.RGB8I, C.RGB_INTEGER, B); add(C.RGB16UI, C.RGB_INTEGER, US); add(C.RGB16I, C.RGB_INTEGER, S);
  add(C.RGB32UI, C.RGB_INTEGER, UI); add(C.RGB32I, C.RGB_INTEGER, I);
  add(C.RGBA8, C.RGBA, UB); add(C.SRGB8_ALPHA8, C.RGBA, UB); add(C.RGBA8_SNORM, C.RGBA, B);
  add(C.RGB5_A1, C.RGBA, UB, C.UNSIGNED_SHORT_5_5_5_1, C.UNSIGNED_INT_2_10_10_10_REV); add(C.RGBA4, C.RGBA, UB, C.UNSIGNED_SHORT_4_4_4_4);
  add(C.RGB10_A2, C.RGBA, C.UNSIGNED_INT_2_10_10_10_REV); add(C.RGBA16F, C.RGBA, HF, F); add(C.RGBA32F, C.RGBA, F);
  add(C.RGBA8UI, C.RGBA_INTEGER, UB); add(C.RGBA8I, C.RGBA_INTEGER, B); add(C.RGB10_A2UI, C.RGBA_INTEGER, C.UNSIGNED_INT_2_10_10_10_REV);
  add(C.RGBA16UI, C.RGBA_INTEGER, US); add(C.RGBA16I, C.RGBA_INTEGER, S); add(C.RGBA32I, C.RGBA_INTEGER, I); add(C.RGBA32UI, C.RGBA_INTEGER, UI);
  add(C.DEPTH_COMPONENT16, C.DEPTH_COMPONENT, US, UI); add(C.DEPTH_COMPONENT24, C.DEPTH_COMPONENT, UI); add(C.DEPTH_COMPONENT32F, C.DEPTH_COMPONENT, F);
  add(C.DEPTH24_STENCIL8, C.DEPTH_STENCIL, C.UNSIGNED_INT_24_8); add(C.DEPTH32F_STENCIL8, C.DEPTH_STENCIL, C.FLOAT_32_UNSIGNED_INT_24_8_REV);
  return m;
})();

/** Premultiply tightly packed client pixels by alpha (formats with an alpha channel; 8-bit, half and float types). */
function premultiplyClient(px, format, type) {
  const comps = format === C.RGBA ? 4 : format === 0x190A || format === C.RG ? 2 : 0; // LUMINANCE_ALPHA uploads as RG
  if (!comps) return;
  const color = comps - 1;
  if (type === C.UNSIGNED_BYTE) {
    for (let i = 0; i < px.length; i += comps) for (let k = 0; k < color; k++) px[i + k] = Math.round((px[i + k] * px[i + comps - 1]) / 255);
  } else if (type === C.FLOAT) {
    const f = new Float32Array(px.buffer, px.byteOffset, px.byteLength / 4);
    for (let i = 0; i < f.length; i += comps) for (let k = 0; k < color; k++) f[i + k] *= f[i + comps - 1];
  } else if (type === C.UNSIGNED_SHORT_4_4_4_4 || type === C.UNSIGNED_SHORT_5_5_5_1) {
    const u = new Uint16Array(px.buffer, px.byteOffset, px.byteLength / 2);
    const bits = type === C.UNSIGNED_SHORT_4_4_4_4 ? [4, 4, 4, 4] : [5, 5, 5, 1];
    for (let i = 0; i < u.length; i++) {
      const v = u[i];
      let sh = 16;
      const ch = bits.map((b) => { sh -= b; return [(v >> sh) & ((1 << b) - 1), b, sh]; });
      const a = ch[3][0] / ((1 << ch[3][1]) - 1);
      let o = ch[3][0] << ch[3][2];
      for (let k = 0; k < 3; k++) o |= Math.round(ch[k][0] * a) << ch[k][2];
      u[i] = o;
    }
  }
}

/** Client formats and types of ES 3.0 / WebGL 2 (plus WebGL 1's HALF_FLOAT_OES). */
const ES_CLIENT_FORMATS = new Set([C.RED, C.RED_INTEGER, C.RG, C.RG_INTEGER, C.RGB, C.RGB_INTEGER, C.RGBA, C.RGBA_INTEGER, C.DEPTH_COMPONENT, C.DEPTH_STENCIL, 0x1906, 0x1909, 0x190A]);
const ES_CLIENT_TYPES = new Set([C.UNSIGNED_BYTE, C.BYTE, C.UNSIGNED_SHORT, C.SHORT, C.UNSIGNED_INT, C.INT, C.HALF_FLOAT, C.FLOAT, 0x8D61,
  C.UNSIGNED_SHORT_5_6_5, C.UNSIGNED_SHORT_4_4_4_4, C.UNSIGNED_SHORT_5_5_5_1, C.UNSIGNED_INT_2_10_10_10_REV, C.UNSIGNED_INT_10F_11F_11F_REV,
  C.UNSIGNED_INT_5_9_9_9_REV, C.UNSIGNED_INT_24_8, C.FLOAT_32_UNSIGNED_INT_24_8_REV]);

/** Channels (0 = R .. 3 = A) a copyTexImage destination format needs from the read buffer, keyed by base format. */
const COPY_DEST_CHANNELS = new Map([
  [C.RED, [0]], [C.RED_INTEGER, [0]], [C.RG, [0, 1]], [C.RG_INTEGER, [0, 1]], [C.RGB, [0, 1, 2]], [C.RGB_INTEGER, [0, 1, 2]],
  [C.RGBA, [0, 1, 2, 3]], [C.RGBA_INTEGER, [0, 1, 2, 3]], [0x1909 /* LUMINANCE */, [0]], [0x1906 /* ALPHA */, [3]], [0x190A /* LUMINANCE_ALPHA */, [0, 3]],
]);
/** Base (client) format of an internal format, from the ES table. */
function baseFormatOf(f) {
  return ES_TEX_COMBOS.get(f)?.[0]?.[0] ?? 0;
}

/** Component bit sizes [r, g, b, a] of the sized color formats (copyTexImage2D matching). */
const COLOR_BITS = (() => {
  const m = new Map();
  const n = (bits, c) => [0, 1, 2, 3].map((i) => (i < c ? bits : 0));
  m.set(C.R8, n(8, 1)); m.set(C.RG8, n(8, 2)); m.set(C.RGB8, n(8, 3)); m.set(C.RGBA8, n(8, 4)); m.set(C.SRGB8, n(8, 3)); m.set(C.SRGB8_ALPHA8, n(8, 4));
  m.set(C.RGB565, [5, 6, 5, 0]); m.set(C.RGBA4, [4, 4, 4, 4]); m.set(C.RGB5_A1, [5, 5, 5, 1]); m.set(C.RGB10_A2, [10, 10, 10, 2]); m.set(C.RGB10_A2UI, [10, 10, 10, 2]);
  m.set(C.R11F_G11F_B10F, [11, 11, 10, 0]);
  for (const [pre, bits] of [['16F', 16], ['32F', 32], ['8I', 8], ['8UI', 8], ['16I', 16], ['16UI', 16], ['32I', 32], ['32UI', 32]]) {
    ['R', 'RG', 'RGB', 'RGBA'].forEach((ch, i) => { if (C[ch + pre] !== undefined) m.set(C[ch + pre], n(bits, i + 1)); });
  }
  return m;
})();

/** Typed array classes allowed for each pixel type (WebGL 2.0 §3.7.6); FLOAT_32_UNSIGNED_INT_24_8_REV takes no client data. */
const ARRAY_TYPE_FOR = (() => {
  const m = {};
  const set = (arr, ...types) => { for (const t of types) m[t] = arr; };
  set(['Uint8Array', 'Uint8ClampedArray'], C.UNSIGNED_BYTE);
  set(['Int8Array'], C.BYTE);
  set(['Uint16Array'], C.UNSIGNED_SHORT, C.UNSIGNED_SHORT_5_6_5, C.UNSIGNED_SHORT_4_4_4_4, C.UNSIGNED_SHORT_5_5_5_1, C.HALF_FLOAT, 0x8D61);
  set(['Int16Array'], C.SHORT);
  set(['Uint32Array'], C.UNSIGNED_INT, C.UNSIGNED_INT_5_9_9_9_REV, C.UNSIGNED_INT_2_10_10_10_REV, C.UNSIGNED_INT_10F_11F_11F_REV, C.UNSIGNED_INT_24_8);
  set(['Int32Array'], C.INT);
  set(['Float32Array'], C.FLOAT);
  set([], C.FLOAT_32_UNSIGNED_INT_24_8_REV);
  return m;
})();

/** WebGL 2.0 §3.7.6 (TEXTURE_TYPES_FORMATS_FROM_DOM_ELEMENTS_TABLE): combinations valid with DOM sources. */
const DOM_TEX_COMBOS = (() => {
  const m = new Map();
  const add = (internal, format, ...types) => m.set(internal, types.map((t) => [format, t]));
  const UB = C.UNSIGNED_BYTE, HF = C.HALF_FLOAT, F = C.FLOAT;
  add(C.RGB, C.RGB, UB, C.UNSIGNED_SHORT_5_6_5); add(C.RGBA, C.RGBA, UB, C.UNSIGNED_SHORT_4_4_4_4, C.UNSIGNED_SHORT_5_5_5_1);
  for (const l of LEGACY_FORMATS) add(l, l, UB);
  add(C.R8, C.RED, UB); add(C.R16F, C.RED, HF, F); add(C.R32F, C.RED, F); add(C.R8UI, C.RED_INTEGER, UB);
  add(C.RG8, C.RG, UB); add(C.RG16F, C.RG, HF, F); add(C.RG32F, C.RG, F); add(C.RG8UI, C.RG_INTEGER, UB);
  add(C.RGB8, C.RGB, UB); add(C.SRGB8, C.RGB, UB); add(C.RGB565, C.RGB, UB, C.UNSIGNED_SHORT_5_6_5);
  add(C.R11F_G11F_B10F, C.RGB, C.UNSIGNED_INT_10F_11F_11F_REV, HF, F); add(C.RGB9_E5, C.RGB, HF, F);
  add(C.RGB16F, C.RGB, HF, F); add(C.RGB32F, C.RGB, F); add(C.RGB8UI, C.RGB_INTEGER, UB);
  add(C.RGBA8, C.RGBA, UB); add(C.SRGB8_ALPHA8, C.RGBA, UB); add(C.RGB5_A1, C.RGBA, UB, C.UNSIGNED_SHORT_5_5_5_1);
  add(C.RGB10_A2, C.RGBA, C.UNSIGNED_INT_2_10_10_10_REV); add(C.RGBA4, C.RGBA, UB, C.UNSIGNED_SHORT_4_4_4_4);
  add(C.RGBA16F, C.RGBA, HF, F); add(C.RGBA32F, C.RGBA, F); add(C.RGBA8UI, C.RGBA_INTEGER, UB);
  return m;
})();

/** WebGL format of a texture level where it differs from the library's (legacy LUMINANCE/ALPHA storage). */
function setLevelFormat(tex, level, f) {
  if (!tex) return;
  if (f !== undefined) (tex.webglLevelFormats ??= [])[level] = f;
  else if (tex.webglLevelFormats) tex.webglLevelFormats[level] = undefined;
}

/**
 * ES 3.0 §4.4.4.1: a level of a mutable texture must be in [level_base, q], and the texture must be mipmap
 * complete when the level is not level_base.
 */
function attachmentLevelOk(a) {
  if (a.kind !== 'texture') return true;
  const t = a.texture;
  if (t.immutable || t.viewOf || t.target === C.TEXTURE_2D_MULTISAMPLE || t.target === C.TEXTURE_2D_MULTISAMPLE_ARRAY) return true;
  const base = t.params.baseLevel;
  const li = t.levelInfo;
  const b = li[base];
  if (!b?.width) return false;
  const p = Math.floor(Math.log2(Math.max(b.width, b.height, t.target === C.TEXTURE_3D ? b.depth : 1))) + base;
  const q = Math.min(p, t.params.maxLevel);
  if (a.level < base || a.level > q) return false;
  if (a.level === base) return true;
  for (let l = base + 1; l <= q; l++) {
    const k = l - base, x = li[l];
    const fmt = (lv) => t.webglLevelFormats?.[lv] ?? li[lv].internalFormat;
    if (!x || fmt(l) !== fmt(base) || x.width !== Math.max(1, b.width >> k)) return false;
    if (t.target !== C.TEXTURE_1D_ARRAY && x.height !== Math.max(1, b.height >> k)) return false;
    if (t.target === C.TEXTURE_3D ? x.depth !== Math.max(1, b.depth >> k) : x.depth !== b.depth) return false;
  }
  return true;
}

/** Color channels of internal / legacy formats (keyed by channelKey). */
const FORMAT_CHANNELS = { R: 'R', RG: 'RG', RGB: 'RGB', RGBA: 'RGBA', LUMINANCE: 'R', ALPHA: 'A', LUMINANCE_ALPHA: 'RA' };
const FORMAT_NAMES = new Map(Object.entries(C).filter(([k]) => /^(R|RG|RGB|RGBA|SRGB8|SRGB8_ALPHA8|SRGB)(\d|$|_)/.test(k) || ['RED', 'LUMINANCE', 'ALPHA', 'LUMINANCE_ALPHA', 'RGB565', 'RGBA4', 'RGB5_A1'].includes(k)).map(([k, v]) => [v, k]));
FORMAT_NAMES.set(0x1909, 'LUMINANCE'); FORMAT_NAMES.set(0x1906, 'ALPHA'); FORMAT_NAMES.set(0x190A, 'LUMINANCE_ALPHA');
function channelKey(f) {
  const n = FORMAT_NAMES.get(f);
  if (!n) return null;
  if (n === 'RED') return 'R';
  if (['LUMINANCE', 'ALPHA', 'LUMINANCE_ALPHA'].includes(n)) return n;
  if (n.startsWith('SRGB8_ALPHA8') || n === 'RGBA4' || n === 'RGB5_A1') return 'RGBA';
  if (n.startsWith('SRGB') || n === 'RGB565') return 'RGB';
  const m = /^(RGBA|RGB|RG|R)(\d|$|_)/.exec(n);
  return m ? m[1] : null;
}
function isFloatFormat(f) { const n = FORMAT_NAMES.get(f) ?? ''; return /\d+F($|_)|R11F_G11F_B10F|RGB9_E5/.test(n); }
function isSized(f) { return !['RGB', 'RGBA', 'LUMINANCE', 'ALPHA', 'LUMINANCE_ALPHA'].includes(FORMAT_NAMES.get(f) ?? 'RGB'); }
const DEPTH_FORMATS = new Set([C.DEPTH_COMPONENT16, C.DEPTH_COMPONENT24, C.DEPTH_COMPONENT32F, C.DEPTH_COMPONENT]);
const DEPTH_STENCIL_FORMATS = new Set([C.DEPTH24_STENCIL8, C.DEPTH32F_STENCIL8, C.DEPTH_STENCIL]);
const UNSIGNED_TYPES = new Set([C.UNSIGNED_BYTE, C.UNSIGNED_SHORT, C.UNSIGNED_INT]);
const SINT_FORMATS = new Set([C.R8I, C.R16I, C.R32I, C.RG8I, C.RG16I, C.RG32I, C.RGB8I, C.RGB16I, C.RGB32I, C.RGBA8I, C.RGBA16I, C.RGBA32I]);
const UINT_FORMATS = new Set([C.R8UI, C.R16UI, C.R32UI, C.RG8UI, C.RG16UI, C.RG32UI, C.RGB8UI, C.RGB16UI, C.RGB32UI, C.RGBA8UI, C.RGBA16UI, C.RGBA32UI, C.RGB10_A2UI]);
/** Component kind of a color internal format. */
function formatKind(f) { return SINT_FORMATS.has(f) ? 'sint' : UINT_FORMATS.has(f) ? 'uint' : 'float'; }
/** Component kind of a GLSL type (library GType). */
function typeKind(t) {
  while (t.k === 'array') t = t.of;
  return t.s === 'int' ? 'sint' : t.s === 'uint' ? 'uint' : 'float';
}
/** Number of attribute locations of a GLSL type. */
function attribLocations(t) {
  if (t.k === 'array') return t.n * attribLocations(t.of);
  return t.k === 'matrix' ? t.c : 1;
}

/** Same image (object, level and layer) for two attachments. */
function sameImage(a, b) {
  return a.kind === b.kind && a.texture === b.texture && a.renderbuffer === b.renderbuffer && a.level === b.level && a.layer === b.layer;
}
/** Level image description of a texture attachment (mutable cube maps keep per-face images). */
function levelImage(t, level, layer) {
  return t.levelInfo?.[level] ?? t.cubeFaces?.get(level * 6 + Math.max(0, layer)) ?? null;
}
/** [width, height] of an attachment's image, or null if unknown. */
function attachmentSize(a) {
  if (a.kind === 'renderbuffer') return [a.renderbuffer.width, a.renderbuffer.height];
  const li = levelImage(a.texture, a.level, a.layer);
  if (li) return [li.width, li.height];
  if (a.texture.immutable) return [Math.max(1, a.texture.width >> a.level), Math.max(1, a.texture.height >> a.level)];
  return null;
}

/** GL internal format of a framebuffer attachment (library object model). */
/**
 * The draw buffer indices an ESSL 1.00 fragment shader of `prog` writes: a Set, or 'all' (gl_FragData with a non-constant
 * index, or gl_FragColor broadcast by #extension GL_EXT_draw_buffers).
 */
function fragOutputs(prog) {
  const fsrc = prog.webglFragSource;
  if (fsrc === undefined) return 'all';
  if (prog.__fragOutputs?.src === fsrc) return prog.__fragOutputs.outs;
  const src = String(fsrc).replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');
  let outs = new Set();
  if (/^\s*#\s*version\s+3/m.test(src)) outs = 'all';
  else {
    for (const m of src.matchAll(/\bgl_FragData\s*\[\s*([^\]]*)\]/g)) {
      if (/^\d+$/.test(m[1].trim())) outs.add(Number(m[1].trim()));
      else { outs = 'all'; break; }
    }
    if (outs !== 'all' && /\bgl_FragColor\b/.test(src)) {
      if (/^\s*#\s*extension\s+GL_EXT_draw_buffers\s*:\s*(enable|require)/m.test(src)) outs = 'all';
      else outs.add(0);
    }
  }
  prog.__fragOutputs = { src: fsrc, outs };
  return outs;
}

/** The object kind of an attachment point record (recordDepthStencilPoint). */
function reattachKind(_a, reattach) {
  return reattach?.kind ?? 'renderbuffer';
}

function attachmentFormat(a) {
  if (a.kind === 'renderbuffer') return a.renderbuffer.internalFormat;
  const t = a.texture;
  return t.webglFormat ?? t.levelInfo?.[a.level]?.internalFormat ?? t.levelInfo?.[0]?.internalFormat ?? t.info?.internalFormat ?? 0;
}

/** Client-data layout of a legacy format (for sizing unpacked pixels): L/A = 1 component, LA = 2. */
function legacyUploadFormat(format) {
  return format === 0x1909 || format === 0x1906 ? C.RED : format === 0x190A ? C.RG : format;
}

function legacyFormat(internal, format) {
  if (internal !== format) return null;
  const pick = (r8, r16, r32) => (type) => (type === C.FLOAT ? r32 : type === C.HALF_FLOAT || type === 0x8D61 ? r16 : r8);
  const rgba = pick(C.RGBA8, C.RGBA16F, C.RGBA32F);
  if (format === 0x1909) return { comps: 1, internal: rgba, swizzle: [C.RED, C.RED, C.RED, C.ONE] };
  if (format === 0x1906) return { comps: 1, internal: rgba, swizzle: [C.ZERO, C.ZERO, C.ZERO, 0x1906] };
  if (format === 0x190A) return { comps: 2, internal: rgba, swizzle: [C.RED, C.RED, C.RED, 0x1906] };
  return null;
}

function constName(v) {
  for (const [k, x] of Object.entries(C)) if (x === v && /SAMPLER/.test(k)) return k;
  return '';
}

function viewBytes(a, srcOffset = 0, length = 0, el = a.BYTES_PER_ELEMENT ?? 1) {
  if (a instanceof ArrayBuffer) return new Uint8Array(a, srcOffset, length || undefined);
  const count = length || ((a.BYTES_PER_ELEMENT ? a.length : a.byteLength) - srcOffset);
  return new Uint8Array(a.buffer, a.byteOffset + srcOffset * el, count * el);
}

function pixelSource(src, srcOffset) {
  if (src === null || src === undefined) return null;
  if (typeof src === 'number') return src;
  if (srcOffset) {
    // srcOffset is an unsigned long long element offset; past the end leaves no data.
    const el = src.BYTES_PER_ELEMENT ?? 1;
    const off = sourceOffset(srcOffset) * el;
    if (off > src.byteLength) return new Uint8Array(0);
    return new Uint8Array(src.buffer, src.byteOffset + off, src.byteLength - off);
  }
  return src;
}

function sliceArr(data, off = 0, len = 0) {
  const arr = Array.isArray(data) ? data : Array.from(data);
  return arr.slice(off, len ? off + len : undefined);
}

export { C };
