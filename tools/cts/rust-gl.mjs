// The WebGL conformance harness on the Rust engine: a GL46-compatible object over a context of the wasm facade
// (rust/crates/platform-web/js/facade.mjs), for tools/cts/webgl2-adapter.mjs.
//
// WebGL2Adapter was written against the TypeScript engine (GL46) and uses, besides the glXxx commands, some of its
// internals: gl.error(code, msg), errorFlags, the framebuffer / texture / buffer / program objects it keeps, binding
// tables ... This class provides all of them over the facade (GL queries and the twilight_* exports) with the
// semantics of the TypeScript fields (src/gl/context-base.ts and friends).
//
// Mapping, in short:
//  * glXxx          the facade's wrappers (blocking ones may return Promises), plus: errors the engine recorded are
//                   reported to `gl.error(...)` (so WebGL2Adapter's errSeq / failed() work), WebGL shader / program
//                   status overlays (the adapter lowers COMPILE_STATUS / LINK_STATUS after its own checks), a few
//                   trackers (texture targets, generic vertex attribute kinds, transform feedback mode).
//  * error / errorFlags    twilight_raise_error; the flags are read by draining glGetError and re-raising.
//  * object model   drawFramebuffer, readFramebuffer, textureUnits, bufferBindings, currentVertexArray ... derived
//                   from queries each time they are read (objects are cached per GL name so identity comparisons and
//                   adapter-added fields such as `webglFormat` persist).
//  * glslCompileOptions / glslConstantOverrides / glslExtensionMacros: stored; forwarded to the engine through
//                   `facade.setShaderCompileOptions(obj)` / `facade.setConstantOverride(name, value)` when it has them
//                   (phase 5: the WebGL / ES shader rules), a no-op otherwise.
//
// Not derivable yet (see the report of the porting phase): program layouts (`currentProgram.layout`, null: the
// adapter's draw-time checks are skipped), `textureComplete` (always true), transform feedback `written` counters,
// per-object framebuffer read buffers other than the bound one.

const NONE = 0;
const TEXTURE_2D = 0x0de1;
const TEXTURE_3D = 0x806f;
const TEXTURE_CUBE_MAP = 0x8513;
const TEXTURE_CUBE_MAP_POSITIVE_X = 0x8515;
const TEXTURE_2D_ARRAY = 0x8c1a;
const TEXTURE_2D_MULTISAMPLE = 0x9100;
const TEXTURE_2D_MULTISAMPLE_ARRAY = 0x9102;
const ARRAY_BUFFER = 0x8892;
const COPY_WRITE_BUFFER = 0x8f37;
const FRAMEBUFFER = 0x8d40;
const READ_FRAMEBUFFER = 0x8ca8;
const DRAW_FRAMEBUFFER = 0x8ca9;
const COLOR_ATTACHMENT0 = 0x8ce0;
const DEPTH_ATTACHMENT = 0x8d00;
const STENCIL_ATTACHMENT = 0x8d20;
const FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE = 0x8cd0;
const FRAMEBUFFER_ATTACHMENT_OBJECT_NAME = 0x8cd1;
const FRAMEBUFFER_ATTACHMENT_TEXTURE_LEVEL = 0x8cd2;
const FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE = 0x8cd3;
const FRAMEBUFFER_ATTACHMENT_TEXTURE_LAYER = 0x8cd4;
const GL_TEXTURE = 0x1702;
const GL_RENDERBUFFER = 0x8d41;
const RENDERBUFFER = 0x8d41;
const GL_BACK = 0x0405;
const MAX_DRAW_BUFFERS = 0x8824;
const MAX_COLOR_ATTACHMENTS = 0x8cdf;
const MAX_VERTEX_ATTRIBS = 0x8869;
const MAX_UNIFORM_BUFFER_BINDINGS = 0x8a2f;
const ACTIVE_TEXTURE = 0x84e0;

/** glBindXxx targets -> the binding query of the bound object. */
const TEXTURE_BINDING = {
  [TEXTURE_2D]: 0x8069, [TEXTURE_3D]: 0x806a, [TEXTURE_CUBE_MAP]: 0x8514, [TEXTURE_2D_ARRAY]: 0x8c1d,
  [TEXTURE_2D_MULTISAMPLE]: 0x9104, [TEXTURE_2D_MULTISAMPLE_ARRAY]: 0x9105, 0x0de0: 0x8068, 0x8c18: 0x8c1c, 0x84f5: 0x84f6,
  0x9009: 0x900a,
};
/** Buffer target -> binding query (the generic bindings the adapter reads). */
const BUFFER_BINDING = {
  0x8892: 0x8894, 0x8893: 0x8895, 0x8a11: 0x8a28, 0x8f36: 0x8f36, 0x8f37: 0x8f37, 0x88eb: 0x88ed, 0x88ec: 0x88ef, 0x8c8e: 0x8c8f,
};

const SINT = new Set([0x8231, 0x8233, 0x8235, 0x8237, 0x8239, 0x823b, 0x8d8f, 0x8d89, 0x8d83, 0x8d8e, 0x8d88, 0x8d82]);
const UINT = new Set([0x8232, 0x8234, 0x8236, 0x8238, 0x823a, 0x823c, 0x8d7d, 0x8d77, 0x8d71, 0x8d7c, 0x8d76, 0x8d70, 0x906f]);
const FLOAT_FORMATS = new Set([0x822d, 0x822e, 0x822f, 0x8230, 0x881a, 0x881b, 0x8814, 0x8815, 0x8c3a, 0x8c3d]);
const DEPTH_ONLY = new Set([0x81a5, 0x81a6, 0x81a7, 0x8cac, 0x1902]);
const DEPTH_STENCIL = new Set([0x88f0, 0x8cad, 0x84f9]);
const ONE_COMPONENT = new Set([0x1903, 0x8229, 0x8f94, 0x822a, 0x8f98, 0x822d, 0x822e, 0x8231, 0x8232, 0x8233, 0x8234, 0x8235, 0x8236, 0x8d48]);
const TWO_COMPONENTS = new Set([0x8227, 0x822b, 0x8f95, 0x822c, 0x8f99, 0x822f, 0x8230, 0x8237, 0x8238, 0x8239, 0x823a, 0x823b, 0x823c]);
const THREE_COMPONENTS = new Set([0x1907, 0x8051, 0x8f96, 0x8054, 0x8f9a, 0x881b, 0x8815, 0x8c3a, 0x8c3d, 0x8c41, 0x8d62, 0x8d7d, 0x8d77, 0x8d71, 0x8d8f, 0x8d89, 0x8d83]);

/** The TS engine's texture "info" of an internal format: component count, kind, depth / stencil. */
function formatInfo(internalFormat) {
  const f = internalFormat;
  const depth = DEPTH_ONLY.has(f) || DEPTH_STENCIL.has(f);
  const stencil = DEPTH_STENCIL.has(f) || f === 0x8d48;
  const kind = SINT.has(f) ? 'sint' : UINT.has(f) ? 'uint' : FLOAT_FORMATS.has(f) ? 'float' : 'unorm';
  const components = ONE_COMPONENT.has(f) || DEPTH_ONLY.has(f) ? 1 : TWO_COMPONENTS.has(f) || DEPTH_STENCIL.has(f) ? 2 : THREE_COMPONENTS.has(f) ? 3 : 4;
  return { internalFormat: f, components, kind, depth, stencil, gpuFormat: '' };
}

export class RustGL {
  /**
   * @param facade a context of facade.mjs `createGL`
   * @param {{ alpha?: boolean, maxVertexAttribs?: number }} opts
   */
  constructor(facade, opts = {}) {
    this.f = facade;
    this.loaded = facade.loaded;
    this.x = facade.loaded.exports;
    this.handle = facade.handle;
    this.opts = opts;
    this.maxVertexAttribsCap = opts.maxVertexAttribs ?? 16;
    /** Adapter-visible fields (assigned by WebGL2Adapter). */
    this.lastErrorMessage = '';
    this.hints = new Map();
    this.glslCompileOptions = {};
    this.glslConstantOverrides = {};
    this.glslExtensionMacros = [];
    this._glslSent = '';
    this._replay = false;
    this._cmds = new Map();
    this._attribKinds = [];
    this._texTargets = new Map();
    this._xfbMode = new Map();
    this._xfbs = new Map();
    this.rustEngine = true; // the Rust-engine object: the adapter counts transform feedback bytes itself, and handles facade result shapes
    this._layouts = new Map(); // program name -> cached link layout (ProgramObj)
    this._shaderOverlay = new Map(); // shader name -> { compileStatus?, infoLog? }
    this._programOverlay = new Map(); // program name -> { linkStatus?, infoLog? }
    this._cache = { buffer: new Map(), texture: new Map(), renderbuffer: new Map(), fb: new Map(), shader: new Map(), program: new Map(), xfb: new Map() };
    this.enc = new TextEncoder();
    this.dec = new TextDecoder();
  }

  // -- errors -------------------------------------------------------------------------------------------------
  /** Makes this context the current one of the wasm instance (as the facade does before a command). */
  _enter() {
    if (this.loaded.pending) return false;
    if (this.loaded.current !== this.handle) {
      if (!this.x.twilight_make_current(this.handle)) return false;
      this.loaded.current = this.handle;
    }
    return true;
  }
  /** Records GL error `code` on the context (a WebGL rule the adapter checked itself). */
  error(code, message = '') {
    if (process.env.TWILIGHT_TRACE_ERR) import('node:fs').then((fs) => fs.appendFileSync(process.env.TWILIGHT_TRACE_ERR, `GLERR ${code.toString(16)} ${message} ${this._replay ? '(engine)' : '(adapter)'}\n`));
    if (this._replay) return; // an error the engine recorded itself (see _noteErrors)
    this._raise(code, message);
  }
  _raise(code, message) {
    if (!this._enter()) return;
    const x = this.x;
    const b = this.enc.encode(String(message ?? ''));
    const p = x.twilight_alloc(b.length + 1);
    if (!p) return;
    try {
      new Uint8Array(x.memory.buffer, p, b.length).set(b);
      x.twilight_raise_error(code, p, b.length);
    } finally { x.twilight_free(p, b.length + 1); }
    x.twilight_take_error(); // (the facade's per-command "newest error" is not the engine's own error here)
  }
  /** After a command: an error the engine recorded is reported through `this.error` (the adapter counts them). */
  _noteErrors() {
    const x = this.x;
    if (this.loaded.pending || this.loaded.current !== this.handle) return;
    const code = x.twilight_take_error();
    if (!code) return;
    let cap = 512;
    let p = x.twilight_alloc(cap);
    let message = '';
    if (p) {
      const n = x.twilight_error_message(p, cap);
      if (n > cap) {
        x.twilight_free(p, cap);
        cap = n;
        p = x.twilight_alloc(cap);
        if (p) x.twilight_error_message(p, cap);
      }
      if (p) {
        message = this.dec.decode(new Uint8Array(x.memory.buffer, p, Math.min(n, cap)));
        x.twilight_free(p, cap);
      }
    }
    this._replay = true;
    try { this.error(code, message); } finally { this._replay = false; }
  }
  /** The GL error flags in the order glGetError returns them (read by draining and re-raising). */
  _drain() {
    const out = [];
    for (let i = 0; i < 16; i++) {
      const e = this.f.glGetError();
      if (!e) break;
      out.push(e);
    }
    return out;
  }
  get errorFlags() {
    const flags = this._drain();
    for (const e of flags) this._raise(e, '');
    return flags;
  }
  set errorFlags(flags) {
    this._drain();
    for (const e of flags) this._raise(e, '');
  }
  /** Runs `fn` (internal queries) without leaving a trace in the application-visible error state. */
  _quiet(fn) {
    const saved = this._drain();
    try { return fn(); } finally {
      this._drain();
      for (const e of saved) this._raise(e, '');
      if (this._enter()) this.x.twilight_take_error();
    }
  }

  // -- commands -----------------------------------------------------------------------------------------------
  /** The wrapper of facade command `name` (cached), or undefined. */
  _command(name) {
    let w = this._cmds.get(name);
    if (w) return w;
    const f = this.f[name];
    if (typeof f !== 'function') return undefined;
    const hook = HOOKS[name];
    w = (...args) => {
      if (hook?.guard?.(this, args)) return undefined; // the command failed a check of its own (error recorded)
      if (hook?.before) hook.before(this, args);
      let r = hook?.call ? hook.call(this, args, f) : f(...args);
      this._noteErrors();
      if (r instanceof Promise) {
        r = r.then((v) => { this._noteErrors(); return hook?.after ? hook.after(this, args, v) : v; });
        return r;
      }
      return hook?.after ? hook.after(this, args, r) : r;
    };
    this._cmds.set(name, w);
    return w;
  }
  _geti(pname) {
    const v = this.f.glGetIntegerv(pname);
    return Array.isArray(v) ? v[0] : v;
  }
  _pushGlsl() {
    const fn = this.f.setShaderCompileOptions;
    const set = this.f.setConstantOverride;
    if (typeof fn !== 'function' && typeof set !== 'function') return;
    const o = this.glslCompileOptions ?? {};
    // (functions, i.e. the adapter's `hooks`, cannot cross into wasm)
    const plain = Object.fromEntries(Object.entries(o).filter(([, v]) => typeof v !== 'function' && !(v && typeof v === 'object' && !Array.isArray(v))));
    const key = JSON.stringify([plain, this.glslConstantOverrides, this.glslExtensionMacros]);
    if (key === this._glslSent) return;
    this._glslSent = key;
    if (typeof fn === 'function') fn.call(this.f, { ...plain, extensionMacros: this.glslExtensionMacros });
    if (typeof set === 'function') for (const [k, v] of Object.entries(this.glslConstantOverrides ?? {})) set.call(this.f, k, v);
  }

  // -- plain delegates ----------------------------------------------------------------------------------------
  flush() { return this.f.glFlush(); }
  resize(w, h) { return this.f.resize(w, h); }
  destroy() { return this.f.destroy?.(); }
  hasFeature(name) { return this.f.hasFeature(name); }
  get device() { return this.f.device; }
  get maxColorAttachments() { return this._maxColor ??= this._geti(MAX_COLOR_ATTACHMENTS); }

  // -- pixel store ----------------------------------------------------------------------------------------------
  get unpackStore() {
    const g = (n) => this._geti(n);
    return { alignment: g(0x0cf5), rowLength: g(0x0cf2), imageHeight: g(0x806e), skipPixels: g(0x0cf4), skipRows: g(0x0cf3), skipImages: g(0x806d), swapBytes: !!g(0x0cf0), lsbFirst: !!g(0x0cf1), compressedBlock: [0, 0, 0, 0] };
  }
  get packStore() {
    const g = (n) => this._geti(n);
    return { alignment: g(0x0d05), rowLength: g(0x0d02), imageHeight: 0, skipPixels: g(0x0d04), skipRows: g(0x0d03), skipImages: 0, swapBytes: !!g(0x0d00), lsbFirst: !!g(0x0d01), compressedBlock: [0, 0, 0, 0] };
  }

  // -- generic bound-object helpers -------------------------------------------------------------------------
  /** Runs fn with the buffer `name` bound to COPY_WRITE_BUFFER (restoring the binding), without errors. */
  _withBuffer(name, fn) {
    return this._quiet(() => {
      const prev = this._geti(BUFFER_BINDING[COPY_WRITE_BUFFER]);
      this.f.glBindBuffer(COPY_WRITE_BUFFER, name);
      try { return fn(); } finally { this.f.glBindBuffer(COPY_WRITE_BUFFER, prev); }
    });
  }
  /** Runs fn with texture `name` bound to `target` on the active unit. */
  _withTexture(name, target, fn) {
    return this._quiet(() => {
      const pn = TEXTURE_BINDING[target];
      const prev = pn ? this._geti(pn) : 0;
      this.f.glBindTexture(target, name);
      try { return fn(); } finally { this.f.glBindTexture(target, prev); }
    });
  }
  _withRenderbuffer(name, fn) {
    return this._quiet(() => {
      const prev = this._geti(0x8ca7);
      this.f.glBindRenderbuffer(RENDERBUFFER, name);
      try { return fn(); } finally { this.f.glBindRenderbuffer(RENDERBUFFER, prev); }
    });
  }
  _cached(kind, name, make) {
    if (!name) return null;
    const m = this._cache[kind];
    let o = m.get(name);
    if (!o) { o = make(name); m.set(name, o); }
    return o;
  }
  _buffer(name) { return this._cached('buffer', name, (n) => new BufferObj(this, n)); }
  _texture(name) { return this._cached('texture', name, (n) => new TextureObj(this, n)); }
  _renderbuffer(name) { return this._cached('renderbuffer', name, (n) => new RenderbufferObj(this, n)); }
  _shader(name) { return this._cached('shader', name, (n) => new ShaderObj(this, n)); }
  _program(name) { return this._cached('program', name, (n) => new ProgramObj(this, n)); }

  // -- bindings ---------------------------------------------------------------------------------------------------
  get bufferBindings() {
    const gl = this;
    return { get: (target) => { const pn = BUFFER_BINDING[target]; return pn ? gl._buffer(gl._geti(pn)) : null; } };
  }
  get buffers() {
    const gl = this;
    return { get: (name) => (gl.f.glIsBuffer(name) ? gl._buffer(name) : undefined) };
  }
  get uniformBufferBindings() {
    const gl = this;
    const count = this._geti(MAX_UNIFORM_BUFFER_BINDINGS);
    const at = (i) => {
      const b = gl._buffer(gl.f.glGetIntegeri_v(0x8a28, i));
      if (!b) return undefined;
      return { buffer: b, offset: Number(gl.f.glGetInteger64i_v?.(0x8a29, i) ?? gl.f.glGetIntegeri_v(0x8a29, i)), size: Number(gl.f.glGetInteger64i_v?.(0x8a2a, i) ?? gl.f.glGetIntegeri_v(0x8a2a, i)) || -1 };  // (0: glBindBufferBase, the whole buffer)
    };
    const arr = Array.from({ length: count });
    return new Proxy(arr, {
      get(t, k) {
        if (typeof k === 'string' && /^\d+$/.test(k)) return gl._quiet(() => at(+k));
        if (k === 'some') return (fn) => { for (let i = 0; i < count; i++) if (fn(gl._quiet(() => at(i)), i)) return true; return false; };
        return Reflect.get(t, k);
      },
    });
  }
  get activeTextureUnit() { return this._geti(ACTIVE_TEXTURE) - 0x84c0; }
  /** `gl.textureUnits[unit].get(target)`: the texture bound to `target` on `unit` (null when none). */
  get textureUnits() {
    const gl = this;
    const unit = (u) => ({
      get: (target) => {
        const pn = TEXTURE_BINDING[target];
        if (!pn) return null;
        return gl._quiet(() => {
          const active = gl._geti(ACTIVE_TEXTURE);
          if (active !== 0x84c0 + u) gl.f.glActiveTexture(0x84c0 + u);
          try { return gl._texture(gl._geti(pn)); } finally { if (active !== 0x84c0 + u) gl.f.glActiveTexture(active); }
        });
      },
    });
    return new Proxy([], { get: (t, k) => (typeof k === 'string' && /^\d+$/.test(k) ? unit(+k) : Reflect.get(t, k)) });
  }
  get samplerUnits() {
    const gl = this;
    return new Proxy([], {
      get: (t, k) => {
        if (typeof k !== 'string' || !/^\d+$/.test(k)) return Reflect.get(t, k);
        const u = +k;
        return gl._quiet(() => {
          const active = gl._geti(ACTIVE_TEXTURE);
          if (active !== 0x84c0 + u) gl.f.glActiveTexture(0x84c0 + u);
          let name;
          try { name = gl._geti(0x8919); } finally { if (active !== 0x84c0 + u) gl.f.glActiveTexture(active); }
          if (!name) return undefined;
          const p = (pn) => gl.f.glGetSamplerParameteriv(name, pn);
          return { name, get params() { return { minFilter: p(0x2801), magFilter: p(0x2800), compareMode: p(0x884c), wrapS: p(0x2802), wrapT: p(0x2803) }; } };
        });
      },
    });
  }
  /** Draw buffer state: `gl.blend[i].colorMask`. */
  get blend() {
    const gl = this;
    return new Proxy([], { get: (t, k) => (typeof k === 'string' && /^\d+$/.test(k) ? { colorMask: gl.f.glGetBooleani_v(0x0c23, +k) } : Reflect.get(t, k)) });
  }
  textureComplete(t, params) {
    if (!t) return false;
    const base = t.immutable ? Math.min(params.baseLevel, t.immutableLevels - 1) : params.baseLevel;
    const li = t.levelInfo[base];
    if (!li?.width || !li.height || (!t.immutable && params.maxLevel < base)) return false;
    if (t.immutable) return true;
    const cube = t.target === TEXTURE_CUBE_MAP;
    const facesComplete = (level, width, format) => {
      if (!cube) return true;
      for (let f = 0; f < 6; f++) {
        const face = t.cubeFaces.get(level * 6 + f);
        if (!face || face.width !== width || face.height !== width || face.internalFormat !== format) return false;
      }
      return true;
    };
    if (!facesComplete(base, li.width, li.internalFormat)) return false;
    if (params.minFilter === 0x2600 || params.minFilter === 0x2601) return true;
    const last = Math.min(params.maxLevel, base + Math.floor(Math.log2(Math.max(li.width, li.height, t.target === TEXTURE_3D ? li.depth : 1))));
    for (let l = base + 1; l <= last; l++) {
      const x = t.levelInfo[l];
      const shift = l - base;
      if (!x || x.internalFormat !== li.internalFormat || x.width !== Math.max(1, li.width >> shift)
        || x.height !== Math.max(1, li.height >> shift)
        || (t.target === TEXTURE_3D && x.depth !== Math.max(1, li.depth >> shift))
        || (t.target === TEXTURE_2D_ARRAY && x.depth !== li.depth)
        || !facesComplete(l, x.width, li.internalFormat)) return false;
    }
    return true;
  }

  // -- framebuffers --------------------------------------------------------------------------------------------
  _framebuffer(target) {
    const name = this._geti(target === READ_FRAMEBUFFER ? 0x8caa : 0x8ca6);
    let persist = this._cache.fb.get(name);
    if (!persist) { persist = { webglDS: undefined }; this._cache.fb.set(name, persist); }
    return new FramebufferView(this, name, target, persist);
  }
  get drawFramebuffer() { return this._framebuffer(DRAW_FRAMEBUFFER); }
  get readFramebuffer() { return this._framebuffer(READ_FRAMEBUFFER); }
  /** glCheckFramebufferStatus of a framebuffer object returned by drawFramebuffer / readFramebuffer. */
  checkFramebufferStatus(fb) {
    const t = typeof fb === 'number' ? fb : fb?.target ?? DRAW_FRAMEBUFFER;
    return this.f.glCheckFramebufferStatus(t);
  }
  /** Whether the framebuffer object bound to `target` is incomplete (INVALID_FRAMEBUFFER_OPERATION is recorded). */
  _framebufferIncomplete(target) {
    if (!this._quiet(() => this._geti(target === READ_FRAMEBUFFER ? 0x8caa : 0x8ca6))) return false;
    const status = this._quiet(() => this.checkFramebufferStatus(this._framebuffer(target)));
    if (status === 0x8cd5) return false;
    this.error(0x0506, 'the framebuffer is incomplete');
    return true;
  }
  /** The image attached to `attachment` of `fb` (or the default framebuffer's back buffer): { internalFormat, info }. */
  fbImage(fb, attachment) {
    if (!fb || fb.name === 0) {
      const alpha = this.opts.alpha !== false;
      return { internalFormat: alpha ? 0x8058 : 0x8051, info: { ...formatInfo(alpha ? 0x8058 : 0x8051), components: alpha ? 4 : 3 } };
    }
    let a;
    if (attachment >= COLOR_ATTACHMENT0 && attachment < COLOR_ATTACHMENT0 + 32) a = fb.color[attachment - COLOR_ATTACHMENT0];
    else if (attachment === DEPTH_ATTACHMENT) a = fb.depth;
    else if (attachment === STENCIL_ATTACHMENT) a = fb.stencil;
    if (!a) return null;
    const f = a.kind === 'renderbuffer' ? a.renderbuffer.internalFormat : a.texture.levelInfo[a.level]?.internalFormat ?? a.texture.levelInfo[0]?.internalFormat ?? 0;
    return { internalFormat: f, info: formatInfo(f), samples: a.kind === 'renderbuffer' ? a.renderbuffer.samples : a.texture.samples };
  }
  /** Sample count of a framebuffer's attachments (the default framebuffer: SAMPLES). */
  fbSamples(fb) {
    if (!fb || fb.name === 0) return Math.max(1, this._quiet(() => this._geti(0x80a9)));
    let s = 1;
    for (const a of [...fb.color, fb.depth, fb.stencil]) if (a) s = Math.max(s, (a.kind === 'renderbuffer' ? a.renderbuffer.samples : a.texture.samples) || 1);
    return s;
  }

  // -- transform feedback / vertex arrays / programs -------------------------------------------------------
  _xfb(name) { return this._cached('xfb', name, (n) => new XfbObj(this, n)); }
  get defaultTransformFeedback() {
    return (this._xfbDefault ??= new XfbObj(this, 0));
  }
  get currentTransformFeedback() {
    const n = this._geti(0x8e25);
    return n ? this._xfb(n) : null;
  }
  get transformFeedbacks() {
    const gl = this;
    return { values: () => [...gl._xfbs.keys()].filter((n) => gl.f.glIsTransformFeedback(n)).map((n) => gl._xfb(n)) };
  }
  get currentVertexArray() { return new VaoView(this, this._geti(0x85b5)); }
  get currentProgram() { return this._program(this._geti(0x8b8d)); }
  get shadersAndPrograms() {
    const gl = this;
    return {
      get: (name) => {
        if (!name) return undefined;
        if (gl.f.glIsShader(name)) return gl._shader(name);
        if (gl.f.glIsProgram(name)) return gl._program(name);
        return undefined;
      },
    };
  }
  /** Generic vertex attribute `i`: { kind: 'float' | 'sint' | 'uint' } (as set by glVertexAttrib* / glVertexAttribI*). */
  get currentAttribs() {
    const gl = this;
    return new Proxy([], { get: (t, k) => (typeof k === 'string' && /^\d+$/.test(k) ? { kind: gl._attribKinds[+k] ?? 'float' } : Reflect.get(t, k)) });
  }
}

// -- objects ------------------------------------------------------------------------------------------------------
class BufferObj {
  constructor(gl, name) { this.gl = gl; this.name = name; this.shadowValid = false; this.shadow = undefined; this.mapped = false; }
  get size() { return this._deletedSize ?? this.gl._withBuffer(this.name, () => Number(this.gl.f.glGetBufferParameteriv(COPY_WRITE_BUFFER, 0x8764))); }
  // Containers retain deleted buffers, but querying by rebinding the freed
  // name creates a different buffer. Keep the retained storage's dimensions.
  freeze() { this._deletedSize ??= this.size; }
}

class RenderbufferObj {
  constructor(gl, name) { this.gl = gl; this.name = name; }
  _p(pn) {
    if (this._snap) return this._snap.get(pn);
    return this.gl._withRenderbuffer(this.name, () => this.gl.f.glGetRenderbufferParameteriv(RENDERBUFFER, pn));
  }
  /**
   * A renderbuffer deleted while still attached keeps its image, but binding its (freed) name would make a new empty one:
   * its state is captured when it is deleted.
   */
  freeze() {
    if (this._snap) return;
    const snap = new Map();
    for (const pn of [0x8d42, 0x8d43, 0x8d44, 0x8cab]) snap.set(pn, this._p(pn));
    this._snap = snap;
  }
  get width() { return this._p(0x8d42); }
  get height() { return this._p(0x8d43); }
  get internalFormat() { return this._p(0x8d44); }
  get samples() { return this._p(0x8cab); }
  get info() { return formatInfo(this.internalFormat); }
}

class TextureObj {
  constructor(gl, name) { this.gl = gl; this.name = name; }
  get target() { return this.gl._texTargets.get(this.name) ?? 0; }
  /** glGetTexParameteriv of this texture. */
  _p(pn) {
    if (this._snap) return this._snap.p.get(pn);
    return this.gl._withTexture(this.name, this.target, () => this.gl.f.glGetTexParameteriv(this.target, pn));
  }
  /** As RenderbufferObj.freeze: the state of a texture deleted while attached to a framebuffer. */
  freeze() {
    if (this._snap || !this.target) return;
    const snap = { p: new Map(), lv: new Map() };
    for (const pn of [0x912f, 0x82df, 0x813c, 0x813d, 0x2801, 0x2800, 0x884c, 0x2802, 0x2803, 0x90ea]) snap.p.set(pn, this._p(pn));
    const cube = this.target === TEXTURE_CUBE_MAP;
    const base = cube ? TEXTURE_CUBE_MAP_POSITIVE_X : this.target;
    let empty = 0;
    for (let l = 0; l < 15 && empty < 2; l++) {
      let any = false;
      for (let f = 0; f < (cube ? 6 : 1); f++) {
        const info = this._level(base + f, l);
        snap.lv.set(`${base + f}:${l}`, info);
        any ||= !!info;
      }
      empty = any ? 0 : empty + 1;
    }
    this._snap = snap;
  }
  get immutable() { return this.target ? !!this._p(0x912f) : false; }
  get immutableLevels() { return this.target ? this._p(0x82df) : 0; }
  get levels() { return this.immutableLevels; }
  get viewOf() { return undefined; }
  get samples() { return this.target === TEXTURE_2D_MULTISAMPLE || this.target === TEXTURE_2D_MULTISAMPLE_ARRAY ? this._level(this.target, 0)?.samples ?? 1 : 1; }
  get params() {
    const t = this;
    return { get baseLevel() { return t._p(0x813c); }, get maxLevel() { return t._p(0x813d); }, get minFilter() { return t._p(0x2801); }, get magFilter() { return t._p(0x2800); }, get compareMode() { return t._p(0x884c); }, get wrapS() { return t._p(0x2802); }, get wrapT() { return t._p(0x2803); }, get depthStencilMode() { return t._p(0x90ea); } };
  }
  _level(target, level) {
    const gl = this.gl;
    if (this._snap) return this._snap.lv.get(`${target}:${level}`);
    return gl._withTexture(this.name, this.target, () => {
      const q = (pn) => gl.f.glGetTexLevelParameteriv(target, level, pn);
      const width = q(0x1000);
      if (!width) return undefined;
      return { width, height: q(0x1001), depth: q(0x8071), internalFormat: q(0x1003), samples: q(0x80a9) };
    });
  }
  get levelInfo() {
    const t = this;
    const target = this.target === TEXTURE_CUBE_MAP ? TEXTURE_CUBE_MAP_POSITIVE_X : this.target;
    return new Proxy([], { get: (a, k) => (typeof k === 'string' && /^\d+$/.test(k) ? (target ? t._level(target, +k) : undefined) : Reflect.get(a, k)) });
  }
  get cubeFaces() {
    const t = this;
    return { get: (key) => (t.target === TEXTURE_CUBE_MAP ? t._level(TEXTURE_CUBE_MAP_POSITIVE_X + (key % 6), Math.floor(key / 6)) : undefined) };
  }
  get width() { return this.levelInfo[0]?.width ?? 0; }
  get height() { return this.levelInfo[0]?.height ?? 0; }
  get info() { return formatInfo(this.levelInfo[0]?.internalFormat ?? 0); }
}

/** A framebuffer as the adapter sees it (draw / read variant of a persistent per-name record). */
class FramebufferView {
  constructor(gl, name, target, persist) {
    this.gl = gl; this.name = name; this.target = target; this._persist = persist;
  }
  get webglDS() { return this._persist.webglDS; }
  set webglDS(v) { this._persist.webglDS = v; }
  _att(a) {
    const gl = this.gl;
    return gl._quiet(() => {
      const p = (pn) => gl.f.glGetFramebufferAttachmentParameteriv(this.target, a, pn);
      const type = p(FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE);
      if (!type || type === NONE) return null;
      const name = p(FRAMEBUFFER_ATTACHMENT_OBJECT_NAME);
      if (type === GL_RENDERBUFFER) return { kind: 'renderbuffer', renderbuffer: gl._renderbuffer(name), level: 0, layer: -1 };
      if (type !== GL_TEXTURE) return null;
      const texture = gl._texture(name);
      const level = p(FRAMEBUFFER_ATTACHMENT_TEXTURE_LEVEL);
      const cube = texture.target === TEXTURE_CUBE_MAP;
      const layer = cube ? p(FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE) - TEXTURE_CUBE_MAP_POSITIVE_X : p(FRAMEBUFFER_ATTACHMENT_TEXTURE_LAYER);
      return { kind: 'texture', texture, level, layer };
    });
  }
  get color() {
    if (this._color) return this._color;
    if (this.name === 0) return (this._color = []);
    const n = this.gl.maxColorAttachments;
    return (this._color = Array.from({ length: n }, (_, i) => this._att(COLOR_ATTACHMENT0 + i)));
  }
  get depth() { return this.name === 0 ? null : (this._depth ??= this._att(DEPTH_ATTACHMENT)); }
  get stencil() { return this.name === 0 ? null : (this._stencil ??= this._att(STENCIL_ATTACHMENT)); }
  get readBuffer() { return this.gl._geti(0x0c02); }
  get drawBuffers() {
    if (this._db) return this._db;
    const n = this.name === 0 ? 1 : this.gl._geti(MAX_DRAW_BUFFERS);
    return (this._db = Array.from({ length: n }, (_, i) => this.gl._geti(0x8825 + i)));
  }
}

class XfbObj {
  constructor(gl, name) { this.gl = gl; this.name = name; this.written = []; }
  get _bound() { return this.gl._geti(0x8e25) === this.name; }
  get active() { return this._bound ? !!this.gl._geti(0x8e24) : !!this._active; }
  get paused() { return this._bound ? !!this.gl._geti(0x8e23) : !!this._paused; }
  freeze() {
    this._active = this.active;
    this._paused = this.paused;
    this._bindings = this.bindings;
  }
  get primitiveMode() { return this.gl._xfbMode.get(this.name); }
  get bindings() {
    if (!this._bound) return (this._bindings ?? []).map((b) => ({ ...b, buffer: b.buffer && this.gl.f.glIsBuffer(b.buffer.name) ? b.buffer : null }));
    const gl = this.gl;
    const n = gl._geti(0x8c8b) || 4; // MAX_TRANSFORM_FEEDBACK_SEPARATE_ATTRIBS
    return Array.from({ length: n }, (_, i) => gl._quiet(() => ({
      buffer: gl._buffer(gl.f.glGetIntegeri_v(0x8c8f, i)),
      offset: Number(gl.f.glGetInteger64i_v?.(0x8c84, i) ?? gl.f.glGetIntegeri_v(0x8c84, i)),
      size: Number(gl.f.glGetInteger64i_v?.(0x8c85, i) ?? gl.f.glGetIntegeri_v(0x8c85, i)) || -1,
    })));
  }
}

class VaoView {
  constructor(gl, name) { this.gl = gl; this.name = name; }
  get elementBuffer() { return this.gl._buffer(this.gl._geti(0x8895)); }
  get attribs() {
    const gl = this.gl;
    const n = Math.min(gl._geti(MAX_VERTEX_ATTRIBS), gl.maxVertexAttribsCap);
    return Array.from({ length: n }, (_, i) => gl._quiet(() => {
      const p = (pn) => gl.f.glGetVertexAttribiv(i, pn);
      return { enabled: !!p(0x8622), size: p(0x8623), type: p(0x8625), integer: !!p(0x88fd), binding: p(0x82d4) ?? i, relativeOffset: p(0x82d5) ?? 0 };
    }));
  }
  get bindings() {
    const gl = this.gl;
    const n = Math.min(gl._geti(MAX_VERTEX_ATTRIBS), gl.maxVertexAttribsCap);
    return Array.from({ length: n }, (_, i) => gl._quiet(() => {
      const q = (pn) => gl.f.glGetIntegeri_v(pn, i);
      return { buffer: gl._buffer(q(0x8f4f)), offset: q(0x82d7), stride: q(0x82d8), divisor: q(0x82d6) };
    }));
  }
}

class ShaderObj {
  constructor(gl, name) { this.gl = gl; this.name = name; this.webgl = null; this.compiled = null; }
  get _o() { let o = this.gl._shaderOverlay.get(this.name); if (!o) { o = {}; this.gl._shaderOverlay.set(this.name, o); } return o; }
  get type() { return this.gl.f.glGetShaderiv(this.name, 0x8b4f); }
  get source() { return this.gl.f.glGetShaderSource(this.name); }
  get compileStatus() { return this._o.compileStatus ?? !!this.gl.f.glGetShaderiv(this.name, 0x8b81); }
  set compileStatus(v) { this._o.compileStatus = v; }
  get infoLog() { return this._o.infoLog ?? this.gl.f.glGetShaderInfoLog(this.name); }
  set infoLog(v) { this._o.infoLog = v; }
}

/** GL type enum -> the TS engine's GLSL type descriptor ({ k, s, c } plus component count n). */
const GLSL_TYPES = (() => {
  const t = new Map();
  const scalar = (e, s) => t.set(e, { k: 'scalar', s, n: 1 });
  const vec = (e, s, n) => t.set(e, { k: 'vector', s, n });
  scalar(0x1406, 'float'); scalar(0x1404, 'int'); scalar(0x1405, 'uint'); scalar(0x8b56, 'bool');
  vec(0x8b50, 'float', 2); vec(0x8b51, 'float', 3); vec(0x8b52, 'float', 4);
  vec(0x8b53, 'int', 2); vec(0x8b54, 'int', 3); vec(0x8b55, 'int', 4);
  vec(0x8dc6, 'uint', 2); vec(0x8dc7, 'uint', 3); vec(0x8dc8, 'uint', 4);
  vec(0x8b57, 'bool', 2); vec(0x8b58, 'bool', 3); vec(0x8b59, 'bool', 4);
  // matrices: [enum, columns, rows]
  for (const [e, c, r] of [[0x8b5a, 2, 2], [0x8b5b, 3, 3], [0x8b5c, 4, 4], [0x8b65, 2, 3], [0x8b66, 2, 4], [0x8b67, 3, 2], [0x8b68, 3, 4], [0x8b69, 4, 2], [0x8b6a, 4, 3]]) {
    t.set(e, { k: 'matrix', s: 'float', c, r, n: c * r });
  }
  // samplers: [enum, dim, arrayed, shadow, scalar kind]
  for (const [e, dim, arrayed, shadow, s, ms = false] of [[0x8b5e, '2D', false, false, 'float'], [0x8b5f, '3D', false, false, 'float'], [0x8b60, 'Cube', false, false, 'float'],
    [0x8b62, '2D', false, true, 'float'], [0x8dc1, '2D', true, false, 'float'], [0x8dc4, '2D', true, true, 'float'], [0x8dc5, 'Cube', false, true, 'float'],
    [0x8dca, '2D', false, false, 'int'], [0x8dcb, '3D', false, false, 'int'], [0x8dcc, 'Cube', false, false, 'int'], [0x8dcf, '2D', true, false, 'int'],
    [0x8dd2, '2D', false, false, 'uint'], [0x8dd3, '3D', false, false, 'uint'], [0x8dd4, 'Cube', false, false, 'uint'], [0x8dd7, '2D', true, false, 'uint'],
    [0x9108, '2D', false, false, 'float', true], [0x9109, '2D', true, false, 'float', true],
    [0x910c, '2D', false, false, 'int', true], [0x910d, '2D', true, false, 'int', true],
    [0x910e, '2D', false, false, 'uint', true], [0x910f, '2D', true, false, 'uint', true]]) {
    t.set(e, { k: 'sampler', dim, arrayed, ms, shadow, s, n: 1 });
  }
  return t;
})();

class ProgramObj {
  constructor(gl, name) { this.gl = gl; this.name = name; this.uboBindings = []; }
  /** Static part of the link layout (attributes, blocks, samplers, fragment outputs, xfb strides), cached per link. */
  get _static() {
    const gl = this.gl;
    let c = gl._layouts.get(this.name);
    if (c) return c;
    const f = gl.f, n = this.name;
    c = { attributes: [], blocks: [], samplers: [], fragOutputs: [], xfbStrides: null };
    const na = f.glGetProgramiv(n, 0x8b89);
    for (let i = 0; i < na; i++) {
      const a = f.glGetActiveAttrib(n, i);
      if (!a) continue;
      c.attributes.push({ name: a.name, size: a.size, type: GLSL_TYPES.get(a.type) ?? { k: 'scalar', s: 'float', n: 1 }, location: f.glGetAttribLocation(n, a.name) });
    }
    const nb = f.glGetProgramiv(n, 0x8a36);
    for (let i = 0; i < nb; i++) c.blocks.push({ name: f.glGetActiveUniformBlockName(n, i), size: f.glGetActiveUniformBlockiv(n, i, 0x8a40), index: i });
    const nu = f.glGetProgramiv(n, 0x8b86);
    for (let i = 0; i < nu; i++) {
      const u = f.glGetActiveUniform(n, i);
      const type = u && GLSL_TYPES.get(u.type);
      if (!type || type.k !== 'sampler') continue;
      const base = u.name.replace(/\[0\]$/, '');
      for (let j = 0; j < u.size; j++) {
        const glName = u.size > 1 || u.name.endsWith('[0]') ? `${base}[${j}]` : base;
        c.samplers.push({ type, glName, location: f.glGetUniformLocation(n, glName) });
      }
    }
    const nout = f.glGetProgramInterfaceiv(n, 0x92e4, 0x92f5);
    for (let i = 0; i < nout; i++) {
      const [loc, type, arr] = f.glGetProgramResourceiv(n, 0x92e4, i, 3, [0x930e, 0x92fa, 0x92fb]);
      const t = GLSL_TYPES.get(type) ?? { k: 'scalar', s: 'float', n: 1 };
      c.fragOutputs.push({ location: loc, type: arr > 1 ? { k: 'array', n: arr, of: t } : t });
    }
    const nv = f.glGetProgramiv(n, 0x8c83);
    if (nv > 0) {
      const sizes = [];
      for (let i = 0; i < nv; i++) {
        const v = f.glGetTransformFeedbackVarying(n, i);
        const t = v && GLSL_TYPES.get(v.type);
        sizes.push(t ? 4 * t.n * v.size : 0);
      }
      c.xfbStrides = f.glGetProgramiv(n, 0x8c7f) === 0x8c8c ? [sizes.reduce((a, b) => a + b, 0)] : sizes;
    }
    gl._layouts.set(this.name, c);
    return c;
  }
  /** The link layout of the TS engine (null before a successful link): units and block bindings are read live. */
  get layout() {
    const gl = this.gl;
    if (!gl.f.glGetProgramiv(this.name, 0x8b82)) return null;
    const c = this._static;
    const f = gl.f, n = this.name;
    return {
      attributes: c.attributes,
      fragOutputs: c.fragOutputs,
      get uniformBlocks() { return c.blocks.map((b) => ({ ...b, binding: f.glGetActiveUniformBlockiv(n, b.index, 0x8a3f) })); },
      get samplers() { return c.samplers.map((s) => {
        const v = s.location < 0 ? 0 : f.glGetUniformiv(n, s.location);
        return { ...s, unit: Number(Array.isArray(v) || ArrayBuffer.isView(v) ? v[0] : v) };
      }); },
    };
  }
  get xfb() {
    if (!this.gl.f.glGetProgramiv(this.name, 0x8b82)) return undefined;
    const s = this._static.xfbStrides;
    return s ? { strides: s } : undefined;
  }
  get _o() { let o = this.gl._programOverlay.get(this.name); if (!o) { o = {}; this.gl._programOverlay.set(this.name, o); } return o; }
  get linkStatus() { return this._o.linkStatus ?? !!this.gl.f.glGetProgramiv(this.name, 0x8b82); }
  set linkStatus(v) { this._o.linkStatus = v; }
  get infoLog() { return this._o.infoLog ?? this.gl.f.glGetProgramInfoLog(this.name); }
  set infoLog(v) { this._o.infoLog = v; }
  get shaders() { return new Set(this.gl.f.glGetAttachedShaders(this.name).map((n) => this.gl._shader(n))); }
}

// -- per-command hooks ------------------------------------------------------------------------------------------
const HOOKS = {
  glDeleteBuffers: { before(gl, [, names]) { for (const n of names ?? []) if (n && gl.f.glIsBuffer(n)) gl._quiet(() => gl._buffer(n).freeze()); } },
  glGenBuffers: { after(gl, _a, names) { for (const n of names) gl._cache.buffer.delete(n); return names; } },
  glBindTexture: { before(gl, [target, name]) { if (name && !gl._texTargets.has(name) && TEXTURE_BINDING[target]) gl._texTargets.set(name, target); } },
  glDeleteRenderbuffers: { before(gl, [, names]) { for (const n of names ?? []) if (n) gl._quiet(() => gl._renderbuffer(n).freeze()); } },
  glDeleteTextures: { before(gl, [, names]) { for (const n of names ?? []) if (n) gl._quiet(() => gl._texture(n).freeze()); } },
  // (a generated name may reuse a deleted one: its object state starts afresh)
  glGenRenderbuffers: { after(gl, _a, names) { for (const n of names) gl._cache.renderbuffer.delete(n); return names; } },
  glGenTextures: { after(gl, _a, names) { for (const n of names) { gl._cache.texture.delete(n); gl._texTargets.delete(n); } return names; } },
  glGenTransformFeedbacks: { after(gl, _a, names) { for (const n of names) gl._xfbs.set(n, true); return names; } },
  glBindTransformFeedback: { before(gl) { const n = gl._geti(0x8e25); (n ? gl._xfb(n) : gl.defaultTransformFeedback).freeze(); } },
  glDeleteTransformFeedbacks: { after(gl, [, names], r) { for (const n of names ?? []) gl._xfbs.delete(n); return r; } },
  glBeginTransformFeedback: { before(gl, [mode]) { const n = gl._geti(0x8e25); gl._xfbMode.set(n, mode); (n ? gl._xfb(n) : gl.defaultTransformFeedback).written = []; } },
  glAttachShader: { before(gl) { gl._pushGlsl(); } },
  glCompileShader: { before(gl, [name]) { gl._shaderOverlay.delete(name); gl._pushGlsl(); } },
  glLinkProgram: { before(gl, [name]) { gl._programOverlay.delete(name); gl._layouts.delete(name); gl._pushGlsl(); } },
  glCreateProgram: { after(gl, _a, name) { gl._layouts.delete(name); return name; } },
  glGetShaderiv: { after(gl, [name, pname], v) { return pname === 0x8b81 && gl._shaderOverlay.get(name)?.compileStatus !== undefined ? +gl._shaderOverlay.get(name).compileStatus : v; } },
  glGetProgramiv: { after(gl, [name, pname], v) { return pname === 0x8b82 && gl._programOverlay.get(name)?.linkStatus !== undefined ? +gl._programOverlay.get(name).linkStatus : v; } },
  glGetShaderInfoLog: { after(gl, [name], v) { return gl._shaderOverlay.get(name)?.infoLog ?? v; } },
  glGetProgramInfoLog: { after(gl, [name], v) { return gl._programOverlay.get(name)?.infoLog ?? v; } },
  glCheckFramebufferStatus: { after(gl, [target], status) {
    if (![FRAMEBUFFER, READ_FRAMEBUFFER, DRAW_FRAMEBUFFER].includes(target)) return status;
    return gl.checkFramebufferStatus(gl._framebuffer(target));
  } },
  glUseProgram: { guard(gl, [name]) {
    if (!name || gl._programOverlay.get(name)?.linkStatus !== false) return false;
    gl.error(0x0502, 'glUseProgram: program failed WebGL link validation');
    return true;
  } },
  glGetIntegerv: { after(gl, [pname], v) { return pname === MAX_VERTEX_ATTRIBS ? Math.min(Array.isArray(v) ? v[0] : v, gl.maxVertexAttribsCap) : v; } },
  glGetInteger: { after(gl, [pname], v) { return pname === MAX_VERTEX_ATTRIBS ? Math.min(v, gl.maxVertexAttribsCap) : v; } },
};
// The TS engine checks framebuffer completeness through `this.checkFramebufferStatus(fb)`, which the adapter overrides with
// the WebGL / ES 3.0 rules (color-renderable formats, equal sizes ...): glCheckFramebufferStatus and the commands that
// read or write the framebuffer must see the overridden check. (The engine's own check still runs inside the command.)
HOOKS.glCheckFramebufferStatus = {
  call(gl, [target], f) {
    if (target !== FRAMEBUFFER && target !== READ_FRAMEBUFFER && target !== DRAW_FRAMEBUFFER) return f(target);
    return gl.checkFramebufferStatus(gl._framebuffer(target === READ_FRAMEBUFFER ? READ_FRAMEBUFFER : DRAW_FRAMEBUFFER));
  },
};
const readGuard = { guard: (gl) => gl._framebufferIncomplete(READ_FRAMEBUFFER) };
const drawGuard = { guard: (gl) => gl._framebufferIncomplete(DRAW_FRAMEBUFFER) };
for (const n of ['glReadPixels', 'glCopyTexImage1D', 'glCopyTexImage2D', 'glCopyTexSubImage1D', 'glCopyTexSubImage2D', 'glCopyTexSubImage3D']) HOOKS[n] = readGuard;
for (const n of ['glClear', 'glClearBufferfv', 'glClearBufferiv', 'glClearBufferuiv', 'glClearBufferfi', 'glDrawArrays', 'glDrawElements', 'glDrawRangeElements',
  'glDrawArraysInstanced', 'glDrawElementsInstanced', 'glMultiDrawArrays', 'glMultiDrawElements']) HOOKS[n] = drawGuard;
HOOKS.glBlitFramebuffer = { guard: (gl) => gl._framebufferIncomplete(READ_FRAMEBUFFER) || gl._framebufferIncomplete(DRAW_FRAMEBUFFER) };
for (const n of ['glVertexAttrib1f', 'glVertexAttrib2f', 'glVertexAttrib3f', 'glVertexAttrib4f', 'glVertexAttrib1fv', 'glVertexAttrib2fv', 'glVertexAttrib3fv', 'glVertexAttrib4fv']) {
  HOOKS[n] = { before(gl, [i]) { gl._attribKinds[i] = 'float'; } };
}
for (const n of ['glVertexAttribI4i', 'glVertexAttribI4iv']) HOOKS[n] = { before(gl, [i]) { gl._attribKinds[i] = 'sint'; } };
for (const n of ['glVertexAttribI4ui', 'glVertexAttribI4uiv']) HOOKS[n] = { before(gl, [i]) { gl._attribKinds[i] = 'uint'; } };
// Reject attribute indices outside the limit reported by this WebGL context.
const attribGuard = (at) => (gl, args) => {
  if ((args[at] >>> 0) < gl.maxVertexAttribsCap) return false;
  gl.error(0x0501, 'vertex attribute index >= MAX_VERTEX_ATTRIBS');
  return true;
};
for (const n of ['glEnableVertexAttribArray', 'glDisableVertexAttribArray', 'glVertexAttribPointer', 'glVertexAttribIPointer', 'glVertexAttribDivisor',
  'glGetVertexAttribfv', 'glGetVertexAttribiv', 'glGetVertexAttribIiv', 'glGetVertexAttribIuiv', 'glGetVertexAttribPointerv']) HOOKS[n] = { guard: attribGuard(0) };
for (const n of ['glVertexAttrib1f', 'glVertexAttrib2f', 'glVertexAttrib3f', 'glVertexAttrib4f', 'glVertexAttrib1fv', 'glVertexAttrib2fv', 'glVertexAttrib3fv', 'glVertexAttrib4fv',
  'glVertexAttribI4i', 'glVertexAttribI4iv', 'glVertexAttribI4ui', 'glVertexAttribI4uiv']) HOOKS[n].guard = attribGuard(0);
void FRAMEBUFFER; void ARRAY_BUFFER; void GL_BACK; void TEXTURE_BINDING;

/**
 * Every derived-state getter runs its queries quietly: an error a query raises (a state the engine cannot answer yet) must
 * not show up in the application's glGetError.
 */
for (const [cls, except] of [[RustGL, new Set(['errorFlags', 'device'])], [BufferObj, new Set()], [RenderbufferObj, new Set()], [TextureObj, new Set()],
  [FramebufferView, new Set()], [XfbObj, new Set()], [VaoView, new Set()], [ShaderObj, new Set(['_o'])], [ProgramObj, new Set(['_o'])]]) {
  for (const [key, d] of Object.entries(Object.getOwnPropertyDescriptors(cls.prototype))) {
    if (!d.get || except.has(key) || key.startsWith('_')) continue;
    const get = d.get;
    Object.defineProperty(cls.prototype, key, {
      ...d,
      get() { return (this.gl ?? this)._quiet(() => get.call(this)); },
    });
  }
}

/**
 * The facade context wrapped as the object WebGL2Adapter expects. A Proxy: members of RustGL first, then the facade's
 * glXxx commands (wrapped by RustGL._command), nothing else (so the object is not a thenable).
 */
export function wrapFacade(facade, opts) {
  const gl = new RustGL(facade, opts);
  return new Proxy(gl, {
    get(t, k, r) {
      if (k in t) return Reflect.get(t, k, r);
      if (typeof k === 'string' && /^gl[A-Z]/.test(k)) return t._command(k);
      return undefined;
    },
    set(t, k, v) { t[k] = v; return true; },
  });
}
