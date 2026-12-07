// @worldeditaxe/twilight-web/gl-utils: the GL boilerplate every demo writes, written with the public GL API (gl.gl* and
// the GL_* constants), so it reads as an example of it. Optional: the main entry does not import it.
//
//   import { glStage, createProgram, uniforms, mesh } from '@worldeditaxe/twilight-web/gl-utils';
//   export const start = glStage({ profile: 'es' }, ({ gl }) => {
//     const prog = createProgram(gl, { vertex, fragment });       // throws with the info log
//     const tri = mesh(gl, { vertices, stride: 8, attributes: [{ location: 0, size: 2, offset: 0 }] });
//     return { frame() { gl.glUseProgram(prog); tri.draw(); } };
//   });                                                             // then run(canvas, start) of ./stage
import { createGLSync, type GLOptions, type TwilightGL } from './index.js';
import type { Stage, StageContext } from './stage.js';
import {
  GL_ARRAY_BUFFER, GL_CLAMP_TO_EDGE, GL_COLOR_ATTACHMENT0, GL_COMPILE_STATUS, GL_COMPUTE_SHADER, GL_DEPTH_ATTACHMENT,
  GL_DEPTH_STENCIL_ATTACHMENT, GL_DEPTH24_STENCIL8, GL_DEPTH32F_STENCIL8, GL_ELEMENT_ARRAY_BUFFER, GL_FLOAT,
  GL_FRAGMENT_SHADER, GL_FRAMEBUFFER, GL_FRAMEBUFFER_COMPLETE, GL_GEOMETRY_SHADER, GL_LINEAR, GL_LINEAR_MIPMAP_LINEAR,
  GL_LINK_STATUS, GL_NEAREST, GL_NONE, GL_STATIC_DRAW, GL_TEXTURE_2D, GL_TEXTURE_CUBE_MAP, GL_TEXTURE_CUBE_MAP_POSITIVE_X,
  GL_TEXTURE_MAG_FILTER, GL_TEXTURE_MIN_FILTER, GL_TEXTURE_WRAP_R, GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_TEXTURE0,
  GL_TRIANGLES, GL_UNSIGNED_BYTE, GL_UNSIGNED_INT, GL_UNSIGNED_SHORT, GL_VERSION, GL_VERTEX_SHADER, GL_RGBA, GL_RGBA8,
} from './gl-enums.js';

export type { TwilightGL };

// -- shaders and programs ----------------------------------------------------------------------------------------------

/** Compiles one shader; throws with `file` and the info log. */
export function compileShader(gl: TwilightGL, type: number, source: string, file = 'shader'): number {
  const s = gl.glCreateShader(type);
  gl.glShaderSource(s, source);
  gl.glCompileShader(s);
  if (!gl.glGetShaderiv(s, GL_COMPILE_STATUS)) {
    const log = gl.glGetShaderInfoLog(s);
    gl.glDeleteShader(s);
    throw new Error(`${file} does not compile:\n${log}`);
  }
  return s;
}

/** Links compiled shaders into a program (the shaders are deleted); throws with the info log. */
export function linkProgram(gl: TwilightGL, shaders: number[], name = 'program'): number {
  const p = gl.glCreateProgram();
  for (const s of shaders) gl.glAttachShader(p, s);
  gl.glLinkProgram(p);
  for (const s of shaders) gl.glDeleteShader(s);
  if (!gl.glGetProgramiv(p, GL_LINK_STATUS)) {
    const log = gl.glGetProgramInfoLog(p);
    gl.glDeleteProgram(p);
    throw new Error(`${name} does not link:\n${log}`);
  }
  return p;
}

export interface ProgramSources { vertex?: string; fragment?: string; geometry?: string; compute?: string }

/** A program from GLSL sources (vertex + fragment [+ geometry], or compute alone); `name` labels errors. */
export function createProgram(gl: TwilightGL, src: ProgramSources, name = 'program'): number {
  const stages: [number, string | undefined, string][] = [
    [GL_VERTEX_SHADER, src.vertex, `${name}.vert`], [GL_GEOMETRY_SHADER, src.geometry, `${name}.geom`],
    [GL_FRAGMENT_SHADER, src.fragment, `${name}.frag`], [GL_COMPUTE_SHADER, src.compute, `${name}.comp`],
  ];
  const shaders: number[] = [];
  try {
    for (const [type, code, file] of stages) if (code) shaders.push(compileShader(gl, type, code, file));
  } catch (e) {
    for (const s of shaders) gl.glDeleteShader(s);
    throw e;
  }
  return linkProgram(gl, shaders, name);
}

/** The uniform locations of `names` in `prog`, as an object. */
export function uniforms<K extends string>(gl: TwilightGL, prog: number, names: readonly K[]): Record<K, number> {
  const out = {} as Record<K, number>;
  for (const n of names) out[n] = gl.glGetUniformLocation(prog, n);
  return out;
}

// -- textures and framebuffers -----------------------------------------------------------------------------------------

export interface TextureOptions {
  /** GL_LINEAR (default) or GL_NEAREST; with levels > 1 the minifier is GL_LINEAR_MIPMAP_LINEAR. */
  filter?: number;
  /** GL_CLAMP_TO_EDGE (default), GL_REPEAT ... */
  wrap?: number;
  levels?: number;
  /** Initial texels for level 0 (RGBA8 unless `format` / `type` say otherwise). */
  data?: ArrayBufferView | null;
  /** The pixel format and type of `data` (default GL_RGBA, GL_UNSIGNED_BYTE). */
  format?: number;
  type?: number;
}

/** A 2D texture with immutable storage (`internalFormat`: GL_RGBA8, GL_RGBA16F, GL_DEPTH_COMPONENT32F ...). */
export function texture2D(gl: TwilightGL, width: number, height: number, internalFormat: number, o: TextureOptions = {}): number {
  const { filter = GL_LINEAR, wrap = GL_CLAMP_TO_EDGE, levels = 1 } = o;
  const [t] = gl.glGenTextures(1);
  gl.glBindTexture(GL_TEXTURE_2D, t);
  gl.glTexStorage2D(GL_TEXTURE_2D, levels, internalFormat, width, height);
  if (o.data) gl.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, o.format ?? GL_RGBA, o.type ?? GL_UNSIGNED_BYTE, o.data);
  if (o.data && levels > 1) gl.glGenerateMipmap(GL_TEXTURE_2D);
  gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, levels > 1 && filter === GL_LINEAR ? GL_LINEAR_MIPMAP_LINEAR : filter);
  gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter === GL_NEAREST ? GL_NEAREST : GL_LINEAR);
  gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrap);
  gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrap);
  return t;
}

/** A cube map with immutable storage; `faces`: six RGBA8 images (+X, -X, +Y, -Y, +Z, -Z) or none. */
export function cubemap(gl: TwilightGL, size: number, internalFormat: number, faces?: ArrayBufferView[], o: Omit<TextureOptions, 'data'> = {}): number {
  const { filter = GL_LINEAR, levels = 1 } = o;
  const [t] = gl.glGenTextures(1);
  gl.glBindTexture(GL_TEXTURE_CUBE_MAP, t);
  gl.glTexStorage2D(GL_TEXTURE_CUBE_MAP, levels, internalFormat, size, size);
  faces?.forEach((data, i) => gl.glTexSubImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, 0, 0, 0, size, size, o.format ?? GL_RGBA, o.type ?? GL_UNSIGNED_BYTE, data));
  if (faces && levels > 1) gl.glGenerateMipmap(GL_TEXTURE_CUBE_MAP);
  gl.glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, levels > 1 ? GL_LINEAR_MIPMAP_LINEAR : filter);
  gl.glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, filter);
  for (const p of [GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_TEXTURE_WRAP_R]) gl.glTexParameteri(GL_TEXTURE_CUBE_MAP, p, GL_CLAMP_TO_EDGE);
  return t;
}

/** A framebuffer with `color` textures (attachments 0..n) and an optional depth (or depth-stencil) texture; throws when incomplete. */
export function framebuffer(gl: TwilightGL, color: number[], depth = 0, depthStencil = false): number {
  const [fb] = gl.glGenFramebuffers(1);
  gl.glBindFramebuffer(GL_FRAMEBUFFER, fb);
  color.forEach((t, i) => gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i, GL_TEXTURE_2D, t, 0));
  if (depth) gl.glFramebufferTexture2D(GL_FRAMEBUFFER, depthStencil ? GL_DEPTH_STENCIL_ATTACHMENT : GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depth, 0);
  gl.glDrawBuffers(Math.max(1, color.length), color.length ? color.map((_, i) => GL_COLOR_ATTACHMENT0 + i) : [GL_NONE]);
  const status = gl.glCheckFramebufferStatus(GL_FRAMEBUFFER);
  gl.glBindFramebuffer(GL_FRAMEBUFFER, 0);
  if (status !== GL_FRAMEBUFFER_COMPLETE) throw new Error(`framebuffer incomplete (0x${status.toString(16)})`);
  return fb;
}

/** Color textures and an optional depth texture with their framebuffer, recreated by resize(). */
export interface RenderTarget {
  fb: number;
  colors: number[];
  depth: number;
  width: number;
  height: number;
  /** Binds the framebuffer and sets the viewport to it. */
  bind(): void;
  resize(width: number, height: number): void;
  destroy(): void;
}

/** A render target: `colors` internal formats (default [GL_RGBA8]; GL_RGBA16F for HDR ...), `depth` a depth format
 *  (GL_DEPTH_COMPONENT24 ...; filtered with `depthFilter`, GL_LINEAR for a shadow map's hardware PCF). */
export function renderTarget(gl: TwilightGL, width: number, height: number,
  { colors = [GL_RGBA8 as number], depth = 0, filter = GL_LINEAR as number, depthFilter = GL_NEAREST as number } = {}): RenderTarget {
  const t: RenderTarget = {
    fb: 0, colors: [], depth: 0, width, height,
    bind() { gl.glBindFramebuffer(GL_FRAMEBUFFER, t.fb); gl.glViewport(0, 0, t.width, t.height); },
    resize(w, h) { t.destroy(); make(w, h); },
    destroy() {
      gl.glDeleteFramebuffers(1, [t.fb]);
      gl.glDeleteTextures(t.colors.length + (t.depth ? 1 : 0), t.depth ? [...t.colors, t.depth] : t.colors);
    },
  };
  const make = (w: number, h: number) => {
    t.width = w; t.height = h;
    t.colors = colors.map((f) => texture2D(gl, w, h, f, { filter }));
    t.depth = depth ? texture2D(gl, w, h, depth, { filter: depthFilter }) : 0;
    t.fb = framebuffer(gl, t.colors, t.depth, depth === GL_DEPTH24_STENCIL8 || depth === GL_DEPTH32F_STENCIL8);
  };
  make(width, height);
  return t;
}

/** Two render targets to ping-pong between (blur passes, simulations): draw into `write` reading `read`, then swap(). */
export interface PingPong {
  read: RenderTarget;
  write: RenderTarget;
  swap(): void;
  resize(width: number, height: number): void;
  destroy(): void;
}
export function pingPong(gl: TwilightGL, width: number, height: number, internalFormat: number): PingPong {
  const p: PingPong = {
    read: renderTarget(gl, width, height, { colors: [internalFormat] }),
    write: renderTarget(gl, width, height, { colors: [internalFormat] }),
    swap() { [p.read, p.write] = [p.write, p.read]; },
    resize(w, h) { p.read.resize(w, h); p.write.resize(w, h); },
    destroy() { p.read.destroy(); p.write.destroy(); },
  };
  return p;
}

/** Binds `texture` to texture unit `unit` (GL_TEXTURE_2D unless `target`). */
export function bindTexture(gl: TwilightGL, unit: number, texture: number, target: number = GL_TEXTURE_2D): void {
  gl.glActiveTexture(GL_TEXTURE0 + unit);
  gl.glBindTexture(target, texture);
}

// -- geometry ----------------------------------------------------------------------------------------------------------

/** The GLSL header for the context: '#version 320 es' + precision for OpenGL ES, '#version 460 core' otherwise. */
export function glslHeader(gl: TwilightGL): string {
  return gl.profile === 'es' ? '#version 320 es\nprecision highp float;\n' : '#version 460 core\n';
}

/** A vertex shader for fullscreen passes: one triangle from gl_VertexID, `vUv` 0..1. */
export const FULLSCREEN_VERTEX = `out vec2 vUv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  vUv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
`;

/** Fullscreen passes: draw() binds `program` (if given) and an empty vertex array and draws the triangle. */
export interface Fullscreen { vao: number; draw(program?: number): void; destroy(): void }
export function fullscreen(gl: TwilightGL): Fullscreen {
  const [vao] = gl.glGenVertexArrays(1);
  return {
    vao,
    draw(program) {
      if (program) gl.glUseProgram(program);
      gl.glBindVertexArray(vao);
      gl.glDrawArrays(GL_TRIANGLES, 0, 3);
    },
    destroy() { gl.glDeleteVertexArrays(1, [vao]); },
  };
}

/** A separable Gaussian blur (9 taps in 5 bilinear fetches per axis) over a ping-pong pair. */
export interface Blur {
  /** Blurs `source` into `pp` (`passes` horizontal + vertical rounds, `spread` texels apart); returns the texture holding it. */
  run(source: number, pp: PingPong, opts?: { passes?: number; spread?: number | number[] }): number;
  destroy(): void;
}
export function createBlur(gl: TwilightGL): Blur {
  const head = glslHeader(gl);
  const program = createProgram(gl, {
    vertex: head + FULLSCREEN_VERTEX,
    fragment: `${head}in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uImage;
uniform vec2 uDir;
void main() {
  const float w[3] = float[3](0.227027, 0.316216, 0.070270);
  const float o[3] = float[3](0.0, 1.384615, 3.230769);
  vec3 c = texture(uImage, vUv).rgb * w[0];
  for (int i = 1; i < 3; i++) {
    c += texture(uImage, vUv + uDir * o[i]).rgb * w[i];
    c += texture(uImage, vUv - uDir * o[i]).rgb * w[i];
  }
  fragColor = vec4(c, 1.0);
}
`,
  }, 'blur');
  const dir = gl.glGetUniformLocation(program, 'uDir');
  const tri = fullscreen(gl);
  return {
    run(source, pp, { passes = 1, spread = 1 } = {}) {
      gl.glUseProgram(program);
      let input = source;
      for (let i = 0; i < passes; i++) {
        const s = Array.isArray(spread) ? spread[i] ?? spread[spread.length - 1] : spread;
        for (const [x, y] of [[s / pp.write.width, 0], [0, s / pp.write.height]]) {
          pp.write.bind();
          bindTexture(gl, 0, input);
          gl.glUniform2f(dir, x, y);
          tri.draw();
          pp.swap();
          input = pp.read.colors[0];
        }
      }
      return input;
    },
    destroy() { tri.destroy(); gl.glDeleteProgram(program); },
  };
}

export interface MeshAttribute {
  location: number;
  /** Components (1..4). */
  size: number;
  /** Byte offset in a vertex (or an instance). */
  offset: number;
  /** GL_FLOAT (default) ... */
  type?: number;
  normalized?: boolean;
}

export interface MeshOptions {
  vertices: ArrayBufferView;
  /** Bytes per vertex. */
  stride: number;
  attributes: MeshAttribute[];
  indices?: Uint16Array | Uint32Array;
  /** Per-instance data: a second buffer advanced once per instance. */
  instances?: { data: ArrayBufferView; stride: number; attributes: MeshAttribute[] };
  usage?: number;
}

/** Interleaved vertices (+ indices, + per-instance data) in buffers, described by a vertex array. */
export interface Mesh {
  vao: number;
  buffers: number[];
  /** Vertices, or indices when indexed. */
  count: number;
  /** Instances in the per-instance buffer (0: not instanced). */
  instances: number;
  indexType: number;
  /** Draws it (GL_TRIANGLES unless `mode`; every instance of the per-instance buffer unless `instances`). */
  draw(mode?: number, instances?: number): void;
  destroy(): void;
}
export function mesh(gl: TwilightGL, o: MeshOptions): Mesh {
  const [vao] = gl.glGenVertexArrays(1);
  gl.glBindVertexArray(vao);
  const buffers: number[] = [];
  const upload = (target: number, data: ArrayBufferView) => {
    const [b] = gl.glGenBuffers(1);
    gl.glBindBuffer(target, b);
    gl.glBufferData(target, data, o.usage ?? GL_STATIC_DRAW);
    buffers.push(b);
  };
  const describe = (attributes: MeshAttribute[], stride: number, divisor: number) => {
    for (const a of attributes) {
      gl.glEnableVertexAttribArray(a.location);
      gl.glVertexAttribPointer(a.location, a.size, a.type ?? GL_FLOAT, !!a.normalized, stride, a.offset);
      if (divisor) gl.glVertexAttribDivisor(a.location, divisor);
    }
  };
  upload(GL_ARRAY_BUFFER, o.vertices);
  describe(o.attributes, o.stride, 0);
  if (o.instances) {
    upload(GL_ARRAY_BUFFER, o.instances.data);
    describe(o.instances.attributes, o.instances.stride, 1);
  }
  if (o.indices) upload(GL_ELEMENT_ARRAY_BUFFER, o.indices);
  gl.glBindVertexArray(0);
  const indexType = o.indices instanceof Uint16Array ? GL_UNSIGNED_SHORT : GL_UNSIGNED_INT;
  const count = o.indices ? o.indices.length : o.vertices.byteLength / o.stride;
  const instanceCount = o.instances ? o.instances.data.byteLength / o.instances.stride : 0;
  return {
    vao, buffers, count, indexType, instances: instanceCount,
    draw(mode = GL_TRIANGLES, instances = instanceCount) {
      gl.glBindVertexArray(vao);
      if (o.indices) {
        if (instances) gl.glDrawElementsInstanced(mode, count, indexType, 0, instances);
        else gl.glDrawElements(mode, count, indexType, 0);
      } else if (instances) gl.glDrawArraysInstanced(mode, 0, count, instances);
      else gl.glDrawArrays(mode, 0, count);
    },
    destroy() {
      gl.glDeleteBuffers(buffers.length, buffers);
      gl.glDeleteVertexArrays(1, [vao]);
    },
  };
}

// -- the stage -------------------------------------------------------------------------------------------------------

/** What a GL scene gets: the stage context and the GL context presenting on its canvas. */
export interface GLSceneContext extends StageContext {
  gl: TwilightGL;
}

/** A GL scene: called every frame with the time in seconds and the step since the last frame. */
export interface GLScene {
  frame(time: number, dt: number): void;
  /** The drawing buffer changed size (the default framebuffer already has it). */
  resize?(width: number, height: number): void;
  destroy?(): void;
}

/**
 * A stage (for run() of ./stage) from a GL scene: creates the context on the stage's canvas (`options`: profile,
 * version, antialias ...; throwOnError by default), runs `setup`, and ends each frame with gl.swapBuffers(), awaiting
 * it (so the CPU stays at most one frame ahead).
 */
export function glStage(options: Omit<GLOptions, 'canvas'>, setup: (ctx: GLSceneContext) => GLScene | Promise<GLScene>): (ctx: StageContext) => Promise<Stage> {
  return async (ctx) => {
    const gl = createGLSync({ throwOnError: true, ...options, canvas: ctx.canvas }, ctx.loaded);
    let scene: GLScene;
    try {
      scene = await setup({ ...ctx, gl });
    } catch (e) {
      gl.destroy();
      throw e;
    }
    return {
      info: () => `${gl.glGetString(GL_VERSION)}`,
      async frame(time, dt) {
        scene.frame(time, dt);
        await gl.swapBuffers();   // shows the frame; waits for the one before it (at most one frame ahead)
      },
      resize(width, height) { scene.resize?.(width, height); },
      async destroy() {
        try { scene.destroy?.(); } finally { gl.destroy(); }
      },
    };
  };
}
