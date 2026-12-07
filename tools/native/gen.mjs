// Generates the native shim's GL entry points from the Khronos gl.xml registry:
//   tools/native/gen/glstubs.inc   C++ stubs for EVERY command in gl.xml (all versions, the
//                                  compatibility profile and all extensions), exported by name
//   tools/native/gen/commands.json the wire description of every command, read by server.mjs
// Usage: node tools/native/gen.mjs path/to/gl.xml
//
// The wire format and the pointer marshalling rules are the ones of tools/glcts (see
// tools/glcts/gen.mjs and tools/glcts/README.md); this generator extends them to the whole
// registry. Commands whose pointer arguments cannot be sized are still exported: they are
// reported to the server as "unmarshalable" (GL_INVALID_OPERATION + accounting) instead of
// being executed.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';

const xmlPath = process.argv[2];
if (!xmlPath) {
  console.error('usage: node tools/native/gen.mjs path/to/gl.xml');
  process.exit(2);
}
const xml = readFileSync(xmlPath, 'utf8');

// ---------------------------------------------------------------------------
// Registry parsing
// ---------------------------------------------------------------------------
const strip = (s) => s.replace(/<[^>]+>/g, '').replace(/\s+/g, ' ').trim();
const all = new Map();
for (const m of xml.matchAll(/<command(?:\s[^>]*)?>([\s\S]*?)<\/command>/g)) {
  const body = m[1];
  const proto = body.match(/<proto[^>]*>([\s\S]*?)<\/proto>/)[1];
  const name = proto.match(/<name>(\w+)<\/name>/)[1];
  const retText = strip(proto.replace(/<name>\w+<\/name>/, ''));
  const params = [];
  for (const p of body.matchAll(/<param([^>]*)>([\s\S]*?)<\/param>/g)) {
    const pname = p[2].match(/<name>(\w+)<\/name>/)[1];
    const decl = strip(p[2]);
    const type = strip(p[2].replace(/<name>\w+<\/name>/, ''));
    let ptype = (p[2].match(/<ptype>(\w+)<\/ptype>/) || [])[1] ?? 'void';
    if (/struct\s+\w+/.test(type)) ptype = 'struct';
    const len = (p[1].match(/len="([^"]*)"/) || [])[1];
    const ptr = (type.match(/\*/g) || []).length;
    params.push({ name: pname, decl, type, base: ptype, ptr, isConst: /\bconst\b/.test(type), len });
  }
  const alias = (body.match(/<alias name="(\w+)"\/>/) || [])[1];
  all.set(name, { name, ret: retText, params, alias });
}

// Which commands belong to which desktop GL version / profile (for reports only).
const coreSet = new Set();
const compatOnly = new Set();
for (const f of xml.matchAll(/<feature api="gl" name="[^"]*" number="([\d.]+)">([\s\S]*?)<\/feature>/g)) {
  for (const block of f[2].matchAll(/<(require|remove)([^>]*)>([\s\S]*?)<\/\1>/g)) {
    const [, kind, attrs, body] = block;
    const compat = /profile="compatibility"/.test(attrs);
    for (const c of body.matchAll(/<command name="(\w+)"\/>/g)) {
      if (kind === 'require') (compat ? compatOnly : coreSet).add(c[1]);
      else if (!compat) { coreSet.delete(c[1]); compatOnly.add(c[1]); }
    }
  }
}

// ---------------------------------------------------------------------------
// Classification of parameters into wire kinds (tools/glcts/gen.mjs rules, extended)
// ---------------------------------------------------------------------------
const SIGNED = new Set(['GLint', 'GLsizei', 'GLint64', 'GLintptr', 'GLsizeiptr', 'GLbyte', 'GLshort', 'GLfixed', 'GLclampx', 'GLint64EXT',
  'GLintptrARB', 'GLsizeiptrARB', 'GLvdpauSurfaceNV']);
const UNSIGNED = new Set(['GLenum', 'GLuint', 'GLbitfield', 'GLuint64', 'GLubyte', 'GLushort', 'GLhalf', 'GLchar', 'GLuint64EXT', 'GLhandleARB',
  'GLcharARB', 'GLhalfNV']);
const FLOAT = new Set(['GLfloat', 'GLdouble', 'GLclampf', 'GLclampd']);
const HANDLE = new Set(['GLsync', 'GLeglImageOES', 'GLeglClientBufferEXT', 'struct']);
const CALLBACK = new Set(['GLDEBUGPROC', 'GLDEBUGPROCARB', 'GLDEBUGPROCKHR', 'GLDEBUGPROCAMD', 'GLVULKANPROCNV']);
const ELEM_SIZE = { GLchar: 1, GLcharARB: 1, GLbyte: 1, GLubyte: 1, GLboolean: 1, void: 1, GLshort: 2, GLushort: 2, GLhalf: 2, GLhalfNV: 2,
  GLint: 4, GLuint: 4, GLenum: 4, GLfloat: 4, GLclampf: 4, GLsizei: 4, GLbitfield: 4, GLfixed: 4, GLclampx: 4, GLhandleARB: 4,
  GLdouble: 8, GLclampd: 8, GLint64: 8, GLuint64: 8, GLint64EXT: 8, GLuint64EXT: 8, GLintptr: 8, GLsizeiptr: 8, GLintptrARB: 8,
  GLsizeiptrARB: 8, GLvdpauSurfaceNV: 8, GLsync: 8, GLeglImageOES: 8, GLeglClientBufferEXT: 8, struct: 8, ptr: 8 };

const HANDWRITTEN = new Set(['glGetString', 'glGetStringi', 'glMapBuffer', 'glMapBufferRange', 'glMapNamedBuffer', 'glMapNamedBufferRange',
  'glUnmapBuffer', 'glUnmapNamedBuffer', 'glFlushMappedBufferRange', 'glFlushMappedNamedBufferRange', 'glGetBufferPointerv',
  'glGetNamedBufferPointerv', 'glGetPointerv', 'glDebugMessageCallback',
  // EXT_direct_state_access buffer mapping: the GL 4.5 commands' marshalling, but the EXT commands (an unused name
  // creates the buffer object in the compatibility profile).
  'glMapNamedBufferEXT', 'glMapNamedBufferRangeEXT', 'glUnmapNamedBufferEXT', 'glFlushMappedNamedBufferRangeEXT', 'glGetNamedBufferPointervEXT',
  // Selection / feedback buffers are written when glRenderMode leaves the mode (deferred outputs).
  'glSelectBuffer', 'glFeedbackBuffer', 'glRenderMode',
  // The source strings are read only when Mesa would (valid shader, count > 0): tests pass bad pointers otherwise.
  'glShaderSource',
  // AMD_pinned_memory: buffers backed by application memory (see bridge.cpp).
  'glBufferData', 'glDeleteBuffers']);
// Extension variants that behave exactly like a hand-written core command.
const HANDWRITTEN_ALIAS = { glDebugMessageCallbackARB: 'glDebugMessageCallback', glDebugMessageCallbackKHR: 'glDebugMessageCallback' };
// Registry aliases with different semantics: EXT_direct_state_access extends these EXT_draw_buffers2 /
// ARB_viewport_array style indexed commands with texture unit state (the index selects a texture unit or a texture
// coordinate set), and its named buffer commands create buffer objects for unused names: never forwarded.
const NO_FORWARD = new Set(['glEnableIndexedEXT', 'glDisableIndexedEXT', 'glIsEnabledIndexedEXT', 'glGetBooleanIndexedvEXT',
  'glGetIntegerIndexedvEXT', 'glGetFloatIndexedvEXT', 'glGetDoubleIndexedvEXT', 'glGetFloati_vEXT', 'glGetDoublei_vEXT',
  'glNamedBufferSubDataEXT', 'glNamedBufferStorageEXT']);
const FORCE_SYNC = new Set(['glFinish']);

const PIX_DIMS = { glTexImage1D: 1, glTexImage2D: 2, glTexImage3D: 3, glTexSubImage1D: 1, glTexSubImage2D: 2, glTexSubImage3D: 3,
  glTextureSubImage1D: 1, glTextureSubImage2D: 2, glTextureSubImage3D: 3, glDrawPixels: 2,
  // EXT_direct_state_access
  glTextureImage1DEXT: 1, glTextureImage2DEXT: 2, glTextureImage3DEXT: 3, glTextureSubImage1DEXT: 1, glTextureSubImage2DEXT: 2, glTextureSubImage3DEXT: 3,
  glMultiTexImage1DEXT: 1, glMultiTexImage2DEXT: 2, glMultiTexImage3DEXT: 3, glMultiTexSubImage1DEXT: 1, glMultiTexSubImage2DEXT: 2, glMultiTexSubImage3DEXT: 3 };
// GL_BITMAP images (color index data unpacked with the pixel store state): [width, height] expressions.
const BITMAP_PIX = { glBitmap: ['width', 'height'], glPolygonStipple: ['32', '32'] };
// Imaging subset (ARB_imaging) images: parameter -> [width, height] expressions of a 2D (single row) image.
const IMAGING_PIX = {
  glColorTable: { table: ['width', '1'] }, glColorSubTable: { data: ['count', '1'] }, glConvolutionFilter1D: { image: ['width', '1'] },
  glConvolutionFilter2D: { image: ['width', 'height'] }, glSeparableFilter2D: { row: ['width', '1'], column: ['height', '1'] },
};
const POUT = new Set(['glReadPixels', 'glReadnPixels', 'glGetTexImage', 'glGetnTexImage', 'glGetTextureImage', 'glGetTextureSubImage',
  'glGetCompressedTexImage', 'glGetnCompressedTexImage', 'glGetCompressedTextureImage', 'glGetCompressedTextureSubImage',
  'glGetTextureImageEXT', 'glGetMultiTexImageEXT', 'glGetCompressedTextureImageEXT', 'glGetCompressedMultiTexImageEXT',
  // Imaging subset images (client memory or a pixel pack buffer offset; handled by the server).
  'glGetColorTable', 'glGetnColorTable', 'glGetConvolutionFilter', 'glGetnConvolutionFilter', 'glGetSeparableFilter', 'glGetnSeparableFilter',
  'glGetHistogram', 'glGetnHistogram', 'glGetMinmax', 'glGetnMinmax']);
const TEXEL = new Set(['glClearBufferData', 'glClearBufferSubData', 'glClearNamedBufferData', 'glClearNamedBufferSubData', 'glClearTexImage', 'glClearTexSubImage',
  'glClearNamedBufferDataEXT', 'glClearNamedBufferSubDataEXT']);
const ARRAY_COUNT = {
  glTexParameterfv: 'wb_pname_count(pname)', glTexParameteriv: 'wb_pname_count(pname)', glTexParameterIiv: 'wb_pname_count(pname)', glTexParameterIuiv: 'wb_pname_count(pname)',
  glTextureParameterfv: 'wb_pname_count(pname)', glTextureParameteriv: 'wb_pname_count(pname)', glTextureParameterIiv: 'wb_pname_count(pname)', glTextureParameterIuiv: 'wb_pname_count(pname)',
  glSamplerParameterfv: 'wb_pname_count(pname)', glSamplerParameteriv: 'wb_pname_count(pname)', glSamplerParameterIiv: 'wb_pname_count(pname)', glSamplerParameterIuiv: 'wb_pname_count(pname)',
  glPatchParameterfv: 'wb_patch_count(pname)', glPointParameterfv: 'wb_pointparam_count(pname)', glPointParameteriv: 'wb_pointparam_count(pname)',
  glClearBufferfv: 'wb_clearbuf_count(buffer)', glClearBufferiv: 'wb_clearbuf_count(buffer)', glClearBufferuiv: 'wb_clearbuf_count(buffer)',
  glClearNamedFramebufferfv: 'wb_clearbuf_count(buffer)', glClearNamedFramebufferiv: 'wb_clearbuf_count(buffer)', glClearNamedFramebufferuiv: 'wb_clearbuf_count(buffer)',
  glDepthRangeArrayv: 'count*2', glScissorArrayv: 'count*4', glViewportArrayv: 'count*4', glWindowRectanglesEXT: 'count*4',
  // Compatibility profile (fixed function) state arrays.
  glLightfv: 'wb_light_count(pname)', glLightiv: 'wb_light_count(pname)', glMaterialfv: 'wb_material_count(pname)', glMaterialiv: 'wb_material_count(pname)',
  glLightModelfv: 'wb_lightmodel_count(pname)', glLightModeliv: 'wb_lightmodel_count(pname)', glFogfv: 'wb_fog_count(pname)', glFogiv: 'wb_fog_count(pname)',
  glTexEnvfv: 'wb_texenv_count(pname)', glTexEnviv: 'wb_texenv_count(pname)', glTexGenfv: 'wb_texgen_count(pname)', glTexGeniv: 'wb_texgen_count(pname)',
  glTexGendv: 'wb_texgen_count(pname)',
  // EXT_direct_state_access
  glNamedBufferDataEXT: 'size', glNamedBufferSubDataEXT: 'size',
  glTextureParameterfvEXT: 'wb_pname_count(pname)', glTextureParameterivEXT: 'wb_pname_count(pname)', glTextureParameterIivEXT: 'wb_pname_count(pname)', glTextureParameterIuivEXT: 'wb_pname_count(pname)',
  glMultiTexParameterfvEXT: 'wb_pname_count(pname)', glMultiTexParameterivEXT: 'wb_pname_count(pname)', glMultiTexParameterIivEXT: 'wb_pname_count(pname)', glMultiTexParameterIuivEXT: 'wb_pname_count(pname)',
  glMultiTexEnvfvEXT: 'wb_texenv_count(pname)', glMultiTexEnvivEXT: 'wb_texenv_count(pname)',
  glMultiTexGendvEXT: 'wb_texgen_count(pname)', glMultiTexGenfvEXT: 'wb_texgen_count(pname)', glMultiTexGenivEXT: 'wb_texgen_count(pname)', glCallLists: 'wb_calllists_count(n, type)', glPolygonStipple: '128', glPixelMapfv: 'mapsize',
  glPixelMapuiv: 'mapsize', glPixelMapusv: 'mapsize',
  glMap1f: 'wb_map1_count(target, stride, order)', glMap1d: 'wb_map1_count(target, stride, order)',
  glMap2f: 'wb_map2_count(target, ustride, uorder, vstride, vorder)', glMap2d: 'wb_map2_count(target, ustride, uorder, vstride, vorder)',
  // Imaging subset parameters: 4 values (GL_CONVOLUTION_BORDER_MODE: 1).
  glColorTableParameterfv: '4', glColorTableParameteriv: '4',
  // ATI_envmap_bumpmap
  glTexBumpParameterfvATI: '(pname == 0x8775 ? 4 : 1)', glTexBumpParameterivATI: '(pname == 0x8775 ? 4 : 1)',
  // EXT_memory_object
  glMemoryObjectParameterivEXT: '1', glSemaphoreParameterui64vEXT: '1',
  glConvolutionParameterfv: '(pname == 0x8013 ? 1 : 4)', glConvolutionParameteriv: '(pname == 0x8013 ? 1 : 4)',
};
// Draws that may read client-side vertex / index arrays (compatibility profile): probed first.
const CLIENT_DRAWS = new Set(['glDrawArrays', 'glDrawArraysInstanced', 'glDrawArraysInstancedBaseInstance', 'glDrawElements',
  'glDrawElementsBaseVertex', 'glDrawElementsInstanced', 'glDrawElementsInstancedBaseVertex', 'glDrawElementsInstancedBaseInstance',
  'glDrawElementsInstancedBaseVertexBaseInstance', 'glDrawRangeElements', 'glDrawRangeElementsBaseVertex', 'glMultiDrawArrays',
  'glMultiDrawElements', 'glMultiDrawElementsBaseVertex', 'glArrayElement',
  // Compatibility profile: commands in client memory without a GL_DRAW_INDIRECT_BUFFER.
  'glDrawArraysIndirect', 'glDrawElementsIndirect', 'glMultiDrawArraysIndirect', 'glMultiDrawElementsIndirect']);
const STR_LEN = { glDebugMessageInsert: 'length', glObjectLabel: 'length', glObjectPtrLabel: 'length', glPushDebugGroup: 'length' };

class Unmarshalable extends Error {}

function scalarKind(base) {
  if (base === 'GLboolean') return 'b';
  if (FLOAT.has(base)) return 'f';
  if (SIGNED.has(base)) return 'i';
  if (UNSIGNED.has(base)) return 'u';
  if (HANDLE.has(base)) return 'h';
  throw new Unmarshalable(`scalar type ${base}`);
}

function lenExpr(len, params) {
  if (!len || /COMPSIZE/.test(len)) return null;
  if (!/^[\w\s*/+()-]+$/.test(len)) return null;
  let ok = true;
  const e = len.replace(/\b[a-zA-Z_]\w*\b/g, (id) => {
    if (!params.some((p) => p.name === id)) ok = false;
    return `(int64_t)(${id})`;
  });
  return ok ? e : null;
}

function classify(cmd, p) {
  const n = cmd.name;
  if (n === 'glDebugMessageCallback') return { kind: 'x' };
  if (p.ptr === 0) {
    if (CALLBACK.has(p.base)) return { kind: 'x' };
    return { kind: scalarKind(p.base) };
  }
  if (p.base === 'struct') return { kind: 'h' };
  const elem = p.ptr === 2 ? 'ptr' : p.base;
  if (n === 'glShaderSource' && p.name === 'length') return { kind: 'x' };
  if ((n === 'glObjectPtrLabel' || n === 'glGetObjectPtrLabel') && p.name === 'ptr') return { kind: 'h' };
  // INTEL_performance_query: the query name is an input (gl.xml declares it non-const).
  if (n === 'glGetPerfQueryIdByNameINTEL' && p.name === 'queryName') return { kind: 's', lenParam: null };
  if (PIX_DIMS[n] && p.name === 'pixels') return { kind: 'pix', dims: PIX_DIMS[n] };
  if (BITMAP_PIX[n] && p.isConst && p.ptr === 1) return { kind: 'pix', dims: 2, bitmap: BITMAP_PIX[n] };
  if (IMAGING_PIX[n]?.[p.name]) return { kind: 'pix', dims: 2, size: IMAGING_PIX[n][p.name] };
  if (/^glCompressedTex/.test(n) && p.name === 'data') return { kind: 'cpix', size: 'imageSize' };
  if (/^glCompressed(Texture|MultiTex)\w*EXT$/.test(n) && p.name === 'bits') return { kind: 'cpix', size: 'imageSize' };
  if (TEXEL.has(n) && p.name === 'data') return { kind: 'texel' };
  if (POUT.has(n) && !p.isConst) {
    const cap = cmd.params.some((q) => q.name === 'bufSize') ? '(int64_t)(bufSize)' : null;
    return { kind: 'pout', cap };
  }
  if (p.base === 'void' && p.ptr === 1 && p.isConst && ['indices', 'indirect', 'pointer'].includes(p.name)) return { kind: 'o' };
  // EXT_vertex_array glEdgeFlagPointerEXT (const GLboolean *pointer): a client array address like glEdgeFlagPointer's.
  if (n === 'glEdgeFlagPointerEXT' && p.name === 'pointer') return { kind: 'o' };
  if ((p.base === 'GLchar' || p.base === 'GLcharARB') && p.isConst && p.ptr === 1) return { kind: 's', lenParam: STR_LEN[n] ?? null };
  if ((p.base === 'GLchar' || p.base === 'GLcharARB') && p.isConst && p.ptr === 2) {
    const count = n === 'glGetUniformIndices' ? 'uniformCount' : 'count';
    if (!cmd.params.some((q) => q.name === count)) throw new Unmarshalable(`string array ${p.name} without count`);
    return { kind: 'sv', count, lengths: n === 'glShaderSource' || n === 'glShaderSourceARB' ? 'length' : null };
  }
  // Inputs gl.xml declares non-const: AMD_performance_monitor counter lists / monitors to delete.
  const nonConstInput = (n === 'glSelectPerfMonitorCountersAMD' && p.name === 'counterList') || (n === 'glDeletePerfMonitorsAMD' && p.name === 'monitors');
  if (!p.isConst && !nonConstInput) {
    if (ELEM_SIZE[elem] === undefined) throw new Unmarshalable(`output element ${elem}`);
    const e = lenExpr(p.len, cmd.params);
    // Only caps that depend on a caller-provided size are trusted (gl.xml's literal lens are often too small).
    const cap = e && /\(/.test(e) ? `(${e})*${ELEM_SIZE[elem]}` : null;
    return { kind: 'out', elem, cap };
  }
  let count = ARRAY_COUNT[n] ?? lenExpr(p.len, cmd.params);
  if (count == null) throw new Unmarshalable(`cannot size input ${p.name} (len=${p.len})`);
  // Uniform value arrays: an absurd count (larger than any uniform array) is an error the GL raises without reading
  // the values, which a client array of that size would not hold (piglit glsl-uniform-out-of-bounds, INT_MAX).
  if (/^gl(Program)?Uniform(Matrix)?\w*v(ARB|EXT)?$/.test(n) && /\(int64_t\)\(count\)/.test(count)) count = count.replace('(int64_t)(count)', 'wb_ucount(count)');
  if (ELEM_SIZE[elem] === undefined) throw new Unmarshalable(`input element ${elem}`);
  return { kind: 'a', elem, count };
}

// ---------------------------------------------------------------------------
// Command list
// ---------------------------------------------------------------------------
const INTERNAL = [
  // ret > 0: ok. outs: [implemented-command bitmap]
  // ret > 0: the context's id on the server (share: the id of the context whose objects it shares, 0: none).
  { name: '__create', ret: 'GLint', params: ['width:i', 'height:i', 'red:i', 'green:i', 'blue:i', 'alpha:i', 'depth:i', 'stencil:i', 'samples:i',
    'major:i', 'minor:i', 'profile:i', 'flags:i', 'api:i', 'info:s', 'share:i', 'doubleBuffered:i', 'accum:i'], outs: 1 },
  { name: '__pixelSize', ret: 'GLint64', params: ['dims:i', 'width:i', 'height:i', 'depth:i', 'format:u', 'type:u'] },
  { name: '__unpackBound', ret: 'GLint', params: [] },
  { name: '__bufName', ret: 'GLuint', params: ['target:u'] },
  { name: '__map', ret: 'GLint64', params: ['named:i', 'object:u', 'offset:i', 'length:i', 'access:u', 'whole:i'], outs: 2 },
  { name: '__writeMapped', ret: 'void', params: ['name:u', 'offset:i', 'data:a', 'persistent:i'] },
  { name: '__readMapped', ret: 'GLint', params: ['name:u'], outs: 1 },
  { name: '__stats', ret: 'GLint', params: [] },
  // A command the server does not implement (why 1) or the shim cannot marshal (why 2).
  { name: '__unimpl', ret: 'void', params: ['id:u', 'why:u'] },
  // The EGL surface bound to the context changed size (0x0: surfaceless).
  { name: '__surface', ret: 'void', params: ['width:i', 'height:i'] },
  // exchange 1: the front and back buffers trade places (GLX_SWAP_EXCHANGE_OML) instead of a copy.
  { name: '__swap', ret: 'void', params: ['exchange:i'] },
  { name: '__note', ret: 'void', params: ['text:s'] },
  // Client memory read by the next command (compatibility profile client arrays).
  { name: '__clientData', ret: 'void', params: ['address:u', 'data:a'] },
  // A persistent coherent read mapping lives in the client's memfd (/proc/<pid>/fd/<fd>, mapping at byte `pos`):
  // the server writes GPU results into it when the work completes. ret 1: shared.
  { name: '__shareMapped', ret: 'GLint', params: ['name:u', 'pid:i', 'fd:i', 'pos:i'] },
  // A GL error detected by the shim (e.g. NULL strings of glShaderSource).
  { name: '__raise', ret: 'void', params: ['code:u', 'what:s'] },
  // Window system drawables (GLX / EGL windows, pixmaps, pbuffers), shared by the contexts of a client process: the
  // default framebuffer becomes drawable `draw` (`read` for reads; id 0: the context's own buffers), created or
  // resized to the given size. init bit 0: the context's first binding (viewport and scissor = the drawable size); bits
  // 1-12 / 13-24: configuration of the draw / read drawable when this binding creates it (bridge.h SurfaceCfg).
  { name: '__bindSurface', ret: 'void', params: ['draw:i', 'drawWidth:i', 'drawHeight:i', 'read:i', 'readWidth:i', 'readHeight:i', 'init:i'] },
  { name: '__destroySurface', ret: 'void', params: ['id:i'] },
  // The color buffer of drawable `id` (front: the front buffer of a double-buffered one) as BGRA rows from the top.
  // ret: width * 65536 + height (0: no such drawable).
  { name: '__readSurface', ret: 'GLint64', params: ['id:i', 'front:i'], outs: 1 },
  // BGRA rows from the top into a color buffer of drawable `id` (X pixmap contents).
  { name: '__writeSurface', ret: 'void', params: ['id:i', 'front:i', 'width:i', 'height:i', 'data:a'] },
  // Waits until the commands sent before are executed (cross-context ordering).
  { name: '__sync', ret: 'GLint', params: [] },
  // EGL images: op 1 create from object `name` (EGL target, level) of context `ctx` (ret handle or -EGL error), op 2
  // destroy image `name`.
  { name: '__eglImage', ret: 'GLint64', params: ['op:i', 'ctx:i', 'target:u', 'name:u', 'level:i'] },
];

const commands = [];
for (const ic of INTERNAL) {
  commands.push({ name: ic.name, ret: ic.ret, internal: true, sync: ic.ret !== 'void',
    params: ic.params.map((s) => { const [name, kind] = s.split(':'); return { name, kind, elem: kind === 'a' ? 'void' : undefined }; }),
    nOuts: ic.outs ?? 0 });
}
const unmarshalable = [];
for (const n of [...all.keys()].sort()) {
  const c = all.get(n);
  if (HANDWRITTEN_ALIAS[n]) continue;
  let params;
  let why = null;
  try {
    if (c.ret !== 'void' && !/\*/.test(c.ret)) scalarKind(c.ret);
    params = c.params.map((p) => ({ name: p.name, base: p.base, ptr: p.ptr, decl: p.decl, ...classify(c, p) }));
  } catch (e) {
    if (!(e instanceof Unmarshalable)) throw e;
    why = e.message;
    params = c.params.map((p) => ({ name: p.name, base: p.base, ptr: p.ptr, decl: p.decl, kind: 'x' }));
    unmarshalable.push(`${n}: ${why}`);
  }
  if (n === 'glDebugMessageCallback') params[0].kind = 'u';
  const ptrQuery = n === 'glGetBufferPointerv' || n === 'glGetNamedBufferPointerv' || n === 'glGetNamedBufferPointervEXT' || n === 'glGetPointerv';
  if (ptrQuery) params[params.length - 1].kind = 'x';
  const hasOut = params.some((p) => p.kind === 'out' || p.kind === 'pout');
  const sync = c.ret !== 'void' || hasOut || FORCE_SYNC.has(n) || ptrQuery;
  commands.push({ name: n, ret: c.ret, sync, params, handwritten: HANDWRITTEN.has(n), unmarshalable: why,
    nOuts: n === 'glGetString' || n === 'glGetStringi' || n === 'glRenderMode' ? 1 : 0,
    profile: coreSet.has(n) ? 'core' : compatOnly.has(n) ? 'compat' : 'ext' });
}
commands.forEach((c, i) => (c.id = i));
const byName = new Map(commands.map((c) => [c.name, c]));

// Alias resolution: an extension command whose alias chain reaches a command with a compatible
// signature is forwarded to that command (so twilight only needs the core name).
const sameShape = (a, b) => a.params.length === b.params.length && a.ret.replace(/ARB|EXT/g, '') === b.ret.replace(/ARB|EXT/g, '') &&
  a.params.every((p, i) => {
    const q = b.params[i];
    return p.ptr === q.ptr && (ELEM_SIZE[p.base] ?? -1) === (ELEM_SIZE[q.base] ?? -1) &&
      FLOAT.has(p.base) === FLOAT.has(q.base) && (p.base === 'GLboolean') === (q.base === 'GLboolean') && CALLBACK.has(p.base) === CALLBACK.has(q.base);
  });
const forward = new Map();
for (const [n, c] of all) {
  if (HANDWRITTEN_ALIAS[n]) { forward.set(n, HANDWRITTEN_ALIAS[n]); continue; }
  if (NO_FORWARD.has(n) || HANDWRITTEN.has(n)) continue;
  let a = c.alias;
  const seen = new Set([n]);
  let target = null;
  while (a && !seen.has(a) && all.has(a)) {
    seen.add(a);
    if (sameShape(c, all.get(a))) target = a; // the last compatible link of the chain
    a = all.get(a).alias;
  }
  if (target) forward.set(n, target);
}

// ---------------------------------------------------------------------------
// C++ stubs
// ---------------------------------------------------------------------------
const retKind = (t) => {
  if (t === 'void') return null;
  if (t === 'GLsync') return 'h';
  if (/\*/.test(t)) return 'p';
  return scalarKind(t);
};
const zeroRet = (t) => (t === 'void' ? 'return;' : `return (${t})0;`);

let cpp = `// Generated by tools/native/gen.mjs from gl.xml. Do not edit.
// Included by bridge.cpp inside namespace wgpunative.

enum CommandId
{
${commands.map((c) => `    WB_ID_${c.name} = ${c.id},`).join('\n')}
    WB_ID_COUNT = ${commands.length}
};

`;
for (const c of commands) {
  if (!c.handwritten) continue;
  cpp += `static ${c.ret} s_${c.name}(${all.get(c.name).params.map((p) => p.decl).join(', ') || 'void'});\n`;
}
cpp += '\n';

function emitParam(c, p) {
  const v = p.name;
  switch (p.kind) {
  case 'i': return `    wb_i((int64_t)${v});`;
  case 'u': return `    wb_u((uint64_t)${v});`;
  case 'b': return `    wb_u((uint64_t)${v});`;
  case 'f': return `    wb_f((double)${v});`;
  case 'h': case 'o': case 'out': case 'pout': return `    wb_u((uint64_t)(uintptr_t)${v});`;
  case 's': return `    wb_str((const char *)${v}, ${p.lenParam ? `(int64_t)${p.lenParam}` : '-1'});`;
  case 'sv': return `    wb_strv((int64_t)${p.count}, (const char *const *)${v}, ${p.lengths ?? 'nullptr'});`;
  case 'a': return `    wb_data(${v}, ${v} ? (size_t)wb_nonneg((int64_t)(${p.count})) * ${ELEM_SIZE[p.elem]} : 0);`;
  case 'pix': {
    if (p.bitmap) {
      return [`    const int64_t sz_${v} = wb_pixel_size(2, ${p.bitmap[0]}, ${p.bitmap[1]}, 1, 0x1900 /* GL_COLOR_INDEX */, 0x1A00 /* GL_BITMAP */);`, `    wb_pixels(${v}, sz_${v});`];
    }
    if (p.size) return [`    const int64_t sz_${v} = wb_pixel_size(2, ${p.size[0]}, ${p.size[1]}, 1, format, type);`, `    wb_pixels(${v}, sz_${v});`];
    const w = 'width', h = p.dims >= 2 ? 'height' : '1', d = p.dims === 3 ? 'depth' : '1';
    return [`    const int64_t sz_${v} = wb_pixel_size(${p.dims}, ${w}, ${h}, ${d}, format, type);`, `    wb_pixels(${v}, sz_${v});`];
  }
  case 'cpix': return [`    const int64_t sz_${v} = wb_unpack_bound() ? -1 : wb_nonneg(${p.size});`, `    wb_pixels(${v}, sz_${v});`];
  case 'texel': return [`    const int64_t sz_${v} = ${v} ? wb_nonneg(wb_pixel_size(0, 1, 1, 1, format, type)) : 0;`, `    wb_data(${v}, (size_t)sz_${v});`];
  case 'x': return null;
  }
  throw new Error(`kind ${p.kind}`);
}

const sigOf = (c, name) => `${c.ret} ${name}(${all.get(c.name).params.map((p) => p.decl).join(', ') || 'void'})`;

for (const c of commands) {
  if (c.internal || c.handwritten || forward.has(c.name)) continue;
  const rk = c.unmarshalable ? null : retKind(c.ret);
  const body = [`    if (!wb_ready()) ${zeroRet(c.ret)}`];
  if (c.unmarshalable) {
    for (const p of c.params) body.push(`    (void)${p.name};`);
    body.push(`    wb_unimpl(WB_ID_${c.name}, 2);`, `    ${zeroRet(c.ret)}`);
  } else {
    body.push(`    if (!wb_impl(WB_ID_${c.name})) { wb_unimpl(WB_ID_${c.name}, 1); ${zeroRet(c.ret)} }`);
    const pre = [];
    const main = [`    wb_begin(WB_ID_${c.name});`];
    for (const p of c.params) {
      const l = emitParam(c, p);
      if (Array.isArray(l)) { pre.push(l[0]); main.push(l[1]); } else if (l) main.push(l);
    }
    // Core profile: client-side index arrays go through a temporary element buffer (wb_client_indices).
    const clientIndices = CLIENT_DRAWS.has(c.name) && ['indices', 'count', 'type'].every((n) => c.params.some((p) => p.name === n))
      && c.params.find((p) => p.name === 'indices').kind === 'o';
    if (clientIndices) body.push('    GLuint tmp_indices = 0;', '    if (!wb_compat()) indices = wb_client_indices(count, type, indices, &tmp_indices);');
    const clientMulti = c.name === 'glMultiDrawElements' || c.name === 'glMultiDrawElementsBaseVertex';
    if (clientMulti) {
      body.push('    GLuint tmp_indices = 0;', '    std::vector<const void *> tmp_offsets;',
        '    if (!wb_compat()) indices = wb_client_multi_indices(count, type, indices, drawcount, &tmp_indices, tmp_offsets);');
    }
    if (CLIENT_DRAWS.has(c.name)) {
      const probe = main.slice(1);
      body.push('    if (wb_compat())', '    {', '        for (int it = 0; it < 4; it++)', '        {',
        `            wb_begin(WB_ID_${c.name} | WB_PROBE);`, ...probe.map((l) => `        ${l}`),
        '            if (!wb_client_probe())', '                break;', '        }', '    }');
    }
    body.push(...pre, ...main);
    if (c.sync) {
      body.push('    const uint64_t r = wb_call();');
      for (const p of c.params) {
        if (p.kind === 'out' || p.kind === 'pout') body.push(`    wb_out(${p.name}, ${p.cap ?? 'INT64_MAX'});`);
      }
      body.push('    wb_done();');
      if (rk === 'f') body.push(`    double d; memcpy(&d, &r, 8); return (${c.ret})d;`);
      else if (rk === 'h' || rk === 'p') body.push(`    return (${c.ret})(uintptr_t)r;`);
      else if (rk) body.push(`    return (${c.ret})r;`);
      else body.push('    (void)r;');
    } else {
      body.push('    wb_end();');
      if (clientIndices || clientMulti) body.push('    if (tmp_indices) wb_client_indices_done(tmp_indices);');
    }
    // Window systems present front buffer rendering (single-buffered windows, pixmaps) when it is flushed.
    if (c.name === 'glFlush' || c.name === 'glFinish') body.push(`    wb_flush_hook(${c.name === 'glFinish' ? 1 : 0});`);
  }
  cpp += `static ${sigOf(c, `s_${c.name}`)}\n{\n${body.join('\n')}\n}\n\n`;
}

// Exported entry points: every gl.xml command.
cpp += '} // namespace wgpunative\n\nextern "C" {\n';
const exported = [];
for (const [n, c] of [...all].sort((a, b) => a[0].localeCompare(b[0]))) {
  const params = c.params;
  const args = params.map((p) => p.name).join(', ');
  const target = forward.get(n);
  let call;
  if (target) {
    const t = all.get(target);
    const casted = params.map((p, i) => `(${t.params[i].type})${p.name}`).join(', ');
    call = `wgpunative::s_${target}(${casted})`;
  } else {
    call = `wgpunative::s_${n}(${args})`;
  }
  const ret = c.ret === 'void' ? `${call};` : `return (${c.ret})${call};`;
  cpp += `WB_EXPORT ${sigOf({ ret: c.ret, name: n }, n)} { ${ret} }\n`;
  exported.push(n);
}
cpp += '}\n\nnamespace wgpunative\n{\n';
cpp += `struct StubEntry\n{\n    const char *name;\n    void (*func)(void);\n};\n\nstatic const StubEntry s_stubs[] = {\n`;
for (const n of exported) cpp += `    {"${n}", (void (*)(void))::${n}},\n`;
cpp += '};\n';

const outDir = new URL('./gen/', import.meta.url);
mkdirSync(outDir, { recursive: true });
writeFileSync(new URL('./glstubs.inc', outDir), cpp);
const json = commands.map((c) => ({ id: c.id, name: c.name, ret: c.ret, sync: c.sync, nOuts: c.nOuts,
  ...(c.internal ? { internal: true } : { profile: c.profile }), ...(c.unmarshalable ? { unmarshalable: c.unmarshalable } : {}),
  params: c.params.map((p) => ({ name: p.name, kind: p.kind, ...(p.elem ? { elem: p.elem } : {}), ...(p.dims ? { dims: p.dims } : {}),
    // 64-bit integer uniform values (ARB_gpu_shader_int64 / NV_gpu_shader5): passed to the server as exact bigints.
    ...((p.kind === 'i' || p.kind === 'u') && /^GL(u?int64(EXT)?)$/i.test(p.base ?? '') && /[iu]64/.test(c.name) ? { w64: true } : {}) })) }));
writeFileSync(new URL('./commands.json', outDir), JSON.stringify(json) + '\n');
writeFileSync(new URL('./forwarded.json', outDir), JSON.stringify(Object.fromEntries([...forward].sort())) + '\n');
console.log(`${commands.length} commands (${commands.filter((c) => c.sync).length} synchronous), ${forward.size} forwarded aliases, ` +
  `${unmarshalable.length} unmarshalable, ${exported.length} exported entry points`);
if (process.env.VERBOSE) console.log(unmarshalable.join('\n'));
