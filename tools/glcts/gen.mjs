// Generates the glcts <-> twilight RPC bridge from the Khronos gl.xml registry:
//   tools/glcts/platform/wgpuGLStubs.inl  C++ stubs for every GL 4.6 core command (+ extension aliases)
//   tools/glcts/commands.json             the wire description of every command, read by server.mjs
// Usage: node tools/glcts/gen.mjs path/to/gl.xml
// Use the gl.xml revision VK-GL-CTS was generated from (scripts/opengl/src_util.py, GL_SOURCE).
import { readFileSync, writeFileSync } from 'node:fs';

const xml = readFileSync(process.argv[2] ?? new URL('../../scratch/gl.xml', import.meta.url), 'utf8');

// ---------------------------------------------------------------------------
// Registry parsing
// ---------------------------------------------------------------------------
const core = new Set();
for (const f of xml.matchAll(/<feature api="gl" name="[^"]*" number="([\d.]+)">([\s\S]*?)<\/feature>/g)) {
  if (parseFloat(f[1]) > 4.6) continue;
  for (const block of f[2].matchAll(/<(require|remove)([^>]*)>([\s\S]*?)<\/\1>/g)) {
    const [, kind, attrs, body] = block;
    if (/profile="compatibility"/.test(attrs)) continue;
    for (const c of body.matchAll(/<command name="(\w+)"\/>/g)) kind === 'require' ? core.add(c[1]) : core.delete(c[1]);
  }
}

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
    const ptype = (p[2].match(/<ptype>(\w+)<\/ptype>/) || [])[1] ?? 'void';
    const len = (p[1].match(/len="([^"]*)"/) || [])[1];
    const ptr = (type.match(/\*/g) || []).length;
    params.push({ name: pname, decl, type, base: ptype, ptr, isConst: /\bconst\b/.test(type), len });
  }
  const alias = (body.match(/<alias name="(\w+)"\/>/) || [])[1];
  all.set(name, { name, ret: retText, params, alias });
}

// ---------------------------------------------------------------------------
// Classification of parameters into wire kinds
// ---------------------------------------------------------------------------
const SIGNED = new Set(['GLint', 'GLsizei', 'GLint64', 'GLintptr', 'GLsizeiptr', 'GLbyte', 'GLshort', 'GLfixed', 'GLclampx']);
const UNSIGNED = new Set(['GLenum', 'GLuint', 'GLbitfield', 'GLuint64', 'GLubyte', 'GLushort', 'GLhalf', 'GLchar', 'GLhandleARB']);
const FLOAT = new Set(['GLfloat', 'GLdouble', 'GLclampf', 'GLclampd']);
const ELEM_SIZE = { GLchar: 1, GLbyte: 1, GLubyte: 1, GLboolean: 1, void: 1, GLshort: 2, GLushort: 2, GLhalf: 2,
  GLint: 4, GLuint: 4, GLenum: 4, GLfloat: 4, GLsizei: 4, GLbitfield: 4, GLfixed: 4,
  GLdouble: 8, GLint64: 8, GLuint64: 8, GLintptr: 8, GLsizeiptr: 8, ptr: 8, GLhandleARB: 4, GLcharARB: 1 };

const HANDWRITTEN = new Set(['glGetString', 'glGetStringi', 'glMapBuffer', 'glMapBufferRange', 'glMapNamedBuffer', 'glMapNamedBufferRange',
  'glUnmapBuffer', 'glUnmapNamedBuffer', 'glFlushMappedBufferRange', 'glFlushMappedNamedBufferRange', 'glGetBufferPointerv',
  'glGetNamedBufferPointerv', 'glGetPointerv', 'glDebugMessageCallback']);
// Calls that must complete before the client continues (timing / blocking semantics).
const FORCE_SYNC = new Set(['glFinish']);

const PIX_DIMS = { glTexImage1D: 1, glTexImage2D: 2, glTexImage3D: 3, glTexSubImage1D: 1, glTexSubImage2D: 2, glTexSubImage3D: 3,
  glTextureSubImage1D: 1, glTextureSubImage2D: 2, glTextureSubImage3D: 3,
  // EXT_direct_state_access
  glTextureImage1DEXT: 1, glTextureImage2DEXT: 2, glTextureImage3DEXT: 3, glTextureSubImage1DEXT: 1, glTextureSubImage2DEXT: 2, glTextureSubImage3DEXT: 3,
  glMultiTexImage1DEXT: 1, glMultiTexImage2DEXT: 2, glMultiTexImage3DEXT: 3, glMultiTexSubImage1DEXT: 1, glMultiTexSubImage2DEXT: 2, glMultiTexSubImage3DEXT: 3 };
const POUT = new Set(['glReadPixels', 'glReadnPixels', 'glGetTexImage', 'glGetnTexImage', 'glGetTextureImage', 'glGetTextureSubImage',
  'glGetCompressedTexImage', 'glGetnCompressedTexImage', 'glGetCompressedTextureImage', 'glGetCompressedTextureSubImage']);
const TEXEL = new Set(['glClearBufferData', 'glClearBufferSubData', 'glClearNamedBufferData', 'glClearNamedBufferSubData', 'glClearTexImage', 'glClearTexSubImage',
  'glClearNamedBufferDataEXT', 'glClearNamedBufferSubDataEXT']);
const ARRAY_COUNT = {
  glTexParameterfv: 'wb_pname_count(pname)', glTexParameteriv: 'wb_pname_count(pname)', glTexParameterIiv: 'wb_pname_count(pname)', glTexParameterIuiv: 'wb_pname_count(pname)',
  glTextureParameterfv: 'wb_pname_count(pname)', glTextureParameteriv: 'wb_pname_count(pname)', glTextureParameterIiv: 'wb_pname_count(pname)', glTextureParameterIuiv: 'wb_pname_count(pname)',
  glSamplerParameterfv: 'wb_pname_count(pname)', glSamplerParameteriv: 'wb_pname_count(pname)', glSamplerParameterIiv: 'wb_pname_count(pname)', glSamplerParameterIuiv: 'wb_pname_count(pname)',
  glPatchParameterfv: 'wb_patch_count(pname)', glDepthRangeArrayfvOES: '(int64_t)(count)*2', glPointParameterfv: '1', glPointParameteriv: '1',
  glClearBufferfv: 'wb_clearbuf_count(buffer)', glClearBufferiv: 'wb_clearbuf_count(buffer)', glClearBufferuiv: 'wb_clearbuf_count(buffer)',
  glClearNamedFramebufferfv: 'wb_clearbuf_count(buffer)', glClearNamedFramebufferiv: 'wb_clearbuf_count(buffer)', glClearNamedFramebufferuiv: 'wb_clearbuf_count(buffer)',
  glDepthRangeArrayv: 'count*2', glScissorArrayv: 'count*4', glViewportArrayv: 'count*4',
  // EXT_direct_state_access
  glNamedBufferDataEXT: 'size', glNamedBufferSubDataEXT: 'size',
  glTextureParameterfvEXT: 'wb_pname_count(pname)', glTextureParameterivEXT: 'wb_pname_count(pname)', glTextureParameterIivEXT: 'wb_pname_count(pname)', glTextureParameterIuivEXT: 'wb_pname_count(pname)',
  glMultiTexParameterfvEXT: 'wb_pname_count(pname)', glMultiTexParameterivEXT: 'wb_pname_count(pname)', glMultiTexParameterIivEXT: 'wb_pname_count(pname)', glMultiTexParameterIuivEXT: 'wb_pname_count(pname)',
};
const STR_LEN = { glDebugMessageInsert: 'length', glObjectLabel: 'length', glObjectPtrLabel: 'length', glPushDebugGroup: 'length', glInsertEventMarkerEXT: 'length', glPushGroupMarkerEXT: 'length' };

function scalarKind(base) {
  if (base === 'GLboolean') return 'b';
  if (FLOAT.has(base)) return 'f';
  if (SIGNED.has(base)) return 'i';
  if (UNSIGNED.has(base)) return 'u';
  if (base === 'GLsync') return 'h';
  throw new Error(`unknown scalar type ${base}`);
}

// A gl.xml len expression over parameter names -> C expression (null when not computable).
function lenExpr(len, params) {
  if (!len || /COMPSIZE/.test(len)) return null;
  if (!/^[\w\s*/+()-]+$/.test(len)) return null;
  return len.replace(/\b[a-zA-Z_]\w*\b/g, (id) => {
    if (!params.some((p) => p.name === id)) throw new Error(`len refers to unknown ${id}`);
    return `(int64_t)(${id})`;
  });
}

function classify(cmd, p) {
  const n = cmd.name;
  if (p.ptr === 0) {
    if (p.base === 'GLDEBUGPROC') return { kind: 'x' };
    return { kind: scalarKind(p.base) };
  }
  const elem = p.ptr === 2 ? 'ptr' : p.base;
  if (n === 'glShaderSource' && p.name === 'length') return { kind: 'x' };
  if ((n === 'glObjectPtrLabel' || n === 'glGetObjectPtrLabel') && p.name === 'ptr') return { kind: 'h' };
  if (n === 'glDebugMessageCallback') return { kind: 'x' };
  if (PIX_DIMS[n] && p.name === 'pixels') return { kind: 'pix', dims: PIX_DIMS[n] };
  if (/^glCompressedTex/.test(n) && p.name === 'data') return { kind: 'cpix', size: 'imageSize', dims: Number(/([123])D$/.exec(n)[1]) };
  if (/^glCompressed(Texture|MultiTex)\w*EXT$/.test(n) && p.name === 'bits') return { kind: 'cpix', size: 'imageSize', dims: Number(/([123])DEXT$/.exec(n)[1]) };
  if (TEXEL.has(n) && p.name === 'data') return { kind: 'texel' };
  if (POUT.has(n) && !p.isConst) {
    const cap = cmd.params.some((q) => q.name === 'bufSize') ? '(int64_t)(bufSize)' : null;
    return { kind: 'pout', cap };
  }
  if (p.base === 'void' && p.ptr === 1 && p.isConst && ['indices', 'indirect', 'pointer'].includes(p.name)) return { kind: 'o' };
  if (p.base === 'GLchar' && p.isConst && p.ptr === 1) return { kind: 's', lenParam: STR_LEN[n] ?? null };
  if (p.base === 'GLchar' && p.isConst && p.ptr === 2) {
    const count = n === 'glGetUniformIndices' ? 'uniformCount' : 'count';
    return { kind: 'sv', count, lengths: n === 'glShaderSource' ? 'length' : null };
  }
  if (!p.isConst) {
    const e = lenExpr(p.len, cmd.params);
    // Only caps that depend on a caller-provided size are trusted (gl.xml's literal lens are often too small).
    const cap = e && /\(/.test(e) ? `(${e})*${ELEM_SIZE[elem]}` : null;
    return { kind: 'out', elem, cap };
  }
  const count = ARRAY_COUNT[n] ?? lenExpr(p.len, cmd.params);
  if (count == null) throw new Error(`cannot size input ${n}.${p.name} (len=${p.len})`);
  return { kind: 'a', elem, count };
}

// ---------------------------------------------------------------------------
// Command list
// ---------------------------------------------------------------------------
const INTERNAL = [
  { name: '__create', ret: 'GLint', params: ['width:i', 'height:i', 'red:i', 'alpha:i', 'depth:i', 'stencil:i', 'samples:i', 'flags:i'] },
  { name: '__pixelSize', ret: 'GLint64', params: ['dims:i', 'width:i', 'height:i', 'depth:i', 'format:u', 'type:u'] },
  { name: '__unpackBound', ret: 'GLint', params: [] },
  { name: '__bufName', ret: 'GLuint', params: ['target:u'] },
  { name: '__map', ret: 'GLint64', params: ['named:i', 'object:u', 'offset:i', 'length:i', 'access:u', 'whole:i'], outs: 2 },
  { name: '__writeMapped', ret: 'void', params: ['name:u', 'offset:i', 'data:a', 'persistent:i'] },
  { name: '__readMapped', ret: 'GLint', params: ['name:u'], outs: 1 },
  { name: '__stats', ret: 'GLint', params: [] },
  // OpenGL ES client-side arrays: client memory a probed draw reads (see wb_client_probe).
  { name: '__clientData', ret: 'void', params: ['address:u', 'data:a'] },
];

// Extension commands (not aliases of core commands) that twilight implements.
const EXTENSION_COMMANDS = [
  // ARB_sparse_texture, EXT_direct_state_access (sparse), ARB_sparse_buffer
  'glTexPageCommitmentARB', 'glTexturePageCommitmentEXT', 'glBufferPageCommitmentARB', 'glNamedBufferPageCommitmentARB', 'glNamedBufferPageCommitmentEXT',
  // EXT_fragment_shading_rate
  'glGetFragmentShadingRatesEXT', 'glShadingRateEXT', 'glShadingRateCombinerOpsEXT', 'glFramebufferShadingRateEXT',
  // KHR_blend_equation_advanced
  'glBlendBarrierKHR',
  // OVR_multiview
  'glFramebufferTextureMultiviewOVR',
  // GL 4.5 / KHR_robustness robust queries of compatibility profile state, and the color index state
  // commands (GL_INVALID_OPERATION in the core contexts glcts creates; exported for completeness).
  'glGetnMapdv', 'glGetnMapfv', 'glGetnMapiv', 'glGetnPixelMapfv', 'glGetnPixelMapuiv', 'glGetnPixelMapusv', 'glGetnPolygonStipple',
  'glGetnColorTable', 'glGetnConvolutionFilter', 'glGetnSeparableFilter', 'glGetnHistogram', 'glGetnMinmax', 'glClearIndex', 'glIndexMask',
  // KHR_parallel_shader_compile (ARB_parallel_shader_compile's command is an alias)
  'glMaxShaderCompilerThreadsKHR',
  // EXT_shader_framebuffer_fetch_non_coherent
  'glFramebufferFetchBarrierEXT',
  // ARB_bindless_texture
  'glGetTextureHandleARB', 'glGetTextureSamplerHandleARB', 'glMakeTextureHandleResidentARB', 'glMakeTextureHandleNonResidentARB',
  'glGetImageHandleARB', 'glMakeImageHandleResidentARB', 'glMakeImageHandleNonResidentARB', 'glUniformHandleui64ARB', 'glUniformHandleui64vARB',
  'glProgramUniformHandleui64ARB', 'glProgramUniformHandleui64vARB', 'glIsTextureHandleResidentARB', 'glIsImageHandleResidentARB',
  // EXT_mesh_shader
  'glDrawMeshTasksEXT', 'glDrawMeshTasksIndirectEXT',
];
// GL_EXT_direct_state_access commands (context-ext.ts) that the generic wire rules can marshal: not the
// image readbacks and buffer mappings (they need dedicated handlers), nor the compatibility-only ones the
// bridge cannot size (texture environment / generation vectors).
const EXT_DSA_SKIP = /^gl(GetTextureImage|GetMultiTexImage|GetCompressedTextureImage|GetCompressedMultiTexImage|MapNamedBuffer|MapNamedBufferRange|UnmapNamedBuffer|FlushMappedNamedBufferRange|GetNamedBufferPointerv|GetNamedBufferSubData|GetPointerIndexedv|GetPointeri_v|GetVertexArrayPointerv|GetVertexArrayPointeri_v|NamedProgram\w*|GetNamedProgram\w*|TextureRenderbuffer|MultiTexRenderbuffer|NamedRenderbufferStorageMultisampleCoverage)EXT$/;
const extDsa = xml.match(/<extension name="GL_EXT_direct_state_access"[\s\S]*?<\/extension>/)[0];
for (const m of extDsa.matchAll(/<command name="(\w+)"\/>/g)) {
  const n = m[1];
  if (EXT_DSA_SKIP.test(n) || EXTENSION_COMMANDS.includes(n)) continue;
  const c = all.get(n);
  if (c.alias && (core.has(c.alias) || all.get(c.alias)?.alias)) continue; // already an alias of a core command
  try {
    for (const p of c.params) classify(c, p);
  } catch {
    continue;
  }
  EXTENSION_COMMANDS.push(n);
}
// Appended after the commands above (their wire ids do not change).
EXTENSION_COMMANDS.push(
  // ARB_gpu_shader_int64
  ...['i64', 'ui64'].flatMap((t) => [1, 2, 3, 4].flatMap((n) => [`glUniform${n}${t}ARB`, `glUniform${n}${t}vARB`, `glProgramUniform${n}${t}ARB`, `glProgramUniform${n}${t}vARB`])),
  'glGetUniformi64vARB', 'glGetUniformui64vARB', 'glGetnUniformi64vARB', 'glGetnUniformui64vARB',
  // ARB_shading_language_include
  'glNamedStringARB', 'glDeleteNamedStringARB', 'glCompileShaderIncludeARB', 'glIsNamedStringARB', 'glGetNamedStringARB', 'glGetNamedStringivARB',
  // ARB_compute_variable_group_size
  'glDispatchComputeGroupSizeARB',
  // OpenGL ES 3.2 commands without a GL 4.6 equivalent (also the EXT / OES / ARB aliases).
  'glPrimitiveBoundingBox', 'glBlendBarrier',
);
// ES extension commands that gl.xml does not list as aliases although they behave as the core command.
const MANUAL_ALIASES = [
  // EXT_occlusion_query_boolean / EXT_disjoint_timer_query
  ['glGenQueriesEXT', 'glGenQueries'], ['glDeleteQueriesEXT', 'glDeleteQueries'], ['glIsQueryEXT', 'glIsQuery'], ['glBeginQueryEXT', 'glBeginQuery'],
  ['glEndQueryEXT', 'glEndQuery'], ['glGetQueryivEXT', 'glGetQueryiv'], ['glGetQueryObjectuivEXT', 'glGetQueryObjectuiv'],
  // OES_texture_3D (ES 2.0)
  ['glTexImage3DOES', 'glTexImage3D'], ['glTexSubImage3DOES', 'glTexSubImage3D'], ['glCopyTexSubImage3DOES', 'glCopyTexSubImage3D'],
  ['glCompressedTexImage3DOES', 'glCompressedTexImage3D'], ['glCompressedTexSubImage3DOES', 'glCompressedTexSubImage3D'], ['glFramebufferTexture3DOES', 'glFramebufferTexture3D'],
  // EXT_blend_func_extended
  ['glGetProgramResourceLocationIndexEXT', 'glGetProgramResourceLocationIndex'],
];
// Draws that may read client-side vertex / index arrays (OpenGL ES contexts): probed first.
const CLIENT_DRAWS = new Set(['glDrawArrays', 'glDrawArraysInstanced', 'glDrawArraysInstancedBaseInstance', 'glDrawElements',
  'glDrawElementsBaseVertex', 'glDrawElementsInstanced', 'glDrawElementsInstancedBaseVertex', 'glDrawElementsInstancedBaseInstance',
  'glDrawElementsInstancedBaseVertexBaseInstance', 'glDrawRangeElements', 'glDrawRangeElementsBaseVertex']);
// ARB_vertex_program / ARB_fragment_program / EXT_gpu_program_parameters / ATI_fragment_shader (compatibility profile:
// GL_INVALID_OPERATION in the core contexts glcts creates), appended so that the earlier wire ids do not change.
for (const n of ['glProgramStringARB', 'glBindProgramARB', 'glDeleteProgramsARB', 'glGenProgramsARB', 'glIsProgramARB', 'glProgramEnvParameter4dARB',
  'glProgramEnvParameter4dvARB', 'glProgramEnvParameter4fARB', 'glProgramEnvParameter4fvARB', 'glProgramLocalParameter4dARB', 'glProgramLocalParameter4dvARB',
  'glProgramLocalParameter4fARB', 'glProgramLocalParameter4fvARB', 'glGetProgramEnvParameterdvARB', 'glGetProgramEnvParameterfvARB',
  'glGetProgramLocalParameterdvARB', 'glGetProgramLocalParameterfvARB', 'glGetProgramivARB', 'glGetProgramStringARB', 'glProgramEnvParameters4fvEXT',
  'glProgramLocalParameters4fvEXT', 'glGenFragmentShadersATI', 'glBindFragmentShaderATI', 'glDeleteFragmentShaderATI', 'glBeginFragmentShaderATI',
  'glEndFragmentShaderATI', 'glPassTexCoordATI', 'glSampleMapATI', 'glColorFragmentOp1ATI', 'glColorFragmentOp2ATI', 'glColorFragmentOp3ATI',
  'glAlphaFragmentOp1ATI', 'glAlphaFragmentOp2ATI', 'glAlphaFragmentOp3ATI', 'glSetFragmentShaderConstantATI']) {
  const c = all.get(n);
  if (!c || EXTENSION_COMMANDS.includes(n)) continue;
  try {
    for (const p of c.params) classify(c, p);
  } catch {
    continue;
  }
  EXTENSION_COMMANDS.push(n);
}
// Legacy extension names of core features that are not aliases of core commands (EXT_framebuffer_object binds,
// NV_primitive_restart, EXT_transform_feedback offsets, ARB_geometry_shader4 cube faces, ARB_shader_objects
// handles), appended so that the earlier wire ids do not change. Commands the wire rules cannot marshal are left out.
for (const n of ['glBindFramebufferEXT', 'glBindRenderbufferEXT', 'glPrimitiveRestartNV', 'glPrimitiveRestartIndexNV', 'glBindBufferOffsetEXT',
  'glFramebufferTextureFaceARB', 'glDeleteObjectARB', 'glGetHandleARB', 'glGetObjectParameterivARB', 'glGetObjectParameterfvARB', 'glGetInfoLogARB',
  'glGetAttachedObjectsARB']) {
  const c = all.get(n);
  if (!c || EXTENSION_COMMANDS.includes(n)) continue;
  try {
    for (const p of c.params) classify(c, p);
  } catch {
    continue;
  }
  EXTENSION_COMMANDS.push(n);
}
// EXT_mesh_shader multi-draws, appended so that the earlier wire ids do not change.
EXTENSION_COMMANDS.push('glMultiDrawMeshTasksIndirectEXT', 'glMultiDrawMeshTasksIndirectCountEXT');
// OES_viewport_array's single-precision depth ranges and EXT_debug_marker (OpenGL ES), appended so that the earlier wire ids do not change.
EXTENSION_COMMANDS.push('glDepthRangeArrayfvOES', 'glDepthRangeIndexedfOES', 'glInsertEventMarkerEXT', 'glPushGroupMarkerEXT', 'glPopGroupMarkerEXT');
// (After the core commands: the wire ids of the core commands do not change.)
const names = [...core].sort();
for (const n of EXTENSION_COMMANDS) {
  if (!all.has(n) || core.has(n)) continue;
  core.add(n);
  names.push(n);
}
const commands = [];
for (const ic of INTERNAL) {
  commands.push({ name: ic.name, ret: ic.ret, internal: true, sync: ic.ret !== 'void',
    params: ic.params.map((s) => { const [name, kind] = s.split(':'); return { name, kind, elem: kind === 'a' ? 'void' : undefined }; }),
    nOuts: ic.outs ?? 0 });
}
for (const n of names) {
  const c = all.get(n);
  const params = c.params.map((p) => ({ name: p.name, base: p.base, ptr: p.ptr, decl: p.decl, ...classify(c, p) }));
  if (n === 'glDebugMessageCallback') params[0].kind = 'u'; // the client sends "callback != NULL"
  if (n === 'glGetBufferPointerv' || n === 'glGetNamedBufferPointerv' || n === 'glGetPointerv') params[params.length - 1].kind = 'x';
  const hasOut = params.some((p) => p.kind === 'out' || p.kind === 'pout');
  const sync = c.ret !== 'void' || hasOut || FORCE_SYNC.has(n) || n === 'glGetBufferPointerv' || n === 'glGetNamedBufferPointerv' || n === 'glGetPointerv';
  commands.push({ name: n, ret: c.ret, sync, params, handwritten: HANDWRITTEN.has(n), nOuts: n === 'glGetString' || n === 'glGetStringi' ? 1 : 0 });
}
commands.forEach((c, i) => (c.id = i));
const byName = new Map(commands.map((c) => [c.name, c]));

// Extension commands that are aliases of core commands resolve to the core stub.
const aliases = [];
for (const [n, c] of all) {
  if (core.has(n)) continue;
  let a = c.alias;
  while (a && !core.has(a)) a = all.get(a)?.alias;
  if (a) aliases.push([n, a]);
}
for (const [n, a] of MANUAL_ALIASES) if (all.has(n) && core.has(a) && !aliases.some(([x]) => x === n)) aliases.push([n, a]);

// ---------------------------------------------------------------------------
// C++ stubs
// ---------------------------------------------------------------------------
const retKind = (t) => {
  if (t === 'void') return null;
  if (t === 'GLsync') return 'h';
  if (/\*/.test(t)) return 'p';
  return scalarKind(t);
};

let cpp = `// Generated by tools/glcts/gen.mjs from gl.xml. Do not edit.
// Included by wgpuBridge.cpp inside namespace wgpubridge.

// ARB_shader_objects types (not in glw): GLhandleARB is an unsigned int outside Apple platforms (gl.xml).
typedef unsigned int GLhandleARB;
typedef char GLcharARB;

enum CommandId
{
${commands.map((c) => `    WB_ID_${c.name} = ${c.id},`).join('\n')}
    WB_ID_COUNT = ${commands.length}
};

`;

// Forward declarations of the hand-written entry points (defined in wgpuBridge.cpp).
for (const c of commands) {
  if (!c.handwritten) continue;
  cpp += `static ${c.ret} GLW_APIENTRY s_${c.name}(${all.get(c.name).params.map((p) => p.decl).join(', ') || 'void'});\n`;
}
cpp += 'static const void *wb_client_indices(GLsizei count, GLenum type, const void *indices, GLuint *tmp);\n';
cpp += 'static bool wb_es(void);\nstatic bool wb_client_probe(void);\nstatic const uint32_t WB_PROBE = 0x40000000u;\nstatic GLint wb_max_separate_attribs(void);\n';
cpp += 'static void wb_client_indices_done(GLuint tmp);\n';
cpp += '\n';

function emitParam(c, p) {
  const v = p.name;
  switch (p.kind) {
  case 'i': return `    wb_i((int64_t)${v});`;
  case 'u': return `    wb_u((uint64_t)${v});`;
  case 'b': return `    wb_u((uint64_t)${v});`;
  case 'f': return `    wb_f((double)${v});`;
  case 'h': case 'o': case 'out': case 'pout': return `    wb_u((uint64_t)(uintptr_t)${v});`;
  case 's': return `    wb_str(${v}, ${p.lenParam ? `(int64_t)${p.lenParam}` : '-1'});`;
  case 'sv': return `    wb_strv((int64_t)${p.count}, ${v}, ${p.lengths ?? 'nullptr'});`;
  case 'a': return `    wb_data(${v}, ${v} ? (size_t)wb_nonneg((int64_t)(${p.count})) * ${ELEM_SIZE[p.elem]} : 0);`;
  case 'pix': {
    const w = 'width', h = p.dims >= 2 ? 'height' : '1', d = p.dims === 3 ? 'depth' : '1';
    return [`    const int64_t sz_${v} = wb_pixel_size(${p.dims}, ${w}, ${h}, ${d}, format, type);`, `    wb_pixels(${v}, sz_${v});`];
  }
  case 'cpix': {
    const h = p.dims >= 2 ? 'height' : '1', d = p.dims === 3 ? 'depth' : '1';
    return [`    const int64_t sz_${v} = wb_cpix_size(${p.dims}, width, ${h}, ${d}, ${p.size});`, `    wb_pixels(${v}, sz_${v});`];
  }
  case 'texel': return [`    const int64_t sz_${v} = ${v} ? wb_nonneg(wb_pixel_size(0, 1, 1, 1, format, type)) : 0;`, `    wb_data(${v}, (size_t)sz_${v});`];
  case 'x': return null;
  }
  throw new Error(`kind ${p.kind}`);
}

for (const c of commands) {
  if (c.internal || c.handwritten) continue;
  const rk = retKind(c.ret);
  const sig = `${c.ret} GLW_APIENTRY s_${c.name}(${c.params.map((p) => p.decl).join(', ') || 'void'})`;
  const pre = [];
  const body = [`    wb_begin(WB_ID_${c.name});`];
  for (const p of c.params) {
    const l = emitParam(c, p);
    if (Array.isArray(l)) { pre.push(l[0]); body.push(l[1]); } else if (l) body.push(l);
  }
  // OpenGL ES client-side arrays: the draw is first sent as a probe; the server answers the client memory it
  // reads, which is sent before the draw (wb_client_probe in wgpuBridge.cpp).
  if (CLIENT_DRAWS.has(c.name)) {
    body.unshift('    if (wb_es())', '    {', '        for (int it = 0; it < 4; it++)', '        {',
      `            wb_begin(WB_ID_${c.name} | WB_PROBE);`, ...body.slice(1).map((l) => `        ${l}`),
      '            if (!wb_client_probe())', '                break;', '        }', '    }');
  }
  body.unshift(...pre);
  // More separate-mode varyings than GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_ATTRIBS is an error the GL reports before reading
  // the names: the client's array may be shorter than count (dEQP negative_api), so they are not read.
  if (c.name === 'glTransformFeedbackVaryings') body.unshift('    if (bufferMode == 0x8C8D && count > wb_max_separate_attribs()) varyings = nullptr;');
  // Client-side index arrays (no GL_ELEMENT_ARRAY_BUFFER bound): uploaded to a temporary element buffer
  // (wb_client_indices in wgpuBridge.cpp).
  const clientIndices = c.params.some((p) => p.name === 'indices' && p.kind === 'o') && c.params.some((p) => p.name === 'count') && c.params.some((p) => p.name === 'type');
  if (clientIndices) body.unshift('    GLuint tmp_indices = 0;', '    indices = wb_client_indices(count, type, indices, &tmp_indices);');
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
  }
  if (clientIndices) body.push('    if (tmp_indices) wb_client_indices_done(tmp_indices);');
  cpp += `static ${sig}\n{\n${body.join('\n')}\n}\n\n`;
}

cpp += `struct StubEntry\n{\n    const char *name;\n    glw::GenericFuncType func;\n};\n\nstatic const StubEntry s_stubs[] = {\n`;
for (const c of commands) if (!c.internal) cpp += `    {"${c.name}", (glw::GenericFuncType)s_${c.name}},\n`;
for (const [a, t] of aliases.sort()) cpp += `    {"${a}", (glw::GenericFuncType)s_${t}},\n`;
cpp += '};\n';

writeFileSync(new URL('./platform/wgpuGLStubs.inl', import.meta.url), cpp);
const json = commands.map((c) => ({ id: c.id, name: c.name, ret: c.ret, sync: c.sync, nOuts: c.nOuts,
  params: c.params.map((p) => ({ name: p.name, kind: p.kind, ...(p.elem ? { elem: p.elem } : {}), ...(p.dims ? { dims: p.dims } : {}),
    // 64-bit integer uniform values (ARB_gpu_shader_int64): passed to the server as exact bigints.
    ...((p.kind === 'i' || p.kind === 'u') && /^GLu?int64$/.test(p.base ?? '') && /[iu]64/.test(c.name) ? { w64: true } : {}) })) }));
writeFileSync(new URL('./commands.json', import.meta.url), JSON.stringify(json) + '\n');
console.log(`${commands.length} commands (${commands.filter((c) => c.sync).length} synchronous), ${aliases.length} aliases`);
