// Reads vk.xml into the model that gen.mjs and tools/check-layout.mjs share.
//
// Only the `vulkan` API is kept (`api` attributes naming only vulkansc are dropped, extensions that are disabled or
// vulkansc-only are dropped). Types that cannot be defined here (the StdVideo* types of the vk_video headers) make
// every struct, function pointer and command that mentions them "skipped", transitively.

import { readFileSync } from 'node:fs';
import { parseXml, kids, kid, textOf } from './xml.mjs';

const GLOBAL_COMMANDS = new Set(['vkCreateInstance', 'vkEnumerateInstanceVersion', 'vkEnumerateInstanceExtensionProperties',
  'vkEnumerateInstanceLayerProperties', 'vkGetInstanceProcAddr']);

export const apiOk = (api) => api === undefined || api.split(',').includes('vulkan');

// ---- C base types -----------------------------------------------------------------------------------------------
// Rust spelling of the C types the registry uses directly (names imported by the generated modules).
const PRIM = {
  char: 'c_char', float: 'f32', double: 'f64', int: 'i32',
  int8_t: 'i8', uint8_t: 'u8', int16_t: 'i16', uint16_t: 'u16', int32_t: 'i32', uint32_t: 'u32',
  int64_t: 'i64', uint64_t: 'u64', size_t: 'usize', void: 'c_void',
};
const PRIM_SIZE = { c_char: 1, f32: 4, f64: 8, i8: 1, u8: 1, i16: 2, u16: 2, i32: 4, u32: 4, i64: 8, u64: 8 };

// ---- platform / external types ----------------------------------------------------------------------------------
// The registry leaves these to native headers. kind 'opaque': only ever used behind a pointer, emitted as a zero-size
// repr(C) struct. Otherwise the Rust spelling of the value type. `platform` names the registry platform that needs it.
export const EXTERNAL = {
  Display: { opaque: true, platform: 'xlib' },
  VisualID: { rust: 'c_ulong', platform: 'xlib' },
  Window: { rust: 'c_ulong', platform: 'xlib' },
  RROutput: { rust: 'c_ulong', platform: 'xlib_xrandr' },
  wl_display: { opaque: true, platform: 'wayland' },
  wl_surface: { opaque: true, platform: 'wayland' },
  ubm_device: { opaque: true, platform: 'ubm' },
  ubm_surface: { opaque: true, platform: 'ubm' },
  HINSTANCE: { rust: '*mut c_void', platform: 'win32' },
  HWND: { rust: '*mut c_void', platform: 'win32' },
  HMONITOR: { rust: '*mut c_void', platform: 'win32' },
  HANDLE: { rust: '*mut c_void', platform: 'win32' },
  SECURITY_ATTRIBUTES: { opaque: true, platform: 'win32' },
  DWORD: { rust: 'u32', platform: 'win32' },
  LPCWSTR: { rust: '*const u16', platform: 'win32' },
  xcb_connection_t: { opaque: true, platform: 'xcb' },
  xcb_visualid_t: { rust: 'u32', platform: 'xcb' },
  xcb_window_t: { rust: 'u32', platform: 'xcb' },
  IDirectFB: { opaque: true, platform: 'directfb' },
  IDirectFBSurface: { opaque: true, platform: 'directfb' },
  zx_handle_t: { rust: 'u32', platform: 'fuchsia' },
  GgpStreamDescriptor: { rust: 'u32', platform: 'ggp' },
  GgpFrameToken: { rust: 'u64', platform: 'ggp' },
  _screen_context: { opaque: true, platform: 'screen' },
  _screen_window: { opaque: true, platform: 'screen' },
  _screen_buffer: { opaque: true, platform: 'screen' },
  NvSciSyncAttrList: { rust: '*mut c_void', platform: 'sci' },
  NvSciSyncObj: { rust: '*mut c_void', platform: 'sci' },
  NvSciSyncFence: { opaque: true, platform: 'sci' },
  NvSciBufAttrList: { rust: '*mut c_void', platform: 'sci' },
  NvSciBufObj: { rust: '*mut c_void', platform: 'sci' },
  ANativeWindow: { opaque: true, platform: 'android' },
  AHardwareBuffer: { opaque: true, platform: 'android' },
  CAMetalLayer: { opaque: true, platform: 'metal' },
  MTLDevice_id: { rust: '*mut c_void', platform: 'metal' },
  MTLCommandQueue_id: { rust: '*mut c_void', platform: 'metal' },
  MTLBuffer_id: { rust: '*mut c_void', platform: 'metal' },
  MTLTexture_id: { rust: '*mut c_void', platform: 'metal' },
  MTLSharedEvent_id: { rust: '*mut c_void', platform: 'metal' },
  IOSurfaceRef: { rust: '*mut c_void', platform: 'metal' },
  OHNativeWindow: { opaque: true, platform: 'ohos' },
  OHBufferHandle: { opaque: true, platform: 'ohos' },
  OH_NativeBuffer: { opaque: true, platform: 'ohos' },
};

// Rust keywords (strict, reserved and 2024 `gen`) that can occur as C parameter/member names.
const KEYWORDS = new Set(('as break const continue crate else enum extern false fn for if impl in let loop match mod move mut pub ref ' +
  'return self Self static struct super trait true type unsafe use where while async await dyn abstract become box do final ' +
  'macro override priv typeof unsized virtual yield try gen').split(' '));
export const ident = (n) => (KEYWORDS.has(n) ? `r#${n}` : n);

// ---- declarations -----------------------------------------------------------------------------------------------
/** Parse the mixed text/<type>/<name>/<enum> content of a <member>, <param> or <proto>. */
export function parseDecl(node) {
  let before = '', mid = '', post = '', type = null, name = null;
  let phase = 0;
  for (const c of node.children) {
    if (typeof c === 'string') {
      if (phase === 0) before += c; else if (phase === 1) mid += c; else post += c;
    } else if (c.tag === 'type') { type = textOf(c).trim(); phase = 1; }
    else if (c.tag === 'name') { name = textOf(c).trim(); phase = 2; }
    else if (c.tag === 'enum') post += textOf(c).trim();
  }
  const baseConst = /\bconst\b/.test(before);
  const ptrs = []; // ptrs[i].constAfter: `const` follows the i-th `*`
  for (const m of mid.matchAll(/\*|\bconst\b/g)) {
    if (m[0] === '*') ptrs.push({ constAfter: false }); else if (ptrs.length) ptrs[ptrs.length - 1].constAfter = true;
  }
  const dims = [...post.matchAll(/\[([^\]]+)\]/g)].map((m) => m[1].trim());
  const bits = /:\s*(\d+)/.exec(post.replace(/\[[^\]]*\]/g, ''));
  return { type, name, baseConst, ptrs, dims, bits: bits ? Number(bits[1]) : null };
}

// ---- values -----------------------------------------------------------------------------------------------------
export const hex = (v, w = 0) => '0x' + v.toString(16).toUpperCase().padStart(w, '0');

/** `(~0U)`, `(~0ULL)`, `(~1U)`, `0x10`, `-3`, `256` -> BigInt; undefined if it is not a plain integer expression. */
export function evalInt(s) {
  s = s.trim();
  let m = /^\(~(\d+)(U|ULL)\)$/.exec(s);
  if (m) {
    const bits = m[2] === 'U' ? 32n : 64n;
    return (~BigInt(m[1])) & ((1n << bits) - 1n);
  }
  if (/^-?(0x[0-9a-fA-F]+|\d+)[uUlL]*$/.test(s)) return BigInt(s.replace(/[uUlL]+$/, ''));
  return undefined;
}

// ---- the registry -----------------------------------------------------------------------------------------------
export function loadRegistry(xmlPath) {
  const doc = parseXml(readFileSync(xmlPath, 'utf8'));
  const root = kid(doc, 'registry');
  const reg = {
    types: new Map(),          // name -> type record, see below
    typeOrder: [],             // names in registry order
    enumTypes: new Map(),      // canonical enum type name -> { name, bitmask, bitwidth, entries: [{name, value, alias}] }
    constants: [],             // API constants { name, ctype, value | fvalue }
    extConstants: [],          // SPEC_VERSION / EXTENSION_NAME: { name, str | value, ext }
    constAliases: [],          // `<enum name= alias=>` outside enum types: { name, alias }
    commands: new Map(),       // name -> { name, ret, params, alias, ... }
    commandOrder: [],
    extensions: [],            // { name, number, type, platform, supported }
    features: [],
    providers: new Map(),      // command or type name -> [{ kind: 'feature'|'extension', name, platform }]
    headerVersion: 0,
    skipped: { types: [], commands: [] },
  };

  // ---- <types> ----
  const typesEl = kid(root, 'types');
  const add = (t) => {
    if (reg.types.has(t.name)) return; // the first definition for the vulkan api wins
    reg.types.set(t.name, t);
    reg.typeOrder.push(t.name);
  };
  for (const [name, e] of Object.entries(EXTERNAL)) add({ name, kind: 'external', ...e });
  for (const el of kids(typesEl, 'type')) {
    if (!apiOk(el.attrs.api)) continue;
    const cat = el.attrs.category;
    const alias = el.attrs.alias;
    const name = el.attrs.name ?? (kid(el, 'name') && textOf(kid(el, 'name')).trim());
    if (cat === 'define') {
      if (name === 'VK_HEADER_VERSION') reg.headerVersion = Number(/\b(\d+)\s*$/.exec(textOf(el).trim())[1]);
      continue;
    }
    if (cat === 'include' || (cat === undefined && !alias)) continue; // header includes; externals are in EXTERNAL
    if (cat === 'basetype') {
      const tn = kid(el, 'type');
      if (!tn) continue; // `struct ANativeWindow;` and friends: in EXTERNAL
      if (name in EXTERNAL) continue;
      add({ name, kind: 'base', target: textOf(tn).trim(), decl: parseDecl(el) });
    } else if (cat === 'bitmask') {
      if (alias) { add({ name, kind: 'alias', target: alias }); continue; }
      const under = textOf(kid(el, 'type')).trim();
      add({ name, kind: 'bitmask', under, bitvalues: el.attrs.bitvalues ?? el.attrs.requires });
    } else if (cat === 'handle') {
      if (alias) { add({ name, kind: 'alias', target: alias }); continue; }
      const macro = textOf(kid(el, 'type')).trim();
      add({ name, kind: 'handle', dispatchable: macro === 'VK_DEFINE_HANDLE', objtype: el.attrs.objtypeenum, parent: el.attrs.parent });
    } else if (cat === 'enum') {
      if (alias) { add({ name, kind: 'alias', target: alias }); continue; }
      add({ name, kind: 'enum' });
    } else if (cat === 'funcpointer') {
      const proto = parseDecl(kid(el, 'proto'));
      const params = kids(el, 'param').filter((p) => apiOk(p.attrs.api)).map(parseDecl);
      add({ name: proto.name, kind: 'funcptr', ret: proto, params });
    } else if (cat === 'struct' || cat === 'union') {
      if (alias) { add({ name, kind: 'alias', target: alias }); continue; }
      const members = kids(el, 'member').filter((m) => apiOk(m.attrs.api)).map((m) => {
        const d = parseDecl(m);
        d.values = m.attrs.values;
        return d;
      });
      add({ name, kind: cat, members, returnedonly: el.attrs.returnedonly === 'true' });
    }
  }

  // ---- <enums> ----
  const enumBlocks = new Map();
  for (const el of kids(root, 'enums')) {
    if (el.attrs.type === 'constants') {
      for (const e of kids(el, 'enum')) {
        if (!apiOk(e.attrs.api)) continue;
        const c = { name: e.attrs.name, ctype: e.attrs.type, raw: e.attrs.value };
        if (c.ctype === 'float') c.fvalue = c.raw.replace(/[fF]$/, '');
        else {
          c.value = evalInt(c.raw);
          if (c.value === undefined) throw new Error(`cannot evaluate constant ${c.name} = ${c.raw}`);
        }
        reg.constants.push(c);
      }
    } else {
      enumBlocks.set(el.attrs.name, el);
    }
  }
  const canon = (n) => { let t = reg.types.get(n); while (t && t.kind === 'alias') { n = t.target; t = reg.types.get(n); } return n; };
  reg.canon = canon;
  for (const name of reg.typeOrder) {
    const t = reg.types.get(name);
    if (t.kind !== 'enum') continue;
    const block = enumBlocks.get(name);
    const bitmask = block ? block.attrs.type === 'bitmask' : /FlagBits/.test(name);
    const bitwidth = block && block.attrs.bitwidth ? Number(block.attrs.bitwidth) : 32;
    const et = { name, bitmask, bitwidth, entries: [], seen: new Set() };
    reg.enumTypes.set(name, et);
    if (block) for (const e of kids(block, 'enum')) addEnumerant(et, e.attrs, 0);
  }

  function addEnumerant(et, a, extnumber) {
    if (!apiOk(a.api)) return;
    if (et.seen.has(a.name)) return;
    const ent = { name: a.name, value: null, alias: null };
    if (a.alias !== undefined) ent.alias = a.alias;
    else if (a.bitpos !== undefined) ent.value = 1n << BigInt(a.bitpos);
    else if (a.offset !== undefined) {
      const num = BigInt(a.extnumber ?? extnumber);
      const v = 1000000000n + (num - 1n) * 1000n + BigInt(a.offset);
      ent.value = a.dir === '-' ? -v : v;
    } else if (a.value !== undefined) {
      ent.value = evalInt(a.value);
      if (ent.value === undefined) throw new Error(`cannot evaluate ${a.name} = ${a.value}`);
    } else return;
    et.seen.add(a.name);
    et.entries.push(ent);
  }

  // ---- <commands> ----
  const cmdsEl = kid(root, 'commands');
  for (const el of kids(cmdsEl, 'command')) {
    if (!apiOk(el.attrs.api)) continue;
    if (el.attrs.alias) {
      reg.commands.set(el.attrs.name, { name: el.attrs.name, alias: el.attrs.alias });
      reg.commandOrder.push(el.attrs.name);
      continue;
    }
    const proto = parseDecl(kid(el, 'proto'));
    const params = kids(el, 'param').filter((p) => apiOk(p.attrs.api)).map(parseDecl);
    if (reg.commands.has(proto.name)) continue;
    reg.commands.set(proto.name, { name: proto.name, ret: proto, params, alias: null });
    reg.commandOrder.push(proto.name);
  }

  // ---- <feature> / <extension> ----
  const provide = (key, rec) => {
    let l = reg.providers.get(key);
    if (!l) reg.providers.set(key, (l = []));
    l.push(rec);
  };
  const processRequires = (owner, number, platform) => {
    for (const rq of kids(owner, 'require')) {
      if (!apiOk(rq.attrs.api)) continue;
      const prov = { kind: owner.tag, name: owner.attrs.name, platform: platform ?? null };
      for (const c of rq.children) {
        if (typeof c === 'string') continue;
        if (c.tag === 'command' && apiOk(c.attrs.api)) provide(c.attrs.name, prov);
        else if (c.tag === 'type' && apiOk(c.attrs.api)) provide(c.attrs.name, prov);
        else if (c.tag === 'enum' && apiOk(c.attrs.api)) {
          const a = c.attrs;
          if (a.extends !== undefined) {
            const et = reg.enumTypes.get(canon(a.extends));
            if (et) addEnumerant(et, a, number);
          } else if (a.alias !== undefined) {
            if (!reg.constAliases.some((x) => x.name === a.name)) reg.constAliases.push({ name: a.name, alias: a.alias });
          } else if (a.value !== undefined && owner.tag === 'extension') {
            if (a.value.startsWith('"')) reg.extConstants.push({ name: a.name, str: a.value.slice(1, -1), ext: owner.attrs.name });
            else {
              const v = evalInt(a.value);
              if (v !== undefined) reg.extConstants.push({ name: a.name, value: v, ext: owner.attrs.name });
            }
          }
        }
      }
    }
  };
  for (const f of kids(root, 'feature')) {
    if (!apiOk(f.attrs.api)) continue;
    reg.features.push({ name: f.attrs.name, number: f.attrs.number, internal: f.attrs.apitype === 'internal' });
    processRequires(f, 0, null);
  }
  for (const x of kid(root, 'extensions').children.filter((c) => typeof c !== 'string' && c.tag === 'extension')) {
    const sup = x.attrs.supported ?? '';
    if (!sup.split(',').includes('vulkan')) continue; // disabled / vulkansc only
    reg.extensions.push({ name: x.attrs.name, number: Number(x.attrs.number), type: x.attrs.type, platform: x.attrs.platform ?? null });
    processRequires(x, Number(x.attrs.number), x.attrs.platform);
  }

  resolve(reg);
  return reg;
}

// ---- type resolution --------------------------------------------------------------------------------------------
/** Rust spelling of a parsed declaration (without array dims) and the registry type names it needs. */
export function rustOf(reg, d, { decay = true } = {}) {
  const deps = [];
  let base;
  if (d.type in PRIM) base = PRIM[d.type];
  else { base = d.type; deps.push(d.type); }
  let t = base;
  d.ptrs.forEach((p, i) => {
    const pointeeConst = i === 0 ? d.baseConst : d.ptrs[i - 1].constAfter;
    t = `*${pointeeConst ? 'const' : 'mut'} ${t}`;
  });
  return { rust: t, deps };
}

/** Rust type of a struct member, with fixed arrays as `[T; N]` (N: a literal or an API constant name). */
export function memberType(reg, d) {
  const { rust, deps } = rustOf(reg, d);
  let t = rust;
  for (let i = d.dims.length - 1; i >= 0; i--) {
    t = `[${t}; ${d.dims[i]}]`;
    if (!/^\d+$/.test(d.dims[i])) deps.push('$' + d.dims[i]);
  }
  return { rust: t, deps };
}

/** Rust type of a function parameter: arrays decay to pointers. */
export function paramType(reg, d) {
  const r = rustOf(reg, d);
  if (!d.dims.length) return r;
  // `const float v[4]` / `float m[3][4]`: pointer to the element (which is an array for the inner dims)
  let elem = r.rust;
  const deps = [...r.deps];
  for (let i = d.dims.length - 1; i >= 1; i--) {
    elem = `[${elem}; ${d.dims[i]}]`;
    if (!/^\d+$/.test(d.dims[i])) deps.push('$' + d.dims[i]);
  }
  const pointeeConst = d.ptrs.length ? d.ptrs[d.ptrs.length - 1].constAfter : d.baseConst;
  return { rust: `*${pointeeConst ? 'const' : 'mut'} ${elem}`, deps };
}

export function returnType(reg, d) {
  if (d.type === 'void' && d.ptrs.length === 0) return { rust: null, deps: [] };
  return rustOf(reg, d);
}

function resolve(reg) {
  // 1. unresolved names: anything not in the type table, then everything depending on a skipped type
  const skipped = new Set();
  const consts = new Set(reg.constants.map((c) => c.name));
  const known = (n) => (n[0] === '$' ? consts.has(n.slice(1)) : reg.types.has(n) && !skipped.has(n));
  const depsOfType = (t) => {
    switch (t.kind) {
      case 'alias': return [t.target];
      case 'base': return t.target in PRIM ? [] : [t.target];
      case 'bitmask': return [t.under];
      case 'struct': case 'union': return t.members.flatMap((m) => memberType(reg, m).deps);
      case 'funcptr': return [...returnType(reg, t.ret).deps, ...t.params.flatMap((p) => paramType(reg, p).deps)];
      default: return [];
    }
  };
  // 0. keep what the vulkan api reaches: types required by a vulkan feature or enabled extension, commands' parameter
  // types, and everything those need (structs of vulkansc-only or disabled extensions stay out, as in vulkan_core.h)
  const cmdDeps = (c) => {
    const b = c.alias ? reg.commands.get(c.alias) : c;
    if (!b || !b.ret) return [];
    return [...returnType(reg, b.ret).deps, ...b.params.flatMap((p) => paramType(reg, p).deps)];
  };
  const reach = new Set();
  const visit = (n) => {
    if (n[0] === '$' || reach.has(n)) return;
    const t = reg.types.get(n);
    if (!t) return;
    reach.add(n);
    depsOfType(t).forEach(visit);
    if (t.kind === 'bitmask' && t.bitvalues) visit(t.bitvalues);
  };
  for (const key of reg.providers.keys()) {
    if (reg.types.has(key)) visit(key);
    else if (reg.commands.has(key)) cmdDeps(reg.commands.get(key)).forEach(visit);
  }
  reg.typeOrder = reg.typeOrder.filter((n) => reach.has(n) || reg.types.get(n).kind === 'external');

  const reasons = new Map();
  for (let changed = true; changed;) {
    changed = false;
    for (const name of reg.typeOrder) {
      if (skipped.has(name)) continue;
      const t = reg.types.get(name);
      const bad = depsOfType(t).filter((d) => !known(d));
      if (bad.length) { skipped.add(name); reasons.set(name, bad[0]); changed = true; }
    }
  }
  reg.skippedTypes = skipped;
  reg.skipReason = reasons;

  // 2. commands
  const cmdSkipped = new Set();
  for (const name of reg.commandOrder) {
    const c = reg.commands.get(name);
    let base = c;
    if (c.alias) base = reg.commands.get(c.alias);
    if (!base || !base.ret) { cmdSkipped.add(name); reasons.set(name, c.alias); continue; }
    const deps = [...returnType(reg, base.ret).deps, ...base.params.flatMap((p) => paramType(reg, p).deps)];
    const bad = deps.find((d) => !known(d));
    if (bad) { cmdSkipped.add(name); reasons.set(name, bad); }
  }
  // an alias is skipped when its target is
  for (const name of reg.commandOrder) {
    const c = reg.commands.get(name);
    if (c.alias && cmdSkipped.has(c.alias)) cmdSkipped.add(name);
  }
  reg.skippedCommands = cmdSkipped;

  // 3. which commands/types does any vulkan feature or extension require? (others are not part of the api)
  // commands: level
  for (const name of reg.commandOrder) {
    const c = reg.commands.get(name);
    const base = c.alias ? reg.commands.get(c.alias) : c;
    c.base = base;
    if (!base || !base.ret) continue;
    const first = base.params[0] ? base.params[0].type : null;
    const root = c.alias ? c.alias : name;
    c.level = GLOBAL_COMMANDS.has(root) ? 'Global'
      : handleLevel(reg, first);
    if (c.level === null) throw new Error(`cannot classify command ${name} (first parameter ${first})`);
  }
}

/** Dispatch level of a handle type: follow `parent` up to the dispatchable handle that owns it. */
function handleLevel(reg, name) {
  for (let t = reg.types.get(name), n = 0; t && n < 8; n++) {
    if (['VkDevice', 'VkQueue', 'VkCommandBuffer'].includes(t.name)) return 'Device';
    if (['VkInstance', 'VkPhysicalDevice'].includes(t.name)) return 'Instance';
    t = t.parent ? reg.types.get(t.parent) : null;
  }
  return null;
}

/** Sizes of the primitive Rust types (for bitfield packing). */
export const primSize = (rust) => PRIM_SIZE[rust];
export { PRIM };

// ---- struct fields (with C bitfields merged) ----------------------------------------------------------------------
/** Size in bytes of a scalar C type given by registry name (through aliases, flags and enums). */
function scalarSize(reg, name) {
  for (let n = 0; n < 8; n++) {
    if (name in PRIM) return PRIM_SIZE[PRIM[name]];
    const t = reg.types.get(name);
    if (!t) break;
    if (t.kind === 'enum') return 4;
    if (t.kind === 'bitmask') name = t.under;
    else if (t.kind === 'base' || t.kind === 'alias') name = t.target;
    else break;
  }
  throw new Error(`no scalar size for ${name}`);
}

/**
 * The Rust fields of a struct/union: one per C member, except that consecutive bitfields that share a storage unit
 * (GCC/Clang rules: same-size declared type, packed while they fit) become one integer field named
 * `<first>_<second>_...`. Each field: { name, rust, cnames: [C member names], widths: [bits] | null, values }.
 */
export function structFields(reg, t) {
  const fields = [];
  let unit = null;
  for (const m of t.members) {
    if (m.bits === null) {
      unit = null;
      fields.push({ name: m.name, rust: memberType(reg, m).rust, cnames: [m.name], widths: null, values: m.values });
      continue;
    }
    const size = scalarSize(reg, m.type);
    if (t.kind === 'union' || m.dims.length || m.ptrs.length) throw new Error(`unsupported bitfield ${t.name}.${m.name}`);
    if (unit && unit.size === size && unit.used + m.bits <= size * 8) {
      unit.f.cnames.push(m.name);
      unit.f.widths.push(m.bits);
      unit.used += m.bits;
    } else {
      const f = { name: null, rust: memberType(reg, m).rust, cnames: [m.name], widths: [m.bits], values: undefined };
      unit = { size, used: m.bits, f };
      fields.push(f);
    }
  }
  for (const f of fields) if (f.widths) f.name = f.cnames.join('_');
  return fields;
}
