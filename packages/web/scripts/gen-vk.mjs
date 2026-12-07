#!/usr/bin/env node
// Generates the typed Vulkan layer's data from vulkan_core.h (run by hand; the output is committed, so building the
// package needs no clang):
//
//   src/vk/layout.js       every struct/union of vulkan_core.h (and the vk_video records they nest) as a wasm32 C compiler
//                          lays it out: size, alignment, sType, and each member's offset, scalar kind or nested record,
//                          array length, pointee and `len` (the member that counts it); every command's parameters; the
//                          VkResult names
//   src/vk/constants.js    every enumerant, 64-bit flag bit and numeric/string #define (VK_*), with constants.d.ts
//   src/vk/types.d.ts      TypeScript: branded handles, enum unions, flag types, one input interface per struct (what the
//                          builders take), the decoded output shapes, every command's signature, and the helper forms
//
//   node scripts/gen-vk.mjs [include-dir] [vk.xml]
//     include-dir  holds vulkan/vulkan.h (default $VULKAN_INCLUDE, else ../../../demo/public/c/include)
//     vk.xml       the registry, read only for `len` (which member counts an array), `returnedonly` and sType values
//                  (default ../../crates/vk-types/vk.xml)
//
// The layouts come from clang (`--target=wasm32 -Xclang -fdump-record-layouts`, as the coral reef demo's generator does),
// dumped twice: with the header's typedef names (for the TypeScript types) and canonical (for the scalar kinds).
import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, rmSync, writeFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const pkg = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const include = resolve(process.argv[2] ?? process.env.VULKAN_INCLUDE ?? join(pkg, '../../../demo/public/c/include'));
const xmlPath = resolve(process.argv[3] ?? join(pkg, '../../crates/vk-types/vk.xml'));
const out = join(pkg, 'src/vk');
mkdirSync(out, { recursive: true });

const header = readFileSync(join(include, 'vulkan/vulkan_core.h'), 'utf8');
const headerVersion = /#define VK_HEADER_VERSION (\d+)/.exec(header)[1];
const xml = readFileSync(xmlPath, 'utf8');

// ---- the header: enums, flags, handles, typedef aliases, #defines, commands --------------------------------------------
const enums = new Map();          // VkFormat -> [[name, value]]
const constValues = new Map();    // VK_X -> number | bigint | string
const constType = new Map();      // VK_X -> enum / flag-bits type name
const flags32 = new Set();        // VkBufferUsageFlags (VkFlags)
const flags64 = new Set();        // VkPipelineStageFlags2 and their FlagBits2 (VkFlags64)
const dispatchable = new Set();
const nonDispatchable = new Set();
const typedefAlias = new Map();   // VkRenderingInfoKHR -> VkRenderingInfo (structs, enums, flags)

for (const m of header.matchAll(/^VK_DEFINE_HANDLE\((\w+)\)/gm)) dispatchable.add(m[1]);
for (const m of header.matchAll(/^VK_DEFINE_NON_DISPATCHABLE_HANDLE\((\w+)\)/gm)) nonDispatchable.add(m[1]);
for (const m of header.matchAll(/^typedef VkFlags (\w+);/gm)) flags32.add(m[1]);
for (const m of header.matchAll(/^typedef VkFlags64 (\w+);/gm)) flags64.add(m[1]);
for (const m of header.matchAll(/^typedef (Vk\w+) (Vk\w+);/gm)) if (m[1] !== 'VkFlags' && m[1] !== 'VkFlags64') typedefAlias.set(m[2], m[1]);

const evalC = (text, name) => {
  let v = text.trim().replace(/\/\/.*$/, '').trim();
  if (/^".*"$/.test(v)) return JSON.parse(v);
  if (constValues.has(v)) return constValues.get(v);
  if (v === '(~0U)') return 0xffffffff;
  if (v === '(~1U)') return 0xfffffffe;
  if (v === '(~2U)') return 0xfffffffd;
  if (v === '(~0ULL)') return 0xffffffffffffffffn;
  const api = /^VK_MAKE_API_VERSION\((\d+),\s*(\d+),\s*(\d+),\s*(\w+)\)$/.exec(v);
  if (api) { const patch = /^\d+$/.test(api[4]) ? Number(api[4]) : Number(constValues.get(api[4])); return ((Number(api[1]) << 29) | (Number(api[2]) << 22) | (Number(api[3]) << 12) | patch) >>> 0; }
  const f = /^(-?\d+\.\d*)F$/.exec(v);
  if (f) return Number(f[1]);
  const ull = /^(0x[0-9A-Fa-f]+|\d+)ULL$/.exec(v);
  if (ull) return BigInt(ull[1]);
  const n = /^\(?(-?(?:0x[0-9A-Fa-f]+|\d+))U?\)?$/.exec(v);
  if (n) return Number(n[1]);
  throw new Error(`cannot evaluate ${name} = ${text}`);
};

for (const m of header.matchAll(/^typedef enum (\w+) \{([\s\S]*?)\} \1;/gm)) {
  const list = [];
  for (const e of m[2].matchAll(/^\s*(VK_\w+)\s*=\s*([^,\n]+?),?\s*(?:\/\/.*)?$/gm)) {
    if (/_MAX_ENUM(_\w+)?$/.test(e[1])) continue;
    const value = evalC(e[2], e[1]);
    constValues.set(e[1], value);
    constType.set(e[1], m[1]);
    list.push([e[1], value]);
  }
  enums.set(m[1], list);
}
for (const m of header.matchAll(/^static const (\w+) (VK_\w+) = ([^;]+);/gm)) {
  const value = evalC(m[3], m[2]);
  constValues.set(m[2], typeof value === 'bigint' ? value : BigInt(value));
  constType.set(m[2], m[1]);
}
// #defines: numbers, strings (extension names), API versions; not macros with arguments.
const DEFINE_SKIP = /^(VK_USE_64_BIT_PTR_DEFINES|VK_NULL_HANDLE|VK_DEFINE_\w+|VK_MAKE_\w+|VK_VERSION_\w+|VK_API_VERSION_(MAJOR|MINOR|PATCH|VARIANT)|VK_HEADER_VERSION_COMPLETE|VK_NO_PROTOTYPES|VULKAN_CORE_H_|VK_\w+_H_|VK_USE_PLATFORM\w*)$/;
for (const m of header.matchAll(/^#define (VK_\w+) +(.+)$/gm)) {
  if (DEFINE_SKIP.test(m[1]) || /\(/.test(m[1])) continue;
  try { constValues.set(m[1], evalC(m[2], m[1])); } catch { /* a macro expression that is not a constant */ }
}
if (constValues.has('VK_API_VERSION_1_0') === false) throw new Error('VK_API_VERSION_1_0 missing');

// Prototypes (the header declares each command once, inside #ifndef VK_NO_PROTOTYPES).
const commands = [];
for (const m of header.matchAll(/^VKAPI_ATTR (.+?) VKAPI_CALL (vk\w+)\(([\s\S]*?)\);/gm)) {
  const params = m[3].trim() === 'void' ? [] : m[3].split(',').map((p) => {
    const t = p.trim().replace(/\s+/g, ' ');
    const a = /^(.*?)(\w+)(\[(\d+)\])?$/.exec(t);
    let type = a[1].trim();
    if (a[3]) type += '*';   // `const float blendConstants[4]`: a pointer
    return { name: a[2], type: type.replace(/\s*\*\s*/g, '*').replace(/\*const\*/g, '* const*') };
  });
  commands.push({ name: m[2], ret: m[1].trim(), params });
}

// ---- vk.xml: len / altlen / optional of members and params, struct sType values, returnedonly ---------------------------
const apiOk = (attrs) => { const a = /\bapi="([^"]+)"/.exec(attrs); return !a || a[1].split(',').includes('vulkan'); };
const attr = (attrs, name) => { const a = new RegExp(`\\b${name}="([^"]*)"`).exec(attrs); return a ? a[1].replace(/&gt;/g, '>').replace(/&lt;/g, '<').replace(/&amp;/g, '&') : undefined; };
const xmlStructs = new Map();     // name -> { returnedonly, members: Map(name -> {len, values}) }
for (const m of xml.matchAll(/<type ([^>]*category="(?:struct|union)"[^>]*[^/>])>([\s\S]*?)\n\s*<\/type>/g)) {
  if (/\/$/.test(m[1])) continue;
  const name = attr(m[1], 'name');
  const members = new Map();
  for (const mm of m[2].matchAll(/<member([^>]*)>([\s\S]*?)<\/member>/g)) {
    if (!apiOk(mm[1])) continue;
    const n = /<name>(\w+)<\/name>/.exec(mm[2])?.[1];
    if (n) members.set(n, { len: attr(mm[1], 'len'), altlen: attr(mm[1], 'altlen'), values: attr(mm[1], 'values') });
  }
  xmlStructs.set(name, { returnedonly: attr(m[1], 'returnedonly') === 'true', members });
}
const xmlCommands = new Map();
for (const m of xml.matchAll(/<command((?:(?!\/>)[^>])*)>([\s\S]*?)<\/command>/g)) {
  if (!apiOk(m[1])) continue;
  const name = /<proto>[\s\S]*?<name>(\w+)<\/name><\/proto>/.exec(m[2])?.[1];
  if (!name) continue;
  const params = new Map();
  for (const p of m[2].matchAll(/<param([^>]*)>([\s\S]*?)<\/param>/g)) {
    if (!apiOk(p[1])) continue;
    const pn = /<name>(\w+)<\/name>/.exec(p[2]);
    if (pn) params.set(pn[1], { len: attr(p[1], 'len'), altlen: attr(p[1], 'altlen') });
  }
  xmlCommands.set(name, params);
}
for (const m of xml.matchAll(/<command name="(vk\w+)" alias="(vk\w+)"/g)) if (!xmlCommands.has(m[1]) && xmlCommands.has(m[2])) xmlCommands.set(m[1], xmlCommands.get(m[2]));

/** `len` as this layer uses it: the counting member/param, `name*4` when it counts bytes of 4-byte elements, else null. */
function simpleLen(info) {
  if (!info?.len) return null;
  const alt = info.altlen && /^(\w+) \/ 4$/.exec(info.altlen);
  if (alt) return `${alt[1]}*4`;
  const first = info.len.split(',')[0];
  if (first === 'null-terminated') return null;          // a string
  if (first.startsWith('latexmath')) return '?';          // an array whose length is an expression
  if (/^\w+$/.test(first)) return first;
  const deref = /^(\w+)(?:->|::)(\w+)$/.exec(first);
  if (deref) return `${deref[1]}->${deref[2]}`;
  return '?';
}

// ---- clang: the record layouts -----------------------------------------------------------------------------------------
const recordNames = [...header.matchAll(/^typedef (?:struct|union) (Vk\w+) \{/gm)].map((m) => m[1]);
const tmp = mkdtempSync(join(tmpdir(), 'twilight-gen-vk-'));
writeFileSync(join(tmp, 'l.c'), `#include <vulkan/vulkan.h>\n${recordNames.map((s, i) => `unsigned s${i} = sizeof(${s});`).join('\n')}\n`);
const clang = (flag) => execFileSync(process.env.CLANG ?? 'clang', ['--target=wasm32', '-ffreestanding', '-fsyntax-only', `-I${include}`, '-Xclang', flag, join(tmp, 'l.c')], { encoding: 'utf8', maxBuffer: 1 << 28 });
const named = clang('-fdump-record-layouts');
const canonical = clang('-fdump-record-layouts-canonical');
rmSync(tmp, { recursive: true, force: true });

function parseDump(text) {
  const records = new Map();
  for (const block of text.split('*** Dumping AST Record Layout').slice(1)) {
    const lines = block.trim().split('\n');
    const head = /^\s*0 \| (struct|union) (\w+)$/.exec(lines[0]);
    const tail = /\[sizeof=(\d+), align=(\d+)\]/.exec(lines.at(-1));
    if (!head || !tail) continue;
    const fields = [];
    for (const line of lines.slice(1, -1)) {
      const m = /^\s*(\d+)(?::(\d+)-(\d+))? \|( +)(\S.*) (\w+)$/.exec(line);
      if (!m || m[4].length !== 3) continue;   // only this record's own members (one level of indentation)
      fields.push({ offset: Number(m[1]), bits: m[2] === undefined ? null : [Number(m[2]), Number(m[3]) - Number(m[2]) + 1], type: m[5], name: m[6] });
    }
    records.set(head[2], { name: head[2], union: head[1] === 'union', size: Number(tail[1]), align: Number(tail[2]), fields });
  }
  return records;
}
const recN = parseDump(named), recC = parseDump(canonical);
for (const n of recordNames) if (!recN.has(n)) throw new Error(`clang did not lay out ${n}`);

const SCALAR = {
  'unsigned int': 'u32', int: 'i32', 'unsigned long': 'u32', long: 'i32', 'unsigned long long': 'u64', 'long long': 'i64',
  float: 'f32', double: 'f64', 'unsigned char': 'u8', char: 'char', 'signed char': 'i8', 'unsigned short': 'u16', short: 'i16', _Bool: 'u8',
};
const SIZE = { char: 1, u8: 1, i8: 1, u16: 2, i16: 2, u32: 4, i32: 4, f32: 4, f64: 8, u64: 8, i64: 8, ptr: 4 };
const strip = (t) => t.replace(/\b(const|struct|union|enum)\b/g, '').replace(/\s+/g, ' ').trim();

/** The scalar kind or record of a canonical C type (no array suffix). */
function kindOf(ctype) {
  const t = ctype.trim();
  if (t.includes('*')) return 'ptr';
  if (/^(struct|union) \w+$/.test(t)) return { record: t.split(' ')[1] };
  if (/^enum \w+$/.test(t)) return 'i32';
  const s = SCALAR[t.replace(/^const /, '')];
  if (!s) throw new Error(`unknown C type ${t}`);
  return s;
}

/** The element of a canonical pointer type: 'cstr' (char), 'cstr*' (char *), 'void', a scalar kind, or a record name. */
function pointee(ctype) {
  const t = ctype.trim().replace(/\s*\*\s*(const\s*)?$/, '').trim();   // drop the last level
  if (t.includes('(')) return 'void';                                  // function pointer
  if (t.includes('*')) return /^(const )?char \*( ?const)?$/.test(t) ? 'cstr*' : 'ptr';
  const base = t.replace(/^const /, '').trim();
  if (base === 'char') return 'cstr';
  if (base === 'void') return 'void';
  if (/^(struct|union) \w+$/.test(base)) return base.split(' ')[1];
  if (/^enum \w+$/.test(base)) return 'i32';
  return SCALAR[base] ?? 'void';
}

const used = new Set();
const layouts = new Map();
function layout(name) {
  if (layouts.has(name)) return layouts.get(name);
  const n = recN.get(name), c = recC.get(name);
  if (!n || !c || n.fields.length !== c.fields.length) throw new Error(`no layout for ${name}`);
  const x = xmlStructs.get(name);
  const L = { name, size: n.size, align: n.align, union: n.union, sType: -1, fields: [] };
  layouts.set(name, L);
  n.fields.forEach((f, i) => {
    const cf = c.fields[i];
    const arr = /^(.*?)((?:\[\d+\])+)$/.exec(cf.type);
    const dims = arr ? [...arr[2].matchAll(/\[(\d+)\]/g)].map((d) => Number(d[1])) : [];
    const count = dims.length ? dims.reduce((a, b) => a * b, 1) : 0;
    const k = kindOf(arr ? arr[1] : cf.type);
    const nType = (/^(.*?)((?:\[\d+\])+)$/.exec(f.type)?.[1] ?? f.type).trim();
    const field = { name: f.name, offset: f.offset, kind: typeof k === 'string' ? k : k.record, count, ctype: nType, bits: f.bits };
    if (typeof k !== 'string') layout(k.record);
    if (k === 'ptr') {
      field.elem = pointee(cf.type);
      const pointeeText = cf.type.trim().replace(/\*\s*$/, '').trim();   // `T *const *`: the pointee (a T *) is const
      field.konst = /^const\b/.test(pointeeText) || /\bconst$/.test(pointeeText);
      if (/^(struct|union) /.test(cf.type.replace(/^const /, '')) || layouts.has(field.elem) || recN.has(field.elem)) if (recN.has(field.elem)) layout(field.elem);
      field.len = simpleLen(x?.members.get(f.name));
    }
    if (f.name === 'sType' && i === 0) {
      const v = x?.members.get('sType')?.values;
      if (v && constValues.has(v)) L.sType = constValues.get(v);
      else {
        // (renamed in the registry since this header) VkFooBarEXT -> VK_STRUCTURE_TYPE_FOO_BAR_EXT
        const snake = 'VK_STRUCTURE_TYPE_' + name.replace(/^Vk/, '').replace(/([a-z0-9])([A-Z])/g, '$1_$2').replace(/([A-Za-z])(\d)/g, '$1_$2').toUpperCase();
        if (constValues.has(snake)) L.sType = constValues.get(snake);
        else if (!/^VkBase(In|Out)Structure$/.test(name)) console.warn(`no sType for ${name}`);
      }
    }
    L.fields.push(field);
  });
  return L;
}
const ALL = [...new Set([...recordNames])].sort();
for (const n of ALL) layout(n);
// Structure aliases (VkRenderingInfoKHR -> VkRenderingInfo).
const structAliases = new Map();
for (const [alias, target] of typedefAlias) if (layouts.has(target) && !layouts.has(alias)) structAliases.set(alias, target);

// ---- TypeScript types of values ----------------------------------------------------------------------------------------
const enumOf = (t) => { const a = typedefAlias.get(t) ?? t; return enums.has(a) ? a : null; };
const isFlags32 = (t) => flags32.has(t) || flags32.has(typedefAlias.get(t));
const isFlags64 = (t) => flags64.has(t) || flags64.has(typedefAlias.get(t));
/** TypeScript type of a scalar member/param of C type `t` (typedef name) and kind `k`, as input (`dir` 'in') or output. */
function tsScalar(t, k, dir) {
  const base = strip(t);
  if (nonDispatchable.has(base)) return dir === 'in' ? `${base} | null` : base;
  if (dispatchable.has(base)) return dir === 'in' ? `${base} | null` : base;
  if (base === 'VkBool32') return dir === 'in' ? 'VkBool' : 'number';
  if (enumOf(base)) return dir === 'in' ? enumOf(base) : enumOf(base);
  if (isFlags64(base)) return dir === 'in' ? 'bigint | number' : 'bigint';
  if (isFlags32(base)) return 'number';
  if (k === 'u64' || k === 'i64') return dir === 'in' ? 'bigint | number' : 'bigint';
  if (k === 'ptr') return 'Ptr';
  return 'number';
}
/** Input type of a pointer member/param: what the marshaller accepts besides an address. */
function tsPointerIn(f, ctypeNamed) {
  const named = ctypeNamed.replace(/\bconst\b/g, '').replace(/\s+/g, '');
  const elemNamed = named.replace(/\*$/, '');
  if (!f.konst || /VkAllocationCallbacks/.test(named)) return 'Ptr | null';
  if (f.name === 'pNext') return 'PNext';
  switch (f.elem) {
    case 'cstr': return 'string | Ptr | null';
    case 'cstr*': return 'readonly string[] | Ptr | null';
    case 'void': return 'ArrayBufferView | ArrayBuffer | Ptr | null';
    case 'ptr': {
      const h = elemNamed.replace(/\*$/, '');
      return dispatchable.has(h) ? `readonly ${h}[] | Ptr | null` : 'readonly Ptr[] | Ptr | null';
    }
    case 'u64': case 'i64': {
      return nonDispatchable.has(elemNamed) ? `readonly ${elemNamed}[] | Ptr | null` : 'ArrayLike<bigint | number> | Ptr | null';
    }
    case 'u8': case 'i8': case 'u16': case 'i16': case 'u32': case 'i32': case 'f32': case 'f64': {
      const e = enumOf(elemNamed);
      return e ? `readonly ${e}[] | ArrayLike<number> | Ptr | null` : 'ArrayLike<number> | Ptr | null';
    }
    default:
      if (layouts.has(f.elem)) { const nm = structAliases.get(elemNamed) ? elemNamed : f.elem; return f.len ? `readonly ${nm}[] | ${nm} | Ptr | null` : `${nm} | Ptr | null`; }
      return 'Ptr | null';
  }
}

// ---- src/vk/layout.js --------------------------------------------------------------------------------------------------
// STRUCTS: name -> [size, align, sType, union, fields]; a field: [name, offset, kind, count, elem, len, const, bits]
//   kind: u8 i8 u16 i16 u32 i32 f32 f64 u64 i64 ptr, or a record name; count: array length (0: not an array);
//   elem (ptr): cstr, cstr*, void, ptr, a scalar kind or a record name; len: the member that counts it (or name*4);
//   const: 1 for a const pointer (an input), bits: [bitOffset, width] of a bit-field
// HANDLES: which typedefs are handles (1 dispatchable: a 32-bit address; 2 non-dispatchable: 64-bit)
// COMMANDS: name -> [ret, params]; a param: [name, kind, elem, len, const, type]
const rows = [];
for (const L of [...layouts.values()].sort((a, b) => a.name.localeCompare(b.name))) {
  const fs = L.fields.map((f) => {
    const row = [f.name, f.offset, f.kind, f.count];
    if (f.kind === 'ptr' || f.bits) row.push(f.elem ?? 0, f.len ?? 0, f.konst ? 1 : 0);
    if (f.bits) row.push(f.bits);
    return row;
  });
  rows.push(`${JSON.stringify(L.name)}:[${L.size},${L.align},${L.sType},${L.union ? 1 : 0},${JSON.stringify(fs)}]`);
}
const handleTypeName = (t) => strip(t).replace(/\*/g, '').trim();
function paramInfo(cmd, p) {
  const ct = p.type;
  const ptr = ct.includes('*');
  const base = handleTypeName(ct);
  let kind, elem = 0;
  if (ptr) {
    kind = 'ptr';
    const inner = ct.replace(/\*\s*$/, '').trim();       // drop one level
    const ib = strip(inner).replace(/\s/g, '');
    if (inner.includes('*')) elem = /^(const )?char\*( ?const)?$/.test(inner.replace(/\s+/g, ' ').trim()) || /char\*/.test(ib) ? 'cstr*' : 'ptr';
    else if (ib === 'char') elem = 'cstr';
    else if (ib === 'void') elem = 'void';
    else if (layouts.has(ib) || structAliases.has(ib)) elem = structAliases.get(ib) ?? ib;
    else if (nonDispatchable.has(ib)) elem = 'u64';
    else if (dispatchable.has(ib)) elem = 'ptr';
    else if (ib === 'float') elem = 'f32';
    else if (ib === 'uint64_t' || ib === 'VkDeviceSize' || ib === 'VkDeviceAddress' || isFlags64(ib)) elem = 'u64';
    else if (ib === 'int32_t' || enumOf(ib)) elem = 'i32';
    else if (ib === 'uint8_t') elem = 'u8';
    else if (ib === 'size_t' || ib === 'uint32_t' || ib === 'VkBool32' || isFlags32(ib) || ib === 'VkSampleMask') elem = 'u32';
    else elem = 'void';
  } else if (nonDispatchable.has(base) || base === 'uint64_t' || base === 'VkDeviceSize' || base === 'VkDeviceAddress' || base === 'int64_t' || isFlags64(base)) kind = 'u64';
  else if (base === 'float') kind = 'f32';
  else if (dispatchable.has(base)) kind = 'ptr';
  else if (base === 'int32_t' || enumOf(base)) kind = 'i32';
  else kind = 'u32';
  const konst = /^const\b/.test(ct.trim()) ? 1 : 0;
  return { name: p.name, kind, elem, len: simpleLen(xmlCommands.get(cmd.name)?.get(p.name)), konst, type: ct };
}
const commandRows = [];
const cmdInfo = new Map();
for (const c of commands.sort((a, b) => a.name.localeCompare(b.name))) {
  const ps = c.params.map((p) => paramInfo(c, p));
  cmdInfo.set(c.name, { ...c, ps });
  commandRows.push(`${JSON.stringify(c.name)}:[${JSON.stringify(c.ret)},${JSON.stringify(ps.map((p) => [p.name, p.kind, p.elem, p.len ?? 0, p.konst]))}]`);
}
const resultNames = new Map();
for (const [n, v] of enums.get('VkResult')) if (!resultNames.has(v)) resultNames.set(v, n);   // the first (core) name
const results = [...resultNames].map(([v, n]) => `"${v}":${JSON.stringify(n)}`);
const handleRows = [...dispatchable].sort().map((h) => `${h}:1`).concat([...nonDispatchable].sort().map((h) => `${h}:2`));
writeFileSync(join(out, 'layout.js'), `// @generated by scripts/gen-vk.mjs from vulkan_core.h ${headerVersion} (clang --target=wasm32). Do not edit.
// The format is described in scripts/gen-vk.mjs.
export const HEADER_VERSION = ${headerVersion};
export const STRUCTS = {
${rows.join(',\n')}
};
export const ALIASES = ${JSON.stringify(Object.fromEntries([...structAliases].sort()))};
export const HANDLES = {${handleRows.join(',')}};
export const COMMANDS = {
${commandRows.join(',\n')}
};
export const RESULTS = {${results.join(',')}};
`);

// ---- src/vk/constants.{js,d.ts} ----------------------------------------------------------------------------------------
const lit = (v) => (typeof v === 'bigint' ? `${v}n` : typeof v === 'string' ? JSON.stringify(v) : String(v));
const constNames = [...constValues.keys()].filter((n) => !/^VK_HEADER_VERSION$/.test(n) || true).sort();
const cjs = [], cdts = [];
for (const n of constNames) {
  const v = constValues.get(n);
  cjs.push(`export const ${n} = ${lit(v)};`);
  const t = constType.get(n);
  const tsLit = typeof v === 'number' && !Number.isInteger(v) ? 'number' : lit(v);
  cdts.push(`export declare const ${n}: ${tsLit};${t ? ` // ${t}` : ''}`);
}
writeFileSync(join(out, 'constants.js'), `// @generated by scripts/gen-vk.mjs from vulkan_core.h ${headerVersion}. Do not edit.\n// Every enumerant, 64-bit flag bit (a bigint) and constant #define of the header.\nexport const VK_NULL_HANDLE = 0n;\n${cjs.join('\n')}\n`);
writeFileSync(join(out, 'constants.d.ts'), `// @generated by scripts/gen-vk.mjs from vulkan_core.h ${headerVersion}. Do not edit.\n/** The null non-dispatchable handle (a dispatchable null handle is 0). */\nexport declare const VK_NULL_HANDLE: 0n;\n${cdts.join('\n')}\n`);

// ---- src/vk/types.d.ts -------------------------------------------------------------------------------------------------
const d = [];
d.push(`// @generated by scripts/gen-vk.mjs from vulkan_core.h ${headerVersion}. Do not edit.
// Types of the typed Vulkan layer (createVk, @worldeditaxe/twilight-web/vulkan).

/** An address in the module's linear memory (a C pointer on wasm32). */
export type Ptr = number;
/** A VkBool32 as input: true / false or 1 / 0. */
export type VkBool = boolean | number;
declare const vkHandle: unique symbol;
/** A dispatchable handle (VkInstance, VkDevice, VkQueue, VkCommandBuffer ...): a 32-bit address, branded by type. */
export type DispatchableHandle<T extends string> = number & { readonly [vkHandle]: T };
/** A non-dispatchable handle (VkBuffer, VkImage, VkPipeline ...): 64 bits, a bigint, branded by type. */
export type NonDispatchableHandle<T extends string> = bigint & { readonly [vkHandle]: T };
/** A structure for a pNext chain: an object with its sType (any extending structure's input fields), or an address. */
export interface ChainedStruct { readonly sType: VkStructureType; readonly [field: string]: unknown }
/** pNext: one chained structure, several (linked in order), an address, or nothing. */
export type PNext = ChainedStruct | readonly ChainedStruct[] | Ptr | null;
`);
for (const h of [...dispatchable].sort()) d.push(`export type ${h} = DispatchableHandle<'${h}'>;`);
for (const h of [...nonDispatchable].sort()) d.push(`export type ${h} = NonDispatchableHandle<'${h}'>;`);
d.push('');
for (const [name, list] of [...enums].sort((a, b) => a[0].localeCompare(b[0]))) {
  const vals = [...new Set(list.map(([, v]) => v))].sort((a, b) => a - b);
  d.push(`export type ${name} = ${vals.length ? vals.join(' | ') : 'number'};`);
}
for (const f of [...flags32].sort()) d.push(`export type ${f} = number;`);
for (const f of [...flags64].sort()) d.push(`export type ${f} = bigint;`);
for (const [alias, target] of [...typedefAlias].sort()) {
  if (layouts.has(target)) d.push(`export type ${alias} = ${target};`);
  else if (enums.has(target) || flags32.has(target) || flags64.has(target)) d.push(`export type ${alias} = ${target};`);
}
d.push('export type VkFlags = number;\nexport type VkFlags64 = bigint;\nexport type VkDeviceSize = bigint;\nexport type VkDeviceAddress = bigint;\nexport type VkSampleMask = number;\nexport type VkBool32 = number;\n');

/** Struct members as TypeScript, input or output. */
function memberTs(f, dir, L) {
  const ct = f.ctype;
  if (f.kind === 'ptr') return dir === 'in' ? tsPointerIn(f, ct) : 'Ptr';
  const elemTs = layouts.has(f.kind) ? (dir === 'in' ? (layouts.get(f.kind).union ? `${f.kind} | ArrayLike<number>` : f.kind) : `VkOut<'${f.kind}'>`) : tsScalar(ct, f.kind, dir);
  if (f.count) {
    if (strip(ct) === 'char') return 'string';
    if (layouts.has(f.kind)) return dir === 'in' ? `readonly ${f.kind}[]` : `${elemTs}[]`;
    if (f.kind === 'u64' || f.kind === 'i64') return dir === 'in' ? 'ArrayLike<bigint | number>' : `${elemTs.replace(' | null', '')}[]`;
    return dir === 'in' ? 'ArrayLike<number>' : `${elemTs.replace(' | null', '')}[]`;
  }
  return elemTs;
}
const isUnionArrayFriendly = (L) => L.union;
const structNames = [...layouts.keys()].sort();
const VK = structNames.filter((n) => n.startsWith('Vk'));
for (const name of structNames) {
  const L = layouts.get(name);
  const doc = `/** ${name}${L.union ? ' (a union: give one member, or an array for the first one)' : ''}: ${L.size} bytes${L.sType >= 0 ? `, sType ${L.sType} (filled in)` : ''}. */`;
  d.push(doc);
  const body = L.fields.filter((f) => !(f.name === 'sType' && L.sType >= 0)).map((f) => `  ${f.name}?: ${memberTs(f, 'in', L)};`);
  if (L.sType >= 0) body.unshift(`  sType?: VkStructureType;`);
  d.push(`export interface ${name} {\n${body.join('\n')}\n}`);
}
d.push(`/** Every structure's input type by name. */\nexport interface VkStructs {\n${structNames.map((n) => `  ${n}: ${L(n)};`).join('\n')}\n${[...structAliases].sort().map(([a, t]) => `  ${a}: ${t};`).join('\n')}\n}`);
function L(n) { return layouts.get(n).union ? `${n} | ArrayLike<number>` : n; }
// unions also take an array (written to the first member): widen the nested member types
// Decoded shapes only for what can come back: returnedonly structures, those commands write, and what they nest.
const outNames = new Set();
const addOut = (n) => {
  if (outNames.has(n) || !layouts.has(n)) return;
  outNames.add(n);
  for (const f of layouts.get(n).fields) if (layouts.has(f.kind)) addOut(f.kind);
};
for (const [n, x] of xmlStructs) if (x.returnedonly) addOut(n);
for (const c of cmdInfo.values()) for (const p of c.ps) if (p.kind === 'ptr' && !p.konst && layouts.has(p.elem)) addOut(p.elem);
d.push(`/** Decoded structures (vk.read, get/enumerate results), by name. */\nexport interface VkStructsOut {`);
for (const name of structNames.filter((n) => outNames.has(n))) {
  const Lr = layouts.get(name);
  d.push(`  ${name}: { ${Lr.fields.map((f) => `${f.name}: ${memberTs(f, 'out', Lr)}`).join('; ')} };`);
}
for (const [a, t] of [...structAliases].sort()) if (outNames.has(t)) d.push(`  ${a}: VkStructsOut['${t}'];`);
d.push(`}\nexport type VkOut<K extends keyof VkStructsOut> = VkStructsOut[K];\nexport type VkStructName = keyof VkStructs;\n`);

// Commands: the C signatures. Pointer parameters take an address, or (inputs) the data as JS values, or (outputs) a
// vk.out() box that receives the value after the call.
const isRecording = (n) => n.startsWith('vkCmd');
const isOutParam = (p) => p.kind === 'ptr' && !p.konst && p.type.includes('*');
function outTs(p) {
  const e = p.elem;
  const named = handleTypeName(p.type);
  if (layouts.has(e)) return `VkOut<'${e}'>`;
  if (nonDispatchable.has(named) || dispatchable.has(named)) return named;
  if (e === 'u64' || e === 'i64') return 'bigint';
  if (e === 'ptr' || e === 'void') return 'Ptr';
  if (enumOf(named)) return enumOf(named);
  return 'number';
}
function paramTs(c, p, lenOf) {
  if (p.kind === 'ptr' && !p.type.includes('*')) return `${handleTypeName(p.type)}`;   // dispatchable handle
  if (p.kind !== 'ptr') {
    const t = tsScalar(p.type, p.kind, 'in');
    return lenOf.has(p.name) ? `${t} | null` : t;
  }
  if (isOutParam(p)) {
    // `void *pData` (sized in bytes) stays an address; `void **ppData` returns one.
    if (p.elem === 'void' && !/\*\s*\*/.test(p.type)) return 'Ptr | null';
    const t = outTs(p);
    return `VkOutBox<${p.len ? `${t}[]` : t}> | Ptr | null`;
  }
  const f = { name: p.name, konst: !!p.konst, elem: p.elem, len: p.len };
  return tsPointerIn(f, p.type);
}
function retTs(c) {
  const r = c.ret.trim();
  if (r === 'void') return 'void';
  if (r === 'VkResult') return 'VkResult';
  return tsScalar(r, r === 'uint64_t' || r === 'VkDeviceAddress' || r === 'VkDeviceSize' ? 'u64' : r.includes('*') || r.startsWith('PFN_') ? 'ptr' : 'u32', 'out');
}
const RESERVED = new Set(['break', 'case', 'catch', 'class', 'const', 'continue', 'debugger', 'default', 'delete', 'do', 'else', 'enum', 'export', 'extends', 'false', 'finally', 'for', 'function', 'if', 'import', 'in', 'instanceof', 'new', 'null', 'return', 'super', 'switch', 'this', 'throw', 'true', 'try', 'typeof', 'var', 'void', 'while', 'with']);
const pname = (n) => (RESERVED.has(n) ? `${n}_` : n);
const lenSet = (ps) => new Set(ps.map((p) => p.len).filter((l) => l && /^\w+$/.test(l)));
d.push(`/** An output parameter: pass vk.out() where C passes &variable; after the call, .value holds what the command wrote
 *  (an array for a counted output, sized from its count parameter as it was before the call). A box given an initial
 *  value (vk.out(n)) passes it in: the in/out counts of the two-call enumerations. */
export interface VkOutBox<T> { value: T }`);
d.push('/** Every command of vulkan_core.h with its C name and parameters. Pointer parameters take an address (as in C) or JS\n *  values: objects for structures, arrays, strings, and vk.out() boxes for outputs; a count parameter given as null is the\n *  length of the array it counts. vkCmd* record synchronously; every other command returns a Promise of its C result\n *  (the VkResult as a number: vk.check(result) throws a VkError for an error code). */');
d.push('export interface VkCommands {');
for (const c of cmdInfo.values()) {
  const lens = lenSet(c.ps);
  const ps = c.ps.map((p) => `${pname(p.name)}: ${paramTs(c, p, lens)}`);
  const r = retTs(c);
  d.push(`  ${c.name}(${ps.join(', ')}): ${isRecording(c.name) ? r : `Promise<${r}>`};`);
}
d.push('}\n');
writeFileSync(join(out, 'types.d.ts'), d.join('\n') + '\n');

const size = (f) => (readFileSync(join(out, f)).length / 1024).toFixed(0);
console.log(`vulkan_core.h ${headerVersion}: ${layouts.size} records (${VK.length} Vk), ${structAliases.size} aliases, ${commands.length} commands, ${constValues.size} constants; layout.js ${size('layout.js')} KiB, constants.js ${size('constants.js')} KiB, types.d.ts ${size('types.d.ts')} KiB`);
