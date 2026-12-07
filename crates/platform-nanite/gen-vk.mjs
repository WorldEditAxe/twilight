#!/usr/bin/env node
// Generates the Vulkan side of platform-nanite: how a guest's Vulkan calls are converted to Twilight's (wasm32) and back.
//
//   node gen-vk.mjs      (from this directory; then python3 gen.py)
//
// A guest of a 64-bit architecture lays its structures out with 8-byte pointers, size_t and dispatchable handles; this module (wasm32)
// with 4-byte ones. For every structure of vk.xml (the vulkan API, as crates/vk-types reads it) both layouts are computed, and a
// structure that differs gets a table of its fields and how each is converted (src/gen/vk_structs.rs, read by src/vulkan.rs): copied,
// narrowed or widened (size_t, unsigned long, dispatchable handles), recursed into (nested structures, pNext chains by sType, arrays
// of structures behind pointers with their count member), or translated (a pointer to data of the same layout either side: strings,
// scalars, plain structures). A structure with no pointer, size_t or dispatchable handle at any depth is the same either side: its
// pointers are only translated. A 32-bit guest of wasm32's layout (arm, riscv32) passes through the same tables with its own word.
//
// Every command vk-api exports (crates/vk-api/src/gen/entry.rs) gets `nb_<name>` (src/gen/vk_cmds.rs), which converts its arguments
// in, calls vk-api and converts what it wrote back, and a signature line for nanite (src/gen/vk_sigs.txt: arguments as the guest's raw
// words; pointers and dispatchable handles 'l', 64-bit values 'j'). Not converted (the command is left out, listed in
// src/gen/vk_omitted.txt): pointers to pointers other than `void **` and string arrays, function pointers the implementation would call
// (allocation callbacks are dropped: the implementation allocates as without them).
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadRegistry, structFields } from '../vk-types/tools/registry.mjs';
import { parseXml, kids, kid } from '../vk-types/tools/xml.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const XML = join(HERE, '../vk-types/vk.xml');
const ENTRY = join(HERE, '../vk-api/src/gen/entry.rs');
const OUT = join(HERE, 'src/gen');
mkdirSync(OUT, { recursive: true });

const reg = loadRegistry(XML);
// the len attributes, which the registry model does not keep: "Struct.member" / "command.param" -> len
const lens = new Map();
{
  const root = kid(parseXml(readFileSync(XML, 'utf8')), 'registry');
  const ok = (a) => a === undefined || a.split(',').includes('vulkan');
  const nameOf = (n) => { const x = kid(n, 'name'); return x ? x.children.join('').trim() : null; };
  for (const t of kids(kid(root, 'types'), 'type')) {
    if (!ok(t.attrs.api) || (t.attrs.category !== 'struct' && t.attrs.category !== 'union')) continue;
    for (const m of kids(t, 'member')) if (ok(m.attrs.api) && m.attrs.len) lens.set(`${t.attrs.name}.${nameOf(m)}`, m.attrs.altlen && m.attrs.len.startsWith('latexmath') ? m.attrs.altlen : m.attrs.len);
  }
  for (const c of kids(kid(root, 'commands'), 'command')) {
    if (!ok(c.attrs.api) || c.attrs.alias) continue;
    const name = nameOf(kid(c, 'proto'));
    for (const p of kids(c, 'param')) if (ok(p.attrs.api) && p.attrs.len) lens.set(`${name}.${nameOf(p)}`, p.attrs.len);
  }
}

const canon = (n) => reg.canon(n);
const constVal = (s) => {
  if (/^\d+$/.test(s)) return Number(s);
  const c = reg.constants.find((x) => x.name === s);
  if (!c) throw new Error(`no constant ${s}`);
  return Number(c.value);
};
const PRIM = { char: 1, float: 4, double: 8, int: 4, int8_t: 1, uint8_t: 1, int16_t: 2, uint16_t: 2, int32_t: 4, uint32_t: 4, int64_t: 8, uint64_t: 8 };

// What a value type is: { kind: 'scalar', size } | 'word' (size_t, unsigned long) | 'ptr' (void * values, function pointers) |
// 'disp' | 'struct' (name) | 'opaque'
function valueKind(name) {
  for (let i = 0; i < 16; i++) {
    if (name in PRIM) return { kind: 'scalar', size: PRIM[name] };
    if (name === 'size_t') return { kind: 'word' };
    const t = reg.types.get(name);
    if (!t) throw new Error(`unknown type ${name}`);
    switch (t.kind) {
      case 'alias': name = t.target; continue;
      case 'base': if (t.decl?.ptrs?.length) return { kind: 'ptr' }; name = t.target; continue;
      case 'bitmask': name = t.under; continue;
      case 'enum': return { kind: 'scalar', size: reg.enumTypes.get(name)?.bitwidth === 64 ? 8 : 4 };
      case 'handle': return t.dispatchable ? { kind: 'disp' } : { kind: 'scalar', size: 8 };
      case 'funcptr': return { kind: 'pfn' };
      case 'struct': case 'union': return { kind: 'struct', name };
      case 'external':
        if (t.opaque) return { kind: 'opaque' };
        if (t.rust === 'c_ulong') return { kind: 'word' };
        if (/^\*/.test(t.rust)) return { kind: 'ptr' };
        if (/^[ui](8|16|32|64)$/.test(t.rust)) return { kind: 'scalar', size: Number(t.rust.slice(1)) / 8 };
        if (t.rust === 'c_int') return { kind: 'scalar', size: 4 };
        throw new Error(`external ${name}: ${t.rust}`);
      default: throw new Error(`type ${name}: ${t.kind}`);
    }
  }
  throw new Error(`alias loop ${name}`);
}

// ---- layouts ----
const layouts = new Map(); // struct name -> { g: {size, align}, w: {size, align}, fields: [...], plain, union }
function sizeOf(vk, model) {
  // model: 'g' (LP64 guest) or 'w' (wasm32)
  const P = model === 'g' ? 8 : 4;
  switch (vk.kind) {
    case 'scalar': return [vk.size, vk.size];
    case 'word': case 'ptr': case 'disp': case 'pfn': return [P, P];
    case 'struct': { const l = layout(vk.name); return [l[model].size, l[model].align]; }
    default: throw new Error(`no size for ${vk.kind}`);
  }
}
function layout(name) {
  name = canon(name);
  if (layouts.has(name)) return layouts.get(name);
  const t = reg.types.get(name);
  if (!t || (t.kind !== 'struct' && t.kind !== 'union')) throw new Error(`not a struct: ${name}`);
  if (reg.skippedTypes?.has(name)) throw new Error(`skipped: ${name}`);
  const L = { name, union: t.kind === 'union', fields: [], g: { size: 0, align: 1 }, w: { size: 0, align: 1 }, plain: true, stype: null };
  layouts.set(name, L);
  const fields = structFields(reg, t);
  const byName = new Map(t.members.map((m) => [m.name, m]));
  for (const f of fields) {
    const m = byName.get(f.cnames[0]);
    const count = m.dims.reduce((a, d) => a * constVal(d), 1);
    let vk;
    if (m.ptrs.length) vk = { kind: 'pointer' };
    else vk = valueKind(m.type);
    const item = { name: f.name, m, count, vk };
    const sz = (model) => {
      if (vk.kind === 'pointer') return model === 'g' ? [8, 8] : [4, 4];
      if (f.widths) { const s = valueKind(m.type).size; return [s, s]; }
      return sizeOf(vk, model);
    };
    for (const model of ['g', 'w']) {
      const [s, a] = sz(model), lay = L[model];
      if (L.union) { item[model] = 0; lay.size = Math.max(lay.size, s * count); }
      else { const off = Math.ceil(lay.size / a) * a; item[model] = off; lay.size = off + s * count; }
      lay.align = Math.max(lay.align, a);
      item[model + 'size'] = s;
    }
    if (m.name === 'sType' && m.values) L.stype = m.values;
    L.fields.push(item);
  }
  for (const model of ['g', 'w']) L[model].size = Math.ceil(L[model].size / L[model].align) * L[model].align;
  // plain: the same either side, with nothing to convert at any depth
  L.plain = L.fields.every((f) => f.vk.kind === 'scalar' || (f.vk.kind === 'struct' && layout(f.vk.name).plain)) && L.g.size === L.w.size;
  // a union of different layouts (a pointer in it): its bytes are copied as the guest's first wasm-size bytes
  return L;
}
for (const name of reg.typeOrder) {
  const t = reg.types.get(name);
  if ((t.kind === 'struct' || t.kind === 'union') && !reg.skippedTypes?.has(name)) {
    try { layout(name); } catch (e) { /* types of other platforms */ }
  }
}
const stypeValue = (sname) => {
  const e = reg.enumTypes.get('VkStructureType').entries;
  let n = sname;
  for (let i = 0; i < 8; i++) { const x = e.find((y) => y.name === n); if (!x) return null; if (x.value !== null) return Number(x.value); n = x.alias; }
  return null;
};

// ---- field tables ----
// kinds (src/vulkan.rs): 0 COPY n bytes, 1 WORD, 2 DISP, 3 PFN (zeroed), 4 NEST s (count), 5 PTR_RAW, 6 PTR_STRUCT s (len),
// 7 PTR_DISP (len), 8 PTR_STRS (len), 9 PNEXT, 10 PTR_ZERO (not converted: NULL), 11 UNION (copy wasm-size bytes)
const order = [];   // struct names with a table, in index order
const index = new Map();
const omitted = [];
function sidx(name) {
  name = canon(name);
  if (index.has(name)) return index.get(name);
  const i = order.length;
  index.set(name, i);
  order.push(name);
  return i;
}
function memberLen(L, m) {
  const len = lens.get(`${L.name}.${m.name}`);
  if (!len) return -1;
  const first = len.split(',')[0];
  if (first === 'null-terminated' || first.startsWith('latexmath')) return -1;
  const f = L.fields.find((x) => x.name === first);
  // the count member: its guest offset and size (4 or 8), as (offset << 4) | size
  return f ? (f.g << 4) | f.gsize : -1;
}
function fieldRows(L) {
  const rows = [];
  for (const f of L.fields) {
    const m = f.m, base = { g: f.g, w: f.w, gs: f.gsize, ws: f.wsize };
    if (L.union && !L.plain) { rows.push({ ...base, k: 11, n: L.w.size }); break; }
    if (m.name === 'pNext') { rows.push({ ...base, k: 9 }); continue; }
    if (f.vk.kind === 'pointer') {
      const len = memberLen(L, m);
      if (m.ptrs.length === 2) {
        if (m.type === 'char') { rows.push({ ...base, k: 8, len }); continue; }
        rows.push({ ...base, k: 10 }); continue;
      }
      if (m.type === 'void' || m.type === 'char') { rows.push({ ...base, k: 5 }); continue; }
      let pv;
      try { pv = valueKind(m.type); } catch { rows.push({ ...base, k: 10 }); continue; }
      if (pv.kind === 'scalar' || pv.kind === 'opaque') { rows.push({ ...base, k: 5 }); continue; }
      if (pv.kind === 'disp') { rows.push({ ...base, k: 7, len }); continue; }
      if (pv.kind === 'word') { rows.push({ ...base, k: 10 }); continue; }
      if (pv.kind === 'struct') {
        let pl; try { pl = layout(pv.name); } catch { rows.push({ ...base, k: 10 }); continue; }
        if (pl.plain) rows.push({ ...base, k: 5 }); else rows.push({ ...base, k: 6, s: sidx(pv.name), len });
        continue;
      }
      rows.push({ ...base, k: 10 }); continue;
    }
    switch (f.vk.kind) {
      case 'scalar': rows.push({ ...base, k: 0, n: f.gsize * f.count }); break;
      case 'word': rows.push({ ...base, k: 1, count: f.count }); break;
      case 'disp': rows.push({ ...base, k: 2, count: f.count }); break;
      case 'ptr': rows.push({ ...base, k: 3, count: f.count }); break;
      // a callback: a do-nothing function of its type where one must be given (s: which, src/vulkan.rs NOOP), else NULL
      case 'pfn': rows.push({ ...base, k: 3, count: f.count, s: { PFN_vkDebugReportCallbackEXT: 1, PFN_vkDebugUtilsMessengerCallbackEXT: 2, PFN_vkDeviceMemoryReportCallbackEXT: 3 }[canon(m.type)] ?? 0 }); break;
      case 'struct': {
        const nl = layout(f.vk.name);
        if (nl.plain) rows.push({ ...base, k: 0, n: nl.g.size * f.count });
        else rows.push({ ...base, k: 4, s: sidx(f.vk.name), count: f.count });
        break;
      }
      default: throw new Error(`${L.name}.${m.name}: ${f.vk.kind}`);
    }
  }
  // consecutive copies of adjacent bytes at the same offsets either side merge
  const out = [];
  for (const r of rows) {
    const p = out[out.length - 1];
    if (p && p.k === 0 && r.k === 0 && p.g + p.n === r.g && p.w + p.n === r.w && p.g - p.w === r.g - r.w) { p.n += r.n; continue; }
    out.push(r);
  }
  return out;
}

// ---- commands ----
const entry = readFileSync(ENTRY, 'utf8');
const exported = [...entry.matchAll(/pub unsafe extern "system" fn (vk\w+)\(([^)]*)\)\s*(?:->\s*([^{]+))?\{/g)].map((m) => ({ name: m[1], rust: m[2], ret: m[3]?.trim() ?? null }));
const SPECIAL = new Set(['vkGetInstanceProcAddr', 'vkGetDeviceProcAddr']);
const cmdOut = [];
const sigs = [];
function command(e) {
  let c = reg.commands.get(e.name);
  if (!c) return `${e.name}: not in vk.xml`;
  const lenOwner = c.alias ? canon2(c.alias) : e.name;
  while (c && c.alias) c = reg.commands.get(c.alias);
  if (!c || !c.params) return `${e.name}: no parameters`;
  if (reg.skippedCommands?.has(c.name)) return `${e.name}: skipped by vk-types`;
  const ps = c.params;
  const args = [], sig = [], pre = [], call = [], post = [];
  for (let i = 0; i < ps.length; i++) {
    const p = ps[i], a = `a${i}`;
    if (p.ptrs.length === 0 && !p.dims.length) {
      const v = valueKind(p.type);
      if (v.kind === 'scalar' && v.size === 8) { args.push(`${a}: u64`); sig.push('j'); call.push(`t8(${a})`); }
      else if (v.kind === 'scalar' && p.type === 'float') { args.push(`${a}: f32`); sig.push('f'); call.push(a); }
      else if (v.kind === 'scalar') { args.push(`${a}: u32`); sig.push('i'); call.push(`t4(${a})`); }
      else if (v.kind === 'disp' || v.kind === 'word' || v.kind === 'ptr') { args.push(`${a}: u32`); sig.push('l'); call.push(`t4(${a})`); }
      else if (v.kind === 'struct') {
        // a structure by value (none take pointers): its bytes, as wasm32 passes it (by reference, as a pointer)
        return `${e.name}: structure by value ${p.type}`;
      } else return `${e.name}: parameter kind ${v.kind}`;
      continue;
    }
    args.push(`${a}: u32`); sig.push('l');
    const len = lens.get(`${lenOwner}.${p.name}`) ?? lens.get(`${c.name}.${p.name}`);
    // the count of an array parameter, as Rust (evaluated before the call; `after` after it)
    const count = (after = false) => {
      if (!len) return '1';
      const first = len.split(',')[0];
      if (first === 'null-terminated' || first.startsWith('latexmath')) return '1';
      if (first.includes('->')) {
        const [pn, mn] = first.split('->');
        const k = ps.findIndex((q) => q.name === pn);
        const L = layout(ps[k].type), f = L.fields.find((x) => x.name === mn);
        return `Frame::count(a${k}, ${f.g}, ${f.gsize})`;
      }
      const k = ps.findIndex((q) => q.name === first);
      if (k < 0) return '1';
      if (ps[k].ptrs.length) return `Frame::count(a${k}, 0, ${valueKind(ps[k].type).kind === 'word' ? 8 : 4})`;
      return `(a${k} as usize)`;
    };
    if (p.ptrs.length === 2) {
      if (p.type === 'void' && !p.ptrs[0].constAfter && !p.baseConst) { pre.push(`let p${i} = f.out_pointer(${a});`); call.push(`t4(p${i})`); continue; }
      if (p.type === 'char') { pre.push(`let p${i} = f.strings(${a}, ${count()});`); call.push(`t4(p${i})`); continue; }
      return `${e.name}: pointer to pointer ${p.name}`;
    }
    const isConst = p.baseConst;
    if (p.type === 'VkAllocationCallbacks') { call.push('t4(0u32)'); continue; }
    if (p.type === 'void' || p.type === 'char' || p.dims.length) { call.push(`t4(f.raw(${a}))`); continue; }
    const v = valueKind(p.type);
    if (v.kind === 'scalar' || v.kind === 'opaque') { call.push(`t4(f.raw(${a}))`); continue; }
    if (v.kind === 'word') { pre.push(`let p${i} = f.words(${a}, 1, ${isConst ? 'false' : 'true'});`); call.push(`t4(p${i})`); continue; }
    if (v.kind === 'disp') {
      pre.push(isConst ? `let p${i} = f.disp_in(${a}, ${count()});` : `let p${i} = f.disp_out(${a}, ${count()});`);
      call.push(`t4(p${i})`); continue;
    }
    if (v.kind === 'struct') {
      let L; try { L = layout(p.type); } catch (err) { return `${e.name}: ${err.message}`; }
      if (L.plain) { call.push(`t4(f.raw(${a}))`); continue; }
      pre.push(`let p${i} = f.structs(${a}, ${sidx(p.type)}, ${count()}, ${isConst ? 'false' : 'true'});`);
      call.push(`t4(p${i})`); continue;
    }
    return `${e.name}: parameter ${p.name} of kind ${v.kind}`;
  }
  // the result
  let ret = 'v', rty = '', wrapRet = (x) => `${x};`;
  if (c.ret.type !== 'void' || c.ret.ptrs.length) {
    if (c.ret.ptrs.length) return `${e.name}: returns a pointer`;
    const v = valueKind(c.ret.type);
    if (v.kind === 'scalar' && v.size === 8) { ret = 'j'; rty = ' -> u64'; wrapRet = (x) => `let r: u64 = t8r(${x});`; }
    else if (v.kind === 'scalar') { ret = 'i'; rty = ' -> u32'; wrapRet = (x) => `let r: u32 = t4r(${x});`; }
    else return `${e.name}: result ${c.ret.type}`;
  }
  const body = [
    `#[no_mangle]`,
    `pub unsafe extern "C" fn nb_${e.name}(${args.join(', ')})${rty} {`,
    `    let mut f = Frame::new();`,
    // every command but the recording ones may wait for the GPU (Twilight's js/loader.mjs: a "blocking allowed" scope)
    ...(/^vkCmd/.test(e.name) ? [] : ['    let _blocking = gpu::allow_blocking();']),
    ...pre.map((l) => `    ${l}`),
    `    ${wrapRet(`unsafe { vk::${e.name}(${call.join(', ')}) }`)}`,
    `    f.finish();`,
    ...(ret === 'v' ? [] : ['    r']),
    `}`,
  ];
  cmdOut.push(body.join('\n'));
  sigs.push(`${e.name} ${sig.join('') || 'v'}:${ret} nb_${e.name}`);
  return null;
}
function canon2(n) { let c = reg.commands.get(n); while (c && c.alias) { n = c.alias; c = reg.commands.get(n); } return n; }

for (const n of SPECIAL) sigs.push(`${n} ll:l nb_${n}`);
for (const e of exported) {
  if (SPECIAL.has(e.name)) continue;
  try { const why = command(e); if (why) omitted.push(why); } catch (err) { omitted.push(`${e.name}: ${err.message}`); }
}

// the tables of every structure reached (sidx grows while rows are made)
const tables = [];
for (let i = 0; i < order.length; i++) tables.push(fieldRows(layouts.get(order[i])));
// pNext: every structure with an sType can be in a chain
const chain = [];
for (const [name, L] of layouts) {
  if (!L.stype) continue;
  const v = stypeValue(L.stype);
  if (v === null) continue;
  chain.push([v, L.plain ? null : sidx(name), L.g.size, L.w.size, name]);
}
for (let i = tables.length; i < order.length; i++) tables.push(fieldRows(layouts.get(order[i])));
chain.sort((a, b) => a[0] - b[0]);

const rs = [];
rs.push('// @generated by gen-vk.mjs from vk.xml: do not edit.');
rs.push('// The structures whose layout differs between a 64-bit guest and wasm32, field by field (src/vulkan.rs reads them).');
rs.push('use crate::vulkan::{F, S};');
rs.push('');
rs.push(`pub static STRUCTS: [S; ${order.length}] = [`);
order.forEach((n, i) => {
  const L = layouts.get(n);
  const fs = tables[i].map((r) => `F { k: ${r.k}, g: ${r.g}, w: ${r.w}, gs: ${r.gs ?? 0}, ws: ${r.ws ?? 0}, n: ${r.n ?? r.count ?? 1}, s: ${r.s ?? 0}, len: ${r.len ?? -1} }`);
  rs.push(`    S { name: "${n}", gsize: ${L.g.size}, wsize: ${L.w.size}, walign: ${L.w.align}, f: &[${fs.join(', ')}] },`);
});
rs.push('];');
rs.push('');
rs.push('/// sType -> (structure index or u32::MAX when it is the same either side, guest size, wasm size), sorted by sType.');
rs.push(`pub static CHAIN: [(u32, u32, u32, u32); ${chain.length}] = [`);
for (const [v, s, gs, ws, n] of chain) rs.push(`    (${v >>> 0}, ${s === null ? 'u32::MAX' : s}, ${gs}, ${ws}), // ${n}`);
rs.push('];');
writeFileSync(join(OUT, 'vk_structs.rs'), rs.join('\n') + '\n');

const cs = [];
cs.push('// @generated by gen-vk.mjs from vk.xml and crates/vk-api/src/gen/entry.rs: do not edit.');
cs.push('// nanite calls these for the guest\'s Vulkan commands (sigs.txt): arguments converted in, vk-api called, results converted back.');
cs.push('#![allow(non_snake_case, unused_mut, unused_parens, unused_variables, clippy::all, clippy::undocumented_unsafe_blocks, missing_docs)]');
cs.push('use crate::vulkan::{t4, t4r, t8, t8r, Frame};');
cs.push('use vk_api::gen::entry as vk;');
cs.push('');
cs.push(cmdOut.join('\n'));
writeFileSync(join(OUT, 'vk_cmds.rs'), cs.join('\n') + '\n');
writeFileSync(join(OUT, 'vk_sigs.txt'), sigs.join('\n') + '\n');
writeFileSync(join(OUT, 'vk_omitted.txt'), omitted.join('\n') + '\n');
console.error(`${sigs.length} Vulkan commands, ${order.length} converted structures, ${chain.length} sTypes, ${omitted.length} omitted`);
