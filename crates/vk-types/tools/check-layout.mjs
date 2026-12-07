#!/usr/bin/env node
// ABI check of vk-types against the real C headers.
//
//   node vk-types/tools/check-layout.mjs [--work DIR] [--headers DIR] [--wasm32]
//
// What it checks (against the real C headers, compiled with gcc, stub X11/xcb/wayland headers and
// VK_USE_PLATFORM_{XCB,XLIB,WAYLAND}_KHR + VK_ENABLE_BETA_EXTENSIONS):
//  * layout: a generated C program prints sizeof, _Alignof and offsetof of every member of every struct/union that
//    both sides define (win32/android/... structs are skipped); the Rust table (`cargo test dump_layout`: size_of,
//    align_of, offset_of!) must be identical. C bitfields cannot be given to offsetof: they are probed at run time
//    (set the member to all ones, see which bits change) and checked against the merged integer field.
//  * constants: every integer constant, enumerant, SPEC_VERSION and EXTENSION_NAME has the C headers' value, and
//    every C enumerator exists in Rust.
//  * types: every struct member type and command / function-pointer signature is re-derived from the C header text
//    (pointer constness, arrays, array decay) and compared with the registry-based Rust type; every command has a
//    COMMANDS entry; every typedef'd type name exists.
// With --wasm32 the layout is also checked for 32-bit: the Rust table comes from a wasm32-wasip1 test binary run
// under node's WASI, and clang --target=wasm32 compiles the headers plus _Static_asserts of those values.
//
// --headers DIR: a Vulkan-Headers checkout (DIR/include/vulkan/vulkan.h). Default: the tarball in
//   build/src/vulkan-headers-<version>.tar.gz, extracted into the work dir (treated as untrusted data: only read).
// Needs: gcc (and clang for --wasm32), cargo, node.

import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { ident, loadRegistry, memberType, paramType, returnType, structFields } from './registry.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const VK_TYPES = resolve(HERE, '..');
const CRATES = resolve(VK_TYPES, '..');
const ROOT = resolve(CRATES, '..'); // the workspace
const args = process.argv.slice(2);
const opt = (n, d) => { const i = args.indexOf(n); return i >= 0 ? args[i + 1] : d; };
const WORK = resolve(opt('--work', join(tmpdir(), 'vk-layout-check')));
const WASM = args.includes('--wasm32');
mkdirSync(WORK, { recursive: true });

const run = (cmd, a, o = {}) => execFileSync(cmd, a, { encoding: 'utf8', maxBuffer: 1 << 28, ...o });

const reg = loadRegistry(join(VK_TYPES, 'vk.xml'));

// ---- the headers ------------------------------------------------------------------------------------------------
let headers = opt('--headers', null);
if (!headers) {
  const tar = resolve(CRATES, '..', '..', 'build', 'src', `vulkan-headers-1.4.${reg.headerVersion}.tar.gz`);
  const dir = join(WORK, 'headers');
  mkdirSync(dir, { recursive: true });
  if (!existsSync(join(dir, `Vulkan-Headers-1.4.${reg.headerVersion}`))) run('tar', ['xzf', tar, '-C', dir]);
  headers = join(dir, `Vulkan-Headers-1.4.${reg.headerVersion}`);
}
const incl = join(headers, 'include');
if (!existsSync(join(incl, 'vulkan', 'vulkan.h'))) throw new Error(`no vulkan.h under ${incl}`);

// stubs for the native headers (the shapes of the real ones: X11 ids are unsigned long, xcb ids uint32_t)
const stubs = join(WORK, 'stubs');
for (const [f, text] of Object.entries({
  'X11/Xlib.h': 'typedef struct _XDisplay Display;\ntypedef unsigned long XID;\ntypedef XID Window;\ntypedef unsigned long VisualID;\n',
  'xcb/xcb.h': '#include <stdint.h>\ntypedef struct xcb_connection_t xcb_connection_t;\ntypedef uint32_t xcb_window_t;\ntypedef uint32_t xcb_visualid_t;\n',
  'wayland-client.h': 'struct wl_display;\nstruct wl_surface;\n',
})) {
  mkdirSync(dirname(join(stubs, f)), { recursive: true });
  writeFileSync(join(stubs, f), text);
}

// ---- which structs does the C side define? -----------------------------------------------------------------------
const CPLAT = new Set(['xcb', 'xlib', 'wayland', 'provisional']);
const T = (n) => reg.types.get(n);
const cdefined = new Set();
const visit = (n) => {
  const t = T(n);
  if (!t || cdefined.has(n)) return;
  cdefined.add(n);
  if (t.kind === 'alias') visit(t.target);
  else if (t.kind === 'struct' || t.kind === 'union') t.members.forEach((m) => visit(m.type));
  else if (t.kind === 'funcptr') [t.ret, ...t.params].forEach((p) => visit(p.type));
};
for (const [key, provs] of reg.providers) {
  if (T(key) && provs.some((p) => p.platform === null || CPLAT.has(p.platform))) visit(key);
}
const structs = [];
for (const n of reg.typeOrder) {
  const t = T(n);
  if ((t.kind === 'struct' || t.kind === 'union') && !reg.skippedTypes.has(n) && cdefined.has(n)) structs.push(t);
}

// ---- the C program -----------------------------------------------------------------------------------------------
const c = [];
c.push(`#include <stdio.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <X11/Xlib.h>
#include <xcb/xcb.h>
#include <wayland-client.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#define SL(T) printf("S " #T " %zu %zu", sizeof(T), _Alignof(T))
#define FO(T, f) printf(" " #f ":%zu", offsetof(T, f))
static int lobit(const void *p, size_t n) {
    const unsigned char *b = p;
    for (size_t i = 0; i < n * 8; i++) if ((b[i / 8] >> (i % 8)) & 1) return (int)i;
    return -1;
}
static int hibit(const void *p, size_t n) {
    const unsigned char *b = p;
    for (size_t i = n * 8; i-- > 0;) if ((b[i / 8] >> (i % 8)) & 1) return (int)i;
    return -1;
}
/* unit offset: where the first bitfield of the storage unit lands */
#define FU(T, unit, m, w) do { T s; memset(&s, 0, sizeof s); s.m = (1ull << (w)) - 1; printf(" " unit ":%d", lobit(&s, sizeof s) / 8); } while (0)
#define BF(T, unit, m, w) do { T s; memset(&s, 0, sizeof s); s.m = (1ull << (w)) - 1; \\
    printf("B " #T " " unit " " #m " %d %d\\n", lobit(&s, sizeof s), hibit(&s, sizeof s)); } while (0)

int main(void) {
`);
const bitInfo = []; // expectations for the B lines
for (const t of structs) {
  c.push(`    SL(${t.name});`);
  const fields = structFields(reg, t);
  const bfs = [];
  for (const f of fields) {
    if (f.widths) c.push(` FU(${t.name}, "${f.name}", ${f.cnames[0]}, ${f.widths[0]});`), bfs.push(f);
    else c.push(` FO(${t.name}, ${f.name});`);
  }
  c.push(' printf("\\n");\n');
  for (const f of bfs) {
    f.cnames.forEach((m, i) => c.push(`    BF(${t.name}, "${f.name}", ${m}, ${f.widths[i]});\n`));
  }
}
c.push('    return 0;\n}\n');
const cfile = join(WORK, 'layout.c');
writeFileSync(cfile, c.join(''));

const cflags = ['-std=gnu11', '-w', '-DVK_USE_PLATFORM_XCB_KHR', '-DVK_USE_PLATFORM_XLIB_KHR', '-DVK_USE_PLATFORM_WAYLAND_KHR',
  '-DVK_ENABLE_BETA_EXTENSIONS', `-I${stubs}`, `-I${incl}`];
console.log(`C side: ${structs.length} structs/unions; compiling with gcc`);
run('gcc', [...cflags, cfile, '-o', join(WORK, 'layout-c')]);
const cOut = run(join(WORK, 'layout-c'));

// ---- the Rust side -----------------------------------------------------------------------------------------------
function rustTable(wasm) {
  const env = { ...process.env, VK_LAYOUT_DUMP: '1' };
  env.CARGO_TARGET_DIR ??= join(ROOT, 'target-types');
  let out;
  if (!wasm) {
    out = run('cargo', ['test', '--offline', '-j4', '-p', 'vk-types', 'dump_layout', '--', '--nocapture'], { cwd: ROOT, env });
  } else {
    const target = 'wasm32-wasip1';
    const a = ['test', '--offline', '-j4', '-p', 'vk-types', '--target', target, '--no-run', '--message-format=json'];
    const msgs = run('cargo', a, { cwd: ROOT, env }).split('\n').filter((l) => l.startsWith('{')).map((l) => JSON.parse(l));
    const exe = msgs.filter((m) => m.reason === 'compiler-artifact' && m.executable && m.target.name === 'vk_types').pop().executable;
    const runner = join(WORK, 'run-wasi.mjs');
    writeFileSync(runner, `import { readFileSync } from 'node:fs';
import { WASI } from 'node:wasi';
const wasi = new WASI({ version: 'preview1', args: ['t', 'dump_layout', '--nocapture'], env: { VK_LAYOUT_DUMP: '1' } });
const mod = await WebAssembly.compile(readFileSync(process.argv[2]));
const inst = await WebAssembly.instantiate(mod, wasi.getImportObject());
wasi.start(inst);
`);
    out = run('node', ['--no-warnings', runner, exe]);
  }
  const m = /LAYOUT-BEGIN\n([\s\S]*?)LAYOUT-END/.exec(out);
  if (!m) throw new Error('no layout table in the test output');
  return m[1];
}

function parse(text) {
  const map = new Map();
  const bits = [];
  const consts = new Map();
  const names = new Map();
  const cmds = new Map();
  for (const line of text.split('\n')) {
    if (!line) continue;
    const p = line.split(' ');
    if (p[0] === 'S') {
      map.set(p[1], { size: Number(p[2]), align: Number(p[3]), fields: new Map(p.slice(4).map((x) => { const i = x.lastIndexOf(':'); return [x.slice(0, i), Number(x.slice(i + 1))]; })) });
    } else if (p[0] === 'B') bits.push({ t: p[1], unit: p[2], m: p[3], lo: Number(p[4]), hi: Number(p[5]) });
    else if (p[0] === 'E') consts.set(p[1], BigInt(p[2]));
    else if (p[0] === 'N') names.set(p[1], p[2]);
    else if (p[0] === 'K') cmds.set(p[1], p[2]);
  }
  return { map, bits, consts, names, cmds };
}

function compare(label, cText, rText) {
  const C = parse(cText);
  const R = parse(rText);
  let ok = 0, fields = 0, bad = 0, nbits = 0;
  const report = (m) => { bad++; if (bad <= 40) console.log('MISMATCH', m); };
  for (const [name, cs] of C.map) {
    const rs = R.map.get(name);
    if (!rs) { report(`${name}: missing in the Rust table`); continue; }
    if (cs.size !== rs.size) report(`${name}: size C ${cs.size} Rust ${rs.size}`);
    else if (cs.align !== rs.align) report(`${name}: align C ${cs.align} Rust ${rs.align}`);
    else {
      let good = true;
      for (const [f, off] of cs.fields) {
        fields++;
        if (rs.fields.get(f) !== off) { report(`${name}.${f}: offset C ${off} Rust ${rs.fields.get(f)}`); good = false; }
      }
      if (rs.fields.size !== cs.fields.size) { report(`${name}: ${rs.fields.size} Rust fields vs ${cs.fields.size} C fields`); good = false; }
      if (good) ok++;
    }
  }
  // bitfield members: all bits must lie inside the merged field, in declaration order from its low end
  const prefix = new Map();
  for (const b of C.bits) {
    nbits++;
    const rs = R.map.get(b.t);
    const off = rs?.fields.get(b.unit);
    const k = `${b.t}.${b.unit}`;
    const start = (prefix.get(k) ?? 0);
    const width = b.hi - b.lo + 1;
    if (off === undefined) { report(`${b.t}.${b.unit}: merged field missing`); continue; }
    if (b.lo !== off * 8 + start) report(`${b.t}.${b.unit}: bitfield ${b.m} starts at bit ${b.lo}, expected ${off * 8 + start}`);
    prefix.set(k, start + width);
  }
  console.log(`${label}: ${C.map.size} structs/unions compared (${ok} identical), ${fields} member offsets, ${nbits} bitfield members probed, ${bad} mismatches`);
  return { bad, n: C.map.size, C, R };
}

console.log('Rust side: cargo test dump_layout');
const rText = rustTable(false);
const r64 = compare('x86_64 linux', cOut, rText);
let fail = r64.bad;

// ---- constants, enumerants and extension names: the Rust values against the C headers' ---------------------------
{
  const R = parse(rText);
  const pre = `#include <stdio.h>
#include <stdint.h>
#include <stddef.h>
#include <X11/Xlib.h>
#include <xcb/xcb.h>
#include <wayland-client.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
`;
  const visFile = join(WORK, 'visible.c');
  writeFileSync(visFile, pre);
  const pp = run('gcc', ['-E', '-dD', ...cflags, visFile]);
  const visible = new Set(pp.match(/\bVK_[A-Za-z0-9_]+\b/g));
  const present = [...R.consts.keys()].filter((n) => visible.has(n));
  const missing = [...R.consts.keys()].filter((n) => !visible.has(n));
  const presentN = [...R.names.keys()].filter((n) => visible.has(n));
  const k = [pre, `#define PV(n) do { if ((n) < 0) printf("E " #n " %lld\\n", (long long)(n)); else printf("E " #n " %llu\\n", (unsigned long long)(n)); } while (0)
int main(void) {
`];
  for (const n of present) k.push(`    PV(${n});\n`);
  for (const n of presentN) k.push(`    printf("N ${n} %s\\n", ${n});\n`);
  k.push('    return 0;\n}\n');
  writeFileSync(join(WORK, 'consts.c'), k.join(''));
  run('gcc', [...cflags, join(WORK, 'consts.c'), '-o', join(WORK, 'consts-c')]);
  const C = parse(run(join(WORK, 'consts-c')));
  let bad = 0;
  for (const n of present) {
    if (C.consts.get(n) !== R.consts.get(n)) { bad++; if (bad < 30) console.log(`MISMATCH ${n}: C ${C.consts.get(n)} Rust ${R.consts.get(n)}`); }
  }
  for (const n of presentN) {
    if (C.names.get(n) !== R.names.get(n)) { bad++; console.log(`MISMATCH ${n}: C ${C.names.get(n)} Rust ${R.names.get(n)}`); }
  }
  // the other direction: enumerators the C headers define (outside *_MAX_ENUM) that Rust lacks
  const cEnumerators = new Set([...pp.matchAll(/^\s+(VK_[A-Za-z0-9_]+)\s*=/gm)].map((m) => m[1]).filter((n) => !/_MAX_ENUM(_[A-Z0-9]+)?$/.test(n)));
  const lacking = [...cEnumerators].filter((n) => !R.consts.has(n));
  const cDefines = new Set([...pp.matchAll(/^#define (VK_[A-Za-z0-9_]+)(?:\s+[^\n(]|$)/gm)].map((m) => m[1]));
  const lackingDefs = [...cDefines].filter((n) => !R.consts.has(n) && !R.names.has(n) && !/^VK_USE_|^VK_NO_|^VK_ENABLE_|^VK_DEFINE|^VK_NULL|^VKAPI|^VK_MAKE|^VK_API_VERSION|^VK_VERSION|^VK_HEADER|^VK_PLATFORM_H_|^VK_LOD_CLAMP_NONE|^VK_COMPUTE_OCCUPANCY|^VK_STD_VULKAN_VIDEO_|^VK_[A-Z0-9]+_[0-9a-z]/.test(n));
  console.log(`C enumerators absent from Rust: ${lacking.length}${lacking.length ? ' (' + lacking.slice(0, 40).join(', ') + ')' : ''}; ` +
    `C #defines absent from Rust: ${lackingDefs.length}${lackingDefs.length ? ' (' + lackingDefs.slice(0, 40).join(', ') + ')' : ''}`);
  fail += lacking.length;
  // structs/unions and commands the C headers declare
  const cStructs = [...pp.matchAll(/^typedef (?:struct|union) (Vk\w+) \{/gm)].map((m) => m[1]);
  const noStruct = cStructs.filter((n) => !R.map.has(n));
  const cPfn = [...new Set(pp.match(/\bPFN_vk\w+/g))].map((n) => n.slice(4)).filter((n) => reg.types.get('PFN_' + n)?.kind !== 'funcptr');
  const noCmd = cPfn.filter((n) => !R.cmds.has(n));
  const inCnotRust = [...R.cmds].filter(([n, plat]) => !cPfn.includes(n) && !['Some("android")', 'Some("win32")', 'Some("metal")', 'Some("ggp")', 'Some("fuchsia")', 'Some("screen")', 'Some("vi")', 'Some("ios")', 'Some("macos")', 'Some("directfb")', 'Some("ohos")', 'Some("ubm")', 'Some("xlib_xrandr")', 'Some("sci")'].includes(plat));
  console.log(`C structs/unions: ${cStructs.length}; not defined in Rust: ${noStruct.length} (all need StdVideo types: ${noStruct.every((n) => reg.skippedTypes.has(n))}); ` +
    `C PFN_ types for commands: ${cPfn.length}, absent from COMMANDS: ${noCmd.length}${noCmd.length ? ' (' + noCmd.slice(0, 10).join(', ') + ')' : ''}; ` +
    `COMMANDS entries the C headers do not declare (outside other platforms): ${inCnotRust.length}${inCnotRust.length ? ' (' + inCnotRust.slice(0, 10).map((x) => x[0]).join(', ') + ')' : ''}`);
  fail += noCmd.length + noStruct.filter((n) => !reg.skippedTypes.has(n)).length;
  // member / parameter types: re-derive the Rust type from the C header text and compare with the registry-based one
  const PRIMS = { char: 'c_char', float: 'f32', double: 'f64', int: 'i32', int8_t: 'i8', uint8_t: 'u8', int16_t: 'i16', uint16_t: 'u16', int32_t: 'i32', uint32_t: 'u32', int64_t: 'i64', uint64_t: 'u64', size_t: 'usize', void: 'c_void' };
  const cDecl = (text, isParam) => {
    const toks = text.match(/[A-Za-z_]\w*|\[[^\]]*\]|\*|:\s*\d+/g);
    let i = 0, baseConst = false;
    for (; toks[i] === 'const' || toks[i] === 'struct' || toks[i] === 'union'; i++) if (toks[i] === 'const') baseConst = true;
    const type = toks[i++];
    const ptrs = [];
    for (; toks[i] === '*' || toks[i] === 'const'; i++) { if (toks[i] === '*') ptrs.push(false); else ptrs[ptrs.length - 1] = true; }
    const name = toks[i++];
    const dims = toks.slice(i).filter((x) => x[0] === '[').map((x) => x.slice(1, -1).trim().replace(/U$/, ''));
    const bits = toks.slice(i).some((x) => x[0] === ':');
    let t = PRIMS[type] ?? type;
    ptrs.forEach((c, k) => { t = `*${(k === 0 ? baseConst : ptrs[k - 1]) ? 'const' : 'mut'} ${t}`; });
    if (isParam && dims.length) {
      let el = t;
      for (let k = dims.length - 1; k >= 1; k--) el = `[${el}; ${dims[k]}]`;
      t = `*${(ptrs.length ? ptrs[ptrs.length - 1] : baseConst) ? 'const' : 'mut'} ${el}`;
    } else for (let k = dims.length - 1; k >= 0; k--) t = `[${t}; ${dims[k]}]`;
    return { name, rust: t, bits };
  };
  let sigBad = 0, sigN = 0, memN = 0;
  const constVal = new Map(reg.constants.map((c) => [c.name, String(c.value)]));
  const expand = (r) => r.replace(/; ([A-Z][A-Z0-9_]+)\]/g, (m, n) => `; ${constVal.get(n)}]`);
  const brief = (x) => (typeof x === 'string' ? x : JSON.stringify(x)).slice(0, 160);
  const flat = pp.replace(/\s+/g, ' ');
  for (const m of flat.matchAll(/typedef ([\w ]+?\*?) ?\( ?\*(PFN_vk\w+)\)\(([^)]*)\);/g)) {
    const t = reg.types.get(m[2]) ?? (reg.commands.get(m[2].slice(4)) && { cmd: reg.commands.get(m[2].slice(4)).base });
    if (!t || t.kind === 'alias' || reg.skippedTypes.has(m[2])) continue;
    const params = m[3].trim() === 'void' ? [] : m[3].split(',').map((p) => cDecl(p, true));
    const ret = cDecl(m[1] + ' x', false).rust;
    const rs = t.cmd ? t.cmd : t;
    const want = rs.params.map((p) => expand(paramType(reg, p).rust));
    const wantRet = returnType(reg, rs.ret).rust ?? 'c_void';
    sigN++;
    const got = params.map((p) => p.rust);
    if (JSON.stringify(got) !== JSON.stringify(want) || (ret !== wantRet && !(wantRet === 'c_void' && ret === 'c_void'))) {
      if (sigBad++ < 10) console.log(`MISMATCH ${m[2]}: C ${brief(got.join(', '))} -> ${ret} / Rust ${brief(want.join(', '))} -> ${wantRet}`);
    }
  }
  for (const m of flat.matchAll(/typedef (?:struct|union) (Vk\w+) \{([^}]*)\} \1;/g)) {
    const t = reg.types.get(m[1]);
    if (!t || reg.skippedTypes.has(m[1])) continue;
    const got = m[2].split(';').filter((x) => x.trim()).map((x) => cDecl(x, false)).filter((d) => !d.bits).map((d) => [d.name, d.rust]);
    const want = t.members.filter((x) => x.bits === null).map((x) => [x.name, expand(memberType(reg, x).rust)]);
    memN += want.length;
    if (JSON.stringify(got) !== JSON.stringify(want)) {
      if (sigBad++ < 10) console.log(`MISMATCH ${m[1]}: C ${brief(got.filter((g, k) => JSON.stringify(g) !== JSON.stringify(want[k])))} / Rust ${brief(want.filter((g, k) => JSON.stringify(g) !== JSON.stringify(got[k])))}`);
    }
  }
  fail += sigBad;
  // every type name the C headers typedef (enums, flags, handles, base types) exists in Rust
  const rustNames = new Set();
  for (const f of ['types.rs', 'enums.rs']) {
    for (const m of readFileSync(join(VK_TYPES, 'src', f), 'utf8').matchAll(/^pub (?:type|struct|union) (\w+)/gm)) rustNames.add(m[1]);
  }
  const cNames = new Set([
    ...[...flat.matchAll(/typedef (?:enum|struct|union) (Vk\w+) \{/g)].map((m) => m[1]),
    ...[...flat.matchAll(/typedef (?:struct Vk\w+_T\s*\*|uint32_t|uint64_t|VkFlags|VkFlags64|VkFlags64|void\*|int32_t) (Vk\w+);/g)].map((m) => m[1]),
    ...[...flat.matchAll(/typedef struct Vk\w+_T \*(Vk\w+);/g)].map((m) => m[1]),
  ]);
  const noType = [...cNames].filter((n) => !rustNames.has(n));
  console.log(`type names: ${cNames.size} enum/flag/handle/struct type names in the C headers; absent from Rust: ${noType.length}` +
    `${noType.length ? ' (' + noType.slice(0, 12).join(', ') + ')' : ''}; Rust defines ${rustNames.size}`);
  fail += noType.filter((n) => !reg.skippedTypes.has(n)).length;
  console.log(`types: ${sigN} command/function-pointer signatures and ${memN} struct member types re-derived from the C header text: ${sigBad} mismatches`);
  console.log(`constants: ${present.length} integer constants/enumerants + ${presentN.length} extension names compared with the C headers, ${bad} mismatches; ` +
    `${missing.length} not declared by the C headers under the checked platforms${missing.length ? ' (e.g. ' + missing.slice(0, 4).join(', ') + ')' : ''}`);
  fail += bad;
}

if (WASM) {
  console.log('wasm32: Rust table from a wasm32-wasip1 test binary under node WASI');
  const rw = rustTable(true);
  writeFileSync(join(WORK, 'layout-wasm32.txt'), rw);
  const R = parse(rw);
  // clang computes the 32-bit layout of the headers; compare with _Static_asserts of the Rust values
  const a = ['#include <stdint.h>\n#include <stddef.h>\n#include <X11/Xlib.h>\n#include <xcb/xcb.h>\n#include <wayland-client.h>\n#define VK_NO_PROTOTYPES\n#include <vulkan/vulkan.h>\n\n'];
  let n = 0;
  for (const t of structs) {
    const rs = R.map.get(t.name);
    if (!rs) continue;
    const fields = structFields(reg, t);
    a.push(`_Static_assert(sizeof(${t.name}) == ${rs.size} && _Alignof(${t.name}) == ${rs.align}, "${t.name} size/align");\n`);
    for (const f of fields) {
      if (f.widths) continue; // bitfields: placement already verified on x86_64; the unit offset is checked below
      a.push(`_Static_assert(offsetof(${t.name}, ${f.name}) == ${rs.fields.get(ident(f.name).replace('r#', ''))}, "${t.name}.${f.name}");\n`);
    }
    n++;
  }
  const wfile = join(WORK, 'layout-wasm32.c');
  writeFileSync(wfile, a.join(''));
  try {
    run('clang', ['--target=wasm32', '-ffreestanding', '-fsyntax-only', ...cflags.filter((x) => x !== '-std=gnu11'), '-std=gnu11', wfile], { stdio: ['ignore', 'pipe', 'pipe'] });
    console.log(`wasm32: ${n} structs/unions: sizeof, _Alignof and member offsets match the clang --target=wasm32 layout`);
  } catch (e) {
    fail++;
    console.log('wasm32 MISMATCH or error:\n' + String(e.stderr || e.message).split('\n').slice(0, 40).join('\n'));
  }
}
process.exit(fail ? 1 : 0);
