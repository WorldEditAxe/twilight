// Runs Piglit's glslparsertest files (tests/**/*.{vert,frag,geom,tesc,tese,comp} with a [config]
// header, and generated_tests/**/compiler/**) directly against GL46 in this process, without the
// native shim: a fast local approximation of `piglit run` for the compiler tests.
//
// Usage: node tools/native/glslparser-local.mjs <piglit tests dir> [<generated_tests dir>]
//          [--filter regex] [--base base.tsv] [--out results.tsv] [--profile core|compat|all] [-v]
// Needs dist/ (npm run build). Prints pass/fail counts; with --base (a summarize.mjs --tsv file),
// lists the tests whose outcome differs from the baseline.
import fs from 'node:fs';
import path from 'node:path';
import { create, globals } from 'webgpu';

Object.assign(globalThis, globals);
const here = path.dirname(new URL(import.meta.url).pathname);
const { GL46 } = await import(path.join(here, '../../dist/gl/context.js'));
const C = await import(path.join(here, '../../dist/gl/constants.js'));

const argv = process.argv.slice(2);
const opt = (n, d) => (argv.includes(n) ? argv[argv.indexOf(n) + 1] : d);
const roots = argv.filter((a, i) => !a.startsWith('-') && !argv[i - 1]?.startsWith('--'));
const filter = new RegExp(opt('--filter', '.'));
const profileWanted = opt('--profile', 'all');
const verbose = argv.includes('-v');

const gpu = create([]);
const adapter = await gpu.requestAdapter();
const device = await adapter.requestDevice({ requiredFeatures: ['clip-distances', 'dual-source-blending', 'shader-f16', 'subgroups'].filter((f) => adapter.features.has(f)) });
const keep = [gpu, adapter];
const contexts = new Map();
function context(profile) {
  if (!contexts.has(profile)) {
    contexts.set(profile, new GL46(device, { width: 16, height: 16, profile, ...(profile === 'compatibility' ? { defaultVertexArray: true } : {}) }));
  }
  return contexts.get(profile);
}

const STAGES = { vert: C.GL_VERTEX_SHADER, frag: C.GL_FRAGMENT_SHADER, geom: C.GL_GEOMETRY_SHADER, tesc: C.GL_TESS_CONTROL_SHADER, tese: C.GL_TESS_EVALUATION_SHADER, comp: C.GL_COMPUTE_SHADER };

function* walk(dir) {
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) yield* walk(p);
    else if (STAGES[e.name.split('.').pop()]) yield p;
  }
}

function parseConfig(src) {
  const m = /\[config\]([\s\S]*?)\[end config\]/.exec(src);
  if (!m) return null;
  const cfg = {};
  for (const line of m[1].split('\n')) {
    const kv = /^[\s/*#]*([\w_]+)\s*:\s*(.*?)\s*$/.exec(line);
    if (kv) cfg[kv[1]] = kv[2];
  }
  return cfg;
}

function compile(gl, type, src) {
  const s = gl.glCreateShader(type);
  gl.glShaderSource(s, src);
  gl.glCompileShader(s);
  return { s, ok: !!gl.glGetShaderiv(s, C.GL_COMPILE_STATUS), log: gl.glGetShaderInfoLog(s) };
}

const results = [];
const counts = { pass: 0, fail: 0, skip: 0 };
for (const root of roots) {
  const base = path.dirname(root.replace(/\/$/, ''));
  for (const file of walk(root)) {
    const name = path.relative(base, file).split(path.sep).slice(1).join('@').toLowerCase();
    if (!filter.test(name)) continue;
    const src = fs.readFileSync(file, 'utf8');
    const cfg = parseConfig(src);
    if (!cfg || !cfg.expect_result) continue;
    const ver = cfg.glsl_version ?? '1.10';
    const es = / es$/.test(ver) || ['1.00', '3.00', '3.10', '3.20'].includes(ver.replace(/ es$/, ''));
    if (es) continue;
    const compatFlag = /compat/.test(ver);
    const v = Math.round(parseFloat(ver) * 100);
    const profile = v < 140 || compatFlag ? 'compatibility' : 'core';
    if (profileWanted !== 'all' && !profile.startsWith(profileWanted)) continue;
    const gl = context(profile);
    const exts = gl.extensions ? gl.extensions() : [];
    const req = (cfg.require_extensions ?? '').split(/\s+/).filter(Boolean);
    let res; let why = '';
    const missing = req.find((e) => (e.startsWith('!') ? exts.includes(e.slice(1)) : !exts.includes(e)));
    if (missing) { res = 'skip'; why = `requires ${missing}`; }
    else {
      const type = STAGES[file.split('.').pop()];
      while (gl.glGetError());
      const c = compile(gl, type, src);
      const expectPass = cfg.expect_result === 'pass';
      let ok = c.ok;
      why = c.ok ? `compiled: ${c.log.trim().split('\n')[0] || '(no output)'}` : c.log.trim().split('\n').find((l) => /ERROR/.test(l)) ?? c.log.trim();
      if (ok && cfg.check_link === 'true') {
        const p = gl.glCreateProgram();
        gl.glAttachShader(p, c.s);
        // Like glslparsertest.c (desktop GL): tessellation / geometry shaders get a dummy vertex shader, a
        // tessellation control shader also a dummy evaluation shader.
        const dummies = [];
        if (type === C.GL_GEOMETRY_SHADER || type === C.GL_TESS_CONTROL_SHADER || type === C.GL_TESS_EVALUATION_SHADER) dummies.push([C.GL_VERTEX_SHADER, `#version ${v}\nvoid main() { gl_Position = vec4(0.0); }`]);
        if (type === C.GL_TESS_CONTROL_SHADER) dummies.push([C.GL_TESS_EVALUATION_SHADER, `#version ${v}\n#extension GL_ARB_tessellation_shader : require\nlayout(quads, equal_spacing) in;\nvoid main() { gl_Position = vec4(0.0); }`]);
        for (const [t, text] of dummies) gl.glAttachShader(p, compile(gl, t, text).s);
        gl.glLinkProgram(p);
        ok = !!gl.glGetProgramiv(p, C.GL_LINK_STATUS);
        why = ok ? 'linked' : `link: ${gl.glGetProgramInfoLog(p).trim().split('\n')[0]}`;
        gl.glDeleteProgram(p);
      }
      gl.glDeleteShader(c.s);
      res = ok === expectPass ? 'pass' : 'fail';
    }
    counts[res]++;
    results.push([name, res, profile === 'core' ? 'core' : 'compat', why]);
    if (verbose && res === 'fail') console.log(`fail ${name}: ${why}`);
  }
}
console.log(counts);
if (opt('--out')) fs.writeFileSync(opt('--out'), results.map((r) => r.join('\t')).join('\n') + '\n');
if (opt('--base')) {
  const base = new Map(fs.readFileSync(opt('--base'), 'utf8').split('\n').filter(Boolean).map((l) => l.split('\t')).map((r) => [r[0], r]));
  const flips = new Map();
  for (const [name, r, , why] of results) {
    const b = base.get(name)?.[1] ?? 'absent';
    if (b === r) continue;
    const k = `${b} -> ${r}`;
    if (!flips.has(k)) flips.set(k, []);
    flips.get(k).push(`${name}  ${why}`);
  }
  for (const [k, l] of flips) {
    console.log(`${k}: ${l.length}`);
    for (const x of l.slice(0, verbose ? 1e9 : 15)) console.log(`   ${x}`);
  }
}
void keep;
process.exit(0);
