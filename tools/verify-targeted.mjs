#!/usr/bin/env node
// Targeted verification of a fix batch: maps the paths a git range changes to conformance test groups, writes case
// lists for those groups (taken from a baseline full run, or from the CTS mustpass lists), and compares the targeted
// results with the baseline. It narrows what a batch is checked against between full runs; it does not replace the
// full run before wrap-up (the path table is a judgement of where a change usually shows up, not a dependency analysis).
//
//   node tools/verify-targeted.mjs plan <range>                         changed paths -> rules -> group patterns per suite
//   node tools/verify-targeted.mjs lists <range> --baseline <dir> --out <dir> [--cts <VK-GL-CTS>] [--focus <regex>]
//        writes <out>/lists/<suite>.txt (cases of the baseline run, or of the mustpass list, matching the patterns)
//        and <out>/run.sh (the commands that run them). --focus [<suite>,...:]<regex> keeps only cases also matching
//        the regex (in the named suites only, when given; e.g. --focus 'khr,single,gles31:atomic|arrays_of_arrays')
//   node tools/verify-targeted.mjs compare --baseline <dir> --new <dir> [--older <dir>] [--expect <file>]
//        per suite in <new>: cases that passed in the baseline (or, for suites missing there, in --older) and do not
//        pass now (regressions), cases that pass now and did not before (fixes); --expect: case names (one per line)
//        that must pass. Exit status 1 on a regression or an expected case not passing.
//
// <range>: a git range (ecd19a7..fix-r10), a single commit (compared with its first parent), or a file listing the
// changed paths one per line (`git diff --name-only` output, for a run host without the git checkout).
// Run directories: the layout of tools/run-suites.mjs (khr/, piglit.tsv, webgl/*.json, es/<list>/, khrx/single, khrx/noctx,
// egl/, glx/, vitest/results.json; the build server's ~/rerun-rN keeps khr / piglit / webgl under full/) or of this script's
// run.sh (<suite>/results.csv, piglit.tsv). Where each suite's results live and how they are read: tools/suite-results.mjs
// (WebGL pages and vitest tests are compared too). TS against Rust: tools/compare-engines.mjs.
// Statuses counted as passing: glcts / dEQP Pass, NotSupported, QualityWarning, CompatibilityWarning; Piglit pass, skip
// (a case that turns from pass to skip is still reported, separately). NotRun entries (a run still in progress) count as
// absent, so --older supplies those cases.
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { SUITES, resultsFile, readResults, passing, compareMaps } from './suite-results.mjs';

// ---------------------------------------------------------------------------------------------------------------
// Path table: first matching rule per changed path (order matters: specific before general). Patterns are regexes over
// case names (glcts / dEQP: dotted names; Piglit: the @-separated names of piglit.tsv; webgl: page paths).
const SHADER = {
  khr: ['^KHR-GL46\\.(shaders|shader_|glsl_|arrays_of_arrays|enhanced_layouts|gpu_shader|explicit_uniform_location|constant_expressions|shading_language_420pack|separable_programs|program_interface_query|uniform_buffer|shader_subroutine|compute_shader|tessellation_shader|geometry_shader)'],
  single: ['^KHR-Single-GL46\\.(arrays_of_arrays|enhanced_layouts|subgroups)'],
  gles2: ['^dEQP-GLES2\\.functional\\.shaders\\.'],
  gles3: ['^dEQP-GLES3\\.functional\\.shaders\\.'],
  gles31: ['^dEQP-GLES31\\.functional\\.(shaders|atomic_counter|program_interface_query|compute|ssbo|ubo|layout_binding|separate_shader|tessellation|geometry_shading|synchronization|program_uniform)\\.'],
  'gles2-khr': ['^KHR-GLES2\\.shaders\\.'],
  'gles3-khr': ['^KHR-GLES3\\.(shaders|glsl)'],
  'gles31-khr': ['^KHR-GLES31\\.core\\.(shader|arrays_of_arrays|compute_shader|layout_binding|explicit_uniform_location|program_interface_query|constant_expressions|separate_shader|tessellation|geometry|gpu_shader5)'],
  'gles32-khr': ['^KHR-GLES32\\.(core\\.)?shader'],
  piglit: ['^spec@glsl-', '^shaders@', '^spec@arb_(shader|gpu_shader|arrays_of_arrays|separate_shader|compute_shader|tessellation_shader|enhanced_layouts|explicit_uniform_location|uniform_buffer_object)'],
  webgl: ['deqp/functional/gles3/shader', 'conformance2/glsl3/', 'conformance/glsl/'],
};
const DRAW = {
  khr: ['^KHR-GL46\\.(draw_|vertex_attrib|indirect|transform_feedback|geometry_shader|tessellation_shader|primitive_restart|multi_bind|clip_control|cull_distance|polygon_offset_clamp|framebuffer_no_attachments)'],
  gles3: ['^dEQP-GLES3\\.functional\\.(draw|rasterization|primitive_restart|instanced|vertex_arrays|fragment_ops|clipping|polygon_offset|multisample|transform_feedback)\\.'],
  gles31: ['^dEQP-GLES31\\.functional\\.(draw_indirect|draw_base_vertex|primitive_bounding_box|draw_buffers_indexed|fbo\\.no_attachments|sample_shading|blend_equation_advanced)\\.'],
  gles2: ['^dEQP-GLES2\\.functional\\.(draw|rasterization|vertex_arrays|fragment_ops|clipping|polygon_offset|multisampling)\\.'],
  piglit: ['^spec@!opengl ', '^spec@arb_(draw_|multi_draw|base_instance|instanced_arrays|vertex_attrib|transform_feedback|clip_control|cull_distance|provoking_vertex|polygon_offset)', '^spec@ext_(transform_feedback|draw_|provoking_vertex)', '^spec@gl-3\\.'],
  webgl: ['deqp/functional/gles3/(draw|rasterization|primitiverestart|instancedrendering|vertexarrays|fragmentops|clipping|multisample|transformfeedback)', 'conformance2/rendering/', 'conformance/rendering/'],
};
const TEXTURE = {
  khr: ['^KHR-GL46\\.(texture|copy_image|packed_pixels|pixelstoragemodes|sparse_texture|texture_view|texture_cube_map_array|texture_buffer|image_|shader_image|get_texture_sub_image|direct_state_access\\.textures|internalformat)'],
  gles2: ['^dEQP-GLES2\\.functional\\.(texture|fbo)\\.'],
  gles3: ['^dEQP-GLES3\\.functional\\.(texture|fbo|read_pixels|pbo|negative_api\\.texture)\\.'],
  gles31: ['^dEQP-GLES31\\.functional\\.(texture|image_load_store|copy_image|stencil_texturing|fbo)\\.'],
  'gles31-khr': ['^KHR-GLES31\\.core\\.(texture|shader_image|copy_image)'],
  piglit: ['^spec@arb_(texture|copy_image|pixel_buffer|sparse|shader_image|framebuffer)', '^spec@ext_(texture|framebuffer|packed)', '^texwrap', '^spec@!opengl 1\\.[1-5]@'],
  webgl: ['deqp/functional/gles3/(texture|fbo|readpixel|pixelbufferobject)', 'conformance2/textures/', 'conformance/textures/'],
};
const COMPAT = {
  piglit: ['^spec@!opengl 1\\.', '^spec@!opengl 2\\.', '^spec@arb_(vertex_program|fragment_program|imaging|color_buffer_float|window_pos|point_sprite)', '^spec@ext_(fog_coord|secondary_color|vertex_array_bgra)', '^spec@nv_', '^spec@glsl-1\\.[1-4]0', '^asmparsertest@'],
  single: ['^KHR-Single-GL46\\.'], // listed only as a reminder: compat-profile contexts; narrow with --focus
};
const WINSYS = {
  egl: ['^dEQP-EGL\\.functional\\.(buffer_age|color_clears|create_surface|image|multicontext|mutable_render_buffer|partial_update|negative_partial_update|preserve_swap|query_surface|query_context|render|resize|sharing|surfaceless_context|swap_buffers|swap_buffers_with_damage|wide_color|make_current)\\.'],
  piglit: ['^spec@!opengl 1\\.0@', '^fast_color_clear@', '^spec@ext_framebuffer_blit@', '^spec@arb_framebuffer_object@', '^spec@ext_framebuffer_object@', '^spec@arb_draw_buffers@', '^spec@arb_framebuffer_srgb@', 'front', 'swap'],
};
const merge = (...ms) => { const o = {}; for (const m of ms) for (const [k, v] of Object.entries(m)) o[k] = [...(o[k] ?? []), ...v]; return o; };
const RULES = [
  { re: /^(docs\/|test\/|examples\/)|\.md$|^\.gitignore$/, why: 'docs / unit tests (vitest covers them)', groups: {} },
  { re: /^src\/glsl\/(fp64|fp64lib)\.ts$/, why: 'GLSL fp64 lowering', groups: { khr: ['^KHR-GL46\\.gpu_shader_fp64', '^KHR-GL46\\.vertex_attrib_64bit'], single: ['^KHR-Single-GL46\\..*(fp64|dvec|dmat|double)'], piglit: ['^spec@arb_gpu_shader_fp64', '^spec@arb_vertex_attrib_64bit', '^spec@glsl-4\\.00@.*(fp64|double|dvec|dmat)'] } },
  { re: /^src\/glsl\/subgroup\.ts$/, why: 'subgroup builtins', groups: { single: ['^KHR-Single-GL46\\.subgroups'], piglit: ['^spec@khr_shader_subgroup'] } },
  { re: /^src\/glsl\/tessellation\.ts$/, why: 'tessellation lowering', groups: { khr: ['^KHR-GL46\\.tessellation_shader'], gles31: ['^dEQP-GLES31\\.functional\\.tessellation'], 'gles31-khr': ['^KHR-GLES31\\.core\\.tessellation'], piglit: ['^spec@arb_tessellation_shader'] } },
  { re: /^src\/(glsl|spirv)\//, why: 'GLSL / SPIR-V front end and translator', groups: SHADER },
  { re: /^src\/gl\/(context-draw|indirect|restart|legacy-prims|feedback-composite)\.ts$/, why: 'draw / rasterization', groups: DRAW },
  { re: /^src\/gl\/(context-resources|formats|astc|bptc|fxt1|staging|sparse|image-codec)\.ts$/, why: 'textures / buffers / framebuffers / formats', groups: TEXTURE },
  { re: /^src\/gl\/(context-programs|program-interface|subroutines|program-binary)\.ts$/, why: 'programs / interface queries', groups: SHADER },
  { re: /^src\/gl\/context-mesh\.ts$/, why: 'mesh shaders', groups: { khr: ['mesh'], glesext: ['mesh'], piglit: ['mesh_shader'] } },
  { re: /^src\/gl\/(context-compat|context-legacy|context-legacy-vertex|legacy-|context-imaging|imaging|context-arbprog|commands-compat|constants-compat)/, why: 'compatibility profile', groups: COMPAT },
  { re: /^src\/gl\/es\.ts$/, why: 'ES contexts', groups: { gles2: ['^dEQP-GLES2\\.functional\\.(negative_api|state_query|implementation_limits)'], gles3: ['^dEQP-GLES3\\.functional\\.(negative_api|state_query|implementation_limits)'], gles31: ['^dEQP-GLES31\\.functional\\.(debug|state_query)'], 'gles2-khr': ['.'], 'gles3-khr': ['^KHR-GLES3\\.(core|info)'], webgl: ['conformance/extensions/', 'conformance2/extensions/'] } },
  { re: /^tools\/native\/src\/(egl|present)\.(cpp|h)$|^tools\/native\/src\/bridge\.h$/, why: 'EGL window system (shim)', groups: WINSYS },
  { re: /^tools\/native\/src\/(glx|glvnd)\.(cpp|h|map)$/, why: 'GLX (shim): also run tools/native/piglit-glx.sh (glx@ tests)', groups: { piglit: WINSYS.piglit } },
  { re: /^tools\/native\//, why: 'native shim / server: every Piglit and dEQP-EGL test goes through it', groups: merge(WINSYS, { piglit: ['^spec@!opengl ', '^spec@arb_'] }) },
  { re: /^tools\/glcts\/(platform|target)\//, why: 'glcts platform: relink glcts (setup.sh of a baseline) first', groups: { khr: ['^KHR-GL46\\.(info|context_flags|robustness|khr_debug)'], noctx: ['.'], gles2: ['^dEQP-GLES2\\.info'], 'gles2-khr': ['.'] } },
  { re: /^tools\/glcts\//, why: 'glcts runner scripts (no GL change): one small suite', groups: { khr: ['^KHR-GL46\\.info'] } },
  { re: /^tools\/cts\//, why: 'WebGL harness', groups: { webgl: ['deqp/', 'conformance/', 'conformance2/'] } },
  { re: /^src\/gl\//, why: 'GL state machine (unmapped file): broad', groups: merge(DRAW, TEXTURE) },
  { re: /./, why: 'UNMAPPED: no targeted set; rely on the full run', groups: {} },
];

// ---------------------------------------------------------------------------------------------------------------
const argv = process.argv.slice(2);
const cmd = argv[0];
const opt = (name, def) => { const i = argv.indexOf(`--${name}`); return i >= 0 ? argv[i + 1] : def; };
const positional = argv.slice(1).filter((a, i, all) => !a.startsWith('--') && !(i > 0 && all[i - 1].startsWith('--')));
const die = (m) => { console.error(m); process.exit(2); };

function changedPaths(range) {
  if (fs.existsSync(range) && fs.statSync(range).isFile()) return fs.readFileSync(range, 'utf8').split('\n').map((l) => l.trim()).filter(Boolean);
  const r = range.includes('..') ? range : `${range}^..${range}`;
  return execFileSync('git', ['diff', '--name-only', r], { encoding: 'utf8' }).split('\n').filter(Boolean);
}

function plan(range) {
  const files = changedPaths(range);
  const perSuite = {};
  const lines = [];
  for (const f of files) {
    const rule = RULES.find((r) => r.re.test(f));
    lines.push(`  ${f}\n      -> ${rule.why}`);
    for (const [s, pats] of Object.entries(rule.groups)) perSuite[s] = [...new Set([...(perSuite[s] ?? []), ...pats])];
  }
  return { files, lines, perSuite, unmapped: files.filter((f) => RULES.find((r) => r.re.test(f)).why.startsWith('UNMAPPED')) };
}

if (cmd === 'plan' || cmd === 'lists') {
  const range = positional[0] ?? die('usage: verify-targeted.mjs plan|lists <git range> ...');
  const p = plan(range);
  console.log(`${p.files.length} changed paths in ${range}:\n${p.lines.join('\n')}\n`);
  if (p.unmapped.length) console.log(`WARNING: unmapped paths (not covered by any targeted set): ${p.unmapped.join(', ')}\n`);
  for (const [s, pats] of Object.entries(p.perSuite)) console.log(`${s.padEnd(11)} ${pats.join('  ')}`);
  if (cmd === 'lists') {
    const base = opt('baseline') ?? die('--baseline <full run dir> required');
    const out = opt('out') ?? die('--out <dir> required');
    const cts = opt('cts');
    const fm = /^([\w,-]+):(.*)$/.exec(opt('focus') ?? '');
    const focusSuites = fm && fm[1].split(',').every((x) => SUITES[x]) ? fm[1].split(',') : null;
    const focusRe = opt('focus') ? new RegExp(focusSuites ? fm[2] : opt('focus')) : null;
    fs.mkdirSync(path.join(out, 'lists'), { recursive: true });
    const run = ['#!/bin/bash', `# generated by tools/verify-targeted.mjs lists ${range}; set TREE GLCTS CTS SHIM [JOBS] [PIN] (and source the GPU env).`,
      'set -u; O=$(cd "$(dirname "$0")" && pwd); J=${JOBS:-2}; P=${PIN:-0,1,12-23}'];
    console.log('');
    for (const [s, pats] of Object.entries(p.perSuite)) {
      const res = pats.map((x) => new RegExp(x));
      let universe = null; let from = '';
      const rf = resultsFile(base, s);
      if (rf) { universe = [...readResults(rf, SUITES[s].kind).keys()]; from = rf; }
      else if (SUITES[s].mustpass && cts && fs.existsSync(path.join(cts, SUITES[s].mustpass))) {
        from = path.join(cts, SUITES[s].mustpass); universe = fs.readFileSync(from, 'utf8').split('\n').filter(Boolean);
      }
      if (s === 'webgl') { console.log(`webgl      pages matching ${pats.join(' ')}: run tools/cts/run-all.mjs on them (not listed here)`); continue; }
      if (!universe) { console.log(`${s.padEnd(11)} SKIPPED: no baseline results under ${base} and no mustpass list (--cts)`); continue; }
      const focus = focusRe && (!focusSuites || focusSuites.includes(s)) ? focusRe : null;
      const cases = universe.filter((c) => res.some((r) => r.test(c)) && (!focus || focus.test(c)));
      const lf = path.join(out, 'lists', `${s}.txt`);
      fs.writeFileSync(lf, cases.join('\n') + (cases.length ? '\n' : ''));
      console.log(`${s.padEnd(11)} ${String(cases.length).padStart(6)} cases  (from ${from}) -> ${lf}`);
      if (!cases.length) continue;
      if (s === 'piglit') {
        run.push(`SHIM_LIB=$SHIM POOL_DIR=$O/pool POOL_SIZE=$J JOBS=$J PIN=$P sh $TREE/tools/native/piglit-run.sh $O/piglit --test-list $O/lists/piglit.txt`,
          `node $TREE/tools/native/summarize.mjs --results $O/piglit --stats $O/piglit.stats --tsv $O/piglit.tsv > /dev/null`);
      } else if (s === 'egl') {
        run.push('# dEQP-EGL: run deqp-egl with --deqp-caselist-file=$O/lists/egl.txt through $SHIM (in-process: TWILIGHT_NATIVE_MODE=inproc',
          '# TWILIGHT_ROOT=$TREE) on an X display, results to $O/egl/results.csv (case,status,detail); see the build server egl-run.sh.');
      } else {
        run.push(`(cd $TREE && node tools/glcts/run.mjs --glcts $GLCTS --cts $CTS --caselist $O/lists/${s}.txt --groups '*' --width ${SUITES[s].size} --height ${SUITES[s].size} --out $O/${s} --jobs $J --taskset $P)`);
      }
    }
    run.push(`node $TREE/tools/verify-targeted.mjs compare --baseline ${path.resolve(base)} --new $O`);
    fs.writeFileSync(path.join(out, 'run.sh'), run.join('\n') + '\n', { mode: 0o755 });
    console.log(`\n-> ${path.join(out, 'run.sh')}`);
  }
} else if (cmd === 'compare') {
  const base = opt('baseline') ?? die('--baseline <dir> required');
  const neu = opt('new') ?? die('--new <dir> required');
  const older = opt('older');
  const expect = opt('expect') ? fs.readFileSync(opt('expect'), 'utf8').split('\n').map((s) => s.trim()).filter(Boolean) : [];
  let bad = 0;
  const seen = new Map();
  for (const s of Object.keys(SUITES)) {
    const nf = resultsFile(neu, s);
    if (!nf) continue;
    const now = readResults(nf, SUITES[s].kind);
    for (const [c, st] of now) seen.set(c, st);
    let bf = resultsFile(base, s); let label = 'baseline';
    if (!bf && older) { bf = resultsFile(older, s); label = 'older'; }
    if (!bf) { console.log(`${s}: ${now.size} cases, no baseline results to compare with`); continue; }
    const was = readResults(bf, SUITES[s].kind);
    if (older && label === 'baseline') { const of = resultsFile(older, s); if (of) for (const [c, st] of readResults(of, SUITES[s].kind)) if (!was.has(c)) was.set(c, st); }
    const { reg, fixed, toSkip, missing } = compareMaps(was, now);
    const nPass = [...now.values()].filter(passing).length;
    console.log(`${s}: ${now.size} cases (${nPass} passing), ${label} ${path.relative(process.cwd(), bf) || bf}: ` +
      `${reg.length} regressions, ${fixed.length} fixed, ${toSkip.length} pass->skip, ${missing.length} not in ${label}`);
    for (const [c, , st] of reg) console.log(`  REGRESSION ${c}: ${was.get(c)} -> ${st}`);
    for (const c of toSkip) console.log(`  pass->skip ${c}`);
    for (const [c, , st] of fixed) console.log(`  fixed      ${c}: ${was.get(c)} -> ${st}`);
    bad += reg.length;
  }
  for (const c of expect) {
    const st = seen.get(c);
    if (!passing(st) || st === 'skip' || st === 'NotSupported') { console.log(`EXPECTED PASS MISSING ${c}: ${st ?? 'not run'}`); bad++; } else console.log(`expected   ${c}: ${st}`);
  }
  process.exit(bad ? 1 : 0);
} else {
  console.log(fs.readFileSync(new URL(import.meta.url), 'utf8').split('\n').slice(1, 24).map((l) => l.replace(/^\/\/ ?/, '')).join('\n'));
  process.exit(cmd ? 2 : 0);
}
