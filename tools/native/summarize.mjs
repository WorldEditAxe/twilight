// Summarizes a Piglit run against the native shim.
//
// Usage: node tools/native/summarize.mjs --results <piglit results dir> --stats <stats dir> [--out summary.txt]
//                                         [--json summary.json]
// Reads Piglit's results.json(.bz2|.gz) and the server statistics (stats-*.jsonl written by
// server.mjs through pool.mjs; for the Rust engine stats-rust-<pid>.jsonl, one line per test process written at exit by
// rust/crates/platform-desktop/src/stats.rs: `info` "pid=<pid> cmd=...", `profile` "rust", `unimplemented`),
// joins them by process id and prints:
//   - result counts overall, per GL context profile the test actually created (core / compat /
//     both / none) and per category (spec@<extension or version>, shaders, general, ...)
//   - the most common failure and skip reasons (normalized output lines)
//   - GL entry points twilight does not implement, ranked by the number of tests calling them
//     (and by failing tests calling them), with call counts
//   - the GL errors twilight raised most often in failing tests
import fs from 'node:fs';
import path from 'node:path';
import { readResults } from './piglit-results.mjs';

const argv = process.argv.slice(2);
const arg = (n, d) => (argv.includes(n) ? argv[argv.indexOf(n) + 1] : d);
const resultsDir = arg('--results');
const statsDir = arg('--stats');
// --rerun <dir> [--rerun-stats <dir>]: a second run of (some of) the tests, e.g. the failures
// rerun with fewer jobs. Its results replace the first ones; changed outcomes are reported.
const rerunDir = arg('--rerun', null);
const rerunStats = arg('--rerun-stats', null);
const outFile = arg('--out', null);
const jsonFile = arg('--json', null);
// --tsv <file>: one line per test: name, result, profile, failure/skip reason (for case-by-case comparisons).
const tsvFile = arg('--tsv', null);
// Runner mode: reject failed, incomplete, or interrupted batches after writing the report.
const check = argv.includes('--check');
const tsvLines = [];
if (!resultsDir || !statsDir) {
  console.error('usage: node tools/native/summarize.mjs --results <dir> --stats <dir> [--out file] [--json file]');
  process.exit(2);
}

const results = readResults(resultsDir);
const tests = results.tests;
const flips = new Map(); // "first -> rerun" -> count
const flipExamples = new Map();
if (rerunDir) {
  for (const [name, t] of Object.entries(readResults(rerunDir).tests)) {
    const first = tests[name]?.result ?? 'absent';
    const k = `${first} -> ${t.result}`;
    flips.set(k, (flips.get(k) ?? 0) + 1);
    if (first !== t.result) {
      if (!flipExamples.has(k)) flipExamples.set(k, []);
      if (flipExamples.get(k).length < 5) flipExamples.get(k).push(name);
    }
    tests[name] = t;
  }
}

// --- server statistics, by client pid ---
const byPid = new Map();
for (const [dir, f] of [statsDir, rerunStats].filter(Boolean).flatMap((d) => fs.readdirSync(d).filter((f) => f.endsWith('.jsonl')).map((f) => [d, f]))) {
  for (const line of fs.readFileSync(path.join(dir, f), 'utf8').split('\n')) {
    if (!line) continue;
    let r;
    try { r = JSON.parse(line); } catch { continue; }
    const pid = Number(/pid=(\d+)/.exec(r.info ?? '')?.[1]);
    if (!pid) continue;
    if (!byPid.has(pid)) byPid.set(pid, []);
    byPid.get(pid).push(r);
  }
}

const category = (name) => {
  const p = name.split('@');
  if (p[0] === 'spec') return `spec@${p[1]}`;
  return p[0];
};
const RESULT_ORDER = ['pass', 'fail', 'skip', 'crash', 'timeout', 'warn', 'incomplete', 'dmesg-warn', 'dmesg-fail', 'notrun'];
const newCounts = () => Object.fromEntries(RESULT_ORDER.map((k) => [k, 0]));
const add = (m, k, r) => {
  if (!m.has(k)) m.set(k, newCounts());
  const c = m.get(k);
  c[r] = (c[r] ?? 0) + 1;
};

const total = newCounts();
const perCat = new Map();
const perProfile = new Map();
const perProfileCat = new Map(); // "profile\tcategory" -> counts
const failReasons = new Map();
const failReasonsByProfile = new Map(); // profile -> Map(reason -> n)
const skipReasons = new Map();
const unimpl = new Map(); // name -> {tests, failing, calls, core, compat, examples}
const glErrFail = new Map();
const exceptions = new Map();
let joined = 0;

const normalize = (s) => s.replace(/\/[\w.@+-]+(\/[\w.@+-]+)+/g, '<file>').replace(/0x[0-9a-f]+/gi, '0x#')
  .replace(/-?\d+(\.\d+)?(e[-+]?\d+)?/gi, '#').replace(/\s+/g, ' ').trim().slice(0, 150);
const INTERESTING = /(fail|error|unexpected|expected|probe|requires|not supported|unsupported|compile|link|missing|mismatch|incorrect|wrong|bad|invalid|assert|abort|segfault|timeout|couldn't|could not|cannot|unable)/i;
// Shader sources echoed by glslparsertest / shader_runner are not reasons.
const SOURCE_LINE = /^(\/\/|\/\*|\*|#|\}|\{|uniform |in |out |layout|void |gl_|vec|float |int |return)/;
function reason(t) {
  const clean = (txt) => (txt ?? '').split('\n').map((l) => l.trim()).filter((l) => l && !/^PIGLIT:/.test(l) && !SOURCE_LINE.test(l));
  const lines = [...clean(t.err), ...clean(t.out)];
  const hit = lines.find((l) => /\bERROR\b/.test(l)) ?? lines.find((l) => INTERESTING.test(l) && !/^WARNING/.test(l)) ?? lines[lines.length - 1];
  if (!hit) return t.returncode != null && t.returncode < 0 ? `(no output, signal ${-t.returncode})` : '(no output)';
  // "Failed to compile X shader <file>: WARNING: ... ERROR: ..." -> keep the error part.
  const e = hit.indexOf('ERROR:');
  return normalize(e > 0 ? `${hit.slice(0, hit.indexOf(':') + 1)} ${hit.slice(e)}` : hit);
}

for (const [name, t] of Object.entries(tests)) {
  const r = t.result ?? 'notrun';
  total[r] = (total[r] ?? 0) + 1;
  add(perCat, category(name), r);
  const pids = (Array.isArray(t.pid) ? t.pid : [t.pid]).filter(Boolean).map(Number);
  const recs = pids.flatMap((p) => byPid.get(p) ?? []);
  if (recs.length) joined++;
  const profiles = new Set(recs.map((x) => x.profile));
  const prof = profiles.size === 0 ? 'no context' : profiles.size === 1 ? [...profiles][0] : [...profiles].sort().join('+');
  add(perProfile, prof, r);
  add(perProfileCat, `${prof}\t${category(name)}`, r);
  const failing = r === 'fail' || r === 'crash' || r === 'timeout';
  if (tsvFile) tsvLines.push(`${name}\t${r}\t${prof}\t${r === 'pass' ? '' : reason(t).replace(/\t/g, ' ')}`);
  if (failing) {
    const k = `[${r}] ${reason(t)}`;
    failReasons.set(k, (failReasons.get(k) ?? 0) + 1);
    if (!failReasonsByProfile.has(prof)) failReasonsByProfile.set(prof, new Map());
    const m = failReasonsByProfile.get(prof);
    m.set(k, (m.get(k) ?? 0) + 1);
  } else if (r === 'skip') {
    const k = reason(t);
    skipReasons.set(k, (skipReasons.get(k) ?? 0) + 1);
  }
  const seen = new Set();
  for (const rec of recs) {
    for (const [fn, n] of [...Object.entries(rec.unimplemented ?? {}), ...Object.entries(rec.unmarshalable ?? {}).map(([k, v]) => [`${k} (unmarshalable)`, v])]) {
      if (!unimpl.has(fn)) unimpl.set(fn, { tests: 0, failing: 0, calls: 0, core: 0, compat: 0, examples: [] });
      const u = unimpl.get(fn);
      u.calls += n;
      if (!seen.has(fn)) {
        seen.add(fn);
        u.tests++;
        if (failing) u.failing++;
        if (rec.profile === 'core') u.core++;
        else if (rec.profile === 'compat') u.compat++;
        if (u.examples.length < 3) u.examples.push(name);
      }
    }
    if (failing) for (const [k, n] of Object.entries(rec.glErrors ?? {})) glErrFail.set(k, (glErrFail.get(k) ?? 0) + n);
    for (const [k, n] of Object.entries(rec.exceptions ?? {})) exceptions.set(k, (exceptions.get(k) ?? 0) + n);
  }
}

// --- report ---
const lines = [];
const out = (s = '') => lines.push(s);
const nTests = Object.keys(tests).length;
const pct = (a, b) => (b ? `${((100 * a) / b).toFixed(1)}%` : '-');
const fmtCounts = (c) => RESULT_ORDER.filter((k) => c[k]).map((k) => `${k} ${c[k]}`).join(', ');
out(`Piglit results: ${resultsDir}`);
out(`tests: ${nTests} (joined with server statistics: ${joined})`);
if (results.reduced_process) {
  // A run with PIGLIT_ISOLATION=0 (tools/native/piglit-reduced.mjs): say how its verdicts were obtained.
  const r = results.reduced_process;
  const changed = Object.entries(r.verdicts_changed_by_rerun ?? {}).map(([k, n]) => `${n} ${k}`).join(', ') || 'no verdict changed';
  out(`reduced-process run: ${r.subtests} shader_runner tests ran in shared processes; ${r.rerun_alone} ran again one process each (${changed}); audit: ${r.audit.sampled} passes run again alone, ${r.audit.differ} differ`);
}
if (rerunDir) {
  out(`rerun: ${rerunDir} (its results replace the first run's; outcome changes below)`);
  for (const [k, n] of [...flips].sort((a, b) => b[1] - a[1])) out(`  ${String(n).padStart(6)}  ${k}${flipExamples.has(k) ? `   e.g. ${flipExamples.get(k).slice(0, 2).join(', ')}` : ''}`);
}
out(`overall: ${fmtCounts(total)}  | pass rate ${pct(total.pass, nTests)}, pass rate excluding skips ${pct(total.pass, nTests - total.skip)}`);
out();
out('By GL context profile the test created:');
for (const [k, c] of [...perProfile].sort((a, b) => b[1].pass + b[1].fail - a[1].pass - a[1].fail)) {
  const n = Object.values(c).reduce((a, b) => a + b, 0);
  out(`  ${k.padEnd(14)} ${String(n).padStart(6)}  ${fmtCounts(c)}  (pass ${pct(c.pass, n)}, excl. skips ${pct(c.pass, n - c.skip)})`);
}
out();
for (const prof of ['core', 'compat']) {
  out(`Categories with the most failures (fail+crash+timeout) in ${prof} contexts:`);
  const rows = [...perProfileCat].filter(([k]) => k.startsWith(`${prof}\t`))
    .map(([k, c]) => [k.split('\t')[1], c, c.fail + c.crash + c.timeout]).sort((a, b) => b[2] - a[2]).slice(0, 25);
  for (const [k, c] of rows) out(`  ${k.padEnd(48)} ${fmtCounts(c)}`);
  out();
}
out('By category (largest first):');
for (const [k, c] of [...perCat].sort((a, b) => Object.values(b[1]).reduce((x, y) => x + y, 0) - Object.values(a[1]).reduce((x, y) => x + y, 0))) {
  const n = Object.values(c).reduce((a, b) => a + b, 0);
  out(`  ${k.padEnd(48)} ${String(n).padStart(6)}  ${fmtCounts(c)}`);
}
out();
out('Most common failure reasons (fail/crash/timeout, normalized first relevant output line):');
for (const [k, n] of [...failReasons].sort((a, b) => b[1] - a[1]).slice(0, 60)) out(`  ${String(n).padStart(6)}  ${k}`);
out();
for (const prof of ['core', 'compat']) {
  out(`Most common failure reasons in ${prof} contexts:`);
  for (const [k, n] of [...(failReasonsByProfile.get(prof) ?? [])].sort((a, b) => b[1] - a[1]).slice(0, 30)) out(`  ${String(n).padStart(6)}  ${k}`);
  out();
}
out('Most common skip reasons:');
for (const [k, n] of [...skipReasons].sort((a, b) => b[1] - a[1]).slice(0, 40)) out(`  ${String(n).padStart(6)}  ${k}`);
out();
out('GL entry points not implemented by twilight, ranked by tests calling them');
out('  tests  failing   core compat        calls  command                           examples');
for (const [k, u] of [...unimpl].sort((a, b) => b[1].tests - a[1].tests || b[1].calls - a[1].calls).slice(0, 150)) {
  out(`  ${String(u.tests).padStart(5)}  ${String(u.failing).padStart(7)}  ${String(u.core).padStart(5)} ${String(u.compat).padStart(6)}  ${String(u.calls).padStart(11)}  ${k.padEnd(33)} ${u.examples[0] ?? ''}`);
}
out(`  (${unimpl.size} distinct unimplemented entry points called)`);
out();
out('GL errors raised by twilight in failing tests (most frequent):');
for (const [k, n] of [...glErrFail].sort((a, b) => b[1] - a[1]).slice(0, 40)) out(`  ${String(n).padStart(8)}  ${k}`);
if (exceptions.size) {
  out();
  out('JS exceptions thrown by twilight (by command):');
  for (const [k, n] of [...exceptions].sort((a, b) => b[1] - a[1]).slice(0, 30)) out(`  ${String(n).padStart(8)}  ${k}`);
}
const text = lines.join('\n') + '\n';
if (outFile) fs.writeFileSync(outFile, text);
process.stdout.write(text);
if (tsvFile) fs.writeFileSync(tsvFile, tsvLines.join('\n') + '\n');
if (jsonFile) {
  fs.writeFileSync(jsonFile, JSON.stringify({ total, perProfile: Object.fromEntries(perProfile), perCategory: Object.fromEntries(perCat),
    failReasons: Object.fromEntries([...failReasons].sort((a, b) => b[1] - a[1])), skipReasons: Object.fromEntries([...skipReasons].sort((a, b) => b[1] - a[1])),
    unimplemented: Object.fromEntries([...unimpl].sort((a, b) => b[1].tests - a[1].tests)) }, null, 1));
}
if (check) {
  const complete = ['', '.gz', '.bz2'].some((suffix) => fs.existsSync(path.join(resultsDir, `results.json${suffix}`)));
  const rejected = Object.entries(total).filter(([status, count]) => count && !['pass', 'skip', 'warn', 'dmesg-warn'].includes(status));
  if (!complete || !nTests || rejected.length) {
    console.error(`Piglit batch failed verification: ${!complete ? 'no completed results file; ' : ''}${!nTests ? 'no tests; ' : ''}${rejected.map(([status, count]) => `${status} ${count}`).join(', ')}`);
    process.exitCode = 1;
  }
}
