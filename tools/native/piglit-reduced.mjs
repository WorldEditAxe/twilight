// Reduced-process Piglit runs: the shader_runner tests of a directory share one process (piglit run --process-isolation false,
// Piglit's own MultiShaderTest), so the GPU process boots once per directory instead of once per test, and every verdict that is
// not a plain pass is re-run in the usual one-process-per-test way.
//
// Why: every test process starts the library's GPU process (twilight-gpu), and the NVIDIA driver's Vulkan start-up there is
// about 1100 RM ioctls (~130 ms of system time) that serialize across processes: a run is capped at 9-10 tests/s whatever the
// number of jobs. 36,600 of the 59,000 tests are shader_runner tests; in one process each takes ~7 ms.
//
// Usage (piglit-run.sh with PIGLIT_ISOLATION=0 does all of this):
//   node piglit-reduced.mjs list  --results <reduced run dir> --out <list file> [--audit <percent of the passes>] [--seed <n>]
//       (A group split into chunks by piglit-chunked.py is listed under its own name.) Writes the names of the tests to re-run one process each: every sub-test of a group that did not pass (skip, fail, crash,
//       timeout, notrun, ...) and a random sample of the passes (the audit: a pass that only holds in a shared process shows up
//       as a difference when the sample is re-run alone).
//   node piglit-reduced.mjs merge --reduced <reduced run dir> --isolated <re-run dir> --out <dir> [--list <list file>]
//       Writes <dir>/results.json.bz2 in the format of an isolated run: one entry per sub-test (group@sub-test), with the
//       isolated verdict wherever there is one. Prints how many verdicts changed and the audit result; exit status 1 when an
//       audited pass was not a pass alone.
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { readResultsIfAny } from './piglit-results.mjs';

const [cmd, ...rest] = process.argv.slice(2);
const arg = (n, d) => (rest.includes(n) ? rest[rest.indexOf(n) + 1] : d);

/** The test files of a group entry by sub-test name (the file's name without .shader_test, in lower case: Piglit lower-cases
 *  every test name, so it is also the name the test has when it runs alone). */
function filesOf(t) {
  const byName = new Map();
  for (const w of (t.command ?? '').split(' ')) {
    if (w.endsWith('.shader_test')) byName.set(path.basename(w, '.shader_test').toLowerCase(), w);
  }
  return byName;
}

/** A group entry is a MultiShaderTest: one shader_runner process for the files of a directory, reporting each as a sub-test.
 *  (Other tests have sub-tests too, e.g. 487 of the executables; they keep their entry as it is.) */
const isGroup = (t) => /\.shader_test/.test(t.command ?? '') && / -report-subtests\b/.test(t.command ?? '');

/** The sub-tests of a group entry as [name, status] pairs. */
const subtestsOf = (t) => Object.entries(t.subtests ?? {}).filter(([k]) => k !== '__type__');

/** The sub-tests of a group entry that are tests: not the one shader_runner reports for a file `x.shader_test.shader_test` under
 *  both extensions where Piglit expects `x.shader_test` (the entry then has a second sub-test of the second name, next to the
 *  unrun first one, which is a test of its own and runs again alone). Sub-tests of files that are not in the command line are
 *  tests too: the ones Piglit skipped before it started the process. */
const realSubtests = (t, files) => subtestsOf(t).filter(([sub]) => files.has(sub) || !(sub.endsWith('.shader_test') && files.has(sub.slice(0, -'.shader_test'.length))));

/** The name of the group a chunk belongs to (piglit-chunked.py splits a big group into <group>#chunk<NNN> tests). */
const groupName = (name) => name.replace(/#chunk\d+$/, '');

// A small seeded generator (mulberry32), so an audit can be repeated.
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function list() {
  const dir = arg('--results');
  const outFile = arg('--out');
  if (!dir || !outFile) throw new Error('list needs --results and --out');
  const percent = Number(arg('--audit', '1'));
  const seed = Number(arg('--seed', String(Date.now() % 1e9)));
  const results = readResultsIfAny(dir);
  const rerun = [];
  const passes = [];
  for (const [name, t] of Object.entries(results?.tests ?? {})) {
    if (!isGroup(t)) continue;
    const files = filesOf(t);
    for (const [sub, status] of realSubtests(t, files)) (status === 'pass' ? passes : rerun).push(`${groupName(name)}@${sub}`);
  }
  // The audit: percent of the passes, but at least 100 (or all of them when there are fewer).
  const n = Math.min(passes.length, Math.max(100, Math.ceil((passes.length * percent) / 100)));
  const random = rng(seed);
  for (let i = passes.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [passes[i], passes[j]] = [passes[j], passes[i]];
  }
  const audited = percent > 0 ? passes.slice(0, n) : [];
  fs.writeFileSync(outFile, [...rerun, ...audited].join('\n') + ((rerun.length + audited.length) ? '\n' : ''));
  console.log(`reduced-process run: ${rerun.length} verdicts that are not a pass and ${audited.length} of ${passes.length} passes (audit seed ${seed}) to re-run one process each`);
}

function bzip2(buf) {
  return execFileSync('bzip2', ['-c'], { input: buf, maxBuffer: 2 ** 31 });
}

function merge() {
  const reducedDir = arg('--reduced');
  const isolatedDir = arg('--isolated');
  const outDir = arg('--out');
  const listFile = arg('--list', null);
  if (!reducedDir || !outDir) throw new Error('merge needs --reduced and --out');
  const reduced = readResultsIfAny(reducedDir) ?? { tests: {} };
  const isolated = (isolatedDir && readResultsIfAny(isolatedDir)) || { tests: {} };
  const audited = new Set();
  if (listFile && fs.existsSync(listFile)) {
    for (const l of fs.readFileSync(listFile, 'utf8').split('\n')) if (l) audited.add(l);
  }

  const flat = {};
  const changed = new Map(); // "reduced -> isolated" -> [names], for the sub-tests that were re-run
  let nReduced = 0, nRerun = 0, auditN = 0, auditDiff = 0;
  const auditDiffs = [];
  for (const [name, t] of Object.entries(reduced.tests ?? {})) {
    if (!isGroup(t)) {
      flat[name] = t; // an ordinary test: it ran alone
      continue;
    }
    // The command line of a group is its program and the files of its tests; a test's own command is the program and its file.
    const files = filesOf(t);
    const subs = realSubtests(t, files);
    const prog = (t.command ?? '').split(' ').find((w) => w && !w.includes('=') && !w.endsWith('.shader_test')) ?? '';
    const span = t.time && typeof t.time === 'object' ? [Number(t.time.start ?? 0), Number(t.time.end ?? 0)] : [0, 0];
    const slice = (span[1] - span[0]) / subs.length;
    subs.forEach(([sub, status], i) => {
      const full = `${groupName(name)}@${sub}`;
      nReduced++;
      const alone = isolated.tests?.[full];
      if (alone) {
        nRerun++;
        if (audited.has(full) && status === 'pass') {
          auditN++;
          if (alone.result !== 'pass') { auditDiff++; auditDiffs.push(`${full}: pass -> ${alone.result}`); }
        } else if (alone.result !== status) {
          const k = `${status} -> ${alone.result}`;
          if (!changed.has(k)) changed.set(k, []);
          changed.get(k).push(full);
        }
        flat[full] = alone;
        return;
      }
      if (status !== 'pass') {
        // Not re-run (the isolated run is missing or did not reach it): keep the shared-process verdict, marked.
        flat[full] = { result: status, out: t.out ?? '', err: t.err ?? '', returncode: t.returncode, pid: t.pid, command: t.command, time: t.time, reduced_process_only: true };
        return;
      }
      // The entry of a test that passed in a shared process: the fields of a Piglit result, with the group's process and
      // command (the test's file in place of the others) and its share of the group's time.
      flat[full] = {
        __type__: 'TestResult',
        command: `${prog} ${files.get(sub) ?? sub} -auto -report-subtests`.trim(),
        environment: t.environment ?? '',
        err: '',
        out: '',
        result: status,
        returncode: 0,
        subtests: { __type__: 'Subtests' },
        time: { start: span[0] + slice * i, end: span[0] + slice * (i + 1), __type__: 'TimeAttribute' },
        exception: null,
        traceback: null,
        dmesg: '',
        images: null,
        pid: t.pid,
      };
    });
  }
  // Tests that ran only in the isolated run (they are not in the reduced one) keep their entry.
  for (const [name, t] of Object.entries(isolated.tests ?? {})) if (!(name in flat)) flat[name] = t;

  const { totals, ...top } = reduced; // the group totals do not describe the flat tests
  const out = {
    ...top,
    tests: flat,
    reduced_process: {
      groups_and_tests: Object.keys(reduced.tests ?? {}).length,
      subtests: nReduced,
      rerun_alone: nRerun,
      audit: { sampled: auditN, differ: auditDiff },
      verdicts_changed_by_rerun: Object.fromEntries([...changed].map(([k, v]) => [k, v.length])),
    },
  };
  fs.mkdirSync(outDir, { recursive: true });
  fs.writeFileSync(path.join(outDir, 'results.json.bz2'), bzip2(Buffer.from(JSON.stringify(out))));
  console.log(`reduced-process run: ${nReduced} tests ran in shared processes, ${nRerun} of them re-run one process each`);
  for (const [k, v] of [...changed].sort()) console.log(`  re-run changed ${v.length} verdict(s) ${k}: e.g. ${v.slice(0, 3).join(', ')}`);
  console.log(`  audit: ${auditN} passes re-run alone, ${auditDiff} differ`);
  for (const d of auditDiffs.slice(0, 20)) console.log(`    ${d}`);
  if (auditDiff) process.exitCode = 1;
}

if (cmd === 'list') list();
else if (cmd === 'merge') merge();
else {
  console.error('usage: node piglit-reduced.mjs list --results <dir> --out <file> [--audit <percent>] [--seed <n>]\n       node piglit-reduced.mjs merge --reduced <dir> --isolated <dir> --out <dir> [--list <file>]');
  process.exit(2);
}
