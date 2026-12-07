// Result files of the conformance suites, shared by tools/verify-targeted.mjs (compare, lists) and
// tools/compare-engines.mjs: where each suite keeps its results in a run directory (the layout written by
// tools/run-suites.mjs, or the build server's ~/rerun-rN, whose khr / piglit / webgl live under full/), how to read them
// into one Map case -> status, and how two such maps compare.
//
// Case names and statuses per suite kind:
//   csv      glcts / dEQP: `case,status,...` lines (Pass, Fail, NotSupported, QualityWarning, CompatibilityWarning, ...)
//   tsv      Piglit (tools/native/summarize.mjs --tsv): `name<TAB>result<TAB>...` (pass, fail, skip, crash, ...)
//   piglit   Piglit results.json(.bz2|.gz) (glx@ runs without a tsv): result per test name
//   webgl    tools/cts/run-all.mjs JSON (array of pages): case = page path below sdk/tests/, status pass when the page
//            finished, no case failed and no error was recorded, else fail (a page that did not finish: incomplete)
//   vitest   vitest --reporter=json output: case = `<test file from test/ on>::<full test name>`, status pass / fail / skip
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';

const MP = 'external/openglcts/data/gl_cts/data/mustpass';
export const SUITES = {
  khr:          { mustpass: `${MP}/gl/khronos_mustpass/4.6.1.x/gl46-main.txt`, results: ['full/khr/results.csv', 'khr/results.csv'], size: 256 },
  single:       { mustpass: null, results: ['khrx/single/results.csv', 'single/results.csv'], size: 64 },
  noctx:        { mustpass: null, results: ['khrx/noctx/results.csv', 'noctx/results.csv'], size: 64 },
  gles2:        { mustpass: `${MP}/gles/aosp_mustpass/main/gles2-main.txt`, results: ['es/gles2/results.csv', 'gles2/results.csv'], size: 256 },
  gles3:        { mustpass: `${MP}/gles/aosp_mustpass/main/gles3-main.txt`, results: ['es/gles3/results.csv', 'gles3/results.csv'], size: 256 },
  gles31:       { mustpass: `${MP}/gles/aosp_mustpass/main/gles31-main.txt`, results: ['es/gles31/results.csv', 'gles31/results.csv'], size: 256 },
  'gles2-ms4':  { mustpass: `${MP}/gles/aosp_mustpass/main/gles2-main.txt`, results: ['es/gles2-ms4/results.csv'], size: 256, ms4Of: 'gles2' },
  'gles3-ms4':  { mustpass: `${MP}/gles/aosp_mustpass/main/gles3-main.txt`, results: ['es/gles3-ms4/results.csv'], size: 256, ms4Of: 'gles3' },
  'gles31-ms4': { mustpass: `${MP}/gles/aosp_mustpass/main/gles31-main.txt`, results: ['es/gles31-ms4/results.csv'], size: 256, ms4Of: 'gles31' },
  'gles2-khr':  { mustpass: `${MP}/gles/khronos_mustpass/main/gles2-khr-main.txt`, results: ['es/gles2-khr-main/results.csv', 'gles2-khr/results.csv'], size: 64 },
  'gles3-khr':  { mustpass: `${MP}/gles/khronos_mustpass/main/gles3-khr-main.txt`, results: ['es/gles3-khr-main/results.csv', 'gles3-khr/results.csv'], size: 64 },
  'gles31-khr': { mustpass: `${MP}/gles/khronos_mustpass/main/gles31-khr-main.txt`, results: ['es/gles31-khr-main/results.csv', 'gles31-khr/results.csv'], size: 64 },
  'gles32-khr': { mustpass: `${MP}/gles/khronos_mustpass/main/gles32-khr-main.txt`, results: ['es/gles32-khr-main/results.csv', 'gles32-khr/results.csv'], size: 64 },
  glesext:      { mustpass: `${MP}/gles/khronos_mustpass/main/gles32-khr-glesext.txt`, results: ['es/gles32-khr-glesext/results.csv', 'glesext/results.csv'], size: 64 },
  egl:          { mustpass: `${MP}/egl/aosp_mustpass/main/egl-main.txt`, results: ['egl/results.csv'] },
  piglit:       { mustpass: null, results: ['full/piglit.tsv', 'piglit.tsv'] },
  glx:          { mustpass: null, results: ['glx.tsv'], kind: 'piglit', jsonResults: ['glx/results.json', 'glx/results.json.bz2', 'glx/results.json.gz'] },
  webgl:        { mustpass: null, results: [] }, // pages, listed for tools/cts/run-all.mjs; the three runs below are compared
  'webgl-gles3': { mustpass: null, results: ['full/webgl/gles3.json', 'webgl/gles3.json'], kind: 'webgl' },
  'webgl-conf2': { mustpass: null, results: ['full/webgl/conf2.json', 'webgl/conf2.json'], kind: 'webgl' },
  webgl1:       { mustpass: null, results: ['full/webgl/webgl1.json', 'webgl/webgl1.json'], kind: 'webgl' },
  vitest:       { mustpass: null, results: ['vitest/results.json', 'full/vitest/results.json'], kind: 'vitest' },
};

/** The first existing results file of `suite` in the run directory `dir` (null: none). */
export function resultsFile(dir, suite) {
  const s = SUITES[suite];
  for (const rel of [...s.results, ...(s.jsonResults ?? [])]) { const p = path.join(dir, rel); if (fs.existsSync(p)) return p; }
  return null;
}

function readJson(file) {
  if (file.endsWith('.bz2')) return JSON.parse(execFileSync('bzip2', ['-dc', file], { maxBuffer: 2 ** 31 }).toString('utf8'));
  if (file.endsWith('.gz')) return JSON.parse(zlib.gunzipSync(fs.readFileSync(file)).toString('utf8'));
  return JSON.parse(fs.readFileSync(file, 'utf8'));
}

function readWebgl(file) {
  const m = new Map();
  for (const r of readJson(file)) {
    const page = String(r.file).replace(/^.*\/sdk\/tests\//, '');
    m.set(page, !r.done ? 'incomplete' : r.fail === 0 && !(r.errors?.length) ? 'pass' : 'fail');
  }
  return m;
}

function readVitest(file) {
  const m = new Map();
  const map = { passed: 'pass', failed: 'fail', pending: 'skip', skipped: 'skip', todo: 'skip', disabled: 'skip' };
  for (const f of readJson(file).testResults ?? []) {
    const name = String(f.name).replace(/^.*?(?=(^|\/)test\/)/, '').replace(/^\//, '');
    if (!f.assertionResults?.length && f.status === 'failed') m.set(`${name}::(file failed to run)`, 'fail');
    for (const a of f.assertionResults ?? []) {
      let key = `${name}::${a.fullName ?? [...(a.ancestorTitles ?? []), a.title].join(' ')}`;
      for (let i = 2; m.has(key); i++) key = `${key.replace(/ #\d+$/, '')} #${i}`; // duplicate test names in one file
      m.set(key, map[a.status] ?? a.status);
    }
  }
  return m;
}

function readPiglitJson(file) {
  const m = new Map();
  for (const [name, t] of Object.entries(readJson(file).tests ?? {})) m.set(name, t.result);
  return m;
}

/** Map case -> status of a results file ('Pass', 'Fail', ..., Piglit / webgl / vitest 'pass' / 'fail' / 'skip' ...). */
export function readResults(file, kind) {
  if (kind === 'webgl') return readWebgl(file);
  if (kind === 'vitest') return readVitest(file);
  if (kind === 'piglit' && /\.json(\.bz2|\.gz)?$/.test(file)) return readPiglitJson(file);
  const m = new Map();
  const tsv = file.endsWith('.tsv');
  for (const line of fs.readFileSync(file, 'utf8').split('\n')) {
    if (!line) continue;
    const [name, status] = tsv ? line.split('\t') : line.split(',');
    if (name === 'case' || status === 'NotRun') continue; // NotRun: an unfinished run's placeholder, not a result
    m.set(name, status);
  }
  return m;
}

/** Results of `suite` in the run directory `dir` (null: the suite has no results there). */
export function readSuite(dir, suite) {
  const f = resultsFile(dir, suite);
  return f ? { file: f, results: readResults(f, SUITES[suite].kind) } : null;
}

export const passing = (s) => /^(Pass|NotSupported|QualityWarning|CompatibilityWarning|pass|skip)$/.test(s ?? '');

/**
 * Compares the results `now` with the earlier / reference results `was` (both Map case -> status).
 *   reg      cases passing in `was` and not passing now: [case, was, now]
 *   fixed    cases not passing in `was` and passing now
 *   toSkip   Piglit cases that went from pass to skip
 *   missing  cases of `now` that `was` does not have;  gone: cases of `was` that `now` does not have
 *   bothPass / bothFail   case counts
 */
export function compareMaps(was, now) {
  const reg = []; const fixed = []; const toSkip = []; const missing = []; const gone = [];
  let bothPass = 0; let bothFail = 0;
  for (const [c, st] of now) {
    if (!was.has(c)) { missing.push(c); continue; }
    const w = was.get(c);
    if (w === 'pass' && st === 'skip') toSkip.push(c);
    if (passing(w) && passing(st)) bothPass++;
    else if (passing(w)) reg.push([c, w, st]);
    else if (passing(st)) fixed.push([c, w, st]);
    else bothFail++;
  }
  for (const c of was.keys()) if (!now.has(c)) gone.push(c);
  return { reg, fixed, toSkip, missing, gone, bothPass, bothFail };
}
