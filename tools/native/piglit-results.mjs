// Reads the results of a Piglit run: results.json (.gz / .bz2) of a finished run, else the per-test files in tests/ of an
// interrupted one. Shared by summarize.mjs and piglit-reduced.mjs.
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { execFileSync } from 'node:child_process';

/** The results.json of `dir` as an object (`{ tests: { name: {...} }, ... }`), or `null` when `dir` holds none. */
export function readResultsIfAny(dir) {
  const plain = path.join(dir, 'results.json');
  if (fs.existsSync(plain)) return JSON.parse(fs.readFileSync(plain, 'utf8'));
  if (fs.existsSync(plain + '.gz')) return JSON.parse(zlib.gunzipSync(fs.readFileSync(plain + '.gz')).toString('utf8'));
  if (fs.existsSync(plain + '.bz2')) return JSON.parse(execFileSync('bzip2', ['-dc', plain + '.bz2'], { maxBuffer: 2 ** 31 }).toString('utf8'));
  // An interrupted run: one JSON file per test in tests/.
  const tdir = path.join(dir, 'tests');
  if (!fs.existsSync(tdir)) return null;
  const tests = {};
  for (const f of fs.readdirSync(tdir)) {
    try { Object.assign(tests, JSON.parse(fs.readFileSync(path.join(tdir, f), 'utf8'))); } catch { /* partial file */ }
  }
  return { tests };
}

/** Like readResultsIfAny, but an error when `dir` holds no results. */
export function readResults(dir) {
  const r = readResultsIfAny(dir);
  if (!r) throw new Error(`no Piglit results in ${dir}`);
  return r;
}
