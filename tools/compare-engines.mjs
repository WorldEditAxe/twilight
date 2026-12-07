#!/usr/bin/env node
// Compares a run of the TypeScript engine with a run of the Rust engine, case by case, for every suite both run
// directories hold (tools/run-suites.mjs --engine ts|rust output: glcts / dEQP csv, Piglit and glx@ tsv / json, dEQP-EGL
// csv, WebGL page results, vitest json reports; layouts and readers: tools/suite-results.mjs).
//
//   node tools/compare-engines.mjs --ts <ts run dir> --rust <rust run dir> [--list <file.tsv>] [--show 20] [--strict]
//                                  [--suites khr,piglit,...]
//
// Per suite: cases (of the Rust run), both pass, rust-only failures (pass in TS, not in Rust: regressions vs TS),
// rust-only passes (not passing in TS, passing in Rust), both fail, missing (cases of one run absent from the other:
// "not in ts" / "not in rust"; a TS-passing case absent from the Rust run is the usual sign of an incomplete run).
// Passing: Pass / NotSupported / QualityWarning / CompatibilityWarning, Piglit pass / skip, vitest pass / skip, WebGL
// page pass (a TS pass turned into a Rust skip is counted as both pass and listed separately).
// Exit status 1 on any rust-only failure (with --strict also on TS-passing cases missing from the Rust run, and on a suite
// that only the TS run has). --list: one TSV line per case of either run: suite, case, ts status, rust status ('-' absent).
import fs from 'node:fs';
import { SUITES, readSuite, compareMaps, passing } from './suite-results.mjs';

const argv = process.argv.slice(2);
const opt = (name, def) => { const i = argv.indexOf(`--${name}`); return i >= 0 ? argv[i + 1] : def; };
const die = (m) => { console.error(m); process.exit(2); };
const tsDir = opt('ts') ?? die('usage: compare-engines.mjs --ts <ts run dir> --rust <rust run dir> [--list file.tsv] [--show N] [--strict] [--suites a,b]');
const rustDir = opt('rust') ?? die('--rust <rust run dir> required');
const show = Number(opt('show', '20'));
const strict = argv.includes('--strict');
const only = opt('suites') ? opt('suites').split(',') : null;
const listFile = opt('list');

const tsv = [];
let bad = 0;
const total = { cases: 0, both: 0, reg: 0, fixed: 0, bothFail: 0, missRust: 0, missTs: 0 };
for (const s of Object.keys(SUITES)) {
  if (only && !only.includes(s)) continue;
  const ts = readSuite(tsDir, s);
  const rust = readSuite(rustDir, s);
  if (!ts && !rust) continue;
  if (!rust) { console.log(`${s}: no Rust results (TS: ${ts.results.size} cases)`); if (strict) bad++; continue; }
  if (!ts) { console.log(`${s}: no TS results (Rust: ${rust.results.size} cases)`); continue; }
  const c = compareMaps(ts.results, rust.results); // `was` = TS, `now` = Rust
  const gone = c.gone;
  const gonePass = gone.filter((k) => passing(ts.results.get(k)));
  console.log(`${s}: ${rust.results.size} cases (Rust), both pass ${c.bothPass}, rust-only failures ${c.reg.length}, rust-only passes ${c.fixed.length}, ` +
    `both fail ${c.bothFail}, missing: ${gone.length} not in rust (${gonePass.length} passing in ts), ${c.missing.length} not in ts`);
  const list = (tag, items, f) => { for (const x of items.slice(0, show)) console.log(`  ${tag} ${f(x)}`); if (items.length > show) console.log(`  ... ${items.length - show} more ${tag}`); };
  list('RUST-ONLY FAILURE', c.reg, ([k, w, n]) => `${k}: ts ${w}, rust ${n}`);
  list('pass->skip         ', c.toSkip, (k) => k);
  list('rust-only pass     ', c.fixed, ([k, w, n]) => `${k}: ts ${w}, rust ${n}`);
  list('not in rust (ts pass)', gonePass, (k) => k);
  bad += c.reg.length + (strict ? gonePass.length : 0);
  Object.assign(total, { cases: total.cases + rust.results.size, both: total.both + c.bothPass, reg: total.reg + c.reg.length, fixed: total.fixed + c.fixed.length,
    bothFail: total.bothFail + c.bothFail, missRust: total.missRust + gone.length, missTs: total.missTs + c.missing.length });
  if (listFile) {
    for (const k of new Set([...ts.results.keys(), ...rust.results.keys()])) tsv.push(`${s}\t${k}\t${ts.results.get(k) ?? '-'}\t${rust.results.get(k) ?? '-'}`);
  }
}
console.log(`total: ${total.cases} Rust cases, both pass ${total.both}, rust-only failures ${total.reg}, rust-only passes ${total.fixed}, both fail ${total.bothFail}, ` +
  `${total.missRust} not in rust, ${total.missTs} not in ts`);
if (listFile) { fs.writeFileSync(listFile, ['suite\tcase\tts\trust', ...tsv].join('\n') + '\n'); console.log(`per-case table: ${listFile} (${tsv.length} lines)`); }
process.exit(bad ? 1 : 0);
