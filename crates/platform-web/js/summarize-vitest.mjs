// Prints a per-file pass/fail summary of a vitest JSON report, and the first failure message of each failing test
// (grouped by message, so a missing feature shows up once with its count).
//   node summarize-vitest.mjs report.json [--messages N] [--detail <file substring>]
import { readFileSync } from 'node:fs';

const file = process.argv[2];
if (!file) { console.error('usage: summarize-vitest.mjs report.json [--messages N]'); process.exit(2); }
const maxMsg = Number(process.argv[process.argv.indexOf('--messages') + 1]) || 12;
const di = process.argv.indexOf('--detail');
const detail = di > 0 ? process.argv[di + 1] : null;
const report = JSON.parse(readFileSync(file, 'utf8'));
if (detail) {
  for (const f of report.testResults.filter((r) => r.name.includes(detail))) {
    console.log(`== ${f.name}${f.message ? `\n${f.message.slice(0, 800)}` : ''}`);
    for (const x of f.assertionResults.filter((a) => a.status === 'failed')) console.log(`-- ${x.title}\n${(x.failureMessages?.[0] ?? '').split('\n').slice(0, 8).join('\n')}`);
  }
  process.exit(0);
}
const msgs = new Map();
let pass = 0, fail = 0, skip = 0;
const rows = [];
for (const f of report.testResults) {
  const name = f.name.replace(/^.*\/test\//, 'test/');
  const t = f.assertionResults;
  const p = t.filter((x) => x.status === 'passed').length;
  const s = t.filter((x) => x.status === 'pending' || x.status === 'skipped' || x.status === 'todo').length;
  const fl = t.filter((x) => x.status === 'failed').length;
  pass += p; fail += fl; skip += s;
  let status = fl || f.status === 'failed' ? 'FAIL' : 'PASS';
  if (!t.length && f.status === 'failed') status = 'ERROR';
  rows.push(`${status.padEnd(5)} ${String(p).padStart(4)}/${String(t.length).padEnd(4)} ${name}${!t.length && f.message ? `  [${f.message.split('\n')[0].slice(0, 100)}]` : ''}`);
  for (const x of t) {
    if (x.status !== 'failed') continue;
    const m = (x.failureMessages?.[0] ?? '').split('\n')[0].replace(/\d+/g, 'N').slice(0, 140);
    msgs.set(m, (msgs.get(m) ?? 0) + 1);
  }
}
console.log(rows.join('\n'));
console.log(`\n${report.testResults.length} files; ${pass} passed, ${fail} failed, ${skip} skipped`);
const top = [...msgs].sort((a, b) => b[1] - a[1]).slice(0, maxMsg);
if (top.length) {
  console.log('\nmost common failure messages:');
  for (const [m, n] of top) console.log(`${String(n).padStart(5)}  ${m}`);
}
