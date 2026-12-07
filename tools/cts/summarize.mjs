// Group CTS failures by message: node tools/cts/summarize.mjs results.json [--top=N] [--page=substr]
import fs from 'node:fs';
const args = process.argv.slice(2);
const opts = Object.fromEntries(args.filter((a) => a.startsWith('--')).map((a) => a.slice(2).split('=')));
const results = JSON.parse(fs.readFileSync(args.find((a) => !a.startsWith('--')), 'utf8'));
const groups = new Map();
const add = (k, page, tc) => {
  let g = groups.get(k);
  if (!g) groups.set(k, (g = { n: 0, pages: new Set(), ex: [] }));
  g.n++;
  g.pages.add(page);
  if (g.ex.length < 3) g.ex.push(tc);
};
let pass = 0, fail = 0;
for (const r of results) {
  const page = r.file.replace(/.*(functional\/gles3|conformance2)\//, '');
  if (opts.page && !page.includes(opts.page)) continue;
  pass += r.pass; fail += r.fail;
  for (const f of r.failures) {
    const m = f.match(/^([^:]+): (?:[^:]+: ?)?(.*)$/s);
    add((m?.[2] || '(image comparison)').replace(/\d+(\.\d+)?/g, 'N').slice(0, 110), page, m?.[1] ?? f);
  }
  for (const e of r.errors) add('ERR ' + e.split('\n')[0].replace(/\d+/g, 'N').slice(0, 110), page, page);
  if (!r.done && !r.errors.length) add('INCOMPLETE (timeout)', page, page);
}
console.log(`cases: ${pass} passed, ${fail} failed`);
for (const [k, g] of [...groups].sort((a, b) => b[1].n - a[1].n).slice(0, +(opts.top ?? 30))) {
  console.log(`${String(g.n).padStart(5)}  ${k}\n        pages: ${[...g.pages].slice(0, 4).join(', ')}${g.pages.size > 4 ? ` (+${g.pages.size - 4})` : ''}\n        e.g. ${g.ex.join(', ')}`);
}
