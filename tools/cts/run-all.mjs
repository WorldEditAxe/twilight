// Run many conformance pages in parallel processes and aggregate results.
// Usage: node tools/cts/run-all.mjs <test_list.txt|page.html>... [--jobs=N] [--out=results.json] [--filter=substr] [--exclude=regexp] [--timeout=ms] [--gate=file] [--engine=ts|rust --wasm=<platform_web.wasm>]
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const args = process.argv.slice(2);
const opts = Object.fromEntries(args.filter((a) => a.startsWith('--')).map((a) => a.slice(2).split('=')));
// Test list lines: [--min-version x.y.z] [--max-version x.y.z] [--slow] path. With --webgl-version=N (e.g. 1.0.4 or
// 2.0.1) entries outside their version range are skipped; without it every entry runs.
const ver = (v) => v.split('.').map(Number).reduce((s, n, i) => s + n * 1000 ** (2 - i), 0);
function expand(f) {
  if (f.endsWith('.txt')) {
    const dir = path.dirname(f);
    return fs.readFileSync(f, 'utf8').split('\n').map((l) => l.trim()).filter((l) => l && !l.startsWith('//') && !l.startsWith('#'))
      .flatMap((l) => {
        const words = l.split(/\s+/);
        const flags = {};
        while (words[0]?.startsWith('--')) {
          const k = words.shift().slice(2);
          flags[k] = /version$/.test(k) ? words.shift() : true;
        }
        const wv = opts['webgl-version'];
        if (wv && flags['min-version'] && ver(flags['min-version']) > ver(wv)) return [];
        if (wv && flags['max-version'] && ver(flags['max-version']) < ver(wv)) return [];
        return expand(path.join(dir, words.join(' ')));
      });
  }
  return [f];
}
const pages = args.filter((a) => !a.startsWith('--')).flatMap(expand).filter((f) => !opts.filter || f.includes(opts.filter))
  .filter((f) => !opts.exclude || !new RegExp(opts.exclude).test(f));
const jobs = +(opts.jobs ?? Math.max(1, Math.floor(os.cpus().length / 4)));
const outFile = opts.out ?? 'cts-results.json';
// --engine=ts|rust (default: env TWILIGHT_ENGINE, else ts) and --wasm=<platform_web.wasm> (the Rust engine's wasm build) reach
// the page processes and their GL workers as env TWILIGHT_ENGINE / TWILIGHT_WASM (a caller's env works the same).
const engine = opts.engine ?? process.env.TWILIGHT_ENGINE ?? 'ts';
if (engine !== 'ts' && engine !== 'rust') throw new Error(`--engine must be ts or rust, not ${engine}`);
const childEnv = { ...process.env, TWILIGHT_ENGINE: engine };
if (opts.wasm) childEnv.TWILIGHT_WASM = path.resolve(opts.wasm);
if (engine === 'rust' && !childEnv.TWILIGHT_WASM) throw new Error('--engine=rust needs --wasm=<platform_web.wasm> (or env TWILIGHT_WASM)');
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'cts-'));
const results = [];
let next = 0;
let done = 0;
const t0 = Date.now();

function runOne(page) {
  return new Promise((resolve) => {
    const json = path.join(tmp, `${path.basename(page)}.${Math.random().toString(36).slice(2)}.json`);
    const child = spawn(process.execPath, [new URL('./run-deqp.mjs', import.meta.url).pathname, page, `--json=${json}`, `--timeout=${opts.timeout ?? 900000}`], { stdio: ['ignore', 'pipe', 'pipe'], env: childEnv });
    let stderr = '';
    child.stderr.on('data', (d) => { stderr = (stderr + d).slice(-4000); });
    // A synchronous hang (main thread blocked on the GL worker) never reaches the page timeout: hard kill.
    const killTimer = setTimeout(() => { stderr += '\nHARD TIMEOUT: killed'; child.kill('SIGKILL'); }, +(opts.timeout ?? 900000) + 60000);
    child.stdout.on('data', () => {});
    child.on('exit', (code, signal) => {
      clearTimeout(killTimer);
      let r;
      try {
        r = JSON.parse(fs.readFileSync(json, 'utf8'))[0];
      } catch {
        r = { file: page, pass: 0, fail: 0, failures: [], done: false, errors: [`process exited code=${code} signal=${signal}: ${stderr.split('\n').filter((l) => !/Warning|warning|\^|Compilation log|unreachable|^\s*$/.test(l)).slice(-6).join(' | ')}`], cases: {} };
      }
      resolve(r);
    });
  });
}

/** --gate=file: no page is started while the file contains "pause" (memory gate of tools/run-suites.mjs). */
async function gate() {
  if (!opts.gate) return;
  for (;;) {
    let v = '';
    try { v = fs.readFileSync(opts.gate, 'utf8'); } catch { /* open */ }
    if (!v.startsWith('pause')) return;
    await new Promise((r) => setTimeout(r, 2000));
  }
}

async function worker() {
  while (next < pages.length) {
    await gate();
    if (next >= pages.length) break;
    const page = pages[next++];
    const r = await runOne(page);
    results.push(r);
    done++;
    const rel = path.relative(process.cwd(), page);
    const status = !r.done ? (r.errors.length ? 'CRASH' : 'TIMEOUT') : r.fail || r.errors.length ? 'FAIL' : 'PASS';
    console.log(`[${done}/${pages.length}] ${status} ${rel}: ${r.pass} passed, ${r.fail} failed${r.errors.length ? `, ${r.errors.length} errors` : ''}`);
    fs.writeFileSync(outFile, JSON.stringify(results, null, 1));
  }
}
await Promise.all(Array.from({ length: jobs }, worker));
const pass = results.reduce((s, r) => s + r.pass, 0);
const fail = results.reduce((s, r) => s + r.fail, 0);
const fullyPassing = results.filter((r) => r.done && !r.fail && !r.errors.length).length;
console.log(`\nPAGES: ${fullyPassing} fully passing / ${results.length}; CASES: ${pass} passed, ${fail} failed; ${results.filter((r) => !r.done).length} incomplete; ${((Date.now() - t0) / 60000).toFixed(1)} min`);
if (fullyPassing !== pages.length) process.exitCode = 1;
