// Run WebGL conformance test pages (e.g. the dEQP-GLES3 JS port) against twilight in jsdom.
// Usage: node tools/cts/run-deqp.mjs <WebGL repo sdk/tests dir> <page.html>... [--timeout=ms] [--json=out.json]
import { JSDOM, VirtualConsole, ResourceLoader } from 'jsdom';
import path from 'node:path';
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';
import { GLBridge, installWebGL } from './proxy.mjs';
import { adaptDeqpFixture, adaptWebglFixture } from './deqp-fixtures.mjs';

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
const files = args.filter((a) => !a.startsWith('--')).flatMap(expand).filter((f) => !opts.filter || f.includes(opts.filter));
const timeout = +(opts.timeout ?? 600000);
const verbose = 'verbose' in opts;

// An exception escaping a page's async code (a browser would log it and go on) ends that page
// instead of the whole run.
let current = null;
for (const ev of ['uncaughtException', 'unhandledRejection']) {
  process.on(ev, (e) => {
    // (Late callbacks of a page that already ended are only logged.)
    if (!current) return void console.error(`  [after page end] ${ev}: ${String(e?.message ?? e).slice(0, 300)}`);
    current.results.errors.push(`${ev}: ${String(e?.stack ?? e).slice(0, 2000)}`);
    current.finish();
  });
}

async function runPage(file) {
  const bridge = await GLBridge.create();
  const results = { file, pass: 0, fail: 0, failures: [], done: false, errors: [], cases: new Map() };
  const vc = new VirtualConsole();
  vc.on('error', (e) => results.errors.push(String(e).slice(0, 2000)));
  vc.on('jsdomError', (e) => results.errors.push(String(e.stack ?? e).slice(0, 2000)));
  if (verbose) vc.on('log', (m) => console.log('  [page]', String(m).slice(0, 500)));
  let finished;
  const finishedP = new Promise((r) => (finished = r));
  current = { results, finish: () => finished() };
  const html = adaptWebglFixture(file, fs.readFileSync(file, 'utf8'));
  let dom = null;
  // jsdom's beforeParse only covers the top-level realm. Install the same
  // bridge in iframe realms before their first external script executes.
  const installed = new WeakSet();
  const installRealm = (window) => {
    if (installed.has(window)) return;
    installed.add(window);
    installWebGL(window, bridge);
  };
  const resources = new class extends ResourceLoader {
    fetch(url, options) {
      const realm = options.element?.ownerDocument?.defaultView;
      if (realm && options.element.localName === 'script') installRealm(realm);
      return super.fetch(url, options);
    }
  }();
  dom = new JSDOM(html, {
    url: pathToFileURL(file).href, runScripts: 'dangerously', resources, pretendToBeVisual: true, virtualConsole: vc,
    beforeParse(window) {
      installRealm(window);
      // Synchronous file:// XHRs (wtu.readFile: shader sources) are read directly; jsdom runs each in a
      // child process (~100 ms).
      const XHR = window.XMLHttpRequest;
      window.XMLHttpRequest = class extends XHR {
        open(method, url, async = true, ...rest) {
          const u = new URL(url, window.document.baseURI);
          this._syncFile = method.toUpperCase() === 'GET' && async === false && u.protocol === 'file:' ? u : null;
          if (!this._syncFile) super.open(method, url, async, ...rest);
        }
        overrideMimeType(t) { if (!this._syncFile) super.overrideMimeType(t); }
        setRequestHeader(...a) { if (!this._syncFile) super.setRequestHeader(...a); }
        send(body) {
          if (!this._syncFile) return super.send(body);
          try { this._text = fs.readFileSync(this._syncFile, 'utf8'); this._status = 200; } catch { this._text = ''; this._status = 404; }
        }
        get readyState() { return this._syncFile ? 4 : super.readyState; }
        get status() { return this._syncFile ? this._status : super.status; }
        get responseText() { return this._syncFile ? this._text : super.responseText; }
        get response() { return this._syncFile ? this._text : super.response; }
      };
      window.webglTestHarness = {
        reportResults(_p, success, msg, skipped) {
          if (skipped) return;
          if (verbose && !success) console.log('  [FAIL]', String(msg).slice(0, 300).replace(/\n/g, ' '));
          const tc = dom?.window?._currentTestName;
          if (tc) {
            const prev = results.cases.get(tc);
            results.cases.set(tc, prev === false ? false : !!success);
            if (!success) results.failures.push(`${tc}: ${String(msg).slice(0, 400)}`);
            return;
          }
          if (success) results.pass++;
          else {
            results.fail++;
            results.failures.push(String(msg).slice(0, 500));
          }
        },
        notifyFinished() {
          results.done = true;
          finished();
        },
      };
      window.requestAnimationFrame = (cb) => setTimeout(() => { window.__ctsComposite?.(); cb(Date.now()); }, 0);
      // Closure goog.require: load modules synchronously (jsdom does not order document.write scripts).
      window.CLOSURE_IMPORT_SCRIPT = (src, contents) => {
        if (contents === undefined) {
          const url = new URL(src, window.document.baseURI ?? pathToFileURL(file).href);
          contents = fs.readFileSync(url, 'utf8');
          contents += `\n//# sourceURL=${url.href}`;
        }
        window.eval(adaptDeqpFixture(src, contents));
        return true;
      };
      window.performance = performance;
    },
  });
  const t = setTimeout(finished, timeout);
  await finishedP;
  current = null;
  clearTimeout(t);
  dom.window.close();
  try {
    results.errors.push(...bridge.call(0, '__errors', [], true));
  } catch {}
  for (const v of results.cases.values()) v ? results.pass++ : results.fail++;
  results.cases = Object.fromEntries(results.cases);
  await bridge.terminate();
  return results;
}

const all = [];
for (const f of files) {
  const start = Date.now();
  const r = await runPage(path.resolve(f));
  r.ms = Date.now() - start;
  all.push(r);
  console.log(`${r.done ? '' : '[TIMEOUT] '}${path.basename(f)}: ${r.pass} passed, ${r.fail} failed (${(r.ms / 1000).toFixed(1)}s)`);
  for (const m of r.failures.slice(0, +(opts.show ?? 10))) console.log('   FAIL', m);
  for (const e of r.errors.slice(0, 5)) console.log('   ERROR', e.split('\n').slice(0, 4).join(' | '));
}
if (opts.json) fs.writeFileSync(opts.json, JSON.stringify(all, null, 1));
const p = all.reduce((s, r) => s + r.pass, 0);
const fl = all.reduce((s, r) => s + r.fail, 0);
console.log(`TOTAL: ${p} passed, ${fl} failed, ${all.filter((r) => !r.done).length} timed out`);
process.exit(0);
