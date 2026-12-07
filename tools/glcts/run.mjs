// Runs glcts test groups against twilight and summarizes the results.
//
// node tools/glcts/run.mjs --glcts <build>/external/openglcts/modules/glcts --cts <VK-GL-CTS> \
//      [--groups 'KHR-GL46.*'] [--caselist file] [--out dir] [--jobs 4] [--chunk 1000] [--chunk-seconds 90]
//      [--case-timeout 60] [--slow-timeout 900] [--durations tools/glcts/durations.txt] [--gate file]
//      [--engine ts|rust] [--rust-lib <libGL.so.1 or the directory containing it>]
//      [--rust-platform stock|dlopen] [--glcts-stock <glcts built with build.sh --stock>]
//
// Engines (--engine):
//   ts (default)  each worker owns a server.mjs process (one Dawn device, the TS engine) that glcts reaches through
//                 the RPC bridge (Unix socket); servers are restarted after a crash and recycled regularly.
//   rust          the Rust engine, two platforms (--rust-platform):
//     stock (default)  the glcts built with `tools/glcts/build.sh --stock` (--glcts-stock, $GLCTS_STOCK; --glcts when
//                 neither is given): the CTS's standard EGL surfaceless / pbuffer platform, no twilight code in the binary.
//                 The only engine selection is LD_LIBRARY_PATH=<the --rust-lib directory> (libEGL.so.1, libGLESv2.so.2, ...
//                 are the Rust libraries); the surface type is pbuffer (the surfaceless platform has no windows).
//     dlopen      glcts dlopens the libGL.so.1 given by --rust-lib (a file, or a directory with a
//                 libGL.so.1) in-process. No server.mjs, no sockets, no recycling. Every glcts process gets
//                 TWILIGHT_GLCTS_ENGINE=rust, TWILIGHT_RUST_LIBGL=<full path> and the library's directory first in
//                 LD_LIBRARY_PATH (Dawn's libwebgpu_dawn.so is found through the library's rpath). The rest of the
//                 environment (e.g. ~/twilight-cts/nvenv.sh's GPU variables) passes through unchanged.
//
// glcts processes that stop early (crash, abort after a failed state reset, watchdog) are
// restarted after the last finished case; the case in flight is recorded as Crash/Timeout.
//
// Chunks hold consecutive cases of one group, at most --chunk cases and about --chunk-seconds of
// estimated run time (durations of the slow cases from --durations, measured in an earlier run;
// unlisted cases count as --default-duration). Chunks run longest first. A case may run for
// --case-timeout seconds without progress; known-slow cases ("slow lane") get --slow-factor times
// their measured duration, up to --slow-timeout. With --gate, no glcts is launched while that file
// contains "pause" (memory budget of tools/run-suites.mjs).
// Outputs in --out: summary.txt, failures.txt, results.csv, results.json, qpa/*.qpa, logs/*.log.
import { execSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const opt = (name, def) => (args.includes(`--${name}`) ? args[args.indexOf(`--${name}`) + 1] : def);
const has = (name) => args.includes(`--${name}`);

const engine = opt('engine', 'ts');
const rust = engine === 'rust';
const rustPlatform = opt('rust-platform', 'stock');
if (rust && rustPlatform !== 'stock' && rustPlatform !== 'dlopen') {
  console.error(`unknown --rust-platform ${rustPlatform} (stock or dlopen)`);
  process.exit(2);
}
const stock = rust && rustPlatform === 'stock';
// --glcts-window <glcts built for the CTS's x11_egl target> (stock only): windowed contexts (--deqp-surface-type=window; the
// KHR-NoContext cases of the context flags / robustness / debug groups create their own windowed contexts, which the
// surfaceless stock platform refuses) on an Xvfb started here unless DISPLAY is set. Same libEGL.so.1 etc. (--rust-lib).
const windowGlcts = stock ? opt('glcts-window', process.env.GLCTS_WINDOW ?? '') : '';
const glcts = windowGlcts ? path.resolve(windowGlcts) : path.resolve(stock ? opt('glcts-stock', process.env.GLCTS_STOCK ?? opt('glcts', process.env.GLCTS ?? '')) : opt('glcts', process.env.GLCTS ?? ''));
const ctsDir = opt('cts', process.env.VK_GL_CTS ?? '');
const outDir = path.resolve(opt('out', 'cts-out-gl46'));
const jobs = Number(opt('jobs', '4'));
const chunkSize = Number(opt('chunk', '1000'));
const chunkSeconds = Number(opt('chunk-seconds', '90'));
const caseTimeout = Number(opt('case-timeout', '60')) * 1000;
const slowTimeout = Number(opt('slow-timeout', '900')) * 1000;
const slowFactor = Number(opt('slow-factor', '4'));
const defaultDuration = Number(opt('default-duration', '0.1'));
const durationsFile = opt('durations', path.join(here, 'durations.txt'));
const gateFile = opt('gate', '');
const width = opt('width', '64');
const height = opt('height', '64');
const config = opt('config', 'rgba8888d24s8ms0');
const groups = opt('groups', 'KHR-GL46.*').split(',').map((s) => s.trim()).filter(Boolean);
const mustpass = opt('caselist', ctsDir ? path.join(ctsDir, 'external/openglcts/data/gl_cts/data/mustpass/gl/khronos_mustpass/4.6.1.x/gl46-main.txt') : '');
const node = opt('node', process.execPath);
const summarizeOnly = has('summarize');
const pin = opt('taskset', process.env.GLCTS_TASKSET ?? '');
let windowDisplay = process.env.DISPLAY;
if (windowGlcts && !windowDisplay) {
  const enter = path.join(process.env.HOME ?? '', 'hosttools/enter');
  const num = 200 + (process.pid % 700);
  const xargs = [`:${num}`, '-screen', '0', '1280x1024x24', '-nolisten', 'tcp'];
  const xp = fs.existsSync(enter) ? spawn(enter, ['Xvfb', ...xargs], { detached: true, stdio: 'ignore' }) : spawn('Xvfb', xargs, { detached: true, stdio: 'ignore' });
  xp.unref();
  process.on('exit', () => { try { process.kill(-xp.pid); } catch { /* gone */ } });
  windowDisplay = `:${num}`;
  execSync('sleep 3');
}
const serverRecycle = Number(opt('server-recycle', '100'));
if (engine !== 'ts' && !rust) {
  console.error(`unknown --engine ${engine} (ts or rust)`);
  process.exit(2);
}
let rustLib = '';
if (rust && !has('summarize')) {
  const given = opt('rust-lib', process.env.TWILIGHT_RUST_LIBGL ?? '');
  rustLib = given && fs.existsSync(given) && fs.statSync(given).isDirectory() ? path.join(given, 'libGL.so.1') : given;
  if (!rustLib || !fs.existsSync(rustLib)) {
    console.error('--engine rust needs --rust-lib <path to libGL.so.1 or its directory> (not found: ' + rustLib + ')');
    process.exit(2);
  }
  rustLib = path.resolve(rustLib);
}

if (!summarizeOnly && (!fs.existsSync(glcts) || !mustpass || !fs.existsSync(mustpass))) {
  console.error('usage: run.mjs --glcts <path to glcts> (--cts <VK-GL-CTS> | --caselist <file>) [--groups pat,...] [--out dir] [--jobs n]');
  process.exit(2);
}
for (const d of ['qpa', 'logs', 'lists']) fs.mkdirSync(path.join(outDir, d), { recursive: true });

const globRe = (g) => new RegExp('^' + g.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*').replace(/\?/g, '.') + '(\\..*)?$');
const groupRes = groups.map(globRe);

// ---------------------------------------------------------------------------
// QPA parsing
// ---------------------------------------------------------------------------
const unxml = (t) => t.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&apos;/g, "'").replace(/&amp;/g, '&');
// A generic result message ("Fail") is completed with the most telling <Text> line of the log.
function describe(status, detail, body) {
  detail = unxml(detail);
  if (status === 'Pass' || status === 'NotSupported' || (detail && detail !== status && detail.length > 12)) return detail;
  const texts = [...body.matchAll(/<Text>([\s\S]*?)<\/Text>/g)].map((m) => unxml(m[1]).trim()).filter(Boolean);
  const pick = texts.find((t) => /fail|error|invalid|mismatch|expected|wrong|incorrect|not /i.test(t)) ?? texts[texts.length - 1];
  return pick ? `${detail}: ${pick.slice(0, 300)}` : detail;
}

function parseQpa(text) {
  const done = new Map();
  let inFlight = null;
  const re = /^#beginTestCaseResult (\S+)[^\n]*\n([\s\S]*?)(?=^#beginTestCaseResult |^#endTestCaseResult|^#terminateTestCaseResult|^#endSession|(?![\s\S]))(#endTestCaseResult|#terminateTestCaseResult ?(\w*)|)/gm;
  for (const m of text.matchAll(re)) {
    const [, name, body, end, reason] = m;
    const r = body.match(/<Result StatusCode="([^"]+)">([\s\S]*?)<\/Result>/);
    if (end === '#endTestCaseResult' && r) done.set(name, { status: r[1], detail: describe(r[1], r[2].trim(), body) });
    else if (end.startsWith('#terminate')) done.set(name, { status: reason || 'Crash', detail: 'terminated by glcts' + (r ? `: ${r[2].trim()}` : '') });
    else if (r) done.set(name, { status: r[1], detail: r[2].trim() });
    else inFlight = name;
  }
  return { done, inFlight: inFlight && !done.has(inFlight) ? inFlight : null };
}

// ---------------------------------------------------------------------------
// Workers
// ---------------------------------------------------------------------------
const results = new Map();
let serverRestarts = 0;
let glctsLaunches = 0;
let lastProgress = 0;

function startServer(w) {
  const sock = `/tmp/twilight-glcts-${process.pid}-${w.id}.sock`;
  const log = fs.openSync(path.join(outDir, 'logs', `server-${w.id}.log`), 'a');
  const cmd = pin ? 'taskset' : node;
  const cargs = [...(pin ? ['-c', pin, node] : []), path.join(here, 'server.mjs'), '--socket', sock];
  const p = spawn(cmd, cargs, { stdio: ['ignore', log, log, 'ipc'] });
  fs.closeSync(log);
  w.sock = sock;
  w.server = p;
  w.serverDead = false;
  w.launches = 0;
  p.on('exit', () => { if (w.server === p) w.serverDead = true; });
  return new Promise((resolve) => {
    const t = setTimeout(() => resolve(false), 60000);
    p.on('message', (m) => { if (m === 'ready') { clearTimeout(t); resolve(true); } });
    p.on('exit', () => { clearTimeout(t); resolve(false); });
  });
}

function stopServer(w) {
  if (w.server && !w.serverDead) w.server.kill('SIGKILL');
  w.server = null;
}

/** Wait while the memory gate is closed. */
async function gate() {
  if (!gateFile) return;
  for (;;) {
    let v = '';
    try { v = fs.readFileSync(gateFile, 'utf8'); } catch { /* open */ }
    if (!v.startsWith('pause')) return;
    await new Promise((r) => setTimeout(r, 2000));
  }
}

function runGlcts(w, cases, tag, timeoutMs) {
  const list = path.join(outDir, 'lists', `${tag}.txt`);
  const qpa = path.join(outDir, 'qpa', `${tag}.qpa`);
  fs.writeFileSync(list, cases.join('\n') + '\n');
  const log = fs.openSync(path.join(outDir, 'logs', `glcts-${w.id}.log`), 'a');
  // Copy-image verification renders 65-pixel images into a randomized grid. A smaller surface gives
  // the CTS a zero-column grid and divides by zero before it can verify the implementation.
  const copyImage = cases.some((c) => /^dEQP-GLES31\.functional\.copy_image\./.test(c));
  const surfaceWidth = copyImage ? Math.max(Number(width), 256) : width;
  const surfaceHeight = copyImage ? Math.max(Number(height), 256) : height;
  const gargs = [`--deqp-caselist-file=${list}`, `--deqp-log-filename=${qpa}`, `--deqp-surface-width=${surfaceWidth}`, `--deqp-surface-height=${surfaceHeight}`,
    `--deqp-gl-config-name=${config}`, `--deqp-surface-type=${stock && !windowGlcts ? 'pbuffer' : 'window'}`, '--deqp-screen-rotation=unspecified', '--deqp-log-images=disable',
    '--deqp-log-shader-sources=disable', '--deqp-watchdog=disable', ...(process.env.GLCTS_EXTRA_ARGS ? process.env.GLCTS_EXTRA_ARGS.split(/\s+/) : [])];
  // (The x11_egl build needs the X11 libraries of the build server's ~/hosttools sandbox.)
  const enter = windowGlcts && fs.existsSync(path.join(process.env.HOME ?? '', 'hosttools/enter')) ? [path.join(process.env.HOME, 'hosttools/enter')] : [];
  const cmd = pin ? 'taskset' : enter.length ? enter[0] : glcts;
  const cargs = pin ? ['-c', pin, ...enter, glcts, ...gargs] : enter.length ? [glcts, ...gargs] : gargs;
  glctsLaunches++;
  w.launches++;
  const env = stock
    ? { ...process.env, ...(windowGlcts ? { DISPLAY: windowDisplay } : {}), LD_LIBRARY_PATH: [path.dirname(rustLib), process.env.LD_LIBRARY_PATH].filter(Boolean).join(':') }
    : rust
    ? {
        ...process.env,
        TWILIGHT_GLCTS_ENGINE: 'rust',
        TWILIGHT_RUST_LIBGL: rustLib,
        // Our directory first: the GPU environment's LD_LIBRARY_PATH must not shadow libGL.so.1.
        LD_LIBRARY_PATH: [path.dirname(rustLib), process.env.LD_LIBRARY_PATH].filter(Boolean).join(':'),
      }
    : { ...process.env, TWILIGHT_GLCTS_SOCKET: w.sock };
  const p = spawn(cmd, cargs, { cwd: path.dirname(glcts), stdio: ['ignore', 'pipe', 'pipe'], env });
  let tail = '';
  const onOut = (d) => { fs.writeSync(log, d); tail = (tail + d.toString('latin1')).slice(-8192); };
  p.stdout.on('data', onOut);
  p.stderr.on('data', onOut);
  return new Promise((resolve) => {
    let lastSize = -1;
    let lastChange = Date.now();
    let timedOut = false;
    const timer = setInterval(() => {
      let size = 0;
      try { size = fs.statSync(qpa).size; } catch { /* not yet */ }
      if (size !== lastSize) { lastSize = size; lastChange = Date.now(); }
      if (Date.now() - lastChange > timeoutMs || w.serverDead) { timedOut = !w.serverDead; p.kill('SIGKILL'); }
    }, 1000);
    p.on('close', (code, signal) => {
      clearInterval(timer);
      fs.closeSync(log);
      const fatal = (tail.match(/(FATAL ERROR: [^\n]*|twilight bridge: [^\n]*)/) || [])[1] ?? null;
      let text = '';
      try { text = fs.readFileSync(qpa, 'latin1'); } catch { /* none */ }
      resolve({ ...parseQpa(text), code, signal, timedOut, fatal });
    });
  });
}

async function worker(w, queue) {
  if (!rust && !(await startServer(w))) throw new Error('server failed to start');
  let part = 0;
  while (queue.length) {
    const chunk = queue.shift();
    let remaining = chunk.cases;
    while (remaining.length) {
      // Each GL46 context registers a device listener that keeps it alive: recycle the server regularly.
      if (!rust && w.server && w.launches >= serverRecycle) stopServer(w);
      if (!rust && (w.serverDead || !w.server)) {
        stopServer(w);
        serverRestarts++;
        if (!(await startServer(w))) throw new Error('server failed to restart');
      }
      await gate();
      const r = await runGlcts(w, remaining, `${chunk.tag}-${part++}`, chunk.timeout);
      for (const [c, v] of r.done) results.set(c, v);
      if (r.inFlight) {
        const why = r.timedOut ? 'Timeout' : 'Crash';
        results.set(r.inFlight, { status: why, detail: `${why.toLowerCase()} (exit ${r.code ?? r.signal})${w.serverDead ? ', server died' : ''}${r.fatal ? ': ' + r.fatal : ''}` });
        // The server may be stuck awaiting GPU work for the killed client: start a fresh one.
        if (!rust) stopServer(w);
      }
      const next = remaining.filter((c) => !results.has(c));
      if (next.length === remaining.length) {
        // No progress and nothing in flight: glcts could not start a case (e.g. context creation failed).
        results.set(next[0], { status: 'Crash', detail: `no test started (exit ${r.code ?? r.signal})${r.fatal ? ': ' + r.fatal : ''}` });
        next.shift();
        if (!rust) stopServer(w);
      }
      remaining = next;
      if (Date.now() - lastProgress > 10000) {
        lastProgress = Date.now();
        process.stderr.write(`[run] ${results.size}/${total} cases done, ${rust ? 'rust engine' : serverRestarts + ' server restarts'}, ${glctsLaunches} glcts launches\n`);
      }
    }
  }
  stopServer(w);
}

// ---------------------------------------------------------------------------
// Summary
// ---------------------------------------------------------------------------
const STATUS_ORDER = ['Pass', 'Fail', 'NotSupported', 'QualityWarning', 'CompatibilityWarning', 'InternalError', 'ResourceError', 'Crash', 'Timeout', 'Waiver', 'NotRun'];
function groupOf(c) {
  const p = c.split('.');
  return p.slice(0, 2).join('.');
}
function summarize(cases) {
  const byGroup = new Map();
  const totals = Object.fromEntries(STATUS_ORDER.map((s) => [s, 0]));
  for (const c of cases) {
    const r = results.get(c) ?? { status: 'NotRun', detail: '' };
    const g = groupOf(c);
    if (!byGroup.has(g)) byGroup.set(g, Object.fromEntries(STATUS_ORDER.map((s) => [s, 0])));
    const row = byGroup.get(g);
    row[r.status] = (row[r.status] ?? 0) + 1;
    totals[r.status] = (totals[r.status] ?? 0) + 1;
  }
  const cols = STATUS_ORDER.filter((s) => totals[s] > 0);
  const fmtRow = (name, row) => {
    const n = cols.reduce((a, s) => a + (row[s] ?? 0), 0);
    const ran = n - (row.NotSupported ?? 0) - (row.NotRun ?? 0);
    const rate = ran > 0 ? ((100 * (row.Pass ?? 0)) / ran).toFixed(1) + '%' : '-';
    return [name.padEnd(58), String(n).padStart(6), ...cols.map((s) => String(row[s] ?? 0).padStart(Math.max(6, s.length + 1))), rate.padStart(8)].join(' ');
  };
  let out = `twilight glcts run: ${new Date().toISOString()}\ncases: ${cases.length}, groups: ${groups.join(',')}, engine ${engine}, config ${config} ${width}x${height}\n\n`;
  out += [''.padEnd(58), 'total'.padStart(6), ...cols.map((s) => s.padStart(Math.max(6, s.length + 1))), 'pass%'.padStart(8)].join(' ') + '\n';
  for (const [g, row] of [...byGroup].sort()) out += fmtRow(g, row) + '\n';
  out += fmtRow('TOTAL', totals) + '\n';
  out += '\n(pass% = Pass / (cases run, excluding NotSupported))\n';

  // Failure clusters: identical result messages with numbers removed.
  const clusters = new Map();
  let failures = '';
  for (const c of cases) {
    const r = results.get(c);
    if (!r || r.status === 'Pass' || r.status === 'NotSupported') continue;
    failures += `${c}\t${r.status}\t${r.detail.replace(/\s+/g, ' ').slice(0, 300)}\n`;
    const key = `${groupOf(c)} | ${r.status}: ${r.detail.replace(/\s+/g, ' ').replace(/-?\d+(\.\d+)?/g, '#').slice(0, 120)}`;
    clusters.set(key, (clusters.get(key) ?? 0) + 1);
  }
  out += '\nLargest failure clusters (group | status: message):\n';
  for (const [k, n] of [...clusters].sort((a, b) => b[1] - a[1]).slice(0, 60)) out += `${String(n).padStart(6)}  ${k}\n`;
  // GL errors raised by twilight (expected ones from negative tests included) and bridge exceptions.
  const glerr = new Map();
  const missing = new Set();
  try {
    for (const f of fs.readdirSync(path.join(outDir, 'logs')).filter((f) => f.startsWith('server-'))) {
      for (const line of fs.readFileSync(path.join(outDir, 'logs', f), 'latin1').split('\n')) {
        const m = line.match(/^\[glerr\] (\d+)\t(.*)$/);
        if (m) glerr.set(m[2], (glerr.get(m[2]) ?? 0) + Number(m[1]));
        const t = line.match(/^\[bridge\] (not implemented by twilight: \w+|\w+ threw: .*)$/);
        if (t) missing.add(t[1].slice(0, 200));
      }
    }
  } catch { /* no logs */ }
  out += '\nMost frequent GL errors raised by twilight (all contexts):\n';
  for (const [k, n] of [...glerr].sort((a, b) => b[1] - a[1]).slice(0, 40)) out += `${String(n).padStart(8)}  ${k}\n`;
  if (missing.size) out += '\nBridge-level problems:\n' + [...missing].sort().map((m) => `  ${m}\n`).join('');
  fs.writeFileSync(path.join(outDir, 'summary.txt'), out);
  fs.writeFileSync(path.join(outDir, 'failures.txt'), failures);
  fs.writeFileSync(path.join(outDir, 'results.csv'), 'case,status,detail\n' + cases.map((c) => {
    const r = results.get(c) ?? { status: 'NotRun', detail: '' };
    return `${c},${r.status},"${r.detail.replace(/"/g, "'").replace(/\s+/g, ' ').slice(0, 300)}"`;
  }).join('\n') + '\n');
  fs.writeFileSync(path.join(outDir, 'results.json'), JSON.stringify(Object.fromEntries(cases.map((c) => [c, results.get(c) ?? { status: 'NotRun', detail: '' }]))));
  return out;
}

// ---------------------------------------------------------------------------
let total = 0;
let cases;
if (summarizeOnly) {
  const prev = JSON.parse(fs.readFileSync(path.join(outDir, 'results.json'), 'utf8'));
  for (const [c, v] of Object.entries(prev)) if (v.status !== 'NotRun') results.set(c, v);
  for (const f of fs.readdirSync(path.join(outDir, 'qpa'))) for (const [c, v] of parseQpa(fs.readFileSync(path.join(outDir, 'qpa', f), 'latin1')).done) results.set(c, v);
  cases = Object.keys(prev);
} else {
  cases = fs.readFileSync(mustpass, 'utf8').split('\n').map((s) => s.trim()).filter((c) => c && groupRes.some((re) => re.test(c)));
  total = cases.length;
  console.error(`[run] ${total} cases from ${mustpass}, ${jobs} workers`);
  // Chunks never straddle groups so a chunk's failures stay local.
  const durations = new Map();
  if (durationsFile && fs.existsSync(durationsFile)) {
    for (const line of fs.readFileSync(durationsFile, 'utf8').split('\n')) {
      const m = /^([\d.]+)\s+(\S+)/.exec(line);
      if (m) durations.set(m[2], Number(m[1]));
    }
  }
  const est = (c) => durations.get(c) ?? defaultDuration;
  const queue = [];
  let n = 0;
  for (let i = 0; i < cases.length;) {
    const g = groupOf(cases[i]);
    let j = i;
    let sum = 0;
    while (j < cases.length && j - i < chunkSize && groupOf(cases[j]) === g && (j === i || sum + est(cases[j]) <= chunkSeconds)) sum += est(cases[j++]);
    const slowest = Math.max(...cases.slice(i, j).map((c) => durations.get(c) ?? 0));
    const timeout = Math.min(slowTimeout, Math.max(caseTimeout, slowFactor * slowest * 1000));
    queue.push({ tag: `c${String(n++).padStart(4, '0')}`, cases: cases.slice(i, j), est: sum, timeout });
    i = j;
  }
  // Longest chunks first (the slow lane: chunks with long timeouts start right away).
  queue.sort((a, b) => b.est - a.est);
  console.error(`[run] ${queue.length} chunks, estimated ${(queue.reduce((a, c) => a + c.est, 0) / 60).toFixed(0)} min of cases, ${queue.filter((c) => c.timeout > caseTimeout).length} slow-lane chunks`);
  const t0 = Date.now();
  const workers = Array.from({ length: jobs }, (_, id) => ({ id }));
  const tick = setInterval(() => summarize(cases), 60000);
  await Promise.all(workers.map((w) => worker(w, queue)));
  clearInterval(tick);
  process.stderr.write(`\n[run] finished in ${((Date.now() - t0) / 60000).toFixed(1)} min\n`);
}
console.log(summarize(cases));
