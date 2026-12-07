// Runs the conformance suites (glcts: KHR-GL46, the ES lists, KHR-Single / NoContext; Piglit and its glx@ tests and dEQP-EGL
// through the native shim or the Rust libraries; the WebGL conformance pages; vitest) with a memory budget, producing the
// same result files as running each suite's runner by hand, for the TypeScript engine (default) or the Rust engine.
//
// node tools/run-suites.mjs --out <dir> [--engine ts|rust] [--suites khr,piglit,webgl] [--mem-budget-gb 20] [--dry-run]
//   --suites: khr piglit webgl (default) and es khrx egl glx webgl1 vitest; `all` = every suite.
//   KHR-GL46: --glcts <glcts binary> --cts <VK-GL-CTS> [--khr-jobs 4] [--khr-groups 'KHR-GL46.*'] [--khr-args '...']
//   ES:       [--es-lists gles2,gles3,gles31,gles2-khr,gles3-khr,gles31-khr,gles32-khr,glesext] [--es-jobs 6] [--es-args '...'] [--es-ms4 0]
//             (the dEQP multisample groups run again on a 4-sample default framebuffer, <out>/es/<list>-ms4/; --es-ms4 0 skips that)
//             (needs --glcts and --cts; dEQP lists at 256x256, Khronos lists at 64x64; <out>/es/<list>/)
//   khrx:     KHR-NoContext (--glcts-window <glcts of the CTS's x11_egl target>: Rust engine, windowed contexts on an Xvfb; needed for
//             the context flags / robustness / debug / no_error groups) and KHR-Single-GL46 [--single-list tools/glcts/lists/single46.txt] [--noctx-list tools/glcts/lists/noctx.txt]
//             (--glcts, --cts, --es-jobs; <out>/khrx/{noctx,single}/)
//   Piglit:   [--piglit-src ~/piglit/piglit-main] [--piglit-build ~/piglit/build] [--shim-lib tools/native/build]
//             [--piglit-pool 4] [--piglit-jobs 4] [--piglit-args '...'] [--piglit-isolation 1|0] [--piglit-audit 1] [--piglit-chunk 250]
//             (--piglit-isolation 0, or $PIGLIT_ISOLATION=0: the shader_runner tests of a directory share a process and the verdicts that
//             are not a pass run again one process each, an estimated 45-50 minutes for everything instead of 100; --piglit-audit: percent of the
//             passes that run again alone; --piglit-chunk: a directory of more than that many tests is split into parallel
//             chunks; see tools/native/piglit-run.sh. A proof run uses the default, one process per test.)
//   glx@:     [--piglit-glx-build ~/piglit/build-glx] [--glx-jobs 2] [--glx-args '...'] (Piglit's glx@ tests on an Xvfb, <out>/glx, glx.tsv)
//   dEQP-EGL: --deqp-egl <deqp-egl binary> [--egl-list <case list>] [--shim-lib ...] [--gles1-lib <dir>] (tools/native/egl-run.sh, <out>/egl)
//   WebGL:    --webgl-tests <WebGL repo>/sdk/tests [--webgl-jobs 2] [--webgl-lists gles3,conf2] [--webgl-args '--filter=...']
//             (suite `webgl1`: WebGL 1 conformance list, 1.0.4 -> webgl/webgl1.json; uses --webgl-jobs)
//   vitest:   [--vitest-files test/a.test.ts,test/b.test.ts]  (ts: npx vitest run; rust: crates/platform-web/js/run-vitest.sh
//             on this machine, which must be the build server; <out>/vitest/results.json)
//   [--gpu-env ~/twilight-cts/nvenv.sh] [--taskset 0,1,12-23] [--node <node binary>]
//   Rust engine (--engine rust): --rust-lib-dir <dir with libGL.so.1 libEGL.so.1 libOpenGL.so.0 libGLESv2.so.2> (glcts, Piglit,
//   dEQP-EGL, glx@; the engine runs in the test process: no server, no pool, the GPU environment goes to the tests),
//   --rust-wasm <platform_web.wasm> (WebGL pages, vitest).
//   glcts on the Rust engine (--rust-platform stock|dlopen, default stock): `stock` runs the glcts built with
//   `tools/glcts/build.sh --stock` (--glcts-stock <binary>, $GLCTS_STOCK; falls back to --glcts): the CTS's standard EGL
//   surfaceless platform on LD_LIBRARY_PATH=<--rust-lib-dir>, no twilight code in the binary; `dlopen` keeps the custom
//   platform (--glcts = the wgpu target's glcts) that dlopens libGL.so.1.
//   --dry-run: print every command (and the environment variables it changes) without running anything.
//
// Schedule: the heavy suites run one after the other in the order khr, piglit, es, khrx, egl, glx, vitest; WebGL (light: one
// small process per page; webgl, then webgl1) runs alongside them from the start. Outputs in --out:
//   khr/      tools/glcts/run.mjs output (summary.txt, results.csv, results.json, qpa/, logs/)
//   es/<list>/, khrx/noctx, khrx/single   the same per glcts run (<list> = gles2, gles3, gles31, gles2-khr-main, gles3-khr-main,
//             gles31-khr-main, gles32-khr-main, gles32-khr-glesext, as in the build server's ~/rerun-rN)
//   piglit/   Piglit results (results.json.bz2, summary.txt), piglit.tsv, piglit.stats/, piglit.log
//   glx/      Piglit glx@ results, glx.tsv, glx.stats/, glx.log
//   egl/      results.csv, summary.txt, chunk logs
//   webgl/    gles3.json / conf2.json / webgl1.json (tools/cts/run-all.mjs) and their logs
//   vitest/   results.json (vitest JSON reporter), vitest.log
//   suites.log  start / end / wall time of each suite and memory samples
// Compare two such directories (ts and rust, or any two runs): node tools/compare-engines.mjs --ts <dir> --rust <dir>.
//
// Memory: the budget covers every process of the run (cgroup memory.current of the slice this script
// runs in, e.g. `systemd-run --user --slice=builds.slice --scope`; otherwise the summed RSS of its
// process tree). Above the budget the gate file (<out>/gate) says "pause": run.mjs and run-all.mjs
// start no new glcts process / page until usage drops below 90% of the budget. Piglit is bounded by
// its pool (--piglit-pool servers, recycled above 1 GiB when idle; the Rust engine: --piglit-jobs processes).
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { SUITES } from './suite-results.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.dirname(here);
const argv = process.argv.slice(2);
const opt = (name, def) => (argv.includes(`--${name}`) ? argv[argv.indexOf(`--${name}`) + 1] : def);
const home = os.homedir();
const exp = (p) => (p ? p.replace(/^~(?=\/|$)/, home) : p);
const die = (m) => { console.error(`run-suites: ${m}`); process.exit(2); };

const dry = argv.includes('--dry-run');
const engine = opt('engine', 'ts');
if (engine !== 'ts' && engine !== 'rust') die(`--engine ts|rust (got ${engine})`);
const rustMode = engine === 'rust';
const rustLibDir = exp(opt('rust-lib-dir', ''));
const rustWasm = exp(opt('rust-wasm', ''));
const ALL = ['khr', 'piglit', 'webgl', 'webgl1', 'es', 'khrx', 'egl', 'glx', 'vitest'];

const out = path.resolve(exp(opt('out', 'suites-out')));
const suites = opt('suites', 'khr,piglit,webgl').split(',').map((s) => s.trim()).filter(Boolean).flatMap((s) => (s === 'all' ? ALL : [s]));
for (const s of suites) if (!ALL.includes(s)) die(`unknown suite ${s} (known: ${ALL.join(' ')})`);
const budget = Number(opt('mem-budget-gb', '20')) * 2 ** 30;
const node = exp(opt('node', process.execPath));
const pin = opt('taskset', '0,1,12-23');
const gpuEnvFile = exp(opt('gpu-env', fs.existsSync(path.join(home, 'twilight-cts/nvenv.sh')) ? path.join(home, 'twilight-cts/nvenv.sh') : ''));
const khrJobs = Number(opt('khr-jobs', '4'));
const esJobs = Number(opt('es-jobs', '6'));
const piglitPool = Number(opt('piglit-pool', '4'));
const piglitJobs = Number(opt('piglit-jobs', String(piglitPool)));
const glxJobs = Number(opt('glx-jobs', '2'));
const webglJobs = Number(opt('webgl-jobs', '2'));
const split = (s) => (s ? s.match(/(?:[^\s']+|'[^']*')+/g).map((a) => a.replace(/^'|'$/g, '')) : []);

if (rustMode) {
  const needLib = suites.some((s) => ['khr', 'piglit', 'es', 'khrx', 'egl', 'glx'].includes(s));
  const needWasm = suites.some((s) => ['webgl', 'webgl1', 'vitest'].includes(s));
  if (needLib && !rustLibDir) die('--engine rust needs --rust-lib-dir <dir with libGL.so.1 ...> for khr/piglit/es/khrx/egl/glx');
  if (needLib && !dry && !fs.existsSync(path.join(rustLibDir, 'libGL.so.1'))) die(`${rustLibDir}/libGL.so.1 not found`);
  if (needWasm && !rustWasm) die('--engine rust needs --rust-wasm <platform_web.wasm> for webgl/webgl1/vitest');
  if (needWasm && !dry && !fs.existsSync(rustWasm)) die(`${rustWasm} not found`);
}
if (suites.includes('egl') && !opt('deqp-egl')) die('suite egl needs --deqp-egl <deqp-egl binary>');

const mkdir = (d) => { if (!dry) fs.mkdirSync(d, { recursive: true }); };
mkdir(out);
const gateFile = path.join(out, 'gate');
if (!dry) fs.writeFileSync(gateFile, 'open\n');
const logFile = path.join(out, 'suites.log');
const log = (m) => {
  const line = `${new Date().toISOString()} ${m}\n`;
  if (dry) { process.stdout.write(line); return; }
  fs.appendFileSync(logFile, line);
  process.stderr.write(line);
};
log(`engine ${engine}${dry ? ' (dry run)' : ''}; suites ${suites.join(',')}`);

/** `export NAME=value` lines of the GPU environment script. */
function gpuEnv() {
  const env = {};
  if (!gpuEnvFile || !fs.existsSync(gpuEnvFile)) return env;
  for (const line of fs.readFileSync(gpuEnvFile, 'utf8').split('\n')) {
    const m = /^\s*export\s+(\w+)=["']?(.*?)["']?\s*$/.exec(line);
    if (m) env[m[1]] = m[2].replace(/\$HOME|\$\{HOME\}/g, home);
  }
  return env;
}

// Rough peak resident memory per process kind (GiB), for the static check below.
const EST = { khrServer: 1.5, glcts: 0.3, piglitServer: 1.2, webglPage: 1.0, rustProc: 1.0, egl: Number(process.env.EGL_JOBS ?? 2) * 4, vitest: 3 * 1.5 };
{
  let need = 0;
  const per = rustMode ? EST.rustProc : EST.khrServer + EST.glcts;
  if (suites.includes('khr')) need = Math.max(need, khrJobs * per);
  if (suites.includes('es') || suites.includes('khrx')) need = Math.max(need, esJobs * per);
  if (suites.includes('piglit')) need = Math.max(need, rustMode ? piglitJobs * EST.rustProc : piglitPool * EST.piglitServer + piglitJobs * 0.1);
  if (suites.includes('glx')) need = Math.max(need, glxJobs * EST.rustProc);
  if (suites.includes('egl')) need = Math.max(need, EST.egl);
  if (suites.includes('vitest')) need = Math.max(need, EST.vitest);
  if (suites.includes('webgl') || suites.includes('webgl1')) need += webglJobs * EST.webglPage;
  log(`suites ${suites.join(',')}: estimated peak ${need.toFixed(1)} GiB of ${(budget / 2 ** 30).toFixed(1)} GiB budget`);
  if (need * 2 ** 30 > budget) log('warning: the configured concurrency may exceed the budget (the gate will throttle glcts and WebGL)');
}

// ---------------------------------------------------------------------------
// Memory monitor and gate
function cgroupMemFile() {
  try {
    const rel = fs.readFileSync('/proc/self/cgroup', 'utf8').split('\n').find((l) => l.startsWith('0::'))?.slice(3);
    if (!rel) return null;
    // The scope this script runs in lives in a slice: count the whole slice (other runs share it).
    let dir = path.join('/sys/fs/cgroup', rel);
    if (dir.endsWith('.scope')) dir = path.dirname(dir);
    const f = path.join(dir, 'memory.current');
    return fs.existsSync(f) ? f : null;
  } catch { return null; }
}
const memFile = cgroupMemFile();
function treeRss(pid) {
  let sum = 0;
  const kids = new Map();
  for (const p of fs.readdirSync('/proc').filter((d) => /^\d+$/.test(d))) {
    try {
      const st = fs.readFileSync(`/proc/${p}/stat`, 'utf8');
      const ppid = Number(st.slice(st.lastIndexOf(')') + 2).split(' ')[1]);
      if (!kids.has(ppid)) kids.set(ppid, []);
      kids.get(ppid).push(Number(p));
    } catch { /* gone */ }
  }
  const walk = (p) => {
    try { sum += Number(/VmRSS:\s+(\d+)/.exec(fs.readFileSync(`/proc/${p}/status`, 'utf8'))?.[1] ?? 0) * 1024; } catch { /* gone */ }
    for (const k of kids.get(p) ?? []) walk(k);
  };
  walk(pid);
  return sum;
}
const memUsed = () => (memFile ? Number(fs.readFileSync(memFile, 'utf8')) : treeRss(process.pid));
let paused = false;
let peak = 0;
const monitor = dry ? null : setInterval(() => {
  const used = memUsed();
  peak = Math.max(peak, used);
  if (!paused && used > budget) {
    paused = true;
    fs.writeFileSync(gateFile, 'pause\n');
    log(`memory ${(used / 2 ** 30).toFixed(1)} GiB > budget: gate paused`);
  } else if (paused && used < 0.9 * budget) {
    paused = false;
    fs.writeFileSync(gateFile, 'open\n');
    log(`memory ${(used / 2 ** 30).toFixed(1)} GiB: gate open`);
  }
}, 2000);
const sampler = dry ? null : setInterval(() => log(`memory ${(memUsed() / 2 ** 30).toFixed(1)} GiB (${memFile ? 'cgroup' : 'process tree'})`), 300000);

// ---------------------------------------------------------------------------
/** The environment variables `env` sets or removes relative to this process (for the dry run). */
function envDiff(env) {
  const d = [];
  for (const [k, v] of Object.entries(env)) if (process.env[k] !== v) d.push(`${k}=${v}`);
  for (const k of Object.keys(process.env)) if (!(k in env)) d.push(`-${k}`);
  return d;
}
function run(name, cmd, args, opts) {
  return new Promise((resolve) => {
    const t0 = Date.now();
    log(`${name}: start: ${cmd} ${args.join(' ')}`);
    if (dry) {
      const d = envDiff(opts.env ?? process.env);
      if (d.length) log(`${name}:   env: ${d.join(' ')}`);
      log(`${name}:   cwd ${opts.cwd ?? repo}, log ${opts.log}`);
      resolve(0);
      return;
    }
    const logFd = fs.openSync(opts.log, 'a');
    const p = spawn(cmd, args, { cwd: opts.cwd ?? repo, env: opts.env ?? process.env, stdio: ['ignore', logFd, logFd] });
    fs.closeSync(logFd);
    p.on('error', (error) => {
      log(`${name}: could not start: ${error.message}`);
      process.exitCode = 1;
    });
    p.on('close', (code, signal) => {
      log(`${name}: done (exit ${code ?? signal}) in ${((Date.now() - t0) / 60000).toFixed(1)} min`);
      if (code !== 0) process.exitCode = 1;
      resolve(code);
    });
  });
}
const pinned = (args) => (pin ? ['taskset', ['-c', pin, ...args]] : [args[0], args.slice(1)]);
/** glcts and the Python/Node tools run with the GPU environment; the Rust engine needs it in the test processes themselves. */
const gpuProcessEnv = () => ({ ...process.env, ...gpuEnv() });
/** tools/glcts/run.mjs arguments choosing the engine (ts: none: the RPC server of run.mjs). */
const rustPlatform = opt('rust-platform', 'stock');
const glctsStock = exp(opt('glcts-stock', process.env.GLCTS_STOCK ?? ''));
const engineArgs = () => (rustMode
  ? ['--engine', 'rust', '--rust-lib', path.join(rustLibDir, 'libGL.so.1'), '--rust-platform', rustPlatform, ...(glctsStock ? ['--glcts-stock', glctsStock] : [])]
  : []);
/** Environment of the WebGL page processes / vitest for the Rust engine. */
const rustWebEnv = () => (rustMode ? { TWILIGHT_ENGINE: 'rust', TWILIGHT_WASM: rustWasm } : {});
const ctsPath = () => exp(opt('cts', process.env.VK_GL_CTS ?? ''));
const glctsPath = () => exp(opt('glcts', process.env.GLCTS ?? ''));

/** One glcts run (tools/glcts/run.mjs) of a case list into <out>/<sub>. */
function glctsRun(name, sub, o) {
  const args = [...(o.nodeArgs ?? []), path.join(here, 'glcts/run.mjs'), '--glcts', glctsPath(), '--cts', ctsPath(),
    ...(o.caselist ? ['--caselist', o.caselist] : []), '--groups', o.groups, ...(o.size ? ['--width', String(o.size), '--height', String(o.size)] : []),
    '--out', path.join(out, sub), '--jobs', String(o.jobs), '--gate', gateFile, ...(pin ? ['--taskset', pin] : []), ...engineArgs(), ...o.extra];
  mkdir(path.dirname(path.join(out, sub)));
  return run(name, node, args, { env: gpuProcessEnv(), log: path.join(out, `${sub}.log`) });
}

// --- KHR-GL46 ---
async function khr() {
  return glctsRun('khr', 'khr', { groups: opt('khr-groups', 'KHR-GL46.*'), size: SUITES.khr.size, jobs: khrJobs, extra: split(opt('khr-args', '')) });
}

// --- ES lists via glcts: dEQP lists 256x256, Khronos lists 64x64, results in es/<list>/ ---
const ES = {
  gles2: 'dEQP-GLES2.*', gles3: 'dEQP-GLES3.*', gles31: 'dEQP-GLES31.*',
  'gles2-khr': 'KHR-GLES2.*', 'gles3-khr': 'KHR-GLES3.*', 'gles31-khr': 'KHR-GLES31.*', 'gles32-khr': 'KHR-GLES32.*', glesext: 'KHR-GLESEXT.*',
};
// The dEQP lists run on the main configuration (rgba8888d24s8ms0: no multisampled default framebuffer); the cases that
// need one ("No multisample buffers", "Multisampled default framebuffer required") run again on a 4-sample one.
const ES_MS4 = {
  gles2: 'dEQP-GLES2.functional.multisample.*',
  gles3: 'dEQP-GLES3.functional.multisample.*',
  gles31: 'dEQP-GLES31.functional.multisample.default_framebuffer.*,dEQP-GLES31.functional.sample_shading.min_sample_shading.default_framebuffer*',
};
async function es() {
  const lists = opt('es-lists', Object.keys(ES).join(',')).split(',');
  for (const list of lists) {
    if (!ES[list]) die(`unknown --es-lists entry ${list} (known: ${Object.keys(ES).join(' ')})`);
    const s = SUITES[list]; // mustpass list, size and the es/<list> directory name of the shared result layout
    await glctsRun(`es-${list}`, path.dirname(s.results[0]), { caselist: path.join(ctsPath(), s.mustpass), groups: ES[list], size: s.size, jobs: esJobs,
      nodeArgs: ['--max-old-space-size=2048'], extra: split(opt('es-args', '')) });
  }
  if (opt('es-ms4', '1') === '0') return;
  for (const list of lists.filter((l) => ES_MS4[l])) {
    const s = SUITES[list];
    await glctsRun(`es-${list}-ms4`, `es/${list}-ms4`, { caselist: path.join(ctsPath(), s.mustpass), groups: ES_MS4[list], size: s.size, jobs: esJobs,
      nodeArgs: ['--max-old-space-size=2048'], extra: ['--config', 'rgba8888d24s8ms4', ...split(opt('es-args', ''))] });
  }
}

// --- KHR-NoContext and KHR-Single-GL46 ---
async function khrx() {
  const lists = { noctx: [opt('noctx-list', path.join(here, 'glcts/lists/noctx.txt')), 2], single: [opt('single-list', path.join(here, 'glcts/lists/single46.txt')), esJobs] };
  for (const [name, [list, jobs]] of Object.entries(lists)) {
    await glctsRun(`khrx-${name}`, path.dirname(SUITES[name].results[0]), { caselist: exp(list), groups: '*', size: SUITES[name].size, jobs,
      nodeArgs: ['--max-old-space-size=2048'], extra: [...split(opt('es-args', '')), ...(name === 'noctx' && opt('glcts-window') ? ['--glcts-window', exp(opt('glcts-window'))] : [])] });
  }
}

// --- Piglit (core + compat) ---
async function piglit() {
  const dir = path.join(out, 'piglit');
  if (!dry) fs.rmSync(dir, { recursive: true, force: true });
  const env = {
    ...process.env,
    PIGLIT_SRC: exp(opt('piglit-src', path.join(home, 'piglit/piglit-main'))),
    PIGLIT_BUILD: exp(opt('piglit-build', path.join(home, 'piglit/build'))),
    SHIM_LIB: exp(opt('shim-lib', path.join(here, 'native/build'))),
    POOL_DIR: path.join(os.tmpdir(), `twilight-suites-pool-${process.pid}`),
    POOL_SIZE: String(piglitPool),
    JOBS: String(piglitJobs),
    POOL_ARGS: opt('piglit-pool-args', '--recycle-rss-mb 1024'),
    PIGLIT_ISOLATION: opt('piglit-isolation', process.env.PIGLIT_ISOLATION ?? '1'),
    PIGLIT_AUDIT: opt('piglit-audit', process.env.PIGLIT_AUDIT ?? '1'),
    PIGLIT_CHUNK: opt('piglit-chunk', process.env.PIGLIT_CHUNK ?? '250'),
    PIN: pin,
    PATH: `${path.dirname(node)}:${process.env.PATH}`,
    ...(gpuEnvFile ? { GPU_ENV: gpuEnvFile } : {}),
    ...(rustMode ? { ENGINE: 'rust', RUST_LIB: rustLibDir } : {}),
  };
  const code = await run('piglit', 'sh', [path.join(here, 'native/piglit-run.sh'), dir, ...split(opt('piglit-args', ''))], { env, log: path.join(out, 'piglit.log') });
  await run('piglit-summary', node, [path.join(here, 'native/summarize.mjs'), '--results', dir, '--stats', `${dir}.stats`, '--tsv', path.join(out, 'piglit.tsv')], { log: path.join(out, 'piglit.log') });
  return code;
}

// --- Piglit glx@ tests (own Xvfb; DISPLAY must not be set) ---
async function glx() {
  const dir = path.join(out, 'glx');
  const env = {
    ...process.env,
    PIGLIT_SRC: exp(opt('piglit-src', path.join(home, 'piglit/piglit-main'))),
    ...(opt('piglit-glx-build') ? { PIGLIT_BUILD: exp(opt('piglit-glx-build')) } : {}),
    SHIM_LIB: exp(opt('shim-lib', path.join(here, 'native/build'))),
    MODE: 'server',
    POOL_DIR: path.join(os.tmpdir(), `twilight-suites-glxpool-${process.pid}`),
    POOL_SIZE: String(glxJobs),
    JOBS: String(glxJobs),
    PIN: pin,
    PATH: `${path.dirname(node)}:${process.env.PATH}`,
    ...(gpuEnvFile ? { GPU_ENV: gpuEnvFile } : {}),
    ...(rustMode ? { ENGINE: 'rust', RUST_LIB: rustLibDir } : {}),
  };
  delete env.DISPLAY;
  const code = await run('glx', 'sh', [path.join(here, 'native/piglit-glx.sh'), dir, ...split(opt('glx-args', ''))], { env, log: path.join(out, 'glx.log') });
  await run('glx-summary', node, [path.join(here, 'native/summarize.mjs'), '--results', dir, '--stats', `${dir}.stats`, '--tsv', path.join(out, 'glx.tsv')], { log: path.join(out, 'glx.log') });
  return code;
}

// --- dEQP-EGL (chunked; tools/native/egl-run.sh) ---
async function egl() {
  const env = {
    ...process.env,
    DEQP_EGL: exp(opt('deqp-egl')),
    MUSTPASS: path.join(ctsPath(), SUITES.egl.mustpass),
    SHIM_LIB: exp(opt('shim-lib', path.join(here, 'native/build'))),
    ...(opt('gles1-lib') ? { GLES1_LIB: exp(opt('gles1-lib')) } : {}),
    PIN: pin,
    PATH: `${path.dirname(node)}:${process.env.PATH}`,
    ...(gpuEnvFile ? { GPU_ENV: gpuEnvFile } : {}),
    ...(rustMode ? { ENGINE: 'rust', RUST_LIB: rustLibDir } : {}),
  };
  delete env.DISPLAY;
  const list = exp(opt('egl-list', path.join(here, 'glcts/lists/egl.txt')));
  return run('egl', 'bash', [path.join(here, 'native/egl-run.sh'), path.join(out, 'egl'), list], { env, log: path.join(out, 'egl.log') });
}

// --- WebGL conformance pages ---
const webglTests = () => exp(opt('webgl-tests', path.join(home, 'twilight-cts/cts/WebGL/sdk/tests')));
async function webglPages(name) {
  const tests = webglTests();
  const dir = path.join(out, 'webgl');
  mkdir(dir);
  const lists = {
    gles3: [path.join(tests, 'deqp/functional/gles3/00_test_list.txt'), '--timeout=900000'],
    conf2: [path.join(tests, 'conformance2/00_test_list.txt'), '--timeout=900000'],
    webgl1: [path.join(tests, 'conformance/00_test_list.txt'), '--webgl-version=1.0.4', '--timeout=900000'],
  };
  const env = { ...process.env, ...gpuEnv(), ...rustWebEnv() };
  const [list, ...extra] = lists[name];
  const jobs = webglJobs;
  const rustArgs = rustMode ? ['--engine=rust', `--wasm=${rustWasm}`] : [];
  const [cmd, args] = pinned([node, path.join(here, 'cts/run-all.mjs'), list, `--jobs=${jobs}`, ...extra, `--out=${path.join(dir, `${name}.json`)}`, `--gate=${gateFile}`, ...rustArgs, ...split(opt('webgl-args', ''))]);
  await run(`webgl-${name}`, cmd, args, { env, log: path.join(dir, `${name}.log`) });
}
async function webgl() {
  for (const name of suites.includes('webgl') ? opt('webgl-lists', 'gles3,conf2').split(',') : []) await webglPages(name);
  if (suites.includes('webgl1')) await webglPages('webgl1');
}

// --- vitest ---
async function vitest() {
  const dir = path.join(out, 'vitest');
  mkdir(dir);
  const files = split(opt('vitest-files', '').replace(/,/g, ' '));
  if (!rustMode) {
    const [cmd, args] = pinned([node, path.join(repo, 'node_modules/vitest/vitest.mjs'), 'run', '--reporter=json', `--outputFile=${path.join(dir, 'results.json')}`, ...files]);
    return run('vitest', cmd, args, { env: gpuProcessEnv(), log: path.join(dir, 'vitest.log') });
  }
  // run-vitest.sh (build server): vitest.rust.config.ts on the wasm through the JS facade; it writes
  // ~/port-rust/vitest-<VT_NAME>/results/vitest-<time>.json, copied here.
  const vt = 'suites';
  const env = {
    ...process.env, TWILIGHT_WASM: rustWasm, VT_NAME: vt,
    ...(!files.length && !process.env.VITEST_RUST_INCLUDE ? { VITEST_RUST_INCLUDE: 'test/**/*.test.ts' } : {}),
  };
  const code = await run('vitest', 'bash', [path.join(repo, 'crates/platform-web/js/run-vitest.sh'), repo, ...files], { env, log: path.join(dir, 'vitest.log') });
  if (dry) { log(`vitest:   then copy the newest ${path.join(home, `port-rust/vitest-${vt}/results/vitest-*.json`)} to ${path.join(dir, 'results.json')}`); return code; }
  const rd = path.join(home, `port-rust/vitest-${vt}/results`);
  const newest = fs.existsSync(rd) ? fs.readdirSync(rd).filter((f) => /^vitest-.*\.json$/.test(f)).map((f) => path.join(rd, f)).sort((a, b) => fs.statSync(b).mtimeMs - fs.statSync(a).mtimeMs)[0] : null;
  if (newest) fs.copyFileSync(newest, path.join(dir, 'results.json')); else log('vitest: no results file found');
  return code;
}

const t0 = Date.now();
const heavy = (async () => {
  if (suites.includes('khr')) await khr();
  if (suites.includes('piglit')) await piglit();
  if (suites.includes('es')) await es();
  if (suites.includes('khrx')) await khrx();
  if (suites.includes('egl')) await egl();
  if (suites.includes('glx')) await glx();
  if (suites.includes('vitest')) await vitest();
})();
const light = suites.includes('webgl') || suites.includes('webgl1') ? webgl() : Promise.resolve();
await Promise.all([heavy, light]);
clearInterval(monitor);
clearInterval(sampler);
log(`all suites done in ${((Date.now() - t0) / 60000).toFixed(1)} min${dry ? '' : `; peak memory ${(peak / 2 ** 30).toFixed(1)} GiB`}`);
