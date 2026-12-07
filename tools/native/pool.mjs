// Runs a pool of twilight native servers for many concurrent client processes (Piglit).
//
// Usage: node tools/native/pool.mjs --dir /tmp/twilight-pool --size 6 [--stats stats-dir]
//                                   [--max-clients 200] [--taskset 0,1,12-23]
// Clients use it with TWILIGHT_NATIVE_POOL=<dir>: each client process leases one server with
// flock(<dir>/<i>.lock) for its whole life (a crash releases the lease) and connects to
// <dir>/<i>.sock. Servers exit after --max-clients contexts and are restarted, as are servers
// that crash (Dawn device loss, ...). Server logs: <dir>/server-<i>.log.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const argv = process.argv.slice(2);
const arg = (name, dflt) => (argv.includes(name) ? argv[argv.indexOf(name) + 1] : dflt);
const dir = path.resolve(arg('--dir', '/tmp/twilight-pool'));
const size = Number(arg('--size', '4'));
const statsDir = arg('--stats', null);
const maxClients = arg('--max-clients', '200');
const taskset = arg('--taskset', null);
// A server whose resident memory exceeds this is killed (and restarted): some shaders make
// twilight's compiler (or Tint) use tens of GB, which would throttle the whole machine.
const rssLimit = Number(arg('--rss-limit-mb', '5120')) * 1024;
const heapMb = arg('--heap-mb', '4096');
/** Forwarded to the servers: restart an idle server above this resident size (MiB). */
const recycleMb = arg('--recycle-rss-mb', null);

fs.mkdirSync(dir, { recursive: true });
if (statsDir) fs.mkdirSync(statsDir, { recursive: true });
fs.writeFileSync(path.join(dir, 'size'), `${size}\n`);

const children = new Map();
let stopping = false;
const restarts = new Array(size).fill(0);

function start(i) {
  const sock = path.join(dir, `${i}.sock`);
  const args = [`--max-old-space-size=${heapMb}`, path.join(here, 'server.mjs'), '--socket', sock, '--max-clients', maxClients];
  if (statsDir) args.push('--stats', path.join(statsDir, `stats-${i}.jsonl`));
  if (recycleMb) args.push('--recycle-rss-mb', recycleMb);
  const log = fs.openSync(path.join(dir, `server-${i}.log`), 'a');
  const cmd = taskset ? 'taskset' : process.execPath;
  const full = taskset ? ['-c', taskset, process.execPath, ...args] : args;
  const child = spawn(cmd, full, { stdio: ['ignore', log, log] });
  fs.closeSync(log);
  children.set(i, child);
  child.on('exit', (code, sig) => {
    children.delete(i);
    if (stopping) return;
    restarts[i]++;
    if (code !== 0) console.error(`[pool] server ${i} exited (${code ?? sig}); restarting`);
    setTimeout(() => start(i), code === 0 ? 0 : 500);
  });
}

for (let i = 0; i < size; i++) start(i);

function rssKb(pid) {
  try { return Number(/VmRSS:\s+(\d+)/.exec(fs.readFileSync(`/proc/${pid}/status`, 'utf8'))?.[1] ?? 0); } catch { return 0; }
}
setInterval(() => {
  for (const [i, child] of children) {
    const rss = rssKb(child.pid);
    if (rss > rssLimit) {
      let client = '?';
      try { client = fs.readFileSync(path.join(dir, `${i}.sock.client`), 'utf8').trim(); } catch { /* none */ }
      const line = `${new Date().toISOString()} server ${i} (pid ${child.pid}) killed: RSS ${Math.round(rss / 1024)} MiB > ${rssLimit / 1024} MiB; client ${client}\n`;
      fs.appendFileSync(path.join(dir, 'kills.log'), line);
      if (statsDir) fs.appendFileSync(path.join(statsDir, 'kills.log'), line);
      child.kill('SIGKILL');
    }
  }
}, 1000);
console.error(`[pool] ${size} servers in ${dir}`);

const stop = () => {
  stopping = true;
  for (const c of children.values()) c.kill('SIGTERM');
  setTimeout(() => {
    for (const c of children.values()) c.kill('SIGKILL');
    process.exit(0);
  }, 1500);
};
process.on('SIGINT', stop);
process.on('SIGTERM', stop);
setInterval(() => fs.writeFileSync(path.join(dir, 'restarts'), restarts.join(' ') + '\n'), 10000).unref?.();
setInterval(() => {}, 1 << 30);
