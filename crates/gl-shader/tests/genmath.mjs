// Generates test vectors of V8's Math.* for the Rust jsmath port: <out>/<fn>.bin = records of f64 LE:
// [x, result] (unary) or [x, y, result] (binary), result bits exactly as Math.* returned them.
import fs from 'node:fs';

const out = process.argv[2];
const N = Number(process.argv[3] ?? 200000);
fs.mkdirSync(out, { recursive: true });

let s = 0x9e3779b97f4a7c15n;
function rnd64() {
  s ^= s << 13n; s &= 0xffffffffffffffffn;
  s ^= s >> 7n;
  s ^= s << 17n; s &= 0xffffffffffffffffn;
  return s;
}
const u = () => Number(rnd64() >> 11n) / 2 ** 53;
const f64buf = new Float64Array(1);
const u64buf = new BigUint64Array(f64buf.buffer);
function fromBits(b) { u64buf[0] = b; return f64buf[0]; }

const EDGE = [0, -0, 1, -1, 0.5, -0.5, 2, -2, Infinity, -Infinity, NaN, Math.PI, -Math.PI, Math.PI / 2, Math.PI / 4, 3 * Math.PI / 2, 2 * Math.PI,
  1e-300, -1e-300, 5e-324, -5e-324, 2.2250738585072014e-308, 1.7976931348623157e308, -1.7976931348623157e308, 710, -745, 709.78, -708.4, 1e22, 1e-10, 1e-5, 20, 22, 36.7, 37, 0.1, 0.3, 1.5,
  Math.fround(0.1), Math.fround(1 / 3), 2 ** 20 * Math.PI, 2 ** 30, 2 ** 53, 2 ** -27, 2 ** -28, 2 ** -54, 2 ** -55, 1 - 2 ** -53, 1 + 2 ** -52];
for (let i = -70; i <= 70; i++) EDGE.push(i, i + 0.5, i / 8, i / 3);
for (let k = -1074; k <= 1023; k += 7) EDGE.push(2 ** k, -(2 ** k));

function sample() {
  const r = u();
  if (r < 0.04) return EDGE[Math.floor(u() * EDGE.length)];
  if (r < 0.14) return Math.fround((u() - 0.5) * 20);
  if (r < 0.22) return Math.fround((u() - 0.5) * 200);
  if (r < 0.28) return Math.fround((u() - 0.5) * 4);
  if (r < 0.32) return Math.fround(u() * 2 ** (Math.floor(u() * 60) - 30)) * (u() < 0.5 ? -1 : 1);
  if (r < 0.40) return (u() - 0.5) * 2.4;
  if (r < 0.50) return (u() - 0.5) * 8;
  if (r < 0.58) return (u() - 0.5) * 2000;
  if (r < 0.64) return Math.floor((u() - 0.5) * 64);
  if (r < 0.70) return u() * 710 * (u() < 0.8 ? 1 : -1);
  if (r < 0.78) return Math.exp((u() - 0.5) * 60) * (u() < 0.3 ? -1 : 1);
  if (r < 0.84) return (u() - 0.5) * 2 * Math.PI * Math.floor(1 + u() * 100000);
  if (r < 0.88) return 1 + (u() - 0.5) * 1e-3;
  if (r < 0.91) return Math.floor(u() * 1000) * Math.PI / 4 + (u() - 0.5) * 1e-6;
  const x = fromBits(rnd64());
  return x;
}

const unary = {
  sin: Math.sin, cos: Math.cos, tan: Math.tan, asin: Math.asin, acos: Math.acos, atan: Math.atan,
  sinh: Math.sinh, cosh: Math.cosh, tanh: Math.tanh, asinh: Math.asinh, acosh: Math.acosh, atanh: Math.atanh,
  exp: Math.exp, log: Math.log, log2: Math.log2, exp2: (x) => 2 ** x,
  log1p: Math.log1p, expm1: Math.expm1, log10: Math.log10, cbrt: Math.cbrt,
};
const binary = { atan2: Math.atan2, pow: Math.pow };

for (const [name, fn] of Object.entries(unary)) {
  const a = new Float64Array(N * 2);
  for (let i = 0; i < N; i++) {
    const x = sample();
    a[2 * i] = x;
    a[2 * i + 1] = fn(x);
  }
  fs.writeFileSync(`${out}/${name}.bin`, Buffer.from(a.buffer));
}
for (const [name, fn] of Object.entries(binary)) {
  const a = new Float64Array(N * 3);
  for (let i = 0; i < N; i++) {
    let x = sample();
    let y = sample();
    if (name === 'pow' && u() < 0.4) y = Math.fround((u() - 0.5) * 20);
    if (name === 'pow' && u() < 0.1) y = Math.floor((u() - 0.5) * 40);
    if (name === "pow" && u() < 0.5) x = Math.abs(x);
    a[3 * i] = x;
    a[3 * i + 1] = y;
    a[3 * i + 2] = fn(x, y);
  }
  fs.writeFileSync(`${out}/${name}.bin`, Buffer.from(a.buffer));
}
console.log('done', N);
