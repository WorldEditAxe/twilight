// Numbers the scene is built from: a seeded random generator, value noise, quaternions. (Matrices come from
// '@worldeditaxe/twilight-web/math'.)

export type Vec3 = [number, number, number];
export type Quat = [number, number, number, number];

export const clamp = (v: number, lo: number, hi: number): number => (v < lo ? lo : v > hi ? hi : v);
export const mix = (a: number, b: number, t: number): number => a + (b - a) * t;
export const saturate = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v);
export function smoothstep(a: number, b: number, x: number): number {
	const t = saturate((x - a) / (b - a));
	return t * t * (3 - 2 * t);
}

/** A small fast generator (mulberry32): the same seed always gives the same valley. */
export class Random {
	constructor(private state: number) {}
	next(): number {
		let t = (this.state += 0x6d2b79f5);
		t = Math.imul(t ^ (t >>> 15), t | 1);
		t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	}
	range(a: number, b: number): number {
		return a + (b - a) * this.next();
	}
	/** -1..1 */
	signed(): number {
		return this.next() * 2 - 1;
	}
	int(n: number): number {
		return Math.floor(this.next() * n);
	}
	/** Roughly normal, -1..1 (the mean of three). */
	bell(): number {
		return (this.next() + this.next() + this.next()) * (2 / 3) - 1;
	}
	unitVector(): Vec3 {
		const z = this.signed(), a = this.next() * Math.PI * 2, r = Math.sqrt(1 - z * z);
		return [r * Math.cos(a), z, r * Math.sin(a)];
	}
}

export function hash2(x: number, y: number): number {
	let h = Math.imul(x | 0, 374761393) ^ Math.imul(y | 0, 668265263);
	h = Math.imul(h ^ (h >>> 13), 1274126177);
	return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

/** Value noise, 0..1, smooth. */
export function noise2(x: number, y: number): number {
	const xi = Math.floor(x), yi = Math.floor(y);
	const fx = x - xi, fy = y - yi;
	const u = fx * fx * (3 - 2 * fx), v = fy * fy * (3 - 2 * fy);
	const a = hash2(xi, yi), b = hash2(xi + 1, yi), c = hash2(xi, yi + 1), d = hash2(xi + 1, yi + 1);
	return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}

/** Fractal noise, about -1..1. */
export function fbm2(x: number, y: number, octaves: number): number {
	let sum = 0, amp = 0.5, norm = 0;
	for (let i = 0; i < octaves; i++) {
		sum += (noise2(x, y) * 2 - 1) * amp;
		norm += amp;
		amp *= 0.5;
		// Rotate between octaves so the lattice does not show.
		const nx = x * 1.6 + y * 1.2 + 17.3, ny = y * 1.6 - x * 1.2 + 5.1;
		x = nx;
		y = ny;
	}
	return sum / norm;
}

export function hash3(x: number, y: number, z: number): number {
	let h = Math.imul(x | 0, 374761393) ^ Math.imul(y | 0, 668265263) ^ Math.imul(z | 0, 1440662683);
	h = Math.imul(h ^ (h >>> 13), 1274126177);
	return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

export function noise3(x: number, y: number, z: number): number {
	const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z);
	const fx = x - xi, fy = y - yi, fz = z - zi;
	const u = fx * fx * (3 - 2 * fx), v = fy * fy * (3 - 2 * fy), w = fz * fz * (3 - 2 * fz);
	const l = (a: number, b: number, t: number) => a + (b - a) * t;
	return l(
		l(l(hash3(xi, yi, zi), hash3(xi + 1, yi, zi), u), l(hash3(xi, yi + 1, zi), hash3(xi + 1, yi + 1, zi), u), v),
		l(l(hash3(xi, yi, zi + 1), hash3(xi + 1, yi, zi + 1), u), l(hash3(xi, yi + 1, zi + 1), hash3(xi + 1, yi + 1, zi + 1), u), v),
		w
	);
}

export function fbm3(x: number, y: number, z: number, octaves: number): number {
	let sum = 0, amp = 0.5, norm = 0, f = 1;
	for (let i = 0; i < octaves; i++) {
		sum += (noise3(x * f + i * 7.1, y * f + i * 3.7, z * f + i * 11.3) * 2 - 1) * amp;
		norm += amp;
		amp *= 0.5;
		f *= 2.03;
	}
	return sum / norm;
}

// -- vectors and quaternions ------------------------------------------------------------------------------------------

export const add3 = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub3 = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale3 = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
export const dot3 = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross3 = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const length3 = (a: Vec3): number => Math.hypot(a[0], a[1], a[2]);
export function normalize3(a: Vec3): Vec3 {
	const l = Math.hypot(a[0], a[1], a[2]) || 1;
	return [a[0] / l, a[1] / l, a[2] / l];
}
export const lerp3 = (a: Vec3, b: Vec3, t: number): Vec3 => [mix(a[0], b[0], t), mix(a[1], b[1], t), mix(a[2], b[2], t)];

export function quatAxisAngle(axis: Vec3, angle: number): Quat {
	const s = Math.sin(angle / 2);
	return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(angle / 2)];
}

/** a * b: b's rotation first, then a's. */
export function quatMul(a: Quat, b: Quat): Quat {
	return [
		a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
		a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
		a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
		a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]
	];
}

export function quatRotate(q: Quat, v: Vec3): Vec3 {
	const [x, y, z, w] = q;
	const tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
	return [v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz, v[2] + w * tz + x * ty - y * tx];
}

/** The shortest rotation taking unit `from` to unit `to`. */
export function quatBetween(from: Vec3, to: Vec3): Quat {
	const d = dot3(from, to);
	if (d < -0.9999) {
		const side = Math.abs(from[0]) < 0.9 ? cross3(from, [1, 0, 0]) : cross3(from, [0, 1, 0]);
		const n = normalize3(side);
		return [n[0], n[1], n[2], 0];
	}
	const c = cross3(from, to);
	const q: Quat = [c[0], c[1], c[2], 1 + d];
	const l = Math.hypot(q[0], q[1], q[2], q[3]);
	return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
}

/** Two unit vectors perpendicular to unit `n` and to each other. */
export function basis3(n: Vec3): [Vec3, Vec3] {
	const a: Vec3 = Math.abs(n[1]) < 0.95 ? [0, 1, 0] : [1, 0, 0];
	const t = normalize3(cross3(a, n));
	return [t, cross3(n, t)];
}
