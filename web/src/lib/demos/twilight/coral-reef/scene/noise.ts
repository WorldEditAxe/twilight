// Deterministic randomness and gradient noise on the CPU: the reef is generated, not downloaded, and the same every time.

/** mulberry32: a small seeded generator, 0 <= x < 1. */
export function rng(seed: number): () => number {
	let a = seed >>> 0;
	return () => {
		a = (a + 0x6d2b79f5) >>> 0;
		let t = a;
		t = Math.imul(t ^ (t >>> 15), t | 1);
		t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

const hash2 = (x: number, y: number, seed: number): number => {
	let h = Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(seed, 2147483647);
	h = Math.imul(h ^ (h >>> 13), 1274126177);
	return (h ^ (h >>> 16)) >>> 0;
};
const hash3 = (x: number, y: number, z: number, seed: number): number => hash2(x, y, seed ^ Math.imul(z, 1440662683));

const fade = (t: number): number => t * t * t * (t * (t * 6 - 15) + 10);
const wrap = (i: number, period: number): number => (period > 0 ? ((i % period) + period) % period : i);

// The 65536 gradient directions, worked out once (the same Math.cos and Math.sin of the same angles: the same numbers).
const COS = new Float64Array(65536), SIN = new Float64Array(65536);
for (let i = 0; i < 65536; i++) {
	const a = i * (6.283185307 / 65536);
	COS[i] = Math.cos(a);
	SIN[i] = Math.sin(a);
}

function grad2(h: number, x: number, y: number): number {
	const i = h & 0xffff;
	return COS[i] * x + SIN[i] * y;
}

/** 2D gradient noise in about -1..1; with `period` > 0 it tiles every `period` units. */
export function perlin2(x: number, y: number, seed = 0, period = 0): number {
	const xi = Math.floor(x), yi = Math.floor(y);
	const xf = x - xi, yf = y - yi;
	const x0 = wrap(xi, period), x1 = wrap(xi + 1, period), y0 = wrap(yi, period), y1 = wrap(yi + 1, period);
	const u = fade(xf), v = fade(yf);
	const a = grad2(hash2(x0, y0, seed), xf, yf), b = grad2(hash2(x1, y0, seed), xf - 1, yf);
	const c = grad2(hash2(x0, y1, seed), xf, yf - 1), d = grad2(hash2(x1, y1, seed), xf - 1, yf - 1);
	return (a + (b - a) * u + (c + (d - c) * u - (a + (b - a) * u)) * v) * 1.41;
}

/** Fractal sum of perlin2, about -1..1. */
export function fbm2(x: number, y: number, octaves: number, seed = 0, period = 0): number {
	let sum = 0, amp = 0.5, norm = 0;
	for (let o = 0; o < octaves; o++) {
		sum += amp * perlin2(x, y, seed + o * 17, period);
		norm += amp;
		x *= 2; y *= 2; period *= 2; amp *= 0.5;
	}
	return sum / norm;
}

/** 3D value noise, 0..1 (displaces the corals' surfaces). */
export function value3(x: number, y: number, z: number, seed = 0): number {
	const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z);
	const u = fade(x - xi), v = fade(y - yi), w = fade(z - zi);
	const n = (i: number, j: number, k: number) => hash3(xi + i, yi + j, zi + k, seed) / 4294967296;
	const l = (a: number, b: number, t: number) => a + (b - a) * t;
	return l(l(l(n(0, 0, 0), n(1, 0, 0), u), l(n(0, 1, 0), n(1, 1, 0), u), v), l(l(n(0, 0, 1), n(1, 0, 1), u), l(n(0, 1, 1), n(1, 1, 1), u), v), w);
}

export function fbm3(x: number, y: number, z: number, octaves: number, seed = 0): number {
	let sum = 0, amp = 0.5, norm = 0;
	for (let o = 0; o < octaves; o++) {
		sum += amp * value3(x, y, z, seed + o * 31);
		norm += amp;
		x *= 2.03; y *= 2.03; z *= 2.03; amp *= 0.5;
	}
	return sum / norm;
}

/** Tiling cellular noise: the distances to the nearest and second nearest feature point, in cells. */
export function worley2(x: number, y: number, seed: number, period: number): [number, number] {
	const xi = Math.floor(x), yi = Math.floor(y);
	let f1 = 9, f2 = 9;
	for (let j = -1; j <= 1; j++)
		for (let i = -1; i <= 1; i++) {
			const h = hash2(wrap(xi + i, period), wrap(yi + j, period), seed);
			const dx = xi + i + (h & 0xffff) / 65536 - x, dy = yi + j + (h >>> 16) / 65536 - y;
			const d = Math.hypot(dx, dy);
			if (d < f1) { f2 = f1; f1 = d; } else if (d < f2) f2 = d;
		}
	return [f1, f2];
}

/**
 * The detail texture every material samples (RGBA8, tiling, with mip levels):
 *   R  fractal gradient noise        G  cellular (polyps, pores: 1 - F1)
 *   B  cell borders (F2 - F1)        A  a second, coarser fractal noise
 */
export function detailTexture(size: number): Uint8Array[] {
	const base = new Uint8Array(size * size * 4);
	for (let y = 0; y < size; y++)
		for (let x = 0; x < size; x++) {
			const u = x / size, v = y / size, i = (y * size + x) * 4;
			const [f1, f2] = worley2(u * 16, v * 16, 7, 16);
			const [g1] = worley2(u * 48, v * 48, 9, 48);
			base[i] = 255 * Math.min(1, Math.max(0, 0.5 + 0.5 * fbm2(u * 8, v * 8, 6, 1, 8)));
			base[i + 1] = 255 * Math.min(1, Math.max(0, 1 - 0.6 * f1 - 0.4 * g1));
			base[i + 2] = 255 * Math.min(1, (f2 - f1) * 1.4);
			base[i + 3] = 255 * Math.min(1, Math.max(0, 0.5 + 0.5 * fbm2(u * 3, v * 3, 4, 5, 3)));
		}
	return mipLevels(base, size);
}

/** RGBA8 mip levels of a square texture, by 2x2 averaging. */
export function mipLevels(base: Uint8Array, size: number): Uint8Array[] {
	const levels = [base];
	for (let s = size >> 1; s >= 1; s >>= 1) {
		const prev = levels[levels.length - 1], w = s * 2;
		const next = new Uint8Array(s * s * 4);
		for (let y = 0; y < s; y++)
			for (let x = 0; x < s; x++)
				for (let c = 0; c < 4; c++) {
					const a = (y * 2 * w + x * 2) * 4 + c;
					next[(y * s + x) * 4 + c] = (prev[a] + prev[a + 4] + prev[a + w * 4] + prev[a + w * 4 + 4] + 2) >> 2;
				}
		levels.push(next);
	}
	return levels;
}

/** The slope of a tiling height field, as two bytes per texel (0.5 + 0.5 * clamp(slope * gain)). */
function slopes(height: Float32Array, size: number, gain: number, out: Uint8Array, channel: number): void {
	const at = (x: number, y: number): number => height[((y + size) % size) * size + ((x + size) % size)];
	for (let y = 0; y < size; y++)
		for (let x = 0; x < size; x++) {
			const dx = (at(x + 1, y) - at(x - 1, y)) * 0.5 * size * gain, dy = (at(x, y + 1) - at(x, y - 1)) * 0.5 * size * gain;
			const i = (y * size + x) * 4 + channel;
			out[i] = 127.5 + 127.5 * Math.max(-1, Math.min(1, dx));
			out[i + 1] = 127.5 + 127.5 * Math.max(-1, Math.min(1, dy));
		}
}

/**
 * The normal-detail texture (RGBA8, tiling, with mip levels): the slopes of two height fields.
 *   RG  rough stone: fractal noise, many octaves      BA  polyps: a field of small round bumps
 */
export function normalTexture(size: number): Uint8Array[] {
	const rough = new Float32Array(size * size), bumps = new Float32Array(size * size);
	for (let y = 0; y < size; y++)
		for (let x = 0; x < size; x++) {
			const u = x / size, v = y / size;
			rough[y * size + x] = fbm2(u * 6, v * 6, 7, 91, 6) + 0.5 * Math.abs(fbm2(u * 12, v * 12, 4, 93, 12));
			const [f1] = worley2(u * 40, v * 40, 97, 40);
			const [g1] = worley2(u * 23, v * 23, 99, 23);
			// A corallite: a raised rim around a pit.
			const cup = (d: number): number => Math.exp(-((d - 0.3) * (d - 0.3)) / 0.02) - 0.6 * Math.exp(-(d * d) / 0.02);
			bumps[y * size + x] = cup(f1) + 0.6 * cup(g1);
		}
	const out = new Uint8Array(size * size * 4);
	slopes(rough, size, 0.035, out, 0);
	slopes(bumps, size, 0.012, out, 2);
	return mipLevels(out, size);
}

/**
 * The skeleton of a brain coral: a labyrinth of ridges and valleys, grown the way the animal's own pattern forms, by
 * an activator that spreads a short way and an inhibitor that spreads further (Turing's reaction-diffusion, in the
 * cheap form of two box blurs and a threshold per step).
 *   R  height (ridge 1, valley 0)   GB  its slope   A  the same pattern as spots (for star and finger corals)
 */
export function mazeTexture(size: number): Uint8Array[] {
	const blur = (src: Float32Array, radius: number): Float32Array => {
		const tmp = new Float32Array(size * size), dst = new Float32Array(size * size), n = 2 * radius + 1;
		for (let pass = 0; pass < 2; pass++) {
			const from = pass === 0 ? src : tmp, to = pass === 0 ? tmp : dst;
			for (let a = 0; a < size; a++) {
				let sum = 0;
				const get = (b: number): number => (pass === 0 ? from[a * size + ((b + size) % size)] : from[((b + size) % size) * size + a]);
				for (let b = -radius; b <= radius; b++) sum += get(b);
				for (let b = 0; b < size; b++) {
					if (pass === 0) to[a * size + b] = sum / n; else to[b * size + a] = sum / n;
					sum += get(b + radius + 1) - get(b - radius);
				}
			}
		}
		return dst;
	};
	const grow = (seed: number, activator: number, inhibitor: number, steps: number): Float32Array => {
		const r = rng(seed);
		let v = new Float32Array(size * size);
		for (let i = 0; i < v.length; i++) v[i] = r() * 2 - 1;
		for (let s = 0; s < steps; s++) {
			const a = blur(blur(v, activator), activator), b = blur(blur(v, inhibitor), inhibitor);
			for (let i = 0; i < v.length; i++) v[i] = Math.max(-1, Math.min(1, v[i] + (a[i] > b[i] ? 0.12 : -0.12)));
		}
		return blur(v, 1);
	};
	const maze = grow(5, 2, 4, 36);
	const spots = grow(6, 1, 3, 30);
	const out = new Uint8Array(size * size * 4);
	for (let i = 0; i < maze.length; i++) {
		out[i * 4] = 127.5 + 127.5 * maze[i];
		out[i * 4 + 3] = 127.5 + 127.5 * spots[i];
	}
	slopes(maze, size, 0.012, out, 1);
	return mipLevels(out, size);
}
