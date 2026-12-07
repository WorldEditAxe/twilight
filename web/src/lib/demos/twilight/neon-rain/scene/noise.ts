// One small texture of noise that every material draws its detail from. It tiles (256 texels), but nothing samples it
// at one scale only, so no repeat shows.   r: soft noise   g: fine noise   b: cells   a: white

import { rng } from './mesh';

/** Mip levels of the RGBA8 noise texture, level 0 first. */
export function noiseTexture(size = 256, seed = 11): Uint8Array[] {
	const random = rng(seed);
	const lattice = (n: number) => Float32Array.from({ length: n * n }, () => random());
	/** Value noise on a wrapping lattice of n cells, with smooth interpolation. */
	const value = (grid: Float32Array, n: number, x: number, y: number) => {
		const fx = x * n, fy = y * n, x0 = Math.floor(fx), y0 = Math.floor(fy);
		const tx = fx - x0, ty = fy - y0, sx = tx * tx * (3 - 2 * tx), sy = ty * ty * (3 - 2 * ty);
		const at = (i: number, j: number) => grid[(((j % n) + n) % n) * n + (((i % n) + n) % n)];
		return (at(x0, y0) * (1 - sx) + at(x0 + 1, y0) * sx) * (1 - sy) + (at(x0, y0 + 1) * (1 - sx) + at(x0 + 1, y0 + 1) * sx) * sy;
	};
	const octaves = [4, 8, 16, 32, 64, 128].map((n) => [n, lattice(n)] as const);
	const points = Array.from({ length: 64 }, () => [random(), random()]);
	const data = new Uint8Array(size * size * 4);
	for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
		const u = x / size, v = y / size;
		let soft = 0, fine = 0;
		octaves.forEach(([n, grid], i) => {
			const s = value(grid, n, u, v);
			if (i < 4) soft += s * [0.5, 0.27, 0.15, 0.08][i];
			if (i >= 2) fine += s * [0, 0, 0.2, 0.3, 0.3, 0.2][i];
		});
		let nearest = 1;
		for (const [px, py] of points) {
			const dx = Math.abs(u - px), dy = Math.abs(v - py);
			nearest = Math.min(nearest, Math.hypot(Math.min(dx, 1 - dx), Math.min(dy, 1 - dy)));
		}
		const o = (y * size + x) * 4;
		data[o] = Math.min(255, Math.max(0, (soft - 0.5) * 1.9 + 0.5) * 255);
		data[o + 1] = Math.min(255, Math.max(0, (fine - 0.5) * 1.9 + 0.5) * 255);
		data[o + 2] = Math.min(255, (1 - nearest * 8) * 255 < 0 ? 0 : (1 - nearest * 8) * 255);
		data[o + 3] = random() * 255;
	}
	const levels = [data];
	for (let s = size >> 1; s >= 1; s >>= 1) {
		const from = levels[levels.length - 1], to = new Uint8Array(s * s * 4), w = s * 2;
		for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) for (let k = 0; k < 4; k++)
			to[(y * s + x) * 4 + k] = (from[(y * 2 * w + x * 2) * 4 + k] + from[(y * 2 * w + x * 2 + 1) * 4 + k] + from[((y * 2 + 1) * w + x * 2) * 4 + k] + from[((y * 2 + 1) * w + x * 2 + 1) * 4 + k]) >> 2;
		levels.push(to);
	}
	return levels;
}
