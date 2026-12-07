// The small things of the valley, as meshes with levels of detail: boulders and river cobbles, fallen logs and stumps,
// ferns, clumps of grass, single leaves lying on the ground.

import { blob, MeshBuilder, tube, type Ring } from './mesh';
import type { MeshData } from './gl';
import { cross3, fbm3, normalize3, Random, type Vec3 } from './math';

/** A boulder: a sphere pushed about by noise, broader than high, with flattened faces where it has split.
 *  Radius about 1; `seed` gives a different stone. Levels of detail: 5120, 1280, 320 triangles. */
export function boulder(seed: number): MeshData[] {
	const random = new Random(seed);
	const cuts: { n: Vec3; d: number }[] = [];
	for (let i = 0; i < 4; i++) cuts.push({ n: random.unitVector(), d: 0.72 + 0.2 * random.next() });
	const squash: Vec3 = [1, 0.62 + 0.2 * random.next(), 0.78 + 0.3 * random.next()];
	const shape = (d: Vec3): Vec3 => {
		let r = 1 + 0.3 * fbm3(d[0] * 1.2 + seed, d[1] * 1.2, d[2] * 1.2, 3) + 0.07 * fbm3(d[0] * 5 + seed, d[1] * 5, d[2] * 5, 3);
		// Flat faces: pull the surface back to a few planes, softly.
		for (const c of cuts) {
			const along = d[0] * c.n[0] + d[1] * c.n[1] + d[2] * c.n[2];
			if (along * r > c.d) r = (c.d + (along * r - c.d) * 0.25) / along;
		}
		return [d[0] * r * squash[0], d[1] * r * squash[1], d[2] * r * squash[2]];
	};
	const extra = (p: Vec3): [number, number, number, number] => [0, 0, 0, Math.min(1, 0.55 + 0.6 * (p[1] + 0.5))];
	return [4, 3, 2].map((level) => {
		const b = new MeshBuilder();
		blob(b, level, shape, extra);
		return b.build();
	});
}

/** A cobble: worn smooth by the river. Levels of detail: 320, 80, 20 triangles. */
export function cobble(seed: number): MeshData[] {
	const random = new Random(seed);
	const squash: Vec3 = [1, 0.45 + 0.25 * random.next(), 0.65 + 0.3 * random.next()];
	const shape = (d: Vec3): Vec3 => {
		const r = 1 + 0.16 * fbm3(d[0] * 1.4 + seed, d[1] * 1.4, d[2] * 1.4, 2);
		return [d[0] * r * squash[0], d[1] * r * squash[1], d[2] * r * squash[2]];
	};
	const extra = (p: Vec3): [number, number, number, number] => [0, 0, 0, Math.min(1, 0.6 + 0.8 * (p[1] + 0.3))];
	return [2, 1, 0].map((level) => {
		const b = new MeshBuilder();
		blob(b, level, shape, extra);
		return b.build();
	});
}

/** A fallen trunk lying along +X from the origin, `length` metres long, with broken ends and a few branch stubs. */
export function log(seed: number, length: number, radius: number): MeshData[] {
	return [14, 8, 5].map((sides) => {
		const random = new Random(seed);
		const b = new MeshBuilder();
		const rings: Ring[] = [];
		const n = sides > 8 ? 14 : sides > 5 ? 8 : 4;
		const bend = random.signed() * 0.25, wraps = Math.max(1, Math.round((2 * Math.PI * radius) / 0.9));
		const centre = (t: number): Vec3 => [t * length, radius * 0.72 + Math.sin(t * Math.PI) * 0.05, Math.sin(t * 2.4 + seed) * bend];
		// Closed, splintered ends: the tube narrows to a point just inside its last ring.
		for (let i = -1; i <= n + 1; i++) {
			const t = Math.min(1, Math.max(0, i / n));
			const end = i < 0 || i > n;
			const a = centre(Math.max(0, t - 0.02)), c = centre(Math.min(1, t + 0.02));
			const p = centre(t);
			if (end) p[0] += i < 0 ? 0.06 : -0.06;
			rings.push({ centre: p, radius: end ? 0.01 : radius * (1 - 0.25 * t), axis: normalize3([c[0] - a[0], c[1] - a[1], c[2] - a[2]]), v: (t * length) / 0.9, extra: [0, 0, 0.75, end ? 0.5 : 1] });
		}
		tube(b, rings, sides, wraps, (angle, ring) => 1 + 0.07 * Math.sin(angle * 3 + ring * 0.9 + seed) + (ring === 1 || ring === n + 1 ? 0.12 * Math.sin(angle * 7 + seed) : 0));
		if (sides > 5) {
			for (let k = 0; k < 4; k++) {
				const t = 0.15 + 0.7 * random.next(), turn = random.next() * 2.4 - 0.2, len = 0.3 + 0.9 * random.next();
				const from = centre(t), r0 = radius * 0.32;
				const dir = normalize3([0.3 * random.signed(), Math.sin(turn + 0.6), Math.cos(turn + 0.6)]);
				const stub: Ring[] = [];
				for (let i = 0; i <= 3; i++) {
					const u = i / 3;
					stub.push({ centre: [from[0] + dir[0] * len * u, from[1] + dir[1] * len * u, from[2] + dir[2] * len * u], radius: i === 3 ? 0.01 : r0 * (1 - 0.5 * u), axis: dir, v: u * len, extra: [0, 0, 0.4, 0.9] });
				}
				tube(b, stub, Math.max(4, sides >> 1), 1);
			}
		}
		return b.build();
	});
}

/** A stump: what is left of a tree that fell long ago. */
export function stump(seed: number): MeshData[] {
	return [14, 7].map((sides) => {
		const b = new MeshBuilder();
		const rings: Ring[] = [];
		const heights = [-0.3, 0.0, 0.12, 0.3, 0.55, 0.62, 0.6];
		const radii = [0.62, 0.55, 0.42, 0.36, 0.34, 0.26, 0.01];
		heights.forEach((h, i) => rings.push({ centre: [0, h, 0], radius: radii[i], axis: [0, 1, 0], v: h / 0.9, extra: [0, 0, i >= 4 ? 1 : 0.5, i >= 5 ? 0.6 : 0.5 + 0.5 * h] }));
		tube(b, rings, sides, 3, (angle, ring) => 1 + (ring < 3 ? 0.2 : 0.06) * Math.sin(angle * 5 + seed) + 0.08 * Math.sin(angle * 11 + ring));
		return b.build();
	});
}

/** A fern: fronds arching out of one crown, each a strip folded along its stem, textured from the atlas (tile 0, 2). */
export function fern(seed: number): MeshData[] {
	return [{ fronds: 10, segments: 7, fold: true }, { fronds: 6, segments: 3, fold: false }].map((detail) => {
		const random = new Random(seed);
		const b = new MeshBuilder();
		for (let f = 0; f < detail.fronds; f++) {
			const turn = (f / detail.fronds) * Math.PI * 2 + random.signed() * 0.3;
			const length = 0.75 + 0.5 * random.next(), width = length * 0.34;
			const rise = 0.9 + 0.5 * random.next(), phase = random.next(), hue = random.next();
			const out: Vec3 = [Math.cos(turn), 0, Math.sin(turn)], side: Vec3 = [-Math.sin(turn), 0, Math.cos(turn)];
			let previous = -1;
			for (let i = 0; i <= detail.segments; i++) {
				const t = i / detail.segments;
				// The stem rises, arches over and droops at the tip.
				const along = length * (t - 0.18 * t * t), up = length * (rise * t - 1.05 * t * t) * 0.62;
				const slope = normalize3([out[0], (rise - 2.1 * t) * 0.62, out[2]]);
				const n = normalize3(cross3(side, slope));
				const normal: Vec3 = n[1] < 0 ? [-n[0], -n[1], -n[2]] : n;
				const centre: Vec3 = [out[0] * along, up + 0.02, out[2] * along];
				const lift = detail.fold ? width * 0.22 : 0;
				const v = 0.5 + 0.2495 * t, extra: [number, number, number, number] = [0.5 * t, phase, 0.4 + 0.6 * t, hue];
				const first = b.vertexCount;
				if (detail.fold) {
					b.vertex([centre[0] - side[0] * width, centre[1] + lift, centre[2] - side[2] * width], normalize3([normal[0] + side[0] * 0.4, normal[1], normal[2] + side[2] * 0.4]), 0.002, v, ...extra);
					b.vertex(centre, normal, 0.125, v, ...extra);
					b.vertex([centre[0] + side[0] * width, centre[1] + lift, centre[2] + side[2] * width], normalize3([normal[0] - side[0] * 0.4, normal[1], normal[2] - side[2] * 0.4]), 0.248, v, ...extra);
					if (previous >= 0) {
						b.quad(previous, previous + 1, first + 1, first);
						b.quad(previous + 1, previous + 2, first + 2, first + 1);
					}
				} else {
					b.vertex([centre[0] - side[0] * width, centre[1], centre[2] - side[2] * width], normal, 0.002, v, ...extra);
					b.vertex([centre[0] + side[0] * width, centre[1], centre[2] + side[2] * width], normal, 0.248, v, ...extra);
					if (previous >= 0) b.quad(previous, previous + 1, first + 1, first);
				}
				previous = first;
			}
		}
		return b.build();
	});
}

/** A clump of grass: blades that taper and bend. uv.y runs from foot to tip. */
export function grass(seed: number, height: number): MeshData[] {
	return [{ blades: 22, segments: 4, wide: 1 }, { blades: 9, segments: 2, wide: 2.1 }, { blades: 4, segments: 1, wide: 3.6 }].map((detail) => {
		const random = new Random(seed);
		const b = new MeshBuilder();
		for (let i = 0; i < detail.blades; i++) {
			const turn = random.next() * Math.PI * 2, spread = Math.sqrt(random.next()) * 0.16;
			const h = height * (0.55 + 0.6 * random.next()), w = (0.011 + 0.009 * random.next()) * detail.wide;
			const lean = 0.15 + 0.55 * random.next(), facing = turn + random.signed() * 1.2;
			const out: Vec3 = [Math.cos(turn), 0, Math.sin(turn)], side: Vec3 = [-Math.sin(facing), 0, Math.cos(facing)];
			const phase = random.next(), shade = random.next();
			let previous = -1;
			for (let s = 0; s <= detail.segments; s++) {
				const t = s / detail.segments;
				const centre: Vec3 = [out[0] * (spread + lean * h * t * t), h * t * (1 - 0.18 * lean * t), out[2] * (spread + lean * h * t * t)];
				const width = w * (1 - 0.92 * Math.pow(t, 1.6));
				// Light a blade as part of a soft tuft: its normal leans well upwards.
				const n = normalize3([out[0] * 0.35 - Math.cos(facing) * 0.3, 0.85, out[2] * 0.35 - Math.sin(facing) * 0.3]);
				const extra: [number, number, number, number] = [t * t, phase, 0.3 + 0.7 * t, shade];
				const first = b.vertexCount;
				b.vertex([centre[0] - side[0] * width, centre[1], centre[2] - side[2] * width], n, 0, t, ...extra);
				b.vertex([centre[0] + side[0] * width, centre[1], centre[2] + side[2] * width], n, 1, t, ...extra);
				if (previous >= 0) b.quad(previous, previous + 1, first + 1, first);
				previous = first;
			}
		}
		return b.build();
	});
}

/** One leaf lying flat (in XZ, facing up), a little curled; `tile` is its column in the atlas's first row. */
export function fallenLeaf(tile: number, curl: number): MeshData[] {
	return [2, 1].map((n) => {
		const b = new MeshBuilder();
		for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) {
			const x = i / n - 0.5, z = j / n - 0.5;
			const y = curl * (x * x + z * z * 0.6) * 1.4;
			b.vertex([x, y + 0.012, -z], normalize3([-curl * 2.8 * x, 1, curl * 1.7 * z]), (tile + i / n) / 4, (j / n) * 0.2499, 0, 0, 1, 0.5);
		}
		for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
			const a = j * (n + 1) + i;
			b.quad(a, a + 1, a + n + 2, a + n + 1);
		}
		return b.build();
	});
}
