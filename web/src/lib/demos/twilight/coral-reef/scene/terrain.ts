// The seabed: a sand lagoon nine metres down, ringed by coral bommies and with a pinnacle in its middle.
//
// `height(x, z)` is the one definition of the ground: the mesh, the placement of the corals, the camera's path and the
// fish (through a texture) all ask it.

import { clamp, smoothstep, toHalf, type Vec3 } from '../math';
import { fbm2, perlin2 } from './noise';
import { MeshBuilder, type Mesh } from './mesh';

/** Half the side of the square of seabed that exists, in metres. */
export const EXTENT = 56;
export const SAND_LEVEL = -9.2;

interface Bommie { x: number; z: number; r: number; h: number }
/** The reef's hills: a ring around the lagoon with two passes, and the pinnacle. */
const BOMMIES: Bommie[] = [
	{ x: 0.5, z: -0.5, r: 4.2, h: 4.6 },
	{ x: 19, z: 3, r: 8.5, h: 5.4 }, { x: 15, z: 15, r: 7.5, h: 4.8 }, { x: 3, z: 21, r: 8, h: 5.6 },
	{ x: -12, z: 18, r: 7, h: 4.4 }, { x: -21, z: 6, r: 8.5, h: 5.8 }, { x: -18, z: -10, r: 7.5, h: 5.0 },
	{ x: -5, z: -21, r: 8, h: 5.5 }, { x: 10, z: -19, r: 7, h: 4.6 }, { x: 27, z: -12, r: 6, h: 3.6 },
	{ x: 33, z: 20, r: 9, h: 4.2 }, { x: -34, z: -24, r: 10, h: 4.5 }, { x: -30, z: 28, r: 9, h: 3.8 }, { x: 8, z: 38, r: 9, h: 4.4 },
	{ x: 6, z: -40, r: 10, h: 4.0 }, { x: 42, z: 0, r: 8, h: 3.5 }, { x: -44, z: 4, r: 8, h: 3.6 },
	// Pinnacles: narrow towers of reef that climb to within a few metres of the surface, so that the reef stands up in
	// the water and is not only a carpet under it. They ring the lagoon just outside the dive's line, and crown the
	// larger bommies.
	{ x: 0.8, z: -0.2, r: 2.6, h: 7.0 },
	{ x: 18.6, z: 2.2, r: 3.4, h: 7.4 }, { x: 14, z: 14, r: 3.0, h: 6.8 }, { x: 2.2, z: 19.6, r: 3.2, h: 7.6 },
	{ x: -12.4, z: 16.3, r: 2.8, h: 6.6 }, { x: -19.6, z: 4.5, r: 3.4, h: 7.5 }, { x: -16.8, z: -10, r: 3.0, h: 7.0 },
	{ x: -4.5, z: -19.6, r: 3.2, h: 7.3 }, { x: 10.2, z: -17.5, r: 2.8, h: 6.7 }, { x: 24.5, z: -10, r: 3.0, h: 6.4 },
	{ x: 26, z: 11, r: 3.6, h: 7.2 }, { x: -24, z: -18, r: 3.6, h: 7.0 }, { x: -22, z: 18, r: 3.4, h: 6.8 }, { x: 6, z: 28, r: 3.6, h: 7.1 },
	{ x: 4, z: -29, r: 3.6, h: 6.9 }, { x: 31, z: 2, r: 3.2, h: 6.5 }, { x: -31, z: 2, r: 3.4, h: 6.7 }
];

/** 0 on open sand, 1 on top of a bommie; and the height of the bommie there. */
export function reef(x: number, z: number): [mask: number, lift: number] {
	const wx = x + 3.2 * fbm2(x * 0.07, z * 0.07, 3, 11) + 0.8 * perlin2(x * 0.31, z * 0.31, 13);
	const wz = z + 3.2 * fbm2(x * 0.07 + 31.7, z * 0.07, 3, 12) + 0.8 * perlin2(x * 0.31, z * 0.31 + 9.1, 14);
	let mask = 0, lift = 0;
	for (const b of BOMMIES) {
		// (The grooves below change the radius by 14 % at most: what lies further than 1.17 radii is surely outside.)
		const ox = wx - b.x, oz = wz - b.z, outside = b.r * 1.17;
		if (ox * ox + oz * oz >= outside * outside) continue;
		// Spurs and grooves: channels the surge cuts into a reef's flanks, radiating from its top.
		const around = Math.atan2(wz - b.z, wx - b.x);
		const groove = 1 + 0.09 * Math.sin(around * Math.round(b.r * 1.1) + b.x) + 0.05 * Math.sin(around * 17 + b.z);
		const d = (Math.hypot(wx - b.x, wz - b.z) / b.r) * groove;
		if (d >= 1) continue;
		// A steep flank and a flat, slightly domed top: the shape of a patch reef.
		const m = smoothstep(1, 0.52, d);
		if (m * b.h > lift) lift = m * b.h * (0.9 + 0.1 * (1 - d));
		mask = Math.max(mask, m);
	}
	return [mask, lift];
}

export function height(x: number, z: number): number {
	return heightOver(x, z, reef(x, z));
}

/** height(x, z), given reef(x, z) already worked out. */
function heightOver(x: number, z: number, [mask, lift]: [number, number]): number {
	const dunes = 0.55 * fbm2(x * 0.035, z * 0.035, 3, 21) + 0.1 * perlin2(x * 0.19, z * 0.19, 22);
	const slope = -0.035 * x;                                    // the lagoon deepens toward +x
	// Crags: ridged noise makes knolls and gullies; a finer layer, ledges and holes.
	const crags = (Math.abs(fbm2(x * 0.2, z * 0.2, 4, 31)) * 2.6 - 0.45) * mask + (0.8 * Math.abs(fbm2(x * 0.75, z * 0.75, 3, 33)) - 0.15) * mask * mask;
	return SAND_LEVEL + dunes + slope + lift + crags;
}

/** What the seabed is at (x, z): sand; rock where the reef breaks through it (and on slopes too steep to hold sand),
 *  by the rule reef.frag paints the two with; and around the foot of the reef, an apron of rubble, broken coral fallen
 *  off it (the bits reef.frag scatters over the sand there). */
export type Seabed = 'sand' | 'rubble' | 'rock';
export function seabedAt(x: number, z: number): Seabed {
	const stony = (px: number, pz: number): number =>
		smoothstep(0.38, 0.62, smoothstep(0.03, 0.3, reef(px, pz)[0] + 0.06 * perlin2(px * 0.9, pz * 0.9, 41)) + smoothstep(0.86, 0.66, normalAt(px, pz)[1]));
	if (stony(x, z) > 0.5) return 'rock';
	const R = 1.3;
	for (const [dx, dz] of [[R, 0], [-R, 0], [0, R], [0, -R]]) if (stony(x + dx, z + dz) > 0.5) return 'rubble';
	return 'sand';
}

export function normalAt(x: number, z: number, e = 0.25): Vec3 {
	const dx = height(x + e, z) - height(x - e, z), dz = height(x, z + e) - height(x, z - e);
	const l = Math.hypot(dx, 2 * e, dz);
	return [-dx / l, (2 * e) / l, -dz / l];
}

/** The seabed mesh. params: (rock 0..1, cavity, 0, occlusion). */
export function terrainMesh(cells: number): Mesh {
	const b = new MeshBuilder();
	const n = cells + 1;
	const heights = new Float32Array(n * n), masks = new Float64Array(n * n);
	const at = (i: number): number => -EXTENT + (2 * EXTENT * i) / cells;
	for (let j = 0; j < n; j++)
		for (let i = 0; i < n; i++) {
			const r = reef(at(i), at(j));
			heights[j * n + i] = heightOver(at(i), at(j), r);
			masks[j * n + i] = r[0];
		}
	const h = (i: number, j: number): number => heights[clamp(j, 0, cells) * n + clamp(i, 0, cells)];
	const step = (2 * EXTENT) / cells;
	for (let j = 0; j < n; j++)
		for (let i = 0; i < n; i++) {
			const x = at(i), z = at(j), y = h(i, j);
			const dx = h(i + 1, j) - h(i - 1, j), dz = h(i, j + 1) - h(i, j - 1);
			const l = Math.hypot(dx, 2 * step, dz);
			const mask = masks[j * n + i];
			// Occlusion from the shape of the ground: a point lower than its surroundings sees less of the water above.
			let around = 0;
			for (const [di, dj] of [[4, 0], [-4, 0], [0, 4], [0, -4], [3, 3], [-3, 3], [3, -3], [-3, -3]]) around += h(i + di, j + dj);
			const cavity = clamp((around / 8 - y) * 0.5, -1, 1);
			const rock = smoothstep(0.03, 0.3, mask + 0.06 * perlin2(x * 0.9, z * 0.9, 41));
			b.vertex([x, y, z], [-dx / l, (2 * step) / l, -dz / l], rock, cavity, 0, clamp(1 - cavity * 0.9, 0.35, 1));
		}
	for (let j = 0; j < cells; j++)
		for (let i = 0; i < cells; i++) {
			const a = j * n + i;
			b.quad(a, a + n, a + n + 1, a + 1);
		}
	return b.build();
}

/** The ground as a texture for the fish (RGBA16F: height, reef mask, 0, 0), `size` texels across the whole extent. */
export function terrainTexture(size: number): Uint16Array {
	const out = new Uint16Array(size * size * 4);
	for (let j = 0; j < size; j++)
		for (let i = 0; i < size; i++) {
			const x = -EXTENT + (2 * EXTENT * (i + 0.5)) / size, z = -EXTENT + (2 * EXTENT * (j + 0.5)) / size;
			const o = (j * size + i) * 4;
			const r = reef(x, z);
			out[o] = toHalf(heightOver(x, z, r));
			out[o + 1] = toHalf(r[0]);
		}
	return out;
}
