// The ground as one mesh. Its grid follows the river: rows are lines of constant z, columns are offsets from the
// river's centre line, close together in and beside the water and wider apart towards the hills, so the triangles
// are where the camera goes. The same grid answers "how high is the ground here" for everything placed on it.

import { VERTEX_FLOATS, type MeshData } from './gl';
import { smoothstep } from './math';
import { bankDistance, fallBend, groundHeight, meadow, rockiness, riverHalfWidth, riverX, surfaceLevel, waterLevel, Z_MAX, Z_MIN } from './world';

/** Offsets that start `step` apart and grow by `ratio` beyond `dense`, out to `reach`: 0, step, 2 step, ... */
function spacing(step: number, dense: number, ratio: number, reach: number): number[] {
	const out = [0];
	let at = 0, d = step;
	while (at < reach) {
		at += d;
		out.push(at);
		if (at > dense) d *= ratio;
	}
	return out;
}

function mirrored(half: number[]): Float32Array {
	const all = [...half.slice(1).reverse().map((v) => -v), ...half];
	return Float32Array.from(all);
}

export interface TerrainBand {
	/** Range in the index buffer, and that of the same band with every fourth row only (for bands far away). */
	first: number;
	count: number;
	coarseFirst: number;
	coarseCount: number;
	/** Bounding box. */
	min: [number, number, number];
	max: [number, number, number];
}

export class Terrain {
	/** Column offsets from the river's centre line, and row positions along z. */
	readonly columns: Float32Array;
	readonly rows: Float32Array;
	readonly heights: Float32Array;
	private readonly centre: Float32Array;
	readonly mesh: MeshData;
	readonly bands: TerrainBand[] = [];

	constructor() {
		this.columns = mirrored(spacing(0.26, 9, 1.05, 1400));
		// Rows: fine along the reachable river, coarser beyond its ends.
		const mid = (Z_MIN + Z_MAX) / 2, half = (Z_MAX - Z_MIN) / 2;
		const rows = mirrored(spacing(0.32, half + 8, 1.08, 1400));
		this.rows = rows.map((z) => z + mid);
		const nc = this.columns.length, nr = this.rows.length;
		this.heights = new Float32Array(nc * nr);
		this.centre = this.rows.map((z) => riverX(z));

		const vertices = new Float32Array(nc * nr * VERTEX_FLOATS);
		for (let j = 0; j < nr; j++) {
			const z = this.rows[j], cx = this.centre[j];
			for (let i = 0; i < nc; i++) this.heights[j * nc + i] = groundHeight(cx + this.columns[i], z);
		}
		for (let j = 0; j < nr; j++) {
			const z = this.rows[j], cx = this.centre[j], hw = riverHalfWidth(z);
			const j0 = Math.max(0, j - 1), j1 = Math.min(nr - 1, j + 1);
			for (let i = 0; i < nc; i++) {
				const i0 = Math.max(0, i - 1), i1 = Math.min(nc - 1, i + 1);
				// Normal from the neighbours' positions (the grid is sheared, so use real differences).
				const ax = this.columns[i1] - this.columns[i0], ay = this.heights[j * nc + i1] - this.heights[j * nc + i0];
				const bx = this.centre[j1] - this.centre[j0], by = this.heights[j1 * nc + i] - this.heights[j0 * nc + i], bz = this.rows[j1] - this.rows[j0];
				// n = b x a, with a = (ax, ay, 0)
				let nx = by * 0 - bz * ay, ny = bz * ax - bx * 0, nz = bx * ay - by * ax;
				const l = Math.hypot(nx, ny, nz);
				nx /= l; ny /= l; nz /= l;
				const o = (j * nc + i) * VERTEX_FLOATS, s = this.columns[i];
				vertices[o] = cx + s;
				vertices[o + 1] = this.heights[j * nc + i];
				vertices[o + 2] = z;
				vertices[o + 3] = nx;
				vertices[o + 4] = ny;
				vertices[o + 5] = nz;
				vertices[o + 6] = Math.abs(z) < 60 ? rockiness(cx + s, z) : 0;   // bare rock
				vertices[o + 7] = z;
				vertices[o + 8] = Math.abs(s) - hw;        // distance from the water's edge
				vertices[o + 9] = waterLevel(z - fallBend(Math.max(-hw - 3, Math.min(hw + 3, s)), z));   // the water's height here
				vertices[o + 10] = Math.abs(z) < 190 && Math.abs(s) < 70 ? meadow(cx + s, z) : 0;   // grassy ground
				vertices[o + 11] = smoothstep(150, 250, Math.abs(s) - hw);                          // the far forest, painted
			}
		}

		// Triangles, in bands of rows that can be culled separately.
		const indices = new Uint32Array(Math.ceil((nc - 1) * (nr - 1) * 6 * 1.26));
		let n = 0;
		const ROWS_PER_BAND = 48;
		for (let j = 0; j < nr - 1; j++) {
			if (j % ROWS_PER_BAND === 0) this.bands.push({ first: n, count: 0, coarseFirst: 0, coarseCount: 0, min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity] });
			const band = this.bands[this.bands.length - 1];
			for (let i = 0; i < nc - 1; i++) {
				const a = j * nc + i, b = a + 1, c = a + nc, d = c + 1;
				// Split each quad along its shorter diagonal across the river's axis: keeps the banks' creases clean.
				if (i < nc / 2) { indices[n++] = a; indices[n++] = c; indices[n++] = b; indices[n++] = b; indices[n++] = c; indices[n++] = d; }
				else { indices[n++] = a; indices[n++] = c; indices[n++] = d; indices[n++] = a; indices[n++] = d; indices[n++] = b; }
			}
			band.count = n - band.first;
			for (let jj = j; jj <= j + 1; jj++) {
				for (let i = 0; i < nc; i += 4) {
					const o = (jj * nc + i) * VERTEX_FLOATS;
					for (let k = 0; k < 3; k++) {
						band.min[k] = Math.min(band.min[k], vertices[o + k]);
						band.max[k] = Math.max(band.max[k], vertices[o + k]);
					}
				}
			}
		}
		// The coarse version of each band: its first and last rows are the band's own, so neighbours of either kind meet.
		for (let k = 0; k < this.bands.length; k++) {
			const band = this.bands[k], j0 = k * ROWS_PER_BAND, j1 = Math.min(nr - 1, j0 + ROWS_PER_BAND);
			band.coarseFirst = n;
			for (let j = j0; j < j1; j += 4) {
				const jn = Math.min(j1, j + 4);
				for (let i = 0; i < nc - 1; i++) {
					const a = j * nc + i, b = a + 1, c = jn * nc + i, d = c + 1;
					indices[n++] = a; indices[n++] = c; indices[n++] = b; indices[n++] = b; indices[n++] = c; indices[n++] = d;
				}
			}
			band.coarseCount = n - band.coarseFirst;
		}
		for (const band of this.bands) {
			// Bounds were sampled every fourth column: widen to the real extremes.
			band.min[0] -= 1500; band.max[0] += 1500;
		}
		this.mesh = { vertices, indices: indices.subarray(0, n) };
	}

	/** Height of the mesh's surface at (x, z). */
	heightAt(x: number, z: number): number {
		const rows = this.rows, columns = this.columns, nc = columns.length;
		const j = lowerIndex(rows, z);
		const t = (z - rows[j]) / (rows[j + 1] - rows[j]);
		const cx = this.centre[j] + (this.centre[j + 1] - this.centre[j]) * t;
		const s = x - cx;
		const i = lowerIndex(columns, s);
		const u = (s - columns[i]) / (columns[i + 1] - columns[i]);
		const h = this.heights, a = j * nc + i, c = a + nc;
		return (h[a] * (1 - u) + h[a + 1] * u) * (1 - t) + (h[c] * (1 - u) + h[c + 1] * u) * t;
	}

	/** Unit normal of the surface at (x, z). */
	normalAt(x: number, z: number): [number, number, number] {
		const e = 0.35;
		const dx = this.heightAt(x + e, z) - this.heightAt(x - e, z), dz = this.heightAt(x, z + e) - this.heightAt(x, z - e);
		const l = Math.hypot(dx, 2 * e, dz);
		return [-dx / l, (2 * e) / l, -dz / l];
	}

	/** What a camera may not go below: the ground, or the water over the river bed. */
	floorAt(x: number, z: number): number {
		const g = this.heightAt(x, z);
		return bankDistance(x, z) < 0 ? Math.max(g, surfaceLevel(x, z)) : g;
	}
}

/** Index i with values[i] <= v < values[i + 1], clamped to the valid range. */
function lowerIndex(values: Float32Array, v: number): number {
	let lo = 0, hi = values.length - 2;
	if (v <= values[0]) return 0;
	if (v >= values[hi + 1]) return hi;
	while (lo < hi) {
		const mid = (lo + hi + 1) >> 1;
		if (values[mid] <= v) lo = mid;
		else hi = mid - 1;
	}
	return lo;
}
