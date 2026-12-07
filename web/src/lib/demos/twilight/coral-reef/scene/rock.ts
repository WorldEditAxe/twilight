// Reef rock that is more than a height field: the natural arches, the tunnel and the ledges on the walls. Each is a
// signed distance field (negative inside the stone) of a simple mass (a bent column, a shelf), eaten by the sea: lobes
// and crags that break the silhouette, the level bands of the strata weathered back into ledges, cracks, and pits. A
// surface net turns the field into a dense smooth mesh, and the field itself tells each vertex how sheltered it is
// (ambient occlusion) and whether it lies in a crevice, for reef.frag to grow coralline crust on the open stone, turf
// on what faces up, and sponges in the hollows.

import { MeshBuilder, type Mesh } from './mesh';
import { rng } from './noise';
import type { Vec3 } from '../math';

export type Field = (x: number, y: number, z: number) => number;

// -- noise --------------------------------------------------------------------------------------------------------------

// Improved gradient noise with a permutation table: the fields below ask for it a few million times at start-up.
const PERM = new Uint8Array(512);
{
	const r = rng(9157), p = Array.from({ length: 256 }, (_, i) => i);
	for (let i = 255; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [p[i], p[j]] = [p[j], p[i]]; }
	for (let i = 0; i < 512; i++) PERM[i] = p[i & 255];
}
const fade = (t: number): number => t * t * t * (t * (t * 6 - 15) + 10);
const grad = (h: number, x: number, y: number, z: number): number => {
	const k = h & 15, u = k < 8 ? x : y, v = k < 4 ? y : k === 12 || k === 14 ? x : z;
	return ((k & 1) === 0 ? u : -u) + ((k & 2) === 0 ? v : -v);
};
/** Gradient noise, about -1..1. */
export function noise3(x: number, y: number, z: number): number {
	const fx = Math.floor(x), fy = Math.floor(y), fz = Math.floor(z);
	const X = fx & 255, Y = fy & 255, Z = fz & 255;
	x -= fx; y -= fy; z -= fz;
	const u = fade(x), v = fade(y), w = fade(z);
	const A = PERM[X] + Y, AA = PERM[A] + Z, AB = PERM[A + 1] + Z, B = PERM[X + 1] + Y, BA = PERM[B] + Z, BB = PERM[B + 1] + Z;
	const l = (t: number, a: number, b: number): number => a + t * (b - a);
	return l(w,
		l(v, l(u, grad(PERM[AA], x, y, z), grad(PERM[BA], x - 1, y, z)), l(u, grad(PERM[AB], x, y - 1, z), grad(PERM[BB], x - 1, y - 1, z))),
		l(v, l(u, grad(PERM[AA + 1], x, y, z - 1), grad(PERM[BA + 1], x - 1, y, z - 1)), l(u, grad(PERM[AB + 1], x, y - 1, z - 1), grad(PERM[BB + 1], x - 1, y - 1, z - 1))));
}
function fbm(x: number, y: number, z: number, octaves: number): number {
	let sum = 0, amp = 0.5;
	for (let o = 0; o < octaves; o++) { sum += amp * noise3(x, y, z); x = x * 2.03 + 17.1; y = y * 2.03 + 3.7; z = z * 2.03 + 9.3; amp *= 0.5; }
	return sum;
}

const smin = (a: number, b: number, k: number): number => { const h = Math.max(0, Math.min(1, 0.5 + 0.5 * (b - a) / k)); return b + (a - b) * h - k * h * (1 - h); };
const smax = (a: number, b: number, k: number): number => -smin(-a, -b, k);
const smooth = (a: number, b: number, x: number): number => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

/**
 * What the sea does to the surface of a mass of reef limestone, as a change to its distance (positive: eaten away).
 * `amount` scales it all (a ledge is smaller than an arch).
 */
export function weathering(x: number, y: number, z: number, seed: number, amount: number): number {
	// Warp the stone first, so that nothing below lines up with the axes.
	const wx = x + 0.45 * noise3(x * 0.42 + seed, y * 0.42, z * 0.42);
	const wy = y + 0.3 * noise3(x * 0.42, y * 0.42 + seed, z * 0.42 + 5.2);
	const wz = z + 0.45 * noise3(x * 0.42 + 7.7, y * 0.42, z * 0.42 + seed);
	// Lobes and buttresses a metre or two across: the outline.
	const lobes = fbm(wx * 0.5, wy * 0.5 + seed, wz * 0.5, 2);
	// Crags: ridged noise at two sizes, sharp crests standing out of the stone and V-shaped gullies between them.
	const r1 = 1 - Math.abs(noise3(wx * 0.95, wy * 0.8, wz * 0.95 + seed)), r2 = 1 - Math.abs(noise3(wx * 2.1 + seed, wy * 1.9, wz * 2.1));
	const crags = r1 * r1 * r1 * 0.8 + r2 * r2 * r2 * 0.35;
	// Strata: the rock was laid down in level beds; the softer bottom of each weathers back under the harder top, so
	// the face steps out at each bed's top in a lip with an undercut below it. Not everywhere, and not quite level.
	const bed = (wy + 0.15 * lobes) / 0.55 + seed * 0.37;
	const f = bed - Math.floor(bed);
	const saw = f - smooth(0.8, 1, f);                                   // ramps out over the bed, drops back at its top
	const beds = smooth(-0.3, 0.15, noise3(wx * 0.2 + seed, wy * 0.15, wz * 0.2));
	// Cracks: thin sheets, mostly upright (the noise is stretched along y), cut into the face.
	const sheet = Math.abs(noise3(wx * 0.75 + 3.1, wy * 0.28, wz * 0.75 - seed));
	const crack = Math.max(0, 1 - sheet / 0.06);
	// Pits and solution holes: where a slow noise peaks the stone is eaten deep.
	const pit = Math.max(0, fbm(wx * 1.1 + seed, wy * 1.1, wz * 1.1, 2) - 0.22);
	const grain = noise3(wx * 4.1, wy * 4.1, wz * 4.1 + seed);
	return amount * (-0.5 * lobes - 0.34 * crags + 0.36 * beds * (saw - 0.5) + 0.3 * crack * crack + 1.6 * pit + 0.04 * grain);
}

// -- the mesher ----------------------------------------------------------------------------------------------------------

export interface NetOptions {
	min: Vec3;
	max: Vec3;
	cell: number;
	/** The full field. */
	field: Field;
	/** A cheap field that differs from `field` by less than `margin` everywhere (where it is far from zero, the full field is not asked). */
	bound: Field;
	margin: number;
}

/**
 * A surface net over the field: one vertex in every cell the surface passes through (at the mean of the crossings on
 * its edges), and a quad across every grid edge the surface cuts. Smooth normals; params (crevice, 0, 0, occlusion):
 * crevice 1 on open stone, toward 0 in a hollow.
 */
export function surfaceNet(o: NetOptions): Mesh {
	const h = o.cell, [x0, y0, z0] = o.min;
	const nx = Math.ceil((o.max[0] - x0) / h) + 1, ny = Math.ceil((o.max[1] - y0) / h) + 1, nz = Math.ceil((o.max[2] - z0) / h) + 1;
	const at = (i: number, j: number, k: number): number => i + nx * (j + ny * k);
	// First the full field on a grid four times coarser; then, at full resolution, only in the coarse cells the
	// surface may pass through (a crossing, or a corner near zero). Elsewhere the coarse values, interpolated, stand
	// in: there only their sign matters.
	const C = 4, cx = Math.ceil((nx - 1) / C) + 1, cy = Math.ceil((ny - 1) / C) + 1, cz = Math.ceil((nz - 1) / C) + 1;
	const coarse = new Float32Array(cx * cy * cz);
	const cAt = (i: number, j: number, k: number): number => i + cx * (j + cy * k);
	for (let k = 0; k < cz; k++) for (let j = 0; j < cy; j++) for (let i = 0; i < cx; i++) {
		const x = x0 + i * C * h, y = y0 + j * C * h, z = z0 + k * C * h, w = o.bound(x, y, z);
		coarse[cAt(i, j, k)] = Math.abs(w) > o.margin + C * h ? w : o.field(x, y, z);
	}
	const near = C * h * 0.5;
	const wanted = new Uint8Array(nx * ny * nz);
	for (let k = 0; k < cz - 1; k++) for (let j = 0; j < cy - 1; j++) for (let i = 0; i < cx - 1; i++) {
		let lo = 1e9, hi = -1e9;
		for (let c = 0; c < 8; c++) { const w = coarse[cAt(i + (c & 1), j + ((c >> 1) & 1), k + (c >> 2))]; lo = Math.min(lo, w); hi = Math.max(hi, w); }
		if (lo > near || hi < -near) continue;
		for (let kk = k * C; kk <= Math.min(nz - 1, (k + 1) * C); kk++) for (let jj = j * C; jj <= Math.min(ny - 1, (j + 1) * C); jj++) for (let ii = i * C; ii <= Math.min(nx - 1, (i + 1) * C); ii++) wanted[at(ii, jj, kk)] = 1;
	}
	const f = new Float32Array(nx * ny * nz);
	for (let k = 0; k < nz; k++) {
		const kc = Math.min(cz - 2, Math.floor(k / C)), tk = k / C - kc;
		for (let j = 0; j < ny; j++) {
			const jc = Math.min(cy - 2, Math.floor(j / C)), tj = j / C - jc;
			for (let i = 0; i < nx; i++) {
				if (wanted[at(i, j, k)]) { f[at(i, j, k)] = o.field(x0 + i * h, y0 + j * h, z0 + k * h); continue; }
				const ic = Math.min(cx - 2, Math.floor(i / C)), ti = i / C - ic;
				const q = ic + cx * (jc + cy * kc), sy = cx, sz = cx * cy;
				const a0 = coarse[q] + ti * (coarse[q + 1] - coarse[q]), a1 = coarse[q + sy] + ti * (coarse[q + sy + 1] - coarse[q + sy]);
				const b0 = coarse[q + sz] + ti * (coarse[q + sz + 1] - coarse[q + sz]), b1 = coarse[q + sz + sy] + ti * (coarse[q + sz + sy + 1] - coarse[q + sz + sy]);
				const a = a0 + tj * (a1 - a0), b = b0 + tj * (b1 - b0);
				f[at(i, j, k)] = a + tk * (b - a);
			}
		}
	}
	/** The field anywhere in the box, from the grid. */
	const sample = (x: number, y: number, z: number): number => {
		const fx = Math.max(0, Math.min(nx - 1.001, (x - x0) / h)), fy = Math.max(0, Math.min(ny - 1.001, (y - y0) / h)), fz = Math.max(0, Math.min(nz - 1.001, (z - z0) / h));
		const i = Math.floor(fx), j = Math.floor(fy), k = Math.floor(fz), ti = fx - i, tj = fy - j, tk = fz - k;
		const c = (a: number, b: number, d: number): number => f[at(i + a, j + b, k + d)];
		const l = (t: number, a: number, b: number): number => a + t * (b - a);
		return l(tk, l(tj, l(ti, c(0, 0, 0), c(1, 0, 0)), l(ti, c(0, 1, 0), c(1, 1, 0))), l(tj, l(ti, c(0, 0, 1), c(1, 0, 1)), l(ti, c(0, 1, 1), c(1, 1, 1))));
	};
	// Vertices.
	const b = new MeshBuilder();
	const cellVertex = new Int32Array((nx - 1) * (ny - 1) * (nz - 1)).fill(-1);
	const cellAt = (i: number, j: number, k: number): number => i + (nx - 1) * (j + (ny - 1) * k);
	const corners: [number, number, number][] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
	const edges: [number, number][] = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
	const v = new Float64Array(8);
	for (let k = 0; k < nz - 1; k++) for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
		let inside = 0;
		for (let c = 0; c < 8; c++) { v[c] = f[at(i + corners[c][0], j + corners[c][1], k + corners[c][2])]; if (v[c] < 0) inside++; }
		if (inside === 0 || inside === 8) continue;
		let sx = 0, sy = 0, sz = 0, n = 0;
		for (const [a, c] of edges) {
			if ((v[a] < 0) === (v[c] < 0)) continue;
			const t = v[a] / (v[a] - v[c]);
			sx += corners[a][0] + t * (corners[c][0] - corners[a][0]);
			sy += corners[a][1] + t * (corners[c][1] - corners[a][1]);
			sz += corners[a][2] + t * (corners[c][2] - corners[a][2]);
			n++;
		}
		cellVertex[cellAt(i, j, k)] = b.vertex([x0 + (i + sx / n) * h, y0 + (j + sy / n) * h, z0 + (k + sz / n) * h], [0, 1, 0], 1, 0, 0, 1);
	}
	// Faces: around each cut edge, the four cells that share it, wound so that the face looks out of the stone.
	for (let axis = 0; axis < 3; axis++) {
		const e = [0, 0, 0]; e[axis] = 1;
		const bAxis = (axis + 1) % 3, cAxis = (axis + 2) % 3;
		const lim = [nx, ny, nz];
		for (let k = 0; k < nz - e[2]; k++) for (let j = 0; j < ny - e[1]; j++) for (let i = 0; i < nx - e[0]; i++) {
			const idx = [i, j, k];
			if (idx[bAxis] < 1 || idx[cAxis] < 1 || idx[bAxis] >= lim[bAxis] - 1 || idx[cAxis] >= lim[cAxis] - 1) continue;
			const fa = f[at(i, j, k)], fb = f[at(i + e[0], j + e[1], k + e[2])];
			if ((fa < 0) === (fb < 0)) continue;
			const cell = (db: number, dc: number): number => {
				const q = [i, j, k]; q[bAxis] += db; q[cAxis] += dc;
				return cellVertex[cellAt(q[0], q[1], q[2])];
			};
			const p0 = cell(-1, -1), p1 = cell(0, -1), p2 = cell(0, 0), p3 = cell(-1, 0);
			if (p0 < 0 || p1 < 0 || p2 < 0 || p3 < 0) continue;
			if (fa < 0) b.quad(p0, p1, p2, p3); else b.quad(p0, p3, p2, p1);
		}
	}
	b.smoothNormals();
	// Shelter, from the field: how much stone stands in front of the surface within a metre or so, and whether it lies
	// in a crevice (stone close in front of it).
	const d = b.data;
	for (let i = 0; i < b.count; i++) {
		const q = i * 10, px = d[q], py = d[q + 1], pz = d[q + 2], ux = d[q + 3], uy = d[q + 4], uz = d[q + 5];
		let lost = 0;
		for (const [s, w] of [[0.15, 0.3], [0.35, 0.3], [0.7, 0.25], [1.3, 0.15]]) lost += w * Math.max(0, s - sample(px + ux * s, py + uy * s, pz + uz * s)) / s;
		const open = sample(px + ux * 0.22, py + uy * 0.22, pz + uz * 0.22) / 0.22;
		d[q + 6] = Math.max(0, Math.min(1, open));
		d[q + 9] = Math.max(0.15, Math.min(1, 1 - 1.15 * lost));
	}
	return b.build();
}

// -- the shapes ---------------------------------------------------------------------------------------------------------

/** A bent column of rock: a polyline, its radius at each point, and how much wider it is across (z) than up. */
export interface Spine {
	points: Vec3[];
	radii: number[];
	/** Its bounding box, grown by the radius (filled in by archField). */
	lo?: Vec3;
	hi?: Vec3;
}

/** Distance to the spine's surface (approximately), with the column `wide` times as thick along z. */
function spineDistance(s: Spine, x: number, y: number, z: number, wide: number): number {
	let best = 1e9;
	const zz = z / wide;
	for (let i = 0; i < s.points.length - 1; i++) {
		const a = s.points[i], c = s.points[i + 1];
		const ex = c[0] - a[0], ey = c[1] - a[1], ez = (c[2] - a[2]) / wide;
		const px = x - a[0], py = y - a[1], pz = zz - a[2] / wide;
		const t = Math.max(0, Math.min(1, (px * ex + py * ey + pz * ez) / (ex * ex + ey * ey + ez * ez)));
		const dx = px - t * ex, dy = py - t * ey, dz = pz - t * ez;
		const dist = Math.sqrt(dx * dx + dy * dy + dz * dz) - (s.radii[i] + t * (s.radii[i + 1] - s.radii[i]));
		if (dist < best) best = dist;
	}
	return best * Math.min(1, wide);
}

/** The spine of a natural arch across x, from foot to foot, `rise` metres high at its crown. */
export function archSpine(r: () => number, span: number, rise: number, offset: Vec3 = [0, 0, 0], yaw = 0): Spine {
	const points: Vec3[] = [], radii: number[] = [];
	const lean = (r() - 0.5) * 0.5, bow = 0.25 + r() * 0.35, phase = r() * 6.28, skew = (r() - 0.5) * 0.25;
	const c = Math.cos(yaw), s = Math.sin(yaw);
	const steps = 24;
	for (let i = 0; i <= steps; i++) {
		const a = Math.PI * (i / steps), up = Math.sin(a);
		// A flattened, slightly lop-sided curve; it wanders across too, so the arch is not a hoop.
		const lx = -Math.cos(a + skew * up) * span;
		const ly = Math.pow(up, 0.7) * (rise + 1.3) - 1.3 + 0.2 * Math.sin(a * 3 + phase);
		const lz = bow * Math.sin(a * 2 + phase) + lean * up;
		points.push([offset[0] + c * lx + s * lz, offset[1] + ly, offset[2] - s * lx + c * lz]);
		// Massive at the feet, slimmer over the crown.
		radii.push(0.6 + 0.6 * Math.pow(1 - up, 1.4) + 0.07 * Math.sin(a * 5 + phase));
	}
	return { points, radii };
}

/**
 * The field of one or more arches standing on the ground (`ground(x, z)`: its height in the mesh's frame): the spines
 * merged, flared into the sand at their feet, weathered, and cut off a little under the seabed. `holes` are upright
 * shafts (x, z, radius) eaten through the stone: skylights in a tunnel's roof.
 */
export function archField(spines: Spine[], ground: (x: number, z: number) => number, seed: number, holes: [number, number, number][] = []): { field: Field; bound: Field } {
	for (const s of spines) {
		s.lo = [1e9, 1e9, 1e9]; s.hi = [-1e9, -1e9, -1e9];
		s.points.forEach((p, i) => { for (let c = 0; c < 3; c++) { s.lo![c] = Math.min(s.lo![c], p[c] - s.radii[i] * 1.3); s.hi![c] = Math.max(s.hi![c], p[c] + s.radii[i] * 1.3); } });
	}
	const base = (x: number, y: number, z: number): number => {
		let d = 1e9;
		for (const s of spines) {
			// (A spine whose box is further off than the nearest surface found, and the blend, cannot matter.)
			const bx = Math.max(s.lo![0] - x, 0, x - s.hi![0]), by = Math.max(s.lo![1] - y, 0, y - s.hi![1]), bz = Math.max(s.lo![2] - z, 0, z - s.hi![2]);
			const box = Math.sqrt(bx * bx + by * by + bz * bz);
			d = box > d + 1.1 ? Math.min(d, box) : smin(d, spineDistance(s, x, y, z, 1.2), 1.1);
		}
		const g = ground(x, z);
		// A talus of fallen rock and sand banked against the feet.
		d -= 0.75 * smooth(1.6, -0.3, y - g);
		for (const [hx, hz, hr] of holes) d = smax(d, hr - Math.hypot(x - hx, z - hz), 0.4);
		return Math.max(d, g - 0.9 - y);
	};
	return {
		bound: base,
		field: (x, y, z) => {
			const g = ground(x, z);
			return Math.max(base(x, y, z) + weathering(x, y, z, seed, 1) * smooth(-1.2, 0.4, y - g), g - 0.9 - y);
		}
	};
}

/** A shelf standing out of a reef wall toward +x: rooted at x < 0, its lip `reach` out, thick at the root, thin at the lip. */
export function ledgeField(seed: number, reach: number, wide: number): { field: Field; bound: Field } {
	const base = (x: number, y: number, z: number): number => {
		// The outline: a lobed half-disc, wider than it reaches.
		const a = Math.atan2(z / wide, Math.max(1e-3, x) / reach);
		const edge = 1 + 0.18 * noise3(a * 1.7 + seed, seed, 0.5) + 0.08 * Math.sin(a * 5 + seed);
		const plan = (Math.hypot(Math.max(0, x) / reach, z / wide) - edge) * Math.min(reach, wide);
		// Flat on top, sloping a little down at the lip; the underside bellies, thickest at the root.
		const out = Math.max(0, Math.min(1, x / reach));
		const top = 0.04 - 0.08 * out * out, bottom = top - (0.1 + 0.42 * Math.pow(1 - out, 1.6)) - 0.3 * Math.max(0, -x);
		const slab = Math.max(y - top, bottom - y);
		return smax(smax(plan, slab, 0.12), -x - 1.0, 0.1);
	};
	return {
		bound: base,
		field: (x, y, z) => base(x, y, z) + weathering(x * 1.4, y * 1.4, z * 1.4, seed, 0.42)
	};
}
