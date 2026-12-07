// Which lamps and windows light which part of a room, worked out once: the rooms, their lights and what stands in
// them never move.
//
// A room's lights (lights.ts `zone`) are few, but a fragment that asks every one of them "do you reach me?" pays for
// each, and most of the answers are no: the lamp is in the next room of the flat, behind a wall. So each zone
// (zones.ts) gets a grid of cells half a metre wide, and each cell the list of the lights that can light something in
// it: those within reach of it and in sight of it. "In sight" is found with rays from the light to points all
// through the cell, tested against the building's large faces (walls, floors, doors, cupboards: what casts the
// shadows that matter at this scale; the lamps' shadow maps then draw the shadows themselves, of everything). A
// fragment looks up its cell and loops over that list alone (common.glsl localLights()).

import type { LocalLight } from './lights.ts';
import { ZONES, zoneBox } from './zones.ts';
import type { Vec3 } from './world.ts';

/** A cell's width (m). */
export const GRID_CELL = 0.5;
/** A cell's list: two words, twelve bits of counts and thirteen lights of four bits each (their place in the zone's list). */
export const CELL_LIGHTS = 13;
/** Faces smaller than this (m2) are furniture's detail and cloth: left to the shadow maps. */
const MIN_AREA = 0.045;
/** Nothing nearer a light than this stands in its way (renderer.ts LAMP_NEAR: the same holds for its shadow map). */
const NEAR = 0.28;

export interface ZoneGrid {
	/** The grid's corner, its cells along x, y, z, and where its cells begin in `cells` (in cells). */
	min: Vec3;
	size: [number, number, number];
	first: number;
	/** The zone's box, and the openings one sees out of it through (see openings() below). */
	box: { min: Vec3; max: Vec3 };
	portals: Portal[];
}

/**
 * An opening in a zone's shell (a window, an open door, a stairwell): a rectangle on the plane `at` along `axis`,
 * a little outside the zone's box on the side `side` (-1 or 1), spanning lo..hi on the two other axes.
 */
export interface Portal { axis: number; side: number; at: number; lo: [number, number]; hi: [number, number] }

/**
 * `zoneLights[zone]`: the zone's lights in the order they have in the renderer's buffer (its windows, then the
 * lamps that are always on, then a home's lamps; at most 16). Returns each zone's grid and all the cells, two words
 * each: bits 0..3 how many windows the cell lists, 4..7 how many always-lit lamps, 8..11 how many of a home's lamps,
 * `casts`: whether a light has shadow maps. Only such a light is tested for sight: one without shadows shines
 * through whatever stands in its way, and a list that left it out behind a wall would cut its light off along the
 * cells' edges.
 * Then four bits a light (five in the first word, eight in the second), group by group, in the zone's order.
 */
export function buildLightGrids(vertices: Float32Array, stride: number, indices: Uint32Array, zoneLights: LocalLight[][], casts: (light: LocalLight) => boolean): { grids: (ZoneGrid | null)[]; cells: Uint32Array } {
	const boxes = Array.from({ length: ZONES }, (_, zone) => (zoneLights[zone]?.length ? zoneBox(zone) : null));
	// The large faces near each zone, as corner triples.
	const faces: number[][] = boxes.map(() => []);
	const PAD = 0.3;   // (... and the walls round it, both their faces: OUT below)
	for (let t = 0; t < indices.length; t += 3) {
		const a = indices[t] * stride, b = indices[t + 1] * stride, c = indices[t + 2] * stride;
		const ax = vertices[a], ay = vertices[a + 1], az = vertices[a + 2];
		const ux = vertices[b] - ax, uy = vertices[b + 1] - ay, uz = vertices[b + 2] - az;
		const vx = vertices[c] - ax, vy = vertices[c + 1] - ay, vz = vertices[c + 2] - az;
		const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
		if (nx * nx + ny * ny + nz * nz < 4 * MIN_AREA * MIN_AREA) continue;
		for (let zone = 1; zone < ZONES; zone++) {
			const box = boxes[zone];
			if (!box) continue;
			let out = false;
			for (let k = 0; k < 3 && !out; k++) {
				const p0 = vertices[a + k], p1 = vertices[b + k], p2 = vertices[c + k];
				out = Math.max(p0, p1, p2) < box.min[k] - PAD - OUT || Math.min(p0, p1, p2) > box.max[k] + PAD + OUT;
			}
			if (!out) faces[zone].push(ax, ay, az, ux, uy, uz, vx, vy, vz);
		}
	}
	const grids: (ZoneGrid | null)[] = boxes.map(() => null);
	const words: number[] = [];
	for (let zone = 1; zone < ZONES; zone++) {
		const box = boxes[zone];
		if (!box) continue;
		const lights = zoneLights[zone];
		const size = [0, 1, 2].map((k) => Math.max(1, Math.ceil((box.max[k] - box.min[k]) / GRID_CELL))) as [number, number, number];
		const blocked = occluders(faces[zone], box, PAD + OUT);
		grids[zone] = { min: box.min, size, first: words.length / 2, box, portals: openings(box, blocked) };
		const kind = (l: LocalLight) => (l.window ? 0 : l.always === 2 ? 2 : 1);
		const corner: Vec3 = [0, 0, 0], to: Vec3 = [0, 0, 0], from: Vec3 = [0, 0, 0];
		for (let iz = 0; iz < size[2]; iz++)
			for (let iy = 0; iy < size[1]; iy++)
				for (let ix = 0; ix < size[0]; ix++) {
					const lo: Vec3 = [box.min[0] + ix * GRID_CELL, box.min[1] + iy * GRID_CELL, box.min[2] + iz * GRID_CELL];
					const found: { id: number; kind: number; gives: number }[] = [];
					lights.forEach((l, id) => {
						// Within reach of the cell?
						let d2 = 0;
						for (let k = 0; k < 3; k++) {
							const d = Math.max(lo[k] - l.pos[k], 0, l.pos[k] - lo[k] - GRID_CELL);
							d2 += d * d;
						}
						if (d2 >= l.range * l.range) return;
						// A window lights only what is in front of its pane.
						if (l.window && l.dir) {
							let front = false;
							for (let c = 0; c < 8 && !front; c++) {
								for (let k = 0; k < 3; k++) corner[k] = lo[k] + ((c >> k) & 1) * GRID_CELL - l.pos[k];
								front = corner[0] * l.dir[0] + corner[1] * l.dir[1] + corner[2] * l.dir[2] > 0;
							}
							if (!front) return;
						}
						// In sight: a ray to the cell's middle first, then to points all through the cell and a little
						// round it, from points all over what shines (a pane is wide). The first that arrives settles it.
						const wide = l.window ? 0.42 * Math.sqrt(l.window) : (l.size ?? 0.07);
						const across: Vec3 = l.window && l.dir ? [l.dir[2], 0, -l.dir[0]] : [1, 0, 0];
						let seen = !casts(l);
						for (let n = 0; n < RAYS && !seen; n++) {
							for (let k = 0; k < 3; k++) to[k] = lo[k] + (n === 0 ? 0.5 : -0.2 + 1.4 * halton(n, 2 + (k === 0 ? 0 : k === 1 ? 1 : 3))) * GRID_CELL;
							const s = n === 0 ? 0 : 2 * halton(n, 11) - 1, h = n === 0 ? 0 : 2 * halton(n, 13) - 1;
							from[0] = l.pos[0] + across[0] * s * wide;
							from[1] = l.pos[1] + h * wide;
							from[2] = l.pos[2] + across[2] * s * wide;
							seen = !blocked(from, to);
						}
						if (!seen) return;
						const r2 = Math.max(d2, 0.25), w = Math.max(0, 1 - (r2 * r2) / l.range ** 4);
						found.push({ id, kind: kind(l), gives: Math.max(...l.color) * w * w * (l.window ? l.window / (Math.PI * r2 + l.window) : 1 / (r2 + 1)) });
					});
					// (More than a cell can list: the weakest lamps go.)
					found.sort((a, c) => c.gives - a.gives);
					// (Within a group in the zone's own order, its strongest lamp first: which lamp is "the first" must not
					// change from one cell to the next, or the highlight and the soft shadow would change hands there.)
					const listed = found.slice(0, CELL_LIGHTS).sort((a, c) => a.kind - c.kind || a.id - c.id);
					const count = (k: number) => listed.filter((f) => f.kind === k).length;
					let w0 = count(0) | (count(1) << 4) | (count(2) << 8), w1 = 0;
					listed.forEach((f, n) => {
						if (n < 5) w0 |= f.id << (12 + 4 * n);
						else w1 |= f.id << (4 * (n - 5));
					});
					words.push(w0 >>> 0, w1 >>> 0);
				}
	}
	return { grids, cells: new Uint32Array(words) };
}

/** How far outside a zone's box its openings are looked for (m): beyond the outer face of its walls. */
const OUT = 0.5;

/**
 * Where one can see out of a zone: each side of its box, moved OUT beyond the walls, is cut into squares a quarter
 * of a metre wide, and a square is open if a ray from somewhere in the room reaches it. Open squares that touch are
 * gathered into rectangles, each widened by a square all round: the zone's portals. From inside the zone, whatever
 * is not in it can only be seen through one of them (renderer.ts leaves the rest undrawn).
 */
function openings(box: { min: Vec3; max: Vec3 }, blocked: (from: Vec3, to: Vec3) => boolean): Portal[] {
	const STEP = 0.25, portals: Portal[] = [];
	// (Eyes: points all through the room.)
	const eyes: Vec3[] = [];
	for (let n = 1; n <= 48; n++) eyes.push([0, 1, 2].map((k) => box.min[k] + (0.06 + 0.88 * halton(n, [2, 3, 5][k])) * (box.max[k] - box.min[k])) as Vec3);
	const to: Vec3 = [0, 0, 0];
	for (let axis = 0; axis < 3; axis++)
		for (const side of [-1, 1]) {
			const u = (axis + 1) % 3, v = (axis + 2) % 3, at = side < 0 ? box.min[axis] - OUT : box.max[axis] + OUT;
			const nu = Math.ceil((box.max[u] - box.min[u] + 2 * OUT) / STEP), nv = Math.ceil((box.max[v] - box.min[v] + 2 * OUT) / STEP);
			const open = new Uint8Array(nu * nv);
			for (let j = 0; j < nv; j++)
				for (let i = 0; i < nu; i++) {
					to[axis] = at; to[u] = box.min[u] - OUT + (i + 0.5) * STEP; to[v] = box.min[v] - OUT + (j + 0.5) * STEP;
					if (eyes.some((eye) => !blocked(eye, to))) open[j * nu + i] = 1;
				}
			// Rectangles round the patches of open squares.
			for (let start = 0; start < open.length; start++) {
				if (open[start] !== 1) continue;
				let i0 = nu, i1 = 0, j0 = nv, j1 = 0;
				const stack = [start];
				open[start] = 2;
				while (stack.length) {
					const c = stack.pop()!, i = c % nu, j = (c - i) / nu;
					i0 = Math.min(i0, i); i1 = Math.max(i1, i); j0 = Math.min(j0, j); j1 = Math.max(j1, j);
					for (const [di, dj] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
						const a = i + di, b = j + dj;
						if (a >= 0 && a < nu && b >= 0 && b < nv && open[b * nu + a] === 1) { open[b * nu + a] = 2; stack.push(b * nu + a); }
					}
				}
				portals.push({ axis, side, at, lo: [box.min[u] - OUT + (i0 - 1) * STEP, box.min[v] - OUT + (j0 - 1) * STEP], hi: [box.min[u] - OUT + (i1 + 2) * STEP, box.min[v] - OUT + (j1 + 2) * STEP] });
			}
		}
	return portals;
}

/** Rays per light and cell before the light is taken to be out of the cell's sight. */
const RAYS = 40;

/** The Halton sequence: points that fill an interval evenly, in any number of them. */
function halton(n: number, base: number): number {
	let f = 1, r = 0;
	for (let i = n; i > 0; i = Math.floor(i / base)) {
		f /= base;
		r += f * (i % base);
	}
	return r;
}

/**
 * The faces (corner, edge, edge: nine numbers each) sorted into a grid of their own over the box; returns the test
 * "does a face stand between `from` and `to`?" (not counting what is within NEAR of `from`): the segment walks the
 * grid's cells and is tried against the faces listed in each (Möller and Trumbore's intersection test).
 */
function occluders(faces: number[], box: { min: Vec3; max: Vec3 }, pad: number): (from: Vec3, to: Vec3) => boolean {
	const STEP = 0.5, min = box.min.map((x) => x - pad), n = [0, 1, 2].map((k) => Math.ceil((box.max[k] + pad - min[k]) / STEP));
	const count = faces.length / 9, lists: number[][] = Array.from({ length: n[0] * n[1] * n[2] }, () => []);
	for (let f = 0; f < count; f++) {
		const o = f * 9, lo = [0, 0, 0], hi = [0, 0, 0];
		for (let k = 0; k < 3; k++) {
			const a = faces[o + k], b = a + faces[o + 3 + k], c = a + faces[o + 6 + k];
			lo[k] = Math.max(0, Math.floor((Math.min(a, b, c) - min[k]) / STEP));
			hi[k] = Math.min(n[k] - 1, Math.floor((Math.max(a, b, c) - min[k]) / STEP));
		}
		for (let z = lo[2]; z <= hi[2]; z++) for (let y = lo[1]; y <= hi[1]; y++) for (let x = lo[0]; x <= hi[0]; x++) lists[(z * n[1] + y) * n[0] + x].push(o);
	}
	const tried = new Int32Array(count).fill(-1);
	let ray = 0;
	return (from, to) => {
		ray++;
		const dx = to[0] - from[0], dy = to[1] - from[1], dz = to[2] - from[2];
		const length = Math.hypot(dx, dy, dz);
		if (length <= NEAR) return false;
		const t0 = NEAR / length, t1 = 1 - 0.02 / length;
		// The segment, clipped to the grid, cell by cell (Amanatides and Woo's traversal).
		const d = [dx, dy, dz], cell = [0, 0, 0], step = [0, 0, 0], next = [0, 0, 0], delta = [0, 0, 0];
		let t = t0, end = t1;
		for (let k = 0; k < 3; k++) {
			const lo = (min[k] - from[k]) / d[k], hi = (min[k] + n[k] * STEP - from[k]) / d[k];
			if (d[k] === 0) { if (from[k] < min[k] || from[k] >= min[k] + n[k] * STEP) return false; continue; }
			t = Math.max(t, Math.min(lo, hi));
			end = Math.min(end, Math.max(lo, hi));
		}
		if (t >= end) return false;
		for (let k = 0; k < 3; k++) {
			const p = from[k] + d[k] * t;
			cell[k] = Math.min(n[k] - 1, Math.max(0, Math.floor((p - min[k]) / STEP)));
			step[k] = d[k] > 0 ? 1 : -1;
			delta[k] = d[k] === 0 ? Infinity : STEP / Math.abs(d[k]);
			next[k] = d[k] === 0 ? Infinity : (min[k] + (cell[k] + (d[k] > 0 ? 1 : 0)) * STEP - from[k]) / d[k];
		}
		for (;;) {
			for (const o of lists[(cell[2] * n[1] + cell[1]) * n[0] + cell[0]]) {
				if (tried[o / 9] === ray) continue;
				tried[o / 9] = ray;
				const ux = faces[o + 3], uy = faces[o + 4], uz = faces[o + 5], vx = faces[o + 6], vy = faces[o + 7], vz = faces[o + 8];
				const px = dy * vz - dz * vy, py = dz * vx - dx * vz, pz = dx * vy - dy * vx;
				const det = ux * px + uy * py + uz * pz;
				if (det > -1e-9 && det < 1e-9) continue;
				const sx = from[0] - faces[o], sy = from[1] - faces[o + 1], sz = from[2] - faces[o + 2];
				const u = (sx * px + sy * py + sz * pz) / det;
				if (u < 0 || u > 1) continue;
				const qx = sy * uz - sz * uy, qy = sz * ux - sx * uz, qz = sx * uy - sy * ux;
				const v = (dx * qx + dy * qy + dz * qz) / det;
				if (v < 0 || u + v > 1) continue;
				const hit = (vx * qx + vy * qy + vz * qz) / det;
				if (hit > t0 && hit < t1) return true;
			}
			const k = next[0] < next[1] ? (next[0] < next[2] ? 0 : 2) : next[1] < next[2] ? 1 : 2;
			if (next[k] >= end) return false;
			cell[k] += step[k];
			if (cell[k] < 0 || cell[k] >= n[k]) return false;
			next[k] += delta[k];
		}
	};
}
