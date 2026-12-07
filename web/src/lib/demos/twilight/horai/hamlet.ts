// The farming hamlet on the south-west meadow: fields, a house, a well and a mill, enough to live off a floating island.
//
//   paddies     four terraces: world.ts digs the flat beds; here the earth bunds around them with their dry-stone
//               faces on the downhill side, and the sheet of standing water (the young rice is grass: scatter.ts)
//   plots       ridged vegetable beds, cabbages, bean poles (the leafy rows are cards: HAMLET_CARDS)
//   farmhouse   a thatched timber-and-earth house with its door, window, firewood and tools
//   the well    a stone ring, a frame, a pulley and a bucket
//   fences      bamboo, lashed (yotsume-gaki); drying racks with sheaves of rice straw; an orchard
//   paths       flagstones set into the trodden earth of every path, post lanterns every nine metres or so
//   the mill    a hut on the stream; its wheel turns, so it is drawn by hamlet-extra.ts (buildWheel is its mesh)
//
// Everything static goes into the one architecture mesh. What others need is exported: HAMLET_SOLIDS (collisions),
// ANIMAL_SPOTS (where animals like to be), HAMLET_CARDS (sprites for scatter.ts), farmed() (keep wild
// grass, flowers and boulders out of the fields), RICE_ROWS, MILL (the wheel's place).

import { MAT, MeshBuilder, addSphere, placement, v3, type Mat4 } from './mesh.ts';
import type { Solid } from './architecture.ts';
import { farmInterior } from './hamlet-interior.ts';
import { HUT, millInterior, millPitWheel, millPlatform } from './mill.ts';
import { addLight } from './lights.ts';
import { pole, rbox, rope, rotation, roundRect, roundSection, surface, sweep, tag, translation, turned, within, sculpt, stoneField, type Field, sdf, turnedPoly } from './shapes.ts';
import { SPRITE } from './tree.ts';
import {
	HAMLET, HAMLET_PATHS, HOUSE, LANTERNS, MILL, PATH, STREAM, TAU, clamp, groundHeight, mix, noise2, rectDistance, rng,
	smoothstep, type Vec3
} from './world.ts';

export const HAMLET_SOLIDS: Solid[] = [];
/** Sprites the hamlet adds to the ground cards (scatter.ts): crops in rows, vines on the bean poles, the orchard's crowns. */
export const HAMLET_CARDS: { p: Vec3; size: number; n: Vec3; sprite: number; tint: Vec3; mode: number }[] = [];

const ground = groundHeight;
const BED = 0.12; // a paddy's bed under its water
const FARM = { ...HAMLET.farmhouse, hx: 2.1, hz: 3.0 };

export { MILL };   // (world.ts says where the mill is; its wheel and its hut are built here)
const millFrame = (): Mat4 => placement(MILL.x, 0, MILL.z, MILL.yaw);
/** A point of the mill's frame (x downstream, z across the stream towards the hut) in the world. */
const millPoint = (x: number, z: number): [number, number] => {
	const c = Math.cos(MILL.yaw), s = Math.sin(MILL.yaw);
	return [MILL.x + c * x + s * z, MILL.z - s * x + c * z];
};

/** The vegetable plots as they are tilled: a little inside their outlines (world.ts levels the same rectangles). */
const PLOTS = HAMLET.plots.map((p) => ({ x: p.x, z: p.z, hx: p.hx - 0.5, hz: p.hz - 0.5 }));

/** Where young rice stands: rows across each paddy [x0, x1] at every z of `rows`, on the bed at y. */
export const RICE_ROWS = HAMLET.paddies.map((p) => ({
	x0: p.x - p.hx + 0.55, x1: p.x + p.hx - 0.55, z0: p.z - p.hz + 0.55, z1: p.z + p.hz - 0.55, y: p.level - BED, level: p.level
}));

/**
 * Where animals like to be. paddies: wading spots in the water between the rows (y is the bed); yard: the farmhouse's
 * yard, before its door (hens); veranda: a sunny spot on the main house's veranda (a cat).
 */
export const ANIMAL_SPOTS: { paddies: Vec3[]; yard: Vec3; veranda: Vec3 } = (() => {
	const paddies: Vec3[] = [];
	for (const p of HAMLET.paddies) paddies.push([p.x - p.hx * 0.45, p.level - BED, p.z - p.hz * 0.3], [p.x + p.hx * 0.4, p.level - BED, p.z + p.hz * 0.35]);
	const hc = Math.cos(HOUSE.yaw), hs = Math.sin(HOUSE.yaw), fc = Math.cos(FARM.yaw), fs = Math.sin(FARM.yaw);
	const yx = FARM.x + fc * 4.6 + fs * 0.6, yz = FARM.z - fs * 4.6 + fc * 0.6;
	return { paddies, yard: [yx, ground(yx, yz), yz], veranda: [HOUSE.x + hc * 4.0 + hs * 3.4, HOUSE.floor, HOUSE.z - hs * 4.0 + hc * 3.4] };
})();

/** Where the farmhouse's smoke leaves its roof (world). */
export const FARM_SMOKE: Vec3 = [FARM.x, ground(FARM.x, FARM.z) + 5.35, FARM.z];
/** The orchard's crown cards again (12 floats each, as tree.ts cards), for the pass that draws their shadows. */
export const ORCHARD_CARDS: number[] = [];

/** Fields, yards and buildings: wild grass, flowers, bushes and boulders keep out (with `margin` metres to spare). */
export function farmed(x: number, z: number, margin = 0): boolean {
	if (x > -8 && Math.hypot(x - MILL.x, z - MILL.z) > 7) return false;
	for (const p of HAMLET.paddies) if (rectDistance(x, z, p) < 0.05 + margin) return true;
	for (const p of PLOTS) if (rectDistance(x, z, p) < 0.15 + margin) return true;
	const c = Math.cos(FARM.yaw), s = Math.sin(FARM.yaw), dx = x - FARM.x, dz = z - FARM.z;
	if (Math.abs(c * dx - s * dz) < FARM.hx + 0.9 + margin && Math.abs(s * dx + c * dz) < FARM.hz + 0.9 + margin) return true;
	if (Math.hypot(x - HAMLET.well.x, z - HAMLET.well.z) < 1.1 + margin) return true;
	const mc = Math.cos(MILL.yaw), ms = Math.sin(MILL.yaw), ex = x - MILL.x, ez = z - MILL.z;
	const lx = mc * ex - ms * ez, lz = ms * ex + mc * ez;
	return Math.abs(lx) < 2.3 + margin && lz > -1.6 - margin && lz < HUT.z1 + 0.45 + margin;
}

const box = (x: number, z: number, hx: number, hz: number, yaw: number, top?: number): Solid => ({ kind: 'box', x, z, hx, hz, yaw, top });
const circle = (x: number, z: number, r: number, top?: number): Solid => ({ kind: 'circle', x, z, r, top });

// -- paddies -------------------------------------------------------------------------------------------------------------

function addPaddies(b: MeshBuilder) {
	for (const p of HAMLET.paddies) {
		// The standing water: one sheet (props.frag paddyWater ripples and mirrors it).
		const y = p.level, x0 = p.x - p.hx, x1 = p.x + p.hx, z0 = p.z - p.hz, z1 = p.z + p.hz;
		b.quad([x0, y, z0], [x0, y, z1], [x1, y, z1], [x1, y, z0], MAT.PADDY, [[x0, z0], [x0, z1], [x1, z1], [x1, z0]]);
		// The bund: the rectangle's outline with rounded corners, walked once around; at every step the outward direction.
		const R = 0.62, path: { c: [number, number]; o: [number, number]; s: number }[] = [];
		const corners: [number, number, number][] = [[x1 - R, z1 - R, 0], [x0 + R, z1 - R, 0.25], [x0 + R, z0 + R, 0.5], [x1 - R, z0 + R, 0.75]];
		let run = 0;
		const push = (cx: number, cz: number, ox: number, oz: number) => {
			if (path.length) run += Math.hypot(cx - path[path.length - 1].c[0], cz - path[path.length - 1].c[1]);
			path.push({ c: [cx, cz], o: [ox, oz], s: run });
		};
		corners.forEach(([cx, cz, start], k) => {
			for (let i = 0; i <= 6; i++) {
				const a = (start + (i / 6) * 0.25) * TAU;
				push(cx + Math.cos(a) * R, cz + Math.sin(a) * R, Math.cos(a), Math.sin(a));
			}
			// The straight side to the next corner.
			const [nx, nz, ns] = corners[(k + 1) % 4], a = (start + 0.25) * TAU, na = ns * TAU;
			const from: [number, number] = [cx + Math.cos(a) * R, cz + Math.sin(a) * R], to: [number, number] = [nx + Math.cos(na) * R, nz + Math.sin(na) * R];
			const n = Math.ceil(Math.hypot(to[0] - from[0], to[1] - from[1]) / 0.45);
			for (let i = 1; i < n; i++) push(mix(from[0], to[0], i / n), mix(from[1], to[1], i / n), Math.cos(a), Math.sin(a));
		});
		push(path[0].c[0], path[0].c[1], path[0].o[0], path[0].o[1]);
		const N = path.length - 1;
		// The bank's section from the bed, over the crest (35 cm wide, 15 cm above the water), to its outer shoulder.
		const earth: [number, number][] = [[-0.56, -BED - 0.06], [-0.4, -0.03], [-0.25, 0.1], [-0.14, 0.145], [0.02, 0.155], [0.14, 0.148], [0.21, 0.122], [0.245, 0.085], [0.262, 0.045]];   // (rounding over into the wall's batter)
		const wobble = (i: number, k: number) => 0.035 * (noise2(path[i].c[0] * 1.7 + k, path[i].c[1] * 1.7) - 0.5);
		const at = (i: number, across: number, up: number): Vec3 => {
			const { c, o } = path[i];
			return [c[0] + o[0] * across, y + up, c[1] + o[1] * across];
		};
		const earth0 = b.vertexCount;
		surface(b, N, earth.length - 1, (u, v) => {
			const i = Math.round(u * N), k = Math.round(v * (earth.length - 1));
			return at(i, earth[k][0] + wobble(i, 3) * (k > 1 ? 1 : 0), earth[k][1] + wobble(i, 9) * (k > 1 ? 1 : 0));
		}, MAT.SOIL, { closeU: true, flip: true, uv: (u, v) => [u * run, 150 + v] });
		// The dry-stone face: from the shoulder down, battered, to below whatever ground lies outside.
		const foot = path.map(({ c, o }) => Math.min(ground(c[0] + o[0] * 0.5, c[1] + o[1] * 0.5), ground(c[0] + o[0] * 0.9, c[1] + o[1] * 0.9), y - 0.1) - 0.3);
		const batter = [0.262, 0.28, 0.315, 0.36];
		const wall0 = b.vertexCount;
		surface(b, N, 3, (u, v) => {
			const i = Math.round(u * N), k = Math.round(v * 3);
			const up = [0.045 + wobble(i, 9), 0.0, mix(0, foot[i] - y, 0.5), foot[i] - y][k];
			return at(i, batter[k] + (k === 0 ? wobble(i, 3) : 0.02 * (noise2(path[i].s * 2.1, k * 3.3) - 0.5)), up);
		}, MAT.DRYSTONE, { closeU: true, flip: true, uv: (u, _v, q) => [u * run, q[1]] });
		// (Soil and stone are two sheets that meet along the shoulder: there the wall takes the soil's normals, so that
		// the bank rounds over into its face without a seam.)
		for (let i = 0; i <= N; i++) for (let c = 3; c < 6; c++) b.data[(wall0 + i) * MeshBuilder.STRIDE + c] = b.data[(earth0 + (earth.length - 1) * (N + 1) + i) * MeshBuilder.STRIDE + c];
		// A sluice in the bund towards the lower ground: two boards and a bamboo pipe that lets the water down.
		const low = path.reduce((best, _q, i) => (foot[i] < foot[best] ? i : best), 0);
		const { c, o } = path[low];
		pole(b, [c[0] - o[0] * 0.3, y + 0.03, c[1] - o[1] * 0.3], [c[0] + o[0] * 0.62, y - 0.02, c[1] + o[1] * 0.62], 0.035, 0.035, 12, MAT.BAMBOO);
		within(b, [translation(c[0] - o[0] * 0.33, y, c[1] - o[1] * 0.33), rotation('y', Math.atan2(-o[1], o[0]))], () => rbox(b, [0, 0.05, 0], 0.012, 0.13, 0.2, MAT.WOOD, 0.004));
	}
}

// -- vegetable plots -----------------------------------------------------------------------------------------------------

const RIDGE = 0.78;

function addPlots(b: MeshBuilder) {
	const rand = rng(515);
	PLOTS.forEach((p, k) => {
		const y0 = ground(p.x, p.z);
		const rows = Math.round((2 * p.hz) / RIDGE);
		// Ridges and furrows, running the long way; the bed's rim sinks into the ground.
		const height = (x: number, z: number) => {
			const rim = smoothstep(0, 0.35, p.hx - Math.abs(x - p.x)) * smoothstep(0, 0.2, p.hz - Math.abs(z - p.z));
			const t = ((z - p.z + p.hz) / (2 * p.hz)) * rows;
			const ridge = Math.pow(0.5 - 0.5 * Math.cos(t * TAU), 0.8);
			return y0 - 0.06 + rim * (0.07 + 0.17 * ridge + 0.025 * (noise2(x * 3.1, z * 3.1) - 0.5) + 0.02 * (noise2(x * 9.7, z * 9.7) - 0.5));
		};
		surface(b, Math.round((2 * p.hx) / 0.09), rows * 16, (u, v) => {
			const x = p.x + (u * 2 - 1) * p.hx, z = p.z + (v * 2 - 1) * p.hz;
			return [x, height(x, z), z];
		}, MAT.SOIL, { flip: true, ease: true });
		const ridgeZ = (r: number) => p.z - p.hz + ((r + 0.5) / rows) * 2 * p.hz;
		for (let r = 0; r < rows; r++) {
			const z = ridgeZ(r), top = (x: number) => height(x, z);
			const crop = (r + k * 2) % 4;
			if (crop === 0) {
				// Cabbages: a head, loose outer leaves around it.
				for (let x = p.x - p.hx + 0.55; x < p.x + p.hx - 0.4; x += 0.52) {
					const s = mix(0.85, 1.15, rand()), first = b.vertexCount;
					addSphere(b, [x, top(x) + 0.1 * s, z], 0.12 * s, 0.105 * s, 0.12 * s, MAT.LEAF, 2);
					for (let i = 0; i < 6; i++) {
						const a = (i / 6) * TAU + rand();
						within(b, [translation(x, top(x) + 0.05 * s, z), rotation('y', a), rotation('z', 0.55 + 0.3 * rand())], () =>
							addSphere(b, [0.15 * s, 0.0, 0], 0.13 * s, 0.018, 0.11 * s, MAT.LEAF, 1));
					}
					tag(b, first, 0);
				}
			} else if (crop === 3 && k === 1) {
				// Beans: pairs of bamboo poles crossed and tied under a ridge pole, the vines climbing them.
				const xs: number[] = [];
				for (let x = p.x - p.hx + 0.5; x <= p.x + p.hx - 0.45; x += 0.7) xs.push(x);
				for (const x of xs) {
					for (const s of [-1, 1]) {
						const lean = (rand() - 0.5) * 0.06;
						pole(b, [x + lean, top(x) - 0.15, z + s * 0.3], [x - lean, top(x) + 1.95, z - s * 0.07], 0.013, 0.01, 8, MAT.BAMBOO);
						for (let i = 0; i < 9; i++) {
							const t = 0.08 + 0.8 * (i / 8) * mix(0.8, 1, rand()), g = mix(0.7, 1.1, rand());
							HAMLET_CARDS.push({
								p: [x + (rand() - 0.5) * 0.22, top(x) + 1.95 * t, z + s * mix(0.3, -0.07, t) + (rand() - 0.5) * 0.15], size: mix(0.3, 0.42, rand()),
								n: [0, 1, 0], sprite: SPRITE.LEAVES, tint: [0.07 * g, 0.2 * g, 0.045 * g], mode: 2
							});
						}
					}
					rbox(b, [x, top(x) + 1.66, z], 0.022, 0.014, 0.022, MAT.STRAW, 0.006);
				}
				pole(b, [xs[0] - 0.25, top(xs[0]) + 1.68, z], [xs[xs.length - 1] + 0.25, top(xs[xs.length - 1]) + 1.68, z], 0.014, 0.012, 8, MAT.BAMBOO);
			} else {
				// Leafy rows (cards): daikon tops like small ferns, or broad greens.
				const fern = crop === 1;
				for (let x = p.x - p.hx + 0.45; x < p.x + p.hx - 0.3; x += fern ? 0.3 : 0.26) {
					const g = mix(0.75, 1.1, rand()), size = fern ? mix(0.42, 0.55, rand()) : mix(0.3, 0.4, rand());
					HAMLET_CARDS.push({
						p: [x + (rand() - 0.5) * 0.05, top(x) + size * 0.4, z + (rand() - 0.5) * 0.06], size, n: [0, 1, 0],
						sprite: fern ? SPRITE.FERN : SPRITE.LEAVES, tint: fern ? [0.06 * g, 0.19 * g, 0.035 * g] : [0.1 * g, 0.24 * g, 0.05 * g], mode: 2
					});
				}
			}
		}
	});
}

// -- thatch --------------------------------------------------------------------------------------------------------------

/**
 * A thatched hip roof over the origin, its ridge along z: eaves at half sizes (ex, ez), a ridge `ridge` long at each
 * side, the eave's underside at `eaveY`, `rise` to the ridge. The thatch is 40 cm of reed: shaggy, rounded at the hips,
 * cut square along the eave; the ridge is capped with bark held down by bamboo and straw rope.
 */
function thatchRoof(b: MeshBuilder, ex: number, ez: number, ridge: number, eaveY: number, rise: number) {
	const THICK = 0.4;
	// The eave's outline, a rectangle with round corners (a superellipse), walked so that the same u is the same
	// corner at every height: the hips run straight up the mesh's columns.
	const outline = (u: number, hx: number, hz: number): [number, number] => {
		const a = u * TAU, c = Math.cos(a), s = Math.sin(a);
		return [hx * Math.sign(c) * Math.pow(Math.abs(c), 0.4), hz * Math.sign(s) * Math.pow(Math.abs(s), 0.4)];
	};
	// The columns stand closer where the outline turns: evenly spaced along its length plus its turning.
	const COLS = 144, us: number[] = [], M = 4096, arc = [0];
	/** How far round the eave u is, in metres (the reeds' texture must not stretch where the columns crowd). */
	const along = (u: number) => arc[Math.min(M, Math.max(0, Math.round(u * M)))];
	{
		const measure = [0];
		let [px, pz] = outline(0, ex, ez), dir = Math.PI / 2;
		for (let k = 1; k <= M; k++) {
			const [x, z] = outline(k / M, ex, ez), d = Math.atan2(z - pz, x - px);
			const turn = Math.abs(Math.atan2(Math.sin(d - dir), Math.cos(d - dir)));
			measure.push(measure[k - 1] + Math.hypot(x - px, z - pz) + 1.1 * Math.min(turn, 0.2));
			arc.push(arc[k - 1] + Math.hypot(x - px, z - pz));
			[px, pz, dir] = [x, z, d];
		}
		for (let i = 0, k = 0; i <= COLS; i++) {
			const want = (i / COLS) * measure[M];
			while (k < M - 1 && measure[k + 1] < want) k++;
			us.push(i === COLS ? 1 : (k + (want - measure[k]) / Math.max(1e-9, measure[k + 1] - measure[k])) / M);
		}
	}
	const top = (u: number, v: number): Vec3 => {
		const hx = mix(ex, 0.16, Math.pow(v, 0.95)), hz = mix(ez, ridge + 0.1, v);
		const [x, z] = outline(u, hx, hz);
		// Shag: tufts and the steps of the courses.
		const shag = 1 + (0.035 * (noise2(x * 7 + 3, z * 7 + v * 9) - 0.5) + 0.012 * (1 - ((v * 11) % 1))) / Math.max(hx, 0.3);
		return [x * shag, eaveY + THICK + rise * (0.7 * v + 0.3 * Math.sin((v * Math.PI) / 2)) + 0.025 * (noise2(x * 3 + 9, z * 3 + v * 5) - 0.5), z * shag];
	};
	const slope = Math.hypot(rise, ex);
	// (Up to the ridge pole's cap, not over the ridge: the two slopes end under it, as the reeds do.)
	surface(b, COLS, 30, top, MAT.THATCH, { closeU: true, flip: true, ease: true, us, vs: Array.from({ length: 31 }, (_, j) => (j / 30) * 0.955), uv: (u, v) => [along(u), (1 - v) * slope] });
	// The eave: the cut ends of the reeds, then the underside back to the walls.
	// (Two sheets, as the reeds are cut: the butt face, square to the roof's surface, and the underside behind it.)
	const eaveRow = (u: number, k: number): Vec3 => {
		const [x, z] = outline(u, ex, ez);
		if (k === 0) return top(u, 0);
		const scale = [1, 0.965, 0.93, 0.6][k], y = [0, eaveY + THICK * 0.5, eaveY + 0.02, eaveY + 0.14][k];
		return [x * scale, y + (k < 3 ? 0.015 * (noise2(x * 9, z * 9 + k) - 0.5) : 0), z * scale];
	};
	surface(b, COLS, 2, (u, v) => eaveRow(u, Math.round(v * 2)), MAT.THATCH, { closeU: true, us, uv: (u, v) => [along(u), v * 0.4], ao: (_u, v) => (v > 0.5 ? 0.6 : 0.9) });
	surface(b, COLS, 1, (u, v) => eaveRow(u, 2 + Math.round(v)), MAT.THATCH, { closeU: true, us, uv: (u, v) => [along(u), 0.4 + v * 0.2], ao: (_u, v) => (v > 0.5 ? 0.35 : 0.6) });
	const y = eaveY + THICK + rise;
	const cap: Vec3[] = [];
	for (let i = 0; i <= 16; i++) cap.push([0, y + 0.02 + 0.03 * Math.pow(Math.abs(i / 8 - 1), 2), ((i / 8) - 1) * (ridge + 0.32)]);
	sweep(b, cap, roundRect(0.3, 0.12, 0.1, 8), MAT.BARK, { side: [1, 0, 0], around: true });
	for (const s of [-1, 1]) pole(b, [s * 0.27, y + 0.03, -ridge - 0.42], [s * 0.27, y + 0.03, ridge + 0.42], 0.028, 0.028, 10, MAT.BAMBOO);
	pole(b, [0, y + 0.16, -ridge - 0.46], [0, y + 0.16, ridge + 0.46], 0.032, 0.032, 10, MAT.BAMBOO);
	for (let z = -ridge - 0.1; z <= ridge + 0.11; z += (2 * ridge + 0.2) / Math.max(2, Math.round(ridge * 2.2))) {
		const band: Vec3[] = [];
		for (let i = 0; i <= 14; i++) {
			const a = -0.35 + (i / 14) * (Math.PI + 0.7);
			band.push([Math.cos(a) * 0.335, y + 0.02 + Math.sin(a) * 0.15, z]);
		}
		sweep(b, band, roundSection(0.02, 6), MAT.STRAW, { side: [0, 0, 1], around: true });
	}
}

// -- the farmhouse -------------------------------------------------------------------------------------------------------

function addFarmhouse(b: MeshBuilder) {
	const y0 = ground(FARM.x, FARM.z);
	b.transform = placement(FARM.x, y0, FARM.z, FARM.yaw);
	const { hx, hz } = FARM, BASE = 0.26, TOP = 2.3;
	// A footing of field stones; the frame's posts stand on it, earth walls between them, boards below on three sides.
	rbox(b, [0, BASE / 2 - 0.1, 0], hx + 0.14, BASE / 2 + 0.1, hz + 0.14, MAT.DRYSTONE, 0.04, 0.6);
	const zs = [-hz, -hz / 2, 0, hz / 2, hz];
	for (const z of zs) for (const x of [-hx, hx]) rbox(b, [x, (BASE + TOP) / 2, z], 0.075, (TOP - BASE) / 2, 0.075, MAT.WOOD, 0.012, 0.7);
	for (const z of [-hz, hz]) rbox(b, [0, (BASE + TOP) / 2, z], 0.075, (TOP - BASE) / 2, 0.075, MAT.WOOD, 0.012, 0.7);
	for (const x of [-hx, hx]) {
		rbox(b, [x, TOP + 0.09, 0], 0.09, 0.1, hz + 0.25, MAT.WOOD, 0.012);
		rbox(b, [x, BASE + 0.05, 0], 0.085, 0.06, hz, MAT.WOOD, 0.01, 0.7);
	}
	for (const z of [-hz, hz]) {
		rbox(b, [0, TOP + 0.09, z], hx + 0.25, 0.1, 0.09, MAT.WOOD, 0.012);
		rbox(b, [0, BASE + 0.05, z], hx, 0.06, 0.085, MAT.WOOD, 0.01, 0.7);
	}
	const wall = (across: 'x' | 'z', at: number, a0: number, a1: number, y0w: number, y1w: number, mat: number) => {
		const mid = (a0 + a1) / 2, w = (a1 - a0) / 2, c: Vec3 = across === 'z' ? [at, (y0w + y1w) / 2, mid] : [mid, (y0w + y1w) / 2, at];
		const first = b.vertexCount;
		if (across === 'z') rbox(b, c, 0.045, (y1w - y0w) / 2, w, mat, 0.004);
		else rbox(b, c, w, (y1w - y0w) / 2, 0.045, mat, 0.004);
		if (mat === MAT.EARTH) tag(b, first, 1); // raw clay, not the main house's fine plaster
	};
	const DOOR = { z0: -hz / 2 + 0.075, z1: -0.075 }, WIN = { z0: 0.3, z1: hz / 2 - 0.3, y0: 1.15, y1: 1.85 };
	for (let i = 0; i < zs.length - 1; i++) {
		const z0 = zs[i] + 0.075, z1 = zs[i + 1] - 0.075;
		wall('z', -hx, z0, z1, BASE + 0.1, 1.05, MAT.WOOD);
		wall('z', -hx, z0, z1, 1.05, TOP, MAT.EARTH);
		rbox(b, [-hx, 1.05, (z0 + z1) / 2], 0.055, 0.035, (z1 - z0) / 2, MAT.WOOD, 0.006);
		if (i === 1) {
			// The door: boards on battens, slid open along the wall (the room inside: hamlet-interior.ts); a lintel, a short
			// indigo curtain above it, a stone to step on.
			const slid = -(z1 - z0) - 0.1;
			wall('z', hx, z0, z1, 2.0, TOP, MAT.EARTH);
			rbox(b, [hx, 1.97, (z0 + z1) / 2], 0.06, 0.04, (z1 - z0) / 2, MAT.WOOD, 0.006);
			for (let k = 0; k < 5; k++) rbox(b, [hx + 0.075, BASE + 0.1 + 0.82, mix(z0, z1, (k + 0.5) / 5) + slid], 0.016, 0.82, (z1 - z0) / 10 - 0.004, MAT.FLOOR, 0.004);
			for (const yb of [0.55, 1.1, 1.7]) rbox(b, [hx + 0.101, yb, (z0 + z1) / 2 + slid], 0.012, 0.04, (z1 - z0) / 2 - 0.02, MAT.WOOD, 0.004);
			rbox(b, [hx + 0.12, 1.12, z1 - 0.12 + slid], 0.012, 0.07, 0.014, MAT.IRON, 0.004);
			const cloth = b.vertexCount;
			for (let k = 0; k < 3; k++) {
				const w = (z1 - z0 - 0.1) / 3, zc = z0 + 0.05 + w * (k + 0.5);
				surface(b, 6, 4, (u, v) => [hx + 0.085 + 0.012 * Math.sin(u * 7 + k) * v, 1.93 - 0.42 * v, zc + (u - 0.5) * (w - 0.015)], MAT.CLOTH, { uv: (u, v) => [u * w, v * 0.4] });
			}
			tag(b, cloth, 0);
			pole(b, [hx + 0.085, 1.94, z0 - 0.02], [hx + 0.085, 1.94, z1 + 0.02], 0.012, 0.012, 8, MAT.BAMBOO);
			rbox(b, [hx + 0.45, BASE - 0.1, (z0 + z1) / 2], 0.3, 0.12, 0.5, MAT.STONE, 0.05, 0.6);
		} else if (i === 2) {
			// The window: wooden bars before the dark of the room.
			wall('z', hx, z0, z1, BASE + 0.1, WIN.y0, MAT.EARTH);
			wall('z', hx, z0, z1, WIN.y1, TOP, MAT.EARTH);
			wall('z', hx, z0, WIN.z0, WIN.y0, WIN.y1, MAT.EARTH);
			wall('z', hx, WIN.z1, z1, WIN.y0, WIN.y1, MAT.EARTH);
			for (const yb of [WIN.y0, WIN.y1]) rbox(b, [hx + 0.01, yb, (WIN.z0 + WIN.z1) / 2], 0.06, 0.03, (WIN.z1 - WIN.z0) / 2 + 0.05, MAT.WOOD, 0.006);
			for (let k = 0; k <= 7; k++) rbox(b, [hx + 0.02, (WIN.y0 + WIN.y1) / 2, mix(WIN.z0, WIN.z1, k / 7)], 0.014, (WIN.y1 - WIN.y0) / 2, 0.014, MAT.WOOD, 0.004);
		} else {
			wall('z', hx, z0, z1, BASE + 0.1, TOP, MAT.EARTH);
			rbox(b, [hx, 1.2, (z0 + z1) / 2], 0.055, 0.03, (z1 - z0) / 2, MAT.WOOD, 0.006);
		}
	}
	for (const z of [-hz, hz])
		for (const [x0, x1] of [[-hx + 0.075, -0.075], [0.075, hx - 0.075]]) {
			wall('x', z, x0, x1, BASE + 0.1, 1.05, MAT.WOOD);
			wall('x', z, x0, x1, 1.05, TOP, MAT.EARTH);
			rbox(b, [(x0 + x1) / 2, 1.05, z], (x1 - x0) / 2, 0.035, 0.055, MAT.WOOD, 0.006);
		}
	// Rafter ends under the thatch.
	for (let z = -hz - 0.5; z <= hz + 0.51; z += 0.5) for (const s of [-1, 1]) pole(b, [s * (hx - 0.1), TOP + 0.35, z], [s * (hx + 0.72), TOP + 0.02, z], 0.035, 0.03, 8, MAT.WOOD);
	within(b, translation(0, TOP - 0.02, 0), () => thatchRoof(b, hx + 0.85, hz + 0.85, hz - 1.55, 0, 2.5));

	// Firewood under the eave of the south gable: split logs stacked between two stakes, their pale ends outwards.
	const rand = rng(88);
	for (let row = 0; row < 7; row++) {
		const n = 12 - (row % 2);
		for (let i = 0; i < n; i++) {
			const r = mix(0.055, 0.075, rand()), x = -1.25 + (i + (row % 2) * 0.5) * 0.15 + (rand() - 0.5) * 0.02, y = BASE - 0.02 + 0.075 + row * 0.128;
			pole(b, [x, y, hz + 0.13 + rand() * 0.03], [x, y, hz + 0.58 + rand() * 0.06], r, r * mix(0.85, 1, rand()), 9, MAT.BARK, { capMat: MAT.FLOOR });
		}
	}
	for (const x of [-1.4, 0.55]) pole(b, [x, 0, hz + 0.36], [x, 1.25, hz + 0.36], 0.035, 0.03, 8, MAT.WOOD, { ao0: 0.6 });
	// Tools against the front wall: a hoe, a rake with bamboo teeth, a broom; a tub with bamboo hoops; a bench.
	const lean = (z: number, len: number): [Vec3, Vec3] => [[hx + 0.55, 0.02, z], [hx + 0.11, len, z + 0.05]];
	{
		const [a, c] = lean(2.05, 1.5);
		pole(b, a, c, 0.017, 0.015, 8, MAT.WOOD);
		within(b, [translation(a[0], a[1] + 0.03, a[2]), rotation('z', 0.5)], () => rbox(b, [0.09, 0, 0], 0.1, 0.006, 0.07, MAT.IRON, 0.003));
	}
	{
		const [a, c] = lean(2.4, 1.6);
		pole(b, a, c, 0.016, 0.014, 8, MAT.BAMBOO);
		pole(b, [a[0], a[1] + 0.03, a[2] - 0.22], [a[0], a[1] + 0.03, a[2] + 0.22], 0.016, 0.016, 8, MAT.WOOD);
		for (let k = -4; k <= 4; k++) pole(b, [a[0], a[1] + 0.03, a[2] + k * 0.05], [a[0] + 0.1, a[1] - 0.02, a[2] + k * 0.05], 0.005, 0.003, 5, MAT.BAMBOO);
	}
	{
		const [a, c] = lean(2.72, 1.35);
		pole(b, v3.lerp(a, c, 0.25), c, 0.014, 0.013, 8, MAT.BAMBOO);
		const h = v3.lerp(a, c, 0.27), d = v3.norm(v3.sub(a, c));
		within(b, [translation(h[0], h[1], h[2]), rotation('z', Math.atan2(d[0], -d[1]))], () =>
			turned(b, [0, 0, 0], [[0.025, 0], [0.035, -0.06], [0.09, -0.3], [0.1, -0.38], [0, -0.38]], 12, MAT.STRAW, { sz: 0.45 }));
	}
	turned(b, [hx + 0.5, 0, -hz + 0.45], [[0.26, 0], [0.3, 0.5], [0.3, 0.52], [0.275, 0.52], [0.25, 0.06], [0, 0.06]], 24, MAT.WOOD, { grainUp: true, crease: 0.9 });
	for (const yb of [0.1, 0.4]) turned(b, [hx + 0.5, yb, -hz + 0.45], [[0.262 + yb * 0.08, 0], [0.275 + yb * 0.08, 0.012], [0.262 + yb * 0.08, 0.03]], 24, MAT.BAMBOO);
	turned(b, [hx + 0.5, 0.44, -hz + 0.45], [[0, 0], [0.275, 0]], 24, MAT.PADDY);
	rbox(b, [hx + 0.42, 0.42, 0.95], 0.17, 0.02, 0.62, MAT.FLOOR, 0.008);
	for (const s of [-1, 1]) rbox(b, [hx + 0.42, 0.2, 0.95 + s * 0.5], 0.14, 0.2, 0.025, MAT.WOOD, 0.006, 0.6);
	// The room inside, with what stops the walker there: the walls (not the doorway) and the things in the room.
	{
		const ca = Math.cos(FARM.yaw), sa = Math.sin(FARM.yaw);
		farmInterior(b, hx, hz, TOP, (x0, x1, z0, z1, top) => {
			const mx = (x0 + x1) / 2, mz = (z0 + z1) / 2;
			HAMLET_SOLIDS.push(box(FARM.x + ca * mx + sa * mz, FARM.z - sa * mx + ca * mz, Math.abs(x1 - x0) / 2, Math.abs(z1 - z0) / 2, FARM.yaw, top));
		});
	}
	// (the firewood: local (-0.4, hz + 0.4))
	const c = Math.cos(FARM.yaw), s = Math.sin(FARM.yaw);
	HAMLET_SOLIDS.push(box(FARM.x + c * -0.4 + s * (hz + 0.4), FARM.z - s * -0.4 + c * (hz + 0.4), 1.1, 0.35, FARM.yaw, y0 + 1.3));
}

// -- the well ------------------------------------------------------------------------------------------------------------

function addWell(b: MeshBuilder) {
	const { x, z } = HAMLET.well, y0 = ground(x, z);
	b.transform = placement(x, y0, z, 0.5);
	const O: Vec3 = [0, 0, 0];
	// The ring of fitted stones, the dark water down in it, flat stones around its foot.
	// (Real stones, course on course, each with its own lumps and split faces; a smooth shaft of walling inside them.)
	const stones: Field[] = [];
	for (let course = 0; course < 4; course++) {
		const n = 9 + (course % 2), h = 0.2 + 0.03 * (course % 2), yc = -0.08 + course * 0.215;
		for (let k = 0; k < n; k++) {
			const a = ((k + 0.5 * (course % 2)) / n) * TAU, r = 0.655 - 0.012 * course;
			stones.push(stoneField([Math.cos(a) * r, yc + 0.02 * Math.sin(k * 2.7 + course), Math.sin(a) * r], [0.235, h / 2 + 0.05, 0.235], course * 31 + k, 2));
		}
	}
	// (Fitted, not piled: neighbours run into one another a little, and the joints between them stay shallow.)
	const wall: Field = (px, py, pz) => {
		let d = 1e9;
		for (const f of stones) d = sdf.blend(d, f(px, py, pz), 0.05);
		return d;
	};
	sculpt(b, wall, [-0.95, -0.25, -0.95], [0.95, 0.86, 0.95], 0.03, MAT.STONE);
	turned(b, O, [[0.56, 0.6], [0.52, 0.62], [0.5, 0.55], [0.5, -0.9]], 32, MAT.DRYSTONE, { crease: 0.5 });
	turned(b, [0, -0.55, 0], [[0, 0], [0.5, 0]], 32, MAT.PADDY);
	turned(b, O, [[1.15, -0.06], [1.12, 0.03], [0.8, 0.04]], 12, MAT.FLAG);
	// The frame: two posts, a beam, a little roof of boards; under the beam the pulley on an iron strap.
	for (const s of [-1, 1]) rbox(b, [s * 1.0, 1.15, 0], 0.06, 1.2, 0.06, MAT.WOOD, 0.012, 0.6);
	rbox(b, [0, 2.32, 0], 1.2, 0.07, 0.06, MAT.WOOD, 0.012);
	for (const s of [-1, 1]) within(b, [translation(0, 2.56, s * 0.24), rotation('x', s * 0.62)], () => rbox(b, [0, 0, 0], 1.35, 0.015, 0.34, MAT.WOOD, 0.006));
	pole(b, [-1.36, 2.76, 0], [1.36, 2.76, 0], 0.03, 0.03, 10, MAT.WOOD);
	rbox(b, [0, 2.12, 0.035], 0.012, 0.15, 0.004, MAT.IRON, 0.002);
	rbox(b, [0, 2.12, -0.035], 0.012, 0.15, 0.004, MAT.IRON, 0.002);
	within(b, [translation(0, 2.0, 0), rotation('x', Math.PI / 2)], () => {
		turned(b, O, [[0.02, -0.024], [0.13, -0.024], [0.14, -0.016], [0.115, 0], [0.14, 0.016], [0.13, 0.024], [0.02, 0.024]], 28, MAT.WOOD, { crease: 0.9 });
		pole(b, [0, -0.045, 0], [0, 0.045, 0], 0.012, 0.012, 8, MAT.IRON);
	});
	// The rope: up from the bucket on the rim, over the pulley, down into the well.
	const bucket: Vec3 = [0.62, 0.74, 0.05];
	const line: Vec3[] = [[bucket[0], bucket[1] + 0.42, bucket[2]], [0.4, 1.4, 0.02]];
	for (let i = 0; i <= 8; i++) {
		const a = Math.PI * (0.18 + (i / 8) * 0.82);
		line.push([Math.cos(a) * 0.123, 2.0 + Math.sin(a) * 0.123, 0]);
	}
	line.push([-0.123, 1.2, 0], [-0.123, -0.5, 0]);
	rope(b, line, 0.011, MAT.STRAW, 6);
	// The bucket: staves, two bamboo hoops, a rope bail.
	turned(b, bucket, [[0.13, 0], [0.165, 0.3], [0.165, 0.315], [0.15, 0.315], [0.12, 0.03], [0, 0.03]], 24, MAT.WOOD, { grainUp: true, crease: 0.9 });
	for (const yb of [0.06, 0.22]) turned(b, [bucket[0], bucket[1] + yb, bucket[2]], [[0.137 + yb * 0.117, 0], [0.146 + yb * 0.117, 0.01], [0.137 + yb * 0.117, 0.024]], 24, MAT.BAMBOO);
	const bail: Vec3[] = [];
	for (let i = 0; i <= 12; i++) bail.push([bucket[0], bucket[1] + 0.3 + 0.13 * Math.sin((i / 12) * Math.PI), bucket[2] + 0.16 * Math.cos((i / 12) * Math.PI)]);
	rope(b, bail, 0.008, MAT.STRAW, 6);
	HAMLET_SOLIDS.push(circle(x, z, 0.95));
}

// -- bamboo fences -------------------------------------------------------------------------------------------------------

/** A lashed bamboo fence (yotsume-gaki) along a line on the ground: posts, three rails, uprights tied on alternately. */
function addFence(b: MeshBuilder, from: [number, number], to: [number, number], seed: number) {
	const rand = rng(seed);
	const len = Math.hypot(to[0] - from[0], to[1] - from[1]), dx = (to[0] - from[0]) / len, dz = (to[1] - from[1]) / len;
	const at = (s: number, h: number, off = 0): Vec3 => {
		const x = from[0] + dx * s - dz * off, z = from[1] + dz * s + dx * off;
		return [x, ground(x, z) + h, z];
	};
	const posts = Math.max(1, Math.round(len / 1.5));
	for (let i = 0; i <= posts; i++) {
		const s = (i / posts) * len;
		pole(b, at(s, -0.25), at(s, 1.02 + 0.04 * rand()), 0.036, 0.032, 12, MAT.BAMBOO, { ao0: 0.5 });
	}
	const steps = Math.max(2, Math.round(len / 0.7));
	for (const h of [0.28, 0.58, 0.88]) {
		const rail: Vec3[] = [];
		for (let i = 0; i <= steps; i++) rail.push(at((i / steps) * len, h));
		sweep(b, rail, roundSection(0.016, 8), MAT.BAMBOO, { side: [-dz, 0, dx] });
	}
	const n = Math.round(len / 0.27);
	for (let i = 0; i < n; i++) {
		const s = ((i + 0.5) / n) * len, side = i % 2 ? 1 : -1;
		pole(b, at(s, -0.05, side * 0.03), at(s, 0.96 + 0.05 * rand(), side * 0.03), 0.0125, 0.011, 7, MAT.BAMBOO, { ao0: 0.6 });
		// The lashings: black palm rope at every crossing.
		for (const h of [0.28, 0.58, 0.88]) {
			const p = at(s, h, side * 0.012);
			b.box(p, 0.02, 0.022, 0.02, MAT.BLACK);
		}
	}
	const mid = at(len / 2, 0);
	HAMLET_SOLIDS.push(box(mid[0], mid[2], len / 2, 0.07, Math.atan2(-dz, dx), Math.max(at(0, 0)[1], mid[1], at(len, 0)[1]) + 1.05));
}

function addFences(b: MeshBuilder) {
	let seed = 300;
	const run = (pts: [number, number][]) => {
		for (let i = 0; i < pts.length - 1; i++) addFence(b, pts[i], pts[i + 1], seed++);
	};
	// Around the plots, with a gap to walk in by.
	PLOTS.forEach((p) => {
		const x0 = p.x - p.hx - 0.35, x1 = p.x + p.hx + 0.35, z0 = p.z - p.hz - 0.35, z1 = p.z + p.hz + 0.35;
		// The gate is in the west fence.
		run([[x0, p.z - 0.4], [x0, z0], [x1, z0], [x1, z1], [x0, z1], [x0, p.z + 1.2]]);
	});
	// Along the wild side of the upper paddies (deer!).
	const [a, , c] = HAMLET.paddies;
	run([[a.x - a.hx - 1.0, a.z + a.hz - 1], [a.x - a.hx - 1.0, a.z - a.hz - 1.0], [a.x + a.hx + 0.2, a.z - a.hz - 1.0]]);
	run([[c.x - c.hx + 0.6, c.z - c.hz - 1.0], [c.x + c.hx + 0.9, c.z - c.hz - 1.0]]);
}

// -- drying racks --------------------------------------------------------------------------------------------------------

function addRack(b: MeshBuilder, x: number, z: number, yaw: number, length: number, seed: number) {
	const rand = rng(seed), y0 = ground(x, z);
	b.transform = placement(x, y0, z, yaw);
	const half = length / 2, TOPY = 1.5;
	// Tripods of bamboo and a pole across them.
	for (const sx of [-half, 0, half]) {
		for (const [dx, dz] of [[0.0, 0.55], [0.0, -0.55], [sx === 0 ? 0.3 : Math.sign(sx) * 0.5, 0]]) pole(b, [sx + dx, -0.1, dz], [sx - dx * 0.12, TOPY + 0.18, -dz * 0.12], 0.026, 0.02, 9, MAT.BAMBOO, { ao0: 0.6 });
		const tie: Vec3[] = [];
		for (let i = 0; i <= 10; i++) tie.push([sx + 0.05 * Math.cos((i / 10) * TAU), TOPY + 0.04 + 0.006 * i, 0.05 * Math.sin((i / 10) * TAU)]);
		rope(b, tie, 0.009, MAT.STRAW, 5);
	}
	pole(b, [-half - 0.35, TOPY, 0], [half + 0.35, TOPY, 0], 0.03, 0.027, 10, MAT.BAMBOO);
	// Sheaves of rice straw astride the pole: tied below the ears, the stalks splayed to both sides.
	for (let sx = -half + 0.14; sx < half - 0.1; sx += 0.2) {
		if (Math.abs(sx) < 0.12 || rand() < 0.08) continue;
		const side = Math.round(sx / 0.2) % 2 ? 1 : -1, len = mix(0.6, 0.78, rand()), tilt = side * mix(0.28, 0.42, rand());
		within(b, [translation(sx, TOPY + 0.02, 0), rotation('x', tilt), rotation('y', rand() * 3)], () => {
			// From the ragged ears above the pole, through the tie, down to the ragged cut ends of the stalks.
			const k = rand() * 50;
			surface(b, 20, 14, (u, v) => {
				const a = u * TAU, y = mix(0.3, -len, v), ca = Math.cos(a), sa = Math.sin(a);
				const waist = v < 0.38 ? mix(0.075, 0.036, smoothstep(0, 0.38, v)) : mix(0.036, 0.13, Math.pow((v - 0.38) / 0.62, 0.8));
				const rag = 1 + 0.2 * (noise2(ca * 2.5 + k, sa * 2.5 + v * 4) - 0.5) * Math.min(1, Math.abs(v - 0.38) * 5);
				const end = v > 0.99 || v < 0.01 ? 0.09 * (noise2(ca * 4 + k, sa * 4) - 0.5) : 0;
				return [ca * waist * rag * 0.8, y + end, sa * waist * rag];
			}, MAT.STRAW, { closeU: true, flip: true, uv: (u, v) => [v * len + k, u * 0.5] });
			turned(b, [0, -0.09, 0], [[0.04, 0], [0.047, 0.012], [0.04, 0.024]], 10, MAT.BARK);
		});
	}
	b.transform = placement(0, 0, 0);
	HAMLET_SOLIDS.push(box(x, z, half + 0.3, 0.45, yaw, y0 + 1.6));
}

// -- the orchard ---------------------------------------------------------------------------------------------------------

function addOrchard(b: MeshBuilder) {
	const rand = rng(909), { x: ox, z: oz } = HAMLET.orchard;
	const spots: [number, number][] = [[-3.6, -2.2], [0.2, -3.0], [3.8, -1.8], [-2.2, 1.2], [1.8, 1.0], [-4.4, 4.0], [0, 4.4], [4.2, 3.4]];
	spots.forEach(([sx, sz], k) => {
		const x = ox + sx + (rand() - 0.5) * 0.8, z = oz + sz + (rand() - 0.5) * 0.8, y = ground(x, z);
		// 0 persimmon (fruit), 1 pear in blossom, 2 yuzu (fruit), 3 green.
		const kind = [0, 1, 3, 2, 0, 3, 1, 2][k], S = mix(0.85, 1.15, rand());
		const trunkTop: Vec3 = [x + (rand() - 0.5) * 0.3, y + 1.15 * S, z + (rand() - 0.5) * 0.3];
		const trunk: Vec3[] = [];
		for (let i = 0; i <= 6; i++) trunk.push(v3.add(v3.lerp([x, y - 0.15, z], trunkTop, i / 6), [0.04 * Math.sin(i * 1.3 + k), 0, 0.04 * Math.cos(i * 1.7 + k)]));
		b.tube(trunk, trunk.map((_, i) => (0.105 - 0.045 * (i / 6)) * S * (i === 0 ? 1.18 : 1)), 14, MAT.BARK, { ao: (i) => (i === 0 ? 0.5 : 1) });
		const crown: Vec3 = [trunkTop[0], trunkTop[1] + 0.95 * S, trunkTop[2]];
		const tips: Vec3[] = [];
		const limbs = 4 + (k % 2);
		for (let l = 0; l < limbs; l++) {
			const a = (l / limbs) * TAU + rand() * 0.8, reach = mix(0.9, 1.35, rand()) * S, rise = mix(0.7, 1.4, rand()) * S;
			const limb: Vec3[] = [];
			for (let i = 0; i <= 6; i++) {
				const t = i / 6;
				limb.push([trunkTop[0] + Math.cos(a) * reach * t, trunkTop[1] - 0.08 + rise * Math.pow(t, 0.8), trunkTop[2] + Math.sin(a) * reach * t]);
			}
			b.tube(limb, limb.map((_, i) => 0.05 * S * (1 - 0.75 * (i / 6))), 9, MAT.BARK, { capEnd: true });
			tips.push(limb[6], limb[4]);
		}
		// The crown: leaf cards on the outer branches (blossom on the pears), fruit hanging among them.
		for (let i = 0; i < 46; i++) {
			const tip = tips[i % tips.length], a = rand() * TAU, e = Math.acos(mix(-0.3, 1, rand())), r = mix(0.15, 0.6, rand()) * S;
			const p: Vec3 = [tip[0] + Math.sin(e) * Math.cos(a) * r, tip[1] + Math.cos(e) * r * 0.8 + 0.1, tip[2] + Math.sin(e) * Math.sin(a) * r];
			const out = v3.norm(v3.sub(p, crown)), g = mix(0.6, 1.05, rand()) * (0.6 + 0.4 * clamp(out[1] + 0.6));
			const blossom = kind === 1 && rand() < 0.62;
			const c = {
				p, size: mix(0.75, 1.15, rand()) * S * (blossom ? 0.75 : 1), n: v3.norm([out[0], out[1] + 0.4, out[2]]),
				sprite: blossom ? SPRITE.BLOSSOM + Math.floor(rand() * 4) : SPRITE.LEAVES,
				tint: (blossom ? [0.8 * g, 0.78 * g, 0.72 * g] : kind === 0 ? [0.11 * g, 0.2 * g, 0.045 * g] : [0.06 * g, 0.17 * g, 0.045 * g]) as Vec3, mode: 0
			};
			HAMLET_CARDS.push(c);
			ORCHARD_CARDS.push(...c.p, c.size, ...c.n, c.sprite, ...c.tint, c.mode);
		}
		if (kind === 0 || kind === 2)
			for (let i = 0; i < 16; i++) {
				const tip = tips[i % tips.length], a = rand() * TAU, r = mix(0.25, 0.62, rand()) * S;
				const first = b.vertexCount, fr = kind === 0 ? 0.048 : 0.04;
				const p: Vec3 = [tip[0] + Math.cos(a) * r, tip[1] - mix(0.05, 0.4, rand()), tip[2] + Math.sin(a) * r];
				addSphere(b, p, fr, fr * (kind === 0 ? 0.85 : 0.95), fr, MAT.FRUIT, 1);
				tag(b, first, kind === 0 ? 0 : 3);
			}
		HAMLET_SOLIDS.push(circle(x, z, 0.28));
	});
	// A ladder against one tree and a basket of fruit under it.
	const [sx, sz] = spots[4], x = ox + sx, z = oz + sz, y = ground(x + 0.9, z + 0.5);
	for (const s of [-1, 1]) pole(b, [x + 1.15, y - 0.05, z + 0.5 + s * 0.2], [x + 0.35, y + 2.0, z + 0.3 + s * 0.16], 0.022, 0.02, 8, MAT.BAMBOO);
	for (let i = 1; i <= 6; i++) pole(b, [x + 1.15 - 0.8 * (i / 7), y + 2.05 * (i / 7), z + 0.5 - 0.2 * (i / 7) - 0.2], [x + 1.15 - 0.8 * (i / 7), y + 2.05 * (i / 7), z + 0.5 - 0.2 * (i / 7) + 0.2], 0.014, 0.014, 7, MAT.BAMBOO);
	turned(b, [x + 1.5, y, z - 0.3], [[0.17, 0], [0.24, 0.2], [0.25, 0.26], [0.23, 0.26], [0.16, 0.03], [0, 0.03]], 20, MAT.STRAW, { crease: 0.9 });
	for (let i = 0; i < 7; i++) {
		const first = b.vertexCount;
		addSphere(b, [x + 1.5 + 0.1 * Math.cos(i * 2.4), y + 0.2 + 0.03 * (i % 2), z - 0.3 + 0.1 * Math.sin(i * 2.4)], 0.048, 0.042, 0.048, MAT.FRUIT, 1);
		tag(b, first, 0);
	}
}

// -- paths ---------------------------------------------------------------------------------------------------------------

/** Evenly spaced points along a path with the direction there. */
function along(path: [number, number][], step: number, start = 0): { x: number; z: number; dx: number; dz: number }[] {
	const out: { x: number; z: number; dx: number; dz: number }[] = [];
	let carry = start;
	for (let i = 0; i < path.length - 1; i++) {
		const [ax, az] = path[i], [bx, bz] = path[i + 1], len = Math.hypot(bx - ax, bz - az);
		let s = carry;
		for (; s < len; s += step) out.push({ x: mix(ax, bx, s / len), z: mix(az, bz, s / len), dx: (bx - ax) / len, dz: (bz - az) / len });
		carry = s - len;
	}
	return out;
}

const BRIDGE_AT = STREAM[9];

function addFlagstones(b: MeshBuilder) {
	const rand = rng(6060);
	const placed: [number, number, number][] = [];
	let id = 0;
	for (const path of [PATH, ...HAMLET_PATHS])
		for (const q of along(path, 0.5, path === PATH ? 2.1 : 0.2)) {
			for (const lane of [-1, 1]) {
				const off = lane * mix(0.24, 0.4, rand()), fwd = (rand() - 0.5) * 0.22 + (lane > 0 ? 0.25 : 0);
				const x = q.x + q.dx * fwd - q.dz * off, z = q.z + q.dz * fwd + q.dx * off;
				const r = mix(0.23, 0.36, rand());
				if (Math.hypot(x - BRIDGE_AT[0], z - BRIDGE_AT[1]) < 4.1 || ground(x, z) < 0.25) continue;
				if (placed.some(([px, pz, pr]) => Math.hypot(px - x, pz - z) < (pr + r) * 0.86 + 0.02)) continue;
				placed.push([x, z, r]);
				// An irregular polygon, worn round at the edge, lying on the ground as the ground lies.
				const n = 7 + Math.floor(rand() * 3), turn = rand() * TAU, squash = mix(0.72, 1, rand());
				const rim: [number, number][] = [];
				for (let i = 0; i < n; i++) {
					const a = turn + ((i + (rand() - 0.5) * 0.7) / n) * TAU, rr = r * mix(0.72, 1.1, rand());
					rim.push([Math.cos(a) * rr * (Math.abs(Math.cos(a - turn)) * (1 - squash) + squash), Math.sin(a) * rr]);
				}
				// (Its corners worn round: every corner of the outline cut twice.)
				for (let pass = 0; pass < 2; pass++) {
					const cut: [number, number][] = [];
					for (let i = 0; i < rim.length; i++) {
						const p = rim[i], q2 = rim[(i + 1) % rim.length];
						cut.push([p[0] * 0.75 + q2[0] * 0.25, p[1] * 0.75 + q2[1] * 0.25], [p[0] * 0.25 + q2[0] * 0.75, p[1] * 0.25 + q2[1] * 0.75]);
					}
					rim.length = 0;
					rim.push(...cut);
				}
				const m = rim.length;
				const lift = 0.022 + 0.015 * rand(), base = b.vertexCount, tone = id++ + 0.5;
				const y = (px: number, pz: number) => ground(px, pz);
				b.vertex([x, y(x, z) + lift + 0.004, z], [0, 1, 0], tone, 0, MAT.FLAG, 1);
				for (const [k, h, ny, ao] of [[0.8, lift, 1, 1], [0.93, lift - 0.004, 0.9, 0.9], [1, lift - 0.018, 0.55, 0.75], [1.04, -0.05, 0.1, 0.45]] as [number, number, number, number][])
					for (let i = 0; i < m; i++) {
						const px = x + rim[i][0] * k, pz = z + rim[i][1] * k, l = Math.hypot(rim[i][0], rim[i][1]) || 1;
						const h1 = Math.sqrt(1 - ny * ny);
						b.vertex([px, y(px, pz) + h, pz], [(rim[i][0] / l) * h1, ny, (rim[i][1] / l) * h1], tone, 0, MAT.FLAG, ao);
					}
				for (let i = 0; i < m; i++) {
					const j = (i + 1) % m;
					b.index.push(base, base + 1 + j, base + 1 + i);
					for (let ring = 0; ring < 3; ring++) {
						const a = base + 1 + ring * m + i, c = base + 1 + ring * m + j;
						b.index.push(a, c, a + m, c, c + m, a + m);
					}
				}
			}
		}
}

/** A post lantern: a wooden box of paper on a post, under a little shingled cap. Lit at night (MAT.GLOW). */
function addPostLantern(b: MeshBuilder, x: number, z: number, yaw: number) {
	b.transform = placement(x, ground(x, z), z, yaw);
	addLight({ pos: [x, ground(x, z) + 1.15, z], color: [2.5, 1.4, 0.55], range: 6.5, flicker: 0.2 });
	rbox(b, [0, 0.42, 0], 0.045, 0.52, 0.045, MAT.WOOD, 0.01, 0.5);
	rbox(b, [0, 0.95, 0], 0.13, 0.014, 0.13, MAT.WOOD, 0.006);
	for (const sx of [-1, 1]) for (const sz of [-1, 1]) rbox(b, [sx * 0.1, 1.11, sz * 0.1], 0.013, 0.15, 0.013, MAT.WOOD, 0.004);
	for (const s of [-1, 1]) {
		b.box([s * 0.1, 1.11, 0], 0.006, 0.006, 0.1, MAT.WOOD);
		b.box([0, 1.11, s * 0.1], 0.1, 0.006, 0.006, MAT.WOOD);
	}
	b.box([0, 1.11, 0], 0.092, 0.145, 0.092, MAT.GLOW, 1, 'y-y+');
	// The cap: four slopes, each a little hollow, with a knob.
	turnedPoly(b, [0, 0, 0], Array.from({ length: 8 }, (_, i) => { const v = i / 7; return [mix(0.38, 0.03, v), 1.265 + 0.14 * Math.pow(v, 0.8) + 0.02 * (1 - v) * (1 - v)] as [number, number]; }), 4, MAT.WOOD, { ease: 0.3, per: 14, turn: Math.PI / 4 });
	b.box([0, 1.262, 0], 0.19, 0.006, 0.19, MAT.WOOD);
	addSphere(b, [0, 1.42, 0], 0.025, 0.03, 0.025, MAT.WOOD, 1);
	b.transform = placement(0, 0, 0);
	HAMLET_SOLIDS.push(circle(x, z, 0.2));
}

function addPathLanterns(b: MeshBuilder) {
	const placed: [number, number][] = LANTERNS.map(([x, z]) => [x, z]);
	let k = 0;
	for (const path of [PATH, ...HAMLET_PATHS])
		for (const q of along(path, 9, path === PATH ? 6.5 : 4.5)) {
			const side = k++ % 2 ? 1 : -1, x = q.x - q.dz * side * 1.25, z = q.z + q.dx * side * 1.25;
			if (Math.hypot(x - BRIDGE_AT[0], z - BRIDGE_AT[1]) < 4.5 || ground(x, z) < 0.5 || farmed(x, z, 0.5)) continue;
			if (placed.some(([px, pz]) => Math.hypot(px - x, pz - z) < 5)) continue;
			placed.push([x, z]);
			addPostLantern(b, x, z, Math.atan2(-q.dz, q.dx) + 0.2 * side);
		}
}

// -- the mill ------------------------------------------------------------------------------------------------------------

/** The mill hut and the wheel's bearings (the wheel itself turns: buildWheel, hamlet-extra.ts). */
function addMill(b: MeshBuilder) {
	b.transform = millFrame();
	const FLOORY = HUT.floor, HX = HUT.hx, Z0 = HUT.z0, Z1 = HUT.z1, zc = HUT.door, mid = (Z0 + Z1) / 2, hz = (Z1 - Z0) / 2, TOP = HUT.top;
	// A platform of dry stone raised from the stream's bank; the hut on it: posts, boarded walls, a thatched roof.
	millPlatform(b);
	for (const x of [-HX, 0, HX]) for (const z of [Z0, Z1]) rbox(b, [x, (FLOORY + TOP) / 2, z], 0.07, (TOP - FLOORY) / 2, 0.07, MAT.WOOD, 0.012, 0.7);
	for (const x of [-HX, HX]) for (const z of [mid - 0.65, mid + 0.65]) rbox(b, [x, (FLOORY + TOP) / 2, z], 0.07, (TOP - FLOORY) / 2, 0.07, MAT.WOOD, 0.012, 0.7);
	for (const x of [-HX, HX]) rbox(b, [x, TOP + 0.08, mid], 0.085, 0.09, hz + 0.2, MAT.WOOD, 0.012);
	for (const z of [Z0, Z1]) rbox(b, [0, TOP + 0.08, z], HX + 0.2, 0.09, 0.085, MAT.WOOD, 0.012);
	// Boards, upright, with battens over the joints.
	const boards = (across: 'x' | 'z', at: number, a0: number, a1: number, y0: number, y1: number) => {
		const n = Math.max(1, Math.round((a1 - a0) / 0.24));
		for (let i = 0; i < n; i++) {
			const m = mix(a0, a1, (i + 0.5) / n), w = (a1 - a0) / n / 2 - 0.004;
			within(b, [translation(across === 'z' ? at : m, (y0 + y1) / 2, across === 'z' ? m : at), rotation(across === 'z' ? 'x' : 'z', Math.PI / 2)], () => {
				// (turned on its side so that the grain runs up the board)
				if (across === 'z') rbox(b, [0, 0, 0], 0.022, w, (y1 - y0) / 2, MAT.WOOD, 0.004);
				else rbox(b, [0, 0, 0], (y1 - y0) / 2, w, 0.022, MAT.WOOD, 0.004);
			});
		}
	};
	boards('x', Z0, -HX + 0.07, HX - 0.07, FLOORY, TOP);
	boards('x', Z1, -HX + 0.07, HX - 0.07, FLOORY, TOP);
	// The downstream side has a window, unglazed, behind wooden bars: the day falls through it on the sacks.
	const W0 = 3.95, W1 = 4.6, WY0 = FLOORY + 1.15, WY1 = FLOORY + 1.75;
	boards('z', HX, Z0 + 0.07, W0, FLOORY, TOP);
	boards('z', HX, W1, Z1 - 0.07, FLOORY, TOP);
	boards('z', HX, W0, W1, FLOORY, WY0);
	boards('z', HX, W0, W1, WY1, TOP);
	for (const y of [WY0, WY1]) rbox(b, [HX, y, (W0 + W1) / 2], 0.04, 0.03, (W1 - W0) / 2 + 0.05, MAT.WOOD, 0.008);
	for (const z of [W0, W1]) rbox(b, [HX, (WY0 + WY1) / 2, z], 0.04, (WY1 - WY0) / 2, 0.03, MAT.WOOD, 0.008);
	for (let k = 1; k <= 4; k++) rbox(b, [HX, (WY0 + WY1) / 2, mix(W0, W1, k / 5)], 0.014, (WY1 - WY0) / 2, 0.014, MAT.WOOD, 0.004);
	// The door is in the upstream end, open on the inside; a stone before it.
	boards('z', -HX, Z0 + 0.07, zc - 0.45, FLOORY, TOP);
	boards('z', -HX, zc + 0.45, Z1 - 0.07, FLOORY, TOP);
	boards('z', -HX, zc - 0.45, zc + 0.45, FLOORY + 1.9, TOP);
	for (const s of [-1, 1]) rbox(b, [-HX, FLOORY + 0.95, zc + s * 0.49], 0.05, 0.95, 0.04, MAT.WOOD, 0.01);
	rbox(b, [-HX, FLOORY + 1.93, zc], 0.05, 0.035, 0.53, MAT.WOOD, 0.01);
	rbox(b, [-HX, FLOORY + 0.045, zc], 0.06, 0.02, 0.45, MAT.WOOD, 0.008);
	// (what stops the walker inside: in the mill's frame, like everything here)
	millInterior(b, (x0, x1, z0, z1, top) => {
		const [x, z] = millPoint((x0 + x1) / 2, (z0 + z1) / 2);
		HAMLET_SOLIDS.push(box(x, z, Math.abs(x1 - x0) / 2, Math.abs(z1 - z0) / 2, MILL.yaw, top));
	});
	within(b, [translation(-HX, FLOORY + 0.97, zc + 0.45), rotation('y', 1.75)], () => {
		for (let i = 0; i < 4; i++) rbox(b, [-0.02, 0, -0.11 - i * 0.215], 0.016, 0.9, 0.105, MAT.FLOOR, 0.004);
		for (const yb of [-0.6, 0, 0.6]) rbox(b, [-0.045, yb, -0.43], 0.012, 0.04, 0.4, MAT.WOOD, 0.004);
		// (a wooden latch bar and its keeper)
		rbox(b, [-0.062, 0.1, -0.74], 0.008, 0.02, 0.12, MAT.WOOD, 0.004);
	});
	rbox(b, [-HX - 0.56, FLOORY - 0.14, zc], 0.3, 0.12, 0.5, MAT.STONE, 0.05, 0.6);
	rbox(b, [-HX - 1.1, FLOORY - 0.3, zc], 0.3, 0.1, 0.45, MAT.STONE, 0.05, 0.6);
	within(b, translation(0, TOP, mid), () => thatchRoof(b, HX + 0.65, hz + 0.65, hz - 1.15, 0, 1.75));
	// The axle's bearings: a block on the hut's side, and across the wheel a stone pier in the stream with its own.
	rbox(b, [0, MILL.y - 0.16, Z0 - 0.32], 0.2, 0.09, 0.14, MAT.WOOD, 0.012);
	rbox(b, [0, 0.5, Z0 - 0.3], 0.34, MILL.y - 0.25 - 0.5 + 0.02, 0.2, MAT.DRYSTONE, 0.03, 0.6);
	rbox(b, [0, 0.2, -0.95], 0.42, MILL.y - 0.25 - 0.2 + 0.02, 0.26, MAT.DRYSTONE, 0.04, 0.6);
	rbox(b, [0, MILL.y - 0.16, -0.95], 0.2, 0.09, 0.16, MAT.WOOD, 0.012);
	// A sack of grain and a worn-out millstone leaning by the door.
	within(b, [translation(-HX - 0.3, FLOORY - 0.02, zc - 1.25), rotation('z', 1.25)], () =>
		turned(b, [0.42, 0, 0], [[0, -0.07], [0.36, -0.07], [0.4, -0.045], [0.4, 0.045], [0.36, 0.07], [0.07, 0.07], [0.07, -0.02]], 28, MAT.STONE, { crease: 0.8 }));
	turned(b, [-HX - 0.35, FLOORY - 0.05, zc + 0.95], [[0, 0], [0.2, 0.01], [0.25, 0.12], [0.23, 0.38], [0.12, 0.47], [0.06, 0.5], [0.09, 0.58], [0, 0.56]], 16, MAT.STRAW, { sx: 1.1, sz: 0.85 });
	b.transform = placement(0, 0, 0);
	// (the open door's leaf, the wheel in its race)
	const [dx, dz] = millPoint(-HX - 0.45, zc + 0.55);
	HAMLET_SOLIDS.push(box(dx, dz, 0.45, 0.1, MILL.yaw + 0.18));
	const [wx, wz] = millPoint(0, 0);
	HAMLET_SOLIDS.push(box(wx, wz, MILL.radius, 1.25, MILL.yaw));
}

/**
 * The water wheel, in its own frame: the hub at the origin, the axle along z, turning around it. An undershot wheel:
 * two rims on eight spokes each, sixteen float boards between them that the stream pushes along.
 */
export function buildWheel(b: MeshBuilder) {
	const R = MILL.radius, W = MILL.width / 2;
	pole(b, [0, 0, -1.2], [0, 0, 1.75], 0.1, 0.1, 20, MAT.WOOD, { capMat: MAT.FLOOR });
	millPitWheel(b);   // (the axle's inner end, in the pit under the stones: mill.ts)
	pole(b, [0, 0, -W - 0.06], [0, 0, W + 0.06], 0.2, 0.2, 20, MAT.WOOD, { capMat: MAT.FLOOR });
	for (const s of [-1, 1]) {
		const z = s * W;
		for (const [r, half] of [[R - 0.09, 0.075], [R * 0.56, 0.04]]) {
			const ring: Vec3[] = [];
			for (let i = 0; i <= 64; i++) ring.push([Math.cos((i / 64) * TAU) * r, Math.sin((i / 64) * TAU) * r, z]);
			sweep(b, ring, roundRect(0.035, half, 0.008, 2), MAT.WOOD, { side: [0, 0, 1], caps: false });
		}
		for (let k = 0; k < 8; k++)
			within(b, rotation('z', (k / 8) * TAU), () => {
				rbox(b, [(R - 0.02) / 2 + 0.08, 0, z], (R - 0.02) / 2 - 0.08, 0.04, 0.03, MAT.WOOD, 0.008);
				// (a peg through the rim at the spoke's end)
				pole(b, [R - 0.09, 0, z - s * 0.05], [R - 0.09, 0, z + s * 0.06], 0.014, 0.014, 6, MAT.FLOOR);
			});
	}
	for (let k = 0; k < 16; k++)
		within(b, rotation('z', ((k + 0.5) / 16) * TAU), () => {
			rbox(b, [R - 0.2, 0, 0], 0.2, 0.014, W + 0.05, MAT.WOOD, 0.005);
			rbox(b, [R - 0.38, -0.06, 0], 0.012, 0.07, W - 0.02, MAT.WOOD, 0.004);
		});
}

// -- everything ----------------------------------------------------------------------------------------------------------

// The hamlet is built once, when this module loads, into a builder of its own: its solids, its cards and its work
// spots are then there for whoever asks (the walker's collisions, the animals), before any mesh is drawn.
/** Everything of the hamlet that stands still, as one mesh (made once, when the module loads; the geometry audit makes it again). */
export function hamletMesh(): MeshBuilder {
	const b = new MeshBuilder();
	addPaddies(b);
	addPlots(b);
	addFarmhouse(b);
	addWell(b);
	b.transform = placement(0, 0, 0);
	addFences(b);
	addRack(b, -40, 28, 0.08, 4.4, 71);
	addRack(b, -33.2, 37, Math.PI / 2 - 0.1, 3.4, 72);
	addOrchard(b);
	addFlagstones(b);
	// The farmhouse's porch lamp and the light of its window on the yard; a lamp at the well and one at the mill.
	{
		const wx = HAMLET.well.x - FARM.x, wz = HAMLET.well.z - FARM.z, wl = Math.hypot(wx, wz);
		const px = FARM.x + (wx / wl) * 3.4, pz = FARM.z + (wz / wl) * 3.4;
		addLight({ pos: [px, ground(px, pz) + 2.1, pz], color: [3.0, 1.75, 0.75], range: 8, flicker: 0.1 });
		addLight({ pos: [FARM.x + (wx / wl) * 2.2, ground(FARM.x, FARM.z) + 1.3, FARM.z + (wz / wl) * 2.2], color: [1.8, 1.0, 0.4], range: 5 });
		addLight({ pos: [HAMLET.well.x + 0.9, ground(HAMLET.well.x, HAMLET.well.z) + 1.9, HAMLET.well.z + 0.4], color: [2.0, 1.2, 0.5], range: 5.5 });
		addLight({ pos: [HAMLET.wheel.x - 1.6, 2.4, HAMLET.wheel.z - 2.2], color: [2.4, 1.4, 0.6], range: 7 });
	}
	addPathLanterns(b);
	addMill(b);
	return b;
}
const HAMLET_MESH = hamletMesh();

/** Adds the hamlet to the architecture's mesh (whose transform must be the identity: the hamlet is in world coordinates). */
export function buildHamlet(b: MeshBuilder) {
	const base = b.vertexCount, { data, index } = HAMLET_MESH;
	for (let i = 0; i < data.length; i++) b.data.push(data[i]);
	for (let i = 0; i < index.length; i++) b.index.push(base + index[i]);
}
