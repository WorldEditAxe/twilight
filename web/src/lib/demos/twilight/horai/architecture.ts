// What people built on Hōrai, as code. Everything goes into one MeshBuilder (see mesh.ts for the vertex layout and
// shapes.ts for the carpenter's shapes); the materials are numbers the fragment shader turns into wood grain, paper,
// fired clay and lacquer.
//
//   the house     a timber frame on foundation stones, a raised floor with an engawa (veranda) and its railing, steps,
//                 shoji with real kumiko lattice (the middle pair slid open: one can walk in), earthen walls with
//                 thickness, and a hipped roof whose tiles are geometry: every roll and every stepped course
//   the room      tatami in the old layout around an irori (sunken hearth) with a kettle on its hook, a tokonoma with
//                 a scroll and flowers, a low table and cushions, paper floor lanterns, a boarded ceiling on beams
//   the torii     standing in the lake: pillars with entasis, curved lintels with eased edges
//   lanterns      stone, turned and hexagonal, the light behind real window openings
//   the bridge    an arched deck, round rails, posts with giboshi caps
//   hamlet.ts     the farm on the south-west meadow (called from here)
//
// It also says where one can walk: SOLIDS (what blocks the way) and floorAt (floors above the ground).

import { MAT, MeshBuilder, addSphere, placement, v3 } from './mesh.ts';
import { compose, curve, gutter, pole, polygonRadius, rbox, rope, rotation, roundRect, roundSection, surface, sweep, tag, translation, turned, turnedPoly, within } from './shapes.ts';
import { HAMLET_SOLIDS, buildHamlet } from './hamlet.ts';
import { addLight } from './lights.ts';
import { buildDecor, decorFloor } from './decor.ts';
import { farmFloor } from './hamlet-interior.ts';
import { millFloor } from './mill.ts';
import { buildIsland2, island2Floor } from './island2.ts';
import { BRIDGE_SITE, HOUSE, LANTERNS, STREAM, TAU, TORII, clamp, groundHeight, mix, type Vec3 } from './world.ts';

const FLOOR = HOUSE.floor - HOUSE.pad; // the floor above the terrace
const WALL = { x: 3.2, z: 4.8 }; // half sizes of the walled room (to the middle of its walls)
const DECK = { x0: -3.6, x1: 4.75, z: 6.0 }; // the floor with its veranda (engawa)
const ROOF = { cx: 0.55, ex: 5.7, ez: 7.5, ridge: 3.5, eave: FLOOR + 2.8, top: FLOOR + 5.9, lift: 0.6 };
const H = 2.75; // floor to the beams
const TATAMI = 0.055; // the mats' thickness: the room's floor stands this much above the veranda's boards
/** The entrance: the two middle shoji of the veranda side are slid open. Half its clear width, along the house's z. */
const DOOR = 1.15;
// The mats: a grid of half-mat squares, six across the room (x) and eight along it (z), from the tokonoma's step.
const MAT_SIZE = 6.2 / 6, ROOM_X0 = -3.1, ROOM_Z0 = 4.7 - 8 * MAT_SIZE;
/** The hearth's middle, in the house's frame. */
const HEARTH: Vec3 = [ROOM_X0 + 2.5 * MAT_SIZE, FLOOR, ROOM_Z0 + 5.5 * MAT_SIZE];

/** A point of the house in the world. */
export function houseToWorld(p: Vec3): Vec3 {
	const m = placement(HOUSE.x, HOUSE.pad, HOUSE.z, HOUSE.yaw);
	return [m[0] * p[0] + m[8] * p[2] + m[12], p[1] + m[13], m[2] * p[0] + m[10] * p[2] + m[14]];
}
/** A point of the world in the house's frame (for the walker's collisions). */
export function worldToHouse(x: number, z: number): [number, number] {
	const c = Math.cos(HOUSE.yaw), s = Math.sin(HOUSE.yaw);
	const dx = x - HOUSE.x, dz = z - HOUSE.z;
	return [c * dx - s * dz, s * dx + c * dz];
}
export const HOUSE_WALLS = WALL;
export const HOUSE_DECK = DECK;

/** The glass wind chime under the front eave, and the paper lantern by the door (world positions). */
export const FURIN: Vec3 = houseToWorld([5.35, FLOOR + 2.05, 3.6]);
export const CHOCHIN: Vec3 = houseToWorld([4.42, FLOOR + 2.3, -1.8]);
/** The room's light: the hearth's glow, a little above the embers (world position). */
export const ROOM_LIGHT: Vec3 = houseToWorld([HEARTH[0], FLOOR + 0.8, HEARTH[2]]);
/** How far inside the room a point of the world is, 0 (outdoors) .. 1: the eye adapts to the dimmer light indoors. */
export function indoors(p: Vec3): number {
	const [x, z] = worldToHouse(p[0], p[2]);
	if (p[1] < HOUSE.floor || p[1] > HOUSE.floor + 3.1) return 0;
	return clamp((WALL.x + 0.3 - Math.abs(x)) / 1.2) * clamp((WALL.z + 0.3 - Math.abs(z)) / 1.2);
}
/** Where the hearth's smoke leaves the roof: a little vent astride the ridge, over the hearth (world position). */
export const SMOKE_VENT: Vec3 = houseToWorld([ROOF.cx, ROOF.top + 1.3, HEARTH[2]]);
/** The entrance, for those who walk in: the middle of the opening on the veranda side, how wide it is, the floors. */
export const HOUSE_DOOR = {
	/** World position of the threshold's middle. */
	at: houseToWorld([WALL.x, FLOOR + TATAMI, 0]),
	/** Clear width (m), along the world's z. */
	width: 2 * DOOR,
	veranda: HOUSE.floor,
	room: HOUSE.floor + TATAMI
};

// -- the roof ------------------------------------------------------------------------------------------------------------

// Four curved faces. s runs along the eave (-1..1), v from the eave (0) up to the ridge (1).
function roofPoint(face: number, s: number, v: number): Vec3 {
	const { cx, ex, ez, ridge, eave, top, lift } = ROOF;
	let e: Vec3, r: Vec3;
	if (face < 2) {
		const sign = face === 0 ? 1 : -1;
		e = [cx + sign * ex, eave, s * ez];
		r = [cx, top, s * ridge];
	} else {
		const sign = face === 2 ? 1 : -1;
		e = [cx + s * ex, eave, sign * ez];
		r = [cx, top, sign * ridge];
	}
	const p = v3.lerp(e, r, v);
	p[1] = eave + (top - eave) * Math.pow(v, 1.38) + lift * Math.pow(Math.abs(s), 3) * (1 - v) * (1 - v);
	return p;
}
/** Half the width of a face at height v, in metres along the eave: the long faces narrow to the ridge, the ends to a point. */
const roofHalf = (face: number, v: number) => (face < 2 ? mix(ROOF.ez, ROOF.ridge, v) : ROOF.ex * (1 - v));
/** The roof's smooth surface at `a` metres along the eave from the face's middle, and its normal (upwards). */
function roofAt(face: number, a: number, v: number): { p: Vec3; n: Vec3 } {
	v = clamp(v);
	const half = Math.max(roofHalf(face, v), 1e-3);
	const s = clamp(a / half, -1, 1), e = 0.01;
	const du = v3.sub(roofPoint(face, Math.min(1, s + e), v), roofPoint(face, Math.max(-1, s - e), v));
	const dv = v3.sub(roofPoint(face, s, Math.min(1, v + e)), roofPoint(face, s, Math.max(0, v - e)));
	let n = v3.norm(v3.cross(du, dv));
	if (n[1] < 0) n = v3.scale(n, -1);
	return { p: roofPoint(face, s, v), n };
}
/** The height of the roof's surface over a point of the house's plan. */
function roofHeight(x: number, z: number): number {
	const { cx, ex, ez, ridge, eave, top, lift } = ROOF;
	const vx = 1 - Math.abs(x - cx) / ex, vz = (ez - Math.abs(z)) / (ez - ridge);
	// On a long face if the point is inside its trapezium, else on an end face.
	let v: number, s: number;
	if (vx <= vz) {
		v = clamp(vx);
		s = z / mix(ez, ridge, v);
	} else {
		v = clamp(vz);
		s = (x - cx) / Math.max(ex * (1 - v), 1e-3);
	}
	return eave + (top - eave) * Math.pow(v, 1.38) + lift * Math.pow(Math.min(1, Math.abs(s)), 3) * (1 - v) * (1 - v);
}

// Tiles in the old style (hongawara): half-round cover tiles over the joints of flat pan tiles, in courses that overlap
// down the slope. Six columns of vertices to a tile, three rows to a course: the light finds every roll.
const TILE_PITCH = 0.3, COURSES = 19, ROLL = 0.052, LAP = 0.03;
function tileRelief(a: number, v: number): number {
	const x = a / TILE_PITCH - Math.floor(a / TILE_PITCH) - 0.5;
	const roll = Math.abs(x) < 0.25 ? ROLL * Math.pow(Math.cos(Math.PI * x * 2), 0.7) : 0;
	const t = v * COURSES - Math.floor(v * COURSES + 1e-6);
	return roll + LAP * (1 - t) * (v < 0.9995 ? 1 : 0);
}

function addRoof(b: MeshBuilder) {
	const { cx, ridge, top } = ROOF;
	for (let face = 0; face < 4; face++) {
		const half = roofHalf(face, 0), tiles = Math.round((2 * half) / TILE_PITCH);
		const cols: number[] = [];
		for (let k = 0; k < tiles; k++) for (const f of [0, 0.25, 0.28, 0.33, 0.4, 0.5, 0.6, 0.67, 0.72, 0.75]) cols.push(-half + (k + f) * TILE_PITCH);   // (eight faces round each cover tile's roll)
		cols.push(half);
		// Course by course, as the tiles are laid: every course is a sheet of its own, thick at its lower edge where it
		// laps over the course below and thinning to nothing at its top, where the next one covers it; and at the lap
		// the butt ends of the tiles show as a riser. (`lap`: how far a point stands off the roof's plane.)
		const tile = (a: number, v: number, lap: number): Vec3 => {
			// (The tiles are cut a finger short of the hip line: the hip's own run of tiles covers the gap.)
			const hw = Math.max(0, roofHalf(face, v) - 0.02), ac = clamp(a, -hw, hw);
			const { p, n } = roofAt(face, ac, v);
			return v3.add(p, v3.scale(n, tileRelief(ac, 0.9999) + lap));
		};
		// (∂a × ∂v looks down on two of the faces.)
		const flip = face === 0 || face === 3;
		for (let c = 0; c < COURSES; c++) {
			const v0 = c / COURSES, v1 = (c + 1) / COURSES;
			surface(b, cols.length - 1, 2, (a, w) => tile(a, mix(v0, v1, w), LAP * (1 - w)), MAT.TILE, { us: cols, vs: [0, 0.5, 1], flip, uv: (a, w) => [a, mix(v0, v1, w) * COURSES * 0.34] });
			if (c > 0) surface(b, cols.length - 1, 1, (a, w) => tile(a, v0, LAP * w), MAT.TILE, { us: cols, vs: [0, 1], flip, uv: (a, w) => [a, v0 * COURSES * 0.34 + 0.03 * w], ao: (_a, w) => 0.45 + 0.55 * w });
		}
		// The tiles' ends along the eave: the round faces of the cover tiles, the pans' lips between them.
		surface(b, cols.length - 1, 1, (a, w) => {
			const { p, n } = roofAt(face, a, 0);
			return v3.add(p, v3.scale(n, w > 0.5 ? tileRelief(a, 0) : -0.1));
		}, MAT.TILE, { us: cols, vs: [0, 1], flip: !flip, uv: (a, w) => [a, 0.02 + 0.05 * w] });
		// The boards under the tiles, the rafters under the boards, and the fascia that hides their ends.
		surface(b, 44, 10, (u, v) => {
			const { p, n } = roofAt(face, (u * 2 - 1) * roofHalf(face, v), v);
			return v3.sub(p, v3.scale(n, 0.1));
		}, MAT.WOOD, { flip: !flip, uv: (u, v) => [(u * 2 - 1) * half, v * 6.5], ao: (_u, v) => 0.3 + 0.35 * (1 - v) });
		const wallV = face === 0 ? (ROOF.ex - (WALL.x + 0.12 - cx)) / ROOF.ex : face === 1 ? (ROOF.ex - (WALL.x + 0.12 + cx)) / ROOF.ex : (ROOF.ez - WALL.z - 0.12) / (ROOF.ez - ridge);
		const side: Vec3 = face < 2 ? [0, 0, 1] : [1, 0, 0];
		for (let a = -half + 0.15; a < half; a += 0.3) {
			const hipV = face < 2 ? (ROOF.ez - Math.abs(a)) / (ROOF.ez - ridge) : 1 - Math.abs(a) / ROOF.ex;
			const v0 = Math.min(wallV, hipV - 0.02);
			if (v0 < 0.05) continue;
			const path: Vec3[] = [];
			for (let i = 0; i <= 5; i++) {
				const { p, n } = roofAt(face, a, v0 * (1 - i / 5));
				path.push(v3.sub(p, v3.scale(n, 0.15)));
			}
			b.beam(path, 0.028, 0.048, MAT.WOOD, side);
		}
		const eave: Vec3[] = [];
		for (let i = 0; i <= 48; i++) {
			const { p, n } = roofAt(face, ((i / 48) * 2 - 1) * half, 0);
			eave.push(v3.sub(p, v3.scale(n, 0.16)));
		}
		sweep(b, eave, roundRect(0.022, 0.085, 0.008, 2), MAT.WOOD, { side: face < 2 ? [1, 0, 0] : [0, 0, 1], caps: false });
		// A half-round gutter under the tiles' ends along the level middle of the eave (towards the corners the eave
		// sweeps up, and the water runs back from there). No pipes on such a house: at both ends of the gutter the rain
		// goes down a chain of little cups (kusari-doi) into a stone bowl.
		const mid = eave[24];
		const gout: Vec3 = face < 2 ? [Math.sign(mid[0] - cx), 0, 0] : [0, 0, Math.sign(mid[2])];
		const run = eave.slice(9, 40).map((p) => [p[0] + gout[0] * 0.1, p[1] - 0.06, p[2] + gout[2] * 0.1] as Vec3);
		gutter(b, run, gout, MAT.IRON, 0.065, 0.9);
		for (const end of [run[1], run[run.length - 2]]) {
			pole(b, [end[0], end[1] - 0.06, end[2]], [end[0], end[1] - 0.14, end[2]], 0.02, 0.02, 12, MAT.IRON);
			b.tube([[end[0], end[1] - 0.1, end[2]], [end[0], 0.16, end[2]]], [0.004, 0.004], 5, MAT.IRON);
			for (let y = end[1] - 0.2; y > 0.22; y -= 0.105) turned(b, [end[0], y, end[2]], [[0.012, -0.05], [0.02, -0.035], [0.034, 0], [0.037, 0.012], [0.03, 0.012], [0.012, -0.03]], 12, MAT.IRON);
			turned(b, [end[0], 0, end[2]], [[0.2, 0], [0.24, 0.02], [0.262, 0.055], [0.27, 0.1], [0.266, 0.135], [0.255, 0.155], [0.24, 0.16], [0.225, 0.152], [0.205, 0.125], [0.17, 0.095], [0.12, 0.072], [0.06, 0.062], [0, 0.06]], 32, MAT.STONE, { ao: (y) => 0.6 + 0.4 * Math.min(1, y / 0.1) });
		}
	}
	// The hips: a run of half-round tiles up each corner, a collar at every joint, a round end tile at the foot.
	const collar = (i: number): [number, number] => (i % 4 === 0 ? [1.16, 1.14] : [1, 1]);
	for (const sx of [-1, 1])
		for (const sz of [-1, 1]) {
			const hip: Vec3[] = [];
			const N = 88;
			for (let j = 0; j <= N; j++) {
				const { p, n } = roofAt(sx > 0 ? 0 : 1, sz * 99, (j / N) * 0.985);
				hip.push(v3.add(p, v3.scale(n, 0.06)));
			}
			const across = v3.norm([sx * ROOF.ex, 0, -sz * (ROOF.ez - ridge)]);
			sweep(b, hip, roundRect(0.17, 0.07, 0.03, 2), MAT.TILE, { side: across, around: true });
			sweep(b, hip.map((p) => [p[0], p[1] + 0.1, p[2]] as Vec3), roundSection(0.105, 12), MAT.TILE, { side: across, scale: collar, around: true });
			const foot = hip[0], out = v3.norm([sx * (ROOF.ez - ridge), 0, sz * ROOF.ex]);
			turned(b, [foot[0] + out[0] * 0.04, foot[1] + 0.1, foot[2] + out[2] * 0.04], [[0, -0.05], [0.13, -0.05], [0.15, -0.03], [0.15, 0.02], [0.11, 0.05], [0, 0.06]], 20, MAT.TILE);
			addSphere(b, [foot[0] + out[0] * 0.1, foot[1] + 0.26, foot[2] + out[2] * 0.1], 0.1, 0.13, 0.1, MAT.TILE, 2);
		}
	// The ridge: courses of flat tiles stacked, a half-round run on top, rising a little to both ends, where an
	// onigawara closes it: a plaque with a boss and two horns.
	const ridgeY = (z: number) => top + 0.22 * Math.pow(Math.abs(z) / (ridge + 0.5), 3);
	const ridgePath = (lift: number, n = 56): Vec3[] =>
		Array.from({ length: n + 1 }, (_, i) => {
			const z = ((i / n) * 2 - 1) * (ridge + 0.5);
			return [cx, ridgeY(z) + lift, z] as Vec3;
		});
	sweep(b, ridgePath(0.1), roundRect(0.24, 0.12, 0.025, 2), MAT.TILE, { side: [1, 0, 0], around: true });
	sweep(b, ridgePath(0.3), roundRect(0.19, 0.1, 0.025, 2), MAT.TILE, { side: [1, 0, 0], around: true });
	sweep(b, ridgePath(0.47), roundSection(0.125, 14), MAT.TILE, { side: [1, 0, 0], scale: (i) => (i % 2 === 0 ? [1.16, 1.14] : [1, 1]), around: true });
	// The smoke vent over the hearth: a slatted box astride the ridge under its own small tiled cap.
	{
		const z = HEARTH[2], y = top + 0.62;
		for (const s of [-1, 1]) {
			rbox(b, [cx + s * 0.2, y + 0.2, z], 0.02, 0.2, 0.36, MAT.WOOD, 0.006);
			for (let k = 0; k < 4; k++) rbox(b, [cx, y + 0.08 + k * 0.09, z + s * 0.34], 0.2, 0.03, 0.012, MAT.WOOD, 0.004);
		}
		b.box([cx, y + 0.2, z], 0.17, 0.18, 0.3, MAT.DARK);
		for (const s of [-1, 1])
			surface(b, 8, 1, (u, w) => [cx + s * (0.02 + 0.33 * w), y + 0.56 - 0.17 * w - 0.03 * Math.cos(u * 8 * TAU) * 0 + 0.02 * Math.abs(Math.sin(u * 4 * Math.PI)), z + (u - 0.5) * 0.98], MAT.TILE, { flip: s > 0, uv: (u) => [0.15 + u, 0.1] });
		pole(b, [cx, y + 0.57, z - 0.5], [cx, y + 0.57, z + 0.5], 0.05, 0.05, 12, MAT.TILE);
	}
	for (const s of [-1, 1]) {
		const z = s * (ridge + 0.56), y = ridgeY(ridge + 0.5);
		rbox(b, [cx, y + 0.33, z], 0.3, 0.36, 0.06, MAT.TILE, 0.05);
		rbox(b, [cx, y + 0.02, z], 0.38, 0.1, 0.07, MAT.TILE, 0.04);
		addSphere(b, [cx, y + 0.36, z + s * 0.07], 0.16, 0.17, 0.07, MAT.TILE, 2);
		for (const h of [-1, 1]) {
			const horn: Vec3[] = [];
			for (let i = 0; i <= 8; i++) horn.push([cx + h * (0.2 + 0.16 * Math.sin((i / 8) * 1.3)), y + 0.6 + 0.3 * (i / 8), z]);
			b.tube(horn, horn.map((_, i) => 0.06 * (1 - (i / 8) * 0.85)), 10, MAT.TILE, { capEnd: true });
		}
	}
}

// -- the house -----------------------------------------------------------------------------------------------------------

/**
 * A shoji: a frame of thin stiles and rails, a board at its foot, paper, and the kumiko lattice as real bars on both
 * faces. It stands in the plane x = `x` (across z) or z = `x` (across x) from `a0` to `a1`; `out` is the outdoor side.
 */
function addShoji(b: MeshBuilder, across: 'x' | 'z', x: number, a0: number, a1: number, out: number) {
	const y0 = FLOOR + TATAMI - 0.015, y1 = FLOOR + 1.955, mid = (a0 + a1) / 2, w = (a1 - a0) / 2;
	// (lx, lz): half sizes across the panel's thickness and along its width, whichever way it faces.
	const part = (along: number, y: number, hAlong: number, hy: number, thick: number, mat: number, depth = 0) => {
		const c: Vec3 = across === 'z' ? [x + depth, y, along] : [along, y, x + depth];
		if (across === 'z') b.box(c, thick, hy, hAlong, mat);
		else b.box(c, hAlong, hy, thick, mat);
	};
	const ym = (y0 + y1) / 2, hy = (y1 - y0) / 2, board = 0.3;
	part(a0 + 0.016, ym, 0.016, hy, 0.016, MAT.WOOD);
	part(a1 - 0.016, ym, 0.016, hy, 0.016, MAT.WOOD);
	part(mid, y1 - 0.02, w, 0.02, 0.016, MAT.WOOD);
	part(mid, y0 + 0.028, w, 0.028, 0.016, MAT.WOOD);
	part(mid, y0 + board + 0.056, w, 0.014, 0.016, MAT.WOOD);
	part(mid, y0 + 0.056 + board / 2, w - 0.03, board / 2, 0.005, MAT.WOOD); // koshi-ita, the board at the foot
	// The paper: one sheet seen from outside (it glows at night), one from the room (the day comes through).
	const p0 = y0 + board + 0.07, p1 = y1 - 0.04;
	for (const face of [1, -1]) {
		const d = out * face * 0.002, inside = face < 0 ? 100 : 0;
		const q = (along: number, y: number): Vec3 => (across === 'z' ? [x + d, y, along] : [along, y, x + d]);
		const pts = [q(a0 + 0.03, p0), q(a1 - 0.03, p0), q(a1 - 0.03, p1), q(a0 + 0.03, p1)];
		// (uv 0..1 over the sheet: props.frag draws the lattice too, for when the bars are thinner than a pixel.)
		const u0 = 0.03 / (2 * w), uv: [number, number][] = [[u0, inside], [1 - u0, inside], [1 - u0, 1 + inside], [u0, 1 + inside]];
		const n: Vec3 = across === 'z' ? [out * face, 0, 0] : [0, 0, out * face];
		const i = pts.map((p, k) => b.vertex(p, n, uv[k][0], uv[k][1], MAT.KAMI, face < 0 ? 0.8 : 1));
		b.index.push(i[0], i[1], i[2], i[0], i[2], i[3]);
	}
	// Kumiko: three uprights and seven rails, 7 mm wide, standing proud of the paper on both faces.
	for (const side of [1, -1]) {
		for (let i = 1; i <= 3; i++) part(a0 + ((a1 - a0) * i) / 4, (p0 + p1) / 2, 0.0035, (p1 - p0) / 2, 0.004, MAT.WOOD, side * 0.007);
		for (let j = 1; j <= 7; j++) part(mid, p0 + ((p1 - p0) * j) / 8, w - 0.03, 0.0035, 0.004, MAT.WOOD, side * 0.007);
	}
}

/** A wall panel with thickness: lime plaster (or boards) outside, earth inside. It stands on the room's outline. */
function addWall(b: MeshBuilder, across: 'x' | 'z', x: number, a0: number, a1: number, y0: number, y1: number, out: number, mat: number = MAT.PLASTER) {
	const mid = (a0 + a1) / 2, w = (a1 - a0) / 2, ym = FLOOR + (y0 + y1) / 2, hy = (y1 - y0) / 2;
	for (const [layer, m, ao] of [[out * 0.03, mat, 1], [-out * 0.03, MAT.EARTH, 0.62]] as [number, number, number][]) {
		const c: Vec3 = across === 'z' ? [x + layer, ym, mid] : [mid, ym, x + layer];
		if (across === 'z') rbox(b, c, 0.03, hy, w, m, 0.002, 1, '', ao);
		else rbox(b, c, w, hy, 0.03, m, 0.002, 1, '', ao);
	}
}

// The tatami: letters are mats, `h` the hearth, `x` the half mat beside it. No four corners meet (but at the hearth).
const TATAMI_PLAN = ['AABBCC', 'DEEFFG', 'DHHIIG', 'JJKKLL', 'MNNOOP', 'MQhxRP', 'SQTTRU', 'SVVWWU'];

function addRoom(b: MeshBuilder) {
	const top = FLOOR + TATAMI;
	// Tatami.
	const mats = new Map<string, [number, number, number, number]>();
	TATAMI_PLAN.forEach((row, r) =>
		[...row].forEach((ch, c) => {
			const m = mats.get(ch) ?? [c, r, c, r];
			mats.set(ch, [Math.min(m[0], c), Math.min(m[1], r), Math.max(m[2], c), Math.max(m[3], r)]);
		}));
	for (const [ch, [c0, r0, c1, r1]] of mats) {
		if (ch === 'h') continue;
		const x0 = ROOM_X0 + c0 * MAT_SIZE, x1 = ROOM_X0 + (c1 + 1) * MAT_SIZE, z0 = ROOM_Z0 + r0 * MAT_SIZE, z1 = ROOM_Z0 + (r1 + 1) * MAT_SIZE;
		const hx = (x1 - x0) / 2, hz = (z1 - z0) / 2, c: Vec3 = [(x0 + x1) / 2, FLOOR + TATAMI / 2, (z0 + z1) / 2];
		rbox(b, c, hx - 0.003, TATAMI / 2, hz - 0.003, MAT.TATAMI, 0.006, 1, 'y-', 0.8);
		// The cloth borders (heri) run along the long sides.
		const alongX = hx >= hz, heri = b.vertexCount;
		for (const s of [-1, 1]) {
			if (alongX) b.box([c[0], top + 0.002, c[2] + s * (hz - 0.022)], hx - 0.004, 0.002, 0.019, MAT.CLOTH, 1, 'y-');
			else b.box([c[0] + s * (hx - 0.022), top + 0.002, c[2]], 0.019, 0.002, hz - 0.004, MAT.CLOTH, 1, 'y-');
		}
		// (CLOTH's variant 2, the black-brown of a border, is carried by the hundreds of uv.y.)
		tag(b, heri, 2);
	}

	// The irori: a frame of dark timber let into the mats, a bed of ash, charcoal aglow, and the kettle on its hook.
	const [hx, , hz] = HEARTH, half = MAT_SIZE / 2;
	for (const s of [-1, 1]) {
		rbox(b, [hx + s * (half - 0.05), top - 0.03, hz], 0.05, 0.036, half, MAT.WOOD, 0.008, 1, '', 0.9);
		rbox(b, [hx, top - 0.03, hz + s * (half - 0.05)], half - 0.1, 0.036, 0.05, MAT.WOOD, 0.008, 1, '', 0.9);
	}
	surface(b, 14, 14, (u, v) => {
		const x = (u * 2 - 1) * (half - 0.1), z = (v * 2 - 1) * (half - 0.1), r = Math.hypot(x, z);
		return [hx + x, FLOOR + 0.012 + 0.03 * Math.exp(-r * r * 22) + 0.006 * Math.sin(x * 31) * Math.sin(z * 27), hz + z];
	}, MAT.ASH, { flip: true, uv: (u, v) => [u, v] });
	const coals: [number, number, number][] = [[0, 0, 0.05], [0.07, 0.03, 0.04], [-0.06, 0.05, 0.045], [0.02, -0.07, 0.04], [-0.05, -0.05, 0.035], [0.09, -0.04, 0.03], [-0.1, 0, 0.03], [0.03, 0.09, 0.035], [0, 0.02, 0.04]];
	coals.forEach(([x, z, r], i) => addSphere(b, [hx + x * 1.3, FLOOR + 0.03 + (i === 8 ? 0.05 : 0) + r * 0.4, hz + z * 1.3], r * 1.7, r * 1.0, r * 1.3, MAT.EMBER, 2));
	// Half-burnt sticks laid into the fire, and the iron chopsticks standing in the ash.
	for (const [ang, len] of [[0.5, 0.3], [2.4, 0.26], [4.1, 0.28]]) {
		const dx = Math.cos(ang), dz = Math.sin(ang);
		pole(b, [hx + dx * 0.05, FLOOR + 0.06, hz + dz * 0.05], [hx + dx * len, FLOOR + 0.03, hz + dz * len], 0.016, 0.022, 8, MAT.BLACK);
	}
	for (const s of [-1, 1]) pole(b, [hx + 0.27 + s * 0.012, FLOOR + 0.0, hz - 0.26], [hx + 0.29 + s * 0.02, FLOOR + 0.3, hz - 0.3], 0.004, 0.004, 6, MAT.IRON);
	// The jizaikagi: a bamboo tube hung from the beam, an iron rod sliding in it, held at any height by a wooden fish.
	const beamY = FLOOR + H + 0.01;
	rope(b, [[hx, beamY, hz], [hx, beamY - 0.25, hz]], 0.012, MAT.STRAW);
	pole(b, [hx, beamY - 0.22, hz], [hx, FLOOR + 1.25, hz], 0.03, 0.03, 16, MAT.BAMBOO);
	pole(b, [hx, FLOOR + 1.3, hz], [hx, FLOOR + 0.66, hz], 0.008, 0.008, 8, MAT.IRON);
	const hook: Vec3[] = [];
	for (let i = 0; i <= 10; i++) {
		const a = -Math.PI / 2 + (i / 10) * Math.PI * 1.25;
		hook.push([hx + 0.035 + 0.035 * Math.sin(a), FLOOR + 0.63 - 0.035 * Math.cos(a) - 0.0, hz]);
	}
	rope(b, [[hx, FLOOR + 0.67, hz], ...hook], 0.007, MAT.IRON);
	// The fish (carved wood): a body, a tail, turned a little; a cord from its nose up to the bamboo.
	surface(b, 16, 8, (u, v) => {
		const a = v * TAU, w = Math.sin(Math.PI * Math.pow(u, 0.7)) * (1 - 0.45 * u) + (u > 0.82 ? (u - 0.82) * 3.2 : 0);
		return [hx - 0.19 + u * 0.4, FLOOR + 0.98 + Math.sin(a) * 0.055 * w + 0.03 * (u - 0.5), hz + 0.012 + Math.cos(a) * 0.018 * Math.min(1, w * 1.6)];
	}, MAT.WOOD, { closeU: false });
	rope(b, [[hx - 0.17, FLOOR + 0.99, hz + 0.012], [hx - 0.08, FLOOR + 1.16, hz + 0.02], [hx, FLOOR + 1.27, hz + 0.03]], 0.004, MAT.STRAW);
	// The kettle (tetsubin): a squat iron body, a lid with its knob, a spout, a bail handle over the hook's reach.
	const ky = FLOOR + 0.3;
	turned(b, [hx, ky, hz], [[0, 0], [0.07, 0], [0.115, 0.02], [0.135, 0.06], [0.132, 0.1], [0.105, 0.14], [0.07, 0.155], [0.068, 0.162], [0.04, 0.172], [0.012, 0.176], [0.012, 0.19], [0.022, 0.2], [0.012, 0.212], [0, 0.214]], 28, MAT.IRON);
	pole(b, [hx + 0.11, ky + 0.085, hz], [hx + 0.2, ky + 0.15, hz], 0.022, 0.011, 10, MAT.IRON);
	const bail: Vec3[] = [];
	for (let i = 0; i <= 16; i++) {
		const a = (i / 16) * Math.PI;
		bail.push([hx, ky + 0.14 + 0.17 * Math.sin(a), hz + 0.105 * Math.cos(a)]);
	}
	rope(b, bail, 0.007, MAT.IRON);

	// The tokonoma and, beside it, a closet behind two fusuma. A post of polished natural wood stands between them.
	const tz = ROOM_Z0, back = -WALL.z + 0.06;
	const toko = { x0: ROOM_X0, x1: -0.06 };
	rbox(b, [(toko.x0 + toko.x1) / 2, FLOOR + 0.085, (tz + back) / 2 - 0.02], (toko.x1 - toko.x0) / 2, 0.085, (tz - back) / 2 - 0.02, MAT.FLOOR, 0.004, 1, '', 0.75);
	rbox(b, [(toko.x0 + toko.x1) / 2, FLOOR + 0.09, tz - 0.035], (toko.x1 - toko.x0) / 2, 0.09, 0.035, MAT.BLACK, 0.008, 1, '', 0.85); // tokogamachi
	rbox(b, [(toko.x0 + toko.x1) / 2, FLOOR + 2.02, tz - 0.04], (toko.x1 - toko.x0) / 2, 0.05, 0.035, MAT.WOOD, 0.006, 1, '', 0.7); // otoshigake
	addWall(b, 'x', tz - 0.04, toko.x0, toko.x1, 2.07, H, 1, MAT.EARTH);
	pole(b, [0, FLOOR, tz - 0.03], [0, FLOOR + H, tz - 0.03], 0.075, 0.07, 24, MAT.FLOOR, { ao0: 0.7 }); // tokobashira
	addWall(b, 'z', 0, back, tz - 0.08, 0, H, -1, MAT.EARTH); // between the alcove and the closet
	// The scroll: paper on silk between two rods, hung on a cord from a peg.
	const sx = (toko.x0 + toko.x1) / 2 + 0.25, sw = 0.27, s0 = FLOOR + 0.62, s1 = FLOOR + 1.88, sz = back + 0.012;
	{
		const pts: Vec3[] = [[sx - sw, s0, sz], [sx + sw, s0, sz], [sx + sw, s1, sz], [sx - sw, s1, sz]];
		b.quad(pts[0], pts[1], pts[2], pts[3], MAT.SCROLL, [[0, 0], [1, 0], [1, 1], [0, 1]], [0.8, 0.8, 0.8, 0.8]);
		pole(b, [sx - sw - 0.03, s0, sz + 0.012], [sx + sw + 0.03, s0, sz + 0.012], 0.014, 0.014, 12, MAT.BLACK);
		pole(b, [sx - sw, s1, sz + 0.006], [sx + sw, s1, sz + 0.006], 0.006, 0.006, 8, MAT.WOOD);
		rope(b, [[sx - sw * 0.8, s1, sz + 0.006], [sx, s1 + 0.12, sz + 0.004], [sx + sw * 0.8, s1, sz + 0.006]], 0.0025, MAT.STRAW, 5);
	}
	// Ikebana: a dark vase, three branches at their three heights, leaves, two camellias.
	const vx = toko.x0 + 0.75, vz = (tz + back) / 2 - 0.05, vy = FLOOR + 0.17;
	rbox(b, [vx, vy + 0.012, vz], 0.2, 0.012, 0.14, MAT.BLACK, 0.005);
	turned(b, [vx, vy + 0.024, vz], [[0, 0], [0.05, 0], [0.085, 0.03], [0.095, 0.08], [0.075, 0.15], [0.04, 0.2], [0.035, 0.24], [0.05, 0.26], [0.042, 0.262], [0.03, 0.245], [0, 0.24]], 28, MAT.IRON);
	const sprays: [number, number, number, number][] = [[0.1, 0.85, -0.3, 0.02], [-0.22, 0.6, 0.35, 0.06], [0.3, 0.38, 0.2, 0.1]];
	sprays.forEach(([dx, hgt, bend, dz], k) => {
		const stem: Vec3[] = [];
		for (let i = 0; i <= 10; i++) {
			const t = i / 10;
			stem.push([vx + dx * t + bend * 0.25 * Math.sin(t * Math.PI), vy + 0.26 + hgt * t, vz + dz * t]);
		}
		b.tube(stem, stem.map((_, i) => 0.009 * (1 - i / 14)), 8, MAT.BARK, { capEnd: true });
		for (let i = 3; i <= 10; i++) {
			const p = stem[i], side = i % 2 ? 1 : -1;
			const leaf: Vec3 = [p[0] + side * 0.05, p[1] + 0.012, p[2] + 0.03 * Math.sin(i * 2.1)];
			const first = b.vertexCount;
			addSphere(b, leaf, 0.05, 0.008, 0.026, MAT.LEAF, 1);
			tag(b, first, 1);
		}
		const tip = stem[k === 0 ? 10 : 8];
		if (k < 2) {
			let first = b.vertexCount;
			addSphere(b, [tip[0], tip[1] + 0.03, tip[2] + 0.03], 0.045, 0.035, 0.045, MAT.FRUIT, 2);
			tag(b, first, 1);
			first = b.vertexCount;
			addSphere(b, [tip[0], tip[1] + 0.035, tip[2] + 0.062], 0.014, 0.014, 0.014, MAT.FRUIT, 1);
			tag(b, first, 3);
		}
	});
	// The closet's fusuma: two paper-covered doors in black frames, a round pull on each.
	for (const [a0, a1, d] of [[0.08, 1.6, 0], [1.56, ROOM_X0 + 6.2, -0.035]] as [number, number, number][]) {
		const mx = (a0 + a1) / 2, w = (a1 - a0) / 2;
		rbox(b, [mx, FLOOR + 0.98, tz - 0.03 + d], w, 0.94, 0.012, MAT.PLASTER, 0.002, 1, '', 0.8);
		for (const s of [-1, 1]) {
			b.box([mx + s * (w - 0.012), FLOOR + 0.98, tz - 0.03 + d], 0.012, 0.95, 0.016, MAT.BLACK);
			b.box([mx, FLOOR + 0.98 + s * 0.94, tz - 0.03 + d], w, 0.012, 0.016, MAT.BLACK);
		}
		turned(b, [mx + (d ? -1 : 1) * (w - 0.12), FLOOR + 0.95, tz - 0.016 + d], [[0.03, -0.004], [0.03, 0.004], [0.022, 0.004], [0.022, -0.004]], 16, MAT.BLACK);
	}
	rbox(b, [(0.06 + 3.1) / 2, FLOOR + 1.96, tz - 0.035], (3.1 - 0.06) / 2, 0.03, 0.05, MAT.WOOD, 0.005, 1, '', 0.7);
	addWall(b, 'x', tz - 0.04, 0.06, 3.1, 1.99, H, 1, MAT.EARTH);

	// The low table with its tea things, and four cushions around it.
	const T: Vec3 = [0.75, FLOOR + TATAMI, -1.25];
	rbox(b, [T[0], T[1] + 0.315, T[2]], 0.42, 0.02, 0.62, MAT.WOOD, 0.008, 1, '', 0.95);
	rbox(b, [T[0], T[1] + 0.27, T[2]], 0.37, 0.025, 0.57, MAT.WOOD, 0.004, 1, '', 0.6);
	for (const a of [-1, 1]) for (const c of [-1, 1]) rbox(b, [T[0] + a * 0.35, T[1] + 0.15, T[2] + c * 0.55], 0.028, 0.15, 0.028, MAT.WOOD, 0.006, 0.6);
	const tea = T[1] + 0.335;
	rbox(b, [T[0] + 0.05, tea + 0.006, T[2] - 0.1], 0.17, 0.006, 0.24, MAT.BLACK, 0.004); // a lacquer tray
	turned(b, [T[0] + 0.05, tea + 0.012, T[2] - 0.2], [[0, 0], [0.04, 0], [0.065, 0.02], [0.07, 0.055], [0.05, 0.085], [0.025, 0.09], [0.012, 0.1], [0.016, 0.11], [0, 0.113]], 24, MAT.IRON); // the teapot
	pole(b, [T[0] + 0.11, tea + 0.06, T[2] - 0.2], [T[0] + 0.165, tea + 0.09, T[2] - 0.2], 0.012, 0.007, 8, MAT.IRON);
	pole(b, [T[0] + 0.05, tea + 0.065, T[2] - 0.265], [T[0] + 0.05, tea + 0.075, T[2] - 0.35], 0.009, 0.009, 8, MAT.BAMBOO);
	for (const [dx, dz] of [[-0.03, 0.02], [0.1, 0.06]])
		turned(b, [T[0] + 0.05 + dx, tea + 0.012, T[2] - 0.1 + dz + 0.05], [[0, 0.004], [0.022, 0], [0.03, 0.012], [0.035, 0.05], [0.031, 0.05], [0.027, 0.014], [0, 0.01]], 20, MAT.PLASTER);
	const cushions: [number, number, number][] = [[-0.78, 0, 0], [0.78, 0, 3], [0, -1.0, 1], [0, 1.0, 1]];
	cushions.forEach(([dx, dz, colour]) => {
		const c: Vec3 = [T[0] + dx, T[1] + 0.035, T[2] + dz];
		const first = b.vertexCount;
		surface(b, 14, 14, (u, v) => {
			// A square pillow: plump in the middle, pinched at the seams, a tuft at its heart.
			const x = u * 2 - 1, z = v * 2 - 1, e = Math.pow(Math.max(0, (1 - x * x) * (1 - z * z)), 0.32);
			const dimple = 1 - 0.3 * Math.exp(-(x * x + z * z) * 40);
			return [c[0] + x * 0.29, c[1] - 0.03 + 0.07 * e * dimple, c[2] + z * 0.29];
		}, MAT.CLOTH, { flip: true, uv: (u, v) => [u * 0.58, v * 0.58] });
		tag(b, first, colour);
	});

	// Two andon: paper on a light frame around a small flame, standing on the mats.
	for (const [ax, az] of [[2.62, ROOM_Z0 + 0.45], [-2.6, 4.1]] as [number, number][]) {
		const y = FLOOR + TATAMI;
		for (const a of [-1, 1])
			for (const c of [-1, 1]) rbox(b, [ax + a * 0.14, y + 0.4, az + c * 0.14], 0.011, 0.4, 0.011, MAT.BLACK, 0.003);
		for (const yy of [0.14, 0.79]) {
			for (const s of [-1, 1]) {
				b.box([ax + s * 0.14, y + yy, az], 0.009, 0.009, 0.14, MAT.BLACK);
				b.box([ax, y + yy, az + s * 0.14], 0.14, 0.009, 0.009, MAT.BLACK);
			}
		}
		rbox(b, [ax, y + 0.13, az], 0.14, 0.006, 0.14, MAT.BLACK, 0.002);
		// The paper, a box inside the frame; its uv.y runs 0..1 up the lantern (the glow is strongest by the flame).
		const base = b.vertexCount;
		b.box([ax, y + 0.465, az], 0.128, 0.32, 0.128, MAT.ANDON, 1, 'y-y+', true);
		for (let q = base; q < b.vertexCount; q++) b.data[q * MeshBuilder.STRIDE + 7] /= 0.64;
		const handle: Vec3[] = [];
		for (let i = 0; i <= 12; i++) handle.push([ax + 0.14 * Math.cos((i / 12) * Math.PI), y + 0.8 + 0.12 * Math.sin((i / 12) * Math.PI), az]);
		rope(b, handle, 0.007, MAT.BLACK);
	}

	// A tansu against the back wall: a chest of drawers with iron pulls.
	const C: Vec3 = [-2.78, FLOOR + TATAMI, 0.75];
	rbox(b, [C[0], C[1] + 0.46, C[2]], 0.26, 0.46, 0.5, MAT.WOOD, 0.006, 0.7, '', 0.8);
	for (let i = 0; i < 4; i++) {
		rbox(b, [C[0] + 0.262, C[1] + 0.13 + i * 0.215, C[2]], 0.008, 0.095, 0.47, MAT.FLOOR, 0.004, 1, '', 0.85);
		for (const s of [-1, 1]) {
			const pull: Vec3[] = [];
			for (let k = 0; k <= 8; k++) pull.push([C[0] + 0.275 + 0.012 * Math.sin((k / 8) * Math.PI), C[1] + 0.13 + i * 0.215 - 0.022 * Math.sin((k / 8) * Math.PI), C[2] + s * 0.22 + 0.04 * Math.cos((k / 8) * Math.PI)]);
			rope(b, pull, 0.004, MAT.IRON, 5);
		}
	}

	// Iron on the chest: corner straps, a lock plate to every drawer.
	for (const sy of [0.03, 0.89]) for (const sz of [-0.47, 0.47]) rbox(b, [C[0] + 0.268, C[1] + sy, C[2] + sz], 0.004, 0.035, 0.035, MAT.IRON, 0.002);
	for (let i = 0; i < 4; i++) rbox(b, [C[0] + 0.272, C[1] + 0.13 + i * 0.215, C[2]], 0.003, 0.028, 0.022, MAT.IRON, 0.002);
	// A writing desk by the back wall: paper, an inkstone, a brush on its rest, a few books.
	const W: Vec3 = [-2.55, top, 2.7];
	rbox(b, [W[0], W[1] + 0.29, W[2]], 0.3, 0.015, 0.48, MAT.BLACK, 0.006);
	for (const c of [-1, 1]) rbox(b, [W[0], W[1] + 0.14, W[2] + c * 0.44], 0.26, 0.14, 0.014, MAT.BLACK, 0.004, 0.6);
	rbox(b, [W[0] + 0.02, W[1] + 0.307, W[2] - 0.05], 0.17, 0.0015, 0.12, MAT.PAPER, 0.001);
	rbox(b, [W[0] - 0.05, W[1] + 0.318, W[2] + 0.25], 0.06, 0.012, 0.04, MAT.STONE, 0.005);
	rbox(b, [W[0] - 0.05, W[1] + 0.331, W[2] + 0.24], 0.04, 0.002, 0.022, MAT.BLACK, 0.001);
	pole(b, [W[0] + 0.1, W[1] + 0.325, W[2] + 0.16], [W[0] + 0.1, W[1] + 0.318, W[2] + 0.36], 0.005, 0.004, 8, MAT.BAMBOO);
	pole(b, [W[0] + 0.1, W[1] + 0.325, W[2] + 0.16], [W[0] + 0.1, W[1] + 0.328, W[2] + 0.125], 0.005, 0.001, 8, MAT.DARK);
	for (let k = 0; k < 4; k++) rbox(b, [W[0] - 0.02 + 0.01 * k, W[1] + 0.315 + k * 0.022, W[2] - 0.32 + 0.008 * k], 0.085, 0.01, 0.06, k % 2 ? MAT.CLOTH : MAT.PAPER, 0.003);
	(() => {
		// (its cushion: two squares of cloth sewn round their edge over wadding, tufted in the middle)
		const full = (x: number, z: number) => Math.pow(Math.max(0, (1 - x * x) * (1 - z * z)), 0.32) * (1 - 0.3 * Math.exp(-(x * x + z * z) * 40));
		for (const side of [1, -0.4]) surface(b, 12, 12, (u, v) => [W[0] + 0.55 + (u * 2 - 1) * 0.27, top + 0.03 + side * 0.04 * full(u * 2 - 1, v * 2 - 1), W[2] + (v * 2 - 1) * 0.27], MAT.CLOTH, { flip: side > 0, uv: (u, v) => [u * 0.54, v * 0.54] });
	})();
	// A folding screen (byōbu) of four leaves, zigzag, by the end wall.
	for (let k = 0; k < 4; k++) {
		const x0 = 0.6 + k * 0.52, dz = k % 2 ? 0.16 : -0.16, zc = 4.25;
		const a: Vec3 = [x0, top, zc - dz / 2], c: Vec3 = [x0 + 0.52, top, zc + dz / 2];
		const mid: Vec3 = [(a[0] + c[0]) / 2, top + 0.8, (a[2] + c[2]) / 2], yaw = Math.atan2(-(c[2] - a[2]), c[0] - a[0]);
		const keep = b.transform;
		b.transform = compose(keep, placement(mid[0], mid[1], mid[2], yaw));
		rbox(b, [0, 0, 0], 0.27, 0.8, 0.008, MAT.SCROLL, 0.003);
		for (const sy of [-0.79, 0.79]) rbox(b, [0, sy, 0], 0.272, 0.012, 0.011, MAT.BLACK, 0.003);
		for (const sx of [-0.268, 0.268]) rbox(b, [sx, 0, 0], 0.006, 0.8, 0.011, MAT.BLACK, 0.003);
		b.transform = keep;
	}
	// A basket by the wall near the door, and peg-ends where the cross beams lock into the posts' heads.
	(() => {
		// (the basket: coiled straw, a bound rim, two loops of rope to lift it by)
		turned(b, [2.75, top, 2.3], [[0.16, 0], [0.22, 0.1], [0.24, 0.26], [0.225, 0.28], [0.21, 0.26], [0.19, 0.1], [0, 0.07]], 28, MAT.STRAW);
		turned(b, [2.75, top + 0.27, 2.3], [[0.228, -0.012], [0.246, 0], [0.228, 0.012]], 28, MAT.BAMBOO);
		for (const s of [-1, 1]) rope(b, [[2.75 + s * 0.235, top + 0.24, 2.25], [2.75 + s * 0.275, top + 0.3, 2.3], [2.75 + s * 0.235, top + 0.24, 2.35]], 0.008, MAT.STRAW);
	})();
	for (let k = -6; k <= 1; k++) for (const sx of [-1, 1]) rbox(b, [sx * (WALL.x - 0.12), FLOOR + H + 0.17, HEARTH[2] + 0.6 + 1.2 * k], 0.03, 0.03, 0.075, MAT.DARK, 0.006);
	// The andon's own light.
	for (const [ax, az] of [[2.62, ROOM_Z0 + 0.45], [-2.6, 4.1]] as [number, number][]) addLight({ pos: houseToWorld([ax, top + 0.55, az]), color: [1.5, 0.85, 0.36], range: 4.5, always: 1, flicker: 0.1, shadow: ax > 0 });

	// The ceiling: boards on cross beams, under them one great beam down the room (the hook hangs from it).
	rbox(b, [0, FLOOR + H + 0.27, 0], WALL.x, 0.02, WALL.z, MAT.WOOD, 0.002, 1, '', 0.42);
	for (let k = -6; k <= 1; k++) rbox(b, [0, FLOOR + H + 0.17, HEARTH[2] + 0.6 + 1.2 * k], WALL.x, 0.085, 0.055, MAT.WOOD, 0.01, 1, '', 0.5);
	const great: Vec3[] = [];
	for (let i = 0; i <= 24; i++) {
		const z = ((i / 24) * 2 - 1) * WALL.z;
		great.push([HEARTH[0] + 0.02 * Math.sin(z * 1.1), FLOOR + H + 0.02 + 0.035 * Math.cos(z * 0.33), z]);
	}
	b.tube(great, great.map((_, i) => 0.105 + 0.012 * Math.sin(i * 0.9)), 20, MAT.FLOOR, { uAround: 0.6, ao: () => 0.6 });
}

function addHouse(b: MeshBuilder) {
	b.transform = placement(HOUSE.x, HOUSE.pad, HOUSE.z, HOUSE.yaw);
	const dcx = (DECK.x0 + DECK.x1) / 2, dhx = (DECK.x1 - DECK.x0) / 2;
	// Foundation stones and the short posts that carry the floor.
	for (const x of [-3.4, -0.6, 2.2, 4.55])
		for (const z of [-5.8, -2.9, 0, 2.9, 5.8]) {
			turned(b, [x, -0.25, z], [[0.3, 0], [0.31, 0.1], [0.31, 0.2], [0.298, 0.27], [0.27, 0.325], [0.23, 0.365], [0.17, 0.392], [0.09, 0.406], [0, 0.41]], 28, MAT.STONE, { sx: 1 + 0.1 * Math.sin(x * 3 + z), sz: 1 + 0.1 * Math.cos(x + z * 2) });
			rbox(b, [x, (FLOOR - 0.14 + 0.13) / 2, z], 0.08, (FLOOR - 0.14 - 0.13) / 2, 0.08, MAT.WOOD, 0.012, 0.5);
		}
	// The floor: boards along the veranda, a joist frame under them.
	rbox(b, [dcx, FLOOR - 0.05, 0], dhx, 0.05, DECK.z, MAT.FLOOR, 0.012);
	rbox(b, [dcx, FLOOR - 0.19, 0], dhx - 0.05, 0.09, DECK.z - 0.05, MAT.WOOD, 0.01, 0.4);
	// A pair of straw sandals left on the shoe stone.
	for (const s of [-1, 1]) {
		rbox(b, [5.9, 0.265, 0.3 + s * 0.07], 0.12, 0.012, 0.045, MAT.STRAW, 0.01);
		rbox(b, [5.95, 0.285, 0.3 + s * 0.07], 0.01, 0.012, 0.04, MAT.CLOTH, 0.006);
	}
	// The way up: a great flat stone to leave one's shoes on, a wooden step, the boards.
	rbox(b, [5.95, 0.07, 0], 0.5, 0.17, 1.05, MAT.STONE, 0.06, 0.6);
	rbox(b, [5.1, 0.445, 0], 0.3, 0.025, 0.95, MAT.FLOOR, 0.01);
	for (const s of [-1, 1]) rbox(b, [5.1, 0.21, s * 0.8], 0.27, 0.21, 0.035, MAT.WOOD, 0.008, 0.5);

	// Posts of the room (planed square, their corners eased), the beams over them.
	const post = (x: number, z: number, h = H, half = 0.085) => rbox(b, [x, FLOOR + h / 2, z], half, h / 2, half, MAT.WOOD, 0.014);
	const zs = [-4.8, -2.4, 0, 2.4, 4.8], xs = [-3.2, 0, 3.2];
	for (const z of zs) {
		post(-3.2, z);
		if (z !== 0) post(3.2, z); // (the veranda side's middle bay is one wide opening)
	}
	for (const z of [-4.8, 4.8]) post(0, z);
	for (const x of [-3.2, 3.2]) {
		rbox(b, [x, FLOOR + H + 0.12, 0], 0.1, 0.12, WALL.z + 0.3, MAT.WOOD, 0.014);
		rbox(b, [x, FLOOR + 2.0, 0], 0.062, 0.045, WALL.z, MAT.WOOD, 0.008); // the lintel over the shoji (kamoi)
		rbox(b, [x, FLOOR + TATAMI / 2 - 0.004, 0], 0.062, TATAMI / 2 + 0.002, WALL.z, MAT.WOOD, 0.006); // the sill (shikii)
	}
	for (const z of [-4.8, 4.8]) {
		rbox(b, [0, FLOOR + H + 0.12, z], WALL.x + 0.3, 0.12, 0.1, MAT.WOOD, 0.014);
		rbox(b, [0, FLOOR + 2.0, z], WALL.x, 0.045, 0.062, MAT.WOOD, 0.008);
		rbox(b, [0, FLOOR + TATAMI / 2 - 0.004, z], WALL.x, TATAMI / 2 + 0.002, 0.062, MAT.WOOD, 0.006);
	}
	// The veranda's posts stand on the floor's edge and carry a beam under the rafters.
	const vx = DECK.x1 - 0.15, beamTop = roofHeight(vx, 0) - 0.2;
	for (const z of [-5.85, -1.95, 1.95, 5.85]) post(vx, z, beamTop - 0.18 - FLOOR, 0.075);
	rbox(b, [vx, beamTop - 0.09, 0], 0.085, 0.09, 6.05, MAT.WOOD, 0.014);
	for (const z of [-5.85, 5.85]) rbox(b, [(vx + 3.2) / 2, beamTop - 0.09, z], (vx - 3.2) / 2, 0.08, 0.07, MAT.WOOD, 0.012);

	// Walls, bay by bay. Veranda side: shoji; ends: shoji, boards and plaster; back: plaster over boards, a round window.
	const TRACK = 0.02; // two grooves: neighbouring shoji pass each other
	// The middle bay: four shoji, the middle two slid open over their neighbours.
	{
		const z0 = -2.4 + 0.085, w = (4.8 - 0.17) / 4;
		addShoji(b, 'z', 3.2 + TRACK, z0, z0 + w + 0.015, 1);
		addShoji(b, 'z', 3.2 - TRACK, z0 + 0.06, z0 + w + 0.075, 1);
		addShoji(b, 'z', 3.2 + TRACK, -z0 - w - 0.015, -z0, 1);
		addShoji(b, 'z', 3.2 - TRACK, -z0 - w - 0.075, -z0 - 0.06, 1);
		addWall(b, 'z', 3.2, z0, -z0, 2.045, H, 1);
	}
	for (const i of [0, 3]) {
		const z0 = zs[i] + 0.085, z1 = zs[i + 1] - 0.085, mid = (z0 + z1) / 2;
		addShoji(b, 'z', 3.2 + TRACK, z0, mid + 0.015, 1);
		addShoji(b, 'z', 3.2 - TRACK, mid - 0.015, z1, 1);
		addWall(b, 'z', 3.2, z0, z1, 2.045, H, 1);
	}
	for (let i = 0; i < zs.length - 1; i++) {
		const z0 = zs[i] + 0.085, z1 = zs[i + 1] - 0.085;
		if (i === 1) {
			addWall(b, 'z', -3.2, z0, z1, TATAMI, 0.85, -1, MAT.WOOD);
			// The round window: a panel outside, another inside (marked by its occlusion: from the room the paper shows the day).
			b.box([-3.23, FLOOR + (0.85 + H) / 2, (z0 + z1) / 2], 0.03, (H - 0.85) / 2, (z1 - z0) / 2, MAT.WINDOW, 1, 'x+', true);
			const inner = b.vertexCount;
			b.box([-3.17, FLOOR + (0.85 + H) / 2, (z0 + z1) / 2], 0.03, (H - 0.85) / 2, (z1 - z0) / 2, MAT.WINDOW, 1, 'x-', true);
			for (let q = inner; q < b.vertexCount; q++) b.data[q * MeshBuilder.STRIDE + 9] = 0.62;
		} else {
			addWall(b, 'z', -3.2, z0, z1, TATAMI, 0.85, -1, MAT.WOOD);
			addWall(b, 'z', -3.2, z0, z1, 0.85, H, -1);
		}
	}
	for (const z of [-4.8, 4.8])
		for (let i = 0; i < xs.length - 1; i++) {
			const x0 = xs[i] + 0.085, x1 = xs[i + 1] - 0.085, out = Math.sign(z);
			if (i === 1 && z > 0) {
				const mid = (x0 + x1) / 2;
				addShoji(b, 'x', z + TRACK, x0, mid + 0.015, out);
				addShoji(b, 'x', z - TRACK, mid - 0.015, x1, out);
			} else {
				addWall(b, 'x', z, x0, x1, TATAMI, 0.85, out, MAT.WOOD);
				addWall(b, 'x', z, x0, x1, 0.85, 1.955, out);
			}
			addWall(b, 'x', z, x0, x1, 2.045, H, out);
		}
	// The wall above the beams, up to the roof's boards.
	for (const [across, x] of [['z', 3.2], ['z', -3.2], ['x', 4.8], ['x', -4.8]] as ['x' | 'z', number][]) {
		const len = across === 'z' ? WALL.z : WALL.x;
		surface(b, 24, 1, (u, w) => {
			const a = (u * 2 - 1) * len, px = across === 'z' ? x : a, pz = across === 'z' ? a : x;
			return [px, w < 0.5 ? FLOOR + H + 0.22 : roofHeight(px, pz) - 0.08, pz];
		}, MAT.PLASTER, { uv: (u, w, p) => [u * len * 2, p[1]], ao: (_u, w) => 1 - 0.45 * w });
	}

	// The railing of the veranda (koran): three rails, the top one round, on short posts; open before the steps.
	const railing = (p0: Vec3, p1: Vec3) => {
		const d = v3.sub(p1, p0), len = v3.len(d), n = Math.max(1, Math.round(len / 0.95));
		const side: Vec3 = Math.abs(d[2]) > Math.abs(d[0]) ? [1, 0, 0] : [0, 0, 1];
		const lift = (p: Vec3, y: number): Vec3 => [p[0], FLOOR + y, p[2]];
		pole(b, lift(p0, 0.82), lift(p1, 0.82), 0.032, 0.032, 16, MAT.WOOD);
		sweep(b, [lift(p0, 0.5), lift(p1, 0.5)], roundRect(0.02, 0.03, 0.006, 2), MAT.WOOD, { side });
		sweep(b, [lift(p0, 0.09), lift(p1, 0.09)], roundRect(0.028, 0.035, 0.006, 2), MAT.WOOD, { side });
		for (let i = 1; i < n; i++) {
			const p = v3.lerp(p0, p1, i / n);
			rbox(b, [p[0], FLOOR + 0.41, p[2]], 0.024, 0.41, 0.024, MAT.WOOD, 0.006);
		}
	};
	for (const s of [-1, 1]) {
		railing([vx, 0, s * 2.03], [vx, 0, s * 5.78]);
		railing([3.3, 0, s * 5.85], [vx - 0.08, 0, s * 5.85]);
	}

	addRoom(b);
	addRoof(b);

	// The furin: a thread, a glass bell, a strip of paper that catches the wind.
	const f: Vec3 = [5.35, FLOOR + 2.05, 3.6];
	const hang = roofHeight(f[0], f[2]) - 0.2;
	b.box([f[0], (f[1] + hang) / 2, f[2]], 0.004, (hang - f[1]) / 2, 0.004, MAT.DARK);
	addSphere(b, f, 0.055, 0.05, 0.055, MAT.GLASS, 2);
	b.box([f[0], f[1] - 0.2, f[2]], 0.002, 0.12, 0.022, MAT.PAPER);
	// The paper lantern by the door, hung from the veranda's beam: ribs of bamboo under the paper, black rings.
	const c: Vec3 = [4.42, FLOOR + 2.3, -1.8];
	b.box([c[0], (c[1] + 0.26 + beamTop - 0.18) / 2, c[2]], 0.006, (beamTop - 0.18 - c[1] - 0.26) / 2, 0.006, MAT.DARK);
	const ribs: [number, number][] = [];
	for (let i = 0; i <= 28; i++) {
		const t = i / 28, y = (t * 2 - 1) * 0.25;
		ribs.push([0.19 * Math.sqrt(Math.max(0.2, 1 - (y / 0.27) ** 2)) * (1 + (i % 2 ? 0.02 : 0)), y]);
	}
	turned(b, c, ribs, 32, MAT.GLOW, { crease: -1 });
	turned(b, [c[0], c[1] + 0.25, c[2]], [[0.1, -0.01], [0.105, 0.02], [0.1, 0.05], [0, 0.05]], 24, MAT.BLACK);
	turned(b, [c[0], c[1] - 0.3, c[2]], [[0, 0], [0.1, 0], [0.105, 0.03], [0.1, 0.06]], 24, MAT.BLACK);
}

// -- the torii -----------------------------------------------------------------------------------------------------------

function addTorii(b: MeshBuilder) {
	const bed = groundHeight(TORII.x, TORII.z);
	b.transform = placement(TORII.x, 0, TORII.z, TORII.yaw);
	const sori = (x: number) => 0.46 * Math.pow(Math.abs(x) / 3.8, 2.4);
	for (const s of [-1, 1]) {
		const foot: Vec3 = [s * 2.32, bed - 0.8, 0], head: Vec3 = [s * 2.2, 4.72, 0];
		const up = (y: number): Vec3 => v3.lerp(foot, head, (y - foot[1]) / (head[1] - foot[1]));
		// The pillar swells a little below its middle and tapers to the top (entasis), as a turned trunk does.
		const radius = (y: number) => {
			const t = clamp((y - 0.6) / 4.1);
			return 0.305 - 0.055 * t + 0.014 * Math.sin(Math.PI * Math.pow(t, 0.7));
		};
		const path: Vec3[] = [], radii: number[] = [];
		for (let i = 0; i <= 24; i++) {
			const y = mix(foot[1], head[1], i / 24);
			path.push(up(y));
			radii.push(radius(y));
		}
		b.tube(path, radii, 56, MAT.VERMILION, { uAround: 2 });
		// The black foot (nemaki) and the ring under the lintel (daiwa), each with a rounded lip.
		b.tube([bed - 0.8, 0.5, 0.6, 0.66, 0.7, 0.72].map(up), [0.35, 0.345, 0.34, 0.33, 0.318, 0.3], 56, MAT.BLACK);
		b.tube([4.46, 4.5, 4.54, 4.6, 4.68, 4.72, 4.75].map(up), [0.262, 0.33, 0.365, 0.375, 0.365, 0.33, 0.262], 56, MAT.BLACK);
		for (const w of [-1, 1]) rbox(b, [s * 2.26 + w * 0.43, 3.78, 0], 0.075, 0.11, 0.14, MAT.VERMILION, 0.018); // wedges
		// Each pillar stands on a footing of dressed stone (kamebara), domed to shed the water, its foot in the lake bed.
		turned(b, [foot[0] + (head[0] - foot[0]) * 0.06, bed - 0.3, 0], [[0.62, 0], [0.64, 0.18], [0.6, 0.3], [0.5, 0.4], [0.4, 0.45], [0.36, 0.46]], 40, MAT.STONE, { ao: (y) => 0.55 + 0.45 * Math.min(1, y / 0.3) });
	}
	rbox(b, [0, 3.78, 0], 3.05, 0.17, 0.105, MAT.VERMILION, 0.02); // nuki
	rbox(b, [0, 4.31, 0], 0.13, 0.37, 0.09, MAT.VERMILION, 0.016); // gakuzuka
	const lintel = (half: number, y: number) => curve(-half, half, 64, (x) => y + sori(x));
	sweep(b, lintel(3.35, 4.9), roundRect(0.17, 0.165, 0.025), MAT.VERMILION); // shimaki
	// The kasagi grows wider and deeper towards its upswept ends, and wears a black cap that sheds the rain.
	sweep(b, lintel(3.8, 5.27), roundRect(0.24, 0.2, 0.03), MAT.VERMILION, { scale: (i) => [1 + 0.14 * Math.pow(Math.abs(i / 32 - 1), 2), 1 + 0.08 * Math.pow(Math.abs(i / 32 - 1), 2)] });
	const cap = roundRect(0.31, 0.055, 0.03);
	cap.pts = cap.pts.map(([x, y]) => [x, y + (y > 0 ? 0.035 * (1 - Math.abs(x) / 0.31) : 0)]);
	sweep(b, lintel(3.92, 5.52), cap, MAT.BLACK, { scale: (i) => [1 + 0.12 * Math.pow(Math.abs(i / 32 - 1), 2), 1] });
}

// -- stone lanterns ------------------------------------------------------------------------------------------------------

/**
 * A lantern roof (kasa) around the Y axis: a low hexagonal cap whose hips stand a little proud and whose corners
 * curl up at the eave, with the eave's thickness and the underside back in to `inner`. `apex` and `eave` are
 * [radius, y]; the surface is one sheet, so the light rolls over the eave's edge instead of breaking on it.
 */
export function lanternRoof(b: MeshBuilder, apex: [number, number], eave: [number, number], inner: [number, number], thick: number, curl: number, mat: number) {
	const TOP = 14, NOSE = 5, rows = TOP + NOSE + 2;
	surface(b, 96, rows - 1, (u, v) => {
		const a = u * TAU, row = Math.round(v * (rows - 1));
		const k = polygonRadius(a, 6, 0.45), corner = clamp((k - 0.866) / 0.134);
		// From the underside's inner edge out to the eave, round its nose (a half circle as thick as the eave, in
		// NOSE steps), and up over the top to the apex.
		const t = row <= NOSE + 1 ? 1 : 1 - (row - NOSE - 1) / TOP;
		const lift = curl * corner * corner * Math.pow(t, 4) + 0.014 * corner * corner * corner * Math.sin(Math.PI * Math.min(1, t * 1.1));
		if (row === 0) return [Math.cos(a) * inner[0] * k, inner[1], Math.sin(a) * inner[0] * k];
		const nose = row >= 1 && row <= NOSE + 1 ? (Math.PI * (row - 1)) / NOSE : Math.PI;   // 0 under the eave .. pi on top of it
		const r = (mix(apex[0], eave[0], Math.pow(t, 1.25)) - (row <= NOSE + 1 ? thick * 0.5 * (1 - Math.sin(nose)) : 0)) * mix(1, k, Math.min(1, t * 1.6));
		const y = mix(apex[1], eave[1], Math.pow(t, 0.8)) + 0.07 * (eave[0] - apex[0]) * t * (1 - t) * -1 + lift - (row <= NOSE + 1 ? thick * 0.5 * (1 + Math.cos(nose)) : 0);
		return [Math.cos(a) * r, y, Math.sin(a) * r];
	}, mat, { closeU: true, flip: true, uv: (u, v) => [u * TAU * eave[0], v * 1.2], ao: (_u, v) => (v < 0.1 ? 0.55 : 1) });
}

/** A fire box between y0 and y1: six stone posts round `r`, a sill and a head bar to every window, mullions in every other one, the lit core inside. */
export function fireBox(b: MeshBuilder, r: number, y0: number, y1: number, mat: number, glow: number) {
	for (let k = 0; k < 6; k++) {
		const a = (k / 6) * TAU, a1 = ((k + 1) / 6) * TAU, am = (a + a1) / 2;
		const at = (ang: number, rr: number, y: number): Vec3 => [Math.cos(ang) * rr, y, Math.sin(ang) * rr];
		sweep(b, [at(a, r, y0), at(a, r, y1)], roundRect(r * 0.2, r * 0.15, r * 0.045, 2), mat, { side: [-Math.sin(a), 0, Math.cos(a)], caps: false });
		for (const [y, h] of [[y0 + (y1 - y0) * 0.08, 0.03], [y1 - (y1 - y0) * 0.09, 0.035]])
			sweep(b, [at(a, r * 0.96, y), at(a1, r * 0.96, y)], roundRect(r * 0.12, h, 0.006, 1), mat, { side: [Math.cos(am), 0, Math.sin(am)], caps: false });
		if (k % 2) {
			// A window with a stone grille: two mullions and a rail.
			const flat = r * 0.96 * Math.cos(Math.PI / 6), half = r * 0.96 * Math.sin(Math.PI / 6);
			const on = (off: number, y: number): Vec3 => [Math.cos(am) * flat - Math.sin(am) * off, y, Math.sin(am) * flat + Math.cos(am) * off];
			for (const off of [-half * 0.3, half * 0.3]) sweep(b, [on(off, y0), on(off, y1)], roundRect(r * 0.055, r * 0.055, 0.004, 1), mat, { side: [-Math.sin(am), 0, Math.cos(am)], caps: false });
			sweep(b, [on(-half * 0.8, (y0 + y1) / 2), on(half * 0.8, (y0 + y1) / 2)], roundRect(r * 0.055, r * 0.055, 0.004, 1), mat, { side: [Math.cos(am), 0, Math.sin(am)], caps: false });
		}
	}
	turned(b, [0, 0, 0], [[r * 0.7, y0 + 0.03], [r * 0.74, (y0 + y1) / 2], [r * 0.7, y1 - 0.03]], 24, glow);
}

function addLantern(b: MeshBuilder, x: number, z: number, yaw: number) {
	b.transform = placement(x, groundHeight(x, z) - 0.08, z, yaw);
	const O: Vec3 = [0, 0, 0], S = MAT.STONE, HEX = { ease: 0.5, per: 6 };
	// The base (kiso): a hexagonal footing, a moulded step, and a swelling dish that takes the shaft.
	turnedPoly(b, O, [[0.5, 0], [0.5, 0.1], [0.475, 0.125], [0.475, 0.19], [0.445, 0.22], [0.36, 0.255], [0.27, 0.285], [0.19, 0.3], [0.165, 0.3]], 6, S, { ...HEX, ao: (y) => 0.5 + 0.5 * clamp(y / 0.22) });
	// The shaft (sao), turned: a collar at its foot and under the platform, a belt of three rings at its middle.
	turned(b, O, [
		[0.158, 0.295], [0.168, 0.31], [0.168, 0.33], [0.148, 0.345], [0.134, 0.42], [0.128, 0.585], [0.15, 0.6], [0.158, 0.612], [0.15, 0.624], [0.158, 0.636],
		[0.15, 0.648], [0.158, 0.66], [0.15, 0.672], [0.128, 0.688], [0.123, 0.9], [0.13, 0.955], [0.148, 0.975], [0.156, 0.99], [0.15, 1.03]
	], 36, S);
	// The platform (chudai) opens out into a hexagon again, with a fillet and an upright edge; then the fire box, its
	// head, the roof with its curled corners and the jewel on its lotus.
	turnedPoly(b, O, [[0.15, 1.02], [0.2, 1.03], [0.29, 1.06], [0.37, 1.1], [0.415, 1.135], [0.43, 1.15], [0.43, 1.2], [0.41, 1.222], [0.2, 1.222]], 6, S, HEX);
	fireBox(b, 0.215, 1.22, 1.58, S, MAT.GLOW);
	turnedPoly(b, O, [[0.2, 1.575], [0.27, 1.58], [0.305, 1.6], [0.31, 1.635], [0.2, 1.64]], 6, S, HEX);
	lanternRoof(b, [0.13, 1.97], [0.62, 1.66], [0.27, 1.63], 0.05, 0.09, S);
	turned(b, O, [[0.132, 1.955], [0.14, 1.975], [0.112, 1.99], [0.08, 2.0], [0.075, 2.012], [0.1, 2.03], [0.124, 2.075], [0.12, 2.13], [0.09, 2.19], [0.045, 2.24], [0.012, 2.29], [0, 2.3]], 28, S);
}

// -- the bridge ----------------------------------------------------------------------------------------------------------

/** Where the footpath crosses the stream: the bridge's centre, its direction and its arch. */
export const BRIDGE = (() => {
	// The site comes from the stream and the path (world.ts BRIDGE_SITE); the deck's ends rest on the banks at
	// whatever height the ground has there.
	const { x, z, yaw, half, ax, az, bx, bz } = BRIDGE_SITE;
	const base = (groundHeight(ax, az) + groundHeight(bx, bz)) / 2 + 0.03;
	return { x, z, yaw, half, width: 0.85, rise: 0.8, base };
})();
export const bridgeArch = (t: number) => BRIDGE.base + BRIDGE.rise * (1 - t * t);

function addBridge(b: MeshBuilder) {
	b.transform = placement(BRIDGE.x, 0, BRIDGE.z, BRIDGE.yaw);
	const arch = (off: number, z = 0, n = 40, reach = 1): Vec3[] =>
		Array.from({ length: n + 1 }, (_, i) => {
			const t = ((i / n) * 2 - 1) * reach;
			return [t * BRIDGE.half, bridgeArch(t) + off, z] as Vec3;
		});
	// The deck: boards laid across, each planed and eased, a finger's gap between them (rain must run off), worn
	// grey; under them three stringers that follow the arch.
	const BOARDS = 46;
	for (let k = 0; k < BOARDS; k++) {
		const t = ((k + 0.5) / BOARDS) * 2 - 1, x = t * BRIDGE.half, slope = Math.atan2(-2 * BRIDGE.rise * t, BRIDGE.half);
		within(b, [translation(x, bridgeArch(t) + 0.018 + 0.004 * Math.sin(k * 2.4), 0), rotation('z', slope)], () =>
			rbox(b, [0, 0, 0], BRIDGE.half / BOARDS - 0.004, 0.03, BRIDGE.width + 0.012 * Math.sin(k * 1.7), MAT.WOOD, 0.009));
	}
	sweep(b, arch(-0.09), roundRect(0.07, 0.07, 0.012, 2), MAT.WOOD);
	// Abutments of dressed stone where the deck lands on either bank.
	for (const t of [-1, 1]) rbox(b, [t * (BRIDGE.half + 0.22), bridgeArch(1) - 0.4, 0], 0.34, 0.42, BRIDGE.width + 0.2, MAT.STONE, 0.035, 0.55);
	// Cross boards' ends show as a run of pegs along both edges; under the deck two arched girders.
	for (const s of [-1, 1]) {
		const edge = s * (BRIDGE.width - 0.045);
		sweep(b, arch(-0.14, s * (BRIDGE.width - 0.1)), roundRect(0.06, 0.1, 0.012, 2), MAT.WOOD);
		// The handrail and a lower rail, round, between posts; the four end posts are taller and wear giboshi.
		sweep(b, arch(0.74, edge, 40, 0.97), roundSection(0.045, 14), MAT.VERMILION, { around: false });
		sweep(b, arch(0.36, edge, 40, 0.97), roundSection(0.03, 12), MAT.VERMILION);
		for (const t of [-0.97, -0.6, -0.2, 0.2, 0.6, 0.97]) {
			const end = Math.abs(t) > 0.9, x = t * BRIDGE.half, y = bridgeArch(t);
			const h = end ? 1.0 : 0.76;
			pole(b, [x, y - 0.2, edge], [x, y + h, edge], end ? 0.06 : 0.042, end ? 0.058 : 0.04, 20, MAT.VERMILION, { ao0: 0.6 });
			if (end) turned(b, [x, y + h, edge], [[0.058, 0], [0.068, 0.012], [0.068, 0.03], [0.05, 0.045], [0.042, 0.06], [0.062, 0.1], [0.068, 0.135], [0.058, 0.175], [0.03, 0.215], [0.012, 0.25], [0, 0.262]], 24, MAT.BLACK);
		}
		for (const t of [-1, 1]) rbox(b, [t * BRIDGE.half, 0.1, s * (BRIDGE.width - 0.04)], 0.08, 0.6, 0.08, MAT.WOOD, 0.014, 0.5);
	}
}

// -- where one can walk --------------------------------------------------------------------------------------------------

/**
 * Things one cannot walk through, in world coordinates. A box is centred on (x, z), half sizes hx, hz, turned by yaw
 * around Y as the builder's placement() turns things (its local +X is the world's (cos yaw, -sin yaw): see solidFrame);
 * it blocks walkers whose feet are below `top` (omit: always) and, if `bottom` is given, above `bottom` (the bridge's
 * rails do not stop someone wading under it).
 */
export type Solid =
	| { kind: 'box'; x: number; z: number; hx: number; hz: number; yaw: number; top?: number; bottom?: number }
	| { kind: 'circle'; x: number; z: number; r: number; top?: number; bottom?: number };

/** A world point in a solid's own frame (for a box: inside if |x| < hx and |z| < hz). */
export function solidFrame(s: Solid, x: number, z: number): [number, number] {
	const dx = x - s.x, dz = z - s.z;
	if (s.kind === 'circle') return [dx, dz];
	const c = Math.cos(s.yaw), sn = Math.sin(s.yaw);
	return [c * dx - sn * dz, sn * dx + c * dz];
}

/** A rectangle of the house's plan (its own frame) as a solid. */
function houseBox(x0: number, x1: number, z0: number, z1: number, top?: number): Solid {
	const [x, , z] = houseToWorld([(x0 + x1) / 2, 0, (z0 + z1) / 2]);
	return { kind: 'box', x, z, hx: Math.abs(x1 - x0) / 2, hz: Math.abs(z1 - z0) / 2, yaw: HOUSE.yaw, top };
}
function houseCircle(x: number, z: number, r: number, top?: number): Solid {
	const [wx, , wz] = houseToWorld([x, 0, z]);
	return { kind: 'circle', x: wx, z: wz, r, top };
}

export const SOLIDS: Solid[] = (() => {
	const out: Solid[] = [];
	const W = 0.1, rail = HOUSE.floor + 0.9, vx = DECK.x1 - 0.15;
	// The house: its walls (the veranda side open for DOOR on both sides of the middle), the alcove and the closet, the
	// veranda's posts and railings, and the furniture: hearth, table, chest, lanterns.
	out.push(
		houseBox(-WALL.x - W, -WALL.x + W, -WALL.z - W, WALL.z + W), houseBox(-WALL.x, WALL.x, -WALL.z - W, -WALL.z + W), houseBox(-WALL.x, WALL.x, WALL.z - W, WALL.z + W),
		houseBox(WALL.x - W, WALL.x + W, -WALL.z - W, -DOOR), houseBox(WALL.x - W, WALL.x + W, DOOR, WALL.z + W),
		houseBox(-WALL.x, WALL.x, -WALL.z, ROOM_Z0),
		houseBox(HEARTH[0] - MAT_SIZE / 2, HEARTH[0] + MAT_SIZE / 2, HEARTH[2] - MAT_SIZE / 2, HEARTH[2] + MAT_SIZE / 2),
		houseBox(0.75 - 0.42, 0.75 + 0.42, -1.25 - 0.62, -1.25 + 0.62), houseBox(-3.1, -2.5, 0.25, 1.25),
		houseCircle(2.62, ROOM_Z0 + 0.45, 0.24), houseCircle(-2.6, 4.1, 0.24)
	);
	for (const s of [-1, 1]) {
		out.push(houseCircle(vx, s * 1.95, 0.13, rail + 2), houseCircle(vx, s * 5.85, 0.13, rail + 2));
		out.push(houseBox(vx - 0.05, vx + 0.05, s * 1.95, s * 5.85, rail), houseBox(3.3, vx, s * 5.85 - 0.05, s * 5.85 + 0.05, rail));
	}
	// The torii's pillars, the stone lanterns, the bridge's rails (not for those wading under it).
	const tc = Math.cos(TORII.yaw), ts = Math.sin(TORII.yaw);
	for (const side of [-1, 1]) out.push({ kind: 'circle', x: TORII.x + tc * side * 2.3, z: TORII.z - ts * side * 2.3, r: 0.42 });
	for (const [x, z] of LANTERNS) out.push({ kind: 'circle', x, z, r: 0.55 });
	const bc = Math.cos(BRIDGE.yaw), bs = Math.sin(BRIDGE.yaw);
	for (const side of [-1, 1]) {
		const w = side * (BRIDGE.width - 0.045);
		out.push({ kind: 'box', x: BRIDGE.x + bs * w, z: BRIDGE.z + bc * w, hx: BRIDGE.half, hz: 0.06, yaw: BRIDGE.yaw, bottom: 0.3 });
	}
	// (The set dressing's and the second island's solids are filled in while those are built, later than this list
	// is made: the walker reads DECOR_SOLIDS and ISLAND2_SOLIDS themselves, camera.ts.)
	return out.concat(HAMLET_SOLIDS);
})();

/**
 * Extra floors above the ground: the veranda's boards, the room's tatami, the stone and the step before the veranda,
 * the bridge's deck. Returns the floor's height at (x, z), or null where there is only the ground.
 */
export function floorAt(x: number, z: number, y?: number): number | null {
	let h: number | null = null;
	const [hx, hz] = worldToHouse(x, z);
	if (Math.abs(hx) < WALL.x && Math.abs(hz) < WALL.z) h = HOUSE.floor + TATAMI;
	else if (hx > DECK.x0 && hx < DECK.x1 + 0.05 && Math.abs(hz) < DECK.z) h = HOUSE.floor;
	else if (hx >= DECK.x1 + 0.05 && hx < 5.42 && Math.abs(hz) < 0.95) h = HOUSE.pad + 0.47;
	else if (hx >= 5.42 && hx < 6.47 && Math.abs(hz) < 1.05) h = HOUSE.pad + 0.24;
	const c = Math.cos(BRIDGE.yaw), s = Math.sin(BRIDGE.yaw);
	const bx = c * (x - BRIDGE.x) - s * (z - BRIDGE.z), bz = s * (x - BRIDGE.x) + c * (z - BRIDGE.z);
	if (Math.abs(bx) < BRIDGE.half + 0.3 && Math.abs(bz) < BRIDGE.width) h = Math.max(h ?? -1e9, bridgeArch(clamp(bx / BRIDGE.half, -1, 1)) + 0.06);
	for (const more of [decorFloor(x, z), island2Floor(x, z, y), farmFloor(x, z), millFloor(x, z)]) if (more !== null) h = Math.max(h ?? -1e9, more);
	return h;
}

/**
 * Light where there is something to light, instead of light everywhere: lamps under the veranda's eave and by the
 * door, the torii and the great tree lit from below, the bridge's landings, the farmhouse's porch and window, the
 * mill. (The path lanterns register their own in hamlet.ts; the stone lanterns and the hearth in renderer.ts.)
 */
function gardenLights() {
	const warm: Vec3 = [1, 0.58, 0.26];
	const lamp = (pos: Vec3, power: number, range: number, more: Partial<Parameters<typeof addLight>[0]> = {}) =>
		addLight({ pos, color: [warm[0] * power, warm[1] * power, warm[2] * power], range, ...more });
	lamp(CHOCHIN, 3.2, 7, { flicker: 0.15 });
	for (const z of [-4.6, 0, 4.6]) lamp(houseToWorld([4.3, FLOOR + 2.35, z]), 1.6, 6);
	// The shoji's glow on the veranda's boards and the garden before it, and the round window's at the back.
	for (const z of [-3.6, 3.6]) lamp(houseToWorld([3.6, FLOOR + 1.0, z]), 1.4, 5.5, { always: 0 });
	lamp(houseToWorld([-3.7, FLOOR + 1.6, 1.2]), 1.6, 5);
	// The torii from below, both sides; the great tree's crown from its foot.
	const up = (from: Vec3, to: Vec3, power: number, range: number, cone: number) => {
		const d = v3.norm(v3.sub(to, from));
		lamp(from, power, range, { dir: d, cone });
	};
	for (const s of [-1, 1]) up([TORII.x + s * 3.4, 0.35, TORII.z + 2.6], [TORII.x, 4.6, TORII.z], 9, 12, 0.72);
	up([TORII.x, 0.3, TORII.z - 3.2], [TORII.x, 4.8, TORII.z], 6, 11, 0.7);
	const tx = -27, tz = -21, ty = groundHeight(tx, tz);
	for (const [dx, dz] of [[7, 5], [-6, 6], [3, -8]]) up([tx + dx, groundHeight(tx + dx, tz + dz) + 0.3, tz + dz], [tx + dx * 0.2, ty + 17, tz + dz * 0.2], 14, 26, 0.78);
	// The bridge's landings, low.
	lamp([BRIDGE_SITE.ax + 0.9, groundHeight(BRIDGE_SITE.ax, BRIDGE_SITE.az) + 0.9, BRIDGE_SITE.az + 0.9], 2.2, 6);
	lamp([BRIDGE_SITE.bx - 0.9, groundHeight(BRIDGE_SITE.bx, BRIDGE_SITE.bz) + 0.9, BRIDGE_SITE.bz - 0.9], 2.2, 6);
}

/**
 * How many of the mesh's indices belong to the first island (set by buildArchitecture): the second island's come
 * after them. The sun's shadow map and the lake's mirror image only cover the first island, so those two passes stop
 * there.
 */
export const FIRST_ISLAND = { indices: 0 };

/** Everything built: one mesh. */
export function buildArchitecture(b: MeshBuilder) {
	addHouse(b);
	addTorii(b);
	LANTERNS.forEach(([x, z], i) => addLantern(b, x, z, i * 0.5));
	addBridge(b);
	b.transform = placement(0, 0, 0);
	buildHamlet(b);
	b.transform = placement(0, 0, 0);
	gardenLights();
	buildDecor(b);
	b.transform = placement(0, 0, 0);
	FIRST_ISLAND.indices = b.index.length;
	buildIsland2(b);
	b.transform = placement(0, 0, 0);
}
