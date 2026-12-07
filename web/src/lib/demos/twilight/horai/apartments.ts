// The block of flats on the second island (island2.ts calls in here): three storeys of five bays, balconies on the
// street side, access galleries and an open steel stair at the back. Every unit is a flat one can walk into, each
// somebody's:
//
//   ground      101 a young couple's (two bays)        102 an old couple's, in tatami (two)     the lobby (one)
//   first       201 a painter's studio (two)           203 lived in alone, at a desk (two)      204 a student's room (one)
//   second      301 a family's, with the children's and the parents' rooms (three)              302 a musician's (two)
//
// The shell is built as walls with real openings. The flats' insides and the lobby are a group of the mesh that the
// renderer draws only from near the block (GROUPS[].near) and leaves out of the sun's shadow pass (their shell casts
// it). Their lamps are lights of their own zone (lights.ts `zone`, common.glsl aptZone): they light only their own
// flat, and nothing from outside leaks in through a wall.
//
// Walking: aptFloor() gives the floors (ground, galleries, stair flights and landings, the flats' floors with their
// genkan a step lower, the balconies) and picks the one the walker is on by the walker's height; the walls and the
// furniture are solids that hold for one storey (`bottom`, `top`).
//
// Everything here is in the island's frame (island2.ts): u east, v south, y up from street level; a flat's own things
// in the flat's frame (see flat() below).

import { addLight } from './lights.ts';
import { MeshBuilder, addSphere, v3 } from './mesh.ts';
import { rbox, rotation, tag, translation, turned, within } from './shapes.ts';
import {
	CERAMIC, CLOTH, FILL, FLOOR, LEAF, LIGHT, METAL, PAPER, PLASTIC, ROOM, RUG, SHADE, TILE, WALL as WALLS, WICKER, WOOD,
	andon, art, backpack, ball, block, bonsai, books as bookRow, bottle, bowl, bx, calendar, can, card, carton, ceilingLight as dish, chopsticks, curtain, deskLamp, doorLeaf, floorLamp, folded, framed,
	daylight, floorIs, fruitBowl, glow, handset, hung, inRoom, keyboard, laptop, lean, mirror, monitor, monstera, mug, partition as wallRun, pendant, penCup, pile, plate, put, rb, rod, rubberPlant, rug, scaled, scroll, shoes,
	skinned, slidingPanel, soft, smooth, tableLamp, tatami, tb, television, tn, vase, wallClock, bin as binOf,
	type Skin
} from './interiors.ts';
import {
	amplifier, armchair, bathTub, bed, blocks, bunkBed, cabinet, canvas, chair, clothesRail, clutter, coatHooks, desk, dryingRack, easel, fridge, futon, goBoard, guitarOnStand, highChair, kitchen as kitchenRun,
	kotatsu, loftBed, lyingBook, microwave, musicStand, officeChair, paintThings, piano, radio, records, riceCooker, ringStack, satchel, shelving, sofa, speaker, spectacles, stool,
	table, tansu, teaSet, toilet, toyCar, toyTrain, trestleTable, turntable, umbrellaStand as umbrellaStandOf, walkingStick, zabuton, zaisu
} from './furniture.ts';
import { ISLAND2, island2Ground, type Vec3 } from './world.ts';
import { IMAT, ISLAND2_SOLIDS, pane, railing, downpipe } from './island2.ts';
import { acUnit, hedge } from './island2-street.ts';

const G = ISLAND2.ground;
const at = (u: number, y: number, v: number): Vec3 => [ISLAND2.x + u, G + y, ISLAND2.z + v];

/** The block: u 2.8..15.2, v 16 (the street side) .. 20.8 (the gallery side), 9 m high; five bays of 2.48 m. */
export const BLOCK = { u: 9, v: 18.4, hu: 6.2, hv: 2.4, h: 9, bay: 2.48 } as const;
const U0 = BLOCK.u - BLOCK.hu, U1 = BLOCK.u + BLOCK.hu, VN = BLOCK.v - BLOCK.hv, VS = BLOCK.v + BLOCK.hv;
const WALL = 0.15, PARTY = 0.08;
/** A storey's finished floor and ceiling; the genkan is a step down from the floor, the gallery a step below that. */
const FL = (k: number) => 3 * k + 0.45, CL = (k: number) => FL(k) + 2.4;
const GALLERY = (k: number) => 3 * k + 0.29;
const bayU = (k: number) => U0 + BLOCK.bay * k;
const bayMid = (k: number) => U0 + 1.25 + BLOCK.bay * k;
// The gallery and the stair tower behind the block.
const GV1 = 22.35, SU0 = 15.25, SU1 = 17.4, SMID = 16.38, SV0 = 18.0, SV1 = VS, LV0 = 16.95;
const MID = [1.72, 4.79];

/**
 * The units, every one a flat one can walk into: its number, storey, first bay and how many bays it has, the zone of
 * its lamps (common.glsl aptZone), its inside from x0 to x1 (u), and how wide the genkan inside its front door is.
 */
const UNITS = [
	{ no: 101, k: 0, bay: 0, n: 2, zone: 1 }, { no: 102, k: 0, bay: 2, n: 2, zone: 4 },
	{ no: 201, k: 1, bay: 0, n: 2, zone: 5 }, { no: 203, k: 1, bay: 2, n: 2, zone: 2 }, { no: 204, k: 1, bay: 4, n: 1, zone: 6 },
	{ no: 301, k: 2, bay: 0, n: 3, zone: 7 }, { no: 302, k: 2, bay: 3, n: 2, zone: 8 }
].map((f) => ({ ...f, x0: f.bay === 0 ? U0 + WALL : bayU(f.bay) + PARTY, x1: f.bay + f.n === 5 ? U1 - WALL : bayU(f.bay + f.n) - PARTY, gw: f.n === 1 ? 1.05 : 1.3 }));
type Unit = (typeof UNITS)[number];
const unit = (no: number) => UNITS.find((f) => f.no === no)!;
const unitAt = (k: number, bay: number) => UNITS.find((f) => f.k === k && bay >= f.bay && bay < f.bay + f.n);
const LOBBY = { k: 0, x0: bayU(4) + PARTY, x1: U1 - WALL, door: 13.9, half: 0.7 };
const IN_N = VN + WALL, IN_S = VS - WALL;
/** A flat's front door (u). */
const doorU = (f: { bay: number }) => bayMid(f.bay) - 0.55;
/** The open half of a balcony door that one can step through (the other leaf is slid behind the closed one). */
const balconyDoor = (bay: number): [number, number] => [bayMid(bay) - 0.1 - 0.85, bayMid(bay) - 0.1 + 0.85];

// -- solids --------------------------------------------------------------------------------------------------------

const solid = (u0: number, u1: number, v0: number, v1: number, bottom?: number, top?: number) =>
	ISLAND2_SOLIDS.push({
		kind: 'box', x: ISLAND2.x + (u0 + u1) / 2, z: ISLAND2.z + (v0 + v1) / 2, hx: Math.abs(u1 - u0) / 2, hz: Math.abs(v1 - v0) / 2, yaw: 0,
		bottom: bottom === undefined ? undefined : G + bottom, top: top === undefined ? undefined : G + top
	});
/** A wall along u from u0 to u1 (at v0..v1) for storey k, with gaps where one walks through. */
function wallSolid(u0: number, u1: number, v0: number, v1: number, k: number, gaps: [number, number][]) {
	let cur = u0;
	for (const [g0, g1] of [...gaps].sort((a, b) => a[0] - b[0])) {
		if (g0 > cur + 0.01) solid(cur, g0, v0, v1, k ? 3 * k : undefined, 3 * k + 3);
		cur = Math.max(cur, g1);
	}
	if (u1 > cur + 0.01) solid(cur, u1, v0, v1, k ? 3 * k : undefined, 3 * k + 3);
}
/** Furniture of storey k (heights from its floor). */
const thing = (k: number, u0: number, u1: number, v0: number, v1: number) => solid(u0, u1, v0, v1, k ? 3 * k : undefined, 3 * k + 3);

// -- floors --------------------------------------------------------------------------------------------------------

const inFlat = (f: { x0: number; x1: number }, u: number, v: number) => u > f.x0 - 0.05 && u < f.x1 + 0.05 && v > VN - 0.01 && v < VS + 0.01;
const inGenkan = (f: { x0: number; gw: number }, u: number, v: number) => u < f.x0 + f.gw && v > IN_S - 0.9;

/**
 * The floor under (u, v) around the block, relative to street level, or null away from it. Several floors lie over
 * one another here (the ground, the galleries, the flights of the stair): the walker stands on the highest one it can
 * step onto from where its feet are (`y`, relative too); without `y`, the lowest.
 */
export function aptFloor(u: number, v: number, y?: number): number | null {
	if (u < U0 - 0.6 || u > SU1 + 0.25 || v < VN - 1.3 || v > GV1 + 0.15) return null;
	const c: number[] = [];
	// Ground level: the apron along the back, the lobby, flat 101, the terrace step, the lawn.
	// (A flat's floor, with its genkan a step lower.)
	const flatFloor = (k: number) => {
		const f = UNITS.find((x) => x.k === k && inFlat(x, u, v));
		return f && inGenkan(f, u, v) ? FL(k) - 0.15 : FL(k);
	};
	if (v >= VS && u >= U0 && u <= SU1) c.push(0.15);
	else if (inFlat(LOBBY, u, v)) c.push(FL(0) - 0.15);
	else if (u > U0 && u < U1 && v > VN && v < VS) c.push(flatFloor(0));
	else if (v > VN - 0.5 && v <= VN && u > U0 + 0.2 && u < bayU(4) - 0.2) c.push(0.22);
	else c.push(island2Ground(ISLAND2.x + u, ISLAND2.z + v) - G);
	// The storeys above: galleries and landings, balconies, flat 203, the units' floors.
	for (const k of [1, 2]) {
		if (v >= VS && u >= U0 && u <= SU1) c.push(GALLERY(k));
		else if (v >= VN - 1.2 && v <= VN && u >= U0 && u <= U1) c.push(GALLERY(k));
		else if (u > U0 && u < U1 && v > VN && v < VS) c.push(flatFloor(k));
	}
	// The stair: up the east lane to a landing, back up the west lane to the next gallery.
	if (v > SV0 && v < SV1) {
		const s = (v - SV0) / (SV1 - SV0);
		if (u > SMID && u < SU1) c.push(0.15 + (1 - s) * (MID[0] - 0.15), GALLERY(1) + (1 - s) * (MID[1] - GALLERY(1)));
		else if (u > SU0 - 0.05 && u <= SMID) c.push(MID[0] + s * (GALLERY(1) - MID[0]), MID[1] + s * (GALLERY(2) - MID[1]));
	} else if (v >= LV0 - 0.05 && v <= SV0 && u > SU0 - 0.05 && u < SU1) c.push(...MID);
	if (y === undefined) return Math.min(...c);
	let best = -1e9;
	for (const h of c) if (h <= y + 0.6 && h > best) best = h;
	return best > -1e8 ? best : Math.min(...c);
}

// -- the shell -----------------------------------------------------------------------------------------------------

type Hole = [number, number, number, number];   // along0, along1, y0, y1
/**
 * A wall panel with openings: along `axis` ('v': the wall faces along v and runs along u) between a0 and a1, from y0 to
 * y1, its faces at `f0` and `f1` (v or u).
 */
export function holedWall(b: MeshBuilder, axis: 'u' | 'v', f0: number, f1: number, a0: number, a1: number, y0: number, y1: number, holes: Hole[], mat: number) {
	// One skin, not a stack of panels: the wall is cut into a grid by every hole's edges, and each cell that is not in
	// a hole gets its two faces; a cell's side is closed only where a hole or the wall's end is beside it. Neighbouring
	// cells share their corners exactly, so that no joint shows between them (panels with eased edges of their own
	// left a groove at every joint, thinner than a pixel from across the room: a dashed line along the wall).
	const cuts = (lo: number, hi: number, at: number[]) => [...new Set([lo, hi, ...at.filter((x) => x > lo + 0.005 && x < hi - 0.005)])].sort((p, q) => p - q);
	const xs = cuts(a0, a1, holes.flatMap((h) => [h[0], h[1]])), ys = cuts(y0, y1, holes.flatMap((h) => [h[2], h[3]]));
	const open = (i: number, j: number) => {
		if (i < 0 || j < 0 || i >= xs.length - 1 || j >= ys.length - 1) return true;
		const x = (xs[i] + xs[i + 1]) / 2, y = (ys[j] + ys[j + 1]) / 2;
		return holes.some((h) => x > h[0] && x < h[1] && y > h[2] && y < h[3]);
	};
	const at = (along: number, y: number, f: number): Vec3 => (axis === 'v' ? [along, y, f] : [f, y, along]);
	// A quad through four points in order, turned to face `out`.
	const face = (p: Vec3[], uv: [number, number][], out: Vec3) => {
		const n = v3.cross(v3.sub(p[1], p[0]), v3.sub(p[3], p[0]));
		if (v3.dot(n, out) >= 0) b.quad(p[0], p[1], p[2], p[3], mat, uv);
		else b.quad(p[0], p[3], p[2], p[1], mat, [uv[0], uv[3], uv[2], uv[1]]);
	};
	const t = Math.abs(f1 - f0);
	for (let j = 0; j < ys.length - 1; j++)
		for (let i = 0; i < xs.length - 1; i++) {
			if (open(i, j)) continue;
			const p0 = xs[i], p1 = xs[i + 1], ya = ys[j], yb = ys[j + 1];
			// (u across the wall from its start, v up from its foot: a pattern runs through the whole wall)
			const uv: [number, number][] = [[p0 - a0, ya - y0], [p1 - a0, ya - y0], [p1 - a0, yb - y0], [p0 - a0, yb - y0]];
			for (const f of [f0, f1]) face([at(p0, ya, f), at(p1, ya, f), at(p1, yb, f), at(p0, yb, f)], uv, at(0, 0, (f === f1) === (f1 > f0) ? 1 : -1));
			// The reveals: the wall's thickness, seen in a hole and at the wall's ends.
			for (const [di, dj] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
				if (!open(i + di, j + dj)) continue;
				const [q0, q1]: [number, number][] = di ? [[di < 0 ? p0 : p1, ya], [di < 0 ? p0 : p1, yb]] : [[p0, dj < 0 ? ya : yb], [p1, dj < 0 ? ya : yb]];
				const len = di ? yb - ya : p1 - p0;
				face([at(q0[0], q0[1], f0), at(q1[0], q1[1], f0), at(q1[0], q1[1], f1), at(q0[0], q0[1], f1)], [[0, 0], [0, len], [t, len], [t, 0]], at(di, dj, 0));
			}
		}
}

interface Opening { along: number; y0: number; w: number; hh: number; side: 1 | -1; kind: 'door' | 'window' | 'entry'; walk: boolean }

/**
 * The block's frames, sills and glass for one opening; for a unit nobody walks into, the room card behind the pane
 * (ROOM: interior mapping). A balcony door one walks through has one leaf slid behind the other.
 */
function frame(b: MeshBuilder, o: Opening) {
	const face = o.side < 0 ? VN : VS, z = face + o.side * 0.045, yc = o.y0 + o.hh / 2, { along: cu, w, hh } = o;
	for (const du of [-w / 2, w / 2]) rbox(b, [cu + du, yc, z], 0.035, hh / 2 + 0.035, 0.05, IMAT.METAL, 0.008);
	for (const dy of [-hh / 2, hh / 2]) rbox(b, [cu, yc + dy, z], w / 2 + 0.035, 0.035, 0.05, IMAT.METAL, 0.008);
	if (o.kind === 'entry') return;
	if (o.kind === 'window') rbox(b, [cu, o.y0 - 0.06, z + o.side * 0.04], w / 2 + 0.09, 0.025, 0.08, IMAT.CONCRETE, 0.008);
	// Inside the reveal: the sashes (two leaves, the meeting stiles a little apart in depth) and their glass.
	const glassAt = face - o.side * 0.04;
	if (o.walk && o.kind === 'door') {
		// One leaf closed, the other slid behind it: half the opening is clear.
		for (const [c0, dz] of [[cu - w / 4, 0], [cu - w / 4 + 0.06, -0.035]] as const) {
			for (const du of [-w / 4 + 0.02, w / 4 - 0.02]) rbox(b, [c0 + du, yc, glassAt + o.side * dz], 0.02, hh / 2 - 0.02, 0.02, IMAT.METAL, 0.005);
			for (const dy of [-hh / 2 + 0.03, hh / 2 - 0.03]) rbox(b, [c0, yc + dy, glassAt + o.side * dz], w / 4 - 0.02, 0.025, 0.02, IMAT.METAL, 0.005);
			pane([c0, yc, glassAt + o.side * dz], w / 4 - 0.03, hh / 2 - 0.04, 0.004);
		}
		return;
	}
	rbox(b, [cu, yc, glassAt], 0.02, hh / 2, 0.025, IMAT.METAL, 0.006);
	pane([cu, yc, glassAt], w / 2, hh / 2, 0.004);
	if (!o.walk) b.box([cu, yc, face - o.side * 0.1], w / 2, hh / 2, 0.003, IMAT.ROOM, 1, '', true);
}

/** The shell, the balconies, the gallery, the stair and the roof: the block as the street sees it. */
export function apartmentShell(b: MeshBuilder) {
	const { u, v, hu, hv, h } = BLOCK;
	const openings: Opening[] = [];
	for (let k = 0; k < 3; k++)
		for (let bay = 0; bay < 5; bay++) {
			const bu = bayMid(bay), flat = unitAt(k, bay);
			// The street side: a balcony door to each bay (the lobby: a high window).
			if (!flat) openings.push({ along: bu - 0.1, y0: FL(0) + 1.0, w: 1.7, hh: 1.1, side: -1, kind: 'window', walk: true });
			else openings.push({ along: bu - 0.1, y0: FL(k), w: 1.7, hh: 2.05, side: -1, kind: 'door', walk: true });
			// The gallery side: a window to each bay and each unit's front door in its first (the lobby: its entrance).
			if (!flat) openings.push({ along: LOBBY.door, y0: FL(0) - 0.15, w: 2 * LOBBY.half, hh: 2.2, side: 1, kind: 'entry', walk: true });
			else openings.push({ along: bu + 0.45, y0: 3 * k + 1.2, w: 0.9, hh: 1.0, side: 1, kind: 'window', walk: true });
			if (flat && bay === flat.bay) openings.push({ along: bu - 0.55, y0: FL(k) - 0.15, w: 0.84, hh: 2.0, side: 1, kind: 'entry', walk: true });
		}
	// The walls: the long ones with their openings, the ends blank; render outside, plaster inside the flats.
	const holes = (side: 1 | -1): Hole[] => openings.filter((o) => o.side === side).map((o) => [o.along - o.w / 2, o.along + o.w / 2, o.y0, o.y0 + o.hh]);
	holedWall(b, 'v', VN, VN + WALL, U0, U1, 0, h, holes(-1), IMAT.RENDER);
	holedWall(b, 'v', VS - WALL, VS, U0, U1, 0, h, holes(1), IMAT.RENDER);
	for (const e of [U0 + WALL / 2, U1 - WALL / 2]) b.box([e, h / 2, v], WALL / 2, h / 2, hv - WALL, IMAT.RENDER, 1, '', true);
	for (const o of openings) frame(b, o);
	// Slabs: the ground floor's raised base, each storey's floor, the roof (inside the walls, unseen but where open).
	b.box([u, (FL(0) - 0.16) / 2, v], hu - WALL, (FL(0) - 0.16) / 2, hv - WALL, IMAT.CONCRETE);
	for (const k of [1, 2]) b.box([u, (CL(k - 1) + FL(k) - 0.16) / 2, v], hu - WALL, (FL(k) - 0.16 - CL(k - 1)) / 2, hv - WALL, IMAT.CONCRETE);
	b.box([u, (CL(2) + h) / 2, v], hu - WALL, (h - CL(2)) / 2, hv - WALL, IMAT.CONCRETE);
	// The party walls between the units (and the lobby's).
	for (const [pu, k] of [...UNITS.filter((f) => f.bay > 0).map((f) => [bayU(f.bay), f.k]), [bayU(4), 0]])
		b.box([pu, (FL(k) + CL(k)) / 2, v], PARTY, (CL(k) - FL(k)) / 2, hv - WALL, IMAT.CONCRETE);
	// A plate with the block's name by the stair; the coping; a plinth of fair-faced concrete along the street.
	rbox(b, [U1 - 0.9, 1.6, VN - 0.045], 0.5, 0.16, 0.008, IMAT.PLATE, 0.006);
	rbox(b, [u, h + 0.12, v], hu + 0.25, 0.12, hv + 0.25, IMAT.CONCRETE, 0.03);
	b.box([u, 0.2, VN - 0.02], hu, 0.22, 0.03, IMAT.CONCRETE);
	// Joints: a drip groove under each slab's line, steel angles on the corners.
	for (const k of [1, 2]) for (const side of [-1, 1]) rbox(b, [u, 3 * k + 0.02, (side < 0 ? VN : VS) + side * 0.012], hu, 0.02, 0.014, IMAT.CONCRETE, 0.006);
	for (const cu of [U0, U1]) for (const cv of [VN, VS]) rbox(b, [cu + (cu === U0 ? -0.012 : 0.012), h / 2, cv + (cv === VN ? -0.012 : 0.012)], 0.045, h / 2, 0.045, IMAT.RENDER, 0.012);

	// The balconies (the street side): a slab and a railing per storey, screens between flats, air-conditioners, washing.
	const cloth = [IMAT.WHITE, IMAT.BLUE, IMAT.RED, IMAT.YELLOW];
	for (let k = 0; k < 3; k++) {
		const y = 3 * k + 0.22, front = VN;
		if (k > 0) rbox(b, [u, y, front - 0.6], hu - 0.1, 0.07, 0.6, IMAT.CONCRETE, 0.015);
		railing(b, [[U0 + 0.15, y + 0.07, front - 1.15], [U1 - 0.15, y + 0.07, front - 1.15]], 1.05);
		for (let bay = 0; bay < 5; bay++) {
			const bu = bayMid(bay);
			// (A screen where one unit's balcony ends and the next one's begins.)
			if (bay === 0 ? k > 0 : unitAt(k, bay)?.bay === bay || !unitAt(k, bay)) b.box([bu - 1.22, y + 0.6, front - 0.6], 0.03, 0.55, 0.58, IMAT.CONCRETE);
			acUnit(b, [bu + 0.7, y + 0.1, front - 0.28], Math.PI, 0.9);   // (island2-street.ts: its fan towards the street)
			if ((bay + k) % 2 === 0) {
				b.tube([[bu - 1.0, y + 1.75, front - 0.95], [bu + 0.2, y + 1.75, front - 0.95]], [0.012, 0.012], 6, IMAT.METAL);
				for (let n = 0; n < 3; n++) b.box([bu - 0.75 + n * 0.4, y + 1.42, front - 0.95], 0.15, 0.3 - 0.06 * n, 0.006, cloth[(bay + k + n) % 4]);
			}
			if ((bay * 3 + k) % 4 === 1) for (let n = 0; n < 2; n++) {
				rbox(b, [bu - 0.6 + n * 0.4, y + 0.2, front - 1.0], 0.11, 0.1, 0.11, IMAT.CONCRETE, 0.02);
				hedge(b, [bu - 0.6 + n * 0.4, y + 0.47, front - 1.0], 0.14, 0.19, 0.14, IMAT.FOLIAGE);
			}
		}
		if (k > 0) addLight({ pos: at(u - 3 + k * 2.5, 3 * k + 1.6, front - 1.4), color: [1.8, 1.25, 0.7], range: 5, always: 1 });
	}
	// The ground-floor flats' terrace: a concrete step down from the balcony doors.
	rbox(b, [(U0 + bayU(4)) / 2, 0.11, VN - 0.25], (bayU(4) - U0) / 2 - 0.25, 0.11, 0.25, IMAT.CONCRETE, 0.012);

	// The back: a concrete apron along the ground floor, a gallery to each storey above, lamps under each.
	rbox(b, [(U0 + SU1) / 2, 0.075, (VS + GV1) / 2], (SU1 - U0) / 2, 0.075, (GV1 - VS) / 2, IMAT.CONCRETE, 0.012);
	for (const k of [1, 2]) {
		const y = GALLERY(k) - 0.07;
		rbox(b, [(U0 + SU1) / 2, y, (VS + GV1) / 2], (SU1 - U0) / 2, 0.07, (GV1 - VS) / 2, IMAT.CONCRETE, 0.015);
		// A concrete upstand with a steel rail on it along the open edge, as galleries have.
		rbox(b, [(U0 + SU1) / 2, y + 0.42, GV1 - 0.05], (SU1 - U0) / 2, 0.35, 0.05, IMAT.RENDER, 0.012);
		railing(b, [[U0, y + 0.77, GV1 - 0.05], [SU1, y + 0.77, GV1 - 0.05]], 0.35);
		railing(b, [[U0, y + 0.07, GV1 - 0.05], [U0, y + 0.07, VS]], 1.1);
		for (const lu of [5.2, 10.1, 14.4]) {
			b.box([lu, 3 * k - 0.06, VS + 0.5], 0.22, 0.03, 0.07, IMAT.PANEL);
			addLight({ pos: at(lu, 3 * k - 0.3, VS + 0.7), color: [1.3, 1.4, 1.5], range: 4.5 });
		}
	}
	b.box([14.4, 2.94, VS + 0.5], 0.22, 0.03, 0.07, IMAT.PANEL);
	// The stair: steel flights with chequer-plate treads, two to a storey round a landing, posts and rails.
	const flight = (lane: number, va: number, vb: number, ya: number, yb: number) => {
		const n = 9, cu = lane > 0 ? (SMID + SU1) / 2 : (SU0 + SMID) / 2, hw = (SU1 - SMID) / 2 - 0.04;
		for (const s of [-1, 1]) b.beam([[cu + s * hw, ya - 0.12, va], [cu + s * hw, yb - 0.12, vb]], 0.012, 0.13, IMAT.METAL, [1, 0, 0]);
		for (let i = 0; i < n; i++) {
			const t = (i + 0.5) / n, yy = ya + (yb - ya) * ((i + 1) / n) - 0.012;
			b.box([cu, yy, va + (vb - va) * t], hw - 0.01, 0.012, Math.abs(vb - va) / n / 2 + 0.01, IMAT.DECK);
		}
		const ru = lane > 0 ? SU1 - 0.03 : SU0 + 0.03;
		railing(b, [[ru, ya, va], [ru, yb, vb]], 0.95);
	};
	flight(1, SV1, SV0, 0.15, MID[0]);
	flight(-1, SV0, SV1, MID[0], GALLERY(1));
	flight(1, SV1, SV0, GALLERY(1), MID[1]);
	flight(-1, SV0, SV1, MID[1], GALLERY(2));
	for (const my of MID) {
		rbox(b, [(SU0 + SU1) / 2, my - 0.04, (LV0 + SV0) / 2], (SU1 - SU0) / 2, 0.04, (SV0 - LV0) / 2, IMAT.DECK, 0.01);
		railing(b, [[SU0, my, LV0 + 0.03], [SU1 - 0.03, my, LV0 + 0.03], [SU1 - 0.03, my, SV0]], 1.0);
	}
	// (The divider between the lanes: a steel sheet balustrade the height of a rail.)
	b.box([SMID, (GALLERY(2) + 1.0) / 2, (SV0 + SV1) / 2], 0.012, (GALLERY(2) + 1.0) / 2, (SV1 - SV0) / 2, IMAT.METAL);
	for (const [pu, pv] of [[SU0, LV0], [SU1, LV0], [SU1, GV1], [SU0, SV0 + 0.02]]) b.tube([[pu, 0, pv], [pu, GALLERY(2) + 1.1, pv]], [0.05, 0.05], 10, IMAT.METAL);

	// The roof: a tank on a steel stand, an aerial, a parapet rail; downpipes at the corners.
	const tu = u - 2.5;
	for (const du of [-0.7, 0.7]) for (const dv of [-0.7, 0.7]) b.tube([[tu + du, h + 0.24, v + dv], [tu + du * 0.85, h + 1.3, v + dv * 0.85]], [0.035, 0.035], 8, IMAT.METAL);
	b.tube([[tu, h + 1.3, v], [tu, h + 2.5, v], [tu, h + 2.72, v]], [0.82, 0.82, 0.3], 28, IMAT.METAL, { capEnd: true });
	b.tube([[u + 3.6, h + 0.24, v + 0.8], [u + 3.6, h + 3.4, v + 0.8]], [0.025, 0.018], 8, IMAT.METAL);
	for (let n = 0; n < 5; n++) b.tube([[u + 3.6 - 0.45 + n * 0.03, h + 2.3 + n * 0.24, v + 0.8], [u + 3.6 + 0.45 - n * 0.03, h + 2.3 + n * 0.24, v + 0.8]], [0.008, 0.008], 5, IMAT.METAL);
	railing(b, [[U0, h + 0.24, VN], [U1, h + 0.24, VN], [U1, h + 0.24, VS], [U0, h + 0.24, VS], [U0, h + 0.24, VN]], 0.6);
	downpipe(b, U0 + 0.3, VN - 0.03, h, [0, -0.12]);
	downpipe(b, U0 + 0.3, VS + 0.03, h, [0, 0.12]);

	// What stops the walker. On every storey the long walls (open at the open half of each balcony door, at the units'
	// front doors and at the lobby's entrance), the ends, the walls between the units and the screens between their
	// balconies; the balconies' railing at every level.
	const openHalf = (bay: number): [number, number] => [bayMid(bay) - 0.1, bayMid(bay) + 0.75];
	for (let k = 0; k < 3; k++) {
		const here = UNITS.filter((f) => f.k === k);
		wallSolid(U0, U1, VN - 0.05, VN + WALL, k, here.flatMap((f) => Array.from({ length: f.n }, (_, j) => openHalf(f.bay + j))));
		wallSolid(U0, U1, VS - WALL, VS + 0.05, k, [
			...here.map((f) => [doorU(f) - 0.42, doorU(f) + 0.42] as [number, number]),
			...(k ? [] : [[LOBBY.door - LOBBY.half + 0.05, LOBBY.door + LOBBY.half - 0.05] as [number, number]])
		]);
		for (const e of [U0, U1 - WALL]) thing(k, e, e + WALL, VN, VS);
		for (const f of here) {
			if (f.bay === 0) continue;
			thing(k, bayU(f.bay) - PARTY, bayU(f.bay) + PARTY, VN, VS);
			thing(k, bayU(f.bay) - 0.06, bayU(f.bay) + 0.06, VN - 1.15, VN - 0.05);
		}
	}
	thing(0, bayU(4) - PARTY, bayU(4) + PARTY, VN, VS);
	thing(0, bayU(4) - 0.06, U1, VN - 1.15, VN - 0.05);
	solid(U0, U1, VN - 1.25, VN - 1.1);
	// The galleries' upstands and their ends; the stair's rails, the divider between its lanes, what is under a flight.
	solid(U0 - 0.1, SU1 + 0.1, GV1 - 0.1, GV1 + 0.05, 2.5);
	solid(U0 - 0.1, U0, VS, GV1, 2.5);
	solid(SU1 - 0.05, SU1 + 0.1, LV0 - 0.05, GV1);
	solid(SU0 - 0.1, SU1 + 0.1, LV0 - 0.1, LV0);
	solid(SMID - 0.05, SMID + 0.05, SV0, SV1);
	solid(SU0 - 0.1, SMID, SV0, SV1, undefined, MID[0]);
}

// -- inside ----------------------------------------------------------------------------------------------------------

/** Materials of the interiors (materials-island2.glsl): floorboards, wallpaper, genkan tiles, steel, two cloths, screens, card. */
const M = { FLOOR: 92, PAPER: 93, TILE: 94, STEEL: 95, CLOTH: 96, CLOTH2: 97, SCREEN: 98, CARD: 99 } as const;

/** A box tagged with a variant (colour) of its material. */
function vbox(b: MeshBuilder, c: Vec3, hx: number, hy: number, hz: number, mat: number, variant: number, r = 0.01) {
	const from = b.vertexCount;
	rbox(b, c, hx, hy, hz, mat, r);
	tag(b, from, variant);
}

/**
 * The lobby: a tiled floor; along the west wall the letter boxes, eight steel doors in a frame on legs (each with
 * its hooded slot, its name in a holder, a cam lock, its hinges), two parcel lockers under them and a bin for what
 * nobody wants; along the east wall a cork notice board in an aluminium frame, the fire extinguisher on its bracket
 * under its sign, a bench of oak slats on a steel frame; a rubber plant by the window, a clock, the entrance mat.
 * Built in the lobby's own frame: x east from its west wall, z south from the window wall, y up from its floor.
 */
function lobby(b: MeshBuilder) {
	const { k, x0, x1 } = LOBBY, y = FL(0) - 0.15, zone = 3;
	b.box([(x0 + x1) / 2, y - 0.012, (IN_N + IN_S) / 2], (x1 - x0) / 2, 0.012, (IN_S - IN_N) / 2, M.TILE, 1, 'y-');
	b.box([(x0 + x1) / 2, CL(0) - 0.012, (IN_N + IN_S) / 2], (x1 - x0) / 2, 0.012, (IN_S - IN_N) / 2, M.PAPER, 1, 'y+');
	const w = bayMid(4) - 0.1;
	holedWall(b, 'v', IN_N, IN_N + 0.012, x0, x1, y - 0.1, CL(0) + 0.02, [[w - 0.85, w + 0.85, FL(0) + 1.0, FL(0) + 2.1]], M.PAPER);
	holedWall(b, 'v', IN_S - 0.012, IN_S, x0, x1, y - 0.1, CL(0) + 0.02, [[LOBBY.door - LOBBY.half, LOBBY.door + LOBBY.half, y, y + 2.2]], M.PAPER);
	for (const x of [x0 + 0.006, x1 - 0.006]) b.box([x, (y + CL(0)) / 2, (IN_N + IN_S) / 2], 0.006, (CL(0) - y) / 2 + 0.02, (IN_S - IN_N) / 2, IMAT.CONCRETE);
	const W = x1 - x0, D = IN_S - IN_N, H = CL(0) - y, half = Math.PI / 2;
	inRoom({ solids: ISLAND2_SOLIDS, zone, top: G + 3 }, () => within(b, translation(x0, y, IN_N), () => {
		floorIs(b, 'tile', 0, W, 0, D);
		daylight(b, [w - x0, 1.7, 0], [0, 0, 1], 1.65, 1.05);
		daylight(b, [LOBBY.door - x0, 1.1, D], [0, 0, -1], 1.3, 2.1, 0.6);
		// A skirting of dark vinyl round the walls (not across the door); a sill under the window.
		for (const [xa, xb] of [[0.012, LOBBY.door - x0 - LOBBY.half - 0.05], [LOBBY.door - x0 + LOBBY.half + 0.05, W - 0.012]]) rb(b, PLASTIC.dark, [(xa + xb) / 2, 0.04, D - 0.018], (xb - xa) / 2, 0.04, 0.006, 0.003);
		rb(b, PLASTIC.dark, [W / 2, 0.04, 0.018], W / 2 - 0.012, 0.04, 0.006, 0.003);
		for (const x of [0.018, W - 0.018]) rb(b, PLASTIC.dark, [x, 0.04, D / 2], 0.006, 0.04, D / 2 - 0.012, 0.003);
		rb(b, WOOD.white, [w - x0, 1.135, 0.06], 0.9, 0.014, 0.06, 0.006);

		// The letter boxes, their backs to the west wall.
		put(b, 0.014, 0, D / 2 - 0.35, half, () => {
			const BW = 0.45, BH = 0.3, COLS = 4, ROWS = 2, wide = COLS * BW + 0.04, y0 = 0.86, deep = 0.3;
			// (the carcass: a steel box on four legs with a kick rail; a face frame, every opening rebated)
			rb(b, METAL.steel, [0, y0 + ROWS * BH / 2, deep / 2], wide / 2, ROWS * BH / 2 + 0.02, deep / 2, 0.006);
			rb(b, METAL.steel, [0, y0 + ROWS * BH + 0.03, deep / 2 + 0.005], wide / 2 + 0.01, 0.012, deep / 2 + 0.01, 0.005);
			for (const sx of [-1, 1]) for (const z of [0.04, deep - 0.04]) rb(b, METAL.black, [sx * (wide / 2 - 0.03), (y0 - 0.02) / 2, z], 0.016, (y0 - 0.02) / 2, 0.016, 0.004, 0.8);
			for (const sx of [-1, 1]) rb(b, METAL.black, [sx * (wide / 2 - 0.03), 0.09, deep / 2], 0.012, 0.012, deep / 2 - 0.05, 0.004);
			rb(b, METAL.black, [0, 0.09, deep - 0.04], wide / 2 - 0.04, 0.012, 0.012, 0.004);
			for (let r = 0; r < ROWS; r++)
				for (let c = 0; c < COLS; c++) {
					const cx = (c - (COLS - 1) / 2) * BW, cy = y0 + (r + 0.5) * BH, n = (ROWS - 1 - r) * COLS + c;
					put(b, cx, cy, deep, 0, () => {
						// the door, a little proud of the frame; its edges folded
						rb(b, n % 4 === 2 ? METAL.alu : METAL.steel, [0, 0, 0.007], BW / 2 - 0.007, BH / 2 - 0.007, 0.007, 0.004);
						// the slot under its hood, a flap behind it
						rb(b, METAL.steel, [0, 0.085, 0.022], BW / 2 - 0.035, 0.008, 0.012, 0.004);
						rb(b, PLASTIC.black, [0, 0.066, 0.0146], BW / 2 - 0.04, 0.011, 0.0006, 0.0004);
						lean(b, 0, 0.076, 0.0152, 0, 0.16, () => rb(b, METAL.alu, [0, -0.01, 0], BW / 2 - 0.044, 0.01, 0.0008, 0.0005));
						// the name in its holder: a pressed frame, a card behind clear film
						rb(b, METAL.alu, [-0.045, -0.035, 0.0152], 0.085, 0.026, 0.0012, 0.001);
						// (the n-th of the sheet's names: the card's u carries the number, materials-interiors.glsl)
						skinned(b, [ROOM.LABEL, 8], (m) => b.quad([-0.123, -0.055, 0.0168], [0.033, -0.055, 0.0168], [0.033, -0.015, 0.0168], [-0.123, -0.015, 0.0168], m, [[n, 0], [n + 0.998, 0], [n + 0.998, 1], [n, 1]]));
						// the lock: a cam lock's face with its keyway; beside it the pull
						within(b, [translation(0.115, -0.035, 0.014), rotation('x', half)], () => {
							tn(b, METAL.chrome, [0, 0, 0], smooth([[0.013, 0], [0.013, 0.004], [0.009, 0.007], [0, 0.007]]), 20);
							rb(b, PLASTIC.black, [0, 0.0072, 0], 0.0014, 0.0005, 0.006, 0.0003);
						});
						tb(b, METAL.chrome, [[0.06, -0.085, 0.014], [0.06, -0.085, 0.03], [0.1, -0.085, 0.03], [0.1, -0.085, 0.014]], 0.004, 8);
						// two hinges on the left edge
						for (const hy of [-0.08, 0.08]) rod(b, METAL.steel, [-BW / 2 + 0.006, hy - 0.02, 0.015], [-BW / 2 + 0.006, hy + 0.02, 0.015], 0.005, 10);
						// (in some the paper still sticks out of the slot: folded, sagging under its own weight)
						if (n % 3 === 1) lean(b, 0.01, 0.066, 0.012, 0, 1.36, () => {
							rb(b, PAPER.news, [0, 0.035, 0.002], 0.11, 0.045, 0.004, 0.003);
							rb(b, n % 2 ? PAPER.magazine : PAPER.page, [0.012, 0.03, 0.0075], 0.09, 0.04, 0.002, 0.0015);
						});
					});
				}
			// Under them two parcel lockers: a wide door each, a keypad, a handle, a number.
			for (const sx of [-1, 1]) put(b, sx * 0.47, 0.5, deep - 0.04, 0, () => {
				rb(b, METAL.steel, [0, 0, -0.1], 0.44, 0.2, 0.14, 0.006);
				rb(b, METAL.alu, [0, 0, 0.045], 0.425, 0.185, 0.006, 0.004);
				rb(b, PLASTIC.dark, [0.3, 0.06, 0.053], 0.06, 0.075, 0.003, 0.003);
				card(b, [ROOM.KEYS, 2], [0.3, 0.05, 0.0565], 0.045, 0.055);
				card(b, [ROOM.SCREEN, 1], [0.3, 0.115, 0.0565], 0.045, 0.012);
				tb(b, METAL.chrome, [[0.2, -0.1, 0.051], [0.2, -0.1, 0.075], [0.38, -0.1, 0.075], [0.38, -0.1, 0.051]], 0.006, 8);
				card(b, [ROOM.LABEL, 12], [-0.2, 0.1, 0.0515], 0.12, 0.04);
			});
			block(b, -wide / 2 - 0.02, wide / 2 + 0.02, 0, deep + 0.03);
		});
		// (what comes with the post and nobody reads goes into the bin beside them; a parcel that did not fit)
		binOf(b, 0.2, D / 2 + 0.85);
		carton(b, 0.3, 0, D / 2 - 1.55, 0.2, 0.2, 0.14, 0.16);
		put(b, 0.3, 0.28, D / 2 - 1.55, 0.2, () => card(b, [ROOM.LABEL, 12], [0.03, 0.0008, 0.02], 0.09, 0.05, 'y'));

		// The east wall: the board, the extinguisher, the bench.
		put(b, W - 0.014, 0, D / 2 - 0.35, -half, () => {
			// the notice board: cork in an aluminium frame, notices pinned at their corners
			rb(b, WICKER.natural, [0, 1.52, 0.012], 0.62, 0.42, 0.01, 0.003);
			for (const sy of [-1, 1]) rb(b, METAL.alu, [0, 1.52 + sy * 0.425, 0.016], 0.635, 0.014, 0.014, 0.004);
			for (const sx of [-1, 1]) rb(b, METAL.alu, [sx * 0.628, 1.52, 0.016], 0.014, 0.425, 0.014, 0.004);
			const notes: [number, number, number, number, number][] = [[-0.44, 1.6, 0.105, 0.148, 0.03], [-0.2, 1.56, 0.105, 0.148, -0.04], [0.06, 1.63, 0.105, 0.148, 0.02], [0.33, 1.58, 0.105, 0.148, -0.02], [-0.33, 1.3, 0.09, 0.064, 0.05], [0.0, 1.27, 0.148, 0.105, -0.03], [0.42, 1.28, 0.074, 0.105, 0.06]];
			notes.forEach(([nx, ny, hw, hh, roll], i) => lean(b, nx, ny, 0.0225 + i * 0.0006, 0, 0, () => {
				rb(b, i === 4 ? PAPER.note : PAPER.page, [0, 0, -0.0004], hw, hh, 0.0004, 0.0002);
				if (i !== 4) card(b, [ROOM.LABEL, i === 5 ? 11 : 9], [0, 0, 0.0002], hw, hh);
				for (const sx of [-1, 1]) ball(b, [PLASTIC.red, PLASTIC.blue, PLASTIC.yellow, PLASTIC.green][(i + (sx > 0 ? 1 : 0)) % 4], [sx * (hw - 0.012), hh - 0.012, 0.004], 0.005, 0.005, 0.004, 1);
			}, roll));
			// the bench: three oak slats on a frame of bent steel tube, rubber feet
			for (const dz of [-0.12, 0, 0.12]) rb(b, WOOD.oak, [0, 0.44, 0.22 + dz], 0.72, 0.016, 0.052, 0.008);
			for (const sx of [-1, 1]) {
				tb(b, METAL.black, [[sx * 0.56, 0.012, 0.07], [sx * 0.56, 0.4, 0.07], [sx * 0.56, 0.42, 0.09], [sx * 0.56, 0.42, 0.35], [sx * 0.56, 0.4, 0.37], [sx * 0.56, 0.012, 0.37]], 0.014, 12);
				for (const z of [0.07, 0.37]) tn(b, PLASTIC.black, [sx * 0.56, 0, z], [[0.02, 0], [0.02, 0.012], [0.014, 0.016]], 14);
			}
			tb(b, METAL.black, [[-0.56, 0.2, 0.37], [0.56, 0.2, 0.37]], 0.01, 10);
			block(b, -0.75, 0.75, 0, 0.42);
		});
		put(b, W - 0.014, 0, D / 2 + 1.25, -half, () => {
			// the extinguisher: a red cylinder with its neck ring, valve, lever and pin, a hose clipped to its side, a
			// gauge; it hangs on a bracket, a sign over it and the card of its last inspection tied to its neck
			rb(b, METAL.steel, [0, 0.55, 0.01], 0.05, 0.16, 0.004, 0.003);
			tn(b, METAL.red, [0, 0.2, 0.09], smooth([[0.05, 0], [0.066, 0.006], [0.07, 0.02], [0.07, 0.36], [0.06, 0.42], [0.03, 0.46], [0.022, 0.48]]), 28);
			tn(b, METAL.black, [0, 0.2, 0.09], [[0.064, -0.012], [0.072, -0.01], [0.072, 0.01], [0.066, 0.012]], 28);
			tn(b, METAL.brass, [0, 0.68, 0.09], [[0.022, 0], [0.024, 0.01], [0.02, 0.035], [0.012, 0.04]], 16);
			rb(b, METAL.black, [0, 0.735, 0.12], 0.012, 0.006, 0.055, 0.004);
			lean(b, 0, 0.75, 0.09, 0, -0.25, () => rb(b, METAL.black, [0, 0.012, 0.035], 0.012, 0.005, 0.06, 0.004));
			tb(b, METAL.steel, [[0.03, 0.73, 0.1], [0.045, 0.74, 0.1], [0.045, 0.72, 0.1]], 0.0025, 6);
			within(b, [translation(-0.03, 0.7, 0.115), rotation('x', half)], () => { tn(b, METAL.steel, [0, 0, 0], [[0.016, 0], [0.016, 0.008], [0.012, 0.01]], 16); tn(b, PLASTIC.white, [0, 0.0085, 0], [[0.013, 0], [0, 0.0002]], 16); });
			tb(b, PLASTIC.black, [[0.02, 0.69, 0.09], [0.075, 0.7, 0.09], [0.088, 0.62, 0.09], [0.086, 0.36, 0.09], [0.082, 0.3, 0.09]], [0.008, 0.008, 0.008, 0.008, 0.011], 10);
			rb(b, METAL.steel, [0.078, 0.45, 0.09], 0.012, 0.012, 0.014, 0.003);
			card(b, [ROOM.LABEL, 12], [0, 0.42, 0.1608], 0.045, 0.06);
			rb(b, PLASTIC.red, [0, 1.2, 0.006], 0.09, 0.09, 0.003, 0.002);
			card(b, [ROOM.LABEL, 12], [0, 1.17, 0.0095], 0.07, 0.03);
			block(b, -0.12, 0.12, 0, 0.18);
		});
		// By the window: a rubber plant in a glazed pot; a watering can beside it. On the window wall a clock.
		rubberPlant(b, W - 0.42, 0.36, { h: 1.35, pot: CERAMIC.stone, seed: 9 });
		block(b, W - 0.62, W - 0.2, 0.16, 0.56);
		put(b, 0.5, 0, 0.3, 0.7, () => {
			tn(b, METAL.enamel, [0, 0, 0], smooth([[0.07, 0], [0.085, 0.01], [0.09, 0.17], [0.075, 0.2], [0.06, 0.2]]), 24);
			tb(b, METAL.enamel, [[0.08, 0.06, 0], [0.16, 0.14, 0], [0.24, 0.22, 0]], [0.014, 0.01, 0.008], 10);
			tb(b, METAL.enamel, [[-0.08, 0.16, 0], [-0.15, 0.15, 0], [-0.16, 0.08, 0], [-0.085, 0.05, 0]], 0.007, 8);
		});
		put(b, 0.6, 0, 0.014, 0, () => wallClock(b, 0, 2.05, 0.14));
		// The mat inside the door (coir, in a frame let into the tiles); an umbrella stand; the light.
		rug(b, RUG.coir, LOBBY.door - x0, D - 0.55, 1.2, 0.7);
		umbrellaStandOf(b, W - 0.26, D - 0.42);
		block(b, W - 0.4, W - 0.12, D - 0.56, D - 0.28);
		dish(b, W / 2, H - 0.024, D / 2, { cool: true, power: 2.2, range: 4.8, r: 0.3 });
		// (a switch by the door, and over the door the green running man's sign without the man: an exit lamp)
		put(b, LOBBY.door - x0 - LOBBY.half - 0.3, 0, D - 0.014, Math.PI, () => {
			rb(b, PLASTIC.white, [0, 1.2, 0.005], 0.035, 0.06, 0.005, 0.003);
			rb(b, PLASTIC.white, [0, 1.2, 0.0115], 0.012, 0.022, 0.002, 0.0015);
		});
		put(b, LOBBY.door - x0, 0, D - 0.014, Math.PI, () => {
			rb(b, PLASTIC.white, [0, 2.3, 0.02], 0.18, 0.06, 0.02, 0.006);
			rb(b, PLASTIC.green, [0, 2.3, 0.0405], 0.165, 0.047, 0.001, 0.0008);
			rb(b, SHADE.cool, [0.06, 2.3, 0.0418], 0.05, 0.012, 0.0006, 0.0004);
			rb(b, SHADE.cool, [-0.08, 2.3, 0.0418], 0.035, 0.03, 0.0006, 0.0004);
		});
	}));
	// An intercom panel outside; a canopy over the entrance with its own downlight.
	(() => {
		// (the intercom: a steel plate with the speaker's grille, a keypad, the camera's eye and a call button)
		const ix = LOBBY.door + LOBBY.half + 0.25, iy = y + 1.35, iz = VS + 0.041;
		rbox(b, [ix, iy, VS + 0.02], 0.1, 0.16, 0.02, IMAT.PLATE, 0.006);
		for (let k = 0; k < 5; k++) rbox(b, [ix, iy + 0.1 - k * 0.012, iz], 0.05, 0.003, 0.002, IMAT.RUBBER, 0.001);
		for (let k = 0; k < 12; k++) rbox(b, [ix - 0.03 + (k % 3) * 0.03, iy - 0.01 - Math.floor(k / 3) * 0.028, iz + 0.002], 0.011, 0.01, 0.003, IMAT.METAL, 0.002);
		turned(b, [ix, iy + 0.13, iz - 0.004], [[0, 0.006], [0.012, 0.006], [0.014, 0.004], [0.014, 0]], 12, IMAT.RUBBER, { sx: 1 });
		rbox(b, [ix, iy - 0.135, iz + 0.002], 0.03, 0.012, 0.003, IMAT.RED, 0.002);
	})();
	rbox(b, [LOBBY.door, y + 2.45, VS + 0.6], 1.0, 0.05, 0.6, IMAT.CONCRETE, 0.01);
	b.box([LOBBY.door, y + 2.39, VS + 0.6], 0.1, 0.01, 0.1, IMAT.LAMP);
	addLight({ pos: at(LOBBY.door, y + 2.2, VS + 0.8), color: [1.6, 1.3, 0.9], range: 4.0, always: 1 });
	void k;
}

// -- the other flats: built from the kit (interiors.ts, furniture.ts), each in its own frame ----------------------------------
//
// A flat is built in a frame of its own: x east from its west wall, z south from the balcony wall, y up from its floor;
// DEPTH deep, as wide as its bays. flat() makes what they share (floor, ceiling and papered walls with the openings cut
// out, the genkan and the front door standing open on the gallery, a compact kitchen under the gallery window, the
// bathroom) and hands over to `furnish` for what makes it somebody's home.

const DEPTH = IN_S - IN_N, HC = 2.4, HALF = Math.PI / 2;

interface Finish {
	wall: Skin; floor: Skin; hall?: Skin; ceiling?: Skin; tile?: Skin; door?: Skin; kitchen?: Skin; kitchenTile?: Skin;
	/** The bathroom's box, from x to x (default: from 3.32 to the east wall); none in a flat of one bay, which builds its own. */
	bath?: [number, number];
}
interface Plan { W: number; doors: number[]; windows: number[]; entry: number }

/** A folding door of two leaves, pushed open against the jamb at (x, z): for a bathroom, where there is no room for a leaf to swing. */
function foldingDoor(b: MeshBuilder, x: number, z: number, yaw: number) {
	put(b, x, 0, z, yaw, () => {
		for (const [a, off] of [[1.25, 0], [-1.25, 0.2]] as const)
			within(b, [translation(off, 0, off ? 0.31 : 0), rotation('y', a)], () => {
				rb(b, PLASTIC.white, [0.165, 1.0, 0], 0.165, 0.98, 0.012, 0.004);
				bx(b, CERAMIC.acrylic, [0.165, 1.05, 0], 0.13, 0.8, 0.013);
			});
		rb(b, METAL.chrome, [0.2, 1.0, 0.32], 0.006, 0.06, 0.012, 0.003);
	});
}

/** A small basin on the wall behind z = 0, with its tap, a mirror and a tumbler. */
function wallBasin(b: MeshBuilder) {
	tn(b, CERAMIC.acrylic, [0, 0.72, 0.17], [...smooth([[0.03, 0], [0.11, 0.035], [0.16, 0.08], [0.17, 0.1]], 5), [0.168, 0.105], ...smooth([[0.16, 0.103], [0.12, 0.07], [0.06, 0.045], [0.02, 0.04]], 4)], 44, { sz: 0.85 });
	tb(b, METAL.chrome, [[0, 0.7, 0.1], [0, 0.45, 0.08], [0, 0.45, 0.0]], 0.016, 8);
	tn(b, METAL.chrome, [0, 0.82, 0.04], [[0.014, 0], [0.012, 0.03], [0.008, 0.04]], 10);
	tb(b, METAL.chrome, [[0, 0.85, 0.04], [0, 0.9, 0.05], [0, 0.9, 0.12], [0, 0.875, 0.135]], 0.007, 6);
	mirror(b, 0, 1.4, 0.2, 0.28, PLASTIC.white);
	rb(b, CERAMIC.acrylic, [0, 1.06, 0.045], 0.2, 0.006, 0.045, 0.004);
	tn(b, PLASTIC.sky, [0.12, 1.066, 0.045], [[0.026, 0], [0.03, 0.085], [0.027, 0.085], [0.025, 0.008]], 10);
	rod(b, PLASTIC.pink, [0.12, 1.07, 0.045], [0.14, 1.2, 0.04], 0.004, 5);
	bottle(b, -0.12, 1.066, 0.045, 0.022, 0.13, PLASTIC.white, PLASTIC.teal);
}

/** A bathroom in the box x0..x1 by z0..DEPTH: tiled, with a tub under the frosted window, a toilet, a basin, a towel rail; its door folded open. */
function bathRoom(b: MeshBuilder, x0: number, x1: number, wall: Skin, window: number, eastWall: boolean) {
	const z0 = DEPTH - 1.6, xm = (x0 + x1) / 2;
	wallRun(b, 'x', x0, z0, DEPTH, HC, [wall, TILE.creamWall], [[DEPTH - 1.5, DEPTH - 0.85]]);
	wallRun(b, 'z', z0, x0 - 0.05, x1, HC, [wall, TILE.creamWall]);
	if (eastWall) wallRun(b, 'x', x1, z0 - 0.05, DEPTH, HC, [TILE.creamWall, wall]);
	else bx(b, TILE.creamWall, [x1 - 0.016, HC / 2, (z0 + DEPTH) / 2], 0.004, HC / 2, (DEPTH - z0) / 2 - 0.05);
	skinned(b, TILE.creamWall, (m) => holedWall(b, 'v', DEPTH - 0.022, DEPTH - 0.013, x0 + 0.05, x1 - (eastWall ? 0.05 : 0.012), 0, HC, [[window - 0.45, window + 0.45, 0.75, 1.75]], m));
	bx(b, TILE.mosaic, [xm + 0.02, 0.004, (z0 + DEPTH) / 2 + 0.02], (x1 - x0) / 2 - 0.04, 0.004, (DEPTH - z0) / 2 - 0.04, 'y-');
	floorIs(b, 'tile', x0, x1, z0, DEPTH);
	bx(b, CERAMIC.acrylic, [window, 1.25, DEPTH + 0.012], 0.45, 0.5, 0.004);
	foldingDoor(b, x0, DEPTH - 1.5, -HALF);
	put(b, xm + 0.025, 0.008, DEPTH - 0.024, Math.PI, () => bathTub(b, x1 - x0 - (eastWall ? 0.14 : 0.1), 0.68));
	put(b, x0 + 0.62, 0.008, z0 + 0.05, 0, () => toilet(b));
	put(b, x1 - (eastWall ? 0.05 : 0.02), 0.008, z0 + 0.36, -HALF, () => wallBasin(b));
	put(b, x0 + 0.05, 0.008, DEPTH - 0.45, HALF, () => { rod(b, METAL.chrome, [-0.25, 1.15, 0.05], [0.25, 1.15, 0.05], 0.007, 6); hung(b, CLOTH.towel, 0, 0.4, 1.15, 0.05, 0.4, 0.3, 4); });
	rug(b, RUG.check, x0 + 0.5, DEPTH - 1.05, 0.45, 0.6, 0, 0.008);
	put(b, xm, HC, z0 + 0.8, 0, () => { tn(b, PLASTIC.white, [0, -0.012, 0], [[0.07, 0.012], [0.13, 0.012], [0.13, 0], [0.12, 0]], 24); tn(b, SHADE.cool, [0, -0.04, 0], [[0, 0], [0.1, 0.004], [0.12, 0.03]], 24); });
	glow(b, [xm, HC - 0.3, z0 + 0.8], LIGHT.lit(LIGHT.COOL, 1.0), 2.6);
}

/** What every flat has; then `furnish` in the flat's frame. */
function flat(b: MeshBuilder, f: Unit, fin: Finish, furnish: (p: Plan) => void) {
	const k = f.k, W = f.x1 - f.x0, gw = f.gw, D = DEPTH;
	const doors = Array.from({ length: f.n }, (_, j) => bayMid(f.bay + j) - 0.1 - f.x0);   // the balcony doors' centres
	const windows = doors.map((c) => c + 0.55), entry = doors[0] - 0.45, hall = fin.hall ?? fin.floor;
	inRoom({ solids: ISLAND2_SOLIDS, zone: f.zone, bottom: k ? G + 3 * k : undefined, top: G + 3 * k + 3 }, () => within(b, translation(f.x0, FL(k), IN_N), () => {
		floorIs(b, 'wood', 0, W, 0, D);
		floorIs(b, 'tile', 0, gw, D - 0.9, D + WALL, -0.15);
		// The floor: the rooms' part, the hall's along the kitchen, and the well of the genkan left out of it.
		bx(b, fin.floor, [W / 2, -0.08, 1.425], W / 2, 0.08, 1.425, 'y-');
		bx(b, hall, [W / 2, -0.08, (2.85 + D - 0.9) / 2], W / 2, 0.08, (D - 0.9 - 2.85) / 2, 'y-');
		bx(b, hall, [(gw + W) / 2, -0.08, D - 0.45], (W - gw) / 2, 0.08, 0.45, 'y-');
		bx(b, fin.ceiling ?? WALLS.ceiling, [W / 2, HC - 0.006, D / 2], W / 2, 0.006, D / 2, 'y+');
		skinned(b, fin.wall, (m) => {
			holedWall(b, 'v', 0, 0.012, 0, W, -0.2, HC + 0.02, doors.map((c) => [c - 0.85, c + 0.85, 0, 2.05]), m);
			holedWall(b, 'v', D - 0.012, D, 0, W, -0.2, HC + 0.02, [...windows.map((w) => [w - 0.45, w + 0.45, 0.75, 1.75] as Hole), [entry - 0.42, entry + 0.42, -0.15, 1.85]], m);
			for (const x of [0.006, W - 0.006]) b.box([x, HC / 2 - 0.08, D / 2], 0.006, HC / 2 + 0.1, D / 2, m);
		});
		for (const w of windows) rb(b, WOOD.white, [w, 0.742, D + 0.05], 0.46, 0.01, 0.07, 0.004);
		// The day comes in through the balcony doors, and a little through the gallery windows at the back.
		for (const c of doors) daylight(b, [c, 1.05, 0], [0, 0, 1], 1.6, 2.0);
		for (const w of windows) daylight(b, [w, 1.25, D], [0, 0, -1], 0.85, 0.95, 0.6);
		rb(b, WOOD.white, [0.02, 0.035, (D - 0.9) / 2], 0.006, 0.035, (D - 0.9) / 2, 0.003);
		// The genkan: tiles a step below the floor, an oak nosing to the step, a wall's end between it and the kitchen,
		// a shoe cupboard against that, a light; the front door, open on the gallery against its stop, its number by it.
		const gy = -0.15, gz = D - 0.9, vs = D + WALL;
		bx(b, fin.tile ?? TILE.slate, [gw / 2, gy - 0.004, D - 0.45], gw / 2, 0.004, 0.45, 'y-');
		rb(b, WOOD.oak, [gw / 2, -0.02, gz - 0.004], gw / 2, 0.022, 0.016, 0.007);
		wallRun(b, 'x', gw + 0.05, gz + 0.3, D, HC, [fin.wall, fin.wall]);
		bx(b, fin.wall, [gw + 0.012, gy / 2, D - 0.45], 0.013, -gy / 2, 0.45);
		put(b, gw / 2, HC, D - 0.45, 0, () => { tn(b, PLASTIC.white, [0, -0.012, 0], [[0.05, 0.012], [0.095, 0.012], [0.095, 0], [0.085, 0]], 24); tn(b, SHADE.warm, [0, -0.04, 0], [[0, 0], [0.07, 0.004], [0.085, 0.03]], 24); });
		glow(b, [gw / 2, HC - 0.3, D - 0.5], LIGHT.lit(LIGHT.NEUTRAL, 0.9), 2.7);
		for (const s of [-1, 1]) rb(b, METAL.alu, [entry + s * 0.44, gy + 1.0, vs + 0.04], 0.035, 1.05, 0.06, 0.006);
		rb(b, METAL.alu, [entry, gy + 2.06, vs + 0.04], 0.48, 0.035, 0.06, 0.006);
		// (The leaf is swung wide, most of the way back to the wall, so that the gallery stays clear to walk along; at
		// the block's west end it is hung on the other jamb, or it would stand out past the gallery's end.)
		const side = f.bay === 0 ? 1 : -1;
		within(b, [translation(entry + side * 0.42, gy, vs + 0.05), rotation('y', side > 0 ? -0.5 : -Math.PI + 0.5)], () => {
			rb(b, fin.door ?? METAL.enamel, [0.42, 1.0, 0], 0.42, 0.98, 0.022, 0.008);
			for (const s of [-1, 1]) tb(b, METAL.steel, [[0.76, 1.0, s * 0.022], [0.76, 1.0, s * 0.075], [0.66, 1.0, s * 0.075]], 0.009, 6);
			bx(b, METAL.steel, [0.42, 1.1, 0.024], 0.12, 0.02, 0.002);
		});
		rbox(b, [entry - side * 0.62, gy + 1.45, vs + 0.012], 0.06, 0.09, 0.008, IMAT.PLATE, 0.004);
		block(b, side > 0 ? entry + 0.4 : entry - 1.16, side > 0 ? entry + 1.16 : entry - 0.4, vs, vs + 0.46);
		if (fin.bath !== undefined || f.n > 1) {
			// The kitchen under the gallery window (the sink at the window, the hob under its extractor), the fridge with
			// the microwave on it; the bathroom beyond.
			const kw = 1.4, kc = gw + 0.12 + kw / 2;
			put(b, kc, 0, D - 0.012, Math.PI, () => kitchenRun(b, { w: kw, front: fin.kitchen ?? WOOD.white, tile: fin.kitchenTile ?? TILE.white, sink: 0.3, hob: -0.38, window: [kc - windows[0] - 0.45, kc - windows[0] + 0.45], seed: f.no }));
			put(b, kc + kw / 2 + 0.27, 0, D - 0.012, Math.PI, () => { fridge(b, { w: 0.48, h: 1.28, d: 0.52 }); microwave(b, 0, 1.29, 0.27, 0, PLASTIC.white); });
			const [bx0, bx1] = fin.bath ?? [3.32, W];
			bathRoom(b, bx0, bx1, fin.wall, windows[1], bx1 < W - 0.1);
		}
		furnish({ W, doors, windows, entry });
	}));
}

/** Curtains at a balcony door (centre c): a rail, and two panels drawn back, the eastern one clear of the half one walks through. */
function drapes(b: MeshBuilder, c: number, s: Skin) {
	rod(b, METAL.black, [c - 1.05, 2.2, 0.1], [c + 1.05, 2.2, 0.1], 0.008, 6);
	curtain(b, s, c - 1.02, 0.5, 2.19, 0.03, 0.1, 2.6, c);
	curtain(b, s, c + 0.82, 0.2, 2.19, 0.03, 0.1, 4, c * 3);
}

/** Flat 101, a young couple's: warm. Oak boards, a green sofa before the television, books, plants; the bedroom behind a sliding door. */
function flat101(b: MeshBuilder) {
	flat(b, unit(101), { wall: WALLS.cream, floor: FLOOR.oak, tile: TILE.terracotta, kitchen: WOOD.oak, door: METAL.enamel }, ({ W, doors }) => {
		const XP = 2.5, ZP = 2.85;
		wallRun(b, 'x', XP, 0.012, ZP, HC, [WALLS.cream, WALLS.sage], [[1.75, 2.55]]);
		wallRun(b, 'z', ZP, XP + 0.05, 3.27, HC, [WALLS.sage, WALLS.cream]);
		rb(b, WOOD.oak, [XP + 0.07, 1.0, 1.36], 0.014, 0.99, 0.4, 0.005);
		// The living room: the television on a low board against the west wall, the sofa facing it, a table between on a rug.
		put(b, 0.012, 0, 1.3, HALF, () => {
			cabinet(b, { w: 1.3, h: 0.42, d: 0.38, skin: WOOD.oak, cols: 3, plinth: 0.05, handle: METAL.black, knobs: true, top: WOOD.oak });
			television(b, 0, 0.44, 0.19, 0, 0.45);
			vase(b, -0.52, 0.44, 0.19, { skin: CERAMIC.celadon, blossom: LEAF.white, seed: 3, h: 0.18 });
			framed(b, -0.2, 1.62, 0.26, 0.18, art(3), WOOD.oak);
			framed(b, 0.4, 1.56, 0.14, 0.2, art(6), WOOD.oak);
		});
		put(b, XP - 0.05, 0, 0.95, -HALF, () => sofa(b, { w: 1.45, skin: CLOTH.bottle, cushions: [CLOTH.mustard, CLOTH.offWhite], throwOver: CLOTH.linen }));
		rug(b, RUG.kilim, 1.2, 1.2, 0.9, 1.5);
		put(b, 1.15, 0, 1.2, HALF, () => {
			table(b, { w: 0.8, d: 0.45, h: 0.36, top: WOOD.oak, shelf: true });
			mug(b, 0.2, 0.36, 0.05, CERAMIC.mustard, FILL.tea, 0.5);
			mug(b, -0.05, 0.36, -0.1, CERAMIC.celadon, FILL.tea, 2.5);
			handset(b, -0.25, 0.36, 0.08, 0.3);
			lyingBook(b, 0.02, 0.36, 0.12, 0.2, 21, true);
		});
		put(b, 0.012, 0, 2.42, HALF, () => shelving(b, { w: 0.8, h: 1.8, d: 0.28, skin: WOOD.oak, rows: 5 }));
		monstera(b, 0.32, 0.36, { n: 8, h: 0.95, pot: CERAMIC.terracotta, seed: 101 });
		floorLamp(b, XP - 0.25, 0.25, { power: 1.2, range: 3.4 });
		pendant(b, 1.2, HC, 1.3, 1.85, 'globe', { power: 1.7, range: 4.4, shadow: true, r: 0.2 });
		drapes(b, doors[0], CLOTH.linen);
		// The bedroom.
		put(b, W - 0.57, 0, ZP - 0.05, Math.PI, () => bed(b, { w: 1.0, l: 1.95, frame: WOOD.oak, duvet: CLOTH.greyBlue, sheet: CLOTH.white, pillows: [CLOTH.white], head: 0.7, throwOver: CLOTH.terracotta, seed: 5 }));
		put(b, XP + 0.05, 0, 0.72, HALF, () => cabinet(b, { w: 1.1, h: 1.95, d: 0.55, skin: WOOD.white, cols: 2, plinth: 0.06, handle: METAL.steel }));
		put(b, W - 1.32, 0, ZP - 0.05, Math.PI, () => { cabinet(b, { w: 0.42, h: 0.5, d: 0.38, skin: WOOD.oak, rows: 2, kind: 'drawers', handle: METAL.brass, knobs: true, plinth: 0.08 }); tableLamp(b, 0, 0.5, 0.19, { base: CERAMIC.stone, power: 0.8, range: 2.6 }); });
		rug(b, RUG.blocks, 3.3, 1.3, 0.7, 1.5);
		put(b, W - 0.016, 0, 1.3, -HALF, () => framed(b, 0, 1.5, 0.22, 0.3, art(1), WOOD.oak));
		dish(b, 3.55, HC, 1.3, { power: 1.2, range: 3.6 });
		drapes(b, doors[1], CLOTH.linen);
		shoes(b, 0.4, -0.15, DEPTH - 0.32, 0.1, CLOTH.white, 'sneaker');
		shoes(b, 0.85, -0.15, DEPTH - 0.4, -0.1, CLOTH.leather, 'leather', 0.04);
		shoes(b, 0.6, 0, DEPTH - 1.05, Math.PI, CLOTH.sage, 'slipper', 0.03);
		put(b, 0.012, 0, DEPTH - 0.45, HALF, () => coatHooks(b, 0, 1.5, [CLOTH.linen, CLOTH.mustard], 0.5));
	});
}

/** Flat 203, lived in alone: cool. Grey boards, a desk with two screens, a futon on the floor, boxes never unpacked, washing on a rack. */
function flat203(b: MeshBuilder) {
	flat(b, unit(203), { wall: WALLS.white, floor: FLOOR.ash, tile: TILE.slate, kitchen: WOOD.white, door: METAL.black }, ({ W, doors }) => {
		const XP = 2.5, ZP = 2.85;
		wallRun(b, 'x', XP, 0.012, ZP, HC, [WALLS.white, WALLS.white], [[1.75, 2.55]]);
		wallRun(b, 'z', ZP, XP + 0.05, 3.27, HC, [WALLS.white, WALLS.white]);
		rb(b, WOOD.white, [XP - 0.07, 1.0, 1.36], 0.014, 0.99, 0.4, 0.005);
		// The living room is where the work is done: a long desk on the west wall, two screens, a chair on castors.
		put(b, 0.012, 0, 1.45, HALF, () => {
			desk(b, { w: 1.5, d: 0.65, top: WOOD.white, frame: METAL.black });
			monitor(b, -0.3, 0.72, 0.18, 0.12, 0, 0.29);
			monitor(b, 0.32, 0.72, 0.2, -0.15, 1, 0.29);
			keyboard(b, -0.05, 0.72, 0.46);
			deskLamp(b, -0.66, 0.72, 0.14, 0.7, { power: 0.9 });
			can(b, 0.55, 0.72, 0.45, PLASTIC.blue);
			mug(b, 0.42, 0.72, 0.5, CERAMIC.black, FILL.coffee, 0.2);
			glow(b, [0, 1.05, 0.5], [0.25, 0.35, 0.6], 1.8);
		});
		put(b, 1.0, 0, 1.45, -HALF + 0.2, () => officeChair(b, CLOTH.charcoal));
		carton(b, 1.95, 0, 2.6, 0.05, 0.26, 0.2, 0.2);
		carton(b, 1.95, 0.4, 2.6, -0.2, 0.2, 0.15, 0.18, true);
		carton(b, 1.5, 0, 2.62, 0.3, 0.2, 0.17, 0.17);
		guitarOnStand(b, 0.3, 2.6, 1.2, WOOD.ebony, WOOD.walnut);
		put(b, XP - 0.05, 0, 0.6, -HALF, () => shelving(b, { w: 0.7, h: 1.2, d: 0.3, skin: WOOD.white, rows: 3, fill: (row, _c, w, h, d) => clutter(b, w, h, d, 203 + row, row < 2) }));
		put(b, 0.6, 0, 0.42, 0.1, () => dryingRack(b, 0.8, [CLOTH.grey, CLOTH.charcoal, CLOTH.towelBlue, CLOTH.white]));
		dish(b, 1.25, HC, 1.5, { cool: true, power: 2.0, range: 4.6, shadow: true });
		drapes(b, doors[0], CLOTH.greyBlue);
		// The bedroom: a futon, a rail of clothes, a low table with a laptop on it, a lamp on the floor.
		put(b, W - 0.6, 0, 0.75, 0, () => futon(b, { quilt: CLOTH.greyBlue, seed: 8 }));
		put(b, 3.1, 0, 0.3, 0, () => clothesRail(b, 0.95, [CLOTH.charcoal, CLOTH.grey, CLOTH.navy, CLOTH.white, CLOTH.denim], 1.6));
		put(b, 3.15, 0, 1.2, 0, () => { table(b, { w: 0.6, d: 0.4, h: 0.3, top: WOOD.ply }); laptop(b, 0, 0.3, 0, 0.4, 2); });
		tableLamp(b, W - 0.22, 0, 0.3, { base: CERAMIC.black, power: 0.8, range: 2.6, paper: true });
		backpack(b, 2.75, 0, 2.35, HALF, CLOTH.charcoal);
		dish(b, 3.6, HC, 1.3, { cool: true, power: 1.1, range: 3.4 });
		drapes(b, doors[1], CLOTH.greyBlue);
		shoes(b, 0.4, -0.15, DEPTH - 0.32, 0.1, CLOTH.charcoal, 'sneaker');
		shoes(b, 0.85, -0.15, DEPTH - 0.45, -0.3, CLOTH.white, 'sneaker', 0.2);
		tb(b, PLASTIC.clear, [[0.08, -0.15, DEPTH - 0.12], [0.07, 0.3, DEPTH - 0.1], [0.06, 0.72, DEPTH - 0.08]], [0.008, 0.024, 0.016], 8);
	});
}

/** Flat 102, an old couple's: tatami in both rooms, a kotatsu, a go board, shoji at the windows, the futons folded away. */
function flat102(b: MeshBuilder) {
	flat(b, unit(102), { wall: WALLS.sandOchre, floor: FLOOR.pine, tile: TILE.speckled, kitchen: WOOD.cherry, kitchenTile: TILE.creamWall, door: METAL.enamel }, ({ W, doors }) => {
		const XP = 2.45, ZP = 2.85;
		// The two rooms: a wide opening between them with fusuma (one slid back), and a wall to the kitchen with an
		// opening under a noren.
		wallRun(b, 'x', XP, 0.012, ZP, HC, [WALLS.sandOchre, WALLS.sandGreen], [[0.3, 2.7]], { head: 1.82, casing: WOOD.cherry });
		wallRun(b, 'z', ZP, 0.012, 3.27, HC, [WALLS.sandOchre, WALLS.sandOchre], [[0.35, 1.95]], { head: 1.85, casing: WOOD.cherry });
		bx(b, WALLS.sandGreen, [(XP + 0.05 + W) / 2, HC / 2, 0.016], (W - XP - 0.05) / 2, 0.17, 0.004);
		put(b, XP, 0.02, 0.3, -HALF, () => {
			slidingPanel(b, 'fusuma', 0.0, 0.79, 0, 1.8, 0.014);
			slidingPanel(b, 'fusuma', 0.75, 1.54, 0, 1.8, -0.014);
			slidingPanel(b, 'fusuma', 0.79, 1.58, 0, 1.8, 0.014);
			block(b, 0, 1.58, -0.04, 0.04);
		});
		for (let k = 0; k < 2; k++) hung(b, CLOTH.noren, 0.75 + k * 0.8, 0.78, 1.82, ZP, 0.55, 0.02, k * 4);
		rod(b, WOOD.ebony, [0.3, 1.83, ZP], [2.0, 1.83, ZP], 0.008, 6);
		// Mats: three to each room (one across the window end, two lengthwise).
		tatami(b, 0.012, XP - 0.05, 0.012, 0.95, 0);
		tatami(b, 0.012, 1.2, 0.95, ZP - 0.05, 1);
		tatami(b, 1.2, XP - 0.05, 0.95, ZP - 0.05, 2);
		tatami(b, XP + 0.05, W - 0.012, 0.012, 0.95, 3, 0.02, CLOTH.heriGreen);
		tatami(b, XP + 0.05, 3.62, 0.95, ZP + 0.0, 4, 0.02, CLOTH.heriGreen);
		tatami(b, 3.62, W - 0.012, 0.95, ZP + 0.0, 5, 0.02, CLOTH.heriGreen);
		// Shoji inside the balcony doors: one leaf across the fixed half, the other slid behind it.
		for (const c of doors) put(b, c, 0.02, 0.07, 0, () => {
			slidingPanel(b, 'shoji', -0.85, 0.0, 0, 2.02, 0);
			slidingPanel(b, 'shoji', -0.8, 0.05, 0, 2.02, 0.03);
		});
		// The living room: the kotatsu with tea and mandarins on it, two legless chairs, the television, a tea cupboard,
		// the go board by the window.
		put(b, 1.38, 0.02, 1.72, 0, () => {
			kotatsu(b, { w: 0.82, quilt: CLOTH.patchwork, top: WOOD.cherry });
			teaSet(b, -0.12, 0.38, 0.1, 0.5);
			fruitBowl(b, 0.2, 0.38, -0.18, LEAF.mandarin, WICKER.natural, 6);
			put(b, 0.18, 0.381, 0.22, 0.3, () => { bx(b, PAPER.news, [0, 0.003, 0], 0.15, 0.003, 0.11); spectacles(b, 0.02, 0.006, 0.0, 0.4); });
			handset(b, -0.3, 0.38, -0.2, 0.2);
		});
		zaisu(b, 2.1, 1.5, -HALF, CLOTH.bottle, WOOD.cherry);
		zaisu(b, 1.42, 0.98, 0, CLOTH.burgundy, WOOD.cherry);
		put(b, 0.012, 0.02, 0.9, HALF, () => {
			cabinet(b, { w: 1.1, h: 0.4, d: 0.36, skin: WOOD.keyaki, cols: 2, plinth: 0.04, handle: METAL.iron, knobs: true });
			television(b, -0.1, 0.4, 0.18, 0, 0.36);
			radio(b, 0.42, 0.4, 0.2, -0.2);
		});
		put(b, 0.012, 0.02, 2.2, HALF, () => {
			cabinet(b, { w: 0.9, h: 1.15, d: 0.36, skin: WOOD.keyaki, cols: 2, rows: 2, plinth: 0.05, handle: METAL.iron, knobs: true });
			bonsai(b, 0.2, 1.15, 0.18, 0.9);
			vase(b, -0.25, 1.15, 0.18, { skin: CERAMIC.blueWhite, blossom: LEAF.white, seed: 14, h: 0.2 });
			wallClock(b, 0, 1.95, 0.14, WOOD.walnut);
		});
		goBoard(b, 0.62, 0.52, 0.1);
		zabuton(b, 0.62, 1.0, CLOTH.indigo, 0.05, 0.02);
		put(b, 2.25, 0, ZP - 0.05, Math.PI, () => calendar(b, 0, 1.55));
		pendant(b, 1.38, HC, 1.72, 1.58, 'globe', { power: 1.6, range: 4.4, shadow: true, r: 0.22 });
		// The other room: two tansu, the futons folded in three with their pillows on top, a rattan chair with a rug
		// over it by the window, a clothes stand, a scroll and flowers.
		put(b, W - 0.012, 0.02, 0.62, -HALF, () => tansu(b, { w: 0.92, h: 1.25 }));
		put(b, W - 0.012, 0.02, 1.6, -HALF, () => { tansu(b, { w: 0.92, h: 0.85 }); tableLamp(b, 0.2, 0.85, 0.2, { base: CERAMIC.celadon, paper: true, power: 0.8, range: 2.6 }); radio(b, -0.2, 0.85, 0.2, 0.3); });
		folded(b, 4.25, 0.02, 2.42, 0, [CLOTH.white, CLOTH.futonPrint, CLOTH.white, CLOTH.sage], 0.45, 0.34);
		soft(b, CLOTH.offWhite, [4.1, 0.37, 2.42], 0.18, 0.04, 0.12, 5, 0.6);
		soft(b, CLOTH.offWhite, [4.42, 0.37, 2.44], 0.18, 0.04, 0.12, 5, 0.6);
		put(b, XP + 0.05, 0.02, 0.55, HALF + 0.5, () => {
			// (A rattan chair: a round seat and back woven of cane.)
			for (let k = 0; k < 4; k++) rod(b, WICKER.dark, [Math.cos(k * 1.571 + 0.785) * 0.24, 0, 0.3 + Math.sin(k * 1.571 + 0.785) * 0.24], [Math.cos(k * 1.571 + 0.785) * 0.2, 0.38, 0.3 + Math.sin(k * 1.571 + 0.785) * 0.2], 0.014, 8);
			tn(b, WICKER.natural, [0, 0.36, 0.3], [[0, 0.03], [0.27, 0.03], [0.29, 0.0], [0, 0.0]], 24);
			tn(b, WICKER.natural, [0, 0.38, 0.3], [[0.27, 0], [0.31, 0.25], [0.3, 0.42]], 24, { from: Math.PI * 1.05, to: Math.PI * 1.95 });
			soft(b, CLOTH.plaid, [0, 0.42, 0.3], 0.22, 0.03, 0.22, 4, 0.3);
			block(b, -0.3, 0.3, 0, 0.6);
		});
		put(b, 3.35, 0.02, ZP - 0.06, Math.PI, () => {
			rb(b, WOOD.cherry, [0, 0.05, 0.18], 0.4, 0.012, 0.16, 0.006);
			for (const x of [-0.34, 0.34]) rb(b, WOOD.cherry, [x, 0.02, 0.18], 0.02, 0.02, 0.14, 0.004);
			vase(b, 0.12, 0.062, 0.18, { skin: CERAMIC.tenmoku, blossom: LEAF.pink, seed: 9 });
			scroll(b, 0, 1.9, 10, 0.4, 1.2);
			block(b, -0.4, 0.4, 0, 0.36);
		});
		walkingStick(b, 0.08, DEPTH - 0.75, 0.0, -0.12);
		andon(b, XP + 0.3, 0.3, { power: 0.8 });
		pendant(b, 3.62, HC, 1.5, 1.62, 'globe', { power: 1.3, range: 4.0, r: 0.2 });
		// The hall: a cupboard of crockery, slippers; in the genkan their shoes and a stick.
		put(b, 0.012, 0, ZP + 0.4, HALF, () => { cabinet(b, { w: 0.62, h: 0.85, d: 0.34, skin: WOOD.cherry, cols: 2, plinth: 0.05, handle: METAL.brass, knobs: true, top: WOOD.cherry }); riceCooker(b, 0, 0.87, 0.18, 0.1); });
		shoes(b, 0.35, -0.15, DEPTH - 0.3, 0, CLOTH.leather, 'leather', 0.03);
		shoes(b, 0.8, -0.15, DEPTH - 0.32, 0.05, CLOTH.charcoal, 'leather', 0.03);
		shoes(b, 0.4, 0, DEPTH - 1.05, Math.PI, CLOTH.burgundy, 'slipper', 0.02);
		shoes(b, 0.85, 0, DEPTH - 1.05, Math.PI, CLOTH.bottle, 'slipper', 0.02);
		rug(b, RUG.coir, 0.65, DEPTH - 0.4, 0.7, 0.42, 0, -0.15);
	});
}

/** Flat 201, a painter's: one open room with the boards spattered, an easel at the window, a table of paints, canvases against the walls, a low bed. */
function flat201(b: MeshBuilder) {
	flat(b, unit(201), { wall: WALLS.white, floor: FLOOR.studio, tile: TILE.charcoal, kitchen: WOOD.grey, door: METAL.red }, ({ W, doors }) => {
		rug(b, RUG.dropCloth, 2.75, 1.35, 2.0, 1.9, 0.08);
		put(b, 2.85, 0, 1.15, 0.6, () => easel(b, 4, 0.45, 0.55));
		put(b, 3.25, 0, 1.95, 0.4, () => stool(b, WOOD.pine, 0.5, 0.15));
		put(b, 0.012, 0, 2.08, HALF, () => {
			trestleTable(b, 1.6, 0.8, 0.8, WOOD.ply);
			within(b, translation(0, 0.8, 0.4), () => paintThings(b, 1.6, 0.8, 3));
			deskLamp(b, -0.68, 0.8, 0.12, 0.6, { skin: METAL.steel, cool: true, power: 1.0 });
			put(b, 0.25, 0, 0, 0, () => { lean(b, 0, 1.25, 0.012, 0, 0, () => canvas(b, 0.3, 0.22, 12)); lean(b, 0.7, 1.2, 0.012, 0, 0, () => canvas(b, 0.2, 0.28, 0)); lean(b, -0.6, 1.3, 0.012, 0, 0, () => canvas(b, 0.24, 0.24, 2)); });
		});
		// Canvases leaning in a stack against the west wall by the window, and more against the bathroom's wall.
		put(b, 0.012, 0, 0.72, HALF, () => { for (let k = 0; k < 5; k++) lean(b, 0.04 * k - 0.1, 0, 0.1 + k * 0.045, 0, -0.16, () => canvas(b, 0.42 - 0.05 * k, 0.5 - 0.06 * (k % 3), [5, 8, 7, 3, 6][k])); block(b, -0.5, 0.5, 0, 0.4); });
		put(b, 4.05, 0, DEPTH - 1.66, Math.PI, () => {
			shelving(b, { w: 1.28, h: 1.85, d: 0.32, skin: WOOD.pine, rows: 4, cols: 2, fill: (row, col, w, h, d) => {
				if (row === 3) { for (let k = 0; k < 3; k++) tn(b, [METAL.steel, PLASTIC.white, METAL.red][(k + col) % 3], [0.09 + k * 0.17, 0, d / 2], [[0.065, 0], [0.07, 0.01], [0.07, 0.16], [0.06, 0.17], [0, 0.17]], 14); return; }
				clutter(b, w, h, d, 201 + row * 5 + col);
			} });
		});
		// Rolls of paper in a tall bin, a trolley of supplies, the low bed along the east wall with a lamp and plants.
		put(b, W - 0.25, 0, 2.62, 0, () => {
			tn(b, PAPER.card, [0, 0, 0], [[0.14, 0], [0.15, 0.5], [0.14, 0.5], [0.13, 0.012], [0, 0.01]], 24);
			tn(b, METAL.steel, [0, 0.49, 0], [[0.148, 0], [0.156, 0.006], [0.148, 0.012]], 24);
			for (let k = 0; k < 5; k++) rod(b, k % 2 ? PAPER.shade : PAPER.card, [Math.cos(k * 1.3) * 0.06, 0.02, Math.sin(k * 1.3) * 0.06], [Math.cos(k * 1.3) * 0.1, 0.85 + 0.1 * (k % 3), Math.sin(k * 1.3) * 0.1], 0.03, 16);
			block(b, -0.15, 0.15, -0.15, 0.15);
		});
		put(b, W - 0.56, 0, 0.3, 0, () => bed(b, { w: 1.0, l: 1.95, h: 0.2, head: 0, frame: WOOD.grey, duvet: CLOTH.linen, sheet: CLOTH.offWhite, pillows: [CLOTH.offWhite], throwOver: CLOTH.indigo, seed: 7 }));
		put(b, W - 1.35, 0, 2.3, 0, () => { carton(b, 0, 0, 0, 0.1, 0.2, 0.17, 0.2); tableLamp(b, 0, 0.345, 0, { base: CERAMIC.mustard, power: 0.9, range: 2.8 }); lyingBook(b, 0.02, 0.345, 0.12, 0.6, 9); });
		monstera(b, 2.22, 0.3, { n: 9, h: 1.0, pot: CERAMIC.terracotta, seed: 6 });
		rubberPlant(b, W - 1.5, 0.3, { h: 1.3, pot: CERAMIC.terracotta, seed: 3 });
		put(b, 2.75, 0, 2.45, -0.4, () => {
			cabinet(b, { w: 0.5, h: 0.72, d: 0.4, skin: METAL.red, rows: 3, kind: 'drawers', handle: METAL.steel, plinth: 0.06 });
			penCup(b, -0.12, 0.72, 0.2, CERAMIC.glass, 7, true);
			for (let k = 0; k < 3; k++) can(b, 0.05 + k * 0.08, 0.72, 0.14 + 0.05 * (k % 2), [PLASTIC.sky, PLASTIC.orange, PLASTIC.black][k], 0.03, 0.17);
		});
		// Daylight lamps over the work, hung low on their flexes.
		pendant(b, 2.6, HC, 1.5, 1.95, 'cone', { skin: METAL.enamel, cool: true, power: 2.0, range: 4.6, shadow: true });
		pendant(b, 0.55, HC, 2.3, 1.85, 'cone', { skin: METAL.enamel, cool: true, power: 1.3, range: 3.4 });
		put(b, W - 0.012, 0, 1.3, -HALF, () => { lean(b, -0.3, 1.2, 0.012, 0, 0, () => canvas(b, 0.45, 0.32, 5)); wallClock(b, 0.55, 1.9, 0.13); });
		drapes(b, doors[0], CLOTH.canvas);
		drapes(b, doors[1], CLOTH.canvas);
		shoes(b, 0.4, -0.15, DEPTH - 0.35, 0.1, CLOTH.canvas, 'sneaker');
		shoes(b, 0.85, -0.15, DEPTH - 0.4, -0.2, PLASTIC.black, 'boot', 0.05);
		put(b, 0.012, 0, DEPTH - 0.45, HALF, () => coatHooks(b, 0, 1.5, [CLOTH.denim, CLOTH.canvas], 0.5));
	});
}

/** Flat 204, a student's room of one bay: a loft bed over the desk, a kitchenette, a shower room, and not much floor left. */
function flat204(b: MeshBuilder) {
	flat(b, unit(204), { wall: WALLS.cream, floor: FLOOR.ash, tile: TILE.slate, door: METAL.enamel }, ({ W, doors, windows }) => {
		const D = DEPTH, bz = D - 1.35, bx0 = 1.15;
		// The shower room in the corner by the door: tiled, a toilet, a basin, the shower on its rail; its door folded open.
		wallRun(b, 'x', bx0, bz, D, HC, [WALLS.cream, TILE.white]);
		wallRun(b, 'z', bz, bx0 + 0.05, W, HC, [WALLS.cream, TILE.white], [[1.3, 1.95]]);
		skinned(b, TILE.white, (m) => holedWall(b, 'v', D - 0.022, D - 0.013, bx0 + 0.05, W - 0.012, 0, HC, [[windows[0] - 0.45, windows[0] + 0.45, 0.75, 1.75]], m));
		bx(b, TILE.white, [W - 0.016, HC / 2, (bz + D) / 2], 0.004, HC / 2, (D - bz) / 2 - 0.05);
		bx(b, TILE.mosaic, [(bx0 + W) / 2 + 0.02, 0.004, (bz + D) / 2 + 0.02], (W - bx0) / 2 - 0.04, 0.004, (D - bz) / 2 - 0.04, 'y-');
		floorIs(b, 'tile', bx0, W, bz, D);
		bx(b, CERAMIC.acrylic, [windows[0], 1.25, D + 0.012], 0.45, 0.5, 0.004);
		foldingDoor(b, 1.3, bz, 0);
		put(b, W - 0.02, 0.008, D - 0.45, -HALF, () => toilet(b));
		put(b, bx0 + 0.05, 0.008, D - 0.4, HALF, () => wallBasin(b));
		put(b, W - 0.05, 0, bz + 0.1, 0, () => {
			// (the shower: a rail, a slider, the head on its arm, the hose down to the mixer)
			rod(b, METAL.chrome, [0, 0.9, 0], [0, 1.95, 0], 0.009, 12);
			for (const y of [0.92, 1.93]) rod(b, METAL.chrome, [0, y, 0], [0.04, y, 0], 0.007, 12);
			rb(b, PLASTIC.white, [-0.01, 1.82, 0.01], 0.022, 0.03, 0.022, 0.008);
			lean(b, -0.03, 1.84, 0.02, -0.6, 0.8, () => { rod(b, PLASTIC.white, [0, 0, 0], [0, 0.13, 0], 0.011, 12); tn(b, PLASTIC.white, [0, 0.12, 0], [[0.018, 0], [0.048, 0.02], [0.05, 0.028], [0, 0.03]], 24); tn(b, METAL.chrome, [0, 0.151, 0], [[0, 0], [0.044, 0]], 24); });
			tb(b, METAL.chrome, Array.from({ length: 9 }, (_, i) => [-0.03 - 0.08 * Math.sin((i / 8) * Math.PI), 1.8 - (i / 8) * 0.85, 0.02 + 0.05 * Math.sin((i / 8) * Math.PI)] as Vec3), 0.006, 8);
			rb(b, METAL.chrome, [-0.02, 0.95, 0.03], 0.07, 0.02, 0.025, 0.01);
		});
		put(b, (bx0 + W) / 2, HC, bz + 0.7, 0, () => { tn(b, PLASTIC.white, [0, -0.012, 0], [[0.07, 0.012], [0.13, 0.012], [0.13, 0], [0.12, 0]], 24); tn(b, SHADE.cool, [0, -0.04, 0], [[0, 0], [0.1, 0.004], [0.12, 0.03]], 24); });
		glow(b, [(bx0 + W) / 2, HC - 0.3, bz + 0.7], LIGHT.lit(LIGHT.COOL, 0.9), 2.4);
		// The kitchenette on the east wall with a small fridge beside it.
		put(b, W - 0.012, 0, bz - 0.72, -HALF, () => kitchenRun(b, { w: 1.2, front: WOOD.white, sink: -0.28, hob: 0.32, gas: false, seed: 204 }));
		put(b, W - 0.012, 0, bz - 1.62, -HALF, () => {
			fridge(b, { w: 0.48, h: 0.86, d: 0.5, notes: false });
			microwave(b, 0, 0.87, 0.26, 0, PLASTIC.dark);
			can(b, 0.12, 1.15, 0.2, PLASTIC.red);
			tn(b, PLASTIC.orange, [-0.12, 1.15, 0.22], [[0.035, 0], [0.048, 0.1], [0.05, 0.105], [0, 0.105]], 14);
		});
		// The loft bed on the west wall; under it the desk with the laptop and the books of the term.
		put(b, 0.5, 0, 0.1, 0, () => loftBed(b, { w: 0.92, l: 1.92, h: 1.48, duvet: CLOTH.stripeNavy, seed: 4 }));
		put(b, 0.07, 0, 1.1, HALF, () => {
			desk(b, { w: 1.3, d: 0.52, top: WOOD.ply, frame: METAL.black });
			laptop(b, 0, 0.72, 0.3, 0, 0);
			deskLamp(b, 0.52, 0.72, 0.12, 2.4, { skin: METAL.red, power: 0.9 });
			within(b, translation(-0.6, 0.72, 0.03), () => bookRow(b, 0.34, { h: 0.26, d: 0.2, seed: 204 }));
			mug(b, 0.34, 0.72, 0.36, CERAMIC.black, FILL.coffee, 0.3);
			tn(b, PAPER.shade, [-0.34, 0.72, 0.38], [[0.035, 0], [0.048, 0.1], [0.05, 0.105], [0, 0.1]], 14);
			can(b, -0.2, 0.72, 0.42, PLASTIC.green);
			penCup(b, 0.5, 0.72, 0.36, PLASTIC.blue, 5);
			for (let k = 0; k < 3; k++) card(b, [PAPER.poster, PAPER.note, PAPER.poster][k], [-0.38 + k * 0.4, 1.1 + 0.05 * (k % 2), 0.008], k === 1 ? 0.05 : 0.15, k === 1 ? 0.05 : 0.21);
		});
		put(b, 0.7, 0, 1.05, -HALF + 0.15, () => officeChair(b, CLOTH.navy));
		// A rail of clothes, a rug, boxes never unpacked, a backpack, a skateboard against the wall.
		put(b, W - 0.3, 0, 0.72, HALF, () => clothesRail(b, 0.95, [CLOTH.denim, CLOTH.red, CLOTH.grey, CLOTH.plaid], 1.55));
		rug(b, RUG.blocks, 1.52, 1.25, 0.9, 1.4);
		carton(b, 0.3, 0, 2.55, 0.08, 0.22, 0.17, 0.2);
		carton(b, 0.3, 0.34, 2.55, -0.15, 0.19, 0.13, 0.17, true);
		backpack(b, 0.75, 0, 2.5, HALF + 0.3, CLOTH.charcoal);
		lean(b, 0.06, 0.0, 2.95, HALF, -0.22, () => { rb(b, WOOD.ply, [0, 0.4, 0.01], 0.1, 0.4, 0.006, 0.006); for (const y of [0.15, 0.65]) for (const x of [-0.07, 0.07]) within(b, [translation(x, y, -0.035), rotation('z', HALF)], () => tn(b, PLASTIC.yellow, [0, -0.015, 0], [[0, 0], [0.027, 0], [0.027, 0.03], [0, 0.03]], 12)); });
		drapes(b, doors[0], CLOTH.navy);
		dish(b, 1.25, HC, 1.35, { cool: true, power: 1.9, range: 4.4, shadow: true });
		put(b, W - 0.012, 0, 0.72, -HALF, () => calendar(b, 0, 1.9, 0.26, 0.36));
		shoes(b, 0.3, -0.15, D - 0.3, 0.1, CLOTH.white, 'sneaker');
		shoes(b, 0.72, -0.15, D - 0.42, -0.3, CLOTH.red, 'sneaker', 0.2);
		shoes(b, 0.55, -0.15, D - 0.72, 0.6, PLASTIC.black, 'slipper', 0.15);
		tb(b, PLASTIC.clear, [[0.08, -0.15, D - 0.12], [0.07, 0.3, D - 0.1], [0.06, 0.72, D - 0.08]], [0.008, 0.024, 0.016], 8);
	});
}

/** Flat 301, a family's, three bays: the living and dining room with the toys out, the children's room with its bunk, the parents' room. */
function flat301(b: MeshBuilder) {
	flat(b, unit(301), { wall: WALLS.cream, floor: FLOOR.oak, tile: TILE.terracotta, kitchen: WOOD.oak, door: METAL.enamel, bath: [3.32, 4.7] }, ({ W, doors, windows }) => {
		const XP = 4.75, ZK = 2.08, D = DEPTH;
		wallRun(b, 'x', XP, 0.012, ZK, HC, [WALLS.cream, WALLS.blue], [[0.28, 1.08]]);
		wallRun(b, 'x', XP, ZK, D - 1.65, HC, [WALLS.cream, WALLS.rose], [[ZK + 0.04, D - 1.7]]);
		wallRun(b, 'z', ZK, XP + 0.05, W - 0.012, HC, [WALLS.blue, WALLS.rose]);
		for (const [z0, z1, s] of [[0.012, ZK - 0.05, WALLS.blue], [ZK + 0.05, D - 0.012, WALLS.rose]] as const) bx(b, s, [W - 0.016, HC / 2, (z0 + z1) / 2], 0.004, HC / 2, (z1 - z0) / 2);
		doorLeaf(b, XP - 0.03, 0.28, -HALF, -1.45, { w: 0.78, skin: WOOD.white });
		// The living end: a sofa on the west wall, the television opposite between the two doors, a foam mat of toys.
		put(b, 0.012, 0, 1.5, HALF, () => sofa(b, { w: 1.9, skin: CLOTH.sage, cushions: [CLOTH.confetti, CLOTH.mustard, CLOTH.offWhite], throwOver: CLOTH.knit }));
		put(b, XP - 0.05, 0, 1.6, -HALF, () => {
			cabinet(b, { w: 0.88, h: 0.45, d: 0.38, skin: WOOD.oak, cols: 2, plinth: 0.05, handle: METAL.black, knobs: true, top: WOOD.oak });
			television(b, 0, 0.47, 0.19, 0, 0.4);
			for (let k = 0; k < 3; k++) card(b, art(9), [-0.3 + k * 0.3, 1.5 + 0.06 * (k % 2), 0.004], 0.11, 0.08);
		});
		rug(b, RUG.play, 3.75, 0.85, 1.5, 1.2, 0.05);
		blocks(b, 3.9, 0.01, 0.75, 0.4, 301);
		toyTrain(b, 3.5, 0.01, 0.95, 0.3);
		ringStack(b, 4.3, 0.01, 1.05);
		toyCar(b, 3.2, 0.01, 0.45, 0.8, PLASTIC.blue);
		toyCar(b, 4.45, 0, 0.6, 2.2, PLASTIC.red);
		lyingBook(b, 3.1, 0.01, 1.2, 0.5, 5);
		put(b, 0.45, 0, 0.32, 0, () => {
			tn(b, WICKER.natural, [0, 0, 0], [[0.22, 0], [0.26, 0.3], [0.25, 0.3], [0.21, 0.012], [0, 0.01]], 24);
			tn(b, WICKER.dark, [0, 0.29, 0], [[0.25, 0], [0.268, 0.008], [0.25, 0.016]], 24);
			for (let k = 0; k < 5; k++) {
				// (balls: each of two colours, with the seam between its halves)
				const c: Vec3 = [Math.cos(k * 1.9) * 0.1, 0.3 + 0.03 * (k % 2), Math.sin(k * 1.9) * 0.1];
				ball(b, [PLASTIC.red, PLASTIC.yellow, PLASTIC.blue, PLASTIC.green, PLASTIC.orange][k], c, 0.07, 0.07, 0.07);
				lean(b, c[0], c[1], c[2], k, 0.5 + k, () => tn(b, PLASTIC.white, [0, -0.004, 0], [[0.0695, 0], [0.0712, 0.004], [0.0695, 0.008]], 24));
			}
			block(b, -0.25, 0.25, -0.25, 0.25);
		});
		// The table: four chairs and a high chair, the supper laid; a pendant over it.
		put(b, 2.2, 0, 1.45, 0, () => {
			table(b, { w: 1.4, d: 0.8, top: WOOD.oak });
			for (const [x, z, yaw] of [[-0.35, -0.58, 0], [0.35, -0.58, 0], [-0.35, 0.58, Math.PI], [0.38, 0.58, Math.PI + 0.12]]) put(b, x, 0, z, yaw, () => chair(b, { wood: WOOD.oak, seat: CLOTH.terracotta }));
			put(b, -1.0, 0, 0, HALF, () => highChair(b));
			for (const [x, z] of [[-0.35, -0.22], [0.35, -0.22], [-0.35, 0.22], [0.35, 0.22]]) { plate(b, x, 0.72, z, 0.1, CERAMIC.white); bowl(b, x + 0.15, 0.72, z, 0.05, 0.05, CERAMIC.blueWhite, FILL.rice); chopsticks(b, x, 0.72, z + (z < 0 ? 0.13 : -0.13), WOOD.cherry); }
			tn(b, METAL.iron, [0, 0.72, 0], [[0.12, 0], [0.14, 0.015], [0.15, 0.08], [0.145, 0.08], [0.13, 0.02], [0, 0.018]], 20);
			bottle(b, 0.05, 0.72, 0.2, 0.03, 0.22, PLASTIC.clear, PLASTIC.blue, PAPER.note);
			pendant(b, 0, HC, 0, 1.52, 'drum', { power: 2.0, range: 4.8, shadow: true, r: 0.22 });
		});
		put(b, 2.24, 0, 0.012, 0, () => {
			shelving(b, { w: 0.76, h: 1.1, d: 0.3, skin: WOOD.white, rows: 2, cols: 2, fill: (row, col, w, h, d) => {
				if (row === 0) { rb(b, [CLOTH.red, CLOTH.sky][col], [w / 2, 0.14, d / 2], w / 2 - 0.03, 0.14, d / 2 - 0.02, 0.015); return; }
				clutter(b, w, h, d, 31 + col, true);
			} });
			monstera(b, -0.18, 0.16, { n: 6, h: 0.45, r: 0.09, y: 1.1, pot: CERAMIC.white, seed: 31 });
			wallClock(b, 0.1, 2.0, 0.13, PLASTIC.red);
		});
		dish(b, 1.5, HC, 1.2, { power: 1.6, range: 4.4 });
		drapes(b, doors[0], CLOTH.linen);
		drapes(b, doors[1], CLOTH.linen);
		// The children's room: a bunk bed along the wall, a desk at the window end, shelves of toys, drawings on the wall.
		put(b, XP + 0.11, 0, 1.52, HALF, () => bunkBed(b, { w: 0.95, l: 1.88, duvets: [CLOTH.stripeNavy, CLOTH.confetti], pillows: [CLOTH.sky, CLOTH.yellow], seed: 2 }));
		put(b, W - 0.016, 0, 1.52, -HALF, () => shelving(b, { w: 0.9, h: 1.2, d: 0.3, skin: WOOD.pine, rows: 3, cols: 2, solid: false, fill: (row, col, w, h, d) => {
			if (row === 0) { rb(b, [PLASTIC.yellow, PLASTIC.blue][col], [w / 2, 0.12, d / 2], w / 2 - 0.02, 0.12, d / 2 - 0.02, 0.02); return; }
			if (row === 2 && col === 0) { ball(b, PLASTIC.sky, [w / 2, 0.11, d / 2], 0.085); tn(b, WOOD.pine, [w / 2, 0, d / 2], [[0.06, 0], [0.06, 0.012], [0.01, 0.02], [0.01, 0.03]], 12); return; }
			clutter(b, w, h, d, 77 + row + col * 3, true);
		} }));
		rug(b, RUG.braided, 5.9, 0.75, 1.0, 1.0);
		blocks(b, 6.0, 0.01, 0.7, 0.3, 77);
		satchel(b, W - 0.3, 0, 0.75, -HALF, PLASTIC.red);
		satchel(b, W - 0.3, 0, 0.42, -HALF + 0.2, PLASTIC.dark);
		for (let k = 0; k < 3; k++) put(b, XP + 0.05, 0, 0.012, 0, () => card(b, art(9), [0.5 + k * 0.42, 1.35 + 0.1 * (k % 2), 0.004], 0.15, 0.11));
		pendant(b, 5.95, HC, 1.0, 1.75, 'globe', { power: 1.4, range: 3.6, r: 0.18 });
		drapes(b, doors[2], CLOTH.confetti);
		// The parents' room: the bed fills it, clothes on hooks, a lamp on a shelf.
		put(b, W - 0.02, 0, 3.3, -HALF, () => bed(b, { w: 1.4, l: 1.92, frame: WOOD.oak, duvet: CLOTH.rose, sheet: CLOTH.white, pillows: [CLOTH.white, CLOTH.white], head: 0.8, seed: 9 }));
		put(b, 6.0, 0, ZK + 0.05, 0, () => coatHooks(b, 0, 1.7, [CLOTH.navy, CLOTH.linen, CLOTH.burgundy], 0.9));
		put(b, XP + 0.05, 0, D - 0.7, HALF, () => { rb(b, WOOD.oak, [0, 0.9, 0.1], 0.3, 0.012, 0.1, 0.005); tableLamp(b, 0.12, 0.912, 0.1, { base: CERAMIC.white, power: 0.9, range: 2.6 }); lyingBook(b, -0.14, 0.912, 0.1, 0.2, 18); });
		rod(b, METAL.black, [windows[2] - 0.6, 1.85, D - 0.06], [windows[2] + 0.6, 1.85, D - 0.06], 0.007, 6);
		curtain(b, CLOTH.rose, windows[2] - 0.58, 0.3, 1.84, 0.7, D - 0.06, 2.4, 1);
		curtain(b, CLOTH.rose, windows[2] + 0.28, 0.3, 1.84, 0.7, D - 0.06, 2.4, 4);
		pendant(b, 5.6, HC, 3.3, 1.8, 'drum', { power: 1.2, range: 3.4, r: 0.17 });
		// The genkan: everybody's shoes.
		shoes(b, 0.3, -0.15, D - 0.3, 0, CLOTH.leather, 'leather', 0.03);
		shoes(b, 0.65, -0.15, D - 0.32, 0.1, CLOTH.white, 'sneaker', 0.05);
		for (const [x, z, s, yaw] of [[0.98, D - 0.3, PLASTIC.yellow, 0.2], [0.5, D - 0.68, CLOTH.sky, -0.4], [0.95, D - 0.7, CLOTH.red, 0.5]] as const) put(b, x, -0.15, z, yaw, () => scaled(b, 0.62, () => shoes(b, 0, 0, 0, 0, s, s === PLASTIC.yellow ? 'boot' : 'sneaker', 0.25)));
		put(b, 0.012, 0, D - 0.45, HALF, () => coatHooks(b, 0, 1.25, [CLOTH.yellow, CLOTH.sky], 0.45));
	});
}

/** Flat 302, a musician's: an upright piano, guitars, records and something to play them on; the bedroom behind a sliding door. */
function flat302(b: MeshBuilder) {
	flat(b, unit(302), { wall: WALLS.cream, floor: FLOOR.walnut, hall: FLOOR.walnut, tile: TILE.charcoal, kitchen: WOOD.walnut, kitchenTile: TILE.white, door: METAL.black }, ({ W, doors }) => {
		const XP = 2.5, ZP = 2.85;
		wallRun(b, 'x', XP, 0.012, ZP, HC, [WALLS.cream, WALLS.teal], [[1.75, 2.55]]);
		wallRun(b, 'z', ZP, XP + 0.05, 3.27, HC, [WALLS.teal, WALLS.cream]);
		rb(b, WOOD.walnut, [XP + 0.07, 1.0, 1.36], 0.014, 0.99, 0.4, 0.005);
		bx(b, WALLS.teal, [(XP + W) / 2, 2.2, 0.016], (W - XP) / 2 - 0.05, 0.17, 0.004);
		// The music room: the piano on the west wall with the next piece open on it, a stand, guitars, the amplifier.
		put(b, 0.012, 0, 1.58, HALF, () => {
			piano(b);
			tn(b, WOOD.walnut, [0.5, 1.255, 0.15], [[0.05, 0], [0.012, 0.19], [0, 0.19]], 4);
			tableLamp(b, -0.5, 1.255, 0.15, { base: METAL.brass, power: 0.9, range: 2.8 });
			pile(b, 0.1, 1.255, 0.16, 6, PAPER.music, 0.11, 0.15, 3);
			framed(b, 0, 1.85, 0.42, 0.28, art(12), WOOD.ebony);
		});
		musicStand(b, 1.3, 0.85, 2.6);
		guitarOnStand(b, 0.38, 0.42, 0.5, WOOD.pine, WOOD.cherry);
		put(b, 0.62, 0, 0.012, 0, () => amplifier(b));
		put(b, XP - 0.05, 0, 0.9, -HALF, () => {
			shelving(b, { w: 1.5, h: 0.78, d: 0.36, skin: WOOD.walnut, rows: 2, cols: 2, fill: (row, col, w) => records(b, w - 0.01 - (row && col ? 0.2 : 0), row * 9 + col * 5 + 1) });
			turntable(b, -0.35, 0.78, 0.19);
			speaker(b, 0.3, 0.78, 0.18, -0.1, WOOD.walnut, 0.32);
			speaker(b, 0.62, 0.78, 0.18, -0.2, WOOD.walnut, 0.32);
			for (let k = 0; k < 2; k++) lean(b, -0.05 + k * 0.03, 0.78, 0.1 + k * 0.03, 0, -0.2, () => bx(b, [ROOM.PAPER, 30 + k * 11], [0, 0.157, 0], 0.157, 0.157, 0.0016));
			framed(b, -0.3, 1.65, 0.22, 0.3, art(2), WOOD.ebony);
			framed(b, 0.35, 1.6, 0.2, 0.2, art(13), WOOD.ebony);
		});
		rug(b, RUG.persian, 1.45, 1.4, 1.5, 2.1);
		put(b, 1.25, 0, ZP - 0.08, Math.PI, () => armchair(b, { skin: CLOTH.leather, cushion: CLOTH.mustard }));
		put(b, 0.5, 0, ZP - 0.22, 0, () => { table(b, { w: 0.42, h: 0.5, round: true, top: WOOD.walnut }); mug(b, 0.05, 0.5, 0.04, CERAMIC.tenmoku, FILL.coffee, 1); put(b, -0.03, 0.5, -0.06, 0.4, () => { tb(b, PLASTIC.black, [[-0.07, 0.03, 0], [-0.08, 0.12, 0], [0, 0.17, 0], [0.08, 0.12, 0], [0.07, 0.03, 0]], 0.006, 6); for (const x of [-0.07, 0.07]) ball(b, PLASTIC.black, [x, 0.035, 0], 0.02, 0.035, 0.035, 1); }); });
		floorLamp(b, 2.2, 0.3, { stem: METAL.black, power: 1.2, range: 3.4 });
		pendant(b, 1.3, HC, 1.5, 1.9, 'cone', { skin: METAL.brass, power: 1.8, range: 4.4, shadow: true });
		drapes(b, doors[0], CLOTH.burgundy);
		// The bedroom: a bed under the window's light, a wardrobe, a second guitar in its corner, a keyboard under the bed's foot.
		put(b, W - 0.57, 0, ZP - 0.05, Math.PI, () => bed(b, { w: 1.0, l: 1.95, frame: WOOD.walnut, duvet: CLOTH.charcoal, sheet: CLOTH.grey, pillows: [CLOTH.grey], head: 0.7, throwOver: CLOTH.burgundy, seed: 11 }));
		put(b, XP + 0.05, 0, 0.72, HALF, () => cabinet(b, { w: 1.1, h: 1.95, d: 0.55, skin: WOOD.walnut, cols: 2, plinth: 0.06, handle: METAL.brass }));
		put(b, W - 1.32, 0, ZP - 0.05, Math.PI, () => { cabinet(b, { w: 0.42, h: 0.5, d: 0.38, skin: WOOD.walnut, rows: 2, kind: 'drawers', handle: METAL.brass, knobs: true, plinth: 0.08 }); tableLamp(b, 0, 0.5, 0.19, { base: CERAMIC.black, power: 0.8, range: 2.6 }); });
		guitarOnStand(b, 3.38, 0.42, 0.3, WOOD.ebony, WOOD.walnut);
		rug(b, RUG.kilim, 3.3, 1.3, 0.7, 1.6);
		put(b, W - 0.016, 0, 1.3, -HALF, () => { card(b, PAPER.poster, [0, 1.55, 0.004], 0.25, 0.35); });
		dish(b, 3.55, HC, 1.3, { power: 1.3, range: 3.6 });
		drapes(b, doors[1], CLOTH.navy);
		shoes(b, 0.4, -0.15, DEPTH - 0.32, 0.1, CLOTH.blackLeather, 'boot', 0.05);
		shoes(b, 0.85, -0.15, DEPTH - 0.4, -0.1, CLOTH.white, 'sneaker');
		put(b, 0.012, 0, DEPTH - 0.45, HALF, () => coatHooks(b, 0, 1.5, [CLOTH.blackLeather, CLOTH.canvas], 0.5));
	});
}

/** The inside of the flats and the lobby: the renderer draws them only from near the block. */
export function interiors(b: MeshBuilder) {
	// (For the sound of footsteps: the lobby is tiled.)
	within(b, translation(LOBBY.x0, FL(0) - 0.15, IN_N), () => floorIs(b, 'tile', 0, LOBBY.x1 - LOBBY.x0, 0, DEPTH + WALL));
	flat101(b);
	flat203(b);
	lobby(b);
	flat102(b);
	flat201(b);
	flat204(b);
	flat301(b);
	flat302(b);
}

/** The block's footprint (for the renderer's groups) and its interiors' reach. */
export const BLOCK_GROUP = { u: BLOCK.u, v: BLOCK.v, r: 9 };
