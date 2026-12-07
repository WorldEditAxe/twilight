// A building one can walk through. Every lot of the street is one: a shop on the ground floor behind an open front,
// a stairwell beside it with its own door on the street, and on every floor above, a flat or an office (two, where
// the lot is wide and the stairs stand in the middle) entered from the stairs' landing. Nothing behind a window is a
// picture: the windows are holes in the wall with glass in them, and the rooms behind are rooms.
//
// Laid out in the frame of the building's street wall (scene/frame.ts): u along it from 0 to W, o out of it (the rooms
// lie between o = -0.2 and o = -6.5), y up. A storey is drawn as two chunks (scene/world.ts): its shell and what hangs
// high in it, and what stands on its floor; the renderer draws a chunk only when it can be seen (neon.ts).
//
//   the stairwell, seen from above (2.2 m wide inside):      street
//                                                     ┌──────────────┐  o = -0.2
//                                                     │   landing    │  doors to the rooms in its side walls
//                                                     ├──────┬┬──────┤  o = -2.0
//                                                     │ up   ││ down │  two flights either side of a spine wall
//                                                     ├──────┴┴──────┤
//                                                     │ half landing │
//                                                     └──────────────┘  o = -5.3

import { M, MeshBuilder, auditScope, scoped } from './mesh';
import { along, at, boxIn, normalOf, on, type Frame } from './frame';
import * as props from './props';
import { F_GLASS, type Box, type World } from './world';
import type { Sign, SignAtlas } from './signs';
import type { Surface } from './physics';
import type { Vec3 } from './timeline';
import { KINDS, SHOPS, furnishUnit, pieceMesh, type Site } from './units';
import { dressFlank, dressFront, type FrontLayout, type StreetProps } from './dressing';

type RGB = [number, number, number];
type Rect = [number, number, number, number];
/** A hole in a wall: from a0 to a1 along it, from y0 to y1 up it. */
type Hole = [number, number, number, number];

/** Wall thickness, how deep the rooms go, the ground storey's floor and ceiling, a storey's height above it. */
export const T = 0.2, DEPTH = 6.5, FLOOR = 0.1, CEIL = 3.3, GROUND = 3.6, STOREY = 3.1;
/** The stairwell: its width inside, where its flights begin and where its half landing ends, a tread's depth. */
const WELL_WALL: RGB = [0.56, 0.55, 0.5];
const WELL = 2.2, HALL = -2.0, WELL_BACK = -5.3, TREAD = 0.26, DOOR_W = 1.0, DOOR_H = 2.05, DOOR_O = -1.1;

/** What the street gives a building to work with. */
export interface Street {
	w: World;
	atlas: SignAtlas;
	random: () => number;
	/** Runs `fill` with `random` drawing from a generator of its own (seeded from the street's). */
	seeded: (fill: () => void) => void;
	props: StreetProps;
	/** A sign standing out from the wall: its middle at (u, y), `height` tall, `reach` off the wall. */
	bladeSign: (f: Frame, s: Sign, u: number, y: number, height: number, reach: number) => void;
	flatSign: (f: Frame, s: Sign, u: number, y: number, out: number, width: number, height: number, gain?: number) => void;
	/** Hangs the building's signs on a wall W wide and H high. */
	dress: (f: Frame, W: number, H: number, floors: number, signs: number) => void;
}

/** One face of a wall in the plane o = c ('o': it runs along u) or u = c ('u': it runs along o), looking the way of
 *  `facing` along that axis, from a0 to a1 and y0 to y1, less its holes. */
function face(b: MeshBuilder, plane: 'o' | 'u', c: number, facing: number, a0: number, a1: number, y0: number, y1: number, holes: Hole[] = []): void {
	const q = (p0: number, p1: number, q0: number, q1: number) => {
		if (p1 - p0 < 1e-4 || q1 - q0 < 1e-4) return;
		if (plane === 'o') { if (facing > 0) b.quad([p0, q0, c], [p1, q0, c], [p1, q1, c], [p0, q1, c]); else b.quad([p1, q0, c], [p0, q0, c], [p0, q1, c], [p1, q1, c]); }
		else if (facing > 0) b.quad([c, q0, p1], [c, q0, p0], [c, q1, p0], [c, q1, p1]);
		else b.quad([c, q0, p0], [c, q0, p1], [c, q1, p1], [c, q1, p0]);
	};
	let a = a0;
	for (const h of holes.filter((h) => h[1] > a0 && h[0] < a1).sort((x, y) => x[0] - y[0])) {
		q(a, h[0], y0, y1); q(h[0], h[1], y0, Math.max(y0, h[2])); q(h[0], h[1], Math.min(y1, h[3]), y1);
		a = h[1];
	}
	q(a, a1, y0, y1);
}
/** The four sides of a hole through a wall that lies between c0 and c1 (c0 > c1 for an 'o' wall, c0 < c1 for a 'u' wall). */
function reveal(b: MeshBuilder, plane: 'o' | 'u', c0: number, c1: number, h: Hole, sill = true): void {
	const [h0, h1, y0, y1] = h;
	if (plane === 'o') {
		if (sill) b.quad([h0, y0, c0], [h1, y0, c0], [h1, y0, c1], [h0, y0, c1]);
		b.quad([h0, y1, c1], [h1, y1, c1], [h1, y1, c0], [h0, y1, c0]);
		b.quad([h0, y0, c0], [h0, y0, c1], [h0, y1, c1], [h0, y1, c0]);
		b.quad([h1, y0, c1], [h1, y0, c0], [h1, y1, c0], [h1, y1, c1]);
	} else {
		if (sill) b.quad([c0, y0, h1], [c1, y0, h1], [c1, y0, h0], [c0, y0, h0]);
		b.quad([c0, y1, h0], [c1, y1, h0], [c1, y1, h1], [c0, y1, h1]);
		b.quad([c0, y0, h0], [c1, y0, h0], [c1, y1, h0], [c0, y1, h0]);
		b.quad([c1, y0, h1], [c0, y0, h1], [c0, y1, h1], [c1, y1, h1]);
	}
}
/** A floor (looking up) or a ceiling (looking down) at height y. */
function slab(b: MeshBuilder, u0: number, u1: number, o0: number, o1: number, y: number, up: boolean): void {
	if (up) b.quad([u0, y, o1], [u1, y, o1], [u1, y, o0], [u0, y, o0]);
	else b.quad([u0, y, o0], [u1, y, o0], [u1, y, o1], [u0, y, o1]);
}

/** The openings of the six kinds of window bay (scene/props.ts), in a bay 1.9 m wide: centre, width, bottom, top. */
const OPENING: (Rect | null)[] = [[0, 1.4, 1.075, 2.225], [0, 1.4, 1.075, 2.225], [0, 1.5, 0.175, 2.125], [-0.35, 0.6, 1.65, 2.15], [0, 1.72, 0.51, 2.69], null];

export interface Plan {
	/** The shop on the ground floor (a kind of scene/units.ts), where the stairs stand, and which flank is a street wall. */
	shop: number;
	stair: 'lo' | 'hi' | 'mid';
	flank: 'lo' | 'hi' | null;
	depth: number;
	signs: number;
	wall: [RGB, number];
	name: string;
	/** Why nobody can walk into it (it stands outside the map), if nobody can. */
	closed?: string;
	/** Its street wall is not on a street (another building stands against it): nothing is put before it. */
	hidden?: boolean;
}

/** Builds the building on the lot of width W whose street wall is `f`, `floors` storeys high; its height. */
export function building(st: Street, f: Frame, W: number, floors: number, plan: Plan): number {
	const { w, random } = st;
	const chance = (p: number) => random() < p;
	const H = GROUND + (floors - 1) * STOREY, wall = plan.wall;
	const hullIndex = w.interiors.length, hull = boxIn(f, T - 0.1, W - T + 0.1, -DEPTH - 0.1, -0.02, 0, H - 0.2);         // (to the middle of its walls: a point on a wall is indoors)
	const n = normalOf(f), origin = at(f, 0, 0, 0);
	const frontSide = Math.abs(n[0]) > 0.5 ? (n[0] > 0 ? 1 : 0) : n[2] > 0 ? 3 : 2;
	w.interiors.push({ ...hull, ambient: 0, front: frontSide, hull: true, name: plan.name });
	const fronts = [n[0], n[2], n[0] * origin[0] + n[2] * origin[2]];
	if (plan.flank) {
		// (the flank's plane: through u = 0 looking down the wall, or through u = W looking up it)
		const c = Math.cos(f.a), s = Math.sin(f.a), sign = plan.flank === 'lo' ? -1 : 1, p = at(f, plan.flank === 'lo' ? 0 : W, 0, 0);
		fronts.push(sign * c, -sign * s, sign * c * p[0] - sign * s * p[2]);
	}
	const collide = (u0: number, u1: number, o0: number, o1: number, y0: number, y1: number, surface?: Surface) => w.colliders.push({ ...boxIn(f, u0, u1, o0, o1, y0, y1), surface });
	const level = (lv: number) => (lv === 0 ? { y0: FLOOR, yc: CEIL, yt: GROUND } : { y0: GROUND + (lv - 1) * STOREY, yc: GROUND + (lv - 1) * STOREY + 2.8, yt: GROUND + lv * STOREY });

	// -- the plan: where the stairwell is, and the rooms either side of it (inside faces) --------------------------------
	const s0 = plan.stair === 'lo' ? T : plan.stair === 'hi' ? W - T - WELL : W / 2 - WELL / 2, s1 = s0 + WELL;
	const units: [number, number][] = [];
	if (s0 - T > T + 2) units.push([T, s0 - T]);
	if (W - T - (s1 + T) > 2) units.push([s1 + T, W - T]);

	const b = new MeshBuilder(8192);
	b.fine = true;
	b.reset().translate(...origin).rotY(f.a);
	auditScope('building: front');

	// -- the street wall: bays of windows, each a hole with a frame in it -------------------------------------------------
	const nb = Math.max(2, Math.floor((W - 0.6) / 1.9)), bw = (W - 0.6) / nb, sx = bw / 1.9;
	const style = Math.floor(random() * 3);                         // flats, offices, mixed
	const bays = (name: string) => [0, 1, 2, 3, 4, 5].map((k) => w.mesh(`${name}${k}`, (c) => props.windowBay(k, c), true, 30, 0.006));
	const bayMesh = bays('window');
	const pane = w.mesh('glassPane', () => props.panel(M.GLASS, false), false, 0, 0.004);
	/** Per storey above the ground: the window holes in the street wall. */
	const holesOf: Hole[][] = [];
	const layout: FrontLayout = { W, H, floors, s0, s1, shops: [], bays: [], tenants: [], y0: (lv) => level(lv).y0 };
	for (let lv = 1; lv < floors; lv++) {
		const { y0 } = level(lv), holes: Hole[] = [];
		const use = units.length ? Math.floor(random() * 3) : 0;
		for (let i = 0; i < nb; i++) {
			const u = 0.3 + bw * (i + 0.5);
			const unit = units.find((r) => u - 0.8 * sx > r[0] + 0.05 && u + 0.8 * sx < r[1] - 0.05), inWell = u - 0.7 * sx > s0 && u + 0.7 * sx < s1;
			let kind = !unit ? (inWell ? 3 : 5) : style === 1 ? 4 : style === 0 ? (chance(0.6) ? 2 : chance(0.5) ? 1 : 0) : use === 0 ? 4 : chance(0.5) ? 1 : 0;
			// (a window over the well's small pane would cross the wall beside it: only the pane's own half fits)
			if (kind === 3 && !(u - 0.7 * sx > s0 + 0.05)) kind = 5;
			const open = OPENING[kind];
			w.add(bayMesh[kind], on(f, u, y0, 0, sx, 1, 1), [1, 1, 1, 0], [random(), 1, 0, 0]);
			(layout.bays[lv] ??= []).push({ u, kind, sx });
			if (!open) continue;
			const hole: Hole = [u + (open[0] - open[1] / 2) * sx, u + (open[0] + open[1] / 2) * sx, y0 + open[2], y0 + open[3]];
			holes.push(hole);
			w.add(pane, on(f, (hole[0] + hole[1]) / 2, (hole[2] + hole[3]) / 2, 0.036, hole[1] - hole[0], hole[3] - hole[2], 1), [1, 1, 1, 0], [random(), 0, 0, 0], F_GLASS);
		}
		holesOf[lv] = holes;
	}
	// The wall itself above the shop fronts, with its holes and their reveals; ledges, piers, a parapet.
	b.mat(wall[0], 0.7, wall[1] === M.RIBBED ? 0.6 : 0, wall[1]);
	for (let lv = 1; lv < floors; lv++) {
		const { y0, yt } = level(lv);
		face(b, 'o', 0, 1, 0, W, lv === 1 ? 3.4 : y0, yt, holesOf[lv]);
		for (const h of holesOf[lv]) reveal(b, 'o', 0, -T, h);
	}
	b.mat([wall[0][0] * 0.8, wall[0][1] * 0.8, wall[0][2] * 0.8], 0.8, 0, M.CONCRETE);
	for (let fl = 1; fl < floors; fl++) b.rbox(W / 2, GROUND + (fl - 1) * STOREY - 0.12, 0.04, W, 0.22, 0.1, 0.02);
	b.rbox(0.14, H / 2 + 1.7, 0.04, 0.28, H - 3.4, 0.1, 0.02).rbox(W - 0.14, H / 2 + 1.7, 0.04, 0.28, H - 3.4, 0.1, 0.02);
	b.rbox(W / 2, H + 0.35, -0.1, W, 0.7, 0.3, 0.03);
	// The flanks and the roof. A flank on a street has windows of its own, into the rooms behind it.
	b.mat(wall[0], 0.7, wall[1] === M.RIBBED ? 0.6 : 0, wall[1]);
	const flankHoles = (lv: number): Hole[] => (lv === 0 ? [[-4.2, -1.4, 0.95, 2.5]] : [[-2.7, -1.3, level(lv).y0 + 1.075, level(lv).y0 + 2.225], [-5.3, -3.9, level(lv).y0 + 1.075, level(lv).y0 + 2.225]]);
	for (const side of ['lo', 'hi'] as const) {
		const c = side === 'lo' ? 0 : W, out = side === 'lo' ? -1 : 1, open = plan.flank === side;
		for (let lv = 0; lv < floors; lv++) {
			const { y0, yt } = level(lv), holes = open ? flankHoles(lv) : [];
			face(b, 'u', c, out, -plan.depth, 0, lv === 0 ? 0 : y0, yt, holes);
			for (const h of holes) {
				reveal(b, 'u', side === 'lo' ? 0 : W - T, side === 'lo' ? T : W, h);
				const turn = side === 'lo' ? -Math.PI / 2 : Math.PI / 2, mid = (h[0] + h[1]) / 2;
				if (lv > 0) w.add(bayMesh[0], on(f, c, y0, mid, 1, 1, 1, turn), [1, 1, 1, 0], [random(), 1, 0, 0]);
				else { b.mat([0.5, 0.51, 0.52], 0.35, 0.9); for (const e of [h[0], h[1], mid]) b.bev(c + out * 0.02, (h[2] + h[3]) / 2, e, 0.07, h[3] - h[2] + 0.06, 0.06); b.bev(c + out * 0.02, h[2] - 0.02, mid, 0.12, 0.05, h[1] - h[0] + 0.1).bev(c + out * 0.02, h[3] + 0.02, mid, 0.09, 0.05, h[1] - h[0] + 0.1); b.mat(wall[0], 0.7, 0, wall[1]); }
				w.add(pane, on(f, c + out * 0.036, (h[2] + h[3]) / 2, mid, h[1] - h[0], h[3] - h[2], 1, turn), [1, 1, 1, 0], [random(), 0, 0, 0], F_GLASS);
			}
		}
	}
	b.mat([0.12, 0.12, 0.12], 0.8, 0, M.CONCRETE);
	slab(b, 0, W, -plan.depth, 0, H, true);
	// A drain pipe down one corner, clipped to the wall.
	b.mat([0.5, 0.48, 0.42], 0.6).tube([[0.42, H, 0.1], [0.42, 0.3, 0.1], [0.42, 0.12, 0.25]], 0.05, 14);
	for (let y = 1.5; y < H; y += 2.4) b.mat([0.4, 0.4, 0.4], 0.5, 0.7).bev(0.42, y, 0.08, 0.16, 0.04, 0.14);
	w.sound.drips.push(at(f, 0.42, 0, 0.4));

	// -- what stops the walker: the outer walls, the back, the roof, the street wall above the shops --------------------------
	collide(0, T, -plan.depth, 0, 0, H + 0.7); collide(W - T, W, -plan.depth, 0, 0, H + 0.7);
	collide(0, W, -plan.depth, -DEPTH, 0, H + 0.7);
	collide(0, W, -plan.depth, 0, H - 0.3, H + 0.7);
	collide(0, W, -T, 0.02, 3.3, H);
	collide(s0 - T, s1 + T, -DEPTH, WELL_BACK, 0, H);

	// -- storey by storey ---------------------------------------------------------------------------------------------------
	const lampIn = (box: Box) => (pos: Vec3, color: Vec3, radius: number, shadow = false, size = 0.5) => w.lights.push({ pos, radius, color, dir: [0, 0, 0], cone: -1, size, flicker: 0, indoor: true, shadow, box });
	/** How much brighter a room's lamps burn than the furnishers ask (they were written for darker rooms): a main lamp
	 *  makes a pool of light under it, the others fill in. */
	const brighter = (c: Vec3, k: number): Vec3 => [c[0] * k, c[1] * k, c[2] * k];
	/** Furnishes a room through the callbacks of a Site, and adds it to the street as its two chunks. */
	const room = (lv: number, a0: number, a1: number, kind: number, shell: MeshBuilder, extra: Partial<Site>, doorSide: 0 | 2 | 3, seed: number) => {
		const { y0, yc } = level(lv), g = along(f, a0 - T), UW = a1 - a0 + 2 * T;
		const low: (() => void)[] = [], high: (() => void)[] = [];
		let list = low;
		const fb = new MeshBuilder(4096);
		fb.fine = true;
		fb.reset().translate(...at(g, 0, 0, 0)).rotY(g.a);
		// (the box its lamps are kept to: the room and half of its walls' thickness, and the street before its windows)
		const box = boxIn(g, T - 0.1, UW - T + 0.1, -DEPTH - 0.1, 2.2, y0 - 0.12, yc + 0.12), light = lampIn(box);
		const inner = boxIn(g, T, UW - T, -DEPTH, lv === 0 ? 0 : -T, y0, yc);
		const site: Site = {
			kind, b: fb, W: UW, D: DEPTH, FLOOR: y0, CEIL: yc, door: UW / 2, atlas: st.atlas, random, front: lv === 0 ? 0 : -T, level: lv, seed, entry: doorSide, lit: true,
			windows: lv === 0 ? [] : holesOf[lv].filter((h) => h[0] > a0 && h[1] < a1).map((h) => [h[0] - a0 + T, h[1] - a0 + T, h[2], h[3]] as Rect),
			put: (mesh, u, y, o, scale, turn, a, glow = 0, extra2 = 0, sd?: number) => { const rows = on(g, u, y, o, scale[0], scale[1], scale[2], turn), bb: Rect = [sd ?? random(), glow, 0, extra2]; list.push(() => w.add(mesh, rows, a, bb, 0)); },
			glass: (u, y, o, width, height, turn, cold = false) => { const rows = on(g, u, y, o, width, height, 1, turn), bb: Rect = [random(), 0, 0, cold ? 1 : 0]; list.push(() => w.add(pane, rows, [1, 1, 1, 0], bb, F_GLASS)); },
			lamp: (u, y, o, color, radius, shadow = false, within) => (within ? lampIn(boxIn(g, Math.max(T - 0.1, within[0]), Math.min(UW - T + 0.1, within[1]), Math.max(-DEPTH - 0.1, within[2]), within[3], y0 - 0.12, yc + 0.12)) : light)(at(g, u, y, o), kind < 3 ? color : brighter(color, shadow ? 2.4 : 1.6), radius, shadow),
			mesh: (name, make, lodDistance = 8, minSize = 0.01) => w.mesh(name, (c) => scoped(`piece: ${name}`, c, () => make(c)), lodDistance > 0, lodDistance, minSize),
			sign: (sg, side, alongWall, y, width, height, gain) => {
				const o2 = side === 0 ? at(g, T, 0, 0) : side === 1 ? at(g, T, 0, -DEPTH) : at(g, UW - T, 0, -DEPTH);
				st.flatSign({ ox: o2[0], oz: o2[2], a: g.a + [Math.PI / 2, 0, -Math.PI / 2][side] }, sg, alongWall, y, 0.02, width, height, gain);
				const last = w.lights[w.lights.length - 1];
				if (last && !last.box) { last.box = box; last.indoor = true; }
			},
			solid: (u0, u1, o0, o1, y1, surface) => w.solids.push({ ...boxIn(g, u0, u1, o0, o1, y0 - (lv === 0 ? FLOOR : 0), y1 + y0), surface }),
			steam: (u, y, o) => w.vents.push(at(g, u, y, o)),
			hi: (fill) => { list = high; fill(); list = low; },
			...extra
		};
		// (the signs a furnisher hangs on the walls are added as it goes: they stay outside the chunks, few as they are)
		st.seeded(() => furnishUnit(site));
		const meta = { min: inner.min, max: inner.max, fronts, hull: hullIndex, level: lv };
		w.chunk({ ...meta, reach: 80, sill: -1 }, () => { w.unique(shell, 0); high.forEach((add) => add()); });
		w.chunk({ ...meta, reach: lv === 0 ? 46 : 34, sill: lv === 0 ? -1 : y0 + 1.0 }, () => { w.unique(fb, 0); low.forEach((add) => add()); });
		// Where to stand to look at it, and the way in: from before its door, through it, to the middle of the room.
		const eye = y0 + 1.65, mid = (T + UW - T) / 2;
		const route: Vec3[] = doorSide === 3 ? [at(g, UW / 2, 1.65, 1.6), at(g, UW / 2, eye, -0.8), at(g, UW / 2, eye, -1.5)]
			: [at(g, doorSide === 0 ? -T - 0.9 : UW + T + 0.9, eye, DOOR_O), at(g, doorSide === 0 ? T + 0.7 : UW - T - 0.7, eye, DOOR_O), at(g, doorSide === 0 ? T + 1.3 : UW - T - 1.3, eye, -1.75)];
		// (a flat is looked at from its genkan, across to the far corner: the rooms and what divides them)
		const home = kind === 20 || kind === 21, in_ = home ? 1.25 : Math.min(1.9, (UW - 2 * T) / 2 + 0.2), from = at(g, doorSide === 3 ? UW / 2 : doorSide === 0 ? T + in_ : UW - T - in_, eye, doorSide === 3 ? -0.5 : -0.55);
		const to = home ? at(g, doorSide === 0 ? UW - T - 1.0 : T + 1.0, y0 + 0.9, -4.4) : at(g, mid, y0 + 1.0, -DEPTH * 0.62);
		w.places.push({ name: `${plan.name} ${lv === 0 ? 'ground' : lv + 1 + 'F'}: ${KINDS[kind]?.name ?? kind}`, kind, level: lv, hull: hullIndex, route, view: [...from, Math.atan2(to[0] - from[0], -(to[2] - from[2])), -0.12] });
	};

	// The ground floor: the shops. The lot's own trade takes the wider side; with the stairs in the middle, the other
	// side is a second, smaller shop.
	const shopSides = units.slice().sort((x, y) => y[1] - y[0] - (x[1] - x[0]));
	shopSides.forEach((r, i) => {
		const kind = i === 0 ? plan.shop : SHOPS[Math.floor(random() * SHOPS.length)], k = KINDS[kind]!;
		layout.shops.push({ a0: r[0], a1: r[1], door: (r[0] + r[1]) / 2, kind, timber: k.timber, glazed: k.glazed, tone: k.tone });
		shopRoom(st, b, f, r[0], r[1], kind, room, i, plan.flank && Math.abs((plan.flank === 'lo' ? T : W - T) - (plan.flank === 'lo' ? r[0] : r[1])) < 0.01 ? plan.flank : null);
	});

	// The storeys above: the rooms.
	const lively = random();
	for (let lv = 1; lv < floors; lv++) {
		const { y0, yc, yt } = level(lv);
		units.forEach((r, i) => {
			const [a0, a1] = r, sb = new MeshBuilder(1024), doorLo = a0 > s0;        // (its door is in its low wall when the stairs are below it)
			sb.reset().translate(...origin).rotY(f.a);
			auditScope('building: rooms');
			const kind = pickKind(random, style, lv), k = KINDS[kind]!;
			(layout.tenants[lv] ??= []).push({ a0, a1, kind });
			const door: Hole = [DOOR_O - DOOR_W / 2, DOOR_O + DOOR_W / 2, y0, y0 + DOOR_H];
			const openFlank = plan.flank && Math.abs((plan.flank === 'lo' ? T : W - T) - (plan.flank === 'lo' ? a0 : a1)) < 0.01 ? plan.flank : null;
			sb.mat(k.floor[1], k.floor[2], 0, k.floor[0]);
			slab(sb, a0, a1, -DEPTH, -T, y0, true);
			sb.mat([0.78, 0.78, 0.75], 0.85, 0, M.PAINTED);
			slab(sb, a0, a1, -DEPTH, -T, yc, false);
			// (every tenant painted their own: the kind's colour, warmer or cooler, lighter or darker)
			let wallTone: RGB = k.wall;
			st.seeded(() => { const warm = (random() - 0.5) * 0.07, light = 0.82 + random() * 0.26; wallTone = [Math.min(0.62, (k.wall[0] + warm) * light), Math.min(0.62, k.wall[1] * light), Math.min(0.62, (k.wall[2] - warm) * light)]; });
			sb.mat(wallTone, 0.75, 0, M.PAINTED);
			face(sb, 'o', -T, -1, a0, a1, y0, yc, holesOf[lv]);
			face(sb, 'o', -DEPTH, 1, a0, a1, y0, yc);
			face(sb, 'u', a0, 1, -DEPTH, -T, y0, yc, doorLo ? [door] : openFlank === 'lo' ? flankHoles(lv) : []);
			face(sb, 'u', a1, -1, -DEPTH, -T, y0, yc, !doorLo ? [door] : openFlank === 'hi' ? flankHoles(lv) : []);
			reveal(sb, 'u', doorLo ? a0 - T : a1, doorLo ? a0 : a1 + T, door, false);
			slab(sb, doorLo ? a0 - T : a1, doorLo ? a0 : a1 + T, door[0], door[1], y0, true);          // the threshold
			// A skirting board round the room (broken at the door), and a board on the sill of every window.
			sb.mat(tatamiTrim(kind), 0.5, 0, kind === 21 ? M.WOOD : M.PLAIN);
			sb.rbox((a0 + a1) / 2, y0 + 0.04, -DEPTH + 0.007, a1 - a0, 0.08, 0.014, 0.004).rbox((a0 + a1) / 2, y0 + 0.04, -T - 0.007, a1 - a0, 0.08, 0.014, 0.004);
			for (const [c, hasDoor] of [[a0 + 0.007, doorLo], [a1 - 0.007, !doorLo]] as const) {
				if (hasDoor) sb.rbox(c, y0 + 0.04, (-DEPTH + door[0] - 0.06) / 2, 0.014, 0.08, door[0] - 0.06 + DEPTH, 0.004).rbox(c, y0 + 0.04, (door[1] + 0.06 - T) / 2, 0.014, 0.08, -T - door[1] - 0.06, 0.004);
				else sb.rbox(c, y0 + 0.04, (-DEPTH - T) / 2, 0.014, 0.08, DEPTH - T, 0.004);
			}
			for (const h of holesOf[lv]) if (h[0] > a0 && h[1] < a1 && h[2] - y0 > 0.4) sb.rbox((h[0] + h[1]) / 2, h[2] - 0.011, -T - 0.035, h[1] - h[0] + 0.12, 0.022, 0.1, 0.006);
			collide(a0 - T, a1 + T, -DEPTH, -T, y0 - 0.3, y0, k.surface);
			// The wall between the room and the stairs, around its door.
			const p0 = doorLo ? a0 - T : a1, p1 = p0 + T;
			collide(p0, p1, -DEPTH, door[0], y0, yt); collide(p0, p1, door[1], -T, y0, yt); collide(p0, p1, door[0], door[1], y0 + DOOR_H, yt);
			room(lv, a0, a1, kind, sb, { lit: random() < 0.45 + 0.5 * lively || lv === 1, wallTone }, doorLo ? 0 : 2, i);
		});
	}
	if (floors > 1 && !units.length) throw new Error('a lot too narrow for a room');

	// The stairwell, storey by storey.
	const stairs: World['stairs'][number] = { name: plan.name, hull: hullIndex, entry: at(f, (s0 + s1) / 2, 1.65, 1.5), closed: plan.closed, levels: [] };
	w.stairs.push(stairs);
	const treadMesh = w.mesh('stairTread', (c) => { const m = new MeshBuilder(); auditScope('stairs: tread', c); m.mat([0.34, 0.34, 0.33], 0.75, 0, M.CONCRETE).rbox(0, -0.025, 0, 1.0, 0.05, TREAD + 0.03, c ? 0.002 : 0.012); m.mat([0.55, 0.56, 0.57], 0.35, 0.9).rbox(0, -0.004, TREAD / 2 - 0.012, 0.98, 0.012, 0.045, 0.004); auditScope(''); return m.build(); }, true, 14, 0.004);
	const fit = wellFittings(w);
	for (let lv = 0; lv < floors; lv++) {
		const { y0, yt } = level(lv), top = lv === floors - 1, sb = new MeshBuilder(1024);
		sb.reset().translate(...origin).rotY(f.a);
		auditScope('building: stairs');
		const risers = lv === 0 ? 9 : 8, rise = (yt - y0) / (risers * 2), oL = HALL - (risers - 1) * TREAD, yL = y0 + risers * rise, mid = (s0 + s1) / 2;
		const wellBox = boxIn(f, s0 - 0.1, s1 + 0.1, WELL_BACK - 0.1, lv === 0 ? 2.0 : 0.3, y0 - 0.3, yt - 0.26), light = lampIn(wellBox);
		// (the way up, for the walk test: along the landing, up the first flight, round the half landing, up the second)
		stairs.levels.push({ hall: at(f, mid, y0, -1.1), up: top ? [] : [at(f, s0 + 0.5, y0, HALL + 0.25), at(f, s0 + 0.5, yL, oL - 0.6), at(f, s0 + 1.7, yL, oL - 0.6), at(f, s0 + 1.7, yt, HALL + 0.25)] });
		const adds: (() => void)[] = [];
		const put = (mesh: number, u: number, y: number, o: number, turn = 0, scale: Vec3 = [1, 1, 1], tint: Rect = [1, 1, 1, 0], glow = 0) => { const rows = on(f, u, y, o, scale[0], scale[1], scale[2], turn), bb: Rect = [random(), glow, 0, 0]; adds.push(() => w.add(mesh, rows, tint, bb, 0)); };
		// The landing: terrazzo underfoot, painted walls with a dado, the window (or the street door) in front.
		sb.mat([0.33, 0.34, 0.33], 0.6, 0, M.CONCRETE);
		slab(sb, s0, s1, HALL, lv === 0 ? 0 : -T, y0, true);
		collide(s0, s1, HALL, lv === 0 ? 0.02 : -T, y0 - 0.25, y0, 'concrete');
		const doorway: Hole = [mid - 0.55, mid + 0.55, 0, 2.25], hole = lv === 0 ? [doorway] : holesOf[lv].filter((h) => h[0] > s0 && h[1] < s1);
		sb.mat(WELL_WALL, 0.85, 0, M.CONCRETE);
		face(sb, 'o', -T, -1, s0, s1, y0, yt, hole);
		const doorOf = (r: [number, number] | undefined): Hole[] => (r && lv > 0 ? [[DOOR_O - DOOR_W / 2, DOOR_O + DOOR_W / 2, y0, y0 + DOOR_H]] : []);
		const below = units.find((r) => r[1] < s0), above = units.find((r) => r[0] > s1);
		face(sb, 'u', s0, 1, WELL_BACK, -T, y0, yt, doorOf(below));
		face(sb, 'u', s1, -1, WELL_BACK, -T, y0, yt, doorOf(above));
		face(sb, 'o', WELL_BACK, 1, s0, s1, y0, yt);
		if (lv === 0) {
			// The street door: a hole in the street wall, its frame, a steel leaf standing open, a step.
			b.mat(wall[0], 0.7, 0, wall[1]);
			face(b, 'o', 0, 1, s0 - T, s1 + T, 0, 3.4, [doorway]);
			reveal(b, 'o', 0, -T, doorway, false);
			slab(b, doorway[0], doorway[1], -T, 0.02, FLOOR, true);
			b.mat([0.36, 0.36, 0.35], 0.8, 0, M.CONCRETE).quad([doorway[0], 0, 0.02], [doorway[1], 0, 0.02], [doorway[1], FLOOR, 0.02], [doorway[0], FLOOR, 0.02]);
			collide(s0 - T, doorway[0], -T, 0.02, 0, 3.4); collide(doorway[1], s1 + T, -T, 0.02, 0, 3.4); collide(doorway[0], doorway[1], -T, 0.02, 2.25, 3.4);
			put(fit.streetDoor, doorway[0] + 0.03, FLOOR, -T - 0.03, Math.PI / 2 - 0.12);
			w.entries.push(at(f, mid, 0, 0));
			put(fit.mailboxes, s1 - 0.09, FLOOR + 1.0, -1.1, -Math.PI / 2);
			put(fit.umbrellas, s0 + 0.3, FLOOR, -0.55, 0.4);
			put(fit.mat, mid, FLOOR, -0.75, 0);
			w.places.push({ name: `${plan.name}: stairwell`, kind: -1, level: 0, hull: hullIndex, route: [at(f, mid, 1.65, 1.5), at(f, mid, FLOOR + 1.65, -1.2)], view: [...at(f, mid, FLOOR + 1.65, -0.6), -f.a, 0.25] });
			// (a cupboard closes the space under the second flight)
			sb.mat(WELL_WALL, 0.85, 0, M.CONCRETE);
			face(sb, 'o', HALL, 1, s0 + 1.2, s1, y0, yL - 0.2);
			collide(s0 + 1.2, s1, oL, HALL, 0, yL - 0.2);
			put(fit.meterDoor, s0 + 1.7, FLOOR, HALL + 0.012, 0);
		}
		// What a walk-up's stairs collect. On every landing: the storey's number on an enamel plate, the rooms' numbers by
		// their doors, the door of the pipe shaft where no flat opens, conduit under the ceiling, a notice or two,
		// somebody's umbrellas or newspapers; at the foot of the stairs the notice board and a bicycle.
		st.seeded(() => {
			const panel = (kind: 'number' | 'notice' | 'poster', index: number, u: number, y: number, o: number, turn: number, width: number, height: number) => { const list = st.atlas.of[kind], rect = list[Math.min(list.length - 1, index)].rect, rows = on(f, u, y, o, width, height, 1, turn), seedOf = random(); adds.push(() => w.add(fit.paper, rows, rect, [seedOf, 0, 0, 0], 0)); };
			const any = (n: number) => Math.floor(random() * n);
			// (the wall of the well no door opens in on this storey, if there is one: +1 the high wall, -1 the low)
			const free = lv === 0 ? -1 : !above ? 1 : !below ? -1 : 0, wallU = (side: number) => (side > 0 ? s1 - 0.012 : s0 + 0.012), faceOf = (side: number) => (side > 0 ? -Math.PI / 2 : Math.PI / 2);
			if (lv > 0) {
				if (free) {
					put(fit.shaftDoor, wallU(free), y0, -1.25, faceOf(free));
					panel('number', lv, wallU(free), y0 + 1.75, -0.5, faceOf(free), 0.26, 0.13);
					if (chance(0.6)) panel('notice', any(8), wallU(free), y0 + 1.35 + random() * 0.2, -0.52, faceOf(free) , 0.21, 0.3);
				} else panel('number', lv, wallU(1), y0 + 1.75, -1.84, faceOf(1), 0.26, 0.13);
				[below, above].forEach((r, i) => {
					if (!r) return;
					const side = r === below ? -1 : 1;
					panel('number', 11 + (lv - 1) * 2 + (below && above ? i : 0), wallU(side), y0 + 1.66, DOOR_O + (side < 0 ? 1 : -1) * 0.62, faceOf(side), 0.15, 0.075);
					if (chance(0.4)) put(fit.umbrellas, side < 0 ? s0 + 0.2 : s1 - 0.2, y0, -0.36, random() * 3);
					else if (chance(0.3)) put(fit.papers, side < 0 ? s0 + 0.22 : s1 - 0.22, y0, -0.34, random() * 3);
				});
			} else {
				put(fit.board, s0 + 0.012, FLOOR + 1.55, -1.15, Math.PI / 2);
				for (let i = 0; i < 3; i++) if (chance(0.8)) panel('notice', any(8), s0 + 0.04, FLOOR + 1.55 + (random() - 0.5) * 0.1, -1.15 + (i - 1) * 0.27, Math.PI / 2 + (random() - 0.5) * 0.08, 0.2, 0.28);
				panel('number', 0, s0 + 0.012, FLOOR + 2.15, -0.5, Math.PI / 2, 0.26, 0.13);
				if (chance(0.6)) panel('poster', any(8), s1 - 0.012, FLOOR + 1.75 + 0.35, -0.4, -Math.PI / 2, 0.38, 0.54);
				if (chance(0.55)) { const rows = on(f, s1 - 0.36, FLOOR, -1.06, 1, 1, 1, random() < 0.5 ? 0.04 : Math.PI - 0.04), tint: Rect = [0.1 + 0.7 * random(), 0.1 + 0.7 * random(), 0.1 + 0.7 * random(), 0], sd = random(); adds.push(() => w.add(st.props.bicycle, rows, tint, [sd, 0, 0, 0], 0)); }
			}
			put(fit.conduit, mid, yt - (top ? 0.31 : 0.26), -0.36, 0, [WELL - 0.02, 1, 1]);
			put(fit.conduit, s1 - 0.36, yt - (top ? 0.31 : 0.26), (HALL - T) / 2 - 0.2, Math.PI / 2, [-HALL - 0.6, 1, 1]);
		});
		// A lamp on the ceiling of every landing (a tired tube: now and then one flickers), an extinguisher, a number.
		const flick = chance(0.28) ? 0.05 + random() * 0.9 : 0;
		w.lights.push({ pos: at(f, mid, yt - 0.5, -1.1), radius: 6.5, color: [3.4, 3.9, 3.6], dir: [0, 0, 0], cone: -1, size: 0.5, flicker: flick, indoor: true, box: wellBox });
		light(at(f, mid, Math.min(yL + 2.0, yt - 0.4), WELL_BACK + 0.6), [1.3, 1.5, 1.4], 5.5);
		put(fit.tube, mid, yt - 0.26 - (top ? 0.04 : 0), -1.1, 0, [1, 1, 1], [1, 1, 1, 0], 3.2);
		if (lv > 0) put(fit.extinguisher, s0 + 0.14, y0, -0.45, 0.3);
		if (lv > 0) put(fit.shoes, below ? s1 - 0.2 : s0 + 0.2, y0, -0.5, below ? -Math.PI / 2 : Math.PI / 2);
		for (const r of [below, above]) if (r && lv > 0) {
			const lo = r === below, c = lo ? s0 : s1;
			put(fit.doorFrame, lo ? s0 - T / 2 : s1 + T / 2, y0, DOOR_O, Math.PI / 2);
			// (the leaf stands open into the room, most of the way round)
			put(fit.doorLeaf, lo ? s0 - T - 0.02 : s1 + T + 0.02, y0, DOOR_O - DOOR_W / 2, lo ? Math.PI - 0.25 : 0.25, [1, 1, 1], [0.3 + 0.25 * random(), 0.3 + 0.2 * random(), 0.28 + 0.2 * random(), 0]);
			put(fit.plate, c + (lo ? 0.012 : -0.012), y0 + 1.5, DOOR_O + (lo ? 1 : -1) * 0.62, lo ? Math.PI / 2 : -Math.PI / 2);
		}
		if (top) {
			// The last landing: a ceiling over the whole well, and a rail where the floor ends over the flight below.
			sb.mat([0.78, 0.78, 0.75], 0.85, 0, M.PAINTED);
			slab(sb, s0, s1, WELL_BACK, -T, yt - 0.3, false);
			put(fit.rail, s0 + 0.5, y0, HALL - 0.04, 0);
			sb.mat(WELL_WALL, 0.85, 0, M.CONCRETE);
			slab(sb, s0 + 1.0, s0 + 1.2, HALL - 1.9, HALL, y0, true);                    // (the top of the spine wall below)
			collide(s0, s0 + 1.0, HALL - 0.08, HALL, y0, y0 + 1.1);
		} else {
			sb.mat([0.78, 0.78, 0.75], 0.85, 0, M.PAINTED);
			slab(sb, s0, s1, HALL, -T, yt - 0.25, false);
			sb.mat([0.34, 0.34, 0.33], 0.75, 0, M.CONCRETE);
			face(sb, 'o', HALL, -1, s0, s1, yt - 0.25, yt);
			// The spine wall between the flights.
			sb.mat(WELL_WALL, 0.85, 0, M.CONCRETE);
			face(sb, 'u', s0 + 1.0, -1, oL, HALL, y0, yt); face(sb, 'u', s0 + 1.2, 1, oL, HALL, y0, yt);
			face(sb, 'o', HALL, 1, s0 + 1.0, s0 + 1.2, y0, yt - 0.25); face(sb, 'o', oL, -1, s0 + 1.0, s0 + 1.2, y0, yt);
			collide(s0 + 1.0, s0 + 1.2, oL, HALL, lv === 0 ? 0 : y0, yt);
			// The flights: up the low side to the half landing, back down the high side to the next landing.
			sb.mat([0.34, 0.34, 0.33], 0.75, 0, M.CONCRETE);
			for (let i = 1; i <= risers; i++) {
				const oA = HALL - (i - 1) * TREAD, oB = oL + (i - 1) * TREAD;
				face(sb, 'o', oA, 1, s0, s0 + 1.0, y0 + (i - 1) * rise, y0 + i * rise);
				face(sb, 'o', oB, -1, s0 + 1.2, s1, yL + (i - 1) * rise, yL + i * rise);
				if (i === risers) break;
				put(treadMesh, s0 + 0.5, y0 + i * rise, oA - TREAD / 2, 0);
				put(treadMesh, s0 + 1.7, yL + i * rise, oB + TREAD / 2, Math.PI);
				collide(s0, s0 + 1.0, oA - TREAD, oA, y0 + i * rise - 0.2, y0 + i * rise, 'stairs');
				collide(s0 + 1.2, s1, oB, oB + TREAD, yL + i * rise - 0.2, yL + i * rise, 'stairs');
			}
			slab(sb, s0, s1, WELL_BACK, oL, yL, true);
			collide(s0, s1, WELL_BACK, oL, yL - 0.2, yL, 'concrete');
			// Their undersides, and the half landing's.
			sb.mat([0.5, 0.5, 0.47], 0.85, 0, M.CONCRETE);
			slab(sb, s0, s1, WELL_BACK, oL, yL - 0.2, false);
			sb.quad([s0, y0 - 0.2 + rise, HALL], [s0, yL - 0.2, oL], [s0 + 1.0, yL - 0.2, oL], [s0 + 1.0, y0 - 0.2 + rise, HALL]);
			sb.quad([s1, yL - 0.2, oL], [s1, yt - 0.2, HALL], [s0 + 1.2, yt - 0.2, HALL], [s0 + 1.2, yL - 0.2, oL]);
			// Handrails up both flights, on the outer walls.
			put(fit.handrail[lv === 0 ? 0 : 1], s0 + 0.05, y0, HALL, 0);
			put(fit.handrail[lv === 0 ? 0 : 1], s1 - 0.05, yL, oL, Math.PI);
		}
		const meta = { min: wellBox.min, max: wellBox.max, fronts, hull: hullIndex };
		w.chunk({ ...meta, reach: 60, sill: -1, level: lv }, () => { w.unique(sb, 0); adds.forEach((add) => add()); });
	}
	auditScope('building: front');
	st.seeded(() => {
		if (plan.hidden) return;
		dressFront(st, b, f, layout);
		// (a flank on a street is a wall of the street: its frame runs from the back of the building to the front, or back)
		if (plan.flank === 'lo') { const p = at(f, 0, 0, -plan.depth); dressFlank(st, { ox: p[0], oz: p[2], a: f.a - Math.PI / 2 }, plan.depth, H, floors, (lv) => level(lv).y0, plan.depth - DEPTH, plan.depth); }
		if (plan.flank === 'hi') { const p = at(f, W, 0, 0); dressFlank(st, { ox: p[0], oz: p[2], a: f.a + Math.PI / 2 }, plan.depth, H, floors, (lv) => level(lv).y0, 0, DEPTH); }
	});
	auditScope('');
	w.unique(b);
	st.dress(f, W, H, floors, plan.signs);
	return H;
}

/** The colour of a room's woodwork: dark timber round tatami, painted otherwise. */
const tatamiTrim = (kind: number): RGB => (kind === 21 ? [0.2, 0.13, 0.08] : [0.5, 0.49, 0.45]);

/** What a storey above the ground is: a flat (western or tatami), an office, a classroom, a mahjong parlour. */
function pickKind(random: () => number, style: number, lv: number): number {
	const r = random();
	if (style === 1) return r < 0.55 ? 22 : r < 0.68 ? 23 : r < 0.78 ? 24 : r < 0.9 ? 20 : 21;
	if (lv === 1 && r < 0.3) return r < 0.12 ? 24 : r < 0.22 ? 23 : 22;
	if (style === 2 && r < 0.2) return 22;
	return r < 0.62 ? 20 : 21;
}

/** The fittings of a stairwell, each built once: doors and their frames, the lamp, rails, what stands on a landing. */
function wellFittings(w: World) {
	const make = (name: string, build: (b: MeshBuilder, coarse: boolean) => void, lod = 9, minSize = 0.008) => w.mesh(`well:${name}`, (c) => scoped(`stairs: ${name}`, c, () => { const b = new MeshBuilder(); b.fine = !c; build(b, c); return b.build(); }), lod > 0, lod, minSize);
	const STEEL: RGB = [0.56, 0.57, 0.58];
	return {
		// A flat's door frame, standing in a wall 0.2 thick: jambs and a head, with a stop for the leaf.
		doorFrame: make('doorFrame', (b) => {
			b.mat([0.32, 0.3, 0.27], 0.5, 0.2);
			for (const s of [-1, 1]) b.bev(s * (DOOR_W / 2 + 0.02), DOOR_H / 2, 0, 0.06, DOOR_H + 0.04, T + 0.03);
			b.bev(0, DOOR_H + 0.03, 0, DOOR_W + 0.1, 0.06, T + 0.03);
		}, 16),
		// The leaf: a steel flush door with a spyhole, a letter flap, a lever handle on a rose; hinged at x = 0.
		doorLeaf: make('doorLeaf', (b, c) => {
			b.mat([0.9, 0.9, 0.9], 0.45, 0.3, M.PLAIN, 1).rbox(DOOR_W / 2, DOOR_H / 2, 0, DOOR_W - 0.01, DOOR_H - 0.01, 0.04, 0.006);
			if (c) return;
			b.mat(STEEL, 0.3, 0.9);
			for (const z of [-0.026, 0.026]) {
				b.push().translate(DOOR_W - 0.07, 1.0, z).rotX(Math.PI / 2).cyl(0, -0.006, 0.006, 0, 0.026, 0.026, 14).pop();
				b.tube([[DOOR_W - 0.07, 1.0, z], [DOOR_W - 0.07, 1.0, z * 2.3], [DOOR_W - 0.19, 1.0, z * 2.3]], 0.008, 8, true);
				b.push().translate(DOOR_W / 2, 1.5, z).rotX(Math.PI / 2).cyl(0, -0.004, 0.004, 0, 0.011, 0.011, 10).pop();
				b.bev(DOOR_W / 2, 1.05, z * 0.85, 0.26, 0.05, 0.008);
			}
			for (const y of [0.25, 1.0, 1.8]) b.cyl(0, y - 0.05, y + 0.05, 0, 0.009, 0.009, 8);
		}, 12),
		// The street door of the stairs: a steel leaf with a wired-glass light, standing open.
		streetDoor: make('streetDoor', (b, c) => {
			b.mat([0.2, 0.27, 0.3], 0.5, 0.4).rbox(0.5, 1.1, 0, 0.98, 2.14, 0.045, 0.006);
			b.mat([0.5, 0.6, 0.6], 0.1, 0, M.GLASS).bev(0.5, 1.55, 0, 0.5, 0.8, 0.05);
			if (c) return;
			b.mat(STEEL, 0.3, 0.9);
			for (const z of [-0.03, 0.03]) b.tube([[0.86, 0.9, z], [0.86, 0.9, z * 2.4], [0.86, 1.25, z * 2.4], [0.86, 1.25, z]], 0.011, 8);
			b.bev(0.5, 0.12, 0.026, 0.9, 0.2, 0.004).bev(0.5, 0.12, -0.026, 0.9, 0.2, 0.004);
			b.mat([0.25, 0.25, 0.26], 0.5, 0.6).bev(0.06, 2.2, 0.06, 0.1, 0.05, 0.16);          // the closer
		}, 16),
		// Letter boxes: a bank of eight, each with its flap, slot and name card.
		mailboxes: make('mailboxes', (b, c) => {
			b.mat([0.58, 0.59, 0.6], 0.35, 0.85).rbox(0, 0.3, 0.05, 0.92, 0.66, 0.1, 0.008);
			if (c) return;
			for (let r = 0; r < 2; r++) for (let i = 0; i < 4; i++) {
				const x = -0.33 + i * 0.22, y = 0.15 + r * 0.31;
				b.mat([0.66, 0.67, 0.68], 0.3, 0.9).rbox(x, y, 0.103, 0.2, 0.28, 0.008, 0.003);
				b.mat([0.05, 0.05, 0.05], 0.5).bev(x, y + 0.09, 0.108, 0.15, 0.012, 0.004);
				b.mat([0.85, 0.84, 0.78], 0.6).bev(x, y - 0.02, 0.108, 0.09, 0.03, 0.002);
				b.mat([0.3, 0.3, 0.3], 0.4, 0.8).cyl(x + 0.07, y - 0.09, y - 0.07, 0.108, 0.008, 0.008, 8);
				if ((r * 4 + i) % 3 === 0) b.mat([0.86, 0.85, 0.8], 0.7).push().translate(x, y + 0.1, 0.11).rotX(0.5).bev(0, 0.03, 0, 0.12, 0.08, 0.003).pop();
			}
		}, 9),
		umbrellas: pieceMesh({ mesh: (name, build, lod = 8, minSize = 0.01) => w.mesh(name, build, lod > 0, lod, minSize) }, 'umbrellaStand'),
		mat: pieceMesh({ mesh: (name, build, lod = 8, minSize = 0.01) => w.mesh(name, build, lod > 0, lod, minSize) }, 'doorMat'),
		// The door of the meter cupboard under the stairs: louvred, with a ring pull.
		meterDoor: make('meterDoor', (b, c) => {
			b.mat([0.5, 0.52, 0.5], 0.5, 0.5).rbox(0, 0.75, 0, 0.7, 1.4, 0.03, 0.005);
			if (c) return;
			for (let i = 0; i < 7; i++) b.push().translate(0, 0.25 + i * 0.045, 0.016).rotX(0.5).bev(0, 0, 0, 0.5, 0.03, 0.006).pop();
			b.mat(STEEL, 0.3, 0.9).push().translate(0.26, 0.8, 0.02).rotX(Math.PI / 2).torus(0, 0, 0, 0.022, 0.004, 14, 6).pop();
		}, 9),
		// A fluorescent batten: a white tray, the tube in its holders (the instance makes it glow).
		tube: make('tube', (b, c) => {
			b.mat([0.82, 0.82, 0.8], 0.5, 0.2).rbox(0, 0.02, 0, 1.25, 0.04, 0.09, 0.008);
			b.mat([0.95, 1, 0.97], 0.3, 0, M.EMISSIVE).push().translate(0, -0.02, 0).rotZ(Math.PI / 2).cyl(0, -0.58, 0.58, 0, 0.016, 0.016, c ? 6 : 10).pop();
			if (!c) for (const s of [-1, 1]) b.mat([0.8, 0.8, 0.78], 0.5).bev(s * 0.6, -0.012, 0, 0.03, 0.05, 0.04);
		}, 14, 0.004),
		// A fire extinguisher on its hook.
		extinguisher: make('extinguisher', (b, c) => {
			b.mat([0.62, 0.05, 0.04], 0.3, 0.3).lathe(0, 0, [[0, 0.06], [0.06, 0.06], [0.066, 0.08], [0.066, 0.42], [0.05, 0.47], [0.022, 0.5], [0.022, 0.53]], c ? 8 : 16);
			if (c) return;
			b.mat([0.08, 0.08, 0.08], 0.4, 0.4).bev(0, 0.555, 0.01, 0.03, 0.05, 0.07).tube([[0, 0.53, 0.02], [0.05, 0.5, 0.05], [0.07, 0.3, 0.05], [0.07, 0.14, 0.04]], 0.009, 8, true);
			b.mat([0.85, 0.84, 0.8], 0.5).lathe(0, 0, [[0.0665, 0.2], [0.0665, 0.34]], 16);
			b.mat([0.3, 0.3, 0.3], 0.5, 0.7).bev(0, 0.03, 0, 0.16, 0.06, 0.16);
		}, 8),
		// A low rack with three pairs of shoes on it, by a flat's door.
		shoes: make('shoes', (b, c) => {
			b.mat([0.2, 0.2, 0.21], 0.4, 0.7);
			for (const y of [0.08, 0.3]) for (const z of [-0.1, 0.1]) b.tube([[-0.3, y, z], [0.3, y, z]], 0.007, c ? 4 : 8);
			for (const x of [-0.3, 0.3]) for (const z of [-0.1, 0.1]) b.tube([[x, 0, z], [x, 0.32, z]], 0.008, c ? 4 : 8);
			if (c) return;
			const tones: RGB[] = [[0.06, 0.06, 0.07], [0.5, 0.48, 0.45], [0.3, 0.14, 0.08]];
			tones.forEach((tone, i) => { for (const s of [-1, 1]) b.mat(tone, 0.5, 0, i === 1 ? M.FABRIC : M.PLAIN).blob(-0.18 + i * 0.19 + s * 0.045, (i === 2 ? 0.08 : 0.3) + 0.04, 0.0, 0.04, 0.04, 0.12, 10, (d) => 1 - 0.35 * Math.max(0, d[2]) * Math.max(0, d[1])); });
		}, 7),
		// The number plate by a door, with its bell push.
		plate: make('plate', (b) => {
			b.mat([0.75, 0.74, 0.7], 0.4, 0.3).rbox(0, 0, 0, 0.12, 0.07, 0.008, 0.003);
			b.push().translate(0, -0.11, 0.004).rotX(Math.PI / 2).mat([0.8, 0.8, 0.78], 0.4).cyl(0, 0, 0.012, 0, 0.022, 0.02, 12).mat([0.2, 0.2, 0.2], 0.4).cyl(0, 0.012, 0.016, 0, 0.009, 0.009, 8).pop();
		}, 0, 0.012),
		// Paper and enamel on a wall: a unit panel that shows the picture its instance names (a number, a notice).
		paper: w.mesh('poster', () => props.panel(M.POSTER, false), false, 0, 0.01),
		// The steel door of the pipe shaft: louvres at the foot, a flush pull, the meter's window, its label.
		shaftDoor: make('shaftDoor', (b, c) => {
			b.mat([0.4, 0.44, 0.42], 0.5, 0.5).rbox(0, 0.97, 0.01, 0.66, 1.94, 0.03, 0.006);
			b.mat([0.3, 0.33, 0.32], 0.5, 0.5);
			for (const x of [-0.345, 0.345]) b.bev(x, 0.97, 0.012, 0.04, 1.98, 0.04);
			b.bev(0, 1.96, 0.012, 0.73, 0.04, 0.04);
			if (c) return;
			for (let i = 0; i < 6; i++) b.push().translate(0, 0.16 + i * 0.045, 0.028).rotX(0.5).bev(0, 0, 0, 0.46, 0.03, 0.006).pop();
			b.mat(STEEL, 0.3, 0.9).push().translate(0.24, 1.0, 0.027).rotX(Math.PI / 2).torus(0, 0, 0, 0.024, 0.004, 14, 6).pop();
			b.mat([0.5, 0.56, 0.58], 0.08).rbox(0, 1.45, 0.026, 0.2, 0.14, 0.006, 0.003);
			b.mat([0.82, 0.8, 0.72], 0.6).bev(0, 1.68, 0.027, 0.16, 0.05, 0.003);
		}, 12),
		// The notice board at the foot of the stairs: cork in an aluminium frame.
		board: make('board', (b) => {
			b.mat([0.42, 0.3, 0.18], 0.9).rbox(0, 0, 0.008, 0.9, 0.6, 0.016, 0.004);
			b.mat([0.56, 0.57, 0.58], 0.35, 0.85);
			for (const y of [-0.31, 0.31]) b.bev(0, y, 0.012, 0.94, 0.025, 0.024);
			for (const x of [-0.46, 0.46]) b.bev(x, 0, 0.012, 0.025, 0.64, 0.024);
		}, 0, 0.01),
		// A metre of conduit under the ceiling, in its saddles, with a pull box.
		conduit: make('conduit', (b, c) => {
			b.mat([0.5, 0.5, 0.48], 0.5, 0.5).push().rotZ(Math.PI / 2).cyl(0, -0.5, 0.5, 0, 0.012, 0.012, c ? 5 : 8, false).cyl(0, -0.5, 0.5, 0.04, 0.009, 0.009, c ? 5 : 8, false).pop();
			if (!c) b.rbox(0.2, 0, 0.02, 0.09, 0.05, 0.09, 0.008);
		}, 8, 0.012),
		// A bundle of newspapers tied with string, put out for collection day.
		papers: make('papers', (b, c) => {
			for (let i = 0; i < (c ? 1 : 6); i++) b.mat([0.6 - 0.03 * (i % 3), 0.59 - 0.03 * (i % 2), 0.54], 0.9).rbox(0.004 * Math.sin(i * 2.1), c ? 0.11 : 0.018 + i * 0.036, 0.004 * Math.cos(i * 1.3), 0.3, c ? 0.22 : 0.034, 0.4, 0.008);
			if (c) return;
			b.mat([0.5, 0.42, 0.3], 0.8);
			b.push().translate(0, 0.108, 0).rotX(Math.PI / 2).scale(1.0, 1.36, 0.74).torus(0, 0, 0, 0.152, 0.003, 4, 6).pop();
			b.push().translate(0, 0.108, 0).rotZ(Math.PI / 2).scale(0.74, 1, 1.36).torus(0, 0, 0, 0.152, 0.003, 4, 6).pop();
		}, 8),
		// A guard rail a metre long: posts, a top rail, balusters.
		rail: make('rail', (b, c) => {
			b.mat(STEEL, 0.35, 0.85).tube([[-0.5, 1.05, 0], [0.5, 1.05, 0]], 0.022, c ? 6 : 10, true);
			for (let i = 0; i <= (c ? 2 : 8); i++) { const x = -0.48 + (i * 0.96) / (c ? 2 : 8); b.tube([[x, 0, 0], [x, 1.05, 0]], i % 4 === 0 ? 0.016 : 0.008, c ? 4 : 8); }
		}, 12),
		// A handrail up a flight (the ground storey's is one riser longer), on brackets off the wall at x = 0.
		handrail: [9, 8].map((risers) => make(`handrail${risers}`, (b, c) => {
			const run = (risers - 1) * TREAD, rise = ((risers === 9 ? 3.5 : 3.1) / 2 / risers) * (risers - 1) + 0.0001;
			b.mat(STEEL, 0.35, 0.85).tube([[0, 0.9, 0.12], [0, 0.92, 0], [0, 0.92 + rise, -run], [0, 0.9 + rise, -run - 0.12]], 0.02, c ? 6 : 10, true);
			if (!c) for (const t of [0.1, 0.5, 0.9]) b.tube([[-0.05, 0.86 + rise * t, -run * t], [-0.01, 0.87 + rise * t, -run * t], [0, 0.9 + rise * t, -run * t]], 0.007, 6);
		}, 12))
	};
}

/** The ground floor's shop: a room W wide behind an open front with a sliding door in the middle, its floor a step
 *  above the street. What kind (scene/units.ts) decides its floor, its walls, its front (timber or steel, glazed or
 *  closed), and what is inside. */
function shopRoom(st: Street, b: MeshBuilder, f: Frame, a0: number, a1: number, kind: number, room: (lv: number, a0: number, a1: number, kind: number, shell: MeshBuilder, extra: Partial<Site>, doorSide: 0 | 2 | 3, seed: number) => void, index: number, flank: 'lo' | 'hi' | null): void {
	const { w, atlas, random } = st, k = KINDS[kind]!;
	// (the shop's own frame: u from the outer face of its low wall, as the rooms upstairs have it)
	const g = along(f, a0 - T), W = a1 - a0 + 2 * T, D = DEPTH, door = W / 2, DOOR = 1.5;
	const sb = new MeshBuilder(2048);
	sb.reset().translate(...at(g, 0, 0, 0)).rotY(g.a);
	b.push().translate(a0 - T, 0, 0);
	auditScope('building: shop front');
	// The room, seen from inside: floor, ceiling, three walls, a skirting board.
	sb.mat(k.floor[1], k.floor[2], 0, k.floor[0]);
	slab(sb, T, W - T, -D, 0.02, FLOOR, true);
	sb.quad([T, 0, 0.02], [W - T, 0, 0.02], [W - T, FLOOR, 0.02], [T, FLOOR, 0.02]);                // the step
	sb.mat(k.ceiling, 0.8, 0, M.PAINTED);
	slab(sb, T, W - T, -D, 0, CEIL, false);
	sb.mat(k.wall, 0.6, 0, k.timber ? M.WOOD : M.PAINTED);
	face(sb, 'o', -D, 1, T, W - T, FLOOR, CEIL);
	const side: Hole[] = [[-4.2, -1.4, 0.95, 2.5]];
	face(sb, 'u', T, 1, -D, 0, FLOOR, CEIL, flank === 'lo' ? side : []);
	face(sb, 'u', W - T, -1, -D, 0, FLOOR, CEIL, flank === 'hi' ? side : []);
	sb.mat(k.timber ? [0.12, 0.07, 0.04] : [0.2, 0.2, 0.22], 0.45, 0, k.timber ? M.WOOD : M.PLAIN);
	sb.bev(W / 2, FLOOR + 0.05, -D + 0.008, W - 0.4, 0.1, 0.016).bev(T + 0.008, FLOOR + 0.05, -D / 2, 0.016, 0.1, D).bev(W - T - 0.008, FLOOR + 0.05, -D / 2, 0.016, 0.1, D);
	if (kind === 0) sb.mat([0.1, 0.42, 0.22], 0.4).bev(T + 0.006, FLOOR + 1.0, -D / 2, 0.012, 0.08, D).bev(W - T - 0.006, FLOOR + 1.0, -D / 2, 0.012, 0.08, D);
	// The front: posts, a lintel, a low sill under glazed bays (or a closed wall with a slot of window), the door's track.
	const ALU: RGB = [0.5, 0.51, 0.52], frame = k.timber ? k.sill : ALU, fm = k.timber ? M.WOOD : M.PLAIN, fmetal = k.timber ? 0 : 0.9;
	b.mat(frame, 0.35, fmetal, fm);
	b.rbox(W / 2, 3.35, -0.04, W, 0.3, 0.24, 0.015);
	for (const u of [0.1, door - DOOR / 2 - 0.05, door + DOOR / 2 + 0.05, W - 0.1]) b.rbox(u, 1.65, -0.04, 0.1, 3.3, 0.14, 0.012);
	const glassAt = (u: number, y: number, o: number, width: number, height: number, mover = 0) => w.add(w.mesh('glassPane', () => props.panel(M.GLASS, false), false, 0, 0.004), on(g, u, y, o, width, height, 1, 0), [1, 1, 1, 0], [random(), 0, mover, 0], F_GLASS);
	for (const [u0, u1] of [[0.15, door - DOOR / 2 - 0.1], [door + DOOR / 2 + 0.1, W - 0.15]]) {
		const mid = (u0 + u1) / 2, len = u1 - u0;
		if (k.glazed) {
			b.mat(k.sill, 0.5, 0, k.timber ? M.WOOD : M.TILE).rbox(mid, 0.45, -0.04, len, 0.9, 0.16, 0.012);
			b.mat(frame, 0.35, fmetal, fm).bev(mid, 0.92, -0.04, len, 0.05, 0.2).bev(mid, 2.5, -0.04, len, 0.05, 0.1);
			for (let u = u0 + 1.2; u < u1 - 0.4; u += 1.2) b.bev(u, 1.7, -0.04, 0.05, 1.6, 0.12);
			b.bev(mid, 2.36, -0.04, len, 0.04, 0.1);
			b.mat([0.3, 0.31, 0.32], 0.3, 0.8);
			for (const [y, o] of [[0.955, -0.005], [0.955, -0.075], [2.465, -0.005], [2.465, -0.075]]) b.bev(mid, y, o, len, 0.02, 0.02);
			if (k.timber) { b.mat(k.sill, 0.55, 0, M.WOOD); for (let u = u0 + 0.12; u < u1; u += 0.12) b.bev(u, 2.9, -0.04, 0.03, 0.75, 0.03); }
			else { b.mat([0.02, 0.02, 0.025], 0.3).rbox(mid, 2.9, -0.04, len, 0.74, 0.06, 0.01); }
			glassAt(mid, 1.72, -0.04, len, 1.56);
		} else {
			// A closed front: glazed tile to the lintel, a slot of window at eye height, a row of bottle-glass above.
			b.mat(k.sill, 0.2, 0, M.TILE).rbox(mid, 0.75, -0.04, len, 1.5, 0.16, 0.012).rbox(mid, 2.6, -0.04, len, 1.3, 0.16, 0.012);
			b.mat(frame, 0.35, fmetal, fm).bev(mid, 1.52, -0.04, len, 0.05, 0.2).bev(mid, 1.93, -0.04, len, 0.05, 0.2);
			for (let u = u0 + 0.6; u < u1 - 0.3; u += 0.6) b.bev(u, 1.725, -0.04, 0.04, 0.38, 0.12);
			glassAt(mid, 1.725, -0.04, len, 0.38);
		}
		w.colliders.push(boxIn(g, u0, u1, -0.16, 0.08, 0, 3.4));
	}
	w.colliders.push(boxIn(g, 0, 0.15, -0.16, 0.08, 0, 3.4), boxIn(g, W - 0.15, W, -0.16, 0.08, 0, 3.4), boxIn(g, 0.15, W - 0.15, -0.16, 0.08, 2.5, 3.4));
	b.pop();
	// The wall between the shop and the stairs (or the next shop), the floor, and the room for the walker's feet.
	w.colliders.push(boxIn(g, 0, T, -D, 0, 0, GROUND), boxIn(g, W - T, W, -D, 0, 0, GROUND), boxIn(g, 0, W, -D, 0, CEIL, GROUND));
	const box = boxIn(g, T, W - T, -D, 0, FLOOR - 0.2, CEIL);
	w.rooms.push({ ...box, kind, tone: k.tone, surface: k.surface });
	// (the three old shops keep the ambient light they were drawn with)
	if (kind < 3) w.interiors.push({ ...boxIn(g, T - 0.1, W - T + 0.1, -D - 0.1, 0, 0, CEIL + 0.1), ambient: 1, front: w.interiors[w.interiors.length - 1].front, hull: false, name: k.name });
	// The door: one leaf that slides aside along the wall (the mover after the last door's).
	const doorIndex = w.doors.length, mover = doorIndex < 3 ? 9 + doorIndex : 13 + doorIndex - 3;
	const leaf = w.mesh(`door:${k.timber}`, () => scoped('building: shop door', false, () => props.doorLeaf(k.timber)), false, 0, 0.004);
	w.add(leaf, on(g, door, FLOOR, -0.04, DOOR / 1.5, 1, 1), [1, 1, 1, 0], [kind, 0, mover, 0]);
	const c0 = Math.cos(g.a), s0 = Math.sin(g.a);
	w.doors.push({ pos: at(g, door, 0, 0), slide: [c0, 0, -s0], travel: DOOR + 0.05 });
	if (!k.timber) glassAt(door, FLOOR + 1.15, -0.04, DOOR - 0.1, 2.2, mover);
	// The sign over it.
	const s = kind === 0 ? atlas.of.horizontal[4] : kind === 1 ? atlas.of.horizontal[1] : kind === 2 ? atlas.of.neonH[2] : atlas.of[k.sign][Math.floor(random() * atlas.of[k.sign].length)];
	const sw = Math.min(W - 1, 4.6);
	st.flatSign(g, s, W / 2, 3.52, 0.16, sw, Math.min(1.0, sw / s.aspect), 1.2);
	if (k.timber && kind !== 1) {
		// A timber front has its noren in the doorway and a paper lantern either side of it.
		w.add(w.mesh('noren', (c) => props.noren(c), true, 12, 0.006), on(g, door, FLOOR + 2.3, 0.1, DOOR + 0.1, 0.62, 1), atlas.of.noren[Math.floor(random() * atlas.of.noren.length)].rect, [random(), 0.03, 0, 0], 0);
		const lantern = w.mesh('lantern', (c) => props.lantern(c), true, 14, 0.01), ls = atlas.of.lantern[Math.floor(random() * atlas.of.lantern.length)];
		for (const u of [door - DOOR / 2 - 0.45, door + DOOR / 2 + 0.45]) w.add(lantern, on(g, u, 2.9, 0.42, 1, 1, 1, random() * 6), ls.rect, [random(), 2.2, 0, 0]);
		w.light(at(g, door, 2.2, 0.9), [2.8, 1.1, 0.4], 6, [0, 0, 0], -1, 1.0);
	}
	if (k.tone === 1) w.sound.bars.push(at(g, door, 1.2, -1));
	else if (index === 0) w.sound.vending.push(at(g, W / 2, 1, -3));
	room(0, a0, a1, kind, sb, { W, door }, 3, index);
	auditScope('');
}
