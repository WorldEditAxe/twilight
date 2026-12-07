// What a back street's walls carry, building by building: the things that make a wall of doors and windows a street.
// Round every stair door a lamp, the tenants' board, meters and their pipes, posters; over every shop an awning or a
// tiled eave, a shutter's housing, lanterns, a sign standing out over the pavement; along its foot crates, plants, a
// parked bicycle, the board with today's menu; and up the wall condensers on brackets, pipes and ducts, the boards of
// the businesses upstairs under their windows, washing and plants on the balconies.
//
// Everything is placed in the frame of the wall it hangs on (scene/frame.ts): u along it, y up, o out of it.

import { M, MeshBuilder, scoped, type Mesh } from './mesh';
import { at, on, type Frame } from './frame';
import * as props from './props';
import type { Street } from './buildings';
import type { Vec3 } from './timeline';

type RGB = [number, number, number];
type Rect = [number, number, number, number];

/** The street's own props a wall may use (made once in scene/world.ts). */
export interface StreetProps {
	bicycle: number; scooter: number; standing: number; stool: number; condenser: number; lantern: number; poster: number;
	rubbish: number[]; crates: number[]; cartons: number[]; plants: number[]; umbrella: number;
	/** A drinks machine with its pane of glass, its light and what stops the walker. */
	vend: (f: Frame, u: number) => void;
}

/** What the building knows about its street wall, for whoever dresses it. */
export interface FrontLayout {
	W: number; H: number; floors: number;
	/** The stairwell's inside faces, and the stair door's middle. */
	s0: number; s1: number;
	/** The shops: from a0 to a1 (inside faces), the door's middle, the kind (scene/units.ts), timber or steel, glazed or closed. */
	shops: { a0: number; a1: number; door: number; kind: number; timber: boolean; glazed: boolean; tone: number }[];
	/** Storey by storey above the ground: the bays (middle, kind, width scale) and what the rooms behind are. */
	bays: { u: number; kind: number; sx: number }[][];
	tenants: { a0: number; a1: number; kind: number }[][];
	/** The storey's floor height. */
	y0: (lv: number) => number;
}

const STEEL: RGB = [0.42, 0.43, 0.44], GALV: RGB = [0.52, 0.54, 0.55], DARK: RGB = [0.07, 0.07, 0.08], CREAM: RGB = [0.56, 0.54, 0.48];
const CLOTHES: RGB[] = [[0.58, 0.58, 0.56], [0.2, 0.3, 0.5], [0.5, 0.16, 0.14], [0.56, 0.5, 0.3], [0.16, 0.17, 0.2], [0.3, 0.42, 0.34], [0.55, 0.36, 0.4], [0.5, 0.52, 0.56]];

const build = (scope: string, coarse: boolean, make: (b: MeshBuilder) => void): Mesh => scoped(`street: ${scope}`, coarse, () => { const b = new MeshBuilder(); b.fine = !coarse; make(b); return b.build(); });

/** A sheet of cloth hung over a line at the origin (the line runs along x): `w` wide, hanging `front` down the near side
 *  and `back` down the far side, in soft folds. Both faces are made. */
function draped(b: MeshBuilder, x: number, w: number, front: number, back: number, coarse: boolean, phase: number): void {
	const cols = coarse ? 2 : 6, rows = coarse ? 3 : 10, total = front + back, base = b.vertexCount;
	const point = (i: number, j: number): Vec3 => {
		const s = i / cols, d = (j / rows) * total - back, down = Math.abs(d), side = d < 0 ? -1 : 1;
		const round = Math.min(1, down / 0.03);
		return [x + (s - 0.5) * w * (1 - 0.04 * Math.sin(down * 5 + phase)), -down + 0.012 * (1 - round), side * (0.012 * round + 0.012 * Math.sin(s * 9 + phase + down * 4) * Math.min(1, down * 3))];
	};
	for (let j = 0; j <= rows; j++) for (let i = 0; i <= cols; i++) {
		const p = point(i, j), px = point(i + 0.2, j), py = point(i, j + 0.2);
		const e1 = [px[0] - p[0], px[1] - p[1], px[2] - p[2]], e2 = [py[0] - p[0], py[1] - p[1], py[2] - p[2]];
		b.vertex(p, [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]], i / cols, j / rows);
	}
	for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) { const q = base + j * (cols + 1) + i; b.tri(q, q + 1, q + cols + 2); b.tri(q, q + cols + 2, q + cols + 1); b.tri(q, q + cols + 2, q + 1); b.tri(q, q + cols + 1, q + cols + 2); }
}
/** A shirt on a hanger, hanging from the origin: the hook, the hanger's shoulders, the body and two sleeves. */
function shirt(b: MeshBuilder, x: number, tone: RGB, coarse: boolean, long: boolean): void {
	b.mat([0.6, 0.6, 0.62], 0.4, 0.6);
	if (!coarse) b.tube([[x, 0.0, 0], [x + 0.012, -0.02, 0], [x, -0.05, 0], [x, -0.075, 0]], 0.003, 6).tube([[x - 0.2, -0.13, 0], [x, -0.075, 0], [x + 0.2, -0.13, 0]], 0.004, 6);
	b.mat(tone, 0.85, 0, M.FABRIC);
	const n = coarse ? 8 : 16;
	b.push().translate(x, 0, 0);
	// (the body: a flattened tube, shoulders to hem; the sleeves: two more, hanging a little away)
	b.push().scale(1, 1, 0.22).lathe(0, 0, [[0.19, long ? -0.78 : -0.66], [0.2, -0.4], [0.2, -0.2], [0.18, -0.13], [0.05, -0.085]], n).pop();
	for (const s of [-1, 1]) b.push().translate(s * 0.2, -0.14, 0).rotZ(s * 0.22).scale(1, 1, 0.3).lathe(0, 0, [[0.05, long ? -0.5 : -0.2], [0.065, -0.02], [0.03, 0.01]], coarse ? 6 : 10).pop();
	b.pop();
}

/** The meshes of the dressing, each made the first time a wall asks for it. */
function kit(st: Street) {
	const { w } = st;
	const one = (name: string, make: (b: MeshBuilder, c: boolean) => void, lod = 18, minSize = 0.008) => w.mesh(`dress:${name}`, (c) => build(name, c, (b) => make(b, c)), lod > 0, lod, minSize);
	return {
		/** A condenser on two steel brackets off the wall, its pipes lagged and taped, turning up into the wall above. */
		condenser: one('condenser on brackets', (b, c) => {
			b.mat([0.5, 0.5, 0.47], 0.45, 0.3).rbox(0, 0.3, 0.26, 0.8, 0.58, 0.3, c ? 0.004 : 0.02);
			props.fanGrille(b, -0.1, 0.3, 0.411, 0.22, c);
			if (c) return;
			b.mat(STEEL, 0.5, 0.8);
			for (const x of [-0.3, 0.3]) { b.bev(x, -0.02, 0.24, 0.04, 0.04, 0.48); b.push().translate(x, -0.2, 0.02).rotX(-0.72).bev(0, 0, 0.26, 0.03, 0.03, 0.52).pop(); b.bev(x, -0.2, 0.02, 0.04, 0.42, 0.03); }
			b.mat(CREAM, 0.7).tube([[0.4, 0.2, 0.2], [0.5, 0.2, 0.14], [0.52, 0.6, 0.06], [0.52, 0.95, 0.05], [0.52, 1.0, 0.0]], 0.024, 10);
			b.mat([0.08, 0.08, 0.08], 0.6).tube([[0.4, 0.12, 0.2], [0.46, 0.0, 0.1], [0.46, -0.5, 0.04]], 0.008, 6);
		}, 18, 0.01),
		/** A rain-water or soil pipe one storey long, on two clips. */
		pipe: one('pipe', (b, c) => {
			b.mat([0.55, 0.53, 0.47], 0.6, 0, M.PLAIN, 1).tube([[0, 0, 0.07], [0, 3.1, 0.07]], 0.045, c ? 6 : 14);
			if (!c) { b.mat(STEEL, 0.5, 0.7); for (const y of [0.7, 2.3]) b.bev(0, y, 0.06, 0.15, 0.035, 0.12); b.mat([0.5, 0.48, 0.42], 0.6).cyl(0, 1.5, 1.58, 0.07, 0.054, 0.054, 14); }
		}, 16, 0.006),
		/** Three conduits side by side and the box they meet in. */
		conduits: one('conduits', (b, c) => {
			b.mat([0.3, 0.3, 0.31], 0.55, 0.4);
			for (const x of c ? [0] : [-0.04, 0, 0.04]) b.tube([[x, 0, 0.022], [x, 3.1, 0.022]], c ? 0.03 : 0.014, c ? 4 : 8);
			if (!c) { b.mat([0.5, 0.5, 0.48], 0.5, 0.5).rbox(0, 1.3, 0.04, 0.2, 0.26, 0.08, 0.01); b.mat(STEEL, 0.5, 0.7); for (const y of [0.4, 2.2, 2.9]) b.bev(0, y, 0.02, 0.14, 0.02, 0.045); }
		}, 14, 0.008),
		/** A metre of cable along a wall: two lines sagging between their cleats. */
		cable: one('cable', (b, c) => {
			b.mat([0.04, 0.04, 0.04], 0.6);
			const run = (y: number, sag: number): Vec3[] => [0, 1, 2, 3, 4].map((i) => [-0.5 + i * 0.25, y - Math.sin((i / 4) * Math.PI) * sag, 0.02] as Vec3);
			b.tube(run(0, 0.03), 0.009, c ? 4 : 6);
			if (!c) { b.tube(run(0.05, 0.015), 0.006, 6); b.mat(STEEL, 0.5, 0.7).bev(-0.5, 0.02, 0.012, 0.03, 0.09, 0.03); }
		}, 12, 0.012),
		/** The meters by a stair door: the electricity meter under its glass, a breaker box, the gas meter and its pipes. */
		meters: one('meters', (b, c) => {
			b.mat([0.5, 0.5, 0.48], 0.5, 0.4).rbox(0, 1.55, 0.07, 0.3, 0.42, 0.14, 0.012);
			b.mat([0.46, 0.44, 0.38], 0.5, 0.2).rbox(0, 0.62, 0.1, 0.26, 0.3, 0.16, 0.03);
			if (c) return;
			b.mat([0.5, 0.56, 0.58], 0.08).push().translate(0, 1.6, 0.14).rotX(Math.PI / 2).lathe(0, 0, [[0.1, 0], [0.1, 0.03], [0.075, 0.07], [0, 0.085]], 20).pop();
			b.mat([0.82, 0.8, 0.74], 0.6).push().translate(0, 1.6, 0.142).rotX(Math.PI / 2).cyl(0, 0, 0.004, 0, 0.085, 0.085, 20).pop();
			b.mat(DARK, 0.5).bev(0, 1.42, 0.143, 0.16, 0.05, 0.006);
			b.mat([0.3, 0.3, 0.31], 0.55, 0.4).tube([[0.08, 1.76, 0.05], [0.08, 3.3, 0.05]], 0.016, 8).tube([[-0.08, 1.76, 0.05], [-0.08, 2.4, 0.05], [-0.3, 2.6, 0.03]], 0.012, 8);
			// The gas meter: its dial, the two unions on top, the pipes down into the ground and up the wall.
			b.mat([0.8, 0.78, 0.7], 0.5).bev(0, 0.68, 0.181, 0.12, 0.05, 0.004);
			b.mat([0.5, 0.42, 0.2], 0.45, 0.7);
			for (const x of [-0.07, 0.07]) b.cyl(x, 0.77, 0.82, 0.1, 0.02, 0.02, 10);
			b.mat([0.5, 0.48, 0.42], 0.6).tube([[-0.07, 0.82, 0.1], [-0.07, 0.9, 0.1], [-0.2, 0.9, 0.06], [-0.2, 0.0, 0.06]], 0.017, 10).tube([[0.07, 0.82, 0.1], [0.07, 0.92, 0.1], [0.2, 0.95, 0.05], [0.2, 3.3, 0.05]], 0.017, 10);
			b.mat([0.6, 0.1, 0.08], 0.4, 0.3).push().translate(-0.2, 0.42, 0.06).rotX(Math.PI / 2).cyl(0, -0.02, 0.05, 0, 0.012, 0.012, 8).pop().bev(-0.2, 0.42, 0.125, 0.07, 0.016, 0.02);
		}, 12, 0.01),
		/** A bulkhead lamp: an oval of ribbed glass in a wire guard on a cast back plate. */
		doorLamp: one('door lamp', (b, c) => {
			b.mat([0.2, 0.2, 0.21], 0.5, 0.6).rbox(0, 0, 0.02, 0.2, 0.3, 0.04, 0.015);
			b.mat([1, 0.95, 0.85], 0.3, 0, M.EMISSIVE, 1).blob(0, 0, 0.05, 0.075, 0.12, 0.07, c ? 8 : 16);
			if (c) return;
			b.mat([0.3, 0.3, 0.31], 0.4, 0.7);
			for (const x of [-0.045, 0, 0.045]) b.tube([[x, -0.135, 0.04], [x, -0.1, 0.11], [x, 0, 0.13], [x, 0.1, 0.11], [x, 0.135, 0.04]], 0.004, 6);
			b.tube([[-0.09, 0, 0.04], [-0.06, 0, 0.11], [0, 0, 0.132], [0.06, 0, 0.11], [0.09, 0, 0.04]], 0.004, 6);
		}, 12, 0.008),
		/** Washing on a balcony's pole (three ways of hanging it): shirts on hangers, towels, a sheet doubled over. */
		laundry: [0, 1, 2].map((k) => one(`laundry ${k}`, (b, c) => {
			const tones = CLOTHES.slice(k * 2).concat(CLOTHES.slice(0, k * 2));
			if (k === 0) { [-0.6, -0.2, 0.25, 0.62].forEach((x, i) => shirt(b, x, tones[i], c, i % 2 === 0)); }
			else if (k === 1) {
				b.mat(tones[0], 0.9, 0, M.FABRIC); draped(b, -0.5, 0.42, 0.55, 0.5, c, 1);
				b.mat(tones[1], 0.9, 0, M.FABRIC); draped(b, 0.02, 0.36, 0.42, 0.4, c, 2.2);
				shirt(b, 0.56, tones[2], c, false);
			} else {
				b.mat(tones[3], 0.9, 0, M.FABRIC); draped(b, -0.25, 1.05, 0.8, 0.75, c, 0.4);
				b.mat(tones[1], 0.9, 0, M.FABRIC); draped(b, 0.6, 0.3, 0.3, 0.28, c, 3);
			}
		}, 16, 0.012)),
		/** A galvanised kitchen duct one storey long, flanged where its lengths meet, strapped to the wall. */
		duct: one('duct', (b, c) => {
			b.mat(GALV, 0.4, 0.85, M.RIBBED).rbox(0, 1.55, 0.2, 0.32, 3.1, 0.32, c ? 0.004 : 0.012);
			if (c) return;
			b.mat(GALV, 0.45, 0.8);
			for (const y of [0.02, 1.55]) b.bev(0, y, 0.2, 0.38, 0.03, 0.38);
			b.mat(STEEL, 0.5, 0.7); for (const y of [0.8, 2.4]) b.bev(0, y, 0.19, 0.4, 0.03, 0.4);
		}, 20, 0.006),
		/** Where a duct ends over the roof: an elbow and a cowl with its fan. */
		cowl: one('cowl', (b, c) => {
			b.mat(GALV, 0.4, 0.85, M.RIBBED).rbox(0, 0.3, 0.2, 0.32, 0.6, 0.32, 0.012).rbox(0, 0.62, 0.32, 0.44, 0.44, 0.56, 0.02);
			props.fanGrille(b, 0, 0.62, 0.601, 0.18, c);
		}, 20, 0.006),
		/** Where a duct leaves a kitchen: a hood through the wall over the shop, turning up. */
		ductFoot: one('duct foot', (b) => { b.mat(GALV, 0.4, 0.85, M.RIBBED).rbox(0, 0.2, 0.2, 0.32, 0.4, 0.32, 0.012).rbox(0, 0.0, 0.12, 0.36, 0.3, 0.24, 0.02); }, 0, 0.008),
		/** A louvred vent in a wall. */
		vent: one('vent', (b, c) => {
			b.mat([0.5, 0.5, 0.48], 0.5, 0.6).rbox(0, 0, 0.012, 0.36, 0.3, 0.024, 0.006);
			if (!c) for (let i = 0; i < 6; i++) b.push().translate(0, -0.11 + i * 0.044, 0.026).rotX(0.6).bev(0, 0, 0, 0.3, 0.03, 0.006).pop();
		}, 10, 0.012),
		/** A letter slot and the bell with its name card, beside a stair door. */
		bell: one('bell', (b) => {
			b.mat([0.6, 0.6, 0.58], 0.4, 0.4).rbox(0, 0, 0.012, 0.11, 0.16, 0.024, 0.006);
			b.mat(DARK, 0.4).push().translate(0, -0.035, 0.024).rotX(Math.PI / 2).cyl(0, 0, 0.006, 0, 0.014, 0.014, 10).pop();
			b.mat([0.85, 0.84, 0.78], 0.6).bev(0, 0.035, 0.0245, 0.07, 0.03, 0.002);
		}, 0, 0.014),
		/** A row of pots on a balcony's edge or under a shop window: a planter trough with herbs in it. */
		trough: one('trough', (b, c) => {
			b.mat([0.36, 0.2, 0.13], 0.8, 0, M.CONCRETE).rbox(0, 0.09, 0, 0.6, 0.18, 0.2, 0.02);
			b.mat([0.08, 0.06, 0.04], 0.9).bev(0, 0.175, 0, 0.54, 0.014, 0.15);
			const n = c ? 3 : 9;
			for (let i = 0; i < n; i++) { const x = -0.24 + (i * 0.48) / (n - 1), h = 0.12 + 0.1 * Math.abs(Math.sin(i * 2.4)); b.mat([0.1 + 0.05 * Math.sin(i), 0.3 + 0.08 * Math.cos(i * 1.7), 0.08], 0.7).blob(x, 0.2 + h / 2, 0.03 * Math.sin(i * 3.1), 0.06, h / 2 + 0.03, 0.06, c ? 6 : 10, (d) => 1 + 0.25 * Math.sin(d[0] * 9 + i) * Math.cos(d[2] * 8)); }
		}, 12, 0.012)
	};
}

/** Dresses the building's street wall. `b` is the building's own mesh, already in the wall's frame. */
export function dressFront(st: Street, b: MeshBuilder, f: Frame, L: FrontLayout): void {
	const { w, atlas, random, props: sp } = st;
	const k = kit(st);
	const chance = (p: number) => random() < p, range = (a: number, c: number) => a + random() * (c - a);
	const pick = <T>(list: readonly T[]): T => list[Math.floor(random() * list.length)];
	const put = (mesh: number, u: number, y: number, o: number, turn = 0, scale: Vec3 = [1, 1, 1], a: Rect = [1, 1, 1, 0], glow = 0, flags = 0) => w.add(mesh, on(f, u, y, o, scale[0], scale[1], scale[2], turn), a, [random(), glow, 0, 0], flags);
	const poster = (u: number, y: number, o: number, size = 1) => { const s = pick(atlas.of.poster); w.add(sp.poster, on(f, u, y, o, 0.42 * size, 0.6 * size, 1, range(-0.05, 0.05)), s.rect, [random(), 0, 0, 0], 0); };
	const mid = (L.s0 + L.s1) / 2;

	// -- the stair door: a lamp over it, the tenants' board, bell and letter slot, the meters, posters ---------------------
	{
		const lampTone: Vec3 = pick([[1.0, 0.85, 0.6], [0.8, 1.0, 0.9], [1.0, 0.9, 0.75]] as Vec3[]);
		put(k.doorLamp, mid, 2.5, 0.0, 0, [1, 1, 1], [lampTone[0], lampTone[1], lampTone[2], 0], 5);
		w.lights.push({ pos: at(f, mid, 2.45, 0.35), radius: 5, color: [lampTone[0] * 1.6, lampTone[1] * 1.6, lampTone[2] * 1.6], dir: [0, 0, 0], cone: -1, size: 0.2, flicker: chance(0.15) ? random() : 0 });
		const side = chance(0.5) ? 1 : -1;
		st.flatSign(f, pick(atlas.of.directory), mid + side * 0.92, 1.55, 0.02, 0.3, 1.0, 0.5);
		put(k.bell, mid + side * 0.92, 0.85, 0);
		put(k.meters, mid - side * 0.95, 0, 0);
		if (chance(0.7)) poster(mid - side * 0.95, 2.25, 0.012, 0.8);
		if (chance(0.5)) poster(mid + side * 0.92, 2.5, 0.012, 0.7);
		// Over the door: the stairs' own condenser, or a vent.
		if (chance(0.55)) put(k.condenser, mid + range(-0.2, 0.2), 2.75, 0);
		else put(k.vent, mid, 3.0, 0);
	}

	// -- the shops ---------------------------------------------------------------------------------------------------------
	for (const shop of L.shops) {
		const u0 = shop.a0 - 0.2, u1 = shop.a1 + 0.2, width = u1 - u0, door = shop.door;
		// (the two stretches of front either side of the door)
		const bays: [number, number][] = [[u0 + 0.15, door - 0.85], [door + 0.85, u1 - 0.15]];
		if (shop.timber) {
			// A tiled eave on brackets across the front, a row of lanterns under it.
			b.mat([0.1, 0.11, 0.13], 0.35, 0.2);
			b.push().translate((u0 + u1) / 2, 2.98, 0.08).rotX(0.4);
			b.rbox(0, -0.03, 0.5, width - 0.1, 0.04, 1.0, 0.01);
			for (let x = -width / 2 + 0.16; x < width / 2 - 0.1; x += 0.2) b.push().translate(x, 0.0, 0.5).rotX(Math.PI / 2).cyl(0, -0.5, 0.5, 0, 0.07, 0.07, 10).pop();
			b.rbox(0, 0.0, 1.0, width - 0.06, 0.1, 0.06, 0.02);
			b.pop();
			b.mat([0.16, 0.09, 0.05], 0.6, 0, M.WOOD);
			for (const u of [u0 + 0.12, door - 0.82, door + 0.82, u1 - 0.12]) b.push().translate(u, 2.62, 0.08).rotX(0.4).bev(0, 0, 0.42, 0.06, 0.08, 0.85).pop();
			w.sound.awnings.push(at(f, (u0 + u1) / 2, 2.8, 0.6));
			const count = Math.max(2, Math.floor((width - 1) / 0.8)), ls = pick(atlas.of.lantern);
			for (let i = 0; i < count; i++) {
				const u = u0 + 0.6 + (i * (width - 1.2)) / (count - 1);
				if (Math.abs(u - door) < 1.25) continue;                  // (two hang by the door already)
				w.add(sp.lantern, on(f, u, 2.52, 0.86, 1, 1, 1, random() * 6), ls.rect, [random(), 2.2, 0, 0]);
			}
			w.light(at(f, (u0 + u1) / 2, 2.0, 1.0), [2.6, 0.95, 0.35], 6, [0, 0, 0], -1, 1.2);
		} else {
			// A steel front: the housing of its roller shutter under the lintel (on some, the shutter is half down for
			// the night over the windows), and over glazed shops a canvas awning on its arms.
			b.mat([0.4, 0.41, 0.42], 0.45, 0.7).rbox((u0 + u1) / 2, 3.08, 0.1, width - 0.3, 0.26, 0.2, 0.03);
			const lowered = shop.glazed && shop.tone !== 2 && chance(0.3);
			if (lowered) for (const [a, c] of bays) {
				b.mat([0.52, 0.53, 0.54], 0.45, 0.8, M.RIBBED);
				for (let y = 2.9; y > 2.02; y -= 0.075) b.rbox((a + c) / 2, y, 0.085, c - a + 0.06, 0.07, 0.022, 0.009);
				b.mat([0.36, 0.36, 0.37], 0.5, 0.7).rbox((a + c) / 2, 1.98, 0.085, c - a + 0.06, 0.05, 0.04, 0.012);
				for (const u of [a - 0.02, c + 0.02]) b.rbox(u, 2.5, 0.085, 0.045, 1.0, 0.05, 0.01);
			}
			if (shop.glazed && !lowered && chance(0.7)) {
				const tone = pick([[0.5, 0.12, 0.1], [0.12, 0.3, 0.2], [0.14, 0.2, 0.42], [0.52, 0.46, 0.3], [0.5, 0.3, 0.08]] as RGB[]), stripe: RGB = [0.56, 0.55, 0.5];
				const n = Math.max(4, Math.round((width - 0.3) / 0.3)), sw = (width - 0.3) / n;
				for (let i = 0; i < n; i++) {
					const u = u0 + 0.15 + sw * (i + 0.5);
					b.mat(i % 2 ? stripe : tone, 0.85, 0, M.FABRIC);
					// (the slope, and the valance hanging from its edge with a scalloped hem)
					b.push().translate(u, 2.95, 0.2).rotX(0.42).bev(0, 0, 0.5, sw + 0.002, 0.012, 1.0).pop();
					b.bev(u, 2.47, 1.115, sw + 0.002, 0.16, 0.01);
					b.push().translate(u, 2.39, 1.115).rotX(Math.PI / 2).cyl(0, -0.005, 0.005, 0, sw / 2, sw / 2, 12).pop();
				}
				b.mat(STEEL, 0.45, 0.8);
				b.push().translate((u0 + u1) / 2, 2.55, 1.11).rotZ(Math.PI / 2).cyl(0, -(width - 0.3) / 2, (width - 0.3) / 2, 0, 0.014, 0.014, 8).pop();
				for (const u of [u0 + 0.2, u1 - 0.2]) b.tube([[u, 2.3, 0.1], [u, 2.52, 1.1]], 0.012, 8).tube([[u, 2.95, 0.1], [u, 2.56, 1.1]], 0.012, 8);
				w.sound.awnings.push(at(f, (u0 + u1) / 2, 2.8, 0.6));
			}
			if (!shop.glazed) {
				// A closed front (a bar, a karaoke box): tubes of light round the door, the price list in a lit case.
				const tone = pick([[1, 0.25, 0.6], [0.3, 0.8, 1], [1, 0.6, 0.2]] as RGB[]);
				b.mat(tone, 0.3, 0, M.EMISSIVE);
				b.push().translate(door, 2.62, 0.06).rotZ(Math.PI / 2).cyl(0, -0.85, 0.85, 0, 0.012, 0.012, 8).pop();
				for (const s of [-1, 1]) b.cyl(door + s * 0.85, 0.3, 2.62, 0.06, 0.012, 0.012, 8);
				w.light(at(f, door, 2.3, 0.5), [tone[0] * 1.8, tone[1] * 1.8, tone[2] * 1.8], 4.5, [0, 0, 0], -1, 0.6);
				const far = bays[0][1] - bays[0][0] > bays[1][1] - bays[1][0] ? 0 : 1, [a, c] = bays[far];
				if (c - a > 0.9) st.flatSign(f, pick(atlas.of.plate), far === 0 ? c - 0.45 : a + 0.45, 1.2, 0.05, 0.56, 0.3, 0.8);
				for (const [a2, c2] of bays) for (let u = a2 + 0.4; u < c2 - 0.3; u += range(0.55, 1.1)) if (chance(0.6)) poster(u, range(0.75, 1.15), 0.05, 0.9);
			}
		}
		// A sign standing out over the pavement at the end of the front, under the stacks higher up.
		if (chance(0.75)) {
			const s = pick(atlas.of[chance(0.3) ? 'neonV' : 'vertical']), h = range(1.3, 1.9);
			st.bladeSign(f, s, chance(0.5) ? u0 + 0.12 : u1 - 0.12, 2.42 + h / 2, h, range(0.3, 0.5));
		}
		// Along the foot of the front, close to the wall and clear of the door.
		for (const [a, c] of bays) {
			const nearDoor = Math.abs(a - door) < Math.abs(c - door) ? a : c, away = nearDoor === a ? 1 : -1;
			let u = nearDoor + away * 0.25;
			const room = () => (away > 0 ? c - u : u - a);
			const step = (d: number) => { u += away * d; };
			if (chance(0.55)) { const s = pick(atlas.of[chance(0.4) ? 'neonV' : 'vertical']); w.add(sp.standing, on(f, u + away * 0.25, 0, 0.62, 1, 1, 1, Math.PI / 2 + range(-0.3, 0.3)), s.rect, [random(), s.kind === 'neonV' ? 12 : 4.5, 0, 0]); step(0.75); }
			else if (chance(0.5)) { put(sp.umbrella, u + away * 0.2, 0, 0.3); step(0.5); }
			// (between this door and the stairs' people walk close along the wall: nothing there stands far out from it)
			const between = ((a + c) / 2 - door) * (mid - door) > 0;
			const paint = (): Rect => [range(0.1, 0.8), range(0.1, 0.8), range(0.1, 0.8), 0];
			while (room() > 0.7) {
				const r = random();
				if (r < 0.13 && room() > 1.0) { for (let i = 0; i < 2 && room() > 0.5; i++) { put(pick(sp.plants), u + away * 0.25, 0, 0.3 + random() * 0.08, random() * 6, [range(0.8, 1.2), range(0.8, 1.4), range(0.8, 1.2)]); step(0.45); } }
				else if (r < 0.22) { put(k.trough, u + away * 0.35, 0, 0.22, 0); step(0.72); }
				else if (r < 0.34) { put(shop.tone === 1 || !shop.glazed ? pick(sp.crates) : pick(sp.cartons), u + away * 0.4, 0, 0.36, range(-0.2, 0.2)); step(0.95); }
				else if (r < 0.5 && !between) { const n = Math.min(1 + Math.floor(random() * 3), Math.floor((room() - 0.2) / 0.5)); for (let i = 0; i < n; i++) { put(sp.bicycle, u + away * 0.3, 0, 0.95, range(-0.2, 0.2), [1, 1, 1], paint()); step(0.5); } step(0.2); }
				else if (r < 0.58 && room() > 1.9) { put(sp.bicycle, u + away * 0.95, 0, 0.42, Math.PI / 2 + range(-0.08, 0.08), [1, 1, 1], paint()); step(1.95); }
				else if (r < 0.7 && room() > 0.9 && !between) { put(sp.scooter, u + away * 0.4, 0, 1.05, range(-0.25, 0.25) + (chance(0.5) ? Math.PI : 0), [1, 1, 1], pick([[0.75, 0.75, 0.72, 0], [0.5, 0.05, 0.05, 0], [0.08, 0.2, 0.42, 0], [0.9, 0.75, 0.1, 0], [0.06, 0.06, 0.07, 0]] as Rect[])); step(0.85); }
				else if (r < 0.78 && !shop.glazed && room() > 1.15) { sp.vend(f, u + away * 0.55); step(1.12); }
				else if (r < 0.86 && room() > 1.0) { put(pick(sp.rubbish), u + away * 0.5, 0, 0.5, random() * 3, [1, 1, 1], [range(0.8, 1), range(0.8, 1), range(0.8, 1), 0]); step(1.05); }
				else if (r < 0.9 && shop.kind === 1) { put(sp.stool, u + away * 0.3, 0, 0.5); step(0.55); }
				else step(range(0.4, 1.0));
			}
			if (shop.glazed && !shop.timber && chance(0.5) && c - a > 1.2) poster((a + c) / 2 + range(-0.3, 0.3), 0.47, 0.045, 0.85);
		}
		// A kitchen's duct: out through the wall over the shop, up the face of the building, a cowl over the roof.
		if ((shop.kind === 1 || shop.kind === 10 || shop.kind === 3) && chance(0.8)) {
			const u = shop.a0 + 0.35 < L.s0 ? u0 + 0.24 : u1 - 0.24;
			put(k.ductFoot, u, 3.5, 0.05);
			for (let lv = 1; lv < L.floors; lv++) put(k.duct, u, L.y0(lv) + (lv === 1 ? 0.2 : 0), 0.05, 0, [1, lv === 1 ? 2.9 / 3.1 : 1, 1]);
			put(k.cowl, u, L.H, 0.05);
			w.vents.push(at(f, u, L.H + 0.7, 0.9));
		}
	}

	// -- the wall above: condensers, the boards of who is upstairs, pipes, cables, washing ------------------------------------
	const piers: number[] = [];
	for (let lv = 1; lv < L.floors; lv++) {
		const y0 = L.y0(lv), bays = L.bays[lv] ?? [];
		for (const bay of bays) {
			const tenant = L.tenants[lv]?.find((t) => bay.u > t.a0 && bay.u < t.a1);
			if (bay.kind === 2) {
				// A balcony: washing on its pole (a wet night: somebody forgot it), pots along its edge.
				if (tenant && chance(0.6)) put(pick(k.laundry), bay.u + range(-0.1, 0.1), y0 + 1.75, 0.6, chance(0.5) ? Math.PI : 0, [bay.sx, 1, 1]);
				if (chance(0.55)) put(k.trough, bay.u + 0.5 * bay.sx, y0 + 0.12, 0.72, 0, [1, 1, 1]);
				if (chance(0.4)) put(pick(sp.plants), bay.u + 0.7 * bay.sx, y0 + 0.12, 0.3, random() * 6, [0.7, 0.9, 0.7]);
			} else if (bay.kind === 0 || bay.kind === 3 || bay.kind === 5) {
				// Under a window: a condenser on brackets, or the board of the business behind it.
				const business = tenant && tenant.kind >= 22;
				if (bay.kind === 0 && business && chance(0.7)) {
					const s = pick(atlas.of[chance(0.3) ? 'neonH' : 'horizontal']), sw = Math.min(1.6 * bay.sx, 0.42 * s.aspect);
					st.flatSign(f, s, bay.u, y0 + 0.62, 0.1, sw, sw / s.aspect, 0.8);
				} else if (chance(bay.kind === 0 ? 0.5 : 0.35)) put(k.condenser, bay.u + (bay.kind === 0 ? range(-0.3, 0.3) : -0.3), y0 + 0.2, 0);
				else if (chance(0.3)) put(k.vent, bay.u + range(-0.4, 0.4), y0 + 0.6, 0);
			} else if (bay.kind === 4 && tenant && tenant.kind >= 22 && chance(0.3)) {
				// An office's name in its window bay's spandrel.
				const s = pick(atlas.of.plate);
				st.flatSign(f, s, bay.u, y0 + 0.25, 0.08, 0.7, 0.35, 0.7);
			}
		}
		// Cables along the ledge; a pier here and there carries a pipe or conduits all the way up.
		if (chance(0.45)) put(k.cable, L.W / 2, y0 - 0.32, 0.1, 0, [L.W - 0.7, 1, 1]);
		if (lv === 1) for (let i = 0; i + 1 < bays.length; i++) if (chance(0.3)) piers.push((bays[i].u + bays[i + 1].u) / 2);
		for (const u of piers) put((Math.round(u * 7) & 1) ? k.pipe : k.conduits, u, y0 + (lv === 1 ? -0.2 : 0), 0, 0, [1, lv === 1 ? 3.3 / 3.1 : 1, 1], [range(0.7, 1), range(0.7, 1), range(0.65, 0.95), 0]);
	}
}

/** Dresses a flank that stands on a street (the cross street's corner): `g` is the flank's own frame, D long. The rooms'
 *  windows are in its last 6.5 m; the rest is the blind back of the building. */
export function dressFlank(st: Street, g: Frame, D: number, H: number, floors: number, y0: (lv: number) => number, roomsFrom: number, roomsTo: number): void {
	const { w, atlas, random, props: sp } = st;
	const k = kit(st);
	const chance = (p: number) => random() < p, range = (a: number, c: number) => a + random() * (c - a);
	const pick = <T>(list: readonly T[]): T => list[Math.floor(random() * list.length)];
	const put = (mesh: number, u: number, y: number, o: number, turn = 0, scale: Vec3 = [1, 1, 1], a: Rect = [1, 1, 1, 0]) => w.add(mesh, on(g, u, y, o, scale[0], scale[1], scale[2], turn), a, [random(), 0, 0, 0], 0);
	const blind: [number, number] = roomsFrom > D - roomsTo ? [0.4, roomsFrom - 0.3] : [roomsTo + 0.3, D - 0.4], mid = (blind[0] + blind[1]) / 2, len = blind[1] - blind[0];
	// The shop's name again over its side window, and a board standing out at the corner.
	const s = pick(atlas.of.horizontal), sw = Math.min(3.6, roomsTo - roomsFrom - 0.6);
	st.flatSign(g, s, (roomsFrom + roomsTo) / 2, 3.2, 0.16, sw, Math.min(0.9, sw / s.aspect), 1.1);
	// The blind end: a board as wide as it, lit; drinks machines under it, bicycles, condensers, the meters.
	const big = pick(atlas.of[chance(0.5) ? 'horizontal' : 'billboard']), bw = Math.min(len - 0.4, 4.6), bh = Math.min(bw / big.aspect, 1.5);
	st.flatSign(g, big, mid, 3.5, 0.16, bw, bh, 1.0);
	let u = blind[0] + 0.6;
	const n = 1 + Math.floor(random() * 3);
	for (let i = 0; i < n && u < blind[1] - 0.6; i++) { sp.vend(g, u); u += 1.06; }
	if (n) w.sound.vending.push(at(g, u - 0.5, 1, 0.5));
	u += 0.3;
	while (u < blind[1] - 0.5) {
		const r = random();
		if (r < 0.3 && blind[1] - u > 1.9) { put(sp.bicycle, u + 0.9, 0, 0.42, Math.PI / 2 + range(-0.1, 0.1), [1, 1, 1], [range(0.1, 0.8), range(0.1, 0.8), range(0.1, 0.8), 0]); u += 1.9; }
		else if (r < 0.5) { put(sp.condenser, u + 0.4, 0, 0.22, 0); u += 0.95; }
		else if (r < 0.65) { put(k.meters, u + 0.3, 0, 0); u += 0.7; }
		else if (r < 0.8) { put(pick(sp.rubbish), u + 0.5, 0, 0.5, random() * 3, [1, 1, 1], [range(0.8, 1), range(0.8, 1), range(0.8, 1), 0]); u += 1.1; }
		else { put(pick(sp.crates), u + 0.4, 0, 0.36, range(-0.2, 0.2)); u += 1.0; }
	}
	for (let x = blind[0] + 0.5; x < blind[1] - 0.3; x += range(0.6, 1.3)) if (chance(0.5)) { const p = pick(atlas.of.poster); w.add(sp.poster, on(g, x, range(1.9, 2.5), 0.012, 0.42, 0.6, 1, range(-0.05, 0.05)), p.rect, [random(), 0, 0, 0], 0); }
	// Up the blind wall: condensers on brackets, vents, a pipe, conduits; boards standing out at both ends.
	for (let lv = 1; lv < floors; lv++) {
		const y = y0(lv);
		for (let x = blind[0] + 0.7; x < blind[1] - 0.5; x += range(1.0, 2.2)) {
			const r = random();
			if (r < 0.45) put(k.condenser, x, y + range(0.2, 0.9), 0);
			else if (r < 0.65) put(k.vent, x, y + range(1.2, 2.2), 0);
		}
		put(k.pipe, blind[0] + 0.25, y, 0, 0, [1, 1, 1], [0.85, 0.82, 0.75, 0]);
		put(k.conduits, blind[1] - 0.2, y, 0);
		if (chance(0.5)) put(k.cable, D / 2, y - 0.3, 0.1, 0, [D - 0.8, 1, 1]);
	}
	for (const x of [0.35, D - 0.35]) {
		let y = 4.4 + range(0, 0.8);
		while (y < H - 1.4) {
			const sg = pick(atlas.of[chance(0.25) ? 'neonV' : 'vertical']), h = Math.min(range(2.0, 3.2), H - y);
			if (chance(0.8)) st.bladeSign(g, sg, x, y + h / 2, h, range(0.15, 0.45));
			y += h + range(0.2, 1.2);
			if (chance(0.3)) break;
		}
	}
}
