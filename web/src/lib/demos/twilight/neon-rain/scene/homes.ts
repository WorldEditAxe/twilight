// The rooms over the shops: flats, offices, cram schools, mahjong parlours. A unit is not one room with furniture round
// its walls: it has a plan. A flat has a genkan inside its door (tiles, a step of timber, the cupboard for shoes), a
// unit bath behind a folding door (tub, basin, toilet), a kitchen, and one or two rooms divided by partitions with
// fusuma or a door in them; an office has its reception, its screens, a meeting room. Which plan, which kitchen, where
// the bed is, what its tenant collects and how tidy they are: drawn for each unit from the street's generator.
//
// Coordinates as in scene/units.ts: u along the street wall from x0 to x1 (the door from the stairs is in the x0 wall,
// near the street: the unit is mirrored when the stairs are on the other side), o from `front` (the street wall) back
// to -D.

import { M, auditScope } from './mesh';
import * as props from './props';
import type { Surface } from './physics';
import type { Vec3 } from './timeline';
import type { Site } from './units';

type RGB = [number, number, number];
type Rect = [number, number, number, number];
interface Opt { y?: number; tint?: Rect; scale?: Vec3; glow?: number; extra?: number }
/** A part of a unit: a room of its own, or a corner of one. */
interface Zone { u0: number; u1: number; o0: number; o1: number }

const CLOTH: RGB[] = [[0.5, 0.42, 0.3], [0.2, 0.3, 0.42], [0.42, 0.2, 0.18], [0.3, 0.38, 0.28], [0.52, 0.5, 0.46], [0.14, 0.15, 0.2], [0.5, 0.36, 0.14], [0.36, 0.26, 0.4], [0.5, 0.3, 0.34], [0.2, 0.36, 0.4]];
const WOODS: RGB[] = [[0.5, 0.42, 0.3], [0.56, 0.55, 0.5], [0.3, 0.2, 0.12], [0.42, 0.3, 0.18], [0.2, 0.13, 0.08]];
const WARM: Vec3[] = [[2.6, 2.0, 1.25], [2.4, 2.1, 1.6], [2.7, 1.8, 1.05], [2.3, 2.2, 1.9]];
const PARTITION = 0.08, HEAD = 2.0;

export function furnishHome(s: Site, pieceMesh: (s: Site, name: string) => number): void {
	const { W, D, CEIL, FLOOR, atlas, random } = s;
	const x0 = 0.2, x1 = W - 0.2, wide = x1 - x0, front = s.front, back = -D, flip = s.entry === 2, height = CEIL - FLOOR, mid = (x0 + x1) / 2;
	const pick = <T>(list: readonly T[]): T => list[Math.floor(random() * list.length)];
	const chance = (p: number) => random() < p, range = (a: number, c: number) => a + random() * (c - a);
	const tint = (c: RGB, k = 1): Rect => [c[0] * k, c[1] * k, c[2] * k, 0];
	const X = (u: number) => (flip ? W - u : u), R = (t: number) => (flip ? -t : t);
	const P = (name: string, u: number, o: number, turn = 0, opt: Opt = {}) => s.put(pieceMesh(s, name), X(u), FLOOR + (opt.y ?? 0), o, opt.scale ?? [1, 1, 1], R(turn), opt.tint ?? [1, 1, 1, 0], opt.glow ?? 1, opt.extra ?? 0);
	const own = (id: number, u: number, o: number, turn = 0, opt: Opt = {}) => s.put(id, X(u), FLOOR + (opt.y ?? 0), o, opt.scale ?? [1, 1, 1], R(turn), opt.tint ?? [1, 1, 1, 0], opt.glow ?? 0, opt.extra ?? 0);
	const solid = (u0: number, u1: number, o0: number, o1: number, h: number, surface?: Surface) => s.solid(Math.min(X(u0), X(u1)), Math.max(X(u0), X(u1)), Math.min(o0, o1), Math.max(o0, o1), h, surface);
	/** A solid thing w by d on the floor at (u, o), turned by quarter turns. */
	const block = (u: number, o: number, w: number, d: number, h: number, turn = 0, surface?: Surface) => { const q = Math.abs(Math.sin(turn)) > 0.7; solid(u - (q ? d : w) / 2, u + (q ? d : w) / 2, o - (q ? w : d) / 2, o + (q ? w : d) / 2, h, surface); };
	const whole: Zone = { u0: x0, u1: x1, o0: back, o1: front };
	/** A lamp whose light is kept to a zone (and what spills `spill` metres beyond it, through its doorways). */
	const lamp = (z: Zone, u: number, y: number, o: number, color: Vec3, radius: number, shadow = false, spill = 1.3) => {
		// (to the middle of the unit's own walls: a point on a wall is in the light)
		const a = Math.max(x0 - 0.1, z.u0 - spill), c = Math.min(x1 + 0.1, z.u1 + spill);
		s.lamp(X(u), FLOOR + y, o, color, radius, shadow, z === whole ? undefined : [Math.min(X(a), X(c)), Math.max(X(a), X(c)), Math.max(back - 0.1, z.o0 - spill), Math.min(front + 2.4, z.o1 + (z.o1 >= front - 0.01 ? 2.4 : spill))]);
	};
	const goods = [0, 1, 2, 3, 4, 5, 6].map((k) => s.mesh(`goods${k}`, (c) => props.product(k, c), 6, 0.012));
	const labels = atlas.of.label.map((l) => l.rect), plants = [1, 2, 3].map((k) => s.mesh(`plant${k}`, (c) => props.plant(c, k), 10, 0.012));
	const lit = s.lit;
	/** How much lies about (0: a show flat, 1: nobody has tidied for a month). */
	const mess = random();
	/** Something small on a table top at height y. */
	const thing = (u: number, o: number, y: number) => {
		const r = random();
		if (r < 0.3) P('mug', u, o, random() * 6, { y, tint: tint(pick(CLOTH), 1.1) });
		else if (r < 0.55) own(goods[1], u, o, random() * 6, { y, tint: pick(labels) });
		else if (r < 0.7) own(goods[5], u, o, random() * 6, { y, tint: pick(labels) });
		else if (r < 0.85) own(goods[0], u, o, random() * 6, { y, tint: pick(labels) });
		else P('glass', u, o, 0, { y });
	};
	const things = (n: number, u: number, o: number, y: number, ru: number, ro: number) => { for (let i = 0; i < n; i++) if (chance(0.35 + 0.6 * mess)) thing(u + range(-ru, ru), o + range(-ro, ro), y); };
	/** Curtains or blinds on every window. */
	const windows = (what: 'curtain' | 'blind', cloths: RGB[]) => s.hi(() => {
		for (const [u0, u1, y0, y1] of s.windows) {
			const shut = what === 'curtain' && (!lit ? chance(0.6) : chance(0.25));
			s.put(pieceMesh(s, what === 'blind' ? 'blind' : shut ? 'curtainShut' : 'curtain'), (u0 + u1) / 2, y0 - 0.06, front - (what === 'blind' ? 0.05 : 0.09), [(u1 - u0) * (what === 'blind' ? 1 : 0.96), y1 - y0 + (what === 'blind' ? 0.06 : 0.14), 1], Math.PI, tint(cloths[Math.floor(u0 * 3) % cloths.length]), 0, 0);
		}
	});
	/** A lamp on the ceiling of a zone with its light; `kind` is the piece. Its light casts shadows. */
	const ceiling = (z: Zone, kind: string, u: number, o: number, color: Vec3, radius: number, on = lit, tone: Rect = [1, 1, 1, 0], shadow = true) => {
		s.hi(() => P(kind, u, o, kind === 'batten' ? Math.PI / 2 : 0, { y: height, glow: on ? (kind === 'batten' ? 3 : 2.4) : 0, tint: tone }));
		if (on) lamp(z, u, height - (kind === 'pendant' ? 0.75 : 0.3), o, color, radius, shadow);
	};
	/** The light that walls and ceiling send back into a zone: soft, from the middle of it. */
	const bounce = (z: Zone, color: Vec3, k = 1) => lamp(z, (z.u0 + z.u1) / 2, height * 0.7, (z.o0 + z.o1) / 2, [color[0] * k, color[1] * k, color[2] * k], Math.max(5, Math.hypot(z.u1 - z.u0, z.o1 - z.o0) * 0.9), false, 0.4);
	/** With the lamps off a room is not black: the street's glow comes in at the window. */
	const streetGlow = (z: Zone) => lamp(z, (z.u0 + z.u1) / 2, 1.6, Math.min(z.o1, front) - 0.8, [0.5, 0.46, 0.7], 8, false, 0.5);
	/** Is the plane u = c clear of the windows (a partition cannot end in the middle of one)? */
	const clearOfWindows = (c: number) => !s.windows.some((w) => X(c) > w[0] - 0.14 && X(c) < w[1] + 0.14);
	const wallTone: RGB = s.wallTone ?? [0.58, 0.56, 0.5], trim: RGB = s.kind === 21 ? [0.2, 0.13, 0.08] : [0.5, 0.49, 0.45];
	/** A partition from floor to ceiling in the plane u = c ('u': it runs from a0 to a1 along o) or o = c ('o': along u),
	 *  with a doorway from d0 to d1 in it, cased in timber. */
	const partition = (axis: 'u' | 'o', c: number, a0: number, a1: number, door?: [number, number]) => {
		const b = s.b;
		const part = (p0: number, p1: number, y0: number, y1: number) => {
			if (p1 - p0 < 0.02) return;
			b.mat(wallTone, 0.75, 0, M.PAINTED);
			if (axis === 'u') b.rbox(X(c), FLOOR + (y0 + y1) / 2, (p0 + p1) / 2, PARTITION, y1 - y0, p1 - p0, 0.004);
			else b.rbox(X((p0 + p1) / 2), FLOOR + (y0 + y1) / 2, c, p1 - p0, y1 - y0, PARTITION, 0.004);
			if (y0 > 0) return;
			if (axis === 'u') solid(c - PARTITION / 2, c + PARTITION / 2, p0, p1, height); else solid(p0, p1, c - PARTITION / 2, c + PARTITION / 2, height);
			// (a skirting board along both faces)
			b.mat(trim, 0.5, 0, s.kind === 21 ? M.WOOD : M.PLAIN);
			for (const side of [-1, 1]) { if (axis === 'u') b.rbox(X(c) + side * (PARTITION / 2 + 0.006), FLOOR + 0.04, (p0 + p1) / 2, 0.012, 0.08, p1 - p0, 0.004); else b.rbox(X((p0 + p1) / 2), FLOOR + 0.04, c + side * (PARTITION / 2 + 0.006), p1 - p0, 0.08, 0.012, 0.004); }
		};
		if (!door) return part(a0, a1, 0, height);
		part(a0, door[0], 0, height); part(door[1], a1, 0, height); part(door[0], door[1], HEAD, height);
		b.mat(trim, 0.5, 0, M.WOOD);
		for (const d of door) { if (axis === 'u') b.rbox(X(c), FLOOR + HEAD / 2, d, PARTITION + 0.03, HEAD, 0.04, 0.006); else b.rbox(X(d), FLOOR + HEAD / 2, c, 0.04, HEAD, PARTITION + 0.03, 0.006); }
		if (axis === 'u') b.rbox(X(c), FLOOR + HEAD + 0.02, (door[0] + door[1]) / 2, PARTITION + 0.03, 0.04, door[1] - door[0] + 0.08, 0.006);
		else b.rbox(X((door[0] + door[1]) / 2), FLOOR + HEAD + 0.02, c, door[1] - door[0] + 0.08, 0.04, PARTITION + 0.03, 0.006);
	};
	/** A thin sheet of another floor laid on the room's own (tiles in a genkan, a bathroom's floor). */
	const flooring = (z: Zone, tone: RGB, material: number, rough: number, lift = 0.006) => { s.b.mat(tone, rough, 0, material).rbox(X((z.u0 + z.u1) / 2), FLOOR + lift / 2, (z.o0 + z.o1) / 2, z.u1 - z.u0, lift, z.o1 - z.o0, 0.002); };

	// ===== a flat ===========================================================================================================
	if (s.kind === 20 || s.kind === 21) {
		auditScope('interior: flat');
		const tatami = s.kind === 21, cloth = pick(CLOTH), cloth2 = pick(CLOTH), wood = pick(WOODS), warm = pick(WARM);
		const hobby = pick(['guitar', 'easel', 'aquarium', 'plants', 'books', 'hifi', 'games', 'airer', 'none'] as const), second = pick(['plants', 'books', 'airer', 'none', 'none'] as const);
		windows('curtain', [pick(CLOTH), pick(CLOTH)]);

		// -- the genkan: tiles inside the door, a timber edge where the floor begins, the shoe cupboard, an umbrella ------------
		const genkan: Zone = { u0: x0, u1: x0 + 1.15, o0: -1.95, o1: front - 0.02 };
		flooring(genkan, pick([[0.3, 0.3, 0.3], [0.4, 0.36, 0.3], [0.24, 0.27, 0.3]] as RGB[]), M.TILE, 0.4);
		s.b.mat([0.36, 0.24, 0.13], 0.4, 0, M.WOOD).rbox(X(genkan.u1 + 0.03), FLOOR + 0.012, (genkan.o0 + genkan.o1) / 2, 0.06, 0.024, genkan.o1 - genkan.o0, 0.008).rbox(X((genkan.u0 + genkan.u1) / 2 + 0.03), FLOOR + 0.012, genkan.o0 - 0.03, genkan.u1 - genkan.u0 + 0.06, 0.024, 0.06, 0.008);
		P('shoeCabinet', x0 + 0.19, -3.15, Math.PI / 2, { tint: tint(wood) }); block(x0 + 0.19, -3.15, 0.8, 0.36, 0.95, Math.PI / 2);
		if (chance(0.5)) P('slippers', x0 + 1.35, -1.2 + range(-0.3, 0.3), range(0, 6), { tint: tint(pick(CLOTH)) });
		if (chance(0.35)) P('umbrellaStand', x0 + 0.24, front - 0.24, 0.3, { glow: 0 });

		// -- the unit bath, in the back corner on the door's side ---------------------------------------------------------------
		const bath: Zone = { u0: x0, u1: x0 + 1.5, o0: back, o1: back + 2.0 };
		partition('u', bath.u1 + PARTITION / 2, bath.o0, bath.o1 + PARTITION, [back + 0.72, back + 1.44]);
		partition('o', bath.o1 + PARTITION / 2, bath.u0, bath.u1);
		flooring(bath, [0.5, 0.52, 0.5], M.TILE, 0.3, 0.02);
		P('tub', x0 + 0.44, back + 0.6, 0); block(x0 + 0.44, back + 0.6, 0.72, 1.1, 0.6);
		P('toilet', x0 + 0.36, back + 1.62, Math.PI / 2); block(x0 + 0.3, back + 1.62, 0.5, 0.42, 0.45, Math.PI / 2);
		P('basin', x0 + 1.14, back + 1.76, Math.PI, { glow: lit ? 2.5 : 0 }); block(x0 + 1.14, back + 1.76, 0.6, 0.46, 0.84);
		P('bathDoor', bath.u1 + PARTITION / 2, back + 0.74, -Math.PI / 2);
		s.hi(() => P('towel', x0 + 0.001, back + 1.3, Math.PI / 2, { y: 1.5, tint: tint(pick(CLOTH), 1.1), glow: 0 }));
		const bathOn = lit && chance(0.45);
		s.hi(() => P('ceilingLamp', x0 + 0.75, back + 1.0, 0, { y: height, glow: bathOn ? 2.4 : 0, scale: [0.7, 1, 0.7] }));
		if (bathOn) { lamp(bath, x0 + 0.75, height - 0.3, back + 1.0, [1.9, 2.0, 1.9], 4.5, true, 1.2); lamp(bath, x0 + 0.75, 1.3, back + 1.0, [0.5, 0.52, 0.5], 3.2, false, 0.05); }

		// -- the kitchen along the back wall, beyond the bath -------------------------------------------------------------------
		const kStart = bath.u1 + PARTITION + 0.04, kRoom = x1 - kStart;
		let ku = kStart;
		const big = kRoom > 2.6 && chance(0.7);
		if (big) { P('kitchen', ku + 0.94, back + 0.3, 0); block(ku + 0.94, back + 0.3, 1.84, 0.62, 0.9); things(3, ku + 0.5, back + 0.42, 0.884, 0.3, 0.05); ku += 1.9; }
		else { P('kitchenette', ku + 0.62, back + 0.3, 0); block(ku + 0.62, back + 0.3, 1.2, 0.58, 0.9); ku += 1.26; }
		if (x1 - ku > 0.7) { P('fridge', ku + 0.34, back + 0.33, 0, { tint: tint(pick([[0.56, 0.56, 0.54], [0.4, 0.42, 0.44], [0.5, 0.2, 0.16], [0.2, 0.3, 0.3]] as RGB[])) }); block(ku + 0.34, back + 0.33, 0.62, 0.64, 1.6); ku += 0.7; }
		if (x1 - ku > 0.85 && chance(0.7)) { P('rack', ku + 0.4, back + 0.21, 0); block(ku + 0.4, back + 0.21, 0.76, 0.4, 1.5); ku += 0.84; }
		if (x1 - ku > 0.72) { P('washer', x1 - 0.36, back + 0.32, 0); block(x1 - 0.36, back + 0.32, 0.62, 0.6, 0.86); if (chance(0.6)) P('laundryBasket', x1 - 0.4, back + 1.0, random() * 6, { tint: tint(pick(CLOTH)) }); }
		if (chance(0.8)) P('bin', Math.min(ku + 0.2, x1 - 0.25), back + 0.85, 0, { tint: tint([0.4, 0.4, 0.42]) });
		if (lit) lamp(whole, kStart + 0.9, 1.5, back + 0.55, [1.0, 0.9, 0.7], 3.2);

		// -- the rooms: one of three plans, by the width of the unit ---------------------------------------------------------------
		// (where a partition could stand clear of the windows, 2.4 to 3 m from the far wall)
		let split = 0;
		for (const c of [x1 - 2.6, x1 - 2.75, x1 - 2.45, x1 - 2.9, x1 - 2.3, x1 - 3.05]) if (!split && clearOfWindows(c) && c > x0 + 2.4) split = c;
		const plan = wide > 4.9 && split && chance(0.6) ? 'side' : wide > 4.3 && chance(0.55) ? 'across' : 'studio';
		/** Where one sleeps: against the wall u = wallU (the head towards the street), in the zone. */
		const sleep = (z: Zone, wallU: number, side: number, o: number) => {
			if (tatami) { P('futon', wallU + side * 0.62, o, 0, { tint: tint(cloth) }); if (chance(0.6)) P('zabuton', wallU + side * 1.5, o + 0.6, random() * 6, { tint: tint(cloth2) }); }
			else { P('bed', wallU + side * 0.56, o, 0, { tint: tint(cloth) }); block(wallU + side * 0.56, o, 1.02, 2.06, 0.5); }
			if (chance(0.5 + 0.4 * mess)) P('bookPile', wallU + side * 1.3, o + 0.8, random() * 6);
			if (chance(0.6)) { P('floorLamp', wallU + side * 1.32, o + 1.02 > z.o1 - 0.2 ? o - 0.9 : o + 1.02, 0, { glow: lit && chance(0.5) ? 2.2 : 0, tint: [1, 0.85, 0.65, 0] }); }
		};
		const clothes = (u: number, o: number, turn: number) => {
			P(tatami ? 'tansu' : 'wardrobe', u, o, turn, { tint: tint(wood) });
			block(u, o, 0.9, 0.56, tatami ? 1.0 : 1.86, turn);
		};
		/** A desk under a window or against a wall, with what its user does at it. */
		const desk = (u: number, o: number, turn: number, games = false) => {
			const c = Math.cos(turn), sn = Math.sin(turn), at = (dx: number, dz: number): [number, number] => [u + dx * c + dz * sn, o - dx * sn + dz * c];
			P('desk', u, o, turn); block(u, o, 1.2, 0.66, 0.74, turn);
			P('officeChair', ...at(-0.1, 0.65), turn + Math.PI + range(-0.6, 0.6), { tint: tint(pick(CLOTH)) });
			const working = lit ? chance(0.7) : chance(0.3);
			P(games || chance(0.5) ? 'monitor' : 'laptop', ...at(0.1, -0.08), turn, { y: 0.735, tint: pick(atlas.of.screen).rect, glow: working ? 1.1 : 0.02 });
			if (games) P('monitor', ...at(-0.42, -0.05), turn + 0.35, { y: 0.735, tint: pick(atlas.of.screen).rect, glow: working ? 1.1 : 0.02 });
			else P('deskLamp', ...at(-0.42, -0.1), turn + 0.6, { y: 0.735, glow: lit ? 2 : 0 });
			if (chance(0.3 + 0.6 * mess)) P('papers', ...at(0.42, 0.1), random(), { y: 0.735 });
			things(2, ...at(-0.25, 0.15), 0.735, 0.1, 0.08);
			if (working) lamp(whole, ...([at(0, 0.3)[0], 1.0, at(0, 0.3)[1]] as [number, number, number]), games ? [0.7, 0.3, 0.9] : [0.4, 0.5, 0.75], 3.2);
		};
		/** Somewhere to sit and eat or watch: a low table (a kotatsu in winter) or a coffee table, with a sofa or cushions. */
		const sitting = (z: Zone, u: number, o: number, tvWall: 'lo' | 'hi' | null) => {
			const low = tatami || chance(0.3);
			if (!low) P('rug', u, o, 0, { scale: [Math.min(2.2, z.u1 - z.u0 - 1.0), 1, 1.7], tint: tint(pick(CLOTH), 0.8) });
			const kotatsu = low && chance(0.5);
			if (kotatsu) { P('kotatsu', u, o, random() * 0.3, { tint: tint(cloth2, 1.1) }); block(u, o, 0.82, 0.82, 0.38); }
			else { P(low ? 'lowTable' : 'coffeeTable', u, o, low ? random() * 6 : Math.PI / 2); block(u, o, low ? 0.8 : 0.5, low ? 0.8 : 0.95, low ? 0.32 : 0.4); things(3, u, o, low ? 0.32 : 0.398, 0.15, 0.25); if (chance(0.6)) own(goods[6], u + 0.1, o + 0.3, range(0, 6), { y: low ? 0.33 : 0.41, tint: pick(atlas.of.poster).rect, scale: [0.8, 0.8, 0.8] }); }
			if (low) for (let i = 0; i < 2 + Math.floor(random() * 2); i++) P('zabuton', u + Math.cos(i * 2.1 + 1) * 0.95, o + Math.sin(i * 2.1 + 1) * 0.95, random() * 6, { tint: tint(pick(CLOTH)) });
			if (!tvWall) return;
			const wallU = tvWall === 'lo' ? z.u0 : z.u1, side = tvWall === 'lo' ? 1 : -1, tvOn = lit ? chance(0.7) : chance(0.5);
			P('tv', wallU + side * 0.22, o, side * Math.PI / 2, { tint: pick(atlas.of.screen).rect, glow: tvOn ? 1.3 : 0.015 });
			block(wallU + side * 0.22, o, 1.3, 0.42, 0.42, Math.PI / 2);
			if (tvOn) lamp(z, wallU + side * 0.55, 0.9, o, [0.4, 0.55, 0.9], 4.2, false, 0.3);
			const far = tvWall === 'lo' ? z.u1 : z.u0;
			if (!low && Math.abs(far - wallU) > 3.1) { P('sofa', far - side * 0.46, o, -side * Math.PI / 2, { tint: tint(cloth2, 0.9) }); block(far - side * 0.46, o, 1.66, 0.84, 0.45, Math.PI / 2); }
		};
		/** What the tenant likes, somewhere along a wall: at (u, o), facing `turn`. */
		const keep = (what: string, u: number, o: number, turn: number) => {
			if (what === 'guitar') { P('guitar', u, o, turn + range(-0.3, 0.3), { tint: tint(pick([[0.5, 0.33, 0.14], [0.16, 0.1, 0.06], [0.5, 0.16, 0.1]] as RGB[])) }); }
			else if (what === 'easel') { P('easel', u, o, turn + range(-0.3, 0.3)); P('bookPile', u + 0.5 * Math.cos(turn), o - 0.5 * Math.sin(turn), random() * 6); }
			else if (what === 'aquarium') {
				P('aquarium', u, o, turn, { glow: 3, tint: [0.4, 0.8, 1, 0] }); block(u, o, 0.82, 0.36, 1.16, turn);
				s.glass(X(u + Math.sin(turn) * 0.171), FLOOR + 0.9, o + Math.cos(turn) * 0.171, 0.78, 0.42, R(turn), true);
				lamp(whole, u + Math.sin(turn) * 0.5, 0.95, o + Math.cos(turn) * 0.5, [0.25, 0.6, 0.8], 2.6);
			} else if (what === 'plants') { for (let i = 0; i < 4; i++) own(pick(plants), u + (i - 1.5) * 0.36 * Math.cos(turn) + range(-0.05, 0.05), o - (i - 1.5) * 0.36 * Math.sin(turn) + range(-0.05, 0.05), random() * 6, { scale: [range(0.7, 1.2), range(0.8, 1.7), range(0.7, 1.2)] }); }
			else if (what === 'books') { P('bookshelf', u, o, turn); block(u, o, 0.9, 0.32, 1.8, turn); P('bookPile', u + 0.62 * Math.cos(turn) + 0.2 * Math.sin(turn), o - 0.62 * Math.sin(turn) + 0.2 * Math.cos(turn), random() * 6); }
			else if (what === 'hifi') { P('hifi', u, o, turn, { glow: lit ? 2 : 0.2 }); block(u, o, 1.0, 0.4, 0.6, turn); }
			else if (what === 'airer') { P('airer', u + 0.3 * Math.sin(turn), o + 0.3 * Math.cos(turn), turn + Math.PI / 2 + range(-0.3, 0.3)); }
		};
		/** Where something large can stand: against the bathroom's wall, facing the street. */
		const spot: [number, number, number] = [x0 + 0.84, bath.o1 + PARTITION + 0.24, 0];
		const wallThings = (z: Zone) => s.hi(() => { P('aircon', z.u1 - 0.001, Math.max(z.o0 + 0.6, Math.min(z.o1 - 0.6, -2.4)), -Math.PI / 2, { y: height - 0.12 }); if (chance(0.7)) P('clock', z.u1 - 0.001, Math.max(z.o0 + 0.4, z.o1 - 1.6), -Math.PI / 2, { y: 1.95 }); });

		if (plan === 'side') {
			// A bedroom along the far wall, behind fusuma; the door's side is the living room, the kitchen at its back.
			const bed: Zone = { u0: split + PARTITION / 2, u1: x1, o0: -4.3, o1: front }, living: Zone = { u0: x0, u1: split - PARTITION / 2, o0: back, o1: front };
			partition('u', split, bed.o0 - PARTITION, front, [-3.5, -1.7]);
			partition('o', bed.o0 - PARTITION / 2, split, x1);
			P('fusuma', split + 0.03, -3.05, Math.PI / 2, { tint: tint([0.6, 0.58, 0.5]) }); P('fusuma', split - 0.03, -3.3 + (chance(0.5) ? 0 : 0.5), Math.PI / 2, { tint: tint([0.6, 0.58, 0.5]) });
			sleep(bed, x1, -1, front - 1.25);
			clothes(x1 - 0.3, bed.o0 + 0.5, -Math.PI / 2);
			if (bed.u1 - bed.u0 > 2.3) keep(second, bed.u0 + 0.75, bed.o0 + 0.22, 0);
			const bedOn = lit && chance(0.6);
			ceiling(bed, tatami ? 'pendant' : 'ceilingLamp', (bed.u0 + bed.u1) / 2, -2.3, [warm[0] * 0.85, warm[1] * 0.85, warm[2] * 0.85], 6, bedOn, tatami ? tint([0.5, 0.42, 0.3]) : [1, 0.95, 0.85, 0]);
			if (bedOn) bounce(bed, warm, 0.14); else streetGlow(bed);
			wallThings(bed);
			// The living room.
			const lu = Math.min((living.u0 + living.u1) / 2 + 0.5, living.u1 - 1.3);
			sitting(living, lu, -3.0, 'hi');
			ceiling(living, tatami ? 'pendant' : 'ceilingLamp', lu, -2.9, warm, 7.5, lit, tatami ? tint([0.5, 0.42, 0.3]) : [1, 0.95, 0.85, 0]);
			if (lit) bounce(living, warm, 0.16); else streetGlow(living);
			if (living.u1 - living.u0 > 3.3) desk(living.u1 - 0.75, front - 0.42, Math.PI, hobby === 'games'); else keep(hobby, living.u1 - 0.6, front - 0.3, Math.PI);
			if (hobby !== 'games' && living.u1 - living.u0 > 3.3) keep(hobby, ...spot);
			// Behind the bedroom, beside the kitchen: the table one eats at.
			if (x1 - split > 1.9) { P('diningTable', (split + x1) / 2, -5.15, 0); block((split + x1) / 2, -5.15, 0.8, 0.8, 0.73); P('chair', (split + x1) / 2, -4.75 + 0.1, Math.PI + range(-0.3, 0.3), { tint: tint(cloth) }); P('chair', (split + x1) / 2 - 0.65, -5.15, Math.PI / 2 + range(-0.3, 0.3), { tint: tint(cloth) }); things(3, (split + x1) / 2, -5.15, 0.728, 0.25, 0.25); }
		} else if (plan === 'across') {
			// Two rooms one behind the other: the room on the street to live and sleep in, behind a partition with a door
			// at the passage's end; the kitchen and the table at the back.
			const cut = -3.45, living: Zone = { u0: x0 + 1.75, u1: x1, o0: cut + PARTITION / 2, o1: front }, dk: Zone = { u0: x0, u1: x1, o0: back, o1: cut - PARTITION / 2 };
			partition('o', cut, x0 + 1.75, x1, [x0 + 1.95, x0 + 2.75]);
			partition('u', x0 + 1.75, cut, -2.45);
			if (tatami) P('fusuma', x0 + 2.75 + 0.2, cut - 0.06, 0, { tint: tint([0.6, 0.58, 0.5]) }); else P('innerDoor', x0 + 1.95, cut, -Math.PI / 2 - 0.5, { tint: tint(wood) });
			sleep(living, x1, -1, front - 1.25);
			const lu = Math.min(living.u0 + 1.3, x1 - 2.3);
			sitting(living, lu, -2.0, null);
			clothes(x1 - 0.5, cut + PARTITION + 0.3, 0);
			keep(hobby === 'games' ? 'hifi' : hobby, lu + 0.2, cut + PARTITION + 0.24, 0);
			ceiling(living, tatami ? 'pendant' : 'ceilingLamp', (living.u0 + living.u1) / 2, -1.9, warm, 7, lit, tatami ? tint([0.5, 0.42, 0.3]) : [1, 0.95, 0.85, 0]);
			if (lit) bounce(living, warm, 0.16); else streetGlow(living);
			wallThings(living);
			// The dining kitchen.
			const tu = Math.max(kStart + 1.0, Math.min(x1 - 1.0, mid + 0.6));
			P('diningTable', tu, -4.55, 0); block(tu, -4.55, 0.8, 0.8, 0.73);
			P('chair', tu, -4.0, Math.PI + range(-0.3, 0.3), { tint: tint(cloth2) }); P('chair', tu + 0.62, -4.55, -Math.PI / 2 + range(-0.3, 0.3), { tint: tint(cloth2) });
			things(4, tu, -4.55, 0.728, 0.25, 0.25);
			const dkOn = lit && chance(0.7);
			ceiling(dk, 'pendant', tu, -4.55, [warm[0] * 0.9, warm[1] * 0.9, warm[2] * 0.9], 5.5, dkOn, tint([0.5, 0.3, 0.1]));
			if (dkOn) bounce(dk, warm, 0.12);
			if (x1 - tu > 1.6) keep(second, x1 - 0.28, -4.4, -Math.PI / 2);
		} else {
			// One room: the bed by the window or at the back, a desk or a table, what there is space left for.
			const room: Zone = { u0: x0, u1: x1, o0: back, o1: front }, bedBack = wide > 3.6 && chance(0.4);
			if (bedBack) { sleep(room, x1, -1, -4.2); if (wide > 3.9) desk(x1 - 0.75, front - 0.42, Math.PI, hobby === 'games'); }
			else { sleep(room, x1, -1, front - 1.25); clothes(x1 - 0.3, -4.5, -Math.PI / 2); if (wide > 4.0) desk(x1 - 1.9, front - 0.42, Math.PI, hobby === 'games'); }
			const tu = Math.min(mid - 0.1, x0 + 2.0);
			if (wide > 3.4) sitting(room, tu, bedBack ? -2.6 : -3.3, wide > 3.9 ? 'lo' : null);
			if (wide > 3.9) keep(hobby === 'games' ? 'books' : hobby, ...spot);
			else if (hobby === 'guitar' || hobby === 'plants') keep(hobby, x1 - 0.4, -3.3, -Math.PI / 2);
			if (wide > 4.6 && second !== 'none') keep(second, x1 - 0.3, bedBack ? -1.9 : -3.3, -Math.PI / 2);
			ceiling(room, tatami ? 'pendant' : 'ceilingLamp', mid, -2.9, warm, 7.5, lit, tatami ? tint([0.5, 0.42, 0.3]) : [1, 0.95, 0.85, 0]);
			if (lit) bounce(room, warm, 0.16); else streetGlow(room);
			wallThings(room);
		}
		// What is left lying about, by how tidy the tenant is.
		for (let i = 0; i < Math.floor(mess * 4); i++) {
			const u = range(x0 + 2.0, x1 - 0.8), o = range(-4.2, -2.4);
			if (chance(0.4)) P('bookPile', u, o, random() * 6); else if (chance(0.5)) P('laundryBasket', u, o, random() * 6, { tint: tint(pick(CLOTH)) }); else P('crate', u, o, random() * 3, { tint: tint(pick(CLOTH)) });
		}
	} else if (s.kind === 22) {
		// ===== an office ====================================================================================================
		auditScope('interior: office');
		windows('blind', [[1, 1, 1]]);
		const cold: Vec3 = pick([[1.7, 1.95, 2.0], [1.9, 1.95, 1.8], [1.6, 1.9, 1.8]] as Vec3[]);
		const chairs: RGB[] = [[0.1, 0.1, 0.12], [0.14, 0.2, 0.36], [0.3, 0.1, 0.1], [0.14, 0.3, 0.2]], chairTone = pick(chairs);
		/** A desk with what is on it and the chair at it; `side`: which way its user faces along u. */
		const desk = (u: number, o: number, side: number) => {
			P('desk', u, o, -side * Math.PI / 2); block(u, o, 1.2, 0.66, 0.74, Math.PI / 2);
			P('officeChair', u - side * 0.68, o + range(-0.15, 0.15), side * Math.PI / 2 + range(-0.7, 0.7), { tint: tint(chance(0.8) ? chairTone : pick(chairs)) });
			const working = lit ? chance(0.6) : chance(0.12);
			P(chance(0.8) ? 'monitor' : 'laptop', u + side * 0.12, o, -side * Math.PI / 2, { y: 0.735, tint: pick(atlas.of.screen).rect, glow: working ? 1.0 : 0.015 });
			if (chance(0.3 + 0.6 * mess)) P('papers', u - side * 0.1, o + pick([-0.42, 0.42]), random(), { y: 0.735 });
			if (chance(0.5)) thing(u - side * 0.2, o - 0.45, 0.735);
			if (chance(0.25)) P('deskLamp', u + side * 0.2, o + 0.48, random() * 6, { y: 0.735, glow: working ? 2 : 0 });
		};
		const tubes = (z: Zone, list: [number, number][]) => { list.forEach(([u, o]) => ceiling(z, 'batten', u, o, cold, 6.5, lit, [1, 1, 1, 0], true)); if (lit) bounce(z, cold, 0.2); else streetGlow(z); };
		const plan = wide > 5.4 && chance(0.45) ? 'rooms' : wide > 4.2 && chance(0.5) ? 'studio' : 'open';
		let open: Zone = whole;
		if (plan === 'rooms') {
			// A meeting room across the back behind a partition; the office in front of it, a row of screens by the door.
			const cut = -4.1, meeting: Zone = { u0: x0 + 1.6, u1: x1, o0: back, o1: cut - PARTITION / 2 };
			open = { u0: x0, u1: x1, o0: cut + PARTITION / 2, o1: front };
			partition('o', cut, x0 + 1.6, x1, [x0 + 1.8, x0 + 2.6]);
			partition('u', x0 + 1.6, back, cut);
			P('innerDoor', x0 + 1.8, cut, Math.PI / 2 + 0.6, { tint: tint([0.5, 0.48, 0.42]) });
			const mu = (meeting.u0 + meeting.u1) / 2 + 0.3;
			P('meetingTable', mu, -5.3, 0); block(mu, -5.3, 2.0, 0.9, 0.74);
			for (const du of [-0.6, 0, 0.6]) for (const side of [-1, 1]) P('officeChair', mu + du + range(-0.05, 0.05), -5.3 + side * 0.72, (side > 0 ? Math.PI : 0) + range(-0.5, 0.5), { tint: tint(chairTone) });
			things(4, mu, -5.3, 0.74, 0.7, 0.25);
			s.hi(() => P('whiteboard', x1 - 0.001, -5.3, -Math.PI / 2, { y: 1.45 }));
			const on = lit && chance(0.6);
			ceiling(meeting, 'batten', mu, -5.3, cold, 5.5, on); if (on) bounce(meeting, cold, 0.2);
			// (behind the stairs' side of the partition: the copier and the tea)
			P('copier', x0 + 0.62, back + 0.4, 0); block(x0 + 0.62, back + 0.4, 0.9, 0.62, 1.1);
			P('teaPoint', x0 + 0.4, back + 1.5, Math.PI / 2); block(x0 + 0.4, back + 1.5, 0.7, 0.42, 0.9, Math.PI / 2);
			for (let u = x0 + 2.3, i = 0; u < x1 - 1.0; u += 2.7, i++) for (const o of i === 0 ? [-2.6] : [-1.3, -2.6]) { desk(u - 0.34, o, 1); desk(u + 0.34, o, -1); }
			for (let o = -2.5; o > cut + 0.6; o -= 1.22) P('screen', x0 + 1.55, o, Math.PI / 2, { tint: tint(pick(CLOTH)) });
		} else if (plan === 'studio') {
			// One long table down the room, shelves and plan chests along the wall, a corner to talk in.
			const tu = Math.min(x1 - 1.3, mid + 0.5);
			for (const o of [-2.6, -4.5]) {
				P('meetingTable', tu, o, Math.PI / 2); block(tu, o, 0.9, 2.0, 0.74);
				for (const d of [-0.5, 0.5]) for (const side of [-1, 1]) {
					if (chance(0.25)) continue;
					P('officeChair', tu + side * 0.75, o + d, -side * Math.PI / 2 + range(-0.6, 0.6), { tint: tint(chairTone) });
					P(chance(0.6) ? 'laptop' : 'monitor', tu + side * 0.2, o + d, side * Math.PI / 2, { y: 0.74, tint: pick(atlas.of.screen).rect, glow: (lit ? chance(0.7) : chance(0.1)) ? 1.0 : 0.015 });
				}
				things(3, tu, o, 0.74, 0.1, 0.8);
				P('papers', tu, o + range(-0.2, 0.2), random(), { y: 0.74 });
			}
			for (let o = -2.4; o > back + 1.4 && x1 - tu > 1.5; o -= 0.92) { P('bookshelf', x1 - 0.17, o, -Math.PI / 2); }
			if (x1 - tu > 1.5) solid(x1 - 0.33, x1, back + 1.0, -1.95, 1.8, 'wood');
			P('copier', x0 + 0.62, back + 0.4, 0); block(x0 + 0.62, back + 0.4, 0.9, 0.62, 1.1);
			P('teaPoint', x0 + 1.6, back + 0.25, 0); block(x0 + 1.6, back + 0.25, 0.7, 0.42, 0.9);
			P('sofa', x0 + 0.46, -3.6, Math.PI / 2, { tint: tint(pick(CLOTH), 0.9) }); block(x0 + 0.46, -3.6, 1.66, 0.84, 0.45, Math.PI / 2);
			own(pick(plants), x0 + 0.4, -4.75, random() * 6, { scale: [1.1, 1.5, 1.1] });
			s.hi(() => P('whiteboard', x0 + 0.001, -3.6, Math.PI / 2, { y: 1.55 }));
		} else {
			// Islands of desks face to face (or one row, where the room is narrow); filing along the back wall.
			if (wide < 4.3 && chance(0.5)) for (const o of chance(0.5) ? [-2.7, -4.0] : [-1.5, -2.8, -4.1]) desk(x1 - 0.36, o, 1);
			else if (wide < 4.3) {
				// (a narrow office: one table along the far wall that everybody shares)
				P('meetingTable', x1 - 0.5, -3.3, Math.PI / 2); block(x1 - 0.5, -3.3, 0.9, 2.0, 0.74, 0);
				for (const o of [-2.6, -3.3, -4.0]) { if (chance(0.2)) continue; P('officeChair', x1 - 1.25, o + range(-0.1, 0.1), Math.PI / 2 + range(-0.6, 0.6), { tint: tint(chairTone) }); P(chance(0.5) ? 'laptop' : 'monitor', x1 - 0.4, o, -Math.PI / 2, { y: 0.74, tint: pick(atlas.of.screen).rect, glow: (lit ? chance(0.7) : chance(0.1)) ? 1.0 : 0.015 }); }
				things(4, x1 - 0.6, -3.3, 0.74, 0.15, 0.8);
			}
			else for (let u = x0 + 2.25, i = 0; u < x1 - 1.3; u += 2.9, i++) for (const o of i === 0 ? [-2.9, -4.2] : [-1.5, -2.8, -4.1]) { desk(u - 0.34, o, 1); desk(u + 0.34, o, -1); }
			let fu = x1 - 0.28;
			for (let i = 0; i < Math.min(3, Math.floor((wide - 1.6) / 0.5)); i++, fu -= 0.48) { P('filing', fu, back + 0.33, 0); block(fu, back + 0.33, 0.48, 0.62, 1.34); }
			if (fu - x0 > 2.6 && chance(0.6)) { P('lockers', fu - 0.3, back + 0.25, 0, { tint: tint(pick([[0.42, 0.46, 0.48], [0.5, 0.48, 0.4], [0.3, 0.36, 0.42]] as RGB[])) }); block(fu - 0.3, back + 0.25, 0.9, 0.45, 1.8); }
			P('copier', x0 + 0.62, back + 0.4, 0); block(x0 + 0.62, back + 0.4, 0.9, 0.62, 1.1);
			if (chance(0.6)) { P('teaPoint', x0 + 0.4, back + 1.6, Math.PI / 2); block(x0 + 0.4, back + 1.6, 0.7, 0.42, 0.9, Math.PI / 2); }
			else own(pick(plants), x0 + 0.45, back + 1.4, random() * 6, { scale: [1.1, 1.4, 1.1] });
			s.hi(() => P('whiteboard', x0 + 0.001, -3.9, Math.PI / 2, { y: 1.45 }));
		}
		const rows = open.u1 - open.u0 > 5.6 ? [open.u0 + wide * 0.3, open.u0 + wide * 0.72] : [mid];
		tubes(open, [...rows.map((u): [number, number] => [u, -1.8]), ...(open.o0 < -5 ? [[mid, -4.6] as [number, number]] : [[mid, open.o0 + 0.9] as [number, number]])]);
		P('bin', x0 + 0.45, -2.3, 0, { tint: tint([0.3, 0.3, 0.32]) });
		s.hi(() => { P('clock', mid + 0.8, front - 0.001, Math.PI, { y: 2.45 }); P('aircon', x1 - 0.001, -3.0, -Math.PI / 2, { y: height - 0.12 }); });
	} else if (s.kind === 23) {
		// ===== a cram school ==================================================================================================
		auditScope('interior: cram school');
		windows('blind', [[1, 1, 1]]);
		const tube: Vec3 = [1.8, 2.0, 1.9];
		const booths = wide > 3.8 && chance(0.45);
		if (booths) {
			// Self-study: booths back to back down the room and along the far wall, the tutor's desk by the door's wall.
			for (let o = -1.0; o > back + 0.8; o -= 0.92) { P('booth', x1 - 0.32, o, -Math.PI / 2, { glow: lit && chance(0.6) ? 2.5 : 0 }); P('chair', x1 - 0.95, o + range(-0.05, 0.05), Math.PI / 2 + range(-0.4, 0.4), { tint: tint([0.2, 0.2, 0.22]) }); }
			solid(x1 - 0.64, x1, back + 0.4, -0.5, 1.4);
			if (wide > 5.0) {
				const u = x1 - 2.6;
				for (let o = -2.6; o > back + 0.8; o -= 0.92) for (const side of [-1, 1]) { P('booth', u + side * 0.32, o, side * Math.PI / 2, { glow: lit && chance(0.6) ? 2.5 : 0 }); P('chair', u + side * 0.95, o, -side * Math.PI / 2 + range(-0.4, 0.4), { tint: tint([0.2, 0.2, 0.22]) }); }
				solid(u - 0.64, u + 0.64, back + 0.4, -2.1, 1.4);
			}
			P('desk', x0 + 0.45, -3.6, Math.PI / 2); block(x0 + 0.45, -3.6, 1.2, 0.66, 0.74, Math.PI / 2);
			P('officeChair', x0 + 1.1, -3.6, -Math.PI / 2 + range(-0.5, 0.5), { tint: tint([0.14, 0.2, 0.36]) });
			P('papers', x0 + 0.45, -3.4, 0.4, { y: 0.735 }); P('monitor', x0 + 0.4, -3.8, Math.PI / 2, { y: 0.735, tint: pick(atlas.of.screen).rect, glow: lit ? 1 : 0.015 });
			P('lockers', x0 + 0.7, back + 0.25, 0, { tint: tint([0.42, 0.46, 0.48]) }); block(x0 + 0.7, back + 0.25, 0.9, 0.45, 1.8);
			P('bookshelf', x0 + 0.17, -5.0, Math.PI / 2); block(x0 + 0.17, -5.0, 0.9, 0.32, 1.8, Math.PI / 2);
			s.hi(() => P('whiteboard', x0 + 0.001, -3.6, Math.PI / 2, { y: 1.6 }));
		} else {
			// A classroom: rows of desks facing the blackboard on the back wall, the teacher's desk before it.
			s.hi(() => P('blackboard', mid, back + 0.001, 0, { y: 1.5 }));
			P('desk', mid + 0.6, back + 1.25, Math.PI); block(mid + 0.6, back + 1.25, 1.2, 0.66, 0.74);
			P('chair', mid + 0.5, back + 0.6, 0.2, { tint: tint([0.2, 0.2, 0.22]) });
			P('papers', mid + 0.4, back + 1.25, 0.4, { y: 0.735 }); thing(mid + 0.95, back + 1.3, 0.735);
			for (let u = x0 + 0.75; u < x1 - 0.45; u += 0.98) for (let o = front - 1.3; o > back + 2.4; o -= 1.08) {
				// (none by the door: the way in stays clear)
				if (u < x0 + 2.3 && o > -2.6) continue;
				P('schoolDesk', u + range(-0.03, 0.03), o - 0.35, range(-0.06, 0.06)); block(u, o - 0.35, 0.62, 0.42, 0.72);
				if (chance(0.25 + 0.3 * mess)) P('papers', u, o - 0.4, random() * 6, { y: 0.72, scale: [0.7, 1, 0.7] });
			}
			P('bookshelf', x0 + 0.17, back + 0.7, Math.PI / 2); block(x0 + 0.17, back + 0.7, 0.9, 0.32, 1.8, Math.PI / 2);
			if (wide > 4.4) { P('lockers', x1 - 0.24, back + 0.7, -Math.PI / 2, { tint: tint([0.5, 0.48, 0.4]) }); block(x1 - 0.24, back + 0.7, 0.9, 0.45, 1.8, Math.PI / 2); }
		}
		ceiling(whole, 'batten', mid, -1.9, tube, 6.5); ceiling(whole, 'batten', mid, -4.6, tube, 6.5);
		if (lit) bounce(whole, tube, 0.2); else streetGlow(whole);
		s.hi(() => { P('clock', x1 - 0.001, -3.0, -Math.PI / 2, { y: 2.2 }); P('aircon', x1 - 0.001, -1.6, -Math.PI / 2, { y: height - 0.12 }); });
		P('umbrellaStand', x0 + 0.24, front - 0.24, 0.3, { glow: 0 });
	} else if (s.kind === 24) {
		// ===== a mahjong parlour ================================================================================================
		auditScope('interior: mahjong parlour');
		windows('curtain', [pick([[0.3, 0.12, 0.1], [0.12, 0.2, 0.14], [0.3, 0.26, 0.14]] as RGB[])]);
		const shade = tint(pick([[0.1, 0.25, 0.14], [0.4, 0.1, 0.08], [0.4, 0.32, 0.1]] as RGB[])), seat = tint(pick([[0.3, 0.1, 0.08], [0.1, 0.14, 0.1], [0.16, 0.12, 0.1]] as RGB[]));
		if (lit) bounce(whole, [2.4, 1.9, 1.2], 0.13); else streetGlow(whole);
		let lamps = 0;
		const table = (u: number, o: number) => {
			P('mahjongTable', u, o, range(-0.08, 0.08)); block(u, o, 0.92, 0.92, 0.78);
			for (let i = 0; i < 4; i++) P('chair', u + Math.sin(i * 1.5708) * 0.82, o + Math.cos(i * 1.5708) * 0.82, i * 1.5708 + Math.PI + range(-0.4, 0.4), { tint: seat });
			ceiling(whole, 'pendant', u, o, [2.6, 2.0, 1.2], 5, lit && lamps++ < 4, shade, lamps <= 2);
			if (chance(0.8)) { P('cafeTable', u + 1.15, o + 0.2, 0, { scale: [0.6, 0.8, 0.6], tint: tint([0.2, 0.12, 0.07]) }); P('ashtray', u + 1.15, o + 0.2, 0, { y: 0.59 }); thing(u + 1.22, o + 0.3, 0.588); }
		};
		const counter = wide > 4.4 && chance(0.5);
		for (let u = x0 + 2.0; u < x1 - 1.0; u += 2.4) for (const o of counter ? [-2.2] : [-1.75, -4.1]) table(u, o);
		if (wide < 3.9) table(mid + 0.5, -3.6);
		if (counter) {
			// A counter across the back where the house sells drinks, stools at it, the bottles behind.
			const n = Math.max(2, Math.min(4, Math.floor(x1 - x0 - 2.6)));
			const stool = s.mesh('barStool', (c) => props.barStool(c), 8, 0.01);
			for (let i = 0; i < n; i++) {
				const u = x1 - 0.6 - i;
				P('barCounter', u, back + 1.25, 0); P('backBar', u, back + 0.21, 0);
				for (let k = 0; k < 3; k++) for (let j = 0; j < 6; j++) if (chance(0.85)) own(goods[0], u - 0.42 + j * 0.165, back + 0.14, random() * 6, { y: 1.333 + k * 0.36, tint: pick(labels), scale: [1, 1.15, 1] });
				own(stool, u + range(-0.08, 0.08), back + 1.97, random() * 6, { tint: seat });
				if (chance(0.6)) P('glass', u + range(-0.3, 0.3), back + 1.3, 0, { y: 1.096 });
			}
			solid(x1 - 0.1 - n, x1, back, back + 1.6, 1.1, 'wood');
			ceiling(whole, 'pendant', x1 - 0.6 - (n - 1) / 2, back + 1.3, [2.4, 1.5, 0.8], 5, lit, shade, false);
			P('kitchenette', x0 + 2.3, back + 0.3, 0); block(x0 + 2.3, back + 0.3, 1.2, 0.58, 0.9);
		} else {
			P('kitchen', x0 + 1.02, back + 0.3, 0); block(x0 + 1.02, back + 0.3, 1.84, 0.62, 0.9);
			P('sofa', x1 - 1.0, back + 0.45, 0, { tint: tint([0.3, 0.1, 0.1]) }); block(x1 - 1.0, back + 0.45, 1.66, 0.84, 0.45);
		}
		P('coatStand', x0 + 0.4, -2.9, 0);
		P('umbrellaStand', x0 + 0.24, front - 0.24, 0.3, { glow: 0 });
		s.hi(() => { P('clock', x0 + 0.001, -4.6, Math.PI / 2, { y: 2.1 }); P('aircon', x1 - 0.001, -2.6, -Math.PI / 2, { y: height - 0.12 }); });
	}
	auditScope('');
}
