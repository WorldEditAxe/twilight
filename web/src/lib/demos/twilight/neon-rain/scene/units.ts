// What is in every room of the street: the shops on the ground floors (each lot a different trade) and the flats,
// offices, classrooms and mahjong parlours over them. A room's furnisher places pieces of furniture (scene/furniture.ts)
// by the room's own measurements, so the same flat fits a lot six metres wide or ten, and no two come out alike: the
// street's generator picks the colours, the clutter, who left the television on and who is asleep.
// (The rooms upstairs have plans of their own, with partitions and bathrooms: scene/homes.ts furnishes those.)
//
// Coordinates are the room's own: u along the street wall (the room lies between u = 0.2 and W - 0.2), y up, o out of
// the front (the room lies between `front` and -D). A room upstairs is entered from the stairs through a side wall, near
// the street; where that is the high wall the whole room is laid out the other way round (`flip`).

import { M, MeshBuilder, auditScope, scoped } from './mesh';
import * as props from './props';
import { FURNITURE } from './furniture';
import { FITTINGS } from './fittings';
import { furnishHome } from './homes';
import { furnish, type ShopSite } from './interiors';
import type { SignKind } from './signs';
import type { Surface } from './physics';
import type { Vec3 } from './timeline';

type RGB = [number, number, number];
type Rect = [number, number, number, number];

/** What a room's builder (scene/buildings.ts) gives its furnisher, beyond what the three old shops needed. */
export interface Site extends ShopSite {
	/** Where the inside face of the street wall is, the storey (0: a shop), which of the building's rooms on it. */
	front: number;
	level: number;
	seed: number;
	/** Where the door is: 0 the low side wall, 2 the high side wall, 3 the front. */
	entry: 0 | 2 | 3;
	/** Somebody is in, with the lights on. */
	lit: boolean;
	/** The windows in the street wall: from u0 to u1, y0 to y1. */
	windows: Rect[];
	/** The colour of the unit's walls (a flat's partitions are painted to match). */
	wallTone?: RGB;
	/** A lamp; `within`: the part of the room its light is kept to (u0, u1, o0, o1). */
	lamp: (u: number, y: number, o: number, color: Vec3, radius: number, shadow?: boolean, within?: [number, number, number, number]) => void;
	/** What `fill` places hangs high (lamps, curtains): it is drawn from further away and from below. */
	hi: (fill: () => void) => void;
}

export interface Kind {
	name: string;
	/** The floor: material, colour, roughness; and what it is underfoot. */
	floor: [number, RGB, number];
	surface: Surface;
	ceiling: RGB;
	wall: RGB;
	/** A shop's front: the colour under its windows, timber or steel, glazed or closed; its sign; how it sounds inside. */
	sill: RGB;
	timber: boolean;
	glazed: boolean;
	sign: SignKind;
	tone: number;
	/** Fits a narrow shop. */
	small?: boolean;
}
const shop = (name: string, floor: [number, RGB, number], surface: Surface, ceiling: RGB, wall: RGB, sill: RGB, timber: boolean, glazed: boolean, sign: SignKind, tone: number, small = true): Kind => ({ name, floor, surface, ceiling, wall, sill, timber, glazed, sign, tone, small });
const home = (name: string, floor: [number, RGB, number], surface: Surface, wall: RGB): Kind => ({ name, floor, surface, ceiling: [0.78, 0.78, 0.75], wall, sill: wall, timber: false, glazed: true, sign: 'plate', tone: 0 });

/** Every kind of room, by its number. 0 to 2 are the three shops the street began with (scene/interiors.ts). */
export const KINDS: (Kind | undefined)[] = [];
KINDS[0] = shop('convenience store', [M.TILE, [0.6, 0.6, 0.58], 0.3], 'tile', [0.8, 0.8, 0.78], [0.93, 0.89, 0.79], [0.3, 0.3, 0.32], false, true, 'horizontal', 0, false);
KINDS[1] = shop('ramen bar', [M.WOOD, [0.16, 0.1, 0.06], 0.3], 'wood', [0.07, 0.06, 0.06], [0.2, 0.12, 0.07], [0.2, 0.12, 0.07], true, true, 'horizontal', 1, false);
KINDS[2] = shop('arcade', [M.TILE, [0.06, 0.05, 0.1], 0.3], 'tile', [0.07, 0.06, 0.06], [0.05, 0.04, 0.09], [0.3, 0.3, 0.32], false, true, 'neonH', 2, false);
KINDS[3] = shop('bar', [M.WOOD, [0.2, 0.12, 0.07], 0.3], 'wood', [0.06, 0.05, 0.05], [0.16, 0.07, 0.06], [0.07, 0.07, 0.09], false, false, 'neonH', 1);
KINDS[4] = shop('pachinko parlour', [M.CARPET, [0.12, 0.05, 0.2], 0.95], 'carpet', [0.06, 0.06, 0.07], [0.3, 0.1, 0.12], [0.3, 0.3, 0.32], false, true, 'neonH', 2);
KINDS[5] = shop('coin laundry', [M.TILE, [0.5, 0.52, 0.5], 0.3], 'tile', [0.72, 0.72, 0.7], [0.5, 0.56, 0.58], [0.2, 0.3, 0.4], false, true, 'horizontal', 0);
KINDS[6] = shop('pharmacy', [M.TILE, [0.58, 0.58, 0.56], 0.3], 'tile', [0.76, 0.76, 0.74], [0.58, 0.6, 0.56], [0.1, 0.35, 0.2], false, true, 'horizontal', 0);
KINDS[7] = shop('karaoke', [M.CARPET, [0.1, 0.04, 0.16], 0.95], 'carpet', [0.1, 0.08, 0.13], [0.34, 0.16, 0.42], [0.08, 0.05, 0.12], false, false, 'neonH', 2);
KINDS[8] = shop('bookshop', [M.WOOD, [0.3, 0.2, 0.11], 0.35], 'wood', [0.6, 0.57, 0.5], [0.5, 0.45, 0.36], [0.2, 0.12, 0.07], true, true, 'horizontal', 1);
KINDS[9] = shop('florist', [M.TILE, [0.36, 0.38, 0.36], 0.35], 'tile', [0.7, 0.7, 0.66], [0.45, 0.52, 0.45], [0.16, 0.26, 0.18], false, true, 'horizontal', 0);
KINDS[10] = shop('coffee shop', [M.WOOD, [0.22, 0.13, 0.07], 0.3], 'wood', [0.5, 0.45, 0.36], [0.4, 0.3, 0.2], [0.2, 0.12, 0.07], true, true, 'horizontal', 1);
KINDS[20] = home('flat', [M.WOOD, [0.42, 0.3, 0.17], 0.35], 'wood', [0.58, 0.56, 0.5]);
KINDS[21] = home('tatami flat', [M.TATAMI, [0.5, 0.5, 0.3], 0.7], 'tatami', [0.56, 0.52, 0.42]);
KINDS[22] = home('office', [M.RUG, [0.2, 0.22, 0.26], 0.95], 'carpet', [0.58, 0.58, 0.56]);
KINDS[23] = home('cram school', [M.WOOD, [0.36, 0.27, 0.16], 0.4], 'wood', [0.56, 0.57, 0.52]);
KINDS[24] = home('mahjong parlour', [M.RUG, [0.12, 0.2, 0.14], 0.95], 'carpet', [0.42, 0.36, 0.26]);
/** The trades a lot's shop is drawn from (the three old shops stand where they always stood). */
export const SHOPS = [3, 4, 5, 6, 7, 8, 9, 10];

const CLOTH: RGB[] = [[0.5, 0.42, 0.3], [0.2, 0.3, 0.42], [0.42, 0.2, 0.18], [0.3, 0.38, 0.28], [0.52, 0.5, 0.46], [0.14, 0.15, 0.2], [0.5, 0.36, 0.14], [0.36, 0.26, 0.4]];
const PETALS: RGB[] = [[0.6, 0.08, 0.12], [0.6, 0.5, 0.08], [0.58, 0.56, 0.52], [0.55, 0.2, 0.4], [0.5, 0.25, 0.08], [0.35, 0.2, 0.55]];

export function furnishUnit(s: Site): void {
	if (s.kind < 3) { auditScope(`interior: ${KINDS[s.kind]!.name}`); furnish(s); auditScope(''); entrance(s); return; }
	if (s.kind >= 20) return furnishHome(s, pieceMesh);
	const { W, D, CEIL, FLOOR, atlas, random } = s;
	const x0 = 0.2, x1 = W - 0.2, wide = x1 - x0, front = s.front, back = -D, flip = s.entry === 2;
	const pick = <T>(list: readonly T[]): T => list[Math.floor(random() * list.length)];
	const chance = (p: number) => random() < p, range = (a: number, c: number) => a + random() * (c - a);
	const tint = (c: RGB, k = 1): Rect => [c[0] * k, c[1] * k, c[2] * k, 0];
	const X = (u: number) => (flip ? W - u : u), R = (t: number) => (flip ? -t : t);
	const mesh = (name: string) => pieceMesh(s, name);
	interface Opt { y?: number; tint?: Rect; scale?: Vec3; glow?: number; extra?: number }
	/** Places a piece: where (u, o) on the floor, turned how. */
	const P = (name: string, u: number, o: number, turn = 0, opt: Opt = {}) => s.put(mesh(name), X(u), FLOOR + (opt.y ?? 0), o, opt.scale ?? [1, 1, 1], R(turn), opt.tint ?? [1, 1, 1, 0], opt.glow ?? 1, opt.extra ?? 0);
	const own = (id: number, u: number, o: number, turn = 0, opt: Opt = {}) => s.put(id, X(u), FLOOR + (opt.y ?? 0), o, opt.scale ?? [1, 1, 1], R(turn), opt.tint ?? [1, 1, 1, 0], opt.glow ?? 0, opt.extra ?? 0);
	const solid = (u0: number, u1: number, o0: number, o1: number, h: number, surface?: Surface) => s.solid(Math.min(X(u0), X(u1)), Math.max(X(u0), X(u1)), Math.min(o0, o1), Math.max(o0, o1), h, surface);
	/** A solid thing w by d on the floor at (u, o), turned by quarter turns. */
	const block = (u: number, o: number, w: number, d: number, h: number, turn = 0, surface?: Surface) => { const q = Math.abs(Math.sin(turn)) > 0.7; solid(u - (q ? d : w) / 2, u + (q ? d : w) / 2, o - (q ? w : d) / 2, o + (q ? w : d) / 2, h, surface); };
	const lamp = (u: number, y: number, o: number, color: Vec3, radius: number, shadow = false) => s.lamp(X(u), FLOOR + y, o, color, radius, shadow);
	const goods = [0, 1, 2, 3, 4, 5, 6].map((k) => s.mesh(`goods${k}`, (c) => props.product(k, c), 6, 0.012));
	const labels = atlas.of.label.map((l) => l.rect), plants = [1, 2, 3].map((k) => s.mesh(`plant${k}`, (c) => props.plant(c, k), 10, 0.012));
	const stool = s.mesh('barStool', (c) => props.barStool(c), 8, 0.01);
	const lit = s.lit, mid = (x0 + x1) / 2, height = CEIL - FLOOR;
	/** Something small on a table top at height y. */
	const thing = (u: number, o: number, y: number) => {
		const r = random();
		if (r < 0.3) P('mug', u, o, random() * 6, { y, tint: tint(pick(CLOTH), 1.1) });
		else if (r < 0.55) own(goods[1], u, o, random() * 6, { y, tint: pick(labels) });
		else if (r < 0.7) own(goods[5], u, o, random() * 6, { y, tint: pick(labels) });
		else if (r < 0.85) own(goods[0], u, o, random() * 6, { y, tint: pick(labels) });
		else P('glass', u, o, 0, { y });
	};
	/** Goods along a metre of shelving at (u, o) facing `turn`: four shelves. */
	const stock = (u: number, o: number, turn: number, kinds: number[]) => {
		const c = Math.cos(turn), sn = Math.sin(turn);
		for (let k = 0; k < 4; k++) {
			const kind = pick(kinds), width = [0.075, 0.07, 0.13, 0.17, 0.1, 0.11, 0.24][kind], label = pick(labels);
			for (let lx = -0.44 + width / 2; lx < 0.45 - width / 2; lx += width + 0.014) {
				if (chance(0.06)) continue;
				const lz = 0.1 - k * 0.0 + (k === 0 ? 0.02 : 0);
				own(goods[kind], u + lx * c + lz * sn, o - lx * sn + lz * c, turn + range(-0.06, 0.06), { y: 0.411 + k * 0.33, tint: chance(0.75) ? label : pick(labels) });
			}
		}
	};
	const gondola = (u: number, o: number, turn: number, kinds: number[]) => { P('gondola', u, o, turn); stock(u, o, turn, kinds); };
	/** Curtains or blinds on every window; lamps on the ceiling. */
	const windows = (what: 'curtain' | 'blind', cloth: RGB) => s.hi(() => {
		for (const [u0, u1, y0, y1] of s.windows) {
			const shut = what === 'curtain' && (!lit ? chance(0.6) : chance(0.2));
			s.put(mesh(what === 'blind' ? 'blind' : shut ? 'curtainShut' : 'curtain'), (u0 + u1) / 2, y0 - 0.06, front - (what === 'blind' ? 0.05 : 0.09), [(u1 - u0) * (what === 'blind' ? 1 : 0.96), y1 - y0 + (what === 'blind' ? 0.06 : 0.14), 1], Math.PI, tint(cloth), 0, 0);
		}
	});
	/** A lamp on the ceiling with its light; `kind` is the piece. */
	const ceiling = (kind: string, u: number, o: number, color: Vec3, radius: number, shadow = false, on = lit, tone: Rect = [1, 1, 1, 0]) => {
		s.hi(() => P(kind, u, o, kind === 'batten' ? Math.PI / 2 : 0, { y: height, glow: on ? (kind === 'batten' ? 3 : 2.4) : 0, tint: tone }));
		if (on) lamp(u, height - (kind === 'pendant' ? 0.75 : 0.25), o, color, radius, shadow);
	};
	/** The light that walls and ceiling send back: one soft lamp in the middle of the room. */
	const fill = (color: Vec3) => lamp(mid, height * 0.72, (front + back) / 2, color, 9.5);

	// ===== shops ===============================================================================================================
	const door = s.door;
	if (s.kind === 3) {
		auditScope('interior: bar');
		// The bar down the high side: the counter, the bottles behind it, stools before it; booths along the other wall.
		// (in a narrow shop the counter begins further back: the way in from the door stays clear)
		const start = wide < 4 ? -2.5 : -1.4, n = Math.max(2, Math.min(4, Math.floor(-back - 1 + start))), cu = x1 - 1.25;
		for (let i = 0; i < n; i++) {
			const o = start - i;
			P('barCounter', cu, o, -Math.PI / 2); P('backBar', x1 - 0.21, o, -Math.PI / 2);
			for (let k = 0; k < 3; k++) for (let j = 0; j < 6; j++) if (chance(0.9)) own(goods[0], x1 - 0.14, o - 0.42 + j * 0.165, random() * 6, { y: 1.333 + k * 0.36, tint: pick(labels), scale: [1, 1.15, 1] });
			own(stool, cu - 0.72, o + range(-0.08, 0.08), random() * 6, { tint: tint(pick([[0.4, 0.08, 0.06], [0.08, 0.08, 0.1]] as RGB[])) });
			if (chance(0.7)) P('glass', cu - 0.05, o + range(-0.3, 0.3), 0, { y: 1.096 });
			if (chance(0.4)) P('ashtray', cu - 0.1, o + range(-0.3, 0.3), 0, { y: 1.096 });
		}
		solid(cu - 0.34, x1, start + 0.5 - n, start + 0.5, 1.1, 'wood');
		P('beerTap', cu + 0.05, start + 0.2, -Math.PI / 2, { y: 1.096 });
		for (let i = 0; i < Math.min(3, n); i++) ceiling('pendant', cu - 0.1, start - i * ((n - 1) / Math.max(1, Math.min(3, n) - 1)), [2.2, 1.2, 0.5], 4.6, i === 0, true, tint([0.5, 0.3, 0.1]));
		fill([0.5, 0.26, 0.2]);
		lamp(x0 + 1.0, 2.5, -2.6, [1.5, 0.7, 0.4], 5.5);
		if (wide > 3.6) for (const o of [-1.6, -3.7]) {
			P('sofa', x0 + 0.45, o, Math.PI / 2, { tint: tint([0.3, 0.07, 0.07]) }); block(x0 + 0.45, o, 1.66, 0.84, 0.45, Math.PI / 2);
			if (wide > 4.3) { P('coffeeTable', x0 + 1.3, o, Math.PI / 2); block(x0 + 1.3, o, 0.5, 0.95, 0.4); thing(x0 + 1.3, o + 0.2, 0.398); P('ashtray', x0 + 1.3, o - 0.2, 0, { y: 0.398 }); }
		}
		s.sign(pick(atlas.of.neonH), 1, wide * 0.35, FLOOR + 2.3, 1.6, 0.6, 0.6);
		s.hi(() => { P('speaker', x0 + 0.001, -5.2, Math.PI / 2, { y: 2.6 }); P('clock', x0 + 0.001, -2.7, Math.PI / 2, { y: 2.3 }); });
		P('coatStand', x0 + 0.4, back + 0.4, 0);
		own(pick(plants), x1 - 0.5, back + 0.4, 0, { scale: [1.2, 1.5, 1.2] });
	} else if (s.kind === 4) {
		auditScope('interior: pachinko parlour');
		// Rows of machines back to back across the room, an aisle down the middle from the door.
		const art = atlas.of.billboard;
		let lamps = 0;
		for (const o of [-1.75, -4.25]) {
			for (const [facing, off] of [[0, 0.19], [Math.PI, -0.19]] as const) for (let u = x0 + 0.45; u < x1 - 0.3; u += 0.6) {
				if (Math.abs(u - door) < 0.75) continue;
				P('pachinko', u, o + off, facing, { tint: pick(art).rect, glow: 2.2 });
				own(stool, u, o + off + (facing ? -0.72 : 0.72), random() * 6, { tint: tint([0.5, 0.08, 0.08]), scale: [1, 0.85, 1] });
				if (chance(0.25)) P('crate', u + 0.3, o + off + (facing ? -0.6 : 0.6), range(-0.3, 0.3), { tint: tint(pick([[0.1, 0.2, 0.5], [0.5, 0.1, 0.1], [0.5, 0.42, 0.1]] as RGB[])) });
			}
			solid(x0, door - 0.75, o - 0.38, o + 0.38, 1.9); solid(door + 0.75, x1, o - 0.38, o + 0.38, 1.9);
			for (const u of [x0 + wide * 0.25, x0 + wide * 0.75]) if (lamps++ < 4) lamp(u, 2.5, o + (lamps % 2 ? 1.0 : -1.0), lamps % 2 ? [1.9, 0.5, 1.2] : [0.5, 1.4, 2.0], 5, lamps === 1);
		}
		fill([0.3, 0.2, 0.28]);
		s.hi(() => { for (const o of [-0.6, -3.0, -5.5]) P('batten', mid, o, Math.PI / 2, { y: height, glow: 3, scale: [Math.max(1, (wide - 0.6) / 1.25), 1, 1] }); P('speaker', x0 + 0.001, -3.0, Math.PI / 2, { y: 2.6 }); });
		P('shopCounter', Math.min(x1 - 1.0, door + 1.6), back + 0.5, 0, { tint: tint([0.4, 0.1, 0.12]) }); block(Math.min(x1 - 1.0, door + 1.6), back + 0.5, 1.64, 0.62, 1.0);
		if (wide > 4.6) gondola(x0 + 0.7, back + 0.23, 0, [2, 2, 5, 3]);
		s.sign(pick(atlas.of.neonH), 1, wide * 0.5, FLOOR + 2.55, 1.6, 0.6, 0.7);
	} else if (s.kind === 5) {
		auditScope('interior: coin laundry');
		const n = Math.floor((-back - 1.3) / 0.76);
		for (let i = 0; i < n; i++) P('washerStack', x1 - 0.37, -0.95 - i * 0.76, -Math.PI / 2, { tint: chance(0.3) ? [1, 0.6, 0.2, 0] : [0.2, 0.9, 0.5, 0] });
		solid(x1 - 0.76, x1, -0.55 - n * 0.76, -0.55, 1.95, 'metal');
		const m = Math.max(1, Math.min(4, Math.floor((wide - 1.6) / 0.66)));
		for (let i = 0; i < m; i++) { P('washer', x0 + 0.4 + i * 0.66, back + 0.32, 0); if (chance(0.5)) P('laundryBasket', x0 + 0.4 + i * 0.66, back + 0.95, random() * 6, { tint: tint(pick(CLOTH)) }); }
		solid(x0, x0 + 0.1 + m * 0.66, back, back + 0.62, 0.86, 'metal');
		if (wide > 3.6) { P('foldingTable', x0 + 0.45, -2.2, Math.PI / 2); block(x0 + 0.45, -2.2, 1.6, 0.7, 0.88, Math.PI / 2); }
		if (wide > 4.4) { P('bench', mid - 0.9, -3.2, Math.PI / 2); block(mid - 0.9, -3.2, 1.4, 0.4, 0.46, Math.PI / 2, 'wood'); own(goods[6], mid - 0.9, -3.0, 0.4, { y: 0.46, tint: pick(atlas.of.poster).rect }); }
		P('laundryBasket', x0 + 0.5, -3.6, 1, { tint: tint([0.2, 0.3, 0.5]) });
		P('bin', x0 + 0.35, -0.5, 0, { tint: tint([0.3, 0.32, 0.34]) });
		ceiling('batten', mid, -1.6, [1.7, 1.9, 1.9], 6.5, true, true); ceiling('batten', mid, -4.4, [1.7, 1.9, 1.9], 6.5, false, true);
		fill([0.4, 0.46, 0.46]);
		s.hi(() => P('clock', mid, back + 0.001, 0, { y: 2.4 }));
		for (let i = 0; i < 4; i++) own(goods[2], x0 + 0.3 + i * 0.14, back + 0.3, range(-0.2, 0.2), { y: 0.855, tint: pick(labels) });
	} else if (s.kind === 6) {
		auditScope('interior: pharmacy');
		const kinds = [2, 2, 0, 2, 5, 3];
		for (let o = -1.0; o > back + 1.9; o -= 1.0) { gondola(x0 + 0.21, o, Math.PI / 2, kinds); gondola(x1 - 0.21, o, -Math.PI / 2, kinds); }
		solid(x0, x0 + 0.44, back + 1.5, -0.5, 1.7); solid(x1 - 0.44, x1, back + 1.5, -0.5, 1.7);
		if (wide > 5.2) for (const u of door > mid ? [x0 + wide * 0.3] : [x0 + wide * 0.7]) { for (let o = -1.8; o > back + 2.4; o -= 1.0) { gondola(u - 0.21, o, -Math.PI / 2, kinds); gondola(u + 0.21, o, Math.PI / 2, kinds); } solid(u - 0.44, u + 0.44, back + 2.0, -1.3, 1.7); }
		for (let u = x0 + 0.7; u < x1 - 0.6; u += 1.0) gondola(u, back + 0.21, 0, [2, 2, 0]);
		solid(x0, x1, back, back + 0.44, 1.7);
		const cu = Math.max(x0 + 1.3, Math.min(x1 - 1.3, mid));
		P('shopCounter', cu, back + 1.25, 0, { tint: tint([0.55, 0.56, 0.54]) }); block(cu, back + 1.25, 1.64, 0.62, 1.0);
		P('scale', door + 1.0 < x1 - 0.6 ? door + 1.0 : door - 1.0, -0.5, Math.PI, {});
		s.hi(() => P('cross', mid, back + 0.001, 0, { y: 2.75, glow: 3 }));
		lamp(mid, 2.6, back + 0.6, [0.3, 1.4, 0.6], 3.5);
		ceiling('batten', mid, -1.6, [1.8, 1.9, 1.85], 6.5, true, true); ceiling('batten', mid, -4.2, [1.8, 1.9, 1.85], 6.5, false, true);
		fill([0.45, 0.47, 0.45]);
	} else if (s.kind === 7) {
		auditScope('interior: karaoke');
		// The lobby: reception across the room, the doors of the rooms along the back wall, sofas to wait on.
		const pink: Rect = [1, 0.3, 0.8, 0], n = Math.max(1, Math.min(3, Math.floor((wide - 1.8))));
		for (let i = 0; i < n; i++) { P('receptionDesk', x1 - 0.6 - i, -3.0, 0, { tint: pink, glow: 2.5 }); if (chance(0.7)) P('microphone', x1 - 0.6 - i, -3.1, random() * 6, { y: 0.8 }); }
		solid(x1 - 0.1 - n, x1, -3.5, -2.8, 1.15);
		P('monitor', x1 - 0.7, -3.3, Math.PI, { y: 0.76, tint: pick(atlas.of.screen).rect, glow: 1.2 });
		for (let u = x0 + 0.7, i = 0; u < x1 - 0.5; u += 1.25, i++) s.hi(() => P('doorNumber', u, back + 0.001, 0, { tint: tint(pick([[0.5, 0.2, 0.6], [0.2, 0.5, 0.6], [0.6, 0.4, 0.1]] as RGB[])), glow: 1.6 }));
		P('sofa', x0 + 0.45, -1.6, Math.PI / 2, { tint: tint([0.3, 0.1, 0.36]) }); block(x0 + 0.45, -1.6, 1.66, 0.84, 0.45, Math.PI / 2);
		if (wide > 4.2) { P('coffeeTable', x0 + 1.3, -1.6, Math.PI / 2); block(x0 + 1.3, -1.6, 0.5, 0.95, 0.4); P('microphone', x0 + 1.3, -1.4, 1, { y: 0.4 }); own(goods[6], x0 + 1.3, -1.8, 2, { y: 0.41, tint: pick(atlas.of.poster).rect, scale: [0.8, 0.8, 0.8] }); }
		s.hi(() => { P('mirrorBall', mid, -1.7, 0, { y: height }); P('speaker', x0 + 0.001, -4.4, Math.PI / 2, { y: 2.6 }); P('speaker', x1 - 0.001, -1.2, -Math.PI / 2, { y: 2.6 }); });
		lamp(mid - 1, 2.6, -1.2, [3.0, 0.7, 2.2], 6, true); lamp(mid + 1, 2.6, -2.2, [0.7, 2.0, 3.0], 6); lamp(mid, 2.4, back + 1.2, [2.6, 1.8, 0.7], 5.5);
		fill([0.55, 0.3, 0.65]);
		s.sign(pick(atlas.of.neonH), 0, 3.6, FLOOR + 2.3, 1.6, 0.6, 0.7);
		s.sign(pick(atlas.of.directory), 2, D - 1.4, FLOOR + 1.6, 0.5, 1.6, 0.5);
	} else if (s.kind === 8) {
		auditScope('interior: bookshop');
		for (let o = -0.75; o > back + 0.6; o -= 0.91) { P('bookshelf', x0 + 0.17, o, Math.PI / 2); if (o < -2.5) P('bookshelf', x1 - 0.17, o, -Math.PI / 2); }
		solid(x0, x0 + 0.33, back, -0.25, 1.8, 'wood'); solid(x1 - 0.33, x1, back, -2.95, 1.8, 'wood');
		for (let u = x0 + 0.85; u < x1 - 0.8; u += 0.91) P('bookshelf', u, back + 0.17, 0);
		solid(x0, x1, back, back + 0.33, 1.8, 'wood');
		P('shopCounter', x1 - 0.5, -1.6, -Math.PI / 2, { tint: tint([0.3, 0.2, 0.11]) }); block(x1 - 0.5, -1.6, 1.64, 0.62, 1.0, Math.PI / 2);
		own(stool, x1 - 0.25, -1.3, 0, { tint: tint([0.2, 0.3, 0.2]) });
		const tu = wide > 4.4 ? door - 0.0 : x0 + 1.25;
		for (const o of wide > 4.4 ? [-2.9, -4.7] : [-3.6]) { P('bookTable', tu, o, Math.PI / 2); block(tu, o, 1.4, 0.8, 0.8, Math.PI / 2, 'wood'); }
		P('stepLadder', x0 + 0.75, back + 1.0, 0.5);
		for (let i = 0; i < 3; i++) ceiling('pendant', mid, -1.2 - i * 1.9, [2.3, 1.8, 1.1], 5.5, i === 1, true, tint([0.2, 0.3, 0.22]));
		fill([0.4, 0.33, 0.22]);
	} else if (s.kind === 9) {
		auditScope('interior: florist');
		const bucket = (u: number, o: number, y = 0) => P('flowerBucket', u, o, random() * 6, { y, tint: tint(pick(PETALS)), scale: [1, range(0.85, 1.15), 1] });
		for (const o of wide > 3.4 ? [-1.3, -3.2] : [-2.0]) {
			P('flowerStand', x0 + 0.55, o, Math.PI / 2); block(x0 + 0.5, o, 1.5, 0.95, 0.8, Math.PI / 2, 'wood');
			for (let k = 0; k < 3; k++) for (let i = 0; i < 4; i++) bucket(x0 + 0.85 - k * 0.3, o - 0.55 + i * 0.36, 0.212 + k * 0.28);
		}
		for (let i = 0; i < 5; i++) bucket(x0 + 1.5 + (i % 2) * 0.3, -0.45 - i * 0.33);
		for (let i = 0; i < 6; i++) own(pick(plants), x1 - 0.4 - (i % 2) * 0.45, -0.5 - i * 0.42, random() * 6, { scale: [range(0.8, 1.4), range(0.9, 1.6), range(0.8, 1.4)] });
		solid(x1 - 1.0, x1, -3.0, -0.25, 0.5);
		// A cold case along the back wall: buckets behind glass, a tube over them.
		for (let u = x0 + 0.7; u < x1 - 1.9; u += 1.0) { P('gondola', u, back + 0.21, 0); for (let k = 0; k < 2; k++) for (let i = 0; i < 3; i++) bucket(u - 0.3 + i * 0.3, back + 0.3, 0.411 + k * 0.66); s.glass(u, FLOOR + 0.95, back + 0.45, 0.98, 1.7, 0, true); }
		solid(x0, x1 - 1.9, back, back + 0.46, 1.7);
		lamp(x0 + 1.2, 1.6, back + 0.8, [0.5, 0.7, 0.9], 3);
		P('shopCounter', x1 - 0.95, back + 0.9, 0, { tint: tint([0.3, 0.36, 0.3]) }); block(x1 - 0.95, back + 0.9, 1.64, 0.62, 1.0);
		P('paperRoll', x1 - 0.7, back + 0.9, 0, { y: 0.95 });
		P('wateringCan', x0 + 1.6, -4.4, 2.2);
		s.hi(() => { for (let i = 0; i < 4; i++) P('hangingBasket', x0 + wide * (0.3 + 0.4 * (i % 2)), -1.0 - i * 1.1, random() * 6, { y: height }); });
		ceiling('batten', mid, -1.7, [1.8, 1.9, 1.7], 6.5, true, true); ceiling('batten', mid, -4.3, [1.8, 1.9, 1.7], 6.5, false, true);
		fill([0.42, 0.46, 0.4]);
	} else if (s.kind === 10) {
		auditScope('interior: coffee shop');
		const start = wide < 4 ? -2.7 : -2.0, n = Math.max(2, Math.min(4, Math.floor(-back - 0.6 + start))), cu = x1 - 1.2;
		for (let i = 0; i < n; i++) {
			const o = start - i;
			P('barCounter', cu, o, -Math.PI / 2); P('backBar', x1 - 0.21, o, -Math.PI / 2);
			for (let k = 0; k < 2; k++) for (let j = 0; j < 5; j++) P('mug', x1 - 0.14, o - 0.4 + j * 0.2, random() * 6, { y: 1.333 + k * 0.36, tint: tint([0.56, 0.54, 0.5]) });
			own(stool, cu - 0.72, o, random() * 6, { tint: tint([0.3, 0.14, 0.08]) });
			if (chance(0.6)) P('mug', cu - 0.08, o + range(-0.3, 0.3), random() * 6, { y: 1.096, tint: tint([0.56, 0.54, 0.5]) });
		}
		solid(cu - 0.34, x1, start + 0.5 - n, start + 0.5, 1.1, 'wood');
		P('espresso', x1 - 0.32, start, -Math.PI / 2, { y: 0.99 });
		P('cakeCase', cu, start - (n - 1), -Math.PI / 2, { y: 1.096 });
		for (const [du, turn, w2] of [[0.21, -Math.PI / 2, 0.9], [-0.21, Math.PI / 2, 0.9]] as const) s.glass(X(cu + du), FLOOR + 1.32, start - (n - 1), w2, 0.4, R(turn));
		for (let o = -1.2, i = 0; o > back + 0.9 && wide > 3.5; o -= 1.7, i++) {
			P('cafeTable', x0 + 0.75, o, 0, { tint: tint([0.3, 0.18, 0.1]) }); block(x0 + 0.75, o, 0.7, 0.7, 0.74);
			P('chair', x0 + 0.75, o + 0.6, Math.PI + range(-0.3, 0.3), { tint: tint([0.4, 0.1, 0.08]) }); P('chair', x0 + 0.75, o - 0.6, range(-0.3, 0.3), { tint: tint([0.4, 0.1, 0.08]) });
			for (let k = 0; k < 2; k++) if (chance(0.7)) P('mug', x0 + 0.75 + range(-0.15, 0.15), o + range(-0.15, 0.15), random() * 6, { y: 0.737, tint: tint([0.56, 0.54, 0.5]) });
		}
		for (let i = 0; i < 3; i++) ceiling('pendant', i === 0 ? x0 + 0.75 : cu - 0.1, i === 0 ? -1.2 : start - (i - 1) * 1.6, [2.3, 1.6, 0.9], 5, i === 1, true, tint([0.4, 0.3, 0.12]));
		fill([0.75, 0.55, 0.32]);
		ceiling('pendant', x0 + 0.75, -4.6, [2.3, 1.6, 0.9], 5.5, false, true, tint([0.4, 0.3, 0.12]));
		P('coatStand', x0 + 0.4, back + 0.4, 0);
		s.hi(() => P('clock', x0 + 0.001, -3.4, Math.PI / 2, { y: 2.2 }));
		own(pick(plants), x1 - 0.5, -0.6, 0, { scale: [1.1, 1.4, 1.1] });
	}
	if (s.level === 0) {
		// Over the door, inside: the lamp whose light falls through it onto the pavement.
		const tone = KINDS[s.kind]!.tone;
		lamp(door, 2.35, -0.35, tone === 1 ? [2.2, 1.3, 0.6] : tone === 2 ? [1.8, 0.7, 2.2] : [2.2, 2.4, 2.5], 6.5);
		entrance(s);
	}
	auditScope('');
}

/** A shop's doorway on a wet night: a sodden mat inside the door, a stand of dripping umbrellas beside it. */
function entrance(s: Site): void {
	const side = s.kind === 0 ? 1.15 : s.kind === 1 ? -1.25 : 1.2;
	s.put(pieceMesh(s, 'umbrellaStand'), s.door + side, s.FLOOR, -0.42, [1, 1, 1], 0.3, [1, 1, 1, 0], 0, 0);
	if (s.kind > 0) s.put(pieceMesh(s, 'doorMat'), s.door, s.FLOOR, -0.6, [1, 1, 1], 0, [1, 1, 1, 0], 0, 0);
}

/** The mesh of a piece of furniture (built the first time it is asked for). */
export function pieceMesh(s: { mesh: ShopSite['mesh'] }, name: string): number {
	const piece = FURNITURE[name] ?? FITTINGS[name];
	if (!piece) throw new Error(`no such furniture: ${name}`);
	return s.mesh(`f:${name}`, (coarse) => scoped(`furniture: ${name}`, coarse, () => { const b = new MeshBuilder(); b.fine = !coarse; piece.make(b, coarse); return b.build(); }), piece.lod, piece.min);
}
