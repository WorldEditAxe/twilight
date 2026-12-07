// What is inside the three shops the street began with: the convenience store, the ramen bar and the arcade (every
// other room of the street is furnished by scene/units.ts). Nothing here is a picture of goods: every bottle, can, box, bag,
// rice ball, cup of noodles and magazine on the shelves is a small mesh, placed by the hundred (instancing), each kind
// built once fine and once coarse (the coarse one is drawn from across the street; from further away they are too
// small to draw at all, so the shops cost nothing until one is near). Their labels are drawn into the sign atlas.
//
// Coordinates are the shop's own: u along the front wall (0 to W), y up, o out of the front (negative: into the room).

import { M, MeshBuilder, rng } from './mesh';
import * as props from './props';
import type { Sign, SignAtlas } from './signs';
import type { Vec3 } from './timeline';
import type { Surface } from './physics';

type Rect = [number, number, number, number];

/** What the shop's builder gives the furnisher. */
export interface ShopSite {
	kind: number;
	/** The shop's own mesh (shelving, counters: everything that exists once), drawn in the wall's frame. */
	b: MeshBuilder;
	W: number;
	D: number;
	FLOOR: number;
	CEIL: number;
	door: number;
	atlas: SignAtlas;
	random: () => number;
	/** Places an instance: mesh, where (u, y, o), scale, turn about y, atlas rectangle or tint, emission, w, and its seed (drawn from the street's generator if not given). */
	put: (mesh: number, u: number, y: number, o: number, scale: Vec3, turn: number, a: Rect, glow?: number, extra?: number, seed?: number) => void;
	/** A pane of glass (drawn after everything solid, see shaders/glass.frag): centre, width, height, turn. */
	glass: (u: number, y: number, o: number, width: number, height: number, turn: number, cold?: boolean) => void;
	/** A lamp of the shop's own (`shadow`: a main fitting, whose light casts shadows). */
	lamp: (u: number, y: number, o: number, color: Vec3, radius: number, shadow?: boolean) => void;
	mesh: (name: string, make: (coarse: boolean) => ReturnType<MeshBuilder['build']>, lodDistance?: number, minSize?: number) => number;
	/** A lit sign flat on a wall facing into the room from the side `side` (0: the u = 0 wall, 1: the back, 2: the far wall). */
	sign: (s: Sign, side: number, along: number, y: number, width: number, height: number, gain: number) => void;
	solid: (u0: number, u1: number, o0: number, o1: number, y1: number, surface?: Surface) => void;
	steam: (u: number, y: number, o: number) => void;
}

const STEEL: [number, number, number] = [0.62, 0.63, 0.64], WHITE: [number, number, number] = [0.8, 0.8, 0.78];

export function furnish(s: ShopSite): void {
	const { b, W, D, FLOOR, CEIL, atlas, random } = s;
	const pick = <T>(list: readonly T[]): T => list[Math.floor(random() * list.length)];
	// (what was added later draws on a generator of its own: the street built after the shops stays as it was)
	const later = rng(7919 + s.kind * 101), pickLater = <T>(list: readonly T[]): T => list[Math.floor(later() * list.length)];
	const labels = atlas.of.label.map((l) => l.rect);
	const goods = [0, 1, 2, 3, 4, 5, 6].map((k) => s.mesh(`goods${k}`, (c) => props.product(k, c), 6, 0.012));
	// (packets in the cigarette cabinet: small, but in a wall of them, seen from across the shop)
	const packets = s.mesh('packets', (c) => props.product(2, c), 6, 0.005);
	/** A row of goods along u on a shelf at height y, depth o: one kind per stretch, as a shop faces its shelves. */
	const stock = (u0: number, u1: number, y: number, o: number, facing: number, kinds: number[], deep = 1, mixed = false) => {
		for (let u = u0; u < u1 - 0.05; ) {
			let kind = pick(kinds);
			const label = pick(labels), width = [0.075, 0.07, 0.13, 0.17, 0.1, 0.11, 0.24][kind], run = 2 + Math.floor(random() * 4);
			// (a mixed shelf: some of its boxes are bags of crisps instead, in the same width)
			if (mixed && kind === 2 && later() < 0.5) kind = 3;
			for (let i = 0; i < run && u < u1 - width; i++, u += width + 0.012) {
				for (let d = 0; d < deep; d++) s.put(goods[kind], u + width / 2, y, o - facing * d * (width + 0.01) * 0.9, [1, 1, 1], (facing > 0 ? 0 : Math.PI) + (random() - 0.5) * 0.12, label);
			}
			u += 0.03;
		}
	};
	// -- what every shop has: a ceiling that is not a flat colour ----------------------------------------------------------
	const ceilingGrid = (tone: [number, number, number], lit: [number, number, number], every: number) => {
		b.mat([0.55, 0.55, 0.53], 0.5, 0.6);
		for (let u = 0.2; u <= W - 0.2; u += 0.6) b.bev(u, CEIL - 0.012, -D / 2, 0.025, 0.024, D);
		for (let o = -0.6; o > -D; o -= 0.6) b.bev(W / 2, CEIL - 0.012, o, W - 0.4, 0.024, 0.025);
		let n = 0;
		for (let u = 0.5; u < W - 0.3; u += 0.6) for (let o = -0.3; o > -D; o -= 0.6) {
			if (n++ % every === 2) {
				// A light fitting in the grid: a frame, and the diffuser glowing.
				b.mat(lit, 0.3, 0, M.EMISSIVE).box(u, CEIL - 0.02, o, 0.5, 0.01, 0.5, '-y');
				b.mat(WHITE, 0.4, 0.5).bev(u, CEIL - 0.022, o, 0.56, 0.012, 0.03).bev(u, CEIL - 0.022, o + 0.26, 0.56, 0.012, 0.03).bev(u, CEIL - 0.022, o - 0.26, 0.56, 0.012, 0.03);
			}
		}
		void tone;
	};

	if (s.kind === 0) {
		// ===== the convenience store ===========================================================================================
		ceilingGrid(WHITE, [1, 1, 0.96], 4);
		for (let u = 1.1; u < W; u += 2.4) for (const o of [-1.5, -3.9, -5.7]) s.lamp(u, 2.75, o, [1.25, 1.3, 1.36], 5.2, o === -3.9);
		s.lamp(s.door, 2.3, 0.5, [2.6, 2.75, 2.9], 7.5);
		const talker = s.mesh('talker', () => new MeshBuilder().mat([1, 1, 1], 0.4, 0, M.POSTER).box(0, 0, 0, 1, 1, 0.02, '+z-z').build(), 5, 0.01);
		// Two gondolas: a steel spine, five shelves a side with a lip and a price rail, end caps.
		const g0 = W * 0.34, g1 = W - 1.0;
		for (const o of [-2.35, -4.15]) {
			b.mat(WHITE, 0.4, 0.3).rbox((g0 + g1) / 2, FLOOR + 0.08, o, g1 - g0 + 0.06, 0.16, 0.86, 0.015);
			b.mat([0.8, 0.8, 0.78], 0.5, 0, M.PAINTED).bev((g0 + g1) / 2, FLOOR + 0.85, o, g1 - g0, 1.55, 0.03);           // (enamelled steel)
			for (let u = g0; u <= g1 + 0.01; u += (g1 - g0) / 3) b.mat(STEEL, 0.35, 0.9).bev(u, FLOOR + 0.85, o, 0.035, 1.6, 0.06);
			for (const face of [1, -1]) for (let k = 0; k < 5; k++) {
				const y = FLOOR + 0.18 + k * 0.31, depth = 0.4 - k * 0.035;
				b.mat(WHITE, 0.35, 0.4).bev((g0 + g1) / 2, y, o + face * (0.015 + depth / 2), g1 - g0, 0.02, depth);
				b.mat([0.85, 0.75, 0.1], 0.4).bev((g0 + g1) / 2, y - 0.005, o + face * (0.02 + depth), g1 - g0, 0.035, 0.006);
				stock(g0 + 0.03, g1 - 0.03, y + 0.011, o + face * (depth - 0.06), face, k === 0 ? [0, 0, 5] : k === 4 ? [2, 5, 1, 0, 2] : [0, 1, 2, 2, 3, 5], k < 2 ? 2 : 1, k === 4);
				// Shelf talkers: a small card on a clear arm, standing out of the price rail into the aisle (8 x 6 cm).
				if (k > 0) for (let u = g0 + 0.3 + later() * 0.5; u < g1 - 0.2; u += 0.7 + later() * 0.9) {
					if (later() < 0.45) continue;
					const out = o + face * (0.02 + depth + 0.055);
					s.put(talker, u, y - 0.03, out, [0.075, 0.058, 1], face > 0 ? Math.PI / 2 : -Math.PI / 2, pickLater(labels), 0.05, 0, later());
					b.mat([0.85, 0.9, 0.9], 0.1, 0, M.GLASS).bev(u, y - 0.004, o + face * (0.02 + depth + 0.012), 0.004, 0.012, 0.024);
				}
			}
			// The end cap towards the door: a promotion, on real shelves.
			b.mat(WHITE, 0.35, 0.4);
			for (let k = 0; k < 4; k++) { b.bev(g0 - 0.2, FLOOR + 0.3 + k * 0.33, o, 0.36, 0.02, 0.8); stock(g0 - 0.36, g0 - 0.04, FLOOR + 0.311 + k * 0.33, o, 1, [5, 2], 1); }
			s.solid(g0 - 0.4, g1 + 0.05, o - 0.45, o + 0.45, 1.75);
		}
		// Aisle signs hanging from the ceiling.
		for (const [u, o] of [[W * 0.6, -1.45], [W * 0.6, -3.25], [W * 0.6, -5.0]]) {
			const plate = pick(atlas.of.plate);
			s.put(s.mesh('aisle', () => props.panel(M.POSTER, true), 0, 0.01), u, CEIL - 0.42, o, [0.9, 0.3, 0.03], 0, plate.rect, 0.25);
			b.mat(STEEL, 0.4, 0.8).bev(u - 0.35, CEIL - 0.14, o - 0.015, 0.008, 0.28, 0.008).bev(u + 0.35, CEIL - 0.14, o - 0.015, 0.008, 0.28, 0.008);
		}
		// The wall of fridges: carcass, lit shelves of drinks, a glass door with a handle on each bay.
		const f0 = 0.5, f1 = W - 0.5, bay = (f1 - f0) / Math.round((f1 - f0) / 0.75);
		b.mat([0.72, 0.74, 0.76], 0.35, 0.2).bev((f0 + f1) / 2, FLOOR + 1.12, -D + 0.04, f1 - f0, 2.24, 0.08);
		b.mat([0.62, 0.64, 0.66], 0.4, 0.3).bev((f0 + f1) / 2, FLOOR + 2.22, -D + 0.33, f1 - f0, 0.2, 0.66);
		b.mat([0.16, 0.17, 0.19], 0.4, 0.5).bev((f0 + f1) / 2, FLOOR + 0.07, -D + 0.33, f1 - f0, 0.14, 0.66);
		b.mat([0.1, 0.4, 0.9], 0.3, 0, M.EMISSIVE).box((f0 + f1) / 2, FLOOR + 2.22, -D + 0.665, f1 - f0, 0.12, 0.004, '+z');
		for (let u = f0; u <= f1 + 0.01; u += bay) b.mat(STEEL, 0.3, 0.9).bev(u, FLOOR + 1.13, -D + 0.62, 0.05, 2.0, 0.08);
		for (let u = f0; u < f1 - 0.1; u += bay) {
			b.mat([0.95, 0.98, 1], 0.3, 0, M.EMISSIVE).bev(u + 0.04, FLOOR + 1.13, -D + 0.56, 0.012, 1.9, 0.012);            // the door's light strip
			for (let k = 0; k < 5; k++) {
				const y = FLOOR + 0.2 + k * 0.38;
				b.mat([0.82, 0.83, 0.84], 0.5, 0.2).bev(u + bay / 2, y, -D + 0.33, bay - 0.07, 0.012, 0.5);
				b.mat([0.9, 0.9, 0.88], 0.4).bev(u + bay / 2, y - 0.02, -D + 0.585, bay - 0.07, 0.04, 0.006);              // the price strip
				stock(u + 0.06, u + bay - 0.05, y + 0.007, -D + 0.5, 1, k > 2 ? [1, 1, 0] : [0], 3);
			}
			s.glass(u + bay / 2, FLOOR + 1.13, -D + 0.655, bay - 0.06, 1.96, 0, true);
			b.mat(STEEL, 0.25, 0.9).bev(u + bay - 0.09, FLOOR + 1.1, -D + 0.68, 0.02, 0.5, 0.03);
			s.lamp(u + bay / 2, 1.3, -D + 0.8, [0.35, 0.42, 0.5], 2.2);
			// (and inside: the tube behind the door's frame lights the shelves from the front)
			s.lamp(u + bay / 2, 1.25, -D + 0.5, [0.55, 0.62, 0.7], 1.3);
		}
		s.solid(f0 - 0.1, f1 + 0.1, -D, -D + 0.68, 2.3);
		// The counter: laminate top, a register with its screen, the coffee machine, a hot case of fried things.
		const c0 = 0.35, c1 = 2.75, co = -1.25;
		b.mat([0.86, 0.86, 0.84], 0.3).rbox((c0 + c1) / 2, FLOOR + 0.47, co, c1 - c0, 0.94, 0.62, 0.02);
		b.mat([0.1, 0.42, 0.22], 0.4).box((c0 + c1) / 2, FLOOR + 0.3, co + 0.312, c1 - c0, 0.22, 0.004, '+z');
		b.mat([0.18, 0.18, 0.2], 0.35, 0.3).rbox(c0 + 0.5, FLOOR + 1.02, co, 0.34, 0.14, 0.36, 0.02).rbox(c0 + 0.5, FLOOR + 1.22, co - 0.08, 0.3, 0.24, 0.03, 0.01);
		b.mat([0.3, 0.9, 1], 0.2, 0, M.EMISSIVE).box(c0 + 0.5, FLOOR + 1.22, co - 0.062, 0.26, 0.2, 0.002, '+z');
		b.mat([0.1, 0.1, 0.11], 0.3, 0.5).rbox(c0 + 1.25, FLOOR + 1.24, co - 0.05, 0.36, 0.6, 0.42, 0.03);
		b.mat(STEEL, 0.2, 0.9).bev(c0 + 1.25, FLOOR + 1.02, co + 0.13, 0.3, 0.03, 0.14).cyl(c0 + 1.18, FLOOR + 1.06, FLOOR + 1.16, co + 0.14, 0.012, 0.012, 6).cyl(c0 + 1.32, FLOOR + 1.06, FLOOR + 1.16, co + 0.14, 0.012, 0.012, 6);
		b.mat([0.2, 1, 0.5], 0.3, 0, M.EMISSIVE).box(c0 + 1.25, FLOOR + 1.42, co + 0.163, 0.2, 0.07, 0.002, '+z');
		for (let i = 0; i < 4; i++) s.put(goods[5], c0 + 1.62 + (i % 2) * 0.09, FLOOR + 0.94, co + 0.1 - Math.floor(i / 2) * 0.1, [0.75, 0.6, 0.75], random() * 6, pick(labels));
		// The hot case: glass, a warm lamp, trays.
		b.mat(STEEL, 0.3, 0.9).bev(c1 - 0.42, FLOOR + 0.97, co, 0.62, 0.05, 0.44).bev(c1 - 0.42, FLOOR + 1.43, co, 0.62, 0.04, 0.44);
		for (const [du, dz] of [[-0.3, -0.21], [0.3, -0.21], [-0.3, 0.21], [0.3, 0.21]]) b.bev(c1 - 0.42 + du, FLOOR + 1.2, co + dz, 0.02, 0.44, 0.02);
		b.mat([1, 0.6, 0.25], 0.3, 0, M.EMISSIVE).box(c1 - 0.42, FLOOR + 1.405, co, 0.5, 0.008, 0.3, '-y');
		for (let k = 0; k < 2; k++) { b.mat(STEEL, 0.3, 0.9).bev(c1 - 0.42, FLOOR + 1.03 + k * 0.17, co, 0.56, 0.01, 0.36); for (let i = 0; i < 5; i++) b.mat([0.62, 0.36, 0.12], 0.7).blob(c1 - 0.64 + i * 0.11, FLOOR + 1.065 + k * 0.17, co + (i % 2) * 0.1 - 0.05, 0.045, 0.028, 0.035, 8); }
		s.glass(c1 - 0.42, FLOOR + 1.2, co + 0.215, 0.58, 0.42, 0);
		s.lamp(c1 - 0.42, 1.35, co + 0.5, [1.2, 0.6, 0.25], 2.2);
		s.solid(c0, c1, co - 0.33, co + 0.33, 1.05);
		// Cigarettes and small things on the wall behind the counter.
		// (a cabinet of shallow shelves, packed tight with packets face out, each row with its price strip)
		b.mat([0.12, 0.12, 0.13], 0.45, 0.2).bev(0.24, FLOOR + 1.75, -1.3, 0.08, 1.06, 1.94);
		b.mat([0.85, 0.85, 0.83], 0.35, 0.3).bev(0.29, FLOOR + 2.29, -1.3, 0.12, 0.03, 1.98).bev(0.29, FLOOR + 1.21, -1.3, 0.12, 0.03, 1.98)
			.bev(0.29, FLOOR + 1.75, -0.32, 0.12, 1.1, 0.02).bev(0.29, FLOOR + 1.75, -2.28, 0.12, 1.1, 0.02);
		for (let k = 0; k < 5; k++) {
			const y = FLOOR + 1.24 + k * 0.205;
			b.mat([0.85, 0.85, 0.83], 0.35, 0.3).bev(0.29, y - 0.006, -1.3, 0.1, 0.012, 1.94);
			b.mat([0.92, 0.92, 0.9], 0.4).bev(0.343, y - 0.004, -1.3, 0.004, 0.022, 1.94);
			for (let i = 0; i < 25; i++) s.put(packets, 0.3, y, -0.385 - i * 0.0765, [0.55, 0.58, 0.5], Math.PI / 2, k < 4 && i < 12 ? pick(labels) : pickLater(labels), 0, 0, k < 4 && i < 12 ? undefined : later());
		}
		// Magazines in a rack under the window; a standee by the door; a mat; a bin.
		const m0 = s.door + 1.2, m1 = W - 0.5;
		b.mat([0.22, 0.22, 0.24], 0.5, 0.5).bev((m0 + m1) / 2, FLOOR + 0.4, -0.5, m1 - m0, 0.8, 0.28);
		for (let k = 0; k < 3; k++) {
			b.push().translate((m0 + m1) / 2, FLOOR + 0.5 + k * 0.32, -0.62 - k * 0.02).rotX(0.32).mat([0.3, 0.3, 0.32], 0.5, 0.5).bev(0, 0, 0, m1 - m0, 0.02, 0.24).pop();
			for (let u = m0 + 0.14; u < m1 - 0.1; u += 0.26) s.put(goods[6], u, FLOOR + 0.6 + k * 0.32, -0.68 - k * 0.02, [1, 1, 1], Math.PI + (random() - 0.5) * 0.1, pick(atlas.of.poster).rect);
		}
		s.solid(m0, m1, -0.75, -0.3, 1.4);
		const promo = pick(atlas.of.poster);
		s.put(s.mesh('aisle', () => props.panel(M.POSTER, true), 0, 0.01), s.door - 1.25, FLOOR + 0.85, -0.7, [0.6, 1.5, 0.03], 0.5, promo.rect, 0.2);
		b.mat([0.1, 0.25, 0.14], 0.9, 0, M.FABRIC).box(s.door, FLOOR + 0.006, -0.55, 1.5, 0.012, 0.8, '+y');
		b.mat([0.3, 0.3, 0.32], 0.4, 0.4).rbox(s.door - 1.25, FLOOR + 0.35, -0.25, 0.34, 0.7, 0.3, 0.03);
	} else if (s.kind === 1) {
		// ===== the ramen bar ==================================================================================================
		const cu0 = 0.9, cu1 = W - 1.5, co = -2.9;
		// The counter: a thick top worn pale at the edge, a tiled front, a foot rail.
		b.mat([0.36, 0.2, 0.1], 0.3, 0, M.WOOD).rbox((cu0 + cu1) / 2, FLOOR + 1.0, co, cu1 - cu0, 0.08, 0.62, 0.015);
		b.mat([0.5, 0.33, 0.18], 0.4, 0, M.WOOD).bev((cu0 + cu1) / 2, FLOOR + 1.0, co + 0.3, cu1 - cu0, 0.07, 0.03);
		b.mat([0.16, 0.2, 0.22], 0.2, 0, M.TILE).bev((cu0 + cu1) / 2, FLOOR + 0.48, co + 0.18, cu1 - cu0, 0.96, 0.06);
		b.mat([0.6, 0.5, 0.25], 0.25, 0.9).tube([[cu0, FLOOR + 0.2, co + 0.36], [cu1, FLOOR + 0.2, co + 0.36]], 0.018, 8);
		b.mat([0.36, 0.2, 0.1], 0.35, 0, M.WOOD).bev((cu0 + cu1) / 2, FLOOR + 1.22, co - 0.26, cu1 - cu0, 0.04, 0.16);       // the pass shelf
		s.solid(cu0, cu1, co - 0.3, co + 0.3, 1.05);
		const stool = s.mesh('barStool', (c) => props.barStool(c), 8, 0.01);
		for (let u = cu0 + 0.45; u < cu1 - 0.2; u += 0.72) {
			s.put(stool, u, FLOOR, co + 0.68, [1, 1, 1], random() * 6, [pick([0.5, 0.12, 0.6]), pick([0.08, 0.1, 0.3]), 0.08, 0]);
			// A place setting: a bowl (some full, steaming), chopsticks across it, a glass of water.
			b.mat([0.9, 0.88, 0.82], 0.15, 0, M.CERAMIC).lathe(u, co + 0.05, [[0.045, FLOOR + 1.045], [0.07, FLOOR + 1.05], [0.105, FLOOR + 1.1], [0.11, FLOOR + 1.125], [0.1, FLOOR + 1.12], [0.065, FLOOR + 1.075], [0.0, FLOOR + 1.065]], 14);
			if (random() < 0.6) { b.mat([0.5, 0.3, 0.12], 0.15).cyl(u, FLOOR + 1.1, FLOOR + 1.108, co + 0.05, 0.095, 0.095, 12); b.mat([0.85, 0.8, 0.6], 0.5).blob(u + 0.02, FLOOR + 1.112, co + 0.04, 0.05, 0.012, 0.04, 8); s.steam(u, FLOOR + 1.12, co + 0.05); }
			b.mat([0.5, 0.32, 0.16], 0.5, 0, M.WOOD).tube([[u - 0.1, FLOOR + 1.128, co + 0.09], [u + 0.11, FLOOR + 1.13, co + 0.0]], 0.004, 4).tube([[u - 0.1, FLOOR + 1.128, co + 0.105], [u + 0.11, FLOOR + 1.13, co + 0.02]], 0.004, 4);
			b.mat([0.8, 0.9, 0.95], 0.05, 0, M.GLASS).cyl(u + 0.2, FLOOR + 1.04, FLOOR + 1.14, co + 0.12, 0.03, 0.035, 10);
		}
		// Condiment trays every other seat: bottles, a pot of chopsticks, a napkin box.
		for (let u = cu0 + 0.8; u < cu1 - 0.3; u += 1.44) {
			b.mat([0.12, 0.1, 0.09], 0.3).rbox(u, FLOOR + 1.05, co - 0.14, 0.3, 0.02, 0.14, 0.005);
			b.mat([0.25, 0.08, 0.03], 0.1, 0, M.GLASS).lathe(u - 0.09, co - 0.14, [[0.022, FLOOR + 1.06], [0.024, FLOOR + 1.14], [0.01, FLOOR + 1.18], [0.012, FLOOR + 1.2]], 8);
			b.mat([0.7, 0.1, 0.06], 0.3).lathe(u - 0.03, co - 0.14, [[0.02, FLOOR + 1.06], [0.02, FLOOR + 1.12], [0.008, FLOOR + 1.15]], 8);
			b.mat([0.15, 0.13, 0.12], 0.4).cyl(u + 0.05, FLOOR + 1.06, FLOOR + 1.16, co - 0.14, 0.03, 0.034, 10, false);
			for (let i = 0; i < 7; i++) b.mat([0.55, 0.38, 0.2], 0.5, 0, M.WOOD).tube([[u + 0.05 + (random() - 0.5) * 0.03, FLOOR + 1.07, co - 0.14 + (random() - 0.5) * 0.03], [u + 0.05 + (random() - 0.5) * 0.06, FLOOR + 1.26, co - 0.14 + (random() - 0.5) * 0.06]], 0.0035, 4);
			b.mat(STEEL, 0.3, 0.9).rbox(u + 0.115, FLOOR + 1.1, co - 0.14, 0.05, 0.08, 0.1, 0.006);
		}
		// The kitchen: steel benches, a range with stock pots, a noodle boiler with baskets, a hood, a tiled wall, shelves.
		b.mat([0.82, 0.84, 0.8], 0.15, 0, M.TILE).box(W / 2, FLOOR + 1.6, -D + 0.012, W - 0.4, 1.5, 0.02, '+z');
		b.mat(STEEL, 0.28, 0.95).rbox((cu0 + cu1) / 2, FLOOR + 0.45, -D + 0.42, cu1 - cu0 + 0.6, 0.9, 0.78, 0.015);
		b.mat([0.5, 0.51, 0.52], 0.4, 0.9).bev((cu0 + cu1) / 2, FLOOR + 0.2, -D + 0.82, cu1 - cu0 + 0.56, 0.03, 0.02);
		s.solid(cu0 - 0.3, cu1 + 0.3, -D, -D + 0.82, 0.92);
		for (let i = 0; i < 3; i++) {
			const u = cu0 + 0.7 + i * 0.85;
			b.mat([0.08, 0.08, 0.08], 0.6, 0.5).torus(u, FLOOR + 0.91, -D + 0.42, 0.17, 0.014, 14, 5);
			b.mat([1, 0.45, 0.1], 0.4, 0, M.EMISSIVE).torus(u, FLOOR + 0.905, -D + 0.42, 0.1, 0.008, 12, 4);
			b.mat([0.66, 0.67, 0.68], 0.25, 0.95).lathe(u, -D + 0.42, [[0.22, FLOOR + 0.93], [0.24, FLOOR + 0.95], [0.24, FLOOR + 1.38], [0.25, FLOOR + 1.4], [0.225, FLOOR + 1.4], [0.22, FLOOR + 0.98], [0.0, FLOOR + 0.97]], 18);
			b.mat([0.45, 0.33, 0.16], 0.3).cyl(u, FLOOR + 1.3, FLOOR + 1.31, -D + 0.42, 0.22, 0.22, 16);
			b.mat(STEEL, 0.3, 0.9).tube([[u - 0.25, FLOOR + 1.34, -D + 0.42], [u - 0.31, FLOOR + 1.36, -D + 0.42]], 0.012, 5, true).tube([[u + 0.25, FLOOR + 1.34, -D + 0.42], [u + 0.31, FLOOR + 1.36, -D + 0.42]], 0.012, 5, true);
			s.steam(u, FLOOR + 1.35, -D + 0.42);
		}
		// The noodle boiler: a tank with six baskets hanging in it.
		const nb = cu1 - 0.55;
		b.mat(STEEL, 0.25, 0.95).rbox(nb, FLOOR + 1.0, -D + 0.42, 0.7, 0.2, 0.55, 0.015);
		b.mat([0.5, 0.42, 0.25], 0.1).box(nb, FLOOR + 1.085, -D + 0.42, 0.62, 0.004, 0.47, '+y');
		for (let i = 0; i < 6; i++) {
			const u = nb - 0.2 + (i % 3) * 0.2, o = -D + 0.3 + Math.floor(i / 3) * 0.22;
			b.mat(STEEL, 0.3, 0.9).lathe(u, o, [[0.03, FLOOR + 1.0], [0.065, FLOOR + 1.12]], 10).tube([[u, FLOOR + 1.12, o + 0.065], [u, FLOOR + 1.2, o + 0.2]], 0.005, 4);
		}
		s.steam(nb, FLOOR + 1.15, -D + 0.42);
		b.mat(STEEL, 0.35, 0.9).bev((cu0 + cu1) / 2, 2.62, -D + 0.5, cu1 - cu0 + 0.4, 0.36, 0.9).bev((cu0 + cu1) / 2, 2.9, -D + 0.3, 0.5, 0.3, 0.4);
		b.mat([1, 0.85, 0.6], 0.3, 0, M.EMISSIVE).box((cu0 + cu1) / 2, 2.435, -D + 0.5, cu1 - cu0, 0.008, 0.08, '-y');
		s.lamp((cu0 + cu1) / 2 - 1.2, 2.2, -D + 0.7, [1.9, 1.25, 0.65], 4.2, true); s.lamp((cu0 + cu1) / 2 + 1.2, 2.2, -D + 0.7, [1.9, 1.25, 0.65], 4.2, true);
		// A shelf of bowls and bottles over the bench.
		b.mat([0.36, 0.2, 0.1], 0.4, 0, M.WOOD).bev(cu0 + 0.4, FLOOR + 1.95, -D + 0.16, 1.5, 0.03, 0.28);
		for (let i = 0; i < 5; i++) b.mat([0.9, 0.88, 0.82], 0.15, 0, M.CERAMIC).lathe(cu0 - 0.2 + i * 0.28, -D + 0.16, [[0.045, FLOOR + 1.966], [0.1, FLOOR + 2.02], [0.11, FLOOR + 2.045], [0.1, FLOOR + 2.04], [0.0, FLOOR + 1.99]], 12);
		for (let i = 0; i < 7; i++) s.put(goods[0], W - 1.7 + i * 0.1, FLOOR + 1.966, -D + 0.14, [1.1, 1.25, 1.1], random() * 6, pick(labels));
		b.mat([0.36, 0.2, 0.1], 0.4, 0, M.WOOD).bev(W - 1.4, FLOOR + 1.95, -D + 0.16, 0.9, 0.03, 0.28);
		// Paper lanterns over the counter, pendant lamps in shades, menu boards along the wall, the ticket machine.
		const lantern = s.mesh('lantern', (c) => props.lantern(c), 14, 0.01), ls = atlas.of.lantern[0];
		for (let u = cu0 + 0.5; u < cu1; u += 1.3) {
			s.put(lantern, u, CEIL - 0.25, co + 0.25, [0.8, 0.8, 0.8], random() * 6, ls.rect, 2.4);
			b.mat([0.05, 0.05, 0.05], 0.5).tube([[u, CEIL, co + 0.25], [u, CEIL - 0.25, co + 0.25]], 0.004, 4);
			s.lamp(u, 2.25, co + 0.35, [2.1, 1.05, 0.42], 4.2);
		}
		for (let i = 0; i < 7; i++) s.sign(pick(atlas.of.plate), 0, 0.55 + i * 0.72, 2.45, 0.6, 0.3, 0.45);
		for (let i = 0; i < 4; i++) s.sign(pick(atlas.of.plate), 2, 0.8 + i * 0.75, 2.45, 0.62, 0.31, 0.45);
		const tm = s.door + 1.35;
		b.mat([0.75, 0.1, 0.08], 0.35, 0.3).rbox(tm, FLOOR + 0.8, -0.45, 0.6, 1.6, 0.5, 0.03);
		b.mat([0.08, 0.08, 0.09], 0.3).box(tm, FLOOR + 1.1, -0.702, 0.5, 0.8, 0.004, '-z');
		for (let r = 0; r < 6; r++) for (let c = 0; c < 4; c++) b.mat(pick([[1, 0.8, 0.2], [1, 0.3, 0.2], [0.3, 1, 0.5], [1, 1, 0.9]] as [number, number, number][]), 0.3, 0, M.EMISSIVE).rbox(tm - 0.18 + c * 0.12, FLOOR + 1.42 - r * 0.11, -0.708, 0.09, 0.07, 0.014, 0.004);
		b.mat([0.02, 0.02, 0.02], 0.3).rbox(tm + 0.1, FLOOR + 0.62, -0.704, 0.2, 0.03, 0.012, 0.004).rbox(tm, FLOOR + 0.35, -0.704, 0.4, 0.14, 0.014, 0.005);
		b.mat(STEEL, 0.3, 0.9).rbox(tm, FLOOR + 0.43, -0.71, 0.42, 0.016, 0.012, 0.004);
		s.solid(tm - 0.3, tm + 0.3, -0.7, -0.2, 1.6);
		s.lamp(tm, 1.3, -1.2, [0.9, 0.55, 0.3], 2.5);
		s.put(s.mesh('noren', (c) => props.noren(c), 12, 0.006), s.door, FLOOR + 2.28, 0.1, [1.7, 0.62, 1], 0, atlas.of.noren[0].rect, 0.03, 0);
		s.lamp(s.door, 1.7, 0.5, [2.4, 1.2, 0.45], 6);
		// Coat hooks, an umbrella stand, a stack of beer crates in the corner.
		for (let i = 0; i < 5; i++) b.mat([0.6, 0.5, 0.25], 0.3, 0.9).tube([[W - 0.22, FLOOR + 1.7, -0.8 - i * 0.28], [W - 0.3, FLOOR + 1.7, -0.8 - i * 0.28], [W - 0.32, FLOOR + 1.75, -0.8 - i * 0.28]], 0.008, 5, true);
	} else {
		// ===== the arcade =========================================================================================================
		// A carpet with a pattern (see materials: the 'carpet' fabric), a black ceiling with tracks of coloured light.
		b.mat([0.12, 0.05, 0.2], 0.95, 0, M.CARPET).box(W / 2, FLOOR + 0.006, -D / 2, W - 0.4, 0.012, D - 0.1, '+y');
		const cabinet = s.mesh('cabinet', (c) => props.cabinet(c), 9, 0.008), shows = atlas.of.screen, art = atlas.of.billboard;
		const sideArt = s.mesh('aisle', () => props.panel(M.POSTER, true), 0, 0.01);
		for (const [o, turn] of [[-1.55, 0], [-2.45, Math.PI], [-4.3, 0], [-5.2, Math.PI]] as const) {
			for (let u = 0.9; u < W - 3.3; u += 0.82) {
				// (an aisle through the rows, straight in from the door)
				if (Math.abs(u - s.door) < 0.9) continue;
				s.put(cabinet, u, FLOOR, o, [1, 1, 1], turn, pick(shows).rect, 1.3, 150);
				if (u < 1.0) s.put(sideArt, u - 0.356, FLOOR + 0.9, o - 0.05, [0.66, 1.5, 0.01], -Math.PI / 2, pick(art).rect, 0.25);
			}
			s.solid(0.5, s.door - 0.8, o - 0.42, o + 0.32, 1.8); s.solid(s.door + 0.8, W - 3.0, o - 0.42, o + 0.32, 1.8);
		}
		for (let u = 1.2; u < W - 3; u += 2.4) { s.lamp(u, 1.5, -0.8, [1.3, 0.4, 2.0], 4); s.lamp(u, 2.6, -3.4, [0.45, 1.5, 2.1], 5, true); s.lamp(u, 1.5, -5.9, [1.9, 0.4, 1.0], 4); }
		// Crane games by the window: a lit box of prizes behind glass, the claw on its rail, the controls.
		const plush = s.mesh('goods7', (c) => props.product(7, c), 6, 0.012);
		for (const u of [W - 2.6, W - 1.45]) {
			const o = -1.2;
			b.mat([0.85, 0.12, 0.4], 0.35, 0.2).rbox(u, FLOOR + 0.42, o, 1.0, 0.84, 0.9, 0.03).rbox(u, FLOOR + 1.98, o, 1.0, 0.2, 0.9, 0.03);
			for (const [du, dz] of [[-0.47, -0.42], [0.47, -0.42], [-0.47, 0.42], [0.47, 0.42]]) b.mat(STEEL, 0.3, 0.9).bev(u + du, FLOOR + 1.36, o + dz, 0.04, 1.04, 0.04);
			b.mat([1, 0.95, 0.9], 0.3, 0, M.EMISSIVE).box(u, FLOOR + 1.875, o, 0.86, 0.008, 0.76, '-y');
			b.mat([1, 0.3, 0.7], 0.3, 0, M.EMISSIVE).box(u, FLOOR + 1.98, o + 0.452, 0.8, 0.12, 0.004, '+z');
			b.mat(STEEL, 0.25, 0.9).bev(u, FLOOR + 1.84, o + 0.1, 0.9, 0.02, 0.03).cyl(u + 0.1, FLOOR + 1.45, FLOOR + 1.84, o + 0.1, 0.008, 0.008, 5);
			for (let k = 0; k < 3; k++) b.tube([[u + 0.1, FLOOR + 1.45, o + 0.1], [u + 0.1 + Math.cos(k * 2.1) * 0.06, FLOOR + 1.36, o + 0.1 + Math.sin(k * 2.1) * 0.06], [u + 0.1 + Math.cos(k * 2.1) * 0.03, FLOOR + 1.3, o + 0.1 + Math.sin(k * 2.1) * 0.03]], 0.005, 4);
			for (let i = 0; i < 26; i++) s.put(plush, u - 0.36 + random() * 0.72, FLOOR + 0.92 + random() * 0.16, o - 0.32 + random() * 0.64, [1, 1, 1], random() * 6, [0.4 + random() * 0.6, 0.3 + random() * 0.7, 0.3 + random() * 0.7, 0]);
			for (const [gu, go, turn] of [[u, o + 0.44, 0], [u, o - 0.44, Math.PI], [u - 0.49, o, -Math.PI / 2], [u + 0.49, o, Math.PI / 2]] as const) s.glass(gu, FLOOR + 1.36, go, turn === 0 || turn === Math.PI ? 0.92 : 0.84, 1.02, turn);
			b.mat([0.1, 0.1, 0.12], 0.3).bev(u, FLOOR + 0.9, o + 0.5, 0.5, 0.08, 0.12);
			b.mat([0.9, 0.1, 0.1], 0.3).cyl(u - 0.12, FLOOR + 0.94, FLOOR + 1.02, o + 0.5, 0.012, 0.012, 6).blob(u - 0.12, FLOOR + 1.04, o + 0.5, 0.03, 0.03, 0.03, 8);
			b.mat([0.2, 1, 0.4], 0.3, 0, M.EMISSIVE).cyl(u + 0.1, FLOOR + 0.94, FLOOR + 0.955, o + 0.5, 0.03, 0.03, 8);
			s.lamp(u, 1.5, o + 0.2, [1.5, 1.2, 1.3], 3.2);
			s.solid(u - 0.5, u + 0.5, o - 0.45, o + 0.56, 2.1);
		}
		// Pachinko along the far wall: a row of machines, each a lit face with a tray of steel balls, and a stool.
		const ball = s.mesh('pachinkoBall', () => { const m = new MeshBuilder(); m.mat([0.88, 0.88, 0.9], 0.22, 0.55).blob(0, 0, 0, 0.0055, 0.0055, 0.0055, 8); return m.build(); }, 0, 0.0015);
		const stool = s.mesh('barStool', (c) => props.barStool(c), 8, 0.01), face = s.mesh('screenPanel', () => props.panel(M.SCREEN, true), 0, 0.006);
		for (let o = -2.2; o > -D + 0.5; o -= 0.62) {
			const u = W - 0.42;
			b.mat([0.78, 0.58, 0.16], 0.22, 0).rbox(u, FLOOR + 1.1, o, 0.36, 1.5, 0.56, 0.02);
			// (a chrome surround to the face, a dark plastic top with the machine's number, the handle)
			b.mat([0.85, 0.86, 0.88], 0.12, 1).bev(u - 0.183, FLOOR + 1.3, o - 0.275, 0.012, 0.72, 0.02).bev(u - 0.183, FLOOR + 1.3, o + 0.275, 0.012, 0.72, 0.02)
				.bev(u - 0.183, FLOOR + 0.95, o, 0.012, 0.02, 0.57).bev(u - 0.183, FLOOR + 1.655, o, 0.012, 0.02, 0.57);
			b.mat([0.06, 0.06, 0.07], 0.3).rbox(u, FLOOR + 1.86, o, 0.37, 0.05, 0.57, 0.01);
			b.mat([0.1, 0.1, 0.11], 0.35, 0.3).cyl(u - 0.2, FLOOR + 0.85, FLOOR + 0.87, o + 0.18, 0.03, 0.03, 10);
			s.put(face, u - 0.185, FLOOR + 1.3, o, [0.46, 0.62, 0.02], -Math.PI / 2, pick(art).rect, 2.6, 48);
			b.mat(STEEL, 0.2, 0.95).rbox(u - 0.26, FLOOR + 0.78, o, 0.18, 0.05, 0.4, 0.01);
			for (let i = 0; i < 18; i++) b.mat([0.88, 0.88, 0.9], 0.22, 0.55).blob(u - 0.3 + random() * 0.1, FLOOR + 0.815 + random() * 0.012, o - 0.16 + random() * 0.32, 0.0055, 0.0055, 0.0055, 6);
			b.mat([1, 0.2, 0.3], 0.3, 0, M.EMISSIVE).box(u - 0.183, FLOOR + 1.68, o, 0.004, 0.06, 0.5, '-x');
			s.put(stool, u - 0.75, FLOOR, o, [1, 0.85, 1], random() * 6, [0.7, 0.1, 0.1, 0]);
			if (Math.round(o * 10) % 3 === 0) s.lamp(u - 0.7, 1.5, o, [1.5, 1.0, 0.4], 3);
			// Balls dropping down the face, behind its glass.
			for (let i = 0; i < 9; i++) s.put(ball, u - 0.205, FLOOR + 1.58, o - 0.2 + random() * 0.4, [1.8, 1.8, 1.8], 0, [1, 1, 1, 0], 0, 900.55);
			s.glass(u - 0.21, FLOOR + 1.3, o, 0.5, 0.66, -Math.PI / 2);
		}
		s.solid(W - 0.62, W - 0.2, -D + 0.3, -1.9, 1.9);
		// Neon on the back wall, strips of light chasing along the ceiling.
		s.sign(atlas.of.neonH[4 % atlas.of.neonH.length], 1, W * 0.35, 2.45, 2.2, 0.82, 0.8);
		s.sign(atlas.of.neonH[7 % atlas.of.neonH.length], 0, 3.2, 2.4, 1.8, 0.68, 0.8);
		const strip = s.mesh('strip', () => props.strip(), 0, 0.004);
		for (let i = 0; i < 4; i++) s.put(strip, W / 2, CEIL - 0.04, -0.8 - i * 1.6, [W - 0.8, 1, 1], 0, pick([[1, 0.1, 0.7, 0], [0.1, 0.9, 1, 0], [1, 0.8, 0.1, 0]] as Rect[]), 7, -1);
		b.mat([0.04, 0.04, 0.05], 0.6, 0.6);
		for (let i = 0; i < 4; i++) b.bev(W / 2, CEIL - 0.02, -0.8 - i * 1.6, W - 0.7, 0.03, 0.09);
		s.lamp(s.door, 2.0, 0.5, [2.0, 0.7, 2.7], 7);
		// A change machine by the door.
		b.mat([0.2, 0.25, 0.6], 0.35, 0.4).rbox(0.55, FLOOR + 0.75, -0.5, 0.5, 1.5, 0.4, 0.03);
		b.mat([1, 0.9, 0.3], 0.3, 0, M.EMISSIVE).box(0.55, FLOOR + 1.25, -0.702, 0.36, 0.14, 0.004, '-z');
		b.mat([0.02, 0.02, 0.02], 0.3).rbox(0.55, FLOOR + 0.9, -0.702, 0.2, 0.03, 0.012, 0.004).rbox(0.55, FLOOR + 0.5, -0.702, 0.3, 0.1, 0.014, 0.005);
		b.mat(STEEL, 0.3, 0.9).rbox(0.55, FLOOR + 0.56, -0.708, 0.32, 0.016, 0.012, 0.004);
		s.solid(0.3, 0.8, -0.7, -0.3, 1.5);
	}
}
