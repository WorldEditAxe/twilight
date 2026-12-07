// Furniture and appliances for the rooms, built from the kit in interiors.ts: beds and futons, sofas, tables and
// chairs, cupboards with real doors and drawers, shelves with what stands on them, a kitchen with its sink, hob and
// crockery, bathroom fittings, and the things that say who lives somewhere: a piano and a guitar, an easel and a
// table of paints, a loft bed, a bunk, toys, a kotatsu and a go board.
//
// As in interiors.ts: a piece stands on y = 0 with its back along z = 0, centred on x, looking towards +z (tables and
// chairs: centred on the origin); `put()` places and turns it. A piece reports its own footprint to the walker
// (`block`), and its lamps to the room.

import type { MeshBuilder } from './mesh.ts';
import { rotation, surface, translation, within } from './shapes.ts';
import {
	CERAMIC, CLOTH, FILL, LEAF, METAL, PAPER, PLASTIC, ROOM, SHADE, WOOD,
	art, ball, block, books, bottle, bowl, bx, card, drape, folded, glow, hung, lean, leaf, mug, pile, plate, pot, put, rb, rng, rod, screen, skinned, soft, tb, tn,
	type Skin
} from './interiors.ts';
import { TAU, type Vec3 } from './world.ts';

// -- beds ---------------------------------------------------------------------------------------------------------------------

export interface BedOptions { w?: number; l?: number; h?: number; frame?: Skin; duvet?: Skin; sheet?: Skin; pillows?: Skin[]; head?: number; seed?: number; throwOver?: Skin; solid?: boolean }

/** A bed, its head against z = 0: a frame on legs with a headboard, a mattress, pillows, a duvet turned back. */
export function bed(b: MeshBuilder, o: BedOptions = {}) {
	const w = o.w ?? 1.0, l = o.l ?? 2.0, h = o.h ?? 0.26, frame = o.frame ?? WOOD.oak, sheet = o.sheet ?? CLOTH.white, head = o.head ?? 0.75;
	for (const x of [-w / 2 + 0.04, w / 2 - 0.04]) for (const z of [0.06, l - 0.04]) rb(b, frame, [x, h / 2, z], 0.028, h / 2, 0.028, 0.006, 0.8);
	for (const x of [-w / 2, w / 2]) rb(b, frame, [x, h - 0.05, l / 2 + 0.01], 0.014, 0.075, l / 2, 0.006);
	rb(b, frame, [0, h - 0.05, l + 0.005], w / 2 + 0.014, 0.075, 0.014, 0.006);
	bx(b, PLASTIC.dark, [0, h - 0.02, l / 2], w / 2 - 0.014, 0.01, l / 2 - 0.02);
	if (head > 0) rb(b, frame, [0, head / 2 + 0.06, 0.022], w / 2 + 0.014, head / 2 + 0.02, 0.02, 0.01);
	rb(b, sheet, [0, h + 0.1, l / 2 + 0.03], w / 2 - 0.015, 0.1, l / 2 - 0.04, 0.05);
	const pillows = o.pillows ?? [CLOTH.white];
	pillows.forEach((s, k) => {
		const pw = Math.min(0.3, w / pillows.length / 2 - 0.03), x = (k - (pillows.length - 1) / 2) * (2 * pw + 0.04);
		lean(b, x, h + 0.245, 0.27, 0.06 * (k % 2 ? 1 : -1), -0.12, () => soft(b, s, [0, 0, 0], pw, 0.06, 0.18, 4, 0.5));
	});
	drape(b, o.duvet ?? CLOTH.greyBlue, w - 0.02, 0.56, l + 0.01, h + 0.2, 0.24, o.seed ?? 1);
	rb(b, sheet, [0, h + 0.232, 0.6], w / 2 + 0.01, 0.02, 0.07, 0.02);
	if (o.throwOver) drape(b, o.throwOver, w + 0.03, l * 0.68, l + 0.03, h + 0.262, 0.3, (o.seed ?? 1) + 3, 0.008);
	if (o.solid !== false) block(b, -w / 2 - 0.02, w / 2 + 0.02, 0, l + 0.03);
}

/** A futon laid out on the floor, its head at z = 0: the mattress, a quilt turned back, a small firm pillow. */
export function futon(b: MeshBuilder, o: { w?: number; l?: number; quilt?: Skin; sheet?: Skin; seed?: number } = {}) {
	const w = o.w ?? 0.98, l = o.l ?? 2.0;
	soft(b, o.sheet ?? CLOTH.white, [0, 0.05, l / 2], w / 2, 0.05, l / 2, 12, 0.9, 10);
	soft(b, CLOTH.offWhite, [0, 0.13, 0.22], 0.2, 0.045, 0.13, 5, 0.6);
	drape(b, o.quilt ?? CLOTH.futonPrint, w * 0.94, 0.52, l - 0.04, 0.108, 0.098, o.seed ?? 2, 0.05);   // (clear of the sheet's top by a few millimetres)
	rb(b, o.sheet ?? CLOTH.white, [0, 0.145, 0.56], w * 0.47 + 0.01, 0.022, 0.06, 0.02);
	block(b, -w / 2, w / 2, 0, l);
}

/** A loft bed of steel tube: a mattress high up on four posts with a guard rail and a ladder; the floor under it stays free. */
export function loftBed(b: MeshBuilder, o: { w?: number; l?: number; h?: number; duvet?: Skin; seed?: number } = {}) {
	const w = o.w ?? 1.0, l = o.l ?? 2.0, h = o.h ?? 1.5, s = METAL.black;
	for (const x of [-w / 2, w / 2]) for (const z of [0.03, l]) rod(b, s, [x, 0, z], [x, h + 0.42, z], 0.019, 10);
	for (const y of [h, h + 0.4]) {
		for (const x of [-w / 2, w / 2]) rod(b, s, [x, y, 0.03], [x, y, y > h && x > 0 ? l * 0.62 : l], 0.014, 8);
		for (const z of [0.03, l]) rod(b, s, [-w / 2, y, z], [w / 2, y, z], 0.014, 8);
	}
	for (let k = 1; k < 8; k++) rod(b, s, [w / 2, h, (l * 0.62 * k) / 8], [w / 2, h + 0.4, (l * 0.62 * k) / 8], 0.006, 6);
	for (const x of [-w / 2, w / 2]) rod(b, s, [x, 0.35, 0.03], [x, 0.35, l], 0.012, 8);
	rod(b, s, [-w / 2, 0.35, 0.03], [w / 2, 0.35, 0.03], 0.012, 8);
	// The ladder at the foot of the open side.
	for (const z of [l * 0.68, l * 0.98]) rod(b, s, [w / 2 + 0.02, 0, z], [w / 2 + 0.02, h + 0.42, z], 0.012, 8);
	for (let k = 1; k <= 5; k++) rod(b, s, [w / 2 + 0.02, k * 0.27, l * 0.68], [w / 2 + 0.02, k * 0.27, l * 0.98], 0.011, 8);
	bx(b, WOOD.ply, [0, h + 0.012, l / 2], w / 2 - 0.01, 0.008, l / 2 - 0.03);
	within(b, translation(0, h + 0.02 - 0.26, 0.015), () => bed(b, { w: w - 0.06, l: l - 0.06, h: 0.26, head: 0, frame: METAL.black, duvet: o.duvet ?? CLOTH.navy, pillows: [CLOTH.grey], seed: o.seed, solid: false }));
	for (const x of [-w / 2, w / 2]) for (const z of [0.03, l]) block(b, x - 0.04, x + 0.04, z - 0.04, z + 0.04);
}

/** A bunk bed of pine: two berths, guard rails, a ladder at the foot end of the open side. */
export function bunkBed(b: MeshBuilder, o: { w?: number; l?: number; duvets?: [Skin, Skin]; pillows?: [Skin, Skin]; seed?: number } = {}) {
	const w = o.w ?? 0.95, l = o.l ?? 1.9, s = WOOD.pine, up = 1.12;
	for (const x of [-w / 2, w / 2]) for (const z of [0.03, l]) rb(b, s, [x, 0.82, z], 0.03, 0.82, 0.03, 0.008, 0.8);
	for (const y of [0.22, up]) {
		for (const x of [-w / 2, w / 2]) rb(b, s, [x, y, l / 2], 0.014, 0.07, l / 2, 0.006);
		for (const z of [0.03, l]) rb(b, s, [0, y + 0.12, z], w / 2, 0.19, 0.012, 0.006);
		bx(b, WOOD.ply, [0, y + 0.03, l / 2], w / 2 - 0.014, 0.008, l / 2 - 0.02);
	}
	rb(b, s, [w / 2, up + 0.33, l * 0.36], 0.012, 0.035, l * 0.34, 0.005);
	rb(b, s, [-w / 2, up + 0.33, l / 2], 0.012, 0.035, l / 2, 0.005);
	for (const z of [l * 0.74, l * 0.96]) rb(b, s, [w / 2 + 0.03, 0.75, z], 0.016, 0.75, 0.02, 0.005);
	for (let k = 1; k <= 4; k++) rb(b, s, [w / 2 + 0.03, k * 0.28, l * 0.85], 0.014, 0.016, l * 0.11, 0.005);
	const duvets = o.duvets ?? [CLOTH.stripeNavy, CLOTH.confetti], pillows = o.pillows ?? [CLOTH.sky, CLOTH.yellow];
	[0.22, up].forEach((y, k) => within(b, translation(0, y + 0.04 - 0.26, 0.02), () => bed(b, { w: w - 0.05, l: l - 0.06, h: 0.26, head: 0, frame: s, duvet: duvets[k], pillows: [pillows[k]], seed: (o.seed ?? 3) + k, solid: false })));
	block(b, -w / 2 - 0.03, w / 2 + 0.06, 0, l + 0.03);
}

// -- seating -------------------------------------------------------------------------------------------------------------------

/** A sofa `w` wide: a base on short legs, seat and back cushions, rounded arms, and scatter cushions. */
export function sofa(b: MeshBuilder, o: { w?: number; skin?: Skin; legs?: Skin; cushions?: Skin[]; throwOver?: Skin } = {}) {
	const w = o.w ?? 1.6, s = o.skin ?? CLOTH.bottle, d = 0.84, seats = Math.max(1, Math.round((w - 0.3) / 0.65)), sw = (w - 0.32) / seats;
	for (const x of [-w / 2 + 0.07, w / 2 - 0.07]) for (const z of [0.07, d - 0.07]) tn(b, o.legs ?? WOOD.walnut, [x, 0, z], [[0.014, 0], [0.022, 0.11]], 10);
	rb(b, s, [0, 0.22, d / 2], w / 2, 0.11, d / 2, 0.04);
	rb(b, s, [0, 0.52, 0.09], w / 2, 0.26, 0.09, 0.05);
	for (const k of [-1, 1]) rb(b, s, [k * (w / 2 - 0.08), 0.42, d / 2], 0.08, 0.17, d / 2, 0.06);
	for (let k = 0; k < seats; k++) {
		const x = -w / 2 + 0.16 + sw * (k + 0.5);
		soft(b, s, [x, 0.4, d / 2 + 0.09], sw / 2 - 0.006, 0.075, d / 2 - 0.1, 9, 0.9);
		lean(b, x, 0.63, 0.24, 0, -1.33, () => soft(b, s, [0, 0, 0], sw / 2 - 0.01, 0.07, 0.2, 7, 0.7));   // (stood up against the back)
	}
	(o.cushions ?? []).forEach((c, k) => {
		const x = (k % 2 ? 1 : -1) * (w / 2 - 0.33 - 0.12 * Math.floor(k / 2));
		lean(b, x, 0.66, 0.4, (k % 2 ? -1 : 1) * 0.35, -1.15, () => soft(b, c, [0, 0, 0], 0.2, 0.065, 0.2, 4, 0.8));
	});
	if (o.throwOver) hung(b, o.throwOver, w / 2 - 0.08, 0.3, 0.6, d / 2, 0.42, 0.3, 3);
	block(b, -w / 2, w / 2, 0, d);
}

/** An armchair: a low sofa for one, with a loose cushion. */
export function armchair(b: MeshBuilder, o: { skin?: Skin; cushion?: Skin } = {}) {
	sofa(b, { w: 0.86, skin: o.skin ?? CLOTH.mustard, cushions: o.cushion ? [o.cushion] : [] });
}

/** A dining chair, centred, looking +z: turned legs, a seat (upholstered if `seat`), a back of two rails and slats. */
export function chair(b: MeshBuilder, o: { wood?: Skin; seat?: Skin } = {}) {
	const s = o.wood ?? WOOD.oak, hw = 0.2, hd = 0.19, sh = 0.44;
	for (const x of [-1, 1]) {
		tn(b, s, [x * (hw - 0.02), 0, hd - 0.02], [[0.013, 0], [0.019, sh - 0.02]], 10, { grainUp: true });
		tb(b, s, [[x * (hw - 0.02), 0, -hd + 0.03], [x * (hw - 0.02), sh, -hd + 0.02], [x * (hw - 0.03), 0.84, -hd - 0.035]], [0.014, 0.019, 0.014], 10);
		rb(b, s, [x * (hw - 0.02), 0.2, 0], 0.008, 0.012, hd - 0.03, 0.004);
	}
	rb(b, s, [0, sh - 0.045, hd - 0.02], hw - 0.03, 0.022, 0.009, 0.004);
	rb(b, s, [0, sh - 0.012, 0], hw, 0.012, hd, 0.008);
	if (o.seat) soft(b, o.seat, [0, sh + 0.008, 0.005], hw - 0.015, 0.022, hd - 0.02, 10, 0.2);
	for (const [y, h] of [[0.8, 0.03], [0.6, 0.016]]) rb(b, s, [0, y, -hd - 0.03 + (0.84 - y) * 0.14], hw - 0.03, h, 0.009, 0.005);
	for (const x of [-0.09, 0, 0.09]) rb(b, s, [x, 0.7, -hd - 0.017], 0.012, 0.09, 0.005, 0.003);
	block(b, -hw, hw, -hd, hd);
}

/** A swivel chair on five castors: a padded seat, a mesh back, arm rests. */
export function officeChair(b: MeshBuilder, s: Skin = CLOTH.charcoal) {
	for (let k = 0; k < 5; k++) {
		const a = k * 1.2566 + 0.3, c = Math.cos(a), sn = Math.sin(a);
		tb(b, PLASTIC.black, [[0, 0.1, 0], [c * 0.28, 0.065, sn * 0.28]], [0.022, 0.014], 8);
		ball(b, PLASTIC.black, [c * 0.29, 0.03, sn * 0.29], 0.03, 0.03, 0.03, 1);
	}
	tn(b, METAL.chrome, [0, 0.09, 0], [[0.028, 0], [0.028, 0.2], [0.018, 0.2], [0.018, 0.34]], 12);
	rb(b, PLASTIC.black, [0, 0.44, 0], 0.1, 0.012, 0.1, 0.006);
	soft(b, s, [0, 0.49, 0.01], 0.24, 0.045, 0.23, 8, 0.5);
	tb(b, PLASTIC.black, [[0, 0.45, -0.18], [0, 0.6, -0.25], [0, 0.75, -0.25]], 0.018, 8);
	// (the back: a padded shell that curves round the sitter, fuller at the small of the back, leaning a little)
	skinned(b, s, (m) => {
		for (const side of [1, -1])
			surface(b, 14, 14, (u, v) => {
				const x = u * 2 - 1, y = v * 2 - 1;
				const full = Math.sqrt(Math.max(0, 1 - Math.pow(Math.abs(x), 5)) * Math.max(0, 1 - Math.pow(Math.abs(y), 5)));
				const mid = -0.275 + 0.075 * x * x - 0.03 * y + 0.018 * Math.exp(-6 * (y + 0.5) * (y + 0.5));
				return [x * 0.215 * (1 - 0.1 * Math.max(y, 0)), 0.83 + y * 0.25, mid + side * (0.006 + 0.02 * full)];
			}, m, { uv: (u, v) => [u * 0.43, v * 0.5], flip: side < 0 });
	});
	for (const x of [-1, 1]) {
		tb(b, PLASTIC.black, [[x * 0.2, 0.46, 0], [x * 0.27, 0.5, 0], [x * 0.27, 0.66, 0]], 0.012, 6);
		rb(b, PLASTIC.black, [x * 0.27, 0.675, 0.01], 0.03, 0.012, 0.11, 0.01);
	}
	block(b, -0.27, 0.27, -0.27, 0.27);
}

/** A stool: a round seat on three splayed legs. */
export function stool(b: MeshBuilder, s: Skin = WOOD.oak, h = 0.45, r = 0.16) {
	tn(b, s, [0, h - 0.035, 0], [[r * 0.8, 0], [r, 0.012], [r, 0.03], [r * 0.9, 0.035], [0, 0.035]], 22);
	for (let k = 0; k < 3; k++) tb(b, s, [[Math.cos(k * 2.094) * r * 1.05, 0, Math.sin(k * 2.094) * r * 1.05], [Math.cos(k * 2.094) * r * 0.6, h - 0.03, Math.sin(k * 2.094) * r * 0.6]], [0.012, 0.017], 8);
	tn(b, s, [0, h * 0.4, 0], [[r * 0.8, -0.006], [r * 0.82, 0], [r * 0.8, 0.006]], 18);
	block(b, -r, r, -r, r);
}

/** A flat floor cushion. */
export function zabuton(b: MeshBuilder, x: number, z: number, s: Skin = CLOTH.indigo, yaw = 0, y = 0) {
	put(b, x, y, z, yaw, () => {
		soft(b, s, [0, 0.035, 0], 0.27, 0.035, 0.27, 5, 0.6);
		ball(b, CLOTH.offWhite, [0, 0.067, 0], 0.012, 0.004, 0.012, 1);
	});
}
/** A legless chair for sitting on tatami: a seat pad and a curved back. */
export function zaisu(b: MeshBuilder, x: number, z: number, yaw: number, s: Skin = CLOTH.bottle, wood: Skin = WOOD.cherry) {
	put(b, x, 0, z, yaw, () => {
		rb(b, wood, [0, 0.02, 0], 0.22, 0.014, 0.23, 0.01);
		soft(b, s, [0, 0.055, 0.02], 0.21, 0.03, 0.2, 6, 0.3);
		lean(b, 0, 0.03, -0.21, 0, -0.22, () => {
			rb(b, wood, [0, 0.2, 0], 0.2, 0.2, 0.012, 0.012);
			soft(b, s, [0, 0.22, 0.02], 0.17, 0.16, 0.02, 6, 0.1);
		});
		block(b, -0.22, 0.22, -0.26, 0.23);
	});
}

// -- tables ---------------------------------------------------------------------------------------------------------------------

export interface TableOptions { w?: number; d?: number; h?: number; top?: Skin; legs?: Skin; round?: boolean; metal?: boolean; shelf?: boolean; solid?: boolean }

/** A table centred on the origin: a top with eased edges on four legs under an apron (or round, or on steel legs). */
export function table(b: MeshBuilder, o: TableOptions = {}) {
	const w = o.w ?? 1.2, d = o.d ?? 0.75, h = o.h ?? 0.72, top = o.top ?? WOOD.oak, legs = o.legs ?? top, t = 0.014;
	if (o.round) {
		tn(b, top, [0, h - 2 * t, 0], [[w / 2 - 0.02, 0], [w / 2, 0.008], [w / 2, 2 * t - 0.004], [w / 2 - 0.004, 2 * t], [0, 2 * t]], 72);
		for (let k = 0; k < 4; k++) {
			const a = k * 1.5708 + 0.785, r = w / 2 - 0.12;
			tb(b, legs, [[Math.cos(a) * (r + 0.05), 0, Math.sin(a) * (r + 0.05)], [Math.cos(a) * r, h - 2 * t, Math.sin(a) * r]], [0.016, 0.024], 18);
		}
		tn(b, legs, [0, h - 2 * t - 0.05, 0], [[w / 2 - 0.16, 0], [w / 2 - 0.14, 0.05]], 28);
	} else {
		rb(b, top, [0, h - t, 0], w / 2, t, d / 2, 0.006);
		for (const x of [-1, 1]) for (const z of [-1, 1]) {
			if (o.metal) rb(b, legs, [x * (w / 2 - 0.035), (h - 2 * t) / 2, z * (d / 2 - 0.035)], 0.014, (h - 2 * t) / 2, 0.014, 0.003, 0.85);
			else tn(b, legs, [x * (w / 2 - 0.05), 0, z * (d / 2 - 0.05)], [[0.015, 0], [0.024, h - 2 * t]], 10, { grainUp: true });
		}
		if (!o.metal) {
			for (const z of [-1, 1]) rb(b, legs, [0, h - 2 * t - 0.035, z * (d / 2 - 0.05)], w / 2 - 0.07, 0.035, 0.009, 0.004);
			for (const x of [-1, 1]) rb(b, legs, [x * (w / 2 - 0.05), h - 2 * t - 0.035, 0], 0.009, 0.035, d / 2 - 0.07, 0.004);
		} else for (const z of [-1, 1]) rb(b, legs, [0, h - 2 * t - 0.012, z * (d / 2 - 0.035)], w / 2 - 0.05, 0.012, 0.01, 0.003);
		if (o.shelf) rb(b, top, [0, h * 0.3, 0], w / 2 - 0.06, 0.008, d / 2 - 0.06, 0.004);
	}
	if (o.solid !== false) block(b, -w / 2, w / 2, -(o.round ? w : d) / 2, (o.round ? w : d) / 2);
}

/** A kotatsu: a low square table with a quilt under its top, spreading out over the floor all round. */
export function kotatsu(b: MeshBuilder, o: { w?: number; quilt?: Skin; top?: Skin } = {}) {
	const w = o.w ?? 0.8, h = 0.36, top = o.top ?? WOOD.cherry;
	// The quilt: a rounded square under the top that falls to the floor and lies there in folds.
	const sq = (a: number, r: number): [number, number] => {
		const c = Math.cos(a), s = Math.sin(a), k = Math.pow(Math.pow(Math.abs(c), 6) + Math.pow(Math.abs(s), 6), -1 / 6);
		return [c * k * r, s * k * r];
	};
	skinned(b, o.quilt ?? CLOTH.patchwork, (m) =>
		surface(b, 96, 28, (u, v) => {
			const a = u * TAU, fall = Math.min(1, v * 1.6), lie = Math.max(0, v - 0.62) / 0.38;
			const r = w / 2 + 0.03 + 0.07 * Math.sin(fall * Math.PI * 0.5) + lie * (0.42 + 0.05 * Math.sin(a * 5 + 1)) + 0.02 * Math.sin(a * 13) * fall;
			const [x, z] = sq(a, r);
			return [x, h - 0.012 - (h - 0.03) * Math.pow(fall, 1.4) + 0.018 * Math.sin(a * 9 + lie * 4) * lie * (1 - lie), z];
		}, m, { closeU: true, uv: (u, v) => [u * 4 * (w + 0.5), v * 0.9] })
	);
	rb(b, top, [0, h + 0.006, 0], w / 2, 0.016, w / 2, 0.008);
	bx(b, CLOTH.offWhite, [0, h - 0.014, 0], w / 2 + 0.02, 0.004, w / 2 + 0.02);
	block(b, -w / 2, w / 2, -w / 2, w / 2);
}

/** A desk against z = 0: a top on two frames of square tube, or on a pedestal of drawers at one end. */
export function desk(b: MeshBuilder, o: { w?: number; d?: number; h?: number; top?: Skin; frame?: Skin; drawers?: -1 | 0 | 1 } = {}) {
	const w = o.w ?? 1.2, d = o.d ?? 0.6, h = o.h ?? 0.72, top = o.top ?? WOOD.oak, frame = o.frame ?? METAL.black;
	rb(b, top, [0, h - 0.014, d / 2], w / 2, 0.014, d / 2, 0.006);
	for (const x of [-1, 1]) {
		if (o.drawers === x) {
			within(b, translation(x * (w / 2 - 0.2), 0, 0.02), () => cabinet(b, { w: 0.38, h: h - 0.03, d: d - 0.05, skin: top, rows: 3, kind: 'drawers', handle: frame, plinth: 0.03, solid: false }));
			continue;
		}
		for (const z of [0.03, d - 0.03]) rb(b, frame, [x * (w / 2 - 0.03), (h - 0.028) / 2, z], 0.014, (h - 0.028) / 2, 0.014, 0.003, 0.85);
		rb(b, frame, [x * (w / 2 - 0.03), 0.014, d / 2], 0.014, 0.014, d / 2 - 0.03, 0.003);
		rb(b, frame, [x * (w / 2 - 0.03), h - 0.042, d / 2], 0.014, 0.014, d / 2 - 0.03, 0.003);
	}
	rb(b, frame, [0, h - 0.042, 0.03], w / 2 - 0.04, 0.014, 0.01, 0.003);
	block(b, -w / 2, w / 2, 0, d);
}

// -- cupboards --------------------------------------------------------------------------------------------------------------------

/** A handle on a front at (x, y) in the plane z: a bar along `along`, or a knob. */
function handle(b: MeshBuilder, s: Skin, x: number, y: number, z: number, along: 'x' | 'y' | 'knob', len = 0.11) {
	if (along === 'knob') {
		within(b, [translation(x, y, z), rotation('x', Math.PI / 2)], () => tn(b, s, [0, 0, 0], [[0.006, 0], [0.006, 0.012], [0.014, 0.018], [0.014, 0.024], [0, 0.028]], 12));
		return;
	}
	const d: Vec3 = along === 'x' ? [len / 2, 0, 0] : [0, len / 2, 0];
	rod(b, s, [x - d[0], y - d[1], z + 0.024], [x + d[0], y + d[1], z + 0.024], 0.005, 8);
	for (const k of [-0.8, 0.8]) rod(b, s, [x + d[0] * k, y + d[1] * k, z], [x + d[0] * k, y + d[1] * k, z + 0.024], 0.004, 6);
}

export interface CabinetOptions {
	w: number; h: number; d: number; skin: Skin;
	/** The fronts: a grid of doors or drawers (`cols` by `rows`). */
	cols?: number; rows?: number; kind?: 'doors' | 'drawers';
	handle?: Skin; knobs?: boolean;
	/** A recessed plinth of this height; the bottom's height above the floor (wall cupboards). */
	plinth?: number; y?: number;
	front?: Skin; top?: Skin; solid?: boolean;
	/** Row heights as fractions (drawers: deeper ones below). */
	split?: number[];
}

/** A cupboard against z = 0: a carcass, and fronts with their gaps and handles (doors or drawers). */
export function cabinet(b: MeshBuilder, o: CabinetOptions) {
	const { w, h, d, skin } = o, y0 = o.y ?? 0, plinth = o.plinth ?? 0, cols = o.cols ?? 1, rows = o.rows ?? 1, front = o.front ?? skin, hs = o.handle ?? METAL.steel;
	const body = h - plinth, t = 0.009;
	if (plinth > 0) bx(b, PLASTIC.dark, [0, y0 + plinth / 2, d / 2 - 0.03], w / 2 - 0.012, plinth / 2, d / 2 - 0.035);
	rb(b, skin, [0, y0 + plinth + body / 2, (d - 2 * t) / 2], w / 2, body / 2, (d - 2 * t) / 2, 0.005, y0 > 0.5 ? 1 : 0.9);
	if (o.top) rb(b, o.top, [0, y0 + h + 0.009, d / 2 + 0.005], w / 2 + 0.01, 0.009, d / 2 + 0.01, 0.005);
	const split = o.split ?? Array.from({ length: rows }, () => 1 / rows);
	let yy = y0 + plinth;
	for (let r = rows - 1; r >= 0; r--) {
		const ch = body * split[r];
		for (let c = 0; c < cols; c++) {
			const cw = w / cols, x = -w / 2 + cw * (c + 0.5);
			rb(b, front, [x, yy + ch / 2, d - t], cw / 2 - 0.002, ch / 2 - 0.002, t, 0.003);
			if (o.kind === 'drawers') handle(b, hs, x, yy + ch / 2 + (o.knobs ? 0 : ch * 0.18), d, o.knobs ? 'knob' : 'x', Math.min(0.16, cw * 0.4));
			else {
				const inner = cols === 1 ? cw / 2 - 0.035 : (c % 2 ? -1 : 1) * (cw / 2 - 0.035);
				handle(b, hs, x + inner, y0 > 0.9 ? yy + 0.09 : yy + ch - (ch > 1 ? ch * 0.45 : 0.09), d, o.knobs ? 'knob' : 'y');
			}
		}
		yy += ch;
	}
	if (o.solid !== false) block(b, -w / 2, w / 2, 0, d);
}

/** A tansu: a chest of zelkova drawers with iron pulls, lock plates and corner straps. */
export function tansu(b: MeshBuilder, o: { w?: number; h?: number } = {}) {
	const w = o.w ?? 0.9, h = o.h ?? 0.95, d = 0.42;
	cabinet(b, { w, h, d, skin: WOOD.keyaki, cols: 2, rows: 4, kind: 'drawers', handle: METAL.iron, plinth: 0.05, split: [0.2, 0.24, 0.27, 0.29] });
	for (const x of [-1, 1]) for (const y of [0.07, h - 0.02]) rb(b, METAL.iron, [x * (w / 2 - 0.02), y, d + 0.001], 0.024, 0.02, 0.002, 0.001);
	let y = 0.05;
	for (const f of [0.29, 0.27, 0.24, 0.2]) {
		for (const x of [-w / 4, w / 4]) bx(b, METAL.iron, [x, y + (h - 0.05) * f * 0.5 + 0.06, d + 0.001], 0.016, 0.022, 0.001);
		y += (h - 0.05) * f;
	}
}

export interface ShelvingOptions {
	w: number; h: number; d: number; skin: Skin; rows: number; cols?: number; back?: boolean; y?: number; solid?: boolean;
	/** What stands in a compartment: called in its frame (origin: its back left corner on the shelf), with its inner sizes. */
	fill?: (row: number, col: number, w: number, h: number, d: number) => void;
}

/** Open shelves against z = 0: uprights, boards, a thin back; `fill` furnishes each compartment (default: books and things). */
export function shelving(b: MeshBuilder, o: ShelvingOptions) {
	const { w, h, d, skin, rows } = o, cols = o.cols ?? 1, t = 0.009, y0 = o.y ?? 0, foot = y0 > 0 ? 0 : 0.05;
	for (let c = 0; c <= cols; c++) rb(b, skin, [-w / 2 + t + ((w - 2 * t) * c) / cols, y0 + h / 2, d / 2], t, h / 2, d / 2, 0.003, 0.9);
	if (o.back !== false) bx(b, skin, [0, y0 + h / 2, 0.003], w / 2 - 0.004, h / 2 - 0.004, 0.003);
	const ch = (h - foot - 2 * t) / rows, cw = (w - 2 * t) / cols;
	for (let r = 0; r <= rows; r++) rb(b, skin, [0, y0 + foot + t + ch * r, d / 2], w / 2 - 2 * t + 0.001, t, d / 2 - 0.002, 0.003);
	for (let r = 0; r < rows; r++)
		for (let c = 0; c < cols; c++)
			within(b, translation(-w / 2 + 2 * t + cw * c, y0 + foot + 2 * t + ch * r, 0.008), () =>
				(o.fill ?? ((row, col, iw, ih, id) => clutter(b, iw, ih, id, row * 7 + col * 3 + Math.round(w * 10))))(r, c, cw - 2 * t, ch - 2 * t, d - 0.012));
	if (o.solid !== false) block(b, -w / 2, w / 2, 0, d);
}

/** What ends up on a shelf `w` wide: mostly books, with a box, a plant, a picture, a jar or a pile of papers between. */
export function clutter(b: MeshBuilder, w: number, h: number, d: number, seed: number, booksOnly = false) {
	const rnd = rng(seed + 1);
	let x = 0;
	while (x < w - 0.08) {
		const kind = rnd(), left = w - x;
		if (booksOnly || kind < 0.55 || left < 0.2) {
			const run = Math.min(left, 0.2 + rnd() * 0.5);
			within(b, translation(x, 0, 0), () => books(b, run, { h: Math.min(h - 0.03, 0.26), d: Math.min(d, 0.2), seed: seed * 13 + x * 100 }));
			x += run + 0.01;
		} else if (kind < 0.65) {
			const s = [CLOTH.linen, CLOTH.grey, CLOTH.sage, PAPER.card][Math.floor(rnd() * 4)], bw = Math.min(left - 0.02, 0.26);
			rb(b, s, [x + bw / 2 + 0.01, Math.min(h - 0.04, 0.2) / 2, d / 2], bw / 2, Math.min(h - 0.04, 0.2) / 2, d / 2 - 0.02, 0.008);
			bx(b, METAL.brass, [x + bw / 2 + 0.01, Math.min(h - 0.04, 0.2) * 0.6, d - 0.019], 0.03, 0.012, 0.001);
			x += bw + 0.03;
		} else if (kind < 0.74) {
			pot(b, [CERAMIC.white, CERAMIC.terracotta, CERAMIC.stone][Math.floor(rnd() * 3)], x + 0.09, 0, d / 2, 0.05, 0.08, false);
			for (let k = 0; k < 7; k++) leaf(b, rnd() < 0.5 ? LEAF.deep : LEAF.splashed, [x + 0.09, 0.07, d / 2], [Math.cos(k * 2.4), 0.9, Math.sin(k * 2.4)], Math.min(h - 0.1, 0.12 + 0.06 * rnd()), 0.05, 0.5);
			x += 0.19;
		} else if (kind < 0.82) {
			const ph = Math.min(h - 0.04, 0.2);
			lean(b, x + 0.09, 0, d * 0.45, 0, -0.14, () => {
				rb(b, WOOD.walnut, [0, ph / 2, 0], 0.075, ph / 2, 0.006, 0.003);
				card(b, art(Math.floor(rnd() * 13)), [0, ph / 2, 0.0065], 0.062, ph / 2 - 0.013);
			});
			x += 0.19;
		} else if (kind < 0.9) {
			tn(b, [CERAMIC.celadon, CERAMIC.tenmoku, CERAMIC.mustard, CERAMIC.blueWhite][Math.floor(rnd() * 4)], [x + 0.06, 0, d / 2], [[0.03, 0], [0.05, 0.03], [0.045, Math.min(h * 0.5, 0.12)], [0.025, Math.min(h * 0.62, 0.15)], [0.03, Math.min(h * 0.7, 0.17)]], 16);
			x += 0.13;
		} else {
			pile(b, x + 0.12, 0, d / 2, 3 + Math.floor(rnd() * 5), rnd() < 0.5 ? PAPER.magazine : PAPER.page, 0.1, Math.min(0.14, d / 2 - 0.01), seed + x * 31);
			x += 0.26;
		}
	}
}

// -- the kitchen --------------------------------------------------------------------------------------------------------------

export interface KitchenOptions {
	w: number; front?: Skin; top?: Skin; tile?: Skin; handle?: Skin;
	/** Where along it the sink and the hob are (x of their centres). */
	sink?: number; hob?: number; gas?: boolean; wall?: boolean; seed?: number; tidy?: boolean;
	/** Where a window is in the wall behind (x from, to): no tiles and no wall cupboard across it. */
	window?: [number, number];
}

/**
 * A kitchen run against z = 0: base cupboards, a worktop cut out round a steel sink with its tap, a hob, a tiled
 * splashback, wall cupboards, an extractor over the hob with its light; and what a kitchen in use has standing on it.
 */
export function kitchen(b: MeshBuilder, o: KitchenOptions) {
	const w = o.w, front = o.front ?? WOOD.white, top = o.top ?? METAL.steel, hs = o.handle ?? METAL.steel, D = 0.6, H = 0.85;
	const sx = o.sink ?? -w / 2 + 0.42, hx = o.hob ?? w / 2 - 0.4, rnd = rng(o.seed ?? 4);
	const sw = 0.23, sz0 = 0.13, sz1 = 0.47;
	// The carcass in three lengths: under the sink it is lower, to make room for the bowl.
	bx(b, PLASTIC.dark, [0, 0.045, D / 2 - 0.04], w / 2 - 0.012, 0.045, D / 2 - 0.045);
	for (const [x0, x1, h] of [[-w / 2, sx - sw - 0.012, H - 0.03], [sx - sw - 0.012, sx + sw + 0.012, 0.62], [sx + sw + 0.012, w / 2, H - 0.03]])
		if (x1 - x0 > 0.02) rb(b, front, [(x0 + x1) / 2, (0.09 + h) / 2, (D - 0.04) / 2], (x1 - x0) / 2, (h - 0.09) / 2, (D - 0.04) / 2, 0.004, 0.9);
	const cols = Math.max(2, Math.round(w / 0.45)), cw = w / cols;
	for (let c = 0; c < cols; c++) {
		const x = -w / 2 + cw * (c + 0.5), drawers = Math.abs(x - hx) < cw / 2;
		if (drawers) {
			[[0.09, 0.3], [0.39, 0.25], [0.64, 0.18]].forEach(([y, h]) => {
				rb(b, front, [x, y + h / 2, D - 0.03], cw / 2 - 0.002, h / 2 - 0.002, 0.009, 0.003);
				handle(b, hs, x, y + h - 0.045, D - 0.021, 'x', 0.14);
			});
		} else {
			rb(b, front, [x, 0.09 + (H - 0.12) / 2, D - 0.03], cw / 2 - 0.002, (H - 0.12) / 2 - 0.002, 0.009, 0.003);
			handle(b, hs, x + (c % 2 ? -1 : 1) * (cw / 2 - 0.035), H - 0.14, D - 0.021, 'y');
		}
	}
	// The worktop, in four pieces round the bowl; the bowl itself, its flange, the waste, the tap.
	const T = 0.015, ty = H - T;
	for (const [x0, x1, z0, z1] of [[-w / 2 - 0.005, sx - sw, 0, D + 0.012], [sx + sw, w / 2 + 0.005, 0, D + 0.012], [sx - sw, sx + sw, 0, sz0], [sx - sw, sx + sw, sz1, D + 0.012]])
		if (x1 - x0 > 0.004) rb(b, top, [(x0 + x1) / 2, ty, (z0 + z1) / 2], (x1 - x0) / 2, T, (z1 - z0) / 2, 0.004);
	const by = H - 0.19;
	bx(b, METAL.steel, [sx, by + 0.004, (sz0 + sz1) / 2], sw, 0.004, (sz1 - sz0) / 2, 'y-');
	for (const k of [-1, 1]) {
		bx(b, METAL.steel, [sx + k * (sw - 0.003), (by + H) / 2, (sz0 + sz1) / 2], 0.003, (H - by) / 2, (sz1 - sz0) / 2);
		bx(b, METAL.steel, [sx, (by + H) / 2, k < 0 ? sz0 + 0.003 : sz1 - 0.003], sw, (H - by) / 2, 0.003);
		rb(b, METAL.steel, [sx + k * sw, H + 0.001, (sz0 + sz1) / 2], 0.012, 0.002, (sz1 - sz0) / 2 + 0.012, 0.002);
		rb(b, METAL.steel, [sx, H + 0.001, k < 0 ? sz0 : sz1], sw + 0.012, 0.002, 0.012, 0.002);
	}
	tn(b, METAL.chrome, [sx, by + 0.008, (sz0 + sz1) / 2], [[0.03, 0.002], [0.026, 0.0], [0.006, 0.0], [0, -0.004]], 14);
	tn(b, METAL.chrome, [sx, H, 0.075], [[0.024, 0], [0.024, 0.012], [0.014, 0.02], [0.014, 0.05]], 14);
	tb(b, METAL.chrome, [[sx, H + 0.04, 0.075], [sx, H + 0.27, 0.075], [sx, H + 0.31, 0.11], [sx, H + 0.31, 0.2], [sx, H + 0.27, 0.235]], 0.011, 10);
	rb(b, METAL.chrome, [sx + 0.05, H + 0.07, 0.075], 0.035, 0.006, 0.008, 0.003);
	// The hob: gas rings on a glass plate with cast-iron pan supports and knobs, or an induction plate's printed rings.
	rb(b, CERAMIC.black, [hx, H + 0.004, D / 2 - 0.02], 0.29, 0.004, 0.22, 0.003);
	for (const k of [-1, 1]) {
		const cx = hx + k * 0.14, cz = D / 2 - 0.03;
		if (o.gas !== false) {
			tn(b, METAL.iron, [cx, H + 0.008, cz], [[0.02, 0], [0.045, 0.004], [0.045, 0.012], [0.03, 0.016], [0, 0.016]], 16);
			for (let i = 0; i < 4; i++) rb(b, METAL.iron, [cx + Math.cos(i * 1.571 + 0.785) * 0.075, H + 0.022, cz + Math.sin(i * 1.571 + 0.785) * 0.075], 0.006 + 0.03 * Math.abs(Math.cos(i * 1.571 + 0.785)), 0.006, 0.006 + 0.03 * Math.abs(Math.sin(i * 1.571 + 0.785)), 0.003);
			tn(b, METAL.iron, [cx, H + 0.016, cz], [[0.1, 0], [0.1, 0.008], [0.092, 0.008], [0.092, 0]], 20);
			within(b, [translation(cx, H - 0.075, D - 0.018), rotation('x', Math.PI / 2)], () => tn(b, PLASTIC.black, [0, 0, 0], [[0.02, 0], [0.018, 0.022], [0, 0.024]], 14));
		} else tn(b, PLASTIC.grey, [cx, H + 0.0085, cz], [[0.085, 0], [0.085, 0.0004], [0.08, 0.0004], [0.08, 0]], 24);
	}
	// The splashback, the wall cupboards either side of the extractor, a strip light under them.
	const win = o.window ?? [9, 9], clear = (x0: number, x1: number): [number, number][] => [[x0, Math.min(x1, win[0] - 0.06)], [Math.max(x0, win[1] + 0.06), x1]];
	for (const [x0, x1] of clear(-w / 2, w / 2)) if (x1 - x0 > 0.02) bx(b, o.tile ?? [ROOM.TILE, 3], [(x0 + x1) / 2, H + 0.29, 0.005], (x1 - x0) / 2, 0.29, 0.005);
	if (o.wall !== false) {
		const hood = 0.33;
		for (const [x0, x1] of [...clear(-w / 2, hx - hood), ...clear(hx + hood, w / 2)])
			if (x1 - x0 > 0.2) within(b, translation((x0 + x1) / 2, 0, 0), () => cabinet(b, { w: x1 - x0, h: 0.6, d: 0.34, y: 1.45, skin: front, cols: Math.max(1, Math.round((x1 - x0) / 0.42)), handle: hs, solid: false }));
		rb(b, METAL.steel, [hx, 1.52, 0.24], hood - 0.01, 0.04, 0.24, 0.008);
		rb(b, METAL.steel, [hx, 1.8, 0.14], 0.14, 0.25, 0.13, 0.006);
		bx(b, SHADE.strip, [hx, 1.478, 0.3], 0.1, 0.002, 0.03);
		glow(b, [(sx + hx) / 2, 1.35, 0.32], [0.85, 0.8, 0.7], 2.3);
	}
	// In use: a rack of washed dishes by the sink, a sponge and soap, a board and a knife, a kettle, a pan and a pot on
	// the hob, a jar of ladles and spatulas, bottles of oil and soy.
	if (!o.tidy) {
		// (Each thing takes the first free stretch of worktop that is long enough for it.)
		const free: [number, number][] = (sx < hx ? [[-w / 2, sx - sw - 0.03], [sx + sw + 0.03, hx - 0.31], [hx + 0.31, w / 2]] : [[-w / 2, hx - 0.31], [hx + 0.31, sx - sw - 0.03], [sx + sw + 0.03, w / 2]]);
		const place = (need: number): number | null => {
			const span = free.find(([a, c]) => c - a >= need);
			if (!span) return null;
			span[0] += need;
			return span[0] - need / 2;
		};
		const rack = place(0.44), board = place(0.38), kx = place(0.18), ux = place(0.3);
		if (rack !== null) dishRack(b, rack, H, 0.3, 4 + Math.floor(rnd() * 3));
		rb(b, PLASTIC.yellow, [sx + sw - 0.05, H + 0.015, sz1 + 0.06], 0.04, 0.012, 0.028, 0.006);
		rb(b, PLASTIC.green, [sx + sw - 0.05, H + 0.03, sz1 + 0.06], 0.04, 0.004, 0.028, 0.003);
		bottle(b, sx - sw + 0.04, H, sz1 + 0.07, 0.025, 0.17, PLASTIC.orange, PLASTIC.white);
		tn(b, METAL.steel, [hx - 0.14, H + 0.03, D / 2 - 0.03], [[0.09, 0], [0.105, 0.012], [0.11, 0.05], [0.106, 0.05], [0.1, 0.014], [0, 0.012]], 22);
		lean(b, hx - 0.14, H + 0.07, D / 2 - 0.03, 0.7, 0, () => rb(b, PLASTIC.black, [0, 0, 0.2], 0.012, 0.008, 0.09, 0.006));
		tn(b, METAL.steel, [hx + 0.14, H + 0.03, D / 2 - 0.03], [[0.085, 0], [0.09, 0.008], [0.09, 0.1], [0.094, 0.104], [0.06, 0.112], [0.012, 0.116], [0.014, 0.135], [0, 0.137]], 22);
		for (const k of [-1, 1]) tb(b, METAL.steel, [[hx + 0.14 + k * 0.09, H + 0.11, D / 2 - 0.055], [hx + 0.14 + k * 0.12, H + 0.115, D / 2 - 0.03], [hx + 0.14 + k * 0.09, H + 0.11, D / 2 - 0.005]], 0.005, 6);
		if (ux !== null) {
			tn(b, CERAMIC.stone, [ux - 0.08, H, 0.1], [[0.04, 0], [0.05, 0.01], [0.05, 0.13], [0.045, 0.13], [0.043, 0.015], [0, 0.012]], 16);
			for (let k = 0; k < 4; k++) {
				const a = k * 1.7, end: Vec3 = [ux - 0.08 + Math.cos(a) * 0.05, H + 0.25 + 0.03 * k, 0.1 + Math.sin(a) * 0.04];
				rod(b, k % 2 ? WOOD.pine : METAL.steel, [ux - 0.08 + Math.cos(a) * 0.015, H + 0.02, 0.1], end, 0.005, 6);
				if (k % 2) rb(b, WOOD.pine, [end[0], end[1] + 0.03, end[2]], 0.025, 0.035, 0.004, 0.003);
				else tn(b, METAL.steel, [end[0], end[1] - 0.005, end[2]], [[0.008, 0], [0.035, 0.012], [0.035, 0.022], [0, 0.03]], 12);
			}
			bottle(b, ux + 0.02, H, 0.08, 0.03, 0.24, CERAMIC.glass, PLASTIC.yellow, [ROOM.PAPER, 9]);
			bottle(b, ux + 0.09, H, 0.085, 0.027, 0.2, CERAMIC.tenmoku, PLASTIC.red, PAPER.page);
		}
		if (board !== null) put(b, board, H, 0.36, 0.2, () => {
			rb(b, WOOD.pine, [0, 0.009, 0], 0.16, 0.009, 0.1, 0.005);
			rb(b, METAL.steel, [0.03, 0.02, 0.02], 0.085, 0.001, 0.018, 0.0005);
			rb(b, PLASTIC.black, [-0.11, 0.024, 0.02], 0.05, 0.008, 0.012, 0.005);
			ball(b, LEAF.mandarin, [-0.06, 0.05, -0.05], 0.034, 0.03, 0.034);
		});
		if (kx !== null) kettle(b, kx, H, 0.14);
		hung(b, CLOTH.towel, sx, 0.2, H - 0.16, D, 0.3, 0.1, 2);
	}
	block(b, -w / 2, w / 2, 0, D + 0.02);
}

/** A rack of washed dishes: a wire basket, plates standing in it, bowls and cups upside down. */
export function dishRack(b: MeshBuilder, x: number, y: number, z: number, n = 5) {
	const hw = 0.19, hd = 0.14;
	for (const yy of [0.015, 0.1]) for (const k of [-1, 1]) {
		rod(b, METAL.chrome, [x - hw, y + yy, z + k * hd], [x + hw, y + yy, z + k * hd], 0.003, 5);
		rod(b, METAL.chrome, [x + k * hw, y + yy, z - hd], [x + k * hw, y + yy, z + hd], 0.003, 5);
	}
	for (const kx of [-1, 1]) for (const kz of [-1, 1]) rod(b, METAL.chrome, [x + kx * hw, y, z + kz * hd], [x + kx * hw, y + 0.1, z + kz * hd], 0.003, 5);
	for (let k = 0; k < 9; k++) rod(b, METAL.chrome, [x - hw + (2 * hw * (k + 0.5)) / 9, y + 0.015, z - hd], [x - hw + (2 * hw * (k + 0.5)) / 9, y + 0.015, z + hd], 0.002, 4);
	rb(b, PLASTIC.grey, [x, y + 0.004, z], hw + 0.015, 0.004, hd + 0.015, 0.003);
	for (let k = 0; k < n; k++)
		within(b, [translation(x - hw + 0.04 + k * 0.034, y + 0.105, z - 0.03), rotation('z', Math.PI / 2 - 0.18)], () => plate(b, 0, 0, 0, 0.095, k % 3 === 2 ? CERAMIC.blueWhite : CERAMIC.white));
	within(b, [translation(x + hw - 0.07, y + 0.085, z + 0.06), rotation('x', Math.PI)], () => bowl(b, 0, 0, 0, 0.06, 0.06, CERAMIC.stone));
	within(b, [translation(x + hw - 0.07, y + 0.11, z - 0.06), rotation('x', Math.PI)], () => mug(b, 0, 0, 0, CERAMIC.mustard, null));
	tn(b, CERAMIC.white, [x - hw + 0.04, y + 0.02, z + hd - 0.03], [[0.025, 0], [0.028, 0.1], [0.024, 0.1], [0.022, 0.01]], 10);
	for (let k = 0; k < 4; k++) rod(b, k < 2 ? WOOD.ebony : METAL.steel, [x - hw + 0.04, y + 0.03, z + hd - 0.03], [x - hw + 0.03 + k * 0.008, y + 0.21, z + hd - 0.04 + k * 0.006], 0.0028, 4);
}

/** An electric kettle. */
export function kettle(b: MeshBuilder, x: number, y: number, z: number, s: Skin = METAL.steel) {
	tn(b, PLASTIC.black, [x, y, z], [[0.075, 0], [0.075, 0.018]], 20);
	tn(b, s, [x, y + 0.018, z], [[0.07, 0], [0.074, 0.01], [0.062, 0.17], [0.05, 0.19], [0.012, 0.2], [0.014, 0.215], [0, 0.217]], 20);
	tb(b, PLASTIC.black, [[x + 0.06, y + 0.17, z], [x + 0.115, y + 0.16, z], [x + 0.12, y + 0.07, z], [x + 0.07, y + 0.05, z]], 0.011, 8);
	tb(b, s, [[x - 0.055, y + 0.16, z], [x - 0.085, y + 0.185, z]], [0.016, 0.01], 8);
}
/** A rice cooker with its little display. */
export function riceCooker(b: MeshBuilder, x: number, y: number, z: number, yaw = 0, s: Skin = PLASTIC.white) {
	put(b, x, y, z, yaw, () => {
		tn(b, s, [0, 0, 0], [[0.11, 0], [0.125, 0.02], [0.13, 0.13], [0.115, 0.185], [0.06, 0.205], [0, 0.207]], 24, { sz: 1.1 });
		rb(b, PLASTIC.grey, [0, 0.16, 0.125], 0.05, 0.02, 0.012, 0.006);
		lean(b, 0, 0.085, 0.142, 0, 0.08, () => card(b, screen(5), [0, 0, 0], 0.035, 0.014));
		tb(b, s, [[-0.06, 0.2, 0], [0, 0.24, 0], [0.06, 0.2, 0]], 0.008, 6);
	});
}
/** A microwave oven facing +z. */
export function microwave(b: MeshBuilder, x: number, y: number, z: number, yaw = 0, s: Skin = PLASTIC.white) {
	put(b, x, y, z, yaw, () => {
		rb(b, s, [0, 0.14, 0], 0.24, 0.14, 0.18, 0.012);
		rb(b, PLASTIC.black, [-0.05, 0.14, 0.181], 0.165, 0.11, 0.002, 0.002);
		bx(b, CERAMIC.glass, [-0.05, 0.14, 0.1835], 0.14, 0.085, 0.0005);
		rb(b, s, [0.115, 0.14, 0.19], 0.008, 0.1, 0.01, 0.005);
		card(b, screen(5), [0.185, 0.22, 0.1815], 0.035, 0.014);
		for (let k = 0; k < 2; k++) within(b, [translation(0.185, 0.14 - k * 0.07, 0.181), rotation('x', Math.PI / 2)], () => tn(b, PLASTIC.grey, [0, 0, 0], [[0.022, 0], [0.02, 0.014], [0, 0.016]], 14));
	});
}
/** A fridge-freezer against z = 0: two doors with long handles, magnets and notes on the upper one. */
export function fridge(b: MeshBuilder, o: { w?: number; h?: number; d?: number; skin?: Skin; notes?: boolean; solid?: boolean } = {}) {
	const w = o.w ?? 0.6, h = o.h ?? 1.7, d = o.d ?? 0.62, s = o.skin ?? METAL.enamel, split = h * 0.62;
	rb(b, s, [0, h / 2 + 0.01, (d - 0.05) / 2], w / 2, h / 2 - 0.01, (d - 0.05) / 2, 0.012, 0.9);
	rb(b, s, [0, 0.03 + (split - 0.03) / 2, d - 0.025], w / 2 - 0.002, (split - 0.03) / 2 - 0.003, 0.025, 0.012);
	rb(b, s, [0, (split + h) / 2 + 0.005, d - 0.025], w / 2 - 0.002, (h - split) / 2 - 0.006, 0.025, 0.012);
	for (const [y0, y1] of [[split - 0.45, split - 0.08], [split + 0.07, split + 0.36]]) {
		rod(b, METAL.steel, [-w / 2 + 0.05, y0, d + 0.03], [-w / 2 + 0.05, y1, d + 0.03], 0.008, 8);
		for (const y of [y0 + 0.02, y1 - 0.02]) rod(b, METAL.steel, [-w / 2 + 0.05, y, d], [-w / 2 + 0.05, y, d + 0.03], 0.006, 6);
	}
	if (o.notes !== false) {
		const tones = [PAPER.note, PAPER.page, PAPER.calendar, PAPER.note, art(9)];
		for (let k = 0; k < 5; k++) {
			const x = -0.08 + 0.13 * (k % 3) + 0.02 * Math.sin(k * 5), y = split + 0.2 + 0.2 * Math.floor(k / 3) + 0.03 * Math.cos(k * 3);
			card(b, tones[k], [x, y, d + 0.0012], k === 2 ? 0.07 : 0.045, k === 2 ? 0.09 : 0.05);
			ball(b, [PLASTIC.red, PLASTIC.blue, PLASTIC.yellow, PLASTIC.green][k % 4], [x, y + (k === 2 ? 0.08 : 0.04), d + 0.004], 0.009, 0.009, 0.004, 1);
		}
	}
	if (o.solid !== false) block(b, -w / 2, w / 2, 0, d);
}

// -- the bathroom -------------------------------------------------------------------------------------------------------------

/** A bath tub against z = 0, `w` long along x: a rounded acrylic shell, hollow, with a mixer and a hand shower on its rail. */
export function bathTub(b: MeshBuilder, w = 1.1, d = 0.7, h = 0.52) {
	const s = CERAMIC.acrylic, t = 0.045;
	for (const k of [-1, 1]) {
		rb(b, s, [k * (w / 2 - t / 2), h / 2, d / 2], t / 2, h / 2, d / 2, 0.015);
		rb(b, s, [0, h / 2, k < 0 ? t / 2 : d - t / 2], w / 2 - t, h / 2, t / 2, 0.015);
	}
	bx(b, s, [0, 0.06, d / 2], w / 2 - t, 0.06, d / 2 - t);
	bx(b, FILL.water, [0, h - 0.12, d / 2], w / 2 - t, 0.002, d / 2 - t);
	tn(b, METAL.chrome, [w / 2 - 0.2, h, 0.06], [[0.02, 0], [0.02, 0.05], [0.012, 0.06]], 12);
	tb(b, METAL.chrome, [[w / 2 - 0.2, h + 0.05, 0.06], [w / 2 - 0.2, h + 0.09, 0.08], [w / 2 - 0.2, h + 0.08, 0.17]], 0.012, 8);
	rod(b, METAL.chrome, [w / 2 - 0.06, h + 0.25, 0.03], [w / 2 - 0.06, h + 1.05, 0.03], 0.009, 8);
	lean(b, w / 2 - 0.06, h + 0.95, 0.05, 0, 0.9, () => { rod(b, PLASTIC.white, [0, 0, 0], [0, 0.16, 0], 0.012, 8); tn(b, PLASTIC.white, [0, 0.15, 0], [[0.02, 0], [0.045, 0.02], [0.045, 0.03], [0, 0.03]], 14); });
	tb(b, METAL.chrome, Array.from({ length: 9 }, (_, i) => [w / 2 - 0.08 - 0.1 * Math.sin((i / 8) * Math.PI), h + 0.92 - (i / 8) * 0.86, 0.04 + 0.05 * Math.sin((i / 8) * Math.PI)] as Vec3), 0.006, 6);
	block(b, -w / 2, w / 2, 0, d);
}
/** A wash basin on a small cupboard against z = 0, a mirror over it, a tumbler and brushes. */
export function washBasin(b: MeshBuilder, w = 0.6) {
	cabinet(b, { w, h: 0.74, d: 0.42, skin: WOOD.white, cols: 2, plinth: 0.07, handle: METAL.chrome, knobs: true });
	rb(b, CERAMIC.acrylic, [0, 0.76, 0.22], w / 2 + 0.01, 0.02, 0.23, 0.012);
	tn(b, CERAMIC.acrylic, [0, 0.775, 0.24], [[0.17, 0.006], [0.165, 0.008], [0.12, -0.02], [0.04, -0.035], [0, -0.036]], 24, { sz: 0.75 });
	tn(b, METAL.chrome, [0, 0.74, 0.24], [[0.018, 0.001], [0, 0.0]], 10);
	tn(b, METAL.chrome, [0, 0.78, 0.06], [[0.018, 0], [0.016, 0.04], [0.01, 0.05]], 12);
	tb(b, METAL.chrome, [[0, 0.82, 0.06], [0, 0.9, 0.07], [0, 0.9, 0.14], [0, 0.87, 0.16]], 0.009, 8);
	rb(b, WOOD.white, [0, 1.42, 0.05], w / 2, 0.34, 0.05, 0.006);
	bx(b, [ROOM.MIRROR, 0], [0, 1.42, 0.101], w / 2 - 0.02, 0.32, 0.001);
	tn(b, PLASTIC.sky, [w / 2 - 0.08, 0.78, 0.1], [[0.028, 0], [0.032, 0.09], [0.029, 0.09], [0.027, 0.008]], 12);
	for (let k = 0; k < 2; k++) rod(b, k ? PLASTIC.pink : PLASTIC.green, [w / 2 - 0.08, 0.79, 0.1], [w / 2 - 0.1 + k * 0.045, 0.94, 0.09], 0.004, 5);
	bottle(b, -w / 2 + 0.07, 0.78, 0.09, 0.024, 0.15, PLASTIC.white, PLASTIC.teal);
}
/** A toilet against z = 0: the pan, the seat and lid, the cistern with its little basin on top (as Japanese ones have). */
export function toilet(b: MeshBuilder) {
	const s = CERAMIC.white;
	tn(b, s, [0, 0, 0.42], [[0.12, 0], [0.14, 0.06], [0.17, 0.3], [0.19, 0.38], [0.15, 0.38], [0.11, 0.2], [0, 0.18]], 22, { sz: 1.35 });
	tn(b, PLASTIC.white, [0, 0.385, 0.42], [[0.195, 0], [0.2, 0.012], [0.19, 0.024], [0.12, 0.024], [0.12, 0.0]], 22, { sz: 1.35 });
	lean(b, 0, 0.41, 0.17, 0, -1.35, () => soft(b, PLASTIC.white, [0, 0, 0.25], 0.19, 0.012, 0.25, 8, 0.6));
	rb(b, s, [0, 0.62, 0.09], 0.2, 0.24, 0.09, 0.03);
	tn(b, s, [0, 0.862, 0.09], [[0.11, 0.004], [0.1, 0.006], [0.06, -0.01], [0, -0.012]], 16, { sx: 1.5 });
	tb(b, METAL.chrome, [[0, 0.86, 0.03], [0, 0.95, 0.03], [0, 0.95, 0.08]], 0.007, 6);
	rb(b, PLASTIC.white, [0.24, 0.42, 0.42], 0.03, 0.02, 0.12, 0.01);
	block(b, -0.22, 0.22, 0, 0.7);
}

// -- music ----------------------------------------------------------------------------------------------------------------------

/** An upright piano against z = 0, its lid open on the keys, music on the desk; a stool before it. */
export function piano(b: MeshBuilder, s: Skin = WOOD.piano) {
	const w = 1.48;
	rb(b, s, [0, 0.62, 0.14], w / 2, 0.6, 0.14, 0.008);
	rb(b, s, [0, 1.24, 0.15], w / 2 + 0.01, 0.014, 0.16, 0.006);
	for (const k of [-1, 1]) {
		rb(b, s, [k * (w / 2 - 0.02), 0.38, 0.3], 0.02, 0.36, 0.26, 0.006);
		rb(b, s, [k * (w / 2 - 0.05), 0.69, 0.42], 0.05, 0.05, 0.14, 0.01);
		tn(b, s, [k * (w / 2 - 0.05), 0, 0.5], [[0.03, 0], [0.036, 0.04], [0.026, 0.2], [0.03, 0.56], [0.036, 0.62]], 12);
	}
	rb(b, s, [0, 0.6, 0.42], w / 2 - 0.1, 0.03, 0.15, 0.006);
	rb(b, PLASTIC.white, [0, 0.638, 0.44], 0.61, 0.008, 0.0725, 0.002);
	card(b, [ROOM.KEYS, 0], [0, 0.6465, 0.44], 0.61, 0.0725, 'y', 1, true);
	rb(b, CLOTH.burgundy, [0, 0.635, 0.345], 0.61, 0.004, 0.004, 0.002);
	lean(b, 0, 0.66, 0.3, 0, -1.25, () => rb(b, s, [0, 0, 0.07], w / 2 - 0.1, 0.008, 0.07, 0.004));
	rb(b, s, [0, 0.9, 0.286], 0.36, 0.008, 0.012, 0.003);
	lean(b, 0, 0.91, 0.295, 0, -0.16, () => {
		rb(b, s, [0, 0.14, -0.006], 0.36, 0.14, 0.005, 0.003);
		for (const k of [-1, 1]) card(b, PAPER.music, [k * 0.11, 0.15, 0.002], 0.105, 0.145, 'z', 1, true);
	});
	for (let k = -1; k <= 1; k++) {
		rb(b, METAL.gilt, [k * 0.11, 0.07, 0.31], 0.014, 0.006, 0.05, 0.005);
	}
	rb(b, METAL.gilt, [0, 0.11, 0.285], 0.2, 0.05, 0.002, 0.001);
	block(b, -w / 2, w / 2, 0, 0.58);
	put(b, 0, 0, 0.95, 0, () => {
		for (const x of [-1, 1]) for (const z of [-1, 1]) tn(b, s, [x * 0.27, 0, z * 0.14], [[0.016, 0], [0.024, 0.44]], 10);
		rb(b, s, [0, 0.455, 0], 0.32, 0.02, 0.18, 0.008);
		soft(b, CLOTH.blackLeather, [0, 0.49, 0], 0.31, 0.03, 0.17, 10, 0.1);
		block(b, -0.32, 0.32, -0.18, 0.18);
	});
}

/** A prism on a closed outline of (x, z) points, between y0 and y1 (a guitar's body, a palette). */
export function prism(b: MeshBuilder, s: Skin, pts: [number, number][], y0: number, y1: number) {
	const n = pts.length;
	skinned(b, s, (m) => {
		surface(b, n, 1, (u, v) => { const p = pts[Math.round(u * n) % n]; return [p[0], v ? y1 : y0, p[1]]; }, m, { closeU: true, uv: (u, v) => [u * 1.2, v * (y1 - y0)] });
		for (const y of [y0, y1]) for (let k = 0; k < n; k++) { const p = pts[k], q = pts[(k + 1) % n]; b.tri([0, y, 0], [p[0], y, p[1]], [q[0], y, q[1]], m); }
	});
}
/** An acoustic guitar, lying on its back along +z from the origin (the body's tail at z = 0, strings up). */
export function guitar(b: MeshBuilder, top: Skin = WOOD.pine, sides: Skin = WOOD.cherry) {
	const outline: [number, number][] = Array.from({ length: 40 }, (_, i) => {
		const a = (i / 40) * TAU, c = Math.cos(a), sn = Math.sin(a);
		// A lower bout, a waist and an upper bout: the radius as a function of how far along the body.
		const z = 0.245 + 0.245 * -c, half = (0.19 - 0.055 * Math.exp(-Math.pow((z - 0.3) / 0.075, 2)) - 0.045 * Math.max(0, (z - 0.3) / 0.19)) * Math.pow(Math.abs(sn), 0.62) * Math.sign(sn);
		return [half, z - 0.245];
	});
	within(b, translation(0, 0, 0.245), () => {
		prism(b, sides, outline, 0, 0.095);
		prism(b, top, outline.map(([x, z]) => [x * 0.985, z * 0.985] as [number, number]), 0.095, 0.098);
		tn(b, PLASTIC.black, [0, 0.0985, 0.07], [[0, 0], [0.045, 0.0003]], 20);
		tn(b, WOOD.ebony, [0, 0.098, 0.07], [[0.047, 0.0006], [0.058, 0.0006]], 20);
		rb(b, WOOD.ebony, [0, 0.102, -0.11], 0.075, 0.005, 0.014, 0.003);
	});
	rb(b, sides, [0, 0.082, 0.66], 0.024, 0.012, 0.19, 0.008);
	rb(b, WOOD.ebony, [0, 0.097, 0.62], 0.024, 0.003, 0.24, 0.002);
	for (let k = 0; k < 12; k++) bx(b, METAL.steel, [0, 0.1005, 0.86 - 0.725 * (1 - Math.pow(0.9439, k + 1))], 0.024, 0.0006, 0.0008);
	lean(b, 0, 0.085, 0.85, 0, 0.22, () => {
		rb(b, sides, [0, 0, 0.08], 0.034, 0.009, 0.085, 0.006);
		for (let k = 0; k < 6; k++) {
			const x = (k % 2 ? 1 : -1) * 0.04, z = 0.035 + Math.floor(k / 2) * 0.04;
			rod(b, METAL.chrome, [x * 0.7, 0, z], [x * 1.25, 0, z], 0.003, 5);
			tn(b, METAL.chrome, [x * 1.3, -0.006, z], [[0.008, 0], [0.008, 0.012]], 8, { sx: 0.5 });
		}
	});
	for (let k = 0; k < 6; k++) rod(b, METAL.steel, [-0.018 + k * 0.0072, 0.1055, 0.135], [-0.018 + k * 0.0072, 0.1015, 0.86], 0.0006 + (5 - k) * 0.00012, 4);
}
/** A guitar standing on a tubular stand, leaning back. */
export function guitarOnStand(b: MeshBuilder, x: number, z: number, yaw: number, top: Skin = WOOD.pine, sides: Skin = WOOD.cherry) {
	put(b, x, 0, z, yaw, () => {
		for (const k of [-1, 1]) {
			tb(b, METAL.black, [[k * 0.16, 0, 0.12], [0, 0.22, 0], [0, 0.72, -0.1]], 0.009, 8);
			tb(b, METAL.black, [[k * 0.1, 0.16, 0.13], [k * 0.1, 0.13, 0.08], [0, 0.2, 0]], 0.008, 6);
		}
		tb(b, METAL.black, [[0, 0, -0.2], [0, 0.22, 0]], 0.009, 8);
		lean(b, 0, 0.14, 0.02, Math.PI, -Math.PI / 2 + 0.16, () => guitar(b, top, sides));
		block(b, -0.18, 0.18, -0.2, 0.15);
	});
}
/** A guitar amplifier: a covered box, a cloth grille, a row of knobs. */
export function amplifier(b: MeshBuilder, w = 0.5, h = 0.44) {
	rb(b, CLOTH.blackLeather, [0, h / 2 + 0.01, 0.125], w / 2, h / 2, 0.125, 0.02);
	rb(b, CLOTH.grey, [0, h / 2 - 0.02, 0.252], w / 2 - 0.03, h / 2 - 0.06, 0.003, 0.003);
	rb(b, METAL.steel, [0, h - 0.035, 0.252], w / 2 - 0.03, 0.022, 0.003, 0.002);
	for (let k = 0; k < 6; k++) within(b, [translation(-w / 2 + 0.08 + k * ((w - 0.16) / 5), h - 0.035, 0.255), rotation('x', Math.PI / 2)], () => tn(b, PLASTIC.black, [0, 0, 0], [[0.012, 0], [0.01, 0.014], [0, 0.015]], 10));
	tb(b, CLOTH.blackLeather, [[-0.08, h + 0.01, 0.125], [-0.06, h + 0.04, 0.125], [0.06, h + 0.04, 0.125], [0.08, h + 0.01, 0.125]], 0.009, 6);
	for (const x of [-1, 1]) for (const z of [0.03, 0.22]) tn(b, PLASTIC.black, [x * (w / 2 - 0.04), 0, z], [[0.018, 0], [0.018, 0.012]], 8);
	block(b, -w / 2, w / 2, 0, 0.26);
}
/** A record player on a surface: the plinth, a record on the platter, the arm. */
export function turntable(b: MeshBuilder, x: number, y: number, z: number, yaw = 0) {
	put(b, x, y, z, yaw, () => {
		rb(b, WOOD.walnut, [0, 0.03, 0], 0.22, 0.03, 0.18, 0.006);
		tn(b, METAL.alu, [-0.04, 0.06, 0], [[0.15, 0], [0.15, 0.012], [0, 0.012]], 32);
		tn(b, PLASTIC.black, [-0.04, 0.073, 0], [[0.05, 0.0005], [0.148, 0.0005], [0.149, 0]], 36);
		tn(b, PLASTIC.red, [-0.04, 0.0738, 0], [[0, 0], [0.05, 0]], 20);
		tn(b, METAL.chrome, [-0.04, 0.074, 0], [[0.003, 0], [0.003, 0.012], [0, 0.013]], 6);
		tn(b, METAL.alu, [0.16, 0.06, -0.12], [[0.022, 0], [0.022, 0.03], [0.012, 0.035]], 12);
		tb(b, METAL.alu, [[0.16, 0.095, -0.15], [0.16, 0.095, -0.12], [0.12, 0.09, 0.06], [0.09, 0.082, 0.09]], 0.004, 6);
		rb(b, PLASTIC.black, [0.085, 0.082, 0.095], 0.008, 0.005, 0.014, 0.003);
		for (let k = 0; k < 2; k++) tn(b, METAL.alu, [0.17, 0.06, 0.1 + k * 0.04], [[0.012, 0], [0.012, 0.01], [0, 0.011]], 10);
	});
}
/** A row of records standing along x from 0 to `len`: thin sleeves of every colour. */
export function records(b: MeshBuilder, len: number, seed = 1) {
	const rnd = rng(seed);
	for (let x = 0.004; x < len - 0.01;) {
		if (rnd() < 0.04) { x += 0.03; continue; }
		const tilt = (rnd() - 0.5) * 0.06;
		within(b, [translation(x, 0, 0), rotation('z', tilt)], () => bx(b, rnd() < 0.3 ? PAPER.magazine : [ROOM.PAPER, 20 + Math.floor(rnd() * 70)], [0.0016, 0.157, 0.157], 0.0016, 0.157, 0.157));
		x += 0.0042 + rnd() * 0.002;
	}
}
/** A loudspeaker: a veneered box, a woofer and a tweeter. */
export function speaker(b: MeshBuilder, x: number, y: number, z: number, yaw = 0, s: Skin = WOOD.walnut, h = 0.34) {
	put(b, x, y, z, yaw, () => {
		rb(b, s, [0, h / 2, 0], 0.105, h / 2, 0.12, 0.006);
		for (const [cy, r] of [[h * 0.36, 0.07], [h * 0.78, 0.028]]) within(b, [translation(0, cy, 0.121), rotation('x', Math.PI / 2)], () => {
			tn(b, PLASTIC.black, [0, 0, 0], [[r * 1.15, 0], [r * 1.15, 0.004], [r, 0.004], [r * 0.35, -0.012], [0, -0.004]], 22);
		});
	});
}
/** A music stand with a score on it. */
export function musicStand(b: MeshBuilder, x: number, z: number, yaw: number) {
	put(b, x, 0, z, yaw, () => {
		for (let k = 0; k < 3; k++) rod(b, METAL.black, [Math.cos(k * 2.094) * 0.26, 0, Math.sin(k * 2.094) * 0.26], [0, 0.3, 0], 0.007, 6);
		rod(b, METAL.black, [0, 0.28, 0], [0, 1.08, 0], 0.008, 8);
		lean(b, 0, 1.08, 0, 0, -0.3, () => {
			rb(b, METAL.black, [0, 0.15, 0], 0.24, 0.16, 0.003, 0.002);
			rb(b, METAL.black, [0, 0.005, 0.02], 0.24, 0.004, 0.02, 0.002);
			for (const k of [-1, 1]) card(b, PAPER.music, [k * 0.11, 0.16, 0.0045], 0.105, 0.148);
		});
		block(b, -0.12, 0.12, -0.12, 0.12);
	});
}

// -- a painter's things ---------------------------------------------------------------------------------------------------------

/** A stretched canvas standing in the plane z = 0, looking +z, its foot on y = 0: stretcher bars, the cloth's turned edges, the painting. */
export function canvas(b: MeshBuilder, hw: number, hh: number, picture: number) {
	rb(b, CLOTH.canvas, [0, hh, -0.011], hw, hh, 0.011, 0.003);
	card(b, art(picture), [0, hh, 0.0005], hw - 0.002, hh - 0.002);
	for (const k of [-1, 1]) {
		bx(b, WOOD.pine, [k * (hw - 0.02), hh, -0.024], 0.018, hh - 0.004, 0.003);
		bx(b, WOOD.pine, [0, hh + k * (hh - 0.02), -0.024], hw - 0.04, 0.018, 0.003);
	}
}
/** A studio easel with a canvas on it, looking +z. */
export function easel(b: MeshBuilder, picture: number, hw = 0.4, hh = 0.5) {
	const s = WOOD.pine;
	for (const k of [-1, 1]) lean(b, k * 0.3, 0, 0.06, 0, -0.14, () => within(b, rotation('z', k * 0.09), () => rb(b, s, [0, 0.95, 0], 0.02, 0.95, 0.014, 0.004)));
	lean(b, 0, 0, -0.55, 0, 0.3, () => rb(b, s, [0, 0.93, 0], 0.018, 0.93, 0.014, 0.004));
	lean(b, 0, 0, 0.06, 0, -0.14, () => {
		rb(b, s, [0, 1.0, 0.004], 0.022, 1.0, 0.012, 0.004);
		for (const y of [0.35, 1.72]) rb(b, s, [0, y, 0], 0.3 - (y > 1 ? 0.14 : 0), 0.022, 0.012, 0.004);
		rb(b, s, [0, 0.66, 0.045], 0.34, 0.014, 0.04, 0.004);
		rb(b, s, [0, 0.69 + 2 * hh + 0.012, 0.03], 0.06, 0.014, 0.025, 0.004);
		within(b, translation(0, 0.674, 0.045), () => canvas(b, hw, hh, picture));
		// Brushes and a rag on the ledge.
		for (let k = 0; k < 3; k++) rod(b, [WOOD.pine, WOOD.cherry, WOOD.ebony][k], [-0.3 + k * 0.03, 0.682, 0.07 + k * 0.004], [-0.1 + k * 0.03, 0.682, 0.075], 0.004, 5);
		soft(b, CLOTH.canvas, [0.24, 0.69, 0.065], 0.07, 0.014, 0.025, 4, 0.5, 5);
	});
	block(b, -0.35, 0.35, -0.5, 0.2);
}
/** A tube of paint lying along x, squeezed. */
function paintTube(b: MeshBuilder, x: number, y: number, z: number, yaw: number, s: Skin) {
	put(b, x, y, z, yaw, () => within(b, rotation('z', -Math.PI / 2), () => {
		tn(b, METAL.alu, [0, 0, 0], [[0.002, -0.05], [0.012, -0.02], [0.012, 0.03], [0.005, 0.04]], 10, { sx: 1, sz: 0.7 });
		tn(b, s, [0, -0.012, 0], [[0.0125, 0], [0.0125, 0.03]], 10, { sz: 0.7 });
		tn(b, PLASTIC.white, [0, 0.04, 0], [[0.007, 0], [0.007, 0.012], [0, 0.012]], 8);
	}));
}
/** A painter's table: tubes of colour, jars of brushes standing in water, a palette with its heaps, rags, a sketchbook, tape. */
export function paintThings(b: MeshBuilder, w: number, d: number, seed = 2) {
	const rnd = rng(seed), tones = [PLASTIC.red, PLASTIC.blue, PLASTIC.yellow, PLASTIC.green, PLASTIC.orange, PLASTIC.white, PLASTIC.purple, PLASTIC.teal, PLASTIC.brown, PLASTIC.pink];
	for (let k = 0; k < 14; k++) paintTube(b, -w * 0.42 + (k % 7) * 0.05 + 0.01 * rnd(), 0.012, -d * 0.3 + Math.floor(k / 7) * 0.12 + 0.02 * rnd(), 1.4 + rnd() * 0.4, tones[k % 10]);
	// The palette: a board with a thumb hole, heaps of colour round its rim, a mixed patch in the middle.
	put(b, 0.02, 0, d * 0.12, 0.3, () => {
		tn(b, WOOD.ply, [0, 0, 0], [[0, 0.006], [0.19, 0.006], [0.19, 0], [0, 0]], 28, { sz: 0.7 });
		tn(b, PLASTIC.black, [0.12, 0.0062, 0.02], [[0, 0], [0.017, 0]], 10);
		for (let k = 0; k < 9; k++) ball(b, tones[k], [Math.cos(2.2 + k * 0.5) * 0.15, 0.009, Math.sin(2.2 + k * 0.5) * 0.105], 0.016, 0.007, 0.014, 1);
		ball(b, PLASTIC.sky, [-0.02, 0.008, 0.0], 0.05, 0.004, 0.035, 1);
		ball(b, PLASTIC.pink, [0.03, 0.008, -0.03], 0.035, 0.004, 0.03, 1);
		rod(b, WOOD.pine, [-0.2, 0.012, 0.1], [0.05, 0.012, 0.06], 0.004, 5);
	});
	for (let k = 0; k < 3; k++) {
		const x = w * 0.22 + k * 0.1, z = -d * 0.3 + (k % 2) * 0.07;
		tn(b, CERAMIC.glass, [x, 0, z], [[0.035, 0], [0.04, 0.005], [0.04, 0.12], [0.032, 0.13], [0.036, 0.14], [0.03, 0.14]], 14);
		tn(b, k === 1 ? FILL.tea : FILL.water, [x, 0.07, z], [[0, 0], [0.038, 0]], 12);
		for (let i = 0; i < 5; i++) {
			const a = i * 1.3 + k, top: Vec3 = [x + Math.cos(a) * 0.045, 0.24 + 0.05 * rnd(), z + Math.sin(a) * 0.045];
			rod(b, [WOOD.pine, WOOD.cherry, WOOD.ebony][i % 3], [x + Math.cos(a) * 0.012, 0.01, z + Math.sin(a) * 0.012], top, 0.0035, 5);
			tn(b, METAL.steel, top, [[0.0045, -0.02], [0.0045, 0]], 6);
			tn(b, tones[(i + k * 3) % 10], top, [[0.005, 0], [0.007, 0.012], [0.001, 0.03]], 6);
		}
	}
	put(b, -w * 0.25, 0, d * 0.25, -0.2, () => {
		rb(b, bookSkinDark, [0, 0.01, 0], 0.15, 0.01, 0.11, 0.003);
		card(b, art(8), [0, 0.0205, 0], 0.145, 0.105, 'y');
		rod(b, PLASTIC.yellow, [-0.05, 0.026, 0.09], [0.1, 0.026, 0.12], 0.0035, 6);
	});
	for (let k = 0; k < 2; k++) tn(b, k ? PAPER.note : PAPER.shade, [w * 0.38, k * 0.026, d * 0.25], [[0.04, 0], [0.055, 0], [0.055, 0.025], [0.04, 0.025], [0.04, 0]], 18);
	soft(b, CLOTH.canvas, [w * 0.1, 0.02, d * 0.33], 0.09, 0.02, 0.06, 3, 0.5, 6);
	tn(b, METAL.steel, [-w * 0.45, 0, d * 0.3], [[0.03, 0], [0.033, 0.17], [0.012, 0.185], [0.012, 0.2]], 12);
}
const bookSkinDark: Skin = [ROOM.PAPER, 27];

/** Trestles: a pair of timber A-frames a top can lie on, `w` apart. */
export function trestleTable(b: MeshBuilder, w: number, d: number, h = 0.78, top: Skin = WOOD.ply) {
	for (const k of [-1, 1]) {
		const x = k * (w / 2 - 0.2);
		for (const s of [-1, 1]) lean(b, x, 0, d / 2 + s * 0.22, 0, s * -0.26, () => { for (const e of [-1, 1]) rb(b, WOOD.pine, [e * 0.11, (h - 0.03) / 2 / Math.cos(0.26), 0], 0.016, (h - 0.03) / 2 / Math.cos(0.26), 0.012, 0.004, 0.85); rb(b, WOOD.pine, [0, 0.25, 0], 0.11, 0.016, 0.01, 0.004); });
		rb(b, WOOD.pine, [x, h - 0.045, d / 2], 0.14, 0.018, 0.03, 0.004);
	}
	rb(b, top, [0, h - 0.014, d / 2], w / 2, 0.014, d / 2, 0.004);
	block(b, -w / 2, w / 2, 0, d);
}

// -- children -------------------------------------------------------------------------------------------------------------------

/** Building blocks: a tower half built, and the rest strewn about a patch of floor of radius r. */
export function blocks(b: MeshBuilder, x: number, y: number, z: number, r = 0.4, seed = 5) {
	const rnd = rng(seed), tones = [PLASTIC.red, PLASTIC.blue, PLASTIC.yellow, PLASTIC.green, PLASTIC.orange, WOOD.pine];
	for (let k = 0; k < 5; k++) put(b, x + 0.004 * k, y + 0.045 * k, z, rnd() * 0.5, () => rb(b, tones[k % 6], [0, 0.0225, 0], 0.0225, 0.0225, 0.0225, 0.004));
	for (let k = 0; k < 14; k++) {
		const a = rnd() * TAU, d = 0.1 + rnd() * r, long = rnd() < 0.3;
		put(b, x + Math.cos(a) * d, y, z + Math.sin(a) * d, rnd() * 3, () => {
			if (rnd() < 0.2) tn(b, tones[k % 6], [0, 0, 0], [[0.0225, 0], [0.0225, 0.045], [0, 0.045]], 14);
			else rb(b, tones[k % 6], [0, 0.0225, 0], long ? 0.045 : 0.0225, 0.0225, 0.0225, 0.004);
		});
	}
}
/** A toy car. */
export function toyCar(b: MeshBuilder, x: number, y: number, z: number, yaw: number, s: Skin = PLASTIC.red) {
	put(b, x, y, z, yaw, () => {
		rb(b, s, [0, 0.03, 0], 0.035, 0.016, 0.075, 0.012);
		rb(b, s, [0, 0.052, -0.008], 0.03, 0.014, 0.038, 0.012);
		bx(b, PLASTIC.sky, [0, 0.054, -0.008], 0.0305, 0.008, 0.03);
		for (const kx of [-1, 1]) for (const kz of [-1, 1]) within(b, [translation(kx * 0.036, 0.016, kz * 0.045), rotation('z', Math.PI / 2)], () => tn(b, PLASTIC.black, [0, -0.008, 0], [[0, 0], [0.016, 0], [0.016, 0.016], [0, 0.016]], 12));
	});
}
/** A stack of rings on a peg. */
export function ringStack(b: MeshBuilder, x: number, y: number, z: number) {
	tn(b, WOOD.pine, [x, y, z], [[0.06, 0], [0.06, 0.012], [0.012, 0.014], [0.01, 0.2], [0, 0.205]], 16);
	[PLASTIC.red, PLASTIC.orange, PLASTIC.yellow, PLASTIC.green, PLASTIC.blue].forEach((s, k) => {
		const r = 0.055 - k * 0.007, yy = y + 0.014 + k * 0.03;
		tn(b, s, [x, yy, z], [[r * 0.5, 0.004], [r * 0.85, 0], [r, 0.014], [r * 0.85, 0.028], [r * 0.5, 0.024]], 18);
	});
}
/** A wooden train on a loop of track. */
export function toyTrain(b: MeshBuilder, x: number, y: number, z: number, r = 0.32) {
	for (const dr of [-0.016, 0.016]) tb(b, WOOD.pine, Array.from({ length: 33 }, (_, i) => [x + Math.cos((i / 32) * TAU) * (r + dr), y + 0.008, z + Math.sin((i / 32) * TAU) * (r + dr)] as Vec3), 0.004, 5, false);
	for (let k = 0; k < 24; k++) put(b, x + Math.cos((k / 24) * TAU) * r, y, z + Math.sin((k / 24) * TAU) * r, -(k / 24) * TAU, () => bx(b, WOOD.pine, [0, 0.004, 0], 0.03, 0.004, 0.008));
	[PLASTIC.red, PLASTIC.blue, PLASTIC.green].forEach((s, k) => {
		const a = 0.4 + k * 0.26;
		put(b, x + Math.cos(a) * r, y + 0.012, z + Math.sin(a) * r, -a, () => {
			rb(b, s, [0, 0.024, 0], 0.018, 0.014, 0.034, 0.005);
			if (k === 0) { tn(b, PLASTIC.black, [0, 0.038, 0.015], [[0.007, 0], [0.009, 0.02]], 8); rb(b, s, [0, 0.045, -0.018], 0.017, 0.012, 0.014, 0.004); }
			for (const kx of [-1, 1]) for (const kz of [-1, 1]) within(b, [translation(kx * 0.02, 0.008, kz * 0.02), rotation('z', Math.PI / 2)], () => tn(b, WOOD.ebony, [0, -0.003, 0], [[0, 0], [0.009, 0], [0.009, 0.006], [0, 0.006]], 8));
		});
	});
}
/** A school satchel (randoseru): a stiff box of glossy leather with a flap down its front and two straps. */
export function satchel(b: MeshBuilder, x: number, y: number, z: number, yaw: number, s: Skin = PLASTIC.red) {
	put(b, x, y, z, yaw, () => {
		rb(b, s, [0, 0.15, 0], 0.115, 0.15, 0.085, 0.025);
		rb(b, s, [0, 0.17, 0.088], 0.12, 0.145, 0.008, 0.02);
		rb(b, METAL.brass, [0, 0.04, 0.097], 0.016, 0.012, 0.003, 0.002);
		for (const k of [-1, 1]) tb(b, s, [[k * 0.07, 0.28, -0.085], [k * 0.08, 0.16, -0.11], [k * 0.07, 0.04, -0.085]], 0.014, 6);
	});
}
/** A high chair. */
export function highChair(b: MeshBuilder, s: Skin = WOOD.pine) {
	for (const x of [-1, 1]) for (const z of [-1, 1]) tb(b, s, [[x * 0.25, 0, z * 0.25], [x * 0.17, 0.56, z * 0.16]], [0.014, 0.017], 8);
	rb(b, s, [0, 0.56, 0], 0.18, 0.012, 0.17, 0.006);
	rb(b, s, [0, 0.28, 0.17], 0.2, 0.01, 0.05, 0.004);
	lean(b, 0, 0.57, -0.16, 0, -0.1, () => rb(b, s, [0, 0.17, 0], 0.17, 0.17, 0.01, 0.008));
	rb(b, PLASTIC.white, [0, 0.76, 0.2], 0.22, 0.008, 0.11, 0.008);
	for (const x of [-1, 1]) rb(b, s, [x * 0.18, 0.66, 0.05], 0.01, 0.1, 0.012, 0.004);
	soft(b, CLOTH.dots, [0, 0.585, 0], 0.16, 0.015, 0.15, 8, 0.2);
	bowl(b, 0.02, 0.768, 0.2, 0.055, 0.035, PLASTIC.sky);
	block(b, -0.25, 0.25, -0.25, 0.3);
}

// -- laundry and clothes --------------------------------------------------------------------------------------------------------

/**
 * A shirt (or, longer, a coat) on a hanger whose hook is at (x, y, z): the hanger's hook and its shaped shoulders;
 * the body in a front and a back that hang in folds deepening towards the hem; two sleeves hanging from the shoulder
 * seams; a collar turned down round the neck; a placket with its buttons.
 */
export function garment(b: MeshBuilder, s: Skin, x: number, y: number, z: number, w = 0.42, len = 0.62, seed = 0, alongZ = false) {
	within(b, [translation(x, y, z), rotation('y', alongZ ? Math.PI / 2 : 0)], () => {
		tb(b, METAL.chrome, [[0, -0.03, 0], [0, 0, 0], [0.012, 0.014, 0], [0, 0.028, 0], [-0.013, 0.014, 0]], 0.0022, 5, false);
		tb(b, WOOD.pine, [[-w / 2 + 0.01, -0.092, 0], [-w / 4, -0.05, 0], [0, -0.03, 0], [w / 4, -0.05, 0], [w / 2 - 0.01, -0.092, 0]], [0.006, 0.009, 0.011, 0.009, 0.006], 12);
		const fold = (u: number, v: number) => 0.016 * Math.sin(u * 17 + seed) * v + 0.01 * Math.sin(u * 7 - seed * 2 + v * 3) * v * v;
		skinned(b, s, (m) => {
			for (const side of [-1, 1])
				surface(b, 14, 10, (u, v) => {
					// (Shoulders on the hanger, a neck cut out in front, the body a little narrower below them, folds opening to the hem.)
					const k = Math.abs(u - 0.5) * 2, body = 1 - 0.1 * Math.sin(Math.min(1, v * 2.2) * Math.PI * 0.5) + 0.08 * v;
					const neck = side > 0 ? 0.05 * Math.max(0, 1 - k * 4.5) * Math.max(0, 1 - v * 5) : 0;
					return [(u - 0.5) * w * body, -0.03 - k * 0.062 * (1 - v * 0.6) - neck - v * len + 0.015 * Math.sin(u * Math.PI * 3 + seed) * v * v, side * (0.045 * (1 - Math.pow(k, 4)) * (0.5 + 0.5 * v) + fold(u, v) * side * (side > 0 ? 1 : 0.6))];
				}, m, { uv: (u, v) => [u * w, v * len], flip: side < 0 });
			// The sleeves: from the shoulder's end down and a little out, the cuff hanging open.
			for (const e of [-1, 1]) {
				const sl = len * 0.72, top: Vec3 = [e * (w / 2 - 0.012), -0.098, 0];
				b.tube([top, [e * (w / 2 + 0.02), -0.1 - sl * 0.35, 0.006 * Math.sin(seed + e)], [e * (w / 2 + 0.032), -0.1 - sl * 0.75, 0.012], [e * (w / 2 + 0.03), -0.1 - sl, 0.016]], [0.045, 0.043, 0.038, 0.034], 12, m, { exact: false });
			}
		});
		// (the collar's two points and its band; the placket and buttons down the front)
		for (const e of [-1, 1]) lean(b, e * 0.032, -0.052, 0.045, e * 0.5, -0.5, () => rb(b, s, [0, -0.012, 0], 0.03, 0.02, 0.002, 0.0015), e * 0.25);
		tb(b, s, [[-0.045, -0.036, 0.02], [-0.03, -0.03, -0.03], [0.03, -0.03, -0.03], [0.045, -0.036, 0.02]], 0.008, 8, false);
		rb(b, s, [0, -0.09 - len * 0.5, 0.047 + 0.008 * Math.sin(seed)], 0.012, len * 0.46, 0.0012, 0.001);
		for (let k = 0; k < 5; k++) lean(b, 0, -0.1 - (k / 5) * len * 0.9, 0.049 + 0.008 * Math.sin(seed) * (k / 5), 0, Math.PI / 2, () => tn(b, PLASTIC.white, [0, 0, 0], [[0.005, 0], [0.005, 0.0012], [0, 0.0016]], 12));
	});
}
/** A clothes rail on two uprights, `w` wide, with garments hanging from it. */
export function clothesRail(b: MeshBuilder, w: number, garments: Skin[], h = 1.6) {
	for (const k of [-1, 1]) {
		rod(b, METAL.chrome, [k * w / 2, 0.03, 0], [k * w / 2, h, 0], 0.011, 8);
		rod(b, METAL.chrome, [k * w / 2, 0.03, -0.2], [k * w / 2, 0.03, 0.2], 0.011, 8);
		for (const z of [-0.2, 0.2]) ball(b, PLASTIC.black, [k * w / 2, 0.02, z], 0.02, 0.02, 0.02, 1);
	}
	rod(b, METAL.chrome, [-w / 2, h, 0], [w / 2, h, 0], 0.011, 8);
	garments.forEach((s, k) => garment(b, s, -w / 2 + 0.08 + ((w - 0.16) * (k + 0.5)) / garments.length, h - 0.03, 0, 0.4, 0.5 + 0.25 * ((k * 7) % 3) / 2, k * 2.1, true));
	block(b, -w / 2, w / 2, -0.22, 0.22);
}
/** A folding drying rack with towels and clothes over its rails. */
export function dryingRack(b: MeshBuilder, w = 0.8, cloths: Skin[] = [CLOTH.towel, CLOTH.towelBlue, CLOTH.grey, CLOTH.stripeNavy]) {
	for (const k of [-1, 1]) for (const s of [-1, 1]) rod(b, METAL.alu, [k * w / 2, 0, s * 0.3], [k * w / 2, 1.0, -s * 0.22], 0.008, 6);
	const rails: [number, number][] = [[1.0, -0.22], [1.0, 0.22], [0.86, -0.07], [0.86, 0.07], [0.72, -0.14], [0.72, 0.14]];
	rails.forEach(([y, z], k) => {
		rod(b, METAL.alu, [-w / 2, y, z], [w / 2, y, z], 0.006, 6);
		if (k < cloths.length) hung(b, cloths[k], (k % 2 ? 0.1 : -0.12), w * 0.5, y + 0.004, z, 0.32 + 0.08 * (k % 3), 0.28, k * 3);
	});
	block(b, -w / 2, w / 2, -0.3, 0.3);
}

// -- an old couple's things -----------------------------------------------------------------------------------------------------

/** A go board on its feet with a game in progress, and the two bowls of stones. */
export function goBoard(b: MeshBuilder, x: number, z: number, yaw = 0) {
	put(b, x, 0, z, yaw, () => {
		for (const kx of [-1, 1]) for (const kz of [-1, 1]) tn(b, WOOD.pine, [kx * 0.16, 0, kz * 0.17], [[0.02, 0], [0.04, 0.035], [0.03, 0.08], [0.04, 0.1]], 12);
		rb(b, WOOD.pine, [0, 0.165, 0], 0.21, 0.065, 0.225, 0.006);
		card(b, art(14), [0, 0.2305, 0], 0.2, 0.215, 'y');
		const rnd = rng(9);
		for (let k = 0; k < 46; k++) {
			const i = Math.floor(rnd() * 19), j = Math.floor(rnd() * 19);
			tn(b, k % 2 ? CERAMIC.black : CERAMIC.white, [(i - 9) * 0.0205, 0.2308, (j - 9) * 0.022], [[0.0098, 0], [0.008, 0.003], [0, 0.0042]], 9);
		}
		for (const k of [-1, 1]) {
			tn(b, WOOD.cherry, [k * 0.33, 0, 0.12 * k], [[0.045, 0], [0.068, 0.02], [0.07, 0.05], [0.055, 0.075], [0.05, 0.075], [0.062, 0.05], [0.04, 0.012], [0, 0.01]], 18);
			tn(b, k < 0 ? CERAMIC.black : CERAMIC.white, [k * 0.33, 0.045, 0.12 * k], [[0, 0.01], [0.05, 0.0]], 12);
		}
		block(b, -0.22, 0.22, -0.23, 0.23);
	});
}
/** A tea tray: a pot, cups, a caddy, a plate of sweets. */
export function teaSet(b: MeshBuilder, x: number, y: number, z: number, yaw = 0, cups = 2) {
	put(b, x, y, z, yaw, () => {
		rb(b, CERAMIC.blackLacquer, [0, 0.005, 0], 0.19, 0.005, 0.13, 0.004);
		for (const k of [-1, 1]) { rb(b, CERAMIC.redLacquer, [k * 0.19, 0.012, 0], 0.004, 0.012, 0.13, 0.003); rb(b, CERAMIC.redLacquer, [0, 0.012, k * 0.13], 0.19, 0.012, 0.004, 0.003); }
		within(b, translation(-0.09, 0.01, -0.02), () => {
			tn(b, CERAMIC.tenmoku, [0, 0, 0], [[0.035, 0], [0.065, 0.02], [0.07, 0.05], [0.045, 0.085], [0.04, 0.088]], 20);
			tn(b, CERAMIC.tenmoku, [0, 0.086, 0], [[0.042, 0], [0.03, 0.012], [0.008, 0.016], [0.012, 0.03], [0, 0.032]], 16);
			tb(b, CERAMIC.tenmoku, [[0.06, 0.05, 0], [0.095, 0.075, 0], [0.105, 0.085, 0]], [0.013, 0.009, 0.007], 8);
			tb(b, CERAMIC.tenmoku, [[0, 0.055, 0.065], [0, 0.07, 0.15]], [0.011, 0.014], 8);
		});
		for (let k = 0; k < cups; k++) bowl(b, 0.06 + k * 0.085, 0.01, 0.06 - k * 0.03, 0.033, 0.055, CERAMIC.celadon, FILL.tea);
		tn(b, METAL.copper, [0.12, 0.01, -0.075], [[0.032, 0], [0.034, 0.075], [0.03, 0.08], [0.03, 0.09], [0, 0.092]], 14);
	});
}
/** A portable radio with its aerial up. */
export function radio(b: MeshBuilder, x: number, y: number, z: number, yaw = 0) {
	put(b, x, y, z, yaw, () => {
		rb(b, PLASTIC.dark, [0, 0.07, 0], 0.13, 0.07, 0.04, 0.012);
		rb(b, CLOTH.grey, [-0.045, 0.07, 0.0405], 0.07, 0.055, 0.001, 0.001);
		rb(b, METAL.alu, [0.075, 0.1, 0.0405], 0.04, 0.02, 0.001, 0.001);
		for (let k = 0; k < 2; k++) within(b, [translation(0.06 + k * 0.035, 0.045, 0.041), rotation('x', Math.PI / 2)], () => tn(b, METAL.alu, [0, 0, 0], [[0.012, 0], [0.011, 0.01], [0, 0.011]], 10));
		rod(b, METAL.chrome, [0.11, 0.14, -0.02], [0.2, 0.42, -0.04], 0.002, 4);
		tb(b, PLASTIC.dark, [[-0.1, 0.14, 0], [-0.08, 0.17, 0], [0.08, 0.17, 0], [0.1, 0.14, 0]], 0.006, 5);
	});
}
/** A pair of spectacles folded on a surface. */
export function spectacles(b: MeshBuilder, x: number, y: number, z: number, yaw = 0) {
	put(b, x, y, z, yaw, () => {
		for (const k of [-1, 1]) {
			within(b, [translation(k * 0.033, 0.022, 0), rotation('x', Math.PI / 2 - 0.2)], () => tn(b, METAL.gilt, [0, 0, 0], [[0.024, -0.001], [0.026, 0], [0.024, 0.001]], 14, { sz: 0.8 }));
			rod(b, METAL.gilt, [k * 0.06, 0.03, 0.0], [k * 0.05, 0.004, -0.11 + k * 0.01], 0.0012, 4);
		}
		rod(b, METAL.gilt, [-0.008, 0.03, 0.002], [0.008, 0.03, 0.002], 0.0015, 4);
	});
}
/** A walking stick leaning in a corner. */
export function walkingStick(b: MeshBuilder, x: number, z: number, dx = 0.1, dz = 0.1) {
	tb(b, WOOD.cherry, [[x, 0, z], [x + dx, 0.82, z + dz], [x + dx * 1.05, 0.88, z + dz * 1.05], [x + dx * 0.9, 0.91, z + dz * 0.5], [x + dx * 0.7, 0.87, z + dz * 0.1]], 0.011, 8);
	tn(b, PLASTIC.black, [x, 0, z], [[0.014, 0], [0.014, 0.03]], 8);
}
/** An umbrella stand with umbrellas in it. */
export function umbrellaStand(b: MeshBuilder, x: number, z: number, umbrellas: Skin[] = [PLASTIC.clear, CLOTH.navy]) {
	for (const y of [0.02, 0.24, 0.46]) tn(b, METAL.black, [x, y, z], [[0.11, -0.005], [0.115, 0], [0.11, 0.005]], 20);
	for (let k = 0; k < 8; k++) rod(b, METAL.black, [x + Math.cos(k * 0.785) * 0.11, 0.02, z + Math.sin(k * 0.785) * 0.11], [x + Math.cos(k * 0.785) * 0.11, 0.46, z + Math.sin(k * 0.785) * 0.11], 0.003, 5);
	tn(b, METAL.black, [x, 0, z], [[0.115, 0], [0.115, 0.02], [0, 0.02]], 20);
	umbrellas.forEach((s, k) => {
		const a = k * 2.3 + 0.5, bx0 = x + Math.cos(a) * 0.04, bz0 = z + Math.sin(a) * 0.04, tx = x + Math.cos(a) * 0.1, tz = z + Math.sin(a) * 0.1;
		tb(b, s, [[bx0, 0.03, bz0], [(bx0 + tx) / 2, 0.4, (bz0 + tz) / 2], [tx, 0.72, tz]], [0.008, 0.026, 0.018], 10);
		tb(b, PLASTIC.black, [[tx, 0.72, tz], [tx + (tx - bx0) * 0.25, 0.86, tz + (tz - bz0) * 0.25], [tx + (tx - bx0) * 0.5, 0.9, tz + (tz - bz0) * 0.5], [tx + (tx - bx0) * 0.75, 0.86, tz + (tz - bz0) * 0.75]], 0.008, 6);
	});
	block(b, x - 0.12, x + 0.12, z - 0.12, z + 0.12);
}

/** A front-loading washing machine against z = 0. */
export function washingMachine(b: MeshBuilder) {
	rb(b, METAL.enamel, [0, 0.43, 0.3], 0.3, 0.42, 0.29, 0.015, 0.9);
	within(b, [translation(0, 0.4, 0.592), rotation('x', Math.PI / 2)], () => {
		tn(b, PLASTIC.grey, [0, 0, 0], [[0.2, 0], [0.2, 0.012], [0.15, 0.02], [0.15, 0.0]], 28);
		tn(b, CERAMIC.glass, [0, 0.012, 0], [[0, 0.03], [0.1, 0.022], [0.15, 0.0]], 24);
	});
	rb(b, PLASTIC.white, [0, 0.79, 0.593], 0.28, 0.045, 0.004, 0.003);
	within(b, [translation(0.18, 0.79, 0.597), rotation('x', Math.PI / 2)], () => tn(b, PLASTIC.grey, [0, 0, 0], [[0.03, 0], [0.027, 0.018], [0, 0.02]], 18));
	card(b, screen(5), [-0.05, 0.79, 0.598], 0.04, 0.015);
	folded(b, 0, 0.855, 0.3, 0.2, [CLOTH.towel, CLOTH.towelBlue, CLOTH.towel]);
	block(b, -0.3, 0.3, 0, 0.6);
}

/** A book lying open on a surface, or closed. */
export function lyingBook(b: MeshBuilder, x: number, y: number, z: number, yaw: number, n: number, open = false) {
	put(b, x, y, z, yaw, () => {
		if (!open) {
			const t = 0.012, cover: Skin = [ROOM.PAPER, 20 + n];
			for (const y of [0.0012, 2 * t - 0.0012]) bx(b, cover, [0, y, 0], 0.075, 0.0012, 0.105);
			bx(b, cover, [-0.0738, t, 0], 0.0012, t, 0.105);
			bx(b, PAPER.shade, [0.002, t, 0], 0.071, t - 0.0024, 0.1);
			return;
		}
		for (const k of [-1, 1]) {
			lean(b, k * 0.004, 0.004, 0, 0, 0, () => { bx(b, [ROOM.PAPER, 20 + n], [k * 0.075, 0, 0], 0.075, 0.002, 0.108); soft(b, PAPER.page, [k * 0.074, 0.006, 0], 0.07, 0.009, 0.104, 12, 0.0, 4); }, k * -0.06);
			card(b, PAPER.page, [k * 0.074, 0.0162, 0], 0.062, 0.095, 'y');
		}
	});
}

/** Hooks on a rail on the wall behind z = 0 with things hanging from them (bags, a coat, a towel). */
export function coatHooks(b: MeshBuilder, x: number, y: number, things: Skin[], w = 0.6) {
	rb(b, WOOD.oak, [x, y, 0.01], w / 2, 0.035, 0.01, 0.004);
	things.forEach((s, k) => {
		const hx = x - w / 2 + (w * (k + 0.5)) / things.length;
		tb(b, METAL.brass, [[hx, y, 0.02], [hx, y - 0.01, 0.055], [hx, y + 0.02, 0.065]], 0.005, 6);
		if (k % 2) {
			// A cloth bag on its two handles.
			tb(b, s, [[hx - 0.07, y - 0.3, 0.05], [hx, y + 0.01, 0.06], [hx + 0.07, y - 0.3, 0.05]], 0.006, 5);
			within(b, [translation(hx, y - 0.46, 0.055), rotation('x', Math.PI / 2)], () => soft(b, s, [0, 0, 0], 0.16, 0.035, 0.18, 10, 1, 6));
		} else garment(b, s, hx, y - 0.0, 0.075, 0.44, 0.8, k * 3.1);
	});
}
