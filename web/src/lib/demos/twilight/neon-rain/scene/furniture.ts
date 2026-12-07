// What the rooms are furnished with. Each piece is built once as a mesh (and once more coarse, for across the street)
// and then placed by the rooms' furnishers (scene/units.ts), as often as they like: a bed is a frame, a mattress, a
// duvet thrown back and a pillow; a kitchen has a sink with a tap, a hob with pan supports, a kettle. Edges are eased
// and round things are round: nothing here is a bare box.
//
// A piece stands on y = 0, centred on x, its front towards +z. Parts made with a tint weight of 1 take the colour the
// room gives the piece (a sofa's cloth, a door's paint); parts of M.POSTER show the picture the room gives it (a
// screen, a book's cover).

import { M, MeshBuilder } from './mesh';

type RGB = [number, number, number];
type Maker = (b: MeshBuilder, coarse: boolean) => void;
export interface Piece { lod: number; min: number; make: Maker }

const STEEL: RGB = [0.56, 0.57, 0.58], CHROME: RGB = [0.72, 0.73, 0.75], BLACK: RGB = [0.05, 0.05, 0.055], WHITE: RGB = [0.58, 0.58, 0.56], OAK: RGB = [0.42, 0.28, 0.15],
	WALNUT: RGB = [0.2, 0.12, 0.07], PINE: RGB = [0.52, 0.4, 0.24], CREAM: RGB = [0.56, 0.53, 0.46];
const piece = (lod: number, min: number, make: Maker): Piece => ({ lod, min, make });
/** Sides for a round thing: all of them near, fewer far away. */
const n = (c: boolean, fine: number) => (c ? Math.max(5, fine >> 1) : fine);
/** Four round legs under a top w by d, h high. */
const legs = (b: MeshBuilder, w: number, d: number, h: number, r: number, c: boolean, y0 = 0) => {
	for (const x of [-1, 1]) for (const z of [-1, 1]) b.cyl((x * w) / 2, y0, h, (z * d) / 2, r * 0.8, r, n(c, r > 0.02 ? 12 : 8));
};
/** A sheet of cloth hanging in folds: 1 wide, 1 high (its top at y = 1), gathered to `gather` of its width. */
function cloth(b: MeshBuilder, folds: number, gather: number, c: boolean, x0 = -0.5, depth = 0.03): void {
	const cols = c ? folds * 2 : folds * 6, rows = c ? 2 : 6, width = gather;
	const at = (i: number, j: number): [number, number, number] => {
		const s = i / cols, t = j / rows, sway = 1 + 0.25 * Math.sin(t * 2.2 + s * 9);
		return [x0 + s * width + 0.01 * Math.sin(t * 5 + s * 23) * (1 - t), t, depth * Math.sin(s * folds * Math.PI * 2) * (0.6 + 0.4 * (1 - t)) * sway];
	};
	const base = b.vertexCount;
	for (let j = 0; j <= rows; j++) for (let i = 0; i <= cols; i++) {
		const p = at(i, j), px = at(i + 0.2, j), py = at(i, j + 0.2);
		const e1 = [px[0] - p[0], px[1] - p[1], px[2] - p[2]], e2 = [py[0] - p[0], py[1] - p[1], py[2] - p[2]];
		b.vertex(p, [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]], i / cols, 1 - j / rows);
	}
	for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
		const q = base + j * (cols + 1) + i;
		b.tri(q, q + 1, q + cols + 2); b.tri(q, q + cols + 2, q + cols + 1);
		b.tri(q, q + cols + 2, q + 1); b.tri(q, q + cols + 1, q + cols + 2);          // (both faces: seen from the room and the street)
	}
}
/** A row of books standing on a shelf at height y, from x0 to x1. */
function books(b: MeshBuilder, x0: number, x1: number, y: number, z: number, seed: number, c: boolean): void {
	let k = seed * 7.13;
	const next = () => { k = (k * 9301 + 49297) % 233280; return k / 233280; };
	const tones: RGB[] = [[0.45, 0.1, 0.08], [0.1, 0.2, 0.4], [0.5, 0.45, 0.35], [0.12, 0.3, 0.2], [0.55, 0.4, 0.1], [0.08, 0.08, 0.1], [0.5, 0.5, 0.5], [0.4, 0.2, 0.35]];
	for (let x = x0; x < x1 - 0.02; ) {
		const t = c ? 0.12 + next() * 0.1 : 0.018 + next() * 0.03, h = 0.17 + next() * 0.07, lean = !c && next() < 0.08 ? 0.12 : 0;
		if (next() < 0.06) { x += 0.05; continue; }
		const tone = tones[Math.floor(next() * tones.length)], shade = 0.7 + next() * 0.5;
		b.mat([tone[0] * shade, tone[1] * shade, tone[2] * shade], 0.55 + next() * 0.3);
		b.push().translate(x + t / 2, y, z).rotZ(-lean).rbox(0, h / 2, 0, Math.min(t, x1 - x), h, 0.13 + next() * 0.03, 0.003).pop();
		x += t + 0.002 + lean * 0.1;
	}
}

export const FURNITURE: Record<string, Piece> = {
	// -- lamps ----------------------------------------------------------------------------------------------------------
	ceilingLamp: piece(18, 0.004, (b, c) => {
		b.mat(WHITE, 0.5).cyl(0, -0.03, 0, 0, 0.19, 0.19, n(c, 24));
		b.mat([1, 0.96, 0.88], 0.4, 0, M.EMISSIVE, 1).lathe(0, 0, [[0.0, -0.13], [0.09, -0.125], [0.16, -0.09], [0.185, -0.04], [0.18, -0.03]], n(c, 24));
	}),
	pendant: piece(16, 0.004, (b, c) => {
		b.mat(BLACK, 0.5).tube([[0, 0, 0], [0, -0.55, 0]], 0.004, 6).cyl(0, -0.02, 0, 0, 0.04, 0.04, n(c, 12));
		b.mat([0.9, 0.9, 0.9], 0.45, 0.2, M.PLAIN, 1).lathe(0, 0, [[0.03, -0.55], [0.05, -0.6], [0.16, -0.72], [0.19, -0.78], [0.185, -0.78], [0.15, -0.73], [0.04, -0.61]], n(c, 20));
		b.mat([1, 0.9, 0.7], 0.4, 0, M.EMISSIVE).blob(0, -0.7, 0, 0.04, 0.05, 0.04, n(c, 10));
	}),
	batten: piece(18, 0.004, (b, c) => {
		b.mat(WHITE, 0.5, 0.2).rbox(0, -0.02, 0, 1.25, 0.04, 0.16, 0.008);
		b.mat([0.95, 1, 0.97], 0.3, 0, M.EMISSIVE);
		for (const z of [-0.04, 0.04]) b.push().translate(0, -0.055, z).rotZ(Math.PI / 2).cyl(0, -0.58, 0.58, 0, 0.014, 0.014, n(c, 10)).pop();
	}),
	deskLamp: piece(8, 0.012, (b, c) => {
		b.mat(BLACK, 0.4, 0.5).cyl(0, 0, 0.02, 0, 0.08, 0.08, n(c, 16)).tube([[0, 0.02, 0], [0, 0.3, -0.04], [0.02, 0.42, 0.1]], 0.008, n(c, 8));
		b.push().translate(0.02, 0.42, 0.1).rotX(0.9).lathe(0, 0, [[0.02, 0], [0.03, 0.02], [0.07, 0.1], [0.072, 0.11]], n(c, 14)).mat([1, 0.9, 0.7], 0.4, 0, M.EMISSIVE).blob(0, 0.07, 0, 0.025, 0.03, 0.025, 8).pop();
	}),
	// -- a wet night at the door ----------------------------------------------------------------------------------------------
	// An umbrella stand with three wet umbrellas in it, and the water they dripped under it.
	umbrellaStand: piece(9, 0.008, (b, c) => {
		b.mat([0.04, 0.045, 0.05], 0.04).lathe(0.05, 0.02, [[0, 0.003], [0.2, 0.003], [0.26, 0.0025], [0.28, 0.001]], c ? 10 : 24);
		b.mat([0.2, 0.2, 0.21], 0.4, 0.7);
		for (const [x, z] of [[-0.11, -0.11], [0.11, -0.11], [-0.11, 0.11], [0.11, 0.11]]) b.tube([[x, 0.01, z], [x, 0.5, z]], 0.008, c ? 4 : 8);
		for (const y of [0.04, 0.5]) for (const s of [-1, 1]) { b.tube([[-0.11, y, s * 0.11], [0.11, y, s * 0.11]], 0.007, c ? 4 : 8); b.tube([[s * 0.11, y, -0.11], [s * 0.11, y, 0.11]], 0.007, c ? 4 : 8); }
		const tones: RGB[] = [[0.56, 0.58, 0.6], [0.08, 0.1, 0.25], [0.5, 0.08, 0.1]];
		tones.forEach((tone, i) => {
			const x = -0.05 + i * 0.05, z = i % 2 ? 0.04 : -0.04, lean = (i - 1) * 0.07;
			b.push().translate(x, 0.02, z).rotZ(lean).rotX(i === 1 ? 0.06 : -0.05);
			b.mat(tone, 0.25, 0, M.BAG).lathe(0, 0, [[0.006, 0.03], [0.02, 0.12], [0.03, 0.45], [0.024, 0.66], [0.008, 0.72]], c ? 6 : 12);
			b.mat([0.1, 0.1, 0.1], 0.4, 0.5).cyl(0, 0, 0.76, 0, 0.005, 0.005, 6);
			if (!c) b.mat([0.12, 0.07, 0.04], 0.5).tube([[0, 0.72, 0], [0, 0.86, 0], [0.012, 0.9, 0], [0.04, 0.9, 0], [0.055, 0.87, 0]], 0.011, 8, true);
			b.pop();
		});
	}),
	// A coir mat, sodden.
	doorMat: piece(0, 0.008, (b) => { b.mat([0.16, 0.11, 0.07], 0.95, 0, M.FABRIC).rbox(0, 0.008, 0, 0.9, 0.016, 0.55, 0.006); }),
	// -- cloth at the windows -----------------------------------------------------------------------------------------------
	curtain: piece(40, 0.003, (b, c) => {
		// Two curtains drawn back to the sides of a window 1 wide, on a rod with rings.
		b.mat([0.9, 0.9, 0.9], 0.9, 0, M.FABRIC, 1);
		cloth(b, 4, 0.24, c, -0.56); cloth(b, 4, 0.24, c, 0.32);
		b.mat(WALNUT, 0.4, 0.3).push().translate(0, 1.02, 0).rotZ(Math.PI / 2).cyl(0, -0.6, 0.6, 0, 0.012, 0.012, n(c, 8)).pop();
		if (!c) for (const x of [-0.6, 0.6]) b.blob(x, 1.02, 0, 0.022, 0.022, 0.022, 8);
	}),
	curtainShut: piece(40, 0.003, (b, c) => {
		b.mat([0.9, 0.9, 0.9], 0.9, 0, M.FABRIC, 1);
		cloth(b, 7, 0.56, c, -0.56); cloth(b, 7, 0.56, c, 0.0);
		b.mat(WALNUT, 0.4, 0.3).push().translate(0, 1.02, 0).rotZ(Math.PI / 2).cyl(0, -0.6, 0.6, 0, 0.012, 0.012, n(c, 8)).pop();
	}),
	blind: piece(40, 0.003, (b, c) => {
		// A venetian blind, 1 wide and 1 high: slats tilted half open, the head rail, the cords.
		b.mat([0.62, 0.62, 0.58], 0.45, 0.3);
		const slats = c ? 10 : 34;
		for (let i = 0; i < slats; i++) b.push().translate(0, 0.02 + (i * 0.94) / slats, 0).rotX(0.55).bev(0, 0, 0, 1.0, 0.004, c ? 0.07 : 0.026).pop();
		b.rbox(0, 0.985, 0, 1.02, 0.03, 0.04, 0.006);
		if (!c) for (const x of [-0.35, 0.35]) b.mat(WHITE, 0.6).tube([[x, 0.02, 0.012], [x, 0.98, 0.012]], 0.0015, 4);
	}),
	// -- a flat ---------------------------------------------------------------------------------------------------------------
	bed: piece(12, 0.006, (b, c) => {
		// A single bed, its head at -z: a timber frame, a mattress, a duvet thrown back, a pillow.
		b.mat(OAK, 0.5, 0, M.WOOD).rbox(0, 0.2, 0, 1.0, 0.12, 2.02, 0.012).rbox(0, 0.5, -1.0, 1.0, 0.72, 0.045, 0.015);
		legs(b, 0.9, 1.9, 0.15, 0.03, c);
		b.mat([0.56, 0.55, 0.52], 0.85, 0, M.FABRIC).rbox(0, 0.36, 0, 0.96, 0.2, 1.96, 0.05);
		b.mat([0.9, 0.9, 0.9], 0.9, 0, M.FABRIC, 1).blob(0, 0.47, 0.32, 0.5, 0.075, 0.66, n(c, 20), (d) => 1 + 0.06 * Math.sin(d[0] * 9 + d[2] * 5) + 0.05 * Math.sin(d[2] * 13)).blob(0.05, 0.5, -0.3, 0.46, 0.08, 0.16, n(c, 14), (d) => 1 + 0.12 * Math.sin(d[0] * 11));
		b.mat([0.58, 0.58, 0.56], 0.85, 0, M.FABRIC).blob(-0.03, 0.5, -0.74, 0.3, 0.065, 0.18, n(c, 16), (d) => 1 - 0.18 * Math.exp(-8 * (d[0] * d[0] + d[2] * d[2])));
	}),
	futon: piece(12, 0.006, (b, c) => {
		// A futon on the floor: the mattress, the quilt folded half back, a buckwheat pillow.
		b.mat([0.55, 0.54, 0.5], 0.9, 0, M.FABRIC).rbox(0, 0.05, 0, 0.98, 0.09, 1.98, 0.04);
		b.mat([0.9, 0.9, 0.9], 0.9, 0, M.FABRIC, 1).blob(0, 0.13, 0.35, 0.52, 0.06, 0.62, n(c, 20), (d) => 1 + 0.07 * Math.sin(d[0] * 8 + d[2] * 6)).blob(0, 0.17, -0.22, 0.5, 0.07, 0.18, n(c, 14), (d) => 1 + 0.1 * Math.sin(d[0] * 12));
		b.mat([0.5, 0.42, 0.34], 0.9, 0, M.FABRIC).blob(0, 0.13, -0.76, 0.22, 0.06, 0.13, n(c, 14));
	}),
	zabuton: piece(8, 0.012, (b, c) => { b.mat([0.9, 0.9, 0.9], 0.9, 0, M.FABRIC, 1).blob(0, 0.035, 0, 0.3, 0.045, 0.3, n(c, 16), (d) => 0.82 + 0.3 * Math.pow(Math.max(Math.abs(d[0]), Math.abs(d[2])), 4)); }),
	lowTable: piece(10, 0.008, (b, c) => {
		// A round chabudai: a thick top with a rolled edge, four turned legs that fold.
		b.mat(WALNUT, 0.35, 0, M.WOOD).lathe(0, 0, [[0, 0.28], [0.4, 0.28], [0.44, 0.29], [0.45, 0.305], [0.44, 0.32], [0, 0.32]], n(c, 28));
		for (let i = 0; i < 4; i++) { const a = i * 1.5708 + 0.785; b.lathe(Math.cos(a) * 0.3, Math.sin(a) * 0.3, [[0.018, 0], [0.026, 0.04], [0.02, 0.2], [0.03, 0.28]], n(c, 10)); }
	}),
	coffeeTable: piece(10, 0.008, (b, c) => {
		b.mat(OAK, 0.35, 0, M.WOOD).rbox(0, 0.38, 0, 0.95, 0.035, 0.5, 0.012).rbox(0, 0.14, 0, 0.85, 0.02, 0.42, 0.008);
		b.mat(BLACK, 0.4, 0.6); legs(b, 0.85, 0.4, 0.365, 0.014, c);
	}),
	sofa: piece(12, 0.006, (b, c) => {
		// A two-seater: a base on short feet, two seat cushions, two back cushions, rolled arms.
		const cloth_: RGB = [0.9, 0.9, 0.9];
		b.mat(cloth_, 0.9, 0, M.FABRIC, 1).rbox(0, 0.24, 0, 1.5, 0.22, 0.8, 0.05).rbox(0, 0.52, -0.33, 1.5, 0.5, 0.16, 0.06);
		for (const x of [-1, 1]) {
			b.rbox(x * 0.36, 0.42, 0.04, 0.68, 0.16, 0.62, 0.06).rbox(x * 0.36, 0.64, -0.22, 0.66, 0.36, 0.16, 0.07);
			b.rbox(x * 0.81, 0.4, 0, 0.16, 0.5, 0.8, 0.07);
		}
		b.mat(WALNUT, 0.5, 0, M.WOOD); legs(b, 1.4, 0.66, 0.13, 0.025, c);
		if (!c) b.mat([0.5, 0.36, 0.14], 0.9, 0, M.FABRIC).blob(-0.5, 0.62, -0.08, 0.2, 0.17, 0.09, 14, (d) => 0.85 + 0.25 * Math.pow(Math.max(Math.abs(d[0]), Math.abs(d[1])), 3));
	}),
	tv: piece(14, 0.006, (b, c) => {
		// A television on a low board: the screen shows what the room gives it; a set-top box, a console, a remote.
		b.mat(WALNUT, 0.45, 0, M.WOOD).rbox(0, 0.2, 0, 1.3, 0.4, 0.4, 0.012);
		b.mat(BLACK, 0.3, 0.2).rbox(0, 0.86, 0, 0.98, 0.58, 0.035, 0.008).rbox(0, 0.48, 0, 0.3, 0.16, 0.05, 0.01).rbox(0, 0.41, 0, 0.42, 0.016, 0.22, 0.006);
		b.mat([1, 1, 1], 0.2, 0, M.POSTER).box(0, 0.865, 0.019, 0.93, 0.53, 0.001, '+z');
		if (c) return;
		b.mat(BLACK, 0.4, 0.3).rbox(-0.4, 0.425, 0.05, 0.26, 0.045, 0.2, 0.008).rbox(0.42, 0.42, 0.06, 0.16, 0.03, 0.05, 0.006);
		b.mat([0.1, 0.9, 0.3], 0.3, 0, M.EMISSIVE).cyl(-0.3, 0.42, 0.43, 0.151, 0.004, 0.004, 6);
		b.mat([0.1, 0.07, 0.04], 0.6).rbox(-0.325, 0.2, 0.196, 0.62, 0.34, 0.012, 0.004).rbox(0.325, 0.2, 0.196, 0.62, 0.34, 0.012, 0.004);
		b.mat(CHROME, 0.3, 0.9).blob(-0.04, 0.22, 0.206, 0.012, 0.012, 0.008, 8).blob(0.04, 0.22, 0.206, 0.012, 0.012, 0.008, 8);
	}),
	bookshelf: piece(12, 0.006, (b, c) => {
		// 0.9 wide, 1.8 high: five shelves of books, a few lying flat, a gap here and there.
		b.mat(PINE, 0.5, 0, M.WOOD).rbox(-0.44, 0.9, 0, 0.022, 1.8, 0.3, 0.004).rbox(0.44, 0.9, 0, 0.022, 1.8, 0.3, 0.004).rbox(0, 0.9, -0.145, 0.9, 1.8, 0.01, 0.003);
		for (let k = 0; k < 6; k++) b.mat(PINE, 0.5, 0, M.WOOD).rbox(0, 0.04 + k * 0.345, 0, 0.87, 0.022, 0.29, 0.004);
		for (let k = 0; k < 5; k++) books(b, -0.42, 0.42, 0.052 + k * 0.345, 0.02, k + 1, c);
	}),
	wardrobe: piece(12, 0.006, (b, c) => {
		b.mat([0.9, 0.9, 0.9], 0.5, 0, M.WOOD, 1).rbox(0, 0.95, 0, 0.9, 1.86, 0.55, 0.012).rbox(0, 0.03, 0.01, 0.86, 0.06, 0.5, 0.008);
		b.mat([0.75, 0.75, 0.75], 0.45, 0, M.WOOD, 1);
		for (const x of [-0.222, 0.222]) b.rbox(x, 0.97, 0.278, 0.435, 1.78, 0.018, 0.006);
		if (!c) for (const x of [-0.04, 0.04]) b.mat(CHROME, 0.25, 0.9).tube([[x, 0.9, 0.288], [x, 0.9, 0.31], [x, 1.1, 0.31], [x, 1.1, 0.288]], 0.006, 8);
	}),
	tansu: piece(12, 0.006, (b, c) => {
		// A chest of drawers in dark timber with iron fittings.
		b.mat(WALNUT, 0.45, 0, M.WOOD).rbox(0, 0.5, 0, 0.9, 1.0, 0.42, 0.01);
		for (let k = 0; k < 4; k++) {
			b.mat([0.24, 0.14, 0.08], 0.4, 0, M.WOOD).rbox(0, 0.15 + k * 0.235, 0.212, 0.84, 0.21, 0.012, 0.005);
			if (!c) for (const x of [-0.24, 0.24]) b.mat(BLACK, 0.5, 0.7).push().translate(x, 0.15 + k * 0.235, 0.222).rotX(Math.PI / 2).torus(0, 0, 0, 0.028, 0.004, 14, 6).pop();
		}
	}),
	kitchen: piece(14, 0.005, (b, c) => {
		// 1.8 m of kitchen against a wall: units with doors, a steel top, a sink and its tap, a two-ring hob with a kettle
		// on it, a tiled splashback, wall cupboards, a hood with its lamp, a rail of utensils.
		b.mat([0.5, 0.5, 0.47], 0.45).rbox(0, 0.43, 0, 1.8, 0.82, 0.56, 0.01);
		b.mat(BLACK, 0.5).rbox(0, 0.04, 0.02, 1.76, 0.08, 0.5, 0.005);
		b.mat(STEEL, 0.25, 0.95).rbox(0, 0.86, 0.01, 1.82, 0.04, 0.6, 0.008);
		b.mat([0.55, 0.57, 0.55], 0.15, 0, M.TILE).box(0, 1.2, -0.275, 1.8, 0.62, 0.006, '+z');
		b.mat([0.5, 0.5, 0.47], 0.45).rbox(0, 1.85, -0.11, 1.8, 0.62, 0.34, 0.01);
		// The sink: a bowl let into the top, a waste, a swan-neck tap.
		b.mat([0.4, 0.41, 0.42], 0.3, 0.95).rbox(-0.5, 0.872, 0.03, 0.5, 0.018, 0.38, 0.008);
		b.mat([0.3, 0.31, 0.32], 0.35, 0.9).rbox(-0.5, 0.874, 0.03, 0.42, 0.016, 0.3, 0.006);
		b.mat(CHROME, 0.15, 1).cyl(-0.5, 0.882, 0.886, 0.03, 0.025, 0.025, n(c, 12)).tube([[-0.5, 0.88, -0.2], [-0.5, 1.12, -0.2], [-0.5, 1.17, -0.15], [-0.5, 1.15, -0.06], [-0.5, 1.1, -0.04]], 0.011, n(c, 10));
		// The hob.
		b.mat(BLACK, 0.3, 0.4).rbox(0.45, 0.89, 0.03, 0.58, 0.02, 0.4, 0.006);
		for (const x of [0.3, 0.6]) { b.mat([0.1, 0.1, 0.1], 0.6, 0.5).torus(x, 0.905, 0.03, 0.085, 0.008, n(c, 20), 6); if (!c) for (let i = 0; i < 4; i++) { const a = i * 1.5708; b.tube([[x + Math.cos(a) * 0.03, 0.912, 0.03 + Math.sin(a) * 0.03], [x + Math.cos(a) * 0.1, 0.912, 0.03 + Math.sin(a) * 0.1]], 0.005, 6); } }
		b.mat([0.62, 0.62, 0.6], 0.3, 0.9).lathe(0.3, 0.03, [[0.075, 0.92], [0.09, 0.95], [0.085, 1.04], [0.05, 1.09], [0.02, 1.1], [0.0, 1.11]], n(c, 18));
		if (c) return;
		b.mat(BLACK, 0.5).tube([[0.24, 1.07, 0.03], [0.26, 1.16, 0.03], [0.34, 1.16, 0.03], [0.36, 1.07, 0.03]], 0.008, 8).tube([[0.38, 1.02, 0.03], [0.43, 1.06, 0.03]], 0.012, 8, true);
		for (const x of [-0.675, -0.225, 0.225, 0.675]) {
			b.mat([0.56, 0.56, 0.52], 0.4).rbox(x, 0.43, 0.286, 0.43, 0.74, 0.016, 0.006).rbox(x, 1.85, 0.066, 0.43, 0.58, 0.016, 0.006);
			b.mat(CHROME, 0.25, 0.9).tube([[x - 0.06, 0.74, 0.296], [x - 0.06, 0.74, 0.314], [x + 0.06, 0.74, 0.314], [x + 0.06, 0.74, 0.296]], 0.005, 8).tube([[x - 0.06, 1.6, 0.076], [x - 0.06, 1.6, 0.094], [x + 0.06, 1.6, 0.094], [x + 0.06, 1.6, 0.076]], 0.005, 8);
		}
		b.mat(STEEL, 0.3, 0.9).rbox(0.45, 1.5, 0, 0.6, 0.07, 0.48, 0.01);
		b.mat([1, 0.95, 0.85], 0.3, 0, M.EMISSIVE).box(0.45, 1.462, 0.05, 0.4, 0.004, 0.06, '-y');
		b.mat(CHROME, 0.25, 0.9).push().translate(-0.25, 1.36, -0.25).rotZ(Math.PI / 2).cyl(0, -0.5, 0.5, 0, 0.006, 0.006, 8).pop();
		for (let i = 0; i < 4; i++) { const x = -0.6 + i * 0.16; b.mat(STEEL, 0.3, 0.9).tube([[x, 1.355, -0.25], [x, 1.2, -0.25]], 0.004, 6).lathe(x, -0.25, [[0.0, 1.07], [0.03, 1.09], [0.035, 1.13], [0.012, 1.19], [0.004, 1.2]], 10); }
		b.mat([0.5, 0.55, 0.3], 0.5).lathe(-0.82, 0.12, [[0.03, 0.88], [0.032, 1.04], [0.014, 1.09], [0.014, 1.12]], 12);                       // washing-up liquid
		b.mat([0.55, 0.5, 0.2], 0.9, 0, M.FABRIC).rbox(-0.2, 0.89, 0.2, 0.11, 0.03, 0.07, 0.01);                                                // a sponge
	}),
	fridge: piece(14, 0.005, (b, c) => {
		b.mat([0.9, 0.9, 0.9], 0.35, 0.2, M.PLAIN, 1).rbox(0, 0.8, 0, 0.6, 1.58, 0.6, 0.02);
		b.mat([0.8, 0.8, 0.8], 0.35, 0.2, M.PLAIN, 1).rbox(0, 1.25, 0.305, 0.59, 0.66, 0.03, 0.012).rbox(0, 0.46, 0.305, 0.59, 0.88, 0.03, 0.012);
		b.mat(BLACK, 0.5).rbox(0, 0.008, 0, 0.56, 0.016, 0.56, 0.004);
		if (c) return;
		b.mat(CHROME, 0.25, 0.9).tube([[-0.24, 1.0, 0.322], [-0.24, 1.0, 0.345], [-0.24, 1.3, 0.345], [-0.24, 1.3, 0.322]], 0.008, 8).tube([[-0.24, 0.6, 0.322], [-0.24, 0.6, 0.345], [-0.24, 0.85, 0.345], [-0.24, 0.85, 0.322]], 0.008, 8);
		const magnets: RGB[] = [[0.6, 0.1, 0.1], [0.1, 0.3, 0.6], [0.55, 0.5, 0.1]];
		magnets.forEach((tone, i) => b.mat(tone, 0.4).push().translate(0.05 + i * 0.07, 1.3 + (i % 2) * 0.09, 0.321).rotX(Math.PI / 2).cyl(0, 0, 0.006, 0, 0.014, 0.014, 10).pop());
		b.mat([0.56, 0.55, 0.5], 0.7).push().translate(0.1, 1.1, 0.3215).rotZ(0.06).bev(0, 0, 0, 0.12, 0.16, 0.002).pop();                      // a note
		b.mat([0.2, 0.3, 0.2], 0.5).lathe(0.12, -0.05, [[0.04, 1.59], [0.045, 1.72], [0.02, 1.78], [0.02, 1.8]], 12);
	}),
	washer: piece(14, 0.005, (b, c) => {
		// A front-loading washing machine: a porthole with a chrome ring, the drum dark behind glass, a dial, a drawer.
		b.mat(WHITE, 0.35, 0.1).rbox(0, 0.43, 0, 0.6, 0.85, 0.58, 0.02);
		b.mat(CHROME, 0.2, 0.9).push().translate(0, 0.4, 0.292).rotX(Math.PI / 2).torus(0, 0, 0, 0.19, 0.022, n(c, 28), n(c, 10));
		b.mat([0.02, 0.025, 0.03], 0.08, 0.2).lathe(0, 0, [[0, 0.02], [0.1, 0.015], [0.17, 0.0]], n(c, 24)).pop();
		b.mat([0.5, 0.5, 0.48], 0.4).rbox(0, 0.76, 0.292, 0.58, 0.12, 0.012, 0.005);
		if (c) return;
		b.push().translate(0.17, 0.76, 0.298).rotX(Math.PI / 2).mat(CHROME, 0.3, 0.9).lathe(0, 0, [[0.035, 0], [0.035, 0.012], [0.028, 0.025], [0, 0.027]], 16).pop();
		b.mat([0.2, 0.9, 0.5], 0.3, 0, M.EMISSIVE).box(-0.02, 0.76, 0.2985, 0.1, 0.03, 0.001, '+z');
		b.mat([0.56, 0.56, 0.54], 0.4).rbox(-0.2, 0.76, 0.3, 0.14, 0.07, 0.006, 0.003);
	}),
	laundryBasket: piece(8, 0.012, (b, c) => {
		b.mat([0.9, 0.9, 0.9], 0.5, 0, M.PLAIN, 1).lathe(0, 0, [[0.0, 0.01], [0.17, 0.01], [0.2, 0.3], [0.21, 0.31], [0.19, 0.31], [0.165, 0.03], [0.0, 0.025]], n(c, 20));
		b.mat([0.55, 0.55, 0.58], 0.9, 0, M.FABRIC).blob(0.02, 0.3, 0, 0.17, 0.08, 0.16, n(c, 14), (d) => 1 + 0.2 * Math.sin(d[0] * 7) * Math.sin(d[2] * 9));
		b.mat([0.3, 0.2, 0.5], 0.9, 0, M.FABRIC).blob(-0.08, 0.34, 0.05, 0.1, 0.04, 0.12, n(c, 10), (d) => 1 + 0.2 * Math.sin(d[0] * 9));
	}),
	clothesRack: piece(12, 0.006, (b, c) => {
		// A rail on wheels with shirts and a coat on hangers.
		b.mat(CHROME, 0.25, 0.9);
		for (const x of [-0.6, 0.6]) { b.tube([[x, 0.04, -0.22], [x, 0.04, 0.22]], 0.012, n(c, 8), true).tube([[x, 0.04, 0], [x, 1.55, 0]], 0.012, n(c, 8)); if (!c) for (const z of [-0.2, 0.2]) b.mat(BLACK, 0.5).blob(x, 0.02, z, 0.02, 0.02, 0.02, 8).mat(CHROME, 0.25, 0.9); }
		b.tube([[-0.6, 1.55, 0], [0.6, 1.55, 0]], 0.012, n(c, 8));
		const tones: RGB[] = [[0.55, 0.56, 0.58], [0.15, 0.2, 0.35], [0.5, 0.2, 0.15], [0.56, 0.5, 0.4], [0.08, 0.08, 0.09], [0.3, 0.4, 0.3]];
		tones.forEach((tone, i) => {
			const x = -0.48 + i * 0.19;
			if (!c) b.mat(BLACK, 0.4).tube([[x, 1.56, 0], [x, 1.5, 0], [x, 1.47, 0.18], [x, 1.47, -0.18], [x, 1.5, 0]], 0.004, 6);
			b.mat(tone, 0.9, 0, M.FABRIC).push().translate(x, 0, 0).rotY(Math.PI / 2).blob(0, i === 4 ? 1.02 : 1.18, 0, 0.21, i === 4 ? 0.46 : 0.3, 0.035, n(c, 14), (d) => 1 + 0.1 * Math.sin(d[1] * 9 + i) + 0.3 * Math.max(0, d[1]) * Math.abs(d[0])).pop();
		});
	}),
	desk: piece(12, 0.006, (b, c) => {
		// 1.2 by 0.65: a laminate top on steel legs, a pedestal of three drawers, a modesty panel.
		b.mat([0.5, 0.48, 0.44], 0.4).rbox(0, 0.72, 0, 1.2, 0.03, 0.65, 0.008);
		b.mat(STEEL, 0.35, 0.8);
		for (const x of [-0.56, 0.56]) b.rbox(x, 0.36, 0, 0.03, 0.7, 0.05, 0.006).rbox(x, 0.015, 0, 0.04, 0.03, 0.6, 0.006);
		b.rbox(0, 0.45, -0.28, 1.1, 0.3, 0.012, 0.004);
		b.mat([0.46, 0.46, 0.44], 0.45, 0.3).rbox(0.36, 0.38, 0.02, 0.36, 0.58, 0.52, 0.008);
		if (!c) for (let k = 0; k < 3; k++) { b.mat([0.5, 0.5, 0.48], 0.4, 0.3).rbox(0.36, 0.2 + k * 0.185, 0.284, 0.34, 0.17, 0.008, 0.004); b.mat(CHROME, 0.25, 0.9).rbox(0.36, 0.25 + k * 0.185, 0.292, 0.12, 0.012, 0.01, 0.003); }
	}),
	officeChair: piece(10, 0.008, (b, c) => {
		// A swivel chair: a five-star base on castors, a gas column, a seat and a curved back, arms.
		b.mat(BLACK, 0.4, 0.3);
		for (let i = 0; i < 5; i++) { const a = (i / 5) * 6.2832; b.tube([[0, 0.1, 0], [Math.cos(a) * 0.28, 0.06, Math.sin(a) * 0.28]], 0.018, n(c, 8), true); if (!c) b.blob(Math.cos(a) * 0.28, 0.03, Math.sin(a) * 0.28, 0.025, 0.03, 0.025, 8); }
		b.mat(CHROME, 0.2, 0.9).cyl(0, 0.1, 0.42, 0, 0.022, 0.022, n(c, 10));
		b.mat([0.9, 0.9, 0.9], 0.9, 0, M.FABRIC, 1).rbox(0, 0.47, 0.02, 0.46, 0.09, 0.46, 0.04);
		b.push().translate(0, 0.78, -0.21).rotX(-0.12).rbox(0, 0, 0, 0.42, 0.5, 0.07, 0.035).pop();
		b.mat(BLACK, 0.4, 0.3).tube([[0, 0.44, -0.15], [0, 0.5, -0.24], [0, 0.6, -0.23]], 0.016, n(c, 8));
		if (!c) for (const x of [-0.25, 0.25]) b.tube([[x, 0.45, 0.05], [x, 0.66, 0.05]], 0.012, 8).rbox(x, 0.67, 0.03, 0.05, 0.03, 0.24, 0.012);
	}),
	monitor: piece(10, 0.008, (b, c) => {
		// A monitor on its stand with a keyboard and a mouse in front of it; the screen shows what the room gives it.
		b.mat(BLACK, 0.35, 0.2).rbox(0, 0.3, 0, 0.54, 0.33, 0.025, 0.006).cyl(0, 0, 0.012, 0, 0.1, 0.11, n(c, 16)).cyl(0, 0.01, 0.16, 0, 0.02, 0.02, n(c, 10));
		b.mat([1, 1, 1], 0.2, 0, M.POSTER).box(0, 0.305, 0.0135, 0.51, 0.29, 0.001, '+z');
		b.mat([0.12, 0.12, 0.13], 0.5).rbox(0, 0.012, 0.3, 0.42, 0.018, 0.14, 0.005);
		if (c) return;
		b.mat([0.2, 0.2, 0.21], 0.6);
		for (let r = 0; r < 4; r++) for (let k = 0; k < 13; k++) b.rbox(-0.186 + k * 0.031, 0.024, 0.255 + r * 0.03, 0.026, 0.008, 0.025, 0.003);
		b.mat([0.12, 0.12, 0.13], 0.4).blob(0.3, 0.014, 0.31, 0.03, 0.018, 0.05, 10);
	}),
	laptop: piece(7, 0.014, (b) => {
		b.mat([0.5, 0.5, 0.52], 0.35, 0.8).rbox(0, 0.008, 0, 0.32, 0.016, 0.22, 0.005);
		b.push().translate(0, 0.016, -0.11).rotX(-0.3).rbox(0, 0.105, 0, 0.32, 0.21, 0.008, 0.004).mat([1, 1, 1], 0.2, 0, M.POSTER).box(0, 0.105, 0.0045, 0.3, 0.19, 0.001, '+z').pop();
		b.mat([0.12, 0.12, 0.13], 0.5).rbox(0, 0.0165, -0.02, 0.28, 0.002, 0.11, 0.001);
	}),
	papers: piece(6, 0.016, (b) => {
		// A stack of paper, a little fanned; a pen; a mug.
		for (let i = 0; i < 5; i++) b.mat([0.58, 0.58, 0.55], 0.7).push().translate(0, 0.003 + i * 0.004, 0).rotY(i * 0.13 - 0.2).bev(0, 0, 0, 0.21, 0.004, 0.297).pop();
		b.mat([0.1, 0.2, 0.5], 0.4).push().translate(0.05, 0.03, 0.02).rotY(0.6).rotZ(Math.PI / 2).cyl(0, -0.07, 0.07, 0, 0.005, 0.005, 8).pop();
	}),
	mug: piece(5, 0.02, (b, c) => {
		b.mat([0.9, 0.9, 0.9], 0.2, 0, M.PLAIN, 1).lathe(0, 0, [[0.0, 0.004], [0.036, 0.004], [0.04, 0.09], [0.036, 0.09], [0.033, 0.012], [0.0, 0.01]], n(c, 14));
		if (!c) b.push().translate(0.04, 0.05, 0).rotX(Math.PI / 2).torus(0.012, 0, 0, 0.022, 0.006, 12, 6).pop().mat([0.12, 0.07, 0.03], 0.15).cyl(0, 0.07, 0.072, 0, 0.033, 0.033, 12);
	}),
	filing: piece(12, 0.006, (b, c) => {
		b.mat([0.46, 0.47, 0.45], 0.45, 0.4).rbox(0, 0.66, 0, 0.46, 1.32, 0.6, 0.01);
		for (let k = 0; k < 4; k++) {
			b.mat([0.5, 0.51, 0.49], 0.4, 0.4).rbox(0, 0.18 + k * 0.32, 0.302, 0.42, 0.29, 0.01, 0.005);
			if (!c) { b.mat(CHROME, 0.25, 0.9).rbox(0, 0.24 + k * 0.32, 0.312, 0.14, 0.014, 0.014, 0.004); b.mat([0.58, 0.57, 0.52], 0.6).bev(0, 0.14 + k * 0.32, 0.308, 0.08, 0.035, 0.002); }
		}
		if (!c) { b.mat([0.4, 0.3, 0.18], 0.85, 0, M.FABRIC).rbox(0.02, 1.42, 0, 0.36, 0.2, 0.3, 0.01); b.mat([0.5, 0.48, 0.42], 0.7).rbox(-0.03, 1.535, 0.02, 0.3, 0.03, 0.22, 0.004); }
	}),
	copier: piece(14, 0.005, (b, c) => {
		b.mat([0.55, 0.55, 0.53], 0.45).rbox(0, 0.5, 0, 0.62, 0.98, 0.6, 0.02).rbox(0, 1.04, -0.02, 0.6, 0.1, 0.52, 0.015);
		b.mat([0.2, 0.2, 0.22], 0.45).rbox(0, 1.0, 0.24, 0.6, 0.03, 0.14, 0.008);
		for (let k = 0; k < 3; k++) b.mat([0.5, 0.5, 0.48], 0.45).rbox(0, 0.16 + k * 0.2, 0.302, 0.56, 0.17, 0.01, 0.005);
		b.mat([0.5, 0.5, 0.48], 0.5).rbox(0.42, 0.7, 0, 0.24, 0.02, 0.4, 0.006);
		if (c) return;
		b.mat([0.2, 0.7, 0.9], 0.3, 0, M.EMISSIVE).box(-0.12, 1.017, 0.25, 0.16, 0.001, 0.07, '+y');
		b.mat([0.2, 0.9, 0.3], 0.3, 0, M.EMISSIVE).cyl(0.16, 1.015, 1.02, 0.25, 0.012, 0.012, 8);
		b.mat([0.58, 0.58, 0.55], 0.7).bev(0.42, 0.715, 0, 0.2, 0.012, 0.28);
		for (let k = 0; k < 3; k++) b.mat(BLACK, 0.5).rbox(0, 0.2 + k * 0.2, 0.31, 0.16, 0.02, 0.008, 0.003);
	}),
	whiteboard: piece(14, 0.005, (b, c) => {
		// On the wall (its back at z = 0): the board in an aluminium frame, a tray with pens and a wiper.
		b.mat([0.58, 0.58, 0.57], 0.15).rbox(0, 0, 0.012, 1.8, 0.9, 0.012, 0.004);
		b.mat(STEEL, 0.35, 0.8);
		for (const y of [-0.46, 0.46]) b.rbox(0, y, 0.016, 1.84, 0.025, 0.03, 0.006);
		for (const x of [-0.91, 0.91]) b.rbox(x, 0, 0.016, 0.025, 0.94, 0.03, 0.006);
		b.rbox(0, -0.49, 0.05, 1.2, 0.012, 0.07, 0.004);
		if (c) return;
		const pens: RGB[] = [[0.6, 0.08, 0.06], [0.06, 0.1, 0.5], [0.05, 0.05, 0.05]];
		pens.forEach((tone, i) => b.mat(tone, 0.4).push().translate(-0.3 + i * 0.16, -0.475, 0.05).rotZ(Math.PI / 2).cyl(0, -0.06, 0.06, 0, 0.008, 0.008, 8).pop());
		b.mat([0.15, 0.2, 0.4], 0.8, 0, M.FABRIC).rbox(0.35, -0.468, 0.05, 0.13, 0.03, 0.05, 0.008);
		// (what was written: a few strokes of marker)
		for (let i = 0; i < 9; i++) b.mat(pens[i % 3], 0.5).push().translate(-0.6 + (i % 5) * 0.28, 0.25 - Math.floor(i / 5) * 0.3, 0.0185).rotZ(((i * 37) % 11) * 0.05 - 0.25).box(0, 0, 0, 0.16 + (i % 3) * 0.05, 0.008, 0.001, '+z').pop();
	}),
	blackboard: piece(14, 0.005, (b) => {
		b.mat([0.05, 0.12, 0.09], 0.75).rbox(0, 0, 0.012, 2.4, 1.1, 0.012, 0.004);
		b.mat(PINE, 0.5, 0, M.WOOD);
		for (const y of [-0.57, 0.57]) b.rbox(0, y, 0.02, 2.46, 0.04, 0.04, 0.008);
		for (const x of [-1.21, 1.21]) b.rbox(x, 0, 0.02, 0.04, 1.18, 0.04, 0.008);
		b.rbox(0, -0.61, 0.06, 2.3, 0.015, 0.08, 0.005);
		for (let i = 0; i < 12; i++) b.mat([0.55, 0.55, 0.52], 0.9).push().translate(-0.9 + (i % 6) * 0.36, 0.3 - Math.floor(i / 6) * 0.3, 0.0185).rotZ(((i * 29) % 7) * 0.03 - 0.1).box(0, 0, 0, 0.22 + (i % 4) * 0.03, 0.01, 0.001, '+z').pop();
		for (let i = 0; i < 3; i++) b.mat([0.58, 0.58, 0.55], 0.9).push().translate(-0.5 + i * 0.3, -0.595, 0.06).rotZ(Math.PI / 2).cyl(0, -0.035, 0.035, 0, 0.006, 0.006, 8).pop();
	}),
	schoolDesk: piece(10, 0.008, (b, c) => {
		// A pupil's desk and chair: plywood on steel tube, a book and a pencil case left on it.
		b.mat(PINE, 0.4, 0, M.WOOD).rbox(0, 0.7, 0, 0.62, 0.022, 0.42, 0.008).rbox(0, 0.42, 0.52, 0.38, 0.02, 0.36, 0.008);
		b.push().translate(0, 0.66, 0.7).rotX(0.12).rbox(0, 0, 0, 0.36, 0.2, 0.016, 0.008).pop();
		b.mat(STEEL, 0.35, 0.8); legs(b, 0.54, 0.34, 0.69, 0.011, c);
		for (const x of [-0.17, 0.17]) b.tube([[x, 0, 0.36], [x, 0.41, 0.38]], 0.011, n(c, 8)).tube([[x, 0, 0.7], [x, 0.42, 0.68], [x, 0.76, 0.71]], 0.011, n(c, 8));
		if (c) return;
		b.mat(STEEL, 0.35, 0.8).rbox(0, 0.58, 0, 0.5, 0.012, 0.34, 0.004);
		b.mat([0.15, 0.3, 0.5], 0.6).push().translate(-0.1, 0.72, 0.02).rotY(0.2).rbox(0, 0, 0, 0.18, 0.016, 0.25, 0.004).pop();
		b.mat([0.5, 0.15, 0.1], 0.7, 0, M.FABRIC).rbox(0.17, 0.725, -0.05, 0.19, 0.035, 0.06, 0.014);
	}),
	chair: piece(10, 0.008, (b, c) => {
		// A bentwood café chair.
		b.mat(WALNUT, 0.4, 0, M.WOOD).lathe(0, 0, [[0, 0.43], [0.19, 0.43], [0.205, 0.445], [0.19, 0.46], [0, 0.465]], n(c, 20));
		legs(b, 0.3, 0.3, 0.44, 0.016, c);
		b.tube([[-0.16, 0.44, -0.15], [-0.18, 0.75, -0.2], [-0.1, 0.87, -0.22], [0.1, 0.87, -0.22], [0.18, 0.75, -0.2], [0.16, 0.44, -0.15]], 0.014, n(c, 8));
		if (!c) b.tube([[-0.11, 0.46, -0.16], [-0.09, 0.7, -0.2], [0.09, 0.7, -0.2], [0.11, 0.46, -0.16]], 0.01, 8).torus(0, 0.2, 0, 0.17, 0.008, 20, 6);
		b.mat([0.9, 0.9, 0.9], 0.6, 0, M.FABRIC, 1).lathe(0, 0, [[0, 0.475], [0.15, 0.47], [0.17, 0.462]], n(c, 20));
	}),
	cafeTable: piece(10, 0.008, (b, c) => {
		b.mat([0.9, 0.9, 0.9], 0.3, 0, M.WOOD, 1).lathe(0, 0, [[0, 0.7], [0.33, 0.7], [0.35, 0.71], [0.35, 0.725], [0.33, 0.735], [0, 0.735]], n(c, 28));
		b.mat(BLACK, 0.5, 0.6).lathe(0, 0, [[0.22, 0], [0.22, 0.015], [0.06, 0.04], [0.03, 0.07], [0.03, 0.66], [0.08, 0.7]], n(c, 18));
	}),
	diningTable: piece(10, 0.008, (b, c) => {
		b.mat(OAK, 0.35, 0, M.WOOD).rbox(0, 0.71, 0, 0.8, 0.035, 0.8, 0.01);
		b.rbox(0, 0.66, 0.35, 0.68, 0.06, 0.02, 0.006).rbox(0, 0.66, -0.35, 0.68, 0.06, 0.02, 0.006).rbox(0.35, 0.66, 0, 0.02, 0.06, 0.68, 0.006).rbox(-0.35, 0.66, 0, 0.02, 0.06, 0.68, 0.006);
		legs(b, 0.7, 0.7, 0.69, 0.024, c);
	}),
	bin: piece(7, 0.014, (b, c) => {
		b.mat([0.9, 0.9, 0.9], 0.45, 0.3, M.PLAIN, 1).lathe(0, 0, [[0, 0.005], [0.1, 0.005], [0.13, 0.3], [0.135, 0.305], [0.125, 0.305], [0.097, 0.015], [0, 0.012]], n(c, 18));
		b.mat([0.5, 0.5, 0.48], 0.7, 0, M.BAG).blob(0.01, 0.26, 0, 0.1, 0.05, 0.1, n(c, 10), (d) => 1 + 0.25 * Math.sin(d[0] * 11) * Math.sin(d[2] * 8));
	}),
	slippers: piece(5, 0.02, (b) => {
		for (const s of [-1, 1]) { b.mat([0.9, 0.9, 0.9], 0.9, 0, M.FABRIC, 1).blob(s * 0.06, 0.012, 0, 0.045, 0.012, 0.125, 12).blob(s * 0.06, 0.035, 0.05, 0.047, 0.03, 0.07, 12, (d) => (d[2] < -0.3 ? 0.6 : 1)); }
	}),
	rug: piece(0, 0.01, (b) => { b.mat([0.9, 0.9, 0.9], 0.95, 0, M.FABRIC, 1).rbox(0, 0.006, 0, 1.0, 0.012, 1.0, 0.005); }),
	aircon: piece(16, 0.005, (b, c) => {
		// The indoor unit of an air conditioner, high on a wall (its back at z = 0, hanging down from y = 0).
		b.mat(WHITE, 0.4).rbox(0, -0.14, 0.1, 0.8, 0.27, 0.2, 0.04);
		if (c) return;
		b.mat([0.1, 0.1, 0.1], 0.5).push().translate(0, -0.26, 0.15).rotX(0.5).bev(0, 0, 0, 0.7, 0.01, 0.07).pop();
		b.mat([0.2, 0.9, 0.3], 0.3, 0, M.EMISSIVE).cyl(0.33, -0.2, -0.198, 0.2, 0.004, 0.004, 6);
		b.mat([0.5, 0.5, 0.48], 0.6).tube([[0.36, -0.2, 0.03], [0.44, -0.24, 0.02], [0.44, -0.7, 0.02]], 0.014, 8);
	}),
	clock: piece(8, 0.012, (b, c) => {
		// A wall clock (its back at z = 0): ten past ten, more or less.
		b.push().rotX(Math.PI / 2);
		b.mat(BLACK, 0.4).lathe(0, 0, [[0.15, 0], [0.16, 0.012], [0.155, 0.03], [0.14, 0.032]], n(c, 28));
		b.mat([0.58, 0.58, 0.55], 0.5).cyl(0, 0.02, 0.024, 0, 0.142, 0.142, n(c, 28));
		b.pop();
		if (c) return;
		b.mat(BLACK, 0.4);
		for (let i = 0; i < 12; i++) b.push().translate(0, 0, 0.0245).rotZ(i * 0.5236).box(0, 0.125, 0, 0.006, 0.018, 0.001, '+z').pop();
		b.push().translate(0, 0, 0.026).rotZ(1.0).box(0, 0.035, 0, 0.008, 0.07, 0.001, '+z').pop().push().translate(0, 0, 0.027).rotZ(-1.05).box(0, 0.05, 0, 0.005, 0.1, 0.001, '+z').pop();
	}),
	// -- a mahjong parlour ----------------------------------------------------------------------------------------------------
	mahjongTable: piece(12, 0.006, (b, c) => {
		// An automatic table: a deep rim, green baize, the tiles in four walls and four hands, the dice well in the middle.
		b.mat([0.16, 0.1, 0.07], 0.4, 0, M.WOOD).rbox(0, 0.68, 0, 0.92, 0.1, 0.92, 0.02).rbox(0, 0.33, 0, 0.5, 0.62, 0.5, 0.02);
		b.mat([0.05, 0.22, 0.12], 0.95, 0, M.FABRIC).box(0, 0.7305, 0, 0.8, 0.001, 0.8, '+y');
		b.mat(BLACK, 0.3).cyl(0, 0.731, 0.74, 0, 0.07, 0.07, n(c, 20));
		if (c) return;
		for (let s = 0; s < 4; s++) {
			b.push().rotY(s * 1.5708);
			for (let i = 0; i < 17; i++) for (let k = 0; k < 2; k++) b.mat([0.58, 0.56, 0.48], 0.25).rbox(-0.2 + i * 0.025, 0.74 + k * 0.017, 0.22, 0.023, 0.016, 0.032, 0.003);
			for (let i = 0; i < 13; i++) { b.mat([0.58, 0.56, 0.48], 0.25).rbox(-0.15 + i * 0.025, 0.748, 0.33, 0.023, 0.032, 0.016, 0.003); b.mat([0.1, 0.35, 0.2], 0.3).box(-0.15 + i * 0.025, 0.748, 0.3215, 0.021, 0.03, 0.001, '-z'); }
			for (let i = 0; i < 4; i++) b.mat([[0.6, 0.1, 0.1], [0.1, 0.2, 0.6], [0.58, 0.56, 0.5], [0.6, 0.5, 0.1]][i] as RGB, 0.3).push().translate(0.3, 0.733, 0.36).rotY(0.3).rbox(i * 0.007, 0, 0, 0.005, 0.004, 0.06, 0.0015).pop();
			b.pop();
		}
		b.mat([0.58, 0.57, 0.52], 0.3).rbox(0.012, 0.746, 0.008, 0.014, 0.014, 0.014, 0.003).rbox(-0.012, 0.746, -0.006, 0.014, 0.014, 0.014, 0.003);
	}),
	ashtray: piece(5, 0.02, (b, c) => { b.mat([0.25, 0.3, 0.32], 0.1, 0, M.GLASS).lathe(0, 0, [[0, 0.004], [0.05, 0.004], [0.06, 0.03], [0.052, 0.03], [0.045, 0.012], [0, 0.01]], n(c, 14)); if (!c) b.mat([0.58, 0.56, 0.5], 0.8).push().translate(0.01, 0.028, 0).rotY(0.7).rotZ(Math.PI / 2 - 0.2).cyl(0, -0.03, 0.03, 0, 0.004, 0.004, 6).pop(); }),
	// -- a bar ----------------------------------------------------------------------------------------------------------------
	barCounter: piece(18, 0.004, (b, c) => {
		// A metre of bar: a thick top with a bullnose and a brass rail under its edge, a panelled front, a foot rail.
		b.mat([0.3, 0.16, 0.08], 0.25, 0, M.WOOD).rbox(0, 1.06, 0.02, 1.0, 0.07, 0.62, 0.03);
		b.mat([0.14, 0.08, 0.05], 0.45, 0, M.WOOD).rbox(0, 0.52, -0.02, 1.0, 1.02, 0.5, 0.008);
		for (const x of [-0.25, 0.25]) b.mat([0.19, 0.11, 0.06], 0.4, 0, M.WOOD).rbox(x, 0.55, 0.236, 0.42, 0.78, 0.012, 0.006);
		b.mat([0.6, 0.47, 0.2], 0.2, 0.95).push().translate(0, 0.2, 0.34).rotZ(Math.PI / 2).cyl(0, -0.5, 0.5, 0, 0.02, 0.02, n(c, 12), false).pop();
		if (!c) b.tube([[0, 0.2, 0.34], [0, 0.2, 0.24]], 0.012, 8).tube([[0, 0.2, 0.3], [0, 0.02, 0.3]], 0.012, 8);
	}),
	backBar: piece(18, 0.004, (b, c) => {
		// A metre of shelves for the bottles behind the bar: a cupboard below, three lit shelves against a mirror.
		b.mat([0.14, 0.08, 0.05], 0.45, 0, M.WOOD).rbox(0, 0.48, 0, 1.0, 0.94, 0.4, 0.008).rbox(0, 0.97, 0.01, 1.02, 0.04, 0.44, 0.01);
		b.mat([0.5, 0.52, 0.55], 0.04, 1).box(0, 1.65, -0.19, 0.98, 1.24, 0.004, '+z');
		for (let k = 0; k < 3; k++) { b.mat([0.3, 0.16, 0.08], 0.3, 0, M.WOOD).rbox(0, 1.32 + k * 0.36, -0.08, 1.0, 0.025, 0.2, 0.006); b.mat([1, 0.75, 0.4], 0.3, 0, M.EMISSIVE).box(0, 1.305 + k * 0.36, 0.0, 0.96, 0.004, 0.012, '-y'); }
		if (!c) for (const x of [-0.25, 0.25]) { b.mat([0.19, 0.11, 0.06], 0.4, 0, M.WOOD).rbox(x, 0.47, 0.204, 0.46, 0.84, 0.012, 0.006); b.mat([0.6, 0.47, 0.2], 0.25, 0.95).blob(x * 0.2, 0.55, 0.218, 0.012, 0.012, 0.01, 8); }
	}),
	glass: piece(5, 0.02, (b, c) => { b.mat([0.5, 0.55, 0.55], 0.04, 0, M.GLASS).lathe(0, 0, [[0, 0.004], [0.028, 0.004], [0.034, 0.1], [0.031, 0.1], [0.026, 0.012], [0, 0.01]], n(c, 12)); }),
	beerTap: piece(8, 0.012, (b, c) => {
		b.mat(CHROME, 0.15, 1).lathe(0, 0, [[0.05, 0], [0.05, 0.01], [0.025, 0.03], [0.022, 0.3], [0.03, 0.33], [0.0, 0.34]], n(c, 14));
		for (const x of [-0.05, 0.05]) { b.tube([[0, 0.28, 0], [x, 0.3, 0.06], [x, 0.24, 0.09]], 0.009, n(c, 8)); b.mat(BLACK, 0.3).lathe(x, 0.06, [[0.008, 0.31], [0.016, 0.34], [0.014, 0.42], [0.0, 0.43]], n(c, 10)); b.mat(CHROME, 0.15, 1); }
		b.mat(STEEL, 0.3, 0.9).rbox(0, 0.006, 0.1, 0.2, 0.012, 0.1, 0.004);
	}),
	// -- pachinko, laundry, karaoke -----------------------------------------------------------------------------------------
	pachinko: piece(14, 0.005, (b, c) => {
		// A machine: its face (a picture, behind glass) in a chrome surround, lamps over it, the ball tray and the knob.
		b.mat([0.6, 0.45, 0.14], 0.25).rbox(0, 1.1, 0, 0.56, 1.5, 0.36, 0.02);
		b.mat(BLACK, 0.3).rbox(0, 1.86, 0, 0.57, 0.05, 0.37, 0.01);
		// The board: a field of brass pins round a small screen (the room gives it its picture), a rail the balls run
		// round, three catchers with their flaps.
		b.mat([0.1, 0.16, 0.3], 0.35).box(0, 1.3, 0.181, 0.46, 0.62, 0.001, '+z');
		b.mat([1, 1, 1], 0.2, 0, M.POSTER).rbox(0, 1.36, 0.184, 0.24, 0.2, 0.006, 0.003);
		b.push().translate(0, 1.3, 0.186).rotX(Math.PI / 2).mat(CHROME, 0.15, 1).torus(0, 0, 0, 0.2, 0.005, c ? 12 : 32, 6).pop();
		if (!c) {
			b.mat([0.6, 0.47, 0.2], 0.25, 0.95);
			for (let i = 0; i < 90; i++) {
				const a = i * 2.39996, r = 0.035 + 0.165 * Math.sqrt((i + 0.5) / 90), x = Math.cos(a) * r, y = 1.3 + Math.sin(a) * r * 1.35;
				if (Math.abs(x) < 0.13 && Math.abs(y - 1.36) < 0.11) continue;
				b.push().translate(x, y, 0.181).rotX(Math.PI / 2).cyl(0, 0, 0.012, 0, 0.0016, 0.0016, 4).pop();
			}
			for (const [x, y] of [[-0.12, 1.12], [0, 1.08], [0.12, 1.12]]) { b.mat([0.6, 0.1, 0.1], 0.3).rbox(x, y, 0.19, 0.04, 0.03, 0.016, 0.005); b.mat(CHROME, 0.15, 1).rbox(x, y + 0.018, 0.192, 0.05, 0.006, 0.02, 0.002); }
		}
		b.mat(CHROME, 0.12, 1);
		for (const x of [-0.25, 0.25]) b.rbox(x, 1.3, 0.186, 0.03, 0.7, 0.02, 0.008);
		for (const y of [0.95, 1.65]) b.rbox(0, y, 0.186, 0.53, 0.03, 0.02, 0.008);
		b.mat([1, 0.2, 0.3], 0.3, 0, M.EMISSIVE).rbox(0, 1.72, 0.184, 0.46, 0.05, 0.012, 0.005);
		b.mat(STEEL, 0.2, 0.95).rbox(0, 0.78, 0.26, 0.4, 0.05, 0.18, 0.012);
		b.push().translate(0.2, 0.62, 0.2).rotX(Math.PI / 2).mat(BLACK, 0.35, 0.3).lathe(0, 0, [[0.04, 0], [0.045, 0.02], [0.03, 0.05], [0, 0.055]], n(c, 16)).pop();
		if (c) return;
		for (let i = 0; i < 26; i++) b.mat([0.62, 0.62, 0.64], 0.2, 0.6).blob(-0.17 + ((i * 37) % 34) * 0.01, 0.812 + ((i * 13) % 5) * 0.002, 0.2 + ((i * 17) % 12) * 0.01, 0.0055, 0.0055, 0.0055, 6);
	}),
	washerStack: piece(16, 0.005, (b, c) => {
		// A coin laundry's machines: a dryer over a washer, each a porthole in brushed steel, a coin box between.
		b.mat([0.5, 0.51, 0.52], 0.35, 0.8).rbox(0, 0.98, 0, 0.7, 1.94, 0.72, 0.015);
		for (const y of [0.5, 1.45]) {
			b.push().translate(0, y, 0.362).rotX(Math.PI / 2);
			b.mat(CHROME, 0.15, 1).torus(0, 0, 0, 0.22, 0.03, n(c, 30), n(c, 10));
			b.mat([0.03, 0.035, 0.04], 0.06, 0.3).lathe(0, 0, [[0, 0.03], [0.12, 0.022], [0.2, 0.0]], n(c, 24));
			b.pop();
			if (!c) b.mat(BLACK, 0.4).rbox(0.24, y, 0.38, 0.03, 0.12, 0.03, 0.01);
		}
		b.mat([0.12, 0.13, 0.15], 0.4).rbox(0, 0.98, 0.362, 0.62, 0.2, 0.012, 0.005);
		b.mat([0.2, 0.9, 0.5], 0.3, 0, M.EMISSIVE, 1).box(-0.12, 1.0, 0.369, 0.16, 0.05, 0.001, '+z');
		if (c) return;
		b.mat(CHROME, 0.25, 0.9).rbox(0.16, 0.98, 0.372, 0.1, 0.12, 0.01, 0.004);
		b.mat(BLACK, 0.4).box(0.16, 1.0, 0.378, 0.03, 0.004, 0.001, '+z');
		for (let i = 0; i < 3; i++) b.mat([0.6, 0.6, 0.58], 0.3).push().translate(-0.22 + i * 0.05, 0.93, 0.369).rotX(Math.PI / 2).cyl(0, 0, 0.008, 0, 0.012, 0.012, 10).pop();
	}),
	bench: piece(12, 0.006, (b, c) => {
		b.mat(PINE, 0.4, 0, M.WOOD);
		for (let i = 0; i < 4; i++) b.rbox(0, 0.44, -0.15 + i * 0.1, 1.4, 0.03, 0.085, 0.01);
		b.mat(BLACK, 0.4, 0.7);
		for (const x of [-0.6, 0.6]) b.tube([[x, 0, -0.16], [x, 0.42, -0.16], [x, 0.42, 0.16], [x, 0, 0.16]], 0.016, n(c, 8));
	}),
	foldingTable: piece(12, 0.006, (b, c) => {
		// A laundry's folding table with a pile of folded towels and a box of detergent on it.
		b.mat(WHITE, 0.4).rbox(0, 0.86, 0, 1.6, 0.035, 0.7, 0.01);
		b.mat(STEEL, 0.3, 0.9); legs(b, 1.5, 0.6, 0.845, 0.018, c);
		const tones: RGB[] = [[0.56, 0.56, 0.54], [0.3, 0.42, 0.55], [0.55, 0.4, 0.4], [0.56, 0.56, 0.54]];
		tones.forEach((tone, i) => b.mat(tone, 0.95, 0, M.FABRIC).rbox(-0.45 + (i % 2) * 0.02, 0.9 + i * 0.045, 0.05, 0.36, 0.045, 0.26, 0.018));
		if (!c) b.mat([0.1, 0.25, 0.55], 0.5).rbox(0.4, 0.98, -0.1, 0.16, 0.22, 0.08, 0.006).mat([0.6, 0.5, 0.1], 0.5).box(0.4, 1.0, -0.0595, 0.12, 0.1, 0.001, '+z');
	}),
	receptionDesk: piece(18, 0.004, (b, c) => {
		// A metre of reception counter: a high front with a lit reveal, a lower desk behind it.
		b.mat([0.08, 0.07, 0.1], 0.3).rbox(0, 0.55, 0.14, 1.0, 1.1, 0.12, 0.01);
		b.mat([0.5, 0.5, 0.52], 0.2, 0.6).rbox(0, 1.12, 0.12, 1.0, 0.04, 0.3, 0.012);
		b.mat([0.16, 0.14, 0.18], 0.4).rbox(0, 0.74, -0.2, 1.0, 0.04, 0.5, 0.008);
		b.mat([1, 0.3, 0.8], 0.3, 0, M.EMISSIVE, 1).box(0, 0.12, 0.202, 0.98, 0.03, 0.001, '+z').box(0, 1.0, 0.202, 0.98, 0.02, 0.001, '+z');
		void c;
	}),
	microphone: piece(5, 0.02, (b, c) => { b.push().rotZ(Math.PI / 2 - 0.25).mat(BLACK, 0.4, 0.4).lathe(0, 0, [[0.012, -0.1], [0.016, -0.09], [0.02, 0.05], [0.018, 0.06]], n(c, 12)).mat(STEEL, 0.6, 0.6).blob(0, 0.085, 0, 0.027, 0.03, 0.027, n(c, 12)).pop(); }),
	mirrorBall: piece(18, 0.004, (b, c) => { b.mat([0.62, 0.64, 0.68], 0.05, 1).blob(0, -0.35, 0, 0.16, 0.16, 0.16, n(c, 24)); b.mat(BLACK, 0.5).tube([[0, 0, 0], [0, -0.2, 0]], 0.004, 6); }),
	speaker: piece(12, 0.008, (b, c) => {
		b.mat(BLACK, 0.5).rbox(0, 0, 0.12, 0.28, 0.44, 0.24, 0.015);
		b.push().translate(0, -0.08, 0.241).rotX(Math.PI / 2).mat([0.12, 0.12, 0.13], 0.6).lathe(0, 0, [[0.0, -0.03], [0.03, -0.02], [0.09, 0.0], [0.1, 0.004]], n(c, 20)).pop();
		b.push().translate(0, 0.13, 0.241).rotX(Math.PI / 2).mat([0.3, 0.3, 0.32], 0.4, 0.5).lathe(0, 0, [[0.0, 0.0], [0.03, 0.004], [0.04, 0.002]], n(c, 14)).pop();
	}),
	// -- shops ----------------------------------------------------------------------------------------------------------------
	gondola: piece(16, 0.005, (b, c) => {
		// A metre of shop shelving, one face: a back panel, uprights, four shelves with price rails, a plinth.
		b.mat(WHITE, 0.45).rbox(0, 0.85, -0.2, 1.0, 1.6, 0.02, 0.005).rbox(0, 0.07, 0, 1.0, 0.14, 0.42, 0.008);
		b.mat(STEEL, 0.35, 0.8);
		for (const x of [-0.49, 0.49]) b.rbox(x, 0.85, -0.18, 0.025, 1.64, 0.04, 0.005);
		for (let k = 0; k < 4; k++) { b.mat(WHITE, 0.4).rbox(0, 0.4 + k * 0.33, -0.01 + k * 0.02, 0.98, 0.02, 0.36 - k * 0.04, 0.005); if (!c) b.mat([0.6, 0.5, 0.1], 0.4).bev(0, 0.395 + k * 0.33, 0.172 - k * 0.0, 0.98, 0.03, 0.004); }
	}),
	shopCounter: piece(16, 0.005, (b, c) => {
		// A shop's counter, 1.6 long: a laminate top, a panelled front, a till with its screen and a card reader.
		b.mat([0.9, 0.9, 0.9], 0.4, 0, M.PLAIN, 1).rbox(0, 0.46, 0, 1.6, 0.9, 0.56, 0.012);
		b.mat([0.5, 0.48, 0.44], 0.3).rbox(0, 0.93, 0.01, 1.64, 0.04, 0.62, 0.01);
		b.mat(BLACK, 0.35, 0.3).rbox(-0.4, 1.02, -0.02, 0.34, 0.14, 0.34, 0.02).rbox(-0.4, 1.22, -0.1, 0.3, 0.22, 0.03, 0.008);
		b.mat([0.3, 0.9, 1], 0.2, 0, M.EMISSIVE).box(-0.4, 1.22, -0.084, 0.26, 0.18, 0.001, '+z').box(-0.4, 1.22, -0.116, 0.26, 0.18, 0.001, '-z');
		if (c) return;
		b.mat([0.12, 0.12, 0.13], 0.4).rbox(0.1, 0.98, 0.14, 0.08, 0.05, 0.14, 0.01);
		b.mat([0.3, 0.2, 0.1], 0.6).lathe(0.5, 0.05, [[0, 0.955], [0.09, 0.955], [0.1, 0.99], [0.095, 0.99], [0.085, 0.965], [0, 0.96]], 16);          // the change tray
		b.mat([0.5, 0.48, 0.42], 0.7).rbox(0.42, 0.975, -0.14, 0.12, 0.05, 0.16, 0.004);
	}),
	bookTable: piece(14, 0.005, (b, c) => {
		// A display table of new books: stacks face up, a row standing along the middle.
		b.mat(OAK, 0.4, 0, M.WOOD).rbox(0, 0.72, 0, 1.4, 0.04, 0.8, 0.012).rbox(0, 0.38, 0, 1.3, 0.64, 0.7, 0.01);
		for (let i = 0; i < 10; i++) {
			const x = -0.55 + (i % 5) * 0.27, z = i < 5 ? -0.22 : 0.22, count = c ? 1 : 2 + ((i * 7) % 4), tone: RGB = [0.15 + ((i * 31) % 10) * 0.045, 0.12 + ((i * 17) % 10) * 0.04, 0.1 + ((i * 53) % 10) * 0.045];
			for (let k = 0; k < count; k++) b.mat(k === count - 1 ? tone : [0.56, 0.55, 0.5], 0.6).push().translate(x, 0.75 + k * (c ? 0.08 : 0.022), z).rotY(((i * 13 + k * 7) % 9) * 0.03 - 0.12).rbox(0, 0, 0, 0.15, c ? 0.08 : 0.02, 0.21, 0.004).pop();
		}
		books(b, -0.6, 0.6, 0.742, 0, 9, c);
	}),
	stepLadder: piece(10, 0.008, (b, c) => {
		b.mat([0.56, 0.57, 0.58], 0.35, 0.85);
		for (const x of [-0.2, 0.2]) b.tube([[x, 0, 0.3], [x * 0.8, 1.3, 0]], 0.014, n(c, 8), true).tube([[x, 0, -0.35], [x * 0.8, 1.3, 0]], 0.012, n(c, 8), true);
		for (let k = 1; k < 5; k++) b.rbox(0, k * 0.26, 0.3 - k * 0.06, 0.4 - k * 0.016, 0.02, 0.08, 0.006);
	}),
	flowerBucket: piece(10, 0.008, (b, c) => {
		// A florist's bucket of cut flowers: a dozen stems, each a head of petals round a heart (the room tints the petals).
		b.mat([0.12, 0.14, 0.13], 0.45, 0.3).lathe(0, 0, [[0, 0.005], [0.1, 0.005], [0.13, 0.32], [0.135, 0.325], [0.125, 0.325], [0.097, 0.015], [0, 0.012]], n(c, 18));
		for (let i = 0; i < (c ? 6 : 12); i++) {
			const a = i * 2.4, r = 0.03 + (i % 4) * 0.02, h = 0.55 + ((i * 7) % 5) * 0.045, x = Math.cos(a) * r, z = Math.sin(a) * r, lean = 1 + h * 0.5;
			b.mat([0.1, 0.3, 0.1], 0.5).tube([[x, 0.02, z], [x * lean, h * 0.6, z * lean], [x * lean * 1.5, h, z * lean * 1.5]], 0.004, c ? 4 : 6);
			b.mat([0.9, 0.9, 0.9], 0.6, 0, M.FABRIC, 1).blob(x * lean * 1.5, h + 0.015, z * lean * 1.5, 0.04, 0.03, 0.04, n(c, 12), (d) => 0.75 + 0.3 * Math.abs(Math.sin(Math.atan2(d[2], d[0]) * 4)));
			if (!c) { b.mat([0.5, 0.4, 0.08], 0.7).blob(x * lean * 1.5, h + 0.035, z * lean * 1.5, 0.012, 0.01, 0.012, 8); b.mat([0.1, 0.32, 0.1], 0.4).push().translate(x * lean, h * 0.6, z * lean).rotY(a).rotZ(0.6).blob(0.04, 0, 0, 0.04, 0.003, 0.016, 8).pop(); }
		}
	}),
	flowerStand: piece(14, 0.005, (b, c) => {
		// Three steps of slatted timber for the buckets to stand on.
		b.mat(PINE, 0.5, 0, M.WOOD);
		for (let k = 0; k < 3; k++) { for (let i = 0; i < 3; i++) b.rbox(0, 0.2 + k * 0.28, 0.3 - k * 0.3 + (i - 1) * 0.095, 1.5, 0.022, 0.085, 0.008); }
		for (const x of [-0.7, 0.7]) { b.rbox(x, 0.39, -0.42, 0.03, 0.76, 0.04, 0.008).rbox(x, 0.1, 0.4, 0.03, 0.18, 0.04, 0.008).push().translate(x, 0.33, -0.0).rotX(-0.75).rbox(0, 0, 0, 0.03, 0.03, 1.05, 0.008).pop(); }
		void c;
	}),
	wateringCan: piece(7, 0.014, (b, c) => {
		b.mat([0.3, 0.42, 0.35], 0.35, 0.7).lathe(0, 0, [[0, 0.005], [0.09, 0.005], [0.1, 0.02], [0.1, 0.22], [0.085, 0.24], [0.08, 0.24]], n(c, 16));
		b.tube([[0.09, 0.06, 0], [0.2, 0.2, 0], [0.27, 0.27, 0]], 0.014, n(c, 8), true).tube([[-0.09, 0.2, 0], [-0.17, 0.2, 0], [-0.18, 0.1, 0], [-0.1, 0.06, 0]], 0.008, n(c, 8));
		b.push().translate(0.27, 0.27, 0).rotZ(-0.9).lathe(0, 0, [[0.014, 0], [0.035, 0.03], [0, 0.034]], n(c, 12)).pop();
	}),
	paperRoll: piece(8, 0.012, (b, c) => {
		// Wrapping paper on a cutter, ribbon on spools, a pair of scissors.
		b.mat(STEEL, 0.35, 0.8).rbox(0, 0.01, 0, 0.7, 0.02, 0.2, 0.005);
		for (const x of [-0.33, 0.33]) b.rbox(x, 0.09, 0, 0.02, 0.16, 0.04, 0.005);
		b.mat([0.5, 0.42, 0.3], 0.7).push().translate(0, 0.13, 0).rotZ(Math.PI / 2).cyl(0, -0.3, 0.3, 0, 0.07, 0.07, n(c, 18)).pop();
		const tones: RGB[] = [[0.6, 0.1, 0.15], [0.55, 0.45, 0.1], [0.1, 0.3, 0.5]];
		tones.forEach((tone, i) => b.mat(tone, 0.4).push().translate(0.5 + i * 0.09, 0.045, 0).rotZ(Math.PI / 2).torus(0, 0, 0, 0.03, 0.014, n(c, 16), 8).pop());
	}),
	hangingBasket: piece(14, 0.006, (b, c) => {
		b.mat([0.25, 0.16, 0.08], 0.8).lathe(0, 0, [[0, -0.75], [0.1, -0.74], [0.17, -0.62], [0.18, -0.58], [0.16, -0.58], [0, -0.6]], n(c, 16));
		for (let i = 0; i < 3; i++) b.mat(BLACK, 0.5).tube([[Math.cos(i * 2.1) * 0.17, -0.58, Math.sin(i * 2.1) * 0.17], [0, 0, 0]], 0.003, 4);
		for (let i = 0; i < (c ? 8 : 22); i++) { const a = i * 2.4, r = 0.05 + (i % 5) * 0.03, d = 0.1 + (i % 4) * 0.12; b.mat([0.06, 0.24 + (i % 3) * 0.05, 0.06], 0.4).tube([[Math.cos(a) * r, -0.58, Math.sin(a) * r], [Math.cos(a) * (r + 0.1), -0.56, Math.sin(a) * (r + 0.1)], [Math.cos(a) * (r + 0.16), -0.62 - d, Math.sin(a) * (r + 0.16)]], 0.006, c ? 4 : 6, true); }
	}),
	espresso: piece(10, 0.008, (b, c) => {
		// A two-group espresso machine: a steel body, group heads with their handles, a steam wand, cups warming on top.
		b.mat([0.56, 0.57, 0.58], 0.2, 0.95).rbox(0, 0.24, 0, 0.7, 0.42, 0.45, 0.03);
		b.mat(BLACK, 0.4).rbox(0, 0.03, 0.02, 0.66, 0.06, 0.48, 0.01);
		for (const x of [-0.16, 0.16]) {
			b.mat(CHROME, 0.15, 1).cyl(x, 0.2, 0.26, 0.2, 0.04, 0.04, n(c, 14));
			if (!c) b.mat(BLACK, 0.4).push().translate(x, 0.19, 0.2).rotX(Math.PI / 2 - 0.1).cyl(0, 0, 0.16, 0, 0.012, 0.015, 8).pop();
		}
		b.mat(CHROME, 0.15, 1).tube([[0.3, 0.3, 0.2], [0.33, 0.3, 0.26], [0.33, 0.12, 0.27]], 0.007, n(c, 8));
		if (c) return;
		for (let i = 0; i < 6; i++) b.mat([0.58, 0.57, 0.53], 0.2, 0, M.CERAMIC).lathe(-0.22 + (i % 3) * 0.1, -0.08 + Math.floor(i / 3) * 0.1, [[0.02, 0.452], [0.036, 0.49], [0.038, 0.51], [0.034, 0.51], [0.0, 0.46]], 12);
		b.mat([1, 0.5, 0.1], 0.3, 0, M.EMISSIVE).push().translate(-0.28, 0.33, 0.226).rotX(Math.PI / 2).cyl(0, 0, 0.004, 0, 0.012, 0.012, 10).pop();
	}),
	cakeCase: piece(14, 0.005, (b, c) => {
		// A glass case on the counter (the glass itself is a pane the room adds): three cakes on stands, a tray of buns.
		b.mat(STEEL, 0.3, 0.9).rbox(0, 0.012, 0, 0.9, 0.024, 0.42, 0.008).rbox(0, 0.42, 0, 0.9, 0.02, 0.42, 0.008);
		for (const x of [-0.44, 0.44]) for (const z of [-0.2, 0.2]) b.rbox(x, 0.22, z, 0.016, 0.4, 0.016, 0.004);
		const tones: RGB[] = [[0.5, 0.3, 0.14], [0.58, 0.52, 0.42], [0.45, 0.1, 0.14]];
		tones.forEach((tone, i) => {
			b.mat([0.58, 0.58, 0.56], 0.2, 0, M.PLAIN).lathe(-0.28 + i * 0.28, 0, [[0.03, 0.024], [0.012, 0.04], [0.012, 0.09], [0.1, 0.1], [0.1, 0.106], [0, 0.106]], n(c, 16));
			b.mat(tone, 0.6).lathe(-0.28 + i * 0.28, 0, [[0.085, 0.106], [0.088, 0.16], [0.07, 0.172], [0, 0.174]], n(c, 18));
			if (!c) for (let k = 0; k < 6; k++) b.mat([0.5, 0.06, 0.08], 0.3).blob(-0.28 + i * 0.28 + Math.cos(k * 1.047) * 0.055, 0.18, Math.sin(k * 1.047) * 0.055, 0.012, 0.012, 0.012, 8);
		});
	}),
	coatStand: piece(12, 0.006, (b, c) => {
		b.mat(WALNUT, 0.4, 0, M.WOOD).lathe(0, 0, [[0.2, 0], [0.2, 0.02], [0.04, 0.06], [0.022, 0.1], [0.02, 1.7], [0.03, 1.74], [0, 1.76]], n(c, 16));
		for (let i = 0; i < 5; i++) { const a = i * 1.2566; b.tube([[0, 1.55, 0], [Math.cos(a) * 0.14, 1.6, Math.sin(a) * 0.14], [Math.cos(a) * 0.17, 1.66, Math.sin(a) * 0.17]], 0.008, n(c, 8), true); }
		b.mat([0.12, 0.13, 0.16], 0.9, 0, M.FABRIC).blob(0.1, 1.2, 0.06, 0.13, 0.42, 0.09, n(c, 14), (d) => 1 + 0.12 * Math.sin(d[1] * 7));
	}),
	scale: piece(8, 0.012, (b, c) => {
		b.mat(WHITE, 0.4).rbox(0, 0.03, 0, 0.3, 0.06, 0.32, 0.015);
		b.mat(STEEL, 0.3, 0.9).rbox(0, 0.066, 0.02, 0.26, 0.008, 0.24, 0.004).tube([[0, 0.06, -0.14], [0, 1.0, -0.14]], 0.012, n(c, 8));
		b.mat(WHITE, 0.4).rbox(0, 1.05, -0.14, 0.2, 0.12, 0.05, 0.012);
		b.mat([0.2, 0.9, 0.5], 0.3, 0, M.EMISSIVE).box(0, 1.05, -0.114, 0.14, 0.05, 0.001, '+z');
	}),
	cross: piece(20, 0.004, (b) => { b.mat([0.1, 1, 0.4], 0.3, 0, M.EMISSIVE).rbox(0, 0, 0.03, 0.5, 0.16, 0.05, 0.01).rbox(0, 0, 0.03, 0.16, 0.5, 0.05, 0.01); b.mat(BLACK, 0.5).rbox(0, 0, 0.004, 0.56, 0.56, 0.008, 0.004); }),
	crate: piece(10, 0.008, (b, c) => {
		// A plastic crate of pachinko balls (or of anything small and round).
		b.mat([0.9, 0.9, 0.9], 0.45, 0, M.PLAIN, 1).rbox(0, 0.01, 0, 0.34, 0.02, 0.24, 0.006);
		for (const z of [-0.115, 0.115]) b.rbox(0, 0.08, z, 0.34, 0.14, 0.012, 0.005);
		for (const x of [-0.165, 0.165]) b.rbox(x, 0.08, 0, 0.012, 0.14, 0.24, 0.005);
		b.mat([0.62, 0.62, 0.64], 0.2, 0.6).blob(0, 0.09, 0, 0.15, 0.04, 0.1, n(c, 14), (d) => 1 + 0.04 * Math.sin(d[0] * 40) * Math.sin(d[2] * 40));
	}),
	doorNumber: piece(14, 0.006, (b, c) => {
		// A karaoke room's door, shut (its back at z = 0): a padded leaf with a round window and a lit number over it.
		b.mat([0.12, 0.1, 0.16], 0.6, 0, M.FABRIC).rbox(0, 1.02, 0.02, 0.8, 2.0, 0.04, 0.01);
		b.mat([0.3, 0.3, 0.33], 0.3, 0.8).rbox(-0.43, 1.03, 0.02, 0.06, 2.06, 0.07, 0.008).rbox(0.43, 1.03, 0.02, 0.06, 2.06, 0.07, 0.008).rbox(0, 2.08, 0.02, 0.92, 0.06, 0.07, 0.008);
		b.push().translate(0, 1.5, 0.041).rotX(Math.PI / 2).mat(CHROME, 0.2, 0.9).torus(0, 0, 0, 0.15, 0.015, n(c, 24), 8).mat([0.5, 0.2, 0.6], 0.05, 0, M.EMISSIVE, 1).cyl(0, -0.002, 0.0, 0, 0.14, 0.14, n(c, 24)).pop();
		b.mat(CHROME, 0.2, 0.9).tube([[0.3, 0.95, 0.04], [0.3, 0.95, 0.08], [0.3, 1.2, 0.08], [0.3, 1.2, 0.04]], 0.01, n(c, 8));
		b.mat([1, 0.8, 0.3], 0.3, 0, M.EMISSIVE).rbox(0, 2.22, 0.02, 0.2, 0.12, 0.03, 0.008);
	})
};
