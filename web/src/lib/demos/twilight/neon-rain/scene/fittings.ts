// What makes the rooms upstairs into flats somebody lives in: a bathroom's fittings (the tub, the basin, the toilet), the
// sliding doors between rooms, the cupboard for shoes by the door, a second and smaller kitchen, and the things people
// keep because they like them: a guitar, an easel, an aquarium, a kotatsu, records, piles of books.
//
// As in scene/furniture.ts: a piece stands on y = 0, centred on x, its front towards +z; parts made with a tint weight
// of 1 take the colour the room gives the piece.

import { M, MeshBuilder } from './mesh';
import type { Piece } from './furniture';

type RGB = [number, number, number];
const STEEL: RGB = [0.56, 0.57, 0.58], CHROME: RGB = [0.72, 0.73, 0.75], BLACK: RGB = [0.05, 0.05, 0.055], WHITE: RGB = [0.58, 0.58, 0.56], ENAMEL: RGB = [0.6, 0.6, 0.57],
	OAK: RGB = [0.42, 0.28, 0.15], WALNUT: RGB = [0.2, 0.12, 0.07], PINE: RGB = [0.52, 0.4, 0.24], PAPER: RGB = [0.6, 0.58, 0.5];
const piece = (lod: number, min: number, make: Piece['make']): Piece => ({ lod, min, make });
const n = (c: boolean, fine: number) => (c ? Math.max(5, fine >> 1) : fine);
const SPINES: RGB[] = [[0.5, 0.12, 0.1], [0.12, 0.25, 0.45], [0.55, 0.5, 0.36], [0.14, 0.32, 0.2], [0.08, 0.08, 0.1], [0.5, 0.36, 0.1], [0.36, 0.2, 0.4], [0.56, 0.56, 0.54]];

export const FITTINGS: Record<string, Piece> = {
	// -- the bathroom ---------------------------------------------------------------------------------------------------
	// A toilet with a washlet seat: the bowl, the seat and its lid standing open against the cistern, whose lid is a
	// little basin with a spout (the cistern refills through it); the control arm beside the seat.
	toilet: piece(8, 0.012, (b, c) => {
		b.mat(ENAMEL, 0.12);
		b.push().translate(0, 0, 0.08).scale(0.82, 1, 1.12).lathe(0, 0, [[0.1, 0], [0.13, 0.02], [0.14, 0.2], [0.19, 0.34], [0.2, 0.4], [0.17, 0.405], [0.15, 0.36], [0.09, 0.22], [0.03, 0.18], [0, 0.18]], n(c, 24)).pop();
		b.rbox(0, 0.62, -0.26, 0.4, 0.44, 0.17, 0.03);
		if (c) return;
		b.mat([0.62, 0.62, 0.6], 0.2).push().translate(0, 0.42, 0.08).scale(0.82, 1, 1.12).torus(0, 0, 0, 0.165, 0.028, 24, 8).pop();
		b.push().translate(0, 0.62, -0.15).rotX(-0.12).rbox(0, 0, 0, 0.36, 0.44, 0.025, 0.012).pop();
		b.rbox(0, 0.43, -0.17, 0.4, 0.07, 0.12, 0.02).rbox(0.24, 0.47, 0.02, 0.07, 0.035, 0.3, 0.012);
		b.mat(CHROME, 0.2, 0.9).tube([[0, 0.845, -0.3], [0, 0.95, -0.3], [0, 0.97, -0.27], [0, 0.95, -0.22]], 0.009, 8, true).cyl(0.15, 0.845, 0.86, -0.2, 0.014, 0.014, 10);
		b.mat(ENAMEL, 0.12).lathe(0, -0.24, [[0.0, 0.842], [0.1, 0.846], [0.12, 0.86], [0.125, 0.87]], 16);
		b.mat(STEEL, 0.4, 0.8).tube([[-0.16, 0.5, -0.3], [-0.24, 0.3, -0.33], [-0.24, 0.1, -0.34]], 0.008, 8);
	}),
	// A wash basin on its cupboard, the mirror cabinet over it with a tube of light, a tumbler and brushes.
	basin: piece(8, 0.012, (b, c) => {
		b.mat(WHITE, 0.4, 0.05).rbox(0, 0.38, 0, 0.6, 0.76, 0.44, 0.012);
		b.mat(ENAMEL, 0.12).rbox(0, 0.8, 0.01, 0.62, 0.08, 0.48, 0.03);
		b.mat([0.5, 0.56, 0.58], 0.06, 0.6).rbox(0, 1.6, -0.17, 0.56, 0.62, 0.02, 0.006);
		b.mat(WHITE, 0.4, 0.05).rbox(0, 1.6, -0.2, 0.6, 0.66, 0.05, 0.008);
		b.mat([1, 0.97, 0.9], 0.3, 0, M.EMISSIVE, 1).push().translate(0, 1.96, -0.14).rotZ(Math.PI / 2).cyl(0, -0.25, 0.25, 0, 0.014, 0.014, n(c, 10)).pop();
		if (c) return;
		b.mat([0.3, 0.32, 0.34], 0.15).push().translate(0, 0.845, 0.03).scale(1.25, 1, 0.9).lathe(0, 0, [[0.0, -0.09], [0.1, -0.08], [0.16, -0.03], [0.175, 0.0]], 20).pop();
		b.mat(CHROME, 0.15, 0.9).tube([[0, 0.84, -0.17], [0, 0.98, -0.17], [0, 1.0, -0.13], [0, 0.97, -0.07]], 0.011, 10, true).cyl(0.07, 0.84, 0.88, -0.17, 0.012, 0.016, 10);
		b.mat([0.3, 0.5, 0.56], 0.2).cyl(-0.2, 0.84, 0.93, -0.12, 0.03, 0.034, 14);
		b.mat([0.6, 0.2, 0.2], 0.4).tube([[-0.21, 0.9, -0.12], [-0.23, 1.02, -0.13]], 0.005, 6, true);
		b.mat([0.2, 0.3, 0.6], 0.4).tube([[-0.19, 0.9, -0.12], [-0.17, 1.03, -0.1]], 0.005, 6, true);
		b.mat([0.56, 0.5, 0.3], 0.3).cyl(0.22, 0.84, 0.97, -0.13, 0.026, 0.02, 12);
		b.mat(WHITE, 0.4).bev(-0.14, 0.38, 0.222, 0.28, 0.66, 0.012).bev(0.15, 0.38, 0.222, 0.28, 0.66, 0.012);
		b.mat(CHROME, 0.2, 0.9).cyl(-0.02, 0.5, 0.62, 0.234, 0.006, 0.006, 6).cyl(0.03, 0.5, 0.62, 0.234, 0.006, 0.006, 6);
	}),
	// The tub of a unit bath, short and deep, hollow, with its apron; the tap and shower set on the wall beside it; a
	// stool and a bowl to wash from.
	tub: piece(8, 0.012, (b, c) => {
		b.mat([0.58, 0.57, 0.52], 0.15);
		for (const s of [-1, 1]) { b.rbox(s * 0.32, 0.3, 0, 0.07, 0.6, 1.1, 0.03); b.rbox(0, 0.3, s * 0.515, 0.6, 0.6, 0.07, 0.03); }
		b.rbox(0, 0.06, 0, 0.6, 0.12, 1.0, 0.02);
		if (c) return;
		b.mat([0.2, 0.2, 0.2], 0.4).cyl(0, 0.12, 0.126, 0.32, 0.025, 0.025, 12);
		// (beside it, on the wall behind: the mixer, the hose looping up to the shower head on its bar)
		b.mat(CHROME, 0.15, 0.9).rbox(0.6, 0.75, -0.5, 0.2, 0.06, 0.06, 0.02).tube([[0.6, 0.75, -0.47], [0.6, 0.74, -0.38], [0.6, 0.7, -0.36]], 0.012, 8, true);
		b.cyl(0.74, 0.9, 1.75, -0.5, 0.01, 0.01, 8);
		b.tube([[0.62, 0.72, -0.46], [0.66, 0.5, -0.4], [0.74, 0.6, -0.42], [0.76, 1.3, -0.46], [0.74, 1.6, -0.46]], 0.007, 8);
		b.push().translate(0.74, 1.62, -0.44).rotX(0.9).cyl(0, 0, 0.12, 0, 0.012, 0.012, 8).cyl(0, 0.12, 0.14, 0, 0.045, 0.05, 14).pop();
		b.mat([0.5, 0.56, 0.6], 0.3).lathe(0.55, 0.1, [[0.11, 0], [0.13, 0.02], [0.13, 0.24], [0.1, 0.27], [0, 0.275]], 16);
		b.mat([0.56, 0.4, 0.42], 0.3).lathe(0.9, 0.05, [[0.08, 0], [0.13, 0.08], [0.135, 0.09], [0.125, 0.085], [0.075, 0.012], [0, 0.012]], 16);
	}),
	// A towel on its bar.
	towel: piece(6, 0.016, (b, c) => {
		b.mat(CHROME, 0.2, 0.9).push().translate(0, 0, 0.06).rotZ(Math.PI / 2).cyl(0, -0.3, 0.3, 0, 0.008, 0.008, n(c, 8)).pop();
		if (!c) for (const x of [-0.3, 0.3]) b.tube([[x, 0, 0.06], [x, 0, 0]], 0.007, 6);
		b.mat([1, 1, 1], 0.95, 0, M.FABRIC, 1).rbox(-0.02, -0.2, 0.073, 0.34, 0.42, 0.014, 0.006).rbox(-0.02, -0.16, 0.047, 0.34, 0.34, 0.012, 0.005);
	}),

	// -- doors and cupboards ----------------------------------------------------------------------------------------------
	// A fusuma: paper over a lattice in a black lacquered frame, a round pull let into it. 0.9 wide, slides along x.
	fusuma: piece(14, 0.004, (b, c) => {
		b.mat(PAPER, 0.85, 0, M.PLAIN, 1).rbox(0, 0.95, 0, 0.88, 1.86, 0.02, 0.004);
		b.mat([0.04, 0.035, 0.03], 0.3);
		for (const y of [0.02, 1.88]) b.bev(0, y, 0, 0.9, 0.04, 0.03);
		for (const x of [-0.44, 0.44]) b.bev(x, 0.95, 0, 0.022, 1.9, 0.03);
		if (c) return;
		for (const z of [-0.012, 0.012]) b.mat([0.1, 0.08, 0.06], 0.3, 0.4).push().translate(-0.34, 0.9, z).rotX(Math.PI / 2).torus(0, 0, 0, 0.028, 0.005, 16, 6).pop();
		// (a spray of grasses painted across the foot of it: thin strokes)
		b.mat([0.3, 0.33, 0.26], 0.8);
		for (let i = 0; i < 7; i++) for (const z of [-0.0105, 0.0105]) b.tube([[0.1 + i * 0.04, 0.1, z], [0.12 + i * 0.05, 0.4 + 0.07 * (i % 3), z], [0.2 + i * 0.045, 0.62 + 0.1 * (i % 2), z]], 0.003, 4);
	}),
	// A room's door: a flush leaf of veneered board on its hinges (at x = 0), a lever handle.
	innerDoor: piece(12, 0.004, (b, c) => {
		b.mat(OAK, 0.4, 0, M.WOOD, 1).rbox(0.38, 1.0, 0, 0.75, 1.98, 0.035, 0.005);
		if (c) return;
		b.mat(CHROME, 0.25, 0.9);
		for (const z of [-0.022, 0.022]) { b.push().translate(0.68, 1.0, z).rotX(Math.PI / 2).cyl(0, -0.005, 0.005, 0, 0.024, 0.024, 12).pop(); b.tube([[0.68, 1.0, z], [0.68, 1.0, z * 2.4], [0.58, 1.0, z * 2.4]], 0.008, 8, true); }
	}),
	// The folding door of a unit bath: two leaves of frosted plastic in white frames, half folded.
	bathDoor: piece(10, 0.006, (b, c) => {
		for (const [x, a] of [[0, 0.5], [0.33, -0.5]] as const) {
			b.push().translate(x, 0, x ? 0.16 : 0).rotY(a);
			b.mat([0.5, 0.55, 0.56], 0.25).rbox(0.18, 1.0, 0, 0.32, 1.9, 0.012, 0.004);
			if (!c) { b.mat(WHITE, 0.4); for (const xx of [0.01, 0.35]) b.bev(xx, 1.0, 0, 0.03, 1.96, 0.03); for (const y of [0.03, 1.97]) b.bev(0.18, y, 0, 0.36, 0.03, 0.03); }
			b.pop();
		}
	}),
	// The shoe cupboard by the door, a tray for keys on it; shoes left on the tiles before it.
	shoeCabinet: piece(9, 0.01, (b, c) => {
		b.mat(PINE, 0.45, 0, M.WOOD, 1).rbox(0, 0.48, 0, 0.8, 0.9, 0.34, 0.012);
		b.mat(WHITE, 0.4).rbox(0, 0.945, 0, 0.84, 0.03, 0.37, 0.008);
		if (c) return;
		b.mat(PINE, 0.5, 0, M.WOOD, 1).bev(-0.2, 0.48, 0.172, 0.385, 0.84, 0.012).bev(0.2, 0.48, 0.172, 0.385, 0.84, 0.012);
		b.mat(CHROME, 0.3, 0.9).cyl(-0.03, 0.5, 0.62, 0.184, 0.006, 0.006, 6).cyl(0.03, 0.5, 0.62, 0.184, 0.006, 0.006, 6);
		b.mat([0.3, 0.2, 0.12], 0.5).lathe(0.22, 0.0, [[0, 0.962], [0.08, 0.962], [0.1, 0.985], [0.095, 0.985], [0.075, 0.97], [0, 0.97]], 16);
		b.mat([0.6, 0.5, 0.2], 0.3, 0.8).torus(0.22, 0.975, 0.0, 0.02, 0.003, 12, 6);
		const tones: RGB[] = [[0.06, 0.06, 0.07], [0.5, 0.48, 0.45], [0.3, 0.14, 0.08], [0.2, 0.25, 0.4]];
		tones.forEach((tone, i) => { for (const s of [-1, 1]) b.mat(tone, 0.5, 0, i % 2 ? M.FABRIC : M.PLAIN).blob(-0.3 + i * 0.2 + s * 0.045, 0.04, 0.42 + 0.03 * (i % 2), 0.04, 0.04, 0.12, 10, (d) => 1 - 0.35 * Math.max(0, d[2]) * Math.max(0, d[1])); });
	}),

	// -- kitchens -----------------------------------------------------------------------------------------------------------
	// A kitchenette 1.2 m wide: a steel top with a sink and one ring, a cupboard and a small fridge under it, a wall
	// cupboard and a tiled splash-back, a pan, the washing-up liquid.
	kitchenette: piece(9, 0.01, (b, c) => {
		b.mat(WHITE, 0.4, 0.05).rbox(-0.3, 0.42, 0, 0.6, 0.84, 0.52, 0.012).rbox(0.3, 0.42, 0, 0.58, 0.84, 0.5, 0.02);
		b.mat(STEEL, 0.25, 0.9).rbox(0, 0.86, 0.01, 1.2, 0.04, 0.56, 0.01);
		b.mat(WHITE, 0.4, 0.05).rbox(0, 1.8, -0.1, 1.2, 0.56, 0.32, 0.012);
		b.mat([0.56, 0.57, 0.54], 0.2, 0, M.TILE).rbox(0, 1.2, -0.262, 1.2, 0.64, 0.012, 0.003);
		if (c) return;
		b.mat([0.25, 0.26, 0.27], 0.3, 0.8).rbox(-0.32, 0.872, 0.02, 0.4, 0.02, 0.34, 0.008);
		b.mat([0.12, 0.12, 0.13], 0.35, 0.8).rbox(-0.32, 0.86, 0.02, 0.36, 0.03, 0.3, 0.02);
		b.mat(CHROME, 0.15, 0.9).tube([[-0.32, 0.88, -0.2], [-0.32, 1.12, -0.2], [-0.32, 1.15, -0.16], [-0.32, 1.1, -0.08]], 0.011, 10, true);
		b.mat(BLACK, 0.5, 0.3).cyl(0.3, 0.88, 0.9, 0.02, 0.1, 0.1, 20).torus(0.3, 0.905, 0.02, 0.07, 0.008, 20, 6);
		b.mat([0.16, 0.16, 0.17], 0.4, 0.7).lathe(0.3, 0.02, [[0.0, 0.915], [0.1, 0.915], [0.11, 0.97], [0.105, 0.97], [0.095, 0.925], [0, 0.925]], 20).tube([[0.4, 0.96, 0.02], [0.58, 0.97, 0.06]], 0.01, 8, true);
		b.mat([0.3, 0.56, 0.3], 0.3).cyl(-0.05, 0.88, 1.04, -0.2, 0.028, 0.022, 12);
		b.mat(CHROME, 0.3, 0.9).bev(0.3, 0.72, 0.262, 0.4, 0.014, 0.016).bev(-0.3, 0.72, 0.262, 0.3, 0.014, 0.016);
		b.mat(WHITE, 0.4).bev(-0.3, 1.8, 0.065, 0.57, 0.52, 0.012).bev(0.3, 1.8, 0.065, 0.57, 0.52, 0.012);
	}),
	// A steel rack: the microwave, the rice cooker, a toaster, tins and packets.
	rack: piece(9, 0.01, (b, c) => {
		b.mat(STEEL, 0.35, 0.85);
		for (const x of [-0.36, 0.36]) for (const z of [-0.18, 0.18]) b.cyl(x, 0, 1.5, z, 0.012, 0.012, n(c, 8));
		for (const y of [0.15, 0.6, 1.05, 1.48]) b.rbox(0, y, 0, 0.74, 0.016, 0.38, 0.006);
		b.mat([0.5, 0.5, 0.48], 0.4, 0.2).rbox(0, 0.76, 0, 0.5, 0.28, 0.34, 0.015);
		b.mat([0.56, 0.55, 0.5], 0.35).lathe(-0.12, 0, [[0.12, 1.06], [0.14, 1.1], [0.14, 1.24], [0.1, 1.29], [0, 1.3]], n(c, 18));
		if (c) return;
		b.mat(BLACK, 0.15).rbox(-0.06, 0.76, 0.171, 0.3, 0.2, 0.004, 0.002);
		b.mat([0.1, 0.9, 0.4], 0.3, 0, M.EMISSIVE).bev(0.18, 0.84, 0.172, 0.08, 0.03, 0.003);
		b.mat([0.5, 0.14, 0.1], 0.35, 0.3).rbox(0.2, 1.14, 0, 0.26, 0.17, 0.18, 0.03);
		for (let i = 0; i < 5; i++) b.mat(SPINES[i], 0.5).cyl(-0.26 + i * 0.12, 0.158, 0.27 + 0.03 * (i % 2), 0.02 * (i % 3) - 0.02, 0.04, 0.04, 12);
		b.mat([0.5, 0.4, 0.26], 0.8).rbox(0.14, 0.29, 0.0, 0.3, 0.26, 0.26, 0.01);
		b.mat([0.5, 0.48, 0.42], 0.6).rbox(-0.1, 1.53, 0, 0.36, 0.08, 0.26, 0.01);
	}),

	// -- what people keep ---------------------------------------------------------------------------------------------------
	// An acoustic guitar on a stand.
	guitar: piece(8, 0.012, (b, c) => {
		b.mat(BLACK, 0.4, 0.5).tube([[-0.16, 0, 0.14], [0, 0.3, 0], [0.16, 0, 0.14]], 0.008, 8).tube([[0, 0.3, 0], [0, 0, -0.2]], 0.008, 8).tube([[0, 0.3, 0], [0, 0.75, -0.06]], 0.008, 8);
		b.push().translate(0, 0.14, 0.05).rotX(-0.18);
		b.mat([0.5, 0.33, 0.14], 0.25, 0, M.WOOD, 1).push().scale(1, 1, 0.26).lathe(0, 0, [[0.0, 0], [0.17, 0.01], [0.19, 0.12], [0.15, 0.24], [0.14, 0.3], [0.155, 0.4], [0.12, 0.48], [0, 0.49]], n(c, 20)).pop();
		b.mat(WALNUT, 0.4, 0, M.WOOD).rbox(0, 0.72, 0.045, 0.045, 0.56, 0.022, 0.008).rbox(0, 1.05, 0.04, 0.065, 0.15, 0.02, 0.008);
		if (!c) {
			b.mat(BLACK, 0.5).push().translate(0, 0.31, 0.05).rotX(Math.PI / 2).cyl(0, 0, 0.003, 0, 0.045, 0.045, 16).pop();
			b.mat(CHROME, 0.3, 0.9); for (let i = 0; i < 6; i++) b.tube([[-0.016 + i * 0.0064, 0.13, 0.058], [-0.014 + i * 0.0056, 1.0, 0.056]], 0.0012, 4);
		}
		b.pop();
	}),
	// An easel with a canvas half painted, a jar of brushes on its ledge.
	easel: piece(8, 0.012, (b, c) => {
		b.mat(PINE, 0.6, 0, M.WOOD);
		for (const s of [-1, 1]) b.push().translate(s * 0.28, 0, 0.1).rotZ(s * 0.13).rotX(-0.1).bev(0, 0.85, 0, 0.035, 1.7, 0.022).pop();
		b.push().translate(0, 0, -0.42).rotX(0.26).bev(0, 0.8, 0, 0.035, 1.6, 0.022).pop();
		b.bev(0, 0.72, 0.06, 0.62, 0.03, 0.07);
		b.mat([0.6, 0.59, 0.55], 0.9, 0, M.FABRIC).push().translate(0, 1.13, 0.05).rotX(-0.1).rbox(0, 0, 0, 0.6, 0.78, 0.022, 0.004);
		if (!c) {
			// (the painting: broad strokes, laid on thick)
			const strokes: [number, number, number, number, RGB][] = [[-0.1, 0.12, 0.3, 0.2, [0.2, 0.3, 0.5]], [0.08, -0.05, 0.36, 0.26, [0.5, 0.2, 0.14]], [-0.12, -0.2, 0.26, 0.16, [0.52, 0.44, 0.16]], [0.14, 0.2, 0.2, 0.2, [0.16, 0.34, 0.24]], [0, -0.3, 0.5, 0.08, [0.1, 0.1, 0.14]]];
			for (const [x, y, w2, h2, tone] of strokes) b.mat(tone, 0.5).blob(x, y, 0.012, w2 / 2, h2 / 2, 0.004, 14, (d) => 1 + 0.14 * Math.sin(d[0] * 11 + d[1] * 7));
		}
		b.pop();
		if (!c) { b.mat([0.3, 0.4, 0.46], 0.2).cyl(0.2, 0.735, 0.83, 0.06, 0.03, 0.03, 12); b.mat(PINE, 0.6); for (let i = 0; i < 4; i++) b.tube([[0.2, 0.75, 0.06], [0.18 + i * 0.014, 0.96, 0.05 + 0.01 * i]], 0.003, 5, true); }
	}),
	// A fish tank on its cupboard (its front pane is glass, placed with it): gravel, weed, a stone, a few fish, the hood
	// and its lamp.
	aquarium: piece(8, 0.012, (b, c) => {
		b.mat(BLACK, 0.4, 0.2).rbox(0, 0.34, 0, 0.82, 0.68, 0.36, 0.012).rbox(0, 1.14, 0, 0.82, 0.06, 0.36, 0.012);
		b.mat([0.1, 0.25, 0.35], 0.4, 0, M.EMISSIVE, 1).box(0, 0.9, -0.165, 0.78, 0.42, 0.004, '+z');
		b.mat([0.4, 0.36, 0.3], 0.9).rbox(0, 0.71, 0, 0.78, 0.05, 0.32, 0.01);
		for (const x of [-0.4, 0.4]) for (const z of [-0.17, 0.17]) b.mat(BLACK, 0.4).bev(x, 0.9, z, 0.016, 0.44, 0.016);
		if (c) return;
		for (let i = 0; i < 7; i++) { const x = -0.32 + i * 0.1, h = 0.14 + 0.09 * Math.abs(Math.sin(i * 1.9)); b.mat([0.08, 0.3 + 0.06 * (i % 3), 0.1], 0.5).tube([[x, 0.73, -0.08 + 0.03 * (i % 2)], [x + 0.02, 0.73 + h * 0.6, -0.07], [x - 0.015, 0.73 + h, -0.06]], 0.006, 6, true); }
		b.mat([0.3, 0.3, 0.3], 0.8).blob(0.18, 0.76, 0.02, 0.09, 0.05, 0.06, 10, (d) => 1 + 0.2 * Math.sin(d[0] * 9) * Math.cos(d[2] * 7));
		for (const [x, y, z, tone] of [[-0.2, 0.92, 0.02, [0.6, 0.3, 0.06]], [0.05, 1.0, -0.05, [0.6, 0.12, 0.08]], [0.26, 0.9, 0.06, [0.56, 0.5, 0.4]], [-0.05, 0.84, 0.08, [0.6, 0.3, 0.06]]] as [number, number, number, RGB][]) b.mat(tone, 0.3).blob(x, y, z, 0.03, 0.014, 0.008, 8).blob(x - 0.034, y, z, 0.012, 0.012, 0.003, 6);
		b.mat(WHITE, 0.5, 0, M.EMISSIVE, 1).push().translate(0, 1.105, 0).rotZ(Math.PI / 2).cyl(0, -0.34, 0.34, 0, 0.008, 0.008, 8).pop();
	}),
	// A kotatsu: a low table with a quilt under its top, pulled out round it; a bowl of mandarins, a remote, tea.
	kotatsu: piece(9, 0.01, (b, c) => {
		b.mat([1, 1, 1], 0.95, 0, M.FABRIC, 1).blob(0, 0.13, 0, 0.82, 0.2, 0.82, n(c, 20), (d) => (0.86 + 0.14 * Math.pow(Math.abs(Math.cos(2 * Math.atan2(d[2], d[0]))), 0.6)) * (1 + 0.04 * Math.sin(Math.atan2(d[2], d[0]) * 11)));
		b.mat(WALNUT, 0.35, 0, M.WOOD).rbox(0, 0.37, 0, 0.82, 0.035, 0.82, 0.012);
		if (c) return;
		b.mat([0.3, 0.2, 0.12], 0.4).lathe(0.1, 0.12, [[0, 0.39], [0.06, 0.39], [0.1, 0.43], [0.095, 0.43], [0.06, 0.4], [0, 0.4]], 16);
		for (const [x, z] of [[0.08, 0.1], [0.13, 0.14], [0.1, 0.16]]) b.mat([0.6, 0.32, 0.04], 0.6).blob(x, 0.425, z, 0.028, 0.024, 0.028, 10);
		b.mat(BLACK, 0.4).rbox(-0.2, 0.396, 0.1, 0.045, 0.016, 0.16, 0.006);
		b.mat([0.5, 0.52, 0.46], 0.3).lathe(-0.12, -0.18, [[0.02, 0.388], [0.032, 0.395], [0.036, 0.45], [0.032, 0.45], [0.028, 0.4], [0, 0.4]], 14);
	}),
	// A pile of books and magazines on the floor.
	bookPile: piece(6, 0.016, (b, c) => {
		let y = 0;
		for (let i = 0; i < (c ? 3 : 9); i++) { const t = c ? 0.09 : 0.02 + 0.014 * ((i * 7) % 3); b.push().translate(0.01 * Math.sin(i * 2.3), y + t / 2, 0.01 * Math.cos(i * 1.7)).rotY(0.25 * Math.sin(i * 3.1)).mat(SPINES[(i * 3) % SPINES.length], 0.6).rbox(0, 0, 0, 0.2 + 0.03 * (i % 2), t, 0.27 + 0.02 * (i % 3), 0.004).pop(); y += t; }
	}),
	// Records: a turntable and an amplifier on a low cupboard, a crate of sleeves beside it, one leaning against it.
	hifi: piece(9, 0.01, (b, c) => {
		b.mat(WALNUT, 0.4, 0, M.WOOD).rbox(0, 0.25, 0, 1.0, 0.5, 0.4, 0.012);
		b.mat([0.5, 0.5, 0.5], 0.35, 0.6).rbox(-0.24, 0.55, 0, 0.44, 0.1, 0.34, 0.01);
		b.mat(BLACK, 0.35, 0.4).rbox(0.26, 0.56, 0, 0.42, 0.12, 0.3, 0.01);
		b.mat(PINE, 0.6, 0, M.WOOD).rbox(0.74, 0.16, 0.02, 0.36, 0.32, 0.34, 0.01);
		if (c) return;
		b.mat(BLACK, 0.25).cyl(-0.28, 0.6, 0.612, 0, 0.15, 0.15, 24);
		b.mat([0.5, 0.14, 0.1], 0.5).cyl(-0.28, 0.612, 0.614, 0, 0.05, 0.05, 16);
		b.mat(CHROME, 0.25, 0.9).tube([[-0.08, 0.63, -0.12], [-0.1, 0.63, 0.02], [-0.18, 0.625, 0.08]], 0.005, 6, true).cyl(-0.08, 0.6, 0.64, -0.12, 0.014, 0.014, 10);
		for (let i = 0; i < 3; i++) b.mat(CHROME, 0.3, 0.9).push().translate(0.14 + i * 0.1, 0.56, 0.151).rotX(Math.PI / 2).cyl(0, 0, 0.014, 0, 0.018, 0.018, 12).pop();
		b.mat([1, 0.6, 0.2], 0.3, 0, M.EMISSIVE, 1).bev(0.42, 0.585, 0.151, 0.03, 0.012, 0.003);
		for (let i = 0; i < 12; i++) b.mat(SPINES[(i * 5) % SPINES.length], 0.6).push().translate(0.6 + i * 0.024, 0.19, 0.02).rotZ(0.03 * Math.sin(i * 2.2)).rbox(0, 0, 0, 0.006, 0.31, 0.31, 0.002).pop();
		b.mat(SPINES[2], 0.6).push().translate(-0.56, 0.16, 0.05).rotZ(-0.2).rbox(0, 0, 0, 0.006, 0.31, 0.31, 0.002).pop();
	}),
	// A standing lamp: a weighted foot, a stem, a drum shade of cloth with the bulb in it.
	floorLamp: piece(10, 0.008, (b, c) => {
		b.mat(BLACK, 0.4, 0.5).lathe(0, 0, [[0.15, 0], [0.15, 0.02], [0.02, 0.04], [0.012, 0.06], [0.012, 1.3]], n(c, 16));
		b.mat([1, 0.9, 0.75], 0.9, 0, M.EMISSIVE, 1).lathe(0, 0, [[0.15, 1.26], [0.19, 1.3], [0.17, 1.56], [0.15, 1.6]], n(c, 20));
	}),
	// A clothes horse with the washing drying on it indoors (it is raining).
	airer: piece(9, 0.01, (b, c) => {
		b.mat(STEEL, 0.35, 0.85);
		for (const s of [-1, 1]) { b.tube([[s * 0.36, 0, -0.3], [s * 0.36, 1.0, 0], [s * 0.36, 0, 0.3]], 0.009, n(c, 8)); }
		for (let i = 0; i < 5; i++) { const t = (i - 2) * 0.11; b.push().translate(0, 0.98 - Math.abs(t) * 3.2, t * 1.0).rotZ(Math.PI / 2).cyl(0, -0.36, 0.36, 0, 0.005, 0.005, n(c, 6)).pop(); }
		const tones: RGB[] = [[0.56, 0.56, 0.54], [0.2, 0.3, 0.5], [0.5, 0.2, 0.2], [0.3, 0.4, 0.3], [0.16, 0.16, 0.2]];
		tones.forEach((tone, i) => { const t = (i - 2) * 0.11, y = 0.98 - Math.abs(t) * 3.2; b.mat(tone, 0.9, 0, M.FABRIC).rbox(-0.12 + 0.07 * (i % 3), y - 0.16, t + 0.008, 0.26 + 0.05 * (i % 2), 0.34, 0.006, 0.003).rbox(-0.12 + 0.07 * (i % 3), y - 0.13, t - 0.008, 0.26 + 0.05 * (i % 2), 0.28, 0.006, 0.003); });
	}),

	// -- offices and schools --------------------------------------------------------------------------------------------------
	// A meeting table for six.
	meetingTable: piece(12, 0.008, (b, c) => {
		b.mat([0.5, 0.48, 0.42], 0.35, 0, M.WOOD).rbox(0, 0.72, 0, 2.0, 0.035, 0.9, 0.012);
		b.mat(STEEL, 0.35, 0.8);
		for (const x of [-0.85, 0.85]) { b.rbox(x, 0.36, 0, 0.05, 0.68, 0.05, 0.008); b.rbox(x, 0.02, 0, 0.06, 0.03, 0.7, 0.01); }
		if (!c) b.rbox(0, 0.66, 0, 1.7, 0.04, 0.04, 0.008);
	}),
	// A study booth: a desk between two screens, a shelf and a strip of light over it.
	booth: piece(10, 0.008, (b, c) => {
		b.mat([0.52, 0.5, 0.44], 0.4, 0, M.WOOD).rbox(0, 0.72, 0.02, 0.86, 0.03, 0.56, 0.01);
		b.mat([0.5, 0.48, 0.42], 0.6).rbox(0, 0.9, -0.27, 0.9, 1.3, 0.025, 0.006);
		for (const x of [-0.44, 0.44]) b.rbox(x, 0.68, 0, 0.025, 1.36, 0.6, 0.006);
		b.rbox(0, 1.25, -0.15, 0.86, 0.02, 0.22, 0.006);
		b.mat([1, 0.97, 0.9], 0.3, 0, M.EMISSIVE, 1).push().translate(0, 1.225, -0.12).rotZ(Math.PI / 2).cyl(0, -0.3, 0.3, 0, 0.01, 0.01, n(c, 8)).pop();
		if (c) return;
		for (let i = 0; i < 5; i++) b.mat(SPINES[(i * 3 + 1) % SPINES.length], 0.6).rbox(-0.3 + i * 0.045, 1.37, -0.15, 0.035, 0.22, 0.16, 0.004);
		b.mat([0.6, 0.6, 0.56], 0.8).push().translate(0.05, 0.739, 0.05).rotY(0.2).rbox(0, 0, 0, 0.21, 0.006, 0.3, 0.002).pop();
	}),
	// Steel lockers, three doors wide.
	lockers: piece(12, 0.008, (b, c) => {
		b.mat([0.42, 0.46, 0.48], 0.4, 0.5, M.PLAIN, 1).rbox(0, 0.9, 0, 0.9, 1.8, 0.45, 0.012);
		if (c) return;
		for (let i = 0; i < 3; i++) {
			const x = -0.3 + i * 0.3;
			b.mat([0.46, 0.5, 0.52], 0.4, 0.5, M.PLAIN, 1).bev(x, 0.92, 0.226, 0.285, 1.72, 0.008);
			b.mat(CHROME, 0.3, 0.9).bev(x + 0.1, 0.95, 0.233, 0.02, 0.1, 0.008);
			for (let k = 0; k < 4; k++) b.mat([0.2, 0.22, 0.24], 0.5).bev(x, 1.55 + k * 0.03, 0.2315, 0.18, 0.01, 0.003);
		}
	}),
	// A partition of office screens, 1.2 m wide: cloth panels in a steel frame, on feet.
	screen: piece(12, 0.008, (b, c) => {
		b.mat([1, 1, 1], 0.95, 0, M.FABRIC, 1).rbox(0, 0.85, 0, 1.16, 1.4, 0.03, 0.008);
		b.mat(STEEL, 0.35, 0.8).rbox(0, 1.57, 0, 1.2, 0.03, 0.04, 0.008);
		for (const x of [-0.59, 0.59]) { b.rbox(x, 0.8, 0, 0.03, 1.58, 0.04, 0.008); if (!c) b.rbox(x, 0.012, 0, 0.05, 0.024, 0.4, 0.008); }
	}),
	// A water boiler and cups on a small cupboard: where an office makes its tea.
	teaPoint: piece(8, 0.012, (b, c) => {
		b.mat(WHITE, 0.4).rbox(0, 0.4, 0, 0.7, 0.8, 0.42, 0.012);
		b.mat(ENAMEL, 0.25).lathe(-0.15, 0, [[0.1, 0.8], [0.11, 0.84], [0.11, 1.04], [0.08, 1.1], [0, 1.11]], n(c, 18));
		if (c) return;
		b.mat(BLACK, 0.4).rbox(-0.15, 1.0, 0.1, 0.08, 0.06, 0.03, 0.008);
		for (let i = 0; i < 4; i++) b.mat([0.56, 0.54, 0.5], 0.3).lathe(0.1 + (i % 2) * 0.1, -0.08 + (i >> 1) * 0.11, [[0.025, 0.8], [0.034, 0.805], [0.036, 0.87], [0.032, 0.87], [0.03, 0.81], [0, 0.81]], 12);
		b.mat([0.2, 0.36, 0.2], 0.5).rbox(0.2, 0.845, 0.12, 0.12, 0.09, 0.08, 0.006);
	})
};
