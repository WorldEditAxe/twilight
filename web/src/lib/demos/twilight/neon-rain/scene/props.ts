// The things a Tokyo back street is full of, each built once as a mesh and then placed many times (instancing):
// window bays, air conditioners, sign boxes, lanterns, vending machines, scooters, bicycles, rubbish, crates, poles.
// Every builder takes `coarse`: the stand-in drawn far away, with the small parts left out.
//
// Conventions: metres; a prop stands on y = 0, centred on x, its front towards +z.

import { M, MeshBuilder, auditScope, rng, type Mesh } from './mesh';

type RGB = [number, number, number];
const ALU: RGB = [0.6, 0.61, 0.62], DARK: RGB = [0.07, 0.07, 0.08], RUBBER: RGB = [0.03, 0.03, 0.03], WHITE: RGB = [0.78, 0.78, 0.76];
const STEEL: RGB = [0.42, 0.43, 0.44], RUST: RGB = [0.3, 0.16, 0.09];

/** A frame of four bars around (x, y), outer size w x h. */
function frame(b: MeshBuilder, x: number, y: number, z: number, w: number, h: number, bar: number, depth: number): void {
	b.bev(x, y + h / 2 - bar / 2, z, w, bar, depth).bev(x, y - h / 2 + bar / 2, z, w, bar, depth);
	b.bev(x - w / 2 + bar / 2, y, z, bar, h - bar * 2, depth).bev(x + w / 2 - bar / 2, y, z, bar, h - bar * 2, depth);
}

/** A fan behind its guard, facing +z at (x, y, z): the dished recess, the hub and three blades, and the guard's rings
 *  of wire on their spokes. Nothing of it is drawn on: the blades are blades. */
export function fanGrille(b: MeshBuilder, x: number, y: number, z: number, r: number, coarse: boolean): void {
	const n = coarse ? 10 : 24;
	b.push().translate(x, y, z).rotX(Math.PI / 2);
	b.mat([0.02, 0.02, 0.022], 0.6).lathe(0, 0, [[0, -0.05 * r * 4], [r * 0.9, -0.05 * r * 4], [r, 0]], n);
	b.mat([0.16, 0.17, 0.18], 0.4, 0.5).lathe(0, 0, [[0, -0.008], [r * 0.18, -0.01], [r * 0.2, -0.04], [0, -0.05]], coarse ? 6 : 14);
	for (let i = 0; i < 3; i++) b.push().rotY(i * 2.094).translate(r * 0.55, -0.03, 0).rotX(0.5).blob(0, 0, 0, r * 0.38, 0.004, r * 0.2, coarse ? 6 : 12).pop();
	b.mat([0.62, 0.62, 0.6], 0.4, 0.7);
	for (let k = 1; k <= (coarse ? 2 : 5); k++) b.torus(0, 0, 0, (r * k) / (coarse ? 2 : 5), coarse ? 0.006 : 0.004, n, coarse ? 4 : 6);
	if (!coarse) for (let i = 0; i < 8; i++) { const a = i * 0.7854; b.tube([[Math.cos(a) * r * 0.1, 0.004, Math.sin(a) * r * 0.1], [Math.cos(a) * r, 0.004, Math.sin(a) * r]], 0.004, 6); }
	b.pop();
}

/** The outdoor unit of an air conditioner, on the origin. */
function condenser(b: MeshBuilder, x: number, y: number, z: number, coarse: boolean): void {
	b.mat([0.5, 0.5, 0.47], 0.45, 0.3);
	b.rbox(x, y + 0.28, z, 0.78, 0.56, 0.3, coarse ? 0.004 : 0.02);
	fanGrille(b, x - 0.1, y + 0.28, z + 0.151, 0.22, coarse);
	if (coarse) return;
	b.mat(DARK, 0.6, 0.2).bev(x - 0.3, y - 0.02, z, 0.05, 0.04, 0.34).bev(x + 0.3, y - 0.02, z, 0.05, 0.04, 0.34);
	b.mat([0.55, 0.55, 0.52], 0.6).tube([[x + 0.39, y + 0.2, z - 0.05], [x + 0.46, y + 0.2, z - 0.1], [x + 0.47, y + 0.5, z - 0.16], [x + 0.47, y + 1.1, z - 0.17]], 0.022, 10);
}

/**
 * A bay of a facade, one floor high (3.1 m) and 1.9 m wide, standing 0 m out from the wall plane z = 0.
 *   0 sliding window   1 window over an air conditioner   2 balcony   3 small window, vent and pipes   4 office glazing
 *   5 blank bay: louvre, conduit, meter
 */
/** (The frames only: the wall has a hole behind each, with real glass in it and a real room behind: scene/buildings.ts.) */
export function windowBay(kind: number, coarse: boolean): Mesh {
	const b = new MeshBuilder();
	b.fine = !coarse;
	auditScope('building: window', coarse);
	const sash = (x: number, y: number, w: number, h: number, panes: number) => {
		b.mat(ALU, 0.35, 0.9);
		frame(b, x, y, 0.035, w, h, 0.05, 0.07);
		for (let i = 0; i < panes; i++) {
			const pw = (w - 0.1) / panes, px = x - (w - 0.1) / 2 + pw * (i + 0.5);
			if (!coarse && i > 0) b.mat(ALU, 0.35, 0.9).bev(px - pw / 2, y, 0.05, 0.035, h - 0.1, 0.03);
		}
		if (!coarse) {
			b.mat([0.5, 0.5, 0.48], 0.6).bev(x, y - h / 2 - 0.03, 0.06, w + 0.12, 0.05, 0.14);        // sill
			b.mat(ALU, 0.4, 0.8).bev(x, y + h / 2 + 0.03, 0.05, w + 0.08, 0.03, 0.1);                 // drip
		}
	};
	if (kind === 0 || kind === 1) {
		sash(0, 1.65, 1.5, 1.25, 2);
		if (kind === 1) {
			condenser(b, 0.25, 0.22, 0.2, coarse);
			if (!coarse) b.mat(STEEL, 0.5, 0.8).bev(0.25, 0.19, 0.2, 0.9, 0.03, 0.42).bev(-0.1, 0.08, 0.2, 0.03, 0.2, 0.4).bev(0.6, 0.08, 0.2, 0.03, 0.2, 0.4);
		}
	} else if (kind === 2) {
		sash(0, 1.15, 1.6, 2.05, 2);
		b.mat([0.4, 0.4, 0.39], 0.8, 0, M.CONCRETE).bev(0, 0.06, 0.45, 1.88, 0.12, 0.9);
		b.mat(DARK, 0.45, 0.8);
		b.bev(0, 1.12, 0.87, 1.88, 0.04, 0.04).bev(-0.92, 1.12, 0.45, 0.04, 0.04, 0.86).bev(0.92, 1.12, 0.45, 0.04, 0.04, 0.86);
		if (coarse) b.bev(0, 0.62, 0.87, 1.88, 0.96, 0.02);
		else {
			for (let i = 0; i <= 12; i++) b.bev(-0.92 + (i * 1.84) / 12, 0.62, 0.87, 0.018, 1.0, 0.018);
			for (let i = 1; i < 5; i++) { b.bev(-0.92, 0.62, 0.45 - 0.43 + i * 0.17, 0.018, 1.0, 0.018); b.bev(0.92, 0.62, 0.02 + i * 0.17, 0.018, 1.0, 0.018); }
			// A pole for the washing, a condenser in the corner.
			b.mat(ALU, 0.3, 0.9).tube([[-0.9, 1.75, 0.6], [0.9, 1.75, 0.6]], 0.014, 5);
			condenser(b, -0.45, 0.12, 0.42, false);
		}
	} else if (kind === 3) {
		sash(-0.35, 1.9, 0.7, 0.6, 1);
		b.mat(ALU, 0.4, 0.8).cyl(0.5, 0, 0.1, 0, 0.09, 0.09, 10);
		if (!coarse) {
			b.mat([0.62, 0.62, 0.6], 0.5, 0.2);
			b.push().translate(0.5, 2.2, 0.0).rotX(Math.PI / 2).cyl(0, 0, 0.14, 0, 0.11, 0.13, 12).pop();
			b.mat([0.55, 0.52, 0.45], 0.6).tube([[0.78, 0, 0.06], [0.78, 3.1, 0.06]], 0.045, 8);
			b.mat(STEEL, 0.5, 0.7).bev(0.78, 0.8, 0.07, 0.14, 0.03, 0.12).bev(0.78, 2.4, 0.07, 0.14, 0.03, 0.12);
			b.mat([0.3, 0.3, 0.3], 0.6).tube([[-0.85, 0, 0.03], [-0.85, 1.4, 0.03], [-0.7, 1.5, 0.03], [0.3, 1.5, 0.03], [0.5, 1.6, 0.03], [0.5, 2.1, 0.03]], 0.016, 5);
		}
	} else if (kind === 4) {
		b.mat(ALU, 0.3, 0.9);
		frame(b, 0, 1.6, 0.03, 1.84, 2.3, 0.06, 0.08);
		b.mat(ALU, 0.3, 0.9).bev(0, 1.6, 0.045, 0.05, 2.2, 0.06);
		if (!coarse) b.bev(0, 1.0, 0.05, 1.76, 0.04, 0.05);
	} else {
		b.mat([0.5, 0.5, 0.48], 0.5, 0.6, M.RIBBED).rbox(-0.3, 1.9, 0.02, 0.8, 0.6, 0.04, 0.006);
		if (!coarse) {
			b.mat([0.62, 0.6, 0.55], 0.5, 0.3).rbox(0.5, 1.3, 0.07, 0.36, 0.5, 0.14, 0.015);
			b.mat([0.25, 0.25, 0.25], 0.6).tube([[0.5, 1.55, 0.05], [0.5, 3.1, 0.05]], 0.02, 5).tube([[0.42, 1.05, 0.05], [0.42, 0, 0.05]], 0.02, 5);
			b.mat([0.25, 0.25, 0.25], 0.6).tube([[-0.9, 2.6, 0.03], [0.9, 2.6, 0.03]], 0.014, 5).tube([[-0.9, 2.66, 0.03], [0.9, 2.66, 0.03]], 0.014, 5);
		}
	}
	auditScope('');
	return b.build();
}

/** A unit box of light: the two faces across x are the sign (blade signs hang with them along the street); each face
 *  sits in a raised steel frame. */
export function bladeBox(): Mesh {
	const b = new MeshBuilder();
	b.mat(DARK, 0.4, 0.6).box(0, 0, 0, 1, 1, 1, '+y-y+z-z');
	b.mat([0, 0, 0], 0.2, 0, M.SIGN).box(0, 0, 0, 1, 1, 1, '+x-x');
	b.mat([0.14, 0.14, 0.15], 0.4, 0.7);
	for (const x of [-0.5, 0.5]) { for (const y of [-0.492, 0.492]) b.rbox(x, y, 0, 0.3, 0.016, 1.0, 0.006); for (const z of [-0.47, 0.47]) b.rbox(x, 0, z, 0.3, 1.0, 0.06, 0.006); }
	return b.build();
}
/** A unit box whose front (+z) is `material`: sign boards, screens, posters, paint (lying down). A boxed one is a light
 *  box: its face sits in a raised frame, on a case. */
export function panel(material: number, boxed: boolean): Mesh {
	const b = new MeshBuilder();
	if (boxed) {
		b.mat(DARK, 0.4, 0.6).rbox(0, 0, -0.52, 1, 1, 0.96, 0.012);
		b.mat([0.14, 0.14, 0.15], 0.4, 0.7);
		for (const y of [-0.492, 0.492]) b.rbox(0, y, -0.06, 1.0, 0.016, 0.3, 0.006);
		for (const x of [-0.494, 0.494]) b.rbox(x, 0, -0.06, 0.012, 1.0, 0.3, 0.005);
	}
	b.mat([0, 0.1, 0], 0.2, 0, material).box(0, 0, 0, 1, 1, 0.0, '+z');
	return b.build();
}
/** The arm a blade sign hangs from: unit length along z. */
export function bracket(): Mesh {
	const b = new MeshBuilder();
	b.mat(DARK, 0.5, 0.8).box(0, 0, 0.5, 0.05, 0.05, 1).box(0, -0.12, 0.3, 0.03, 0.03, 0.66);
	return b.build();
}

/** A noren: the split curtain in a shop's doorway, 1 wide and 1 high, hanging from y = 0: four panels of cloth in
 *  folds on a bamboo pole, the shop's name printed across them (the print is the instance's picture). */
export function noren(coarse: boolean): Mesh {
	const b = new MeshBuilder();
	b.fine = !coarse;
	b.mat([1, 1, 1], 0.8, 0, M.POSTER);
	for (let k = 0; k < 4; k++) {
		const cols = coarse ? 2 : 8, rows = coarse ? 2 : 6, x0 = -0.5 + k * 0.25 + 0.006, width = 0.238, base = b.vertexCount;
		// (sewn together along the top fifth, parted below: each panel hangs a little its own way)
		const at = (i: number, j: number): [number, number, number] => { const s = i / cols, t = j / rows; return [x0 + s * width, -t, (0.012 * Math.sin(s * 6.3 + k * 1.7) + 0.02 * Math.sin(k * 2.3 + 1)) * t * t + 0.006 * Math.sin(t * 7 + k)]; };
		for (let j = 0; j <= rows; j++) for (let i = 0; i <= cols; i++) {
			const p = at(i, j), px = at(i + 0.2, j), py = at(i, j + 0.2);
			const e1 = [px[0] - p[0], px[1] - p[1], px[2] - p[2]], e2 = [py[0] - p[0], py[1] - p[1], py[2] - p[2]];
			b.vertex(p, [-(e1[1] * e2[2] - e1[2] * e2[1]), -(e1[2] * e2[0] - e1[0] * e2[2]), -(e1[0] * e2[1] - e1[1] * e2[0])], (k + i / cols) / 4, j / rows);
		}
		for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) { const q = base + j * (cols + 1) + i; b.tri(q, q + cols + 1, q + cols + 2); b.tri(q, q + cols + 2, q + 1); b.tri(q, q + cols + 2, q + cols + 1); b.tri(q, q + 1, q + cols + 2); }
	}
	b.mat([0.45, 0.36, 0.16], 0.5).push().translate(0, 0.012, 0).rotZ(Math.PI / 2).cyl(0, -0.56, 0.56, 0, 0.014, 0.014, coarse ? 6 : 10).pop();
	return b.build();
}

/** A paper lantern, 0.5 m tall, hanging from y = 0 down. */
export function lantern(coarse: boolean): Mesh {
	const b = new MeshBuilder();
	b.fine = !coarse;
	const n = coarse ? 8 : 16, profile: [number, number][] = [];
	for (let i = 0; i <= (coarse ? 5 : 10); i++) {
		const t = i / (coarse ? 5 : 10), a = t * Math.PI;
		profile.push([0.07 + 0.125 * Math.pow(Math.sin(a), 0.75), -0.5 + 0.42 * t]);
	}
	b.mat([1, 1, 1], 0.7, 0, M.SIGN).lathe(0, 0, profile, n);
	b.mat([0.03, 0.03, 0.03], 0.5).cyl(0, -0.54, -0.5, 0, 0.075, 0.075, n).cyl(0, -0.08, -0.04, 0, 0.075, 0.075, n);
	if (!coarse) b.tube([[0, -0.04, 0], [0, 0, 0]], 0.006, 4);
	return b.build();
}

/** A drinks machine: 1.0 wide, 1.83 high, 0.72 deep. Behind its window (a pane of real glass, added where the machine
 *  is placed) a lit cabinet of three shelves of bottles and cans, a price and a button under each; below, the coin and
 *  note slots, the change cup and the flap the drink drops behind. */
export function vendingMachine(coarse: boolean, body: RGB): Mesh {
	const b = new MeshBuilder(), n = coarse ? 6 : 12;
	b.fine = !coarse;
	auditScope('street: vending machine', coarse);
	// The case: sides, top, back, the base, and the front below the window; the window's surround.
	b.mat(body, 0.35, 0.3);
	b.rbox(-0.48, 0.94, 0, 0.04, 1.8, 0.72, 0.012).rbox(0.48, 0.94, 0, 0.04, 1.8, 0.72, 0.012).rbox(0, 1.82, 0, 1.0, 0.04, 0.72, 0.012).rbox(0, 0.94, -0.34, 0.96, 1.8, 0.04, 0.01);
	b.rbox(0, 0.42, 0.33, 0.96, 0.76, 0.06, 0.012).rbox(0, 1.74, 0.33, 0.96, 0.12, 0.06, 0.012);
	b.mat(DARK, 0.6).rbox(0, 0.02, 0, 0.96, 0.04, 0.68, 0.008);
	// The cabinet: a white back wall lit from above (the instance makes it glow), shelves, drinks.
	b.mat([1, 1, 0.97], 0.5, 0, M.EMISSIVE).box(0, 1.24, 0.12, 0.92, 0.88, 0.001, '+z');
	b.mat([0.3, 0.3, 0.32], 0.4, 0.5).rbox(0, 0.81, 0.2, 0.92, 0.02, 0.26, 0.004);
	const tones: RGB[] = [[0.6, 0.08, 0.06], [0.08, 0.35, 0.15], [0.55, 0.45, 0.06], [0.1, 0.2, 0.5], [0.5, 0.25, 0.05], [0.4, 0.42, 0.44], [0.3, 0.1, 0.35], [0.05, 0.3, 0.4]];
	for (let k = 0; k < 3; k++) {
		const y = 0.86 + k * 0.29;
		b.mat([0.4, 0.4, 0.42], 0.4, 0.5).rbox(0, y - 0.012, 0.22, 0.92, 0.02, 0.2, 0.004);
		for (let i = 0; i < (coarse ? 5 : 10); i++) {
			const x = -0.405 + i * (coarse ? 0.2 : 0.09), tone = tones[(i * 3 + k * 5) % 8], bottle = (i + k) % 3 !== 0;
			if (bottle) {
				b.mat(tone, 0.25).lathe(x, 0.22, [[0, y], [0.03, y], [0.032, y + 0.01], [0.032, y + 0.12], [0.026, y + 0.15], [0.013, y + 0.18], [0.013, y + 0.2]], n);
				if (!coarse) b.mat([0.56, 0.56, 0.54], 0.4).cyl(x, y + 0.2, y + 0.215, 0.22, 0.015, 0.015, 8).mat([0.58, 0.58, 0.55], 0.5).lathe(x, 0.22, [[0.0325, y + 0.04], [0.0325, y + 0.1]], n);
			} else {
				b.mat(tone, 0.3, 0.6).lathe(x, 0.22, [[0, y], [0.028, y], [0.032, y + 0.008], [0.032, y + 0.11], [0.028, y + 0.12], [0, y + 0.122]], n);
			}
			if (coarse) continue;
			// Its price on the shelf's edge, and its button: blue for cold, red for hot.
			b.mat([0.58, 0.58, 0.55], 0.5).bev(x, y - 0.035, 0.322, 0.06, 0.022, 0.004);
			b.mat(k === 0 && i > 5 ? [1, 0.2, 0.1] : [0.2, 0.5, 1], 0.3, 0, M.EMISSIVE).push().translate(x, y - 0.035, 0.325).rotX(Math.PI / 2).cyl(0.018, 0, 0.004, 0, 0.006, 0.006, 8).pop();
		}
	}
	b.mat([1, 1, 0.95], 0.3, 0, M.EMISSIVE).rbox(0, 1.676, 0.3, 0.9, 0.012, 0.03, 0.004);     // the tube over the cabinet
	if (!coarse) {
		// The brow, the coin slot and its plate, the note slot, the return lever, the change cup, the flap.
		b.mat(body, 0.35, 0.3).rbox(0, 1.86, 0.05, 1.02, 0.04, 0.82, 0.012);
		b.mat([0.56, 0.57, 0.58], 0.3, 0.9).rbox(0.34, 0.66, 0.362, 0.16, 0.2, 0.008, 0.004);
		b.mat([0.02, 0.02, 0.02], 0.4).bev(0.34, 0.71, 0.3665, 0.006, 0.04, 0.002).bev(0.34, 0.63, 0.3665, 0.08, 0.008, 0.002);
		b.mat([0.3, 0.3, 0.32], 0.4, 0.6).push().translate(0.39, 0.7, 0.366).rotX(Math.PI / 2).cyl(0, 0, 0.012, 0, 0.012, 0.012, 10).pop();
		b.mat([0.03, 0.03, 0.035], 0.5).rbox(0.34, 0.5, 0.355, 0.12, 0.08, 0.016, 0.006).rbox(-0.1, 0.25, 0.352, 0.56, 0.2, 0.016, 0.008);
		b.mat([0.2, 0.2, 0.22], 0.35, 0.4).rbox(-0.1, 0.33, 0.364, 0.5, 0.02, 0.012, 0.004);
		b.mat([0.2, 1, 0.5], 0.3, 0, M.EMISSIVE).box(0.34, 0.585, 0.3665, 0.05, 0.016, 0.001, '+z');
	}
	auditScope('');
	return b.build();
}

/** A wheel standing in the x = 0 plane, axle along x. */
function wheel(b: MeshBuilder, y: number, z: number, radius: number, tyre: number, coarse: boolean, spokes = 0): void {
	b.push().translate(0, y, z).rotZ(Math.PI / 2);
	b.mat(RUBBER, 0.85).torus(0, 0, 0, radius - tyre, tyre, coarse ? 10 : 22, coarse ? 4 : 8);
	if (spokes) {
		b.mat(ALU, 0.3, 0.9).torus(0, 0, 0, radius - tyre * 2.1, tyre * 0.45, coarse ? 10 : 22, 4);
		b.cyl(0, -0.04, 0.04, 0, 0.03, 0.03, 8);
		if (!coarse) for (let i = 0; i < spokes; i++) {
			const a = (i / spokes) * Math.PI * 2;
			b.tube([[Math.cos(a) * 0.03, (i % 2 ? 0.03 : -0.03), Math.sin(a) * 0.03], [Math.cos(a + 0.5) * (radius - tyre * 2), 0, Math.sin(a + 0.5) * (radius - tyre * 2)]], 0.0035, 3);
		}
	} else {
		b.mat(STEEL, 0.4, 0.8).cyl(0, -0.05, 0.05, 0, radius - tyre * 1.9, radius - tyre * 1.9, coarse ? 8 : 16);
	}
	b.pop();
}

/** A delivery scooter (the kind every noodle shop has), 1.8 m long along z. `tint` colours the body. */
export function scooter(coarse: boolean): Mesh {
	const b = new MeshBuilder();
	wheel(b, 0.22, 0.62, 0.22, 0.065, coarse);
	wheel(b, 0.22, -0.62, 0.22, 0.065, coarse);
	const body = (): MeshBuilder => b.mat([0.85, 0.85, 0.85], 0.3, 0.1, M.PLAIN, 1);
	// Floor, the shield in front of the legs, the body under the seat, the tail.
	if (coarse) {
		body().box(0, 0.3, 0.05, 0.3, 0.1, 0.7).box(0, 0.62, 0.42, 0.4, 0.62, 0.08).box(0, 0.5, -0.45, 0.32, 0.4, 0.75);
	} else {
		body().rbox(0, 0.3, 0.05, 0.3, 0.09, 0.72, 0.03);
		b.push().translate(0, 0.62, 0.42).rotX(-0.22).rbox(0, 0, 0, 0.42, 0.66, 0.07, 0.03).pop();
		body().rbox(0, 0.5, -0.45, 0.32, 0.42, 0.78, 0.07);
		body().rbox(0, 0.36, 0.62, 0.16, 0.06, 0.5, 0.025);                                // front mudguard
		b.mat(STEEL, 0.35, 0.9).tube([[-0.06, 0.24, 0.62], [-0.06, 0.6, 0.5], [-0.06, 0.95, 0.4]], 0.018, 6).tube([[0.06, 0.24, 0.62], [0.06, 0.6, 0.5], [0.06, 0.95, 0.4]], 0.018, 6);
		b.mat(DARK, 0.5, 0.5).tube([[-0.3, 1.02, 0.33], [-0.12, 0.98, 0.4], [0.12, 0.98, 0.4], [0.3, 1.02, 0.33]], 0.014, 6, true);
		b.mat(RUBBER, 0.8).tube([[-0.31, 1.02, 0.33], [-0.21, 1.0, 0.36]], 0.019, 6, true).tube([[0.31, 1.02, 0.33], [0.21, 1.0, 0.36]], 0.019, 6, true);
		b.mat(STEEL, 0.25, 0.9).tube([[-0.2, 1.0, 0.36], [-0.25, 1.18, 0.34]], 0.006, 4).tube([[0.2, 1.0, 0.36], [0.25, 1.18, 0.34]], 0.006, 4);
		b.mat([0.5, 0.55, 0.6], 0.05, 0, M.GLASS).box(-0.26, 1.21, 0.34, 0.11, 0.07, 0.012).box(0.26, 1.21, 0.34, 0.11, 0.07, 0.012);
		b.mat(STEEL, 0.4, 0.9).push().translate(0.17, 0.3, -0.5).rotX(Math.PI / 2 - 0.12).cyl(0, -0.3, 0.3, 0, 0.045, 0.04, 10).pop();   // exhaust
		b.mat(STEEL, 0.45, 0.8).box(0, 0.26, -0.35, 0.2, 0.2, 0.3);
		b.mat(DARK, 0.5, 0.6).tube([[-0.12, 0.05, -0.05], [-0.16, 0.3, -0.12]], 0.012, 5);    // stand
		// Number plate, lamps.
		b.mat(WHITE, 0.4).box(0, 0.48, -0.9, 0.17, 0.1, 0.01);
	}
	b.mat(RUBBER, 0.6).rbox(0, 0.76, -0.32, 0.28, 0.09, 0.56, 0.04);                      // seat
	b.mat([0.55, 0.55, 0.52], 0.3, 0, M.PLAIN, 0).rbox(0, 1.0, -0.72, 0.42, 0.42, 0.42, coarse ? 0.01 : 0.04);   // the delivery box
	b.mat(STEEL, 0.4, 0.8).box(0, 0.78, -0.72, 0.3, 0.03, 0.36);
	b.mat([1, 0.95, 0.8], 0.2, 0, M.GLASS).box(0, 0.86, 0.47, 0.14, 0.1, 0.02);
	b.mat([0.6, 0.02, 0.02], 0.25, 0, M.GLASS).box(0, 0.6, -0.85, 0.12, 0.06, 0.02);
	return b.build();
}

/** A city bicycle with a basket, 1.75 m long along z. */
export function bicycle(coarse: boolean): Mesh {
	const b = new MeshBuilder();
	wheel(b, 0.34, 0.55, 0.34, 0.018, coarse, coarse ? 0 : 14);
	wheel(b, 0.34, -0.55, 0.34, 0.018, coarse, coarse ? 0 : 14);
	const tube = (path: [number, number, number][], r = 0.016) => b.tube(path, r, coarse ? 4 : 6);
	b.mat([0.7, 0.7, 0.7], 0.3, 0.6, M.PLAIN, 1);
	tube([[0, 0.34, -0.55], [0, 0.3, -0.1], [0, 0.78, 0.38]]);                  // the low step-through frame
	tube([[0, 0.3, -0.1], [0, 0.82, -0.22]]);
	tube([[0, 0.34, -0.55], [0, 0.6, -0.2]], 0.01);
	tube([[0, 0.34, 0.55], [0, 0.78, 0.38], [0, 1.0, 0.32]], 0.014);
	b.mat(STEEL, 0.3, 0.9);
	tube([[-0.26, 1.02, 0.2], [-0.1, 1.0, 0.32], [0.1, 1.0, 0.32], [0.26, 1.02, 0.2]], 0.011);
	tube([[0, 0.82, -0.22], [0, 0.92, -0.25]], 0.012);
	b.mat(RUBBER, 0.7).rbox(0, 0.95, -0.27, 0.16, 0.05, 0.26, 0.02);
	if (!coarse) {
		b.mat(STEEL, 0.4, 0.8);
		// Mudguards, the basket's wires, the stand, pedals.
		for (const z of [0.55, -0.55]) {
			const arc: [number, number, number][] = [];
			for (let i = 0; i <= 8; i++) { const a = -0.3 + (i / 8) * 2.4; arc.push([0, 0.34 + Math.sin(a) * 0.37, z - Math.cos(a) * 0.37 * (z > 0 ? -1 : 1)]); }
			b.tube(arc, 0.02, 4);
		}
		for (let i = 0; i <= 5; i++) {
			const x = -0.16 + i * 0.064;
			tube([[x, 1.0, 0.42], [x, 0.76, 0.44], [x, 0.76, 0.7], [x, 1.0, 0.74]], 0.004);
		}
		for (let i = 0; i <= 3; i++) {
			const y = 0.78 + i * 0.075;
			tube([[-0.17, y, 0.43], [0.17, y, 0.43], [0.17, y, 0.72], [-0.17, y, 0.72], [-0.17, y, 0.43]], 0.004);
		}
		tube([[0, 0.34, -0.55], [0.12, 0.02, -0.6]], 0.008);
		tube([[-0.1, 0.3, -0.1], [0.1, 0.3, -0.1]], 0.012);
		b.mat(DARK, 0.6).box(-0.14, 0.2, -0.1, 0.09, 0.02, 0.06).box(0.14, 0.42, -0.1, 0.09, 0.02, 0.06);
		b.mat(STEEL, 0.4, 0.8).box(0, 0.7, -0.55, 0.14, 0.015, 0.34);                  // the rack
	}
	return b.build();
}

/** Rubbish put out for the morning: a heap of knotted bags (45 l, translucent white, as the ward requires). */
export function rubbish(coarse: boolean, seed: number): Mesh {
	const b = new MeshBuilder(), random = rng(seed);
	const count = 3 + Math.floor(random() * 3);
	for (let i = 0; i < count; i++) {
		const r = 0.24 + random() * 0.1, x = (random() - 0.5) * 0.9, z = (random() - 0.5) * 0.5, lift = i >= 3 ? 0.36 : 0;
		const phase = random() * 9;
		b.mat(i % 4 === 3 ? [0.1, 0.25, 0.5] : [0.72, 0.72, 0.68], 0.3, 0, M.BAG, 1);
		b.blob(x, r * 0.78 + lift, z, r * 1.1, r * 0.85, r, coarse ? 8 : 14, (d) => {
			const sag = d[1] < 0 ? 1 - 0.3 * d[1] * d[1] : 1;
			return sag * (1 + 0.1 * Math.sin(d[0] * 7 + phase) * Math.cos(d[2] * 6 + phase) + 0.06 * Math.sin(d[1] * 11 + phase * 2));
		});
		if (!coarse) b.cyl(x, r * 1.5 + lift, r * 1.75 + lift, z, 0.03, 0.06, 6);      // the knot
	}
	return b.build();
}

/** Beer crates, stacked; a keg beside them. */
export function crates(coarse: boolean, seed: number): Mesh {
	const b = new MeshBuilder(), random = rng(seed);
	const stacks = 1 + Math.floor(random() * 2);
	for (let s = 0; s < stacks; s++) {
		const n = 2 + Math.floor(random() * 3), x = s * 0.5 - (stacks - 1) * 0.25;
		for (let i = 0; i < n; i++) {
			const color: RGB = random() < 0.5 ? [0.75, 0.6, 0.08] : random() < 0.5 ? [0.6, 0.08, 0.06] : [0.08, 0.2, 0.5];
			b.push().translate(x + (random() - 0.5) * 0.03, i * 0.31, 0).rotY((random() - 0.5) * 0.15);
			b.mat(color, 0.45, 0, M.PLAIN);
			if (coarse) b.box(0, 0.155, 0, 0.44, 0.3, 0.36);
			else {
				b.box(0, 0.02, 0, 0.44, 0.04, 0.36);
				frame(b, 0, 0.155, 0.17, 0.44, 0.3, 0.035, 0.02);
				frame(b, 0, 0.155, -0.17, 0.44, 0.3, 0.035, 0.02);
				b.box(-0.21, 0.155, 0, 0.02, 0.3, 0.32).box(0.21, 0.155, 0, 0.02, 0.3, 0.32);
				b.box(0, 0.155, 0.17, 0.44, 0.03, 0.02).box(0, 0.155, -0.17, 0.44, 0.03, 0.02);
				// The bottles' necks.
				if (i === n - 1) { b.mat([0.25, 0.14, 0.04], 0.1, 0, M.GLASS); for (let k = 0; k < 12; k++) b.cyl(-0.15 + (k % 4) * 0.1, 0.05, 0.36, -0.1 + Math.floor(k / 4) * 0.1, 0.03, 0.014, 6); }
			}
			b.pop();
		}
	}
	if (random() < 0.7) {
		const x = stacks * 0.25 + 0.3;
		b.mat(ALU, 0.3, 0.95).lathe(x, 0.05, [[0.17, 0], [0.19, 0.03], [0.19, 0.12], [0.2, 0.14], [0.19, 0.16], [0.19, 0.36], [0.2, 0.38], [0.19, 0.4], [0.19, 0.5], [0.17, 0.53], [0.0, 0.53]], coarse ? 8 : 14);
	}
	return b.build();
}

/** Cardboard boxes gone soft in the rain. */
export function cartons(seed: number): Mesh {
	const b = new MeshBuilder(), random = rng(seed);
	let y = 0;
	for (let i = 0; i < 3 + Math.floor(random() * 2); i++) {
		const w = 0.4 + random() * 0.25, h = 0.25 + random() * 0.2, d = 0.35 + random() * 0.15;
		b.push().translate((random() - 0.5) * 0.1, y, (random() - 0.5) * 0.1).rotY((random() - 0.5) * 0.6);
		b.mat([0.42, 0.31, 0.19], 0.85, 0, M.FABRIC).box(0, h / 2, 0, w, h, d);
		b.mat([0.5, 0.42, 0.3], 0.5).box(0, h + 0.001, 0, w * 0.12, 0.002, d);          // tape
		b.pop();
		y += h;
		if (random() < 0.3) y = 0;
	}
	return b.build();
}

/** A sign that stands on the pavement: a box of light on a foot, both faces showing. */
export function standingSign(coarse: boolean): Mesh {
	const b = new MeshBuilder();
	b.mat(DARK, 0.5, 0.5);
	if (coarse) b.box(0, 0.62, 0, 0.5, 1.08, 0.14, '+x-x+y-y');
	else {
		b.rbox(0, 0.62, 0, 0.5, 1.1, 0.14, 0.02);
		b.box(0, 0.03, 0, 0.56, 0.06, 0.4).cyl(-0.22, 0, 0.05, 0.16, 0.03, 0.03, 8).cyl(0.22, 0, 0.05, 0.16, 0.03, 0.03, 8).cyl(-0.22, 0, 0.05, -0.16, 0.03, 0.03, 8).cyl(0.22, 0, 0.05, -0.16, 0.03, 0.03, 8);
		b.mat([0.1, 0.1, 0.1], 0.6).tube([[0.2, 0.1, -0.08], [0.3, 0.02, -0.3], [0.5, 0.015, -0.9]], 0.012, 5);    // its cable
	}
	b.mat([0, 0, 0], 0.15, 0, M.SIGN).box(0, 0.62, 0.071, 0.44, 1.02, 0.001, '+z').box(0, 0.62, -0.071, 0.44, 1.02, 0.001, '-z');
	return b.build();
}

/** A traffic cone; with `bar`, half of a cone-and-bar barrier. */
export function cone(coarse: boolean): Mesh {
	const b = new MeshBuilder(), n = coarse ? 8 : 14;
	b.mat([0.85, 0.2, 0.03], 0.5).lathe(0, 0, [[0.14, 0.03], [0.1, 0.25]], n);
	b.mat(WHITE, 0.4).lathe(0, 0, [[0.1, 0.25], [0.075, 0.42]], n);
	b.mat([0.85, 0.2, 0.03], 0.5).lathe(0, 0, [[0.075, 0.42], [0.03, 0.7], [0.0, 0.7]], n);
	b.mat([0.06, 0.06, 0.06], 0.7).box(0, 0.015, 0, 0.36, 0.03, 0.36);
	return b.build();
}

/** A clear vinyl umbrella: open on the ground (0), or furled in a stand with others (1). */
export function umbrella(kind: number, coarse: boolean): Mesh {
	const b = new MeshBuilder();
	if (kind === 0) {
		b.push().translate(0, 0.42, 0).rotZ(1.15);
		const profile: [number, number][] = [];
		for (let i = 0; i <= 5; i++) { const t = i / 5; profile.push([0.5 * Math.cos(t * 1.25) + 0.02, 0.5 + 0.3 * Math.sin(t * 1.25) - 0.3]); }
		b.mat([0.82, 0.86, 0.88], 0.12, 0, M.PLAIN, 1).lathe(0, 0, profile, 8);
		b.mat(STEEL, 0.3, 0.9).tube([[0, 0.5, 0], [0, -0.35, 0]], 0.006, 5);
		b.mat(WHITE, 0.4).tube([[0, -0.35, 0], [0, -0.42, 0], [0.04, -0.46, 0], [0.08, -0.42, 0]], 0.012, 6, true);
		if (!coarse) for (let i = 0; i < 8; i++) { const a = (i / 8) * Math.PI * 2; b.mat(STEEL, 0.3, 0.9).tube([[0, 0.5, 0], [Math.cos(a) * 0.5, 0.2, Math.sin(a) * 0.5]], 0.003, 3); }
		b.pop();
	} else {
		b.mat(DARK, 0.5, 0.7);
		frame(b, 0, 0.5, 0.12, 0.5, 0.03, 0.03, 0.03);
		b.box(0, 0.5, -0.12, 0.5, 0.03, 0.03).box(-0.24, 0.26, 0, 0.03, 0.5, 0.03).box(0.24, 0.26, 0, 0.03, 0.5, 0.03).box(0, 0.03, 0, 0.5, 0.03, 0.26);
		const random = rng(5);
		for (let i = 0; i < 5; i++) {
			const x = -0.18 + i * 0.09, lean = (random() - 0.5) * 0.2;
			b.mat(i % 2 ? [0.82, 0.86, 0.88] : [0.1, 0.1, 0.12], 0.25).lathe(x, lean * 0.3, [[0.008, 0.04], [0.03, 0.3], [0.035, 0.7], [0.012, 0.78]], 6);
			b.mat(WHITE, 0.4).tube([[x, 0.78, lean * 0.3], [x, 0.92, lean * 0.3], [x + 0.03, 0.95, lean * 0.3], [x + 0.06, 0.91, lean * 0.3]], 0.01, 5, true);
		}
	}
	return b.build();
}

/** A plant in a pot: someone waters it. */
export function plant(coarse: boolean, seed: number): Mesh {
	const b = new MeshBuilder(), random = rng(seed);
	b.mat([0.42, 0.2, 0.12], 0.8).lathe(0, 0, [[0.11, 0], [0.16, 0.26], [0.17, 0.28], [0.14, 0.28], [0.0, 0.25]], coarse ? 8 : 12);
	const leaves = coarse ? 10 : 34;
	for (let i = 0; i < leaves; i++) {
		const a = random() * Math.PI * 2, tilt = 0.2 + random() * 1.0, len = 0.25 + random() * 0.4, w = 0.035 + random() * 0.03;
		b.push().translate(0, 0.26, 0).rotY(a).rotZ(tilt);
		b.mat([0.05 + random() * 0.05, 0.2 + random() * 0.14, 0.05], 0.35);
		b.quad([0, 0, -0.008], [0, 0, 0.008], [0.04, len * 0.55, w], [0.04, len * 0.55, -w]);
		b.quad([0.04, len * 0.55, -w], [0.04, len * 0.55, w], [0.16, len, 0.004], [0.16, len, -0.004]);
		b.pop();
	}
	return b.build();
}

/** A stool at a counter. */
export function stool(): Mesh {
	const b = new MeshBuilder();
	b.mat([0.5, 0.06, 0.05], 0.4).cyl(0, 0.44, 0.5, 0, 0.16, 0.16, 12);
	b.mat(STEEL, 0.3, 0.9).cyl(0, 0.02, 0.44, 0, 0.02, 0.02, 6).cyl(0, 0, 0.02, 0, 0.15, 0.13, 12);
	return b.build();
}

/** A utility pole, 9 m, loaded the way Tokyo loads them: cross-arms, three transformer cans, a lamp, boxes, bands. */
export function utilityPole(coarse: boolean): Mesh {
	const b = new MeshBuilder(), n = coarse ? 6 : 12;
	b.mat([0.36, 0.36, 0.35], 0.85, 0, M.CONCRETE).cyl(0, 0, 9.4, 0, 0.16, 0.11, n);
	b.mat([0.8, 0.65, 0.05], 0.5).cyl(0, 0.3, 1.5, 0, 0.165, 0.158, n, false);                // the yellow and black band
	if (!coarse) for (let i = 0; i < 4; i++) b.mat([0.04, 0.04, 0.04], 0.5).cyl(0, 0.45 + i * 0.3, 0.6 + i * 0.3, 0, 0.168, 0.165, n, false);
	b.mat(STEEL, 0.5, 0.8);
	for (const y of [8.9, 8.2, 7.2]) {
		b.box(0, y, 0, 1.9, 0.07, 0.07);
		if (!coarse) for (const x of [-0.85, -0.45, 0.45, 0.85]) { b.mat([0.75, 0.75, 0.72], 0.25).lathe(x, 0, [[0.02, y + 0.03], [0.05, y + 0.06], [0.03, y + 0.09], [0.05, y + 0.12], [0.02, y + 0.15]], 8); b.mat(STEEL, 0.5, 0.8); }
	}
	// Transformers: grey cans on a bracket, with their bushings.
	for (const x of [-0.42, 0.42]) {
		b.mat([0.45, 0.47, 0.48], 0.4, 0.5).cyl(x, 6.1, 6.95, 0.12, 0.24, 0.24, n);
		if (!coarse) {
			b.cyl(x, 6.95, 7.0, 0.12, 0.25, 0.2, n);
			b.mat([0.75, 0.75, 0.72], 0.25).cyl(x - 0.08, 7.0, 7.16, 0.12, 0.025, 0.035, 6).cyl(x + 0.08, 7.0, 7.16, 0.12, 0.025, 0.035, 6);
		}
	}
	b.mat(STEEL, 0.5, 0.8).box(0, 6.05, 0.1, 1.3, 0.06, 0.4);
	// The street lamp on its arm.
	b.tube([[0, 5.2, 0.1], [0, 5.5, 0.6], [0, 5.55, 1.3]], 0.03, 6);
	b.mat([0.5, 0.5, 0.5], 0.4, 0.6).rbox(0, 5.52, 1.5, 0.22, 0.1, 0.5, 0.03);
	b.mat([0.85, 1, 0.95], 0.3, 0, M.EMISSIVE).box(0, 5.465, 1.5, 0.16, 0.01, 0.4);
	if (!coarse) {
		b.mat([0.55, 0.55, 0.5], 0.5, 0.3).rbox(0.2, 3.4, 0, 0.22, 0.5, 0.2, 0.02).rbox(-0.2, 4.3, 0, 0.2, 0.34, 0.18, 0.02);
		b.mat([0.1, 0.1, 0.1], 0.6).tube([[0.2, 3.15, 0], [0.19, 1.6, 0.02], [0.17, 0, 0.02]], 0.02, 5);
		// Coils of spare cable, as the linesmen leave them.
		b.push().translate(0, 7.7, 0.2).rotX(Math.PI / 2).torus(0, 0, 0, 0.22, 0.02, 14, 5).torus(0, 0.03, 0, 0.2, 0.02, 14, 5).pop();
		b.mat([0.1, 0.4, 0.2], 0.4).box(0, 2.2, 0.165, 0.2, 0.5, 0.004);                  // the address plate
	}
	return b.build();
}

/** A rooftop water tank on legs. */
export function waterTank(coarse: boolean): Mesh {
	const b = new MeshBuilder(), n = coarse ? 8 : 16;
	b.mat([0.62, 0.6, 0.52], 0.5, 0.2).cyl(0, 1.2, 3.4, 0, 1.1, 1.1, n).cyl(0, 3.4, 3.7, 0, 1.1, 0.2, n);
	b.mat(STEEL, 0.6, 0.7);
	for (const [x, z] of [[-0.8, -0.8], [0.8, -0.8], [-0.8, 0.8], [0.8, 0.8]]) b.box(x, 0.6, z, 0.08, 1.2, 0.08);
	if (!coarse) {
		b.tube([[-0.8, 0.2, -0.8], [0.8, 1.1, -0.8]], 0.02, 4).tube([[-0.8, 0.2, 0.8], [0.8, 1.1, 0.8]], 0.02, 4).tube([[1.12, 0, 0], [1.12, 3.4, 0]], 0.03, 5);
		for (let i = 0; i < 4; i++) b.torus(0, 1.5 + i * 0.6, 0, 1.105, 0.02, n, 4);
	}
	return b.build();
}

/** The steel lattice a rooftop billboard stands on: fills x -0.5..0.5, y 0..1, behind the board (scaled to fit). */
export function truss(): Mesh {
	const b = new MeshBuilder();
	b.mat(RUST, 0.7, 0.6);
	for (let i = 0; i <= 4; i++) {
		const x = -0.5 + i * 0.25;
		b.box(x, 0.5, -0.02, 0.02, 1, 0.03);
		b.tube([[x, 0.6, -0.03], [x, 0, -0.45]], 0.012, 4);
		if (i < 4) b.tube([[x, 0, -0.02], [x + 0.25, 0.5, -0.02], [x, 1, -0.02]], 0.01, 4);
	}
	b.box(0, 0.02, -0.02, 1, 0.03, 0.03).box(0, 0.98, -0.02, 1, 0.03, 0.03).box(0, 0.5, -0.02, 1, 0.025, 0.03);
	return b.build();
}

/** A manhole cover, 0.66 m. */
export function manhole(): Mesh {
	// A cast-iron cover in its frame: a raised rim, rings of studs, two keyholes. (It was a picture of one, on a square.)
	const b = new MeshBuilder();
	b.fine = true;
	auditScope('street: manhole');
	b.mat([0.09, 0.085, 0.08], 0.5, 0.85).lathe(0, 0, [[0.33, 0], [0.33, 0.006], [0.31, 0.01], [0.295, 0.006], [0.28, 0.008], [0, 0.008]], 32);
	for (let ring = 1; ring <= 4; ring++) for (let i = 0; i < ring * 7; i++) { const a = (i / (ring * 7)) * Math.PI * 2 + ring; b.blob(Math.cos(a) * ring * 0.064, 0.008, Math.sin(a) * ring * 0.064, 0.014, 0.005, 0.014, 6); }
	b.blob(0, 0.008, 0, 0.03, 0.006, 0.03, 10);
	b.mat([0.01, 0.01, 0.01], 0.9);
	for (const x of [-0.2, 0.2]) b.cyl(x, 0.0085, 0.009, 0.09, 0.012, 0.012, 8);
	auditScope('');
	return b.build();
}
/** A drain grating in the gutter. */
export function grating(): Mesh {
	const b = new MeshBuilder();
	b.mat([0.12, 0.12, 0.12], 0.5, 0.9);
	frame(b, 0, 0, 0, 0.5, 0.4, 0.04, 0.02);
	for (let i = 0; i < 7; i++) b.bev(-0.18 + i * 0.06, 0, 0, 0.02, 0.34, 0.016);
	b.mat([0.005, 0.005, 0.005], 1).box(0, 0, -0.02, 0.46, 0.36, 0.001, '+z');
	const out = new MeshBuilder();
	void out;
	return b.build();
}

/** A train car: 19.5 m along x, riding with its floor at y = 0. Its windows are holes: through them, the carriage as
 *  it is at night with nobody in it: the benches along both sides, the poles by the doors, the rail of straps, the
 *  lit panels of the ceiling (the instance makes them glow). */
export function trainCar(coarse: boolean, head: boolean): Mesh {
	const b = new MeshBuilder();
	b.fine = !coarse;
	auditScope('street: train', coarse);
	const SKIN: RGB = [0.56, 0.58, 0.6], r = coarse ? 0.01 : 0.04;
	// The body: floor, roof, ends, and each side as a sill, a band over the windows, and the posts between them.
	b.mat(SKIN, 0.3, 0.85);
	b.rbox(0, 0.45, 0, 19.5, 0.14, 2.9, r).rbox(0, 3.04, 0, 19.5, 0.14, 2.9, r).rbox(-9.72, 1.75, 0, 0.06, 2.6, 2.9, 0.02).rbox(9.72, 1.75, 0, 0.06, 2.6, 2.9, 0.02);
	for (const z of [-1.42, 1.42]) {
		b.mat(SKIN, 0.3, 0.85).rbox(0, 0.9, z, 19.5, 0.8, 0.06, 0.02).rbox(0, 2.76, z, 19.5, 0.44, 0.06, 0.02);
		for (let x = -9.6; x <= 9.61; x += 1.6) b.rbox(x, 1.92, z, 0.34, 1.26, 0.06, 0.02);
		b.mat([0.1, 0.5, 0.25], 0.35, 0.2).rbox(0, 0.95, z + Math.sign(z) * 0.028, 19.5, 0.22, 0.012, 0.005);     // the line's colour
	}
	b.mat(DARK, 0.6, 0.5).rbox(-6.5, 0.1, 0, 3.2, 0.6, 2.2, 0.05).rbox(6.5, 0.1, 0, 3.2, 0.6, 2.2, 0.05).rbox(0, 0.2, 0, 6, 0.4, 2.4, 0.05);
	// Inside. The ceiling's lamps are what one sees from the street below.
	b.mat([1, 0.96, 0.86], 0.4, 0, M.EMISSIVE);
	for (let x = -8.8; x <= 8.81; x += 1.6) b.rbox(x, 2.955, 0, 1.3, 0.02, 0.5, 0.008);
	b.mat([0.5, 0.5, 0.46], 0.6).box(0, 2.968, 0, 19.3, 0.004, 2.7, '-y');
	b.mat([0.25, 0.26, 0.27], 0.6).box(0, 0.522, 0, 19.3, 0.004, 2.7, '+y');
	for (const z of [-1.12, 1.12]) for (let x = -7.2; x <= 7.21; x += 4.8) {
		b.mat([0.1, 0.32, 0.2], 0.9, 0, M.FABRIC).rbox(x, 0.95, z, 3.0, 0.12, 0.46, 0.04).rbox(x, 1.28, z + Math.sign(z) * 0.2, 3.0, 0.5, 0.08, 0.035);
		if (coarse) continue;
		b.mat([0.62, 0.63, 0.65], 0.25, 0.9);
		for (const e of [-1.6, 1.6]) b.tube([[x + e, 0.52, z * 0.82], [x + e, 2.96, z * 0.82]], 0.018, 10);
		b.tube([[x - 1.6, 2.5, z * 0.82], [x + 1.6, 2.5, z * 0.82]], 0.014, 8);
		for (let k = -4; k <= 4; k++) { b.mat([0.5, 0.5, 0.48], 0.6).tube([[x + k * 0.35, 2.5, z * 0.82], [x + k * 0.35, 2.3, z * 0.82]], 0.006, 6); b.push().translate(x + k * 0.35, 2.24, z * 0.82).rotX(Math.PI / 2).rotZ(Math.PI / 2).torus(0, 0, 0, 0.06, 0.008, 14, 6).pop(); }
	}
	if (!coarse) {
		b.mat([0.5, 0.5, 0.5], 0.5, 0.6).rbox(-4, 3.2, 0, 3, 0.25, 1.6, 0.04).rbox(4, 3.2, 0, 3, 0.25, 1.6, 0.04);
		b.mat(STEEL, 0.4, 0.8).tube([[-1, 3.1, 0], [0, 4.0, 0], [1, 3.1, 0]], 0.03, 10).rbox(0, 4.0, 0, 0.08, 0.04, 1.6, 0.01);
	}
	if (head) {
		b.mat([1, 0.95, 0.85], 0.2, 0, M.EMISSIVE).rbox(9.76, 1.0, 0.9, 0.02, 0.16, 0.3, 0.008).rbox(9.76, 1.0, -0.9, 0.02, 0.16, 0.3, 0.008);
		b.mat([0.02, 0.02, 0.02], 0.08, 0, M.GLASS).rbox(9.756, 2.0, 0, 0.012, 1.0, 2.3, 0.004);
	}
	auditScope('');
	return b.build();
}

/** A delivery drone: a pod under four rotors, lamps at the tips. */
export function drone(): Mesh {
	const b = new MeshBuilder();
	b.mat([0.12, 0.12, 0.14], 0.35, 0.6).rbox(0, 0, 0, 0.9, 0.35, 1.3, 0.12);
	b.mat([0.8, 0.5, 0.05], 0.4).rbox(0, -0.4, 0, 0.6, 0.45, 0.7, 0.05);
	for (const [x, z] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
		b.mat(DARK, 0.4, 0.7).tube([[0, 0.05, 0], [x * 1.1, 0.12, z * 1.1]], 0.05, 6);
		b.cyl(x * 1.1, 0.1, 0.28, z * 1.1, 0.09, 0.07, 8);
		b.mat([0.2, 0.2, 0.22], 0.2, 0.3).cyl(x * 1.1, 0.29, 0.3, z * 1.1, 0.75, 0.75, 14);     // the rotor's blur
	}
	return b.build();
}
/** A small lamp: a unit cube of light (navigation lights, tail lights, bulbs on a string). */
export function lamp(): Mesh {
	const b = new MeshBuilder();
	b.mat([1, 1, 1], 0.3, 0, M.EMISSIVE, 1).blob(0, 0, 0, 0.5, 0.5, 0.5, 8);
	return b.build();
}

/** A small van, parked or passing: 3.4 m along x, facing +x. */
export function van(coarse: boolean): Mesh {
	const b = new MeshBuilder();
	b.mat([0.8, 0.8, 0.8], 0.25, 0.3, M.PLAIN, 1);
	if (coarse) b.box(0, 1.0, 0, 3.4, 1.5, 1.48);
	else { b.rbox(0, 0.72, 0, 3.4, 0.85, 1.48, 0.1); b.rbox(-0.15, 1.45, 0, 3.0, 0.8, 1.42, 0.14); }
	b.mat([0.02, 0.025, 0.03], 0.06, 0, M.GLASS);
	b.box(1.36, 1.45, 0, 0.02, 0.56, 1.2).box(-0.2, 1.48, 0.715, 2.5, 0.5, 0.01).box(-0.2, 1.48, -0.715, 2.5, 0.5, 0.01).box(-1.655, 1.5, 0, 0.01, 0.46, 1.1);
	b.mat(DARK, 0.6).box(0, 0.3, 0, 3.3, 0.16, 1.4);
	for (const x of [-1.05, 1.1]) for (const z of [-0.66, 0.66]) {
		b.push().translate(x, 0.29, z).rotX(Math.PI / 2);
		b.mat(RUBBER, 0.85).cyl(0, -0.09, 0.09, 0, 0.29, 0.29, coarse ? 8 : 16);
		b.mat(STEEL, 0.4, 0.8).cyl(0, -0.095, 0.095, 0, 0.17, 0.17, 8);
		b.pop();
	}
	b.mat([1, 0.96, 0.85], 0.2, 0, M.EMISSIVE).box(1.705, 0.78, 0.52, 0.01, 0.14, 0.26).box(1.705, 0.78, -0.52, 0.01, 0.14, 0.26);
	b.mat([1, 0.05, 0.03], 0.2, 0, M.EMISSIVE).box(-1.705, 0.85, 0.56, 0.01, 0.2, 0.14).box(-1.705, 0.85, -0.56, 0.01, 0.2, 0.14);
	return b.build();
}

/** A sliding door leaf, 1.5 m wide and 2.3 m tall, standing on y = 0: glass in a steel frame (the glass is so clean it
 *  is not drawn), or a timber lattice with paper behind for the ramen bar. */
export function doorLeaf(timber: boolean): Mesh {
	const b = new MeshBuilder();
	b.fine = true;
	if (timber) {
		b.mat([0.22, 0.13, 0.07], 0.55, 0, M.WOOD);
		frame(b, 0, 1.15, 0, 1.5, 2.3, 0.07, 0.05);
		for (let i = 1; i < 12; i++) b.bev(-0.75 + i * 0.125, 1.15, 0, 0.022, 2.2, 0.03);
		for (const y of [0.7, 1.5]) b.bev(0, y, 0, 1.4, 0.04, 0.035);
		b.mat([0.95, 0.82, 0.6], 0.6, 0, M.EMISSIVE).box(0, 1.15, -0.012, 1.38, 2.18, 0.002, '+z-z');
	} else {
		b.mat(ALU, 0.3, 0.9);
		frame(b, 0, 1.15, 0, 1.5, 2.3, 0.06, 0.05);
		b.bev(0, 1.05, 0.035, 1.1, 0.04, 0.03);
		b.mat([0.1, 0.5, 0.25], 0.4).bev(0, 1.5, 0, 0.9, 0.12, 0.012);
		b.mat([0.85, 0.85, 0.82], 0.4).bev(0.3, 0.6, 0, 0.3, 0.3, 0.012).bev(-0.4, 0.5, 0, 0.2, 0.2, 0.012);
	}
	return b.build();
}

/** An arcade cabinet: 0.7 wide, 1.75 high; its screen and its marquee are pictures from the atlas, moving. */
export function cabinet(coarse = false): Mesh {
	const b = new MeshBuilder();
	b.fine = !coarse;
	if (coarse) {
		b.mat([0.06, 0.05, 0.1], 0.4, 0.2).bev(0, 0.5, -0.05, 0.7, 1.0, 0.7).box(0, 1.35, -0.2, 0.7, 0.8, 0.4, '+x-x+y-z');
		b.mat([0, 0.1, 0], 0.1, 0, M.SCREEN).box(0, 1.36, 0.005, 0.56, 0.5, 0, '+z');
		return b.build();
	}
	// The cabinet's shell, bevelled; a bezel round the screen; coin door, speaker grille, T-moulding along the edges.
	b.mat([0.02, 0.02, 0.03], 0.3, 0.3).rbox(0, 1.36, -0.01, 0.64, 0.6, 0.03, 0.01);
	b.mat([0.5, 0.5, 0.52], 0.3, 0.9).rbox(0, 0.45, 0.302, 0.22, 0.3, 0.012, 0.004).bev(0, 0.5, 0.31, 0.05, 0.012, 0.004);
	for (let i = 0; i < 7; i++) b.mat([0.01, 0.01, 0.01], 0.7).box(-0.12 + i * 0.04, 1.075, 0.302, 0.012, 0.05, 0.002, '+z');
	b.mat([0.9, 0.2, 0.6], 0.3).bev(-0.352, 0.9, -0.05, 0.006, 1.7, 0.02).bev(0.352, 0.9, -0.05, 0.006, 1.7, 0.02);
	for (const x of [0.02, 0.14, 0.26]) for (const z of [0, 0.07]) b.push().translate(0, 1.02, 0.12).rotX(-0.5).mat(x > 0.1 ? [0.9, 0.2, 0.2] : [0.2, 0.4, 0.9], 0.3).cyl(x, 0.02, 0.034, z - 0.05, 0.022, 0.02, 8).pop();
	b.mat([0.06, 0.05, 0.1], 0.4, 0.2).rbox(0, 0.5, -0.05, 0.7, 1.0, 0.7, 0.02).rbox(0, 1.35, -0.2, 0.7, 0.8, 0.4, 0.02);
	b.push().translate(0, 1.02, 0.12).rotX(-0.5).mat([0.1, 0.1, 0.14], 0.3, 0.3).bev(0, 0, 0, 0.66, 0.04, 0.36);
	b.mat([0.8, 0.1, 0.1], 0.3).cyl(-0.18, 0.02, 0.1, 0, 0.015, 0.015, 6).blob(-0.18, 0.12, 0, 0.035, 0.035, 0.035, 8);
	b.mat([0.9, 0.7, 0.1], 0.3).cyl(0.08, 0.02, 0.035, 0, 0.03, 0.03, 8).cyl(0.2, 0.02, 0.035, 0.04, 0.03, 0.03, 8).pop();
	b.push().translate(0, 1.36, 0.005).rotX(-0.14).mat([0, 0.1, 0], 0.1, 0, M.SCREEN).box(0, 0, 0, 0.56, 0.5, 0, '+z').pop();
	b.mat([0, 0.1, 0], 0.4, 0, M.POSTER).quad([-0.31, 1.65, 0.012], [0.31, 1.65, 0.012], [0.31, 1.73, 0.012], [-0.31, 1.73, 0.012], [0.1, 0.25, 0.9, 0.4]);
	return b.build();
}

/** A strip of light, one unit long along x (the instance colours it; lights chase along it). */
export function strip(): Mesh {
	const b = new MeshBuilder();
	b.mat([1, 1, 1], 0.3, 0, M.EMISSIVE, 1);
	for (let i = 0; i < 24; i++) b.bev(-0.5 + (i + 0.5) / 24, 0, 0, 0.03, 0.02, 0.05);
	return b.build();
}

/** A drinks can (0) or a bottle (1), centred on its middle: small enough to kick down the street. */
export function litter(kind: number): Mesh {
	const b = new MeshBuilder();
	if (kind === 0) b.mat([0.8, 0.8, 0.8], 0.3, 0.9, M.PLAIN, 1).cyl(0, -0.06, 0.06, 0, 0.033, 0.033, 10);
	else b.mat([0.2, 0.35, 0.12], 0.08, 0, M.GLASS).lathe(0, 0, [[0.0, -0.11], [0.035, -0.11], [0.035, 0.02], [0.013, 0.07], [0.013, 0.11], [0.0, 0.11]], 10);
	return b.build();
}

/** A single cardboard carton (0), plastic bottle crate (1) or wooden packing crate (2), centred: loose, to be pushed,
 *  stacked and climbed. */
export function looseBox(kind: number): Mesh {
	const b = new MeshBuilder();
	if (kind === 0) {
		b.mat([0.45, 0.33, 0.2], 0.85, 0, M.FABRIC, 1).box(0, 0, 0, 0.5, 0.34, 0.42);
		b.mat([0.55, 0.47, 0.34], 0.5).box(0, 0.171, 0, 0.5, 0.002, 0.06, '+y').box(0.251, 0.08, 0, 0.002, 0.18, 0.06, '+x').box(-0.251, 0.08, 0, 0.002, 0.18, 0.06, '-x');
	} else if (kind === 2) {
		// A wooden packing crate, half a metre each way: heavy enough to climb on.
		b.mat([0.36, 0.25, 0.14], 0.7, 0, M.WOOD).box(0, 0, 0, 0.5, 0.5, 0.5);
		b.mat([0.28, 0.19, 0.1], 0.7, 0, M.WOOD);
		for (const z of [0.255, -0.255]) { frame(b, 0, 0, z, 0.5, 0.5, 0.07, 0.012); b.push().translate(0, 0, z).rotZ(Math.PI / 4).box(0, 0, 0, 0.6, 0.06, 0.012).pop(); }
		for (const x of [0.255, -0.255]) b.box(x, 0.215, 0, 0.012, 0.07, 0.5).box(x, -0.215, 0, 0.012, 0.07, 0.5);
	} else {
		b.mat([0.8, 0.8, 0.8], 0.45, 0, M.PLAIN, 1).box(0, -0.13, 0, 0.46, 0.04, 0.36);
		for (const z of [0.17, -0.17]) { frame(b, 0, 0, z, 0.46, 0.3, 0.04, 0.02); b.box(0, 0, z, 0.46, 0.03, 0.02); }
		b.box(-0.22, 0, 0, 0.02, 0.3, 0.32).box(0.22, 0, 0, 0.02, 0.3, 0.32);
	}
	return b.build();
}

/** A stool at a counter: a round cushion on a chrome column with a foot ring. The instance tints the cushion. */
export function barStool(coarse: boolean): Mesh {
	const b = new MeshBuilder(), n = coarse ? 8 : 16;
	b.fine = !coarse;
	b.mat([0.9, 0.9, 0.9], 0.45, 0, M.VINYL, 1).lathe(0, 0, [[0.0, 0.6], [0.15, 0.6], [0.175, 0.625], [0.18, 0.66], [0.16, 0.69], [0.0, 0.7]], coarse ? n : 24);
	b.mat(STEEL, 0.2, 0.95).cyl(0, 0.03, 0.6, 0, 0.025, 0.025, 8).lathe(0, 0, [[0.2, 0.0], [0.2, 0.015], [0.05, 0.04], [0.03, 0.06]], n);
	if (!coarse) b.torus(0, 0.28, 0, 0.14, 0.01, 16, 5).tube([[0.03, 0.28, 0], [0.14, 0.28, 0]], 0.008, 4).tube([[-0.03, 0.28, 0], [-0.14, 0.28, 0]], 0.008, 4);
	return b.build();
}

/**
 * Something on a shop's shelf, standing on y = 0, its label a picture from the atlas (the instance says which):
 *   0 bottle   1 can   2 box   3 bag (crisps)   4 rice ball   5 cup of noodles   6 magazine   7 a soft toy (tinted)
 */
export function product(kind: number, coarse: boolean): Mesh {
	const b = new MeshBuilder(), n = coarse ? 6 : 12;
	b.fine = !coarse;
	const label = (): MeshBuilder => b.mat([1, 1, 1], 0.35, 0, M.POSTER);
	if (kind === 0) {
		b.mat([0.75, 0.85, 0.8], 0.08, 0, M.GLASS).lathe(0, 0, [[0.0, 0], [0.03, 0], [0.032, 0.01], [0.032, 0.04]], n).lathe(0, 0, [[0.032, 0.13], [0.03, 0.15], [0.014, 0.185], [0.013, 0.205]], n);
		label().lathe(0, 0, [[0.0325, 0.04], [0.0325, 0.13]], n, -1);
		b.mat([0.9, 0.9, 0.88], 0.4).cyl(0, 0.2, 0.215, 0, 0.015, 0.015, n);
	} else if (kind === 1) {
		label().lathe(0, 0, [[0.031, 0.008], [0.033, 0.014], [0.033, 0.11], [0.03, 0.118]], n, -1);
		b.mat([0.75, 0.76, 0.78], 0.25, 0.95).cyl(0, 0, 0.008, 0, 0.027, 0.031, n).cyl(0, 0.118, 0.122, 0, 0.03, 0.027, n);
	} else if (kind === 2) {
		b.mat([0.56, 0.55, 0.5], 0.6).rbox(0, 0.08, 0, 0.12, 0.16, 0.045, coarse ? 0.001 : 0.004);
		label().box(0, 0.08, 0, 0.112, 0.152, 0.0456, '+z-z');
	} else if (kind === 3) {
		// A pillow of foil: pinched flat at the top and bottom seams.
		// A pillow pack: a flat packet, puffed, sealed in a fin at each end.
		label().rbox(0, 0.09, 0, 0.125, 0.16, 0.04, 0.018);
		// (the printed faces, upright: the rounded box's own mapping turns the picture on its side)
		label().quad([-0.055, 0.018, 0.0206], [0.055, 0.018, 0.0206], [0.055, 0.162, 0.0206], [-0.055, 0.162, 0.0206]);
		label().quad([0.055, 0.018, -0.0206], [-0.055, 0.018, -0.0206], [-0.055, 0.162, -0.0206], [0.055, 0.162, -0.0206]);
		b.mat([0.8, 0.8, 0.82], 0.25, 0.8).box(0, 0.176, 0, 0.125, 0.014, 0.003).box(0, 0.006, 0, 0.125, 0.014, 0.003);
	} else if (kind === 4) {
		// A rice ball in its wrapper: a triangle with rounded corners.
		const pts: [number, number][] = [];
		for (let i = 0; i < 12; i++) { const a = (i / 12) * Math.PI * 2 + Math.PI / 2, r = 0.05 / Math.max(0.6, Math.cos(((a - Math.PI / 2 + Math.PI / 3) % ((2 * Math.PI) / 3)) - Math.PI / 3)); pts.push([Math.cos(a) * Math.min(r, 0.06), 0.05 + Math.sin(a) * Math.min(r, 0.06)]); }
		for (let i = 0; i < 12; i++) {
			const p = pts[i], q = pts[(i + 1) % 12];
			b.mat([0.9, 0.9, 0.88], 0.25).quad([p[0], p[1], 0.016], [q[0], q[1], 0.016], [q[0], q[1], -0.016], [p[0], p[1], -0.016]);
			label().quad([0, 0.05, 0.016], [p[0], p[1], 0.016], [q[0], q[1], 0.016], [0, 0.05, 0.016], [0.5 + p[0] * 8, 0.5, 0.5 + q[0] * 8, 0.5 - q[1] * 4]);
			b.mat([0.9, 0.9, 0.88], 0.25).quad([0, 0.05, -0.016], [q[0], q[1], -0.016], [p[0], p[1], -0.016], [0, 0.05, -0.016]);
		}
	} else if (kind === 5) {
		label().lathe(0, 0, [[0.036, 0.004], [0.05, 0.098]], n, -1);
		b.mat([0.92, 0.9, 0.86], 0.35).cyl(0, 0, 0.004, 0, 0.034, 0.036, n).lathe(0, 0, [[0.05, 0.098], [0.054, 0.1], [0.054, 0.104], [0.0, 0.106]], n);
	} else if (kind === 6) {
		b.push().rotX(-0.3);
		label().box(0, 0.15, 0.004, 0.21, 0.29, 0.001, '+z');
		b.mat([0.58, 0.57, 0.54], 0.6).rbox(0, 0.15, 0, 0.21, 0.29, 0.007, 0.002);
		b.pop();
	} else {
		b.mat([0.9, 0.9, 0.9], 0.9, 0, M.FABRIC, 1).blob(0, 0.07, 0, 0.065, 0.07, 0.06, coarse ? 6 : 10).blob(0, 0.16, 0, 0.055, 0.05, 0.05, coarse ? 6 : 10);
		if (!coarse) { b.blob(-0.045, 0.2, 0, 0.022, 0.026, 0.015, 6).blob(0.045, 0.2, 0, 0.022, 0.026, 0.015, 6).blob(-0.07, 0.08, 0.02, 0.02, 0.035, 0.02, 6).blob(0.07, 0.08, 0.02, 0.02, 0.035, 0.02, 6); b.mat([0.03, 0.03, 0.03], 0.2).blob(-0.02, 0.17, 0.046, 0.007, 0.007, 0.005, 5).blob(0.02, 0.17, 0.046, 0.007, 0.007, 0.005, 5); }
	}
	return b.build();
}
