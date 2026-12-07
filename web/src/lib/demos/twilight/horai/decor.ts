// The garden's set dressing: what makes the island look lived in and tended, though nobody is to be seen. A dry
// garden of raked gravel and standing stones behind the house, a stone water basin by the veranda, potted trees along
// it, guardian lion-dogs, an offering box and a rack of prayer plaques before the torii, a straw rope with paper
// streamers around the great tree and stone steps up to it, bamboo groves on the rim, strings of paper lanterns over
// the hamlet's yard and the path, wood stacks, baskets, a low snow-viewing lantern by the lake. Everything registers
// its light (lights.ts) and what one would bump into (DECOR_SOLIDS).

import { fireBox, lanternRoof, type Solid } from './architecture.ts';
import { addLight } from './lights.ts';
import { MAT, MeshBuilder, addSphere, placement } from './mesh.ts';
import { pole, rbox, rotation, roundRect, sculpt, sdf, stoneField, sweep, tag, translation, turned, turnedPoly, union, within, type Field, type Section } from './shapes.ts';
import { BRIDGE_SITE, HAMLET, HOUSE, TAU, TORII, TREE, edgeRadius, fbm, groundHeight, noise2, rng, type Vec3 } from './world.ts';

/** Materials 40..59 (shaders/materials-decor.glsl). */
export const DMAT = { GRAVEL: 40, MOSS: 41, CHOCHIN: 42, POT: 43, ENDGRAIN: 44, CULM: 45 } as const;

export const DECOR_SOLIDS: Solid[] = [];
/** Leaf cards the set dressing adds (bamboo sprays): scatter.ts puts them in the ground cards' buffer. Twelve floats each, as there. */
export const DECOR_CARDS: number[] = [];
/** Floors the set dressing adds: none so far (its stone steps are low enough to walk up). */
export function decorFloor(_x: number, _z: number): number | null {
	return null;
}

const post = (x: number, z: number, r: number, top?: number) => DECOR_SOLIDS.push({ kind: 'circle', x, z, r, top });
const y = (x: number, z: number) => groundHeight(x, z);

/** A paper lantern hanging at p (its top), lit. */
function chochin(b: MeshBuilder, p: Vec3, lit: boolean) {
	turned(b, [p[0], p[1] - 0.34, p[2]], [[0.05, 0], [0.085, 0.018], [0.115, 0.05], [0.138, 0.095], [0.15, 0.16], [0.138, 0.225], [0.115, 0.27], [0.085, 0.302], [0.05, 0.32]], 24, DMAT.CHOCHIN);
	turned(b, [p[0], p[1] - 0.03, p[2]], [[0.055, 0], [0.055, 0.03], [0.0, 0.03]], 12, MAT.BLACK);
	if (lit) addLight({ pos: [p[0], p[1] - 0.25, p[2]], color: [1.9, 1.05, 0.42], range: 5.2, flicker: 0.12 });
}

/** Lanterns on a rope slung between two poles. */
function lanternString(b: MeshBuilder, a: [number, number], c: [number, number], count: number, height = 3.1) {
	const pa: Vec3 = [a[0], y(a[0], a[1]), a[1]], pc: Vec3 = [c[0], y(c[0], c[1]), c[1]];
	for (const p of [pa, pc]) {
		pole(b, p, [p[0], p[1] + height + 0.1, p[2]], 0.045, 0.035, 10, MAT.BAMBOO);
		post(p[0], p[2], 0.15);
	}
	const at = (t: number): Vec3 => [pa[0] + (pc[0] - pa[0]) * t, pa[1] + height + (pc[1] - pa[1]) * t - 0.45 * Math.sin(Math.PI * t), pa[2] + (pc[2] - pa[2]) * t];
	const rope = Array.from({ length: 17 }, (_, i) => at(i / 16));
	b.tube(rope, rope.map(() => 0.008), 5, MAT.STRAW);
	for (let i = 1; i <= count; i++) chochin(b, at(i / (count + 1)), i % 2 === 1);
}

/** A grove: culms in a loose clump, each with its sprays of leaves high up. */
function bamboo(b: MeshBuilder, cx: number, cz: number, count: number, seed: number) {
	const rand = rng(seed);
	for (let i = 0; i < count; i++) {
		const a = rand() * TAU, r = Math.sqrt(rand()) * 3.2;
		const x = cx + Math.cos(a) * r, z = cz + Math.sin(a) * r, g = y(x, z);
		if (Math.hypot(x, z) > edgeRadius(Math.atan2(z, x)) - 2) continue;   // not over the cliff
		const h = 7 + 5 * rand(), lean = 0.9 * rand(), la = rand() * TAU;
		// A living culm: green, jointed (the mesh swells a little at every node; the shader rings them), arching over
		// under the weight of its top.
		const N = 16, thick = 0.045 + 0.025 * rand();
		const path: Vec3[] = Array.from({ length: N + 1 }, (_, k) => {
			const t = k / N;
			return [x + Math.cos(la) * lean * t * t * (1 + 0.6 * t), g - 0.2 + h * t - 0.25 * lean * t * t * t, z + Math.sin(la) * lean * t * t * (1 + 0.6 * t)] as Vec3;
		});
		b.tube(path, path.map((_, k) => thick * (1 - 0.7 * Math.pow(k / N, 1.4)) * (k % 2 ? 1 : 1.07)), 7, DMAT.CULM, { uAround: 1, ao: (k) => 0.55 + 0.45 * Math.min(1, k / 3) });
		// Sprays of leaves on the upper half of the culm: cards, touching it (so nothing hangs in the air).
		for (let k = 0; k < 9; k++) {
			const t = 0.45 + 0.55 * rand(), i0 = Math.min(N - 1, Math.floor(t * N)), f = t * N - i0;
			const p = [0, 1, 2].map((c) => path[i0][c] + (path[i0 + 1][c] - path[i0][c]) * f);
			const side = rand() * TAU, size = 0.9 + 0.5 * rand(), gcol = 0.6 + 0.4 * rand();
			DECOR_CARDS.push(p[0] + Math.cos(side) * size * 0.3, p[1], p[2] + Math.sin(side) * size * 0.3, size, Math.cos(side) * 0.5, 0.8, Math.sin(side) * 0.5, 9, 0.09 * gcol, 0.2 * gcol, 0.05 * gcol, 0);
		}
		if (i % 3 === 0) post(x, z, 0.14);
	}
}

/** A curl of a carved mane: where it sits, how big, and the two directions across its face (the spiral winds in them). */
interface Curl { c: Vec3; r: number; n: Vec3; t1: Vec3; t2: Vec3; turn: number }
function curl(c: Vec3, r: number, out: Vec3, turn: number): Curl {
	const l = Math.hypot(out[0], out[1], out[2]) || 1, n: Vec3 = [out[0] / l, out[1] / l, out[2] / l];
	const h: Vec3 = Math.abs(n[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
	const t1: Vec3 = [h[1] * n[2] - h[2] * n[1], h[2] * n[0] - h[0] * n[2], h[0] * n[1] - h[1] * n[0]];
	const tl = Math.hypot(t1[0], t1[1], t1[2]);
	t1[0] /= tl; t1[1] /= tl; t1[2] /= tl;
	return { c, r, n, t1, t2: [n[1] * t1[2] - n[2] * t1[1], n[2] * t1[0] - n[0] * t1[2], n[0] * t1[1] - n[1] * t1[0]], turn };
}
/** The distance to a set of curls, each a boss with a spiral groove chiselled into its face. */
function curls(list: Curl[], x: number, y: number, z: number): number {
	let d = 1e9;
	for (const k of list) {
		const px = x - k.c[0], py = y - k.c[1], pz = z - k.c[2];
		let e = Math.hypot(px, py, pz) - k.r;
		if (e > 0.06) { d = Math.min(d, e); continue; }
		const u = px * k.t1[0] + py * k.t1[1] + pz * k.t1[2], v = px * k.t2[0] + py * k.t2[1] + pz * k.t2[2];
		const rr = Math.hypot(u, v) / k.r;
		e += k.r * 0.13 * Math.sin(k.turn * Math.atan2(v, u) + rr * 9.5) * Math.min(1, rr * 2.2);
		d = sdf.blend(d, e, 0.012);
	}
	return d;
}

/**
 * A guardian lion-dog as a field (shapes.ts sculpt), seated on y = 0 and facing +Z: haunches drawn up under a body
 * that rises to a deep chest, straight forelegs, a broad head turned a little towards the path, with heavy brows,
 * round eyes, a square muzzle and a mane of chiselled curls framing the face and running down the neck; a collar with
 * a bell; a tail like a flame. `open`: this one roars, its right paw on a pierced ball; the other's mouth is shut.
 */
function komainuField(open: boolean): Field {
	const { ball, limb, box, blend, carve } = sdf;
	const turn = open ? -0.22 : 0.22, ct = Math.cos(turn), st = Math.sin(turn), nod = 0.1, cn = Math.cos(nod), sn = Math.sin(nod);
	const HEAD: Vec3 = [0, 0.905, 0.2];
	// The mane: three rows of curls framing the face over the crown, a ruff under the jaw (head's frame) ...
	const crown: Curl[] = [];
	for (const [n, radius, back, size, from] of [[9, 0.185, 0.015, 0.058, 2.25], [8, 0.2, -0.085, 0.064, 2.35], [7, 0.175, -0.175, 0.062, 2.0]] as const)
		for (let i = 0; i < n; i++) {
			const a = (i / (n - 1) - 0.5) * 2 * from;
			crown.push(curl([Math.sin(a) * radius, Math.cos(a) * radius * 0.92 - 0.01, back], size * (0.92 + 0.16 * ((i * 7) % 3) / 2), [Math.sin(a), Math.cos(a), back < -0.1 ? -0.9 : 0.25], i % 2 ? 2 : -2));
		}
	crown.push(curl([0, 0.02, -0.215], 0.075, [0, 0.2, -1], 2));
	for (const sx of [-1, 1]) crown.push(curl([sx * 0.07, -0.185, 0.1], 0.045, [sx * 0.4, -0.6, 0.6], sx * 2));
	crown.push(curl([0, -0.2, 0.135], 0.04, [0, -0.5, 0.8], 2));
	// ... and locks down the neck, over the shoulders and on the chest (the body's frame).
	const ruff: Curl[] = [];
	for (let row = 0; row < 3; row++)
		for (let i = 0; i < 5; i++) {
			const a = 0.75 + i * 0.52 + (row % 2) * 0.26, y = 0.74 - row * 0.085, r = 0.165 + row * 0.022;
			for (const sx of [-1, 1]) ruff.push(curl([sx * Math.sin(a) * r, y - 0.05 * Math.cos(a), 0.1 + row * 0.012 + Math.cos(a) * r * 0.9], 0.05, [sx * Math.sin(a), 0.25, Math.cos(a)], sx * (i % 2 ? 2 : -2)));
		}
	for (const [cy, cz, r] of [[0.6, 0.315, 0.04], [0.52, 0.325, 0.036], [0.445, 0.315, 0.03]]) ruff.push(curl([0, cy, cz], r, [0, 0.1, 1], 2));
	for (const sx of [-1, 1]) {
		ruff.push(curl([sx * 0.215, 0.36, -0.08], 0.05, [sx, 0.1, 0], 3 * sx), curl([sx * 0.2, 0.55, 0.14], 0.045, [sx, 0.2, 0.2], -3 * sx));   // swirls on haunch and shoulder
		ruff.push(curl([sx * 0.07, 0.17, -0.44], 0.055, [sx * 0.3, 0, -1], 2 * sx));                                                           // the root of the tail
	}
	const BALL: Vec3 = [0.165, 0.118, 0.36];
	const leg = (x: number, y: number, z: number, raised: boolean): number => {
		// Shoulder to elbow to wrist, then the paw with its four toes.
		const wrist: Vec3 = raised ? [0.16, 0.285, 0.31] : [0.15, 0.085, 0.31], paw: Vec3 = raised ? [0.165, 0.265, 0.365] : [0.15, 0.052, 0.365];
		let d = limb(x, y, z, 0.14, 0.53, 0.19, raised ? 0.155 : 0.15, raised ? 0.4 : 0.3, raised ? 0.27 : 0.26, 0.095, 0.075);
		d = blend(d, limb(x, y, z, raised ? 0.155 : 0.15, raised ? 0.4 : 0.3, raised ? 0.27 : 0.26, wrist[0], wrist[1], wrist[2], 0.075, 0.064), 0.03);
		d = blend(d, ball(x, y, z, paw[0], paw[1], paw[2], 0.082, 0.05, 0.095), 0.03);
		for (let t = -1.5; t <= 1.5; t++) d = blend(d, ball(x, y, z, paw[0] + t * 0.039, paw[1] - 0.006, paw[2] + 0.075 - 0.012 * Math.abs(t), 0.022, 0.03, 0.042), 0.01);
		// Feathering down the back of the leg.
		return blend(d, limb(x, y, z, 0.15, 0.42, 0.17, wrist[0], wrist[1] + 0.06, wrist[2] - 0.075, 0.03, 0.012), 0.025);
	};
	return (x, y, z) => {
		const a = Math.abs(x);
		// The masses: rump and haunches, the body rising to the chest, the neck.
		let d = ball(x, y, z, 0, 0.24, -0.18, 0.225, 0.25, 0.26);
		d = blend(d, limb(x, y, z, 0, 0.3, -0.08, 0, 0.58, 0.09, 0.205, 0.185), 0.09);
		d = blend(d, ball(x, y, z, 0, 0.55, 0.17, 0.18, 0.2, 0.15), 0.06);
		d = blend(d, limb(x, y, z, 0, 0.66, 0.1, 0, 0.82, 0.16, 0.16, 0.145), 0.06);
		d = blend(d, ball(a, y, z, 0.195, 0.2, -0.1, 0.115, 0.2, 0.21), 0.05);
		d = blend(d, box(x, y, z, 0, 0.012, -0.04, 0.3, 0.03, 0.49, 0.025), 0.02);                           // the statue's own base
		// Head: its bounding ball, to know whether any of the detail below can matter here.
		const hx0 = x - HEAD[0], hy0 = y - HEAD[1], hz0 = z - HEAD[2];
		const hd = Math.hypot(hx0, hy0, hz0);
		const far = Math.min(d, hd - 0.3, limb(x, y, z, 0, 0.2, -0.45, 0, 0.8, -0.47, 0.2, 0.16), Math.hypot(a - 0.16, y - 0.2, z - 0.25) - 0.33);
		if (far > 0.1) return far;
		if (d < -0.1 && hd > 0.34) return d;   // deep in the body: nothing below reaches here
		// Hind feet, lying forward beside the forelegs, three toes each.
		// (Each part only where it can be: this function runs some hundred thousand times for each statue.)
		if (y < 0.3 && z > -0.2) {
			d = blend(d, limb(a, y, z, 0.225, 0.075, -0.04, 0.235, 0.055, 0.17, 0.072, 0.058), 0.04);
			for (let t = -1; t <= 1; t++) d = blend(d, ball(a, y, z, 0.235 + t * 0.04, 0.045, 0.215 - 0.012 * Math.abs(t), 0.022, 0.03, 0.045), 0.01);
		}
		if (z > -0.02 && y < 0.72) {
			d = blend(d, x < 0.02 ? leg(-x, y, z, false) : 1e9, 0.035);
			d = blend(d, x > -0.02 ? leg(x, y, z, open) : 1e9, 0.035);
		}
		if (open && y < 0.3 && z > 0.15) {
			// The ball under its paw: pierced work, a lattice of grooves round it.
			const bx = x - BALL[0], by = y - BALL[1], bz = z - BALL[2], br = Math.hypot(bx, by, bz);
			let e = br - 0.116;
			if (e < 0.03) {
				const lon = Math.atan2(bz, bx), lat = Math.asin(Math.max(-1, Math.min(1, by / (br || 1))));
				const g = Math.min(Math.abs(Math.sin(lon * 4 + lat * 3)), Math.abs(Math.sin(lon * 4 - lat * 3)));
				e += 0.008 * (1 - Math.min(1, g * 3.2)) * Math.cos(lat);
			}
			d = blend(d, e, 0.008);
		}
		// Collar and bell.
		if (y > 0.45 && y < 0.85 && z > -0.2) {
			const cy = y - 0.665, cz = z - 0.115, ry = cy * 0.94 - cz * 0.34, rz = cy * 0.34 + cz * 0.94;
			d = blend(d, Math.hypot(Math.hypot(x, rz) - 0.168, ry) - 0.024, 0.008);
			d = blend(d, ball(x, y, z, 0, 0.59, 0.335, 0.05, 0.05, 0.05), 0.006);
			d = carve(d, box(x, y, z, 0, 0.565, 0.375, 0.006, 0.022, 0.03, 0.004), 0.004);
		}
		d = blend(d, curls(ruff, x, y, z), 0.018);
		// The tail: a flame of three tongues standing off the rump.
		if (z < -0.2) {
			let tail = blend(limb(x, y, z, 0, 0.2, -0.4, 0, 0.6, -0.51, 0.1, 0.07), limb(x, y, z, 0, 0.6, -0.51, 0, 0.9, -0.4, 0.07, 0.012), 0.05);
			tail = blend(tail, blend(limb(a, y, z, 0.07, 0.22, -0.42, 0.17, 0.5, -0.5, 0.075, 0.05), limb(a, y, z, 0.17, 0.5, -0.5, 0.13, 0.7, -0.43, 0.05, 0.01), 0.04), 0.03);
			// (Flutes along the flame, as a chisel leaves them.)
			if (tail < 0.03) tail += 0.005 * Math.sin(a * 70 + y * 14) * Math.min(1, Math.max(0, (y - 0.25) * 5));
			d = blend(d, tail, 0.03);
		}
		if (hd > 0.37) return d;

		// The head, in its own frame: turned towards the path and nodding a little.
		const tx = ct * hx0 - st * hz0, tz = st * hx0 + ct * hz0;
		const hx = tx, hy = cn * hy0 - sn * tz, hz = sn * hy0 + cn * tz, ha = Math.abs(hx);
		let h = ball(hx, hy, hz, 0, 0, 0, 0.18, 0.162, 0.175);
		h = blend(h, ball(ha, hy, hz, 0.095, -0.055, 0.09, 0.09, 0.08, 0.09), 0.04);                         // jowls
		h = blend(h, box(hx, hy, hz, 0, -0.022, 0.185, 0.088, 0.052, 0.07, 0.04), 0.035);                   // the square muzzle
		h = blend(h, ball(hx, hy, hz, 0, 0.012, 0.262, 0.05, 0.034, 0.03), 0.015);                          // nose
		h = carve(h, ball(ha, hy, hz, 0.024, 0.004, 0.287, 0.012, 0.009, 0.012), 0.004);                    // nostrils
		h = carve(h, limb(hx, hy, hz, 0, -0.012, 0.262, 0, -0.06, 0.25, 0.006, 0.004), 0.006);              // the cleft of the lip
		h = blend(h, limb(ha, hy, hz, 0.02, 0.092, 0.15, 0.135, 0.07, 0.085, 0.04, 0.03), 0.02);            // heavy brows
		h = blend(h, ball(ha, hy, hz, 0.078, 0.042, 0.15, 0.033, 0.03, 0.03), 0.008);                       // round eyes ...
		h = carve(h, ball(ha, hy, hz, 0.082, 0.04, 0.181, 0.009, 0.009, 0.006), 0.003);                     // ... and their pupils
		h = blend(h, ball(ha, hy, hz, 0.155, 0.085, -0.03, 0.03, 0.075, 0.07), 0.02);                       // ears, laid back
		const drop = open ? 0.07 : 0.012;
		h = blend(h, ball(hx, hy, hz, 0, -0.085 - drop, 0.15 - drop * 0.3, 0.085, 0.036, 0.095), open ? 0.012 : 0.02);   // the lower jaw
		if (open) {
			h = carve(h, ball(hx, hy, hz, 0, -0.092, 0.2, 0.066, 0.036, 0.085), 0.008);                       // the open mouth
			h = blend(h, ball(hx, hy, hz, 0, -0.128, 0.17, 0.04, 0.014, 0.06), 0.006);                       // tongue
		}
		// Teeth along the upper lip, and the fangs.
		for (let i = -2; i <= 2; i++) h = blend(h, ball(hx, hy, hz, i * 0.026, -0.073, 0.243 - 0.009 * i * i, 0.012, 0.016, 0.01), 0.004);
		h = blend(h, limb(ha, hy, hz, 0.066, -0.06, 0.225, 0.066, -0.108, 0.228, 0.014, 0.004), 0.005);
		if (open) h = blend(h, limb(ha, hy, hz, 0.052, -0.14, 0.215, 0.052, -0.1, 0.222, 0.012, 0.004), 0.005);
		h = blend(h, curls(crown, hx, hy, hz), 0.016);
		return blend(d, h, 0.03);
	};
}

/** A guardian on its plinth at (x, z), facing `yaw`. The plinth: a base, a waisted die, a moulded cap, all eased. */
function komainu(b: MeshBuilder, x: number, z: number, yaw: number, open: boolean) {
	const S = MAT.STONE;
	b.transform = placement(x, y(x, z), z, yaw);
	rbox(b, [0, 0.09, 0], 0.5, 0.09, 0.66, S, 0.02, 0.6);
	rbox(b, [0, 0.21, 0], 0.44, 0.04, 0.6, S, 0.025);
	rbox(b, [0, 0.45, 0], 0.37, 0.21, 0.53, S, 0.03, 0.6);
	rbox(b, [0, 0.69, 0], 0.42, 0.035, 0.58, S, 0.03);
	rbox(b, [0, 0.76, 0], 0.46, 0.04, 0.62, S, 0.025);
	b.transform = placement(x, y(x, z) + 0.8, z, yaw);
	// Carved twice: the body coarsely, and the head, where the chisel worked finest (the curls, the teeth, the eyes),
	// at nearly twice the detail. Each is cut off by a ball round the head, a little apart, so that the two overlap by
	// a finger's width on the neck and no gap can show.
	const field = komainuField(open), HX = 0, HY = 0.9, HZ = 0.2, HR = 0.335;
	sculpt(b, (px, py, pz) => Math.max(field(px, py, pz), HR - 0.012 - Math.hypot(px - HX, py - HY, pz - HZ)), [-0.4, 0.003, -0.66], [0.4, 1.0, 0.62], 0.023, S);
	sculpt(b, (px, py, pz) => Math.max(field(px, py, pz), Math.hypot(px - HX, py - HY, pz - HZ) - HR), [-0.36, 0.54, -0.16], [0.36, 1.24, 0.56], 0.0135, S, { crisp: true });
	b.transform = placement(0, 0, 0);
	post(x, z, 0.62);
}

/**
 * A snow-viewing lantern (yukimi-dōrō): low and broad, made to stand at the water's edge: three legs curving out to
 * the ground, a hexagonal platform, a squat fire box, and a wide roof that is nearly all eave (it is the snow on
 * that roof one is meant to look at).
 */
function yukimi(b: MeshBuilder, x: number, z: number, yaw: number) {
	const S = MAT.STONE;
	b.transform = placement(x, y(x, z) - 0.03, z, yaw);
	for (let k = 0; k < 3; k++) {
		const a = (k / 3) * TAU + 0.5, ca = Math.cos(a), sa = Math.sin(a);
		// Each leg: out of the platform, down in a long curve, out again into a foot.
		const path: Vec3[] = Array.from({ length: 25 }, (_, i) => {
			const t = i / 24, r = 0.2 + 0.2 * Math.pow(t, 2.2) + 0.035 * Math.sin(Math.PI * t) - 0.03 * Math.sin(TAU * t);
			return [ca * r, 0.5 * (1 - t), sa * r] as Vec3;
		});
		sweep(b, path, roundRect(0.06, 0.05, 0.02, 3), S, { side: [-sa, 0, ca], scale: (i) => [1 + 0.25 * Math.pow(i / 24, 3), 1 - 0.2 * Math.sin((Math.PI * i) / 24)], ao: (i) => 0.55 + 0.45 * Math.min(1, (24 - i) / 12) });
		turned(b, [ca * 0.41, 0, sa * 0.41], [[0.1, 0], [0.105, 0.03], [0.08, 0.05], [0, 0.05]], 16, S, { ao: () => 0.6 });
	}
	turnedPoly(b, [0, 0, 0], [[0.12, 0.47], [0.24, 0.48], [0.3, 0.5], [0.315, 0.52], [0.315, 0.555], [0.29, 0.575], [0.15, 0.575]], 6, S, { ease: 0.5, per: 6 });
	fireBox(b, 0.185, 0.57, 0.82, S, MAT.ANDON);
	turnedPoly(b, [0, 0, 0], [[0.15, 0.815], [0.22, 0.82], [0.25, 0.835], [0.25, 0.86], [0.15, 0.865]], 6, S, { ease: 0.5, per: 6 });
	lanternRoof(b, [0.1, 1.06], [0.68, 0.875], [0.22, 0.86], 0.045, 0.05, S);
	turned(b, [0, 0, 0], [[0.1, 1.05], [0.105, 1.065], [0.075, 1.08], [0.06, 1.09], [0.085, 1.11], [0.1, 1.145], [0.085, 1.19], [0.04, 1.23], [0, 1.25]], 24, S);
	b.transform = placement(0, 0, 0);
	addLight({ pos: [x, y(x, z) + 0.7, z], color: [2.0, 1.15, 0.45], range: 6, flicker: 0.25 });
	post(x, z, 0.5);
}

export function buildDecor(b: MeshBuilder) {
	const rand = rng(4242);
	b.transform = placement(0, 0, 0);

	// The dry garden behind the house: a bed of raked gravel in a low stone kerb, three standing stones on islands of moss.
	{
		const cx = HOUSE.x + 0.5, cz = HOUSE.z - 15.5, g = y(cx, cz) + 0.02;
		b.box([cx, g + 0.03, cz], 5.2, 0.03, 3.2, DMAT.GRAVEL, 1, 'y-', true);
		for (const [dx, dz, hx, hz] of [[0, -3.3, 5.4, 0.12], [0, 3.3, 5.4, 0.12], [-5.3, 0, 0.12, 3.3], [5.3, 0, 0.12, 3.3]]) rbox(b, [cx + dx, g + 0.06, cz + dz], hx, 0.09, hz, MAT.STONE, 0.02, 0.7);
		for (const [dx, dz, s] of [[-2.6, 0.6, 1.0], [1.4, -0.9, 0.7], [3.1, 1.2, 0.5]]) {
			// An island of moss, mounded (a shallow dome, not a disc), and on it a standing stone with its companions: one
			// leaning against it, one lying low.
			turned(b, [cx + dx, g + 0.035, cz + dz], [[1.32 * s, 0], [1.25 * s, 0.035], [1.0 * s, 0.085], [0.6 * s, 0.13], [0.25 * s, 0.15], [0, 0.155]], 40, DMAT.MOSS);
			const X = cx + dx, Z = cz + dz, seed = Math.round(s * 10);
			sculpt(b, union(
				stoneField([X, g + 0.42 * s, Z], [0.4 * s, 0.78 * s, 0.33 * s], seed),
				stoneField([X + 0.52 * s, g + 0.2 * s, Z + 0.24 * s], [0.34 * s, 0.3 * s, 0.27 * s], seed + 1),
				stoneField([X - 0.3 * s, g + 0.12 * s, Z - 0.5 * s], [0.4 * s, 0.17 * s, 0.25 * s], seed + 2)
			), [X - 0.85 * s, g + 0.05, Z - 0.85 * s], [X + 1.0 * s, g + 1.3 * s, Z + 0.65 * s], 0.03 * Math.sqrt(s), MAT.STONE);
			post(cx + dx, cz + dz, 0.6 * s);
		}
		addLight({ pos: [cx - 4.6, g + 0.5, cz + 2.6], color: [1.6, 1.0, 0.5], range: 6 });
	}
	// The water basin (tsukubai) by the veranda's end: a hollowed boulder, a bamboo spout, a ladle across it.
	{
		const x = HOUSE.x - 7.2, z = HOUSE.z + 8.2, g = y(x, z);
		// (A natural boulder, its top hollowed into a bowl; the water stands a finger below the rim.)
		const bowl: Field = (px, py, pz) => sdf.carve(stoneField([x, g + 0.2, z], [0.52, 0.33, 0.46], 5, 0)(px, py, pz), sdf.ball(px, py, pz, x, g + 0.6, z, 0.33, 0.26, 0.31), 0.03);
		sculpt(b, bowl, [x - 0.66, g - 0.02, z - 0.6], [x + 0.66, g + 0.62, z + 0.6], 0.03, MAT.STONE);
		turned(b, [x, g + 0.415, z], [[0.27, 0], [0, 0.001]], 28, MAT.PADDY);
		pole(b, [x - 0.55, g, z - 0.2], [x - 0.55, g + 0.85, z - 0.2], 0.03, 0.028, 10, MAT.BAMBOO);
		pole(b, [x - 0.58, g + 0.8, z - 0.2], [x - 0.12, g + 0.7, z - 0.05], 0.022, 0.02, 10, MAT.BAMBOO);
		pole(b, [x - 0.3, g + 0.47, z + 0.2], [x + 0.35, g + 0.47, z - 0.1], 0.008, 0.008, 6, MAT.BAMBOO);
		turned(b, [x + 0.37, g + 0.43, z - 0.11], [[0.045, 0], [0.045, 0.07]], 10, MAT.BAMBOO);
		// The stones one stands and sets things on, around it; pebbles between them where the spilt water drains.
		sculpt(b, union(...[0, 1, 2, 3, 4].map((k) => stoneField([x + Math.cos(k * 1.3) * (0.72 + 0.06 * (k % 2)), g + 0.045, z + Math.sin(k * 1.3) * 0.72], [0.2 + 0.04 * (k % 3), 0.085, 0.15 + 0.03 * (k % 2)], 20 + k))),
			[x - 1.05, g - 0.02, z - 1.0], [x + 1.05, g + 0.16, z + 1.0], 0.028, MAT.STONE);
		post(x, z, 0.5);
	}
	// Potted trees and plants along the veranda's front and by the steps.
	for (let k = 0; k < 9; k++) {
		const x = HOUSE.x - 6.4 - (k % 2) * 0.5, z = HOUSE.z - 8.5 + k * 2.05;
		if (Math.abs(z - HOUSE.z) < 1.6) continue;   // the steps
		const g = y(x, z), s = 0.7 + 0.5 * rand();
		// A glazed stoneware pot on three feet: a rolled rim, the soil a finger below it.
		turned(b, [x, g + 0.02 * s, z], [
			[0.12 * s, 0], [0.15 * s, 0.006 * s], [0.19 * s, 0.05 * s], [0.235 * s, 0.14 * s], [0.25 * s, 0.22 * s], [0.245 * s, 0.26 * s], [0.255 * s, 0.275 * s],
			[0.262 * s, 0.29 * s], [0.255 * s, 0.305 * s], [0.238 * s, 0.305 * s], [0.228 * s, 0.285 * s]
		], 36, DMAT.POT, { ao: (h) => 0.6 + 0.4 * Math.min(1, h / (0.1 * s)) });
		for (let i = 0; i < 3; i++) addSphere(b, [x + Math.cos(i * 2.09) * 0.11 * s, g + 0.012 * s, z + Math.sin(i * 2.09) * 0.11 * s], 0.035 * s, 0.022 * s, 0.035 * s, DMAT.POT, 1);
		turned(b, [x, g + 0.285 * s, z], [[0.23 * s, 0], [0.12 * s, 0.012 * s], [0, 0.018 * s]], 24, MAT.SOIL);
		// A little tree trained over the years (niwaki): a trunk that leans and turns, branches held level, and on each a
		// pad of clipped foliage: lumpy cushions with leaves standing off them, not smooth shapes.
		const lean = rand() * TAU, top: Vec3 = [x + Math.cos(lean) * 0.1 * s, g + 0.98 * s, z + Math.sin(lean) * 0.1 * s];
		const trunk: Vec3[] = Array.from({ length: 9 }, (_, i) => {
			const t = i / 8, w = Math.sin(t * 5.5 + lean) * 0.07 * s * (1 - t * 0.5);
			return [x + (top[0] - x) * t + Math.cos(lean + 1.6) * w, g + 0.29 * s + (top[1] - g - 0.29 * s) * t, z + (top[2] - z) * t + Math.sin(lean + 1.6) * w] as Vec3;
		});
		b.tube(trunk, trunk.map((_, i) => (0.04 - 0.027 * (i / 8)) * s), 12, MAT.BARK, { uAround: 1, ao: (i) => 0.6 + 0.05 * i });
		const pads: Field[] = [];
		const from = b.vertexCount;
		for (let i = 0; i < 4; i++) {
			const at = trunk[3 + i * 2 - (i === 3 ? 1 : 0)], a = lean + i * 2.3 + rand(), reach = i === 3 ? 0 : (0.3 - 0.05 * i) * s;
			const c: Vec3 = [at[0] + Math.cos(a) * reach, at[1] + 0.06 * s, at[2] + Math.sin(a) * reach];
			if (reach) b.tube([at, [(at[0] + c[0]) / 2, at[1] + 0.035 * s, (at[2] + c[2]) / 2], [c[0], c[1] - 0.04 * s, c[2]]], [0.018 * s, 0.014 * s, 0.009 * s], 8, MAT.BARK);
			const r = (i === 3 ? 0.2 : 0.24 - 0.03 * i) * s, o = rand() * 50;
			pads.push((px, py, pz) => {
				const d = sdf.ball(px, py, pz, c[0], c[1], c[2], r, r * 0.42, r * 0.9);
				return d > 0.1 ? d : d + 0.035 * s * (fbm(px * 14 / s + o, pz * 14 / s + py * 9 / s, 2) - 0.5) + 0.008 * s * (noise2(px * 25 / s + py * 14 / s, pz * 25 / s - py * 11 / s + o) - 0.5);
			});
			// Leaves standing off the pad all round its rim and over its top.
			for (let n = 0; n < 9; n++) {
				const la = rand() * TAU, lr = r * (0.55 + 0.4 * rand()), shade = 0.55 + 0.45 * rand();
				DECOR_CARDS.push(c[0] + Math.cos(la) * lr, c[1] + r * 0.12 * rand(), c[2] + Math.sin(la) * lr * 0.9, (0.2 + 0.1 * rand()) * s, Math.cos(la) * 0.5, 0.8, Math.sin(la) * 0.5, 9, 0.045 * shade, 0.1 * shade, 0.028 * shade, 0);
			}
		}
		sculpt(b, union(...pads), [x - 0.62 * s, g + 0.4 * s, z - 0.62 * s], [x + 0.62 * s, g + 1.2 * s, z + 0.62 * s], 0.044 * s, MAT.LEAF, { cavity: 0.7 });
		tag(b, from, 1);
		post(x, z, 0.25 * s, g + 0.6);
	}
	// Before the torii: the guardians either side of the path, the offering box, the rack of prayer plaques.
	komainu(b, TORII.x - 2.4, 23.6, Math.PI, true);
	komainu(b, TORII.x + 3.0, 23.6, Math.PI, false);
	{
		const x = TORII.x + 0.3, z = 25.6, g = y(x, z);
		// The offering box (saisen-bako): a chest of thick boards framed at its corners, standing on two sleepers; its
		// top a grille of bars set on edge, sloping to the slot down the middle, so that a coin thrown in cannot be
		// fished out; iron straps at the corners.
		b.transform = placement(x, g, z, 0.08);
		for (const s of [-1, 1]) rbox(b, [s * 0.46, 0.035, 0], 0.07, 0.05, 0.36, MAT.WOOD, 0.012, 0.5);
		rbox(b, [0, 0.36, 0], 0.54, 0.28, 0.29, MAT.WOOD, 0.01, 0.75);
		for (const sx of [-1, 1]) for (const sz of [-1, 1]) {
			rbox(b, [sx * 0.55, 0.37, sz * 0.3], 0.035, 0.31, 0.035, MAT.WOOD, 0.008, 0.7);
			for (const yy of [0.14, 0.6]) rbox(b, [sx * 0.555, yy, sz * 0.305], 0.04, 0.03, 0.04, MAT.IRON, 0.004);
		}
		for (const sz of [-1, 1]) for (const yy of [0.1, 0.63]) rbox(b, [0, yy, sz * 0.3], 0.52, 0.03, 0.022, MAT.WOOD, 0.008);
		for (const sx of [-1, 1]) for (const yy of [0.1, 0.63]) rbox(b, [sx * 0.55, yy, 0], 0.022, 0.03, 0.27, MAT.WOOD, 0.008);
		for (const sz of [-1, 1]) rbox(b, [0, 0.36, sz * 0.296], 0.012, 0.26, 0.006, MAT.WOOD, 0.004);   // a muntin down each long face
		for (let k = -5; k <= 5; k++)
			for (const sz of [-1, 1]) within(b, [translation(k * 0.092, 0.672, sz * 0.15), rotation('x', sz * 0.32)], () => rbox(b, [0, 0, 0], 0.022, 0.016, 0.135, MAT.WOOD, 0.006));
		rbox(b, [0, 0.60, 0], 0.5, 0.008, 0.26, MAT.DARK, 0.002);
		b.transform = placement(0, 0, 0);
		post(x, z, 0.6, g + 0.8);
		// The rack of prayer plaques (ema): posts and rails under a little roof of two boards, and on the rails rows of
		// five-sided wooden plaques on loops of cord, hung over one another, every one at its own angle.
		const ex = TORII.x + 6.2, ez = 24.4, eg = y(ex, ez);
		b.transform = placement(ex, eg, ez, 0);
		for (const s of [-1, 1]) {
			rbox(b, [s * 1.1, 0.98, 0], 0.045, 1.0, 0.045, MAT.WOOD, 0.01, 0.6);
			rbox(b, [s * 1.1, 0.04, 0], 0.09, 0.05, 0.2, MAT.STONE, 0.015, 0.6);
		}
		rbox(b, [0, 1.96, 0], 1.3, 0.04, 0.05, MAT.WOOD, 0.01);
		for (const s of [-1, 1]) within(b, [translation(0, 2.07, s * 0.15), rotation('x', s * 0.5)], () => rbox(b, [0, 0, 0], 1.42, 0.012, 0.2, MAT.WOOD, 0.006));
		pole(b, [-1.44, 2.165, 0], [1.44, 2.165, 0], 0.022, 0.022, 10, MAT.WOOD);
		// (Five-sided, every corner eased: two points to a corner.)
		const plaque: Section = {
			pts: [[0.064, -0.045], [0.068, -0.041], [0.068, 0.018], [0.065, 0.023], [0.004, 0.057], [-0.004, 0.057], [-0.065, 0.023], [-0.068, 0.018], [-0.068, -0.041], [-0.064, -0.045]],
			nrm: [[0, -1], [1, 0], [1, 0], [0.5, 0.87], [0.5, 0.87], [-0.5, 0.87], [-0.5, 0.87], [-1, 0], [-1, 0], [0, -1]]
		};
		for (const yy of [0.85, 1.25, 1.65]) {
			pole(b, [-1.1, yy, 0], [1.1, yy, 0], 0.013, 0.013, 8, MAT.WOOD);
			for (const side of [-1, 1])
				for (let k = 0; k < 14; k++) {
					if (rand() < 0.12) continue;
					const u = -0.99 + k * 0.152 + (rand() - 0.5) * 0.03, drop = 0.1 + 0.035 * rand(), out = side * (0.02 + 0.012 * rand()), tilt = (rand() - 0.5) * 0.25;
					within(b, [translation(u, yy - drop, out), rotation('z', tilt), rotation('x', side * (0.05 + 0.08 * rand()))], () => {
						sweep(b, [[0, 0, -0.004], [0, 0, 0.004]], plaque, k % 6 === 3 ? MAT.WOOD : MAT.FLOOR, { side: [1, 0, 0] });
						b.tube([[-0.02, 0.05, 0], [-0.004, drop + 0.012, -out * 0.6], [0.004, drop + 0.012, -out * 0.6], [0.02, 0.05, 0]], [0.0025, 0.0025, 0.0025, 0.0025], 5, MAT.VERMILION);
					});
				}
		}
		b.transform = placement(0, 0, 0);
		DECOR_SOLIDS.push({ kind: 'box', x: ex, z: ez, hx: 1.2, hz: 0.12, yaw: 0 });
		addLight({ pos: [ex, eg + 2.2, ez + 0.6], color: [1.6, 0.95, 0.42], range: 5 });
	}
	// The great tree: a rice-straw rope around its trunk, paper streamers hanging from it; stone steps up the mound; a bench.
	{
		const g = y(TREE.x, TREE.z), R = 2.55, N = 40;
		const ring: Vec3[] = Array.from({ length: N + 1 }, (_, i) => {
			const a = (i / N) * TAU;
			return [TREE.x + 0.45 + Math.cos(a) * R, g + 2.1 + 0.08 * Math.sin(a * 3), TREE.z + 0.35 + Math.sin(a) * R] as Vec3;
		});
		b.tube(ring, ring.map((_, i) => 0.07 + 0.015 * Math.sin(i * 2.1)), 10, MAT.STRAW);
		for (let i = 0; i < N; i += 4) {
			const p = ring[i];
			for (let k = 0; k < 3; k++) rbox(b, [p[0] + (k % 2 ? 0.03 : -0.03), p[1] - 0.15 - k * 0.13, p[2]], 0.045, 0.06, 0.003, MAT.PAPER, 0.002);
		}
		for (let k = 0; k < 9; k++) {
			const t = k / 8, x = -16.5 - t * 6.5, z = -12.5 - t * 4.2;
			// (Each a thick block let into the slope: its top level, its body in the ground, nothing hanging in the air.)
			const top = y(x, z) + 0.1;
			within(b, [translation(x, top - 0.45, z), rotation('y', 0.55 + 0.08 * Math.sin(k * 2.3))], () => rbox(b, [0, 0, 0], 0.78 - 0.05 * (k % 2), 0.45, 0.31, MAT.STONE, 0.03, 0.55));
		}
		const bx = TREE.x + 5.5, bz = TREE.z + 4.2, bg = y(bx, bz);
		// A bench: two thick planks side by side on stone uprights set deep in the mound, a stretcher between them.
		const seat = Math.max(y(bx - 0.75, bz), y(bx + 0.75, bz)) + 0.42;
		for (const s of [-1, 1]) rbox(b, [bx, seat + 0.02, bz + s * 0.125], 0.92, 0.028, 0.115, MAT.WOOD, 0.012);
		for (const s of [-1, 1]) {
			rbox(b, [bx + s * 0.68, seat - 0.4, bz], 0.07, 0.4, 0.21, MAT.STONE, 0.02, 0.6);
			rbox(b, [bx + s * 0.68, seat - 0.01, bz], 0.09, 0.02, 0.23, MAT.STONE, 0.012);
		}
		rbox(b, [bx, seat - 0.2, bz], 0.62, 0.03, 0.035, MAT.WOOD, 0.01);
		DECOR_SOLIDS.push({ kind: 'box', x: bx, z: bz, hx: 0.9, hz: 0.25, yaw: 0, top: bg + 0.9 });
	}
	// Bamboo on the rim.
	bamboo(b, 41, -37, 16, 1);
	bamboo(b, -49, -13, 14, 2);
	bamboo(b, 22, 45, 14, 3);
	bamboo(b, 48, 16, 10, 4);
	// Strings of paper lanterns: over the hamlet's yard, along the path from the house to the bridge, by the torii's shore.
	lanternString(b, [HAMLET.farmhouse.x + 1.5, HAMLET.farmhouse.z + 4.2], [HAMLET.well.x + 3.4, HAMLET.well.z + 3.2], 7);
	lanternString(b, [HAMLET.well.x + 3.4, HAMLET.well.z + 3.2], [-19.5, 27.2], 6);
	lanternString(b, [22.8, 0.5], [BRIDGE_SITE.ax + 2.2, BRIDGE_SITE.az - 1.6], 6);
	lanternString(b, [-4.5, 26.2], [9.5, 26.4], 9, 3.3);
	// Firewood in stacks, baskets, tubs: by the farmhouse, the mill and the main house.
	const stack = (x: number, z: number, yaw: number) => {
		b.transform = placement(x, y(x, z), z, yaw);
		for (let row = 0; row < 4; row++)
			for (let k = 0; k < 7 - (row % 2); k++) {
				// No two logs alike: thicker and thinner, pushed in a little further or less, the cut ends showing their rings.
				const r = 0.066 + 0.016 * rand(), slip = (rand() - 0.5) * 0.07, cx = -0.5 + k * 0.17 + (row % 2) * 0.085 + (rand() - 0.5) * 0.012;
				pole(b, [cx, 0.085 + row * 0.148, -0.32 + slip], [cx + (rand() - 0.5) * 0.02, 0.085 + row * 0.148, 0.32 + slip + (rand() - 0.5) * 0.05], r, r * (0.9 + 0.1 * rand()), 14, MAT.BARK, { capMat: DMAT.ENDGRAIN, ao0: 0.8 });
			}
		b.transform = placement(0, 0, 0);
		DECOR_SOLIDS.push({ kind: 'box', x, z, hx: 0.65, hz: 0.4, yaw, top: y(x, z) + 0.8 });
	};
	stack(HOUSE.x + 1.5, HOUSE.z + 10.4, 0);
	stack(HAMLET.farmhouse.x - 3.4, HAMLET.farmhouse.z + 1.2, 0.9);
	stack(HAMLET.wheel.x - 3.2, HAMLET.wheel.z - 3.6, 0.5);
	for (const [x, z] of [[HOUSE.x - 6.0, HOUSE.z + 9.6], [HAMLET.well.x - 1.6, HAMLET.well.z + 1.4], [HAMLET.plots[0].x + 4.6, HAMLET.plots[0].z - 1], [HAMLET.plots[1].x - 4.4, HAMLET.plots[1].z + 0.6], [-22.5, 29.5]] as [number, number][]) {
		const g = y(x, z);
		turned(b, [x, g, z], [[0.2, 0], [0.3, 0.12], [0.33, 0.3], [0.31, 0.32], [0.29, 0.3], [0.27, 0.14], [0, 0.1]], 18, MAT.STRAW);
		for (let k = 0; k < 5; k++) addSphere(b, [x + (rand() - 0.5) * 0.3, g + 0.3, z + (rand() - 0.5) * 0.3], 0.09, 0.08, 0.09, k % 2 ? MAT.FRUIT : MAT.LEAF, 1);
		post(x, z, 0.35, g + 0.5);
	}
	// A low snow-viewing lantern on the lake's west shore, lit, and one at the stream's mouth.
	yukimi(b, -17.2, 3.5, 0.4);
	yukimi(b, 10.8, 9.2, 1.3);
}
