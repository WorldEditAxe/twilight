// The second island's street furniture, piece by piece, as it is actually made: lamp posts on bolted base plates,
// utility poles with step bolts, cross-arms, ribbed insulators and a pole transformer, a bus stop under its shelter,
// benches of slats on tube frames, bicycles (tyres, rims, spokes, a diamond frame), recycling bins, a mailbox, the
// playground's swings, slide, sandbox, climbing dome and drinking fountain. island2.ts places them (its street(),
// park(), lampPost() call these); everything is in the island's own frame (u east, y up from street level, v south).
//
// Nothing here has a sharp edge or a straight corner in a bent tube: tubes are filleted (fillet()), boxes eased.

import { addLight } from './lights.ts';
import { MeshBuilder, addSphere } from './mesh.ts';
import { IMAT, ISLAND2_SOLIDS, pane } from './island2.ts';
import { fireBox, lanternRoof } from './architecture.ts';
import { gutter, pole, rbox, rotation, roundRect, sculpt, sdf, surface, sweep, translation, turned, turnedPoly, within, type Section } from './shapes.ts';

export { gutter };
import { ISLAND2, TAU, fbm, noise2, type Vec3 } from './world.ts';

const at = (u: number, y: number, v: number): Vec3 => [ISLAND2.x + u, ISLAND2.ground + y, ISLAND2.z + v];
const solidBox = (u0: number, u1: number, v0: number, v1: number, top?: number) =>
	ISLAND2_SOLIDS.push({ kind: 'box', x: ISLAND2.x + (u0 + u1) / 2, z: ISLAND2.z + (v0 + v1) / 2, hx: Math.abs(u1 - u0) / 2, hz: Math.abs(v1 - v0) / 2, yaw: 0, top: top === undefined ? undefined : ISLAND2.ground + top });
const solidPost = (u: number, v: number, r: number) => ISLAND2_SOLIDS.push({ kind: 'circle', x: ISLAND2.x + u, z: ISLAND2.z + v, r });

/** A polyline with its corners rounded to radius r (n steps each): the path of a bent tube. */
export function fillet(pts: Vec3[], r: number, n = 5): Vec3[] {
	const out: Vec3[] = [pts[0]];
	for (let i = 1; i < pts.length - 1; i++) {
		const p = pts[i], a = pts[i - 1], c = pts[i + 1];
		const da: Vec3 = [a[0] - p[0], a[1] - p[1], a[2] - p[2]], dc: Vec3 = [c[0] - p[0], c[1] - p[1], c[2] - p[2]];
		const la = Math.hypot(...da), lc = Math.hypot(...dc), k = Math.min(r, la * 0.45, lc * 0.45);
		const s: Vec3 = [p[0] + (da[0] / la) * k, p[1] + (da[1] / la) * k, p[2] + (da[2] / la) * k], e: Vec3 = [p[0] + (dc[0] / lc) * k, p[1] + (dc[1] / lc) * k, p[2] + (dc[2] / lc) * k];
		// (A quadratic curve from the one tangent point to the other, pulled towards the corner.)
		for (let j = 0; j <= n; j++) {
			const t = j / n, w0 = (1 - t) * (1 - t), w1 = 2 * t * (1 - t), w2 = t * t;
			out.push([s[0] * w0 + p[0] * w1 + e[0] * w2, s[1] * w0 + p[1] * w1 + e[1] * w2, s[2] * w0 + p[2] * w1 + e[2] * w2]);
		}
	}
	out.push(pts[pts.length - 1]);
	return out;
}
const pipe = (b: MeshBuilder, pts: Vec3[], r: number, mat: number, segs = 10) => b.tube(pts, pts.map(() => r), segs, mat, { capStart: true, capEnd: true });
/** A closed ring of tube in the plane x = 0 of the builder's frame (a tyre, a rim). */
const hoop = (b: MeshBuilder, c: Vec3, R: number, r: number, mat: number, n = 28, segs = 8) => {
	const pts: Vec3[] = Array.from({ length: n + 1 }, (_, i) => [c[0] + Math.cos((i / n) * TAU) * R, c[1] + Math.sin((i / n) * TAU) * R, c[2]] as Vec3);
	b.tube(pts, pts.map(() => r), segs, mat);
};

// -- lamps and poles ---------------------------------------------------------------------------------------------------

/** A street lamp: a base plate on four anchor bolts, a tapered steel column with its inspection door, an arm bent over the street, the lantern with its lens. */
export function lampPost(b: MeshBuilder, u: number, v: number, reach: [number, number]) {
	const l = Math.hypot(reach[0], reach[1]) || 1, du = reach[0] / l, dv = reach[1] / l;
	const top: Vec3 = [u + reach[0], 5.25, v + reach[1]];
	rbox(b, [u, 0.0125, v], 0.19, 0.0125, 0.19, IMAT.METAL, 0.006);
	turned(b, [u, 0.025, v], [[0.13, 0], [0.125, 0.012], [0.105, 0.065], [0.095, 0.075]], 24, IMAT.METAL);
	for (let k = 0; k < 4; k++) turned(b, [u + Math.cos(k * 1.57 + 0.78) * 0.15, 0.025, v + Math.sin(k * 1.57 + 0.78) * 0.15], [[0.016, 0], [0.016, 0.014], [0.008, 0.014], [0.008, 0.03], [0, 0.03]], 6, IMAT.METAL, { crease: 0.9 });
	const path = fillet([[u, 0.09, v], [u, 5.35, v], top], 0.9, 8);
	b.tube(path, path.map((p, i) => (i === 0 ? 0.088 : 0.088 - 0.04 * Math.min(1, p[1] / 5.3) - (i > 2 ? 0.006 : 0))), 16, IMAT.METAL);
	rbox(b, [u - du * 0.086, 0.75, v - dv * 0.086], 0.008 + Math.abs(dv) * 0.05, 0.14, 0.008 + Math.abs(du) * 0.05, IMAT.METAL, 0.006);   // the door to its wiring
	// The lantern: a tapered housing, a lens under it.
	within(b, [translation(top[0], top[1], top[2]), rotation('y', Math.atan2(-dv, du))], () => {
		rbox(b, [0.12, -0.035, 0], 0.3, 0.045, 0.13, IMAT.METAL, 0.035);
		rbox(b, [0.14, -0.083, 0], 0.23, 0.012, 0.1, IMAT.LAMP, 0.01);
		turned(b, [-0.2, -0.035, 0], [[0.05, 0], [0.05, 0.04], [0.04, 0.05]], 10, IMAT.METAL);
	});
	addLight({ pos: at(top[0], top[1] - 0.3, top[2]), color: [7.5, 6.6, 5.2], range: 13, dir: [0, -1, 0], cone: 0.25 });
	solidPost(u, v, 0.2);
}

/** A ribbed porcelain insulator standing on (x, y, z). */
const insulator = (b: MeshBuilder, x: number, y: number, z: number, s = 1) =>
	turned(b, [x, y, z], [[0.022 * s, 0], [0.045 * s, 0.012 * s], [0.03 * s, 0.03 * s], [0.048 * s, 0.045 * s], [0.03 * s, 0.062 * s], [0.042 * s, 0.076 * s], [0.02 * s, 0.1 * s], [0.012 * s, 0.115 * s], [0, 0.118 * s]], 10, IMAT.WHITE, { crease: 0.95 });

/** A concrete utility pole at (u, v): step bolts, steel bands, two cross-arms on braces with their insulators, a number plate. */
function utilityPole(b: MeshBuilder, u: number, v: number, transformer: boolean) {
	b.tube([[u, -0.1, v], [u, 2.5, v], [u, 5.5, v], [u, 8.05, v]], [0.15, 0.135, 0.118, 0.1], 18, IMAT.CONCRETE, { capEnd: true });
	for (let k = 0; k < 11; k++) {
		const y = 1.9 + k * 0.45, s = k % 2 ? 1 : -1;
		pole(b, [u + s * 0.1, y, v], [u + s * 0.27, y, v], 0.009, 0.009, 6, IMAT.METAL);
		pole(b, [u + s * 0.27, y, v], [u + s * 0.27, y + 0.03, v], 0.012, 0.012, 6, IMAT.METAL);
	}
	for (const y of [1.35, 5.35, 6.85, 7.55]) turned(b, [u, y, v], [[0.148 - y * 0.0055, 0], [0.156 - y * 0.0055, 0.01], [0.156 - y * 0.0055, 0.05], [0.148 - y * 0.0055, 0.06]], 18, IMAT.METAL);
	rbox(b, [u, 1.6, v + 0.142], 0.05, 0.08, 0.004, IMAT.PLATE, 0.003);
	for (const [y, half] of [[7.6, 0.95], [6.9, 0.8]]) {
		rbox(b, [u + 0.12, y, v], 0.04, 0.045, half, IMAT.METAL, 0.008);
		for (const s of [-1, 1]) {
			pole(b, [u + 0.12, y - 0.04, v + s * half * 0.62], [u + 0.1, y - 0.5, v + s * 0.06], 0.012, 0.012, 6, IMAT.METAL);
			insulator(b, u + 0.12, y + 0.045, v + s * (half - 0.15));
		}
		insulator(b, u + 0.12, y + 0.045, v);
	}
	if (transformer) {
		// The pole transformer: a ribbed steel tank on a bracket, its lid, two bushings, the leads up to the lines.
		const tx = u + 0.42, ty = 5.55;
		turned(b, [tx, ty, v], [[0.2, 0], [0.235, 0.03], [0.235, 0.78], [0.245, 0.8], [0.245, 0.83], [0.2, 0.87], [0, 0.89]], 24, IMAT.METAL, { crease: 0.9 });
		for (let k = 0; k < 14; k++) {
			const a = (k / 14) * TAU;
			if (Math.cos(a) < -0.6) continue;   // (none on the pole's side)
			rbox(b, [tx + Math.cos(a) * 0.262, ty + 0.4, v + Math.sin(a) * 0.262], 0.008 + Math.abs(Math.cos(a)) * 0.022, 0.3, 0.008 + Math.abs(Math.sin(a)) * 0.022, IMAT.METAL, 0.005);
		}
		for (const y of [ty + 0.18, ty + 0.62]) rbox(b, [u + 0.17, y, v], 0.09, 0.03, 0.05, IMAT.METAL, 0.008);
		for (const s of [-1, 1]) {
			insulator(b, tx + 0.02, ty + 0.87, v + s * 0.1, 1.3);
			pipe(b, fillet([[tx + 0.02, ty + 1.02, v + s * 0.1], [tx + 0.05, 6.6, v + s * 0.3], [u + 0.12, 6.99, v + s * 0.62]], 0.2, 4), 0.006, IMAT.RUBBER, 5);
		}
		rbox(b, [u - 0.2, 2.6, v], 0.07, 0.17, 0.11, IMAT.METAL, 0.012);                 // a meter cabinet lower down, its conduit
		pipe(b, [[u - 0.17, 2.77, v], [u - 0.155, 5.5, v]], 0.014, IMAT.METAL, 6);
	}
	solidPost(u, v, 0.25);
}

/** A road sign on its post: a round plate with a coloured rim (nothing written on it), clamped on with two bands. */
function roadSign(b: MeshBuilder, u: number, v: number, yaw: number, rim: number, diamond = false) {
	turned(b, [u, 0, v], [[0.07, 0], [0.07, 0.02], [0.034, 0.03]], 10, IMAT.CONCRETE);
	pole(b, [u, 0.02, v], [u, 2.75, v], 0.03, 0.03, 12, IMAT.METAL);
	within(b, [translation(u, 2.4, v), rotation('y', yaw), rotation('x', Math.PI / 2), rotation('y', diamond ? Math.PI / 4 : 0)], () => {
		if (diamond) {
			rbox(b, [0, 0.04, 0], 0.22, 0.006, 0.22, rim, 0.004);
			rbox(b, [0, 0.0475, 0], 0.185, 0.003, 0.185, IMAT.YELLOW, 0.002);
		} else {
			turned(b, [0, 0.034, 0], [[0, 0], [0.3, 0], [0.31, 0.006], [0.3, 0.012], [0, 0.012]], 32, rim, { crease: 0.9 });
			turned(b, [0, 0.047, 0], [[0, 0], [0.235, 0], [0.24, 0.003], [0, 0.004]], 32, IMAT.WHITE, { crease: 0.9 });
		}
	});
	for (const y of [2.28, 2.52]) turned(b, [u, y, v], [[0.034, 0], [0.038, 0.004], [0.038, 0.03], [0.034, 0.034]], 10, IMAT.METAL);
	solidPost(u, v, 0.12);
}

// -- seats, bins, bicycles ---------------------------------------------------------------------------------------------

/** A bench at (u, v) facing `yaw`: two frames of bent tube (leg, seat rail, back, arm) and slats of oiled timber screwed to them. */
export function bench(b: MeshBuilder, u: number, v: number, yaw: number, y = 0, length = 1.7) {
	within(b, [translation(u, y, v), rotation('y', yaw)], () => {
		const h = length / 2;
		for (const s of [-1, 1]) {
			const x = s * (h - 0.18);
			pipe(b, fillet([[x, 0, 0.2], [x, 0.43, 0.22], [x, 0.4, -0.2], [x, 0.86, -0.3]], 0.07, 4), 0.02, IMAT.METAL, 8);
			pipe(b, fillet([[x, 0, -0.26], [x, 0.38, -0.19]], 0.03, 2), 0.02, IMAT.METAL, 8);
			pipe(b, fillet([[x, 0.42, 0.21], [x, 0.63, 0.2], [x, 0.63, -0.24]], 0.06, 4), 0.016, IMAT.METAL, 8);
			for (const z of [0.2, -0.26]) turned(b, [x, 0, z], [[0.04, 0], [0.04, 0.012], [0.022, 0.018]], 8, IMAT.METAL);
		}
		for (let k = 0; k < 5; k++) rbox(b, [0, 0.447 - 0.004 * k, 0.17 - k * 0.085], h, 0.013, 0.036, IMAT.TIMBER, 0.008);
		for (let k = 0; k < 3; k++) within(b, [translation(0, 0.56 + k * 0.105, -0.232 - k * 0.022), rotation('x', -0.21)], () => rbox(b, [0, 0, 0], h, 0.042, 0.012, IMAT.TIMBER, 0.008));
	});
	const c = Math.abs(Math.cos(yaw)), sn = Math.abs(Math.sin(yaw));
	solidBox(u - (length / 2) * c - 0.3 * sn, u + (length / 2) * c + 0.3 * sn, v - (length / 2) * sn - 0.3 * c, v + (length / 2) * sn + 0.3 * c, y + 0.9);
}

/** A bicycle standing on its kickstand at (u, v), its front towards `yaw`: tyres on rims, spokes, a diamond frame, mudguards, a rack, a basket. */
export function bicycle(b: MeshBuilder, u: number, v: number, yaw: number, paint: number, y = 0) {
	within(b, [translation(u, y, v), rotation('y', yaw), rotation('x', 0.1)], () => {
		const R = 0.33, XF = 0.54, XR = -0.5, BB: Vec3 = [-0.08, 0.29, 0];
		for (const x of [XF, XR]) {
			hoop(b, [x, R, 0], R - 0.018, 0.019, IMAT.RUBBER, 30, 8);
			hoop(b, [x, R, 0], R - 0.04, 0.009, IMAT.METAL, 30, 6);
			pole(b, [x, R, -0.05], [x, R, 0.05], 0.016, 0.016, 8, IMAT.METAL);
			for (let k = 0; k < 16; k++) {
				const a = (k / 16) * TAU + (k % 2) * 0.12;
				b.tube([[x, R, k % 2 ? 0.03 : -0.03], [x + Math.cos(a) * (R - 0.045), R + Math.sin(a) * (R - 0.045), 0]], [0.0017, 0.0017], 3, IMAT.METAL);
			}
			// A mudguard over the top of each wheel.
			const arc: Vec3[] = Array.from({ length: 13 }, (_, i) => { const a = (x === XF ? 0.25 : 0.1) + (i / 12) * (x === XF ? 2.0 : 2.7); return [x + Math.cos(a) * (R + 0.022), R + Math.sin(a) * (R + 0.022), 0] as Vec3; });
			sweep(b, arc, roundRect(0.026, 0.004, 0.003, 1), paint);
		}
		const seat: Vec3 = [-0.2, 0.78, 0], head: Vec3 = [0.36, 0.84, 0], crown: Vec3 = [0.42, 0.68, 0];
		const bar = (a: Vec3, c: Vec3, r = 0.014) => pole(b, a, c, r, r, 10, paint);
		bar(BB, seat, 0.015); bar([-0.19, 0.74, 0], [0.37, 0.8, 0]); bar([0.39, 0.74, 0], BB, 0.017); bar(head, crown, 0.018);
		for (const s of [-1, 1]) {
			bar([crown[0], crown[1], s * 0.03], [XF, R, s * 0.05], 0.011);
			bar([BB[0], BB[1], s * 0.03], [XR, R, s * 0.055], 0.01);
			bar([seat[0] + 0.01, seat[1] - 0.05, s * 0.02], [XR, R, s * 0.055], 0.009);
			// The rack over the back wheel on its two stays.
			pipe(b, [[XR, R, s * 0.06], [XR - 0.02, 0.72, s * 0.07]], 0.005, IMAT.METAL, 5);
			pipe(b, [[-0.22, 0.73, s * 0.07], [XR - 0.16, 0.72, s * 0.07]], 0.006, IMAT.METAL, 5);
			// Cranks and pedals.
			pole(b, [BB[0], BB[1], s * 0.06], [BB[0] + s * 0.12, BB[1] - s * 0.11, s * 0.065], 0.008, 0.008, 6, IMAT.METAL);
			rbox(b, [BB[0] + s * 0.12, BB[1] - s * 0.11, s * 0.11], 0.045, 0.01, 0.04, IMAT.RUBBER, 0.006);
		}
		for (const z of [-0.07, -0.02, 0.03, 0.07]) pipe(b, [[-0.26, 0.725, z], [XR - 0.15, 0.72, z]], 0.004, IMAT.METAL, 4);
		within(b, [translation(BB[0], BB[1], 0.045), rotation('x', Math.PI / 2)], () => turned(b, [0, 0, 0], [[0.02, -0.003], [0.092, -0.003], [0.095, 0], [0.092, 0.003], [0.02, 0.003]], 24, IMAT.METAL, { crease: 0.9 }));
		pole(b, [BB[0], BB[1], -0.07], [BB[0], BB[1], 0.07], 0.012, 0.012, 8, IMAT.METAL);
		// Seat post and saddle; stem, handlebar with its grips and brake levers; a wire basket; the kickstand.
		pole(b, seat, [-0.215, 0.87, 0], 0.011, 0.011, 8, IMAT.METAL);
		addSphere(b, [-0.235, 0.895, 0], 0.13, 0.028, 0.075, IMAT.RUBBER, 2);
		pole(b, head, [0.345, 0.98, 0], 0.011, 0.011, 8, IMAT.METAL);
		pipe(b, fillet([[0.25, 1.0, -0.28], [0.34, 0.99, -0.22], [0.345, 0.98, 0], [0.34, 0.99, 0.22], [0.25, 1.0, 0.28]], 0.08, 4), 0.011, IMAT.METAL, 8);
		for (const s of [-1, 1]) {
			pole(b, [0.3, 0.995, s * 0.245], [0.235, 1.0, s * 0.29], 0.016, 0.016, 8, IMAT.RUBBER);
			pipe(b, [[0.31, 0.985, s * 0.2], [0.33, 0.95, s * 0.27]], 0.004, IMAT.METAL, 4);
		}
		for (const [yb, half] of [[0.86, 0.13], [0.74, 0.115], [0.63, 0.1]]) pipe(b, [[0.47, yb, -half], [0.47 + half * 1.6, yb, -half], [0.47 + half * 1.6, yb, half], [0.47, yb, half], [0.47, yb, -half]], 0.004, IMAT.METAL, 4);
		for (let k = 0; k < 10; k++) {
			const t = k / 10 * 4, side = Math.floor(t), f = t - side, c: [number, number][] = [[0, -1], [1, -1], [1, 1], [0, 1], [0, -1]];
			const px = c[side][0] + (c[side + 1][0] - c[side][0]) * f, pz = c[side][1] + (c[side + 1][1] - c[side][1]) * f;
			pipe(b, [[0.47 + px * 0.208, 0.86, pz * 0.13], [0.47 + px * 0.16, 0.63, pz * 0.1]], 0.003, IMAT.METAL, 4);
		}
		pipe(b, [[0.47, 0.75, 0], [crown[0], crown[1] + 0.02, 0]], 0.006, IMAT.METAL, 4);
		pipe(b, [[-0.16, 0.3, 0.04], [-0.3, 0.012, 0.2]], 0.008, IMAT.METAL, 6);
	});
	solidPost(u, v, 0.45);
}

/** A row of bicycle hoops of bent tube on a ground rail. */
export function bikeStand(b: MeshBuilder, u: number, v: number, count: number) {
	for (let k = 0; k < count; k++) {
		const x = u - k * 0.6;
		pipe(b, fillet([[x, 0.01, v], [x, 0.78, v], [x, 0.78, v + 0.6], [x, 0.01, v + 0.6]], 0.16, 6), 0.024, IMAT.METAL, 10);
		for (const z of [v, v + 0.6]) turned(b, [x, 0, z], [[0.06, 0], [0.06, 0.012], [0.03, 0.02]], 10, IMAT.METAL);
	}
}

/** Three recycling bins in a row from (u, v): a body with a domed hood, a round mouth in a dark flap, a foot rail. */
export function bins(b: MeshBuilder, u: number, v: number, face: 1 | -1) {
	[IMAT.BLUE, IMAT.YELLOW, IMAT.RED].forEach((mat, k) => {
		const x = u - k * 0.62;
		rbox(b, [x, 0.06, v], 0.25, 0.04, 0.25, IMAT.RUBBER, 0.012, 0.6);
		rbox(b, [x, 0.5, v], 0.27, 0.4, 0.27, mat, 0.045, 0.8);
		rbox(b, [x, 0.95, v], 0.285, 0.07, 0.285, IMAT.METAL, 0.05);
		within(b, [translation(x, 0.7, v + face * 0.272), rotation('x', face * Math.PI / 2)], () => {
			turned(b, [0, 0, 0], [[0.125, 0], [0.13, 0.006], [0.1, 0.008]], 20, IMAT.METAL);
			turned(b, [0, 0.002, 0], [[0, 0], [0.1, 0]], 20, IMAT.RUBBER);
		});
		rbox(b, [x, 0.33, v + face * 0.273], 0.1, 0.06, 0.003, IMAT.WHITE, 0.003);   // a label, blank
	});
	solidBox(u - 1.6, u + 0.3, v - 0.3, v + 0.3);
}

/** A mailbox on its post: a box with a hooded slot and a door below it. */
export function mailbox(b: MeshBuilder, u: number, v: number, face: 1 | -1) {
	turned(b, [u, 0, v], [[0.09, 0], [0.09, 0.015], [0.035, 0.025]], 10, IMAT.METAL);
	pole(b, [u, 0.02, v], [u, 1.0, v], 0.028, 0.028, 10, IMAT.METAL);
	rbox(b, [u, 1.15, v], 0.19, 0.15, 0.11, IMAT.RED, 0.025);
	rbox(b, [u, 1.31, v], 0.2, 0.012, 0.125, IMAT.RED, 0.01);
	rbox(b, [u, 1.215, v + face * 0.112], 0.13, 0.008, 0.004, IMAT.RUBBER, 0.002);
	rbox(b, [u, 1.235, v + face * 0.118], 0.145, 0.014, 0.012, IMAT.RED, 0.006);
	rbox(b, [u, 1.1, v + face * 0.112], 0.15, 0.07, 0.003, IMAT.RED, 0.003);
	turned(b, [u + 0.11, 1.1, v + face * 0.116], [[0.012, -0.004], [0.012, 0.004], [0, 0.004]], 8, IMAT.METAL);
	solidPost(u, v, 0.2);
}

/** A kerb-side planter: a concrete trough with a chamfered rim, and in it a clipped hedge (lumpy, as clipped box is). */
function planter(b: MeshBuilder, u: number, v: number) {
	rbox(b, [u, 0.26, v], 0.72, 0.26, 0.33, IMAT.CONCRETE, 0.035, 0.7);
	rbox(b, [u, 0.535, v], 0.74, 0.025, 0.35, IMAT.CONCRETE, 0.02);
	sculpt(b, (x, y, z) => {
		const d = sdf.box(x, y, z, u, 0.78, v, 0.62, 0.26, 0.26, 0.16);
		return d > 0.12 ? d : d + 0.07 * (fbm(x * 9 + u, z * 9 + y * 6, 2) - 0.5) + 0.015 * (noise2(x * 20 + y * 11, z * 20 - y * 9) - 0.5);
	}, [u - 0.8, 0.5, v - 0.42], [u + 0.8, 1.16, v + 0.42], 0.05, IMAT.FOLIAGE, { cavity: 0.6 });
	solidBox(u - 0.74, u + 0.74, v - 0.35, v + 0.35, 1.0);
}

// -- the gardens' stone and green ------------------------------------------------------------------------------------------

/** A garden's stone lantern, `s` times the size of the first island's: hexagonal base, turned shaft, platform, fire box, curled roof, jewel. */
export function gardenLantern(b: MeshBuilder, u: number, v: number, y: number, s: number, stone: number, glow: number) {
	const P = (pts: [number, number][]): [number, number][] => pts.map(([r, h]) => [r * s, h * s]);
	within(b, [translation(u, y, v), rotation('y', 0.4)], () => {
		const O: Vec3 = [0, 0, 0], HEX = { ease: 0.5, per: 6 };
		turnedPoly(b, O, P([[0.34, 0], [0.34, 0.07], [0.31, 0.1], [0.22, 0.135], [0.13, 0.15], [0.11, 0.15]]), 6, stone, HEX);
		turned(b, O, P([[0.105, 0.145], [0.115, 0.16], [0.098, 0.18], [0.09, 0.44], [0.105, 0.455], [0.11, 0.47], [0.105, 0.485], [0.09, 0.5], [0.088, 0.78], [0.1, 0.83], [0.105, 0.87]]), 28, stone);
		turnedPoly(b, O, P([[0.105, 0.86], [0.2, 0.9], [0.285, 0.95], [0.295, 0.965], [0.295, 1.0], [0.28, 1.02], [0.14, 1.02]]), 6, stone, HEX);
		fireBox(b, 0.155 * s, 1.02 * s, 1.3 * s, stone, glow);
		turnedPoly(b, O, P([[0.14, 1.295], [0.19, 1.3], [0.215, 1.315], [0.215, 1.34], [0.14, 1.345]]), 6, stone, HEX);
		lanternRoof(b, [0.09 * s, 1.57 * s], [0.43 * s, 1.355 * s], [0.19 * s, 1.335 * s], 0.035 * s, 0.06 * s, stone);
		turned(b, O, P([[0.092, 1.56], [0.098, 1.575], [0.07, 1.59], [0.055, 1.6], [0.075, 1.62], [0.09, 1.66], [0.08, 1.71], [0.04, 1.75], [0, 1.77]]), 24, stone);
	});
	addLight({ pos: at(u, y + 1.15 * s, v), color: [2.0, 1.2, 0.5], range: 6, flicker: 0.2 });
	solidPost(u, v, 0.3 * s);
}

/** A shrub clipped round, as garden shrubs are: three mounds run together, their surface lumpy with leaf and shoot. */
export function clippedShrub(b: MeshBuilder, u: number, v: number, s: number, y: number, mat: number) {
	sculpt(b, (x, py, z) => {
		let d = sdf.ball(x, py, z, u, y + 0.3 * s, v, 0.5 * s, 0.38 * s, 0.46 * s);
		d = sdf.blend(d, sdf.ball(x, py, z, u + 0.36 * s, y + 0.22 * s, v + 0.2 * s, 0.34 * s, 0.27 * s, 0.32 * s), 0.12 * s);
		d = sdf.blend(d, sdf.ball(x, py, z, u - 0.3 * s, y + 0.2 * s, v - 0.25 * s, 0.3 * s, 0.24 * s, 0.3 * s), 0.12 * s);
		return d > 0.12 ? d : d + 0.06 * s * (fbm(x * 8 / s + u, z * 8 / s + py * 5 / s, 2) - 0.5) + 0.015 * s * (noise2(x * 18 / s + py * 10 / s, z * 18 / s - py * 8 / s) - 0.5);
	}, [u - 0.75 * s, y - 0.02, v - 0.7 * s], [u + 0.85 * s, y + 0.8 * s, v + 0.7 * s], 0.055 * Math.sqrt(s), mat, { cavity: 0.6 });
	solidPost(u, v, 0.4 * s);
}

/** A stepping stone: a flat water-worn slab, oval, its edge rounded over, sunk a little into the ground. */
export function steppingStone(b: MeshBuilder, u: number, v: number, y: number, ru: number, rv: number, mat: number) {
	// (The profile in true size along u, the oval by squeezing v: so that the lathe sees its real corners.)
	const P: [number, number][] = [[0.97, 0], [0.99, 0.012], [1.0, 0.026], [0.995, 0.04], [0.975, 0.052], [0.93, 0.06], [0.8, 0.065], [0.5, 0.068], [0, 0.07]];
	turned(b, [u, y - 0.02, v], P.map(([r, h]) => [r * ru, h] as [number, number]), 32, mat, { sz: rv / ru, ao: (h) => 0.6 + 0.4 * Math.min(1, h / 0.04) });
}

/** A hedge in a planter, or a plant in a pot: a rounded block of foliage, lumpy with shoots, not a ball. */
export function hedge(b: MeshBuilder, c: Vec3, hu: number, hy: number, hv: number, mat: number) {
	const k = Math.min(hu, hy, hv), seed = c[0] * 3.1 + c[2] * 1.7;
	sculpt(b, (x, y, z) => {
		const d = sdf.box(x, y, z, c[0], c[1], c[2], hu, hy, hv, k * 0.75);
		return d > 0.1 ? d : d + k * 0.32 * (fbm(x * 2.6 / k + seed, z * 2.6 / k + y * 1.7 / k, 2) - 0.5) + k * 0.07 * (noise2(x * 6 / k + y * 4 / k, z * 6 / k - y * 3 / k + seed) - 0.5);
	}, [c[0] - hu - 0.12, c[1] - hy - 0.08, c[2] - hv - 0.12], [c[0] + hu + 0.12, c[1] + hy + 0.12, c[2] + hv + 0.12], Math.max(0.028, k * 0.2), mat, { cavity: 0.6 });
}

/**
 * A rainwater pipe down a wall: a hopper head under the outlet, a swan neck back to the wall, the pipe in its
 * brackets (a collar and a stand-off each), and a shoe that turns the water out over the ground. (u, v) is the outlet,
 * `out` the way the pipe's foot kicks out (the wall is behind it).
 */
export function rainPipe(b: MeshBuilder, u: number, v: number, top: number, out: [number, number], mat: number) {
	const l = Math.hypot(out[0], out[1]) || 1, du = out[0] / l, dv = out[1] / l, off = l * 0.5, R = 0.038;
	const pu = u + du * off, pv = v + dv * off;
	// The hopper: a box funnel with a rolled rim, tapering into the pipe.
	rbox(b, [pu, top - 0.02, pv], 0.085, 0.05, 0.07, mat, 0.012);
	rbox(b, [pu, top + 0.032, pv], 0.092, 0.008, 0.077, mat, 0.006);
	turned(b, [pu, top - 0.16, pv], [[R, 0], [R, 0.03], [0.062, 0.09]], 16, mat);
	pipe(b, fillet([[pu, top - 0.14, pv], [pu, 0.34, pv], [u + du * l * 1.6, 0.1, v + dv * l * 1.6]], 0.12, 6), R, mat, 14);
	for (const y of [0.55, top * 0.5, top - 0.5]) {
		turned(b, [pu, y - 0.02, pv], [[R + 0.004, 0], [R + 0.01, 0.006], [R + 0.01, 0.034], [R + 0.004, 0.04]], 14, mat);
		rbox(b, [pu - du * (off * 0.5 + R * 0.5), y, pv - dv * (off * 0.5 + R * 0.5)], 0.012 + Math.abs(du) * (off * 0.5), 0.012, 0.012 + Math.abs(dv) * (off * 0.5), mat, 0.004);
	}
}

/**
 * An air conditioner's outdoor unit standing at c (its foot), its fan side towards `yaw`: a sheet-steel case on two
 * rails, the fan's round guard of wire rings and spokes over a dark throat, louvres on one end, a service cover, and
 * from its back the two insulated lines and the cable, bound together, up to their sleeve in the wall behind it.
 */
export function acUnit(b: MeshBuilder, c: Vec3, yaw: number, s = 1) {
	within(b, [translation(c[0], c[1], c[2]), rotation('y', yaw)], () => {
		const W = 0.4 * s, H = 0.27 * s, D = 0.15 * s, y = 0.05 * s + H;
		for (const x of [-W * 0.7, W * 0.7]) rbox(b, [x, 0.025 * s, 0], 0.03 * s, 0.025 * s, D + 0.04 * s, IMAT.RUBBER, 0.008);
		rbox(b, [0, y, 0], W, H, D, IMAT.WHITE, 0.018);
		rbox(b, [0, y + H + 0.004, 0], W + 0.006, 0.006, D + 0.006, IMAT.WHITE, 0.004);
		// The fan: a dark throat, a hub, and the guard standing proud of the case.
		const fx = -W * 0.22, R = H * 0.8;
		within(b, [translation(fx, y, D + 0.001), rotation('x', Math.PI / 2)], () => {
			turned(b, [0, 0, 0], [[0, 0], [R, 0], [R + 0.012 * s, 0.012 * s], [R + 0.004 * s, 0.02 * s]], 32, IMAT.WHITE);
			turned(b, [0, 0.001, 0], [[0, 0], [R - 0.004, 0]], 32, IMAT.RUBBER);
			turned(b, [0, 0.002, 0], [[0, 0], [0.05 * s, 0], [0.05 * s, 0.014 * s], [0, 0.018 * s]], 16, IMAT.METAL);
			for (const k of [0.35, 0.58, 0.8, 0.98]) {
				const ring: Vec3[] = Array.from({ length: 33 }, (_, i) => [Math.cos((i / 32) * TAU) * R * k, 0.02 * s, Math.sin((i / 32) * TAU) * R * k] as Vec3);
				b.tube(ring, ring.map(() => 0.0022 * s), 5, IMAT.METAL);
			}
			for (let k = 0; k < 12; k++) { const a = (k / 12) * TAU; b.tube([[Math.cos(a) * 0.05 * s, 0.02 * s, Math.sin(a) * 0.05 * s], [Math.cos(a) * R, 0.021 * s, Math.sin(a) * R]], [0.0022 * s, 0.0022 * s], 5, IMAT.METAL); }
		});
		for (let k = 0; k < 7; k++) rbox(b, [W + 0.002, y - H * 0.6 + k * H * 0.2, 0], 0.003, 0.012 * s, D * 0.75, IMAT.METAL, 0.002);
		rbox(b, [W * 0.68, y, D + 0.003], W * 0.26, H * 0.82, 0.003, IMAT.WHITE, 0.003);
		rbox(b, [W * 0.68, y - H * 0.55, D + 0.007], 0.03 * s, 0.012 * s, 0.002, IMAT.PLATE, 0.002);
		// The lines: out of the end, back to the wall, up it under a cover strip, into the sleeve.
		const lines = fillet([[W + 0.005, y - H * 0.5, -D * 0.3], [W + 0.09 * s, y - H * 0.5, -D * 0.3], [W + 0.09 * s, y - H * 0.5, -D - 0.1 * s], [W + 0.09 * s, y + H + 0.5 * s, -D - 0.1 * s]], 0.05 * s, 5);
		pipe(b, lines, 0.022 * s, IMAT.WHITE, 12);
		turned(b, [W + 0.09 * s, y + H + 0.5 * s, -D - 0.1 * s], [[0.03 * s, -0.02], [0.036 * s, 0], [0.03 * s, 0.02], [0, 0.03]], 14, IMAT.WHITE);
		for (const yy of [y + H * 0.4, y + H + 0.3 * s]) rbox(b, [W + 0.09 * s, yy, -D - 0.1 * s], 0.03 * s, 0.006, 0.026 * s, IMAT.METAL, 0.003);
	});
}

// -- the street --------------------------------------------------------------------------------------------------------

/** The street's own furniture: poles and their wires, signs, the bus stop, the mirror at the lot's exit, planters, lamps. */
export function streetFurniture(b: MeshBuilder) {
	const poles: [number, number][] = [[-20, 1.6], [-2, 1.6], [16, 1.6]];
	poles.forEach(([u, v], i) => {
		utilityPole(b, u, v, i === 1);
		if (i === 0) return;
		const [pu, pv] = poles[i - 1];
		// The lines from insulator to insulator, each sagging by its own weight; under them the thick bundled cable.
		const span = (y: number, dv: number, sag: number, r: number, off = 0.12) => {
			const wire: Vec3[] = Array.from({ length: 17 }, (_, k) => {
				const t = k / 16;
				return [pu + off + (u - pu) * t, y - sag * Math.sin(Math.PI * t), pv + (v - pv) * t + dv] as Vec3;
			});
			b.tube(wire, wire.map(() => r), 5, IMAT.RUBBER);
		};
		for (const dv of [-0.8, 0, 0.8]) span(7.76, dv, 0.5, 0.008);
		for (const dv of [-0.65, 0, 0.65]) span(7.06, dv, 0.6, 0.008);
		span(6.3, 0, 0.7, 0.024, 0.16);
	});
	roadSign(b, -12.5, 9.75, Math.PI / 2, IMAT.RED);
	roadSign(b, 1.8, 2.15, -Math.PI / 2, IMAT.BLUE, true);
	// The bus stop: its sign on a weighted base (a round plate, the timetable in a frame below it), and a shelter:
	// four posts, a roof with a gutter, glass at the back and one end, a bench under it.
	turned(b, [9, 0, 9.9], [[0.26, 0], [0.27, 0.03], [0.25, 0.11], [0.08, 0.14], [0.04, 0.16]], 20, IMAT.CONCRETE);
	pole(b, [9, 0.14, 9.9], [9, 2.62, 9.9], 0.028, 0.028, 12, IMAT.METAL);
	within(b, [translation(9, 2.33, 9.9), rotation('z', Math.PI / 2)], () => {
		turned(b, [0, -0.016, 0], [[0, 0], [0.27, 0], [0.285, 0.016], [0.27, 0.032], [0, 0.032]], 32, IMAT.WHITE, { crease: 0.9 });
		turned(b, [0, -0.02, 0], [[0.27, 0], [0.295, 0.004], [0.3, 0.02], [0.295, 0.036], [0.27, 0.04]], 32, IMAT.BLUE);
	});
	rbox(b, [9, 1.45, 9.9], 0.022, 0.33, 0.22, IMAT.METAL, 0.01);
	for (const s of [-1, 1]) rbox(b, [9 + s * 0.024, 1.45, 9.9], 0.002, 0.29, 0.18, IMAT.PLATE, 0.002);
	solidPost(9, 9.9, 0.25);
	const su = 11.2, sv = 10.45;
	for (const du of [-1.25, 1.25]) for (const dv of [-0.42, 0.42]) {
		rbox(b, [su + du, 1.12, sv + dv], 0.028, 1.12, 0.028, IMAT.METAL, 0.008, 0.7);
		rbox(b, [su + du, 0.012, sv + dv], 0.07, 0.012, 0.07, IMAT.METAL, 0.006);
	}
	surface(b, 10, 6, (p, q) => [su - 1.42 + p * 2.84, 2.27 + 0.1 * Math.sin(Math.PI * q) - 0.05 * q, sv - 0.62 + q * 1.2], IMAT.METAL, { flip: true });
	surface(b, 10, 6, (p, q) => [su - 1.42 + p * 2.84, 2.255 + 0.1 * Math.sin(Math.PI * q) - 0.05 * q, sv - 0.62 + q * 1.2], IMAT.WHITE);
	for (const dv of [-0.62, 0.58]) rbox(b, [su, dv < 0 ? 2.25 : 2.2, sv + dv], 1.43, 0.03, 0.022, IMAT.METAL, 0.01);
	for (const du of [-1.42, 1.42]) rbox(b, [su + du, 2.27, sv], 0.015, 0.05, 0.6, IMAT.METAL, 0.008);
	for (const yy of [0.35, 2.05]) rbox(b, [su, yy, sv + 0.42], 1.25, 0.02, 0.016, IMAT.METAL, 0.006);
	rbox(b, [su, 1.2, sv + 0.42], 0.016, 0.85, 0.016, IMAT.METAL, 0.006);
	for (const du of [-0.62, 0.62]) pane([su + du, 1.2, sv + 0.42], 0.6, 0.83, 0.004);
	pane([su + 1.25, 1.2, sv], 0.004, 0.83, 0.4);
	bench(b, su - 0.1, sv + 0.14, Math.PI, 0.13, 1.6);
	solidBox(su - 1.25, su + 1.25, sv + 0.38, sv + 0.46);
	// A convex mirror where the lot meets the street: an orange-rimmed dish under a hood, on a post.
	turned(b, [4.6, 0, 2.2], [[0.08, 0], [0.08, 0.02], [0.04, 0.03]], 10, IMAT.CONCRETE);
	pole(b, [4.6, 0.02, 2.2], [4.6, 3.05, 2.2], 0.035, 0.035, 12, IMAT.YELLOW);
	within(b, [translation(4.6, 2.72, 2.32), rotation('x', Math.PI / 2 + 0.12)], () => {
		turned(b, [0, 0, 0], [[0, -0.03], [0.3, -0.03], [0.37, -0.015], [0.385, 0.01], [0.37, 0.03], [0.335, 0.035]], 32, IMAT.YELLOW);
		turned(b, [0, 0.03, 0], [[0.335, 0], [0.26, 0.035], [0.15, 0.058], [0, 0.066]], 32, IMAT.MIRROR);
	});
	rbox(b, [4.6, 2.72, 2.26], 0.03, 0.05, 0.05, IMAT.METAL, 0.01);
	solidPost(4.6, 2.2, 0.15);
	for (const u of [-24, -14, -6, 20]) planter(b, u, 2.0);
	lampPost(b, -22, 9.9, [0, -1.6]);
	lampPost(b, -9, 2.1, [0, 1.6]);
	lampPost(b, 20.5, 9.9, [0, -1.6]);
}

// -- the playground ----------------------------------------------------------------------------------------------------

/** The park's play things and seats: swings, a slide, a sandbox with its toys, a climbing dome, benches, a drinking fountain, two lamps. */
export function playground(b: MeshBuilder) {
	// Swings: two A-frames of tube under a cross bar; each seat a belt of rubber hanging in its own curve from two chains.
	const su = -10, sv = 15.2;
	for (const du of [-1.6, 1.6]) {
		for (const dv of [-0.95, 0.95]) {
			pipe(b, [[su + du, 0, sv + dv], [su + du * 0.94, 2.32, sv + dv * 0.03]], 0.042, IMAT.BLUE, 12);
			turned(b, [su + du, 0, sv + dv], [[0.09, 0], [0.09, 0.015], [0.05, 0.025]], 10, IMAT.METAL);
		}
		pipe(b, [[su + du * 0.97, 1.15, sv - 0.48], [su + du * 0.97, 1.15, sv + 0.48]], 0.022, IMAT.BLUE, 8);
		turned(b, [su + du * 0.94, 2.26, sv], [[0.075, 0], [0.085, 0.02], [0.085, 0.1], [0.075, 0.12]], 14, IMAT.METAL);
	}
	pipe(b, [[su - 1.62, 2.32, sv], [su + 1.62, 2.32, sv]], 0.047, IMAT.BLUE, 14);
	for (const du of [-0.7, 0.7]) {
		for (const s of [-0.22, 0.22]) {
			turned(b, [su + du + s, 2.25, sv], [[0.014, 0], [0.02, 0.01], [0.02, 0.03]], 8, IMAT.METAL);
			b.tube([[su + du + s, 2.26, sv], [su + du + s, 0.6, sv + 0.1 + du * 0.08]], [0.007, 0.007], 6, IMAT.METAL);
		}
		const belt: Vec3[] = Array.from({ length: 9 }, (_, i) => { const t = i / 8 - 0.5; return [su + du + t * 0.44, 0.6 - 0.11 * (1 - 4 * t * t), sv + 0.1 + du * 0.08] as Vec3; });
		sweep(b, belt, roundRect(0.085, 0.009, 0.006, 2), IMAT.RUBBER);
	}
	solidBox(su - 1.7, su + 1.7, sv - 0.3, sv + 0.3);
	// The slide: a ladder of flat treads between two rails that rise into hand loops, a platform with guards, and the
	// chute, a steel trough with rolled sides, on two legs.
	const lu = -2.5, lv = 15.5;
	for (const s of [-0.3, 0.3]) {
		pipe(b, fillet([[lu + s, 0, lv - 1.35], [lu + s, 1.62, lv - 0.66], [lu + s, 2.3, lv - 0.5], [lu + s, 2.3, lv - 0.05], [lu + s, 1.63, lv + 0.02]], 0.14, 5), 0.024, IMAT.RED, 10);
		pipe(b, [[lu + s, 0, lv - 0.02], [lu + s, 1.6, lv - 0.02]], 0.024, IMAT.RED, 10);
		rbox(b, [lu + s, 1.85, lv - 0.3], 0.012, 0.2, 0.3, IMAT.RED, 0.008);
	}
	for (let k = 1; k < 6; k++) rbox(b, [lu, k * 0.27, lv - 1.35 + k * 0.115], 0.3, 0.012, 0.06, IMAT.METAL, 0.006);
	rbox(b, [lu, 1.61, lv - 0.33], 0.31, 0.02, 0.33, IMAT.METAL, 0.01);
	const trough: Section = {
		pts: [[0.3, 0.14], [0.31, 0.15], [0.33, 0.14], [0.33, -0.01], [0.31, -0.03], [-0.31, -0.03], [-0.33, -0.01], [-0.33, 0.14], [-0.31, 0.15], [-0.3, 0.14], [-0.3, 0.01], [0.3, 0.01]],
		nrm: [[-1, 0.3], [0, 1], [1, 0.3], [1, 0], [0.5, -0.8], [-0.5, -0.8], [-1, 0], [-1, 0.3], [0, 1], [1, 0.3], [0.7, 0.7], [-0.7, 0.7]]
	};
	sweep(b, fillet([[lu, 1.62, lv - 0.02], [lu, 1.5, lv + 0.35], [lu, 0.42, lv + 2.25], [lu, 0.3, lv + 3.0]], 0.5, 8), trough, IMAT.METAL, { side: [1, 0, 0] });
	for (const s of [-0.3, 0.3]) pipe(b, [[lu + s, 0, lv + 1.2], [lu + s, 0.98, lv + 1.2]], 0.022, IMAT.RED, 8);
	solidBox(lu - 0.4, lu + 0.4, lv - 1.4, lv + 3.0);
	// The sandbox: sleepers round a bed of sand that children have heaped and dug; a bucket, a ball left in it.
	const xu = -11, xv = 19.2;
	for (const [du, dv, hu, hv] of [[0, -1.4, 1.58, 0.09], [0, 1.4, 1.58, 0.09], [-1.5, 0, 0.09, 1.31], [1.5, 0, 0.09, 1.31]]) rbox(b, [xu + du, 0.12, xv + dv], hu, 0.12, hv, IMAT.TIMBER, 0.025, 0.7);
	surface(b, 22, 20, (p, q) => {
		const x = xu - 1.42 + p * 2.84, z = xv - 1.32 + q * 2.64, edge = Math.min(p, 1 - p, q, 1 - q);
		return [x, 0.13 + Math.min(1, edge * 8) * (0.07 * (fbm(x * 1.7, z * 1.7, 3) - 0.4) + 0.1 * Math.exp(-((x - xu - 0.5) ** 2 + (z - xv + 0.3) ** 2) / 0.09) - 0.06 * Math.exp(-((x - xu + 0.6) ** 2 + (z - xv - 0.4) ** 2) / 0.06)), z];
	}, IMAT.SAND, { flip: true, uv: (_p, _q, pt) => [pt[0], pt[2]] });
	turned(b, [xu + 0.9, 0.15, xv + 0.6], [[0.07, 0], [0.095, 0.16], [0.1, 0.165], [0.092, 0.165], [0.066, 0.01], [0, 0.01]], 16, IMAT.YELLOW, { crease: 0.9 });
	addSphere(b, [xu - 0.8, 0.26, xv - 0.7], 0.11, 0.11, 0.11, IMAT.RED, 3);
	// A climbing dome: meridians and two rings of tube, welded where they cross.
	for (let k = 0; k < 6; k++) {
		const a = (k / 6) * Math.PI;
		const arc: Vec3[] = Array.from({ length: 17 }, (_, i) => {
			const t = (i / 16) * Math.PI;
			return [-6.2 + Math.cos(a) * Math.cos(t) * 1.3, Math.sin(t) * 1.3, 18.8 + Math.sin(a) * Math.cos(t) * 1.3] as Vec3;
		});
		b.tube(arc, arc.map(() => 0.026), 10, IMAT.YELLOW);
	}
	for (const h of [0.5, 0.95]) {
		const r = Math.sqrt(1.3 * 1.3 - h * h);
		const ring: Vec3[] = Array.from({ length: 37 }, (_, i) => [-6.2 + Math.cos((i / 36) * TAU) * r, h, 18.8 + Math.sin((i / 36) * TAU) * r] as Vec3);
		b.tube(ring, ring.map(() => 0.022), 8, IMAT.YELLOW);
	}
	solidPost(-6.2, 18.8, 1.3);
	bench(b, -17.5, 13.2, 0);
	bench(b, -1.5, 13.2, 0);
	// A drinking fountain: a concrete pedestal, a steel bowl, a bubbler and its push button.
	turned(b, [1.7, 0, 14.5], [[0.2, 0], [0.2, 0.04], [0.13, 0.07], [0.115, 0.5], [0.13, 0.8], [0.17, 0.86], [0.17, 0.9]], 20, IMAT.CONCRETE);
	turned(b, [1.7, 0.9, 14.5], [[0.175, 0], [0.18, 0.012], [0.16, 0.014], [0.06, -0.03], [0, -0.035]], 24, IMAT.METAL);
	pipe(b, fillet([[1.7, 0.87, 14.42], [1.7, 0.98, 14.42], [1.7, 0.98, 14.47]], 0.03, 4), 0.012, IMAT.METAL, 8);
	turned(b, [1.82, 0.905, 14.5], [[0.02, 0], [0.02, 0.012], [0, 0.014]], 10, IMAT.RED);
	solidPost(1.7, 14.5, 0.2);
	lampPost(b, -10.5, 10.6, [0, 1.4]);
	lampPost(b, 3.2, 10.6, [0, 1.4]);
}
