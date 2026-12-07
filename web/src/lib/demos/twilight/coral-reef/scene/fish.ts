// The fish: a mesh for each of the eight kinds, built from the animal's outlines; where each fish starts; and where the
// eight schools are heading at any moment. The swimming itself happens on the GPU (fish.comp).

import { type Vec3 } from '../math';
import { rng } from './noise';
import { MeshBuilder, type Mesh } from './mesh';
import { height } from './terrain';

export const SCHOOLS = 8;
export const FISH_FLOATS = 8;

/**
 * The fish are stored kind by kind, in runs as long as the kind is common: SCHOOL_END[k] is where kind k's run ends,
 * as a share of all the fish. (fish.glsl has the same table.)
 */
const SCHOOL_END = [0.17, 0.2, 0.41, 0.47, 0.57, 0.59, 0.61, 1];
export function schoolOf(index: number, count: number): number {
	for (let k = 0; k < 7; k++) if (index < Math.floor(Math.fround(SCHOOL_END[k]) * count)) return k;
	return 7;
}

type Outline = [s: number, y: number][];

/**
 * A fish's anatomy, in body lengths (snout to tail tip = 1). The outlines are what you would trace from a photograph
 * taken from the side (back and belly) and from above (half width), as points along the body (s: 0 at the snout, 1 at
 * the tail stalk); a spline goes through them.
 */
interface Anatomy {
	/** The share of the length that is body; the tail fin is the rest. */
	body: number;
	back: Outline;
	belly: Outline;
	halfWidth: Outline;
	/** Where along the body, how high between belly (0) and back (1), and how big. */
	eye: [s: number, v: number, radius: number];
	/** Where the gill cover ends, at mid-height (it curves forward above and below). */
	gill: number;
	/** from, to along the body; height as an outline over the fin's own length (0..1). */
	dorsal: [from: number, to: number, height: Outline];
	anal: [from: number, to: number, height: Outline];
	/** How deeply forked (0: square, 1: swallow-tailed), how tall, how long. */
	tail: [fork: number, span: number, length: number];
	pectoral: number;
}

// chromis, yellow tang, anthias, sergeant major, fusilier, butterflyfish, blue tang, silverside
const ANATOMY: Anatomy[] = [
	{   // Green chromis: a small oval damselfish with a forked tail.
		body: 0.76,
		back: [[0, 0.0], [0.07, 0.07], [0.22, 0.165], [0.45, 0.2], [0.72, 0.14], [0.92, 0.055], [1, 0.038]],
		belly: [[0, 0.0], [0.07, -0.05], [0.22, -0.14], [0.45, -0.18], [0.72, -0.13], [0.92, -0.05], [1, -0.038]],
		halfWidth: [[0, 0.004], [0.1, 0.045], [0.3, 0.075], [0.6, 0.06], [0.9, 0.022], [1, 0.012]],
		eye: [0.135, 0.66, 0.034], gill: 0.3,
		dorsal: [0.3, 0.9, [[0, 0], [0.12, 0.07], [0.6, 0.06], [0.85, 0.09], [1, 0]]],
		anal: [0.6, 0.9, [[0, 0], [0.2, 0.08], [0.7, 0.07], [1, 0]]],
		tail: [0.75, 0.3, 0.26], pectoral: 0.15
	},
	{   // Yellow tang: a tall disc with a small protruding snout and sail-like fins.
		body: 0.82,
		back: [[0, -0.02], [0.06, 0.02], [0.14, 0.12], [0.3, 0.215], [0.55, 0.225], [0.82, 0.11], [0.95, 0.045], [1, 0.035]],
		belly: [[0, -0.02], [0.06, -0.06], [0.14, -0.13], [0.3, -0.2], [0.55, -0.2], [0.82, -0.1], [0.95, -0.045], [1, -0.035]],
		halfWidth: [[0, 0.004], [0.08, 0.028], [0.3, 0.055], [0.6, 0.045], [0.9, 0.018], [1, 0.01]],
		eye: [0.17, 0.74, 0.028], gill: 0.27,
		dorsal: [0.2, 0.94, [[0, 0], [0.1, 0.075], [0.5, 0.1], [0.85, 0.12], [1, 0]]],
		anal: [0.4, 0.94, [[0, 0], [0.15, 0.08], [0.8, 0.11], [1, 0]]],
		tail: [0.12, 0.3, 0.17], pectoral: 0.14
	},
	{   // Anthias: a slim, elegant basslet with a deep lunate tail.
		body: 0.74,
		back: [[0, 0.0], [0.07, 0.055], [0.22, 0.125], [0.45, 0.15], [0.75, 0.1], [0.93, 0.045], [1, 0.032]],
		belly: [[0, 0.0], [0.07, -0.04], [0.22, -0.105], [0.45, -0.135], [0.75, -0.09], [0.93, -0.04], [1, -0.032]],
		halfWidth: [[0, 0.004], [0.1, 0.04], [0.3, 0.068], [0.6, 0.055], [0.9, 0.02], [1, 0.011]],
		eye: [0.12, 0.66, 0.033], gill: 0.28,
		dorsal: [0.27, 0.9, [[0, 0], [0.08, 0.1], [0.2, 0.06], [0.7, 0.065], [0.9, 0.085], [1, 0]]],
		anal: [0.58, 0.88, [[0, 0], [0.25, 0.085], [0.7, 0.06], [1, 0]]],
		tail: [0.9, 0.36, 0.3], pectoral: 0.16
	},
	{   // Sergeant major: a deep oval damselfish, blunt-headed, with a forked tail.
		body: 0.77,
		back: [[0, 0.0], [0.06, 0.085], [0.2, 0.19], [0.42, 0.235], [0.7, 0.175], [0.9, 0.07], [1, 0.042]],
		belly: [[0, 0.0], [0.06, -0.06], [0.2, -0.16], [0.42, -0.21], [0.7, -0.16], [0.9, -0.065], [1, -0.042]],
		halfWidth: [[0, 0.004], [0.1, 0.05], [0.3, 0.082], [0.6, 0.066], [0.9, 0.024], [1, 0.013]],
		eye: [0.13, 0.68, 0.033], gill: 0.31,
		dorsal: [0.28, 0.9, [[0, 0], [0.1, 0.07], [0.55, 0.065], [0.82, 0.11], [1, 0]]],
		anal: [0.58, 0.9, [[0, 0], [0.25, 0.1], [0.75, 0.075], [1, 0]]],
		tail: [0.6, 0.32, 0.26], pectoral: 0.17
	},
	{   // Fusilier: a torpedo built for open water, with a small upturned mouth and a deeply forked tail.
		body: 0.75,
		back: [[0, 0.012], [0.05, 0.04], [0.18, 0.088], [0.42, 0.112], [0.72, 0.085], [0.92, 0.036], [1, 0.024]],
		belly: [[0, 0.012], [0.05, -0.022], [0.18, -0.075], [0.42, -0.105], [0.72, -0.078], [0.92, -0.034], [1, -0.024]],
		halfWidth: [[0, 0.004], [0.08, 0.038], [0.28, 0.068], [0.6, 0.058], [0.9, 0.02], [1, 0.01]],
		eye: [0.105, 0.64, 0.03], gill: 0.25,
		dorsal: [0.3, 0.82, [[0, 0], [0.1, 0.055], [0.5, 0.035], [0.85, 0.025], [1, 0]]],
		anal: [0.62, 0.84, [[0, 0], [0.2, 0.04], [0.7, 0.025], [1, 0]]],
		tail: [0.95, 0.36, 0.3], pectoral: 0.16
	},
	{   // Butterflyfish: a thin disc with a long pointed snout for picking polyps, and tall continuous fins.
		body: 0.84,
		back: [[0, -0.045], [0.06, -0.025], [0.13, 0.015], [0.2, 0.11], [0.34, 0.235], [0.55, 0.275], [0.8, 0.19], [0.94, 0.06], [1, 0.036]],
		belly: [[0, -0.045], [0.06, -0.062], [0.13, -0.085], [0.2, -0.135], [0.34, -0.225], [0.55, -0.255], [0.8, -0.175], [0.94, -0.055], [1, -0.036]],
		halfWidth: [[0, 0.003], [0.08, 0.014], [0.16, 0.03], [0.35, 0.05], [0.6, 0.042], [0.9, 0.016], [1, 0.009]],
		eye: [0.2, 0.6, 0.027], gill: 0.29,
		dorsal: [0.27, 0.96, [[0, 0], [0.08, 0.06], [0.45, 0.085], [0.8, 0.14], [0.93, 0.1], [1, 0]]],
		anal: [0.5, 0.96, [[0, 0], [0.12, 0.07], [0.7, 0.115], [0.92, 0.08], [1, 0]]],
		tail: [0.08, 0.24, 0.15], pectoral: 0.13
	},
	{   // Blue tang: a tall, flat oval with a steep forehead, a tiny mouth low on the snout, and a squared tail.
		body: 0.82,
		back: [[0, -0.04], [0.035, 0.035], [0.1, 0.14], [0.24, 0.235], [0.45, 0.265], [0.7, 0.2], [0.9, 0.075], [1, 0.038]],
		belly: [[0, -0.04], [0.035, -0.08], [0.1, -0.15], [0.24, -0.215], [0.45, -0.24], [0.7, -0.19], [0.9, -0.07], [1, -0.038]],
		halfWidth: [[0, 0.004], [0.07, 0.03], [0.28, 0.058], [0.6, 0.048], [0.9, 0.018], [1, 0.01]],
		eye: [0.15, 0.76, 0.026], gill: 0.25,
		dorsal: [0.17, 0.95, [[0, 0], [0.08, 0.05], [0.5, 0.058], [0.88, 0.065], [1, 0]]],
		anal: [0.42, 0.95, [[0, 0], [0.12, 0.05], [0.85, 0.06], [1, 0]]],
		tail: [0.15, 0.3, 0.17], pectoral: 0.15
	},
	{   // Silverside: a sliver of a fish, all eye and flank.
		body: 0.78,
		back: [[0, 0.004], [0.06, 0.03], [0.2, 0.062], [0.45, 0.075], [0.75, 0.055], [0.93, 0.026], [1, 0.018]],
		belly: [[0, 0.004], [0.06, -0.02], [0.2, -0.058], [0.45, -0.078], [0.75, -0.055], [0.93, -0.026], [1, -0.018]],
		halfWidth: [[0, 0.004], [0.08, 0.026], [0.28, 0.045], [0.6, 0.038], [0.9, 0.014], [1, 0.008]],
		eye: [0.1, 0.62, 0.03], gill: 0.24,
		dorsal: [0.5, 0.72, [[0, 0], [0.2, 0.045], [0.7, 0.02], [1, 0]]],
		anal: [0.62, 0.86, [[0, 0], [0.2, 0.04], [0.7, 0.02], [1, 0]]],
		tail: [0.8, 0.26, 0.22], pectoral: 0.13
	}
];

/** The outline's height at s: a Catmull-Rom spline through its points. */
function along(outline: Outline, s: number): number {
	let i = 0;
	while (i < outline.length - 2 && s > outline[i + 1][0]) i++;
	const p0 = outline[Math.max(0, i - 1)], p1 = outline[i], p2 = outline[i + 1], p3 = outline[Math.min(outline.length - 1, i + 2)];
	const t = Math.min(1, Math.max(0, (s - p1[0]) / (p2[0] - p1[0])));
	// Tangents by finite differences over s, so that unevenly spaced points do not overshoot.
	const m1 = ((p2[1] - p0[1]) / (p2[0] - p0[0] || 1)) * (p2[0] - p1[0]), m2 = ((p3[1] - p1[1]) / (p3[0] - p1[0] || 1)) * (p2[0] - p1[0]);
	const t2 = t * t, t3 = t2 * t;
	return (2 * t3 - 3 * t2 + 1) * p1[1] + (t3 - 2 * t2 + t) * m1 + (-2 * t3 + 3 * t2) * p2[1] + (t3 - t2) * m2;
}

/**
 * The mesh of one kind of fish, facing +X, one unit long. `fine` is the fish seen up close (a round body, the gill
 * cover's edge, eyeballs); the other is what a fish three metres away needs.
 * params: (0 snout .. 1 tail tip, 0 belly .. 1 back, part, w)
 *   part 0  body      w: shade (the shadow under the gill cover's edge)
 *   part 1  fin       w: across the rays; the fraction of `part` runs from the fin's root (0) to its free edge
 *   part 2  paired fin (pectoral, pelvic): as 1, and it sculls
 *   part 3  eye       x, y: across the eyeball (-1..1)
 */
export function fishMesh(kind: number, fine: boolean): Mesh {
	const a = ANATOMY[kind];
	const b = new MeshBuilder();
	const sides = fine ? 24 : 8;
	// Rings: evenly spaced, closer at the snout, where the outline turns fastest, and at the gill cover's edge.
	const stations: number[] = [];
	const count = fine ? 38 : 12;
	for (let i = 0; i <= count; i++) stations.push(Math.pow(i / count, 1.25));
	if (fine) for (const d of [-0.035, -0.012, 0.004, 0.02]) stations.push(a.gill + d);
	stations.sort((p, q) => p - q);
	const gillAt = (v: number): number => a.gill - 0.5 * (v - 0.5) * (v - 0.5);       // the edge bows backward at mid-height
	const top = (s: number): number => along(a.back, s), bottom = (s: number): number => along(a.belly, s);

	stations.forEach((s, j) => {
		const yTop = top(s), yBottom = bottom(s), h = Math.max(0.002, (yTop - yBottom) / 2), centre = (yTop + yBottom) / 2;
		const w = Math.max(0.0015, along(a.halfWidth, s));
		for (let k = 0; k <= sides; k++) {
			const angle = (k / sides) * Math.PI * 2;
			const up = Math.sin(angle), out = Math.cos(angle);
			const v = 0.5 + 0.5 * up;
			// A fish's section is not an ellipse: flat flanks, a narrow keel above and below.
			let z = out * w * (0.72 + 0.28 * Math.abs(out));
			// The gill cover is a plate lying over the body: it stands proud, and ends in a step.
			const behind = s - gillAt(v);
			const cover = fine ? 1 + 0.085 * Math.min(1, Math.max(0, 1 - behind / 0.012)) * Math.min(1, s / 0.1) * Math.abs(out) : 1;
			z *= cover;
			const shade = fine && behind > 0 && behind < 0.03 ? 0.55 + 0.45 * (behind / 0.03) : 1;
			b.vertex([0.5 - s * a.body, centre + up * h, z], [0, up / h, out / w], s * a.body, v, 0, Math.abs(out) > 0.3 ? shade : 1);
		}
		if (j > 0) {
			const first = (j - 1) * (sides + 1);
			for (let k = 0; k < sides; k++) b.quad(first + k, first + k + 1, first + k + sides + 2, first + k + sides + 1);
		}
	});
	b.smoothNormals();
	// Each ring's first and last vertex coincide: give them one normal.
	for (let j = 0; j < stations.length; j++) {
		const p = j * (sides + 1) * 10 + 3, q = (j * (sides + 1) + sides) * 10 + 3;
		for (let c = 0; c < 3; c++) b.data[p + c] = b.data[q + c] = (b.data[p + c] + b.data[q + c]) / 2;
	}

	// A fin: a sheet between its base on the body (roots) and its free edge (tips), in strips.
	const fin = (roots: Vec3[], tips: Vec3[], part: number): void => {
		const first = b.count, n = roots.length;
		for (let i = 0; i < n; i++) {
			const u = i / (n - 1);
			for (const [p, edge] of [[roots[i], 0], [tips[i], 1]] as const) {
				const s = (0.5 - p[0]) / a.body;
				const v = Math.min(1, Math.max(0, (p[1] - bottom(Math.min(1, s))) / Math.max(0.01, top(Math.min(1, s)) - bottom(Math.min(1, s)))));
				b.vertex(p, [0, 0, 1], 0.5 - p[0], v, part + 0.0001 * edge, u);
			}
		}
		for (let i = 0; i + 1 < n; i++) b.quad(first + i * 2, first + i * 2 + 1, first + i * 2 + 3, first + i * 2 + 2);
	};
	const x = (s: number): number => 0.5 - s * a.body;

	// The tail: rays fanning from the stalk, longest at the two lobes.
	const [fork, span, length] = a.tail;
	const tailRoots: Vec3[] = [], tailTips: Vec3[] = [];
	const rays = fine ? 14 : 6, stalk = top(1);
	for (let i = 0; i <= rays; i++) {
		const u = i / rays, lobe = Math.abs(u - 0.5) * 2;
		const reach = length * (1 - fork * 0.72 * Math.pow(1 - lobe, 1.6)) * (0.9 + 0.1 * lobe);
		tailRoots.push([x(1) + 0.02, (u - 0.5) * 2 * stalk * 0.9, 0]);
		tailTips.push([x(1) + 0.02 - reach * Math.sqrt(1 - 0.5 * lobe * lobe * fork), (u - 0.5) * 2 * (span / 2) * (0.35 + 0.65 * Math.pow(lobe, 0.8)) , 0]);
	}
	fin(tailRoots, tailTips, 1);

	// Dorsal and anal fins: along the back and the belly, their height an outline of its own, the spines raked back.
	const median = (spec: [number, number, Outline], sign: number): void => {
		const [from, to, tall] = spec;
		const roots: Vec3[] = [], tips: Vec3[] = [];
		const n = fine ? 20 : 6;
		for (let i = 0; i <= n; i++) {
			const u = i / n, s = from + (to - from) * u;
			const rise = Math.max(0, along(tall, u)) * (1 + (fine ? 0.07 * Math.cos(i * 2.7) : 0));
			const edge = sign > 0 ? top(s) : bottom(s);
			roots.push([x(s), edge - sign * 0.01, 0]);
			tips.push([x(s) - rise * 0.45 - 0.02 * u, edge + sign * rise, 0]);
		}
		fin(roots, tips, 1);
	};
	median(a.dorsal, 1);
	median(a.anal, -1);

	// Pectoral fins behind the gill covers, pelvic fins under the chest: in pairs.
	for (const side of [-1, 1]) {
		const fan = (root: Vec3, reach: number, down: number, out: number, spread: number): void => {
			const roots: Vec3[] = [], tips: Vec3[] = [];
			const n = fine ? 8 : 3;
			for (let i = 0; i <= n; i++) {
				const u = i / n, angle = (u - 0.5) * spread;
				roots.push([root[0], root[1] + (u - 0.5) * 0.03, root[2]]);
				tips.push([root[0] - Math.cos(angle) * reach, root[1] + down * reach + Math.sin(angle) * reach, root[2] + side * out * reach]);
			}
			fin(roots, tips, 2);
		};
		const sp = a.gill + 0.03, mid = (top(sp) + bottom(sp)) / 2;
		fan([x(sp), mid - 0.25 * (top(sp) - mid), side * along(a.halfWidth, sp) * 0.95], a.pectoral, -0.12, 0.45, 0.9);
		const sv = a.gill + 0.08;
		fan([x(sv), bottom(sv) + 0.012, side * 0.015], a.pectoral * 0.55, -0.45, 0.3, 0.6);

		// The eye: a ball sunk into the side of the head, bulging a little out of its socket.
		const [es, ev, er] = a.eye;
		const ey = bottom(es) + ev * (top(es) - bottom(es));
		const up = 2 * ev - 1;
		const ez = along(a.halfWidth, es) * Math.sqrt(Math.max(0.05, 1 - up * up)) * 0.86;
		const rings = fine ? 7 : 3, around = fine ? 14 : 6;
		const first = b.count;
		for (let j = 0; j <= rings; j++)
			for (let k = 0; k <= around; k++) {
				// A cap of a sphere facing sideways: j runs from its pole (the pupil) to its rim (in the socket).
				const polar = (j / rings) * 1.45, turn = (k / around) * Math.PI * 2;
				const dx = Math.sin(polar) * Math.cos(turn), dy = Math.sin(polar) * Math.sin(turn), dz = Math.cos(polar);
				b.vertex([x(es) + dx * er, ey + dy * er, side * (ez + (dz - 0.25) * er * 0.6)], [dx, dy, side * dz], dx, dy, 3, 1);
			}
		for (let j = 0; j < rings; j++)
			for (let k = 0; k < around; k++) {
				const p = first + j * (around + 1) + k;
				if (side > 0) b.quad(p, p + around + 1, p + around + 2, p + 1);
				else b.quad(p, p + 1, p + around + 2, p + around + 1);
			}
	}
	return b.build();
}

/** Where school `k` is heading at time t, and how wide it spreads: (x, y, z, radius). */
export function schoolTarget(k: number, t: number): [number, number, number, number] {
	let x: number, z: number, lift: number, radius: number;
	if (k === 0) {                                       // chromis hover over a coral head on the eastern bommie
		x = 13.5 + 2.2 * Math.sin(t * 0.13); z = 4 + 2.2 * Math.cos(t * 0.11); lift = 1.5; radius = 3.2;
	} else if (k === 5) {                                // butterflyfish browse the pinnacle
		x = 0.5 + 1.8 * Math.sin(t * 0.17); z = -0.5 + 1.8 * Math.cos(t * 0.19); lift = 0.9; radius = 1.1;
	} else if (k === 2) {                                // anthias cloud the western wall
		x = -14 + 3 * Math.sin(t * 0.09); z = 5 + 5 * Math.cos(t * 0.07); lift = 1.8; radius = 4.2;
	} else {
		// The rovers circle the lagoon, each at its own pace and distance, some against the others.
		const pace = [0, 0.045, 0, 0.06, -0.075, 0, 0.035, -0.055][k], phase = k * 1.9;
		const a = t * pace + phase, r = 8.5 + 3.5 * Math.sin(t * 0.031 * (k + 1) + k);
		x = Math.cos(a) * r; z = Math.sin(a) * r;
		lift = 2.6 + 1.6 * Math.sin(t * 0.05 * (k + 2) + k * 2.0);
		// Fusiliers stream through the upper water.
		if (k === 4) lift = 5.2 + 1.3 * Math.sin(t * 0.07);
		radius = 1.9;
		if (k === 7) {
			// The shoal keeps to open water over the middle of the lagoon.
			x *= 0.75; z *= 0.75; lift = 6.2 + 0.9 * Math.sin(t * 0.06); radius = 3.4;
		}
	}
	return [x, Math.min(height(x, z) + lift, -1.6), z, radius];
}

/** Position (xyz, tail phase) and velocity (xyz, bank) of every fish at the start: near its school. */
export function fishStart(count: number): Float32Array {
	const r = rng(4242);
	const out = new Float32Array(count * FISH_FLOATS);
	for (let i = 0; i < count; i++) {
		const k = schoolOf(i, count);
		const [x, y, z, radius] = schoolTarget(k, 0);
		const p: Vec3 = [x + (r() - 0.5) * radius * 2.5, y + (r() - 0.5) * radius, z + (r() - 0.5) * radius * 2.5];
		const a = r() * Math.PI * 2;
		out.set([p[0], p[1], p[2], r() * 6.28, Math.cos(a) * 0.6, 0, Math.sin(a) * 0.6, 0], i * FISH_FLOATS);
	}
	return out;
}
