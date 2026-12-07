// The island's animals: herons stalking the shallows, sika deer grazing under the great tree, chickens scratching
// about the farmhouse, a cat on the veranda. Smooth lofted meshes; nothing is keyframed: bones are posed each frame
// from a route's step phase and legs by inverse kinematics, so hooves and toes stay where they land.

import { sdf } from './shapes.ts';
import { TAU, clamp, mix, smoothstep, type Vec3 } from './world.ts';
import {
	FEATURE, Mover, Pose, SURF, SkinBuilder, add, drift, floorAt, footfall, fract, ik2, length, madd, normalize, pulse,
	qaim, qaxis, qconj, qeuler, qlook, qmul, qrot, scale, sub, type Figure, type Quat, type Route, type Skin
} from './wildlife-rig.ts';

/** A two-bone leg: its rest joints, which way the middle joint points (+1 forward as a knee, -1 back as a hock). */
interface Limb {
	upper: number;
	lower: number;
	foot: number;
	root: Vec3;
	joint: Vec3;
	end: Vec3;
	sign: number;
	l1: number;
	l2: number;
	aim1: Quat;
	aim2: Quat;
}
function limb(upper: number, lower: number, foot: number, root: Vec3, joint: Vec3, end: Vec3, sign: number): Limb {
	return {
		upper, lower, foot, root, joint, end, sign, l1: length(sub(joint, root)), l2: length(sub(end, joint)),
		aim1: qconj(qaim(sub(joint, root), [0, 0, 1])), aim2: qconj(qaim(sub(end, joint), [0, 0, 1]))
	};
}
/** Puts a leg's bones so that it runs from `root` to `target`; returns where its end really is. */
function solveLimb(P: Pose, l: Limb, root: Vec3, target: Vec3, forward: Vec3): Vec3 {
	const k = ik2(root, target, l.l1 * P.size, l.l2 * P.size, scale(forward, l.sign));
	const front = scale(k.bend, l.sign);
	P.set(l.upper, qmul(qaim(sub(k.joint, root), front), l.aim1), root);
	P.set(l.lower, qmul(qaim(sub(k.end, k.joint), front), l.aim2), k.joint);
	return k.end;
}
/** Skin along a loft: bones[i] at stops[i], blending to the next in between. */
const chain = (bones: number[], stops: number[]) => (_p: Vec3, _u: number, v: number): Skin => {
	let i = 0;
	while (i < stops.length - 2 && v > stops[i + 1]) i++;
	return [bones[i], bones[i + 1], clamp((v - stops[i]) / (stops[i + 1] - stops[i]))];
};
const X = (p: Vec3, s: number): Vec3 => [p[0] * s, p[1], p[2]];
const fwdOf = (yaw: number): Vec3 => [Math.sin(yaw), 0, Math.cos(yaw)];

abstract class Animal implements Figure {
	name = '';
	yaw = 0;
	pose: Pose;
	a: Vec3 = [1, 1, 1];
	b: Vec3 = [1, 1, 1];
	c: Vec3 = [1, 1, 1];
	mask = 1;
	present = 1;
	x = 0;
	z = 0;
	radius = 0.4;
	/** How dark it must be before it is gone (2 = never). */
	home = 2;
	constructor(rest: Vec3[], size: number, readonly seed: number) {
		this.pose = new Pose(rest);
		this.pose.size = size;
	}
	/** The walker's feet, when someone is walking the island. */
	player: Vec3 | null = null;
	update(time: number, dt: number, night: number, player: Vec3 | null = null) {
		this.player = player;
		this.present = clamp(this.present + (night < this.home ? dt : -dt) / 2.5);
		this.animate(time, dt, night);
		this.x = this.pose.p[0][0];
		this.z = this.pose.p[0][2];
		const f = qrot(this.pose.q[0], [0, 0, 1]);
		this.yaw = Math.atan2(f[0], f[2]);
	}
	abstract animate(time: number, dt: number, night: number): void;
}

/** A bird's head stays where it is while the body walks on under it, then darts forward: 0.5 .. -0.5 of a step. */
const headHold = (step: number) => (step < 0.72 ? 0.5 - step / 0.72 : -0.5 + smoothstep(0.72, 1, step));

// -- heron -------------------------------------------------------------------------------------------------------------

const H = { BODY: 0, N1: 1, N2: 2, N3: 3, HEAD: 4, LT: 5, LS: 6, LF: 7, RT: 8, RS: 9, RF: 10 } as const;
const H_HIP: Vec3 = [0.04, 0.45, -0.01], H_KNEE: Vec3 = [0.04, 0.245, -0.035], H_FOOT: Vec3 = [0.04, 0.02, 0];
const H_REST: Vec3[] = [
	[0, 0.5, 0], [0, 0.585, 0.15], [0, 0.7, 0.205], [0, 0.81, 0.16], [0, 0.905, 0.105],
	H_HIP, H_KNEE, H_FOOT, X(H_HIP, -1), X(H_KNEE, -1), X(H_FOOT, -1)
];
const H_LEGS = [1, -1].map((s, i) => limb(H.LT + i * 3, H.LS + i * 3, H.LF + i * 3, X(H_HIP, s), X(H_KNEE, s), X(H_FOOT, s), -1));

export function buildHeron(detail: number): { vertices: Float32Array; indices: Uint32Array } {
	const b = new SkinBuilder(detail);
	// Colours here are [how much of the back's colour rather than the belly's, brightness, -]: the instance brings the
	// two colours (slate and pale grey for a grey heron, white twice for an egret).
	const PALE: Vec3 = [0, 1, 0], DARK: Vec3 = [1, 0.32, 0];
	// The body, carved: the keel of the breast with its loose plumes, the folded wings lying along the flanks (their
	// shoulders standing out in front, the long flight feathers crossing over the short tail), the thighs.
	const body = (x: number, y: number, z: number): number => {
		const { ball, limb, blend } = sdf, a = Math.abs(x);
		let d = ball(x, y, z, 0, 0.5, -0.03, 0.074, 0.088, 0.17);
		d = blend(d, ball(x, y, z, 0, 0.532, 0.09, 0.066, 0.078, 0.09), 0.05);
		d = blend(d, limb(x, y, z, 0, 0.55, 0.11, 0, 0.59, 0.17, 0.058, 0.04), 0.03);
		d = blend(d, limb(x, y, z, 0, 0.46, -0.15, 0, 0.41, -0.3, 0.05, 0.02), 0.04);
		d = blend(d, ball(x, y, z, 0, 0.395, -0.33, 0.034, 0.009, 0.06), 0.015);
		d = blend(d, ball(a, y, z, 0.04, 0.44, -0.01, 0.028, 0.05, 0.035), 0.02);
		let w = blend(ball(a, y, z, 0.072, 0.5, -0.05, 0.024, 0.076, 0.2), ball(a, y, z, 0.068, 0.545, 0.07, 0.028, 0.04, 0.05), 0.02);
		w = blend(w, limb(a, y, z, 0.062, 0.45, -0.2, 0.018, 0.405, -0.37, 0.02, 0.005), 0.015);
		// (The wing's coverts lie in tiers, each row's tips a step over the next.)
		if (w < 0.02) w -= 0.0035 * (1 - 2 * Math.abs(((z * 21 + y * 9) % 1 + 1) % 1 - 0.5)) + 0.0015 * Math.sin((y - z * 0.4) * 260);
		d = blend(d, w, 0.012);
		if (d < 0.02 && z > 0.02 && y < 0.55) d -= 0.003 * Math.sin(a * 110 + y * 20) * smoothstep(0.56, 0.48, y);   // breast plumes
		return d;
	};
	b.look(SURF.FUR, PALE, 4, FEATURE.PLUMAGE);
	b.carve(body, [-0.13, 0.36, -0.42], [0.13, 0.64, 0.24], 0.0075, () => [H.BODY, 0, 0], (p, n) => {
		const back = smoothstep(-0.5, 0.3, n[1]);
		const flight = Math.max(smoothstep(-0.12, -0.26, p[2]) * smoothstep(-0.2, 0.5, n[1]), smoothstep(0.47, 0.43, p[1]) * smoothstep(0.045, 0.07, Math.abs(p[0])) * smoothstep(0.02, -0.08, p[2]));
		const patch = Math.exp(-(((p[2] - 0.085) / 0.03) ** 2 + ((p[1] - 0.52) / 0.03) ** 2)) * smoothstep(0.05, 0.075, Math.abs(p[0]));   // the black at the wing's bend
		return [back, 1 - 0.6 * Math.max(flight, patch), 0];
	});
	// The neck in its S (dark dashes down its front), and the head: a flat crown, a black brow running back into two
	// long plumes, the bill a dagger in two halves.
	b.look(SURF.FUR, PALE, 4);
	b.loft([
		[[0, 0.575, 0.145], 0.036, 0.04], [[0, 0.64, 0.2], 0.027, 0.03], [[0, 0.7, 0.205], 0.022, 0.024], [[0, 0.76, 0.185], 0.02, 0.021],
		[[0, 0.81, 0.16], 0.019, 0.02], [[0, 0.86, 0.125], 0.02, 0.021], [[0, 0.91, 0.108], 0.022, 0.023]
	], chain([H.BODY, H.N1, H.N2, H.N3, H.HEAD], [-0.12, 0.15, 0.5, 0.85, 1.12]), { nu: 14, nv: 36, paint: (p, n) => (n[2] > 0.75 && p[1] < 0.84 && Math.sin(p[1] * 150) > 0.2 && Math.abs(p[0]) < 0.012 ? DARK : PALE) });
	const head = (x: number, y: number, z: number): number => {
		const { ball, limb, blend, carve } = sdf, a = Math.abs(x);
		let d = ball(x, y, z, 0, 0.917, 0.118, 0.0225, 0.023, 0.03);
		d = blend(d, limb(x, y, z, 0, 0.913, 0.135, 0, 0.906, 0.176, 0.019, 0.0115), 0.01);
		d = blend(d, ball(a, y, z, 0.012, 0.905, 0.13, 0.011, 0.012, 0.018), 0.008);
		d = blend(d, limb(x, y, z, 0, 0.9, 0.09, 0, 0.903, 0.12, 0.016, 0.018), 0.01);
		return carve(d, ball(a, y, z, 0.0185, 0.92, 0.147, 0.0055, 0.0055, 0.006), 0.003);
	};
	b.carve(head, [-0.035, 0.87, 0.07], [0.035, 0.95, 0.2], 0.0028, () => [H.HEAD, 0, 0], (p) => (p[1] > 0.926 && Math.abs(p[0]) > 0.005 && p[2] < 0.16 ? DARK : PALE), true);
	b.look(SURF.FUR, DARK, 4);
	for (const s of [1, -1]) b.loft([[[s * 0.006, 0.934, 0.1], 0.004, 0.003], [[s * 0.009, 0.92, 0.04], 0.003, 0.002], [[s * 0.012, 0.885, -0.03], 0.001, 0.001]], [H.HEAD, 0, 0], { nu: 6, nv: 6, cap: [true, true] });
	b.look(SURF.HORN, [0.5, 0.38, 0.08]);
	b.loft([[[0, 0.911, 0.168], 0.0105, 0.007], [[0, 0.905, 0.23], 0.0065, 0.0045], [[0, 0.896, 0.302], 0.001, 0.001]], [H.HEAD, 0, 0], { nu: 10, nv: 8, cap: [false, true] });
	b.loft([[[0, 0.9, 0.165], 0.009, 0.005], [[0, 0.897, 0.23], 0.0055, 0.0035], [[0, 0.894, 0.296], 0.001, 0.001]], [H.HEAD, 0, 0], { nu: 10, nv: 8, cap: [false, true] });
	b.look(SURF.EYE, [0.5, 0.4, 0.04]);
	for (const s of [1, -1]) b.ball([s * 0.0178, 0.92, 0.147], [0.0048, 0.0052, 0.0052], [H.HEAD, 0, 0], 10, 6);
	b.look(SURF.EYE, [0.01, 0.01, 0.01]);
	for (const s of [1, -1]) b.ball([s * 0.0212, 0.92, 0.1475], [0.002, 0.0026, 0.0026], [H.HEAD, 0, 0], 6, 4);
	// Legs: a feathered thigh, then horn; three toes forward and one back.
	for (const [i, s] of [[0, 1], [1, -1]] as const) {
		const t = H.LT + i * 3, sh = t + 1, ft = t + 2;
		b.look(SURF.FUR, PALE, 4);
		b.loft([[X([0.04, 0.47, -0.01], s), 0.03, 0.034], [X([0.04, 0.4, -0.016], s), 0.02, 0.022], [X([0.04, 0.34, -0.024], s), 0.01, 0.011]], [t, 0, 0], { nu: 14, nv: 6, cap: [true, false] });
		b.look(SURF.HORN, [0.2, 0.19, 0.1]);
		b.loft([
			[X([0.04, 0.36, -0.022], s), 0.008, 0.008], [X([0.04, 0.26, -0.033], s), 0.0075, 0.0075], [X([0.04, 0.245, -0.035], s), 0.011, 0.011],
			[X([0.04, 0.225, -0.033], s), 0.0075, 0.0075], [X([0.04, 0.12, -0.016], s), 0.007, 0.007], [X([0.04, 0.02, 0], s), 0.008, 0.008]
		], (p): Skin => [t, sh, 1 - smoothstep(0.235, 0.255, p[1])], { nu: 8, nv: 14, cap: [false, true] });
		for (const [ax, az] of [[0, 1], [0.45, 0.89], [-0.45, 0.89], [0, -0.5]])
			b.loft([[X([0.04, 0.012, 0], s), 0.005, 0.005], [X([0.04 + ax * 0.045, 0.007, az * 0.045], s), 0.004, 0.004], [X([0.04 + ax * 0.09, 0.005, az * 0.09], s), 0.002, 0.002]], [ft, 0, 0], { nu: 6, nv: 2, cap: [false, true] });
	}
	return b.finish();
}

/**
 * A heron: a slow stalk through the shallows, the foot lifted clear of the water with every step and the head held
 * still between them; long halts; now and then the neck coils and the bill stabs the water.
 */
export class Heron extends Animal {
	mover: Mover;
	constructor(route: Route, start: number, size: number, seed: number, egret = false) {
		super(H_REST, size, seed);
		this.a = egret ? [0.56, 0.55, 0.52] : [0.2, 0.225, 0.26];
		this.b = egret ? [0.56, 0.55, 0.52] : [0.43, 0.43, 0.41];
		this.radius = 0.5;
		this.mover = new Mover(route, 0.3, start, (_, n) => 5 + 9 * fract(seed * 5.3 + n * 0.37));
	}
	animate(time: number) {
		const m = this.mover, P = this.pose, size = P.size, r = m.route;
		const here = r.at(m.distance), fw = fwdOf(here.yaw);
		const feet = [1, -1].map((s, i) => {
			const f = footfall(r, m.phase, i * 0.5, 0.7, s * 0.035 * size);
			return { f, ground: floorAt(f.x, f.z) };
		});
		const ground = (feet[0].ground + feet[1].ground) / 2;
		// A strike on every other halt: coil (strike < 0), stab (1), hold, come up.
		const t = m.wait > 0 ? m.stopped : -1;
		let strike = 0;
		if (t >= 0 && m.count % 2 === 0 && m.stopLength > 6) {
			const s = t - 2.5;
			strike = -0.35 * pulse(0, 1.3, 0.7, s) + 1.35 * smoothstep(1.2, 1.32, s) * (1 - smoothstep(1.9, 2.9, s));
		}
		const down = Math.max(0, strike);
		const sway = Math.sin(TAU * (m.phase - 0.1)) * m.gait;
		const body: Vec3 = [here.x + Math.cos(here.yaw) * 0.012 * sway, ground + (0.48 - 0.05 * down) * size, here.z - Math.sin(here.yaw) * 0.012 * sway];
		P.set(H.BODY, qeuler(0.5 * down + 0.02 * Math.sin(time * 0.7 + this.seed * 9), here.yaw, 0.03 * sway), body);
		// The neck: the head is held still over each step, and thrown out and down in a strike.
		const hold = headHold(fract(2 * m.phase)) * 0.2 * m.gait / 0.3;
		const look = 0.5 * drift(time * 0.3, this.seed) * (1 - down);
		P.child(H.N1, H.BODY, qeuler(hold + 1.25 * strike, 0, 0));
		P.child(H.N2, H.N1, qeuler(0.75 * strike, 0, 0));
		P.child(H.N3, H.N2, qeuler(-0.5 * strike, 0, 0));
		P.child(H.HEAD, H.N3, qeuler(-hold - 0.95 * strike + 0.05 * drift(time * 0.5, this.seed + 2), look, 0));
		H_LEGS.forEach((l, i) => {
			const { f, ground } = feet[i];
			const lift = f.lift * 0.16 * size;
			const end = solveLimb(P, l, P.point(H.BODY, l.root), [f.x, ground + 0.02 * size + lift, f.z], fw);
			// The toes fold as the foot comes up.
			P.set(l.foot, qeuler(1.1 * f.lift, f.yaw), end);
		});
	}
	update(time: number, dt: number, night: number, player: Vec3 | null = null) {
		// (They sleep standing: at night the stalk stops.)
		if (night < 0.5) this.mover.update(dt);
		super.update(time, 0, night, player);
	}
}

// -- deer --------------------------------------------------------------------------------------------------------------

const D = { BODY: 0, CHEST: 1, NECK: 2, NECK2: 3, HEAD: 4, FLU: 5, FLL: 6, FRU: 7, FRL: 8, HLU: 9, HLL: 10, HRU: 11, HRL: 12, TAIL: 13, EARL: 14, EARR: 15 } as const;
const D_SHOULDER: Vec3 = [0.09, 0.66, 0.3], D_CARPUS: Vec3 = [0.09, 0.34, 0.31], D_FORE: Vec3 = [0.09, 0.03, 0.3];
const D_HIP: Vec3 = [0.095, 0.68, -0.4], D_HOCK: Vec3 = [0.095, 0.37, -0.5], D_HIND: Vec3 = [0.095, 0.03, -0.44];
const D_REST: Vec3[] = [
	[0, 0.8, -0.1], [0, 0.82, 0.12], [0, 0.9, 0.36], [0, 1.1, 0.5], [0, 1.3, 0.6],
	D_SHOULDER, D_CARPUS, X(D_SHOULDER, -1), X(D_CARPUS, -1), D_HIP, D_HOCK, X(D_HIP, -1), X(D_HOCK, -1),
	[0, 0.86, -0.54], [0.05, 1.36, 0.585], [-0.05, 1.36, 0.585]
];
const D_LEGS = [
	limb(D.HLU, D.HLL, -1, D_HIP, D_HOCK, D_HIND, -1), limb(D.FLU, D.FLL, -1, D_SHOULDER, D_CARPUS, D_FORE, 1),
	limb(D.HRU, D.HRL, -1, X(D_HIP, -1), X(D_HOCK, -1), X(D_HIND, -1), -1), limb(D.FRU, D.FRL, -1, X(D_SHOULDER, -1), X(D_CARPUS, -1), X(D_FORE, -1), 1)
];
export const DEER_PART = { ANTLERS: 1 } as const;

/**
 * A sika deer's body as a field, standing, facing +Z: the barrel of the ribs deep behind the elbows and the belly
 * tucked up towards the flank, the withers standing above the back line, the croup falling to the tail; shoulder
 * blade and upper arm as one flat muscle mass on the chest's side, the round of the thigh and the stifle before it,
 * the long neck deeper than it is wide with the windpipe under it. `a` is |x|: an animal is the same on both sides.
 */
function deerBody(x: number, y: number, z: number): number {
	const { ball, limb, blend } = sdf;
	const a = Math.abs(x);
	let d = ball(x, y, z, 0, 0.785, 0.13, 0.158, 0.21, 0.29);                                   // ribcage
	d = blend(d, ball(x, y, z, 0, 0.815, -0.17, 0.146, 0.165, 0.27), 0.1);                       // belly, tucked up
	d = blend(d, ball(a, y, z, 0.05, 0.835, -0.41, 0.115, 0.155, 0.16), 0.08);                   // croup and hindquarters
	d = blend(d, limb(x, y, z, 0, 0.965, 0.25, 0, 0.955, -0.1, 0.055, 0.045), 0.07);              // withers into the back
	d = blend(d, limb(x, y, z, 0, 0.955, -0.1, 0, 0.93, -0.5, 0.045, 0.04), 0.06);                // loin and the root of the tail
	d = blend(d, ball(x, y, z, 0, 0.755, 0.38, 0.1, 0.14, 0.1), 0.07);                           // breast
	// The neck: its crest above, the throat below, widening into the shoulders.
	d = blend(d, limb(x, y, z, 0, 0.9, 0.36, 0, 1.06, 0.47, 0.105, 0.07), 0.07);
	d = blend(d, limb(x, y, z, 0, 1.06, 0.47, 0, 1.22, 0.555, 0.07, 0.054), 0.04);
	d = blend(d, limb(x, y, z, 0, 1.22, 0.555, 0, 1.31, 0.6, 0.054, 0.052), 0.03);
	d = blend(d, limb(x, y, z, 0, 0.82, 0.44, 0, 1.2, 0.6, 0.06, 0.03), 0.05);                    // throat
	// Forehand: the shoulder's flat triangle, the point of the shoulder, the forearm down to the knee, the elbow behind.
	d = blend(d, ball(a, y, z, 0.118, 0.78, 0.27, 0.05, 0.16, 0.1), 0.05);
	d = blend(d, ball(a, y, z, 0.105, 0.69, 0.37, 0.045, 0.06, 0.05), 0.04);
	d = blend(d, limb(a, y, z, 0.1, 0.66, 0.31, 0.09, 0.44, 0.31, 0.052, 0.026), 0.04);
	d = blend(d, ball(a, y, z, 0.095, 0.63, 0.235, 0.028, 0.045, 0.04), 0.03);
	// Hind: the thigh, the stifle, the gaskin running down and back to the hock, the buttock's edge.
	d = blend(d, ball(a, y, z, 0.112, 0.73, -0.4, 0.07, 0.17, 0.135), 0.05);
	d = blend(d, ball(a, y, z, 0.105, 0.62, -0.315, 0.035, 0.06, 0.05), 0.04);
	d = blend(d, limb(a, y, z, 0.1, 0.63, -0.41, 0.095, 0.45, -0.475, 0.062, 0.03), 0.04);
	d = blend(d, limb(a, y, z, 0.06, 0.86, -0.53, 0.09, 0.6, -0.5, 0.05, 0.035), 0.04);
	if (d > 0.05) return d;
	// Under the skin: the ribs just showing behind the shoulder, the hollow of the flank before the thigh.
	const ribs = Math.sin((z + y * 0.35) * 105) * smoothstep(0.05, 0.12, a) * smoothstep(0.26, 0.16, z) * smoothstep(-0.12, 0.0, z) * smoothstep(0.95, 0.8, y) * smoothstep(0.62, 0.72, y);
	const flank = Math.exp(-(((z + 0.25) / 0.07) ** 2 + ((y - 0.86) / 0.06) ** 2)) * smoothstep(0.06, 0.12, a);
	return d - 0.0022 * ribs + 0.012 * flank;
}
/** The head: a long wedge, the brow over large eyes set to the sides, cheeks, the bridge of the nose, lips and chin. */
function deerHead(x: number, y: number, z: number): number {
	const { ball, limb, blend, carve } = sdf;
	const a = Math.abs(x);
	let d = ball(x, y, z, 0, 1.343, 0.615, 0.053, 0.055, 0.072);                                 // the braincase
	d = blend(d, limb(x, y, z, 0, 1.33, 0.67, 0, 1.283, 0.84, 0.043, 0.024), 0.03);               // the bridge of the nose
	d = blend(d, limb(x, y, z, 0, 1.3, 0.6, 0, 1.262, 0.82, 0.036, 0.017), 0.025);                // the jaw
	d = blend(d, ball(a, y, z, 0.03, 1.305, 0.625, 0.03, 0.042, 0.05), 0.025);                    // cheek: the big chewing muscle
	d = blend(d, ball(a, y, z, 0.043, 1.367, 0.655, 0.018, 0.013, 0.026), 0.015);                 // brow ridge
	d = blend(d, ball(a, y, z, 0.03, 1.39, 0.59, 0.018, 0.014, 0.018), 0.012);                    // where the ears (and antlers) stand
	d = blend(d, ball(x, y, z, 0, 1.272, 0.868, 0.023, 0.021, 0.018), 0.012);                     // the nose pad
	d = blend(d, ball(x, y, z, 0, 1.252, 0.838, 0.017, 0.012, 0.022), 0.008);                     // chin
	d = carve(d, ball(a, y, z, 0.05, 1.35, 0.668, 0.0125, 0.0125, 0.013), 0.006);                 // the eye's socket (the eye itself sits in it)
	d = carve(d, limb(a, y, z, 0.044, 1.338, 0.69, 0.04, 1.326, 0.72, 0.005, 0.002), 0.005);      // the gland's slit before the eye
	d = carve(d, ball(a, y, z, 0.012, 1.276, 0.886, 0.006, 0.0045, 0.006), 0.003);                // nostrils
	d = carve(d, limb(a, y, z, 0.0, 1.262, 0.878, 0.024, 1.266, 0.8, 0.003, 0.002), 0.004);       // the line of the mouth
	return d;
}

export function buildDeer(detail: number): { vertices: Float32Array; indices: Uint32Array } {
	const b = new SkinBuilder(detail);
	const COAT: Vec3 = [0.3, 0.185, 0.095], CREAM: Vec3 = [0.47, 0.42, 0.33], HOOF: Vec3 = [0.05, 0.042, 0.036], DARK: Vec3 = [0.115, 0.07, 0.04];
	const blend = (k: number): Vec3 => [mix(COAT[0], CREAM[0], k), mix(COAT[1], CREAM[1], k), mix(COAT[2], CREAM[2], k)];
	// The coat: chestnut above, shading through buff to cream under the belly and inside the legs; the white rump
	// patch with its dark rim, a dark line along the spine, a paler throat.
	const coat = (p: Vec3, n: Vec3): Vec3 => {
		const under = smoothstep(-0.15, -0.8, n[1]) * smoothstep(0.98, 0.8, p[1]);
		const inside = smoothstep(0.02, -0.5, n[0] * Math.sign(p[0] || 1)) * smoothstep(0.72, 0.6, p[1]);
		const rump = smoothstep(-0.46, -0.54, p[2]) * smoothstep(0.6, 0.72, p[1]) * smoothstep(-0.2, -0.7, n[2]);
		const throat = smoothstep(0.3, 0.9, n[2]) * smoothstep(1.25, 1.0, p[1]) * smoothstep(0.84, 0.95, p[1]) * 0.7;
		const c = blend(Math.max(under, inside * 0.8, rump, throat));
		const rim = smoothstep(-0.4, -0.47, p[2]) * smoothstep(-0.55, -0.47, p[2]) * smoothstep(0.66, 0.8, p[1]) * (1 - rump) * 0.45;
		const k = 1 - rim;
		return [c[0] * k, c[1] * k, c[2] * k];
	};
	const bodySkin = (p: Vec3): Skin => {
		const a = Math.abs(p[0]), left = p[0] > 0;
		if (p[1] > 0.86 && p[2] > 0.3 + (p[1] - 0.86) * 0.12) {
			if (p[1] < 1.0) return [D.CHEST, D.NECK, smoothstep(0.84, 1.02, p[1])];
			if (p[1] < 1.2) return [D.NECK, D.NECK2, smoothstep(1.0, 1.2, p[1])];
			return [D.NECK2, D.HEAD, smoothstep(1.2, 1.34, p[1])];
		}
		if (p[2] > 0.16 && a > 0.04 && p[1] < 0.8) return [D.CHEST, left ? D.FLU : D.FRU, smoothstep(0.82, 0.62, p[1]) * smoothstep(0.04, 0.085, a)];
		if (p[2] < -0.24 && a > 0.04 && p[1] < 0.86) return [D.BODY, left ? D.HLU : D.HRU, smoothstep(0.88, 0.64, p[1]) * smoothstep(0.04, 0.09, a)];
		return [D.BODY, D.CHEST, smoothstep(-0.12, 0.2, p[2])];
	};
	b.look(SURF.FUR, COAT, 1, FEATURE.SPOTS);
	b.carve(deerBody, [-0.24, 0.42, -0.64], [0.24, 1.4, 0.7], 0.0135, bodySkin, coat);
	// The head: paler round the eye and the muzzle, the nose pad black and bare.
	b.look(SURF.FUR, COAT, 1);
	b.carve(deerHead, [-0.09, 1.22, 0.52], [0.09, 1.42, 0.91], 0.0062, () => [D.HEAD, 0, 0], (p, n) => {
		if (p[2] > 0.857 && p[1] > 1.258) return [0.035, 0.03, 0.03];
		const pale = Math.max(smoothstep(-0.1, -0.8, n[1]), 0.7 * Math.exp(-(((Math.abs(p[0]) - 0.05) / 0.022) ** 2 + ((p[1] - 1.352) / 0.02) ** 2 + ((p[2] - 0.668) / 0.025) ** 2)), 0.6 * smoothstep(0.8, 0.86, p[2]));
		const c = blend(pale), dark = 1 - 0.35 * smoothstep(0.02, 0.0, Math.abs(p[0])) * smoothstep(0.3, 0.9, n[1]);
		return [c[0] * dark, c[1] * dark, c[2] * dark];
	}, true);
	// Eyes: large, dark, wet, set on the sides of the head.
	b.look(SURF.EYE, [0.03, 0.022, 0.016]);
	for (const s of [1, -1]) b.ball([s * 0.0475, 1.35, 0.668], [0.0105, 0.012, 0.0125], [D.HEAD, 0, 0], 12, 8);
	for (const [s, ear] of [[1, D.EARL], [-1, D.EARR]] as const) {
		// An ear: a long cupped leaf, furred outside, pale and bare within, dark at its tip.
		b.look(SURF.FUR, COAT, 1);
		b.loft([[X([0.04, 1.378, 0.588], s), 0.012, 0.016], [X([0.07, 1.4, 0.578], s), 0.011, 0.03], [X([0.1, 1.432, 0.566], s), 0.009, 0.036], [X([0.128, 1.468, 0.556], s), 0.006, 0.024], [X([0.146, 1.5, 0.55], s), 0.002, 0.004]],
			[ear, 0, 0], { nu: 12, nv: 12, side: [0, 0.6, 0.8], cap: [true, true], shape: (a) => [1, Math.sin(a) > 0 ? 1 : 0.25],
				paint: (p, n) => (n[2] > 0.25 ? [CREAM[0] * 0.9, CREAM[1] * 0.75, CREAM[2] * 0.7] : p[1] > 1.47 ? DARK : COAT) });
		// A young stag's antlers: a beam and a brow tine.
		b.part = DEER_PART.ANTLERS;
		b.look(SURF.HORN, [0.36, 0.3, 0.2]);
		b.loft([[X([0.03, 1.385, 0.6], s), 0.016, 0.016], [X([0.035, 1.405, 0.598], s), 0.013, 0.013], [X([0.07, 1.48, 0.55], s), 0.011, 0.011], [X([0.115, 1.61, 0.5], s), 0.008, 0.008], [X([0.1, 1.74, 0.53], s), 0.002, 0.002]], [D.HEAD, 0, 0], { nu: 10, nv: 14, cap: [false, true], shape: (a, v) => { const k = 1 + 0.08 * Math.sin(a * 5 + v * 9); return [k, k]; } });
		b.loft([[X([0.045, 1.425, 0.583], s), 0.009, 0.009], [X([0.062, 1.475, 0.645], s), 0.006, 0.006], [X([0.068, 1.54, 0.675], s), 0.0015, 0.0015]], [D.HEAD, 0, 0], { nu: 8, nv: 6, cap: [false, true] });
		b.loft([[X([0.105, 1.575, 0.512], s), 0.007, 0.007], [X([0.15, 1.65, 0.47], s), 0.0015, 0.0015]], [D.HEAD, 0, 0], { nu: 8, nv: 4, cap: [false, true] });
		b.part = 0;
	}
	// Below the knee and the hock a deer's leg is bone and tendon: the knee's knob, the flat cannon with the tendon
	// standing off behind it, the fetlock, the pastern sloping into a cloven hoof with two dewclaws above its heel.
	const legPaint = (p: Vec3): Vec3 => blend(0.5 * smoothstep(0.5, 0.2, p[1]));
	for (const s of [1, -1]) {
		const fu = s > 0 ? D.FLU : D.FRU, hu = s > 0 ? D.HLU : D.HRU;
		b.look(SURF.FUR, COAT, 1);
		b.loft([
			[X([0.092, 0.5, 0.31], s), 0.024, 0.03], [X([0.09, 0.42, 0.31], s), 0.02, 0.023], [X([0.09, 0.36, 0.312], s), 0.021, 0.025], [X([0.09, 0.33, 0.31], s), 0.02, 0.023],
			[X([0.09, 0.28, 0.306], s), 0.013, 0.017], [X([0.09, 0.16, 0.302], s), 0.012, 0.016], [X([0.09, 0.1, 0.3], s), 0.016, 0.02], [X([0.09, 0.07, 0.305], s), 0.014, 0.017], [X([0.09, 0.045, 0.314], s), 0.016, 0.019]
		], (p): Skin => [fu, fu + 1, 1 - smoothstep(0.31, 0.37, p[1])], { nu: 12, nv: 30, cap: [true, true], paint: legPaint });
		b.loft([
			[X([0.096, 0.5, -0.465], s), 0.027, 0.04], [X([0.095, 0.43, -0.487], s), 0.019, 0.03], [X([0.095, 0.385, -0.502], s), 0.018, 0.03], [X([0.095, 0.35, -0.495], s), 0.017, 0.024],
			[X([0.095, 0.3, -0.482], s), 0.012, 0.017], [X([0.095, 0.16, -0.458], s), 0.012, 0.016], [X([0.095, 0.1, -0.447], s), 0.016, 0.02], [X([0.095, 0.07, -0.44], s), 0.014, 0.017], [X([0.095, 0.045, -0.43], s), 0.016, 0.019]
		], (p): Skin => [hu, hu + 1, 1 - smoothstep(0.34, 0.4, p[1])], { nu: 12, nv: 30, cap: [true, true], paint: legPaint });
		b.look(SURF.HORN, HOOF);
		for (const [bone, fx, fz] of [[fu + 1, 0.09, 0.314], [hu + 1, 0.095, -0.43]] as const) {
			for (const t of [-1, 1]) b.loft([[X([fx + t * 0.0085, 0.05, fz - 0.004], s), 0.009, 0.012], [X([fx + t * 0.009, 0.026, fz + 0.008], s), 0.0095, 0.017], [X([fx + t * 0.008, 0.004, fz + 0.018], s), 0.008, 0.02], [X([fx + t * 0.006, 0.0, fz + 0.034], s), 0.002, 0.003]],
				[bone, 0, 0], { nu: 8, nv: 8, cap: [true, true] });
			for (const t of [-1, 1]) b.ball(X([fx + t * 0.009, 0.066, fz - 0.02], s), [0.005, 0.007, 0.005], [bone, 0, 0], 6, 4);
		}
	}
	b.look(SURF.FUR, COAT, 1);
	b.loft([[[0, 0.9, -0.535], 0.032, 0.022], [[0, 0.83, -0.59], 0.034, 0.018], [[0, 0.76, -0.615], 0.022, 0.012], [[0, 0.71, -0.625], 0.006, 0.005]], [D.TAIL, 0, 0], { nu: 10, nv: 8, cap: [true, true], paint: (_p, n) => (n[2] < 0.1 ? CREAM : DARK) });
	return b.finish();
}

/**
 * A sika deer: walks a few lengths (a four-beat walk, each hoof in turn), stops and lowers its head to graze, looks
 * up with its ears forward when something catches its attention, flicks its tail, moves on.
 */
export class Deer extends Animal {
	mover: Mover;
	graze = 0;
	fear = 0;
	constructor(route: Route, start: number, size: number, seed: number, tint: Vec3, antlers: boolean) {
		super(D_REST, size, seed);
		this.a = tint;
		this.radius = 0.7;
		if (antlers) this.mask |= 1 << DEER_PART.ANTLERS;
		this.mover = new Mover(route, 0.55, start, (_, n) => 9 + 10 * fract(seed * 3.7 + n * 0.43));
	}
	animate(time: number, dt: number) {
		const m = this.mover, P = this.pose, size = P.size, r = m.route;
		// Someone walking near: the head comes up at eight metres; at five the deer moves off, quicker than it came.
		const away = this.player ? Math.hypot(this.player[0] - this.x, this.player[2] - this.z) : 1e9;
		this.fear += ((away < 5 ? 1 : away < 8 ? 0.45 : 0) - this.fear) * Math.min(1, dt * (away < 8 ? 4 : 0.5));
		if (this.fear > 0.7) m.leave();
		m.hurry = 1 + 1.5 * smoothstep(0.5, 1, this.fear);
		m.update(dt);
		const s = m.distance;
		const front = r.at(s + 0.3 * size), hind = r.at(s - 0.44 * size);
		const feet = D_LEGS.map((l, i) => {
			const f = footfall(r, m.phase, i * 0.25, 0.76, Math.sign(l.root[0]) * 0.085 * size, l.end[2] * size);
			return { f, ground: floorAt(f.x, f.z) };
		});
		const gf = (feet[1].ground + feet[3].ground) / 2, gh = (feet[0].ground + feet[2].ground) / 2;
		// Head down while halted, up for a look around now and then (and up at once when the halt ends).
		const t = m.wait > 0 ? m.stopped : -1;
		const wary = smoothstep(0.1, 0.4, this.fear);
		const alert = Math.max(wary, t >= 0 ? pulse(0.42, 0.62, 0.06, fract(t / 11 + this.seed)) : 0);
		const want = t >= 0.5 && m.wait > 1.2 ? 1 - alert : 0;
		this.graze += (want - this.graze) * Math.min(1, dt * 2.2);
		const g = smoothstep(0, 1, this.graze);
		const dip = 0.05 * g * size;
		const F: Vec3 = [front.x, gf + 0.8 * size - dip, front.z], B: Vec3 = [hind.x, gh + 0.8 * size, hind.z];
		const along = normalize(sub(F, B));
		const sway = Math.sin(TAU * m.phase) * m.gait;
		const body = qmul(qlook(along), qaxis([0, 0, 1], 0.02 * sway));
		const centre = madd(madd(B, along, 0.34 * size), [0, 1, 0], 0.012 * size * Math.cos(2 * TAU * m.phase) * m.gait);
		P.set(D.BODY, body, centre);
		P.child(D.CHEST, D.BODY, qeuler(0.05 * g, 0.03 * sway, 0));
		const nod = 0.05 * Math.sin(2 * TAU * m.phase + 0.6) * m.gait;
		const chew = g * 0.03 * Math.sin(time * 9 + this.seed * 20);
		// It looks at whoever startled it, as far as its neck turns.
		let toward = Math.sign(Math.sin(this.seed * 40 + m.count)) * 0.7;
		if (wary > 0 && this.player) {
			const bearing = Math.atan2(this.player[0] - this.x, this.player[2] - this.z) - Math.atan2(along[0], along[2]);
			toward = mix(toward, clamp(Math.atan2(Math.sin(bearing), Math.cos(bearing)), -1.5, 1.5), wary);
		}
		const look = (1 - g) * (alert * toward + 0.25 * drift(time * 0.4, this.seed) * (1 - wary));
		P.child(D.NECK, D.CHEST, qeuler(nod + 1.45 * g + 0.1 * g * Math.sin(time * 0.6 + this.seed * 5), 0.25 * g * drift(time * 0.25, this.seed + 1), 0));
		P.child(D.NECK2, D.NECK, qeuler(0.55 * g - 0.12 * alert, look * 0.55, 0));
		P.child(D.HEAD, D.NECK2, qeuler(-nod - 0.92 * g + chew + 0.08 * alert, look * 0.45, 0));
		const flick = (k: number) => pulse(0.0, 0.07, 0.02, fract(time * 0.23 + this.seed * k)) * Math.sin(time * 40);
		P.child(D.EARL, D.HEAD, qeuler(0, 0.5 * flick(3.1) - 0.3 * alert, 0.25 * g));
		P.child(D.EARR, D.HEAD, qeuler(0, 0.5 * flick(7.7) + 0.3 * alert, -0.25 * g));
		P.child(D.TAIL, D.BODY, qeuler(-0.2 * alert, 0.6 * pulse(0, 0.12, 0.03, fract(time * 0.31 + this.seed * 9)) * Math.sin(time * 26), 0));
		const fw = qrot(body, [0, 0, 1]);
		D_LEGS.forEach((l, i) => {
			const { f, ground } = feet[i];
			const fore = l.sign > 0;
			const lift = f.lift * (fore ? 0.1 : 0.07) * size * (0.4 + 0.6 * m.gait);
			solveLimb(P, l, P.point(fore ? D.CHEST : D.BODY, l.root), [f.x, ground + 0.03 * size + lift, f.z], fw);
		});
	}
}

// -- chicken -----------------------------------------------------------------------------------------------------------

const C = { BODY: 0, NECK: 1, HEAD: 2, LT: 3, LS: 4, LF: 5, RT: 6, RS: 7, RF: 8, TAIL: 9 } as const;
const C_HIP: Vec3 = [0.035, 0.17, 0], C_KNEE: Vec3 = [0.035, 0.09, -0.015], C_FOOT: Vec3 = [0.035, 0.012, 0];
const C_REST: Vec3[] = [[0, 0.2, 0], [0, 0.25, 0.09], [0, 0.37, 0.125], C_HIP, C_KNEE, C_FOOT, X(C_HIP, -1), X(C_KNEE, -1), X(C_FOOT, -1), [0, 0.25, -0.1]];
const C_LEGS = [1, -1].map((s, i) => limb(C.LT + i * 3, C.LS + i * 3, C.LF + i * 3, X(C_HIP, s), X(C_KNEE, s), X(C_FOOT, s), -1));
export const CHICKEN_PART = { ROOSTER: 1 } as const;

export function buildChicken(detail: number): { vertices: Float32Array; indices: Uint32Array } {
	const b = new SkinBuilder(detail);
	const RED: Vec3 = [0.42, 0.05, 0.035], LEG: Vec3 = [0.42, 0.32, 0.1];
	// The body: a deep breast carried low and forward, the back rising to the tail; darker under the folded wings.
	b.look(SURF.FUR, [1, 1, 1], 1, FEATURE.PLUMAGE);
	b.loft([
		[[0, 0.235, -0.16], 0.02, 0.03], [[0, 0.216, -0.09], 0.068, 0.075], [[0, 0.198, -0.01], 0.084, 0.092], [[0, 0.204, 0.06], 0.078, 0.089],
		[[0, 0.232, 0.105], 0.052, 0.062], [[0, 0.26, 0.128], 0.03, 0.036]
	], [C.BODY, 0, 0], { nu: 20, nv: 20, cap: [true, true], paint: (p, n) => (n[1] < -0.5 ? [0.82, 0.82, 0.82] : p[2] < -0.1 ? [0.9, 0.9, 0.9] : [1, 1, 1]) });
	// The wings, folded against the flanks: a flat blade each, its long flight feathers reaching back under the tail.
	for (const s of [1, -1])
		b.loft([
			[X([0.066, 0.245, 0.062], s), 0.012, 0.022], [X([0.086, 0.232, 0.02], s), 0.016, 0.05], [X([0.09, 0.218, -0.04], s), 0.014, 0.05],
			[X([0.078, 0.206, -0.1], s), 0.009, 0.034], [X([0.058, 0.2, -0.15], s), 0.003, 0.012]
		], [C.BODY, 0, 0], { nu: 10, nv: 14, cap: [true, true], paint: (p) => { const k = 0.92 - 0.3 * smoothstep(-0.02, -0.14, p[2]); return [k, k, k]; } });
	b.loft([[[0, 0.235, 0.085], 0.042, 0.046], [[0, 0.31, 0.115], 0.028, 0.03], [[0, 0.375, 0.128], 0.023, 0.024]], chain([C.BODY, C.NECK, C.HEAD], [-0.2, 0.4, 1.6]), { nu: 12, nv: 10 });
	b.ball([0, 0.388, 0.136], [0.022, 0.024, 0.029], [C.HEAD, 0, 0], 12, 8);
	// The tail: a fan of stiff feathers held up, each a narrow blade.
	for (let k = -3; k <= 3; k++) {
		const f = k / 3, tip: Vec3 = [f * 0.045, 0.345 + 0.05 * (1 - f * f), -0.185 - 0.025 * (1 - f * f)];
		b.loft([[[f * 0.012, 0.24, -0.105], 0.004, 0.014], [[f * 0.03, mix(0.24, tip[1], 0.55), mix(-0.105, tip[2], 0.6)], 0.004, 0.026], [tip, 0.002, 0.012], [[tip[0] * 1.05, tip[1] + 0.012, tip[2] - 0.008], 0.001, 0.003]],
			[C.TAIL, 0, 0], { nu: 6, nv: 6, side: [1, 0, 0], cap: [true, true], paint: () => [0.86 - 0.12 * Math.abs(f), 0.86 - 0.12 * Math.abs(f), 0.86 - 0.12 * Math.abs(f)] });
	}
	b.loft([[[0, 0.24, -0.1], 0.04, 0.032], [[0, 0.285, -0.14], 0.02, 0.03], [[0, 0.32, -0.16], 0.006, 0.012]], [C.TAIL, 0, 0], { nu: 10, nv: 6, cap: [true, true] });
	// The cock: long sickle feathers arching up out of the tail and falling behind it, glossy and dark; a cape of
	// narrow hackles over the neck and shoulders and saddle feathers draping from the back, in his own bright colour.
	b.part = CHICKEN_PART.ROOSTER;
	b.look(SURF.FUR, [1, 1, 1], 2, FEATURE.PLUMAGE);
	for (let k = -4; k <= 4; k++) {
		const f = k / 4, long = 1 - 0.45 * Math.abs(f), spread = f * 0.05;
		const apex: Vec3 = [spread * 0.8, 0.39 + 0.13 * long, -0.2 - 0.05 * long], tip: Vec3 = [spread * 1.7, 0.3 + 0.04 * long - 0.02 * Math.abs(k % 2), -0.3 - 0.12 * long];
		b.loft([
			[[f * 0.014, 0.255, -0.105], 0.004, 0.012], [[spread * 0.4, mix(0.255, apex[1], 0.6), mix(-0.105, apex[2], 0.45)], 0.004, 0.016], [apex, 0.003, 0.017],
			[[mix(apex[0], tip[0], 0.55), mix(apex[1], tip[1], 0.35), mix(apex[2], tip[2], 0.6)], 0.003, 0.014], [tip, 0.001, 0.004]
		], [C.TAIL, 0, 0], { nu: 6, nv: 14, side: [1, 0, 0], cap: [true, true] });
	}
	b.look(SURF.FUR, [1, 1, 1], 3, FEATURE.PLUMAGE);
	b.loft([[[0, 0.368, 0.124], 0.026, 0.027], [[0, 0.32, 0.112], 0.036, 0.04], [[0, 0.272, 0.09], 0.054, 0.058], [[0, 0.24, 0.06], 0.07, 0.06], [[0, 0.225, 0.035], 0.074, 0.05]],
		chain([C.HEAD, C.NECK, C.BODY], [-0.3, 0.45, 0.8]), { nu: 14, nv: 12, shape: (a, v) => { const k = 1 + 0.07 * Math.sin(a * 11) * v; return [k, k]; } });
	b.loft([[[0, 0.222, 0.0], 0.082, 0.062], [[0, 0.226, -0.05], 0.084, 0.062], [[0, 0.236, -0.1], 0.07, 0.05], [[0, 0.246, -0.15], 0.03, 0.03]],
		[C.BODY, 0, 0], { nu: 16, nv: 10, cap: [true, true], shape: (a, v) => { const k = 1 + 0.05 * Math.sin(a * 13) * (0.4 + v); return [k, k]; } });
	// His comb, tall and saw-edged, and long wattles; the hens' are small.
	b.look(SURF.SKIN, RED);
	b.ball([0, 0.418, 0.135], [0.005, 0.016, 0.03], [C.HEAD, 0, 0], 8, 6);
	for (let k = 0; k < 5; k++) b.loft([[[0, 0.42, 0.158 - k * 0.013], 0.005, 0.009], [[0, 0.44 + 0.008 * Math.sin(k * 0.9 + 0.6), 0.154 - k * 0.014], 0.004, 0.006], [[0, 0.452 + 0.01 * Math.sin(k * 0.9 + 0.6), 0.149 - k * 0.015], 0.001, 0.001]], [C.HEAD, 0, 0], { nu: 6, nv: 4, cap: [false, true] });
	for (const s of [1, -1]) b.ball([s * 0.007, 0.35, 0.156], [0.005, 0.022, 0.011], [C.HEAD, 0, 0], 8, 6);
	b.part = 0;
	b.look(SURF.SKIN, RED);
	b.ball([0, 0.415, 0.136], [0.004, 0.012, 0.02], [C.HEAD, 0, 0], 8, 6);
	b.ball([0, 0.362, 0.155], [0.005, 0.011, 0.007], [C.HEAD, 0, 0], 8, 6);
	b.look(SURF.HORN, [0.5, 0.38, 0.12]);
	b.loft([[[0, 0.384, 0.158], 0.009, 0.009], [[0, 0.379, 0.18], 0.006, 0.006], [[0, 0.373, 0.198], 0.001, 0.001]], [C.HEAD, 0, 0], { nu: 8, nv: 4, cap: [false, true] });
	b.look(SURF.EYE, [0.25, 0.1, 0.02]);
	for (const s of [1, -1]) b.ball([s * 0.02, 0.392, 0.146], [0.004, 0.005, 0.005], [C.HEAD, 0, 0], 6, 4);
	for (const [i, s] of [[0, 1], [1, -1]] as const) {
		const t = C.LT + i * 3;
		b.look(SURF.FUR, [1, 1, 1], 1);
		b.loft([[X([0.035, 0.2, 0], s), 0.026, 0.032], [X([0.035, 0.14, -0.006], s), 0.018, 0.02], [X([0.035, 0.1, -0.013], s), 0.008, 0.009]], [t, 0, 0], { nu: 8, nv: 6, cap: [true, false] });
		b.look(SURF.HORN, LEG);
		b.loft([[X([0.035, 0.11, -0.012], s), 0.006, 0.006], [X([0.035, 0.09, -0.015], s), 0.007, 0.007], [X([0.035, 0.05, -0.008], s), 0.005, 0.005], [X([0.035, 0.012, 0], s), 0.006, 0.006]],
			(p): Skin => [t, t + 1, 1 - smoothstep(0.082, 0.098, p[1])], { nu: 6, nv: 8, cap: [false, true] });
		for (const [ax, az] of [[0, 1], [0.5, 0.87], [-0.5, 0.87], [0, -0.5]])
			b.loft([[X([0.035, 0.008, 0], s), 0.004, 0.004], [X([0.035 + ax * 0.02, 0.005, az * 0.02], s), 0.0035, 0.0035], [X([0.035 + ax * 0.04, 0.004, az * 0.04], s), 0.0015, 0.0015]], [t + 2, 0, 0], { nu: 6, nv: 2, cap: [false, true] });
	}
	return b.finish();
}

/** A hen (or the cock): quick little steps, the head jerking forward with each; stops to peck at the ground. */
export class Chicken extends Animal {
	mover: Mover;
	constructor(route: Route, start: number, size: number, seed: number, feathers: Vec3, rooster = false) {
		super(C_REST, size, seed);
		this.a = feathers;
		this.b = [0.05, 0.09, 0.07];
		this.radius = 0.2;
		this.home = 0.25 + 0.2 * seed;
		if (rooster) {
			this.mask |= 1 << CHICKEN_PART.ROOSTER;
			this.c = [0.52, 0.27, 0.05];   // his hackles and saddle: burnished gold
		}
		this.mover = new Mover(route, 2.1 + 0.5 * seed, start, (_, n) => 2.2 + 5 * fract(seed * 9.1 + n * 0.29));
	}
	animate(time: number, dt: number) {
		const m = this.mover, P = this.pose, size = P.size, r = m.route;
		m.update(dt);
		const here = r.at(m.distance), fw = fwdOf(here.yaw);
		const feet = [1, -1].map((s, i) => {
			const f = footfall(r, m.phase, i * 0.5, 0.6, s * 0.033 * size);
			return { f, ground: floorAt(f.x, f.z) };
		});
		const ground = (feet[0].ground + feet[1].ground) / 2;
		// Pecking: down fast, up, a look about; several times a halt.
		const t = m.wait > 0 ? m.stopped : -1;
		const beat = fract(t / 0.62 + this.seed);
		const eating = t >= 0 && Math.sin(t * 0.9 + this.seed * 30 + m.count) > -0.35 ? 1 : 0;
		const peck = t >= 0.2 && m.wait > 0.3 ? eating * pulse(0.0, 0.5, 0.11, beat) : 0;
		const bob = Math.cos(2 * TAU * m.phase) * m.gait;
		const body: Vec3 = [here.x, ground + (0.195 - 0.02 * peck + 0.004 * bob) * size, here.z];
		P.set(C.BODY, qeuler(0.62 * peck, here.yaw, 0.05 * Math.sin(TAU * m.phase) * m.gait), body);
		const hold = headHold(fract(2 * m.phase)) * 0.5 * m.gait;
		// Between pecks the head turns in jerks, as birds' heads do.
		const jerk = (1 - peck) * (1 - m.gait) * (fract(Math.floor(time * 1.7 + this.seed * 10) * 0.618) - 0.5) * 1.6;
		P.child(C.NECK, C.BODY, qeuler(hold + 0.85 * peck, 0, 0));
		P.child(C.HEAD, C.NECK, qeuler(-hold + 0.35 * peck, jerk, 0));
		P.child(C.TAIL, C.BODY, qeuler(-0.35 * peck + 0.05 * bob, 0, 0));
		C_LEGS.forEach((l, i) => {
			const { f, ground } = feet[i];
			const end = solveLimb(P, l, P.point(C.BODY, l.root), [f.x, ground + 0.012 * size + f.lift * 0.035 * size, f.z], fw);
			P.set(l.foot, qeuler(0.9 * f.lift, f.yaw), end);
		});
	}
}

// -- cat ---------------------------------------------------------------------------------------------------------------

const K = { BODY: 0, CHEST: 1, HEAD: 2, FLU: 3, FLL: 4, FRU: 5, FRL: 6, HLU: 7, HLL: 8, HRU: 9, HRL: 10, T1: 11, T2: 12, T3: 13 } as const;
const K_SHOULDER: Vec3 = [0.04, 0.2, 0.1], K_ELBOW: Vec3 = [0.04, 0.11, 0.09], K_FORE: Vec3 = [0.04, 0.016, 0.105];
const K_HIP: Vec3 = [0.045, 0.2, -0.14], K_HOCK: Vec3 = [0.045, 0.1, -0.19], K_HIND: Vec3 = [0.045, 0.016, -0.145];
const K_REST: Vec3[] = [
	[0, 0.24, -0.12], [0, 0.24, 0.08], [0, 0.3, 0.2],
	K_SHOULDER, K_ELBOW, X(K_SHOULDER, -1), X(K_ELBOW, -1), K_HIP, K_HOCK, X(K_HIP, -1), X(K_HOCK, -1),
	[0, 0.25, -0.2], [0, 0.27, -0.33], [0, 0.31, -0.44]
];
const K_LEGS = [
	limb(K.HLU, K.HLL, -1, K_HIP, K_HOCK, K_HIND, -1), limb(K.FLU, K.FLL, -1, K_SHOULDER, K_ELBOW, K_FORE, -1),
	limb(K.HRU, K.HRL, -1, X(K_HIP, -1), X(K_HOCK, -1), X(K_HIND, -1), -1), limb(K.FRU, K.FRL, -1, X(K_SHOULDER, -1), X(K_ELBOW, -1), X(K_FORE, -1), -1)
];

/**
 * A cat's body as a field, standing, facing +Z: a narrow deep chest slung between the shoulders (whose blades stand
 * above the spine when it walks), a long loin, round hindquarters; the forelegs straight columns, the hind legs
 * folded at stifle and hock; paws with their toes.
 */
function catBody(x: number, y: number, z: number): number {
	const { ball, limb, blend } = sdf;
	const a = Math.abs(x);
	let d = ball(x, y, z, 0, 0.238, 0.07, 0.054, 0.07, 0.085);
	d = blend(d, ball(x, y, z, 0, 0.243, -0.05, 0.058, 0.064, 0.105), 0.04);
	d = blend(d, ball(a, y, z, 0.012, 0.242, -0.155, 0.054, 0.066, 0.068), 0.04);
	d = blend(d, ball(a, y, z, 0.022, 0.298, 0.085, 0.02, 0.018, 0.04), 0.02);                    // shoulder blades
	d = blend(d, limb(x, y, z, 0, 0.264, 0.125, 0, 0.3, 0.185, 0.043, 0.04), 0.03);               // neck
	d = blend(d, ball(a, y, z, 0.043, 0.225, 0.095, 0.027, 0.06, 0.04), 0.025);                   // shoulder and upper arm
	d = blend(d, limb(a, y, z, 0.04, 0.185, 0.1, 0.04, 0.11, 0.09, 0.024, 0.0175), 0.02);
	d = blend(d, limb(a, y, z, 0.04, 0.11, 0.09, 0.04, 0.035, 0.1, 0.017, 0.015), 0.012);
	d = blend(d, ball(a, y, z, 0.05, 0.205, -0.14, 0.032, 0.07, 0.058), 0.03);                    // thigh
	d = blend(d, limb(a, y, z, 0.046, 0.17, -0.125, 0.045, 0.1, -0.19, 0.027, 0.014), 0.02);
	d = blend(d, limb(a, y, z, 0.045, 0.1, -0.19, 0.045, 0.032, -0.155, 0.0135, 0.013), 0.01);
	if (y < 0.05)
		for (const [px, pz] of [[0.04, 0.114], [0.045, -0.137]]) {
			d = blend(d, ball(a, y, z, px, 0.016, pz, 0.0175, 0.014, 0.025), 0.01);
			for (let t = -1.5; t <= 1.5; t++) d = blend(d, ball(a, y, z, px + t * 0.0085, 0.011, pz + 0.02 - 0.003 * Math.abs(t), 0.0052, 0.007, 0.009), 0.003);
		}
	return d;
}
/** The head: a round skull, full cheeks, a short muzzle with its whisker pads and chin, brows over large eyes. */
function catHead(x: number, y: number, z: number): number {
	const { ball, limb, blend, carve } = sdf;
	const a = Math.abs(x);
	let d = ball(x, y, z, 0, 0.32, 0.212, 0.046, 0.041, 0.045);
	d = blend(d, ball(a, y, z, 0.03, 0.307, 0.222, 0.022, 0.02, 0.024), 0.015);
	d = blend(d, ball(x, y, z, 0, 0.304, 0.25, 0.02, 0.015, 0.017), 0.012);
	d = blend(d, limb(x, y, z, 0, 0.324, 0.243, 0, 0.311, 0.265, 0.011, 0.007), 0.008);
	d = blend(d, ball(a, y, z, 0.0105, 0.3005, 0.2585, 0.0105, 0.0085, 0.009), 0.005);
	d = blend(d, ball(x, y, z, 0, 0.2925, 0.25, 0.011, 0.008, 0.01), 0.006);
	d = blend(d, ball(a, y, z, 0.02, 0.338, 0.24, 0.014, 0.008, 0.012), 0.01);
	d = blend(d, ball(a, y, z, 0.03, 0.352, 0.2, 0.014, 0.012, 0.012), 0.01);
	d = carve(d, ball(a, y, z, 0.0205, 0.326, 0.2525, 0.0095, 0.0085, 0.008), 0.004);
	return carve(d, limb(a, y, z, 0, 0.2975, 0.2655, 0.012, 0.2945, 0.257, 0.0016, 0.0012), 0.002);
}

export function buildCat(detail: number): { vertices: Float32Array; indices: Uint32Array } {
	const b = new SkinBuilder(detail);
	const WHITE: Vec3 = [1.55, 1.5, 1.4], COAT: Vec3 = [1, 1, 1];   // (times the instance's coat colour: white is paler, not white paint)
	// A tabby with white: bib, belly, muzzle and socks.
	const coat = (p: Vec3, n: Vec3): Vec3 =>
		n[1] < -0.5 || p[1] < 0.045 || (p[2] > 0.09 && n[2] > 0.35 && p[1] < 0.275 && Math.abs(p[0]) < 0.035) ? WHITE : COAT;
	const skin = (p: Vec3): Skin => {
		const a = Math.abs(p[0]), left = p[0] > 0;
		if (a > 0.016 && p[2] > 0.04 && p[1] < 0.27) {
			const up = left ? K.FLU : K.FRU;
			return p[1] > 0.14 ? [K.CHEST, up, smoothstep(0.28, 0.16, p[1]) * smoothstep(0.014, 0.034, a)] : [up, up + 1, 1 - smoothstep(0.09, 0.13, p[1])];
		}
		if (a > 0.016 && p[2] < -0.08 && p[1] < 0.26) {
			const up = left ? K.HLU : K.HRU;
			return p[1] > 0.135 ? [K.BODY, up, smoothstep(0.27, 0.15, p[1]) * smoothstep(0.016, 0.04, a)] : [up, up + 1, 1 - smoothstep(0.08, 0.12, p[1])];
		}
		if (p[1] > 0.25 && p[2] > 0.12) return [K.CHEST, K.HEAD, smoothstep(0.13, 0.2, p[2])];
		return [K.BODY, K.CHEST, smoothstep(-0.1, 0.07, p[2])];
	};
	b.look(SURF.FUR, COAT, 1, FEATURE.TABBY);
	b.carve(catBody, [-0.1, 0.0, -0.25], [0.1, 0.34, 0.2], 0.0058, skin, coat);
	b.carve(catHead, [-0.065, 0.27, 0.15], [0.065, 0.375, 0.28], 0.0034, () => [K.HEAD, 0, 0],
		(p, n) => ((p[2] > 0.238 && p[1] < 0.312) || (n[1] < -0.3 && p[2] > 0.2) ? WHITE : COAT), true);
	for (const s of [1, -1]) {
		// Ears: thin, cupped, pink and bare inside. Eyes: amber, the pupil a slit by day. Whiskers.
		b.look(SURF.FUR, COAT, 1);
		b.loft([[X([0.03, 0.352, 0.2], s), 0.018, 0.01], [X([0.036, 0.372, 0.199], s), 0.014, 0.008], [X([0.041, 0.392, 0.197], s), 0.007, 0.005], [X([0.043, 0.405, 0.196], s), 0.001, 0.001]],
			[K.HEAD, 0, 0], { nu: 12, nv: 8, cap: [false, true], shape: (a) => [1, Math.sin(a) > 0 ? 0.2 : 1], paint: (_p, n) => (n[2] > 0.35 ? [1.3, 0.8, 0.75] : COAT) });
		b.look(SURF.EYE, [0.42, 0.3, 0.05]);
		b.ball(X([0.0205, 0.326, 0.2525], s), [0.0086, 0.008, 0.007], [K.HEAD, 0, 0], 12, 8);
		b.look(SURF.EYE, [0.01, 0.01, 0.01]);
		b.ball(X([0.0212, 0.326, 0.2585], s), [0.0022, 0.0062, 0.0016], [K.HEAD, 0, 0], 8, 6);
		b.look(SURF.HORN, [0.55, 0.53, 0.5]);
		for (let k = 0; k < 4; k++) b.loft([[X([0.013, 0.301 - k * 0.0022, 0.262], s), 0.0005, 0.0005], [X([0.045, 0.304 - k * 0.006, 0.262 - k * 0.004], s), 0.0004, 0.0004], [X([0.075, 0.298 - k * 0.012, 0.25 - k * 0.006], s), 0.0002, 0.0002]], [K.HEAD, 0, 0], { nu: 3, nv: 4 });
	}
	b.look(SURF.SKIN, [0.42, 0.2, 0.18]);
	b.ball([0, 0.3105, 0.2685], [0.0052, 0.0038, 0.0035], [K.HEAD, 0, 0], 8, 6);
	b.look(SURF.FUR, COAT, 1, FEATURE.TABBY);
	b.loft([[[0, 0.25, -0.19], 0.021, 0.021], [[0, 0.255, -0.26], 0.018, 0.018], [[0, 0.27, -0.33], 0.017, 0.017], [[0, 0.31, -0.44], 0.015, 0.015], [[0, 0.345, -0.5], 0.01, 0.01]],
		chain([K.T1, K.T2, K.T3], [0.1, 0.5, 0.8]), { nu: 10, nv: 20, cap: [true, true] });
	return b.finish();
}

/**
 * The cat on the veranda: sits for a long while watching the garden, the end of its tail restless; then gets up,
 * pads along the boards to the other end, and sits again.
 */
export class Cat extends Animal {
	mover: Mover;
	sit = 1;
	constructor(route: Route, start: number, size: number, seed: number, coat: Vec3) {
		super(K_REST, size, seed);
		this.a = coat;
		this.radius = 0.25;
		this.mover = new Mover(route, 1.15, start, (_, n) => 22 + 25 * fract(seed * 5.1 + n * 0.41));
	}
	animate(time: number, dt: number) {
		const m = this.mover, P = this.pose, size = P.size, r = m.route;
		m.update(dt);
		const here = r.at(m.distance), fw = fwdOf(here.yaw);
		const want = m.wait > 1.0 && m.stopped > 0.4 ? 1 : 0;
		this.sit += (want - this.sit) * Math.min(1, dt * 2.5);
		const sit = smoothstep(0, 1, this.sit);
		const feet = K_LEGS.map((l, i) => {
			const f = footfall(r, m.phase, i * 0.25, 0.76, Math.sign(l.root[0]) * 0.04 * size, l.end[2] * size);
			return { f, ground: floorAt(f.x, f.z) };
		});
		const ground = floorAt(here.x, here.z);
		// Sitting: the hips go down to the boards and the back slopes up to the shoulders.
		const dy = 0.16 * sit * size, reach = Math.sqrt(0.22 * 0.22 * size * size - dy * dy);
		const sway = Math.sin(TAU * m.phase) * m.gait;
		const hips: Vec3 = [here.x - fw[0] * 0.12 * size, ground + mix(0.24, 0.08, sit) * size + 0.004 * Math.cos(2 * TAU * m.phase) * m.gait, here.z - fw[2] * 0.12 * size];
		const along = normalize([fw[0] * reach, dy, fw[2] * reach]);
		const body = qmul(qlook(along), qaxis([0, 0, 1], 0.04 * sway));
		P.set(K.BODY, body, hips, 1 + 0.012 * Math.sin(time * 1.9) * sit);
		P.child(K.CHEST, K.BODY, qeuler(0.25 * sit, 0.06 * sway, 0));
		const gaze = sit * (0.9 * drift(time * 0.21, this.seed) + 0.25 * drift(time * 0.9, this.seed + 4));
		P.child(K.HEAD, K.CHEST, qeuler(0.5 * sit + 0.05 * Math.sin(2 * TAU * m.phase) * m.gait, gaze, 0));
		const flick = pulse(0, 0.3, 0.08, fract(time * 0.19 + this.seed)) * Math.sin(time * 9) + 0.25 * Math.sin(time * 1.3);
		// The tail: carried up and swaying on the move; laid round the haunches when sitting.
		P.child(K.T1, K.BODY, qeuler(mix(0.25, 0.85, sit), mix(0.15 * sway, 1.0, sit), 0));
		P.child(K.T2, K.T1, qeuler(mix(0.3, 0, sit), mix(0.1 * sway, 1.0, sit) + 0.1 * flick * sit, 0));
		P.child(K.T3, K.T2, qeuler(mix(0.2, 0, sit), mix(0.12 * sway, 0.7, sit) + 0.5 * flick, 0));
		const left: Vec3 = [Math.cos(here.yaw), 0, -Math.sin(here.yaw)];
		K_LEGS.forEach((l, i) => {
			const { f, ground } = feet[i];
			const fore = i % 2 === 1, side = Math.sign(l.root[0]);
			let target: Vec3 = [f.x, ground + 0.016 * size + f.lift * 0.035 * size, f.z];
			// Sitting, the hind paws lie forward beside the body and the hocks rest on the boards behind them.
			if (!fore) target = [mix(target[0], hips[0] + fw[0] * 0.09 * size + left[0] * side * 0.07 * size, sit), target[1], mix(target[2], hips[2] + fw[2] * 0.09 * size + left[2] * side * 0.07 * size, sit)];
			solveLimb(P, l, P.point(fore ? K.CHEST : K.BODY, l.root), target, fore ? fw : normalize(add(fw, [0, 1.5 * sit, 0])));
		});
	}
}
