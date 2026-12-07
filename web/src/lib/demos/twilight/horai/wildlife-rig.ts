// What the island's animals are made with: quaternions, a builder of smooth skinned meshes, two-bone inverse
// kinematics, and routes whose step phase is tied to the distance walked, so that a hoof on the ground stays where
// it was put down.
//
//   skinned vertex   position 3f, normal 3f, skin 3f (bone, second bone, the second's weight), colour 3f,
//                    look 4f (surface, part, feature, tint)                                            = 64 bytes
//   bone             a rotation (quaternion) and a translation with a uniform scale: 2 vec4, world space
//
// A figure's rest pose is modelled standing at the origin, facing +Z, its left hand on +X.

import { BRIDGE, HOUSE_DECK, bridgeArch, worldToHouse } from './architecture.ts';
import { MeshBuilder } from './mesh.ts';
import { sculpt, type Field } from './shapes.ts';
import { HOUSE, TAU, clamp, groundHeight, mix, smoothstep, type Vec3 } from './world.ts';

export type Quat = [number, number, number, number];
/** [bone, second bone, weight of the second]. */
export type Skin = [number, number, number];

export const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const length = (a: Vec3) => Math.hypot(a[0], a[1], a[2]);
export const normalize = (a: Vec3): Vec3 => {
	const l = Math.hypot(a[0], a[1], a[2]) || 1;
	return [a[0] / l, a[1] / l, a[2] / l];
};
export const lerp3 = (a: Vec3, b: Vec3, t: number): Vec3 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
/** a + b * s. */
export const madd = (a: Vec3, b: Vec3, s: number): Vec3 => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
export const fract = (x: number) => x - Math.floor(x);
/** Smooth 0..1..0 over [a, b] with ramps of width w. */
export const pulse = (a: number, b: number, w: number, x: number) => smoothstep(a, a + w, x) * (1 - smoothstep(b - w, b, x));
/** A slow, smooth wander in -1..1 (a few sines that never line up). */
export const drift = (t: number, seed: number) =>
	0.5 * Math.sin(t * 0.61 + seed * 12.9) + 0.3 * Math.sin(t * 1.13 + seed * 78.2) + 0.2 * Math.sin(t * 0.29 + seed * 37.7);

// -- quaternions -------------------------------------------------------------------------------------------------------

export const QID: Quat = [0, 0, 0, 1];
export function qmul(a: Quat, b: Quat): Quat {
	return [
		a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
		a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
		a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
		a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]
	];
}
export const qconj = (q: Quat): Quat => [-q[0], -q[1], -q[2], q[3]];
export function qaxis(axis: Vec3, angle: number): Quat {
	const s = Math.sin(angle / 2);
	return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(angle / 2)];
}
/** Bending forward (+), turning left (+), leaning to the right (+): yaw, then pitch, then roll. */
export function qeuler(pitch: number, yaw = 0, roll = 0): Quat {
	let q = qaxis([0, 1, 0], yaw);
	if (pitch) q = qmul(q, qaxis([1, 0, 0], pitch));
	if (roll) q = qmul(q, qaxis([0, 0, 1], roll));
	return q;
}
export function qrot(q: Quat, v: Vec3): Vec3 {
	const [x, y, z, w] = q;
	const tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
	return [v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz, v[2] + w * tz + x * ty - y * tx];
}
/** The rotation whose columns are x, y, z (orthonormal, right-handed). */
export function qbasis(x: Vec3, y: Vec3, z: Vec3): Quat {
	const m00 = x[0], m11 = y[1], m22 = z[2];
	const tr = m00 + m11 + m22;
	let q: Quat;
	if (tr > 0) {
		const s = Math.sqrt(tr + 1) * 2;
		q = [(y[2] - z[1]) / s, (z[0] - x[2]) / s, (x[1] - y[0]) / s, s / 4];
	} else if (m00 > m11 && m00 > m22) {
		const s = Math.sqrt(1 + m00 - m11 - m22) * 2;
		q = [s / 4, (y[0] + x[1]) / s, (z[0] + x[2]) / s, (y[2] - z[1]) / s];
	} else if (m11 > m22) {
		const s = Math.sqrt(1 + m11 - m00 - m22) * 2;
		q = [(y[0] + x[1]) / s, s / 4, (z[1] + y[2]) / s, (z[0] - x[2]) / s];
	} else {
		const s = Math.sqrt(1 + m22 - m00 - m11) * 2;
		q = [(z[0] + x[2]) / s, (z[1] + y[2]) / s, s / 4, (x[1] - y[0]) / s];
	}
	return q;
}
/** A limb modelled hanging down (-Y) with its front to +Z, turned to point along `dir` with its front towards `front`. */
export function qaim(dir: Vec3, front: Vec3): Quat {
	const y = normalize(scale(dir, -1));
	let z = madd(front, y, -dot(front, y));
	if (length(z) < 1e-4) z = Math.abs(y[0]) < 0.9 ? cross([1, 0, 0], y) : cross([0, 0, 1], y);
	z = normalize(z);
	return qbasis(cross(y, z), y, z);
}
/** The same for a part modelled along +Z with its top to +Y (tools, feet, a bird's body). */
export function qlook(forward: Vec3, up: Vec3 = [0, 1, 0]): Quat {
	const z = normalize(forward);
	let y = madd(up, z, -dot(up, z));
	if (length(y) < 1e-4) y = Math.abs(z[0]) < 0.9 ? cross(z, [1, 0, 0]) : cross(z, [0, 1, 0]);
	y = normalize(y);
	return qbasis(cross(y, z), y, z);
}
export function qnlerp(a: Quat, b: Quat, t: number): Quat {
	const d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0 ? -1 : 1;
	const q: Quat = [mix(a[0], b[0] * d, t), mix(a[1], b[1] * d, t), mix(a[2], b[2] * d, t), mix(a[3], b[3] * d, t)];
	const l = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
	return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
}

// -- skeletons ---------------------------------------------------------------------------------------------------------

/** The most bones a figure may have (the shader's instance stride follows from it). */
export const BONES = 20;
/** vec4s per instance in the uniform block: three of colours and switches, then two per bone. */
export const INSTANCE_VEC4 = 3 + BONES * 2;

/** One figure's bones in the world, this frame: where each bone's pivot is and how the bone is turned. */
export class Pose {
	q: Quat[] = [];
	p: Vec3[] = [];
	s: number[] = [];
	/** The figure's size (1 = as modelled). */
	size = 1;
	constructor(readonly rest: Vec3[]) {
		for (let i = 0; i < rest.length; i++) {
			this.q.push(QID);
			this.p.push([0, 0, 0]);
			this.s.push(1);
		}
	}
	set(i: number, q: Quat, p: Vec3, s = 1) {
		this.q[i] = q;
		this.p[i] = p;
		this.s[i] = s;
	}
	/** Forward kinematics: bone i hangs on `parent`, turned by `local` in the parent's frame. */
	child(i: number, parent: number, local: Quat = QID) {
		this.q[i] = qmul(this.q[parent], local);
		this.p[i] = add(this.p[parent], qrot(this.q[parent], scale(sub(this.rest[i], this.rest[parent]), this.size)));
		this.s[i] = 1;
	}
	/** A point given in bone i's rest frame (model space), in the world. */
	point(i: number, model: Vec3): Vec3 {
		return add(this.p[i], qrot(this.q[i], scale(sub(model, this.rest[i]), this.size * this.s[i])));
	}
	/** Two vec4 per bone: the quaternion, then the translation that takes a rest-pose vertex to the world and the scale. */
	write(out: Float32Array, o: number) {
		for (let i = 0; i < this.rest.length; i++) {
			const q = this.q[i], s = this.size * this.s[i];
			const r = qrot(q, this.rest[i]), p = this.p[i];
			out[o++] = q[0]; out[o++] = q[1]; out[o++] = q[2]; out[o++] = q[3];
			out[o++] = p[0] - r[0] * s; out[o++] = p[1] - r[1] * s; out[o++] = p[2] - r[2] * s; out[o++] = s;
		}
	}
}

/**
 * Where the middle joint of a two-bone limb goes: from `a` towards `c` with bones l1 and l2 long, bent to the side of
 * `pole`. If c is out of reach the limb straightens towards it; `end` is where its tip really is.
 */
export function ik2(a: Vec3, c: Vec3, l1: number, l2: number, pole: Vec3): { joint: Vec3; end: Vec3; bend: Vec3 } {
	const ac = sub(c, a);
	const d = clamp(length(ac), Math.abs(l1 - l2) + 1e-4, (l1 + l2) * 0.9995);
	const dir = normalize(ac);
	const x = (l1 * l1 - l2 * l2 + d * d) / (2 * d);
	const h = Math.sqrt(Math.max(0, l1 * l1 - x * x));
	let bend = madd(pole, dir, -dot(pole, dir));
	if (length(bend) < 1e-4) bend = Math.abs(dir[1]) < 0.9 ? cross(dir, [0, 1, 0]) : [0, 0, 1];
	bend = normalize(bend);
	return { joint: add(madd(a, dir, x), scale(bend, h)), end: madd(a, dir, d), bend };
}

// -- meshes ------------------------------------------------------------------------------------------------------------

export const VERTEX_FLOATS = 16;

/** How a surface answers light (wildlife.frag). */
export const SURF = { SKIN: 0, FUR: 7, HORN: 8, EYE: 9 } as const;
/** Painted details the fragment shader adds from the rest position. */
export const FEATURE = { NONE: 0, SPOTS: 4, TABBY: 5, PLUMAGE: 7, SHELL: 8 } as const;

/** A cross-section of a loft: its centre and its half sizes along the side axis and the other one. */
export type Ring = [c: Vec3, rSide: number, rOther: number];

export class SkinBuilder {
	v: number[] = [];
	i: number[] = [];
	surface: number = SURF.FUR;
	part = 0;
	feature: number = FEATURE.NONE;
	/** 0: the vertex colour as it is; 1, 2, 3: multiplied by the instance's first, second, third colour; 4: see wildlife.vert. */
	tint = 0;
	color: Vec3 = [1, 1, 1];
	/** 1 = full detail; the distant mesh is built with less. */
	constructor(readonly detail = 1) {}

	look(surface: number, color: Vec3, tint = 0, feature: number = FEATURE.NONE): this {
		this.surface = surface;
		this.color = color;
		this.tint = tint;
		this.feature = feature;
		return this;
	}
	get vertexCount() {
		return this.v.length / VERTEX_FLOATS;
	}
	vertex(p: Vec3, n: Vec3, skin: Skin, color: Vec3 = this.color): number {
		this.v.push(p[0], p[1], p[2], n[0], n[1], n[2], skin[0], skin[1], skin[2], color[0], color[1], color[2], this.surface, this.part, this.feature, this.tint);
		return this.v.length / VERTEX_FLOATS - 1;
	}
	segs(n: number, min = 5): number {
		return Math.max(min, Math.round(n * this.detail));
	}

	/**
	 * A sheet of nu by nv quads over fn(u, v), u and v in 0..1, closed around u. Normals come from the neighbours, so
	 * the surface is smooth however fn bends it; where a whole row of the grid is one point (a pole) the normal is
	 * the direction the surface closes in.
	 */
	grid(nu: number, nv: number, fn: (u: number, v: number) => Vec3, skin: Skin | ((p: Vec3, u: number, v: number) => Skin), o: { closed?: boolean; paint?: (p: Vec3, n: Vec3, u: number, v: number) => Vec3; inside?: Vec3 | ((v: number) => Vec3) } = {}) {
		const closed = o.closed ?? true;
		const cols = closed ? nu : nu + 1;
		const P: Vec3[][] = [];
		for (let j = 0; j <= nv; j++) {
			const row: Vec3[] = [];
			for (let i = 0; i < cols; i++) row.push(fn(i / nu, j / nv));
			P.push(row);
		}
		const at = (i: number, j: number) => P[clamp(j, 0, nv)][closed ? ((i % nu) + nu) % nu : clamp(i, 0, nu)];
		const centre = (j: number): Vec3 => {
			const c: Vec3 = [0, 0, 0];
			for (const p of P[j]) { c[0] += p[0] / cols; c[1] += p[1] / cols; c[2] += p[2] / cols; }
			return c;
		};
		const base = this.vertexCount;
		for (let j = 0; j <= nv; j++) {
			const cj = centre(j);
			const spread = Math.max(...P[j].map((p) => length(sub(p, cj))));
			for (let i = 0; i < cols; i++) {
				const p = P[j][i];
				let n: Vec3;
				if (closed && spread < 1e-5) n = normalize(sub(cj, centre(j === 0 ? 1 : nv - 1)));
				else {
					n = normalize(cross(sub(at(i + 1, j), at(i - 1, j)), sub(at(i, j + 1), at(i, j - 1))));
					const ref = o.inside ? sub(p, typeof o.inside === 'function' ? o.inside(j / nv) : o.inside) : closed ? sub(p, cj) : n;
					if (dot(n, ref) < 0) n = scale(n, -1);
				}
				const s = typeof skin === 'function' ? skin(p, i / nu, j / nv) : skin;
				this.vertex(p, n, s, o.paint ? o.paint(p, n, i / nu, j / nv) : this.color);
			}
		}
		for (let j = 0; j < nv; j++)
			for (let i = 0; i < nu; i++) {
				const a = base + j * cols + i, b = base + j * cols + (closed ? (i + 1) % nu : i + 1);
				const c = a + cols, d = b + cols;
				this.i.push(a, b, c, b, d, c);
			}
	}

	/**
	 * A smooth tube through rings (Catmull-Rom through their centres and sizes). `side` is the direction the first
	 * radius is measured in; `cap` closes an end to a point.
	 */
	loft(rings: Ring[], skin: Skin | ((p: Vec3, u: number, v: number) => Skin), o: { nu?: number; nv?: number; side?: Vec3; cap?: [boolean, boolean]; paint?: (p: Vec3, n: Vec3, u: number, v: number) => Vec3; shape?: (angle: number, v: number) => [number, number] } = {}) {
		const n = rings.length - 1;
		const nu = this.segs(o.nu ?? 14, 6), nv = this.segs(o.nv ?? n * 4, n);
		const side = o.side ?? [1, 0, 0];
		const cr = (a: number, b: number, c: number, d: number, t: number) =>
			0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t * t * t);
		const sample = (v: number): { c: Vec3; r: [number, number] } => {
			const x = clamp(v) * n, k = Math.min(n - 1, Math.floor(x)), t = x - k;
			const r0 = rings[Math.max(0, k - 1)], r1 = rings[k], r2 = rings[k + 1], r3 = rings[Math.min(n, k + 2)];
			return {
				c: [cr(r0[0][0], r1[0][0], r2[0][0], r3[0][0], t), cr(r0[0][1], r1[0][1], r2[0][1], r3[0][1], t), cr(r0[0][2], r1[0][2], r2[0][2], r3[0][2], t)],
				r: [Math.max(0, cr(r0[1], r1[1], r2[1], r3[1], t)), Math.max(0, cr(r0[2], r1[2], r2[2], r3[2], t))]
			};
		};
		const capA = o.cap?.[0] ?? false, capB = o.cap?.[1] ?? false;
		const rows = nv + (capA ? 1 : 0) + (capB ? 1 : 0);
		const frame = (v: number) => {
			const e = 0.5 / nv;
			const t = normalize(sub(sample(Math.min(1, v + e)).c, sample(Math.max(0, v - e)).c));
			const e1 = normalize(madd(side, t, -dot(side, t)));
			return { e1, e2: cross(t, e1) };
		};
		this.grid(nu, rows, (u, w) => {
			const j = Math.round(w * rows) - (capA ? 1 : 0);
			const pole = j < 0 || j > nv;
			const v = clamp(j / nv);
			const s = sample(v), f = frame(v);
			if (pole) return s.c;
			const a = u * TAU;
			const m = o.shape ? o.shape(a, v) : [1, 1];
			return add(s.c, add(scale(f.e1, Math.cos(a) * s.r[0] * m[0]), scale(f.e2, Math.sin(a) * s.r[1] * m[1])));
		}, skin, { paint: o.paint, inside: (w) => sample(clamp((Math.round(w * rows) - (capA ? 1 : 0)) / nv)).c });
	}

	/** An ellipsoid. */
	ball(c: Vec3, r: Vec3, skin: Skin, nu = 12, nv = 8) {
		nu = this.segs(nu, 6);
		nv = this.segs(nv, 4);
		this.grid(nu, nv, (u, v) => {
			const a = u * TAU, b = v * Math.PI;
			return [c[0] + r[0] * Math.sin(b) * Math.cos(a), c[1] + r[1] * Math.cos(b), c[2] + r[2] * Math.sin(b) * Math.sin(a)];
		}, skin, { inside: c });
	}

	/**
	 * A body carved from a field (shapes.ts sculpt): where lofted tubes can only be tubes, a field lets a shoulder
	 * run into a ribcage and a thigh into a flank, as flesh does. Every vertex asks `skin` which bones move it and
	 * `paint` what colour its coat is there; the occlusion of the folds (an armpit, behind an ear) darkens the coat.
	 * `cell` is the carving's fineness in metres at full detail.
	 */
	carve(field: Field, lo: Vec3, hi: Vec3, cell: number, skin: (p: Vec3) => Skin, paint?: (p: Vec3, n: Vec3) => Vec3, crisp = false) {
		const m = new MeshBuilder();
		sculpt(m, field, lo, hi, cell / Math.max(0.45, this.detail), 0, { cavity: 0.75, crisp });
		const S = MeshBuilder.STRIDE, base = this.vertexCount;
		for (let i = 0; i < m.vertexCount; i++) {
			const o = i * S, p: Vec3 = [m.data[o], m.data[o + 1], m.data[o + 2]], n: Vec3 = [m.data[o + 3], m.data[o + 4], m.data[o + 5]];
			const c = paint ? paint(p, n) : this.color, ao = 0.45 + 0.55 * m.data[o + 9];
			this.vertex(p, n, skin(p), [c[0] * ao, c[1] * ao, c[2] * ao]);
		}
		for (const i of m.index) this.i.push(base + i);
	}

	/** A flat-faced box given by its centre and three half axes. */
	box(c: Vec3, ax: Vec3, ay: Vec3, az: Vec3, skin: Skin) {
		const face = (o: Vec3, a: Vec3, b: Vec3) => {
			const n = normalize(o);
			const p = add(c, o);
			const q = [add(sub(p, a), scale(b, -1)), sub(add(p, a), b), add(add(p, a), b), add(sub(p, a), b)].map((x) => this.vertex(x, n, skin));
			this.i.push(q[0], q[1], q[2], q[0], q[2], q[3]);
		};
		face(ax, ay, az); face(scale(ax, -1), az, ay);
		face(ay, az, ax); face(scale(ay, -1), ax, az);
		face(az, ax, ay); face(scale(az, -1), ay, ax);
	}

	finish(): { vertices: Float32Array; indices: Uint32Array } {
		return { vertices: new Float32Array(this.v), indices: new Uint32Array(this.i) };
	}
}

/** A skin function for a limb: bone `a` before the joint at `at` along `axis`, bone `b` after it, blended over `soft`. */
export function joint(a: number, b: number, axis: 0 | 1 | 2, at: number, soft: number): (p: Vec3) => Skin {
	return (p) => [a, b, smoothstep(at - soft, at + soft, p[axis])];
}

// -- routes ------------------------------------------------------------------------------------------------------------

/**
 * A closed, smoothed walk on the ground (or the veranda). Besides position and heading by distance, a route knows the walker's step
 * phase by distance (one unit = a full cycle, left and right step): strides shorten towards the places where the
 * walker stops, and each stop sits at a phase where both feet are on the ground. Animations take the phase as their
 * clock, so a planted foot never slides: it stays at the place the phase gave it.
 */
export class Route {
	static readonly DS = 0.04;
	readonly x: Float32Array;
	readonly z: Float32Array;
	readonly yaw: Float32Array;
	readonly phase: Float32Array;
	readonly n: number;
	readonly length: number;
	/** Whole cycles in one lap. */
	readonly cycles: number;
	/** The phases (within a lap, ascending) at which the walker halts, and which stop each is. */
	readonly stops: { phase: number; index: number }[] = [];

	/**
	 * points: a closed polygon (x, z); stride: metres per cycle; stops: places (snapped to the route) where the walker
	 * halts; `rest` is the phase within half a cycle at which every foot is down.
	 */
	constructor(points: [number, number][], stride: number, stops: [number, number][] = [], o: { smooth?: number; rest?: number; short?: number; ramp?: number; every?: number } = {}) {
		let poly = points;
		for (let k = 0; k < (o.smooth ?? 3); k++) {
			const next: [number, number][] = [];
			for (let i = 0; i < poly.length; i++) {
				const a = poly[i], b = poly[(i + 1) % poly.length];
				next.push([mix(a[0], b[0], 0.25), mix(a[1], b[1], 0.25)], [mix(a[0], b[0], 0.75), mix(a[1], b[1], 0.75)]);
			}
			poly = next;
		}
		// Resample at equal distances.
		const cum = [0];
		for (let i = 0; i < poly.length; i++) {
			const a = poly[i], b = poly[(i + 1) % poly.length];
			cum.push(cum[i] + Math.hypot(b[0] - a[0], b[1] - a[1]));
		}
		const total = cum[poly.length];
		const n = Math.max(8, Math.round(total / Route.DS));
		this.n = n;
		this.length = total;
		this.x = new Float32Array(n + 1);
		this.z = new Float32Array(n + 1);
		this.yaw = new Float32Array(n + 1);
		this.phase = new Float32Array(n + 1);
		let seg = 0;
		for (let i = 0; i <= n; i++) {
			const s = (i % n) * (total / n);
			if (i % n === 0) seg = 0;
			while (seg < poly.length - 1 && cum[seg + 1] < s) seg++;
			const a = poly[seg], b = poly[(seg + 1) % poly.length];
			const t = (s - cum[seg]) / Math.max(1e-6, cum[seg + 1] - cum[seg]);
			this.x[i] = mix(a[0], b[0], t);
			this.z[i] = mix(a[1], b[1], t);
		}
		let previous = 0;
		for (let i = 0; i <= n; i++) {
			const a = (i - 1 + n) % n, b = (i + 1) % n;
			let yaw = Math.atan2(this.x[b] - this.x[a], this.z[b] - this.z[a]);
			if (i > 0) yaw += Math.round((previous - yaw) / TAU) * TAU;
			this.yaw[i] = previous = yaw;
		}
		// Stops: the nearest sample to each place.
		const ds = total / n;
		const stopAt = stops.map(([sx, sz]) => {
			let best = 0, bd = 1e9;
			for (let i = 0; i < n; i++) {
				const d = Math.hypot(this.x[i] - sx, this.z[i] - sz);
				if (d < bd) { bd = d; best = i; }
			}
			return best * ds;
		});
		// The phase: strides shorten within `ramp` metres of a stop.
		const short = o.short ?? 0.4, ramp = o.ramp ?? 1.6;
		const strideAt = (s: number) => {
			let d = 1e9;
			for (const p of stopAt) {
				const e = Math.abs(s - p);
				d = Math.min(d, e, total - e);
			}
			return stride * mix(short, 1, smoothstep(0, ramp, d));
		};
		this.phase[0] = 0;
		for (let i = 1; i <= n; i++) this.phase[i] = this.phase[i - 1] + ds / strideAt((i - 0.5) * ds);
		this.cycles = Math.max(1, Math.round(this.phase[n]));
		const k = this.cycles / this.phase[n];
		for (let i = 0; i <= n; i++) this.phase[i] *= k;
		const rest = o.rest ?? 0.06;
		stopAt.forEach((s, index) => {
			const p = this.phaseAt(s);
			this.stops.push({ phase: (((Math.round((p - rest) * 2) / 2 + rest) % this.cycles) + this.cycles) % this.cycles, index });
		});
		// Or a halt every few steps (o.every cycles): birds that stalk and peck.
		if (o.every) for (let p = rest; p < this.cycles - 1e-3; p += o.every) this.stops.push({ phase: p, index: this.stops.length });
		this.stops.sort((a, b) => a.phase - b.phase);
	}

	phaseAt(s: number): number {
		const ds = this.length / this.n;
		const lap = Math.floor(s / this.length), x = (s - lap * this.length) / ds;
		const i = Math.min(this.n - 1, Math.floor(x));
		return lap * this.cycles + mix(this.phase[i], this.phase[i + 1], x - i);
	}
	/** The distance walked at a phase (any number of laps). */
	distanceAt(phase: number): number {
		const lap = Math.floor(phase / this.cycles), p = phase - lap * this.cycles;
		let lo = 0, hi = this.n;
		while (hi - lo > 1) {
			const mid = (lo + hi) >> 1;
			if (this.phase[mid] <= p) lo = mid;
			else hi = mid;
		}
		const t = (p - this.phase[lo]) / Math.max(1e-9, this.phase[lo + 1] - this.phase[lo]);
		return lap * this.length + (lo + t) * (this.length / this.n);
	}
	at(s: number): { x: number; z: number; yaw: number } {
		const ds = this.length / this.n;
		const lap = Math.floor(s / this.length), x = (s - lap * this.length) / ds;
		const i = Math.min(this.n - 1, Math.floor(x)), t = x - i;
		return { x: mix(this.x[i], this.x[i + 1], t), z: mix(this.z[i], this.z[i + 1], t), yaw: mix(this.yaw[i], this.yaw[i + 1], t) + lap * (this.yaw[this.n] - this.yaw[0]) };
	}
	/** The stride (metres per cycle) around a phase. */
	strideAt(phase: number): number {
		return (this.distanceAt(phase + 0.25) - this.distanceAt(phase - 0.25)) * 2;
	}
}

/** An animal on a route: walks at a cadence, slows into each stop, waits there, walks on. */
export class Mover {
	phase: number;
	/** Seconds still to wait at the current stop (0 while walking). */
	wait = 0;
	/** Seconds spent at the current stop, and how long it lasts in all. */
	stopped = 0;
	stopLength = 0;
	/** Which stop (the route's index), and how many stops so far. */
	stop = -1;
	count = 0;
	/** 1 while walking, 0 while standing: eased, for blending the gait in and out. */
	gait = 1;
	/** A factor on the cadence (a startled deer hurries). */
	hurry = 1;
	#next = 0;
	#previous = -1e9;
	#target = 1e18;

	constructor(readonly route: Route, readonly cadence: number, start: number, readonly pause: (stop: number, count: number) => number) {
		this.phase = start * route.cycles;
		this.#aim();
	}
	#aim() {
		const r = this.route;
		if (!r.stops.length) return;
		const lap = Math.floor(this.phase / r.cycles), p = this.phase - lap * r.cycles;
		let k = r.stops.findIndex((s) => s.phase > p + 1e-4);
		let base = lap * r.cycles;
		if (k < 0) { k = 0; base += r.cycles; }
		this.#next = k;
		this.#target = base + r.stops[k].phase;
	}
	update(dt: number) {
		if (this.wait > 0) {
			this.wait -= dt;
			this.stopped += dt;
			this.gait = Math.max(0, this.gait - dt * 3);
			if (this.wait <= 0) { this.#previous = this.phase; this.#aim(); }
			return;
		}
		this.gait = Math.min(1, this.gait + dt * 3);
		const near = Math.min(this.phase - this.#previous, this.#target - this.phase);
		this.phase += this.cadence * this.hurry * dt * (0.3 + 0.7 * smoothstep(0, 0.7, near));
		if (this.phase >= this.#target) {
			this.phase = this.#target;
			this.stop = this.route.stops[this.#next].index;
			this.count++;
			this.stopLength = this.wait = this.pause(this.stop, this.count);
			this.stopped = 0;
			if (this.wait <= 0) { this.#previous = this.phase; this.#aim(); }
		}
	}
	/** Cuts the current halt short. */
	leave() {
		if (this.wait > 0.05) this.wait = 0.05;
	}
	get distance(): number {
		return this.route.distanceAt(this.phase);
	}
}

export interface Footfall {
	x: number;
	z: number;
	yaw: number;
	/** 0 on the ground, up to 1 at the top of the swing. */
	lift: number;
	/** Toes down (+) at push-off, up (-) before the heel lands. */
	pitch: number;
	/** 0..1 through the cycle; below `duty` the foot is on the ground. */
	u: number;
}

/**
 * Where a foot is at `phase`. It stands for `duty` of its cycle at the place the body passes over halfway through,
 * `lateral` metres to the left of the route and `ahead` metres along it, then swings to the next such place.
 */
export function footfall(route: Route, phase: number, offset: number, duty: number, lateral: number, ahead = 0): Footfall {
	const f = phase + offset, k = Math.floor(f), u = f - k;
	const plant = (j: number) => {
		const a = route.at(route.distanceAt(j + duty / 2 - offset) + ahead);
		return { x: a.x + Math.cos(a.yaw) * lateral, z: a.z - Math.sin(a.yaw) * lateral, yaw: a.yaw };
	};
	const a = plant(k);
	if (u < duty) {
		const s = u / duty;
		return { ...a, lift: 0, pitch: -0.22 * (1 - smoothstep(0, 0.14, s)) + 0.55 * smoothstep(0.68, 1, s), u };
	}
	const b = plant(k + 1), w = (u - duty) / (1 - duty);
	const e = w - Math.sin(TAU * w) / TAU;
	return {
		x: mix(a.x, b.x, e), z: mix(a.z, b.z, e), yaw: mix(a.yaw, b.yaw, e),
		lift: Math.pow(Math.sin(Math.PI * w), 0.85) * (1 - 0.25 * w),
		pitch: mix(0.55, -0.22, smoothstep(0.05, 0.75, w)), u
	};
}

// -- the ground under their feet ---------------------------------------------------------------------------------------

/** What a foot stands on at (x, z): the ground, the bridge's arched deck, or the house's veranda. */
export function floorAt(x: number, z: number): number {
	let h = groundHeight(x, z);
	const c = Math.cos(BRIDGE.yaw), s = Math.sin(BRIDGE.yaw);
	const dx = x - BRIDGE.x, dz = z - BRIDGE.z;
	const lx = c * dx - s * dz, lz = s * dx + c * dz;
	if (Math.abs(lz) < BRIDGE.width + 0.1 && Math.abs(lx) < BRIDGE.half + 0.8) {
		const deck = bridgeArch(clamp(lx / BRIDGE.half, -1, 1)) + 0.05;
		// (Off the ends the path's earth is banked up to the deck.)
		h = Math.max(h, mix(deck, h, smoothstep(BRIDGE.half - 0.1, BRIDGE.half + 0.8, Math.abs(lx))));
	}
	const [hx, hz] = worldToHouse(x, z);
	if (hx > HOUSE_DECK.x0 && hx < HOUSE_DECK.x1 && Math.abs(hz) < HOUSE_DECK.z) h = Math.max(h, HOUSE.floor);
	return h;
}

/** One instance of a skinned mesh: what wildlife.ts animates, uploads and draws. */
export interface Figure {
	name: string;
	/** Which way it faces (0 = +Z, turning towards +X). */
	yaw: number;
	pose: Pose;
	/** The instance's three colours. */
	a: Vec3;
	b: Vec3;
	c: Vec3;
	/** Which parts of the mesh it wears (bits). */
	mask: number;
	seed: number;
	/** 1 = there, 0 = gone to roost for the night. */
	present: number;
	/** Where it is and how much room it takes (for the walker's collisions and for culling). */
	x: number;
	z: number;
	radius: number;
	update(time: number, dt: number, night: number, player: Vec3 | null): void;
}
