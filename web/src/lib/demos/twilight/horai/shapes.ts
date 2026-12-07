// Shapes for what was built on the island (architecture.ts, hamlet.ts), on top of the MeshBuilder: nothing made by a carpenter or a
// mason has a knife-sharp edge or a twelve-sided "round" post, so these give boxes with eased edges, turned (lathe)
// profiles with smooth normals and creases only where the profile really turns, poles between two points, sections
// swept along a path (a lintel with bevelled edges, a round handrail) and free surfaces from a function (a tiled roof,
// a thatched one, tilled soil). All of them work inside the builder's current transform; `within` nests another.

import { MeshBuilder, audit, easeFolds, roundSides, v3, type Mat4 } from './mesh.ts';
import { TAU, fbm, noise2, rng, type Vec3 } from './world.ts';

// -- transforms ----------------------------------------------------------------------------------------------------------

/** a · b (b is applied first). */
export function compose(a: Mat4, b: Mat4): Mat4 {
	const out = new Float32Array(16);
	for (let c = 0; c < 4; c++)
		for (let r = 0; r < 4; r++)
			out[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
	return out;
}
export function rotation(axis: 'x' | 'y' | 'z', angle: number): Mat4 {
	const c = Math.cos(angle), s = Math.sin(angle);
	if (axis === 'x') return new Float32Array([1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1]);
	if (axis === 'y') return new Float32Array([c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]);
	return new Float32Array([c, s, 0, 0, -s, c, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}
export function translation(x: number, y: number, z: number): Mat4 {
	return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1]);
}
/** Runs `fn` with the transforms in `locals` (the first is the outermost) nested inside the builder's current one. */
export function within(b: MeshBuilder, locals: Mat4 | Mat4[], fn: () => void) {
	const saved = b.transform;
	for (const m of Array.isArray(locals) ? locals : [locals]) b.transform = compose(b.transform, m);
	fn();
	b.transform = saved;
}
/** A point through a transform. */
export function apply(m: Mat4, p: Vec3): Vec3 {
	return [m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12], m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13], m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]];
}

// -- a surface from a function --------------------------------------------------------------------------------------------

export interface SurfaceOptions {
	uv?: (u: number, v: number, p: Vec3) => [number, number];
	ao?: (u: number, v: number, p: Vec3) => number;
	/** The surface closes on itself in u (a ring): the seam's normals are shared. */
	closeU?: boolean;
	/** Normals point the other way (the default is ∂u × ∂v). */
	flip?: boolean;
	/** Parameter values instead of an even grid (lengths nu + 1 and nv + 1). */
	us?: number[];
	vs?: number[];
	/** Wears down the folds that are sharper than the grid can carry as a curve (mesh.ts easeFolds); the border stays. */
	ease?: boolean;
}

/**
 * A grid of (nu + 1) × (nv + 1) points p = f(u, v), u and v in 0..1, with smooth normals from the faces around each
 * point. Where f folds a row onto one point (a pole, a hip) the triangles vanish and do no harm.
 */
export function surface(b: MeshBuilder, nu: number, nv: number, f: (u: number, v: number) => Vec3, mat: number, o: SurfaceOptions = {}) {
	audit(b, 'surface', { nu, nv });
	const W = nu + 1, H = nv + 1;
	const P: Vec3[] = new Array(W * H), N: Vec3[] = new Array(W * H);
	const U = o.us ?? Array.from({ length: W }, (_, i) => i / nu), V = o.vs ?? Array.from({ length: H }, (_, j) => j / nv);
	for (let j = 0; j < H; j++)
		for (let i = 0; i < W; i++) {
			P[j * W + i] = f(U[i], V[j]);
			N[j * W + i] = [0, 0, 0];
		}
	const tris: number[] = [];
	for (let j = 0; j < nv; j++)
		for (let i = 0; i < nu; i++) {
			const a = j * W + i, c = a + W;
			tris.push(a, a + 1, c, a + 1, c + 1, c);
		}
	if (o.ease) {
		// (Eased as one welded skin: a closed ring's last column is its first; the faces wound so that out is out.)
		const flat = new Float32Array(P.length * 3);
		P.forEach((p, k) => flat.set(p, k * 3));
		const weld = (k: number) => (o.closeU && k % W === nu ? k - nu : k), welded: number[] = [];
		for (let t = 0; t < tris.length; t += 3) welded.push(weld(tris[t]), weld(tris[t + (o.flip ? 2 : 1)]), weld(tris[t + (o.flip ? 1 : 2)]));
		easeFolds(flat, welded);
		for (let j = 1; j < nv; j++)
			for (let i = o.closeU ? 0 : 1; i < (o.closeU ? W : nu); i++) {
				const k = j * W + i, from = weld(k) * 3;
				P[k] = [flat[from], flat[from + 1], flat[from + 2]];
			}
	}
	for (let t = 0; t < tris.length; t += 3) {
		const [a, c, d] = [tris[t], tris[t + 1], tris[t + 2]];
		const n = v3.cross(v3.sub(P[c], P[a]), v3.sub(P[d], P[a]));
		for (const k of [a, c, d]) N[k] = v3.add(N[k], n);
	}
	// Points that fall on one another (a row folded onto a pole, columns clamped onto an edge) share one normal.
	{
		const at = new Map<string, number[]>();
		for (let k = 0; k < P.length; k++) {
			const key = `${Math.round(P[k][0] * 5000)},${Math.round(P[k][1] * 5000)},${Math.round(P[k][2] * 5000)}`;
			const list = at.get(key);
			if (list) list.push(k);
			else at.set(key, [k]);
		}
		for (const list of at.values()) {
			if (list.length < 2) continue;
			let sum: Vec3 = [0, 0, 0];
			for (const k of list) sum = v3.add(sum, N[k]);
			for (const k of list) N[k] = sum;
		}
	}
	if (o.closeU)
		for (let j = 0; j < H; j++) {
			const s = v3.add(N[j * W], N[j * W + nu]);
			N[j * W] = s;
			N[j * W + nu] = s;
		}
	const sign = o.flip ? -1 : 1;
	const base = b.vertexCount;
	for (let j = 0; j < H; j++)
		for (let i = 0; i < W; i++) {
			const p = P[j * W + i];
			const uv = o.uv ? o.uv(U[i], V[j], p) : [U[i], V[j]];
			b.vertex(p, v3.scale(v3.norm(N[j * W + i]), sign), uv[0], uv[1], mat, o.ao ? o.ao(U[i], V[j], p) : 1);
		}
	for (let t = 0; t < tris.length; t += 3) {
		if (o.flip) b.index.push(base + tris[t], base + tris[t + 2], base + tris[t + 1]);
		else b.index.push(base + tris[t], base + tris[t + 1], base + tris[t + 2]);
	}
}

// -- a box with eased edges -----------------------------------------------------------------------------------------------

/**
 * A box of half sizes (hx, hy, hz) around c whose edges are eased by `r`: every face is a 3 × 3 patch whose rim
 * turns towards the neighbouring faces, and the normals across the rim are shared, so light rolls over the edge as
 * it does over planed timber or dressed stone. uv as MeshBuilder.box (metres, u along the longer side). `aoBottom`
 * darkens the lower vertices, `ao` all of them (things indoors).
 */
export function rbox(b: MeshBuilder, c: Vec3, hx: number, hy: number, hz: number, mat: number, r = 0.012, aoBottom = 1, skip = '', ao = 1) {
	const h = [hx, hy, hz];
	r = Math.min(r, hx * 0.98, hy * 0.98, hz * 0.98);
	audit(b, 'rbox', { bevel: r, thin: Math.min(hx, hy, hz), size: Math.max(hx, hy, hz) });
	const off = ((c[0] * 0.37 + c[1] * 0.61 + c[2] * 0.83) % 5 + 5) % 5;
	const faces: [number, number, number, number, string][] = [
		[0, 1, 1, 2, 'x+'], [0, -1, 2, 1, 'x-'], [1, 1, 2, 0, 'y+'], [1, -1, 0, 2, 'y-'], [2, 1, 0, 1, 'z+'], [2, -1, 1, 0, 'z-']
	];
	for (const [axis, sign, t1, t2, name] of faces) {
		if (skip.includes(name)) continue;
		const base = b.vertexCount;
		const along = h[t1] >= h[t2];
		// (A wide rounding is turned in several steps, each the same angle: a narrow one in one.)
		const K = r > 0.1 ? 4 : r > 0.03 ? 2 : 1, G = 2 * K + 2;
		const steps = (hh: number) => {
			const rim = Array.from({ length: K }, (_, m) => r * (1 - Math.tan((Math.PI / 4) * ((K - m) / K))));
			return [...rim.map((d) => -hh + d), -hh + r, hh - r, ...rim.reverse().map((d) => hh - d)];
		};
		const s1 = steps(h[t1]), s2 = steps(h[t2]);
		for (let j = 0; j < G; j++)
			for (let i = 0; i < G; i++) {
				const cube: Vec3 = [0, 0, 0], inner: Vec3 = [0, 0, 0];
				cube[axis] = sign * h[axis];
				cube[t1] = s1[i];
				cube[t2] = s2[j];
				inner[axis] = sign * (h[axis] - r);
				inner[t1] = Math.max(-(h[t1] - r), Math.min(h[t1] - r, s1[i]));
				inner[t2] = Math.max(-(h[t2] - r), Math.min(h[t2] - r, s2[j]));
				const n = v3.norm(v3.sub(cube, inner));
				const p = v3.add(c, v3.add(inner, v3.scale(n, r)));
				const uv = along ? [s1[i] + off, s2[j] + off * 0.3] : [s2[j] + off, s1[i] + off * 0.3];
				b.vertex(p, n, uv[0], uv[1], mat, (p[1] < c[1] ? aoBottom : 1) * ao);
			}
		for (let j = 0; j < G - 1; j++)
			for (let i = 0; i < G - 1; i++) {
				const a = base + j * G + i;
				b.index.push(a, a + 1, a + G + 1, a, a + G + 1, a + G);
			}
	}
}

/**
 * A lathe profile drawn with few points has corners where a curve was meant. Every corner that will not be kept as an
 * arris (it turns by less than `sharp`, a cosine) and is still plainly a corner (more than a sixth of a right angle)
 * is cut, twice: the point replaced by two, a quarter of the way to its neighbours.
 */
function roundProfile(profile: [number, number][], sharp: number): [number, number][] {
	let out = profile;
	for (let pass = 0; pass < 2; pass++) {
		const next: [number, number][] = [out[0]];
		for (let i = 1; i < out.length - 1; i++) {
			const [a, p, c] = [out[i - 1], out[i], out[i + 1]];
			const l0 = Math.hypot(p[0] - a[0], p[1] - a[1]) || 1, l1 = Math.hypot(c[0] - p[0], c[1] - p[1]) || 1;
			const cos = ((p[0] - a[0]) * (c[0] - p[0]) + (p[1] - a[1]) * (c[1] - p[1])) / (l0 * l1);
			if (cos < sharp || cos > 0.966) next.push(p);
			else next.push([p[0] * 0.75 + a[0] * 0.25, p[1] * 0.75 + a[1] * 0.25], [p[0] * 0.75 + c[0] * 0.25, p[1] * 0.75 + c[1] * 0.25]);
		}
		next.push(out[out.length - 1]);
		out = next;
	}
	return out;
}

// -- turned on a lathe ----------------------------------------------------------------------------------------------------

export interface TurnedOptions {
	/** Corners of the profile sharper than this (cosine of the angle between the two normals) stay creased. */
	crease?: number;
	ao?: (y: number) => number;
	/** Stretch across x and z (an oval). */
	sx?: number;
	sz?: number;
	/** u runs up the profile instead of around (the grain of turned wood). */
	grainUp?: boolean;
	/** Only a part of the turn (radians), for half-round things. */
	from?: number;
	to?: number;
}

/**
 * A surface of revolution around the Y axis through c. The profile is a list of [radius, y] going up the outside;
 * normals are smooth along the profile except at its real corners.
 */
export function turned(b: MeshBuilder, c: Vec3, profile: [number, number][], segs: number, mat: number, o: TurnedOptions = {}) {
	segs = roundSides(segs, Math.max(...profile.map((p) => p[0])) * Math.max(o.sx ?? 1, o.sz ?? 1));
	audit(b, 'turned', { segs, radius: Math.max(...profile.map((p) => p[0])) * Math.max(o.sx ?? 1, o.sz ?? 1), part: (o.to ?? TAU) - (o.from ?? 0) < TAU - 0.01 });
	// (A corner of the profile under 55 degrees is a curve drawn with few points, not an arris: it is smoothed whatever was asked.)
	const crease = Math.min(o.crease ?? 0.57, 0.57);
	profile = roundProfile(profile, crease);
	const segN: [number, number][] = [];
	for (let i = 0; i < profile.length - 1; i++) {
		const dr = profile[i + 1][0] - profile[i][0], dy = profile[i + 1][1] - profile[i][1];
		const l = Math.hypot(dr, dy) || 1;
		segN.push([dy / l, -dr / l]);
	}
	const a0 = o.from ?? 0, a1 = o.to ?? TAU;
	let length = 0;
	// For each segment: the ring at its start and the ring at its end, with the normals they carry.
	for (let i = 0; i < profile.length - 1; i++) {
		const ends = [i, i + 1].map((k) => {
			const mine = segN[i];
			const other = k === i ? segN[i - 1] : segN[i + 1];
			if (!other || mine[0] * other[0] + mine[1] * other[1] < crease) return mine;
			const l = Math.hypot(mine[0] + other[0], mine[1] + other[1]) || 1;
			return [(mine[0] + other[0]) / l, (mine[1] + other[1]) / l] as [number, number];
		});
		const l = Math.hypot(profile[i + 1][0] - profile[i][0], profile[i + 1][1] - profile[i][1]);
		const base = b.vertexCount;
		for (let e = 0; e < 2; e++) {
			const [r, y] = profile[i + e], [nr, ny] = ends[e];
			for (let j = 0; j <= segs; j++) {
				const a = a0 + (j / segs) * (a1 - a0), ca = Math.cos(a), sa = Math.sin(a);
				const sx = o.sx ?? 1, sz = o.sz ?? 1;
				const n = v3.norm([ca * nr / sx, ny, sa * nr / sz]);
				const around = a * Math.max(profile[i][0], profile[i + 1][0], 0.02), up = length + e * l;
				b.vertex([c[0] + ca * r * sx, c[1] + y, c[2] + sa * r * sz], n, o.grainUp ? up : around, o.grainUp ? around : up, mat, o.ao?.(y) ?? 1);
			}
		}
		length += l;
		for (let j = 0; j < segs; j++) {
			const p = base + j, q = base + segs + 1 + j;
			if (profile[i][0] > 1e-5) b.index.push(p, q, p + 1);
			if (profile[i + 1][0] > 1e-5) b.index.push(p + 1, q, q + 1);
		}
	}
}

/** How far out a polygon of `sides` flats reaches in direction a, 1 at its corners; `ease` rounds the corners (0 sharp, 1 nearly a circle). */
export function polygonRadius(a: number, sides: number, ease = 0.25): number {
	// The largest of the distances to the sides' lines, taken as a p-norm: the smaller p, the rounder the corners.
	const p = 3 + 30 * (1 - ease) * (1 - ease);
	let sum = 0;
	for (let k = 0; k < sides; k++) sum += Math.pow(Math.max(0, Math.cos(a - ((k + 0.5) / sides) * TAU)), p);
	return Math.cos(Math.PI / sides) / Math.pow(sum, 1 / p);
}

/**
 * As `turned`, on a polygonal plan with eased corners instead of a circle: a stone lantern's hexagonal base, platform
 * and cap, a post's octagonal plinth. The profile's radii are those of the corners. Smooth along the profile except at
 * its real corners, smooth around (the eased corners catch the light as dressed stone does).
 */
export function turnedPoly(b: MeshBuilder, c: Vec3, profile: [number, number][], sides: number, mat: number, o: { ease?: number; per?: number; crease?: number; turn?: number; ao?: (y: number) => number } = {}) {
	const crease = Math.min(o.crease ?? 0.57, 0.57), nu = sides * (o.per ?? 8);
	profile = roundProfile(profile, crease);
	audit(b, 'turnedPoly', { segs: nu, radius: Math.max(...profile.map((p) => p[0])) });
	const dir = (i: number): [number, number] => {
		const dr = profile[i + 1][0] - profile[i][0], dy = profile[i + 1][1] - profile[i][1], l = Math.hypot(dr, dy) || 1;
		return [dr / l, dy / l];
	};
	// Runs of the profile between its creases, each a smooth surface of its own.
	let start = 0;
	for (let i = 1; i < profile.length; i++) {
		const last = i === profile.length - 1;
		if (!last) {
			const d0 = dir(i - 1), d1 = dir(i);
			if (d0[0] * d1[0] + d0[1] * d1[1] >= crease) continue;
		}
		const run = profile.slice(start, i + 1), n = run.length - 1;
		surface(b, nu, n, (u, v) => {
			const k = Math.min(n, Math.round(v * n)), a = u * TAU + (o.turn ?? 0), r = run[k][0] * polygonRadius(a - (o.turn ?? 0), sides, o.ease);
			return [c[0] + Math.cos(a) * r, c[1] + run[k][1], c[2] + Math.sin(a) * r];
		}, mat, { closeU: true, flip: true, uv: (u, _v, p) => [u * TAU * Math.max(run[0][0], run[n][0], 0.05), p[1]], ao: o.ao ? (_u, _v, p) => o.ao!(p[1] - c[1]) : undefined });
		start = i;
	}
}

// -- poles ----------------------------------------------------------------------------------------------------------------

export interface PoleOptions {
	/** Close the ends (default both). */
	caps?: boolean;
	/** Occlusion at the first end (a post standing on the ground). */
	ao0?: number;
	/** The material of the end grain. */
	capMat?: number;
}

/** A round pole from a to c (radius r0 at a, r1 at c), `segs` sides, the grain (u) along it. */
export function pole(b: MeshBuilder, a: Vec3, c: Vec3, r0: number, r1: number, segs: number, mat: number, o: PoleOptions = {}) {
	segs = roundSides(segs, Math.max(r0, r1));
	audit(b, 'pole', { segs, radius: Math.max(r0, r1) });
	const axis = v3.sub(c, a), length = v3.len(axis);
	const t = v3.scale(axis, 1 / (length || 1));
	const side = v3.norm(Math.abs(t[1]) < 0.95 ? v3.cross(t, [0, 1, 0]) : v3.cross(t, [1, 0, 0]));
	const up = v3.cross(t, side);
	const off = ((a[0] * 3.1 + a[2] * 1.7 + a[1]) % 7 + 7) % 7;
	const base = b.vertexCount;
	const dirs: Vec3[] = [];
	for (let j = 0; j <= segs; j++) {
		const ang = (j / segs) * TAU;
		dirs.push(v3.add(v3.scale(side, Math.cos(ang)), v3.scale(up, Math.sin(ang))));
	}
	for (let e = 0; e < 2; e++)
		for (let j = 0; j <= segs; j++) {
			const r = e ? r1 : r0;
			b.vertex(v3.add(e ? c : a, v3.scale(dirs[j], r)), dirs[j], off + e * length, (j / segs) * TAU * Math.max(r0, r1), mat, e === 0 ? (o.ao0 ?? 1) : 1);
		}
	for (let j = 0; j < segs; j++) b.index.push(base + j, base + segs + 1 + j, base + j + 1, base + j + 1, base + segs + 1 + j, base + segs + 2 + j);
	if (o.caps === false) return;
	for (let e = 0; e < 2; e++) {
		const r = e ? r1 : r0, n = e ? t : v3.scale(t, -1), centre = e ? c : a;
		if (r < 1e-4) continue;
		const cap = o.capMat ?? mat;
		const first = b.vertexCount;
		b.vertex(centre, n, 0, 0, cap, e === 0 ? (o.ao0 ?? 1) : 1);
		for (let j = 0; j <= segs; j++) b.vertex(v3.add(centre, v3.scale(dirs[j], r)), n, Math.cos((j / segs) * TAU) * r, Math.sin((j / segs) * TAU) * r, cap, e === 0 ? (o.ao0 ?? 1) : 1);
		for (let j = 0; j < segs; j++) b.index.push(first, first + 1 + j, first + 2 + j);
	}
}

// -- sections swept along a path ------------------------------------------------------------------------------------------

/** A closed outline in (across, up) with the normal at each point. */
export interface Section {
	pts: [number, number][];
	nrm: [number, number][];
}

/** A rectangle of half sizes (hw, hh) whose corners are rounded by r (k steps each). */
export function roundRect(hw: number, hh: number, r: number, k = 3): Section {
	const pts: [number, number][] = [], nrm: [number, number][] = [];
	r = Math.min(r, hw, hh);
	const corners: [number, number, number][] = [[1, 1, 0], [-1, 1, 0.25], [-1, -1, 0.5], [1, -1, 0.75]];
	for (const [sx, sy, start] of corners)
		for (let i = 0; i <= k; i++) {
			const a = (start + (i / k) * 0.25) * TAU;
			pts.push([sx * (hw - r) + Math.cos(a) * r, sy * (hh - r) + Math.sin(a) * r]);
			nrm.push([Math.cos(a), Math.sin(a)]);
		}
	return { pts, nrm };
}
export function roundSection(r: number, n: number, squash = 1): Section {
	n = roundSides(n, r);
	const pts: [number, number][] = [], nrm: [number, number][] = [];
	for (let i = 0; i < n; i++) {
		const a = (i / n) * TAU;
		pts.push([Math.cos(a) * r, Math.sin(a) * r * squash]);
		const l = Math.hypot(Math.cos(a) * squash, Math.sin(a));
		nrm.push([(Math.cos(a) * squash) / l, Math.sin(a) / l]);
	}
	return { pts, nrm };
}

export interface SweepOptions {
	/** The direction "across" the section (made square to the path at every point); default +Z. */
	side?: Vec3;
	/** The section's scale at each point of the path: [across, up]. */
	scale?: (i: number) => [number, number];
	caps?: boolean;
	ao?: (i: number) => number;
	/** u around the section and v along the path (bark, rope) instead of the grain along the path. */
	around?: boolean;
}

/** Sweeps a section along a path: a curved lintel, a handrail, a ridge of tiles. */
export function sweep(b: MeshBuilder, path: Vec3[], sec: Section, mat: number, o: SweepOptions = {}) {
	const n = sec.pts.length, base = b.vertexCount;
	audit(b, 'sweep', { segs: n, radius: Math.max(...sec.pts.map((p) => Math.hypot(p[0], p[1]))) });
	const perimeter: number[] = [0];
	for (let k = 1; k <= n; k++) perimeter.push(perimeter[k - 1] + Math.hypot(sec.pts[k % n][0] - sec.pts[k - 1][0], sec.pts[k % n][1] - sec.pts[k - 1][1]));
	let length = 0;
	const frames: { s: Vec3; up: Vec3; t: Vec3 }[] = [];
	for (let i = 0; i < path.length; i++) {
		const t = v3.norm(v3.sub(path[Math.min(i + 1, path.length - 1)], path[Math.max(i - 1, 0)]));
		let s = o.side ?? ([0, 0, 1] as Vec3);
		s = v3.norm(v3.sub(s, v3.scale(t, v3.dot(s, t))));
		let up = v3.cross(s, t);
		// (Up is up where the path starts; after that it follows the frame before it. A path that turns over, a ring
		// standing on edge, keeps its section the same way round instead of flipping it where `up` passes the horizon.)
		if (i === 0 ? up[1] < -1e-6 : v3.dot(up, frames[i - 1].up) < 0) up = v3.scale(up, -1);
		frames.push({ s, up, t });
		if (i > 0) length += v3.len(v3.sub(path[i], path[i - 1]));
		const [ks, ku] = o.scale?.(i) ?? [1, 1];
		for (let k = 0; k <= n; k++) {
			const [x, y] = sec.pts[k % n], [nx, ny] = sec.nrm[k % n];
			const p = v3.add(path[i], v3.add(v3.scale(s, x * ks), v3.scale(up, y * ku)));
			const nn = v3.norm(v3.add(v3.scale(s, nx), v3.scale(up, ny)));
			b.vertex(p, nn, o.around ? perimeter[k] : length, o.around ? length : perimeter[k], mat, o.ao?.(i) ?? 1);
		}
	}
	for (let i = 0; i < path.length - 1; i++)
		for (let k = 0; k < n; k++) {
			const a = base + i * (n + 1) + k, c = a + n + 1;
			b.index.push(a, c, a + 1, a + 1, c, c + 1);
		}
	if (o.caps === false) return;
	for (const [i, sign] of [[0, -1], [path.length - 1, 1]] as [number, number][]) {
		const { s, up, t } = frames[i];
		const [ks, ku] = o.scale?.(i) ?? [1, 1];
		const first = b.vertexCount;
		b.vertex(path[i], v3.scale(t, sign), 0, 0, mat, o.ao?.(i) ?? 1);
		for (let k = 0; k <= n; k++) {
			const [x, y] = sec.pts[k % n];
			b.vertex(v3.add(path[i], v3.add(v3.scale(s, x * ks), v3.scale(up, y * ku))), v3.scale(t, sign), x * ks, y * ku, mat, o.ao?.(i) ?? 1);
		}
		for (let k = 0; k < n; k++) b.index.push(first, first + 1 + k, first + 2 + k);
	}
}

/**
 * A half-round eaves gutter along `path`: a trough of sheet metal open to the sky (an outer and an inner half circle,
 * a rolled bead along its front lip), closed at both ends, hung every `spacing` metres on a strap across its top and
 * a bracket back to the fascia. `out` points away from the wall, level.
 */
export function gutter(b: MeshBuilder, path: Vec3[], out: Vec3, mat: number, r = 0.06, spacing = 0.75) {
	const pts: [number, number][] = [], nrm: [number, number][] = [], N = 10, t = 0.004;
	for (let i = 0; i <= N; i++) { const a = Math.PI * (1 + i / N); pts.push([Math.cos(a) * r, Math.sin(a) * r]); nrm.push([Math.cos(a), Math.sin(a)]); }
	// The bead: the front lip rolled outwards and down.
	for (let i = 1; i <= 4; i++) { const a = Math.PI * (i / 4); pts.push([r + 0.008 - Math.cos(a) * 0.008, 0.008 * Math.sin(a) * 0.8]); nrm.push([-Math.cos(a), Math.sin(a)]); }
	for (let i = 0; i <= N; i++) { const a = Math.PI * (2 - i / N); pts.push([Math.cos(a) * (r - t), Math.sin(a) * (r - t)]); nrm.push([-Math.cos(a), -Math.sin(a)]); }
	sweep(b, path, { pts, nrm }, mat, { side: out });
	let run = 0, next = spacing * 0.3;
	for (let i = 1; i < path.length; i++) {
		const a = path[i - 1], c = path[i], l = v3.len(v3.sub(c, a));
		while (next <= run + l) {
			const p = v3.lerp(a, c, (next - run) / (l || 1));
			// The strap over the top, and the bracket's arm under the trough back to the wall.
			const strap: Vec3[] = [v3.add(p, v3.scale(out, -r - 0.02)), v3.add(p, v3.scale(out, r + 0.006))].map((q) => [q[0], q[1] + 0.006, q[2]] as Vec3);
			sweep(b, strap, roundRect(0.011, 0.002, 0.001, 1), mat, { side: v3.norm(v3.sub(c, a)) });
			const arm: Vec3[] = Array.from({ length: 7 }, (_, k) => { const ang = Math.PI * (1 + (k / 6) * 0.62); return v3.add(p, [out[0] * Math.cos(ang) * (r + 0.004), Math.sin(ang) * (r + 0.004), out[2] * Math.cos(ang) * (r + 0.004)]) as Vec3; });
			sweep(b, [v3.add(p, [-out[0] * (r + 0.02), -0.03, -out[2] * (r + 0.02)]), ...arm], roundRect(0.009, 0.003, 0.001, 1), mat, { side: v3.norm(v3.sub(c, a)) });
			next += spacing;
		}
		run += l;
	}
}

/** Points along a curve y = f(x) from x0 to x1, in the plane z = z. */
export function curve(x0: number, x1: number, n: number, f: (x: number) => number, z = 0): Vec3[] {
	return Array.from({ length: n + 1 }, (_, i) => {
		const x = x0 + ((x1 - x0) * i) / n;
		return [x, f(x), z] as Vec3;
	});
}

/** A rope or a vine through points: a thin tube, smooth. */
export function rope(b: MeshBuilder, path: Vec3[], r: number, mat: number, segs = 6) {
	b.tube(path, path.map(() => r), segs, mat, { capEnd: true });
}

/**
 * Several materials come in variants (cloth colours, the indoor face of shoji paper...): props.frag reads the variant
 * from the hundreds of uv.y. This marks every vertex added since `from` (a b.vertexCount taken before).
 */
export function tag(b: MeshBuilder, from: number, variant: number) {
	for (let i = from; i < b.vertexCount; i++) {
		const o = i * MeshBuilder.STRIDE + 7;
		b.data[o] = variant * 100 + 50 + Math.max(-49, Math.min(49, b.data[o]));
	}
}

// -- carved from a field ---------------------------------------------------------------------------------------------------

/**
 * What a carver or a river does cannot be said in boxes and lathes: a seated lion's haunch runs into its flank, a
 * boulder has no edges at all. Such things are described here as a field, the distance to their surface (negative
 * inside), put together from simple solids that melt into one another (`blend`), and `sculpt` finds the surface.
 */
export type Field = (x: number, y: number, z: number) => number;

/** Distances to simple solids, and ways to join them. All take plain numbers: they run a few million times. */
export const sdf = {
	/** An ellipsoid of radii (rx, ry, rz) around c (a close bound, exact for a sphere). */
	ball(x: number, y: number, z: number, cx: number, cy: number, cz: number, rx: number, ry: number, rz: number): number {
		const px = x - cx, py = y - cy, pz = z - cz;
		const k0 = Math.hypot(px / rx, py / ry, pz / rz), k1 = Math.hypot(px / (rx * rx), py / (ry * ry), pz / (rz * rz));
		// (Inside, nothing is further from the surface than the shortest radius: without the clamp a thin ellipsoid claims more.)
		return k1 < 1e-9 ? -Math.min(rx, ry, rz) : Math.max((k0 * (k0 - 1)) / k1, -Math.min(rx, ry, rz));
	},
	/** A limb from a to b, of radius ra at a and rb at b. */
	limb(x: number, y: number, z: number, ax: number, ay: number, az: number, bx: number, by: number, bz: number, ra: number, rb: number): number {
		const ex = bx - ax, ey = by - ay, ez = bz - az, px = x - ax, py = y - ay, pz = z - az;
		const t = Math.max(0, Math.min(1, (px * ex + py * ey + pz * ez) / (ex * ex + ey * ey + ez * ez)));
		return Math.hypot(px - ex * t, py - ey * t, pz - ez * t) - (ra + (rb - ra) * t);
	},
	/** A box of half sizes h around c with its edges rounded by r. */
	box(x: number, y: number, z: number, cx: number, cy: number, cz: number, hx: number, hy: number, hz: number, r: number): number {
		const qx = Math.abs(x - cx) - hx + r, qy = Math.abs(y - cy) - hy + r, qz = Math.abs(z - cz) - hz + r;
		return Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0)) + Math.min(Math.max(qx, qy, qz), 0) - r;
	},
	/** A ring of radius R in the plane through c whose normal is the Y axis, r thick. */
	ring(x: number, y: number, z: number, cx: number, cy: number, cz: number, R: number, r: number): number {
		return Math.hypot(Math.hypot(x - cx, z - cz) - R, y - cy) - r;
	},
	/** Two solids melted together over a width k (0: a plain union). */
	blend(a: number, b: number, k: number): number {
		if (k <= 0) return Math.min(a, b);
		const h = Math.max(k - Math.abs(a - b), 0) / k;
		return Math.min(a, b) - h * h * k * 0.25;
	},
	/** a with b cut out of it, the cut's edge eased over k. */
	carve(a: number, b: number, k: number): number {
		const h = Math.max(k - Math.abs(a + b), 0) / (k || 1);
		return Math.max(a, -b) + (k > 0 ? h * h * k * 0.25 : 0);
	}
};

export interface SculptOptions {
	/** Occlusion in the hollows is baked into the vertices (the material lets dirt and moss gather there); 0 turns it off. */
	cavity?: number;
	/** Normals from the field itself rather than from its samples: for carving finer than a couple of cells. */
	crisp?: boolean;
	/** Metres of uv per metre (the uv are the position's x + z and y: enough for materials that paint by world position). */
	uv?: number;
}

/**
 * The surface of `field` inside the box lo..hi as a smooth mesh, sampled every `cell` metres (surface nets: one
 * vertex in every cell the surface passes through, placed at the mean of where it crosses the cell's edges, so that
 * curved forms come out round and nothing is stair-stepped). Normals are the field's gradient. Only the neighbourhood
 * of the surface is ever sampled: blocks of cells whose middle is far from it are skipped whole, and the normals and
 * the occlusion are read from the samples already taken.
 */
export function sculpt(b: MeshBuilder, field: Field, lo: Vec3, hi: Vec3, cell: number, mat: number, o: SculptOptions = {}) {
	audit(b, 'sculpt', { cell });
	const nx = Math.ceil((hi[0] - lo[0]) / cell) + 1, ny = Math.ceil((hi[1] - lo[1]) / cell) + 1, nz = Math.ceil((hi[2] - lo[2]) / cell) + 1;
	const values = new Float32Array(nx * ny * nz).fill(NaN);
	const at = (i: number, j: number, k: number) => (k * ny + j) * nx + i;
	// Blocks of 2 x 2 x 2 cells. One whose middle is further from the surface than its own half diagonal (and a little:
	// a field built from blends and bumps is not an exact distance) is left alone at first; then every block next to
	// a cell the surface does pass through is taken in after all, until the surface is closed.
	const B = 2, reach = (B * 0.87 + 0.6) * cell * 1.2;
	const bx = Math.ceil((nx - 1) / B), by = Math.ceil((ny - 1) / B), bz = Math.ceil((nz - 1) / B);
	const taken = new Uint8Array(bx * by * bz);
	const cells: number[] = [];
	const take = (ci: number, cj: number, ck: number) => {
		if (ci < 0 || cj < 0 || ck < 0 || ci >= bx || cj >= by || ck >= bz || taken[(ck * by + cj) * bx + ci]) return;
		taken[(ck * by + cj) * bx + ci] = 1;
		const bi = ci * B, bj = cj * B, bk = ck * B, i1 = Math.min(bi + B, nx - 1), j1 = Math.min(bj + B, ny - 1), k1 = Math.min(bk + B, nz - 1);
		for (let k = bk; k <= k1; k++)
			for (let j = bj; j <= j1; j++)
				for (let i = bi; i <= i1; i++) {
					const q = at(i, j, k);
					if (Number.isNaN(values[q])) values[q] = field(lo[0] + i * cell, lo[1] + j * cell, lo[2] + k * cell);
					if (i < i1 && j < j1 && k < k1) cells.push(q);
				}
	};
	for (let ck = 0; ck < bz; ck++)
		for (let cj = 0; cj < by; cj++)
			for (let ci = 0; ci < bx; ci++) {
				const h = (B / 2) * cell;
				if (Math.abs(field(lo[0] + ci * B * cell + h, lo[1] + cj * B * cell + h, lo[2] + ck * B * cell + h)) <= reach) take(ci, cj, ck);
			}
	const crossed = (q: number) => {
		const s = values[q] < 0;
		return (values[q + 1] < 0) !== s || (values[q + nx] < 0) !== s || (values[q + nx + 1] < 0) !== s || (values[q + nx * ny] < 0) !== s || (values[q + nx * ny + 1] < 0) !== s
			|| (values[q + nx * ny + nx] < 0) !== s || (values[q + nx * ny + nx + 1] < 0) !== s;
	};
	for (let n = 0; n < cells.length; n++) {
		const q = cells[n];
		if (!crossed(q)) continue;
		const i = q % nx, j = Math.floor(q / nx) % ny, k = Math.floor(q / (nx * ny));
		for (let dk = -1; dk <= 1; dk++) for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) take(Math.floor((i + di) / B), Math.floor((j + dj) / B), Math.floor((k + dk) / B));
	}
	// The field anywhere, from the samples already taken (between them it is as good as linear); only where none were
	// taken is it asked again.
	const sample = (x: number, y: number, z: number): number => {
		const fx = (x - lo[0]) / cell, fy = (y - lo[1]) / cell, fz = (z - lo[2]) / cell;
		const i = Math.floor(fx), j = Math.floor(fy), k = Math.floor(fz);
		if (i < 0 || j < 0 || k < 0 || i >= nx - 1 || j >= ny - 1 || k >= nz - 1) return field(x, y, z);
		const q = at(i, j, k), u = fx - i, v = fy - j, w = fz - k;
		const a = values[q] * (1 - u) + values[q + 1] * u, c = values[q + nx] * (1 - u) + values[q + nx + 1] * u;
		const d = values[q + nx * ny] * (1 - u) + values[q + nx * ny + 1] * u, e = values[q + nx * ny + nx] * (1 - u) + values[q + nx * ny + nx + 1] * u;
		const r = (a * (1 - v) + c * v) * (1 - w) + (d * (1 - v) + e * v) * w;
		return Number.isNaN(r) ? field(x, y, z) : r;
	};
	// A vertex in every cell whose corners are not all on one side.
	const vertexOf = new Int32Array(nx * ny * nz).fill(-1);
	const made: number[] = [];   // x, y, z, the normal, the occlusion: seven numbers a vertex
	const corner = [0, 1, nx, nx + 1, nx * ny, nx * ny + 1, nx * ny + nx, nx * ny + nx + 1];
	const edges = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
	const cavity = o.cavity ?? 1, uv = o.uv ?? 1, e = cell;
	for (const q of cells) {
		let inside = 0;
		for (let c = 0; c < 8; c++) if (values[q + corner[c]] < 0) inside++;
		if (inside === 0 || inside === 8) continue;
		const i = q % nx, j = Math.floor(q / nx) % ny, k = Math.floor(q / (nx * ny));
		let sx = 0, sy = 0, sz = 0, n = 0;
		for (const [c0, c1] of edges) {
			const f0 = values[q + corner[c0]], f1 = values[q + corner[c1]];
			if (f0 < 0 === f1 < 0) continue;
			const t = f0 / (f0 - f1);
			sx += (c0 & 1) + (((c1 & 1) - (c0 & 1)) * t);
			sy += ((c0 >> 1) & 1) + ((((c1 >> 1) & 1) - ((c0 >> 1) & 1)) * t);
			sz += ((c0 >> 2) & 1) + ((((c1 >> 2) & 1) - ((c0 >> 2) & 1)) * t);
			n++;
		}
		const x = lo[0] + (i + sx / n) * cell, y = lo[1] + (j + sy / n) * cell, z = lo[2] + (k + sz / n) * cell;
		// The normal: from the samples around (smooth, and free), or where fine carving must stay crisp from the field
		// itself, four more values of it at the corners of a small tetrahedron.
		let grad: Vec3;
		if (o.crisp) {
			const h = cell * 0.3, f1 = field(x + h, y - h, z - h), f2 = field(x - h, y - h, z + h), f3 = field(x - h, y + h, z - h), f4 = field(x + h, y + h, z + h);
			grad = [(f1 - f2 - f3 + f4) * (e / (2 * h)), (-f1 - f2 + f3 + f4) * (e / (2 * h)), (-f1 + f2 - f3 + f4) * (e / (2 * h))];
		} else grad = [sample(x + e, y, z) - sample(x - e, y, z), sample(x, y + e, z) - sample(x, y - e, z), sample(x, y, z + e) - sample(x, y, z - e)];
		const g = v3.norm(grad), slope = v3.len(grad) / (2 * e) || 1;   // (a displaced field is not quite a distance: its slope says by how much)
		// How open the surface is: a point a little way out along the normal is that far from everything on open
		// ground, nearer where the surface folds in around it (between the toes, under the jaw).
		let ao = 1;
		if (cavity > 0) {
			let open = 0;
			for (const d of [cell * 1.3, cell * 3]) open += Math.min(1, Math.max(0, sample(x + g[0] * d, y + g[1] * d, z + g[2] * d) / (d * slope))) / 2;
			ao = 1 - cavity * (1 - open * open);
		}
		vertexOf[q] = made.length / 7;
		made.push(x, y, z, g[0], g[1], g[2], ao);
	}
	// A quad around every grid edge the surface crosses, between the four cells that share the edge.
	const step = [1, nx, nx * ny], tris: number[] = [];
	for (const q of cells) {
		const f0 = values[q];
		for (let axis = 0; axis < 3; axis++) {
			const f1 = values[q + step[axis]];
			if (Number.isNaN(f1) || f0 < 0 === f1 < 0) continue;
			const s1 = step[(axis + 1) % 3], s2 = step[(axis + 2) % 3];
			if (q - s1 - s2 < 0) continue;
			const a = vertexOf[q], c = vertexOf[q - s1], d = vertexOf[q - s1 - s2], f = vertexOf[q - s2];
			if (a < 0 || c < 0 || d < 0 || f < 0) continue;
			if (f0 < 0) tris.push(a, c, d, a, d, f);
			else tris.push(a, d, c, a, f, d);
		}
	}
	// A net of cells cannot carry an edge sharper than its cells are small: where a split face meets another the mesh
	// would show the corner as two flat facets under one smooth shading. Such corners are worn round (easeFolds).
	// (Where two sheets of the surface pass through one cell they share its vertex, a pinch: each gets its own.)
	{
		const fans = new Map<number, number[]>();
		for (let t = 0; t < tris.length; t++) { const list = fans.get(tris[t]); if (list) list.push(t); else fans.set(tris[t], [t]); }
		for (const [v, corners] of fans) {
			if (corners.length < 6) continue;
			// The triangles around v, grouped into fans that hang together by an edge through v.
			const group = corners.map((_, k) => k);
			const find = (k: number): number => (group[k] === k ? k : (group[k] = find(group[k])));
			const other = new Map<number, number>();
			corners.forEach((corner, k) => {
				const t = corner - (corner % 3);
				for (let e = 0; e < 3; e++) {
					const q = tris[t + e];
					if (q === v) continue;
					const seen = other.get(q);
					if (seen === undefined) other.set(q, k); else group[find(k)] = find(seen);
				}
			});
			const first = find(0), copies = new Map<number, number>();
			corners.forEach((corner, k) => {
				const g = find(k);
				if (g === first) return;
				let copy = copies.get(g);
				if (copy === undefined) { copy = made.length / 7; copies.set(g, copy); for (let c = 0; c < 7; c++) made.push(made[v * 7 + c]); }
				tris[corner] = copy;
			});
		}
	}
	const P = new Float32Array(made.length / 7 * 3);   // (as the mesh will hold them: what is eased is what is drawn)
	for (let k = 0; k < P.length / 3; k++) for (let c = 0; c < 3; c++) P[k * 3 + c] = made[k * 7 + c];
	easeFolds(P, tris);
	const base = b.vertexCount;
	for (let k = 0; k < P.length / 3; k++) b.vertex([P[k * 3], P[k * 3 + 1], P[k * 3 + 2]], [made[k * 7 + 3], made[k * 7 + 4], made[k * 7 + 5]], (P[k * 3] + P[k * 3 + 2]) * uv, P[k * 3 + 1] * uv, mat, made[k * 7 + 6]);
	for (const t of tris) b.index.push(base + t);
}

/**
 * A stone as a field: a rounded mass of radii r around c, lumpy at three scales and split along a few planes (which
 * gives it faces and edges, as broken granite has). Every seed is another stone.
 */
export function stoneField(c: Vec3, r: Vec3, seed: number, splits = 5): Field {
	const rand = rng(seed * 7919 + 13), small = Math.min(r[0], r[1], r[2]);
	const cuts: number[][] = [];
	for (let k = 0; k < splits; k++) {
		const n: Vec3 = [rand() - 0.5, (rand() - 0.35) * 0.9, rand() - 0.5], l = Math.hypot(n[0], n[1], n[2]);
		cuts.push([n[0] / l, n[1] / l, n[2] / l, 0.62 + 0.3 * rand()]);
	}
	const o = seed * 3.7;
	return (x, y, z) => {
		const px = (x - c[0]) / r[0], py = (y - c[1]) / r[1], pz = (z - c[2]) / r[2];
		let d = sdf.ball(x, y, z, c[0], c[1], c[2], r[0], r[1], r[2]);
		if (d > small * 0.8) return d - small * 0.35;
		for (const [nx, ny, nz, h] of cuts) d = sdf.carve(d, -(px * nx + py * ny + pz * nz - h) * small, small * 0.3);
		const u = x * 1.9 + y * 1.1 + o, v = z * 1.9 - y * 1.3 + o * 0.7;
		d += small * (0.34 * (fbm(u / small * 0.5, v / small * 0.5, 3) - 0.5) + 0.06 * (fbm(u / small * 1.5 + 5, v / small * 1.5 + 2, 2) - 0.5));
		return d;   // (the pitted skin is the material's)
	};
}
/** Several fields as one (a group of stones is carved in one go). */
export const union = (...fields: Field[]): Field => (x, y, z) => {
	let d = 1e9;
	for (const f of fields) d = Math.min(d, f(x, y, z));
	return d;
};
