// Meshes made in code: a small builder for the architecture and the trees (boxes, swept beams, lathes, tubes), the
// island itself (its top as a polar grid on groundHeight, the rock hanging below it), a boulder and a fish.
//
//   MeshBuilder vertex   position 3f, normal 3f, uv 2f (metres along the grain), material 1f, occlusion 1f   = 40 bytes
//   island vertex        position 3f, normal 3f, kind 1f (0 top, 1 underside), path 1f (the footpath, 0..1)   = 32 bytes
//   rock vertex          position 3f, normal 3f                                                               = 24 bytes
//   fish vertex          position 3f, normal 3f, along 1f (0 nose .. 1 tail), fin 1f                          = 32 bytes

import {
	TAU, clamp, edgeRadius, fbm, groundHeight, groundNormal, hash2, noise2, pathWeight, undersideDepth, type Vec3
} from './world.ts';

export type Mat4 = Float32Array;

export const MAT = {
	WOOD: 0, FLOOR: 1, PLASTER: 2, SHOJI: 3, TILE: 4, VERMILION: 5, BLACK: 6, STONE: 7, GLOW: 8, BARK: 9, ROOT: 10,
	GLASS: 11, WINDOW: 12, DARK: 13, PAPER: 14,
	// The hamlet's and the room's materials (props.frag): thatch, earthen wall, tatami, a paddy's standing water, tilled
	// soil, bamboo, embers, the paper of a lit floor lantern, rice straw, indigo cloth, cast iron, a hanging scroll,
	// path flagstones, dry-stone walling, leaves, fruit, shoji paper, the hearth's ash.
	THATCH: 20, EARTH: 21, TATAMI: 22, PADDY: 23, SOIL: 24, BAMBOO: 25, EMBER: 26, ANDON: 27, STRAW: 28, CLOTH: 29,
	IRON: 30, SCROLL: 31, FLAG: 32, DRYSTONE: 33, LEAF: 34, FRUIT: 35, KAMI: 36, ASH: 37
} as const;

export const v3 = {
	add: (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
	sub: (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
	scale: (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s],
	dot: (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
	cross: (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
	len: (a: Vec3) => Math.hypot(a[0], a[1], a[2]),
	norm: (a: Vec3): Vec3 => {
		const l = Math.hypot(a[0], a[1], a[2]) || 1;
		return [a[0] / l, a[1] / l, a[2] / l];
	},
	lerp: (a: Vec3, b: Vec3, t: number): Vec3 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
};

/** A rotation around Y then a translation, as the builder's transform. */
export function placement(x: number, y: number, z: number, yaw = 0): Mat4 {
	const c = Math.cos(yaw), s = Math.sin(yaw);
	return new Float32Array([c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, x, y, z, 1]);
}

/**
 * For the geometry audit (a development tool sets globalThis.__horaiAudit): every primitive says, as it starts, what
 * it is about to make and what there is to judge it by: how many sides a round thing has and how thick it is,
 * whether a box's edges are eased, whether its faces are flat. Costs nothing when nobody listens.
 */
export function audit(b: MeshBuilder, kind: string, info: Record<string, number | boolean> = {}) {
	(globalThis as { __horaiAudit?: (b: MeshBuilder, kind: string, info: Record<string, number | boolean>) => void }).__horaiAudit?.(b, kind, info);
}

/**
 * How many sides a round thing gets: what was asked for, but never so few that it shows as a prism: 24 for anything
 * over 10 cm across, 12 for smaller things, 5 for wires and cords under 16 mm.
 */
export function roundSides(asked: number, radius: number): number {
	return Math.max(asked, radius > 0.05 ? 24 : radius >= 0.008 ? 12 : 5);
}

export class MeshBuilder {
	static readonly STRIDE = 10;
	data: number[] = [];
	index: number[] = [];
	/** Applied to every vertex added (rotation and translation only). */
	transform: Mat4 = placement(0, 0, 0);
	#boxes = 0;

	get vertexCount() {
		return this.data.length / MeshBuilder.STRIDE;
	}

	vertex(p: Vec3, n: Vec3, u: number, v: number, mat: number, ao = 1): number {
		if ((this.data.length & 2559) === 0) audit(this, 'vertex');   // (every 256th: so that the audit can tell whose geometry this is, primitive or not)
		const m = this.transform;
		this.data.push(
			m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
			m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
			m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
			m[0] * n[0] + m[4] * n[1] + m[8] * n[2],
			m[1] * n[0] + m[5] * n[1] + m[9] * n[2],
			m[2] * n[0] + m[6] * n[1] + m[10] * n[2],
			u, v, mat, ao
		);
		return this.vertexCount - 1;
	}

	/** A flat quad a-b-c-d (counter-clockwise seen from its front); uv: the corners' coordinates. */
	quad(a: Vec3, b: Vec3, c: Vec3, d: Vec3, mat: number, uv: [number, number][], ao: number[] = [1, 1, 1, 1]) {
		const n = v3.norm(v3.cross(v3.sub(b, a), v3.sub(d, a)));
		const i = [a, b, c, d].map((p, k) => this.vertex(p, n, uv[k][0], uv[k][1], mat, ao[k]));
		this.index.push(i[0], i[1], i[2], i[0], i[2], i[3]);
	}

	/**
	 * A box of half sizes (hx, hy, hz) centred on c. The uv run in metres with u along the longer side of each
	 * face (the grain of a beam). `aoBottom` darkens the lower vertices (things standing on the ground); `skip`
	 * names faces to leave out ('y-', 'x+' ...).
	 *
	 * Nothing built has a knife edge, so neither has this: every face stops a few millimetres short of its edges
	 * (12 mm at most on a thick block, a third of the thickness on a thin one, 4 mm on wall panels, which meet their
	 * neighbours flush), and the edges and corners between are closed with faces that share the big faces' vertices:
	 * the normal turns across them from one face to the next, and the edge catches the light as an eased one does.
	 * That costs no vertex and 32 small triangles. Sheets thinner than 12 mm stay plain.
	 */
	box(c: Vec3, hx: number, hy: number, hz: number, mat: number, aoBottom = 1, skip = '', aligned = false) {
		const h = [hx, hy, hz], thin = Math.min(hx, hy, hz);
		const r = thin < 0.006 ? 0 : aligned ? Math.min(0.004, thin * 0.3) : Math.min(0.012, thin * 0.35);
		audit(this, 'box', { bevel: r, thin, size: Math.max(hx, hy, hz), aligned });
		const off = (this.#boxes++ * 0.37) % 5;
		// Each face: the axis of its normal, its sign, and the two axes in the face (so that t1 x t2 = normal).
		const faces: [number, number, number, number, string][] = [
			[0, 1, 1, 2, 'x+'], [0, -1, 2, 1, 'x-'], [1, 1, 2, 0, 'y+'], [1, -1, 0, 2, 'y-'], [2, 1, 0, 1, 'z+'], [2, -1, 1, 0, 'z-']
		];
		// at[axis][sign][corner]: the vertex of that face at the corner whose signs along the other two axes (in
		// ascending order) are (corner & 1, corner >> 1).
		const at: number[][][] = [[[], []], [[], []], [[], []]];
		for (const [axis, sign, t1, t2, name] of faces) {
			if (skip.includes(name)) continue;
			const corner = (s1: number, s2: number): Vec3 => {
				const p: Vec3 = [c[0], c[1], c[2]];
				p[axis] += sign * h[axis];
				p[t1] += s1 * (h[t1] - r);
				p[t2] += s2 * (h[t2] - r);
				return p;
			};
			const along = h[t1] >= h[t2];
			// `aligned` (wall panels): u across from 0, v up from 0, so that patterns fit the panel.
			const uv = (s1: number, s2: number): [number, number] =>
				aligned && axis !== 1
					? t1 === 1 ? [(s2 + 1) * h[t2], (s1 + 1) * h[t1]] : [(s1 + 1) * h[t1], (s2 + 1) * h[t2]]
					: along ? [s1 * h[t1] + off, s2 * h[t2] + off * 0.3] : [s2 * h[t2] + off, s1 * h[t1] + off * 0.3];
			const ao = (p: Vec3) => (p[1] < c[1] ? aoBottom : 1);
			const signs: [number, number][] = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
			const pts = signs.map(([s1, s2]) => corner(s1, s2));
			const first = this.vertexCount;
			this.quad(pts[0], pts[1], pts[2], pts[3], mat, signs.map(([s1, s2]) => uv(s1, s2)), pts.map(ao));
			signs.forEach(([s1, s2], k) => {
				const lo = Math.min(t1, t2), sLo = t1 === lo ? s1 : s2, sHi = t1 === lo ? s2 : s1;
				at[axis][sign > 0 ? 1 : 0][(sLo > 0 ? 1 : 0) | (sHi > 0 ? 2 : 0)] = first + k;
			});
		}
		if (r === 0) return;
		const S = MeshBuilder.STRIDE;
		// A triangle of existing vertices, turned so that it faces away from the box's middle (the builder's transform
		// is a rotation and a translation: what is outwards before it is outwards after it).
		const m = this.transform;
		const centre: Vec3 = [m[0] * c[0] + m[4] * c[1] + m[8] * c[2] + m[12], m[1] * c[0] + m[5] * c[1] + m[9] * c[2] + m[13], m[2] * c[0] + m[6] * c[1] + m[10] * c[2] + m[14]];
		const tri = (i: number, j: number, k: number) => {
			if (i === undefined || j === undefined || k === undefined) return;   // (a face was left out)
			const P = (q: number): Vec3 => [this.data[q * S], this.data[q * S + 1], this.data[q * S + 2]];
			const a = P(i), n = v3.cross(v3.sub(P(j), a), v3.sub(P(k), a));
			if (v3.dot(n, v3.sub(a, centre)) >= 0) this.index.push(i, j, k);
			else this.index.push(i, k, j);
		};
		// The corner index of a face's vertex from the signs along the box's axes.
		const vertex = (axis: number, sign: number, signs: number[]) => {
			const [lo, hi] = [0, 1, 2].filter((k) => k !== axis);
			return at[axis][sign > 0 ? 1 : 0][(signs[lo] > 0 ? 1 : 0) | (signs[hi] > 0 ? 2 : 0)];
		};
		// Twelve edges: between the faces of axes a and b, running along the third.
		for (const [a, b2, along] of [[0, 1, 2], [0, 2, 1], [1, 2, 0]])
			for (const sa of [-1, 1])
				for (const sb of [-1, 1]) {
					const sg = (e: number) => { const q = [0, 0, 0]; q[a] = sa; q[b2] = sb; q[along] = e; return q; };
					const a0 = vertex(a, sa, sg(-1)), a1 = vertex(a, sa, sg(1)), b0 = vertex(b2, sb, sg(-1)), b1 = vertex(b2, sb, sg(1));
					tri(a0, a1, b1);
					tri(a0, b1, b0);
				}
		// Eight corners.
		for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1]) tri(vertex(0, sx, [sx, sy, sz]), vertex(1, sy, [sx, sy, sz]), vertex(2, sz, [sx, sy, sz]));
	}

	/**
	 * A tube through `path` with a radius at each point: rings of `segs` vertices, smooth normals. uv: u around
	 * (0..uAround), v along in metres. `lobes` adds buttresses (the trunk's flare): radius *= 1 + lobes(angle, i).
	 */
	tube(path: Vec3[], radii: number[], segs: number, mat: number, opts: { capEnd?: boolean; capStart?: boolean; uAround?: number; ao?: (i: number, angle: number) => number; lobes?: (angle: number, i: number) => number; exact?: boolean } = {}) {
		if (!opts.exact) segs = roundSides(segs, Math.max(...radii));
		audit(this, 'tube', { segs, radius: Math.max(...radii) });
		const base = this.vertexCount;
		let side: Vec3 = [1, 0, 0], length = 0;
		for (let i = 0; i < path.length; i++) {
			const t = v3.norm(v3.sub(path[Math.min(i + 1, path.length - 1)], path[Math.max(i - 1, 0)]));
			// Carry the frame along the path (no twisting).
			side = v3.sub(side, v3.scale(t, v3.dot(side, t)));
			if (v3.len(side) < 1e-3) side = Math.abs(t[1]) < 0.9 ? v3.cross(t, [0, 1, 0]) : v3.cross(t, [1, 0, 0]);
			side = v3.norm(side);
			const up = v3.cross(t, side);
			if (i > 0) length += v3.len(v3.sub(path[i], path[i - 1]));
			for (let j = 0; j <= segs; j++) {
				const a = (j / segs) * TAU;
				const r = radii[i] * (1 + (opts.lobes?.(a, i) ?? 0));
				const n: Vec3 = v3.add(v3.scale(side, Math.cos(a)), v3.scale(up, Math.sin(a)));
				this.vertex(v3.add(path[i], v3.scale(n, r)), n, (j / segs) * (opts.uAround ?? 1), length, mat, opts.ao?.(i, a) ?? 1);
			}
		}
		const ring = segs + 1;
		if (opts.lobes) {
			// A tube that is not round (buttresses, furrows): its normals are those of the surface as it came out, from each
			// vertex's neighbours around and along, not the round tube's.
			const S = MeshBuilder.STRIDE, at = (i: number, j: number) => (base + Math.min(path.length - 1, Math.max(0, i)) * ring + ((j % segs) + segs) % segs) * S;
			const normals: number[] = [];
			for (let i = 0; i < path.length; i++)
				for (let j = 0; j <= segs; j++) {
					const a = at(i, j + 1), c = at(i, j - 1), u = at(i + 1, j), d = at(i - 1, j), o = at(i, j);
					const ax = this.data[a] - this.data[c], ay = this.data[a + 1] - this.data[c + 1], az = this.data[a + 2] - this.data[c + 2];
					const ux = this.data[u] - this.data[d], uy = this.data[u + 1] - this.data[d + 1], uz = this.data[u + 2] - this.data[d + 2];
					let n: Vec3 = [ay * uz - az * uy, az * ux - ax * uz, ax * uy - ay * ux];
					if (n[0] * this.data[o + 3] + n[1] * this.data[o + 4] + n[2] * this.data[o + 5] < 0) n = [-n[0], -n[1], -n[2]];
					normals.push(...v3.norm(n));
				}
			for (let k = 0; k < normals.length / 3; k++) for (let c = 0; c < 3; c++) this.data[(base + k) * S + 3 + c] = normals[k * 3 + c];
		}
		for (let i = 0; i < path.length - 1; i++)
			for (let j = 0; j < segs; j++) {
				const a = base + i * ring + j, b = a + 1, c = a + ring, d = c + 1;
				this.index.push(a, c, b, b, c, d);
			}
		// An end: closed with a face of its own, a little smaller than the tube and standing a little proud, so that
		// the rim between the two is eased (the side's normals on the last ring, the end's on this one).
		const cap = (at: number, toward: number, flip: boolean) => {
			const t = v3.norm(v3.sub(path[at], path[toward])), from = base + at * ring, S = MeshBuilder.STRIDE;
			const e = Math.min(0.012, radii[at] * 0.3), k = radii[at] > 1e-6 ? 1 - e / radii[at] : 0;
			const m = this.transform;
			const c: Vec3 = [m[0] * path[at][0] + m[4] * path[at][1] + m[8] * path[at][2] + m[12], m[1] * path[at][0] + m[5] * path[at][1] + m[9] * path[at][2] + m[13], m[2] * path[at][0] + m[6] * path[at][1] + m[10] * path[at][2] + m[14]];
			const saved = this.transform;
			const tw: Vec3 = [m[0] * t[0] + m[4] * t[1] + m[8] * t[2], m[1] * t[0] + m[5] * t[1] + m[9] * t[2], m[2] * t[0] + m[6] * t[1] + m[10] * t[2]];
			this.transform = placement(0, 0, 0);   // (the ring's vertices are read back from the mesh: already in the world)
			const first = this.vertexCount;
			for (let j = 0; j <= segs; j++) {
				const o = (from + j) * S;
				this.vertex([c[0] + (this.data[o] - c[0]) * k + tw[0] * e, c[1] + (this.data[o + 1] - c[1]) * k + tw[1] * e, c[2] + (this.data[o + 2] - c[2]) * k + tw[2] * e], tw, this.data[o + 6], this.data[o + 7], mat, this.data[o + 9]);
			}
			const centre = this.vertex([c[0] + tw[0] * e, c[1] + tw[1] * e, c[2] + tw[2] * e], tw, 0.5, at ? length : 0, mat);
			this.transform = saved;
			for (let j = 0; j < segs; j++) {
				const a = from + j, b2 = from + j + 1, c2 = first + j, d = first + j + 1;
				if (flip) this.index.push(a, c2, b2, b2, c2, d, d, c2, centre);
				else this.index.push(a, b2, c2, b2, d, c2, c2, d, centre);
			}
		};
		if (opts.capStart) cap(0, 1, true);
		if (opts.capEnd) cap(path.length - 1, path.length - 2, false);
	}

	/** A surface of revolution around Y at `c`: profile points [radius, y], `segs` sides (6: a hexagonal lantern). */
	lathe(c: Vec3, profile: [number, number][], segs: number, mat: number, flat = false) {
		if (!flat) segs = roundSides(segs, Math.max(...profile.map((p) => p[0])));
		audit(this, 'lathe', { segs, radius: Math.max(...profile.map((p) => p[0])), flat });
		const ring = (r: number, y: number, a: number): Vec3 => [c[0] + Math.cos(a) * r, c[1] + y, c[2] + Math.sin(a) * r];
		for (let i = 0; i < profile.length - 1; i++) {
			const [r0, y0] = profile[i], [r1, y1] = profile[i + 1];
			for (let j = 0; j < segs; j++) {
				const a0 = (j / segs) * TAU, a1 = ((j + 1) / segs) * TAU;
				const p = [ring(r0, y0, a0), ring(r0, y0, a1), ring(r1, y1, a1), ring(r1, y1, a0)];
				const u0 = (j / segs) * TAU * Math.max(r0, r1), u1 = ((j + 1) / segs) * TAU * Math.max(r0, r1);
				if (flat) {
					if (r0 < 1e-4) this.tri(p[0], p[2], p[3], mat);
					else if (r1 < 1e-4) this.tri(p[0], p[2], p[1], mat);
					else this.quad(p[0], p[3], p[2], p[1], mat, [[u0, y0], [u0, y1], [u1, y1], [u1, y0]]);
				} else {
					// Smooth: normals from the profile's slope.
					const sl = v3.norm([y1 - y0, r0 - r1, 0]);
					const nrm = (a: number): Vec3 => [Math.cos(a) * sl[0], sl[1], Math.sin(a) * sl[0]];
					const i0 = this.vertex(p[0], nrm(a0), u0, y0, mat), i1 = this.vertex(p[1], nrm(a1), u1, y0, mat);
					const i2 = this.vertex(p[2], nrm(a1), u1, y1, mat), i3 = this.vertex(p[3], nrm(a0), u0, y1, mat);
					this.index.push(i0, i3, i2, i0, i2, i1);
				}
			}
		}
	}

	tri(a: Vec3, b: Vec3, c: Vec3, mat: number) {
		audit(this, 'tri', { flat: true });
		const n = v3.norm(v3.cross(v3.sub(b, a), v3.sub(c, a)));
		const i0 = this.vertex(a, n, a[0], a[2], mat), i1 = this.vertex(b, n, b[0], b[2], mat), i2 = this.vertex(c, n, c[0], c[2], mat);
		this.index.push(i0, i1, i2);
	}

	/**
	 * A rectangular beam swept along `path` (points in the XY plane of the beam, extruded along `side`): the roof's
	 * battens, a stair's strings, a bridge's deck. halfW is along `side`, halfH across the path in its plane. Its four
	 * long edges are eased as a box's are (see box): each face keeps its own two rows of vertices a little short of
	 * the edges, and the edges are closed between them; along the path the normals follow the curve.
	 */
	beam(path: Vec3[], halfW: number | ((i: number) => number), halfH: number | ((i: number) => number), mat: number, side: Vec3 = [0, 0, 1]) {
		const hw = (i: number) => (typeof halfW === 'number' ? halfW : halfW(i));
		const hh = (i: number) => (typeof halfH === 'number' ? halfH : halfH(i));
		const thin = Math.min(hw(0), hh(0)), r = thin < 0.004 ? 0 : Math.min(0.012, thin * 0.35);
		audit(this, 'beam', { bevel: r, thin });
		// The beam's top must look up: turn `side` around if the path runs the other way.
		if (v3.cross(side, v3.sub(path[path.length - 1], path[0]))[1] < 0) side = v3.scale(side, -1);
		// Around the section: top, the +side face, bottom, the -side face; each with its two corners (across, up) and its normal.
		const ring: [number, number, number, number][] = [
			[1, 1, 0, 1], [-1, 1, 0, 1], [1, -1, 1, 0], [1, 1, 1, 0], [-1, -1, 0, -1], [1, -1, 0, -1], [-1, 1, -1, 0], [-1, -1, -1, 0]
		];
		const base = this.vertexCount;
		let length = 0;
		for (let i = 0; i < path.length; i++) {
			const t = v3.norm(v3.sub(path[Math.min(i + 1, path.length - 1)], path[Math.max(i - 1, 0)]));
			const up = v3.norm(v3.cross(side, t));
			if (i > 0) length += v3.len(v3.sub(path[i], path[i - 1]));
			for (const [sw, sh, nw, nh] of ring) {
				// (A face's vertices stop short of the edges of that face only: by r across it, not along its normal.)
				const w = sw * (hw(i) - (nh !== 0 ? r : 0)), hgt = sh * (hh(i) - (nw !== 0 ? r : 0));
				const p = v3.add(path[i], v3.add(v3.scale(side, w), v3.scale(up, hgt)));
				const n = v3.add(v3.scale(side, nw), v3.scale(up, nh));
				this.vertex(p, n, length, nh !== 0 ? w : hgt, mat);
			}
		}
		const quad = (a: number, b: number, c: number, d: number) => this.index.push(a, b, c, a, c, d);
		for (let i = 0; i < path.length - 1; i++) {
			const p = base + i * 8, q = p + 8;
			// The four faces, then the four eased edges between them (each between the last vertex of one face and the
			// first of the next, going round).
			quad(p, q, q + 1, p + 1);
			quad(p + 2, q + 2, q + 3, p + 3);
			quad(p + 4, q + 4, q + 5, p + 5);
			quad(p + 6, q + 6, q + 7, p + 7);
			quad(p + 3, q + 3, q, p);
			quad(p + 1, q + 1, q + 6, p + 6);
			quad(p + 7, q + 7, q + 4, p + 4);
			quad(p + 5, q + 5, q + 2, p + 2);
		}
		// The two ends: flat.
		for (const [k, flip] of [[0, false], [path.length - 1, true]] as [number, boolean][]) {
			const t = v3.norm(v3.sub(path[Math.min(k + 1, path.length - 1)], path[Math.max(k - 1, 0)]));
			const up = v3.norm(v3.cross(side, t));
			const c = (sw: number, sh: number): Vec3 => v3.add(path[k], v3.add(v3.scale(side, sw * (hw(k) - r)), v3.scale(up, sh * (hh(k) - r))));
			const q = [c(-1, -1), c(-1, 1), c(1, 1), c(1, -1)];
			if (flip) q.reverse();
			this.quad(q[0], q[1], q[2], q[3], mat, [[0, 0], [0, 0.3], [0.3, 0.3], [0.3, 0]]);
		}
	}

	finish(): { vertices: Float32Array; indices: Uint32Array } {
		return { vertices: new Float32Array(this.data), indices: new Uint32Array(this.index) };
	}
}

// -- the island --------------------------------------------------------------------------------------------------------

export interface IslandMesh {
	vertices: Float32Array;
	indices: Uint32Array;
	/** The triangles of the top that can be under water: the lake's surface is drawn with them (y forced to 0). */
	waterIndices: Uint32Array;
}

/** A point of the rock's underside below (f = r / R, theta); f = 1 is the rim, where it meets the top. */
export function undersidePoint(f: number, theta: number): Vec3 {
	const R = edgeRadius(theta);
	let x = Math.cos(theta) * f * R, z = Math.sin(theta) * f * R;
	const hang = f >= 1 ? 0 : undersideDepth(f, theta) + 2.4 * Math.min(1, (1 - f) * 9);
	const y = groundHeight(x, z) - hang;
	const bulge = (fbm(theta * 5 + 3, y * 0.11 + 9, 4) - 0.42) * 6.5 * Math.min(1, (1 - f) * 7) * Math.min(1, f * 3);
	x += Math.cos(theta) * bulge;
	z += Math.sin(theta) * bulge;
	return [x, y, z];
}

export function buildIsland(): IslandMesh {
	const NR = 210, NS = 480, NB = 120;
	const data: number[] = [];
	const index: number[] = [], water: number[] = [];
	const push = (p: Vec3, n: Vec3, kind: number, path = 0) => data.push(p[0], p[1], p[2], n[0], n[1], n[2], kind, path) / 8 - 1;

	// The top: rings around the lake's centre, denser where the shore and the stream are.
	const heights: number[] = [];
	const top = (k: number, j: number) => (k === 0 ? 0 : 1 + (k - 1) * NS + (j % NS));
	const h0 = groundHeight(0, 0);
	push([0, h0, 0], [0, 1, 0], 0);
	heights.push(h0);
	for (let k = 1; k <= NR; k++)
		for (let j = 0; j < NS; j++) {
			const theta = (j / NS) * TAU, f = k / NR;
			const r = f * edgeRadius(theta);
			const x = Math.cos(theta) * r, z = Math.sin(theta) * r;
			const h = groundHeight(x, z);
			heights.push(h);
			push([x, h, z], groundNormal(x, z), 0, pathWeight(x, z));
		}
	const tri = (a: number, b: number, c: number) => {
		index.push(a, b, c);
		if (Math.min(heights[a], heights[b], heights[c]) < 0.12) water.push(a, b, c);
	};
	for (let j = 0; j < NS; j++) tri(0, top(1, j + 1), top(1, j));
	for (let k = 1; k < NR; k++)
		for (let j = 0; j < NS; j++) {
			const a = top(k, j), b = top(k, j + 1), c = top(k + 1, j), d = top(k + 1, j + 1);
			tri(a, b, c);
			tri(b, d, c);
		}

	// The underside: the same outline, hanging rock. Normals from the faces.
	const first = data.length / 8;
	const under = (k: number, j: number) => first + k * NS + (j % NS);
	for (let k = 0; k <= NB; k++)
		for (let j = 0; j < NS; j++) {
			const u = k / NB;
			push(undersidePoint(k === NB ? 1 : Math.sin(u * Math.PI * 0.5) * 0.999 + 0.001, (j / NS) * TAU), [0, -1, 0], 1);
		}
	const start = index.length;
	for (let k = 0; k < NB; k++)
		for (let j = 0; j < NS; j++) {
			const a = under(k, j), b = under(k, j + 1), c = under(k + 1, j), d = under(k + 1, j + 1);
			index.push(a, c, b, b, c, d);
		}
	const vertices = new Float32Array(data);
	smoothNormals(vertices, 8, index, start);
	return { vertices, indices: new Uint32Array(index), waterIndices: new Uint32Array(water) };
}

/** Sets the normals (floats 3..5 of each vertex) of the triangles from `from` on to the average of their faces. */
function smoothNormals(v: Float32Array, stride: number, index: number[], from = 0) {
	const touched = new Set<number>();
	for (let i = from; i < index.length; i++) touched.add(index[i]);
	for (const i of touched) v[i * stride + 3] = v[i * stride + 4] = v[i * stride + 5] = 0;
	for (let i = from; i < index.length; i += 3) {
		const [a, b, c] = [index[i] * stride, index[i + 1] * stride, index[i + 2] * stride];
		const e1: Vec3 = [v[b] - v[a], v[b + 1] - v[a + 1], v[b + 2] - v[a + 2]];
		const e2: Vec3 = [v[c] - v[a], v[c + 1] - v[a + 1], v[c + 2] - v[a + 2]];
		const n = v3.cross(e1, e2);
		for (const o of [a, b, c]) {
			v[o + 3] += n[0];
			v[o + 4] += n[1];
			v[o + 5] += n[2];
		}
	}
	for (const i of touched) {
		const o = i * stride;
		const l = Math.hypot(v[o + 3], v[o + 4], v[o + 5]) || 1;
		v[o + 3] /= l;
		v[o + 4] /= l;
		v[o + 5] /= l;
	}
}

// -- a boulder ---------------------------------------------------------------------------------------------------------

function icosphere(level: number): { positions: Vec3[]; index: number[] } {
	const t = (1 + Math.sqrt(5)) / 2;
	let positions: Vec3[] = ([
		[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]
	] as Vec3[]).map(v3.norm);
	let index = [0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8, 3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1];
	for (let l = 0; l < level; l++) {
		const cache = new Map<number, number>();
		const mid = (a: number, b: number) => {
			const key = Math.min(a, b) * 65536 + Math.max(a, b);
			let m = cache.get(key);
			if (m === undefined) {
				m = positions.push(v3.norm(v3.lerp(positions[a], positions[b], 0.5))) - 1;
				cache.set(key, m);
			}
			return m;
		};
		const next: number[] = [];
		for (let i = 0; i < index.length; i += 3) {
			const [a, b, c] = [index[i], index[i + 1], index[i + 2]];
			const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
			next.push(a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca);
		}
		index = next;
	}
	return { positions, index };
}

/** A lumpy rock of radius about 1. */
/** `level` 4 (2562 vertices) for the island's boulders, 2 for shadows, mirror images and the far asteroids. */
export function buildRock(level = 4): { vertices: Float32Array; indices: Uint32Array } {
	const { positions, index } = icosphere(level);
	const v = new Float32Array(positions.length * 6);
	positions.forEach((p, i) => {
		// Displacement at two scales: the boulder's lumps, its dents and ledges.
		const lump = 0.72 + 0.5 * fbm(p[0] * 1.3 + p[1] * 0.7 + 4, p[2] * 1.3 - p[1] * 0.9 + 2, 3) + 0.08 * noise2(p[0] * 4 + p[2] * 2.5, p[1] * 4 - p[2] * 2)
			+ 0.03 * (fbm(p[0] * 7 + p[1] * 4 + 1, p[2] * 7 - p[1] * 5 + 7, 2) - 0.5);   // (anything finer than the mesh can carry is the shader's: rocks.frag)
		// Flattened faces, as if split along a few planes; their edges long since worn round (the limit comes in softly).
		let r = lump;
		for (let k = 0; k < 5; k++) {
			const n = v3.norm([hash2(k, 1) - 0.5, hash2(k, 2) - 0.5, hash2(k, 3) - 0.5]);
			const d = v3.dot(p, n);
			if (d > 0.1) {
				const limit = (0.78 + 0.2 * hash2(k, 4)) / d, soft = 0.34, h = Math.max(soft - Math.abs(r - limit), 0) / soft;
				r = Math.min(r, limit) - h * h * soft * 0.25;
			}
		}
		v.set([p[0] * r, p[1] * r, p[2] * r], i * 6);
	});
	easeFolds(v, index, 80, 6);
	smoothNormals(v, 6, index);
	return { vertices: v, indices: new Uint32Array(index) };
}

/**
 * Wears the sharp corners of a welded mesh round. Where two faces that are shaded as one smooth surface meet at an
 * angle the eye can see on the outline (over about 30 degrees, the faces wide enough to stand some millimetres off
 * the curve their normals pretend), the corner's two vertices move towards the middle of their neighbours, a little
 * at a time, until no such corner is left: what weather does to a stone's arris. Positions are x, y, z in `P`.
 */
export function easeFolds(P: Float64Array | Float32Array | number[], tris: number[], passes = 80, stride = 3) {
	const n = P.length / stride, T = tris.length / 3;
	const around: Set<number>[] = Array.from({ length: n }, () => new Set<number>());
	const edges = new Map<number, number[]>();
	for (let t = 0; t < T; t++)
		for (let e = 0; e < 3; e++) {
			const a = tris[t * 3 + e], c = tris[t * 3 + (e + 1) % 3];
			if (a === c) continue;
			around[a].add(c); around[c].add(a);
			const key = Math.min(a, c) * n + Math.max(a, c), list = edges.get(key);
			if (list) list.push(t); else edges.set(key, [t]);
		}
	const fn = new Float64Array(T * 4);
	for (let pass = 0; pass < passes; pass++) {
		for (let t = 0; t < T; t++) {
			const a = tris[t * 3] * stride, c = tris[t * 3 + 1] * stride, d = tris[t * 3 + 2] * stride;
			const ux = P[c] - P[a], uy = P[c + 1] - P[a + 1], uz = P[c + 2] - P[a + 2], wx = P[d] - P[a], wy = P[d + 1] - P[a + 1], wz = P[d + 2] - P[a + 2];
			const x = uy * wz - uz * wy, y = uz * wx - ux * wz, z = ux * wy - uy * wx, l = Math.hypot(x, y, z) || 1e-12;
			fn[t * 4] = x / l; fn[t * 4 + 1] = y / l; fn[t * 4 + 2] = z / l; fn[t * 4 + 3] = l;
		}
		const worn = new Set<number>();
		for (const [key, list] of edges) {
			if (list.length !== 2) continue;
			const [t0, t1] = list, cos = fn[t0 * 4] * fn[t1 * 4] + fn[t0 * 4 + 1] * fn[t1 * 4 + 1] + fn[t0 * 4 + 2] * fn[t1 * 4 + 2];
			if (cos > 0.883) continue;   // (under 28 degrees)
			const a = Math.floor(key / n), c = key % n;
			const len = Math.hypot(P[a * stride] - P[c * stride], P[a * stride + 1] - P[c * stride + 1], P[a * stride + 2] - P[c * stride + 2]);
			if (len < 0.018) continue;
			const angle = Math.acos(Math.max(-1, cos));
			if ((Math.min(fn[t0 * 4 + 3], fn[t1 * 4 + 3]) / len) * angle / 8 < 0.0032) continue;
			// (Only a corner that stands out: the far point of the second face lies behind the first.)
			let far = -1;
			for (let e = 0; e < 3; e++) { const q = tris[t1 * 3 + e]; if (q !== a && q !== c) far = q; }
			if (far < 0) continue;
			const side = fn[t0 * 4] * (P[far * stride] - P[a * stride]) + fn[t0 * 4 + 1] * (P[far * stride + 1] - P[a * stride + 1]) + fn[t0 * 4 + 2] * (P[far * stride + 2] - P[a * stride + 2]);
			if (side >= 0) continue;
			worn.add(a); worn.add(c);
		}
		if (!worn.size) break;
		// (A corner that will not wear down by itself, at a pinch between two stones: its neighbourhood gives way too.)
		for (let ring = 0; ring < Math.min(3, Math.floor(pass / 8)); ring++) for (const v of [...worn]) for (const q of around[v]) worn.add(q);
		const moved: number[] = [];
		for (const v of worn) {
			let x = 0, y = 0, z = 0;
			for (const q of around[v]) { x += P[q * stride]; y += P[q * stride + 1]; z += P[q * stride + 2]; }
			const k = 0.5 / around[v].size;
			moved.push(v, P[v * stride] * 0.5 + x * k, P[v * stride + 1] * 0.5 + y * k, P[v * stride + 2] * 0.5 + z * k);
		}
		for (let m = 0; m < moved.length; m += 4) { P[moved[m] * stride] = moved[m + 1]; P[moved[m] * stride + 1] = moved[m + 2]; P[moved[m] * stride + 2] = moved[m + 3]; }
	}
}

/** A sphere of radius 1 (for the glass chime, lantern tops). */
export function addSphere(b: MeshBuilder, c: Vec3, rx: number, ry: number, rz: number, mat: number, level = 2) {
	level = Math.max(level, Math.max(rx, ry, rz) > 0.05 ? 3 : 2);   // (20 sides round a small one, 40 round anything over 10 cm)
	audit(b, 'sphere', { level, radius: Math.max(rx, ry, rz) });
	const { positions, index } = icosphere(level);
	const base = b.vertexCount;
	for (const p of positions) {
		const n = v3.norm([p[0] / rx, p[1] / ry, p[2] / rz]);
		b.vertex([c[0] + p[0] * rx, c[1] + p[1] * ry, c[2] + p[2] * rz], n, Math.atan2(p[2], p[0]), p[1] * ry, mat);
	}
	for (const i of index) b.index.push(base + i);
}

// -- a fish ------------------------------------------------------------------------------------------------------------

/** A carp one unit long, nose towards +X, back towards +Y. */
export function buildFish(): { vertices: Float32Array; indices: Uint32Array } {
	const data: number[] = [], index: number[] = [];
	const STATIONS = 24, SEGS = 16;   // (smooth from above, which is where koi are seen from)
	const push = (p: Vec3, n: Vec3, along: number, fin: number) => data.push(p[0], p[1], p[2], n[0], n[1], n[2], along, fin) / 8 - 1;
	// Half height and half width along the body.
	const profile = (s: number): [number, number] => {
		const belly = Math.pow(Math.sin(Math.PI * Math.pow(s, 0.62)), 0.8);
		const tail = 0.035 * smoothstep01((s - 0.75) / 0.25);
		return [0.012 + 0.115 * belly * (1 - 0.35 * s) + tail * 0.4, 0.01 + 0.085 * belly * (1 - 0.5 * s)];
	};
	for (let i = 0; i <= STATIONS; i++) {
		const s = i / STATIONS, [hy, hz] = profile(s);
		for (let j = 0; j < SEGS; j++) {
			const a = (j / SEGS) * TAU;
			const n = v3.norm([0, Math.sin(a) * hz, Math.cos(a) * hy]);
			push([0.5 - s * 0.86, Math.sin(a) * hy, Math.cos(a) * hz], n, s, 0);
		}
	}
	for (let i = 0; i < STATIONS; i++)
		for (let j = 0; j < SEGS; j++) {
			const a = i * SEGS + j, b = i * SEGS + ((j + 1) % SEGS), c = a + SEGS, d = b + SEGS;
			index.push(a, b, c, b, d, c);
		}
	// Fins: thin two-sided triangles (drawn without culling).
	const fin = (pts: Vec3[], n: Vec3, along: number[]) => {
		const i = pts.map((p, k) => push(p, n, along[k], 1));
		for (let k = 1; k < pts.length - 1; k++) index.push(i[0], i[k], i[k + 1]);
	};
	fin([[-0.34, 0, 0], [-0.52, 0.15, 0], [-0.46, 0, 0], [-0.52, -0.14, 0]], [0, 0, 1], [0.92, 1.15, 1.05, 1.15]); // tail
	fin([[0.12, 0.105, 0], [-0.12, 0.2, 0], [-0.2, 0.085, 0]], [0, 0, 1], [0.4, 0.65, 0.75]); // dorsal
	fin([[0.2, -0.05, 0.07], [0.06, -0.1, 0.2], [0.1, -0.06, 0.07]], [0, 1, 0], [0.3, 0.45, 0.4]); // pectorals
	fin([[0.2, -0.05, -0.07], [0.06, -0.1, -0.2], [0.1, -0.06, -0.07]], [0, 1, 0], [0.3, 0.45, 0.4]);
	fin([[-0.1, -0.09, 0], [-0.22, -0.16, 0], [-0.24, -0.06, 0]], [0, 0, 1], [0.62, 0.75, 0.78]); // anal
	return { vertices: new Float32Array(data), indices: new Uint32Array(index) };
}
const smoothstep01 = (x: number) => {
	const t = clamp(x);
	return t * t * (3 - 2 * t);
};
