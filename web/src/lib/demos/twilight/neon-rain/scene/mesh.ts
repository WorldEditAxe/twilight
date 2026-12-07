// Geometry is built in code: a MeshBuilder collects triangles from a few primitives (boxes, rounded boxes, cylinders,
// tubes along a path, lathed profiles), each stamped with the current material and transform.
//
// A vertex is 40 bytes:
//   0  vec3  position
//   12 vec3  normal
//   24 vec2  uv
//   32 rgba8 base colour (sRGB), a: how much the instance's tint colours it
//   36 rgba8 roughness, metallic, material id (see shaders/materials.glsl), ambient occlusion

export const VERTEX_BYTES = 40;

/** Material ids: what the G-buffer shader does with a surface. (6, 16, 17 and 18 were pictures standing in for things -
 *  rooms behind windows, a fan behind its grille, shelves behind a shop's glass, a train's lit inside - and are gone.) */
export const M = {
	PLAIN: 0, ASPHALT: 1, CONCRETE: 2, TILE: 3, RIBBED: 4, SIGN: 5, WINDOW: 6, EMISSIVE: 7, GLASS: 8, FABRIC: 9,
	SCREEN: 10, BAG: 11, WOOD: 12, POSTER: 13, PAINT: 14, MANHOLE: 15, GRILLE: 16, SHOP: 17, TRAINWIN: 18, FACADE: 19, CARPET: 20, PAINTED: 21,
	VINYL: 22, CERAMIC: 23, TATAMI: 24, RUG: 25
} as const;

export interface Material {
	color: [number, number, number];
	rough: number;
	metal: number;
	id: number;
	/** 0..1: how much the instance tint multiplies the colour. */
	tint: number;
}

export interface Mesh {
	vertices: ArrayBuffer;
	indices: Uint32Array;
	/** Bounding sphere, in the mesh's own space. */
	center: [number, number, number];
	radius: number;
	/** Bounding box. */
	min: [number, number, number];
	max: [number, number, number];
}

type V3 = [number, number, number];

/** The low-poly audit (development, ?neon-audit): while `scope` names what is being built, every primitive is checked,
 *  and what would read as a primitive on screen is counted: a box with bare 90 degree edges (thicker than a sheet), or a
 *  round thing with too few sides for its size. Stand-ins drawn far away (`coarse`) are not checked. */
export const AUDIT = { on: false, scope: '', coarse: false, checked: 0, flags: new Map<string, number>() };
/** Names what the builders are making from here on (for the audit); '' ends it. */
export function auditScope(scope: string, coarse = false): void { AUDIT.scope = scope; AUDIT.coarse = coarse; }
/** Makes something under a scope of its own, then goes back to the scope it was called in. */
export function scoped<T>(scope: string, coarse: boolean, make: () => T): T {
	const before = AUDIT.scope, was = AUDIT.coarse;
	auditScope(scope, coarse);
	try { return make(); } finally { auditScope(before, was); }
}
function audit(kind: string, bad: boolean): void {
	if (!AUDIT.on || !AUDIT.scope || AUDIT.coarse) return;
	AUDIT.checked++;
	if (bad) { const key = `${AUDIT.scope}: ${kind}`; AUDIT.flags.set(key, (AUDIT.flags.get(key) ?? 0) + 1); }
}
/** The fewest sides a round thing of radius r may have and still look round from a metre away. */
const sidesFor = (r: number) => (r >= 0.12 ? 20 : r >= 0.05 ? 14 : r >= 0.02 ? 10 : r >= 0.006 ? 6 : 4);

const DEFAULT: Material = { color: [0.5, 0.5, 0.5], rough: 0.7, metal: 0, id: M.PLAIN, tint: 0 };

export class MeshBuilder {
	#f32: Float32Array;
	#u8: Uint8Array;
	#indices: number[] = [];
	#count = 0;
	/** The current transform: rows of a 3x4 matrix. */
	#m: number[] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
	#stack: number[][] = [];
	material: Material = { ...DEFAULT };
	ao = 1;
	/** Round things get at least as many sides as their size needs to look round (what is built to be seen close). */
	fine = false;
	#sides(segments: number, r: number): number { return this.fine ? Math.max(segments, sidesFor(r)) : segments; }

	constructor(capacity = 4096) {
		const buffer = new ArrayBuffer(capacity * VERTEX_BYTES);
		this.#f32 = new Float32Array(buffer);
		this.#u8 = new Uint8Array(buffer);
	}

	get vertexCount(): number { return this.#count; }
	get triangleCount(): number { return this.#indices.length / 3; }

	// -- state ------------------------------------------------------------------------------------------------------

	mat(color: [number, number, number], rough = 0.7, metal = 0, id: number = M.PLAIN, tint = 0): this {
		this.material = { color, rough, metal, id, tint };
		return this;
	}
	push(): this { this.#stack.push(this.#m.slice()); return this; }
	pop(): this { this.#m = this.#stack.pop() ?? this.#m; return this; }
	reset(): this { this.#m = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]; return this; }
	/** Multiplies the current transform by `b` (3x4 rows) on the right: b applies first. */
	#mul(b: number[]): this {
		const a = this.#m, o = new Array<number>(12);
		for (let r = 0; r < 3; r++) {
			for (let c = 0; c < 4; c++)
				o[r * 4 + c] = a[r * 4] * b[c] + a[r * 4 + 1] * b[4 + c] + a[r * 4 + 2] * b[8 + c] + (c === 3 ? a[r * 4 + 3] : 0);
		}
		this.#m = o;
		return this;
	}
	translate(x: number, y: number, z: number): this { return this.#mul([1, 0, 0, x, 0, 1, 0, y, 0, 0, 1, z]); }
	scale(x: number, y = x, z = x): this { return this.#mul([x, 0, 0, 0, 0, y, 0, 0, 0, 0, z, 0]); }
	rotX(a: number): this { const c = Math.cos(a), s = Math.sin(a); return this.#mul([1, 0, 0, 0, 0, c, -s, 0, 0, s, c, 0]); }
	rotY(a: number): this { const c = Math.cos(a), s = Math.sin(a); return this.#mul([c, 0, s, 0, 0, 1, 0, 0, -s, 0, c, 0]); }
	rotZ(a: number): this { const c = Math.cos(a), s = Math.sin(a); return this.#mul([c, -s, 0, 0, s, c, 0, 0, 0, 0, 1, 0]); }

	// -- vertices ---------------------------------------------------------------------------------------------------

	#grow(): void {
		const buffer = new ArrayBuffer(this.#f32.byteLength * 2);
		new Uint8Array(buffer).set(this.#u8);
		this.#f32 = new Float32Array(buffer);
		this.#u8 = new Uint8Array(buffer);
	}

	/** Adds a vertex (position and normal in the current transform's space); its index. */
	vertex(p: V3, n: V3, u = 0, v = 0): number {
		if ((this.#count + 1) * VERTEX_BYTES > this.#u8.length) this.#grow();
		const m = this.#m, f = this.#f32, o = this.#count * 10;
		f[o] = m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3];
		f[o + 1] = m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7];
		f[o + 2] = m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11];
		// (normals: fine for rotations and uniform scales; the builders scale boxes by their sizes, not by the matrix)
		const nx = m[0] * n[0] + m[1] * n[1] + m[2] * n[2], ny = m[4] * n[0] + m[5] * n[1] + m[6] * n[2], nz = m[8] * n[0] + m[9] * n[1] + m[10] * n[2];
		const l = Math.hypot(nx, ny, nz) || 1;
		f[o + 3] = nx / l; f[o + 4] = ny / l; f[o + 5] = nz / l;
		f[o + 6] = u; f[o + 7] = v;
		const b = this.#u8, k = this.#count * VERTEX_BYTES + 32, mat = this.material;
		b[k] = mat.color[0] * 255; b[k + 1] = mat.color[1] * 255; b[k + 2] = mat.color[2] * 255; b[k + 3] = mat.tint * 255;
		b[k + 4] = mat.rough * 255; b[k + 5] = mat.metal * 255; b[k + 6] = mat.id; b[k + 7] = this.ao * 255;
		return this.#count++;
	}
	tri(a: number, b: number, c: number): void { this.#indices.push(a, b, c); }

	/** A quad a-b-c-d (counter-clockwise seen from its front), flat-shaded, uv 0..1 from a (0,1) to c (1,0). */
	quad(a: V3, b: V3, c: V3, d: V3, uv: [number, number, number, number] = [0, 0, 1, 1]): void {
		const e1: V3 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], e2: V3 = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
		const n: V3 = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
		const [u0, v0, u1, v1] = uv;
		const i = this.vertex(a, n, u0, v1);
		this.vertex(b, n, u1, v1); this.vertex(c, n, u1, v0); this.vertex(d, n, u0, v0);
		this.#indices.push(i, i + 1, i + 2, i, i + 2, i + 3);
	}

	// -- primitives ---------------------------------------------------------------------------------------------------

	/** A box centred at (x, y, z) of full sizes (w, h, d). `faces`: which to make, a string of "+x-x+y-y+z-z" (default all).
	 *  UVs span each face 0..1 (u to the right, v down, seen from outside). */
	box(x: number, y: number, z: number, w: number, h: number, d: number, faces = '+x-x+y-y+z-z'): this {
		const X = w / 2, Y = h / 2, Z = d / 2;
		// (a sheet, or a single face of something, is not a box: a box shows at least two faces meeting in a bare edge)
		audit('raw box', faces.length >= 8 && Math.min(w, h, d) > 0.012);
		const p = (sx: number, sy: number, sz: number): V3 => [x + sx * X, y + sy * Y, z + sz * Z];
		if (faces.includes('+z')) this.quad(p(-1, -1, 1), p(1, -1, 1), p(1, 1, 1), p(-1, 1, 1));
		if (faces.includes('-z')) this.quad(p(1, -1, -1), p(-1, -1, -1), p(-1, 1, -1), p(1, 1, -1));
		if (faces.includes('+x')) this.quad(p(1, -1, 1), p(1, -1, -1), p(1, 1, -1), p(1, 1, 1));
		if (faces.includes('-x')) this.quad(p(-1, -1, -1), p(-1, -1, 1), p(-1, 1, 1), p(-1, 1, -1));
		if (faces.includes('+y')) this.quad(p(-1, 1, 1), p(1, 1, 1), p(1, 1, -1), p(-1, 1, -1));
		if (faces.includes('-y')) this.quad(p(-1, -1, -1), p(1, -1, -1), p(1, -1, 1), p(-1, -1, 1));
		return this;
	}

	/** A box with rounded edges of radius r (one smooth-shaded bevel: 54 quads). */
	rbox(x: number, y: number, z: number, w: number, h: number, d: number, r: number): this {
		const half: V3 = [w / 2, h / 2, d / 2];
		audit('box', false);
		r = Math.min(r, half[0], half[1], half[2]);
		// Each face is a 4x4 grid whose inner lines lie where the bevel starts; a point is pushed out from the inner box.
		const point = (axis: number, sign: number, a: number, b: number): [V3, V3] => {
			const u = (axis + 1) % 3, v = (axis + 2) % 3;
			const grid = (i: number, hs: number) => [-hs, -(hs - r), hs - r, hs][i];
			const q: V3 = [0, 0, 0];
			q[axis] = sign * half[axis]; q[u] = grid(a, half[u]); q[v] = grid(b, half[v]);
			const inner: V3 = [0, 0, 0], n: V3 = [0, 0, 0];
			for (let k = 0; k < 3; k++) inner[k] = Math.max(-(half[k] - r), Math.min(half[k] - r, q[k]));
			for (let k = 0; k < 3; k++) n[k] = q[k] - inner[k];
			const l = Math.hypot(n[0], n[1], n[2]) || 1;
			return [[x + inner[0] + (n[0] / l) * r, y + inner[1] + (n[1] / l) * r, z + inner[2] + (n[2] / l) * r], [n[0] / l, n[1] / l, n[2] / l]];
		};
		for (let axis = 0; axis < 3; axis++) {
			for (const sign of [-1, 1]) {
				const base = this.#count;
				for (let b = 0; b < 4; b++) for (let a = 0; a < 4; a++) {
					const [p, n] = point(axis, sign, a, b);
					this.vertex(p, n, a / 3, b / 3);
				}
				for (let b = 0; b < 3; b++) for (let a = 0; a < 3; a++) {
					const i = base + b * 4 + a;
					if (sign > 0) this.#indices.push(i, i + 1, i + 5, i, i + 5, i + 4);
					else this.#indices.push(i, i + 5, i + 1, i, i + 4, i + 5);
				}
			}
		}
		return this;
	}

	/** A box with its edges eased, the radius chosen by its size (a table top's arris, a cabinet's corner). */
	bev(x: number, y: number, z: number, w: number, h: number, d: number): this {
		return this.rbox(x, y, z, w, h, d, Math.max(0.0015, Math.min(0.012, Math.min(w, h, d) * 0.18)));
	}

	/** A cylinder (or cone: r1 != r0) along Y from y0 to y1, centred on (x, z). */
	cyl(x: number, y0: number, y1: number, z: number, r0: number, r1 = r0, segments = 12, caps = true): this {
		const base = this.#count, slope = (r0 - r1) / (y1 - y0);
		segments = this.#sides(segments, Math.max(r0, r1));
		audit('few sides (cylinder)', segments < sidesFor(Math.max(r0, r1)));
		for (let i = 0; i <= segments; i++) {
			const a = (i / segments) * Math.PI * 2, c = Math.cos(a), s = Math.sin(a);
			this.vertex([x + c * r0, y0, z + s * r0], [c, slope, s], i / segments, 1);
			this.vertex([x + c * r1, y1, z + s * r1], [c, slope, s], i / segments, 0);
		}
		for (let i = 0; i < segments; i++) {
			const k = base + i * 2;
			this.#indices.push(k, k + 1, k + 3, k, k + 3, k + 2);
		}
		if (caps) {
			for (const [yy, rr, ny] of [[y1, r1, 1], [y0, r0, -1]] as const) {
				if (rr <= 0) continue;
				const c0 = this.vertex([x, yy, z], [0, ny, 0], 0.5, 0.5);
				for (let i = 0; i <= segments; i++) {
					const a = (i / segments) * Math.PI * 2;
					this.vertex([x + Math.cos(a) * rr, yy, z + Math.sin(a) * rr], [0, ny, 0], 0.5 + Math.cos(a) * 0.5, 0.5 + Math.sin(a) * 0.5);
				}
				for (let i = 0; i < segments; i++) {
					if (ny > 0) this.#indices.push(c0, c0 + i + 2, c0 + i + 1);
					else this.#indices.push(c0, c0 + i + 1, c0 + i + 2);
				}
			}
		}
		return this;
	}

	/** A tube of radius r along the points of `path` (round, smooth; ends open unless `caps`). */
	tube(path: V3[], r: number, segments = 6, caps = false): this {
		const base = this.#count, n = path.length;
		segments = this.#sides(segments, r);
		audit('few sides (tube)', segments < sidesFor(r));
		let up: V3 = [0, 1, 0];
		for (let i = 0; i < n; i++) {
			const a = path[Math.max(0, i - 1)], b = path[Math.min(n - 1, i + 1)];
			let t: V3 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
			const tl = Math.hypot(t[0], t[1], t[2]) || 1;
			t = [t[0] / tl, t[1] / tl, t[2] / tl];
			if (Math.abs(t[1]) > 0.99) up = [1, 0, 0];
			let side: V3 = [up[1] * t[2] - up[2] * t[1], up[2] * t[0] - up[0] * t[2], up[0] * t[1] - up[1] * t[0]];
			const sl = Math.hypot(side[0], side[1], side[2]) || 1;
			side = [side[0] / sl, side[1] / sl, side[2] / sl];
			const top: V3 = [t[1] * side[2] - t[2] * side[1], t[2] * side[0] - t[0] * side[2], t[0] * side[1] - t[1] * side[0]];
			up = top;
			for (let k = 0; k <= segments; k++) {
				const ang = (k / segments) * Math.PI * 2, c = Math.cos(ang), s = Math.sin(ang);
				const nn: V3 = [side[0] * c + top[0] * s, side[1] * c + top[1] * s, side[2] * c + top[2] * s];
				this.vertex([path[i][0] + nn[0] * r, path[i][1] + nn[1] * r, path[i][2] + nn[2] * r], nn, k / segments, i / (n - 1));
			}
		}
		const ring = segments + 1;
		for (let i = 0; i < n - 1; i++) for (let k = 0; k < segments; k++) {
			const q = base + i * ring + k;
			this.#indices.push(q, q + ring + 1, q + ring, q, q + 1, q + ring + 1);
		}
		if (caps) {
			for (const end of [0, n - 1]) {
				const c0 = this.#count;
				const o = path[end], q = path[end === 0 ? 1 : n - 2];
				const nrm: V3 = [o[0] - q[0], o[1] - q[1], o[2] - q[2]];
				const f = this.#f32;
				for (let k = 0; k < segments; k++) {
					const src = (base + end * ring + k) * 10;
					this.vertex([0, 0, 0], nrm);
					// (copy the ring's transformed position: the cap shares it)
					const dst = (this.#count - 1) * 10;
					f[dst] = f[src]; f[dst + 1] = f[src + 1]; f[dst + 2] = f[src + 2];
				}
				for (let k = 1; k < segments - 1; k++) {
					if (end === 0) this.#indices.push(c0, c0 + k + 1, c0 + k);
					else this.#indices.push(c0, c0 + k, c0 + k + 1);
				}
			}
		}
		return this;
	}

	/** A surface of revolution around the Y axis through (x, z): `profile` is [radius, y] from bottom to top.
	 *  A negative `uScale` runs the texture the other way round (so that print reads from outside). */
	lathe(x: number, z: number, profile: [number, number][], segments = 16, uScale = 1): this {
		const base = this.#count, n = profile.length;
		segments = this.#sides(segments, Math.max(...profile.map((q) => q[0])));
		audit('few sides (lathe)', segments < sidesFor(Math.max(...profile.map((q) => q[0]))));
		for (let i = 0; i < n; i++) {
			const a = profile[Math.max(0, i - 1)], b = profile[Math.min(n - 1, i + 1)];
			const dr = b[0] - a[0], dy = b[1] - a[1], l = Math.hypot(dr, dy) || 1;
			for (let k = 0; k <= segments; k++) {
				const ang = (k / segments) * Math.PI * 2, c = Math.cos(ang), s = Math.sin(ang);
				this.vertex([x + c * profile[i][0], profile[i][1], z + s * profile[i][0]], [(c * dy) / l, -dr / l, (s * dy) / l], (uScale < 0 ? 1 - k / segments : k / segments) * Math.abs(uScale), 1 - i / (n - 1));
			}
		}
		const ring = segments + 1;
		for (let i = 0; i < n - 1; i++) for (let k = 0; k < segments; k++) {
			const q = base + i * ring + k;
			this.#indices.push(q, q + ring, q + ring + 1, q, q + ring + 1, q + 1);
		}
		return this;
	}

	/** A sphere-ish blob: radii (rx, ry, rz), optionally pushed around by `bump(direction)` (a factor near 1). */
	blob(x: number, y: number, z: number, rx: number, ry: number, rz: number, segments = 12, bump?: (d: V3) => number, flipU = false): this {
		segments = this.#sides(segments, Math.max(rx, ry, rz));
		const base = this.#count, rings = Math.max(4, segments >> 1);
		audit('few sides (blob)', segments < sidesFor(Math.max(rx, ry, rz)));
		const at = (i: number, k: number): V3 => {
			const th = (i / rings) * Math.PI, ph = (k / segments) * Math.PI * 2;
			const d: V3 = [Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph)];
			const f = bump ? bump(d) : 1;
			return [x + d[0] * rx * f, y + d[1] * ry * f, z + d[2] * rz * f];
		};
		for (let i = 0; i <= rings; i++) for (let k = 0; k <= segments; k++) {
			const p = at(i, k);
			// The normal from neighbouring points (the bump moves it).
			const e = 0.35, a = at(i + e, k), b = at(i - e, k), c = at(i, k + e), d = at(i, k - e);
			const t1: V3 = [a[0] - b[0], a[1] - b[1], a[2] - b[2]], t2: V3 = [c[0] - d[0], c[1] - d[1], c[2] - d[2]];
			let n: V3 = [t2[1] * t1[2] - t2[2] * t1[1], t2[2] * t1[0] - t2[0] * t1[2], t2[0] * t1[1] - t2[1] * t1[0]];
			if (i === 0) n = [0, 1, 0];
			if (i === rings) n = [0, -1, 0];
			this.vertex(p, n, flipU ? 1 - k / segments : k / segments, i / rings);
		}
		const ring = segments + 1;
		for (let i = 0; i < rings; i++) for (let k = 0; k < segments; k++) {
			const q = base + i * ring + k;
			this.#indices.push(q, q + 1, q + ring + 1, q, q + ring + 1, q + ring);
		}
		return this;
	}

	/** A torus around the Y axis through (x, y, z): ring radius R, tube radius r. Rotate the builder for other axes. */
	torus(x: number, y: number, z: number, R: number, r: number, segments = 20, sides = 8): this {
		const base = this.#count;
		segments = this.#sides(segments, R);
		sides = this.#sides(sides, r);
		audit('few sides (torus)', segments < sidesFor(R) || sides < sidesFor(r));
		for (let i = 0; i <= segments; i++) {
			const a = (i / segments) * Math.PI * 2, ca = Math.cos(a), sa = Math.sin(a);
			for (let k = 0; k <= sides; k++) {
				const b = (k / sides) * Math.PI * 2, cb = Math.cos(b), sb = Math.sin(b);
				this.vertex([x + ca * (R + r * cb), y + r * sb, z + sa * (R + r * cb)], [ca * cb, sb, sa * cb], i / segments, k / sides);
			}
		}
		const ring = sides + 1;
		for (let i = 0; i < segments; i++) for (let k = 0; k < sides; k++) {
			const q = base + i * ring + k;
			this.#indices.push(q, q + 1, q + ring + 1, q, q + ring + 1, q + ring);
		}
		return this;
	}

	build(): Mesh {
		const vertices = this.#f32.buffer.slice(0, this.#count * VERTEX_BYTES) as ArrayBuffer;
		const f = this.#f32;
		const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
		for (let i = 0; i < this.#count; i++) for (let k = 0; k < 3; k++) {
			lo[k] = Math.min(lo[k], f[i * 10 + k]);
			hi[k] = Math.max(hi[k], f[i * 10 + k]);
		}
		const center: V3 = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
		let radius = 0;
		for (let i = 0; i < this.#count; i++)
			radius = Math.max(radius, Math.hypot(f[i * 10] - center[0], f[i * 10 + 1] - center[1], f[i * 10 + 2] - center[2]));
		return { vertices, indices: new Uint32Array(this.#indices), center, radius, min: lo as V3, max: hi as V3 };
	}
}

/** A seeded random number generator (mulberry32): the street is the same every time. */
export function rng(seed: number): () => number {
	let a = seed >>> 0;
	return () => {
		a = (a + 0x6d2b79f5) >>> 0;
		let t = a;
		t = Math.imul(t ^ (t >>> 15), t | 1);
		t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}
