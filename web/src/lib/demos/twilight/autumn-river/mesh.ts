// Building meshes by hand: a list of vertices (position, normal, uv and four more numbers the shaders give a meaning)
// and triangles; tubes for trunks and branches; subdivided spheres for stones.

import { VERTEX_FLOATS, type MeshData } from './gl';
import { cross3, normalize3, sub3, type Vec3 } from './math';

export class MeshBuilder {
	private readonly vertices: number[] = [];
	private readonly indices: number[] = [];

	get vertexCount(): number {
		return this.vertices.length / VERTEX_FLOATS;
	}
	get triangleCount(): number {
		return this.indices.length / 3;
	}

	vertex(p: Vec3, n: Vec3, u: number, v: number, e0 = 0, e1 = 0, e2 = 0, e3 = 1): number {
		this.vertices.push(p[0], p[1], p[2], n[0], n[1], n[2], u, v, e0, e1, e2, e3);
		return this.vertices.length / VERTEX_FLOATS - 1;
	}
	triangle(a: number, b: number, c: number): void {
		this.indices.push(a, b, c);
	}
	quad(a: number, b: number, c: number, d: number): void {
		this.indices.push(a, b, c, a, c, d);
	}
	build(): MeshData {
		return { vertices: new Float32Array(this.vertices), indices: new Uint32Array(this.indices) };
	}
}

export interface Ring {
	centre: Vec3;
	radius: number;
	/** Along the tube here (unit). */
	axis: Vec3;
	/** Texture v, and the four extra numbers of the ring's vertices. */
	v: number;
	extra: [number, number, number, number];
}

/** A tube through `rings` with `sides` faces around, textured `wraps` times around. Normals point outwards. */
export function tube(builder: MeshBuilder, rings: Ring[], sides: number, wraps: number, shape?: (angle: number, ring: number) => number): void {
	// A side vector carried along the tube without twisting.
	let side: Vec3 = normalize3(cross3(rings[0].axis, Math.abs(rings[0].axis[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]));
	let previous = -1;
	for (let r = 0; r < rings.length; r++) {
		const ring = rings[r];
		const up = normalize3(cross3(side, ring.axis));
		side = normalize3(cross3(ring.axis, up));
		const first = builder.vertexCount;
		for (let i = 0; i <= sides; i++) {
			const a = (i / sides) * Math.PI * 2, c = Math.cos(a), s = Math.sin(a);
			const k = ring.radius * (shape ? shape(a, r) : 1);
			const n: Vec3 = [side[0] * c + up[0] * s, side[1] * c + up[1] * s, side[2] * c + up[2] * s];
			builder.vertex([ring.centre[0] + n[0] * k, ring.centre[1] + n[1] * k, ring.centre[2] + n[2] * k], n, (i / sides) * wraps, ring.v, ...ring.extra);
		}
		if (previous >= 0) for (let i = 0; i < sides; i++) builder.quad(previous + i, first + i, first + i + 1, previous + i + 1);
		previous = first;
	}
}

/** A sphere of 20 * 4^level triangles whose points are moved by `shape` (given the unit direction, returns the point).
 *  Normals are computed from the result, smooth. */
export function blob(builder: MeshBuilder, level: number, shape: (direction: Vec3) => Vec3, extra: (p: Vec3, n: Vec3) => [number, number, number, number]): void {
	const t = (1 + Math.sqrt(5)) / 2;
	let points: Vec3[] = ([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]] as Vec3[]).map(normalize3);
	let faces = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
	for (let l = 0; l < level; l++) {
		const middle = new Map<number, number>();
		const mid = (a: number, b: number): number => {
			const key = a < b ? a * 100000 + b : b * 100000 + a;
			let m = middle.get(key);
			if (m === undefined) {
				m = points.length;
				points.push(normalize3([points[a][0] + points[b][0], points[a][1] + points[b][1], points[a][2] + points[b][2]]));
				middle.set(key, m);
			}
			return m;
		};
		const next: number[][] = [];
		for (const [a, b, c] of faces) {
			const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
			next.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
		}
		faces = next;
	}
	const shaped = points.map(shape);
	const normals: Vec3[] = shaped.map(() => [0, 0, 0]);
	for (const [a, b, c] of faces) {
		const n = cross3(sub3(shaped[b], shaped[a]), sub3(shaped[c], shaped[a]));
		for (const i of [a, b, c]) {
			normals[i][0] += n[0]; normals[i][1] += n[1]; normals[i][2] += n[2];
		}
	}
	const base = builder.vertexCount;
	shaped.forEach((p, i) => {
		const n = normalize3(normals[i]);
		builder.vertex(p, n, 0, 0, ...extra(p, n));
	});
	for (const [a, b, c] of faces) builder.triangle(base + a, base + b, base + c);
}
