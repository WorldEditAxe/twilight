// Triangle meshes built in code. One vertex format for everything that stands on the seabed (10 floats):
//
//   position.xyz   normal.xyz   params: (u, v, sway, occlusion)
//
// `v` runs from a colony's base (0) to its growing tips (1); `sway` is how far the water's surge moves the vertex
// (0: rock and stony coral, 1: the tip of a sea fan); `occlusion` is the ambient light the generator knows is lost
// (the inside of a thicket, the foot of a boulder).

import { add, basis, cross, normalize, scale, sub, type Vec3 } from '../math';

export const VERTEX_FLOATS = 10;
export const VERTEX_BYTES = VERTEX_FLOATS * 4;

export interface Mesh {
	vertices: Float32Array;
	indices: Uint32Array;
	/** Bounding sphere around the origin (the colony's foot), for culling. */
	radius: number;
}

export interface TubeOptions {
	sides: number;
	/** Radius at t = 0..1 along the path. */
	radius: (t: number) => number;
	/** params.y (growth) and sway at the start and the end. */
	v?: [number, number];
	sway?: [number, number];
	occlusion?: [number, number];
	/** Closes the end with a rounded tip. */
	cap?: boolean;
}

export class MeshBuilder {
	readonly data: number[] = [];
	readonly indices: number[] = [];

	get count(): number {
		return this.data.length / VERTEX_FLOATS;
	}

	vertex(p: Vec3, n: Vec3, u: number, v: number, sway: number, occlusion: number): number {
		this.data.push(p[0], p[1], p[2], n[0], n[1], n[2], u, v, sway, occlusion);
		return this.count - 1;
	}

	tri(a: number, b: number, c: number): void {
		this.indices.push(a, b, c);
	}

	quad(a: number, b: number, c: number, d: number): void {
		this.indices.push(a, b, c, a, c, d);
	}

	position(i: number): Vec3 {
		const o = i * VERTEX_FLOATS;
		return [this.data[o], this.data[o + 1], this.data[o + 2]];
	}

	/** A tube along `path` (a polyline), with rings that follow the path without twisting. */
	tube(path: Vec3[], o: TubeOptions): void {
		const n = path.length;
		const [v0, v1] = o.v ?? [0, 1], [s0, s1] = o.sway ?? [0, 0], [o0, o1] = o.occlusion ?? [1, 1];
		let tangent = normalize(sub(path[1], path[0]));
		let [side, up] = basis(tangent);
		let previous = -1;
		for (let i = 0; i < n; i++) {
			const t = i / (n - 1);
			const next = normalize(sub(path[Math.min(n - 1, i + 1)], path[Math.max(0, i - 1)]));
			// Parallel transport: carry the frame from the previous tangent to this one.
			side = normalize(sub(side, scale(next, side[0] * next[0] + side[1] * next[1] + side[2] * next[2])));
			up = cross(next, side);
			tangent = next;
			const r = o.radius(t);
			const first = this.count;
			for (let k = 0; k <= o.sides; k++) {
				const a = (k / o.sides) * Math.PI * 2;
				const dir = add(scale(side, Math.cos(a)), scale(up, Math.sin(a)));
				this.vertex(add(path[i], scale(dir, r)), dir, k / o.sides, v0 + (v1 - v0) * t, s0 + (s1 - s0) * t, o0 + (o1 - o0) * t);
			}
			if (previous >= 0) for (let k = 0; k < o.sides; k++) this.quad(previous + k, previous + k + 1, first + k + 1, first + k);
			previous = first;
		}
		if (o.cap) {
			const tip = this.vertex(add(path[n - 1], scale(tangent, o.radius(1) * 0.9)), tangent, 0.5, v1, s1, o1);
			for (let k = 0; k < o.sides; k++) this.tri(previous + k, previous + k + 1, tip);
		}
	}

	/** Replaces the normals of the vertices from `first` on by the area-weighted normals of their triangles. */
	smoothNormals(first = 0, firstIndex = 0): void {
		const d = this.data;
		for (let i = first; i < this.count; i++) d[i * VERTEX_FLOATS + 3] = d[i * VERTEX_FLOATS + 4] = d[i * VERTEX_FLOATS + 5] = 0;
		for (let i = firstIndex; i < this.indices.length; i += 3) {
			const [a, b, c] = [this.indices[i], this.indices[i + 1], this.indices[i + 2]];
			const n = cross(sub(this.position(b), this.position(a)), sub(this.position(c), this.position(a)));
			for (const v of [a, b, c]) {
				d[v * VERTEX_FLOATS + 3] += n[0];
				d[v * VERTEX_FLOATS + 4] += n[1];
				d[v * VERTEX_FLOATS + 5] += n[2];
			}
		}
		for (let i = first; i < this.count; i++) {
			const o = i * VERTEX_FLOATS + 3;
			const n = normalize([d[o], d[o + 1], d[o + 2]]);
			d[o] = n[0]; d[o + 1] = n[1]; d[o + 2] = n[2];
		}
	}

	build(): Mesh {
		let radius = 0;
		for (let i = 0; i < this.count; i++) {
			const p = this.position(i);
			radius = Math.max(radius, Math.hypot(p[0], p[1], p[2]));
		}
		return { vertices: new Float32Array(this.data), indices: new Uint32Array(this.indices), radius };
	}
}

/** All meshes in one vertex and one index buffer; each keeps its range. */
export interface MeshRange {
	firstIndex: number;
	indexCount: number;
	vertexOffset: number;
	radius: number;
}

export function pack(meshes: Mesh[]): { vertices: Float32Array; indices: Uint32Array; ranges: MeshRange[] } {
	const vertices = new Float32Array(meshes.reduce((n, m) => n + m.vertices.length, 0));
	const indices = new Uint32Array(meshes.reduce((n, m) => n + m.indices.length, 0));
	const ranges: MeshRange[] = [];
	let v = 0, i = 0;
	for (const m of meshes) {
		vertices.set(m.vertices, v);
		indices.set(m.indices, i);
		ranges.push({ firstIndex: i, indexCount: m.indices.length, vertexOffset: v / VERTEX_FLOATS, radius: m.radius });
		v += m.vertices.length;
		i += m.indices.length;
	}
	return { vertices, indices, ranges };
}
