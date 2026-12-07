// What moves: leaves coming down from the trees, leaves riding the current, trout holding in the pools, a flock of
// birds over the valley, dragonflies over the water. Each is one small mesh drawn many times; the instances are a
// fixed list of random numbers, and the vertex shaders (shaders/drift.vert, shaders/creature.vert) turn those and
// the time into positions, so nothing is simulated or uploaded per frame.

import { GL_ARRAY_BUFFER, GL_STATIC_DRAW, GL_TRIANGLES } from '@worldeditaxe/twilight-web';
import { INSTANCE_FLOATS, Mesh, type GL, type Program } from './gl';
import { MeshBuilder, tube, type Ring } from './mesh';
import { Random, type Vec3 } from './math';
import { channelDepth, RIFFLES, riverHalfWidth, riverX, waterLevel, Z_MAX, Z_MIN } from './world';

interface Flock {
	mesh: Mesh;
	vao: number;
	buffer: number;
	count: number;
}

function leafQuad(): MeshBuilder {
	const b = new MeshBuilder();
	// A leaf: 2 x 2 quads, a little cupped. uv covers one atlas tile's width; the vertex shader picks the species.
	for (let j = 0; j <= 2; j++) for (let i = 0; i <= 2; i++) {
		const x = i / 2 - 0.5, z = j / 2 - 0.5;
		b.vertex([x, 0.22 * (x * x + z * z * 0.5), -z], [-0.6 * x, 1, 0.3 * z], i / 8, (j / 2) * 0.2499, 0, 0, 1, 0.5);
	}
	for (let j = 0; j < 2; j++) for (let i = 0; i < 2; i++) {
		const a = j * 3 + i;
		b.quad(a, a + 1, a + 4, a + 3);
	}
	return b;
}

function fish(): MeshBuilder {
	const b = new MeshBuilder();
	// A trout, head towards +X, one unit long: a spindle, flattened from the sides, and a tail fin.
	const rings: Ring[] = [];
	for (let i = 0; i <= 12; i++) {
		const u = i / 12, x = 0.45 - u * 0.8;
		const r = 0.004 + 0.105 * Math.pow(Math.sin(Math.PI * Math.pow(u * 0.96 + 0.02, 0.62)), 0.9) * (1 - 0.35 * u);
		rings.push({ centre: [x, 0, 0], radius: r, axis: [-1, 0, 0], v: u, extra: [Math.max(0, u - 0.15), 0, 0, 0] });
	}
	tube(b, rings, 10, 1, (angle) => 1 / Math.hypot(Math.cos(angle) / 0.52, Math.sin(angle)));
	const fin = (points: Vec3[], bend: number): void => {
		const ids = points.map((p) => b.vertex(p, [0, 0, 1], 0, 1.5, bend + Math.max(0, -p[0] - 0.35), 0, 0, 0));
		for (let i = 1; i < ids.length - 1; i++) {
			b.triangle(ids[0], ids[i], ids[i + 1]);
			b.triangle(ids[0], ids[i + 1], ids[i]);
		}
	};
	fin([[-0.33, 0, 0], [-0.52, 0.12, 0], [-0.47, 0, 0], [-0.52, -0.12, 0]], 0.5);
	fin([[0.05, 0.08, 0], [-0.1, 0.16, 0], [-0.16, 0.08, 0]], 0.2);
	return b;
}

function bird(): MeshBuilder {
	const b = new MeshBuilder();
	const rings: Ring[] = [];
	for (let i = 0; i <= 6; i++) {
		const u = i / 6;
		rings.push({ centre: [0.2 - u * 0.42, 0, 0], radius: 0.005 + 0.05 * Math.sin(Math.PI * Math.pow(u, 0.7)), axis: [-1, 0, 0], v: u, extra: [0, 0, 0, 0] });
	}
	tube(b, rings, 6, 1);
	// Wings: extra.y is the side (+1 / -1), extra.z how far out along the wing; the shader flaps them.
	for (const side of [1, -1]) {
		const at = (x: number, d: number): number => b.vertex([x, 0.01, side * d], [0, 1, 0], 0, 0, 0, side, d / 0.5, 0);
		const a = at(0.09, 0.03), c = at(-0.1, 0.03), d = at(-0.06, 0.3), e = at(0.05, 0.28), f = at(-0.04, 0.5);
		for (const [i, j, k] of [[a, c, d], [a, d, e], [e, d, f]]) {
			b.triangle(i, j, k);
			b.triangle(i, k, j);
		}
	}
	return b;
}

function dragonfly(): MeshBuilder {
	const b = new MeshBuilder();
	const rings: Ring[] = [];
	for (let i = 0; i <= 5; i++) {
		const u = i / 5;
		rings.push({ centre: [0.25 - u, 0, 0], radius: u < 0.3 ? 0.035 + 0.03 * Math.sin((Math.PI * u) / 0.3) : 0.022 * (1.2 - u), axis: [-1, 0, 0], v: u, extra: [0, 0, 0, 0] });
	}
	tube(b, rings, 5, 1);
	for (const side of [1, -1]) for (const x of [0.12, 0.0]) {
		const at = (dx: number, d: number): number => b.vertex([x + dx, 0.03, side * d], [0, 1, 0], 0, 0, 0, side * (x > 0.05 ? 1 : 1.3), d / 0.55, 1);
		const a = at(0.03, 0.02), c = at(-0.05, 0.02), d = at(-0.09, 0.55), e = at(0.02, 0.55);
		b.triangle(a, c, d); b.triangle(a, d, e); b.triangle(a, d, c); b.triangle(a, e, d);
	}
	return b;
}

export class Life {
	private readonly flocks: Record<string, Flock> = {};

	constructor(private readonly gl: GL) {
		const random = new Random(9);
		const seeds = (count: number, fill: (i: number) => number[]): Float32Array => {
			const data = new Float32Array(count * INSTANCE_FLOATS);
			for (let i = 0; i < count; i++) data.set(fill(i), i * INSTANCE_FLOATS);
			return data;
		};
		const r = (): number => random.next();
		// Leaves in the air and on the water: eight random numbers each.
		this.add('falling', leafQuad(), seeds(1400, () => [r(), r(), r(), r(), r(), r(), r(), r()]));
		this.add('floating', leafQuad(), seeds(1500, () => [r(), r(), r(), r(), r(), r(), r(), r()]));
		// Trout: a place to hold (where the water is deep enough), a size, a tempo. They face upstream.
		this.add('fish', fish(), seeds(70, () => {
			for (;;) {
				const z = Z_MIN + 20 + r() * (Z_MAX - Z_MIN - 40);
				if (channelDepth(z) < 0.5 || RIFFLES.some((f) => Math.abs(z - f.z) < f.length)) continue;
				const s = (r() * 2 - 1) * riverHalfWidth(z) * 0.45, depth = channelDepth(z);
				return [riverX(z) + s, waterLevel(z) - depth * (0.45 + 0.3 * r()), z, 0.22 + 0.2 * r(), r(), r(), r(), r()];
			}
		}));
		// Birds: places in a loose flock, and their own wing beat.
		this.add('birds', bird(), seeds(14, (i) => [(i % 5) * 3.2 + r() * 2, r() * 5 + (i % 3) * 1.5, Math.floor(i / 5) * 3.5 + r() * 2, 0.9 + 0.5 * r(), r(), r(), r(), r()]));
		// Dragonflies: a beat of the river each patrols.
		this.add('dragonflies', dragonfly(), seeds(26, () => {
			const z = Z_MIN + 30 + r() * (Z_MAX - Z_MIN - 60);
			return [riverX(z) + (r() * 2 - 1) * riverHalfWidth(z), waterLevel(z) + 0.35 + 0.9 * r(), z, 0.075 + 0.02 * r(), r(), r(), r(), r()];
		}));
	}

	private add(name: string, builder: MeshBuilder, instances: Float32Array): void {
		const gl = this.gl, mesh = new Mesh(gl, builder.build());
		const [buffer] = gl.glGenBuffers(1);
		gl.glBindBuffer(GL_ARRAY_BUFFER, buffer);
		gl.glBufferData(GL_ARRAY_BUFFER, instances.byteLength, instances, GL_STATIC_DRAW);
		this.flocks[name] = { mesh, buffer, vao: mesh.instancedVao(buffer), count: instances.length / INSTANCE_FLOATS };
	}

	/** Into the G-buffer. `leaves` is drift.vert + foliage.frag, `creatures` creature.vert + creature.frag. */
	draw(leaves: Program, creatures: Program, high: boolean): number {
		const gl = this.gl;
		let triangles = 0;
		const go = (name: string, share = 1): void => {
			const f = this.flocks[name], n = Math.ceil(f.count * share);
			gl.glBindVertexArray(f.vao);
			gl.glDrawElementsInstanced(GL_TRIANGLES, f.mesh.count, f.mesh.indexType, 0, n);
			triangles += (f.mesh.count / 3) * n;
		};
		leaves.use();
		gl.glUniform4f(leaves.loc('uFoliage'), 0.62, 0.22, 0, 0.8);
		gl.glUniform1i(leaves.loc('uDrift'), 0);
		go('falling', high ? 1 : 0.5);
		gl.glUniform1i(leaves.loc('uDrift'), 1);
		go('floating', high ? 1 : 0.6);
		creatures.use();
		['fish', 'birds', 'dragonflies'].forEach((name, kind) => {
			gl.glUniform1i(creatures.loc('uCreature'), kind);
			go(name);
		});
		return triangles;
	}

	dispose(): void {
		const gl = this.gl;
		for (const f of Object.values(this.flocks)) {
			f.mesh.dispose();
			gl.glDeleteBuffers(1, [f.buffer]);
			gl.glDeleteVertexArrays(1, [f.vao]);
		}
	}
}
