// Everything placed many times. Each kind of thing (a species of tree, a boulder, a fern...) has meshes at several
// levels of detail and a list of instances sorted into square cells of ground. Every frame the cells in view are
// gathered into one buffer per level of detail and drawn with a single instanced call each; the same is done for
// each shadow cascade.

import { GL_ARRAY_BUFFER, GL_TRIANGLES } from '@worldeditaxe/twilight-web';
import { createInstanceBuffer, INSTANCE_FLOATS, Mesh, type GL, type MeshData, type Program } from './gl';
import { hash2, noise2, quatAxisAngle, quatBetween, quatMul, Random, smoothstep, type Quat, type Vec3 } from './math';
import { boulder, cobble, fallenLeaf, fern, grass, log, stump } from './props';
import type { Terrain } from './terrain';
import { MATERIAL } from './textures';
import { createTree, SPECIES, TREE_LEAVES, TREE_SHADOW_FAR, TREE_SHADOW_NEAR, type TreeModel } from './trees';
import { bankDistance, FALLS, meadow, RIFFLES, riverHalfWidth, riverX, Z_MAX, Z_MIN } from './world';

const CELL = 12;
/** Trees nearer than NEAR_NEAR are drawn as single leaves, beyond NEAR_FAR as cards, in between as both, cross-fading. */
const NEAR_NEAR = 11, NEAR_FAR = 15;

/** One mesh of a kind (a tree has two: wood and leaves) at each level of detail, and how it is shaded. */
interface Part {
	lods: Mesh[];
	program: 'solid' | 'foliage';
	/** uSolid or uFoliage (see the fragment shaders). */
	material: [number, number, number, number];
	/** Wind response (0: none), and 1 when the mesh is leaf cards. */
	wind: number;
	cards: boolean;
}

interface Cell {
	first: number;
	count: number;
	centre: Vec3;
	radius: number;
}

/** A buffer of instances chosen for one view (the camera or a shadow cascade), per level of detail. */
interface Batch {
	data: Float32Array[];
	count: number[];
	buffer: number[];
	capacity: number[];
	/** What was chosen, per level of detail: a hash of the instances' indices in order (two 32-bit halves), and what
	 *  the buffer on the GPU holds (the same, with its count). An unchanged choice is not uploaded again. */
	sig: Int32Array;
	uploaded: Int32Array;
	/** Vertex arrays: [part][lod]. */
	vaos: number[][];
}

export interface Kind {
	name: string;
	parts: Part[];
	/** Beyond these distances the next level of detail is used. */
	lodDistance: number[];
	/** Not drawn beyond this; it shrinks into the ground over the last `fade` metres. */
	maxDistance: number;
	fade: number;
	/** Choose the level of detail per instance (trees) rather than per cell. */
	perInstance: boolean;
	/** Cascades it casts shadows into (0: none, 3: all), and the level of detail drawn into each. */
	shadowCascades: number;
	shadowLod: number[];
	/** A level of detail for the nearest instances only (single leaves instead of cards), cross-faded with level 0; -1: none. */
	nearLod: number;
	/** Size of the largest instance, for culling. */
	radius: number;
	/** Side of the square cells of ground its instances are sorted into (metres). */
	cell: number;
	/** Roughly how near the eye its nearest instances come (metres): orders the drawing. */
	nearest: number;
	instances: Float32Array;
	cells: Cell[];
	batches: Batch[];
}

export interface View {
	planes: Float32Array;
	eye: Vec3;
}

function sphereOutside(planes: Float32Array, c: Vec3, r: number): boolean {
	for (let p = 0; p < planes.length; p += 4) if (planes[p] * c[0] + planes[p + 1] * c[1] + planes[p + 2] * c[2] + planes[p + 3] < -r) return true;
	return false;
}

/** Collects instances while the valley is being planted. */
class Planter {
	readonly data: number[] = [];
	add(x: number, y: number, z: number, scale: number, q: Quat, own: number): void {
		const s = q[3] < 0 ? -1 : 1;
		this.data.push(x, y, z, scale, q[0] * s, q[1] * s, q[2] * s, own);
	}
}

const yaw = (angle: number): Quat => quatAxisAngle([0, 1, 0], angle);

export class Scatter {
	readonly kinds: Kind[] = [];
	triangles = 0;
	draws = 0;
	/** Trunks, for the free camera to walk around: x, z, radius. */
	readonly trunks: number[] = [];
	/** What someone on foot has to walk around as well: boulders and stumps (x, z, radius), fallen logs (x, z of both ends, radius). */
	readonly stones: number[] = [];
	readonly logs: number[] = [];
	/** Development: draw only what this accepts. */
	filter: ((kind: string, part: number, lod: number) => boolean) | null = null;

	constructor(private readonly gl: GL, private readonly terrain: Terrain) {}

	private addKind(name: string, parts: { lods: MeshData[]; program: 'solid' | 'foliage'; material: [number, number, number, number]; wind?: number; cards?: boolean }[], planter: Planter, options: Partial<Kind> & { lodDistance: number[]; maxDistance: number; radius: number }): void {
		const gl = this.gl;
		const raw = new Float32Array(planter.data);
		const size = options.cell ?? CELL;
		const n = raw.length / INSTANCE_FLOATS;
		// Sort the instances by cell, so that a cell is one contiguous run.
		const key = (i: number): number => Math.floor(raw[i * 8] / size + 4096) * 8192 + Math.floor(raw[i * 8 + 2] / size + 4096);
		const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => key(a) - key(b));
		const instances = new Float32Array(raw.length);
		const cells: Cell[] = [];
		let cell: Cell | null = null, cellKey = -1, minY = 0, maxY = 0;
		order.forEach((from, to) => {
			instances.set(raw.subarray(from * 8, from * 8 + 8), to * 8);
			const k = key(from), y = raw[from * 8 + 1];
			if (k !== cellKey) {
				cellKey = k;
				cell = { first: to, count: 0, centre: [(Math.floor(k / 8192) - 4096 + 0.5) * size, y, ((k % 8192) - 4096 + 0.5) * size], radius: 0 };
				cells.push(cell);
				minY = maxY = y;
			}
			cell!.count++;
			minY = Math.min(minY, y);
			maxY = Math.max(maxY, y);
			cell!.centre[1] = (minY + maxY) / 2;
			cell!.radius = Math.hypot(size * 0.71, (maxY - minY) / 2) + options.radius;
		});
		// Every field named, always in this order: all kinds share one shape, which keeps select()'s loops fast.
		this.kinds.push({
			name,
			parts: parts.map((p) => ({ lods: p.lods.map((m) => new Mesh(gl, m)), program: p.program, material: p.material, wind: p.wind ?? 0, cards: p.cards ?? false })),
			lodDistance: options.lodDistance,
			maxDistance: options.maxDistance,
			fade: options.fade ?? 0,
			perInstance: options.perInstance ?? false,
			shadowCascades: options.shadowCascades ?? 0,
			shadowLod: options.shadowLod ?? [],
			nearLod: options.nearLod ?? -1,
			radius: options.radius,
			cell: size,
			nearest: options.nearest ?? 0,
			instances, cells, batches: []
		});
	}

	/** Makes the meshes and decides where everything stands. `progress` is called between kinds (0..1). */
	async plant(progress: (fraction: number) => Promise<void>): Promise<void> {
		const terrain = this.terrain;
		const random = new Random(20261126);
		const ground = (x: number, z: number): number => terrain.heightAt(x, z);
		const upright = (x: number, z: number, lean: number): Quat => {
			// Standing on a slope: mostly upright, a little with the ground.
			const n = terrain.normalAt(x, z);
			return quatMul(quatBetween([0, 1, 0], [n[0] * lean, Math.sqrt(1 - lean * lean * (n[0] * n[0] + n[2] * n[2])), n[2] * lean]), yaw(random.next() * 6.283));
		};
		const tumbled = (): Quat => quatMul(quatAxisAngle(random.unitVector(), random.next() * 6.283), yaw(0));

		// -- trees ------------------------------------------------------------------------------------------------------
		const models: { model: TreeModel; planter: Planter }[] = [];
		const variants: [string, number][] = [['maple', 11], ['maple', 23], ['birch', 5], ['birch', 17], ['oak', 3], ['oak', 29], ['sapling', 7], ['sapling', 13]];
		for (const [name, seed] of variants) {
			models.push({ model: createTree(SPECIES[name], seed), planter: new Planter() });
			await progress(0.05 + 0.4 * (models.length / variants.length));
		}
		const SPACING = 5.2;
		for (let gz = -250; gz < 250; gz += SPACING) for (let gx = -230; gx < 230; gx += SPACING) {
			const z = gz + random.next() * SPACING, x = riverX(z) + gx + random.next() * SPACING;
			const e = bankDistance(x, z);
			const open = meadow(x, z);
			let chance = e < 1.6 ? 0 : e < 5 ? 0.4 : 0.8;
			chance *= 1 - 0.8 * open;
			// Thinner far up the sides, where the ground itself is painted as forest.
			chance *= 1 - 0.55 * smoothstep(120, 220, e);
			if (random.next() > chance) continue;
			// Stands: birches like the banks and the light, oaks the slopes, maples everywhere.
			const stand = noise2(x * 0.02 + 50, z * 0.02 + 9);
			const pick = random.next() + (stand - 0.5) * 0.9;
			const birch = e < 12 ? 0.42 : 0.24;
			const which = (pick < birch ? 2 : pick < birch + 0.3 ? 4 : 0) + random.int(2);
			const { model, planter } = models[which];
			const scale = (0.72 + 0.55 * random.next()) * (e < 4 ? 0.8 : 1);
			planter.add(x, ground(x, z), z, scale, upright(x, z, 0.25), Math.min(0.999, Math.max(0, 0.5 + 0.42 * random.bell() + (stand - 0.5) * 0.5)));
			if (Math.abs(z) < Z_MAX + 10) this.trunks.push(x, z, model.trunk * scale);
		}
		for (let gz = -170; gz < 170; gz += 3.6) for (let gx = -70; gx < 70; gx += 3.6) {
			const z = gz + random.next() * 3.6, x = riverX(z) + gx + random.next() * 3.6;
			const e = bankDistance(x, z);
			if (e < 1.0 || random.next() > 0.3 + 0.2 * noise2(x * 0.05, z * 0.05)) continue;
			models[6 + random.int(2)].planter.add(x, ground(x, z), z, 0.5 + 0.9 * random.next(), upright(x, z, 0.4), random.next());
		}
		models.forEach(({ model, planter }, i) => {
			const s = model.species, small = s.name === 'sapling';
			this.addKind(`${s.name} ${i & 1}`, [
				{ lods: model.lods.map((l) => l.wood), program: 'solid', material: [s.bark, 1, 0.12, 1], wind: s.height },
				{ lods: model.lods.map((l) => l.leaves), program: 'foliage', material: [s.hue, s.leafSpread, 0, s.treeSpread], wind: s.height, cards: true }
			], planter, {
				lodDistance: small ? [11, 28, 55] : [18, 46, 96], maxDistance: small ? 150 : 1e9, fade: small ? 30 : 0, perInstance: true,
				shadowCascades: 3, shadowLod: [TREE_SHADOW_NEAR, TREE_SHADOW_NEAR, TREE_SHADOW_FAR], nearLod: TREE_LEAVES, radius: model.height * 1.35
			});
		});
		// The far hills: the same trees as a handful of large cards each, too far to tell from the real thing.
		const far = models.slice(0, 6).map(() => new Planter());
		for (let gz = -640; gz < 640; gz += 8.5) for (let gx = -640; gx < 640; gx += 8.5) {
			const z = gz + random.next() * 8.5, x = riverX(z) + gx + random.next() * 8.5;
			const e = bankDistance(x, z);
			if ((e < 226 && Math.abs(z) < 250) || random.next() > 0.8) continue;
			const stand = noise2(x * 0.02 + 50, z * 0.02 + 9);
			const pick = random.next() + (stand - 0.5) * 0.9;
			const which = (pick < 0.24 ? 2 : pick < 0.54 ? 4 : 0) + random.int(2);
			far[which].add(x, ground(x, z), z, 0.9 + 0.6 * random.next(), yaw(random.next() * 6.283), Math.min(0.999, Math.max(0, 0.5 + 0.42 * random.bell() + (stand - 0.5) * 0.5)));
		}
		far.forEach((planter, i) => {
			const { model } = models[i], s = model.species;
			this.addKind(`far ${s.name} ${i & 1}`, [{ lods: [model.far], program: 'foliage', material: [s.hue, s.leafSpread, 0, s.treeSpread], cards: true }], planter,
				// Sparse and only ever seen whole, at one level of detail: large cells (fewer to test each frame) cull as well.
				{ lodDistance: [], maxDistance: 1e9, radius: model.height * 1.6, cell: 48, nearest: 200 });
		});
		await progress(0.5);

		// -- stones -----------------------------------------------------------------------------------------------------
		const boulders = [new Planter(), new Planter(), new Planter()];
		const rock = (x: number, z: number, r: number, sink: number): void => {
			if (terrain.normalAt(x, z)[1] < 0.8) return;                       // not on a rock face: it would hang in the air
			if (r > 0.42) this.stones.push(x, z, r * 0.82);
			boulders[random.int(3)].add(x, ground(x, z) + r * (0.35 - sink), z, r, quatMul(yaw(random.next() * 6.283), quatAxisAngle([1, 0, 0], random.signed() * 0.35)), random.next());
		};
		// At the falls the ledge itself is bedrock (the terrain); stones lie on its shoulders and tumbled below each step.
		for (const f of FALLS) {
			const hw = riverHalfWidth(f.z);
			for (let i = 0; i < 26; i++) {
				const side = i & 1 ? 1 : -1, z = f.z + random.signed() * 2.2, s = side * (hw + 0.3 + 3.2 * random.next() * random.next());
				rock(riverX(z) + s, z, 0.4 + 0.8 * random.next(), 0.4);
			}
			for (let i = 0; i < 22; i++) {
				const z = f.z + f.length * 0.5 + 0.5 + random.next() * 3.4, s = random.signed() * (hw + 0.5);
				rock(riverX(z) + s, z, 0.25 + 0.5 * random.next() * random.next(), 0.45);
			}
		}
		for (const r of RIFFLES) for (let i = 0; i < 42; i++) {
			const z = r.z + random.signed() * r.length * 0.6, s = random.signed() * (riverHalfWidth(z) + 0.5);
			rock(riverX(z) + s, z, 0.22 + 0.5 * random.next() * random.next(), 0.25);
		}
		for (let z = Z_MIN - 60; z < Z_MAX + 60; z += 1.1) {
			// Along the banks and here and there in the stream.
			if (random.next() < 0.5) {
				const side = random.next() < 0.5 ? -1 : 1, s = side * (riverHalfWidth(z) + random.signed() * 1.6);
				rock(riverX(z) + s, z, 0.25 + 0.8 * random.next() * random.next(), 0.3);
			}
			if (random.next() < 0.1) rock(riverX(z) + random.signed() * riverHalfWidth(z) * 0.8, z, 0.3 + 0.5 * random.next(), 0.3);
		}
		for (let i = 0; i < 520; i++) {
			// Mossy boulders in the forest.
			const z = Z_MIN - 40 + random.next() * (Z_MAX - Z_MIN + 80), x = riverX(z) + random.signed() * 110;
			if (bankDistance(x, z) > 2.5) rock(x, z, 0.4 + 1.5 * random.next() * random.next(), 0.35);
		}
		boulders.forEach((planter, i) => this.addKind(`boulder ${i}`, [{ lods: boulder(40 + i * 7), program: 'solid', material: [MATERIAL.rock, 0, 0.5, 0.45] }], planter,
			{ lodDistance: [10, 30], maxDistance: 260, fade: 40, shadowCascades: 3, shadowLod: [2, 2, 2], radius: 2.4 }));

		const cobbles = [new Planter(), new Planter(), new Planter()];
		for (let z = Z_MIN - 30; z < Z_MAX + 30; z += 0.45) {
			const hw = riverHalfWidth(z), cx = riverX(z);
			for (let k = 0; k < 6; k++) {
				const s = random.signed() * (hw + 1.4), x = cx + s, zz = z + random.next() * 0.45;
				const r = 0.05 + 0.2 * random.next() * random.next();
				cobbles[random.int(3)].add(x, ground(x, zz) + r * 0.12, zz, r, tumbled(), random.next());
			}
		}
		cobbles.forEach((planter, i) => this.addKind(`cobble ${i}`, [{ lods: cobble(80 + i * 5), program: 'solid', material: [MATERIAL.rock, 0, 0.0, 1.3] }], planter,
			{ lodDistance: [7, 22], maxDistance: 70, fade: 20, radius: 0.4 }));
		await progress(0.6);

		// -- dead wood --------------------------------------------------------------------------------------------------
		const logs = [new Planter(), new Planter()], stumps = new Planter();
		const lay = (x: number, z: number, turn: number, which: number): void => {
			// Lie along the ground: tilt to follow the slope between the two ends.
			const length = which ? 4.2 : 7.5, dx = Math.cos(turn), dz = -Math.sin(turn);
			const y0 = ground(x, z), y1 = ground(x + dx * length, z + dz * length);
			this.logs.push(x, z, x + dx * length, z + dz * length, which ? 0.3 : 0.38);
			const tilt = Math.atan2(y1 - y0, length);
			logs[which].add(x, y0 - 0.06, z, 1, quatMul(yaw(turn), quatAxisAngle([0, 0, 1], tilt)), random.next());
		};
		// A few placed by hand: one fallen across the pool below the falls, one in the riffle, one on the bank by the first shot.
		lay(riverX(-17) - 7.2, -17.5, 0.35, 0);
		lay(riverX(26) + 1.5, 27, 2.2, 1);
		lay(riverX(8) + 5.6, 9, 1.3, 1);
		lay(riverX(-60) - 6.5, -62, -0.5, 0);
		for (let i = 0; i < 90; i++) {
			const z = Z_MIN - 20 + random.next() * (Z_MAX - Z_MIN + 40), x = riverX(z) + random.signed() * 70;
			if (bankDistance(x, z) < 3) continue;
			if (random.next() < 0.6) lay(x, z, random.next() * 6.283, random.int(2));
			else {
				const size = 0.7 + 0.7 * random.next();
				this.stones.push(x, z, 0.45 * size);
				stumps.add(x, ground(x, z), z, size, upright(x, z, 0.5), random.next());
			}
		}
		this.addKind('log long', [{ lods: log(3, 7.5, 0.3), program: 'solid', material: [MATERIAL.barkOak, 1, 0.45, 1] }], logs[0], { lodDistance: [22, 60], maxDistance: 220, fade: 30, shadowCascades: 3, shadowLod: [1, 2, 2], radius: 8 });
		this.addKind('log short', [{ lods: log(8, 4.2, 0.22), program: 'solid', material: [MATERIAL.barkMaple, 1, 0.45, 1] }], logs[1], { lodDistance: [22, 60], maxDistance: 220, fade: 30, shadowCascades: 3, shadowLod: [1, 2, 2], radius: 5 });
		this.addKind('stump', [{ lods: stump(4), program: 'solid', material: [MATERIAL.barkOak, 1, 0.5, 1] }], stumps, { lodDistance: [24], maxDistance: 160, fade: 30, shadowCascades: 2, shadowLod: [1, 1], radius: 1.2 });
		await progress(0.68);

		// -- ferns, grass ---------------------------------------------------------------------------------------------------
		const ferns = [new Planter(), new Planter()];
		for (let z = Z_MIN - 12; z < Z_MAX + 12; z += 0.8) for (let s = -46; s < 46; s += 0.8) {
			const x = riverX(z) + s + random.next() * 0.8, zz = z + random.next() * 0.8;
			const e = bankDistance(x, zz);
			if (e < 0.7) continue;
			const patch = noise2(x * 0.09 + 80, zz * 0.09 + 4) + 0.35 * noise2(x * 0.4, zz * 0.4);
			if (patch < 0.72 || random.next() > 0.5) continue;
			ferns[random.int(2)].add(x, ground(x, zz), zz, 0.6 + 0.8 * random.next(), upright(x, zz, 0.8), random.next());
		}
		// Ferns are green, yellowing: low on autumn's scale.
		ferns.forEach((planter, i) => this.addKind(`fern ${i}`, [{ lods: fern(60 + i), program: 'foliage', material: [0.16, 0.14, 0, 0.5], wind: 0.7, cards: true }], planter,
			{ lodDistance: [16], maxDistance: 75, fade: 18, shadowCascades: 1, shadowLod: [1], radius: 1.4 }));

		const grasses = [new Planter(), new Planter(), new Planter()];
		for (let z = Z_MIN - 10; z < Z_MAX + 10; z += 0.3) for (let s = -48; s < 48; s += 0.3) {
			const hw = riverHalfWidth(z);
			if (Math.abs(s) < hw + 0.2) { s = hw + 0.2; }
			const x = riverX(z) + s + random.next() * 0.3, zz = z + random.next() * 0.3;
			const m = meadow(x, zz);
			if (random.next() > m * 0.7 + 0.015) continue;
			const tall = random.next() < 0.3 ? 2 : random.int(2);
			grasses[tall].add(x, ground(x, zz) - 0.02, zz, 0.7 + 0.7 * random.next(), upright(x, zz, 0.6), Math.min(0.999, 0.25 * random.next() + 0.75 * noise2(x * 0.13 + 7, zz * 0.13)));
		}
		grasses.forEach((planter, i) => this.addKind(`grass ${i}`, [{ lods: grass(90 + i, i === 2 ? 0.5 : 0.27), program: 'foliage', material: [0, 0, 1, 0], wind: i === 2 ? 1.5 : 0.9 }], planter,
			{ lodDistance: [6, 20], maxDistance: 60, fade: 16, shadowCascades: 1, shadowLod: [2], radius: 0.8 }));
		await progress(0.82);

		// -- leaves on the ground ---------------------------------------------------------------------------------------------
		const litter = [new Planter(), new Planter(), new Planter(), new Planter()];
		for (let z = Z_MIN - 8; z < Z_MAX + 8; z += 0.36) for (let s = -34; s < 34; s += 0.36) {
			const x = riverX(z) + s + random.next() * 0.36, zz = z + random.next() * 0.36;
			const e = bankDistance(x, zz);
			if (e < 0.15 || random.next() > 0.62) continue;
			const n = terrain.normalAt(x, zz);
			const q = quatMul(quatMul(quatBetween([0, 1, 0], n), quatAxisAngle([1, 0, 0], random.signed() * 0.3)), yaw(random.next() * 6.283));
			const species = hash2(Math.floor(x * 0.1), Math.floor(zz * 0.1)) < 0.5 ? random.int(4) : random.int(2);
			litter[species].add(x, ground(x, zz) + 0.008, zz, (species === 2 ? 0.07 : 0.11) * (0.7 + 0.7 * random.next()), q, random.next());
		}
		litter.forEach((planter, i) => this.addKind(`leaf ${i}`, [{ lods: fallenLeaf(i, 0.25 + 0.2 * i), program: 'foliage', material: [0.62, 0.2, 0, 0.75] }], planter,
			{ lodDistance: [7], maxDistance: 26, fade: 8, radius: 0.2 }));
		await progress(0.95);
	}

	// -- choosing what to draw ----------------------------------------------------------------------------------------

	private batch(kind: Kind, slot: number): Batch {
		let b = kind.batches[slot];
		if (!b) {
			const lods = kind.parts[0].lods.length;
			b = { data: [], count: [], buffer: [], capacity: [], sig: new Int32Array(lods * 2), uploaded: new Int32Array(lods * 3).fill(-1), vaos: kind.parts.map(() => []) };
			for (let l = 0; l < lods; l++) {
				b.data.push(new Float32Array(0));
				b.count.push(0);
				b.buffer.push(0);
				b.capacity.push(0);
			}
			kind.batches[slot] = b;
		}
		return b;
	}

	private reserve(kind: Kind, b: Batch, lod: number, instances: number): void {
		if (instances <= b.capacity[lod]) return;
		const gl = this.gl;
		const capacity = Math.min(kind.instances.length / INSTANCE_FLOATS, Math.max(256, Math.ceil(instances * 1.5)));
		const data = new Float32Array(capacity * INSTANCE_FLOATS);
		data.set(b.data[lod].subarray(0, b.count[lod] * INSTANCE_FLOATS));
		b.data[lod] = data;
		if (b.buffer[lod]) {
			gl.glDeleteBuffers(1, [b.buffer[lod]]);
			gl.glDeleteVertexArrays(kind.parts.length, kind.parts.map((_, p) => b.vaos[p][lod]));
		}
		b.buffer[lod] = createInstanceBuffer(gl, capacity);
		b.uploaded[lod * 3] = -1;
		kind.parts.forEach((part, p) => (b.vaos[p][lod] = part.lods[lod].instancedVao(b.buffer[lod])));
		b.capacity[lod] = capacity;
	}

	/** A tree's own bounds against the planes: a sphere around the middle of it. */
	private instanceOutside(planes: Float32Array, src: Float32Array, o: number, radius: number): boolean {
		const r = radius * src[o + 3] * 0.52, x = src[o], y = src[o + 1] + r * 0.9, z = src[o + 2];
		for (let p = 0; p < planes.length; p += 4) if (planes[p] * x + planes[p + 1] * y + planes[p + 2] * z + planes[p + 3] < -r) return true;
		return false;
	}

	/** Appends instance `o` of `src` to level `lod` of a batch. */
	private push(kind: Kind, b: Batch, lod: number, src: Float32Array, o: number): void {
		const n = b.count[lod];
		if (n >= b.capacity[lod]) this.reserve(kind, b, lod, n + 1);
		const data = b.data[lod], d = n * 8;
		for (let k = 0; k < 8; k++) data[d + k] = src[o + k];
		b.count[lod] = n + 1;
		this.hash(b, lod, o);
	}

	/** Adds an index to the signature of level `lod`'s choice. */
	private hash(b: Batch, lod: number, index: number): void {
		const sig = b.sig, i = lod * 2;
		sig[i] = Math.imul(sig[i] ^ index, 0x9e3779b1) ^ (sig[i] >>> 15);
		sig[i + 1] = Math.imul(sig[i + 1] + index, 0x85ebca77) ^ (sig[i + 1] >>> 13);
	}

	/** Sort keys of the cells in view (scratch, reused): distance and cell index packed into one number. */
	private order = new Float64Array(1024);

	/**
	 * Fills batch `slot` of every kind with the instances inside `planes` (a frustum, or a shadow cascade's box).
	 * Levels of detail go by distance from `eye`; `cascade` >= 0 selects shadow casters of that cascade only.
	 * The cells go in front to back (from the eye, or from the sun for a cascade, along `toward`): what is drawn first
	 * hides what is behind it, and the depth test then skips the hidden pixels' shading. The picture is the same.
	 */
	select(slot: number, planes: Float32Array, eye: Vec3, cascade: number, lodScale: number, toward?: ArrayLike<number>): void {
		const gl = this.gl;
		for (const kind of this.kinds) {
			const b = this.batch(kind, slot);
			const lods = b.count.length;
			b.count.fill(0);
			b.sig.fill(0);
			if (cascade >= 0 && kind.shadowCascades <= cascade) continue;
			const fixed = cascade >= 0 ? kind.shadowLod[cascade] : -1;
			const viewLods = kind.lodDistance.length + 1, src = kind.instances, cells = kind.cells;
			// What can throw a shadow into the near cascades stands within a few tree-shadow lengths of the eye.
			const max = cascade < 0 ? kind.maxDistance : cascade === 0 ? Math.min(90, kind.maxDistance) : cascade === 1 ? Math.min(240, kind.maxDistance) : 1e9;
			if (this.order.length < cells.length) this.order = new Float64Array(cells.length * 2);
			const order = this.order;
			let visible = 0;
			for (let c = 0; c < cells.length; c++) {
				const cell = cells[c];
				const dx = cell.centre[0] - eye[0], dy = cell.centre[1] - eye[1], dz = cell.centre[2] - eye[2];
				const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
				if (d - cell.radius > max || sphereOutside(planes, cell.centre, cell.radius)) continue;
				// Nearest first: from the eye, or (shadows) towards the sun first. 2^20 cells at most per kind.
				const depth = toward ? 1e4 - (toward[0] * cell.centre[0] + toward[1] * cell.centre[1] + toward[2] * cell.centre[2]) : d;
				order[visible++] = Math.floor(Math.max(0, depth) * 16) * 1048576 + c;
			}
			const sorted = order.subarray(0, visible).sort();
			for (let v = 0; v < visible; v++) {
				const c = sorted[v] % 1048576, cell = cells[c];
				if (kind.perInstance && fixed < 0) {
					for (let i = cell.first; i < cell.first + cell.count; i++) {
						const o = i * 8;
						if (this.instanceOutside(planes, src, o, kind.radius)) continue;
						const ex = src[o] - eye[0], ey = src[o + 1] - eye[1], ez = src[o + 2] - eye[2];
						const di = Math.sqrt(ex * ex + ey * ey + ez * ez) * lodScale / Math.max(0.6, src[o + 3]);
						let lod = 0;
						while (lod < viewLods - 1 && di > kind.lodDistance[lod]) lod++;
						// The nearest trees are drawn leaf by leaf; in a band of a few metres both versions are, cross-fading.
						const near = kind.nearLod >= 0 && lodScale === 1 ? di * Math.max(0.6, src[o + 3]) : Infinity;
						if (near < NEAR_FAR) {
							this.push(kind, b, kind.nearLod, src, o);
							if (near > NEAR_NEAR) this.push(kind, b, lod, src, o);
						} else this.push(kind, b, lod, src, o);
					}
				} else if (kind.perInstance) {
					for (let i = cell.first; i < cell.first + cell.count; i++) {
						const o = i * 8;
						if (this.instanceOutside(planes, src, o, kind.radius)) continue;
						this.push(kind, b, fixed, src, o);
					}
				} else {
					let lod = fixed;
					if (lod < 0) {
						const dx = cell.centre[0] - eye[0], dy = cell.centre[1] - eye[1], dz = cell.centre[2] - eye[2];
						const dl = Math.sqrt(dx * dx + dy * dy + dz * dz) * lodScale;
						lod = 0;
						while (lod < viewLods - 1 && dl > kind.lodDistance[lod]) lod++;
					}
					this.reserve(kind, b, lod, b.count[lod] + cell.count);
					b.data[lod].set(src.subarray(cell.first * 8, (cell.first + cell.count) * 8), b.count[lod] * 8);
					b.count[lod] += cell.count;
					this.hash(b, lod, -1 - c);
				}
			}
			for (let l = 0; l < lods; l++) {
				if (!b.count[l]) continue;
				// The same instances as the buffer already holds (the view has not changed enough to matter): keep it.
				const u = b.uploaded;
				if (u[l * 3] === b.count[l] && u[l * 3 + 1] === b.sig[l * 2] && u[l * 3 + 2] === b.sig[l * 2 + 1]) continue;
				u[l * 3] = b.count[l];
				u[l * 3 + 1] = b.sig[l * 2];
				u[l * 3 + 2] = b.sig[l * 2 + 1];
				gl.glBindBuffer(GL_ARRAY_BUFFER, b.buffer[l]);
				gl.glBufferSubData(GL_ARRAY_BUFFER, 0, b.count[l] * INSTANCE_FLOATS * 4, b.data[l]);
			}
		}
	}

	/** Draws batch `slot` with the given programs (the caller has set their per-pass state). */
	draw(slot: number, programs: { solid: Program; foliage: Program }, shadow: boolean): void {
		const gl = this.gl;
		for (const which of ['solid', 'foliage'] as const) {
			const program = programs[which].use();
			const uObject = program.loc('uObject'), uCross = program.loc('uCross'), uMaterial = program.loc(which === 'solid' ? 'uSolid' : 'uFoliage');
			let bound: Part | null = null;
			for (const { kind, p, l } of this.drawOrder(which)) {
				const b = kind.batches[slot];
				if (!b) continue;
				const part = kind.parts[p], n = b.count[l], mesh = part.lods[l];
				if (!n || !mesh.count || (this.filter && !this.filter(kind.name, p, l))) continue;
				if (bound !== part) {
					const far = kind.maxDistance;
					gl.glUniform4f(uObject, part.wind, far - kind.fade, kind.fade ? far : 1e9, part.cards ? 1 : 0);
					if (!shadow || which === 'foliage') gl.glUniform4f(uMaterial, part.material[0], part.material[1], part.material[2], part.material[3]);
					bound = part;
				}
				const crossing = !shadow && kind.nearLod >= 0 && (l === kind.nearLod || l === 0);
				gl.glUniform3f(uCross, l === 0 ? NEAR_NEAR : NEAR_FAR, l === 0 ? NEAR_FAR : NEAR_NEAR, crossing ? 1 : 0);
				gl.glBindVertexArray(b.vaos[p][l]);
				gl.glDrawElementsInstanced(GL_TRIANGLES, mesh.count, mesh.indexType, 0, n);
				this.triangles += (mesh.count / 3) * n;
				this.draws++;
			}
		}
	}

	/** Every (kind, part, level of detail) drawn with one program, in the order to draw them: by the distance from the
	 *  eye at which that level of detail begins, so that what is near is drawn first (and hides what is behind it,
	 *  whose pixels the depth test then skips). The order changes nothing in the picture. */
	private readonly orders: Record<string, { kind: Kind; p: number; l: number }[]> = {};
	private drawOrder(which: 'solid' | 'foliage'): { kind: Kind; p: number; l: number }[] {
		let order = this.orders[which];
		if (!order) {
			const list: { kind: Kind; p: number; l: number; from: number; index: number }[] = [];
			this.kinds.forEach((kind) => kind.parts.forEach((part, p) => {
				if (part.program !== which) return;
				part.lods.forEach((_, l) => {
					const from = l === kind.nearLod ? 0 : l === 0 ? (kind.nearLod >= 0 ? NEAR_NEAR : kind.nearest) : l <= kind.lodDistance.length ? kind.lodDistance[l - 1] : 1e9;
					list.push({ kind, p, l, from, index: list.length });
				});
			}));
			list.sort((a, b) => a.from - b.from || a.index - b.index);
			order = this.orders[which] = list.map(({ kind, p, l }) => ({ kind, p, l }));
		}
		return order;
	}

	/** Development: what batch `slot` holds, per kind. */
	stats(slot: number): string {
		return this.kinds.map((k) => {
			const b = k.batches[slot];
			const tris = b ? b.count.reduce((s, n, l) => s + n * k.parts.reduce((t, p) => t + p.lods[l].count / 3, 0), 0) : 0;
			return `${k.name}: ${k.instances.length / 8} placed, drawn ${b ? b.count.join('/') : '-'} = ${Math.round(tris / 1000)}k tris`;
		}).join('\n');
	}

	dispose(): void {
		const gl = this.gl;
		for (const kind of this.kinds) {
			for (const part of kind.parts) for (const mesh of part.lods) mesh.dispose();
			for (const b of kind.batches) {
				if (!b) continue;
				const buffers = b.buffer.filter((x) => x);
				if (buffers.length) gl.glDeleteBuffers(buffers.length, buffers);
				const vaos = b.vaos.flat().filter((x) => x);
				if (vaos.length) gl.glDeleteVertexArrays(vaos.length, vaos);
			}
		}
	}
}
