// The second island's own draws.
//
//   the island   its turf, rim and the rock hanging under it: a polar grid on world.ts island2Ground() and a ring
//                mesh below, the same vertex layout as the first island's (mesh.ts buildIsland), drawn with the same
//                shaders (terrain.vert / terrain.frag: grass, bare rock where it is steep, strata and moss below)
//   its grass    tufts sown on everything that is not paved, drawn with the first island's grass shaders
//   the door     the konbini's automatic door (below)
//
// The konbini's automatic door. Two glass leaves slide apart when somebody (the
// walker, or the film's camera) comes within a few steps, and close again behind them. The leaves are ordinary
// architecture vertices drawn with the architecture's fragment shader; a model matrix slides them (wheel.vert does
// exactly that for the mill's wheel). While the door is open its solid is taken out of the walker's way.

import {
	GL_ARRAY_BUFFER, GL_ELEMENT_ARRAY_BUFFER, GL_FLOAT, GL_STATIC_DRAW, GL_TRIANGLES, GL_UNSIGNED_INT
} from '@worldeditaxe/twilight-web';
import type { TwilightGL } from '@worldeditaxe/twilight-web';
import { DOOR, PRODUCTS, PRODUCT_SHAPES, buildDoorGlass, buildDoorLeaf, glassMesh, setDoorOpen } from './island2.ts';
import { ISLAND2, TAU, edgeRadius2, fbm, island2Ground, noise2, paved2, rng } from './world.ts';
import { MeshBuilder, placement } from './mesh.ts';
import { boxVisible, clusterInstances, drawGrass, frustumPlanes, type Cluster, type Extra } from './renderer.ts';
import { zoneBox } from './zones.ts';

import wheelVert from './shaders/wheel.vert?raw';
import terrainVert from './shaders/terrain.vert?raw';
import terrainFrag from './shaders/terrain.frag?raw';
import grassVert from './shaders/grass.vert?raw';
import grassFrag from './shaders/grass.frag?raw';
import glassFrag from './shaders/island2-glass.frag?raw';
import productsVert from './shaders/island2-products.vert?raw';
import productsFrag from './shaders/island2-products.frag?raw';
import propsFrag from './shaders/props.frag?raw';

let gl: TwilightGL | null = null;
let vao = 0, count = 0, lit = 0, depth = 0, uLit = -1, uDepth = -1;
let open = 0;
let glass = 0, uGlass = -1, glassVao = 0, glassCount = 0, leafGlassVao = 0, leafGlassCount = 0;
let products = 0;
const goods: { vao: number; count: number; instances: number }[] = [];
let terrainDepth = 0;
let terrain = 0, terrainVao = 0, terrainCount = 0, grass = 0, grassVao = 0, grassCount = 0;
/** The tufts in squares of 8 m (renderer.ts drawGrass culls them): the half Low draws, and the rest. */
let grassClusters: Cluster[][] = [];

/** The island's mesh: position 3f, normal 3f, kind 1f (0 top, 1 underside), path 1f, as the first island's. */
function buildTerrain(): { vertices: Float32Array; indices: Uint32Array } {
	const NR = 84, NS = 240, NB = 96;
	const data: number[] = [], index: number[] = [];
	const top = (x: number, z: number) => {
		const e = 0.3, h = island2Ground(x, z);
		const dx = island2Ground(x - e, z) - island2Ground(x + e, z), dz = island2Ground(x, z - e) - island2Ground(x, z + e);
		const l = Math.hypot(dx, 2 * e, dz);
		data.push(x, h, z, dx / l, (2 * e) / l, dz / l, 0, 0);
	};
	top(ISLAND2.x, ISLAND2.z);
	for (let k = 1; k <= NR; k++)
		for (let j = 0; j < NS; j++) {
			const a = (j / NS) * TAU, r = (k / NR) * edgeRadius2(a);
			top(ISLAND2.x + Math.cos(a) * r, ISLAND2.z + Math.sin(a) * r);
		}
	const at = (k: number, j: number) => (k === 0 ? 0 : 1 + (k - 1) * NS + (j % NS));
	for (let j = 0; j < NS; j++) index.push(0, at(1, j + 1), at(1, j));
	for (let k = 1; k < NR; k++)
		for (let j = 0; j < NS; j++) index.push(at(k, j), at(k, j + 1), at(k + 1, j), at(k, j + 1), at(k + 1, j + 1), at(k + 1, j));
	// The rock below: it hangs deepest under the middle, in ridges and spikes, and bulges in and out on the way down.
	const first = data.length / 8;
	for (let k = 0; k <= NB; k++)
		for (let j = 0; j < NS; j++) {
			const a = (j / NS) * TAU, f = k === NB ? 1 : Math.sin((k / NB) * Math.PI * 0.5) * 0.999 + 0.001;
			const R = edgeRadius2(a), cx = Math.cos(a) * f, cz = Math.sin(a) * f;
			const ridged = 1 - Math.abs(2 * fbm(cx * 2.6 + 3, cz * 2.6 + 8, 4) - 1);
			// Hanging masses, not spikes: broad lobes with smaller ones on them, as on the first island.
			const spikes = Math.pow(fbm(cx * 2.6 + 20, cz * 2.6 + 4, 3), 2) * 16 + Math.pow(noise2(cx * 7 + 2, cz * 7 + 31), 2) * 3.5;
			const hang = f >= 1 ? 0 : Math.pow(Math.max(0, 1 - Math.pow(f, 1.7)), 0.52) * 23 * (0.55 + 0.4 * ridged) + spikes * Math.min(1, (1 - f) * 2.2) + 1.8 * Math.min(1, (1 - f) * 9);
			let x = ISLAND2.x + cx * R, z = ISLAND2.z + cz * R;
			const y = island2Ground(x, z) - hang;
			const bulge = (fbm(a * 5 + 7, y * 0.13 + 2, 4) - 0.42) * 4.2 * Math.min(1, (1 - f) * 7) * Math.min(1, f * 3);
			x += Math.cos(a) * bulge;
			z += Math.sin(a) * bulge;
			data.push(x, y, z, 0, 0, 0, 1, 0);
		}
	const under = (k: number, j: number) => first + k * NS + (j % NS);
	const start = index.length;
	for (let k = 0; k < NB; k++)
		for (let j = 0; j < NS; j++) index.push(under(k, j), under(k + 1, j), under(k, j + 1), under(k, j + 1), under(k + 1, j), under(k + 1, j + 1));
	// Smooth normals for the rock: the sum of the faces around each vertex.
	const v = new Float32Array(data);
	for (let i = start; i < index.length; i += 3) {
		const [p, q, r] = [index[i] * 8, index[i + 1] * 8, index[i + 2] * 8];
		const e1 = [v[q] - v[p], v[q + 1] - v[p + 1], v[q + 2] - v[p + 2]], e2 = [v[r] - v[p], v[r + 1] - v[p + 1], v[r + 2] - v[p + 2]];
		const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
		for (const o of [p, q, r]) for (let c = 0; c < 3; c++) v[o + 3 + c] += n[c];
	}
	for (let i = first; i < v.length / 8; i++) {
		const l = Math.hypot(v[i * 8 + 3], v[i * 8 + 4], v[i * 8 + 5]) || 1;
		for (let c = 3; c < 6; c++) v[i * 8 + c] /= l;
	}
	return { vertices: v, indices: new Uint32Array(index) };
}

/** Grass tufts on all the turf (as scatter.ts sows the first island): root 3f, height | yaw, tint, kind, seed. */
function sowGrass(count = 15000): Float32Array {
	const rand = rng(909), out = new Float32Array(count * 8);
	let n = 0;
	for (let tries = 0; n < count && tries < count * 5; tries++) {
		const a = rand() * TAU, r = Math.sqrt(rand()) * 31;
		const u = Math.cos(a) * r, w = Math.sin(a) * r;
		if (r > edgeRadius2(a) - 0.5 || paved2(u, w) > 0.5 + 0.4 * rand()) continue;
		const x = ISLAND2.x + u, z = ISLAND2.z + w, patch = fbm(u * 0.07 + 5, w * 0.07 + 9, 3);
		if (rand() > 0.45 + 0.9 * patch) continue;
		out.set([x, island2Ground(x, z) - 0.02, z, (0.16 + 0.26 * (rand() * rand() + 0.6 * patch)), rand() * TAU, 0.25 + 0.75 * fbm(u * 0.13, w * 0.13 + 40, 2), 0, rand()], n++ * 8);
	}
	return out.subarray(0, n * 8);
}

export const island2Extra: Extra = {
	init(ctx) {
		gl = ctx.gl;
		lit = ctx.program('door', wheelVert, propsFrag);
		depth = ctx.program('doorDepth', wheelVert, ctx.depthFragment, ['SHADOW_PASS']);
		uLit = gl.glGetUniformLocation(lit, 'uModel');
		uDepth = gl.glGetUniformLocation(depth, 'uModel');
		// The island and its grass, with the first island's shaders.
		terrain = ctx.program('terrain2', terrainVert, terrainFrag);
		terrainDepth = ctx.program('terrain2Depth', terrainVert, ctx.depthFragment, ['SHADOW_PASS']);
		grass = ctx.program('grass2', grassVert, grassFrag);
		const land = buildTerrain();
		terrainCount = land.indices.length;
		[terrainVao, grassVao] = gl.glGenVertexArrays(2);
		gl.glBindVertexArray(terrainVao);
		const [landVertices, landIndices, tufts] = gl.glGenBuffers(3);
		gl.glBindBuffer(GL_ARRAY_BUFFER, landVertices);
		gl.glBufferData(GL_ARRAY_BUFFER, land.vertices, GL_STATIC_DRAW);
		[3, 3, 2].forEach((size, i) => {
			gl!.glEnableVertexAttribArray(i);
			gl!.glVertexAttribPointer(i, size, GL_FLOAT, false, 32, [0, 12, 24][i]);
		});
		gl.glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, landIndices);
		gl.glBufferData(GL_ELEMENT_ARRAY_BUFFER, land.indices, GL_STATIC_DRAW);
		const sown = sowGrass();
		grassCount = sown.length / 8;
		const half = Math.floor(grassCount * 0.5);
		grassClusters = [clusterInstances(sown, 8, 0, half, 8), clusterInstances(sown, 8, half, grassCount, 8)];
		gl.glBindVertexArray(grassVao);
		gl.glBindBuffer(GL_ARRAY_BUFFER, tufts);
		gl.glBufferData(GL_ARRAY_BUFFER, sown, GL_STATIC_DRAW);
		for (let i = 0; i < 2; i++) {
			gl.glEnableVertexAttribArray(i);
			gl.glVertexAttribPointer(i, 4, GL_FLOAT, false, 32, i * 16);
			gl.glVertexAttribDivisor(i, 1);
		}

		// The glass: every pane of the island in one mesh, and a door leaf's pane, drawn blended (see draw()).
		glass = ctx.program('island2Glass', wheelVert, glassFrag);
		uGlass = gl.glGetUniformLocation(glass, 'uModel');
		const upload = (mesh: { vertices: Float32Array; indices: Uint32Array }): [number, number] => {
			const [v] = gl!.glGenVertexArrays(1);
			gl!.glBindVertexArray(v);
			const [vb, ib] = gl!.glGenBuffers(2);
			gl!.glBindBuffer(GL_ARRAY_BUFFER, vb);
			gl!.glBufferData(GL_ARRAY_BUFFER, mesh.vertices, GL_STATIC_DRAW);
			let o = 0;
			[3, 3, 2, 2].forEach((size, i) => {
				gl!.glEnableVertexAttribArray(i);
				gl!.glVertexAttribPointer(i, size, GL_FLOAT, false, MeshBuilder.STRIDE * 4, o);
				o += size * 4;
			});
			gl!.glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ib);
			gl!.glBufferData(GL_ELEMENT_ARRAY_BUFFER, mesh.indices, GL_STATIC_DRAW);
			return [v, mesh.indices.length];
		};
		[glassVao, glassCount] = upload(glassMesh());
		const leafGlass = new MeshBuilder();
		buildDoorGlass(leafGlass);
		[leafGlassVao, leafGlassCount] = upload(leafGlass.finish());

		// The goods: a mesh per kind, its instances from island2.ts PRODUCTS (eight floats each).
		products = ctx.program('island2Products', productsVert, productsFrag);
		const shapes = PRODUCT_SHAPES;
		shapes.forEach((shape, kind) => {
			const m = new MeshBuilder();
			shape(m);
			const [v, n] = upload(m.finish());
			const mine: number[] = [];
			for (let i = 0; i < PRODUCTS.length; i += 8) if (PRODUCTS[i + 5] === kind) mine.push(...PRODUCTS.slice(i, i + 8));
			const [ib] = gl!.glGenBuffers(1);
			gl!.glBindBuffer(GL_ARRAY_BUFFER, ib);
			gl!.glBufferData(GL_ARRAY_BUFFER, new Float32Array(mine), GL_STATIC_DRAW);
			for (let a = 0; a < 2; a++) {
				gl!.glEnableVertexAttribArray(4 + a);
				gl!.glVertexAttribPointer(4 + a, 4, GL_FLOAT, false, 32, a * 16);
				gl!.glVertexAttribDivisor(4 + a, 1);
			}
			goods.push({ vao: v, count: n, instances: mine.length / 8 });
		});

		const b = new MeshBuilder();
		buildDoorLeaf(b);
		const mesh = b.finish();
		count = mesh.indices.length;
		[vao] = gl.glGenVertexArrays(1);
		gl.glBindVertexArray(vao);
		const [vertices, indices] = gl.glGenBuffers(2);
		gl.glBindBuffer(GL_ARRAY_BUFFER, vertices);
		gl.glBufferData(GL_ARRAY_BUFFER, mesh.vertices, GL_STATIC_DRAW);
		let offset = 0;
		[3, 3, 2, 2].forEach((size, i) => {
			gl!.glEnableVertexAttribArray(i);
			gl!.glVertexAttribPointer(i, size, GL_FLOAT, false, MeshBuilder.STRIDE * 4, offset);
			offset += size * 4;
		});
		gl.glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indices);
		gl.glBufferData(GL_ELEMENT_ARRAY_BUFFER, mesh.indices, GL_STATIC_DRAW);
	},
	update(view, info) {
		// The sensor over the door sees whoever is within four metres of it, on either side.
		const who = view.player ?? view.eye;
		const near = Math.hypot(who[0] - DOOR.at[0], who[2] - DOOR.at[2]) < 4 && Math.abs(who[1] - DOOR.at[1]) < 4;
		open += ((near ? 1 : 0) - open) * Math.min(1, info.dt * 3.5);
		setDoorOpen(open);
	},
	draw(pass, info) {
		if (!gl || pass === 'mirror') return;
		if (pass === 'transparent') {
			gl.glUseProgram(glass);
			gl.glBindVertexArray(glassVao);
			gl.glUniformMatrix4fv(uGlass, 1, false, placement(0, 0, 0));
			gl.glDrawElements(GL_TRIANGLES, glassCount, GL_UNSIGNED_INT, 0);
			gl.glBindVertexArray(leafGlassVao);
			for (const side of [-1, 1]) {
				gl.glUniformMatrix4fv(uGlass, 1, false, placement(DOOR.at[0] + side * DOOR.half * (0.5 + 0.98 * open), DOOR.at[1], DOOR.at[2]));
				gl.glDrawElements(GL_TRIANGLES, leafGlassCount, GL_UNSIGNED_INT, 0);
			}
			return;
		}
		if (pass === 'shadow') {
			gl.glUseProgram(terrainDepth);
			gl.glBindVertexArray(terrainVao);
			gl.glDrawElements(GL_TRIANGLES, terrainCount, GL_UNSIGNED_INT, 0);
		}
		if (pass === 'scene') {
			gl.glUseProgram(terrain);
			gl.glBindVertexArray(terrainVao);
			gl.glDrawElements(GL_TRIANGLES, terrainCount, GL_UNSIGNED_INT, 0);
			// The konbini's goods: only worth drawing from near the shop.
			// (... and when the shop is in view at all.)
			const shop = zoneBox(12)!;
			if (Math.hypot(info.eye[0] - DOOR.at[0], info.eye[2] - DOOR.at[2]) < 45 && boxVisible(frustumPlanes(info.viewProj), shop.min, shop.max) && info.through(shop.min, shop.max)) {
				gl.glUseProgram(products);
				for (const g of goods) {
					if (!g.instances) continue;
					gl.glBindVertexArray(g.vao);
					gl.glDrawElementsInstanced(GL_TRIANGLES, g.count, GL_UNSIGNED_INT, 0, g.instances);
				}
			}
			// (Blades are too fine to matter from the other island: only when the camera is within reach of this one.)
			if (Math.hypot(info.eye[0] - ISLAND2.x, info.eye[2] - ISLAND2.z) < 150) {
				gl.glUseProgram(grass);
				gl.glBindVertexArray(grassVao);
				const planes = frustumPlanes(info.viewProj);
				drawGrass(gl, grassClusters[0], planes, info.eye);
				if (!info.low) drawGrass(gl, grassClusters[1], planes, info.eye);
			}
		}
		const shadow = pass === 'shadow';
		gl.glUseProgram(shadow ? depth : lit);
		gl.glBindVertexArray(vao);
		for (const side of [-1, 1]) {
			const slide = side * DOOR.half * (0.5 + 0.98 * open);
			gl.glUniformMatrix4fv(shadow ? uDepth : uLit, 1, false, placement(DOOR.at[0] + slide, DOOR.at[1], DOOR.at[2]));
			gl.glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_INT, 0);
		}
	}
};
