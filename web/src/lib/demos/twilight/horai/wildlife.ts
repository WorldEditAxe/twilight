// The island's wildlife: which animal is where, and the GL to draw them.
//
//   wildlife-rig.ts      quaternions, the skinned-mesh builder, inverse kinematics, routes and footfalls
//   wildlife-animals.ts  herons, deer, chickens, the cat: meshes and behaviour
//   shaders/wildlife.*   skinning in the vertex shader; fur, feathers and horn in the fragment shader
//   shaders/dragonflies.*  dragonflies over the water, made in the vertex shader alone
//
// Every animal is an instance of its kind's mesh. Each frame the CPU poses them (two dozen animals, sixteen bones
// at most) and writes one uniform block: per instance two colours and switches, then a quaternion and a translation
// per bone. The near ones are drawn with the full mesh, the far ones with a lighter one, none beyond 120 m.

import type { DrawInfo, Extra, ExtraContext, FrameView } from './renderer.ts';
import type { TwilightGL } from '@worldeditaxe/twilight-web';
import {
	GL_ARRAY_BUFFER, GL_DYNAMIC_DRAW, GL_ELEMENT_ARRAY_BUFFER, GL_FLOAT, GL_STATIC_DRAW, GL_TRIANGLES,
	GL_UNIFORM_BUFFER, GL_UNSIGNED_INT
} from '@worldeditaxe/twilight-web';
import { houseToWorld } from './architecture.ts';
import { HAMLET, shoreRadius, smoothstep, type Vec3 } from './world.ts';
import { INSTANCE_VEC4, Route, VERTEX_FLOATS, floorAt, type Figure } from './wildlife-rig.ts';
import { Cat, Chicken, Deer, Heron, buildCat, buildChicken, buildDeer, buildHeron } from './wildlife-animals.ts';

import wildlifeVert from './shaders/wildlife.vert?raw';
import wildlifeFrag from './shaders/wildlife.frag?raw';
import dragonfliesVert from './shaders/dragonflies.vert?raw';
import dragonfliesFrag from './shaders/dragonflies.frag?raw';

const MAX_FIGURES = 64;   // as in wildlife.vert
const FAR = 120, NEAR = 38;
const DRAGONFLIES = 42;

interface Kind {
	high: { vao: number; count: number };
	low: { vao: number; count: number };
	figures: Figure[];
	/** This frame: the first instance in the block, how many get the full mesh, how many are drawn at all. */
	first: number;
	near: number;
	total: number;
}

const kinds: Kind[] = [];
let gl: TwilightGL;
let program = 0, depthProgram = 0, uFirst = -1, uFirstDepth = -1, block = 0;
let flies = 0, fliesVao = 0;
const data = new Float32Array(MAX_FIGURES * INSTANCE_VEC4 * 4);

// -- the cast ----------------------------------------------------------------------------------------------------------

const rect = (x0: number, x1: number, z0: number, z1: number): [number, number][] => [[x0, z0], [x1, z0], [x1, z1], [x0, z1]];
const named = <T extends Figure>(name: string, f: T): T => {
	f.name = name;
	return f;
};

function herons(): Heron[] {
	const [a, b, c, d] = HAMLET.paddies;
	// A beat along the lake's edge between two bearings: out in ankle-deep water, back a little deeper.
	const shore = (from: number, to: number): [number, number][] => {
		const loop: [number, number][] = [];
		for (const [t, p, q] of [[-0.2, from, to], [-0.62, to, from]])
			for (let i = 0; i <= 5; i++) {
				const angle = p + ((q - p) * i) / 5, r = shoreRadius(angle) + t;
				loop.push([Math.cos(angle) * r, Math.sin(angle) * r]);
			}
		return loop;
	};
	return [
		named('heron paddy 0', new Heron(new Route(rect(a.x - 2.6, a.x + 2.6, a.z - 1.6, a.z + 1.2), 0.5, [], { every: 2 }), 0.7, 1.12, 0.49)),
		named('heron paddy 1', new Heron(new Route(rect(b.x - 3.2, b.x + 0.2, b.z - 2.9, b.z - 1.3), 0.5, [], { every: 2 }), 0.2, 1.08, 0.31)),
		named('egret paddy 2', new Heron(new Route(rect(c.x - 1, c.x + 3, c.z - 2.2, c.z + 0.6), 0.5, [], { every: 3 }), 0.35, 0.94, 0.07, true)),
		named('egret paddy 3', new Heron(new Route(rect(d.x - 2, d.x + 2, d.z + 1.4, d.z + 3), 0.5, [], { every: 3 }), 0.6, 1.0, 0.67, true)),
		named('heron lake north', new Heron(new Route(shore(4.15, 4.95), 0.5, [], { smooth: 2, every: 2 }), 0.4, 1.16, 0.83)),
		named('heron lake west', new Heron(new Route(shore(2.55, 3.15), 0.5, [], { smooth: 2, every: 2 }), 0.1, 1.1, 0.59))
	];
}

function deer(): Deer[] {
	// The north meadow, east of the great tree's mound: a stag, three does and a fawn that keeps near one of them.
	const herd: { loop: [number, number][]; size: number; tint: Vec3; antlers: boolean }[] = [
		{ loop: [[-6, -33], [-1, -37], [-5, -42], [-11, -40], [-12, -35]], size: 1.0, tint: [0.95, 0.95, 0.95], antlers: true },
		{ loop: [[-15, -36], [-19, -40], [-25, -39], [-24, -34], [-18, -32]], size: 0.9, tint: [1.1, 1.02, 0.95], antlers: false },
		{ loop: [[-10, -46], [-4, -49], [2, -46], [-3, -43]], size: 0.92, tint: [1, 0.97, 0.95], antlers: false },
		{ loop: [[-17, -43], [-21, -46], [-27, -44], [-24, -41]], size: 0.88, tint: [1.05, 1, 0.92], antlers: false },
		{ loop: [[-15.5, -40.5], [-19, -43.5], [-24, -42], [-22, -38.5]], size: 0.6, tint: [1.15, 1.08, 0.98], antlers: false }
	];
	return herd.map((d, i) => {
		const stops = d.loop.filter((_, k) => k % 2 === 0 || d.loop.length < 5);
		const name = d.antlers ? 'stag' : d.size < 0.7 ? 'fawn' : `doe ${i}`;
		return named(name, new Deer(new Route(d.loop, 0.9, stops, { rest: 0.005, short: 0.55, ramp: 1.2 }), 0.15 + i * 0.22, d.size, 0.13 + i * 0.21, d.tint, d.antlers));
	});
}

function chickens(): Chicken[] {
	// The yard between the farmhouse's front and the well: ten hens and the cock.
	const f = HAMLET.farmhouse, w = HAMLET.well;
	const cx = (f.x + w.x) / 2 + 0.6, cz = (f.z + w.z) / 2 + 2.4;
	const WHITE: Vec3 = [0.5, 0.47, 0.42], BROWN: Vec3 = [0.3, 0.17, 0.08], BLACK: Vec3 = [0.09, 0.085, 0.08], BUFF: Vec3 = [0.42, 0.33, 0.2], RED: Vec3 = [0.33, 0.13, 0.055];
	const birds: [number, number, number, Vec3][] = [
		[-1.6, -0.5, 0.8, WHITE], [0.1, -0.7, 0.7, BROWN], [1.5, -0.4, 0.8, WHITE], [-0.8, 0.8, 0.75, BLACK], [0.7, 0.6, 0.8, RED],
		[-2.1, 1.4, 0.7, BUFF], [2.6, 0.3, 0.7, BROWN], [-1.2, 2.3, 0.7, WHITE], [-2.4, 2.9, 0.6, BUFF], [3.4, -0.6, 0.6, BLACK],
		[-0.2, 1.6, 0.9, [0.36, 0.13, 0.05]]
	];
	return birds.map(([dx, dz, radius, feathers], i) => {
		const rooster = i === birds.length - 1;
		const loop: [number, number][] = [];
		for (let k = 0; k < 5; k++) {
			const angle = (k / 5) * 6.2832 + i, r = radius * (0.6 + (0.6 * ((i * 7 + k * 3) % 5)) / 4);
			loop.push([cx + dx + Math.cos(angle) * r, cz + dz + Math.sin(angle) * r]);
		}
		return named(rooster ? 'rooster' : `hen ${i}`, new Chicken(new Route(loop, 0.17, [], { every: 3 + (i % 3) }), 0.13 * i, rooster ? 1.2 : 0.92 + 0.03 * (i % 3), (0.17 + i * 0.139) % 1, feathers, rooster));
	});
}

function cats(): Cat[] {
	// Up and down the lake side of the house's veranda, with a long sit at each end.
	const at = (x: number, z: number): [number, number] => {
		const p = houseToWorld([x, 0, z]);
		return [p[0], p[2]];
	};
	const loop = [at(3.8, -5.2), at(3.8, 5.2), at(4.25, 5.2), at(4.25, -5.2)];
	return [named('cat', new Cat(new Route(loop, 0.42, [at(4.25, 4.9), at(4.25, -4.6)], { smooth: 2, rest: 0.005, short: 0.6, ramp: 0.6 }), 0.3, 1.05, 0.61, [0.3, 0.245, 0.18]))];
}

/** Where the animals are now: for the walker, so that it does not walk through them. */
export function animals(): { x: number; z: number; r: number }[] {
	const out: { x: number; z: number; r: number }[] = [];
	for (const k of kinds) for (const f of k.figures) if (f.present > 0.3) out.push({ x: f.x, z: f.z, r: f.radius });
	return out;
}

// -- GL ----------------------------------------------------------------------------------------------------------------

function upload(mesh: { vertices: Float32Array; indices: Uint32Array }): { vao: number; count: number } {
	const [vao] = gl.glGenVertexArrays(1);
	gl.glBindVertexArray(vao);
	const [vbo, ibo] = gl.glGenBuffers(2);
	gl.glBindBuffer(GL_ARRAY_BUFFER, vbo);
	gl.glBufferData(GL_ARRAY_BUFFER, mesh.vertices, GL_STATIC_DRAW);
	let offset = 0;
	[3, 3, 3, 3, 4].forEach((size, i) => {
		gl.glEnableVertexAttribArray(i);
		gl.glVertexAttribPointer(i, size, GL_FLOAT, false, VERTEX_FLOATS * 4, offset);
		offset += size * 4;
	});
	gl.glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
	gl.glBufferData(GL_ELEMENT_ARRAY_BUFFER, mesh.indices, GL_STATIC_DRAW);
	return { vao, count: mesh.indices.length };
}

function addKind(build: (detail: number) => { vertices: Float32Array; indices: Uint32Array }, figures: Figure[], lowDetail: number) {
	kinds.push({ high: upload(build(1)), low: upload(build(lowDetail)), figures, first: 0, near: 0, total: 0 });
}

function init(ctx: ExtraContext) {
	gl = ctx.gl;
	kinds.length = 0;
	program = ctx.program('wildlife', wildlifeVert, wildlifeFrag);
	depthProgram = ctx.program('wildlife (shadow)', wildlifeVert, ctx.depthFragment, ['SHADOW_PASS']);
	uFirst = gl.glGetUniformLocation(program, 'uFirst');
	uFirstDepth = gl.glGetUniformLocation(depthProgram, 'uFirst');
	[block] = gl.glGenBuffers(1);
	gl.glBindBuffer(GL_UNIFORM_BUFFER, block);
	gl.glBufferData(GL_UNIFORM_BUFFER, data, GL_DYNAMIC_DRAW);
	addKind(buildHeron, herons(), 0.6);
	addKind(buildDeer, deer(), 0.55);
	addKind(buildChicken, chickens(), 0.6);
	addKind(buildCat, cats(), 0.6);

	// Dragonflies need no mesh: their places to hover are the paddies and three spots over the lake.
	flies = ctx.program('dragonflies', dragonfliesVert, dragonfliesFrag);
	[fliesVao] = gl.glGenVertexArrays(1);
	const zones: number[] = [];
	for (const p of HAMLET.paddies) zones.push(p.x, Math.max(p.level, floorAt(p.x, p.z)), p.z, Math.min(p.hx, p.hz));
	for (const angle of [1.9, 3.1, 4.6]) zones.push(Math.cos(angle) * 9.5, 0, Math.sin(angle) * 9.5, 4.5);
	gl.glUseProgram(flies);
	gl.glUniform4fv(gl.glGetUniformLocation(flies, 'uZone'), zones.length / 4, new Float32Array(zones));
	gl.glUniform1i(gl.glGetUniformLocation(flies, 'uZones'), zones.length / 4);
}

function update(view: FrameView, info: DrawInfo) {
	// Night by the sun's height alone: an eclipse sends nobody to roost.
	const night = 1 - smoothstep(-0.1, 0.16, view.sky.sun[1]);
	const dt = Math.min(info.dt, 0.1);
	const near = info.low ? 16 : NEAR;
	let first = 0;
	for (const kind of kinds) {
		const close: Figure[] = [], distant: Figure[] = [];
		for (const f of kind.figures) {
			f.update(info.time, dt, night, view.player);
			if (f.present < 0.01) continue;
			const d = Math.hypot(f.x - info.eye[0], f.z - info.eye[2], f.pose.p[0][1] - info.eye[1]);
			if (d > FAR) continue;
			(d < near ? close : distant).push(f);
		}
		kind.first = first;
		kind.near = close.length;
		kind.total = close.length + distant.length;
		for (const f of [...close, ...distant]) {
			const o = first++ * INSTANCE_VEC4 * 4;
			data.set([f.a[0], f.a[1], f.a[2], f.mask, f.b[0], f.b[1], f.b[2], f.present, f.c[0], f.c[1], f.c[2], f.seed], o);
			f.pose.write(data, o + 12);
		}
	}
	if (first) gl.glNamedBufferSubData(block, 0, data.subarray(0, first * INSTANCE_VEC4 * 4));
}

function draw(pass: 'shadow' | 'mirror' | 'scene' | 'transparent', info: DrawInfo) {
	if (pass === 'transparent') return;
	const shadow = pass === 'shadow';
	gl.glUseProgram(shadow ? depthProgram : program);
	gl.glBindBufferBase(GL_UNIFORM_BUFFER, 1, block);
	const u = shadow ? uFirstDepth : uFirst;
	const instanced = (mesh: { vao: number; count: number }, first: number, count: number) => {
		if (count <= 0) return;
		gl.glUniform1i(u, first);
		gl.glBindVertexArray(mesh.vao);
		gl.glDrawElementsInstanced(GL_TRIANGLES, mesh.count, GL_UNSIGNED_INT, 0, count);
	};
	for (const kind of kinds) {
		// The mirror image is small and rippled: the light mesh will do for every animal.
		const near = pass === 'mirror' ? 0 : kind.near;
		instanced(kind.high, kind.first, near);
		instanced(kind.low, kind.first + near, kind.total - near);
	}
	if (!shadow && info.daylight > 0.03 && Math.hypot(info.eye[0], info.eye[2]) < 110) {
		gl.glUseProgram(flies);
		gl.glBindVertexArray(fliesVao);
		gl.glDrawArraysInstanced(GL_TRIANGLES, 0, 36, DRAGONFLIES);
	}
}

export const wildlifeExtra: Extra = { init, update, draw };

// For framing shots while developing: which animal is where.
if (import.meta.env.DEV)
	(globalThis as { __horaiWildlife?: unknown }).__horaiWildlife = () =>
		kinds.flatMap((k) => k.figures.map((f) => ({ name: f.name, x: f.x, y: f.pose.p[0][1], z: f.z, yaw: f.yaw, present: f.present })));
