// Hōrai's renderer: OpenGL 4.6 core through Twilight. Everything GL lives here.
//
// Once:   compile the programs (shaders/*.glsl with #include), make the meshes and instance buffers (mesh.ts, tree.ts,
//         architecture.ts, scatter.ts), paint the sprite atlas and the nebula cube map with fragment shaders, upload a
//         tiling noise texture made on the CPU.
// Every frame:
//   1 shadow     the sun's depth maps (orthographic, 2048²), one of the three a frame: the first island, the second,
//                and the forty metres round the eye at twenty times the detail; island, architecture and trunks,
//                blossom cards, bushes, rocks, the animals; and, when the eye comes near a lamp or a window that has
//                none yet, its six depth maps (kept from then on)
//   2 mirror     the scene above the lake from a camera mirrored in the water plane, at half size; or, in a room, what
//                the nearest mirror on its wall shows, the room from the eye's mirror image
//   3 scene      HDR colour + depth (reverse-Z, infinite far plane): ground, meshes, rocks, fish, cards, grass, birds,
//                petals, the asteroid belt, and last the sky where nothing was drawn
//   4 water      a copy of the scene so far is what the lake refracts; then the lake, the waterfall, spray, fireflies
//   5 air        atmosphere.frag: the dome's haze and light shafts, or the lake's murk and god rays under water
//   6 lens       bloom (6 levels), flare, exposure, ACES; FXAA and upscaling to the canvas
// The scene is drawn at the canvas's own resolution (its size times the display's pixel ratio), always: the quality
// setting changes effects (shadow map size, SSAO, light shafts, lamps per place, grass and foliage density), never the
// resolution.

import type { TwilightGL } from '@worldeditaxe/twilight-web';
import {
	GL_ALWAYS, GL_ARRAY_BUFFER, GL_BLEND, GL_CLAMP_TO_EDGE, GL_COLOR_ATTACHMENT0, GL_COLOR_BUFFER_BIT, GL_COMPARE_REF_TO_TEXTURE,
	GL_COMPILE_STATUS, GL_CULL_FACE, GL_DEPTH_ATTACHMENT, GL_DEPTH_BUFFER_BIT, GL_DEPTH_COMPONENT16, GL_DEPTH_COMPONENT32F, GL_DEPTH_TEST,
	GL_DYNAMIC_DRAW, GL_DYNAMIC_STORAGE_BIT, GL_ELEMENT_ARRAY_BUFFER, GL_FLOAT, GL_FRAGMENT_SHADER, GL_FRAMEBUFFER,
	GL_GEQUAL, GL_GREATER, GL_LEQUAL, GL_LESS, GL_LINEAR, GL_LINEAR_MIPMAP_LINEAR, GL_LINK_STATUS, GL_LOWER_LEFT,
	GL_NEAREST, GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_POLYGON_OFFSET_FILL, GL_R8, GL_RED, GL_RGBA, GL_RGBA16F, GL_RGBA8, GL_SRC_ALPHA,
	GL_STATIC_DRAW, GL_TEXTURE_2D, GL_TEXTURE_COMPARE_FUNC, GL_TEXTURE_COMPARE_MODE, GL_TEXTURE_CUBE_MAP,
	GL_TEXTURE_CUBE_MAP_POSITIVE_X, GL_TEXTURE_MAG_FILTER, GL_TEXTURE_MAX_ANISOTROPY, GL_TEXTURE_MIN_FILTER,
	GL_SHADER_STORAGE_BUFFER, GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_TRIANGLES, GL_TRIANGLE_STRIP, GL_UNIFORM_BUFFER, GL_UNSIGNED_BYTE,
	GL_UNSIGNED_INT, GL_VERTEX_SHADER, GL_ZERO_TO_ONE, GL_SCISSOR_TEST
} from '@worldeditaxe/twilight-web';
import { MeshBuilder, buildFish, buildIsland, buildRock } from './mesh.ts';
import { FIRST_ISLAND, buildArchitecture, indoors, ROOM_LIGHT } from './architecture.ts';
import { buildRoots, buildTrees, CARD_FLOATS } from './tree.ts';
import { scatterAsteroids, scatterCards, scatterGrass, scatterRocks } from './scatter.ts';
import { FISH } from './life.ts';
import { LIGHTS, addLight } from './lights.ts';
import { ZONES, zoneAt, zoneInSight } from './zones.ts';
import { GRID_CELL, buildLightGrids, type ZoneGrid } from './light-grid.ts';
import { MIRRORS } from './interiors.ts';
import { hamletExtra } from './hamlet-extra.ts';
import { wildlifeExtra } from './wildlife.ts';
import { decorExtra } from './decor-extra.ts';
import { island2Extra } from './island2-extra.ts';
import { GROUPS, SHADOW_END } from './island2.ts';
import { LETTER_SHEET, LETTER_SHEET_HEIGHT, makeLettering } from './lettering.ts';
import {
	ISLAND2, LANTERNS, STAR, PLANET_ANGULAR, PLANET_DIR, PLANET_DISTANCE, RING_NORMAL, WATERFALL, WIND_DIR, groundHeight, mix,
	rng, smoothstep, type Ephemeris, type Vec3
} from './world.ts';

import common from './shaders/common.glsl?raw';
import materialsDecor from './shaders/materials-decor.glsl?raw';
import materialsIsland2 from './shaders/materials-island2.glsl?raw';
import materialsInteriors from './shaders/materials-interiors.glsl?raw';
import fullscreenVert from './shaders/fullscreen.vert?raw';
import depthFrag from './shaders/depth.frag?raw';
import lampMomentsFrag from './shaders/lamp-moments.frag?raw';
import terrainVert from './shaders/terrain.vert?raw';
import terrainFrag from './shaders/terrain.frag?raw';
import propsVert from './shaders/props.vert?raw';
import propsFrag from './shaders/props.frag?raw';
import cardsVert from './shaders/cards.vert?raw';
import cardsFrag from './shaders/cards.frag?raw';
import grassVert from './shaders/grass.vert?raw';
import grassFrag from './shaders/grass.frag?raw';
import rocksVert from './shaders/rocks.vert?raw';
import rocksFrag from './shaders/rocks.frag?raw';
import flowersVert from './shaders/flowers.vert?raw';
import flowersFrag from './shaders/flowers.frag?raw';
import fishVert from './shaders/fish.vert?raw';
import fishFrag from './shaders/fish.frag?raw';
import flyersVert from './shaders/flyers.vert?raw';
import flyersFrag from './shaders/flyers.frag?raw';
import particlesVert from './shaders/particles.vert?raw';
import particlesFrag from './shaders/particles.frag?raw';
import waterVert from './shaders/water.vert?raw';
import waterFrag from './shaders/water.frag?raw';
import fallVert from './shaders/fall.vert?raw';
import fallFrag from './shaders/fall.frag?raw';
import skyFrag from './shaders/sky.frag?raw';
import nebulaFrag from './shaders/nebula.frag?raw';
import atlasFrag from './shaders/atlas.frag?raw';
import atmosphereFrag from './shaders/atmosphere.frag?raw';
import meterFrag from './shaders/meter.frag?raw';
import bloomFrag from './shaders/bloom.frag?raw';
import compositeFrag from './shaders/composite.frag?raw';
import fxaaFrag from './shaders/fxaa.frag?raw';
import iblGroundFrag from './shaders/ibl-ground.frag?raw';
import iblFilterFrag from './shaders/ibl-filter.frag?raw';
import iblBrdfFrag from './shaders/ibl-brdf.frag?raw';
import ssaoFrag from './shaders/ssao.frag?raw';
import ssaoBlurFrag from './shaders/ssao-blur.frag?raw';

export type Quality = 'low' | 'high';

/**
 * A part of the scene that brings its own programs, buffers and draws (the animals in wildlife.ts, the
 * hamlet's moving parts in hamlet-extra.ts). The renderer calls draw() once per pass with the GL state of that pass:
 *   'shadow'       the sun's depth map: depth test LESS, no colour; use a program compiled with ['SHADOW_PASS'] and
 *                  shaders/depth.frag as its fragment shader
 *   'mirror'       the lake's mirror image (reverse-Z, depth GREATER, culling off); call clipMirror(P) in the fragment shader
 *   'scene'        the main HDR pass (reverse-Z, depth GREATER, depth writes on, culling off, no blending)
 *   'transparent'  after the water: blending on (GL_ONE, GL_ONE_MINUS_SRC_ALPHA: premultiplied), depth writes off
 * In every pass the Frame uniform block (common.glsl) is bound at binding 0 for that pass's camera, and texture units
 * 0 (noise), 1 (shadow map, not in 'shadow'), 2 (sprite atlas) are bound. A draw must bind its own VAO and program
 * and leave the depth, blend and cull state as it found them.
 */
export interface Extra {
	init(ctx: ExtraContext): void | Promise<void>;
	/** Once per frame, before any pass (animate, upload instance data). */
	update?(view: FrameView, info: DrawInfo): void;
	draw(pass: 'shadow' | 'mirror' | 'scene' | 'transparent', info: DrawInfo): void;
}
export interface ExtraContext {
	gl: TwilightGL;
	/** Compiles and links (with #include "common.glsl" resolved; FRAGMENT is defined for fragment shaders). */
	program(name: string, vertex: string, fragment: string, defines?: string[]): number;
	/** shaders/depth.frag, for the shadow-pass variant of a program. */
	depthFragment: string;
}
/**
 * For an eye inside a room (`zone`: its box and openings, light-grid.ts): the test "can a box that is not part of
 * the room be in sight?". Only through one of the room's openings: the box must reach into the pyramid from the eye
 * through an opening's rectangle, beyond the opening. (What touches the room's own box is its shell: always yes.)
 */
export function throughPortals(zone: ZoneGrid, eye: Vec3, inward = false): (min: Vec3, max: Vec3) => boolean {
	// (`inward`: the same from the other side. For an eye outside the room, what stands inside it is in sight only
	// through an opening the eye is in front of.)
	// Each opening: five planes (a, b, c, d: inside where a x + b y + c z + d >= 0), its four sides seen from the eye
	// and the opening's own plane.
	const sets: Float64Array[] = [];
	for (const p of zone.portals) {
		if (inward && p.side * (eye[p.axis] - p.at) < 0.05) continue;
		const u = (p.axis + 1) % 3, v = (p.axis + 2) % 3;
		const corner = (i: number, j: number): Vec3 => {
			const c: Vec3 = [0, 0, 0];
			c[p.axis] = p.at; c[u] = i ? p.hi[0] : p.lo[0]; c[v] = j ? p.hi[1] : p.lo[1];
			return c;
		};
		const ring = [corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)], middle = corner(0, 0).map((x, k) => (x + ring[2][k]) / 2) as Vec3;
		const planes = new Float64Array(20);
		for (let e = 0; e < 4; e++) {
			const a = ring[e].map((x, k) => x - eye[k]) as Vec3, b = ring[(e + 1) % 4].map((x, k) => x - eye[k]) as Vec3;
			let n = cross(a, b);
			if (dot(n, middle.map((x, k) => x - eye[k]) as Vec3) < 0) n = [-n[0], -n[1], -n[2]];
			planes.set([n[0], n[1], n[2], -dot(n, eye)], e * 4);
		}
		const beyond = inward ? -p.side : p.side;
		planes[16 + p.axis] = beyond;
		planes[19] = -beyond * p.at + 0.6;
		sets.push(planes);
	}
	const { min: lo, max: hi } = zone.box;
	// (An eye right at the room's wall, on a balcony or in a doorway, is taken to see all of it.)
	if (inward && [0, 1, 2].every((k) => eye[k] > lo[k] - 1.5 && eye[k] < hi[k] + 1.5)) return () => true;
	return (min, max) => {
		if (!inward && [0, 1, 2].every((k) => min[k] < hi[k] + 1 && max[k] > lo[k] - 1)) return true;
		return sets.some((planes) => boxVisible(planes, min, max));
	};
}

export interface DrawInfo {
	time: number;
	dt: number;
	low: boolean;
	eye: Vec3;
	/** 0 day .. 1 night. */
	night: number;
	/** The main camera's view-projection (for culling in the 'scene' and 'transparent' passes). */
	viewProj: Float32Array;
	daylight: number;
	/** Whether a box that stands outside the room the eye is in can be in sight (always, for an eye in the open). */
	through(min: Vec3, max: Vec3): boolean;
}

/** What the renderer needs to know about one frame. */
export interface FrameView {
	time: number;
	dt: number;
	eye: Vec3;
	forward: Vec3;
	fovY: number;
	sky: Ephemeris;
	gust: number;
	/** 0 black .. 1: cuts between the cinematic camera's shots. */
	fade: number;
	underwater: boolean;
	/** The walker's feet, or null in the cinematic camera. */
	player: Vec3 | null;
	/** Rings on the water: x, z, start time, strength (up to 8). */
	ripples: Float32Array;
	fish: Float32Array;
	/** The time the eye's adaptation (exposure, light meter) moves on by: dt, unless the world is held still. */
	adaptDt?: number;
}

const NEAR = 0.12;
const BLOCK = 232, STRIDE = 1024; // floats per uniform block; bytes between the passes' blocks
// The blocks: the main view, the mirror, the sun's shadow map, and one per face of the environment cube.
const NEAR_SHADOW_PASS = 12;
// The sun's second map of the first island: the square of this half-width (m) round where the eye looks, twenty times
// as fine as the map of the whole island, so that a hen, a fern and a deer's legs throw shadows of their own shape.
const NEAR_SHADOW_HALF = 20;
const PASSES = 13;   // ... the sun's shadow map over the second island (9), a lamp's shadow maps as they are drawn (10), a room's mirror (11)
// A card on the ground is drawn from as far as this many times its size (m): there it is about two pixels wide on a
// screen 1000 pixels high.
const CARD_REACH = 400;
const LAMP_PASS = 10, ROOM_MIRROR_PASS = 11;
// The lamps' shadow atlas (#bakeLamp): a cube's face is LAMP_TILE texels, LAMP_COLUMNS cubes lie side by side in a row.
const LAMP_TILE = 256, LAMP_COLUMNS = 4, LAMP_ROWS = 12;
// (Nothing nearer a lamp than this casts a shadow from it: its own shade of paper, linen or opal glass lets the light through.)
const LAMP_NEAR = 0.28;
// (A window's maps: the border round each face, and the width of the blur that makes its shadows soft, in texels.)
const WINDOW_BORDER = 10, WINDOW_BLUR = 3;
// The environment: a cube map of CUBE_SIZE texels along a face, as it is drawn; and what the shaders read, octahedral
// maps (2D: see octUv in common.glsl): the prefiltered one of ENV_SIZE texels with ENV_LOD + 1 mips (the last is
// roughness 1), and the irradiance map.
const CUBE_SIZE = 256, ENV_SIZE = 512, ENV_LOD = 5, IRRADIANCE_SIZE = 32;
// (The same maps as cube maps, for the comparison `__horaiCube = true` switches to: about as many texels.)
const ENV_CUBE = 224, IRRADIANCE_CUBE = 16;
// The faces of a cube map as cameras: forward, right (towards +s) and up (towards +t), in the order of GL's faces.
const CUBE_FACES: [Vec3, Vec3, Vec3][] = [
	[[1, 0, 0], [0, 0, -1], [0, -1, 0]], [[-1, 0, 0], [0, 0, 1], [0, -1, 0]],
	[[0, 1, 0], [1, 0, 0], [0, 0, 1]], [[0, -1, 0], [1, 0, 0], [0, 0, -1]],
	[[0, 0, 1], [1, 0, 0], [0, -1, 0]], [[0, 0, -1], [-1, 0, 0], [0, -1, 0]]
];
const SHADOW_HALF = 84;
const BLOOM_LEVELS = 6;
const PETALS = 700, FIREFLIES = 150, SPRAY = 520, DROPS = 420, MOTES = 300, POLLEN = 380, BIRDS = 9, BUTTERFLIES = 26;

const EXTRAS: Extra[] = [hamletExtra, wildlifeExtra, decorExtra, island2Extra];
const INCLUDES: Record<string, string> = { 'common.glsl': common, 'materials-decor.glsl': materialsDecor, 'materials-island2.glsl': materialsIsland2, 'materials-interiors.glsl': materialsInteriors };

const tick = () => new Promise<void>((r) => setTimeout(r, 0));
const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const normalize = (v: Vec3): Vec3 => {
	const l = Math.hypot(v[0], v[1], v[2]) || 1;
	return [v[0] / l, v[1] / l, v[2] / l];
};

function mul(a: Float32Array, b: Float32Array): Float32Array {
	const out = new Float32Array(16);
	for (let c = 0; c < 4; c++)
		for (let r = 0; r < 4; r++)
			out[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
	return out;
}
function lookAt(eye: Vec3, forward: Vec3, upHint: Vec3) {
	const z = normalize([-forward[0], -forward[1], -forward[2]]);
	const x = normalize(cross(upHint, z));
	const y = cross(z, x);
	const m = new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]);
	return { m, right: x, up: y };
}
/** Reverse-Z with an infinite far plane: depth = near / distance. */
function projection(fovY: number, aspect: number): Float32Array {
	const f = 1 / Math.tan(fovY / 2), m = new Float32Array(16);
	m[0] = f / aspect;
	m[5] = f;
	m[11] = -1;
	m[14] = NEAR;
	return m;
}

/**
 * A part of an indexed mesh that can be culled on its own: the triangles of one square of the ground plan, their
 * index range and their bounds (world space, already widened by what a vertex shader may still move them).
 */
export interface Cluster { start: number; end: number; min: Vec3; max: Vec3; kind?: number; zone?: number }

/**
 * Sorts the triangles of indices[start, end) by the square of the ground plan (`cell` metres) their centre falls in,
 * keeping their order within a square, and returns the squares as clusters. The squares follow each other row by row,
 * every other row backwards, so that neighbours are mostly neighbours in the buffer too: what a camera sees is then a
 * few runs of consecutive clusters, each one draw call. `kindOf` and `zoneOf` (a triangle's class of material, the
 * room it stands wholly inside) split the squares further: a cluster is of one kind and one zone.
 */
function clusterTriangles(vertices: Float32Array, stride: number, indices: Uint32Array, start: number, end: number, cell: number, margin: number, kindOf: (t: number) => number = () => 0, zoneOf: (t: number) => number = () => 0): Cluster[] {
	const cells = new Map<number, number[]>();
	for (let t = start; t < end; t += 3) {
		let x = 0, z = 0;
		for (let k = 0; k < 3; k++) {
			x += vertices[indices[t + k] * stride];
			z += vertices[indices[t + k] * stride + 2];
		}
		const ix = Math.floor(x / 3 / cell), iz = Math.floor(z / 3 / cell);
		const key = (kindOf(t) * 64 + zoneOf(t)) * 1048576 + (iz + 512) * 1024 + ((iz & 1) ? 512 - ix : ix + 512);
		let list = cells.get(key);
		if (!list) cells.set(key, (list = []));
		list.push(t);
	}
	const sorted = indices.slice(start, end);
	const out: Cluster[] = [];
	let at = start;
	for (const key of [...cells.keys()].sort((a, b) => a - b)) {
		const min: Vec3 = [Infinity, Infinity, Infinity], max: Vec3 = [-Infinity, -Infinity, -Infinity];
		const first = at;
		for (const t of cells.get(key)!) {
			for (let k = 0; k < 3; k++) {
				const v = sorted[t - start + k];
				indices[at++] = v;
				for (let c = 0; c < 3; c++) {
					const x = vertices[v * stride + c];
					if (x < min[c]) min[c] = x;
					if (x > max[c]) max[c] = x;
				}
			}
		}
		out.push({ start: first, end: at, min: min.map((x) => x - margin) as Vec3, max: max.map((x) => x + margin) as Vec3, kind: Math.floor(key / 67108864), zone: Math.floor(key / 1048576) % 64 });
	}
	return out;
}

/**
 * The same for instances (floats[i * per .. + 2]: where the instance stands): data[start, end) (in instances) sorted
 * by square, in place. Bounds are those of the instances' positions alone: the caller widens them by what its vertex
 * shader adds.
 */
export function clusterInstances(data: Float32Array, per: number, start: number, end: number, cell: number): Cluster[] {
	const cells = new Map<number, number[]>();
	for (let i = start; i < end; i++) {
		const ix = Math.floor(data[i * per] / cell), iz = Math.floor(data[i * per + 2] / cell);
		const key = (iz + 512) * 1024 + ((iz & 1) ? 512 - ix : ix + 512);
		let list = cells.get(key);
		if (!list) cells.set(key, (list = []));
		list.push(i);
	}
	const copy = data.slice(start * per, end * per);
	const out: Cluster[] = [];
	let at = start;
	for (const key of [...cells.keys()].sort((a, b) => a - b)) {
		const min: Vec3 = [Infinity, Infinity, Infinity], max: Vec3 = [-Infinity, -Infinity, -Infinity];
		const first = at;
		for (const i of cells.get(key)!) {
			const o = (i - start) * per;
			data.set(copy.subarray(o, o + per), at++ * per);
			for (let c = 0; c < 3; c++) {
				min[c] = Math.min(min[c], copy[o + c]);
				max[c] = Math.max(max[c], copy[o + c]);
			}
		}
		out.push({ start: first, end: at, min, max });
	}
	return out;
}

/** How far the box is from p (0 inside). */
export function boxDistance(p: Vec3, min: Vec3, max: Vec3): number {
	return Math.hypot(Math.max(min[0] - p[0], 0, p[0] - max[0]), Math.max(min[1] - p[1], 0, p[1] - max[1]), Math.max(min[2] - p[2], 0, p[2] - max[2]));
}

/**
 * The grass tufts (grass.vert) of the given clusters that can show: instanced draws of the runs of clusters in view and
 * within reach (grass.vert shrinks a blade to nothing 85 m from the eye; its root is up to 0.7 m from the instance's
 * position). A tuft's blades stand at most 4 m tall and lean or bend at most 4 m: the boxes are widened by that.
 */
export function drawGrass(gl: TwilightGL, clusters: Cluster[], planes: Float64Array, eye: Vec3) {
	let first = -1, end = -1;
	const flush = () => {
		if (first >= 0) gl.glDrawArraysInstancedBaseInstance(GL_TRIANGLE_STRIP, 0, 45, end - first, first);
		first = -1;
	};
	for (const c of clusters) {
		const show = boxDistance(eye, c.min, c.max) < 86 && boxVisible(planes, [c.min[0] - 4.5, c.min[1] - 1, c.min[2] - 4.5], [c.max[0] + 4.5, c.max[1] + 5, c.max[2] + 4.5]);
		if (!show) continue;
		// (A few culled tufts between two runs are drawn rather than paying for another draw call.)
		if (first >= 0 && c.start - end > 160) flush();
		if (first < 0) first = c.start;
		end = c.end;
	}
	flush();
}

/** The planes of a camera's view (left, right, bottom, top, near; reverse-Z with no far plane): a, b, c, d each, inside where a x + b y + c z + d >= 0. */
export function frustumPlanes(m: Float32Array, x0 = -1, x1 = 1, y0 = -1, y1 = 1): Float64Array {
	// (Or of the part of the view between x0 and x1, y0 and y1 in normalized device coordinates.)
	const p = new Float64Array(20);
	const row = (r: number) => [m[r], m[4 + r], m[8 + r], m[12 + r]];
	const x = row(0), y = row(1), z = row(2), w = row(3);
	for (let k = 0; k < 4; k++) {
		p[k] = x[k] - x0 * w[k];
		p[4 + k] = x1 * w[k] - x[k];
		p[8 + k] = y[k] - y0 * w[k];
		p[12 + k] = y1 * w[k] - y[k];
		p[16 + k] = w[k] - z[k];
	}
	return p;
}
/** Whether any of the box can be in view (conservative: a box that is not may still pass, one that is never fails). */
export function boxVisible(p: Float64Array, min: Vec3, max: Vec3): boolean {
	for (let i = 0; i < 20; i += 4) {
		const x = p[i] >= 0 ? max[0] : min[0], y = p[i + 1] >= 0 ? max[1] : min[1], z = p[i + 2] >= 0 ? max[2] : min[2];
		if (p[i] * x + p[i + 1] * y + p[i + 2] * z + p[i + 3] < 0) return false;
	}
	return true;
}

/**
 * A tiling noise texture: r, g two fbm fields, b fine grain, a the distance between the two nearest of a set of points
 * (cell walls). The fields are smooth functions, sampled finely (four texels to the finest lattice cell): a material
 * that takes its relief from them close up gets rounded grain, not the facets of a stretched texel.
 */
const NOISE_SIZE = 1024;
function makeNoise(): Uint8Array {
	const N = NOISE_SIZE, out = new Uint8Array(N * N * 4), rand = rng(8);
	const lattice = (period: number) => {
		const v = new Float32Array(period * period);
		for (let i = 0; i < v.length; i++) v[i] = rand();
		return (x: number, y: number) => {
			const xi = Math.floor(x), yi = Math.floor(y), xf = x - xi, yf = y - yi;
			const u = xf * xf * (3 - 2 * xf), w = yf * yf * (3 - 2 * yf);
			const at = (i: number, j: number) => v[(((j % period) + period) % period) * period + (((i % period) + period) % period)];
			return mix(mix(at(xi, yi), at(xi + 1, yi), u), mix(at(xi, yi + 1), at(xi + 1, yi + 1), u), w);
		};
	};
	const octaves = (periods: number[]) => {
		const layers = periods.map(lattice);
		return (u: number, v: number) => {
			let s = 0, a = 0.5, n = 0;
			layers.forEach((layer, i) => {
				s += a * layer(u * periods[i], v * periods[i]);
				n += a;
				a *= 0.55;
			});
			return s / n;
		};
	};
	const r = octaves([4, 8, 16, 32, 64, 128]), g = octaves([5, 10, 20, 40, 80]), b = octaves([64, 128]);
	const CELLS = 10;
	const points = Array.from({ length: CELLS * CELLS }, () => [rand(), rand()]);
	const cells = (u: number, v: number) => {
		const x = u * CELLS, y = v * CELLS, xi = Math.floor(x), yi = Math.floor(y);
		let f1 = 9, f2 = 9;
		for (let j = -1; j <= 1; j++)
			for (let i = -1; i <= 1; i++) {
				const p = points[((yi + j + CELLS) % CELLS) * CELLS + ((xi + i + CELLS) % CELLS)];
				const d = Math.hypot(xi + i + p[0] - x, yi + j + p[1] - y);
				if (d < f1) [f1, f2] = [d, f1];
				else if (d < f2) f2 = d;
			}
		return Math.min(1, (f2 - f1) * 1.6);
	};
	// Stretch r and g to the full range (fbm crowds around the middle).
	const stretch = (x: number) => Math.min(1, Math.max(0, (x - 0.5) * 2.1 + 0.5));
	for (let y = 0; y < N; y++)
		for (let x = 0; x < N; x++) {
			const u = x / N, v = y / N, o = (y * N + x) * 4;
			out[o] = stretch(r(u, v)) * 255;
			out[o + 1] = stretch(g(u, v)) * 255;
			out[o + 2] = b(u, v) * 255;
			out[o + 3] = cells(u, v) * 255;
		}
	return out;
}

interface Targets {
	w: number; h: number;
	hdr: number; depth: number; copy: number; hdr2: number; ldr: number; reflection: number; reflectionDepth: number;
	hdrFbo: number; copyFbo: number; hdr2Fbo: number; ldrFbo: number; reflectionFbo: number;
	/** What a room's mirror shows, at half size. */
	roomMirror: number; roomMirrorFbo: number;
	/** Ambient occlusion at half size: two that take turns (last frame's is read while this frame's is made), and the blur's. */
	ao: number[]; aoFbo: number[]; aoBlur: number; aoBlurFbo: number;
	bloom: { texture: number; fbo: number; w: number; h: number }[];
	textures: number[]; fbos: number[];
}

interface Mesh { vao: number; count: number; instances: number }

export class Renderer {
	quality: Quality;
	#gl: TwilightGL;
	#width: number;
	#height: number;
	#P!: Record<string, number>;
	#U: Record<string, number> = {};
	#T: Targets | null = null;
	#frames = 0;
	#block = new Float32Array(PASSES * (STRIDE / 4));
	/**
	 * What to show instead of the picture, for checking the lighting (also settable from the page's console as
	 * `__horaiDebug = n`): 1 the AO buffer, 2 the environment map as a panorama, 3 its prefiltered mips (roughness 0,
	 * 0.2 .. 1), 4 the irradiance map, 5 the BRDF table, 6 the maps as they are stored (octahedral); 11.. the scene shaded with one term only: 11 irradiance x
	 * occlusion, 12 reflections of the sky, 13 occlusion (material x screen-space), 14 screen-space occlusion alone,
	 * 15 the lights without the sky, 16 normals, 17 roughness, 18 albedo, 19 the sky's light alone, 20 the materials' coverage (green: albedo, roughness, normal detail and
	 * occlusion all procedural, markTextured() in common.glsl; magenta: a flat or fallback path; grey: emissive only).
	 */
	debugView = 0;
	#envCube = 0; #irradianceCube = 0; #cubeMode = false;
	#envRaw = 0; #env = 0; #irradiance = 0; #brdfLut = 0; #envFbo = 0; #envStep = -1; #envPhase = 0;
	#aoNow = 0; #aoValid = false; #prevViewProj = new Float32Array(16);
	#noise = 0; #letters = 0; #atlas = 0; #nebula = 0; #shadowMap = 0; #shadowFbo = 0; #shadowSize = 0; #shadowMap2 = 0; #shadowFbo2 = 0;
	#emptyVao = 0;
	#island!: Mesh; #water!: Mesh; #props!: Mesh; #treeCards!: Mesh; #groundCards!: Mesh; #grass!: Mesh;
	#rocks!: Mesh; #rocksLow!: Mesh; #asteroids!: Mesh; #fish!: Mesh; #fall!: Mesh;
	#fishBuffer = 0;
	/** The buildings' mesh as clusters: one list per range that is drawn as a unit (the first island; each of island2.ts GROUPS). */
	#propClusters: Cluster[][] = [];
	#groundCardClusters: (Cluster & { reach: number })[] = [];
	#smallCards = 0;
	/** The rooms' boxes and openings (light-grid.ts), by zone. */
	#zones: (ZoneGrid | null)[] = [];
	/** The buildings' mesh as it was built, kept until the lights have been sorted by it (#makeLights). */
	#built: { vertices: Float32Array; indices: Uint32Array } | null = null;
	#grassClusters: Cluster[][] = [];
	#islandClusters: Cluster[] = [];
	#waterBox: [Vec3, Vec3] = [[Infinity, -0.01, Infinity], [-Infinity, 0.01, -Infinity]];
	#mirrorViewProj: Float32Array = new Float32Array(16);
	#flowerGroups: { mesh: Mesh; centre: Vec3; radius: number }[] = [];
	#buffers: number[] = [];
	#crown: Vec3 = [0, 0, 0];
	#exposure = 0.4;
	#iris = 0;
	/** Triangles and instances, for the curious. */
	stats = { vertices: 0, cards: 0, grass: 0, lights: 0, drawn: 0, gridMs: 0 };
	#grid = [0, 0, 1, 1, 1];
	#casters: { pos: Vec3; range: number; light: number; slot: number; slot2: number; window: boolean }[] = [];
	/** The lights as they were built (16 floats each, after the zones' headers), as they are this frame, and what changes them. */
	#lightData = new Float32Array(0);
	#lightNow = new Float32Array(0);
	#lightKinds: { kind: 'dusk' | 'always' | 'home' | 'window'; at: number; flicker: number; seed: number; dir: Vec3 }[] = [];
	/** The shadow atlas's places: which caster's maps each holds (-1: none yet). */
	#lampSlots = new Int32Array(LAMP_COLUMNS * LAMP_ROWS).fill(-1);
	#lightBuffer = 0;
	#lampAtlas = 0; #lampFbo = 0; #lampDummy = 0; #plainDepth = 0; #lampTemp = 0; #lampTempFbo = 0;
	#turn = 0;
	#nearViewProj: Float32Array = new Float32Array(16);
	#nearMat: Float32Array = new Float32Array(16);
	#timing: string | null = null;
	#pending: [string, number][] = [];
	/** GPU milliseconds per pass, when `__horaiTimers` is set. */
	timings: Record<string, number> = {};
	/** Every result as it comes ([pass, ms]), when it is an array (set it from the console to start logging). */
	timingLog: [string, number][] | null = null;
	#meter = 0; #meterFbo = 0; #metered = false;

	private constructor(gl: TwilightGL, width: number, height: number, quality: Quality) {
		this.#gl = gl;
		this.#width = width;
		this.#height = height;
		this.quality = quality;

	}

	static async create(gl: TwilightGL, width: number, height: number, quality: Quality, progress: (fraction: number, label: string) => void): Promise<Renderer> {
		const r = new Renderer(gl, width, height, quality);
		await r.#build(progress);
		return r;
	}

	get crown(): Vec3 {
		return this.#crown;
	}

	// -- building --------------------------------------------------------------------------------------------------------

	#compile(type: number, name: string, source: string, defines: string[]): number {
		const gl = this.#gl;
		// #include "x.glsl": the files in INCLUDES, pasted in (common.glsl first: the others build on it).
		let code = source.replace(/#include "([\w.-]+)"/g, (line, file: string) => INCLUDES[file] ?? line);
		if (defines.length) code = code.replace(/^(#version[^\n]*\n)/, `$1${defines.map((d) => `#define ${d}\n`).join('')}`);
		const s = gl.glCreateShader(type);
		gl.glShaderSource(s, code);
		gl.glCompileShader(s);
		if (!gl.glGetShaderiv(s, GL_COMPILE_STATUS)) throw new Error(`${name} does not compile:\n${gl.glGetShaderInfoLog(s)}`);
		return s;
	}

	#program(name: string, vertex: string, fragment: string, defines: string[] = []): number {
		const gl = this.#gl;
		const p = gl.glCreateProgram();
		const vs = this.#compile(GL_VERTEX_SHADER, `${name} (vertex)`, vertex, defines);
		const fs = this.#compile(GL_FRAGMENT_SHADER, `${name} (fragment)`, fragment, [...defines, 'FRAGMENT']);
		gl.glAttachShader(p, vs);
		gl.glAttachShader(p, fs);
		gl.glLinkProgram(p);
		gl.glDeleteShader(vs);
		gl.glDeleteShader(fs);
		if (!gl.glGetProgramiv(p, GL_LINK_STATUS)) throw new Error(`${name} does not link:\n${gl.glGetProgramInfoLog(p)}`);
		return p;
	}

	#buffer(data: Float32Array | Uint32Array, target: number = GL_ARRAY_BUFFER, usage: number = GL_STATIC_DRAW): number {
		const gl = this.#gl;
		const [b] = gl.glGenBuffers(1);
		gl.glBindBuffer(target, b);
		gl.glBufferData(target, data, usage);
		this.#buffers.push(b);
		return b;
	}

	/** Binds `buffer` and points float attributes at it: sizes[i] floats for attribute first + i. */
	#attributes(buffer: number, first: number, sizes: number[], divisor = 0) {
		const gl = this.#gl;
		const stride = sizes.reduce((a, b) => a + b, 0) * 4;
		gl.glBindBuffer(GL_ARRAY_BUFFER, buffer);
		let offset = 0;
		sizes.forEach((size, i) => {
			gl.glEnableVertexAttribArray(first + i);
			gl.glVertexAttribPointer(first + i, size, GL_FLOAT, false, stride, offset);
			if (divisor) gl.glVertexAttribDivisor(first + i, divisor);
			offset += size * 4;
		});
	}

	#vao(): number {
		const [v] = this.#gl.glGenVertexArrays(1);
		this.#gl.glBindVertexArray(v);
		return v;
	}

	#indexed(vertices: Float32Array, indices: Uint32Array, sizes: number[]): Mesh {
		const vao = this.#vao();
		this.#attributes(this.#buffer(vertices), 0, sizes);
		this.#buffer(indices, GL_ELEMENT_ARRAY_BUFFER);
		this.stats.vertices += vertices.length / sizes.reduce((a, b) => a + b, 0);
		return { vao, count: indices.length, instances: 1 };
	}

	async #build(progress: (fraction: number, label: string) => void) {
		const gl = this.#gl;
		progress(0.02, 'Compiling shaders');
		await tick();
		const sources: [string, string, string, string[]?][] = [
			['terrain', terrainVert, terrainFrag], ['props', propsVert, propsFrag], ['propsEarly', propsVert, propsFrag, ['EARLY_Z']],
			['propsEarly1', propsVert, propsFrag, ['EARLY_Z', 'PROPS_CLASS 1']], ['propsEarly2', propsVert, propsFrag, ['EARLY_Z', 'PROPS_CLASS 2']], ['propsEarly3', propsVert, propsFrag, ['EARLY_Z', 'PROPS_CLASS 3']], ['cards', cardsVert, cardsFrag], ['cardsPre', cardsVert, cardsFrag, ['DEPTH_ONLY']], ['cardsEarly', cardsVert, cardsFrag, ['EARLY_Z']],
			['grass', grassVert, grassFrag], ['flowers', flowersVert, flowersFrag], ['rocks', rocksVert, rocksFrag], ['fish', fishVert, fishFrag],
			['flyers', flyersVert, flyersFrag], ['particles', particlesVert, particlesFrag], ['water', waterVert, waterFrag],
			['fall', fallVert, fallFrag], ['sky', fullscreenVert, skyFrag], ['nebula', fullscreenVert, nebulaFrag],
			['atlas', fullscreenVert, atlasFrag], ['meter', fullscreenVert, meterFrag], ['atmosphere', fullscreenVert, atmosphereFrag], ['bloom', fullscreenVert, bloomFrag],
			['composite', fullscreenVert, compositeFrag], ['fxaa', fullscreenVert, fxaaFrag],
			['iblGround', fullscreenVert, iblGroundFrag], ['iblFilter', fullscreenVert, iblFilterFrag], ['iblBrdf', fullscreenVert, iblBrdfFrag],
			['ssao', fullscreenVert, ssaoFrag], ['ssaoBlur', fullscreenVert, ssaoBlurFrag], ['lampMoments', fullscreenVert, lampMomentsFrag],
			['terrainDepth', terrainVert, depthFrag, ['SHADOW_PASS']], ['propsDepth', propsVert, depthFrag, ['SHADOW_PASS']],
			['rocksDepth', rocksVert, depthFrag, ['SHADOW_PASS']], ['cardsDepth', cardsVert, depthFrag, ['SHADOW_PASS', 'CUTOUT']]
		];
		this.#P = {};
		for (let i = 0; i < sources.length; i++) {
			const [name, vs, fs, defines] = sources[i];
			this.#P[name] = this.#program(name, vs, fs, defines);
			progress(0.02 + 0.4 * ((i + 1) / sources.length), `Compiling shaders: ${name}`);
			await tick();
		}
		const P = this.#P;
		const u = (key: string, program: number, name: string) => (this.#U[key] = gl.glGetUniformLocation(program, name));
		u('particlesKind', P.particles, 'uKind'); u('particlesOrigin', P.particles, 'uOrigin'); u('particlesDir', P.particles, 'uDir');
		u('flyersKind', P.flyers, 'uKind'); u('flyersOrigin', P.flyers, 'uOrigin');
		u('waterStream', P.water, 'uStream');
		u('nebulaFace', P.nebula, 'uFace');
		u('bloomMode', P.bloom, 'uMode'); u('bloomThreshold', P.bloom, 'uThreshold');
		u('meterRate', P.meter, 'uRate');
		u('compositeSun', P.composite, 'uSun'); u('compositePost', P.composite, 'uPost'); u('compositeTint', P.composite, 'uTint');
		u('fxaaParams', P.fxaa, 'uParams');
		u('compositeDebug', P.composite, 'uDebug');
		u('filterMode', P.iblFilter, 'uMode'); u('filterParams', P.iblFilter, 'uParams'); u('filterPlanet', P.iblFilter, 'uPlanet');
		u('blurStep', P.ssaoBlur, 'uStep'); u('filterFace', P.iblFilter, 'uFace');
		u('momentsFrom', P.lampMoments, 'uFrom'); u('momentsTo', P.lampMoments, 'uTo'); u('momentsBlur', P.lampMoments, 'uBlur');

		gl.glClipControl(GL_LOWER_LEFT, GL_ZERO_TO_ONE);
		this.#emptyVao = this.#vao();

		// Textures made here: noise (CPU), the atlas and the nebula (painted by shaders).
		progress(0.44, 'Painting textures');
		await tick();
		[this.#noise] = gl.glCreateTextures(GL_TEXTURE_2D, 1);
		gl.glTextureStorage2D(this.#noise, 11, GL_RGBA8, NOISE_SIZE, NOISE_SIZE);
		gl.glTextureSubImage2D(this.#noise, 0, 0, 0, NOISE_SIZE, NOISE_SIZE, GL_RGBA, GL_UNSIGNED_BYTE, makeNoise());
		gl.glGenerateTextureMipmap(this.#noise);
		gl.glTextureParameteri(this.#noise, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
		gl.glTextureParameteri(this.#noise, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
		gl.glTextureParameterf(this.#noise, GL_TEXTURE_MAX_ANISOTROPY, 8);

		// The interiors' lettering: words drawn with the browser's fonts (lettering.ts), one byte a texel.
		[this.#letters] = gl.glCreateTextures(GL_TEXTURE_2D, 1);
		gl.glTextureStorage2D(this.#letters, 5, GL_R8, LETTER_SHEET, LETTER_SHEET_HEIGHT);
		gl.glTextureSubImage2D(this.#letters, 0, 0, 0, LETTER_SHEET, LETTER_SHEET_HEIGHT, GL_RED, GL_UNSIGNED_BYTE, makeLettering());
		gl.glGenerateTextureMipmap(this.#letters);
		gl.glTextureParameteri(this.#letters, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
		gl.glTextureParameteri(this.#letters, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
		gl.glTextureParameteri(this.#letters, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		gl.glTextureParameteri(this.#letters, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		gl.glTextureParameterf(this.#letters, GL_TEXTURE_MAX_ANISOTROPY, 8);

		const ATLAS = 1024;
		[this.#atlas] = gl.glCreateTextures(GL_TEXTURE_2D, 1);
		gl.glTextureStorage2D(this.#atlas, 9, GL_RGBA8, ATLAS, ATLAS);
		gl.glTextureParameteri(this.#atlas, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
		gl.glTextureParameteri(this.#atlas, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
		gl.glTextureParameteri(this.#atlas, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		gl.glTextureParameteri(this.#atlas, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		gl.glTextureParameteri(this.#atlas, 0x813b /* GL_TEXTURE_MAX_LOD */, 5);   // beyond that the sprites would bleed into each other
		const [bake] = gl.glCreateFramebuffers(1);
		gl.glBindFramebuffer(GL_FRAMEBUFFER, bake);
		gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, this.#atlas, 0);
		gl.glDisable(GL_DEPTH_TEST);
		gl.glDisable(GL_BLEND);
		gl.glViewport(0, 0, ATLAS, ATLAS);
		gl.glUseProgram(P.atlas);
		gl.glDrawArrays(GL_TRIANGLES, 0, 3);
		gl.glGenerateTextureMipmap(this.#atlas);

		const CUBE = 640;
		[this.#nebula] = gl.glCreateTextures(GL_TEXTURE_CUBE_MAP, 1);
		gl.glTextureStorage2D(this.#nebula, 1, GL_RGBA16F, CUBE, CUBE);
		gl.glTextureParameteri(this.#nebula, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
		gl.glTextureParameteri(this.#nebula, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
		gl.glViewport(0, 0, CUBE, CUBE);
		gl.glUseProgram(P.nebula);
		for (let face = 0; face < 6; face++) {
			gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_CUBE_MAP_POSITIVE_X + face, this.#nebula, 0);
			gl.glUniform1i(this.#U.nebulaFace, face);
			gl.glDrawArrays(GL_TRIANGLES, 0, 3);
		}

		// Image-based lighting. The environment cube (the sky and the ground as the island sees them) is drawn and
		// filtered a little every frame (#environment); the BRDF's table is baked here, once.
		const cube = (size: number, levels: number) => {
			const [t] = gl.glCreateTextures(GL_TEXTURE_CUBE_MAP, 1);
			gl.glTextureStorage2D(t, levels, GL_RGBA16F, size, size);
			gl.glTextureParameteri(t, GL_TEXTURE_MIN_FILTER, levels > 1 ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR);
			gl.glTextureParameteri(t, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
			return t;
		};
		const flat = (size: number, levels: number) => {
			const [t] = gl.glCreateTextures(GL_TEXTURE_2D, 1);
			gl.glTextureStorage2D(t, levels, GL_RGBA16F, size, size);
			gl.glTextureParameteri(t, GL_TEXTURE_MIN_FILTER, levels > 1 ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR);
			gl.glTextureParameteri(t, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
			gl.glTextureParameteri(t, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			gl.glTextureParameteri(t, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			return t;
		};
		this.#envRaw = cube(CUBE_SIZE, Math.log2(CUBE_SIZE) + 1);
		this.#env = flat(ENV_SIZE, ENV_LOD + 1);
		this.#irradiance = flat(IRRADIANCE_SIZE, 1);
		this.#envCube = cube(ENV_CUBE, ENV_LOD + 1);
		this.#irradianceCube = cube(IRRADIANCE_CUBE, 1);
		gl.glEnable(0x884f /* GL_TEXTURE_CUBE_MAP_SEAMLESS */);
		this.#brdfLut = flat(64, 1);
		gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, this.#brdfLut, 0);
		gl.glViewport(0, 0, 64, 64);
		gl.glUseProgram(P.iblBrdf);
		gl.glDrawArrays(GL_TRIANGLES, 0, 3);
		gl.glBindFramebuffer(GL_FRAMEBUFFER, 0);
		gl.glDeleteFramebuffers(1, [bake]);
		[this.#envFbo] = gl.glCreateFramebuffers(1);

		// Geometry.
		progress(0.5, 'Raising the island');
		await tick();
		const island = buildIsland();
		// (In squares of 12 m, culled on their own: most of the ground is behind the camera or, for the lake's mirror image,
		// under the water.)
		this.#islandClusters = clusterTriangles(island.vertices, 8, island.indices, 0, island.indices.length, 12, 0.05);
		this.#island = this.#indexed(island.vertices, island.indices, [3, 3, 2]);
		this.#water = { vao: this.#vao(), count: island.waterIndices.length, instances: 1 };
		// (The water's extent, flat at y = 0: what of the mirror image can ever be looked up.)
		for (const i of island.waterIndices)
			for (const c of [0, 2]) {
				this.#waterBox[0][c] = Math.min(this.#waterBox[0][c], island.vertices[i * 8 + c]);
				this.#waterBox[1][c] = Math.max(this.#waterBox[1][c], island.vertices[i * 8 + c]);
			}
		this.#attributes(this.#buffers[this.#buffers.length - 2], 0, [3, 3, 2]);
		this.#buffer(island.waterIndices, GL_ELEMENT_ARRAY_BUFFER);

		progress(0.6, 'Growing the trees');
		await tick();
		const builder = new MeshBuilder();
		const trees = buildTrees(builder);
		this.#crown = trees.crown;
		buildRoots(builder);
		progress(0.68, 'Building the house and the torii');
		await tick();
		buildArchitecture(builder);
		const props = builder.finish();
		// Squares of 12 m, each culled on its own (the wind chime's strip is the one thing props.vert moves: 10 cm at most).
		// Within each, the triangles go by class of material (props.frag PROPS_CLASS: 1 below 40, 2 the garden's decor
		// 40..59, 3 the second island's 60..99; 0 a triangle whose corners disagree), each drawn with a program of its own.
		const S = MeshBuilder.STRIDE;
		const classOf = (m: number) => (m < 39.5 ? 1 : m < 59.5 ? 2 : 3);
		const kindOf = (t: number) => {
			const a = classOf(props.vertices[props.indices[t] * S + 8]);
			return classOf(props.vertices[props.indices[t + 1] * S + 8]) === a && classOf(props.vertices[props.indices[t + 2] * S + 8]) === a ? a : 0;
		};
		// What furnishes a room (the groups drawn only from near, island2.ts) is sorted by room as well, in squares of
		// 2 m: a triangle belongs to a room if its corners are all well inside the room's box (zones.ts), and is then
		// drawn only for an eye that can see into that room (the scene pass below). Everything else is of no room.
		const corner: Vec3 = [0, 0, 0];
		const zoneOf = (t: number) => {
			let zone = -1;
			for (let k = 0; k < 3; k++) {
				const v = props.indices[t + k] * S;
				for (const [dx, dz] of [[0.12, 0], [-0.12, 0], [0, 0.12], [0, -0.12]]) {
					corner[0] = props.vertices[v] + dx; corner[1] = props.vertices[v + 1]; corner[2] = props.vertices[v + 2] + dz;
					const z = zoneAt(corner);
					if (z === 0 || (zone >= 0 && z !== zone)) return 0;
					zone = z;
				}
			}
			return zone;
		};
		this.#propClusters = [{ start: 0, end: FIRST_ISLAND.indices }, ...GROUPS].map((g) =>
			'near' in g && g.near ? clusterTriangles(props.vertices, S, props.indices, g.start, g.end, 2, 0.05, kindOf, zoneOf) : clusterTriangles(props.vertices, S, props.indices, g.start, g.end, 12, 0.25, kindOf));
		this.#props = this.#indexed(props.vertices, props.indices, [3, 3, 2, 2]);
		this.#built = { vertices: props.vertices, indices: props.indices };

		const cards = (data: Float32Array): Mesh => {
			const vao = this.#vao();
			this.#attributes(this.#buffer(data), 0, [4, 4, 4], 1);
			return { vao, count: 4, instances: data.length / CARD_FLOATS };
		};
		this.#treeCards = cards(trees.cards);
		// The blossom cards again, tree by tree, forty instances to a card: the twigs and flowers of the near ones
		// (flowers.vert). Only the trees whose crown the camera is within reach of are drawn (see the scene pass).
		this.#flowerGroups = trees.flowers.map((g) => {
			const vao = this.#vao();
			this.#attributes(this.#buffer(g.cards), 0, [4, 4, 4], 40);
			return { mesh: { vao, count: 4, instances: (g.cards.length / CARD_FLOATS) * 40 }, centre: g.centre, radius: g.radius };
		});
		progress(0.74, 'Sowing grass and flowers');
		await tick();
		// The ground's cards in squares of 10 m, culled one by one, the small ones (flowers, a hand high) apart from the
		// large (ferns, bushes): a card is not drawn from further away than where it would be a pixel or so wide.
		const ground = scatterCards(), small: number[] = [], large: number[] = [];
		for (let i = 0; i < ground.length; i += CARD_FLOATS) (ground[i + 3] < 0.3 ? small : large).push(...ground.subarray(i, i + CARD_FLOATS));
		ground.set(small);
		ground.set(large, small.length);
		const count = (this.#smallCards = small.length / CARD_FLOATS);
		this.#groundCardClusters = [...clusterInstances(ground, CARD_FLOATS, 0, count, 10), ...clusterInstances(ground, CARD_FLOATS, count, ground.length / CARD_FLOATS, 10)]
			.map((c) => {
				let size = 0;
				for (let i = c.start; i < c.end; i++) size = Math.max(size, ground[i * CARD_FLOATS + 3]);
				return { ...c, min: c.min.map((x) => x - size) as Vec3, max: c.max.map((x) => x + size) as Vec3, reach: size * CARD_REACH };
			});
		this.#groundCards = cards(ground);
		this.stats.cards = this.#treeCards.instances + this.#groundCards.instances;
		const grass = scatterGrass();
		this.#grass = { vao: this.#vao(), count: 45, instances: grass.length / 8 };
		// In squares of 8 m, culled one by one; the part Low draws (the first 45 %) and the rest each sorted on their own.
		const lowGrass = Math.max(1, Math.floor(this.#grass.instances * 0.45));
		this.#grassClusters = [clusterInstances(grass, 8, 0, lowGrass, 8), clusterInstances(grass, 8, lowGrass, this.#grass.instances, 8)];
		this.#attributes(this.#buffer(grass), 0, [4, 4], 1);
		this.stats.grass = this.#grass.instances;

		progress(0.86, 'Scattering rocks');
		await tick();
		const rocks = (instances: Float32Array, level: number): Mesh => {
			const rock = buildRock(level);
			const rockVertices = this.#buffer(rock.vertices), rockIndices = rock.indices;
			const vao = this.#vao();
			this.#attributes(rockVertices, 0, [3, 3]);
			this.#attributes(this.#buffer(instances), 2, [4, 4, 4], 1);
			this.#buffer(rockIndices, GL_ELEMENT_ARRAY_BUFFER);
			return { vao, count: rockIndices.length, instances: instances.length / 12 };
		};
		const islandRocks = scatterRocks();
		this.#rocks = rocks(islandRocks, 4);
		this.#rocksLow = rocks(islandRocks, 2);
		this.#asteroids = rocks(scatterAsteroids(), 3);

		const fish = buildFish();
		this.#fish = { vao: this.#vao(), count: fish.indices.length, instances: FISH };
		this.#attributes(this.#buffer(fish.vertices), 0, [3, 3, 2]);
		this.#fishBuffer = this.#buffer(new Float32Array(FISH * 8), GL_ARRAY_BUFFER, GL_DYNAMIC_DRAW);
		this.#attributes(this.#fishBuffer, 3, [4, 4], 1);
		this.#buffer(fish.indices, GL_ELEMENT_ARRAY_BUFFER);

		// The waterfall's ribbon: the arc of water leaving the lip at walking pace and falling under the island's pull.
		{
			const ROWS = 48, COLS = 10, T = 6.6;
			const v: number[] = [], idx: number[] = [];
			for (let j = 0; j <= ROWS; j++) {
				const s = j / ROWS, tau = s * s * T; // more rows near the lip, where the arc bends
				const out = 1.7 * tau + 0.2, down = 0.5 * 3.2 * tau * tau;
				const width = WATERFALL.width * (0.55 + 0.35 * Math.sqrt(s) + 0.5 * s);
				for (let i = 0; i <= COLS; i++) {
					const a = (i / COLS) * 2 - 1;
					v.push(
						WATERFALL.x + WATERFALL.dx * (out - 1.2) - WATERFALL.dz * a * width * 0.5, -0.03 - down - 0.15 * a * a,
						WATERFALL.z + WATERFALL.dz * (out - 1.2) + WATERFALL.dx * a * width * 0.5, a, (tau / T)
					);
				}
			}
			for (let j = 0; j < ROWS; j++)
				for (let i = 0; i < COLS; i++) {
					const a = j * (COLS + 1) + i;
					idx.push(a, a + 1, a + COLS + 1, a + 1, a + COLS + 2, a + COLS + 1);
				}
			this.#fall = this.#indexed(new Float32Array(v), new Uint32Array(idx), [3, 2]);
		}
		gl.glBindVertexArray(this.#emptyVao);

		// The per-pass uniform blocks.
		const [frames] = gl.glCreateBuffers(1);
		gl.glNamedBufferStorage(frames, PASSES * STRIDE, null, GL_DYNAMIC_STORAGE_BIT);
		this.#buffers.push(frames);
		this.#frames = frames;

		progress(0.9, 'Waking the village');
		await tick();
		for (const extra of EXTRAS) {
			await extra.init({ gl, program: (name, vs, fs, defines) => this.#program(name, vs, fs, defines), depthFragment: depthFrag });
		}
		gl.glBindVertexArray(this.#emptyVao);
		this.#makeLights();
		this.#makeMeter();

		progress(0.92, 'Preparing the lens');
		await tick();
		this.#makeShadowMap();
		this.#makeTargets();
		progress(1, 'Ready');
	}

	/**
	 * The local lights (lights.ts), once: everything that was built has registered its lamps by now. They go into a
	 * shader storage buffer, and into a grid over both islands seen from above: each 5 m cell lists the lights whose
	 * range reaches it (the always-lit ones first, then the strongest first; twelve at most), so that a fragment
	 * only loops over the few that can matter to it (common.glsl localLights()). The rooms' lights have finer grids
	 * of their own, one a zone, in three dimensions (light-grid.ts): those follow in the same buffer.
	 */
	#makeLights() {
		const gl = this.#gl;
		// The stone lanterns and the hearth were the only lights before there was a registry.
		for (const [x, z] of LANTERNS) addLight({ pos: [x, groundHeight(x, z) + 1.35, z], color: [3.0, 1.65, 0.66], range: 7, flicker: 0.35 });
		addLight({ pos: ROOM_LIGHT, color: [2.2, 1.15, 0.45], range: 7.5, always: 1, flicker: 0.25, shadow: true, size: 0.12 });
		// The buffer: a header a zone (its grid, below), then the lamps outdoors, which go into the grid over the
		// islands (a byte names one there), then the lamps of the rooms (`zone`), room by room.
		const strength = (l: (typeof LIGHTS)[number]) => Math.max(...l.color) * l.range * (l.window ? 2 : 1);   // (the windows first: by day they are a room's main light)
		const outdoor = LIGHTS.filter((l) => !l.zone).slice(0, 255 - ZONES);
		// (Within a room: its windows first, then the lamps that are always on, then a home's lamps, which are off by
		// day, each lot strongest first. A cell of the room's grid lists them in this order: light-grid.ts.)
		const group = (l: (typeof LIGHTS)[number]) => (l.window ? 0 : l.always === 2 ? 2 : 1);
		const indoor = LIGHTS.filter((l) => l.zone).sort((a, c) => a.zone! - c.zone! || group(a) - group(c) || strength(c) - strength(a));
		const lights = [...outdoor, ...indoor];
		const rand = rng(77);
		// The lamps that cast shadows: whatever was built to (`shadow`), every window that lets the day in, and every
		// lamp of a room that lights more than its own corner (a small table lamp's shadows would be those of the
		// things standing round it, thrown large and coarse across the room: its six small maps cannot draw them).
		// There are more of them than the shadow atlas has places: a lamp is given one when the eye comes near it
		// (#bakeLamp), and until then says "no shadow" (-1).
		const casts = (l: (typeof LIGHTS)[number]) => !!(l.shadow || l.window || (l.zone && l.range >= 3.2 && Math.max(...l.color) >= 0.9));
		this.#casters = lights.map((l, light) => ({ pos: l.pos, range: l.range, light, slot: -1, slot2: -1, window: !!l.window })).filter((c) => casts(lights[c.light]));
		// A light's sixteen numbers (common.glsl LocalLight). What changes with the hour and the flames' unrest is
		// worked out once a frame for each light, not at every pixel it lights: #updateLights writes the colour as it
		// is now (and a reach of nothing for a lamp that is off).
		const data = new Float32Array((ZONES + lights.length) * 16);
		this.#lightKinds = lights.map((l) => ({
			kind: l.window ? 'window' : l.always === 2 ? 'home' : l.always ? 'always' : 'dusk',
			at: rand(), flicker: l.flicker ?? 0, seed: (l.zone ?? 0) + 0.9 * rand(), dir: l.dir ?? [0, -1, 0]
		}));
		lights.forEach((l, i) => {
			const d = l.dir ?? [0, -1, 0];
			// (A window: its direction is into the room, its area stands first among its other numbers.)
			data.set([...l.pos, l.range, ...l.color, 0, ...d, l.window ? -3 : l.dir ? (l.cone ?? 0.5) : -2, l.window ?? 0, -1, l.size ?? (l.window ? 0.45 * Math.sqrt(l.window) : 0.07), -1], (ZONES + i) * 16);
		});
		const CELL = 5, x0 = -72, z0 = -76, x1 = ISLAND2.x + ISLAND2.radius + 8, z1 = 76;
		const nx = Math.ceil((x1 - x0) / CELL), nz = Math.ceil((z1 - z0) / CELL);
		// The rooms' grids (light-grid.ts): their cells follow the outdoor grid's in the same buffer, two words each;
		// a zone's header says where its grid stands (corner, 1 / a cell's width), how many cells it has along x, y and
		// z, where they begin, and where the zone's lights begin in this buffer.
		const zoneLights = Array.from({ length: ZONES }, (_, zone) => indoor.filter((l) => l.zone === zone));
		for (const list of zoneLights) if (list.length > 16) throw new Error(`[horai] a room with ${list.length} lights: the grid's cells name sixteen at most`);
		const began = performance.now();
		const rooms = buildLightGrids(this.#built!.vertices, MeshBuilder.STRIDE, this.#built!.indices, zoneLights, casts);
		this.stats.gridMs = Math.round(performance.now() - began);
		this.#zones = rooms.grids;
		this.#built = null;
		const cells = new Uint32Array(nx * nz * 8 + rooms.cells.length);
		cells.set(rooms.cells, nx * nz * 8);
		rooms.grids.forEach((g, zone) => {
			if (g) data.set([...g.min, 1 / GRID_CELL, ...g.size, nx * nz * 8 + g.first * 2, ZONES + outdoor.length + indoor.findIndex((l) => l.zone === zone)], zone * 16);
		});
		for (let j = 0; j < nz; j++)
			for (let i = 0; i < nx; i++) {
				// A light reaches the cell if its range touches the cell's square.
				const cx = x0 + (i + 0.5) * CELL, cz = z0 + (j + 0.5) * CELL;
				const reach = outdoor
					.map((l, k) => ({ l, k }))
					.filter(({ l }) => Math.hypot(Math.max(Math.abs(l.pos[0] - cx) - CELL / 2, 0), Math.max(Math.abs(l.pos[2] - cz) - CELL / 2, 0)) < l.range)
					.sort((a, b) => (b.l.always ?? 0) - (a.l.always ?? 0) || strength(b.l) - strength(a.l))
					.slice(0, 28);
				const o = (j * nx + i) * 8;
				cells[o] = reach.length | (reach.filter(({ l }) => l.always).length << 8);
				reach.forEach(({ k }, n) => (cells[o + 1 + (n >> 2)] |= (ZONES + k) << ((n & 3) * 8)));
			}
		this.#lightData = data;
		this.#lightNow = data.slice();
		const [lightBuffer, gridBuffer] = gl.glCreateBuffers(2);
		gl.glNamedBufferStorage(lightBuffer, data.byteLength, data, GL_DYNAMIC_STORAGE_BIT);
		this.#lightBuffer = lightBuffer;
		gl.glNamedBufferStorage(gridBuffer, cells.byteLength, cells, 0);
		gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, lightBuffer);
		gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, gridBuffer);
		this.#buffers.push(lightBuffer, gridBuffer);
		this.#grid = [x0, z0, 1 / CELL, nx, nz];
		this.stats.lights = lights.length;
		// A sampler that reads a depth map as plain depths (the sun's map over the second island is also looked at
		// that way, common.glsl sunShadowSoft(), besides through its own comparing sampler).
		[this.#plainDepth] = gl.glCreateSamplers(1);
		gl.glSamplerParameteri(this.#plainDepth, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		gl.glSamplerParameteri(this.#plainDepth, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		gl.glSamplerParameteri(this.#plainDepth, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		gl.glSamplerParameteri(this.#plainDepth, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		// (Until the atlas is wanted, on High, a texel stands in for it.)
		[this.#lampDummy] = gl.glCreateTextures(GL_TEXTURE_2D, 1);
		gl.glTextureStorage2D(this.#lampDummy, 1, GL_DEPTH_COMPONENT16, 4, 4);
		gl.glTextureParameteri(this.#lampDummy, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		gl.glTextureParameteri(this.#lampDummy, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	}

	/**
	 * The lamps' shadows. A shadow-casting lamp (or window) has six depth maps, the faces of a cube around it, side by
	 * side in one atlas; LAMP_COLUMNS such cubes to a row. A room and what stands in it do not move, so a lamp's maps
	 * are drawn once and kept. The atlas has places for the lamps round the eye, not for all there are: each call
	 * gives the nearest lamp that has none a place, a free one or that of the lamp furthest from the eye, and draws
	 * its maps: one lamp a frame, which is why arriving somewhere costs a few frames of a millisecond more and
	 * nothing after. Returns whether it drew (the caller's GL state is then changed: framebuffer, viewport, scissor,
	 * program, vertex array, the uniform block's binding).
	 */
	#bakeLamp(eye: Vec3, drawRuns: (clusters: Cluster[]) => void): boolean {
		const gl = this.#gl;
		const away = (c: { pos: Vec3; range: number }) => Math.hypot(c.pos[0] - eye[0], c.pos[1] - eye[1], c.pos[2] - eye[2]) - c.range;
		let next = -1, nearest = 12;
		this.#casters.forEach((c, i) => {
			const d = away(c);
			if (c.slot < 0 && d < nearest) [next, nearest] = [i, d];
		});
		if (next < 0) return false;
		const l = this.#casters[next];
		// A lamp takes one place in the atlas, a window two (its two smooth maps: see below).
		const need = l.window ? 2 : 1;
		const says = (c: { light: number; slot: number; slot2: number }) => {
			const o = (ZONES + c.light) * 16;
			this.#lightData[o + 13] = this.#lightNow[o + 13] = c.slot;
			this.#lightData[o + 15] = this.#lightNow[o + 15] = c.slot2;
		};
		const free = () => [...this.#lampSlots.keys()].filter((k) => this.#lampSlots[k] < 0);
		while (free().length < need) {
			// (No place free: the furthest lamp's, if that lamp is clearly further away than this one.)
			let furthest = nearest + 2, old = -1;
			this.#casters.forEach((c, i) => {
				const d = c.slot >= 0 ? away(c) : -Infinity;
				if (d > furthest) [old, furthest] = [i, d];
			});
			if (old < 0) return false;
			const c = this.#casters[old];
			this.#lampSlots[c.slot] = -1;
			if (c.slot2 >= 0) this.#lampSlots[c.slot2] = -1;
			c.slot = c.slot2 = -1;
			says(c);
		}
		const [slot, slot2] = free();
		const T = LAMP_TILE;
		const depthTexture = (width: number, height: number) => {
			const [texture] = gl.glCreateTextures(GL_TEXTURE_2D, 1);
			gl.glTextureStorage2D(texture, 1, GL_DEPTH_COMPONENT16, width, height);
			// (Read as plain depths, four texels at a time: common.glsl lampShadow() compares and weighs them itself.)
			gl.glTextureParameteri(texture, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			gl.glTextureParameteri(texture, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			gl.glTextureParameteri(texture, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			gl.glTextureParameteri(texture, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			const [fbo] = gl.glCreateFramebuffers(1);
			gl.glNamedFramebufferTexture(fbo, GL_DEPTH_ATTACHMENT, texture, 0);
			return [texture, fbo];
		};
		if (!this.#lampAtlas) {
			[this.#lampAtlas, this.#lampFbo] = depthTexture(LAMP_COLUMNS * 6 * T, LAMP_ROWS * T);
			[this.#lampTemp, this.#lampTempFbo] = depthTexture(6 * T, 2 * T);
		}
		l.slot = slot;
		this.#lampSlots[slot] = next;
		gl.glBindFramebuffer(GL_FRAMEBUFFER, this.#lampFbo);
		gl.glUseProgram(this.#P.propsDepth);
		gl.glBindVertexArray(this.#props.vao);
		gl.glEnable(GL_SCISSOR_TEST);
		const block = new Float32Array(BLOCK);
		block[68] = 2;
		// (What can be in a lamp's light: the clusters its range touches, of its own island.)
		const reach = this.#propClusters.flat()
			.filter((c) => [0, 1, 2].every((k) => c.min[k] < l.pos[k] + l.range && c.max[k] > l.pos[k] - l.range))
			.sort((a, c) => a.start - c.start);
		const origin = (place: number): [number, number] => [(place % LAMP_COLUMNS) * 6 * T, Math.floor(place / LAMP_COLUMNS) * T];
		// (A face looks a little wider than its 90 degrees, so that the texels round a point at its edge are all its
		// own: by two texels for a lamp, by ten for a window, whose maps are blurred that far.)
		const near = LAMP_NEAR, far = l.range, f = (T - (l.window ? 2 * WINDOW_BORDER : 4)) / T, e = l.pos, k = far / (far - near);
		const [ox, oy] = origin(slot);
		CUBE_FACES.forEach(([fw, rt, up], face) => {
			// clip = (f x, f y, depth 0..1 from near to far, distance along the face's axis)
			const m = new Float32Array(16);
			for (let c = 0; c < 3; c++) {
				m[c * 4] = f * rt[c];
				m[c * 4 + 1] = f * up[c];
				m[c * 4 + 2] = k * fw[c];
				m[c * 4 + 3] = fw[c];
			}
			m[12] = -f * dot(rt, e);
			m[13] = -f * dot(up, e);
			m[14] = -k * dot(fw, e) - k * near;
			m[15] = -dot(fw, e);
			block.set(m, 0);
			gl.glNamedBufferSubData(this.#frames, LAMP_PASS * STRIDE, block);
			gl.glBindBufferRange(GL_UNIFORM_BUFFER, 0, this.#frames, LAMP_PASS * STRIDE, BLOCK * 4);
			gl.glViewport(ox + face * T, oy, T, T);
			gl.glScissor(ox + face * T, oy, T, T);
			gl.glClear(GL_DEPTH_BUFFER_BIT);
			const planes = frustumPlanes(m);
			drawRuns(reach.filter((c) => boxVisible(planes, c.min, c.max)));
		});
		if (l.window) {
			// A window's six depth maps become two smooth maps (shaders/lamp-moments.frag): the blurred depth in this
			// place of the atlas, the blurred square of the depth in a second one. Along x into a strip kept for the
			// purpose, along y back into the atlas.
			l.slot2 = slot2;
			this.#lampSlots[slot2] = next;
			const U = this.#U;
			gl.glUseProgram(this.#P.lampMoments);
			gl.glBindVertexArray(this.#emptyVao);
			gl.glDisable(GL_POLYGON_OFFSET_FILL);
			gl.glDepthFunc(GL_ALWAYS);
			const strip = (fbo: number, source: number, from: number[], to: [number, number], blur: number[]) => {
				gl.glBindFramebuffer(GL_FRAMEBUFFER, fbo);
				gl.glBindTextureUnit(12, source);
				gl.glViewport(to[0], to[1], 6 * T, T);
				gl.glScissor(to[0], to[1], 6 * T, T);
				gl.glUniform4f(U.momentsFrom, from[0], from[1], from[2], from[3]);
				gl.glUniform4f(U.momentsTo, to[0], to[1], T, 0);
				gl.glUniform4f(U.momentsBlur, blur[0], blur[1], WINDOW_BLUR, near / far);
				gl.glDrawArrays(GL_TRIANGLES, 0, 3);
			};
			strip(this.#lampTempFbo, this.#lampAtlas, [ox, oy, 0, 1], [0, 0], [1, 0]);
			strip(this.#lampTempFbo, this.#lampAtlas, [ox, oy, 0, 2], [0, T], [1, 0]);
			strip(this.#lampFbo, this.#lampTemp, [0, 0, 1, 0], [ox, oy], [0, 1]);
			strip(this.#lampFbo, this.#lampTemp, [0, T, 1, 0], origin(slot2), [0, 1]);
			gl.glBindTextureUnit(12, 0);
			gl.glDepthFunc(GL_LESS);
			gl.glEnable(GL_POLYGON_OFFSET_FILL);
		}
		gl.glDisable(GL_SCISSOR_TEST);
		// (Only now does the lamp's entry say where its maps are: nothing reads a place half drawn.)
		says(l);
		gl.glNamedBufferSubData(this.#lightBuffer, 0, this.#lightNow);
		return true;
	}

	/**
	 * The lights as they are this frame: each lamp's colour times how far it is on (the dusk-to-dawn lamps come on one
	 * after another, a home's lamps whenever it is dark outside) and its flame's unrest; a window's colour times the
	 * brightness of the sky outside it. A light that gives nothing gets a reach of nothing, and no fragment looks at
	 * it twice.
	 */
	#updateLights(time: number, daylight: number, lamps: number, sky: (dir: Vec3) => number) {
		const base = this.#lightData, now = this.#lightNow;
		const home = 1 - smoothstep(0.25, 0.6, daylight);
		this.#lightKinds.forEach((l, i) => {
			const o = (ZONES + i) * 16;
			let on = l.kind === 'window' ? (daylight < 0.03 ? 0 : sky(l.dir)) : l.kind === 'home' ? home : l.kind === 'always' ? 1 : smoothstep(l.at, l.at + 0.25, lamps * 1.25);
			// (A flame's unrest: two slow beats and a fast flutter.)
			if (l.flicker > 0) on *= 1 - l.flicker * (0.5 + 0.5 * Math.sin(time * 5.3 + l.seed * 40) * Math.sin(time * 3.1 + l.seed * 17)) * (0.7 + 0.3 * Math.sin(time * 19 + l.seed * 91));
			now[o + 3] = on > 0 ? base[o + 3] : 0;
			for (let c = 4; c < 7; c++) now[o + c] = base[o + c] * on;
		});
		this.#gl.glNamedBufferSubData(this.#lightBuffer, 0, now);
	}

	/** The auto-exposure's meter: a single RGBA16F texel and its framebuffer. */
	#makeMeter() {
		const gl = this.#gl;
		[this.#meter] = gl.glCreateTextures(GL_TEXTURE_2D, 1);
		gl.glTextureStorage2D(this.#meter, 1, GL_RGBA16F, 1, 1);
		[this.#meterFbo] = gl.glCreateFramebuffers(1);
		gl.glNamedFramebufferTexture(this.#meterFbo, GL_COLOR_ATTACHMENT0, this.#meter, 0);
	}

	#makeShadowMap() {
		const gl = this.#gl;
		const size = this.quality === 'high' ? 2048 : 1024;
		if (size === this.#shadowSize) return;
		if (this.#shadowMap) {
			gl.glDeleteFramebuffers(2, [this.#shadowFbo, this.#shadowFbo2]);
			gl.glDeleteTextures(2, [this.#shadowMap, this.#shadowMap2]);
		}
		this.#shadowSize = size;
		this.#turn = 0;
		// Two maps of the same size: the first island's, and the second's (a third as wide, so three times as fine).
		for (let which = 0; which < 2; which++) {
		const [t] = gl.glCreateTextures(GL_TEXTURE_2D, 1);
		// (The first island's is two maps side by side: the whole island, and the ground round the eye: see #frame.)
		gl.glTextureStorage2D(t, 1, GL_DEPTH_COMPONENT32F, which === 0 ? size * 2 : size, size);
		gl.glTextureParameteri(t, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
		gl.glTextureParameteri(t, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
		gl.glTextureParameteri(t, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		gl.glTextureParameteri(t, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		gl.glTextureParameteri(t, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
		gl.glTextureParameteri(t, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
		const [f] = gl.glCreateFramebuffers(1);
		gl.glNamedFramebufferTexture(f, GL_DEPTH_ATTACHMENT, t, 0);
		if (which === 0) [this.#shadowMap, this.#shadowFbo] = [t, f];
		else [this.#shadowMap2, this.#shadowFbo2] = [t, f];
		}
	}

	#makeTargets() {
		const gl = this.#gl;
		const w = Math.max(16, this.#width), h = Math.max(16, this.#height);
		if (this.#T && this.#T.w === w && this.#T.h === h) return;
		this.#aoValid = false;
		if (this.#T) {
			for (let i = 0; i < 8; i++) gl.glBindTextureUnit(i, 0);
			gl.glBindTextureUnit(10, 0);
			gl.glDeleteFramebuffers(this.#T.fbos.length, this.#T.fbos);
			gl.glDeleteTextures(this.#T.textures.length, this.#T.textures);
		}
		const textures: number[] = [], fbos: number[] = [];
		const texture = (format: number, tw: number, th: number, filter: number = GL_LINEAR) => {
			const [t] = gl.glCreateTextures(GL_TEXTURE_2D, 1);
			gl.glTextureStorage2D(t, 1, format, tw, th);
			gl.glTextureParameteri(t, GL_TEXTURE_MIN_FILTER, filter);
			gl.glTextureParameteri(t, GL_TEXTURE_MAG_FILTER, filter);
			gl.glTextureParameteri(t, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			gl.glTextureParameteri(t, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			textures.push(t);
			return t;
		};
		const framebuffer = (color: number, depth = 0) => {
			const [f] = gl.glCreateFramebuffers(1);
			gl.glNamedFramebufferTexture(f, GL_COLOR_ATTACHMENT0, color, 0);
			if (depth) gl.glNamedFramebufferTexture(f, GL_DEPTH_ATTACHMENT, depth, 0);
			fbos.push(f);
			return f;
		};
		const hw = Math.max(8, w >> 1), hh = Math.max(8, h >> 1);
		const hdr = texture(GL_RGBA16F, w, h), depth = texture(GL_DEPTH_COMPONENT32F, w, h, GL_NEAREST);
		const copy = texture(GL_RGBA16F, w, h), hdr2 = texture(GL_RGBA16F, w, h), ldr = texture(GL_RGBA8, w, h);
		// (The lake's mirror image at a third of the size each way: the ripples blur it more than that anyway.)
		const mw = Math.max(8, Math.round(w / 3)), mh = Math.max(8, Math.round(h / 3));
		const reflection = texture(GL_RGBA16F, mw, mh), reflectionDepth = texture(GL_DEPTH_COMPONENT32F, mw, mh, GL_NEAREST);
		const roomMirror = texture(GL_RGBA16F, hw, hh), roomMirrorDepth = texture(GL_DEPTH_COMPONENT32F, hw, hh, GL_NEAREST);
		const bloom = Array.from({ length: BLOOM_LEVELS }, (_, i) => {
			const bw = Math.max(2, w >> (i + 1)), bh = Math.max(2, h >> (i + 1));
			const t = texture(GL_RGBA16F, bw, bh);
			return { texture: t, fbo: framebuffer(t), w: bw, h: bh };
		});
		const ao = [texture(GL_RGBA16F, hw, hh), texture(GL_RGBA16F, hw, hh)], aoBlur = texture(GL_RGBA16F, hw, hh);
		this.#T = {
			w, h, hdr, depth, copy, hdr2, ldr, reflection, reflectionDepth,
			ao, aoFbo: ao.map((t) => framebuffer(t)), aoBlur, aoBlurFbo: framebuffer(aoBlur),
			hdrFbo: framebuffer(hdr, depth), copyFbo: framebuffer(copy), hdr2Fbo: framebuffer(hdr2), ldrFbo: framebuffer(ldr),
			reflectionFbo: framebuffer(reflection, reflectionDepth), roomMirror, roomMirrorFbo: framebuffer(roomMirror, roomMirrorDepth), bloom, textures, fbos
		};
	}

	/** The canvas's drawing buffer changed size. */
	resize(width: number, height: number) {
		this.#width = width;
		this.#height = height;
		this.#makeTargets();
	}

	setQuality(quality: Quality) {
		this.quality = quality;

		for (let i = 0; i < 8; i++) this.#gl.glBindTextureUnit(i, 0);
		this.#makeShadowMap();
		this.#makeTargets();
	}

	// -- a frame ---------------------------------------------------------------------------------------------------------

	/**
	 * The environment maps that shade() lights everything with, kept up to date as the island orbits: the sun sets
	 * behind the planet, the planet's phase turns, night falls. One small step per frame (a cube face of sky, or a mip
	 * of the filtered map), a whole round in a sixth of a second; all of it at once (`full`) at the start and when
	 * the time of day jumps.
	 *   raw         sky.frag per face (blocks 3..8 are its cameras, with the sun's disc turned off: the sun is a light
	 *               of its own), then ibl-ground.frag over it: the dome's air and the island below; then its mips
	 *   irradiance  ibl-filter.frag, mode 1: the cosine-weighted sum, for matte surfaces
	 *   filtered    ibl-filter.frag, mode 0: mip m is the raw map blurred by the GGX lobe of roughness m / ENV_LOD
	 */
	#environment(full: boolean) {
		const gl = this.#gl, P = this.#P, U = this.#U;
		gl.glBindFramebuffer(GL_FRAMEBUFFER, this.#envFbo);
		gl.glDisable(GL_DEPTH_TEST);
		gl.glDisable(GL_BLEND);
		gl.glBindVertexArray(this.#emptyVao);
		// (Nothing that is being drawn into may be bound for reading.)
		gl.glBindTextureUnit(7, 0);
		gl.glBindTextureUnit(8, 0);
		gl.glBindTextureUnit(14, 0);
		gl.glBindTextureUnit(15, 0);
		const sky = (face: number) => {
			gl.glBindBufferRange(GL_UNIFORM_BUFFER, 0, this.#frames, (3 + face) * STRIDE, BLOCK * 4);
			gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_CUBE_MAP_POSITIVE_X + face, this.#envRaw, 0);
			gl.glViewport(0, 0, CUBE_SIZE, CUBE_SIZE);
			gl.glUseProgram(P.sky);
			gl.glDrawArrays(GL_TRIANGLES, 0, 3);
			gl.glEnable(GL_BLEND);
			gl.glBlendFunc(GL_ONE, GL_SRC_ALPHA);
			gl.glUseProgram(P.iblGround);
			gl.glDrawArrays(GL_TRIANGLES, 0, 3);
			gl.glDisable(GL_BLEND);
		};
		const cubes = this.#cubeMode;
		const filter = (mode: number, texture: number, level: number, size: number, samples = 0) => {
			gl.glBindTextureUnit(11, this.#envRaw);
			gl.glUseProgram(P.iblFilter);
			gl.glUniform1i(U.filterMode, mode);
			gl.glUniform4f(U.filterPlanet, PLANET_DIR[0], PLANET_DIR[1], PLANET_DIR[2], Math.cos(PLANET_ANGULAR));
			if (cubes) {
				// (The comparison: the same filtering into the faces of a cube map.)
				const target = texture === this.#irradiance ? this.#irradianceCube : this.#envCube;
				const n = Math.max(1, (target === this.#irradianceCube ? IRRADIANCE_CUBE : ENV_CUBE) >> level);
				gl.glUniform4f(U.filterParams, CUBE_SIZE, level / ENV_LOD, samples, n);
				gl.glViewport(0, 0, n, n);
				for (let face = 0; face < 6; face++) {
					gl.glUniform1i(U.filterFace, face);
					gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_CUBE_MAP_POSITIVE_X + face, target, level);
					gl.glDrawArrays(GL_TRIANGLES, 0, 3);
				}
				gl.glBindTextureUnit(11, 0);
				return;
			}
			gl.glUniform1i(U.filterFace, -1);
			gl.glUniform4f(U.filterParams, CUBE_SIZE, level / ENV_LOD, samples, size >> level);
			gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, level);
			gl.glViewport(0, 0, size >> level, size >> level);
			gl.glDrawArrays(GL_TRIANGLES, 0, 3);
			gl.glBindTextureUnit(11, 0);
		};
		const steps: (() => void)[] = [
			...[0, 1, 2, 3, 4, 5].map((face) => () => sky(face)),
			() => {
				gl.glGenerateTextureMipmap(this.#envRaw);
				filter(1, this.#irradiance, 0, IRRADIANCE_SIZE);
			},
			() => filter(0, this.#env, 0, ENV_SIZE),
			() => filter(0, this.#env, 1, ENV_SIZE, 24),
			() => filter(0, this.#env, 2, ENV_SIZE, 40),
			() => {
				filter(0, this.#env, 3, ENV_SIZE, 64);
				for (let level = 4; level <= ENV_LOD; level++) filter(0, this.#env, level, ENV_SIZE, 96);
			}
		];
		if (full) {
			for (const step of steps) step();
			this.#envStep = 0;
		} else {
			steps[this.#envStep]();
			this.#envStep = (this.#envStep + 1) % steps.length;
		}
		gl.glBindTextureUnit(7, this.#env);
		gl.glBindTextureUnit(8, this.#irradiance);
		gl.glBindTextureUnit(14, this.#envCube);
		gl.glBindTextureUnit(15, this.#irradianceCube);
	}

	#writeBlock(pass: number, viewProj: Float32Array, shadowMat: Float32Array, eye: Vec3, right: Vec3, up: Vec3, forward: Vec3, tanHalf: number, aspect: number, w: number, h: number, view: FrameView, light: { sun: Vec3; ambient: Vec3; planet: Vec3; night: number; lamps: number }) {
		const b = this.#block, o = pass * (STRIDE / 4), s = view.sky;
		b.set(viewProj, o);
		b.set(shadowMat, o + 16);
		b.set([...eye, view.time], o + 32);
		b.set([...s.sun, s.sunVisible], o + 36);
		b.set([...light.sun, s.daylight], o + 40);
		b.set([...PLANET_DIR, PLANET_ANGULAR], o + 44);
		b.set([...light.planet, light.night], o + 48);
		b.set([...right, tanHalf * aspect], o + 52);
		b.set([...up, tanHalf], o + 56);
		b.set([...forward, NEAR], o + 60);
		b.set([WIND_DIR[0], WIND_DIR[1], view.gust, 0], o + 64);
		b.set([pass, view.underwater ? 1 : 0, this.quality === 'high' ? 1 : 0, view.fade], o + 68);
		b.set([w, h, 1 / w, 1 / h], o + 72);
		b.set([...light.ambient, this.#exposure], o + 76);
		b.set([...s.skyRotation[0], s.phase], o + 80);
		b.set([...s.skyRotation[1], 0], o + 84);
		b.set([...s.skyRotation[2], 0], o + 88);
		b.set([...RING_NORMAL, PLANET_DISTANCE], o + 92);
		const lamp: Vec3 = [1.0, 0.55, 0.22];
		// The fourth light is the hearth in the house's room: its embers glow by day too (stronger then: the exposure is set for sunlight).
		b.set([ROOM_LIGHT[0], ROOM_LIGHT[1], ROOM_LIGHT[2], 8.5], o + 96 + 12);
		b.set(lamp.map((c) => c * mix(3.6, 3.2, light.lamps)) as Vec3, o + 112 + 12);
		b.set(view.ripples.subarray(0, 32), o + 128);
		b.set(view.player ? [...view.player, 1] : [0, -100, 0, 0], o + 160);
		b.set([this.#grid[0], this.#grid[1], this.#grid[2], light.lamps], o + 184);
		b.set([this.#grid[3], this.#grid[4], (globalThis as { __horaiNoLights?: boolean }).__horaiNoLights ? 0 : this.quality === 'high' ? 4 : 3, this.#lampAtlas && this.quality === 'high' && !(globalThis as { __horaiNoLampShadows?: boolean }).__horaiNoLampShadows ? 1 : 0], o + 188);
		b.set([ISLAND2.x, ISLAND2.ground - 4, ISLAND2.z, ISLAND2.dome], o + 192);
		b.set([STAR.angular, pass >= 3 ? 0 : 1, this.#cubeMode ? 1 : 0, 0], o + 196);
	}

	frame(view: FrameView) {
		const gl = this.#gl, P = this.#P, T = this.#T!;
		const { w, h } = T;
		const s = view.sky;
		const low = this.quality === 'low';

		// Light: the sun (reddened and dimmed near the planet's limb), planetshine, the dome's sky.
		// The star's light (world.ts STAR: a K dwarf), reddened and dimmed when it shines through the planet's air.
		const white: Vec3 = STAR.color, red: Vec3 = [1.0, 0.42, 0.16];
		const sunColor = white.map((c, i) => mix(c, red[i], s.sunset * 0.85) * STAR.strength * s.sunVisible * (1 - 0.45 * s.sunset)) as Vec3;
		const night = 1 - smoothstep(0.05, 0.6, s.daylight);
		const shine = 0.07 + 0.36 * s.planetPhase;   // planetshine: a cool fill; the lamps still matter
		const planet: Vec3 = [0.30 * shine, 0.47 * shine, 0.62 * shine];
		const day = s.daylight;
		// (Starlight and the glow of the dome's air: the night's floor, cool, so that nothing is ever quite black.)
		const ambient: Vec3 = [0.12 * day + 0.014 + planet[0] * 0.12, 0.17 * day + 0.019 + planet[1] * 0.12, 0.26 * day + 0.032 + planet[2] * 0.12];
		// (The eye opens up indoors: in the first island's room, and more in the second island's rooms, whose day comes
		// through their windows alone. What is outside the window then burns out, as it does for a camera set for the room.)
		const q = [view.eye[0] - 126, view.eye[1] - 2, view.eye[2] + 34];
		const within = (x0: number, x1: number, z0: number, z1: number, top: number) => (q[0] > x0 && q[0] < x1 && q[2] > z0 && q[2] < z1 && q[1] > 0 && q[1] < top ? 1 : 0);
		const inRoom = Math.max(within(2.9, 15.1, 16.1, 20.7, 9), within(-16.3, -4.3, -12.3, -4.15, 5.8), within(6.2, 17.8, -11.8, -4.07, 3.3));
		this.#iris += (6 * day * inRoom - this.#iris) * Math.min(1, (view.adaptDt ?? view.dt) * 1.5);
		const wanted = mix(1.7, 0.4, Math.sqrt(day)) * (view.underwater ? 1.3 : 1) * (1 + 0.7 * day * indoors(view.eye)) * (1 + 1.5 * day * inRoom);
		const adaptDt = view.adaptDt ?? view.dt;
		this.#exposure += (wanted - this.#exposure) * Math.min(1, adaptDt * 1.5);
		const light = { sun: sunColor, ambient, planet, night, lamps: smoothstep(0.55, 0.15, s.daylight) };
		// What a window lets in: the sky and the ground outside as a pane facing that way sees them (the dome's air over
		// most of its view, below it the lawns and paving in the sun), as one brightness.
		const grey = (c: Vec3) => 0.25 * c[0] + 0.6 * c[1] + 0.15 * c[2];
		this.#updateLights(view.time, s.daylight, light.lamps, (into) => {
			const facing = Math.max(0, -(into[0] * PLANET_DIR[0] + into[2] * PLANET_DIR[2]));
			// (Twice over: the glass is the one bright thing in the room, and the iris, composite.frag, must not run out of opening.)
			return 2 * (0.69 * grey(ambient) + 0.034 * (0.75 * grey(sunColor) * Math.max(0, s.sun[1]) + grey(ambient)) + 0.5 * grey(planet) * facing);
		});

		// Cameras.
		const aspect = w / h, tanHalf = Math.tan(view.fovY / 2);
		const proj = projection(view.fovY, aspect);
		const cam = lookAt(view.eye, view.forward, [0, 1, 0]);
		const viewProj = mul(proj, cam.m);
		const mirror = new Float32Array([1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
		const flip = (v: Vec3): Vec3 => [v[0], -v[1], v[2]];
		// The sun's camera: orthographic, looking at the island.
		const centre: Vec3 = [0, -8, 0];
		const sunEye: Vec3 = [centre[0] + s.sun[0] * 220, centre[1] + s.sun[1] * 220, centre[2] + s.sun[2] * 220];
		const sunCam = lookAt(sunEye, [-s.sun[0], -s.sun[1], -s.sun[2]], Math.abs(s.sun[1]) > 0.95 ? [1, 0, 0] : [0, 1, 0]);
		const ortho = new Float32Array([1 / SHADOW_HALF, 0, 0, 0, 0, 1 / SHADOW_HALF, 0, 0, 0, 0, -1 / 439, 0, 0, 0, -1 / 439, 1]);
		const lightViewProj = mul(ortho, sunCam.m);
		const bias = new Float32Array([0.5, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 1, 0, 0.5, 0.5, 0, 1]);
		// (The first island's map is the left half of its texture.)
		const shadowMat = mul(new Float32Array([0.25, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 1, 0, 0.25, 0.5, 0, 1]), lightViewProj);
		// The right half: the same sun over the ground round the eye, when the eye is on or near the first island. Its
		// box is centred a little ahead of the eye and moves in whole texels, so that the shadows' edges do not crawl
		// as the camera does. It is drawn every third frame (below): this frame's box counts only if this is such a frame.
		// (`__horaiNoNearShadows`: without it, to see what it costs.)
		const nearIsland = Math.hypot(view.eye[0], view.eye[2]) < 112 && !low && !(globalThis as { __horaiNoNearShadows?: boolean }).__horaiNoNearShadows;
		const nearTurn = nearIsland && (this.#turn < 3 || this.#turn % 3 === 2);
		let nearViewProj: Float32Array = this.#nearViewProj;
		if (nearTurn) {
			const ahead = Math.hypot(view.forward[0], view.forward[2]) || 1;
			const at: Vec3 = [view.eye[0] + (view.forward[0] / ahead) * 12, view.eye[1], view.eye[2] + (view.forward[2] / ahead) * 12];
			const m = sunCam.m, step = (2 * NEAR_SHADOW_HALF) / this.#shadowSize;
			const cx = Math.round((m[0] * at[0] + m[4] * at[1] + m[8] * at[2] + m[12]) / step) * step;
			const cy = Math.round((m[1] * at[0] + m[5] * at[1] + m[9] * at[2] + m[13]) / step) * step;
			const H = NEAR_SHADOW_HALF;
			nearViewProj = this.#nearViewProj = mul(new Float32Array([1 / H, 0, 0, 0, 0, 1 / H, 0, 0, 0, 0, -1 / 439, 0, -cx / H, -cy / H, -1 / 439, 1]), sunCam.m);
			this.#nearMat = mul(new Float32Array([0.25, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 1, 0, 0.75, 0.5, 0, 1]), nearViewProj);
		} else if (!nearIsland) this.#nearMat = new Float32Array(16);
		// The same sun over the second island: a tighter box around it.
		const c2: Vec3 = [ISLAND2.x, ISLAND2.ground - 6, ISLAND2.z];
		const sunEye2: Vec3 = [c2[0] + s.sun[0] * 120, c2[1] + s.sun[1] * 120, c2[2] + s.sun[2] * 120];
		const sunCam2 = lookAt(sunEye2, [-s.sun[0], -s.sun[1], -s.sun[2]], Math.abs(s.sun[1]) > 0.95 ? [1, 0, 0] : [0, 1, 0]);
		const lightViewProj2 = mul(new Float32Array([1 / 40, 0, 0, 0, 0, 1 / 40, 0, 0, 0, 0, -1 / 239, 0, 0, 0, -1 / 239, 1]), sunCam2.m);
		const shadowMat2 = mul(bias, lightViewProj2);

		const hw = Math.max(8, w >> 1), hh = Math.max(8, h >> 1);
		this.#writeBlock(0, viewProj, shadowMat, view.eye, cam.right, cam.up, view.forward, tanHalf, aspect, w, h, view, light);
		const mw = Math.max(8, Math.round(w / 3)), mh = Math.max(8, Math.round(h / 3));
		this.#mirrorViewProj = mul(viewProj, mirror);
		this.#writeBlock(1, this.#mirrorViewProj, shadowMat, flip(view.eye), flip(cam.right), flip(cam.up), flip(view.forward), tanHalf, aspect, mw, mh, view, light);
		// A room's mirror: the nearest one that faces the eye and is on screen (High only). What it shows is the room
		// drawn from the eye's mirror image, a camera that sees every point of the glass at the very pixel the eye
		// does: so only the glass's rectangle of the screen is drawn, at half size, and the mirror's material looks
		// its picture up at its own pixel (materials-interiors.glsl, 118).
		let glass: { vp: Float32Array; rect: number[]; at: Vec3 } | null = null;
		if (!low) {
			let nearest = 7;
			for (const m of MIRRORS) {
				const to = sub(view.eye, m.centre), away = Math.hypot(...to);
				if (away > nearest || dot(to, m.normal) < 0.03) continue;
				let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, behind = false;
				for (const [su, sv] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
					const p = m.centre.map((c, k) => c + su * m.hw * m.across[k] + sv * m.hh * m.up[k]);
					const c = [0, 1, 3].map((r) => viewProj[r] * p[0] + viewProj[4 + r] * p[1] + viewProj[8 + r] * p[2] + viewProj[12 + r]);
					if (c[2] < NEAR) behind = true;
					x0 = Math.min(x0, c[0] / c[2]); x1 = Math.max(x1, c[0] / c[2]);
					y0 = Math.min(y0, c[1] / c[2]); y1 = Math.max(y1, c[1] / c[2]);
				}
				const rect = behind ? [-1, 1, -1, 1] : [Math.max(-1, x0 - 0.01), Math.min(1, x1 + 0.01), Math.max(-1, y0 - 0.01), Math.min(1, y1 + 0.01)];
				if (rect[0] >= rect[1] || rect[2] >= rect[3]) continue;
				// (x mirrored in the plane n.x + d = 0 is x - 2 (n.x + d) n)
				const n = m.normal, d = -dot(n, m.centre), reflect = new Float32Array(16);
				for (let c = 0; c < 3; c++) {
					for (let r = 0; r < 3; r++) reflect[c * 4 + r] = (r === c ? 1 : 0) - 2 * n[r] * n[c];
					reflect[12 + c] = -2 * d * n[c];
				}
				reflect[15] = 1;
				const turned = (v: Vec3): Vec3 => { const k = 2 * dot(n, v); return [v[0] - k * n[0], v[1] - k * n[1], v[2] - k * n[2]]; };
				const k = 2 * (dot(n, view.eye) + d), eye: Vec3 = [view.eye[0] - k * n[0], view.eye[1] - k * n[1], view.eye[2] - k * n[2]];
				const vp = mul(viewProj, reflect), o = ROOM_MIRROR_PASS * (STRIDE / 4);
				this.#writeBlock(ROOM_MIRROR_PASS, vp, shadowMat, eye, turned(cam.right), turned(cam.up), turned(view.forward), tanHalf, aspect, hw, hh, view, light);
				this.#block[o + 68] = 3;
				this.#block.set([...n, d], o + 96);
				this.#block.set([...n, d, 1, 0, 0, 0], 100);
				[nearest, glass] = [away, { vp, rect, at: m.centre }];
			}
		}
		if (!glass) this.#block.fill(0, 100, 108);
		this.#writeBlock(2, lightViewProj, shadowMat, sunEye, sunCam.right, sunCam.up, [-s.sun[0], -s.sun[1], -s.sun[2]], 1, 1, this.#shadowSize, this.#shadowSize, view, light);
		this.#writeBlock(9, lightViewProj2, shadowMat, sunEye2, sunCam2.right, sunCam2.up, [-s.sun[0], -s.sun[1], -s.sun[2]], 1, 1, this.#shadowSize, this.#shadowSize, view, light);
		this.#block[9 * (STRIDE / 4) + 68] = 2;   // (a shadow pass, as far as the shaders are concerned)
		// The image-based lighting's part of the blocks: where things were on screen a frame ago (the AO buffer is
		// last frame's), whether that buffer may be used (High only, not under water, not in the mirror), the debug view.
		const debug = Math.round(Number((globalThis as { __horaiDebug?: number }).__horaiDebug ?? this.debugView) || 0);
		const ssao = !low && !view.underwater && !(globalThis as { __horaiNoSsao?: boolean }).__horaiNoSsao;
		for (let i = 0; i < 2; i++) {
			const o = i * (STRIDE / 4) + 164;
			this.#block.set(this.#prevViewProj, o);
			this.#block.set([ENV_LOD, i === 0 && ssao && this.#aoValid ? 1 : 0, debug > 10 ? debug - 10 : 0, 0], o + 16);
		}
		// The environment: a full bake the first time and after a jump in time, otherwise one step a frame. The cube's
		// faces are cameras at the island's middle that see the sky without the sun's disc (stars as fine as on a
		// 4096-pixel screen, so that none lands in a texel as a block of light), a little wider than 90 degrees: the
		// outermost texels' centres lie on the cube's edges (see cubeDir in common.glsl).
		const cubeWanted = !!(globalThis as { __horaiCube?: boolean }).__horaiCube;
		const switched = cubeWanted !== this.#cubeMode;
		this.#cubeMode = cubeWanted;
		const jumped = switched || this.#envStep < 0 || Math.abs(((s.phase - this.#envPhase + 1.5) % 1) - 0.5) > 0.004;
		this.#envPhase = s.phase;
		if (jumped || this.#envStep < 6)
			CUBE_FACES.forEach(([forward, right, up], face) => {
				this.#writeBlock(3 + face, viewProj, shadowMat, [0, 2, 0], right, up, forward, CUBE_SIZE / (CUBE_SIZE - 1), 1, 4096, 4096, view, light);
				this.#block[(3 + face) * (STRIDE / 4) + 39] = 0;
			});
		this.#writeBlock(NEAR_SHADOW_PASS, nearViewProj, shadowMat, sunEye, sunCam.right, sunCam.up, [-s.sun[0], -s.sun[1], -s.sun[2]], 1, 1, this.#shadowSize, this.#shadowSize, view, light);
		this.#block[NEAR_SHADOW_PASS * (STRIDE / 4) + 68] = 2;   // (a shadow pass, as far as the shaders are concerned)
		for (let i = 0; i < PASSES; i++) {
			this.#block.set(shadowMat2, i * (STRIDE / 4) + 200);
			this.#block.set(this.#nearMat, i * (STRIDE / 4) + 216);
		}
		gl.glNamedBufferSubData(this.#frames, 0, this.#block);
		gl.glNamedBufferSubData(this.#fishBuffer, 0, view.fish);
		const pass = (i: number) => gl.glBindBufferRange(GL_UNIFORM_BUFFER, 0, this.#frames, i * STRIDE, BLOCK * 4);

		gl.glBindTextureUnit(0, this.#noise);
		gl.glBindTextureUnit(1, 0);
		gl.glBindTextureUnit(2, this.#atlas);
		gl.glBindTextureUnit(16, this.#letters);
		gl.glBindTextureUnit(3, 0);
		gl.glBindTextureUnit(4, 0);
		gl.glBindTextureUnit(5, 0);
		gl.glBindTextureUnit(6, this.#nebula);
		gl.glBindTextureUnit(9, this.#brdfLut);
		gl.glBindTextureUnit(10, T.ao[this.#aoNow]);
		gl.glBindTextureUnit(17, T.copy);   // (last frame's opaque scene: what the rooms' mirrors look into, common.glsl screenReflection)
		// (For measurements: `__horaiTimers = true` in the console times each pass on the GPU with GL_TIME_ELAPSED
		// queries, one after the other; `renderer.timings` then holds the last results in milliseconds.)
		const timed = !!(globalThis as { __horaiTimers?: boolean }).__horaiTimers;
		// (`__horaiSkip = 'bdgfcrekyas'` leaves kinds of geometry out of the scene pass, to see what each costs.)
		const skip = (globalThis as { __horaiSkip?: string }).__horaiSkip ?? '';
		const mark = (name: string | null) => {
			if (!timed && !this.#timing) return;
			if (this.#timing) void gl.glEndQuery(0x88bf /* GL_TIME_ELAPSED */);
			this.#timing = timed ? name : null;
			if (!this.#timing) return;
			// A query object per pass per frame; its result is read some frames later, when the GPU has it.
			const [q] = gl.glGenQueries(1);
			this.#pending.push([this.#timing, q]);
			void gl.glBeginQuery(0x88bf, q);
		};
		while (this.#pending.length) {
			const [name, q] = this.#pending[0];
			if (!gl.glGetQueryObjectuiv(q, 0x8867 /* GL_QUERY_RESULT_AVAILABLE */)) break;
			const ms = (gl.glGetQueryObjectuiv(q, 0x8866 /* GL_QUERY_RESULT */) as number) / 1e6;
			this.timings[name] = this.timings[name] === undefined ? ms : this.timings[name] * 0.9 + ms * 0.1;
			if (this.timingLog && this.timingLog.length < 100000) this.timingLog.push([name, ms]);
			gl.glDeleteQueries(1, [q]);
			this.#pending.shift();
		}
		mark('env');
		this.#environment(jumped);

		const drawIndexed = (program: number, m: Mesh, instances = m.instances, count?: number) => {
			gl.glUseProgram(program);
			gl.glBindVertexArray(m.vao);
			if (instances === 1 && m.instances === 1) gl.glDrawElements(GL_TRIANGLES, count ?? m.count, GL_UNSIGNED_INT, 0);
			else gl.glDrawElementsInstanced(GL_TRIANGLES, m.count, GL_UNSIGNED_INT, 0, instances);
		};
		const drawStrips = (program: number, m: Mesh, share = 1) => {
			gl.glUseProgram(program);
			gl.glBindVertexArray(m.vao);
			gl.glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, m.count, Math.max(1, Math.floor(m.instances * share)));
		};
		// Clusters of the bound mesh (in buffer order): consecutive ones in one draw call, and so are two with a few
		// thousand indices between them (a draw call costs more than that many vertices; whatever lies between is of the
		// same kind, since a mesh's clusters go kind by kind, and drawing it as well changes nothing on screen).
		const GAP = 6144;
		let drawn = 0;   // (triangles of the buildings' mesh sent to the GPU this frame, every pass: `stats.drawn`)
		const drawRuns = (clusters: Cluster[]) => {
			for (let i = 0; i < clusters.length; ) {
				let j = i + 1;
				while (j < clusters.length && clusters[j].start - clusters[j - 1].end <= GAP) j++;
				gl.glDrawElements(GL_TRIANGLES, clusters[j - 1].end - clusters[i].start, GL_UNSIGNED_INT, clusters[i].start * 4);
				drawn += (clusters[j - 1].end - clusters[i].start) / 3;
				i = j;
			}
		};
		const particles = (kind: number, count: number) => {
			gl.glUniform1i(this.#U.particlesKind, kind);
			gl.glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, count);
		};
		const flyers = () => {
			gl.glUseProgram(P.flyers);
			gl.glBindVertexArray(this.#emptyVao);
			gl.glUniform4f(this.#U.flyersOrigin, this.#crown[0], this.#crown[1], this.#crown[2], 19);
			gl.glUniform1i(this.#U.flyersKind, 0);
			gl.glDrawArraysInstanced(GL_TRIANGLES, 0, 18, BIRDS);
			gl.glUniform1i(this.#U.flyersKind, 1);
			gl.glDrawArraysInstanced(GL_TRIANGLES, 0, 18, BUTTERFLIES);
		};
		const petals = () => {
			gl.glUseProgram(P.particles);
			gl.glBindVertexArray(this.#emptyVao);
			gl.glUniform4f(this.#U.particlesOrigin, this.#crown[0], this.#crown[1], this.#crown[2], 17);
			particles(0, low ? PETALS / 2 : PETALS);
		};
		const sky = () => {
			// Last, where the depth is still that of infinity (0 in reverse-Z).
			gl.glDepthFunc(GL_GEQUAL);
			gl.glDepthMask(false);
			gl.glUseProgram(P.sky);
			gl.glBindVertexArray(this.#emptyVao);
			gl.glDrawArrays(GL_TRIANGLES, 0, 3);
			gl.glDepthMask(true);
			gl.glDepthFunc(GL_GREATER);
		};
		const cardShare = low ? 0.6 : 1;
		// (From inside a room the world is in sight only through the room's openings: `__horaiNoPortals` draws it all.)
		const room = this.#zones[zoneAt(view.eye)];
		const through = room && !(globalThis as { __horaiNoPortals?: boolean }).__horaiNoPortals ? throughPortals(room, view.eye) : () => true;
		// (... and what furnishes another room, only through that room's openings.)
		const noPortals = !!(globalThis as { __horaiNoPortals?: boolean }).__horaiNoPortals;
		const intoRooms = this.#zones.map((z) => (z && !noPortals ? throughPortals(z, view.eye, true) : () => true));
		const info: DrawInfo = { time: view.time, dt: view.dt, low, eye: view.eye, night, daylight: day, viewProj, through };
		for (const extra of EXTRAS) extra.update?.(view, info);
		gl.glBindBufferRange(GL_UNIFORM_BUFFER, 0, this.#frames, 0, BLOCK * 4);

		mark('shadows');
		// 1. The sun's shadow map.
		pass(2);
		gl.glBindFramebuffer(GL_FRAMEBUFFER, this.#shadowFbo);
		gl.glViewport(0, 0, this.#shadowSize, this.#shadowSize);
		gl.glEnable(GL_DEPTH_TEST);
		gl.glDisable(GL_BLEND);
		gl.glDisable(GL_CULL_FACE);
		gl.glDepthMask(true);
		gl.glDepthFunc(GL_LESS);
		gl.glClearDepth(1);
		gl.glEnable(GL_POLYGON_OFFSET_FILL);
		// (Pushed back by its slope, and by no more than 0.2 m of the map's depth: small things must still cast.)
		gl.glPolygonOffsetClamp(2.0, 3.0, 0.0005);
		// The star crosses the sky in minutes, not frames: the two islands' maps are redrawn in turn, one a frame.
		// With the map of the ground round the eye (the first island's second map, above) there are three, each
		// redrawn every third frame.
		const turn = this.#turn++;
		const which = nearIsland ? turn % 3 : turn & 1;
		const groundCasters = () => {
			drawIndexed(P.rocksDepth, this.#rocksLow);
			drawStrips(P.cardsDepth, this.#treeCards, cardShare);
			// (The ferns and bushes on the ground too; the flowers are too small for the map.)
			gl.glBindVertexArray(this.#groundCards.vao);
			gl.glDrawArraysInstancedBaseInstance(GL_TRIANGLE_STRIP, 0, 4, this.#groundCards.instances - this.#smallCards, this.#smallCards);
			for (const extra of EXTRAS) extra.draw('shadow', info);
		};
		gl.glEnable(GL_SCISSOR_TEST);
		if (turn < 2 || which === 0) {
			gl.glScissor(0, 0, this.#shadowSize, this.#shadowSize);
			gl.glClear(GL_DEPTH_BUFFER_BIT);
			drawIndexed(P.terrainDepth, this.#island);
			drawIndexed(P.propsDepth, this.#props, 1, FIRST_ISLAND.indices);
			groundCasters();
		}
		if (nearTurn) {
			// The ground round the eye: what of the island and of what stands on it lies in the box.
			pass(NEAR_SHADOW_PASS);
			gl.glViewport(this.#shadowSize, 0, this.#shadowSize, this.#shadowSize);
			gl.glScissor(this.#shadowSize, 0, this.#shadowSize, this.#shadowSize);
			gl.glClear(GL_DEPTH_BUFFER_BIT);
			const planes = frustumPlanes(nearViewProj);
			gl.glUseProgram(P.terrainDepth);
			gl.glBindVertexArray(this.#island.vao);
			drawRuns(this.#islandClusters.filter((c) => boxVisible(planes, c.min, c.max)));
			gl.glUseProgram(P.propsDepth);
			gl.glBindVertexArray(this.#props.vao);
			drawRuns(this.#propClusters[0].filter((c) => boxVisible(planes, c.min, c.max)).sort((a, c) => a.start - c.start));
			groundCasters();
			gl.glViewport(0, 0, this.#shadowSize, this.#shadowSize);
		}
		gl.glDisable(GL_SCISSOR_TEST);
		// ... and the second island's: its buildings (the rest of the mesh), its trees, rocks and ground.
		gl.glBindTextureUnit(13, 0);
		gl.glBindTextureUnit(18, 0);
		if (turn < 2 || which === 1) {
			pass(9);
			gl.glBindFramebuffer(GL_FRAMEBUFFER, this.#shadowFbo2);
			gl.glClear(GL_DEPTH_BUFFER_BIT);
			gl.glUseProgram(P.propsDepth);
			gl.glBindVertexArray(this.#props.vao);
			gl.glDrawElements(GL_TRIANGLES, SHADOW_END.indices - FIRST_ISLAND.indices, GL_UNSIGNED_INT, FIRST_ISLAND.indices * 4);
			// What furnishes the rooms is left out of the map (the buildings' shells cast the shadows one sees from the
			// street), but for the rooms the eye is in or looks into from inside: there the sun through a window falls
			// across the table and the plant on the sill, and they throw their shadows on the floor.
			const inside = zoneAt(view.eye);
			if (inside > 0) drawRuns(this.#propClusters.flat().filter((c) => (c.zone ?? 0) > 0 && zoneInSight(inside, c.zone!) && boxDistance(view.eye, c.min, c.max) < 16).sort((a, c) => a.start - c.start));
			// (The first island's boulders cannot shadow anything in this map's box: they are left out of it.)
			drawStrips(P.cardsDepth, this.#treeCards, cardShare);
			for (const extra of EXTRAS) extra.draw('shadow', info);
		}
		// The lamps' own shadow maps: at most one lamp a frame, and none once those round here are done.
		gl.glBindTextureUnit(12, 0);
		if (!low && this.#bakeLamp(view.eye, drawRuns)) gl.glViewport(0, 0, this.#shadowSize, this.#shadowSize);
		gl.glBindTextureUnit(12, this.#lampAtlas || this.#lampDummy);
		gl.glDisable(GL_POLYGON_OFFSET_FILL);
		gl.glBindTextureUnit(1, this.#shadowMap);
		gl.glBindTextureUnit(13, this.#shadowMap2);
		gl.glBindTextureUnit(18, this.#shadowMap2);
		gl.glBindSampler(18, this.#plainDepth);

		mark('mirror');
		// 2. The lake's mirror image (not needed from under water).
		gl.glDepthFunc(GL_GREATER);
		gl.glClearDepth(0);
		// (... nor when the camera is over on the second island: the lake is out of sight from its streets.)
		// The mirror image is looked up only where the lake is on screen (water.frag: at the pixel's own place, moved by the
		// ripples by less than 0.06 of the screen, and filtered): only that rectangle of it is drawn, and only what can be
		// seen in it. The lake's box seen from the camera: nothing if it is out of view, all of it if it reaches behind.
		let lake: number[] | null = [-1, 1, -1, 1];
		{
			let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, behind = false;
			for (let k = 0; k < 8; k++) {
				const p: Vec3 = [this.#waterBox[k & 1][0], this.#waterBox[(k >> 1) & 1][1], this.#waterBox[k >> 2][2]];
				const c = [0, 1, 3].map((r) => viewProj[r] * p[0] + viewProj[4 + r] * p[1] + viewProj[8 + r] * p[2] + viewProj[12 + r]);
				if (c[2] < NEAR) behind = true;
				x0 = Math.min(x0, c[0] / c[2]); x1 = Math.max(x1, c[0] / c[2]);
				y0 = Math.min(y0, c[1] / c[2]); y1 = Math.max(y1, c[1] / c[2]);
			}
			const mx = 0.12 + 4 / mw, my = 0.12 + 4 / mh;
			if (!behind) lake = [Math.max(-1, x0 - mx), Math.min(1, x1 + mx), Math.max(-1, y0 - my), Math.min(1, y1 + my)];
			if (lake[0] >= lake[1] || lake[2] >= lake[3]) lake = null;
		}
		if (lake && !view.underwater && Math.hypot(view.eye[0] - ISLAND2.x, view.eye[2] - ISLAND2.z) > ISLAND2.radius + 8) {
			pass(1);
			gl.glBindFramebuffer(GL_FRAMEBUFFER, T.reflectionFbo);
			gl.glViewport(0, 0, mw, mh);
			const sx = Math.floor((lake[0] * 0.5 + 0.5) * mw), sy = Math.floor((lake[2] * 0.5 + 0.5) * mh);
			gl.glEnable(GL_SCISSOR_TEST);
			gl.glScissor(sx, sy, Math.ceil((lake[1] * 0.5 + 0.5) * mw) - sx, Math.ceil((lake[3] * 0.5 + 0.5) * mh) - sy);
			gl.glClear(GL_DEPTH_BUFFER_BIT);
			const mirrorPlanes = frustumPlanes(this.#mirrorViewProj, lake[0], lake[1], lake[2], lake[3]);
			const mirrored = (c: Cluster) => c.max[1] >= -0.04 && boxVisible(mirrorPlanes, c.min, c.max);
			gl.glUseProgram(P.terrain);
			gl.glBindVertexArray(this.#island.vao);
			drawRuns(this.#islandClusters.filter(mirrored));
			// (The first island's buildings and trees: what the mirrored camera can see of them above the water; clipMirror
			// discards everything below it anyway.)
			gl.glUseProgram(P.props);
			gl.glBindVertexArray(this.#props.vao);
			drawRuns(this.#propClusters[0].filter(mirrored));
			drawIndexed(P.rocks, this.#rocksLow);
			drawStrips(P.cards, this.#treeCards, cardShare * 0.5);
			for (const extra of EXTRAS) extra.draw('mirror', info);
			flyers();
			petals();
			sky();
			gl.glDisable(GL_SCISSOR_TEST);
		}
		gl.glBindTextureUnit(3, T.reflection);

		// 2b. The room's mirror: what stands within a room's length of it and in the glass's part of the mirrored view.
		gl.glBindTextureUnit(19, T.copy);   // (while it is drawn into, something else stands in its place)
		if (glass) {
			mark('room mirror');
			const { vp, rect, at } = glass;
			pass(ROOM_MIRROR_PASS);
			gl.glBindFramebuffer(GL_FRAMEBUFFER, T.roomMirrorFbo);
			gl.glViewport(0, 0, hw, hh);
			const sx = Math.floor((rect[0] * 0.5 + 0.5) * hw), sy = Math.floor((rect[2] * 0.5 + 0.5) * hh);
			gl.glEnable(GL_SCISSOR_TEST);
			gl.glScissor(sx, sy, Math.ceil((rect[1] * 0.5 + 0.5) * hw) - sx, Math.ceil((rect[3] * 0.5 + 0.5) * hh) - sy);
			gl.glClearColor(0.01, 0.01, 0.012, 1);
			gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
			gl.glDisable(GL_CULL_FACE);
			const planes = frustumPlanes(vp, rect[0], rect[1], rect[2], rect[3]);
			gl.glUseProgram(P.props);
			gl.glBindVertexArray(this.#props.vao);
			for (const clusters of this.#propClusters)
				drawRuns(clusters.filter((c) => [0, 1, 2].every((k) => c.min[k] < at[k] + 14 && c.max[k] > at[k] - 14) && boxVisible(planes, c.min, c.max)));
			gl.glDisable(GL_SCISSOR_TEST);
		}
		gl.glBindTextureUnit(19, T.roomMirror);

		mark('scene');
		// 3. The scene.
		pass(0);
		gl.glBindFramebuffer(GL_FRAMEBUFFER, T.hdrFbo);
		gl.glViewport(0, 0, w, h);
		gl.glClear(GL_DEPTH_BUFFER_BIT);
		gl.glEnable(GL_CULL_FACE);
		// The buildings first: they hide the ground under them, which then costs nothing.
		gl.glDisable(GL_CULL_FACE);
		if (!skip.includes('b')) {
			// Front to back, building by building: what stands behind another is then rejected by the depth test
			// before it is shaded.
			// A depth pre-pass first: everything built, depth only. Then the colour pass at equal depth with the test made
			// before the fragment shader runs (props.frag, EARLY_Z): each pixel of the buildings is shaded once, and
			// what stands behind a wall (the whole town, seen from inside a flat) not at all.
			gl.glBindVertexArray(this.#props.vao);
			const near = (g: { u: number; v: number; r: number }) => Math.hypot(view.eye[0] - ISLAND2.x - g.u, view.eye[2] - ISLAND2.z - g.v) - g.r;
			const sceneGroups = [{ start: 0, end: FIRST_ISLAND.indices, u: -ISLAND2.x, v: -ISLAND2.z, r: 70 }, ...GROUPS].map((g, i) => ({ ...g, clusters: this.#propClusters[i] }));
			const order = sceneGroups.sort((a, c) => near(a) - near(c))
				.filter((g) => !('near' in g) || !g.near || near(g) < g.near);
			// (Only the clusters in view: the town is not drawn behind the camera's back.)
			const scenePlanes = frustumPlanes(viewProj);
			// (... nor the rooms the eye cannot see into: from inside a flat, the other flats.)
			const eyeZone = zoneAt(view.eye);
			const seen = order.map((g) => g.clusters.filter((c) => zoneInSight(eyeZone, c.zone ?? 0) && boxVisible(scenePlanes, c.min, c.max) && (c.zone === eyeZone || (through(c.min, c.max) && (!c.zone || intoRooms[c.zone](c.min, c.max))))));
			const prepass = !(globalThis as { __horaiNoPrepass?: boolean }).__horaiNoPrepass;
			if (prepass) {
				gl.glColorMask(false, false, false, false);
				gl.glUseProgram(P.propsDepth);
				for (const c of seen) drawRuns(c);
				gl.glColorMask(true, true, true, true);
				gl.glDepthFunc(GL_GEQUAL);
			}
			if (!prepass) {
				gl.glUseProgram(P.props);
				for (const c of seen) drawRuns(c);
			} else if (!skip.includes('d')) {
				// The first island with the program for every material (measured: its classes gain nothing on their own),
				// the second class by class, each with its program (see #build).
				gl.glUseProgram(P.propsEarly);
				order.forEach((g, i) => g.start === 0 && drawRuns(seen[i]));
				for (let k = 0; k < 4; k++) {
					gl.glUseProgram(k ? P[`propsEarly${k}`] : P.propsEarly);
					order.forEach((g, i) => g.start !== 0 && drawRuns(seen[i].filter((x) => x.kind === k)));
				}
			}
			gl.glDepthFunc(GL_GREATER);
		}
		if (!skip.includes('e')) for (const extra of EXTRAS) extra.draw('scene', info);
		gl.glEnable(GL_CULL_FACE);
		if (!skip.includes('g')) {
			gl.glUseProgram(P.terrain);
			gl.glBindVertexArray(this.#island.vao);
			const planes = frustumPlanes(viewProj);
			drawRuns(this.#islandClusters.filter((c) => boxVisible(planes, c.min, c.max) && through(c.min, c.max)));
		}
		if (!skip.includes('k')) drawIndexed(P.rocks, this.#rocks);
		gl.glDisable(GL_CULL_FACE);
		if (!skip.includes('k')) drawIndexed(P.fish, this.#fish, FISH);
		// The blossom and leaf cards: their depth first (cut out exactly as cards.frag cuts them), then their colour at equal
		// depth, tested before shading: of a crown many cards deep only the nearest layer is shaded.
		const cardsLayered = (m: Mesh, share: number, runs?: [number, number][]) => {
			if (runs && !runs.length) return;
			const draw = (program: number) => {
				if (!runs) return drawStrips(program, m, share);
				gl.glUseProgram(program);
				gl.glBindVertexArray(m.vao);
				for (const [first, end] of runs) gl.glDrawArraysInstancedBaseInstance(GL_TRIANGLE_STRIP, 0, m.count, end - first, first);
			};
			gl.glColorMask(false, false, false, false);
			draw(P.cardsPre);
			gl.glColorMask(true, true, true, true);
			gl.glDepthFunc(GL_GEQUAL);
			gl.glDepthMask(false);
			draw(P.cardsEarly);
			gl.glDepthMask(true);
			gl.glDepthFunc(GL_GREATER);
		};
		if (!skip.includes('f')) cardsLayered(this.#treeCards, cardShare);
		// Real flowers on the cards within reach (none are near unless the camera is by a blossoming tree).
		// (Only cards within 31 m of the eye become flowers, flowers.vert: no use drawing any from further away than that from every cherry.)
		if (!skip.includes('w'))
			for (const g of this.#flowerGroups)
				if (Math.hypot(view.eye[0] - g.centre[0], view.eye[1] - g.centre[1], view.eye[2] - g.centre[2]) - g.radius < 31) drawStrips(P.flowers, g.mesh, cardShare);
		if (!skip.includes('c')) {
			// (The ground's cards: the squares in view and near enough for their cards to show.)
			const planes = frustumPlanes(viewProj);
			const runs: [number, number][] = [];
			for (const c of this.#groundCardClusters) {
				if (boxDistance(view.eye, c.min, c.max) > c.reach || !boxVisible(planes, c.min, c.max) || !through(c.min, c.max)) continue;
				const last = runs[runs.length - 1];
				if (last && c.start - last[1] <= 48) last[1] = c.end;
				else runs.push([c.start, c.end]);
			}
			cardsLayered(this.#groundCards, 1, runs);
		}
		if (!skip.includes('r')) {
			gl.glUseProgram(P.grass);
			gl.glBindVertexArray(this.#grass.vao);
			const planes = frustumPlanes(viewProj);
			drawGrass(gl, this.#grassClusters[0], planes, view.eye);
			if (!low) drawGrass(gl, this.#grassClusters[1], planes, view.eye);
		}
		if (!skip.includes('y')) {
			flyers();
			petals();
		}
		gl.glEnable(GL_CULL_FACE);
		if (!skip.includes('a')) drawIndexed(P.rocks, this.#asteroids);
		gl.glDisable(GL_CULL_FACE);
		if (!skip.includes('s')) sky();

		this.stats.drawn = drawn;
		mark('ssao');
		// Ambient occlusion from the depth so far (before the lake's surface hides its bed), for the next frame's
		// shading: ssao.frag, then the blur along x and along y.
		if (ssao) {
			const next = 1 - this.#aoNow;
			gl.glDisable(GL_DEPTH_TEST);
			gl.glBindVertexArray(this.#emptyVao);
			gl.glViewport(0, 0, hw, hh);
			gl.glBindTextureUnit(5, T.depth);
			gl.glBindFramebuffer(GL_FRAMEBUFFER, T.aoFbo[next]);
			gl.glUseProgram(P.ssao);
			gl.glDrawArrays(GL_TRIANGLES, 0, 3);
			gl.glBindTextureUnit(5, 0);
			gl.glUseProgram(P.ssaoBlur);
			gl.glBindFramebuffer(GL_FRAMEBUFFER, T.aoBlurFbo);
			gl.glBindTextureUnit(4, T.ao[next]);
			gl.glUniform2f(this.#U.blurStep, 1 / hw, 0);
			gl.glDrawArrays(GL_TRIANGLES, 0, 3);
			gl.glBindFramebuffer(GL_FRAMEBUFFER, T.aoFbo[next]);
			gl.glBindTextureUnit(4, T.aoBlur);
			gl.glUniform2f(this.#U.blurStep, 0, 1 / hh);
			gl.glDrawArrays(GL_TRIANGLES, 0, 3);
			gl.glBindTextureUnit(4, 0);
			gl.glEnable(GL_DEPTH_TEST);
			gl.glViewport(0, 0, w, h);
		}

		mark('water');
		// 4. Water over a copy of what is behind it, then what floats in the air.
		gl.glBlitNamedFramebuffer(T.hdrFbo, T.copyFbo, 0, 0, w, h, 0, 0, w, h, GL_COLOR_BUFFER_BIT, GL_NEAREST);
		gl.glBindFramebuffer(GL_FRAMEBUFFER, T.hdrFbo);
		gl.glBindTextureUnit(4, T.copy);
		gl.glUseProgram(P.water);
		gl.glUniform4f(this.#U.waterStream, WATERFALL.dx, WATERFALL.dz, WATERFALL.x, WATERFALL.z);
		drawIndexed(P.water, this.#water);
		gl.glEnable(GL_BLEND);
		gl.glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
		gl.glDepthMask(false);
		drawIndexed(P.fall, this.#fall);
		for (const extra of EXTRAS) extra.draw('transparent', info);
		gl.glUseProgram(P.particles);
		gl.glBindVertexArray(this.#emptyVao);
		gl.glUniform4f(this.#U.particlesOrigin, WATERFALL.x, -0.2, WATERFALL.z, WATERFALL.width);
		gl.glUniform4f(this.#U.particlesDir, WATERFALL.dx, WATERFALL.dz, 0, 0);
		particles(2, low ? SPRAY / 2 : SPRAY);
		particles(3, DROPS);
		if (night > 0.02) particles(1, FIREFLIES);
		if (view.underwater) particles(4, MOTES);
		else if (day > 0.05) particles(5, POLLEN);
		gl.glDepthMask(true);
		gl.glDisable(GL_BLEND);
		gl.glDisable(GL_DEPTH_TEST);
		gl.glBindVertexArray(this.#emptyVao);

		mark('air');
		// 5. The air (or the water) in between.
		gl.glBindFramebuffer(GL_FRAMEBUFFER, T.hdr2Fbo);
		gl.glBindTextureUnit(4, T.hdr);
		gl.glBindTextureUnit(5, T.depth);
		gl.glUseProgram(P.atmosphere);
		gl.glDrawArrays(GL_TRIANGLES, 0, 3);
		gl.glBindTextureUnit(4, 0);

		mark('post');
		// The light meter: one texel that follows the picture's average luminance (meter.frag).
		gl.glBindFramebuffer(GL_FRAMEBUFFER, this.#meterFbo);
		gl.glViewport(0, 0, 1, 1);
		gl.glEnable(GL_BLEND);
		gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
		gl.glUseProgram(P.meter);
		gl.glUniform1f(this.#U.meterRate, this.#metered ? 1 - Math.exp(-adaptDt / 0.9) : 1);
		gl.glBindTextureUnit(0, T.hdr2);
		gl.glDrawArrays(GL_TRIANGLES, 0, 3);
		gl.glDisable(GL_BLEND);
		this.#metered = true;

		// 6. Bloom: threshold and shrink, then grow back adding each level to the next.
		gl.glUseProgram(P.bloom);
		gl.glUniform1f(this.#U.bloomThreshold, 1.1);
		T.bloom.forEach((b, i) => {
			gl.glBindFramebuffer(GL_FRAMEBUFFER, b.fbo);
			gl.glViewport(0, 0, b.w, b.h);
			gl.glUniform1i(this.#U.bloomMode, i === 0 ? 0 : 1);
			gl.glBindTextureUnit(0, i === 0 ? T.hdr2 : T.bloom[i - 1].texture);
			gl.glDrawArrays(GL_TRIANGLES, 0, 3);
		});
		gl.glEnable(GL_BLEND);
		gl.glBlendFunc(GL_ONE, GL_ONE);
		gl.glUniform1i(this.#U.bloomMode, 2);
		for (let i = BLOOM_LEVELS - 1; i > 0; i--) {
			const to = T.bloom[i - 1];
			gl.glBindFramebuffer(GL_FRAMEBUFFER, to.fbo);
			gl.glViewport(0, 0, to.w, to.h);
			gl.glBindTextureUnit(0, T.bloom[i].texture);
			gl.glDrawArrays(GL_TRIANGLES, 0, 3);
		}
		gl.glDisable(GL_BLEND);

		// The sun on screen, for the flare.
		const c = [0, 1, 2, 3].map((r) => viewProj[r] * s.sun[0] + viewProj[4 + r] * s.sun[1] + viewProj[8 + r] * s.sun[2]);
		const sunUv = [(c[0] / c[3]) * 0.5 + 0.5, (c[1] / c[3]) * 0.5 + 0.5];
		const onScreen = c[3] > 0 ? smoothstep(0.62, 0.42, Math.max(Math.abs(sunUv[0] - 0.5), Math.abs(sunUv[1] - 0.5))) : 0;
		gl.glBindFramebuffer(GL_FRAMEBUFFER, T.ldrFbo);
		gl.glViewport(0, 0, w, h);
		gl.glUseProgram(P.composite);
		gl.glBindTextureUnit(0, T.hdr2);
		gl.glBindTextureUnit(1, T.bloom[0].texture);
		gl.glBindTextureUnit(2, T.depth);
		gl.glBindTextureUnit(3, this.#meter);
		gl.glUniform4f(this.#U.compositeSun, sunUv[0], sunUv[1], onScreen * s.sunVisible * (view.underwater ? 0 : 1), aspect);
		gl.glUniform4f(this.#U.compositePost, mix(0.085, 0.1, Math.sqrt(day)) * (view.underwater ? 1.25 : 1), 0.085, view.underwater ? 1 : 0, view.fade);
		gl.glUniform4f(this.#U.compositeTint, sunColor[0] / STAR.strength, sunColor[1] / STAR.strength, sunColor[2] / STAR.strength, view.time);
		// (z: how much further the auto-exposure may open than its usual four times: in a room lit by its windows.)
		gl.glUniform4f(this.#U.compositeDebug, debug <= 10 ? debug : 0, ENV_LOD, this.#iris, 0);
		gl.glDrawArrays(GL_TRIANGLES, 0, 3);

		gl.glBindFramebuffer(GL_FRAMEBUFFER, 0);
		gl.glViewport(0, 0, this.#width, this.#height);
		gl.glUseProgram(P.fxaa);
		gl.glBindTextureUnit(0, T.ldr);
		gl.glUniform4f(this.#U.fxaaParams, view.time, 0.018, 0.15, 0);
		gl.glDrawArrays(GL_TRIANGLES, 0, 3);
		gl.glBindTextureUnit(0, 0);
		gl.glBindTextureUnit(1, 0);
		gl.glBindTextureUnit(2, 0);
		mark(null);

		// This frame's occlusion and camera are the next frame's "last".
		this.#aoValid = ssao;
		if (ssao) this.#aoNow = 1 - this.#aoNow;
		this.#prevViewProj.set(viewProj);
	}

	destroy() {
		// The context is destroyed right after (glStage), and with it every object: nothing to delete one by one.
		this.#T = null;
	}
}
