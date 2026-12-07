// The street, laid out: an alley 6 m wide and 156 m long between buildings three to nine floors high, crossed in the
// middle by a wider street under an elevated railway. Everything is placed by a seeded generator: lots, facades bay by
// bay, shop fronts, the signs that hang over the street and the lights they cast, poles and their cables, and the
// clutter along the walls. The result is a list of meshes, a list of instances, and a list of lights.

import { M, MeshBuilder, rng, type Mesh } from './mesh';
import * as props from './props';
import type { Sign, SignAtlas, SignKind } from './signs';
import { TRAIN, type SoundMap, type Vec3 } from './timeline';
import type { Ramp, Sound, Surface } from './physics';
import { along, at, boxIn, mat, normalOf, on, type Frame, type Rows } from './frame';
import { building, type Street } from './buildings';
import { SHOPS } from './units';

export const INSTANCE_FLOATS = 20;
/** Instance flags. */
export const F_REFLECT = 1, F_ALWAYS = 2, F_HOLO = 4, F_GLASS = 8;

export interface Light {
	pos: Vec3;
	radius: number;
	/** Linear RGB times intensity. */
	color: Vec3;
	/** The way the light faces (zero: all around). */
	dir: Vec3;
	/** Cosine of a spot's half angle, or -1. */
	cone: number;
	/** How large the source is (softens it up close), metres. */
	size: number;
	flicker: number;
	/** A shop's own lamp: not dimmed by day. `shadow`: one of its main fittings, whose light things stand in the way of. */
	indoor?: boolean;
	shadow?: boolean;
	/** Which of the lamps that cast shadows it is (given by the renderer: see the shadow atlas in neon.ts). */
	shadowId?: number;
	/** A room's lamp: its light stops at this box (the room, and a little of the street its windows look out on). */
	box?: Box;
}

/** A shop: a box the walker can be inside, its floor a step above the street. `kind`: what shop (see scene/units.ts),
 *  `tone`: what it sounds like inside (0 a bright shop, 1 a bar or a kitchen, 2 an arcade), `surface`: its floor. */
export interface Room extends Box { kind: number; tone: number; surface: Surface }
/** Somewhere it does not rain: a building's whole inside (`hull`), or one of the three old shops, which keeps an
 *  ambient light of its own. `front`: the side its street wall is on (0 -x, 1 +x, 2 -z, 3 +z). */
export interface Interior extends Box { ambient: number; front: number; hull: boolean; name: string }
/** A run of instances drawn or not as one: a storey's shell with what hangs high in it, or what stands on its floor.
 *  `fronts`: the planes of the walls its windows are in (nx, nz, d: in front of one where nx x + nz z > d), `sill`: how
 *  high its window sills are (-1: seen from any height), `level`: its storey (-1: every storey's business). */
export interface Chunk { first: number; count: number; min: Vec3; max: Vec3; reach: number; fronts: number[]; sill: number; hull: number; level: number }
/** A place to walk into, for the walk test and the pictures: its name, a point on the street (or the landing) before its
 *  door, a point just inside, and one deep in the room; each at eye level. */
export interface Place { name: string; kind: number; level: number; hull: number; route: Vec3[]; view: number[] }
/** A sliding door: where it is, the way its leaf slides, and how far. */
export interface Door { pos: Vec3; slide: Vec3; travel: number }

/** An axis-aligned box; `surface`: what its top is made of, when it is something to stand on. */
export interface Box { min: Vec3; max: Vec3; surface?: Surface }

export interface MeshEntry {
	mesh: Mesh;
	/** The mesh drawn instead beyond `lodDistance`, or -1. */
	coarse: number;
	lodDistance: number;
	/** Not drawn at all when smaller than this on screen (radius / distance). */
	minSize: number;
}

export const ALLEY = { half: 3.0, length: 78, cross: 4.5, crossLength: 70 } as const;

type RGB = [number, number, number];

export class World {
	meshes: MeshEntry[] = [];
	#named = new Map<string, number>();
	instances: number[] = [];
	instanceMesh: number[] = [];
	instanceFlags: number[] = [];
	lights: Light[] = [];
	colliders: Box[] = [];
	rooms: Room[] = [];
	/** Doorways on the street that nothing may be parked in front of (the stairs' doors; the shops' are `doors`). */
	entries: Vec3[] = [];
	interiors: Interior[] = [];
	chunks: Chunk[] = [];
	places: Place[] = [];
	/** Every stairwell, for the walk test: where to stand in the street before its door, and storey by storey the middle
	 *  of its landing (feet) and the way up to the next. */
	stairs: { name: string; hull: number; entry: Vec3; closed?: string; levels: { hall: Vec3; up: Vec3[] }[] }[] = [];
	doors: Door[] = [];
	/** Props solid enough to stand on (the walker's colliders, beside `colliders`), slopes, and iron underfoot: the
	 *  centres of the manhole covers (`metal`) and of the drain gratings. */
	solids: Box[] = [];
	ramps: Ramp[] = [];
	metal: Vec3[] = [];
	grates: Vec3[] = [];
	/** What can be knocked about: the instance, its shape and weight, where its centre is and how it is turned. */
	bodies: { instance: number; shape: 'ball' | 'box'; radius: number; half: Vec3; mass: number; sound: Sound; pos: Vec3; rot: number[]; base: number[] }[] = [];
	sound: SoundMap = { awnings: [], drips: [], transformers: [], bars: [], vending: [], vents: [] };
	/** Where steam rises. */
	vents: Vec3[] = [];
	triangles = 0;

	get count(): number { return this.instanceMesh.length; }

	addMesh(mesh: Mesh, coarse = -1, lodDistance = 24, minSize = 0.004): number {
		this.meshes.push({ mesh, coarse, lodDistance, minSize });
		return this.meshes.length - 1;
	}
	/** A mesh made once under `name`: `make(coarse)` builds the fine one and its stand-in. */
	mesh(name: string, make: (coarse: boolean) => Mesh, lod = true, lodDistance = 24, minSize = 0.004): number {
		let id = this.#named.get(name);
		if (id === undefined) {
			const coarse = lod ? this.addMesh(make(true), -1, 0, minSize) : -1;
			id = this.addMesh(make(false), coarse, lodDistance, minSize);
			this.#named.set(name, id);
		}
		return id;
	}
	add(mesh: number, rows: Rows, a: [number, number, number, number] = [1, 1, 1, 0], b: [number, number, number, number] = [0, 1, 0, 0], flags = F_REFLECT): void {
		this.instances.push(...rows, ...a, ...b);
		this.instanceMesh.push(mesh);
		this.instanceFlags.push(flags);
		this.triangles += this.meshes[mesh].mesh.indices.length / 3;
	}
	/** Geometry that exists once (a building, the road): added as a mesh with one instance. */
	unique(b: MeshBuilder, flags = F_REFLECT, extra: [number, number, number, number] = [0, 1, 0, 24]): void {
		if (!b.triangleCount) return;
		this.add(this.addMesh(b.build(), -1, 1e9, 0), [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], [1, 1, 1, 0], extra, flags);
	}
	/** What `fill` adds is one chunk. */
	chunk(meta: Omit<Chunk, 'first' | 'count'>, fill: () => void): void {
		const first = this.count;
		fill();
		this.chunks.push({ ...meta, first, count: this.count - first });
	}
	light(pos: Vec3, color: Vec3, radius: number, dir: Vec3 = [0, 0, 0], cone = -1, size = 0.3, flicker = 0): void {
		this.lights.push({ pos, color, radius, dir, cone, size, flicker });
	}
}

const lum = (c: Vec3) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];

export function buildWorld(atlas: SignAtlas, seed = 2077): World {
	const w = new World();
	// (one generator lays out the street; what furnishes a room or dresses a wall draws from a generator of its own,
	// seeded from this one, so that a room can be refurnished without the street after it coming out differently)
	let source = rng(seed);
	const random = () => source();
	const seeded = (fill: () => void) => { const keep = source; source = rng(Math.floor(keep() * 0x7fffffff)); try { fill(); } finally { source = keep; } };
	const pick = <T>(list: readonly T[]): T => list[Math.floor(random() * list.length)];
	const range = (a: number, b: number) => a + random() * (b - a);
	const chance = (p: number) => random() < p;
	const signOf = (kind: SignKind): Sign => pick(atlas.of[kind]);

	// -- the meshes placed many times ---------------------------------------------------------------------------------
	const blade = w.mesh('blade', () => props.bladeBox(), false);
	const board = w.mesh('board', () => props.panel(M.SIGN, true), false);
	const screen = w.mesh('screen', () => props.panel(M.SCREEN, true), false);
	const poster = w.mesh('poster', () => props.panel(M.POSTER, false), false, 0, 0.01);
	const holo = w.mesh('holo', () => props.panel(M.SIGN, false), false);
	const bracket = w.mesh('bracket', () => props.bracket(), false, 0, 0.012);
	const lantern = w.mesh('lantern', (c) => props.lantern(c), true, 14, 0.01);
	const vendings = [[0.86, 0.86, 0.84], [0.7, 0.08, 0.07], [0.1, 0.25, 0.6]].map((c, i) => w.mesh(`vending${i}`, (co) => props.vendingMachine(co, c as RGB), true, 20));
	const scooter = w.mesh('scooter', (c) => props.scooter(c), true, 16, 0.008);
	const bicycle = w.mesh('bicycle', (c) => props.bicycle(c), true, 13, 0.01);
	const rubbish = [1, 2, 3].map((s) => w.mesh(`rubbish${s}`, (c) => props.rubbish(c, s), true, 16, 0.01));
	const crates = [1, 2, 3].map((s) => w.mesh(`crates${s}`, (c) => props.crates(c, s), true, 12, 0.01));
	const cartons = [1, 2].map((s) => w.mesh(`cartons${s}`, () => props.cartons(s), false, 0, 0.012));
	const standing = w.mesh('standing', (c) => props.standingSign(c), true, 16);
	const cone = w.mesh('cone', (c) => props.cone(c), true, 10, 0.012);
	const umbrellas = [0, 1].map((k) => w.mesh(`umbrella${k}`, (c) => props.umbrella(k, c), true, 12, 0.012));
	const plants = [1, 2, 3].map((s) => w.mesh(`plant${s}`, (c) => props.plant(c, s), true, 10, 0.012));
	const stool = w.mesh('stool', () => props.stool(), false, 0, 0.014);
	const pole = w.mesh('pole', (c) => props.utilityPole(c), true, 30, 0.002);
	const tank = w.mesh('tank', (c) => props.waterTank(c), true, 60, 0.003);
	const truss = w.mesh('truss', () => props.truss(), false, 0, 0.006);
	const manhole = w.mesh('manhole', () => props.manhole(), false, 0, 0.006);
	const grating = w.mesh('grating', () => props.grating(), false, 0, 0.01);
	const lamp = w.mesh('lamp', () => props.lamp(), false, 0, 0.0008);
	const condenser = w.mesh('condenser', (c) => { const b = new MeshBuilder(); b.mat([0.5, 0.5, 0.47], 0.45, 0.3).rbox(0, 0.3, 0, 0.8, 0.58, 0.3, c ? 0.004 : 0.02); props.fanGrille(b, -0.1, 0.3, 0.151, 0.22, c); return b.build(); }, true, 16, 0.01);
	const tower = w.mesh('tower', () => { const b = new MeshBuilder(); b.mat([0.5, 0.5, 0.5], 0.6, 0, M.FACADE, 1).box(0, 0.5, 0, 1, 1, 1, '+x-x+z-z+y'); return b.build(); }, false, 0, 0);

	/** A drinks machine: the machine, and the pane of glass before its cabinet. Its light is a cold white. */
	const pane = w.mesh('glassPane', () => props.panel(M.GLASS, false), false, 0, 0.004);
	const vend = (rows: Rows, glass: Rows) => { w.add(pick(vendings), rows, [1, 1, 1, 0], [random(), 0.9, 0, 0]); w.add(pane, glass, [1, 1, 1, 0], [random(), 0, 0, 1], F_GLASS); };
	const VENDING: Sign = { ...atlas.of.plate[0], kind: 'vending', color: [0.8, 0.9, 1.0] };
	/** One against the wall `f` at u, with its light and what stops the walker. */
	const vendAt = (f: Frame, u: number) => {
		vend(on(f, u, 0, 0.42), on(f, u, 1.25, 0.42 + 0.335, 0.92, 0.9, 1));
		signLight(VENDING, at(f, u, 1.55, 0.9), [0, 0, 0], 1.6, 0, 1.0);
		w.colliders.push(boxIn(f, u - 0.5, u + 0.5, 0, 0.8, 0, 1.9));
	};

	// -- signs: a board, and the light it throws -------------------------------------------------------------------------
	const NIT: Partial<Record<SignKind, number>> = { vertical: 5.5, horizontal: 5.5, neonV: 16, neonH: 16, billboard: 4.5, directory: 5, plate: 5, vending: 3.2, lantern: 4.5, screen: 6, led: 9, holo: 5 };
	/** The light of a sign of `area` square metres at `pos`, facing `normal`. */
	const signLight = (s: Sign, pos: Vec3, normal: Vec3, area: number, flick = 0, gain = 1) => {
		const k = (NIT[s.kind] ?? 5) * area * gain * 1.25;
		const color: Vec3 = [s.color[0] * k, s.color[1] * k, s.color[2] * k];
		// (signs wash out to grey when averaged: push the light back towards the sign's dominant colour)
		const peak = Math.max(...color), grey = lum(color);
		for (let i = 0; i < 3; i++) color[i] = Math.max(0, grey + (color[i] - grey) * 1.5) * (peak > 0 ? 1 : 0);
		const power = lum(color);
		if (power < 0.05) return;
		w.light([pos[0] + normal[0] * 0.25, pos[1], pos[2] + normal[2] * 0.25], color, Math.min(10.5, 3.2 + 3.0 * Math.sqrt(power)), normal, -1, Math.sqrt(area) * 0.45, flick);
	};
	/** A sign board flat against a frame: centre (u, y), `out` from the wall. */
	const flatSign = (f: Frame, s: Sign, u: number, y: number, out: number, width: number, height: number, gain = 1) => {
		const seedOf = random();
		const mesh = s.kind === 'screen' || s.kind === 'led' ? screen : board;
		const extra = s.kind === 'screen' ? 96 : s.kind === 'led' ? -Math.round(16) : 0;
		w.add(mesh, on(f, u, y, out, width, height, 0.14), s.rect, [seedOf, (NIT[s.kind] ?? 5) * gain, 0, extra]);
		signLight(s, at(f, u, y, out), normalOf(f), width * height, seedOf < 0.16 ? seedOf : 0, gain);
	};
	/** A blade sign: sticks out of the wall, faces up and down the street. */
	const bladeSign = (f: Frame, s: Sign, u: number, y: number, height: number, reach: number) => {
		const width = height * s.aspect, seedOf = random();
		const out = reach + width / 2;
		w.add(blade, on(f, u, y, out, 0.16, height, width), s.rect, [seedOf, NIT[s.kind] ?? 5, 0, 0]);
		w.add(bracket, on(f, u, y + height / 2 - 0.1, 0, 1, 1, reach + width), [1, 1, 1, 0], [0, 0, 0, 0], 0);
		w.add(bracket, on(f, u, y - height / 2 + 0.2, 0, 1, 1, reach + width), [1, 1, 1, 0], [0, 0, 0, 0], 0);
		const c = Math.cos(f.a), sn = Math.sin(f.a);
		for (const side of [-1, 1]) {
			signLight(s, at(f, u + side * 0.1, y, out), [c * side, 0, -sn * side], width * height, seedOf < 0.16 ? seedOf : 0, 0.8);
		}
	};

	// -- the ground -------------------------------------------------------------------------------------------------------
	{
		const g = new MeshBuilder();
		const L = ALLEY.length, H = ALLEY.half, C = ALLEY.cross, X = ALLEY.crossLength;
		const slab = (x0: number, x1: number, z0: number, z1: number, y = 0) => g.quad([x0, y, z1], [x1, y, z1], [x1, y, z0], [x0, y, z0]);
		g.mat([0.2, 0.2, 0.2], 0.8, 0, M.ASPHALT, 0);
		slab(-H + 0.32, H - 0.32, C, L); slab(-H + 0.32, H - 0.32, -L, -C);
		g.mat([0.2, 0.2, 0.2], 0.8, 0, M.ASPHALT, 1);
		slab(-X, X, -C, C);
		// Under everything else, the wet concrete of yards and back lots: from a roof there is no edge of the world to see.
		g.mat([0.12, 0.12, 0.12], 0.8, 0, M.CONCRETE);
		slab(-80, 80, -100, 100, -0.04);
		// The gutters: a concrete channel along each wall.
		g.mat([0.36, 0.36, 0.35], 0.8, 0, M.CONCRETE);
		for (const s of [-1, 1]) for (const [z0, z1] of [[C, L], [-L, -C]]) slab(s > 0 ? H - 0.32 : -H, s > 0 ? H : -H + 0.32, z0, z1, 0.004);
		w.unique(g, 0);
		// Paint and iron.
		for (const z of [9, -9]) w.add(w.mesh('paint', () => { const b = new MeshBuilder(); b.mat([1, 1, 1], 0.6, 0, M.PAINT).quad([-0.5, 0, 0.5], [0.5, 0, 0.5], [0.5, 0, -0.5], [-0.5, 0, -0.5]); return b.build(); }, false, 0, 0.004),
			mat(z > 0 ? -1.0 : 1.0, 0.006, z + (z > 0 ? 2 : -2), z > 0 ? Math.PI : 0, 1.5, 1, 4.2), atlas.of.paint[0].rect, [0, 0, 0, 0], 0);
		for (let z = -70; z <= 70; z += 23) {
			if (Math.abs(z) < 8) continue;
			const hole: Vec3 = [range(-0.8, 0.8), 0.002, z + range(-3, 3)];
			w.add(manhole, mat(hole[0], hole[1], hole[2], random() * 6), [1, 1, 1, 0], [0, 0, 0, 0], 0);
			w.metal.push(hole);
			w.grates.push([H - 0.17, 0, z + 7], [-H + 0.17, 0, z - 7]);
			for (const s of [-1, 1]) w.add(grating, [1, 0, 0, s * (H - 0.17), 0, 0, 1, 0.012, 0, -1, 0, z + 7 * s], [1, 1, 1, 0], [0, 0, 0, 0], 0);
		}
	}

	// -- buildings ----------------------------------------------------------------------------------------------------------
	const WALLS: [RGB, number][] = [
		[[0.42, 0.4, 0.37], M.CONCRETE], [[0.5, 0.46, 0.4], M.TILE], [[0.32, 0.2, 0.15], M.TILE], [[0.2, 0.26, 0.28], M.TILE], [[0.55, 0.54, 0.5], M.TILE],
		[[0.3, 0.3, 0.31], M.CONCRETE], [[0.46, 0.36, 0.26], M.TILE], [[0.16, 0.17, 0.2], M.TILE], [[0.38, 0.4, 0.36], M.CONCRETE], [[0.5, 0.5, 0.52], M.RIBBED]
	];
	/** What hangs on a building once it stands: blade signs stacked up its corners, a board flat on the wall, and on the
	 *  roof a tank, condensers, sometimes a billboard on a frame. */
	const dress = (f: Frame, W: number, H: number, floors: number, signs: number) => {
		for (let k = 0; k < signs; k++) {
			const u = k % 2 === 0 ? range(0.25, 0.6) : W - range(0.25, 0.6);
			let y = 4.6 + range(0, 1.2);
			const reach = range(0.12, 0.5) + (k > 1 ? 0.8 : 0);
			while (y < H - 1.2) {
				const s = signOf(chance(0.22) ? 'neonV' : chance(0.12) ? 'directory' : 'vertical');
				const h = Math.min(range(2.0, 3.6), H - y);
				if (chance(0.82)) { bladeSign(f, s, u, y + h / 2, h, reach); if (s.kind === 'neonV') w.sound.transformers.push(at(f, u, y + h / 2, reach + 0.3)); }
				y += h + range(0.15, 1.4);
				if (chance(0.25)) break;
			}
		}
		if (chance(0.5) && floors > 2) {
			// (a board on the wall between two storeys' windows, where the floor slab is)
			const fl = 2 + Math.floor(random() * (floors - 2)), s = signOf(pick(['plate', 'led'] as const));
			const bw2 = s.kind === 'led' ? Math.min(W - 1, 5) : 1.2, bh = s.kind === 'led' ? bw2 / 16 : bw2 / s.aspect;
			flatSign(f, s, range(bw2 / 2 + 0.4, W - bw2 / 2 - 0.4), 3.6 + (fl - 1) * 3.1 + 0.32 + Math.min(0.3, bh / 2), 0.16, bw2, Math.min(0.62, bh));
		}
		if (chance(0.5)) w.add(tank, on(f, range(1.5, W - 1.5), H, -range(2, 5), 1, 1, 1, random() * 6));
		for (let i = 0; i < 3; i++) if (chance(0.6)) w.add(condenser, on(f, range(0.6, W - 0.6), H, -range(0.6, 3), 1.6, 1.6, 1.6, range(-0.3, 0.3)), [1, 1, 1, 0], [random(), 0, 0, 0]);
		if (chance(0.5) && W > 6) {
			const s = signOf(chance(0.35) ? 'screen' : 'billboard');
			const bw = Math.min(W - 0.8, range(4.5, 7)), bh = bw * range(0.7, 0.95);
			w.add(truss, on(f, W / 2, H + 0.7, -0.5, bw, bh + 0.6, 2.2), [1, 1, 1, 0], [0, 0, 0, 0], 0);
			flatSign(f, s, W / 2, H + 1.3 + bh / 2, -0.3, bw, bh, 1.1);
		}
	};
	const street: Street = {
		w, atlas, random, seeded, flatSign, bladeSign, dress,
		props: { bicycle, scooter, standing, stool, condenser, lantern, poster, rubbish, crates, cartons, plants, umbrella: umbrellas[1], vend: vendAt }
	};
	/** The trades, dealt out so that neighbours differ. */
	let dealt: number[] = [];
	const trade = () => { if (!dealt.length) { dealt = SHOPS.slice(); for (let i = dealt.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [dealt[i], dealt[j]] = [dealt[j], dealt[i]]; } } return dealt.pop()!; };
	let lotNumber = 0;

	// -- the alley's two sides ---------------------------------------------------------------------------------------------
	for (const side of [-1, 1]) {
		for (const dir of [-1, 1]) {
			// From the cross street outwards; z runs from `ALLEY.cross` to the end.
			let z = ALLEY.cross;
			let first = true, lot = 0;
			// The second lot of three of the four stretches is one of the three shops the street began with, where it
			// always stood (so the first lot's width is fixed); its building is wider by the stairs beside it.
			const old = side > 0 && dir > 0 ? 0 : side < 0 && dir > 0 ? 1 : side > 0 && dir < 0 ? 2 : -1;
			const firstWidth = [6.29, 8.33, 9.87][old] ?? 8.2;
			while (z < ALLEY.length - 4) {
				let W = lot === 0 ? firstWidth : lot === 1 && old >= 0 ? 11.4 : Math.min(range(6, 10.5), ALLEY.length - z);
				if (ALLEY.length - z - W < 6) W = ALLEY.length - z;
				const floors = first ? 5 + Math.floor(random() * 3) : 3 + Math.floor(random() * random() * 8 + random() * 2);
				// The wall of the lot, in world z: [zLo, zHi].
				const zLo = dir > 0 ? z : -(z + W), zHi = zLo + W;
				const f: Frame = side > 0 ? { ox: ALLEY.half, oz: zLo, a: -Math.PI / 2 } : { ox: -ALLEY.half, oz: zHi, a: Math.PI / 2 };
				// The stairs stand on the side away from the cross street; at the corner, the other flank is a front on it.
				const away = side * dir > 0 ? 'hi' : 'lo', shop = lot === 1 && old >= 0 ? old : trade();
				building(street, f, W, lot === 1 && old >= 0 ? Math.max(4, floors) : floors, {
					shop, stair: W > 11.5 && lot !== 1 ? 'mid' : away, flank: first ? (away === 'hi' ? 'lo' : 'hi') : null, depth: 12,
					signs: 1 + Math.floor(random() * 3), wall: lot === 1 && old >= 0 ? WALLS[[4, 2, 7][old]] : pick(WALLS), name: `lot ${++lotNumber}`
				});
				z += W;
				first = false;
				lot++;
				// Now and then a gap between two buildings: a slot of darkness with pipes, condensers and one lamp.
				if (chance(0.3) && z < ALLEY.length - 12) {
					const gap = range(1.5, 2.2), zc = (dir > 0 ? z + gap / 2 : -(z + gap / 2)), x0 = side * ALLEY.half;
					const g = new MeshBuilder();
					g.mat([0.2, 0.2, 0.2], 0.8, 0, M.ASPHALT, 1).quad([x0 + side * 6 - 6, 0, zc + gap / 2], [x0 + side * 6 + 6, 0, zc + gap / 2], [x0 + side * 6 + 6, 0, zc - gap / 2], [x0 + side * 6 - 6, 0, zc - gap / 2]);
					g.mat([0.25, 0.25, 0.25], 0.8, 0, M.CONCRETE).box(x0 + side * 9, 9, zc, 0.3, 18, gap, side > 0 ? '-x' : '+x');
					w.unique(g, 0);
					w.colliders.push({ min: [Math.min(x0 + side * 8.9, x0 + side * 12), 0, zc - gap], max: [Math.max(x0 + side * 8.9, x0 + side * 12), 60, zc + gap] });
					for (let i = 0; i < 5; i++) w.add(condenser, mat(x0 + side * range(1, 7), i < 3 ? 0 : range(2, 6), zc + (gap / 2 - 0.2) * (i % 2 ? 1 : -1), i % 2 ? Math.PI : 0), [1, 1, 1, 0], [random(), 0, 0, 0]);
					w.add(pick(rubbish), mat(x0 + side * 0.8, 0, zc, random() * 3), [0.9, 0.9, 0.9, 0], [random(), 0, 0, 0]);
					w.add(pick(cartons), mat(x0 + side * 2.2, 0, zc + 0.2, random() * 3));
					const tone: Vec3 = pick([[2.4, 0.3, 0.9], [0.3, 1.8, 2.2], [2.2, 1.3, 0.4], [0.5, 2.2, 0.8]] as Vec3[]);
					w.add(lamp, mat(x0 + side * 5, 2.6, zc - gap / 2 + 0.12, 0, 0.14), [tone[0], tone[1], tone[2], 0], [random(), 6, 0, 0]);
					w.light([x0 + side * 5, 2.5, zc], tone, 7, [0, 0, 0], -1, 0.4, random() < 0.3 ? random() : 0);
					w.sound.drips.push([x0 + side * 1.5, 0, zc]);
					z += gap;
				}
			}
		}
	}
	// The buildings that close the alley's ends: two wings of eleven storeys either side of a lower block, and over that
	// block, on a frame, a wall of light.
	for (const dir of [-1, 1]) {
		const f: Frame = dir > 0 ? { ox: 17, oz: ALLEY.length, a: Math.PI } : { ox: -17, oz: -ALLEY.length, a: 0 };
		const wall = pick(WALLS);
		// (only the middle block, as wide as the alley, can be reached; the wings stand behind the alley's last buildings)
		[11, 5, 11].forEach((floors, i) => building(street, along(f, [0, 14, 20][i]), i === 1 ? 6 : 14, floors, { shop: trade(), stair: i === 1 ? 'lo' : 'mid', flank: null, depth: 14, signs: i === 1 ? 0 : 1, wall, name: `end ${dir > 0 ? 'north' : 'south'} ${i + 1}`, closed: i === 1 ? undefined : "behind the alley's last buildings", hidden: i !== 1 }));
		const s = atlas.of.screen[dir > 0 ? 0 : 1], H = 3.6 + 4 * 3.1;
		w.add(truss, on(f, 17, H + 0.7, -0.5, 5.6, 9.0, 2.2), [1, 1, 1, 0], [0, 0, 0, 0], 0);
		flatSign(f, s, 17, H + 1.3 + 4.2, -0.3, 5.6, 8.4, 2.4);
	}
	// Along the cross street, beyond the corners.
	for (const zs of [-1, 1]) for (const xs of [-1, 1]) {
		// (the street is closed 58 m out, by a hoarding and by a gate: the lots end there, and one more stands beyond)
		const END = 58;
		let x = ALLEY.half + 12;
		while (x < ALLEY.crossLength - 6) {
			const limit = x < END ? END : ALLEY.crossLength;
			let W = Math.min(range(8, 13), limit - x);
			if (limit - x - W < 6) W = limit - x;
			const x0 = xs > 0 ? x : -(x + W);
			const f: Frame = zs > 0 ? { ox: x0 + W, oz: ALLEY.cross, a: Math.PI } : { ox: x0, oz: -ALLEY.cross, a: 0 };
			building(street, f, W, 4 + Math.floor(random() * 6), { shop: trade(), stair: W > 11.5 ? 'mid' : chance(0.5) ? 'lo' : 'hi', flank: null, depth: 12, signs: 1, wall: pick(WALLS), name: `lot ${++lotNumber}`, closed: x >= END ? 'beyond the closed end of the cross street' : undefined });
			x += W;
		}
	}

	// -- the second row and the skyline: towers of lit windows, fading into the cloud ---------------------------------------
	const towerAt = (x: number, z: number, wx: number, h: number, wz: number, tint: RGB) => {
		w.add(tower, mat(x, 0, z, 0, wx, h, wz), [tint[0], tint[1], tint[2], 0], [random(), 1, 0, 0], F_REFLECT);
		if (Math.abs(x) < 70 && Math.abs(z) < 90) w.colliders.push({ min: [x - wx / 2, 0, z - wz / 2], max: [x + wx / 2, h, z + wz / 2] });
		if (h > 70) for (const [dx, dz] of [[-0.5, -0.5], [0.5, 0.5]]) w.add(lamp, mat(x + dx * wx, h + 0.6, z + dz * wz, 0, 0.9), [1, 0.05, 0.03, 0], [random(), 14, 0, 0.8], F_ALWAYS);
	};
	for (const side of [-1, 1]) for (let z = -ALLEY.length; z < ALLEY.length; ) {
		const wz = range(14, 26);
		if (Math.abs(z + wz / 2) > ALLEY.cross + 20) towerAt(side * range(26, 34), z + wz / 2, range(16, 22), range(34, 95), wz - 2, [range(0.3, 0.6), range(0.3, 0.6), range(0.3, 0.6)]);
		z += wz;
	}
	for (let i = 0; i < 70; i++) {
		const a = random() * Math.PI * 2, r = range(110, 420);
		const x = Math.cos(a) * r, z = Math.sin(a) * r * 1.3;
		if (Math.abs(x) < 60 && Math.abs(z) < 130) continue;
		towerAt(x, z, range(22, 50), range(80, 250), range(22, 50), [range(0.25, 0.5), range(0.25, 0.5), range(0.3, 0.6)]);
	}

	// -- the elevated line over the cross street -----------------------------------------------------------------------------
	{
		const b = new MeshBuilder(8192);
		const deck = TRAIN.y - 1.9, X = 150;
		b.mat([0.36, 0.36, 0.35], 0.8, 0, M.CONCRETE);
		b.box(0, deck - 0.45, 0, X * 2, 0.9, 6.2);
		b.box(0, deck + 0.55, 3.0, X * 2, 1.1, 0.22).box(0, deck + 0.55, -3.0, X * 2, 1.1, 0.22);
		for (let x = -X + 10; x < X; x += 16) {
			if (Math.abs(x) < 4) continue;
			b.mat([0.36, 0.36, 0.35], 0.8, 0, M.CONCRETE).rbox(x, (deck - 0.9) / 2, 0, 1.2, deck - 0.9, 1.5, 0.12);
			b.box(x, deck - 1.2, 0, 1.6, 0.6, 5.6);
			b.mat([0.8, 0.65, 0.05], 0.5).box(x, 0.7, 0, 1.24, 1.4, 1.54, '+x-x+z-z');
			w.colliders.push({ min: [x - 0.7, 0, -0.85], max: [x + 0.7, deck, 0.85] });
			// The masts of the overhead line.
			b.mat([0.3, 0.32, 0.3], 0.5, 0.8).box(x, deck + 3.6, 2.8, 0.2, 6.2, 0.2).box(x, deck + 3.6, -2.8, 0.2, 6.2, 0.2).box(x, deck + 6.5, 0, 0.16, 0.16, 5.6);
		}
		// The wires; cable trays and a row of tube lamps under the deck.
		b.mat([0.05, 0.05, 0.05], 0.5, 0.6);
		for (const z of [-1.2, 1.2]) for (let x = -X + 10; x < X - 16; x += 16) {
			const sagging: [number, number, number][] = [];
			for (let i = 0; i <= 6; i++) { const t = i / 6; sagging.push([x + t * 16, deck + 6.2 - Math.sin(t * Math.PI) * 0.35, z]); }
			b.tube(sagging, 0.02, 4);
			b.tube([[x, deck + 5.6, z], [x + 16, deck + 5.6, z]], 0.015, 4);
		}
		b.mat([0.3, 0.3, 0.3], 0.5, 0.7).box(0, deck - 0.98, 2.2, X * 2, 0.12, 0.4).box(0, deck - 0.98, -2.4, X * 2, 0.08, 0.2);
		b.mat([0.9, 1, 0.92], 0.3, 0, M.EMISSIVE);
		for (let x = -66; x <= 66; x += 12) {
			b.box(x, deck - 0.96, 0.8, 1.2, 0.05, 0.08);
			w.light([x, deck - 1.3, 0.8], [2.6, 3.1, 2.7], 10, [0, -1, 0], -1, 0.6, chance(0.2) ? random() : 0);
		}
		b.mat([0.62, 0.64, 0.66], 0.4, 0.85).box(0, deck + 0.08, 1.44, X * 2, 0.16, 0.07).box(0, deck + 0.08, 0, X * 2, 0.16, 0.07).box(0, deck + 0.08, -1.44, X * 2, 0.16, 0.07);
		w.unique(b, F_REFLECT, [0, 5, 0, 24]);
		w.colliders.push({ min: [-X, deck - 1.2, -3.2], max: [X, deck + 1.2, 3.2] });
		// The train: four cars that move as one (mover 1).
		const car = w.mesh('car', (c) => props.trainCar(c, false), true, 60, 0), head = w.mesh('carHead', (c) => props.trainCar(c, true), true, 60, 0);
		for (let i = 0; i < 4; i++) {
			w.add(i === 3 ? head : car, mat(-30 + i * 20, TRAIN.y - 1.75, 0), [1, 1, 1, 0], [i, 3.2, 1, 0], F_REFLECT | F_ALWAYS);
			// (its windows: one pane along each side, riding with it)
			for (const z of [-1.43, 1.43]) w.add(pane, mat(-30 + i * 20, TRAIN.y - 1.75 + 1.92, z, z > 0 ? 0 : Math.PI, 19.3, 1.26, 1), [1, 1, 1, 0], [random(), 0, 1, 0], F_GLASS | F_ALWAYS);
		}
	}

	// -- poles and their cables ---------------------------------------------------------------------------------------------
	{
		const b = new MeshBuilder(16384);
		const poles: Vec3[] = [];
		let side = 1;
		// (a pole stands where its place in the row falls, moved along the wall until it is clear of every doorway)
		const doorways = [...w.doors.map((d) => d.pos), ...w.entries];
		const clear = (x: number, z: number) => !doorways.some((d) => Math.abs(d[0] - x) < 1.5 && Math.abs(d[2] - z) < 1.5);
		for (let z0 = -72; z0 <= 72; z0 += 19 + (z0 > -20 && z0 < 0 ? 12 : 0)) {
			if (Math.abs(z0) < 7) continue;
			const x = side * (ALLEY.half - 0.42), yaw = side > 0 ? -Math.PI / 2 : Math.PI / 2;
			let z = z0;
			for (let k = 1; k < 40 && !clear(x, z); k++) z = z0 + (k % 2 ? 1 : -1) * Math.ceil(k / 2) * 0.25;
			w.add(pole, mat(x, 0, z, yaw), [1, 1, 1, 0], [random(), 7, 0, 0]);
			poles.push([x, 0, z]);
			w.light([x - side * 1.5, 5.3, z], [3.6, 4.4, 4.0], 11, [0, -1, 0], 0.25, 0.3);
			w.sound.transformers.push([x, 6.5, z]);
			w.colliders.push({ min: [x - 0.2, 0, z - 0.2], max: [x + 0.2, 9.4, z + 0.2] });
			side = -side;
		}
		const hang = (a: Vec3, c: Vec3, sag: number, r: number) => {
			const pts: Vec3[] = [], n = Math.max(6, Math.round(Math.hypot(c[0] - a[0], c[2] - a[2]) / 1.6));
			for (let i = 0; i <= n; i++) { const t = i / n; pts.push([a[0] + (c[0] - a[0]) * t, a[1] + (c[1] - a[1]) * t - Math.sin(t * Math.PI) * sag, a[2] + (c[2] - a[2]) * t]); }
			b.tube(pts, r, 5);
		};
		b.mat([0.035, 0.035, 0.035], 0.6);
		for (let i = 0; i + 1 < poles.length; i++) {
			const p = poles[i], q = poles[i + 1];
			for (const y of [8.95, 8.25, 7.25]) for (const dx of [-0.85, -0.45, 0.45, 0.85]) {
				if (chance(0.25)) continue;
				hang([p[0], y + 0.15, p[2] + dx], [q[0], y + 0.15, q[2] + dx], range(0.25, 0.7), 0.013);
			}
			// The fat telephone bundles lower down, and drops to the buildings on either side.
			for (let k = 0; k < 3; k++) hang([p[0], 6.4 - k * 0.35, p[2]], [q[0], 6.4 - k * 0.35, q[2]], range(0.5, 1.0), 0.028);
			for (let k = 0; k < 6; k++) {
				const t = random(), from: Vec3 = [p[0] + (q[0] - p[0]) * t, 6.2 - Math.sin(t * Math.PI) * 0.7, p[2] + (q[2] - p[2]) * t];
				const s = chance(0.5) ? 1 : -1;
				hang(from, [s * ALLEY.half, range(4, 8.5), from[2] + range(-4, 4)], range(0.15, 0.5), 0.011);
			}
		}
		// Strings of lanterns across the alley.
		const ls = atlas.of.lantern;
		for (const z of [26, 44, -17, -38, -58]) {
			const y = range(4.4, 5.2), sag = 0.5, s = pick(ls);
			hang([-ALLEY.half, y, z], [ALLEY.half, y, z + 0.6], sag, 0.008);
			for (let i = 1; i < 8; i++) {
				const t = i / 8;
				w.add(lantern, mat(-ALLEY.half + t * ALLEY.half * 2, y - Math.sin(t * Math.PI) * sag, z + t * 0.6, random() * 6), s.rect, [random(), 2.2, 0, 0]);
			}
			w.light([0, y - 0.7, z + 0.3], [2.6, 0.75, 0.3], 8, [0, 0, 0], -1, 1.5);
		}
		w.unique(b, 0);
	}

	// (what stands along the walls is placed front by front, clear of every door: scene/dressing.ts)
	// Under the tracks: machines, a parked van with its lamps on, steam from a manhole.
	{
		const vanMesh = w.mesh('van', (c) => props.van(c), true, 30, 0);
		w.add(vanMesh, mat(11, 0, -3.5, 0.04), [0.75, 0.75, 0.72, 0], [0.3, 9, 0, 0]);
		w.colliders.push({ min: [9.2, 0, -4.3], max: [12.8, 1.9, -2.7] });
		w.add(vanMesh, mat(-19, 0, 3.5, Math.PI + 0.03), [0.1, 0.1, 0.12, 0], [0.6, 0, 0, 0]);
		// Three cars that pass along the cross street (movers 2 to 4), and four craft overhead (5 to 8).
		for (let i = 0; i < 3; i++) w.add(vanMesh, mat(0, 0, 0), pick([[0.8, 0.8, 0.8, 0], [0.75, 0.6, 0.05, 0], [0.05, 0.05, 0.06, 0]] as [number, number, number, number][]), [i, 9, 2 + i, 0], F_REFLECT | F_ALWAYS);
		const droneMesh = w.mesh('drone', () => props.drone(), false, 0, 0);
		for (let i = 0; i < 4; i++) {
			w.add(droneMesh, mat(0, 0, 0, 0, 1.6), [1, 1, 1, 0], [i, 0, 5 + i, 0], F_ALWAYS);
			w.add(lamp, mat(-1.8, 0, 0, 0, 0.35), [1, 0.05, 0.03, 0], [i * 0.37, 30, 5 + i, 2], F_ALWAYS);
			w.add(lamp, mat(1.8, 0, 0, 0, 0.35), [0.05, 1, 0.2, 0], [i * 0.37 + 0.5, 30, 5 + i, 2], F_ALWAYS);
			w.add(lamp, mat(0, -1.0, 0.6, 0, 0.45), [0.9, 0.95, 1, 0], [0.9, 40, 5 + i, 0], F_ALWAYS);
		}
		for (let x = -9; x > -14; x -= 1.06) { vend(mat(x, 0, 3.9, Math.PI), mat(x, 1.25, 3.9 - 0.335, Math.PI, 0.92, 0.9, 1)); signLight(VENDING, [x, 1.55, 3.4], [0, 0, 0], 1.6, 0, 1.0); }
		w.sound.vending.push([-11, 1, 3.6]);
		// (bicycles left in a row under the tracks, beside a pier: off the pavement, where people walk along the shops)
		for (let i = 0; i < 6; i++) w.add(bicycle, mat(16.2 + i * 0.5, 0, 0, range(-0.2, 0.2) + Math.PI / 2), [range(0.1, 0.8), range(0.1, 0.8), range(0.1, 0.8), 0], [random(), 0, 0, 0]);
	}
	// The cross street is closed at both ends: road works to the east, the locked gate of a car park to the west.
	{
		const b = new MeshBuilder(8192), X = 58;
		// East: a hoarding of steel panels behind a row of barriers and cones, lamps blinking on top.
		b.mat([0.75, 0.75, 0.72], 0.5, 0.6, M.RIBBED).box(X, 1.5, 0, 0.08, 3.0, ALLEY.cross * 2, '-x+x+y');
		for (let z = -4.2; z <= 4.2; z += 1.4) b.mat([0.3, 0.3, 0.3], 0.5, 0.8).box(X - 0.08, 1.5, z, 0.08, 3.1, 0.08);
		b.mat([0.85, 0.55, 0.05], 0.5).box(X - 0.06, 0.9, 0, 0.02, 0.5, ALLEY.cross * 2, '-x');
		for (let z = -3.6; z <= 3.6; z += 1.8) {
			// (the barriers close the roadway; the pavements either side stay open to the last shops' doors)
			if (Math.abs(z) < 2) {
				b.mat([0.85, 0.2, 0.03], 0.5).box(X - 2.2, 0.75, z, 0.06, 0.25, 1.5).box(X - 2.2, 0.35, z, 0.06, 0.12, 1.5);
				b.mat([0.3, 0.3, 0.3], 0.5, 0.8).box(X - 2.2, 0.45, z - 0.7, 0.3, 0.9, 0.05).box(X - 2.2, 0.45, z + 0.7, 0.3, 0.9, 0.05);
			}
			w.add(cone, mat(X - 3.4, 0, z + 0.5, z));
			w.add(lamp, mat(X - 0.1, 3.12, z, 0, 0.16), [1, 0.5, 0.05, 0], [z * 0.13, 16, 0, 1.6], F_ALWAYS);
		}
		w.light([X - 1.5, 2.6, 0], [2.4, 1.2, 0.2], 9, [0, 0, 0], -1, 0.6);
		const works = pick(atlas.of.poster);
		w.add(poster, mat(X - 0.13, 1.7, 1.5, -Math.PI / 2, 1.0, 1.4, 1), works.rect, [0.2, 0, 0, 0], 0);
		// West: a chain-link gate between concrete posts, chained shut; the car park's sign over it.
		b.mat([0.36, 0.36, 0.35], 0.8, 0, M.CONCRETE).box(-X, 1.6, -4.2, 0.5, 3.2, 0.6).box(-X, 1.6, 4.2, 0.5, 3.2, 0.6).box(-X, 1.6, 0, 0.3, 3.2, 0.3);
		b.mat([0.45, 0.46, 0.47], 0.4, 0.9);
		for (const z0 of [-3.9, 0.15]) {
			b.box(-X, 2.9, z0 + 1.875, 0.05, 0.05, 3.75).box(-X, 0.15, z0 + 1.875, 0.05, 0.05, 3.75).box(-X, 1.5, z0 + 1.875, 0.05, 0.05, 3.75);
			for (let i = 0; i <= 30; i++) b.box(-X, 1.52, z0 + (i * 3.75) / 30, 0.012, 2.75, 0.012);
			for (let y = 0.3; y < 2.9; y += 0.14) b.box(-X, y, z0 + 1.875, 0.01, 0.01, 3.75);
		}
		b.mat([0.5, 0.42, 0.2], 0.4, 0.9).torus(-X + 0.06, 1.3, 0.1, 0.09, 0.012, 10, 5);
		const parking = atlas.of.horizontal[7];
		flatSign({ ox: -X + 0.2, oz: 2.4, a: Math.PI / 2 }, parking, 2.4, 3.9, 0.1, 4.6, 4.6 / parking.aspect, 0.9);
		w.unique(b);
		// (the barriers stop the camera all the way up: there is nothing behind them)
		w.colliders.push({ min: [X - 0.3, 0, -ALLEY.cross - 1], max: [X + 30, 200, ALLEY.cross + 1] }, { min: [-X - 30, 0, -ALLEY.cross - 1], max: [-X + 0.3, 200, ALLEY.cross + 1] });
		w.colliders.push({ min: [X - 2.4, 0, -2.6], max: [X - 2.0, 1.0, 2.6] });
	}
	// Holograms over the street; steam from the manholes.
	for (const [x, y, z, yaw, size] of [[1.4, 6.8, 30, 0.4, 3.2], [-1.2, 8.5, -24, -0.3, 3.6], [0.4, 12, 52, 0.1, 5], [-0.6, 11, -52, 0.2, 4.6], [12, 12.5, -3.9, 0.0, 4]] as number[][]) {
		const s = pick(atlas.of.holo);
		for (const back of [0, Math.PI]) w.add(holo, mat(x, y, z, yaw + back, size * s.aspect, size, 1), s.rect, [random(), 1.6, 0, 0], F_HOLO | F_ALWAYS);
		signLight(s, [x, y - size * 0.3, z], [0, 0, 0], size * size * 0.35, 0, 0.9);
	}
	for (const z of [15, -12, 38, -44, 61]) w.vents.push([range(-1.2, 1.2), 0.05, z]);
	w.sound.vents = w.vents.slice();

	// -- things to climb: a stoop by the car park's gate, planks up onto a stack of pallets at the road works, a crate ------
	{
		const b = new MeshBuilder();
		const solid = (x0: number, x1: number, y1: number, z0: number, z1: number, surface: Surface) => {
			b.box((x0 + x1) / 2, y1 / 2, (z0 + z1) / 2, x1 - x0, y1, z1 - z0, '+x-x+y+z-z');
			w.solids.push({ min: [x0, 0, z0], max: [x1, y1, z1], surface });
		};
		b.mat([0.36, 0.36, 0.35], 0.8, 0, M.CONCRETE);
		// (the stoop stands against the wall by the gate, moved along it until it is clear of every doorway)
		const taken = [...w.doors.map((d) => d.pos), ...w.entries].filter((d) => Math.abs(d[2] - 4.5) < 0.6);
		let sx = -50.2;
		for (let k = 1; k < 60 && taken.some((d) => d[0] > sx - 1.3 && d[0] < sx + 2.7); k++) sx = -50.2 + (k % 2 ? 1 : -1) * Math.ceil(k / 2) * 0.25;
		for (let k = 0; k < 4; k++) solid(sx, sx + 1.4, (k + 1) * 0.18, 4.5 - (4 - k) * 0.3, 4.5, 'stairs');
		b.mat([0.3, 0.2, 0.11], 0.6, 0, M.WOOD);
		// (the pallets stand in the middle of the closed road, between the lanes: every wall of the street has doors in
		// it now, and nobody stacks pallets in a doorway)
		const px = 53.0;
		solid(px, px + 1.6, 0.5, -0.6, 0.6, 'wood');
		b.quad([px - 2.4, 0.02, 0.6], [px, 0.52, 0.6], [px, 0.52, -0.6], [px - 2.4, 0.02, -0.6]);
		b.quad([px - 2.4, 0, 0.6], [px, 0, 0.6], [px, 0.5, 0.6], [px - 2.4, 0, 0.6]);
		b.quad([px, 0, -0.6], [px - 2.4, 0, -0.6], [px, 0.5, -0.6], [px, 0, -0.6]);
		w.ramps.push({ min: [px - 2.4, 0, -0.6], max: [px, 0.52, 0.6], axis: 0, from: 0.02, to: 0.52, surface: 'wood' });
		solid(-2.75, -2.15, 0.62, 9.3, 9.9, 'wood');
		b.mat([0.16, 0.1, 0.05], 0.6, 0.3).box(-2.45, 0.31, 9.6, 0.62, 0.05, 0.62).box(-2.45, 0.6, 9.6, 0.62, 0.04, 0.62);
		w.unique(b);
	}
	// -- what is loose (it can be kicked about), and what is solid enough to stand on ---------------------------------------
	{
		const cans = [0, 1].map((k) => w.mesh(`litter${k}`, () => props.litter(k), false, 0, 0.01));
		for (let i = 0; i < 70; i++) {
			const k = chance(0.6) ? 0 : 1, x = (chance(0.5) ? 1 : -1) * range(0.4, 2.5), z = range(-74, 74);
			if (Math.abs(z) < 6) continue;
			w.add(cans[k], mat(x, k ? 0.11 : 0.06, z, random() * 6), k ? [1, 1, 1, 0] : pick([[0.8, 0.1, 0.1, 0], [0.9, 0.9, 0.9, 0], [0.1, 0.3, 0.8, 0], [0.9, 0.7, 0.1, 0]] as [number, number, number, number][]), [random(), 0, 0, 0], 0);
		}
		// Single cartons and crates, some stacked: light enough to shove, solid enough to climb.
		const carton = w.mesh('carton', () => props.looseBox(0), false, 0, 0.008), crate = w.mesh('crate', () => props.looseBox(1), false, 0, 0.008);
		for (const [x, z, n] of [[-1.95, 12.4, 2], [2.2, 27, 3], [-2.1, -9, 2], [2.0, -47, 3], [-2.2, 55, 1], [1.9, 63, 2], [20, 3.2, 3], [-30, -3.3, 2]]) {
			for (let k = 0; k < n; k++) w.add(carton, mat(x + range(-0.03, 0.03), 0.17 + k * 0.34, z + range(-0.03, 0.03), range(-0.25, 0.25)), [range(0.85, 1), range(0.8, 1), range(0.75, 1), 0], [random(), 0, 0, 0]);
		}
		for (const [x, z] of [[2.1, 14.5], [-2.0, 31], [2.2, -30], [-1.8, -62], [30, 3.3], [-22, 3.4]]) w.add(crate, mat(x, 0.15, z, random() * 3), pick([[0.75, 0.6, 0.08, 0], [0.6, 0.08, 0.06, 0], [0.08, 0.2, 0.5, 0]] as [number, number, number, number][]), [random(), 0, 0, 0]);
		const packing = w.mesh('packing', () => props.looseBox(2), false, 0, 0.006);
		for (const [x, y, z] of [[2.0, 0.25, 34], [2.0, 0.75, 34], [1.45, 0.25, 34.1], [-2.0, 0.25, -26], [-2.0, 0.25, 47], [-2.0, 0.75, 47], [40, 0.25, -3.6], [-36, 0.25, 3.6]]) w.add(packing, mat(x, y, z, range(-0.1, 0.1)), [1, 1, 1, 0], [random(), 0, 0, 0]);
		const loose = new Map<number, ['ball' | 'box', number, number, Sound]>();
		loose.set(packing, ['box', 0, 18, 'box']);
		for (const m of rubbish) loose.set(m, ['ball', 0.36, 3, 'soft']);
		for (const m of cartons) loose.set(m, ['box', 0, 4, 'box']);
		loose.set(carton, ['box', 0, 2.5, 'box']).set(crate, ['box', 0, 4, 'plastic']);
		loose.set(cone, ['box', 0, 1.5, 'plastic']).set(bicycle, ['box', 0, 14, 'metal']).set(scooter, ['box', 0, 45, 'metal']).set(umbrellas[1], ['box', 0, 5, 'metal']);
		loose.set(cans[0], ['ball', 0.05, 0.1, 'can']).set(cans[1], ['ball', 0.07, 0.3, 'glass']);
		// (and what each is made of, underfoot)
		const solid = new Map<number, Surface>([...crates.map((m): [number, Surface] => [m, 'plastic']), [condenser, 'metal'], [standing, 'metal'], ...plants.map((m): [number, Surface] => [m, 'concrete']), [stool, 'wood'], ...vendings.map((m): [number, Surface] => [m, 'metal'])]);
		for (let i = 0; i < w.count; i++) {
			const o = i * INSTANCE_FLOATS, d = w.instances, id = w.instanceMesh[i], mesh = w.meshes[id].mesh;
			if (d[o + 18] !== 0) continue;                          // (it rides a mover)
			const point = (p: number[]): Vec3 => [0, 1, 2].map((r) => d[o + r * 4] * p[0] + d[o + r * 4 + 1] * p[1] + d[o + r * 4 + 2] * p[2] + d[o + r * 4 + 3]) as Vec3;
			const kind = loose.get(id);
			if (kind) {
				// The body's frame: the mesh's box (or its bounding sphere's centre), turned as the instance is, scales taken out.
				const c = kind[0] === 'ball' ? mesh.center : mesh.min.map((v, k) => (v + mesh.max[k]) / 2);
				const scale = [0, 1, 2].map((k) => Math.hypot(d[o + k], d[o + 4 + k], d[o + 8 + k]));
				const rot: number[] = [];
				for (let r = 0; r < 3; r++) for (let k = 0; k < 3; k++) rot.push(d[o + r * 4 + k] / scale[k]);
				const half = [0, 1, 2].map((k) => (scale[k] * (mesh.max[k] - mesh.min[k])) / 2) as Vec3;
				const base = [scale[0], 0, 0, -scale[0] * c[0], 0, scale[1], 0, -scale[1] * c[1], 0, 0, scale[2], -scale[2] * c[2]];
				w.bodies.push({ instance: i, shape: kind[0], radius: kind[1], half, mass: kind[2], sound: kind[3], pos: point(c), rot, base });
			} else if (solid.has(id)) {
				const box: Box = { min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity], surface: solid.get(id) };
				for (let c = 0; c < 8; c++) {
					const p = point([c & 1 ? mesh.max[0] : mesh.min[0], c & 2 ? mesh.max[1] : mesh.min[1], c & 4 ? mesh.max[2] : mesh.min[2]]);
					for (let k = 0; k < 3; k++) { box.min[k] = Math.min(box.min[k], p[k]); box.max[k] = Math.max(box.max[k], p[k]); }
				}
				w.solids.push(box);
			}
		}
	}
	return w;
}
