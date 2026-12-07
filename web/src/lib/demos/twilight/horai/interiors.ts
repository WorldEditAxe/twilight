// What rooms are made of and filled with: the kit that the flats (apartments.ts), the second island's house
// (island2.ts) and the other interiors are furnished from. furniture.ts holds the larger pieces; here are
//
//   materials   ROOM (ids 100..119, shaders/materials-interiors.glsl) and their variants by name: a `Skin` is a
//               material with one of its variants (a species of wood, a cloth's colour, a glaze)
//   primitives  the shapes of shapes.ts, taking a Skin: rb (a box with eased edges), tn (turned), tb (a tube), ball,
//               card (a rectangle whose uv run 0..1: pictures, screens, rugs), soft (a cushion), drape (cloth laid
//               over a bed), curtain (cloth hanging in folds)
//   a room      `inRoom()` says whose room is being built: the lamps register with its zone (lights.ts), the pieces
//               report what stops the walker to its list of solids
//   fittings    lamps of every kind, switches and sockets, an air conditioner, doors, shoji, pictures, clocks
//   plants      pots with real leaves: a monstera, a rubber plant, a snake plant, a pothos, a bonsai, cut branches
//   smalls      what lies about: crockery, books, bottles, laptops, shoes, bags, boxes
//
// Everything is built in the builder's current frame (shapes.ts `within`), on its floor at y = 0. A piece of furniture
// has its back along z = 0 and looks towards +z, centred on x, unless it says otherwise; `put()` stands one somewhere,
// turned by a yaw (0: looking +z, π/2: +x, π: -z, -π/2: -x).

import type { Solid } from './architecture.ts';
import { addLight } from './lights.ts';
import { MeshBuilder, addSphere, v3 } from './mesh.ts';
import { apply, rbox, rotation, surface, tag, translation, turned, within, type TurnedOptions } from './shapes.ts';
import { tagSurface, type Surface } from './surfaces.ts';
import { TAU, type Vec3 } from './world.ts';

/** The rooms' materials (shaders/materials-interiors.glsl). */
export const ROOM = {
	WOOD: 100, FLOOR: 101, TATAMI: 102, WALL: 103, TILE: 104, CLOTH: 105, METAL: 106, CERAMIC: 107, PLASTIC: 108, PAPER: 109,
	LEAF: 110, SHADE: 111, RUG: 112, ART: 113, SCREEN: 114, CLOCK: 115, WICKER: 116, FILL: 117, MIRROR: 118, KEYS: 119, LABEL: 120
} as const;

/** A material and one of its variants. */
export type Skin = readonly [material: number, variant: number];
const skins = <K extends string>(mat: number, names: readonly K[]) => Object.fromEntries(names.map((n, i) => [n, [mat, i] as Skin])) as Record<K, Skin>;

export const WOOD = skins(ROOM.WOOD, ['oak', 'walnut', 'pine', 'white', 'ebony', 'cherry', 'ply', 'grey', 'keyaki', 'piano'] as const);
export const FLOOR = skins(ROOM.FLOOR, ['oak', 'ash', 'walnut', 'maple', 'parquet', 'vinyl', 'studio', 'pine'] as const);
export const WALL = skins(ROOM.WALL, ['cream', 'white', 'sandGreen', 'sandOchre', 'blue', 'concrete', 'ceiling', 'sage', 'rose', 'teal'] as const);
export const TILE = skins(ROOM.TILE, ['terracotta', 'slate', 'speckled', 'white', 'mosaic', 'charcoal', 'creamWall', 'setts'] as const);
export const CLOTH = skins(ROOM.CLOTH, [
	'offWhite', 'linen', 'bottle', 'mustard', 'terracotta', 'navy', 'greyBlue', 'charcoal', 'grey', 'white', 'rose', 'sage',
	'indigo', 'burgundy', 'sky', 'cream', 'leather', 'blackLeather', 'denim', 'orange', 'purple', 'teal', 'yellow', 'red',
	'stripeNavy', 'stripeMustard', 'gingham', 'plaid', 'futonPrint', 'dots', 'confetti', 'heriBlack', 'heriGreen', 'towel',
	'towelBlue', 'knit', 'sheer', 'patchwork', 'noren', 'canvas'
] as const);
/** Added to a cloth's variant: the same cloth as one thin sheet that lets light through (curtains; materials-interiors.glsl). */
export const THIN = 50;
export const METAL = skins(ROOM.METAL, ['steel', 'brass', 'black', 'chrome', 'copper', 'enamel', 'iron', 'gilt', 'alu', 'red'] as const);
export const CERAMIC = skins(ROOM.CERAMIC, ['white', 'celadon', 'blueWhite', 'tenmoku', 'terracotta', 'stone', 'mustard', 'black', 'acrylic', 'redLacquer', 'blackLacquer', 'glass'] as const);
export const PLASTIC = skins(ROOM.PLASTIC, ['white', 'grey', 'dark', 'black', 'red', 'blue', 'yellow', 'green', 'orange', 'pink', 'teal', 'beige', 'clear', 'purple', 'brown', 'sky'] as const);
export const PAPER = skins(ROOM.PAPER, ['shoji', 'fusuma', 'page', 'card', 'news', 'calendar', 'music', 'poster', 'shade', 'note', 'magazine'] as const);
export const LEAF = skins(ROOM.LEAF, ['deep', 'splashed', 'snake', 'pine', 'moss', 'dry', 'white', 'pink', 'mandarin', 'apple', 'banana', 'crust'] as const);
export const SHADE = skins(ROOM.SHADE, ['warm', 'cool', 'paper', 'linen', 'bulb', 'strip', 'night', 'daylight'] as const);
export const RUG = skins(ROOM.RUG, ['persian', 'kilim', 'shag', 'blocks', 'rush', 'play', 'braided', 'dropCloth', 'check', 'coir'] as const);
export const FILL = skins(ROOM.FILL, ['soil', 'rice', 'tea', 'coffee', 'miso', 'water'] as const);
export const WICKER = skins(ROOM.WICKER, ['natural', 'dark', 'bamboo'] as const);
export const MIRROR: Skin = [ROOM.MIRROR, 0];
/** A book's cover by number (each number its own colour and lettering). */
export const bookSkin = (n: number): Skin => [ROOM.PAPER, 20 + (Math.floor(n) % 70)];
export const art = (n: number): Skin => [ROOM.ART, n];
export const screen = (n: number): Skin => [ROOM.SCREEN, n];

/** A small repeatable random source. */
export function rng(seed: number) {
	let s = (Math.floor(seed * 7919) ^ 0x9e3779b9) >>> 0;
	return () => {
		s = (s + 0x6d2b79f5) >>> 0;
		let t = Math.imul(s ^ (s >>> 15), 1 | s);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

// -- the room being built ---------------------------------------------------------------------------------------------------

const here: { solids: Solid[] | null; zone: number; bottom?: number; top?: number } = { solids: null, zone: 0 };

/**
 * Builds a room: while `fn` runs, lamps belong to `zone` and the pieces' footprints go to `solids` (held between
 * `bottom` and `top`, world heights: a storey; leave them out for a building of one storey).
 */
export function inRoom(room: { solids: Solid[] | null; zone: number; bottom?: number; top?: number }, fn: () => void) {
	const saved = { ...here };
	Object.assign(here, { bottom: undefined, top: undefined }, room);
	fn();
	Object.assign(here, saved);
}

/** What the walker cannot pass: a rectangle of the current frame, x0..x1 by z0..z1. */
export function block(b: MeshBuilder, x0: number, x1: number, z0: number, z1: number) {
	if (!here.solids) return;
	const m = b.transform, c = apply(m, [(x0 + x1) / 2, 0, (z0 + z1) / 2]);
	here.solids.push({ kind: 'box', x: c[0], z: c[2], hx: Math.abs(x1 - x0) / 2, hz: Math.abs(z1 - z0) / 2, yaw: Math.atan2(-m[2], m[0]), bottom: here.bottom, top: here.top });
}

/**
 * What the floor over a rectangle of the current frame (x0..x1 by z0..z1, at height y) is made of, for the sound of
 * footsteps (surfaces.ts): boards, mats, tiles, a rug. Later calls lie over earlier ones.
 */
export function floorIs(b: MeshBuilder, kind: Surface, x0: number, x1: number, z0: number, z1: number, y = 0) {
	const m = b.transform, c = apply(m, [(x0 + x1) / 2, y, (z0 + z1) / 2]), k = Math.hypot(m[0], m[2]);
	tagSurface(kind, { x: c[0], z: c[2], hx: (Math.abs(x1 - x0) / 2) * k, hz: (Math.abs(z1 - z0) / 2) * k, yaw: Math.atan2(-m[2], m[0]) }, c[1] - 0.45, c[1] + 0.6);
}

/**
 * The day coming in through an opening: `p` is the middle of the pane (current frame), `into` the way into the room,
 * `w` by `h` the opening. The light is a patch of sky a hand inside the glass (lights.ts `window`), so that curtains
 * drawn back beside the pane do not stand in its way; an opening wider than 4.2 m is as many patches side by side.
 */
export function daylight(b: MeshBuilder, p: Vec3, into: Vec3, w: number, h: number, through = 0.85) {
	const m = b.transform, turn = (v: Vec3): Vec3 => [m[0] * v[0] + m[4] * v[1] + m[8] * v[2], m[1] * v[0] + m[5] * v[1] + m[9] * v[2], m[2] * v[0] + m[6] * v[1] + m[10] * v[2]];
	const along: Vec3 = [into[2], 0, -into[0]], n = Math.max(1, Math.ceil(w / 4.2));
	for (let k = 0; k < n; k++) {
		const o = ((k + 0.5) / n - 0.5) * w;
		addLight({
			pos: apply(m, [p[0] + along[0] * o + into[0] * 0.22, p[1], p[2] + along[2] * o + into[2] * 0.22]), dir: turn(into), window: (w / n) * h,
			color: [through, through, through], range: 4.5 + Math.sqrt((w / n) * h), always: 1, zone: here.zone || undefined
		});
	}
}

/** A lamp's light at p (current frame), in the room's zone. */
export function glow(b: MeshBuilder, p: Vec3, color: Vec3, range: number, shadow = false, down?: number) {
	if (Math.max(...color) <= 0) return;   // (a lamp that is switched off: its shade is there, its light is not)
	// (`down`: an opaque shade lets the light out below only, a cone of this cosine: a pool on the table, the ceiling dim)
	// (In a home the lamps are off by day: zones 1 to 10 but the lobby, common.glsl homeZone().)
	addLight({ pos: apply(b.transform, p), color, range, always: here.zone >= 1 && here.zone <= 10 && here.zone !== 3 ? 2 : 1, zone: here.zone || undefined, shadow, ...(down === undefined ? {} : { dir: [0, -1, 0] as Vec3, cone: down }) });
}

/** Stands something at (x, y, z) of the current frame, turned by `yaw`. */
export function put(b: MeshBuilder, x: number, y: number, z: number, yaw: number, fn: () => void) {
	within(b, [translation(x, y, z), rotation('y', yaw)], fn);
}
/** Runs `fn` with everything it builds made `k` times as large (a child's shoes, a small pot). */
export function scaled(b: MeshBuilder, k: number, fn: () => void) {
	within(b, new Float32Array([k, 0, 0, 0, 0, k, 0, 0, 0, 0, k, 0, 0, 0, 0, 1]), fn);
}
/** ... tipped as well: `tilt` leans it back about its x axis, `roll` about z. */
export function lean(b: MeshBuilder, x: number, y: number, z: number, yaw: number, tilt: number, fn: () => void, roll = 0) {
	within(b, [translation(x, y, z), rotation('y', yaw), rotation('x', tilt), rotation('z', roll)], fn);
}

// -- primitives ---------------------------------------------------------------------------------------------------------------

/** Runs `fn` with the skin's material, then marks what it built with the skin's variant. */
export function skinned(b: MeshBuilder, s: Skin, fn: (mat: number) => void) {
	const from = b.vertexCount;
	fn(s[0]);
	tag(b, from, s[1]);
}
/** A box with eased edges. */
export const rb = (b: MeshBuilder, s: Skin, c: Vec3, hx: number, hy: number, hz: number, r = 0.006, ao = 1) =>
	skinned(b, s, (m) => rbox(b, c, hx, hy, hz, m, r, 1, '', ao));
/** A plain box (twelve triangles: for what is small, thin or many). */
export const bx = (b: MeshBuilder, s: Skin, c: Vec3, hx: number, hy: number, hz: number, skip = '') =>
	skinned(b, s, (m) => b.box(c, hx, hy, hz, m, 1, skip));
/** Turned on a lathe: a profile of [radius, height] round the vertical through c. */
export const tn = (b: MeshBuilder, s: Skin, c: Vec3, profile: [number, number][], segs = 20, o: TurnedOptions = {}) =>
	skinned(b, s, (m) => turned(b, c, profile, segs, m, o));
/**
 * A turned profile drawn through a few points as a smooth curve (Catmull-Rom, `n` steps to a span), so that a vase's
 * shoulder or a basin's bowl is round in its height as well as round about its axis.
 */
export function smooth(profile: [number, number][], n = 4): [number, number][] {
	const out: [number, number][] = [], at = (i: number) => profile[Math.max(0, Math.min(profile.length - 1, i))];
	for (let i = 0; i < profile.length - 1; i++)
		for (let k = 0; k < n; k++) {
			const t = k / n, [a, c, d, e] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
			const f = (j: 0 | 1) => 0.5 * (2 * c[j] + (d[j] - a[j]) * t + (2 * a[j] - 5 * c[j] + 4 * d[j] - e[j]) * t * t + (3 * c[j] - a[j] - 3 * d[j] + e[j]) * t * t * t);
			out.push([Math.max(0, f(0)), f(1)]);
		}
	out.push(profile[profile.length - 1]);
	return out;
}
/** A tube through points. */
export const tb = (b: MeshBuilder, s: Skin, path: Vec3[], r: number | number[], segs = 8, caps = true) =>
	skinned(b, s, (m) => b.tube(path, typeof r === 'number' ? path.map(() => r) : r, segs, m, { capEnd: caps, capStart: caps }));
export const ball = (b: MeshBuilder, s: Skin, c: Vec3, rx: number, ry = rx, rz = rx, level = 2) =>
	skinned(b, s, (m) => addSphere(b, c, rx, ry, rz, m, level));
/** A straight rod between two points. */
export const rod = (b: MeshBuilder, s: Skin, a: Vec3, c: Vec3, r: number, segs = 8) => tb(b, s, [a, c], r, segs);

/**
 * A rectangle whose uv run 0..1 over it: standing in the plane z = c.z and looking towards +z ('z'), or lying flat
 * and read from the +z side ('y'). Pictures, screens, rugs, a page on a table.
 */
export function card(b: MeshBuilder, s: Skin, c: Vec3, hw: number, hh: number, plane: 'z' | 'y' = 'z', ao = 1, metres = false) {
	const su = metres ? 2 * hw : 1, sv = metres ? 2 * hh : 1;   // (`metres`: the uv in metres instead, for what repeats: keys)
	skinned(b, s, (m) => {
		const p: Vec3[] = plane === 'z'
			? [[c[0] - hw, c[1] - hh, c[2]], [c[0] + hw, c[1] - hh, c[2]], [c[0] + hw, c[1] + hh, c[2]], [c[0] - hw, c[1] + hh, c[2]]]
			: [[c[0] - hw, c[1], c[2] + hh], [c[0] + hw, c[1], c[2] + hh], [c[0] + hw, c[1], c[2] - hh], [c[0] - hw, c[1], c[2] - hh]];
		b.quad(p[0], p[1], p[2], p[3], m, [[0, 0], [su, 0], [su, sv], [0, sv]], [ao, ao, ao, ao]);
	});
}

/**
 * Where a cloth's mesh has its lines, along one direction: `runs` are stretches [length, step] laid end to end, each
 * cut into pieces no longer than its step (a flat stretch in hand-wide pieces, a turn over an edge in many short
 * ones). Returns the lines' places as fractions 0..1 of the whole, for shapes.ts surface() (`us`, `vs`).
 */
function clothLines(runs: [number, number][]): number[] {
	const at = [0];
	let x = 0;
	for (const [length, step] of runs) {
		if (length <= 1e-6) continue;
		const n = Math.max(1, Math.ceil(length / step));
		for (let k = 1; k <= n; k++) at.push(x + (length * k) / n);
		x += length;
	}
	return at.map((v) => v / x);
}

/**
 * A cushion: two skins sewn round their edge, fullest in the middle. Half sizes (hx, hy, hz) round c; `pinch` makes
 * the corners (4: a pillow, 8: a boxy seat cushion); `under` is how much of the fullness the underside has. The
 * mesh's lines lie about 5 cm apart in the middle and close together towards the seam, where the skin turns over:
 * triangles are spent where the cloth bends, not on its flat (every room's cushions are drawn whenever the building is).
 */
export function soft(b: MeshBuilder, s: Skin, c: Vec3, hx: number, hy: number, hz: number, pinch = 4, under = 0.5, n = 0) {
	const full = (x: number, z: number) => Math.sqrt(Math.max(0, 1 - Math.pow(Math.abs(x), pinch)) * Math.max(0, 1 - Math.pow(Math.abs(z), pinch)));
	// (Evenly spaced round a circle and laid flat: the lines crowd towards the two ends.)
	// (... and two more close to each end: the turn at the seam is the tightest there is.)
	const lines = (h: number) => {
		const k = Math.max(8, Math.min(16, 2 * Math.ceil(h / 0.05)));
		const at = [0, 0.2, 0.5, ...Array.from({ length: k - 1 }, (_, i) => i + 1), k - 0.5, k - 0.2, k];
		return at.map((i) => 0.5 - 0.5 * Math.cos((Math.PI * i) / k));
	};
	// One skin all the way round: over the top from the back seam to the front one (t 0..1), then back underneath
	// (t 1..2). Along the seam the two meet point for point and share their normals there (shapes.ts surface()), so
	// the cushion's edge is a round turn of the cloth, not a crease.
	const us = lines(hx), over = lines(hz), ts = [...over, ...over.map((t) => 1 + t)];
	skinned(b, s, (m) =>
		surface(b, us.length - 1, ts.length - 1, (u, t) => {
			const x = u * 2 - 1, z = t <= 1 ? t * 2 - 1 : 3 - t * 2;
			return [c[0] + x * hx, c[1] + (t <= 1 ? 1 : -under) * hy * full(x, z), c[2] + z * hz];
		}, m, { us, vs: ts, uv: (u, t) => [u * 2 * hx, t * 2 * hz], flip: true })
	);
}

/**
 * Bedding laid over a mattress: from x = -w/2 to w/2 and z = z0 to z1 at height y, hanging `hang` down the two sides
 * and the foot, quilted and a little rumpled (`seed`). The cloth turns over the mattress's edge on a radius of 5 cm:
 * the mesh has a line every 8 cm on the flat and every centimetre and a half round that turn.
 */
export function drape(b: MeshBuilder, s: Skin, w: number, z0: number, z1: number, y: number, hang: number, seed = 1, puff = 0.03) {
	const r = 0.05, turn = (r * Math.PI) / 2;
	const edge = (d: number): [number, number] => {
		// (How far out and how far down a point lies that is d beyond the mattress's edge: round the corner, then down.)
		if (d <= 0) return [0, 0];
		const a = Math.min(d / r, Math.PI / 2);
		return d < turn ? [r * Math.sin(a), r * (1 - Math.cos(a))] : [r, r + d - turn];
	};
	const down: [number, number][] = [[Math.min(turn, hang), 0.016], [Math.max(0, hang - turn), 0.09]];
	const us = clothLines([...down.slice().reverse(), [w, 0.085], ...down]), vs = clothLines([[z1 - z0, 0.085], ...down]);
	skinned(b, s, (m) =>
		surface(b, us.length - 1, vs.length - 1, (u, v) => {
			const sx = (u - 0.5) * (w + 2 * hang), sz = z0 + v * (z1 - z0 + hang);
			const [ox, dx] = edge(Math.abs(sx) - w / 2), [oz, dz] = edge(sz - z1);
			const flat = Math.max(0, 1 - (dx + dz) * 12);
			const quilt = Math.abs(Math.sin(sx * 9 + seed)) * Math.abs(Math.sin(sz * 8 + seed * 2));
			const rumple = 0.012 * Math.sin(sx * 7 + sz * 3 + seed * 5) + 0.008 * Math.sin(sz * 13 - sx * 5 + seed);
			// (It lies on the mattress: however it is rumpled, never lower than a few millimetres over it.)
			const loose = puff * (0.45 + 0.55 * quilt) + rumple, lift = loose > 0.012 ? loose : 0.006 + 0.006 * Math.exp((loose - 0.012) / 0.006);
			return [Math.sign(sx) * (Math.min(Math.abs(sx), w / 2) + ox), y + flat * lift - dx - dz + 0.004 * Math.sin(sx * 31 + sz * 17) * (1 - flat), Math.min(sz, z1) + oz];
		}, m, { us, vs, uv: (u, v) => [u * (w + 2 * hang), v * (z1 - z0 + hang)], flip: true })
	);
}

/**
 * Cloth hanging in folds from a rail at height `top` down to `bottom`: it covers `width` along x from x0, gathered
 * from a cloth `fullness` times as wide; the folds are tight at the heading and open towards the hem, no two alike.
 * Ten lines to a fold and one every two hands down its length: a fold is round, and sways a little on its way down.
 */
export function curtain(b: MeshBuilder, s: Skin, x0: number, width: number, top: number, bottom: number, z: number, fullness = 2.2, seed = 0) {
	const folds = Math.max(2, Math.round((width * fullness) / 0.24)), rows = Math.max(6, Math.ceil((top - bottom) / 0.22));
	// (A curtain is one thin sheet with the window behind it: interiors' cloth material lets the day through it, `THIN`.)
	skinned(b, s[0] === ROOM.CLOTH && s[1] < THIN ? [s[0], s[1] + THIN] : s, (m) =>
		surface(b, folds * 10, rows, (u, v) => {
			const open = 0.45 + 0.55 * Math.sqrt(v), a = u * folds * TAU + seed;
			// (each fold a little deeper or shallower than its neighbour, and leaning as it falls)
			const depth = 0.045 * open * (0.8 + 0.2 * Math.sin(a * 0.31 + seed * 1.7));
			const sway = 0.012 * Math.sin(a * 0.5 + v * 3) * v + 0.006 * Math.sin(a * 0.23 + v * 5 + seed) * v;
			return [x0 + u * width + sway, top - v * (top - bottom), z + depth * Math.sin(a + 0.35 * Math.sin(v * 4 + seed) * v) + 0.012 * Math.sin(a * 0.37 + seed) * v];
		}, m, { uv: (u, v) => [u * width * fullness, v * (top - bottom)] })
	);
}

/**
 * A cloth hung over a rail along x at (y, z): `front` and `back` are how far it hangs down either side. It lies
 * round the rail (the mesh follows that turn in short steps) and hangs from it in two soft waves.
 */
export function hung(b: MeshBuilder, s: Skin, x: number, w: number, y: number, z: number, front: number, back: number, seed = 0) {
	const r = 0.014, turn = (r * Math.PI) / 2;
	const side = (len: number): [number, number][] => [[Math.min(turn, len), 0.0045], [Math.max(0, len - turn), 0.05]];
	const vs = clothLines([...side(back).reverse(), ...side(front)]), us = clothLines([[w, 0.035]]);
	skinned(b, s, (m) =>
		surface(b, us.length - 1, vs.length - 1, (u, v) => {
			const t = v * (front + back) - back, way = t < 0 ? -1 : 1, d = Math.abs(t), a = Math.min(d / r, Math.PI / 2);
			const wave = (0.006 * Math.sin(u * 9 + seed) + 0.003 * Math.sin(u * 23 + seed * 2 + d * 9)) * Math.min(1, d * 6);
			return [x + (u - 0.5) * w, y + 0.012 - r * (1 - Math.cos(a)) - Math.max(0, d - turn), z + way * (r * Math.sin(a) + wave)];
		}, m, { us, vs, uv: (u, v) => [u * w, v * (front + back)] })
	);
}

// -- lamps ----------------------------------------------------------------------------------------------------------------

const WARM: Vec3 = [1.0, 0.62, 0.3], COOL: Vec3 = [0.82, 0.9, 1.0], NEUTRAL: Vec3 = [1.0, 0.8, 0.58];
const lit = (c: Vec3, k: number): Vec3 => [c[0] * k, c[1] * k, c[2] * k];
export const LIGHT = { WARM, COOL, NEUTRAL, lit };

/** A ceiling light: an opal dish on a white base, as Japanese flats have. At (x, z) under a ceiling at height y. */
export function ceilingLight(b: MeshBuilder, x: number, y: number, z: number, o: { cool?: boolean; power?: number; range?: number; shadow?: boolean; r?: number } = {}) {
	const r = o.r ?? 0.26;
	tn(b, PLASTIC.white, [x, y - 0.03, z], [[r * 0.5, 0.03], [r * 1.02, 0.03], [r * 1.02, 0.0]], 28);
	tn(b, o.cool ? SHADE.cool : SHADE.warm, [x, y - 0.11, z], [[0, 0], [r * 0.55, 0.008], [r * 0.9, 0.035], [r, 0.08]], 28);
	glow(b, [x, y - 0.32, z], lit(o.cool ? COOL : NEUTRAL, o.power ?? 2.0), o.range ?? 4.6, o.shadow);
}

/** A pendant: a flex from the ceiling (at height `ceiling`) down to a shade whose lower rim is at `y`. Kinds: a paper globe, a metal cone, a linen drum. */
export function pendant(b: MeshBuilder, x: number, ceiling: number, z: number, y: number, kind: 'globe' | 'cone' | 'drum', o: { power?: number; range?: number; shadow?: boolean; skin?: Skin; cool?: boolean; r?: number } = {}) {
	const r = o.r ?? (kind === 'globe' ? 0.2 : 0.17);
	tn(b, PLASTIC.white, [x, ceiling - 0.025, z], [[0.012, 0], [0.05, 0.004], [0.05, 0.025]], 14);
	let top = y + 0.2;
	if (kind === 'globe') {
		// A paper lantern on its ribs: a flattened sphere, open at the bottom.
		top = y + r * 1.7;
		tn(b, SHADE.paper, [x, y, z], Array.from({ length: 11 }, (_, i) => { const a = -1.25 + (i / 10) * 2.6; return [r * Math.cos(a), r * 0.85 * (Math.sin(a) + 0.95)] as [number, number]; }), 28, { grainUp: true });
	} else if (kind === 'cone') {
		top = y + 0.2;
		tn(b, o.skin ?? METAL.black, [x, y, z], [[r, 0], [r * 0.96, 0.02], [0.045, 0.16], [0.03, 0.2], [0, 0.2]], 26);
		tn(b, SHADE.bulb, [x, y + 0.03, z], [[0, 0], [0.035, 0.01], [0.04, 0.05], [0.02, 0.1]], 14);
	} else {
		top = y + 0.24;
		tn(b, SHADE.linen, [x, y, z], [[r, 0], [r, 0.22]], 28, { grainUp: true });
		tn(b, SHADE.warm, [x, y + 0.03, z], [[0, 0], [r * 0.96, 0]], 20);
		for (let k = 0; k < 3; k++) rod(b, METAL.brass, [x, y + 0.22, z], [x + Math.cos(k * 2.094) * r, y + 0.21, z + Math.sin(k * 2.094) * r], 0.003, 5);
	}
	rod(b, PLASTIC.black, [x, top, z], [x, ceiling - 0.02, z], 0.004, 5);
	if (kind === 'cone') {
		// A metal cone: all its light goes down in a pool (a little escapes off the table and the floor: a dim fill).
		glow(b, [x, y + 0.04, z], lit(o.cool ? COOL : WARM, (o.power ?? 1.8) * 1.7), o.range ?? 4.0, o.shadow, 0.34);
		glow(b, [x, y - 0.5, z], lit(o.cool ? COOL : WARM, (o.power ?? 1.8) * 0.22), (o.range ?? 4.0) * 0.8);
	} else glow(b, [x, y + 0.08, z], lit(o.cool ? COOL : WARM, o.power ?? 1.8), o.range ?? 4.0, o.shadow);
}

/** A floor lamp: a weighted foot, a slim stem, a drum shade at 1.5 m. */
export function floorLamp(b: MeshBuilder, x: number, z: number, o: { stem?: Skin; power?: number; range?: number; paper?: boolean } = {}) {
	const stem = o.stem ?? METAL.brass;
	tn(b, stem, [x, 0, z], [[0.14, 0], [0.14, 0.012], [0.03, 0.03], [0.012, 0.05]], 24);
	rod(b, stem, [x, 0.04, z], [x, 1.45, z], 0.011, 10);
	tn(b, o.paper ? SHADE.paper : SHADE.linen, [x, 1.34, z], [[0.19, 0], [0.16, 0.27]], 28, { grainUp: true });
	tn(b, stem, [x, 1.6, z], [[0.012, 0], [0.012, 0.03], [0, 0.035]], 8);
	glow(b, [x, 1.42, z], lit(WARM, o.power ?? 1.3), o.range ?? 3.4);
	block(b, x - 0.14, x + 0.14, z - 0.14, z + 0.14);
}

/** A table lamp on a surface at height y: a ceramic or turned base, a shade. */
export function tableLamp(b: MeshBuilder, x: number, y: number, z: number, o: { base?: Skin; power?: number; range?: number; paper?: boolean } = {}) {
	tn(b, o.base ?? CERAMIC.celadon, [x, y, z], [[0.05, 0], [0.065, 0.02], [0.075, 0.09], [0.04, 0.17], [0.015, 0.2], [0.012, 0.26]], 20);
	tn(b, o.paper ? SHADE.paper : SHADE.linen, [x, y + 0.24, z], [[0.13, 0], [0.09, 0.17]], 24, { grainUp: true });
	glow(b, [x, y + 0.3, z], lit(WARM, o.power ?? 0.9), o.range ?? 2.6);
}

/** A desk lamp with a jointed arm, its head turned down over the work (towards +x by default; `yaw` turns it). */
export function deskLamp(b: MeshBuilder, x: number, y: number, z: number, yaw = 0, o: { skin?: Skin; power?: number; cool?: boolean } = {}) {
	const s = o.skin ?? METAL.black;
	put(b, x, y, z, yaw, () => {
		tn(b, s, [0, 0, 0], [[0.075, 0], [0.075, 0.012], [0.02, 0.022], [0.012, 0.03]], 20);
		tb(b, s, [[0, 0.02, 0], [-0.06, 0.26, 0], [0.16, 0.42, 0]], 0.007, 8);
		ball(b, s, [-0.06, 0.26, 0], 0.014);
		lean(b, 0.16, 0.42, 0, 0, 0, () => tn(b, s, [0, -0.085, 0], [[0.075, 0], [0.07, 0.02], [0.03, 0.08], [0.02, 0.1], [0, 0.1]], 18), -0.5);
		lean(b, 0.16, 0.42, 0, 0, 0, () => tn(b, SHADE.bulb, [0, -0.075, 0], [[0, 0.0], [0.03, 0.01], [0.025, 0.04]], 12), -0.5);
		glow(b, [0.19, 0.36, 0], lit(o.cool ? COOL : WARM, (o.power ?? 0.9) * 1.8), 2.2, false, 0.3);   // (its head is a shade: a pool on the desk)
	});
}

/** An andon: a paper lantern in a light timber frame, standing on the floor. */
export function andon(b: MeshBuilder, x: number, z: number, o: { power?: number } = {}) {
	for (const [dx, dz] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) rb(b, WOOD.ebony, [x + dx * 0.11, 0.3, z + dz * 0.11], 0.008, 0.3, 0.008, 0.003);
	for (const y of [0.09, 0.58]) for (const [dx, dz, hx, hz] of [[0, -1, 0.11, 0.007], [0, 1, 0.11, 0.007], [-1, 0, 0.007, 0.11], [1, 0, 0.007, 0.11]]) rb(b, WOOD.ebony, [x + dx * 0.11, y, z + dz * 0.11], hx, 0.008, hz, 0.003);
	bx(b, SHADE.paper, [x, 0.335, z], 0.103, 0.24, 0.103, 'y-');
	rb(b, WOOD.ebony, [x, 0.02, z], 0.13, 0.012, 0.13, 0.004);
	glow(b, [x, 0.4, z], lit(WARM, o.power ?? 1.1), 3.0);
	block(b, x - 0.13, x + 0.13, z - 0.13, z + 0.13);
}

// -- fittings ---------------------------------------------------------------------------------------------------------------

/** A light switch (or a socket) on the wall behind z = 0, at (x, y). */
export function wallPlate(b: MeshBuilder, x: number, y: number, socket = false) {
	rb(b, PLASTIC.white, [x, y, 0.004], 0.035, 0.06, 0.004, 0.003);
	if (socket) for (const dy of [-0.022, 0.022]) for (const dx of [-0.008, 0.008]) bx(b, PLASTIC.black, [x + dx, y + dy, 0.0085], 0.0015, 0.006, 0.0005);
	else rb(b, PLASTIC.white, [x, y, 0.01], 0.018, 0.028, 0.003, 0.002);
}

/** A wall-mounted air conditioner (its back on z = 0, centred on x at height y): the louvre, the intake grille, a pilot light. */
export function aircon(b: MeshBuilder, x: number, y: number) {
	rb(b, PLASTIC.white, [x, y, 0.105], 0.4, 0.14, 0.105, 0.035);
	for (let k = 0; k < 5; k++) bx(b, PLASTIC.grey, [x, y + 0.125 - k * 0.0001, 0.05 + k * 0.03], 0.36, 0.002, 0.006);
	rb(b, PLASTIC.white, [x, y - 0.115, 0.15], 0.37, 0.006, 0.05, 0.003);
	bx(b, PLASTIC.dark, [x, y - 0.128, 0.12], 0.36, 0.006, 0.06);
	bx(b, PLASTIC.green, [x + 0.33, y - 0.06, 0.2105], 0.006, 0.003, 0.0005);
	tb(b, PLASTIC.white, [[x + 0.4, y - 0.05, 0.03], [x + 0.46, y - 0.05, 0.03], [x + 0.46, y + 0.2, 0.03]], 0.022, 8);
}

/** A picture in a frame on the wall behind z = 0: centre (x, y), half sizes of the picture, the frame's skin. */
export function framed(b: MeshBuilder, x: number, y: number, hw: number, hh: number, picture: Skin, frame: Skin = WOOD.walnut, mount = 0.03) {
	const f = 0.014, W = hw + mount, H = hh + mount;
	for (const s of [-1, 1]) {
		rb(b, frame, [x + s * (W + f), y, 0.012], f, H + 2 * f, 0.012, 0.003);
		rb(b, frame, [x, y + s * (H + f), 0.012], W, f, 0.012, 0.003);
	}
	if (mount > 0) card(b, PAPER.shade, [x, y, 0.008], W, H);
	card(b, picture, [x, y, 0.011], hw, hh);
}

/** A round wall clock on the wall behind z = 0 (it keeps time: the shader moves its hands). */
export function wallClock(b: MeshBuilder, x: number, y: number, r = 0.15, rim: Skin = PLASTIC.black) {
	within(b, [translation(x, y, 0), rotation('x', Math.PI / 2)], () => {
		tn(b, rim, [0, 0, 0], [[r, 0], [r * 1.07, 0.006], [r * 1.07, 0.03], [r, 0.036], [r * 0.985, 0.024]], 32);
		tn(b, PLASTIC.white, [0, 0.004, 0], [[0, 0.016], [r * 0.99, 0.016], [r * 0.99, 0]], 32);              // the dial's plate
		tn(b, METAL.brass, [0, 0.0225, 0], [[0.008, 0], [0.008, 0.004], [0.004, 0.007], [0, 0.007]], 12);     // the boss the hands turn on
	});
	card(b, [ROOM.CLOCK, 0], [x, y, 0.0215], r * 0.985, r * 0.985);
}

/** A month's calendar hung from a pin on the wall behind z = 0. */
export function calendar(b: MeshBuilder, x: number, y: number, w = 0.3, h = 0.42) {
	card(b, PAPER.calendar, [x, y, 0.004], w / 2, h / 2);
	rb(b, METAL.steel, [x, y + h / 2, 0.006], w / 2, 0.006, 0.004, 0.002);
	ball(b, METAL.brass, [x, y + h / 2 + 0.015, 0.005], 0.005, 0.005, 0.005, 1);
}

/** The rooms' mirrors: the middle of the glass, the way it faces, its two edges' directions and half sizes (world). */
export const MIRRORS: { centre: Vec3; normal: Vec3; across: Vec3; up: Vec3; hw: number; hh: number }[] = [];

/** A mirror in a slim frame on the wall behind z = 0. */
export function mirror(b: MeshBuilder, x: number, y: number, hw: number, hh: number, frame: Skin = WOOD.oak) {
	// (Where its glass is in the world: the renderer draws what the mirror nearest the eye shows.)
	const m = b.transform, turn = (v: Vec3): Vec3 => [m[0] * v[0] + m[4] * v[1] + m[8] * v[2], m[1] * v[0] + m[5] * v[1] + m[9] * v[2], m[2] * v[0] + m[6] * v[1] + m[10] * v[2]];
	const centre = apply(m, [x, y, 0.0186]);
	if (!MIRRORS.some((g) => Math.hypot(g.centre[0] - centre[0], g.centre[1] - centre[1], g.centre[2] - centre[2]) < 0.01))
		MIRRORS.push({ centre, normal: turn([0, 0, 1]), across: turn([1, 0, 0]), up: turn([0, 1, 0]), hw, hh });
	rb(b, frame, [x, y, 0.008], hw + 0.015, hh + 0.015, 0.008, 0.004);
	bx(b, MIRROR, [x, y, 0.0175], hw, hh, 0.001);
}

/**
 * A door leaf, hinged at the origin and swung open by `angle` (0: shut, along +x): a flush leaf with a lever handle
 * on both faces. `w` wide, `h` high.
 */
export function doorLeaf(b: MeshBuilder, x: number, z: number, yaw: number, angle: number, o: { w?: number; h?: number; skin?: Skin; glazed?: boolean } = {}) {
	const w = o.w ?? 0.76, h = o.h ?? 1.98, s = o.skin ?? WOOD.white;
	within(b, [translation(x, 0, z), rotation('y', yaw + angle)], () => {
		rb(b, s, [w / 2, h / 2 + 0.008, 0], w / 2, h / 2, 0.018, 0.004);
		if (o.glazed) bx(b, CERAMIC.acrylic, [w / 2, h * 0.62, 0], w / 2 - 0.12, h * 0.25, 0.019);
		for (const side of [-1, 1]) {
			within(b, [translation(w - 0.06, 1.0, side * 0.018), rotation('x', (side * Math.PI) / 2)], () => tn(b, METAL.steel, [0, 0, 0], [[0.024, 0], [0.024, 0.006], [0.009, 0.01], [0.009, 0.04]], 12));
			tb(b, METAL.steel, [[w - 0.06, 1.0, side * 0.055], [w - 0.17, 1.0, side * 0.055]], 0.008, 8);
		}
		for (const y of [0.25, h - 0.25]) rb(b, METAL.steel, [-0.004, y, 0], 0.006, 0.045, 0.014, 0.002);
	});
}

/**
 * A sliding panel in a timber frame, standing in the plane z = 0 from x0 to x1 and y0 to y1: a shoji (paper on a
 * lattice of thin bars, the day glowing through) or a fusuma (paper-covered, with a round pull).
 */
export function slidingPanel(b: MeshBuilder, kind: 'shoji' | 'fusuma', x0: number, x1: number, y0: number, y1: number, z = 0, frame: Skin = WOOD.pine) {
	const xc = (x0 + x1) / 2, yc = (y0 + y1) / 2, hw = (x1 - x0) / 2, hh = (y1 - y0) / 2, f = kind === 'shoji' ? 0.016 : 0.011;
	for (const s of [-1, 1]) {
		rb(b, kind === 'shoji' ? frame : WOOD.ebony, [xc + s * (hw - f), yc, z], f, hh, 0.014, 0.003);
		rb(b, kind === 'shoji' ? frame : WOOD.ebony, [xc, yc + s * (hh - f), z], hw - 2 * f, f, 0.014, 0.003);
	}
	if (kind === 'shoji') {
		bx(b, PAPER.shoji, [xc, yc, z], hw - 2 * f, hh - 2 * f, 0.0015, 'x+x-y+y-');
		const cols = Math.max(2, Math.round((x1 - x0) / 0.24)), rows = Math.max(3, Math.round((y1 - y0) / 0.3));
		for (let k = 1; k < cols; k++) bx(b, frame, [x0 + ((x1 - x0) * k) / cols, yc, z], 0.004, hh - 2 * f, 0.006);
		for (let k = 1; k < rows; k++) bx(b, frame, [xc, y0 + ((y1 - y0) * k) / rows, z], hw - 2 * f, 0.004, 0.006);
		// The skirt board at the foot.
		rb(b, frame, [xc, y0 + 0.14, z], hw - 2 * f, 0.12, 0.006, 0.002);
	} else {
		bx(b, PAPER.fusuma, [xc, yc, z], hw - 2 * f, hh - 2 * f, 0.009, 'x+x-y+y-');
		for (const s of [-1, 1]) within(b, [translation(x0 + 0.09, y0 + 0.85, z + s * 0.009), rotation('x', (s * Math.PI) / 2)], () => tn(b, METAL.iron, [0, 0, 0], [[0.026, 0], [0.026, 0.003], [0.02, 0.003], [0.018, -0.004], [0, -0.004]], 16));
	}
}

// -- plants -----------------------------------------------------------------------------------------------------------------

/** A leaf from `base` along `dir` (unit, roughly): `len` long, `wid` wide, drooping; uv 0..1 across and along. */
export function leaf(b: MeshBuilder, s: Skin, base: Vec3, dir: Vec3, len: number, wid: number, droop = 0.3, pointed = 1) {
	const d = v3.norm(dir);
	const side = v3.norm(Math.abs(d[1]) > 0.95 ? [1, 0, 0] : v3.cross(d, [0, 1, 0]));
	const up = v3.cross(side, d);
	skinned(b, s, (m) =>
		surface(b, 4, 6, (u, v) => {
			const shape = Math.pow(Math.sin(Math.PI * Math.min(1, v * 0.92 + 0.08)), 0.75 / pointed) * (pointed > 1 ? 1 - 0.35 * v : 1);
			const x = (u - 0.5) * wid * shape;
			const p = v3.add(base, v3.add(v3.scale(d, len * v), v3.add(v3.scale(side, x), v3.scale(up, Math.abs(u - 0.5) * wid * 0.35 * shape))));
			return [p[0], p[1] - droop * len * v * v, p[2]];
		}, m, { uv: (u, v) => [u, v] })
	);
}

/** A pot (terracotta, glazed, or a basket) of radius r and height h, filled with soil. */
export function pot(b: MeshBuilder, s: Skin, x: number, y: number, z: number, r: number, h: number, saucer = true) {
	tn(b, s, [x, y, z], [[r * 0.72, 0], [r * 0.98, h * 0.86], [r * 1.06, h * 0.87], [r * 1.06, h], [r * 0.96, h], [r * 0.93, h * 0.9]], 24);
	tn(b, FILL.soil, [x, y + h * 0.9, z], [[0, 0], [r * 0.94, 0]], 16);
	if (saucer) tn(b, s, [x, y, z], [[r * 0.9, 0], [r * 1.1, 0.012], [r * 1.12, 0.025]], 24);
}

/** A monstera (or any plant of long stalks with a broad leaf each): n leaves arching out of a pot. */
export function monstera(b: MeshBuilder, x: number, z: number, o: { n?: number; h?: number; pot?: Skin; seed?: number; y?: number; r?: number } = {}) {
	const n = o.n ?? 9, h = o.h ?? 0.9, r = o.r ?? 0.17, y0 = o.y ?? 0, rnd = rng(o.seed ?? 3);
	pot(b, o.pot ?? CERAMIC.terracotta, x, y0, z, r, r * 1.7);
	for (let k = 0; k < n; k++) {
		const a = k * 2.4 + rnd(), reach = (0.25 + 0.5 * rnd()) * h * 0.7, top = y0 + r * 1.5 + h * (0.45 + 0.55 * rnd());
		const tip: Vec3 = [x + Math.cos(a) * reach, top, z + Math.sin(a) * reach];
		tb(b, LEAF.deep, [[x + Math.cos(a) * 0.03, y0 + r * 1.5, z + Math.sin(a) * 0.03], [x + Math.cos(a) * reach * 0.35, y0 + r * 1.5 + (top - y0 - r * 1.5) * 0.65, z + Math.sin(a) * reach * 0.35], tip], [0.008, 0.006, 0.004], 6, false);
		leaf(b, LEAF.deep, tip, [Math.cos(a), -0.15, Math.sin(a)], h * (0.26 + 0.12 * rnd()), h * (0.22 + 0.08 * rnd()), 0.35);
	}
	block(b, x - r, x + r, z - r, z + r);
}

/** A rubber plant: a stem with glossy oval leaves up its length. */
export function rubberPlant(b: MeshBuilder, x: number, z: number, o: { h?: number; pot?: Skin; seed?: number } = {}) {
	const h = o.h ?? 1.4, rnd = rng(o.seed ?? 5), r = 0.16;
	pot(b, o.pot ?? CERAMIC.stone, x, 0, z, r, 0.3);
	const stem: Vec3[] = Array.from({ length: 7 }, (_, i) => [x + 0.03 * Math.sin(i * 1.3), 0.26 + ((h - 0.26) * i) / 6, z + 0.03 * Math.cos(i * 1.7)]);
	tb(b, WOOD.grey, stem, stem.map((_, i) => 0.014 - i * 0.0012), 8);
	for (let k = 0; k < 15; k++) {
		const t = 0.25 + (0.75 * k) / 14, a = k * 2.2 + rnd() * 0.5, i = Math.min(5, Math.floor(t * 6)), f = t * 6 - i;
		const at = v3.lerp(stem[i], stem[i + 1], f);
		leaf(b, LEAF.deep, at, [Math.cos(a), 0.55, Math.sin(a)], 0.2 + 0.06 * rnd(), 0.1 + 0.02 * rnd(), 0.5);
	}
	block(b, x - r, x + r, z - r, z + r);
}

/** A snake plant: stiff banded blades standing in a pot. */
export function snakePlant(b: MeshBuilder, x: number, y: number, z: number, o: { h?: number; pot?: Skin; seed?: number; n?: number } = {}) {
	const h = o.h ?? 0.6, rnd = rng(o.seed ?? 7), r = 0.11;
	pot(b, o.pot ?? CERAMIC.white, x, y, z, r, 0.2);
	for (let k = 0; k < (o.n ?? 9); k++) {
		const a = k * 2.4, d = 0.02 + 0.05 * rnd();
		leaf(b, LEAF.snake, [x + Math.cos(a) * d, y + 0.17, z + Math.sin(a) * d], [Math.cos(a) * 0.12, 1, Math.sin(a) * 0.12], h * (0.55 + 0.45 * rnd()), 0.055, -0.02, 2);
	}
}

/** A pothos: vines trailing from a pot over the edge of whatever it stands on, a leaf every few centimetres. */
export function pothos(b: MeshBuilder, x: number, y: number, z: number, o: { vines?: number; len?: number; seed?: number; pot?: Skin } = {}) {
	const rnd = rng(o.seed ?? 11), r = 0.085;
	pot(b, o.pot ?? CERAMIC.white, x, y, z, r, 0.14);
	for (let k = 0; k < 12; k++) leaf(b, LEAF.splashed, [x, y + 0.13, z], [Math.cos(k * 2.4), 0.5 + 0.5 * rnd(), Math.sin(k * 2.4)], 0.09 + 0.04 * rnd(), 0.065, 0.6);
	for (let k = 0; k < (o.vines ?? 4); k++) {
		const a = 0.4 + (k / Math.max(1, (o.vines ?? 4) - 1)) * 2.3 + rnd() * 0.3, len = (o.len ?? 0.7) * (0.5 + 0.5 * rnd());
		const path: Vec3[] = Array.from({ length: 8 }, (_, i) => {
			const t = i / 7, out = 0.1 * Math.min(1, t * 4) + 0.02 * Math.sin(t * 9 + k);
			return [x + Math.cos(a) * (r + out), y + 0.14 - Math.max(0, t - 0.12) * len + 0.03 * Math.sin(Math.min(1, t * 8) * Math.PI), z + Math.sin(a) * (r + out)] as Vec3;
		});
		tb(b, LEAF.splashed, path, 0.0035, 5, false);
		for (let i = 1; i < 8; i++) leaf(b, LEAF.splashed, path[i], [Math.cos(a + (i % 2 ? 1.2 : -1.2)), -0.5, Math.sin(a + (i % 2 ? 1.2 : -1.2))], 0.08 + 0.03 * rnd(), 0.06, 0.4);
	}
}

/** A bonsai: a shallow glazed tray, moss, a leaning trunk and pads of needles. */
export function bonsai(b: MeshBuilder, x: number, y: number, z: number, s = 1) {
	rb(b, CERAMIC.tenmoku, [x, y + 0.03 * s, z], 0.16 * s, 0.03 * s, 0.11 * s, 0.012);
	rb(b, LEAF.moss, [x, y + 0.055 * s, z], 0.145 * s, 0.012 * s, 0.095 * s, 0.01);
	const trunk: Vec3[] = [[x - 0.04 * s, y + 0.05 * s, z], [x - 0.01 * s, y + 0.14 * s, z + 0.02 * s], [x + 0.06 * s, y + 0.2 * s, z - 0.01 * s], [x + 0.03 * s, y + 0.3 * s, z + 0.01 * s], [x + 0.08 * s, y + 0.36 * s, z]];
	tb(b, WOOD.grey, trunk, [0.03 * s, 0.022 * s, 0.017 * s, 0.012 * s, 0.006 * s], 8);
	tb(b, WOOD.grey, [trunk[1], [x - 0.12 * s, y + 0.2 * s, z + 0.05 * s]], [0.012 * s, 0.005 * s], 6);
	tb(b, WOOD.grey, [trunk[2], [x + 0.17 * s, y + 0.24 * s, z - 0.05 * s]], [0.01 * s, 0.004 * s], 6);
	for (const [dx, dy, dz, r] of [[-0.13, 0.22, 0.05, 0.085], [0.18, 0.26, -0.05, 0.08], [0.07, 0.39, 0, 0.1], [-0.02, 0.33, 0.03, 0.07]]) ball(b, LEAF.pine, [x + dx * s, y + dy * s, z + dz * s], r * s, r * 0.5 * s, r * 0.85 * s);
}

/** A vase with a few branches in it: leaves, and blossom at the tips. */
export function vase(b: MeshBuilder, x: number, y: number, z: number, o: { skin?: Skin; h?: number; blossom?: Skin; seed?: number } = {}) {
	const h = o.h ?? 0.24, rnd = rng(o.seed ?? 2);
	tn(b, o.skin ?? CERAMIC.celadon, [x, y, z], [...smooth([[0.035, 0], [0.058, 0.025], [0.07, h * 0.42], [0.034, h * 0.82], [0.03, h * 0.93], [0.036, h]], 5), [0.028, h], [0.024, h * 0.86]], 32);
	for (let k = 0; k < 3; k++) {
		const a = k * 2.2 + rnd(), top: Vec3 = [x + Math.cos(a) * 0.14, y + h + 0.22 + 0.2 * rnd(), z + Math.sin(a) * 0.14];
		const mid: Vec3 = [x + Math.cos(a) * 0.04, y + h + 0.12, z + Math.sin(a) * 0.04];
		tb(b, WOOD.grey, [[x, y + h * 0.5, z], mid, top], [0.004, 0.0035, 0.002], 5, false);
		for (let i = 0; i < 4; i++) leaf(b, LEAF.deep, v3.lerp(mid, top, i / 4), [Math.cos(a + i * 1.9), 0.4, Math.sin(a + i * 1.9)], 0.07, 0.035, 0.3);
		if (o.blossom) for (let i = 0; i < 5; i++) leaf(b, o.blossom, top, [Math.cos(i * 1.257), 0.5, Math.sin(i * 1.257)], 0.035, 0.03, 0.5);
	}
}

// -- crockery and what is on a table ----------------------------------------------------------------------------------------------

/** A mug with its handle, something in it. */
export function mug(b: MeshBuilder, x: number, y: number, z: number, s: Skin = CERAMIC.white, fill: Skin | null = FILL.coffee, yaw = 0) {
	tn(b, s, [x, y, z], [[0.03, 0], [0.038, 0.004], [0.04, 0.09], [0.036, 0.09], [0.034, 0.012], [0, 0.01]], 26);
	if (fill) tn(b, fill, [x, y + 0.075, z], [[0, 0], [0.035, 0]], 12);
	put(b, x, y, z, yaw, () => tb(b, s, [[0.039, 0.07, 0], [0.062, 0.066, 0], [0.066, 0.045, 0], [0.058, 0.024, 0], [0.039, 0.02, 0]], 0.0055, 6, false));
}
/** A handleless teacup (yunomi) or a rice bowl: `r` its mouth, `h` its height. */
export function bowl(b: MeshBuilder, x: number, y: number, z: number, r: number, h: number, s: Skin = CERAMIC.white, fill: Skin | null = null) {
	tn(b, s, [x, y, z], [[r * 0.45, 0], [r * 0.5, h * 0.08], [r * 0.85, h * 0.6], [r, h], [r * 0.94, h], [r * 0.8, h * 0.62], [r * 0.4, h * 0.14], [0, h * 0.12]], 30);
	if (fill) tn(b, fill, [x, y + h * 0.82, z], [[0, 0], [r * 0.9, 0]], 14);
}
export function plate(b: MeshBuilder, x: number, y: number, z: number, r: number, s: Skin = CERAMIC.white) {
	tn(b, s, [x, y, z], [[r * 0.55, 0], [r * 0.6, 0.004], [r * 0.85, 0.008], [r * 0.99, 0.016], [r, 0.02], [r * 0.97, 0.021], [r * 0.82, 0.013], [r * 0.6, 0.009], [0, 0.008]], 44);
}
/** A bottle: body radius r, height h, a neck and a cap. */
export function bottle(b: MeshBuilder, x: number, y: number, z: number, r: number, h: number, s: Skin = CERAMIC.glass, cap: Skin = PLASTIC.white, label: Skin | null = null) {
	tn(b, s, [x, y, z], [[r * 0.9, 0], [r, 0.006], [r, h * 0.62], [r * 0.38, h * 0.82], [r * 0.36, h * 0.95]], 14);
	tn(b, cap, [x, y + h * 0.93, z], [[r * 0.42, 0], [r * 0.42, h * 0.07], [0, h * 0.07]], 10);
	if (label) tn(b, label, [x, y + h * 0.2, z], [[r * 1.01, 0], [r * 1.01, h * 0.3]], 14);
}
export function can(b: MeshBuilder, x: number, y: number, z: number, s: Skin = PLASTIC.blue, r = 0.033, h = 0.12) {
	tn(b, s, [x, y, z], [[r * 0.85, 0], [r, 0.008], [r, h - 0.01], [r * 0.85, h]], 14);
	tn(b, METAL.alu, [x, y + h, z], [[0, -0.003], [r * 0.8, -0.003], [r * 0.85, 0]], 12);
}
/** A side-handled teapot (kyusu). */
export function teapot(b: MeshBuilder, x: number, y: number, z: number, s: Skin = CERAMIC.tenmoku, yaw = 0) {
	tn(b, s, [x, y, z], [[0.035, 0], [0.065, 0.02], [0.07, 0.05], [0.045, 0.085], [0.04, 0.088]], 20);
	tn(b, s, [x, y + 0.086, z], [[0.042, 0], [0.03, 0.012], [0.008, 0.016], [0.012, 0.03], [0, 0.032]], 16);
	put(b, x, y, z, yaw, () => {
		tb(b, s, [[0.06, 0.05, 0], [0.095, 0.075, 0], [0.105, 0.085, 0]], [0.013, 0.009, 0.007], 8);
		tb(b, s, [[0, 0.055, 0.065], [0, 0.07, 0.15]], [0.011, 0.014], 8);
	});
}
/** A pair of chopsticks lying along x. */
export function chopsticks(b: MeshBuilder, x: number, y: number, z: number, s: Skin = WOOD.ebony, yaw = 0) {
	put(b, x, y, z, yaw, () => { for (const dz of [-0.006, 0.007]) rod(b, s, [-0.11, 0.004, dz], [0.11, 0.004, dz * 0.4], 0.003, 5); });
}
/** A tray with a raised rim. */
export function tray(b: MeshBuilder, x: number, y: number, z: number, hw: number, hd: number, s: Skin = CERAMIC.blackLacquer) {
	rb(b, s, [x, y + 0.004, z], hw, 0.004, hd, 0.003);
	for (const k of [-1, 1]) { rb(b, s, [x + k * hw, y + 0.012, z], 0.004, 0.012, hd, 0.003); rb(b, s, [x, y + 0.012, z + k * hd], hw, 0.012, 0.004, 0.003); }
}
/** A basket of fruit: a woven bowl heaped with mandarins (or apples). */
export function fruitBowl(b: MeshBuilder, x: number, y: number, z: number, fruit: Skin = LEAF.mandarin, s: Skin = WICKER.natural, n = 6) {
	tn(b, s, [x, y, z], [[0.07, 0], [0.11, 0.03], [0.13, 0.07], [0.12, 0.07], [0.1, 0.035], [0, 0.02]], 20);
	for (let k = 0; k < n; k++) {
		const a = k * 2.4, r = k < 4 ? 0.058 : 0.02, yy = y + (k < 4 ? 0.06 : 0.11);
		ball(b, fruit, [x + Math.cos(a) * r, yy, z + Math.sin(a) * r], 0.034, 0.03, 0.034);
		ball(b, LEAF.deep, [x + Math.cos(a) * r, yy + 0.029, z + Math.sin(a) * r], 0.005, 0.003, 0.005, 1);
	}
}

/**
 * Books standing in a row along x from 0 to `len` on y = 0, their spines towards +z at z = `d`: of different heights
 * and thicknesses, with gaps, a few leaning, now and then a pile lying flat. Each is covers, spine and block of pages.
 */
export function books(b: MeshBuilder, len: number, o: { h?: number; d?: number; seed?: number; fill?: number } = {}) {
	const rnd = rng(o.seed ?? 1), H = o.h ?? 0.24, D = o.d ?? 0.17, fill = o.fill ?? 0.9;
	let x = 0.004;
	while (x < len - 0.045) {
		if (rnd() > fill) { x += 0.03 + 0.12 * rnd(); continue; }
		if (rnd() < 0.06 && x < len - 0.26) {
			let y = 0;
			for (let k = 0, n = 2 + Math.floor(rnd() * 4); k < n; k++) {
				const t = 0.008 + 0.012 * rnd(), w = 0.1 + 0.03 * rnd();
				within(b, [translation(x + 0.11 + 0.01 * (rnd() - 0.5), y, D - 0.005), rotation('z', Math.PI / 2), rotation('x', -Math.PI / 2)], () => book(b, t, w * 2, D * 0.95, Math.floor(rnd() * 70)));
				y += 2 * t + 0.001;
			}
			x += 0.24;
			continue;
		}
		const t = 0.006 + 0.012 * rnd() + (rnd() < 0.15 ? 0.012 : 0), h = H * (0.7 + 0.3 * rnd()), d = D * (0.78 + 0.22 * rnd());
		const tilt = rnd() < 0.07 && x > 0.1 ? 0.2 : 0;
		within(b, [translation(x + (tilt ? h * Math.sin(tilt) : 0), 0, D - d), rotation('z', tilt)], () => book(b, t, h, d, Math.floor(rnd() * 70)));
		x += 2 * t + 0.0015 + (tilt ? h * Math.sin(tilt) : 0);
	}
}
/** One book standing at the origin: 2t thick along x, h high, d deep, its spine at z = d. */
export function book(b: MeshBuilder, t: number, h: number, d: number, n: number) {
	const cover = bookSkin(n), c = 0.0013;
	bx(b, cover, [t, h / 2, d - c], t, h / 2, c);
	// (the spine's lettering: a card over it whose u runs down the spine, as a title is read)
	within(b, [translation(t, h / 2, d + 0.0004), rotation('z', -Math.PI / 2)], () => card(b, [ROOM.PAPER, cover[1] + 100], [0, 0, 0], h / 2, t));
	for (const x of [c, 2 * t - c]) bx(b, cover, [x, h / 2, d / 2], c, h / 2, d / 2);
	bx(b, [ROOM.PAPER, 8], [t, h / 2, d / 2 - 0.002], t - 2 * c, h / 2 - 0.004, d / 2 - 0.003);
}
/** A pile of magazines or papers lying flat, a little askew. */
export function pile(b: MeshBuilder, x: number, y: number, z: number, n: number, s: Skin = PAPER.magazine, hw = 0.105, hd = 0.148, seed = 1) {
	const rnd = rng(seed);
	for (let k = 0; k < n; k++) put(b, x + 0.01 * (rnd() - 0.5), y + k * 0.006, z + 0.01 * (rnd() - 0.5), (rnd() - 0.5) * 0.3, () => bx(b, k === n - 1 ? s : rnd() < 0.5 ? s : PAPER.page, [0, 0.003, 0], hw, 0.003, hd));
}

/** A laptop, open, facing +z. */
export function laptop(b: MeshBuilder, x: number, y: number, z: number, yaw = 0, shows = 0, s: Skin = METAL.alu) {
	put(b, x, y, z, yaw, () => {
		rb(b, s, [0, 0.007, 0], 0.155, 0.007, 0.108, 0.005);
		card(b, [ROOM.KEYS, 1], [0, 0.0145, -0.025], 0.14, 0.055, 'y', 1, true);
		bx(b, METAL.steel, [0, 0.0143, 0.07], 0.045, 0.0003, 0.028);
		lean(b, 0, 0.012, -0.105, 0, -0.32, () => {
			rb(b, s, [0, 0.105, -0.004], 0.155, 0.105, 0.004, 0.003);
			card(b, screen(shows), [0, 0.105, 0.0005], 0.146, 0.094);
		});
	});
}
/** A monitor on its stand, facing +z; `hw` half its width. */
export function monitor(b: MeshBuilder, x: number, y: number, z: number, yaw = 0, shows = 0, hw = 0.3) {
	put(b, x, y, z, yaw, () => {
		const hh = hw * 0.57;
		rb(b, PLASTIC.black, [0, 0.008, 0], 0.11, 0.008, 0.08, 0.004);
		rb(b, PLASTIC.black, [0, 0.1, -0.02], 0.02, 0.1, 0.012, 0.004);
		rb(b, PLASTIC.black, [0, 0.14 + hh, 0], hw, hh, 0.012, 0.006);
		card(b, screen(shows), [0, 0.14 + hh, 0.0125], hw - 0.008, hh - 0.008);
	});
}
export function keyboard(b: MeshBuilder, x: number, y: number, z: number, yaw = 0) {
	put(b, x, y, z, yaw, () => {
		rb(b, PLASTIC.dark, [0, 0.008, 0], 0.18, 0.008, 0.065, 0.004);
		card(b, [ROOM.KEYS, 1], [0, 0.0165, 0], 0.17, 0.056, 'y', 1, true);
		ball(b, PLASTIC.dark, [0.27, 0.012, 0.01], 0.03, 0.016, 0.05);
	});
}
/** A flat television on a foot, facing +z; `hw` half its width. */
export function television(b: MeshBuilder, x: number, y: number, z: number, yaw = 0, hw = 0.48, shows = 2) {
	put(b, x, y, z, yaw, () => {
		const hh = hw * 0.57;
		rb(b, PLASTIC.black, [0, 0.01, 0], hw * 0.45, 0.008, 0.1, 0.004);
		rb(b, PLASTIC.black, [0, 0.05, 0], 0.03, 0.045, 0.015, 0.004);
		rb(b, PLASTIC.black, [0, 0.09 + hh, 0], hw, hh, 0.016, 0.006);
		card(b, screen(shows), [0, 0.09 + hh, 0.0165], hw - 0.01, hh - 0.01);
		if (shows !== 4) glow(b, [0, 0.09 + hh, 0.5], [0.2, 0.28, 0.42], 2.0);
	});
}
/** A remote control or a telephone lying on a surface. */
export function handset(b: MeshBuilder, x: number, y: number, z: number, yaw = 0, phone = false) {
	put(b, x, y, z, yaw, () => {
		rb(b, PLASTIC.black, [0, 0.006, 0], phone ? 0.036 : 0.022, 0.006, phone ? 0.075 : 0.085, 0.004);
		if (phone) card(b, screen(4), [0, 0.0125, 0], 0.033, 0.07, 'y');
		else card(b, [ROOM.KEYS, 2], [0, 0.0125, 0.01], 0.018, 0.06, 'y', 1, true);
	});
}
/** A box of tissues with one pulled up. */
export function tissues(b: MeshBuilder, x: number, y: number, z: number, yaw = 0, s: Skin = PLASTIC.sky) {
	put(b, x, y, z, yaw, () => {
		rb(b, s, [0, 0.03, 0], 0.115, 0.03, 0.058, 0.005);
		for (let k = 0; k < 2; k++) leaf(b, PAPER.shade, [0, 0.058, 0], [k ? 0.4 : -0.3, 1, 0.2], 0.07, 0.09, 0.3);
	});
}
/** A cup of pens and brushes. */
export function penCup(b: MeshBuilder, x: number, y: number, z: number, s: Skin = CERAMIC.stone, n = 6, brushes = false) {
	tn(b, s, [x, y, z], [[0.03, 0], [0.036, 0.004], [0.036, 0.095], [0.032, 0.095], [0.031, 0.01], [0, 0.01]], 14);
	const tips = [PLASTIC.blue, PLASTIC.red, PLASTIC.black, PLASTIC.yellow, PLASTIC.green, PLASTIC.orange];
	for (let k = 0; k < n; k++) {
		const a = k * 2.4, top: Vec3 = [x + Math.cos(a) * 0.035, y + 0.15 + 0.03 * ((k * 7) % 3), z + Math.sin(a) * 0.035];
		rod(b, brushes ? WOOD.pine : tips[k % 6], [x + Math.cos(a) * 0.01, y + 0.012, z + Math.sin(a) * 0.01], top, 0.0035, 5);
		if (brushes) tn(b, tips[k % 6], top, [[0.004, 0], [0.006, 0.012], [0.001, 0.03]], 6);
	}
}

// -- what is left about ----------------------------------------------------------------------------------------------------------

/**
 * A shoe on the floor at (x, z), its toe towards `yaw`, built as a shoe is: a sole that follows the foot's outline
 * (narrow at the heel, widest at the ball, rounded at the toe) with a rim, and an upper lofted over it from heel to
 * toe. A sneaker has a padded collar round its opening, a tongue, laces crossed over the instep and tied in a bow, a
 * rubber toe bumper and a pull tab; a leather shoe a welt, a heel block, a strap and an apron seam; a slipper is open
 * at the back with a bound edge; a boot adds a shaft with its pull loops.
 */
export function shoe(b: MeshBuilder, x: number, y: number, z: number, yaw: number, s: Skin = CLOTH.white, kind: 'sneaker' | 'leather' | 'slipper' | 'boot' = 'sneaker') {
	put(b, x, y, z, yaw, () => {
		const L = 0.265, sole = kind === 'leather' ? PLASTIC.brown : kind === 'slipper' ? CLOTH.linen : kind === 'boot' ? PLASTIC.dark : PLASTIC.white;
		const hs = kind === 'sneaker' ? 0.024 : kind === 'boot' ? 0.022 : 0.011;
		// Half the foot's width at t (0 at the heel, 1 at the toe); where along the shoe t is; how high the upper stands.
		const half = (t: number) => (0.031 + 0.013 * Math.sin(Math.min(1, t / 0.72) * Math.PI * 0.5)) * Math.sqrt(Math.max(0, 1 - Math.pow(Math.max(0, 0.14 - t) / 0.14, 2))) * Math.sqrt(Math.max(0, 1 - Math.pow(Math.max(0, t - 0.7) / 0.3, 2.4)));
		const zOf = (t: number) => (t - 0.5) * L;
		const high = (t: number) => kind === 'slipper' ? 0.04 * Math.sin(Math.min(1, (t - 0.4) / 0.6 + 0.25) * Math.PI) ** 0.6 : 0.03 + 0.036 * (1 - Math.min(1, Math.max(0, (t - 0.42) / 0.58)) ** 1.6) + (kind === 'leather' ? -0.008 : 0);
		const outline = (a: number, k = 1): [number, number] => { const t = (1 - Math.cos(a)) / 2; return [half(t) * k * (a < Math.PI ? 1 : -1) * Math.min(1, Math.abs(Math.sin(a)) * 6 + 0.02), zOf(t) * (0.5 + 0.5 * k) + zOf(0.5) * 0]; };
		skinned(b, sole, (m) => surface(b, 32, 5, (u, v) => {
			const k = [0.55, 0.96, 1.05, 1.05, 0.97, 0][Math.round(v * 5)], yy = [0, 0, 0.004, hs - 0.004, hs, hs][Math.round(v * 5)], [px, pz] = outline(u * TAU, k);
			return [px, yy + (kind === 'sneaker' || kind === 'boot' ? 0 : 0), pz];
		}, m, { closeU: true, uv: (u, v) => [u * 0.6, v * 0.05] }));
		if (kind === 'leather') rb(b, PLASTIC.brown, [0, -0.0 + 0.009, zOf(0.13)], 0.03, 0.009, 0.036, 0.006);
		// The upper: from heel to toe, arched from one edge of the sole over to the other.
		const t0 = kind === 'slipper' ? 0.44 : 0.012;
		skinned(b, s, (m) => surface(b, 16, 12, (u, v) => {
			const t = t0 + (0.985 - t0) * u, w = half(t) * 0.97, a = Math.PI * v;
			return [-Math.cos(a) * w, hs - 0.002 + high(t) * Math.pow(Math.sin(a), 0.7) * (t > 0.94 ? Math.sqrt((0.99 - t) / 0.05) * 0.6 + 0.4 : 1), zOf(t)];
		}, m, { uv: (u, v) => [u * L, v * 0.12] }));
		const top = (t: number) => hs - 0.002 + high(t);
		if (kind === 'slipper') {
			// (the bound edge of the opening, the insole inside, a little bow)
			tb(b, CLOTH.offWhite, Array.from({ length: 9 }, (_, i) => { const a = (i / 8) * Math.PI; return [-Math.cos(a) * half(t0) * 0.97, hs - 0.002 + high(t0) * Math.pow(Math.sin(a), 0.7) + 0.001, zOf(t0)] as Vec3; }), 0.004, 8, false);
			skinned(b, CLOTH.cream, (m) => surface(b, 16, 2, (u, v) => { const [px, pz] = outline(u * TAU, 0.9 * (1 - v)); return [px, hs + 0.0015, pz]; }, m, { closeU: true }));
			return;
		}
		// The opening: a padded collar, and the dark of the inside within it.
		const oz = zOf(0.25), ox = 0.024, olen = 0.052, oy = top(0.25) - 0.004;
		tb(b, s, Array.from({ length: 17 }, (_, i) => { const a = (i / 16) * TAU; return [Math.cos(a) * ox, oy + 0.006 - 0.008 * Math.sin(a) * (Math.sin(a) > 0 ? 1 : 0.2), oz + Math.sin(a) * olen] as Vec3; }), 0.006, 10, false);
		skinned(b, PLASTIC.black, (m) => surface(b, 16, 2, (u, v) => { const a = u * TAU; return [Math.cos(a) * ox * (1 - v), oy + 0.004 - 0.012 * v, oz + Math.sin(a) * olen * (1 - v)]; }, m, { closeU: true }));
		rb(b, s, [0, top(0.03) * 0.8, zOf(0.0) + 0.006], 0.008, 0.016, 0.003, 0.002);   // the pull tab
		if (kind === 'boot') {
			tn(b, s, [0, oy - 0.012, oz], [[0.036, 0], [0.041, 0.03], [0.044, 0.2], [0.046, 0.215], [0.04, 0.215], [0.037, 0.2]], 24, { sz: 1.3 });
			tn(b, PLASTIC.dark, [0, oy + 0.19, oz], [[0, 0], [0.037, 0.004]], 24, { sz: 1.3 });
			for (const k of [-1, 1]) tb(b, CLOTH.charcoal, [[k * 0.042, oy + 0.17, oz - 0.012], [k * 0.05, oy + 0.215, oz], [k * 0.042, oy + 0.17, oz + 0.012]], 0.003, 5, false);
			tb(b, PLASTIC.dark, Array.from({ length: 9 }, (_, i) => { const a = Math.PI * 0.62 + (i / 8) * Math.PI * 0.76; const [px, pz] = outline(a, 1.02); return [px, hs + 0.004, pz] as Vec3; }), 0.005, 8, false);
			return;
		}
		if (kind === 'leather') {
			// (a strap over the instep with its buckle, the apron's seam round the toe, the welt's stitching as a fine cord)
			tb(b, s, Array.from({ length: 7 }, (_, i) => { const a = (i / 6) * Math.PI, t = 0.5; return [-Math.cos(a) * half(t) * 0.99, hs + high(t) * Math.pow(Math.sin(a), 0.7) + 0.001, zOf(t)] as Vec3; }), [0.004, 0.006, 0.007, 0.007, 0.007, 0.006, 0.004], 8, false);
			rb(b, METAL.brass, [half(0.5) * 0.7, hs + high(0.5) * 0.75, zOf(0.5)], 0.004, 0.007, 0.008, 0.002);
			tb(b, PLASTIC.brown, Array.from({ length: 11 }, (_, i) => { const a = Math.PI * 0.72 + (i / 10) * Math.PI * 0.56; const [px, pz] = outline(a, 0.72); return [px, hs + high(0.8) * 0.8, pz] as Vec3; }), 0.0018, 5, false);
			return;
		}
		// A sneaker: the tongue, five laces crossed over the instep, the bow, the toe bumper, a stripe on each side.
		lean(b, 0, top(0.4) - 0.002, zOf(0.4), 0, -0.5, () => soft(b, s, [0, 0, 0], 0.02, 0.005, 0.03, 4, 0.3, 4));
		for (let k = 0; k < 5; k++) {
			const t = 0.46 + k * 0.05, yy = top(t) + 0.0015, w = 0.016 - k * 0.001;
			rod(b, CLOTH.offWhite, [-w, yy - 0.003, zOf(t)], [w, yy - 0.003, zOf(t + 0.05)], 0.0016, 5);
			rod(b, CLOTH.offWhite, [w, yy - 0.003, zOf(t)], [-w, yy - 0.003, zOf(t + 0.05)], 0.0016, 5);
			for (const e of [-1, 1]) tn(b, METAL.steel, [e * w, yy - 0.004, zOf(t)], [[0.003, 0], [0.003, 0.0015], [0.0012, 0.0015]], 12);
		}
		for (const e of [-1, 1]) tb(b, CLOTH.offWhite, [[0, top(0.45) + 0.002, zOf(0.45)], [e * 0.022, top(0.45) + 0.008, zOf(0.43)], [e * 0.03, top(0.45) - 0.006, zOf(0.47)], [e * 0.004, top(0.45) + 0.001, zOf(0.46)]], 0.0016, 5, false);
		tb(b, PLASTIC.white, Array.from({ length: 11 }, (_, i) => { const a = Math.PI * 0.74 + (i / 10) * Math.PI * 0.52; const [px, pz] = outline(a, 1.0); return [px, hs + 0.008, pz] as Vec3; }), [0.004, 0.006, 0.008, 0.009, 0.01, 0.01, 0.01, 0.009, 0.008, 0.006, 0.004], 8, false);
		for (const e of [-1, 1]) lean(b, e * half(0.45) * 0.93, hs + 0.012, zOf(0.42), 0, 0, () => rb(b, sole === s ? PLASTIC.grey : CLOTH.grey, [0, 0.008, 0], 0.0012, 0.012, 0.03, 0.001), e * 0.35);
	});
}
export function shoes(b: MeshBuilder, x: number, y: number, z: number, yaw: number, s: Skin = CLOTH.white, kind: 'sneaker' | 'leather' | 'slipper' | 'boot' = 'sneaker', askew = 0.1) {
	put(b, x, y, z, yaw, () => { shoe(b, -0.055, 0, 0, askew, s, kind); shoe(b, 0.055, 0, 0.012, -askew * 0.5, s, kind); });
}

/** A cardboard box, taped shut or with its flaps open. */
export function carton(b: MeshBuilder, x: number, y: number, z: number, yaw: number, hw: number, hh: number, hd: number, open = false) {
	put(b, x, y, z, yaw, () => {
		rb(b, PAPER.card, [0, hh, 0], hw, hh, hd, 0.004);
		// (packing tape along the seam of its flaps and down both ends; a shipping label)
		if (!open) rb(b, PLASTIC.beige, [0, 2 * hh + 0.0006, 0], hw + 0.0008, 0.0008, 0.025, 0.0004);
		for (const e of [-1, 1]) rb(b, PLASTIC.beige, [e * (hw + 0.0006), 2 * hh - 0.035, 0], 0.0008, 0.04, 0.025, 0.0004);
		card(b, PAPER.page, [hw * 0.35, hh * 1.2, hd + 0.0006], Math.min(0.05, hw * 0.45), Math.min(0.035, hh * 0.4));
		if (open) {
			for (const s of [-1, 1]) {
				lean(b, s * hw, 2 * hh, 0, 0, 0, () => rb(b, PAPER.card, [s * hw * 0.5, 0, 0], hw * 0.5, 0.002, hd, 0.001), s * 1.9);
				lean(b, 0, 2 * hh, s * hd, 0, -s * 2.2, () => rb(b, PAPER.card, [0, 0, s * hd * 0.5], hw, 0.002, hd * 0.5, 0.001));
			}
			bx(b, PLASTIC.black, [0, 2 * hh + 0.001, 0], hw - 0.006, 0.0005, hd - 0.006);
		}
	});
}
/** A hard suitcase lying flat: a ribbed shell in two halves with the zip between them, a handle, four wheels. */
export function suitcase(b: MeshBuilder, x: number, y: number, z: number, yaw: number, s: Skin, hw: number, hh: number, hd: number) {
	put(b, x, y, z, yaw, () => {
		for (const k of [0, 1]) rb(b, s, [0, hh * (0.5 + k) + (k ? 0.002 : 0), 0], hw, hh / 2 - 0.001, hd, 0.028);
		rb(b, PLASTIC.black, [0, hh, 0], hw + 0.001, 0.003, hd + 0.001, 0.002);
		for (const k of [-2, -1, 0, 1, 2]) rb(b, s, [k * hw * 0.32, 2 * hh + 0.002, 0], hw * 0.05, 0.004, hd * 0.82, 0.003);
		tb(b, PLASTIC.black, [[-0.07, hh, hd + 0.004], [-0.06, hh, hd + 0.03], [0.06, hh, hd + 0.03], [0.07, hh, hd + 0.004]], 0.007, 12);
		for (const e of [-1, 1]) for (const k of [0.4, 1.6]) within(b, [translation(e * (hw - 0.03), hh * k, -hd - 0.012), rotation('z', Math.PI / 2)], () => tn(b, PLASTIC.black, [0, -0.008, 0], [[0, 0], [0.018, 0], [0.02, 0.004], [0.02, 0.012], [0.018, 0.016], [0, 0.016]], 16));
	});
}

/** A backpack leaning against something. */
export function backpack(b: MeshBuilder, x: number, y: number, z: number, yaw: number, s: Skin = CLOTH.navy) {
	lean(b, x, y, z, yaw, -0.12, () => {
		soft(b, s, [0, 0.23, 0.02], 0.16, 0.09, 0.23, 6, 0.6);
		rb(b, s, [0, 0.22, 0.0], 0.15, 0.2, 0.07, 0.06);
		soft(b, s, [0, 0.15, 0.08], 0.11, 0.035, 0.1, 6, 0.1);
		for (const k of [-1, 1]) tb(b, CLOTH.charcoal, [[k * 0.09, 0.4, -0.06], [k * 0.1, 0.25, -0.1], [k * 0.1, 0.06, -0.07]], 0.015, 6);
		tb(b, CLOTH.charcoal, [[-0.03, 0.42, -0.02], [0, 0.46, -0.02], [0.03, 0.42, -0.02]], 0.007, 5);
	});
}
/** A waste-paper bin with crumpled paper in it. */
export function bin(b: MeshBuilder, x: number, z: number, s: Skin = PLASTIC.grey, r = 0.12, h = 0.28) {
	tn(b, s, [x, 0, z], [[r * 0.8, 0], [r, h], [r * 0.95, h], [r * 0.76, 0.01], [0, 0.01]], 18);
	for (let k = 0; k < 4; k++) ball(b, [ROOM.PAPER, 8], [x + Math.cos(k * 2) * r * 0.4, h * 0.55 + 0.03 * k, z + Math.sin(k * 2) * r * 0.4], 0.04, 0.035, 0.04, 1);
}
/** A folded pile of cloth (towels, clothes): n layers. */
export function folded(b: MeshBuilder, x: number, y: number, z: number, yaw: number, layers: Skin[], hw = 0.16, hd = 0.12) {
	put(b, x, y, z, yaw, () => layers.forEach((s, k) => soft(b, s, [0.005 * Math.sin(k * 2.3), 0.02 + k * 0.036, 0.005 * Math.cos(k * 1.7)], hw, 0.02, hd, 10, 0.9, 5)));
}
/** A slim standing electric fan. */
export function fan(b: MeshBuilder, x: number, z: number, yaw = 0) {
	put(b, x, 0, z, yaw, () => {
		tn(b, PLASTIC.white, [0, 0, 0], [[0.17, 0], [0.17, 0.02], [0.04, 0.04], [0.018, 0.05]], 24);
		rod(b, PLASTIC.white, [0, 0.04, 0], [0, 0.8, 0], 0.014, 10);
		rb(b, PLASTIC.white, [0, 0.82, -0.03], 0.045, 0.05, 0.06, 0.02);
		within(b, [translation(0, 0.84, 0.06), rotation('x', Math.PI / 2)], () => {
			for (const [r, y] of [[0.17, 0.0], [0.17, 0.07]]) tn(b, METAL.chrome, [0, y, 0], [[r, -0.003], [r + 0.004, 0], [r, 0.003]], 28);
			for (let k = 0; k < 20; k++) for (const y of [0, 0.07]) rod(b, METAL.chrome, [Math.cos(k * 0.314) * 0.03, y + (y ? 0.012 : -0.012), Math.sin(k * 0.314) * 0.03], [Math.cos(k * 0.314) * 0.17, y, Math.sin(k * 0.314) * 0.17], 0.0012, 4);
			tn(b, PLASTIC.white, [0, 0.025, 0], [[0.035, 0], [0.035, 0.03], [0, 0.035]], 14);
			for (let k = 0; k < 4; k++) leaf(b, [ROOM.PLASTIC, 12], [Math.cos(k * 1.571) * 0.03, 0.04, Math.sin(k * 1.571) * 0.03], [Math.cos(k * 1.571 + 0.4), 0.08, Math.sin(k * 1.571 + 0.4)], 0.125, 0.1, 0);
		});
		block(b, -0.17, 0.17, -0.17, 0.17);
	});
}

// -- walls and floors ---------------------------------------------------------------------------------------------------------

/**
 * A partition in the plane x = `at` (axis 'x') or z = `at` ('z'), from a0 to a1 along the other axis and from the floor
 * to `h`: two leaves of board, each with the skin of the room it faces (`skins`: towards the lesser side, towards the
 * greater), cut out for the doorways [from, to], with a casing round each of them and a skirting board along both feet.
 */
export function partition(b: MeshBuilder, axis: 'x' | 'z', at: number, a0: number, a1: number, h: number, skins: readonly [Skin, Skin], doors: [number, number][] = [], o: { head?: number; casing?: Skin } = {}) {
	const head = o.head ?? 2.0, T = 0.05, casing = o.casing ?? WOOD.white;
	const piece = (s: Skin, off: number, c0: number, c1: number, y0: number, y1: number, ht: number, eased = false) => {
		if (c1 - c0 < 0.004) return;
		const m = (c0 + c1) / 2, hw = (c1 - c0) / 2, c: Vec3 = axis === 'x' ? [at + off, (y0 + y1) / 2, m] : [m, (y0 + y1) / 2, at + off];
		if (eased) rb(b, s, c, axis === 'x' ? ht : hw, (y1 - y0) / 2, axis === 'x' ? hw : ht, 0.004);
		else bx(b, s, c, axis === 'x' ? ht : hw, (y1 - y0) / 2, axis === 'x' ? hw : ht);
	};
	const sorted = [...doors].sort((p, q) => p[0] - q[0]);
	skins.forEach((s, side) => {
		const sign = side ? 1 : -1;
		let cur = a0;
		for (const [d0, d1] of [...sorted, [a1, a1]]) {
			piece(s, (sign * T) / 2, cur, d0, 0, h, T / 2);
			piece(casing, sign * (T + 0.005), cur + 0.001, d0 - 0.001, 0, 0.07, 0.005, true);
			if (d1 > d0) piece(s, (sign * T) / 2, d0, d1, head, h, T / 2);
			cur = d1;
		}
	});
	let cur = a0;
	for (const [d0, d1] of [...sorted, [a1, a1]]) {
		if (d0 - cur > 0.01) { if (axis === 'x') block(b, at - T, at + T, cur, d0); else block(b, cur, d0, at - T, at + T); }
		if (d1 > d0) {
			for (const e of [d0 + 0.008, d1 - 0.008]) piece(casing, 0, e - 0.012, e + 0.012, 0, head, T + 0.012, true);
			piece(casing, 0, d0, d1, head - 0.012, head + 0.03, T + 0.012, true);
		}
		cur = d1;
	}
}

/** A tatami mat over the rectangle (x0..x1, z0..z1): the rush runs along its length, a cloth border down each long edge. `n`: its tone. */
export function tatami(b: MeshBuilder, x0: number, x1: number, z0: number, z1: number, n = 0, y = 0.02, heri: Skin = CLOTH.heriBlack) {
	const along = x1 - x0 >= z1 - z0, xc = (x0 + x1) / 2, zc = (z0 + z1) / 2;
	rb(b, [ROOM.TATAMI, n], [xc, y / 2, zc], (x1 - x0) / 2 - 0.001, y / 2, (z1 - z0) / 2 - 0.001, 0.004);
	floorIs(b, 'tatami', x0, x1, z0, z1);
	for (const k of [0, 1]) {
		if (along) bx(b, heri, [xc, y + 0.0006, k ? z1 - 0.017 : z0 + 0.017], (x1 - x0) / 2 - 0.002, 0.0006, 0.015);
		else bx(b, heri, [k ? x1 - 0.017 : x0 + 0.017, y + 0.0006, zc], 0.015, 0.0006, (z1 - z0) / 2 - 0.002);
	}
}

/** A rug `w` by `d` centred on (x, z): its pattern runs 0..1 over it. */
export function rug(b: MeshBuilder, s: Skin, x: number, z: number, w: number, d: number, yaw = 0, y = 0) {
	put(b, x, y, z, yaw, () => {
		bx(b, CLOTH.linen, [0, 0.004, 0], w / 2, 0.004, d / 2, 'y+y-');
		card(b, s, [0, 0.008, 0], w / 2, d / 2, 'y');
		floorIs(b, s[1] === 9 ? 'rubber' : 'carpet', -w / 2, w / 2, -d / 2, d / 2);
	});
}

/** A hanging scroll on the wall behind z = 0: an ink painting mounted on cloth between two rods. */
export function scroll(b: MeshBuilder, x: number, top: number, picture = 1, w = 0.42, len = 1.25) {
	bx(b, CLOTH.linen, [x, top - len / 2, 0.004], w / 2, len / 2, 0.001);
	card(b, art(picture), [x, top - len * 0.47, 0.0055], w / 2 - 0.045, len * 0.3);
	for (const y of [top, top - len]) rod(b, WOOD.ebony, [x - w / 2 - 0.02, y, 0.008], [x + w / 2 + 0.02, y, 0.008], y === top ? 0.006 : 0.011, 8);
	tb(b, CLOTH.offWhite, [[x - w / 4, top, 0.008], [x, top + 0.09, 0.004], [x + w / 4, top, 0.008]], 0.0015, 4, false);
}
