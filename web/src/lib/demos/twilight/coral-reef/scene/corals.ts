// The reef's inhabitants that stay put: eleven kinds of colony and a forest of kelp, each grown by a small procedure, in a few variants, and
// planted by the hundred where their kind lives (table corals and staghorn thickets on the tops, sea fans and sponges on
// the flanks, boulders and sea whips where the reef meets the sand).

import { add, basis, clamp, cross, mix, normalize, scale, smoothstep, type Vec3 } from '../math';
import { fbm3, perlin2, rng } from './noise';
import { MeshBuilder, type Mesh } from './mesh';
import { height, normalAt, reef, EXTENT } from './terrain';
import { divePath } from './camera';
import { buildStructures, type Extra } from './structures';
import { buildDrifters } from './drifters';

/** What reef.frag shades a surface as. */
export const Material = {
	Seabed: 0, Rock: 1, Branching: 2, Brain: 3, Table: 4, Fan: 5, Anemone: 6, Sponge: 7, Whip: 8, Vase: 9, Finger: 10, Kelp: 11, Clam: 12
} as const;

type Random = () => number;
const TAU = Math.PI * 2;
const range = (r: Random, lo: number, hi: number): number => lo + (hi - lo) * r();

// -- the colonies -------------------------------------------------------------------------------------------------------
//
// Each generator takes `fine`: true for the mesh shown near the camera (round branches, many tentacles), false for the
// stand-in used beyond LOD_DISTANCE, where the water has blurred the difference away.

/** Staghorn coral (Acropora): trunks that fork again and again, reaching up and out for light. */
function staghorn(r: Random, fine: boolean): Mesh {
	const b = new MeshBuilder();
	const levels = fine ? 3 : 2;
	const grow = (start: Vec3, dir: Vec3, len: number, radius: number, level: number, g0: number): void => {
		const path: Vec3[] = [start];
		let d = dir, p = start;
		const steps = fine ? 4 : 2;
		for (let i = 0; i < steps; i++) {
			d = normalize(add(d, [range(r, -0.24, 0.24), 0.14, range(r, -0.24, 0.24)]));
			p = add(p, scale(d, len / steps));
			path.push(p);
		}
		const last = level === levels;
		const g1 = last ? 1 : g0 + (1 - g0) * 0.42;
		const knobs = r() * 20;
		b.tube(path, {
			sides: fine ? (level >= 2 ? 8 : 10) : 5,
			// Knobbly, tapering, and rounded off at a growing tip.
			radius: (t) => radius * (last ? Math.sqrt(Math.max(0.03, 1 - t * t * 0.92)) : 1 - 0.3 * t) * (1 + 0.07 * Math.sin(t * 9 + knobs)),
			v: [g0, g1],
			occlusion: [0.3 + 0.7 * g0, 0.3 + 0.7 * g1],
			cap: last
		});
		if (last) return;
		const [side, up] = basis(d);
		const children = 2 + (r() < 0.5 ? 1 : 0);
		const turn = r() * TAU;
		for (let k = 0; k < children; k++) {
			const a = turn + (k / children) * TAU + range(r, -0.4, 0.4);
			const spread = range(r, 0.45, 0.8);
			const cd = normalize(add(d, add(scale(side, Math.cos(a) * spread), scale(up, Math.sin(a) * spread))));
			grow(p, cd, len * range(r, 0.68, 0.82), radius * 0.7, level + 1, g1);
		}
	};
	const trunks = fine ? 7 : 5;
	for (let k = 0; k < trunks; k++) {
		const a = (k / trunks) * TAU + range(r, -0.3, 0.3);
		const out = range(r, 0.35, 0.9);
		grow([Math.cos(a) * 0.08, -0.05, Math.sin(a) * 0.08], normalize([Math.cos(a) * out, 1, Math.sin(a) * out]), range(r, 0.24, 0.34), 0.05, 0, 0);
	}
	return b.build();
}

/** A surface of revolution around +Y, displaced; `profile(t, angle)` gives (radius, y, growth, occlusion). */
function lathe(b: MeshBuilder, origin: Vec3, lean: Vec3, rings: number, segments: number, sway: number,
	profile: (t: number, a: number) => [number, number, number, number]): void {
	const first = b.count, firstIndex = b.indices.length;
	for (let j = 0; j <= rings; j++)
		for (let i = 0; i <= segments; i++) {
			const a = (i / segments) * TAU;
			const [radius, y, v, occlusion] = profile(j / rings, a);
			const p: Vec3 = [origin[0] + Math.cos(a) * radius + lean[0] * y, origin[1] + y, origin[2] + Math.sin(a) * radius + lean[2] * y];
			b.vertex(p, [0, 1, 0], i / segments, v, sway * v, occlusion);
		}
	for (let j = 0; j < rings; j++)
		for (let i = 0; i < segments; i++) {
			const a = first + j * (segments + 1) + i;
			b.quad(a, a + 1, a + segments + 2, a + segments + 1);
		}
	b.smoothNormals(first, firstIndex);
	// The seam: the first and last column are the same points and must share a normal.
	for (let j = 0; j <= rings; j++) {
		const a = (first + j * (segments + 1)) * 10 + 3, z = (first + j * (segments + 1) + segments) * 10 + 3;
		const n = normalize([b.data[a] + b.data[z], b.data[a + 1] + b.data[z + 1], b.data[a + 2] + b.data[z + 2]]);
		for (const o of [a, z]) { b.data[o] = n[0]; b.data[o + 1] = n[1]; b.data[o + 2] = n[2]; }
	}
}

/** Brain coral: a massive, lumpy dome; the meandering valleys are drawn by the shader. */
function brain(r: Random, fine: boolean): Mesh {
	const b = new MeshBuilder();
	const seed = Math.floor(r() * 1000), squash = range(r, 0.62, 0.85);
	lathe(b, [0, 0, 0], [0, 0, 0], fine ? 36 : 14, fine ? 60 : 22, 0, (t, a) => {
		const phi = t * 1.95;                                  // from the pole to a little below the equator
		const dir: Vec3 = [Math.sin(phi) * Math.cos(a), Math.cos(phi), Math.sin(phi) * Math.sin(a)];
		const bulge = 0.5 * (0.78 + 0.42 * fbm3(dir[0] * 1.5 + 5, dir[1] * 1.5, dir[2] * 1.5, 3, seed) + 0.1 * fbm3(dir[0] * 5, dir[1] * 5, dir[2] * 5, 2, seed + 7));
		return [Math.sin(phi) * bulge, Math.cos(phi) * bulge * squash, clamp(1 - t * 0.8, 0, 1), 0.35 + 0.65 * smoothstep(1, 0.3, t)];
	});
	return b.build();
}

/** A boulder of dead reef rock, worn and pitted. */
function boulder(r: Random, fine: boolean): Mesh {
	const b = new MeshBuilder();
	const seed = Math.floor(r() * 1000), squash = range(r, 0.5, 0.8), sx = range(r, 0.8, 1.3);
	lathe(b, [0, 0.12, 0], [0, 0, 0], fine ? 48 : 16, fine ? 72 : 24, 0, (t, a) => {
		const phi = 0.02 + t * 3.1;
		const dir: Vec3 = [Math.sin(phi) * Math.cos(a), Math.cos(phi), Math.sin(phi) * Math.sin(a)];
		// Lumps, then knobs and hollows on the lumps, then pits: nothing about a reef rock is round.
		const knobs = Math.abs(fbm3(dir[0] * 3.2, dir[1] * 3.2 + 3, dir[2] * 3.2, 3, seed + 3) - 0.5);
		const pits = Math.max(0, 0.55 - fbm3(dir[0] * 8 + 2, dir[1] * 8, dir[2] * 8, 2, seed + 5));
		const bulge = 0.5 * (0.5 + 0.75 * fbm3(dir[0] * 1.2 + 9, dir[1] * 1.2, dir[2] * 1.2, 4, seed) + 0.55 * knobs - 0.35 * pits);
		return [Math.sin(phi) * bulge * sx, Math.cos(phi) * bulge * squash, 0.5, 0.4 + 0.6 * smoothstep(0.75, 0.3, t)];
	});
	return b.build();
}

/** Table coral (Acropora hyacinthus): a wide plate on a stalk, sometimes with a second tier. */
function table(r: Random, fine: boolean): Mesh {
	const b = new MeshBuilder();
	const tiers = r() < 0.4 ? 2 : 1;
	let y = 0;
	for (let tier = 0; tier < tiers; tier++) {
		const size = tier === 0 ? 0.62 : range(r, 0.3, 0.42);
		const cx = tier === 0 ? 0 : range(r, -0.2, 0.2), cz = tier === 0 ? 0 : range(r, -0.2, 0.2);
		const stalk = range(r, 0.22, 0.34);
		b.tube([[cx, y - 0.06, cz], [cx + range(r, -0.03, 0.03), y + stalk * 0.5, cz], [cx, y + stalk, cz]], {
			sides: fine ? 10 : 5, radius: (t) => 0.09 * size / 0.62 * (1.5 - 1.1 * t + 1.6 * t * t), v: [0, 0.2], occlusion: [0.5, 0.3]
		});
		const seed = r() * 100, lobes = 3 + Math.floor(r() * 3);
		const rim = (a: number): number => size * (1 + 0.1 * Math.sin(lobes * a + seed) + 0.1 * perlin2(Math.cos(a) * 2 + seed, Math.sin(a) * 2, 3));
		const top = y + stalk;
		// Over the top from the centre to the rim, around the edge, and back along the underside to the stalk.
		lathe(b, [cx, top, cz], [0, 0, 0], fine ? 22 : 8, fine ? 52 : 16, 0, (t, a) => {
			const under = t > 0.5, s = under ? (1 - t) * 2 : t * 2;          // s: 0 at the centre, 1 at the rim
			const radius = rim(a) * Math.pow(s, under ? 0.8 : 1);
			const wave = 0.035 * perlin2(Math.cos(a) * radius * 5 + seed, Math.sin(a) * radius * 5, 5) + 0.012 * perlin2(Math.cos(a) * radius * 16, Math.sin(a) * radius * 16 + seed, 6);
			const lift = 0.09 * s * s + wave * s;
			return under
				? [Math.max(0.05, radius), lift - 0.03 * (1 - s * s * s), 0.15, 0.45 + 0.2 * s]
				: [radius, lift + 0.03 * (1 - s * s * s), 0.45 + 0.55 * s * s, 0.75 + 0.25 * s];
		});
		y = top + 0.04;
	}
	return b.build();
}

/** Sea fan (gorgonian): a lattice of fine branches in one plane, across the current. */
function fan(r: Random, fine: boolean): Mesh {
	const b = new MeshBuilder();
	const levels = fine ? 6 : 4;
	const grow = (start: Vec3, angle: number, len: number, radius: number, level: number): void => {
		const bend = range(r, -0.12, 0.12);
		const mid: Vec3 = [start[0] + Math.sin(angle) * len * 0.5, start[1] + Math.cos(angle) * len * 0.5, start[2] + range(r, -0.012, 0.012)];
		const end: Vec3 = [mid[0] + Math.sin(angle + bend) * len * 0.5, mid[1] + Math.cos(angle + bend) * len * 0.5, range(r, -0.02, 0.02)];
		const h = (p: Vec3): number => clamp(p[1] / 1.05, 0, 1);
		b.tube([start, mid, end], {
			sides: fine ? 4 : 3, radius: (t) => radius * (1 - 0.3 * t), v: [h(start), h(end)],
			sway: [h(start) * h(start), h(end) * h(end)], cap: level === levels
		});
		if (level === levels) return;
		const forks = level < 2 || r() < 0.8 ? 2 : 1;
		for (let k = 0; k < forks; k++) {
			const side = forks === 1 ? range(r, -0.3, 0.3) : (k === 0 ? -1 : 1) * range(r, 0.22, 0.5);
			// Branches turn back toward the vertical: a fan, not a ball.
			grow(end, (angle + bend) * 0.72 + side, len * range(r, 0.72, 0.88), radius * 0.76, level + 1);
		}
	};
	b.tube([[0, -0.08, 0], [0, 0.07, 0]], { sides: 6, radius: (t) => 0.035 - 0.012 * t, v: [0, 0.05] });
	for (const a of [-0.55, -0.12, 0.3, 0.7]) grow([0, 0.06, 0], a + range(r, -0.1, 0.1), range(r, 0.22, 0.28), fine ? 0.015 : 0.02, 0);
	return b.build();
}

/** Anemone: a foot and a crown of tentacles with swollen tips, all moving with the surge. */
function anemone(r: Random, fine: boolean): Mesh {
	const b = new MeshBuilder();
	const tentacles = fine ? 96 : 26, reach = range(r, 0.3, 0.5);
	lathe(b, [0, 0, 0], [0, 0, 0], fine ? 8 : 4, fine ? 24 : 10, 0, (t, a) => {
		const wob = 1 + 0.08 * Math.sin(a * 5);
		return [0.3 * wob * Math.sin(t * 1.5 + 0.05), 0.15 * Math.cos(t * 1.5) - 0.04, 0.1 * (1 - t), 0.5 + 0.2 * (1 - t)];
	});
	for (let k = 0; k < tentacles; k++) {
		// Sunflower spacing on the disc.
		const f = Math.sqrt((k + 0.5) / tentacles), a = k * 2.39996 + range(r, -0.2, 0.2);
		const root: Vec3 = [Math.cos(a) * f * 0.27, 0.1 + 0.05 * (1 - f * f), Math.sin(a) * f * 0.27];
		const out = 0.25 + f * 0.95, len = reach * range(r, 0.7, 1.15) * (0.75 + 0.25 * f);
		let d = normalize([Math.cos(a) * out, 1, Math.sin(a) * out]);
		const path: Vec3[] = [root];
		let p = root;
		const steps = fine ? 6 : 3;
		for (let i = 0; i < steps; i++) {
			d = normalize(add(d, [Math.cos(a) * 0.11 * f + range(r, -0.07, 0.07), -0.07 * f, Math.sin(a) * 0.11 * f + range(r, -0.07, 0.07)]));
			p = add(p, scale(d, len / steps));
			path.push(p);
		}
		const thick = range(r, 0.016, 0.022) * (fine ? 1 : 1.7);
		b.tube(path, {
			sides: fine ? 6 : 3, radius: (t) => thick * (1 - 0.45 * t + (t > 0.7 ? 1.6 * (t - 0.7) : 0)), v: [0.15, 1], sway: [0.02, 1],
			occlusion: [0.45, 1], cap: true
		});
	}
	return b.build();
}

/** Tube sponges: a cluster of open barrels. */
function sponge(r: Random, fine: boolean): Mesh {
	const b = new MeshBuilder();
	const tubes = 3 + Math.floor(r() * 4);
	for (let k = 0; k < tubes; k++) {
		const a = (k / tubes) * TAU + range(r, -0.5, 0.5), away = k === 0 ? 0 : range(r, 0.12, 0.26);
		const tall = range(r, 0.45, 1.0) * (k === 0 ? 1.1 : 0.8), wide = range(r, 0.085, 0.13);
		const lean: Vec3 = [Math.cos(a) * away * 0.9, 0, Math.sin(a) * away * 0.9];
		const seed = r() * 50;
		lathe(b, [Math.cos(a) * away, -0.05, Math.sin(a) * away], lean, fine ? 20 : 8, fine ? 22 : 8, 0.12, (t, an) => {
			const lumps = 1 + 0.1 * perlin2(Math.cos(an) * 1.3 + seed, t * 5 + Math.sin(an) * 1.3, 7);
			if (t <= 0.7) {                                            // the outside, from the foot to the lip
				const s = t / 0.7;
				return [wide * (0.75 + 0.5 * s) * lumps, s * tall, s, 0.55 + 0.45 * s];
			}
			const s = (t - 0.7) / 0.3;                                 // over the lip and down the inside, into the dark
			return [wide * (1.25 - 0.3 * Math.min(1, s * 3)) * lumps * (1 - 0.25 * s), tall * (1 - 0.8 * s * s), 1 - s * 0.5, 1 - 0.9 * Math.sqrt(s)];
		});
	}
	return b.build();
}

/** A giant barrel sponge: thick ribbed walls around a deep, dark hollow. */
function barrelSponge(r: Random, fine: boolean): Mesh {
	const b = new MeshBuilder();
	const ribs = 9 + Math.floor(r() * 6), seed = r() * 30, tall = range(r, 0.8, 1.1);
	lathe(b, [0, -0.05, 0], [0, 0, 0], fine ? 26 : 9, fine ? 44 : 14, 0, (t, a) => {
		const rib = 1 + 0.07 * Math.cos(ribs * a + seed) + 0.04 * perlin2(Math.cos(a) * 3 + seed, t * 6 + Math.sin(a) * 3, 12);
		if (t <= 0.62) {                                           // up the outside: narrow foot, wide shoulder
			const s = t / 0.62;
			return [(0.22 + 0.33 * Math.sin(s * 1.9)) * rib, s * tall, s, 0.5 + 0.5 * s];
		}
		const s = (t - 0.62) / 0.38;                               // over the thick lip and down into the hollow
		return [(0.535 - 0.14 * Math.min(1, s * 4) - 0.12 * s) * (1 + (rib - 1) * (1 - s)), tall * (1 + 0.03 * Math.sin(Math.min(1, s * 4) * Math.PI) - 0.85 * s * s), 1 - s * 0.6, 1 - 0.95 * Math.sqrt(s)];
	});
	return b.build();
}

/** Sea whips: a tuft of long thin stems. */
function whips(r: Random, fine: boolean): Mesh {
	const b = new MeshBuilder();
	const stems = fine ? 11 : 6, tall = range(r, 0.8, 1.3);
	for (let k = 0; k < stems; k++) {
		const a = r() * TAU, f = Math.sqrt(r()) * 0.16;
		const len = tall * range(r, 0.55, 1.1), lean = range(r, 0.05, 0.3);
		const path: Vec3[] = [];
		const steps = fine ? 8 : 4;
		for (let i = 0; i <= steps; i++) {
			const t = i / steps;
			path.push([Math.cos(a) * (f + lean * t * t * len), t * len - 0.05, Math.sin(a) * (f + lean * t * t * len)]);
		}
		b.tube(path, { sides: fine ? 5 : 3, radius: (t) => (fine ? 0.011 : 0.016) * (1 - 0.5 * t), v: [0, 1], sway: [0, 1], occlusion: [0.6, 1], cap: true });
	}
	return b.build();
}

/** Vase coral (Turbinaria, Montipora): a ruffled bowl; thin, so both sides show. */
function vase(r: Random, fine: boolean): Mesh {
	const b = new MeshBuilder();
	const ruffles = 4 + Math.floor(r() * 4), seed = r() * 40, open = range(r, 0.7, 1.15);
	lathe(b, [0, -0.05, 0], [0, 0, 0], fine ? 18 : 6, fine ? 56 : 18, 0, (t, a) => {
		const ruffle = 1 + t * t * (0.16 * Math.sin(ruffles * a + seed) + 0.1 * Math.sin((ruffles * 2 + 1) * a + seed * 2));
		const radius = (0.07 + 0.55 * Math.pow(t, 0.75) * open) * ruffle;
		const y = 0.5 * Math.pow(t, 1.5) + 0.05 * t * t * Math.sin(ruffles * a + seed + 1.3);
		return [radius, y, t, 0.5 + 0.5 * t];
	});
	return b.build();
}

/** Finger coral (Porites): a mound of stubby lobes. */
function finger(r: Random, fine: boolean): Mesh {
	const b = new MeshBuilder();
	const lobes = fine ? 22 + Math.floor(r() * 8) : 12;
	for (let k = 0; k < lobes; k++) {
		const f = Math.sqrt((k + 0.5) / lobes), a = k * 2.39996;
		const root: Vec3 = [Math.cos(a) * f * 0.3, -0.06, Math.sin(a) * f * 0.3];
		const len = range(r, 0.32, 0.55) * (1.15 - 0.6 * f * f);
		const d = normalize([Math.cos(a) * f * 0.6 + range(r, -0.15, 0.15), 1, Math.sin(a) * f * 0.6 + range(r, -0.15, 0.15)]);
		const thick = range(r, 0.065, 0.09) * (fine ? 1 : 1.3);
		const path: Vec3[] = [];
		const steps = fine ? 7 : 3;
		for (let i = 0; i <= steps; i++) path.push(add(root, scale(d, (len * i) / steps)));
		b.tube(path, {
			// A rounded end: the radius closes like a circle over the last fifth.
			sides: fine ? 10 : 5, radius: (t) => thick * (1.1 - 0.2 * t) * (t < 0.8 ? 1 : Math.sqrt(Math.max(0.04, 1 - ((t - 0.8) / 0.2) ** 2))),
			v: [0.1, 1], occlusion: [0.35, 1], cap: true
		});
	}
	return b.build();
}

/** Encrusting coral: a thin, lumpy sheet spreading over the rock, with a pale growing margin. */
function encrust(r: Random, fine: boolean): Mesh {
	const b = new MeshBuilder();
	const seed = r() * 100, lobes = 3 + Math.floor(r() * 4);
	lathe(b, [0, -0.02, 0], [0, 0, 0], fine ? 12 : 4, fine ? 36 : 12, 0, (t, a) => {
		const edge = 0.5 * (1 + 0.22 * Math.sin(lobes * a + seed) + 0.16 * perlin2(Math.cos(a) * 2.5 + seed, Math.sin(a) * 2.5, 9));
		const radius = edge * t;
		const lumps = 0.03 * perlin2(Math.cos(a) * radius * 9 + seed, Math.sin(a) * radius * 9, 8);
		return [radius, 0.07 * Math.sqrt(Math.max(0, 1 - t * t)) + lumps * (1 - t), 0.3 + 0.7 * t * t, 0.6 + 0.4 * (1 - t)];
	});
	return b.build();
}

/** Giant clam (Tridacna): two fluted valves agape, and between them the mantle, a thick ruffled lip of coloured flesh. */
function clam(r: Random, fine: boolean): Mesh {
	const b = new MeshBuilder();
	const folds = 5, seed = r() * 10;
	// Longer than wide, its lip scalloped where the two valves' flutes meet.
	const lip = (a: number): number => 0.5 * (1 + 0.32 * Math.cos(2 * a)) * (1 + 0.09 * Math.cos(folds * 2 * a + seed));
	lathe(b, [0, -0.06, 0], [0, 0, 0], fine ? 14 : 5, fine ? 48 : 16, 0, (t, a) => {
		const flute = 1 + 0.07 * t * Math.cos(folds * 2 * a + seed);
		return [lip(a) * Math.pow(t, 0.7) * flute, 0.34 * Math.pow(t, 1.6), 0.7 * t, 0.5 + 0.4 * t];
	});
	// The mantle: a fat, wavy roll of flesh lying along the lip, inside it, and a second, smaller one further in.
	for (const [inset, thick, rise] of [[0.86, 0.075, 0.33], [0.6, 0.06, 0.29]] as const) {
		const path: Vec3[] = [];
		const steps = fine ? 56 : 16;
		for (let i = 0; i <= steps; i++) {
			const a = (i / steps) * TAU;
			const wave = 0.035 * Math.sin(a * 11 + seed) + 0.02 * Math.sin(a * 23);
			path.push([Math.cos(a) * lip(a) * inset, rise + wave, Math.sin(a) * lip(a) * inset * 0.82]);
		}
		b.tube(path, { sides: fine ? 8 : 4, radius: (t) => thick * (1 + 0.25 * Math.sin(t * TAU * 9 + seed)), v: [1, 1], occlusion: [0.9, 0.9] });
	}
	return b.build();
}

/** A sea star, arms spread on the sand. */
function seaStar(r: Random, fine: boolean): Mesh {
	const b = new MeshBuilder();
	const turn = r() * TAU, plump = range(r, 0.22, 0.34);
	lathe(b, [0, 0, 0], [0, 0, 0], fine ? 10 : 4, fine ? 60 : 20, 0, (t, a) => {
		const arm = Math.pow(0.5 + 0.5 * Math.cos(5 * (a + turn)), 2.2);
		const radius = 0.5 * (plump + (1 - plump) * arm) * Math.sin(t * 1.57);
		// Thick at the centre, thinning along each arm and toward its edge.
		const y = 0.09 * Math.cos(t * 1.57) * (0.45 + 0.55 * (1 - t * (1 - arm)));
		return [radius, y, 1 - t, 0.6 + 0.4 * (1 - t)];
	});
	return b.build();
}

/**
 * Giant kelp: stipes as thick as a finger rising from a holdfast to the surface, where they trail along it. Every
 * hand's width a blade leaves the stipe, held up by a gas bladder at its base: long, ruffled, and thin enough for the
 * sun to shine through. The mesh is in metres (about nine tall); the vertex shader bends it with the swell.
 */
const KELP_HEIGHT = 8.6, RISE = 0.74;
/** The way the tide runs (as reef.vert leans the forest): every blade and every canopy streams this way. */
const CURRENT: Vec3 = [0.86, 0, 0.5];
function kelp(r: Random, fine: boolean): Mesh {
	const b = new MeshBuilder();
	const stipes = fine ? 3 : 2;
	if (fine) {
		// The holdfast: not roots but a fist of branching fingers (haptera) gripping the rock.
		for (let k = 0; k < 16; k++) {
			const a = (k / 16) * TAU + range(r, -0.2, 0.2), reach = range(r, 0.14, 0.3);
			b.tube([[0, 0.22, 0], [Math.cos(a) * reach * 0.5, 0.12, Math.sin(a) * reach * 0.5], [Math.cos(a) * reach, -0.06, Math.sin(a) * reach]], {
				sides: 4, radius: (t) => 0.024 * (1 - 0.5 * t), v: [0, 0], occlusion: [0.5, 0.35]
			});
		}
	}
	// Every stipe is KELP_HEIGHT tall to where it meets the surface (the instance is scaled to the depth it stands in),
	// and then runs along the surface for a few metres, down-current: the canopy.
	for (let s = 0; s < stipes; s++) {
		const tall = KELP_HEIGHT, turn = Math.atan2(CURRENT[2], CURRENT[0]) + range(r, -0.55, 0.55), lean = range(r, 0.2, 0.7), wander = r() * 10, canopy = range(r, 2.4, 4.4);
		const start0 = r() * TAU;
		const foot: Vec3 = [Math.cos(start0) * 0.1, 0.1, Math.sin(start0) * 0.1];
		// The stipe: thin, smooth, nearly straight up, then over at the surface to float along it.
		const steps = fine ? 40 : 14;
		const path: Vec3[] = [];
		const at = (t: number): Vec3 => {
			// Up for the first three quarters of its length, bending over as it nears the surface; then level.
			const rise = Math.min(1, t / RISE);
			const up = tall * (rise - 0.06 * rise * rise * rise * rise) / 0.94;
			const along = lean * rise * rise + Math.max(0, t - RISE * 0.92) / (1 - RISE * 0.92) * canopy;
			const wobble = 0.12 * Math.sin(t * 7 + wander) * t;
			return [foot[0] + Math.cos(turn) * along + Math.sin(turn) * wobble, foot[1] + up, foot[2] + Math.sin(turn) * along - Math.cos(turn) * wobble];
		};
		for (let i = 0; i <= steps; i++) path.push(at(i / steps));
		b.tube(path, { sides: fine ? 6 : 3, radius: (t) => (fine ? 0.013 : 0.022) * (1 - 0.4 * t), v: [0, 1], sway: [0, 1], occlusion: [0.6, 1], cap: true });

		// Blades: one at a time along the stipe, on alternate sides, each on its own small float; more of them, and
		// closer together, in the canopy.
		const blades = fine ? 46 : 15;
		for (let k = 0; k < blades; k++) {
			const f = (k + r() * 0.5) / blades;
			const t = f < 0.6 ? 0.06 + ((RISE - 0.06) * f) / 0.6 : RISE + ((1 - RISE) * (f - 0.6)) / 0.4;
			const p = at(Math.min(t, 1));
			const afloat = t > RISE;
			// Off to one side of the stipe, then swept down-current: the whole plant streams one way.
			const side = (k % 2 ? 1 : -1) * range(r, 0.5, 1.0);
			const away: Vec3 = [-Math.sin(turn) * side, 0, Math.cos(turn) * side];
			const out: Vec3 = normalize([away[0] * 0.55 + CURRENT[0], afloat ? 0.0 : range(r, 0.05, 0.35), away[2] * 0.55 + CURRENT[2]]);
			const len = range(r, 0.42, 0.85) * (afloat ? 1.1 : 0.75 + 0.4 * Math.sin(Math.PI * t)), wide = range(r, 0.07, 0.11);
			let start = add(p, scale(out, 0.012));
			if (fine) {
				// The bladder (pneumatocyst): a small round float between stipe and blade.
				const float: Vec3[] = [];
				for (let i = 0; i <= 3; i++) float.push(add(start, scale(out, 0.07 * (i / 3))));
				b.tube(float, { sides: 5, radius: (u) => 0.004 + 0.017 * Math.pow(Math.sin(Math.PI * Math.min(1, u * 1.04)), 0.7), v: [t, t], sway: [t, t], cap: true });
				start = float[3];
			}
			// The blade: long and narrow, widest a third of the way along, hanging with a slow twist; its surface
			// wrinkled along its length, its edge toothed.
			const segments = fine ? 12 : 3, phase = r() * TAU, droop = afloat ? range(r, 0.0, 0.06) : range(r, 0.25, 0.7);
			const twist = afloat ? range(r, -0.3, 0.3) : range(r, -1.6, 1.6), roll = afloat ? Math.PI / 2 + range(r, -0.25, 0.25) : range(r, 0, Math.PI);
			const first = b.count, firstIndex = b.indices.length;
			for (let i = 0; i <= segments; i++) {
				const u = i / segments;
				const centre = add(start, add(scale(out, len * u * (1 - 0.2 * u)), [0, -droop * len * u * u, 0]));
				const tangent: Vec3 = normalize(add(out, [0, -2 * droop * u, 0]));
				// Across the blade: turned about its length as it hangs. (In the canopy it lies flat on the water.)
				const base0: Vec3 = normalize(cross(tangent, [0, 1, 0])), up0: Vec3 = cross(base0, tangent);
				const angle = roll + twist * u;
				const across: Vec3 = add(scale(base0, Math.cos(angle)), scale(up0, Math.sin(angle)));
				const normal: Vec3 = cross(across, tangent);
				const tooth = fine && i % 2 === 1 ? 0.86 : 1;
				const half = wide * 0.5 * Math.pow(Math.sin(Math.PI * Math.pow(0.04 + 0.94 * u, 0.62)), 0.6) * tooth;
				const ruffle = (edge: number): number => 0.016 * Math.sin(u * 17 + phase + edge * 1.9) * Math.min(1, u * 5);
				for (const edge of [-1, 0, 1]) {
					const q = add(add(centre, scale(across, edge * half)), scale(normal, edge === 0 ? 0.005 * Math.sin(u * 9 + phase) : ruffle(edge)));
					// (Sway beyond the stipe's own, by how far along the blade: the shader's flutter, and its paint.)
					b.vertex(q, normal, 0.5 + 0.5 * edge, t, t + 0.25 * u, 1);
				}
				if (i > 0) {
					const cur = first + i * 3, p0 = cur - 3;
					b.quad(p0, p0 + 1, cur + 1, cur);
					b.quad(p0 + 1, p0 + 2, cur + 2, cur + 1);
				}
			}
			b.smoothNormals(first, firstIndex);
		}
	}
	return b.build();
}

// -- the species --------------------------------------------------------------------------------------------------------

type Rgb = [number, number, number];
interface Species {
	name: string;
	material: number;
	twoSided: boolean;
	grow: (r: Random, fine: boolean) => Mesh;
	/** How many different individuals to grow. */
	variants: number;
	/** Footprint radius at scale 1, and the range of scales. */
	footprint: number;
	scale: [number, number];
	/** [base colour, tip colour] pairs (linear RGB albedo). */
	palettes: [Rgb, Rgb][];
	/** Weights on a bommie's top, its flank, the fringe where it meets the sand, and open sand. */
	habitat: [number, number, number, number];
	/** How much the colony leans with the ground (0: grows straight up). */
	lean: number;
}

const SPECIES: Species[] = [
	{
		name: 'staghorn', material: Material.Branching, twoSided: false, footprint: 0.6, scale: [0.9, 3.0], lean: 0.25, grow: staghorn, variants: 3,
		palettes: [[[0.40, 0.26, 0.12], [0.90, 0.82, 0.60]], [[0.34, 0.26, 0.16], [0.60, 0.70, 0.98]], [[0.46, 0.36, 0.12], [0.94, 0.86, 0.50]], [[0.44, 0.24, 0.20], [0.96, 0.76, 0.74]], [[0.30, 0.30, 0.16], [0.74, 0.86, 0.66]]],
		habitat: [3.2, 0.9, 0.15, 0]
	},
	{
		name: 'table', material: Material.Table, twoSided: false, footprint: 0.7, scale: [1.0, 3.0], lean: 0.1, grow: table, variants: 3,
		palettes: [[[0.34, 0.20, 0.08], [0.82, 0.68, 0.40]], [[0.18, 0.30, 0.10], [0.62, 0.78, 0.36]], [[0.52, 0.18, 0.20], [0.95, 0.60, 0.55]], [[0.12, 0.20, 0.48], [0.46, 0.62, 0.95]]],
		habitat: [1.5, 0.4, 0.03, 0]
	},
	{
		name: 'brain', material: Material.Brain, twoSided: false, footprint: 0.52, scale: [0.6, 2.2], lean: 0.5, grow: brain, variants: 2,
		palettes: [[[0.22, 0.17, 0.09], [0.66, 0.56, 0.36]], [[0.24, 0.20, 0.07], [0.70, 0.58, 0.26]], [[0.16, 0.19, 0.09], [0.50, 0.54, 0.30]], [[0.24, 0.15, 0.09], [0.60, 0.44, 0.30]]],
		habitat: [0.8, 0.9, 0.5, 0.01]
	},
	{
		name: 'fan', material: Material.Fan, twoSided: false, footprint: 0.3, scale: [1.0, 3.4], lean: 0.75, grow: fan, variants: 3,
		palettes: [[[0.34, 0.04, 0.46], [0.78, 0.30, 0.92]], [[0.70, 0.08, 0.03], [1.0, 0.36, 0.10]], [[0.70, 0.44, 0.02], [1.0, 0.84, 0.16]], [[0.66, 0.03, 0.20], [1.0, 0.28, 0.50]]],
		habitat: [0.35, 2.6, 0.5, 0]
	},
	{
		name: 'anemone', material: Material.Anemone, twoSided: false, footprint: 0.42, scale: [0.5, 1.1], lean: 0.8, grow: anemone, variants: 2,
		palettes: [[[0.40, 0.28, 0.14], [0.66, 0.84, 0.50]], [[0.50, 0.20, 0.30], [0.96, 0.74, 0.84]], [[0.36, 0.28, 0.18], [0.96, 0.90, 0.72]], [[0.30, 0.26, 0.16], [0.86, 0.70, 0.46]]],
		habitat: [1.1, 1.4, 0.8, 0.01]
	},
	{
		name: 'sponge', material: Material.Sponge, twoSided: true, footprint: 0.36, scale: [0.6, 1.5], lean: 0.6, grow: sponge, variants: 2,
		palettes: [[[0.70, 0.46, 0.02], [1.0, 0.86, 0.12]], [[0.32, 0.08, 0.50], [0.70, 0.40, 0.95]], [[0.74, 0.14, 0.03], [1.0, 0.46, 0.12]], [[0.36, 0.22, 0.12], [0.74, 0.52, 0.30]]],
		habitat: [0.5, 2.0, 0.6, 0]
	},
	{
		name: 'whips', material: Material.Whip, twoSided: false, footprint: 0.25, scale: [1.0, 2.8], lean: 0.3, grow: whips, variants: 2,
		palettes: [[[0.46, 0.06, 0.04], [0.95, 0.32, 0.16]], [[0.12, 0.26, 0.05], [0.50, 0.72, 0.16]], [[0.56, 0.32, 0.03], [1.0, 0.78, 0.26]]],
		habitat: [0.2, 0.8, 0.5, 0.012]
	},
	{
		name: 'vase', material: Material.Vase, twoSided: true, footprint: 0.6, scale: [0.6, 1.5], lean: 0.5, grow: vase, variants: 2,
		palettes: [[[0.60, 0.22, 0.03], [1.0, 0.62, 0.16]], [[0.26, 0.36, 0.05], [0.74, 0.88, 0.26]], [[0.40, 0.14, 0.34], [0.86, 0.56, 0.80]]],
		habitat: [1.1, 1.6, 0.3, 0]
	},
	{
		name: 'finger', material: Material.Finger, twoSided: false, footprint: 0.42, scale: [0.7, 1.8], lean: 0.4, grow: finger, variants: 2,
		palettes: [[[0.30, 0.22, 0.48], [0.82, 0.76, 1.0]], [[0.56, 0.40, 0.05], [1.0, 0.88, 0.36]], [[0.18, 0.36, 0.30], [0.60, 0.90, 0.72]]],
		habitat: [2.0, 1.0, 0.4, 0]
	},
	{
		// Giant barrel sponge: a ribbed vase a diver could sit in, a century in the growing.
		name: 'barrel', material: Material.Sponge, twoSided: true, footprint: 0.6, scale: [0.9, 2.2], lean: 0.3, grow: barrelSponge, variants: 2,
		palettes: [[[0.36, 0.2, 0.14], [0.62, 0.36, 0.26]], [[0.42, 0.24, 0.3], [0.7, 0.46, 0.5]], [[0.3, 0.22, 0.12], [0.6, 0.48, 0.3]]],
		habitat: [0.6, 0.7, 0.35, 0]
	},
	{
		name: 'clam', material: Material.Clam, twoSided: true, footprint: 0.5, scale: [0.45, 1.1], lean: 0.6, grow: clam, variants: 2,
		palettes: [[[0.05, 0.16, 0.55], [0.10, 0.55, 0.90]], [[0.10, 0.34, 0.12], [0.30, 0.80, 0.36]], [[0.34, 0.10, 0.44], [0.70, 0.36, 0.86]], [[0.40, 0.26, 0.06], [0.86, 0.70, 0.16]]],
		habitat: [0.5, 0.45, 0.5, 0.01]
	},
	{
		name: 'star', material: Material.Sponge, twoSided: false, footprint: 0.3, scale: [0.3, 0.55], lean: 1, grow: seaStar, variants: 2,
		palettes: [[[0.70, 0.22, 0.04], [0.98, 0.50, 0.12]], [[0.10, 0.20, 0.62], [0.26, 0.46, 0.92]], [[0.62, 0.08, 0.10], [0.92, 0.26, 0.20]]],
		habitat: [0.05, 0.1, 0.7, 0.05]
	},
	{
		// Soft coral (Dendronephthya): a little tree of translucent flesh in pastel colours, on shaded walls.
		name: 'softcoral', material: Material.Anemone, twoSided: false, footprint: 0.35, scale: [0.45, 1.0], lean: 0.85, grow: staghorn, variants: 2,
		palettes: [[[0.70, 0.16, 0.36], [1.0, 0.50, 0.70]], [[0.46, 0.20, 0.72], [0.80, 0.56, 1.0]], [[0.86, 0.36, 0.08], [1.0, 0.70, 0.30]], [[0.72, 0.10, 0.14], [1.0, 0.44, 0.40]]],
		habitat: [0.15, 1.6, 0.2, 0]
	},
	{
		// Feather stars (crinoids): a crown of arms perched on a ledge, combing the current.
		name: 'crinoid', material: Material.Whip, twoSided: false, footprint: 0.3, scale: [0.4, 0.75], lean: 0.9, grow: anemone, variants: 2,
		palettes: [[[0.10, 0.08, 0.06], [0.74, 0.56, 0.12]], [[0.30, 0.06, 0.05], [0.72, 0.20, 0.12]], [[0.06, 0.06, 0.07], [0.30, 0.30, 0.32]]],
		habitat: [0.1, 0.8, 0.15, 0]
	},
	{
		name: 'crust', material: Material.Table, twoSided: false, footprint: 0.5, scale: [0.5, 1.7], lean: 1, grow: encrust, variants: 3,
		palettes: [[[0.36, 0.28, 0.16], [0.80, 0.70, 0.46]], [[0.30, 0.24, 0.32], [0.70, 0.60, 0.78]], [[0.26, 0.30, 0.16], [0.66, 0.72, 0.40]], [[0.42, 0.26, 0.18], [0.90, 0.62, 0.46]], [[0.22, 0.30, 0.30], [0.56, 0.74, 0.70]]],
		habitat: [0.9, 2.4, 0.4, 0]
	},
	{
		// Porites: massive, lumpy mounds, centuries old; the same dome as a brain coral but with a skin of fine polyps.
		name: 'mound', material: Material.Finger, twoSided: false, footprint: 0.5, scale: [0.5, 1.5], lean: 0.5, grow: brain, variants: 2,
		palettes: [[[0.36, 0.28, 0.14], [0.72, 0.62, 0.36]], [[0.30, 0.26, 0.30], [0.66, 0.60, 0.72]], [[0.34, 0.30, 0.10], [0.76, 0.70, 0.30]]],
		habitat: [0.8, 1.0, 0.4, 0]
	},
	{
		name: 'boulder', material: Material.Rock, twoSided: false, footprint: 0.55, scale: [0.4, 2.2], lean: 0.2, grow: boulder, variants: 3,
		palettes: [[[0.3, 0.27, 0.22], [0.5, 0.4, 0.42]], [[0.26, 0.26, 0.24], [0.42, 0.44, 0.34]]],
		habitat: [0.15, 0.4, 1.1, 0.035]
	}
];

/** Young kelp, a third to half the height of the forest: the same plant, planted between and beyond the tall ones. */
const UNDERSTORY: Species = {
	name: 'understory', material: Material.Kelp, twoSided: true, footprint: 0.4, scale: [0.3, 0.6], lean: 0, grow: kelp, variants: 2,
	palettes: [[[0.18, 0.14, 0.02], [0.60, 0.48, 0.08]], [[0.14, 0.16, 0.03], [0.46, 0.52, 0.12]]],
	habitat: [0, 0, 0, 0]
};

/** Sea grass: tufts of long blades, in meadows on the sand. */
const SEAGRASS: Species = {
	name: 'seagrass', material: Material.Whip, twoSided: false, footprint: 0.22, scale: [0.5, 1.1], lean: 0.2, grow: whips, variants: 3,
	palettes: [[[0.06, 0.2, 0.05], [0.3, 0.62, 0.16]], [[0.08, 0.24, 0.08], [0.4, 0.7, 0.22]], [[0.1, 0.18, 0.04], [0.42, 0.56, 0.12]]],
	habitat: [0, 0, 0, 0]
};

/** Kelp is not planted by habitat but as a forest of its own (see plantReef). */
const KELP: Species = {
	name: 'kelp', material: Material.Kelp, twoSided: true, footprint: 0.5, scale: [0.93, 1.07], lean: 0, grow: kelp, variants: 4,
	palettes: [[[0.17, 0.12, 0.025], [0.60, 0.44, 0.10]], [[0.15, 0.13, 0.03], [0.52, 0.46, 0.12]], [[0.20, 0.11, 0.02], [0.66, 0.42, 0.08]]],
	habitat: [0, 0, 0, 0]
};

// -- planting -----------------------------------------------------------------------------------------------------------

/** 16 floats per instance: position.xyz, scale | rotation quaternion | base rgb, material | tip rgb, phase. */
export const INSTANCE_FLOATS = 16;

export interface Colonies {
	/** Fine meshes first (one per variant), then their coarse stand-ins in the same order. */
	meshes: Mesh[];
	/** How many fine meshes there are: mesh i's stand-in is mesh i + fine. */
	fine: number;
	/** Per fine mesh: drawn with back faces too. */
	twoSided: boolean[];
	/** Per fine mesh: it is kelp, whose shadow moves (the rest cast theirs once). */
	kelp: boolean[];
	/** Per fine mesh: the instances (INSTANCE_FLOATS each) and their bounding spheres (x, y, z, radius). */
	instances: Float32Array[];
	spheres: Float32Array[];
	count: number;
	triangles: number;
	/** Moves what moves (jellyfish, rays) to where it is at `time`. */
	animate: (time: number) => void;
}

/** The rotation that turns +Y to `n` after a turn of `yaw` about +Y, as a quaternion (x, y, z, w). */
function orientation(n: Vec3, yaw: number): [number, number, number, number] {
	const axis = cross([0, 1, 0], n);
	const s = Math.hypot(axis[0], axis[1], axis[2]), half = Math.atan2(s, n[1]) / 2;
	const k = s > 1e-5 ? Math.sin(half) / s : 0;
	// (Straight down: half a turn about x.)
	const t: [number, number, number, number] = s > 1e-5 || n[1] > 0 ? [axis[0] * k, axis[1] * k, axis[2] * k, Math.cos(half)] : [1, 0, 0, 0];
	const y: [number, number, number, number] = [0, Math.sin(yaw / 2), 0, Math.cos(yaw / 2)];
	return [
		t[3] * y[0] + t[0] * y[3] + t[1] * y[2] - t[2] * y[1],
		t[3] * y[1] - t[0] * y[2] + t[1] * y[3] + t[2] * y[0],
		t[3] * y[2] + t[0] * y[1] - t[1] * y[0] + t[2] * y[3],
		t[3] * y[3] - t[0] * y[0] - t[1] * y[1] - t[2] * y[2]
	];
}

/** Grows the variants and plants the reef. `density` 1 is the full reef. */
export function plantReef(seed: number, density: number): Colonies {
	const r = rng(seed);
	const all = [...SPECIES, KELP, UNDERSTORY, SEAGRASS];
	const fineMeshes: Mesh[] = [], coarseMeshes: Mesh[] = [], twoSided: boolean[] = [], isKelp: boolean[] = [];
	const firstMesh: number[] = [];
	for (const s of all) {
		firstMesh.push(fineMeshes.length);
		for (let v = 0; v < s.variants; v++) {
			// The same seed for both: the stand-in is the same individual, drawn with fewer triangles.
			const individual = Math.floor(r() * 1e9);
			fineMeshes.push(s.grow(rng(individual), true));
			coarseMeshes.push(s.grow(rng(individual), false));
			twoSided.push(s.twoSided);
			isKelp.push(s === KELP || s === UNDERSTORY);
		}
	}
	// What people left here, and what drifts in the open water: built elsewhere, added as meshes with their instances.
	const made = buildStructures(seed + 7);
	const extras: Extra[] = [...made.extras, ...buildDrifters(seed + 11, density)];
	const firstExtra = fineMeshes.length;
	for (const e of extras) {
		fineMeshes.push(e.fine);
		coarseMeshes.push(e.coarse);
		twoSided.push(e.twoSided);
		isKelp.push(!!e.moves);
	}
	const lists: number[][] = fineMeshes.map(() => []);
	const spheres: number[][] = fineMeshes.map(() => []);
	let count = 0, triangles = 0;
	extras.forEach((e, k) => {
		const mesh = firstExtra + k;
		lists[mesh] = e.instances;
		for (let i = 0; i < e.instances.length; i += INSTANCE_FLOATS) {
			spheres[mesh].push(e.instances[i], e.instances[i + 1], e.instances[i + 2], e.fine.radius * e.instances[i + 3]);
			count++;
			triangles += e.fine.indices.length / 3;
		}
	});

	// A grid of what is planted already, so that colonies do not grow through each other.
	const cell = 1.25, cellsAcross = Math.ceil((2 * EXTENT) / cell);
	// (Per cell, what stands there as x, z, radius, x, z, radius, ...)
	const grid = new Map<number, number[]>();
	const key = (x: number, z: number): number => Math.floor((x + EXTENT) / cell) + cellsAcross * Math.floor((z + EXTENT) / cell);
	const crowded = (x: number, z: number, radius: number): boolean => {
		for (let dz = -2; dz <= 2; dz++)
			for (let dx = -2; dx <= 2; dx++) {
				const list = grid.get(key(x + dx * cell, z + dz * cell));
				if (!list) continue;
				for (let i = 0; i < list.length; i += 3) {
					// (hypot is never less than either side: far along one axis is far.)
					const ox = list[i], oz = list[i + 1], reach = (list[i + 2] + radius) * 0.56;
					if (Math.abs(ox - x) < reach && Math.abs(oz - z) < reach && Math.hypot(ox - x, oz - z) < reach) return true;
				}
			}
		return false;
	};
	const plant = (k: number, x: number, z: number, size: number, sink: number): void => {
		const s = all[k], radius = s.footprint * size;
		const list = grid.get(key(x, z)) ?? [];
		list.push(x, z, radius);
		grid.set(key(x, z), list);
		const ground = normalAt(x, z, 0.4);
		const up = normalize([ground[0] * s.lean, 1 - s.lean + ground[1] * s.lean, ground[2] * s.lean]);
		// (Kelp is not turned: its blades and canopy are built streaming down-current, and must all stream the same way.)
		const q = orientation(up, s.material === Material.Kelp ? 0 : r() * TAU);
		const y = height(x, z) - sink * size - (1 - ground[1]) * radius * 0.5;
		const [base, tip] = s.palettes[Math.floor(r() * s.palettes.length)];
		const shade = range(r, 0.8, 1.15), warm = range(r, -0.05, 0.05);
		const mesh = firstMesh[k] + Math.floor(r() * s.variants);
		lists[mesh].push(
			x, y, z, size, q[0], q[1], q[2], q[3],
			base[0] * shade + warm, base[1] * shade, base[2] * shade - warm, s.material,
			tip[0] * shade + warm, tip[1] * shade, tip[2] * shade - warm, r() * TAU
		);
		spheres[mesh].push(x, y, z, fineMeshes[mesh].radius * size);
		count++;
		triangles += fineMeshes[mesh].indices.length / 3;
	};

	/** Plants a colony of kind k at a point that is not the seabed (a deck, a column's top), growing along `up`. */
	const plantOn = (k: number, at: Vec3, up: Vec3, size: number): void => {
		const s = all[k], q = orientation(normalize(up), r() * TAU);
		const [base, tip] = s.palettes[Math.floor(r() * s.palettes.length)];
		const mesh = firstMesh[k] + Math.floor(r() * s.variants);
		lists[mesh].push(at[0], at[1] - 0.03 * size, at[2], size, q[0], q[1], q[2], q[3], base[0], base[1], base[2], s.material, tip[0], tip[1], tip[2], r() * TAU);
		spheres[mesh].push(at[0], at[1], at[2], fineMeshes[mesh].radius * size);
		count++;
		triangles += fineMeshes[mesh].indices.length / 3;
	};

	const path = divePath();
	const nearPath = (x: number, z: number, clear: number): boolean =>
		path.some(([px, pz]) => Math.abs(px - x) < clear && Math.abs(pz - z) < clear && Math.hypot(px - x, pz - z) < clear);
	/** Inside the footprint of something built (the wreck, the temple), shrunk by `share`: growth there is planted on purpose. */
	const built = (x: number, z: number, share: number): boolean => made.keepClear.some((k) => Math.hypot(k.x - x, k.z - z) < k.radius * share);

	// The kelp forest: stands on the sand and the reef's fringe outside the lagoon, thickest to the south-west, so that
	// the dive has it as a backdrop on one side and passes close by it once.
	// Kelp fills the water column: forests wherever a slow noise says so, thickest along the dive's line, so that most of
	// the time stipes rise through the picture and a canopy floats overhead. Each plant is scaled so that it meets the
	// surface exactly from the depth it stands in.
	const kelpIndex = all.indexOf(KELP), understoryIndex = all.indexOf(UNDERSTORY), grassIndex = all.indexOf(SEAGRASS);
	const forest = (x: number, z: number): number => perlin2(x * 0.07 + 3.1, z * 0.07 - 8.4, 71) + (nearPath(x, z, 6) ? 0.3 : 0);
	for (let i = 0, planted = 0; i < 40000 && planted < 520 * density; i++) {
		const rad = range(r, 4, EXTENT - 6), ang = r() * TAU;
		const x = Math.cos(ang) * rad, z = Math.sin(ang) * rad;
		const [mask] = reef(x, z);
		const f = forest(x, z);
		if (mask > 0.5 || f < -0.08 || height(x, z) > -5.5 || nearPath(x, z, 1.25) || built(x, z, 1.2)) continue;
		// Thick groves in the heart of a forest, thinner toward its edges.
		if (crowded(x, z, f > 0.3 ? 0.55 : 1.0)) continue;
		plant(kelpIndex, x, z, (-height(x, z) - 0.12) / KELP_HEIGHT, 0);
		planted++;
	}
	// An understory: young kelp that reaches a third or half of the way up, between the tall plants and beyond them.
	for (let i = 0, planted = 0; i < 30000 && planted < 380 * density; i++) {
		const rad = range(r, 3, EXTENT - 6), ang = r() * TAU;
		const x = Math.cos(ang) * rad, z = Math.sin(ang) * rad;
		if (reef(x, z)[0] > 0.6 || forest(x, z) < -0.35 || nearPath(x, z, 1.1) || built(x, z, 1.0)) continue;
		if (crowded(x, z, 0.5)) continue;
		plant(understoryIndex, x, z, (range(r, 0.28, 0.6) * -height(x, z)) / KELP_HEIGHT, 0);
		planted++;
	}
	// Sea grass: meadows on the open sand, where another slow noise is high.
	for (let i = 0, planted = 0; i < 60000 && planted < 1300 * density; i++) {
		const rad = range(r, 2, EXTENT - 6), ang = r() * TAU;
		const x = Math.cos(ang) * rad, z = Math.sin(ang) * rad;
		if (reef(x, z)[0] > 0.04 || perlin2(x * 0.09 - 5.5, z * 0.09 + 2.2, 73) < 0.05 || nearPath(x, z, 0.9)) continue;
		if (crowded(x, z, 0.16)) continue;
		plant(grassIndex, x, z, range(r, 0.5, 1.1), 0.02);
		planted++;
	}

	const attempts = Math.floor(60000 * density);
	for (let i = 0; i < attempts; i++) {
		// Denser toward the lagoon the camera lives in.
		const rad = (EXTENT - 4) * Math.pow(r(), 0.72), ang = r() * TAU;
		const x = Math.cos(ang) * rad, z = Math.sin(ang) * rad;
		const [mask] = reef(x, z);
		const zone = mask > 0.82 ? 0 : mask > 0.22 ? 1 : mask > 0.015 ? 2 : 3;
		if (zone === 3 && r() > 0.1) continue;
		if (zone === 2 && r() > 0.85) continue;
		// Far from the lagoon the water hides detail: plant less there.
		if (rad > 30 && r() > 0.45) continue;
		// Keep the diver's way clear.
		if (nearPath(x, z, 1.5)) continue;
		if (built(x, z, 0.3)) continue;
		// Kinds grow in patches: each has its own slow noise that favours it here or there.
		let total = 0;
		const weights = SPECIES.map((s, k) => {
			const patch = smoothstep(-0.25, 0.45, perlin2(x * 0.11 + k * 19.3, z * 0.11 - k * 7.7, 60 + k));
			const w = s.habitat[zone] * (0.15 + 1.7 * patch * patch);
			total += w;
			return w;
		});
		if (total <= 0) continue;
		let pick = r() * total, k = 0;
		while (k < SPECIES.length - 1 && (pick -= weights[k]) > 0) k++;
		const s = SPECIES[k];
		const size = mix(s.scale[0], s.scale[1], Math.pow(r(), 1.8));
		if (crowded(x, z, s.footprint * size)) continue;
		plant(k, x, z, size, 0.04);
	}

	// Then the gaps: on the reef around the lagoon, small colonies fill what the big ones left, as recruits do, so that
	// the flanks are coral and not bare rock.
	for (let i = 0; i < 260000 * density; i++) {
		const rad = 34 * Math.sqrt(r()), ang = r() * TAU;
		const x = Math.cos(ang) * rad, z = Math.sin(ang) * rad;
		const [mask] = reef(x, z);
		if (mask < 0.1 || nearPath(x, z, 1.3)) continue;
		// Clusters and gaps: a slow noise leaves some ground to the algae.
		if (perlin2(x * 0.33, z * 0.33, 88) < -0.62) continue;
		const zone = mask > 0.82 ? 0 : 1;
		let total = 0;
		const weights = SPECIES.map((s, k) => {
			const patch = smoothstep(-0.25, 0.45, perlin2(x * 0.11 + k * 19.3, z * 0.11 - k * 7.7, 60 + k));
			const w = s.name === 'boulder' || s.name === 'whips' ? 0 : s.habitat[zone] * (0.15 + 1.7 * patch * patch);
			total += w;
			return w;
		});
		let pick = r() * total, k = 0;
		while (k < SPECIES.length - 1 && (pick -= weights[k]) > 0) k++;
		const s = SPECIES[k];
		const size = s.scale[0] * range(r, 0.45, 1.1);
		if (crowded(x, z, s.footprint * size * 0.55)) continue;
		plant(k, x, z, size, 0.04);
	}
	// The sea takes back what was built: corals, sponges and fans settle on every deck beam, column top and lintel.
	const settlers = ['staghorn', 'table', 'crust', 'sponge', 'softcoral', 'fan', 'anemone', 'finger', 'whips'].map((name) => all.findIndex((s) => s.name === name));
	for (const hold of made.footholds) {
		if (hold.kinds) {
			// (Rock that says what grows on it, and which way: fans and sponges hang from an overhang.)
			if (r() > Math.min(1, 1.15 * density)) continue;
			const name = hold.kinds[Math.floor(r() * hold.kinds.length)], k = all.findIndex((s) => s.name === name);
			if (k < 0) throw new Error('no species ' + name);
			const [lo, hi] = hold.size ?? [0.3, 0.7];
			plantOn(k, hold.at, hold.up, all[k].scale[0] * range(r, lo, hi));
			continue;
		}
		if (r() > 0.4 * density) continue;
		const k = settlers[Math.floor(r() * settlers.length)];
		plantOn(k, hold.at, [hold.up[0] * 0.5, 0.5 + hold.up[1] * 0.5, hold.up[2] * 0.5], all[k].scale[0] * range(r, 0.3, 0.7));
	}

	const instances = lists.map((l) => new Float32Array(l)), bounds = spheres.map((l) => new Float32Array(l));
	return {
		meshes: [...fineMeshes, ...coarseMeshes], fine: fineMeshes.length, twoSided, kelp: isKelp,
		instances, spheres: bounds, count, triangles,
		animate: (time) => extras.forEach((e, k) => e.animate?.(time, instances[firstExtra + k], bounds[firstExtra + k]))
	};
}
