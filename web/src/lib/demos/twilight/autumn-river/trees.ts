// Trees, grown rather than modelled: a trunk puts out limbs, limbs put out branches, branches twigs, and the twigs carry
// cards textured with sprigs of leaves (the atlas of textures.ts). One description of a tree gives its mesh at four
// levels of detail: fewer sides and no twigs for the wood, fewer and larger cards for the crown. Close to the eye
// the cards give way to the leaves themselves: every sprig is built out of single leaves, each with its own tilt.

import { MeshBuilder, tube, type Ring } from './mesh';
import type { MeshData } from './gl';
import { add3, cross3, dot3, length3, normalize3, Random, scale3, sub3, type Vec3 } from './math';
import { MATERIAL } from './textures';

export interface Species {
	name: string;
	height: number;
	trunkRadius: number;
	/** Fraction of the height below which the trunk is bare. */
	clear: number;
	/** Children per parent at each level (limbs on the trunk, branches on a limb, twigs on a branch). */
	branches: number[];
	/** Angle between a child and its parent, per level, in radians. */
	angle: number[];
	/** Length of a child relative to its parent. */
	ratio: number[];
	/** How branches bend as they grow: positive droops, negative reaches up. */
	droop: number;
	wobble: number;
	/** Leaf cards: per twig, their size in metres, how much they hang. */
	cards: number;
	cardSize: number;
	hang: number;
	/** Atlas tiles (column, row) the cards use. */
	tiles: [number, number][];
	/** Close up: which single leaf of the atlas's first row, how many on a sprig, their size relative to the sprig. */
	leaf: number;
	leaves: number;
	leafSize: number;
	bark: number;
	/** Colour of the leaves along autumnColor(), how far leaves and whole trees stray from it. */
	hue: number;
	leafSpread: number;
	treeSpread: number;
}

export const SPECIES: Record<string, Species> = {
	maple: {
		name: 'maple', height: 14, trunkRadius: 0.3, clear: 0.24, branches: [11, 6, 5], angle: [0.95, 0.75, 0.7], ratio: [0.5, 0.52, 0.42],
		droop: -0.05, wobble: 0.16, cards: 11, cardSize: 0.78, hang: 0.25, tiles: [[0, 1], [0, 3]], leaf: 0, leaves: 9, leafSize: 0.38, bark: MATERIAL.barkMaple, hue: 0.64, leafSpread: 0.3, treeSpread: 0.36
	},
	birch: {
		name: 'birch', height: 16, trunkRadius: 0.17, clear: 0.3, branches: [15, 5, 5], angle: [0.7, 0.75, 0.8], ratio: [0.3, 0.55, 0.5],
		droop: 0.2, wobble: 0.2, cards: 11, cardSize: 0.62, hang: 0.75, tiles: [[2, 1], [2, 3]], leaf: 2, leaves: 10, leafSize: 0.27, bark: MATERIAL.barkBirch, hue: 0.37, leafSpread: 0.14, treeSpread: 0.16
	},
	oak: {
		name: 'oak', height: 13, trunkRadius: 0.44, clear: 0.2, branches: [9, 6, 6], angle: [1.15, 0.85, 0.75], ratio: [0.62, 0.5, 0.4],
		droop: 0.02, wobble: 0.24, cards: 10, cardSize: 0.74, hang: 0.2, tiles: [[1, 1], [1, 3]], leaf: 1, leaves: 9, leafSize: 0.37, bark: MATERIAL.barkOak, hue: 0.5, leafSpread: 0.3, treeSpread: 0.5
	},
	sapling: {
		name: 'sapling', height: 3.4, trunkRadius: 0.035, clear: 0.2, branches: [8, 4], angle: [0.85, 0.7], ratio: [0.5, 0.5],
		droop: 0.05, wobble: 0.2, cards: 6, cardSize: 0.55, hang: 0.3, tiles: [[0, 1], [3, 1], [2, 2], [3, 2]], leaf: 0, leaves: 8, leafSize: 0.34, bark: MATERIAL.barkMaple, hue: 0.6, leafSpread: 0.3, treeSpread: 0.6
	}
};

interface Limb {
	level: number;
	points: Vec3[];
	radii: number[];
	/** How far the wind moves each point, 0..1. */
	sway: number[];
	phase: number;
}
interface Card {
	at: Vec3;
	up: Vec3;
	normal: Vec3;
	size: number;
	tile: [number, number];
	sway: number;
	phase: number;
	hue: number;
	/** 0..1, random: cards with a low rank survive into the coarser levels of detail. */
	rank: number;
}
interface Skeleton {
	species: Species;
	limbs: Limb[];
	cards: Card[];
	/** Centre and radii of the crown (for shading: cards deep inside are darker, and normals follow the crown's roundness). */
	crown: Vec3;
	crownRadius: Vec3;
}

/** A unit vector tilted from `axis` by `angle`, at `turn` around it. */
function tilted(axis: Vec3, angle: number, turn: number): Vec3 {
	const side = normalize3(cross3(axis, Math.abs(axis[1]) < 0.95 ? [0, 1, 0] : [1, 0, 0]));
	const other = cross3(axis, side);
	const c = Math.cos(turn) * Math.sin(angle), s = Math.sin(turn) * Math.sin(angle), k = Math.cos(angle);
	return normalize3([axis[0] * k + side[0] * c + other[0] * s, axis[1] * k + side[1] * c + other[1] * s, axis[2] * k + side[2] * c + other[2] * s]);
}

function grow(species: Species, seed: number): Skeleton {
	const random = new Random(seed);
	const limbs: Limb[] = [];
	const cards: Card[] = [];
	const height = species.height;
	const last = species.branches.length;          // twigs are limbs of this level

	const limb = (start: Vec3, direction: Vec3, length: number, radius: number, level: number): void => {
		const segments = level === 0 ? 12 : level === 1 ? 7 : level === 2 ? 5 : 4;
		const me: Limb = { level, points: [start], radii: [radius], sway: [0], phase: random.next() };
		let dir = direction, at = start;
		for (let i = 1; i <= segments; i++) {
			const t = i / segments;
			const w = species.wobble * (level === 0 ? 0.35 : 1);
			// Wander a little; trunks straighten up, branches bend with their weight or reach for light.
			dir = normalize3([dir[0] + random.signed() * w, dir[1] + random.signed() * w * 0.6 + (level === 0 ? 0.12 : -species.droop * (0.5 + t)), dir[2] + random.signed() * w]);
			at = add3(at, scale3(dir, length / segments));
			me.points.push(at);
			me.radii.push(radius * (level === 0 ? 1 - 0.78 * Math.pow(t, 1.15) : 1 - 0.8 * t));
		}
		for (let i = 0; i <= segments; i++) {
			const p = me.points[i];
			me.sway[i] = Math.min(1, Math.pow(Math.max(0, p[1]) / height, 1.4) * 0.55 + level * 0.15 * (i / segments) + (level > 0 ? 0.12 * level : 0));
		}
		limbs.push(me);
		const pointAt = (t: number): { p: Vec3; d: Vec3; r: number; sway: number } => {
			const f = t * segments, i = Math.min(segments - 1, Math.floor(f)), u = f - i;
			const a = me.points[i], b = me.points[i + 1];
			return { p: [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u], d: normalize3(sub3(b, a)), r: me.radii[i] + (me.radii[i + 1] - me.radii[i]) * u, sway: me.sway[i] + (me.sway[i + 1] - me.sway[i]) * u };
		};
		if (level < last) {
			const count = species.branches[level];
			const from = level === 0 ? species.clear : 0.25;
			const turn0 = random.next() * 6.283;
			for (let i = 0; i < count; i++) {
				const t = from + (1 - from) * Math.min(0.98, (i + 0.3 + random.next() * 0.6) / count);
				const here = pointAt(t);
				// Limbs in the middle of the crown are the longest; the ones near the top stand steeper.
				const along = (t - from) / (1 - from);
				const shape = level === 0 ? 0.45 + 0.75 * Math.sin(Math.PI * Math.pow(along, 0.75)) * (1 - 0.45 * along) : 1 - 0.55 * along;
				const angle = species.angle[level] * (level === 0 ? 1.15 - 0.6 * along : 1) * (0.8 + 0.4 * random.next());
				const child = tilted(here.d, angle, turn0 + i * 2.399 + random.signed() * 0.5);
				limb(here.p, child, length * species.ratio[level] * shape * (0.8 + 0.4 * random.next()), Math.max(0.012, here.r * 0.62), level + 1);
			}
			// The leader: the trunk's own tip ends in a spray of twigs too.
			if (level === last - 1) leaves(me, pointAt, 0.55);
		} else leaves(me, pointAt, 0.15);
	};

	const leaves = (me: Limb, pointAt: (t: number) => { p: Vec3; d: Vec3; r: number; sway: number }, from: number): void => {
		const count = species.cards;
		for (let i = 0; i < count; i++) {
			const t = from + (1 - from) * ((i + random.next()) / count);
			const here = pointAt(Math.min(0.999, t));
			// A card points along its twig and outwards, hangs a little, and turns its face mostly to the sky.
			const out = random.unitVector();
			const up = normalize3([here.d[0] * 0.7 + out[0] * 0.75, here.d[1] * 0.7 + out[1] * 0.5 - species.hang * (0.6 + 0.8 * random.next()), here.d[2] * 0.7 + out[2] * 0.75]);
			const r = random.unitVector();
			let normal = normalize3([r[0], Math.abs(r[1]) * 0.6 + 0.75, r[2]]);
			const side = normalize3(cross3(up, normal));
			normal = cross3(side, up);
			cards.push({
				at: here.p, up, normal, size: species.cardSize * (0.75 + 0.5 * random.next()), tile: species.tiles[random.int(species.tiles.length)],
				sway: Math.min(1, here.sway + 0.1), phase: me.phase + random.next() * 0.2, hue: random.next(), rank: random.next()
			});
		}
	};

	const lean = tilted([0, 1, 0], 0.03 + random.next() * 0.09, random.next() * 6.283);
	limb([0, -0.35, 0], lean, height * 0.97 + 0.35, species.trunkRadius, 0);

	// The crown: where the cards are.
	const min: Vec3 = [Infinity, Infinity, Infinity], max: Vec3 = [-Infinity, -Infinity, -Infinity];
	for (const c of cards) for (let k = 0; k < 3; k++) {
		const v = c.at[k] + c.up[k] * c.size * 0.5;
		min[k] = Math.min(min[k], v);
		max[k] = Math.max(max[k], v);
	}
	const crown: Vec3 = [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2];
	const crownRadius: Vec3 = [(max[0] - min[0]) / 2 + 0.01, (max[1] - min[1]) / 2 + 0.01, (max[2] - min[2]) / 2 + 0.01];
	return { species, limbs, cards, crown, crownRadius };
}

export interface TreeLod {
	wood: MeshData;
	leaves: MeshData;
}
export interface TreeModel {
	species: Species;
	lods: TreeLod[];
	/** For the far hills: a handful of large cards, no wood. */
	far: MeshData;
	/** Radius of the crown and of the trunk at the ground, for placing and culling. */
	radius: number;
	height: number;
	trunk: number;
}

/** What each level of detail keeps: sides of the tube per limb level (0: the level is not drawn), the share of the
 *  cards, and how much larger the remaining cards are drawn. */
const DETAIL = [
	{ sides: [12, 8, 5, 3], cards: 1, grow: 1 },
	{ sides: [9, 6, 4, 0], cards: 0.42, grow: 1.45 },
	{ sides: [6, 4, 0, 0], cards: 0.14, grow: 2.3 },
	{ sides: [3, 0, 0, 0], cards: 0.022, grow: 5.0 },
	// Two more, for casting shadows only (near and far): a quarter of the crown's real leaf area. Drawing every leaf
	// into the shadow maps would cost more than the rest of the frame, and with the sun this low the light would be
	// stopped by the first two crowns anyway; thinned out, it reaches the forest floor in flecks, as it does through
	// real crowns, which are full of gaps that cards do not have.
	{ sides: [5, 3, 0, 0], cards: 0.11, grow: 1.5 },
	{ sides: [3, 0, 0, 0], cards: 0.02, grow: 3.6 }
];
/** Indices into a tree's levels of detail. */
export const TREE_VIEW_LODS = 4, TREE_SHADOW_NEAR = 4, TREE_SHADOW_FAR = 5;
/** The level made of single leaves (wood as in level 0), for trees within a few metres. */
export const TREE_LEAVES = 6;

function build(skeleton: Skeleton, detail: (typeof DETAIL)[number]): TreeLod {
	const { species, crown, crownRadius } = skeleton;
	const wood = new MeshBuilder();
	for (const l of skeleton.limbs) {
		const sides = detail.sides[l.level + (4 - species.branches.length - 1)] ?? 0;
		// Small trees have fewer levels: their twigs count as twigs.
		if (!sides) continue;
		const n = l.points.length - 1;
		const step = sides <= 3 ? 4 : sides <= 4 && l.level > 0 ? 2 : 1;          // coarse levels also skip rings
		const rings: Ring[] = [];
		let v = 0;
		const wraps = Math.max(1, Math.round((2 * Math.PI * l.radii[0]) / 0.9));
		for (let i = 0; i <= n; i += step) {
			const a = l.points[Math.max(0, i - 1)], b = l.points[Math.min(n, i + 1)];
			if (i > 0) v += length3(sub3(l.points[i], l.points[i - step])) / 0.9;
			// The trunk spreads into roots at its foot; moss likes the foot and the tops of big limbs.
			const flare = l.level === 0 ? 1 + 0.9 * Math.exp(-Math.max(0, l.points[i][1]) / (species.trunkRadius * 2.2)) : 1;
			const moss = l.level === 0 ? Math.max(0, 1 - l.points[i][1] / 1.6) : 0;
			const occlusion = l.level === 0 ? Math.min(1, 0.45 + l.points[i][1] * 0.5) : Math.max(0.35, 0.9 - 0.2 * l.level);
			rings.push({ centre: l.points[i], radius: l.radii[i] * flare, axis: normalize3(sub3(b, a)), v, extra: [l.sway[i], l.phase, moss, occlusion] });
			if (i + step > n && i !== n) i = n - step;
		}
		tube(wood, rings, sides, wraps, l.level === 0 ? (angle, ring) => 1 + (ring < 3 ? 0.16 * (3 - ring) / 3 * Math.sin(angle * 5 + species.height) : 0) : undefined);
	}

	const leaves = new MeshBuilder();
	for (const c of skeleton.cards) {
		if (c.rank > detail.cards) continue;
		const size = c.size * detail.grow;
		const side = normalize3(cross3(c.up, c.normal));
		const middle = add3(c.at, scale3(c.up, size * 0.5));
		// Where the card sits in the crown: 0 at the heart, 1 at the surface.
		const rel: Vec3 = [(middle[0] - crown[0]) / crownRadius[0], (middle[1] - crown[1]) / crownRadius[1], (middle[2] - crown[2]) / crownRadius[2]];
		const depth = Math.min(1, length3(rel));
		const occlusion = Math.min(1, 0.22 + 0.78 * Math.pow(depth, 1.6) + 0.1 * rel[1]);
		// Shade the crown as a round mass: lean each card's normal towards "out of the crown".
		const outward = normalize3([rel[0], rel[1] + 0.25, rel[2]]);
		const facing = dot3(c.normal, outward) < 0 ? scale3(c.normal, -1) : c.normal;
		const n = normalize3([facing[0] * 0.45 + outward[0] * 0.55, facing[1] * 0.45 + outward[1] * 0.55, facing[2] * 0.45 + outward[2] * 0.55]);
		const u0 = c.tile[0] / 4, v0 = c.tile[1] / 4, q = 1 / 4;
		const corner = (x: number, y: number): Vec3 => [c.at[0] + side[0] * x * size + c.up[0] * y * size, c.at[1] + side[1] * x * size + c.up[1] * y * size, c.at[2] + side[2] * x * size + c.up[2] * y * size];
		// The v coordinate stops just short of the tile's top: the vertex shader takes its fraction as "how far up the card".
		const a = leaves.vertex(corner(-0.5, 0), n, u0, v0, c.sway, c.phase, occlusion, c.hue);
		const b = leaves.vertex(corner(0.5, 0), n, u0 + q, v0, c.sway, c.phase, occlusion, c.hue);
		const d = leaves.vertex(corner(0.5, 1), n, u0 + q, v0 + q * 0.999, c.sway, c.phase, occlusion, c.hue);
		const e = leaves.vertex(corner(-0.5, 1), n, u0, v0 + q * 0.999, c.sway, c.phase, occlusion, c.hue);
		leaves.quad(a, b, d, e);
	}
	return { wood: wood.build(), leaves: leaves.build() };
}

/** The crown as single leaves: each kept card becomes a sprig of them, alternating along its stem, every leaf
 *  turned and tilted a little differently, so that close up there is depth and no flat sheet of painted leaves. */
function buildLeaves(skeleton: Skeleton, seed: number): MeshData {
	const { species, crown, crownRadius } = skeleton;
	const random = new Random(seed * 31 + 5);
	const b = new MeshBuilder();
	const u0 = species.leaf / 4, q = 1 / 4;
	for (const c of skeleton.cards) {
		if (c.rank > 0.5) continue;
		const side = normalize3(cross3(c.up, c.normal));
		for (let i = 0; i < species.leaves; i++) {
			const t = 0.1 + 0.9 * ((i + 0.5) / species.leaves), last = i === species.leaves - 1;
			// Where on the stem, and which way the leaf points: out to alternate sides, more forwards towards the tip, and out of the sprig's plane.
			const node = add3(c.at, scale3(c.up, c.size * 0.62 * t));
			const spread = last ? random.signed() * 0.2 : (i & 1 ? 1 : -1) * (1.35 - 0.9 * t * t + random.signed() * 0.3);
			const lift = random.signed() * 0.7;
			let dir = normalize3([
				c.up[0] * Math.cos(spread) + side[0] * Math.sin(spread) + c.normal[0] * lift * 0.6,
				c.up[1] * Math.cos(spread) + side[1] * Math.sin(spread) + c.normal[1] * lift * 0.6 - species.hang * 0.25,
				c.up[2] * Math.cos(spread) + side[2] * Math.sin(spread) + c.normal[2] * lift * 0.6
			]);
			// The blade's own facing: mostly the sprig's, rolled about the leaf's axis.
			const roll = random.signed() * 0.8;
			let across = normalize3(cross3(dir, c.normal));
			let normal = cross3(across, dir);
			across = normalize3([across[0] * Math.cos(roll) + normal[0] * Math.sin(roll), across[1] * Math.cos(roll) + normal[1] * Math.sin(roll), across[2] * Math.cos(roll) + normal[2] * Math.sin(roll)]);
			normal = cross3(across, dir);
			dir = normalize3(dir);
			const size = c.size * species.leafSize * (0.8 + 0.45 * random.next()) * (1 - 0.2 * t);
			const base = add3(node, scale3(dir, c.size * 0.04));
			const middle = add3(base, scale3(dir, size * 0.5));
			const rel: Vec3 = [(middle[0] - crown[0]) / crownRadius[0], (middle[1] - crown[1]) / crownRadius[1], (middle[2] - crown[2]) / crownRadius[2]];
			const occlusion = Math.min(1, 0.22 + 0.78 * Math.pow(Math.min(1, length3(rel)), 1.6) + 0.1 * rel[1]);
			const outward = normalize3([rel[0], rel[1] + 0.25, rel[2]]);
			const facing = dot3(normal, outward) < 0 ? scale3(normal, -1) : normal;
			const n = normalize3([facing[0] * 0.65 + outward[0] * 0.35, facing[1] * 0.65 + outward[1] * 0.35, facing[2] * 0.65 + outward[2] * 0.35]);
			const hue = Math.min(0.999, Math.max(0, c.hue + random.signed() * 0.35));
			const corner = (x: number, y: number): Vec3 => [base[0] + across[0] * x * size + dir[0] * y * size, base[1] + across[1] * x * size + dir[1] * y * size, base[2] + across[2] * x * size + dir[2] * y * size];
			const v0 = b.vertex(corner(-0.5, -0.06), n, u0, 0, c.sway, c.phase, occlusion, hue);
			const v1 = b.vertex(corner(0.5, -0.06), n, u0 + q, 0, c.sway, c.phase, occlusion, hue);
			const v2 = b.vertex(corner(0.5, 0.94), n, u0 + q, q * 0.999, c.sway, c.phase, occlusion, hue);
			const v3 = b.vertex(corner(-0.5, 0.94), n, u0, q * 0.999, c.sway, c.phase, occlusion, hue);
			b.quad(v0, v1, v2, v3);
		}
	}
	return b.build();
}

export function createTree(species: Species, seed: number): TreeModel {
	const skeleton = grow(species, seed);
	const lods = DETAIL.map((d) => build(skeleton, d));
	lods.push({ wood: lods[0].wood, leaves: buildLeaves(skeleton, seed) });
	return {
		species,
		lods,
		far: build(skeleton, { sides: [0, 0, 0, 0], cards: 0.0045, grow: 7.5 }).leaves,
		radius: Math.max(skeleton.crownRadius[0], skeleton.crownRadius[2]) + Math.hypot(skeleton.crown[0], skeleton.crown[2]),
		height: skeleton.crown[1] + skeleton.crownRadius[1],
		trunk: species.trunkRadius * 1.6
	};
}
