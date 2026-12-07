// Trees grown by a recursive rule: a trunk with flaring buttresses, limbs that spread, sag a little and fork, and at
// the outer branches thousands of "cards" (camera-facing sprites of blossom clusters, see cards.vert and atlas.frag).
// The same rule at a quarter of the size gives the young maples and cherries; hanging the tubes downwards from the
// rock gives the roots under the island.
//
//   card instance: position 3f, size 1f | normal 3f (away from the crown's middle: the light it catches), sprite 1f |
//                  tint 3f, mode 1f (0 faces the camera, 1 lies flat, 2 stands upright)                    = 48 bytes

import { MAT, MeshBuilder, undersidePoint, v3 } from './mesh.ts';
import { SAPLINGS, TAU, TREE, groundHeight, landHeight, mix, noise2, rng, type Vec3 } from './world.ts';

export const CARD_FLOATS = 12;
export const SPRITE = { BLOSSOM: 0, LILY: 4, LOTUS: 5, DAISY: 6, WILDFLOWER: 7, PETAL: 8, LEAVES: 9, FERN: 10, AZALEA: 11 } as const;

interface TreeOptions {
	base: Vec3;
	/** 1 is the great tree (30 m). */
	scale: number;
	seed: number;
	lean: Vec3;
	/** 0 cherry in bloom, 1 green maple, 2 red maple. */
	kind: number;
	depth: number;
	cardsPerMetre: number;
}

function grow(b: MeshBuilder, cards: number[], o: TreeOptions): { crown: Vec3 } {
	const rand = rng(o.seed), baseRand = rand;
	const S = o.scale;
	const jitter = (k: number): Vec3 => [(rand() - 0.5) * k, (rand() - 0.5) * k, (rand() - 0.5) * k];
	const crown: Vec3 = [o.base[0] + o.lean[0] * 30 * S, o.base[1] + 21 * S, o.base[2] + o.lean[2] * 30 * S];

	// (The crown's inner fill has a generator of its own: the tree grows as it always did, whatever is added to it.)
	const fill = rng(o.seed * 13 + 1);
	const leaf = (p: Vec3, spread: number, rand: () => number = baseRand, inner = 0) => {
		const jitter = (k: number): Vec3 => [(rand() - 0.5) * k, (rand() - 0.5) * k, (rand() - 0.5) * k];
		const q = v3.add(p, v3.scale(jitter(2), spread));
		const out = v3.norm(v3.sub(q, crown));
		const n = v3.norm([out[0], out[1] + 0.35, out[2]]);
		// Deeper inside the crown: darker (the light does not reach).
		const depth = Math.min(1, v3.len(v3.sub(q, crown)) / (17 * S));
		// (Not black: what light there is in there has come through petals or leaves, and has their colour, deeper.)
		const shade = (0.42 + 0.58 * depth * depth * depth) * (1 - 0.3 * inner);
		let tint: Vec3, sprite: number;
		if (o.kind === 0) {
			const t = rand();
			tint = t < 0.72 ? [0.9, 0.66 + 0.08 * rand(), 0.72 + 0.07 * rand()] : t < 0.93 ? [0.88, 0.5, 0.6] : [0.92, 0.82, 0.84];
			sprite = SPRITE.BLOSSOM + Math.floor(rand() * 4);
		} else {
			const t = rand();
			tint = o.kind === 1 ? [0.07 + 0.07 * t, 0.16 + 0.1 * t, 0.035] : [0.55, 0.08 + 0.14 * t, 0.03 + 0.03 * t];
			sprite = SPRITE.LEAVES;
		}
		const size = (o.kind === 0 ? mix(1.3, 2.3, rand()) : mix(1.3, 2.0, rand())) * Math.pow(S, 0.75) * (1 + 0.3 * inner);
		const deep = (1 - depth * depth) * 0.5 + 0.4 * inner;
		if (o.kind === 0) tint = [mix(tint[0], 0.7, deep), mix(tint[1], 0.34, deep), mix(tint[2], 0.45, deep)];
		cards.push(q[0], q[1], q[2], size, n[0], n[1], n[2], sprite, tint[0] * shade, tint[1] * shade, tint[2] * shade, inner ? 0.25 : 0);   // (0.25: a billboard like 0, but never dressed with flowers)
	};

	const limb = (start: Vec3, dir: Vec3, radius: number, length: number, depth: number) => {
		const SEG = depth === 0 ? 14 : depth === 1 ? 10 : 6;
		const path: Vec3[] = [start], radii: number[] = [radius];
		let p = start, d = dir;
		const children: (() => void)[] = [];
		for (let i = 1; i <= SEG; i++) {
			const t = i / SEG;
			// Wander, reach up a little when young, sag when long and thin.
			const k = 5 / SEG;   // the same wander per metre however finely the limb is cut
			d = v3.norm(v3.add(d, v3.add(jitter(0.5 * Math.sqrt(k)), [0, (depth === 0 ? 0.1 : 0.04 - 0.1 * t * (depth / o.depth)) * k, 0])));
			p = v3.add(p, v3.scale(d, length / SEG));
			const r = radius * mix(1, 0.52, t);
			path.push(p);
			radii.push(r);
			if (depth < o.depth && i >= 2 && i < SEG && rand() < (0.78 * 3) / (SEG - 2)) {
				const perp = v3.norm(v3.cross(d, v3.norm(jitter(1))));
				const cd = v3.norm(v3.add(v3.scale(d, 0.5), v3.add(v3.scale(perp, 0.9), [0, 0.12, 0])));
				const [cp, cr] = [p, r * mix(0.5, 0.68, rand())];
				children.push(() => limb(cp, cd, cr, length * mix(0.55, 0.72, rand()), depth + 1));
			}
			if (depth >= o.depth - 1) {
				const n = Math.round((length / SEG) * o.cardsPerMetre * (depth === o.depth ? 1 : 0.22) * mix(0.6, 1.4, rand()));
				for (let k = 0; k < n; k++) leaf(v3.lerp(path[i - 1], p, rand()), (depth === o.depth ? 1.5 : 1.0) * Math.pow(S, 0.6));
				// The twig itself wears blossom along its length (a bare dark stick across the crown reads as a crack in it).
				if (depth === o.depth) for (let k = 0; k < 2; k++) leaf(v3.lerp(path[i - 1], p, fill()), 0.3 * Math.pow(S, 0.6), fill, 0);
				// Behind the outer clusters, a looser layer of larger, duskier ones: through a gap in the crown one sees
				// more blossom in shade, not the sky.
				const more = Math.round((length / SEG) * o.cardsPerMetre * (depth === o.depth ? 0.28 : 0.3) * mix(0.6, 1.4, fill()));
				for (let k = 0; k < more; k++) leaf(v3.lerp(v3.lerp(path[i - 1], p, fill()), crown, 0.1 + 0.12 * fill()), 1.2 * Math.pow(S, 0.6), fill, 1);
			}
		}
		// A sharp bend in a thick limb would fold its bark: where the limb turns by more than a quarter of a right
		// angle the corner is cut (the point is replaced by two, a quarter of the way to its neighbours).
		for (let i = path.length - 2; i >= 1; i--) {
			const u = v3.norm(v3.sub(path[i], path[i - 1])), w = v3.norm(v3.sub(path[i + 1], path[i]));
			if (v3.dot(u, w) > 0.955) continue;
			const before = v3.lerp(path[i], path[i - 1], 0.25), after = v3.lerp(path[i], path[i + 1], 0.25);
			path.splice(i, 1, before, after);
			radii.splice(i, 1, mix(radii[i], radii[i - 1], 0.25), mix(radii[i], radii[i + 1], 0.25));
		}
		const segs = radius > 0.8 * S ? 24 : radius > 0.25 * S ? 16 : radius > 0.09 * S ? 10 : 6;   // (at least: the builder gives a round thing the sides its size needs)
		b.tube(path, radii, segs, MAT.BARK, { uAround: Math.max(1, Math.round(radius * 4)), capEnd: true });
		if (depth < o.depth) {
			const perp = v3.norm(v3.cross(d, v3.norm(jitter(1))));
			for (const s of [-1, 1]) {
				const cd = v3.norm(v3.add(d, v3.add(v3.scale(perp, s * mix(0.4, 0.7, rand())), [0, 0.1, 0])));
				const [cp, cr] = [p, radius * 0.52 * mix(0.78, 0.95, rand())];
				children.push(() => limb(cp, cd, cr, length * mix(0.62, 0.8, rand()), depth + 1));
			}
		}
		for (const c of children) c();
	};

	// The trunk: thick, leaning towards the lake, with buttress roots spreading into the ground.
	const height = 8.5 * S, r0 = 2.15 * S;
	const path: Vec3[] = [], radii: number[] = [];
	const phase = rand() * TAU;
	// (The great tree's trunk is something one walks up to: cut finely enough to carry the furrows of its bark.)
	const big = o.scale > 0.5, N = big ? 72 : 30;
	for (let i = 0; i <= N; i++) {
		const t = i / N, y = -2.2 * S + t * (height + 2.2 * S);
		const bend = Math.sin(t * 2.6 + phase) * 0.5 * S;
		path.push([o.base[0] + o.lean[0] * y * 1.2 + bend, o.base[1] + y, o.base[2] + o.lean[2] * y * 1.2 + bend * 0.6]);
		radii.push(r0 * mix(1, 0.7, Math.pow(t, 0.8)));
	}
	// Old bark in the mesh itself: ridges and furrows running up the trunk and twisting a little with it, a few
	// swellings where limbs were lost; the buttresses flare into the ground.
	const brand = rng(o.seed * 31 + 5);   // (a generator of their own: the limbs grow as they always did)
	// (On a young trunk they are broad and low: a swelling its few rings can carry.)
	const burls = Array.from({ length: big ? 7 : 3 }, () => [brand() * TAU, (0.15 + 0.7 * brand()) * height, (0.25 + 0.3 * brand()) * S * (big ? 1 : 2.2), (0.1 + 0.1 * brand()) * (big ? 1 : 0.6)]);
	// (How far a point of the bark stands out, 0 in a furrow .. 1 on a ridge: the mesh is displaced by it, and it is
	// baked into the vertices as occlusion, so that the furrows stay dark even where no direct light reaches.)
	const ridge = (a: number, i: number): number => {
		const m = ((i / N) * (height + 2.2 * S) - 2.2 * S) / S, t = a + 0.05 * m;   // (the grain spirals)
		const wrap = (f: number, k: number) => {
			// Noise around the trunk must close on itself: blend two copies a turn apart.
			const w = (((t / TAU) % 1) + 1) % 1, n0 = noise2(w * f + k, m * 0.33 + k), n1 = noise2((w - 1) * f + k, m * 0.33 + k);
			return n0 + (n1 - n0) * w;
		};
		// (A young trunk has fewer, broader ridges: as many as its mesh can carry round.)
		const r1 = Math.min(1, Math.abs(2 * wrap(big ? 20 : 7, phase) - 1) * 2.2), r2 = Math.min(1, Math.abs(2 * wrap(big ? 53 : 15, phase + 9) - 1) * 2.0);
		return r1 * r1 * (3 - 2 * r1) * (0.72 + 0.28 * r2);
	};
	b.tube(path, radii, big ? 420 : 128, MAT.BARK, {
		uAround: Math.max(2, Math.round(10 * S)),
		lobes: (a, i) => {
			const y = (i / N) * (height + 2.2 * S) - 2.2 * S;
			const flare = Math.exp(-Math.max(0, y) / (1.5 * S));
			let burl = 0;
			for (const [ba, by, br, bh] of burls) {
				const da = Math.atan2(Math.sin(a - ba), Math.cos(a - ba)) * radii[i], dy = y - by;
				burl += bh * Math.exp(-(da * da + dy * dy) / (br * br));
			}
			return flare * (0.5 + 0.34 * Math.sin(5 * a + phase) + 0.2 * Math.sin(3 * a + 1.7 * phase)) + 0.05 * Math.sin(9 * a + i * (28 / N)) + (ridge(a, i) - 1) * (big ? 0.042 : 0.02) * (1 + flare) + burl;
		},
		ao: (i, a) => (0.45 + 0.55 * Math.min(1, i / (N * 0.4))) * (0.4 + 0.6 * ridge(a, i))
	});
	// Roots: where each buttress meets the ground it runs on as a root, half out of the turf, snaking, thinning,
	// forking once, and going under a few metres out.
	{
		const rr = rng(o.seed * 17 + 3), count = big ? 9 : 4;
		const surface = (x: number, z: number) => (big ? groundHeight(x, z) : landHeight(x, z));
		const run = (a0: number, r: number, reach: number, from: number, depth: number) => {
			const pts: Vec3[] = [], rad: number[] = [], n = big ? 44 : 18;
			let a = a0;
			for (let k = 0; k <= n; k++) {
				const t = k / n, d = from + reach * t;
				a += (((rr() - 0.5) * 0.3 + 0.05 * Math.sin(k * 0.9 * (26 / n) + a0 * 5)) * (big ? 26 : 10)) / n / Math.max(1, d / (2.5 * S));
				const x = o.base[0] + Math.cos(a) * d, z = o.base[2] + Math.sin(a) * d, thick = r * Math.pow(1 - t, 0.8) + 0.03 * S;
				// (It rides high at the trunk and sinks as it goes: the last of it is under the grass.)
				pts.push([x, surface(x, z) + thick * (0.5 - 1.6 * t * t) + (depth < 0 ? 0 : 0.55 * S * Math.pow(1 - t, 6)) + 0.04 * S * Math.sin(t * 34 + a0 * 7) * (1 - t), z]);
				rad.push(thick);
			}
			// (Twice smoothed: no bend tighter than the root is thick.)
			for (let pass = 0; pass < 4; pass++) for (let k = 1; k < pts.length - 1; k++) pts[k] = v3.lerp(pts[k], v3.lerp(pts[k - 1], pts[k + 1], 0.5), 0.5);
			// (And where it still turns by more than a sixth of a right angle from one ring to the next, the corner is cut.)
			for (let pass = 0; pass < 3; pass++)
				for (let k = pts.length - 2; k >= 1; k--) {
					if (v3.dot(v3.norm(v3.sub(pts[k], pts[k - 1])), v3.norm(v3.sub(pts[k + 1], pts[k]))) > 0.966) continue;
					pts.splice(k, 1, v3.lerp(pts[k], pts[k - 1], 0.25), v3.lerp(pts[k], pts[k + 1], 0.25));
					rad.splice(k, 1, mix(rad[k], rad[k - 1], 0.25), mix(rad[k], rad[k + 1], 0.25));
				}
			b.tube(pts, rad, big ? 28 : 16, MAT.BARK, { uAround: 1, lobes: (ang, i) => 0.05 * Math.sin(ang * 3 + (i / n) * 12) + 0.015 * Math.sin(ang * 5 + (i / n) * 20), ao: (i, ang) => (0.55 + 0.45 * Math.min(1, Math.max(0, Math.sin(ang)) + 0.3)) * (0.7 + 0.3 * (i / n)) });
			if (depth > 0) run(a + (rr() < 0.5 ? -0.45 : 0.45), r * 0.5, reach * 0.55, from + reach * 0.4, -1);
		};
		for (let k = 0; k < count; k++) {
			const a = k < 5 ? (Math.PI / 2 - phase + TAU * k) / 5 : rr() * TAU;
			run(a, (k < 5 ? 0.36 : 0.22) * S * (0.8 + 0.4 * rr()), (k < 5 ? 6.5 : 4) * S * (0.7 + 0.6 * rr()), r0 * (k < 5 ? 1.25 : 1.0), big && k < 5 ? 1 : 0);
		}
	}
	const top = path[N];
	const limbs = o.scale > 0.5 ? 6 : 4;
	for (let k = 0; k < limbs; k++) {
		const a = (k / limbs) * TAU + rand() * 0.7;
		const leader = k === limbs - 1;
		const rise = leader ? 1.6 : mix(0.3, 0.75, rand());
		const dir = v3.norm([Math.cos(a) + o.lean[0] * 1.6, rise, Math.sin(a) + o.lean[2] * 1.6]);
		limb([top[0], top[1] - (leader ? 0 : rand() * 2.2 * S), top[2]], dir, r0 * (leader ? 0.5 : mix(0.36, 0.5, rand())), (leader ? 10 : mix(11.5, 14.5, rand())) * S, 0);
	}
	return { crown };
}

/** The great tree's crown (for the petals that fall from it, the birds around it and the sound of its leaves). */
export const CROWN: Vec3 = [TREE.x + TREE.lean[0] * 30, 0, TREE.z + TREE.lean[2] * 30];

/**
 * The blossom cards tree by tree (before the shuffle), for the flowers one can walk up to (flowers.vert): the renderer
 * draws a tree's only when the camera is within reach of its crown, not every card of every tree each frame.
 */
export interface FlowerGroup { cards: Float32Array; centre: Vec3; radius: number }

export function buildTrees(b: MeshBuilder): { cards: Float32Array; crown: Vec3; flowers: FlowerGroup[] } {
	const cards: number[] = [];
	const flowers: FlowerGroup[] = [];
	// (A tree's blossom cards: sprites 0..3, not the leaves' mode.)
	const group = (from: number) => {
		const mine: number[] = [];
		let cx = 0, cy = 0, cz = 0, n = 0;
		for (let i = from; i < cards.length; i += CARD_FLOATS) {
			cx += cards[i]; cy += cards[i + 1]; cz += cards[i + 2]; n++;
			if (cards[i + 7] <= 3.5 && cards[i + 11] < 0.1) mine.push(...cards.slice(i, i + CARD_FLOATS));
		}
		if (!n || !mine.length) return;
		const centre: Vec3 = [cx / n, cy / n, cz / n];
		let radius = 0;
		for (let i = from; i < cards.length; i += CARD_FLOATS) radius = Math.max(radius, Math.hypot(cards[i] - centre[0], cards[i + 1] - centre[1], cards[i + 2] - centre[2]));
		flowers.push({ cards: new Float32Array(mine), centre, radius });
	};
	const y = groundHeight(TREE.x, TREE.z);
	const { crown } = grow(b, cards, { base: [TREE.x, y, TREE.z], scale: 1, seed: 7, lean: TREE.lean, kind: 0, depth: 3, cardsPerMetre: 6.2 });
	group(0);
	for (const [x, z, scale, seed, kind] of SAPLINGS) {
		const from = cards.length;
		grow(b, cards, { base: [x, landHeight(x, z), z], scale, seed, lean: [0.05, 0, 0.03], kind, depth: 2, cardsPerMetre: 16 });
		group(from);
	}
	// Drawing a prefix of the buffer must thin the crowns evenly (the low quality setting): shuffle.
	const rand = rng(99), n = cards.length / CARD_FLOATS;
	const out = new Float32Array(cards);
	const tmp = new Float32Array(CARD_FLOATS);
	for (let i = n - 1; i > 0; i--) {
		const j = Math.floor(rand() * (i + 1));
		tmp.set(out.subarray(i * CARD_FLOATS, (i + 1) * CARD_FLOATS));
		out.copyWithin(i * CARD_FLOATS, j * CARD_FLOATS, (j + 1) * CARD_FLOATS);
		out.set(tmp, j * CARD_FLOATS);
	}
	CROWN[1] = crown[1];
	return { cards: out, crown, flowers };
}

/** Roots hanging from the rock into space: the great tree's, straight under it, and thin ones all around. */
export function buildRoots(b: MeshBuilder) {
	const rand = rng(1234);
	const root = (start: Vec3, length: number, radius: number, curl: number) => {
		const path: Vec3[] = [], radii: number[] = [];
		let p: Vec3 = [start[0], start[1] + 1.2, start[2]];
		let d: Vec3 = v3.norm([(rand() - 0.5) * 0.8, -1, (rand() - 0.5) * 0.8]);
		const N = 18;
		for (let i = 0; i <= N; i++) {
			path.push(p);
			radii.push(radius * Math.pow(1 - i / (N + 0.6), 1.2));
			d = v3.norm(v3.add(d, [(rand() - 0.5) * curl * 0.7, -0.125, (rand() - 0.5) * curl * 0.7]));
			p = v3.add(p, v3.scale(d, length / N));
		}
		b.tube(path, radii, radius > 0.3 ? 14 : 8, MAT.ROOT, { uAround: 2 });
	};
	const R0 = Math.hypot(TREE.x, TREE.z), A0 = Math.atan2(TREE.z, TREE.x);
	for (let i = 0; i < 9; i++) {
		const a = A0 + (rand() - 0.5) * 0.5, f = (R0 + (rand() - 0.5) * 14) / 60;
		root(undersidePoint(Math.min(0.9, f), a), mix(16, 34, rand()), mix(0.35, 0.8, rand()), 0.5);
	}
	for (let i = 0; i < 70; i++) {
		const f = Math.pow(rand(), 0.6) * 0.97, a = rand() * TAU;
		root(undersidePoint(f, a), mix(4, 15, rand()) * (f > 0.8 ? 0.6 : 1), mix(0.07, 0.28, rand()), 0.9);
	}
}
