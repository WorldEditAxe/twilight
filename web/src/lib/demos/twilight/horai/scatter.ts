// Everything strewn over the island, as instance buffers: grass tufts and the reeds on the shore, wild flowers,
// azalea bushes, lily pads and lotus on the lake, petals fallen on the ground and floating on the water, boulders and
// stepping stones, and the asteroid belt's nearest members far outside. Placed once, here, from the island's shape.
//
//   grass instance   position 3f, height 1f | yaw 1f, tint 1f, kind 1f (0 grass, 1 reed, 2 rice), seed 1f   = 32 bytes
//   card instance    as in tree.ts                                                                          = 48 bytes
//   rock instance    position 3f, kind 1f (0 island, 1 asteroid) | scale 3f, seed 1f | quaternion 4f        = 48 bytes

import { BRIDGE, HOUSE_DECK, worldToHouse } from './architecture.ts';
import { HAMLET_CARDS, MILL, RICE_ROWS, farmed } from './hamlet.ts';
import { SPRITE } from './tree.ts';
import { DECOR_CARDS } from './decor.ts';
import {
	HOUSE, ISLAND2, PATH, PLANET_DIR, RING_NORMAL, SAPLINGS, edgeRadius2, island2Ground, paved2, TAU, TORII, TREE, edgeRadius, fbm, groundHeight, groundNormal, mix, noise2,
	pathWeight, rng, shoreRadius, streamAt, type Vec3
} from './world.ts';

function onDeck(x: number, z: number, margin: number): boolean {
	const [hx, hz] = worldToHouse(x, z);
	// (... or on the dry garden's gravel behind the house: decor.ts.)
	if (Math.abs(x - (HOUSE.x + 0.5)) < 5.6 + margin && Math.abs(z - (HOUSE.z - 15.5)) < 3.6 + margin) return true;
	return hx > HOUSE_DECK.x0 - margin && hx < HOUSE_DECK.x1 + margin + 1.2 && Math.abs(hz) < HOUSE_DECK.z + margin;
}

export function scatterGrass(count = 84000): Float32Array {
	const rand = rng(2024);
	// Young rice first (the low quality draws only the first part of this buffer: the paddies stay planted): hills in
	// straight rows, a hand apart, standing in the water. The same blades as the grass, so they sway with it.
	const rice: number[] = [];
	for (const p of RICE_ROWS)
		for (let z = p.z0; z <= p.z1; z += 0.32)
			for (let x = p.x0 + (rand() - 0.5) * 0.05; x <= p.x1; x += 0.24)
				rice.push(x + (rand() - 0.5) * 0.03, p.y, z + (rand() - 0.5) * 0.03, 0.3 + 0.08 * rand(), rand() * TAU, rand(), 2, rand());
	count += rice.length / 8;
	const out = new Float32Array(count * 8);
	out.set(rice);
	let n = rice.length / 8;
	for (let tries = 0; n < count && tries < count * 6; tries++) {
		const r = Math.sqrt(rand()) * 66, a = rand() * TAU;
		const x = Math.cos(a) * r, z = Math.sin(a) * r;
		if (r > edgeRadius(a) - 0.5) continue;
		const t = r - shoreRadius(a);
		const h = groundHeight(x, z);
		const reed = h > -0.55 && h < 0.2 && noise2(x * 0.16 + 31, z * 0.16 + 3) > 0.56 && streamAt(x, z).d > 2.5 && Math.hypot(x - TORII.x, z - TORII.z - 5) > 6;
		if (reed) {
			if (rand() > 0.5) continue;
			out.set([x, h - 0.05, z, mix(1.0, 2.0, rand()), rand() * TAU, 0.3 + 0.7 * rand(), 1, rand()], n++ * 8);
			continue;
		}
		if (h < 0.16 || onDeck(x, z, 0.1) || farmed(x, z)) continue;
		if (pathWeight(x, z) > 0.35 + 0.4 * rand()) continue;
		if (groundNormal(x, z)[1] < 0.78) continue;
		// Sparse on the wet sand, patchy elsewhere, long in the hollows.
		const patch = fbm(x * 0.07 + 5, z * 0.07 + 9, 3);
		if (rand() > Math.min(1, (h - 0.1) * 1.6) * (0.45 + 0.9 * patch)) continue;
		const shade = Math.exp(-((x - TREE.x) ** 2 + (z - TREE.z) ** 2) / 260);
		const height = mix(0.2, 0.52, rand() * rand() + 0.6 * patch) * (1 - 0.35 * shade) * (t < 3 ? 0.8 : 1);
		out.set([x, h - 0.02, z, height * 0.8, rand() * TAU, 0.25 + 0.75 * fbm(x * 0.13, z * 0.13 + 40, 2), 0, rand()], n++ * 8);
	}
	return out.subarray(0, n * 8);
}

const card = (out: number[], p: Vec3, size: number, n: Vec3, sprite: number, tint: Vec3, mode: number) =>
	out.push(p[0], p[1], p[2], size, n[0], n[1], n[2], sprite, tint[0], tint[1], tint[2], mode);

/** A spot on dry, open ground. */
function landSpot(rand: () => number, minH = 0.5, maxR = 0.93): [number, number] {
	for (;;) {
		const a = rand() * TAU, r = Math.sqrt(rand()) * edgeRadius(a) * maxR;
		const x = Math.cos(a) * r, z = Math.sin(a) * r;
		if (groundHeight(x, z) > minH && !onDeck(x, z, 1.5) && pathWeight(x, z) < 0.05 && streamAt(x, z).d > 3.2 && !farmed(x, z, 1.2)) return [x, z];
	}
}

/** The cards that cast no shadow: flowers, bushes, lily pads, lotus, petals. */
export function scatterCards(): Float32Array {
	const rand = rng(77);
	const out: number[] = [];
	const up: Vec3 = [0, 1, 0];

	// Wild flowers, in drifts of one colour.
	const colours: Vec3[] = [[0.8, 0.8, 0.8], [0.8, 0.62, 0.1], [0.42, 0.26, 0.7], [0.75, 0.3, 0.45], [0.25, 0.38, 0.75], [0.8, 0.3, 0.12]];
	for (let c = 0; c < 64; c++) {
		const [cx, cz] = landSpot(rand);
		const colour = colours[Math.floor(rand() * colours.length)];
		const daisy = colour[0] === 0.8 && colour[2] === 0.8;
		const spread = mix(1.6, 4.5, rand());
		for (let i = 0, n = 16 + Math.floor(rand() * 30); i < n; i++) {
			const x = cx + (rand() + rand() - 1) * spread, z = cz + (rand() + rand() - 1) * spread;
			const h = groundHeight(x, z);
			if (h < 0.3 || onDeck(x, z, 0.3) || farmed(x, z, 0.3) || Math.hypot(x, z) > edgeRadius(Math.atan2(z, x)) - 1) continue;
			const size = mix(0.13, 0.22, rand());
			card(out, [x, h + size * 0.46, z], size, up, daisy ? SPRITE.DAISY : SPRITE.WILDFLOWER, colour, 2);
		}
	}
	// Ferns in the shade of the trees and along the stream.
	for (let i = 0; i < 420; i++) {
		const [x, z] = landSpot(rand, 0.3);
		const near = Math.hypot(x - TREE.x, z - TREE.z) < 20 || streamAt(x, z).d < 7 || SAPLINGS.some(([sx, sz]) => Math.hypot(x - sx, z - sz) < 5);
		if (!near && rand() > 0.15) continue;
		const size = mix(0.5, 0.95, rand()), g = mix(0.6, 1, rand());
		card(out, [x, groundHeight(x, z) + size * 0.42, z], size, up, SPRITE.FERN, [0.07 * g, 0.17 * g, 0.04 * g], 2);
	}
	// Azalea bushes: mounds of leaf cards, some in flower.
	const bushes: [number, number][] = [[24.5, -15.5], [25.5, 1.5], [36.5, -1], [-9, 22.5], [8.5, 23.5], [-21, 6.5], [18.2, 12.4], [12.6, 18.4]];
	for (let i = 0; i < 26; i++) bushes.push(landSpot(rand, 0.8));
	for (const [bx, bz] of bushes) {
		const radius = mix(0.8, 1.5, rand()), flowering = rand() < 0.6;
		const by = groundHeight(bx, bz);
		for (let i = 0; i < 22; i++) {
			const a = rand() * TAU, e = Math.acos(rand()), rr = radius * mix(0.55, 1, rand());
			const n: Vec3 = [Math.sin(e) * Math.cos(a), Math.cos(e), Math.sin(e) * Math.sin(a)];
			const g = mix(0.55, 1, n[1] * 0.6 + 0.4 * rand());
			card(out, [bx + n[0] * rr, by + n[1] * rr * 0.75 + 0.1, bz + n[2] * rr], mix(0.75, 1.1, rand()), n,
				flowering && rand() < 0.75 ? SPRITE.AZALEA : SPRITE.LEAVES, [0.10 * g, 0.2 * g, 0.06 * g], 0);
		}
	}
	// Lily pads in rafts, a lotus here and there.
	const rafts: [number, number, number][] = [[-7, 7.5, 3.4], [7.5, -8.5, 3], [-10.5, -4, 2.6], [9.5, 4.5, 2.2], [-2, -11.5, 2.8], [-3.2, 10.5, 2.0]];
	for (const [cx, cz, spread] of rafts) {
		for (let i = 0; i < 20; i++) {
			const a = rand() * TAU, r = Math.sqrt(rand()) * spread;
			const x = cx + Math.cos(a) * r, z = cz + Math.sin(a) * r;
			if (groundHeight(x, z) > -0.35) continue;
			const g = mix(0.75, 1.05, rand());
			card(out, [x, 0.012 + 0.004 * rand(), z], mix(0.3, 0.62, rand()), up, SPRITE.LILY, [0.12 * g, 0.26 * g, 0.07 * g], 1);
			if (rand() < 0.2) {
				const size = mix(0.24, 0.36, rand());
				card(out, [x + 0.2, size * 0.42, z + 0.15], size, up, SPRITE.LOTUS, [0.5, mix(0.36, 0.44, rand()), mix(0.42, 0.48, rand())], 2);
			}
		}
	}
	// Petals: floating on the lake (the wind gathers them on the lee side) and fallen under the great tree.
	for (let i = 0; i < 900; i++) {
		const a = rand() * TAU, r = Math.sqrt(rand()) * 17;
		const x = Math.cos(a) * r, z = Math.sin(a) * r;
		if (groundHeight(x, z) > -0.06) continue;
		const lee = 0.25 + 0.75 * Math.max(0, -(x * 0.78 + z * 0.62) / 16) + 0.5 * Math.max(0, 1 - Math.abs(r - shoreRadius(a) + 1.5) / 1.5);
		if (rand() > lee) continue;
		card(out, [x, 0.006, z], mix(0.04, 0.07, rand()), up, SPRITE.PETAL, [0.9, mix(0.62, 0.78, rand()), mix(0.7, 0.8, rand())], 1);
	}
	for (let i = 0; i < 2600; i++) {
		const a = rand() * TAU, r = Math.pow(rand(), 0.7) * 24;
		const x = TREE.x + TREE.lean[0] * 18 + Math.cos(a) * r, z = TREE.z + TREE.lean[2] * 18 + Math.sin(a) * r;
		const h = groundHeight(x, z);
		if (h < 0.05 || Math.hypot(x, z) > edgeRadius(Math.atan2(z, x)) - 0.5) continue;
		card(out, [x, h + 0.035, z], mix(0.04, 0.07, rand()), groundNormal(x, z), SPRITE.PETAL, [0.9, mix(0.62, 0.78, rand()), mix(0.7, 0.8, rand())], 1);
	}
	// The hamlet's: crops in their rows, bean vines, the orchard's crowns.
	for (const c of HAMLET_CARDS) card(out, c.p, c.size, c.n, c.sprite, c.tint, c.mode);
	out.push(...DECOR_CARDS);   // the bamboo's leaves (decor.ts)
	// The second island: clipped hedges round the house's garden and along the park, azaleas at the corners, drifts
	// of wild flowers and ferns on the knolls: the same plants as on the first.
	{
		const at = (u: number, v: number): [number, number] => [ISLAND2.x + u, ISLAND2.z + v];
		const bush = (x: number, z: number, radius: number, flowering: boolean) => {
			// (Nothing beyond the island's rim.)
			const bu = x - ISLAND2.x, bv = z - ISLAND2.z;
			if (Math.hypot(bu, bv) > edgeRadius2(Math.atan2(bv, bu)) - 1.8 - radius) return;
			const by = island2Ground(x, z);
			for (let i = 0; i < 20; i++) {
				const a = rand() * TAU, e = Math.acos(rand()), rr = radius * mix(0.55, 1, rand());
				const n: Vec3 = [Math.sin(e) * Math.cos(a), Math.cos(e), Math.sin(e) * Math.sin(a)];
				const g = mix(0.55, 1, n[1] * 0.6 + 0.4 * rand());
				card(out, [x + n[0] * rr, by + n[1] * rr * 0.75 + 0.1, z + n[2] * rr], mix(0.75, 1.1, rand()), n, flowering && rand() < 0.7 ? SPRITE.AZALEA : SPRITE.LEAVES, [0.10 * g, 0.2 * g, 0.06 * g], 0);
			}
		};
		for (let k = 0; k <= 14; k++) bush(...at(-18.6 + k * 1.05, -14.4), 0.75, false);            // the hedge behind the house
		for (let k = 0; k <= 9; k++) bush(...at(-18.9, -13.6 + k * 1.2), 0.75, false);
		for (let k = 0; k <= 18; k++) if (k < 5 || k > 8) bush(...at(-24 + k * 1.45, 11.9), 0.7, k % 4 === 0);   // along the park
		for (const [u, v] of [[-6.5, -2.5], [-3.5, -12], [21.5, -6], [2.5, 22.5], [-22, 20], [-11, 26], [17.5, 12.5], [-23.5, -4]]) bush(...at(u, v), mix(0.9, 1.4, rand()), true);
		const colours: Vec3[] = [[0.8, 0.8, 0.8], [0.8, 0.62, 0.1], [0.42, 0.26, 0.7], [0.75, 0.3, 0.45]];
		for (let c = 0; c < 14; c++) {
			const a = rand() * TAU, r = Math.sqrt(rand()) * 26;
			const cu = Math.cos(a) * r, cv = Math.sin(a) * r;
			const colour = colours[c % colours.length];
			for (let i = 0; i < 26; i++) {
				const u = cu + (rand() + rand() - 1) * 3, v = cv + (rand() + rand() - 1) * 3;
				if (paved2(u, v) > 0.05 || Math.hypot(u, v) > edgeRadius2(Math.atan2(v, u)) - 1.6) continue;
				const [x, z] = at(u, v), size = mix(0.13, 0.22, rand());
				card(out, [x, island2Ground(x, z) + size * 0.46, z], size, up, c % 4 === 0 ? SPRITE.DAISY : SPRITE.WILDFLOWER, colour, 2);
				if (i % 5 === 0) {
					const fs = mix(0.5, 0.9, rand()), g = mix(0.6, 1, rand());
					card(out, [x + 0.4, island2Ground(x + 0.4, z) + fs * 0.42, z], fs, up, SPRITE.FERN, [0.07 * g, 0.17 * g, 0.04 * g], 2);
				}
			}
		}
	}
	return new Float32Array(out);
}

function quaternion(rand: () => number, tilt = 1): [number, number, number, number] {
	// Around a random axis; `tilt` < 1 keeps boulders mostly upright (turned around Y).
	const axis: Vec3 = [(rand() - 0.5) * tilt, 1 - tilt + (rand() - 0.5) * tilt, (rand() - 0.5) * tilt];
	const l = Math.hypot(...axis) || 1, a = rand() * TAU;
	const s = Math.sin(a / 2) / l;
	return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(a / 2)];
}

/** The path's stepping stones from the shore out to the torii, and across to its far side. */
export const STEPPING: [number, number][] = (() => {
	const [sx, sz] = PATH[PATH.length - 1];
	const out: [number, number][] = [];
	for (let i = 0; i < 9; i++) {
		const t = i / 8;
		out.push([mix(sx, TORII.x, t) + 0.28 * Math.sin(i * 2.4), mix(sz - 0.8, TORII.z - 1.6, t)]);
	}
	return out;
})();

export function scatterRocks(): Float32Array {
	const rand = rng(4711);
	const out: number[] = [];
	const rock = (x: number, y: number, z: number, s: Vec3, tilt = 0.5) => out.push(x, y, z, 0, s[0], s[1], s[2], rand(), ...quaternion(rand, tilt));
	// Around the shore, half sunk.
	for (let i = 0; i < 120; i++) {
		const a = rand() * TAU, r = shoreRadius(a) + mix(-1.6, 1.8, rand());
		const x = Math.cos(a) * r, z = Math.sin(a) * r;
		if (streamAt(x, z).d < 1.8 || Math.hypot(x - STEPPING[0][0], z - STEPPING[0][1]) < 2) continue;
		const s = mix(0.18, 0.75, rand() * rand());
		rock(x, groundHeight(x, z) + s * 0.15, z, [s * mix(0.9, 1.5, rand()), s * mix(0.5, 0.9, rand()), s]);
	}
	// Along the stream's banks.
	for (let i = 0; i < 80; i++) {
		const [x0, z0] = landSpot(rand, -1, 0.99);
		const st = streamAt(x0, z0);
		if (st.d > 9) continue;
		const k = mix(1.5, 2.8, rand()) / Math.max(st.d, 0.5);
		const cx = x0, cz = z0;
		// Pull the spot towards the bank.
		const eps = 0.5, gx = (streamAt(cx + eps, cz).d - st.d) / eps, gz = (streamAt(cx, cz + eps).d - st.d) / eps;
		const x = cx - gx * st.d * (1 - k), z = cz - gz * st.d * (1 - k);
		if (Math.hypot(x - BRIDGE.x, z - BRIDGE.z) < 4.2 || Math.hypot(x - MILL.x, z - MILL.z) < 5.5) continue;
		const s = mix(0.25, 0.9, rand() * rand());
		rock(x, groundHeight(x, z) + s * 0.1, z, [s * mix(0.9, 1.4, rand()), s * mix(0.5, 0.9, rand()), s]);
	}
	// Boulders on the meadow, outcrops along the rim.
	for (let i = 0; i < 46; i++) {
		const [x, z] = landSpot(rand, 0.7);
		const s = mix(0.4, 1.9, rand() * rand());
		rock(x, groundHeight(x, z) - s * 0.1, z, [s * mix(0.9, 1.5, rand()), s * mix(0.55, 1, rand()), s]);
	}
	for (let i = 0; i < 90; i++) {
		const a = rand() * TAU, r = edgeRadius(a) - mix(0.2, 6, rand() * rand());
		const x = Math.cos(a) * r, z = Math.sin(a) * r;
		if (streamAt(x, z).d < 3.5) continue;
		const s = mix(0.7, 3.2, rand() * rand());
		rock(x, groundHeight(x, z) - s * 0.25, z, [s * mix(0.9, 1.4, rand()), s * mix(0.6, 1.3, rand()), s]);
	}
	// Stepping stones (flat), and the big stones framing the waterfall's lip.
	for (const [x, z] of STEPPING) rock(x, Math.max(0.01, groundHeight(x, z) + 0.02), z, [mix(0.42, 0.55, rand()), 0.09, mix(0.38, 0.5, rand())], 0.06);
	// The second island: outcrops along its rim, boulders on the park's knolls.
	for (let i = 0; i < 70; i++) {
		const a = rand() * TAU, rim = i < 46;
		const r = rim ? edgeRadius2(a) - mix(0.2, 3.5, rand() * rand()) : Math.sqrt(rand()) * 24;
		const u = Math.cos(a) * r, v = Math.sin(a) * r;
		if (paved2(u, v) > 0.02) continue;
		const s = rim ? mix(0.6, 2.4, rand() * rand()) : mix(0.3, 1.0, rand() * rand());
		const x = ISLAND2.x + u, z = ISLAND2.z + v;
		rock(x, island2Ground(x, z) - s * 0.2, z, [s * mix(0.9, 1.4, rand()), s * mix(0.6, 1.2, rand()), s]);
	}
	return new Float32Array(out);
}

/** The belt's rocks nearest to the island: a sheet of them drifting by on the side away from the planet. */
export function scatterAsteroids(count = 520): Float32Array {
	const rand = rng(31337);
	const out: number[] = [];
	const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
	const k = dot(PLANET_DIR, RING_NORMAL);
	const radial: Vec3 = [-(PLANET_DIR[0] - RING_NORMAL[0] * k), -(PLANET_DIR[1] - RING_NORMAL[1] * k), -(PLANET_DIR[2] - RING_NORMAL[2] * k)];
	const rl = Math.hypot(...radial);
	radial.forEach((_, i) => (radial[i] /= rl));
	const tangent: Vec3 = [
		RING_NORMAL[1] * radial[2] - RING_NORMAL[2] * radial[1], RING_NORMAL[2] * radial[0] - RING_NORMAL[0] * radial[2], RING_NORMAL[0] * radial[1] - RING_NORMAL[1] * radial[0]
	];
	const gauss = () => rand() + rand() + rand() - 1.5;
	while (out.length < count * 12) {
		const along = (rand() * 2 - 1) * 26000, across = 2600 + gauss() * 4200, above = -500 + gauss() * 520 - Math.abs(along) * 0.02;
		const p: Vec3 = [0, 1, 2].map((i) => tangent[i] * along + radial[i] * across + RING_NORMAL[i] * above) as Vec3;
		const d = Math.hypot(...p);
		if (d < 420) continue;
		const s = mix(5, 30, rand() * rand()) * (1 + d / 2600) * (rand() < 0.04 ? 3 : 1);
		out.push(p[0], p[1], p[2], 1, s * mix(0.8, 1.5, rand()), s * mix(0.6, 1.1, rand()), s, rand(), ...quaternion(rand, 1));
	}
	return new Float32Array(out);
}
