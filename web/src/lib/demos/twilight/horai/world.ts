// Hōrai's world: where everything is, the island's shape, and the sky's clockwork. Pure TypeScript, no GL: the mesh
// builders, the walker's collisions, the fish and the audio all ask the same functions.
//
//   Y is up, metres. The lake's surface is y = 0 and its centre the origin. The planet hangs low in the north (-Z).
//
//   groundHeight(x, z)   the island's top: rolling ground, the tree's mound, the lake's basin, the house's terrace,
//                        the stream's bed down to the notch where it falls off the edge
//   edgeRadius(theta)    the island's irregular outline; undersideDepth() hangs the rock below it
//   ephemeris(phase)     the sun's direction, the eclipse behind the planet and the star field's rotation
//   gust(t)              the wind's strength: the foliage's sway and the sound of the leaves follow the same curve

export type Vec3 = [number, number, number];

export const TAU = Math.PI * 2;
export const clamp = (x: number, a = 0, b = 1) => Math.min(b, Math.max(a, x));
export const mix = (a: number, b: number, t: number) => a + (b - a) * t;
export const smoothstep = (a: number, b: number, x: number) => {
	const t = clamp((x - a) / (b - a));
	return t * t * (3 - 2 * t);
};

// -- places ------------------------------------------------------------------------------------------------------------

export const TREE = { x: -27, z: -21, lean: [0.2, 0.0, 0.16] as Vec3, height: 30, canopy: 19 };
export const HOUSE = { x: 30.5, z: -7, yaw: Math.PI, floor: 2.25, pad: 1.55 }; // local +X faces the lake (-X in the world)
export const TORII = { x: 2.5, z: 13.4, yaw: 0.06 };
export const LANTERNS: [number, number][] = [
	[20.2, -13.2],
	[-5.5, 20.4],
	[23.5, 2.6]
];
/** The second, smaller trees: [x, z, scale, seed, kind] (kind 0 sakura, 1 green maple, 2 red maple). */
export const SAPLINGS: [number, number, number, number, number][] = [
	[36, 9, 0.3, 11, 2],
	[-4.5, 37.5, 0.26, 23, 1],
	[14, -34, 0.34, 37, 0],
	[-49.5, 3, 0.24, 41, 1],
	[39, -24, 0.22, 53, 1],
	// The second island's: in its park, along its street, in the house's garden.
	[109.5, -19.0, 0.24, 61, 0], [116.5, -22.6, 0.2, 67, 1], [124, -11, 0.26, 71, 1], [107.5, -22.8, 0.22, 73, 2], [123.5, -22.0, 0.19, 79, 0],
	[103, -35.5, 0.2, 83, 1], [147.5, -29.4, 0.2, 89, 2], [125, -50.5, 0.18, 97, 0]
];
/**
 * The farming hamlet on the south-west meadow (built in hamlet.ts; its animals are in wildlife.ts).
 *   paddies    terraced rice paddies: centre, half sizes along x and z, and the level of their standing water
 *   plots      vegetable plots in rows
 *   farmhouse  the thatched farmhouse / storehouse; yaw as for HOUSE (local +X is its front)
 *   wheel      the water wheel and its hut on the stream, below the bridge
 */
export const HAMLET = {
	paddies: [
		{ x: -40, z: 11.5, hx: 5, hz: 4, level: 2.4 },
		{ x: -40, z: 21.5, hx: 5, hz: 4, level: 2.1 },
		{ x: -28.5, z: 12.5, hx: 5, hz: 4.2, level: 1.8 },
		{ x: -28.5, z: 23, hx: 5, hz: 4.2, level: 1.5 }
	],
	plots: [
		{ x: -19, z: 32.5, hx: 4, hz: 3 },
		{ x: -27, z: 38, hx: 4, hz: 2.6 }
	],
	farmhouse: { x: -36, z: 32, yaw: -0.6 },
	well: { x: -29.5, z: 30.5 },
	orchard: { x: -13, z: 40.5, radius: 6 },
	wheel: { x: 0, z: 0 } // set below: on the stream
};
/** Footpaths: PATH (house, bridge, torii shore) and these, from the torii shore west to the hamlet and round the paddies. */
export const HAMLET_PATHS: [number, number][][] = [
	[[3.0, 21.4], [-5, 25], [-13, 28], [-21, 28], [-23, 17.8], [-34.2, 16.7], [-46.5, 16.5]],
	[[-21, 28], [-25.5, 30.5], [-31.5, 31.5]],
	[[-13, 28], [-13.5, 34]]
];
/**
 * The second island: a slice of a modern neighbourhood, adrift east of the first in the same orbit and joined to it
 * by a walkway (island2.ts). `x, z` its centre, `radius` its rough size, `ground` the level of its streets, `dome`
 * the radius of its own bubble of air around (x, ground - 4, z). The walkway leaves the first island's rim at `gate`.
 */
export const ISLAND2 = { x: 126, z: -34, radius: 30, ground: 2.0, dome: 44, gate: [59.5, -16] as [number, number] };
export const DOME_RADIUS = 96;

/** The second island's outline, seen from above (around its own centre). */
export function edgeRadius2(theta: number): number {
	return 29.5 + 1.6 * Math.sin(2 * theta + 0.6) + 1.1 * Math.sin(3 * theta + 4.0) + 0.7 * Math.sin(5 * theta + 2.0);
}
/** 0..1: how much of (u, v) (the second island's own frame: east, south) is built on: the street, the lots, the houses' plots. */
export function paved2(u: number, v: number): number {
	const rect = (u0: number, u1: number, v0: number, v1: number) => {
		// (Level for a pace beyond what is built, so that no turf rises through a slab's edge; then it eases into the turf.)
		const du = Math.max(u0 - 0.8 - u, u - u1 - 0.8, 0), dv = Math.max(v0 - 0.8 - v, v - v1 - 0.8, 0);
		return 1 - smoothstep(0, 2.2, Math.hypot(du, dv));
	};
	// The street, the shop's lot, the house's plot, the flats, the park's playground, and the two gardens (island2.ts).
	return Math.max(rect(-25.5, 23, 0.6, 11.3), rect(3.5, 20.5, -13.5, 1), rect(-18.5, -3, -14, 0.6), rect(2.0, 17.6, 11.4, 22.5), rect(-14.0, 1.0, 12.4, 21.0), rect(-3, 3.5, -12.7, 0.6), rect(-16.1, -6.4, -20.1, -14));
}
/**
 * The second island's top, made as the first one's is: level where the street, the lots and the plots are, rolling
 * turf elsewhere (the park's knolls), rounding off at the rim. World coordinates in, world height out.
 */
export function island2Ground(x: number, z: number): number {
	const u = x - ISLAND2.x, v = z - ISLAND2.z;
	const r = Math.hypot(u, v), R = edgeRadius2(Math.atan2(v, u));
	const turf = 0.2 + 1.5 * (fbm(u * 0.085 + 31.7, v * 0.085 + 12.3) - 0.36) + 0.35 * (fbm(u * 0.3 + 5, v * 0.3 + 9, 3) - 0.5) + 0.9 * smoothstep(0.6, 0.95, r / R) * noise2(Math.atan2(v, u) * 2.6 + 9, 3.3);
	const e = smoothstep(R - 2.0, R, r);
	// (Where it is built on, the ground lies a finger below street level: slabs and floors sit on it, never in it.)
	return ISLAND2.ground + mix(Math.max(turf, -0.15), -0.012, paved2(u, v)) - 1.5 * e * e;
}
/** The ground's height on whichever island (x, z) is over. */
export function landHeight(x: number, z: number): number {
	return Math.hypot(x - ISLAND2.x, z - ISLAND2.z) < ISLAND2.radius + 3 ? island2Ground(x, z) : groundHeight(x, z);
}
export const DOME_CENTRE: Vec3 = [0, -6, 0];
export const ISLAND_DEPTH = 52;

// -- noise -------------------------------------------------------------------------------------------------------------

export function hash2(x: number, y: number): number {
	let h = (Math.imul(x | 0, 374761393) + Math.imul(y | 0, 668265263)) | 0;
	h = Math.imul(h ^ (h >>> 13), 1274126177);
	return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

export function noise2(x: number, y: number): number {
	const xi = Math.floor(x), yi = Math.floor(y);
	const xf = x - xi, yf = y - yi;
	const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf);
	const a = hash2(xi, yi), b = hash2(xi + 1, yi), c = hash2(xi, yi + 1), d = hash2(xi + 1, yi + 1);
	return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}

export function fbm(x: number, y: number, octaves = 4): number {
	let sum = 0, amp = 0.5, norm = 0;
	for (let i = 0; i < octaves; i++) {
		sum += amp * noise2(x, y);
		norm += amp;
		amp *= 0.5;
		const nx = x * 1.6 - y * 1.2 + 17.3;
		y = (x * 1.2 + y * 1.6) + 9.1;
		x = nx;
	}
	return sum / norm;
}

/** A small seeded generator (mulberry32). */
export function rng(seed: number): () => number {
	let a = seed >>> 0;
	return () => {
		a = (a + 0x6d2b79f5) | 0;
		let t = Math.imul(a ^ (a >>> 15), 1 | a);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

// -- the island --------------------------------------------------------------------------------------------------------

/** The outline of the island's top, seen from above. */
export function edgeRadius(theta: number): number {
	return (
		60 + 5 * Math.sin(2 * theta + 0.7) + 3 * Math.sin(3 * theta + 2.1) + 2.2 * Math.sin(5 * theta + 4.0) +
		1.4 * Math.sin(9 * theta + 1.0) + 0.7 * Math.sin(17 * theta + 2.6)
	);
}

/** The lake's shoreline. */
export function shoreRadius(theta: number): number {
	return 15.6 + 1.7 * Math.sin(2 * theta + 1.0) + 1.0 * Math.sin(3 * theta + 4.2) + 0.55 * Math.sin(5 * theta + 0.3);
}

// The stream: from the lake's south-east shore to the edge, meandering.
const STREAM_ANGLE = 0.62;
export const STREAM: [number, number][] = (() => {
	const pts: [number, number][] = [];
	const dx = Math.cos(STREAM_ANGLE), dz = Math.sin(STREAM_ANGLE);
	const end = edgeRadius(STREAM_ANGLE) + 1.5;
	for (let i = 0; i <= 40; i++) {
		const s = i / 40;
		const r = mix(11, end, s);
		const side = 2.6 * Math.sin(s * 7.5) * Math.sin(Math.PI * Math.min(1, s * 1.15)) * (1 - s * 0.75);
		pts.push([dx * r - dz * side, dz * r + dx * side]);
	}
	return pts;
})();

/** Distance to the stream's centre line and how far along it (0 lake .. 1 edge). */
export function streamAt(x: number, z: number): { d: number; s: number } {
	let best = 1e9, bs = 0;
	for (let i = 0; i < STREAM.length - 1; i++) {
		const [ax, az] = STREAM[i], [bx, bz] = STREAM[i + 1];
		const ex = bx - ax, ez = bz - az;
		const t = clamp(((x - ax) * ex + (z - az) * ez) / (ex * ex + ez * ez));
		const d = Math.hypot(x - ax - ex * t, z - az - ez * t);
		if (d < best) {
			best = d;
			bs = (i + t) / (STREAM.length - 1);
		}
	}
	return { d: best, s: bs };
}

/** Where the stream leaves the island, and the direction it falls in. */
export const WATERFALL = (() => {
	const r = edgeRadius(STREAM_ANGLE);
	return {
		x: Math.cos(STREAM_ANGLE) * r, z: Math.sin(STREAM_ANGLE) * r,
		dx: Math.cos(STREAM_ANGLE), dz: Math.sin(STREAM_ANGLE), width: 2.6
	};
})();

/**
 * Where the footpath crosses the stream: found from the two, not written down. The bridge stands at the stream's
 * sample nearest to the path as it was first laid out, square across the stream; `half` is half its span (bank to
 * bank with a little to spare), and (ax, az), (bx, bz) are its two landings, the first on the house's side.
 */
export const BRIDGE_SITE = (() => {
	const rough: [number, number][] = [[19.6, 4.6], [16.9, 10.2], [13.4, 13.6], [9.2, 17.6]];
	let best = 1e9, at = 0;
	for (let i = 2; i < STREAM.length - 2; i++)
		for (let k = 0; k < rough.length - 1; k++) {
			const [ax, az] = rough[k], [bx, bz] = rough[k + 1];
			const ex = bx - ax, ez = bz - az;
			const t = clamp(((STREAM[i][0] - ax) * ex + (STREAM[i][1] - az) * ez) / (ex * ex + ez * ez));
			const d = Math.hypot(STREAM[i][0] - ax - ex * t, STREAM[i][1] - az - ez * t);
			if (d < best) [best, at] = [d, i];
		}
	const [x, z] = STREAM[at];
	const tx = STREAM[at + 1][0] - STREAM[at - 1][0], tz = STREAM[at + 1][1] - STREAM[at - 1][1], tl = Math.hypot(tx, tz);
	// Across the stream, pointing to the house's side (the house is to the north-east of the stream).
	let nx = tz / tl, nz = -tx / tl;
	if (nx * (HOUSE.x - x) + nz * (HOUSE.z - z) < 0) [nx, nz] = [-nx, -nz];
	const half = 3.3;
	// The deck's local +X is (cos yaw, -sin yaw) in the world (mesh.ts placement): make that the crossing direction.
	return { x, z, nx, nz, yaw: Math.atan2(-nz, nx), half, ax: x + nx * (half + 0.5), az: z + nz * (half + 0.5), bx: x - nx * (half + 0.5), bz: z - nz * (half + 0.5) };
})();

/** The footpath: from the house's step along the shore, over the stream's bridge, to the stones before the torii. */
export const PATH: [number, number][] = [
	[24.6, -7], [21.5, -1.5], [19.9, 4.2],
	[BRIDGE_SITE.ax + BRIDGE_SITE.nx * 2.2, BRIDGE_SITE.az + BRIDGE_SITE.nz * 2.2], [BRIDGE_SITE.ax, BRIDGE_SITE.az],
	[BRIDGE_SITE.bx, BRIDGE_SITE.bz], [BRIDGE_SITE.bx - BRIDGE_SITE.nx * 2.2, BRIDGE_SITE.bz - BRIDGE_SITE.nz * 2.2],
	[9.2, 17.6], [4.6, 20.6], [3.0, 21.4]
];
export function pathWeight(x: number, z: number): number {
	let best = 1e9;
	for (const path of [PATH, ...HAMLET_PATHS])
		for (let i = 0; i < path.length - 1; i++) {
			const [ax, az] = path[i], [bx, bz] = path[i + 1];
			const ex = bx - ax, ez = bz - az;
			const t = clamp(((x - ax) * ex + (z - az) * ez) / (ex * ex + ez * ez));
			best = Math.min(best, Math.hypot(x - ax - ex * t, z - az - ez * t));
		}
	return smoothstep(1.25, 0.45, best + 0.35 * (noise2(x * 0.9, z * 0.9) - 0.5));
}

{
	const [x, z] = STREAM[20];
	HAMLET.wheel = { x, z };
}

/** The mill on the stream: the wheel's hub, the yaw that turns its local +X downstream (and +Z into the hut), its size. */
export const MILL = (() => {
	const [x, z] = STREAM[20], [nx, nz] = STREAM[21];
	const l = Math.hypot(nx - x, nz - z), tx = (nx - x) / l, tz = (nz - z) / l;
	return { x, y: 1.22, z, yaw: Math.atan2(-tz, tx), radius: 1.45, width: 0.56, /** rad/s: the bottom moves with the water */ speed: 0.5 };
})();

/** 0..1: on the house's terrace. */
export
function padWeight(x: number, z: number): number {
	// (The terrace reaches further north than south: the dry garden lies behind the house.)
	const qx = Math.abs(x - HOUSE.x) - 7.5, qz = Math.abs(z - (HOUSE.z - 8.5)) - 18.5;
	const d = Math.hypot(Math.max(qx, 0), Math.max(qz, 0)) + Math.min(Math.max(qx, qz), 0);
	return smoothstep(4.5, 0, d);
}

/** The rolling ground before anybody dug or built on it. */
function wildLand(x: number, z: number): number {
	const r = Math.hypot(x, z), theta = Math.atan2(z, x);
	const R = edgeRadius(theta);
	let land = 1.0 + 2.6 * (fbm(x * 0.032 + 3.1, z * 0.032 + 7.7) - 0.36) + 0.45 * (fbm(x * 0.12, z * 0.12, 3) - 0.5);
	const dt2 = (x - TREE.x) ** 2 + (z - TREE.z) ** 2;
	land += 5.2 * Math.exp(-dt2 / (2 * 10.5 * 10.5));
	// A low ridge behind the house and along the north rim.
	land += 2.4 * smoothstep(0.5, 0.92, r / R) * smoothstep(-0.2, 0.7, noise2(theta * 2.2 + 5, 1.5)) ;
	return Math.max(land, 0.4);
}

/** Distance to an axis-aligned rectangle's edge, negative inside. */
export function rectDistance(x: number, z: number, r: { x: number; z: number; hx: number; hz: number }): number {
	const qx = Math.abs(x - r.x) - r.hx, qz = Math.abs(z - r.z) - r.hz;
	return Math.hypot(Math.max(qx, 0), Math.max(qz, 0)) + Math.min(Math.max(qx, qz), 0);
}

// The ground levelled for the farm: the vegetable plots, the farmyard, the well's foot (each at the height the wild
// ground had at its middle), and the paddies' terraces.
let levelled: { d: (x: number, z: number) => number; fade: number; level: number }[] | null = null;
function farmland(x: number, z: number, land: number): number {
	if (x > -8 || x < -52 || z < 4 || z > 48) return land;
	if (!levelled) {
		const round = (c: { x: number; z: number }, radius: number, fade: number) =>
			({ d: (px: number, pz: number) => Math.hypot(px - c.x, pz - c.z) - radius, fade, level: wildLand(c.x, c.z) });
		levelled = [
			// (The two plots meet at a corner, half a metre apart in height: each is levelled a little inside its outline.)
			...HAMLET.plots.map((p) => ({ d: (px: number, pz: number) => rectDistance(px, pz, p) + 0.5, fade: 1.1, level: wildLand(p.x, p.z) })),
			round(HAMLET.farmhouse, 3.8, 2.6), round(HAMLET.well, 0.9, 1.3)
		];
	}
	for (const y of levelled) {
		const w = smoothstep(y.fade, 0, y.d(x, z));
		if (w > 0) land = mix(land, y.level, w);
	}
	// A paddy is a flat bed 12 cm under its water. Where the wild ground stood higher it was dug away down to the
	// bund's foot; where it was lower nothing was filled: there the bund stands on a dry-stone wall (hamlet.ts builds
	// the bunds and walls as meshes: this grid is too coarse for a bank 35 cm wide).
	let h = land;
	for (const p of HAMLET.paddies) {
		const d = rectDistance(x, z, p);
		if (d < 2.6 && land > p.level) h = Math.min(h, mix(land, p.level, smoothstep(2.6, 0.5, d)));
	}
	for (const p of HAMLET.paddies) {
		const d = rectDistance(x, z, p);
		if (d < 0.5) h = mix(h, p.level - 0.17, smoothstep(0.5, 0.1, d));
	}
	return h;
}

/** The island's top. Below 0 is under water (the lake and the stream). */
export function groundHeight(x: number, z: number): number {
	const r = Math.hypot(x, z), theta = Math.atan2(z, x);
	const R = edgeRadius(theta);
	let land = farmland(x, z, wildLand(x, z));
	land = mix(land, HOUSE.pad, padWeight(x, z));

	const t = r - shoreRadius(theta);
	let h: number;
	if (t < 0) h = -3.5 * (1 - Math.exp(t / 5.2)) - 0.18 * noise2(x * 0.35, z * 0.35) * smoothstep(0, -3, t);
	else h = land * smoothstep(0, 6.5, t) + 0.05 * smoothstep(0, 1, t);

	// (Only near the stream's line: this function is called a few million times while the island is made.)
	if (t > -3 && Math.abs(z * Math.cos(STREAM_ANGLE) - x * Math.sin(STREAM_ANGLE)) < 6.5 && x * Math.cos(STREAM_ANGLE) + z * Math.sin(STREAM_ANGLE) > 8) {
		const st = streamAt(x, z);
		const bed = -0.34 - 0.1 * noise2(x * 0.8, z * 0.8);
		const w = smoothstep(2.6, 0.7, st.d);
		if (w > 0) h = mix(h, Math.min(h, bed), w);
	}
	// The rim rounds off.
	const e = smoothstep(R - 2.2, R, r);
	return h - 1.6 * e * e;
}

export function groundNormal(x: number, z: number, e = 0.35): Vec3 {
	const dx = groundHeight(x - e, z) - groundHeight(x + e, z);
	const dz = groundHeight(x, z - e) - groundHeight(x, z + e);
	const l = Math.hypot(dx, 2 * e, dz);
	return [dx / l, (2 * e) / l, dz / l];
}

/** How far the rock hangs below the top at (f = r / R, theta): 0 at the rim, tens of metres under the middle. */
export function undersideDepth(f: number, theta: number): number {
	const x = Math.cos(theta) * f, z = Math.sin(theta) * f;
	const body = Math.pow(Math.max(0, 1 - Math.pow(f, 1.7)), 0.52);
	const ridged = 1 - Math.abs(2 * fbm(x * 2.4 + 11, z * 2.4 + 5, 4) - 1);
	const spikes = Math.pow(noise2(x * 5.5 + 40, z * 5.5 + 13), 3) * 30 + Math.pow(noise2(x * 11 + 7, z * 11 + 71), 4) * 16;
	const core = Math.exp(-((x + 0.08) ** 2 + (z - 0.05) ** 2) / 0.07) * 26;
	return body * (ISLAND_DEPTH * (0.55 + 0.4 * ridged)) + (spikes + core) * Math.min(1, (1 - f) * 2.2);
}

// -- wind --------------------------------------------------------------------------------------------------------------

export const WIND_DIR: [number, number] = [0.86, 0.5];

/** The wind's strength at time t (s), 0..1: a breeze with gusts every dozen seconds or so. */
export function gust(t: number): number {
	const slow = 0.5 + 0.5 * Math.sin(t * 0.11 + 1.3) * Math.sin(t * 0.047 + 0.4);
	const g = Math.max(0, Math.sin(t * 0.53 + 2.0 * Math.sin(t * 0.19))) ** 3;
	const flutter = 0.5 + 0.5 * Math.sin(t * 2.3 + Math.sin(t * 1.1) * 2);
	return clamp(0.16 + 0.34 * slow + 0.5 * g * (0.75 + 0.25 * flutter));
}

// -- the sky's clockwork -------------------------------------------------------------------------------------------------

const norm = (v: Vec3): Vec3 => {
	const l = Math.hypot(v[0], v[1], v[2]) || 1;
	return [v[0] / l, v[1] / l, v[2] / l];
};
const crossv = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dotv = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** Towards the planet's centre: the island keeps one face to it, so it never moves in the island's sky. */
export const PLANET_DIR = norm([0.27, 0.115, -1]);
/** The planet's radius as seen from the island (radians), and its distance in planet radii. */
export const PLANET_DISTANCE = 3.15;
export const PLANET_ANGULAR = Math.asin(1 / PLANET_DISTANCE);
/** The planet's spin axis = the rings' normal, tilted so the rings open towards the island. */
export const RING_NORMAL = norm([0.1, 0.9, 0.42]); // the island rides 16 degrees above the ring plane

// The sun turns around the orbit's axis: opposite the planet at phase 0, high in the east a quarter later, behind
// the planet at half (an eclipse), under the island at three quarters.
const U: Vec3 = [-PLANET_DIR[0], -PLANET_DIR[1], -PLANET_DIR[2]];
const W: Vec3 = (() => {
	const w: Vec3 = [0.74, 0.64, 0.2];
	const k = dotv(w, U);
	return norm([w[0] - U[0] * k, w[1] - U[1] * k, w[2] - U[2] * k]);
})();
const AXIS = crossv(U, W);
const SUN_TILT = 0.25;

/** One trip around the planet, in seconds. */
export const ORBIT_PERIOD = 960;
/** Where the demo starts: golden-hour dusk, the star low beside the planet, the lamps just coming on. */
export const START_PHASE = 0.452;

/** The local star: a K-type dwarf of about 4800 K, pale orange-white, 1.3 degrees across in the island's sky. */
export const STAR = {
	/** Its angular radius (radians). */
	angular: 0.0113,
	/** Its light's colour (linear RGB; the camera's white point sits half way between the star's and daylight's). */
	color: [1.0, 0.845, 0.66] as Vec3,
	/** The key light's strength on a surface facing it (irradiance / pi). */
	strength: 3.1
};

// The demo's clock does not turn the orbit evenly: the long bright day would be most of it. `phase` (0..1, what the
// clock advances and the UI shows) is mapped to the orbit's angle through these points, (phase, turn), so that the
// day passes quickly and the hours around it are long: the star sliding behind the planet, the golden dusk after
// it comes out low on the other side, the night, the dawn. Between the points a monotone cubic, so the star never
// stops or runs backwards.
const CLOCK: [number, number][] = [
	[0, 0], [0.05, 0.03],       // dawn's last light
	[0.27, 0.44],               // the day
	[0.33, 0.467],              // towards the planet's limb
	[0.41, 0.535],              // behind the planet: the eclipse
	[0.57, 0.6],                // out again, low and red: dusk, until it sets
	[0.95, 0.96],               // night
	[1, 1]                      // dawn
];
const CLOCK_SLOPES = (() => {
	const n = CLOCK.length - 1;
	const d = Array.from({ length: n }, (_, i) => (CLOCK[i + 1][1] - CLOCK[i][1]) / (CLOCK[i + 1][0] - CLOCK[i][0]));
	// (Fritsch and Carlson: the harmonic mean of the two neighbouring slopes keeps the curve monotone. The curve wraps.)
	return Array.from({ length: n + 1 }, (_, i) => {
		const a = d[(i + n - 1) % n], b = d[i % n];
		return (2 * a * b) / (a + b);
	});
})();
/** The orbit's angle in turns at a phase of the demo's clock. */
export function orbitTurn(phase: number): number {
	const whole = Math.floor(phase), p = phase - whole;
	let i = 0;
	while (i < CLOCK.length - 2 && p >= CLOCK[i + 1][0]) i++;
	const [p0, y0] = CLOCK[i], [p1, y1] = CLOCK[i + 1];
	const h = p1 - p0, t = (p - p0) / h, t2 = t * t, t3 = t2 * t;
	return whole + (2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + t) * h * CLOCK_SLOPES[i] + (-2 * t3 + 3 * t2) * y1 + (t3 - t2) * h * CLOCK_SLOPES[i + 1];
}

export interface Ephemeris {
	phase: number;
	sun: Vec3;
	/** 0 (the sun is behind the planet) .. 1. */
	sunVisible: number;
	/** How red the planet's air makes the sun near its limb, 0..1. */
	sunset: number;
	/** 1 while the sun is above the island's horizon, 0 at night (smooth). */
	daylight: number;
	/** How much of the planet's lit face the island sees, 0..1. */
	planetPhase: number;
	/** Rows of the matrix from the island's frame to the stars' frame. */
	skyRotation: [Vec3, Vec3, Vec3];
}

export function ephemeris(phase: number): Ephemeris {
	const a = orbitTurn(phase) * TAU;
	const c = Math.cos(a) * Math.cos(SUN_TILT), s = Math.sin(a) * Math.cos(SUN_TILT), k = Math.sin(SUN_TILT);
	const sun = norm([U[0] * c + W[0] * s + AXIS[0] * k, U[1] * c + W[1] * s + AXIS[1] * k, U[2] * c + W[2] * s + AXIS[2] * k]);
	const angle = Math.acos(clamp(dotv(sun, PLANET_DIR), -1, 1));
	// (The disc slides behind the limb: from all of it to none over its own width.)
	const sunVisible = smoothstep(PLANET_ANGULAR - STAR.angular, PLANET_ANGULAR + STAR.angular * 1.3, angle);
	const sunset = 1 - smoothstep(PLANET_ANGULAR, PLANET_ANGULAR + 0.16, angle);
	const daylight = smoothstep(-0.1, 0.16, sun[1]) * (0.15 + 0.85 * sunVisible);
	const planetPhase = 0.5 * (1 - dotv(sun, PLANET_DIR));
	// Rotation by -a around AXIS (Rodrigues), as rows.
	const ca = Math.cos(-a), sa = Math.sin(-a), [x, y, z] = AXIS;
	const skyRotation: [Vec3, Vec3, Vec3] = [
		[ca + x * x * (1 - ca), x * y * (1 - ca) - z * sa, x * z * (1 - ca) + y * sa],
		[y * x * (1 - ca) + z * sa, ca + y * y * (1 - ca), y * z * (1 - ca) - x * sa],
		[z * x * (1 - ca) - y * sa, z * y * (1 - ca) + x * sa, ca + z * z * (1 - ca)]
	];
	return { phase, sun, sunVisible, sunset, daylight, planetPhase, skyRotation };
}
