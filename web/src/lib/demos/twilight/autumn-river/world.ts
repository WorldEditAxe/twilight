// The valley as functions: where the river runs, how high its water stands, the shape of the ground. Everything else
// (the terrain mesh, where trees and stones go, the camera's collision, the sound's distances) asks these.
//
// Y is up, metres. The river flows towards +Z; its centre line is x = riverX(z). The low sun stands upstream and a
// little to the left, so looking up the river is looking into the light.

import { clamp, fbm2, mix, noise2, normalize3, smoothstep, type Vec3 } from './math';

/** Unit vector towards the sun: about 15 degrees above the horizon. */
export const SUN_DIRECTION: Vec3 = normalize3([-0.46, 0.25, -0.85]);

/** The stretch of river the visitor can reach (the terrain itself goes on to the horizon). */
export const Z_MIN = -150, Z_MAX = 150;
/** Where the water falls: the cascade's two steps. */
export const FALLS = [
	{ z: -31.0, drop: 1.7, length: 1.0 },
	{ z: -26.4, drop: 1.0, length: 0.75 }
];
/** Riffles: short steeper runs where the water breaks white over stones. */
export const RIFFLES = [
	{ z: -92, drop: 0.5, length: 12 },
	{ z: 22, drop: 0.55, length: 11 },
	{ z: 84, drop: 0.45, length: 10 }
];
const SLOPE = 0.004;
const HEAD = 3.6;

export function riverX(z: number): number {
	return 9.5 * Math.sin(z * 0.031 + 0.4) + 3.6 * Math.sin(z * 0.079 + 2.0);
}

export function riverHalfWidth(z: number): number {
	const pool = Math.exp(-((z + 20) * (z + 20)) / 90);                  // the plunge pool is wider
	return 4.7 + 1.2 * Math.sin(z * 0.047 + 1.0) + 0.7 * Math.sin(z * 0.123) + 2.2 * pool;
}

/** Height of the water surface where the river is at `z`. */
export function waterLevel(z: number): number {
	let h = HEAD - SLOPE * z;
	for (const f of FALLS) h -= f.drop * smoothstep(f.z - f.length / 2, f.z + f.length / 2, z);
	for (const r of RIFFLES) h -= r.drop * smoothstep(r.z - r.length / 2, r.z + r.length / 2, z);
	return h;
}

/** The same without the steps' sharpness: what the banks away from the water follow. */
function valleyLevel(z: number): number {
	let h = HEAD - SLOPE * z;
	for (const f of FALLS) h -= f.drop * smoothstep(f.z - 7, f.z + 9, z);
	for (const r of RIFFLES) h -= r.drop * smoothstep(r.z - 14, r.z + 14, z);
	return h;
}

/** How steeply the water runs down at z (positive number, metres per metre). */
export function waterSlope(z: number): number {
	return (waterLevel(z - 0.25) - waterLevel(z + 0.25)) / 0.5;
}

/** Speed of the current in m/s: slow in the pools, quick in the riffles, fast over the falls. */
export function flowSpeed(z: number): number {
	return 0.55 + Math.min(3.2, waterSlope(z) * 9.0) + 0.5 * riffle(z);
}

/** 0..1: how much white water there is at z (riffles, the falls and the churn below them). */
export function riffle(z: number): number {
	let r = 0;
	for (const f of RIFFLES) r = Math.max(r, smoothstep(f.length * 0.75, f.length * 0.2, Math.abs(z - f.z)));
	return r;
}

/** Depth of the water in the middle of the river at z. */
export function channelDepth(z: number): number {
	let d = 0.55 + 0.18 * Math.sin(z * 0.09 + 0.7) + 0.1 * Math.sin(z * 0.21);
	d = mix(d, 0.22, riffle(z));
	d = mix(d, 0.16, smoothstep(9, 1.5, Math.abs(z + 30.5)) * (z < -25.5 ? 1 : 0));   // the lip and the shelf of the falls
	d += 1.25 * Math.exp(-((z + 21.5) * (z + 21.5)) / 22);                           // the plunge pool
	return d;
}

/** Signed distance from the water's edge: negative in the river, positive on the banks (lateral, not perpendicular). */
export function bankDistance(x: number, z: number): number {
	return Math.abs(x - riverX(z)) - riverHalfWidth(z);
}

/** The falls do not cross the river in a straight line: at offset `s` from the centre line, the water's profile
 *  along z is shifted by this much (only near the falls). */
export function fallBend(s: number, z: number): number {
	let bend = 0;
	for (const f of FALLS) {
		const near = 1 - smoothstep(3, 9, Math.abs(z - f.z));
		// Broad curves, and a ragged edge on them: a lip of broken rock, not a weir.
		if (near > 0) bend += near * (0.75 * Math.sin(s * 0.42 + f.z) + 0.4 * Math.sin(s * 1.1 + 2 * f.z) + 0.07 * s + 0.3 * Math.sin(s * 2.3 + 1.0) + 0.16 * Math.sin(s * 4.9 + 0.5));
	}
	return bend;
}

/** Height of the ground (or the river bed) at (x, z). */
export function groundHeight(x: number, z: number): number {
	const s = x - riverX(z), hw = riverHalfWidth(z), d = Math.abs(s);
	// Near the falls the profile along the river is taken at a shifted z (see fallBend).
	const zw = z - fallBend(Math.max(-hw - 3, Math.min(hw + 3, s)), z) * (1 - smoothstep(hw + 2, hw + 7, d));
	const level = waterLevel(zw);
	// Small bumps everywhere, so neither the bed nor the bank is a ruled surface.
	const bumps = fbm2(x * 0.9 + 3.1, z * 0.9 - 7.7, 3) * 0.07;
	if (d < hw) {
		const t = d / hw;
		const side = fbm2(z * 0.05 + 40, s > 0 ? 3.3 : 9.1, 2);                    // gravel bars: one side shallower
		const profile = Math.pow(1 - t * t, 0.7 + 0.5 * side);
		let bed = level + 0.04 - (channelDepth(zw) + 0.04) * profile + bumps;
		// The falls: a ledge of rock across the river, standing out of the water in teeth; the river goes over between them.
		for (const f of FALLS) {
			const rise = smoothstep(f.z - f.length / 2 - 2.2, f.z - f.length / 2 - 0.3, zw);
			if (rise <= 0 || zw > f.z + f.length) continue;
			const tooth = smoothstep(0.15, 0.75, ledgeTeeth(s, f.z));
			const top = waterLevel(f.z - f.length / 2 - 0.4) + 0.28 + 0.25 * fbm2(x * 1.3, z * 1.3, 2) + 0.2 * tooth;
			const drop = smoothstep(f.z - 0.15, f.z + 0.55, zw);
			bed = mix(bed, mix(top, bed, drop), tooth * rise);
		}
		return bed;
	}
	const e = d - hw;
	const left = s < 0 ? 1 : 0;
	const valley = mix(level, valleyLevel(zw), smoothstep(0, 9, e));
	// The bank: a low gravelly lip, then the forest floor rising gently, then the valley sides.
	const steep = 0.5 + 0.5 * fbm2(z * 0.021 + (left ? 11 : 37), left ? 2.5 : 8.5, 2);  // 0..1 along the river
	let h = valley + 0.04 + 0.42 * smoothstep(0, 1.6 + 2.5 * steep, e) + 0.75 * steep * smoothstep(1.0, 5.0, e);
	h += e * 0.03 + 24 * (1 - Math.exp(-Math.max(0, e - 12) / 85));
	// Rolling forest floor; rougher away from the river.
	h += fbm2(x * 0.045 + 5, z * 0.045 + 9, 4) * Math.min(3.6, e * 0.2);
	h += fbm2(x * 0.19 - 4, z * 0.19 + 2, 3) * Math.min(0.5, e * 0.09);
	// Far hills.
	const far = smoothstep(110, 620, e);
	if (far > 0) {
		const ridge = 1 - Math.abs(fbm2(x * 0.0021 + 1.7, z * 0.0021 + 4.2, 5));
		h += far * (40 + 150 * ridge * ridge + 30 * fbm2(x * 0.006, z * 0.006, 4));
	}
	return h + bumps;
}

/** Across the river at a fall: above 0.15 a tooth of rock stands, below it the water runs. */
export function ledgeTeeth(s: number, seed: number): number {
	return (Math.sin(s * 1.25 + seed) + 0.6 * Math.sin(s * 2.7 + 1.3 * seed) + 0.5 * Math.sin(s * 0.55 + 2 * seed)) / 1.4;
}

/** 0..1: bare rock here (the ledges of the falls and their shoulders on the banks). */
export function rockiness(x: number, z: number): number {
	let r = 0;
	const e = bankDistance(x, z);
	for (const f of FALLS) r = Math.max(r, smoothstep(f.z - 4.5, f.z - 2.2, z) * (1 - smoothstep(f.z + 1.2, f.z + 3.0, z)) * (1 - smoothstep(2.5, 6, e)));
	return r;
}

const CHURN_REACH = 7;

/** Where the water is at a fall: 0 away from them; 0..1 down the fall itself; below it, minus the strength of the
 *  churn (-1 at the foot of the fall, fading to 0 downstream). */
export function fallPhase(z: number): number {
	for (const f of FALLS) {
		const t = (z - (f.z - f.length / 2)) / f.length;
		if (t > 0 && t <= 1) return t;
	}
	// Below a fall the foam is carried on for some metres, thinning (the nearest fall upstream counts).
	let churn = 0;
	for (const f of FALLS) {
		const after = z - (f.z + f.length / 2);
		if (after > 0 && after < CHURN_REACH) churn = Math.max(churn, 1 - after / CHURN_REACH);
	}
	return -churn;
}

/** Height of the water's surface at a point of the river (waterLevel, with the bend of the falls). */
export function surfaceLevel(x: number, z: number): number {
	return waterLevel(z - fallBend(x - riverX(z), z));
}

/** 0..1: how grassy (open, sunlit) the ground is here, against leaf litter under trees. */
export function meadow(x: number, z: number): number {
	const e = bankDistance(x, z);
	const patches = noise2(x * 0.06 + 20, z * 0.06 - 13);
	return smoothstep(0.42, 0.62, patches) * smoothstep(0.6, 2.5, e) * (1 - smoothstep(26, 44, e)) + smoothstep(2.6, 0.9, e) * smoothstep(0.2, 0.7, e) * 0.8;
}

/** Wind, as the shaders compute it too: a slow swell with gusts travelling across the valley. 0..1. */
export function gust(x: number, z: number, t: number): number {
	const a = Math.sin(0.11 * t + x * 0.021 + z * 0.013) * 0.5 + 0.5;
	const b = Math.sin(0.37 * t - x * 0.05 + z * 0.031 + 1.7) * 0.5 + 0.5;
	const c = Math.sin(0.83 * t + x * 0.09 + z * 0.07 + 4.1) * 0.5 + 0.5;
	return clamp(0.15 + 0.55 * a * a + 0.3 * b * c, 0, 1);
}
