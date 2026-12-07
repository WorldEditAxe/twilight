// The rooms one can walk into, as zones: the same boxes as common.glsl zoneAt(), for the CPU. A lamp lights its own
// zone (lights.ts); the renderer leaves out what stands in a zone the eye cannot see into (renderer.ts, the scene
// pass) and sorts each zone's lamps into a grid of its own (#makeLights).
//
// 1 flat 101, 4 flat 102, 3 the lobby; 5 flat 201, 2 flat 203, 6 flat 204; 7 flat 301, 8 flat 302 (apartments.ts UNITS,
// by storey and bay). 9 the second island's house downstairs, 10 upstairs. 11 the farmhouse, 12 the konbini, 13 the mill.

import type { Vec3 } from './world.ts';

export const ZONES = 14;
const BLOCK_ZONE = [1, 1, 4, 4, 3, 5, 5, 2, 2, 6, 7, 7, 7, 8, 8];

/** The zone a point is in (0: none). Keep in step with common.glsl zoneAt(). */
export function zoneAt(p: Vec3): number {
	const x = p[0] - 126, y = p[1] - 2, z = p[2] + 34;
	if (x > 2.92 && x < 15.08 && z > 16.12 && z < 20.68) {
		const k = Math.floor(y / 3), h = y - 3 * k;
		if (k < 0 || k > 2 || h < 0.2 || h > 2.95) return 0;
		return BLOCK_ZONE[k * 5 + Math.floor(Math.min(Math.max((x - 2.8) / 2.48, 0), 4))];
	}
	if (x > -16.32 && x < -4.26 && z > -12.32 && z < -4.15) {
		const well = x > -8.8 && x < -7.7 && z > -10.25 && z < -6.15;
		if (y > (well ? 2.9 : 3.42)) return y < 5.76 && x > -15.14 && z > -11.74 ? 10 : 0;
		return y > 0.1 && y < (well ? 2.9 : 3.02) && x < -7.68 && z < -5.58 ? 9 : 0;
	}
	if (x > 6.2 && x < 17.8 && z > -11.8 && z < -4.07 && y > 0.1 && y < 3.3) return 12;
	const fx = p[0] + 36, fy = p[1] - 2.4535, fz = p[2] - 32;
	if (Math.abs(0.8253 * fx + 0.5646 * fz) < 2.06 && Math.abs(-0.5646 * fx + 0.8253 * fz) < 2.96 && fy > 0.2 && fy < 2.5) return 11;
	const mx = p[0] - 32.008, mz = p[2] - 21.7411, mv = -0.48136 * mx + 0.87652 * mz;
	if (Math.abs(0.87652 * mx + 0.48136 * mz) < 1.48 && mv > 1.47 && mv < 5.43 && p[1] > 0.45 && p[1] < 3.72) return 13;
	return 0;
}

/**
 * Whether anything standing wholly inside zone `there` can be in sight of an eye in zone `here`. From the open
 * (0) one sees in through every window. From inside a flat or the lobby the other flats are behind walls and
 * floors with no opening between them; the house's two storeys share a stairwell. Other buildings are across the
 * street, in view through both their windows and ours.
 */
export function zoneInSight(here: number, there: number): boolean {
	if (here === 0 || there === 0 || here === there) return true;
	const block = (zone: number) => zone >= 1 && zone <= 8;
	return !(block(here) && block(there));
}

/**
 * A box (world, axis-aligned) that holds every point of a zone: zoneAt()'s own limits, or, for the two buildings that
 * stand turned (the farmhouse, the mill), the box round them.
 */
export function zoneBox(zone: number): { min: Vec3; max: Vec3 } | null {
	if (zone >= 1 && zone <= 8) {
		const first = BLOCK_ZONE.indexOf(zone), last = BLOCK_ZONE.lastIndexOf(zone), k = Math.floor(first / 5);
		return {
			min: [126 + Math.max(2.92, 2.8 + 2.48 * (first % 5)), 2 + 3 * k + 0.2, -34 + 16.12],
			max: [126 + Math.min(15.08, 2.8 + 2.48 * ((last % 5) + 1)), 2 + 3 * k + 2.95, -34 + 20.68]
		};
	}
	if (zone === 9) return { min: [126 - 16.32, 2.1, -34 - 12.32], max: [126 - 7.68, 2 + 3.02, -34 - 5.58] };
	if (zone === 10) return { min: [126 - 15.14, 2 + 2.9, -34 - 11.74], max: [126 - 4.26, 2 + 5.76, -34 - 4.15] };
	if (zone === 12) return { min: [126 + 6.2, 2.1, -34 - 11.8], max: [126 + 17.8, 2 + 3.3, -34 - 4.07] };
	if (zone === 11) {
		const hx = 0.8253 * 2.06 + 0.5646 * 2.96, hz = 0.5646 * 2.06 + 0.8253 * 2.96;
		return { min: [-36 - hx, 2.4535 + 0.2, 32 - hz], max: [-36 + hx, 2.4535 + 2.5, 32 + hz] };
	}
	if (zone === 13) {
		// (the mill's own frame: x across -1.48..1.48, z into the hut 1.47..5.43, turned by its yaw)
		const c = 0.87652, s = 0.48136, min: Vec3 = [Infinity, 0.45, Infinity], max: Vec3 = [-Infinity, 3.72, -Infinity];
		for (const u of [-1.48, 1.48])
			for (const v of [1.47, 5.43]) {
				const x = 32.008 + c * u - s * v, z = 21.7411 + s * u + c * v;
				min[0] = Math.min(min[0], x); max[0] = Math.max(max[0], x);
				min[2] = Math.min(min[2], z); max[2] = Math.max(max[2], z);
			}
		return { min, max };
	}
	return null;
}
