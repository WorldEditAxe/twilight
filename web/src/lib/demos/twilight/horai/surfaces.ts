// What the ground is made of where somebody walks: the sound of a footstep depends on it (audio.ts), and nothing else
// does. Whoever builds a floor may tag it here while building it, as lamps are registered in lights.ts:
//
//   tagSurface('tatami', { x0, x1, z0, z1 }, y0, y1)        an axis-aligned rectangle of the world, between two heights
//   tagSurface('carpet', { x, z, hx, hz, yaw })             a turned one (as the builder's placement() turns things)
//
// A floor that nobody tags still sounds right in most places: the walker (camera.ts, surfaceUnder) knows the island's
// ground (grass, the paths' trodden earth, the dry garden's gravel, sand at the shore, water in the paddies and the
// shallows) and what the buildings' floors are made of by default. A tag is only needed where that default is wrong:
// a rug on boards, tiles in a bathroom, a doormat. Later tags lie on top of earlier ones.
//
// This file imports nothing, so that any builder can use it without closing an import cycle.

export type Surface =
	| 'grass' | 'gravel' | 'dirt' | 'sand' | 'stone' | 'wood' | 'tatami' | 'tile' | 'concrete' | 'asphalt' | 'metal'
	| 'water' | 'carpet' | 'rubber';

/** A rectangle of floor: world coordinates, either axis-aligned or centred and turned by `yaw` around Y. */
export type SurfaceArea =
	| { x0: number; x1: number; z0: number; z1: number }
	| { x: number; z: number; hx: number; hz: number; yaw?: number };

export interface SurfaceZone {
	surface: Surface;
	area: SurfaceArea;
	/** The heights of the walker's feet it holds for (a storey); omit for any height. */
	y0: number;
	y1: number;
}

export const SURFACE_ZONES: SurfaceZone[] = [];

/** Says what the floor over `area` is made of, for feet between y0 and y1 (world heights; omit: at any height). */
export function tagSurface(surface: Surface, area: SurfaceArea, y0 = -Infinity, y1 = Infinity) {
	SURFACE_ZONES.push({ surface, area, y0, y1 });
}

/** Whether (x, z) lies in an area. */
export function inArea(a: SurfaceArea, x: number, z: number): boolean {
	if ('x0' in a) return x >= Math.min(a.x0, a.x1) && x <= Math.max(a.x0, a.x1) && z >= Math.min(a.z0, a.z1) && z <= Math.max(a.z0, a.z1);
	// (The same frame as a solid box: local +X is the world's (cos yaw, -sin yaw).)
	const c = Math.cos(a.yaw ?? 0), s = Math.sin(a.yaw ?? 0), dx = x - a.x, dz = z - a.z;
	return Math.abs(c * dx - s * dz) <= a.hx && Math.abs(s * dx + c * dz) <= a.hz;
}

/** The surface tagged under feet at (x, y, z) in a list of zones, the last matching one; null where nothing is tagged. */
export function zoneSurface(zones: SurfaceZone[], x: number, y: number, z: number): Surface | null {
	for (let i = zones.length - 1; i >= 0; i--) {
		const zone = zones[i];
		if (y >= zone.y0 - 0.25 && y <= zone.y1 + 0.25 && inArea(zone.area, x, z)) return zone.surface;
	}
	return null;
}
