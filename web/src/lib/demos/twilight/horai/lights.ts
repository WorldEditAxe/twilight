// The registry of local lights: lanterns, street lamps, lit windows, signs. Whoever builds a thing that gives light
// calls addLight() while building it; the renderer reads LIGHTS once everything is built and lights the scene with
// them (clustered: each place only pays for the lights that reach it).

import type { Vec3 } from './world.ts';

export interface LocalLight {
	/** World position (m). */
	pos: Vec3;
	/** Linear RGB times strength: (1, 0.6, 0.3) * 4 is a bright paper lantern, a street lamp is around 12. */
	color: Vec3;
	/** Where its light has faded to nothing (m). Keep it tight: 4 to 7 for lanterns, 10 to 14 for street lamps. */
	range: number;
	/** A spot light: the direction it shines in (unit) and the cosine of its half angle. Omit for a point light. */
	dir?: Vec3;
	cone?: number;
	/**
	 * 0 (default): lit from dusk to dawn. 1: always lit (shops, signs, a hearth). 2: a lamp in a home: on whenever it is
	 * dark outside, off by day, when the room has its light from the windows.
	 */
	always?: number;
	/** How much it flickers, 0..1 (flames). */
	flicker?: number;
	/** Casts shadows whatever its strength (every lamp of a room that is more than a glimmer does anyway: renderer.ts #makeLights). */
	shadow?: boolean;
	/** How large the thing that shines is (its radius, m): what makes its shadows' edges soft. A bulb in a shade by default. */
	size?: number;
	/**
	 * A window, not a lamp: the daylight that comes in through an opening of this many square metres. `pos` is the
	 * middle of the opening (a hand inside the room, clear of the curtains), `dir` points into the room, `color` is
	 * what the glass lets through (1: all of it). It shines as bright as the sky outside it is.
	 */
	window?: number;
	/** Indoors: the room it is in (common.glsl aptZone()). It lights only that room, and nothing outside lights the room. */
	zone?: number;
}

export const LIGHTS: LocalLight[] = [];

export function addLight(light: LocalLight) {
	LIGHTS.push(light);
}
