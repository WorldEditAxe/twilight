// What moves on a schedule, as functions of the scene's time: the renderer draws it and the soundscape plays it from
// the same numbers, so the train is heard where it is seen.

export type Vec3 = [number, number, number];

/** The elevated line crosses the alley along X, above the cross street. A train every 42 seconds, 20 m/s. */
export const TRAIN = { z: 0, y: 10.4, period: 42, speed: 20, from: -170, length: 80, pass: 17 } as const;

/** The X of the middle of the train at scene time `t`, or null while no train is on the viaduct. */
export function trainX(t: number): number | null {
	const tau = ((t % TRAIN.period) + TRAIN.period) % TRAIN.period;
	return tau < TRAIN.pass ? TRAIN.from + TRAIN.speed * tau : null;
}

/** Where things that sound are, in metres (X across the alley, Y up, Z along it). The scene fills this in. */
export interface SoundMap {
	/** Metal awnings the rain drums on. */
	awnings: Vec3[];
	/** Where water drips into puddles. */
	drips: Vec3[];
	/** Neon transformers and buzzing tubes. */
	transformers: Vec3[];
	/** Doors of bars with music behind them. */
	bars: Vec3[];
	vending: Vec3[];
	/** Steam vents (a soft hiss). */
	vents: Vec3[];
}

/** A stand-in map (the offline measurement uses it; the live demo passes the scene's own). */
export const DEFAULT_SOUND_MAP: SoundMap = {
	awnings: [[-2.8, 3.0, 6], [2.9, 3.1, -9], [-2.7, 2.9, -22]],
	drips: [[-2.4, 0, 3], [2.2, 0, -6], [-1.8, 0, -15], [2.5, 0, 12]],
	transformers: [[2.9, 4.5, 2], [-3.0, 5.5, -12], [3.0, 3.8, -26]],
	bars: [[-3.1, 1.2, -7], [3.1, 1.2, -19]],
	vending: [[2.7, 1.0, 5], [-2.7, 1.0, -11]],
	vents: [[1.2, 0.1, -4], [-1.0, 0.1, -17]]
};

/** The things that move as a whole: the train (0), three cars on the cross street (1-3), four craft overhead (4-7).
 *  Each is an offset and a yaw at scene time `t`; the shaders move their instances, the lights follow. */
export const MOVERS = 12;
export function moverAt(index: number, t: number): [number, number, number, number] {
	if (index === 0) {
		const x = trainX(t);
		return x === null ? [0, -1000, 0, 0] : [x, 0, TRAIN.z, 0];
	}
	if (index <= 3) {
		// A car crosses every 19 to 31 seconds, alternating directions and lanes.
		const k = index - 1, period = 19 + k * 6, tau = (((t + k * 7.3) % period) + period) % period;
		const dir = k % 2 === 0 ? 1 : -1, x = (-95 + tau * 11.5) * dir;
		return tau * 11.5 > 190 ? [0, -1000, 0, 0] : [x, 0, dir > 0 ? 1.5 : -1.5, dir > 0 ? 0 : Math.PI];
	}
	if (index <= 7) {
		// Craft fly long ovals between the towers, each at its own height.
		const k = index - 4, a = t * (0.05 + k * 0.011) * (k % 2 ? -1 : 1) + k * 1.9;
		const rx = 46 + k * 22, rz = 120 - k * 17;
		const x = Math.cos(a) * rx + (k - 1.5) * 9, z = Math.sin(a) * rz;
		const vx = -Math.sin(a) * rx * (k % 2 ? -1 : 1), vz = Math.cos(a) * rz * (k % 2 ? -1 : 1);
		return [x, 42 + k * 13 + Math.sin(t * 0.21 + k) * 3, z, Math.atan2(vx, vz)];
	}
	return [0, -1000, 0, 0];
}
