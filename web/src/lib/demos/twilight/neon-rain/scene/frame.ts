// A wall to build against, and where things are on it. Every building is laid out in the frame of its front wall:
// u runs along the wall, y up, o out of it (negative: into the building).

import type { Vec3 } from './timeline';

/** Local x runs along the wall, z points out of it. */
export interface Frame { ox: number; oz: number; a: number }
/** The rows of a 3x4 instance matrix. */
export type Rows = number[];

export const mat = (x: number, y: number, z: number, yaw = 0, sx = 1, sy = sx, sz = sx): Rows => {
	const c = Math.cos(yaw), s = Math.sin(yaw);
	return [c * sx, 0, s * sz, x, 0, sy, 0, y, -s * sx, 0, c * sz, z];
};
export const at = (f: Frame, u: number, y: number, out: number): Vec3 => {
	const c = Math.cos(f.a), s = Math.sin(f.a);
	return [f.ox + c * u + s * out, y, f.oz - s * u + c * out];
};
export const on = (f: Frame, u: number, y: number, out: number, sx = 1, sy = sx, sz = sx, turn = 0): Rows => {
	const p = at(f, u, y, out);
	return mat(p[0], p[1], p[2], f.a + turn, sx, sy, sz);
};
export const normalOf = (f: Frame): Vec3 => [Math.sin(f.a), 0, Math.cos(f.a)];
/** The frame of the wall `u0` further along. */
export const along = (f: Frame, u0: number): Frame => { const p = at(f, u0, 0, 0); return { ox: p[0], oz: p[2], a: f.a }; };
/** The axis-aligned box between two corners given in a frame (the frames here are all square to the axes). */
export const boxIn = (f: Frame, u0: number, u1: number, o0: number, o1: number, y0: number, y1: number): { min: Vec3; max: Vec3 } => {
	const a = at(f, u0, 0, o0), c = at(f, u1, 0, o1);
	return { min: [Math.min(a[0], c[0]), y0, Math.min(a[2], c[2])], max: [Math.max(a[0], c[0]), y1, Math.max(a[2], c[2])] };
};
