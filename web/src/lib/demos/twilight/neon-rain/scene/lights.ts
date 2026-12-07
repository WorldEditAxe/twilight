// What the lighting pass needs to light a pixel with hundreds of lights without looping over hundreds:
//
//   the grid    the street cut into 2 m cells, each with the list of lights that reach it (strongest first, at most 10),
//               the lights themselves laid out list after list, so that a pixel reads its cell's lights one after another
//               (no index to look up first);
//   the volumes two 3D textures of how much light passes through each cubic metre: `full` (all lights: what the fog
//               shows) and `far` (each light only beyond the reach of its entry in the grid: what surfaces take as
//               ambient light, so that nothing is lost where a light drops off a cell's list).
//
// The signs do not move, so all of this is computed once, here, on the CPU.

import type { Light } from './world';
import type { Vec3 } from './timeline';

export const GRID = { min: [-60, 0, -92] as Vec3, cell: 2, dims: [60, 20, 92] as Vec3, perCell: 20, perCellIndoors: 10 };
export const VOLUME = { min: [-28, 0, -96] as Vec3, size: [56, 48, 192] as Vec3, dims: [56, 48, 192] as Vec3 };
export const LIGHT_FLOATS = 20;

export interface Lighting {
	/** The cells' lists one after another, each entry a light: position and radius, colour and size, direction and
	 *  (1 + cos cone | 0), flicker, indoors (1; 2 + its number among the lamps that cast shadows) and the far corner's y and z of the box it is kept to, then that box's near
	 *  corner and far x (no box: all zero). */
	lights: Float32Array;
	/** [first entry in `lights`, count] per cell. */
	cells: Uint32Array;
	/** RGBA16F texels. */
	full: Uint16Array;
	far: Uint16Array;
	/** Mean light of the whole volume: the glow where it ends. */
	ambient: Vec3;
}

const window_ = (d2: number, r2: number) => (d2 >= r2 ? 0 : (1 - (d2 / r2) ** 2) ** 2);

/** How much of a light goes the way of the unit vector (dx, dy, dz) from it. */
function emission(l: Light, dx: number, dy: number, dz: number): number {
	const facing = dx * l.dir[0] + dy * l.dir[1] + dz * l.dir[2];
	if (l.cone > -1) {
		const t = Math.min(1, Math.max(0, (facing - l.cone) / ((1 - l.cone) * 0.4)));
		return t * t * (3 - 2 * t);
	}
	if (l.dir[0] || l.dir[1] || l.dir[2]) return Math.min(1, Math.max(0, facing * 0.85 + 0.15));
	return 1;
}

const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
/** A float as IEEE half precision (what an RGBA16F texel holds). */
function half(value: number): number {
	f32[0] = value;
	const x = u32[0], sign = (x >>> 16) & 0x8000, exponent = ((x >>> 23) & 0xff) - 112, mantissa = x & 0x7fffff;
	if (exponent <= 0) return exponent < -10 ? sign : sign | ((mantissa | 0x800000) >> (14 - exponent));
	if (exponent >= 31) return sign | 0x7bff;
	return sign | (exponent << 10) | (mantissa >> 13);
}

export async function buildLighting(lights: Light[], breathe: () => Promise<void>): Promise<Lighting> {
	// -- the light buffer -------------------------------------------------------------------------------------------------
	const packed = new Float32Array(Math.max(1, lights.length) * LIGHT_FLOATS);
	lights.forEach((l, i) => {
		const box = l.box;
		packed.set([...l.pos, l.radius, ...l.color, l.size, ...l.dir, l.cone > -1 ? 1 + l.cone : 0, l.flicker, l.indoor ? (l.shadow && l.shadowId !== undefined ? 2 + l.shadowId : 1) : 0, box ? box.max[1] : 0, box ? box.max[2] : 0,
			...(box ? [...box.min, box.max[0]] : [0, 0, 0, 0])], i * LIGHT_FLOATS);
	});

	// -- the grid -------------------------------------------------------------------------------------------------------------
	const [nx, ny, nz] = GRID.dims, cellCount = nx * ny * nz;
	const lists: { light: number; score: number }[][] = new Array(cellCount);
	lights.forEach((l, index) => {
		// (a lamp kept to its room reaches only the cells its room's box touches)
		const from = (k: number) => Math.max(l.pos[k] - l.radius, l.box ? l.box.min[k] : -Infinity), to = (k: number) => Math.min(l.pos[k] + l.radius, l.box ? l.box.max[k] - 1e-3 : Infinity);
		const lo = [0, 1, 2].map((k) => Math.max(0, Math.floor((from(k) - GRID.min[k]) / GRID.cell)));
		const hi = [0, 1, 2].map((k) => Math.min(GRID.dims[k] - 1, Math.floor((to(k) - GRID.min[k]) / GRID.cell)));
		const power = l.color[0] * 0.3 + l.color[1] * 0.6 + l.color[2] * 0.1;
		for (let z = lo[2]; z <= hi[2]; z++) for (let y = lo[1]; y <= hi[1]; y++) for (let x = lo[0]; x <= hi[0]; x++) {
			// The nearest point of the cell to the light: does the light's sphere touch the cell at all?
			const c = [x, y, z];
			let d2 = 0, centre2 = 0;
			for (let k = 0; k < 3; k++) {
				const a = GRID.min[k] + c[k] * GRID.cell, near = Math.max(a, Math.min(a + GRID.cell, l.pos[k]));
				d2 += (near - l.pos[k]) ** 2;
				centre2 += (a + GRID.cell / 2 - l.pos[k]) ** 2;
			}
			if (d2 >= l.radius * l.radius) continue;
			(lists[(z * ny + y) * nx + x] ??= []).push({ light: index, score: (power * window_(centre2 * 0.6, l.radius * l.radius)) / (centre2 + 1) });
		}
	});
	let total = 0;
	for (const list of lists) if (list) {
		list.sort((a, b) => b.score - a.score);
		if (list.length > GRID.perCell) {
			// Too many for one cell. Half of its places go to the lamps of the rooms it touches (each kept to its room: a
			// sign in the street, however bright, must not put out the lamp of the room behind the wall), the rest to
			// the strongest of the others.
			const rooms = list.filter((e) => lights[e.light].box).slice(0, GRID.perCellIndoors), others = list.filter((e) => !lights[e.light].box).slice(0, GRID.perCell - rooms.length);
			list.length = 0;
			list.push(...rooms, ...others);
		}
		total += list.length;
	}
	const cells = new Uint32Array(cellCount * 2), listed = new Float32Array(Math.max(1, total) * LIGHT_FLOATS);
	let cursor = 0;
	for (let i = 0; i < cellCount; i++) {
		const list = lists[i];
		cells[i * 2] = cursor;
		cells[i * 2 + 1] = list ? list.length : 0;
		if (list) for (const entry of list) listed.set(packed.subarray(entry.light * LIGHT_FLOATS, (entry.light + 1) * LIGHT_FLOATS), LIGHT_FLOATS * cursor++);
	}

	// -- the volumes ----------------------------------------------------------------------------------------------------------
	const [vx, vy, vz] = VOLUME.dims, voxels = vx * vy * vz;
	const full = new Float32Array(voxels * 3), far = new Float32Array(voxels * 3);
	const size = [VOLUME.size[0] / vx, VOLUME.size[1] / vy, VOLUME.size[2] / vz];
	for (let index = 0; index < lights.length; index++) {
		if (index % 40 === 39) await breathe();
		const l = lights[index];
		if (l.indoor) continue;          // a shop's lamps light the shop, not the mist over the street
		const power = l.color[0] * 0.3 + l.color[1] * 0.6 + l.color[2] * 0.1;
		const reach = Math.max(l.radius, Math.min(26, 5 + 9 * Math.sqrt(power))), reach2 = reach * reach, r2 = l.radius * l.radius;
		const lo = [0, 1, 2].map((k) => Math.max(0, Math.floor((l.pos[k] - reach - VOLUME.min[k]) / size[k])));
		const hi = [0, 1, 2].map((k) => Math.min(VOLUME.dims[k] - 1, Math.floor((l.pos[k] + reach - VOLUME.min[k]) / size[k])));
		const soft = l.size * l.size + 0.6;
		for (let z = lo[2]; z <= hi[2]; z++) {
			const dz = VOLUME.min[2] + (z + 0.5) * size[2] - l.pos[2];
			for (let y = lo[1]; y <= hi[1]; y++) {
				const dy = VOLUME.min[1] + (y + 0.5) * size[1] - l.pos[1];
				for (let x = lo[0]; x <= hi[0]; x++) {
					const dx = VOLUME.min[0] + (x + 0.5) * size[0] - l.pos[0];
					const d2 = dx * dx + dy * dy + dz * dz;
					if (d2 >= reach2) continue;
					const inv = 1 / Math.sqrt(d2 + 1e-4);
					// (fades to nothing at `reach`, so that no light ends on an edge in the mist)
					const amount = (emission(l, dx * inv, dy * inv, dz * inv) * (1 - d2 / reach2) ** 2) / (d2 + soft);
					const o = ((z * vy + y) * vx + x) * 3, beyond = amount * (1 - window_(d2, r2));
					full[o] += l.color[0] * amount; full[o + 1] += l.color[1] * amount; full[o + 2] += l.color[2] * amount;
					far[o] += l.color[0] * beyond; far[o + 1] += l.color[1] * beyond; far[o + 2] += l.color[2] * beyond;
				}
			}
		}
	}
	await breathe();
	const toHalf = (source: Float32Array): Uint16Array => {
		const out = new Uint16Array(voxels * 4);
		for (let i = 0; i < voxels; i++) {
			out[i * 4] = half(source[i * 3]); out[i * 4 + 1] = half(source[i * 3 + 1]); out[i * 4 + 2] = half(source[i * 3 + 2]); out[i * 4 + 3] = 0x3c00;
		}
		return out;
	};
	const ambient: Vec3 = [0, 0, 0];
	for (let i = 0; i < voxels; i++) for (let k = 0; k < 3; k++) ambient[k] += full[i * 3 + k] / voxels;
	return { lights: listed, cells, full: toHalf(full), far: toHalf(far), ambient };
}
