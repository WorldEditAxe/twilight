// The river's surface: a ribbon of triangles that follows the centre line, as wide as the river, level across and
// stepping down with the water (finely where it falls). The shader does the rest: ripples, refraction, reflection, foam.

import { VERTEX_FLOATS, type MeshData } from './gl';
import { channelDepth, fallBend, fallPhase, flowSpeed, riffle, riverHalfWidth, riverX, waterLevel, waterSlope } from './world';
import type { Terrain } from './terrain';
import { RIVER_LENGTH, RIVER_Z0 } from './textures';

export function createWaterMesh(terrain: Terrain): MeshData {
	// Rows along z: close together where the level changes quickly.
	const rows: number[] = [];
	for (let z = RIVER_Z0 + 2; z < RIVER_Z0 + RIVER_LENGTH - 2; ) {
		rows.push(z);
		// Finer where the camera goes, so that the surface can be displaced into waves.
		z += Math.max(0.05, (Math.abs(z) < 165 ? 0.3 : 1.2) / (1 + 14 * waterSlope(z)));
	}
	const COLUMNS = 44;
	const vertices = new Float32Array(rows.length * (COLUMNS + 1) * VERTEX_FLOATS);
	rows.forEach((z, j) => {
		const cx = riverX(z), hw = riverHalfWidth(z) + 0.5, level = waterLevel(z);
		const slope = waterSlope(z), speed = flowSpeed(z);
		// Downstream direction, and the surface's normal where it tilts.
		const dx = (riverX(z + 0.5) - riverX(z - 0.5)), tl = Math.hypot(dx, 1);
		const nl = Math.hypot(slope, 1);
		for (let i = 0; i <= COLUMNS; i++) {
			// The row is one moment of the river's profile; near the falls it is not straight across (fallBend).
			const t = (i / COLUMNS) * 2 - 1, x = cx + t * hw, zv = z + fallBend(t * hw, z);
			const o = (j * (COLUMNS + 1) + i) * VERTEX_FLOATS;
			const depth = Math.abs(z) < 170 ? level - terrain.heightAt(x, zv) : channelDepth(z) * (1 - t * t);
			// The normal's x is always 0, so that slot carries where the water is at a fall (see fallPhase).
			vertices.set([fallPhase(z), 1 / nl, slope / nl, dx / tl, 1 / tl, speed, riffle(z), depth, hw * (1 - Math.abs(t))], o + 3);
			vertices.set([x, level, zv], o);
		}
	});
	const indices = new Uint32Array((rows.length - 1) * COLUMNS * 6);
	let n = 0;
	for (let j = 0; j < rows.length - 1; j++) for (let i = 0; i < COLUMNS; i++) {
		const a = j * (COLUMNS + 1) + i, b = a + 1, c = a + COLUMNS + 1, d = c + 1;
		indices[n++] = a; indices[n++] = c; indices[n++] = b; indices[n++] = b; indices[n++] = c; indices[n++] = d;
	}
	return { vertices, indices };
}
