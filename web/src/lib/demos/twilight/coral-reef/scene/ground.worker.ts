// The parts of the world that are pure data, generated off the page's thread while it grows the corals (which hand
// back functions as well as arrays, so they stay there): the seabed's mesh, its texture for the fish, and the tiling
// textures. The same functions as on the page, so the same numbers; reef.ts falls back to running them itself.

import { terrainMesh, terrainTexture } from './terrain';
import { detailTexture, mazeTexture, normalTexture } from './noise';

export interface GroundRequest {
	terrainCells: number;
}

export interface Ground {
	terrain: ReturnType<typeof terrainMesh>;
	terrainMap: Uint16Array;
	detail: Uint8Array[];
	normals: Uint8Array[];
	maze: Uint8Array[];
}

/** Everything in the order reef.ts used to make it on the page. */
export function makeGround(request: GroundRequest): Ground {
	const terrain = terrainMesh(request.terrainCells);
	const terrainMap = terrainTexture(256);
	const detail = detailTexture(512);
	const normals = normalTexture(512);
	const maze = mazeTexture(256);
	return { terrain, terrainMap, detail, normals, maze };
}

const scope = globalThis as unknown as { WorkerGlobalScope?: unknown; onmessage: unknown; postMessage: (m: unknown, t: Transferable[]) => void };
if (typeof scope.WorkerGlobalScope !== 'undefined') {
	scope.onmessage = (event: MessageEvent<GroundRequest>) => {
		const g = makeGround(event.data);
		const buffers = [g.terrain.vertices, g.terrain.indices, g.terrainMap, ...g.detail, ...g.normals, ...g.maze].map((a) => a.buffer as ArrayBuffer);
		scope.postMessage(g, [...new Set(buffers)]);
	};
}
