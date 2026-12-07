// The light grid and the light volumes (scene/lights.ts), computed off the main thread: the same function on the same
// numbers, so the same result, while the page uploads the street and builds its pipelines.
import { buildLighting } from './lights';
import type { Light } from './world';

self.onmessage = async (event: MessageEvent<Light[]>) => {
	const result = await buildLighting(event.data, async () => {});
	(self as unknown as Worker).postMessage(result, [result.lights.buffer, result.cells.buffer, result.full.buffer, result.far.buffer]);
};
