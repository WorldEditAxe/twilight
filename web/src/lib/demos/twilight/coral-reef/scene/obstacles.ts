// What the free camera must not swim through, besides the seabed: the wreck's hull, the ruins' columns and blocks, the
// pier. Each is a ball; a hull or a wall is a row of them. structures.ts fills the list as it builds; camera.ts reads it.

export interface Obstacle {
	x: number;
	y: number;
	z: number;
	radius: number;
}

export const obstacles: Obstacle[] = [];
