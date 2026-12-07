// Inside the hamlet's farmhouse (hamlet.ts builds its frame, walls and thatch; the mill's inside is mill.ts): one room
// under smoke-darkened beams.
// The half by the door is the doma, an earthen floor to work on: the clay stove with its two iron pots and the fire
// glowing in its mouths, the water jar, firewood, bales of rice, the great mortar, baskets, the straw hat and the
// sickles on the wall, persimmons drying on strings. The other half is a floor of boards a step up, with two mats, a
// brazier with its kettle, a low table laid for a meal, a chest, the bedding folded away, a paper lantern.
//
// Built in the farmhouse's own frame (x towards its front, where the door is; y from the ground under it), with the
// first island's materials (mesh.ts MAT). Its lamps light only this room (lights.ts `zone`; common.glsl aptZone 11).

import { smooth } from './interiors.ts';
import { addLight } from './lights.ts';
import { MAT, MeshBuilder, addSphere } from './mesh.ts';
import { apply, pole, rbox, rotation, surface, tag, translation, turned, within } from './shapes.ts';
import { tagSurface } from './surfaces.ts';
import { HAMLET, groundHeight, type Vec3 } from './world.ts';

/** The room's two levels above the ground, and where the boards begin (z, the house's frame). */
const DOMA = 0.28, BOARDS = 0.62, SPLIT = 0.1, ZONE = 11;
const FARM = { ...HAMLET.farmhouse, hx: 2.1, hz: 3.0 };

/** The floor inside the farmhouse at (x, z) of the world, or null outside it. */
export function farmFloor(x: number, z: number): number | null {
	const c = Math.cos(FARM.yaw), s = Math.sin(FARM.yaw), dx = x - FARM.x, dz = z - FARM.z;
	const lx = c * dx - s * dz, lz = s * dx + c * dz;
	if (Math.abs(lx) > FARM.hx + 0.05 || Math.abs(lz) > FARM.hz - 0.05) return null;
	return groundHeight(FARM.x, FARM.z) + (lz > SPLIT ? BOARDS : DOMA);
}

/** A variant of a material (cloth colours, raw clay): shapes.ts tag(). */
function as(b: MeshBuilder, variant: number, fn: () => void) {
	const from = b.vertexCount;
	fn();
	tag(b, from, variant);
}

/** An iron pot with a flange (hagama) under a wooden lid, standing in a stove's hole at c. */
function pot(b: MeshBuilder, c: Vec3, r: number) {
	turned(b, c, [[r * 0.75, -0.08], [r * 0.95, 0], [r * 1.3, 0.012], [r * 1.3, 0.03], [r, 0.035], [r * 0.95, 0.11]], 24, MAT.IRON);
	turned(b, [c[0], c[1] + 0.11, c[2]], [[r, 0], [r, 0.035], [0, 0.04]], 24, MAT.FLOOR);
	for (const dz of [-r * 0.4, r * 0.4]) rbox(b, [c[0], c[1] + 0.165, c[2] + dz], r * 0.85, 0.018, 0.022, MAT.WOOD, 0.006);
}

/** A bale of rice in its straw wrapping, lying along z, with its rope bands. */
function bale(b: MeshBuilder, c: Vec3, yaw: number) {
	within(b, [translation(c[0], c[1], c[2]), rotation('y', yaw), rotation('x', Math.PI / 2)], () => {
		turned(b, [0, -0.36, 0], [[0, 0], [0.19, 0.015], [0.235, 0.09], [0.24, 0.36], [0.235, 0.63], [0.19, 0.705], [0, 0.72]], 20, MAT.STRAW, { grainUp: true });
		for (const y of [-0.24, -0.08, 0.08, 0.24]) turned(b, [0, y, 0], [[0.238, -0.012], [0.25, 0], [0.238, 0.012]], 20, MAT.BAMBOO);
	});
}

export function farmInterior(b: MeshBuilder, hx: number, hz: number, TOP: number, solid: (x0: number, x1: number, z0: number, z1: number, top?: number) => void) {
	const X0 = -hx + 0.05, X1 = hx - 0.05, Z0 = -hz + 0.05, Z1 = hz - 0.05, D = DOMA, F = BOARDS;
	// What the floors are, for the sound of footsteps: beaten earth, boards, the two mats.
	const floorIs = (kind: 'dirt' | 'wood' | 'tatami', x0: number, x1: number, z0: number, z1: number) => {
		const c = apply(b.transform, [(x0 + x1) / 2, 0, (z0 + z1) / 2]);
		tagSurface(kind, { x: c[0], z: c[2], hx: (x1 - x0) / 2, hz: (z1 - z0) / 2, yaw: FARM.yaw }, c[1], c[1] + 1.2);
	};
	floorIs('dirt', -hx, hx + 0.3, -hz, SPLIT);
	floorIs('wood', -hx, hx, SPLIT, hz);
	floorIs('tatami', X0 + 0.05, X0 + 1.85, 0.95, 2.75);
	const lamp = (p: Vec3, color: Vec3, range: number, flicker = 0) => addLight({ pos: apply(b.transform, p), color, range, always: 1, flicker, zone: ZONE });
	// The doma's beaten earth; the boarded floor on its sill beam, a stone to step up by, a pair of straw sandals on it.
	as(b, 1, () => b.box([0, D - 0.012, (Z0 + SPLIT) / 2], (X1 - X0) / 2, 0.012, (SPLIT - Z0) / 2, MAT.EARTH, 1, 'y-'));
	rbox(b, [0, F - 0.07, SPLIT + 0.05], (X1 - X0) / 2, 0.07, 0.05, MAT.WOOD, 0.012);
	rbox(b, [0, (D + F - 0.14) / 2, SPLIT + 0.06], (X1 - X0) / 2, (F - 0.14 - D) / 2, 0.02, MAT.WOOD, 0.004, 0.6);
	for (let z = SPLIT + 0.1; z < Z1 - 0.01; z += 0.2) rbox(b, [0, F - 0.02, Math.min(z + 0.1, Z1 - 0.05)], (X1 - X0) / 2, 0.02, 0.098, MAT.FLOOR, 0.004);
	rbox(b, [0.95, D + 0.08, SPLIT - 0.3], 0.38, 0.08, 0.22, MAT.STONE, 0.05, 0.7);
	for (const dx of [-0.07, 0.07]) rbox(b, [0.95 + dx, D + 0.172, SPLIT - 0.3 + dx * 0.3], 0.045, 0.012, 0.12, MAT.STRAW, 0.01);
	// The ceiling: boards on beams, darkened by the stove's smoke.
	for (let z = -2; z <= 2; z++) rbox(b, [0, TOP + 0.02, z * 1.05], hx - 0.05, 0.075, 0.06, MAT.WOOD, 0.012, 1, '', 0.6);
	b.box([0, TOP + 0.11, 0], hx - 0.05, 0.012, hz - 0.05, MAT.WOOD, 0.55, 'y+');
	// The stove (kamado) against the back wall: a block of clay with two pots let into its top and a fire in each mouth.
	const kx = X0 + 0.47, kz = -1.9;
	as(b, 1, () => {
		rbox(b, [kx, D + 0.3, kz], 0.44, 0.3, 0.78, MAT.EARTH, 0.14, 0.75);
		// (a raised collar of clay round each pot's seat, and a low back against the wall)
		for (const dz of [-0.36, 0.36]) turned(b, [kx - 0.02, D + 0.585, kz + dz], [[0.3, 0], [0.285, 0.03], [0.245, 0.032], [0.235, 0.0]], 28, MAT.EARTH);
		rbox(b, [kx - 0.36, D + 0.68, kz], 0.07, 0.09, 0.7, MAT.EARTH, 0.05);
	});
	for (const dz of [-0.36, 0.36]) {
		pot(b, [kx - 0.02, D + 0.6, kz + dz], 0.2);
		b.box([kx + 0.442, D + 0.2, kz + dz], 0.004, 0.11, 0.12, MAT.DARK);
		rbox(b, [kx + 0.4, D + 0.12, kz + dz], 0.03, 0.03, 0.09, MAT.EMBER, 0.02);
		for (let k = 0; k < 3; k++) pole(b, [kx + 0.36, D + 0.14, kz + dz - 0.06 + k * 0.06], [kx + 0.78 + 0.08 * k, D + 0.04, kz + dz - 0.1 + k * 0.1], 0.025, 0.022, 7, MAT.BARK, { capMat: MAT.FLOOR });
	}
	lamp([kx + 0.75, D + 0.3, kz], [1.9, 0.8, 0.25], 3.6, 0.35);
	solid(X0, kx + 0.5, kz - 0.8, kz + 0.8);
	// Firewood stacked beside it; the water jar with its lid and a bamboo ladle; a shelf over them with bowls and jars.
	for (let row = 0; row < 4; row++) for (let i = 0; i < 5 - (row % 2); i++) pole(b, [X0 + 0.08, D + 0.07 + row * 0.11, -2.9 + (i + (row % 2) * 0.5) * 0.12 + 0.06], [X0 + 0.7, D + 0.07 + row * 0.11, -2.9 + (i + (row % 2) * 0.5) * 0.12 + 0.06], 0.055, 0.05, 8, MAT.BARK, { capMat: MAT.FLOOR });
	const jx = X0 + 0.42, jz = -0.6;
	turned(b, [jx, D, jz], [[0.16, 0], [0.3, 0.14], [0.33, 0.34], [0.26, 0.52], [0.22, 0.56], [0.24, 0.6], [0.2, 0.6], [0.18, 0.56]], 26, MAT.BLACK);
	turned(b, [jx, D + 0.6, jz], [[0, 0.02], [0.25, 0.02], [0.25, 0], [0, 0]], 22, MAT.FLOOR, { from: 0, to: Math.PI });
	(() => {
		// (the ladle: a cup cut from a joint of bamboo, its handle let through the cup's wall and pegged)
		pole(b, [jx + 0.0, D + 0.635, jz + 0.0], [jx + 0.48, D + 0.75, jz + 0.2], 0.009, 0.009, 12, MAT.BAMBOO);
		turned(b, [jx + 0.04, D + 0.6, jz + 0.02], [[0.045, 0], [0.05, 0.07], [0.045, 0.07], [0.04, 0.008], [0, 0.006]], 24, MAT.BAMBOO);
		pole(b, [jx + 0.04, D + 0.668, jz - 0.035], [jx + 0.04, D + 0.668, jz + 0.075], 0.003, 0.003, 5, MAT.WOOD);
	})();
	solid(X0, jx + 0.34, jz - 0.34, jz + 0.34);
	rbox(b, [X0 + 0.13, 1.5, -0.9], 0.13, 0.014, 0.8, MAT.FLOOR, 0.005);
	for (const z of [-1.6, -0.2]) rbox(b, [X0 + 0.1, 1.4, z], 0.1, 0.09, 0.015, MAT.WOOD, 0.004);
	for (let k = 0; k < 6; k++) {
		const z = -1.55 + k * 0.26;
		if (k % 3 === 2) turned(b, [X0 + 0.13, 1.514, z], [[0.05, 0], [0.075, 0.05], [0.07, 0.13], [0.04, 0.16], [0.045, 0.18]], 16, k === 2 ? MAT.BLACK : MAT.STONE);
		else turned(b, [X0 + 0.13, 1.514, z], [[0.03, 0], [0.035, 0.008], [0.065, 0.05], [0.06, 0.05], [0.03, 0.014]], 16, k % 2 ? MAT.VERMILION : MAT.BLACK);
	}
	// Five bales of rice in the corner by the door; the mortar and its mallet; baskets of persimmons and yuzu.
	for (const [x, y, z] of [[1.72, 0.24, -2.5], [1.2, 0.24, -2.5], [0.68, 0.24, -2.5], [1.46, 0.66, -2.5], [0.94, 0.66, -2.5]]) bale(b, [x, D + y, z], 0);
	solid(0.42, X1, -2.9, -2.1);
	// (The mortar: a length of trunk waisted with the adze and hollowed, round in its height as in its girth; an iron
	// hoop driven on below the rim, the rim itself worn smooth.)
	turned(b, [-0.75, D, -1.25], [[0, 0], [0.24, 0], [0.262, 0.012], ...smooth([[0.27, 0.03], [0.275, 0.09], [0.25, 0.18], [0.232, 0.27], [0.25, 0.37], [0.285, 0.45], [0.3, 0.5]], 5).slice(1),
		[0.3, 0.515], [0.29, 0.53], [0.262, 0.535], [0.24, 0.525], ...smooth([[0.225, 0.5], [0.19, 0.42], [0.13, 0.36], [0.06, 0.335], [0, 0.33]], 4)], 64, MAT.WOOD, { grainUp: true, crease: 0.5 });
	turned(b, [-0.75, D + 0.455, -1.25], [[0.288, -0.016], [0.294, -0.014], [0.3, 0.014], [0.296, 0.016]], 64, MAT.IRON);
	pole(b, [-0.7, D + 0.42, -1.2], [-0.2, D + 1.0, -0.72], 0.022, 0.02, 8, MAT.WOOD);
	within(b, [translation(-0.72, D + 0.4, -1.22), rotation('y', -0.75), rotation('z', 0.86)], () => {
		// (the mallet's head: a log, rounded, bound with an iron ring at each end)
		pole(b, [-0.27, 0, 0], [0.27, 0, 0], 0.07, 0.075, 24, MAT.WOOD, { capMat: MAT.FLOOR });
		for (const x of [-0.22, 0.22]) pole(b, [x - 0.012, 0, 0], [x + 0.012, 0, 0], 0.078, 0.078, 24, MAT.IRON, { caps: false });
	});
	solid(-1.06, -0.44, -1.56, -0.94);
	for (const [x, z, fruit, n] of [[1.55, -1.75, 0, 9], [1.1, -1.6, 3, 7]] as const) {
		turned(b, [x, D, z], [[0.14, 0], [0.2, 0.05], [0.22, 0.13], [0.215, 0.13], [0.19, 0.055], [0, 0.03]], 20, MAT.BAMBOO);
		as(b, fruit, () => { for (let k = 0; k < n; k++) addSphere(b, [x + Math.cos(k * 2.4) * (k < 6 ? 0.1 : 0.04), D + (k < 6 ? 0.1 : 0.16), z + Math.sin(k * 2.4) * (k < 6 ? 0.1 : 0.04)], 0.045, 0.04, 0.045, MAT.FRUIT, 2); });
	}
	// On the end wall: a straw hat, two sickles, a hoe in the corner. Under the beams a pole of persimmons drying.
	within(b, [translation(-0.3, 1.55, Z0 + 0.06), rotation('x', Math.PI / 2 - 0.12)], () => {
		// (the hat: a shallow cone of sedge with a bound rim, its inner ring and the chin cord hanging from it)
		turned(b, [0, 0, 0], [[0.34, 0], [0.2, 0.06], [0.03, 0.15], [0, 0.155]], 32, MAT.STRAW, { grainUp: true });
		turned(b, [0, 0, 0], [[0.335, -0.006], [0.348, 0], [0.335, 0.008]], 32, MAT.BAMBOO);
		turned(b, [0, 0.012, 0], [[0.09, 0], [0.1, -0.012], [0.11, 0]], 24, MAT.BAMBOO);
		b.tube([[0.09, 0.0, 0], [0.12, -0.03, 0.2], [0, -0.05, 0.42], [-0.12, -0.03, 0.2], [-0.09, 0.0, 0]], [0.003, 0.003, 0.003, 0.003, 0.003], 5, MAT.STRAW);
	});
	for (const x of [0.5, 0.82]) {
		pole(b, [x, 1.25, Z0 + 0.04], [x, 1.62, Z0 + 0.04], 0.014, 0.012, 7, MAT.WOOD);
		b.tube(Array.from({ length: 7 }, (_, i) => [x + 0.16 * Math.sin((i / 6) * 2.2), 1.62 + 0.13 * (1 - Math.cos((i / 6) * 2.2)), Z0 + 0.04] as Vec3), [0.012, 0.014, 0.014, 0.013, 0.011, 0.008, 0.003], 5, MAT.IRON);
	}
	pole(b, [X1 - 0.12, D, Z0 + 0.1], [X1 - 0.2, 1.65, Z0 + 0.3], 0.017, 0.015, 7, MAT.WOOD);
	within(b, [translation(X1 - 0.12, D + 0.02, Z0 + 0.1), rotation('y', 0.5)], () => rbox(b, [0.08, 0.02, 0], 0.1, 0.008, 0.07, MAT.IRON, 0.003));
	pole(b, [X0 + 0.12, TOP - 0.2, -2.62], [-0.9, TOP - 0.2, -2.62], 0.016, 0.016, 8, MAT.BAMBOO);
	for (let k = 0; k < 5; k++) {
		const x = X0 + 0.22 + k * 0.2, len = 0.42 + 0.1 * Math.sin(k * 2.3);
		pole(b, [x, TOP - 0.2, -2.62], [x, TOP - 0.2 - len, -2.62], 0.003, 0.003, 4, MAT.STRAW);
		as(b, 0, () => { for (let i = 0; i < 5; i++) addSphere(b, [x + (i % 2 ? 0.014 : -0.014), TOP - 0.27 - (len - 0.08) * (i / 4), -2.62 + (i % 2 ? -0.01 : 0.01)], 0.024, 0.03, 0.024, MAT.FRUIT, 2); });
		for (let i = 0; i < 5; i++) turned(b, [x + (i % 2 ? 0.014 : -0.014), TOP - 0.27 - (len - 0.08) * (i / 4) + 0.027, -2.62 + (i % 2 ? -0.01 : 0.01)], [[0.016, 0], [0.011, 0.004], [0.003, 0.006], [0.003, 0.014]], 12, MAT.BARK);
	}
	// The boarded half: two mats with a low table on them, laid; a brazier with its kettle; a chest, the bedding folded
	// on it; a paper lantern; a scroll on the end wall.
	for (const k of [0, 1]) {
		const xc = X0 + 0.5 + k * 0.9;
		rbox(b, [xc, F + 0.025, 1.85], 0.448, 0.025, 0.9, MAT.TATAMI, 0.006);
		as(b, 2, () => { for (const s of [-1, 1]) b.box([xc + s * 0.428, F + 0.0508, 1.85], 0.018, 0.0006, 0.898, MAT.CLOTH); });
	}
	const tx = X0 + 0.95, tz = 1.7, ty = F + 0.05;
	turned(b, [tx, ty + 0.25, tz], [[0, 0], [0.36, 0], [0.37, 0.012], [0.37, 0.028], [0.36, 0.035], [0, 0.035]], 32, MAT.WOOD, { grainUp: true });
	for (let k = 0; k < 4; k++) pole(b, [tx + Math.cos(k * 1.571 + 0.785) * 0.26, ty, tz + Math.sin(k * 1.571 + 0.785) * 0.26], [tx + Math.cos(k * 1.571 + 0.785) * 0.24, ty + 0.25, tz + Math.sin(k * 1.571 + 0.785) * 0.24], 0.018, 0.022, 8, MAT.WOOD);
	for (const [dx, dz, m] of [[-0.16, -0.1, MAT.VERMILION], [0.14, 0.12, MAT.BLACK], [0.16, -0.14, MAT.BLACK]] as const) turned(b, [tx + dx, ty + 0.286, tz + dz], [[0.028, 0], [0.033, 0.008], [0.06, 0.045], [0.056, 0.045], [0.03, 0.014], [0, 0.012]], 16, m);
	(() => {
		// (the teapot: its body, a lid with a knob, a spout, a bail of cane)
		turned(b, [tx - 0.05, ty + 0.286, tz + 0.14], [[0.04, 0], [0.07, 0.03], [0.07, 0.06], [0.045, 0.088], [0.04, 0.09]], 24, MAT.IRON);
		turned(b, [tx - 0.05, ty + 0.376, tz + 0.14], [[0.042, 0], [0.03, 0.008], [0.01, 0.01], [0.013, 0.022], [0, 0.024]], 24, MAT.IRON);
		pole(b, [tx + 0.01, ty + 0.33, tz + 0.14], [tx + 0.06, ty + 0.365, tz + 0.14], 0.012, 0.007, 12, MAT.IRON);
		b.tube([[tx - 0.05, ty + 0.37, tz + 0.1], [tx - 0.05, ty + 0.43, tz + 0.115], [tx - 0.05, ty + 0.45, tz + 0.14], [tx - 0.05, ty + 0.43, tz + 0.165], [tx - 0.05, ty + 0.37, tz + 0.18]], [0.004, 0.004, 0.004, 0.004, 0.004], 5, MAT.BAMBOO);
	})();
	for (const dz of [-0.008, 0.008]) pole(b, [tx - 0.04, ty + 0.29, tz - 0.2 + dz], [tx + 0.17, ty + 0.29, tz - 0.22 + dz * 0.3], 0.003, 0.003, 5, MAT.BLACK);
	solid(tx - 0.37, tx + 0.37, tz - 0.37, tz + 0.37);
	for (const [cxx, czz, v] of [[tx - 0.02, tz + 0.72, 0], [tx + 0.72, tz - 0.05, 1]])
		as(b, v, () => {
			// (a zabuton: two squares of cloth sewn round their edge over wadding, tufted in the middle)
			const full = (x: number, z: number) => Math.sqrt(Math.max(0, 1 - Math.pow(Math.abs(x), 5)) * Math.max(0, 1 - Math.pow(Math.abs(z), 5))) * (1 - 0.25 * Math.exp(-(x * x + z * z) * 30));
			for (const side of [1, -0.5]) surface(b, 10, 10, (u, w) => [cxx + (u * 2 - 1) * 0.27, ty + 0.03 + side * 0.035 * full(u * 2 - 1, w * 2 - 1), czz + (w * 2 - 1) * 0.27], MAT.CLOTH, { flip: side > 0, uv: (u, w) => [u * 0.54, w * 0.54] });
			addSphere(b, [cxx, ty + 0.057, czz], 0.01, 0.004, 0.01, MAT.CLOTH, 2);
		});
	const bx0 = 0.75, bz0 = 1.15;
	// (The brazier: a bowl thrown on the wheel, on a turned foot, with a rolled rim; glazed black, crazed with use.)
	turned(b, [bx0, F, bz0], [[0, 0.004], [0.13, 0.004], [0.15, 0], [0.165, 0.004], ...smooth([[0.17, 0.02], [0.2, 0.035], [0.25, 0.09], [0.272, 0.16], [0.268, 0.215], [0.256, 0.238]], 5).slice(1),
		[0.258, 0.25], [0.25, 0.258], [0.238, 0.256], [0.232, 0.246], ...smooth([[0.232, 0.24], [0.238, 0.19], [0.22, 0.12], [0.16, 0.08]], 4)], 64, MAT.BLACK, { crease: 0.5 });
	turned(b, [bx0, F + 0.19, bz0], [[0, 0.004], [0.225, 0]], 24, MAT.ASH);
	for (let k = 0; k < 5; k++) rbox(b, [bx0 + Math.cos(k * 1.3) * 0.045, F + 0.205, bz0 + Math.sin(k * 1.3) * 0.045], 0.03, 0.016, 0.02, MAT.EMBER, 0.012);
	for (let k = 0; k < 3; k++) pole(b, [bx0 + Math.cos(k * 2.094) * 0.13, F + 0.19, bz0 + Math.sin(k * 2.094) * 0.13], [bx0 + Math.cos(k * 2.094) * 0.09, F + 0.3, bz0 + Math.sin(k * 2.094) * 0.09], 0.006, 0.006, 5, MAT.IRON);
	turned(b, [bx0, F + 0.3, bz0], [[0.05, 0], [0.105, 0.03], [0.115, 0.07], [0.07, 0.115], [0.065, 0.12], [0.02, 0.125], [0.022, 0.14], [0, 0.142]], 22, MAT.IRON);
	b.tube([[bx0 - 0.09, F + 0.4, bz0], [bx0 - 0.07, F + 0.5, bz0], [bx0, F + 0.53, bz0], [bx0 + 0.07, F + 0.5, bz0], [bx0 + 0.09, F + 0.4, bz0]], [0.005, 0.005, 0.005, 0.005, 0.005], 5, MAT.IRON);
	b.tube([[bx0 + 0.1, F + 0.37, bz0], [bx0 + 0.16, F + 0.41, bz0], [bx0 + 0.19, F + 0.45, bz0]], [0.016, 0.011, 0.008], 6, MAT.IRON);
	solid(bx0 - 0.27, bx0 + 0.27, bz0 - 0.27, bz0 + 0.27);
	// (the chest)
	const cx = 1.25, cz = Z1 - 0.26;
	rbox(b, [cx, F + 0.42, cz], 0.6, 0.42, 0.22, MAT.WOOD, 0.01, 0.8);
	for (let r = 0; r < 3; r++) for (const s of [-1, 1]) {
		rbox(b, [cx + s * 0.295, F + 0.16 + r * 0.26, cz - 0.222], 0.285, 0.118, 0.008, MAT.FLOOR, 0.004);
		rbox(b, [cx + s * 0.295, F + 0.16 + r * 0.26, cz - 0.234], 0.05, 0.01, 0.008, MAT.IRON, 0.003);
	}
	for (const s of [-1, 1]) for (const y of [0.03, 0.81]) rbox(b, [cx + s * 0.585, F + y, cz - 0.225], 0.022, 0.022, 0.003, MAT.IRON, 0.002);
	[4, 0, 4, 3].forEach((v, k) => as(b, v, () => rbox(b, [cx + 0.02 * Math.sin(k * 2), F + 0.885 + k * 0.085, cz], 0.5 - 0.02 * k, 0.04, 0.2, MAT.CLOTH, 0.036)));
	solid(cx - 0.6, cx + 0.6, cz - 0.24, Z1);
	// (the lantern: paper in a black frame, lit)
	const lx = X1 - 0.3, lz = 2.0;
	for (const [dx, dz] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) rbox(b, [lx + dx * 0.11, F + 0.32, lz + dz * 0.11], 0.008, 0.32, 0.008, MAT.BLACK, 0.003);
	for (const y of [0.08, 0.62]) for (const [dx, dz, hx2, hz2] of [[0, -1, 0.11, 0.007], [0, 1, 0.11, 0.007], [-1, 0, 0.007, 0.11], [1, 0, 0.007, 0.11]]) rbox(b, [lx + dx * 0.11, F + y, lz + dz * 0.11], hx2, 0.008, hz2, MAT.BLACK, 0.003);
	b.box([lx, F + 0.35, lz], 0.103, 0.26, 0.103, MAT.ANDON, 1, 'y-');
	lamp([lx, F + 0.42, lz], [1.5, 0.85, 0.38], 4.2, 0.08);
	solid(lx - 0.13, lx + 0.13, lz - 0.13, lz + 0.13);
	// (the scroll, and a broom leaning by it)
	const sx = -0.2;
	b.quad([sx + 0.2, 0.85, Z1 - 0.012], [sx - 0.2, 0.85, Z1 - 0.012], [sx - 0.2, 2.05, Z1 - 0.012], [sx + 0.2, 2.05, Z1 - 0.012], MAT.SCROLL, [[0, 0], [1, 0], [1, 1], [0, 1]]);
	for (const y of [0.85, 2.05]) pole(b, [sx - 0.23, y, Z1 - 0.018], [sx + 0.23, y, Z1 - 0.018], 0.012, 0.012, 8, MAT.BLACK);
	pole(b, [0.45, F, Z1 - 0.1], [0.38, F + 1.25, Z1 - 0.04], 0.012, 0.011, 7, MAT.BAMBOO);
	within(b, [translation(0.45, F, Z1 - 0.1)], () => surface(b, 8, 3, (u, v) => [(u - 0.5) * (0.06 + 0.3 * (1 - v)), 0.38 * v + 0.01, 0.02 * Math.sin(u * 9) * (1 - v)], MAT.STRAW));
	// The walls: all four stop the walker, but for the doorway in the front.
	solid(-hx - 0.1, -hx + 0.08, -hz, hz);
	solid(-hx, hx, -hz - 0.1, -hz + 0.08);
	solid(-hx, hx, hz - 0.08, hz + 0.1);
	solid(hx - 0.08, hx + 0.1, -hz, -hz / 2 + 0.1);
	solid(hx - 0.08, hx + 0.1, -0.1, hz);
}
