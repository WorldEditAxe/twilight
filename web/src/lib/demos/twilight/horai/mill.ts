// Inside the hamlet's mill (hamlet.ts builds the hut around it, hamlet-extra.ts turns what turns).
//
// A water mill is one machine from the stream to the flour. The wheel's axle comes in under the floor and carries the
// pit wheel, a wooden face gear standing in a pit; its cogs drive the wallower, a lantern pinion of staves on an
// upright iron spindle; the spindle goes up through the bed stone, which lies still on the hurst frame, and carries
// the runner stone that turns on it. Grain falls from the hopper down the shoe into the runner's eye, is ground
// between the stones' dressed faces and thrown out at their rim into the meal ring, and runs down the spout into the
// bin. Around the machine: sacks of grain, a spare stone with its dressing freshly cut, the miller's bills, a sieve,
// a shovel, a measure, two lanterns, and flour on everything that faces up (props.frag, the mill's zone).
//
// Everything here is in the mill's frame (world.ts MILL: x downstream, z across the stream into the hut, y the
// world's). What turns is built apart: millPitWheel() into the water wheel's own mesh, buildMillDrive() around the
// spindle. The lamps light only this room (lights.ts `zone`; common.glsl aptZone 13).

import { addLight } from './lights.ts';
import { MAT, MeshBuilder, addSphere } from './mesh.ts';
import { apply, pole, rbox, rotation, rope, surface, tag, translation, turned, turnedPoly, within } from './shapes.ts';
import { tagSurface } from './surfaces.ts';
import { MILL, TAU, noise2, rng, type Vec3 } from './world.ts';

/** The hut: its floor (the platform's top; the boards lie on it), half width, the two walls across the stream, the eaves. */
export const HUT = { floor: 1.42, hx: 1.5, z0: 1.45, z1: 5.45, top: 1.42 + 2.3, boards: 0.04, door: 3.45, doorHalf: 0.45 };
/**
 * The gearing: the pit wheel's plane (z) and its cogs' pitch circle, the wallower's staves and theirs, the spindle's
 * place, and the stones on the hurst frame. The pitch circles are as the numbers of cogs and staves (32 : 8), so the
 * stones turn four times for each turn of the water wheel.
 */
export const GEAR = { zp: 1.95, cogs: 32, cogRadius: 0.6, staves: 8, staveRadius: 0.15, spindle: 1.95 + 0.095 + 0.15, deck: 2.5, stone: 0.5 };
const ZONE = 13, PIT = { x: 0.74, z0: 1.5, z1: 2.5, y: 0.5 };
const FB = HUT.floor + HUT.boards, ZS = GEAR.spindle, BED = GEAR.deck + 0.01, RUN = BED + 0.165;

/** The mill's frame from the world's: x downstream, z into the hut. */
function millLocal(x: number, z: number): [number, number] {
	const c = Math.cos(MILL.yaw), s = Math.sin(MILL.yaw), dx = x - MILL.x, dz = z - MILL.z;
	return [c * dx - s * dz, s * dx + c * dz];
}

/** The floor in and around the mill at (x, z) of the world: its boards, the platform's rim, the stone before the door; null elsewhere. */
export function millFloor(x: number, z: number): number | null {
	const [lx, lz] = millLocal(x, z);
	if (Math.abs(lx) < HUT.hx + 0.05 && lz > HUT.z0 - 0.05 && lz < HUT.z1 + 0.05) return FB;
	if (Math.abs(lx) < HUT.hx + 0.3 && lz > HUT.z0 - 0.4 && lz < HUT.z1 + 0.3) return HUT.floor;
	if (lx > -HUT.hx - 0.82 && lx <= -HUT.hx - 0.3 && Math.abs(lz - HUT.door) < 0.5) return HUT.floor - 0.02;
	return null;
}

/** A variant of a material: shapes.ts tag(). */
function as(b: MeshBuilder, variant: number, fn: () => void) {
	const from = b.vertexCount;
	fn();
	tag(b, from, variant);
}

/**
 * The platform of dry stone the hut stands on, raised from the stream's bank: in blocks, because the pit is let into
 * it under the stones and a slot through its stream face lets the axle in.
 */
export function millPlatform(b: MeshBuilder) {
	const zc = (HUT.z0 + HUT.z1) / 2, hz = (HUT.z1 - HUT.z0) / 2 + 0.35, y = 0.45, hy = HUT.floor - 0.45;
	const side = (HUT.hx + 0.3 - PIT.x) / 2;
	for (const s of [-1, 1]) rbox(b, [s * (PIT.x + side), y, zc - 0.1], side, hy, hz, MAT.DRYSTONE, 0.05, 0.6);
	rbox(b, [0, y, (PIT.z1 + zc - 0.1 + hz) / 2], PIT.x + 0.03, hy, (zc - 0.1 + hz - PIT.z1) / 2, MAT.DRYSTONE, 0.04, 0.6);
	// (under the pit, and the cheeks of the slot the axle comes in by)
	rbox(b, [0, (PIT.y - 0.52) / 2, (zc - 0.1 - hz + PIT.z1) / 2], PIT.x + 0.03, (PIT.y + 0.52) / 2, (PIT.z1 - (zc - 0.1 - hz)) / 2 + 0.03, MAT.DRYSTONE, 0.04, 0.6);
	for (const s of [-1, 1]) rbox(b, [s * (PIT.x + 0.3) / 2 + s * 0.02, y, (zc - 0.1 - hz + PIT.z0) / 2], (PIT.x - 0.3) / 2 + 0.04, hy, (PIT.z0 - (zc - 0.1 - hz)) / 2 + 0.02, MAT.DRYSTONE, 0.04, 0.6);
	rbox(b, [0, HUT.floor - 0.075, HUT.z0 - 0.12], 0.42, 0.075, 0.14, MAT.WOOD, 0.012);
}

// -- the stones' dressing ---------------------------------------------------------------------------------------------

/**
 * A millstone's working face, in the builder's frame: a disc of radius R around the origin facing +y, dressed in
 * harps. Each harp is a fan of furrows parallel to its master furrow, which runs from the eye to the rim a little
 * off the radius (the draft), so that the furrows of the two stones cross like scissors and drive the meal outwards.
 * The furrows are cut into the mesh: the lands between them stand a centimetre proud of the furrows' flat floors,
 * their sides steep, as the mill bill leaves them.
 */
function dressing(b: MeshBuilder, R: number, eye: number, y: number, mat: number) {
	const HARPS = 8, D = TAU / HARPS, draft = 0.07, pitch = 0.072, furrow = 0.03, depth = 0.011;
	// The floor of the furrows: the face itself.
	turned(b, [0, y - depth, 0], [[R - 0.004, 0], [eye, 0.0002]], 72, mat);
	for (let k = 0; k < HARPS; k++) {
		const a = k * D, dx = Math.cos(a), dz = Math.sin(a), nx = -dz, nz = dx;
		// A point t across the harp (from the middle of the stone, at right angles to its furrows) and s along them.
		const at = (t: number, s: number, h: number): Vec3 => [nx * t + dx * s, y - depth + h, nz * t + dz * s];
		// Where the line t runs inside this harp: from the eye, or from the next harp's master furrow, out to the rim.
		const from = (t: number) => Math.max(t < eye ? Math.sqrt(eye * eye - t * t) + 0.012 : 0, (t * Math.cos(D) - draft) / Math.sin(D) + furrow * 1.2, 0.02);
		const to = (t: number) => Math.sqrt(Math.max(0, (R - 0.006) * (R - 0.006) - t * t));
		for (let j = 0; ; j++) {
			const t0 = draft + j * pitch + furrow, t1 = draft + (j + 1) * pitch;
			if (from(t0) > to(t0) - 0.03) break;
			// The land between two furrows, as strips along it so that its outer end follows the rim.
			const cut = (t: number) => [Math.min(from(t), to(t)), to(t)];
			const N = 6;
			for (let i = 0; i < N; i++) {
				const [a0, a1] = cut(t0), [c0, c1] = cut(Math.min(t1, R - 0.01)), tb = Math.min(t1, R - 0.01);
				const f0 = i / N, f1 = (i + 1) / N;
				const p = (t: number, lo: number, hi: number, f: number, h: number) => at(t, lo + (hi - lo) * f, h);
				// (the top, and the two sides down into the furrows before and after it)
				b.quad(p(t0, a0, a1, f0, depth), p(tb, c0, c1, f0, depth), p(tb, c0, c1, f1, depth), p(t0, a0, a1, f1, depth), mat, [[t0, f0], [tb, f0], [tb, f1], [t0, f1]]);
				b.quad(p(t0 - 0.004, a0, a1, f0, 0), p(t0, a0, a1, f0, depth), p(t0, a0, a1, f1, depth), p(t0 - 0.004, a0, a1, f1, 0), mat, [[0, f0], [0.01, f0], [0.01, f1], [0, f1]], [0.5, 1, 1, 0.5]);
				b.quad(p(tb, c0, c1, f0, depth), p(tb + 0.006, c0, c1, f0, 0), p(tb + 0.006, c0, c1, f1, 0), p(tb, c0, c1, f1, depth), mat, [[0, f0], [0.03, f0], [0.03, f1], [0, f1]], [1, 0.55, 0.55, 1]);
			}
			// (its two ends)
			const [a0, a1] = cut(t0), tb = Math.min(t1, R - 0.01), [c0, c1] = cut(tb);
			b.quad(at(tb, c0, depth), at(t0, a0, depth), at(t0, a0 - 0.006, 0), at(tb, c0 - 0.006, 0), mat, [[0, 0], [0.04, 0], [0.04, 0.01], [0, 0.01]], [1, 1, 0.5, 0.5]);
			b.quad(at(t0, a1, depth), at(tb, c1, depth), at(tb, c1 + 0.004, 0), at(t0, a1 + 0.004, 0), mat, [[0, 0], [0.04, 0], [0.04, 0.01], [0, 0.01]], [1, 1, 0.6, 0.6]);
		}
	}
}

/** A whole millstone lying in the builder's frame, its dressed face up at y = thick: for the spare ones. */
function dressedStone(b: MeshBuilder, R: number, thick: number, eye: number) {
	turned(b, [0, 0, 0], [[eye, 0], [R - 0.015, 0], [R - 0.004, 0.004], [R, 0.015], [R, thick - 0.012], [R - 0.004, thick - 0.011]], 64, MAT.STONE, { crease: 0.5 });
	turned(b, [0, 0, 0], [[eye, thick - 0.011], [eye, 0]], 32, MAT.STONE);
	dressing(b, R, eye, thick, MAT.STONE);
}

// -- what turns -------------------------------------------------------------------------------------------------------

/**
 * The pit wheel, in the water wheel's frame (the hub at the origin, the axle along z): the axle's inner end with its
 * iron bands and gudgeon, and on it a face gear, six arms and a rim of felloes with thirty-two cogs of hard wood
 * driven through it, standing out towards the stones.
 */
export function millPitWheel(b: MeshBuilder) {
	const z = GEAR.zp, R = GEAR.cogRadius;
	pole(b, [0, 0, 1.7], [0, 0, 2.34], 0.1, 0.095, 24, MAT.WOOD, { capMat: MAT.FLOOR });
	for (const zb of [1.76, 2.3]) pole(b, [0, 0, zb - 0.02], [0, 0, zb + 0.02], 0.104, 0.104, 24, MAT.IRON, { caps: false });
	pole(b, [0, 0, 2.33], [0, 0, 2.47], 0.028, 0.028, 16, MAT.IRON);
	pole(b, [0, 0, z - 0.1], [0, 0, z + 0.1], 0.17, 0.17, 28, MAT.WOOD, { capMat: MAT.FLOOR });
	within(b, rotation('x', Math.PI / 2), () =>
		turned(b, [0, z, 0], [[R - 0.06, 0], [R - 0.06, -0.035], [R - 0.055, -0.04], [R + 0.055, -0.04], [R + 0.06, -0.035], [R + 0.06, 0.035], [R + 0.055, 0.04], [R - 0.055, 0.04], [R - 0.06, 0.035], [R - 0.06, 0]], 56, MAT.WOOD, { crease: 0.5 }));
	for (let k = 0; k < 3; k++)
		within(b, rotation('z', (k / 3) * Math.PI + 0.26), () => {
			rbox(b, [0, 0, z], R - 0.05, 0.045, 0.03, MAT.WOOD, 0.008);
			// (each arm is wedged where it passes the hub)
			for (const s of [-1, 1]) rbox(b, [s * 0.2, 0.05, z], 0.03, 0.008, 0.026, MAT.FLOOR, 0.003);
		});
	for (let k = 0; k < GEAR.cogs; k++)
		within(b, rotation('z', (k / GEAR.cogs) * TAU), () => {
			// A cog: its head out on the working side, rounded where the staves ride on it; its shank through the rim, pinned behind.
			rbox(b, [R, 0, z + 0.095], 0.017, 0.023, 0.058, MAT.FLOOR, 0.008);
			rbox(b, [R, 0, z - 0.052], 0.012, 0.016, 0.014, MAT.FLOOR, 0.004);
			pole(b, [R - 0.03, 0, z - 0.052], [R + 0.03, 0, z - 0.052], 0.004, 0.004, 6, MAT.IRON);
		});
}

/**
 * What the pit wheel drives, around the spindle (the builder's y axis; heights are the world's): the wallower, a
 * lantern of eight staves between two discs; the iron spindle; and on its head, by the rynd let into the eye, the
 * runner stone with its two iron bands.
 */
export function buildMillDrive(b: MeshBuilder) {
	const yc = MILL.y + GEAR.cogRadius, r = GEAR.staveRadius;
	pole(b, [0, HUT.floor + 0.2, 0], [0, RUN + 0.215, 0], 0.022, 0.02, 20, MAT.IRON);
	for (const s of [-1, 1]) {
		turned(b, [0, yc + s * 0.115, 0], [[0.03, -0.02], [r + 0.05, -0.02], [r + 0.055, -0.015], [r + 0.055, 0.015], [r + 0.05, 0.02], [0.03, 0.02]], 40, MAT.WOOD, { crease: 0.5 });
		turned(b, [0, yc + s * 0.115, 0], [[r + 0.056, -0.012], [r + 0.061, -0.012], [r + 0.061, 0.012], [r + 0.056, 0.012]], 40, MAT.IRON);
	}
	turned(b, [0, yc, 0], [[0.05, -0.1], [0.05, 0.1]], 20, MAT.WOOD);
	for (let k = 0; k < GEAR.staves; k++) {
		// (At rest a cog stands midway between two staves: see hamlet-extra.ts for the phase.)
		const a = ((k + 0.5) / GEAR.staves) * TAU, x = Math.sin(a) * r, z = -Math.cos(a) * r;
		pole(b, [x, yc - 0.142, z], [x, yc + 0.142, z], 0.02, 0.02, 16, MAT.FLOOR);
	}
	// The runner: its skirt and its back (the rough upper side, with the lead-plugged balance holes), the eye, the rynd.
	turned(b, [0, RUN, 0], [[0.1, 0], [GEAR.stone - 0.015, 0], [GEAR.stone, 0.012], [GEAR.stone, 0.185], [GEAR.stone - 0.012, 0.2], [0.5 * GEAR.stone, 0.212], [0.1, 0.215], [0.1, 0]], 72, MAT.STONE, { crease: 0.5 });
	for (const y of [0.05, 0.15]) turned(b, [0, RUN + y, 0], [[GEAR.stone, -0.018], [GEAR.stone + 0.006, -0.018], [GEAR.stone + 0.006, 0.018], [GEAR.stone, 0.018]], 72, MAT.IRON);
	// (each band's joint, riveted: it shows the stone turning)
	for (const [y, a] of [[0.05, 0.4], [0.15, 2.9]]) within(b, rotation('y', a), () => {
		rbox(b, [GEAR.stone + 0.008, RUN + y, 0], 0.004, 0.02, 0.035, MAT.IRON, 0.002);
		for (const dz of [-0.018, 0.018]) addSphere(b, [GEAR.stone + 0.013, RUN + y, dz], 0.005, 0.005, 0.005, MAT.IRON, 2);
	});
	rbox(b, [0, RUN + 0.2, 0], 0.16, 0.014, 0.022, MAT.IRON, 0.004);
	rbox(b, [0, RUN + 0.2, 0], 0.022, 0.014, 0.16, MAT.IRON, 0.004);
	rbox(b, [0, RUN + 0.225, 0], 0.03, 0.02, 0.03, MAT.IRON, 0.005);
	for (const [a, d] of [[0.9, 0.33], [3.6, 0.37], [5.0, 0.29]]) turned(b, [Math.cos(a) * d, RUN + 0.2065 + (0.4 - d) * 0.03, Math.sin(a) * d], [[0.022, 0], [0.018, 0.004], [0, 0.005]], 12, MAT.IRON);
}

// -- sacks ------------------------------------------------------------------------------------------------------------

/** A full sack standing on its end at c, tied at the neck: hemp gathered into folds under the cord, slumped a little. */
function sack(b: MeshBuilder, c: Vec3, h: number, r: number, seed: number, lean = 0, yaw = 0) {
	const rand = rng(seed * 97 + 5), folds = 9 + Math.floor(rand() * 4), p0 = rand() * TAU, squash = 0.82 + 0.1 * rand();
	within(b, [translation(c[0], c[1], c[2]), rotation('y', yaw), rotation('z', lean)], () => {
		as(b, 4, () => {
			surface(b, 56, 30, (u, v) => {
				const a = u * TAU;
				// Up the sack: a flat bottom with round corners, the belly, the shoulder drawn in to the neck, the frill above the cord.
				const y = h * v;
				const belly = v < 0.08 ? Math.sqrt(Math.max(0, 1 - Math.pow(1 - v / 0.08, 2))) * 0.97 + 0.03 * (v / 0.08)
					: v < 0.86 ? 1 - 0.55 * Math.pow(Math.max(0, (v - 0.5) / 0.36), 2.6)
					: v < 0.9 ? 0.45 - 0.2 * (v - 0.86) / 0.04
					: 0.25 + 0.22 * Math.pow((v - 0.9) / 0.1, 0.7);
				// The folds: none in the tight belly, deep where the cloth is gathered.
				const gather = Math.pow(Math.min(1, Math.max(0, (v - 0.45) / 0.45)), 1.6), frill = Math.max(0, (v - 0.9) / 0.1);
				const fold = gather * (0.085 * Math.cos(a * folds + p0) + 0.05 * Math.cos(a * (folds * 2 + 1) + p0 * 2) + 0.04 * Math.cos(a * 5 + p0 * 3)) + frill * (0.1 * Math.cos(a * (folds * 2 - 3) + p0) + 0.08 * Math.cos(a * 4 + p0 * 2));
				const sag = 1 + 0.06 * Math.exp(-Math.pow((v - 0.16) / 0.12, 2)) + 0.035 * (noise2(a * 1.3 + seed, v * 4 + seed) - 0.5);
				const rr = r * belly * sag * (1 + fold);
				return [Math.cos(a) * rr, y - (v > 0.9 ? h * 0.045 * frill * frill * (1 + 0.6 * Math.cos(a * 2 + p0)) : 0), Math.sin(a) * rr * squash];
			}, MAT.CLOTH, { closeU: true, flip: true, uv: (u, v) => [u * TAU * r, v * h], ao: (_u, v) => 0.55 + 0.45 * Math.min(1, v * 5) - 0.25 * Math.max(0, 1 - Math.abs(v - 0.88) / 0.05) });
		});
		as(b, 4, () => addSphere(b, [0, h * 0.9, 0], r * 0.25, 0.02, r * 0.25 * squash, MAT.CLOTH, 2));
		// (the cord, twice round and knotted)
		for (const dy of [-0.008, 0.008]) turned(b, [0, h * 0.885 + dy, 0], [[r * 0.26, -0.007], [r * 0.26 + 0.008, 0], [r * 0.26, 0.007]], 20, MAT.STRAW, { sz: squash });
		addSphere(b, [r * 0.27, h * 0.885, 0], 0.014, 0.012, 0.014, MAT.STRAW, 2);
		rope(b, [[r * 0.27, h * 0.885, 0], [r * 0.3, h * 0.84, 0.02], [r * 0.34, h * 0.78, 0.03]], 0.004, MAT.STRAW, 5);
	});
}

/** A full sack lying on its side along x at c (its middle), sewn shut: a pillow with a seam and two ears. */
function lyingSack(b: MeshBuilder, c: Vec3, len: number, w: number, th: number, seed: number, yaw = 0) {
	within(b, [translation(c[0], c[1], c[2]), rotation('y', yaw)], () => {
		as(b, 4, () => {
			surface(b, 44, 28, (u, v) => {
				const a = u * TAU, t = v * 2 - 1;
				// (a rounded box section that closes to a flat seam at both ends)
				const end = Math.sqrt(Math.max(0, 1 - Math.pow(Math.abs(t), 3.2)));
				const cs = Math.cos(a), sn = Math.sin(a), e = 0.55;
				const sx = Math.sign(cs) * Math.pow(Math.abs(cs), e), sy = Math.sign(sn) * Math.pow(Math.abs(sn), e);
				const flat = 0.12 + 0.88 * end;
				const bulge = 1 + 0.05 * (noise2(a * 1.1 + seed, t * 2.3 + seed * 3) - 0.5) + 0.03 * Math.cos(a * 2);
				return [t * len / 2 * (1 + 0.02 * Math.cos(a * 4 + seed)), sy * th / 2 * flat * bulge - (sy < 0 ? 0 : 0.012 * (1 - end)), sx * w / 2 * (0.9 + 0.1 * end) * bulge];
			}, MAT.CLOTH, { closeU: true, flip: true, uv: (u, v) => [v * len, u * (w + th) * 2], ao: (u) => 0.6 + 0.4 * Math.max(0, Math.sin(u * TAU)) });
		});
		for (const s of [-1, 1]) for (const dz of [-1, 1]) as(b, 4, () => addSphere(b, [s * (len / 2 - 0.005), 0, dz * w * 0.4], 0.03, 0.012, 0.035, MAT.CLOTH, 2));
	});
}

// -- the room ---------------------------------------------------------------------------------------------------------

/** A paper lantern in a wooden frame hung at p on an iron hook from `from`; it is lit. */
function lantern(b: MeshBuilder, p: Vec3, from: Vec3, power: number, range: number) {
	rbox(b, p, 0.058, 0.1, 0.058, MAT.ANDON, 0.012);
	for (const [dx, dz] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) rbox(b, [p[0] + dx * 0.062, p[1], p[2] + dz * 0.062], 0.007, 0.112, 0.007, MAT.WOOD, 0.003);
	for (const y of [-0.108, 0.108]) rbox(b, [p[0], p[1] + y, p[2]], 0.074, 0.009, 0.074, MAT.WOOD, 0.004);
	b.tube([[p[0] - 0.055, p[1] + 0.117, p[2]], [p[0] - 0.035, p[1] + 0.19, p[2]], [p[0], p[1] + 0.215, p[2]], [p[0] + 0.035, p[1] + 0.19, p[2]], [p[0] + 0.055, p[1] + 0.117, p[2]]], [0.003, 0.003, 0.003, 0.003, 0.003], 6, MAT.IRON);
	b.tube([[p[0], p[1] + 0.215, p[2]], [p[0], p[1] + 0.25, p[2]], [(p[0] + from[0]) / 2, from[1] + 0.01, (p[2] + from[2]) / 2], from], [0.0035, 0.0035, 0.004, 0.005], 6, MAT.IRON);
	addLight({ pos: apply(b.transform, [p[0], p[1] - 0.02, p[2]]), color: [1.5 * power, 0.86 * power, 0.38 * power], range, always: 1, flicker: 0.08, zone: ZONE });
}

/**
 * The inside of the hut, built in the mill's frame; `solid` takes what stops the walker (rectangles of the frame).
 */
export function millInterior(b: MeshBuilder, solid: (x0: number, x1: number, z0: number, z1: number, top?: number) => void) {
	const { hx, z0, z1, top } = HUT, F = HUT.floor, zc = (z0 + z1) / 2;
	const here = (x: number, z: number): [number, number, number] => apply(b.transform, [x, 0, z]);
	{
		const c = here(0, zc);
		tagSurface('wood', { x: c[0], z: c[2], hx: hx + 0.05, hz: (z1 - z0) / 2 + 0.05, yaw: MILL.yaw }, F - 0.3, F + 1.5);
		const s = here(-hx - 0.56, HUT.door);
		tagSurface('stone', { x: s[0], z: s[2], hx: 0.3, hz: 0.5, yaw: MILL.yaw }, F - 0.4, F + 0.6);
	}

	// The floor: wide boards across the hut, stopping at the pit's curb; the ceiling's boards on three tie beams.
	for (let x = -hx + 0.06; x < hx - 0.06; x += 0.24) {
		const xc = Math.min(x + 0.12, hx - 0.18), over = Math.abs(xc) < PIT.x + 0.05;
		const a = over ? PIT.z1 + 0.06 : z0 + 0.05, c = z1 - 0.05;
		within(b, [translation(xc, F + 0.02, (a + c) / 2), rotation('y', Math.PI / 2)], () => rbox(b, [0, 0, 0], (c - a) / 2, 0.02, 0.117, MAT.FLOOR, 0.005));
	}
	for (const s of [-1, 1]) rbox(b, [s * (PIT.x + 0.045), F + 0.03, (PIT.z0 + PIT.z1) / 2], 0.055, 0.05, (PIT.z1 - PIT.z0) / 2 + 0.05, MAT.WOOD, 0.01);
	rbox(b, [0, F + 0.03, PIT.z1 + 0.03], PIT.x + 0.1, 0.05, 0.05, MAT.WOOD, 0.01);
	for (const z of [2.95, 3.95, 4.95]) rbox(b, [0, top - 0.16, z], hx - 0.05, 0.075, 0.06, MAT.WOOD, 0.012);
	b.box([0, top - 0.06, zc], hx - 0.05, 0.012, (z1 - z0) / 2 - 0.05, MAT.WOOD, 0.6, 'y+');
	// (rails let into the posts at waist and head height: what the wall's boards are nailed to)
	for (const y of [F + 0.85, F + 1.75]) {
		for (const z of [z0 + 0.06, z1 - 0.06]) rbox(b, [0, y, z], hx - 0.07, 0.04, 0.022, MAT.WOOD, 0.006);
		rbox(b, [hx - 0.06, y, zc], 0.022, 0.04, (z1 - z0) / 2 - 0.07, MAT.WOOD, 0.006);
	}

	// In the pit: the sill the axle's gudgeon runs on, in a brass-bound block; the bridge tree across the pit, with
	// the footstep bearing the spindle stands in.
	rbox(b, [0, 0.84, PIT.z1 - 0.07], 0.26, 0.34, 0.07, MAT.DRYSTONE, 0.03, 0.6);
	rbox(b, [0, MILL.y - 0.045, PIT.z1 - 0.08], 0.16, 0.05, 0.07, MAT.WOOD, 0.01);
	rbox(b, [0, F + 0.11, ZS], PIT.x + 0.16, 0.065, 0.06, MAT.WOOD, 0.012);
	turned(b, [0, F + 0.175, ZS], [[0.06, 0], [0.06, 0.02], [0.04, 0.035], [0.03, 0.035], [0.03, 0.015], [0, 0.015]], 20, MAT.IRON, { crease: 0.5 });

	// The hurst frame: four posts, rails round their heads, two bearers under the bed stone, braces to the posts.
	const px = PIT.x + 0.13, pz0 = z0 + 0.17, pz1 = 2.84, D = GEAR.deck;
	for (const x of [-px, px]) for (const z of [pz0, pz1]) rbox(b, [x, (FB + D) / 2 - 0.03, z], 0.07, (D - FB) / 2 - 0.03, 0.07, MAT.WOOD, 0.014, 0.7);
	for (const z of [pz0, pz1]) rbox(b, [0, D - 0.06, z], px + 0.11, 0.06, 0.07, MAT.WOOD, 0.012);
	for (const x of [-px, px]) rbox(b, [x, D - 0.2, (pz0 + pz1) / 2], 0.07, 0.06, (pz1 - pz0) / 2 - 0.07, MAT.WOOD, 0.012);   // (lower: the spout passes over one)
	for (const x of [-0.3, 0.3]) rbox(b, [x, D - 0.06, (pz0 + pz1) / 2], 0.06, 0.06, (pz1 - pz0) / 2 - 0.07, MAT.WOOD, 0.012);
	for (const x of [-px, px]) for (const [z, dz] of [[pz0, 1], [pz1, -1]])
		within(b, [translation(x, D - 0.34, z + dz * 0.28), rotation('x', dz * 0.78)], () => rbox(b, [0, 0, 0], 0.035, 0.27, 0.035, MAT.WOOD, 0.008));
	// (pegs through the joints)
	for (const x of [-px, px]) for (const z of [pz0, pz1]) for (const s of [-1, 1]) pole(b, [x + s * 0.075, D - 0.06, z], [x + s * 0.085, D - 0.06, z], 0.009, 0.009, 8, MAT.FLOOR);
	// The deck of planks on the frame, open round the spindle.
	for (let k = 0; k < 6; k++) {
		const z = pz0 - 0.02 + (k + 0.5) * ((pz1 - pz0 + 0.04) / 6), w = (pz1 - pz0 + 0.04) / 12 - 0.004;
		if (Math.abs(z - ZS) < w + 0.02) for (const s of [-1, 1]) rbox(b, [s * (px + 0.14) / 2, D, z], px / 2, 0.012, w, MAT.FLOOR, 0.004);
		else rbox(b, [0, D, z], px + 0.07, 0.012, w, MAT.FLOOR, 0.004);
	}

	// The bed stone, fixed; round it the meal ring, a hooped wooden trough the meal is thrown into, and its spout.
	turned(b, [0, BED, ZS], [[0.06, 0], [GEAR.stone - 0.012, 0], [GEAR.stone, 0.012], [GEAR.stone, 0.148], [GEAR.stone - 0.01, 0.16], [0.06, 0.16], [0.06, 0]], 72, MAT.STONE, { crease: 0.5 });
	turned(b, [0, BED + 0.08, ZS], [[GEAR.stone, -0.018], [GEAR.stone + 0.006, -0.018], [GEAR.stone + 0.006, 0.018], [GEAR.stone, 0.018]], 72, MAT.IRON);
	const ring = GEAR.stone + 0.17;
	turned(b, [0, BED, ZS], [[GEAR.stone + 0.004, 0.03], [GEAR.stone + 0.004, 0], [ring, 0], [ring + 0.012, 0.012], [ring + 0.012, 0.118], [ring + 0.006, 0.125], [ring - 0.008, 0.125], [ring - 0.012, 0.118], [ring - 0.012, 0.035], [GEAR.stone + 0.004, 0.03]], 72, MAT.FLOOR, { crease: 0.5, from: 0.2, to: TAU - 0.2 });
	for (const y of [0.03, 0.1]) turned(b, [0, BED + y, ZS], [[ring + 0.012, -0.009], [ring + 0.019, 0], [ring + 0.012, 0.009]], 72, MAT.BAMBOO, { from: 0.2, to: TAU - 0.2 });
	// (the meal lying in the ring, thrown up against its wall, thinning towards the spout it is swept to)
	surface(b, 96, 6, (u, v) => {
		const a = 0.2 + u * (TAU - 0.4), r = GEAR.stone + 0.006 + v * (ring - 0.02 - GEAR.stone);
		const heap = (0.02 + 0.045 * v * v + 0.018 * (noise2(a * 5, 3) - 0.3)) * (0.35 + 0.65 * Math.min(1, Math.min(u, 1 - u) * 6 + 0.25 * noise2(a * 9, 1)));
		return [Math.cos(a) * r, BED + 0.035 + heap * Math.sin(Math.min(1, v * 1.3 + 0.12) * Math.PI * 0.62), ZS + Math.sin(a) * r];
	}, MAT.PLASTER);
	// The spout: a board trough from the gap in the ring down to the bin beside the frame.
	const spoutTop: Vec3 = [ring - 0.03, BED + 0.02, ZS], spoutEnd: Vec3 = [px + 0.36, F + 0.9, ZS];
	{
		const dx = spoutEnd[0] - spoutTop[0], dy = spoutEnd[1] - spoutTop[1], len = Math.hypot(dx, dy), tilt = Math.atan2(dy, dx);
		within(b, [translation((spoutTop[0] + spoutEnd[0]) / 2, (spoutTop[1] + spoutEnd[1]) / 2, ZS), rotation('z', tilt)], () => {
			rbox(b, [0, -0.012, 0], len / 2, 0.009, 0.075, MAT.FLOOR, 0.003);
			for (const s of [-1, 1]) rbox(b, [0, 0.03, s * 0.078], len / 2, 0.045, 0.009, MAT.FLOOR, 0.003);
			// (meal sliding down it)
			surface(b, 14, 6, (u, v) => [(u - 0.5) * len * 0.98, -0.002 + 0.014 * Math.sin(v * Math.PI) * (0.6 + 0.4 * noise2(u * 9, 2)), (v - 0.5) * 0.13], MAT.PLASTER, { flip: true });
		});
	}
	// The bin: a chest of boards, open, half full; a scoop in the meal.
	{
		const bx = (px + 0.07 + hx - 0.06) / 2 + 0.02, bz = ZS + 0.02, w = (hx - 0.06 - px - 0.07) / 2 - 0.02, d = 0.5, h = 0.52;
		for (const s of [-1, 1]) {
			rbox(b, [bx + s * w, F + 0.04 + h / 2, bz], 0.014, h / 2, d, MAT.FLOOR, 0.005, 0.7);
			rbox(b, [bx, F + 0.04 + h / 2, bz + s * d], w - 0.014, h / 2, 0.014, MAT.FLOOR, 0.005, 0.7);
		}
		rbox(b, [bx, F + 0.06, bz], w, 0.014, d, MAT.FLOOR, 0.004);
		for (const sx of [-1, 1]) for (const sz of [-1, 1]) rbox(b, [bx + sx * (w + 0.012), F + 0.04 + h / 2, bz + sz * (d - 0.06)], 0.012, h / 2 + 0.01, 0.03, MAT.WOOD, 0.005);
		surface(b, 22, 30, (u, v) => {
			const x = (u - 0.5) * 2, z = (v - 0.5) * 2;
			// (a cone under the spout, slumped to the walls)
			const cone = 0.17 * Math.exp(-((x - 0.1) * (x - 0.1) * 1.6 + z * z * 5.5)) + 0.03 * noise2(x * 3 + 2, z * 4);
			return [bx + x * (w - 0.016), F + 0.3 + cone * (1 - Math.pow(Math.abs(z), 6)) * (1 - Math.pow(Math.abs(x), 8)), bz + z * (d - 0.016)];
		}, MAT.PLASTER, { flip: true });
		within(b, [translation(bx + 0.06, F + 0.385, bz + 0.26), rotation('y', 0.5), rotation('z', 0.3)], () => {
			// (the scoop: a trough of thin board with a round back and a turned handle)
			rbox(b, [0, 0, 0], 0.085, 0.004, 0.05, MAT.FLOOR, 0.002);
			for (const s of [-1, 1]) rbox(b, [0, 0.022, s * 0.05], 0.085, 0.024, 0.004, MAT.FLOOR, 0.002);
			rbox(b, [0.085, 0.022, 0], 0.005, 0.024, 0.05, MAT.FLOOR, 0.002);
			pole(b, [0.09, 0.03, 0], [0.2, 0.05, 0], 0.012, 0.01, 12, MAT.WOOD);
		});
	}

	// The horse: four legs on the frame carrying the hopper over the stones; the hopper, full of grain; under it the
	// shoe, hung on cords, that shakes the grain into the eye.
	const hop = RUN + 0.42;
	for (const sx of [-1, 1]) for (const sz of [-1, 1])
		pole(b, [sx * (px - 0.02), D + 0.012, ZS + sz * 0.62], [sx * 0.33, hop + 0.38, ZS + sz * 0.33], 0.026, 0.022, 12, MAT.WOOD);
	for (const s of [-1, 1]) {
		rbox(b, [0, hop + 0.36, ZS + s * 0.335], 0.4, 0.028, 0.024, MAT.WOOD, 0.007);
		rbox(b, [s * 0.335, hop + 0.36, ZS], 0.024, 0.028, 0.4, MAT.WOOD, 0.007);
	}
	turnedPoly(b, [0, 0, ZS], [[0.075, hop], [0.3, hop + 0.4], [0.315, hop + 0.4], [0.315, hop + 0.42], [0.29, hop + 0.42], [0.06, hop + 0.012]], 4, MAT.FLOOR, { ease: 0.45, per: 20, turn: Math.PI / 4, crease: 0.5 });
	surface(b, 16, 16, (u, v) => {
		const x = (u - 0.5) * 2, z = (v - 0.5) * 2, edge = Math.max(Math.abs(x), Math.abs(z));
		return [x * 0.2, hop + 0.33 + 0.035 * (1 - edge * edge) + 0.008 * noise2(x * 9, z * 9), ZS + z * 0.2];
	}, MAT.STRAW, { flip: true, uv: (u, v) => [u * 3, v * 0.2] });
	within(b, [translation(0.07, hop - 0.075, ZS), rotation('z', 0.2)], () => {
		rbox(b, [0, 0, 0], 0.16, 0.006, 0.06, MAT.FLOOR, 0.003);
		for (const s of [-1, 1]) rbox(b, [0, 0.022, s * 0.062], 0.16, 0.026, 0.006, MAT.FLOOR, 0.003);
		rbox(b, [0.16, 0.022, 0], 0.006, 0.026, 0.062, MAT.FLOOR, 0.003);
	});
	for (const s of [-1, 1]) rope(b, [[0.2, hop - 0.02, ZS + s * 0.066], [0.24, hop + 0.16, ZS + s * 0.15], [0.3, hop + 0.34, ZS + s * 0.3]], 0.004, MAT.STRAW, 5);
	solid(-hx, hx, z0, pz1 + 0.09);

	// Sacks of grain against the far wall: three standing, one lying across two more; one by the frame, opened.
	const N = z1 - 0.07;
	sack(b, [1.12, FB, N - 0.3], 0.78, 0.25, 1, 0.03, 0.4);
	sack(b, [0.62, FB, N - 0.27], 0.72, 0.24, 2, -0.04, 2.1);
	sack(b, [1.16, FB, N - 0.86], 0.74, 0.245, 3, 0.05, 1.2);
	lyingSack(b, [0.72, FB + 0.15, N - 0.84], 0.78, 0.46, 0.3, 4, 0.12);
	lyingSack(b, [0.12, FB + 0.15, N - 0.3], 0.8, 0.46, 0.3, 5, 1.5);
	lyingSack(b, [0.66, FB + 0.44, N - 0.83], 0.76, 0.45, 0.28, 6, -0.25);
	solid(0.3, hx, N - 1.2, z1);
	solid(-0.3, 0.5, N - 0.75, z1);

	// The spare runner, leaning against the wall with its face out, newly dressed; wedges under it; the bills that
	// cut its furrows, and a wooden mallet, on the floor before it.
	within(b, [translation(-0.82, FB + 0.5 * Math.sin(1.36) + 0.012, N - 0.19), rotation('x', -1.36)], () => dressedStone(b, 0.5, 0.15, 0.085));
	// (a pair of folding wedges driven under its foot from both sides, so that it cannot roll)
	for (const sx of [-1, 1]) within(b, [translation(-0.82 + sx * 0.05, FB + 0.024, N - 0.33), rotation('z', sx * 0.16)], () => rbox(b, [0, 0, 0], 0.11, 0.016, 0.036, MAT.WOOD, 0.006));
	solid(-1.4, -0.28, N - 0.42, z1);
	for (const [x, z, yaw] of [[-0.25, N - 0.62, 0.5], [-0.42, N - 0.7, -0.3]] as const)
		within(b, [translation(x, FB + 0.022, z), rotation('y', yaw)], () => {
			// (a mill bill: a double-ended steel wedge wedged in a wooden thrift)
			pole(b, [-0.17, 0, 0], [0.13, 0.004, 0], 0.016, 0.02, 12, MAT.WOOD);
			rbox(b, [0.1, 0.004, 0], 0.03, 0.024, 0.026, MAT.WOOD, 0.008);
			b.tube([[0.1, 0.004, -0.1], [0.1, 0.004, -0.04], [0.1, 0.004, 0.04], [0.1, 0.004, 0.1]], [0.003, 0.011, 0.011, 0.003], 8, MAT.IRON);
		});

	// By the door: a measure and a wooden shovel; on the wall a sieve, a coil of rope; a broom in the corner.
	{
		const mx = -1.12, mz = HUT.door + 0.95;
		turned(b, [mx, FB, mz], [[0.13, 0], [0.15, 0.2], [0.135, 0.2], [0.12, 0.015], [0, 0.012]], 28, MAT.FLOOR, { crease: 0.5 });
		for (const y of [0.05, 0.16]) turned(b, [mx, FB + y, mz], [[0.134 + y * 0.1, -0.008], [0.141 + y * 0.1, 0], [0.134 + y * 0.1, 0.008]], 28, MAT.BAMBOO);
		pole(b, [mx - 0.14, FB + 0.185, mz], [mx + 0.14, FB + 0.185, mz], 0.011, 0.011, 12, MAT.WOOD);
		surface(b, 12, 12, (u, v) => {
			const a = u * TAU, r = v * 0.128;
			return [mx + Math.cos(a) * r, FB + 0.13 + 0.035 * (1 - v * v) + 0.005 * noise2(Math.cos(a) * r * 60, Math.sin(a) * r * 60), mz + Math.sin(a) * r];
		}, MAT.STRAW, { uv: (u, v) => [u * 3, v * 0.13] });
		solid(mx - 0.16, mx + 0.16, mz - 0.16, mz + 0.16, FB + 0.25);
	}
	{
		// (the shovel: one piece of beech, a shallow blade and a long handle with a grip, leaning in the corner)
		const foot: Vec3 = [-hx + 0.16, FB + 0.01, z1 - 0.5], head: Vec3 = [-hx + 0.09, FB + 1.34, z1 - 0.14];
		pole(b, [foot[0] + (head[0] - foot[0]) * 0.24, foot[1] + (head[1] - foot[1]) * 0.24, foot[2] + (head[2] - foot[2]) * 0.24], head, 0.017, 0.015, 12, MAT.FLOOR);
		within(b, [translation(head[0], head[1], head[2]), rotation('x', 0.27)], () => pole(b, [-0.06, 0, 0], [0.06, 0, 0], 0.015, 0.015, 12, MAT.FLOOR));
		within(b, [translation(foot[0], foot[1], foot[2]), rotation('x', 0.27)], () =>
			surface(b, 10, 12, (u, v) => {
				const x = (u - 0.5) * 0.26 * (0.82 + 0.18 * Math.sin(v * Math.PI * 0.6 + 0.6)), y = v * 0.34;
				return [x, y, -0.03 * (1 - Math.pow(x / 0.13, 2)) * (1 - v * 0.6)];
			}, MAT.FLOOR));
	}
	within(b, [translation(-hx + 0.05, F + 1.45, z1 - 0.62), rotation('z', -Math.PI / 2)], () => {
		// (the sieve: a bent-wood hoop with a cloth of horsehair, hung flat against the wall)
		turned(b, [0, 0, 0], [[0.225, 0], [0.232, 0.004], [0.232, 0.07], [0.225, 0.074], [0.218, 0.07], [0.218, 0.004], [0.225, 0]], 40, MAT.FLOOR, { crease: 0.5 });
		as(b, 4, () => turned(b, [0, 0.012, 0], [[0.219, 0], [0, 0.0002]], 40, MAT.CLOTH));
	});
	pole(b, [-hx + 0.03, F + 1.665, z1 - 0.62], [-hx + 0.14, F + 1.68, z1 - 0.62], 0.009, 0.008, 8, MAT.WOOD);
	{
		// (the rope: six turns hung on a peg in the far wall's post, each a little out of line with the last)
		const cx = hx - 0.075, cy = F + 1.4, cz = 3.4;
		for (let k = 0; k < 6; k++) {
			const loop: Vec3[] = [];
			for (let i = 0; i <= 32; i++) {
				const a = (i / 32) * TAU;
				loop.push([cx - k * 0.013 - 0.006 * Math.sin(a * 2 + k), cy + Math.cos(a) * (0.19 + 0.008 * Math.cos(k * 1.7)), cz + Math.sin(a) * (0.12 + 0.006 * Math.sin(k * 2.1)) + 0.004 * Math.sin(k * 3.3)]);
			}
			b.tube(loop, loop.map(() => 0.0075), 7, MAT.STRAW);
		}
		pole(b, [hx - 0.03, cy + 0.2, cz], [hx - 0.17, cy + 0.215, cz], 0.011, 0.009, 8, MAT.WOOD);
	}
	{
		const foot: Vec3 = [hx - 0.2, FB, pz1 + 0.32], head: Vec3 = [hx - 0.09, FB + 1.3, pz1 + 0.22];
		pole(b, [foot[0] + (head[0] - foot[0]) * 0.2, FB + 0.26, foot[2] + (head[2] - foot[2]) * 0.2], head, 0.013, 0.012, 10, MAT.BAMBOO);
		within(b, [translation(foot[0], FB, foot[2])], () => surface(b, 14, 5, (u, v) => [(u - 0.5) * (0.07 + 0.3 * (1 - v)), 0.36 * v + 0.006, 0.02 * Math.sin(u * 11) * (1 - v)], MAT.STRAW));
	}

	// Two lanterns: one on a bracket by the door, one hung from the frame's rail over the gearing.
	rbox(b, [-hx + 0.13, F + 1.82, HUT.door + 0.8], 0.09, 0.014, 0.014, MAT.WOOD, 0.004);
	lantern(b, [-hx + 0.2, F + 1.55, HUT.door + 0.8], [-hx + 0.2, F + 1.81, HUT.door + 0.8], 0.95, 5.6);
	lantern(b, [0.55, D - 0.42, pz1 + 0.13], [0.55, D - 0.13, pz1 + 0.09], 0.5, 3.4);
	// (and what the day gives, through the window in the far side: the pass's own fill, props.frag)

	// The walls stop the walker, but for the doorway.
	solid(-hx - 0.1, -hx + 0.08, z0, HUT.door - HUT.doorHalf);
	solid(-hx - 0.1, -hx + 0.08, HUT.door + HUT.doorHalf, z1);
	solid(hx - 0.08, hx + 0.1, z0, z1);
	solid(-hx, hx, z1 - 0.08, z1 + 0.1);
	solid(-hx, hx, z0 - 0.1, z0 + 0.08);
}
