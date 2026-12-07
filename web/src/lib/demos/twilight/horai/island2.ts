// The second island: a slice of a modern neighbourhood on its own small rock, east of the garden island and joined
// to it by a footbridge through space. A short street with a crossing; a konbini with its lot, vending machines and
// an automatic door; a concrete-and-timber house with a carport; a pocket park with a playground; an apartment block's
// lit facade; utility poles and their sagging wires; street lamps. Nobody is about, but every light is on.
//
//   layout    everything is placed in the island's own frame: u east, v south, y up from street level, with the
//             origin at world (ISLAND2.x, ISLAND2.ground, ISLAND2.z). `at(u, y, v)` gives the world point
//   ground    one disc whose material (shaders/materials-island2.glsl) paints asphalt, markings, paving and lawn from
//             the position alone; under it the rock, with the town's foundations showing
//   walking   island2Floor() is the street level, the buildings' floors and the footbridge's deck; ISLAND2_SOLIDS the
//             walls (doorways left open), furniture, vehicles and poles. The konbini's sliding door is one solid that
//             island2-extra.ts moves out of the way as the door opens
//   lights    every lamp, sign, window and machine registers a light (lights.ts)

import type { Solid } from './architecture.ts';
import { addLight } from './lights.ts';
import { aptFloor, apartmentShell, holedWall, interiors } from './apartments.ts';
import { MeshBuilder, addSphere, placement, v3 } from './mesh.ts';
import { pole, rbox, rotation, surface, tag, translation, turned, within } from './shapes.ts';
import { acUnit, bicycle, bikeStand, bins, clippedShrub, gardenLantern, gutter, hedge, lampPost as streetLamp, mailbox, playground, rainPipe, steppingStone, streetFurniture } from './island2-street.ts';
import {
	CERAMIC, CLOTH, FILL, LEAF, METAL, PAPER, PLASTIC, ROOM, RUG, TILE, WALL, WICKER, WOOD, glow,
	andon, art, ball, bin, block, bonsai, bottle, bowl, bx, calendar, card, carton, ceilingLight, chopsticks, curtain, deskLamp, doorLeaf, floorLamp, folded, framed, fruitBowl,
	daylight, handset, floorIs, inRoom, keyboard, skinned, suitcase, laptop, lean, mirror, monitor, monstera, mug, partition, pendant, penCup, pile, plate, pothos, put, rb, rod, rubberPlant, rug, scroll, shoes,
	slidingPanel, smooth, snakePlant, soft, tableLamp, tatami, tb, teapot, television, tissues, tn, tray, vase, wallClock, wallPlate
} from './interiors.ts';
import {
	armchair, bed, cabinet, chair, clothesRail, coatHooks, desk, dryingRack, fridge, futon, guitarOnStand, kitchen, lyingBook, officeChair, riceCooker,
	prism, shelving, sofa, speaker, table, tansu, teaSet, umbrellaStand, washingMachine, zabuton
} from './furniture.ts';
import { ISLAND2, SAPLINGS, edgeRadius2, groundHeight, island2Ground, type Vec3 } from './world.ts';

/** Materials 60..99 (shaders/materials-island2.glsl). */
export const IMAT = {
	GROUND: 60, ROCK: 61, CONCRETE: 62, GLASS: 63, TILE: 64, PANEL: 65, PRODUCTS: 66, SIGN: 67, VENDING: 68, METAL: 69,
	TIMBER: 70, CARPAINT: 71, RUBBER: 72, FACADE: 73, FOLIAGE: 74, SAND: 75, FABRIC: 76, DECK: 77, RED: 78, BLUE: 79,
	YELLOW: 80, LAMP: 81, WHITE: 82, MIRROR: 83, FASCIA: 84, LINING: 88, ART: 89, IRONLID: 90, SAFETY: 91, RENDER: 85, ROOM: 86, PLATE: 87
} as const;

const G = ISLAND2.ground, R = ISLAND2.radius;
const at = (u: number, y: number, v: number): Vec3 => [ISLAND2.x + u, G + y, ISLAND2.z + v];

// The footbridge: from the gate on the first island's rim to this island's rim, in a straight shallow arch.
const GATE: Vec3 = [ISLAND2.gate[0], groundHeight(ISLAND2.gate[0], ISLAND2.gate[1]) + 0.05, ISLAND2.gate[1]];
const LANDING: Vec3 = (() => {
	const dx = GATE[0] - ISLAND2.x, dz = GATE[2] - ISLAND2.z, l = Math.hypot(dx, dz);
	const rim = edgeRadius2(Math.atan2(dz, dx)) - 2.2;
	return [ISLAND2.x + (dx / l) * rim, G + 0.05, ISLAND2.z + (dz / l) * rim];
})();
const SPAN = Math.hypot(LANDING[0] - GATE[0], LANDING[2] - GATE[2]);
const DIR: [number, number] = [(LANDING[0] - GATE[0]) / SPAN, (LANDING[2] - GATE[2]) / SPAN];
const DECK_HALF = 0.85;
const deckY = (t: number) => GATE[1] + (LANDING[1] - GATE[1]) * t + 0.9 * Math.sin(Math.PI * t);
/** The footbridge in world terms, for the film and the lights. */
export const WALKWAY = { from: GATE, to: LANDING, length: SPAN };

// The konbini (u 6..18, v -12..-4, its glass front on the street side) and its door.
const SHOP = { u0: 6, u1: 18, v0: -12, v1: -4, h: 3.3, door: 12, doorHalf: 1.1 };
/** The strip window high in each of its side walls: v from, to; y from, to. */
const SHOP_WINDOW: [number, number, number, number] = [-10.8, -7.6, 1.75, 2.45];
/** The konbini's sliding door: where it is (world), and the solid that island2-extra.ts moves away as it opens. */
export const DOOR = { at: at(SHOP.door, 0, SHOP.v1), half: SHOP.doorHalf };
const doorSolid: Solid = { kind: 'box', x: DOOR.at[0], z: DOOR.at[2], hx: SHOP.doorHalf, hz: 0.08, yaw: 0 };
export function setDoorOpen(open: number) {
	doorSolid.x = open > 0.6 ? 1e6 : DOOR.at[0];
}
// The house (u -16.5..-7.5, v -12.5..-5.5), its door on the street side.
const HOME = { u0: -16.5, u1: -7.5, v0: -12.5, v1: -5.5, h: 3.0, door: -14.2 };
/** Its genkan: a well of stone setts inside the door, a step below the boards (x0..x1 by z0 to the door; y: its level). */
const GENKAN = { x0: HOME.door - 0.75, x1: HOME.door + 0.75, z0: HOME.v1 - 1.5, y: 0.085 };
/** The upper floor's real windows (along from, to; y from, to above street level): two in its north wall, one in its west end. */
const UP_NORTH: [number, number, number, number][] = [[-13.3, -11.1, 4.28, 5.38], [-7.3, -6.1, 4.78, 5.38]];
const UP_WEST: [number, number, number, number][] = [[-9.87, -8.37, 4.18, 5.38]];

export const ISLAND2_SOLIDS: Solid[] = [];

/**
 * The island's usable footprint, the one source of truth for where anything may be built: the rim's outline
 * (world.ts edgeRadius2) less FOOTPRINT.margin. buildIsland2() checks every vertex of every group it builds (what
 * stands above ground) against it, and the park's trees too, and throws in development (logs an error in a build)
 * if anything reaches over: nothing can creep off the edge again unnoticed. The footbridge alone is exempt.
 */
export const FOOTPRINT = {
	margin: 1.5,
	/** How far inside the margin line (u, v) lies, in metres (negative: over it). */
	inside: (u: number, v: number) => edgeRadius2(Math.atan2(v, u)) - FOOTPRINT.margin - Math.hypot(u, v)
};
/** The playground's safety-surface pad (centre and half sizes, island frame), well inside the footprint. */
export const PARK = { u: -6.6, v: 16.7, hu: 7.2, hv: 4.1 };
const footprintErrors: string[] = [];
function checkFootprint(name: string, b: MeshBuilder, fromVertex: number) {
	let worst = 1e9, at: number[] = [];
	for (let i = fromVertex; i < b.vertexCount; i++) {
		const o = i * MeshBuilder.STRIDE, u = b.data[o] - ISLAND2.x, y = b.data[o + 1] - G, v = b.data[o + 2] - ISLAND2.z;
		if (y < -0.3) continue;   // (the roots hanging under the rock)
		const m = FOOTPRINT.inside(u, v);
		if (m < worst) { worst = m; at = [u, y, v]; }
	}
	if (worst < 0) footprintErrors.push(`${name}: ${(-worst).toFixed(2)} m over the footprint at u ${at[0].toFixed(1)}, y ${at[1].toFixed(1)}, v ${at[2].toFixed(1)}`);
}
/** The island's window glass, apart from the rest: island2-extra.ts draws it blended, after everything opaque. */
const GLASS = new MeshBuilder();
GLASS.transform = placement(ISLAND2.x, G, ISLAND2.z);
export const pane = (c: Vec3, hx: number, hy: number, hz: number) => GLASS.box(c, hx, hy, hz, IMAT.GLASS);
export const glassMesh = () => GLASS.finish();
/**
 * The konbini's goods, one instance each (island2-extra.ts draws them): x, y, z, yaw | size, kind (0 bottle, 1 can,
 * 2 carton, 3 noodle cup, 4 snack bag), brand 0..1, label seed.
 */
export const PRODUCTS: number[] = [];
/** A run of goods along a shelf: from (u, y, v0) to v1 (or along u when `alongU`), facing `face`, two deep. */
function stock(u: number, y: number, v0: number, v1: number, face: number, kinds: number[], seed: number, alongU = false) {
	const widths = [0.075, 0.072, 0.085, 0.11, 0.125, 0.105, 0.23, 0.085];
	let h = seed * 977.13, at = v0, run = 0, kind = kinds[0], brand = 0;
	const rnd = () => (h = (h * 16807 + 0.37) % 1);
	while (at < v1 - 0.1) {
		if (run-- <= 0) {
			kind = kinds[Math.floor(rnd() * kinds.length)];
			brand = rnd();
			run = 3 + Math.floor(rnd() * 5);
		}
		const w = widths[kind];
		for (let row = 0; row < 2; row++) {
			const depth = (kind === 6 ? 0.1 : 0.07) + row * (kind === 6 ? 0.19 : 0.13), jig = (rnd() - 0.5) * 0.01;
			const p = alongU ? at2(at + w / 2, y, u - face * depth + jig) : at2(u - face * depth + jig, y, at + w / 2);
			const yaw = (alongU ? (face > 0 ? -Math.PI / 2 : Math.PI / 2) : face > 0 ? 0 : Math.PI) + (rnd() - 0.5) * 0.25;
			PRODUCTS.push(p[0], p[1], p[2], yaw, 0.92 + 0.12 * rnd(), kind, brand, rnd());
		}
		at += w;
	}
}
/** A polygon's outline with its corners rounded (radius r, a few steps each): for the goods that are prisms. */
function roundedOutline(corners: [number, number][], r: number, steps = 5): [number, number][] {
	const out: [number, number][] = [], n = corners.length;
	for (let k = 0; k < n; k++) {
		const p = corners[k], a = corners[(k + n - 1) % n], c = corners[(k + 1) % n];
		const da = Math.hypot(a[0] - p[0], a[1] - p[1]), dc = Math.hypot(c[0] - p[0], c[1] - p[1]);
		const ua = [(a[0] - p[0]) / da, (a[1] - p[1]) / da], uc = [(c[0] - p[0]) / dc, (c[1] - p[1]) / dc];
		const half = Math.acos(ua[0] * uc[0] + ua[1] * uc[1]) / 2, d = r / Math.tan(half);
		// (a quadratic curve from the point d along one edge to the point d along the next, through the corner)
		for (let i = 0; i <= steps; i++) {
			const t = i / steps, w0 = (1 - t) * (1 - t), w1 = 2 * t * (1 - t), w2 = t * t;
			out.push([w0 * (p[0] + ua[0] * d) + w1 * p[0] + w2 * (p[0] + uc[0] * d), w0 * (p[1] + ua[1] * d) + w1 * p[1] + w2 * (p[1] + uc[1] * d)]);
		}
	}
	return out;
}
/**
 * The goods' shapes, one mesh each (island2-extra.ts instances them; shaders/island2-products.frag prints them): a
 * PET bottle, a can, a carton, a cup of noodles, a bag of snacks, an onigiri, a bento tray, a sandwich in its wedge.
 * Each stands on y = 0 and shows its face towards +x.
 */
export const PRODUCT_SHAPES: ((m: MeshBuilder) => void)[] = [
	(m) => turned(m, [0, 0, 0], [[0.022, 0], [0.031, 0.004], [0.033, 0.012], [0.031, 0.022], [0.033, 0.032], [0.033, 0.13], [0.026, 0.16], [0.014, 0.185], [0.014, 0.205], [0.017, 0.207], [0.017, 0.225], [0.012, 0.227], [0, 0.227]], 24, 0),
	(m) => turned(m, [0, 0, 0], [[0.022, 0], [0.029, 0.003], [0.033, 0.01], [0.033, 0.108], [0.03, 0.116], [0.027, 0.12], [0.025, 0.118], [0, 0.117]], 24, 0),
	(m) => { rbox(m, [0, 0.092, 0], 0.035, 0.092, 0.06, 0, 0.004); rbox(m, [0, 0.192, 0], 0.03, 0.008, 0.06, 0, 0.004); },
	(m) => turned(m, [0, 0, 0], [[0.034, 0], [0.037, 0.004], [0.05, 0.094], [0.054, 0.098], [0.054, 0.103], [0.05, 0.106], [0, 0.108]], 24, 0),
	(m) => {
		// (A bag: two sheets sealed round their edge, full in the middle; a crimped seam top and bottom.)
		for (const side of [-1, 1])
			surface(m, 8, 10, (u, v) => {
				const z = (u - 0.5) * 0.11, y = 0.015 + v * 0.13, full = Math.sqrt(Math.max(0, 1 - Math.pow(Math.abs(u * 2 - 1), 3)) * Math.max(0, 1 - Math.pow(Math.abs(v * 2 - 1), 4)));
				return [side * (0.003 + 0.022 * full), y, z];
			}, 0, { flip: side < 0 });
		for (const y of [0.0075, 0.1525]) rbox(m, [0, y, 0], 0.003, 0.0075, 0.055, 0, 0.002);
	},
	(m) => within(m, rotation('z', Math.PI / 2), () => prism(m, [0, 0], roundedOutline([[0.004, -0.052], [0.004, 0.052], [0.108, 0]], 0.016), -0.019, 0.019)),
	(m) => { rbox(m, [0, 0.014, 0], 0.11, 0.014, 0.08, 0, 0.01); rbox(m, [0, 0.033, 0], 0.105, 0.007, 0.075, 0, 0.006); },
	(m) => within(m, rotation('z', Math.PI / 2), () => prism(m, [0, 0], roundedOutline([[0.002, -0.06], [0.002, 0.06], [0.112, -0.06]], 0.007, 3), -0.034, 0.034))
];
const at2 = (u: number, y: number, v: number): Vec3 => [ISLAND2.x + u, ISLAND2.ground + y, ISLAND2.z + v];

/** A slab between y - hy and y + hy over [x0, x1] x [z0, z1], with a rectangular hole (the stairwell): four pieces. */
function slabWithHole(b: MeshBuilder, mat: number, y: number, hy: number, x0: number, x1: number, z0: number, z1: number, hole: [number, number, number, number]) {
	const [hx0, hx1, hz0, hz1] = hole;
	for (const [p0, p1, q0, q1] of [[x0, hx0, z0, z1], [hx1, x1, z0, z1], [hx0, hx1, z0, hz0], [hx0, hx1, hz1, z1]])
		if (p1 - p0 > 0.02 && q1 - q0 > 0.02) b.box([(p0 + p1) / 2, y, (q0 + q1) / 2], (p1 - p0) / 2, hy, (q1 - q0) / 2, mat);
}

/** A handrail: posts along `pts` (local frame) and a top rail, of round steel. */
export function railing(b: MeshBuilder, pts: Vec3[], h = 1.0, mat: number = IMAT.METAL) {
	for (let i = 0; i < pts.length - 1; i++) {
		const [a, c] = [pts[i], pts[i + 1]], n = Math.max(1, Math.round(Math.hypot(c[0] - a[0], c[2] - a[2]) / 0.9));
		for (let k = 0; k <= n; k++) {
			const p: Vec3 = [a[0] + ((c[0] - a[0]) * k) / n, a[1] + ((c[1] - a[1]) * k) / n, a[2] + ((c[2] - a[2]) * k) / n];
			b.tube([p, [p[0], p[1] + h, p[2]]], [0.016, 0.016], 6, mat);
		}
		for (const y of [h, h * 0.5]) b.tube([[a[0], a[1] + y, a[2]], [c[0], c[1] + y, c[2]]], [y === h ? 0.024 : 0.012, y === h ? 0.024 : 0.012], 8, mat);
	}
}
/** A downpipe from the eave to the ground with its two bends, and its brackets. */
export function downpipe(b: MeshBuilder, u: number, v: number, top: number, out: [number, number]) {
	rainPipe(b, u, v, top, out, IMAT.METAL);   // (island2-street.ts: hopper head, swan neck, brackets, shoe)
}
const solidBox = (u0: number, u1: number, v0: number, v1: number, top?: number) =>
	ISLAND2_SOLIDS.push({ kind: 'box', x: ISLAND2.x + (u0 + u1) / 2, z: ISLAND2.z + (v0 + v1) / 2, hx: Math.abs(u1 - u0) / 2, hz: Math.abs(v1 - v0) / 2, yaw: 0, top: top === undefined ? undefined : G + top });
const solidPost = (u: number, v: number, r: number) => ISLAND2_SOLIDS.push({ kind: 'circle', x: ISLAND2.x + u, z: ISLAND2.z + v, r });

/** The second island's ground, the footbridge's deck and the floors built there: the height at (x, z), or null outside them. */
/**
 * ... `y`: the walker's feet, where it matters which storey they are on (the house's stair and upper floor).
 */
export function island2Floor(x: number, z: number, y?: number): number | null {
	const u = x - ISLAND2.x, v = z - ISLAND2.z;
	if (Math.hypot(u, v) < edgeRadius2(Math.atan2(v, u)) - 0.9) {
		if (u > SHOP.u0 && u < SHOP.u1 && v > SHOP.v0 && v < SHOP.v1) return G + 0.12;
		// The house: its stair climbs along the east wall (its height by how far along it one is); whoever is already
		// upstairs stands on the upper floor, which reaches out over the door and the carport.
		if (u > HOME.u1 - 1.2 && u < HOME.u1 - 0.3 && v > HOME.v1 - 4.65 && v < HOME.v1 - 0.75) return G + 0.3 + ((HOME.v1 - 0.75 - v) / 3.9) * 2.95;
		if (y !== undefined && y > G + 2.6 && u > HOME.u0 + 1.3 && u < HOME.u1 + 3.3 && v > HOME.v0 + 0.7 && v < HOME.v1 + 1.4) return G + HOME.h + 0.44;
		if (u > GENKAN.x0 && u < GENKAN.x1 && v > GENKAN.z0 && v < HOME.v1) return G + GENKAN.y;
		if (u > HOME.u0 && u < HOME.u1 && v > HOME.v0 && v < HOME.v1) return G + 0.16;
		// The block of flats: its floors, galleries, stair and balconies (apartments.ts).
		const apt = aptFloor(u, v, y === undefined ? undefined : y - G);
		if (apt !== null) return G + apt;
		// The pavements stand a kerb's height over the street; elsewhere the turf, knolls and all.
		if (u > -24.6 && u < 22.5 && ((v > 0.9 && v < 2.8) || (v > 9.2 && v < 11))) return G + 0.13;
		return island2Ground(x, z);
	}
	const t = ((x - GATE[0]) * DIR[0] + (z - GATE[2]) * DIR[1]) / SPAN;
	const side = (x - GATE[0]) * DIR[1] - (z - GATE[2]) * DIR[0];
	if (t > -0.02 && t < 1.02 && Math.abs(side) < DECK_HALF) return deckY(Math.min(1, Math.max(0, t)));
	return null;
}

/**
 * A window built into a wall that faces along v (`axis` 'v') or along u: a frame standing proud of the wall with a
 * head and a projecting sill, the pane set back in it. `real`: the wall has an opening here and the room behind is
 * there to be seen; otherwise a card behind the pane shows a room that is not (materials-island2.glsl, ROOM).
 * `face`: the wall's outer face (its v, or its u), `side`: which way it looks.
 */
function wallWindow(b: MeshBuilder, axis: 'u' | 'v', along: number, y0: number, w: number, hh: number, face: number, side: 1 | -1, mullions = 1, real = false) {
	const yc = y0 + hh / 2, d = face + side * 0.05;
	const put = (a: number, y: number, off: number, ha: number, hy: number, hd: number, mat: number, r = 0.008) =>
		axis === 'v' ? rbox(b, [a, y, face + side * off], ha, hy, hd, mat, r) : rbox(b, [face + side * off, y, a], hd, hy, ha, mat, r);
	for (const da of [-w / 2, w / 2]) put(along + da, yc, 0.05, 0.04, hh / 2 + 0.04, 0.06, IMAT.METAL);
	put(along, yc + hh / 2, 0.05, w / 2 + 0.04, 0.04, 0.06, IMAT.METAL);
	put(along, yc - hh / 2, 0.05, w / 2 + 0.04, 0.04, 0.06, IMAT.METAL);
	for (let k = 1; k <= mullions; k++) put(along - w / 2 + (w * k) / (mullions + 1), yc, 0.04, 0.018, hh / 2, 0.04, IMAT.METAL, 0.005);
	put(along, y0 - 0.075, 0.07, w / 2 + 0.1, 0.03, 0.1, IMAT.CONCRETE);                     // the sill, with its drip
	put(along, y0 + hh + 0.075, 0.06, w / 2 + 0.07, 0.022, 0.085, IMAT.METAL, 0.005);        // a flashing over the head
	// A deep surround round the opening (head, jambs, sill board), standing 16 cm out of the wall: the window reads as
	// set into a reveal, with a dark sealant joint where the surround meets the wall.
	const sw = w / 2 + 0.16, sh = hh / 2 + 0.16;
	put(along, yc + sh - 0.03, 0.09, sw, 0.03, 0.09, IMAT.CONCRETE, 0.006);
	put(along, yc - sh + 0.03, 0.1, sw, 0.03, 0.1, IMAT.CONCRETE, 0.006);
	for (const s2 of [-1, 1]) put(along + s2 * (sw - 0.03), yc, 0.09, 0.03, sh, 0.09, IMAT.CONCRETE, 0.006);
	for (const s2 of [-1, 1]) put(along + s2 * (sw + 0.006), yc, 0.004, 0.006, sh + 0.006, 0.004, IMAT.RUBBER, 0.002);
	put(along, yc + sh + 0.006, 0.004, sw + 0.012, 0.006, 0.004, IMAT.RUBBER, 0.002);
	if (axis === 'v') {
		if (!real) b.box([along, yc, face + side * 0.006], w / 2, hh / 2, 0.004, IMAT.ROOM, 1, '', true);
		pane([along, yc, d + side * 0.012], w / 2, hh / 2, 0.005);
	} else {
		if (!real) b.box([face + side * 0.006, yc, along], 0.004, hh / 2, w / 2, IMAT.ROOM, 1, '', true);
		pane([d + side * 0.012, yc, along], 0.005, hh / 2, w / 2);
	}
}

/** Trims on a box of a building: an angle up each corner, pilaster strips along its walls, a string course. */
function trims(b: MeshBuilder, u0: number, u1: number, v0: number, v1: number, y0: number, y1: number, mat: number, opts: { step?: number; course?: number; sides?: string } = {}) {
	const sides = opts.sides ?? 'nsew', yc = (y0 + y1) / 2, hy = (y1 - y0) / 2;
	for (const u of [u0, u1]) for (const v of [v0, v1]) rbox(b, [u + (u === u0 ? -0.012 : 0.012), yc, v + (v === v0 ? -0.012 : 0.012)], 0.05, hy, 0.05, mat, 0.01);
	const step = opts.step ?? 0;
	if (step > 0) {
		const nu = Math.round((u1 - u0) / step), nv = Math.round((v1 - v0) / step);
		for (let k = 1; k < nu; k++) {
			const u = u0 + ((u1 - u0) * k) / nu;
			if (sides.includes('n')) rbox(b, [u, yc, v0 - 0.012], 0.035, hy, 0.02, mat, 0.006);
			if (sides.includes('s')) rbox(b, [u, yc, v1 + 0.012], 0.035, hy, 0.02, mat, 0.006);
		}
		for (let k = 1; k < nv; k++) {
			const v = v0 + ((v1 - v0) * k) / nv;
			if (sides.includes('w')) rbox(b, [u0 - 0.012, yc, v], 0.02, hy, 0.035, mat, 0.006);
			if (sides.includes('e')) rbox(b, [u1 + 0.012, yc, v], 0.02, hy, 0.035, mat, 0.006);
		}
	}
	if (opts.course !== undefined) {
		const y = opts.course;
		if (sides.includes('n')) rbox(b, [(u0 + u1) / 2, y, v0 - 0.02], (u1 - u0) / 2 + 0.03, 0.035, 0.03, mat, 0.008);
		if (sides.includes('s')) rbox(b, [(u0 + u1) / 2, y, v1 + 0.02], (u1 - u0) / 2 + 0.03, 0.035, 0.03, mat, 0.008);
		if (sides.includes('w')) rbox(b, [u0 - 0.02, y, (v0 + v1) / 2], 0.03, 0.035, (v1 - v0) / 2 + 0.03, mat, 0.008);
		if (sides.includes('e')) rbox(b, [u1 + 0.02, y, (v0 + v1) / 2], 0.03, 0.035, (v1 - v0) / 2 + 0.03, mat, 0.008);
	}
}

/** A plain service door in a wall facing along v: its frame proud of the wall, the leaf, a lever, a threshold. */
function serviceDoor(b: MeshBuilder, u: number, face: number, side: 1 | -1, y0 = 0.14) {
	for (const du of [-0.5, 0.5]) rbox(b, [u + du, y0 + 1.05, face + side * 0.04], 0.05, 1.1, 0.06, IMAT.METAL, 0.008);
	rbox(b, [u, y0 + 2.12, face + side * 0.04], 0.55, 0.05, 0.06, IMAT.METAL, 0.008);
	rbox(b, [u, y0 + 1.04, face + side * 0.012], 0.45, 1.04, 0.014, IMAT.CARPAINT, 0.006);
	rbox(b, [u, y0 + 0.25, face + side * 0.03], 0.36, 0.09, 0.006, IMAT.METAL, 0.004);   // a kick plate
	b.tube([[u + 0.36, y0 + 1.0, face + side * 0.03], [u + 0.36, y0 + 1.0, face + side * 0.08], [u + 0.24, y0 + 1.0, face + side * 0.08]], [0.012, 0.012, 0.012], 8, IMAT.METAL);
	rbox(b, [u, y0 - 0.02, face + side * 0.12], 0.6, 0.03, 0.14, IMAT.CONCRETE, 0.008);
}

function lampPost(b: MeshBuilder, u: number, v: number, reach: [number, number]) {
	streetLamp(b, u, v, reach);   // (island2-street.ts: base plate, tapered column, bent arm, lantern)
}

/**
 * A drinks machine, as they stand on every corner: a painted steel cabinet on four feet; behind the glass of its lit
 * case three shelves of sample bottles and cans, a button and a price tag under each; the coin panel (slot, note
 * reader, display, return cup); a poster panel; the delivery chute behind its flap; vents in its flanks. `face`: which
 * way (along v) its front looks.
 */
function vending(b: MeshBuilder, u: number, v: number, face: 1 | -1) {
	const paint = [IMAT.WHITE, IMAT.RED, IMAT.BLUE][Math.abs(Math.round(u * 1.7 + v * 3)) % 3];
	const colours = [IMAT.RED, IMAT.WHITE, IMAT.BLUE, IMAT.YELLOW, IMAT.METAL, IMAT.TIMBER];
	const W = 0.5, H = 1.84, d = (k: number) => v + face * k;   // d(k): k metres towards the front from the machine's middle
	for (const su of [-1, 1]) for (const sd of [-1, 1]) pole(b, [u + su * 0.42, 0, d(sd * 0.27)], [u + su * 0.42, 0.075, d(sd * 0.27)], 0.032, 0.026, 10, IMAT.RUBBER);
	rbox(b, [u, 0.07 + (H - 0.07) / 2, d(-0.095)], W, (H - 0.07) / 2, 0.265, paint, 0.022, 0.75);
	rbox(b, [u, H + 0.012, d(-0.02)], W + 0.008, 0.014, 0.348, IMAT.METAL, 0.01);
	// The door: a slab standing proud of the cabinet, open where the lit case shows through: below it the lower panel,
	// above it a rail, a stile either side.
	const y0 = 0.98, y1 = 1.73, F = 0.33, DM = 0.26, DH = 0.092;   // (the door's pieces reach from the case's back to its front)
	rbox(b, [u, (0.1 + y0) / 2, d(DM)], W - 0.008, (y0 - 0.1) / 2, DH, paint, 0.012);
	rbox(b, [u, (y1 + H - 0.01) / 2, d(DM)], W - 0.008, (H - 0.01 - y1) / 2, DH, paint, 0.012);
	for (const su of [-1, 1]) rbox(b, [u + su * (W - 0.04), (y0 + y1) / 2, d(DM)], 0.032, (y1 - y0) / 2, DH, paint, 0.012);
	// The case: a white back, a lamp under its head, three shelves; on each a row of samples.
	b.box([u, (y0 + y1) / 2, d(0.176)], W - 0.07, (y1 - y0) / 2, 0.004, IMAT.WHITE);
	b.box([u, y1 - 0.012, d(0.26)], W - 0.08, 0.008, 0.06, IMAT.LAMP);
	for (let row = 0; row < 3; row++) {
		const ys = y0 + 0.012 + row * 0.25;
		b.box([u, ys - 0.006, d(0.25)], W - 0.07, 0.007, 0.07, IMAT.METAL);
		rbox(b, [u, ys - 0.03, d(0.325)], W - 0.075, 0.02, 0.006, IMAT.WHITE, 0.004);       // the strip of price tags
		for (let k = 0; k < 8; k++) {
			const x = u - 0.371 + k * 0.106, kind = (k * 5 + row * 3 + Math.round(u * 3)) % 7, tall = kind < 3;
			const mat = colours[(k * 7 + row * 5 + Math.round(u * 5)) % colours.length], r = tall ? 0.031 : 0.033, h = tall ? 0.2 : 0.122;
			// A bottle (shoulders, a neck, a cap) or a can (a rolled rim top and bottom).
			if (tall) turned(b, [x, ys, d(0.255)], [[r * 0.9, 0], [r, 0.012], [r, h * 0.6], [r * 0.82, h * 0.72], [r * 0.4, h * 0.86], [r * 0.4, h * 0.94]], 10, mat);
			else turned(b, [x, ys, d(0.255)], [[r * 0.86, 0], [r, 0.008], [r, h - 0.01], [r * 0.84, h]], 10, mat);
			turned(b, [x, ys + (tall ? h * 0.94 : h), d(0.255)], tall ? [[r * 0.44, 0], [r * 0.44, 0.016], [0, 0.017]] : [[r * 0.84, 0], [0, 0.001]], 10, tall ? IMAT.WHITE : IMAT.METAL);
			b.box([x, ys - 0.03, d(0.333)], 0.013, 0.008, 0.003, k % 4 === 3 ? IMAT.RED : IMAT.BLUE);   // its button
		}
	}
	pane([u, (y0 + y1) / 2, d(0.345)], W - 0.07, (y1 - y0) / 2, 0.003);
	// The coin panel: a brushed plate with the slot, the note reader's mouth, a small lit display, the return cup.
	const cx = u + face * 0.3;
	rbox(b, [cx, 0.78, d(F + 0.022)], 0.14, 0.15, 0.006, IMAT.METAL, 0.006);
	b.box([cx + 0.05, 0.86, d(F + 0.029)], 0.004, 0.022, 0.002, IMAT.RUBBER);
	b.box([cx - 0.04, 0.8, d(F + 0.029)], 0.045, 0.006, 0.002, IMAT.RUBBER);
	b.box([cx - 0.04, 0.875, d(F + 0.029)], 0.05, 0.018, 0.002, IMAT.LAMP);
	rbox(b, [cx + 0.04, 0.69, d(F + 0.03)], 0.045, 0.035, 0.01, IMAT.RUBBER, 0.008);
	pole(b, [cx - 0.07, 0.7, d(F + 0.026)], [cx - 0.07, 0.7, d(F + 0.05)], 0.014, 0.012, 10, IMAT.METAL);
	// A poster panel (nothing printed on it), and the delivery chute: a dark mouth with a lip and a hinged flap.
	rbox(b, [u - face * 0.13, 0.72, d(F + 0.022)], 0.27, 0.19, 0.004, IMAT.WHITE, 0.004);
	rbox(b, [u, 0.3, d(F + 0.01)], W - 0.09, 0.12, 0.014, IMAT.RUBBER, 0.01);
	rbox(b, [u, 0.3, d(F + 0.026)], W - 0.11, 0.095, 0.004, IMAT.METAL, 0.004);
	rbox(b, [u, 0.41, d(F + 0.03)], W - 0.1, 0.012, 0.01, IMAT.METAL, 0.006);
	rbox(b, [u, 0.14, d(F + 0.022)], W - 0.02, 0.03, 0.004, IMAT.METAL, 0.004);                 // kick plate
	// Vents low on both flanks, for the compressor.
	for (const su of [-1, 1]) for (let k = 0; k < 6; k++) b.box([u + su * (W + 0.002), 0.2 + k * 0.035, d(-0.15)], 0.003, 0.009, 0.13, IMAT.RUBBER);
	addLight({ pos: at(u, 1.2, v + face * 0.9), color: [2.2, 2.6, 3.0], range: 4.5, always: 1 });
	solidBox(u - 0.5, u + 0.5, v - 0.36, v + 0.36);
}

function konbini(b: MeshBuilder) {
	const { u0, u1, v0, v1, h, door, doorHalf } = SHOP;
	const cu = (u0 + u1) / 2, cv = (v0 + v1) / 2;
	// Floor slab, back and side walls, the roof with its parapet, and the sign band over the glass front.
	b.box([cu, 0.06, cv], (u1 - u0) / 2, 0.06, (v1 - v0) / 2, IMAT.TILE);
	rbox(b, [cu, h / 2, v0 + 0.09], (u1 - u0) / 2, h / 2, 0.09, IMAT.CONCRETE, 0.035, 0.85);
	// (The side walls each have a real strip window high up: SHOP_WINDOW.)
	holedWall(b, 'u', u0, u0 + 0.18, v0 + 0.18, v1, 0, h, [SHOP_WINDOW], IMAT.CONCRETE);
	holedWall(b, 'u', u1 - 0.18, u1, v0 + 0.18, v1, 0, h, [SHOP_WINDOW], IMAT.CONCRETE);
	b.box([cu, h + 0.12, cv], (u1 - u0) / 2 + 0.25, 0.12, (v1 - v0) / 2 + 0.25, IMAT.CONCRETE);
	b.box([cu, h - 0.32, v1 + 0.12], (u1 - u0) / 2 + 0.25, 0.34, 0.1, IMAT.SIGN, 1, '', true);
	addLight({ pos: at(cu, h - 0.3, v1 + 1.3), color: [3.2, 3.6, 4.2], range: 9, always: 1 });
	// The glass front: mullions, panes either side of the doorway, a transom over it.
	for (const u of [u0 + 0.06, u0 + 2.5, door - doorHalf - 0.06, door + doorHalf + 0.06, u1 - 2.5, u1 - 0.06]) b.box([u, (h - 0.66) / 2, v1], 0.05, (h - 0.66) / 2, 0.05, IMAT.METAL);
	b.box([cu, 0.03, v1], (u1 - u0) / 2, 0.03, 0.05, IMAT.METAL);
	for (const [a, c] of [[u0, door - doorHalf], [door + doorHalf, u1]]) pane([(a + c) / 2, (h - 0.66) / 2 + 0.03, v1], (c - a) / 2, (h - 0.66) / 2 - 0.03, 0.008);
	pane([door, 2.38, v1], doorHalf, 0.26, 0.008);
	// A canopy over the front on slim brackets, its fascia lit from inside; the same sign band wraps the two sides.
	rbox(b, [cu, h - 0.02, v1 + 0.95], (u1 - u0) / 2 + 0.25, 0.06, 0.85, IMAT.METAL, 0.02);
	b.box([cu, h - 0.2, v1 + 1.78], (u1 - u0) / 2 + 0.25, 0.14, 0.03, IMAT.FASCIA);
	for (const u of [u0 - 0.15, u1 + 0.15]) b.box([u, h - 0.32, cv + 0.2], 0.1, 0.34, (v1 - v0) / 2 + 0.2, IMAT.SIGN, 1, '', true);
	for (const u of [u0 + 0.3, cu - 3, cu + 3, u1 - 0.3]) b.tube([[u, h - 0.5, v1 + 0.08], [u, h - 0.08, v1 + 1.5]], [0.02, 0.02], 8, IMAT.METAL);
	// The plinth the walls stand on, a coping along the parapet, two roof units with their ducts, downpipes at the back.
	b.box([cu, 0.1, v0 - 0.03], (u1 - u0) / 2 + 0.03, 0.12, 0.03, IMAT.CONCRETE);
	for (const u of [u0 - 0.03, u1 + 0.03]) b.box([u, 0.1, cv], 0.03, 0.12, (v1 - v0) / 2, IMAT.CONCRETE);
	rbox(b, [cu, h + 0.3, v0 + 0.1], (u1 - u0) / 2 + 0.25, 0.06, 0.14, IMAT.METAL, 0.02);
	for (const u of [u0 - 0.13, u1 + 0.13]) rbox(b, [u, h + 0.3, cv], 0.14, 0.06, (v1 - v0) / 2 + 0.25, IMAT.METAL, 0.02);
	for (const u of [cu - 2.5, cu + 2.2]) {
		rbox(b, [u, h + 0.62, cv - 1], 0.7, 0.36, 0.5, IMAT.WHITE, 0.03);
		b.tube([[u - 0.25, h + 0.99, cv - 1], [u + 0.25, h + 0.99, cv - 1]], [0.3, 0.3], 20, IMAT.RUBBER, { capEnd: true });
		b.tube([[u + 0.7, h + 0.5, cv - 1], [u + 1.4, h + 0.5, cv - 1], [u + 1.4, h + 0.3, cv - 1]], [0.07, 0.07, 0.07], 10, IMAT.METAL);
	}
	downpipe(b, u0 + 0.5, v0, h + 0.2, [0, -0.2]);
	downpipe(b, u1 - 0.5, v0, h + 0.2, [0, -0.2]);
	// What breaks the walls up outside: steel angles up the corners, pilaster strips every few metres, a string
	// course at the sign band's foot; at the back the staff door under its lamp, a louvred vent, the meter cupboard;
	// a high strip window in each side wall.
	trims(b, u0, u1, v0, v1, 0.22, h - 0.66, IMAT.METAL, { step: 2.7, sides: 'new' });
	trims(b, u0, u1, v0, v1, 0.22, h, IMAT.METAL, { course: h - 0.7, sides: 'n' });
	// The precast panels' sealant joints, halfway between the pilaster strips; a drip groove over the plinth.
	for (const du of [1.5, 4.5, 10.5]) rbox(b, [u0 + du, (h - 0.44) / 2, v0 - 0.004], 0.008, (h - 0.88) / 2, 0.006, IMAT.RUBBER, 0.003);
	for (const u of [u0 - 0.004, u1 + 0.004]) for (const v of [v0 + 1.33, v0 + 4.0, v0 + 6.67]) rbox(b, [u, (h - 0.44) / 2, v], 0.006, (h - 0.88) / 2, 0.008, IMAT.RUBBER, 0.003);
	rbox(b, [cu, 0.26, v0 - 0.006], (u1 - u0) / 2, 0.008, 0.006, IMAT.RUBBER, 0.003);
	serviceDoor(b, u0 + 2.2, v0, -1);
	rbox(b, [u0 + 2.2, 2.55, v0 - 0.1], 0.16, 0.05, 0.1, IMAT.METAL, 0.01);
	b.box([u0 + 2.2, 2.49, v0 - 0.1], 0.12, 0.012, 0.07, IMAT.PANEL);
	addLight({ pos: at(u0 + 2.2, 2.3, v0 - 0.45), color: [1.5, 1.6, 1.7], range: 5 });
	rbox(b, [cu + 1.5, 2.2, v0 - 0.03], 0.45, 0.3, 0.03, IMAT.METAL, 0.008);
	for (let k = 0; k < 7; k++) b.beam([[cu + 1.08, 1.97 + k * 0.075, v0 - 0.075], [cu + 1.92, 1.97 + k * 0.075, v0 - 0.075]], 0.03, 0.006, IMAT.METAL, [0, 0.7, -0.7]);
	rbox(b, [u1 - 2.4, 1.3, v0 - 0.09], 0.35, 0.5, 0.09, IMAT.WHITE, 0.012);
	rbox(b, [u1 - 2.4, 1.3, v0 - 0.185], 0.3, 0.44, 0.005, IMAT.METAL, 0.004);
	b.tube([[u1 - 2.4, 0.8, v0 - 0.06], [u1 - 2.4, 0.14, v0 - 0.06]], [0.02, 0.02], 8, IMAT.METAL);
	wallWindow(b, 'u', cv - 1.2, 1.75, 3.2, 0.7, u0, -1, 3, true);
	wallWindow(b, 'u', cv - 1.2, 1.75, 3.2, 0.7, u1, 1, 3, true);
	// Bollards before the glass, a mat at the door, the ATM corner's lit panel.
	for (const u of [u0 + 4.6, u0 + 5.6, door + 2.2, door + 3.2, u1 - 2.9]) {
		b.tube([[u, 0, v1 + 2.2], [u, 0.8, v1 + 2.2]], [0.06, 0.06], 12, IMAT.YELLOW, { capEnd: true });
		solidPost(u, v1 + 2.2, 0.12);
	}
	// A band of plain posters low on the glass (no words on them), and the lot's parking sign on its post.
	[IMAT.RED, IMAT.WHITE, IMAT.YELLOW, IMAT.BLUE, IMAT.WHITE, IMAT.RED].forEach((mat, k) => {
		const pu = k < 3 ? u0 + 0.5 + k * 1.15 : door + doorHalf + 0.55 + (k - 3) * 1.15;
		rbox(b, [pu + 0.45, 0.62, v1 - 0.03], 0.45, 0.3, 0.004, mat, 0.003);
	});
	b.tube([[u1 + 0.9, 0, v1 + 0.4], [u1 + 0.9, 2.5, v1 + 0.4]], [0.03, 0.03], 10, IMAT.METAL);
	rbox(b, [u1 + 0.9, 2.2, v1 + 0.44], 0.3, 0.3, 0.012, IMAT.BLUE, 0.01);
	rbox(b, [u1 + 0.9, 2.2, v1 + 0.455], 0.16, 0.2, 0.004, IMAT.WHITE, 0.003);
	solidPost(u1 + 0.9, v1 + 0.4, 0.12);
	b.box([door, 2.1, v1], doorHalf + 0.06, 0.03, 0.06, IMAT.METAL);
	// Inside, what belongs to the building: a suspended ceiling of tiles in a grid, laminated wall panels (cut out at
	// the side windows). Everything that stands in the shop: shopInterior().
	bx(b, [ROOM.WALL, 10], [cu, h - 0.02, cv], (u1 - u0) / 2 - 0.2, 0.02, (v1 - v0) / 2 - 0.2, 'y+');
	skinned(b, [ROOM.WALL, 11], (m) => {
		b.box([cu, h / 2, v0 + 0.2], (u1 - u0) / 2 - 0.2, h / 2, 0.012, m);
		holedWall(b, 'u', u0 + 0.188, u0 + 0.212, v0 + 0.2, v1 - 0.06, 0, h, [SHOP_WINDOW], m);
		holedWall(b, 'u', u1 - 0.212, u1 - 0.188, v0 + 0.2, v1 - 0.06, 0, h, [SHOP_WINDOW], m);
	});
	// Walls one cannot walk through: back, sides, and the front either side of the door; the door itself moves.
	solidBox(u0, u1, v0 - 0.1, v0 + 0.15);
	solidBox(u0 - 0.1, u0 + 0.15, v0, v1);
	solidBox(u1 - 0.15, u1 + 0.1, v0, v1);
	solidBox(u0, door - doorHalf, v1 - 0.08, v1 + 0.08);
	solidBox(door + doorHalf, u1, v1 - 0.08, v1 + 0.08);
	ISLAND2_SOLIDS.push(doorSolid);
	// Outside: three vending machines, bins, a bicycle stand of bent tube, and the lot's lamp.
	for (const u of [u0 + 0.8, u0 + 1.9, u0 + 3.0]) vending(b, u, v1 + 0.5, 1);
	bins(b, u1 - 0.6, v1 + 0.45, 1);
	// (the stand to the east of the door, clear of the way in)
	bikeStand(b, u1 - 2.6, v1 + 0.9, 4);
	bicycle(b, u1 - 2.9, v1 + 1.25, Math.PI / 2 + 0.06, IMAT.BLUE);
	bicycle(b, u1 - 4.1, v1 + 1.2, Math.PI / 2 - 0.1, IMAT.WHITE);
	lampPost(b, u1 + 0.8, v1 + 5.2, [-1.6, 0]);
}

function house(b: MeshBuilder) {
	const { u0, u1, v0, v1, h, door } = HOME;
	const cu = (u0 + u1) / 2, cv = (v0 + v1) / 2;
	// The ground floor's oak boards, cut out for the genkan: a well of stone setts inside the door, a step below the
	// floor (the boards are not laid over the setts: each has its own piece of the plan).
	slabWithHole(b, ROOM.FLOOR, 0.08, 0.08, u0, u1, v0, v1, [GENKAN.x0, GENKAN.x1, GENKAN.z0, v1]);
	bx(b, TILE.setts, [door, GENKAN.y - 0.03, (GENKAN.z0 + v1) / 2], (GENKAN.x1 - GENKAN.x0) / 2, 0.03, (v1 - GENKAN.z0) / 2, 'y-');
	// Concrete on the north and west, timber cladding east; the street side is a wall of glass beside the door.
	// (The north and west walls have real openings: two high windows over the kitchen and the shelves, a tall slit west.)
	const northHoles: [number, number, number, number][] = [[u0 + 1.3, u0 + 3.1, 1.9, 2.5], [u1 - 3.5, u1 - 1.7, 1.9, 2.5]];
	const westHoles: [number, number, number, number][] = [[cv + 0.05, cv + 0.75, 0.5, 2.6]];
	holedWall(b, 'v', v0, v0 + 0.2, u0, u1, 0, h, northHoles, IMAT.CONCRETE);
	holedWall(b, 'u', u0, u0 + 0.2, v0 + 0.2, v1, 0, h, westHoles, IMAT.CONCRETE);
	rbox(b, [u1 - 0.1, h / 2, cv], 0.1, h / 2, (v1 - v0) / 2, IMAT.TIMBER, 0.035, 0.85);
	// The roof slab, with the stairwell cut through it (the stair climbs through here to the upper floor).
	slabWithHole(b, IMAT.CONCRETE, h + 0.14, 0.14, u0 - 0.5, u1 + 0.5, v0 - 0.5, v1 + 1.5, [u1 - 1.25, u1 - 0.27, v1 - 4.7, v1 - 0.7]);
	rbox(b, [door - 1.4, h / 2, v1 - 0.1], 0.9, h / 2, 0.1, IMAT.CONCRETE, 0.035, 0.85);
	b.box([door, 2.55, v1 - 0.1], 0.5, 0.45, 0.1, IMAT.TIMBER);
	pane([(door + 0.5 + u1) / 2, 1.3, v1 - 0.05], (u1 - door - 0.5) / 2, 1.22, 0.008);
	b.box([(door + 0.5 + u1) / 2, 2.76, v1 - 0.08], (u1 - door - 0.5) / 2, 0.24, 0.08, IMAT.TIMBER);
	for (const u of [door + 0.55, (door + 0.5 + u1) / 2, u1 - 0.25]) b.box([u, 1.3, v1 - 0.05], 0.04, 1.3, 0.05, IMAT.METAL);
	// The upper floor: a timber-clad box that slides out over the entrance and the carport, a ribbon of glass along
	// its street side; a parapet coping, a gutter, a downpipe.
	{
		const y0 = h + 0.28, uh = 2.5, a0 = u0 + 1.2, a1 = u1 + 3.4, w0 = v0 + 0.6, w1 = v1 + 1.5;
		const mu = (a0 + a1) / 2, mv = (w0 + w1) / 2;
		const well: [number, number, number, number] = [u1 - 1.25, u1 - 0.27, v1 - 4.7, v1 - 0.7];   // the stairwell
		slabWithHole(b, IMAT.CONCRETE, y0 + 0.08, 0.08, a0, a1, w0, w1, well);
		holedWall(b, 'v', w0, w0 + 0.16, a0, a1, y0, y0 + uh, UP_NORTH, IMAT.TIMBER);
		holedWall(b, 'u', a0, a0 + 0.16, w0 + 0.16, w1, y0, y0 + uh, UP_WEST, IMAT.TIMBER);
		rbox(b, [a1 - 0.08, y0 + uh / 2, mv], 0.08, uh / 2, (w1 - w0) / 2, IMAT.TIMBER, 0.035, 0.85);
		rbox(b, [mu, y0 + 0.45, w1 - 0.08], (a1 - a0) / 2, 0.3, 0.08, IMAT.TIMBER, 0.035, 0.85);
		rbox(b, [mu, y0 + uh - 0.2, w1 - 0.08], (a1 - a0) / 2, 0.2, 0.08, IMAT.TIMBER, 0.035, 0.85);
		pane([mu, y0 + 1.42, w1 - 0.08], (a1 - a0) / 2 - 0.08, 0.68, 0.008);
		for (let k = 1; k < 6; k++) b.box([a0 + ((a1 - a0) * k) / 6, y0 + 1.42, w1 - 0.08], 0.03, 0.68, 0.05, IMAT.METAL);
		rbox(b, [mu, y0 + uh + 0.07, mv], (a1 - a0) / 2 + 0.12, 0.07, (w1 - w0) / 2 + 0.12, IMAT.CONCRETE, 0.02);
		gutter(b, [[a0 - 0.08, y0 + uh - 0.0, w1 + 0.2], [mu, y0 + uh - 0.012, w1 + 0.2], [a1 + 0.08, y0 + uh - 0.024, w1 + 0.2]], [0, 0, 1], IMAT.METAL);
		downpipe(b, a0 + 0.2, w1 + 0.16, y0 + uh - 0.05, [0, 0.12]);
		// Its edges: steel angles on the four corners, a drip flashing round the foot of the cladding, a deep head
		// and a projecting sill to the ribbon window, a window in the back wall and one in the west end.
		trims(b, a0, a1, w0, w1, y0 + 0.16, y0 + uh, IMAT.METAL, { course: y0 + 0.19 });
		rbox(b, [mu, y0 + 0.74, w1 + 0.05], (a1 - a0) / 2 - 0.02, 0.025, 0.09, IMAT.METAL, 0.008);
		rbox(b, [mu, y0 + 2.12, w1 + 0.04], (a1 - a0) / 2 - 0.02, 0.03, 0.08, IMAT.METAL, 0.008);
		wallWindow(b, 'v', mu - 2.5, y0 + 1.0, 2.2, 1.1, w0, -1, 1, true);
		wallWindow(b, 'v', mu + 3.0, y0 + 1.5, 1.2, 0.6, w0, -1, 0, true);
		wallWindow(b, 'u', (UP_WEST[0][0] + UP_WEST[0][1]) / 2, y0 + 0.9, 1.5, 1.2, a0, -1, 1, true);
		// Two slim columns carry the overhang at the carport.
		for (const v of [w0 + 0.4, w1 - 0.4]) b.tube([[a1 - 0.25, 0, v], [a1 - 0.25, y0, v]], [0.06, 0.06], 12, IMAT.METAL);
	}
	// Outside: a base course under the walls, steel angles up the corners and a strip at each formwork lift, the
	// door in a deep frame with its threshold, lamp, number plate and letterbox, slit windows in the west and north walls.
	for (const [mu2, mv2, hu2, hv2] of [[cu, v0 - 0.02, (u1 - u0) / 2 + 0.04, 0.03], [u0 - 0.02, cv, 0.03, (v1 - v0) / 2 + 0.04], [u1 + 0.02, cv, 0.03, (v1 - v0) / 2 + 0.04]]) rbox(b, [mu2, 0.14, mv2], hu2, 0.16, hv2, IMAT.CONCRETE, 0.012);
	trims(b, u0, u1, v0, v1, 0.3, h, IMAT.METAL, { step: 3.0, sides: 'nw' });
	trims(b, u0, u1, v0, v1, 0.3, h, IMAT.METAL, { course: 1.62, sides: 'nw' });
	// Sealant joints between the pours: dark vertical grooves halfway between the pilasters, and a drip groove above the
	// base course where water runs off the wall.
	for (let k = 0; k < 3; k++) rbox(b, [u0 + 1.5 + k * 3.0, h / 2 + 0.15, v0 - 0.004], 0.008, h / 2 - 0.15, 0.006, IMAT.RUBBER, 0.003);
	for (const v of [v0 + 1.75, v0 + 4.75]) rbox(b, [u0 - 0.004, h / 2 + 0.15, v], 0.006, h / 2 - 0.15, 0.008, IMAT.RUBBER, 0.003);
	rbox(b, [cu, 0.33, v0 - 0.006], (u1 - u0) / 2, 0.008, 0.006, IMAT.RUBBER, 0.003);
	rbox(b, [u0 - 0.006, 0.33, cv], 0.006, 0.008, (v1 - v0) / 2, IMAT.RUBBER, 0.003);
	for (const du of [-0.56, 0.56]) rbox(b, [door + du, 1.12, v1 + 0.02], 0.045, 1.08, 0.14, IMAT.METAL, 0.01);
	rbox(b, [door, 2.16, v1 + 0.02], 0.6, 0.045, 0.14, IMAT.METAL, 0.01);
	rbox(b, [door, 0.065, v1 + 0.12], 0.62, 0.03, 0.2, IMAT.CONCRETE, 0.008);   // the doorstep, a little over the setts inside
	rbox(b, [door - 1.0, 1.55, v1 + 0.012], 0.11, 0.07, 0.008, IMAT.PLATE, 0.005);
	rbox(b, [door - 1.0, 1.15, v1 + 0.05], 0.17, 0.12, 0.05, IMAT.METAL, 0.012);
	b.box([door - 1.0, 1.21, v1 + 0.102], 0.13, 0.012, 0.002, IMAT.RUBBER);
	rbox(b, [door - 1.0, 2.2, v1 + 0.06], 0.05, 0.11, 0.05, IMAT.LAMP, 0.02);
	addLight({ pos: at(door - 0.9, 2.2, v1 + 0.45), color: [2.2, 1.6, 0.9], range: 4.5 });
	wallWindow(b, 'u', cv + 0.4, 0.5, 0.7, 2.1, u0, -1, 0, true);
	wallWindow(b, 'v', u0 + 2.2, 1.9, 1.8, 0.6, v0, -1, 1, true);
	wallWindow(b, 'v', u1 - 2.6, 1.9, 1.8, 0.6, v0, -1, 1, true);
	// A timber deck before the glass with a step down to the garden, a steel rail along its open end, planters.
	rbox(b, [(door + 0.5 + u1) / 2, 0.11, v1 + 1.0], (u1 - door - 0.5) / 2, 0.05, 1.0, IMAT.TIMBER, 0.012);
	rbox(b, [(door + 0.5 + u1) / 2, 0.04, v1 + 2.2], (u1 - door - 0.5) / 2 - 0.3, 0.04, 0.2, IMAT.TIMBER, 0.012);
	railing(b, [[door + 0.55, 0.16, v1 + 0.05], [door + 0.55, 0.16, v1 + 1.95]], 0.95);
	for (const u of [door + 1.4, u1 - 0.7]) {
		rbox(b, [u, 0.42, v1 + 1.75], 0.5, 0.26, 0.2, IMAT.CONCRETE, 0.02);
		hedge(b, [u, 0.84, v1 + 1.75], 0.47, 0.2, 0.18, IMAT.FOLIAGE);
	}
	// Plastered walls and ceiling inside the shell (the rooms' own things: homeInterior()).
	slabWithHole(b, IMAT.LINING, h - 0.01, 0.012, u0 + 0.22, u1 - 0.22, v0 + 0.22, v1 - 0.22, [u1 - 1.25, u1 - 0.22, v1 - 4.7, v1 - 0.7]);
	holedWall(b, 'v', v0 + 0.203, v0 + 0.227, u0 + 0.22, u1 - 0.22, 0, h, northHoles, IMAT.LINING);
	holedWall(b, 'u', u0 + 0.203, u0 + 0.227, v0 + 0.22, v1 - 0.22, 0, h, westHoles, IMAT.LINING);
	// Open timber treads up the east wall to the upper floor, on a steel string, with a rail; the front door stands open.
	for (let k = 0; k < 14; k++) rbox(b, [u1 - 0.75, 0.36 + k * 0.21, v1 - 0.9 - k * 0.27], 0.42, 0.02, 0.13, IMAT.TIMBER, 0.008);
	b.beam([[u1 - 0.75, 0.2, v1 - 0.8], [u1 - 0.75, 3.1, v1 - 4.6]], 0.05, 0.09, IMAT.METAL, [1, 0, 0]);
	railing(b, [[u1 - 1.17, 0.36, v1 - 0.9], [u1 - 1.17, 3.1, v1 - 4.45]], 0.9);
	// (The stair is a floor, island2Floor; its open side is railed off.)
	solidBox(u1 - 1.3, u1 - 1.2, v1 - 4.3, v1 - 1.5, h);
	{
		// The upper floor's walls, for whoever is up there (they do not stop anyone below: `bottom`).
		const a0 = u0 + 1.2, a1 = u1 + 3.4, w0 = v0 + 0.6, w1 = v1 + 1.5, yb = G + h;
		for (const [p0, p1, q0, q1] of [[a0, a1, w0 - 0.1, w0 + 0.2], [a0, a1, w1 - 0.2, w1 + 0.1], [a0 - 0.1, a0 + 0.2, w0, w1], [a1 - 0.2, a1 + 0.1, w0, w1]])
			ISLAND2_SOLIDS.push({ kind: 'box', x: ISLAND2.x + (p0 + p1) / 2, z: ISLAND2.z + (q0 + q1) / 2, hx: (p1 - p0) / 2, hz: (q1 - q0) / 2, yaw: 0, bottom: yb });
		// A rail round the stairwell upstairs ...
		const yu = h + 0.44;
		railing(b, [[u1 - 1.3, yu, v1 - 4.6], [u1 - 1.3, yu, v1 - 0.65], [u1 - 0.22, yu, v1 - 0.65]], 0.95);
		railing(b, [[u1 - 0.22, yu, v1 - 0.65], [u1 - 0.22, yu, v1 - 4.6]], 0.95);
		// ... which also stops whoever is upstairs from stepping into the well (the stair's top end stays open).
		for (const [p0, p1, q0, q1] of [[u1 - 1.36, u1 - 1.26, v1 - 4.25, v1 - 0.6], [u1 - 1.36, u1 - 0.16, v1 - 0.7, v1 - 0.6], [u1 - 0.26, u1 - 0.16, v1 - 4.6, v1 - 0.6]])
			ISLAND2_SOLIDS.push({ kind: 'box', x: ISLAND2.x + (p0 + p1) / 2, z: ISLAND2.z + (q0 + q1) / 2, hx: (p1 - p0) / 2, hz: (q1 - q0) / 2, yaw: 0, bottom: G + h });
		// Plastered walls up here too, blinds half down over the glass below.
		holedWall(b, 'v', w0 + 0.16, w0 + 0.18, a0 + 0.17, a1 - 0.17, yu, yu + 2.3, UP_NORTH, IMAT.LINING);
		holedWall(b, 'u', a0 + 0.16, a0 + 0.18, w0 + 0.17, w1 - 0.17, yu, yu + 2.3, UP_WEST, IMAT.LINING);
		b.box([a1 - 0.17, yu + 1.15, (w0 + w1) / 2], 0.01, 1.15, (w1 - w0) / 2 - 0.17, IMAT.LINING);
		for (let k = 0; k < 14; k++) rbox(b, [(door + 0.5 + u1) / 2, 2.5 - k * 0.05, v1 - 0.13], (u1 - door - 0.5) / 2 - 0.5, 0.003, 0.018, IMAT.WHITE, 0.002);
		// Maple boards on the floor, a plastered ceiling.
		const boards = b.vertexCount;
		slabWithHole(b, ROOM.FLOOR, yu + 0.008, 0.008, a0 + 0.17, a1 - 0.17, w0 + 0.17, w1 - 0.17, [u1 - 1.25, u1 - 0.27, v1 - 4.7, v1 - 0.7]);
		tag(b, boards, 3);
		b.box([(a0 + a1) / 2, yu + 2.3, (w0 + w1) / 2], (a1 - a0) / 2 - 0.17, 0.01, (w1 - w0) / 2 - 0.17, IMAT.LINING);
	}
	rbox(b, [door + 0.47, 1.05, v1 + 0.42], 0.025, 1.03, 0.42, IMAT.TIMBER, 0.01);
	b.tube([[door + 0.43, 1.0, v1 + 0.72], [door + 0.38, 1.0, v1 + 0.72]], [0.012, 0.012], 8, IMAT.METAL);
	addLight({ pos: at(cu + 2.2, 1.2, v1 + 1.6), color: [1.8, 1.2, 0.65], range: 5.5, always: 1 });   // the room's light on the deck
	solidBox(u0, u1, v0 - 0.1, v0 + 0.2, h);
	solidBox(u0 - 0.1, u0 + 0.2, v0, v1, h);
	solidBox(u1 - 0.2, u1 + 0.1, v0, v1, h);
	solidBox(u0, door - 0.68, v1 - 0.2, v1 + 0.05, h);   // (the jambs give a walker a hand of grace)
	solidBox(door + 0.68, u1, v1 - 0.2, v1 + 0.05, h);
	// The carport: a slab on four slim posts, and a kei car under it.
	const pu = u1 + 2.4;
	b.box([pu, 2.4, cv], 1.9, 0.07, 2.9, IMAT.CONCRETE);
	for (const du of [-1.75, 1.75]) for (const dv of [-2.7, 2.7]) b.tube([[pu + du, 0, cv + dv], [pu + du, 2.35, cv + dv]], [0.05, 0.05], 10, IMAT.METAL);
	rbox(b, [pu, 0.62, cv], 0.72, 0.36, 1.62, IMAT.CARPAINT, 0.14);
	rbox(b, [pu, 1.2, cv - 0.15], 0.66, 0.3, 1.2, IMAT.CARPAINT, 0.16);
	b.box([pu, 1.2, cv - 0.15], 0.67, 0.2, 1.05, IMAT.RUBBER);
	for (const du of [-0.72, 0.72]) for (const dv of [-1.05, 1.05]) b.tube([[pu + du - 0.1, 0.3, cv + dv], [pu + du + 0.1, 0.3, cv + dv]], [0.3, 0.3], 20, IMAT.RUBBER, { capEnd: true });
	solidBox(pu - 0.8, pu + 0.8, cv - 1.7, cv + 1.7);
	// By the door: a mailbox on a post, an air-conditioner on the wall, a bicycle's two wheels and frame.
	mailbox(b, door - 1.9, v1 + 0.6, 1);
	bicycle(b, door + 1.5, v1 + 0.55, 0.12, IMAT.RED);
	rbox(b, [door - 0.85, 1.55, v1 + 0.005], 0.12, 0.08, 0.006, IMAT.PLATE, 0.004);
	acUnit(b, [u0 - 0.32, 0.02, v0 + 1.6], -Math.PI / 2, 1.15);
}

/**
 * What is in the house (drawn only from near it, as the flats' insides are). Downstairs one room: the genkan with its
 * shoes, a kitchen along the back wall and an island before it, a dining table set for two, a sofa and a television
 * by the stair, shelves of books. Upstairs, round the stairwell: a tatami room with two futons laid out, an oshiire
 * and a scroll; the bedroom; a hall with a reading chair at the window; a study; a room for clothes and laundry.
 */
function homeInterior(b: MeshBuilder) {
	const { u0, u1, v0, v1, h, door } = HOME;
	const N = v0 + 0.228, W = u0 + 0.228, half = Math.PI / 2;
	// (What one walks on, for the sound of it: boards on both floors and the stair, stone setts in the genkan.)
	within(b, translation(0, 0.16, 0), () => { floorIs(b, 'wood', u0, u1, v0, v1); floorIs(b, 'stone', GENKAN.x0, GENKAN.x1, GENKAN.z0, v1 + 0.3, GENKAN.y - 0.16); });
	within(b, translation(0, 1.7, 0), () => floorIs(b, 'wood', u1 - 1.25, u1 - 0.25, v1 - 4.7, v1 - 0.7, 0));
	within(b, translation(0, h + 0.456, 0), () => floorIs(b, 'wood', u0 + 1.2, u1 + 3.4, v0 + 0.6, v1 + 1.5));
	inRoom({ solids: ISLAND2_SOLIDS, zone: 9, top: G + h }, () => within(b, translation(0, 0.16, 0), () => {
		// Daylight: the wall of glass on the street side, the two high windows in the north wall, the slit in the west.
		daylight(b, [(door + 0.5 + u1) / 2, 1.14, v1 - 0.2], [0, 0, -1], u1 - door - 0.6, 2.4);
		for (const u of [u0 + 2.2, u1 - 2.6]) daylight(b, [u, 2.04, N], [0, 0, 1], 1.75, 0.55);
		daylight(b, [W, 1.39, (v0 + v1) / 2 + 0.4], [1, 0, 0], 0.65, 2.05);
		// The genkan: an oak nosing round the well, a mat, shoes left pointing at the door, slippers waiting on the
		// boards; a shoe cupboard with a mirror over it, coats and a bag on hooks, a bench, an umbrella stand.
		const g = GENKAN, gy = g.y - 0.16;
		rb(b, WOOD.oak, [door, -0.02, g.z0 + 0.008], (g.x1 - g.x0) / 2 + 0.02, 0.022, 0.02, 0.008);
		for (const x of [g.x0 + 0.008, g.x1 - 0.008]) rb(b, WOOD.oak, [x, -0.02, (g.z0 + v1 - 0.2) / 2], 0.02, 0.022, (v1 - 0.2 - g.z0) / 2, 0.008);
		rug(b, RUG.coir, door, v1 - 0.75, 0.8, 0.5, 0, gy);
		shoes(b, door - 0.45, gy, v1 - 0.55, 0.1, CLOTH.white, 'sneaker');
		shoes(b, door + 0.48, gy, v1 - 1.05, -0.15, CLOTH.leather, 'leather', 0.05);
		shoes(b, door + 0.5, gy, v1 - 0.6, 0.2, PLASTIC.yellow, 'boot');
		shoes(b, door - 0.2, 0, g.z0 - 0.2, Math.PI, CLOTH.greyBlue, 'slipper', 0.04);
		shoes(b, door + 0.25, 0, g.z0 - 0.22, Math.PI + 0.1, CLOTH.mustard, 'slipper', 0.04);
		umbrellaStand(b, g.x1 - 0.17, v1 - 0.38);
		put(b, W, 0, v1 - 0.85, half, () => {
			cabinet(b, { w: 1.0, h: 0.95, d: 0.36, skin: WOOD.oak, cols: 2, plinth: 0.06, top: WOOD.oak, handle: METAL.black });
			vase(b, 0.3, 0.97, 0.18, { skin: CERAMIC.tenmoku, blossom: LEAF.white, seed: 4 });
			tray(b, -0.22, 0.97, 0.18, 0.12, 0.08, WOOD.walnut);
			for (let k = 0; k < 3; k++) rod(b, METAL.brass, [-0.26 + k * 0.03, 0.985, 0.15], [-0.22 + k * 0.03, 0.985, 0.2], 0.003, 5);
			mirror(b, 0, 1.6, 0.3, 0.4, WOOD.oak);
			block(b, -0.5, 0.5, 0, 0.36);
		});
		put(b, W, 0, v1 - 2.25, half, () => coatHooks(b, 0, 1.65, [CLOTH.linen, CLOTH.canvas, CLOTH.navy, CLOTH.mustard], 0.9));
		put(b, g.x1 + 0.3, 0, v1 - 0.85, -half, () => {
			rb(b, WOOD.oak, [0, 0.4, 0.17], 0.5, 0.018, 0.17, 0.008);
			for (const x of [-0.46, 0.46]) rb(b, WOOD.oak, [x, 0.19, 0.17], 0.018, 0.19, 0.15, 0.006);
			tn(b, WICKER.natural, [0.15, 0, 0.17], [[0.12, 0], [0.15, 0.22], [0.14, 0.22], [0.11, 0.012], [0, 0.01]], 20);
			folded(b, -0.2, 0.42, 0.17, 0.1, [CLOTH.knit, CLOTH.sage], 0.13, 0.1);
			block(b, -0.5, 0.5, 0, 0.34);
		});
		put(b, door - 0.95, 0, v1 - 0.2, Math.PI, () => { wallPlate(b, 0, 1.2); wallPlate(b, 0.1, 1.2); });
		ceilingLight(b, door, h - 0.182, v1 - 1.0, { r: 0.15, power: 1.2, range: 3.4 });
		// The kitchen along the back wall, the fridge at its end; an island of drawers with an oak top before it.
		put(b, u0 + 2.25, 0, N, 0, () => {
			kitchen(b, { w: 3.3, front: WOOD.ply, top: METAL.steel, tile: TILE.white, sink: -0.85, hob: 0.75, seed: 6 });
			riceCooker(b, 1.42, 0.85, 0.3, 0.2);
		});
		put(b, u0 + 4.3, 0, N, 0, () => fridge(b, { w: 0.66, h: 1.8, skin: METAL.steel }));
		put(b, u0 + 2.25, 0, N + 1.45, 0, () => {
			cabinet(b, { w: 1.8, h: 0.87, d: 0.7, skin: WOOD.ply, cols: 4, plinth: 0.08, top: WOOD.oak, handle: METAL.black });
			fruitBowl(b, -0.5, 0.89, 0.35);
			put(b, 0.3, 0.89, 0.36, 0.3, () => { rb(b, WOOD.walnut, [0, 0.012, 0], 0.2, 0.012, 0.13, 0.006); ball(b, LEAF.crust, [0.02, 0.07, 0], 0.13, 0.05, 0.07); });
			mug(b, 0.68, 0.89, 0.22, CERAMIC.stone, FILL.coffee, 1.0);
			bottle(b, -0.1, 0.89, 0.5, 0.036, 0.3, CERAMIC.glass, PLASTIC.black, PAPER.shade);
			for (const x of [-0.45, 0.45]) pendant(b, x, h - 0.182, 0.35, 1.75, 'cone', { skin: METAL.brass, power: x < 0 ? 1.5 : 0, range: 3.4 });
		});
		// The dining table, set for two; a drum pendant over it.
		put(b, u0 + 2.3, 0, v1 - 3.2, 0, () => {
			table(b, { w: 1.6, d: 0.86, top: WOOD.oak });
			for (const [x, z, yaw] of [[-0.4, -0.62, 0], [0.4, -0.62, 0], [-0.4, 0.62, Math.PI], [0.42, 0.7, Math.PI - 0.5]]) put(b, x, 0, z, yaw, () => chair(b, { wood: WOOD.oak, seat: CLOTH.linen }));
			for (const [x, z, yaw] of [[-0.4, -0.2, 0], [0.4, 0.2, Math.PI]]) put(b, x, 0.72, z, yaw, () => {
				rb(b, CLOTH.indigo, [0, 0.002, 0.02], 0.2, 0.002, 0.14, 0.001);
				plate(b, 0, 0.004, 0.02, 0.105, CERAMIC.stone);
				bowl(b, -0.12, 0.004, 0.11, 0.058, 0.055, CERAMIC.blueWhite, FILL.rice);
				bowl(b, 0.13, 0.004, 0.11, 0.055, 0.06, CERAMIC.redLacquer, FILL.miso);
				chopsticks(b, 0, 0.004, -0.1);
				bowl(b, 0.19, 0.004, -0.02, 0.034, 0.07, CERAMIC.celadon, FILL.tea);
			});
			teapot(b, 0, 0.72, 0.0, CERAMIC.tenmoku, 0.6);
			vase(b, 0.62, 0.72, -0.05, { skin: CERAMIC.white, blossom: LEAF.pink, seed: 8, h: 0.2 });
			pendant(b, 0, h - 0.182 - 0.0, 0, 1.5, 'drum', { power: 2.0, range: 4.6, shadow: true, r: 0.24 });
		});
		// The sitting end: a sofa with its back to the table, a low table on a kilim, the television by the stair, an
		// armchair by the shelves, plants at the glass.
		rug(b, RUG.kilim, u1 - 3.25, v1 - 2.9, 1.9, 2.7);
		put(b, u1 - 4.85, 0, v1 - 2.9, half, () => sofa(b, { w: 2.1, skin: CLOTH.greyBlue, cushions: [CLOTH.mustard, CLOTH.terracotta, CLOTH.stripeNavy], throwOver: CLOTH.knit }));
		put(b, u1 - 3.2, 0, v1 - 2.9, half, () => {
			table(b, { w: 1.1, d: 0.6, h: 0.38, top: WOOD.walnut, shelf: true });
			pile(b, -0.3, 0.38, 0.05, 4, PAPER.magazine, 0.105, 0.148, 3);
			lyingBook(b, 0.05, 0.38, -0.1, 0.4, 12, true);
			mug(b, 0.3, 0.38, 0.12, CERAMIC.mustard, FILL.tea, 2.0);
			handset(b, 0.36, 0.38, -0.12, 0.5);
			tissues(b, -0.3, 0.123, 0, 0.1, PLASTIC.beige);
		});
		put(b, u1 - 1.37, 0, v1 - 2.9, -half, () => {
			cabinet(b, { w: 1.8, h: 0.42, d: 0.4, skin: WOOD.walnut, cols: 3, plinth: 0.05, top: WOOD.walnut, handle: METAL.black, knobs: true });
			television(b, 0, 0.44, 0.2, 0, 0.56);
			speaker(b, -0.75, 0.44, 0.2, 0.15, WOOD.walnut, 0.3);
			pothos(b, 0.72, 0.44, 0.2, { seed: 5, vines: 3, len: 0.35 });
		});
		put(b, u1 - 2.9, 0, N, 0, () => shelving(b, { w: 2.3, h: 2.05, d: 0.3, skin: WOOD.oak, rows: 5, cols: 2 }));
		put(b, u1 - 2.5, 0, N + 1.9, 0.5, () => armchair(b, { skin: CLOTH.terracotta, cushion: CLOTH.offWhite }));
		put(b, u1 - 3.45, 0, N + 1.2, 0, () => {
			table(b, { w: 0.45, h: 0.5, round: true, top: WOOD.walnut });
			tableLamp(b, 0, 0.5, 0, { base: CERAMIC.mustard, power: 1.0, range: 3.0 });
		});
		floorLamp(b, u1 - 4.6, v1 - 4.25, { power: 1.3, range: 3.6 });
		rubberPlant(b, u1 - 2.75, v1 - 0.5, { h: 1.7, pot: CERAMIC.stone, seed: 2 });
		monstera(b, door + 2.15, v1 - 0.7, { n: 11, h: 1.05, pot: CERAMIC.white, seed: 9 });
		monstera(b, u1 - 0.75, N + 0.45, { n: 8, h: 0.9, pot: CERAMIC.terracotta, seed: 4 });
		curtain(b, CLOTH.linen, u1 - 1.05, 0.72, h - 0.36, 0.02, v1 - 0.3, 2.4, 1);
		rod(b, METAL.black, [door + 0.6, h - 0.34, v1 - 0.3], [u1 - 0.24, h - 0.34, v1 - 0.3], 0.008, 6);
		// On the west wall: a sideboard with a lamp and pots, pictures over it; a clock by the fridge.
		put(b, W, 0, v0 + 2.25, half, () => {
			cabinet(b, { w: 1.5, h: 0.78, d: 0.42, skin: WOOD.walnut, cols: 3, plinth: 0.1, top: WOOD.walnut, handle: METAL.brass, knobs: true });
			tableLamp(b, -0.5, 0.8, 0.2, { base: CERAMIC.tenmoku, power: 0.9, range: 2.8, paper: true });
			bonsai(b, 0.35, 0.8, 0.21, 1.1);
			bowl(b, -0.05, 0.8, 0.2, 0.09, 0.05, CERAMIC.celadon);
			framed(b, -0.32, 1.62, 0.3, 0.22, art(0), WOOD.oak);
			framed(b, 0.38, 1.72, 0.17, 0.12, art(5), WOOD.ebony);
			framed(b, 0.38, 1.38, 0.17, 0.12, art(12), WOOD.ebony);
		});
		put(b, u0 + 5.05, 0, N, 0, () => wallClock(b, 0, 2.0, 0.14));
	}));
	const yu = h + 0.456, H = 2.28, XW = u0 + 1.37, XE = u1 + 3.23, ZN = v0 + 0.77, ZS = v1 + 1.34;
	const XA = XW + 4.23, ZB = ZN + 3.43, XD = u1 - 0.05, ZC = ZN + 3.73;
	inRoom({ solids: ISLAND2_SOLIDS, zone: 10, bottom: G + h + 0.2 }, () => within(b, translation(0, yu, 0), () => {
		// Daylight: the ribbon of glass along the street side, the windows in the north wall and the west end.
		daylight(b, [(u0 + 1.2 + u1 + 3.4) / 2, h + 0.28 + 1.42 - yu, v1 + 1.5 - 0.16], [0, 0, -1], u1 + 3.4 - (u0 + 1.2) - 0.3, 1.3);
		for (const [p, q, y0, y1] of UP_NORTH) daylight(b, [(p + q) / 2, (y0 + y1) / 2 - yu, v0 + 0.6 + 0.18], [0, 0, 1], q - p, y1 - y0);
		for (const [p, q, y0, y1] of UP_WEST) daylight(b, [u0 + 1.2 + 0.18, (y0 + y1) / 2 - yu, (p + q) / 2], [1, 0, 0], q - p, y1 - y0);
		// The partitions: the tatami room and the bedroom in the west, each with its own walls; the clothes room in the
		// north-east corner; the study is open to the hall.
		partition(b, 'x', XA, ZN, ZB, H, [WALL.sandOchre, WALL.white], [[ZN + 1.23, ZN + 2.83]], { casing: WOOD.pine });
		partition(b, 'x', XA, ZB, ZS, H, [WALL.sage, WALL.white], [[ZB + 0.8, ZB + 1.6]]);
		partition(b, 'z', ZB, XW, XA - 0.05, H, [WALL.sandOchre, WALL.sage]);
		partition(b, 'x', XD, ZN, ZC, H, [WALL.white, WALL.cream], [[ZN + 0.43, ZN + 1.23]]);
		partition(b, 'z', ZC, XD + 0.05, XE, H, [WALL.cream, WALL.white]);
		doorLeaf(b, XA - 0.03, ZB + 0.8, -half, -1.3, { w: 0.78, skin: WOOD.oak });
		doorLeaf(b, XD + 0.03, ZN + 0.43, -half, 1.35, { w: 0.78, skin: WOOD.white });
		// -- the tatami room: ten mats, sand-plastered walls, two fusuma to the hall (one slid open)
		skinned(b, WALL.sandOchre, (m) => {
			holedWall(b, 'v', ZN, ZN + 0.008, XW, XA, 0, H, UP_NORTH.slice(0, 1).map(([p, q, y0, y1]) => [p, q, y0 - yu, y1 - yu]), m);
			holedWall(b, 'u', XW, XW + 0.008, ZN, ZB, 0, H, UP_WEST.map(([p, q, y0, y1]) => [p, q, y0 - yu, y1 - yu]), m);
		});
		// (the windows' inner sills, of pine)
		rb(b, WOOD.pine, [(UP_NORTH[0][0] + UP_NORTH[0][1]) / 2, UP_NORTH[0][2] - yu - 0.012, ZN - 0.05], 1.14, 0.012, 0.09, 0.005);
		rb(b, WOOD.pine, [XW - 0.05, UP_WEST[0][2] - yu - 0.012, (UP_WEST[0][0] + UP_WEST[0][1]) / 2], 0.09, 0.012, 0.79, 0.005);
		const tx = XW + 1.672, tw = (XA - 0.05 - tx) / 3, td = (ZB - 0.05 - ZN) / 4;
		for (let k = 0; k < 4; k++) tatami(b, XW, tx, ZN + td * k, ZN + td * (k + 1), k);
		for (let k = 0; k < 6; k++) tatami(b, tx + tw * (k % 3), tx + tw * (k % 3 + 1), ZN + 2 * td * Math.floor(k / 3), ZN + 2 * td * (Math.floor(k / 3) + 1), 4 + k);
		rb(b, WOOD.pine, [XA, 0.011, ZN + 2.03], 0.055, 0.011, 0.8, 0.006);
		put(b, XA, 0, ZN + 1.23, -half, () => {
			slidingPanel(b, 'fusuma', 0, 0.82, 0.02, 1.99, 0.014);
			slidingPanel(b, 'fusuma', 0.03, 0.85, 0.02, 1.99, -0.014);
			block(b, 0, 0.85, -0.04, 0.04);
		});
		// The oshiire: a deep cupboard with a shelf across it, bedding above, boxes below; one of its fusuma slid open.
		put(b, XW, 0.02, ZN + 0.92, half, () => {
			const w = 1.8, d = 0.86;
			for (const x of [-w / 2 + 0.012, w / 2 - 0.012]) rb(b, WOOD.pine, [x, H / 2, d / 2], 0.012, H / 2, d / 2, 0.004);
			for (const y of [0.012, 0.82, 1.99]) rb(b, WOOD.pine, [0, y, d / 2], w / 2 - 0.024, 0.014, d / 2 - 0.004, 0.004);
			bx(b, WALL.sandOchre, [0, 2.14, d - 0.01], w / 2 - 0.024, 0.14, 0.008);
			bx(b, WOOD.pine, [0, 1.0, 0.004], w / 2 - 0.02, 1.0, 0.004);
			folded(b, 0.42, 0.84, 0.44, 0.03, [CLOTH.white, CLOTH.futonPrint, CLOTH.white, CLOTH.sage, CLOTH.offWhite], 0.42, 0.34);
			folded(b, -0.4, 0.84, 0.42, -0.04, [CLOTH.indigo, CLOTH.indigo, CLOTH.burgundy, CLOTH.mustard], 0.27, 0.27);
			carton(b, 0.5, 0.03, 0.42, 0.05, 0.3, 0.2, 0.3);
			carton(b, 0.48, 0.43, 0.4, -0.1, 0.25, 0.14, 0.22);
			rb(b, PLASTIC.clear, [-0.4, 0.33, 0.42], 0.3, 0.3, 0.35, 0.02);
			for (let k = 0; k < 3; k++) rb(b, PLASTIC.white, [-0.4, 0.13 + k * 0.2, 0.775], 0.28, 0.09, 0.004, 0.003);
			slidingPanel(b, 'fusuma', -w / 2 + 0.02, 0.03, 0.03, 1.97, d - 0.03);
			slidingPanel(b, 'fusuma', -w / 2 + 0.06, 0.07, 0.03, 1.97, d - 0.005);
			block(b, -w / 2, w / 2, 0, d);
		});
		put(b, XW + 1.95, 0.02, ZN + 0.12, 0, () => futon(b, { quilt: CLOTH.futonPrint, seed: 2 }));
		put(b, XW + 3.0, 0.02, ZN + 0.12, 0, () => futon(b, { quilt: CLOTH.sage, seed: 5 }));
		put(b, XW + 2.5, 0.02, ZB - 0.62, 0, () => {
			table(b, { w: 0.72, h: 0.31, round: true, top: WOOD.cherry });
			teaSet(b, 0, 0.31, 0, 0.4);
		});
		zabuton(b, XW + 1.75, ZB - 0.6, CLOTH.indigo, 0.1, 0.02);
		zabuton(b, XW + 3.25, ZB - 0.62, CLOTH.burgundy, -0.15, 0.02);
		put(b, XW + 0.02, 0.02, ZB - 0.06, half, () => {
			slidingPanel(b, 'shoji', 0.0, 0.72, 0.3, 1.8, 0.02);
			slidingPanel(b, 'shoji', 0.72, 1.44, 0.3, 1.8, 0.02);
			rb(b, WOOD.pine, [0.72, 0.27, 0.05], 0.76, 0.015, 0.05, 0.005);
			rb(b, WOOD.pine, [0.72, 1.83, 0.03], 0.76, 0.02, 0.03, 0.005);
		});
		put(b, XW + 0.75, 0.02, ZB - 0.05, Math.PI, () => {
			rb(b, WOOD.cherry, [0, 0.06, 0.2], 0.45, 0.012, 0.18, 0.006);
			for (const x of [-0.38, 0.38]) rb(b, WOOD.cherry, [x, 0.025, 0.2], 0.02, 0.025, 0.16, 0.004);
			vase(b, 0.15, 0.072, 0.2, { skin: CERAMIC.tenmoku, blossom: LEAF.pink, seed: 6 });
			bonsai(b, -0.22, 0.072, 0.2, 0.75);
			scroll(b, 0, 1.95, 1);
			block(b, -0.45, 0.45, 0, 0.4);
		});
		put(b, XA - 0.05, 0.02, ZN + 0.6, -half, () => tansu(b, { w: 0.95, h: 1.0 }));
		andon(b, XA - 0.3, ZB - 0.3, { power: 0.9 });
		pendant(b, XW + 2.2, H, ZN + 1.9, 1.72, 'globe', { power: 1.5, range: 4.2, r: 0.24 });
		// -- the bedroom
		put(b, XW + 1.85, 0, ZB + 0.05, 0, () => {
			bed(b, { w: 1.6, l: 2.02, frame: WOOD.walnut, duvet: CLOTH.offWhite, sheet: CLOTH.white, pillows: [CLOTH.white, CLOTH.linen], head: 0.95, throwOver: CLOTH.mustard, seed: 4 });
			for (const k of [-1, 1]) put(b, k * 1.1, 0, 0, 0, () => {
				cabinet(b, { w: 0.46, h: 0.5, d: 0.4, skin: WOOD.walnut, rows: 2, kind: 'drawers', handle: METAL.brass, knobs: true, plinth: 0.1, top: WOOD.walnut });
				tableLamp(b, 0, 0.52, 0.2, { base: k < 0 ? CERAMIC.celadon : CERAMIC.white, power: k < 0 ? 0.9 : 0, range: 2.8 });
				if (k < 0) lyingBook(b, 0.02, 0.52, 0.33, 1.4, 31); else mug(b, 0.13, 0.52, 0.3, CERAMIC.white, FILL.water, 1);
			});
			framed(b, -0.52, 1.55, 0.16, 0.22, art(6), WOOD.oak);
			framed(b, 0, 1.55, 0.16, 0.22, art(1), WOOD.oak);
			framed(b, 0.52, 1.55, 0.16, 0.22, art(5), WOOD.oak);
			shoes(b, 1.0, 0, 0.9, 1.3, CLOTH.sage, 'slipper', 0.03);
		});
		rug(b, RUG.blocks, XW + 1.85, ZB + 2.75, 2.5, 1.5);
		put(b, XW, 0, ZB + 2.05, half, () => cabinet(b, { w: 2.2, h: 2.05, d: 0.58, skin: WOOD.white, cols: 4, plinth: 0.06, handle: METAL.steel }));
		put(b, XA - 0.05, 0, ZB + 2.95, -half, () => {
			cabinet(b, { w: 1.1, h: 0.86, d: 0.45, skin: WOOD.oak, rows: 4, cols: 1, kind: 'drawers', handle: METAL.brass, plinth: 0.08, top: WOOD.oak });
			mirror(b, 0, 1.5, 0.3, 0.42, WOOD.oak);
			tray(b, -0.25, 0.88, 0.22, 0.14, 0.09, CERAMIC.celadon);
			bottle(b, -0.3, 0.89, 0.22, 0.02, 0.1, CERAMIC.glass, METAL.gilt);
			bottle(b, -0.22, 0.89, 0.24, 0.016, 0.13, CERAMIC.mustard, METAL.gilt);
			snakePlant(b, 0.33, 0.88, 0.22, { h: 0.38, pot: CERAMIC.stone, seed: 3 });
			rb(b, WOOD.cherry, [0.02, 0.92, 0.2], 0.09, 0.035, 0.06, 0.008);
		});
		rubberPlant(b, XW + 0.4, ZS - 0.4, { h: 1.5, pot: CERAMIC.white, seed: 8 });
		put(b, XA - 0.45, 0, ZS - 0.4, 0, () => {
			tn(b, WICKER.natural, [0, 0, 0], [[0.17, 0], [0.21, 0.45], [0.2, 0.45], [0.16, 0.012], [0, 0.01]], 24);
			tn(b, WICKER.dark, [0, 0.44, 0], [[0.2, 0], [0.218, 0.008], [0.2, 0.016]], 24);
			for (const s of [-1, 1]) tb(b, WICKER.dark, [[s * 0.21, 0.4, -0.05], [s * 0.245, 0.43, 0], [s * 0.21, 0.4, 0.05]], 0.008, 12);
			soft(b, CLOTH.towelBlue, [0, 0.43, 0], 0.17, 0.05, 0.17, 3, 0.2, 6);
		});
		rod(b, METAL.black, [XW + 0.03, 2.1, ZS - 0.09], [XA - 0.08, 2.1, ZS - 0.09], 0.008, 6);
		curtain(b, CLOTH.linen, XW + 0.06, 0.75, 2.08, 0.04, ZS - 0.09, 2.4, 2);
		curtain(b, CLOTH.linen, XA - 0.85, 0.75, 2.08, 0.04, ZS - 0.09, 2.4, 5);
		pendant(b, XW + 1.85, H, ZB + 2.3, 1.75, 'globe', { power: 1.7, range: 4.6, shadow: true, r: 0.26 });
		put(b, XA - 0.05, 0, ZB + 0.55, -half, () => wallPlate(b, 0, 1.2));
		// -- the hall round the stairwell: shelves, a console along the rail, a runner; at the window a reading chair
		put(b, XA + 0.05, 0, ZB + 0.1, half, () => shelving(b, { w: 1.2, h: 1.9, d: 0.28, skin: WOOD.white, rows: 5 }));
		put(b, XA + 0.05, 0, ZN + 0.62, half, () => {
			cabinet(b, { w: 1.0, h: 0.9, d: 0.4, skin: WOOD.oak, cols: 2, plinth: 0.1, top: WOOD.oak, handle: METAL.black });
			monstera(b, 0.2, 0.2, { n: 7, h: 0.55, r: 0.11, y: 0.92, pot: CERAMIC.celadon, seed: 12 });
			pile(b, -0.25, 0.92, 0.2, 3, PAPER.magazine, 0.105, 0.148, 8);
			framed(b, 0, 1.75, 0.34, 0.24, art(4), WOOD.ebony);
		});
		rug(b, RUG.kilim, XA + 1.05, ZB + 0.6, 0.8, 3.4);
		put(b, u1 - 1.56, 0, v1 - 2.7, -half, () => {
			within(b, translation(0, 0, 0.19), () => table(b, { w: 1.6, d: 0.34, h: 0.8, top: WOOD.walnut, metal: true, legs: METAL.black }));
			pothos(b, -0.55, 0.8, 0.19, { seed: 21, vines: 4, len: 0.5 });
			bowl(b, 0.05, 0.8, 0.19, 0.11, 0.06, CERAMIC.stone);
			lean(b, 0.5, 0.8, 0.1, 0, -0.12, () => { rb(b, WOOD.oak, [0, 0.16, 0], 0.13, 0.16, 0.008, 0.004); card(b, art(3), [0, 0.16, 0.0085], 0.11, 0.14); });
		});
		put(b, XA + 1.1, 0, ZS - 0.12, Math.PI, () => armchair(b, { skin: CLOTH.terracotta, cushion: CLOTH.stripeMustard }));
		put(b, XA + 0.42, 0, ZS - 0.5, 0, () => {
			table(b, { w: 0.42, h: 0.5, round: true, top: WOOD.oak });
			mug(b, 0.06, 0.5, 0.05, CERAMIC.celadon, FILL.tea, 0.7);
			lyingBook(b, -0.05, 0.5, -0.06, 0.5, 44);
		});
		floorLamp(b, XA + 1.8, ZS - 0.32, { power: 1.2, range: 3.4, paper: true });
		put(b, XA + 1.5, 0, ZN, 0, () => framed(b, 0, 1.5, 0.42, 0.3, art(3), WOOD.walnut));
		ceilingLight(b, XA + 1.05, H, ZB + 0.9, { power: 1.6, range: 4.6 });
		ceilingLight(b, u1 - 0.8, H, ZN + 0.75, { r: 0.16, power: 1.0, range: 3.2 });
		// -- the study: a desk under the window, a wall of books, a sofa, a guitar
		put(b, XE - 1.65, 0, ZS, Math.PI, () => {
			desk(b, { w: 1.8, d: 0.72, top: WOOD.oak, frame: METAL.black, drawers: -1 });
			monitor(b, 0.1, 0.72, 0.2, 0, 0, 0.32);
			keyboard(b, 0.08, 0.72, 0.5);
			laptop(b, -0.58, 0.72, 0.36, 0.35, 1);
			deskLamp(b, 0.78, 0.72, 0.16, 2.6, { power: 0.9 });
			mug(b, 0.52, 0.72, 0.45, CERAMIC.tenmoku, FILL.coffee, 0.4);
			penCup(b, 0.55, 0.72, 0.18);
			pile(b, -0.2, 0.72, 0.55, 5, PAPER.page, 0.105, 0.148, 5);
			snakePlant(b, -0.78, 0.72, 0.14, { h: 0.3, n: 6, seed: 9 });
		});
		put(b, XE - 1.6, 0, ZS - 1.15, 0.25, () => officeChair(b, CLOTH.charcoal));
		put(b, XE - 1.62, 0, ZC + 0.05, 0, () => shelving(b, { w: 2.7, h: 2.05, d: 0.3, skin: WOOD.walnut, rows: 5, cols: 3 }));
		put(b, XE, 0, ZC + 1.75, -half, () => {
			sofa(b, { w: 1.7, skin: CLOTH.grey, cushions: [CLOTH.navy, CLOTH.mustard] });
			framed(b, 0, 1.6, 0.5, 0.32, art(0), WOOD.ebony);
		});
		rug(b, RUG.persian, XE - 1.8, ZC + 1.9, 1.7, 2.3);
		guitarOnStand(b, XE - 0.42, ZS - 0.45, -2.3);
		bin(b, XE - 2.75, ZS - 0.3, METAL.black);
		put(b, XE, 0, ZS - 0.75, -half, () => { wallClock(b, 0, 1.8, 0.15, WOOD.walnut); calendar(b, 0.5, 1.5); });
		rod(b, METAL.black, [XA + 0.08, 2.1, ZS - 0.09], [XE - 0.03, 2.1, ZS - 0.09], 0.008, 6);
		curtain(b, CLOTH.greyBlue, XE - 0.8, 0.72, 2.08, 0.04, ZS - 0.09, 2.4, 3);
		curtain(b, CLOTH.greyBlue, XA + 2.2, 0.6, 2.08, 0.04, ZS - 0.09, 2.4, 7);
		pendant(b, XE - 1.7, H, ZC + 1.9, 1.78, 'drum', { power: 1.6, range: 4.4 });
		// -- the room for clothes and laundry
		put(b, XE - 0.85, 0, ZN, 0, () => {
			cabinet(b, { w: 1.65, h: 2.0, d: 0.58, skin: WOOD.oak, cols: 3, plinth: 0.06, handle: METAL.black });
			suitcase(b, -0.38, 2.0, 0.3, 0.05, PLASTIC.teal, 0.36, 0.13, 0.24);
			suitcase(b, 0.4, 2.0, 0.3, -0.08, PLASTIC.dark, 0.3, 0.1, 0.22);
		});
		put(b, XE - 0.3, 0, ZC - 1.3, half, () => clothesRail(b, 1.7, [CLOTH.white, CLOTH.denim, CLOTH.stripeNavy, CLOTH.sage, CLOTH.burgundy, CLOTH.charcoal, CLOTH.linen]));
		put(b, XD + 0.55, 0, ZC - 0.05, Math.PI, () => washingMachine(b));
		put(b, XE - 1.3, 0, ZC - 0.05, Math.PI, () => shelving(b, {
			w: 1.5, h: 1.9, d: 0.4, skin: WOOD.white, rows: 4, cols: 2,
			fill: (row, col, w, _h, d) => {
				if ((row + col) % 3 === 0) { rb(b, CLOTH.linen, [w / 2, 0.14, d / 2], w / 2 - 0.03, 0.14, d / 2 - 0.02, 0.012); return; }
				folded(b, w / 2, 0, d / 2, 0, [[CLOTH.towel, CLOTH.towelBlue, CLOTH.towel], [CLOTH.white, CLOTH.grey, CLOTH.navy, CLOTH.sage], [CLOTH.denim, CLOTH.denim, CLOTH.charcoal]][(row + 2 * col) % 3], w / 2 - 0.08, d / 2 - 0.05);
			}
		}));
		put(b, XD + 1.35, 0, ZN + 1.75, 0.15, () => dryingRack(b, 0.85));
		put(b, XD + 0.4, 0, ZC - 1.1, 0, () => {
			tn(b, PLASTIC.white, [0, 0, 0], [[0.2, 0], [0.24, 0.4], [0.23, 0.4], [0.19, 0.012], [0, 0.01]], 24);
			tn(b, PLASTIC.white, [0, 0.39, 0], [[0.238, 0], [0.252, 0.008], [0.238, 0.016]], 24);
			for (const s of [-1, 1]) rb(b, PLASTIC.grey, [s * 0.243, 0.33, 0], 0.006, 0.02, 0.05, 0.004);
			soft(b, CLOTH.gingham, [0, 0.4, 0], 0.2, 0.07, 0.2, 3, 0.2, 6);
		});
		put(b, XD + 0.05, 0, ZN + 2.2, half, () => mirror(b, 0, 1.15, 0.25, 0.75, WOOD.oak));
		ceilingLight(b, XE - 1.7, H, ZN + 1.9, { power: 1.5, range: 4.2 });
	}));
}

/** A price rail on a shelf's lip at (u, y), from v0 to v1, read from the side `face` (+1: from the east). */
function priceRail(b: MeshBuilder, u: number, y: number, va: number, vb: number, face: number, alongU = false) {
	const len = Math.abs(vb - va), n = Math.max(1, Math.round(len / 4.2));
	for (let k = 0; k < n; k++) {
		const m = va + ((vb - va) * (k + 0.5)) / n;
		put(b, alongU ? m : u, y, alongU ? u : m, alongU ? (face > 0 ? 0 : Math.PI) : face > 0 ? Math.PI / 2 : -Math.PI / 2, () => {
			rb(b, PLASTIC.grey, [0, 0, -0.004], len / n / 2, 0.021, 0.004, 0.002);
			card(b, [ROOM.LABEL, 1], [0, 0, 0.0005], len / n / 2 - 0.002, 0.018);
		});
	}
}

/**
 * Everything that stands in the konbini (drawn from near, like the other interiors). Under the ceiling: six recessed
 * troffers with prismatic diffusers, two air diffusers, sprinkler heads, a sign hung over each aisle, a camera's dome.
 * Three gondolas of snacks, noodles, cartons and cans with price rails on every shelf; along the back wall the drinks
 * chiller behind glass doors; on the west wall an open chiller of onigiri, sandwiches and bento; a rack of magazines at
 * the window; the counter with its till, the hot-food case, the steamer of buns, the coffee machine, and the shelves
 * behind it; the ATM, the copier, the bins, the baskets, umbrellas for sale.
 */
function shopInterior(b: MeshBuilder) {
	const { u0, u1, v0, v1, h, door } = SHOP, cu = (u0 + u1) / 2, cv = (v0 + v1) / 2, half = Math.PI / 2;
	const WARM: Vec3 = [1.0, 0.93, 0.82];
	inRoom({ solids: ISLAND2_SOLIDS, zone: 12 }, () => {
		// Daylight: the glass front, and the strip windows high in the side walls.
		daylight(b, [(SHOP.u0 + SHOP.u1) / 2, 1.35, SHOP.v1 - 0.06], [0, 0, -1], SHOP.u1 - SHOP.u0 - 0.3, 2.5);
		daylight(b, [SHOP.u0 + 0.2, (SHOP_WINDOW[2] + SHOP_WINDOW[3]) / 2, (SHOP_WINDOW[0] + SHOP_WINDOW[1]) / 2], [1, 0, 0], SHOP_WINDOW[1] - SHOP_WINDOW[0], SHOP_WINDOW[3] - SHOP_WINDOW[2]);
		daylight(b, [SHOP.u1 - 0.2, (SHOP_WINDOW[2] + SHOP_WINDOW[3]) / 2, (SHOP_WINDOW[0] + SHOP_WINDOW[1]) / 2], [-1, 0, 0], SHOP_WINDOW[1] - SHOP_WINDOW[0], SHOP_WINDOW[3] - SHOP_WINDOW[2]);
		// -- the ceiling's fittings (the tiles are 60 cm: everything sits in the grid)
		for (const u of [9.0, 12.0, 15.0])
			for (const v of [-9.9, -6.3]) {
				for (const s of [-1, 1]) {
					rb(b, METAL.enamel, [u, h - 0.045, v + s * 0.29], 0.6, 0.012, 0.012, 0.004);
					rb(b, METAL.enamel, [u + s * 0.59, h - 0.045, v], 0.012, 0.012, 0.3, 0.004);
				}
				bx(b, [ROOM.SHADE, 8], [u, h - 0.043, v], 0.58, 0.002, 0.28, 'y+');
				glow(b, [u, h - 0.5, v], [WARM[0] * 1.9, WARM[1] * 1.9, WARM[2] * 1.9], 4.6, u === 12.0 && v > cv);
			}
		for (const [u, v] of [[10.5, -8.1], [13.5, -8.1]]) {
			for (let k = 0; k < 4; k++) for (const s of [-1, 1]) {
				const r = 0.27 - k * 0.062;
				rb(b, METAL.enamel, [u, h - 0.046 - k * 0.004, v + s * r], r + 0.012, 0.004, 0.012, 0.003);
				rb(b, METAL.enamel, [u + s * r, h - 0.046 - k * 0.004, v], 0.012, 0.004, r + 0.012, 0.003);
			}
			bx(b, PLASTIC.black, [u, h - 0.041, v], 0.27, 0.0005, 0.27, 'y+');
		}
		for (const [u, v] of [[7.8, -8.1], [10.8, -5.1], [13.2, -11.1], [16.2, -8.1], [16.2, -5.1], [7.8, -11.1]]) {
			tn(b, METAL.chrome, [u, h - 0.07, v], [[0.012, 0.03], [0.012, 0.012], [0.02, 0.012], [0.022, 0.006], [0.004, 0.006], [0.004, 0]], 12);
			for (let k = 0; k < 3; k++) rod(b, METAL.chrome, [u + Math.cos(k * 2.094) * 0.02, h - 0.062, v + Math.sin(k * 2.094) * 0.02], [u, h - 0.085, v], 0.0015, 5);
			tn(b, METAL.chrome, [u, h - 0.088, v], [[0.016, 0], [0.018, 0.002], [0.003, 0.004]], 12);
		}
		put(b, 16.0, h - 0.06, -6.9, 0, () => {   // (the camera: a smoked dome on its base)
			tn(b, PLASTIC.white, [0, 0, 0], [[0.06, 0.02], [0.078, 0.02], [0.078, 0.004], [0.07, 0]], 24);
			ball(b, CERAMIC.glass, [0, 0, 0], 0.06, 0.055, 0.06);
		});
		[u0 + 3.2, u0 + 5.6, u0 + 8.0].forEach((u, g) => {
			// A sign over the aisle's end, hung on two rods: the same on both faces.
			for (const s of [-1, 1]) rod(b, METAL.chrome, [u + s * 0.4, h - 0.04, cv + 1.75], [u + s * 0.4, 2.62, cv + 1.75], 0.004, 6);
			rb(b, PLASTIC.white, [u, 2.48, cv + 1.75], 0.5, 0.15, 0.012, 0.005);
			for (const yaw of [0, Math.PI]) put(b, u, 2.48, cv + 1.75, yaw, () => card(b, [ROOM.LABEL, 0], [0, 0, 0.0125 + g * 1e-5], 0.49, 0.14));
		});
		// -- the gondolas: a plinth, a slotted back between two uprights, four shelves a side with their goods and price
		// rails, a top board, an end cap of offers towards the door
		[u0 + 3.2, u0 + 5.6, u0 + 8.0].forEach((u, g) => {
			const va = cv - 2.1, vb = cv + 1.8, vm = (va + vb) / 2, hv2 = (vb - va) / 2;   // (0.9 m left before the chiller's doors)
			rb(b, PLASTIC.dark, [u, 0.19, vm], 0.44, 0.07, hv2, 0.01);
			rb(b, METAL.enamel, [u, 0.96, vm], 0.012, 0.7, hv2, 0.004);
			for (const v of [va, vb]) rb(b, METAL.enamel, [u, 0.96, v], 0.03, 0.72, 0.02, 0.006);
			[0.27, 0.62, 0.97, 1.32].forEach((y, row) => {
				for (const side of [-1, 1]) {
					rb(b, METAL.enamel, [u + side * 0.22, y, vm], 0.2, 0.012, hv2 - 0.02, 0.004);
					for (const v of [va + 0.4, vm, vb - 0.4]) lean(b, u + side * 0.03, y - 0.012, v, side > 0 ? 0 : Math.PI, 0, () => rb(b, METAL.enamel, [0.19, -0.03, 0], 0.19, 0.022, 0.004, 0.002));
					priceRail(b, u + side * 0.426, y - 0.004, va + 0.02, vb - 0.02, side);
					stock(u + side * 0.42, y + 0.013, va + 0.05, vb - 0.05, side, [[4, 3], [2, 4], [2, 3, 1], [0, 1]][(row + g) % 4], g * 10 + row * 2 + (side + 1));
				}
			});
			rb(b, METAL.enamel, [u, 1.68, vm], 0.44, 0.012, hv2, 0.004);
			// (the end cap: a poster of this week's offer over a shelf of it)
			put(b, u, 0.12, vb + 0.03, 0, () => {
				rb(b, METAL.enamel, [0, 0.83, 0.006], 0.42, 0.72, 0.006, 0.004);
				card(b, [ROOM.LABEL, 2], [0, 1.2, 0.0125], 0.36, 0.3);
				rb(b, METAL.enamel, [0, 0.42, 0.14], 0.42, 0.012, 0.14, 0.004);
				card(b, [ROOM.LABEL, 1], [0, 0.415, 0.2805], 0.41, 0.018);
			});
			stock(vb + 0.27, 0.565, u - 0.4, u + 0.4, 1, [[4], [3], [1]][g], 90 + g, true);
			block(b, u - 0.45, u + 0.45, cv - 2.15, cv + 2.15);
		});
		// -- the drinks chiller along the back: an insulated case, five wire shelves of bottles and cans, a lit header
		// with the department's name, and a row of glass doors in black frames with long handles, misted at the foot
		put(b, 0, 0, 0, 0, () => {
			const fa = cu - 1.2 - ((u1 - u0) / 2 - 1.6), fb = cu - 1.2 + ((u1 - u0) / 2 - 1.6), z0 = v0 + 0.22, zf = v0 + 0.92;
			rb(b, METAL.enamel, [(fa + fb) / 2, 1.2, z0 + 0.03], (fb - fa) / 2, 1.08, 0.03, 0.006);
			rb(b, PLASTIC.dark, [(fa + fb) / 2, 0.18, (z0 + zf) / 2], (fb - fa) / 2, 0.06, (zf - z0) / 2, 0.008);
			for (let k = 0; k < 14; k++) bx(b, PLASTIC.black, [(fa + fb) / 2, 0.135 + k * 0.007, zf + 0.001], (fb - fa) / 2 - 0.05, 0.0018, 0.001);
			rb(b, METAL.enamel, [(fa + fb) / 2, 2.2, (z0 + zf) / 2], (fb - fa) / 2, 0.06, (zf - z0) / 2 + 0.02, 0.008);
			put(b, (fa + fb) / 2, 2.44, zf - 0.02, 0, () => { rb(b, PLASTIC.white, [0, 0, 0], (fb - fa) / 2, 0.17, 0.02, 0.006); card(b, [ROOM.LABEL, 4], [0, 0, 0.0205], (fb - fa) / 2 - 0.02, 0.15); });
			[0.32, 0.68, 1.04, 1.4, 1.76].forEach((y, row) => {
				rb(b, METAL.chrome, [(fa + fb) / 2, y - 0.012, (z0 + zf) / 2 + 0.02], (fb - fa) / 2 - 0.02, 0.006, (zf - z0) / 2 - 0.06, 0.003);
				priceRail(b, zf - 0.075, y - 0.01, fa + 0.04, fb - 0.04, 1, true);
				stock(zf - 0.1, y - 0.004, fa + 0.06, fb - 0.06, 1, row < 2 ? [0] : row < 4 ? [0, 1] : [1], 40 + row, true);
			});
			const doors = Math.round((fb - fa) / 0.88), dw = (fb - fa) / doors;
			for (let k = 0; k <= doors; k++) {
				rb(b, METAL.black, [fa + k * dw, 1.17, zf], 0.028, 0.97, 0.03, 0.006);
				if (k === doors) break;
				const cx = fa + (k + 0.5) * dw;
				for (const y of [0.24, 2.1]) rb(b, METAL.black, [cx, y, zf], dw / 2 - 0.028, 0.035, 0.022, 0.005);
				rod(b, METAL.steel, [cx + (k % 2 ? -1 : 1) * (dw / 2 - 0.1), 0.95, zf + 0.055], [cx + (k % 2 ? -1 : 1) * (dw / 2 - 0.1), 1.45, zf + 0.055], 0.009, 12);
				for (const y of [0.97, 1.43]) rod(b, METAL.steel, [cx + (k % 2 ? -1 : 1) * (dw / 2 - 0.1), y, zf + 0.02], [cx + (k % 2 ? -1 : 1) * (dw / 2 - 0.1), y, zf + 0.055], 0.006, 8);
				bx(b, [ROOM.SHADE, 5], [fa + k * dw + 0.034, 1.17, zf - 0.04], 0.003, 0.9, 0.006);
				// (a sticker; the condensation along the foot of the glass is the pane's own: island2-glass.frag)
				if (k % 3 === 1) card(b, [ROOM.LABEL, 5], [cx - dw / 4, 1.7, zf + 0.014], 0.07, 0.05);
				pane([cx, 1.17, zf + 0.008], dw / 2 - 0.03, 0.9, 0.004);
			}
			glow(b, [(fa + fb) / 2 - 2.2, 1.3, zf + 0.4], [0.75, 0.9, 1.05], 3.4);
			glow(b, [(fa + fb) / 2 + 2.2, 1.3, zf + 0.4], [0.75, 0.9, 1.05], 3.4);
			block(b, u0, fb + 0.05, v0, zf + 0.06);
			// East of it: the door to the back room, shut, a notice on it.
			put(b, fb + 0.45, 0.12, z0, 0, () => {
				doorLeaf(b, 0, 0.012, 0, 0, { w: 0.8, skin: METAL.enamel });
				for (const x of [-0.03, 0.83]) rb(b, METAL.alu, [x, 1.0, 0.012], 0.03, 1.02, 0.03, 0.006);
				rb(b, METAL.alu, [0.4, 2.03, 0.012], 0.46, 0.03, 0.03, 0.006);
				card(b, [ROOM.LABEL, 5], [0.4, 1.5, 0.032], 0.12, 0.08);
			});
		});
		// -- the open chiller on the west wall: four sloping tiers under a lit canopy, a night blind rolled at its head
		put(b, 0, 0, 0, 0, () => {
			const va = v0 + 1.05, vb = cv - 1.05, vm = (va + vb) / 2, hv2 = (vb - va) / 2, x0 = u0 + 0.21;
			rb(b, METAL.enamel, [x0 + 0.04, 0.95, vm], 0.04, 0.83, hv2, 0.008);
			rb(b, METAL.enamel, [x0 + 0.36, 0.3, vm], 0.36, 0.18, hv2, 0.02);
			for (const v of [va, vb]) rb(b, METAL.enamel, [x0 + 0.33, 0.95, v], 0.33, 0.83, 0.02, 0.012);
			rb(b, METAL.enamel, [x0 + 0.3, 1.74, vm], 0.3, 0.05, hv2, 0.015);
			bx(b, [ROOM.SHADE, 5], [x0 + 0.5, 1.688, vm], 0.03, 0.003, hv2 - 0.05, 'y+');
			rod(b, PLASTIC.grey, [x0 + 0.56, 1.66, va + 0.03], [x0 + 0.56, 1.66, vb - 0.03], 0.02, 12);
			for (let k = 0; k < 12; k++) bx(b, PLASTIC.black, [x0 + 0.722, 0.16 + k * 0.008, vm], 0.001, 0.002, hv2 - 0.08);
			[0.5, 0.82, 1.12, 1.4].forEach((y, row) => {
				rb(b, METAL.enamel, [x0 + 0.34 - row * 0.02, y - 0.012, vm], 0.27 - row * 0.02, 0.008, hv2 - 0.022, 0.003);
				priceRail(b, x0 + 0.615 - row * 0.04, y - 0.006, va + 0.03, vb - 0.03, 1);
				stock(x0 + 0.6 - row * 0.04, y - 0.002, va + 0.06, vb - 0.06, 1, [[6], [7, 5], [5], [5, 7]][row], 120 + row);
			});
			put(b, x0 + 0.084, 0.12, vm, half, () => card(b, [ROOM.LABEL, 4], [0, 1.62, 0.5205], hv2 - 0.04, 0.042));
			glow(b, [x0 + 1.0, 1.3, vm], [0.95, 0.95, 0.9], 3.2);
			block(b, u0, x0 + 0.74, va - 0.03, vb + 0.03);
		});
		// -- the counter: a laminate front with a kick plate and the chain's stripe, a worktop; on it the till and its
		// screen, a card reader, the tray for change, the hot-food case, the steamer of buns, the coffee machine
		within(b, translation(0, 0.12, 0), () => {
			const cx = u1 - 1.3, ca = cv - 1.3, cb = cv + 2.5, cm = (ca + cb) / 2;
			put(b, 0, 0, 0, 0, () => {
				rb(b, WOOD.white, [cx, 0.47, cm], 0.38, 0.45, (cb - ca) / 2, 0.012);
				rb(b, PLASTIC.dark, [cx - 0.375, 0.05, cm], 0.012, 0.05, (cb - ca) / 2 - 0.01, 0.004);
				for (const [y, s] of [[0.62, PLASTIC.orange], [0.56, PLASTIC.green]] as const) rb(b, s, [cx - 0.384, y, cm], 0.004, 0.022, (cb - ca) / 2 - 0.004, 0.002);
				rb(b, CERAMIC.stone, [cx - 0.03, 0.935, cm], 0.44, 0.018, (cb - ca) / 2 + 0.02, 0.008);
			});
			put(b, cx, 0.953, cv - 0.4, -half, () => {
				rb(b, PLASTIC.dark, [0, 0.05, 0], 0.2, 0.05, 0.17, 0.012);
				card(b, [ROOM.KEYS, 1], [0, 0.101, 0.03], 0.15, 0.09, 'y', 1, true);
				lean(b, 0, 0.1, -0.12, 0, -0.3, () => { rb(b, PLASTIC.dark, [0, 0.11, 0], 0.16, 0.11, 0.012, 0.006); card(b, [ROOM.SCREEN, 1], [0, 0.11, 0.0125], 0.15, 0.1); });
				rod(b, PLASTIC.dark, [0, 0.1, -0.15], [0, 0.34, -0.2], 0.012, 12);
				lean(b, 0, 0.34, -0.2, Math.PI, -0.25, () => { rb(b, PLASTIC.dark, [0, 0.05, 0], 0.09, 0.05, 0.008, 0.004); card(b, [ROOM.SCREEN, 5], [0, 0.05, 0.0085], 0.08, 0.04); });
			});
			put(b, cx - 0.1, 0.953, cv + 0.02, -half, () => {
				rb(b, PLASTIC.grey, [0, 0.025, 0.1], 0.045, 0.025, 0.08, 0.01);
				card(b, [ROOM.KEYS, 2], [0, 0.0505, 0.12], 0.035, 0.045, 'y', 1, true);
				card(b, [ROOM.SCREEN, 5], [0, 0.0505, 0.05], 0.035, 0.018, 'y');
				tn(b, PLASTIC.clear, [-0.2, 0, 0.1], [[0.09, 0], [0.11, 0.02], [0.11, 0.035], [0.1, 0.035], [0.085, 0.012], [0, 0.01]], 24);
				for (let k = 0; k < 3; k++) tn(b, k ? METAL.steel : METAL.brass, [-0.22 + k * 0.03, 0.012, 0.09 + k * 0.012], [[0.011, 0], [0.011, 0.002], [0, 0.002]], 12);
			});
			// The hot case: trays of fried things under a warm lamp, glass on three sides, a menu card on top.
			put(b, cx, 0.953, cv + 1.25, -half, () => {
				rb(b, METAL.steel, [0, 0.03, 0], 0.45, 0.03, 0.3, 0.01);
				rb(b, METAL.steel, [0, 0.52, 0], 0.45, 0.03, 0.3, 0.01);
				for (const [x, z] of [[-0.44, -0.29], [0.44, -0.29], [-0.44, 0.29], [0.44, 0.29]]) rb(b, METAL.steel, [x, 0.275, z], 0.012, 0.22, 0.012, 0.004);
				for (let tier = 0; tier < 2; tier++) {
					rb(b, METAL.steel, [0, 0.075 + tier * 0.2, 0], 0.42, 0.006, 0.26, 0.003);
					for (let k = 0; k < 4; k++) {
						const x = -0.31 + k * 0.205;
						rb(b, METAL.steel, [x, 0.092 + tier * 0.2, 0], 0.09, 0.01, 0.22, 0.006);
						for (let i = 0; i < 4; i++) {
							// (a croquette, a piece of fried chicken, a skewer, a corn dog: each a breaded lump with its own shape)
							const z = -0.15 + i * 0.1, y = 0.118 + tier * 0.2;
							if ((k + tier) % 3 === 0) { ball(b, LEAF.crust, [x, y, z], 0.04, 0.02, 0.032); ball(b, LEAF.crust, [x + 0.012, y + 0.006, z + 0.01], 0.022, 0.014, 0.02); }
							else if ((k + tier) % 3 === 1) { ball(b, LEAF.crust, [x - 0.02, y, z], 0.03, 0.022, 0.026); ball(b, LEAF.crust, [x + 0.02, y + 0.002, z + 0.006], 0.026, 0.02, 0.024); }
							else { ball(b, LEAF.crust, [x, y, z], 0.05, 0.016, 0.018); rod(b, WOOD.pine, [x + 0.04, y, z], [x + 0.085, y, z], 0.0025, 5); }
						}
					}
				}
				bx(b, [ROOM.SHADE, 0], [0, 0.488, 0], 0.36, 0.002, 0.2, 'y+');
				pane([cx - 0.302, 0.12 + 0.953 + 0.275, cv + 1.25], 0.003, 0.215, 0.43);   // (the customers' side: panes are placed in the island's frame)
				lean(b, 0, 0.55, 0, 0, -0.2, () => { rb(b, PLASTIC.black, [0, 0.09, 0], 0.3, 0.09, 0.006, 0.004); card(b, [ROOM.LABEL, 6], [0, 0.09, 0.0065], 0.29, 0.085); });
				glow(b, [0, 0.42, 0.25], [1.2, 0.7, 0.3], 2.4);
			});
			// The steamer: a glass cabinet with three tiers of white buns, steam misting its panes.
			put(b, cx, 0.953, cv + 2.12, -half, () => {
				rb(b, METAL.steel, [0, 0.04, 0], 0.19, 0.04, 0.19, 0.01);
				rb(b, METAL.steel, [0, 0.56, 0], 0.19, 0.03, 0.19, 0.01);
				for (const [x, z] of [[-0.18, -0.18], [0.18, -0.18], [-0.18, 0.18], [0.18, 0.18]]) rb(b, METAL.steel, [x, 0.3, z], 0.01, 0.23, 0.01, 0.004);
				for (let tier = 0; tier < 3; tier++) {
					tn(b, METAL.steel, [0, 0.11 + tier * 0.15, 0], [[0.16, 0], [0.165, 0.004], [0.16, 0.008], [0, 0.008]], 24);
					for (let k = 0; k < 4; k++) {
						const x = Math.cos(k * 1.571 + tier) * 0.085, z = Math.sin(k * 1.571 + tier) * 0.085;
						tn(b, tier === 1 && k % 2 ? CERAMIC.mustard : CERAMIC.white, [x, 0.118 + tier * 0.15, z], [[0.045, 0], [0.058, 0.014], [0.05, 0.04], [0.02, 0.056], [0, 0.058]], 16);
						tn(b, PAPER.shade, [x, 0.1185 + tier * 0.15, z], [[0, 0], [0.05, 0]], 12);
					}
				}
			});
			// (its three panes: real glass, placed in the island's frame like every pane; the steam's mist on them is the
			// glass shader's, which knows where the steamer stands: STEAMER there)
			for (const s of [-1, 1]) pane([cx, 0.12 + 0.953 + 0.3, cv + 2.12 + s * 0.185], 0.17, 0.22, 0.002);
			pane([cx - 0.185, 0.12 + 0.953 + 0.3, cv + 2.12], 0.002, 0.22, 0.17);
			put(b, cx, 0.953, cv - 1.0, -half, () => {
				rb(b, METAL.black, [0, 0.24, 0], 0.17, 0.24, 0.2, 0.02);
				rb(b, METAL.steel, [0, 0.16, 0.17], 0.13, 0.008, 0.06, 0.004);
				rb(b, METAL.steel, [0, 0.03, 0.23], 0.14, 0.008, 0.05, 0.003);
				card(b, [ROOM.SCREEN, 5], [0, 0.4, 0.2005], 0.07, 0.03);
				for (const x of [-0.06, 0.06]) tn(b, METAL.chrome, [x, 0.27, 0.17], [[0.012, 0], [0.012, 0.05]], 12);
				for (let k = 0; k < 3; k++) for (let i = 0; i < 4; i++) tn(b, PAPER.shade, [0.28 + k * 0.085, i * 0.012, 0.02 + (k % 2) * 0.03], [[0.028, 0], [0.04, 0.095], [0.042, 0.095], [0.04, 0.09], [0.027, 0.004]], 14);
				tn(b, PAPER.shade, [-0.01, 0.168, 0.17], [[0.028, 0], [0.04, 0.095], [0.042, 0.095]], 14);
			});
			// Behind the counter: shelves to the ceiling's signs, cartons of cigarettes and such in their rows.
			put(b, 0, 0, 0, 0, () => {
				rb(b, METAL.enamel, [u1 - 0.3, 1.08, cv + 0.6], 0.012, 0.9, 1.6, 0.004);
				for (const v of [cv - 1.0, cv + 0.6, cv + 2.2]) rb(b, METAL.enamel, [u1 - 0.44, 1.08, v], 0.15, 0.9, 0.012, 0.004);
				[0.63, 0.98, 1.33, 1.68].forEach((y, row) => {
					rb(b, METAL.enamel, [u1 - 0.45, y - 0.012, cv + 0.6], 0.14, 0.01, 1.6, 0.003);
					priceRail(b, u1 - 0.594, y - 0.006, cv - 0.98, cv + 2.18, -1);
					stock(u1 - 0.585, y + 0.12, cv - 0.95, cv + 2.15, -1, row < 2 ? [2] : [2, 4], 70 + row);
				});
			});
			block(b, u1 - 1.75, u1 - 0.85, cv - 1.3, cv + 2.5);
			// -- the cash machine by the window. A lower cabinet with its service door and vents; a console sloping towards
			// whoever stands before it, with the cash shutter, the keypad behind its shield and the coin tray; over it the
			// screen leaning in a deep bay between two wings (nobody reads it from the side), the card and receipt slots under
			// the screen; a handset in its cradle for when it swallows a card; the lit header; a camera's eye under the hood.
			put(b, u0 + 0.215, 0, v1 - 1.0, half, () => {
				const W = PLASTIC.white, G = PLASTIC.grey, D = PLASTIC.dark;
				rb(b, D, [0, 0.035, 0.29], 0.29, 0.035, 0.26, 0.006);
				rb(b, W, [0, 0.49, 0.3], 0.31, 0.42, 0.3, 0.03, 0.9);
				rb(b, G, [0, 0.47, 0.6015], 0.255, 0.33, 0.0035, 0.003);
				for (let k = 0; k < 7; k++) rb(b, D, [-0.02, 0.2 + k * 0.021, 0.6055], 0.19, 0.0045, 0.0025, 0.002);
				within(b, [translation(0.2, 0.7, 0.605), rotation('x', half)], () => {
					tn(b, METAL.chrome, [0, 0, 0], [[0.013, 0], [0.014, 0.003], [0.012, 0.006], [0, 0.006]], 16);
					rb(b, PLASTIC.black, [0, 0.0062, 0], 0.002, 0.0006, 0.007, 0.0004);
				});
				card(b, [ROOM.LABEL, 12], [-0.12, 0.7, 0.6054], 0.09, 0.035);
				// (the console: built in its own slope, y up the slope, z out of its face)
				rb(b, W, [0, 0.95, 0.3], 0.31, 0.045, 0.28, 0.02);
				lean(b, 0, 0.925, 0.6, 0, -1.22, () => {
					rb(b, G, [0, 0.145, -0.012], 0.31, 0.15, 0.014, 0.01);
					// the cash shutter in its steel frame; a finger groove before it
					rb(b, METAL.steel, [-0.07, 0.17, 0.003], 0.18, 0.055, 0.003, 0.002);
					rb(b, PLASTIC.black, [-0.07, 0.17, 0.0064], 0.165, 0.04, 0.0012, 0.001);
					for (let k = 0; k < 5; k++) rb(b, METAL.steel, [-0.07, 0.14 + k * 0.015, 0.0078], 0.163, 0.0055, 0.0008, 0.0006);
					rb(b, D, [-0.07, 0.085, 0.002], 0.12, 0.012, 0.003, 0.003);
					// the keypad under its shield
					rb(b, D, [0.2, 0.15, 0.002], 0.075, 0.085, 0.003, 0.003);
					card(b, [ROOM.KEYS, 2], [0.2, 0.15, 0.0055], 0.055, 0.065);
					for (const sx of [-1, 1]) rb(b, D, [0.2 + sx * 0.078, 0.17, 0.035], 0.004, 0.07, 0.035, 0.003);
					rb(b, D, [0.2, 0.243, 0.035], 0.08, 0.004, 0.035, 0.003);
					// the coin tray: a shallow steel dish let into the console
					within(b, [translation(-0.21, 0.06, 0.004), rotation('x', half)], () => tn(b, METAL.steel, [0, 0, 0], smooth([[0.05, 0.004], [0.046, 0.001], [0.03, -0.006], [0, -0.008]]), 28));
				});
				// the upper body, the bay, the wings and the hood
				rb(b, W, [0, 1.3, 0.14], 0.31, 0.3, 0.14, 0.025);
				for (const sx of [-1, 1]) rb(b, W, [sx * 0.293, 1.3, 0.4], 0.017, 0.28, 0.13, 0.012);
				rb(b, W, [0, 1.585, 0.31], 0.31, 0.03, 0.22, 0.018);
				lean(b, 0, 1.09, 0.36, 0, -0.3, () => {
					rb(b, D, [0, 0.19, -0.004], 0.245, 0.19, 0.012, 0.008);
					rb(b, PLASTIC.black, [0, 0.2, 0.0085], 0.215, 0.155, 0.002, 0.002);
					card(b, [ROOM.SCREEN, 1], [0, 0.2, 0.0108], 0.2, 0.14);
					// under the screen: the card slot, lit green round its mouth; the slot the receipt comes out of, one in it
					rb(b, PLASTIC.green, [0.14, 0.025, 0.006], 0.06, 0.014, 0.006, 0.004);
					rb(b, PLASTIC.black, [0.14, 0.025, 0.0122], 0.045, 0.003, 0.0006, 0.0004);
					rb(b, G, [-0.12, 0.025, 0.006], 0.075, 0.014, 0.006, 0.004);
					rb(b, PLASTIC.black, [-0.12, 0.025, 0.0122], 0.06, 0.003, 0.0006, 0.0004);
					lean(b, -0.12, 0.025, 0.012, 0, 1.2, () => rb(b, PAPER.page, [0, 0.02, 0], 0.035, 0.022, 0.0004, 0.0002));
				});
				// the handset in its cradle on the left wing, its cord in coils
				put(b, -0.272, 1.33, 0.44, 0, () => {
					rb(b, D, [0, 0, 0], 0.006, 0.11, 0.03, 0.004);
					tb(b, PLASTIC.black, [[0.012, 0.085, 0], [0.03, 0.09, 0], [0.036, 0.06, 0], [0.034, -0.06, 0], [0.03, -0.09, 0], [0.012, -0.085, 0]], [0.018, 0.02, 0.014, 0.014, 0.02, 0.018], 14);
					const coil: Vec3[] = [];
					for (let i = 0; i <= 90; i++) { const t = i / 90, a = t * 44; coil.push([0.03 + 0.008 * Math.cos(a), -0.1 - t * 0.2 + 0.03 * Math.sin(t * Math.PI), 0.008 * Math.sin(a) + 0.03 * Math.sin(t * Math.PI)]); }
					tb(b, PLASTIC.black, coil, 0.0022, 5);
				});
				within(b, [translation(0.2, 1.555, 0.44), rotation('x', Math.PI)], () => tn(b, PLASTIC.black, [0, 0, 0], smooth([[0.03, 0], [0.028, 0.012], [0.018, 0.024], [0, 0.028]]), 24));
				// the header, lit from within; a notice on the wing; a hook for a stick or an umbrella
				rb(b, PLASTIC.sky, [0, 1.69, 0.22], 0.31, 0.075, 0.22, 0.02);
				card(b, [ROOM.LABEL, 10], [0, 1.69, 0.4405], 0.28, 0.058);
				put(b, 0.3105, 1.2, 0.4, half, () => card(b, [ROOM.LABEL, 12], [0, 0, 0], 0.08, 0.05));
				tb(b, METAL.chrome, [[0.31, 0.86, 0.5], [0.345, 0.86, 0.5], [0.36, 0.875, 0.5], [0.36, 0.93, 0.5]], 0.005, 8);
				block(b, -0.32, 0.38, 0, 0.62);
			});
			// -- the magazines at the window, their covers to the aisle; the copier; baskets; umbrellas; the bins
			put(b, door - 2.15, 0, v1 - 0.12, Math.PI, () => shelving(b, { w: 1.9, h: 1.45, d: 0.26, skin: METAL.enamel, rows: 4, cols: 2, back: true, fill: (row, col, w, _h, d) => {
				for (let k = 0; k < 5; k++) lean(b, 0.1 + k * (w - 0.2) / 4, 0.004, d * 0.35, 0, -0.22, () => { rb(b, PAPER.page, [0, 0.14, -0.003], 0.085, 0.14, 0.003, 0.001); card(b, [ROOM.LABEL, 7], [0, 0.14, 0.0005 + (row * 10 + col * 5 + k) * 1e-6], 0.085, 0.14); });
				rb(b, METAL.enamel, [w / 2, 0.03, d - 0.006], w / 2, 0.03, 0.004, 0.002);
			} }));
			// The copier: three paper cassettes; over them the bay the copies come out into; the scanner with its feeder
			// (a lid with a hump the originals are drawn through and a tray they are laid on); the panel on its arm, a
			// screen and keys and the two big buttons; at its side the box that takes the coins, on a post; reams of paper.
			put(b, u0 + 0.215, 0, cv + 0.25, half, () => {
				const W = PLASTIC.white, G = PLASTIC.grey, D = PLASTIC.dark;
				for (const [x, z] of [[-0.27, 0.07], [0.27, 0.07], [-0.27, 0.55], [0.27, 0.55]]) {
					ball(b, PLASTIC.black, [x, 0.024, z], 0.024, 0.024, 0.014);
					rb(b, METAL.steel, [x, 0.05, z], 0.016, 0.008, 0.02, 0.003);
				}
				rb(b, W, [0, 0.36, 0.31], 0.31, 0.3, 0.3, 0.02, 0.9);
				for (let k = 0; k < 3; k++) {
					const y = 0.155 + k * 0.19;
					rb(b, W, [0, y, 0.612], 0.295, 0.088, 0.006, 0.006);
					rb(b, D, [0, y + 0.045, 0.6185], 0.1, 0.014, 0.004, 0.004);
					rb(b, PLASTIC.clear, [0.25, y, 0.6185], 0.008, 0.05, 0.0015, 0.001);
					card(b, [ROOM.LABEL, 12], [-0.21, y - 0.03, 0.6184], 0.05, 0.02);
				}
				// (the bay: two cheeks and a back, the tray sloping up out of it, copies lying on it)
				for (const sx of [-1, 1]) rb(b, W, [sx * 0.27, 0.78, 0.31], 0.04, 0.12, 0.3, 0.015);
				rb(b, W, [0, 0.78, 0.07], 0.24, 0.12, 0.06, 0.012);
				lean(b, 0, 0.69, 0.14, 0, -1.47, () => {
					rb(b, G, [0, 0.23, 0], 0.225, 0.23, 0.006, 0.005);
					pile(b, 0, 0.012, -0.2, 2, PAPER.page, 0.105, 0.148, 9);
				});
				rb(b, W, [0, 0.94, 0.31], 0.33, 0.045, 0.31, 0.016);
				rb(b, PLASTIC.black, [0, 0.9875, 0.31], 0.3, 0.003, 0.28, 0.002);
				rb(b, W, [-0.02, 1.02, 0.28], 0.31, 0.03, 0.27, 0.02);
				rb(b, G, [-0.2, 1.075, 0.28], 0.125, 0.03, 0.25, 0.022);
				rb(b, D, [-0.073, 1.075, 0.28], 0.003, 0.016, 0.2, 0.002);
				lean(b, 0.1, 1.058, 0.28, half, -1.42, () => {
					rb(b, G, [0, 0.16, 0], 0.2, 0.16, 0.004, 0.003);
					for (const sx of [-1, 1]) rb(b, D, [sx * 0.15, 0.1, 0.012], 0.006, 0.08, 0.012, 0.003);
					pile(b, 0, 0.006, -0.13, 1, PAPER.page, 0.105, 0.148, 4);
				});
				// (the panel: on an arm at the front, tilted up to the user)
				rb(b, G, [0.12, 0.99, 0.6], 0.05, 0.02, 0.04, 0.01);
				lean(b, 0.1, 0.99, 0.63, 0, -0.95, () => {
					rb(b, D, [0, 0.08, -0.004], 0.22, 0.085, 0.012, 0.008);
					rb(b, PLASTIC.black, [-0.08, 0.085, 0.0085], 0.115, 0.07, 0.001, 0.001);
					card(b, [ROOM.SCREEN, 1], [-0.08, 0.085, 0.0098], 0.105, 0.062);
					card(b, [ROOM.KEYS, 2], [0.1, 0.095, 0.0085], 0.045, 0.055);
					for (const [x, s] of [[0.185, PLASTIC.green], [0.185, PLASTIC.red]] as const) within(b, [translation(x, s === PLASTIC.green ? 0.115 : 0.05, 0.008), rotation('x', half)], () => tn(b, s, [0, 0, 0], smooth([[0.017, 0], [0.017, 0.004], [0.013, 0.007], [0, 0.008]]), 20));
				});
				// (the coin box)
				rb(b, D, [0.47, 0.02, 0.36], 0.1, 0.02, 0.12, 0.006);
				rb(b, METAL.steel, [0.47, 0.42, 0.36], 0.025, 0.4, 0.025, 0.008);
				rb(b, G, [0.47, 0.98, 0.36], 0.085, 0.17, 0.1, 0.014);
				rb(b, PLASTIC.black, [0.47, 1.08, 0.4605], 0.06, 0.03, 0.0015, 0.001);
				card(b, [ROOM.SCREEN, 1], [0.47, 1.08, 0.4622], 0.052, 0.022);
				rb(b, METAL.steel, [0.435, 1.0, 0.4605], 0.012, 0.02, 0.002, 0.0015);
				rb(b, PLASTIC.black, [0.435, 1.0, 0.4627], 0.0016, 0.013, 0.0005, 0.0003);
				rb(b, METAL.steel, [0.505, 1.0, 0.4605], 0.022, 0.006, 0.002, 0.0015);
				within(b, [translation(0.47, 0.875, 0.455), rotation('x', half - 0.5)], () => tn(b, D, [0, 0, 0], smooth([[0.045, 0.006], [0.042, 0], [0.03, -0.012], [0, -0.015]]), 24));
				card(b, [ROOM.LABEL, 12], [0.47, 0.94, 0.4608], 0.06, 0.022);
				tb(b, PLASTIC.black, [[0.39, 0.9, 0.3], [0.36, 0.85, 0.2], [0.34, 0.86, 0.12]], 0.006, 8);
				// (reams of paper on a shelf beside it, in their wrappers; the price list on the wall)
				rb(b, W, [-0.44, 0.6, 0.3], 0.085, 0.008, 0.2, 0.004);
				for (const y of [0.3, 0.6]) tb(b, METAL.steel, [[-0.5, y - 0.2, 0.1], [-0.5, y - 0.01, 0.1]], 0.006, 8);
				for (let k = 0; k < 3; k++) put(b, -0.44, 0.608 + k * 0.052, 0.3, 0.06 * Math.sin(k * 2.2), () => { rb(b, PAPER.card, [0, 0.026, 0], 0.075, 0.025, 0.15, 0.006); card(b, [ROOM.LABEL, 12], [0, 0.026, 0.1505], 0.05, 0.016); });
				card(b, [ROOM.LABEL, 11], [0.05, 1.6, 0.004], 0.21, 0.28);
				block(b, -0.54, 0.58, 0, 0.66);
			});
			put(b, door + 1.45, 0, v1 - 0.5, 0, () => {
				// (shopping baskets, stacked: a tapering tub with a rim and two wire handles folded down)
				for (let k = 0; k < 6; k++) put(b, 0, k * 0.055, 0, 0, () => {
					const s = k % 2 ? PLASTIC.blue : PLASTIC.sky;
					for (const sz of [-1, 1]) { lean(b, 0, 0, sz * 0.13, 0, sz * 0.12, () => rb(b, s, [0, 0.11, 0], 0.2, 0.1, 0.004, 0.003)); lean(b, sz * 0.2, 0, 0, 0, 0, () => rb(b, s, [0, 0.11, 0], 0.004, 0.1, 0.13, 0.003), -sz * 0.12); }
					rb(b, s, [0, 0.012, 0], 0.19, 0.006, 0.12, 0.004);
					for (const sz of [-1, 1]) rb(b, s, [0, 0.212, sz * 0.146], 0.218, 0.008, 0.008, 0.004);
					for (const sx of [-1, 1]) rb(b, s, [sx * 0.214, 0.212, 0], 0.008, 0.008, 0.146, 0.004);
					if (k === 5) for (const sz of [-1, 1]) tb(b, METAL.chrome, [[-0.15, 0.22, sz * 0.13], [-0.15, 0.225, sz * 0.03], [0.15, 0.225, sz * 0.03], [0.15, 0.22, sz * 0.13]], 0.004, 6);
				});
				block(b, -0.25, 0.25, -0.18, 0.18);
			});
			umbrellaStand(b, door - 1.3, v1 - 0.45, [PLASTIC.clear, PLASTIC.clear, PLASTIC.clear, CLOTH.navy]);
			put(b, door + 2.75, 0, v1 - 0.1, Math.PI, () => {
				// The bins: one cabinet, three round mouths with flaps, a label over each.
				rb(b, METAL.enamel, [0, 0.45, 0.2], 0.6, 0.45, 0.2, 0.015, 0.9);
				rb(b, PLASTIC.dark, [0, 0.04, 0.38], 0.58, 0.04, 0.02, 0.004);
				for (let k = 0; k < 3; k++) within(b, [translation(-0.4 + k * 0.4, 0.62, 0.401), rotation('x', half)], () => {
					tn(b, METAL.steel, [0, 0, 0], [[0.1, 0], [0.105, 0.006], [0.1, 0.012], [0.085, 0.012], [0.085, 0]], 24);
					tn(b, PLASTIC.black, [0, 0.003, 0], [[0, 0], [0.085, 0]], 24);
				});
				card(b, [ROOM.LABEL, 3], [0, 0.8, 0.4005], 0.56, 0.06);
				block(b, -0.62, 0.62, 0, 0.42);
			});
			put(b, u1 - 0.42, 0, v1 - 0.4, 0, () => {
				tn(b, PLASTIC.red, [0, 0, 0], [[0.07, 0], [0.075, 0.01], [0.075, 0.38], [0.04, 0.44], [0.025, 0.5], [0, 0.5]], 24);
				tb(b, PLASTIC.black, [[0, 0.47, 0], [-0.08, 0.5, 0], [-0.1, 0.3, -0.02]], 0.008, 12);
				rb(b, METAL.steel, [0.01, 0.52, 0], 0.03, 0.012, 0.012, 0.004);
				card(b, [ROOM.LABEL, 5], [0, 0.25, 0.0755], 0.04, 0.06);
			});
			put(b, u1 - 0.215, 0, cv + 0.6, -half, () => wallClock(b, 0, 2.6, 0.16));
			put(b, u0 + 0.215, 0, v1 - 2.2, half, () => { for (let k = 0; k < 2; k++) card(b, [ROOM.LABEL, 2], [k * 0.75 - 0.3, 1.35 + 0.0 * k, 0.004 + k * 1e-5], 0.3, 0.42); });
			rug(b, RUG.coir, door, v1 - 0.6, 1.8, 0.9);
		});
	});
}

function park(b: MeshBuilder) {
	// Swings, a slide, a sandbox, a climbing dome, benches, a drinking fountain, two lamps: island2-street.ts.
	// (The park's trees are real ones: world.ts SAPLINGS, grown by tree.ts like the first island's.)
	playground(b);
}

function street(b: MeshBuilder) {
	// Utility poles and their wires, road signs, the bus stop and its shelter, the mirror at the lot's exit, kerb-side
	// planters, street lamps: island2-street.ts. Here only the row of vending machines by the park.
	streetFurniture(b);
	for (const u of [-6.2, -5.1, -4.0]) vending(b, u, 10.2, -1);
}

/** A stone lantern (kasuga): base, shaft, a platform, the lit firebox, a six-sided roof and its jewel. */
function stoneLantern(b: MeshBuilder, u: number, v: number, y = 0.03, s = 1) {
	gardenLantern(b, u, v, y, s, 7, 27);   // (island2-street.ts; 7: granite, 27: lit lantern paper)
}

/** Stepping stones along a line of points: flat, irregular, a stride apart. */
function steppingStones(b: MeshBuilder, pts: [number, number][], y = 0.03) {
	let k = 0;
	for (let i = 0; i < pts.length - 1; i++) {
		const [au, av] = pts[i], [cu, cv] = pts[i + 1], n = Math.max(1, Math.round(Math.hypot(cu - au, cv - av) / 0.62));
		for (let j = 0; j < n; j++, k++) {
			const t = j / n, w = 0.09 * Math.sin(k * 2.4);
			steppingStone(b, au + (cu - au) * t + w, av + (cv - av) * t - w, y, 0.25 + 0.05 * Math.sin(k * 1.7), 0.21 + 0.05 * Math.cos(k * 2.9), 7);
		}
	}
}

/** A clipped shrub: a mound of two or three rounded masses. */
function shrub(b: MeshBuilder, u: number, v: number, s: number, y = 0.03) {
	clippedShrub(b, u, v, s, y, IMAT.FOLIAGE);   // (island2-street.ts)
}

/** A low bamboo fence (yotsume-gaki) from a to c: posts, two rails, uprights tied in between. */
function bambooFence(b: MeshBuilder, a: [number, number], c: [number, number], y = 0) {
	const len = Math.hypot(c[0] - a[0], c[1] - a[1]), n = Math.round(len / 0.3);
	for (let i = 0; i <= n; i++) {
		const t = i / n, u = a[0] + (c[0] - a[0]) * t, v = a[1] + (c[1] - a[1]) * t, post = i % 6 === 0;
		pole(b, [u, y, v], [u, y + (post ? 1.0 : 0.86 - 0.06 * (i % 2)), v], post ? 0.04 : 0.016, post ? 0.04 : 0.016, post ? 10 : 6, post ? IMAT.TIMBER : 25);
	}
	for (const h of [0.36, 0.72]) pole(b, [a[0], y + h, a[1]], [c[0], y + h, c[1]], 0.02, 0.02, 8, 25);
	ISLAND2_SOLIDS.push({ kind: 'box', x: ISLAND2.x + (a[0] + c[0]) / 2, z: ISLAND2.z + (a[1] + c[1]) / 2, hx: Math.abs(c[0] - a[0]) / 2 + 0.05, hz: Math.abs(c[1] - a[1]) / 2 + 0.05, yaw: 0, top: G + y + 1.0 });
}

/**
 * The gardens: a courtyard garden laid out between the house and the shop (a gravel walk with stepping stones from
 * the pavement to a pond among rocks, moss mounds, clipped shrubs, a stone lantern, a bench, a bamboo fence at its
 * back), and a moss garden behind the house (stepping stones from the house's corner to a water basin under a
 * lantern, standing stones, shrubs). Laid on ground that world.ts keeps level and clear of turf (paved2).
 */
function gardens(b: MeshBuilder) {
	const MOSS = 41, GRAVEL = 40, STONE = 7;
	// 1. The courtyard garden, u -2.9..3.3, v -12.6..0.3.
	b.box([0.2, 0.012, -6.15], 3.1, 0.03, 6.45, MOSS, 1, 'y-', true);
	for (const [du, dv, hu, hv] of [[-3.15, 0, 0.07, 6.5], [3.15, 0, 0.07, 6.5], [0, -6.5, 3.2, 0.07], [0, 6.5, 3.2, 0.07]]) rbox(b, [0.2 + du, 0.04, -6.15 + dv], hu, 0.06, hv, STONE, 0.015, 0.7);
	// The walk: gravel in a stone edge, winding from the pavement to the pond, stepping stones along it.
	const walk: [number, number][] = [[0.3, 0.1], [0.5, -1.6], [-0.4, -3.2], [-0.6, -4.9], [0.4, -6.3], [0.9, -7.6]];
	for (let i = 0; i < walk.length - 1; i++) {
		const [au, av] = walk[i], [cu, cv] = walk[i + 1];
		b.beam([[au, 0.036, av], [cu, 0.036, cv]], 0.62, 0.012, GRAVEL, [1, 0, 0]);
		turned(b, [cu, 0.024, cv], [[0.62, 0], [0.62, 0.024], [0, 0.024]], 16, GRAVEL);
	}
	steppingStones(b, walk, 0.05);
	// The pond: still water in a ring of rocks, a flat stone to stand on at its edge, iris-leaved clumps beside it.
	addSphere(b, [0.9, 0.03, -9.6], 1.75, 0.02, 1.3, 23, 3);
	for (let k = 0; k < 15; k++) {
		const a = k * 0.419 + 0.2, rr = 1.0 + 0.12 * Math.sin(k * 2.7);
		addSphere(b, [0.9 + Math.cos(a) * 1.8 * rr, 0.08, -9.6 + Math.sin(a) * 1.36 * rr], 0.3 + 0.12 * Math.sin(k * 1.3), 0.16 + 0.1 * Math.abs(Math.sin(k * 2.1)), 0.26 + 0.1 * Math.cos(k * 1.9), STONE, 2);
	}
	addSphere(b, [0.9, 0.06, -8.05], 0.55, 0.05, 0.4, STONE, 2);
	addSphere(b, [1.6, 0.25, -11.0], 0.55, 0.75, 0.45, STONE, 3);          // the standing stone behind the water
	addSphere(b, [2.25, 0.15, -10.7], 0.4, 0.35, 0.36, STONE, 3);
	ISLAND2_SOLIDS.push({ kind: 'box', x: ISLAND2.x + 0.9, z: ISLAND2.z - 9.7, hx: 1.9, hz: 1.45, yaw: 0, top: G + 0.5 });
	// Moss mounds, shrubs clipped round, the lantern where the walk turns, a bench facing the pond.
	for (const [u, v, r] of [[-1.9, -1.4, 0.9], [2.2, -2.9, 1.0], [-2.0, -6.9, 0.8], [2.3, -6.0, 0.7], [-1.6, -10.8, 1.0]]) turned(b, [u, 0.03, v], [[r, 0], [r * 0.85, 0.08], [r * 0.45, 0.17], [0, 0.2]], 20, MOSS);
	shrub(b, -1.9, -1.4, 0.8, 0.14);
	shrub(b, 2.3, -3.0, 1.0, 0.14);
	shrub(b, -2.1, -7.0, 0.7, 0.14);
	shrub(b, -1.7, -10.9, 0.9, 0.14);
	shrub(b, 2.5, -0.9, 0.6);
	stoneLantern(b, 1.7, -5.0, 0.04, 1.05);
	rbox(b, [-1.5, 0.44, -8.9], 0.24, 0.03, 0.8, IMAT.TIMBER, 0.012);
	for (const dv of [-0.6, 0.6]) rbox(b, [-1.5, 0.22, -8.9 + dv], 0.2, 0.2, 0.06, STONE, 0.012, 0.6);
	ISLAND2_SOLIDS.push({ kind: 'box', x: ISLAND2.x - 1.5, z: ISLAND2.z - 8.9, hx: 0.25, hz: 0.82, yaw: 0, top: G + 0.6 });
	bambooFence(b, [-2.8, -12.5], [3.2, -12.5]);
	// 2. The moss garden behind the house, u -16..-6.5, v -20..-13.2.
	b.box([-11.25, 0.012, -16.6], 4.75, 0.03, 3.4, MOSS, 1, 'y-', true);
	for (const [du, dv, hu, hv] of [[-4.8, 0, 0.07, 3.45], [4.8, 0, 0.07, 3.45], [0, -3.45, 4.85, 0.07], [0, 3.45, 4.85, 0.07]]) rbox(b, [-11.25 + du, 0.04, -16.6 + dv], hu, 0.06, hv, STONE, 0.015, 0.7);
	steppingStones(b, [[-7.2, -13.6], [-8.2, -15.2], [-10.0, -16.2], [-12.0, -16.4], [-13.6, -17.4]], 0.04);
	// The basin: a hollowed boulder with water in it, a bamboo spout, a ladle, pebbles around; its lantern behind.
	turned(b, [-14.3, 0.03, -18.0], [[0.36, 0], [0.44, 0.2], [0.42, 0.42], [0.31, 0.46], [0.28, 0.4], [0, 0.38]], 24, STONE);
	turned(b, [-14.3, 0.44, -18.0], [[0.28, 0], [0, 0.001]], 20, 23);
	pole(b, [-14.9, 0.03, -18.2], [-14.9, 0.9, -18.2], 0.03, 0.028, 10, 25);
	pole(b, [-14.93, 0.85, -18.2], [-14.42, 0.74, -18.05], 0.022, 0.02, 10, 25);
	pole(b, [-14.6, 0.5, -17.8], [-13.95, 0.5, -18.1], 0.008, 0.008, 6, 25);
	for (let k = 0; k < 9; k++) addSphere(b, [-14.3 + Math.cos(k * 0.7) * (0.62 + 0.1 * Math.sin(k * 3.1)), 0.07, -18.0 + Math.sin(k * 0.7) * 0.66], 0.15, 0.07, 0.12, STONE, 2);
	solidPost(-14.3, -18.0, 0.55);
	stoneLantern(b, -15.2, -19.2, 0.04, 0.95);
	for (const [u, v, s2] of [[-9.0, -18.6, 1.0], [-7.6, -18.0, 0.6], [-12.2, -14.3, 0.7]]) {
		turned(b, [u, 0.03, v], [[1.2 * s2, 0], [1.0 * s2, 0.07], [0, 0.11]], 20, MOSS);
		addSphere(b, [u, 0.42 * s2, v], 0.4 * s2, 0.68 * s2, 0.33 * s2, STONE, 3);
		addSphere(b, [u + 0.5 * s2, 0.2 * s2, v + 0.22 * s2], 0.3 * s2, 0.25 * s2, 0.26 * s2, STONE, 3);
		solidPost(u, v, 0.55 * s2);
	}
	shrub(b, -10.6, -19.2, 0.9);
	shrub(b, -12.6, -19.4, 0.7);
	shrub(b, -7.2, -15.8, 0.75);
	shrub(b, -15.2, -14.4, 0.85);
	bambooFence(b, [-16.0, -20.05], [-6.5, -20.05]);
}

/**
 * The block's front garden, on what was bare lawn between the pavement and the ground-floor terraces: a moss bed in a
 * stone kerb, a walk of stepping stones along it from the pavement, a row of clipped shrubs against the terraces'
 * railing, a group of three standing stones, a stone lantern where the walk turns, a water basin with its spout.
 */
function blockGarden(b: MeshBuilder) {
	const MOSS = 41, STONE = 7;
	b.box([9.5, 0.012, 12.95], 6.6, 0.03, 1.45, MOSS, 1, 'y-', true);
	for (const [du, dv, hu, hv] of [[0, -1.5, 6.7, 0.07], [0, 1.5, 6.7, 0.07], [-6.65, 0, 0.07, 1.5], [6.65, 0, 0.07, 1.5]]) rbox(b, [9.5 + du, 0.04, 12.95 + dv], hu, 0.06, hv, STONE, 0.015, 0.7);
	steppingStones(b, [[15.9, 11.3], [14.6, 12.6], [12.0, 12.9], [8.0, 12.75], [4.0, 12.9]], 0.05);
	for (let k = 0; k < 8; k++) shrub(b, 3.6 + k * 1.7, 14.05, 0.55 + 0.08 * (k % 3));
	for (const [u, v, s2] of [[8.6, 12.0, 1.0], [9.35, 12.25, 0.65], [8.1, 12.35, 0.5]]) {
		turned(b, [u, 0.03, v], [[0.7 * s2, 0], [0.6 * s2, 0.06], [0, 0.09]], 18, MOSS);
		addSphere(b, [u, 0.38 * s2, v], 0.3 * s2, 0.6 * s2, 0.26 * s2, STONE, 3);
	}
	ISLAND2_SOLIDS.push({ kind: 'box', x: ISLAND2.x + 8.75, z: ISLAND2.z + 12.2, hx: 0.8, hz: 0.4, yaw: 0, top: G + 0.6 });
	stoneLantern(b, 13.4, 13.55, 0.04, 0.9);
	// The basin: a hollowed stone with water in it, a bamboo spout, pebbles round it.
	turned(b, [5.6, 0.03, 13.5], [[0.32, 0], [0.4, 0.18], [0.38, 0.38], [0.28, 0.42], [0.25, 0.36], [0, 0.34]], 24, STONE);
	turned(b, [5.6, 0.4, 13.5], [[0.25, 0], [0, 0.001]], 20, 23);
	pole(b, [6.1, 0.03, 13.7], [6.1, 0.85, 13.7], 0.028, 0.026, 10, 25);
	pole(b, [6.13, 0.8, 13.7], [5.75, 0.68, 13.55], 0.02, 0.018, 10, 25);
	for (let k = 0; k < 9; k++) addSphere(b, [5.6 + Math.cos(k * 0.7) * 0.58, 0.06, 13.5 + Math.sin(k * 0.7) * 0.55], 0.13, 0.06, 0.11, STONE, 2);
	solidPost(5.6, 13.5, 0.5);
}

function walkway(b: MeshBuilder) {
	// The deck: a slender steel arch; handrails on posts; a light at every fourth post.
	const N = 40, side: Vec3 = [DIR[1], 0, -DIR[0]];
	const point = (t: number, off = 0, up = 0): Vec3 => [GATE[0] + DIR[0] * SPAN * t + side[0] * off - ISLAND2.x, deckY(t) + up - G, GATE[2] + DIR[1] * SPAN * t + side[2] * off - ISLAND2.z];
	const path = Array.from({ length: N + 1 }, (_, i) => point(i / N));
	b.beam(path, DECK_HALF, 0.07, IMAT.DECK, side);
	b.beam(path.map((p) => [p[0], p[1] - 0.35, p[2]] as Vec3), 0.18, 0.2, IMAT.METAL, side);
	for (const s of [-1, 1]) {
		const rail = Array.from({ length: N + 1 }, (_, i) => point(i / N, s * (DECK_HALF - 0.05), 1.05));
		b.tube(rail, rail.map(() => 0.03), 10, IMAT.METAL);
		b.tube(rail.map((p) => [p[0], p[1] - 0.5, p[2]] as Vec3), rail.map(() => 0.015), 6, IMAT.METAL);
		for (let i = 0; i <= N; i += 2) {
			const p = point(i / N, s * (DECK_HALF - 0.05));
			b.tube([p, [p[0], p[1] + 1.05, p[2]]], [0.022, 0.022], 8, IMAT.METAL);
			if (i % 8 === 4) {
				b.box([p[0], p[1] + 0.2, p[2]], 0.04, 0.05, 0.04, IMAT.LAMP);
				addLight({ pos: [p[0] + ISLAND2.x - side[0] * s * 0.3, p[1] + G + 0.3, p[2] + ISLAND2.z - side[2] * s * 0.3], color: [1.5, 1.7, 2.0], range: 4.2, always: 1 });
			}
		}
		// The rails as walls for the walker (three segments follow the arch well enough from above: it is straight).
		ISLAND2_SOLIDS.push({
			kind: 'box', x: (GATE[0] + LANDING[0]) / 2 + side[0] * s * DECK_HALF, z: (GATE[2] + LANDING[2]) / 2 + side[2] * s * DECK_HALF,
			hx: SPAN / 2 + 0.6, hz: 0.06, yaw: Math.atan2(-DIR[1], DIR[0])
		});
	}
	// Cables from two masts at the island's end, as on a small stayed bridge.
	for (const s of [-1, 1]) {
		const foot = point(1, s * (DECK_HALF + 0.25)), head: Vec3 = [foot[0], foot[1] + 7.5, foot[2]];
		b.tube([foot, head], [0.11, 0.07], 14, IMAT.METAL);
		for (const t of [0.35, 0.55, 0.75]) b.tube([head, point(t, s * (DECK_HALF - 0.05), 0.05)], [0.012, 0.012], 5, IMAT.METAL);
		ISLAND2_SOLIDS.push({ kind: 'circle', x: foot[0] + ISLAND2.x, z: foot[2] + ISLAND2.z, r: 0.2 });
	}
}

/**
 * The second island's part of the mesh by building: index ranges (`start` to `end`) with where each stands (island
 * coordinates, a radius), so the renderer can draw the near ones first and let the depth test spare the far ones.
 */
export const GROUPS: { start: number; end: number; u: number; v: number; r: number; near?: number }[] = [];
/** Where the mesh's part that casts the sun's shadow ends: the interiors come after it (index count). */
export const SHADOW_END = { indices: 0 };

export function buildIsland2(b: MeshBuilder) {
	b.transform = placement(ISLAND2.x, G, ISLAND2.z);
	const start0 = b.index.length, vertex0 = b.vertexCount;
	// The island itself (turf, rim, the rock hanging below) is made and drawn as the first island's is: island2-extra.ts.
	// Here, what is laid on it: the street between its kerbs, the pavements, the shop's lot, the houses' aprons.
	b.box([-1.05, 0.01, 6], 23.55, 0.03, 3.2, IMAT.GROUND, 1, 'y-');   // (u -24.6 .. 22.5: inside FOOTPRINT)
	for (const v of [1.85, 10.1]) rbox(b, [-1.05, 0.065, v], 23.55, 0.065, 0.95, IMAT.GROUND, 0.02);
	b.box([12, 0.01, -1.55], 8, 0.03, 2.45, IMAT.GROUND, 1, 'y-');
	b.box([12, 0.035, -8.4], 6.6, 0.045, 4.3, IMAT.CONCRETE, 1, 'y-');
	b.box([-10.2, 0.02, -8.5], 7.6, 0.04, 5, IMAT.CONCRETE, 1, 'y-');
	b.box([-14.2, 0.02, -1.3], 0.8, 0.04, 2.2, IMAT.GROUND, 1, 'y-');   // (the path to the house's door, from the apron's edge: not laid over it)
	b.box([9, 0.02, 15.6], 6.9, 0.04, 1.6, IMAT.GROUND, 1, 'y-');
	// Manholes in the street, a drain grating at the kerb.
	// Manhole covers: cast iron, flush with the road, with a raised pattern.
	for (const [u, v] of [[-12, 6.8], [7, 5.2]]) turned(b, [u, 0.022, v], [[0.4, 0], [0.4, 0.024], [0, 0.025]], 40, IMAT.IRONLID);
	// The playground's pad: a sand-coloured safety surface the equipment stands in.
	// (PARK: laid out inside the island's footprint, with turf all round it: see FOOTPRINT.)
	rbox(b, [PARK.u, 0.0, PARK.v], PARK.hu, 0.03, PARK.hv, IMAT.SAFETY, 0.02);
	for (const [du, dv, hu, hv] of [[0, -PARK.hv - 0.1, PARK.hu + 0.2, 0.1], [0, PARK.hv + 0.1, PARK.hu + 0.2, 0.1], [-PARK.hu - 0.1, 0, 0.1, PARK.hv], [PARK.hu + 0.1, 0, 0.1, PARK.hv]]) rbox(b, [PARK.u + du, 0.05, PARK.v + dv], hu, 0.07, hv, IMAT.TIMBER, 0.02);
	for (const u of [-18, -3, 15]) b.box([u, 0.045, 2.95], 0.3, 0.008, 0.12, IMAT.METAL);
	// Roots hanging from the rock under the park's trees and the lawn, as under the first island.
	for (let k = 0; k < 34; k++) {
		const a = k * 2.399, f = 0.25 + 0.62 * ((k * 0.618) % 1), r0 = f * (R - 1.5);
		const depth = 4 + 9 * Math.sqrt(Math.max(0, 1 - Math.pow(f, 1.7)));   // well inside the rock at this radius
		let p: Vec3 = [Math.cos(a) * r0, -depth, Math.sin(a) * r0];
		const len = 7 + 9 * ((k * 0.37) % 1), rad = 0.07 + 0.2 * ((k * 0.77) % 1);
		const path: Vec3[] = [], radii: number[] = [];
		for (let i = 0; i <= 10; i++) {
			path.push(p);
			radii.push(rad * Math.pow(1 - i / 10.6, 1.2));
			p = [p[0] + Math.sin(k * 1.3 + i * 0.9) * 0.35, p[1] - (len + depth * 0.8) / 10, p[2] + Math.cos(k * 2.1 + i * 0.7) * 0.35];
		}
		b.tube(path, radii, 8, 10 /* MAT.ROOT */, { uAround: 2 });
	}
	GROUPS.length = 0;
	GROUPS.push({ start: start0, end: b.index.length, u: 0, v: 0, r: R });
	checkFootprint('ground and paving', b, vertex0);
	const group = (build: (b: MeshBuilder) => void, u: number, v: number, r: number) => {
		const start = b.index.length, firstVertex = b.vertexCount;
		build(b);
		if (build !== walkway) checkFootprint(build.name, b, firstVertex);
		GROUPS.push({ start, end: b.index.length, u, v, r });
	};
	group(konbini, 12, -8, 8);
	group(house, -10, -8, 9);
	group(park, -8, 19, 11);
	group(street, 0, 6, 25);
	group(apartmentShell, 9, 18.4, 8);
	group(walkway, -30, 0, 30);
	group(gardens, -4, -10, 14);
	group(blockGarden, 9.5, 13, 7);
	const tail = b.index.length;
	// A gate post each side where the footbridge leaves the first island, lit.
	for (const s of [-1, 1]) {
		const p: Vec3 = [GATE[0] - ISLAND2.x + DIR[1] * s * 1.0, GATE[1] - G, GATE[2] - ISLAND2.z - DIR[0] * s * 1.0];
		b.tube([p, [p[0], p[1] + 2.4, p[2]]], [0.07, 0.06], 12, IMAT.METAL);
		b.box([p[0], p[1] + 2.45, p[2]], 0.1, 0.07, 0.1, IMAT.LAMP);
		addLight({ pos: [p[0] + ISLAND2.x, p[1] + G + 2.2, p[2] + ISLAND2.z], color: [2.6, 2.6, 2.4], range: 7 });
	}
	GROUPS.push({ start: tail, end: b.index.length, u: -60, v: 18, r: 4 });
	// The flats' and the lobby's insides: drawn only from near the block, and left out of the sun's shadow map.
	SHADOW_END.indices = b.index.length;
	const inside = b.index.length, insideVertex = b.vertexCount;
	interiors(b);
	checkFootprint('interiors', b, insideVertex);
	const home = b.index.length;
	homeInterior(b);
	const shop = b.index.length;
	shopInterior(b);
	checkFootprint('the house and the shop', b, insideVertex);
	// The trees on this island: their trunks a crown's width inside the footprint.
	for (const [x, z, scale] of SAPLINGS) {
		const u = x - ISLAND2.x, v = z - ISLAND2.z;
		if (Math.hypot(u, v) < 45 && FOOTPRINT.inside(u, v) < 14 * scale) footprintErrors.push(`a tree at u ${u.toFixed(1)}, v ${v.toFixed(1)}: its crown reaches over the footprint`);
	}
	if (footprintErrors.length) {
		const message = `[horai] The second island's footprint (rim less ${FOOTPRINT.margin} m) is crossed by:\n  ${footprintErrors.join('\n  ')}`;
		footprintErrors.length = 0;
		if (import.meta.env.DEV) throw new Error(message);
		console.error(message);
	}
	GROUPS.push({ start: inside, end: home, u: 9, v: 18.4, r: 7, near: 26 });
	GROUPS.push({ start: home, end: shop, u: -10, v: -8, r: 9, near: 30 });
	GROUPS.push({ start: shop, end: b.index.length, u: 12, v: -8, r: 8, near: 30 });
}

/** One leaf of the konbini's door, in its own frame: the steel frame here, the pane apart (island2-extra.ts slides both). */
export function buildDoorLeaf(b: MeshBuilder) {
	for (const y of [0.03, 2.05]) b.box([0, y, 0], SHOP.doorHalf / 2, 0.025, 0.02, IMAT.METAL);
	for (const u of [-SHOP.doorHalf / 2 + 0.02, SHOP.doorHalf / 2 - 0.02]) b.box([u, 1.04, 0], 0.02, 1.02, 0.02, IMAT.METAL);
}
export function buildDoorGlass(b: MeshBuilder) {
	b.box([0, 1.04, 0], SHOP.doorHalf / 2 - 0.03, 1.0, 0.006, IMAT.GLASS);
}
