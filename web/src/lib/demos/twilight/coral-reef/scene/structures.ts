// What people left on the seabed, and what the sea has made of it: a wooden ship broken in two with the dive passing
// through the break, the columns and arches of a drowned temple, a torii, a pier's pilings standing up to the surface,
// and the small things: anchors, amphorae, a cannon, a diver's helmet, a car, reef balls. All of it built here from
// boxes, rods and turned shapes; reef.frag grows the crust over it, and corals.ts plants colonies on it.

import { add, cross, normalize, scale, type Vec3 } from '../math';
import { rng } from './noise';
import { MeshBuilder, type Mesh } from './mesh';
import { height, normalAt, reef } from './terrain';
import { eyeAt } from './camera';
import { obstacles } from './obstacles';
import { archField, archSpine, ledgeField, surfaceNet, type Spine } from './rock';

/** Materials of reef.frag: what the thing was made of, under the growth. */
export const WOOD = 13, STONE = 14, METAL = 15, REEF_ROCK = 18;

/**
 * A point on something built or on rock where a colony may settle, and the way it grows. `kinds` (names of corals.ts's
 * species) are what may settle there, if not the usual settlers; `size` scales the species' smallest size.
 */
export interface Foothold {
	at: Vec3;
	up: Vec3;
	kinds?: string[];
	size?: [number, number];
}

/** A mesh with its instances (16 floats each, as corals.ts lays them out), for plantReef to add to the reef. */
export interface Extra {
	material: number;
	twoSided: boolean;
	/** It moves (jellyfish, rays): its shadow is drawn every frame, and `animate` places it. */
	moves?: boolean;
	fine: Mesh;
	coarse: Mesh;
	instances: number[];
	animate?: (time: number, instances: Float32Array, spheres: Float32Array) => void;
}

type Quaternion = [number, number, number, number];
const TAU = Math.PI * 2;

/** Turn about +Y by `yaw`, then lean: `pitch` about the turned X axis, `roll` about the turned Z axis. */
export function attitude(yaw: number, pitch = 0, roll = 0): Quaternion {
	const mul = (a: Quaternion, b: Quaternion): Quaternion => [
		a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
		a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
		a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
		a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]
	];
	const about = (axis: number, angle: number): Quaternion => {
		const q: Quaternion = [0, 0, 0, Math.cos(angle / 2)];
		q[axis] = Math.sin(angle / 2);
		return q;
	};
	return mul(mul(about(1, yaw), about(0, pitch)), about(2, roll));
}

const turn = (q: Quaternion, v: Vec3): Vec3 => {
	const u: Vec3 = [q[0], q[1], q[2]];
	const t = add(cross(u, v), scale(v, q[3]));
	return add(v, scale(cross(u, t), 2));
};

/** Boxes, rods and turned shapes, into one mesh. */
class Shape {
	readonly b = new MeshBuilder();

	/** A box: its centre and its three half-extent vectors. */
	box(c: Vec3, ax: Vec3, ay: Vec3, az: Vec3, shade = 1): void {
		const axes = [ax, ay, az];
		for (let k = 0; k < 3; k++)
			for (const sign of [-1, 1]) {
				const n = scale(axes[k], sign), u = axes[(k + 1) % 3], v = axes[(k + 2) % 3];
				const normal = normalize(n), first = this.b.count;
				// params (u, v): metres along the box's first axis (a plank's length: its grain) and across it; an end
				// face, which shows the end grain, is marked by u = -100.
				const lu = Math.hypot(u[0], u[1], u[2]), lv = Math.hypot(v[0], v[1], v[2]);
				for (const [su, sv] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
					const p = add(add(c, n), add(scale(u, su), scale(v, sv)));
					const [along, across] = k === 0 ? [-100, sv * lv] : k === 1 ? [sv * lv, su * lu] : [su * lu, sv * lv];
					this.b.vertex(p, normal, along, across, 0, shade);
				}
				if (sign > 0) this.b.quad(first, first + 1, first + 2, first + 3);
				else this.b.quad(first, first + 3, first + 2, first + 1);
			}
	}

	/** An upright box standing on y = `foot`. */
	block(x: number, foot: number, z: number, w: number, h: number, d: number, yaw = 0): void {
		const c = Math.cos(yaw), s = Math.sin(yaw);
		this.box([x, foot + h / 2, z], [c * w / 2, 0, -s * w / 2], [0, h / 2, 0], [s * d / 2, 0, c * d / 2]);
	}

	/** A beam from a to b, `wide` across and `thick` the other way. */
	beam(a: Vec3, b: Vec3, wide: number, thick: number, shade = 1): void {
		const along: Vec3 = [(b[0] - a[0]) / 2, (b[1] - a[1]) / 2, (b[2] - a[2]) / 2];
		const dir = normalize(along);
		const side = normalize(cross(dir, Math.abs(dir[1]) < 0.95 ? [0, 1, 0] : [1, 0, 0]));
		const up = cross(side, dir);
		this.box([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2], along, scale(up, thick / 2), scale(side, wide / 2), shade);
	}

	/** A round rod along a path. */
	rod(path: Vec3[], radius: number | ((t: number) => number), sides = 8, cap = true): void {
		this.b.tube(path, { sides, radius: typeof radius === 'number' ? () => radius : radius, v: [0, 1], cap });
	}

	/** A shape turned on a lathe about a vertical axis through `origin`: profile(t, angle) gives (radius, y). */
	turned(origin: Vec3, rings: number, segments: number, profile: (t: number, a: number) => [number, number]): void {
		const b = this.b, first = b.count, firstIndex = b.indices.length;
		for (let j = 0; j <= rings; j++)
			for (let i = 0; i <= segments; i++) {
				const a = (i / segments) * TAU;
				const [radius, y] = profile(j / rings, a);
				b.vertex([origin[0] + Math.cos(a) * radius, origin[1] + y, origin[2] + Math.sin(a) * radius], [0, 1, 0], i / segments, j / rings, 0, 1);
			}
		for (let j = 0; j < rings; j++)
			for (let i = 0; i < segments; i++) {
				const p = first + j * (segments + 1) + i;
				b.quad(p, p + segments + 1, p + segments + 2, p + 1);
			}
		b.smoothNormals(first, firstIndex);
		for (let j = 0; j <= rings; j++) {
			const p = (first + j * (segments + 1)) * 10 + 3, q = (first + j * (segments + 1) + segments) * 10 + 3;
			for (let c = 0; c < 3; c++) b.data[p + c] = b.data[q + c] = (b.data[p + c] + b.data[q + c]) / 2;
		}
	}

	build(): Mesh {
		return this.b.build();
	}
}

// -- the things -----------------------------------------------------------------------------------------------------------

/**
 * One half of a wooden ship, from the break (x = 0) to the stem or stern (x = length): ribs, what is left of the
 * planking, the keel, deck beams; and for the forward half a mast leaning up through the water.
 */
function hull(r: () => number, length: number, mast: boolean): Mesh {
	const s = new Shape();
	const beamAt = (x: number): number => 2.2 * Math.pow(Math.max(0, 1 - Math.pow(x / length, 2.6)), 0.55) + 0.12;
	const depth = 2.7;
	// A rib's line at station x: from the keel up one side, fuller toward the turn of the bilge.
	const ribPoint = (x: number, side: number, t: number): Vec3 => {
		const half = beamAt(x);
		return [x, depth * Math.pow(t, 1.7) + 0.25 * (x / length) ** 2 * t, side * half * Math.pow(Math.sin(t * Math.PI / 2), 0.75)];
	};
	const stations = Math.floor(length / 0.75);
	const strakes = 7;
	for (let i = 0; i <= stations; i++) {
		const x = 0.25 + (i / stations) * (length - 0.4);
		for (const side of [-1, 1]) {
			// Ribs: most stand to the gunwale, some have rotted to stumps.
			const stands = r() < 0.8 ? strakes : 2 + Math.floor(r() * 4);
			for (let k = 0; k < stands; k++) s.beam(ribPoint(x, side, k / strakes), ribPoint(x, side, (k + 1) / strakes), 0.16, 0.2);
			// Planks to the next rib: the lower strakes mostly hold, the upper ones are mostly gone; holes let the light in.
			if (i === stations) continue;
			const next = 0.25 + ((i + 1) / stations) * (length - 0.4);
			for (let k = 0; k < strakes; k++) {
				const gone = 0.03 + 0.42 * Math.pow(k / strakes, 2.2) + (side < 0 ? 0.08 : 0);
				if (r() < gone) continue;
				const a = ribPoint(x, side, (k + 0.5) / strakes), c = ribPoint(next, side, (k + 0.5) / strakes);
				const up = ribPoint(x, side, (k + 1) / strakes), low = ribPoint(x, side, k / strakes);
				const wide = Math.hypot(up[1] - low[1], up[2] - low[2]) * 0.94;
				const out: Vec3 = [a[0] * 1.0, a[1], a[2] + side * 0.11], out2: Vec3 = [c[0], c[1], c[2] + side * 0.11];
				// A plank: thin, as wide as the strake, lying along the hull's skin.
				const along: Vec3 = scale([out2[0] - out[0], out2[1] - out[1], out2[2] - out[2]], 0.5);
				const across: Vec3 = scale(normalize([0, up[1] - low[1], up[2] - low[2]]), wide / 2);
				const thick: Vec3 = scale(normalize(cross(along, across)), 0.03);
				s.box([(out[0] + out2[0]) / 2, (out[1] + out2[1]) / 2, (out[2] + out2[2]) / 2], along, across, thick, 0.75);
			}
		}
		// A deck beam across, here and there.
		if (i % 3 === 1 && r() < 0.7) {
			const a = ribPoint(x, -1, 1), c = ribPoint(x, 1, 1);
			s.beam(a, c, 0.2, 0.18);
		}
	}
	// Keel, and the post that ends it.
	s.beam([0.1, -0.12, 0], [length - 0.3, -0.12, 0], 0.3, 0.34);
	s.beam([length - 0.45, -0.2, 0], [length + 0.25, depth + 0.9, 0], 0.26, 0.3);
	if (mast) {
		// The mast still stands, leaning; its yard hangs askew, and the crow's nest is a ring of slats.
		const foot: Vec3 = [length * 0.42, 0, 0], top: Vec3 = [length * 0.42 + 1.6, 8.6, 0.9];
		s.rod([foot, top], (t) => 0.22 - 0.09 * t, 10);
		const at = (t: number): Vec3 => [foot[0] + (top[0] - foot[0]) * t, foot[1] + (top[1] - foot[1]) * t, foot[2] + (top[2] - foot[2]) * t];
		s.rod([add(at(0.72), [0.3, -0.5, -2.6]), add(at(0.72), [0.1, 0.5, 2.4])], (t) => 0.09 - 0.03 * Math.abs(t - 0.5), 8);
		for (let k = 0; k < 10; k++) {
			const a = (k / 10) * TAU, c = at(0.86);
			s.beam([c[0] + Math.cos(a) * 0.5, c[1] - 0.25, c[2] + Math.sin(a) * 0.5], [c[0] + Math.cos(a) * 0.62, c[1] + 0.3, c[2] + Math.sin(a) * 0.62], 0.16, 0.04);
		}
		// What is left of the rigging: shrouds from the masthead down to the rail on either side, and a stay to the bow.
		for (const side of [-1, 1]) for (const dx of [-1.1, 0, 1.1]) s.rod([at(0.8), [length * 0.42 + dx, depth, side * beamAt(length * 0.42 + dx)]], 0.018, 4, false);
		s.rod([at(0.84), [length + 2.6, depth + 1.55, 0.13]], 0.018, 4, false);
		// The bowsprit.
		s.rod([[length - 0.2, depth + 0.6, 0], [length + 3.0, depth + 1.7, 0.15]], (t) => 0.13 - 0.05 * t, 8);
	} else {
		// The stern: a broken mast's stump, and the rudder.
		s.rod([[length * 0.4, 0, 0], [length * 0.4 - 0.3, 2.4, 0.2]], (t) => 0.2 - 0.02 * t, 10);
		s.box([length + 0.25, 0.9, 0], [0.5, 0, 0], [0, 1.1, 0], [0, 0, 0.05]);
	}
	return s.build();
}

/** A column of a temple: a fluted shaft on a base, under a capital; `tall` metres of it still stand. */
function column(tall: number, whole: boolean, r: () => number): Mesh {
	const s = new Shape();
	const seed = r() * 9;
	s.block(0, -0.1, 0, 1.25, 0.32, 1.25);
	s.turned([0, 0.2, 0], 3, 20, (t) => [0.62 - 0.06 * t, 0.22 * t]);
	s.turned([0, 0.42, 0], 12, 24, (t, a) => {
		// Flutes: twenty shallow grooves; the shaft tapers a little upward, and a broken one ends in a jagged edge.
		const flute = 1 - 0.035 * Math.pow(Math.abs(Math.sin(a * 10)), 0.7);
		const jag = whole ? 0 : t > 0.999 ? 0.35 * Math.sin(a * 3 + seed) + 0.2 * Math.sin(a * 7 + seed * 2) : 0;
		return [0.5 * (1 - 0.1 * t) * flute, tall * t + jag * t];
	});
	if (whole) {
		s.turned([0, 0.42 + tall, 0], 3, 20, (t) => [0.46 + 0.22 * t * t, 0.3 * t]);
		s.block(0, 0.72 + tall, 0, 1.3, 0.24, 1.3);
	}
	return s.build();
}

/** An arch of cut stone: two piers and a ring of wedge-shaped stones, wide and high enough to swim under. */
function arch(): Mesh {
	const s = new Shape();
	const span = 1.9, pier = 3.0;
	for (const side of [-1, 1]) {
		s.block(side * (span + 0.45), -0.2, 0, 0.95, pier + 0.2, 1.1);
		s.block(side * (span + 0.45), pier, 0, 1.15, 0.22, 1.3);
	}
	const stones = 11;
	for (let k = 0; k < stones; k++) {
		const a = Math.PI * (k + 0.5) / stones, c = Math.cos(a), sn = Math.sin(a), radius = span + 0.45;
		const out: Vec3 = [c, sn, 0];
		s.box([radius * c, pier + 0.22 + radius * sn, 0], scale(out, 0.42), scale([-sn, c, 0], Math.PI * radius / stones / 2 * 0.97), [0, 0, k === 5 ? 0.62 : 0.52]);
	}
	// What is left of the wall it carried.
	s.block(-1.2, pier + 0.22 + span + 0.75, 0, 2.6, 0.5, 0.9);
	s.block(1.5, pier + 0.22 + span + 0.7, 0, 1.4, 0.4, 0.9, 0.06);
	return s.build();
}

/** A flight of steps up to a paved floor. */
function stairs(): Mesh {
	const s = new Shape();
	for (let k = 0; k < 8; k++) s.block(0, -0.2, k * 0.42, 3.6 - k * 0.02, 0.2 + (k + 1) * 0.24, 0.46, (k % 3 - 1) * 0.012);
	for (let i = -2; i <= 2; i++)
		for (let j = 0; j < 4; j++) s.block(i * 1.22, 1.72, 3.9 + j * 1.22, 1.16, 0.22, 1.16, ((i * 7 + j * 3) % 5 - 2) * 0.012);
	return s.build();
}

/** The head of a colossal statue, fallen: brow, nose, eye sockets, lips, a band across the forehead. */
function statueHead(): Mesh {
	const s = new Shape();
	const bump = (x: number, at: number, wide: number): number => Math.exp(-((x - at) * (x - at)) / (wide * wide));
	s.turned([0, 0, 0], 40, 56, (t, angle) => {
		const y = t * 2.5;
		const a = angle > Math.PI ? angle - TAU : angle;             // 0: the face
		// The skull: neck, jaw, cheekbones, the dome of the head.
		let radius = 0.5 + 0.42 * bump(y, 1.25, 0.85) + 0.1 * bump(y, 0.75, 0.3) - 0.5 * Math.pow(Math.max(0, (y - 1.7) / 0.8), 2.2);
		const face = Math.exp(-(a * a) / 1.1);
		radius -= 0.07 * face * bump(y, 1.2, 0.6);                                           // the face is flatter than the back
		radius += 0.26 * bump(a, 0, 0.13) * bump(y, 1.12, 0.3);                               // nose
		radius += 0.07 * bump(a, 0, 0.16) * bump(y, 0.9, 0.08);                               // its tip
		radius += 0.06 * bump(Math.abs(a), 0.36, 0.3) * bump(y, 1.52, 0.09);                  // brow
		radius -= 0.09 * bump(Math.abs(a), 0.36, 0.17) * bump(y, 1.36, 0.09);                 // eye sockets
		radius += 0.035 * bump(Math.abs(a), 0.36, 0.1) * bump(y, 1.36, 0.045);                // lids
		radius += 0.06 * bump(a, 0, 0.3) * (bump(y, 0.7, 0.045) + bump(y, 0.6, 0.05)) - 0.03 * bump(a, 0, 0.3) * bump(y, 0.65, 0.02);   // lips
		radius += 0.08 * bump(a, 0, 0.5) * bump(y, 0.4, 0.14);                                // chin
		radius += 0.05 * (bump(y, 1.78, 0.07));                                               // the band of a diadem
		radius += 0.12 * bump(Math.abs(a), 1.5, 0.18) * bump(y, 1.2, 0.22);                   // ears
		return [Math.max(0.001, radius), y];
	});
	return s.build();
}

/** A torii: two posts, a tie beam, and the long upturned lintel over them. */
function torii(): Mesh {
	const s = new Shape();
	for (const side of [-1, 1]) {
		s.rod([[side * 1.9, -0.6, 0], [side * 1.78, 4.4, 0]], (t) => 0.24 - 0.03 * t, 12, false);
		s.block(side * 1.9, -0.3, 0, 0.75, 0.4, 0.75);
	}
	s.box([0, 3.3, 0], [2.35, 0, 0], [0, 0.14, 0], [0, 0, 0.13]);
	s.box([0, 3.75, 0], [0.12, 0, 0], [0, 0.32, 0], [0, 0, 0.08]);
	for (const side of [-1, 1]) {
		// The lintel rises toward its ends.
		s.box([side * 1.45, 4.5 + 0.06, 0], [1.5, side * 0.13, 0], [-side * 0.02, 0.17, 0], [0, 0, 0.2]);
		s.box([side * 1.5, 4.8 + 0.07, 0], [1.62, side * 0.15, 0], [-side * 0.012, 0.1, 0], [0, 0, 0.27]);
	}
	return s.build();
}

/** A stone lantern: foot, post, the light box with its windows, a wide cap, a jewel. */
function lantern(): Mesh {
	const s = new Shape();
	s.turned([0, -0.1, 0], 26, 6 * 4, (t, a) => {
		const y = t * 2.3;
		const six = 1 + 0.07 * Math.cos(a * 6);
		const stops: [number, number][] = [[0, 0.5], [0.22, 0.46], [0.3, 0.17], [1.0, 0.15], [1.08, 0.36], [1.22, 0.34], [1.3, 0.26], [1.62, 0.26], [1.68, 0.62], [1.78, 0.5], [1.98, 0.12], [2.12, 0.1], [2.2, 0.14], [2.3, 0.01]];
		let k = 0;
		while (k < stops.length - 2 && y > stops[k + 1][0]) k++;
		const f = Math.min(1, Math.max(0, (y - stops[k][0]) / (stops[k + 1][0] - stops[k][0])));
		return [(stops[k][1] + (stops[k + 1][1] - stops[k][1]) * f) * six, y];
	});
	return s.build();
}

/** An amphora. */
function amphora(): Mesh {
	const s = new Shape();
	s.turned([0, 0, 0], 22, 18, (t) => {
		const y = t * 1.0;
		const belly = 0.05 + 0.2 * Math.pow(Math.sin(Math.PI * Math.min(1, y / 0.72)), 0.8) * (1 - 0.25 * (y / 0.72));
		return [y < 0.72 ? belly : y < 0.93 ? 0.06 : 0.06 + 0.5 * (y - 0.93), y];
	});
	for (const side of [-1, 1]) s.rod([[side * 0.07, 0.9, 0], [side * 0.2, 0.84, 0], [side * 0.2, 0.68, 0], [side * 0.15, 0.6, 0]], 0.018, 5, false);
	return s.build();
}

/** A ship's gun, on what is left of its carriage. */
function cannon(): Mesh {
	const s = new Shape();
	const path: Vec3[] = [];
	for (let i = 0; i <= 14; i++) path.push([-1.1 + i * 0.16, 0.42, 0]);
	s.rod(path, (t) => 0.19 - 0.07 * t + 0.03 * (Math.abs(t - 0.02) < 0.03 || Math.abs(t - 0.45) < 0.02 || t > 0.96 ? 1 : 0), 14);
	s.rod([[-0.25, 0.42, -0.3], [-0.25, 0.42, 0.3]], 0.06, 8);
	s.box([-0.4, 0.14, 0], [0.7, 0, 0], [0, 0.12, 0], [0, 0, 0.34]);
	for (const [x, z] of [[-0.85, -0.38], [-0.85, 0.38], [0.05, -0.38], [0.05, 0.38]]) s.rod([[x, 0.14, z - 0.05], [x, 0.14, z + 0.05]], 0.17, 10);
	return s.build();
}

/** An anchor with its stock, and a run of chain. */
function anchor(r: () => number): Mesh {
	const s = new Shape();
	s.beam([0, 0, 0], [0, 2.3, 0], 0.11, 0.11);
	s.beam([-0.8, 2.05, 0], [0.8, 2.05, 0], 0.09, 0.09);
	s.turned([0, 2.3, 0], 6, 10, (t) => [0.05 + 0.13 * Math.sin(Math.PI * t), 0.3 * t]);
	for (const side of [-1, 1]) {
		const arm: Vec3[] = [];
		for (let i = 0; i <= 6; i++) { const a = (i / 6) * 1.25; arm.push([0, 0.9 - 0.9 * Math.cos(a), side * 0.95 * Math.sin(a)]); }
		for (let i = 0; i < 6; i++) s.beam(arm[i], arm[i + 1], 0.12, 0.12);
		s.box([0, arm[6][1] - 0.05, arm[6][2] - side * 0.04], [0.02, 0, 0], [0, 0.22, side * 0.12], [0.0, -0.1, side * 0.16]);
	}
	// Chain: links alternately on edge and flat, wandering off across the sand.
	let p: Vec3 = [0, 2.5, 0], heading = r() * TAU;
	for (let k = 0; k < 34; k++) {
		const fall = Math.min(1, k / 8);
		heading += (r() - 0.5) * 0.5;
		const q: Vec3 = [p[0] + Math.cos(heading) * 0.16 * fall, Math.max(0.03 + 2.5 * Math.exp(-k * 0.5), p[1] - 0.3 * (1 - fall) - 0.02), p[2] + Math.sin(heading) * 0.16 * fall + 0.16 * (1 - fall)];
		s.beam(p, q, k % 2 ? 0.1 : 0.04, k % 2 ? 0.04 : 0.1);
		p = q;
	}
	return s.build();
}

/** A crate, staved in on one corner. */
function crate(): Mesh {
	const s = new Shape();
	s.block(0, 0, 0, 0.8, 0.7, 0.8);
	for (const side of [-1, 1]) {
		s.block(side * 0.4, 0.02, 0, 0.05, 0.72, 0.86);
		s.block(0, 0.02, side * 0.4, 0.86, 0.72, 0.05);
	}
	s.box([0.1, 0.74, 0.05], [0.42, 0, 0.1], [0, 0.025, 0], [-0.1, 0, 0.42]);
	return s.build();
}

/** A barrel. */
function barrel(): Mesh {
	const s = new Shape();
	s.turned([0, 0, 0], 12, 16, (t) => {
		const hoop = Math.abs(t - 0.14) < 0.03 || Math.abs(t - 0.86) < 0.03 || Math.abs(t - 0.5) < 0.025 ? 0.012 : 0;
		return [t < 0.001 || t > 0.999 ? 0.01 : 0.3 + 0.07 * Math.sin(Math.PI * t) + hoop, 0.95 * t];
	});
	return s.build();
}

/** A copper diving helmet: a globe with three round windows and a collar. */
function helmet(): Mesh {
	const s = new Shape();
	s.turned([0, 0.2, 0], 16, 20, (t) => [0.27 * Math.sin(Math.PI * (0.06 + 0.94 * t)), 0.27 - 0.27 * Math.cos(Math.PI * (0.06 + 0.94 * t))]);
	s.turned([0, 0, 0], 5, 20, (t) => [0.36 - 0.12 * t, 0.22 * t]);
	for (const [a, up] of [[0, 0.02], [1.35, 0], [-1.35, 0], [0, 0.24]] as const) {
		const dir: Vec3 = normalize([Math.cos(a), up * 4, Math.sin(a)]);
		const c: Vec3 = [dir[0] * 0.25, 0.47 + dir[1] * 0.25, dir[2] * 0.25];
		s.rod([c, add(c, scale(dir, 0.07))], (t) => (up > 0.1 ? 0.07 : 0.1) * (t > 0.95 ? 0.75 : 1), 12);
	}
	return s.build();
}

/** A pier: two rows of piles standing from the seabed to the surface, with what is left of the bracing. */
function pier(tall: number, r: () => number): Mesh {
	const s = new Shape();
	for (let i = 0; i < 6; i++)
		for (const side of [-1, 1]) {
			const broken = r() < 0.25 ? 0.35 + 0.4 * r() : 1;
			const x = i * 2.6 + (r() - 0.5) * 0.2, lean = (r() - 0.5) * 0.25;
			s.rod([[x, -0.4, side * 1.3], [x + lean * 0.4, tall * broken * 0.5, side * 1.3 + lean * 0.3], [x + lean, tall * broken, side * 1.3 + lean]], (t) => 0.17 - 0.03 * t, 10);
			if (broken === 1 && i < 5 && r() < 0.75) s.beam([x, tall - 0.5, side * 1.3], [x + 2.6, tall - 0.5, side * 1.3], 0.16, 0.2);
			if (broken === 1 && side < 0 && r() < 0.8) {
				s.beam([x, tall - 0.3, -1.3], [x, tall - 0.3, 1.3], 0.18, 0.2);
				s.beam([x, tall * 0.55, -1.3], [x, tall - 0.6, 1.3], 0.1, 0.12);
			}
		}
	return s.build();
}

/** A mooring: a concrete block, and its rope still rising to a float at the surface. */
function mooring(tall: number, r: () => number): Mesh {
	const s = new Shape();
	s.block(0, -0.15, 0, 1.1, 0.8, 1.1, 0.2);
	s.rod([[-0.12, 0.65, 0], [-0.12, 0.85, 0], [0.12, 0.85, 0], [0.12, 0.65, 0]], 0.03, 6, false);
	const rope: Vec3[] = [], drift = r() * TAU;
	for (let i = 0; i <= 14; i++) {
		const t = i / 14;
		rope.push([Math.cos(drift) * 1.4 * t * t + 0.12 * Math.sin(t * 9), 0.85 + (tall - 1.1) * t, Math.sin(drift) * 1.4 * t * t + 0.12 * Math.cos(t * 7)]);
	}
	s.rod(rope, 0.028, 5, false);
	const top = rope[14];
	s.turned([top[0], top[1], top[2]], 10, 14, (t) => [0.24 * Math.sin(Math.PI * t), 0.42 * t]);
	return s.build();
}

/** A rowing boat, on its side. */
function boat(): Mesh {
	const s = new Shape();
	const long = 4.2;
	const skin = (x: number, t: number, side: number): Vec3 => {
		const half = 0.78 * Math.pow(Math.max(0, 1 - Math.pow(Math.abs(x) / (long / 2), 2.4)), 0.6) + 0.03;
		return [x, 0.62 * Math.pow(t, 1.6), side * half * Math.pow(Math.sin(t * Math.PI / 2), 0.7)];
	};
	const stations = 12;
	for (let i = 0; i < stations; i++) {
		const x0 = -long / 2 + (i / stations) * long, x1 = -long / 2 + ((i + 1) / stations) * long;
		for (const side of [-1, 1])
			for (let k = 0; k < 5; k++) {
				if (side > 0 && k > 2 && i > 3 && i < 8) continue;              // the stove-in side
				const a = skin(x0, (k + 0.5) / 5, side), c = skin(x1, (k + 0.5) / 5, side);
				const up = skin(x0, (k + 1) / 5, side), low = skin(x0, k / 5, side);
				const along: Vec3 = scale([c[0] - a[0], c[1] - a[1], c[2] - a[2]], 0.5);
				const across: Vec3 = scale(normalize([0, up[1] - low[1], up[2] - low[2]]), Math.hypot(up[1] - low[1], up[2] - low[2]) / 2);
				s.box([(a[0] + c[0]) / 2, (a[1] + c[1]) / 2, (a[2] + c[2]) / 2], along, across, scale(normalize(cross(along, across)), 0.018));
			}
		if (i % 4 === 2) s.beam(skin(x0, 0.75, -1), skin(x0, 0.75, 1), 0.24, 0.035);
	}
	s.beam([-long / 2, -0.03, 0], [long / 2, -0.03, 0], 0.08, 0.1);
	return s.build();
}

/** A reef ball: a hollow concrete dome full of holes, sunk to give a reef something to start on. */
function reefBall(): Mesh {
	const s = new Shape();
	s.turned([0, -0.05, 0], 14, 24, (t) => [0.75 * Math.sin(0.25 + 1.3 * (1 - t)), 0.95 * Math.cos(0.25 + 1.3 * (1 - t)) - 0.2]);
	// The holes: short dark sleeves through the wall.
	for (let k = 0; k < 9; k++) {
		const a = (k / 9) * TAU + (k % 2) * 0.3, up = 0.25 + 0.3 * (k % 3);
		const dir: Vec3 = normalize([Math.cos(a), up, Math.sin(a)]);
		const c: Vec3 = [dir[0] * 0.66, dir[1] * 0.72 + 0.02, dir[2] * 0.66];
		s.b.tube([add(c, scale(dir, 0.06)), add(c, scale(dir, -0.2))], { sides: 10, radius: () => 0.13 - 0.02 * (k % 3), v: [0.5, 0.5], occlusion: [0.5, 0.03], cap: true });
	}
	s.b.tube([[0, 0.72, 0], [0, 0.5, 0]], { sides: 12, radius: () => 0.22, v: [0.5, 0.5], occlusion: [0.5, 0.03], cap: true });
	return s.build();
}

/** A car, driven off a pier long ago: body, cabin, wheels down to their rims. */
function car(): Mesh {
	const s = new Shape();
	s.block(0, 0.28, 0, 4.1, 0.62, 1.6);
	s.box([-0.2, 1.2, 0], [1.05, 0, 0], [0.12, 0.3, 0], [0, 0, 0.72]);
	s.box([-1.35, 1.12, 0], [0.22, 0.26, 0], [0, 0.03, 0], [0, 0, 0.7]);
	s.box([0.95, 1.12, 0], [0.2, -0.26, 0], [0, 0.03, 0], [0, 0, 0.7]);
	for (const x of [-1.3, 1.3]) for (const side of [-1, 1]) s.rod([[x, 0.3, side * 0.62], [x, 0.3, side * 0.86]], 0.33, 14);
	s.block(2.06, 0.34, 0, 0.14, 0.2, 1.7);
	s.block(-2.06, 0.34, 0, 0.14, 0.2, 1.7);
	return s.build();
}

/** Places worth a look, for the camera's dev views (?reef-look=wreck ...): where, and from where. */
export const landmarks: Record<string, { from: Vec3; at: Vec3 }> = {};

// -- where they lie -------------------------------------------------------------------------------------------------------

/** Where the dive passes at about time t, on open sand: the point, the way it is going, and the way across. */
function passage(t: number): { x: number; z: number; ground: number; ahead: [number, number]; across: [number, number] } {
	let best = t, lowest = 9;
	for (let s = t - 6; s <= t + 6; s += 0.5) {
		const [x, , z] = eyeAt(s);
		const m = reef(x, z)[0] + Math.abs(s - t) * 0.004;
		if (m < lowest) { lowest = m; best = s; }
	}
	const [x, , z] = eyeAt(best), [x1, , z1] = eyeAt(best + 0.6);
	const l = Math.hypot(x1 - x, z1 - z) || 1;
	const ahead: [number, number] = [(x1 - x) / l, (z1 - z) / l];
	return { x, z, ground: height(x, z), ahead, across: [-ahead[1], ahead[0]] };
}

/** How near (x, z) is to the dive's line: nothing solid may stand in the diver's way. */
const DIVE: [number, number][] = [];
function fromDive(x: number, z: number): number {
	if (!DIVE.length) for (let t = 0; t < 150; t += 0.4) { const e = eyeAt(t); DIVE.push([e[0], e[2]]); }
	let nearest = 1e9;
	for (const [px, pz] of DIVE) nearest = Math.min(nearest, Math.hypot(px - x, pz - z));
	return nearest;
}

/** The yaw that turns a mesh's +X to the direction (dx, dz). */
const facing = (dx: number, dz: number): number => Math.atan2(-dz, dx);

/**
 * Builds everything and decides where it lies. Also returns points on the structures where coral may settle
 * (position and the surface's up there), and fills in the obstacles the free camera respects.
 */
export function buildStructures(seed: number): { extras: Extra[]; footholds: Foothold[]; keepClear: { x: number; z: number; radius: number }[] } {
	const r = rng(seed);
	const extras: Extra[] = [];
	const footholds: Foothold[] = [];
	const keepClear: { x: number; z: number; radius: number }[] = [];
	const colours: Record<number, [Vec3, Vec3]> = {
		[WOOD]: [[0.2, 0.13, 0.075], [0.36, 0.26, 0.15]],
		[STONE]: [[0.5, 0.48, 0.42], [0.72, 0.69, 0.6]],
		[METAL]: [[0.15, 0.12, 0.1], [0.52, 0.24, 0.09]]
	};

	/** Adds a mesh with one or more placements: (x, z, yaw, pitch, roll, how deep it has sunk, scale). */
	const place = (mesh: Mesh, material: number, twoSided: boolean, placements: [number, number, number, number, number, number, number][],
		tint?: [Vec3, Vec3], grip = 0.5): void => {
		const [base, tip] = tint ?? colours[material];
		const instances: number[] = [];
		for (const [x, z, yaw, pitch, roll, sunk, size] of placements) {
			const q = attitude(yaw, pitch, roll), y = height(x, z) - sunk;
			instances.push(x, y, z, size, ...q, ...base, material, ...tip, r() * TAU);
			// Coral settles on what faces up: sample the mesh's upward surfaces.
			for (let i = 0; i < mesh.vertices.length / 10; i += Math.max(1, Math.floor(mesh.vertices.length / 10 / (40 * grip + 1)))) {
				const o = i * 10;
				const n = turn(q, [mesh.vertices[o + 3], mesh.vertices[o + 4], mesh.vertices[o + 5]]);
				if (n[1] < 0.35) continue;
				const p = turn(q, scale([mesh.vertices[o], mesh.vertices[o + 1], mesh.vertices[o + 2]], size));
				if (y + p[1] > -1.2) continue;
				footholds.push({ at: [x + p[0], y + p[1], z + p[2]], up: n });
			}
		}
		extras.push({ material, twoSided, fine: mesh, coarse: mesh, instances });
	};
	const ball = (x: number, y: number, z: number, radius: number): void => { obstacles.push({ x, y, z, radius }); };
	/**
	 * Settlers on a mesh of rock placed at `at`, turned by `q`, scaled by `size`: reef-building corals on what faces up
	 * and is open, sea fans, whips and sponges on the walls and hanging from the undersides, sponges in the hollows. One
	 * colony at most in each patch of `spacing` metres; `chance` of a patch being taken.
	 */
	const grow = (mesh: Mesh, at: Vec3, q: Quaternion, size: number, chance: number, spacing = 0.85, under = chance): void => {
		const taken = new Set<number>();
		const v = mesh.vertices;
		for (let i = 0; i < v.length / 10; i++) {
			const o = i * 10;
			const p = turn(q, scale([v[o], v[o + 1], v[o + 2]], size)), n = turn(q, [v[o + 3], v[o + 4], v[o + 5]]);
			const w: Vec3 = [at[0] + p[0], at[1] + p[1], at[2] + p[2]];
			if (w[1] > -1.0) continue;
			const cell = Math.floor(w[0] / spacing) * 73856093 ^ Math.floor(w[1] / spacing) * 19349663 ^ Math.floor(w[2] / spacing) * 83492791;
			if (taken.has(cell)) continue;
			taken.add(cell);
			if (w[1] < height(w[0], w[2]) + 0.25) continue;
			// (Nothing hangs into the dive's way.)
			if (n[1] < 0.4 && w[1] > height(w[0], w[2]) + 1.2 && fromDive(w[0], w[2]) < 1.8) continue;
			if (r() > (n[1] < -0.35 ? under : chance)) continue;
			const open = v[o + 6], shelter = v[o + 9];
			if (n[1] > 0.55 && open > 0.6) footholds.push({ at: w, up: n, kinds: ['table', 'staghorn', 'crust', 'finger', 'softcoral', 'anemone', 'brain', 'crust'], size: [0.6, 1.1] });
			else if (n[1] < -0.35) footholds.push({ at: w, up: [n[0] * 1.5, n[1], n[2] * 1.5], kinds: ['fan', 'fan', 'fan', 'whips', 'sponge', 'softcoral'], size: [0.45, 0.85] });
			else if (Math.abs(n[1]) < 0.5 && open > 0.4) footholds.push({ at: w, up: [n[0], n[1] + 0.35, n[2]], kinds: ['fan', 'sponge', 'barrel', 'whips', 'crust', 'softcoral'], size: [0.45, 0.85] });
			else if (shelter < 0.6) footholds.push({ at: w, up: n, kinds: ['sponge', 'anemone', 'clam'], size: [0.5, 0.9] });
		}
	};

	// The wreck, across the dive's line: the dive swims through the break between its two halves.
	{
		const w = passage(31);
		const [ax, az] = w.across;
		// She lies well over on her side (0.8 rad), the lower rail and the bilge buried in the sand.
		const list = 0.8;
		for (const side of [-1, 1]) {
			const start = 2.0;                                              // half the width of the break
			const cx = w.x + ax * side * start, cz = w.z + az * side * start;
			const yaw = facing(ax * side, az * side);
			place(hull(r, side > 0 ? 8.2 : 6.4, side > 0), WOOD, true, [[cx, cz, yaw, side * list, side * 0.05, 1.15, 1]], undefined, 1.6);
			for (let d = 1.2; d < (side > 0 ? 8 : 6.2); d += 1.5) ball(cx + ax * side * d, w.ground + 0.9, cz + az * side * d, 1.55);
		}
		keepClear.push({ x: w.x, z: w.z, radius: 9.5 });
		// From over either beam, high enough to see over the spilled cargo and the corals: the whole of the forward half.
		for (const [name, way] of [['hull', 1], ['hull2', -1]] as const) {
			const c: Vec3 = [w.x + ax * 4.5, w.ground + 0.8, w.z + az * 4.5];
			landmarks[name] = { from: [c[0] + w.ahead[0] * way * 6.5 + ax * 1.5, w.ground + 6.2, c[2] + w.ahead[1] * way * 6.5 + az * 1.5], at: c };
		}
		landmarks.wreck = { from: [w.x - w.ahead[0] * 7 + ax * 1, w.ground + 3.6, w.z - w.ahead[1] * 7 + az * 1], at: [w.x + ax * 1.5, w.ground + 1.2, w.z + az * 1.5] };
		// What she carried, spilled out on the lee side.
		const [fx, fz] = w.ahead;
		const spill = (n: number, far: number): [number, number, number, number, number, number, number][] => Array.from({ length: n }, (): [number, number, number, number, number, number, number] => {
			const d = 2.5 + r() * far, s = (r() - 0.5) * 9;
			return [w.x + fx * d + ax * s, w.z + fz * d + az * s, r() * TAU, (r() - 0.5) * 0.5, (r() - 0.5) * 0.5, 0.08 + r() * 0.15, 0.85 + r() * 0.4];
		}).filter(([x, z]) => fromDive(x, z) > 1.5);
		place(crate(), WOOD, false, spill(7, 5));
		place(barrel(), WOOD, false, spill(6, 5).map((p) => (r() < 0.5 ? [p[0], p[1], p[2], Math.PI / 2, 0, -0.2, p[6]] : p)));
		place(amphora(), STONE, false, spill(9, 6).map((p) => [p[0], p[1], p[2], r() < 0.6 ? 1.4 : 0.15, p[4], -0.08, p[6]]), [[0.5, 0.26, 0.13], [0.72, 0.42, 0.24]]);
		place(cannon(), METAL, false, spill(3, 4).map((p) => [p[0], p[1], p[2], 0, p[4] * 0.5, 0.1, 1]));
		place(anchor(r), METAL, false, [[w.x - fx * 4.5 + ax * 6, w.z - fz * 4.5 + az * 6, r() * TAU, 1.25, 0.1, 0.05, 1], [w.x + fx * 6 - ax * 5, w.z + fz * 6 - az * 5, r() * TAU, 1.35, -0.2, 0.05, 0.8]]);
	}

	// The drowned temple: two arches over the dive's line, a colonnade either side of the way between them (following
	// the dive as it curves), steps, the fallen head.
	{
		const t = passage(100), far = passage(117);
		const [ax, az] = t.across, [fx, fz] = t.ahead;
		place(arch(), STONE, false, [
			[t.x, t.z, facing(ax, az), 0, 0, 0.3, 1],
			[far.x, far.z, facing(far.across[0], far.across[1]) + 0.04, 0.03, 0, 0.5, 1]
		], undefined, 1.2);
		for (const g of [t, far]) for (const side of [-1, 1]) for (let y = 0.5; y < 5.5; y += 1.3) ball(g.x + g.across[0] * side * 2.35, g.ground + y, g.z + g.across[1] * side * 2.35, 0.75);
		const rows: [number, number, number, number, number, number, number][] = [], stumps: typeof rows = [], fallen: typeof rows = [];
		for (let when = 86; when <= 128; when += 5.5) {
			if (Math.abs(when - 100) < 3 || Math.abs(when - 117) < 3) continue;        // the arches stand here
			const e = eyeAt(when), e1 = eyeAt(when + 0.6);
			const l = Math.hypot(e1[0] - e[0], e1[2] - e[2]) || 1, nx = -(e1[2] - e[2]) / l, nz = (e1[0] - e[0]) / l;
			for (const side of [-1, 1]) {
				const x = e[0] + nx * side * 3.3, z = e[2] + nz * side * 3.3;
				if (fromDive(x, z) < 2.6 || reef(x, z)[0] > 0.5) continue;
				const fate = r();
				if (fate < 0.5) { rows.push([x, z, r() * TAU, (r() - 0.5) * 0.08, (r() - 0.5) * 0.08, 0.25, 1]); for (let y = 0.5; y < 5.6; y += 1.1) ball(x, height(x, z) + y, z, 0.62); }
				else if (fate < 0.82) { stumps.push([x, z, r() * TAU, (r() - 0.5) * 0.1, 0, 0.25, 1]); ball(x, height(x, z) + 0.8, z, 0.7); }
				else if (fromDive(x + nx * side * 2.5, z + nz * side * 2.5) > 3.2) fallen.push([x + nx * side * 2.5, z + nz * side * 2.5, facing(nz, -nx) + (r() - 0.5), 0, Math.PI / 2 - 0.05, -0.35, 1]);
			}
		}
		place(column(4.6, true, r), STONE, false, [...rows, ...fallen], undefined, 0.5);
		place(column(1.7, false, r), STONE, false, stumps, undefined, 0.5);
		const steps: [number, number] = [t.x + fx * 4 + ax * 10, t.z + fz * 4 + az * 10];
		if (fromDive(steps[0], steps[1]) > 5) place(stairs(), STONE, false, [[steps[0], steps[1], facing(-az, ax) + 0.2, 0, 0, 0.35, 1]], undefined, 1.5);
		const head: [number, number] = [t.x + fx * 5 - ax * 7, t.z + fz * 5 - az * 7];
		place(statueHead(), STONE, false, [[head[0], head[1], facing(ax, az) + 0.5, 0.2, 1.05, 0.55, 1.5]], undefined, 1);
		ball(head[0], height(head[0], head[1]) + 0.9, head[1], 1.7);
		// Cut blocks, tumbled about.
		const blocks = new Shape();
		blocks.block(0, 0, 0, 1.1, 0.6, 0.7);
		place(blocks.build(), STONE, false, Array.from({ length: 22 }, (): [number, number, number, number, number, number, number] => {
			const d = -8 + r() * 24, s = (r() < 0.5 ? -1 : 1) * (2.6 + r() * 6);
			return [t.x + fx * d + ax * s, t.z + fz * d + az * s, r() * TAU, (r() - 0.5) * 0.7, (r() - 0.5) * 0.7, 0.15, 0.7 + r() * 0.9];
		}).filter(([x, z]) => fromDive(x, z) > 1.8));
		keepClear.push({ x: t.x + fx * 3, z: t.z + fz * 3, radius: 11 });
	}

	// A torii and its lanterns, on the far side of the lagoon.
	{
		const g = passage(138);
		const [ax, az] = g.across, [fx, fz] = g.ahead;
		place(torii(), STONE, false, [[g.x, g.z, facing(ax, az), 0.07, 0.05, 0.55, 1]], [[0.46, 0.2, 0.14], [0.66, 0.36, 0.26]], 1);
		for (const side of [-1, 1]) for (let y = 0.4; y < 4.6; y += 1) ball(g.x + ax * side * 1.9, g.ground + y, g.z + az * side * 1.9, 0.5);
		place(lantern(), STONE, false, [
			[g.x + fx * 3 + ax * 2.6, g.z + fz * 3 + az * 2.6, r(), 0.06, 0, 0.2, 1], [g.x + fx * 3 - ax * 2.6, g.z + fz * 3 - az * 2.6, r(), -0.1, 0.12, 0.25, 1],
			[g.x - fx * 3 - ax * 2.9, g.z - fz * 3 - az * 2.9, r(), 0, 1.45, -0.15, 1]
		]);
		keepClear.push({ x: g.x, z: g.z, radius: 5 });
	}

	// The pier: piles to the surface, beside the dive's line; under it, the car and a boat that went down at their mooring.
	{
		// (Clear of the wreck and the temple: along the dive until there is room.)
		let p = passage(66);
		for (let when = 66, tries = 0; tries < 12 && keepClear.some((k) => Math.hypot(k.x - p.x, k.z - p.z) < k.radius + 12); tries++) p = passage((when += 5));
		const [ax, az] = p.across, [fx, fz] = p.ahead;
		// Beside the dive's line, as near as leaves every pile clear of it.
		let off = 3.6;
		const clearAt = (o: number): boolean => {
			for (let i = 0; i < 6; i++) for (const side of [-1, 1]) if (fromDive(p.x + ax * (o + side * 1.3) + fx * (i * 2.6 - 6), p.z + az * (o + side * 1.3) + fz * (i * 2.6 - 6)) < 2.2) return false;
			return true;
		};
		while (off < 12 && !clearAt(off)) off += 0.5;
		const x = p.x + ax * off - fx * 6, z = p.z + az * off - fz * 6;
		const yaw = facing(fx, fz);
		place(pier(-height(x, z) + 0.5, r), WOOD, false, [[x, z, yaw, 0, 0, 0, 1]], undefined, 0.3);
		for (let i = 0; i < 6; i++) for (const side of [-1, 1]) for (let y = 0.5; y < 8.5; y += 1.6) ball(x + fx * i * 2.6 + ax * side * 1.3, height(x, z) + y, z + fz * i * 2.6 + az * side * 1.3, 0.4);
		place(car(), METAL, false, [[x + fx * 4 + ax * 3.4, z + fz * 4 + az * 3.4, yaw + 0.5, 0.05, 0.12, 0.22, 1]], undefined, 1.5);
		ball(x + fx * 4 + ax * 3.4, height(x, z) + 0.6, z + fz * 4 + az * 3.4, 1.5);
		place(boat(), WOOD, true, [[x + fx * 10 - ax * 5.5, z + fz * 10 - az * 5.5, yaw - 0.7, 0.9, 0.1, 0.1, 1], [p.x - ax * 4.6 + fx * 4, p.z - az * 4.6 + fz * 4, yaw + 2, 0.12, 0.04, 0.18, 1]], undefined, 1);
		keepClear.push({ x: x + fx * 6, z: z + fz * 6, radius: 8 });
	}

	// Rock arches over the dive's line, where it crosses open sand: one alone, and a tunnel (three arches grown into
	// one mass, with skylights in its roof). Dense meshes from rock.ts; the coarse stand-in is the same mesh, since an
	// arch is big and seen from far off.
	{
		const inTheWay = keepClear.slice();                           // (what was built before the arches)
		/** Where the dive passes at about `when`, moved on until clear of the wreck, the temple and the pier by `room`. */
		const clearPassage = (when: number, room: number): { g: ReturnType<typeof passage>; when: number } => {
			let g = passage(when);
			for (let tries = 0; tries < 12 && inTheWay.some((k) => Math.hypot(k.x - g.x, k.z - g.z) < k.radius + room); tries++) g = passage((when += 4));
			return { g, when };
		};
		/** How high over the seabed at `g` the dive's eye passes, around time `when`. */
		const eyeHeight = (when: number, g: ReturnType<typeof passage>): number => {
			let most = 0;
			for (let dt = -3; dt <= 3; dt += 0.5) most = Math.max(most, eyeAt(when + dt)[1] - g.ground);
			return most;
		};
		const standRock = (g: ReturnType<typeof passage>, yaw: number, spines: Spine[], holes: [number, number, number][], when: number, name?: string): void => {
			const y = g.ground - 0.3, q = attitude(yaw);
			// The seabed under the arch, in the arch's own frame, on a grid (height() is not cheap).
			let lo: Vec3 = [1e9, 1e9, 1e9], hi: Vec3 = [-1e9, -1e9, -1e9];
			for (const s of spines) s.points.forEach((p, i) => {
				const r = s.radii[i] * 1.35 + 1.4;
				for (let c = 0; c < 3; c++) { lo[c] = Math.min(lo[c], p[c] - r); hi[c] = Math.max(hi[c], p[c] + r); }
			});
			const step = 0.25, gx = Math.ceil((hi[0] - lo[0]) / step) + 2, gz = Math.ceil((hi[2] - lo[2]) / step) + 2;
			const table = new Float32Array(gx * gz);
			for (let k = 0; k < gz; k++) for (let i = 0; i < gx; i++) {
				const w = turn(q, [lo[0] + i * step, 0, lo[2] + k * step]);
				table[i + gx * k] = height(g.x + w[0], g.z + w[2]) - y;
			}
			const ground = (x: number, z: number): number => {
				const fx = Math.max(0, Math.min(gx - 1.001, (x - lo[0]) / step)), fz = Math.max(0, Math.min(gz - 1.001, (z - lo[2]) / step));
				const i = Math.floor(fx), k = Math.floor(fz), tx = fx - i, tz = fz - k;
				const a = table[i + gx * k], b = table[i + 1 + gx * k], c = table[i + gx * (k + 1)], d = table[i + 1 + gx * (k + 1)];
				return a + (b - a) * tx + (c - a + (d - c - b + a) * tx) * tz;
			};
			lo[1] = Math.max(lo[1], Math.min(...table) - 1.0);
			const seedHere = r() * 40;
			const { field, bound } = archField(spines, ground, seedHere, holes);
			const fine = surfaceNet({ min: lo, max: hi, cell: 0.1, field, bound, margin: 0.85 });
			// (The dive swims under it: say so if the stone comes within reach of the lens.)
			const back = attitude(-yaw);
			for (let t = when - 6; t <= when + 10; t += 0.25) {
				const e = eyeAt(t), l = turn(back, [e[0] - g.x, e[1] - y, e[2] - g.z]);
				if (field(l[0], l[1], l[2]) < 0.6) { console.warn(`reef: rock within ${field(l[0], l[1], l[2]).toFixed(2)} m of the dive at t=${t}`); break; }
			}
			// (Kelp and the big colonies keep their distance; the arch carries its own growth.)
			keepClear.push({ x: g.x, z: g.z, radius: 6.5 });
			extras.push({ material: REEF_ROCK, twoSided: false, fine, coarse: fine, instances: [g.x, y, g.z, 1, ...q, 0.5, 0.5, 0.5, REEF_ROCK, 0.5, 0.5, 0.5, r() * TAU] });
			grow(fine, [g.x, y, g.z], q, 1, 0.55);
			// The free camera keeps out of the stone.
			for (const s of spines) for (let i = 0; i < s.points.length; i += 3) {
				const w = turn(q, s.points[i]);
				if (s.points[i][1] > -0.5) ball(g.x + w[0], y + w[1], g.z + w[2], s.radii[i] * 1.05);
			}
			if (name) {
				landmarks[name] = { from: [g.x - g.ahead[0] * 9, g.ground + 2.2, g.z - g.ahead[1] * 9], at: [g.x, g.ground + 2.2, g.z] };
				// From beyond it, looking back; and from off to one side, a little above.
				landmarks[name + '-back'] = { from: [g.x + g.ahead[0] * 8, g.ground + 2.4, g.z + g.ahead[1] * 8], at: [g.x, g.ground + 2.2, g.z] };
				// (On whichever side is further from everything else built.)
				const room = (k: number): number => Math.min(...keepClear.filter((c) => Math.hypot(c.x - g.x, c.z - g.z) > 1).map((c) => Math.hypot(c.x - (g.x + g.across[0] * k * 6), c.z - (g.z + g.across[1] * k * 6))));
				const k = room(1) > room(-1) ? 1 : -1;
				landmarks[name + '-side'] = { from: [g.x + g.ahead[0] * 6 + g.across[0] * k * 7, g.ground + 3.6, g.z + g.ahead[1] * 6 + g.across[1] * k * 7], at: [g.x, g.ground + 2.0, g.z] };
			}
		};
		{
			const { g, when } = clearPassage(53, 0);
			const yaw = facing(g.across[0], g.across[1]) + (r() - 0.5) * 0.3;
			standRock(g, yaw, [archSpine(r, 3.9, eyeHeight(when, g) + 2.3)], [], when, 'arch');
		}
		{
			// The tunnel: three arches a couple of metres apart along the dive, in the frame of the middle one.
			const { when } = clearPassage(64, 0);
			const mid = passage(when + 2.2), yaw = facing(mid.across[0], mid.across[1]);
			const spines: Spine[] = [];
			for (const dt of [0, 2.2, 4.4]) {
				const g = passage(when + dt), yk = facing(g.across[0], g.across[1]);
				const c = Math.cos(-yaw), s = Math.sin(-yaw), dx = g.x - mid.x, dz = g.z - mid.z;
				spines.push(archSpine(r, 3.3, eyeHeight(when + dt, g) + 2.6 + g.ground - mid.ground, [c * dx + s * dz, 0, -s * dx + c * dz], yk - yaw));
			}
			// Two skylights in the roof, between the arches, off the dive's line.
			const holes: [number, number, number][] = [[-1.5, 1.2, 0.55], [1.3, -1.1, 0.45]];
			standRock(mid, yaw, spines, holes, when + 2.2, 'tunnel');
		}
	}

	// Ledges: shelves of rock standing out from the reef's walls, at all heights, for fans to hang from and fish to
	// shelter under. Three of them, each placed many times.
	{
		const variants = [0, 1, 2].map((v) => {
			const s = 11 + v * 7.3 + r() * 3, reach = 1.3 + 0.25 * v, wide = 1.2 + 0.2 * ((v + 1) % 3);
			const lf = ledgeField(s, reach, wide), lo: Vec3 = [-1.1, -1.3, -wide * 1.35], hi: Vec3 = [reach * 1.35, 0.5, wide * 1.35];
			return {
				fine: surfaceNet({ min: lo, max: hi, cell: 0.06, field: lf.field, bound: lf.bound, margin: 0.4 }),
				coarse: surfaceNet({ min: lo, max: hi, cell: 0.15, field: lf.field, bound: lf.bound, margin: 0.4 }),
				shelves: [] as number[]
			};
		});
		for (let i = 0, made = 0; i < 5000 && made < 150; i++) {
			const a = r() * TAU, d = 4 + r() * 30, x = Math.cos(a) * d, z = Math.sin(a) * d;
			const m = reef(x, z)[0];
			if (m < 0.3 || m > 0.8 || fromDive(x, z) < 2.4) continue;
			const n = normalAt(x, z, 0.5);
			if (n[1] > 0.8) continue;                                      // only where the wall is steep
			const v = variants[made % 3];
			const size = 0.7 + r() * 0.9, yaw = facing(n[0], n[2]) + (r() - 0.5) * 0.5, q = attitude(yaw, 0, (r() - 0.5) * 0.15);
			const y = height(x, z) + 0.1;
			v.shelves.push(x, y, z, size, ...q, 0.5, 0.5, 0.5, REEF_ROCK, 0.5, 0.5, 0.5, r() * TAU);
			// (Fewer settlers on the far ones: they are many.)
			// Sea fans and whips hang from under every lip.
			grow(v.fine, [x, y, z], q, size, fromDive(x, z) < 9 ? 0.6 : 0.25, 0.55, 0.9);
			made++;
		}
		for (const v of variants) extras.push({ material: REEF_ROCK, twoSided: false, fine: v.fine, coarse: v.coarse, instances: v.shelves });
	}

	// And scattered along the whole dive: moorings with their ropes to the surface, reef balls, a helmet, more anchors.
	{
		const moorings: [number, number, number, number, number, number, number][] = [], balls: typeof moorings = [];
		let tall = 9;
		for (let t = 6; t < 150; t += 11.5) {
			const e = eyeAt(t), [x1, , z1] = eyeAt(t + 0.6);
			const l = Math.hypot(x1 - e[0], z1 - e[2]) || 1, side = r() < 0.5 ? -1 : 1, off = 2.6 + r() * 2.5;
			const x = e[0] - ((z1 - e[2]) / l) * side * off, z = e[2] + ((x1 - e[0]) / l) * side * off;
			if (reef(x, z)[0] > 0.2) continue;
			tall = -height(x, z);
			moorings.push([x, z, r() * TAU, 0, 0, 0.1, tall / 9]);
			for (let k = 0; k < 3; k++) balls.push([x + (r() - 0.5) * 7, z + (r() - 0.5) * 7, r() * TAU, (r() - 0.5) * 0.2, 0, 0.12, 0.8 + r() * 0.5]);
		}
		place(mooring(8.95, r), STONE, false, moorings, [[0.42, 0.42, 0.4], [0.62, 0.6, 0.52]], 0.2);
		place(reefBall(), STONE, false, balls.filter(([x, z]) => reef(x, z)[0] < 0.3), [[0.44, 0.44, 0.42], [0.62, 0.62, 0.56]], 1.5);
		const h = passage(84);
		place(helmet(), METAL, false, [[h.x + h.across[0] * 1.7, h.z + h.across[1] * 1.7, facing(-h.across[0], -h.across[1]), 0.15, 0.1, 0.05, 1.15]], [[0.3, 0.2, 0.07], [0.2, 0.42, 0.34]]);
		const a2 = passage(12);
		place(anchor(r), METAL, false, [[a2.x - a2.across[0] * 2.4, a2.z - a2.across[1] * 2.4, r() * TAU, 1.2, 0.15, 0.05, 1.1]]);
	}
	return { extras, footholds, keepClear };
}
