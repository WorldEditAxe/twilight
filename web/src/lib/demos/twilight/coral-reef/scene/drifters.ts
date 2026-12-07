// Life in the open water between the reef and the surface: jellyfish drifting and pulsing, and manta rays gliding in wide
// circles. They are instanced like the corals, but they move: each frame `animate` writes where every one of them is.

import { type Vec3 } from '../math';
import { rng } from './noise';
import { MeshBuilder, type Mesh } from './mesh';
import { height } from './terrain';
import { eyeAt } from './camera';
import { attitude, type Extra } from './structures';

export const JELLY = 16, MANTA = 17;
const TAU = Math.PI * 2;

/** A moon jelly: a bell, a frill at its rim, four oral arms and a curtain of fine tentacles. `sway` drives the pulse. */
function jellyfish(r: () => number, fine: boolean): Mesh {
	const b = new MeshBuilder();
	const rings = fine ? 12 : 5, segments = fine ? 24 : 10;
	const first = b.count;
	for (let j = 0; j <= rings; j++)
		for (let i = 0; i <= segments; i++) {
			const t = j / rings, a = (i / segments) * TAU;
			// From the crown down to the rim, which turns in a little; scalloped.
			const radius = 0.26 * Math.sin(t * 1.75) * (1 + 0.04 * t * Math.cos(a * 8));
			b.vertex([Math.cos(a) * radius, 0.2 * Math.cos(t * 1.75), Math.sin(a) * radius], [Math.cos(a) * Math.sin(t * 1.75), Math.cos(t * 1.75), Math.sin(a) * Math.sin(t * 1.75)], i / segments, 1 - t, t * t, 1);
		}
	for (let j = 0; j < rings; j++)
		for (let i = 0; i < segments; i++) {
			const p = first + j * (segments + 1) + i;
			b.quad(p, p + 1, p + segments + 2, p + segments + 1);
		}
	const arms = fine ? 4 : 2, tentacles = fine ? 18 : 6;
	for (let k = 0; k < arms; k++) {
		const a = (k / arms) * TAU + 0.4, path: Vec3[] = [];
		for (let i = 0; i <= 6; i++) path.push([Math.cos(a) * 0.05 * (1 + i * 0.25), 0.12 - i * 0.1, Math.sin(a) * 0.05 * (1 + i * 0.25)]);
		b.tube(path, { sides: fine ? 5 : 3, radius: (t) => 0.03 * (1 - 0.6 * t), v: [0.5, 0], sway: [0.2, 1], cap: true });
	}
	for (let k = 0; k < tentacles; k++) {
		const a = (k / tentacles) * TAU + r() * 0.2, path: Vec3[] = [], long = 0.5 + r() * 0.6;
		for (let i = 0; i <= 5; i++) path.push([Math.cos(a) * (0.25 - i * 0.012), -0.04 - (i / 5) * long, Math.sin(a) * (0.25 - i * 0.012)]);
		b.tube(path, { sides: 3, radius: () => 0.006, v: [0.3, 0], sway: [0.5, 1] });
	}
	return b.build();
}

/**
 * A manta ray, facing +X: one closed surface lofted across the span, a section like a wing's at each station (round
 * at the front, sharp at the back). Thick through the body and the head, thinning fast into the wings, which sweep
 * back to curved points; the spine raised along the back, a small dorsal fin over the tail's root; the broad mouth
 * straight across the front between the two cephalic lobes, rolled into horns; a whip of a tail.
 * params: (chord 0 at the leading edge .. 1 at the trailing edge, 1.5 on lobes and tail; 1 on the back, 0 on the
 * belly; flap: how far the point beats, from the body out to the tips; occlusion).
 */
function manta(fine: boolean): Mesh {
	const b = new MeshBuilder();
	const across = fine ? 96 : 24, around = fine ? 40 : 12;
	const span = 1.9;
	const lead = (s: number): number => 0.62 - 1.05 * Math.pow(Math.max(0, s - 0.1), 1.35) - 0.3 * Math.pow(s, 6);
	const chord = (s: number): number => 1.4 * Math.pow(Math.max(0, 1 - Math.pow(s, 1.15)), 1.35) * (1 - 0.2 * s) + 0.012;
	// Half the thickness, by span: the body and head, then the wing.
	const thick = (s: number): number => 0.19 * Math.exp(-(s * s) / 0.024) + 0.055 * Math.pow(1 - s, 1.7) + 0.003;
	// A wing section's half-thickness along the chord (NACA 00xx, closed at the trailing edge), 1 at its fullest.
	const section = (v: number): number => 10 * (0.2969 * Math.sqrt(v) - 0.126 * v - 0.3516 * v * v + 0.2843 * v * v * v - 0.1036 * v * v * v * v);
	const first = b.count;
	for (let i = 0; i <= across; i++) {
		const u = (i / across) * 2 - 1, s = Math.abs(u), z = u * span;
		const front = lead(s), c = chord(s), t = thick(s);
		for (let k = 0; k <= around; k++) {
			// Around the section: over the back from the trailing edge to the leading edge, then back under the belly
			// (points crowd at both edges).
			const w = k / around, onBack = w < 0.5;
			const a = onBack ? 2 * w : 2 * w - 1;
			const v = onBack ? 0.5 * (1 + Math.cos(Math.PI * a)) : 0.5 * (1 - Math.cos(Math.PI * a));
			const x = front - c * v;
			const camber = 0.035 * Math.sin(Math.PI * v) * (1 - s) - 0.07 * s * s;
			let y = camber + (onBack ? 1.15 : -0.68) * t * section(v);
			if (onBack) {
				// The spine, and the dorsal fin at the root of the tail.
				y += 0.022 * Math.exp(-(z * z) / 0.004) * Math.sqrt(Math.sin(Math.PI * Math.min(1, v * 1.1)));
				y += 0.07 * Math.exp(-((x + 0.66) * (x + 0.66)) / 0.004) * Math.exp(-(z * z) / 0.0025);
			}
			b.vertex([x, y, z], [0, onBack ? 1 : -1, 0], Math.min(1, v), onBack ? 1 : 0, Math.pow(s, 1.6), 1);
		}
	}
	const firstIndex = b.indices.length;
	for (let i = 0; i < across; i++)
		for (let k = 0; k < around; k++) {
			const p = first + i * (around + 1) + k;
			b.quad(p, p + 1, p + around + 2, p + around + 1);
		}
	b.smoothNormals(first, firstIndex);
	// (The quads' winding is checked against the back, which must face up; flipped if it does not.)
	{
		const i = across / 2, k = Math.floor(around / 4), o = (first + i * (around + 1) + k) * 10;
		if (b.data[o + 4] < 0) {
			for (let q = firstIndex; q < b.indices.length; q += 3) [b.indices[q + 1], b.indices[q + 2]] = [b.indices[q + 2], b.indices[q + 1]];
			for (let v = first; v < b.count; v++) for (let c = 3; c < 6; c++) b.data[v * 10 + c] *= -1;
		}
	}
	// The cephalic lobes, rolled into horns either side of the mouth, curling down and in.
	for (const side of [-1, 1])
		b.tube([[0.5, 0.0, side * 0.27], [0.66, -0.01, side * 0.295], [0.8, -0.04, side * 0.29], [0.91, -0.09, side * 0.26], [0.97, -0.16, side * 0.21], [0.98, -0.21, side * 0.16]],
			{ sides: fine ? 10 : 5, radius: (t) => 0.055 * (1 - 0.55 * t), v: [0.75, 0.75], sway: [0.01, 0.01], cap: true });
	for (let v = first; v < b.count; v++) if (b.data[v * 10 + 7] === 0.75) b.data[v * 10 + 6] = 1.5;
	// The tail, from under the dorsal fin.
	const tail: Vec3[] = [];
	for (let i = 0; i <= 8; i++) tail.push([-0.72 - i * 0.2, 0.02 + 0.03 * Math.sin(i * 0.6), 0.02 * Math.sin(i * 0.9)]);
	const t0 = b.count;
	b.tube(tail, { sides: fine ? 6 : 4, radius: (t) => 0.03 * (1 - 0.88 * t), v: [1, 1], cap: true });
	for (let v = t0; v < b.count; v++) b.data[v * 10 + 6] = 1.5;
	return b.build();
}

/** Where manta k is at `time`, and the way it is heading (an angle about +Y). */
export function mantaAt(k: number, time: number): { at: Vec3; yaw: number; way: number } {
	// Circles over the middle of the lagoon (inside the ring of pinnacles, the pier and the wreck), each at its own
	// height, one of them the other way round.
	const way = k === 1 ? -1 : 1, radius = 5.2 + k * 1.3, angle = way * time * (0.032 - k * 0.006) + k * 2.1;
	return {
		at: [Math.cos(angle) * radius, -2.6 - k * 0.9 + 0.5 * Math.sin(time * 0.13 + k), Math.sin(angle) * radius],
		yaw: Math.atan2(-Math.cos(angle) * way, -Math.sin(angle) * way), way
	};
}

export function buildDrifters(seed: number, density: number): Extra[] {
	const r = rng(seed);
	const jellyCount = Math.floor(70 * density), mantaCount = 3;

	// Jellyfish: along the dive, off to either side, anywhere from above the coral to just under the surface.
	const jellies: number[] = [];
	const homes: number[] = [];
	for (let k = 0; k < jellyCount; k++) {
		const e = eyeAt(r() * 150), a = r() * TAU, d = 1.5 + r() * 9;
		const x = e[0] + Math.cos(a) * d, z = e[2] + Math.sin(a) * d;
		const y = Math.min(-1.0, Math.max(height(x, z) + 1.5, -1.2 - r() * 6.5));
		const size = 0.5 + r() * 1.1, pink = r();
		jellies.push(x, y, z, size, ...attitude(r() * TAU, (r() - 0.5) * 0.7, (r() - 0.5) * 0.7),
			0.75 + 0.2 * pink, 0.72, 0.85 - 0.1 * pink, JELLY, 0.95, 0.55 + 0.3 * (1 - pink), 0.9, r() * TAU);
		homes.push(x, y, z, r() * TAU);
	}
	const mantas: number[] = [];
	for (let k = 0; k < mantaCount; k++) mantas.push(0, -4, 0, 0.85 + 0.3 * r(), 0, 0, 0, 1, 0.035, 0.04, 0.05, MANTA, 0.82, 0.84, 0.86, r() * TAU);

	return [
		{
			material: JELLY, twoSided: true, moves: true, fine: jellyfish(r, true), coarse: jellyfish(r, false), instances: jellies,
			animate: (time, instances, spheres) => {
				for (let k = 0; k < jellyCount; k++) {
					const phase = homes[k * 4 + 3];
					// Each pulse lifts it a little; between pulses it sinks: a slow bob, and a drift with the swell.
					const x = homes[k * 4] + 0.6 * Math.sin(time * 0.05 + phase) + 0.13 * Math.sin(time * 0.75), z = homes[k * 4 + 2] + 0.6 * Math.cos(time * 0.04 + phase * 2);
					const y = Math.min(-0.7, homes[k * 4 + 1] + 0.5 * Math.sin(time * 0.11 + phase) + 0.05 * Math.sin(time * 1.6 + phase));
					instances.set([x, y, z], k * 16);
					spheres.set([x, y, z], k * 4);
				}
			}
		},
		{
			material: MANTA, twoSided: false, moves: true, fine: manta(true), coarse: manta(false), instances: mantas,
			animate: (time, instances, spheres) => {
				for (let k = 0; k < mantaCount; k++) {
					const { at: [x, y, z], yaw, way } = mantaAt(k, time);
					const q = attitude(yaw, 0, 0.14 * way);
					instances.set([x, y, z], k * 16);
					instances.set(q, k * 16 + 4);
					spheres.set([x, y, z], k * 4);
				}
			}
		}
	];
}
