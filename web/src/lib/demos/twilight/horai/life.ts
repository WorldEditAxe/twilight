// The lake's fish, simulated on the CPU (there are not a hundred of them): koi that wander between the lily pads,
// rise, turn away from the shore and come to look at a swimmer, and three shoals of small fish that circle together.
// Each frame writes one instance per fish; fish.vert bends the body with the phase given here.
//
//   fish instance: position 3f, yaw 1f | length 1f, swim phase 1f, pattern seed 1f, kind 1f (0 koi, 1 small)   = 32 bytes

import { TAU, clamp, groundHeight, mix, rng, shoreRadius, type Vec3 } from './world.ts';

interface Koi {
	x: number; y: number; z: number;
	yaw: number; speed: number; phase: number;
	tx: number; ty: number; tz: number;
	until: number; length: number; seed: number; curious: number;
}

export const KOI = 18, SHOALS = 3, PER_SHOAL = 26;
export const FISH = KOI + SHOALS * PER_SHOAL;

export class LakeLife {
	readonly instances = new Float32Array(FISH * 8);
	/** Set by update(): a koi broke the surface here (rings on the water, a small splash). */
	rise: Vec3 | null = null;
	#koi: Koi[] = [];
	#rand = rng(555);
	#last = new Float32Array(SHOALS * PER_SHOAL * 2);

	constructor() {
		const rand = this.#rand;
		for (let i = 0; i < KOI; i++) {
			const [x, z] = this.#spot();
			this.#koi.push({
				x, z, y: -0.6, yaw: rand() * TAU, speed: 0.4, phase: rand() * 10, tx: x, ty: -0.6, tz: z, until: 0,
				length: mix(0.5, 0.95, rand()), seed: rand(), curious: rand()
			});
		}
	}

	#spot(): [number, number] {
		const rand = this.#rand;
		for (;;) {
			const a = rand() * TAU, r = Math.sqrt(rand()) * (shoreRadius(a) - 2.2);
			const x = Math.cos(a) * r, z = Math.sin(a) * r;
			if (groundHeight(x, z) < -0.9) return [x, z];
		}
	}

	update(time: number, dt: number, swimmer: Vec3 | null) {
		const rand = this.#rand, out = this.instances;
		this.rise = null;
		this.#koi.forEach((k, i) => {
			const dx = k.tx - k.x, dz = k.tz - k.z;
			const dist = Math.hypot(dx, dz);
			if (time > k.until || dist < 0.6) {
				// A new place to go: usually somewhere else in the lake, sometimes up to the surface, sometimes the swimmer.
				const near = swimmer && Math.hypot(swimmer[0] - k.x, swimmer[2] - k.z) < 11;
				if (near && rand() < 0.35 + 0.5 * k.curious) {
					const a = rand() * TAU;
					[k.tx, k.tz] = [swimmer[0] + Math.cos(a) * 1.3, swimmer[2] + Math.sin(a) * 1.3];
					k.ty = Math.min(-0.3, swimmer[1] - 0.2);
				} else {
					[k.tx, k.tz] = this.#spot();
					k.ty = rand() < 0.3 ? -0.16 : -mix(0.35, 1.5, rand());
				}
				k.until = time + mix(5, 14, rand());
				k.speed = mix(0.22, 0.7, rand());
			}
			const floor = groundHeight(k.x, k.z) + 0.28;
			const want = Math.atan2(dz, dx);
			let turn = want - k.yaw;
			turn = Math.atan2(Math.sin(turn), Math.cos(turn));
			const rate = clamp(turn, -1.1, 1.1);
			k.yaw += rate * dt;
			const v = k.speed * (1 - 0.5 * Math.min(1, Math.abs(turn)));
			k.x += Math.cos(k.yaw) * v * dt;
			k.z += Math.sin(k.yaw) * v * dt;
			const before = k.y;
			k.y += clamp(Math.max(k.ty, floor) - k.y, -0.25, 0.25) * dt;
			if (before < -0.2 && k.y >= -0.2 && rand() < 0.5) this.rise = [k.x, 0, k.z];
			k.phase += dt * (2.2 + v * 9 + Math.abs(rate) * 2);
			out.set([k.x, k.y, k.z, k.yaw, k.length, k.phase, k.seed, 0], i * 8);
		});
		// The shoals: every fish follows the shoal's path a little behind and beside it.
		for (let s = 0; s < SHOALS; s++)
			for (let j = 0; j < PER_SHOAL; j++) {
				const n = s * PER_SHOAL + j, o = (KOI + n) * 8;
				const lag = j * 0.035 + 0.25 * Math.sin(j * 1.7 + time * 0.3);
				const a = time * (0.07 + 0.02 * s) * (s % 2 ? -1 : 1) + s * 2.1 - lag * 0.6;
				const r = (6.2 + 2.6 * Math.sin(a * 2.3 + s) + 1.1 * Math.sin(j * 12.9898) * (0.6 + 0.4 * Math.sin(time * 0.5 + j))) ;
				const x = Math.cos(a) * r + 0.5 * Math.sin(j * 4.1 + time * 0.8), z = Math.sin(a) * r + 0.5 * Math.cos(j * 2.7 + time * 0.7);
				const y = Math.max(groundHeight(x, z) + 0.15, -0.75 - 0.45 * Math.sin(a * 1.3 + s) + 0.3 * Math.sin(j * 7.3));
				const px = this.#last[n * 2], pz = this.#last[n * 2 + 1];
				const yaw = px === 0 && pz === 0 ? a + Math.PI / 2 : Math.atan2(z - pz, x - px);
				this.#last[n * 2] = x;
				this.#last[n * 2 + 1] = z;
				out.set([x, Math.min(y, -0.12), z, yaw, 0.11 + 0.05 * Math.abs(Math.sin(j * 3.3)), time * 14 + j, (j * 0.618) % 1, 1], o);
			}
	}
}
