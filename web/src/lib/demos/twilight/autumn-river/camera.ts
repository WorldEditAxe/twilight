// Three ways to see the valley: a slow film that shows it by itself; on foot, with gravity, following the ground,
// wading the shallows and walking around trees, stones and logs; and a free camera that flies. All end as an eye
// position and two angles. Motion is eased everywhere (it starts and stops gently, the view turns smoothly), and no
// mode can go under the ground or the water.

import { lookAt, type Mat4 } from '@worldeditaxe/twilight-web/math';
import { clamp, mix, smoothstep, type Vec3 } from './math';
import { bankDistance, meadow, riverX, rockiness, surfaceLevel, waterLevel, Z_MAX, Z_MIN } from './world';
import type { Terrain } from './terrain';

interface Key {
	/** Position along the river, offset from its centre line, height above the ground or water there. */
	z: number; side: number; up: number;
}
interface Shot {
	seconds: number;
	fov: number;
	eye: Key[];
	target: Key[];
}

// Each shot is a short path for the eye and one for what it looks at, given relative to the river.
const SHOTS: Shot[] = [
	// Low over the water, drifting upstream towards the falls and into the light.
	{ seconds: 18, fov: 52, eye: [{ z: 4, side: 1.2, up: 0.55 }, { z: -4, side: 0.2, up: 0.6 }, { z: -11, side: -1.0, up: 0.8 }], target: [{ z: -24, side: 0, up: 1.6 }, { z: -29, side: 0.5, up: 2.2 }] },
	// From the bank, through ferns and grass, across the riffle.
	{ seconds: 16, fov: 46, eye: [{ z: 33, side: 8.5, up: 0.75 }, { z: 28, side: 8.0, up: 0.9 }, { z: 23, side: 7.4, up: 1.1 }], target: [{ z: 18, side: -2, up: 0.3 }, { z: 10, side: -3, up: 0.6 }] },
	// Beside the cascade.
	{ seconds: 16, fov: 44, eye: [{ z: -21, side: 5.6, up: 1.3 }, { z: -23.5, side: 4.4, up: 1.5 }, { z: -25.5, side: 3.2, up: 1.9 }], target: [{ z: -29, side: -0.5, up: 1.2 }, { z: -30.5, side: -1.5, up: 1.6 }] },
	// Rising through the canopy to the hills beyond.
	{ seconds: 20, fov: 58, eye: [{ z: 62, side: -3, up: 2.0 }, { z: 56, side: -2, up: 8 }, { z: 48, side: 0, up: 19 }, { z: 40, side: 1, up: 27 }], target: [{ z: 20, side: 0, up: 3 }, { z: -40, side: 0, up: 10 }, { z: -160, side: -10, up: 26 }] },
	// Under the trees, looking up into backlit leaves.
	{ seconds: 16, fov: 60, eye: [{ z: -52, side: -9, up: 1.6 }, { z: -55, side: -7.5, up: 1.7 }, { z: -58, side: -6.5, up: 1.8 }], target: [{ z: -70, side: -9, up: 9 }, { z: -76, side: -3, up: 8 }] },
	// Downstream with the current: the colours with the sun behind.
	{ seconds: 18, fov: 50, eye: [{ z: 96, side: -1.5, up: 0.7 }, { z: 104, side: -0.5, up: 0.8 }, { z: 112, side: 0.8, up: 1.0 }], target: [{ z: 124, side: 2, up: 1.4 }, { z: 138, side: 0, up: 2.6 }] }
];

/** A point on the smooth curve through `keys` (Catmull-Rom), t in 0..1. */
function along(keys: Key[], t: number): Key {
	const n = keys.length - 1, f = clamp(t, 0, 1) * n, i = Math.min(n - 1, Math.floor(f)), u = f - i;
	const p0 = keys[Math.max(0, i - 1)], p1 = keys[i], p2 = keys[i + 1], p3 = keys[Math.min(n, i + 2)];
	const c = (a: number, b: number, c2: number, d: number) =>
		0.5 * (2 * b + (c2 - a) * u + (2 * a - 5 * b + 4 * c2 - d) * u * u + (3 * b - a - 3 * c2 + d) * u * u * u);
	return { z: c(p0.z, p1.z, p2.z, p3.z), side: c(p0.side, p1.side, p2.side, p3.side), up: c(p0.up, p1.up, p2.up, p3.up) };
}

export type Mode = 'film' | 'walk' | 'fly';
/** What is underfoot: decides the sound of a step (surfaceAt reads it from the same functions the ground is painted by). */
export type Surface = 'leaves' | 'grass' | 'dirt' | 'mud' | 'gravel' | 'rock' | 'splash' | 'wade';

const EYE_HEIGHT = 1.65, CROUCH_HEIGHT = 1.0;
const WALK_SPEED = 2.1, RUN_SPEED = 4.8;
/** Water deeper than this is not waded into: the pools stop a walker at their edge. */
const WADE_DEPTH = 1.0;
/** Steeper than this (rise over run) cannot be climbed. */
const SLOPE_LIMIT = 1.05;
/** How far from the water's edge the forest lets a walker go, and where the undergrowth starts to slow them. */
const WALK_REACH = 92, WALK_THICKET = 76;

export class Camera {
	eye: Vec3 = [0, 3, 10];
	yaw = 0;                       // around Y; 0 looks towards -Z (upstream)
	pitch = 0;
	fov = 52;
	mode: Mode = 'film';
	/** 1 while a film shot is fading in or out (the picture dips to dark between shots). */
	fade = 0;

	// Free flight: what the keys ask for (x right, y up, z ahead), and the eased state.
	readonly wish: Vec3 = [0, 0, 0];
	boost = false;
	speed = 3.2;
	/** On foot: Shift runs, C crouches, Space jumps (set by input.ts). */
	run = false;
	crouch = false;
	jump = false;
	/** Called when a foot comes down: what it lands on, how hard (0..1), and whether it is both feet after a fall. */
	onStep: ((surface: Surface, force: number, landing: boolean) => void) | null = null;
	// The walker: where the feet are, vertical speed, whether they are on the ground, the stride, and eased extras.
	private feet: Vec3 = [0, 0, 0];
	private fall = 0;
	private grounded = true;
	private stride = 0;
	private bob = 0;
	private height = EYE_HEIGHT;
	private lift = 0;
	private velocity: Vec3 = [0, 0, 0];
	private wantYaw = 0;
	private wantPitch = 0;
	// The film: which shot, how far into it, and a look offset from dragging that drifts back.
	private shot = 0;
	private shotTime = 0;
	private nudgeYaw = 0;
	private nudgePitch = 0;
	private nudgeHeld = 0;
	/** Set by the debug hook: a fixed view. */
	hold: { eye: Vec3; target: Vec3; fov?: number } | null = null;
	/** Tree trunks to walk around: x, z, radius, one after another (from scatter.ts). */
	trunks: number[] = [];
	/** For the walker also: boulders and stumps (x, z, radius), and logs (x, z of both ends, radius). */
	stones: number[] = [];
	logs: number[] = [];

	constructor(private readonly terrain: Terrain) {
		this.film(0);
	}

	private place(k: Key): Vec3 {
		const x = riverX(k.z) + k.side;
		return [x, this.terrain.floorAt(x, k.z) + k.up, k.z];
	}

	/** True when the visitor steers (on foot or flying). */
	get free(): boolean {
		return this.mode !== 'film';
	}

	setMode(mode: Mode): void {
		if (mode === this.mode) return;
		const from = this.mode;
		this.mode = mode;
		if (mode === 'film') return;
		this.wantYaw = this.yaw;
		this.wantPitch = mode === 'walk' && from === 'film' ? clamp(this.pitch, -0.25, 0.25) : this.pitch;
		this.velocity = [0, 0, 0];
		this.fade = 0;
		if (mode === 'walk') this.land();
	}

	/** Puts the walker on the ground below the eye; if that is deep water or outside the walkable valley, on the nearest bank. */
	private land(): void {
		let x = this.eye[0];
		const z = clamp(this.eye[2], Z_MIN + 12, Z_MAX - 12), cx = riverX(z);
		const depth = (px: number): number => (bankDistance(px, z) < 0 ? surfaceLevel(px, z) - this.terrain.heightAt(px, z) : 0);
		for (let step = 0; step < 60 && depth(x) > 0.45; step++) x += x >= cx ? 0.5 : -0.5;
		x = clamp(x, cx - 60, cx + 60);
		const ground = this.terrain.heightAt(x, z);
		// From the film or from flight the view comes down to eye height smoothly: start the feet where the eye is, if it is higher.
		this.feet = [x, Math.max(ground, Math.min(this.eye[1] - EYE_HEIGHT, ground + 3)), z];
		this.grounded = this.feet[1] <= ground + 0.02;
		this.fall = 0;
		this.height = EYE_HEIGHT;
		this.lift = this.eye[1] - (this.feet[1] + EYE_HEIGHT);
		this.eye[0] = x;
		this.eye[2] = z;
	}

	/** Turns the view (radians): the free camera's heading, or a glance aside during the film. */
	look(dYaw: number, dPitch: number): void {
		if (this.free) {
			this.wantYaw += dYaw;
			this.wantPitch = clamp(this.wantPitch + dPitch, -1.5, 1.5);
		} else {
			this.nudgeYaw = clamp(this.nudgeYaw + dYaw, -1.0, 1.0);
			this.nudgePitch = clamp(this.nudgePitch + dPitch, -0.5, 0.5);
			this.nudgeHeld = 1.5;
		}
	}

	/** Jumps to a shot (debug and tests). */
	cut(shot: number, t = 0): void {
		this.shot = ((shot % SHOTS.length) + SHOTS.length) % SHOTS.length;
		this.shotTime = t * SHOTS[this.shot].seconds;
	}

	private film(dt: number): void {
		let shot = SHOTS[this.shot];
		this.shotTime += dt;
		if (this.shotTime >= shot.seconds) {
			this.shot = (this.shot + 1) % SHOTS.length;
			this.shotTime = 0;
			shot = SHOTS[this.shot];
		}
		const t = this.shotTime / shot.seconds;
		// Ease in and out so the move never starts or stops abruptly.
		const eased = t * t * (3 - 2 * t) * 0.6 + t * 0.4;
		const eye = this.place(along(shot.eye, eased)), target = this.place(along(shot.target, eased));
		this.eye = eye;
		this.avoidTrunks(1.4);
		this.fov = shot.fov;
		const dx = target[0] - this.eye[0], dy = target[1] - this.eye[1], dz = target[2] - this.eye[2];
		this.nudgeHeld -= dt;
		if (this.nudgeHeld < 0) {
			const k = Math.exp(-dt * 1.2);
			this.nudgeYaw *= k;
			this.nudgePitch *= k;
		}
		this.yaw = Math.atan2(-dx, -dz) + this.nudgeYaw;
		this.pitch = Math.atan2(dy, Math.hypot(dx, dz)) + this.nudgePitch;
		const edge = 0.9;
		this.fade = Math.max(1 - smoothstep(0, edge, this.shotTime), smoothstep(shot.seconds - edge, shot.seconds, this.shotTime));
	}

	private fly(dt: number): void {
		// Angles ease towards where the mouse asked; velocity eases towards what the keys ask.
		const turn = 1 - Math.exp(-dt * 18);
		this.yaw += (this.wantYaw - this.yaw) * turn;
		this.pitch += (this.wantPitch - this.pitch) * turn;
		const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
		const ahead: Vec3 = [-sy * cp, sp, -cy * cp], right: Vec3 = [cy, 0, -sy];
		const v = this.speed * (this.boost ? 4 : 1);
		const want: Vec3 = [
			(right[0] * this.wish[0] + ahead[0] * this.wish[2]) * v,
			(this.wish[1] + ahead[1] * this.wish[2]) * v,
			(right[2] * this.wish[0] + ahead[2] * this.wish[2]) * v
		];
		const ease = 1 - Math.exp(-dt * 5);
		for (let i = 0; i < 3; i++) {
			this.velocity[i] += (want[i] - this.velocity[i]) * ease;
			this.eye[i] += this.velocity[i] * dt;
		}
		this.avoidTrunks(0.3);
		// Stay in the valley, above the ground and the water.
		this.eye[2] = clamp(this.eye[2], Z_MIN + 6, Z_MAX - 6);
		const cx = riverX(this.eye[2]);
		this.eye[0] = clamp(this.eye[0], cx - 120, cx + 120);
		const floor = this.terrain.floorAt(this.eye[0], this.eye[2]) + 0.28;
		if (this.eye[1] < floor) {
			this.eye[1] = mix(this.eye[1], floor, 1 - Math.exp(-dt * 30));
			if (this.eye[1] < floor - 0.12) this.eye[1] = floor - 0.12;
			if (this.velocity[1] < 0) this.velocity[1] = 0;
		}
		this.eye[1] = Math.min(this.eye[1], waterLevel(this.eye[2]) + 90);
		this.fov = 62;
	}

	// -- on foot ----------------------------------------------------------------------------------------------------------

	/** Depth of water over the ground at a point (0 on dry land). */
	private depthAt(x: number, z: number): number {
		return bankDistance(x, z) < 0.3 ? Math.max(0, surfaceLevel(x, z) - this.terrain.heightAt(x, z)) : 0;
	}

	/** Pushes a point out of everything solid that stands on the ground: trunks, boulders, stumps, logs. */
	private pushOut(p: [number, number], body: number): void {
		for (const circles of [this.trunks, this.stones]) {
			for (let i = 0; i < circles.length; i += 3) {
				const dx = p[0] - circles[i], dz = p[1] - circles[i + 1];
				if (dx > 3 || dx < -3 || dz > 3 || dz < -3) continue;
				const reach = circles[i + 2] + body, d = Math.hypot(dx, dz);
				if (d < reach && d > 1e-5) {
					p[0] = circles[i] + (dx / d) * reach;
					p[1] = circles[i + 1] + (dz / d) * reach;
				}
			}
		}
		const logs = this.logs;
		for (let i = 0; i < logs.length; i += 5) {
			const ax = logs[i], az = logs[i + 1], bx = logs[i + 2] - ax, bz = logs[i + 3] - az;
			const t = clamp(((p[0] - ax) * bx + (p[1] - az) * bz) / (bx * bx + bz * bz), 0, 1);
			const dx = p[0] - (ax + bx * t), dz = p[1] - (az + bz * t), d = Math.hypot(dx, dz), reach = logs[i + 4] + body;
			if (d < reach && d > 1e-5) {
				p[0] += (dx / d) * (reach - d);
				p[1] += (dz / d) * (reach - d);
			}
		}
	}

	/** Whether the walker can stand at (x, z), coming from where the feet are. */
	private canStand(x: number, z: number): boolean {
		const run = Math.hypot(x - this.feet[0], z - this.feet[2]);
		const ground = this.terrain.heightAt(x, z);
		// Too steep to climb (a jump clears small steps, not rock faces).
		if (this.grounded ? ground - this.terrain.heightAt(this.feet[0], this.feet[2]) > run * SLOPE_LIMIT + 0.004 : ground > this.feet[1] + 0.25) return false;
		if (this.depthAt(x, z) > WADE_DEPTH) return false;
		// The valley's limits: thickets on the slopes, and the ends of the stretch of river.
		if (Math.abs(bankDistance(x, z)) > WALK_REACH && bankDistance(x, z) > bankDistance(this.feet[0], this.feet[2])) return false;
		return z > Z_MIN + 10 && z < Z_MAX - 10;
	}

	/** What is underfoot, by the rules terrain.frag paints the ground with: water over the bed (ankle deep or more),
	 *  bare rock at the falls and on faces too steep for soil, river gravel along the water's edge, damp soil just above
	 *  it, grass in the open meadows (where scatter.ts plants it), bare soil around them, leaf litter under the trees. */
	private surfaceAt(x: number, z: number): Surface {
		const depth = this.depthAt(x, z);
		if (depth > 0.3) return 'wade';
		if (depth > 0.03) return 'splash';
		if (rockiness(x, z) > 0.4 || this.terrain.normalAt(x, z)[1] < 0.68) return 'rock';
		const edge = bankDistance(x, z);
		if (edge < 0.95) return 'gravel';
		if (edge < 2.2 && this.terrain.heightAt(x, z) - surfaceLevel(x, z) < 0.22) return 'mud';
		const open = meadow(x, z);
		if (open > 0.45) return 'grass';
		return open > 0.15 || edge < 3 ? 'dirt' : 'leaves';
	}

	private walk(dt: number): void {
		const turn = 1 - Math.exp(-dt * 22);
		this.yaw += (this.wantYaw - this.yaw) * turn;
		this.pitch += (this.wantPitch - this.pitch) * turn;
		const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), feet = this.feet;
		const depth = this.depthAt(feet[0], feet[2]);

		// What the keys ask for, as a velocity over the ground: slower crouched, in water, and in the thickets at the valley's edge.
		const wl = Math.hypot(this.wish[0], this.wish[2]), k = wl > 1 ? 1 / wl : 1;
		let pace = this.crouch ? 1.1 : this.run ? RUN_SPEED : WALK_SPEED;
		pace *= 1 - 0.62 * smoothstep(0.05, 0.8, depth);
		pace *= 1 - 0.7 * smoothstep(WALK_THICKET, WALK_REACH, bankDistance(feet[0], feet[2]));
		const wantX = (cy * this.wish[0] - sy * this.wish[2]) * k * pace, wantZ = (-sy * this.wish[0] - cy * this.wish[2]) * k * pace;
		// Inertia: quick to answer on the ground, slow in the air and sluggish in water.
		const ease = 1 - Math.exp(-dt * (this.grounded ? 9 - 4 * smoothstep(0.1, 0.8, depth) : 1.5));
		this.velocity[0] += (wantX - this.velocity[0]) * ease;
		this.velocity[2] += (wantZ - this.velocity[2]) * ease;
		// On a face too steep to stand on (reached by a jump, or by falling): no footing, the walker slides off it.
		const normal = this.terrain.normalAt(feet[0], feet[2]);
		const sliding = this.grounded && normal[1] < 0.66;
		if (sliding) {
			const flat = Math.hypot(normal[0], normal[2]);
			this.velocity[0] = mix(this.velocity[0], (normal[0] / flat) * 3.2, 1 - Math.exp(-dt * 8));
			this.velocity[2] = mix(this.velocity[2], (normal[2] / flat) * 3.2, 1 - Math.exp(-dt * 8));
		}

		// Move, around what is solid; where the way is barred, slide along it.
		const from: [number, number] = [feet[0], feet[2]];
		const to: [number, number] = [feet[0] + this.velocity[0] * dt, feet[2] + this.velocity[2] * dt];
		this.pushOut(to, 0.3);
		if (!this.canStand(to[0], to[1])) {
			if (this.canStand(to[0], from[1])) to[1] = from[1];
			else if (this.canStand(from[0], to[1])) to[0] = from[0];
			else { to[0] = from[0]; to[1] = from[1]; }
		}
		const moved = Math.hypot(to[0] - from[0], to[1] - from[1]);
		if (dt > 0) {
			// The speed really made (a wall takes it away), so that the stride and the bob stop with the walker.
			this.velocity[0] = mix(this.velocity[0], (to[0] - from[0]) / dt, 0.5);
			this.velocity[2] = mix(this.velocity[2], (to[1] - from[1]) / dt, 0.5);
		}
		feet[0] = to[0];
		feet[2] = to[1];

		// Up and down: on the ground the feet follow it; off it, gravity.
		const ground = this.terrain.heightAt(feet[0], feet[2]);
		if (this.grounded) {
			if (this.jump && depth < 0.5 && !this.crouch && !sliding) {
				this.fall = 4.3;
				this.grounded = false;
			} else if (ground < feet[1] - 0.35) this.grounded = false;        // walked off an edge
			else feet[1] += (ground - feet[1]) * (1 - Math.exp(-dt * 24));
		}
		if (!this.grounded) {
			this.fall -= 17 * dt;
			feet[1] += this.fall * dt;
			if (feet[1] <= ground) {
				feet[1] = ground;
				this.grounded = true;
				if (this.fall < -2.5) this.onStep?.(this.surfaceAt(feet[0], feet[2]), Math.min(1, -this.fall / 7), true);
				// The knees give on landing.
				this.lift -= Math.min(0.22, -this.fall * 0.03);
				this.fall = 0;
			}
		}
		this.jump = false;

		// Steps: every stride a foot comes down. The head rises and falls with them, a little; slower and softer in water.
		const speed = moved / Math.max(dt, 1e-4), wading = smoothstep(0.1, 0.6, depth);
		const strideLength = (this.run && !this.crouch ? 1.15 : 0.72) * (1 - 0.2 * wading);
		if (this.grounded) {
			const before = this.stride;
			this.stride += moved / strideLength;
			if (Math.floor(this.stride) !== Math.floor(before)) this.onStep?.(this.surfaceAt(feet[0], feet[2]), clamp(0.35 + speed / 6, 0, 1), false);
		}
		this.bob += (Math.min(1, speed / WALK_SPEED) * (this.grounded ? 1 : 0) - this.bob) * (1 - Math.exp(-dt * 6));
		const phase = this.stride * Math.PI * 2;
		const bobY = Math.sin(phase) * (0.028 + 0.02 * wading) * this.bob, bobSide = Math.sin(phase * 0.5) * 0.018 * this.bob;
		// Standing in a current, the body sways with it.
		const sway = wading * 0.012 * Math.sin(performance.now() * 0.0017);
		this.height += ((this.crouch ? CROUCH_HEIGHT : EYE_HEIGHT) - this.height) * (1 - Math.exp(-dt * 9));
		this.lift *= Math.exp(-dt * 7);
		this.eye[0] = feet[0] + cy * (bobSide + sway);
		this.eye[1] = feet[1] + this.height + bobY + this.lift;
		this.eye[2] = feet[2] - sy * (bobSide + sway);
		this.fov = 66;
	}

	/** Development: where the walker stands and on what. */
	walker(): { feet: Vec3; grounded: boolean; depth: number; surface: Surface; speed: number } {
		return { feet: [...this.feet], grounded: this.grounded, depth: this.depthAt(this.feet[0], this.feet[2]), surface: this.surfaceAt(this.feet[0], this.feet[2]), speed: Math.hypot(this.velocity[0], this.velocity[2]) };
	}

	/** Around the trees, not through them: moves the eye out of any trunk it is within `margin` of. */
	private avoidTrunks(margin: number): void {
		const trunks = this.trunks;
		for (let i = 0; i < trunks.length; i += 3) {
			const dx = this.eye[0] - trunks[i], dz = this.eye[2] - trunks[i + 1];
			if (dx > 3 || dx < -3 || dz > 3 || dz < -3) continue;
			const reach = trunks[i + 2] + margin, d = Math.hypot(dx, dz);
			if (d < reach && d > 1e-4 && this.eye[1] < this.terrain.heightAt(trunks[i], trunks[i + 1]) + 9) {
				// Eased near the edge, so the film glides around a trunk instead of bumping into it.
				const push = Math.min(1, (reach - d) / (margin * 0.5));
				this.eye[0] += (dx / d) * (reach - d) * push;
				this.eye[2] += (dz / d) * (reach - d) * push;
			}
		}
	}

	update(dt: number): void {
		if (this.hold) {
			const { eye, target } = this.hold;
			this.eye = [...eye];
			this.fov = this.hold.fov ?? 55;
			const dx = target[0] - eye[0], dy = target[1] - eye[1], dz = target[2] - eye[2];
			this.yaw = Math.atan2(-dx, -dz);
			this.pitch = Math.atan2(dy, Math.hypot(dx, dz));
			this.fade = 0;
		} else if (this.mode === 'walk') this.walk(dt);
		else if (this.mode === 'fly') this.fly(dt);
		else this.film(dt);
	}

	forward(): Vec3 {
		const cp = Math.cos(this.pitch);
		return [-Math.sin(this.yaw) * cp, Math.sin(this.pitch), -Math.cos(this.yaw) * cp];
	}

	view(): Mat4 {
		const f = this.forward();
		return lookAt(this.eye, [this.eye[0] + f[0], this.eye[1] + f[1], this.eye[2] + f[2]], [0, 1, 0]);
	}
}
