// The camera: a diver drifting slowly around the lagoon, low over the sand and up across the coral, on a loop two and
// a half minutes long. Dragging turns the head; let go and it eases back to where the dive is looking.

import { add, clamp, cross, normalize, scale, sub, type Vec3 } from '../math';
import { height, reef, seabedAt, type Seabed } from './terrain';
import { obstacles } from './obstacles';

const LOOP_SECONDS = 150;

/** Where the dive is at time t (it loops every LOOP_SECONDS). */
export function eyeAt(t: number): Vec3 {
	const a = (t / LOOP_SECONDS) * Math.PI * 2;
	const r = 9.4 + 2.7 * Math.sin(3 * a + 0.5) + 1.3 * Math.sin(5 * a + 2.0);
	const x = Math.cos(a) * r, z = Math.sin(a) * r;
	// The ground under the diver, smoothed, and more clearance over the reef, where the corals stand tall.
	let ground = 0, mask = 0;
	const taps: [number, number][] = [[0, 0], [1.6, 0], [-1.6, 0], [0, 1.6], [0, -1.6], [3, 3], [-3, 3], [3, -3], [-3, -3]];
	for (const [dx, dz] of taps) {
		ground += height(x + dx, z + dz);
		mask += reef(x + dx, z + dz)[0];
	}
	ground /= taps.length;
	mask /= taps.length;
	const y = ground + 1.45 + 1.3 * mask + 0.7 * (0.5 + 0.5 * Math.sin(2 * a + 1.3)) + 0.06 * Math.sin(t * 0.9);
	return [x, Math.min(y, -1.5), z];
}

/** Points along the dive (x, z), a metre or so apart: nothing tall should be planted on them. */
export function divePath(): [number, number][] {
	const points: [number, number][] = [];
	for (let t = 0; t < LOOP_SECONDS; t += 0.75) {
		const [x, , z] = eyeAt(t);
		points.push([x, z]);
	}
	return points;
}

export interface View {
	eye: Vec3;
	forward: Vec3;
	up: Vec3;
}

/** The free camera's physics run at this fixed rate, whatever the display's; frames interpolate between steps. */
const STEP = 1 / 120;
/** How near the lens may come to the seabed, and to the surface (m). */
const CLEARANCE = 0.45, CEILING = -0.4;

export class Camera {
	/** The head's turn away from the path, in radians, set by dragging. */
	yaw = 0;
	pitch = 0;
	#heldUntil = 0;

	// -- the free camera ------------------------------------------------------------------------------------------------
	/** True while the viewer flies the camera; false on the guided dive. */
	free = false;
	/** What the viewer asks for: x strafe, y rise, z forward (each -1..1), and whether to hurry. */
	readonly wish: Vec3 = [0, 0, 0];
	boost = false;
	/** Cruising speed (m/s); the wheel changes it. */
	speed = 2.2;
	/** How far away the thing in the middle of the picture is (m): what the lens focuses on. */
	focus = 2.4;
	/** Called when the diver, skimming the bottom, touches it: on what, how hard (0..1), and whether it is a bump (coming
	 *  down onto it) rather than a brush (a fin or a hand dragging along it). Not while swimming clear of it. */
	onContact: ((seabed: Seabed, strength: number, bump: boolean) => void) | null = null;
	#touching = false;
	#brushed = 0;
	#position: Vec3 = [0, -5, 0];
	#previous: Vec3 = [0, -5, 0];
	#velocity: Vec3 = [0, 0, 0];
	#freeYaw = 0;
	#freePitch = 0;
	#pending = 0;
	#last: View | null = null;

	/** Turns the head by (dx, dy) radians: an offset from the dive's heading, or the free camera's own. */
	look(dx: number, dy: number, now: number): void {
		if (this.free) {
			this.#freeYaw += dx;
			this.#freePitch = clamp(this.#freePitch + dy, -1.5, 1.5);
			return;
		}
		this.yaw = clamp(this.yaw + dx, -2.6, 2.6);
		this.pitch = clamp(this.pitch + dy, -1.1, 1.1);
		this.#heldUntil = now + 3.5;
	}

	/** Switches between the dive and free flight. Free flight starts where the dive is, looking the same way. */
	setFree(free: boolean): void {
		if (free === this.free) return;
		if (free && this.#last) {
			const { eye, forward } = this.#last;
			this.#position = [...eye];
			this.#previous = [...eye];
			this.#velocity = [0, 0, 0];
			this.#freeYaw = Math.atan2(forward[2], forward[0]);
			this.#freePitch = Math.asin(clamp(forward[1], -1, 1));
		}
		this.free = free;
		this.yaw = this.pitch = 0;
	}

	/** Puts the free camera somewhere, looking some way (for screenshots: ?reef-free=x,y,z,yaw,pitch). */
	place(position: Vec3, yaw: number, pitch: number): void {
		this.free = true;
		this.#position = [...position];
		this.#previous = [...position];
		this.#velocity = [0, 0, 0];
		this.#freeYaw = yaw;
		this.#freePitch = pitch;
	}

	/** One fixed step of free flight. */
	#step(h: number): void {
		const cp = Math.cos(this.#freePitch), forward: Vec3 = [Math.cos(this.#freeYaw) * cp, Math.sin(this.#freePitch), Math.sin(this.#freeYaw) * cp];
		const right = normalize(cross(forward, [0, 1, 0]));
		const [strafe, rise, ahead] = this.wish;
		const reach = Math.hypot(strafe, rise, ahead), pace = this.speed * (this.boost ? 3.5 : 1) / Math.max(1, reach);
		const want: Vec3 = [
			(forward[0] * ahead + right[0] * strafe) * pace,
			(forward[1] * ahead + rise) * pace,
			(forward[2] * ahead + right[2] * strafe) * pace
		];
		// Water is thick: the velocity eases toward what is asked, quickly but without a jolt. The blend is the exact
		// solution of that easing over the step, so it behaves the same at any step length.
		const blend = 1 - Math.exp(-h * 5.5);
		const v = this.#velocity, p = this.#position;
		for (let i = 0; i < 3; i++) {
			v[i] += (want[i] - v[i]) * blend;
			p[i] += v[i] * h;
		}
		// The seabed pushes back softly: the nearer, the harder, like the cushion of water under a hand.
		const ground = Math.max(height(p[0], p[2]), height(p[0] + v[0] * 0.25, p[2] + v[2] * 0.25)) + CLEARANCE;
		this.#contact(p, v, ground, h);
		if (p[1] < ground) {
			p[1] += (ground - p[1]) * (1 - Math.exp(-h * 14));
			v[1] = Math.max(v[1], 0);
		}
		// So do the wreck, the ruins and the pier: each is a ball (or a row of them) that eases the camera out.
		for (const o of obstacles) {
			const dx = p[0] - o.x, dy = p[1] - o.y, dz = p[2] - o.z, d = Math.hypot(dx, dy, dz), reach = o.radius + 0.35;
			if (d >= reach || d < 1e-4) continue;
			const push = ((reach - d) / d) * (1 - Math.exp(-h * 14));
			p[0] += dx * push; p[1] += dy * push; p[2] += dz * push;
			// (and takes away the speed that was carrying it in)
			const into = (v[0] * dx + v[1] * dy + v[2] * dz) / d;
			if (into < 0) { v[0] -= (dx / d) * into; v[1] -= (dy / d) * into; v[2] -= (dz / d) * into; }
		}
		// The surface is the ceiling, and the reef has an edge.
		if (p[1] > CEILING) { p[1] = CEILING; v[1] = Math.min(v[1], 0); }
		const edge = 36;                                          // (the seabed that exists ends at 56 m: keep its edge out of sight)
		for (const i of [0, 2]) if (Math.abs(p[i]) > edge) { p[i] = Math.sign(p[i]) * edge; v[i] = 0; }
	}

	/**
	 * The diver's body is lower than the lens: pressed down to the cushion over the seabed, it touches the bottom. Coming
	 * down onto it is a bump; dragging along it, a fin or a hand brushes it about every 0.6 m (a kick's length).
	 */
	#contact(p: Vec3, v: Vec3, ground: number, h: number): void {
		const touching = p[1] < ground + 0.05;
		const along = Math.hypot(v[0], v[2]);
		if (touching && !this.#touching && v[1] < -0.45) {
			this.onContact?.(seabedAt(p[0], p[2]), clamp(-v[1] / 2.5, 0, 1), true);
			this.#brushed = 0;
		} else if (touching && along > 0.25) {
			this.#brushed += along * h;
			if (this.#brushed > 0.6) {
				this.#brushed = 0;
				this.onContact?.(seabedAt(p[0], p[2]), clamp(along / 4, 0.15, 1), false);
			}
		}
		if (!touching) this.#brushed = 0.45;          // (the first touch after swimming free comes soon)
		this.#touching = touching;
	}

	view(t: number, now: number, dt: number): View {
		if (this.free) {
			// Fixed steps, however long the frame took; what is drawn lies between the last two.
			this.#pending = Math.min(this.#pending + dt, 0.25);
			while (this.#pending >= STEP) {
				this.#previous = [...this.#position];
				this.#step(STEP);
				this.#pending -= STEP;
			}
			const a = this.#pending / STEP, p = this.#position, q = this.#previous;
			const eye: Vec3 = [q[0] + (p[0] - q[0]) * a, q[1] + (p[1] - q[1]) * a, q[2] + (p[2] - q[2]) * a];
			const cp = Math.cos(this.#freePitch), forward: Vec3 = [Math.cos(this.#freeYaw) * cp, Math.sin(this.#freePitch), Math.sin(this.#freeYaw) * cp];
			const right = normalize(cross(forward, [0, 1, 0]));
			this.#autofocus(eye, forward, dt);
			return (this.#last = { eye, forward, up: cross(right, forward) });
		}
		if (now > this.#heldUntil) {
			const ease = Math.exp(-dt * 0.9);
			this.yaw *= ease;
			this.pitch *= ease;
		}
		this.focus += (2.4 - this.focus) * (1 - Math.exp(-dt * 2));
		const eye = eyeAt(t);
		// Look where the dive is going: a point further along the path, a little above eye level, toward the light.
		const ahead = eyeAt(t + 9);
		let forward = normalize(add(sub(ahead, eye), [0, 0.12 + 0.2 * Math.sin(t * 0.045), 0]));
		// The slow sway of a body under water.
		const roll = 0.025 * Math.sin(t * 0.37);
		const flat = normalize([forward[0], 0, forward[2]]);
		const basePitch = Math.asin(clamp(forward[1], -1, 1)) + this.pitch;
		const baseYaw = Math.atan2(flat[2], flat[0]) + this.yaw;
		const pitch = clamp(basePitch, -1.45, 1.45);
		forward = [Math.cos(baseYaw) * Math.cos(pitch), Math.sin(pitch), Math.sin(baseYaw) * Math.cos(pitch)];
		const right = normalize(cross(forward, [0, 1, 0]));
		const up = normalize(add(cross(right, forward), scale(right, roll)));
		return (this.#last = { eye, forward, up });
	}

	/**
	 * Focuses on what is in the middle of the picture: the distance along the line of sight to the seabed (the reef's
	 * own shape; a coral standing on it is a little nearer, which a lens stopped down for a dive forgives).
	 */
	#autofocus(eye: Vec3, forward: Vec3, dt: number): void {
		let hit = 14;
		for (let d = 0.4; d < 14; d *= 1.18) {
			const y = eye[1] + forward[1] * d;
			if (y < height(eye[0] + forward[0] * d, eye[2] + forward[2] * d) + 0.25) { hit = d; break; }
		}
		// A lens does not snap: it pulls focus.
		this.focus += (clamp(hit, 0.5, 14) - this.focus) * (1 - Math.exp(-dt * 4));
	}
}
