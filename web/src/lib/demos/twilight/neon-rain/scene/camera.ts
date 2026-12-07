// The camera. Left alone it makes a slow film of the street: a walk down the alley, a crane up the signs, a pass under
// the tracks as the train goes over, a low shot across the puddles. In free flight the viewer moves it: the keys push,
// the camera glides (velocity eases towards what is asked), and walls, the ground and the viaduct stop it. On foot
// ("walk") the eye stays 1.65 m over the ground; "fly" goes anywhere inside the district, roofs included. Either way
// the camera is a ball of 0.3 m (six times the near plane, so no wall is ever cut open by the lens), it cannot enter
// a building, and it cannot leave the map: the streets are closed by buildings, a hoarding and a gate, and behind
// those there is one last invisible box.

import type { Box } from './world';
import type { Physics } from './physics';
import type { Vec3 } from './timeline';

/** A moment of the film: when (seconds), where the camera is, what it looks at. */
type Key = [number, Vec3, Vec3];

/** The film is 126 seconds: three trains. The camera is under the viaduct, looking up, when the second passes. */
const FILM: Key[] = [
	[0, [0.5, 1.65, 70], [0.2, 2.6, 40]],
	[14, [-0.4, 1.6, 52], [0.6, 3.2, 24]],
	[24, [0.9, 1.7, 40], [-2.6, 1.4, 31]],
	[32, [0.6, 2.4, 33], [-1.0, 9, 14]],
	[42, [-0.3, 9.5, 27], [1.5, 16, 2]],
	[50, [-0.8, 5.0, 19], [0.6, 6.5, -6]],
	[58, [0.4, 1.9, 11], [3.0, 9.6, 0]],
	[66, [0.8, 1.5, 5], [-14, 3.0, -1.5]],
	[74, [-0.6, 0.42, -6.5], [0.3, 1.9, -30]],
	[86, [0.5, 0.5, -19], [-0.6, 2.8, -44]],
	[96, [0.9, 1.7, -32], [-2.7, 1.5, -41]],
	[106, [-0.5, 3.5, -46], [1.2, 14, -64]],
	[116, [0.2, 12, -56], [0.0, 4, -10]],
	[122, [0.4, 15, -30], [0.2, 3, 30]],
	[126, [0.5, 1.65, 70], [0.2, 2.6, 40]]
];
export const FILM_LENGTH = 126;

function catmull(p0: number, p1: number, p2: number, p3: number, t: number): number {
	return 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t * t * t);
}

/** Where the film's camera is at time t: eye and target. The last stretch is a cut back to the start (a fade hides it). */
export function filmAt(time: number): { eye: Vec3; target: Vec3; cut: number } {
	const t = ((time % FILM_LENGTH) + FILM_LENGTH) % FILM_LENGTH;
	let i = 0;
	while (i < FILM.length - 2 && FILM[i + 1][0] <= t) i++;
	const k = (j: number) => FILM[Math.max(0, Math.min(FILM.length - 1, j))];
	const u = (t - FILM[i][0]) / (FILM[i + 1][0] - FILM[i][0]);
	// The jump from the last shot to the first is a cut, not a flight: hold the ends.
	const last = i === FILM.length - 2;
	const a = k(i - 1), b = k(i), c = k(i + 1), d = last ? k(i + 1) : k(i + 2);
	const eye: Vec3 = [0, 0, 0], target: Vec3 = [0, 0, 0];
	for (let n = 0; n < 3; n++) {
		eye[n] = last ? b[1][n] : catmull(a[1][n], b[1][n], c[1][n], d[1][n], u);
		target[n] = last ? b[2][n] : catmull(a[2][n], b[2][n], c[2][n], d[2][n], u);
	}
	if (last) {
		// Drift on, then fade out and in on the first shot.
		eye[2] += u * 6; eye[1] -= u * 0.5;
	}
	// A walker's sway.
	eye[0] += Math.sin(time * 0.9) * 0.02; eye[1] += Math.sin(time * 1.8) * 0.012 + Math.sin(time * 0.31) * 0.03;
	const cut = last ? Math.min(1, u * 1.6) : t < 1.5 ? 1 - t / 1.5 : 0;
	return { eye, target, cut };
}

export type CameraMode = 'film' | 'walk' | 'fly';
/** The last resort: nothing, on foot or flying, gets out of this box. */
export const BOUNDS = { min: [-57.5, 0.3, -77.5] as Vec3, max: [57.5, 70, 77.5] as Vec3 };

export class Camera {
	mode: CameraMode = 'film';
	get free(): boolean { return this.mode !== 'film'; }
	eye: Vec3 = [0.5, 1.65, 70];
	yaw = 0;
	pitch = 0;
	/** Free flight: what the keys ask for (right, up, forward: -1..1), the speed in m/s, and whether to hurry. */
	wish: Vec3 = [0, 0, 0];
	/** On foot: the body (scene/physics.ts), running (Shift) and crouching (C or Ctrl). */
	physics: Physics | null = null;
	run = false;
	crouch = false;
	speed = 3;
	boost = false;
	fade = 0;
	#velocity: Vec3 = [0, 0, 0];
	#yawGoal = 0;
	#pitchGoal = 0;
	/** Looking around during the film: an offset that eases back to nothing. */
	#lookYaw = 0;
	#lookPitch = 0;
	#lookTime = -100;
	colliders: Box[] = [];

	setMode(mode: CameraMode): void {
		if (mode === this.mode) return;
		const was = this.mode;
		this.mode = mode;
		if (mode === 'walk') this.physics?.place(this.eye);
		if (was !== 'film') return;
		this.#velocity = [0, 0, 0];
		this.#yawGoal = this.yaw;
		this.#pitchGoal = this.pitch;
		this.#lookYaw = this.#lookPitch = 0;
		this.#collide();
	}
	place(eye: Vec3, yaw: number, pitch: number): void {
		this.mode = 'fly';
		this.eye = eye;
		this.physics?.place(eye);
		this.yaw = this.#yawGoal = yaw;
		this.pitch = this.#pitchGoal = pitch;
	}
	/** Turns the view (radians): the mouse, a finger. */
	look(dYaw: number, dPitch: number, now: number): void {
		if (this.free) {
			this.#yawGoal += dYaw;
			this.#pitchGoal = Math.max(-1.5, Math.min(1.5, this.#pitchGoal + dPitch));
		} else {
			this.#lookYaw = Math.max(-1.2, Math.min(1.2, this.#lookYaw + dYaw));
			this.#lookPitch = Math.max(-0.7, Math.min(0.9, this.#lookPitch + dPitch));
			this.#lookTime = now;
		}
	}
	/** On foot: jump (Space), and kick what lies in front (E). */
	jump(): void { if (this.mode === 'walk') this.physics?.jump(); }
	kick(): void { if (this.mode === 'walk') this.physics?.kick([Math.sin(this.yaw), 0, -Math.cos(this.yaw)]); }
	get forward(): Vec3 {
		const c = Math.cos(this.pitch);
		return [Math.sin(this.yaw) * c, Math.sin(this.pitch), -Math.cos(this.yaw) * c];
	}

	update(time: number, dt: number, now: number): void {
		if (!this.free) {
			const film = filmAt(time);
			const d: Vec3 = [film.target[0] - film.eye[0], film.target[1] - film.eye[1], film.target[2] - film.eye[2]];
			// Give the view back to the film a few seconds after the viewer lets go.
			if (now - this.#lookTime > 2.5) { const k = Math.exp(-dt * 0.9); this.#lookYaw *= k; this.#lookPitch *= k; }
			this.eye = film.eye;
			this.yaw = Math.atan2(d[0], -d[2]) + this.#lookYaw;
			this.pitch = Math.max(-1.5, Math.min(1.5, Math.atan2(d[1], Math.hypot(d[0], d[2])) + this.#lookPitch));
			this.fade = film.cut;
			return;
		}
		this.fade = 0;
		const ease = 1 - Math.exp(-dt * 14);
		this.yaw += (this.#yawGoal - this.yaw) * ease;
		this.pitch += (this.#pitchGoal - this.pitch) * ease;
		const f = this.forward, right: Vec3 = [Math.cos(this.yaw), 0, Math.sin(this.yaw)];
		if (this.mode === 'walk' && this.physics) {
			// On foot the body does the moving: the keys only say where it wants to go.
			let wx = right[0] * this.wish[0] + Math.sin(this.yaw) * this.wish[2], wz = right[2] * this.wish[0] - Math.cos(this.yaw) * this.wish[2];
			const l = Math.hypot(wx, wz);
			if (l > 1) { wx /= l; wz /= l; }
			this.physics.update(dt, [wx, wz], Math.min(7, this.speed * 0.85) * (this.run ? 1.7 : 1), this.crouch);
			this.eye = this.physics.eye;
			return;
		}
		// Flying: the keys push, the camera glides.
		const speed = this.speed * (this.boost ? 4 : 1);
		const want: Vec3 = [0, 0, 0];
		for (let k = 0; k < 3; k++) want[k] = (right[k] * this.wish[0] + f[k] * this.wish[2] + (k === 1 ? this.wish[1] : 0)) * speed;
		const glide = 1 - Math.exp(-dt * 5);
		for (let k = 0; k < 3; k++) {
			this.#velocity[k] += (want[k] - this.#velocity[k]) * glide;
			this.eye[k] += this.#velocity[k] * dt;
		}
		this.#collide();
	}

	/** Flying: pushes the eye (a ball of 0.3 m) out of the boxes it has entered, by the shortest way, and keeps it inside
	 *  the map. A few times: leaving one box may enter its neighbour. (On foot, scene/physics.ts does all of this.) */
	#collide(): void {
		const r = 0.3, e = this.eye;
		// (the map ends at the alley's last buildings, but for the one at each end that can be entered)
		const clamp = () => { for (let k = 0; k < 3; k++) { const reach = k === 2 && Math.abs(e[0]) < 3.2 && e[1] < 16 ? 7.2 : 0; e[k] = Math.max(BOUNDS.min[k] - reach, Math.min(BOUNDS.max[k] + reach, e[k])); } };
		for (let pass = 0; pass < 3; pass++) {
			clamp();
			let moved = false;
			for (const box of this.colliders) {
				if (e[0] < box.min[0] - r || e[0] > box.max[0] + r || e[1] < box.min[1] - r || e[1] > box.max[1] + r || e[2] < box.min[2] - r || e[2] > box.max[2] + r) continue;
				let best = Infinity, axis = 0, to = 0;
				for (let k = 0; k < 3; k++) {
					const lo = e[k] - (box.min[k] - r), hi = box.max[k] + r - e[k];
					if (hi < best) { best = hi; axis = k; to = box.max[k] + r; }
					// (nobody is pushed under the ground)
					if ((k !== 1 || box.min[1] > 0.6) && lo < best) { best = lo; axis = k; to = box.min[k] - r; }
				}
				e[axis] = to;
				this.#velocity[axis] = 0;
				moved = true;
			}
			if (!moved) break;
		}
		clamp();
	}
}
