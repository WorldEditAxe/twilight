// What makes the street push back. Two small simulations, stepped at 120 Hz whatever the frame rate:
//
//   the walker   a capsule 0.3 m in radius and 1.75 m tall (1.1 m crouched) with gravity, acceleration on the ground and
//                a little control in the air, a jump of half a metre (forgiving: it still works a moment after walking
//                off an edge, and a press a moment before landing counts), steps of up to 0.35 m climbed without
//                jumping, walls slid along rather than stuck to, ramps, and anything with a top stood upon;
//   the litter   rigid bodies for what lies loose. Boxes (cartons, crates, cones, bicycles, scooters, umbrella stands) are
//                oriented boxes with full rotation: mass, an inertia tensor, angular velocity; they touch the world at
//                points (their corners, mostly), and at each point an impulse stops them sinking in, with friction and
//                a little bounce. That is enough for a box to tumble, a bicycle to topple, and a few boxes to stay
//                stacked. Bags, cans and bottles are spheres. All of it sleeps when still, and reports what it hits.
//
// Everything static is an axis-aligned box (the buildings, the furniture) or a ramp; that is all a street needs.

import { ALLEY, type Box } from './world';
import type { Vec3 } from './timeline';

/** A slope: over the box's footprint the ground rises along `axis` (0: x, 2: z) from `from` to `to` metres. */
export interface Ramp { min: Vec3; max: Vec3; axis: 0 | 2; from: number; to: number; surface?: Surface }

/** What a foot comes down on: the wet road and its puddles, the concrete of the gutters and yards, the steps of a
 *  stoop, a manhole cover, a drain grating, sheet metal, a shop's tiles or boards, a plastic crate, a carton, an office's
 *  carpet, a flat's tatami. */
export type Surface = 'asphalt' | 'puddle' | 'concrete' | 'stairs' | 'manhole' | 'grate' | 'metal' | 'tile' | 'wood' | 'plastic' | 'cardboard' | 'carpet' | 'tatami';
/** A loose thing stood on sounds as what it is made of. */
const BODY_SURFACE: Record<Sound, Surface> = { soft: 'cardboard', box: 'cardboard', plastic: 'plastic', metal: 'metal', can: 'metal', glass: 'tile' };
export type Sound = 'soft' | 'box' | 'plastic' | 'metal' | 'can' | 'glass';

export interface Body {
	/** The instance it moves, and that instance's matrix about the body's centre, before the body's own rotation. */
	instance: number;
	base: number[];
	/** 'ball': a sphere of `radius`. 'box': an oriented box of half sizes `half`. */
	shape: 'ball' | 'box';
	radius: number;
	half: Vec3;
	mass: number;
	/** 1 / the moments of inertia about the body's own axes. */
	invInertia: Vec3;
	sound: Sound;
	pos: Vec3;
	vel: Vec3;
	/** Angular velocity (world), and the orientation as the rows of a 3x3 rotation. */
	spin: Vec3;
	rot: number[];
	asleep: boolean;
	still: number;
	/** Seconds since it last made a noise (things pressed together do not chatter). */
	quiet: number;
	/** The static boxes near where it last looked (looked up again when it has moved a metre). */
	near?: Box[];
	nearAt?: Vec3;
	/** Where it was when it last moved a hand's breadth, and for how long it has not. */
	anchor?: Vec3;
	idle?: number;
}

/** A point where a body touches something: `n` points out of the other thing, into the body. */
interface Contact { a: Body; b: Body | null; p: Vec3; n: Vec3; depth: number; impulse: number; friction: number }

export interface PhysicsEvents {
	step?: (surface: Surface, strength: number, at: Vec3) => void;
	land?: (surface: Surface, strength: number, at: Vec3) => void;
	impact?: (sound: Sound, at: Vec3, strength: number) => void;
	splash?: (at: Vec3, strength: number) => void;
}

const GRAVITY = 22, RADIUS = 0.3, STAND = 1.75, CROUCH = 1.1, STEP = 0.35, JUMP = Math.sqrt(2 * GRAVITY * 0.52);
const H = 1 / 120;

export class Physics {
	statics: Box[] = [];
	ramps: Ramp[] = [];
	/** Interiors: inside, the floor is the box's min y + 0.2 and is tiled. */
	rooms: (Box & { kind: number; surface?: Surface })[] = [];
	/** Manhole covers and drain gratings in the street (centres). */
	metal: Vec3[] = [];
	grates: Vec3[] = [];
	bodies: Body[] = [];
	bounds: Box = { min: [-57.5, 0, -77.5], max: [57.5, 70, 77.5] };
	events: PhysicsEvents = {};
	/** The noise the road's puddles are drawn from (the red channel of the shader's noise texture), to know where they are. */
	noise: Uint8Array | null = null;

	// The walker: feet position, velocity.
	feet: Vec3 = [0, 0, 0];
	velocity: Vec3 = [0, 0, 0];
	grounded = false;
	crouched = false;
	/** How far the eye is over the feet (eases between standing and crouching), and the dip after a landing. */
	eyeHeight = 1.65;
	dip = 0;
	#dipSpeed = 0;
	#coyote = 0;
	#buffer = 0;
	#stride = 0;
	#rest = 0;
	/** Instance matrices that changed this step: the renderer copies them (index list). */
	moved = new Set<number>();

	get height(): number { return this.crouched ? CROUCH : STAND; }

	/** Puts the walker at an eye position. */
	place(eye: Vec3): void {
		this.feet = [eye[0], Math.max(this.ground(eye[0], eye[2], eye[1]), eye[1] - 1.65), eye[2]];
		this.velocity = [0, 0, 0];
		this.eyeHeight = 1.65;
		this.dip = 0;
	}
	get eye(): Vec3 { return [this.feet[0], this.feet[1] + this.eyeHeight - this.dip, this.feet[2]]; }

	jump(): void { this.#buffer = 0.13; }

	/** A kick: the same blow (about 70 kg m/s) to whatever is within reach in front, low down. Light things fly, heavy
	 *  ones lurch: the change of velocity is the impulse over the mass. */
	kick(dir: Vec3): boolean {
		let hit = false;
		for (const b of this.bodies) {
			const at = this.#nearest(b, [this.feet[0], this.feet[1] + 0.35, this.feet[2]]);
			const dx = at[0] - this.feet[0], dz = at[2] - this.feet[2], d = Math.hypot(dx, dz);
			if (d > 1.1 || Math.abs(at[1] - this.feet[1] - 0.35) > 0.7 || dx * dir[0] + dz * dir[2] < 0.35 * d) continue;
			const blow = Math.min(70, b.mass * 8);                                       // (a can does not leave at Mach 2)
			this.#impulse(b, [dir[0] * blow, 0.3 * blow, dir[2] * blow], at);
			this.#sound(b, Math.min(1, 0.5 + b.mass / 40));
			hit = true;
		}
		return hit;
	}

	// -- the ground ---------------------------------------------------------------------------------------------------

	/** The base floor at (x, z): the street, a shop's floor, a ramp. */
	floor(x: number, z: number): number {
		let y = 0;
		for (const r of this.rooms) if (x > r.min[0] && x < r.max[0] && z > r.min[2] && z < r.max[2]) y = r.min[1] + 0.2;
		for (const r of this.ramps) {
			if (x < r.min[0] || x > r.max[0] || z < r.min[2] || z > r.max[2]) continue;
			const t = (r.axis === 0 ? x - r.min[0] : z - r.min[2]) / (r.max[r.axis] - r.min[r.axis]);
			y = Math.max(y, r.from + (r.to - r.from) * t);
		}
		return y;
	}
	/** The highest thing to stand on under a footprint at (x, z) that is not above `below`. */
	ground(x: number, z: number, below: number): number {
		let y = this.floor(x, z);
		const r = RADIUS * 0.7;
		for (const b of this.statics) {
			if (b.max[1] > below || b.max[1] <= y || x < b.min[0] - r || x > b.max[0] + r || z < b.min[2] - r || z > b.max[2] + r) continue;
			y = b.max[1];
		}
		// A loose box that lies flat and is heavy enough to take a person is ground too.
		for (const b of this.bodies) {
			if (b.shape !== 'box' || b.mass < 1.4 || Math.abs(b.pos[0] - x) > 2 || Math.abs(b.pos[2] - z) > 2) continue;
			const top = this.#top(b, x, z);
			if (top !== null && top <= below && top > y) y = top;
		}
		return y;
	}
	/** Is there standing water at (x, z)? The same noise, the same thresholds as the road's shader. */
	puddle(x: number, z: number): boolean {
		const n = this.noise;
		if (!n || this.floor(x, z) > 0.01) return false;
		const sample = (u: number, v: number) => {
			const fx = (((u % 1) + 1) % 1) * 256 - 0.5, fy = (((v % 1) + 1) % 1) * 256 - 0.5;
			const x0 = Math.floor(fx), y0 = Math.floor(fy), tx = fx - x0, ty = fy - y0;
			const at = (i: number, j: number) => n[((((j % 256) + 256) % 256) * 256 + (((i % 256) + 256) % 256)) * 4] / 255;
			return (at(x0, y0) * (1 - tx) + at(x0 + 1, y0) * tx) * (1 - ty) + (at(x0, y0 + 1) * (1 - tx) + at(x0 + 1, y0 + 1) * tx) * ty;
		};
		const low = sample(x * 0.021, z * 0.021) * 0.65 + sample(x * 0.057 + 0.37, z * 0.057 + 0.37) * 0.35;
		const ax = Math.abs(x), edge = Math.min(1, Math.max(0, (ax - 1.2) / 1.4));
		const lane = Math.abs(z) > 4.5 && ax <= 3.2 ? 0.1 * edge * edge * (3 - 2 * edge) : 0;
		return low + lane > 0.565;
	}
	/** What is underfoot at (x, z) for feet at height y: the top of whatever is stood on (a prop, a loose box, a ramp),
	 *  else the floor: a shop's, or the street's by where on it (the same places the ground's mesh is made of). */
	surface(x: number, z: number, y: number): Surface {
		if (y > this.floor(x, z) + 0.04) {
			const r = RADIUS;
			for (const b of this.statics) {
				if (Math.abs(b.max[1] - y) > 0.03 || x < b.min[0] - r || x > b.max[0] + r || z < b.min[2] - r || z > b.max[2] + r) continue;
				if (b.surface) return b.surface;
				break;                                    // (a fitting in a shop: its floor's)
			}
			for (const b of this.bodies) {
				if (b.shape !== 'box' || Math.abs(b.pos[0] - x) > 2 || Math.abs(b.pos[2] - z) > 2) continue;
				const top = this.#top(b, x, z);
				if (top !== null && Math.abs(top - y) < 0.05) return BODY_SURFACE[b.sound];
			}
		}
		for (const r of this.ramps) if (x >= r.min[0] && x <= r.max[0] && z >= r.min[2] && z <= r.max[2]) return r.surface ?? 'concrete';
		for (const r of this.rooms) if (x > r.min[0] && x < r.max[0] && z > r.min[2] && z < r.max[2]) return r.surface ?? (r.kind === 1 ? 'wood' : 'tile');
		if (y > 0.05) return 'concrete';
		for (const m of this.metal) if (Math.hypot(x - m[0], z - m[2]) < 0.36) return 'manhole';
		for (const g of this.grates) if (Math.abs(x - g[0]) < 0.27 && Math.abs(z - g[2]) < 0.24) return 'grate';
		const ax = Math.abs(x), az = Math.abs(z);
		const alley = az >= ALLEY.cross && ax <= ALLEY.half, cross = az < ALLEY.cross && ax <= ALLEY.crossLength;
		// The gutters along the alley's walls are concrete; beyond the asphalt of the two streets, the yards are too.
		if (alley ? ax > ALLEY.half - 0.32 : !cross) return 'concrete';
		return this.puddle(x, z) ? 'puddle' : 'asphalt';
	}

	// -- the walker -----------------------------------------------------------------------------------------------------

	/** Advances the world by dt. `wish`: where the walker wants to go on the ground (x, z; length up to 1), at `speed` m/s. */
	update(dt: number, wish: [number, number], speed: number, crouch: boolean): void {
		this.#rest += Math.min(dt, 0.1);
		while (this.#rest >= H) {
			this.#rest -= H;
			this.#walk(H, wish, speed, crouch);
			this.#litter(H);
		}
	}

	/** Would a capsule of `height` standing at (x, y, z) be inside something? */
	#blocked(x: number, y: number, z: number, height: number): Box | null {
		for (const b of this.statics) {
			if (x < b.min[0] - RADIUS || x > b.max[0] + RADIUS || z < b.min[2] - RADIUS || z > b.max[2] + RADIUS) continue;
			if (b.max[1] <= y + 0.01 || b.min[1] >= y + height) continue;
			return b;
		}
		return null;
	}

	#walk(dt: number, wish: [number, number], speed: number, crouch: boolean): void {
		const p = this.feet, v = this.velocity;
		// Standing up again needs the room to.
		if (crouch) this.crouched = true;
		else if (this.crouched && !this.#blocked(p[0], p[1], p[2], STAND)) this.crouched = false;
		const top = this.crouched ? speed * 0.45 : speed;
		// On the ground the feet grip: velocity goes to what is wished, fast. In the air there is only a nudge.
		const rate = this.grounded ? 45 : 7;
		for (const k of [0, 2] as const) {
			const want = wish[k === 0 ? 0 : 1] * top, change = want - v[k];
			if (this.grounded || Math.abs(want) > 0.01) v[k] += Math.sign(change) * Math.min(Math.abs(change), rate * dt * (this.grounded ? 1 : Math.abs(wish[k === 0 ? 0 : 1]) + 0.2));
		}
		this.#coyote = this.grounded ? 0.12 : this.#coyote - dt;
		this.#buffer -= dt;
		if (this.#buffer > 0 && this.#coyote > 0 && !this.crouched) {
			v[1] = JUMP;
			this.grounded = false;
			this.#coyote = this.#buffer = 0;
		}
		v[1] -= GRAVITY * dt;

		// Sideways, one axis at a time: what is hit on one axis leaves the other free (sliding along walls).
		const height = this.height;
		for (const k of [0, 2] as const) {
			if (!v[k]) continue;
			const before = p[k];
			// (the map ends at the alley's last buildings, but for the one at each end that can be entered)
			const reach = k === 2 && Math.abs(p[0]) < 3.2 ? 7.2 : 0;
			p[k] = Math.max(this.bounds.min[k] - reach, Math.min(this.bounds.max[k] + reach, p[k] + v[k] * dt));
			const box = this.#blocked(p[0], p[1], p[2], height);
			if (!box) continue;
			// A low enough obstacle is a step: up onto it, if there is room there. (In the air, only a lip.)
			const rise = box.max[1] - p[1];
			if (rise <= (this.grounded ? STEP : 0.16) && !this.#blocked(p[0], box.max[1], p[2], height)) {
				if (this.grounded) this.dip = Math.min(0.12, this.dip + rise * 0.6);
				// Up a stair or onto a kerb: a foot comes down on it, whatever the stride (once: not again while the body settles).
				if (this.grounded && rise > 0.05 && this.#stride > 0.3) this.#footfall(p[0], p[2], box.max[1]);
				p[1] = box.max[1];
				if (v[1] < 0) v[1] = 0;
				this.grounded = true;
				continue;
			}
			p[k] = v[k] > 0 ? Math.min(before, box.min[k] - RADIUS - 1e-4) : Math.max(before, box.max[k] + RADIUS + 1e-4);
			if (this.#blocked(p[0], p[1], p[2], height)) p[k] = before;
			v[k] = 0;
		}

		// Up and down.
		const from = p[1];
		p[1] += v[1] * dt;
		if (v[1] > 0) {
			const box = this.#blocked(p[0], p[1], p[2], height);
			if (box && box.min[1] >= from + height - 0.02) { p[1] = box.min[1] - height; v[1] = 0; }      // a ceiling
		}
		const ground = this.ground(p[0], p[2], from + 0.02);
		const wasGrounded = this.grounded;
		if (p[1] <= ground || (wasGrounded && v[1] <= 0 && p[1] - ground < 0.3)) {
			// Landed (or walking down a ramp or a step: the feet stay on it).
			if (!wasGrounded || v[1] < -5) {
				const hard = Math.min(1, -v[1] / 9);
				if (hard > 0.25) {
					this.#dipSpeed = hard * 1.6;
					const surface = this.surface(p[0], p[2], ground);
					this.events.land?.(surface, hard, [p[0], ground, p[2]]);
					if (surface === 'puddle') this.events.splash?.([p[0], ground, p[2]], hard);
				}
			}
			// Down a stair: the foot that comes down on the lower step is heard too.
			else if (from - ground > 0.08 && this.#stride > 0.3) this.#footfall(p[0], p[2], ground);
			p[1] = ground;
			v[1] = 0;
			this.grounded = true;
		} else this.grounded = false;

		// The eye: crouching, and the knees giving on a landing.
		const eye = this.crouched ? 1.0 : 1.65;
		this.eyeHeight += (eye - this.eyeHeight) * Math.min(1, dt * 12);
		this.dip += this.#dipSpeed * dt;
		this.#dipSpeed += (-this.dip * 260 - this.#dipSpeed * 22) * dt;
		if (Math.abs(this.dip) < 1e-4 && Math.abs(this.#dipSpeed) < 1e-3) this.dip = this.#dipSpeed = 0;

		// Footsteps: one every 0.75 m of ground covered.
		if (this.grounded) {
			this.#stride += Math.hypot(v[0], v[2]) * dt;
			if (this.#stride > (this.crouched ? 0.55 : 0.75)) this.#footfall(p[0], p[2], p[1]);
		}
	}

	/** A foot comes down at (x, z) on ground at height y: a step on what is there, as hard as the walker is going. */
	#footfall(x: number, z: number, y: number): void {
		this.#stride = 0;
		const surface = this.surface(x, z, y), v = this.velocity;
		this.events.step?.(surface, Math.min(1, Math.hypot(v[0], v[2]) / 5), [x, y, z]);
		if (surface === 'puddle') this.events.splash?.([x, y, z], 0.35);
	}

	// -- loose things -----------------------------------------------------------------------------------------------------

	/** The corners of a box body, in the world. */
	#corners(b: Body): Vec3[] {
		const r = b.rot, h = b.half, out: Vec3[] = [];
		for (let c = 0; c < 8; c++) {
			const x = c & 1 ? h[0] : -h[0], y = c & 2 ? h[1] : -h[1], z = c & 4 ? h[2] : -h[2];
			out.push([b.pos[0] + r[0] * x + r[1] * y + r[2] * z, b.pos[1] + r[3] * x + r[4] * y + r[5] * z, b.pos[2] + r[6] * x + r[7] * y + r[8] * z]);
		}
		return out;
	}
	/** Corners, edge middles and face middles of a box body, in the world (26 points). */
	#samples(b: Body): Vec3[] {
		const h = b.half, out: Vec3[] = [];
		for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) for (let z = -1; z <= 1; z++) if (x || y || z) out.push(this.#world(b, [x * h[0], y * h[1], z * h[2]]));
		return out;
	}
	/** A world point in a box body's own frame. */
	#local(b: Body, p: Vec3): Vec3 {
		const r = b.rot, d = [p[0] - b.pos[0], p[1] - b.pos[1], p[2] - b.pos[2]];
		return [r[0] * d[0] + r[3] * d[1] + r[6] * d[2], r[1] * d[0] + r[4] * d[1] + r[7] * d[2], r[2] * d[0] + r[5] * d[1] + r[8] * d[2]];
	}
	#world(b: Body, l: Vec3): Vec3 {
		const r = b.rot;
		return [b.pos[0] + r[0] * l[0] + r[1] * l[1] + r[2] * l[2], b.pos[1] + r[3] * l[0] + r[4] * l[1] + r[5] * l[2], b.pos[2] + r[6] * l[0] + r[7] * l[1] + r[8] * l[2]];
	}
	/** The point of a body nearest to `p`. */
	#nearest(b: Body, p: Vec3): Vec3 {
		if (b.shape === 'ball') {
			const d: Vec3 = [p[0] - b.pos[0], p[1] - b.pos[1], p[2] - b.pos[2]], l = Math.hypot(...d) || 1, k = Math.min(1, b.radius / l);
			return [b.pos[0] + d[0] * k, b.pos[1] + d[1] * k, b.pos[2] + d[2] * k];
		}
		const l = this.#local(b, p);
		for (let k = 0; k < 3; k++) l[k] = Math.max(-b.half[k], Math.min(b.half[k], l[k]));
		return this.#world(b, l);
	}
	/** The height of a box body's top face over (x, z), when it lies flat enough to stand on and (x, z) is over it. */
	#top(b: Body, x: number, z: number): number | null {
		const r = b.rot;
		for (let axis = 0; axis < 3; axis++) {
			const up = r[3 + axis];                              // how much this axis of the box points up
			if (Math.abs(up) < 0.96) continue;
			const l = this.#local(b, [x, b.pos[1], z]);
			for (let k = 0; k < 3; k++) if (k !== axis && Math.abs(l[k]) > b.half[k] + 0.12) return null;
			return b.pos[1] + b.half[axis];
		}
		return null;
	}
	/** The velocity of the point p of a body. */
	#velocityAt(b: Body, p: Vec3): Vec3 {
		const r = [p[0] - b.pos[0], p[1] - b.pos[1], p[2] - b.pos[2]], w = b.spin;
		return [b.vel[0] + w[1] * r[2] - w[2] * r[1], b.vel[1] + w[2] * r[0] - w[0] * r[2], b.vel[2] + w[0] * r[1] - w[1] * r[0]];
	}
	/** I^-1 (world) times a vector: into the body's frame, scaled by its inverse moments, and back. */
	#invInertia(b: Body, v: Vec3): Vec3 {
		const r = b.rot, i = b.invInertia;
		const l = [(r[0] * v[0] + r[3] * v[1] + r[6] * v[2]) * i[0], (r[1] * v[0] + r[4] * v[1] + r[7] * v[2]) * i[1], (r[2] * v[0] + r[5] * v[1] + r[8] * v[2]) * i[2]];
		return [r[0] * l[0] + r[1] * l[1] + r[2] * l[2], r[3] * l[0] + r[4] * l[1] + r[5] * l[2], r[6] * l[0] + r[7] * l[1] + r[8] * l[2]];
	}
	/** An impulse j at the point p: it changes the velocity by j / m and the spin by I^-1 (r x j). Wakes the body. */
	#impulse(b: Body, j: Vec3, p: Vec3): void {
		if (b.asleep) { b.asleep = false; b.still = 0; }
		const r = [p[0] - b.pos[0], p[1] - b.pos[1], p[2] - b.pos[2]];
		for (let k = 0; k < 3; k++) b.vel[k] += j[k] / b.mass;
		const turn = this.#invInertia(b, [r[1] * j[2] - r[2] * j[1], r[2] * j[0] - r[0] * j[2], r[0] * j[1] - r[1] * j[0]]);
		for (let k = 0; k < 3; k++) b.spin[k] += turn[k];
	}
	/** How much a unit impulse along n at p changes the body's velocity there, along n (the "effective mass" inverse). */
	#response(b: Body, p: Vec3, n: Vec3): number {
		const r = [p[0] - b.pos[0], p[1] - b.pos[1], p[2] - b.pos[2]];
		const c: Vec3 = [r[1] * n[2] - r[2] * n[1], r[2] * n[0] - r[0] * n[2], r[0] * n[1] - r[1] * n[0]];
		const t = this.#invInertia(b, c);
		return 1 / b.mass + (t[1] * r[2] - t[2] * r[1]) * n[0] + (t[2] * r[0] - t[0] * r[2]) * n[1] + (t[0] * r[1] - t[1] * r[0]) * n[2];
	}

	#sound(b: Body, strength: number): void {
		if (b.quiet < 0.14) return;
		b.quiet = 0;
		this.events.impact?.(b.sound, b.pos, strength);
	}
	/** Moves the walker back by (dx, dz), unless that would put it in a wall. */
	#giveWay(dx: number, dz: number): void {
		const p = this.feet;
		if (this.#blocked(p[0] + dx, p[1], p[2] + dz, this.height)) return;
		p[0] += dx;
		p[2] += dz;
	}

	#litter(dt: number): void {
		const feet = this.feet, pv = this.velocity, height = this.height, contacts: Contact[] = [];
		// -- the walker against each body: a person is 70 kg of something that does not stop for a cardboard box ------------
		for (const b of this.bodies) {
			b.quiet += dt;
			if (Math.abs(b.pos[0] - feet[0]) > 2.5 || Math.abs(b.pos[2] - feet[2]) > 2.5) continue;
			const top = b.shape === 'box' ? this.#top(b, feet[0], feet[2]) : null;
			if (top !== null && feet[1] >= top - 0.03) continue;                         // standing on it
			const mid = Math.max(feet[1] + 0.25, Math.min(feet[1] + height - 0.25, b.pos[1]));
			const at = this.#nearest(b, [feet[0], mid, feet[2]]);
			if (at[1] < feet[1] + 0.02 || at[1] > feet[1] + height) continue;
			const dx = at[0] - feet[0], dz = at[2] - feet[2], d = Math.hypot(dx, dz);
			if (d >= RADIUS) continue;
			// In the air, with the feet almost at its top: onto it (as onto the lip of a kerb).
			const lip = b.shape === 'box' && b.mass >= 1.4 && !this.grounded ? this.#top(b, at[0], at[2]) : null;
			if (lip !== null && lip - feet[1] <= 0.16 && lip >= feet[1]) { feet[1] = lip; if (pv[1] < 0) pv[1] = 0; continue; }
			const nx = d > 1e-4 ? dx / d : Math.sign(b.pos[0] - feet[0]) || 1, nz = d > 1e-4 ? dz / d : 0, n: Vec3 = [nx, 0, nz];
			// A person meets a thing with hip and shoulder more than with the shin: the blow lands higher than the nearest point.
			if (b.shape === 'box') at[1] = Math.max(at[1], Math.min(b.pos[1] + Math.abs(b.rot[4]) * b.half[1] * 0.8, feet[1] + 0.95));
			const u = this.#velocityAt(b, at), closing = (pv[0] - u[0]) * nx + (pv[2] - u[2]) * nz;
			if (closing > 0) {
				// (what is heavy and lying still takes a real shove to start: a brush from someone climbing on does not move it)
				const heavy = b.mass >= 12 && b.asleep && closing < 3.2 ? 0.12 : 1;
				const j = (heavy * closing) / (1 / 70 + this.#response(b, at, n));
				this.#impulse(b, [nx * j, 0, nz * j], at);
				pv[0] -= (nx * j) / 70; pv[2] -= (nz * j) / 70;
				if (closing > 1.2) this.#sound(b, Math.min(1, (closing * Math.min(1, b.mass / 4)) / 4));
			}
			// Apart again: the lighter of the two gives way.
			const share = b.mass >= 12 ? 1 : b.mass / (b.mass + 70), gap = RADIUS - d;
			this.#giveWay(-nx * gap * share, -nz * gap * share);
			b.pos[0] += nx * gap * (1 - share) * 0.5; b.pos[2] += nz * gap * (1 - share) * 0.5;
		}

		// -- gravity, and where each waking body touches the world --------------------------------------------------------------
		const awake = this.bodies.filter((b) => !b.asleep);
		for (const b of awake) {
			b.vel[1] -= GRAVITY * dt;
			const reach = b.shape === 'ball' ? b.radius : Math.hypot(...b.half);
			const points: Vec3[] = b.shape === 'ball' ? [] : this.#corners(b);
			if (b.shape === 'ball') {
				const floor = this.floor(b.pos[0], b.pos[2]);
				if (b.pos[1] - b.radius < floor) contacts.push({ a: b, b: null, p: [b.pos[0], b.pos[1] - b.radius, b.pos[2]], n: [0, 1, 0], depth: floor - b.pos[1] + b.radius, impulse: 0, friction: b.sound === 'soft' ? 1.2 : 0.5 });
			} else for (const p of points) {
				const floor = this.floor(p[0], p[2]);
				if (p[1] < floor) contacts.push({ a: b, b: null, p, n: [0, 1, 0], depth: floor - p[1], impulse: 0, friction: 0.7 });
			}
			// The static boxes: a corner (or a ball's nearest point) inside one is pushed out by the nearest face.
			if (!b.near || !b.nearAt || Math.abs(b.pos[0] - b.nearAt[0]) + Math.abs(b.pos[1] - b.nearAt[1]) + Math.abs(b.pos[2] - b.nearAt[2]) > 1) {
				b.nearAt = [...b.pos] as Vec3;
				b.near = this.statics.filter((s) => [0, 1, 2].every((k) => b.pos[k] > s.min[k] - reach - 1.2 && b.pos[k] < s.max[k] + reach + 1.2));
			}
			for (const s of b.near) {
				let far = false;
				for (let k = 0; k < 3; k++) if (b.pos[k] < s.min[k] - reach || b.pos[k] > s.max[k] + reach) far = true;
				if (far) continue;
				if (b.shape === 'ball') {
					const c: Vec3 = [0, 0, 0];
					for (let k = 0; k < 3; k++) c[k] = Math.max(s.min[k], Math.min(s.max[k], b.pos[k]));
					const n: Vec3 = [b.pos[0] - c[0], b.pos[1] - c[1], b.pos[2] - c[2]], d = Math.hypot(...n);
					if (d < b.radius && d > 1e-5) contacts.push({ a: b, b: null, p: c, n: [n[0] / d, n[1] / d, n[2] / d], depth: b.radius - d, impulse: 0, friction: 0.5 });
					continue;
				}
				for (const p of points) {
					if (p[0] < s.min[0] || p[0] > s.max[0] || p[1] < s.min[1] || p[1] > s.max[1] || p[2] < s.min[2] || p[2] > s.max[2]) continue;
					// Out through the face the body's centre is most outside of (not simply the nearest face to the
					// corner: a box resting on a crate has its corners right at the crate's sides).
					let most = -Infinity, axis = 1, sign = 1;
					for (let k = 0; k < 3; k++) {
						const centre = (s.min[k] + s.max[k]) / 2, out = Math.abs(b.pos[k] - centre) - (s.max[k] - s.min[k]) / 2;
						if (out > most && !(k === 1 && b.pos[1] < centre)) { most = out; axis = k; sign = b.pos[k] < centre ? -1 : 1; }
					}
					const n: Vec3 = [0, 0, 0];
					n[axis] = sign;
					contacts.push({ a: b, b: null, p, n, depth: sign > 0 ? s.max[axis] - p[axis] : p[axis] - s.min[axis], impulse: 0, friction: 0.6 });
				}
				// (and a small static thing's corner inside the body: a crate's edge under a leaning bicycle)
				if (s.max[0] - s.min[0] < 2.5 && s.max[2] - s.min[2] < 2.5) for (let c = 0; c < 8; c++) {
					const q: Vec3 = [c & 1 ? s.max[0] : s.min[0], c & 2 ? s.max[1] : s.min[1], c & 4 ? s.max[2] : s.min[2]];
					const hit = this.#inside(b, q, [(s.min[0] + s.max[0]) / 2, (s.min[1] + s.max[1]) / 2, (s.min[2] + s.max[2]) / 2]);
					if (hit) contacts.push({ a: b, b: null, p: q, n: [-hit.n[0], -hit.n[1], -hit.n[2]], depth: hit.depth, impulse: 0, friction: 0.6 });
				}
			}
			// The edge of the map.
			for (let k = 0; k < 3; k += 2) {
				if (b.pos[k] < this.bounds.min[k] + reach) { b.pos[k] = this.bounds.min[k] + reach; b.vel[k] = Math.abs(b.vel[k]) * 0.3; }
				if (b.pos[k] > this.bounds.max[k] - reach) { b.pos[k] = this.bounds.max[k] - reach; b.vel[k] = -Math.abs(b.vel[k]) * 0.3; }
			}
		}
		// -- body against body ------------------------------------------------------------------------------------------------------
		for (const a of awake) {
			const ra = a.shape === 'ball' ? a.radius : Math.hypot(...a.half);
			for (const b of this.bodies) {
				if (b === a || (!b.asleep && b.instance < a.instance)) continue;
				const rb = b.shape === 'ball' ? b.radius : Math.hypot(...b.half), reach = ra + rb;
				if (Math.abs(a.pos[0] - b.pos[0]) > reach || Math.abs(a.pos[1] - b.pos[1]) > reach || Math.abs(a.pos[2] - b.pos[2]) > reach) continue;
				if (a.shape === 'ball' && b.shape === 'ball') {
					const n: Vec3 = [a.pos[0] - b.pos[0], a.pos[1] - b.pos[1], a.pos[2] - b.pos[2]], d = Math.hypot(...n);
					if (d < reach && d > 1e-5) this.#touch(contacts, a, b, [b.pos[0] + (n[0] / d) * b.radius, b.pos[1] + (n[1] / d) * b.radius, b.pos[2] + (n[2] / d) * b.radius], [n[0] / d, n[1] / d, n[2] / d], reach - d, 0.4);
				} else if (a.shape === 'ball' || b.shape === 'ball') {
					const ball = a.shape === 'ball' ? a : b, box = a.shape === 'ball' ? b : a;
					const c = this.#nearest(box, ball.pos), n: Vec3 = [ball.pos[0] - c[0], ball.pos[1] - c[1], ball.pos[2] - c[2]], d = Math.hypot(...n);
					if (d < ball.radius && d > 1e-5) this.#touch(contacts, ball, box, c, [n[0] / d, n[1] / d, n[2] / d], ball.radius - d, 0.5);
				} else {
					// Box and box: the points of each (corners, the middles of edges and of faces) that are inside the other.
					// Corners alone miss two boxes that overlap edge across edge; these 26 points are enough for boxes of a
					// like size to rest on each other on more than a line.
					for (const [one, other] of [[a, b], [b, a]] as const) for (const p of this.#samples(one)) {
						const hit = this.#inside(other, p, one.pos);
						if (hit) this.#touch(contacts, one, other, p, hit.n, hit.depth, 0.8);
					}
				}
			}
		}

		// -- the impulses: a few rounds over all the contacts, each undoing what is left of the approach at its point ------------
		for (let round = 0; round < 10; round++) for (const c of contacts) {
			const { a, b, p, n } = c;
			const ua = this.#velocityAt(a, p), ub = b ? this.#velocityAt(b, p) : [0, 0, 0];
			const rel: Vec3 = [ua[0] - ub[0], ua[1] - ub[1], ua[2] - ub[2]], vn = rel[0] * n[0] + rel[1] * n[1] + rel[2] * n[2];
			const k = this.#response(a, p, n) + (b ? this.#response(b, p, n) : 0);
			// (coming in fast: bounce a little)
			const want = (round === 0 && vn < -1.8 ? -vn * (a.sound === 'soft' || a.sound === 'box' ? 0.04 : 0.22) : 0);
			let j = (want - vn) / k;
			const total = Math.max(0, c.impulse + j);
			j = total - c.impulse;
			c.impulse = total;
			if (round === 0 && vn < -2.2) {
				this.#sound(a, Math.min(1, (-vn * Math.min(1, a.mass / 3)) / 7));
				if (!b && n[1] > 0.5 && this.puddle(p[0], p[2])) this.events.splash?.([p[0], this.floor(p[0], p[2]), p[2]], Math.min(1, -vn / 6));
			}
			if (j !== 0) { this.#impulse(a, [n[0] * j, n[1] * j, n[2] * j], p); if (b) this.#impulse(b, [-n[0] * j, -n[1] * j, -n[2] * j], p); }
		}
		// Friction, once the pressures are known: against the sliding at each point, no more than the grip the pressure
		// there gives (Coulomb's law: at most the friction coefficient times the normal impulse).
		for (let round = 0; round < 2; round++) for (const c of contacts) {
			const { a, b, p, n } = c;
			if (c.impulse <= 0) continue;
			const ua = this.#velocityAt(a, p), ub = b ? this.#velocityAt(b, p) : [0, 0, 0];
			const rel: Vec3 = [ua[0] - ub[0], ua[1] - ub[1], ua[2] - ub[2]], vn = rel[0] * n[0] + rel[1] * n[1] + rel[2] * n[2];
			const t: Vec3 = [rel[0] - n[0] * vn, rel[1] - n[1] * vn, rel[2] - n[2] * vn], slide = Math.hypot(...t);
			if (slide < 1e-4) continue;
			const dir: Vec3 = [t[0] / slide, t[1] / slide, t[2] / slide];
			const kt = this.#response(a, p, dir) + (b ? this.#response(b, p, dir) : 0);
			const f = Math.min(slide / kt, c.friction * c.impulse * 0.5);
			this.#impulse(a, [-dir[0] * f, -dir[1] * f, -dir[2] * f], p);
			if (b) this.#impulse(b, [dir[0] * f, dir[1] * f, dir[2] * f], p);
		}

		// What has sunk in is moved out, a part of the way each step, without giving it any speed (a push that became
		// velocity would make a resting stack hop).
		for (const c of contacts) {
			const out = Math.min(0.02, 0.1 * Math.max(0, c.depth - 0.003));
			if (!out) continue;
			const share = c.b ? c.b.mass / (c.a.mass + c.b.mass) : 1;
			for (let k = 0; k < 3; k++) { c.a.pos[k] += c.n[k] * out * share; if (c.b) c.b.pos[k] -= c.n[k] * out * (1 - share); }
		}

		// -- move, turn, and fall asleep ---------------------------------------------------------------------------------------------
		for (const b of awake) {
			for (let k = 0; k < 3; k++) b.pos[k] += b.vel[k] * dt;
			const turn = Math.hypot(...b.spin);
			if (turn > 1e-5) rotate(b.rot, [b.spin[0] / turn, b.spin[1] / turn, b.spin[2] / turn], turn * dt);
			square(b.rot);
			if (b.shape === 'ball') {
				// A ball on the ground rolls: its spin follows its travel, and the ground takes its toll.
				const floor = this.floor(b.pos[0], b.pos[2]);
				if (b.pos[1] - b.radius < floor + 0.02) {
					const drag = Math.exp(-dt * (b.sound === 'soft' ? 4.5 : 0.9));
					b.vel[0] *= drag; b.vel[2] *= drag;
					b.spin = [b.vel[2] / b.radius, 0, -b.vel[0] / b.radius];
				}
			}
			// The air takes a little; and what is nearly at rest is brought to rest (or a stack would shiver for ever).
			// (Only what lies flat: a box balanced on an edge is falling, however slowly, and must be let fall.)
			const flat = b.shape === 'ball' || Math.max(Math.abs(b.rot[3]), Math.abs(b.rot[4]), Math.abs(b.rot[5])) > 0.998;
			const slow = flat && Math.hypot(...b.vel) < 0.3 && Math.hypot(...b.spin) < 1;
			const damp = Math.exp(-dt * (slow ? 9 : 0.6)), drag = slow && b.shape === 'box' ? Math.exp(-dt * 5) : 1;
			for (let k = 0; k < 3; k++) { b.spin[k] *= damp; if (k !== 1) b.vel[k] *= drag; }
			const quiet = Math.hypot(...b.vel) < 0.12 && Math.hypot(...b.spin) < 0.35;
			b.still = quiet ? b.still + dt : 0;
			// (and what has not actually gone anywhere for a while is at rest, whatever its contacts keep doing to its
			//  velocity: two parked bicycles leaning on each other, a stack pressed against a wall)
			if (!b.anchor || Math.hypot(b.pos[0] - b.anchor[0], b.pos[1] - b.anchor[1], b.pos[2] - b.anchor[2]) > 0.02) { b.anchor = [...b.pos] as Vec3; b.idle = 0; }
			else b.idle = (b.idle ?? 0) + dt;
			if (b.still > (flat ? 0.6 : 3) || (b.idle ?? 0) > 1.5) { b.idle = 0; b.asleep = true; b.vel = [0, 0, 0]; b.spin = [0, 0, 0]; }
			this.#write(b);
		}
	}

	/** Two bodies touch at p (n points into `one`). A sleeping body is woken by a real knock; touched gently it stays
	 *  asleep and is, for this step, as fixed as the street (that is what lets a stack come to rest). */
	#touch(contacts: Contact[], one: Body, other: Body, p: Vec3, n: Vec3, depth: number, friction: number): void {
		if (one.asleep && other.asleep) return;
		const u = this.#velocityAt(one, p), w = this.#velocityAt(other, p);
		const closing = (w[0] - u[0]) * n[0] + (w[1] - u[1]) * n[1] + (w[2] - u[2]) * n[2];
		// (a knock wakes it; so does something much heavier leaning on it: a bag does not hold up a bicycle)
		for (const [b, c] of [[one, other], [other, one]]) if (b.asleep && (closing > 0.7 || c.mass > b.mass * 2)) { b.asleep = false; b.still = 0; }
		if (other.asleep) contacts.push({ a: one, b: null, p, n, depth, impulse: 0, friction });
		else if (one.asleep) contacts.push({ a: other, b: null, p, n: [-n[0], -n[1], -n[2]], depth, impulse: 0, friction });
		else contacts.push({ a: one, b: other, p, n, depth, impulse: 0, friction });
	}

	/** Is the world point p inside a box body? Then: the way out and how far. The way out is through the face that
	 *  `from` (the centre of whatever p belongs to) is most outside of: for one box resting on another, that is the top,
	 *  even though the corners that touch are just as near the sides. */
	#inside(b: Body, p: Vec3, from: Vec3): { depth: number; n: Vec3 } | null {
		if (b.shape !== 'box') return null;
		const l = this.#local(b, p), h = b.half;
		for (let k = 0; k < 3; k++) if (Math.abs(l[k]) >= h[k]) return null;
		const c = this.#local(b, from);
		let most = -Infinity, axis = 0;
		for (let k = 0; k < 3; k++) { const out = Math.abs(c[k]) - h[k]; if (out > most) { most = out; axis = k; } }
		const sign = c[axis] < 0 ? -1 : 1, r = b.rot;
		return { depth: h[axis] - sign * l[axis], n: [r[axis] * sign, r[3 + axis] * sign, r[6 + axis] * sign] };
	}

	/** The body's instance matrix: its position and rotation times the matrix it was placed with. */
	#write(b: Body): void {
		const r = b.rot, out = this.out, o = b.instance * this.stride, m = b.base;
		for (let row = 0; row < 3; row++) {
			for (let col = 0; col < 4; col++) {
				out[o + row * 4 + col] = r[row * 3] * m[col] + r[row * 3 + 1] * m[4 + col] + r[row * 3 + 2] * m[8 + col] + (col === 3 ? b.pos[row] : 0);
			}
		}
		this.moved.add(b.instance);
	}
	/** Where instance matrices are written: the world's instance array and its stride. */
	out: number[] = [];
	stride = 20;
}

/** Turns the rotation `r` (rows of a 3x3) by `angle` about the unit `axis`, in the world's frame. */
function rotate(r: number[], axis: Vec3, angle: number): void {
	const c = Math.cos(angle), s = Math.sin(angle), t = 1 - c, [x, y, z] = axis;
	const q = [t * x * x + c, t * x * y - s * z, t * x * z + s * y, t * x * y + s * z, t * y * y + c, t * y * z - s * x, t * x * z - s * y, t * y * z + s * x, t * z * z + c];
	const out = new Array<number>(9);
	for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) out[i * 3 + j] = q[i * 3] * r[j] + q[i * 3 + 1] * r[3 + j] + q[i * 3 + 2] * r[6 + j];
	for (let i = 0; i < 9; i++) r[i] = out[i];
}
/** Makes the rows of r unit and perpendicular again (they drift as small turns pile up). */
function square(r: number[]): void {
	const unit = (o: number) => { const l = Math.hypot(r[o], r[o + 1], r[o + 2]) || 1; r[o] /= l; r[o + 1] /= l; r[o + 2] /= l; };
	unit(0);
	const d = r[0] * r[3] + r[1] * r[4] + r[2] * r[5];
	r[3] -= d * r[0]; r[4] -= d * r[1]; r[5] -= d * r[2];
	unit(3);
	r[6] = r[1] * r[5] - r[2] * r[4]; r[7] = r[2] * r[3] - r[0] * r[5]; r[8] = r[0] * r[4] - r[1] * r[3];
}
