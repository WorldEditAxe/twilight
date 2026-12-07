// Who holds the camera.
//
//   cinematic  a loop of shots (an arrival from space, the torii over the water, under the blossoms, the veranda, the
//              koi, the island's underside with the waterfall, a dive), each a function of time, cut with short fades
//   walk       first person: WASD or arrows, mouse look (pointer lock), Shift to run, Space to jump. Walk into the
//              lake and you swim: movement follows the look, Space rises, C or Ctrl dives, the water carries you up
//   orbit      touch: drag to turn around the island, pinch to zoom; after a while the film resumes
//
// The walker collides with what is there: the ground (and the veranda, the bridge), the house's walls, trunks, the
// torii's pillars, lanterns, and the island's edge. It also knows what it walks on (surfaceUnder: grass, gravel, boards,
// mats, asphalt ...) and when each foot comes down: audio.ts makes the sound of every step from that.

import { BRIDGE, HOUSE_DECK, HOUSE_WALLS, SOLIDS, floorAt, solidFrame, worldToHouse } from './architecture.ts';
import { DECOR_SOLIDS } from './decor.ts';
import { ISLAND2_SOLIDS, PARK, WALKWAY, island2Floor } from './island2.ts';
import { SURFACE_ZONES, zoneSurface, type Surface, type SurfaceZone } from './surfaces.ts';

const SOLID_LISTS = [SOLIDS, DECOR_SOLIDS, ISLAND2_SOLIDS];
import { animals } from './wildlife.ts';
import { HAMLET, HOUSE, ISLAND2, LANTERNS, SAPLINGS, TORII, TREE, WATERFALL, clamp, edgeRadius, edgeRadius2, groundHeight, mix, pathWeight, rectDistance, shoreRadius, smoothstep, streamAt, type Vec3 } from './world.ts';

export type Mode = 'cinematic' | 'walk' | 'orbit';

export interface CameraFrame {
	mode: Mode;
	eye: Vec3;
	forward: Vec3;
	fovY: number;
	fade: number;
	underwater: boolean;
	swimming: boolean;
	/** The walker's feet (null unless walking). */
	feet: Vec3 | null;
	/** Horizontal speed in m/s (0 unless walking). */
	speed: number;
	shot: string;
	/** What the walker stands on (null unless walking on something). */
	surface: Surface | null;
	/** The feet that came down since the last frame (usually none, sometimes one): for the sound of them. */
	steps: Footstep[];
}

/** A foot coming down: on what, which foot (-1 left, 1 right), how hard (0 a stroll .. 1 a run), or a landing after a drop. */
export interface Footstep {
	surface: Surface;
	side: number;
	effort: number;
	/** 0 for a step; for a landing, how hard (0..1, from the speed of the fall). */
	landing: number;
}

// -- what is underfoot ---------------------------------------------------------------------------------------------------

// The floors nobody tagged (surfaces.ts): what the second island's buildings and streets are made of, in its own frame
// (u east, v south, heights above its street level), outermost first so that the more particular lie on top.
const I2 = (surface: Surface, u0: number, u1: number, v0: number, v1: number, y0 = -Infinity, y1 = Infinity): SurfaceZone =>
	({ surface, area: { x0: ISLAND2.x + u0, x1: ISLAND2.x + u1, z0: ISLAND2.z + v0, z1: ISLAND2.z + v1 }, y0: ISLAND2.ground + y0, y1: ISLAND2.ground + y1 });
const ISLAND2_DEFAULTS: SurfaceZone[] = [
	I2('asphalt', -25.5, 23, 0.6, 11.3), I2('concrete', -24.6, 22.5, 0.9, 2.8), I2('concrete', -24.6, 22.5, 9.2, 11),   // the street, its pavements
	I2('asphalt', 3.5, 20.5, -13.5, 0.9), I2('tile', 6, 18, -12, -4),                                                   // the shop's lot, the shop
	I2('concrete', -18.5, -3, -14, 0.6), I2('wood', -16.5, -7.5, -12.5, -5.5), I2('wood', -15.2, -4.2, -11.8, -4.1, 2.6),   // the house's plot, its floors
	I2('rubber', PARK.u - PARK.hu, PARK.u + PARK.hu, PARK.v - PARK.hv, PARK.v + PARK.hv),                               // the playground's pad
	I2('concrete', 2.2, 17.6, 14.7, 22.5), I2('wood', 2.95, 15.05, 16.15, 20.65), I2('concrete', 2.8, 17.4, 20.8, 22.4),   // the flats: apron, rooms, galleries
	I2('metal', 15.25, 17.4, 16.9, 20.8, 0.2)                                                                           // the open steel stair
];

/**
 * What the floor or the ground under (x, z) is made of, for feet at height y. Tags first (surfaces.ts: whoever built a
 * floor knows best), then the buildings' floors by where they are, then the ground itself: water where it stands,
 * gravel in the dry garden, earth on the paths and the plots, sand at the shore, grass everywhere else.
 */
export function surfaceUnder(x: number, z: number, y: number): Surface {
	const tagged = zoneSurface(SURFACE_ZONES, x, y, z);
	if (tagged) return tagged;
	const u = x - ISLAND2.x, v = z - ISLAND2.z;
	if (Math.hypot(u, v) < edgeRadius2(Math.atan2(v, u)) + 0.5) return zoneSurface(ISLAND2_DEFAULTS, x, y, z) ?? 'grass';
	// The footbridge between the islands: a steel deck.
	if (Math.hypot(x, z) > edgeRadius(Math.atan2(z, x)) - 1.2 && island2Floor(x, z, y) !== null) {
		const t = ((x - WALKWAY.from[0]) * (WALKWAY.to[0] - WALKWAY.from[0]) + (z - WALKWAY.from[2]) * (WALKWAY.to[2] - WALKWAY.from[2])) / (WALKWAY.length * WALKWAY.length);
		if (t > -0.02 && t < 1.02) return 'metal';
	}
	const ground = groundHeight(x, z);
	// The house: mats in the room, boards on the veranda and its step, the stone before it; the bridge's planks.
	const [hx, hz] = worldToHouse(x, z);
	if (y > ground + 0.1) {
		if (Math.abs(hx) < HOUSE_WALLS.x && Math.abs(hz) < HOUSE_WALLS.z) return 'tatami';
		if (hx > HOUSE_DECK.x0 && hx < 5.42 && Math.abs(hz) < HOUSE_DECK.z) return 'wood';
		if (hx >= 5.42 && hx < 6.47 && Math.abs(hz) < 1.05) return 'stone';
		const c = Math.cos(BRIDGE.yaw), s = Math.sin(BRIDGE.yaw);
		const bx = c * (x - BRIDGE.x) - s * (z - BRIDGE.z), bz = s * (x - BRIDGE.x) + c * (z - BRIDGE.z);
		if (Math.abs(bx) < BRIDGE.half + 0.3 && Math.abs(bz) < BRIDGE.width) return 'wood';
	}
	// Standing water: the lake's and the stream's shallows, the paddies.
	if (ground < -0.03) return 'water';
	for (const p of HAMLET.paddies) if (rectDistance(x, z, p) < -0.25) return 'water';
	// The dry garden's raked gravel behind the house (decor.ts), the stone steps up the great tree's mound, the well's
	// stone apron.
	if (Math.abs(x - (HOUSE.x + 0.5)) < 5.2 && Math.abs(z - (HOUSE.z - 15.5)) < 3.2) return 'gravel';
	for (let k = 0; k < 9; k++) if (Math.abs(x - (-16.5 - (k / 8) * 6.5)) < 0.8 && Math.abs(z - (-12.5 - (k / 8) * 4.2)) < 0.38) return 'stone';
	if (Math.hypot(x - HAMLET.well.x, z - HAMLET.well.z) < 1.2) return 'stone';
	if (pathWeight(x, z) > 0.45) return 'dirt';
	for (const p of HAMLET.plots) if (rectDistance(x, z, p) < 0) return 'dirt';
	// The strand: bare sand between the water's edge and where the turf begins, round the lake and along the stream.
	if (ground < 0.22 && (Math.hypot(x, z) < shoreRadius(Math.atan2(z, x)) + 2.5 || streamAt(x, z).d < 3.2)) return 'sand';
	return 'grass';
}

interface Shot {
	name: string;
	seconds: number;
	at(t: number, time: number): { eye: Vec3; target: Vec3; fov?: number };
}

const EYE = 1.62;
const STEP = 1 / 120; // the walker's physics step (s)
const ease = (t: number) => t * t * (3 - 2 * t);
const lerp3 = (a: Vec3, b: Vec3, t: number): Vec3 => [mix(a[0], b[0], t), mix(a[1], b[1], t), mix(a[2], b[2], t)];
const norm = (v: Vec3): Vec3 => {
	const l = Math.hypot(v[0], v[1], v[2]) || 1;
	return [v[0] / l, v[1] / l, v[2] / l];
};

export const SHOTS: Shot[] = [
	{
		// From outside the dome: the whole island, the waterfall, the planet behind.
		name: 'Arrival', seconds: 17,
		at: (t) => {
			const a = mix(0.95, 0.42, ease(t)), r = mix(168, 122, ease(t));
			return { eye: [Math.sin(a) * r, mix(46, 24, t), Math.cos(a) * r], target: [0, mix(0, 5, t), 0], fov: 0.82 };
		}
	},
	{
		// Low over the lake towards the torii, the great tree and the planet through it.
		name: 'Torii', seconds: 14,
		at: (t) => {
			const x = mix(5.5, 3.4, t), z = mix(33, 23.5, ease(t));
			return { eye: [x, groundHeight(x, z) + mix(1.9, 1.35, t), z], target: [TORII.x - 2.5, 5.2, TORII.z - 8], fov: 0.9 };
		}
	},
	{
		// Under the blossoms, looking out over the lake to the house.
		name: 'Blossoms', seconds: 13,
		at: (t) => ({
			eye: [mix(-21, -15.5, t), mix(7.2, 5.4, t) + groundHeight(-18, -12) - 4, mix(-9, -13.5, t)],
			target: lerp3([-8, 13, -6], [16, 2.5, -2], ease(t)), fov: 1.0
		})
	},
	{
		// Along the veranda.
		name: 'Engawa', seconds: 13,
		at: (t) => ({ eye: [HOUSE.x - 5.6, HOUSE.floor + 1.25, mix(HOUSE.z + 7.5, HOUSE.z + 1.5, ease(t))], target: [mix(8, 2, t), 1.6, mix(4, 9, t)], fov: 0.95 })
	},
	{
		// The koi among the lily pads.
		name: 'Koi', seconds: 12,
		at: (t) => ({ eye: [mix(-3.5, -6.5, t), mix(1.7, 1.15, t), mix(13.5, 10.2, t)], target: lerp3([-6.5, -0.6, 7.5], [-8.5, 0.3, 2.5], ease(t)), fov: 0.8 })
	},
	{
		// Below the island: roots, the waterfall dissolving into space, the rings.
		name: 'Underside', seconds: 15,
		at: (t) => {
			const a = mix(0.25, 1.0, ease(t));
			return { eye: [Math.cos(a) * 92, mix(-34, -12, t), Math.sin(a) * 92], target: [WATERFALL.x * 0.45, mix(-16, -8, t), WATERFALL.z * 0.45], fov: 0.95 };
		}
	},
	{
		// Under water, rising through the surface towards the torii.
		name: 'Lake', seconds: 13,
		at: (t) => ({ eye: [mix(-4.5, 0.5, t), mix(-1.9, 0.45, ease(Math.min(1, t * 1.25))), mix(-1.5, 5.5, t)], target: lerp3([2, -0.7, 8], [TORII.x, 3.4, TORII.z], ease(t)), fov: 1.0 })
	},
	{
		// Far out: the island small between the planet and the belt.
		name: 'Orbit', seconds: 15,
		at: (t) => {
			const a = mix(2.6, 2.05, t);
			return { eye: [Math.sin(a) * 300, mix(95, 70, t), Math.cos(a) * 300 + 60], target: [0, 0, 0], fov: 0.7 };
		}
	},
	{
		// From the meadow behind the house: roof, lake, tree.
		name: 'Garden', seconds: 13,
		at: (t) => ({ eye: [mix(45, 41, t), mix(4.6, 4.0, t), mix(13, 4, ease(t))], target: [mix(4, 0, t), 5.5, -6], fov: 0.86 })
	}	,
	{
		// The other island: along its street at lamp height towards the konbini's lit front.
		name: 'Konbini', seconds: 15,
		at: (t) => ({ eye: [mix(108, 131, ease(t)), 4.0 + 0.8 * (1 - t), mix(-27.5, -29.5, t)], target: [mix(132, 138, t), 3.6, mix(-31, -40, ease(t))], fov: 0.95 })
	},
	{
		// The footbridge between the two islands, from beside it.
		name: 'Footbridge', seconds: 13,
		at: (t) => ({ eye: [mix(70, 92, t), mix(9, 6, t), mix(-2, -6, t)], target: [mix(96, 120, t), 3.5, -30], fov: 0.9 })
	}
];

export class Director {
	mode: Mode = 'cinematic';
	/** Called when the mode changes (the UI's hint). */
	onMode: (mode: Mode) => void = () => {};
	#canvas: HTMLCanvasElement;
	#keys = new Set<string>();
	#shot = 0;
	#shotTime = 0;
	#fade = 0;
	// The walker.
	#pos: Vec3 = [3.2, 0, 24.5];
	#eyeY = 0;
	#yaw = 0; // looking towards -Z: the lake
	#pitch = 0;
	#bob = 0;
	/** The gait: 0..1 between two footfalls, which foot is next, and the feet that have come down since the last frame. */
	#stride = 0.6;
	#side = 1;
	#steps: Footstep[] = [];
	#grounded = true;
	#swimming = false;
	#vel: Vec3 = [0, 0, 0];
	#yawTo = 0;
	#pitchTo = 0;
	#lag = 0;
	#filmShot = -1;
	#filmEye: Vec3 = [0, 0, 0];
	#filmTarget: Vec3 = [0, 0, 0];
	#filmVel = [0, 0, 0, 0, 0, 0];
	#prev: [number, number, number, number] = [0, 0, 0, 0];
	// The orbit.
	#orbit = { yaw: 0.6, pitch: 0.28, distance: 120, idle: 0 };
	#pointers = new Map<number, { x: number; y: number }>();
	#pinch = 0;
	#dragLook = false;
	#override: { eye: Vec3; target: Vec3; fov: number } | null = null;
	#cleanup: (() => void)[] = [];

	constructor(canvas: HTMLCanvasElement) {
		this.#canvas = canvas;
		this.#pos[1] = groundHeight(this.#pos[0], this.#pos[2]);
		this.#eyeY = this.#pos[1] + EYE;
		this.#prev = [this.#pos[0], this.#eyeY, this.#pos[2], 0];
		const on = <K extends keyof HTMLElementEventMap>(target: EventTarget, type: K | string, fn: (e: never) => void, opts?: AddEventListenerOptions) => {
			target.addEventListener(type, fn as EventListener, opts);
			this.#cleanup.push(() => target.removeEventListener(type, fn as EventListener, opts));
		};
		on(canvas, 'pointerdown', (e: PointerEvent) => {
			canvas.focus({ preventScroll: true });
			if (e.pointerType === 'mouse') {
				if (e.button !== 0) return;
				if (document.pointerLockElement !== canvas) {
					// Not every browser grants the lock (or grants it at once): until it does, dragging looks around.
					this.#dragLook = true;
					try {
						const p = canvas.requestPointerLock() as unknown as Promise<void> | undefined;
						p?.catch?.(() => {});
					} catch {
						/* drag look it is */
					}
					if (this.mode !== 'walk') this.#setMode('walk');
				}
				return;
			}
			this.#pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
			canvas.setPointerCapture(e.pointerId);
			if (this.mode !== 'orbit') {
				this.#setMode('orbit');
			}
			this.#orbit.idle = 0;
			this.#pinch = 0;
		});
		on(canvas, 'pointermove', (e: PointerEvent) => {
			if (e.pointerType === 'mouse') {
				const locked = document.pointerLockElement === canvas;
				if (this.mode === 'walk' && (locked || (this.#dragLook && (e.buttons & 1)))) {
					// (Some browsers report a huge jump now and then when the pointer is locked: clamp it.)
					this.#yawTo -= clamp(e.movementX, -150, 150) * 0.0023;
					this.#pitchTo = clamp(this.#pitchTo - clamp(e.movementY, -150, 150) * 0.0023, -1.45, 1.45);
				}
				return;
			}
			const p = this.#pointers.get(e.pointerId);
			if (!p) return;
			const dx = e.clientX - p.x, dy = e.clientY - p.y;
			p.x = e.clientX;
			p.y = e.clientY;
			const o = this.#orbit;
			o.idle = 0;
			if (this.#pointers.size >= 2) {
				const [a, b] = [...this.#pointers.values()];
				const d = Math.hypot(a.x - b.x, a.y - b.y);
				if (this.#pinch) o.distance = clamp(o.distance * (this.#pinch / d), 28, 320);
				this.#pinch = d;
			} else {
				o.yaw -= dx * 0.006;
				o.pitch = clamp(o.pitch + dy * 0.005, -0.5, 1.3);
			}
		});
		const up = (e: PointerEvent) => {
			this.#pointers.delete(e.pointerId);
			this.#pinch = 0;
			if (e.pointerType === 'mouse') this.#dragLook = false;
		};
		on(canvas, 'pointerup', up);
		on(canvas, 'pointercancel', up);
		on(canvas, 'wheel', (e: WheelEvent) => {
			if (this.mode !== 'orbit') return;
			e.preventDefault();
			this.#orbit.distance = clamp(this.#orbit.distance * Math.exp(e.deltaY * 0.001), 28, 320);
			this.#orbit.idle = 0;
		}, { passive: false });
		on(document, 'pointerlockchange', () => {
			if (document.pointerLockElement !== canvas && this.mode === 'walk' && !this.#dragLook) this.#setMode('cinematic');
		});
		on(canvas, 'keydown', (e: KeyboardEvent) => {
			if (e.ctrlKey && e.code !== 'ControlLeft' && e.code !== 'ControlRight') return;
			if (e.metaKey || e.altKey) return;
			this.#keys.add(e.code);
			if (e.code === 'Escape' && this.mode !== 'cinematic') this.#setMode('cinematic');
			if (this.mode === 'walk' && (e.code === 'Space' || e.code.startsWith('Arrow'))) e.preventDefault();
		});
		on(canvas, 'keyup', (e: KeyboardEvent) => this.#keys.delete(e.code));
		on(canvas, 'blur', () => this.#keys.clear());
		on(canvas, 'contextmenu', (e: Event) => e.preventDefault());
	}

	#setMode(mode: Mode) {
		if (mode === this.mode) return;
		this.mode = mode;
		this.#fade = 0;
		this.#filmShot = -1;
		this.#keys.clear();
		if (mode === 'cinematic' && document.pointerLockElement === this.#canvas) document.exitPointerLock();
		this.onMode(mode);
	}

	/** Back to the film (the UI's button). */
	film() {
		this.#setMode('cinematic');
	}
	walk() {
		this.#setMode('walk');
	}
	/** For screenshots and tests: hold the camera here (null releases it); or jump to a shot. */
	hold(view: { eye: Vec3; target: Vec3; fov?: number } | null) {
		this.#override = view ? { fov: 0.9, ...view } : null;
	}
	cut(shot: number, at = 0) {
		this.#shot = ((shot % SHOTS.length) + SHOTS.length) % SHOTS.length;
		this.#shotTime = at * SHOTS[this.#shot].seconds;
		this.#fade = 1;
		this.#filmShot = -1;
	}
	/** Puts the walker somewhere. */
	place(x: number, z: number, yaw = this.#yaw, pitch = 0, eyeY?: number) {
		this.#pos = [x, groundHeight(x, z), z];
		this.#eyeY = eyeY ?? Math.max(this.#pos[1], -0.3) + EYE;
		this.#yaw = this.#yawTo = yaw;
		this.#pitch = this.#pitchTo = pitch;
		this.#vel = [0, 0, 0];
		this.#prev = [x, this.#eyeY, z, this.#bob];
		this.#grounded = true;
		this.#steps = [];
	}
	/** For tests: holds a key down (or lets it go) as the keyboard would. */
	key(code: string, down: boolean) {
		if (down) this.#keys.add(code);
		else this.#keys.delete(code);
	}

	/** The height one stands at: the ground, or a floor built over it (the veranda, the room's mats, steps, the bridge). */
	#floor(x: number, z: number): number {
		const f = floorAt(x, z, this.#pos[1]);   // (the walker's own height: a house can have an upper floor)
		// Beyond the first island's rim there is no ground but what is built there (the walkway, the second island).
		if (Math.hypot(x, z) > edgeRadius(Math.atan2(z, x)) - 0.4) return f ?? groundHeight(x, z);
		const h = groundHeight(x, z);
		return f === null ? h : Math.max(h, f);
	}

	/** Pushes the walker (a 0.3 m circle, feet at p[1]) out of everything solid: walls, posts, furniture, fences, trunks. */
	#collide(p: Vec3) {
		const R = 0.3, feet = p[1], head = feet + 1.7;
		for (const list of SOLID_LISTS) for (const s of list) {
			if (s.top !== undefined && feet >= s.top - 0.02) continue; // standing on or above it
			if (s.bottom !== undefined && head <= s.bottom) continue; // passing under it
			const [lx, lz] = solidFrame(s, p[0], p[2]);
			if (s.kind === 'circle') {
				const d = Math.hypot(lx, lz), r = s.r + R;
				if (d < r && d > 1e-5) {
					p[0] = s.x + (lx / d) * r;
					p[2] = s.z + (lz / d) * r;
				}
				continue;
			}
			const px = s.hx + R - Math.abs(lx), pz = s.hz + R - Math.abs(lz);
			if (px <= 0 || pz <= 0) continue;
			// Out through the nearer face, in the box's own frame; then back to the world.
			let ox = lx, oz = lz;
			if (px < pz) ox = Math.sign(lx || 1) * (s.hx + R);
			else oz = Math.sign(lz || 1) * (s.hz + R);
			const c = Math.cos(s.yaw), sn = Math.sin(s.yaw);
			p[0] = s.x + c * ox + sn * oz;
			p[2] = s.z - sn * ox + c * oz;
		}
		const circle = (cx: number, cz: number, r: number) => {
			const dx = p[0] - cx, dz = p[2] - cz, d = Math.hypot(dx, dz);
			if (d < r && d > 1e-4) {
				p[0] = cx + (dx / d) * r;
				p[2] = cz + (dz / d) * r;
			}
		};
		circle(TREE.x, TREE.z, 3.1);
		for (const [x, z, scale] of SAPLINGS) circle(x, z, 2.4 * scale + 0.3);
		for (const a of animals()) circle(a.x, a.z, a.r + 0.2);
		// The edge: the dome's skin is not for walking through.
		// (The walkway and the second island are their own ground: island2Floor says where.)
		const r = Math.hypot(p[0], p[2]), limit = edgeRadius(Math.atan2(p[2], p[0])) - 1.3;
		if (r > limit && r < limit + 1.5 && island2Floor(p[0], p[2]) === null) {
			p[0] *= limit / r;
			p[2] *= limit / r;
		}
	}

	/** One fixed step of the walker's physics (STEP seconds): velocity eases towards what the keys ask, then gravity, floors, walls. */
	#step(time: number) {
		const k = this.#keys, dt = STEP;
		const fwd = (k.has('KeyW') || k.has('ArrowUp') ? 1 : 0) - (k.has('KeyS') || k.has('ArrowDown') ? 1 : 0);
		const strafe = (k.has('KeyD') || k.has('ArrowRight') ? 1 : 0) - (k.has('KeyA') || k.has('ArrowLeft') ? 1 : 0);
		// The physics follows where the player wants to look (the target angles), not the smoothed view.
		const cy = Math.cos(this.#yawTo), sy = Math.sin(this.#yawTo), cp = Math.cos(this.#pitchTo), sp = Math.sin(this.#pitchTo);
		const p = this.#pos, vel = this.#vel;
		const ground = this.#floor(p[0], p[2]);
		// Deep enough to float: the lake carries the swimmer; the head stays where the swimmer puts it.
		const swimming = ground < -1.15 || (ground < -0.75 && this.#eyeY < 0.4);
		this.#swimming = swimming;
		const run = k.has('ShiftLeft') || k.has('ShiftRight');
		let wx: number, wz: number, wy = 0;
		if (swimming) {
			const v = run ? 2.6 : 1.5;
			wx = (-sy * cp * fwd + cy * strafe) * v;
			wz = (-cy * cp * fwd - sy * strafe) * v;
			wy = sp * fwd * v;
			if (k.has('Space')) wy += 1.4;
			if (k.has('KeyC') || k.has('ControlLeft') || k.has('KeyQ')) wy -= 1.4;
			// Buoyancy: left alone, a swimmer drifts up to where the eyes are just over the water.
			if (wy === 0) wy = clamp((0.14 - this.#eyeY) * 0.8, -0.3, 0.5);
		} else {
			// Wading is slow.
			const v = (run ? 6.4 : 3.6) * mix(1, 0.45, smoothstep(0, -0.9, ground));
			const l = Math.hypot(fwd, strafe) || 1;
			wx = ((-sy * fwd + cy * strafe) / l) * v;
			wz = ((-cy * fwd - sy * strafe) / l) * v;
		}
		// Ease the velocity: no instant starts and stops (a body has mass; water more so).
		const ease = 1 - Math.exp(-dt * (swimming ? 4 : this.#grounded ? 11 : 3));
		vel[0] += (wx - vel[0]) * ease;
		vel[2] += (wz - vel[2]) * ease;
		const from: [number, number] = [p[0], p[2]];
		p[0] += vel[0] * dt;
		p[2] += vel[2] * dt;
		this.#collide(p);
		// A rise of more than half a metre is a wall, not a step (steps and stones lead up to the veranda); and out
		// past the first island there is only space, except where the walkway and the second island are.
		const beyond = Math.hypot(p[0], p[2]) > edgeRadius(Math.atan2(p[2], p[0])) + 0.2 && island2Floor(p[0], p[2]) === null;
		if (beyond || (!swimming && this.#grounded && this.#floor(p[0], p[2]) > p[1] + 0.5)) {
			p[0] = from[0];
			p[2] = from[1];
			vel[0] = vel[2] = 0;
		}
		if (swimming) {
			vel[1] += (wy - vel[1]) * ease;
			this.#eyeY = clamp(this.#eyeY + vel[1] * dt, Math.min(0.14, this.#floor(p[0], p[2]) + 0.4), 0.16 + 0.02 * Math.sin(time * 1.7));
			this.#grounded = false;
			p[1] = this.#eyeY - EYE;
		} else {
			const next = this.#floor(p[0], p[2]);
			if (this.#grounded && k.has('Space')) {
				vel[1] = 4.4;
				this.#grounded = false;
			}
			if (!this.#grounded) {
				vel[1] -= 11 * dt;
				p[1] += vel[1] * dt;
				if (p[1] <= next) {
					p[1] = next;
					this.#grounded = true;
					// Both feet come down at once: a thump, harder the further the fall (a hop is about 4 m/s).
					if (vel[1] < -2.5 && next > -0.75) this.#steps.push({ surface: surfaceUnder(p[0], p[2], next), side: 0, effort: 1, landing: clamp((-vel[1] - 2.5) / 6, 0.15, 1) });
					this.#stride = 0.35;
					vel[1] = 0;
				}
			} else if (next < p[1] - 0.6) {
				this.#grounded = false; // stepped off the veranda
			} else p[1] = next;
			// The eyes follow the feet through a spring: steps and bumps in the ground do not jolt the view.
			this.#eyeY += (p[1] + EYE - this.#eyeY) * (1 - Math.exp(-dt * 12));
		}
		if (!swimming && this.#grounded) {
			const speed = Math.hypot(vel[0], vel[2]);
			this.#bob += speed * dt;
			// A foot comes down every stride: longer strides at a run (1.8 m at a walk of 3.6 m/s, 2.2 m running), and the
			// first one soon after setting off. Standing still, the count rests.
			if (speed > 0.35) {
				this.#stride += (speed * dt) / (1.15 + 0.17 * speed);
				if (this.#stride >= 1) {
					this.#stride -= 1;
					this.#side = -this.#side;
					this.#steps.push({ surface: surfaceUnder(p[0], p[2], p[1]), side: this.#side, effort: clamp((speed - 1.2) / 5), landing: 0 });
				}
			} else this.#stride = 0.6;
		}
	}

	#walk(dt: number, time: number): CameraFrame {
		// Mouse look: the view turns towards the target angles with a 40 ms time constant (pointer events arrive in
		// uneven bursts; applied raw they make the picture stutter).
		const turn = 1 - Math.exp(-dt / 0.04);
		this.#yaw += (this.#yawTo - this.#yaw) * turn;
		this.#pitch += (this.#pitchTo - this.#pitch) * turn;
		// Physics in fixed steps, whatever the frame rate; the picture shows a blend of the last two steps.
		this.#lag = Math.min(this.#lag + dt, 0.1);
		while (this.#lag >= STEP) {
			this.#prev = [this.#pos[0], this.#eyeY, this.#pos[2], this.#bob];
			this.#step(time);
			this.#lag -= STEP;
		}
		const a = this.#lag / STEP, q = this.#prev;
		const x = mix(q[0], this.#pos[0], a), y = mix(q[1], this.#eyeY, a), z = mix(q[2], this.#pos[2], a), bobAt = mix(q[3], this.#bob, a);
		const speed = Math.hypot(this.#vel[0], this.#vel[2]);
		const swimming = this.#swimming;
		const bob = swimming ? 0 : Math.sin(bobAt * 1.9) * 0.022 * Math.min(1, speed / 3);
		const cy = Math.cos(this.#yaw), sy = Math.sin(this.#yaw), cp = Math.cos(this.#pitch), sp = Math.sin(this.#pitch);
		const eye: Vec3 = [x, y + bob, z];
		return {
			mode: 'walk', eye, forward: [-sy * cp, sp, -cy * cp], fovY: 1.0, fade: this.#fade, underwater: eye[1] < -0.015, swimming,
			feet: [x, swimming ? y - 1.2 : y - EYE, z], speed, shot: swimming ? 'Swimming' : 'Walking',
			surface: swimming ? null : surfaceUnder(this.#pos[0], this.#pos[2], this.#pos[1]), steps: this.#steps.splice(0)
		};
	}

	update(time: number, dt: number): CameraFrame {
		this.#fade = Math.min(1, this.#fade + dt * 1.6);
		if (this.#override) {
			const o = this.#override;
			return {
				mode: this.mode, eye: o.eye, forward: norm([o.target[0] - o.eye[0], o.target[1] - o.eye[1], o.target[2] - o.eye[2]]), fovY: o.fov,
				fade: 1, underwater: o.eye[1] < -0.015 && Math.hypot(o.eye[0], o.eye[2]) < 24 && o.eye[1] > -5, swimming: false, feet: null, speed: 0, shot: 'Held', surface: null, steps: []
			};
		}
		if (this.mode === 'walk') return this.#walk(dt, time);
		if (this.mode === 'orbit') {
			const o = this.#orbit;
			o.idle += dt;
			if (!this.#pointers.size) o.yaw += dt * 0.03;
			if (o.idle > 14) this.#setMode('cinematic');
			const cp = Math.cos(o.pitch);
			const target: Vec3 = [0, 4, 0];
			const eye: Vec3 = [target[0] + Math.sin(o.yaw) * cp * o.distance, target[1] + Math.sin(o.pitch) * o.distance, target[2] + Math.cos(o.yaw) * cp * o.distance];
			return { mode: 'orbit', eye, forward: norm([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]), fovY: 0.85, fade: this.#fade, underwater: false, swimming: false, feet: null, speed: 0, shot: 'Orbit', surface: null, steps: [] };
		}
		// The film.
		this.#shotTime += dt;
		let shot = SHOTS[this.#shot];
		if (this.#shotTime >= shot.seconds) {
			this.#shot = (this.#shot + 1) % SHOTS.length;
			this.#shotTime = 0;
			this.#fade = 0;
			shot = SHOTS[this.#shot];
		}
		const view = shot.at(this.#shotTime / shot.seconds, time);
		// A hand-held breath on top of the shot's path; then the camera follows that point through a critically damped
		// spring (snapped at a cut), so that whatever the frame times do, its velocity never jumps.
		const want: Vec3 = [view.eye[0] + Math.sin(time * 0.31) * 0.05, view.eye[1] + Math.sin(time * 0.43) * 0.035, view.eye[2] + Math.cos(time * 0.27) * 0.05];
		const cut = this.#filmShot !== this.#shot || this.#shotTime < dt * 1.5;
		this.#filmShot = this.#shot;
		if (cut) {
			this.#filmEye = [want[0], want[1], want[2]];
			this.#filmTarget = [view.target[0], view.target[1], view.target[2]];
			this.#filmVel = [0, 0, 0, 0, 0, 0];
		} else {
			const omega = 9, e = Math.exp(-omega * dt);
			const spring = (x: number, to: number, vi: number) => {
				const d = x - to, t2 = (this.#filmVel[vi] + omega * d) * dt;
				this.#filmVel[vi] = (this.#filmVel[vi] - omega * t2) * e;
				return to + (d + t2) * e;
			};
			for (let i = 0; i < 3; i++) {
				this.#filmEye[i] = spring(this.#filmEye[i], want[i], i);
				this.#filmTarget[i] = spring(this.#filmTarget[i], view.target[i], 3 + i);
			}
		}
		const eye: Vec3 = [this.#filmEye[0], this.#filmEye[1], this.#filmEye[2]];
		view.target = this.#filmTarget;
		const fade = Math.min(this.#fade, clamp((shot.seconds - this.#shotTime) * 1.6));
		const inLake = eye[1] < -0.015 && Math.hypot(eye[0], eye[2]) < 17;
		return {
			mode: 'cinematic', eye, forward: norm([view.target[0] - eye[0], view.target[1] - eye[1], view.target[2] - eye[2]]), fovY: view.fov ?? 0.9,
			fade, underwater: inLake, swimming: false, feet: null, speed: 0, shot: shot.name, surface: null, steps: []
		};
	}

	destroy() {
		for (const fn of this.#cleanup.splice(0)) fn();
		if (document.pointerLockElement === this.#canvas) document.exitPointerLock();
	}
}
