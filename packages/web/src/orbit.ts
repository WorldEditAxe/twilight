// An orbit camera driven by the pointer: drag to turn (with inertia), wheel or pinch to zoom, double-click to reset,
// and a slow automatic turn while nobody touches it.
//
//   const orbit = new Orbit(canvas, { yaw: 0.6, pitch: 0.3, distance: 4, min: 2, max: 9 });
//   // each frame:  orbit.update(dt);  const eye = orbitEye(orbit.yaw, orbit.pitch, orbit.distance);
//   orbit.destroy();   // removes the listeners (StageContext.orbit() of @worldeditaxe/twilight-web/stage does this for you)
//
// `orbit.pointer` is the last pointer position in canvas pixels (0..width, 0..height from the top left) and whether a
// button is down, for demos that react to the mouse.
import { clamp } from './math.js';

export interface OrbitOptions {
	yaw?: number;
	pitch?: number;
	distance?: number;
	/** Zoom limits. */
	min?: number;
	max?: number;
	/** Pitch limit (radians). */
	maxPitch?: number;
	/** Radians per second of automatic turn while idle (0: none). */
	autoRotate?: number;
}

export class Orbit {
	yaw: number;
	pitch: number;
	distance: number;
	pointer = { x: 0, y: 0, down: false, inside: false };
	#target: number;
	#vYaw = 0;
	#vPitch = 0;
	#idleSince = 0;
	#pointers = new Map<number, { x: number; y: number }>();
	#pinch = 0;
	#opts: Required<OrbitOptions>;
	#canvas: HTMLCanvasElement;
	#off: (() => void)[] = [];

	constructor(canvas: HTMLCanvasElement, options: OrbitOptions = {}) {
		this.#opts = {
			yaw: 0.6,
			pitch: 0.3,
			distance: 4,
			min: 1.5,
			max: 12,
			maxPitch: 1.35,
			autoRotate: 0.12,
			...options
		};
		this.#canvas = canvas;
		this.yaw = this.#opts.yaw;
		this.pitch = this.#opts.pitch;
		this.distance = this.#target = this.#opts.distance;
		const on = <K extends keyof HTMLElementEventMap>(
			type: K,
			fn: (e: HTMLElementEventMap[K]) => void,
			opts?: AddEventListenerOptions
		) => {
			canvas.addEventListener(type, fn, opts);
			this.#off.push(() => canvas.removeEventListener(type, fn, opts));
		};
		on('pointerdown', (e) => {
			canvas.setPointerCapture(e.pointerId);
			this.#pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
			this.#vYaw = this.#vPitch = 0;
			this.#touch(e);
			this.pointer.down = true;
			if (this.#pointers.size === 2) {
				const [a, b] = [...this.#pointers.values()];
				this.#pinch = Math.hypot(a.x - b.x, a.y - b.y);
			}
		});
		on('pointermove', (e) => {
			this.#touch(e);
			const prev = this.#pointers.get(e.pointerId);
			if (!prev) return;
			this.#pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
			if (this.#pointers.size === 1) {
				const dx = (e.clientX - prev.x) * 0.008, dy = (e.clientY - prev.y) * 0.008;
				this.yaw -= dx;
				this.pitch = clamp(this.pitch + dy, -this.#opts.maxPitch, this.#opts.maxPitch);
				this.#vYaw = -dx * 60;
				this.#vPitch = dy * 60;
			} else if (this.#pointers.size === 2) {
				const [a, b] = [...this.#pointers.values()];
				const d = Math.hypot(a.x - b.x, a.y - b.y);
				if (this.#pinch > 0 && d > 0) this.zoom(this.#pinch / d);
				this.#pinch = d;
			}
		});
		const end = (e: PointerEvent) => {
			this.#pointers.delete(e.pointerId);
			if (this.#pointers.size < 2) this.#pinch = 0;
			if (!this.#pointers.size) this.pointer.down = false;
		};
		on('pointerup', end);
		on('pointercancel', end);
		on('pointerleave', () => (this.pointer.inside = false));
		on(
			'wheel',
			(e) => {
				e.preventDefault();
				this.zoom(Math.exp(e.deltaY * 0.0011));
			},
			{ passive: false }
		);
		on('dblclick', () => this.reset());
		canvas.style.touchAction = 'none';
	}

	#touch(e: PointerEvent) {
		const r = this.#canvas.getBoundingClientRect();
		this.pointer.x = ((e.clientX - r.left) / Math.max(1, r.width)) * this.#canvas.width;
		this.pointer.y = ((e.clientY - r.top) / Math.max(1, r.height)) * this.#canvas.height;
		this.pointer.inside = true;
		this.#idleSince = performance.now();
	}

	zoom(factor: number) {
		this.#target = clamp(this.#target * factor, this.#opts.min, this.#opts.max);
		this.#idleSince = performance.now();
	}

	reset() {
		this.yaw = this.#opts.yaw;
		this.pitch = this.#opts.pitch;
		this.#target = this.#opts.distance;
		this.#vYaw = this.#vPitch = 0;
	}

	/** Advances inertia, zoom easing and the idle turn by `dt` seconds. */
	update(dt: number) {
		if (!this.#pointers.size) {
			this.yaw += this.#vYaw * dt;
			this.pitch = clamp(this.pitch + this.#vPitch * dt, -this.#opts.maxPitch, this.#opts.maxPitch);
			const decay = Math.exp(-4 * dt);
			this.#vYaw *= decay;
			this.#vPitch *= decay;
			if (performance.now() - this.#idleSince > 1500) this.yaw += this.#opts.autoRotate * dt;
		}
		this.distance += (this.#target - this.distance) * Math.min(1, dt * 8);
	}

	destroy() {
		for (const off of this.#off.splice(0)) off();
	}
}
