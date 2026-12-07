// Mouse, keys and touch.
//   The film:  a drag glances aside.
//   On foot:   a click captures the mouse to look around; W A S D walk, Shift runs, Space jumps, C crouches.
//   Flying:    the same look; W A S D move, Space and Shift go up and down, Ctrl hurries, the wheel sets the speed.
//   Touch:     a thumb on the left half of the picture is a stick to move with; a drag anywhere else looks around;
//              a second finger tapped on the right while walking jumps.
// F goes from the film to walking, to flying, and back.

import { clamp } from './math';
import type { Camera, Mode } from './camera';

const MOVE_KEYS = /^(Key[WASDC]|Arrow(Up|Down|Left|Right)|Space|Shift(Left|Right)|Control(Left|Right))$/;
const NEXT: Record<Mode, Mode> = { film: 'walk', walk: 'fly', fly: 'film' };
/** How far (CSS pixels) the thumb travels for full speed. */
const STICK_REACH = 56;

export class Input {
	private readonly held = new Set<string>();
	private readonly pointers = new Map<number, { x: number; y: number; startX: number; startY: number; stick: boolean; moved: number }>();
	private readonly remove: (() => void)[] = [];
	private hovered = false;

	constructor(private readonly canvas: HTMLCanvasElement, private readonly camera: Camera, private readonly changed: (mode: Mode, locked: boolean) => void) {
		const on = <T extends Event>(target: EventTarget, type: string, handler: (e: T) => void, options?: AddEventListenerOptions): void => {
			target.addEventListener(type, handler as EventListener, options);
			this.remove.push(() => target.removeEventListener(type, handler as EventListener, options));
		};
		on<KeyboardEvent>(window, 'keydown', (e) => this.keyDown(e));
		on<KeyboardEvent>(window, 'keyup', (e) => { if (this.held.delete(e.code)) this.applyKeys(); });
		on(window, 'blur', () => { this.held.clear(); this.applyKeys(); });
		on(document, 'pointerlockchange', () => this.changed(camera.mode, this.locked));
		on(canvas, 'pointerenter', () => (this.hovered = true));
		on(canvas, 'pointerleave', () => (this.hovered = false));
		on<PointerEvent>(canvas, 'pointerdown', (e) => this.pointerDown(e));
		on<PointerEvent>(canvas, 'pointermove', (e) => this.pointerMove(e));
		on<PointerEvent>(canvas, 'pointerup', (e) => this.pointerUp(e));
		on<PointerEvent>(canvas, 'pointercancel', (e) => this.pointerUp(e));
		// Not passive: while flying, the wheel changes the speed instead of scrolling the page.
		on<WheelEvent>(canvas, 'wheel', (e) => {
			if (camera.mode !== 'fly') return;
			camera.speed = clamp(camera.speed * Math.exp(-e.deltaY * 0.0012), 0.4, 24);
			e.preventDefault();
		}, { passive: false });
	}

	get locked(): boolean {
		return document.pointerLockElement === this.canvas;
	}

	setMode(mode: Mode): void {
		this.camera.setMode(mode);
		this.held.clear();
		this.applyKeys();
		if (mode === 'film' && this.locked) document.exitPointerLock();
		this.changed(this.camera.mode, this.locked);
	}

	/** The film, then on foot, then flying, then the film again. */
	nextMode(): void {
		this.setMode(NEXT[this.camera.mode]);
	}

	private keyDown(e: KeyboardEvent): void {
		if (e.altKey || e.metaKey) return;
		const target = e.target as HTMLElement | null;
		if (target && /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName)) return;
		// Only while the scene has the visitor's attention: the mouse is captured or over it, or it fills the screen.
		const mine = this.locked || this.hovered || document.activeElement === this.canvas || (document.fullscreenElement?.contains(this.canvas) ?? false);
		if (!mine) return;
		const camera = this.camera;
		if (e.code === 'KeyF' && !e.ctrlKey && !e.repeat) {
			this.nextMode();
			e.preventDefault();
		} else if (camera.free && MOVE_KEYS.test(e.code)) {
			if (e.code === 'Space' && camera.mode === 'walk' && !e.repeat) camera.jump = true;
			this.held.add(e.code);
			this.applyKeys();
			e.preventDefault();
		}
	}

	/** The keys held, as what the camera is asked to do. */
	private applyKeys(): void {
		const has = (...codes: string[]): boolean => codes.some((k) => this.held.has(k));
		const axis = (plus: boolean, minus: boolean): number => (plus ? 1 : 0) - (minus ? 1 : 0);
		const camera = this.camera, walking = camera.mode === 'walk', shift = has('ShiftLeft', 'ShiftRight'), ctrl = has('ControlLeft', 'ControlRight');
		const stick = [...this.pointers.values()].some((p) => p.stick);
		if (!stick) {
			camera.wish[0] = axis(has('KeyD', 'ArrowRight'), has('KeyA', 'ArrowLeft'));
			camera.wish[2] = axis(has('KeyW', 'ArrowUp'), has('KeyS', 'ArrowDown'));
		}
		camera.wish[1] = walking ? 0 : axis(has('Space'), shift);
		camera.run = walking && shift;
		camera.crouch = walking && (has('KeyC') || ctrl);
		camera.boost = !walking && ctrl;
	}

	private pointerDown(e: PointerEvent): void {
		const camera = this.camera, canvas = this.canvas;
		canvas.focus({ preventScroll: true });
		if (camera.free && e.pointerType === 'mouse' && !this.locked) {
			// Looking with the mouse needs it captured: it must not stop at the edge of the screen.
			void (canvas.requestPointerLock() as unknown as Promise<void> | undefined)?.catch?.(() => {});
		}
		// A finger that comes down on the left half, low, while walking or flying, is the stick.
		const box = canvas.getBoundingClientRect();
		const stick = camera.free && e.pointerType !== 'mouse' && e.clientX < box.left + box.width * 0.45 && e.clientY > box.top + box.height * 0.35
			&& ![...this.pointers.values()].some((p) => p.stick);
		this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, startX: e.clientX, startY: e.clientY, stick, moved: 0 });
		try {
			canvas.setPointerCapture(e.pointerId);
		} catch {
			// Not while the mouse is being captured: until then a drag looks around, and ends at the canvas's edge.
		}
	}

	private pointerMove(e: PointerEvent): void {
		const camera = this.camera;
		if (this.locked) {
			camera.look(-e.movementX * 0.0022, -e.movementY * 0.0022);
			return;
		}
		const pointer = this.pointers.get(e.pointerId);
		if (!pointer) return;
		const dx = e.clientX - pointer.x, dy = e.clientY - pointer.y;
		pointer.x = e.clientX;
		pointer.y = e.clientY;
		pointer.moved += Math.abs(dx) + Math.abs(dy);
		if (pointer.stick) {
			// How far the thumb is from where it came down: the direction and the speed. Pushed right out, it runs.
			const sx = (pointer.x - pointer.startX) / STICK_REACH, sy = (pointer.y - pointer.startY) / STICK_REACH, length = Math.hypot(sx, sy);
			const k = length > 1 ? 1 / length : 1;
			camera.wish[0] = sx * k;
			camera.wish[2] = -sy * k;
			camera.run = camera.mode === 'walk' && length > 1.5;
		} else if (e.pointerType === 'mouse') camera.look(-dx * 0.004, -dy * 0.004);
		else camera.look(dx * 0.005, dy * 0.005);              // a finger drags the view along with it
	}

	private pointerUp(e: PointerEvent): void {
		const pointer = this.pointers.get(e.pointerId);
		if (!pointer) return;
		this.pointers.delete(e.pointerId);
		if (pointer.stick) {
			this.camera.wish[0] = 0;
			this.camera.wish[2] = 0;
			this.camera.run = false;
		} else if (e.pointerType !== 'mouse' && pointer.moved < 8 && this.camera.mode === 'walk') this.camera.jump = true;   // a tap
	}

	dispose(): void {
		for (const remove of this.remove) remove();
		if (this.locked) document.exitPointerLock();
	}
}
