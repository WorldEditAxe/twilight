// Keyboard, mouse, wheel and pointer lock of the Doom 3 canvas, queued for the engine (web.h: web_poll_event).
//
// From the vkQuake port. Keys go by position (KeyboardEvent.code), as SDL scancodes: USB HID usage IDs, which
// web_events.cpp maps to Doom 3 keys with upstream's sdl2_scancode_mappings.h, so the default bindings sit where they do
// on a desktop whatever the keyboard layout. The pointer is captured (Pointer Lock, raw motion where the browser offers
// it) when the game wants mouse look and the canvas is clicked; losing it with Esc is the game's Esc as well (it skips the
// intro and cinematics; the BFG Edition's menus are not in the demo's data, so it opens none). While the page is paused,
// nothing reaches the engine.

export const EV = { KEY: 1, CHAR: 2, BUTTON: 3, WHEEL: 4, MOTION: 5, RESIZE: 6, FOCUS: 7 } as const;

export interface Doom3Event {
	type: number;
	a: number;
	b: number;
	c: number;
	x: number;
	y: number;
}

/** KeyboardEvent.code -> USB HID usage ID (SDL_Scancode). */
const SCANCODES: Record<string, number> = (() => {
	const m: Record<string, number> = {};
	'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('').forEach((c, i) => (m[`Key${c}`] = 4 + i));
	'123456789'.split('').forEach((c, i) => (m[`Digit${c}`] = 30 + i));
	m.Digit0 = 39;
	const run = (first: number, codes: string[]) => codes.forEach((c, i) => c && (m[c] = first + i));
	run(40, ['Enter', 'Escape', 'Backspace', 'Tab', 'Space', 'Minus', 'Equal', 'BracketLeft', 'BracketRight', 'Backslash', '', 'Semicolon', 'Quote', 'Backquote', 'Comma', 'Period', 'Slash', 'CapsLock']);
	for (let i = 0; i < 12; i++) m[`F${i + 1}`] = 58 + i;
	run(70, ['PrintScreen', 'ScrollLock', 'Pause', 'Insert', 'Home', 'PageUp', 'Delete', 'End', 'PageDown', 'ArrowRight', 'ArrowLeft', 'ArrowDown', 'ArrowUp', 'NumLock',
		'NumpadDivide', 'NumpadMultiply', 'NumpadSubtract', 'NumpadAdd', 'NumpadEnter', 'Numpad1', 'Numpad2', 'Numpad3', 'Numpad4', 'Numpad5', 'Numpad6', 'Numpad7', 'Numpad8',
		'Numpad9', 'Numpad0', 'NumpadDecimal', 'IntlBackslash', 'ContextMenu']);
	run(224, ['ControlLeft', 'ShiftLeft', 'AltLeft', 'MetaLeft', 'ControlRight', 'ShiftRight', 'AltRight', 'MetaRight']);
	return m;
})();
const ESCAPE = 41;

/** Keys the browser keeps: reload, devtools, the browser's fullscreen. */
const BROWSER_KEYS = new Set(['F5', 'F11', 'F12']);

export class Doom3Input {
	private queue: Doom3Event[] = [];
	private wantLock = false;
	private locked = false;
	private held = new Set<string>();
	private escTimer: ReturnType<typeof setTimeout> | undefined;
	private lastEsc = -1e9;
	private detach: (() => void)[] = [];
	private paused = false;
	/** Set when the pointer lock state changes (the shell's hint). */
	onLockChange: (locked: boolean, wanted: boolean) => void = () => {};

	constructor(private readonly canvas: HTMLCanvasElement) {
		const on = <K extends keyof WindowEventMap>(target: Window | Document | HTMLElement, type: K | string, f: (e: any) => void, opts?: AddEventListenerOptions) => {
			target.addEventListener(type, f, opts);
			this.detach.push(() => target.removeEventListener(type, f, opts));
		};
		// In the capture phase, so the keys the game takes are marked handled before the page's own shortcuts see them
		// (the demo page's T, J, K and Esc: t is the game's chat key, and K must not leave the page mid-game).
		on(window, 'keydown', (e: KeyboardEvent) => this.key(e, true), { capture: true });
		on(window, 'keyup', (e: KeyboardEvent) => this.key(e, false), { capture: true });
		on(canvas, 'mousedown', (e: MouseEvent) => this.button(e, true));
		on(window, 'mouseup', (e: MouseEvent) => this.button(e, false));
		on(window, 'mousemove', (e: MouseEvent) => this.motion(e));
		on(canvas, 'wheel', (e: WheelEvent) => this.wheel(e), { passive: false });
		on(canvas, 'contextmenu', (e: Event) => e.preventDefault());
		on(document, 'pointerlockchange', () => this.lockChanged());
		on(window, 'blur', () => this.releaseAll());
		on(canvas, 'focus', () => this.push(EV.FOCUS, 1));
		on(canvas, 'blur', () => this.releaseAll());
	}

	/** Mine: the canvas has the focus or the pointer. Typing elsewhere on the page never reaches the game. */
	private active(): boolean {
		return !this.paused && (this.locked || document.activeElement === this.canvas);
	}

	/** The page's pause: the keys and buttons held are let go, the pointer is freed, and input waits for the resume. */
	setPaused(paused: boolean): void {
		if (paused) {
			this.releaseAll();
			clearTimeout(this.escTimer);
			if (document.pointerLockElement === this.canvas) document.exitPointerLock();
		}
		this.paused = paused;
	}

	private push(type: number, a = 0, b = 0, c = 0, x = 0, y = 0): void {
		if (this.queue.length > 512) this.queue.shift();
		this.queue.push({ type, a, b, c, x, y });
	}

	poll(): Doom3Event | undefined {
		return this.queue.shift();
	}

	resize(width: number, height: number): void {
		this.push(EV.RESIZE, width, height);
	}

	/** The engine wants mouse look (1) or a free cursor (0): web_relative_mouse. */
	setRelative(on: boolean): void {
		this.wantLock = on;
		if (!on && document.pointerLockElement === this.canvas) document.exitPointerLock();
		this.onLockChange(this.locked, this.wantLock);
	}

	setCursor(kind: number): void {
		this.canvas.style.cursor = kind === 1 ? 'pointer' : kind === 2 ? 'text' : '';
	}

	private key(e: KeyboardEvent, down: boolean): void {
		if (!this.active() && !(this.held.has(e.code) && !down)) return;
		if (BROWSER_KEYS.has(e.code) || (e.ctrlKey && /^Key[RTWNL]$/.test(e.code)) || e.metaKey) return;
		const sc = SCANCODES[e.code];
		e.preventDefault();
		if (sc === ESCAPE && down) {
			clearTimeout(this.escTimer);
			this.lastEsc = performance.now();
		}
		if (!sc) return;
		if (down && e.repeat && this.held.has(e.code)) {
			// auto-repeat: the engine repeats keys itself in the console and menus, from the down events
			this.push(EV.KEY, sc, 1, layoutKey(e));
		} else {
			if (down) this.held.add(e.code);
			else this.held.delete(e.code);
			this.push(EV.KEY, sc, down ? 1 : 0, layoutKey(e));
		}
		if (down && e.key.length === 1 && e.key.charCodeAt(0) < 127 && !e.ctrlKey && !e.altKey) this.push(EV.CHAR, e.key.charCodeAt(0));
	}

	private position(e: MouseEvent): [number, number] {
		const r = this.canvas.getBoundingClientRect();
		return [((e.clientX - r.left) * this.canvas.width) / Math.max(1, r.width), ((e.clientY - r.top) * this.canvas.height) / Math.max(1, r.height)];
	}

	private button(e: MouseEvent, down: boolean): void {
		if (this.paused) return;
		if (down) {
			this.canvas.focus({ preventScroll: true });
			if (this.wantLock && !this.locked) void this.lock();
		} else if (!this.active()) return;
		const b = e.button === 0 ? 1 : e.button === 1 ? 2 : e.button === 2 ? 3 : e.button === 3 ? 4 : e.button === 4 ? 5 : 0;
		if (!b) return;
		const [x, y] = this.position(e);
		this.push(EV.BUTTON, b, down ? 1 : 0, 0, x, y);
		if (down) e.preventDefault();
	}

	private motion(e: MouseEvent): void {
		if (this.paused) return;
		if (this.locked) {
			const last = this.queue[this.queue.length - 1];
			if (last && last.type === EV.MOTION && last.a === 1) {
				last.x += e.movementX;
				last.y += e.movementY;
			} else this.push(EV.MOTION, 1, 0, 0, e.movementX, e.movementY);
		} else if (e.target === this.canvas) {
			const [x, y] = this.position(e);
			this.push(EV.MOTION, 0, 0, 0, x, y);
		}
	}

	private wheel(e: WheelEvent): void {
		if (!this.active()) return;
		e.preventDefault();
		if (e.deltaY) this.push(EV.WHEEL, e.deltaY < 0 ? 1 : -1);
	}

	private async lock(): Promise<void> {
		try {
			// raw, unaccelerated motion where the browser has it
			await (this.canvas.requestPointerLock as (o?: { unadjustedMovement?: boolean }) => Promise<void> | void).call(this.canvas, { unadjustedMovement: true });
		} catch {
			try {
				await this.canvas.requestPointerLock();
			} catch {
				/* refused: a click later will try again */
			}
		}
	}

	private lockChanged(): void {
		const was = this.locked;
		this.locked = document.pointerLockElement === this.canvas;
		// Esc released the pointer (the browser keeps that Esc): it is the game's Esc too (it skips a cinematic).
		// (Some browsers pass that Esc on as well: then it is the page's Esc, and nothing is added.)
		if (was && !this.locked && this.wantLock && !this.paused && performance.now() - this.lastEsc > 200) {
			clearTimeout(this.escTimer);
			this.escTimer = setTimeout(() => {
				this.push(EV.KEY, ESCAPE, 1, 27);
				this.push(EV.KEY, ESCAPE, 0, 27);
			}, 120);
		}
		this.onLockChange(this.locked, this.wantLock);
	}

	/** Lets go of every key and button (the focus went elsewhere). */
	releaseAll(): void {
		for (const code of this.held) this.push(EV.KEY, SCANCODES[code] ?? 0, 0, 0);
		this.held.clear();
		for (const b of [1, 2, 3]) this.push(EV.BUTTON, b, 0);
	}

	get isLocked(): boolean {
		return this.locked;
	}
	get wantsLock(): boolean {
		return this.wantLock;
	}

	destroy(): void {
		for (const d of this.detach) d();
		if (document.pointerLockElement === this.canvas) document.exitPointerLock();
	}
}

/** The key in the current layout, for y/n prompts (lowercase ASCII), else 0. */
function layoutKey(e: KeyboardEvent): number {
	if (e.key.length !== 1) return e.key === 'Escape' ? 27 : e.key === 'Enter' ? 13 : 0;
	const c = e.key.toLowerCase().charCodeAt(0);
	return c < 128 ? c : 0;
}
