// Hōrai: a floating island garden in orbit around a ringed planet. OpenGL 4.6 in TypeScript, through Twilight.
//
//   world.ts         where things are, the island's shape, the sun's and the stars' clockwork, the wind
//   mesh.ts          a mesh builder; the island, a boulder, a fish
//   architecture.ts  the house (with its room), the torii, lanterns, the bridge; what is solid and what is floor
//   hamlet.ts        the farming hamlet: paddies, plots, farmhouse, well, fences, orchard, paths (shapes.ts: builders)
//   hamlet-extra.ts  its moving parts: the water wheel, the smoke
//   wildlife.ts      herons, deer, chickens, a cat, dragonflies (wildlife-rig.ts, wildlife-animals.ts)
//   decor.ts         the garden's set dressing: dry garden, water basin, guardians, bamboo, lantern strings ...
//   island2.ts       the second island: a street, a konbini, a house, a park, the footbridge (island2-extra.ts: the door)
//   island2-street.ts  its street furniture: lamps, utility poles, signs, the bus stop, benches, bicycles, the playground
//   apartments.ts    its block of flats: seven flats and a lobby, each furnished for whoever lives there
//   interiors.ts     the kit rooms are made from: materials, lamps, plants, crockery (furniture.ts: the larger pieces;
//                    hamlet-interior.ts: inside the farmhouse; mill.ts: inside the mill, its gearing and stones)
//   lights.ts        the registry of local lights (lamps, lanterns, windows); renderer.ts clusters them in a grid
//   zones.ts         the rooms one can walk into, as boxes: whose lamp lights what, what an eye indoors can see
//   light-grid.ts    each room's lights sorted into cells by reach and by sight, once (rays against the walls)
//   tree.ts          the great cherry and the young trees, the roots under the rock
//   scatter.ts       grass, flowers, lily pads, petals, rocks, asteroids: instance buffers
//   life.ts          the koi and the shoals
//   camera.ts        the film, walking and swimming, the touch orbit; what the walker treads on (surfaces.ts: floors' tags)
//   renderer.ts      every GL call: resources and the frame's passes
//   audio.ts         the soundscape, synthesized, down to each footstep on grass, gravel, boards, mats, steel, water
//   shaders/         GLSL 4.60
//
// `createHorai(options)` returns a handle the UI drives the demo with, and `run(canvas)`: the demo's life on the canvas
// (load Twilight, make the GL context on the canvas, build the scene, the frame loop, pause, resize, teardown), written
// directly against Twilight's GL API (@worldeditaxe/twilight-web).

import { loadTwilight, unloadTwilight, createGL } from '@worldeditaxe/twilight-web';
import {
	GL_VERSION
} from '@worldeditaxe/twilight-web';
import { HoraiAudio } from './audio.ts';
import { FURIN } from './architecture.ts';
import { Director, SHOTS, type CameraFrame, type Footstep, type Mode } from './camera.ts';
import { LakeLife } from './life.ts';
import { Renderer, type Quality } from './renderer.ts';
import { DOME_CENTRE, DOME_RADIUS, HOUSE, ISLAND2, ORBIT_PERIOD, START_PHASE, WATERFALL, edgeRadius, ephemeris, gust, smoothstep, type Vec3 } from './world.ts';

export type { Mode, Quality };

export interface HoraiOptions {
	quality: Quality;
	onProgress?(fraction: number, label: string): void;
	onMode?(mode: Mode): void;
	/** A few times a second: what the corner of the screen shows. */
	onStatus?(status: { shot: string; phase: number; daylight: number; fps: number }): void;
}

export interface HoraiHandle {
	audio: HoraiAudio | null;
	setQuality(quality: Quality): void;
	/** Back to the cinematic camera / into first person. */
	film(): void;
	walk(): void;
	/** Moves the orbit on to the next time of day (day, sunset behind the planet, night, dawn), quickly but smoothly. */
	skipTime(): void;
	/** For tests and screenshots. */
	debug: {
		director: Director | null;
		setPhase(phase: number): void;
		freeze(frozen: boolean): void;
		/** Holds the world's clock at `time` (null: lets it run again): animation stops, adaptation goes on. For repeatable screenshots. */
		still(time: number | null): void;
		shots: string[];
		info(): Record<string, unknown>;
		renderer(): Renderer | null;
		/** The last frames' durations in ms (wall clock between frames), newest last; clears the log. */
		frameTimes(): number[];
		/** Per frame: [dt (s), eye x, y, z, forward x, y, z], newest last; clears the log. For measuring how smoothly the camera moves. */
		cameraLog(): number[][];
		/** The footsteps since the last call (what the walker trod on, which foot, where and when); clears the log. */
		steps(): (Footstep & { x: number; z: number; time: number })[];
	};
}

// The times of day the button steps through: day, the eclipse, dusk, night, dawn (phases of the demo's clock: see world.ts, CLOCK).
const PHASES = [0.14, 0.37, 0.452, 0.76, 0.985];

/** Where the demo is: what Horai.svelte shows over (or instead of) the canvas. */
export type HoraiState =
	| { kind: 'idle' }
	| { kind: 'unsupported'; message: string }
	| { kind: 'loading'; message: string }
	| { kind: 'running'; info: string }
	| { kind: 'error'; message: string };

export interface RunOptions {
	maxDpr: number;
	onState(state: HoraiState): void;
}

/** The demo on a canvas: start() once; resize() with the canvas's CSS size; setVisible(); destroy() frees everything. */
export interface HoraiRun {
	readonly state: HoraiState;
	start(): Promise<void>;
	resize(cssWidth: number, cssHeight: number): void;
	setVisible(visible: boolean): void;
	destroy(): Promise<void>;
}

/** One scene on a GL context: a frame (draws and presents), a resize, a destroy. */
interface Scene {
	info: string;
	frame(): Promise<void>;
	resize(width: number, height: number): void;
	destroy(): Promise<void>;
}

export function createHorai(options: HoraiOptions): { run: (canvas: HTMLCanvasElement, opts: RunOptions) => HoraiRun; handle: HoraiHandle } {
	let renderer: Renderer | null = null;
	let director: Director | null = null;
	let phase = START_PHASE, phaseTarget: number | null = null, frozen = false, stillAt: number | null = null;
	let last: CameraFrame | null = null;
	let camLog: number[][] = [];
	const stepLog: (Footstep & { x: number; z: number; time: number })[] = [];
	let clock = 0, period = 1 / 60, recentAt = 0;
	const recent = new Float64Array(24);
	let frameLog: number[] = [], lastFrameAt = 0, smoothed = 1 / 60;
	const handle: HoraiHandle = {
		audio: null,
		setQuality: (q) => renderer?.setQuality(q),
		film: () => director?.film(),
		walk: () => director?.walk(),
		skipTime() {
			const now = ((phase % 1) + 1) % 1;
			const next = PHASES.find((p) => p > now + 0.02) ?? PHASES[0] + 1;
			phaseTarget = Math.floor(phase) + next;
		},
		debug: {
			director: null,
			setPhase: (p) => {
				phase = p;
				phaseTarget = null;
			},
			freeze: (f) => (frozen = f),
			still: (t) => (stillAt = t),
			shots: SHOTS.map((s) => s.name),
			cameraLog: () => {
				const out = camLog;
				camLog = [];
				return out;
			},
			frameTimes: () => {
				const out = frameLog;
				frameLog = [];
				return out;
			},
			renderer: () => renderer,
			info: () => ({ phase, timings: renderer?.timings, stats: renderer?.stats, eye: last?.eye, shot: last?.shot, mode: last?.mode, surface: last?.surface, speed: last?.speed }),
			steps: () => stepLog.splice(0)
		}
	};

	/** Builds the scene on `canvas` (its drawing buffer already sized): the GL context presents in it. */
	const build = async (canvas: HTMLCanvasElement, _device: GPUDevice, loaded: Awaited<ReturnType<typeof loadTwilight>>, status: (label: string) => void): Promise<Scene> => {
		const gl = await createGL({ canvas, profile: 'core', depth: false, stencil: false, alpha: false }, loaded);
		try {
			renderer = await Renderer.create(gl, canvas.width, canvas.height, options.quality, (f, label) => {
				options.onProgress?.(f, label);
				status(label);
			});
		} catch (e) {
			gl.destroy();
			throw e;
		}
		const r = renderer;
		director = new Director(canvas);
		director.onMode = (m) => options.onMode?.(m);
		handle.debug.director = director;
		const life = new LakeLife();
		const audio = new HoraiAudio({
			tree: r.crown, canopyRadius: 18, lake: [0, 0, 0], lakeRadius: 15.5, waterfall: [WATERFALL.x, -1, WATERFALL.z],
			house: [HOUSE.x, HOUSE.floor + 1, HOUSE.z], furin: FURIN,
			domes: [{ centre: DOME_CENTRE, radius: DOME_RADIUS }, { centre: [ISLAND2.x, ISLAND2.ground - 4, ISLAND2.z], radius: ISLAND2.dome }],
			town: [ISLAND2.x, ISLAND2.ground + 1.5, ISLAND2.z]
		});
		handle.audio = audio;
		const ripples = new Float32Array(32);
		let ripple = 0, wasUnder = false, wasSwimming = false, nextWake = 0, statusAt = 0;
		const ring = (x: number, z: number, time: number, strength: number) => {
			ripples.set([x, z, time, strength], (ripple++ % 8) * 4);
		};
		const version = String(gl.glGetString(GL_VERSION));

		return {
			info: version,
			async frame() {
				// This demo keeps its own clock. What matters for smooth motion is that every displayed frame advances the
				// world by exactly the time between two displayed frames. The time a frame is *started* wobbles by a
				// millisecond or two with whatever the page was doing, and a step taken from it makes everything that moves
				// stutter, so the step is snapped to a whole number of display refreshes (their period is the median of
				// the recent frame intervals) whenever the measured interval is close to one.
				const nowMs = performance.now();
				let dt = period;
				if (lastFrameAt) {
					const raw = (nowMs - lastFrameAt) / 1000;
					if (frameLog.length < 20000) frameLog.push(raw * 1000);
					if (raw < 0.25) {
						recent[recentAt++ % recent.length] = raw;
						const sorted = recent.filter((x) => x > 0).sort((a, b) => a - b);
						// The refresh period: the lower quartile of recent intervals (dropped frames are whole multiples above it).
						period = Math.min(0.05, Math.max(0.004, sorted[sorted.length >> 2] ?? raw));
						const n = Math.max(1, Math.round(raw / period));
						dt = Math.abs(raw - n * period) < 0.3 * period ? n * period : raw;
					}
					// (A single long frame, such as a quality switch or a screenshot, is a hitch, not the frame rate.)
					if (raw < 0.1) smoothed += (raw - smoothed) * Math.min(1, raw * 3);
				}
				lastFrameAt = nowMs;
				dt = Math.min(dt, 0.1);
				clock += dt;
				const time = stillAt ?? clock;
				// (Held still: what moves by steps of dt stands still too; the eye's adaptation, which the renderer times with
				// adaptDt, still goes on.)
				const adaptDt = dt;
				if (stillAt !== null) dt = 0;
				// The orbit: slow by itself, quick when the visitor asks for another hour.
				if (phaseTarget !== null) {
					const left = phaseTarget - phase;
					phase += Math.min(left, Math.max(0.004, left * 1.6) * dt);
					if (left < 1e-4) phaseTarget = null;
				} else if (!frozen) phase += dt / ORBIT_PERIOD;
				const sky = ephemeris(phase);
				const wind = gust(time);
				const cam = director!.update(time, adaptDt);   // (the camera keeps moving while the world is held still)
				last = cam;
				if (import.meta.env.DEV && camLog.length < 20000) camLog.push([dt, ...cam.eye, ...cam.forward]);

				life.update(time, dt, cam.swimming ? cam.eye : null);
				if (life.rise) {
					ring(life.rise[0], life.rise[2], time, 0.5);
					const d = Math.hypot(life.rise[0] - cam.eye[0], life.rise[2] - cam.eye[2]);
					if (d < 30 && Math.random() < 0.5) audio.splash(life.rise, 0.25);
				}
				// The swimmer's wake, and the splash of going under or coming up.
				if (cam.swimming && cam.eye[1] > -0.5 && time > nextWake && (cam.speed > 0.3 || cam.swimming !== wasSwimming)) {
					ring(cam.eye[0], cam.eye[2], time, 0.7);
					nextWake = time + 0.55;
				}
				if (cam.underwater !== wasUnder && Math.hypot(cam.eye[0], cam.eye[2]) < 20) ring(cam.eye[0], cam.eye[2], time, 1);
				wasUnder = cam.underwater;
				wasSwimming = cam.swimming;

				r.frame({
					time, dt, eye: cam.eye, forward: cam.forward, fovY: cam.fovY, sky, gust: wind, fade: cam.fade,
					underwater: cam.underwater, player: cam.feet, ripples, fish: life.instances, adaptDt
				});
				// eglSwapBuffers: the frame goes to the canvas. Its promise (the GPU has finished the frame before) is not
				// awaited: requestAnimationFrame already paces the loop to the display, and waiting here as well made frames
				// miss their refresh (measured on a Radeon 780M at full scale: 236 frames in 6 s awaited, 361 not).
				void gl.swapBuffers();

				const out: Vec3 = [cam.eye[0] - DOME_CENTRE[0], cam.eye[1] - DOME_CENTRE[1], cam.eye[2] - DOME_CENTRE[2]];
				// For the sound: how much air there is to carry it (inside either island's dome), and how far from the middle
				// of an island the listener is (0 around the lake and the house, 1 at the rim: the garden's sounds give way
				// to those of space on the way out). Height counts as distance too: the film's camera flies high.
				const e2: Vec3 = [cam.eye[0] - ISLAND2.x, cam.eye[1] - ISLAND2.ground, cam.eye[2] - ISLAND2.z];
				const inside = Math.max(
					smoothstep(DOME_RADIUS + 6, DOME_RADIUS - 10, Math.hypot(out[0], out[1], out[2])),
					smoothstep(ISLAND2.dome + 4, ISLAND2.dome - 6, Math.hypot(e2[0], e2[1] + 4, e2[2]))
				);
				const edge = Math.min(
					smoothstep(0.55, 1, Math.hypot(cam.eye[0], cam.eye[1] - 3, cam.eye[2]) / edgeRadius(Math.atan2(cam.eye[2], cam.eye[0]))),
					smoothstep(0.55, 1, Math.hypot(e2[0], e2[1] - 1.5, e2[2]) / ISLAND2.radius)
				);
				const right: Vec3 = [-cam.forward[2], 0, cam.forward[0]];
				const up: Vec3 = [
					right[1] * cam.forward[2] - right[2] * cam.forward[1], right[2] * cam.forward[0] - right[0] * cam.forward[2], right[0] * cam.forward[1] - right[1] * cam.forward[0]
				];
				audio.update({
					time, dt, eye: cam.eye, forward: cam.forward, up, gust: wind, daylight: sky.daylight, underwater: cam.underwater,
					swimming: cam.swimming, inside, edge, speed: cam.speed
				});
				// Every foot the walker put down this frame, on what it stands on.
				for (const step of cam.steps) {
					audio.footstep(step);
					if (import.meta.env.DEV && stepLog.length < 5000) stepLog.push({ ...step, x: cam.eye[0], z: cam.eye[2], time });
				}
				if (time > statusAt) {
					statusAt = time + 0.5;
					options.onStatus?.({ shot: cam.shot, phase: ((phase % 1) + 1) % 1, daylight: sky.daylight, fps: 1 / smoothed });
				}
			},
			resize(width, height) {
				// The canvas is the window: its size is the default framebuffer's.
				canvas.width = width;
				canvas.height = height;
				r.resize(width, height);
			},
			async destroy() {
				director?.destroy();
				director = null;
				handle.debug.director = null;
				audio.destroy();
				handle.audio = null;
				r.destroy();
				renderer = null;
				gl.destroy();
			}
		};
	};
	const run = (canvas: HTMLCanvasElement, opts: RunOptions): HoraiRun => new Runner(canvas, build, opts);
	return { run, handle };
}

type Build = (canvas: HTMLCanvasElement, device: GPUDevice, loaded: Awaited<ReturnType<typeof loadTwilight>>, status: (label: string) => void) => Promise<Scene>;

/** The life of the demo on its canvas: loading, the frame loop (paused while hidden or offscreen), resizing, errors, teardown. */
class Runner implements HoraiRun {
	state: HoraiState = { kind: 'idle' };
	#canvas: HTMLCanvasElement;
	#build: Build;
	#opts: RunOptions;
	#loaded: Awaited<ReturnType<typeof loadTwilight>> | null = null;
	#scene: Scene | null = null;
	#run = 0;
	#visible = true;
	#raf = 0;
	#frame: Promise<void> | null = null;
	#css: [number, number] = [0, 0];
	#size: [number, number] = [0, 0];
	#pending: [number, number] | null = null;
	#onVisibility = () => this.#schedule();

	constructor(canvas: HTMLCanvasElement, build: Build, opts: RunOptions) {
		this.#canvas = canvas;
		this.#build = build;
		this.#opts = opts;
		document.addEventListener('visibilitychange', this.#onVisibility);
	}

	#set(state: HoraiState) {
		this.state = state;
		this.#opts.onState(state);
	}

	/** The drawing-buffer size for a CSS size: times devicePixelRatio (2 at most), at least 16. Fixed: nothing scales it at run time. */
	#bufferSize([w, h]: [number, number]): [number, number] {
		const dpr = Math.min(window.devicePixelRatio || 1, this.#opts.maxDpr);
		const bw = Math.max(16, w * dpr), bh = Math.max(16, h * dpr);
		return [Math.round(bw), Math.round(bh)];
	}

	resize(cssWidth: number, cssHeight: number) {
		this.#css = [cssWidth, cssHeight];
		const next = this.#bufferSize(this.#css);
		if (next[0] !== this.#size[0] || next[1] !== this.#size[1]) this.#pending = next;
	}

	setVisible(visible: boolean) {
		this.#visible = visible;
		this.#schedule();
	}

	async start() {
		if (this.state.kind === 'loading' || this.state.kind === 'running') return;
		const run = ++this.#run;
		if (!('gpu' in navigator)) return this.#set({ kind: 'unsupported', message: 'This browser has no WebGPU. Twilight needs it: try a recent Chrome, Edge or Safari 26.' });
		this.#set({ kind: 'loading', message: 'Loading Twilight: 15 MB of WebAssembly' });
		try {
			const loaded = await loadTwilight();
			if (run !== this.#run) return void unloadTwilight(loaded);
			this.#loaded = loaded;
			// (The page's own business, like a lost EGL context: the GPU device behind the context can go away.)
			const device = loaded.device as GPUDevice;
			device.lost.then((info) => { if (run === this.#run && info.reason !== 'destroyed') this.#fail(run, `WebGPU device lost: ${info.message}`); });
			device.addEventListener('uncapturederror', (e) => console.warn('[horai] WebGPU error:', (e as GPUUncapturedErrorEvent).error.message));
			if (!this.#css[0]) this.#css = [this.#canvas.clientWidth || 640, this.#canvas.clientHeight || 400];
			this.#size = this.#bufferSize(this.#css);
			this.#pending = null;
			[this.#canvas.width, this.#canvas.height] = this.#size;
			this.#set({ kind: 'loading', message: 'Compiling shaders' });
			const scene = await this.#build(this.#canvas, device, loaded, (message) => run === this.#run && this.#set({ kind: 'loading', message }));
			if (run !== this.#run) return void (await scene.destroy());
			this.#scene = scene;
			this.#set({ kind: 'running', info: scene.info });
			this.#schedule();
		} catch (e) {
			console.error('[horai]', e);
			this.#fail(run, e instanceof Error ? e.message : String(e));
		}
	}

	#fail(run: number, message: string) {
		if (run !== this.#run) return;
		this.#run++;
		cancelAnimationFrame(this.#raf);
		this.#raf = 0;
		this.#set({ kind: 'error', message });
		void this.#teardown();
	}

	#schedule() {
		const go = this.#scene && this.#visible && !document.hidden && this.state.kind === 'running';
		if (go && !this.#raf && !this.#frame) {
			const run = this.#run;
			this.#raf = requestAnimationFrame(() => this.#tick(run));
		} else if (!go && this.#raf) {
			cancelAnimationFrame(this.#raf);
			this.#raf = 0;
		}
	}

	#tick(run: number) {
		this.#raf = 0;
		const scene = this.#scene;
		if (!scene || run !== this.#run) return;
		this.#frame = (async () => {
			if (this.#pending) {
				const [w, h] = (this.#size = this.#pending);
				this.#pending = null;
				scene.resize(w, h);
			}
			await scene.frame();
		})();
		this.#frame.then(() => {
			this.#frame = null;
			if (run === this.#run) this.#schedule();
		}, (e) => {
			this.#frame = null;
			console.error('[horai]', e);
			this.#fail(run, e instanceof Error ? e.message : String(e));
		});
	}

	async #teardown() {
		cancelAnimationFrame(this.#raf);
		this.#raf = 0;
		if (this.#frame) await this.#frame.catch(() => {});
		const scene = this.#scene, loaded = this.#loaded;
		this.#scene = null;
		this.#loaded = null;
		try { await scene?.destroy(); } catch (e) { console.warn('[horai] destroying the scene:', e); }
		if (loaded) unloadTwilight(loaded);
	}

	async destroy() {
		document.removeEventListener('visibilitychange', this.#onVisibility);
		this.#run++;
		await this.#teardown();
	}
}
