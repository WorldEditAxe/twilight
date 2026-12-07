// Autumn River: a forest valley at golden hour, drawn with OpenGL ES 3.2 through Twilight (which runs GL on WebGPU).
//
// This file is the program's main: it makes the GL context on the canvas, builds the scene, and runs the frame loop.
//   world.ts      the valley as functions: river, ground, wind         terrain.ts   the ground mesh
//   trees.ts      trees, grown branch by branch                        props.ts     stones, logs, ferns, grass, leaves
//   scatter.ts    where everything stands; instancing, detail levels   water.ts     the river's surface mesh
//   textures.ts   materials and the atlas of leaves, painted by GLSL   ibl.ts       image-based light from the sky
//   renderer.ts   the passes of a frame                                life.ts      falling leaves, fish, birds, dragonflies
//   camera.ts     the film, walking, flying                            input.ts     mouse, keys, touch
//   audio.ts      the soundscape, synthesized                          gl.ts, mesh.ts, math.ts   helpers
//   shaders/      GLSL ES 3.20
//
// start() is called from a click (so sound may begin); stop() frees everything.

import { createGL, GL_RENDERER, GL_VERSION } from '@worldeditaxe/twilight-web';
import { render as renderSound, renderStep, Soundscape, LAYERS, type Layer, type Listener } from './audio';
import type { GL } from './gl';
import { Camera, type Mode, type Surface } from './camera';
import { Input } from './input';
import { Renderer, type Quality } from './renderer';
import { Scatter } from './scatter';
import { Terrain } from './terrain';

export type { Quality, Mode };

export interface Stats {
	fps: number;
	/** Median frame time over the last second, in ms. */
	frameMs: number;
	/** Size of the picture in device pixels. */
	width: number;
	height: number;
	triangles: number;
	draws: number;
	renderer: string;
}

export interface StartOptions {
	canvas: HTMLCanvasElement;
	quality?: Quality;
	muted?: boolean;
	onProgress?: (stage: string, fraction: number) => void;
	onStats?: (stats: Stats) => void;
	/** The way of looking was changed (by the F key too), or the mouse was captured or released. */
	onMode?: (mode: Mode, pointerLocked: boolean) => void;
	onError?: (error: Error) => void;
}

export interface AutumnRiver {
	/** Runs or pauses the frame loop and the sound. */
	setRunning(running: boolean): void;
	/** The canvas's CSS size changed. */
	resize(): void;
	setQuality(quality: Quality): void;
	setMuted(muted: boolean): void;
	/** The film, on foot, or flying. */
	setMode(mode: Mode): void;
	/** Frees the GL context, the listeners and the audio. */
	dispose(): void;
}

/** Why the demo cannot run here, or null when it can. */
export function unsupported(): string | null {
	if (typeof navigator === 'undefined' || !('gpu' in navigator)) return 'this browser has no WebGPU.';
	return null;
}

/** Lets the page paint (the progress bar) between two heavy steps. */
const breathe = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

function median(values: number[]): number {
	const sorted = [...values].sort((a, b) => a - b);
	return sorted[sorted.length >> 1] ?? 0;
}

/** Device pixels per CSS pixel the picture is drawn at, at most: fixed per quality, never changed while running. */
const MAX_PIXEL_RATIO = { high: 1.5, low: 1 };

export async function start(options: StartOptions): Promise<AutumnRiver> {
	const { canvas } = options;
	const progress = options.onProgress ?? (() => {});
	let quality: Quality = options.quality ?? 'high';

	// Sound first: this is still inside the click.
	const sound = new Soundscape();
	void sound.start(options.muted ?? false);

	progress('Starting OpenGL ES on WebGPU', 0.02);
	let gl: GL;
	try {
		gl = await createGL({ canvas, profile: 'es', depth: false, stencil: false, antialias: false, alpha: false });
	} catch (e) {
		sound.dispose();
		throw e;
	}
	const rendererName = `${gl.glGetString(GL_VERSION) ?? ''} · ${gl.glGetString(GL_RENDERER) ?? ''}`;

	let renderer: Renderer, camera: Camera, scatter: Scatter;
	try {
		progress('Shaping the valley', 0.08);
		await breathe();
		const terrain = new Terrain();
		camera = new Camera(terrain);
		progress('Painting bark, stone and leaves', 0.16);
		await breathe();
		renderer = new Renderer(gl, terrain, quality);
		scatter = new Scatter(gl, terrain);
		await scatter.plant(async (fraction) => {
			progress(fraction < 0.5 ? 'Growing trees' : fraction < 0.7 ? 'Placing stones and logs' : 'Planting ferns and grass', 0.25 + 0.7 * fraction);
			await breathe();
		});
		renderer.scatter = scatter;
		camera.trunks = scatter.trunks;
		camera.stones = scatter.stones;
		camera.logs = scatter.logs;
		camera.onStep = (surface, force, landing) => sound.step(surface, force, landing);
	} catch (e) {
		sound.dispose();
		gl.destroy();
		throw e;
	}
	const input = new Input(canvas, camera, (mode, locked) => options.onMode?.(mode, locked));

	// -- size: the canvas, and with it every render target, has its CSS box's size times the device's pixel ratio
	// (capped per quality). Nothing adapts while running. ------------------------------------------------------------
	function fit(): void {
		const dpr = Math.min(window.devicePixelRatio || 1, MAX_PIXEL_RATIO[quality]);
		const width = Math.max(16, Math.round(canvas.clientWidth * dpr)), height = Math.max(16, Math.round(canvas.clientHeight * dpr));
		if (canvas.width !== width || canvas.height !== height) {
			canvas.width = width;                       // the default framebuffer is the canvas's drawing buffer
			canvas.height = height;
		}
		renderer.resize(width & ~1, height & ~1);
	}
	fit();

	// -- the loop ---------------------------------------------------------------------------------------------------
	let running = false, disposed = false, raf = 0, swapping = false, last = 0, time = 0;
	/** Development: the scene's time held still (null: running). */
	let frozenTime: number | null = null;
	/** Time between frames, and (in development) the time spent issuing a frame's GL calls. In ms. */
	const frameTimes: number[] = [], cpuTimes: number[] = [];
	let statsAt = 0;
	const push = (list: number[], value: number): void => {
		list.push(value);
		if (list.length > 900) list.shift();
	};

	function frame(now: number): void {
		raf = 0;
		if (!running || disposed) return;
		const elapsed = last ? now - last : 16.7;
		last = now;
		const dt = Math.min(elapsed / 1000, 0.1);
		time = frozenTime ?? time + dt;
		push(frameTimes, elapsed);
		const fail = (e: unknown): void => {
			running = false;
			options.onError?.(e instanceof Error ? e : new Error(String(e)));
		};
		try {
			const began = performance.now();
			camera.update(dt);
			renderer.fade = camera.fade;
			renderer.render(camera, time, canvas.width, canvas.height);
			// eglSwapBuffers. Its promise resolves when the GPU has finished the frame before this one: the next frame is
			// asked for only then, so the program never runs more than a frame ahead of the GPU.
			swapping = true;
			gl.swapBuffers().then(() => {
				swapping = false;
				if (running && !disposed && !raf) raf = requestAnimationFrame(frame);
			}, fail);
			if (import.meta.env.DEV) push(cpuTimes, performance.now() - began);
		} catch (e) {
			fail(e);
			return;
		}
		const f = camera.forward();
		sound.update({ position: camera.eye, right: [-f[2], 0, f[0]] }, time);
		if (now - statsAt > 500) {
			statsAt = now;
			const interval = median(frameTimes.slice(-60)) || 16.7;
			options.onStats?.({ fps: 1000 / interval, frameMs: interval, width: renderer.width, height: renderer.height, triangles: renderer.triangles, draws: renderer.draws, renderer: rendererName });
		}
	}

	const demo: AutumnRiver = {
		setRunning(next) {
			if (disposed || next === running) return;
			running = next;
			sound.setRunning(next);
			if (running) {
				last = 0;
				if (!swapping && !raf) raf = requestAnimationFrame(frame);
			} else if (raf) {
				cancelAnimationFrame(raf);
				raf = 0;
			}
		},
		resize: fit,
		setQuality(next) {
			if (next === quality) return;
			quality = next;
			renderer.setQuality(next);
			frameTimes.length = 0;
			fit();
		},
		setMuted: (muted) => sound.setMuted(muted),
		setMode: (mode) => input.setMode(mode),
		dispose() {
			if (disposed) return;
			disposed = true;
			running = false;
			if (raf) cancelAnimationFrame(raf);
			input.dispose();
			sound.dispose();
			renderer.dispose();
			gl.destroy();
		}
	};

	if (import.meta.env.DEV) {
		// For the test scripts: hold a view, read frame times, render the sound offline.
		(window as unknown as Record<string, unknown>).__autumn = {
			demo, camera, renderer, scatter, gl, frameTimes, cpuTimes,
			setTime: (t: number) => (time = t),
			freeze: (t: number | null) => (frozenTime = t),
			renderSound: (seconds: number, listener: Listener, solo: Layer | 'steps' | null, walking: Surface | null = null) => renderSound(seconds, listener, solo, walking),
			renderStep,
			layers: LAYERS
		};
	}
	progress('Ready', 1);
	return demo;
}

export function stop(demo: AutumnRiver): void {
	demo.dispose();
}
