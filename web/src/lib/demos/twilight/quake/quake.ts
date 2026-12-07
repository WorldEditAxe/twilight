// vkQuake on the page: the C engine compiled to wasm32 (ports/quake/), rendering with Vulkan through Twilight.
//
// The program is linked into Twilight's linear memory (--import-memory): its data and stack sit in a block reserved
// with loadTwilight({ reserve }) at an address fixed at link time, its heap is Twilight's allocator, and its functions
// sit in Twilight's function table (--import-table), so the function pointers Twilight's vkGetInstanceProcAddr returns
// are callable from C and the engine loads Vulkan as on the desktop. Its vk* imports are bound to Twilight's exports of
// those names and called directly, wasm to wasm, inside one "blocking allowed" scope (loaded.beginProgram): a command
// that waits for the GPU suspends the C stack through JSPI. The window-system calls go through
// @worldeditaxe/twilight-web/vulkan (createVk), which owns the canvas surfaces; they are hooked into Twilight
// (loaded.hookVulkan), so that the function pointers of those commands reach them too: the engine asks SDL for a
// surface, sdl_web.c calls vkCreateCanvasSurfaceTWILIGHT, and this page gives that call the canvas. The engine's endless frame loop yields once per frame in web_wait_frame, a suspending
// import that resumes at the next animation frame. The C library is wasi-libc over wasi.ts; input is input.ts and
// sound audio.ts.
import { base } from '#lib/base.ts';
import { loadTwilight, unloadTwilight, hasJspi, type Loaded } from '@worldeditaxe/twilight-web';
import { createVk, type Vk } from '@worldeditaxe/twilight-web/vulkan';
import { Wasi, WasiExit } from './wasi';
import { QuakeAudio, type AudioStats } from './audio';
import { QuakeInput } from './input';
import { openPortStore } from '../port-store';
import { graphicsCommands, scaleCommands, type Graphics } from './graphics';

/**
 * The build's files (ports/quake/build.sh) packed into a FragmentedFS store (ports/pack-store.mjs): manifest.json,
 * vkquake.wasm and id1/pak0.pak.gz in blobs of at most 4 MiB, each verified (SHA-256) and kept in the Cache Storage.
 */
const ASSETS = `${base}/ports/quake/store/`;
/** The block of Twilight's memory for the program's data (30 MiB) and stack (4 MiB), with room to spare. */
const REGION = 40 << 20;
/** Most pixels the canvas gets (the rest is scaled by the browser). */
const MAX_PIXELS = 2_400_000;
/** JavaScript Promise Integration (not yet in TypeScript's lib.dom). */
const JSPI = WebAssembly as unknown as {
	Suspending: new (f: (...args: any[]) => any) => (...args: any[]) => any;
	promising: (f: (...args: any[]) => any) => (...args: any[]) => Promise<any>;
};
/** ?quake-debug in the URL: name the recording command that failed (wraps them, slower). */
const debugCalls = typeof location !== 'undefined' && location.search.includes('quake-debug');

export class Unsupported extends Error {
	constructor(message: string) {
		super(message);
		this.name = 'Unsupported';
	}
}

export interface Manifest {
	engine: { name: string; commit: string };
	wasm: { file: string; size: number; sha256: string; regionBase: number };
	files: { path: string; size: number; sha256: string; gzip: { file: string; size: number }[] }[];
}

export interface QuakeStats {
	fps: number;
	/** Mean time between animation frames, and the engine's own share of a frame (Host_Frame and its Vulkan calls). */
	frameMs: number;
	cpuMs: number;
	worstMs: number;
	width: number;
	height: number;
	audio: AudioStats;
}

export interface QuakeOptions {
	canvas: HTMLCanvasElement;
	onProgress: (stage: string, fraction: number) => void;
	/** The engine stopped: an error (Sys_Error, a crash) or a quit (code 0). */
	onExit: (error: Error | null) => void;
	onLog?: (stream: 1 | 2, line: string) => void;
	onLockChange?: (locked: boolean, wanted: boolean) => void;
	muted?: boolean;
}

export interface QuakeHandle {
	stats(): QuakeStats;
	setMuted(muted: boolean): void;
	setPaused(paused: boolean): void;
	/** Runs a console command (as typed in Quake's console). */
	command(text: string): void;
	/** Applies graphics settings (graphics.ts); the render scale follows the canvas when it is resized. */
	setGraphics(graphics: Graphics): void;
	readonly input: QuakeInput;
	readonly manifest: Manifest;
	stop(): Promise<void>;
}

/** A frame loop being stopped: thrown into the suspended engine to unwind it. */
class Stopped extends Error {
	constructor() {
		super('stopped');
		this.name = 'Stopped';
	}
}

// -- downloads ----------------------------------------------------------------------------------------------------------

async function readAll(stream: ReadableStream<Uint8Array>, size: number): Promise<Uint8Array> {
	const out = new Uint8Array(size);
	let at = 0;
	const reader = stream.getReader();
	for (;;) {
		const { done, value } = await reader.read();
		if (done) break;
		if (at + value.byteLength > size) throw new Error('the game data is larger than its manifest says');
		out.set(value, at);
		at += value.byteLength;
	}
	if (at !== size) throw new Error(`the game data is ${at} bytes, not ${size}`);
	return out;
}

/** The value of an exported i32 global whose initializer is a constant (wasm-ld's __heap_base, __data_end ...). */
function exportedGlobal(bytes: Uint8Array, wanted: string): number | undefined {
	let i = 8;
	const dec = new TextDecoder();
	const leb = () => { let v = 0, s = 0, b: number; do { b = bytes[i++]; v |= (b & 0x7f) << s; s += 7; } while (b & 0x80); return v >>> 0; };
	const sleb = () => { let v = 0, s = 0, b: number; do { b = bytes[i++]; v |= (b & 0x7f) << s; s += 7; } while (b & 0x80); return s < 32 && b & 0x40 ? v | (-1 << s) : v; };
	const name = () => { const n = leb(); const s = dec.decode(bytes.subarray(i, i + n)); i += n; return s; };
	const limits = () => { const f = bytes[i++]; leb(); if (f & 1) leb(); };
	let imported = 0;
	const globals: (number | undefined)[] = [];
	while (i < bytes.length) {
		const id = bytes[i++];
		const size = leb();
		const end = i + size;
		if (id === 2) {
			for (let n = leb(); n--;) {
				name(); name();
				const k = bytes[i++];
				if (k === 0) leb(); else if (k === 1) { i++; limits(); } else if (k === 2) limits(); else if (k === 3) { i += 2; imported++; } else if (k === 4) { i++; leb(); }
			}
		} else if (id === 6) {
			for (let n = leb(); n--;) {
				i += 2;
				if (bytes[i] === 0x41) { i++; globals.push(sleb()); i++; } else { globals.push(undefined); while (bytes[i++] !== 0x0b) { /* skip */ } }
			}
		} else if (id === 7) {
			for (let n = leb(); n--;) {
				const nm = name();
				const k = bytes[i++];
				const idx = leb();
				if (k === 3 && nm === wanted) return globals[idx - imported];
			}
		}
		i = end;
	}
	return undefined;
}

// -- the canvas's size ----------------------------------------------------------------------------------------------------

function fitCanvas(canvas: HTMLCanvasElement): [number, number] {
	const dpr = Math.min(window.devicePixelRatio || 1, 2);
	let w = Math.max(320, Math.round(canvas.clientWidth * dpr));
	let h = Math.max(200, Math.round(canvas.clientHeight * dpr));
	const scale = Math.min(1, Math.sqrt(MAX_PIXELS / (w * h)));
	w = Math.round(w * scale);
	h = Math.round(h * scale);
	return [w, h];
}

// -- start ----------------------------------------------------------------------------------------------------------------

export async function startQuake(opts: QuakeOptions): Promise<QuakeHandle> {
	const { canvas, onProgress } = opts;
	if (!('gpu' in navigator)) throw new Unsupported('this browser has no WebGPU.');
	if (!hasJspi()) throw new Unsupported('this browser has no JavaScript Promise Integration (WebAssembly.Suspending), which the C engine needs to wait for the GPU and for the next frame.');

	// The audio context must be made in the click that started us, before any request; the module and the data load
	// meanwhile.
	const audio = new QuakeAudio();
	const audioReady = audio.start();
	audio.setMuted(!!opts.muted);

	onProgress('Reading the manifest', 0);
	const store = await openPortStore(ASSETS, { cachePrefix: 'vkquake-store-', staleCaches: ['vkquake-'] });
	const manifest = await store.readJson<Manifest>('manifest.json');
	// Each data file is in the store gzipped, as <path>.gz.
	const packed = await Promise.all(manifest.files.map((f) => store.stat(`${f.path}.gz`)));
	const total = manifest.wasm.size + packed.reduce((n, f) => n + f.size, 0);
	let received = 0;
	const progress = (n: number) => {
		received += n;
		onProgress(`Downloading ${(received / 1048576).toFixed(1)} of ${(total / 1048576).toFixed(1)} MB`, Math.min(0.9, (received / total) * 0.9));
	};

	const wasmBytes = store.readFile(manifest.wasm.file, { onBytes: progress });
	// The pak's blobs arrive side by side; the gzip stream is decompressed in order as they come.
	const files = Promise.all(
		manifest.files.map(async (f, i) => {
			const stream = store.stream(packed[i].path, { onBytes: progress }).pipeThrough(new DecompressionStream('gzip') as unknown as ReadableWritablePair<Uint8Array, Uint8Array>);
			return { path: f.path, data: await readAll(stream, f.size) };
		})
	);
	const twilight = loadTwilight({ reserve: REGION + 16 });

	const [bytes, data, loaded] = await Promise.all([wasmBytes, files, twilight]);
	await audioReady;
	onProgress('Starting the engine', 0.92);

	// The program was linked for the block's address: check it before anything is written there.
	const base = ((loaded.reserved ?? 0) + 15) & ~15;
	if (base !== manifest.wasm.regionBase) {
		unloadTwilight(loaded);
		throw new Error(`Twilight reserved the program's memory at ${base}, but vkquake.wasm was linked for ${manifest.wasm.regionBase} (rebuild ports/quake with REGION_BASE=${base})`);
	}
	const top = exportedGlobal(bytes, '__heap_base') ?? Infinity;
	if (top > base + REGION) {
		unloadTwilight(loaded);
		throw new Error(`vkquake.wasm needs ${((top - base) / 1048576).toFixed(1)} MiB of data and stack, more than the ${REGION >> 20} MiB reserved`);
	}
	// Its functions go into Twilight's function table, after Twilight's own.
	const table = loaded.programTable(bytes as BufferSource);
	if (!table) {
		unloadTwilight(loaded);
		throw new Error('vkquake.wasm does not import Twilight\'s function table (rebuild ports/quake)');
	}
	const module = await WebAssembly.compile(bytes as BufferSource);

	return run({ opts, manifest, loaded, module, table, base, data, audio });
}

interface RunArgs {
	opts: QuakeOptions;
	manifest: Manifest;
	loaded: Loaded;
	module: WebAssembly.Module;
	table: WebAssembly.Table;
	base: number;
	data: { path: string; data: Uint8Array }[];
	audio: QuakeAudio;
}

async function run({ opts, manifest, loaded, module, table, base, data, audio }: RunArgs): Promise<QuakeHandle> {
	const { canvas } = opts;
	const x = loaded.instance.exports as Record<string, any>;
	const memory = x.memory as WebAssembly.Memory;
	const vk: Vk = createVk(loaded);
	const input = new QuakeInput(canvas);
	input.onLockChange = (locked, wanted) => opts.onLockChange?.(locked, wanted);

	const [w0, h0] = fitCanvas(canvas);
	canvas.width = w0;
	canvas.height = h0;

	// -- the file system: the game data, and what earlier visits saved ----------------------------------------------------
	const wasi = new Wasi({
		// +host_maxfps 0: the page's animation frames pace the game (after the configs: quake.rc runs the command line last).
		args: ['vkquake', '-basedir', '/quake', '+host_maxfps', '0'],
		memory: () => memory,
		print: (stream, line) => {
			opts.onLog?.(stream, line);
			if (stream === 2) console.warn('[quake]', line);
			else console.log('[quake]', line);
		},
		persist: ['/home/quake/', '/quake/id1/']
	});
	for (const f of data) wasi.addFile(`/quake/${f.path}`, f.data);
	wasi.mkdirs('/home/quake');
	await wasi.restore();

	// -- the page's imports (web.h) ---------------------------------------------------------------------------------------
	const dv = () => new DataView(memory.buffer);
	const cstr = (p: number) => {
		const b = new Uint8Array(memory.buffer, p);
		const n = b.indexOf(0);
		return new TextDecoder().decode(b.slice(0, n < 0 ? 0 : n));
	};
	let fatal: string | null = null;
	let stopping = false;
	let paused = false;
	let frameResolve: (() => void) | null = null;
	let frameReject: ((e: Error) => void) | null = null;
	let resumedAt = 0;
	let lastTick = 0;
	const frameTimes: number[] = [];
	const cpuTimes: number[] = [];
	const pending: string[] = [];
	let graphics: Graphics | null = null;

	const tick = (t: number) => {
		if (stopping) return;
		if (paused) { requestAnimationFrame(tick); return; }
		// The canvas follows its box on the page; the engine hears of a new size as a window resize.
		const [w, h] = fitCanvas(canvas);
		if (w !== canvas.width || h !== canvas.height) {
			canvas.width = w;
			canvas.height = h;
			input.resize(w, h);
			if (graphics) pending.push(...scaleCommands(graphics, w, h));
		}
		if (lastTick) { frameTimes.push(t - lastTick); if (frameTimes.length > 120) frameTimes.shift(); }
		lastTick = t;
		const resolve = frameResolve;
		frameResolve = frameReject = null;
		resumedAt = performance.now();
		resolve?.();
	};

	const web: Record<string, any> = {
		wait_frame: new JSPI.Suspending(() => {
			if (resumedAt) { cpuTimes.push(performance.now() - resumedAt); if (cpuTimes.length > 120) cpuTimes.shift(); }
			wasi.flushLines();
			return new Promise<void>((resolve, reject) => {
				if (stopping) return reject(new Stopped());
				frameResolve = resolve;
				frameReject = reject;
				requestAnimationFrame(tick);
			});
		}),
		canvas_size(pw: number, ph: number) {
			dv().setInt32(pw, canvas.width, true);
			dv().setInt32(ph, canvas.height, true);
		},
		poll_event(p: number) {
			const e = input.poll();
			if (!e) return 0;
			const d = dv();
			d.setInt32(p, e.type, true);
			d.setInt32(p + 4, e.a, true);
			d.setInt32(p + 8, e.b, true);
			d.setInt32(p + 12, e.c, true);
			d.setFloat32(p + 16, e.x, true);
			d.setFloat32(p + 20, e.y, true);
			return 1;
		},
		relative_mouse(on: number) {
			input.setRelative(!!on);
		},
		set_cursor(kind: number) {
			input.setCursor(kind);
		},
		audio_rate() {
			return audio.rate;
		},
		audio_wanted() {
			return audio.wanted();
		},
		audio_push(p: number, frames: number) {
			audio.push(new Int16Array(memory.buffer.slice(p, p + frames * 4)));
		},
		next_command(p: number, size: number) {
			const text = pending.shift();
			if (text === undefined) return 0;
			const b = new TextEncoder().encode(text).subarray(0, size - 1);
			const out = new Uint8Array(memory.buffer, p, b.length + 1);
			out.set(b);
			out[b.length] = 0;
			return 1;
		},
		fatal(p: number) {
			fatal = cstr(p);
		}
	};

	// -- Vulkan: Twilight's exports; the window system through createVk (canvas surfaces) ------------------------------------
	const u32 = (p: number) => dv().getUint32(p, true);
	const strings = (p: number, n: number) => Array.from({ length: n }, (_, i) => cstr(u32(p + 4 * i)));
	const wsi: Record<string, (...a: any[]) => Promise<any>> = {
		// VkInstanceCreateInfo on wasm32: pNext 4, flags 8, pApplicationInfo 12, layers 16/20, extensions 24/28. Given to
		// createVk as an object so that it sees VK_TWILIGHT_canvas_surface among the extensions.
		vkCreateInstance: (info: number, _alloc: number, out: number) =>
			vk.vkCreateInstance({
				pNext: u32(info + 4) || undefined,
				flags: u32(info + 8),
				pApplicationInfo: u32(info + 12) || undefined,
				ppEnabledLayerNames: strings(u32(info + 20), u32(info + 16)),
				ppEnabledExtensionNames: strings(u32(info + 28), u32(info + 24))
			} as any, null, out),
		vkEnumerateInstanceExtensionProperties: (layer: number, count: number, props: number) =>
			vk.vkEnumerateInstanceExtensionProperties(layer || null, count, props || null),
		// VkCanvasSurfaceCreateInfoTWILIGHT (vk_twilight.h): canvas at 12, a number this page gives meaning to (0: ours).
		vkCreateCanvasSurfaceTWILIGHT: (instance: number, info: number, _alloc: number, out: number) => {
			const which = u32(info + 12);
			if (which !== 0) return Promise.resolve(-7);
			return vk.vkCreateCanvasSurfaceTWILIGHT(instance as any, { canvas }, null, out);
		},
		vkDestroySurfaceKHR: (instance: number, surface: bigint) => vk.vkDestroySurfaceKHR(instance as any, surface as any, null),
		vkGetPhysicalDeviceSurfaceCapabilitiesKHR: (pd: number, surface: bigint, out: number) => vk.vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd as any, surface as any, out as any),
		vkGetPhysicalDeviceSurfaceFormatsKHR: (pd: number, surface: bigint, count: number, formats: number) =>
			vk.vkGetPhysicalDeviceSurfaceFormatsKHR(pd as any, surface as any, count as any, (formats || null) as any),
		vkCreateSwapchainKHR: (device: number, info: number, _alloc: number, out: number) => vk.vkCreateSwapchainKHR(device as any, info as any, null, out as any),
		vkDestroySwapchainKHR: (device: number, swapchain: bigint) => vk.vkDestroySwapchainKHR(device as any, swapchain as any, null),
		vkAcquireNextImageKHR: (device: number, swapchain: bigint, timeout: bigint, semaphore: bigint, fence: bigint, out: number) =>
			vk.vkAcquireNextImageKHR(device as any, swapchain as any, timeout as any, semaphore as any, fence as any, out as any),
		vkQueuePresentKHR: (queue: number, info: number) => vk.vkQueuePresentKHR(queue as any, info as any)
	};
	// The same functions for the function pointers of these commands (vkGetInstanceProcAddr / vkGetDeviceProcAddr).
	for (const [name, f] of Object.entries(wsi)) {
		if (!loaded.hookVulkan(name, f)) throw new Error(`Twilight cannot take the page's ${name}`);
	}
	const missing: string[] = [];
	const vkImport = (name: string): ((...a: any[]) => any) => {
		if (wsi[name]) return new JSPI.Suspending(wsi[name]);
		if (typeof x[name] !== 'function') {
			missing.push(name);
			return () => {
				throw new Error(`vkquake.wasm called ${name}, which Twilight does not export`);
			};
		}
		// Called directly: a wait for the GPU suspends the C stack (the program runs in a blocking scope, below).
		const named = (f: (...a: any[]) => any) => (...a: any[]) => {
			try {
				return f(...a);
			} catch (e) {
				console.error(`[quake] ${name} failed:`, e);
				throw e;
			}
		};
		return debugCalls ? named(x[name]) : x[name];
	};

	const imports: WebAssembly.Imports = { env: { memory, __indirect_function_table: table }, web, twilight: { twilight_alloc: x.twilight_alloc, twilight_free: x.twilight_free }, wasi_snapshot_preview1: wasi.imports };
	for (const imp of WebAssembly.Module.imports(module)) {
		if (imp.module === 'env' && imp.kind === 'function') (imports.env as Record<string, unknown>)[imp.name] = vkImport(imp.name);
		else if (imp.module === 'wasi_snapshot_preview1' && !(imp.name in wasi.imports)) throw new Error(`vkquake.wasm imports ${imp.module}.${imp.name}, which wasi.ts lacks`);
	}
	// A Vulkan command the program links that Twilight lacks is an error, not a stub that answers for it.
	if (missing.length) throw new Error(`vkquake.wasm imports Vulkan commands Twilight does not export: ${missing.join(' ')}`);

	// Data segments fill the block as the module is instantiated; the rest (bss, stack) must be zero.
	new Uint8Array(memory.buffer, base, REGION).fill(0);
	const instance = await WebAssembly.instantiate(module, imports);
	const start = JSPI.promising(instance.exports._start as () => void);

	const finished = (async (): Promise<void> => {
		let error: Error | null = null;
		const endProgram = loaded.beginProgram();
		try {
			await start();
		} catch (e) {
			if (e instanceof Stopped) return;
			if (!(e instanceof WasiExit)) console.error('[quake] the engine stopped:', e instanceof Error ? e.stack : e);
			if (e instanceof WasiExit) error = e.code === 0 ? null : new Error(fatal ?? `the engine exited with status ${e.code}`);
			else error = e instanceof Error ? new Error(fatal ? `${fatal} (${e.message})` : e.message) : new Error(String(e));
		} finally {
			endProgram();
		}
		wasi.flushLines();
		if (!stopping) opts.onExit(error);
	})();
	opts.onProgress('Running', 1);

	return {
		manifest,
		input,
		stats(): QuakeStats {
			const mean = (a: number[]) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0);
			const frameMs = mean(frameTimes);
			return {
				fps: frameMs ? 1000 / frameMs : 0,
				frameMs,
				cpuMs: mean(cpuTimes),
				worstMs: frameTimes.length ? Math.max(...frameTimes) : 0,
				width: canvas.width,
				height: canvas.height,
				audio: { ...audio.stats }
			};
		},
		setMuted: (m) => audio.setMuted(m),
		setPaused(p) {
			paused = p;
			void audio.suspend(p);
			if (!p) lastTick = 0;
		},
		command(text: string) {
			pending.push(text);
		},
		setGraphics(g) {
			graphics = { ...g };
			pending.push(...graphicsCommands(g, canvas.width, canvas.height));
		},
		async stop() {
			if (stopping) return;
			stopping = true;
			frameReject?.(new Stopped());
			await Promise.race([finished, new Promise((r) => setTimeout(r, 1000))]);
			input.destroy();
			audio.close();
			await wasi.close();
			unloadTwilight(loaded);
		}
	};
}
