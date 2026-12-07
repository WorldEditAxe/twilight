// RBDOOM-3-BFG on the page: the C++ engine compiled to wasm32 (ports/rbdoom3/), rendering with its Vulkan renderer
// (NVRHI's Vulkan backend) through Twilight, Vulkan on WebGPU.
//
// As the vkQuake port (../quake/quake.ts): the program is linked into Twilight's linear memory (--import-memory), its
// data and stack in a block reserved with loadTwilight({ reserve }) at an address fixed at link time, its heap
// Twilight's allocator, and its functions in Twilight's function table (--import-table), so the function pointers
// Twilight's vkGetInstanceProcAddr returns are callable from C and the engine loads Vulkan as on the desktop (vulkan.hpp's
// dispatcher, NVRHI, VMA). Its vk* imports are bound to Twilight's exports of those names and called directly, wasm to
// wasm, inside one "blocking allowed" scope (loaded.beginProgram): a command that waits for the GPU suspends the C stack
// through JSPI. The window system goes through @worldeditaxe/twilight-web/vulkan (createVk), hooked into Twilight
// (loaded.hookVulkan) so that the function pointers of those commands reach it too: web_vkimp.cpp makes its surface with
// vkCreateCanvasSurfaceTWILIGHT and this page gives that call the canvas. The engine's frame loop yields once per frame
// in web_wait_frame, a suspending import resumed at the next animation frame.
//
// The game data is one archive (tools/make-data.py): data.bin, every file gzipped on its own, and data.json, its
// index. Its files are mounted lazily under /doom3/base: the part of the archive a map's load reads (the files in the
// order a recorded run first read them) is downloaded before the engine starts, the rest only if the engine opens a file
// of it (path_open suspends meanwhile).
import { base } from '#lib/base.ts';
import { loadTwilight, unloadTwilight, hasJspi, type Loaded } from '@worldeditaxe/twilight-web';
import { createVk, type Vk } from '@worldeditaxe/twilight-web/vulkan';
import type { FragmentedNode } from 'fragmentedfs';
import { Wasi, WasiExit } from './wasi';
import { Doom3Audio, type AudioStats } from './audio';
import { Doom3Input } from './input';
import { openPortStore } from '../port-store';

/** The build (ports/rbdoom3/build.sh) packed into a FragmentedFS store (ports/pack-store.mjs). */
const ASSETS = `${base}/ports/rbdoom3/store/`;
/** `?doom3-verbose`: every line the engine prints also goes to the browser's console. */
const VERBOSE = typeof location !== 'undefined' && new URLSearchParams(location.search).has('doom3-verbose');
/** The block of Twilight's memory for the program's data (32 MiB) and stack (8 MiB), with room to spare. */
const REGION = 48 << 20;
/** JavaScript Promise Integration (not yet in TypeScript's lib.dom). */
const JSPI = WebAssembly as unknown as {
	Suspending: new (f: (...args: any[]) => any) => (...args: any[]) => any;
	promising: (f: (...args: any[]) => any) => (...args: any[]) => Promise<any>;
};

export class Unsupported extends Error {
	constructor(message: string) {
		super(message);
		this.name = 'Unsupported';
	}
}

export interface Manifest {
	engine: { name: string; commit: string };
	wasm: { file: string; size: number; sha256: string; regionBase: number };
	data: { index: string; archive: string; size: number };
	/** The command line: the console commands the engine starts with (+set ..., +map ...). */
	args: string[];
}

/** data.json: [path, size, offset, stored size, deflated (1) or stored (0)] per file; the first `boot` are a map's load. */
interface DataIndex {
	format: 1;
	boot: number;
	bootBytes: number;
	files: [string, number, number, number, number][];
}

export interface Doom3Stats {
	fps: number;
	/** Mean time between animation frames, and the engine's own share of a frame (its frame and Vulkan calls). */
	frameMs: number;
	cpuMs: number;
	worstMs: number;
	width: number;
	height: number;
	audio: AudioStats;
	/** Files and bytes of the archive fetched after the start (opened outside the boot set). */
	lateFiles: number;
	lateBytes: number;
	/** Size of the linear memory (Twilight's and the program's), bytes. */
	memory: number;
	/** Files the engine is waiting for. */
	loading: string[];
	/** What the engine is suspended in now ('' when it runs or waits for the next frame). */
	suspended: string;
}

export interface Doom3Options {
	canvas: HTMLCanvasElement;
	onProgress: (stage: string, fraction: number) => void;
	/** The engine stopped: an error (Sys_Error, a crash) or a quit (code 0). */
	onExit: (error: Error | null) => void;
	onLog?: (stream: 1 | 2, line: string) => void;
	onLockChange?: (locked: boolean, wanted: boolean) => void;
	muted?: boolean;
	/** Render scale: the canvas's pixels per CSS pixel are min(devicePixelRatio, scale). */
	scale?: number;
	/** Console commands to run after the start (appended to the manifest's command line). */
	extraArgs?: string[];
	/** Tests: keep running while the page is hidden (frames by timer; a hidden page gets no animation frames). */
	runHidden?: boolean;
	/** Debugging: log every Vulkan command (other than the recording ones) that returns an error code. */
	logVkErrors?: boolean;
}

export interface Doom3Handle {
	stats(): Doom3Stats;
	setMuted(muted: boolean): void;
	/** The page's pause, whatever the game is doing: the frames and the sound stop, and input waits for the resume. */
	setPaused(paused: boolean): void;
	/** Runs a console command. */
	command(text: string): void;
	/** Sets the render scale (canvas pixels per CSS pixel, at most the device pixel ratio). */
	setScale(scale: number): void;
	/** Lazy files the engine read so far, in the order it first read them (for make-data.py --order). */
	trace(): string[];
	/** Files the engine wrote under a path (tools: the conversions it made, for tools/make-data.py). */
	written(prefix: string): [string, Uint8Array][];
	/** Time spent in each window-system command (calls, milliseconds), since the last call. */
	waits(): Record<string, [number, number]>;
	/** Time the engine spent in Twilight's commands that wait for the GPU or hand it work (calls, milliseconds, since the first
	 *  call: Twilight counts from then on), by name; null with a Twilight that does not count them. */
	apiTime(): Record<string, [number, number]> | null;
	/** Frames run so far (the engine's passes of its frame loop). */
	frames(): number;
	readonly input: Doom3Input;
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

/** Inflates a zlib stream (make-data.py's zlib.compress). */
async function inflate(data: Uint8Array): Promise<Uint8Array> {
	const stream = new Blob([data as BlobPart]).stream().pipeThrough(new DecompressionStream('deflate') as unknown as ReadableWritablePair<Uint8Array, Uint8Array>);
	return new Uint8Array(await new Response(stream).arrayBuffer());
}

/** The canvas's drawing buffer: its CSS size times min(devicePixelRatio, scale). Fixed: never adapted to the frame rate. */
function fitCanvas(canvas: HTMLCanvasElement, scale: number): [number, number] {
	const ratio = Math.min(window.devicePixelRatio || 1, scale);
	return [Math.max(320, Math.round(canvas.clientWidth * ratio)), Math.max(200, Math.round(canvas.clientHeight * ratio))];
}

// -- start ----------------------------------------------------------------------------------------------------------------

export async function startDoom3(opts: Doom3Options): Promise<Doom3Handle> {
	const { onProgress } = opts;
	if (!('gpu' in navigator)) throw new Unsupported('this browser has no WebGPU.');
	if (!hasJspi()) throw new Unsupported('this browser has no JavaScript Promise Integration (WebAssembly.Suspending), which the C++ engine needs to wait for the GPU, for files and for the next frame.');

	// The audio context must be made in the click that started us, before any request.
	const audio = new Doom3Audio();
	const audioReady = audio.start();
	audio.setMuted(!!opts.muted);

	onProgress('Reading the manifest', 0);
	const store = await openPortStore(ASSETS, { cachePrefix: 'rbdoom3-store-' });
	const manifest = await store.readJson<Manifest>('manifest.json');
	const index = await store.readJson<DataIndex>(manifest.data.index);

	// The archive is read in ranges: the boot part whole, later files one by one.
	const fs = store.fs;
	const archive: FragmentedNode | undefined = await fs.lookup(fs.root, manifest.data.archive);
	if (!archive) throw new Error(`no ${manifest.data.archive} in the store`);
	const handle = await fs.open!(archive, 0);
	const readRange = async (offset: number, length: number): Promise<Uint8Array> => {
		const data = await fs.read!(archive, handle, BigInt(offset), length);
		if (data.byteLength !== length) throw new Error(`${manifest.data.archive}: short read at ${offset}`);
		return data;
	};

	const total = manifest.wasm.size + index.bootBytes;
	let received = 0;
	const progress = (n: number) => {
		received += n;
		onProgress(`Downloading ${(received / 1048576).toFixed(0)} of ${(total / 1048576).toFixed(0)} MB`, Math.min(0.9, (received / total) * 0.9));
	};
	const wasmBytes = store.readFile(manifest.wasm.file, { onBytes: progress });
	// The boot part in pieces of 4 MiB, all asked for at once (the store fetches their blobs side by side).
	const PIECE = 4 << 20;
	const boot = new Uint8Array(index.bootBytes);
	const pieces: Promise<void>[] = [];
	for (let at = 0; at < index.bootBytes; at += PIECE) {
		const n = Math.min(PIECE, index.bootBytes - at);
		pieces.push(readRange(at, n).then((d) => { boot.set(d, at); progress(n); }));
	}
	const twilight = loadTwilight({ reserve: REGION + 16 });
	const [bytes, loaded] = await Promise.all([wasmBytes, twilight, Promise.all(pieces)]).then(([b, l]) => [b, l] as const);
	await audioReady;
	onProgress('Starting the engine', 0.92);

	const base = ((loaded.reserved ?? 0) + 15) & ~15;
	if (base !== manifest.wasm.regionBase) {
		unloadTwilight(loaded);
		throw new Error(`Twilight reserved the program's memory at ${base}, but rbdoom3.wasm was linked for ${manifest.wasm.regionBase} (rebuild ports/rbdoom3 with REGION_BASE=${base})`);
	}
	const top = exportedGlobal(bytes, '__heap_base') ?? Infinity;
	if (top > base + REGION) {
		unloadTwilight(loaded);
		throw new Error(`rbdoom3.wasm needs ${((top - base) / 1048576).toFixed(1)} MiB of data and stack, more than the ${REGION >> 20} MiB reserved`);
	}
	// Its functions go into Twilight's function table, after Twilight's own.
	const table = loaded.programTable(bytes as BufferSource);
	if (!table) {
		unloadTwilight(loaded);
		throw new Error("rbdoom3.wasm does not import Twilight's function table (rebuild ports/rbdoom3)");
	}
	const module = await WebAssembly.compile(bytes as BufferSource);
	return run({ opts, manifest, index, boot, readRange, loaded, module, table, base, audio });
}

interface RunArgs {
	opts: Doom3Options;
	manifest: Manifest;
	index: DataIndex;
	boot: Uint8Array;
	readRange: (offset: number, length: number) => Promise<Uint8Array>;
	loaded: Loaded;
	module: WebAssembly.Module;
	table: WebAssembly.Table;
	base: number;
	audio: Doom3Audio;
}

async function run({ opts, manifest, index, boot, readRange, loaded, module, table, base, audio }: RunArgs): Promise<Doom3Handle> {
	const { canvas } = opts;
	const x = loaded.instance.exports as Record<string, any>;
	const memory = x.memory as WebAssembly.Memory;
	const vk: Vk = createVk(loaded);
	const input = new Doom3Input(canvas);
	input.onLockChange = (locked, wanted) => opts.onLockChange?.(locked, wanted);
	let scale = opts.scale ?? 1;

	const [w0, h0] = fitCanvas(canvas, scale);
	canvas.width = w0;
	canvas.height = h0;

	// -- the file system: the game data (lazy), and what earlier visits saved ----------------------------------------------
	const opened: string[] = [];
	const wasi = new Wasi({
		args: ['rbdoom3', ...manifest.args, ...(opts.extraArgs ?? [])],
		memory: () => memory,
		print: (stream, line) => {
			opts.onLog?.(stream, line);
			// The engine prints well over a thousand lines while it loads (most of them warnings about the demo's missing
			// assets): only its errors go to the browser's console; `?doom3-verbose` passes everything through.
			if (VERBOSE) console.log('[doom3]', line);
			else if (/\b(ERROR|FATAL)\b/.test(line)) console.error('[doom3]', line);
		},
		persist: ['/home/doom3/']
	});
	wasi.onRead = (path) => opened.push(path);
	let lateFiles = 0, lateBytes = 0;
	for (const [path, size, offset, stored, deflated] of index.files) {
		const inBoot = offset + stored <= boot.length;
		wasi.addLazyFile(`/doom3/base/${path}`, size, async () => {
			let data: Uint8Array;
			if (inBoot) data = boot.subarray(offset, offset + stored);
			else {
				data = await readRange(offset, stored);
				lateFiles++;
				lateBytes += stored;
			}
			return deflated ? inflate(data) : data;
		});
	}
	wasi.mkdirs('/home/doom3');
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
	let frameCount = 0;
	let apiBuf = 0;
	const pending: string[] = [];

	const tick = (t: number) => {
		if (stopping) return;
		if (paused) { if (opts.runHidden && document.hidden) setTimeout(() => tick(performance.now()), 50); else requestAnimationFrame(tick); return; }
		// The canvas follows its box on the page at the fixed render scale; the engine hears of it as a window resize.
		const [w, h] = fitCanvas(canvas, scale);
		if (w !== canvas.width || h !== canvas.height) {
			canvas.width = w;
			canvas.height = h;
			input.resize(w, h);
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
			frameCount++;
			wasi.flushLines();
			return new Promise<void>((resolve, reject) => {
				if (stopping) return reject(new Stopped());
				frameResolve = resolve;
				frameReject = reject;
				if (opts.runHidden && document.hidden) setTimeout(() => tick(performance.now()), 4);
				else requestAnimationFrame(tick);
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
		audio_rate() {
			return audio.rate;
		},
		audio_wanted() {
			return audio.wanted();
		},
		audio_push(p: number, frames: number, rate: number) {
			audio.push(new Int16Array(memory.buffer.slice(p, p + frames * 4)), rate);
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
		},
		now() {
			return performance.now();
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
	let waited: Record<string, [number, number]> = {};
	let suspended = '';
	/** The page's window-system commands, timed (the waits of a frame's acquire and present). */
	const timed = (name: string, f: (...a: any[]) => Promise<any>) => async (...a: any[]) => {
		const t0 = performance.now();
		suspended = name;
		try {
			return await f(...a);
		} finally {
			suspended = '';
			const w = (waited[name] ??= [0, 0]);
			w[0]++;
			w[1] += performance.now() - t0;
		}
	};
	// The same functions for the function pointers of these commands (vkGetInstanceProcAddr / vkGetDeviceProcAddr).
	for (const [name, f] of Object.entries(wsi)) {
		wsi[name] = timed(name, f);
		if (!loaded.hookVulkan(name, wsi[name])) throw new Error(`Twilight cannot take the page's ${name}`);
	}
	const missing: string[] = [];
	const vkImport = (name: string): ((...a: any[]) => any) => {
		if (wsi[name]) return new JSPI.Suspending(wsi[name]);
		if (typeof x[name] !== 'function') {
			missing.push(name);
			return () => {
				throw new Error(`rbdoom3.wasm called ${name}, which Twilight does not export`);
			};
		}
		// Called directly: a wait for the GPU suspends the C stack (the program runs in a blocking scope, below).
		if (opts.logVkErrors && !name.startsWith('vkCmd')) {
			const f = x[name];
			return (...a: any[]) => {
				const r = f(...a);
				if (typeof r === 'number' && r < 0) console.warn(`[doom3] ${name} returned ${r}`, a.map(String).join(' '));
				return r;
			};
		}
		return x[name];
	};

	// A read may wait for a lazy file: the only WASI calls imported through JSPI.
	const wasiImports: Record<string, any> = { ...wasi.imports, fd_read: new JSPI.Suspending(wasi.imports.fd_read), fd_pread: new JSPI.Suspending(wasi.imports.fd_pread) };
	const imports: WebAssembly.Imports = { env: { memory, __indirect_function_table: table }, web, twilight: { twilight_alloc: x.twilight_alloc, twilight_free: x.twilight_free }, wasi_snapshot_preview1: wasiImports };
	for (const imp of WebAssembly.Module.imports(module)) {
		if (imp.module === 'env' && imp.kind === 'function') (imports.env as Record<string, unknown>)[imp.name] = vkImport(imp.name);
		else if (imp.module === 'wasi_snapshot_preview1' && !(imp.name in wasi.imports)) throw new Error(`rbdoom3.wasm imports ${imp.module}.${imp.name}, which wasi.ts lacks`);
	}
	// A Vulkan command the program links that Twilight lacks is an error, not a stub that answers for it.
	if (missing.length) throw new Error(`rbdoom3.wasm imports Vulkan commands Twilight does not export: ${missing.join(' ')}`);

	// Data segments fill the block as the module is instantiated; the rest (bss, stack) must be zero.
	new Uint8Array(memory.buffer, base, REGION).fill(0);
	const instance = await WebAssembly.instantiate(module, imports);
	const start = JSPI.promising(instance.exports._start as () => void);

	// (A debugging build of Twilight keeps its last panic message: read on a crash.)
	const panicMessage = typeof x.twilight_debug_panic_message === 'function' ? (x.twilight_debug_panic_message() as number) : 0;
	const finished = (async (): Promise<void> => {
		let error: Error | null = null;
		const endProgram = loaded.beginProgram();
		try {
			await start();
		} catch (e) {
			if (e instanceof Stopped) return;
			if (!(e instanceof WasiExit)) console.error('[doom3] the engine stopped:', e instanceof Error ? e.stack : e);
			if (panicMessage && cstr(panicMessage)) console.error('[doom3] Twilight panicked:', cstr(panicMessage));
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
		stats(): Doom3Stats {
			const mean = (a: number[]) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0);
			const frameMs = mean(frameTimes);
			return {
				fps: frameMs ? 1000 / frameMs : 0,
				frameMs,
				cpuMs: mean(cpuTimes),
				worstMs: frameTimes.length ? Math.max(...frameTimes) : 0,
				width: canvas.width,
				height: canvas.height,
				audio: { ...audio.stats },
				lateFiles,
				lateBytes,
				memory: memory.buffer.byteLength,
				loading: [...wasi.loading],
				suspended
			};
		},
		setMuted: (m) => audio.setMuted(m),
		setPaused(p) {
			paused = p;
			input.setPaused(p);
			void audio.suspend(p);
			if (!p) lastTick = 0;
		},
		command(text: string) {
			pending.push(text);
		},
		setScale(s: number) {
			scale = s;
		},
		trace: () => [...opened],
		written: (prefix) => wasi.written(prefix),
		waits() {
			const w = waited;
			waited = {};
			return w;
		},
		apiTime() {
			if (typeof x.twilight_vk_api_time !== 'function') return null;
			const names = ['submit', 'present', 'acquire', 'wait_for_fences', 'fence_status', 'reset_fences', 'wait_idle', 'wait_for_present', 'wait_semaphores', 'query_results'];
			apiBuf ||= x.twilight_alloc(names.length * 16) as number;
			const n = Math.min(names.length, x.twilight_vk_api_time(apiBuf, names.length) as number);
			const f = new Float64Array(memory.buffer, apiBuf, 2 * n);
			const out: Record<string, [number, number]> = {};
			for (let i = 0; i < n; i++) out[names[i]] = [f[2 * i], f[2 * i + 1]];
			return out;
		},
		frames: () => frameCount,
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
