// The page side of an OpenGL program ported with the Twilight SDL2 backend (ports/sdl2/): it runs the program's wasm in
// Twilight's memory and implements web.h (ports/sdl2/include/web.h), the imports of module "web".
//
// Used by the PrBoom+, ioquake3 and glmark2 ports (../prboom/, ../ioq3/, ../glmark2/), and meant for every C program
// built against ports/sdl2. The API: startGLPort(GLPortOptions) -> GLPortHandle (stats, setMuted, setPaused, stop).
// Options beyond the example below: region (bytes for data + stack, default 32 MiB), resizable (the drawing buffer
// follows the canvas's box, RESIZE events), maxPixels, muted, onLog, onLockChange, lockOnClick, imports (more import
// modules).
//
//   const port = await startGLPort({
//     name: 'prboom',                                  // console prefix, cache and error names
//     store: `${base}/ports/prboom/store/`,            // FragmentedFS store (ports/pack-store.mjs) with manifest.json
//     canvas,
//     root: '/doom',                                   // where manifest.files go
//     args: (w, h) => ['prboom-plus', '-geom', `${w}x${h}w`], // argv, from the canvas's drawing-buffer size
//     env: { HOME: '/home/doom' }, dirs: ['/home/doom/.prboom-plus'],
//     persist: ['/home/doom/'], db: 'prboom-web',      // files the program writes under these prefixes stay (IndexedDB)
//     onProgress, onExit
//   });
//   port.stop();
//
// The store's manifest.json (written by the port's build.sh):
//   { engine: { name, commit }, wasm: { file, size, sha256, regionBase },
//     files: [{ path, size, sha256, gzip? }] }        // gzip: the store holds <path>.gz, decompressed as it arrives
//
// How the program runs (as vkQuake's, ../quake/quake.ts): it is linked into Twilight's linear memory (--import-memory,
// --global-base=regionBase), its data and stack in the block loadTwilight({ reserve }) gives first (an address that
// depends only on Twilight's wasm: checked against the manifest before anything runs), its heap Twilight's allocator
// (twilight_malloc.c of ports/sdl2), and its functions in Twilight's function table (--import-table
// --table-base=65536). Each of its env.gl* imports is Twilight's export of that name, called directly; a gl* function
// Twilight lacks is an error at start, never a stub. SDL_GL_GetProcAddress (web.gl_proc) appends Twilight's export to
// the function table and returns its index, so function pointers are Twilight's functions too. The program runs inside
// one "blocking allowed" scope (loaded.beginProgram) under WebAssembly.promising: a GL call that waits for the GPU, a
// buffer swap (web.swap_and_wait: the frame is shown and the program resumes at the next animation frame) and
// SDL_Delay (web.sleep_ms) suspend it through JSPI, so its endless loop never blocks the page.
//
// The GL context is made when the program asks for it (web.gl_create: SDL_GL_CreateContext) with
// createGLSync({ canvas }): the canvas's drawing buffer is the default framebuffer. The C library is wasi-libc over
// ../quake/wasi.ts (files in memory, `persist` prefixes in IndexedDB); input is ../quake/input.ts (the event layout of
// web.h), sound ../quake/audio.ts (an AudioWorklet fed from SDL's audio callback once per frame).
import { loadTwilight, unloadTwilight, hasJspi, createGLSync, type Loaded, type TwilightGL } from '@worldeditaxe/twilight-web';
import { Wasi, WasiExit } from '../quake/wasi';
import { QuakeAudio, type AudioStats } from '../quake/audio';
import { QuakeInput } from '../quake/input';
import { openPortStore } from '../port-store';
import { vulkanImports } from './vulkan';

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

export interface GLPortManifest {
	engine: { name: string; commit: string };
	wasm: { file: string; size: number; sha256: string; regionBase: number };
	/** Data files, put at `root`/path. `gzip` (true, or the parts build.sh wrote, as Quake's manifest has them): the
	 *  store holds <path>.gz. */
	files: { path: string; size: number; sha256: string; gzip?: boolean | { file: string; size: number }[] }[];
}

export interface GLPortOptions {
	/** Short name: the console prefix ([name]) and the store's cache name. */
	name: string;
	/** URL of the port's store (`${base}/ports/<id>/store/`). */
	store: string;
	canvas: HTMLCanvasElement;
	/** The directory the manifest's files go into. */
	root: string;
	/** argv (argv[0] first), given the canvas's drawing-buffer size the program starts with. */
	args: (width: number, height: number) => string[];
	env?: Record<string, string>;
	/** Directories to make before the program starts. */
	dirs?: string[];
	/** Path prefixes whose files the program writes are kept in IndexedDB (database `db`, default `${name}-web`). */
	persist?: string[];
	db?: string;
	/** Bytes of Twilight's memory for the program's data and stack (default 32 MiB); the build's must fit. */
	region?: number;
	/** The canvas follows its box on the page and the program gets RESIZE events (default false: the drawing buffer
	 *  keeps the size it started with, and the browser scales it). */
	resizable?: boolean;
	/** Most pixels of the drawing buffer (default 2 400 000). */
	maxPixels?: number;
	/** The program calls Vulkan (env.vk* imports, its surface from vkCreateCanvasSurfaceTWILIGHT): ./vulkan.ts. */
	vulkan?: boolean;
	muted?: boolean;
	onProgress: (stage: string, fraction: number) => void;
	/** The program stopped: an error (a crash, web_fatal, a non-zero exit) or a quit (null). */
	onExit: (error: Error | null) => void;
	onLog?: (stream: 1 | 2, line: string) => void;
	onLockChange?: (locked: boolean, wanted: boolean) => void;
	/** Capture the mouse on any click on the canvas (../quake/input.ts lockOnClick), not only while the program wants
	 *  mouse look: for games whose title screens and menus take no pointer. */
	lockOnClick?: boolean;
	/** More import modules for the program (a port's own page-side services, e.g. ioq3's network), given its memory.
	 *  Their functions may be WebAssembly.Suspending. */
	imports?: (memory: WebAssembly.Memory) => WebAssembly.Imports;
}

export interface GLPortStats {
	fps: number;
	/** Mean time between frames, and the program's share of a frame (from resuming to its next swap). */
	frameMs: number;
	cpuMs: number;
	width: number;
	height: number;
	audio: AudioStats;
}

export interface GLPortHandle {
	readonly manifest: GLPortManifest;
	readonly input: QuakeInput;
	stats(): GLPortStats;
	setMuted(muted: boolean): void;
	setPaused(paused: boolean): void;
	stop(): Promise<void>;
}

/** The page is stopping the program: thrown into it at its next wait to unwind it. */
class Stopped extends Error {
	constructor() {
		super('stopped');
		this.name = 'Stopped';
	}
}

async function readAll(stream: ReadableStream<Uint8Array>, size: number, path: string): Promise<Uint8Array> {
	const out = new Uint8Array(size);
	let at = 0;
	const reader = stream.getReader();
	for (;;) {
		const { done, value } = await reader.read();
		if (done) break;
		if (at + value.byteLength > size) throw new Error(`${path} is larger than the manifest says`);
		out.set(value, at);
		at += value.byteLength;
	}
	if (at !== size) throw new Error(`${path} is ${at} bytes, not ${size}`);
	return out;
}

/** The value of an exported i32 global with a constant initializer (wasm-ld's __heap_base). */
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

function fitCanvas(canvas: HTMLCanvasElement, maxPixels: number): [number, number] {
	const dpr = Math.min(window.devicePixelRatio || 1, 2);
	let w = Math.max(320, Math.round(canvas.clientWidth * dpr));
	let h = Math.max(200, Math.round(canvas.clientHeight * dpr));
	const scale = Math.min(1, Math.sqrt(maxPixels / (w * h)));
	w = Math.round(w * scale);
	h = Math.round(h * scale);
	return [w, h];
}

/** Downloads the port, loads Twilight and starts the program; resolves once it runs. */
export async function startGLPort(opts: GLPortOptions): Promise<GLPortHandle> {
	const { canvas, onProgress, name } = opts;
	const region = opts.region ?? 32 << 20;
	if (!('gpu' in navigator)) throw new Unsupported('this browser has no WebGPU.');
	if (!hasJspi()) throw new Unsupported('this browser has no JavaScript Promise Integration (WebAssembly.Suspending), which the C program needs to wait for the GPU and for the next frame.');

	// The AudioContext is made in the click that started us (the user's gesture), before any request.
	const audio = new QuakeAudio();
	const audioReady = audio.start();
	audio.setMuted(!!opts.muted);

	onProgress('Reading the manifest', 0);
	const store = await openPortStore(opts.store, { cachePrefix: `${name}-store-` });
	const manifest = await store.readJson<GLPortManifest>('manifest.json');
	const packed = await Promise.all(manifest.files.map((f) => store.stat(f.gzip ? `${f.path}.gz` : f.path)));
	const total = manifest.wasm.size + packed.reduce((n, f) => n + f.size, 0);
	let received = 0;
	const progress = (n: number) => {
		received += n;
		onProgress(`Downloading ${(received / 1048576).toFixed(1)} of ${(total / 1048576).toFixed(1)} MB`, Math.min(0.9, (received / total) * 0.9));
	};
	const wasmBytes = store.readFile(manifest.wasm.file, { onBytes: progress });
	const files = Promise.all(
		manifest.files.map(async (f, i) => {
			if (!f.gzip) return { path: f.path, data: await store.readFile(packed[i].path, { onBytes: progress }) };
			const stream = store.stream(packed[i].path, { onBytes: progress }).pipeThrough(new DecompressionStream('gzip') as unknown as ReadableWritablePair<Uint8Array, Uint8Array>);
			return { path: f.path, data: await readAll(stream, f.size, f.path) };
		})
	);
	const twilight = loadTwilight({ reserve: region + 16 });
	const [bytes, data, loaded] = await Promise.all([wasmBytes, files, twilight]);
	await audioReady;
	onProgress('Starting', 0.92);

	try {
		// The program was linked for the block's address: check it before anything is written there.
		const base = ((loaded.reserved ?? 0) + 15) & ~15;
		if (base !== manifest.wasm.regionBase)
			throw new Error(`Twilight reserved the program's memory at ${base}, but ${manifest.wasm.file} was linked for ${manifest.wasm.regionBase} (rebuild it with REGION_BASE=${base})`);
		const top = exportedGlobal(bytes, '__heap_base') ?? Infinity;
		if (top > base + region) throw new Error(`${manifest.wasm.file} needs ${((top - base) / 1048576).toFixed(1)} MiB of data and stack, more than the ${region >> 20} MiB reserved`);
		const table = loaded.programTable(bytes as BufferSource);
		if (!table) throw new Error(`${manifest.wasm.file} does not import Twilight's function table (link it with --import-table)`);
		const module = await WebAssembly.compile(bytes as BufferSource);
		return await run(opts, { manifest, loaded, module, table, base, region, data, audio });
	} catch (e) {
		audio.close();
		unloadTwilight(loaded);
		throw e;
	}
}

interface RunArgs {
	manifest: GLPortManifest;
	loaded: Loaded;
	module: WebAssembly.Module;
	table: WebAssembly.Table;
	base: number;
	region: number;
	data: { path: string; data: Uint8Array }[];
	audio: QuakeAudio;
}

async function run(opts: GLPortOptions, { manifest, loaded, module, table, base, region, data, audio }: RunArgs): Promise<GLPortHandle> {
	const { canvas, name } = opts;
	const maxPixels = opts.maxPixels ?? 2_400_000;
	// The raw exports: called from C inside the program's blocking scope (a wait suspends the C stack).
	const x = loaded.instance.exports as Record<string, any>;
	const memory = x.memory as WebAssembly.Memory;
	const input = new QuakeInput(canvas);
	input.onLockChange = (locked, wanted) => opts.onLockChange?.(locked, wanted);
	input.lockOnClick = !!opts.lockOnClick;

	const [w0, h0] = fitCanvas(canvas, maxPixels);
	canvas.width = w0;
	canvas.height = h0;

	const args = opts.args(w0, h0);
	console.log(`[${name}] ${args.join(' ')}`);
	const wasi = new Wasi({
		args,
		env: opts.env,
		db: opts.db ?? `${name}-web`,
		memory: () => memory,
		print: (stream, line) => {
			opts.onLog?.(stream, line);
			if (stream === 2) console.warn(`[${name}]`, line);
			else console.log(`[${name}]`, line);
		},
		persist: opts.persist ?? []
	});
	const root = opts.root.replace(/\/$/, '');
	for (const f of data) wasi.addFile(`${root}/${f.path}`, f.data);
	for (const d of opts.dirs ?? []) wasi.mkdirs(d);
	await wasi.restore();

	const dv = () => new DataView(memory.buffer);
	const cstr = (p: number) => {
		const b = new Uint8Array(memory.buffer, p);
		const n = b.indexOf(0);
		return new TextDecoder().decode(b.slice(0, n < 0 ? 0 : n));
	};

	let gl: TwilightGL | null = null;
	let fatal: string | null = null;
	let stopping = false;
	let paused = false;
	/** The wait the program is suspended in (a frame or a sleep): rejected to stop it. */
	let waiting: { resolve: () => void; reject: (e: Error) => void } | null = null;
	let resumedAt = 0;
	let lastFrame = 0;
	const frameTimes: number[] = [];
	const cpuTimes: number[] = [];
	const push = (a: number[], v: number) => {
		a.push(v);
		if (a.length > 120) a.shift();
	};

	/** Resumes the program at the next animation frame (not while paused). */
	const nextFrame = () =>
		new Promise<void>((resolve, reject) => {
			if (stopping) return reject(new Stopped());
			waiting = { resolve, reject };
			const tick = (t: number) => {
				if (stopping) return;
				if (paused) return void requestAnimationFrame(tick);
				if (opts.resizable) {
					const [w, h] = fitCanvas(canvas, maxPixels);
					if (w !== canvas.width || h !== canvas.height) {
						canvas.width = w;
						canvas.height = h;
						gl?.resize(w, h);
						input.resize(w, h);
					}
				}
				if (lastFrame) push(frameTimes, t - lastFrame);
				lastFrame = t;
				waiting = null;
				resumedAt = performance.now();
				resolve();
			};
			requestAnimationFrame(tick);
		});
	const yieldPoint = () => {
		if (resumedAt) push(cpuTimes, performance.now() - resumedAt);
		wasi.flushLines();
	};

	/** Function-table indices of Twilight's GL commands handed out by gl_proc. */
	const procs = new Map<string, number>();
	const profiles = (mask: number): 'core' | 'compatibility' | 'es' => (mask & 4 ? 'es' : mask & 1 ? 'core' : 'compatibility');

	const web: Record<string, any> = {
		swap_and_wait: new JSPI.Suspending(async () => {
			yieldPoint();
			// The frame goes to the canvas; the promise (the GPU's work of the frame before) is not waited for.
			if (gl) gl.swapBuffers().catch(() => {});
			await nextFrame();
		}),
		wait_frame: new JSPI.Suspending(async () => {
			yieldPoint();
			await nextFrame();
		}),
		sleep_ms: new JSPI.Suspending(
			(ms: number) =>
				new Promise<void>((resolve, reject) => {
					wasi.flushLines();
					if (stopping) return reject(new Stopped());
					waiting = { resolve, reject };
					setTimeout(() => {
						if (stopping) return;
						waiting = null;
						resolve();
					}, Math.max(0, ms));
				})
		),
		canvas_size(pw: number, ph: number) {
			dv().setInt32(pw, canvas.width, true);
			dv().setInt32(ph, canvas.height, true);
		},
		gl_create(mask: number, major: number, minor: number, depth: number, stencil: number, samples: number) {
			if (gl) return 0;
			const profile = profiles(mask);
			try {
				gl = createGLSync(
					{
						canvas,
						profile,
						// A compatibility context below 3.2 is what a desktop driver gives as its newest compatibility
						// version; core and ES contexts are made at the version asked for.
						version: profile !== 'compatibility' || major * 10 + minor >= 32 ? [major, minor] : undefined,
						depth: depth > 0,
						stencil: stencil > 0,
						samples: samples > 1 ? samples : undefined,
						alpha: false
					},
					loaded
				);
				// Current from now on, with its client-memory reader (the program's arrays are in this same memory).
				gl.resize(canvas.width, canvas.height);
				console.log(`[${name}] GL context: ${profile} ${gl.glGetString(0x1f02)} (${gl.glGetString(0x1f01)})`);
				return 0;
			} catch (e) {
				console.error(`[${name}] gl_create failed:`, e);
				return -1;
			}
		},
		gl_proc(p: number) {
			const proc = cstr(p);
			const known = procs.get(proc);
			if (known !== undefined) return known;
			const f = x[proc];
			if (!/^(gl|egl)[A-Z]/.test(proc) || typeof f !== 'function') return 0;
			const index = table.grow(1);
			table.set(index, f);
			procs.set(proc, index);
			return index;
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
		show_cursor(shown: number) {
			canvas.style.cursor = shown ? '' : 'none';
		},
		audio_rate: () => audio.rate,
		audio_wanted: () => audio.wanted(),
		audio_push(p: number, frames: number) {
			audio.push(new Int16Array(memory.buffer.slice(p, p + frames * 4)));
		},
		now_ms: () => performance.now(),
		fatal(p: number) {
			fatal = cstr(p);
			console.error(`[${name}] fatal: ${fatal}`);
		}
	};

	// env: the memory, the function table and the GL commands, each Twilight's export of that name.
	const env: Record<string, unknown> = { memory, __indirect_function_table: table };
	const missing: string[] = [];
	const vkImport = opts.vulkan ? vulkanImports(loaded, canvas, memory) : null;
	for (const imp of WebAssembly.Module.imports(module)) {
		if (imp.module === 'env' && imp.kind === 'function') {
			const f = vkImport && /^vk[A-Z]/.test(imp.name) ? vkImport(imp.name) : null;
			if (f) env[imp.name] = f;
			else if (/^gl[A-Z]/.test(imp.name) && typeof x[imp.name] === 'function') env[imp.name] = x[imp.name];
			else missing.push(imp.name);
		} else if (imp.module === 'web' && !(imp.name in web)) missing.push(`web.${imp.name}`);
		else if (imp.module === 'wasi_snapshot_preview1' && !(imp.name in wasi.imports)) missing.push(`wasi.${imp.name}`);
	}
	if (missing.length) throw new Error(`${manifest.wasm.file} imports what neither Twilight nor the page has: ${missing.join(' ')}`);
	const imports: WebAssembly.Imports = {
		env: env as WebAssembly.ModuleImports,
		web,
		twilight: { twilight_alloc: x.twilight_alloc, twilight_free: x.twilight_free },
		wasi_snapshot_preview1: wasi.imports,
		...(opts.imports?.(memory) ?? {})
	};

	// Data segments fill the block as the module is instantiated; the rest (bss, stack) must be zero.
	new Uint8Array(memory.buffer, base, region).fill(0);
	const instance = await WebAssembly.instantiate(module, imports);
	const start = JSPI.promising(instance.exports._start as () => void);

	const finished = (async (): Promise<void> => {
		let error: Error | null = null;
		const endProgram = loaded.beginProgram();
		try {
			await start();
		} catch (e) {
			if (e instanceof Stopped) return;
			if (e instanceof WasiExit) error = e.code === 0 ? null : new Error(fatal ?? `the program exited with status ${e.code}`);
			else {
				console.error(`[${name}] the program stopped:`, e instanceof Error ? e.stack : e);
				error = e instanceof Error ? new Error(fatal ? `${fatal} (${e.message})` : e.message) : new Error(String(e));
			}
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
		stats(): GLPortStats {
			const mean = (a: number[]) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0);
			const frameMs = mean(frameTimes);
			return { fps: frameMs ? 1000 / frameMs : 0, frameMs, cpuMs: mean(cpuTimes), width: canvas.width, height: canvas.height, audio: { ...audio.stats } };
		},
		setMuted: (m) => audio.setMuted(m),
		setPaused(p) {
			paused = p;
			void audio.suspend(p);
			if (!p) lastFrame = 0;
		},
		async stop() {
			if (stopping) return;
			stopping = true;
			waiting?.reject(new Stopped());
			await Promise.race([finished, new Promise((r) => setTimeout(r, 1000))]);
			input.destroy();
			audio.close();
			await wasi.close();
			unloadTwilight(loaded);
		}
	};
}
