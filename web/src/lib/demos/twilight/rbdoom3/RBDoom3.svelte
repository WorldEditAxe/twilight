<script lang="ts">
	import { base } from '#lib/base.ts';
	// RBDOOM-3-BFG's frame on the page: a poster with a start button and the download size, the loading progress, then the
	// canvas with pause, mute, the render scale, fullscreen, the engine's console log and the controls. The engine
	// (rbdoom3.ts) starts on the click (the user's gesture also lets the sound start) and is torn down when the
	// component goes away.
	import { onDestroy, tick } from 'svelte';
	import { Gamepad2, Keyboard, LoaderCircle, Maximize, Minimize, MousePointer2, Pause, Play, Scale, ScrollText, SlidersHorizontal, TriangleAlert, Volume2, VolumeX } from '@lucide/svelte';
	import type { DemoProps } from '../../types';
	import { startDoom3, Unsupported, type Doom3Handle, type Doom3Stats } from './rbdoom3';
	import { installPassTime } from './gpu-passtime';
	import { Doom3Audio, type AudioStats } from './audio';

	let { full = false }: DemoProps = $props();

	type Phase = 'poster' | 'loading' | 'running' | 'stopped' | 'error' | 'unsupported';
	let phase = $state<Phase>('poster');
	let stage = $state('');
	let fraction = $state(0);
	/** The engine runs but is still loading the map (it says how long that took when done). */
	let levelReady = $state(false);
	let lastLine = $state('');
	let message = $state('');
	let muted = $state(false);
	let paused = $state(false);
	let fullscreen = $state(false);
	let locked = $state(false);
	let wantsLock = $state(false);
	let showHelp = $state(true);
	let showLicence = $state(false);
	let showLog = $state(false);
	let showGraphics = $state(false);
	let stats = $state<Doom3Stats | null>(null);
	let log = $state<string[]>([]);

	/** Render scale presets: canvas pixels per CSS pixel, capped at the device pixel ratio. Fixed, never adapted. */
	const QUALITY = [
		{ id: 'high', name: 'High', scale: 1.5, title: 'Up to 1.5 canvas pixels per CSS pixel (sharp on high-DPI screens)' },
		{ id: 'low', name: 'Low', scale: 1, title: 'One canvas pixel per CSS pixel' }
	] as const;
	let quality = $state<'high' | 'low'>(load('rbdoom3-quality') === 'low' ? 'low' : 'high');
	const scale = $derived(QUALITY.find((q) => q.id === quality)!.scale);

	function load(key: string): string | null {
		try {
			return localStorage.getItem(key);
		} catch {
			return null;
		}
	}

	let frame: HTMLDivElement;
	let canvas = $state<HTMLCanvasElement | null>(null);
	let doom: Doom3Handle | null = null;
	let gone = false;
	let statsTimer: ReturnType<typeof setInterval> | undefined;

	async function begin() {
		if (!canvas || phase === 'loading') return;
		phase = 'loading';
		fraction = 0;
		stage = 'Starting';
		log = [];
		levelReady = false;
		paused = false;
		const diag = import.meta.env.DEV ? devDiag() : null;
		try {
			const made = await startDoom3({
				canvas,
				muted,
				scale,
				onProgress: (s, f) => {
					stage = s;
					fraction = f;
					diag?.progress(s, f);
				},
				onLog: (_stream, line) => {
					diag?.line(line);
					log.push(line);
					if (!levelReady) {
						if (/msec to load game\//.test(line)) levelReady = true;
						else if (line.trim() && !line.startsWith('WARNING')) lastLine = line.trim();
					}
					if (log.length > 400) log.splice(0, log.length - 400);
				},
				onExit: (error) => {
					diag?.post(`exit ${error ? error.message : 'ok'}`);
					doom = null;
					clearInterval(statsTimer);
					if (document.pointerLockElement) document.exitPointerLock();
					if (error) fail(error);
					else phase = 'stopped';
				},
				onLockChange: (l, w) => {
					locked = l;
					wantsLock = w;
				}
			});
			if (gone) return void (await made.stop());
			doom = made;
			phase = 'running';
			await tick(); // the canvas is visible now: it can take the focus (the keys go to the game)
			canvas?.focus({ preventScroll: true });
			statsTimer = setInterval(() => (stats = doom?.stats() ?? null), 500);
			if (import.meta.env.DEV) {
				(window as unknown as { doom3?: Doom3Handle }).doom3 = made; // the checks drive it
				diag?.running(made);
			}
		} catch (e) {
			diag?.post(`failed ${e instanceof Error ? e.message : String(e)}`);
			fail(e instanceof Error ? e : new Error(String(e)));
		}
	}

	/** Dev only: what loading and the frames cost on machines we cannot run here, posted to the dev log (/dev/diag/log): the
	 *  load's phases, every 2 s once running the frame times, the waits inside Twilight's commands and the WebGPU calls per
	 *  frame (counted by wrapping the WebGPU methods, once per page). */
	function devDiag() {
		const run = Math.random().toString(36).slice(2, 7);
		const t0 = performance.now();
		const elapsed = () => ((performance.now() - t0) / 1000).toFixed(1);
		// (keepalive, so the last lines arrive when the page goes away, holds at most 64 KiB of bodies in flight: not for big ones)
		const post = (s: string, keepalive = s.length < 8000) =>
			void fetch(`${location.origin}/dev/diag/log`, { method: 'POST', body: `[doom3 ${run}] ${s}`, keepalive }).catch(() => {});
		const counts = countWebGpuCalls();
		const passTime = installPassTime();
		const gpu = (navigator as unknown as { gpu?: { requestAdapter(): Promise<{ info?: Record<string, string> } | null> } }).gpu;
		// (startDoom3 makes the AudioContext before its first await, so its rate is known by the time this line goes out)
		void gpu?.requestAdapter().then((a) =>
			post(`start audioRate=${Doom3Audio.latest?.ctx?.sampleRate ?? 0} ua=${navigator.userAgent} dpr=${devicePixelRatio} cores=${navigator.hardwareConcurrency} mem=${(navigator as unknown as { deviceMemory?: number }).deviceMemory ?? '?'}G adapter=${JSON.stringify(a?.info ? { vendor: a.info.vendor, architecture: a.info.architecture, description: a.info.description } : null)}`)
		);
		let lastStage = '';
		let lastProgressAt = 0;
		let last = '';
		let mapLoaded = false;
		// While the engine loads the map, its latest line every 3 s (where it stalls, if it does).
		const loading = setInterval(() => {
			if (mapLoaded) return clearInterval(loading);
			post(`loading t=${elapsed()}s last=${JSON.stringify(last.slice(0, 200))}`);
		}, 3000);
		return {
			post,
			progress(stage: string, f: number) {
				// Each phase, and the download every second.
				const phase = stage.replace(/[\d.]+/g, '#');
				const now = performance.now();
				if (phase === lastStage && now - lastProgressAt < 1000) return;
				lastStage = phase;
				lastProgressAt = now;
				post(`phase t=${elapsed()}s ${(f * 100).toFixed(0)}% ${stage}`);
			},
			line(line: string) {
				if (line.trim()) last = line.trim();
				if (/ERROR|FATAL/.test(line)) post(`engine t=${elapsed()}s ${line.slice(0, 300)}`);
				if (/msec to load game\//.test(line)) {
					mapLoaded = true;
					post(`map loaded t=${elapsed()}s ${line.trim()}`);
				}
			},
			running(d: Doom3Handle) {
				// The sound: the context's rate, the rate the engine mixes at and their ratio (the pitch it plays at: 1),
				// and flow, the frames the audio thread played over the time passed (below 1: the queue ran dry).
				let lastAudio: { a: AudioStats; t: number } = { a: d.stats().audio, t: performance.now() };
				const audio = (a: AudioStats) => {
					const now = performance.now();
					const flow = a.rate ? (a.played - lastAudio.a.played) / (((now - lastAudio.t) / 1000) * a.rate) : 0;
					lastAudio = { a, t: now };
					return `audio=${a.kind} rate=${a.rate} mixer=${a.mixerRate} pitch=${a.pitch.toFixed(3)} flow=${flow.toFixed(2)}`;
				};
				post(`engine running t=${elapsed()}s ${audio(d.stats().audio)}`);
				let prev = { calls: { ...counts }, api: d.apiTime(), frames: d.frames() };
				const timer = setInterval(() => {
					if (doom !== d) return clearInterval(timer);
					const s = d.stats();
					const now = { calls: { ...counts }, api: d.apiTime(), frames: d.frames() };
					const n = Math.max(1, now.frames - prev.frames);
					// Per frame: the WebGPU calls, and the milliseconds in Twilight's waiting commands.
					const calls = Object.entries(now.calls)
						.map(([k, v]) => [k, (v - (prev.calls[k] ?? 0)) / n] as const)
						.filter(([, v]) => v > 0)
						.map(([k, v]) => `${k}:${v < 10 ? v.toFixed(1) : v.toFixed(0)}`)
						.join(' ');
					const api = now.api && prev.api
						? Object.entries(now.api)
								.map(([k, [c, ms]]) => [k, (c - (prev.api![k]?.[0] ?? 0)) / n, (ms - (prev.api![k]?.[1] ?? 0)) / n] as const)
								.filter(([, c]) => c > 0)
								.map(([k, c, ms]) => `${k}:${c.toFixed(1)}x/${ms.toFixed(1)}ms`)
								.join(' ')
						: 'n/a';
					post(`fps=${s.fps.toFixed(1)} frame=${s.frameMs.toFixed(1)} cpu=${s.cpuMs.toFixed(1)} worst=${s.worstMs.toFixed(0)} ${s.width}x${s.height} mem=${(s.memory / 2 ** 20).toFixed(0)}M susp=${s.suspended} loading=${s.loading.length} late=${s.lateFiles} frames=${n} ${audio(s.audio)} | api/frame ${api} | gpu/frame ${calls} | waits=${JSON.stringify(d.waits())}`);
					prev = now;
				}, 2000);
				// Every 6 s of play, where the GPU's time went (per pass); once, the device, and later the WGSL of the
				// pipelines that cost most.
				let passFrames = d.frames();
				let reports = 0;
				const passes = setInterval(() => {
					if (doom !== d) return clearInterval(passes);
					const frames = d.frames() - passFrames;
					passFrames = d.frames();
					if (!mapLoaded) return void passTime.report(frames);
					if (reports++ === 0) post(`device ${passTime.device()}`);
					if (reports === 4) for (const [label, code] of passTime.expensiveShaders(4, 60000)) post(`wgsl ${label}\n${code}`);
					post(`${passTime.report(frames)}`);
				}, 6000);
			}
		};
	}

	/** Counts of WebGPU method calls on this page (dev diagnostics): the methods wrapped once, the counts shared. */
	function countWebGpuCalls(): Record<string, number> {
		const w = window as unknown as { __webgpuCounts?: Record<string, number> } & Record<string, unknown>;
		if (w.__webgpuCounts) return w.__webgpuCounts;
		const counts: Record<string, number> = (w.__webgpuCounts = {});
		const methods: Record<string, string[]> = {
			GPUDevice: ['createShaderModule', 'createRenderPipeline', 'createComputePipeline', 'createRenderPipelineAsync', 'createBindGroup', 'createBuffer', 'createTexture'],
			GPUQueue: ['submit', 'writeBuffer', 'writeTexture'],
			GPUCommandEncoder: ['beginRenderPass', 'beginComputePass', 'resolveQuerySet', 'copyBufferToBuffer', 'copyBufferToTexture', 'copyTextureToBuffer', 'copyTextureToTexture'],
			GPURenderPassEncoder: ['drawIndexed', 'draw', 'setBindGroup', 'setPipeline'],
			GPUComputePassEncoder: ['dispatchWorkgroups'],
			GPUBuffer: ['mapAsync']
		};
		for (const [type, names] of Object.entries(methods)) {
			const proto = (w[type] as { prototype?: Record<string, unknown> } | undefined)?.prototype;
			if (!proto) continue;
			for (const name of names) {
				const f = proto[name];
				if (typeof f !== 'function') continue;
				const key = name;
				proto[name] = function (this: unknown, ...a: unknown[]) {
					counts[key] = (counts[key] ?? 0) + 1;
					return (f as (...a: unknown[]) => unknown).apply(this, a);
				};
			}
		}
		return counts;
	}

	function fail(error: Error) {
		console.error(error);
		message = error.message;
		phase = error instanceof Unsupported ? 'unsupported' : 'error';
	}

	function toggleMute() {
		muted = !muted;
		doom?.setMuted(muted);
	}
	/** The page's own pause (the game's pause menu is a Flash file the demo's data does not have). */
	function togglePause() {
		paused = !paused;
		doom?.setPaused(paused);
		if (!paused) canvas?.focus({ preventScroll: true });
	}
	function setQuality(q: 'high' | 'low') {
		quality = q;
		try {
			localStorage.setItem('rbdoom3-quality', q);
		} catch {
			/* not kept */
		}
		doom?.setScale(QUALITY.find((x) => x.id === q)!.scale);
		canvas?.focus({ preventScroll: true });
	}
	/** Runs console commands (the graphics panel's options). */
	function run(...commands: string[]) {
		for (const c of commands) doom?.command(c);
		canvas?.focus({ preventScroll: true });
	}

	function toggleFullscreen() {
		if (document.fullscreenElement) void document.exitFullscreen();
		else void frame.requestFullscreen?.();
		canvas?.focus({ preventScroll: true });
	}

	onDestroy(() => {
		gone = true;
		clearInterval(statsTimer);
		void doom?.stop();
		doom = null;
	});
</script>

<svelte:document onfullscreenchange={() => (fullscreen = document.fullscreenElement === frame)} />

<div bind:this={frame} class="relative w-full overflow-hidden bg-black {fullscreen ? 'h-full' : full ? 'aspect-[16/10] max-h-[82vh]' : 'aspect-video'}">
	<canvas
		bind:this={canvas}
		tabindex="0"
		class="absolute inset-0 h-full w-full outline-none {phase === 'running' ? '' : 'invisible'}"
		aria-label="Doom 3: click to play; the mouse looks around once captured"
	></canvas>

	{#if phase !== 'running'}
		<div class="poster absolute inset-0" aria-hidden="true"></div>
		<div class="absolute inset-0 flex flex-col items-center justify-center gap-5 p-6 text-center text-white">
			{#if phase === 'poster' || phase === 'stopped'}
				<div>
					<p class="text-xs tracking-[0.4em] text-red-200/80 uppercase">RBDOOM-3-BFG · Vulkan</p>
					<h3 class="mt-1 text-2xl font-semibold tracking-tight drop-shadow sm:text-3xl">Doom 3, in the browser</h3>
					<p class="mx-auto mt-2 max-w-md text-sm text-white/75">
						The modernised Doom 3 BFG engine compiled from C++ to WebAssembly, rendering with its Vulkan renderer on WebGPU
						through Twilight. The level is Mars City from the 2004 Doom 3 demo.
					</p>
				</div>
				<button
					type="button"
					onclick={begin}
					class="group flex items-center gap-2.5 rounded-full bg-white/95 px-7 py-3 text-base font-semibold text-[#2a0606] shadow-lg shadow-black/50 transition hover:scale-[1.03] hover:bg-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white"
				>
					<Gamepad2 size={20} />
					{phase === 'stopped' ? 'Play again' : 'Play'}
				</button>
				<p class="text-xs text-white/60">Large download (kept by the browser for the next visit) · keyboard and mouse · a fast GPU</p>
			{:else if phase === 'loading'}
				<LoaderCircle size={30} class="animate-spin text-white/80" />
				<div class="w-64 max-w-full">
					<div class="h-1.5 overflow-hidden rounded-full bg-white/20" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(fraction * 100)}>
						<div class="h-full rounded-full bg-white/90 transition-[width] duration-300" style:width="{Math.round(fraction * 100)}%"></div>
					</div>
					<p class="mt-2.5 truncate text-xs text-white/75">{stage}</p>
				</div>
			{:else if phase === 'unsupported'}
				<p class="flex max-w-md items-start gap-2 rounded-lg bg-black/50 px-4 py-3 text-left text-sm text-amber-200">
					<TriangleAlert size={18} class="mt-0.5 shrink-0" />
					<span>Doom 3 cannot run in this browser: {message} It needs WebGPU and JSPI (Chrome or Edge 137 or later).</span>
				</p>
			{:else}
				<p class="flex max-w-lg items-start gap-2 rounded-lg bg-black/50 px-4 py-3 text-left text-sm text-amber-200">
					<TriangleAlert size={18} class="mt-0.5 shrink-0" />
					<span class="break-words whitespace-pre-wrap">The engine stopped: {message}</span>
				</p>
				<button type="button" class="chip px-4 text-sm" onclick={begin}>Try again</button>
			{/if}
		</div>
	{:else}
		{#if paused}
			<button
				type="button"
				class="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-black/55 text-white backdrop-blur-[2px]"
				onclick={togglePause}
				aria-label="Resume"
			>
				<span class="flex h-14 w-14 items-center justify-center rounded-full bg-white/90 text-[#2a0606] shadow-lg shadow-black/50"><Play size={26} /></span>
				<span class="text-sm font-semibold tracking-wide">Paused</span>
				<span class="text-xs text-white/65">Click to resume</span>
			</button>
		{:else if !levelReady}
			<div class="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-3 text-center text-white">
				<LoaderCircle size={30} class="animate-spin text-white/80" />
				<p class="text-sm text-white/85">Loading Mars City</p>
				<p class="max-w-[min(28rem,90%)] truncate text-[11px] text-white/50">{lastLine}</p>
			</div>
		{:else if wantsLock && !locked}
			<div class="pointer-events-none absolute inset-x-0 top-3 flex justify-center">
				<p class="flex items-center gap-2 rounded-full bg-black/60 px-3 py-1.5 text-xs text-white/90 backdrop-blur">
					<MousePointer2 size={14} /> Click the game to capture the mouse
				</p>
			</div>
		{/if}
		{#if showHelp}
			<div class="help absolute top-3 left-3 max-w-[22rem] rounded-lg bg-black/55 px-3 py-2 text-[11px] leading-relaxed text-white/85 backdrop-blur">
				<p><kbd>W A S D</kbd> move · mouse look · <kbd>click</kbd> fire · <kbd>Space</kbd> jump · <kbd>C</kbd> crouch · <kbd>F</kbd> flashlight</p>
				<p><kbd>Shift</kbd> run · <kbd>Esc</kbd> skips the intro and frees the mouse · <kbd>Ctrl Alt ~</kbd> console</p>
				<p>The pause button below pauses the game · after dying, <kbd>click</kbd> restarts the level</p>
				<button type="button" class="mt-1 text-white/60 underline hover:text-white" onclick={() => (showHelp = false)}>hide</button>
			</div>
		{/if}
		{#if showLog}
			<pre class="log absolute top-3 right-3 bottom-14 w-[min(36rem,calc(100%-1.5rem))] overflow-y-auto rounded-lg bg-black/75 p-2 text-[10px] leading-snug text-white/80 backdrop-blur">{log.join('\n')}</pre>
		{/if}
		{#if showGraphics}
			<div class="panel absolute bottom-14 left-3 w-[19rem] max-w-[calc(100%-1.5rem)] rounded-lg bg-black/70 p-3 text-[11px] text-white/85 backdrop-blur" role="group" aria-label="Graphics settings">
				<p class="head">Render scale</p>
				<div class="grid grid-cols-2 gap-1">
					{#each QUALITY as q (q.id)}
						<button type="button" class="seg {quality === q.id ? 'on' : ''}" aria-pressed={quality === q.id} title={q.title} onclick={() => setQuality(q.id)}>{q.name}</button>
					{/each}
				</div>
				<p class="head">Renderer</p>
				<div class="grid grid-cols-2 gap-1">
					<button type="button" class="seg" title="r_useSSAO 1: screen-space ambient occlusion" onclick={() => run('r_useSSAO 1')}>SSAO on</button>
					<button type="button" class="seg" title="r_useSSAO 0" onclick={() => run('r_useSSAO 0')}>SSAO off</button>
					<button type="button" class="seg" title="r_antiAliasing 1: temporal anti-aliasing" onclick={() => run('r_antiAliasing 1')}>TAA</button>
					<button type="button" class="seg" title="r_antiAliasing 0" onclick={() => run('r_antiAliasing 0')}>No AA</button>
					<button type="button" class="seg" title="r_useShadowMapping 1: soft shadow maps" onclick={() => run('r_useShadowMapping 1')}>Shadow maps</button>
					<button type="button" class="seg" title="r_useShadowMapping 0: stencil shadows, as Doom 3 had" onclick={() => run('r_useShadowMapping 0')}>Stencil shadows</button>
					<button type="button" class="seg" title="r_useFilmicPostProcessing 1: filmic tone mapping and colour grade" onclick={() => run('r_useFilmicPostProcessing 1')}>Filmic</button>
					<button type="button" class="seg" title="r_useFilmicPostProcessing 0" onclick={() => run('r_useFilmicPostProcessing 0')}>Plain</button>
				</div>
			</div>
		{/if}
		<div class="controls pointer-events-none absolute inset-x-0 bottom-0 flex items-end justify-between gap-2 p-3">
			<div class="pointer-events-auto flex items-center gap-1.5">
				<button type="button" class="chip" onclick={togglePause} aria-label={paused ? 'Resume' : 'Pause'} title={paused ? 'Resume' : 'Pause'}>
					{#if paused}<Play size={16} />{:else}<Pause size={16} />{/if}
				</button>
				<button type="button" class="chip" onclick={toggleMute} aria-label={muted ? 'Unmute' : 'Mute'} aria-pressed={muted} title={muted ? 'Sound off' : 'Sound on'}>
					{#if muted}<VolumeX size={16} />{:else}<Volume2 size={16} />{/if}
				</button>
				<button type="button" class="chip gap-1.5 px-3 text-xs" onclick={() => (showGraphics = !showGraphics)} aria-pressed={showGraphics} title="Graphics settings">
					<SlidersHorizontal size={15} /><span>{QUALITY.find((q) => q.id === quality)?.name}</span>
				</button>
				<button type="button" class="chip" onclick={() => (showHelp = !showHelp)} aria-pressed={showHelp} aria-label="Controls" title="Controls">
					<Keyboard size={16} />
				</button>
				<button type="button" class="chip" onclick={() => (showLog = !showLog)} aria-pressed={showLog} aria-label="Engine log" title="The engine's console log">
					<ScrollText size={16} />
				</button>
				<button type="button" class="chip gap-1.5 px-3 text-xs" onclick={() => (showLicence = !showLicence)} aria-pressed={showLicence} title="Licences and source">
					<Scale size={15} /><span>GPL</span>
				</button>
			</div>
			<div class="pointer-events-auto flex items-center gap-1.5">
				{#if stats}
					<span class="chip px-3 font-mono text-[11px] tabular-nums" title="Frames per second; the engine's share of a frame; the canvas's size">
						{stats.fps.toFixed(0)} fps · {stats.cpuMs.toFixed(1)} ms · {stats.width}×{stats.height}
					</span>
				{/if}
				<button type="button" class="chip" onclick={toggleFullscreen} aria-label={fullscreen ? 'Leave fullscreen' : 'Fullscreen'} title="Fullscreen">
					{#if fullscreen}<Minimize size={16} />{:else}<Maximize size={16} />{/if}
				</button>
			</div>
		</div>
	{/if}

	{#if showLicence || phase === 'poster'}
		<div class="licence absolute right-3 max-w-sm rounded-lg bg-black/65 px-3 py-2 text-[11px] leading-relaxed text-white/80 backdrop-blur {phase === 'poster' ? 'bottom-3' : 'bottom-14'}">
			<p>
				<a class="underline hover:text-white" href="https://github.com/RobertBeckebans/RBDOOM-3-BFG/tree/ea29c006e84fedcc0e7c173c383a087ce0a8c0d5">RBDOOM-3-BFG</a>
				(GPL-3.0, with the exceptions in its LICENSE_EXCEPTIONS.md) at ea29c00, with the web platform layer, patches and build script of
				<a class="underline hover:text-white" href="https://github.com/WorldEditAxe/twilight/tree/main/web/ports/rbdoom3">ports/rbdoom3</a>: the corresponding source.
			</p>
			<p class="mt-1">
				NVRHI (<a class="underline hover:text-white" href="{base}/ports/rbdoom3/LICENSE-NVRHI.txt">MIT</a>); the menu font made from
				Liberation Sans (<a class="underline hover:text-white" href="{base}/ports/rbdoom3/LICENSE-Liberation-Fonts-OFL.txt">SIL OFL 1.1</a>).
			</p>
			<p class="mt-1">
				Game data: the DOOM 3 demo (2004), © id Software, distributed free of charge under its
				<a class="underline hover:text-white" href="{base}/ports/rbdoom3/LICENSE-DOOM3-DEMO.txt">limited use licence</a>. Not covered by the GPL.
			</p>
		</div>
	{/if}
</div>

<style>
	.poster {
		background:
			radial-gradient(55% 45% at 50% 38%, rgb(170 40 20 / 0.45), transparent 70%),
			radial-gradient(40% 35% at 22% 70%, rgb(110 20 10 / 0.35), transparent 70%),
			linear-gradient(180deg, #140605 0%, #1f0a08 50%, #0b0403 100%);
	}
	kbd {
		border-radius: 3px;
		background: rgb(255 255 255 / 0.16);
		padding: 0 0.3em;
		font-family: inherit;
	}
	.chip {
		display: inline-flex;
		height: 2.1rem;
		min-width: 2.1rem;
		align-items: center;
		justify-content: center;
		border-radius: 9999px;
		background: rgb(20 6 4 / 0.6);
		color: rgb(255 255 255 / 0.9);
		backdrop-filter: blur(8px);
		transition: background 0.15s;
	}
	.chip:hover {
		background: rgb(20 6 4 / 0.85);
	}
	.chip:focus-visible {
		outline: 2px solid white;
		outline-offset: 2px;
	}
	.panel .head {
		margin: 0.5rem 0 0.25rem;
		font-size: 10px;
		letter-spacing: 0.12em;
		text-transform: uppercase;
		color: rgb(254 202 202 / 0.75);
	}
	.seg {
		border-radius: 0.375rem;
		background: rgb(255 255 255 / 0.08);
		padding: 0.25rem 0.45rem;
		color: rgb(255 255 255 / 0.75);
		transition: background 0.15s;
	}
	.seg:hover {
		background: rgb(255 255 255 / 0.16);
	}
	.seg.on {
		background: rgb(254 202 202 / 0.9);
		color: #2a0606;
		font-weight: 600;
	}
	.seg:focus-visible {
		outline: 2px solid white;
		outline-offset: 1px;
	}
	.controls {
		background: linear-gradient(0deg, rgb(8 2 2 / 0.45), transparent);
	}
	.log {
		font-family: ui-monospace, monospace;
		white-space: pre-wrap;
		word-break: break-all;
	}
</style>
