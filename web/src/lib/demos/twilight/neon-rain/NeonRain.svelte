<script lang="ts">
	// The street's frame on the page: a poster with an "Enter" button, then the canvas with its controls. Rendering
	// (neon.ts) and sound (audio.ts) start on that click, pause while the canvas is off screen or the tab hidden, and
	// are torn down when the component goes away. No Vulkan here.
	import { onMount } from 'svelte';
	import { CloudRain, FastForward, Gauge, LoaderCircle, Maximize, Minimize, Move3d, Pause, Play, SunMoon, TriangleAlert, Volume2, VolumeX } from '@lucide/svelte';
	import type { DemoProps } from '../../types';
	import { start, stop, unsupported, Unsupported, type NeonRain, type NeonStats, type Quality } from './neon';
	import type { CameraMode } from './scene/camera';
	import { NeonAudio } from './audio';

	let { full = false }: DemoProps = $props();

	type Phase = 'poster' | 'loading' | 'running' | 'error' | 'unsupported';
	let phase = $state<Phase>('poster');
	let stage = $state('');
	let fraction = $state(0);
	let message = $state('');
	let stats = $state<NeonStats | null>(null);
	let quality = $state<Quality>('high');
	let muted = $state(false);
	let paused = $state(false);
	let fullscreen = $state(false);
	let showStats = $state(false);
	let mode = $state<CameraMode>('film');
	const free = $derived(mode !== 'film');
	let dayAuto = $state(true);
	let dayPhase = $state('Night');
	let locked = $state(false);
	let coarse = $state(false);
	let stick = $state<{ x: number; y: number } | null>(null);

	let frame: HTMLDivElement;
	let canvas = $state<HTMLCanvasElement | null>(null);
	let demo: NeonRain | null = null;
	let loading: Promise<void> | null = null;
	const audio = new NeonAudio();
	let visible = true;
	let gone = false;
	// A canvas keeps its context for life: changing quality makes a new one.
	let generation = $state(0);

	async function begin() {
		if (!canvas || loading) return;
		phase = 'loading';
		fraction = 0;
		stage = 'Starting';
		const target = canvas, wanted = quality;
		loading = (async () => {
			try {
				const made = await start({
					canvas: target,
					quality: wanted,
					onProgress: (s, f) => { stage = s; fraction = f; },
					onStats: (s) => (stats = s),
					onFrame: (time) => {
						if (!demo) return;
						audio.setInterior(demo.interior);
						audio.update(demo.listener(), time);
						if (demo.phase !== dayPhase) dayPhase = demo.phase;
					},
					onSound: (type, what, strength, at) => audio.hit(type, what, strength, at),
					onError: fail
				});
				if (gone) return void (await stop(made));
				demo = made;
				audio.setMap(made.sound);
				mode = made.camera.mode;
				if (!made.dayAuto) dayAuto = false;
				else made.dayAuto = dayAuto;
				phase = 'running';
				paused = false;
				sync();
			} catch (e) {
				fail(e instanceof Error ? e : new Error(String(e)));
			}
		})();
		await loading;
		loading = null;
	}

	function fail(error: Error) {
		console.error(error);
		message = error.message;
		phase = error instanceof Unsupported ? 'unsupported' : 'error';
		void audio.setActive(false);
	}

	function enter() {
		// The click is the user's gesture: audio may start now, and only now.
		void audio.start();
		void begin();
	}

	/** Runs the street when it should: started, not paused by hand, on screen, in a visible tab. */
	function sync() {
		const run = phase === 'running' && !paused && visible && document.visibilityState === 'visible';
		if (demo) {
			if (run) demo.start();
			else demo.pause();
		}
		void audio.setActive(run);
	}

	async function setQuality(next: Quality) {
		if (next === quality || phase === 'loading') return;
		quality = next;
		if (phase !== 'running') return;
		mode = 'film';
		const old = demo;
		demo = null;
		phase = 'loading';
		stage = 'Changing quality';
		fraction = 0;
		await stop(old);
		generation++;                                   // a fresh canvas
		await Promise.resolve();
		requestAnimationFrame(() => void begin());
	}

	function toggleMute() {
		muted = !muted;
		audio.setMuted(muted);
	}
	function togglePause() {
		paused = !paused;
		sync();
	}
	function toggleFullscreen() {
		if (document.fullscreenElement) void document.exitFullscreen();
		else void frame.requestFullscreen?.();
	}

	// -- looking and flying ---------------------------------------------------------------------------------------------
	// During the film, dragging turns the camera's head. In free flight (the button, or F) a click captures the mouse
	// for looking and the keys move; on a touch screen a stick moves and a drag looks.
	const held = new Set<string>();
	const now = () => performance.now() / 1000;

	/** The film, on foot, or flying. */
	function setMode(next: CameraMode) {
		if (!demo || phase !== 'running') return;
		mode = next;
		demo.camera.setMode(next);
		held.clear();
		applyKeys();
		if (next === 'film' && document.pointerLockElement) document.exitPointerLock();
	}
	const nextMode = (): CameraMode => (mode === 'film' ? 'walk' : mode === 'walk' ? 'fly' : 'film');

	function toggleDayAuto() {
		dayAuto = !dayAuto;
		if (demo) demo.dayAuto = dayAuto;
	}
	function skipDay() {
		demo?.skipPhase();
	}

	/** The keys held, as a wish: W/S ahead and back, A/D sideways, Space up, Shift down, Ctrl to hurry. */
	function applyKeys() {
		const camera = demo?.camera;
		if (!camera) return;
		const axis = (plus: string[], minus: string[]) => (plus.some((k) => held.has(k)) ? 1 : 0) - (minus.some((k) => held.has(k)) ? 1 : 0);
		camera.wish[0] = axis(['KeyD', 'ArrowRight'], ['KeyA', 'ArrowLeft']) + (stick?.x ?? 0);
		camera.wish[1] = axis(['Space', 'KeyE'], ['ShiftLeft', 'ShiftRight', 'KeyQ']);
		camera.wish[2] = axis(['KeyW', 'ArrowUp'], ['KeyS', 'ArrowDown']) - (stick?.y ?? 0);
		camera.boost = held.has('ControlLeft') || held.has('ControlRight');
		// On foot: Shift runs, C or Ctrl crouches.
		camera.run = held.has('ShiftLeft') || held.has('ShiftRight');
		camera.crouch = held.has('KeyC') || camera.boost;
	}

	const FLIGHT_KEYS = /^(Key[WASDQEC]|Arrow(Up|Down|Left|Right)|Space|Shift(Left|Right)|Control(Left|Right))$/;
	function keyDown(e: KeyboardEvent) {
		if (phase !== 'running' || e.altKey || e.metaKey) return;
		const target = e.target as HTMLElement | null;
		if (target && /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName)) return;
		// Only while the street has the viewer's attention: its frame holds the focus, the pointer, or the whole screen.
		const mine = locked || fullscreen || frame.contains(document.activeElement) || frame.matches(':hover');
		if (!mine) return;
		if (e.code === 'KeyF' && !e.ctrlKey && !e.repeat) {
			setMode(nextMode());
			e.preventDefault();
		} else if (free && FLIGHT_KEYS.test(e.code)) {
			if (mode === 'walk' && !e.repeat) {
				if (e.code === 'Space') demo?.camera.jump();
				if (e.code === 'KeyE') demo?.camera.kick();
			}
			held.add(e.code);
			applyKeys();
			e.preventDefault();
		}
	}
	function keyUp(e: KeyboardEvent) {
		if (held.delete(e.code)) applyKeys();
	}

	let dragging = false;
	function pointerDown(e: PointerEvent) {
		if (phase !== 'running') return;
		const el = e.currentTarget as HTMLElement;
		if (free && e.pointerType === 'mouse') {
			// Mouse look needs the pointer captured: it must not stop at the edge of the screen.
			if (!locked) void (el.requestPointerLock() as unknown as Promise<void> | undefined)?.catch?.(() => {});
			return;
		}
		dragging = true;
		el.setPointerCapture(e.pointerId);
	}
	function pointerMove(e: PointerEvent) {
		if (!demo) return;
		if (locked) demo.camera.look(e.movementX * 0.0022, -e.movementY * 0.0022, now());
		else if (dragging) demo.camera.look(-e.movementX * 0.004, e.movementY * 0.004, now());
	}
	function pointerUp() {
		dragging = false;
	}

	// The virtual stick (touch): where the thumb is, relative to where it came down.
	let stickOrigin: { x: number; y: number } | null = null;
	function stickDown(e: PointerEvent) {
		(e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
		stickOrigin = { x: e.clientX, y: e.clientY };
		stick = { x: 0, y: 0 };
	}
	function stickMove(e: PointerEvent) {
		if (!stickOrigin) return;
		const dx = (e.clientX - stickOrigin.x) / 44, dy = (e.clientY - stickOrigin.y) / 44, l = Math.max(1, Math.hypot(dx, dy));
		stick = { x: dx / l, y: dy / l };
		applyKeys();
	}
	function stickUp() {
		stickOrigin = null;
		stick = null;
		applyKeys();
	}

	onMount(() => {
		const why = unsupported();
		if (import.meta.env.DEV && new URLSearchParams(location.search).get('neon-q') === 'low') quality = 'low';
		if (why) { message = why; phase = 'unsupported'; }
		const seen = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; sync(); }, { threshold: 0.05 });
		seen.observe(frame);
		const resized = new ResizeObserver(() => demo?.resize());
		resized.observe(frame);
		const onVisibility = () => sync();
		const onFullscreen = () => { fullscreen = document.fullscreenElement === frame; demo?.resize(); };
		const onLock = () => { locked = !!document.pointerLockElement && frame.contains(document.pointerLockElement); };
		const onBlur = () => { held.clear(); applyKeys(); };
		// The wheel sets the flying speed (and must not scroll the page meanwhile: so, not a passive listener).
		const onWheel = (e: WheelEvent) => {
			if (!free || !demo) return;
			demo.camera.speed = Math.min(30, Math.max(0.5, demo.camera.speed * Math.exp(-e.deltaY * 0.0012)));
			e.preventDefault();
		};
		coarse = matchMedia('(pointer: coarse)').matches;
		document.addEventListener('pointerlockchange', onLock);
		window.addEventListener('keydown', keyDown);
		window.addEventListener('keyup', keyUp);
		window.addEventListener('blur', onBlur);
		frame.addEventListener('wheel', onWheel, { passive: false });
		document.addEventListener('visibilitychange', onVisibility);
		document.addEventListener('fullscreenchange', onFullscreen);
		// (for the tests that measure frame times)
		if (import.meta.env.DEV && new URLSearchParams(location.search).has('neon-probe')) (window as unknown as Record<string, unknown>).__neonRain = { get demo() { return demo; }, get phase() { return phase; }, get message() { return message; }, get stats() { return stats; }, enter, setMode, setQuality };
		return () => {
			gone = true;
			seen.disconnect();
			resized.disconnect();
			document.removeEventListener('visibilitychange', onVisibility);
			document.removeEventListener('fullscreenchange', onFullscreen);
			document.removeEventListener('pointerlockchange', onLock);
			window.removeEventListener('keydown', keyDown);
			window.removeEventListener('keyup', keyUp);
			window.removeEventListener('blur', onBlur);
			frame.removeEventListener('wheel', onWheel);
			void audio.dispose();
			const old = demo;
			demo = null;
			void stop(old);
		};
	});
</script>

<div
	bind:this={frame}
	class="neon relative w-full overflow-hidden bg-[#07060d] select-none {fullscreen ? '' : 'rounded-xl'} {full && !fullscreen ? 'h-[min(78vh,56rem)] min-h-[22rem]' : fullscreen ? 'h-full' : 'aspect-video'}"
>
	{#key generation}
		<canvas
			bind:this={canvas}
			class="absolute inset-0 h-full w-full touch-none {phase === 'running' ? 'cursor-grab active:cursor-grabbing' : ''}"
			onpointerdown={pointerDown}
			onpointermove={pointerMove}
			onpointerup={pointerUp}
			onpointercancel={pointerUp}
			aria-label="A rainy Tokyo back street at night, rendered live with Vulkan"
		></canvas>
	{/key}

	{#if phase !== 'running'}
		<!-- The poster: the colours of the street before it starts. -->
		<div class="poster absolute inset-0" aria-hidden="true">
			<div class="signs"></div>
			<div class="rain"></div>
			<div class="wet"></div>
		</div>
		<div class="absolute inset-0 flex flex-col items-center justify-center gap-5 p-6 text-center text-white">
			{#if phase === 'poster'}
				<div>
					<p class="text-xs tracking-[0.5em] text-pink-300/80">ネオン・レイン</p>
					<h3 class="mt-1 text-2xl font-semibold tracking-tight drop-shadow sm:text-3xl">Neon Rain</h3>
					<p class="mx-auto mt-2 max-w-md text-sm text-white/75">
						A Vulkan renderer in TypeScript, running on WebGPU through Twilight. Everything you will see and hear is generated in your browser.
					</p>
				</div>
				<button
					type="button"
					onclick={enter}
					class="group flex items-center gap-2.5 rounded-full bg-white/95 px-7 py-3 text-base font-semibold text-[#2a0a3a] shadow-lg shadow-fuchsia-950/50 transition hover:scale-[1.03] hover:bg-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white"
				>
					<CloudRain size={20} class="transition group-hover:translate-y-0.5" />
					Enter
				</button>
				<div class="flex items-center gap-2 text-xs text-white/70">
					<span>Quality</span>
					{#each ['high', 'low'] as const as q (q)}
						<button
							type="button"
							onclick={() => (quality = q)}
							aria-pressed={quality === q}
							class="rounded-full px-3 py-1 capitalize transition {quality === q ? 'bg-white/25 text-white' : 'bg-black/25 hover:bg-white/15'}"
						>{q}</button>
					{/each}
					<span class="hidden sm:inline">· 17 MB · with sound</span>
				</div>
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
					<span>Neon Rain cannot run in this browser: {message} It needs WebGPU (Chrome or Edge, Safari 26, Firefox 141 or later on Windows).</span>
				</p>
			{:else}
				<p class="flex max-w-lg items-start gap-2 rounded-lg bg-black/50 px-4 py-3 text-left text-sm text-amber-200">
					<TriangleAlert size={18} class="mt-0.5 shrink-0" />
					<span class="break-words whitespace-pre-wrap">Neon Rain could not start: {message}</span>
				</p>
			{/if}
		</div>
	{:else}
		<div class="controls pointer-events-none absolute inset-x-0 bottom-0 flex items-end justify-between gap-2 p-3">
			<div class="pointer-events-auto flex items-center gap-1.5">
				<button type="button" class="chip" onclick={togglePause} aria-label={paused ? 'Resume' : 'Pause'} title={paused ? 'Resume' : 'Pause'}>
					{#if paused}<Play size={16} />{:else}<Pause size={16} />{/if}
				</button>
				<button type="button" class="chip" onclick={toggleMute} aria-label={muted ? 'Unmute' : 'Mute'} aria-pressed={muted} title={muted ? 'Sound off' : 'Sound on'}>
					{#if muted}<VolumeX size={16} />{:else}<Volume2 size={16} />{/if}
				</button>
				<button type="button" class="chip gap-1.5 px-3 text-xs" onclick={() => setQuality(quality === 'high' ? 'low' : 'high')} title="Quality: reloads the street">
					<Gauge size={15} /><span class="capitalize">{quality}</span>
				</button>
				<button type="button" class="chip gap-1.5 px-3 text-xs" onclick={() => setMode(nextMode())} aria-pressed={free} title="Camera: film, on foot, flying (F)">
					<Move3d size={15} /><span>{mode === 'film' ? 'Film' : mode === 'walk' ? 'On foot' : 'Flying'}</span>
				</button>
				<button type="button" class="chip gap-1.5 px-3 text-xs" onclick={toggleDayAuto} aria-pressed={dayAuto} title={dayAuto ? 'The day is passing: click to hold this hour' : 'The hour is held: click to let the day pass'}>
					<SunMoon size={15} /><span>{dayPhase}{dayAuto ? '' : ' (held)'}</span>
				</button>
				<button type="button" class="chip" onclick={skipDay} aria-label="Skip to the next part of the day" title="Skip to the next part of the day">
					<FastForward size={15} />
				</button>
			</div>
			<div class="pointer-events-auto flex items-center gap-1.5">
				{#if stats}
					<button type="button" class="chip px-3 font-mono text-[11px] tabular-nums" onclick={() => (showStats = !showStats)} title="Frames per second: click for details">
						{stats.fps.toFixed(0)} fps
					</button>
				{/if}
				<button type="button" class="chip" onclick={toggleFullscreen} aria-label={fullscreen ? 'Leave fullscreen' : 'Fullscreen'} title="Fullscreen">
					{#if fullscreen}<Minimize size={16} />{:else}<Maximize size={16} />{/if}
				</button>
			</div>
		</div>
		{#if free}
			<div class="pointer-events-none absolute top-3 left-3 rounded-lg bg-black/45 px-3 py-2 text-[11px] leading-relaxed text-white/85 backdrop-blur">
				{#if coarse}
					<p><b>{mode === 'walk' ? 'On foot' : 'Flying (no gravity)'}</b> · stick to move · drag to look</p>
				{:else}
					<p><b>{mode === 'walk' ? 'On foot' : 'Flying (no gravity)'}</b> · {locked ? 'Esc releases the mouse' : 'click the street to look around'}</p>
					{#if mode === 'walk'}
						<p><kbd>W A S D</kbd> walk · <kbd>Shift</kbd> run · <kbd>Space</kbd> jump · <kbd>C</kbd> crouch · <kbd>E</kbd> kick · <kbd>F</kbd> to fly · shop doors open as you come near · every building has stairs to its rooms</p>
					{:else}
						<p><kbd>W A S D</kbd> move · <kbd>Space</kbd> up · <kbd>Shift</kbd> down · <kbd>Ctrl</kbd> faster · wheel: speed · <kbd>F</kbd> back to the film</p>
					{/if}
				{/if}
			</div>
			{#if coarse}
				<div
					class="absolute bottom-16 left-5 h-28 w-28 touch-none rounded-full border border-white/30 bg-white/10"
					onpointerdown={stickDown} onpointermove={stickMove} onpointerup={stickUp} onpointercancel={stickUp}
					role="application" aria-label="Move"
				>
					<div class="absolute top-1/2 left-1/2 h-11 w-11 rounded-full bg-white/50" style:transform="translate(calc(-50% + {(stick?.x ?? 0) * 34}px), calc(-50% + {(stick?.y ?? 0) * 34}px))"></div>
				</div>
			{/if}
		{/if}
		{#if showStats && stats}
			<dl class="absolute right-3 bottom-14 grid grid-cols-[auto_auto] gap-x-3 gap-y-0.5 rounded-lg bg-black/55 px-3 py-2 font-mono text-[11px] text-white/85 backdrop-blur">
				<dt class="text-white/55">frame</dt><dd>{stats.cpuMs.toFixed(1)} ms CPU</dd>
				<dt class="text-white/55">scene</dt><dd>{stats.width} × {stats.height} ({Math.round(stats.scale * 100)}%) → {stats.outWidth} × {stats.outHeight}</dd>
				<dt class="text-white/55">instances</dt><dd>{stats.drawn} of {stats.instances} in view</dd>
				<dt class="text-white/55">triangles</dt><dd>{(stats.triangles / 1000).toFixed(0)}k</dd>
				<dt class="text-white/55">lights</dt><dd>{stats.lights} (clustered)</dd>
				<dt class="text-white/55">Vulkan</dt><dd>{stats.mode === 'jspi' ? 'JSPI' : 'deferred waits'} · {stats.device}</dd>
			</dl>
		{/if}
	{/if}
</div>

<style>
	.poster {
		background:
			radial-gradient(60% 50% at 22% 38%, rgb(255 42 109 / 0.5), transparent 70%),
			radial-gradient(50% 45% at 80% 30%, rgb(5 217 232 / 0.4), transparent 70%),
			radial-gradient(40% 40% at 55% 55%, rgb(255 159 28 / 0.28), transparent 70%),
			linear-gradient(180deg, #0a0714 0%, #150a24 45%, #0b0612 100%);
	}
	.signs {
		position: absolute;
		inset: 8% 6% 34%;
		background: repeating-linear-gradient(90deg, transparent 0 7%, rgb(255 255 255 / 0.06) 7% 9%, transparent 9% 16%, rgb(255 80 180 / 0.1) 16% 17.5%, transparent 17.5% 27%, rgb(80 230 255 / 0.1) 27% 29%);
		filter: blur(6px);
	}
	.rain {
		position: absolute;
		inset: -20% 0 0;
		background: repeating-linear-gradient(98deg, transparent 0 1.2%, rgb(255 255 255 / 0.05) 1.3% 1.4%, transparent 1.5% 3.1%);
		animation: fall 0.7s linear infinite;
	}
	.wet {
		position: absolute;
		inset: auto 0 0;
		height: 34%;
		background: linear-gradient(180deg, rgb(4 3 8 / 0.2), rgb(4 3 8 / 0.85));
	}
	@keyframes fall {
		from { transform: translateY(-6%); }
		to { transform: translateY(0); }
	}
	@media (prefers-reduced-motion: reduce) {
		.rain { animation: none; }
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
		background: rgb(12 6 20 / 0.55);
		color: rgb(255 255 255 / 0.9);
		backdrop-filter: blur(8px);
		transition: background 0.15s;
	}
	.chip:hover {
		background: rgb(12 6 20 / 0.8);
	}
	.chip:focus-visible {
		outline: 2px solid white;
		outline-offset: 2px;
	}
	.controls {
		background: linear-gradient(0deg, rgb(6 3 12 / 0.45), transparent);
	}
</style>
