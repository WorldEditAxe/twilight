<script lang="ts">
	// The reef's frame on the page: a poster with a "Dive in" button, then the canvas with its controls.
	// Rendering (reef.ts) and sound (audio.ts) only start on that click, pause while the canvas is off screen
	// or the tab hidden, and are torn down when the component goes away.
	import { onMount } from 'svelte';
	import { Gauge, LoaderCircle, Maximize, Minimize, Move3d, Pause, Play, TriangleAlert, Volume2, VolumeX, Waves } from '@lucide/svelte';
	import type { DemoProps } from '../../types';
	import { Reef, unsupported, type Quality, type ReefStats } from './reef';
	import { ReefAudio } from './audio';

	let { full = false }: DemoProps = $props();

	type Phase = 'poster' | 'loading' | 'running' | 'error';
	let phase = $state<Phase>('poster');
	let stage = $state('');
	let fraction = $state(0);
	let message = $state('');
	let stats = $state<ReefStats | null>(null);
	let quality = $state<Quality>('high');
	let muted = $state(false);
	let paused = $state(false);
	let fullscreen = $state(false);
	let showStats = $state(false);
	let unsupportedWhy = $state<string | null>(null);

	let frame: HTMLDivElement;
	let canvas = $state<HTMLCanvasElement | null>(null);
	let reef: Reef | null = null;
	let loading: Promise<void> | null = null;
	const audio = new ReefAudio();
	let visible = true;
	let gone = false;
	// A canvas keeps its context for life, and a reef its device: changing quality makes new ones.
	let generation = $state(0);

	async function begin() {
		if (!canvas || loading) return;
		phase = 'loading';
		fraction = 0;
		stage = 'Starting';
		const target = canvas, wanted = quality;
		loading = (async () => {
			try {
				const made = await Reef.create({
					canvas: target,
					quality: wanted,
					onProgress: (s, f) => { stage = s; fraction = f; },
					onStats: (s) => (stats = s),
					onError: fail,
					onContact: (seabed, strength, bump) => audio.contact(seabed, strength, bump)
				});
				if (gone) return void (await made.dispose());
				reef = made;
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
		phase = 'error';
		void audio.setActive(false);
	}

	function dive() {
		// The click is the user's gesture: audio may start now, and only now.
		void audio.start();
		void begin();
	}

	/** Runs the reef when it should: started, not paused by hand, on screen, in a visible tab. */
	function sync() {
		const run = phase === 'running' && !paused && visible && document.visibilityState === 'visible';
		if (reef) {
			if (run) reef.start();
			else reef.pause();
		}
		void audio.setActive(run);
	}

	async function setQuality(next: Quality) {
		if (next === quality || phase === 'loading') return;
		free = false;
		quality = next;
		if (phase !== 'running') return;
		const old = reef;
		reef = null;
		phase = 'loading';
		stage = 'Changing quality';
		fraction = 0;
		await old?.dispose();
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
	// On the dive, dragging turns the diver's head. In free flight (the button, or F) the viewer swims the camera:
	// a click captures the mouse for looking, the keys move; on a touch screen a stick moves and a drag looks.
	let free = $state(false);
	let locked = $state(false);
	let coarse = $state(false);
	let stick = $state<{ x: number; y: number } | null>(null);
	const held = new Set<string>();
	const now = () => performance.now() / 1000;

	function setFree(next: boolean) {
		if (!reef || phase !== 'running') return;
		free = next;
		reef.camera.setFree(next);
		held.clear();
		applyKeys();
		if (!next && document.pointerLockElement) document.exitPointerLock();
	}

	/** The keys held, as a wish: W/S ahead and back, A/D sideways, Space or E up, Shift or Q down, Ctrl to hurry. */
	function applyKeys() {
		const camera = reef?.camera;
		if (!camera) return;
		const axis = (plus: string[], minus: string[]) => (plus.some((k) => held.has(k)) ? 1 : 0) - (minus.some((k) => held.has(k)) ? 1 : 0);
		camera.wish[0] = axis(['KeyD', 'ArrowRight'], ['KeyA', 'ArrowLeft']) + (stick?.x ?? 0);
		camera.wish[1] = axis(['Space', 'KeyE'], ['ShiftLeft', 'ShiftRight', 'KeyQ']);
		camera.wish[2] = axis(['KeyW', 'ArrowUp'], ['KeyS', 'ArrowDown']) - (stick?.y ?? 0);
		camera.boost = held.has('ControlLeft') || held.has('ControlRight');
	}

	const FLIGHT_KEYS = /^(Key[WASDQE]|Arrow(Up|Down|Left|Right)|Space|Shift(Left|Right)|Control(Left|Right))$/;
	function keyDown(e: KeyboardEvent) {
		if (phase !== 'running' || e.altKey || e.metaKey) return;
		const target = e.target as HTMLElement | null;
		if (target && /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName)) return;
		// Only while the reef has the viewer's attention: its frame holds the focus, the pointer, or the whole screen.
		const mine = locked || fullscreen || frame.contains(document.activeElement) || frame.matches(':hover');
		if (!mine) return;
		if (e.code === 'KeyF' && !e.ctrlKey && !e.repeat) {
			setFree(!free);
			e.preventDefault();
		} else if (free && FLIGHT_KEYS.test(e.code)) {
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
		const canvasEl = e.currentTarget as HTMLElement;
		if (free && e.pointerType === 'mouse') {
			// Mouse look needs the pointer captured: it must not stop at the edge of the screen.
			if (!locked) void (canvasEl.requestPointerLock() as unknown as Promise<void> | undefined)?.catch?.(() => {});
			return;
		}
		dragging = true;
		canvasEl.setPointerCapture(e.pointerId);
	}
	function pointerMove(e: PointerEvent) {
		if (!reef) return;
		if (locked) reef.camera.look(e.movementX * 0.0022, -e.movementY * 0.0022, now());
		else if (dragging) reef.camera.look(e.movementX * 0.004 * (free ? -1 : 1), -e.movementY * 0.004 * (free ? -1 : 1), now());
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
		unsupportedWhy = unsupported();
		const seen = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; sync(); }, { threshold: 0.05 });
		seen.observe(frame);
		const resized = new ResizeObserver(() => reef?.resize());
		resized.observe(frame);
		const onVisibility = () => sync();
		const onFullscreen = () => { fullscreen = document.fullscreenElement === frame; reef?.resize(); };
		const onLock = () => { locked = !!document.pointerLockElement && frame.contains(document.pointerLockElement); };
		const onBlur = () => { held.clear(); applyKeys(); };
		// The wheel sets the swimming speed (and must not scroll the page meanwhile: so, not a passive listener).
		const onWheel = (e: WheelEvent) => {
			if (!free || !reef) return;
			reef.camera.speed = Math.min(14, Math.max(0.4, reef.camera.speed * Math.exp(-e.deltaY * 0.0012)));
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
			const old = reef;
			reef = null;
			void old?.dispose();
		};
	});
</script>

<div
	bind:this={frame}
	class="reef relative w-full overflow-hidden bg-[#031a2c] select-none {fullscreen ? '' : 'rounded-xl'} {full && !fullscreen ? 'h-[min(78vh,56rem)] min-h-[22rem]' : fullscreen ? 'h-full' : 'aspect-video'}"
>
	{#key generation}
		<canvas
			bind:this={canvas}
			class="absolute inset-0 h-full w-full touch-none {phase === 'running' ? 'cursor-grab active:cursor-grabbing' : ''}"
			onpointerdown={pointerDown}
			onpointermove={pointerMove}
			onpointerup={pointerUp}
			onpointercancel={pointerUp}
			aria-label="Coral reef, rendered live with Vulkan"
		></canvas>
	{/key}

	{#if phase !== 'running'}
		<!-- The poster: the colours of the dive before it starts. -->
		<div class="poster absolute inset-0" aria-hidden="true">
			<div class="rays"></div>
			<div class="floor"></div>
		</div>
		<div class="absolute inset-0 flex flex-col items-center justify-center gap-5 p-6 text-center text-white">
			{#if phase === 'poster'}
				<div>
					<h3 class="text-2xl font-semibold tracking-tight drop-shadow sm:text-3xl">Coral Reef</h3>
					<p class="mx-auto mt-2 max-w-md text-sm text-white/75">
						A Vulkan renderer in TypeScript, running on WebGPU through Twilight. Everything you will see and hear is generated in your browser.
					</p>
				</div>
				{#if unsupportedWhy}
					<p class="flex max-w-md items-start gap-2 rounded-lg bg-black/40 px-4 py-3 text-left text-sm text-amber-200">
						<TriangleAlert size={18} class="mt-0.5 shrink-0" />
						<span>{unsupportedWhy} The reef needs WebGPU and JSPI: Chrome or Edge 137 or later.</span>
					</p>
				{:else}
					<button
						type="button"
						onclick={dive}
						class="group flex items-center gap-2.5 rounded-full bg-white/95 px-7 py-3 text-base font-semibold text-[#04324f] shadow-lg shadow-cyan-950/40 transition hover:scale-[1.03] hover:bg-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white"
					>
						<Waves size={20} class="transition group-hover:-translate-y-0.5" />
						Dive in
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
						<span class="hidden sm:inline">· 16 MB · with sound</span>
					</div>
				{/if}
			{:else if phase === 'loading'}
				<LoaderCircle size={30} class="animate-spin text-white/80" />
				<div class="w-64 max-w-full">
					<div class="h-1.5 overflow-hidden rounded-full bg-white/20" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(fraction * 100)}>
						<div class="h-full rounded-full bg-white/90 transition-[width] duration-300" style:width="{Math.round(fraction * 100)}%"></div>
					</div>
					<p class="mt-2.5 truncate text-xs text-white/75">{stage}</p>
				</div>
			{:else}
				<p class="flex max-w-lg items-start gap-2 rounded-lg bg-black/50 px-4 py-3 text-left text-sm text-amber-200">
					<TriangleAlert size={18} class="mt-0.5 shrink-0" />
					<span class="break-words">The reef could not start: {message}</span>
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
				<button type="button" class="chip gap-1.5 px-3 text-xs" onclick={() => setQuality(quality === 'high' ? 'low' : 'high')} title="Quality: reloads the reef">
					<Gauge size={15} /><span class="capitalize">{quality}</span>
				</button>
				<button type="button" class="chip gap-1.5 px-3 text-xs" onclick={() => setFree(!free)} aria-pressed={free} title="Free camera (F)">
					<Move3d size={15} /><span>{free ? 'Free camera' : 'Guided dive'}</span>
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
			<!-- How to fly; and on a touch screen, the stick. -->
			<div class="pointer-events-none absolute top-3 left-3 rounded-lg bg-black/45 px-3 py-2 text-[11px] leading-relaxed text-white/85 backdrop-blur">
				{#if coarse}
					<p><b>Free camera</b> · stick to swim · drag to look</p>
				{:else}
					<p><b>Free camera</b> · {locked ? 'Esc releases the mouse' : 'click the reef to look around'}</p>
					<p><kbd>W A S D</kbd> swim · <kbd>Space</kbd>/<kbd>E</kbd> up · <kbd>Shift</kbd>/<kbd>Q</kbd> down · <kbd>Ctrl</kbd> faster · wheel: speed · <kbd>F</kbd> back to the dive</p>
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
				<dt class="text-white/55">frame</dt><dd>{stats.frameMs.toFixed(1)} ms CPU · {stats.gpuMs.toFixed(1)} ms to GPU done</dd>
				<dt class="text-white/55">scene</dt><dd>{stats.width} × {stats.height} ({Math.round(stats.scale * 100)}%)</dd>
				<dt class="text-white/55">colonies</dt><dd>{stats.drawn} of {stats.colonies} in view</dd>
				<dt class="text-white/55">triangles</dt><dd>{(stats.triangles / 1000).toFixed(0)}k</dd>
				<dt class="text-white/55">fish</dt><dd>{stats.fish} (compute)</dd>
				<dt class="text-white/55">GPU waits</dt><dd>{stats.device}</dd>
			</dl>
		{/if}
	{/if}
</div>

<style>
	.poster {
		background:
			radial-gradient(120% 70% at 62% -12%, rgb(190 240 255 / 0.85), rgb(64 170 214 / 0.55) 28%, transparent 62%),
			linear-gradient(180deg, #1c86b8 0%, #0d5f8f 38%, #073f66 68%, #04263f 100%);
	}
	.rays {
		position: absolute;
		inset: -20% -10% 0;
		background: repeating-linear-gradient(104deg, transparent 0 5%, rgb(255 255 255 / 0.07) 6% 8%, transparent 9% 15%, rgb(255 255 255 / 0.05) 16% 17%, transparent 18% 24%);
		mask-image: linear-gradient(180deg, #000, transparent 75%);
		animation: sway 9s ease-in-out infinite alternate;
	}
	.floor {
		position: absolute;
		inset: auto 0 0;
		height: 28%;
		background: radial-gradient(60% 100% at 30% 100%, rgb(3 22 38 / 0.9), transparent 70%), radial-gradient(50% 90% at 78% 100%, rgb(3 22 38 / 0.85), transparent 70%);
	}
	@keyframes sway {
		from { transform: translateX(-2%) skewX(-2deg); }
		to { transform: translateX(2%) skewX(2deg); }
	}
	@media (prefers-reduced-motion: reduce) {
		.rays { animation: none; }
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
		background: rgb(2 20 34 / 0.55);
		color: rgb(255 255 255 / 0.9);
		backdrop-filter: blur(8px);
		transition: background 0.15s;
	}
	.chip:hover {
		background: rgb(2 20 34 / 0.8);
	}
	.chip:focus-visible {
		outline: 2px solid white;
		outline-offset: 2px;
	}
	.controls {
		background: linear-gradient(0deg, rgb(0 12 24 / 0.45), transparent);
	}
</style>
