<script lang="ts">
	// The frame of the demo on the page: a poster with an "Enter" button, then the canvas with its controls.
	// All rendering, input and sound live in index.ts: this component only starts it on a click, pauses it while the
	// canvas is off screen or the tab hidden, and stops it when it goes away.
	import { onMount } from 'svelte';
	import { Clapperboard, Footprints, Gauge, LoaderCircle, Maximize, Minimize, Move3d, TriangleAlert, Trees, Volume2, VolumeX } from '@lucide/svelte';
	import type { DemoProps } from '../../types';
	import { start, stop, unsupported, type AutumnRiver, type Mode, type Quality, type Stats } from './index';

	let { full = false }: DemoProps = $props();

	type Phase = 'poster' | 'loading' | 'running' | 'error';
	let phase = $state<Phase>('poster');
	let stage = $state('');
	let fraction = $state(0);
	let message = $state('');
	let stats = $state<Stats | null>(null);
	let quality = $state<Quality>('high');
	let muted = $state(false);
	let mode = $state<Mode>('film');
	const free = $derived(mode !== 'film');
	const NEXT: Record<Mode, Mode> = { film: 'walk', walk: 'fly', fly: 'film' };
	const LABEL: Record<Mode, string> = { film: 'Cinematic', walk: 'Walk', fly: 'Fly' };
	let locked = $state(false);
	let fullscreen = $state(false);
	let showStats = $state(false);
	let coarse = $state(false);
	let noWebGPU = $state<string | null>(null);

	let frame: HTMLDivElement;
	let canvas: HTMLCanvasElement;
	let demo: AutumnRiver | null = null;
	let visible = true;
	let gone = false;

	async function enter() {
		if (phase === 'loading' || phase === 'running') return;
		phase = 'loading';
		stage = 'Starting';
		fraction = 0;
		try {
			// Called from the click: the demo may open its AudioContext now.
			const made = await start({
				canvas,
				quality,
				muted,
				onProgress: (s, f) => { stage = s; fraction = f; },
				onStats: (s) => (stats = s),
				onMode: (next, lock) => { mode = next; locked = lock; },
				onError: fail
			});
			if (gone) return void stop(made);
			demo = made;
			phase = 'running';
			sync();
		} catch (e) {
			fail(e instanceof Error ? e : new Error(String(e)));
		}
	}

	function fail(error: Error) {
		console.error(error);
		message = error.message;
		phase = 'error';
		const old = demo;
		demo = null;
		if (old) void stop(old);
	}

	/** Runs the demo only when someone can see it. */
	function sync() {
		demo?.setRunning(phase === 'running' && visible && document.visibilityState === 'visible');
	}

	function setQuality(next: Quality) {
		quality = next;
		demo?.setQuality(next);
	}

	function toggleMute() {
		muted = !muted;
		demo?.setMuted(muted);
	}

	function toggleFullscreen() {
		if (document.fullscreenElement) void document.exitFullscreen();
		else void frame.requestFullscreen?.();
	}

	onMount(() => {
		noWebGPU = unsupported();
		coarse = matchMedia('(pointer: coarse)').matches;
		const seen = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; sync(); }, { threshold: 0.05 });
		seen.observe(frame);
		const resized = new ResizeObserver(() => demo?.resize());
		resized.observe(frame);
		const onVisibility = () => sync();
		const onFullscreen = () => { fullscreen = document.fullscreenElement === frame; demo?.resize(); };
		document.addEventListener('visibilitychange', onVisibility);
		document.addEventListener('fullscreenchange', onFullscreen);
		return () => {
			gone = true;
			seen.disconnect();
			resized.disconnect();
			document.removeEventListener('visibilitychange', onVisibility);
			document.removeEventListener('fullscreenchange', onFullscreen);
			const old = demo;
			demo = null;
			if (old) void stop(old);
		};
	});
</script>

<div
	bind:this={frame}
	class="autumn-river relative w-full overflow-hidden bg-[#1b1408] select-none {fullscreen ? 'h-full' : full ? 'h-[min(78vh,56rem)] min-h-[22rem] rounded-xl' : 'aspect-video rounded-xl'}"
>
	<canvas
		bind:this={canvas}
		tabindex="-1"
		class="absolute inset-0 h-full w-full touch-none outline-none {phase === 'running' ? (free ? 'cursor-crosshair' : 'cursor-grab active:cursor-grabbing') : ''}"
		aria-label="Autumn River: a forest valley at golden hour, rendered live with OpenGL ES 3.2"
	></canvas>

	{#if phase !== 'running'}
		<!-- The poster: the colours of the valley before it is drawn. -->
		<div class="poster absolute inset-0" aria-hidden="true">
			<div class="sun"></div>
			<div class="hills"></div>
			<div class="river"></div>
		</div>
		<div class="absolute inset-0 flex flex-col items-center justify-center gap-5 p-6 text-center text-white">
			{#if phase === 'poster'}
				<div>
					<h3 class="text-2xl font-semibold tracking-tight drop-shadow sm:text-3xl">Autumn River</h3>
					<p class="mx-auto mt-2 max-w-md text-sm text-white/80">
						A forest valley at golden hour, drawn with OpenGL ES 3.2 on WebGPU through Twilight. Every leaf, stone, ripple and sound is made in your browser.
					</p>
				</div>
				{#if noWebGPU}
					<p class="flex max-w-md items-start gap-2 rounded-lg bg-black/45 px-4 py-3 text-left text-sm text-amber-200">
						<TriangleAlert size={18} class="mt-0.5 shrink-0" />
						<span>This demo needs WebGPU: {noWebGPU} Try Chrome or Edge, Safari 26, or Firefox 141 or later.</span>
					</p>
				{:else}
					<button
						type="button"
						onclick={enter}
						class="group flex items-center gap-2.5 rounded-full bg-white/95 px-7 py-3 text-base font-semibold text-[#5a2a06] shadow-lg shadow-black/40 transition hover:scale-[1.03] hover:bg-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white"
					>
						<Trees size={20} class="transition group-hover:-translate-y-0.5" />
						Enter
					</button>
					<div class="flex items-center gap-2 text-xs text-white/75">
						<span>Quality</span>
						{#each ['high', 'low'] as const as q (q)}
							<button
								type="button"
								onclick={() => (quality = q)}
								aria-pressed={quality === q}
								class="rounded-full px-3 py-1 capitalize transition {quality === q ? 'bg-white/25 text-white' : 'bg-black/25 hover:bg-white/15'}"
							>{q}</button>
						{/each}
						<span class="hidden sm:inline">· with sound</span>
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
				<div class="flex max-w-lg flex-col items-center gap-3">
					<p class="flex items-start gap-2 rounded-lg bg-black/55 px-4 py-3 text-left text-sm text-amber-200">
						<TriangleAlert size={18} class="mt-0.5 shrink-0" />
						<span class="break-words">The valley could not be drawn: {message}</span>
					</p>
					<button type="button" class="rounded-full bg-white/20 px-4 py-1.5 text-xs hover:bg-white/30" onclick={enter}>Try again</button>
				</div>
			{/if}
		</div>
	{:else}
		<div class="pointer-events-none absolute inset-x-0 bottom-0 flex items-end justify-between gap-2 p-3">
			<div class="pointer-events-auto flex items-center gap-1.5">
				<button type="button" class="chip" onclick={toggleMute} aria-label={muted ? 'Unmute' : 'Mute'} aria-pressed={muted} title={muted ? 'Sound off' : 'Sound on'}>
					{#if muted}<VolumeX size={16} />{:else}<Volume2 size={16} />{/if}
				</button>
				<button type="button" class="chip gap-1.5 px-3 text-xs" onclick={() => setQuality(quality === 'high' ? 'low' : 'high')} title="Quality">
					<Gauge size={15} /><span class="capitalize">{quality}</span>
				</button>
				<button type="button" class="chip gap-1.5 px-3 text-xs" onclick={() => demo?.setMode(NEXT[mode])} aria-pressed={free} title="Camera: cinematic, walk, fly (F)">
					{#if mode === 'film'}<Clapperboard size={15} />{:else if mode === 'walk'}<Footprints size={15} />{:else}<Move3d size={15} />{/if}
					<span>{LABEL[mode]}</span>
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
					<p><b>{mode === 'walk' ? 'On foot' : 'Flying'}</b> · left thumb: move{mode === 'walk' ? ' (push further to run)' : ''} · drag: look{mode === 'walk' ? ' · tap: jump' : ''}</p>
				{:else if mode === 'walk'}
					<p><b>On foot</b> · {locked ? 'Esc releases the mouse' : 'click the scene to look around'}</p>
					<p><kbd>W A S D</kbd> walk · <kbd>Shift</kbd> run · <kbd>Space</kbd> jump · <kbd>C</kbd> crouch · <kbd>F</kbd> fly</p>
				{:else}
					<p><b>Flying</b> · {locked ? 'Esc releases the mouse' : 'click the scene to look around'}</p>
					<p><kbd>W A S D</kbd> move · <kbd>Space</kbd> up · <kbd>Shift</kbd> down · <kbd>Ctrl</kbd> faster · wheel: speed · <kbd>F</kbd> back to the film</p>
				{/if}
			</div>
			{#if coarse}
				<!-- Where the thumb goes (input.ts reads the touches; this only shows the place). -->
				<div class="pointer-events-none absolute bottom-16 left-6 flex h-24 w-24 items-center justify-center rounded-full border border-white/30 bg-white/10" aria-hidden="true">
					<div class="h-9 w-9 rounded-full bg-white/35"></div>
				</div>
			{/if}
		{/if}
		{#if showStats && stats}
			<div class="pointer-events-none absolute top-3 right-3 rounded-lg bg-black/45 px-3 py-2 text-right font-mono text-[11px] leading-relaxed text-white/85 backdrop-blur">
				<p>{stats.frameMs.toFixed(1)} ms · {stats.width}×{stats.height}</p>
				<p>{(stats.triangles / 1e6).toFixed(2)} M triangles · {stats.draws} draws</p>
				<p class="text-white/60">{stats.renderer}</p>
			</div>
		{/if}
	{/if}
</div>

<style>
	.chip {
		display: inline-flex;
		height: 2.1rem;
		min-width: 2.1rem;
		align-items: center;
		justify-content: center;
		border-radius: 9999px;
		background: rgb(0 0 0 / 0.45);
		color: rgb(255 255 255 / 0.9);
		backdrop-filter: blur(6px);
		transition: background 0.15s;
	}
	.chip:hover { background: rgb(0 0 0 / 0.65); }
	.chip[aria-pressed='true'] { background: rgb(255 255 255 / 0.28); }
	kbd {
		border-radius: 0.25rem;
		background: rgb(255 255 255 / 0.16);
		padding: 0 0.3rem;
		font-family: inherit;
	}
	.poster {
		background:
			radial-gradient(60% 55% at 32% 38%, rgb(255 214 140 / 0.9), transparent 70%),
			linear-gradient(180deg, #e9b869 0%, #d98c3a 34%, #7d3a12 60%, #2a1a0c 100%);
	}
	.poster .sun {
		position: absolute;
		inset: 0;
		background: repeating-conic-gradient(from 200deg at 32% 36%, rgb(255 240 200 / 0.14) 0deg 4deg, transparent 4deg 13deg);
		mask-image: radial-gradient(70% 70% at 32% 36%, black, transparent 75%);
	}
	.poster .hills {
		position: absolute;
		inset: 42% 0 0 0;
		background:
			radial-gradient(60% 90% at 12% 100%, #5a1f0a 55%, transparent 56%),
			radial-gradient(70% 100% at 88% 110%, #6b2a0c 55%, transparent 56%),
			radial-gradient(90% 60% at 50% 120%, #2b1a0b 60%, transparent 61%);
		opacity: 0.85;
	}
	.poster .river {
		position: absolute;
		inset: 66% 30% 0 30%;
		background: linear-gradient(180deg, rgb(255 226 170 / 0.75), rgb(120 150 160 / 0.5));
		clip-path: polygon(44% 0, 56% 0, 100% 100%, 0 100%);
		filter: blur(6px);
	}
</style>
