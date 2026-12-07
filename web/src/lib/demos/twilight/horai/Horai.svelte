<!--
	Hōrai's stage: the canvas, the poster with its Enter button (the click that also allows sound), loading progress,
	and the controls over the running demo (sound, quality, time of day, film / walk, fullscreen, FPS).

	Props: { full?: boolean }  tall on the demo's own page, 16:9 when embedded.

	The demo starts only on Enter; it pauses while offscreen or in a hidden tab (rendering and audio), and unmounting
	destroys the GL context, the GPUDevice and the AudioContext.
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import {
		Clapperboard, Footprints, Gauge, LoaderCircle, Maximize, Minimize, Play, RotateCcw, SunMoon, TriangleAlert, Volume2, VolumeX
	} from '@lucide/svelte';
	import type { DemoProps } from '../../types.ts';
	import { createHorai, type HoraiHandle, type HoraiRun, type HoraiState, type Mode, type Quality } from './index.ts';

	let { full = false }: DemoProps = $props();

	let frame: HTMLDivElement;
	let canvas: HTMLCanvasElement;
	let stage = $state<HoraiState>({ kind: 'idle' });
	let progress = $state(0);
	let label = $state('');
	let fps = $state(0);
	let muted = $state(false);
	let quality = $state<Quality>('high');
	let mode = $state<Mode>('cinematic');
	let shot = $state('');
	let daylight = $state(1);
	let fullscreen = $state(false);
	let touch = $state(false);
	let hintUntil = $state(0);
	let now = $state(0);

	let runner: HoraiRun | null = null;
	let handle: HoraiHandle | null = null;
	let visible = true;

	const supported = typeof navigator === 'undefined' || 'gpu' in navigator;
	const running = $derived(stage.kind === 'running');

	function enter() {
		if (!supported || stage.kind === 'loading' || stage.kind === 'running') return;
		// A weaker default for phones and small screens; the toggle is there for the brave.
		if (stage.kind === 'idle' && (touch || Math.min(screen.width, screen.height) < 700)) quality = 'low';
		const horai = createHorai({
			quality,
			onProgress: (f, l) => {
				progress = f;
				label = l;
			},
			onMode: (m) => {
				mode = m;
				hintUntil = performance.now() + 9000;
			},
			onStatus: (s) => {
				shot = s.shot;
				daylight = s.daylight;
				fps = s.fps;
				now = performance.now();
			}
		});
		handle = horai.handle;
		progress = 0;
		label = 'Loading Twilight';
		// A runner per attempt (after an error "Try again" starts from nothing).
		void runner?.destroy();
		const r = horai.run(canvas, {
			// The resolution is fixed when the demo starts: the canvas times the display's pixel ratio, capped by the quality chosen then.
			maxDpr: quality === 'high' ? 1.5 : 1,
			onState: (s) => runner === r && (stage = s)
		});
		runner = r;
		r.resize(frame.clientWidth, frame.clientHeight);
		r.setVisible(visible);
		void r.start().then(() => {
			if (runner !== r) return;
			// Sound starts with the picture (the Enter click is the gesture that allows it).
			if (handle?.audio && !handle.audio.started) void handle.audio.start().catch(() => {});
			handle?.audio?.setMuted(muted);
			handle?.audio?.setPaused(!visible || document.hidden);
			hintUntil = performance.now() + 12000;
		});
		if (import.meta.env.DEV) (window as unknown as { __horai?: unknown }).__horai = { handle: horai.handle, runner: r };
	}

	function toggleSound() {
		muted = !muted;
		const audio = handle?.audio;
		if (!audio) return;
		if (!audio.started) void audio.start().catch(() => {});
		audio.setMuted(muted);
	}
	function toggleQuality() {
		quality = quality === 'high' ? 'low' : 'high';
		handle?.setQuality(quality);
	}
	function toggleMode() {
		if (mode === 'cinematic') {
			handle?.walk();
			canvas.focus({ preventScroll: true });
		} else handle?.film();
	}
	function toggleFullscreen() {
		if (document.fullscreenElement) void document.exitFullscreen();
		else void frame.requestFullscreen?.().catch(() => {});
	}
	/** A click on the running canvas is also a gesture: sound that the browser held back may start now. */
	function onCanvasPointer() {
		const audio = handle?.audio;
		if (audio && !audio.started) void audio.start().catch(() => {});
	}

	onMount(() => {
		touch = matchMedia('(pointer: coarse)').matches;
		const ro = new ResizeObserver(([e]) => runner?.resize(e.contentRect.width, e.contentRect.height));
		ro.observe(frame);
		const pause = () => {
			const on = visible && !document.hidden;
			runner?.setVisible(visible);
			handle?.audio?.setPaused(!on);
		};
		const io = new IntersectionObserver(([e]) => {
			visible = e.isIntersecting;
			pause();
		});
		io.observe(frame);
		const onFullscreen = () => (fullscreen = document.fullscreenElement === frame);
		document.addEventListener('fullscreenchange', onFullscreen);
		document.addEventListener('visibilitychange', pause);
		return () => {
			ro.disconnect();
			io.disconnect();
			document.removeEventListener('fullscreenchange', onFullscreen);
			document.removeEventListener('visibilitychange', pause);
			if (document.fullscreenElement === frame) void document.exitFullscreen();
			const r = runner;
			runner = null;
			handle = null;
			void r?.destroy();
		};
	});

	const hint = $derived(
		mode === 'walk'
			? 'WASD to walk · mouse to look · Shift runs · Space jumps · in the lake: Space up, C down · Esc for the film'
			: mode === 'orbit'
				? 'Drag to turn · pinch to zoom'
				: touch
					? 'Drag to look around the island'
					: 'Click the scene to walk the island and swim in the lake'
	);
	const button =
		'pointer-events-auto grid size-9 place-items-center rounded-full bg-black/45 text-white/85 backdrop-blur-sm transition hover:bg-black/65 hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white/70';
</script>

<div
	bind:this={frame}
	class="horai relative w-full overflow-hidden bg-[#05060d] select-none {fullscreen ? 'h-full' : full ? 'h-[min(80vh,58rem)] min-h-[22rem] rounded-xl' : 'aspect-video rounded-xl'}"
>
	<canvas
		bind:this={canvas}
		tabindex="0"
		aria-label="Hōrai: a floating island garden in space, rendered live with OpenGL 4.6 through Twilight"
		onpointerdown={onCanvasPointer}
		class="absolute inset-0 block h-full w-full touch-none outline-none transition-opacity duration-1000 {running ? 'opacity-100' : 'opacity-0'}"
	></canvas>

	{#if !running}
		<!-- The poster: stars, the planet's limb, the island's silhouette, in CSS. -->
		<div class="poster absolute inset-0" aria-hidden="true">
			<div class="stars"></div>
			<div class="planet"></div>
			<div class="ring"></div>
			<div class="isle"></div>
		</div>
		<div class="absolute inset-0 flex flex-col items-center justify-center gap-5 p-6 text-center text-white">
			<div>
				<p class="font-mono text-[11px] tracking-[0.35em] text-white/55 uppercase">OpenGL 4.6 · Twilight</p>
				<h3 class="mt-2 text-4xl font-semibold tracking-tight drop-shadow-lg sm:text-5xl">Hōrai <span class="align-middle text-2xl font-normal text-white/60 sm:text-3xl">蓬莱</span></h3>
				<p class="mx-auto mt-3 max-w-md text-sm leading-relaxed text-white/75">
					An island garden adrift between a ringed planet and its asteroid belt. Walk it, swim its lake, listen.
				</p>
			</div>
			{#if !supported || stage.kind === 'unsupported'}
				<p class="flex max-w-md items-start gap-2 rounded-lg bg-black/50 px-4 py-3 text-left text-sm text-amber-200">
					<TriangleAlert size={18} class="mt-0.5 shrink-0" />
					This browser has no WebGPU, which Twilight renders through. Try a recent Chrome or Edge.
				</p>
			{:else if stage.kind === 'loading'}
				<div class="w-64 max-w-full" role="status" aria-live="polite">
					<div class="h-1 overflow-hidden rounded-full bg-white/15">
						<div class="h-full rounded-full bg-gradient-to-r from-rose-300 to-amber-200 transition-[width] duration-300" style:width="{Math.max(4, progress * 100)}%"></div>
					</div>
					<p class="mt-2.5 flex items-center justify-center gap-2 font-mono text-[11px] text-white/65">
						<LoaderCircle size={12} class="animate-spin" />{label || stage.message}
					</p>
				</div>
			{:else if stage.kind === 'error'}
				<p class="max-h-40 max-w-lg overflow-auto rounded-lg bg-black/55 px-4 py-3 text-left font-mono text-xs whitespace-pre-wrap text-rose-200">
					{stage.message.length > 700 ? `${stage.message.slice(0, 700)}…` : stage.message}
				</p>
				<button type="button" onclick={enter} class="flex items-center gap-2 rounded-full border border-white/25 px-5 py-2 text-sm font-medium transition hover:bg-white/10">
					<RotateCcw size={14} /> Try again
				</button>
			{:else}
				<button
					type="button"
					onclick={enter}
					class="group flex items-center gap-2.5 rounded-full bg-white/95 px-8 py-3 text-base font-semibold text-[#1a1020] shadow-lg shadow-rose-950/40 transition hover:scale-[1.03] hover:bg-white focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-white"
				>
					<Play size={18} class="fill-current" /> Enter
				</button>
				<p class="font-mono text-[11px] text-white/50">15 MB · with sound · needs WebGPU</p>
			{/if}
		</div>
	{:else}
		<div class="pointer-events-none absolute inset-x-0 top-0 flex items-start justify-between gap-3 p-3">
			<span class="rounded-full bg-black/35 px-3 py-1.5 font-mono text-[10.5px] text-white/70 backdrop-blur-sm">
				{shot}{daylight < 0.3 ? ' · night' : ''}
			</span>
			<div class="flex gap-1.5">
				<button type="button" class={button} onclick={toggleMode} title={mode === 'cinematic' ? 'Walk the island' : 'Back to the film'} aria-label={mode === 'cinematic' ? 'Walk the island' : 'Back to the film'}>
					{#if mode === 'cinematic'}<Footprints size={16} />{:else}<Clapperboard size={16} />{/if}
				</button>
				<button type="button" class={button} onclick={() => handle?.skipTime()} title="Another time of day" aria-label="Skip to another time of day">
					<SunMoon size={16} />
				</button>
				<button type="button" class={button} onclick={toggleSound} title={muted ? 'Sound on' : 'Sound off'} aria-label={muted ? 'Turn the sound on' : 'Turn the sound off'} aria-pressed={!muted}>
					{#if muted}<VolumeX size={16} />{:else}<Volume2 size={16} />{/if}
				</button>
				<button type="button" class="{button} !w-auto gap-1.5 px-3 font-mono text-[10.5px]" onclick={toggleQuality} title="Quality: grass, shadows, light shafts, resolution" aria-label="Quality: {quality}">
					<Gauge size={14} />{quality === 'high' ? 'High' : 'Low'}
				</button>
				<button type="button" class={button} onclick={toggleFullscreen} title={fullscreen ? 'Leave fullscreen' : 'Fullscreen'} aria-label={fullscreen ? 'Leave fullscreen' : 'Fullscreen'}>
					{#if fullscreen}<Minimize size={16} />{:else}<Maximize size={16} />{/if}
				</button>
			</div>
		</div>
		<div class="pointer-events-none absolute inset-x-0 bottom-0 flex items-end justify-between gap-3 p-3 font-mono text-[10.5px] text-white/60">
			<span class="rounded-full bg-black/35 px-3 py-1.5 backdrop-blur-sm transition-opacity duration-1000 {now < hintUntil || mode !== 'cinematic' ? 'opacity-100' : 'opacity-0'}">{hint}</span>
			<span class="shrink-0 text-right">
				{#if stage.kind === 'running' && stage.info}<span class="hidden md:inline">{stage.info} · </span>{/if}{fps ? `${fps.toFixed(0)} fps` : ''}
			</span>
		</div>
	{/if}
</div>

<style>
	.poster {
		background:
			radial-gradient(120% 90% at 50% 118%, rgb(255 190 140 / 0.16), transparent 55%),
			radial-gradient(60% 50% at 78% 8%, rgb(140 90 255 / 0.2), transparent 70%),
			radial-gradient(50% 40% at 12% 22%, rgb(60 160 200 / 0.16), transparent 70%),
			#05060d;
	}
	.stars {
		position: absolute;
		inset: 0;
		background-image:
			radial-gradient(1px 1px at 12% 18%, #fff, transparent), radial-gradient(1px 1px at 28% 62%, #cfe0ff, transparent),
			radial-gradient(1.5px 1.5px at 43% 12%, #fff, transparent), radial-gradient(1px 1px at 57% 38%, #ffe9c9, transparent),
			radial-gradient(1px 1px at 68% 78%, #fff, transparent), radial-gradient(1.5px 1.5px at 83% 24%, #d6e4ff, transparent),
			radial-gradient(1px 1px at 91% 58%, #fff, transparent), radial-gradient(1px 1px at 7% 81%, #fff, transparent),
			radial-gradient(1px 1px at 36% 88%, #ffd9d9, transparent), radial-gradient(1px 1px at 74% 6%, #fff, transparent);
		background-size: 340px 260px, 410px 300px, 520px 380px, 290px 330px, 460px 290px, 380px 420px, 310px 270px, 440px 350px, 360px 310px, 500px 400px;
		opacity: 0.8;
	}
	.planet {
		position: absolute;
		left: 50%;
		bottom: -68%;
		width: 130%;
		aspect-ratio: 1;
		transform: translateX(-50%);
		border-radius: 50%;
		background: radial-gradient(circle at 60% 12%, #7fb5c9 0%, #2c6f8e 18%, #153e5c 38%, #08182b 62%, #04060e 78%);
		box-shadow: 0 0 80px 8px rgb(90 170 255 / 0.25), inset 0 14px 40px rgb(190 230 255 / 0.3);
		opacity: 0.9;
	}
	.ring {
		position: absolute;
		left: 50%;
		bottom: 2%;
		width: 170%;
		height: 26%;
		transform: translateX(-50%) rotate(-7deg);
		border-radius: 50%;
		border: 2px solid rgb(240 220 190 / 0.25);
		box-shadow: 0 0 0 10px rgb(240 220 190 / 0.06), 0 0 0 22px rgb(240 220 190 / 0.1), 0 0 0 30px rgb(240 220 190 / 0.04);
	}
	.isle {
		position: absolute;
		left: 50%;
		top: 60%;
		width: min(34%, 300px);
		aspect-ratio: 3.2;
		transform: translate(-50%, -50%);
		background: #020308;
		clip-path: polygon(0 30%, 12% 22%, 22% 26%, 30% 4%, 38% 0, 44% 8%, 47% 24%, 60% 22%, 66% 12%, 74% 12%, 78% 24%, 100% 30%, 86% 46%, 72% 60%, 60% 86%, 52% 100%, 44% 78%, 30% 62%, 14% 48%);
		opacity: 0.92;
	}
</style>
