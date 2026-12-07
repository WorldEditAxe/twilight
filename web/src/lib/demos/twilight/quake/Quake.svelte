<script lang="ts">
	import { base } from '#lib/base.ts';
	// vkQuake's frame on the page: a poster with a start button and the download size, the loading progress, then the
	// canvas with mute, fullscreen, the graphics settings (graphics.ts) and the controls. The engine (quake.ts) starts on the click (the user's gesture also
	// lets the sound start) and is torn down when the component goes away.
	import { onDestroy, tick } from 'svelte';
	import { Gamepad2, Keyboard, LoaderCircle, Maximize, Minimize, MousePointer2, Pause, Play, Scale, SlidersHorizontal, TriangleAlert, Volume2, VolumeX } from '@lucide/svelte';
	import type { DemoProps } from '../../types';
	import { startQuake, Unsupported, type QuakeHandle, type QuakeStats } from './quake';
	import { PRESETS, loadGraphics, presetOf, saveGraphics, type Graphics } from './graphics';

	let { full = false }: DemoProps = $props();

	type Phase = 'poster' | 'loading' | 'running' | 'stopped' | 'error' | 'unsupported';
	let phase = $state<Phase>('poster');
	let stage = $state('');
	let fraction = $state(0);
	let message = $state('');
	let muted = $state(false);
	let paused = $state(false);
	let fullscreen = $state(false);
	let locked = $state(false);
	let wantsLock = $state(false);
	let showHelp = $state(true);
	let showLicence = $state(false);
	let stats = $state<QuakeStats | null>(null);
	let showGraphics = $state(false);
	let graphics = $state<Graphics>(loadGraphics());
	const preset = $derived(presetOf(graphics));

	let frame: HTMLDivElement;
	let canvas = $state<HTMLCanvasElement | null>(null);
	let quake: QuakeHandle | null = null;
	let gone = false;
	let statsTimer: ReturnType<typeof setInterval> | undefined;

	async function begin() {
		if (!canvas || phase === 'loading') return;
		phase = 'loading';
		fraction = 0;
		stage = 'Starting';
		try {
			const made = await startQuake({
				canvas,
				muted,
				onProgress: (s, f) => {
					stage = s;
					fraction = f;
				},
				onExit: (error) => {
					quake = null;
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
			quake = made;
			made.setGraphics(graphics);
			phase = 'running';
			await tick(); // the canvas is visible now: it can take the focus (the keys go to the game)
			canvas?.focus({ preventScroll: true });
			statsTimer = setInterval(() => (stats = quake?.stats() ?? null), 500);
			if (import.meta.env.DEV) (window as unknown as { quake?: QuakeHandle }).quake = made; // the checks drive it
		} catch (e) {
			fail(e instanceof Error ? e : new Error(String(e)));
		}
	}

	function fail(error: Error) {
		console.error(error);
		message = error.message;
		phase = error instanceof Unsupported ? 'unsupported' : 'error';
	}

	function toggleMute() {
		muted = !muted;
		quake?.setMuted(muted);
	}
	function togglePause() {
		paused = !paused;
		quake?.setPaused(paused);
	}
	/** Changes some settings (or all, for a preset): applied at once, and remembered in this browser. */
	function setGraphics(change: Partial<Graphics>) {
		graphics = { ...graphics, ...change };
		saveGraphics(graphics);
		quake?.setGraphics(graphics);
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
		void quake?.stop();
		quake = null;
	});
</script>

{#snippet choice<T extends string | number>(label: string, title: string, value: T, options: [T, string][], set: (v: T) => void)}
	<div class="row" {title}>
		<span>{label}</span>
		<span class="flex gap-0.5">
			{#each options as [v, name] (v)}
				<button type="button" class="seg {value === v ? 'on' : ''}" aria-pressed={value === v} onclick={() => set(v)}>{name}</button>
			{/each}
		</span>
	</div>
{/snippet}

{#snippet toggle(label: string, title: string, value: boolean, set: (v: boolean) => void)}
	<div class="row" {title}>
		<span>{label}</span>
		<button type="button" class="seg {value ? 'on' : ''}" role="switch" aria-checked={value} aria-label={label} onclick={() => set(!value)}>{value ? 'On' : 'Off'}</button>
	</div>
{/snippet}

{#snippet slider(label: string, title: string, value: number, set: (v: number) => void)}
	<label class="row" {title}>
		<span>{label}</span>
		<span class="flex items-center gap-2">
			<input type="range" min="0" max="1" step="0.05" {value} onchange={(e) => set(Number(e.currentTarget.value))} class="w-24 accent-amber-300" />
			<span class="w-7 text-right font-mono tabular-nums text-white/60">{Math.round(value * 100)}</span>
		</span>
	</label>
{/snippet}

<svelte:document onfullscreenchange={() => (fullscreen = document.fullscreenElement === frame)} />

<div bind:this={frame} class="relative w-full overflow-hidden bg-black {fullscreen ? 'h-full' : full ? 'aspect-[16/10] max-h-[82vh]' : 'aspect-video'}">
	<canvas
		bind:this={canvas}
		tabindex="0"
		class="absolute inset-0 h-full w-full outline-none {phase === 'running' ? '' : 'invisible'}"
		aria-label="vkQuake: click to play; the mouse looks around once captured"
	></canvas>

	{#if phase !== 'running'}
		<div class="poster absolute inset-0" aria-hidden="true"></div>
		<div class="absolute inset-0 flex flex-col items-center justify-center gap-5 p-6 text-center text-white">
			{#if phase === 'poster' || phase === 'stopped'}
				<div>
					<p class="text-xs tracking-[0.4em] text-amber-200/80 uppercase">vkQuake · Quake shareware</p>
					<h3 class="mt-1 text-2xl font-semibold tracking-tight drop-shadow sm:text-3xl">Quake, in the browser</h3>
					<p class="mx-auto mt-2 max-w-md text-sm text-white/75">
						The vkQuake engine compiled from C to WebAssembly, rendering with Vulkan on WebGPU through Twilight, with id Software’s
						Quake shareware: Episode 1, Dimension of the Doomed, and its three recorded demos.
					</p>
				</div>
				<button
					type="button"
					onclick={begin}
					class="group flex items-center gap-2.5 rounded-full bg-white/95 px-7 py-3 text-base font-semibold text-[#2a1606] shadow-lg shadow-black/50 transition hover:scale-[1.03] hover:bg-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white"
				>
					<Gamepad2 size={20} />
					{phase === 'stopped' ? 'Play again' : 'Play'}
				</button>
				<p class="text-xs text-white/60">11 MB download (kept by the browser for the next visit) · with sound · keyboard and mouse</p>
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
					<span>Quake cannot run in this browser: {message} It needs WebGPU and JSPI (Chrome or Edge 137 or later).</span>
				</p>
			{:else}
				<p class="flex max-w-lg items-start gap-2 rounded-lg bg-black/50 px-4 py-3 text-left text-sm text-amber-200">
					<TriangleAlert size={18} class="mt-0.5 shrink-0" />
					<span class="break-words whitespace-pre-wrap">Quake stopped: {message}</span>
				</p>
				<button type="button" class="chip px-4 text-sm" onclick={begin}>Try again</button>
			{/if}
		</div>
	{:else}
		{#if wantsLock && !locked}
			<div class="pointer-events-none absolute inset-x-0 top-3 flex justify-center">
				<p class="flex items-center gap-2 rounded-full bg-black/60 px-3 py-1.5 text-xs text-white/90 backdrop-blur">
					<MousePointer2 size={14} /> Click the game to capture the mouse
				</p>
			</div>
		{/if}
		{#if showHelp}
			<div class="help absolute top-3 left-3 max-w-[22rem] rounded-lg bg-black/55 px-3 py-2 text-[11px] leading-relaxed text-white/85 backdrop-blur">
				<p><kbd>W A S D</kbd> move · mouse look · <kbd>click</kbd> fire · <kbd>Space</kbd> jump · <kbd>1</kbd>–<kbd>8</kbd> or wheel: weapons</p>
				<p><kbd>Esc</kbd> menu (and frees the mouse) · <kbd>~</kbd> console · <kbd>Shift</kbd> run · <kbd>F</kbd>/<kbd>E</kbd> use</p>
				<button type="button" class="mt-1 text-white/60 underline hover:text-white" onclick={() => (showHelp = false)}>hide</button>
			</div>
		{/if}
		{#if showGraphics}
			<div class="panel absolute bottom-14 left-3 max-h-[calc(100%-5rem)] w-[19rem] max-w-[calc(100%-1.5rem)] overflow-y-auto rounded-lg bg-black/70 p-3 text-[11px] text-white/85 backdrop-blur" role="group" aria-label="Graphics settings">
				<div class="grid grid-cols-4 gap-1">
					{#each PRESETS as p (p.id)}
						<button type="button" class="seg {preset === p.id ? 'on' : ''}" aria-pressed={preset === p.id} title={p.title} onclick={() => setGraphics(p.graphics)}>{p.name}</button>
					{/each}
				</div>
				<p class="mt-1.5 min-h-[2.6em] text-white/55">{PRESETS.find((p) => p.id === preset)?.title ?? 'Your own mix of the settings below.'}</p>

				<p class="head">Image</p>
				{@render choice('Textures', 'vid_filter: Quake’s nearest texels, or bilinear filtering', graphics.filter, [['pixels', 'Pixels'], ['smooth', 'Smooth']], (v) => setGraphics({ filter: v }))}
				{@render toggle('Anisotropic', 'vid_anisotropic: textures stay sharp at grazing angles', graphics.anisotropic, (v) => setGraphics({ anisotropic: v }))}
				{@render choice('Anti-aliasing', 'vid_fsaa: multisampling of the scene', graphics.msaa, [[0, 'Off'], [4, '4x MSAA']], (v) => setGraphics({ msaa: v }))}
				{@render choice('Resolution', 'r_width, r_height: the scene at a fraction of the canvas (the menus and status bar stay sharp)', graphics.scale, [[1, '100%'], [0.75, '75%'], [0.5, '50%'], [0.35, '35%']], (v) => setGraphics({ scale: v }))}
				{@render choice('Upscaling', 'r_upscalefilter: how a scaled scene is enlarged', graphics.upscale, [['blocky', 'Blocky'], ['smooth', 'Smooth']], (v) => setGraphics({ upscale: v }))}
				{@render toggle('8-bit palette', 'vid_palettize: the 256 colours of the original game, dithered', graphics.palette, (v) => setGraphics({ palette: v }))}

				<p class="head">Post effects</p>
				{@render slider('Bloom', 'r_bloom: a soft glow around lights, lava and the sky', graphics.bloom, (v) => setGraphics({ bloom: v }))}
				{@render slider('Sharpen', 'r_sharpen: contrast-adaptive sharpening (after AMD’s CAS)', graphics.sharpen, (v) => setGraphics({ sharpen: v }))}
				{@render slider('Colour grade', 'r_colorgrade: richer colour, cool shadows, warm highlights', graphics.grade, (v) => setGraphics({ grade: v }))}
				{@render slider('Vignette', 'r_vignette: darker corners', graphics.vignette, (v) => setGraphics({ vignette: v }))}

				<p class="head">World</p>
				{@render toggle('Coloured light', 'r_litfiles: coloured lightmaps (.lit files) for maps that have them (the shareware’s do not); off is white light. From the next map loaded', graphics.coloured, (v) => setGraphics({ coloured: v }))}
				{@render toggle('Dynamic lights', 'r_dynamic: light from rockets, explosions and muzzle flashes', graphics.dynamic, (v) => setGraphics({ dynamic: v }))}
				{@render toggle('Ambient occlusion', 'r_ssao: vkQuake’s entity SSAO, a compute pass on subgroup operations', graphics.ssao, (v) => setGraphics({ ssao: v }))}
				{@render toggle('Smooth animation', 'r_lerpmodels, r_lerpmove: models interpolated between the server’s 10 Hz frames', graphics.smooth, (v) => setGraphics({ smooth: v }))}
				{@render choice('Particles', 'r_particles: squares, as in software Quake, or round dots', graphics.particles, [['square', 'Square'], ['round', 'Round']], (v) => setGraphics({ particles: v }))}
				{@render choice('Underwater', 'r_waterwarp: the whole screen wobbles, or the field of view does', graphics.waterwarp, [[1, 'Screen warp'], [2, 'FOV warp']], (v) => setGraphics({ waterwarp: v }))}
				{@render choice('Field of view', 'fov: degrees across a 4:3 view (wider screens see more)', graphics.fov, [[90, '90°'], [95, '95°'], [100, '100°'], [110, '110°']], (v) => setGraphics({ fov: v }))}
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
					<SlidersHorizontal size={15} /><span>{PRESETS.find((p) => p.id === preset)?.name ?? 'Custom'}</span>
				</button>
				<button type="button" class="chip" onclick={() => (showHelp = !showHelp)} aria-pressed={showHelp} aria-label="Controls" title="Controls">
					<Keyboard size={16} />
				</button>
				<button type="button" class="chip gap-1.5 px-3 text-xs" onclick={() => (showLicence = !showLicence)} aria-pressed={showLicence} title="Licences and source">
					<Scale size={15} /><span>Licences</span>
				</button>
			</div>
			<div class="pointer-events-auto flex items-center gap-1.5">
				{#if stats}
					<span class="chip px-3 font-mono text-[11px] tabular-nums" title="Frames per second; the engine's share of a frame">
						{stats.fps.toFixed(0)} fps · {stats.cpuMs.toFixed(1)} ms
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
				<a class="underline hover:text-white" href="https://github.com/Novum/vkQuake/tree/cd49f016939242e2e50276fe2881ff71278f12c3">vkQuake</a> (GPL-2.0) at
				cd49f01, with the web platform layer, patches and build script of
				<a class="underline hover:text-white" href="https://github.com/WorldEditAxe/twilight/tree/main/web/ports/quake">ports/quake</a>: the corresponding source.
			</p>
			<p class="mt-1">
				Game data: Quake shareware v1.06 (Episode 1), © 1996 id Software, Inc., its id1/pak0.pak unmodified, under
				id Software’s shareware licence. Quake is a trademark of id Software.
			</p>
			<p class="mt-1 text-white/60">
				Licences: <a class="underline hover:text-white" href="{base}/ports/quake/LICENSE-vkQuake.txt">GPL-2.0</a> ·
				<a class="underline hover:text-white" href="{base}/ports/quake/LICENSE-Quake-shareware.txt">Quake shareware licence</a>
			</p>
		</div>
	{/if}
</div>

<style>
	.poster {
		background:
			radial-gradient(55% 45% at 50% 38%, rgb(196 98 26 / 0.45), transparent 70%),
			radial-gradient(40% 35% at 22% 70%, rgb(120 40 10 / 0.35), transparent 70%),
			linear-gradient(180deg, #120a05 0%, #1d1008 50%, #0a0603 100%);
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
		background: rgb(20 10 4 / 0.6);
		color: rgb(255 255 255 / 0.9);
		backdrop-filter: blur(8px);
		transition: background 0.15s;
	}
	.chip:hover {
		background: rgb(20 10 4 / 0.85);
	}
	.chip:focus-visible {
		outline: 2px solid white;
		outline-offset: 2px;
	}
	.panel .head {
		margin: 0.7rem 0 0.25rem;
		font-size: 10px;
		letter-spacing: 0.12em;
		text-transform: uppercase;
		color: rgb(253 230 138 / 0.75);
	}
	.panel .row {
		display: flex;
		min-height: 1.75rem;
		align-items: center;
		justify-content: space-between;
		gap: 0.5rem;
	}
	.seg {
		border-radius: 0.375rem;
		background: rgb(255 255 255 / 0.08);
		padding: 0.2rem 0.45rem;
		color: rgb(255 255 255 / 0.7);
		transition: background 0.15s;
	}
	.seg:hover {
		background: rgb(255 255 255 / 0.16);
	}
	.seg.on {
		background: rgb(253 230 138 / 0.9);
		color: #2a1606;
		font-weight: 600;
	}
	.seg:focus-visible {
		outline: 2px solid white;
		outline-offset: 1px;
	}
	.controls {
		background: linear-gradient(0deg, rgb(8 4 2 / 0.45), transparent);
	}
</style>
