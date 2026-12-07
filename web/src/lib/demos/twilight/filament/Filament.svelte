<!--
	Filament's stage: the canvas, a poster with the Start button (nothing is downloaded before it), loading progress, and
	the viewer's controls (model, environment, Filament's post-processing toggles, fullscreen), with the credits.

	Props: { full?: boolean }  tall on the demo's own page, 16:9 when embedded.

	The C++ side is ports/filament (Filament on its Vulkan backend, compiled to wasm); filament.ts binds it to Twilight.
	Rendering pauses while the stage is offscreen or the tab hidden; unmounting destroys the GPUDevice.
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import { LoaderCircle, Maximize, Minimize, Play, RotateCcw, Rotate3d, TriangleAlert } from '@lucide/svelte';
	import type { DemoProps } from '../../types.ts';
	import type { FilamentViewer, Manifest } from './filament.ts';

	let { full = false }: DemoProps = $props();

	type Stage = { kind: 'idle' } | { kind: 'loading' } | { kind: 'running' } | { kind: 'error'; message: string };

	let frame: HTMLDivElement;
	let canvas: HTMLCanvasElement;
	let stage = $state<Stage>({ kind: 'idle' });
	let progress = $state(0);
	let label = $state('');
	let fullscreen = $state(false);
	let manifest = $state<Manifest | null>(null);
	let model = $state('flight-helmet'); // CC0 (Damaged Helmet's original model is CC BY-NC 4.0)
	let ibl = $state('venice-sunset');
	let assetProgress = $state<number | null>(null);
	let fps = $state(0);
	let cpuMs = $state(0);
	let panel = $state(true);

	const features = $state({ shadows: true, ssao: true, bloom: true, taa: true, ssr: false, fxaa: true, skybox: true, ground: true, spin: false });
	const FEATURES: { key: keyof typeof features; label: string; title: string }[] = [
		{ key: 'shadows', label: 'Shadows', title: 'Sun shadow map (PCF) on the model and the ground' },
		{ key: 'ssao', label: 'SSAO', title: 'Screen-space ambient occlusion' },
		{ key: 'bloom', label: 'Bloom', title: 'Bloom on bright highlights' },
		{ key: 'taa', label: 'TAA', title: 'Temporal anti-aliasing' },
		{ key: 'ssr', label: 'SSR', title: 'Screen-space reflections' },
		{ key: 'fxaa', label: 'FXAA', title: 'Fast approximate anti-aliasing' },
		{ key: 'skybox', label: 'Skybox', title: 'Show the environment behind the model' },
		{ key: 'ground', label: 'Ground', title: 'The shadow-catching ground plane' },
		{ key: 'spin', label: 'Turntable', title: 'Turn the model slowly' }
	];
	const OPTION_OF: Record<keyof typeof features, number> = { shadows: 0, ssao: 1, bloom: 2, taa: 3, ssr: 4, fxaa: 5, skybox: 9, ground: 10, spin: 8 };

	let viewer: FilamentViewer | null = null;
	let raf = 0;
	let visible = true;
	let generation = 0;

	const supported = typeof navigator === 'undefined' || 'gpu' in navigator;
	const running = $derived(stage.kind === 'running');
	const currentModel = $derived(manifest?.models.find((m) => m.id === model));
	const currentIbl = $derived(manifest?.ibls.find((e) => e.id === ibl));

	/** The drawing buffer: the stage's CSS size times the pixel ratio, within about 2.2 million pixels. */
	function fit(): [number, number] {
		const w = Math.max(1, frame.clientWidth), h = Math.max(1, frame.clientHeight);
		let dpr = Math.min(window.devicePixelRatio || 1, 2);
		const budget = 2.2e6;
		if (w * h * dpr * dpr > budget) dpr = Math.sqrt(budget / (w * h));
		return [Math.round(w * dpr), Math.round(h * dpr)];
	}

	async function start() {
		if (!supported || stage.kind === 'loading' || stage.kind === 'running') return;
		const gen = ++generation;
		stop();
		stage = { kind: 'loading' };
		progress = 0;
		label = 'Loading';
		try {
			const { createFilament } = await import('./filament.ts');
			[canvas.width, canvas.height] = fit();
			const v = await createFilament(canvas, { onProgress: (f, l) => { progress = f; label = l; } });
			if (gen !== generation) return v.destroy();
			viewer = v;
			manifest = v.manifest;
			label = 'Loading the environment';
			progress = 0.85;
			await v.loadIbl(ibl, (f) => (progress = 0.85 + 0.05 * f));
			label = 'Loading the model';
			await v.loadModel(model, (f) => (progress = 0.9 + 0.1 * f));
			if (gen !== generation) return;
			stage = { kind: 'running' };
			if (import.meta.env.DEV) (window as unknown as { __filament?: unknown }).__filament = v;
			loop();
		} catch (e) {
			if (gen !== generation) return;
			console.error(e);
			stage = { kind: 'error', message: e instanceof Error ? e.message : String(e) };
		}
	}

	function stop() {
		cancelAnimationFrame(raf);
		raf = 0;
		viewer?.destroy();
		viewer = null;
	}

	let frames = 0, cpuSum = 0, since = 0;
	function loop() {
		raf = requestAnimationFrame((t) => {
			const v = viewer;
			if (!v) return;
			// A frame at a time: when the last one is still waiting for the GPU, this one is skipped.
			if (visible && !document.hidden && !v.busy()) {
				void v.frame(t / 1000).then((ms) => {
					frames++;
					cpuSum += ms;
					if (t - since > 1000) {
						fps = (frames * 1000) / (t - since);
						cpuMs = cpuSum / frames;
						frames = 0;
						cpuSum = 0;
						since = t;
					}
				}, (e) => {
					stage = { kind: 'error', message: e instanceof Error ? e.message : String(e) };
					stop();
				});
				if (assetProgress !== null) {
					const p = v.loadProgress();
					assetProgress = p >= 1 ? null : p;
				}
			}
			loop();
		});
	}

	async function pickModel(id: string) {
		if (!viewer || id === model) return;
		model = id;
		assetProgress = 0;
		try {
			await viewer.loadModel(id, (f) => (assetProgress = 0.5 * f));
			assetProgress = 0.5;
		} catch (e) {
			stage = { kind: 'error', message: e instanceof Error ? e.message : String(e) };
		}
	}

	async function pickIbl(id: string) {
		if (!viewer || id === ibl) return;
		ibl = id;
		try {
			await viewer.loadIbl(id);
		} catch (e) {
			stage = { kind: 'error', message: e instanceof Error ? e.message : String(e) };
		}
	}

	function toggle(key: keyof typeof features) {
		features[key] = !features[key];
		const value = key === 'spin' ? (features.spin ? 0.35 : 0) : features[key];
		void viewer?.set(OPTION_OF[key], value);
	}

	function toggleFullscreen() {
		if (document.fullscreenElement) void document.exitFullscreen();
		else void frame.requestFullscreen?.().catch(() => {});
	}

	// -- the orbit camera (camutils::Manipulator in the module): drag turns, right-drag or Shift pans, wheel zooms ------
	const pointers = new Map<number, { x: number; y: number }>();
	let pinch = 0;
	const local = (e: PointerEvent | WheelEvent) => {
		const r = canvas.getBoundingClientRect();
		return [((e.clientX - r.left) * canvas.width) / r.width, ((e.clientY - r.top) * canvas.height) / r.height];
	};
	function onDown(e: PointerEvent) {
		if (!viewer) return;
		canvas.setPointerCapture(e.pointerId);
		pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
		if (pointers.size === 1) {
			const [x, y] = local(e);
			viewer.pointer(0, x, y, e.button === 2 || e.shiftKey);
		} else {
			viewer.pointer(2, 0, 0);
			const [a, b] = [...pointers.values()];
			pinch = Math.hypot(a.x - b.x, a.y - b.y);
		}
	}
	function onMove(e: PointerEvent) {
		if (!viewer || !pointers.has(e.pointerId)) return;
		pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
		if (pointers.size === 1) {
			const [x, y] = local(e);
			viewer.pointer(1, x, y);
		} else if (pointers.size === 2) {
			const [a, b] = [...pointers.values()];
			const d = Math.hypot(a.x - b.x, a.y - b.y);
			viewer.scroll(canvas.width / 2, canvas.height / 2, (pinch - d) * 0.5);
			pinch = d;
		}
	}
	function onUp(e: PointerEvent) {
		if (!pointers.delete(e.pointerId)) return;
		if (pointers.size === 0) viewer?.pointer(2, 0, 0);
	}
	function onWheel(e: WheelEvent) {
		if (!viewer) return;
		e.preventDefault();
		const [x, y] = local(e);
		viewer.scroll(x, y, Math.sign(e.deltaY) * Math.min(Math.abs(e.deltaY), 120) / 12);
	}

	onMount(() => {
		const ro = new ResizeObserver(() => {
			if (!viewer) return;
			const [w, h] = fit();
			if (w === canvas.width && h === canvas.height) return;
			canvas.width = w;
			canvas.height = h;
			viewer.resize(w, h);
		});
		ro.observe(frame);
		const io = new IntersectionObserver(([e]) => (visible = e.isIntersecting));
		io.observe(frame);
		const onFullscreen = () => (fullscreen = document.fullscreenElement === frame);
		document.addEventListener('fullscreenchange', onFullscreen);
		canvas.addEventListener('wheel', onWheel, { passive: false });
		return () => {
			generation++;
			ro.disconnect();
			io.disconnect();
			document.removeEventListener('fullscreenchange', onFullscreen);
			canvas.removeEventListener('wheel', onWheel);
			if (document.fullscreenElement === frame) void document.exitFullscreen();
			stop();
		};
	});

	const chip =
		'pointer-events-auto rounded-full px-2.5 py-1 font-mono text-[10.5px] transition focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-white/70';
	const button =
		'pointer-events-auto grid size-9 place-items-center rounded-full bg-black/45 text-white/85 backdrop-blur-sm transition hover:bg-black/65 hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white/70';
</script>

<div class="flex w-full flex-col gap-2">
	<div
		bind:this={frame}
		class="relative w-full overflow-hidden bg-[#08090c] select-none {fullscreen ? 'h-full' : full ? 'h-[min(80vh,58rem)] min-h-[22rem] rounded-xl' : 'aspect-video rounded-xl'}"
	>
		<canvas
			bind:this={canvas}
			aria-label="Filament glTF viewer, rendered live with Filament's Vulkan backend through Twilight"
			onpointerdown={onDown}
			onpointermove={onMove}
			onpointerup={onUp}
			onpointercancel={onUp}
			oncontextmenu={(e) => e.preventDefault()}
			class="absolute inset-0 block h-full w-full touch-none outline-none transition-opacity duration-700 {running ? 'opacity-100' : 'opacity-0'}"
		></canvas>

		{#if !running}
			<div class="poster absolute inset-0" aria-hidden="true"><div class="orb"></div></div>
			<div class="absolute inset-0 flex flex-col items-center justify-center gap-5 p-6 text-center text-white">
				<div>
					<p class="font-mono text-[11px] tracking-[0.35em] text-white/55 uppercase">Google Filament · Vulkan · Twilight</p>
					<h3 class="mt-2 text-4xl font-semibold tracking-tight drop-shadow-lg sm:text-5xl">Filament</h3>
					<p class="mx-auto mt-3 max-w-md text-sm leading-relaxed text-white/75">
						Google's physically based renderer, its C++ and its Vulkan backend unchanged, running in the page: glTF models lit by
						HDR environments, with shadows, SSAO, bloom, TAA and screen-space reflections.
					</p>
				</div>
				{#if !supported}
					<p class="flex max-w-md items-start gap-2 rounded-lg bg-black/50 px-4 py-3 text-left text-sm text-amber-200">
						<TriangleAlert size={18} class="mt-0.5 shrink-0" />
						This browser has no WebGPU, which Twilight renders through. Try a recent Chrome or Edge.
					</p>
				{:else if stage.kind === 'loading'}
					<div class="w-72 max-w-full" role="status" aria-live="polite">
						<div class="h-1 overflow-hidden rounded-full bg-white/15">
							<div class="h-full rounded-full bg-gradient-to-r from-orange-300 to-amber-100 transition-[width] duration-300" style:width="{Math.max(4, progress * 100)}%"></div>
						</div>
						<p class="mt-2.5 flex items-center justify-center gap-2 font-mono text-[11px] text-white/65">
							<LoaderCircle size={12} class="animate-spin" />{label}
						</p>
					</div>
				{:else if stage.kind === 'error'}
					<p class="max-h-40 max-w-lg overflow-auto rounded-lg bg-black/55 px-4 py-3 text-left font-mono text-xs whitespace-pre-wrap text-rose-200">
						{stage.message.length > 700 ? `${stage.message.slice(0, 700)}…` : stage.message}
					</p>
					<button type="button" onclick={start} class="flex items-center gap-2 rounded-full border border-white/25 px-5 py-2 text-sm font-medium transition hover:bg-white/10">
						<RotateCcw size={14} /> Try again
					</button>
				{:else}
					<button
						type="button"
						onclick={start}
						class="group flex items-center gap-2.5 rounded-full bg-white/95 px-8 py-3 text-base font-semibold text-[#14110c] shadow-lg shadow-orange-950/40 transition hover:scale-[1.03] hover:bg-white focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-white"
					>
						<Play size={18} class="fill-current" /> Start
					</button>
					<p class="font-mono text-[11px] text-white/50">25 MB to start · needs WebGPU and JSPI (Chrome / Edge 137+)</p>
				{/if}
			</div>
		{:else}
			<div class="pointer-events-none absolute inset-x-0 top-0 flex items-start justify-between gap-3 p-3">
				{#if panel}
					<div class="pointer-events-auto flex max-w-[min(30rem,calc(100%-6rem))] flex-col gap-2 rounded-2xl bg-black/45 p-2.5 text-white backdrop-blur-md">
						<div class="flex flex-wrap gap-1" role="group" aria-label="Model">
							{#each manifest?.models ?? [] as m (m.id)}
								<button type="button" class="{chip} {m.id === model ? 'bg-white text-black' : 'bg-white/10 text-white/80 hover:bg-white/20'}" aria-pressed={m.id === model} onclick={() => pickModel(m.id)}>{m.name}</button>
							{/each}
						</div>
						<div class="flex flex-wrap gap-1" role="group" aria-label="Environment">
							{#each manifest?.ibls ?? [] as e (e.id)}
								<button type="button" class="{chip} {e.id === ibl ? 'bg-amber-200 text-black' : 'bg-white/10 text-white/80 hover:bg-white/20'}" aria-pressed={e.id === ibl} onclick={() => pickIbl(e.id)}>{e.name}</button>
							{/each}
						</div>
						<div class="flex flex-wrap gap-1" role="group" aria-label="Features">
							{#each FEATURES as f (f.key)}
								<button type="button" title={f.title} class="{chip} border {features[f.key] ? 'border-sky-300/70 bg-sky-300/20 text-sky-100' : 'border-white/15 text-white/55 hover:text-white/80'}" aria-pressed={features[f.key]} onclick={() => toggle(f.key)}>{f.label}</button>
							{/each}
						</div>
					</div>
				{:else}
					<span></span>
				{/if}
				<div class="flex gap-1.5">
					<button type="button" class={button} onclick={() => viewer?.set(12, 1)} title="Reset the camera" aria-label="Reset the camera"><Rotate3d size={16} /></button>
					<button type="button" class="{button} !w-auto px-3 font-mono text-[10.5px]" onclick={() => (panel = !panel)} aria-pressed={panel} title="Show or hide the controls">{panel ? 'Hide' : 'Controls'}</button>
					<button type="button" class={button} onclick={toggleFullscreen} title={fullscreen ? 'Leave fullscreen' : 'Fullscreen'} aria-label={fullscreen ? 'Leave fullscreen' : 'Fullscreen'}>
						{#if fullscreen}<Minimize size={16} />{:else}<Maximize size={16} />{/if}
					</button>
				</div>
			</div>
			{#if assetProgress !== null}
				<div class="pointer-events-none absolute inset-x-0 top-1/2 flex justify-center">
					<span class="flex items-center gap-2 rounded-full bg-black/50 px-3 py-1.5 font-mono text-[11px] text-white/80 backdrop-blur-sm">
						<LoaderCircle size={12} class="animate-spin" />Loading {currentModel?.name} · {Math.round(assetProgress * 100)}%
					</span>
				</div>
			{/if}
			<div class="pointer-events-none absolute inset-x-0 bottom-0 flex items-end justify-between gap-3 p-3 font-mono text-[10.5px] text-white/65">
				<span class="rounded-full bg-black/35 px-3 py-1.5 backdrop-blur-sm">Drag to orbit · right-drag or Shift to pan · wheel to zoom</span>
				<span class="shrink-0 rounded-full bg-black/35 px-3 py-1.5 text-right backdrop-blur-sm">
					Vulkan → WebGPU{fps ? ` · ${fps.toFixed(0)} fps · ${cpuMs.toFixed(1)} ms` : ''}
				</span>
			</div>
		{/if}
	</div>

	<p class="text-xs leading-relaxed text-white/50">
		<a class="underline decoration-white/25 hover:text-white/80" href="https://github.com/google/filament" target="_blank" rel="noreferrer">Filament</a>
		{manifest ? manifest.filament.version : '1.81.0'} © Google, Apache License 2.0.
		{#if currentModel}
			Model: <a class="underline decoration-white/25 hover:text-white/80" href={currentModel.url} target="_blank" rel="noreferrer">{currentModel.name}</a>, {currentModel.credit}, {currentModel.license}.
		{:else}
			Models from the Khronos glTF Sample Assets (CC0 1.0 and CC BY 4.0; Damaged Helmet: CC BY 4.0 / CC BY-NC 4.0).
		{/if}
		{#if currentIbl}
			Environment: <a class="underline decoration-white/25 hover:text-white/80" href={currentIbl.url} target="_blank" rel="noreferrer">{currentIbl.name}</a>, {currentIbl.credit}, {currentIbl.license}.
		{:else}
			Environments: HDRIs from Poly Haven (CC0 1.0), prefiltered with Filament's cmgen.
		{/if}
	</p>
</div>

<style>
	.poster {
		background:
			radial-gradient(70% 60% at 50% 45%, rgb(255 170 90 / 0.14), transparent 70%),
			radial-gradient(40% 30% at 80% 15%, rgb(120 170 255 / 0.12), transparent 70%),
			#08090c;
	}
	.orb {
		position: absolute;
		left: 50%;
		top: 50%;
		width: min(38%, 340px);
		aspect-ratio: 1;
		transform: translate(-50%, -50%);
		border-radius: 50%;
		background: radial-gradient(circle at 34% 28%, #fff4e0 0%, #d9a46a 12%, #6b4a33 38%, #1d1a1c 66%, #0b0b0e 80%);
		box-shadow: 0 30px 80px rgb(0 0 0 / 0.6), inset -18px -24px 60px rgb(0 0 0 / 0.55), inset 10px 12px 30px rgb(255 220 180 / 0.12);
		opacity: 0.55;
	}
</style>
