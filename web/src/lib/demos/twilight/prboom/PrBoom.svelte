<script lang="ts">
	// PrBoom+ on the page: a start button, the loading progress, then the canvas (the game's GL renderer through
	// Twilight). The program (../glport/runner.ts) starts on the click, which also lets the sound start; the mouse is
	// captured when the game is clicked; config and saves stay in this browser (IndexedDB).
	import { base } from '#lib/base.ts';
	import { onDestroy, tick } from 'svelte';
	import type { DemoProps } from '../../types';
	import { startGLPort, Unsupported, type GLPortHandle } from '../glport/runner';

	let { full = false }: DemoProps = $props();

	type Phase = 'poster' | 'loading' | 'running' | 'stopped' | 'error';
	let phase = $state<Phase>('poster');
	let stage = $state('');
	let fraction = $state(0);
	let message = $state('');
	let muted = $state(false);
	let locked = $state(false);
	let fps = $state(0);

	let canvas = $state<HTMLCanvasElement | null>(null);
	let port: GLPortHandle | null = null;
	let gone = false;
	let statsTimer: ReturnType<typeof setInterval> | undefined;

	async function begin() {
		if (!canvas || phase === 'loading') return;
		phase = 'loading';
		fraction = 0;
		stage = 'Starting';
		try {
			const made = await startGLPort({
				name: 'prboom',
				store: `${base}/ports/prboom/store/`,
				canvas,
				root: '/doom',
				// The GL renderer at the canvas's size, in a window (the canvas); config and saves in ~/.prboom-plus.
				args: (w, h) => ['prboom-plus', '-iwad', 'doom1.wad', '-vidmode', 'gl', '-geom', `${w}x${h}w`],
				env: { HOME: '/home/doom', DOOMWADDIR: '/doom' },
				dirs: ['/home/doom/.prboom-plus', '/tmp'],
				persist: ['/home/doom/'],
				db: 'prboom-web',
				muted,
				onProgress: (s, f) => {
					stage = s;
					fraction = f;
				},
				onExit: (error) => {
					port = null;
					clearInterval(statsTimer);
					if (document.pointerLockElement) document.exitPointerLock();
					if (error) fail(error);
					else phase = 'stopped';
				},
				// The title screen and the menus take no pointer: the first click on the game captures the mouse.
				lockOnClick: true,
				onLockChange: (l) => {
					locked = l;
				}
			});
			if (gone) return void (await made.stop());
			port = made;
			phase = 'running';
			await tick();
			canvas?.focus({ preventScroll: true });
			statsTimer = setInterval(() => (fps = port?.stats().fps ?? 0), 500);
			if (import.meta.env.DEV || location.search.includes('prboom-debug')) (window as unknown as { prboom?: GLPortHandle }).prboom = made; // for the checks
		} catch (e) {
			fail(e instanceof Error ? e : new Error(String(e)));
		}
	}

	function fail(error: Error) {
		console.error(error);
		message = error instanceof Unsupported ? `PrBoom+ cannot run in this browser: ${error.message} It needs WebGPU and JSPI (Chrome or Edge 137 or later).` : `PrBoom+ stopped: ${error.message}`;
		phase = 'error';
	}

	function toggleMute() {
		muted = !muted;
		port?.setMuted(muted);
		canvas?.focus({ preventScroll: true });
	}

	onDestroy(() => {
		gone = true;
		clearInterval(statsTimer);
		void port?.stop();
		port = null;
	});
</script>

<div class="prboom" class:full>
	<canvas bind:this={canvas} tabindex="0" class:off={phase !== 'running'} aria-label="PrBoom+: click to play; the mouse turns once captured"></canvas>

	{#if phase !== 'running'}
		<div class="front">
			{#if phase === 'loading'}
				<p>{stage}</p>
				<progress max="1" value={fraction}></progress>
			{:else}
				<h3>DOOM (shareware v1.9) on PrBoom+</h3>
				<p>Doom's engine (PrBoom+ 2.6.66, its OpenGL renderer) compiled from C to WebAssembly, drawing with OpenGL on WebGPU through Twilight. Episode 1 of the DOOM shareware: Knee-Deep in the Dead.</p>
				{#if phase === 'error'}<p class="error">{message}</p>{/if}
				<button type="button" onclick={begin}>{phase === 'poster' ? 'Play' : phase === 'stopped' ? 'Play again' : 'Try again'}</button>
				<p class="small">4 MB download, kept by the browser · sound · keyboard and mouse</p>
			{/if}
			<p class="small">
				<a href="https://github.com/coelckers/prboom-plus/tree/969515162c5aebea4ad7a125ee178dcad3d576ad">PrBoom+</a>
				(<a href="{base}/ports/prboom/LICENSE-PrBoom-Plus.txt">GPL-2.0</a>) with the build and patches in
				<a href="https://github.com/WorldEditAxe/twilight/tree/main/web/ports/prboom">ports/prboom</a> ·
				DOOM shareware v1.9 © id Software (<a href="{base}/ports/prboom/LICENSE-DOOM-shareware.txt">licence</a>, freely
				distributable) · Mesa GLU (<a href="{base}/ports/prboom/LICENSE-GLU.txt">SGI B 2.0</a>)
			</p>
		</div>
	{:else}
		<div class="bar">
			{#if !locked}<span>Click the game to capture the mouse · Esc lets it go</span>{/if}
			<span>{fps.toFixed(0)} fps</span>
			<button type="button" onclick={toggleMute}>{muted ? 'Sound on' : 'Mute'}</button>
		</div>
	{/if}
</div>

<style>
	.prboom {
		position: relative;
		width: 100%;
		aspect-ratio: 16 / 10;
		background: #000;
		color: #ddd;
		font: 14px/1.4 system-ui, sans-serif;
	}
	canvas {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
		outline: none;
	}
	canvas.off {
		visibility: hidden;
	}
	.front {
		position: absolute;
		inset: 0;
		display: flex;
		flex-direction: column;
		align-items: center;
		justify-content: center;
		gap: 0.6rem;
		padding: 1.5rem;
		text-align: center;
	}
	.front p {
		max-width: 34rem;
		margin: 0;
	}
	h3 {
		margin: 0;
		font-size: 1.4rem;
	}
	button {
		padding: 0.3rem 1rem;
		font: inherit;
	}
	.small {
		font-size: 12px;
		color: #999;
	}
	.error {
		color: #f99;
		white-space: pre-wrap;
	}
	a {
		color: inherit;
	}
	progress {
		width: 16rem;
	}
	.bar {
		position: absolute;
		right: 0.5rem;
		bottom: 0.5rem;
		display: flex;
		gap: 0.5rem;
		align-items: center;
		font-size: 12px;
	}
	.bar span {
		background: rgb(0 0 0 / 0.6);
		padding: 0.1rem 0.4rem;
	}
	.bar button {
		padding: 0.1rem 0.5rem;
		font-size: 12px;
	}
</style>
