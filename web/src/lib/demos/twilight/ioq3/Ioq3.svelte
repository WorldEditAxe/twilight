<script lang="ts">
	// ioquake3 with OpenArena on the page: a start button, the loading progress, then the canvas (the engine's OpenGL 1
	// renderer through Twilight). The program (../glport/runner.ts) starts on the click, which also lets the sound
	// start; the mouse is captured when the game is clicked; the config stays in this browser (IndexedDB). UDP goes
	// through a WISP proxy (./wisp.ts) for the internet server list and games; without one, local games with bots.
	import { base } from '#lib/base.ts';
	import { onDestroy, tick } from 'svelte';
	import type { DemoProps } from '../../types';
	import { startGLPort, Unsupported, type GLPortHandle } from '../glport/runner';
	import { WispNet, type WispState } from './wisp';

	let { full = false }: DemoProps = $props();

	type Phase = 'poster' | 'loading' | 'running' | 'stopped' | 'error';
	let phase = $state<Phase>('poster');
	let stage = $state('');
	let fraction = $state(0);
	let message = $state('');
	let muted = $state(false);
	let locked = $state(false);
	let wantsLock = $state(false);
	let fps = $state(0);
	let network = $state<WispState | null>(null);

	let canvas = $state<HTMLCanvasElement | null>(null);
	let port: GLPortHandle | null = null;
	let net: WispNet | null = null;
	let gone = false;
	let statsTimer: ReturnType<typeof setInterval> | undefined;

	async function begin() {
		if (!canvas || phase === 'loading') return;
		phase = 'loading';
		fraction = 0;
		stage = 'Starting';
		net?.close();
		net = new WispNet();
		network = net.state;
		net.onState = (s) => (network = s);
		const wisp = net;
		try {
			const made = await startGLPort({
				name: 'ioq3',
				store: `${base}/ports/ioq3/store/`,
				canvas,
				root: '/ioq3',
				// OpenArena as a standalone game on ioquake3, at the canvas's size (r_mode -2: the display, which is the
				// canvas); the config in /home/ioq3/baseoa. The masters list OpenArena's internet servers.
				// OpenArena 0.8.8 servers say protocol 71 but use the netchan of Quake III's 68, without ioquake3's
				// protocol-71 checksum: as the legacy protocol, 71 makes the client talk to them that way (com_protocol,
				// ioquake3's own, must then differ: 72, which newer servers in the list use). OpenArena's menus read
				// `protocol` for the server browser's query.
				args: () => [
					'ioquake3',
					'+set', 'fs_basepath', '/ioq3',
					'+set', 'fs_homepath', '/home/ioq3',
					'+set', 'com_basegame', 'baseoa',
					'+set', 'com_protocol', '72',
					'+set', 'com_legacyprotocol', '71',
					'+set', 'protocol', '71',
					'+set', 'sv_master1', 'dpmaster.deathmask.net',
					'+set', 'sv_master2', 'master.ioquake3.org',
					'+set', 'r_mode', '-2',
					'+set', 'r_fullscreen', '0'
				],
				env: { HOME: '/home/ioq3' },
				dirs: ['/home/ioq3/baseoa', '/tmp'],
				// The settings only (not ioq3.pid, which would read as a crash on the next visit).
				persist: ['/home/ioq3/baseoa/q3config.cfg'],
				db: 'ioq3-web',
				// The engine's data and stack (36.4 MiB) and some room.
				region: 40 << 20,
				muted,
				imports: (memory) => ({ wisp: wisp.imports(memory) }),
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
				onLockChange: (l, w) => {
					locked = l;
					wantsLock = w;
				}
			});
			if (gone) return void (await made.stop());
			port = made;
			phase = 'running';
			await tick();
			canvas?.focus({ preventScroll: true });
			statsTimer = setInterval(() => (fps = port?.stats().fps ?? 0), 500);
			if (import.meta.env.DEV) (window as unknown as { ioq3?: GLPortHandle }).ioq3 = made;
		} catch (e) {
			fail(e instanceof Error ? e : new Error(String(e)));
		}
	}

	function fail(error: Error) {
		console.error(error);
		message = error instanceof Unsupported ? `ioquake3 cannot run in this browser: ${error.message} It needs WebGPU and JSPI (Chrome or Edge 137 or later).` : `ioquake3 stopped: ${error.message}`;
		phase = 'error';
		net?.close();
		net = null;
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
		net?.close();
		net = null;
	});
</script>

<div class="ioq3" class:full>
	<canvas bind:this={canvas} tabindex="0" class:off={phase !== 'running'} aria-label="ioquake3: click to play; the mouse turns once captured"></canvas>

	{#if phase !== 'running'}
		<div class="front">
			{#if phase === 'loading'}
				<p>{stage}</p>
				<progress max="1" value={fraction}></progress>
			{:else}
				<h3>ioquake3 with OpenArena</h3>
				<p>Quake III Arena's engine (ioquake3, its OpenGL 1 renderer) compiled from C to WebAssembly, drawing with OpenGL on WebGPU through Twilight, with OpenArena 0.8.8 and six of its maps. Play against bots, or on internet servers through a WISP proxy.</p>
				{#if phase === 'error'}<p class="error">{message}</p>{/if}
				<button type="button" onclick={begin}>{phase === 'poster' ? 'Play' : phase === 'stopped' ? 'Play again' : 'Try again'}</button>
				<p class="small">210 MB download, kept by the browser · sound · keyboard and mouse · the console is the key under Esc</p>
			{/if}
			<p class="small">
				<a href="https://github.com/ioquake/ioq3/tree/52088b9eae247d8e321c8dc1fb49a879652854f9">ioquake3</a>
				(<a href="{base}/ports/ioq3/LICENSE-ioquake3.txt">GPL-2.0</a>) with the build and patches in
				<a href="https://github.com/WorldEditAxe/twilight/tree/main/web/ports/ioq3">ports/ioq3</a> ·
				<a href="https://openarena.ws/">OpenArena</a> 0.8.8 (<a href="{base}/ports/ioq3/LICENSE-OpenArena.txt">GPL-2.0</a>,
				<a href="{base}/ports/ioq3/README-OpenArena.txt">readme</a>, <a href="{base}/ports/ioq3/CREDITS-OpenArena.txt">credits</a>)
			</p>
		</div>
	{:else}
		<div class="bar">
			{#if wantsLock && !locked}<span>Click the game to capture the mouse</span>{/if}
			{#if network}<span>{network.kind === 'connected' ? `Network: WISP, ${network.server.region}` : network.kind === 'connecting' ? 'Network: connecting' : 'Network: off (local games only)'}</span>{/if}
			<span>{fps.toFixed(0)} fps</span>
			<button type="button" onclick={toggleMute}>{muted ? 'Sound on' : 'Mute'}</button>
		</div>
	{/if}
</div>

<style>
	.ioq3 {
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
