<script lang="ts">
	// vkmark on the page: a start button, then the canvas with vkmark's log over it (the last lines), and the score when
	// the run ends. The program runs on the shared port runner with its Vulkan option (../glport/runner.ts, vulkan.ts);
	// Escape ends the run early.
	import { base } from '#lib/base.ts';
	import { onDestroy, tick } from 'svelte';
	import type { DemoProps } from '../../types';
	import { startGLPort, Unsupported, type GLPortHandle } from '../glport/runner';

	let { full = false }: DemoProps = $props();

	type Phase = 'idle' | 'loading' | 'running' | 'done' | 'error' | 'unsupported';
	let phase = $state<Phase>('idle');
	let stage = $state('');
	let message = $state('');
	let lines = $state<string[]>([]);
	let score = $state<string | null>(null);
	let scenes = $state(0);

	let canvas = $state<HTMLCanvasElement | null>(null);
	let port: GLPortHandle | null = null;
	let gone = false;

	function log(line: string) {
		// vkmark prints a scene's name, flushes, runs it, then its result as a continuation of that line.
		const last = lines.length - 1;
		if (last >= 0 && lines[last].endsWith(':') && /^\s/.test(line)) lines[last] += line;
		else lines.push(line);
		const s = /vkmark Score:\s*(\d+)/.exec(line);
		if (s) score = s[1];
		if (/^\s*FPS: /.test(line)) scenes++;
	}

	async function begin() {
		if (!canvas || phase === 'loading' || phase === 'running') return;
		phase = 'loading';
		stage = 'Starting';
		lines = [];
		score = null;
		scenes = 0;
		try {
			const made = await startGLPort({
				name: 'vkmark',
				store: `${base}/ports/vkmark/store/`,
				canvas,
				root: '/vkmark',
				vulkan: true,
				// vkmark's standard window is 800x600: the canvas is 4:3 and at most that many pixels.
				maxPixels: 800 * 600,
				args: () => ['vkmark'],
				muted: true,
				onProgress: (s) => (stage = s),
				onLog: (_stream, line) => log(line),
				onExit: (error) => {
					port = null;
					if (error) fail(error);
					else phase = 'done';
				}
			});
			if (gone) return void (await made.stop());
			port = made;
			phase = 'running';
			await tick();
			canvas?.focus({ preventScroll: true });
			if (import.meta.env.DEV) (window as unknown as { vkmark?: GLPortHandle }).vkmark = made;
		} catch (e) {
			fail(e instanceof Error ? e : new Error(String(e)));
		}
	}

	function fail(error: Error) {
		console.error(error);
		message = error.message;
		phase = error instanceof Unsupported ? 'unsupported' : 'error';
	}

	onDestroy(() => {
		gone = true;
		void port?.stop();
		port = null;
	});
</script>

<div class="vkmark {full ? 'full' : ''}">
	<div class="box">
		<canvas bind:this={canvas} tabindex="0" aria-label="vkmark: Escape ends the run"></canvas>
		{#if phase === 'idle'}
			<div class="cover">
				<button type="button" onclick={begin}>Run vkmark</button>
				<p>The default benchmark: 13 scenes, 10 seconds each (about 2½ minutes). Escape ends it early.</p>
			</div>
		{:else if phase === 'loading'}
			<div class="cover"><p>{stage}</p></div>
		{:else if phase === 'error' || phase === 'unsupported'}
			<div class="cover">
				<p>{phase === 'unsupported' ? 'This browser cannot run it: ' : 'vkmark stopped: '}{message}</p>
				{#if phase === 'error'}<button type="button" onclick={begin}>Run again</button>{/if}
			</div>
		{/if}
		{#if phase === 'running' || phase === 'done'}
			<pre class="log" aria-live="off">{lines.slice(-8).join('\n')}</pre>
		{/if}
		{#if phase === 'done'}
			<div class="cover">
				{#if score !== null}
					<p class="score">vkmark Score: {score}</p>
					<p>{scenes} scenes run</p>
				{:else}
					<p>The run ended before the score.</p>
				{/if}
				<button type="button" onclick={begin}>Run again</button>
			</div>
		{/if}
	</div>
	{#if lines.length}
		<details>
			<summary>Full log ({lines.length} lines)</summary>
			<pre>{lines.join('\n')}</pre>
		</details>
	{/if}
	<p class="note">
		Frame rates are bounded by the display's refresh rate: a page presents once per animation frame.
		vkmark is LGPL-2.1 (<a href="{base}/ports/vkmark/LICENSE-vkmark.txt">licence</a>), with Assimp (<a href="{base}/ports/vkmark/LICENSE-assimp.txt">licence</a>) and glm (<a href="{base}/ports/vkmark/LICENSE-glm.txt">licence</a>).
	</p>
</div>

<style>
	.box {
		position: relative;
		width: 100%;
		max-width: 800px;
		aspect-ratio: 4 / 3;
		background: #000;
		color: #ddd;
	}
	canvas {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
		outline: none;
	}
	.cover {
		position: absolute;
		inset: 0;
		display: flex;
		flex-direction: column;
		align-items: center;
		justify-content: center;
		gap: 0.5rem;
		padding: 1rem;
		text-align: center;
		background: rgba(0, 0, 0, 0.6);
	}
	.cover button {
		padding: 0.3rem 0.9rem;
		border: 1px solid #888;
		background: #222;
		color: #eee;
	}
	.score {
		font-size: 1.6rem;
	}
	.log {
		position: absolute;
		left: 0;
		bottom: 0;
		max-width: 100%;
		margin: 0;
		padding: 0.3rem 0.5rem;
		font-size: 11px;
		line-height: 1.3;
		white-space: pre-wrap;
		background: rgba(0, 0, 0, 0.55);
		pointer-events: none;
	}
	details pre {
		max-height: 24rem;
		overflow: auto;
		font-size: 12px;
	}
	.note {
		font-size: 0.85rem;
		opacity: 0.8;
	}
</style>
