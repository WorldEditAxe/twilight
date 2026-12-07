<script lang="ts">
	import { base } from '#lib/base.ts';
	import { onMount } from 'svelte';
	import type { PageProps } from './$types';

	let { data }: PageProps = $props();
	const demo = $derived(data.demo);

	// Demos start in the browser only (WebGPU, workers, wasm).
	let mounted = $state(false);
	onMount(() => {
		mounted = true;
		document.documentElement.style.overflow = 'hidden';
		return () => (document.documentElement.style.overflow = '');
	});
</script>

<svelte:head>
	<title>{demo.title} · Twilight</title>
	<meta name="description" content={demo.tagline} />
</svelte:head>

<div class="stage">
	{#key demo.id}
		<div class="host" style:--demo-h="100dvh">
			{#if demo.component && mounted}
				{#await demo.component()}
					<p class="status">Loading {demo.title}…</p>
				{:then mod}
					<mod.default full={true} />
				{:catch e}
					<p class="status">The demo failed to load: {String(e)}</p>
				{/await}
			{/if}
		</div>
	{/key}
	<a href="{base}/" class="back" aria-label="All demos" title="All demos">
		&larr; Demos
	</a>
</div>

<style>
	.stage {
		position: fixed;
		inset: 0;
		background: #000;
	}
	.host {
		position: absolute;
		inset: 0;
		overflow: hidden;
	}
	/* The demo fills the window, whatever size it asks for on its own. */
	.host > :global(*) {
		width: 100% !important;
		height: 100% !important;
		max-height: none !important;
		aspect-ratio: auto !important;
		border-radius: 0 !important;
	}
	.status {
		display: grid;
		place-items: center;
		height: 100%;
		margin: 0;
		color: #aaa;
	}
	.back {
		position: fixed;
		top: 0.5rem;
		right: 0.5rem;
		z-index: 10;
		padding: 0.2rem 0.5rem;
		background: rgb(0 0 0 / 0.5);
		color: #fff;
		font-size: 0.8125rem;
		text-decoration: none;
	}
</style>
