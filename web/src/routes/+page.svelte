<script lang="ts">
	import { base } from '#lib/base.ts';
	import { ports, showcases, type Demo } from '#lib/demos/index.ts';
	import { apiLabel } from '#lib/demos/facets.ts';
	import { thumbsFor } from '#lib/demos/thumbnails.ts';
</script>

<svelte:head>
	<title>Twilight demos</title>
</svelte:head>

{#snippet list(items: Demo[])}
	<ul>
		{#each items as demo (demo.id)}
			{@const thumb = thumbsFor(demo.id)}
			<li>
				<a href="{base}/demos/{demo.id}/">
					{#if thumb}<img src={thumb.small} alt="" width="240" height="135" loading="lazy" />{/if}
					<b>{demo.title}</b>
				</a>
				<small>({apiLabel(demo)}{demo.weight ? `, ${demo.weight}` : ''})</small>
				<br />{demo.tagline}
			</li>
		{/each}
	</ul>
{/snippet}

<div class="page">
	<h1>Twilight demos</h1>
	<p>OpenGL, OpenGL ES and Vulkan running on WebGPU through Twilight. You need a browser with WebGPU.</p>

	<h2>Demos</h2>
	<p>Existing games and tools, compiled to WebAssembly and running on Twilight.</p>
	{@render list(ports)}

	<h2>Showcases</h2>
	<p>Scenes written for Twilight, one per graphics API.</p>
	{@render list(showcases)}

	<p><a href="https://github.com/WorldEditAxe/twilight">Source on GitHub</a></p>
</div>

<style>
	.page {
		max-width: 50rem;
		margin: 2rem auto;
		padding: 0 1rem;
		line-height: 1.5;
	}
	h2 {
		font-size: 1.25rem;
		font-weight: bold;
		margin: 2rem 0 0;
	}
	h1 {
		font-size: 1.6rem;
		font-weight: bold;
		margin: 0 0 0.5rem;
	}
	p {
		margin: 0.5rem 0 1rem;
	}
	ul {
		list-style: none;
		padding: 0;
	}
	li {
		margin: 0 0 1.5rem;
		overflow: hidden;
	}
	img {
		float: left;
		margin: 0 1rem 0 0;
		border: 1px solid #8884;
	}
	a {
		color: LinkText;
		text-decoration: underline;
	}
</style>
