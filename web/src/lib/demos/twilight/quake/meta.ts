import type { Demo, DemoSource, SourceLang } from '../../types';

const lang = (file: string): SourceLang =>
	file.endsWith('.ts') ? 'ts' : file.endsWith('.svelte') ? 'svelte' : file.endsWith('.sh') ? 'sh' : /\.(c|h)$/.test(file) ? 'c' : 'text';

export const quakeDemo: Demo = {
	id: 'quake',
	project: 'twilight',
	title: 'vkQuake',
	tagline: 'The vkQuake engine, compiled from C to WebAssembly, rendering with Vulkan on WebGPU through Twilight, with the Quake shareware (Episode 1).',
	description:
		'vkQuake, the actively maintained Vulkan port of Quake, built for the browser: its C engine compiled to wasm32 with ' +
		'wasi-sdk and linked into Twilight’s memory, so that every vk* call it makes is a direct call into Twilight, which ' +
		'translates Vulkan to WebGPU inside the page. The swapchain presents into the canvas through VK_TWILIGHT_canvas_surface. ' +
		'A small web platform layer replaces SDL: keyboard, mouse with pointer lock and wheel, sound from the engine’s mixer ' +
		'through an AudioWorklet, a frame loop that yields to the browser at each animation frame (JSPI), the task system on one ' +
		'thread, and files in memory, with config and saves kept in IndexedDB. Upstream’s engine is used unchanged except ' +
		'for two small patches to run in a page, plus two that add rendering options: a one-pass post effect (sharpening, bloom, ' +
		'colour grade, vignette) in vkQuake’s own screen-effects shader, and a switch for the maps’ coloured light. A Graphics ' +
		'panel sets them with vkQuake’s own options (texture filtering, MSAA, render scale, the 8-bit palette, particles, ' +
		'interpolation, field of view) in four presets, from Retro to Cinematic, Classic being the original look. ' +
		'The game data is id Software’s Quake shareware, v1.06, as released in 1996: Episode 1, Dimension of the Doomed ' +
		'(the start map and its eight levels), and the three recorded demos (demo1 to demo3), which play in attract mode ' +
		'behind the menu.',
	tags: ['Vulkan', 'vkQuake', 'Quake shareware', 'C', 'WebAssembly', 'JSPI'],
	weight: '11 MB',
	requires: 'WebGPU and JSPI (Chrome or Edge 137 or later), a keyboard and a mouse',
	component: () => import('./Quake.svelte'),
	sources: async (): Promise<DemoSource[]> => {
		// The port: the page's side, then the C platform layer, the patches to upstream and the build. Not the engine itself
		// (vkQuake at the commit in ports/quake/README.md).
		const page = import.meta.glob<string>(['./*.ts', './Quake.svelte', '!./meta.ts'], { query: '?raw', import: 'default' });
		const port = import.meta.glob<string>(
			['/ports/quake/README.md', '/ports/quake/build.sh', '/ports/quake/web/*.c', '/ports/quake/web/*.h', '/ports/quake/web/include/**/*.h', '/ports/quake/patches/*.patch', '/ports/quake/tools/*'],
			{ query: '?raw', import: 'default' }
		);
		const order = ['./quake.ts', './Quake.svelte', './graphics.ts', './wasi.ts', './input.ts', './audio.ts', '/ports/quake/README.md', '/ports/quake/web/main_web.c', '/ports/quake/web/', '/ports/quake/patches/', '/ports/quake/build.sh', '/ports/quake/'];
		const rank = (path: string): number => {
			const i = order.findIndex((o) => path.startsWith(o));
			return i < 0 ? order.length : i;
		};
		const files = { ...page, ...port };
		const paths = Object.keys(files).sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
		return Promise.all(
			paths.map(async (path) => ({ name: path.startsWith('./') ? path.slice(2) : path.slice(1), lang: lang(path), code: await files[path]() }))
		);
	}
};
