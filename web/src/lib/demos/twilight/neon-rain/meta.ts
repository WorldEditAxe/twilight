import type { Demo, DemoSource, SourceLang } from '../../types';

const lang = (file: string): SourceLang => (file.endsWith('.ts') ? 'ts' : file.endsWith('.svelte') ? 'svelte' : 'glsl');

export const neonRainDemo: Demo = {
	id: 'neon-rain',
	project: 'twilight',
	title: 'Neon Rain',
	tagline: 'A rain-soaked Tokyo back street of the near future, rendered with Vulkan written in TypeScript: hundreds of neon lights, wet reflections, fog, and the sound of the rain.',
	description:
		'A walk down an alley of a Tokyo that has grown upward: light boxes and neon in katakana and kanji stacked up the facades, holograms, ' +
		'vending machines, lanterns, cables, and a train crossing overhead. It is drawn in real time by a deferred Vulkan 1.3 renderer written ' +
		'in TypeScript directly against the C API, and run through Twilight, which translates Vulkan to WebGPU inside the page (with or without ' +
		'JSPI). Nothing is downloaded but the code: the street is generated, every sign is painted on a canvas with the system’s Japanese fonts, ' +
		'and the soundscape (rain on asphalt and on tin, drips, a neon transformer, a bar’s music through the wall, the train with its doppler) ' +
		'is synthesized with WebAudio. Hundreds of lights are sorted into a grid of cells (clustered shading) and summed into a light volume ' +
		'that the fog is marched through; the wet ground mirrors the street with a planar reflection bent by ripples, glass and tile trace ' +
		'screen-space reflections. HDR with temporal anti-aliasing, bloom, an anamorphic flare, a filmic curve and grain. Nothing behind a ' +
		'window is a picture: every building can be walked through. Each has a shop on the ground floor (a convenience store, a ramen bar, an ' +
		'arcade, bars, pachinko parlours, coin laundries, pharmacies, karaoke, bookshops, florists, coffee shops: their doors slide open as you ' +
		'come near), a stairwell beside it, and on every floor above a furnished flat, an office, a cram school or a mahjong parlour; the rooms ' +
		'are drawn only when they can be seen. The day turns: night, the blue hour, a wet grey day, dusk. On foot the street is physical: ' +
		'jump, climb the stairs, kick the litter, knock a bicycle over. Press F to walk, again to fly.',
	tags: ['Vulkan 1.3', 'TypeScript', 'WebAudio', 'Cyberpunk'],
	weight: '17 MB',
	requires: 'WebGPU',
	component: () => import('./NeonRain.svelte'),
	sources: async (): Promise<DemoSource[]> => {
		// Everything the demo is made of, in reading order: the renderer, the Vulkan layer, the scene, the shaders.
		const files = import.meta.glob<string>(['./*.ts', './NeonRain.svelte', './vk/*.ts', './scene/*.ts', './shaders/*', '!./meta.ts'], { query: '?raw', import: 'default' });
		const order = ['./neon.ts', './vk/', './NeonRain.svelte', './audio.ts', './scene/', './shaders/'];
		const rank = (path: string): number => {
			const i = order.findIndex((o) => path.startsWith(o));
			return i < 0 ? order.length : i;
		};
		const paths = Object.keys(files).sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
		return Promise.all(paths.map(async (path) => ({ name: path.slice(2), lang: lang(path), code: await files[path]() })));
	}
};
