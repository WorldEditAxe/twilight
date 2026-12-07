import type { Demo, DemoSource, SourceLang } from '../../types';

const lang = (file: string): SourceLang => (file.endsWith('.ts') ? 'ts' : file.endsWith('.svelte') ? 'svelte' : 'glsl');

export const coralReefDemo: Demo = {
	id: 'coral-reef',
	project: 'twilight',
	title: 'Coral Reef',
	tagline: 'A sunlit reef rendered with Vulkan, written in TypeScript: caustics, light shafts, schools of fish, and the sound of the sea.',
	description:
		'A dive through a reef and the kelp forests that stand in it from the seabed to the surface, past a wooden wreck, a drowned ' +
		'temple and a pier, drawn in real time by a Vulkan 1.3 renderer written in TypeScript and run through Twilight, which translates ' +
		'Vulkan to WebGPU inside the page. Nothing is downloaded but the code: the seabed and its pinnacles, some twenty kinds of coral, ' +
		'sponge, anemone, clam and feather star, the kelp, the ruins, the fish, the jellyfish and rays, and every texture (a brain coral’s ' +
		'labyrinth is grown by reaction-diffusion) are made at start-up, and the soundscape (snapping shrimp, bubbles, a distant whale) ' +
		'is synthesized with WebAudio. A compute shader swims and culls twenty-eight hundred fish; caustics are drawn the way light makes ' +
		'them, by refracting a grid of rays through the waves; the water absorbs red with depth and distance; the surface overhead shows ' +
		'the sky through Snell’s window and mirrors the reef outside it. Physically based shading, volumetric light with moving kelp ' +
		'shadows, temporal anti-aliasing and upscaling, bloom, depth of field, a filmic curve. Drag to look around, or press F to swim free.',
	tags: ['Vulkan 1.3', 'TypeScript', 'Compute shaders', 'GLSL → SPIR-V in the page', 'WebAudio', 'Procedural'],
	weight: '16 MB',
	requires: 'WebGPU (Chrome, Edge, Safari 26, Firefox 141+ on Windows)',
	component: () => import('./CoralReef.svelte'),
	sources: async (): Promise<DemoSource[]> => {
		// Everything the demo is made of, in reading order: the renderer, the Vulkan layer, the scene, the shaders.
		const files = import.meta.glob<string>(
			['./*.ts', './CoralReef.svelte', './vk/*.ts', './scene/*.ts', './shaders/*', '!./meta.ts'],
			{ query: '?raw', import: 'default' }
		);
		const order = ['./reef.ts', './CoralReef.svelte', './audio.ts', './math.ts', './vk/', './scene/', './shaders/'];
		const rank = (path: string): number => {
			const i = order.findIndex((o) => path.startsWith(o));
			return i < 0 ? order.length : i;
		};
		const paths = Object.keys(files).sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
		return Promise.all(paths.map(async (path) => ({ name: path.slice(2), lang: lang(path), code: await files[path]() })));
	}
};
