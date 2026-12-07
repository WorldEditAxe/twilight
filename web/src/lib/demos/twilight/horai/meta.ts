import { type Demo, type DemoSource, type SourceLang } from '../../types.ts';

const lang = (name: string): SourceLang => (name.endsWith('.ts') ? 'ts' : name.endsWith('.svelte') ? 'svelte' : 'glsl');

/** Hōrai: the flagship OpenGL 4.6 showcase (see index.ts for the map of its files). */
export const horaiDemo: Demo = {
	id: 'horai',
	project: 'twilight',
	title: 'Hōrai',
	tagline: 'A floating island garden in orbit around a ringed planet: OpenGL 4.6 in TypeScript, with a synthesized soundscape.',
	description:
		'An island of rock and moss drifts between a gas giant and its asteroid belt, holding its own bubble of air: a lake with koi and lily pads, a house with a tiled roof and glowing shoji, a vermilion torii standing in the water, and an ancient cherry tree shedding petals over all of it. Everything is made in code at start-up, meshes, textures and sound alike, and drawn with OpenGL 4.6 core through Twilight on WebGPU: shadow mapping, a planar reflection and refraction for the lake, caustics and god rays under water, physically based lighting from the sun and from planetshine, the dome’s haze with light shafts, HDR with bloom, lens flare and the ACES curve. A cinematic camera shows you around; click to walk the island, wade into the lake and swim. The island orbits: the light changes, the sun sets behind the planet, lanterns come on.',
	tags: ['OpenGL 4.6', 'TypeScript', 'GLSL 4.60', 'WebAudio', 'First person'],
	weight: '15 MB',
	requires: 'WebGPU: Chrome/Edge or a WebGPU browser. A discrete or recent integrated GPU is recommended.',
	component: () => import('./Horai.svelte'),
	sources: async (): Promise<DemoSource[]> => {
		const files = import.meta.glob(['./*.ts', './Horai.svelte', './shaders/*'], { query: '?raw', import: 'default' }) as Record<string, () => Promise<string>>;
		const order = ['index.ts', 'renderer.ts', 'world.ts', 'camera.ts', 'audio.ts', 'mesh.ts', 'architecture.ts', 'tree.ts', 'scatter.ts', 'life.ts', 'Horai.svelte'];
		const names = Object.keys(files).map((k) => k.slice(2)).filter((n) => n !== 'meta.ts');
		const rank = (n: string) => (order.indexOf(n) < 0 ? order.length + (n.endsWith('.glsl') ? 0 : 1) : order.indexOf(n));
		names.sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
		return Promise.all(names.map(async (name) => ({ name, lang: lang(name), code: await files[`./${name}`]() })));
	}
};
