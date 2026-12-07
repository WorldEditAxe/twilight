import { type Demo, type DemoSource, type SourceLang } from '../../types';

const lang = (name: string): SourceLang => (name.endsWith('.ts') ? 'ts' : name.endsWith('.svelte') ? 'svelte' : 'glsl');

/** Autumn River: the OpenGL ES 3.2 showcase (index.ts maps its files). */
export const autumnRiverDemo: Demo = {
	id: 'autumn-river',
	project: 'twilight',
	title: 'Autumn River',
	tagline: 'A forest valley at golden hour, with a clear river running through it: OpenGL ES 3.2 in TypeScript, and the sound of the water.',
	description:
		'A river runs over stones through a valley of maples, birches and oaks at the height of autumn, an hour before sunset. ' +
		'It is drawn with OpenGL ES 3.2, written in TypeScript directly against the GL API, and run by Twilight, which translates GL to WebGPU inside the page. ' +
		'Nothing is downloaded but the code: the trees are grown branch by branch at start-up, the bark, stone, moss and the leaves themselves are painted by shaders, ' +
		'and the soundscape (the river, the falls, wind in the leaves, birds) is synthesized with WebAudio and mixed by where you stand. ' +
		'A deferred renderer lights it: GGX shading with image-based light from the sky, three cascades of soft shadows, ambient occlusion, light through leaves, ' +
		'light shafts and mist marched through the shadow maps; the water refracts its bed, reflects the trees, carries foam and floating leaves and throws caustics on the stones; ' +
		'temporal anti-aliasing, bloom and a filmic curve finish the frame. ' +
		'A slow film shows the valley; press F to walk through it on foot, and again to fly.',
	tags: ['OpenGL ES 3.2', 'GLSL ES 3.20', 'TypeScript', 'WebAudio'],
	weight: '15 MB',
	requires: 'WebGPU',
	component: () => import('./AutumnRiver.svelte'),
	sources: async (): Promise<DemoSource[]> => {
		// Every file of the demo, in reading order: the main, the renderer, the scene, the helpers, then the shaders.
		const files = import.meta.glob<string>(['./*.ts', './AutumnRiver.svelte', './shaders/*'], { query: '?raw', import: 'default' });
		const order = ['index.ts', 'renderer.ts', 'world.ts', 'terrain.ts', 'trees.ts', 'props.ts', 'scatter.ts', 'water.ts', 'life.ts', 'textures.ts', 'ibl.ts', 'camera.ts', 'input.ts', 'audio.ts', 'gl.ts', 'mesh.ts', 'math.ts', 'meta.ts', 'AutumnRiver.svelte', 'shaders/index.ts'];
		const names = Object.keys(files).map((path) => path.slice(2));
		const rank = (name: string): number => (order.indexOf(name) < 0 ? order.length : order.indexOf(name));
		names.sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
		return Promise.all(names.map(async (name) => ({ name, lang: lang(name), code: await files[`./${name}`]() })));
	}
};
