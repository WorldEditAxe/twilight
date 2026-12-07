import type { Demo, DemoSource, SourceLang } from '../../types';

const lang = (file: string): SourceLang =>
	file.endsWith('.ts') ? 'ts' : file.endsWith('.svelte') ? 'svelte' : file.endsWith('.sh') ? 'sh' : /\.(c|h|cpp)$/.test(file) ? 'c' : 'text';

export const glmark2Demo: Demo = {
	id: 'glmark2',
	project: 'twilight',
	title: 'glmark2',
	tagline: 'The glmark2 OpenGL ES 2.0 benchmark, compiled from C++ to WebAssembly, running its scenes on Twilight and printing its score.',
	description:
		'glmark2, the OpenGL (ES) 2.0 benchmark, built for the browser: its C++ compiled to wasm32 with wasi-sdk and linked ' +
		'into Twilight’s memory, every GL ES call going straight into Twilight, which translates it to WebGPU inside the page. ' +
		'A small native state and GL state replace its X11/EGL ones: the window is the canvas, the swap shows the frame and ' +
		'returns at the next animation frame (JSPI). It runs glmark2’s default benchmark, 33 scenes from build and texture ' +
		'to jellyfish, terrain, shadow and refract, with its own shaders, models and textures, and prints each scene’s frame ' +
		'rate and the glmark2 score. Frame rates are bounded by the display’s refresh rate.',
	tags: ['OpenGL ES 2.0', 'glmark2', 'C++', 'WebAssembly', 'JSPI'],
	weight: '11 MB',
	requires: 'WebGPU and JSPI (Chrome or Edge 137 or later)',
	component: () => import('./Glmark2.svelte'),
	sources: async (): Promise<DemoSource[]> => {
		// The port: the page's side, the native and GL state, the patch to upstream and the build. Not glmark2 itself
		// (the commit in ports/glmark2/README.md); the runner is ../glport/runner.ts.
		const page = import.meta.glob<string>(['./Glmark2.svelte'], { query: '?raw', import: 'default' });
		const port = import.meta.glob<string>(
			['/ports/glmark2/README.md', '/ports/glmark2/build.sh', '/ports/glmark2/web/*', '/ports/glmark2/patches/*.patch'],
			{ query: '?raw', import: 'default' }
		);
		const order = ['./Glmark2.svelte', '/ports/glmark2/README.md', '/ports/glmark2/web/', '/ports/glmark2/patches/', '/ports/glmark2/build.sh'];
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
