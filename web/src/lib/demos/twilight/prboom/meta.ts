import type { Demo, DemoSource, SourceLang } from '../../types';

const lang = (file: string): SourceLang =>
	file.endsWith('.ts') ? 'ts' : file.endsWith('.svelte') ? 'svelte' : file.endsWith('.sh') ? 'sh' : /\.(c|h)$/.test(file) ? 'c' : 'text';

export const prboomDemo: Demo = {
	id: 'prboom',
	project: 'twilight',
	title: 'DOOM (shareware v1.9) on PrBoom+',
	tagline: 'Doom on the PrBoom+ engine, compiled from C to WebAssembly, drawing with its OpenGL renderer on WebGPU through Twilight: the DOOM shareware episode, Knee-Deep in the Dead.',
	description:
		'PrBoom+ 2.6.66, the long-lived Doom source port, built for the browser with its OpenGL renderer: the C engine, ' +
		'Mesa’s GLU and SDL2 compiled to wasm32 with wasi-sdk and linked into Twilight’s memory, so that every gl* call it ' +
		'makes (fixed-function OpenGL 1.x with ARB shaders and framebuffer objects) is a direct call into Twilight, which ' +
		'translates OpenGL to WebGPU inside the page. SDL2 runs on small Twilight drivers: the window is the canvas, ' +
		'SDL_GL_SwapWindow shows the frame and yields to the browser until the next animation frame (JSPI), SDL_Delay is a ' +
		'timer on the page, and the sound (effects and OPL music) goes to an AudioWorklet. Config and saves are kept in IndexedDB. ' +
		'The game data is id Software’s DOOM shareware v1.9 (Episode 1, Knee-Deep in the Dead), which id lets anyone ' +
		'redistribute.',
	tags: ['OpenGL', 'PrBoom+', 'DOOM', 'SDL2', 'C', 'WebAssembly', 'JSPI'],
	weight: '4 MB',
	requires: 'WebGPU and JSPI (Chrome or Edge 137 or later), a keyboard and a mouse',
	component: () => import('./PrBoom.svelte'),
	sources: async (): Promise<DemoSource[]> => {
		// The port: the page's side (with the shared runner of SDL2 ports), the SDL2 drivers, the glue, the patches and the
		// build. Not the engine itself (PrBoom+ at the commit in ports/prboom/README.md).
		const page = import.meta.glob<string>(['./PrBoom.svelte', '../glport/*.ts'], { query: '?raw', import: 'default' });
		const port = import.meta.glob<string>(
			['/ports/prboom/README.md', '/ports/prboom/build.sh', '/ports/prboom/web/*.c', '/ports/prboom/patches/*.patch', '/ports/sdl2/include/web.h', '/ports/sdl2/src/*.c', '/ports/sdl2/build-sdl2.sh', '/ports/sdl2/patches/*.patch'],
			{ query: '?raw', import: 'default' }
		);
		const order = ['./PrBoom.svelte', '../glport/', '/ports/prboom/README.md', '/ports/sdl2/include/', '/ports/sdl2/src/', '/ports/prboom/', '/ports/sdl2/'];
		const rank = (path: string): number => {
			const i = order.findIndex((o) => path.startsWith(o));
			return i < 0 ? order.length : i;
		};
		const files = { ...page, ...port };
		const paths = Object.keys(files).sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
		return Promise.all(
			paths.map(async (path) => ({ name: path.replace(/^\.\.?\//, '').replace(/^\//, ''), lang: lang(path), code: await files[path]() }))
		);
	}
};
