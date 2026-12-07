import type { Demo, DemoSource, SourceLang } from '../../types';

const lang = (file: string): SourceLang =>
	file.endsWith('.ts') ? 'ts' : file.endsWith('.svelte') ? 'svelte' : file.endsWith('.sh') ? 'sh' : /\.(c|h)$/.test(file) ? 'c' : 'text';

export const ioq3Demo: Demo = {
	id: 'ioq3',
	project: 'twilight',
	title: 'ioquake3',
	tagline: 'Quake III Arena’s engine, ioquake3, compiled from C to WebAssembly, drawing with OpenGL on WebGPU through Twilight, with OpenArena.',
	description:
		'ioquake3, the community-maintained Quake III Arena engine, built for the browser with its OpenGL 1 renderer linked ' +
		'in: the C engine (client, local server, bot library), its bundled zlib, libjpeg, libogg and libvorbis, and SDL2 ' +
		'compiled to wasm32 with wasi-sdk and linked into Twilight’s memory, so that every gl* call it makes is a call into ' +
		'Twilight, which translates OpenGL to WebGPU inside the page. The game code (OpenArena’s cgame, qagame and ui QVMs) ' +
		'runs in ioquake3’s bytecode interpreter. SDL2 runs on small Twilight drivers: the window is the canvas, ' +
		'SDL_GL_SwapWindow shows the frame and yields to the browser until the next animation frame (JSPI), and the sound ' +
		'goes to an AudioWorklet. The network is UDP through a WISP proxy, picked by the router at wisp.q13x.com: one WISP ' +
		'UDP stream per remote address carries the real datagrams, so the internet server list and online games work; ' +
		'local games with bots use the engine’s loopback. The game data is OpenArena 0.8.8 (GPL-2.0), with six of its maps.',
	tags: ['OpenGL', 'ioquake3', 'OpenArena', 'SDL2', 'WISP', 'C', 'WebAssembly', 'JSPI'],
	weight: '210 MB',
	requires: 'WebGPU and JSPI (Chrome or Edge 137 or later), a keyboard and a mouse',
	component: () => import('./Ioq3.svelte'),
	sources: async (): Promise<DemoSource[]> => {
		// The port: the page's side (with the shared runner of SDL2 ports), the glue, the patches and the build. Not the
		// engine itself (ioquake3 at the commit in ports/ioq3/README.md).
		const page = import.meta.glob<string>(['./Ioq3.svelte', './wisp.ts', '../glport/*.ts'], { query: '?raw', import: 'default' });
		const port = import.meta.glob<string>(
			['/ports/ioq3/README.md', '/ports/ioq3/build.sh', '/ports/ioq3/web/*.c', '/ports/ioq3/patches/*.patch', '/ports/ioq3/tools/*.py'],
			{ query: '?raw', import: 'default' }
		);
		const order = ['./Ioq3.svelte', './wisp.ts', '../glport/', '/ports/ioq3/README.md', '/ports/ioq3/web/', '/ports/ioq3/patches/', '/ports/ioq3/'];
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
