import { type Demo, type DemoSource, type SourceLang } from '../../types';

const lang = (file: string): SourceLang =>
	file.endsWith('.ts') ? 'ts' : file.endsWith('.svelte') ? 'svelte' : file.endsWith('.sh') ? 'sh' : /\.(c|h|cpp)$/.test(file) ? 'c' : 'text';

export const rbdoom3Demo: Demo = {
	id: 'rbdoom3',
	project: 'twilight',
	title: 'RBDOOM-3-BFG',
	tagline: 'Doom 3 on the modernised BFG engine, compiled from C++ to WebAssembly, rendering with its Vulkan renderer on WebGPU through Twilight.',
	description:
		'RBDOOM-3-BFG, Robert Beckebans’ modernised Doom 3 BFG Edition engine (physically based lighting, HDR, filmic tone ' +
		'mapping, SSAO, TAA, soft shadow maps), built for the browser: its C++ engine and NVRHI, the rendering layer it uses ' +
		'for Vulkan, compiled to wasm32 with wasi-sdk and linked into Twilight’s memory, so that every vk* call is a direct ' +
		'call into Twilight, which translates Vulkan to WebGPU inside the page. As far as we know, the first browser port of ' +
		'this engine, and the first Doom 3 in a browser on Vulkan rather than WebGL. A small web platform layer replaces SDL and ' +
		'the POSIX files: keyboard and mouse with pointer lock, a frame loop that yields to the browser at each animation frame ' +
		'(JSPI), worker threads and job lists run on the one thread, sound through a small OpenAL-compatible mixer and an ' +
		'AudioWorklet, and the game data mounted as lazy files fetched on first use. The level is the first map of the 2004 Doom 3 demo.',
	tags: ['Vulkan', 'RBDOOM-3-BFG', 'Doom 3', 'NVRHI', 'C++', 'WebAssembly', 'JSPI'],
	weight: '195 MB',
	requires: 'WebGPU and JSPI (Chrome or Edge 137 or later), a keyboard and a mouse, a fast GPU',
	component: () => import('./RBDoom3.svelte'),
	sources: async (): Promise<DemoSource[]> => {
		// The port: the page's side, then the C++ platform layer, the patches to upstream and the build. Not the engine
		// itself (RBDOOM-3-BFG at the commit in ports/rbdoom3/README.md).
		const page = import.meta.glob<string>(['./*.ts', './RBDoom3.svelte', '!./meta.ts'], { query: '?raw', import: 'default' });
		const port = import.meta.glob<string>(
			['/ports/rbdoom3/README.md', '/ports/rbdoom3/build.sh', '/ports/rbdoom3/web/*.c', '/ports/rbdoom3/web/*.cpp', '/ports/rbdoom3/web/*.h', '/ports/rbdoom3/web/idlib/*.cpp', '/ports/rbdoom3/web/include/**/*.h', '/ports/rbdoom3/patches/*.patch', '/ports/rbdoom3/tools/*', '!/ports/rbdoom3/tools/boot-order.txt'],
			{ query: '?raw', import: 'default' }
		);
		const order = ['./rbdoom3.ts', './RBDoom3.svelte', './wasi.ts', './input.ts', './audio.ts', '/ports/rbdoom3/README.md', '/ports/rbdoom3/web/web_main.cpp', '/ports/rbdoom3/web/', '/ports/rbdoom3/patches/', '/ports/rbdoom3/build.sh', '/ports/rbdoom3/'];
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
