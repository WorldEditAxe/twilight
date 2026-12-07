import type { Demo, DemoSource, SourceLang } from '../../types';

const lang = (file: string): SourceLang =>
	file.endsWith('.ts') ? 'ts' : file.endsWith('.svelte') ? 'svelte' : file.endsWith('.sh') ? 'sh' : /\.(c|h|cpp)$/.test(file) ? 'c' : 'text';

export const vkmarkDemo: Demo = {
	id: 'vkmark',
	project: 'twilight',
	title: 'vkmark',
	tagline: 'The vkmark Vulkan benchmark, compiled from C++ to WebAssembly, running its scenes on Twilight and printing its score.',
	description:
		'vkmark, the Vulkan benchmark from the makers of glmark2, built for the browser: its C++ (with vulkan.hpp, glm and ' +
		'Assimp for its models) compiled to wasm32 with wasi-sdk and linked into Twilight’s memory, every vk* call going ' +
		'straight into Twilight, which translates Vulkan to WebGPU inside the page. Its window-system plugins are replaced by ' +
		'one built in: upstream’s swapchain window system on a VK_TWILIGHT_canvas_surface surface, waiting for the next ' +
		'animation frame after each present (JSPI). It runs vkmark’s default benchmark, 13 scenes from vertex and texture ' +
		'to shading, effect2d, desktop, cube and clear, with its own SPIR-V shaders, models and textures, and prints each ' +
		'scene’s frame rate and the vkmark score. Frame rates are bounded by the display’s refresh rate.',
	tags: ['Vulkan', 'vkmark', 'C++', 'WebAssembly', 'JSPI'],
	weight: '3 MB',
	requires: 'WebGPU and JSPI (Chrome or Edge 137 or later)',
	component: () => import('./Vkmark.svelte'),
	sources: async (): Promise<DemoSource[]> => {
		// The port: the page's side, the window system, the patch to upstream and the build. Not vkmark itself (the commit
		// in ports/vkmark/README.md); the runner is ../glport/runner.ts with ../glport/vulkan.ts.
		const page = import.meta.glob<string>(['./Vkmark.svelte', '../glport/vulkan.ts'], { query: '?raw', import: 'default' });
		const port = import.meta.glob<string>(
			['/ports/vkmark/README.md', '/ports/vkmark/build.sh', '/ports/vkmark/web/*', '/ports/vkmark/patches/*.patch'],
			{ query: '?raw', import: 'default' }
		);
		const order = ['./Vkmark.svelte', '../glport/', '/ports/vkmark/README.md', '/ports/vkmark/web/', '/ports/vkmark/patches/', '/ports/vkmark/build.sh'];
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
