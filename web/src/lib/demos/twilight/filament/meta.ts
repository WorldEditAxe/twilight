import type { Demo, DemoSource, SourceLang } from '../../types';

const lang = (file: string): SourceLang =>
	/\.(cpp|h|c)$/.test(file) ? 'c'
		: file.endsWith('.sh') ? 'sh'
			: file.endsWith('.ts') ? 'ts'
				: file.endsWith('.mjs') ? 'js'
					: file.endsWith('.svelte') ? 'svelte'
						: file.endsWith('.json') ? 'json'
							: 'text';

export const filamentDemo: Demo = {
	id: 'filament',
	project: 'twilight',
	title: 'Filament',
	tagline: 'Google’s Filament renderer, its own Vulkan backend compiled to WebAssembly, drawing glTF models through Twilight.',
	description:
		'Filament, Google’s physically based real-time renderer, ported to the browser without a WebGL backend: its C++20 engine and its ' +
		'Vulkan backend are compiled to wasm32 (Emscripten’s clang and libc++, none of its JavaScript runtime) and linked into ' +
		'Twilight’s own memory, so every vk* call Filament makes is a direct call into Twilight, which translates Vulkan to WebGPU. ' +
		'The only changes to Filament are a loader for BlueVK that binds its function pointers to those imports, and a VulkanPlatform ' +
		'whose surface is the canvas (VK_TWILIGHT_canvas_surface); the rest, from the frame graph to the swapchain, is Filament’s. It runs ' +
		'single-threaded, as Filament’s own web build does, so it needs no SharedArrayBuffer: waits for the GPU suspend the module ' +
		'through JSPI. A glTF viewer after Filament’s gltf_viewer sample: models from the Khronos glTF Sample Assets loaded by gltfio ' +
		'with its precompiled ubershaders (SPIR-V from matc), lit by Poly Haven HDRIs that Filament’s cmgen prefiltered into ' +
		'reflections and spherical harmonics, a sun with shadows on a ground plane, and the View’s SSAO, bloom, TAA, FXAA and ' +
		'screen-space reflections, each a toggle. Drag to orbit, right-drag to pan, scroll to zoom.',
	tags: ['Vulkan', 'Filament', 'C++', 'PBR', 'glTF', 'WebAssembly'],
	weight: '25 MB',
	requires: 'WebGPU and JSPI (Chrome or Edge 137+)',
	component: () => import('./Filament.svelte'),
	sources: async (): Promise<DemoSource[]> => {
		// The port, not Filament itself: the platform layer, the BlueVK loader, the viewer, the patches, the build, the page.
		const files = import.meta.glob<string>(
			[
				'../../../../../ports/filament/src/*',
				'../../../../../ports/filament/patches/*.patch',
				'../../../../../ports/filament/build.sh',
				'../../../../../ports/filament/remote.sh',
				'../../../../../ports/filament/tools/*',
				'../../../../../ports/filament/assets.json',
				'./filament.ts',
				'./Filament.svelte'
			],
			{ query: '?raw', import: 'default' }
		);
		const order = [
			'src/VulkanPlatformTwilight', 'src/BlueVKTwilight', 'src/viewer', 'src/runtime', 'src/ground', 'filament.ts', 'Filament.svelte',
			'patches/', 'build.sh', 'remote.sh', 'tools/', 'assets.json'
		];
		const name = (path: string) => path.replace('../../../../../ports/filament/', '').replace('./', '');
		const rank = (path: string): number => {
			const i = order.findIndex((o) => name(path).startsWith(o));
			return i < 0 ? order.length : i;
		};
		const paths = Object.keys(files).sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
		return Promise.all(paths.map(async (path) => ({ name: name(path), lang: lang(path), code: await files[path]() })));
	}
};
