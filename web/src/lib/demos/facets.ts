import type { Demo } from './types';

/*
 * What the gallery filters on and what the demo pages show at a glance, derived from each demo's own
 * metadata (its project and tags) plus a few facts kept here: the controls of each demo, from its
 * own on-screen hints.
 */

export type Api = 'opengl' | 'gles' | 'vulkan' | 'emulation';

export const API_META: Record<Api, { label: string; short: string }> = {
	opengl: { label: 'OpenGL', short: 'GL' },
	gles: { label: 'OpenGL ES', short: 'GLES' },
	vulkan: { label: 'Vulkan', short: 'VK' },
	emulation: { label: 'Emulation', short: 'EMU' }
};

/** The graphics API a demo is written against, or emulation for Nanite's. */
export function apiOf(demo: Demo): Api {
	if (demo.project === 'nanite') return 'emulation';
	const tags = demo.tags.join(' ');
	if (/Vulkan/.test(tags)) return 'vulkan';
	if (/OpenGL ES/.test(tags)) return 'gles';
	return 'opengl';
}

/** The API with its version, as the demo's tags give it (e.g. "OpenGL 4.6"), or the CPU for Nanite. */
export function apiLabel(demo: Demo): string {
	if (demo.project === 'nanite') return 'Emulated x86 · Arm · RISC-V';
	return demo.tags.find((t) => /^(OpenGL|Vulkan)/.test(t)) ?? API_META[apiOf(demo)].label;
}

export interface Needs {
	webgpu: boolean;
	network: boolean;
	/** One short line for cards. */
	summary: string;
}

export function needsOf(demo: Demo): Needs {
	const webgpu = demo.project === 'twilight' || /WebGPU/.test(demo.requires ?? '');
	const network = /network/i.test(demo.requires ?? '') || demo.tags.includes('apk');
	const summary = webgpu
		? 'A WebGPU browser'
		: network
			? 'Any modern browser + network'
			: 'Any modern browser';
	return { webgpu, network, summary };
}

export interface Control {
	keys: string[];
	does: string;
}

/** Each demo's controls, from the hints it shows on screen. */
export const CONTROLS: Record<string, Control[]> = {
	horai: [
		{ keys: ['Enter'], does: 'Start the film (and the sound)' },
		{ keys: ['click'], does: 'Walk the island' },
		{ keys: ['W', 'A', 'S', 'D'], does: 'Walk · mouse to look' },
		{ keys: ['Shift'], does: 'Run' },
		{ keys: ['Space', 'C'], does: 'Jump · in the lake: up, down' },
		{ keys: ['Esc'], does: 'Back to the film' }
	],
	'autumn-river': [
		{ keys: ['Enter'], does: 'Start the film (and the sound)' },
		{ keys: ['F'], does: 'Fly through the valley yourself' },
		{ keys: ['drag'], does: 'Look around' },
		{ keys: ['W', 'A', 'S', 'D'], does: 'Move in free flight' }
	],
	'neon-rain': [
		{ keys: ['Enter'], does: 'Start the film (and the sound)' },
		{ keys: ['F'], does: 'Walk; again to fly' },
		{ keys: ['drag'], does: 'Look around' },
		{ keys: ['W', 'A', 'S', 'D'], does: 'Move · Q down, E up' }
	],
	'coral-reef': [
		{ keys: ['Dive in'], does: 'Start the dive (and the sound)' },
		{ keys: ['drag'], does: 'Turn the diver’s head' },
		{ keys: ['F'], does: 'Free camera: swim it yourself' },
		{ keys: ['W', 'A', 'S', 'D'], does: 'Swim in free flight' }
	]
};
