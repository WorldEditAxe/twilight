// Coral Reef: a Vulkan renderer in TypeScript, running in the page through Twilight (Vulkan 1.4 on WebGPU).
//
// A frame, in the order it is recorded into one command buffer:
//
//   compute   fish.comp        every fish swims one step (a storage buffer, updated in place)
//   caustics  512 x 512        the pattern the waves focus sunlight into (tiling, RGBA16F)
//   scene     HDR + depth      seabed and corals (instanced, culled on the CPU), fish, open water and the surface from
//                              below, bubbles, marine snow; fog and lighting are computed in each shader
//   rays      half size        light shafts marched through the water
//   bloom     5 levels         bright parts, halved five times and added back up
//   dof       half size        the out-of-focus scene
//   composite swapchain        white balance, exposure, filmic curve, vignette, straight into the canvas
//
// Once, at the start: the sun's shadow map of the reef (nothing that casts a shadow moves).
// Everything drawn is generated here (scene/*.ts): no models, no textures to download.

import { loadTwilight, vulkanSupport } from '@worldeditaxe/twilight-web';
import { loadGlslang, type GlslStage } from '@worldeditaxe/twilight-web/glslang';
import type {
	VkCommandBuffer, VkDescriptorSet, VkQueryPool, VkFormat, VkPipeline, VkPipelineBindPoint, VkPipelineLayout, VkSampler, VkShaderModule
} from '@worldeditaxe/twilight-web/vulkan';
import * as V from '@worldeditaxe/twilight-web/vulkan';
import { FRAMES_IN_FLIGHT, Gpu, type BindingDesc, type Buffer, type Image, type VertexBinding } from './vk/device';
import { frustumPlanes, invert, lookAt, mul, normalize, orthographic, perspective, add, scale, type Mat4, type Vec3 } from './math';
import { makeGround, type Ground, type GroundRequest } from './scene/ground.worker';
import { INSTANCE_FLOATS, plantReef, type Colonies } from './scene/corals';
import { pack, VERTEX_BYTES, type MeshRange } from './scene/mesh';
import { FISH_FLOATS, SCHOOLS, fishMesh, fishStart, schoolTarget } from './scene/fish';
import { Camera } from './scene/camera';
import type { Seabed } from './scene/terrain';
import { mantaAt } from './scene/drifters';
import { landmarks } from './scene/structures';
import { shaderSource, stageOf } from './shaders';

export type Quality = 'low' | 'high';

export interface ReefStats {
	fps: number;
	/** Milliseconds of CPU work a frame takes (culling, recording, submitting). */
	frameMs: number;
	/** Milliseconds from the start of a frame until the GPU has finished it, measured on one frame in sixty. */
	gpuMs: number;
	/** Size of the scene image, and its share of the canvas's pixels per axis. */
	width: number;
	height: number;
	scale: number;
	colonies: number;
	drawn: number;
	triangles: number;
	fish: number;
	device: string;
}

export interface ReefOptions {
	canvas: HTMLCanvasElement;
	quality: Quality;
	/** Loading: what is happening, and how far along (0..1). */
	onProgress?: (stage: string, fraction: number) => void;
	onStats?: (stats: ReefStats) => void;
	onError?: (error: Error) => void;
	/** The free-swimming diver touched the seabed (camera.ts): for the sound. */
	onContact?: (seabed: Seabed, strength: number, bump: boolean) => void;
}

/** Why the reef cannot run here, or null. */
export function unsupported(): string | null {
	if (typeof navigator === 'undefined' || !('gpu' in navigator)) return 'This browser has no WebGPU.';
	return null;
}

interface Settings {
	fish: number;
	snow: number;
	bubbles: number;
	density: number;
	terrainCells: number;
	/** The scene's size as a share of the canvas's, per axis: fixed for the preset, never changed while running. */
	scale: number;
	/** Canvas pixels per CSS pixel, at most (the device's ratio, capped). */
	pixelRatio: number;
	dof: boolean;
	/** The caustic texture's size, and the grid of rays that draws it (cells per side). */
	causticsSize: number;
	causticsGrid: number;
	/** Beyond this many metres from the eye a colony is drawn with its coarse stand-in. */
	lod: number;
}

const SETTINGS: Record<Quality, Settings> = {
	low: { fish: 1000, snow: 2600, bubbles: 420, density: 0.6, terrainCells: 160, scale: 1, pixelRatio: 1, dof: false, causticsSize: 512, causticsGrid: 224, lod: 7 },
	high: { fish: 2800, snow: 3600, bubbles: 700, density: 1, terrainCells: 384, scale: 1, pixelRatio: 1.5, dof: true, causticsSize: 1024, causticsGrid: 320, lod: 5.5 }
};

const HDR: VkFormat = V.VK_FORMAT_R16G16B16A16_SFLOAT;
const DEPTH: VkFormat = V.VK_FORMAT_D32_SFLOAT;
const SHADOW_SIZE = 2048;
/** The moving shadows' map is redrawn every frame: half the size. */
const MOVING_SHADOW_SIZE = 1024;
const SHAFTS_SIZE = 256;
const BLOOM_LEVELS = 5;
const UBO_FLOATS = 132;
/** The uniform buffer holds one block per frame in flight, this far apart (a multiple of any minUniformBufferOffsetAlignment). */
const UBO_STRIDE = 1024;
const NEAR = 0.08, FAR = 160;
/** The sun, 58 degrees up; under water its rays are steeper (Snell's law). */
const SUN_AIR = normalize([0.46, 0.84, 0.28]);
const SUN_WATER = ((): Vec3 => {
	const horizontal = Math.hypot(SUN_AIR[0], SUN_AIR[2]), bent = horizontal / 1.333;
	return [(SUN_AIR[0] / horizontal) * bent, Math.sqrt(1 - bent * bent), (SUN_AIR[2] / horizontal) * bent];
})();

const VERTEX_STAGES = V.VK_SHADER_STAGE_VERTEX_BIT | V.VK_SHADER_STAGE_FRAGMENT_BIT;
const GLOBALS_LAYOUT: BindingDesc[] = [{ binding: 0, kind: 'uniform', stages: VERTEX_STAGES }];
const SCENE_LAYOUT: BindingDesc[] = [
	{ binding: 0, kind: 'uniform', stages: VERTEX_STAGES },
	{ binding: 1, kind: 'texture', stages: V.VK_SHADER_STAGE_FRAGMENT_BIT },
	{ binding: 2, kind: 'texture', stages: V.VK_SHADER_STAGE_FRAGMENT_BIT },
	{ binding: 3, kind: 'texture', stages: V.VK_SHADER_STAGE_FRAGMENT_BIT },
	{ binding: 4, kind: 'texture', stages: VERTEX_STAGES },
	{ binding: 5, kind: 'storage', stages: V.VK_SHADER_STAGE_VERTEX_BIT },
	{ binding: 6, kind: 'texture', stages: V.VK_SHADER_STAGE_FRAGMENT_BIT },
	{ binding: 7, kind: 'texture', stages: V.VK_SHADER_STAGE_FRAGMENT_BIT },
	{ binding: 8, kind: 'storage', stages: V.VK_SHADER_STAGE_VERTEX_BIT },
	{ binding: 9, kind: 'texture', stages: V.VK_SHADER_STAGE_FRAGMENT_BIT },
	{ binding: 10, kind: 'texture', stages: V.VK_SHADER_STAGE_FRAGMENT_BIT },
	{ binding: 11, kind: 'texture', stages: V.VK_SHADER_STAGE_FRAGMENT_BIT }
];
const POST_LAYOUT: BindingDesc[] = [
	{ binding: 0, kind: 'uniform', stages: VERTEX_STAGES },
	{ binding: 1, kind: 'texture', stages: V.VK_SHADER_STAGE_FRAGMENT_BIT },
	{ binding: 2, kind: 'texture', stages: V.VK_SHADER_STAGE_FRAGMENT_BIT },
	{ binding: 3, kind: 'texture', stages: V.VK_SHADER_STAGE_FRAGMENT_BIT },
	{ binding: 4, kind: 'texture', stages: V.VK_SHADER_STAGE_FRAGMENT_BIT },
	{ binding: 5, kind: 'texture', stages: V.VK_SHADER_STAGE_FRAGMENT_BIT }
];
const SWIM_LAYOUT: BindingDesc[] = [
	{ binding: 0, kind: 'uniform', stages: V.VK_SHADER_STAGE_COMPUTE_BIT },
	{ binding: 1, kind: 'storage', stages: V.VK_SHADER_STAGE_COMPUTE_BIT },
	{ binding: 2, kind: 'texture', stages: V.VK_SHADER_STAGE_COMPUTE_BIT },
	{ binding: 3, kind: 'storage', stages: V.VK_SHADER_STAGE_COMPUTE_BIT },
	{ binding: 4, kind: 'storage', stages: V.VK_SHADER_STAGE_COMPUTE_BIT },
	{ binding: 5, kind: 'storage', stages: V.VK_SHADER_STAGE_COMPUTE_BIT }
];
/** Two lists of visible fish per kind: near (fine mesh) and far. */
const FISH_LISTS = SCHOOLS * 2;

const F3 = V.VK_FORMAT_R32G32B32_SFLOAT, F4 = V.VK_FORMAT_R32G32B32A32_SFLOAT;
const MESH_VERTEX: VertexBinding = {
	stride: VERTEX_BYTES,
	attributes: [{ location: 0, format: F3, offset: 0 }, { location: 1, format: F3, offset: 12 }, { location: 2, format: F4, offset: 24 }]
};
const INSTANCE_VERTEX: VertexBinding = {
	stride: INSTANCE_FLOATS * 4,
	perInstance: true,
	attributes: [3, 4, 5, 6].map((location, i) => ({ location, format: F4, offset: i * 16 }))
};

/** The next animation frame; or half a second, in a tab the browser has stopped animating. */
const nextFrame = (): Promise<number> => new Promise((ok) => {
	const timer = setTimeout(() => ok(performance.now()), 500);
	requestAnimationFrame((now) => { clearTimeout(timer); ok(now); });
});
const breathe = (): Promise<void> => new Promise((ok) => setTimeout(ok, 0));

/** GLSL to SPIR-V words in the page (glslang in wasm); throws with glslang's log. */
async function spirv(source: string, stage: GlslStage, file: string): Promise<Uint32Array> {
	const glslang = await loadGlslang();
	try {
		return glslang.compileGLSL(source, stage);
	} catch (e) {
		throw new Error(`${file} does not compile to SPIR-V:\n${String((e as Error)?.message ?? e)}`);
	}
}

interface PipelineLayouts {
	globals: VkPipelineLayout;
	scene: VkPipelineLayout;
	fish: VkPipelineLayout;
	post: VkPipelineLayout;
	swim: VkPipelineLayout;
}

/** The images whose size follows the canvas. */
interface Targets {
	/** The scene's size (fixed by the quality preset), and the size it is resolved to (the canvas's). */
	width: number;
	height: number;
	outWidth: number;
	outHeight: number;
	color: Image;
	/**
	 * Two depth buffers and two anti-aliased frames, used by turns: a frame draws into one of each while it reads the other,
	 * which holds the frame before (its depth: what this frame's reflections are traced in; its picture: what the
	 * anti-aliasing blends into and the surface mirrors). Nothing is copied.
	 */
	depths: [Image, Image];
	resolveds: [Image, Image];
	rays: Image;
	dof: Image;
	bloom: Image[];
}

export class Reef {
	readonly #options: ReefOptions;
	readonly #settings: Settings;
	readonly #canvas: HTMLCanvasElement;
	#gpu!: Gpu;
	#device: GPUDevice | null = null;

	// Scene data.
	#colonies!: Colonies;
	#ranges: MeshRange[] = [];
	#terrainRange!: MeshRange;
	/** Per kind: the fine mesh, then (SCHOOLS later) the coarse one. */
	#fishRanges: MeshRange[] = [];
	#vertices!: Buffer;
	#indices!: Buffer;
	#instances!: Buffer;
	#instanceData!: Float32Array;
	#fish!: Buffer;
	#fishCounts!: Buffer;
	#fishLists!: Buffer;
	#fishDraws!: Buffer;
	#ubo!: Buffer;
	readonly #uniforms = new Float32Array(UBO_FLOATS);

	// Images that do not depend on the canvas, and samplers.
	#detail!: Image;
	#terrain!: Image;
	#caustics!: Image;
	#shafts!: Image;
	#normals!: Image;
	#maze!: Image;
	#shadow!: Image;
	/** The kelp's shadow: its own map, redrawn every frame as the forest sways. */
	#kelpShadow!: Image;
	#kelpDraws: [MeshRange, number, number][] = [];
	#repeat = 0n as VkSampler;
	#repeatFlat = 0n as VkSampler;
	#clamp = 0n as VkSampler;
	#nearest = 0n as VkSampler;
	#compare = 0n as VkSampler;

	#shaders = new Map<string, VkShaderModule>();
	#pipes: Record<string, VkPipeline> = {};
	#layouts!: PipelineLayouts;
	/** The descriptor sets that read a depth buffer or an anti-aliased frame come in pairs, one per turn (see Targets). */
	#sceneSets: VkDescriptorSet[] = [];
	/** Which of the two pairs of images this frame draws into. */
	#turn = 0;
	#globalsSet = 0n as VkDescriptorSet;
	#swimSet = 0n as VkDescriptorSet;
	#raysSets: VkDescriptorSet[] = [];
	/** The light meter: one texel holding the scene's average brightness, eased from frame to frame. */
	#meter!: Image;
	#meterSets: VkDescriptorSet[] = [];
	#taaSets: VkDescriptorSet[] = [];
	#historyValid = false;
	#previousViewProj: Mat4 = new Float64Array(16);
	#dofSets: VkDescriptorSet[] = [];
	#compositeSets: VkDescriptorSet[] = [];
	/** bloomSets[0] reads the scene, bloomSets[i] reads bloom level i - 1; bloomSets[BLOOM_LEVELS + 1] is the other turn's [0]. */
	#bloomSets: VkDescriptorSet[] = [];
	#targets: Targets | null = null;

	// Time and control.
	readonly camera = new Camera();
	#time = 0;
	#frame = 0;
	#last = 0;
	#running = false;
	#disposed = false;
	#loop: Promise<void> | null = null;
	#wake: (() => void) | null = null;
	#resized = true;
	#fpsTime = 0;
	#fpsFrames = 0;
	#drawn = 0;
	#farList = new Uint32Array(0);
	#debug = 0;
	#mantaCam: string | null = null;
	#look: string | null = null;
	#workMs = 0;
	#gpuMs = 0;
	#fishcam = -1;
	#drawnTriangles = 0;
	#freeze = false;
	/** (Dev builds, for measuring what a part costs: ?reef-skip=fish,sky,... leaves those out.) */
	#skip = new Set<string>();
	#stopAt = -1;
	#waitMs = 0;

	private constructor(options: ReefOptions) {
		this.#options = options;
		this.camera.onContact = (seabed, strength, bump) => this.#options.onContact?.(seabed, strength, bump);
		this.#settings = SETTINGS[options.quality];
		this.#canvas = options.canvas;
		// For screenshots: ?reef-time=40&reef-yaw=0.5&reef-pitch=0.3 starts the dive there, looking that way.
		const query = new URLSearchParams(location.search);
		this.#time = Number(query.get('reef-time') ?? 0) || 0;
		this.#debug = Number(query.get('reef-debug')) || 0;
		this.#mantaCam = query.get('reef-manta');
		this.#look = query.get('reef-look');
		// (Dev scripts: ?reef-freeze holds the clock still, so fixed views can be measured and compared; ?reef-stop=N.)
		this.#freeze = query.has('reef-freeze');
		this.#stopAt = Number(query.get('reef-stop')) || -1;
		this.#skip = new Set(import.meta.env.DEV ? (query.get('reef-skip') ?? '').split(',') : []);
		const placed = query.get('reef-free')?.split(',').map(Number);
		if (placed && placed.length >= 3) this.camera.place([placed[0], placed[1], placed[2]], placed[3] || 0, placed[4] || 0);
		// (Dev scripts: the camera, to steer the free dive and watch what it touches.)
		if (import.meta.env.DEV) (window as unknown as { __reefCamera?: Camera }).__reefCamera = this.camera;
		// ?reef-fishcam=sergeant (or 0..7): one fish of that kind swims a metre in front of the lens, for a close look.
		const kinds = ['chromis', 'tang', 'anthias', 'sergeant', 'fusilier', 'butterfly', 'bluetang', 'silverside'];
		const wanted = query.get('reef-fishcam');
		if (wanted !== null) this.#fishcam = Math.max(kinds.indexOf(wanted), Math.min(7, Math.max(0, Number(wanted) || 0)));
		if (query.has('reef-yaw') || query.has('reef-pitch'))
			this.camera.look(Number(query.get('reef-yaw')) || 0, Number(query.get('reef-pitch')) || 0, Infinity);
	}

	static async create(options: ReefOptions): Promise<Reef> {
		const reef = new Reef(options);
		try {
			await reef.#init();
		} catch (e) {
			await reef.dispose();
			throw e;
		}
		return reef;
	}

	// -- loading --------------------------------------------------------------------------------------------------------

	async #init(): Promise<void> {
		const report = this.#options.onProgress ?? (() => {});
		// (Dev builds: when each loading stage began, for scripts that time the start-up.)
		const stages: [string, number][] = [];
		if (import.meta.env.DEV) (window as unknown as { __reefLoad?: [string, number][] }).__reefLoad = stages;
		const progress = (stage: string, fraction: number): void => {
			if (import.meta.env.DEV) stages.push([stage, performance.now()]);
			report(stage, fraction);
		};
		const s = this.#settings;

		progress('Loading Twilight (Vulkan on WebGPU)', 0.02);
		if (unsupported()) throw new Error('This browser has no WebGPU. Try a recent Chrome or Edge.');
		// The seabed and the textures are made by a worker meanwhile (see ground.worker.ts).
		const ground = this.#makeGround({ terrainCells: s.terrainCells });
		// (?reef-jspi=0 runs without JSPI even where the browser has it: Twilight then defers its waits. For testing.)
		const jspi = new URLSearchParams(location.search).get('reef-jspi') !== '0';
		const loaded = await loadTwilight(jspi ? {} : { jspi: false });
		this.#device = loaded.device as GPUDevice;
		const support = vulkanSupport(loaded);
		if (!support.ok) throw new Error(support.reason);
		this.#sizeCanvas();
		const gpu = (this.#gpu = await Gpu.create(loaded, this.#canvas));
		await gpu.createSwapchain();

		// Shaders: GLSL to SPIR-V in the page (glslang), then vkCreateShaderModule; Twilight turns the SPIR-V into WGSL.
		const jobs: [string, string, string[]][] = [];
		for (const file of ['fullscreen.vert', 'caustics.vert', 'caustics.frag', 'reef.vert', 'reef.frag', 'shadow.frag', 'sky.frag', 'fish.comp', 'fish-draws.comp', 'fish.vert',
			'fish.frag', 'snow.vert', 'snow.frag', 'bubbles.vert', 'bubbles.frag', 'rays.frag', 'taa.frag', 'meter.frag', 'bloom.frag', 'dof.frag', 'composite.frag']) jobs.push([file, file, []]);
		jobs.push(['reef.vert:shadow', 'reef.vert', ['SHADOW']]);
		jobs.push(['reef.vert:sway', 'reef.vert', ['SHADOW', 'SWAY']]);
		jobs.push(['reef.vert:depth', 'reef.vert', ['DEPTH']]);
		for (let i = 0; i < jobs.length; i++) {
			const [name, file, defines] = jobs[i];
			progress(`Compiling shaders: ${file}`, 0.2 + (0.25 * i) / jobs.length);
			const words = await spirv(shaderSource(file, defines), stageOf(file), file);
			this.#shaders.set(name, await gpu.createShader(words));
		}

		// The world.
		progress('Growing corals', 0.5);
		await breathe();
		const colonies = (this.#colonies = plantReef(20260, s.density));
		progress('Raising the seabed', 0.68);
		const { terrain, terrainMap, detail, normals, maze } = await ground;
		const fishes = [true, false].flatMap((fine) => Array.from({ length: SCHOOLS }, (_, kind) => fishMesh(kind, fine)));
		const packed = pack([terrain, ...fishes, ...colonies.meshes]);
		this.#terrainRange = packed.ranges[0];
		this.#fishRanges = packed.ranges.slice(1, 1 + FISH_LISTS);
		this.#ranges = packed.ranges.slice(1 + FISH_LISTS);

		progress('Uploading to the GPU', 0.74);
		this.#vertices = await gpu.createBufferWith(packed.vertices, V.VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
		this.#indices = await gpu.createBufferWith(packed.indices, V.VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
		this.#fish = await gpu.createBufferWith(fishStart(s.fish), V.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
		// GPU-driven drawing of the fish: per list a counter, the fish in it, and a VkDrawIndexedIndirectCommand whose
		// instance count the GPU fills in (fish.comp, fish-draws.comp). List 2k is kind k near, 2k + 1 kind k far.
		this.#fishCounts = await gpu.createBufferWith(new Uint32Array(FISH_LISTS), V.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
		this.#fishLists = await gpu.createBufferWith(new Uint32Array(FISH_LISTS * s.fish), V.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
		const commands = new Int32Array(FISH_LISTS * 5);
		for (let list = 0; list < FISH_LISTS; list++) {
			const range = this.#fishRanges[(list >> 1) + (list & 1) * SCHOOLS];
			commands.set([range.indexCount, 0, range.firstIndex, range.vertexOffset, 0], list * 5);
		}
		this.#fishDraws = await gpu.createBufferWith(commands, V.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | V.VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
		// Slot 0 is the seabed's one instance; the colonies that pass culling follow, each frame.
		// (After them each frame, the nearby kelp once more, for the pass that draws its moving shadow: room for all of it.)
		const kelpCount = colonies.instances.reduce((n, list, mesh) => n + (colonies.kelp[mesh] ? list.length / INSTANCE_FLOATS : 0), 0);
		this.#instanceData = new Float32Array((colonies.count + 1 + kelpCount) * INSTANCE_FLOATS);
		this.#farList = new Uint32Array(colonies.count);
		this.#instanceData.set([0, 0, 0, 1, 0, 0, 0, 1, 0.5, 0.5, 0.5, 0, 0.5, 0.5, 0.5, 0]);
		// Both are rewritten every frame while the GPU may still be reading the frame before: so each holds a copy per
		// frame in flight, one after the other, and a frame binds its own (a vertex buffer offset, a dynamic uniform offset).
		this.#instances = await gpu.createBuffer(this.#instanceData.byteLength * FRAMES_IN_FLIGHT, V.VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, true);
		this.#ubo = await gpu.createBuffer(UBO_STRIDE * FRAMES_IN_FLIGHT, V.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true);

		this.#detail = await gpu.createTexture(512, 512, V.VK_FORMAT_R8G8B8A8_UNORM, detail);
		this.#normals = await gpu.createTexture(512, 512, V.VK_FORMAT_R8G8B8A8_UNORM, normals);
		this.#maze = await gpu.createTexture(256, 256, V.VK_FORMAT_R8G8B8A8_UNORM, maze);
		this.#terrain = await gpu.createTexture(256, 256, HDR, [terrainMap]);
		this.#caustics = await gpu.createImage({
			width: s.causticsSize, height: s.causticsSize, format: HDR,
			usage: V.VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | V.VK_IMAGE_USAGE_SAMPLED_BIT
		});
		this.#shafts = await gpu.createImage({
			width: SHAFTS_SIZE, height: SHAFTS_SIZE, format: HDR,
			usage: V.VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | V.VK_IMAGE_USAGE_SAMPLED_BIT
		});
		this.#shadow = await gpu.createImage({
			width: SHADOW_SIZE, height: SHADOW_SIZE, format: DEPTH,
			usage: V.VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | V.VK_IMAGE_USAGE_SAMPLED_BIT
		});
		this.#kelpShadow = await gpu.createImage({
			width: MOVING_SHADOW_SIZE, height: MOVING_SHADOW_SIZE, format: DEPTH,
			usage: V.VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | V.VK_IMAGE_USAGE_SAMPLED_BIT
		});
		this.#repeat = await gpu.createSampler({ address: V.VK_SAMPLER_ADDRESS_MODE_REPEAT, mips: true, anisotropy: 4 });
		this.#repeatFlat = await gpu.createSampler({ address: V.VK_SAMPLER_ADDRESS_MODE_REPEAT });
		this.#clamp = await gpu.createSampler();
		this.#nearest = await gpu.createSampler({ filter: V.VK_FILTER_NEAREST });
		this.#compare = await gpu.createSampler({ compare: V.VK_COMPARE_OP_LESS_OR_EQUAL });

		progress('Building pipelines', 0.82);
		await this.#createPipelines();
		await this.#createTargets();

		if (new URLSearchParams(location.search).has('reef-profile')) {
			// One pool per frame in flight: a frame's timestamps are read once its slot's fence has signalled (two frames
			// later, in beginFrame), so reading them never waits for the GPU.
			for (let i = 0; i < FRAMES_IN_FLIGHT; i++) {
				const pPool = gpu.vk.out<VkQueryPool>();
				gpu.vk.check(await gpu.vk.vkCreateQueryPool(gpu.device, { queryType: V.VK_QUERY_TYPE_TIMESTAMP, queryCount: 16 }, null, pPool));
				this.#queryPools.push(pPool.value);
				this.#slotMarks.push([]);
			}
		}
		progress('Casting shadows', 0.94);
		await this.#renderShadow();
		console.info(`Coral Reef: ${colonies.count} colonies (${Math.round(colonies.triangles / 1000)}k triangles), ${s.fish} fish, seabed ${terrain.indices.length / 3} triangles`);
		progress('Ready', 1);
	}

	#worker: Worker | null = null;

	/** makeGround in a worker; on the page itself where there is no worker to be had. */
	#makeGround(request: GroundRequest): Promise<Ground> {
		return new Promise<Ground>((resolve, reject) => {
			const here = (): void => {
				this.#worker?.terminate();
				this.#worker = null;
				try {
					resolve(makeGround(request));
				} catch (e) {
					reject(e);
				}
			};
			try {
				const worker = (this.#worker = new Worker(new URL('./scene/ground.worker.ts', import.meta.url), { type: 'module' }));
				worker.onmessage = (event: MessageEvent<Ground>) => {
					worker.terminate();
					this.#worker = null;
					resolve(event.data);
				};
				worker.onerror = (event) => {
					event.preventDefault();
					here();
				};
				worker.postMessage(request);
			} catch {
				here();
			}
		});
	}

	async #createPipelines(): Promise<void> {
		const gpu = this.#gpu;
		const shader = (name: string): VkShaderModule => {
			const s = this.#shaders.get(name);
			if (!s) throw new Error(`reef: shader ${name} was not compiled`);
			return s;
		};
		const globalsLayout = await gpu.createSetLayout(GLOBALS_LAYOUT);
		const sceneLayout = await gpu.createSetLayout(SCENE_LAYOUT);
		const postLayout = await gpu.createSetLayout(POST_LAYOUT);
		const swimLayout = await gpu.createSetLayout(SWIM_LAYOUT);
		const globals = await gpu.createPipelineLayout([globalsLayout], { stages: V.VK_SHADER_STAGE_VERTEX_BIT, size: 16 });
		const scene = await gpu.createPipelineLayout([sceneLayout]);
		const fish = await gpu.createPipelineLayout([sceneLayout], { stages: V.VK_SHADER_STAGE_VERTEX_BIT, size: 16 });
		const post = await gpu.createPipelineLayout([postLayout], { stages: V.VK_SHADER_STAGE_FRAGMENT_BIT, size: 16 });
		const swim = await gpu.createPipelineLayout([swimLayout]);
		this.#layouts = { globals, scene, fish, post, swim };

		const mesh = [MESH_VERTEX, INSTANCE_VERTEX];
		const opaque = { colorFormats: [HDR], depthFormat: DEPTH, depthTest: true, depthWrite: true };
		const overlay = { colorFormats: [HDR], depthFormat: DEPTH, depthTest: true, depthWrite: false };
		const fullscreen = shader('fullscreen.vert');
		this.#pipes = {
			swim: await gpu.createComputePipeline(shader('fish.comp'), swim),
			fishDraws: await gpu.createComputePipeline(shader('fish-draws.comp'), swim),
			kelpShadow: await gpu.createGraphicsPipeline({
				vertex: shader('reef.vert:sway'), fragment: shader('shadow.frag'), layout: globals, bindings: mesh,
				colorFormats: [], depthFormat: DEPTH, depthTest: true, depthWrite: true, depthBias: [1.5, 2.5]
			}),
			shadow: await gpu.createGraphicsPipeline({
				vertex: shader('reef.vert:shadow'), fragment: shader('shadow.frag'), layout: globals, bindings: mesh,
				colorFormats: [], depthFormat: DEPTH, depthTest: true, depthWrite: true, depthBias: [1.5, 2.5]
			}),
			caustics: await gpu.createGraphicsPipeline({
				vertex: shader('caustics.vert'), fragment: shader('caustics.frag'), layout: globals, colorFormats: [HDR], blend: 'additive'
			}),
			// (Pushed back a hair: the colour pass then passes its depth test even if the two shaders' arithmetic differs in
			// the last bit, which `invariant` asks for but not every compiler grants.)
			depthThin: await gpu.createGraphicsPipeline({
				vertex: shader('reef.vert:depth'), fragment: shader('shadow.frag'), layout: globals, bindings: mesh,
				colorFormats: [], depthFormat: DEPTH, depthTest: true, depthWrite: true, depthBias: [16, 2]
			}),
			depthSolid: await gpu.createGraphicsPipeline({
				vertex: shader('reef.vert:depth'), fragment: shader('shadow.frag'), layout: globals, bindings: mesh,
				colorFormats: [], depthFormat: DEPTH, depthTest: true, depthWrite: true, depthBias: [16, 2], cull: V.VK_CULL_MODE_BACK_BIT
			}),
			reef: await gpu.createGraphicsPipeline({
				vertex: shader('reef.vert'), fragment: shader('reef.frag'), layout: scene, bindings: mesh, ...opaque, cull: V.VK_CULL_MODE_BACK_BIT
			}),
			reefThin: await gpu.createGraphicsPipeline({ vertex: shader('reef.vert'), fragment: shader('reef.frag'), layout: scene, bindings: mesh, ...opaque }),
			fish: await gpu.createGraphicsPipeline({ vertex: shader('fish.vert'), fragment: shader('fish.frag'), layout: fish, bindings: [MESH_VERTEX], ...opaque }),
			sky: await gpu.createGraphicsPipeline({ vertex: fullscreen, fragment: shader('sky.frag'), layout: scene, ...overlay }),
			bubbles: await gpu.createGraphicsPipeline({ vertex: shader('bubbles.vert'), fragment: shader('bubbles.frag'), layout: scene, ...overlay, blend: 'premultiplied' }),
			snow: await gpu.createGraphicsPipeline({ vertex: shader('snow.vert'), fragment: shader('snow.frag'), layout: scene, ...overlay, blend: 'additive' }),
			rays: await gpu.createGraphicsPipeline({ vertex: fullscreen, fragment: shader('rays.frag'), layout: post, colorFormats: [HDR] }),
			taa: await gpu.createGraphicsPipeline({ vertex: fullscreen, fragment: shader('taa.frag'), layout: post, colorFormats: [HDR] }),
			meter: await gpu.createGraphicsPipeline({ vertex: fullscreen, fragment: shader('meter.frag'), layout: post, colorFormats: [HDR], blend: 'alpha' }),
			bloom: await gpu.createGraphicsPipeline({ vertex: fullscreen, fragment: shader('bloom.frag'), layout: post, colorFormats: [HDR] }),
			bloomAdd: await gpu.createGraphicsPipeline({ vertex: fullscreen, fragment: shader('bloom.frag'), layout: post, colorFormats: [HDR], blend: 'additive' }),
			dof: await gpu.createGraphicsPipeline({ vertex: fullscreen, fragment: shader('dof.frag'), layout: post, colorFormats: [HDR] }),
			composite: await gpu.createGraphicsPipeline({ vertex: fullscreen, fragment: shader('composite.frag'), layout: post, colorFormats: [gpu.swapFormat] })
		};

		this.#globalsSet = await gpu.allocateSet(globalsLayout);
		await gpu.writeSet(this.#globalsSet, GLOBALS_LAYOUT, [{ binding: 0, buffer: this.#ubo, range: UBO_FLOATS * 4 }]);
		for (let turn = 0; turn < 2; turn++) {
			const sceneSet = await gpu.allocateSet(sceneLayout);
			this.#sceneSets.push(sceneSet);
			await gpu.writeSet(sceneSet, SCENE_LAYOUT, [
				{ binding: 0, buffer: this.#ubo, range: UBO_FLOATS * 4 },
				{ binding: 1, image: this.#detail, sampler: this.#repeat },
				{ binding: 2, image: this.#caustics, sampler: this.#repeatFlat },
				{ binding: 3, image: this.#shadow, sampler: this.#compare },
				{ binding: 4, image: this.#terrain, sampler: this.#clamp },
				{ binding: 5, buffer: this.#fish },
				{ binding: 6, image: this.#normals, sampler: this.#repeat },
				{ binding: 7, image: this.#maze, sampler: this.#repeat },
				{ binding: 8, buffer: this.#fishLists },
				{ binding: 10, image: this.#kelpShadow, sampler: this.#compare }
			]);
		}
		this.#swimSet = await gpu.allocateSet(swimLayout);
		await gpu.writeSet(this.#swimSet, SWIM_LAYOUT, [
			{ binding: 0, buffer: this.#ubo, range: UBO_FLOATS * 4 },
			{ binding: 1, buffer: this.#fish },
			{ binding: 2, image: this.#terrain, sampler: this.#clamp },
			{ binding: 3, buffer: this.#fishCounts },
			{ binding: 4, buffer: this.#fishLists },
			{ binding: 5, buffer: this.#fishDraws }
		]);
		for (let turn = 0; turn < 2; turn++) {
			this.#raysSets.push(await gpu.allocateSet(postLayout));
			this.#taaSets.push(await gpu.allocateSet(postLayout));
			this.#meterSets.push(await gpu.allocateSet(postLayout));
			this.#dofSets.push(await gpu.allocateSet(postLayout));
			this.#compositeSets.push(await gpu.allocateSet(postLayout));
		}
		this.#meter = await gpu.createImage({ width: 1, height: 1, format: HDR, usage: V.VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | V.VK_IMAGE_USAGE_SAMPLED_BIT });
		for (let i = 0; i <= BLOOM_LEVELS + 1; i++) this.#bloomSets.push(await gpu.allocateSet(postLayout));
	}

	// -- the canvas and what depends on its size ------------------------------------------------------------------------

	/** Gives the canvas as many pixels as it shows, up to the quality's pixel ratio. Returns whether that changed. */
	#sizeCanvas(): boolean {
		const canvas = this.#canvas;
		const ratio = Math.min(window.devicePixelRatio || 1, this.#settings.pixelRatio);
		const width = Math.max(16, Math.round(canvas.clientWidth * ratio)), height = Math.max(16, Math.round(canvas.clientHeight * ratio));
		if (canvas.width === width && canvas.height === height) return false;
		canvas.width = width;
		canvas.height = height;
		return true;
	}

	async #createTargets(): Promise<void> {
		const gpu = this.#gpu;
		const old = this.#targets;
		if (old) for (const image of [old.color, ...old.depths, ...old.resolveds, old.rays, old.dof, ...old.bloom]) await gpu.destroyImage(image);
		this.#historyValid = false;
		// The scene is drawn at the preset's fixed scale (1 on High); the anti-aliasing pass resolves it to the canvas's full size (temporal
		// upscaling: the jittered frames together hold more detail than any one of them), and everything after works there.
		const width = Math.max(32, Math.round((gpu.swapWidth * this.#settings.scale) / 2) * 2);
		const height = Math.max(32, Math.round((gpu.swapHeight * this.#settings.scale) / 2) * 2);
		const outWidth = Math.max(32, gpu.swapWidth), outHeight = Math.max(32, gpu.swapHeight);
		const target = (w: number, h: number, format = HDR): Promise<Image> => gpu.createImage({
			width: Math.max(1, w), height: Math.max(1, h), format,
			usage: (format === DEPTH ? V.VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : V.VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) | V.VK_IMAGE_USAGE_SAMPLED_BIT
		});
		const t: Targets = {
			width, height,
			color: await target(width, height),
			depths: [await target(width, height, DEPTH), await target(width, height, DEPTH)],
			outWidth, outHeight,
			resolveds: [await target(outWidth, outHeight), await target(outWidth, outHeight)],
			rays: await target(width >> 1, height >> 1),
			dof: await target(outWidth >> 1, outHeight >> 1),
			bloom: []
		};
		for (let i = 0; i < BLOOM_LEVELS; i++) t.bloom.push(await target(outWidth >> (i + 1), outHeight >> (i + 1)));
		this.#targets = t;

		// Each pass's inputs. The post passes share one set layout (the uniforms and four textures); a pass writes the
		// bindings its shader reads and leaves the rest alone, which Vulkan allows for bindings a pipeline does not
		// statically use.
		const ubo = { binding: 0, buffer: this.#ubo, range: UBO_FLOATS * 4 };
		const tex = (binding: number, image: Image, sampler: VkSampler = this.#clamp) => ({ binding, image, sampler });
		for (let turn = 0; turn < 2; turn++) {
			// This turn draws into depths[turn] and resolveds[turn]; the other two hold the frame before.
			const depth = t.depths[turn], previousDepth = t.depths[1 - turn], resolved = t.resolveds[turn], history = t.resolveds[1 - turn];
			await gpu.writeSet(this.#raysSets[turn], POST_LAYOUT, [ubo, tex(1, depth, this.#nearest), tex(2, this.#shafts, this.#repeatFlat), tex(3, this.#shadow, this.#nearest), tex(4, this.#kelpShadow, this.#nearest)]);
			await gpu.writeSet(this.#sceneSets[turn], SCENE_LAYOUT, [tex(9, history), tex(11, previousDepth, this.#nearest)]);
			await gpu.writeSet(this.#taaSets[turn], POST_LAYOUT, [ubo, tex(1, t.color), tex(2, depth, this.#nearest), tex(3, history)]);
			await gpu.writeSet(this.#dofSets[turn], POST_LAYOUT, [ubo, tex(1, resolved), tex(2, depth, this.#nearest)]);
			await gpu.writeSet(this.#compositeSets[turn], POST_LAYOUT, [ubo, tex(1, resolved), tex(2, t.bloom[0]), tex(3, t.rays), tex(4, t.dof), tex(5, this.#meter)]);
			await gpu.writeSet(this.#meterSets[turn], POST_LAYOUT, [ubo, tex(1, resolved)]);
			await gpu.writeSet(this.#bloomSets[turn === 0 ? 0 : BLOOM_LEVELS + 1], POST_LAYOUT, [ubo, tex(1, resolved)]);
		}
		for (let i = 1; i <= BLOOM_LEVELS; i++) await gpu.writeSet(this.#bloomSets[i], POST_LAYOUT, [ubo, tex(1, t.bloom[i - 1])]);
	}

	// -- the shadow map (once) ------------------------------------------------------------------------------------------

	#sunMatrix(): Mat4 {
		const reach = 46;
		const eye = scale(SUN_WATER, 70);
		return mul(orthographic(reach, reach, 1, 140), lookAt(add(eye, [0, -6, 0]), [0, -6, 0], [0, 0, -1]));
	}

	async #renderShadow(): Promise<void> {
		const gpu = this.#gpu, c = this.#colonies;
		// Every colony, unculled.
		let at = 1;
		const draws: [MeshRange, number, number][] = [[this.#terrainRange, 0, 1]];
		c.instances.forEach((list, mesh) => {
			if (c.kelp[mesh]) return;                        // the kelp moves: its shadow has a map of its own
			this.#instanceData.set(list, at * INSTANCE_FLOATS);
			draws.push([this.#ranges[mesh], at, list.length / INSTANCE_FLOATS]);
			at += list.length / INSTANCE_FLOATS;
		});
		this.#upload(this.#instances, this.#instanceData, this.#instanceData.byteLength);
		this.#uniforms.set(this.#sunMatrix(), 32);
		this.#upload(this.#ubo, this.#uniforms, UBO_STRIDE);
		const vk = gpu.vk;
		await gpu.once((cmd) => {
			gpu.beginRendering(cmd, SHADOW_SIZE, SHADOW_SIZE, [], { image: this.#shadow, clear: 1 });
			this.#bind(cmd, V.VK_PIPELINE_BIND_POINT_GRAPHICS, this.#pipes.shadow, this.#layouts.globals, this.#globalsSet);
			this.#bindMeshes(cmd);
			for (const [range, first, count] of draws) vk.vkCmdDrawIndexed(cmd, range.indexCount, count, range.firstIndex, range.vertexOffset, first);
			vk.vkCmdEndRendering(cmd);
			gpu.sampled(cmd, this.#shadow);
		});
	}

	/** Writes `data` into this frame's copy of a per-frame buffer (each copy `stride` bytes long). */
	#upload(buffer: Buffer, data: Float32Array, stride: number, floats = data.length): void {
		this.#gpu.vk.mem.write(buffer.mapped + this.#gpu.frame * stride, floats === data.length ? data : data.subarray(0, floats));
	}

	/** vkCmdBindPipeline, and the pipeline's one descriptor set. */
	#bind(cmd: VkCommandBuffer, bindPoint: VkPipelineBindPoint, pipeline: VkPipeline, layout: VkPipelineLayout, set: VkDescriptorSet): void {
		const vk = this.#gpu.vk;
		vk.vkCmdBindPipeline(cmd, bindPoint, pipeline);
		// Every set's binding 0 is the uniform block, dynamic: this frame's copy of it.
		vk.vkCmdBindDescriptorSets(cmd, bindPoint, layout, 0, 1, [set], 1, [this.#gpu.frame * UBO_STRIDE]);
	}

	/** The packed meshes (binding 0), the instances (binding 1) and the indices. */
	#bindMeshes(cmd: VkCommandBuffer): void {
		const vk = this.#gpu.vk;
		vk.vkCmdBindVertexBuffers(cmd, 0, 2, [this.#vertices.handle, this.#instances.handle], [0n, BigInt(this.#gpu.frame * this.#instanceData.byteLength)]);
		vk.vkCmdBindIndexBuffer(cmd, this.#indices.handle, 0n, V.VK_INDEX_TYPE_UINT32);
	}

	// -- running --------------------------------------------------------------------------------------------------------

	/** Starts (or resumes) rendering. */
	start(): void {
		if (this.#disposed) return;
		this.#running = true;
		this.#last = 0;
		this.#wake?.();
		this.#loop ??= this.#run();
	}

	/** Stops rendering until start(): the canvas keeps its last frame. */
	pause(): void {
		this.#running = false;
	}

	get running(): boolean {
		return this.#running;
	}

	/** The canvas's box may have changed. */
	resize(): void {
		this.#resized = true;
	}

	async #run(): Promise<void> {
		while (!this.#disposed) {
			if (!this.#running) {
				await new Promise<void>((ok) => (this.#wake = ok));
				this.#wake = null;
				continue;
			}
			const now = await nextFrame();
			if (this.#disposed || !this.#running) continue;
			try {
				const began = performance.now();
				await this.#render(now / 1000);
				this.#workMs += performance.now() - began;
				if (import.meta.env.DEV) {
					// For scripts (dev builds): the frame's CPU time without the wait for its slot's fence, and the frame count;
					// ?reef-stop=N stops after frame N (with ?reef-freeze, a still picture to compare).
					const w = window as unknown as { __reefCpu?: number[]; __reefFrame?: number };
					if (!this.#profileRead && !this.#profiling) {
						(w.__reefCpu ??= []).push(performance.now() - began - this.#waitMs);
						if (w.__reefCpu.length > 240) w.__reefCpu.shift();
					}
					w.__reefFrame = this.#frame;
					if (this.#frame === this.#stopAt) this.#running = false;
				}
				// Now and then, wait for the GPU to finish this very frame: the only way to know what it costs there.
				if (this.#frame % 60 === 30) {
					await this.#gpu.waitIdle();
					this.#gpuMs = performance.now() - began;
				}
			} catch (e) {
				this.#running = false;
				if (!this.#disposed) this.#options.onError?.(e instanceof Error ? e : new Error(String(e)));
				return;
			}
		}
	}


	async #render(now: number): Promise<void> {
		const gpu = this.#gpu;
		const dt = this.#freeze ? 0 : this.#last ? Math.min(now - this.#last, 0.1) : 1 / 60;
		this.#last = now;
		this.#time += dt;
		this.#frame++;

		// The canvas's box changed: give the canvas that many pixels. That is the surface's extent, so the swapchain is now
		// out of date, which the next vkAcquireNextImageKHR reports.
		if (this.#resized) {
			this.#resized = false;
			this.#sizeCanvas();
		}
		// First the frame's slot (its fence: the GPU has finished the frame that last used this slot's uniforms and
		// instances), then an image. No image: the swapchain was recreated at the surface's new extent; remake what
		// depends on it and draw the next frame.
		const waitStart = performance.now();
		const target = await gpu.beginFrame();
		this.#waitMs = performance.now() - waitStart;
		if (!target) {
			await this.#createTargets();
			return;
		}
		const t = this.#targets!;

		// The view, the uniforms, and which colonies are in it.
		// (?reef-manta=below, side or above: the camera keeps station by a manta ray, for a look at it.)
		if (this.#mantaCam) {
			const m = mantaAt(0, this.#time), side = this.#mantaCam === 'side', above = this.#mantaCam === 'above';
			const from: Vec3 = side ? [m.at[0] + 4.5, m.at[1] + 1.6, m.at[2] + 4.5] : above ? [m.at[0] + 2.6, m.at[1] + 5.2, m.at[2] + 2.0] : [m.at[0] + 1.2, m.at[1] - 4.2, m.at[2] + 0.8];
			const to: Vec3 = [m.at[0] - from[0], m.at[1] - from[1], m.at[2] - from[2]];
			this.camera.place(from, Math.atan2(to[2], to[0]), Math.atan2(to[1], Math.hypot(to[0], to[2])));
		}
		const view = this.camera.view(this.#time, now, dt);
		const projection = perspective(((t.width >= t.height ? 58 : 76) * Math.PI) / 180, t.width / t.height, NEAR, FAR);
		const look = lookAt(view.eye, add(view.eye, view.forward), view.up);
		const steady = mul(projection, look);
		// Temporal anti-aliasing: the picture is drawn a fraction of a pixel off, a different fraction each frame (a Halton
		// sequence, sixteen long), and taa.frag averages the frames.
		const halton = (i: number, base: number): number => {
			let f = 1, r = 0;
			for (; i > 0; i = Math.floor(i / base)) { f /= base; r += f * (i % base); }
			return r;
		};
		const jx = (halton((this.#frame % 16) + 1, 2) - 0.5) / t.width, jy = (halton((this.#frame % 16) + 1, 3) - 0.5) / t.height;
		projection[8] -= 2 * jx;
		projection[9] -= 2 * jy;
		const viewProj = mul(projection, look);
		this.#writeUniforms(viewProj, view.eye, dt);
		// For taa.frag: from this frame's clip space straight to last frame's (one matrix, multiplied out in double precision).
		this.#uniforms.set(mul(this.#previousViewProj, invert(viewProj)), 112);
		this.#uniforms.set([jx, jy, 1 / t.outWidth, 1 / t.outHeight], 128);
		this.#uniforms[75] = this.#historyValid ? 1 : 0;
		this.#upload(this.#ubo, this.#uniforms, UBO_STRIDE);
		this.#previousViewProj = steady;
		this.#historyValid = true;
		this.#colonies.animate(this.#time);
		// (?reef-look=wreck or arch: the camera stands off a landmark.)
		if (this.#look && landmarks[this.#look]) {
			const { from, at } = landmarks[this.#look];
			this.camera.place(from, Math.atan2(at[2] - from[2], at[0] - from[0]), Math.atan2(at[1] - from[1], Math.hypot(at[0] - from[0], at[2] - from[2])));
			this.#look = null;
		}
		const draws = this.#cull(viewProj, view.eye);

		const cmd = gpu.cmd, vk = gpu.vk, p = this.#pipes, l = this.#layouts;
		const turn = this.#turn, depth = t.depths[turn], resolved = t.resolveds[turn], sceneSet = this.#sceneSets[turn];
		this.#turn = 1 - turn;
		// (Every sixth frame: reading the results back is slow in Twilight, and the frames between show the CPU's cost.)
		this.#profiling = this.#queryPools.length > 0 && this.#frame > 30 && this.#frame % 6 === 0;
		this.#profileRead = false;
		if (this.#queryPools.length) {
			const slot = gpu.frame;
			if (this.#slotMarks[slot].length) {
				await this.#readProfile(slot);
				this.#profileRead = true;
			}
			this.#queries = this.#queryPools[slot];
			this.#marks = this.#slotMarks[slot];
			this.#marks.length = 0;
		}
		if (this.#profiling) vk.vkCmdResetQueryPool(cmd, this.#queries, 0, 16);
		const COMPUTE = V.VK_PIPELINE_BIND_POINT_COMPUTE, GRAPHICS = V.VK_PIPELINE_BIND_POINT_GRAPHICS;

		// Fish.
		this.#mark(cmd, 'start');
		// Fish: swim a step and sort themselves into the lists of what is in view; then the lists' lengths become the
		// instance counts of the indirect draws.
		vk.vkCmdFillBuffer(cmd, this.#fishCounts.handle, 0n, 0xffff_ffff_ffff_ffffn, 0);
		this.#bind(cmd, COMPUTE, p.swim, l.swim, this.#swimSet);
		vk.vkCmdDispatch(cmd, Math.ceil(this.#settings.fish / 64), 1, 1);
		this.#bind(cmd, COMPUTE, p.fishDraws, l.swim, this.#swimSet);
		vk.vkCmdDispatch(cmd, 1, 1, 1);

		this.#mark(cmd, 'fish compute');
		// Caustics: the grid of rays, folded by the waves, once for the seabed's fine pattern and once, with the long
		// waves only, for the beams in the water.
		const grid = this.#settings.causticsGrid;
		for (const [image, cells, depth, count, speed] of [[this.#caustics, grid, 0.2, 20, 1], [this.#shafts, 128, 0.42, 7, 0.6]] as const) {
			gpu.beginRendering(cmd, image.width, image.height, [{ view: image.view, image, clear: [0, 0, 0, 0] }]);
			this.#bind(cmd, GRAPHICS, p.caustics, l.globals, this.#globalsSet);
			vk.vkCmdPushConstants(cmd, l.globals, V.VK_SHADER_STAGE_VERTEX_BIT, 0, 16, new Float32Array([cells, depth, count, speed]));
			vk.vkCmdDraw(cmd, cells * cells * 6, 1, 0, 0);
			vk.vkCmdEndRendering(cmd);
			gpu.sampled(cmd, image);
		}

		this.#mark(cmd, 'caustics');
		// The moving shadows (kelp, rays, jellyfish), as they stand now. Every other frame: the swell is slow, and the map
		// keeps what was drawn into it.
		if (this.#frame % 2 === 0 || this.#kelpShadow.layout === V.VK_IMAGE_LAYOUT_UNDEFINED) {
			gpu.beginRendering(cmd, MOVING_SHADOW_SIZE, MOVING_SHADOW_SIZE, [], { image: this.#kelpShadow, clear: 1 });
			this.#bind(cmd, GRAPHICS, p.kelpShadow, l.globals, this.#globalsSet);
			this.#bindMeshes(cmd);
			for (const [range, first, count] of this.#kelpDraws) vk.vkCmdDrawIndexed(cmd, range.indexCount, count, range.firstIndex, range.vertexOffset, first);
			vk.vkCmdEndRendering(cmd);
			gpu.sampled(cmd, this.#kelpShadow);
		}

		this.#mark(cmd, 'moving shadows');
		// Depth first, for everything the colour pass draws with the reef's shader: positions only, so that the colour pass,
		// whose shading is the frame's dearest work, shades each pixel once, for the nearest surface. (It pays most for what
		// stands many layers deep, the kelp forest drawn from both sides, and the rock, the corals and the wreck in front of
		// each other and of the seabed.) Solid things are drawn with their back faces culled, as the colour pass draws them.
		gpu.beginRendering(cmd, t.width, t.height, [], { image: depth, clear: 1 });
		this.#bindMeshes(cmd);
		this.#bind(cmd, GRAPHICS, p.depthSolid, l.globals, this.#globalsSet);
		for (const [range, firstInstance, count, twoSided] of draws)
			if (!twoSided) vk.vkCmdDrawIndexed(cmd, range.indexCount, count, range.firstIndex, range.vertexOffset, firstInstance);
		this.#bind(cmd, GRAPHICS, p.depthThin, l.globals, this.#globalsSet);
		for (const [range, firstInstance, count, twoSided] of draws)
			if (twoSided) vk.vkCmdDrawIndexed(cmd, range.indexCount, count, range.firstIndex, range.vertexOffset, firstInstance);
		vk.vkCmdEndRendering(cmd);

		this.#mark(cmd, 'depth pre-pass');
		// The scene, over that depth.
		gpu.beginRendering(cmd, t.width, t.height, [{ view: t.color.view, image: t.color, clear: [0, 0, 0, 1] }], { image: depth });
		this.#bindMeshes(cmd);
		let thin = false;
		this.#bind(cmd, GRAPHICS, p.reef, l.scene, sceneSet);
		for (const [range, firstInstance, count, twoSided] of draws) {
			if (this.#skip.has(twoSided ? 'thin' : range === this.#terrainRange ? 'seabed' : 'solid')) continue;
			if (twoSided !== thin) {
				thin = twoSided;
				this.#bind(cmd, GRAPHICS, thin ? p.reefThin : p.reef, l.scene, sceneSet);
			}
			vk.vkCmdDrawIndexed(cmd, range.indexCount, count, range.firstIndex, range.vertexOffset, firstInstance);
		}
		this.#bind(cmd, GRAPHICS, p.fish, l.fish, sceneSet);
		if (!this.#skip.has('fish')) for (let list = 0; list < FISH_LISTS; list++) {
			vk.vkCmdPushConstants(cmd, l.fish, V.VK_SHADER_STAGE_VERTEX_BIT, 0, 16, new Float32Array([list, 0, 0, 0]));
			vk.vkCmdDrawIndexedIndirect(cmd, this.#fishDraws.handle, BigInt(list * 20), 1, 20);
		}
		this.#bind(cmd, GRAPHICS, p.sky, l.scene, sceneSet);
		if (!this.#skip.has('sky')) vk.vkCmdDraw(cmd, 3, 1, 0, 0);
		this.#bind(cmd, GRAPHICS, p.bubbles, l.scene, sceneSet);
		if (!this.#skip.has('bubbles')) vk.vkCmdDraw(cmd, 6, this.#settings.bubbles, 0, 0);
		this.#bind(cmd, GRAPHICS, p.snow, l.scene, sceneSet);
		if (!this.#skip.has('snow')) vk.vkCmdDraw(cmd, 6, this.#settings.snow, 0, 0);
		vk.vkCmdEndRendering(cmd);
		gpu.sampled(cmd, t.color);
		gpu.sampled(cmd, depth);

		this.#mark(cmd, 'scene');
		// Anti-aliasing: blend the new frame into the accumulated one (last frame's result, the other of the pair).
		this.#pass(cmd, resolved, p.taa, this.#taaSets[turn]);

		this.#mark(cmd, 'TAA + history');
		// The light meter: this frame's reading, blended over the last (the first time, over middle grey).
		const fresh = this.#meter.layout === V.VK_IMAGE_LAYOUT_UNDEFINED;
		gpu.beginRendering(cmd, 1, 1, [{ view: this.#meter.view, image: this.#meter, ...(fresh ? { clear: [0.6, 0.6, 0.6, 1] as [number, number, number, number] } : { load: true }) }]);
		this.#bind(cmd, GRAPHICS, p.meter, l.post, this.#meterSets[turn]);
		vk.vkCmdDraw(cmd, 3, 1, 0, 0);
		vk.vkCmdEndRendering(cmd);
		gpu.sampled(cmd, this.#meter);

		this.#mark(cmd, 'meter');
		// The light in the water, and occlusion.
		this.#pass(cmd, t.rays, p.rays, this.#raysSets[turn]);

		this.#mark(cmd, 'volumetrics + AO');
		// Bloom: down the chain, then back up, each level added to the one above.
		for (let i = 0; i < BLOOM_LEVELS; i++) {
			const source = i === 0 ? resolved : t.bloom[i - 1];
			this.#pass(cmd, t.bloom[i], p.bloom, this.#bloomSets[i === 0 && turn === 1 ? BLOOM_LEVELS + 1 : i], [1 / source.width, 1 / source.height, i === 0 ? 0 : 1, 1]);
		}
		for (let i = BLOOM_LEVELS - 1; i > 0; i--) {
			const source = t.bloom[i];
			this.#pass(cmd, t.bloom[i - 1], p.bloomAdd, this.#bloomSets[i + 1], [1 / source.width, 1 / source.height, 2, 0.85], true);
		}

		this.#mark(cmd, 'bloom');
		if (this.#settings.dof) this.#pass(cmd, t.dof, p.dof, this.#dofSets[turn]);

		this.#mark(cmd, 'depth of field');
		// To the canvas.
		// (Every pixel is written: what the image held does not matter, VK_ATTACHMENT_LOAD_OP_DONT_CARE.)
		gpu.beginRendering(cmd, gpu.swapWidth, gpu.swapHeight, [{ view: target }]);
		this.#bind(cmd, GRAPHICS, p.composite, l.post, this.#compositeSets[turn]);
		vk.vkCmdDraw(cmd, 3, 1, 0, 0);
		vk.vkCmdEndRendering(cmd);

		this.#mark(cmd, 'composite');
		await gpu.endFrame();
		this.#report(now);
	}

	// -- profiling (?reef-profile=1) ---------------------------------------------------------------------------------------
	// GPU time per pass, the Vulkan way: vkCmdWriteTimestamp between the passes of every frame into that frame slot's query
	// pool, and vkGetQueryPoolResults when the slot comes round again (its fence has signalled: no waiting). Printed to the
	// console now and then; the last frames' samples are kept on window.__reefProfile (dev builds) for scripts.
	#queries = 0n as VkQueryPool;
	#queryPools: VkQueryPool[] = [];
	#slotMarks: string[][] = [];
	#profiling = false;
	#profileRead = false;
	#marks: string[] = [];
	#samples = new Map<string, number[]>();
	#profiled = 0;

	#mark(cmd: VkCommandBuffer, name: string): void {
		if (!this.#profiling) return;
		this.#gpu.vk.vkCmdWriteTimestamp(cmd, V.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, this.#queries, this.#marks.length);
		this.#marks.push(name);
	}

	async #readProfile(slot: number): Promise<void> {
		const vk = this.#gpu.vk, marks = [...this.#slotMarks[slot]], n = marks.length;
		const data = vk.mem.alloc(n * 8);
		const result = await vk.vkGetQueryPoolResults(this.#gpu.device, this.#queryPools[slot], 0, n, n * 8, data, 8, V.VK_QUERY_RESULT_64_BIT);
		const ticks = Array.from({ length: n }, (_, i) => Number(vk.mem.u64(data + i * 8)));
		vk.mem.free(data);
		this.#slotMarks[slot].length = 0;
		if (result !== V.VK_SUCCESS) return;
		// (Twilight's timestampPeriod is 1: ticks are nanoseconds.)
		const add = (name: string, ms: number) => {
			let list = this.#samples.get(name);
			if (!list) this.#samples.set(name, (list = []));
			list.push(ms);
			if (list.length > 240) list.shift();
		};
		for (let i = 1; i < n; i++) add(marks[i], (ticks[i] - ticks[i - 1]) / 1e6);
		add('total', (ticks[n - 1] - ticks[0]) / 1e6);
		this.#profiled++;
		if (import.meta.env.DEV) (window as unknown as { __reefProfile?: unknown }).__reefProfile = Object.fromEntries(this.#samples);
		if (this.#profiled % 240 === 0) {
			const median = (l: number[]) => [...l].sort((a, b) => a - b)[l.length >> 1];
			const line = [...this.#samples].map(([name, l]) => `${name} ${median(l).toFixed(2)}`).join(' | ');
			console.info(`reef profile (ms, median of ${this.#samples.get('total')!.length} frames): ${line}`);
		}
	}

	/** A full-screen pass into `target`. */
	#pass(cmd: VkCommandBuffer, target: Image, pipeline: VkPipeline, set: VkDescriptorSet, push?: number[], add = false): void {
		const gpu = this.#gpu, vk = gpu.vk, layout = this.#layouts.post;
		gpu.beginRendering(cmd, target.width, target.height, [{ view: target.view, image: target, load: add }]);
		this.#bind(cmd, V.VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline, layout, set);
		if (push) vk.vkCmdPushConstants(cmd, layout, V.VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, new Float32Array(push));
		vk.vkCmdDraw(cmd, 3, 1, 0, 0);
		vk.vkCmdEndRendering(cmd);
		gpu.sampled(cmd, target);
	}

	#writeUniforms(viewProj: Mat4, eye: Vec3, dt: number): void {
		const u = this.#uniforms, t = this.#targets!, time = this.#time;
		u.set(viewProj, 0);
		u.set(invert(viewProj), 16);
		u.set(this.#sunMatrix(), 32);
		u.set([eye[0], eye[1], eye[2], time], 48);
		// A passing cloud now and then.
		const sunStrength = 0.86 + 0.14 * Math.sin(time * 0.07) * Math.sin(time * 0.031 + 1);
		u.set([...SUN_WATER, sunStrength], 52);
		u.set([...SUN_AIR, 0], 56);
		u.set([t.width, t.height, 1 / t.width, 1 / t.height], 60);
		// The swell: water sloshing back and forth along one axis, a long wave and a shorter one.
		const swell = 0.13 * Math.sin(time * 0.75) + 0.06 * Math.sin(time * 1.31 + 1.0);
		u.set([swell * 0.86, swell * 0.5, this.#options.quality === 'high' ? 1 : 0, dt], 64);
		u.set([this.#fishcam >= 0 ? 0.12 + 1.5 * [0.09, 0.2, 0.11, 0.17, 0.27, 0.15, 0.25, 0.1][this.#fishcam] : this.camera.focus, this.#settings.dof ? 0.14 : 0, 1, this.#frame], 68);
		u.set([this.#settings.fish, this.#settings.snow, this.#settings.bubbles, 0], 72);
		u.set([NEAR, FAR, this.#debug, this.#fishcam + 1], 76);
		for (let k = 0; k < SCHOOLS; k++) u.set(schoolTarget(k, time), 80 + k * 4);
		this.#upload(this.#ubo, u, UBO_STRIDE);
	}

	/** Copies the instances whose bounding sphere is in view into the instance buffer; returns the draws. */
	#cull(viewProj: Mat4, eye: Vec3): [MeshRange, number, number, boolean][] {
		const planes = frustumPlanes(viewProj), c = this.#colonies, out = this.#instanceData;
		const ex = eye[0], ey = eye[1], ez = eye[2];
		// (One colony's sixteen floats into the buffer, without making a view of them first: this runs for thousands.)
		const copy = (list: Float32Array, i: number, to: number): void => {
			const from = i * INSTANCE_FLOATS, at = to * INSTANCE_FLOATS;
			for (let k = 0; k < INSTANCE_FLOATS; k++) out[at + k] = list[from + k];
		};
		// Front to back, roughly: the colonies near the eye, then their far stand-ins, and the seabed last. Most of the
		// seabed is hidden under what grows on it: drawn last, the depth pre-pass rejects most of it early.
		const draws: [MeshRange, number, number, boolean][] = [], farDraws: [MeshRange, number, number, boolean][] = [];
		let at = 1, triangles = this.#terrainRange.indexCount / 3;
		const far = this.#farList;
		for (const pass of [false, true])
			for (let mesh = 0; mesh < c.fine; mesh++) {
				if (c.twoSided[mesh] !== pass) continue;
				const list = c.instances[mesh], spheres = c.spheres[mesh], first = at;
				let farCount = 0;
				for (let i = 0, n = spheres.length / 4; i < n; i++) {
					const x = spheres[i * 4], y = spheres[i * 4 + 1], z = spheres[i * 4 + 2], r = spheres[i * 4 + 3];
					// Past 48 m the water has taken everything; small colonies are lost in it sooner.
					const dx = x - ex, dy = y - ey, dz = z - ez, d = Math.sqrt(dx * dx + dy * dy + dz * dz);
					if (d > 44 + r || r < d * 0.022) continue;
					let inside = true;
					for (let k = 0; k < 24 && inside; k += 4) inside = planes[k] * x + planes[k + 1] * y + planes[k + 2] * z + planes[k + 3] >= -r * 1.2;
					if (!inside) continue;
					// Near ones go straight into the buffer; far ones wait, to follow them as one run with the coarse mesh.
					// (Kelp is all thin blades, and there is a forest of it: its stand-in takes over sooner.)
					if (d - r * 0.5 > (c.kelp[mesh] ? this.#settings.lod * 0.6 : this.#settings.lod)) far[farCount++] = i;
					else copy(list, i, at++);
				}
				if (at > first) {
					draws.push([this.#ranges[mesh], first, at - first, pass]);
					triangles += ((at - first) * this.#ranges[mesh].indexCount) / 3;
				}
				if (farCount) {
					const coarse = this.#ranges[mesh + c.fine];
					farDraws.push([coarse, at, farCount, pass]);
					triangles += (farCount * coarse.indexCount) / 3;
					for (let k = 0; k < farCount; k++) copy(list, far[k], at++);
				}
			}
		draws.push(...farDraws.filter((d) => !d[3]), [this.#terrainRange, 0, 1, false], ...farDraws.filter((d) => d[3]));
		this.#drawn = at - 1;
		// After what is drawn: what casts a moving shadow near the eye (kelp, and the rays and jellyfish), whether or not
		// it is in view, for the pass that draws this frame's shadow of it.
		this.#kelpDraws.length = 0;
		for (let mesh = 0; mesh < c.fine; mesh++) {
			if (!c.kelp[mesh]) continue;
			const list = c.instances[mesh], spheres = c.spheres[mesh], first = at;
			for (let i = 0, n = spheres.length / 4; i < n; i++) {
				const dx = spheres[i * 4] - ex, dz = spheres[i * 4 + 2] - ez;
				if (dx * dx + dz * dz > 256) continue;
				copy(list, i, at++);
			}
			if (at > first) this.#kelpDraws.push([this.#ranges[mesh + c.fine], first, at - first]);
		}
		this.#upload(this.#instances, out, out.byteLength, at * INSTANCE_FLOATS);
		// (How many fish are drawn only the GPU knows: count each as a far one.)
		this.#drawnTriangles = triangles + (this.#settings.fish * this.#fishRanges[SCHOOLS].indexCount) / 3;
		return draws;
	}

	#report(now: number): void {
		this.#fpsFrames++;
		if (!this.#fpsTime) this.#fpsTime = now;
		if (now - this.#fpsTime < 0.5) return;
		const t = this.#targets!;
		const stats: ReefStats = {
			fps: this.#fpsFrames / (now - this.#fpsTime),
			frameMs: this.#workMs / Math.max(1, this.#fpsFrames),
			gpuMs: this.#gpuMs,
			width: t.width, height: t.height, scale: this.#settings.scale,
			colonies: this.#colonies.count, drawn: this.#drawn, triangles: Math.round(this.#drawnTriangles),
			fish: this.#settings.fish,
			device: this.#gpu.vk.mode
		};
		this.#options.onStats?.(stats);
		if (import.meta.env.DEV) (window as unknown as { __reefStats?: ReefStats }).__reefStats = stats;
		this.#fpsTime = now;
		this.#fpsFrames = 0;
		this.#workMs = 0;
	}

	// -- teardown -------------------------------------------------------------------------------------------------------

	/** Stops, waits for the frame in flight, destroys every Vulkan object and the WebGPU device under them. */
	async dispose(): Promise<void> {
		if (this.#disposed) return;
		this.#disposed = true;
		this.#running = false;
		this.#wake?.();
		this.#worker?.terminate();
		this.#worker = null;
		try {
			await this.#loop;
			if (this.#queryPools.length) await this.#gpu.waitIdle();
			for (const pool of this.#queryPools) await this.#gpu.vk.vkDestroyQueryPool(this.#gpu.device, pool, null);
			await this.#gpu?.dispose();
		} catch {
			// The device may already be lost; there is nothing left to release then.
		}
		this.#device?.destroy();
		this.#device = null;
	}
}
