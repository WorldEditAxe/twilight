// Neon Rain: a Vulkan renderer in TypeScript, running in the page through Twilight (Vulkan 1.4 on WebGPU).
// The Vulkan calls are the C API's, made directly (vk/gpu.ts sets up the device and swapchain, vk/resources.ts
// makes buffers, images, descriptor sets and pipelines); this file is the renderer itself.
//
// A frame, in the order it is recorded into one command buffer:
//
//   planar     half size       the street as the wet ground sees it: the same instances, drawn for a mirrored camera
//                              (depth first, then the materials tested against it: each pixel shaded once)
//   depth      depth only      the nearest surface at every pixel, so that the next pass shades each pixel once
//   geometry   3 targets       what every pixel is made of (base colour, normal, roughness, metalness, emission),
//                              tested against the depth without writing it (so the GPU tests before it shades)
//   fog        half size       the mist: the eye ray marched through the light volume
//   lighting   HDR             clustered lights, the light volume's glow, reflections (planar on the ground, screen-space
//                              elsewhere), ambient occlusion, and the fog marched through the light volume
//   forward    HDR             what is not solid, over it: glass (windows, doors, fridges), holograms, steam, rain
//                              (reading a copy of the depth, made once, while testing against the depth itself)
//   resolve    full size       temporal anti-aliasing into the accumulated picture
//   bloom      6 levels        halved six times and added back up; a sideways smear for the anamorphic flare
//   composite  swapchain       lens (flare, chromatic aberration, vignette), exposure, filmic curve, grain
//
// Once, at the start: the signs are drawn on a canvas and packed into an atlas, the street is generated, the lights are
// sorted into a grid of cells and summed into the light volume (in a worker, while the rest loads). Nothing is downloaded
// but the code.

import {
	VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_D32_SFLOAT, VK_FORMAT_R32G32B32_SFLOAT,
	VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_USAGE_SAMPLED_BIT,
	VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
	VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
	VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
	VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, VK_PIPELINE_BIND_POINT_GRAPHICS, VK_INDEX_TYPE_UINT32, VK_CULL_MODE_BACK_BIT,
	VK_FRONT_FACE_CLOCKWISE, VK_FRONT_FACE_COUNTER_CLOCKWISE,
	type VkCommandBuffer, type VkDescriptorPool, type VkDescriptorSet, type VkDescriptorSetLayout, type VkPipeline, type VkPipelineLayout,
	type VkSampler, type VkShaderModule, type VkFormat, type VkQueryPool,
	VK_QUERY_TYPE_TIMESTAMP, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_QUERY_RESULT_64_BIT
} from '@worldeditaxe/twilight-web/vulkan';
import { loadGlslang } from '@worldeditaxe/twilight-web/glslang';
import { invert, lookAt, mul } from '@worldeditaxe/twilight-web/math';
import { FRAMES_IN_FLIGHT, Unsupported, beginFrame, createGpu, createSwapchain, destroyGpu, destroySwapchain, endFrame, submitOnce, type Gpu } from './vk/gpu';
import {
	allocateSet, beginRendering, createBuffer, createBufferWith, createDescriptorPool, createGraphicsPipeline, createImage, createPipelineLayout,
	createSampler, createSetLayout, createShaderModule, createTexture, destroyBuffer, destroyImage, imageBarrier, transition, writeSet,
	type Binding, type Buffer, type Image, type VertexBinding
} from './vk/resources';
import { shaderSource, stageOf } from './shaders';
import { AUDIT, VERTEX_BYTES } from './scene/mesh';
import { buildSignAtlas, type SignAtlas } from './scene/signs';
import { F_ALWAYS, F_GLASS, F_HOLO, F_REFLECT, INSTANCE_FLOATS, buildWorld, type World } from './scene/world';
import { GRID, VOLUME, buildLighting, type Lighting } from './scene/lights';
import type { Light } from './scene/world';
import { noiseTexture } from './scene/noise';
import { Camera } from './scene/camera';
import { Physics } from './scene/physics';
import { MOVERS, moverAt, type SoundMap, type Vec3 } from './scene/timeline';

export type Quality = 'low' | 'high';

export interface NeonStats {
	fps: number;
	/** Milliseconds of CPU work a frame takes (culling, recording, submitting). */
	cpuMs: number;
	/** Size of the scene image and of the picture, and the scene's share of the picture per axis. */
	width: number;
	height: number;
	outWidth: number;
	outHeight: number;
	scale: number;
	instances: number;
	drawn: number;
	/** Rooms drawn, of the rooms there are (each a storey's shell, or what stands in it). */
	chunks: number;
	chunkCount: number;
	triangles: number;
	lights: number;
	/** How Vulkan waits for the GPU here: 'jspi' or 'deferred'. */
	mode: string;
	device: string;
}

export interface NeonOptions {
	canvas: HTMLCanvasElement;
	quality: Quality;
	onProgress?: (stage: string, fraction: number) => void;
	onStats?: (stats: NeonStats) => void;
	/** Called once per drawn frame, after the camera has moved (the soundscape follows it). */
	onFrame?: (time: number) => void;
	/** Something made a noise: a footstep or a landing (on what), a thing struck (what kind), a splash. */
	onSound?: (type: 'step' | 'land' | 'impact' | 'splash', what: string, strength: number, at: Vec3) => void;
	onError?: (error: Error) => void;
}

interface Settings {
	/** The scene's size as a share of the picture's (per axis): fixed for the life of the demo. The picture itself is the
	 *  canvas's size times the device pixel ratio (at most 2). Nothing changes resolution while it runs. */
	scale: number;
	/** The most device pixels per CSS pixel the picture is given. */
	maxRatio: number;
	reflectionSteps: number;
	fogSteps: number;
	occlusion: boolean;
	rain: number;
	splashes: number;
	/** Skip the atlas's largest level. */
	halfAtlas: boolean;
	/** Share of the scene's size the mirrored view is drawn at. */
	planarScale: number;
}

const SETTINGS: Record<Quality, Settings> = {
	low: { scale: 1, maxRatio: 1, reflectionSteps: 8, fogSteps: 8, occlusion: false, rain: 5000, splashes: 300, halfAtlas: true, planarScale: 0.5 },
	high: { scale: 1, maxRatio: 1.5, reflectionSteps: 8, fogSteps: 10, occlusion: true, rain: 14000, splashes: 700, halfAtlas: false, planarScale: 0.4 }
};

const HDR = VK_FORMAT_R16G16B16A16_SFLOAT, DEPTH = VK_FORMAT_D32_SFLOAT, DEPTH_READ = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;
const NEAR = 0.05, FOV = (54 * Math.PI) / 180;
/** The globals (see common.glsl): up to SOLIDS boxes of shop fittings at the end, for the floor's contact shadows. */
const SOLIDS = 24, INSIDE = 16, DOORS = 96, UBO_INSIDE = 284 + SOLIDS * 8, UBO_DOORS = UBO_INSIDE + INSIDE * 8, UBO_SHADOW = UBO_DOORS + DOORS * 4;
/** The shadow atlas: a square of tiles, each the shadow map of one room's main lamp (the lamp's view straight down).
 *  A tile is drawn when the camera comes near its lamp and kept (rooms do not move); one tile a frame at most. */
const SHADOW = { lamps: 640, tile: 768, side: 4, near: 0.45, reach: 26, refresh: 24 } as const;
/** The most instances one shadow map is drawn from. */
const SHADOW_INSTANCES = 6000;
const UBO_FLOATS = UBO_SHADOW + SHADOW.lamps * 4;

/** The day, as a loop of 300 seconds that starts at night: [when (0..1), sky light r g b, lamps and signs, exposure, fog per metre, rain]. */
export const DAY_LENGTH = 300;
export const PHASES = ['Night', 'Blue hour', 'Rainy day', 'Dusk'] as const;
const PHASE_STARTS = [0, 0.4, 0.52, 0.8];
const DAY_KEYS: number[][] = [
	[0.0, 0, 0, 0, 1, 3.2, 0.009, 1],
	[0.36, 0, 0, 0, 1, 3.2, 0.009, 0.8],
	[0.45, 0.07, 0.12, 0.3, 1, 2.6, 0.012, 0.5],            // the blue hour before dawn
	[0.5, 0.5, 0.62, 0.9, 0.8, 1.5, 0.014, 0.7],
	[0.56, 1.7, 1.85, 2.0, 0.55, 0.95, 0.011, 1.2],         // a wet grey day
	[0.76, 1.7, 1.85, 2.0, 0.55, 0.95, 0.011, 1.3],
	[0.84, 0.75, 0.5, 0.42, 0.9, 1.6, 0.012, 1],            // dusk: the lamps come on
	[0.92, 0.12, 0.08, 0.14, 1, 2.8, 0.01, 1],
	[1.0, 0, 0, 0, 1, 3.2, 0.009, 1]
];
/** The day's numbers at `d` (0..1), interpolated between the keys. */
function dayAt(d: number): number[] {
	let i = 0;
	while (i < DAY_KEYS.length - 2 && DAY_KEYS[i + 1][0] <= d) i++;
	const a = DAY_KEYS[i], b = DAY_KEYS[i + 1];
	let t = Math.min(1, Math.max(0, (d - a[0]) / (b[0] - a[0])));
	t = t * t * (3 - 2 * t);
	return a.map((v, k) => v + (b[k] - v) * t);
}
const BLOOM_LEVELS = 6;
/** The passes a frame is timed by, when profiling. */
export const PASSES = ['planar', 'depth', 'geometry', 'fog', 'lighting', 'forward', 'resolve', 'bloom', 'composite'] as const;
const STEAM_PER_VENT = 26;
/** The frustum planes culling uses: the rows of the view-projection matrix and their signs (left, right, bottom, top, near). */
const PLANE_ROWS = [[0, 1], [0, -1], [1, 1], [1, -1], [2, -1]] as const;
const BOTH = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, FRAG = VK_SHADER_STAGE_FRAGMENT_BIT;
const textures = (n: number, stages: number = FRAG): Binding[] => Array.from({ length: n }, (_, binding) => ({ binding, kind: 'texture' as const, stages }));

const MESH_VERTEX: VertexBinding = {
	stride: VERTEX_BYTES,
	attributes: [
		{ location: 0, format: VK_FORMAT_R32G32B32_SFLOAT, offset: 0 }, { location: 1, format: VK_FORMAT_R32G32B32_SFLOAT, offset: 12 },
		{ location: 2, format: VK_FORMAT_R32G32_SFLOAT, offset: 24 }, { location: 3, format: VK_FORMAT_R8G8B8A8_UNORM, offset: 32 },
		{ location: 4, format: VK_FORMAT_R8G8B8A8_UNORM, offset: 36 }
	]
};
const INSTANCE_VERTEX: VertexBinding = {
	stride: INSTANCE_FLOATS * 4, perInstance: true,
	attributes: [5, 6, 7, 8, 9].map((location, i) => ({ location, format: VK_FORMAT_R32G32B32A32_SFLOAT, offset: i * 16 }))
};
const STEAM_VERTEX: VertexBinding = { stride: 16, perInstance: true, attributes: [{ location: 0, format: VK_FORMAT_R32G32B32A32_SFLOAT, offset: 0 }] };

/** The next animation frame; or half a second, in a tab the browser has stopped animating. */
const nextFrame = (): Promise<number> => new Promise((ok) => {
	const timer = setTimeout(() => ok(performance.now()), 500);
	requestAnimationFrame((now) => { clearTimeout(timer); ok(now); });
});
const breathe = (): Promise<void> => new Promise((ok) => setTimeout(ok, 0));

/** The lights' grid and volumes (scene/lights.ts), computed in a worker; where there is no worker to be had, here. */
function lightingOf(lights: Light[]): Promise<Lighting> {
	let worker: Worker;
	try {
		worker = new Worker(new URL('./scene/lights.worker.ts', import.meta.url), { type: 'module' });
	} catch {
		return buildLighting(lights, breathe);
	}
	return new Promise<Lighting>((ok) => {
		worker.onmessage = (event: MessageEvent<Lighting>) => { worker.terminate(); ok(event.data); };
		worker.onerror = (event) => { event.preventDefault(); worker.terminate(); ok(buildLighting(lights, breathe)); };
		worker.postMessage(lights);
	});
}

/** Where a mesh lies in the shared vertex and index buffers. */
interface Range { firstIndex: number; indexCount: number; vertexOffset: number }
/** A run of instances of one mesh in the frame's instance buffer. */
interface Batch { mesh: number; first: number; count: number }

/** The images whose size follows the canvas. */
interface Targets {
	width: number; height: number; outWidth: number; outHeight: number; planarWidth: number; planarHeight: number;
	albedo: Image; normal: Image; emissive: Image; depth: Image;
	/** The depth as it is after the geometry pass, copied once for what is drawn over the scene: it tests against the
	 *  depth and reads it too, and an image cannot be both at once on WebGPU (Twilight would copy it for every pipeline). */
	depthCopy: Image;
	planar: Image; planarDepth: Image;
	hdr: Image;
	/** The mist, at half size. */
	mist: Image;
	/** The accumulated picture: one is written while the other is read as last frame's. */
	resolved: [Image, Image];
	bloom: Image[];
	streak: [Image, Image];
}

/** Why the demo cannot run here, or null (a first check before anything is loaded). */
export function unsupported(): string | null {
	return typeof navigator !== 'undefined' && 'gpu' in navigator ? null : 'This browser has no WebGPU.';
}

export class NeonRain {
	readonly #options: NeonOptions;
	readonly #settings: Settings;
	readonly #canvas: HTMLCanvasElement;
	#gpu!: Gpu;
	#world!: World;
	readonly camera = new Camera();
	readonly physics = new Physics();
	/** The last four splashes kicked up (x, y, z, when): the rain's splash sprites gather there for half a second. */
	#bursts = new Float32Array(16).fill(-100);
	#burst = 0;

	// Geometry.
	#ranges: Range[] = [];
	#vertices!: Buffer;
	#indices!: Buffer;
	#instances: Buffer[] = [];
	#instanceData!: Float32Array;
	#spheres!: Float32Array;
	#steam!: Buffer;
	#steamCount = 0;
	#uniforms: Buffer[] = [];
	readonly #ubo = new Float32Array(UBO_FLOATS);
	#solidsSet = false;
	#cells!: Buffer;
	#lights!: Buffer;
	#ambient: Vec3 = [0, 0, 0];

	// Images that do not depend on the canvas.
	#noise!: Image;
	#atlas!: Image;
	#fog!: Image;
	#fogFar!: Image;
	#samplers!: { repeat: VkSampler; aniso: VkSampler; clamp: VkSampler; nearest: VkSampler };

	#modules: VkShaderModule[] = [];
	#setLayouts: Record<string, VkDescriptorSetLayout> = {};
	#layouts: Record<string, VkPipelineLayout> = {};
	#pipelines: Record<string, VkPipeline> = {};
	#pool: VkDescriptorPool | null = null;
	#globals: VkDescriptorSet[] = [];
	#sets!: {
		scene: VkDescriptorSet; lighting: VkDescriptorSet[]; forward: VkDescriptorSet[]; fog: VkDescriptorSet; taa: VkDescriptorSet[];
		bloomFirst: VkDescriptorSet[]; bloom: VkDescriptorSet[]; streak: VkDescriptorSet[]; composite: VkDescriptorSet[];
	};
	#targets: Targets | null = null;

	// The frame's draw lists.
	#main: Batch[] = [];
	#mirror: Batch[] = [];
	#holo: Batch[] = [];
	#glass: Batch[] = [];
	/** Meshes whose material discards pixels (paint on the road): not in the depth pre-pass. */
	#cutout = new Set<number>();
	#counts!: Uint32Array;
	#choice!: Int32Array;
	/** Scratch for culling: each mesh's run in the instance buffer, the frustum's planes, and the meshes' culling
	 *  numbers in flat arrays (smallest size worth drawing per metre away, the distance its coarse mesh takes over, the
	 *  coarse mesh or -1). */
	#starts!: Uint32Array;
	readonly #planes = new Float64Array(20);
	#minSize!: Float64Array;
	#lodDistance!: Float64Array;
	#coarse!: Int32Array;

	// Time and control.
	time = 0;
	#frameNumber = 0;
	#last = 0;
	#running = false;
	#disposed = false;
	#loop: Promise<void> | null = null;
	#resized = true;
	#historyValid = false;
	#previousViewProj: Float32Array = new Float32Array(16);
	#fpsTime = 0;
	#fpsFrames = 0;
	#cpuMs = 0;
	#drawn = 0;
	#drawnTriangles = 0;
	#chunksDrawn = 0;
	#debug = 0;
	#frozen = false;
	#ratio = 0;
	// Profiling (development only, ?neon-profile): GPU timestamps between the passes.
	#profiling = false;
	#queryPool: VkQueryPool | null = null;
	#timestampPeriod = 1;
	readonly #passMs = new Float64Array(PASSES.length);
	#passSamples = 0;
	/** Per frame in flight: whether its range of the query pool holds a frame's stamps not yet read. */
	readonly #stamped = [false, false, false, false];
	/** Every frame's pass times and CPU time (development: medians for the profile). */
	#passLog: number[][] = [];
	/** (per frame: all of it, waiting in beginFrame, recording, submitting and presenting) */
	#cpuLog: number[][] = [];
	/** Development (?neon-stop=N): stop drawing after N frames, for screenshots that are the same frame every time. */
	#stopAt = 0;
	#exposure = 0;
	/** The time of day, 0..1 (0: night), and whether it runs by itself. */
	day = 0;
	dayAuto = true;
	#doorOpen: number[] = [];
	/** Scratch: the interiors, nearest the camera first; which chunks of the street are drawn this frame. */
	#nearest: number[] = [];
	#chunkSeen!: Uint8Array;
	/** The instances in runs: [first, count, chunk or -1] (what belongs to no chunk is always a candidate). */
	#runs: number[][] = [];
	/** The shadow atlas, the lamps that cast shadows, and per tile of the atlas: whose map it holds (-1: nobody's) and the
	 *  frame it was drawn in. `#shadowTable`: per lamp, where its map is (the globals' shadowOf). */
	#shadowAtlas!: Image;
	#shadowLamps: Light[] = [];
	readonly #shadowTiles: { lamp: number; drawn: number }[] = Array.from({ length: SHADOW.side * SHADOW.side }, () => ({ lamp: -1, drawn: 0 }));
	readonly #shadowTable = new Float32Array(SHADOW.lamps * 4);
	/** This frame's map to draw: the tile, the lamp, the tangent of half its angle, and its instances' batches. */
	#shadowJob: { tile: number; lamp: number; tan: number; batches: Batch[] } | null = null;
	/** (for measuring) how many shadow maps have been drawn, and how many lamps cast shadows. */
	shadowsDrawn = 0;
	get shadowLamps(): number { return this.#shadowLamps.length; }
	/** The last frame intervals in milliseconds (a ring), for measuring. */
	readonly frameTimes = new Float32Array(2048);
	/** (development, profiling: when each loading stage began, in ms from the start) */
	readonly loadTimes: [string, number][] = [];
	frameCount = 0;

	private constructor(options: NeonOptions) {
		this.#options = options;
		this.#settings = SETTINGS[options.quality];
		this.#canvas = options.canvas;
		// For screenshots: ?neon-t=40 starts the film there, ?neon-cam=x,y,z,yaw,pitch places a free camera.
		const query = new URLSearchParams(import.meta.env.DEV ? location.search : '');
		this.time = Number(query.get('neon-t') ?? 0) || 0;
		this.#debug = Number(query.get('neon-debug')) || 0;
		this.#frozen = query.has('neon-freeze');
		this.#profiling = query.has('neon-profile');
		// (development: ?neon-audit counts what the builders make that would read as a primitive; see scene/mesh.ts)
		AUDIT.on = query.has('neon-audit');
		this.#stopAt = Number(query.get('neon-stop')) || 0;
		this.#exposure = Number(query.get('neon-exposure')) || 0;
		this.day = Number(query.get('neon-day')) || 0;
		if (query.has('neon-day')) this.dayAuto = false;
		// (development: ?neon-cam=arcade and the like put the camera at a view worth checking)
		const VIEWS: Record<string, number[]> = {
			arcade: [6.4, 1.6, -18.6, -1.2, -0.08], pachinko: [7.0, 1.4, -16.4, 3.1416, -0.05], konbini: [4.25, 1.7, 19.4, 0.12, -0.12], labels: [4.55, 1.25, 16.2, 1.35, -0.25],
			fridges: [7.6, 1.65, 15.5, 1.4, -0.05], shadows: [3.9, 1.8, 18.6, 0.5, -0.35], ramen: [-4.2, 1.7, 21.3, -0.45, -0.12], glass: [-0.6, 1.7, 12.2, 1.2, 0.02],
			neighbour: [-0.6, 1.7, 61.5, 1.25, 0.0], walls: [9.3, 1.6, 12.0, 2.6, -0.1], grazing: [1.5, 1.6, 9.6, 2.82, 0.0]
		};
		const cam = VIEWS[query.get('neon-cam') ?? ''] ?? query.get('neon-cam')?.split(',').map(Number);
		if (cam && cam.length >= 3) this.camera.place([cam[0], cam[1], cam[2]], cam[3] || 0, cam[4] || 0);
	}

	static async create(options: NeonOptions): Promise<NeonRain> {
		const demo = new NeonRain(options);
		try {
			await demo.#init();
		} catch (e) {
			await demo.dispose();
			throw e;
		}
		return demo;
	}

	/** Where things that sound are, for the soundscape. */
	get sound(): SoundMap { return this.#world.sound; }
	get mode(): string { return this.#gpu?.mode ?? ''; }

	// -- loading ----------------------------------------------------------------------------------------------------------

	async #init(): Promise<void> {
		const report = this.#options.onProgress ?? (() => {});
		const t0 = performance.now();
		const progress = (stage: string, fraction: number) => { if (this.#profiling) this.loadTimes.push([stage, performance.now() - t0]); report(stage, fraction); };
		const s = this.#settings;

		progress('Loading Twilight (Vulkan on WebGPU)', 0.02);
		const [out] = this.#outputSize();
		this.#canvas.width = out[0];
		this.#canvas.height = out[1];
		const gpu = (this.#gpu = await createGpu(this.#canvas));
		await createSwapchain(gpu);

		// Shaders: GLSL to SPIR-V in the page (glslang), then vkCreateShaderModule; Twilight turns the SPIR-V into WGSL.
		progress('Compiling shaders', 0.08);
		const glslang = await loadGlslang();
		const shader: Record<string, VkShaderModule> = {};
		const jobs: [string, string, string[]][] = ['fullscreen.vert', 'mesh.vert', 'gbuffer.frag', 'planar.frag', 'depth.frag', 'fog.frag', 'lighting.frag', 'holo.frag', 'glass.frag', 'rain.vert',
			'rain.frag', 'steam.vert', 'steam.frag', 'taa.frag', 'bloom.frag', 'composite.frag', 'planardepth.frag'].map((f) => [f, f, []]);
		jobs.push(['mesh.vert:planar', 'mesh.vert', ['PLANAR']], ['mesh.vert:shadow', 'mesh.vert', ['SHADOW']]);
		for (let i = 0; i < jobs.length; i++) {
			const [name, file, defines] = jobs[i];
			progress(`Compiling shaders: ${file}`, 0.08 + (0.14 * i) / jobs.length);
			await breathe();
			let words: Uint32Array;
			try {
				words = glslang.compileGLSL(shaderSource(file, defines), stageOf(file));
			} catch (e) {
				throw new Error(`${file}: ${e instanceof Error ? e.message : String(e)}`);
			}
			shader[name] = await createShaderModule(gpu, words);
			this.#modules.push(shader[name]);
		}

		// The world.
		progress('Painting the signs', 0.24);
		await breathe();
		const atlas = buildSignAtlas();
		progress('Building the street', 0.36);
		await breathe();
		const world = (this.#world = buildWorld(atlas));
		this.camera.colliders = world.colliders;
		this.#setUpPhysics(world);
		world.meshes.forEach((entry, id) => {
			const bytes = new Uint8Array(entry.mesh.vertices);
			for (let v = 38; v < bytes.length; v += VERTEX_BYTES) if (bytes[v] === 14) { this.#cutout.add(id); break; }
		});
		progress('Switching on the lights', 0.46);
		// (summed in a worker while the street goes up to the GPU and the pipelines are built; awaited where it is needed)
		// (the lamps that cast shadows are numbered: the lighting pass finds a lamp's shadow map by its number)
		this.#shadowLamps = world.lights.filter((l) => l.shadow && l.box).slice(0, SHADOW.lamps);
		this.#shadowLamps.forEach((l, i) => { l.shadowId = i; });
		const lightingReady = lightingOf(world.lights).then((l) => { if (this.#profiling) this.loadTimes.push(['(lights ready)', performance.now() - t0]); return l; });

		progress('Uploading to the GPU', 0.6);
		await breathe();
		// All meshes share one vertex buffer and one index buffer.
		let vertexBytes = 0, indexCount = 0;
		for (const m of world.meshes) { vertexBytes += m.mesh.vertices.byteLength; indexCount += m.mesh.indices.length; }
		const vertexData = new Uint8Array(vertexBytes), indexData = new Uint32Array(indexCount);
		let vertexAt = 0, indexAt = 0;
		for (const m of world.meshes) {
			vertexData.set(new Uint8Array(m.mesh.vertices), vertexAt);
			indexData.set(m.mesh.indices, indexAt);
			this.#ranges.push({ firstIndex: indexAt, indexCount: m.mesh.indices.length, vertexOffset: vertexAt / VERTEX_BYTES });
			vertexAt += m.mesh.vertices.byteLength;
			indexAt += m.mesh.indices.length;
		}
		this.#vertices = await createBufferWith(gpu, vertexData, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
		this.#indices = await createBufferWith(gpu, indexData, VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
		// Per frame in flight: the instances that pass culling (the view's, the mirror's, the holograms'), and the globals.
		this.#instanceData = new Float32Array((world.count * 2 + SHADOW_INSTANCES) * INSTANCE_FLOATS);          // (each instance is in at most two of the lists; then what one shadow map is drawn from)
		for (let i = 0; i < FRAMES_IN_FLIGHT; i++) {
			this.#instances.push(await createBuffer(gpu, this.#instanceData.byteLength, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, true));
			this.#uniforms.push(await createBuffer(gpu, UBO_FLOATS * 4, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true));
		}
		this.#boundingSpheres();
		this.#counts = new Uint32Array(world.meshes.length);
		this.#starts = new Uint32Array(world.meshes.length);
		this.#choice = new Int32Array(world.count);
		// The instances as runs: each chunk's, and what lies between two chunks (the street itself).
		this.#chunkSeen = new Uint8Array(world.chunks.length);
		let next = 0;
		[...world.chunks.keys()].sort((a, b) => world.chunks[a].first - world.chunks[b].first).forEach((c) => {
			const k = world.chunks[c];
			if (k.first > next) this.#runs.push([next, k.first - next, -1]);
			if (k.count) this.#runs.push([k.first, k.count, c]);
			next = k.first + k.count;
		});
		if (next < world.count) this.#runs.push([next, world.count - next, -1]);
		this.#minSize = Float64Array.from(world.meshes, (e) => e.minSize);
		this.#lodDistance = Float64Array.from(world.meshes, (e) => e.lodDistance);
		this.#coarse = Int32Array.from(world.meshes, (e) => e.coarse);
		// Steam: a few dozen puffs per vent.
		const steam = new Float32Array(Math.max(1, world.vents.length) * STEAM_PER_VENT * 4);
		world.vents.forEach((v, i) => { for (let k = 0; k < STEAM_PER_VENT; k++) steam.set([v[0], v[1], v[2], i * STEAM_PER_VENT + k], (i * STEAM_PER_VENT + k) * 4); });
		this.#steamCount = world.vents.length * STEAM_PER_VENT;
		this.#steam = await createBufferWith(gpu, steam, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);

		progress('Uploading textures', 0.68);
		const noise = noiseTexture();
		this.physics.noise = noise[0];
		this.#noise = await createTexture(gpu, { width: 256, height: 256, format: VK_FORMAT_R8G8B8A8_UNORM }, noise);
		// (the shadow atlas: empty, which reads as nothing in any lamp's way)
		const atlasSide = SHADOW.tile * SHADOW.side;
		this.#shadowAtlas = await createImage(gpu, { width: atlasSide, height: atlasSide, format: DEPTH, usage: VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, aspect: VK_IMAGE_ASPECT_DEPTH_BIT });
		await submitOnce(gpu, (cmd) => transition(gpu, cmd, this.#shadowAtlas, DEPTH_READ));
		await this.#uploadAtlas(atlas, s.halfAtlas ? 1 : 0);
		if (this.#profiling) this.loadTimes.push(['(atlas uploaded)', performance.now() - t0]);
		this.#samplers = {
			repeat: await createSampler(gpu, { repeat: true, mips: true, anisotropy: 4 }),
			aniso: await createSampler(gpu, { mips: true, anisotropy: 8 }),
			clamp: await createSampler(gpu),
			nearest: await createSampler(gpu, { nearest: true })
		};

		if (this.#profiling && gpu.mode === 'jspi' && new URLSearchParams(location.search).get('neon-profile') !== 'cpu') {
			// (timestamps are read back with a wait in the middle of nothing: fine with JSPI, not offered without)
			const pool = gpu.vk.out<VkQueryPool>(), properties = gpu.vk.out();
			gpu.vk.check(await gpu.vk.vkCreateQueryPool(gpu.device, { queryType: VK_QUERY_TYPE_TIMESTAMP, queryCount: (PASSES.length + 1) * FRAMES_IN_FLIGHT }, null, pool));
			await gpu.vk.vkGetPhysicalDeviceProperties(gpu.physicalDevice, properties);
			this.#queryPool = pool.value;
			this.#timestampPeriod = Number(properties.value.limits.timestampPeriod) || 1;
		}
		progress('Building pipelines', 0.8);
		await this.#createPipelines(shader);
		// The lights: their grid and lists, and the light volumes.
		if (this.#profiling) this.loadTimes.push(['(pipelines built)', performance.now() - t0]);
		const lighting = await lightingReady;
		this.#ambient = lighting.ambient;
		this.#cells = await createBufferWith(gpu, lighting.cells, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
		this.#lights = await createBufferWith(gpu, lighting.lights, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
		const [vx, vy, vz] = VOLUME.dims;
		this.#fog = await createTexture(gpu, { width: vx, height: vy, depth: vz, format: HDR }, [lighting.full]);
		this.#fogFar = await createTexture(gpu, { width: vx, height: vy, depth: vz, format: HDR }, [lighting.far]);
		const { repeat, aniso, clamp } = this.#samplers;
		await writeSet(gpu, this.#sets.scene, [
			{ binding: 0, view: this.#noise.view, sampler: repeat }, { binding: 1, view: this.#atlas.view, sampler: aniso },
			{ binding: 2, view: this.#fogFar.view, sampler: clamp }, { binding: 3, view: this.#fog.view, sampler: clamp }
		]);
		await this.#createTargets();
		console.info(`Neon Rain: ${world.count} instances of ${world.meshes.length} meshes (${Math.round(world.triangles / 1000)}k triangles), ${world.lights.length} lights, ${atlas.signs.length} signs; Vulkan waits: ${gpu.mode}`);
		if (import.meta.env.DEV) console.info('rooms ' + JSON.stringify(world.rooms.map((r) => [r.kind, r.min.map(Math.round), r.max.map(Math.round)])) + ' doors ' + JSON.stringify(world.doors.map((d) => d.pos.map(Math.round))));
		progress('Ready', 1);
	}

	/** The picture's size in device pixels, within the quality's budget; and the canvas's size in CSS pixels. */
	#outputSize(): [[number, number], [number, number]] {
		const cssWidth = Math.max(16, this.#canvas.clientWidth || 1280), cssHeight = Math.max(16, this.#canvas.clientHeight || 720);
		// (read once: the picture's size per CSS pixel never changes while the demo runs)
		const ratio = (this.#ratio ||= Math.min(devicePixelRatio || 1, this.#settings.maxRatio));
		const w = cssWidth * ratio, h = cssHeight * ratio;
		return [[Math.max(16, Math.round(w) & ~1), Math.max(16, Math.round(h) & ~1)], [cssWidth, cssHeight]];
	}

	/** The atlas goes up in strips through one small staging buffer, rather than through one of 130 MB. */
	async #uploadAtlas(atlas: SignAtlas, firstLevel: number): Promise<void> {
		const gpu = this.#gpu, vk = gpu.vk;
		const levels = atlas.levels.slice(firstLevel), width = atlas.width >> firstLevel, height = atlas.height >> firstLevel;
		const image = (this.#atlas = await createImage(gpu, {
			width, height, format: VK_FORMAT_R8G8B8A8_SRGB, usage: VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, mipLevels: levels.length
		}));
		const STRIP = 512;
		const staging = await createBuffer(gpu, width * STRIP * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
		await submitOnce(gpu, (cmd) => transition(gpu, cmd, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL));
		for (let level = 0; level < levels.length; level++) {
			const w = width >> level, h = height >> level;
			for (let y = 0; y < h; y += STRIP) {
				const rows = Math.min(STRIP, h - y);
				vk.mem.write(staging.mapped, levels[level].subarray(y * w * 4, (y + rows) * w * 4));
				await submitOnce(gpu, (cmd) => vk.vkCmdCopyBufferToImage(cmd, staging.handle, image.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, [{
					bufferOffset: 0n, bufferRowLength: 0, bufferImageHeight: 0,
					imageSubresource: { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, mipLevel: level, baseArrayLayer: 0, layerCount: 1 },
					imageOffset: { x: 0, y, z: 0 }, imageExtent: { width: w, height: rows, depth: 1 }
				}]));
			}
		}
		await submitOnce(gpu, (cmd) => transition(gpu, cmd, image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
		await destroyBuffer(gpu, staging);
	}

	/** The walker's world and the loose things in it, from the street as built. */
	#setUpPhysics(world: World): void {
		const physics = this.physics, sound = this.#options.onSound;
		physics.statics = [...world.colliders, ...world.solids];
		physics.ramps = world.ramps;
		physics.rooms = world.rooms;
		physics.metal = world.metal;
		physics.grates = world.grates;
		physics.out = world.instances;
		physics.stride = INSTANCE_FLOATS;
		for (const seed of world.bodies) {
			// The moments of inertia: a solid box's about its own axes, or a solid ball's.
			const [x, y, z] = seed.half, m = seed.mass;
			const inertia: Vec3 = seed.shape === 'ball' ? [0.4 * m * seed.radius ** 2, 0.4 * m * seed.radius ** 2, 0.4 * m * seed.radius ** 2]
				: [(m / 3) * (y * y + z * z), (m / 3) * (x * x + z * z), (m / 3) * (x * x + y * y)];
			physics.bodies.push({ ...seed, invInertia: [1 / inertia[0], 1 / inertia[1], 1 / inertia[2]], vel: [0, 0, 0], spin: [0, 0, 0], asleep: true, still: 0, quiet: 1 });
		}
		physics.events = {
			step: (surface, strength, at) => sound?.('step', surface, strength, at),
			land: (surface, strength, at) => sound?.('land', surface, strength, at),
			impact: (what, at, strength) => sound?.('impact', what, strength, at),
			// (seen only: it is heard as part of the step, a step on 'puddle' being a splash)
			splash: (at) => {
				this.#bursts.set([at[0], at[1], at[2], this.time], this.#burst * 4);
				this.#burst = (this.#burst + 1) % 4;
			}
		};
		this.camera.physics = physics;
	}

	/** Each instance's bounding sphere in the world (x, y, z, radius), for culling. */
	#boundingSpheres(): void {
		const world = this.#world, data = world.instances;
		this.#spheres = new Float32Array(world.count * 4);
		for (let i = 0; i < world.count; i++) {
			const o = i * INSTANCE_FLOATS, m = world.meshes[world.instanceMesh[i]].mesh, c = m.center;
			let scale = 0;
			for (let k = 0; k < 3; k++) scale = Math.max(scale, Math.hypot(data[o + k], data[o + 4 + k], data[o + 8 + k]));
			for (let r = 0; r < 3; r++) this.#spheres[i * 4 + r] = data[o + r * 4] * c[0] + data[o + r * 4 + 1] * c[1] + data[o + r * 4 + 2] * c[2] + data[o + r * 4 + 3];
			this.#spheres[i * 4 + 3] = m.radius * scale;
		}
	}

	async #createPipelines(shader: Record<string, VkShaderModule>): Promise<void> {
		const gpu = this.#gpu;
		const L = this.#setLayouts;
		L.globals = await createSetLayout(gpu, [{ binding: 0, kind: 'uniform', stages: BOTH }]);
		L.scene = await createSetLayout(gpu, textures(4));
		L.lighting = await createSetLayout(gpu, [...textures(9), { binding: 9, kind: 'storage', stages: FRAG }, { binding: 10, kind: 'storage', stages: FRAG }, { binding: 11, kind: 'texture', stages: FRAG }, { binding: 12, kind: 'texture', stages: FRAG }]);
		L.forward = await createSetLayout(gpu, [...textures(5, BOTH), { binding: 5, kind: 'storage', stages: FRAG }, { binding: 6, kind: 'storage', stages: FRAG }]);
		L.taa = await createSetLayout(gpu, textures(3));
		L.single = await createSetLayout(gpu, textures(1));
		const P = this.#layouts;
		for (const name of ['scene', 'lighting', 'forward', 'taa']) P[name] = await createPipelineLayout(gpu, [L.globals, L[name]]);
		P.composite = P.taa;
		P.shadow = await createPipelineLayout(gpu, [L.globals, L.scene], { stages: VK_SHADER_STAGE_VERTEX_BIT, size: 64 });
		P.bloom = await createPipelineLayout(gpu, [L.globals, L.single], { stages: FRAG, size: 16 });

		const mesh = [MESH_VERTEX, INSTANCE_VERTEX];
		const format = gpu.swapchain!.format;
		const pipes = this.#pipelines;
		// (Counter-clockwise is the front, as the meshes are wound; the mirrored view turns every triangle over.)
		pipes.gbuffer = await createGraphicsPipeline(gpu, {
			layout: P.scene, vertex: shader['mesh.vert'], fragment: shader['gbuffer.frag'], colorFormats: [VK_FORMAT_R8G8B8A8_UNORM, HDR, HDR],
			depthFormat: DEPTH, cullMode: VK_CULL_MODE_BACK_BIT, frontFace: VK_FRONT_FACE_COUNTER_CLOCKWISE, vertexBindings: mesh
		});
		// The same, for what the depth pre-pass has already laid down: the depth test alone decides (equal passes), and
		// nothing is written, so that the material shader (which may discard) does not keep the GPU from testing first.
		pipes.gbufferTested = await createGraphicsPipeline(gpu, {
			layout: P.scene, vertex: shader['mesh.vert'], fragment: shader['gbuffer.frag'], colorFormats: [VK_FORMAT_R8G8B8A8_UNORM, HDR, HDR],
			depthFormat: DEPTH, depthWrite: false, cullMode: VK_CULL_MODE_BACK_BIT, frontFace: VK_FRONT_FACE_COUNTER_CLOCKWISE, vertexBindings: mesh
		});
		// Depth only, first: the same vertices, no colour (see depth.frag).
		pipes.depth = await createGraphicsPipeline(gpu, {
			layout: P.scene, vertex: shader['mesh.vert'], fragment: shader['depth.frag'], colorFormats: [],
			depthFormat: DEPTH, cullMode: VK_CULL_MODE_BACK_BIT, frontFace: VK_FRONT_FACE_COUNTER_CLOCKWISE, vertexBindings: mesh
		});
		// A lamp's shadow map: depth only, from the lamp (both faces of everything: a room's walls face inwards).
		pipes.shadow = await createGraphicsPipeline(gpu, { layout: P.shadow, vertex: shader['mesh.vert:shadow'], fragment: shader['depth.frag'], colorFormats: [], depthFormat: DEPTH, vertexBindings: mesh });
		pipes.planar = await createGraphicsPipeline(gpu, {
			layout: P.scene, vertex: shader['mesh.vert:planar'], fragment: shader['planar.frag'], colorFormats: [HDR],
			depthFormat: DEPTH, cullMode: VK_CULL_MODE_BACK_BIT, frontFace: VK_FRONT_FACE_CLOCKWISE, vertexBindings: mesh
		});
		// The mirrored view the same way: depth first, then the materials tested against it (nothing written).
		pipes.planarDepth = await createGraphicsPipeline(gpu, {
			layout: P.scene, vertex: shader['mesh.vert:planar'], fragment: shader['planardepth.frag'], colorFormats: [],
			depthFormat: DEPTH, cullMode: VK_CULL_MODE_BACK_BIT, frontFace: VK_FRONT_FACE_CLOCKWISE, vertexBindings: mesh
		});
		pipes.planarTested = await createGraphicsPipeline(gpu, {
			layout: P.scene, vertex: shader['mesh.vert:planar'], fragment: shader['planar.frag'], colorFormats: [HDR],
			depthFormat: DEPTH, depthWrite: false, cullMode: VK_CULL_MODE_BACK_BIT, frontFace: VK_FRONT_FACE_CLOCKWISE, vertexBindings: mesh
		});
		pipes.fog = await createGraphicsPipeline(gpu, { layout: P.taa, vertex: shader['fullscreen.vert'], fragment: shader['fog.frag'], colorFormats: [HDR] });
		pipes.lighting = await createGraphicsPipeline(gpu, { layout: P.lighting, vertex: shader['fullscreen.vert'], fragment: shader['lighting.frag'], colorFormats: [HDR] });
		pipes.holo = await createGraphicsPipeline(gpu, { layout: P.forward, vertex: shader['mesh.vert'], fragment: shader['holo.frag'], colorFormats: [HDR], depthFormat: DEPTH, depthWrite: false, blend: 'premultiplied', vertexBindings: mesh });
		pipes.glass = await createGraphicsPipeline(gpu, { layout: P.forward, vertex: shader['mesh.vert'], fragment: shader['glass.frag'], colorFormats: [HDR], depthFormat: DEPTH, depthWrite: false, blend: 'premultiplied', vertexBindings: mesh });
		pipes.rain = await createGraphicsPipeline(gpu, { layout: P.forward, vertex: shader['rain.vert'], fragment: shader['rain.frag'], colorFormats: [HDR], depthFormat: DEPTH, depthWrite: false, blend: 'premultiplied' });
		pipes.steam = await createGraphicsPipeline(gpu, { layout: P.forward, vertex: shader['steam.vert'], fragment: shader['steam.frag'], colorFormats: [HDR], depthFormat: DEPTH, depthWrite: false, blend: 'premultiplied', vertexBindings: [STEAM_VERTEX] });
		pipes.taa = await createGraphicsPipeline(gpu, { layout: P.taa, vertex: shader['fullscreen.vert'], fragment: shader['taa.frag'], colorFormats: [HDR] });
		pipes.bloom = await createGraphicsPipeline(gpu, { layout: P.bloom, vertex: shader['fullscreen.vert'], fragment: shader['bloom.frag'], colorFormats: [HDR] });
		pipes.bloomAdd = await createGraphicsPipeline(gpu, { layout: P.bloom, vertex: shader['fullscreen.vert'], fragment: shader['bloom.frag'], colorFormats: [HDR], blend: 'add' });
		pipes.composite = await createGraphicsPipeline(gpu, { layout: P.composite, vertex: shader['fullscreen.vert'], fragment: shader['composite.frag'], colorFormats: [format] });

		// Descriptor sets: the globals (one per frame in flight), and one per pass and source image.
		const pool = (this.#pool = await createDescriptorPool(gpu, 40, 4, 12, 120));
		for (let i = 0; i < FRAMES_IN_FLIGHT; i++) {
			const set = await allocateSet(gpu, pool, L.globals);
			await writeSet(gpu, set, [{ binding: 0, uniform: this.#uniforms[i] }]);
			this.#globals.push(set);
		}
		const two = async (layout: VkDescriptorSetLayout) => [await allocateSet(gpu, pool, layout), await allocateSet(gpu, pool, layout)];
		const many = async (layout: VkDescriptorSetLayout, n: number) => { const sets = []; for (let i = 0; i < n; i++) sets.push(await allocateSet(gpu, pool, layout)); return sets; };
		this.#sets = {
			scene: await allocateSet(gpu, pool, L.scene), lighting: await two(L.lighting), forward: await two(L.forward), fog: await allocateSet(gpu, pool, L.taa),
			taa: await two(L.taa), bloomFirst: await two(L.single), bloom: await many(L.single, BLOOM_LEVELS), streak: await two(L.single), composite: await two(L.taa)
		};
	}

	/** The images that follow the canvas's size, and the descriptor sets that read them. */
	async #createTargets(): Promise<void> {
		const gpu = this.#gpu, s = this.#settings;
		const { width: outWidth, height: outHeight } = gpu.swapchain!;
		const scale = this.#settings.scale;
		const width = Math.max(16, Math.round(outWidth * scale) & ~1), height = Math.max(16, Math.round(outHeight * scale) & ~1);
		const planarWidth = Math.max(8, Math.round(width * s.planarScale)), planarHeight = Math.max(8, Math.round(height * s.planarScale));
		const color = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
		const depthUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
		const target = (w: number, h: number, format: VkFormat = HDR) => createImage(gpu, { width: w, height: h, format, usage: color });
		const t: Targets = {
			width, height, outWidth, outHeight, planarWidth, planarHeight,
			albedo: await target(width, height, VK_FORMAT_R8G8B8A8_UNORM), normal: await target(width, height), emissive: await target(width, height),
			depth: await createImage(gpu, { width, height, format: DEPTH, usage: depthUsage, aspect: VK_IMAGE_ASPECT_DEPTH_BIT }),
			depthCopy: await createImage(gpu, { width, height, format: DEPTH, usage: VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, aspect: VK_IMAGE_ASPECT_DEPTH_BIT }),
			planar: await target(planarWidth, planarHeight),
			planarDepth: await createImage(gpu, { width: planarWidth, height: planarHeight, format: DEPTH, usage: VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, aspect: VK_IMAGE_ASPECT_DEPTH_BIT }),
			hdr: await target(width, height),
			mist: await target(Math.max(8, width >> 1), Math.max(8, height >> 1)),
			resolved: [await target(outWidth, outHeight), await target(outWidth, outHeight)],
			bloom: [],
			streak: [await target(Math.max(4, outWidth >> 3), Math.max(4, outHeight >> 3)), await target(Math.max(4, outWidth >> 3), Math.max(4, outHeight >> 3))]
		};
		for (let i = 0; i < BLOOM_LEVELS; i++) t.bloom.push(await target(Math.max(2, outWidth >> (i + 1)), Math.max(2, outHeight >> (i + 1))));
		this.#targets = t;
		// The accumulated pictures are read before they are first written: give them a layout to be read in.
		await submitOnce(gpu, (cmd) => { for (const image of t.resolved) transition(gpu, cmd, image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL); });
		this.#historyValid = false;

		const { repeat, clamp, nearest } = this.#samplers, sets = this.#sets;
		for (let i = 0; i < 2; i++) {
			const history = t.resolved[1 - i].view, current = t.resolved[i].view;
			await writeSet(gpu, sets.lighting[i], [
				{ binding: 0, view: t.albedo.view, sampler: nearest }, { binding: 1, view: t.normal.view, sampler: nearest },
				{ binding: 2, view: t.emissive.view, sampler: nearest }, { binding: 3, view: t.depth.view, sampler: nearest, layout: DEPTH_READ },
				{ binding: 4, view: history, sampler: clamp }, { binding: 5, view: t.planar.view, sampler: clamp },
				{ binding: 6, view: this.#fog.view, sampler: clamp }, { binding: 7, view: this.#fogFar.view, sampler: clamp },
				{ binding: 8, view: this.#noise.view, sampler: repeat }, { binding: 9, storage: this.#cells }, { binding: 10, storage: this.#lights },
				{ binding: 11, view: t.mist.view, sampler: nearest }, { binding: 12, view: this.#shadowAtlas.view, sampler: nearest, layout: DEPTH_READ }
			]);
			await writeSet(gpu, sets.taa[i], [
				{ binding: 0, view: t.hdr.view, sampler: clamp }, { binding: 1, view: t.depth.view, sampler: nearest, layout: DEPTH_READ }, { binding: 2, view: history, sampler: clamp }
			]);
			await writeSet(gpu, sets.bloomFirst[i], [{ binding: 0, view: current, sampler: clamp }]);
			await writeSet(gpu, sets.composite[i], [
				{ binding: 0, view: current, sampler: clamp }, { binding: 1, view: t.bloom[0].view, sampler: clamp }, { binding: 2, view: t.streak[1].view, sampler: clamp }
			]);
			await writeSet(gpu, sets.streak[i], [{ binding: 0, view: i === 0 ? t.bloom[2].view : t.streak[0].view, sampler: clamp }]);
		}
		await writeSet(gpu, sets.fog, [
			{ binding: 0, view: t.depth.view, sampler: nearest, layout: DEPTH_READ }, { binding: 1, view: this.#fog.view, sampler: clamp }, { binding: 2, view: this.#noise.view, sampler: repeat }
		]);
		for (let i = 0; i < BLOOM_LEVELS; i++) await writeSet(gpu, sets.bloom[i], [{ binding: 0, view: t.bloom[i].view, sampler: clamp }]);
		// (what is drawn over the scene reads last frame's picture too: the street reflected in shop glass)
		for (let i = 0; i < 2; i++) await writeSet(gpu, sets.forward[i], [
			{ binding: 0, view: t.depthCopy.view, sampler: nearest }, { binding: 1, view: this.#fog.view, sampler: clamp },
			{ binding: 2, view: this.#noise.view, sampler: repeat }, { binding: 3, view: this.#atlas.view, sampler: this.#samplers.aniso },
			{ binding: 4, view: t.resolved[1 - i].view, sampler: clamp }, { binding: 5, storage: this.#cells }, { binding: 6, storage: this.#lights }
		]);
	}

	async #destroyTargets(): Promise<void> {
		const t = this.#targets;
		if (!t) return;
		this.#targets = null;
		for (const image of [t.albedo, t.normal, t.emissive, t.depth, t.depthCopy, t.planar, t.planarDepth, t.hdr, t.mist, ...t.resolved, ...t.bloom, ...t.streak]) await destroyImage(this.#gpu, image);
	}

	// -- running ----------------------------------------------------------------------------------------------------------

	/** Starts (or resumes) drawing. */
	start(): void {
		if (this.#running || this.#disposed) return;
		this.#running = true;
		// A pause that comes back before the frame in progress ended (the street scrolled out of view and in again) keeps the
		// loop that is still running: a second one would record into the slot's command buffer while the first does.
		if (this.#loop) return;
		this.#last = 0;
		this.#loop = this.#run().finally(() => { this.#loop = null; });
	}
	/** Stops drawing after the frame in progress; start() resumes. */
	pause(): void { this.#running = false; }
	/** The canvas changed size. */
	resize(): void { this.#resized = true; }

	async #run(): Promise<void> {
		try {
			while (this.#running && !this.#disposed) {
				const now = await nextFrame();
				if (!this.#running || this.#disposed) break;
				await this.#frame(now);
			}
		} catch (e) {
			this.#running = false;
			if (!this.#disposed) this.#options.onError?.(e instanceof Error ? e : new Error(String(e)));
		}
	}

	async #recreate(): Promise<void> {
		const gpu = this.#gpu;
		const [out] = this.#outputSize();
		await gpu.vk.vkDeviceWaitIdle(gpu.device);
		// The canvas is the window: resizing it changes the surface's extent, and the swapchain is made again to fit.
		if (this.#canvas.width !== out[0] || this.#canvas.height !== out[1]) { this.#canvas.width = out[0]; this.#canvas.height = out[1]; }
		if (!gpu.swapchain || gpu.swapchain.width !== out[0] || gpu.swapchain.height !== out[1]) {
			await destroySwapchain(gpu);
			await createSwapchain(gpu);
		}
		await this.#destroyTargets();
		await this.#createTargets();
	}

	async #frame(now: number): Promise<void> {
		const gpu = this.#gpu, vk = gpu.vk;
		const interval = this.#last ? now - this.#last : 16.7;
		const dt = Math.min(0.1, interval / 1000);
		this.#last = now;
		if (this.#frameNumber > 30) {
			this.frameTimes[this.frameCount % this.frameTimes.length] = interval;
			this.frameCount++;
		}
		if (!this.#frozen) this.time += dt;
		if (this.dayAuto && !this.#frozen) this.day = (this.day + dt / DAY_LENGTH) % 1;
		this.camera.update(this.time, dt, now / 1000);
		this.#world.doors.forEach((door, i) => {
			const e = this.camera.eye, near = Math.hypot(e[0] - door.pos[0], e[2] - door.pos[2]) < 3.4 && e[1] < 4;
			this.#doorOpen[i] = (this.#doorOpen[i] ?? 0) + ((near ? 1 : 0) - (this.#doorOpen[i] ?? 0)) * (1 - Math.exp(-dt * 5));
		});
		// What the physics moved: those instances' bounding spheres follow (their matrices were written in place).
		for (const body of this.physics.bodies) {
			if (!this.physics.moved.has(body.instance)) continue;
			this.#spheres.set(body.pos, body.instance * 4);
		}
		this.physics.moved.clear();
		this.#options.onFrame?.(this.time);

		if (this.#resized) {
			this.#resized = false;
			const [out] = this.#outputSize();
			const t = this.#targets;
			if (!t || t.outWidth !== out[0] || t.outHeight !== out[1]) await this.#recreate();
		}
		const started = performance.now();
		let frame = await beginFrame(gpu);
		const begun = performance.now();
		if (!frame) {
			await this.#recreate();
			frame = await beginFrame(gpu);
			if (!frame) return;
		}
		const t = this.#targets!, cmd = frame.cmd, parity = this.#frameNumber & 1;
		// (profiling: this slot's fence has been waited for, so the stamps it wrote last time are ready to read)
		const readback = !!this.#queryPool && this.#stamped[frame.index];
		if (readback) await this.#readTimestamps(this.#queryPool!, frame.index);
		const recording = performance.now();

		this.#pickShadow();
		this.#updateGlobals(frame.index, t);
		const culling = performance.now();
		this.#cull(frame.index);
		const culled = performance.now() - culling;
		// (one frame in eight is timed: reading the stamps back costs a round trip, and those frames' CPU times are not logged)
		const timed = this.#frameNumber % 8 === 0 ? this.#queryPool : null;
		let stamp = frame.index * (PASSES.length + 1);
		const mark = () => { if (timed) vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, timed, stamp++); };
		if (timed) { vk.vkCmdResetQueryPool(cmd, timed, stamp, PASSES.length + 1); this.#stamped[frame.index] = true; }
		mark();

		// -- one lamp's shadow map, when there is one to draw ----------------------------------------------------------------
		this.#drawShadow(cmd, frame.index);
		// -- the mirrored view ---------------------------------------------------------------------------------------------
		transition(gpu, cmd, t.planar, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, true);
		transition(gpu, cmd, t.planarDepth, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, true);
		beginRendering(gpu, cmd, t.planarWidth, t.planarHeight, [], t.planarDepth.view);
		vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, this.#pipelines.planarDepth);
		vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, this.#layouts.scene, 0, 2, [this.#globals[frame.index], this.#sets.scene], 0, null);
		this.#drawBatches(cmd, frame.index, this.#mirror, this.#cutout);
		vk.vkCmdEndRendering(cmd);
		beginRendering(gpu, cmd, t.planarWidth, t.planarHeight, [{ view: t.planar.view, clear: [0, 0, 0, 0] }], t.planarDepth.view, 'load');
		this.#drawBatches(cmd, frame.index, this.#mirror, undefined, [this.#pipelines.planarTested, this.#pipelines.planar]);
		vk.vkCmdEndRendering(cmd);
		transition(gpu, cmd, t.planar, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

		mark();
		// -- geometry ----------------------------------------------------------------------------------------------------------
		// Depth first (all but the few meshes that cut holes in themselves), then the materials where the depth says so.
		transition(gpu, cmd, t.depth, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, true);
		beginRendering(gpu, cmd, t.width, t.height, [], t.depth.view);
		vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, this.#pipelines.depth);
		vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, this.#layouts.scene, 0, 2, [this.#globals[frame.index], this.#sets.scene], 0, null);
		this.#drawBatches(cmd, frame.index, this.#main, this.#cutout);
		vk.vkCmdEndRendering(cmd);
		mark();
		for (const image of [t.albedo, t.normal, t.emissive]) transition(gpu, cmd, image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, true);
		beginRendering(gpu, cmd, t.width, t.height, [{ view: t.albedo.view, clear: [0, 0, 0, 0] }, { view: t.normal.view, clear: [0, 1, 0, 1] }, { view: t.emissive.view, clear: [0, 0, 0, 1] }], t.depth.view, 'load');
		vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, this.#layouts.scene, 0, 2, [this.#globals[frame.index], this.#sets.scene], 0, null);
		// (in the same order as ever; the meshes the pre-pass left out write their depth as they are drawn)
		this.#drawBatches(cmd, frame.index, this.#main, undefined, [this.#pipelines.gbufferTested, this.#pipelines.gbuffer]);
		vk.vkCmdEndRendering(cmd);
		for (const image of [t.albedo, t.normal, t.emissive]) transition(gpu, cmd, image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		// From here on the depth is only read: sampled by the lighting, and tested against by what is drawn over it.
		transition(gpu, cmd, t.depth, DEPTH_READ);

		mark();
		// -- the mist, at half size ------------------------------------------------------------------------------------------------
		this.#fullscreen(cmd, t.mist, this.#pipelines.fog, this.#layouts.taa, [this.#globals[frame.index], this.#sets.fog]);
		mark();
		// -- lighting ----------------------------------------------------------------------------------------------------------
		transition(gpu, cmd, t.hdr, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, true);
		beginRendering(gpu, cmd, t.width, t.height, [{ view: t.hdr.view }]);
		vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, this.#pipelines.lighting);
		vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, this.#layouts.lighting, 0, 2, [this.#globals[frame.index], this.#sets.lighting[parity]], 0, null);
		vk.vkCmdDraw(cmd, 3, 1, 0, 0);
		vk.vkCmdEndRendering(cmd);

		mark();
		// -- what is not solid: holograms, steam, rain --------------------------------------------------------------------------
		transition(gpu, cmd, t.depth, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
		transition(gpu, cmd, t.depthCopy, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, true);
		vk.vkCmdCopyImage(cmd, t.depth.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, t.depthCopy.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, [{
			srcSubresource: { aspectMask: VK_IMAGE_ASPECT_DEPTH_BIT, mipLevel: 0, baseArrayLayer: 0, layerCount: 1 }, srcOffset: { x: 0, y: 0, z: 0 },
			dstSubresource: { aspectMask: VK_IMAGE_ASPECT_DEPTH_BIT, mipLevel: 0, baseArrayLayer: 0, layerCount: 1 }, dstOffset: { x: 0, y: 0, z: 0 },
			extent: { width: t.width, height: t.height, depth: 1 }
		}]);
		transition(gpu, cmd, t.depthCopy, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		transition(gpu, cmd, t.depth, DEPTH_READ);
		beginRendering(gpu, cmd, t.width, t.height, [{ view: t.hdr.view, clear: 'load' }], t.depth.view, 'readonly');
		// (one layout for all four pipelines: the sets are bound once, and stay bound as the pipelines change)
		vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, this.#layouts.forward, 0, 2, [this.#globals[frame.index], this.#sets.forward[parity]], 0, null);
		if (this.#glass.length) {
			vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, this.#pipelines.glass);
			this.#drawBatches(cmd, frame.index, this.#glass);
		}
		if (this.#holo.length) {
			vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, this.#pipelines.holo);
			this.#drawBatches(cmd, frame.index, this.#holo);
		}
		if (this.#steamCount) {
			vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, this.#pipelines.steam);
			vk.vkCmdBindVertexBuffers(cmd, 0, 1, [this.#steam.handle], [0n]);
			vk.vkCmdDraw(cmd, 6, this.#steamCount, 0, 0);
		}
		vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, this.#pipelines.rain);
		vk.vkCmdDraw(cmd, 6, this.#settings.rain + this.#settings.splashes, 0, 0);
		vk.vkCmdEndRendering(cmd);
		transition(gpu, cmd, t.hdr, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

		mark();
		// -- resolve -------------------------------------------------------------------------------------------------------------
		const resolved = t.resolved[parity];
		this.#fullscreen(cmd, resolved, this.#pipelines.taa, this.#layouts.taa, [this.#globals[frame.index], this.#sets.taa[parity]]);

		mark();
		// -- bloom: down six times, back up; the flare ---------------------------------------------------------------------------
		const push = new Float32Array(4);
		for (let i = 0; i < BLOOM_LEVELS; i++) {
			const source = i === 0 ? resolved : t.bloom[i - 1];
			push.set([i === 0 ? 0 : 1, 1 / source.width, 1 / source.height, 0]);
			this.#fullscreen(cmd, t.bloom[i], this.#pipelines.bloom, this.#layouts.bloom, [this.#globals[frame.index], i === 0 ? this.#sets.bloomFirst[parity] : this.#sets.bloom[i - 1]], push);
		}
		push.set([3, 1 / t.bloom[2].width, 1 / t.bloom[2].height, 1.1]);
		this.#fullscreen(cmd, t.streak[0], this.#pipelines.bloom, this.#layouts.bloom, [this.#globals[frame.index], this.#sets.streak[0]], push);
		push.set([3, 3 / t.streak[0].width, 1 / t.streak[0].height, 0]);
		this.#fullscreen(cmd, t.streak[1], this.#pipelines.bloom, this.#layouts.bloom, [this.#globals[frame.index], this.#sets.streak[1]], push);
		for (let i = BLOOM_LEVELS - 2; i >= 0; i--) {
			push.set([2, 1 / t.bloom[i + 1].width, 1 / t.bloom[i + 1].height, 0]);
			this.#fullscreen(cmd, t.bloom[i], this.#pipelines.bloomAdd, this.#layouts.bloom, [this.#globals[frame.index], this.#sets.bloom[i + 1]], push, true);
		}

		mark();
		// -- composite, into the swapchain's image ---------------------------------------------------------------------------------
		const swapchain = gpu.swapchain!, image = swapchain.images[frame.imageIndex];
		imageBarrier(gpu, cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
		beginRendering(gpu, cmd, swapchain.width, swapchain.height, [{ view: swapchain.views[frame.imageIndex] }]);
		vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, this.#pipelines.composite);
		vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, this.#layouts.composite, 0, 2, [this.#globals[frame.index], this.#sets.composite[parity]], 0, null);
		vk.vkCmdDraw(cmd, 3, 1, 0, 0);
		vk.vkCmdEndRendering(cmd);
		imageBarrier(gpu, cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);

		mark();
		const recorded = performance.now();
		if (!(await endFrame(gpu, frame.imageIndex))) this.#resized = true;
		const submitted = performance.now();
		this.#historyValid = true;
		this.#frameNumber++;
		const cpu = performance.now() - started;
		this.#cpuMs += (cpu - this.#cpuMs) * 0.1;
		if (this.#profiling && !readback && this.#cpuLog.length < 100000) this.#cpuLog.push([cpu, begun - started, recorded - recording, submitted - recorded, culled]);
		if (this.#stopAt && this.#frameNumber >= this.#stopAt) this.#running = false;
		this.#report(now, t);
	}

	/** Reads a slot's timestamps from its last frame (whose fence has been waited for: no stall) and logs the passes' times. */
	async #readTimestamps(pool: VkQueryPool, slot: number): Promise<void> {
		const gpu = this.#gpu, vk = gpu.vk, count = PASSES.length + 1;
		this.#stamped[slot] = false;
		const data = vk.mem.alloc(count * 8);
		const result = await vk.vkGetQueryPoolResults(gpu.device, pool, slot * count, count, count * 8, data, 8, VK_QUERY_RESULT_64_BIT);
		if (result === 0) {
			const ticks = Array.from({ length: count }, (_, i) => Number(vk.mem.u64(data + i * 8)));
			const ms = PASSES.map((_, i) => ((ticks[i + 1] - ticks[i]) * this.#timestampPeriod) / 1e6);
			ms.forEach((v, i) => (this.#passMs[i] += v));
			this.#passSamples++;
			if (this.#passLog.length < 100000) this.#passLog.push(ms);
		}
		vk.mem.free(data);
	}
	/** Mean GPU milliseconds per pass, when profiling (development, JSPI); `median`: medians of the frames since the reset,
	 *  with the total and the CPU time per frame. */
	get profile(): Record<string, number> | null {
		if (!this.#passSamples) return null;
		const out: Record<string, number> = { samples: this.#passSamples };
		PASSES.forEach((name, i) => (out[name] = this.#passMs[i] / this.#passSamples));
		return out;
	}
	get median(): Record<string, number> | null {
		if (!this.#passLog.length && !this.#cpuLog.length) return null;
		const med = (a: number[]) => { const b = [...a].sort((x, y) => x - y); return b[b.length >> 1]; };
		const out: Record<string, number> = { samples: this.#passLog.length };
		PASSES.forEach((name, i) => (out[name] = med(this.#passLog.map((r) => r[i]))));
		out.total = med(this.#passLog.map((r) => r.reduce((x, y) => x + y, 0)));
		['cpu', 'wait', 'record', 'submit', 'cull'].forEach((name, i) => (out[name] = this.#cpuLog.length ? med(this.#cpuLog.map((r) => r[i])) : 0));
		return out;
	}
	resetProfile(): void { this.#passMs.fill(0); this.#passSamples = 0; this.#passLog = []; this.#cpuLog = []; }

	/** One full-screen pass into `target` (left ready to be sampled). */
	#fullscreen(cmd: VkCommandBuffer, target: Image, pipeline: VkPipeline, layout: VkPipelineLayout, sets: VkDescriptorSet[], push?: Float32Array, keep = false): void {
		const gpu = this.#gpu, vk = gpu.vk;
		transition(gpu, cmd, target, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, !keep);
		beginRendering(gpu, cmd, target.width, target.height, [{ view: target.view, clear: keep ? 'load' : undefined }]);
		vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
		vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, sets.length, sets, 0, null);
		if (push) vk.vkCmdPushConstants(cmd, layout, FRAG, 0, 16, push);
		vk.vkCmdDraw(cmd, 3, 1, 0, 0);
		vk.vkCmdEndRendering(cmd);
		transition(gpu, cmd, target, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	}

	/** Decides which lamp's shadow map to draw this frame, if any: the sixteen lamps nearest the camera hold the tiles
	 *  (the lamps of the room the camera is in first); one that has no tile yet takes the tile of a lamp that is no
	 *  longer among them. Otherwise, now and then, the oldest of the near maps is drawn again (doors slide, boxes get
	 *  kicked about). */
	#pickShadow(): void {
		this.#shadowJob = null;
		const lamps = this.#shadowLamps, eye = this.camera.eye, tiles = this.#shadowTiles;
		if (!lamps.length) return;
		const near: { lamp: number; d: number }[] = [];
		for (let i = 0; i < lamps.length; i++) {
			const l = lamps[i], b = l.box!;
			const inside = eye[0] > b.min[0] && eye[0] < b.max[0] && eye[1] > b.min[1] && eye[1] < b.max[1] && eye[2] > b.min[2] && eye[2] < b.max[2];
			const d = Math.hypot(l.pos[0] - eye[0], (l.pos[1] - eye[1]) * 1.5, l.pos[2] - eye[2]) - (inside ? 100 : 0);
			if (d < SHADOW.reach) near.push({ lamp: i, d });
		}
		near.sort((a, b) => a.d - b.d);
		near.length = Math.min(near.length, tiles.length);
		const wanted = new Set(near.map((e) => e.lamp));
		let job: { tile: number; lamp: number } | null = null;
		for (const e of near) {
			if (tiles.some((t) => t.lamp === e.lamp)) continue;
			// (a free tile, or the tile of a lamp that is not wanted any more)
			const tile = tiles.findIndex((t) => t.lamp < 0 || !wanted.has(t.lamp));
			if (tile >= 0) job = { tile, lamp: e.lamp };
			break;
		}
		if (!job && this.#frameNumber % SHADOW.refresh === 0 && near.length) {
			let oldest = -1;
			tiles.forEach((t, i) => { if (t.lamp >= 0 && wanted.has(t.lamp) && (oldest < 0 || t.drawn < tiles[oldest].drawn)) oldest = i; });
			if (oldest >= 0) job = { tile: oldest, lamp: tiles[oldest].lamp };
		}
		if (!job) return;
		// The map looks straight down from the lamp and covers its room: wide enough for the furthest corner of the floor
		// (seen from a lamp on the ceiling the walls' feet are what matters; their tops are lit without asking).
		const l = lamps[job.lamp], b = l.box!, drop = Math.max(0.5, l.pos[1] - b.min[1] - 0.12);
		const far = Math.hypot(Math.max(l.pos[0] - b.min[0], b.max[0] - l.pos[0]), Math.max(l.pos[2] - b.min[2], b.max[2] - l.pos[2]));
		const previous = tiles[job.tile].lamp;
		if (previous >= 0 && previous !== job.lamp) this.#shadowTable.fill(0, previous * 4, previous * 4 + 4);
		tiles[job.tile] = { lamp: job.lamp, drawn: this.#frameNumber };
		const tan = Math.min(4.5, Math.max(1, (far / drop) * 0.8)), size = 1 / SHADOW.side;
		this.#shadowTable.set([(job.tile % SHADOW.side) * size, Math.floor(job.tile / SHADOW.side) * size, size, tan], job.lamp * 4);
		this.#shadowJob = { ...job, tan, batches: [] };
	}

	/** What this frame's shadow map is drawn from, written after the frame's other instances: everything in the chunks
	 *  (storeys, rooms) that the lamp's box touches. */
	#shadowInstances(written: number): number {
		const job = this.#shadowJob;
		if (!job) return written;
		const world = this.#world, b = this.#shadowLamps[job.lamp].box!, data = this.#instanceData, source = world.instances;
		let count = 0;
		for (const chunk of world.chunks) {
			if (chunk.min[0] > b.max[0] || chunk.max[0] < b.min[0] || chunk.min[1] > b.max[1] || chunk.max[1] < b.min[1] || chunk.min[2] > b.max[2] || chunk.max[2] < b.min[2]) continue;
			for (let i = chunk.first; i < chunk.first + chunk.count && count < SHADOW_INSTANCES; i++) {
				if (world.instanceFlags[i] & (F_HOLO | F_GLASS)) continue;
				// (everything in full: a map is drawn once, and its stand-ins would not match what is seen close)
				const mesh = world.instanceMesh[i], last = job.batches[job.batches.length - 1];
				if (last && last.mesh === mesh) last.count++; else job.batches.push({ mesh, first: written + count, count: 1 });
				for (let j = 0, o = (written + count) * INSTANCE_FLOATS, from = i * INSTANCE_FLOATS; j < INSTANCE_FLOATS; j++) data[o + j] = source[from + j];
				count++;
			}
		}
		return written + count;
	}

	#drawShadow(cmd: VkCommandBuffer, slot: number): void {
		const job = this.#shadowJob, gpu = this.#gpu, vk = gpu.vk;
		if (!job) return;
		const l = this.#shadowLamps[job.lamp], atlas = this.#shadowAtlas, k = 1 / job.tan;
		// The lamp's view: x and z across the picture, the distance below the lamp the depth (reversed, as the camera's).
		const m = new Float32Array(16);
		m[0] = k; m[12] = -l.pos[0] * k;
		m[9] = k; m[13] = -l.pos[2] * k;
		m[14] = SHADOW.near;
		m[7] = -1; m[15] = l.pos[1];
		transition(gpu, cmd, atlas, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
		beginRendering(gpu, cmd, SHADOW.tile, SHADOW.tile, [], atlas.view, 'clear', { x: (job.tile % SHADOW.side) * SHADOW.tile, y: Math.floor(job.tile / SHADOW.side) * SHADOW.tile });
		vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, this.#pipelines.shadow);
		vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, this.#layouts.shadow, 0, 2, [this.#globals[slot], this.#sets.scene], 0, null);
		vk.vkCmdPushConstants(cmd, this.#layouts.shadow, VK_SHADER_STAGE_VERTEX_BIT, 0, 64, m);
		this.#drawBatches(cmd, slot, job.batches);
		vk.vkCmdEndRendering(cmd);
		transition(gpu, cmd, atlas, DEPTH_READ);
		this.shadowsDrawn++;
	}

	/** Draws the batches; `pipelines` [tested, cutout]: binds the first for meshes in the depth pre-pass, the second for
	 *  those left out of it (the cutouts), switching as the list goes. */
	#drawBatches(cmd: VkCommandBuffer, slot: number, batches: Batch[], skip?: Set<number>, pipelines?: [VkPipeline, VkPipeline]): void {
		const vk = this.#gpu.vk;
		vk.vkCmdBindVertexBuffers(cmd, 0, 2, [this.#vertices.handle, this.#instances[slot].handle], [0n, 0n]);
		vk.vkCmdBindIndexBuffer(cmd, this.#indices.handle, 0n, VK_INDEX_TYPE_UINT32);
		let bound: VkPipeline | null = null;
		for (const batch of batches) {
			if (skip?.has(batch.mesh)) continue;
			if (pipelines) {
				const want = pipelines[this.#cutout.has(batch.mesh) ? 1 : 0];
				if (want !== bound) { vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, want); bound = want; }
			}
			const range = this.#ranges[batch.mesh];
			vk.vkCmdDrawIndexed(cmd, range.indexCount, batch.count, range.firstIndex, range.vertexOffset, batch.first);
		}
	}

	/** The frame's uniform buffer: matrices (jittered for anti-aliasing), the camera, the things that move. */
	#updateGlobals(slot: number, t: Targets): void {
		const u = this.#ubo, camera = this.camera, s = this.#settings;
		const eye = camera.eye, f = camera.forward;
		const view = lookAt(eye, [eye[0] + f[0], eye[1] + f[1], eye[2] + f[2]]);
		// The projection, by hand: Vulkan's clip space (y down), depth reversed (1 at the near plane) and no far plane.
		// With a float depth buffer that spreads precision evenly from the lens to the horizon: nothing flickers far away.
		const focal = 1 / Math.tan(FOV / 2), proj = new Float32Array(16);
		proj[0] = focal / (t.outWidth / t.outHeight);
		proj[5] = -focal;
		proj[11] = -1;
		proj[14] = NEAR;
		const clean = mul(proj, view);
		// A different sub-pixel offset each frame (a Halton sequence): what temporal anti-aliasing averages over.
		const halton = (i: number, base: number) => { let r = 0, fr = 1; while (i > 0) { fr /= base; r += fr * (i % base); i = Math.floor(i / base); } return r; };
		const n = (this.#frameNumber % 16) + 1;
		const jx = (halton(n, 2) - 0.5) / t.width, jy = (halton(n, 3) - 0.5) / t.height;
		proj[8] = -jx * 2;
		proj[9] = -jy * 2;
		const viewProj = mul(proj, view);
		// The mirror: the world flipped in y before the view.
		const flip = new Float32Array([1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
		u.set(viewProj, 0);
		u.set(invert(viewProj), 16);
		u.set(this.#historyValid ? this.#previousViewProj : clean, 32);
		u.set(view, 48);
		u.set(mul(viewProj, flip), 64);
		u.set([eye[0], eye[1], eye[2], this.time], 80);
		u.set([t.width, t.height, 1 / t.width, 1 / t.height], 84);
		u.set([t.outWidth, t.outHeight, 1 / t.outWidth, 1 / t.outHeight], 88);
		u.set([jx, jy, this.#frameNumber % 1024, this.#historyValid ? 1 : 0], 92);
		const day = dayAt(this.day);
		u.set([1, day[7], (this.#exposure || day[5]) * (1 - camera.fade), this.#debug], 96);
		u.set([...GRID.min, GRID.cell], 100);
		u.set([...GRID.dims, GRID.perCell], 104);
		u.set([...VOLUME.min, day[6]], 108);
		u.set([1 / VOLUME.size[0], 1 / VOLUME.size[1], 1 / VOLUME.size[2], 0], 112);
		u.set([this.#ambient[0] * 0.5 + 0.02, this.#ambient[1] * 0.5 + 0.012, this.#ambient[2] * 0.5 + 0.02, 0], 116);
		u.set([s.reflectionSteps, s.fogSteps, s.occlusion ? 1 : 0, s.splashes], 120);
		const right: Vec3 = [Math.cos(camera.yaw), 0, Math.sin(camera.yaw)];
		const up: Vec3 = [right[1] * f[2] - right[2] * f[1], right[2] * f[0] - right[0] * f[2], right[0] * f[1] - right[1] * f[0]];
		u.set([f[0], f[1], f[2], Math.tan(FOV / 2)], 124);
		u.set([right[0], right[1], right[2], t.outWidth / t.outHeight], 128);
		u.set([up[0], up[1], up[2], 0], 132);
		u.set([NEAR, 0, 0, 0], 136);
		u.set([day[1], day[2], day[3], day[4]], 236);
		// The sun climbs in the east, behind the cloud all day; at night the same slot holds the moon.
		const light = Math.max(day[1], day[2], day[3]) / 2, arc = ((this.day - 0.5) / 0.4) * Math.PI;
		const sun: Vec3 = light > 0.02 ? [Math.sin(arc) * 0.8, Math.max(0.12, Math.cos(arc) * 0.9), 0.35] : [-0.5, 0.6, -0.4];
		const sunLength = Math.hypot(...sun);
		u.set([sun[0] / sunLength, sun[1] / sunLength, sun[2] / sunLength, Math.min(1, light)], 240);
		// The interiors nearest the camera (whole buildings, and the three old shops): where it does not rain, and whose
		// lamps light what. Sixteen are enough: further off, a room is a lit window.
		const interiors = this.#world.interiors, order = this.#nearest;
		if (order.length !== interiors.length) { order.length = 0; interiors.forEach((_, i) => order.push(i)); }
		const away = (b: { min: Vec3; max: Vec3 }) => Math.hypot(Math.max(b.min[0] - eye[0], 0, eye[0] - b.max[0]), Math.max(b.min[1] - eye[1], 0, eye[1] - b.max[1]), Math.max(b.min[2] - eye[2], 0, eye[2] - b.max[2]));
		// (an old shop before the building it is in: it is the smaller box, and the more particular)
		order.sort((a, b) => (interiors[a].hull ? away(interiors[a]) + 1000 : 0) - (interiors[b].hull ? away(interiors[b]) + 1000 : 0));
		for (let i = 0; i < INSIDE; i++) {
			const box = interiors[order[i]];
			if (box) { u.set([...box.min, box.ambient], UBO_INSIDE + i * 8); u.set([...box.max, box.front], UBO_INSIDE + i * 8 + 4); }
			else u.set([0, 0, 0, -1, 0, 0, 0, 0], UBO_INSIDE + i * 8);
		}
		u.set(this.#bursts, 268);
		u.set(this.#shadowTable, UBO_SHADOW);
		// (the fittings standing on the shops' floors, as boxes: w of the first corner is 1 for a box, 0 after the last)
		if (!this.#solidsSet) {
			this.#solidsSet = true;
			// (of the three old shops: the others' furniture is grounded by the ambient occlusion alone)
			const rooms = this.#world.rooms.filter((r) => r.kind < 3), inRoom = (b: { min: Vec3; max: Vec3 }) => rooms.some((r) => (b.min[0] + b.max[0]) / 2 > r.min[0] && (b.min[0] + b.max[0]) / 2 < r.max[0] && (b.min[2] + b.max[2]) / 2 > r.min[2] && (b.min[2] + b.max[2]) / 2 < r.max[2]);
			this.#world.solids.filter(inRoom).slice(0, SOLIDS).forEach((b, i) => { u.set([...b.min, 1], 284 + i * 8); u.set([...b.max, 0], 288 + i * 8); });
		}
		const movers: number[][] = [];
		for (let i = 0; i < MOVERS; i++) {
			let m = moverAt(i, this.time);
			// Movers 8 to 10 are the shops' sliding doors: each slides open along its wall as the camera comes near.
			const door = this.#world.doors[i - 8];
			if (door) { const open = this.#doorOpen[i - 8] * door.travel; m = [door.slide[0] * open, 0, door.slide[2] * open, 0]; }
			movers.push(m);
			u.set(m, 140 + i * 4);
		}
		// (the doors of the other shops, beyond the movers: the same slide)
		this.#world.doors.slice(MOVERS - 8, MOVERS - 8 + DOORS).forEach((door, i) => {
			const open = (this.#doorOpen[i + MOVERS - 8] ?? 0) * door.travel;
			u.set([door.slide[0] * open, 0, door.slide[2] * open, 0], UBO_DOORS + i * 4);
		});
		// Moving spot lights: the parked van's headlamps, the two nearest passing cars', a searchlight from above.
		const spots: [Vec3, number, Vec3, number, Vec3][] = [[[12.8, 0.8, -3.5], 30, [26, 23, 17], 0.8, [1, -0.06, 0.04]]];
		const cars = [1, 2, 3].map((i) => movers[i]).filter((m) => m[1] > -10).sort((a, b) => Math.abs(a[0]) - Math.abs(b[0])).slice(0, 2);
		for (const car of cars) { const d = car[3] === 0 ? 1 : -1; spots.push([[car[0] + d * 1.8, 0.8, car[2]], 34, [30, 27, 21], 0.8, [d, -0.05, 0]]); }
		while (spots.length < 3) spots.push([[0, -100, 0], 0, [0, 0, 0], 1, [0, -1, 0]]);
		const craft = movers[4], sweep = this.time * 0.35;
		const aim: Vec3 = [Math.sin(sweep) * 0.35, -1, Math.cos(sweep * 0.7) * 0.35], aimLength = Math.hypot(...aim);
		spots.push([[craft[0], craft[1] - 1, craft[2]], 85, [900, 1000, 1200], 0.975, [aim[0] / aimLength, aim[1] / aimLength, aim[2] / aimLength]]);
		spots.forEach(([pos, range, color, cone, dir], i) => {
			u.set([...pos, range], 188 + i * 4);
			u.set([...color, cone], 204 + i * 4);
			u.set([...dir, 0], 220 + i * 4);
		});
		this.#gpu.vk.mem.write(this.#uniforms[slot].mapped, u);
		this.#previousViewProj = clean;
	}

	/** Culls the instances against the view (and against the view's mirror image), picks fine or coarse meshes by
	 *  distance, and writes the survivors, grouped by mesh, into this frame's instance buffer. */
	#cull(slot: number): void {
		const world = this.#world, spheres = this.#spheres, eye = this.camera.eye;
		const ex = eye[0], ey = eye[1], ez = eye[2];
		const m = this.#ubo;           // the view-projection matrix is its first 16 floats
		// The frustum's planes from the rows of the matrix (Gribb and Hartmann), normalised: four sides and the near plane
		// (there is no far plane), as 20 numbers.
		const pl = this.#planes;
		let n = 0;
		for (const [row, sign] of PLANE_ROWS) {
			const a = m[3] + sign * m[row], b = m[7] + sign * m[4 + row], c = m[11] + sign * m[8 + row], d = m[15] + sign * m[12 + row];
			const l = Math.hypot(a, b, c);
			pl[n++] = a / l; pl[n++] = b / l; pl[n++] = c / l; pl[n++] = d / l;
		}
		const data = this.#instanceData, source = world.instances, choice = this.#choice, counts = this.#counts, starts = this.#starts;
		const flagsOf = world.instanceFlags, meshOf = world.instanceMesh;
		const minSize = this.#minSize, lodDistance = this.#lodDistance, coarse = this.#coarse;
		let written = 0;
		this.#drawn = 0;
		this.#drawnTriangles = 0;
		// The rooms first, a chunk at a time (a storey's shell and what hangs high in it, or what stands on its floor): a
		// chunk is drawn when the camera is in its building on that storey or the next, or when the camera is on the
		// street side of its windows, near enough, and low enough for the sight line over the sill to reach its things.
		const chunks = world.chunks, seen = this.#chunkSeen, interiors = world.interiors;
		const storey = (y: number) => (y < 3.5 ? 0 : 1 + Math.floor((y - 3.6) / 3.1));
		let home = -1;
		for (let i = 0; i < interiors.length; i++) { const b = interiors[i]; if (b.hull && ex > b.min[0] && ex < b.max[0] && ey > b.min[1] && ey < b.max[1] && ez > b.min[2] && ez < b.max[2]) { home = i; break; } }
		const level = storey(ey);
		this.#chunksDrawn = 0;
		for (let c = 0; c < chunks.length; c++) {
			const k = chunks[c];
			let on = false;
			if (k.hull === home) on = k.level < 0 || Math.abs(k.level - level) <= 1;
			else {
				const dx = Math.max(k.min[0] - ex, 0, ex - k.max[0]), dy = Math.max(k.min[1] - ey, 0, ey - k.max[1]), dz = Math.max(k.min[2] - ez, 0, ez - k.max[2]);
				if (dx * dx + dy * dy + dz * dz < k.reach * k.reach && (k.sill < 0 || k.sill - ey < 0.3 + 0.8 * Math.hypot(dx, dz))) {
					for (let f = 0; f < k.fronts.length && !on; f += 3) on = k.fronts[f] * ex + k.fronts[f + 1] * ez > k.fronts[f + 2] + 0.05;
					if (on) {
						const x = (k.min[0] + k.max[0]) / 2, y = (k.min[1] + k.max[1]) / 2, z = (k.min[2] + k.max[2]) / 2, r = -0.5 * Math.hypot(k.max[0] - k.min[0], k.max[1] - k.min[1], k.max[2] - k.min[2]);
						for (let q = 0; q < 20 && on; q += 4) on = pl[q] * x + pl[q + 1] * y + pl[q + 2] * z + pl[q + 3] >= r;
					}
				}
			}
			seen[c] = on ? 1 : 0;
			if (on) this.#chunksDrawn++;
		}
		const runs = this.#runs;
		const pass = (kind: 0 | 1 | 2 | 3, batches: Batch[]) => {
			batches.length = 0;
			counts.fill(0);
			choice.fill(-1);
			const ySign = kind === 1 ? -1 : 1, sizeScale = kind === 1 ? 3 : 1;
			for (const run of runs) {
			if (run[2] >= 0 && (!seen[run[2]] || kind === 1)) continue;
			for (let i = run[0], end = run[0] + run[1]; i < end; i++) {
				const flags = flagsOf[i];
				const special = flags & (F_HOLO | F_GLASS);
				if (kind === 2 ? !(flags & F_HOLO) : kind === 3 ? !(flags & F_GLASS) : kind === 1 ? !(flags & F_REFLECT) || !!special : !!special) continue;
				let mesh = meshOf[i];
				if (!(flags & F_ALWAYS)) {
					const s = i * 4, x = spheres[s], y = spheres[s + 1] * ySign, z = spheres[s + 2], r = -spheres[s + 3];
					if (pl[0] * x + pl[1] * y + pl[2] * z + pl[3] < r || pl[4] * x + pl[5] * y + pl[6] * z + pl[7] < r || pl[8] * x + pl[9] * y + pl[10] * z + pl[11] < r
						|| pl[12] * x + pl[13] * y + pl[14] * z + pl[15] < r || pl[16] * x + pl[17] * y + pl[18] * z + pl[19] < r) continue;
					const dx = x - ex, dy = y - ey, dz = z - ez;
					const distance = Math.sqrt(dx * dx + dy * dy + dz * dz);
					if (-r < minSize[mesh] * sizeScale * distance) continue;
					if (coarse[mesh] >= 0 && (kind === 1 || distance > lodDistance[mesh])) mesh = coarse[mesh];
				}
				choice[i] = mesh;
				counts[mesh]++;
			}
			}
			// Group by mesh: where each mesh's run starts, then fill.
			let at = written;
			for (let k = 0; k < counts.length; k++) {
				starts[k] = at;
				if (counts[k]) {
					batches.push({ mesh: k, first: at, count: counts[k] });
					if (kind === 0) { this.#drawn += counts[k]; this.#drawnTriangles += (counts[k] * this.#ranges[k].indexCount) / 3; }
				}
				at += counts[k];
			}
			for (const run of runs) {
				if (run[2] >= 0 && (!seen[run[2]] || kind === 1)) continue;
				for (let i = run[0], end = run[0] + run[1]; i < end; i++) {
					const k = choice[i];
					if (k < 0) continue;
					const o = starts[k]++ * INSTANCE_FLOATS, from = i * INSTANCE_FLOATS;
					for (let j = 0; j < INSTANCE_FLOATS; j++) data[o + j] = source[from + j];
				}
			}
			written = at;
		};
		pass(0, this.#main);
		pass(1, this.#mirror);
		pass(2, this.#holo);
		pass(3, this.#glass);
		written = this.#shadowInstances(written);
		this.#gpu.vk.mem.write(this.#instances[slot].mapped, data.subarray(0, written * INSTANCE_FLOATS));
	}

	#report(now: number, t: Targets): void {
		this.#fpsFrames++;
		if (now - this.#fpsTime < 500) return;
		const fps = (this.#fpsFrames * 1000) / (now - this.#fpsTime || 1);
		this.#fpsTime = now;
		this.#fpsFrames = 0;
		this.#options.onStats?.({
			fps, cpuMs: this.#cpuMs, width: t.width, height: t.height, outWidth: t.outWidth, outHeight: t.outHeight, scale: t.width / t.outWidth,
			instances: this.#world.count, drawn: this.#drawn, chunks: this.#chunksDrawn, chunkCount: this.#world.chunks.length, triangles: this.#drawnTriangles, lights: this.#world.lights.length,
			mode: this.#gpu.mode, device: this.#gpu.deviceName
		});
	}

	/** (development) The rooms there are to walk into; what the low-poly audit found; how the street was built. */
	get places(): World['places'] { return this.#world.places; }
	get stairs(): World['stairs'] { return this.#world.stairs; }
	get audit(): { checked: number; flags: [string, number][] } { return { checked: AUDIT.checked, flags: [...AUDIT.flags] }; }
	get census(): Record<string, number> {
		const w = this.#world;
		return { instances: w.count, meshes: w.meshes.length, triangles: w.triangles, lights: w.lights.length, chunks: w.chunks.length, interiors: w.interiors.length, rooms: w.rooms.length, places: w.places.length, colliders: w.colliders.length, solids: w.solids.length, doors: w.doors.length };
	}

	/** The name of the part of the day it is. */
	get phase(): string { return PHASES[PHASE_STARTS.findLastIndex((s) => this.day >= s)]; }
	/** Jumps to the start of the next part of the day. */
	skipPhase(): void {
		const next = PHASE_STARTS.find((s) => s > this.day + 1e-6);
		this.day = next === undefined ? 0 : next + 0.035;
	}
	/** What the room the camera is in sounds like: 0 the street, 1 a bright shop (the konbini's hum), 2 a bar or a kitchen,
	 *  3 an arcade. */
	get interior(): number {
		const e = this.camera.eye;
		const i = this.#world.rooms.findIndex((r) => e[0] > r.min[0] && e[0] < r.max[0] && e[1] > r.min[1] && e[1] < r.max[1] && e[2] > r.min[2] && e[2] < r.max[2]);
		return i < 0 ? 0 : this.#world.rooms[i].tone + 1;
	}

	/** Where the camera is and how it is turned (for the soundscape's listener). */
	listener(): { position: Vec3; forward: Vec3; up: Vec3 } {
		return { position: [...this.camera.eye] as Vec3, forward: this.camera.forward, up: [0, 1, 0] };
	}

	// -- the end ------------------------------------------------------------------------------------------------------------

	/** Stops, waits for the GPU, and destroys everything, in the reverse of the order it was made. */
	async dispose(): Promise<void> {
		if (this.#disposed) return;
		this.#disposed = true;
		this.#running = false;
		await this.#loop?.catch(() => {});
		const gpu = this.#gpu;
		if (!gpu) return;
		const { vk, device } = gpu;
		try {
			await vk.vkDeviceWaitIdle(device);
			await this.#destroyTargets();
			if (this.#queryPool) await vk.vkDestroyQueryPool(device, this.#queryPool, null);
			for (const pipeline of Object.values(this.#pipelines)) await vk.vkDestroyPipeline(device, pipeline, null);
			if (this.#pool) await vk.vkDestroyDescriptorPool(device, this.#pool, null);
			for (const layout of new Set(Object.values(this.#layouts))) await vk.vkDestroyPipelineLayout(device, layout, null);
			for (const layout of Object.values(this.#setLayouts)) await vk.vkDestroyDescriptorSetLayout(device, layout, null);
			for (const module of this.#modules) await vk.vkDestroyShaderModule(device, module, null);
			if (this.#samplers) for (const sampler of Object.values(this.#samplers)) await vk.vkDestroySampler(device, sampler, null);
			for (const image of [this.#noise, this.#atlas, this.#fog, this.#fogFar, this.#shadowAtlas]) await destroyImage(gpu, image);
			for (const buffer of [this.#vertices, this.#indices, this.#steam, this.#cells, this.#lights, ...this.#instances, ...this.#uniforms]) await destroyBuffer(gpu, buffer);
		} finally {
			await destroyGpu(gpu).catch(() => {});
		}
	}
}

/** Loads everything and returns the demo, ready to start(). Throws Unsupported where Vulkan cannot run. */
export function start(options: NeonOptions): Promise<NeonRain> {
	return NeonRain.create(options);
}
/** Stops the demo and frees everything it made. */
export function stop(demo: NeonRain | null | undefined): Promise<void> {
	return demo ? demo.dispose() : Promise.resolve();
}
export { Unsupported };
