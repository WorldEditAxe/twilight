// The frame, pass by pass. Shadows are drawn into three cascades; geometry is drawn once into a G-buffer; a
// full-screen pass lights it; the water, the mist and the light shafts go on top; a temporal filter anti-aliases the
// result; bloom and a filmic curve finish it.

import {
	GL_BACK, GL_BLEND, GL_COLOR_ATTACHMENT0, GL_COLOR_BUFFER_BIT, GL_COMPARE_REF_TO_TEXTURE, GL_CULL_FACE, GL_DEPTH_ATTACHMENT,
	GL_DEPTH_BUFFER_BIT, GL_DEPTH_COMPONENT24, GL_DEPTH_TEST, GL_DRAW_FRAMEBUFFER, GL_DYNAMIC_DRAW, GL_FRAMEBUFFER, GL_LEQUAL,
	GL_NEAREST, GL_NONE, GL_ONE, GL_POLYGON_OFFSET_FILL, GL_R16F, GL_R8, GL_READ_FRAMEBUFFER, GL_RED, GL_RGB10_A2, GL_RGBA16F,
	GL_RGBA8, GL_SRC_ALPHA, GL_TEXTURE_2D, GL_TEXTURE_2D_ARRAY, GL_TEXTURE_COMPARE_FUNC, GL_TEXTURE_COMPARE_MODE, GL_TRIANGLES,
	GL_QUERY_RESULT, GL_QUERY_RESULT_AVAILABLE, GL_TIME_ELAPSED, GL_UNIFORM_BUFFER, GL_UNSIGNED_BYTE, GL_UNSIGNED_INT
} from '@worldeditaxe/twilight-web';
import { frustumPlanes, invert, lookAt, mul, ortho, perspective, type Mat4 } from '@worldeditaxe/twilight-web/math';
import { bindTexture, checkFramebuffer, createFramebuffer, createTexture, Mesh, Program, type GL } from './gl';
import type { Camera } from './camera';
import { Life } from './life';
import { createImageBasedLight, disposeImageBasedLight, type ImageBasedLight } from './ibl';
import type { Scatter } from './scatter';
import type { Terrain } from './terrain';
import { createTextures, disposeTextures, UNIT, type SceneTextures } from './textures';
import { createWaterMesh } from './water';
import { FALLS, riverX, SUN_DIRECTION, waterLevel } from './world';

export type Quality = 'high' | 'low';

/** The sun's light on a surface facing it (linear RGB): warm, an hour before sunset. */
export const SUN_COLOR = [10.5, 6.4, 3.1];
const NEAR = 0.12, FAR = 4000;

/** Shadow cascades. The nearest is a box of radius 12 m around a point 0.75 radii ahead of the camera (which covers
 *  everything in view nearer than 1.4 radii) and is redrawn as the camera and the leaves move. The two wider ones
 *  are boxes around the camera itself, kept until the camera has moved `slack` metres: at their scale nothing in
 *  them changes from frame to frame, and drawing a forest's worth of leaves into them is the most expensive thing
 *  in the frame. */
const CASCADES = [
	{ radius: 12, ahead: 0.75, reach: 16.8, slack: 0, share: 0.5 },
	{ radius: 58, ahead: 0, reach: 50, slack: 8, share: 1 },
	{ radius: 240, ahead: 0, reach: 210, slack: 30, share: 1 }
];

/** std140 layout of the Frame block in shaders/frame.glsl, in floats. */
const F = { viewProj: 0, invViewProj: 16, prevViewProj: 32, view: 48, proj: 64, shadow: 80, camera: 128, sun: 132, sunColor: 136, screen: 140, jitter: 144, cascades: 148, wind: 152, depth: 156, size: 160 };

/** Halton sequence: the sub-pixel offsets the temporal filter averages over. */
function halton(index: number, base: number): number {
	let f = 1, r = 0;
	for (let i = index; i > 0; i = Math.floor(i / base)) {
		f /= base;
		r += f * (i % base);
	}
	return r;
}

/** True when the box is outside one of the six planes (a, b, c, d per plane; inside is >= 0). */
export function boxOutside(planes: Float32Array, min: ArrayLike<number>, max: ArrayLike<number>): boolean {
	for (let p = 0; p < 24; p += 4) {
		const a = planes[p], b = planes[p + 1], c = planes[p + 2];
		if (a * (a > 0 ? max[0] : min[0]) + b * (b > 0 ? max[1] : min[1]) + c * (c > 0 ? max[2] : min[2]) + planes[p + 3] < 0) return true;
	}
	return false;
}

export class Renderer {
	width = 0;
	height = 0;
	quality: Quality;
	exposure = 1.25;
	triangles = 0;
	draws = 0;
	/** Development: show a texture instead of the scene. */
	debugMode = 0;
	/** Development: passes to leave out (shadow, scatter, terrain, ao, water, fog, bloom). */
	skip: Record<string, boolean> = {};
	debugTexture: { texture: number; array: boolean; layer: number; mode: number; zoom: number } | null = null;

	private readonly frame = new Float32Array(F.size);
	private readonly frameBuffer: number;
	private frameIndex = 0;
	private prevViewProj: Mat4 | null = null;

	// Render targets (made by resize()).
	private albedo = 0;
	private normal = 0;
	private depth = 0;
	private gbuffer = 0;
	private lit = 0;
	private distance = 0;
	private litFbo = 0;
	private scene = 0;
	private sceneFbo = 0;
	private occlusion = [0, 0];
	private occlusionFbo = [0, 0];
	private fog = 0;
	private fogDistance = 0;
	private fogFbo = 0;
	private history = [0, 0];
	private historyFbo = [0, 0];
	private bloom: { texture: number; fbo: number; width: number; height: number }[] = [];
	private halfWidth = 0;
	private halfHeight = 0;
	private resetHistory = true;
	/** 0..1: the picture fades to black (between shots of the film). */
	fade = 0;

	// Shadows.
	private shadowSize = 0;
	private shadowMap = 0;
	private readonly shadowFbos: number[] = [];
	private readonly shadowMatrix: Mat4[] = [];
	private readonly lightViewProj: Mat4[] = [];
	private readonly cascadeEye: number[][] = [];

	private readonly programs: Record<string, Program> = {};
	private readonly terrainMesh: Mesh;
	private readonly waterMesh: Mesh;
	private readonly white: number;
	readonly textures: SceneTextures;
	private readonly ibl: ImageBasedLight;
	scatter: Scatter | null = null;
	private readonly life: Life;

	constructor(private readonly gl: GL, private readonly terrain: Terrain, quality: Quality) {
		this.quality = quality;
		[this.frameBuffer] = gl.glGenBuffers(1);
		gl.glBindBuffer(GL_UNIFORM_BUFFER, this.frameBuffer);
		gl.glBufferData(GL_UNIFORM_BUFFER, this.frame.byteLength, null, GL_DYNAMIC_DRAW);
		gl.glBindBufferBase(GL_UNIFORM_BUFFER, 0, this.frameBuffer);
		this.white = createTexture(gl, GL_R8, 1, 1);
		gl.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RED, GL_UNSIGNED_BYTE, new Uint8Array([255]));

		// The sky model needs the sun before anything is baked from it.
		this.frame.set([SUN_DIRECTION[0], SUN_DIRECTION[1], SUN_DIRECTION[2], 0], F.sun);
		this.frame.set([SUN_COLOR[0], SUN_COLOR[1], SUN_COLOR[2], this.exposure], F.sunColor);
		gl.glBufferSubData(GL_UNIFORM_BUFFER, 0, this.frame.byteLength, this.frame);

		this.textures = createTextures(gl);
		this.ibl = createImageBasedLight(gl);

		const P = this.programs;
		P.debug = new Program(gl, 'fullscreen.vert', 'debug.frag');
		P.terrain = new Program(gl, 'terrain.vert', 'terrain.frag');
		P.solid = new Program(gl, 'object.vert', 'solid.frag');
		P.foliage = new Program(gl, 'object.vert', 'foliage.frag');
		P.solidShadow = new Program(gl, 'object.vert', 'solid.frag', '#define SHADOW_PASS');
		P.foliageShadow = new Program(gl, 'object.vert', 'foliage.frag', '#define SHADOW_PASS');
		P.drift = new Program(gl, 'drift.vert', 'foliage.frag');
		P.creature = new Program(gl, 'creature.vert', 'creature.frag');
		P.occlusion = new Program(gl, 'fullscreen.vert', 'ssao.frag');
		P.occlusionBlur = new Program(gl, 'fullscreen.vert', 'ssaoblur.frag');
		P.lighting = new Program(gl, 'fullscreen.vert', 'lighting.frag');
		P.water = new Program(gl, 'water.vert', 'water.frag');
		P.fog = new Program(gl, 'fullscreen.vert', 'volumetric.frag');
		P.fogApply = new Program(gl, 'fullscreen.vert', 'fogapply.frag');
		P.taa = new Program(gl, 'fullscreen.vert', 'taa.frag');
		P.bloom = new Program(gl, 'fullscreen.vert', 'bloom.frag');
		P.tonemap = new Program(gl, 'fullscreen.vert', 'tonemap.frag');
		this.terrainMesh = new Mesh(gl, terrain.mesh);
		this.waterMesh = new Mesh(gl, createWaterMesh(terrain));
		this.life = new Life(gl);
		this.setShadowSize(quality === 'high' ? 2048 : 1024);
	}

	setQuality(quality: Quality): void {
		this.quality = quality;
		this.setShadowSize(quality === 'high' ? 2048 : 1024);
	}

	private setShadowSize(size: number): void {
		const gl = this.gl;
		if (size === this.shadowSize) return;
		if (this.shadowMap) {
			gl.glDeleteTextures(1, [this.shadowMap]);
			gl.glDeleteFramebuffers(3, this.shadowFbos);
		}
		this.shadowSize = size;
		this.shadowMap = createTexture(gl, GL_DEPTH_COMPONENT24, size, size, { layers: 3 });
		// Compared in the sampler: a fetch answers "is this point lit", filtered over four texels.
		gl.glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
		gl.glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
		for (let c = 0; c < 3; c++) {
			const [fbo] = gl.glGenFramebuffers(1);
			gl.glBindFramebuffer(GL_FRAMEBUFFER, fbo);
			gl.glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, this.shadowMap, 0, c);
			gl.glDrawBuffers(1, [GL_NONE]);
			gl.glReadBuffer(GL_NONE);
			checkFramebuffer(gl, 'shadow cascade');
			this.shadowFbos[c] = fbo;
		}
		this.shadowMatrix.length = 0;
		this.cascadeEye.length = 0;
		bindTexture(gl, UNIT.shadow, GL_TEXTURE_2D_ARRAY, this.shadowMap);
	}

	/** (Re)creates the scene's render targets at `width` x `height`. */
	resize(width: number, height: number): void {
		if (width === this.width && height === this.height) return;
		const gl = this.gl;
		this.disposeTargets();
		this.width = width;
		this.height = height;
		this.albedo = createTexture(gl, GL_RGBA8, width, height, { filter: 'nearest' });
		this.normal = createTexture(gl, GL_RGB10_A2, width, height, { filter: 'nearest' });
		this.depth = createTexture(gl, GL_DEPTH_COMPONENT24, width, height, { filter: 'nearest' });
		this.gbuffer = createFramebuffer(gl, [this.albedo, this.normal], this.depth);
		this.lit = createTexture(gl, GL_RGBA16F, width, height);
		this.distance = createTexture(gl, GL_R16F, width, height, { filter: 'nearest' });
		this.litFbo = createFramebuffer(gl, [this.lit, this.distance]);
		// The lit scene again, to draw the water and the fog over (they read the first copy); it shares the depth buffer.
		this.scene = createTexture(gl, GL_RGBA16F, width, height);
		this.sceneFbo = createFramebuffer(gl, [this.scene], this.depth);
		const hw = (this.halfWidth = width >> 1), hh = (this.halfHeight = height >> 1);
		for (let i = 0; i < 2; i++) {
			this.occlusion[i] = createTexture(gl, GL_R8, hw, hh);
			this.occlusionFbo[i] = createFramebuffer(gl, [this.occlusion[i]]);
			this.history[i] = createTexture(gl, GL_RGBA16F, width, height);
			this.historyFbo[i] = createFramebuffer(gl, [this.history[i]]);
		}
		this.fog = createTexture(gl, GL_RGBA16F, hw, hh, { filter: 'nearest' });
		this.fogDistance = createTexture(gl, GL_R16F, hw, hh, { filter: 'nearest' });
		this.fogFbo = createFramebuffer(gl, [this.fog, this.fogDistance]);
		for (let level = 0, bw = hw, bh = hh; level < 6 && bw > 8 && bh > 8; level++, bw >>= 1, bh >>= 1) {
			const texture = createTexture(gl, GL_RGBA16F, bw, bh);
			this.bloom.push({ texture, fbo: createFramebuffer(gl, [texture]), width: bw, height: bh });
		}
		this.prevViewProj = null;
		this.resetHistory = true;
	}

	private disposeTargets(): void {
		const gl = this.gl;
		const textures = [this.albedo, this.normal, this.depth, this.lit, this.distance, this.scene, ...this.occlusion, this.fog, this.fogDistance, ...this.history, ...this.bloom.map((b) => b.texture)].filter((t) => t);
		if (textures.length) gl.glDeleteTextures(textures.length, textures);
		const fbos = [this.gbuffer, this.litFbo, this.sceneFbo, ...this.occlusionFbo, this.fogFbo, ...this.historyFbo, ...this.bloom.map((b) => b.fbo)].filter((f) => f);
		if (fbos.length) gl.glDeleteFramebuffers(fbos.length, fbos);
		this.bloom = [];
	}

	// -- measuring: GPU time per pass, with timer queries (GL_TIME_ELAPSED) ----------------------------------------------
	/** Set to measure; `passTimes()` then gives each pass's average GPU time. */
	profile = false;
	private timing: string | null = null;
	private readonly pendingQueries: { pass: string; id: number }[] = [];
	private readonly passTotals = new Map<string, { ns: number; frames: number }>();

	/** Ends the pass being timed and starts timing `pass` (null: none). */
	private mark(pass: string | null): void {
		if (!this.profile && !this.timing) return;
		const gl = this.gl;
		if (this.timing) void gl.glEndQuery(GL_TIME_ELAPSED);
		this.timing = this.profile ? pass : null;
		if (this.timing) {
			const [id] = gl.glGenQueries(1);
			void gl.glBeginQuery(GL_TIME_ELAPSED, id);
			this.pendingQueries.push({ pass: this.timing, id });
		}
	}

	/** Reads the queries whose results have arrived (a few frames after they were issued). */
	private collect(): void {
		const gl = this.gl;
		while (this.pendingQueries.length) {
			const { pass, id } = this.pendingQueries[0];
			if (!gl.glGetQueryObjectuiv(id, GL_QUERY_RESULT_AVAILABLE)) break;
			const ns = gl.glGetQueryObjectuiv(id, GL_QUERY_RESULT) as number;
			const total = this.passTotals.get(pass) ?? { ns: 0, frames: 0 };
			total.ns += ns;
			total.frames++;
			this.passTotals.set(pass, total);
			gl.glDeleteQueries(1, [id]);
			this.pendingQueries.shift();
		}
	}

	/** Average GPU milliseconds per pass since the last call (and starts over). */
	passTimes(): Record<string, number> {
		const out: Record<string, number> = {};
		for (const [pass, total] of this.passTotals) out[pass] = total.frames ? total.ns / total.frames / 1e6 : 0;
		this.passTotals.clear();
		return out;
	}

	private fullscreen(): void {
		const gl = this.gl;
		gl.glBindVertexArray(0);
		gl.glDrawArrays(GL_TRIANGLES, 0, 3);
		this.draws++;
	}

	private drawTerrain(planes: Float32Array, eye: ArrayLike<number>): void {
		const gl = this.gl;
		gl.glBindVertexArray(this.terrainMesh.vao);
		for (const band of this.terrain.bands) {
			if (boxOutside(planes, band.min, band.max)) continue;
			// Bands are slices across the valley: how far along z is how far away.
			const far = Math.max(band.min[2] - eye[2], eye[2] - band.max[2]) > 70;
			const first = far ? band.coarseFirst : band.first, count = far ? band.coarseCount : band.count;
			gl.glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_INT, first * 4);
			this.triangles += count / 3;
			this.draws++;
		}
	}

	/** The light's view of cascade `c`: a box around a point ahead of the camera, moved in whole texels so that the
	 *  shadows' edges do not crawl as the camera moves. */
	private fitCascade(c: number, camera: Camera): void {
		const { radius, ahead } = CASCADES[c], f = camera.forward(), s = SUN_DIRECTION;
		const centre = [camera.eye[0] + f[0] * radius * ahead, camera.eye[1] + f[1] * radius * ahead, camera.eye[2] + f[2] * radius * ahead];
		this.cascadeEye[c] = [...camera.eye];
		// Light space: looking down the sun's rays from the origin.
		const view = lookAt([s[0], s[1], s[2]], [0, 0, 0], [0, 1, 0]);
		// `share` of the layer's width is used: the nearest cascade is redrawn every frame, and its cost goes with its area.
		const used = Math.round(this.shadowSize * CASCADES[c].share), k = used / this.shadowSize;
		const texel = (2 * radius) / used;
		const x = view[0] * centre[0] + view[4] * centre[1] + view[8] * centre[2];
		const y = view[1] * centre[0] + view[5] * centre[1] + view[9] * centre[2];
		const z = view[2] * centre[0] + view[6] * centre[1] + view[10] * centre[2];
		const sx = Math.round(x / texel) * texel, sy = Math.round(y / texel) * texel;
		// Deep towards the sun: at this hour a tree's shadow is four times its height.
		const proj = ortho(sx - radius, sx + radius, sy - radius, sy + radius, -z - 700, -z + radius + 60);
		const viewProj = mul(proj, view);
		this.lightViewProj[c] = viewProj;
		// To texture space: 0..1 in x, y and depth.
		const bias = new Float32Array([0.5 * k, 0, 0, 0, 0, 0.5 * k, 0, 0, 0, 0, 0.5, 0, 0.5 * k, 0.5 * k, 0.5, 1]);
		this.shadowMatrix[c] = mul(bias, viewProj);
	}

	/** Draws one frame into the default framebuffer (`outWidth` x `outHeight`: the canvas). */
	render(camera: Camera, time: number, outWidth: number, outHeight: number): void {
		const gl = this.gl, w = this.width, h = this.height, f = this.frame, P = this.programs, scatter = this.scatter;
		const high = this.quality === 'high';
		this.triangles = 0;
		this.draws = 0;
		if (scatter) scatter.triangles = scatter.draws = 0;

		// -- shadow cascades: which need redrawing (of the two wide ones, at most one in a frame) -----------------------
		const stale: number[] = [];
		for (let c = 0; c < 3; c++) {
			const at = this.cascadeEye[c];
			const moved = at ? Math.hypot(camera.eye[0] - at[0], camera.eye[1] - at[1], camera.eye[2] - at[2]) : Infinity;
			if (!this.shadowMatrix[c] || (c === 0 ? !this.skip.c0 || moved > 1 : moved > CASCADES[c].slack && (stale.length < 2 || moved > CASCADES[c].slack * 1.5))) {
				this.fitCascade(c, camera);
				stale.push(c);
			}
		}

		// -- the frame's uniforms -------------------------------------------------------------------------------------
		const view = camera.view();
		const proj = perspective((camera.fov * Math.PI) / 180, w / h, NEAR, FAR);
		const cleanViewProj = mul(proj, view);
		const jx = (halton((this.frameIndex % 8) + 1, 2) - 0.5) / w, jy = (halton((this.frameIndex % 8) + 1, 3) - 0.5) / h;
		const jittered = new Float32Array(proj);
		jittered[8] += jx * 2;
		jittered[9] += jy * 2;
		const viewProj = mul(jittered, view);
		f.set(viewProj, F.viewProj);
		f.set(invert(viewProj), F.invViewProj);
		f.set(this.prevViewProj ?? cleanViewProj, F.prevViewProj);
		f.set(view, F.view);
		f.set(jittered, F.proj);
		for (let c = 0; c < 3; c++) f.set(this.shadowMatrix[c], F.shadow + c * 16);
		f.set([camera.eye[0], camera.eye[1], camera.eye[2], time], F.camera);
		f.set([SUN_DIRECTION[0], SUN_DIRECTION[1], SUN_DIRECTION[2], this.frameIndex], F.sun);
		f.set([SUN_COLOR[0], SUN_COLOR[1], SUN_COLOR[2], this.exposure], F.sunColor);
		f.set([w, h, 1 / w, 1 / h], F.screen);
		f.set([jx, jy, f[F.jitter], f[F.jitter + 1]], F.jitter);
		f.set([CASCADES[0].reach, CASCADES[1].reach, CASCADES[2].reach, 1 / this.shadowSize], F.cascades);
		f.set([0.8, 0.6, 1, high ? 1 : 0], F.wind);
		f.set([NEAR, FAR, 0, 0], F.depth);
		gl.glBindBuffer(GL_UNIFORM_BUFFER, this.frameBuffer);
		gl.glBufferSubData(GL_UNIFORM_BUFFER, 0, f.byteLength, f);
		this.prevViewProj = cleanViewProj;
		const planes = frustumPlanes(viewProj);
		const lodScale = high ? 1 : 1.7;

		if (this.pendingQueries.length) this.collect();
		this.mark('shadows');
		// -- shadows --------------------------------------------------------------------------------------------------
		gl.glEnable(GL_DEPTH_TEST);
		gl.glDepthFunc(GL_LEQUAL);
		gl.glDepthMask(true);
		gl.glDisable(GL_CULL_FACE);
		gl.glEnable(GL_POLYGON_OFFSET_FILL);
		gl.glClearDepthf(1);
		for (const c of this.skip.shadow ? [] : stale) {
			const light = this.lightViewProj[c], lightPlanes = frustumPlanes(light);
			const used = Math.round(this.shadowSize * CASCADES[c].share);
			gl.glBindFramebuffer(GL_FRAMEBUFFER, this.shadowFbos[c]);
			gl.glViewport(0, 0, this.shadowSize, this.shadowSize);
			gl.glClear(GL_DEPTH_BUFFER_BIT);
			gl.glViewport(0, 0, used, used);
			gl.glPolygonOffset(1.5, 2 + c);
			if (scatter) {
				scatter.select(1 + c, lightPlanes, camera.eye, c, lodScale, SUN_DIRECTION);
				for (const p of [P.solidShadow, P.foliageShadow]) {
					p.use();
					gl.glUniformMatrix4fv(p.loc('uLightViewProj'), 1, false, light);
				}
				scatter.draw(1 + c, { solid: P.solidShadow, foliage: P.foliageShadow }, true);
			}
		}
		gl.glDisable(GL_POLYGON_OFFSET_FILL);

		this.mark('geometry: trees, stones, plants');
		// -- geometry -------------------------------------------------------------------------------------------------
		gl.glBindFramebuffer(GL_FRAMEBUFFER, this.gbuffer);
		gl.glViewport(0, 0, w, h);
		gl.glClearColor(0, 0, 0, 0);
		gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		if (scatter && !this.skip.scatter) {
			scatter.select(0, planes, camera.eye, -1, lodScale);
			scatter.draw(0, { solid: P.solid, foliage: P.foliage }, false);
		}
		this.mark('geometry: drifting leaves, animals');
		if (!this.skip.life) this.triangles += this.life.draw(P.drift, P.creature, high);
		this.mark('geometry: terrain');
		// The ground last: most of it is hidden behind what grows on it.
		gl.glEnable(GL_CULL_FACE);
		gl.glCullFace(GL_BACK);
		P.terrain.use();
		if (!this.skip.terrain) this.drawTerrain(planes, camera.eye);
		if (scatter) {
			this.triangles += scatter.triangles;
			this.draws += scatter.draws;
		}

		this.mark('ambient occlusion');
		// -- ambient occlusion, at half size ---------------------------------------------------------------------------
		gl.glDisable(GL_DEPTH_TEST);
		gl.glDisable(GL_CULL_FACE);
		gl.glDepthMask(false);
		gl.glViewport(0, 0, this.halfWidth, this.halfHeight);
		gl.glBindFramebuffer(GL_FRAMEBUFFER, this.occlusionFbo[0]);
		P.occlusion.use();
		bindTexture(gl, 0, GL_TEXTURE_2D, this.depth);
		bindTexture(gl, 1, GL_TEXTURE_2D, this.normal);
		this.fullscreen();
		gl.glBindFramebuffer(GL_FRAMEBUFFER, this.occlusionFbo[1]);
		P.occlusionBlur.use();
		bindTexture(gl, 0, GL_TEXTURE_2D, this.occlusion[0]);
		bindTexture(gl, 1, GL_TEXTURE_2D, this.depth);
		this.fullscreen();

		this.mark('lighting');
		// -- light ----------------------------------------------------------------------------------------------------
		gl.glViewport(0, 0, w, h);
		gl.glBindFramebuffer(GL_FRAMEBUFFER, this.litFbo);
		P.lighting.use();
		bindTexture(gl, 0, GL_TEXTURE_2D, this.albedo);
		bindTexture(gl, 1, GL_TEXTURE_2D, this.normal);
		bindTexture(gl, 2, GL_TEXTURE_2D, this.depth);
		bindTexture(gl, 3, GL_TEXTURE_2D, this.occlusion[1]);
		gl.glUniform1i(P.lighting.loc('uDebug'), this.debugMode);
		this.fullscreen();

		this.mark('water');
		// -- the river ------------------------------------------------------------------------------------------------
		// Copy the lit scene; the water is drawn over the copy and reads the original (what is seen through it).
		gl.glBindFramebuffer(GL_READ_FRAMEBUFFER, this.litFbo);
		gl.glReadBuffer(GL_COLOR_ATTACHMENT0);
		gl.glBindFramebuffer(GL_DRAW_FRAMEBUFFER, this.sceneFbo);
		gl.glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL_COLOR_BUFFER_BIT, GL_NEAREST);
		gl.glBindFramebuffer(GL_FRAMEBUFFER, this.sceneFbo);
		gl.glEnable(GL_DEPTH_TEST);
		gl.glDepthMask(true);
		P.water.use();
		bindTexture(gl, 0, GL_TEXTURE_2D, this.lit);
		bindTexture(gl, 1, GL_TEXTURE_2D, this.distance);
		if (!this.skip.water) this.waterMesh.draw();
		this.triangles += this.waterMesh.count / 3;
		this.draws++;
		gl.glDisable(GL_DEPTH_TEST);
		gl.glDepthMask(false);

		this.mark('haze, mist, light shafts');
		// -- haze, mist and light shafts: computed at half size, laid over the scene ----------------------------------
		gl.glViewport(0, 0, this.halfWidth, this.halfHeight);
		gl.glBindFramebuffer(GL_FRAMEBUFFER, this.fogFbo);
		P.fog.use();
		gl.glUniform4fv(P.fog.loc('uSpray'), 2, FALLS.flatMap((f) => [riverX(f.z + 1), waterLevel(f.z + f.length) + 0.5, f.z + f.length * 0.5 + 0.6, 1.5]));
		bindTexture(gl, 0, GL_TEXTURE_2D, this.distance);
		this.fullscreen();
		gl.glViewport(0, 0, w, h);
		gl.glBindFramebuffer(GL_FRAMEBUFFER, this.sceneFbo);
		gl.glEnable(GL_BLEND);
		gl.glBlendFunc(GL_ONE, GL_SRC_ALPHA);
		P.fogApply.use();
		bindTexture(gl, 0, GL_TEXTURE_2D, this.fog);
		bindTexture(gl, 1, GL_TEXTURE_2D, this.fogDistance);
		bindTexture(gl, 2, GL_TEXTURE_2D, this.distance);
		this.fullscreen();
		gl.glDisable(GL_BLEND);

		this.mark('temporal anti-aliasing');
		// -- temporal anti-aliasing -------------------------------------------------------------------------------------
		const now = this.frameIndex & 1, before = 1 - now;
		gl.glBindFramebuffer(GL_FRAMEBUFFER, this.historyFbo[now]);
		P.taa.use();
		bindTexture(gl, 0, GL_TEXTURE_2D, this.scene);
		bindTexture(gl, 1, GL_TEXTURE_2D, this.history[before]);
		bindTexture(gl, 2, GL_TEXTURE_2D, this.depth);
		gl.glUniform1f(P.taa.loc('uReset'), this.resetHistory ? 1 : 0);
		this.fullscreen();
		this.resetHistory = false;

		this.mark('bloom');
		// -- bloom ----------------------------------------------------------------------------------------------------
		P.bloom.use();
		let source = this.history[now], sw = w, sh = h;
		this.bloom.forEach((level, i) => {
			gl.glBindFramebuffer(GL_FRAMEBUFFER, level.fbo);
			gl.glViewport(0, 0, level.width, level.height);
			bindTexture(gl, 0, GL_TEXTURE_2D, source);
			gl.glUniform1i(P.bloom.loc('uMode'), i === 0 ? 0 : 1);
			gl.glUniform2f(P.bloom.loc('uTexel'), 1 / sw, 1 / sh);
			this.fullscreen();
			source = level.texture;
			sw = level.width;
			sh = level.height;
		});
		// Back up: each level is added onto the one above it.
		gl.glEnable(GL_BLEND);
		gl.glBlendFunc(GL_ONE, GL_ONE);
		gl.glUniform1i(P.bloom.loc('uMode'), 2);
		for (let i = this.bloom.length - 1; i > 0; i--) {
			const from = this.bloom[i], to = this.bloom[i - 1];
			gl.glBindFramebuffer(GL_FRAMEBUFFER, to.fbo);
			gl.glViewport(0, 0, to.width, to.height);
			bindTexture(gl, 0, GL_TEXTURE_2D, from.texture);
			gl.glUniform2f(P.bloom.loc('uTexel'), 1 / from.width, 1 / from.height);
			this.fullscreen();
		}
		gl.glDisable(GL_BLEND);

		this.mark('tonemap to the canvas');
		// -- to the canvas --------------------------------------------------------------------------------------------
		gl.glBindFramebuffer(GL_FRAMEBUFFER, 0);
		gl.glViewport(0, 0, outWidth, outHeight);
		const dbg = this.debugTexture;
		if (dbg) {
			const p = P.debug.use();
			bindTexture(gl, dbg.array ? 1 : 0, dbg.array ? GL_TEXTURE_2D_ARRAY : GL_TEXTURE_2D, dbg.texture);
			gl.glUniform4f(p.loc('uMode'), dbg.array ? 1 : 0, dbg.layer, dbg.mode, dbg.zoom);
			this.fullscreen();
		} else {
			P.tonemap.use();
			bindTexture(gl, 0, GL_TEXTURE_2D, this.history[now]);
			bindTexture(gl, 1, GL_TEXTURE_2D, this.bloom[0].texture);
			gl.glUniform4f(P.tonemap.loc('uGrade'), this.fade, 0.05 / Math.max(1, this.bloom.length), 0.5, 0);
			this.fullscreen();
		}
		this.mark(null);
		this.frameIndex++;
	}

	dispose(): void {
		const gl = this.gl;
		this.disposeTargets();
		disposeTextures(gl, this.textures);
		disposeImageBasedLight(gl, this.ibl);
		this.scatter?.dispose();
		gl.glDeleteTextures(2, [this.shadowMap, this.white]);
		gl.glDeleteFramebuffers(3, this.shadowFbos);
		for (const p of Object.values(this.programs)) p.dispose();
		this.terrainMesh.dispose();
		this.waterMesh.dispose();
		this.life.dispose();
		gl.glDeleteBuffers(1, [this.frameBuffer]);
	}
}
