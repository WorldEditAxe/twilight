// The textures the scene is painted with, all made at start-up: a tile of random numbers, the river as a table,
// the ground and bark materials and the atlas of leaves (drawn by shaders/matgen.frag and shaders/atlas.frag).

import {
	GL_COLOR_ATTACHMENT0, GL_EXTENSIONS, GL_FLOAT, GL_FRAMEBUFFER, GL_LINEAR, GL_RGBA, GL_RGBA16F, GL_RGBA8, GL_TEXTURE_2D,
	GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_TEXTURE_MAX_ANISOTROPY, GL_TEXTURE_MAX_LEVEL, GL_TRIANGLES, GL_UNSIGNED_BYTE
} from '@worldeditaxe/twilight-web';
import { bindTexture, checkFramebuffer, createTexture, mipLevels, Program, SCRATCH_UNIT, type GL } from './gl';
import { Random } from './math';
import { flowSpeed, riverHalfWidth, riverX, waterLevel } from './world';

/** Layers of the material arrays (the order of matgen.frag). */
export const MATERIAL = { gravel: 0, litter: 1, moss: 2, rock: 3, soil: 4, barkOak: 5, barkBirch: 6, barkMaple: 7 } as const;
const MATERIAL_LAYERS = 8;

/** The river table covers z from RIVER_Z0 over RIVER_LENGTH metres (the same constants are in shaders/frame.glsl). */
export const RIVER_Z0 = -260, RIVER_LENGTH = 520;

/** Texture units the shaders expect these on (`layout(binding = n)`). */
export const UNIT = { materials: 4, materialNormals: 5, atlas: 6, noise: 7, river: 8, shadow: 9, irradiance: 10, environment: 11, brdf: 12 } as const;

export interface SceneTextures {
	noise: number;
	river: number;
	materials: number;
	materialNormals: number;
	atlas: number;
}

function noiseTile(gl: GL): number {
	const size = 256, random = new Random(7);
	const data = new Uint8Array(size * size * 4);
	for (let i = 0; i < size * size; i++) {
		data[i * 4] = random.next() * 256;
		data[i * 4 + 2] = random.next() * 256;
		data[i * 4 + 3] = random.next() * 256;
	}
	// Green is red shifted by (37, 17): two fetches then give smooth noise in three dimensions (frame.glsl, vnoise3).
	for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) data[(y * size + x) * 4 + 1] = data[(((y + 17) % size) * size + ((x + 37) % size)) * 4];
	const texture = createTexture(gl, GL_RGBA8, size, size, { levels: mipLevels(size), filter: 'mipmap', wrap: 'repeat' });
	gl.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, size, size, GL_RGBA, GL_UNSIGNED_BYTE, data);
	gl.glGenerateMipmap(GL_TEXTURE_2D);
	return texture;
}

function riverTable(gl: GL): number {
	const size = 4096, data = new Float32Array(size * 4);
	for (let i = 0; i < size; i++) {
		const z = RIVER_Z0 + ((i + 0.5) / size) * RIVER_LENGTH;
		data.set([riverX(z), waterLevel(z), riverHalfWidth(z), flowSpeed(z)], i * 4);
	}
	const texture = createTexture(gl, GL_RGBA16F, size, 1);
	gl.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, size, 1, GL_RGBA, GL_FLOAT, data);
	return texture;
}

export function createTextures(gl: GL): SceneTextures {
	const anisotropic = (gl.glGetString(GL_EXTENSIONS) ?? '').includes('texture_filter_anisotropic');
	const noise = noiseTile(gl);
	const river = riverTable(gl);
	bindTexture(gl, UNIT.noise, GL_TEXTURE_2D, noise);
	bindTexture(gl, UNIT.river, GL_TEXTURE_2D, river);

	const [fbo] = gl.glGenFramebuffers(1);
	gl.glBindFramebuffer(GL_FRAMEBUFFER, fbo);
	gl.glBindVertexArray(0);                       // the full-screen triangle has no attributes (fullscreen.vert)

	// -- materials: colour + height, then normal + roughness + occlusion from the height ----------------------------
	const size = 1024, levels = mipLevels(size);
	const materials = createTexture(gl, GL_RGBA8, size, size, { layers: MATERIAL_LAYERS, levels, filter: 'mipmap', wrap: 'repeat' });
	const materialNormals = createTexture(gl, GL_RGBA8, size, size, { layers: MATERIAL_LAYERS, levels, filter: 'mipmap', wrap: 'repeat' });
	gl.glViewport(0, 0, size, size);
	const paint = new Program(gl, 'fullscreen.vert', 'matgen.frag').use();
	for (let layer = 0; layer < MATERIAL_LAYERS; layer++) {
		gl.glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, materials, 0, layer);
		if (layer === 0) checkFramebuffer(gl, 'materials');
		gl.glUniform1i(paint.loc('uLayer'), layer);
		gl.glDrawArrays(GL_TRIANGLES, 0, 3);
	}
	paint.dispose();
	const relief = new Program(gl, 'fullscreen.vert', 'matnormal.frag').use();
	bindTexture(gl, 0, GL_TEXTURE_2D_ARRAY, materials);
	for (let layer = 0; layer < MATERIAL_LAYERS; layer++) {
		gl.glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, materialNormals, 0, layer);
		gl.glUniform1i(relief.loc('uLayer'), layer);
		gl.glDrawArrays(GL_TRIANGLES, 0, 3);
	}
	relief.dispose();
	for (const texture of [materials, materialNormals]) {
		bindTexture(gl, SCRATCH_UNIT, GL_TEXTURE_2D_ARRAY, texture);
		gl.glGenerateMipmap(GL_TEXTURE_2D_ARRAY);
		if (anisotropic) gl.glTexParameterf(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAX_ANISOTROPY, 8);
	}

	// -- the atlas of leaves ----------------------------------------------------------------------------------------
	const atlasSize = 2048;
	const atlas = createTexture(gl, GL_RGBA8, atlasSize, atlasSize, { levels: mipLevels(atlasSize), filter: 'mipmap' });
	// Below 32 pixels per tile the tiles would run into each other.
	gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 4);
	gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
	if (anisotropic) gl.glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY, 4);
	gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, atlas, 0);
	gl.glViewport(0, 0, atlasSize, atlasSize);
	const leaves = new Program(gl, 'fullscreen.vert', 'atlas.frag').use();
	gl.glDrawArrays(GL_TRIANGLES, 0, 3);
	leaves.dispose();
	bindTexture(gl, SCRATCH_UNIT, GL_TEXTURE_2D, atlas);
	gl.glGenerateMipmap(GL_TEXTURE_2D);

	gl.glBindFramebuffer(GL_FRAMEBUFFER, 0);
	gl.glDeleteFramebuffers(1, [fbo]);
	bindTexture(gl, UNIT.materials, GL_TEXTURE_2D_ARRAY, materials);
	bindTexture(gl, UNIT.materialNormals, GL_TEXTURE_2D_ARRAY, materialNormals);
	bindTexture(gl, UNIT.atlas, GL_TEXTURE_2D, atlas);
	return { noise, river, materials, materialNormals, atlas };
}

export function disposeTextures(gl: GL, t: SceneTextures): void {
	gl.glDeleteTextures(5, [t.noise, t.river, t.materials, t.materialNormals, t.atlas]);
}
