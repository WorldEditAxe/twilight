// Image-based lighting, computed once at start-up from the sky model (shaders/sky.glsl):
//   environment   the surroundings as a cube map; each mip level is blurred for a rougher surface (GGX)
//   irradiance    for every direction, the light of the whole hemisphere around it
//   brdf          the split-sum table: (n.v, roughness) -> scale and bias of F0

import {
	GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER, GL_RG16F, GL_RGBA16F, GL_TEXTURE_2D,
	GL_TEXTURE_CUBE_MAP, GL_TEXTURE_CUBE_MAP_POSITIVE_X, GL_TRIANGLES
} from '@worldeditaxe/twilight-web';
import { bindTexture, createTexture, Program, SCRATCH_UNIT, type GL } from './gl';
import { UNIT } from './textures';

export interface ImageBasedLight {
	environment: number;
	irradiance: number;
	brdf: number;
}

/** Mip levels of the environment map (ENVIRONMENT_LEVELS in shaders/lighting.glsl): roughness 0 .. 1. */
const LEVELS = 6;

export function createImageBasedLight(gl: GL): ImageBasedLight {
	const size = 128;
	const source = createTexture(gl, GL_RGBA16F, size, size, { target: GL_TEXTURE_CUBE_MAP, levels: 8, filter: 'mipmap' });
	const environment = createTexture(gl, GL_RGBA16F, size, size, { target: GL_TEXTURE_CUBE_MAP, levels: LEVELS, filter: 'mipmap' });
	const irradiance = createTexture(gl, GL_RGBA16F, 16, 16, { target: GL_TEXTURE_CUBE_MAP });
	const brdf = createTexture(gl, GL_RG16F, 64, 64);

	const [fbo] = gl.glGenFramebuffers(1);
	gl.glBindFramebuffer(GL_FRAMEBUFFER, fbo);
	gl.glBindVertexArray(0);                       // the full-screen triangle has no attributes (fullscreen.vert)
	const program = new Program(gl, 'fullscreen.vert', 'ibl.frag').use();
	const faces = (texture: number, level: number, faceSize: number, mode: number, roughness: number): void => {
		gl.glViewport(0, 0, faceSize, faceSize);
		gl.glUniform1i(program.loc('uMode'), mode);
		gl.glUniform1f(program.loc('uRoughness'), roughness);
		for (let face = 0; face < 6; face++) {
			gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_CUBE_MAP_POSITIVE_X + face, texture, level);
			gl.glUniform1i(program.loc('uFace'), face);
			gl.glDrawArrays(GL_TRIANGLES, 0, 3);
		}
	};

	// The surroundings, with mip maps to draw blurred samples from.
	faces(source, 0, size, 0, 0);
	bindTexture(gl, SCRATCH_UNIT, GL_TEXTURE_CUBE_MAP, source);
	gl.glGenerateMipmap(GL_TEXTURE_CUBE_MAP);
	bindTexture(gl, 0, GL_TEXTURE_CUBE_MAP, source);
	for (let level = 0; level < LEVELS; level++) faces(environment, level, size >> level, level === 0 ? 0 : 1, level / (LEVELS - 1));
	faces(irradiance, 0, 16, 2, 0);

	gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, brdf, 0);
	gl.glViewport(0, 0, 64, 64);
	gl.glUniform1i(program.loc('uMode'), 3);
	gl.glDrawArrays(GL_TRIANGLES, 0, 3);

	program.dispose();
	gl.glBindFramebuffer(GL_FRAMEBUFFER, 0);
	gl.glDeleteFramebuffers(1, [fbo]);
	gl.glDeleteTextures(1, [source]);
	bindTexture(gl, UNIT.environment, GL_TEXTURE_CUBE_MAP, environment);
	bindTexture(gl, UNIT.irradiance, GL_TEXTURE_CUBE_MAP, irradiance);
	bindTexture(gl, UNIT.brdf, GL_TEXTURE_2D, brdf);
	return { environment, irradiance, brdf };
}

export function disposeImageBasedLight(gl: GL, ibl: ImageBasedLight): void {
	gl.glDeleteTextures(3, [ibl.environment, ibl.irradiance, ibl.brdf]);
}
