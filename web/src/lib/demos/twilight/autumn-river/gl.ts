// Small GL helpers that belong to this demo: compiling programs, textures, framebuffers and meshes.
// Everything here is plain OpenGL ES 3.2 through Twilight's `gl.glXxx` calls; nothing is hidden behind an engine.

import {
	type TwilightGL,
	GL_ARRAY_BUFFER, GL_CLAMP_TO_EDGE, GL_COLOR_ATTACHMENT0, GL_COMPILE_STATUS, GL_DEPTH_ATTACHMENT, GL_DYNAMIC_DRAW,
	GL_ELEMENT_ARRAY_BUFFER, GL_FLOAT, GL_FRAGMENT_SHADER, GL_FRAMEBUFFER, GL_FRAMEBUFFER_COMPLETE, GL_LINEAR,
	GL_LINEAR_MIPMAP_LINEAR, GL_LINK_STATUS, GL_NEAREST, GL_NONE, GL_REPEAT, GL_STATIC_DRAW, GL_TEXTURE_2D,
	GL_TEXTURE_2D_ARRAY, GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_TEXTURE_MIN_FILTER, GL_TEXTURE_WRAP_R,
	GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_TEXTURE0, GL_TRIANGLES, GL_UNSIGNED_INT, GL_UNSIGNED_SHORT, GL_VERTEX_SHADER
} from '@worldeditaxe/twilight-web';
import { shaderSource } from './shaders';

export type GL = TwilightGL;

// -- programs ---------------------------------------------------------------------------------------------------------

function compile(gl: GL, type: number, file: string, defines: string): number {
	const shader = gl.glCreateShader(type);
	gl.glShaderSource(shader, 1, [shaderSource(file, defines)], null);
	gl.glCompileShader(shader);
	if (!gl.glGetShaderiv(shader, GL_COMPILE_STATUS)) {
		const log = gl.glGetShaderInfoLog(shader);
		gl.glDeleteShader(shader);
		throw new Error(`shaders/${file}: ${log}`);
	}
	return shader;
}

/** A linked program and its uniform locations (looked up once, by name). */
export class Program {
	readonly id: number;
	private readonly locations = new Map<string, number>();

	/** `defines` are lines put after `#version` (e.g. "#define SHADOW_PASS"). */
	constructor(private readonly gl: GL, vertexFile: string, fragmentFile: string, defines = '') {
		const vs = compile(gl, GL_VERTEX_SHADER, vertexFile, defines);
		const fs = compile(gl, GL_FRAGMENT_SHADER, fragmentFile, defines);
		this.id = gl.glCreateProgram();
		gl.glAttachShader(this.id, vs);
		gl.glAttachShader(this.id, fs);
		gl.glLinkProgram(this.id);
		gl.glDeleteShader(vs);
		gl.glDeleteShader(fs);
		if (!gl.glGetProgramiv(this.id, GL_LINK_STATUS)) {
			const log = gl.glGetProgramInfoLog(this.id);
			gl.glDeleteProgram(this.id);
			throw new Error(`${vertexFile} + ${fragmentFile}: ${log}`);
		}
	}

	use(): this {
		this.gl.glUseProgram(this.id);
		return this;
	}

	loc(name: string): number {
		let l = this.locations.get(name);
		if (l === undefined) {
			l = this.gl.glGetUniformLocation(this.id, name);
			this.locations.set(name, l);
		}
		return l;
	}

	dispose(): void {
		this.gl.glDeleteProgram(this.id);
	}
}

// -- textures ---------------------------------------------------------------------------------------------------------

export interface TextureOptions {
	target?: number;
	/** Mip levels (default 1). */
	levels?: number;
	/** Layers of a 2D array. */
	layers?: number;
	filter?: 'nearest' | 'linear' | 'mipmap';
	wrap?: 'clamp' | 'repeat';
}

/** The texture unit textures are made and filled on (the shaders use units below it). */
export const SCRATCH_UNIT = 15;

/** Immutable storage (glTexStorage) with its sampling state. */
export function createTexture(gl: GL, internalFormat: number, width: number, height: number, options: TextureOptions = {}): number {
	const target = options.target ?? (options.layers ? GL_TEXTURE_2D_ARRAY : GL_TEXTURE_2D);
	const [texture] = gl.glGenTextures(1);
	// Made on a unit of its own, so that no texture a shader is using gets unbound; it stays bound there for uploads.
	gl.glActiveTexture(GL_TEXTURE0 + SCRATCH_UNIT);
	gl.glBindTexture(target, texture);
	if (target === GL_TEXTURE_2D_ARRAY) gl.glTexStorage3D(target, options.levels ?? 1, internalFormat, width, height, options.layers ?? 1);
	else gl.glTexStorage2D(target, options.levels ?? 1, internalFormat, width, height);
	const filter = options.filter ?? 'linear';
	gl.glTexParameteri(target, GL_TEXTURE_MIN_FILTER, filter === 'nearest' ? GL_NEAREST : filter === 'mipmap' ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR);
	gl.glTexParameteri(target, GL_TEXTURE_MAG_FILTER, filter === 'nearest' ? GL_NEAREST : GL_LINEAR);
	const wrap = options.wrap === 'repeat' ? GL_REPEAT : GL_CLAMP_TO_EDGE;
	gl.glTexParameteri(target, GL_TEXTURE_WRAP_S, wrap);
	gl.glTexParameteri(target, GL_TEXTURE_WRAP_T, wrap);
	if (target === GL_TEXTURE_CUBE_MAP) gl.glTexParameteri(target, GL_TEXTURE_WRAP_R, wrap);
	return texture;
}

/** Binds `texture` to a texture unit (the shaders name their units with `layout(binding = n)`). */
export function bindTexture(gl: GL, unit: number, target: number, texture: number): void {
	gl.glActiveTexture(GL_TEXTURE0 + unit);
	gl.glBindTexture(target, texture);
}

export const mipLevels = (width: number, height = width): number => Math.floor(Math.log2(Math.max(width, height))) + 1;

// -- framebuffers -----------------------------------------------------------------------------------------------------

/** A framebuffer over 2D textures: `colors` go to GL_COLOR_ATTACHMENT0.., `depth` (optional) to the depth attachment. */
export function createFramebuffer(gl: GL, colors: number[], depth = 0): number {
	const [fbo] = gl.glGenFramebuffers(1);
	gl.glBindFramebuffer(GL_FRAMEBUFFER, fbo);
	colors.forEach((texture, i) => gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i, GL_TEXTURE_2D, texture, 0));
	if (depth) gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depth, 0);
	gl.glDrawBuffers(Math.max(1, colors.length), colors.length ? colors.map((_, i) => GL_COLOR_ATTACHMENT0 + i) : [GL_NONE]);
	checkFramebuffer(gl, 'framebuffer');
	return fbo;
}

export function checkFramebuffer(gl: GL, what: string): void {
	const status = gl.glCheckFramebufferStatus(GL_FRAMEBUFFER);
	if (status !== GL_FRAMEBUFFER_COMPLETE) throw new Error(`${what}: incomplete framebuffer (0x${status.toString(16)})`);
}

// -- meshes -----------------------------------------------------------------------------------------------------------

/** Floats per vertex: position (3), normal (3), uv (2), extra (4: what it means depends on the material, see mesh.ts). */
export const VERTEX_FLOATS = 12;
/** Floats per instance: position and scale (4), rotation quaternion xyz and a random seed (4). */
export const INSTANCE_FLOATS = 8;

export interface MeshData {
	vertices: Float32Array;
	indices: Uint32Array;
}

/** Vertex and index buffers on the GPU; vertex arrays are made per use (plain, or with a buffer of instances). */
export class Mesh {
	readonly vbo: number;
	readonly ibo: number;
	readonly count: number;
	readonly indexType: number;
	readonly vao: number;

	constructor(private readonly gl: GL, data: MeshData) {
		[this.vbo, this.ibo] = gl.glGenBuffers(2);
		const vertexCount = data.vertices.length / VERTEX_FLOATS;
		this.count = data.indices.length;
		this.indexType = vertexCount <= 65536 ? GL_UNSIGNED_SHORT : GL_UNSIGNED_INT;
		[this.vao] = gl.glGenVertexArrays(1);
		gl.glBindVertexArray(this.vao);
		gl.glBindBuffer(GL_ARRAY_BUFFER, this.vbo);
		gl.glBufferData(GL_ARRAY_BUFFER, data.vertices.byteLength, data.vertices, GL_STATIC_DRAW);
		this.vertexPointers();
		gl.glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, this.ibo);
		const indices = this.indexType === GL_UNSIGNED_SHORT ? new Uint16Array(data.indices) : data.indices;
		gl.glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.byteLength, indices, GL_STATIC_DRAW);
		gl.glBindVertexArray(0);
	}

	private vertexPointers(): void {
		const gl = this.gl, stride = VERTEX_FLOATS * 4;
		gl.glEnableVertexAttribArray(0);
		gl.glVertexAttribPointer(0, 3, GL_FLOAT, false, stride, 0);
		gl.glEnableVertexAttribArray(1);
		gl.glVertexAttribPointer(1, 3, GL_FLOAT, false, stride, 12);
		gl.glEnableVertexAttribArray(2);
		gl.glVertexAttribPointer(2, 2, GL_FLOAT, false, stride, 24);
		gl.glEnableVertexAttribArray(3);
		gl.glVertexAttribPointer(3, 4, GL_FLOAT, false, stride, 32);
	}

	/** A vertex array of this mesh with `instances` (a buffer of INSTANCE_FLOATS per instance) on attributes 4 and 5. */
	instancedVao(instances: number): number {
		const gl = this.gl;
		const [vao] = gl.glGenVertexArrays(1);
		gl.glBindVertexArray(vao);
		gl.glBindBuffer(GL_ARRAY_BUFFER, this.vbo);
		this.vertexPointers();
		gl.glBindBuffer(GL_ARRAY_BUFFER, instances);
		for (let i = 0; i < 2; i++) {
			gl.glEnableVertexAttribArray(4 + i);
			gl.glVertexAttribPointer(4 + i, 4, GL_FLOAT, false, INSTANCE_FLOATS * 4, i * 16);
			gl.glVertexAttribDivisor(4 + i, 1);
		}
		gl.glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, this.ibo);
		gl.glBindVertexArray(0);
		return vao;
	}

	draw(): void {
		this.gl.glBindVertexArray(this.vao);
		this.gl.glDrawElements(GL_TRIANGLES, this.count, this.indexType, 0);
	}

	dispose(): void {
		this.gl.glDeleteBuffers(2, [this.vbo, this.ibo]);
		this.gl.glDeleteVertexArrays(1, [this.vao]);
	}
}

/** A buffer of instances that is rewritten when the set of visible instances changes. */
export function createInstanceBuffer(gl: GL, capacity: number): number {
	const [buffer] = gl.glGenBuffers(1);
	gl.glBindBuffer(GL_ARRAY_BUFFER, buffer);
	gl.glBufferData(GL_ARRAY_BUFFER, capacity * INSTANCE_FLOATS * 4, null, GL_DYNAMIC_DRAW);
	return buffer;
}
