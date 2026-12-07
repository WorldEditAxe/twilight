// The hamlet's moving parts.
//
//   the mill's water wheel   the stream pushes its float boards along, so it turns, slowly and for ever. Its mesh is
//                            built like everything else (hamlet.ts buildWheel) and drawn with the architecture's
//                            fragment shader; only the vertex shader differs, by one matrix. Its axle goes on into
//                            the hut and turns the stones there (mill.ts): the wallower, the spindle and the runner
//                            stone are a second mesh, turning four times as fast around the spindle
//   smoke                    from the farmhouse's roof and from the vent over the main house's hearth: somebody keeps
//                            a fire in, even if nobody is to be seen
//   the orchard's shadows    its crowns are ground cards, which cast none: here they are drawn into the sun's depth map

import {
	GL_ARRAY_BUFFER, GL_ELEMENT_ARRAY_BUFFER, GL_FLOAT, GL_STATIC_DRAW, GL_TRIANGLES, GL_TRIANGLE_STRIP,
	GL_UNSIGNED_INT
} from '@worldeditaxe/twilight-web';
import { SMOKE_VENT } from './architecture.ts';
import { FARM_SMOKE, MILL, ORCHARD_CARDS, buildWheel } from './hamlet.ts';
import { GEAR, buildMillDrive } from './mill.ts';
import { MeshBuilder, placement } from './mesh.ts';
import { compose, rotation, translation } from './shapes.ts';
import type { DrawInfo, Extra } from './renderer.ts';
import type { TwilightGL } from '@worldeditaxe/twilight-web';

import wheelVert from './shaders/wheel.vert?raw';
import propsFrag from './shaders/props.frag?raw';
import cardsVert from './shaders/cards.vert?raw';
import smokeVert from './shaders/smoke.vert?raw';
import smokeFrag from './shaders/smoke.frag?raw';

let gl: TwilightGL | null = null;
let vao = 0, count = 0, driveVao = 0, driveCount = 0, cardsVao = 0, emptyVao = 0;
let lit = 0, depth = 0, cardsDepth = 0, smoke = 0, uLit = -1, uDepth = -1, uSmoke = -1;
let model = placement(0, 0, 0), driveModel = placement(0, 0, 0);
const PUFFS = 36;

/** The wheel's angle at a time (rad). */
export const wheelAngle = (time: number) => time * MILL.speed;

export const hamletExtra: Extra = {
	init(ctx) {
		gl = ctx.gl;
		lit = ctx.program('wheel', wheelVert, propsFrag);
		depth = ctx.program('wheelDepth', wheelVert, ctx.depthFragment, ['SHADOW_PASS']);
		cardsDepth = ctx.program('orchardDepth', cardsVert, ctx.depthFragment, ['SHADOW_PASS', 'CUTOUT']);
		smoke = ctx.program('smoke', smokeVert, smokeFrag);
		uLit = gl.glGetUniformLocation(lit, 'uModel');
		uDepth = gl.glGetUniformLocation(depth, 'uModel');
		uSmoke = gl.glGetUniformLocation(smoke, 'uOrigin');
		// A mesh as the architecture's: position 3f, normal 3f, uv 2f, material + occlusion 2f.
		const upload = (build: (b: MeshBuilder) => void): [number, number] => {
			const b = new MeshBuilder();
			build(b);
			const mesh = b.finish();
			const [made] = gl!.glGenVertexArrays(1);
			gl!.glBindVertexArray(made);
			const [vertices, indices] = gl!.glGenBuffers(2);
			gl!.glBindBuffer(GL_ARRAY_BUFFER, vertices);
			gl!.glBufferData(GL_ARRAY_BUFFER, mesh.vertices, GL_STATIC_DRAW);
			let offset = 0;
			[3, 3, 2, 2].forEach((size, i) => {
				gl!.glEnableVertexAttribArray(i);
				gl!.glVertexAttribPointer(i, size, GL_FLOAT, false, MeshBuilder.STRIDE * 4, offset);
				offset += size * 4;
			});
			gl!.glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indices);
			gl!.glBufferData(GL_ELEMENT_ARRAY_BUFFER, mesh.indices, GL_STATIC_DRAW);
			return [made, mesh.indices.length];
		};
		[vao, count] = upload(buildWheel);
		[driveVao, driveCount] = upload(buildMillDrive);
		[cardsVao, emptyVao] = gl.glGenVertexArrays(2);
		const [cards] = gl.glGenBuffers(1);
		// The orchard's cards: three vec4 per instance, as cards.vert reads them.
		gl.glBindVertexArray(cardsVao);
		gl.glBindBuffer(GL_ARRAY_BUFFER, cards);
		gl.glBufferData(GL_ARRAY_BUFFER, new Float32Array(ORCHARD_CARDS), GL_STATIC_DRAW);
		for (let i = 0; i < 3; i++) {
			gl.glEnableVertexAttribArray(i);
			gl.glVertexAttribPointer(i, 4, GL_FLOAT, false, 48, i * 16);
			gl.glVertexAttribDivisor(i, 1);
		}
	},
	update(_view, info: DrawInfo) {
		// The bottom of the wheel moves downstream (the mill's +X).
		model = compose(placement(MILL.x, MILL.y, MILL.z, MILL.yaw), rotation('z', wheelAngle(info.time)));
		// The wallower's staves are carried along by the pit wheel's cogs: as much faster as it has fewer of them.
		driveModel = compose(compose(placement(MILL.x, 0, MILL.z, MILL.yaw), translation(0, 0, GEAR.spindle)), rotation('y', wheelAngle(info.time) * (GEAR.cogs / GEAR.staves)));
	},
	draw(pass) {
		if (!gl) return;
		if (pass === 'transparent') {
			gl.glUseProgram(smoke);
			gl.glBindVertexArray(emptyVao);
			for (const [vent, amount] of [[FARM_SMOKE, 1], [SMOKE_VENT, 0.8]] as const) {
				gl.glUniform4f(uSmoke, vent[0], vent[1], vent[2], amount);
				gl.glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, PUFFS);
			}
			return;
		}
		const shadow = pass === 'shadow';
		gl.glUseProgram(shadow ? depth : lit);
		gl.glUniformMatrix4fv(shadow ? uDepth : uLit, 1, false, model);
		gl.glBindVertexArray(vao);
		gl.glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_INT, 0);
		gl.glUniformMatrix4fv(shadow ? uDepth : uLit, 1, false, driveModel);
		gl.glBindVertexArray(driveVao);
		gl.glDrawElements(GL_TRIANGLES, driveCount, GL_UNSIGNED_INT, 0);
		if (shadow) {
			gl.glUseProgram(cardsDepth);
			gl.glBindVertexArray(cardsVao);
			gl.glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, ORCHARD_CARDS.length / 12);
		}
	}
};
