// The GLSL of the reef, as text (Vite's ?raw), with `#include "file"` resolved here: glslang in the page has no file
// system to look in.

import common from './common.glsl?raw';
import scene from './scene.glsl?raw';
import post from './post.glsl?raw';
import fishCommon from './fish.glsl?raw';
import fullscreenVert from './fullscreen.vert?raw';
import waves from './waves.glsl?raw';
import causticsVert from './caustics.vert?raw';
import causticsFrag from './caustics.frag?raw';
import reefVert from './reef.vert?raw';
import reefFrag from './reef.frag?raw';
import shadowFrag from './shadow.frag?raw';
import skyFrag from './sky.frag?raw';
import fishComp from './fish.comp?raw';
import fishDrawsComp from './fish-draws.comp?raw';
import fishVert from './fish.vert?raw';
import fishFrag from './fish.frag?raw';
import snowVert from './snow.vert?raw';
import snowFrag from './snow.frag?raw';
import bubblesVert from './bubbles.vert?raw';
import bubblesFrag from './bubbles.frag?raw';
import raysFrag from './rays.frag?raw';
import taaFrag from './taa.frag?raw';
import meterFrag from './meter.frag?raw';
import bloomFrag from './bloom.frag?raw';
import dofFrag from './dof.frag?raw';
import compositeFrag from './composite.frag?raw';

export const SHADER_FILES: Record<string, string> = {
	'common.glsl': common,
	'scene.glsl': scene,
	'post.glsl': post,
	'fish.glsl': fishCommon,
	'fullscreen.vert': fullscreenVert,
	'waves.glsl': waves,
	'caustics.vert': causticsVert,
	'caustics.frag': causticsFrag,
	'reef.vert': reefVert,
	'reef.frag': reefFrag,
	'shadow.frag': shadowFrag,
	'sky.frag': skyFrag,
	'fish.comp': fishComp,
	'fish-draws.comp': fishDrawsComp,
	'fish.vert': fishVert,
	'fish.frag': fishFrag,
	'snow.vert': snowVert,
	'snow.frag': snowFrag,
	'bubbles.vert': bubblesVert,
	'bubbles.frag': bubblesFrag,
	'rays.frag': raysFrag,
	'taa.frag': taaFrag,
	'meter.frag': meterFrag,
	'bloom.frag': bloomFrag,
	'dof.frag': dofFrag,
	'composite.frag': compositeFrag
};

export type ShaderStage = 'vertex' | 'fragment' | 'compute';

export const stageOf = (file: string): ShaderStage =>
	file.endsWith('.vert') ? 'vertex' : file.endsWith('.comp') ? 'compute' : 'fragment';

/** The source of `file` with its includes pasted in and `defines` set after the #version line. */
export function shaderSource(file: string, defines: string[] = []): string {
	const text = SHADER_FILES[file];
	if (text === undefined) throw new Error(`no shader ${file}`);
	const resolved = text.replace(/^[ \t]*#include "([^"]+)"[ \t]*$/gm, (_, name: string) => {
		const included = SHADER_FILES[name];
		if (included === undefined) throw new Error(`${file} includes ${name}, which does not exist`);
		return included;
	});
	if (!defines.length) return resolved;
	return resolved.replace(/^(#version[^\n]*\n)/, `$1${defines.map((d) => `#define ${d}\n`).join('')}`);
}
