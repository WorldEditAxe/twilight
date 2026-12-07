// The GLSL of the street, as text (Vite's ?raw), with `#include "file"` pasted in here: glslang in the page has no
// file system to look in.

const files = import.meta.glob<string>('./*.{glsl,vert,frag}', { query: '?raw', import: 'default', eager: true });

export type ShaderStage = 'vertex' | 'fragment';
export const stageOf = (file: string): ShaderStage => (file.endsWith('.vert') ? 'vertex' : 'fragment');

/** The source of `file` with its includes resolved and `defines` set after the #version line. */
export function shaderSource(file: string, defines: string[] = []): string {
	const text = files[`./${file}`];
	if (text === undefined) throw new Error(`no shader ${file}`);
	const resolved = text.replace(/^[ \t]*#include "([^"]+)"[ \t]*$/gm, (_, name: string) => {
		const included = files[`./${name}`];
		if (included === undefined) throw new Error(`${file} includes ${name}, which does not exist`);
		return included;
	});
	if (!defines.length) return resolved;
	return resolved.replace(/^(#version[^\n]*\n)/, `$1${defines.map((d) => `#define ${d}\n`).join('')}`);
}
