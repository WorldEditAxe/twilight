// The GLSL of the demo as text (Vite's ?raw). `#include "file"` is resolved here, and a program's `#define`s are put
// right after the `#version` line.

const files = import.meta.glob<string>(['./*.glsl', './*.vert', './*.frag'], { query: '?raw', import: 'default', eager: true });

function read(name: string, seen: string[]): string {
	const text = files[`./${name}`];
	if (text === undefined) throw new Error(`shaders/${name}: no such file`);
	if (seen.includes(name)) throw new Error(`shaders/${name}: included recursively`);
	return text.replace(/^[ \t]*#include "([^"]+)"[ \t]*$/gm, (_, file: string) => read(file, [...seen, name]));
}

export function shaderSource(name: string, defines = ''): string {
	const text = read(name, []);
	if (!defines) return text;
	const end = text.indexOf('\n') + 1;
	return text.slice(0, end) + defines + '\n' + text.slice(end);
}
