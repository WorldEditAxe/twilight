// Developer probe: calls GL commands through the facade and prints the results (what the marshalling returns).
//   node probe.mjs <platform_web.wasm> 'glGenTextures(3)' 'glGetShaderInfoLog(1)' ...
// Each argument is a JS expression in which `gl` is a throwOnError:false context; commands are awaited.
import { create, globals } from 'webgpu';
import { readFileSync } from 'node:fs';
import { loadTwilight } from './loader.mjs';
import { createGL } from './facade.mjs';

Object.assign(globalThis, globals);
const [wasm, ...exprs] = process.argv.slice(2);
const gpu = create([]);
const loaded = await loadTwilight({ wasm: readFileSync(wasm), gpu });
const gl = await createGL({ width: 16, height: 16 }, loaded);
const show = (v) => JSON.stringify(v, (_, x) => (typeof x === 'bigint' ? `${x}n` : ArrayBuffer.isView(x) ? `${x.constructor.name}(${Array.from(x)})` : x));
for (const e of exprs) {
  let out;
  try { out = show(await new Function('gl', `return (${e});`)(gl)); } catch (err) { out = `THROWS ${err.message}`; }
  console.log(`${e} -> ${out}  [glGetError ${gl.glGetError()}]`);
}
console.log('unimplemented:', JSON.stringify(gl.unimplementedCalls()));
gl.destroy();
globalThis.__keep = [gpu, loaded];
