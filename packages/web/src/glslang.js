// @worldeditaxe/twilight-web/glslang: GLSL to SPIR-V in the page (glslang in WebAssembly, the @webgpu/glslang 0.0.15
// build, ~1 MB), an opt-in entry point: nothing else in the package imports it.
//
//   import { loadGlslang } from '@worldeditaxe/twilight-web/glslang';
//   const glslang = await loadGlslang();                 // or loadGlslang({ wasm: urlFromYourBundler })
//   const words = glslang.compileGLSL(source, 'fragment');   // Uint32Array of SPIR-V, throws with glslang's log
//
// The wasm is found by itself: `new URL('./glslang/glslang.wasm', import.meta.url)` is an asset to bundlers (Vite's
// build, webpack 5), and under Vite's dev server the package's own file is used. `loadGlslang({ wasm })` overrides it.
import createModule from './glslang/glslang-module.js';

/** URL of the glslang.wasm shipped in this package (a bundler's asset for it). */
export const wasmUrl = new URL('./glslang/glslang.wasm', import.meta.url);
// Under Vite's dev server dependencies run from a pre-bundle (node_modules/.vite/deps) with no wasm next to it: there
// the package's own file is fetched.
const defaultWasm = () => (/\/node_modules\/\.vite\/deps(_[^/]*)?\//.test(import.meta.url)
  ? new URL('/node_modules/@worldeditaxe/twilight-web/dist/glslang/glslang.wasm', import.meta.url) : wasmUrl);

let loading = null;
let loaded = null;

async function bytesOf(wasm) {
  if (wasm instanceof ArrayBuffer) return new Uint8Array(wasm);
  if (ArrayBuffer.isView(wasm)) return new Uint8Array(wasm.buffer, wasm.byteOffset, wasm.byteLength);
  const url = new URL(wasm, globalThis.location?.href ?? 'file:///');
  if (url.protocol === 'file:') {
    const { readFile } = await import('node:fs/promises');
    return new Uint8Array(await readFile(url));
  }
  const response = await fetch(url);
  if (!response.ok) throw new Error(`glslang: ${url} gave HTTP ${response.status} (a bundler moved the module? pass loadGlslang({ wasm }))`);
  return new Uint8Array(await response.arrayBuffer());
}

/** Loads glslang once (later calls return the same instance). `wasm`: a URL or the bytes of glslang.wasm. */
export function loadGlslang({ wasm } = {}) {
  loading ??= (async () => {
    const wasmBinary = await bytesOf(wasm ?? defaultWasm());
    const log = [];
    // (the emscripten Module is a thenable: resolved inside an object, or the Promise would chase its `then`)
    const { module } = await new Promise((resolve, reject) => {
      createModule({
        // (instantiated here: the module's own fetch / streaming path assumes a page next to its URL)
        instantiateWasm(imports, done) {
          WebAssembly.instantiate(wasmBinary, imports).then((r) => done(r.instance), reject);
          return {};
        },
        print: (text) => log.push(text),
        printErr: (text) => log.push(text),
        onAbort: (what) => reject(new Error(`glslang: ${what}`)),
        onRuntimeInitialized() { resolve({ module: this }); },
      });
    });
    loaded = {
      compileGLSL(source, stage, { debug = false, spirvVersion = '1.0' } = {}) {
        log.length = 0;
        try {
          return module.compileGLSL(source, stage, debug, spirvVersion);
        } catch (e) {
          const detail = log.join('\n').trim();
          throw new Error(detail ? `${e.message ?? e}:\n${detail}` : String(e.message ?? e));
        }
      },
    };
    return loaded;
  })();
  loading.catch(() => { loading = null; });
  return loading;
}

/** Compiles GLSL to SPIR-V words with the loaded glslang (await loadGlslang() first). Throws with glslang's log. */
export function compileGLSL(source, stage, opts) {
  if (!loaded) throw new Error('glslang: await loadGlslang() before compileGLSL()');
  return loaded.compileGLSL(source, stage, opts);
}
