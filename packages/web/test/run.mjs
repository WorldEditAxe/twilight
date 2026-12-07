// Packs the package, installs the tarball in a new project, type-checks test/consumer.ts against it (strict, skipLibCheck
// off), imports every entry point in Node, compiles GLSL with the glslang flavor, and runs test/layout.mjs (struct bytes vs
// clang's wasm32 layouts) on the installed package.
//   node test/run.mjs     (TSC=path/to/tsc to use a given TypeScript compiler; default: one on PATH)
import { execFileSync } from 'node:child_process';
import { mkdtempSync, writeFileSync, copyFileSync, rmSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

// The TypeScript compiler: $TSC, else the typescript package of this package, the demo or the website, else tsc on PATH.
import { createRequire as __cr } from 'node:module';
function runTsc(args, opts) {
  if (process.env.TSC) return execFileSync(process.env.TSC, args, opts);
  const req = __cr(join(pkg, 'package.json'));
  for (const base of [pkg, resolve(pkg, '../../../demo'), resolve(pkg, '../../../website')]) {
    let bin; try { bin = req.resolve('typescript/bin/tsc', { paths: [base] }); } catch { continue; }
    return execFileSync(process.execPath, [bin, ...args], opts);
  }
  return execFileSync('tsc', args, opts);
}


const pkg = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const npm = (args, cwd) => execFileSync('npm', args, { cwd, encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'] });
const work = mkdtempSync(join(tmpdir(), 'twilight-web-test-'));
let ok = false;
try {
  const tgz = npm(['pack', '--silent', '--pack-destination', work], pkg).trim().split('\n').pop();
  console.log(`packed ${tgz}`);
  writeFileSync(join(work, 'package.json'), JSON.stringify({ name: 'consumer', private: true, type: 'module' }));
  npm(['install', '--silent', '--no-audit', '--no-fund', join(work, tgz)], work);
  copyFileSync(join(pkg, 'test/consumer.ts'), join(work, 'consumer.ts'));
  writeFileSync(join(work, 'tsconfig.json'), JSON.stringify({ compilerOptions: { target: 'es2022', module: 'nodenext', moduleResolution: 'nodenext', strict: true, noEmit: true, lib: ['es2022', 'dom'], skipLibCheck: false }, files: ['consumer.ts'] }));
  runTsc(['-p', 'tsconfig.json'], { cwd: work, stdio: 'inherit' });
  console.log('types: consumer.ts type-checks (strict, skipLibCheck off)');
  const out = execFileSync(process.execPath, ['--input-type=module', '-e', `
    const t = await import('@worldeditaxe/twilight-web');
    const g = await import('@worldeditaxe/twilight-web/gpu-present'); if (typeof g.GpuPresenter !== 'function' || typeof g.trackDefaultFramebuffers !== 'function') throw new Error('gpu-present exports');
    for (const k of ['loadTwilight', 'createGL', 'createGLSync', 'createVulkan', 'presentToCanvas', 'hasJspi', 'GLError', 'attachCanvas', 'fitSize']) if (typeof t[k] !== 'function') throw new Error('missing export ' + k);
    if (t.GL_COLOR_BUFFER_BIT !== 0x4000) throw new Error('GL_COLOR_BUFFER_BIT');
    const want = { vulkan: ['createVk', 'VkError', 'resultName'], vk: ['createVkContext', 'VkContext', 'vkStage', 'enumerate', 'useGlslang', 'createVk'],
      'gl-utils': ['glStage', 'createProgram', 'mesh', 'renderTarget', 'pingPong', 'createBlur', 'fullscreen'], stage: ['run', 'StageRunner', 'Orbit', 'fetchWasm'],
      math: ['perspective', 'lookAt', 'mul', 'invert'], canvas: ['attachCanvas', 'GpuPresenter'], glslang: ['loadGlslang', 'compileGLSL'] };
    for (const [path, names] of Object.entries(want)) { const m = await import('@worldeditaxe/twilight-web/' + path); for (const k of names) if (typeof m[k] !== 'function') throw new Error(path + ': missing ' + k); }
    const v = await import('@worldeditaxe/twilight-web/vulkan'); if (v.VK_STRUCTURE_TYPE_RENDERING_INFO !== 1000044000 || v.VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT !== 0x400n) throw new Error('VK constants');
    const gl = await import('@worldeditaxe/twilight-web/gl'); if (gl.GL_TEXTURE_2D !== 0x0DE1) throw new Error('gl constants');
    const sl = await import('@worldeditaxe/twilight-web/glslang'); const words = (await sl.loadGlslang()).compileGLSL('#version 450\\nlayout(location = 0) out vec4 c;\\nvoid main() { c = vec4(1.0); }', 'fragment');
    if (words[0] !== 0x07230203) throw new Error('glslang: not SPIR-V'); console.log('glslang: ' + words.length + ' SPIR-V words');
    if (!(t.wasmUrl instanceof URL)) throw new Error('wasmUrl');
    const fs = await import('node:fs'); const size = fs.statSync(t.wasmUrl).size;
    // The module can wait without JSPI (deferred waits), and the runtime's createVulkan offers both modes.
    const exportsOf = WebAssembly.Module.exports(await WebAssembly.compile(fs.readFileSync(t.wasmUrl))).map((e) => e.name);
    for (const e of ['twilight_vk_defer_begin', 'twilight_vk_defer_end']) if (!exportsOf.includes(e)) throw new Error('wasm: no ' + e + ' (not the deferred-wait build)');
    const fake = { jspi: false, instance: { exports: { twilight_vk_defer_begin() {}, twilight_vk_defer_end() { return 0; }, twilight_alloc: () => 64, memory: new WebAssembly.Memory({ initial: 1 }), vkDeviceWaitIdle: () => 0, vkCmdDraw() {}, vkGetInstanceProcAddr: () => 0 } }, exports: {}, pending: false, waitFuture: async () => 0 };
    const s = (await import('@worldeditaxe/twilight-web/vulkan')).vulkanSupport(fake); if (!s.ok || s.mode !== 'deferred') throw new Error('vulkanSupport: ' + JSON.stringify(s));
    if (t.vulkanSupport({ ...fake, instance: { exports: {} } }).ok) throw new Error('vulkanSupport without JSPI or deferred waits');
    const dvk = (await import('@worldeditaxe/twilight-web/vulkan')).createVk(fake, { deferWaits: true });
    if (dvk.mode !== 'deferred' || (await dvk.vkDeviceWaitIdle(0)) !== 0) throw new Error('createVk deferred');
    if (typeof dvk.vkCreateCanvasSurfaceTWILIGHT !== 'function' || v.VK_TWILIGHT_CANVAS_SURFACE_EXTENSION_NAME !== 'VK_TWILIGHT_canvas_surface') throw new Error('canvas surface');
    // An instance that did not enable VK_TWILIGHT_canvas_surface cannot make canvas surfaces; vkGetInstanceProcAddr finds the command.
    if ((await dvk.vkCreateCanvasSurfaceTWILIGHT(1, { canvas: { getContext() {} } }, null, dvk.out())) !== -7) throw new Error('canvas surface without the extension');
    if ((await dvk.vkGetInstanceProcAddr(1, 'vkCreateCanvasSurfaceTWILIGHT')) !== dvk.vkCreateCanvasSurfaceTWILIGHT) throw new Error('vkGetInstanceProcAddr');
    if (v.VK_STRUCTURE_TYPE_CANVAS_SURFACE_CREATE_INFO_TWILIGHT !== 1000999000) throw new Error('sType');
    for (const k of ['unloadTwilight', 'defaultWasmUrl']) if (typeof t[k] !== 'function') throw new Error('missing export ' + k);
    if (!(t.defaultWasmUrl() instanceof URL)) throw new Error('defaultWasmUrl');
    console.log('deferred waits: wasm has the defer exports; createVk({ deferWaits: true }) calls through the deferred runtime');
    let msg = ''; try { await t.loadTwilight({ gpu: undefined }); } catch (e) { msg = e.message; }
    console.log('exports ok; wasm ' + size + ' bytes; loadTwilight without WebGPU: ' + msg);`], { cwd: work, encoding: 'utf8' });
  process.stdout.write(out);
  if (!/no WebGPU/.test(out)) throw new Error('loadTwilight did not report the missing WebGPU');
  process.stdout.write(execFileSync(process.execPath, [join(pkg, 'test/layout.mjs'), join(work, 'node_modules/@worldeditaxe/twilight-web/dist')], { encoding: 'utf8' }));
  ok = true;
} finally { rmSync(work, { recursive: true, force: true }); }
console.log(ok ? 'twilight-web: PASS' : 'twilight-web: FAIL');
