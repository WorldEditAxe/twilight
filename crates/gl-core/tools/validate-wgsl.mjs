// Validates the WGSL of the internal passes with Dawn's Tint (via the `webgpu` Node package).
//
// Usage (on a machine with Dawn, after `cargo test -p gl-core passes::tests::all_wgsl`):
//   node validate-wgsl.mjs [dir]       dir defaults to rust/target/passes-wgsl
//
// Every file must compile (createShaderModule + getCompilationInfo). Blit shaders are also used to create a render
// pipeline with the bind group layout and target the Rust code uses, which checks that texture sample types and
// sampler bindings match the declarations.
import { readdirSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { create, globals } from 'webgpu';

Object.assign(globalThis, globals);

const here = dirname(fileURLToPath(import.meta.url));
const dir = process.argv[2] ?? join(here, '../../../target/passes-wgsl');

const gpu = create([]);
const adapter = await gpu.requestAdapter();
if (!adapter) throw new Error('no WebGPU adapter');
const device = await adapter.requestDevice();
// Dawn's Node bindings need the instance and adapter to outlive the device.
const keepAlive = [gpu, adapter];

const sampleType = { Float: 'float', Unfilterable: 'unfilterable-float', Sint: 'sint', Uint: 'uint', Depth: 'depth' };
const outFormat = { f32: 'rgba8unorm', i32: 'rgba8sint', u32: 'rgba8uint' };

/** Pipeline check of a blit shader named blit-<Kind>-<Out>-d<bool>-... */
async function blitPipeline(name, module) {
  const m = /^blit-(\w+?)-(F32|I32|U32)-d(true|false)-/.exec(name);
  if (!m) return null;
  const [, kind, out, depth] = m;
  const entries = [
    { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
    { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: sampleType[kind] } },
  ];
  if (kind === 'Float') entries.push({ binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [device.createBindGroupLayout({ entries })] });
  device.pushErrorScope('validation');
  device.createRenderPipeline({
    layout,
    vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'fs', targets: depth === 'true' ? [] : [{ format: outFormat[out.toLowerCase()] }] },
    depthStencil: depth === 'true' ? { format: 'depth32float', depthCompare: 'always', depthWriteEnabled: true } : undefined,
  });
  const err = await device.popErrorScope();
  return err ? err.message : null;
}

/**
 * Pipeline check of the multisample shaders: blitms-<Kind>-<Out>-d<bool>-<Native|Layered>-<Resolve|Fixed|PerSample>,
 * stencil-blitms-<bit>-<Native|Layered>-<sel> and scaledresolve-<n>-l<bool>-<Out>. The layout is the one the Rust code
 * creates (multisampled or 2d-array texture, no sampler); per-sample shaders render to a 4-sample target.
 */
async function msPipeline(name, module) {
  let kind = 'Uint', layered = false, multisampled = false, samples = 1, depth = false, out = 'F32', stencil = false;
  let m;
  if ((m = /^blitms-(\w+?)-(F32|I32|U32)-d(true|false)-(Native|Layered)-(\w+)$/.exec(name))) {
    kind = m[1] === 'Float' ? 'Unfilterable' : m[1];
    out = m[2];
    depth = m[3] === 'true';
    layered = m[4] === 'Layered';
    multisampled = m[4] === 'Native';
    samples = m[5] === 'PerSample' ? 4 : 1;
  } else if ((m = /^stencil-blitms-(-?\d+)-(Native|Layered)-(\w+)$/.exec(name))) {
    stencil = true;
    layered = m[2] === 'Layered';
    multisampled = m[2] === 'Native';
    samples = m[3] === 'PerSample' ? 4 : 1;
  } else if ((m = /^scaledresolve-(\d+)-l(true|false)-(F32|I32)$/.exec(name))) {
    kind = 'Unfilterable';
    layered = m[2] === 'true';
    multisampled = !layered;
    out = m[3];
  } else return null;
  const entries = [
    { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
    { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: sampleType[kind], viewDimension: layered ? '2d-array' : '2d', multisampled } },
  ];
  const layout = device.createPipelineLayout({ bindGroupLayouts: [device.createBindGroupLayout({ entries })] });
  device.pushErrorScope('validation');
  device.createRenderPipeline({
    layout,
    vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'fs', targets: depth || stencil ? [] : [{ format: outFormat[out.toLowerCase()] }] },
    depthStencil: stencil
      ? { format: 'depth24plus-stencil8', depthCompare: 'always', depthWriteEnabled: false, stencilFront: { passOp: 'replace' }, stencilBack: { passOp: 'replace' } }
      : depth ? { format: 'depth32float', depthCompare: 'always', depthWriteEnabled: true } : undefined,
    multisample: { count: samples },
  });
  const err = await device.popErrorScope();
  return err ? err.message : null;
}

let failures = 0;
const files = readdirSync(dir).filter((f) => f.endsWith('.wgsl')).sort();
for (const f of files) {
  const code = readFileSync(join(dir, f), 'utf8');
  device.pushErrorScope('validation');
  const module = device.createShaderModule({ code });
  const info = await module.getCompilationInfo();
  const err = await device.popErrorScope();
  const msgs = info.messages.filter((x) => x.type === 'error').map((x) => `${x.lineNum}:${x.linePos} ${x.message}`);
  if (err && !msgs.length) msgs.push(err.message);
  const name = f.replace(/\.wgsl$/, '');
  if (!msgs.length) {
    const p = (await blitPipeline(name, module)) ?? (await msPipeline(name, module));
    if (p) msgs.push(`pipeline: ${p}`);
  }
  if (msgs.length) {
    failures++;
    console.log(`FAIL ${f}\n  ${msgs.join('\n  ')}`);
  }
}
console.log(`${files.length - failures}/${files.length} shaders valid`);
process.exit(failures ? 1 : 0);
