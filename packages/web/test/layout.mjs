// Writes Vulkan structures with the typed builders (structWriter: the same writers createVk uses, over a plain
// WebAssembly.Memory) and checks the bytes at the offsets clang gives for wasm32.
//
//   node test/layout.mjs [path/to/dist]     (default ../dist; run by test/run.mjs on the installed package too)
//
// EXPECTED holds sizes and offsets from clang --target=wasm32 (offsetof / sizeof on vulkan_core.h): they are checked
// against the generated layouts, then the builders' output is read back at those offsets. When clang and the header are
// at hand (CLANG, VULKAN_INCLUDE), every member offset and size of every structure is also checked with _Static_assert.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const dist = resolve(process.argv[2] ?? join(here, '../dist'));
const V = await import(pathToFileURL(join(dist, 'vulkan.js')).href);
const { structWriter, layoutOf } = V;

// clang --target=wasm32: sizeof, and offsetof of some members
const EXPECTED = {
  VkGraphicsPipelineCreateInfo: { size: 96, pStages: 16, layout: 56, renderPass: 64, basePipelineHandle: 80, basePipelineIndex: 88 },
  VkImageCreateInfo: { size: 68, extent: 20, mipLevels: 32, usage: 48, initialLayout: 64 },
  VkRenderingInfo: { size: 52, renderArea: 12, colorAttachmentCount: 36, pColorAttachments: 40, pDepthAttachment: 44 },
  VkWriteDescriptorSet: { size: 48, dstSet: 8, descriptorCount: 24, descriptorType: 28, pBufferInfo: 36 },
  VkRenderingAttachmentInfo: { size: 64, imageView: 8, resolveImageView: 24, loadOp: 36, clearValue: 44 },
  VkSwapchainCreateInfoKHR: { size: 88, surface: 16, imageExtent: 36, oldSwapchain: 80 },
  VkPipelineShaderStageCreateInfo: { size: 32, module: 16, pName: 24 },
  VkImageMemoryBarrier2: { size: 88, srcStageMask: 8, image: 56, subresourceRange: 64 },
  VkPipelineRenderingCreateInfo: { size: 28, pColorAttachmentFormats: 16 },
  VkDescriptorBufferInfo: { size: 24 },
};
let checks = 0;
for (const [name, want] of Object.entries(EXPECTED)) {
  const L = layoutOf(name);
  for (const [k, v] of Object.entries(want)) {
    assert.equal(k === 'size' ? L.size : L.field.get(k).offset, v, `${name}.${k}`);
    checks++;
  }
}

const w = structWriter();
const dv = () => w.view();
const u32 = (p) => dv().getUint32(p, true), i32 = (p) => dv().getInt32(p, true), u64 = (p) => dv().getBigUint64(p, true), f32 = (p) => dv().getFloat32(p, true);
const cstr = (p) => { const b = w.bytes(p, 256); return new TextDecoder().decode(b.subarray(0, b.indexOf(0))); };
const eq = (a, b, what) => { assert.equal(a, b, what); checks++; };

// VkImageCreateInfo: sType filled in, a nested struct, scalars, and nothing else written
{
  const p = w.struct('VkImageCreateInfo', { imageType: V.VK_IMAGE_TYPE_2D, format: V.VK_FORMAT_R8G8B8A8_UNORM, extent: { width: 640, height: 480, depth: 1 }, mipLevels: 3, arrayLayers: 1, samples: V.VK_SAMPLE_COUNT_1_BIT, usage: V.VK_IMAGE_USAGE_SAMPLED_BIT | V.VK_IMAGE_USAGE_TRANSFER_DST_BIT, initialLayout: V.VK_IMAGE_LAYOUT_UNDEFINED });
  eq(u32(p), V.VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, 'VkImageCreateInfo.sType');
  eq(u32(p + 4), 0, 'pNext');
  eq(u32(p + 12), 1, 'imageType'); eq(u32(p + 16), 37, 'format');
  eq(u32(p + 20), 640, 'extent.width'); eq(u32(p + 24), 480, 'extent.height'); eq(u32(p + 28), 1, 'extent.depth');
  eq(u32(p + 32), 3, 'mipLevels'); eq(u32(p + 48), 6, 'usage');
}

// VkRenderingInfo: an array of attachments behind a pointer (its count filled in), a union given as an array, one
// attachment as an object
{
  const p = w.struct('VkRenderingInfo', {
    renderArea: { offset: { x: -1, y: 2 }, extent: { width: 800, height: 600 } }, layerCount: 1,
    pColorAttachments: [
      { imageView: 0x1234_5678_9abcn, imageLayout: V.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, loadOp: V.VK_ATTACHMENT_LOAD_OP_CLEAR, storeOp: V.VK_ATTACHMENT_STORE_OP_STORE, clearValue: [0.25, 0.5, 0.75, 1] },
      { imageView: 7n, clearValue: { color: { uint32: [1, 2, 3, 4] } } },
    ],
    pDepthAttachment: { imageView: 9n, clearValue: { depthStencil: { depth: 1, stencil: 5 } } },
  });
  eq(u32(p), V.VK_STRUCTURE_TYPE_RENDERING_INFO, 'VkRenderingInfo.sType');
  eq(i32(p + 12), -1, 'renderArea.offset.x'); eq(i32(p + 16), 2, 'renderArea.offset.y');
  eq(u32(p + 20), 800, 'renderArea.extent.width'); eq(u32(p + 24), 600, 'renderArea.extent.height');
  eq(u32(p + 28), 1, 'layerCount');
  eq(u32(p + 36), 2, 'colorAttachmentCount (from the array)');
  const a = u32(p + 40);
  assert.ok(a > 0 && a % 8 === 0, 'pColorAttachments: an 8-aligned address');
  eq(u32(a), V.VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, 'attachment[0].sType');
  eq(u64(a + 8), 0x1234_5678_9abcn, 'attachment[0].imageView (64-bit)');
  eq(u32(a + 16), V.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 'attachment[0].imageLayout');
  eq(u32(a + 36), 1, 'attachment[0].loadOp');
  eq(f32(a + 44), 0.25, 'clearValue.color.float32[0]'); eq(f32(a + 56), 1, 'clearValue.color.float32[3]');
  eq(u32(a + 64), V.VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, 'attachment[1].sType (stride 64)');
  eq(u64(a + 64 + 8), 7n, 'attachment[1].imageView'); eq(u32(a + 64 + 44 + 8), 3, 'clearValue.color.uint32[2]');
  const d = u32(p + 44);
  eq(u64(d + 8), 9n, 'pDepthAttachment.imageView'); eq(f32(d + 44), 1, 'depthStencil.depth'); eq(u32(d + 48), 5, 'depthStencil.stencil');
  eq(u32(p + 48), 0, 'pStencilAttachment (not given)');
}

// VkWriteDescriptorSet: the count of a pointer that is not first after it (descriptorCount counts pBufferInfo)
{
  const p = w.struct('VkWriteDescriptorSet', { dstSet: 0xabcdn, dstBinding: 2, descriptorType: V.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, pBufferInfo: [{ buffer: 42n, offset: 256, range: V.VK_WHOLE_SIZE }] });
  eq(u32(p), V.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 'sType'); eq(u64(p + 8), 0xabcdn, 'dstSet');
  eq(u32(p + 16), 2, 'dstBinding'); eq(u32(p + 24), 1, 'descriptorCount (from pBufferInfo)'); eq(u32(p + 28), 6, 'descriptorType');
  const b = u32(p + 36);
  eq(u64(b), 42n, 'buffer'); eq(u64(b + 8), 256n, 'offset'); eq(u64(b + 16), 0xffff_ffff_ffff_ffffn, 'range');
  eq(u32(p + 32), 0, 'pImageInfo');
}

// VkGraphicsPipelineCreateInfo: a pNext chain by sType, nested pointers to state structs, strings, an i32, 64-bit handles
{
  const p = w.struct('VkGraphicsPipelineCreateInfo', {
    pNext: { sType: V.VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, pColorAttachmentFormats: [V.VK_FORMAT_B8G8R8A8_UNORM], depthAttachmentFormat: V.VK_FORMAT_D32_SFLOAT },
    pStages: [{ stage: V.VK_SHADER_STAGE_VERTEX_BIT, module: 11n, pName: 'main' }, { stage: V.VK_SHADER_STAGE_FRAGMENT_BIT, module: 12n, pName: 'frag_main' }],
    pVertexInputState: { pVertexBindingDescriptions: [{ binding: 0, stride: 32 }], pVertexAttributeDescriptions: [{ location: 0, format: V.VK_FORMAT_R32G32B32_SFLOAT }, { location: 1, offset: 12, format: V.VK_FORMAT_R32G32_SFLOAT }] },
    pRasterizationState: { cullMode: V.VK_CULL_MODE_BACK_BIT, lineWidth: 1, depthBiasEnable: true },
    pColorBlendState: { pAttachments: [{ colorWriteMask: 0xf }], blendConstants: [1, 2, 3, 4] },
    pDynamicState: { pDynamicStates: [V.VK_DYNAMIC_STATE_VIEWPORT, V.VK_DYNAMIC_STATE_SCISSOR] },
    layout: 0x77n, basePipelineIndex: -1,
  });
  eq(u32(p), V.VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, 'sType');
  const r = u32(p + 4);
  eq(u32(r), V.VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, 'pNext -> VkPipelineRenderingCreateInfo');
  eq(u32(r + 12), 1, 'colorAttachmentCount'); eq(u32(u32(r + 16)), 44, 'pColorAttachmentFormats[0]'); eq(u32(r + 20), 126, 'depthAttachmentFormat');
  eq(u32(p + 12), 2, 'stageCount'); const s = u32(p + 16);
  eq(u32(s), V.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 'stage sType'); eq(u32(s + 12), 1, 'stage'); eq(u64(s + 16), 11n, 'module');
  eq(cstr(u32(s + 24)), 'main', 'pName'); eq(cstr(u32(s + 32 + 24)), 'frag_main', 'stage[1].pName');
  const vi = u32(p + 20);
  eq(u32(vi + 12), 1, 'vertexBindingDescriptionCount'); eq(u32(vi + 20), 2, 'vertexAttributeDescriptionCount');
  eq(u32(u32(vi + 16) + 4), 32, 'binding stride'); eq(u32(u32(vi + 24) + 16 + 12), 12, 'attribute[1].offset');
  eq(u32(p + 24), 0, 'pInputAssemblyState (not given)');
  const rs = u32(p + 36); eq(u32(rs + 24), 2, 'cullMode'); eq(u32(rs + 32), 1, 'depthBiasEnable'); eq(f32(rs + 48), 1, 'lineWidth');
  const cb = u32(p + 48); eq(u32(cb + 20), 1, 'attachmentCount'); eq(f32(cb + 28 + 8), 3, 'blendConstants[2]');
  const ds = u32(p + 52); eq(u32(ds + 12), 2, 'dynamicStateCount'); eq(u32(u32(ds + 16) + 4), 1, 'pDynamicStates[1]');
  eq(u64(p + 56), 0x77n, 'layout'); eq(i32(p + 88), -1, 'basePipelineIndex');
}

// VkInstanceCreateInfo: string arrays (char *const *) and their counts; VkShaderModuleCreateInfo: codeSize in bytes
{
  const p = w.struct('VkInstanceCreateInfo', { pApplicationInfo: { pApplicationName: 'test', apiVersion: V.VK_API_VERSION_1_3 }, ppEnabledExtensionNames: ['VK_KHR_surface', 'VK_EXT_headless_surface'] });
  const app = u32(p + 12);
  eq(cstr(u32(app + 8)), 'test', 'pApplicationName'); eq(u32(app + 24), V.VK_API_VERSION_1_3, 'apiVersion');
  eq(u32(p + 24), 2, 'enabledExtensionCount'); eq(cstr(u32(u32(p + 28) + 4)), 'VK_EXT_headless_surface', 'ppEnabledExtensionNames[1]');
  eq(u32(p + 16), 0, 'enabledLayerCount');
  const code = new Uint32Array([0x07230203, 0x00010600, 1, 2, 3]);
  const m = w.struct('VkShaderModuleCreateInfo', { pCode: code });
  eq(u32(m + 12), 20, 'codeSize (bytes)'); eq(u32(u32(m + 16)), 0x07230203, 'pCode[0]');
}

// Reading back: char arrays as strings, 64-bit members as bigints, nested structs
{
  const p = w.struct('VkPhysicalDeviceProperties', { apiVersion: 7, deviceName: 'Twilight on WebGPU', limits: { maxImageDimension2D: 8192, bufferImageGranularity: 64 } });
  const back = w.read('VkPhysicalDeviceProperties', p);
  eq(back.deviceName, 'Twilight on WebGPU', 'deviceName'); eq(back.limits.maxImageDimension2D, 8192, 'limits'); eq(back.limits.bufferImageGranularity, 64n, 'u64 as bigint');
}

// Mistakes are reported
assert.throws(() => w.struct('VkBufferCreateInfo', { sizee: 4 }), /VkBufferCreateInfo has no member sizee/);
assert.throws(() => w.struct('VkDeviceCreateInfo', { pNext: { dynamicRendering: 1 } }), /sType/);
checks += 2;

// Every structure against clang, when it is here
let full = 'skipped (no clang or vulkan headers)';
const include = process.env.VULKAN_INCLUDE ?? resolve(here, '../../../../demo/public/c/include');
const clang = process.env.CLANG ?? 'clang';
let haveClang = false;
try { execFileSync(clang, ['--version'], { stdio: 'ignore' }); haveClang = true; } catch {}
if (haveClang && existsSync(join(include, 'vulkan/vulkan_core.h'))) {
  const { STRUCTS } = await import(pathToFileURL(join(dist, 'vk/layout.js')).href);
  const lines = ['#include <vulkan/vulkan.h>', '#include <stddef.h>'];
  let n = 0;
  for (const [name, [size, , , , fields]] of Object.entries(STRUCTS)) {
    lines.push(`_Static_assert(sizeof(${name}) == ${size}, "${name}");`);
    for (const [f, off, , , , , , bits] of fields) if (!bits) { lines.push(`_Static_assert(offsetof(${name}, ${f}) == ${off}, "${name}.${f}");`); n++; }
  }
  const tmp = mkdtempSync(join(tmpdir(), 'twilight-layout-'));
  writeFileSync(join(tmp, 'check.c'), lines.join('\n'));
  try { execFileSync(clang, ['--target=wasm32', '-ffreestanding', '-fsyntax-only', `-I${include}`, join(tmp, 'check.c')], { stdio: 'inherit' }); }
  finally { rmSync(tmp, { recursive: true, force: true }); }
  full = `${Object.keys(STRUCTS).length} structures, ${n} member offsets match clang (_Static_assert)`;
}
console.log(`layout: ${checks} checks of the builders' bytes against clang's wasm32 offsets; ${full}`);
