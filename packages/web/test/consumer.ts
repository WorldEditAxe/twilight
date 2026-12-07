// A consumer of the published package: must type-check against dist/*.d.ts (test/run.mjs: strict, skipLibCheck off).
import {
  createGL, loadTwilight, unloadTwilight, defaultWasmUrl, createVulkan, presentToCanvas, hasJspi, wasmUrl, WANTED_FEATURES, GLError, attachCanvas, fitSize,
  GL_COLOR_BUFFER_BIT, GL_ARRAY_BUFFER, GL_STATIC_DRAW, GL_VERTEX_SHADER, GL_TRIANGLES,
  type TwilightGL, type GLOptions, type Loaded, type CanvasView,
} from '@worldeditaxe/twilight-web';
import { GL_TEXTURE_2D, GL_TIMEOUT_IGNORED } from '@worldeditaxe/twilight-web/gl';

// --- 0.1.0 API, unchanged -----------------------------------------------------------------------------------------------
export async function demo(canvas: HTMLCanvasElement): Promise<void> {
  const opts: GLOptions = { width: 320, height: 240, profile: 'es', version: [3, 0], antialias: true };
  const loaded: Loaded = await loadTwilight({ jspi: hasJspi() });
  const gl: TwilightGL = await createGL(opts, loaded);
  gl.glViewport(0, 0, 320, 240);
  gl.glClearColor(0.1, 0.2, 0.3, 1);
  gl.glClear(0x4000);
  const buf: number = gl.glGenBuffer();
  gl.glBindBuffer(GL_ARRAY_BUFFER, buf);
  gl.glBufferData(GL_ARRAY_BUFFER, new Float32Array([0, 0.5, -0.5, -0.5, 0.5, -0.5]), GL_STATIC_DRAW);
  const sh: number = gl.glCreateShader(GL_VERTEX_SHADER);
  gl.glShaderSource(sh, 'void main() { gl_Position = vec4(0.0); }');
  gl.glDrawArrays(GL_TRIANGLES, 0, 3);
  const err: number = gl.glGetError();
  if (err) throw new GLError(err, 'draw failed');
  const { width, height } = await presentToCanvas(gl, canvas);
  const px = await gl.readSurfacePixels();
  const n: number = px.data.length + width + height + WANTED_FEATURES.length + wasmUrl.href.length;
  if (loaded.jspi) { const { vk, mem } = createVulkan(loaded); const p = mem.alloc(16); mem.setU32(p, n); mem.free(p); void vk; }
  gl.destroy();
}
// @ts-expect-error a GL command's parameters are typed
export const wrong = (gl: TwilightGL) => gl.glDrawArrays('triangles', 0, 3);

import { GpuPresenter, trackDefaultFramebuffers, type DefaultFramebuffers } from '@worldeditaxe/twilight-web/gpu-present';
export function presenter(device: GPUDevice, canvas: HTMLCanvasElement): GpuPresenter | null {
  const fbs: DefaultFramebuffers = trackDefaultFramebuffers(device);
  const p = GpuPresenter.create(device, canvas, fbs);
  p?.present(canvas.width, canvas.height);
  return p;
}

// --- 0.2.0: GL on a canvas, GL_* constants, ES by profile ---------------------------------------------------------------
export async function glOnCanvas(canvas: HTMLCanvasElement): Promise<void> {
  canvas.width = 800; canvas.height = 450;                // the drawable's size is the canvas's
  const gl = await createGL({ canvas, profile: 'es' });
  const constant: 16384 = GL_COLOR_BUFFER_BIT;           // typed literal constants
  const member: 16384 = gl.GL_COLOR_BUFFER_BIT;          // ... also on the context
  gl.glClear(constant | member);
  const swapped: Promise<void> = gl.swapBuffers();         // eglSwapBuffers
  await swapped;
  canvas.width = 640;                                      // the default framebuffer follows
  const shown: boolean = gl.present();                     // (deprecated 0.3 alias)
  const view: CanvasView | null = gl.view;                 // (deprecated)
  void view;
  const t: 3553 = GL_TEXTURE_2D;
  const big: bigint = GL_TIMEOUT_IGNORED;
  void shown; void t; void big;
}
export async function views(canvas: HTMLCanvasElement): Promise<void> {
  // (0.3's attachCanvas: deprecated, still typed)
  const tw = await loadTwilight();
  const view = attachCanvas(tw, canvas, { observe: true, maxDpr: 2 });
  const off = view.onResize((w: number, h: number) => void (w + h));
  view.resize(640, 360);
  const [w, h]: [number, number] = fitSize(320, 180, { dpr: 2 });
  if (view.present()) off();
  void w; void h;
  view.destroy();
  unloadTwilight(tw);
}

// --- 0.2.0: Vulkan as in C ------------------------------------------------------------------------------------------------
import {
  createVk, VkError, vulkanSupport, VK_SUCCESS, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, VK_API_VERSION_1_3,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, VK_FORMAT_R8G8B8A8_UNORM, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
  type Vk, type VkInstance, type VkPhysicalDevice, type VkDevice, type VkBuffer, type VkCommandBuffer, type VkFormat,
  type VkBufferCreateInfo, type VkGraphicsPipelineCreateInfo, type VkResult, type VkOut, type VkSurfaceKHR, type VkSwapchainKHR, type VkQueue,
  VK_TWILIGHT_CANVAS_SURFACE_EXTENSION_NAME, VK_STRUCTURE_TYPE_CANVAS_SURFACE_CREATE_INFO_TWILIGHT, VK_ERROR_OUT_OF_DATE_KHR, VK_SUBOPTIMAL_KHR,
} from '@worldeditaxe/twilight-web/vulkan';

export async function vulkan(loaded: Loaded): Promise<void> {
  const vk: Vk = createVk(loaded);
  const pInstance = vk.out<VkInstance>();
  const r: VkResult = await vk.vkCreateInstance({ pApplicationInfo: { pApplicationName: 'test', apiVersion: VK_API_VERSION_1_3 }, ppEnabledExtensionNames: ['VK_EXT_headless_surface'] }, null, pInstance);
  vk.check(r);
  if (r !== VK_SUCCESS) throw new VkError('vkCreateInstance', r);
  // the two-call enumeration, as in C
  const count = vk.out<number>(0);
  vk.check(await vk.vkEnumeratePhysicalDevices(pInstance.value, count, null));
  const devices = vk.out<VkPhysicalDevice[]>();
  vk.check(await vk.vkEnumeratePhysicalDevices(pInstance.value, count, devices));
  const props = vk.out<VkOut<'VkPhysicalDeviceProperties'>>();
  await vk.vkGetPhysicalDeviceProperties(devices.value[0], props);
  const name: string = props.value.deviceName;
  const pDevice = vk.out<VkDevice>();
  vk.check(await vk.vkCreateDevice(devices.value[0], {
    pNext: { sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, dynamicRendering: 1 },
    pQueueCreateInfos: [{ queueFamilyIndex: 0, pQueuePriorities: [1] }],
  }, null, pDevice));
  const info: VkBufferCreateInfo = { size: 1024n, usage: VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, sharingMode: VK_SHARING_MODE_EXCLUSIVE };
  const pBuffer = vk.out<VkBuffer>();
  vk.check(await vk.vkCreateBuffer(pDevice.value, info, null, pBuffer));
  const raw: number = vk.mem.writeStruct('VkBufferCreateInfo', info);      // addresses work everywhere, as in C
  vk.check(await vk.vkCreateBuffer(pDevice.value, raw, null, vk.mem.scratch(8)));
  const format: VkFormat = VK_FORMAT_R8G8B8A8_UNORM;
  const stage: bigint = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
  const pipeline: VkGraphicsPipelineCreateInfo = { pStages: [{ stage: 1, pName: 'main' }], basePipelineIndex: -1 };
  void name; void format; void stage; void pipeline;
  await vk.vkDestroyBuffer(pDevice.value, pBuffer.value, null);
}
// Vulkan without JSPI: deferred waits (the same API)
import { vulkanSupport as support2, type VulkanSupport } from '@worldeditaxe/twilight-web';
export function deferred(loaded: Loaded): void {
  const s: VulkanSupport = vulkanSupport(loaded);
  if (s.ok && s.mode !== support2(loaded).mode) throw new Error('same answer from both entries');
  const vk: Vk = createVk(loaded, { deferWaits: true });
  const mode: 'jspi' | 'deferred' = vk.mode;
  const raw = createVulkan(loaded, { deferWaits: true });
  const waits: boolean = raw.deferred;
  void mode; void waits; void raw.calls.vkDeviceWaitIdle;
}
// Vulkan presentation: a canvas surface, the swapchain at its currentExtent, OUT_OF_DATE / SUBOPTIMAL on resize
export async function surface(canvas: HTMLCanvasElement, instance: VkInstance, physical: VkPhysicalDevice, device: VkDevice): Promise<void> {
  const vk = createVk(await loadTwilight({ wasm: defaultWasmUrl() }));
  const ext: 'VK_TWILIGHT_canvas_surface' = VK_TWILIGHT_CANVAS_SURFACE_EXTENSION_NAME;
  void ext;
  const count = vk.out<number>(0), available = vk.out<VkOut<'VkExtensionProperties'>[]>();
  await vk.vkEnumerateInstanceExtensionProperties(null, count, null);
  await vk.vkEnumerateInstanceExtensionProperties(null, count, available);
  if (!available.value.some((e) => e.extensionName === VK_TWILIGHT_CANVAS_SURFACE_EXTENSION_NAME)) return;
  const create = await vk.vkGetInstanceProcAddr(instance, 'vkCreateCanvasSurfaceTWILIGHT');
  const pSurface = vk.out<VkSurfaceKHR>();
  if (typeof create === 'function') vk.check(await create(instance, { sType: VK_STRUCTURE_TYPE_CANVAS_SURFACE_CREATE_INFO_TWILIGHT, canvas }, null, pSurface));
  else vk.check(await vk.vkCreateCanvasSurfaceTWILIGHT(instance, { canvas }, null, pSurface));
  const caps = vk.out<VkOut<'VkSurfaceCapabilitiesKHR'>>();
  await vk.vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical, pSurface.value, caps);
  const pSwapchain = vk.out<VkSwapchainKHR>();
  vk.check(await vk.vkCreateSwapchainKHR(device, { surface: pSurface.value, minImageCount: 3, imageFormat: VK_FORMAT_R8G8B8A8_UNORM, imageExtent: caps.value.currentExtent, imageArrayLayers: 1, imageUsage: 0x10, presentMode: 2, clipped: true }, null, pSwapchain));
  const index = vk.out<number>();
  const r = await vk.vkAcquireNextImageKHR(device, pSwapchain.value, 0xffff_ffff_ffff_ffffn, null, null, index);
  if (r === VK_ERROR_OUT_OF_DATE_KHR) return;              // recreate at the new currentExtent
  const p = await vk.vkQueuePresentKHR(0 as unknown as VkQueue, { pSwapchains: [pSwapchain.value], pImageIndices: [index.value] });
  if (p === VK_SUBOPTIMAL_KHR) return;
  await vk.vkDestroySurfaceKHR(instance, pSurface.value, null);
}
export function record(vk: Vk, cmd: VkCommandBuffer, buffer: VkBuffer): void {
  vk.vkCmdBindVertexBuffers(cmd, 0, null, [buffer], [0n]);
  vk.vkCmdDraw(cmd, 3, 1, 0, 0);
  // @ts-expect-error handles are branded: a VkBuffer is not a command buffer
  vk.vkCmdDraw(buffer, 3, 1, 0, 0);
  // @ts-expect-error struct members are typed
  const bad: VkBufferCreateInfo = { size: 'big' };
  void bad;
}

// --- 0.2.0: the optional paths --------------------------------------------------------------------------------------------
import { createVkContext, vkStage, enumerate, useGlslang, VK_PIPELINE_BIND_POINT_GRAPHICS, type VkContext } from '@worldeditaxe/twilight-web/vk';
import { glStage, createProgram, uniforms, mesh, renderTarget, pingPong, createBlur, fullscreen, texture2D } from '@worldeditaxe/twilight-web/gl-utils';
import { run, StageRunner, type StageState, type Stage, type StageContext } from '@worldeditaxe/twilight-web/stage';
import { perspective, lookAt, mul, frustumPlanes, orthographic, add, scaleVec, basis, toHalf, smoothstep, type Mat4 } from '@worldeditaxe/twilight-web/math';
import { loadGlslang, compileGLSL, type Glslang } from '@worldeditaxe/twilight-web/glslang';
import { attachCanvas as attach2 } from '@worldeditaxe/twilight-web/canvas';

const gl_unused_format = (): VkFormat => VK_FORMAT_R8G8B8A8_UNORM;
export async function helpers(canvas: HTMLCanvasElement): Promise<void> {
  const glslang: Glslang = await loadGlslang();
  useGlslang(glslang);
  const words: Uint32Array = compileGLSL('#version 450\nvoid main() {}', 'compute');
  const v: VkContext = await createVkContext({ canvas, depth: true, glslang, deferWaits: true });
  const where: HTMLCanvasElement | OffscreenCanvas = v.canvas;
  await v.recreateSwapchain();
  void where;
  const devices: VkPhysicalDevice[] = await enumerate(v.vk, v.vk.vkEnumeratePhysicalDevices, v.instance!);
  const vert = await v.shader('#version 450\nvoid main() { gl_Position = vec4(0); }', 'vertex');
  const frag = await v.shader(words);
  const pipeline = await v.graphicsPipeline({ layout: await v.pipelineLayout([]), vertex: vert, fragment: frag });
  const f = await v.beginFrame();
  v.beginRendering(f.cmd);
  v.vk.vkCmdBindPipeline(f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
  v.vk.vkCmdDraw(f.cmd, 3, 1, 0, 0);
  await v.endFrame();
  // mip chains: explicit levels, or generated on the GPU
  const levels = [new Uint8Array(16 * 16 * 4), new Uint8Array(8 * 8 * 4), new Uint8Array(4 * 4 * 4)];
  const explicit = await v.texture(16, 16, levels);
  const generated = await v.texture(256, 256, new Uint8Array(256 * 256 * 4), undefined, { generateMips: true });
  const mips: number = explicit.mips + generated.mips;
  const target = await v.image(64, 64, gl_unused_format(), 0x14);
  const sampler = await v.sampler({ mipmapMode: 0, maxLod: 0, borderColor: 3, compare: 3 });
  v.renderTo(f.cmd, [{ image: target, clear: [0, 0, 0, 1] }, { view: v.imageViews[0], load: false }], undefined, { width: 64, height: 64 });
  await v.destroyImage(explicit);
  void mips; void sampler;
  await v.destroy();
  void devices; void attach2;

  const glStart = glStage({ profile: 'core' }, ({ gl, width, height }) => {
    const prog = createProgram(gl, { vertex: 'v', fragment: 'f' });
    const u = uniforms(gl, prog, ['uTime'] as const);
    const tri = mesh(gl, { vertices: new Float32Array(6), stride: 8, attributes: [{ location: 0, size: 2, offset: 0 }] });
    const target = renderTarget(gl, width, height, { colors: [gl.GL_RGBA16F] });
    const pp = pingPong(gl, width >> 1, height >> 1, gl.GL_RGBA16F);
    const blur = createBlur(gl);
    const full = fullscreen(gl);
    const tex: number = texture2D(gl, 4, 4, gl.GL_RGBA8, { data: new Uint8Array(64) });
    return {
      frame(time: number) { gl.glUseProgram(prog); gl.glUniform1f(u.uTime, time); tri.draw(); blur.run(target.colors[0], pp); full.draw(); void tex; },
    };
  });
  const vkStart = vkStage({ depth: true }, async (ctx) => ({ render(cmd) { ctx.vk.vkCmdDraw(cmd, 3, 1, 0, 0); } }));
  const vkRunner: StageRunner = run(canvas, vkStart, { requiresVulkan: true, load: { jspi: false } });
  await vkRunner.destroy();
  const runner: StageRunner = run(canvas, glStart, { maxPixels: 2e6, onState: (s: StageState) => void s.kind });
  await runner.destroy();
  const stage: (c: StageContext) => Promise<Stage> = vkStart;
  const m: Mat4 = mul(perspective(1, 1, 0.1, 10), lookAt([0, 0, 3], [0, 0, 0]));
  const planes: Float32Array = frustumPlanes(mul(orthographic(2, 1, 0.1, 10, { zeroToOne: true }), m), { zeroToOne: true });
  const half: number = toHalf(smoothstep(0, 1, 0.5)) + basis(add([0, 1, 0], scaleVec([1, 0, 0], 2)))[0][0];
  void stage; void m; void planes; void half;
}
