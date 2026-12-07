# @worldeditaxe/twilight-web

OpenGL 4.6 (core and compatibility), OpenGL ES 3.2 and Vulkan 1.4 in the browser, implemented over WebGPU: Twilight's
`platform-web` build (one wasm module, `platform_web.wasm`, included) with TypeScript types for every GL command, every
GL enum, and every Vulkan command, structure, enum and handle of `vulkan_core.h`.

## Requirements

- A browser with WebGPU (`navigator.gpu`), or pass your own `device`.
- Vulkan runs with or without JavaScript Promise Integration (`WebAssembly.Suspending`, Chrome / Edge 137+): with JSPI a
  wait suspends the wasm stack; without it, Vulkan uses deferred waits (below). `vulkanSupport(loaded)` tells:
  `{ ok, mode: 'jspi' | 'deferred', reason? }`. GL commands that wait for the GPU (`glReadPixels`, `glFinish`, sync
  objects, buffer readback) use JSPI when there is one; without it, GL drawing works but such a wait finds its result only
  if the GPU has already finished.
- Nothing to wire up for the wasm: the package finds `platform_web.wasm` (and glslang's) by itself. Bundlers emit it as
  an asset from `new URL('./platform_web.wasm', import.meta.url)` (Vite's build, webpack 5); under Vite's dev server,
  whose dependency pre-bundle has no wasm next to it, the package's own file is fetched. `loadTwilight({ wasm })`
  overrides it (another URL, the bytes, or a compiled module).

## Vulkan without JSPI: deferred waits

Where the browser has no JSPI (Safari, Firefox, older Chrome), or with `createVk(loaded, { deferWaits: true })` /
`createVkContext({ deferWaits: true })` / `run(..., { load: { jspi: false } })`, a Vulkan call that must wait for the GPU
returns early with what it waits for; the runtime awaits it and runs the call again, which then completes. The API is the
same (every non-recording call already returns a Promise). The limits:

- A wait in the middle of a `vkQueueSubmit`, after part of the submission went to the GPU, cannot be deferred: the call
  rejects with an error saying it needs JSPI. That is a readback the emulation needs to go on: the counts of transform feedback, geometry, mesh and some tessellation draws, triangle
  fans or restarting strips whose indices the GPU wrote, copies between compressed and uncompressed images; also host
  image copies and `vkGetCalibratedTimestamps`.
- Polling waits (a fence that was never submitted, `vkWaitSemaphores` on a value the host has not signaled yet) spin
  until their timeout instead of sleeping.
- C programs compiled to wasm that call `vk*` synchronously still need JSPI.

## Entry points

The core entries are the APIs as in C. Everything else is optional, tree-shakeable, and written on the public core API,
so it doubles as example code; the main entry imports none of it.

| Path | |
| --- | --- |
| `@worldeditaxe/twilight-web` | `createGL` / `createGLSync` (on a canvas: EGL-style window surface, `swapBuffers`), `loadTwilight` / `unloadTwilight`, `presentToCanvas` (readback), `vulkanSupport`, `createVulkan` (raw), every `GL_*` constant |
| `/gl` | Only the `GL_*` constants (gl.xml: GL, GLES, extensions), as typed literals |
| `/vulkan` | `createVk`: Vulkan as in C, with JS marshalling; every `VK_*` constant; the generated types; `vulkanSupport` (also in the main entry) |
| `/canvas` | (deprecated in 0.4) `attachCanvas`, `fitSize`, `GpuPresenter` |
| `/gl-utils` | GL helpers: `createProgram`, `uniforms`, `texture2D`, `cubemap`, `framebuffer`, `renderTarget`, `pingPong`, `createBlur`, `fullscreen`, `mesh`, `glStage` |
| `/vk` | Vulkan helpers on `/vulkan`: `createVkContext` (instance, device, swapchain on a canvas, frames in flight, buffers, images, textures with mip chains (given, or generated on the GPU with `vkCmdBlitImage`), samplers, shaders, descriptors, pipelines, layout-tracked barriers, offscreen passes), `vkStage`, `enumerate` |
| `/math` | ... also `add`, `scaleVec`, `length`, `lerp3`, `smoothstep`, `basis`, `orthographic`, `frustumPlanes`, `toHalf` |
| `/stage` | `run(canvas, stage, opts)` / `StageRunner`: loading (with wasm download progress), DPR and pixel budget, pause when hidden, states and errors; `Orbit` camera |
| `/math` | column-major `mat4` / `vec3`: `perspective`, `lookAt`, `mul`, `invert`, `orbitEye` ... |
| `/glslang` | GLSL to SPIR-V in the page (glslang in wasm, ~1 MB, opt-in): `loadGlslang()`, `compileGLSL()` |
| `/gpu-present` | The presenter itself (`GpuPresenter`, `trackDefaultFramebuffers`), as in 0.1.0 |

## OpenGL quickstart: a triangle

```ts
import { createGL, GL_ARRAY_BUFFER, GL_STATIC_DRAW, GL_FLOAT, GL_COLOR_BUFFER_BIT, GL_TRIANGLES } from '@worldeditaxe/twilight-web';
import { createProgram } from '@worldeditaxe/twilight-web/gl-utils';

const gl = await createGL({ canvas, profile: 'core' });          // the default framebuffer is the canvas's drawing buffer
const program = createProgram(gl, {
  vertex: `#version 460 core
    layout(location = 0) in vec2 pos;
    void main() { gl_Position = vec4(pos, 0.0, 1.0); }`,
  fragment: `#version 460 core
    out vec4 color;
    void main() { color = vec4(1.0, 0.6, 0.2, 1.0); }`,
});
const [vao] = gl.glGenVertexArrays(1);
const [vbo] = gl.glGenBuffers(1);
gl.glBindVertexArray(vao);
gl.glBindBuffer(GL_ARRAY_BUFFER, vbo);
gl.glBufferData(GL_ARRAY_BUFFER, new Float32Array([0, 0.6, -0.6, -0.5, 0.6, -0.5]), GL_STATIC_DRAW);
gl.glEnableVertexAttribArray(0);
gl.glVertexAttribPointer(0, 2, GL_FLOAT, false, 8, 0);

function frame() {
  gl.glViewport(0, 0, canvas.width, canvas.height);
  gl.glClearColor(0.05, 0.05, 0.1, 1);
  gl.glClear(GL_COLOR_BUFFER_BIT);
  gl.glUseProgram(program);
  gl.glDrawArrays(GL_TRIANGLES, 0, 3);
  gl.swapBuffers();                                               // eglSwapBuffers: the frame appears in the canvas
  requestAnimationFrame(frame);
}
frame();
```

Every `GL_*` constant is also a member of the context (`gl.GL_TRIANGLES`), so code ported from C or from the playground
works either way. The context is bound to the canvas as an EGL window surface or a WebGL context is: its default
framebuffer is the canvas's drawing buffer, set `canvas.width` / `canvas.height` and the next frame has the new size (no
resize call); `gl.swapBuffers()` shows the frame (eglSwapBuffers, with the contents preserved). There is no implicit
present: a frame appears when it is swapped. `swapBuffers` returns a Promise that resolves when the GPU has finished
the previous frame; `await` it to keep the CPU at most one frame ahead (a swap interval's effect), or ignore it.
`createGL()` without a loaded module loads one, and `gl.destroy()` then frees it too.

## OpenGL ES quickstart

`profile: 'es'` is a real OpenGL ES context (`api: 'gles'`, version 3.2 unless given):

```ts
const gl = await createGL({ canvas, profile: 'es' });
gl.glGetString(gl.GL_VERSION);   // "OpenGL ES 3.2 Twilight ..."
const program = createProgram(gl, {
  vertex: `#version 320 es
    layout(location = 0) in vec2 pos;
    void main() { gl_Position = vec4(pos, 0.0, 1.0); }`,
  fragment: `#version 320 es
    precision mediump float;
    out vec4 color;
    void main() { color = vec4(0.4, 0.8, 1.0, 1.0); }`,
});
// ... the same calls as the OpenGL triangle
```

## Vulkan quickstart: a triangle, as in C

`createVk(loaded)` is Vulkan with C's names and parameters. Structures are JS objects with the C member names (sType
filled in, counts taken from arrays, `char *` as strings, pNext as a structure with its sType); outputs are `vk.out()`
boxes (`&variable` in C, `.value` after the call); results are C's VkResult numbers (`vk.check(r)` throws a `VkError`
naming an error code). Every pointer also takes an address, so code ported from C works as is. Calls that may wait return
Promises (they may wait for the GPU: with JSPI, or deferred waits without it) and run one at a time in call order;
`vkCmd*` record synchronously.

```ts
import { loadTwilight } from '@worldeditaxe/twilight-web';
import { createVk, VK_API_VERSION_1_3, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES /* , ... */ } from '@worldeditaxe/twilight-web/vulkan';

const vk = createVk(await loadTwilight());

const instance = vk.out();
vk.check(await vk.vkCreateInstance({
  pApplicationInfo: { pApplicationName: 'triangle', apiVersion: VK_API_VERSION_1_3 },
  ppEnabledExtensionNames: ['VK_KHR_surface', 'VK_TWILIGHT_canvas_surface'],
}, null, instance));

const count = vk.out(0), physicalDevices = vk.out();
vk.check(await vk.vkEnumeratePhysicalDevices(instance.value, count, null));
vk.check(await vk.vkEnumeratePhysicalDevices(instance.value, count, physicalDevices));

const device = vk.out();
vk.check(await vk.vkCreateDevice(physicalDevices.value[0], {
  pNext: { sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, dynamicRendering: 1, synchronization2: 1 },
  pQueueCreateInfos: [{ queueFamilyIndex: 0, pQueuePriorities: [1] }],
  ppEnabledExtensionNames: ['VK_KHR_swapchain'],
}, null, device));

// The canvas is the window: a surface for it, then the swapchain at its current extent (the canvas's size).
const surface = vk.out(), capabilities = vk.out(), swapchain = vk.out();
vk.check(await vk.vkCreateCanvasSurfaceTWILIGHT(instance.value, { canvas }, null, surface));
await vk.vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physicalDevices.value[0], surface.value, capabilities);
vk.check(await vk.vkCreateSwapchainKHR(device.value, {
  surface: surface.value, minImageCount: 3, imageFormat: VK_FORMAT_B8G8R8A8_UNORM,
  imageColorSpace: VK_COLOR_SPACE_SRGB_NONLINEAR_KHR, imageExtent: capabilities.value.currentExtent,
  imageArrayLayers: 1, imageUsage: VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, preTransform: VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
  compositeAlpha: VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, presentMode: VK_PRESENT_MODE_FIFO_KHR, clipped: true,
}, null, swapchain));

const vert = vk.out();
vk.check(await vk.vkCreateShaderModule(device.value, { pCode: vertexSpirv }, null, vert));   // codeSize filled in
const pipelines = vk.out();
vk.check(await vk.vkCreateGraphicsPipelines(device.value, null, 1, [{
  pNext: { sType: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, pColorAttachmentFormats: [VK_FORMAT_B8G8R8A8_UNORM] },
  pStages: [{ stage: VK_SHADER_STAGE_VERTEX_BIT, module: vert.value, pName: 'main' },
            { stage: VK_SHADER_STAGE_FRAGMENT_BIT, module: frag.value, pName: 'main' }],
  pVertexInputState: {}, pInputAssemblyState: { topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST },
  pViewportState: { viewportCount: 1, scissorCount: 1 }, pRasterizationState: { lineWidth: 1 },
  pMultisampleState: { rasterizationSamples: VK_SAMPLE_COUNT_1_BIT },
  pColorBlendState: { pAttachments: [{ colorWriteMask: 0xf }] },
  pDynamicState: { pDynamicStates: [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR] },
  layout: pipelineLayout.value, basePipelineIndex: -1,
}], null, pipelines));

// each frame: vkWaitForFences, then vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, imageAvailable, null, imageIndex)
// (VK_ERROR_OUT_OF_DATE_KHR: the canvas was resized: recreate the swapchain), vkResetFences, vkBeginCommandBuffer, then
vk.vkCmdBeginRendering(cmd, {
  renderArea: { offset: { x: 0, y: 0 }, extent: { width, height } }, layerCount: 1,
  pColorAttachments: [{ imageView: imageViews[imageIndex.value], imageLayout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    loadOp: VK_ATTACHMENT_LOAD_OP_CLEAR, storeOp: VK_ATTACHMENT_STORE_OP_STORE, clearValue: { color: { float32: [0, 0, 0, 1] } } }],
});
vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines.value[0]);
vk.vkCmdDraw(cmd, 3, 1, 0, 0);
vk.vkCmdEndRendering(cmd);
// ... vkQueueSubmit, then vkQueuePresentKHR: the canvas shows the image (VK_SUBOPTIMAL_KHR after a resize: recreate)
```

The same with the optional `/vk` helpers (the full sequence, written out in C style, is `dist/vk.js`):

```ts
import { createVkContext, VK_PIPELINE_BIND_POINT_GRAPHICS } from '@worldeditaxe/twilight-web/vk';
import { loadGlslang } from '@worldeditaxe/twilight-web/glslang';

const v = await createVkContext({ canvas, glslang: await loadGlslang() });
const pipeline = await v.graphicsPipeline({
  layout: await v.pipelineLayout([]),
  vertex: await v.shader(vertexGlsl, 'vertex'), fragment: await v.shader(fragmentGlsl, 'fragment'),
});
async function frame() {
  const f = await v.beginFrame();            // fence, acquire, begin (a resized canvas gets a new swapchain)
  v.beginRendering(f.cmd, { clear: [0, 0, 0, 1] });
  v.vk.vkCmdBindPipeline(f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
  v.vk.vkCmdDraw(f.cmd, 3, 1, 0, 0);
  await v.endFrame();                        // submit and present
  requestAnimationFrame(frame);
}
frame();
```

The types mirror `vulkan_core.h`: an interface per structure (`VkBufferCreateInfo` ...), enum types as unions of their
values, 64-bit flags (`VkPipelineStageFlags2` and their bits) as bigints, branded handles (`VkDevice` is a 32-bit
address, `VkBuffer` a bigint; one cannot be passed for another).

## The canvas as a window

**GL.** `createGL({ canvas })` binds the context to the canvas as eglCreateWindowSurface binds one to a window: the
default framebuffer is the canvas's drawing buffer and follows `canvas.width` / `canvas.height` (read lazily, as EGL
and WebGL do: when a frame starts, at its first `glViewport`, `glClear` or `glBindFramebuffer` after a swap, and at
`swapBuffers`), and `gl.swapBuffers()` presents (eglSwapBuffers; contents preserved). In addition to eglSwapBuffers it
returns a Promise that resolves when the GPU has finished the previous frame: optional to await (pacing). Without a canvas a context renders off screen (its own default
framebuffer, or `createSurface` pbuffers); `presentToCanvas(gl, canvas2d)` copies one into a 2D canvas by readback.

**Vulkan.** `VK_TWILIGHT_canvas_surface` (an instance extension, spec version 1, requiring `VK_KHR_surface`; listed
by `vkEnumerateInstanceExtensionProperties`) adds `vkCreateCanvasSurfaceTWILIGHT(instance, { canvas }, pAllocator,
pSurface)`, the counterpart of vkCreateMetalSurfaceEXT / vkCreateWin32SurfaceKHR, also reachable through
`vkGetInstanceProcAddr(instance, 'vkCreateCanvasSurfaceTWILIGHT')`. Enable it in `ppEnabledExtensionNames` (given as an
array) with `VK_KHR_surface`; on an instance without it the command returns `VK_ERROR_EXTENSION_NOT_PRESENT`.
`VkCanvasSurfaceCreateInfoTWILIGHT.sType` is `VK_STRUCTURE_TYPE_CANVAS_SURFACE_CREATE_INFO_TWILIGHT` (1000999000,
outside the registry's assigned range), filled in when omitted. The surface behaves as a desktop WSI's: its capabilities'
`currentExtent` is the canvas's size, `vkGetPhysicalDeviceSurfaceFormatsKHR` lists first the format the canvas shows
without conversion, `vkQueuePresentKHR` puts the image on the canvas (a render pass on the swapchain image is drawn
straight into the canvas when it can be), and after the canvas is resized `vkAcquireNextImageKHR` returns
`VK_ERROR_OUT_OF_DATE_KHR` and `vkQueuePresentKHR` `VK_SUBOPTIMAL_KHR` until the swapchain is recreated.

**Nothing WebGPU-shaped is asked of a program.** Frames in flight are the application's choice, as on any Vulkan
implementation (fences and semaphores mean what they mean); descriptors may stay unwritten when the shaders do not
read them, and `nullDescriptor` (VK_EXT_robustness2) is supported, so a set need not be filled with dummies; GL needs no
flush or pacing call besides `swapBuffers`.

## Stages and the frame loop

```ts
import { run } from '@worldeditaxe/twilight-web/stage';
import { glStage, createProgram } from '@worldeditaxe/twilight-web/gl-utils';

const runner = run(canvas, glStage({ profile: 'es' }, ({ gl }) => {
  const program = createProgram(gl, { vertex, fragment });
  return { frame(time, dt) { /* draw */ } };
}), { maxPixels: 2e6, onState: (s) => console.log(s.kind) });
```

`run` starts when the canvas scrolls into view, reports `loading` (with the wasm's download progress), `running`,
`unsupported`, `nojspi` or `error`, follows the canvas's size and pauses while it is hidden. `vkStage` (from `/vk`) does
the same for a Vulkan scene (`update`, `prepare`, `render` per frame).

## GLSL to SPIR-V

`@worldeditaxe/twilight-web/glslang` ships glslang (the `@webgpu/glslang` 0.0.15 build; glslang is BSD-3-Clause and
other permissive licenses, see https://github.com/KhronosGroup/glslang). Nothing else imports it, and it finds its wasm
by itself like the main module (`loadGlslang({ wasm })` overrides it).

## C programs in the module's memory

A C program compiled to wasm32 can run inside Twilight's linear memory and call Vulkan (or GL) as on the desktop, as the
website's ports of vkQuake, Filament and RBDOOM-3-BFG do. Link it with

    --import-memory --global-base=<loaded.reserved> --import-table --table-base=65536   (PROGRAM_TABLE_BASE)

and, in the page:

```ts
const loaded = await loadTwilight({ reserve: 40 << 20 });       // the program's data and stack: loaded.reserved
const table = loaded.programTable(bytes);                      // Twilight's function table, grown for the program
for (const [name, f] of Object.entries(windowSystem)) loaded.hookVulkan(name, f);   // the page's WSI, see below
const env = { memory: loaded.instance.exports.memory, __indirect_function_table: table };
for (const i of WebAssembly.Module.imports(module)) if (/^vk/.test(i.name)) env[i.name] = windowSystem[i.name]
  ? new WebAssembly.Suspending(windowSystem[i.name]) : loaded.instance.exports[i.name];   // missing: an error
const instance = await WebAssembly.instantiate(module, { env, ... });
const end = loaded.beginProgram();                              // a "blocking allowed" scope for the program's calls
try { await WebAssembly.promising(instance.exports._start)(); } finally { end(); }
```

- **Function pointers.** The program's functions are entries of Twilight's own (exported, growable) function table, so the
  pointers `vkGetInstanceProcAddr` / `vkGetDeviceProcAddr` return are callable from C: volk, vulkan-hpp's dynamic
  dispatcher or BlueVK work as they are, given `vkGetInstanceProcAddr` (the import) as the loader's entry point. They
  return NULL for what the instance or device does not have (a command of an extension that is not advertised or not
  enabled), as a driver does.
- **The window system** is the page's (canvas surfaces and swapchains, `createVk`): `loaded.hookVulkan(name, f)` makes
  the pointers of `vkCreateInstance`, `vkEnumerateInstanceExtensionProperties`, `vkCreateCanvasSurfaceTWILIGHT`,
  `vkDestroySurfaceKHR`, `vkGetPhysicalDeviceSurfaceCapabilities(2)KHR`, `vkGetPhysicalDeviceSurfaceFormats(2)KHR`,
  `vkCreateSwapchainKHR`, `vkDestroySwapchainKHR`, `vkAcquireNextImage(2)KHR` and `vkQueuePresentKHR` call the page's `f`
  (C arguments; it may return a Promise).
- **Waits.** The program calls Twilight's exports directly (wasm to wasm) inside `beginProgram()`'s scope, from its
  `WebAssembly.promising` entry: a command that waits for the GPU suspends the whole C stack (JSPI).
- `loaded.reserved` is the module's first allocation (the same address in every page, for a given `platform_web.wasm`):
  check it against the address the program was linked for.

## Changes in 0.4.7

- GLSL: atomic functions on a field of a struct in a shader storage block (`atomicAdd(cmds[i].instanceCount, 1u)` on a
  member `DrawCommand cmds[]`, or on a field of a struct member) compiled to an error ("atomic operations require an int or
  uint member"); the struct is now stored with atomic words.
- `loaded.reserved` is unchanged from 0.4.6 (programs linked for it need no relinking).

## Changes in 0.4.6

- Vulkan texture lookups whose sampler and view need nothing emulated (no border color, mirror clamp, swizzle, unnormalized
  coordinates or LOD bias: most of them) are the hardware's own lookups. The translated shaders keep the emulation for the others
  in a branch that a per-draw constant (`vk_plain`, one flag per sampler state record) turns off: a pipeline is made in the
  variant for the records of its draws, so the emulation (gradients and levels of detail by hand, the record read at every tap,
  the swizzle as an array indexed at run time) is dead code where it changes nothing. A one-texture blit was 2 to 4 ms of a
  frame on an M2 at 2087x1148 for that code alone. On a Radeon 780M, RBDOOM-3-BFG's full-screen rgba8 pass took half the time.
  Depth comparisons at level 0 (`SampleCmpLevelZero`) take the same constant.
- A render pass that draws nothing and loads and stores all its attachments is left out: on a tiled GPU (Apple's) it read
  every attachment into tile memory and wrote it back. RBDOOM-3-BFG had three per frame (about 0.45 ms each on an M2).

## Changes in 0.4.5

- Depth of 24-bit formats: a draw no longer writes `frag_depth` to round its fragments' depth to the 24-bit steps (the texture
  is a float one on Apple and AMD) unless its depth attachment holds depths that need it: a clear between the steps (0 and 1
  are on them) or texels copied, blitted or resolved in. Every pipeline that tested `LESS_OR_EQUAL`, `EQUAL`,
  `GREATER_OR_EQUAL` or a dynamic compare operation exported its depth, which turns off the early depth test, and on Apple's
  GPUs hidden surface removal: every covered fragment ran the fragment shader, occluded or not. RBDOOM-3-BFG's lighting pass
  took a third less time on a Radeon 780M.
- Depth comparisons at an explicit level of detail (HLSL's `SampleCmpLevelZero`, the PCF taps of shadow maps) are the
  hardware's (`textureSampleCompareLevel`) wherever the sampler and the view select level 0 with the magnification filter and,
  for a border address mode, the filter's footprint is inside the image; by hand (texel loads with the wrap modes and the
  compare operation as data) only elsewhere. RBDOOM-3-BFG's lighting pass took half the time again.

## Changes in 0.4.4

- Mapped memory: a vertex buffer is compared with what the GPU has only where the draws read it (the vertices or instances of
  each draw, by the strides and attributes of the bound pipeline; for an indexed draw, from its lowest to its highest index,
  read from mapped index memory), not from its binding offset to the end of the buffer. A program that writes each frame's
  vertices into one large mapped buffer and binds it at an offset per draw (RBDOOM-3-BFG) no longer has the rest of that
  buffer hashed at every submit. Indirect draws, GPU-written indices and dynamic vertex input still name the whole binding.

## Changes in 0.4.3

- Mapped memory: a buffer with a device address is compared with what the GPU has (at every submit, to find what the
  application wrote) only where the commands name it, unless a shader of the batch dereferences addresses (then whole, as
  before). Programs that give every buffer an address (NVRHI) had all their mapped upload and vertex buffers hashed whole at
  every submit: two thirds of RBDOOM-3-BFG's frame.
- GPU timestamps in a render pass (`vkCmdWriteTimestamp`) no longer split it: the timestamp is written when the pass ends,
  with the resolves of its occlusion queries. Before, the pass ended at each timestamp and went on in a new one that loaded its
  attachments again: on a tiling GPU (Apple's) that is a store and a load of every attachment per timer. Timestamps with nothing recorded between
  them share one written value (one empty compute pass instead of one each).
- Shaders: no code after a `return`, `break` or `continue` (the source's own, or the `return` the translator added after an
  `if` whose branches all return): the browser's WGSL compiler warned "code is unreachable" for each such module.
- `twilight_vk_api_time` (an export of the wasm module): the calls of the Vulkan commands that wait for the GPU or hand it
  work, and the time spent in them, for a page to see how much of a frame waits for the GPU.

## Changes in 0.4.2

- A comparison sampler in a plain filtering binding gets a variant without the comparison, and one in a non-filtering binding
  the nearest variant without it, whatever the texture (Vulkan ignores a sampler's compare for lookups that do not compare:
  RBDOOM-3-BFG's samplers, made after its shadow sampler, all have one).
- GPU timestamps: a call without `VK_QUERY_RESULT_WAIT_BIT` reports a timestamp that is not back yet as not ready once per
  submission; a second call with no submission in between waits for it (a program that spins on the query, as NVRHI's
  `getTimerQueryTime` does, would otherwise never let the page's event loop bring it back).
- Device addresses: the address space is what the arena's windows reach (up to 2^32 bytes) instead of a fixed GiB. An address
  range is reserved for every memory allocated with `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT`, used by a shader or not
  (NVRHI allocates all its buffers so): a level's worth of buffers no longer runs out of addresses (`vkAllocateMemory` gave
  `VK_ERROR_OUT_OF_DEVICE_MEMORY` with memory to spare).

## Changes in 0.4.1

- C programs: Twilight's function table is exported and growable (`table`, `programTable`, `PROGRAM_TABLE_BASE`), the page's
  window system can stand behind `vkGet*ProcAddr` (`hookVulkan`), `beginProgram` (above).
- Vulkan subgroups: the subgroup sizes are the browser's (`GPUAdapterInfo.subgroupMinSize` / `subgroupMaxSize`; they were
  reported as 4..128), so programs that need sizes within a range (vkQuake's SSAO: 4..64) use them.
- Timestamps without the `timestamp-query` feature no longer stall: a timestamp is the time the page sees the GPU done
  with the work before it (`onSubmittedWorkDone`), taken when it comes, not waited for at the timestamp; its query is
  available once the GPU got there (they also work with deferred waits now).
- GPU timestamps (with `timestamp-query`) are read back asynchronously after each submission: `vkGetQueryPoolResults`
  without `VK_QUERY_RESULT_WAIT_BIT` finds the values that came back instead of waiting for the GPU.
- A comparison sampler used to sample a texture without comparing gets a plain variant behind the scenes (WebGPU binds
  comparison and filtering samplers differently).
- `vkWaitForPresentKHR` / `vkWaitForPresent2KHR` waited on a condition variable, which panics in the browser build: they
  now wait for the GPU future of the present (suspending, or deferred), and `vkAcquireNextImageKHR` with every image held
  times out instead of panicking.

## Migrating from 0.1.0

Everything 0.1.0 exported still works. What changed:

- `profile: 'es'` now creates an OpenGL ES context (it used to give a desktop 4.6 core context unless `api: 'gles'` was
  passed too). Pass `api: 'gl'` for the old behavior.
- `loadTwilight` starts `trackDefaultFramebuffers` itself; calling it yourself returns the same tracker (once per device
  now). No more "call it before createGL".
- Replace hand-wired `GpuPresenter` code with `createGL({ canvas })` + `gl.swapBuffers()` (GL) or a canvas surface
  (Vulkan, below).
- Replace hand-written GL enum tables with the `GL_*` exports.
- Replace hand-written Vulkan struct writers with `createVk` (`/vulkan`): `mem.write(p, [[offset, 'u32', v], ...])`
  becomes an object argument; `await vk.vkX(..., out)` + `mem.u64(out)` becomes `vk.out()` + `.value`.
- `GpuPresenter.present(w, h)` now also draws a framebuffer of another size (scaled) where it returned false.

0.3.1 adds mipmapped textures to `/vk` (`v.texture(w, h, [level0, level1, ...])` or `{ generateMips: true }`),
`image(..., mips)`, `transition(..., discard)`, `renderTo` with views, `load: false` and an explicit area, more sampler and
blend options, `destroyBuffer`, and the math helpers above.

**From 0.3 to 0.4 (presentation):**

- GL: `createGL({ canvas })` then `gl.swapBuffers()` each frame (was `gl.present()`; `swapBuffers` now returns a
  Promise you may await for pacing instead of `device.queue.onSubmittedWorkDone()`). Resize by setting
  `canvas.width` / `canvas.height` (was `gl.view.resize()` / `fit()`); `canvasOptions` is gone (size the canvas yourself).
- Vulkan: enable `VK_TWILIGHT_canvas_surface`, create the surface with `vkCreateCanvasSurfaceTWILIGHT(instance,
  { canvas }, null, pSurface)` (was `attachCanvas(loaded, canvas)` + `vkCreateHeadlessSurfaceEXT`), size the swapchain
  from `vkGetPhysicalDeviceSurfaceCapabilitiesKHR` `currentExtent`, and recreate it on `VK_ERROR_OUT_OF_DATE_KHR` from
  acquire / `VK_SUBOPTIMAL_KHR` from present. Read the surface's formats instead of `navigator.gpu.getPreferredCanvasFormat()`.
  `presenter.directFrames` and the like are gone from user code.
- No wasm URL plumbing (`?url` imports) is needed any more.
- `/stage`'s StageContext no longer has `view`, `presenter`, `framebuffers`; `/vk`'s VkContext has `canvas` instead of
  `view`, and `recreateSwapchain()`.
- Deprecated, still working until the next release (with a console warning once): `attachCanvas`, `createGL({ canvas:
  view })`, `canvasOptions`, `gl.present()`, `gl.view`, and swapchains on headless surfaces shown through an attached view.

From 0.2 to 0.3: Vulkan no longer needs JSPI (deferred waits, above). `run`'s `requiresJspi` became `requiresVulkan` (the
old name still works) and gates on `vulkanSupport` after loading, reporting `unsupported` instead of `nojspi`.

## Build and test

```sh
npm run build    # dist/: the runtime, platform_web.wasm, glslang, the compiled helpers, gl.d.ts
npm test         # pack, install the tarball in a new project, strict tsc of test/consumer.ts, import every entry in Node,
                 # compile GLSL, and test/layout.mjs (builders' bytes vs clang's wasm32 offsets; all structs when clang is here)
npm run gen:vk   # regenerate src/vk/ from vulkan_core.h with clang --target=wasm32 (committed: building needs no clang)
npm run gen:gl   # regenerate src/gl-enums.* from gl.xml
```

The wasm is taken from `$TWILIGHT_WASM`, else `../../../package-repo/lib/twilight/platform_web.wasm`, or pass its path
to `node scripts/build.mjs`. `TSC` names the TypeScript compiler.
