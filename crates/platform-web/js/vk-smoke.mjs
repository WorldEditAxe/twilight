// Smoke test of Vulkan in the browser build under Node (Dawn through the `webgpu` npm package as navigator.gpu), in the same
// module and on the same device as a GL context.
//   node vk-smoke.mjs <platform_web.wasm>
// Creates an instance and a device, fills a host-visible buffer on the GPU (vkCmdFillBuffer), waits on a fence and reads it
// back through vkMapMemory; then clears a GL context in the same module. Prints one line per check; exits non-zero when one
// fails.
import { create, globals } from 'webgpu';
import { loadTwilight } from './loader.mjs';
import { createGL } from './facade.mjs';
import { createVulkan } from './vulkan.mjs';

Object.assign(globalThis, globals);

const wasm = process.argv[2];
if (!wasm) { console.error('usage: vk-smoke.mjs <platform_web.wasm>'); process.exit(2); }

let failures = 0;
const check = (name, ok, detail = '') => {
  if (!ok) failures++;
  console.log(`${ok ? 'PASS' : 'FAIL'} ${name}${detail ? ` (${detail})` : ''}`);
};

// Dawn's Node bindings segfault when the instance or adapter is collected: keep both for the whole run.
const instance = create([]);
const adapter = await instance.requestAdapter();
globalThis.__keepAlive = [instance, adapter];

const loaded = await loadTwilight({ wasm, gpu: instance });
const { vk, mem, commands } = createVulkan(loaded);
const x = loaded.instance.exports;
check('one module has both APIs', commands.length > 700 && Object.keys(x).some((n) => n.startsWith('glClear')),
  `${commands.length} vk*, ${Object.keys(x).filter((n) => /^gl[A-Z]/.test(n)).length} gl*`);

const VK_SUCCESS = 0;
const WHOLE = 0xffffffffffffffffn;

// Instance (wasm32 layouts: VkApplicationInfo 28 bytes, VkInstanceCreateInfo 32).
const appName = mem.cstr('vk-smoke');
const app = mem.write(mem.alloc(28), [[0, 'u32', 0], [8, 'ptr', appName], [12, 'u32', 1], [24, 'u32', (1 << 22) | (3 << 12)]]);
const ici = mem.write(mem.alloc(32), [[0, 'u32', 1], [12, 'ptr', app]]);
const out = mem.alloc(64);
let r = await vk.vkCreateInstance(ici, 0, out);
const inst = mem.u32(out);
check('vkCreateInstance', r === VK_SUCCESS && inst !== 0, `VkResult ${r}`);

// Physical device.
mem.setU32(out, 1);
r = await vk.vkEnumeratePhysicalDevices(inst, out, out + 8);
const phys = mem.u32(out + 8);
check('vkEnumeratePhysicalDevices finds one device', r === VK_SUCCESS && mem.u32(out) === 1 && phys !== 0, `VkResult ${r}, count ${mem.u32(out)}`);
const props = mem.alloc(2048);
await vk.vkGetPhysicalDeviceProperties(phys, props);
const apiVersion = mem.u32(props);
const name = mem.readCStr(props + 20, 256);
check('the device reports Vulkan 1.4', (apiVersion >>> 22) === 1 && ((apiVersion >>> 12) & 0x3ff) === 4, `${apiVersion >>> 22}.${(apiVersion >>> 12) & 0x3ff}`);
console.log(`# deviceName: ${name}`);

// Device with one queue of family 0 (VkDeviceQueueCreateInfo 24 bytes, VkDeviceCreateInfo 40).
const prio = mem.alloc(4); mem.setF32(prio, 1);
const qci = mem.write(mem.alloc(24), [[0, 'u32', 2], [12, 'u32', 0], [16, 'u32', 1], [20, 'ptr', prio]]);
const dci = mem.write(mem.alloc(40), [[0, 'u32', 3], [12, 'u32', 1], [16, 'ptr', qci]]);
r = await vk.vkCreateDevice(phys, dci, 0, out);
const dev = mem.u32(out);
check('vkCreateDevice', r === VK_SUCCESS && dev !== 0, `VkResult ${r}`);
await vk.vkGetDeviceQueue(dev, 0, 0, out);
const queue = mem.u32(out);
check('vkGetDeviceQueue', queue !== 0);

// A 256-byte host-visible buffer (VkBufferCreateInfo 40 bytes: size at 16, usage TRANSFER_DST at 24).
const SIZE = 256;
const bci = mem.write(mem.alloc(40), [[0, 'u32', 12], [16, 'u64', SIZE], [24, 'u32', 0x2]]);
r = await vk.vkCreateBuffer(dev, bci, 0, out);
const buffer = mem.u64(out);
check('vkCreateBuffer', r === VK_SUCCESS && buffer !== 0n, `VkResult ${r}`);
const req = mem.alloc(24);
await vk.vkGetBufferMemoryRequirements(dev, buffer, req);
const typeBits = mem.u32(req + 16);
// Memory type 1 is HOST_VISIBLE | HOST_COHERENT (vulkan/README.md, Model).
check('the buffer can live in host-visible memory', (typeBits & 2) !== 0, `memoryTypeBits ${typeBits}`);
const mai = mem.write(mem.alloc(24), [[0, 'u32', 5], [8, 'u64', mem.u64(req)], [16, 'u32', 1]]);
r = await vk.vkAllocateMemory(dev, mai, 0, out);
const memory = mem.u64(out);
check('vkAllocateMemory', r === VK_SUCCESS && memory !== 0n, `VkResult ${r}`);
r = await vk.vkBindBufferMemory(dev, buffer, memory, 0n);
check('vkBindBufferMemory', r === VK_SUCCESS, `VkResult ${r}`);

// Command buffer: fill the buffer with 0xdeadbeef on the GPU.
const cpci = mem.write(mem.alloc(16), [[0, 'u32', 39], [12, 'u32', 0]]);
r = await vk.vkCreateCommandPool(dev, cpci, 0, out);
const pool = mem.u64(out);
const cbai = mem.write(mem.alloc(24), [[0, 'u32', 40], [8, 'u64', pool], [16, 'u32', 0], [20, 'u32', 1]]);
r = await vk.vkAllocateCommandBuffers(dev, cbai, out);
const cmd = mem.u32(out);
check('vkAllocateCommandBuffers', r === VK_SUCCESS && cmd !== 0, `VkResult ${r}`);
const cbbi = mem.write(mem.alloc(16), [[0, 'u32', 42], [8, 'u32', 1]]);
r = await vk.vkBeginCommandBuffer(cmd, cbbi);
const fillReturned = vk.vkCmdFillBuffer(cmd, buffer, 0n, WHOLE, 0xdeadbeef);
check('vkCmd* is synchronous', !(fillReturned instanceof Promise));
r = await vk.vkEndCommandBuffer(cmd);
check('command buffer recorded', r === VK_SUCCESS, `VkResult ${r}`);

// Submit with a fence, wait, map and read.
const fci = mem.write(mem.alloc(12), [[0, 'u32', 8]]);
r = await vk.vkCreateFence(dev, fci, 0, out);
const fence = mem.u64(out);
const cmds = mem.alloc(4); mem.setU32(cmds, cmd);
const si = mem.write(mem.alloc(36), [[0, 'u32', 4], [20, 'u32', 1], [24, 'ptr', cmds]]);
r = await vk.vkQueueSubmit(queue, 1, si, fence);
check('vkQueueSubmit', r === VK_SUCCESS, `VkResult ${r}`);
const fences = mem.alloc(8); mem.setU64(fences, fence);
const t0 = performance.now();
r = await vk.vkWaitForFences(dev, 1, fences, 1, WHOLE);
check('vkWaitForFences (suspends under JSPI)', r === VK_SUCCESS, `VkResult ${r}, ${(performance.now() - t0).toFixed(1)} ms`);
r = await vk.vkMapMemory(dev, memory, 0n, WHOLE, 0, out);
const mapped = mem.u32(out);
check('vkMapMemory', r === VK_SUCCESS && mapped !== 0, `VkResult ${r}`);
let bad = 0;
for (let i = 0; i < SIZE / 4; i++) if (mem.u32(mapped + i * 4) !== 0xdeadbeef) bad++;
check('the GPU filled the buffer with 0xdeadbeef', bad === 0, `${bad} of ${SIZE / 4} words wrong, first 0x${mem.u32(mapped).toString(16)}`);
await vk.vkUnmapMemory(dev, memory);

// The one-call-at-a-time rule.
const pendingCall = vk.vkDeviceWaitIdle(dev);
let threw = null;
try { vk.vkCmdFillBuffer(cmd, buffer, 0n, WHOLE, 0); } catch (e) { threw = e.message; }
check('a call while another is pending throws', threw !== null, threw ?? 'no error');
r = await pendingCall;
check('vkDeviceWaitIdle', r === VK_SUCCESS, `VkResult ${r}`);

// Teardown.
await vk.vkDestroyFence(dev, fence, 0);
await vk.vkDestroyCommandPool(dev, pool, 0);
await vk.vkDestroyBuffer(dev, buffer, 0);
await vk.vkFreeMemory(dev, memory, 0);
await vk.vkDestroyDevice(dev, 0);
await vk.vkDestroyInstance(inst, 0);
check('teardown', true);

// GL in the same module, on the same GPUDevice.
const gl = await createGL({ width: 4, height: 4 }, loaded);
gl.glClearColor(1, 0, 0, 1);
gl.glClear(0x4000);
const px = new Uint8Array(4);
await gl.glReadPixels(0, 0, 1, 1, 0x1908, 0x1401, px);
check('GL in the same module clears to red', px[0] === 255 && px[1] === 0 && px[2] === 0 && px[3] === 255, `[${px}]`);
gl.destroy();

console.log(failures ? `FAILED: ${failures} check(s)` : 'ALL CHECKS PASSED');
process.exit(failures ? 1 : 0);
