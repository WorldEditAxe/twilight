// The Vulkan side of the Twilight wasm module (see loader.mjs): the module that has the `gl*` entry points has every `vk*`
// entry point too, over the same GPUDevice.
//
//   const loaded = await loadTwilight({ wasm });
//   const { vk, mem, calls, deferred } = createVulkan(loaded);   // or createVulkan(loaded, { deferWaits: true })
//   const info = mem.alloc(32); ...                       // C structs in the module's linear memory (wasm32 layout)
//   const r = await vk.vkCreateInstance(info, 0, out);    // VkResult
//
// Conventions:
//  * Arguments are the C ones: pointers and dispatchable handles (VkInstance, VkDevice, VkQueue, VkCommandBuffer ...) are
//    addresses in linear memory (numbers); non-dispatchable handles (VkBuffer, VkFence ...), VkDeviceSize and other 64-bit
//    values are BigInts. Structures are laid out as on wasm32: 4-byte pointers and size_t, 8-byte aligned 64-bit members.
//  * Recording commands (`vkCmd*`) are synchronous. Every other command returns a Promise: any of them may wait for the GPU
//    (a fence, a readback into mapped memory). One call at a time: a call while another is still pending (Vulkan's or GL's)
//    throws; await each Promise first.
//  * Two ways to wait, chosen by createVulkan; the API is the same:
//    - JSPI (`loaded.jspi`, the default when the runtime has WebAssembly.Suspending / promising): the wasm stack is
//      suspended while the GPU works (the export is wrapped in WebAssembly.promising).
//    - Deferred waits (`deferred: true` in the result; automatic when `loaded.jspi` is false, e.g. Safari, Firefox,
//      Chrome < 137 or loadTwilight({ jspi: false }); forced with createVulkan(loaded, { deferWaits: true })): the plain
//      export runs in a deferred-wait scope (twilight_vk_defer_begin / _end; gpu/src/blocking.rs `defer`). A wait that
//      cannot complete now does not suspend: the command returns early with the futures it waited for, this module awaits
//      them (gpu-imports.mjs waitAsync: onSubmittedWorkDone, mapAsync) and calls the command again, which finds them
//      complete. The readbacks one run started are given back to the next (crates/gpu-web WebAdapter's Replay), so the
//      run after the await completes. vkWaitForFences keeps its timeout (the run after the await gets what is left of it);
//      a present's pacing wait (more than 3 frames ahead of the GPU) is awaited after the command, which is not re-run.
//      What it cannot do: a wait in the middle of a vkQueueSubmit, after GPU work of the submission was sent (a readback
//      the emulation makes to go on: the counts of transform feedback,
//      geometry, mesh and some tessellation draws; fans or restarting strips whose indices the GPU wrote; copies between
//      compressed and uncompressed images; a shader abort found by the next submission; also host image copies and
//      calibrated timestamps). Such a command rejects with an Error ("... needs JSPI"); the work it submitted may be wrong. Polling loops that sleep (a fence that was never submitted,
//      vkWaitSemaphores on a value the host has not signaled) spin until their timeout instead of sleeping.
//    C programs compiled to wasm that call vk* synchronously still need JSPI.
//  * `calls[name]` (every command but vkCmd*): the same Promise-returning call, without the one-call-at-a-time check, for a
//    wrapper that queues its calls itself (it sets `loaded.pending` around each, as `vk` does). Use it instead of
//    `loaded.exports[name]`, which is the JSPI export only.

const BUSY = 'Twilight: a blocking call is pending; await it first';

/** Whether `name` is a Vulkan command that never waits (command buffer recording). */
export const isRecording = (name) => name.startsWith('vkCmd');

/** Helpers for C structures in the module's linear memory. */
export function memoryHelpers(loaded) {
  const x = loaded.instance.exports;
  const sizes = new Map();
  const dv = () => new DataView(x.memory.buffer);
  const enc = new TextEncoder();
  const dec = new TextDecoder();
  const mem = {
    /** `size` bytes, zero-filled and 8-aligned; free with `mem.free`. */
    alloc(size) {
      const p = x.twilight_alloc(size);
      if (!p) throw new Error(`Twilight: out of memory (${size} bytes)`);
      new Uint8Array(x.memory.buffer, p, size).fill(0);
      sizes.set(p, size);
      return p;
    },
    free(p) {
      if (!p) return;
      x.twilight_free(p, sizes.get(p) ?? 0);
      sizes.delete(p);
    },
    /** A NUL-terminated UTF-8 copy of `s`. */
    cstr(s) {
      const b = enc.encode(s);
      const p = mem.alloc(b.length + 1);
      new Uint8Array(x.memory.buffer, p, b.length).set(b);
      return p;
    },
    readCStr(p, max = 4096) {
      const u = new Uint8Array(x.memory.buffer, p, max);
      const n = u.indexOf(0);
      return dec.decode(u.subarray(0, n < 0 ? max : n));
    },
    bytes: (p, len) => new Uint8Array(x.memory.buffer, p, len),
    u32: (p) => dv().getUint32(p, true),
    i32: (p) => dv().getInt32(p, true),
    u64: (p) => dv().getBigUint64(p, true),
    f32: (p) => dv().getFloat32(p, true),
    setU32: (p, v) => dv().setUint32(p, v >>> 0, true),
    setI32: (p, v) => dv().setInt32(p, v, true),
    setU64: (p, v) => dv().setBigUint64(p, BigInt.asUintN(64, BigInt(v)), true),
    setF32: (p, v) => dv().setFloat32(p, v, true),
    /** Writes fields `[offset, 'u32' | 'i32' | 'u64' | 'f32' | 'ptr', value]` at `p` and returns `p`. */
    write(p, fields) {
      for (const [off, type, v] of fields) {
        if (type === 'u64') mem.setU64(p + off, v);
        else if (type === 'f32') mem.setF32(p + off, v);
        else if (type === 'i32') mem.setI32(p + off, v);
        else mem.setU32(p + off, v);
      }
      return p;
    },
  };
  return mem;
}

/** The argument of the commands whose timeout the deferred waits keep (nanoseconds, BigInt). */
const TIMEOUT_ARG = { vkWaitForFences: 4 };
const NO_TIMEOUT = 0xffffffffffffffffn;
/** Futures one deferred call can report. */
const DEFER_CAP = 256;
/** Runs of one deferred call before it is given up on (each waits for a future; a bug otherwise). */
const MAX_RUNS = 10000;

/** Whether the module has the deferred-wait entry points (twilight_vk_defer_begin / _end). */
export const canDeferWaits = (loaded) => typeof loaded.instance.exports.twilight_vk_defer_begin === 'function';

/** `f` (a plain vk* export) run in deferred-wait scopes until it completes (see the top of this file). */
function deferring(loaded, name, f, buf) {
  const x = loaded.instance.exports;
  const ti = TIMEOUT_ARG[name];
  return async (...args) => {
    let deadline = Infinity;
    if (ti !== undefined) {
      const t = BigInt.asUintN(64, BigInt(args[ti]));
      if (t !== NO_TIMEOUT) deadline = performance.now() + Number(t) / 1e6;
    }
    for (let runs = 1; ; runs++) {
      if (runs > MAX_RUNS) throw new Error(`Twilight: ${name} was run ${MAX_RUNS} times without completing (deferred waits)`);
      x.twilight_vk_defer_begin(runs > 1 ? 1 : 0);
      let r;
      let word;
      try { r = f(...args); } finally { word = x.twilight_vk_defer_end(buf, DEFER_CAP) >>> 0; }
      if (word & 2) {
        throw new Error(`Twilight: ${name} had to wait for the GPU in the middle of work it had submitted (a readback the emulation `
          + 'needs to go on), which needs JSPI (WebAssembly.Suspending / promising)');
      }
      const n = word >>> 2;
      if (n === 0) return r;
      const waits = Array.from(new Uint32Array(x.memory.buffer, buf, n), (id) => loaded.waitFuture(id));
      if (!(word & 1)) {
        // Complete: its pacing wait.
        await Promise.all(waits);
        return r;
      }
      // Run again once a future it waited for completes (or, with a timeout, when the time is up: it then answers so).
      if (deadline === Infinity) {
        await Promise.race(waits);
      } else {
        let timer;
        const left = deadline - performance.now();
        if (left > 0) await Promise.race([...waits, new Promise((res) => { timer = setTimeout(res, left); })]);
        clearTimeout(timer);
        const rest = deadline - performance.now();
        args[ti] = rest > 0 ? BigInt(Math.ceil(rest * 1e6)) : 0n;
      }
    }
  };
}

/**
 * @param {object} loaded the result of loadTwilight
 * @param {{ deferWaits?: boolean }} [opts] `deferWaits`: wait without JSPI (default: when `loaded.jspi` is false)
 * @returns {{ vk: Record<string, Function>, calls: Record<string, (...args: any[]) => Promise<any>>,
 *   mem: ReturnType<typeof memoryHelpers>, commands: string[], deferred: boolean }}
 */
export function createVulkan(loaded, { deferWaits = !loaded.jspi } = {}) {
  const deferred = !!deferWaits;
  if (deferred && !canDeferWaits(loaded)) {
    throw new Error('Twilight: Vulkan in the browser needs JSPI (WebAssembly.Suspending / WebAssembly.promising), or a module with deferred waits');
  }
  const x = loaded.instance.exports;
  const commands = Object.keys(x).filter((n) => /^vk[A-Z]/.test(n) && typeof x[n] === 'function').sort();
  const vk = {};
  const calls = {};
  // (Where the module writes the futures of a deferred call: one block per module.)
  const buf = deferred ? (loaded.deferBuffer ??= x.twilight_alloc(DEFER_CAP * 4)) : 0;
  for (const name of commands) {
    if (isRecording(name)) {
      const f = x[name];
      vk[name] = (...args) => {
        if (loaded.pending) throw new Error(BUSY);
        return f(...args);
      };
    } else {
      const f = deferred ? deferring(loaded, name, x[name], buf) : loaded.exports[name];
      calls[name] = f;
      vk[name] = (...args) => {
        if (loaded.pending) throw new Error(BUSY);
        loaded.pending = true;
        let p;
        try { p = Promise.resolve(f(...args)); } catch (e) { loaded.pending = false; throw e; }
        return p.finally(() => { loaded.pending = false; });
      };
    }
  }
  return { vk, calls, mem: memoryHelpers(loaded), commands, deferred };
}
