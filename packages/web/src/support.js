// Whether Vulkan can run on a loaded module, and how it waits for the GPU (tiny: the main entry exports it).
import { canDeferWaits } from './platform-web/js/vulkan.mjs';

/**
 * { ok, mode, reason? }: mode 'jspi' when the runtime suspends wasm (WebAssembly.Suspending / promising), 'deferred' when
 * the module can wait without it (calls return early and are run again once the GPU is done; see the README's caveats).
 */
export function vulkanSupport(loaded) {
  if (loaded.jspi) return { ok: true, mode: 'jspi' };
  if (canDeferWaits(loaded)) return { ok: true, mode: 'deferred' };
  return { ok: false, mode: null, reason: 'Vulkan needs JavaScript Promise Integration (JSPI) in this build of Twilight, and this browser does not have it' };
}
