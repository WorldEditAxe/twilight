import type { Loaded } from './index.js';
export interface VulkanSupport {
  ok: boolean;
  /** 'jspi': waits suspend wasm; 'deferred': waits return early and the call is run again (no JSPI needed). */
  mode: 'jspi' | 'deferred' | null;
  reason?: string;
}
/** Whether Vulkan can run on a loaded module, and how it waits for the GPU. */
export function vulkanSupport(loaded: Loaded): VulkanSupport;
