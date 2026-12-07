// Types of @worldeditaxe/twilight-web/glslang.
export type GlslStage = 'vertex' | 'fragment' | 'compute';
export interface CompileOptions {
  /** Keep debug information in the SPIR-V (default false). */
  debug?: boolean;
  /** Target SPIR-V version (default '1.0'). */
  spirvVersion?: '1.0' | '1.1' | '1.2' | '1.3' | '1.4' | '1.5';
}
export interface Glslang {
  /** GLSL to SPIR-V words; throws an Error with glslang's log when the source does not compile. */
  compileGLSL(source: string, stage: GlslStage, opts?: CompileOptions): Uint32Array;
}
/** URL of the glslang.wasm in this package. */
export const wasmUrl: URL;
/** Loads glslang once. `wasm`: its URL (pass one when a bundler moves this module) or bytes. */
export function loadGlslang(opts?: { wasm?: string | URL | ArrayBuffer | ArrayBufferView }): Promise<Glslang>;
/** compileGLSL of the loaded glslang (after loadGlslang() resolved). */
export function compileGLSL(source: string, stage: GlslStage, opts?: CompileOptions): Uint32Array;
