// Emscripten --pre-js (build.sh): instantiates the program with Twilight's exports as its imports.
//
// The page (main.mjs) passes, in the module's options:
//   wasmMemory   Twilight's memory (the program is linked with -sIMPORTED_MEMORY into a block Twilight reserved)
//   twilight     { exports: Twilight's raw WebAssembly exports, module: the compiled app.wasm, page: the page's imports }
//
// Each gl* import (and twilight_alloc / twilight_free, the heap of malloc.c) is Twilight's export of that name itself:
// the program calls into Twilight wasm-to-wasm, with pointers into the same memory. Emscripten's GL library is not
// linked (-sAUTO_JS_LIBRARIES=0); a gl* import Twilight does not export is an error here, not a stub.
Module['instantiateWasm'] = (info, receiveInstance) => {
  const tw = Module['twilight'];
  const x = tw.exports;
  // Emscripten's runtime functions read the memory through views made when it started (HEAPU8 ...). Twilight grows the
  // memory itself, which detaches them: renew them before each runtime call that may read the memory.
  const fresh = (f) => function (...args) {
    if (HEAPU8.buffer !== wasmMemory.buffer) updateMemoryViews();
    return f.apply(this, args);
  };
  const runtime = info['env'];
  const env = {};
  for (const [name, value] of Object.entries(runtime)) env[name] = typeof value === 'function' ? fresh(value) : value;
  const missing = [];
  for (const imp of WebAssembly.Module.imports(tw.module)) {
    if (imp.kind !== 'function') continue;
    if (/^gl[A-Z]/.test(imp.name) || imp.name === 'twilight_alloc' || imp.name === 'twilight_free') {
      if (typeof x[imp.name] === 'function') env[imp.name] = x[imp.name];
      else missing.push(imp.name);
    } else if (imp.name in tw.page) env[imp.name] = tw.page[imp.name];
    else if (!(imp.name in env)) missing.push(`${imp.module}.${imp.name}`);
  }
  if (missing.length) {
    abort(`app.wasm imports what neither Twilight nor the page has: ${missing.join(' ')}`);
    return {};
  }
  const imports = { ...info, env, wasi_snapshot_preview1: env };
  WebAssembly.instantiate(tw.module, imports).then((instance) => receiveInstance(instance, tw.module), (e) => abort(e));
  return {};
};
