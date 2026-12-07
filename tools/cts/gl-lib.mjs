// The engine-independent GL tables / helpers WebGL2Adapter uses (enum constants, client pixel-format rules, sampler
// targets). TS mode: the compiled library (dist/, `npm run build`). Rust mode (TWILIGHT_ENGINE=rust): the same modules
// from src/gl/*.ts, loaded by Node's type stripping (ts-resolve-hooks.mjs: `.js` import specifiers resolve to `.ts`), so the Rust path never needs dist/.
const rust = process.env.TWILIGHT_ENGINE === 'rust';
let constants, formats, mappings, translator;
if (rust) {
  (await import('./ts-resolve-hooks.mjs')).installTsHooks();
  const src = new URL('../../src/gl/', import.meta.url);
  [constants, formats, mappings, translator] = await Promise.all([
    import(new URL('constants.ts', src).href), import(new URL('formats/client.ts', src).href), import(new URL('mappings.ts', src).href),
    import(new URL('../glsl/translator.ts', src).href),
  ]);
} else {
  [constants, formats, mappings, translator] = await Promise.all([
    import('../../dist/gl/constants.js'), import('../../dist/gl/formats.js'), import('../../dist/gl/mappings.js'),
    import('../../dist/glsl/translator.js'),
  ]);
}

export const GL = constants;
export const { formatTypeError, clientImageSize, clientPixelSize, isKnownInternalFormat } = formats;
export const { samplerTarget } = mappings;
export const { compileGLSL } = translator;
