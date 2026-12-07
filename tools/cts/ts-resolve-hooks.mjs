// Loads src/**/*.ts as ESM in plain Node 22.18+ / 26 (type stripping, no build): a `./x.js` import inside a .ts file whose
// file does not exist resolves to `./x.ts`. Transform mode also handles parameter properties in the GLSL type checker.
import { registerHooks } from 'node:module';
import { readFileSync } from 'node:fs';
import ts from 'typescript';

export function installTsHooks() {
  registerHooks({
    load(url, context, next) {
      if (url.startsWith('file:') && url.endsWith('.ts')) {
        const source = ts.transpileModule(readFileSync(new URL(url), 'utf8'), {
          compilerOptions: { target: ts.ScriptTarget.ESNext, module: ts.ModuleKind.ESNext }, fileName: new URL(url).pathname,
        }).outputText;
        return { format: 'module', source, shortCircuit: true };
      }
      return next(url, context);
    },
    resolve(specifier, context, next) {
      try {
        return next(specifier, context);
      } catch (e) {
        if (e?.code === 'ERR_MODULE_NOT_FOUND' && /^\.{1,2}\//.test(specifier) && specifier.endsWith('.js') && context.parentURL?.endsWith('.ts')) {
          return next(`${specifier.slice(0, -3)}.ts`, context);
        }
        throw e;
      }
    },
  });
}
