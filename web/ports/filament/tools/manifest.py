#!/usr/bin/env python3
"""Writes <out>/manifest.json: what filament.ts loads (files, sizes, credits) and where filament.wasm was linked.

    manifest.py <out dir> <assets.json> <filament commit> <filament version> <reserve bytes>
"""
import json
import os
import sys

out, assets_json, commit, version, reserve = sys.argv[1:6]
assets = json.load(open(assets_json))


def size(rel):
    return os.path.getsize(os.path.join(out, rel))


def wasm_globals(path):
    """The exported i32 globals of a wasm module (wasm-ld writes `i32.const N` initializers)."""
    b = open(path, 'rb').read()
    i = 8

    def leb():
        nonlocal i
        v = s = 0
        while True:
            c = b[i]; i += 1; v |= (c & 0x7f) << s; s += 7
            if not c & 0x80:
                return v

    def sleb():
        nonlocal i
        v = s = 0
        while True:
            c = b[i]; i += 1; v |= (c & 0x7f) << s; s += 7
            if not c & 0x80:
                return v - (1 << s) if c & 0x40 else v

    imported, values, exports = 0, [], {}
    while i < len(b):
        sid = b[i]; i += 1
        n = leb(); end = i + n
        if sid == 2:
            for _ in range(leb()):
                for _ in range(2):
                    k = leb(); i += k
                kind = b[i]; i += 1
                if kind == 0: leb()
                elif kind == 1: i += 1; f = b[i]; i += 1; leb(); (leb() if f & 1 else None)
                elif kind == 2: f = b[i]; i += 1; leb(); (leb() if f & 1 else None)
                elif kind == 3: i += 2; imported += 1
        elif sid == 6:
            for _ in range(leb()):
                i += 2
                if b[i] == 0x41:
                    i += 1; values.append(sleb()); i += 1
                else:
                    values.append(None)
                    while b[i] != 0x0b: i += 1
                    i += 1
        elif sid == 7:
            for _ in range(leb()):
                k = leb(); name = b[i:i + k].decode(); i += k
                kind = b[i]; i += 1
                exports[name] = (kind, leb())
        i = end
    return {n: values[idx - imported] for n, (kind, idx) in exports.items() if kind == 3}


g = wasm_globals(os.path.join(out, 'filament.wasm'))
manifest = {
    'filament': {'commit': commit, 'version': version},
    'wasm': {'file': 'filament.wasm', 'bytes': size('filament.wasm'), 'globalBase': int(os.environ['GLOBAL_BASE']),
             'heapBase': g['__heap_base'], 'reserve': int(reserve)},
    'uberz': {'file': 'default.uberz', 'bytes': size('default.uberz')},
    'ground': {'file': 'ground.filamat', 'bytes': size('ground.filamat')},
    'models': [],
    'ibls': [],
}
for m in assets['models']:
    f = f"models/{m['id']}.glb"
    manifest['models'].append({k: m[k] for k in ('id', 'name', 'credit', 'license', 'url')} | {'file': f, 'bytes': size(f)})
for e in assets['ibls']:
    ibl, sky = f"ibl/{e['id']}_ibl.ktx", f"ibl/{e['id']}_skybox.ktx"
    manifest['ibls'].append({k: e[k] for k in ('id', 'name', 'credit', 'license', 'url', 'intensity')}
                            | {'ibl': ibl, 'skybox': sky, 'bytes': size(ibl) + size(sky)})
json.dump(manifest, open(os.path.join(out, 'manifest.json'), 'w'), indent=1)
total = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs)
print(f'manifest.json: {len(manifest["models"])} models, {len(manifest["ibls"])} environments, {total / 1048576:.1f} MB in all')
