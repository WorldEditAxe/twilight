#!/usr/bin/env python3
"""Writes manifest.json of the build: the wasm (size, SHA-256, the address it is linked at), the data archive, and the
command line the page starts the engine with.

    manifest.py <out dir> <region base> <RBDOOM-3-BFG commit> <map>
"""
import hashlib, json, os, sys

out, base, commit, mapname = sys.argv[1:]
wasm = open(os.path.join(out, 'rbdoom3.wasm'), 'rb').read()
manifest = {
    'engine': {'name': 'RBDOOM-3-BFG', 'commit': commit},
    'wasm': {'file': 'rbdoom3.wasm', 'size': len(wasm), 'sha256': hashlib.sha256(wasm).hexdigest(), 'regionBase': int(base)},
    'data': {'index': 'data.json', 'archive': 'data.bin', 'size': os.path.getsize(os.path.join(out, 'data.bin'))},
    # The intro videos are Bink files the demo does not have; the map starts at once.
    'args': ['+set', 'com_skipIntroVideos', '1', '+map', mapname],
}
json.dump(manifest, open(os.path.join(out, 'manifest.json'), 'w'), indent=1)
print(f'{out}/manifest.json: rbdoom3.wasm {len(wasm) / 1048576:.1f} MiB, data.bin {manifest["data"]["size"] / 1048576:.1f} MiB')
