#!/usr/bin/env python3
"""Packs a .gltf with external buffers and images into one .glb, for a single download.

Opaque PNG textures are re-encoded as JPEG (quality --quality) to cut the download; images with transparency stay PNG.
Textures larger than --max are scaled down. Needs Pillow.

    pack-glb.py in.gltf out.glb [--quality 90] [--max 2048]
"""
import argparse
import io
import json
import os
import struct

from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('src')
ap.add_argument('dst')
ap.add_argument('--quality', type=int, default=90)
ap.add_argument('--max', type=int, default=2048)
args = ap.parse_args()

root = os.path.dirname(os.path.abspath(args.src))
gltf = json.load(open(args.src))
blob = bytearray()


def append(data):
    while len(blob) % 8:
        blob.append(0)
    offset = len(blob)
    blob.extend(data)
    return offset


# Buffers: concatenated, bufferViews rebased.
bases = []
for buf in gltf.get('buffers', []):
    data = open(os.path.join(root, buf['uri']), 'rb').read()
    bases.append(append(data))
for view in gltf.get('bufferViews', []):
    view['byteOffset'] = view.get('byteOffset', 0) + bases[view['buffer']]
    view['buffer'] = 0

# Images: into bufferViews, re-encoded when that saves bytes.
for image in gltf.get('images', []):
    if 'uri' not in image:
        continue
    path = os.path.join(root, image.pop('uri'))
    raw = open(path, 'rb').read()
    im = Image.open(io.BytesIO(raw))
    data, mime = raw, 'image/png' if path.lower().endswith('.png') else 'image/jpeg'
    scale = max(im.size) > args.max
    if scale:
        im.thumbnail((args.max, args.max), Image.LANCZOS)
    has_alpha = im.mode in ('RGBA', 'LA') and im.getchannel('A').getextrema()[0] < 255
    if not has_alpha and (mime == 'image/png' or scale):
        out = io.BytesIO()
        im.convert('RGB').save(out, 'JPEG', quality=args.quality, optimize=True)
        data, mime = out.getvalue(), 'image/jpeg'
    elif scale:
        out = io.BytesIO()
        im.save(out, 'PNG', optimize=True)
        data = out.getvalue()
    gltf['bufferViews'].append({'buffer': 0, 'byteOffset': append(data), 'byteLength': len(data)})
    image['bufferView'] = len(gltf['bufferViews']) - 1
    image['mimeType'] = mime

while len(blob) % 4:
    blob.append(0)
gltf['buffers'] = [{'byteLength': len(blob)}]
text = json.dumps(gltf, separators=(',', ':')).encode()
text += b' ' * (-len(text) % 4)
with open(args.dst, 'wb') as f:
    f.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(text) + 8 + len(blob)))
    f.write(struct.pack('<II', len(text), 0x4E4F534A) + text)
    f.write(struct.pack('<II', len(blob), 0x004E4942) + blob)
print(f'{args.dst}: {12 + 16 + len(text) + len(blob)} bytes')
