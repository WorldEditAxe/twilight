#!/usr/bin/env python3
"""Packs the game data the page mounts at /doom3/base into one archive: data.bin (each file's bytes, gzipped when that
saves at least a tenth) and data.json (its index: path, size, offset and stored size of every file, gzipped or not).

    make-data.py --out <dir> [--order <paths.txt>] <source>...

Sources, in priority order (a path given by an earlier source wins):
    <dir>                 a folder of loose files (RBDOOM-3-BFG's base/, the compiled shaders as renderprogs2/...)
    <file>.pk4            a Doom 3 pk4 (a zip), e.g. the demo's demo00.pk4
    <prefix>=<dir>        a folder mounted at <prefix>/ (renderprogs2/spirv=<ShaderMake output>)

--order: paths in the order the engine first read them (a trace of a run, one per line); those files come first in the
archive, in that order, so the page can fetch the beginning of the archive for a map's load and leave the rest to be
fetched when (if ever) a file of it is opened. Paths are matched without regard to case, as the page's file system does.
"""
import argparse, json, os, re, sys, zipfile, zlib

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--order')
ap.add_argument('--exclude', action='append', default=[], help='path prefixes left out')
ap.add_argument('sources', nargs='+')
args = ap.parse_args()

files = {}  # lower-case path -> (path, reader)
shadowed = {}  # lower-case path -> the readers of the same path in later sources, in order

def add(path, reader):
    path = path.replace('\\', '/').lstrip('/')
    key = path.lower()
    if any(key.startswith(e.lower()) for e in args.exclude):
        return
    if key not in files:
        files[key] = (path, reader)
    else:
        shadowed.setdefault(key, []).append(reader)

for src in args.sources:
    prefix = ''
    if '=' in src:
        prefix, src = src.split('=', 1)
        prefix = prefix.strip('/') + '/'
    if os.path.isdir(src):
        for root, _, names in os.walk(src):
            for n in names:
                full = os.path.join(root, n)
                rel = os.path.relpath(full, src)
                add(prefix + rel, (lambda f: lambda: open(f, 'rb').read())(full))
    elif src.lower().endswith('.pk4') or src.lower().endswith('.zip'):
        z = zipfile.ZipFile(src)
        for info in z.infolist():
            if info.is_dir():
                continue
            add(prefix + info.filename, (lambda z, i: lambda: z.read(i))(z, info))
    else:
        sys.exit(f'{src}: not a folder or a pk4')

order = []
if args.order:
    seen = set()
    for line in open(args.order):
        k = line.strip().lstrip('/').lower()
        if k.startswith('doom3/base/'):
            k = k[len('doom3/base/'):]
        if k in files and k not in seen:
            seen.add(k)
            order.append(k)
first = len(order)
order += sorted(k for k in files if k not in set(order))

# -- materials -------------------------------------------------------------------------------------------------------
# RBDOOM's base/ has the BFG Edition's material files, under the same names as the 2004 ones (materials/characters.mtr
# and others). Most of their materials are the 2004 ones, but some name the BFG Edition's reworked textures, which the
# 2004 data does not have: the characters' skins (models/characters/male_npc/marine/marine_new.tga where the 2004 file
# has marine.tga, and the eyes, teeth and heads). An image the engine cannot load is a blank one, which for a diffuse
# map (stored as YCoCg) decodes to pure blue: blue men. So a material file both sources have is merged material by
# material: RBDOOM's version of each material, unless it names images that no source has and the later source's version
# of the same material names fewer of them.
IMAGE_EXTS = ('.tga', '.png', '.jpg')
TOKEN = re.compile(r'"[^"]*"|//[^\n]*|/\*.*?\*/|[{}]|[^\s{}"]+', re.S)
PATHLIKE = re.compile(r'[A-Za-z0-9_]+(?:/[A-Za-z0-9_.\-]+)+')

def image_available(ref):
    """Whether some source provides the image `ref` (a path with or without its extension) as a file the engine loads."""
    base = ref.lower()
    root, ext = os.path.splitext(base)
    if ext in IMAGE_EXTS + ('.dds',):
        base = root
    return any(base + e in files for e in IMAGE_EXTS) or f'dds/{base}.dds' in files

def decls(text):
    """The top-level declarations of a decl file: lower-case name -> (start, end) of its braced body in `text`."""
    out, depth, last, start = {}, 0, None, 0
    for m in TOKEN.finditer(text):
        tok = m.group(0)
        if tok.startswith(('//', '/*')):
            continue
        if tok == '{':
            if depth == 0:
                start = m.start()
            depth += 1
        elif tok == '}':
            depth -= 1
            if depth == 0 and last is not None:
                out.setdefault(last.lower(), (start, m.end()))
            depth = max(depth, 0)
        elif depth == 0:
            last = tok.strip('"')
    return out

def missing_images(body):
    """The paths in a material's body (comments left out) that name no image a source has."""
    code = ' '.join(t for t in TOKEN.findall(body) if not t.startswith(('//', '/*')))
    return {r for r in PATHLIKE.findall(code.replace('(', ' ').replace(')', ' ').replace(',', ' ')) if not image_available(r)}

def merge_materials(path, data, others):
    text = data.decode('latin-1')
    own = decls(text)
    replaced = []
    for other in others:
        alt = other().decode('latin-1')
        for name, (a0, a1) in decls(alt).items():
            if name not in own:
                continue
            s0, s1 = own[name]
            mine, theirs = missing_images(text[s0:s1]), missing_images(alt[a0:a1])
            if mine and len(theirs) < len(mine):
                replaced.append((name, s0, s1, alt[a0:a1]))
    # Replace from the end of the file so the earlier offsets stay valid.
    for name, s0, s1, body in sorted(replaced, key=lambda r: -r[1]):
        text = text[:s0] + body + text[s1:]
    if replaced:
        print(f'{path}: the 2004 definition of {len(replaced)} material(s): {", ".join(sorted(r[0] for r in replaced))}')
    return text.encode('latin-1')

def convert(path, data):
    """Conversions from Doom 3 (2004) to what the BFG engine reads."""
    key = path.lower()
    if key.startswith('materials/') and key.endswith('.mtr') and key in shadowed:
        data = merge_materials(path, data, shadowed[key])
    # The BFG edition reads its language files as UTF-8 (with a byte order mark) or plain ASCII; Doom 3's are Latin-1.
    if path.lower().endswith('.lang') and not data.startswith(b'\xef\xbb\xbf'):
        try:
            data.decode('ascii')
        except UnicodeDecodeError:
            data = b'\xef\xbb\xbf' + data.decode('latin-1').encode('utf-8')
    return data

os.makedirs(args.out, exist_ok=True)
index = []
offset = 0
raw_total = 0
with open(os.path.join(args.out, 'data.bin'), 'wb') as out:
    for i, k in enumerate(order):
        path, reader = files[k]
        data = convert(path, reader())
        raw_total += len(data)
        packed = zlib.compress(data, 6)  # zlib stream: the page inflates it with DecompressionStream('deflate')
        gz = len(packed) < len(data) * 0.9
        blob = packed if gz else data
        out.write(blob)
        index.append([path, len(data), offset, len(blob), 1 if gz else 0])
        offset += len(blob)
json.dump({'format': 1, 'boot': first, 'bootBytes': index[first - 1][2] + index[first - 1][3] if first else 0,
           'files': index}, open(os.path.join(args.out, 'data.json'), 'w'), separators=(',', ':'))
print(f'{len(index)} files, {raw_total / 1048576:.1f} MiB -> data.bin {offset / 1048576:.1f} MiB'
      f' ({first} files in the boot order, {(index[first - 1][2] + index[first - 1][3]) / 1048576 if first else 0:.1f} MiB)')
