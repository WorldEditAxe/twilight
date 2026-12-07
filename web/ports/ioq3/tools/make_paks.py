#!/usr/bin/env python3
"""Makes the demo's OpenArena data: a subset of OpenArena 0.8.8's baseoa, in two pk3s.

    make_paks.py <openarena-0.8.8/baseoa> <out dir> <map> [<map> ...]

The release's pk3s are read in the order the engine loads them (a later file replaces an earlier one of the same name,
as in the game), minus pak2-players-mature.pk3 (the alternative player skins), and what goes out is that merged tree
less what the chosen maps do not need:

- maps/, levelshots/ and scripts/*.arena of the other maps; scripts/arenas.txt keeps only the chosen maps' entries, so
  the menus list what is there;
- the textures (textures/, env/) that only the other maps use: an image is dropped when a map that is not shipped
  refers to it (through the shaders of its BSP, by the scripts/*.shader that define them or else by the shader name
  itself, and the sky boxes of skyparms) and neither a shipped map nor any shader that no map uses refers to it;
  images nothing refers to (used by the game code or models) are kept;
- demos/ and video/ (the attract-mode demos and the intro video).

Out: pak0.pk3 (everything but the maps) and pak1-maps.pk3 (the maps, their level shots and arena scripts). Images,
sounds and music already compressed (.jpg, .png, .ogg) are stored, the rest deflated.
"""
import io
import os
import re
import struct
import sys
import zipfile

ORDER = ['pak0', 'pak1-maps', 'pak2-players', 'pak4-textures', 'pak5-TA', 'pak6-misc', 'pak6-patch085', 'pak6-patch088']
STORED = ('.jpg', '.jpeg', '.png', '.ogg', '.opus', '.roq')

src, out, maps = sys.argv[1], sys.argv[2], [m.lower() for m in sys.argv[3:]]
if not maps:
    sys.exit(__doc__)

# -- the merged tree: lower-case name -> (pk3, name in it) -------------------------------------------------------------
zips = {p: zipfile.ZipFile(os.path.join(src, p + '.pk3')) for p in ORDER}
merged = {}
for p in ORDER:
    for info in zips[p].infolist():
        if not info.is_dir():
            merged[info.filename.lower()] = (p, info.filename)


def read(name):
    p, real = merged[name]
    return zips[p].read(real)


def stem(name):
    return os.path.splitext(name)[0]


all_maps = sorted(stem(n)[5:] for n in merged if n.startswith('maps/') and n.endswith('.bsp') and n.count('/') == 1)
missing = [m for m in maps if m not in all_maps]
if missing:
    sys.exit('not in OpenArena 0.8.8: ' + ', '.join(missing))

# -- shaders: name -> images ------------------------------------------------------------------------------------------
TOKEN = re.compile(r'"[^"]*"|\S+')


def tokens(text):
    text = re.sub(r'//[^\n]*', '', re.sub(r'/\*.*?\*/', '', text, flags=re.S))
    for line in text.split('\n'):
        toks = [t.strip('"') for t in TOKEN.findall(line)]
        if toks:
            yield toks


shaders = {}
for name in sorted(merged):
    if not (name.startswith('scripts/') and name.endswith('.shader')):
        continue
    depth, current = 0, None
    for toks in tokens(read(name).decode('latin-1')):
        for t in toks:
            if t == '{':
                depth += 1
            elif t == '}':
                depth -= 1
        head = toks[0].lower()
        if depth == 0 and head not in ('{', '}'):
            current = head
            shaders[current] = set()
            continue
        if current is None:
            continue
        refs = shaders[current]
        if head in ('map', 'clampmap') and len(toks) > 1 and not toks[1].startswith('$'):
            refs.add(stem(toks[1].lower()))
        elif head == 'animmap':
            refs.update(stem(t.lower()) for t in toks[2:] if t not in ('{', '}'))
        elif head == 'skyparms':
            for box in toks[1:3]:
                if box != '-':
                    refs.update(f'{box.lower()}_{side}' for side in ('rt', 'lf', 'bk', 'ft', 'up', 'dn'))
        elif head in ('qer_editorimage', 'q3map_lightimage'):
            pass


def images(shader):
    shader = stem(shader.lower()) if shader.lower().endswith(('.tga', '.jpg')) else shader.lower()
    return shaders.get(shader, {shader})


def bsp_shaders(name):
    data = read(name)
    if data[:4] != b'IBSP':
        sys.exit(f'{name}: not a Quake 3 BSP')
    names = set()
    for lump in (1, 12):  # shaders, fogs: 64-byte name and two ints each
        ofs, length = struct.unpack_from('<ii', data, 8 + lump * 8)
        for i in range(ofs, ofs + length, 72):
            names.add(data[i:i + 64].split(b'\0')[0].decode('latin-1').lower())
    return names


used_by_map = {m: bsp_shaders(f'maps/{m}.bsp') for m in all_maps}
map_shaders = set().union(*used_by_map.values())
keep_images, drop_images = set(), set()
for m, names in used_by_map.items():
    target = keep_images if m in maps else drop_images
    for s in names:
        target.update(images(s))
for s, refs in shaders.items():
    if s not in map_shaders:
        keep_images.update(refs)
drop_images -= keep_images

# -- what goes out ------------------------------------------------------------------------------------------------------
def map_of(name):
    """The map a file belongs to (maps/, levelshots/, scripts/<map>.arena), or None."""
    if name.startswith(('maps/', 'levelshots/')):
        return stem(name.split('/')[1])
    if name.startswith('scripts/') and name.endswith('.arena'):
        return stem(name[8:])
    return None


def arenas(text):
    """scripts/arenas.txt with only the chosen maps' entries."""
    kept = []
    for entry in re.findall(r'\{[^{}]*\}', text):
        m = re.search(r'\bmap\s+"([^"]+)"', entry, re.I)
        if m and m.group(1).lower() in maps:
            kept.append(entry)
    return '\n'.join(kept) + '\n'


paks = {'pak0.pk3': [], 'pak1-maps.pk3': []}
dropped = 0
for name in sorted(merged):
    top = name.split('/')[0]
    if top in ('demos', 'video'):
        dropped += 1
        continue
    owner = map_of(name)
    if owner is not None and owner in all_maps and owner not in maps:
        dropped += 1
        continue
    if top in ('textures', 'env') and stem(name) in drop_images:
        dropped += 1
        continue
    if owner is not None or name == 'scripts/arenas.txt':
        paks['pak1-maps.pk3'].append(name)
    else:
        paks['pak0.pk3'].append(name)

os.makedirs(out, exist_ok=True)
for pak, names in paks.items():
    path = os.path.join(out, pak)
    with zipfile.ZipFile(path, 'w') as z:
        for name in names:
            data = read(name)
            if name == 'scripts/arenas.txt':
                data = arenas(data.decode('latin-1')).encode('latin-1')
            info = zipfile.ZipInfo(merged[name][1], date_time=(2011, 12, 25, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED if name.endswith(STORED) else zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, data, compresslevel=9)
    print(f'{pak}: {len(names)} files, {os.path.getsize(path) / 1048576:.1f} MiB')
print(f'maps: {", ".join(maps)}; {dropped} files of other maps, demos and video left out')
