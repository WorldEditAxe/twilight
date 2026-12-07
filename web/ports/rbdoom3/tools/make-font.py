#!/usr/bin/env python3
"""Makes a font in the Doom 3 BFG Edition's format (newfonts/<name>/48.dat and 48.tga, renderer/Font.cpp) from a
TrueType font, for the fonts the BFG Edition ships with and the 2004 data does not have (its default, Arial_Narrow).

    make-font.py <font.ttf> <out base dir> <name> [--condense 0.84]

48.dat (big-endian header, little-endian glyphs, as idFont::LoadFont reads it):
    uint32 magic ('i' 'd' 'f' 42), int16 point size (48), int16 ascender, int16 descender, int16 glyph count,
    glyphInfo_t[count] (width, height: uint8; top, left: int8; xSkip: uint8; a pad byte; s, t: uint16), uint32 chars[count]
48.tga: the glyphs, white with their coverage as alpha (uncompressed 32-bit TGA).
--condense narrows the glyphs (a regular sans made narrow, as Arial Narrow is to Arial).
"""
import argparse, os, struct
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument('ttf')
ap.add_argument('out')
ap.add_argument('name')
ap.add_argument('--condense', type=float, default=0.84)
args = ap.parse_args()

SIZE = 48
font = ImageFont.truetype(args.ttf, SIZE)
ascent, descent = font.getmetrics()
chars = list(range(32, 127)) + list(range(160, 256))

glyphs = []
for c in chars:
    ch = chr(c)
    left, top, right, bottom = font.getbbox(ch, anchor='ls')  # relative to the pen on the baseline
    advance = font.getlength(ch)
    w, h = max(0, right - left), max(0, bottom - top)
    img = Image.new('L', (max(1, w), max(1, h)), 0)
    if w and h:
        ImageDraw.Draw(img).text((-left, -top), ch, font=font, fill=255, anchor='ls')
    cw = max(1, round(w * args.condense)) if w else 0
    if w and h:
        img = img.resize((cw, h), Image.LANCZOS)
    glyphs.append(dict(c=c, img=img if w and h else None, w=cw, h=h if w else 0,
                       top=-top, left=round(left * args.condense), skip=round(advance * args.condense)))

# Pack the glyphs in rows on a 1024-wide page, a pixel of space around each.
W = 1024
x = y = 1
row = 0
for g in glyphs:
    if g['img'] is None:
        g['s'] = g['t'] = 0
        continue
    if x + g['w'] + 1 > W:
        x = 1
        y += row + 2
        row = 0
    g['s'], g['t'] = x, y
    x += g['w'] + 2
    row = max(row, g['h'])
H = 1
while H < y + row + 1:
    H *= 2
page = Image.new('L', (W, H), 0)
for g in glyphs:
    if g['img'] is not None:
        page.paste(g['img'], (g['s'], g['t']))

d = os.path.join(args.out, 'newfonts', args.name)
os.makedirs(d, exist_ok=True)
with open(os.path.join(d, '48.dat'), 'wb') as f:
    magic = 42 | (ord('i') << 24) | (ord('d') << 16) | (ord('f') << 8)
    f.write(struct.pack('>IhhhH', magic, SIZE, ascent, -descent, len(glyphs)))
    for g in glyphs:
        f.write(struct.pack('<BBbbBxHH', g['w'], g['h'], max(-128, min(127, g['top'])), max(-128, min(127, g['left'])),
                            max(0, min(255, g['skip'])), g['s'], g['t']))
    for g in glyphs:
        f.write(struct.pack('<I', g['c']))
rgba = Image.merge('RGBA', (Image.new('L', (W, H), 255),) * 3 + (page,))
rgba.save(os.path.join(d, '48.tga'))
print(f'{d}: {len(glyphs)} glyphs on a {W}x{H} page, ascender {ascent}, descender {-descent}')
