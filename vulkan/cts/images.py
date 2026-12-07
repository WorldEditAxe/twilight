#!/usr/bin/env python3
"""Extracts the images deqp logged (run with LOG_IMAGES=enable) from a .qpa file: PNG files, and with --grid each image
as a grid of letters (one per distinct colour) so small images can be compared as text.
  images.py <TestResults.qpa> <out dir> [--grid] [--case SUBSTR]"""
import base64, os, re, struct, sys, zlib


def decode(png):
    pos, idat, ihdr = 8, b"", None
    while pos < len(png):
        n, kind = struct.unpack(">I4s", png[pos : pos + 8])
        data = png[pos + 8 : pos + 8 + n]
        if kind == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", data)
        elif kind == b"IDAT":
            idat += data
        pos += 12 + n
    w, h, depth, ctype = ihdr[:4]
    bpp = {2: 3, 6: 4, 0: 1}[ctype]
    raw = zlib.decompress(idat)
    rows, prev, i = [], bytearray(w * bpp), 0
    for _ in range(h):
        f, line = raw[i], bytearray(raw[i + 1 : i + 1 + w * bpp])
        i += 1 + w * bpp
        for x in range(len(line)):
            a = line[x - bpp] if x >= bpp else 0
            b = prev[x]
            c = prev[x - bpp] if x >= bpp else 0
            if f == 1: line[x] = (line[x] + a) & 255
            elif f == 2: line[x] = (line[x] + b) & 255
            elif f == 3: line[x] = (line[x] + (a + b) // 2) & 255
            elif f == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[x] = (line[x] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        rows.append(bytes(line))
        prev = line
    return w, h, bpp, rows


def grid(png):
    w, h, bpp, rows = decode(png)
    legend, out = {}, []
    for r in rows:
        s = ""
        for x in range(w):
            px = tuple(r[x * bpp : x * bpp + bpp])
            if px not in legend:
                legend[px] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"[len(legend) % 62]
            s += legend[px]
        out.append(s)
    return "\n".join(out) + "\n" + "  ".join(f"{v}={k}" for k, v in legend.items())


src = open(sys.argv[1], errors="replace").read()
out = sys.argv[2]
os.makedirs(out, exist_ok=True)
only = sys.argv[sys.argv.index("--case") + 1] if "--case" in sys.argv else ""
case, n = None, 0
for m in re.finditer(r'#beginTestCaseResult (\S+)|<Image Name="([^"]*)"[^>]*?CompressionMode="PNG"[^>]*>(.*?)</Image>', src, re.S):
    if m.group(1):
        case = m.group(1)
        continue
    if only not in (case or ""):
        continue
    n += 1
    png = base64.b64decode(re.sub(r"\s+", "", m.group(3)))
    name = f"{n:02d}-{m.group(2)}"
    open(os.path.join(out, name + ".png"), "wb").write(png)
    if "--grid" in sys.argv:
        print(f"== {(case or '').split('.')[-1]} {m.group(2)}\n{grid(png)}")
    else:
        print(os.path.join(out, name + ".png"))
