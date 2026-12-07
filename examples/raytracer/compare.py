#!/usr/bin/python3 -I
"""Checks and compares the PNGs of the raytracer (any 8-bit RGB / RGBA PNG; standard library only).

  compare.py --check image.png          the Cornell box is in it: size, red left wall, green right wall, the light, a
                                        lit floor, a bright and a dark region, not a flat image
  compare.py a.png b.png [--min-psnr N] the two renders agree: RMSE, PSNR, the share of pixels that differ visibly
"""
import math
import struct
import sys
import zlib


def read_png(path):
    data = open(path, "rb").read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise SystemExit(f"{path}: not a PNG")
    pos, idat, width = 8, [], None
    while pos < len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        pos += 12 + n
        if kind == b"IHDR":
            width, height, depth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", body)
            if depth != 8 or ctype not in (2, 6) or interlace:
                raise SystemExit(f"{path}: only 8-bit RGB / RGBA, not interlaced")
            bpp = 3 if ctype == 2 else 4
        elif kind == b"IDAT":
            idat.append(body)
    raw = zlib.decompress(b"".join(idat))
    stride = width * bpp
    rows, prev = [], bytearray(stride)
    for y in range(height):
        f = raw[y * (stride + 1)]
        line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride):
            a = line[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            if f == 1:
                line[i] = (line[i] + a) & 255
            elif f == 2:
                line[i] = (line[i] + b) & 255
            elif f == 3:
                line[i] = (line[i] + ((a + b) >> 1)) & 255
            elif f == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        rows.append(line)
        prev = line
    return width, height, bpp, rows


def region_mean(img, x0, x1, y0, y1):
    w, h, bpp, rows = img
    xs, xe, ys, ye = int(x0 * w), max(int(x1 * w), int(x0 * w) + 1), int(y0 * h), max(int(y1 * h), int(y0 * h) + 1)
    s, n = [0.0, 0.0, 0.0], 0
    for y in range(ys, ye):
        for x in range(xs, xe):
            for c in range(3):
                s[c] += rows[y][x * bpp + c]
            n += 1
    return [v / n for v in s]


def check(path):
    img = read_png(path)
    w, h, bpp, rows = img
    failures = []

    def expect(ok, what, detail=""):
        print(("ok   " if ok else "FAIL ") + what + (f"  {detail}" if detail else ""))
        if not ok:
            failures.append(what)

    left = region_mean(img, 0.02, 0.10, 0.30, 0.70)
    right = region_mean(img, 0.90, 0.98, 0.30, 0.70)
    light = region_mean(img, 0.46, 0.54, 0.10, 0.13)
    ceiling = region_mean(img, 0.20, 0.30, 0.02, 0.06)
    floor = region_mean(img, 0.35, 0.65, 0.93, 0.99)
    allpix = region_mean(img, 0.0, 1.0, 0.0, 1.0)
    expect(w >= 64 and h >= 64, "image size", f"{w}x{h}")
    expect(left[0] > 1.8 * left[1] and left[0] > 1.8 * left[2], "left wall is red", "rgb=%.0f,%.0f,%.0f" % tuple(left))
    expect(right[1] > 1.2 * right[0] and right[1] > 1.2 * right[2], "right wall is green", "rgb=%.0f,%.0f,%.0f" % tuple(right))
    expect(min(light) > 215, "the area light is white", "rgb=%.0f,%.0f,%.0f" % tuple(light))
    expect(max(ceiling) > 40 and max(ceiling) < min(light), "the ceiling is lit, less than the light",
           "rgb=%.0f,%.0f,%.0f" % tuple(ceiling))
    expect(max(floor) > 25, "the floor is lit", "rgb=%.0f,%.0f,%.0f" % tuple(floor))
    expect(40 < sum(allpix) / 3 < 200, "mean brightness is plausible", "mean=%.1f" % (sum(allpix) / 3))
    # the checkered floor: squares of two brightnesses along a row of the floor
    row = rows[int(0.95 * h)]
    lum = [sum(row[x * bpp:x * bpp + 3]) / 3 for x in range(int(0.3 * w), int(0.7 * w))]
    expect(max(lum) > 1.6 * (min(lum) + 1), "the floor is checkered", "min=%.0f max=%.0f" % (min(lum), max(lum)))
    return not failures


def compare(a, b, min_psnr):
    ia, ib = read_png(a), read_png(b)
    if ia[:2] != ib[:2]:
        raise SystemExit(f"size differs: {ia[0]}x{ia[1]} vs {ib[0]}x{ib[1]}")
    w, h, ba, ra = ia
    bb, rb = ib[2], ib[3]
    se, n, big, mx = 0, 0, 0, 0
    for y in range(h):
        for x in range(w):
            d = [ra[y][x * ba + c] - rb[y][x * bb + c] for c in range(3)]
            se += sum(v * v for v in d)
            m = max(abs(v) for v in d)
            mx = max(mx, m)
            big += m > 48
            n += 3
    rmse = math.sqrt(se / n)
    psnr = 99.0 if rmse == 0 else 20 * math.log10(255 / rmse)
    print(f"RMSE {rmse:.2f}  PSNR {psnr:.2f} dB  max diff {mx}  pixels off by > 48: {100.0 * big / (w * h):.2f}%")
    return psnr >= min_psnr


def main(argv):
    if len(argv) == 3 and argv[1] == "--check":
        return 0 if check(argv[2]) else 1
    min_psnr = 0.0
    if "--min-psnr" in argv:
        i = argv.index("--min-psnr")
        min_psnr = float(argv[i + 1])
        del argv[i:i + 2]
    if len(argv) == 3:
        ok = compare(argv[1], argv[2], min_psnr)
        if not ok:
            print(f"FAIL: PSNR below {min_psnr} dB")
        return 0 if ok else 1
    print(__doc__)
    return 2


sys.exit(main(sys.argv))
