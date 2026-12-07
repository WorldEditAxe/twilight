"""Frame time statistics and the picture checks."""
import json
import math
import os
import struct


def read_frames(path):
    with open(path, "rb") as f:
        data = f.read()
    n = len(data) // 8
    return list(struct.unpack("<%dQ" % n, data[: n * 8]))


def percentile(sorted_vals, p):
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * p
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def frame_stats(stamps, warmup):
    """The measured frame times (ms) from the stamps after the warm-up frames, or None when there are no intervals."""
    s = stamps[warmup:]
    if len(s) < 2:
        return None
    ft = [(s[i] - s[i - 1]) / 1e6 for i in range(1, len(s))]
    srt = sorted(ft)
    total_ms = sum(ft)
    n = len(ft)
    worst1 = srt[int(n * 0.99):] or srt[-1:]
    return {
        "frames": n,
        "fps_avg": round(1000.0 * n / total_ms, 3),
        "ft_ms": {
            "min": round(srt[0], 4),
            "p50": round(percentile(srt, 0.5), 4),
            "p95": round(percentile(srt, 0.95), 4),
            "p99": round(percentile(srt, 0.99), 4),
            "max": round(srt[-1], 4),
            "mean": round(total_ms / n, 4),
        },
        "fps_1pct_low": round(1000.0 / (sum(worst1) / len(worst1)), 3),
        "measured_s": round(total_ms / 1000.0, 3),
    }


def read_probe_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


# The mean absolute difference of horizontally adjacent gray levels above which a picture is noise: real scenes (foliage and
# grids included) measured 4 to 9, the garbage a lost device reads back 39 to 49.
NOISE_ROUGHNESS = 25.0


def picture(ppm_path, png_path):
    """Converts the probe's PPM to a PNG; returns {"w", "h", "colours", "palette", "stddev", "blank", "path"} or None.
    (Pillow when it is installed; the build server has none, so the same checks exist in plain Python.)"""
    try:
        from PIL import Image, ImageChops, ImageStat
    except ImportError:
        return _picture_plain(ppm_path, png_path)
    try:
        img = Image.open(ppm_path).convert("RGB")
    except OSError:
        return None
    img.save(png_path)
    small = img.resize((160, 90))
    colours = len(small.quantize(colors=256, method=Image.Quantize.MEDIANCUT).getcolors(256) or [])
    gray = small.convert("L")
    sd = ImageStat.Stat(gray).stddev[0]
    distinct = len(img.resize((320, 180)).getcolors(1 << 20) or [])
    full = img.convert("L")
    rough = ImageStat.Stat(ImageChops.difference(full.crop((0, 0, full.width - 1, full.height)), full.crop((1, 0, full.width, full.height)))).mean[0]
    return {
        "w": img.width,
        "h": img.height,
        "colours": distinct,
        "palette": colours,
        "stddev": round(sd, 2),
        "roughness": round(rough, 2),
        "blank": distinct <= 8 or sd < 2.0,
        "noise": rough > NOISE_ROUGHNESS,
        "path": os.path.basename(png_path),
    }


def _read_ppm(path):
    """(width, height, RGB bytes) of a binary PPM (P6, maxval 255), or None."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return None
    fields, pos = [], 0
    while len(fields) < 4 and pos < len(data):
        while pos < len(data) and data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            while pos < len(data) and data[pos:pos + 1] != b"\n":
                pos += 1
            continue
        start = pos
        while pos < len(data) and not data[pos:pos + 1].isspace():
            pos += 1
        fields.append(data[start:pos])
    if len(fields) < 4 or fields[0] != b"P6" or fields[3] != b"255":
        return None
    w, h = int(fields[1]), int(fields[2])
    pix = data[pos + 1:pos + 1 + w * h * 3]
    return (w, h, pix) if len(pix) == w * h * 3 else None


def _write_png(path, w, h, rgb):
    import zlib

    def chunk(kind, body):
        c = struct.pack(">I", len(body)) + kind + body
        return c + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)

    stride = w * 3
    raw = b"".join(b"\0" + rgb[y * stride:(y + 1) * stride] for y in range(h))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _picture_plain(ppm_path, png_path):
    img = _read_ppm(ppm_path)
    if img is None:
        return None
    w, h, pix = img
    _write_png(png_path, w, h, pix)
    # (A 320x180 grid of the picture: its distinct colours and the spread of its gray levels.)
    grid = set()
    gray = []
    for gy in range(180):
        row = min(h - 1, gy * h // 180) * w
        for gx in range(320):
            i = (row + min(w - 1, gx * w // 320)) * 3
            r, g, b = pix[i], pix[i + 1], pix[i + 2]
            grid.add((r, g, b))
            gray.append((299 * r + 587 * g + 114 * b) / 1000.0)
    mean = sum(gray) / len(gray)
    sd = math.sqrt(sum((v - mean) ** 2 for v in gray) / len(gray))
    distinct = len(grid)
    # (Every fourth row at full resolution: the difference of neighbouring pixels, which a sampled grid would miss.)
    total = count = 0
    for y in range(0, h, 4):
        row = pix[y * w * 3:(y + 1) * w * 3]
        lum = [(row[i] + row[i + 1] + row[i + 2]) // 3 for i in range(0, len(row), 3)]
        total += sum(abs(a - b) for a, b in zip(lum, lum[1:]))
        count += max(0, len(lum) - 1)
    rough = total / count if count else 0.0
    return {
        "w": w,
        "h": h,
        "colours": distinct,
        "palette": None,
        "stddev": round(sd, 2),
        "roughness": round(rough, 2),
        "blank": distinct <= 8 or sd < 2.0,
        "noise": rough > NOISE_ROUGHNESS,
        "path": os.path.basename(png_path),
    }


def picture_diff(png_a, png_b):
    """Mean absolute difference (0..255) of two pictures after a blur at 64x36; None when one cannot be read."""
    try:
        from PIL import Image, ImageChops, ImageFilter, ImageStat
        a = Image.open(png_a).convert("L").resize((64, 36)).filter(ImageFilter.GaussianBlur(1.5))
        b = Image.open(png_b).convert("L").resize((64, 36)).filter(ImageFilter.GaussianBlur(1.5))
        return round(ImageStat.Stat(ImageChops.difference(a, b)).mean[0], 2)
    except Exception:
        return None
