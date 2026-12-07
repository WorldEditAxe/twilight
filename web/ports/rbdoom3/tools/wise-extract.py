#!/usr/bin/env python3
"""Extracts the files of the Doom 3 demo's installer (d3demo.exe, a Wise installer) without running it.

    wise-extract.py <d3demo.exe> <out dir>

After the Windows program, a Wise installer's data is a run of raw deflate streams, each followed by the CRC-32 of what
it inflates to. This finds the first one after the program's last section and inflates them in order; the game data is
the stream that is a zip (demo00.pk4, 1.1 GB), written to <out>/demo00.pk4, and the licence agreement the text that
starts with its title, written to <out>/LICENSE.txt. The rest (the installer's own DLLs, scripts and bitmaps) is skipped.
"""
import os, struct, sys, zlib

exe, out = sys.argv[1:]
os.makedirs(out, exist_ok=True)
data = open(exe, 'rb').read()
pe = struct.unpack_from('<I', data, 0x3c)[0]
sections = struct.unpack_from('<H', data, pe + 6)[0]
table = pe + 24 + struct.unpack_from('<H', data, pe + 20)[0]
overlay = max(sum(struct.unpack_from('<II', data, table + 40 * i + 16)) for i in range(sections))

def inflate(at):
    """The stream at `at`: its bytes and where the next one starts (after the CRC), or None."""
    d = zlib.decompressobj(-15)
    parts = []
    p = at
    try:
        while not d.eof and p < len(data):
            parts.append(d.decompress(data[p:p + (1 << 24)]))
            p += 1 << 24
    except zlib.error:
        return None
    if not d.eof:
        return None
    end = min(p, len(data)) - len(d.unused_data)
    body = b''.join(parts)
    if end + 4 > len(data) or struct.unpack_from('<I', data, end)[0] != zlib.crc32(body):
        return None
    return body, end + 4

at = next((o for o in range(overlay, overlay + (1 << 20)) if (r := inflate(o)) and len(r[0]) > 16), None)
if at is None:
    sys.exit(f'{exe}: no Wise data found')
found = 0
while at is not None and at < len(data) - 8:
    r = inflate(at)
    if not r:
        break
    body, at = r
    if body[:4] == b'PK\x03\x04':
        open(os.path.join(out, 'demo00.pk4'), 'wb').write(body)
        found += 1
    elif body.startswith(b'LIMITED USE SOFTWARE LICENSE AGREEMENT'):
        open(os.path.join(out, 'LICENSE.txt'), 'w').write(body.decode('latin-1').replace('\r\n', '\n'))
if not found:
    sys.exit(f'{exe}: no pk4 in it')
print(f'{out}/demo00.pk4: {os.path.getsize(os.path.join(out, "demo00.pk4")) / 1048576:.0f} MiB')
