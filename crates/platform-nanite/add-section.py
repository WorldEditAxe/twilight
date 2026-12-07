#!/usr/bin/env python3
"""add-section.py MODULE NAME FILE: appends FILE as the custom section NAME of the wasm MODULE (replacing one of that name)."""
import sys


def leb(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def read_leb(b, i):
    r = s = 0
    while True:
        x = b[i]
        i += 1
        r |= (x & 0x7F) << s
        s += 7
        if x < 0x80:
            return r, i


mod, name, path = sys.argv[1:4]
data = open(mod, "rb").read()
payload = open(path, "rb").read()
out, i = bytearray(data[:8]), 8
while i < len(data):
    sid = data[i]
    size, j = read_leb(data, i + 1)
    end = j + size
    if sid == 0:
        nl, k = read_leb(data, j)
        if data[k:k + nl].decode() == name:
            i = end
            continue
    out += data[i:end]
    i = end
nm = name.encode()
body = leb(len(nm)) + nm + payload
out += b"\x00" + leb(len(body)) + body
open(mod, "wb").write(out)
