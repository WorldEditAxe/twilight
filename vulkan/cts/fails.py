#!/usr/bin/env python3
"""Failing cases of a sweep's results.csv grouped by the first DEPTH components of the case name (after dEQP-VK).
  fails.py <results.csv> <depth> [how many groups]"""
import collections, sys

rows = [l.strip().rsplit(",", 1) for l in open(sys.argv[1])]
depth = int(sys.argv[2])
c = collections.defaultdict(collections.Counter)
for n, s in rows:
    c[".".join(n.split(".")[1:depth])][s] += 1
bad_of = lambda v: v["Fail"] + v["Crash"] + v["Timeout"]
for k, v in sorted(c.items(), key=lambda kv: -bad_of(kv[1]))[: int(sys.argv[3]) if len(sys.argv) > 3 else 40]:
    if bad_of(v):
        print(f"{k:55s} fail={v['Fail']:5d} crash={v['Crash'] + v['Timeout']:3d} pass={v['Pass']:5d} ns={v['NotSupported']:5d}")
