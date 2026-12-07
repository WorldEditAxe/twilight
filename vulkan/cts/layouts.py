#!/usr/bin/env python3
"""Pass/fail counts of a .qpa file by the last path component  (layouts, variants).  layouts.py <qpa> [depth from end]"""
import collections, re, sys
res, cur = {}, None
for line in open(sys.argv[1], errors="replace"):
    if line.startswith("#beginTestCaseResult "):
        cur = line.split()[1]
    elif cur:
        m = re.search(r'<Result StatusCode="(\w+)"', line)
        if m:
            res[cur] = m.group(1)
            cur = None
k = int(sys.argv[2]) if len(sys.argv) > 2 else 1
c = collections.defaultdict(collections.Counter)
for n, s in res.items():
    c[".".join(n.split(".")[-k:])][s] += 1
for key, v in sorted(c.items()):
    print(f"{key:40} {dict(v)}")
