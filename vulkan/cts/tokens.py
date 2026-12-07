#!/usr/bin/env python3
"""For one sweep or try run: which path components correlate with failing?  tokens.py <TestResults.qpa> [min count]"""
import collections, re, sys
res = {}
cur = None
for line in open(sys.argv[1], errors="replace"):
    if line.startswith("#beginTestCaseResult "):
        cur = line.split()[1]
    elif cur:
        m = re.search(r'<Result StatusCode="(\w+)"', line)
        if m:
            res[cur] = m.group(1)
            cur = None
tot, bad = collections.Counter(), collections.Counter()
for n, s in res.items():
    if s == "NotSupported":
        continue
    for t in set(n.split(".")[3:]):
        tot[t] += 1
        bad[t] += s != "Pass"
print(len(res), "cases", sum(1 for s in res.values() if s != "Pass"), "not pass")
for t, c in sorted(tot.items(), key=lambda kv: -(bad[kv[0]] / kv[1]) * (kv[1] ** 0.5)):
    if c >= int(sys.argv[2] if len(sys.argv) > 2 else 20):
        print(f"{bad[t]:6}/{c:<6} {t}")
