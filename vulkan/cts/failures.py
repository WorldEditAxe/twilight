#!/usr/bin/env python3
"""Summarizes a sweep's results.csv: where the failures are (by test-path prefix) and what deqp said (by message).
  failures.py <results dir> [depth ...] [--msg] [--prefix SUBSTR]"""
import collections, glob, re, sys

argv = sys.argv[1:]
prefix = ""
if "--prefix" in argv:
    i = argv.index("--prefix")
    prefix = argv[i + 1]
    del argv[i : i + 2]
args = [a for a in argv if not a.startswith("--")]
out, depths = args[0], [int(a) for a in args[1:]] or [4]
GOOD = {"Pass", "NotSupported", "QualityWarning", "CompatibilityWarning", "Waiver"}
rows = [l.strip().rsplit(",", 1) for l in open(f"{out}/results.csv")]
rows = [(n.replace("dEQP-VK.", ""), s) for n, s in rows if prefix in n]
print(collections.Counter(s for _, s in rows))
for d in depths:
    c = collections.defaultdict(collections.Counter)
    for n, s in rows:
        c[".".join(n.split(".")[:d])][s] += 1
    print(f"== depth {d}")
    for k, v in sorted(c.items(), key=lambda kv: -sum(x for s, x in kv[1].items() if s not in GOOD))[:30]:
        bad = sum(x for s, x in v.items() if s not in GOOD)
        if bad:
            print(f"{bad:6} bad {v['Pass']:5} pass {v['NotSupported']:6} ns  {k}")
if "--msg" in argv:
    msgs = collections.defaultdict(list)
    for f in glob.glob(f"{out}/chunk-*.qpa"):
        cur = None
        for line in open(f, errors="replace"):
            if line.startswith("#beginTestCaseResult "):
                cur = line.split()[1]
            elif cur:
                m = re.search(r'<Result StatusCode="(\w+)">(.*?)</Result>', line)
                if m:
                    if m.group(1) not in GOOD and prefix in cur:
                        t = re.sub(r"0x[0-9a-f]+|\d+", "N", m.group(2).replace("&amp;", "&"))[:120]
                        msgs[(m.group(1), t)].append(cur.replace("dEQP-VK.", ""))
                    cur = None
    print("== messages")
    for (st, t), v in sorted(msgs.items(), key=lambda kv: -len(kv[1]))[:25]:
        print(f"{len(v):5} {st} {t} | {v[0][:100]}")
