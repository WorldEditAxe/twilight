#!/usr/bin/env python3
# ana.py stats <tsv>...            : counts per context
# ana.py nonpass <tsv> <out>       : write non-pass (not skip) list
# ana.py cmp <old> <new> [<alone>] : regressions / transitions
import sys, collections, re

def load(p):
    d = {}
    for l in open(p):
        f = l.rstrip("\n").split("\t")
        if len(f) >= 2:
            d[f[0]] = (f[1], f[2] if len(f) > 2 else "", f[3] if len(f) > 3 else "")
    return d

ST = ["pass", "fail", "crash", "timeout", "warn", "skip", "incomplete", "dmesg-warn", "dmesg-fail", "notrun"]

def stats(d, label):
    c = collections.Counter((v[1], v[0]) for v in d.values())
    for ctx in sorted({v[1] for v in d.values()}):
        row = {s: c[(ctx, s)] for s in ST if c[(ctx, s)]}
        other = {k[1]: n for k, n in c.items() if k[0] == ctx and k[1] not in ST}
        p, f = c[(ctx, "pass")], c[(ctx, "fail")]
        r = 100 * p / (p + f) if p + f else 0
        print(f"{label:10s} {ctx:11s} {row} {other or ''} pass/(pass+fail)={r:.2f}%")

cmd = sys.argv[1]
if cmd == "stats":
    for p in sys.argv[2:]:
        stats(load(p), p.split("/")[-2] if "/" in p else p)
elif cmd == "nonpass":
    d = load(sys.argv[2])
    with open(sys.argv[3], "w") as o:
        for k, v in sorted(d.items()):
            if v[0] not in ("pass", "skip"):
                o.write(k + "\n")
elif cmd == "cmp":
    old, new = load(sys.argv[2]), load(sys.argv[3])
    alone = load(sys.argv[4]) if len(sys.argv) > 4 else {}
    tr = collections.Counter((old[k][0], new[k][0]) for k in old if k in new and old[k][0] != new[k][0])
    for (a, b), n in tr.most_common(): print(f"  {a} -> {b}: {n}")
    print("only old:", len(set(old) - set(new)), "only new:", len(set(new) - set(old)))
    reg = sorted(k for k in old if k in new and old[k][0] == "pass" and new[k][0] not in ("pass",))
    print("pass->non-pass in full run:", len(reg))
    for k in reg:
        a = alone.get(k, ("-", "", ""))
        tag = "CONFIRMED" if a[0] not in ("pass", "-") else ("flake" if a[0] == "pass" else "?")
        print(f"  {tag:9s} {new[k][1]:6s} full={new[k][0]:7s} alone={a[0]:7s} {k}  | {(a[2] or new[k][2])[:140]}")
    imp = sorted(k for k in new if k in old and new[k][0] == "pass" and old[k][0] not in ("pass", "skip"))
    print("non-pass->pass:", len(imp))
    imp2 = sorted(k for k in new if k in old and new[k][0] == "pass" and old[k][0] == "skip")
    print("skip->pass:", len(imp2))
