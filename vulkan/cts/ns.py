import collections, sys
rows = [l.strip().rsplit(",", 1) for l in open(sys.argv[1])]
depth = int(sys.argv[2]) if len(sys.argv) > 2 else 3
c = collections.defaultdict(collections.Counter)
for n, s in rows:
    p = n.split(".")
    c[".".join(p[1:depth])][s] += 1
for k, v in sorted(c.items(), key=lambda kv: -kv[1]["NotSupported"])[:int(sys.argv[3]) if len(sys.argv) > 3 else 40]:
    print(f"{k:50s} NS={v['NotSupported']:6d} Pass={v['Pass']:6d} Fail={v['Fail']:5d}")
