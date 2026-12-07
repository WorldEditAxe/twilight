#!/usr/bin/env python3
# eglcl.py <old results.csv> <new results.csv> [alone results.csv]: dEQP-EGL non-pass clusters (new = newly running, reg = Pass before, old = failing before)
import csv, re, collections, sys
OK = ("Pass", "NotSupported", "QualityWarning", "CompatibilityWarning")
ld = lambda p: {r[0]: (r[1], r[2] if len(r) > 2 else '') for r in csv.reader(open(p)) if len(r) > 1 and r[0] != 'case'}
old = ld(sys.argv[1]); new = ld(sys.argv[2]); alone = ld(sys.argv[3]) if len(sys.argv) > 3 else {}
fin = {k: alone.get(k, v) for k, v in new.items()}
print('final:', dict(collections.Counter(v[0] for v in fin.values())))
c = collections.Counter(); ex = {}
for k, v in fin.items():
    if v[0] in OK: continue
    o = old.get(k, ('',))[0]
    st = "new" if o in ("NotSupported", "") else ("reg" if o == "Pass" else "old")
    key = (".".join(k.split(".")[2:4]), v[0], re.sub(r"\d+", "#", v[1])[:110], st); c[key] += 1; ex.setdefault(key, k)
for key, n in c.most_common(60):
    print(f"{n:4d} {key[3]} {key[0]} {key[1]}: {key[2]} e.g. {ex[key].replace('dEQP-EGL.functional.', '')}")
flk = [k for k, v in new.items() if v[0] not in OK and k in alone and alone[k][0] in OK]
print('flakes (non-pass full, pass alone):', len(flk))
for k in flk: print('  ', k, new[k][0], '->', alone[k][0])
