#!/usr/bin/env python3
# cmpg.py <old results.csv> <new results.csv> [<alone results.csv>...]: glcts/deqp-egl results (case,status,"detail"):
# totals, transitions, regressions (Pass before -> non-Pass now, with alone status), newly running (absent/NotSupported before),
# still failing, and non-pass clusters by message.
import sys, csv, collections, re
def load(p):
    d = {}
    try:
        for r in csv.reader(open(p, newline='')):
            if len(r) < 2 or r[0] == 'case': continue
            d[r[0]] = (r[1], r[2] if len(r) > 2 else '')
    except FileNotFoundError:
        pass
    return d
OK = ('Pass', 'NotSupported', 'QualityWarning', 'CompatibilityWarning')
old, new = load(sys.argv[1]), load(sys.argv[2])
alone = {}
for p in sys.argv[3:]: alone.update(load(p))
def tot(d, lab):
    c = collections.Counter(v[0] for v in d.values())
    print(f"{lab}: {len(d)} cases: " + ", ".join(f"{k} {n}" for k, n in c.most_common()))
tot(old, 'old'); tot(new, 'new')
if alone:
    fin = {k: alone.get(k, v) for k, v in new.items()}
    tot(fin, 'final (alone substituted)')
else:
    fin = new
tr = collections.Counter((old[k][0], new[k][0]) for k in new if k in old and old[k][0] != new[k][0])
print('transitions old->new (full run):')
for (a, b), n in tr.most_common(): print(f"  {a} -> {b}: {n}")
print('only old:', len(set(old) - set(new)), ' only new:', len(set(new) - set(old)))
norm = lambda m: re.sub(r'\d+', '#', m)[:150]
reg = sorted(k for k in new if old.get(k, ('',))[0] == 'Pass' and new[k][0] not in OK)
print(f'\nREGRESSIONS (Pass before, non-pass in full run): {len(reg)}')
for k in reg:
    a = alone.get(k)
    tag = 'CONFIRMED' if a and a[0] not in OK else ('flake' if a else 'not-rerun')
    print(f"  {tag:9s} full={new[k][0]:9s} alone={(a or ('-',))[0]:9s} {k} | {(a or new[k])[1][:160]}")
newrun = sorted(k for k in fin if (k not in old or old[k][0] == 'NotSupported') and fin[k][0] != 'NotSupported')
c = collections.Counter(fin[k][0] for k in newrun)
print(f'\nNEWLY RUNNING (absent/NotSupported before): {len(newrun)}: {dict(c)}')
for k in newrun:
    if fin[k][0] not in OK: print(f"  {fin[k][0]:9s} {k} | {fin[k][1][:160]}")
fixed = sorted(k for k in fin if k in old and old[k][0] not in OK and fin[k][0] == 'Pass')
print(f'\nFIXED (non-pass before, Pass now): {len(fixed)}')
still = sorted(k for k in fin if k in old and old[k][0] not in OK and fin[k][0] not in OK)
print(f'STILL FAILING: {len(still)}')
print('\nNON-PASS CLUSTERS (final), by group prefix + status + message:')
cl = collections.Counter()
ex = {}
for k, v in fin.items():
    if v[0] in OK: continue
    g = '.'.join(k.split('.')[:3])
    key = (g, v[0], norm(v[1]))
    cl[key] += 1; ex.setdefault(key, k)
for key, n in cl.most_common(int(__import__('os').environ.get('NCL', '60'))):
    print(f"  {n:5d} {key[0]} | {key[1]}: {key[2]}   e.g. {ex[key]}")
