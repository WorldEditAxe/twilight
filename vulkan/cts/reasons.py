#!/usr/bin/env python3
"""Groups the messages of a sweep's reasons.csv (case,message) by message, with the number of cases and an example.
  reasons.py <reasons.csv> [status results.csv status, default NotSupported] [how many]"""
import collections, re, sys

status = sys.argv[3] if len(sys.argv) > 3 else "NotSupported"
state = dict(l.strip().rsplit(",", 1) for l in open(sys.argv[2]))
groups = collections.defaultdict(list)
for line in open(sys.argv[1]):
    case, _, msg = line.rstrip("\n").partition(",")
    if state.get(case) == status:
        groups[re.sub(r"\d+", "N", msg)[:150]].append(case)
for msg, cases in sorted(groups.items(), key=lambda kv: -len(kv[1]))[: int(sys.argv[4]) if len(sys.argv) > 4 else 40]:
    print(f"{len(cases):6d}  {msg}\n          e.g. {cases[0]}")
