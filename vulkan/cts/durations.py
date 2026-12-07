#!/usr/bin/env python3
"""The profile of a sweep: where the wall time went. `durations.py [-l LEVELS] [-n ROWS] RESULT_DIR...` reads the `durations.csv`
files the sweep writes (case,microseconds), and prints the total, the groups of the first LEVELS name components (seconds, cases,
mean milliseconds) and the slowest cases."""
import argparse, collections, os

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("-l", "--levels", type=int, default=3)
ap.add_argument("-n", "--rows", type=int, default=30)
args = ap.parse_args()

cases = {}
for d in args.dirs:
    path = os.path.join(d, "durations.csv")
    if not os.path.exists(path):
        continue
    for line in open(path):
        name, _, us = line.strip().rpartition(",")
        if us.isdigit():
            cases[name] = max(cases.get(name, 0), int(us))

total = sum(cases.values())
print(f"{len(cases)} cases, {total / 1e6:.0f} s in the cases")
seconds, count = collections.Counter(), collections.Counter()
for name, us in cases.items():
    group = ".".join(name.split(".")[: args.levels])
    seconds[group] += us
    count[group] += 1
print("seconds   cases  mean ms  group")
for group, us in seconds.most_common(args.rows):
    print(f"{us / 1e6:7.0f} {count[group]:7d} {us / count[group] / 1e3:8.1f}  {group}")
print("slowest cases")
for name, us in sorted(cases.items(), key=lambda x: -x[1])[: args.rows]:
    print(f"{us / 1e6:7.2f} s  {name}")
