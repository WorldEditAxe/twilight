#!/usr/bin/env python3
"""Writes results.csv (case,status) next to a TestResults.qpa so failures.py can analyze a single run.
  qpacsv.py <results dir>"""
import re, sys

d = sys.argv[1]
cur = None
rows = []
for line in open(f"{d}/TestResults.qpa", errors="replace"):
    if line.startswith("#beginTestCaseResult "):
        cur = line.split()[1]
    elif cur:
        m = re.search(r'<Result StatusCode="(\w+)">', line)
        if m:
            rows.append((cur, m.group(1)))
            cur = None
with open(f"{d}/results.csv", "w") as f:
    for n, s in rows:
        f.write(f"{n},{s}\n")
print(len(rows), "cases")
