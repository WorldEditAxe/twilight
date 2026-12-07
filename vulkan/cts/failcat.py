#!/usr/bin/env python3
"""Counts the cases of one status in a TestResults.qpa by the parts of their names.
  failcat.py <results dir> [status, default Fail] [name parts to keep, default 5]   (cases are named a.b.c...)"""
import collections, re, sys
d = sys.argv[1]
want = sys.argv[2] if len(sys.argv) > 2 else "Fail"
keep = int(sys.argv[3]) if len(sys.argv) > 3 else 5
total = collections.Counter()
for case in re.split(r"(?=#beginTestCaseResult )", open(f"{d}/TestResults.qpa", errors="replace").read()):
    m = re.match(r"#beginTestCaseResult (\S+)", case)
    s = re.search(r'<Result StatusCode="(\w+)"', case)
    if m and s and s.group(1) == want:
        total[".".join(m.group(1).split(".")[:keep])] += 1
for k, v in total.most_common(60):
    print(f"{v:6d} {k}")
