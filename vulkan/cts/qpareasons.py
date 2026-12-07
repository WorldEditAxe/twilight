#!/usr/bin/env python3
"""Groups the result messages of one TestResults.qpa by status and message (digits folded), with a count and an example.
  qpareasons.py <results dir> [status, default NotSupported] [how many, default 25]"""
import collections, re, sys

d = sys.argv[1]
want = sys.argv[2] if len(sys.argv) > 2 else "NotSupported"
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 25
groups = collections.defaultdict(list)
for case in re.split(r"(?=#beginTestCaseResult )", open(f"{d}/TestResults.qpa", errors="replace").read()):
    m = re.match(r"#beginTestCaseResult (\S+)", case)
    if not m:
        continue
    s = re.search(r'<Result StatusCode="(\w+)">(.*?)</Result>', case, re.S)
    if not s or s.group(1) != want:
        continue
    msg = re.sub(r"\s+", " ", s.group(2)).strip()
    groups[re.sub(r"\d+", "N", msg)[:160]].append(m.group(1))
for msg, cases in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:limit]:
    print(f"{len(cases):6d}  {msg}\n          e.g. {cases[0]}")
