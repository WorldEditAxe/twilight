#!/usr/bin/env python3
"""Prints the log text of the first cases of a TestResults.qpa whose name contains a substring.
  showcase.py <results dir> <substring> [cases, default 1] [lines per case, default 25]"""
import re, sys

d, sub = sys.argv[1], sys.argv[2]
cases = int(sys.argv[3]) if len(sys.argv) > 3 else 1
lines = int(sys.argv[4]) if len(sys.argv) > 4 else 25
shown = 0
for case in re.split(r"(?=#beginTestCaseResult )", open(f"{d}/TestResults.qpa", errors="replace").read()):
    m = re.match(r"#beginTestCaseResult (\S+)", case)
    if not m or sub not in m.group(1):
        continue
    s = re.search(r'<Result StatusCode="(\w+)">(.*?)</Result>', case, re.S)
    print("---", m.group(1), s.group(1) if s else "?", (s.group(2)[:150] if s else ""))
    for t in re.findall(r"<Text>(.*?)</Text>", case, re.S)[:lines]:
        print("   ", t.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")[:260])
    shown += 1
    if shown >= cases:
        break
