#!/usr/bin/env python3
"""Cases that passed although WebGPU rejected something they used (an invalid shader module invalidates the whole command
buffer, so the test and its reference can both draw nothing and compare equal). Needs the log of a run made with
VK_TWILIGHT_DEBUG=1 (the driver prints each WebGPU error on stderr, which deqp.log keeps in order with the cases).
  hidden.py <deqp.log> [how many groups] [--all]   (--all: failing cases too)"""
import collections, re, sys

path = sys.argv[1]
limit = int(next((a for a in sys.argv[2:] if a.isdigit()), 12))
with_failed = "--all" in sys.argv
case, errors, groups, seen = None, [], collections.defaultdict(list), 0
for line in open(path, errors="replace"):
    m = re.match(r"Test case '(.*?)'\.\.", line)
    if m:
        case, errors = m.group(1), []
    elif line.startswith("vk-core: WebGPU error:") and case:
        errors.append(line.split("error:", 1)[1].strip())
    elif case and re.match(r"  (Pass|Fail|NotSupported|QualityWarning|CompatibilityWarning|InternalError|ResourceError|Crash|Timeout)\b", line):
        status = line.split()[0]
        seen += 1
        # The first error that is not about an object an earlier error invalidated.
        root = next((e for e in errors if "is invalid due to a previous error" not in e), errors[0] if errors else None)
        if root and (status in ("Pass", "QualityWarning") or with_failed):
            root = re.sub(r"\d+", "N", root)[:140]
            groups[(status, root)].append(case)
        case = None
total = sum(len(v) for v in groups.values())
print(f"{total} of {seen} cases ran with a WebGPU error")
for (status, root), cases in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:limit]:
    print(f"{len(cases):6d} {status:8s} {root}\n         e.g. {cases[0].replace('dEQP-VK.', '')}")
