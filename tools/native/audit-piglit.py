#!/usr/bin/env python3
"""Audit Piglit coverage against an independently exported test-name list."""
import argparse
import bz2
import collections
import datetime
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    names = args.manifest.read_text().splitlines()
    expected = set(names)
    records = {}
    duplicates = []
    unreadable = []
    final = False
    for name in ("results.json", "results.json.bz2"):
        path = args.results / name
        if path.exists():
            opener = bz2.open if name.endswith(".bz2") else open
            with opener(path, "rt") as stream:
                records = json.load(stream)["tests"]
            final = True
            break
    if not final:
        for path in sorted((args.results / "tests").glob("*.json")):
            try:
                data = json.loads(path.read_text())
            except (OSError, ValueError) as error:
                unreadable.append({"file": str(path), "error": str(error)})
                continue
            for name, result in data.items():
                if name in records:
                    duplicates.append(name)
                records[name] = result
    counts = collections.Counter(r.get("result", "missing-result") for r in records.values())
    missing = sorted(expected - records.keys())
    extra = sorted(records.keys() - expected)
    incomplete = sorted(name for name, r in records.items() if r.get("result") == "incomplete")
    failures = [{"name": name, "result": r.get("result"),
                 "command": r.get("command"), "returncode": r.get("returncode"),
                 "out": r.get("out"), "err": r.get("err")}
                for name, r in sorted(records.items())
                if r.get("result") not in ("pass", "skip", "incomplete")]
    complete = (final and bool(expected) and len(names) == len(expected)
                and not (missing or extra or incomplete or duplicates or unreadable))
    report = {"time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "results": str(args.results), "manifest": str(args.manifest),
              "expected": len(expected), "recorded": len(records), "counts": dict(counts),
              "finalResultPresent": final, "coverageComplete": complete,
              "allPassed": complete and counts.get("pass", 0) == len(expected),
              "manifestDuplicates": len(names) - len(expected),
              "missing": missing, "extra": extra, "incomplete": incomplete,
              "duplicateRecords": duplicates, "unreadable": unreadable,
              "failures": failures,
              "skips": sorted(name for name, r in records.items() if r.get("result") == "skip")}
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in
                      ("expected", "recorded", "counts", "coverageComplete", "allPassed")}))
    return 0 if report["allPassed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
