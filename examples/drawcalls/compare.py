#!/usr/bin/python3 -I
"""Compares two drawcalls -j outputs (one JSON object per test; other lines are skipped).

  python3 -I compare.py mesa.json twilight.json

Two tables, per test, with the median ns per GL call on each build and the ratio twilight / mesa:
  issue       the loop of GL calls alone (the CPU time the calls take to issue)
  end-to-end  issue + glFinish() per call (the whole cost of the calls)
End-to-end is the fair comparison for deferred-command drivers such as Mesa's zink, which record the calls at issue
time and do the work at glFinish(); the issue table alone makes such a driver look far cheaper than it is.
"""
import json
import sys

KEYS = (("issue", "ns_per_call"), ("end-to-end", "end_to_end_ns_per_call"))


def load(path):
    rows = {}
    with open(path) as f:
        for line in f:
            if not line.startswith("{"):
                continue
            row = json.loads(line)
            rows[row["test"]] = row
    return rows


def value(row, key):
    if row is None:
        return "missing", None
    if "unsupported" in row:
        return "UNSUPPORTED", None
    if key not in row:
        return "no field", None
    return f"{row[key]:.1f}", row[key]


def table(title, mesa, tw, names, key):
    print(title)
    print(f"  {'test':<26} {'mesa ns/call':>14} {'twilight ns/call':>17} {'twilight/mesa':>14}")
    sync_seen = False
    for name in names:
        m_text, m = value(mesa.get(name), key)
        t_text, t = value(tw.get(name), key)
        ratio = f"{t / m:.2f}x" if m and t is not None else "-"
        sync = (mesa.get(name) or tw.get(name) or {}).get("includes_sync")
        sync_seen = sync_seen or bool(sync)
        print(f"  {name + (' *' if sync else ''):<26} {m_text:>14} {t_text:>17} {ratio:>14}")
    if sync_seen:
        print("  * includes glFinish(): a sync round trip; its issue and end-to-end figures are the same")
    print()


def main(argv):
    if len(argv) != 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    mesa, tw = load(argv[1]), load(argv[2])
    names = list(mesa) + [name for name in tw if name not in mesa]
    print("FAIR COMPARISON: end-to-end (issue + glFinish). Mesa's zink defers draw work to glFinish, so the issue table")
    print("alone understates its cost; read the issue table as the cost of the calls on the CPU side only.")
    print()
    for title, key in KEYS:
        table(f"{title} (ns per GL call, median over rounds):", mesa, tw, names, key)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
