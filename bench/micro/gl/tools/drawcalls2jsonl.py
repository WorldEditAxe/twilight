#!/usr/bin/env python3
"""Run examples/drawcalls (the call-overhead benchmark, group C) and write its tests as glbench result lines.

    drawcalls2jsonl.py --bin ../drawcalls/drawcalls-gl --out results/native.jsonl [--filter dc_draw*] [--rounds 7] [--timeout 120]

Every drawcalls test becomes a benchmark `dc_<test>` of group C with the glbench JSON schema, so the twb table puts it in the same
table as the others. One drawcalls process per test (a crash costs one line, not the group). The wall time is the end-to-end figure
of drawcalls (the calls plus the glFinish that drains them, per call, which is what an implementation that defers work to
glFinish is fairly measured by); the issue time (the loop of calls alone) is kept as rec_med.
"""
import argparse
import fnmatch
import json
import re
import subprocess
import sys


def matches(name, patterns):
    if not patterns:
        return True
    return any(p in name or fnmatch.fnmatch(name, p) for p in patterns)


def test_names(binary):
    p = subprocess.run([binary, "-t", "no_such_test"], capture_output=True, text=True)
    m = re.search(r"tests:\n(.*)", p.stderr, re.S)
    if not m:
        sys.exit("drawcalls2jsonl: cannot list the tests of %s: %s" % (binary, p.stderr.strip()[:300]))
    return m.group(1).split()


def run_test(binary, name, rounds, timeout):
    """-> (device, drawcalls json object or None, message, status)"""
    try:
        p = subprocess.run([binary, "-j", "-t", name, "-r", str(rounds)], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        return "", None, "timeout after %ds" % timeout, "timeout"
    dev = ""
    m = re.search(r"GL_RENDERER:\s*(.*)", p.stderr)
    if m:
        dev = m.group(1).strip()
    obj = None
    for line in p.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                obj = json.loads(line)
            except ValueError:
                pass
    if obj is None:
        tail = " ".join(p.stderr.strip().splitlines()[-2:])
        return dev, None, "exit %d: %s" % (p.returncode, tail[:240]), "crash" if p.returncode < 0 or p.returncode > 2 else "fail"
    if "unsupported" in obj:
        return dev, obj, obj["unsupported"], "unsupported"
    return dev, obj, "", "ok"


def row(name, dev, obj, msg, status):
    r = {"bench": "dc_" + name, "group": "C", "status": status, "device": dev, "unit": "Mcall/s",
         "note": "", "msg": msg, "desc": "call overhead: %s (examples/drawcalls)" % name, "n": 0,
         "wall_min": 0, "wall_med": 0, "wall_p95": 0, "gpu_min": -1, "gpu_med": -1, "rec_med": 0, "sub_med": 0,
         "first_ms": 0, "work": 0, "thr_med": 0, "thr_best": 0, "thr_gpu": 0}
    if status != "ok":
        return r
    calls = obj["calls_per_round"]
    e2e, lo, hi = obj["end_to_end_ns_per_call"], obj["min_end_to_end_ns_per_call"], obj["max_end_to_end_ns_per_call"]
    ms = lambda ns: calls * ns / 1e6
    r.update({
        "n": obj["rounds"],
        "note": "%d calls per round, %s" % (calls, "glFinish inside every call" if obj.get("includes_sync") else "issue loop + the glFinish draining it"),
        "wall_min": ms(lo), "wall_med": ms(e2e), "wall_p95": ms(hi),
        "rec_med": ms(obj["ns_per_call"]), "sub_med": obj["finish_ms"],
        "work": calls / 1e6,
        "thr_med": 1e3 / e2e if e2e else 0, "thr_best": 1e3 / lo if lo else 0,
    })
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--out", required=True, help="the result file the lines are appended to")
    ap.add_argument("--filter", default="", help="comma separated names, substrings or globs (matched on dc_<test>)")
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    pats = [p for p in a.filter.split(",") if p]
    names = [n for n in test_names(a.bin) if matches("dc_" + n, pats)]
    with open(a.out, "a") as out:
        for name in names:
            dev, obj, msg, status = run_test(a.bin, name, a.rounds, a.timeout)
            r = row(name, dev, obj, msg, status)
            out.write(json.dumps(r) + "\n")
            out.flush()
            if not a.quiet:
                if status == "ok":
                    print("  dc_%-26s ok   %10.2f ns/call end to end  (%.3f Mcall/s)" % (name, obj["end_to_end_ns_per_call"], r["thr_med"]))
                else:
                    print("  dc_%-26s %s: %s" % (name, status, msg))


if __name__ == "__main__":
    main()
