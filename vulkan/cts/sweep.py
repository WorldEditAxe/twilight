#!/usr/bin/env python3
"""Runs a share of the CTS mustpass lists through deqp-vk in chunks and survives what the driver does to the process.

A chunk whose deqp-vk dies or goes quiet records the case it was in as Crash or Timeout, and the run resumes after
it. Results are read from deqp's own log (flushed per case), not from its output.

  sweep.py <out dir> --deqp <deqp-vk> --mustpass <mustpass/main> [--group-of N,M] [--chunk 300] [--idle 180] [--only SUBSTR]
                                                                 [--cases FILE]

--group-of N,M keeps the test groups (a group is a case's path without its last component) numbered N modulo M, as
deqp's --deqp-fraction does, plus the CTS's mandatory fraction list. Without it every case of the lists runs.
--cases FILE runs the cases FILE names (one per line) instead of the lists.
"""
import argparse, collections, glob, os, re, signal, subprocess, sys, time

GOOD = {"Pass", "QualityWarning", "CompatibilityWarning", "NotSupported", "Waiver"}


def read_cases(mustpass, only):
    cases = []
    for path in sorted(glob.glob(os.path.join(mustpass, "vk-default", "**", "*.txt"), recursive=True)):
        with open(path) as f:
            cases += [l.strip() for l in f if l.strip().startswith("dEQP-VK.") and only in l]
    return cases


def select(cases, spec, mandatory):
    if not spec:
        return cases
    n, m = map(int, spec.split(","))
    groups = {}
    for c in cases:
        groups.setdefault(c.rsplit(".", 1)[0], len(groups))
    keep = [c for c in cases if groups[c.rsplit(".", 1)[0]] % m == n]
    have = set(keep)
    return keep + [c for c in mandatory if c not in have]


def parse(log, why=None, times=None):
    """(results of finished cases, case in flight). With `why` (a dict), the message of each result that is not a
    pass is stored in it; with `times` (a dict), the duration in microseconds of each case."""
    done, cur, status = {}, None, None
    try:
        lines = open(log, errors="replace")
    except OSError:
        return done, None
    for line in lines:
        if line.startswith("#beginTestCaseResult "):
            cur, status = line.split()[1], None
        elif line.startswith("#endTestCaseResult"):
            if cur:
                done[cur] = status or "Unknown"
            cur = None
        elif cur and times is not None and "Name=\"TestDuration\"" in line:
            m = re.search(r">(\d+)</Number>", line)
            if m:
                times[cur] = int(m.group(1))
        elif cur and status is None:
            m = re.search(r'<Result StatusCode="([^"]+)"(?:>([^<]*)</Result>)?', line)
            if m:
                status = m.group(1)
                if why is not None and status != "Pass":
                    why[cur] = (m.group(2) or "").replace(",", ";").replace("&amp;", "&")
    return done, cur


def run_chunk(args, chunk, log, tag):
    listing = os.path.join(args.out, f"chunk-{tag}.txt")
    with open(listing, "w") as f:
        f.write("\n".join(chunk) + "\n")
    cmd = [args.deqp, f"--deqp-caselist-file={listing}", f"--deqp-log-filename={log}", "--deqp-log-images=disable",
           "--deqp-log-shader-sources=disable", "--deqp-terminate-on-device-lost=disable",
           "--deqp-shadercache=disable", "--deqp-watchdog=enable", "--deqp-crashhandler=enable",
           # (A case that makes a hundred pipelines in one call, as cooperative_matrix.op_constant_null does, touches the watchdog
           # once: 30 s is no time for a driver that compiles each of them, on a machine that runs ten streams.)
           f"--deqp-watchdog-interval-time-limit={args.watchdog}", f"--deqp-watchdog-total-time-limit={args.watchdog * 5}"]
    with open(os.path.join(args.out, "deqp-stderr.log"), "ab") as err:
        p = subprocess.Popen(cmd, cwd=os.path.dirname(args.deqp), stdout=subprocess.DEVNULL, stderr=err, start_new_session=True)
        last, quiet = -1, time.time()
        while p.poll() is None:
            time.sleep(2)
            size = os.path.getsize(log) if os.path.exists(log) else 0
            if size != last:
                last, quiet = size, time.time()
            elif time.time() - quiet > args.idle:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
                return "Timeout", listing
    return ("Crash" if p.returncode != 0 else "Missing"), listing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--deqp", required=True)
    ap.add_argument("--mustpass", required=True)
    ap.add_argument("--group-of")
    ap.add_argument("--chunk", type=int, default=300)
    ap.add_argument("--idle", type=int, default=180)
    ap.add_argument("--watchdog", type=int, default=120)
    ap.add_argument("--only", default="")
    ap.add_argument("--cases")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.cases:
        with open(args.cases) as f:
            cases = [l.strip() for l in f if l.strip().startswith("dEQP-VK.") and args.only in l]
    else:
        cases = read_cases(args.mustpass, args.only)
        with open(os.path.join(args.mustpass, "vk-fraction-mandatory-tests.txt")) as f:
            mandatory = [l.strip() for l in f if l.strip().startswith("dEQP-VK.") and args.only in l]
        cases = select(cases, args.group_of, mandatory)
    print(f"{len(cases)} cases", flush=True)
    first = 0
    if args.resume and os.path.exists(os.path.join(args.out, "results.csv")):
        # Keeps the good results of the earlier run, runs every other case again (and the ones it never reached).
        # (A line cut short, as a full disk leaves one, has no status and is dropped.)
        kept = [l for l in open(os.path.join(args.out, "results.csv")) if l.endswith("\n") and "," in l and l.strip().rsplit(",", 1)[1] in GOOD]
        with open(os.path.join(args.out, "results.csv"), "w") as f:
            f.writelines(kept)
        good = {l.strip().rsplit(",", 1)[0] for l in kept}
        cases = [c for c in cases if c not in good]
        names = [n for n in os.listdir(args.out) if n.startswith("chunk-")]
        first = 1 + max((int(n.split("-")[1].split(".")[0]) for n in names), default=-1)
        print(f"resume: {len(good)} good kept, {len(cases)} to run", flush=True)
    results = open(os.path.join(args.out, "results.csv"), "a")
    # The message of every result that is not a pass (why a case is not supported, what failed).
    reasons = open(os.path.join(args.out, "reasons.csv"), "a")
    # The duration of every case in microseconds, for the profile of a sweep (`durations.py`).
    durations = open(os.path.join(args.out, "durations.csv"), "a")
    count, remaining, t0, i = collections.Counter(), cases, time.time(), first
    while remaining:
        chunk, remaining = remaining[: args.chunk], remaining[args.chunk :]
        log = os.path.join(args.out, f"chunk-{i}.qpa")
        why, listing = run_chunk(args, chunk, log, i)
        msgs, times = {}, {}
        done, inflight = parse(log, msgs, times)
        left = [c for c in chunk if c not in done]
        if left:
            culprit = inflight if inflight in left else left[0]
            done[culprit] = why
            left.remove(culprit)
            remaining = left + remaining
        for c in chunk:
            if c in done:
                results.write(f"{c},{done[c]}\n")
                count[done[c]] += 1
                if c in msgs:
                    reasons.write(f"{c},{msgs[c]}\n")
                if c in times:
                    durations.write(f"{c},{times[c]}\n")
        results.flush()
        reasons.flush()
        durations.flush()
        if all(done.get(c) in GOOD for c in chunk):
            os.remove(log)
        os.remove(listing)
        i += 1
        print(f"chunk {i}: {sum(count.values())}/{len(cases)} {dict(count)} {int(time.time() - t0)}s", flush=True)
    bad = [l for l in open(os.path.join(args.out, "results.csv")) if l.strip().rsplit(",", 1)[1] not in GOOD]
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write(f"{dict(count)}\n" + "".join(bad))
    print("done", dict(count), flush=True)


main()
