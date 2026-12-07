"""CTS (Vulkan) and piglit (OpenGL) through twb: the scripts of vulkan/cts and the server's suite runner, one entry point.

Everything runs on the build server; `twb cts try` and `twb cts sweep` sync the sources first (vulkan/cts/sync.sh) unless
--no-sync. Runs are named: results stay in ~/vkcts-results/<name> (CTS) and ~/tw-runs/<name> (piglit) on the server.
"""
import json
import os
import shlex
import subprocess
import sys

from . import config, remote

GOOD = ("Pass", "NotSupported", "QualityWarning", "CompatibilityWarning", "Waiver")


def _local_env(a):
    e = remote.env()
    e["CTS_TREE"] = a.tree
    if getattr(a, "name", None):
        e["TRY_NAME"] = a.name
    if a.no_sync:
        e["NO_SYNC"] = "1"
    if getattr(a, "no_build", False):
        e["NO_BUILD"] = "1"
    run_env = getattr(a, "run_env", None)
    level = getattr(a, "conformance", "full")
    if level != "full":
        # try.sh's default driver environment is VK_TWILIGHT_DEBUG=1; the level is added to whatever RUN_ENV is
        run_env = ("VK_TWILIGHT_DEBUG=1" if run_env is None else run_env) + " TWILIGHT_CONFORMANCE=" + level
    if run_env is not None:
        e["RUN_ENV"] = run_env
    e.setdefault("CTS_HOST", config.SERVER)
    return e


def cts_try(a):
    """A few cases, now (sync, build, run, show each failure's explanation): vulkan/cts/try.sh."""
    return subprocess.call([os.path.join(config.CTS_SCRIPTS, "try.sh")] + a.patterns, env=_local_env(a))


def cts_sweep(a):
    """A long sweep in the background on the server: sweep.sh <name> [--cases FILE | --group-of N,M] [--chunk N] [--idle S]."""
    if not a.no_sync:
        rc = subprocess.call([os.path.join(config.CTS_SCRIPTS, "sync.sh")], env=_local_env(a))
        if rc != 0:
            return rc
    args = ["./sweep.sh", a.name]
    if a.cases:
        args += ["--cases", a.cases]
    if a.group_of:
        args += ["--group-of", a.group_of]
    args += ["--chunk", str(a.chunk), "--idle", str(a.idle)]
    if a.only:
        args += ["--only", a.only]
    if getattr(a, "resume", False):
        args += ["--resume"]
    level = "export TWILIGHT_CONFORMANCE=%s && " % a.conformance if a.conformance != "full" else ""
    cmd = "cd ~/vkcts-scripts && export CTS_TREE=%s && %s%s" % (a.tree, level, " ".join(shlex.quote(x) for x in args))
    if not a.no_build:
        cmd = "cd ~/vkcts-scripts && export CTS_TREE=%s && ./build-icd.sh && %s%s" % (a.tree, level, " ".join(shlex.quote(x) for x in args))
    if a.dry_run:
        print(cmd)
        return 0
    rc, out = remote.detached(cmd, "~/vkcts-%s.sweep.log" % a.name)
    print(out.strip() or "started")
    print("progress: ./twb cts status %s   (log ~/vkcts-%s.sweep.log on the server)" % (a.name, a.name))
    return rc


def cts_status(a):
    name = a.name
    script = r"""
d=~/vkcts-results/%(n)s
[ -d "$d" ] || { echo "no results dir $d"; exit 1; }
echo "== $d"
if [ -f "$d/results.csv" ]; then
  n=$(wc -l < "$d/results.csv"); echo "cases finished: $n"
  awk -F, '{print $NF}' "$d/results.csv" | sort | uniq -c | sort -rn
fi
ls -la --time-style=+%%H:%%M:%%S "$d/results.csv" 2>/dev/null | awk '{print "results.csv last written", $6}'
echo "now $(date +%%H:%%M:%%S)"; ps -eo pid,etimes,args | /usr/bin/grep -E "[s]weep.py $d|[d]eqp-vk" | cut -c1-150 | head -4
tail -3 ~/vkcts-%(n)s.sweep.log 2>/dev/null | cut -c1-200
""" % {"n": name}
    rc, out = remote.ssh(script)
    print(out)
    return rc


def cts_fails(a):
    """The non-pass cases of a sweep, grouped (vulkan/cts/failures.py on the server); --list prints every case."""
    n = a.name
    if a.list:
        cmd = r"""awk -F, '$NF!="Pass" && $NF!="NotSupported" && $NF!="QualityWarning" && $NF!="CompatibilityWarning" && $NF!="Waiver"' ~/vkcts-results/%s/results.csv | head -%d""" % (n, a.limit)
    else:
        cmd = "python3 ~/vkcts-scripts/failures.py ~/vkcts-results/%s %s" % (n, " ".join(a.depths or ["4"]))
    rc, out = remote.ssh(cmd)
    print(out)
    return rc


def cts_rerun(a):
    """Re-runs the cases of a file (one per line, e.g. the non-pass list of a sweep) as a new named sweep."""
    return cts_sweep(a)


# the scripts of the piglit run that the server's trees (~/tw-<tree>/tools) hold a copy of
PIGLIT_TOOLS = ("native/piglit-run.sh", "native/piglit-chunked.py", "native/piglit-reduced.mjs", "native/piglit-results.mjs", "native/summarize.mjs")


def _sync_piglit_tools(tree):
    """Copies the run scripts of this checkout into ~/tw-<tree>/tools (a tree built earlier has older ones, which would ignore
    PIGLIT_ISOLATION and run one process per test without saying so)."""
    tools = os.path.join(os.path.dirname(config.ROOT), "tools")
    for rel in PIGLIT_TOOLS:
        with open(os.path.join(tools, rel)) as f:
            rc, out = remote.ssh("cat > ~/tw-%s/tools/%s" % (tree, rel), stdin=f.read())
        if rc != 0:
            raise RuntimeError("cannot copy %s to ~/tw-%s/tools: %s" % (rel, tree, out.strip()))


def piglit_run(a):
    """piglit through the server's suite runner (~/tw-tools/suite-fast.sh TREE OUT piglit): detached, memory gated.

    By default the shader_runner tests of a directory share a process (PIGLIT_ISOLATION=0, tools/native/piglit-reduced.mjs): every
    test process starts the library's GPU process and the driver's start-up in it serializes across processes (9-10 tests/s whatever
    --jobs is), so one process per test takes ~100 minutes for the 59,000 tests and this an estimated 45-50 (not yet run in full; the subsets are 2.9-3.6x faster). The verdicts that are not a pass
    run again one process each, and so does a sample of the passes (--audit); --isolated gives Piglit's one process per test.
    """
    envs = "PIGLIT_JOBS=%d MEM_GB=%d PIGLIT_ISOLATION=%d" % (a.jobs, a.mem_gb, 1 if a.isolated else 0)
    if not a.isolated:
        envs += " PIGLIT_AUDIT=%s PIGLIT_CHUNK=%d" % (a.audit, a.chunk)
    if a.conformance != "full":
        envs += " TWILIGHT_CONFORMANCE=" + a.conformance
    extra = " ".join(shlex.quote(x) for x in (["--piglit-args", a.args] if a.args else []))
    cmd = "%s %s %s %s piglit %s" % (envs, config.PIGLIT_SCRIPT, a.tree, a.name, extra)
    if a.gpu_lock:
        # the benchmarks' lock: timing runs and this run do not overlap (it is held for the whole run)
        cmd = "flock %s bash -c %s" % (shlex.quote(config.LOCK), shlex.quote(cmd))
    if a.dry_run:
        print(cmd)
        return 0
    if not a.no_sync:
        _sync_piglit_tools(a.tree)
    rc, out = remote.detached(cmd, "~/tw-runs/%s.twb.log" % a.name)
    print(out.strip() or "started")
    print("mode: %s" % ("one process per test (--isolated)" if a.isolated else
                        "shader_runner tests share processes, non-pass verdicts and a %s%% audit sample re-run alone" % a.audit))
    print("progress: ./twb piglit status %s" % a.name)
    return rc


def piglit_status(a):
    script = r"""
d=~/tw-runs/%(n)s
[ -d "$d" ] || { echo "no run $d"; exit 1; }
echo "== $d"; tail -4 "$d/suites.log" 2>/dev/null | cut -c1-160
if [ -f "$d/piglit/summary.txt" ]; then head -40 "$d/piglit/summary.txt"; fi
n=$(ls "$d/piglit/tests" 2>/dev/null | wc -l); echo "result files: $n"
ps -eo pid,etimes,args | /usr/bin/grep -E "[p]iglit" | cut -c1-140 | head -4
""" % {"n": a.name}
    rc, out = remote.ssh(script)
    print(out)
    return rc


# the full GL piglit baseline of the last verified tree: 59,116 results = 57,921 pass + 1,195 skip
PIGLIT_BASELINE = {"total": 59116, "pass": 57921, "skip": 1195}


def piglit_compare(a):
    """The counts of a piglit run next to the baseline, and how its verdicts were obtained (summary.txt)."""
    rc, out = remote.ssh("cat ~/tw-runs/%s/piglit/summary.json 2>/dev/null; echo; "
                         "grep -m1 '^reduced-process run' ~/tw-runs/%s/piglit/summary.txt 2>/dev/null" % (a.name, a.name))
    text, _, note = out.partition("\n}\n")   # summary.json ends in a closing brace on its own line
    try:
        total = json.loads(text + "\n}")["total"]
    except (ValueError, KeyError):
        print("no summary.json for %s on the server (a run that is still going has none yet: ./twb piglit status %s)" % (a.name, a.name))
        return 1
    n = sum(total.values())
    counts = ", ".join("%s %d" % (k, v) for k, v in total.items() if v)
    print("%s: %d results = %s" % (a.name, n, counts))
    print("baseline (last verified tree): %(total)d results = %(pass)d pass + %(skip)d skip" % PIGLIT_BASELINE)
    other = {k: v for k, v in total.items() if v and k not in ("pass", "skip")}
    if n * 2 < PIGLIT_BASELINE["total"]:
        print("(a subset of the tests: not comparable with the full baseline; compare it with a run of the same subset)")
    else:
        print("difference: %+d results, %+d pass, %+d skip%s" % (
            n - PIGLIT_BASELINE["total"], total.get("pass", 0) - PIGLIT_BASELINE["pass"], total.get("skip", 0) - PIGLIT_BASELINE["skip"],
            "".join(", %d %s" % (v, k) for k, v in other.items())))
    print(note.strip() or "one process per test (no reduced-process note in summary.txt)")
    return 0
