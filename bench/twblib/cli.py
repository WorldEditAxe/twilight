"""The twb command line."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

from . import config, conformance, games, micro, profile, report
from .target import Target, dawn_cache_dir


def split(s):
    return [x for x in (s or "").split(",") if x]


def cmd_list(a):
    print("games (%s):" % config.GAMES)
    for g in games.discover(include_calibration=True):
        extra = " [calibration]" if "calibration" in g.tags else ""
        print("  games/%-14s %-8s %-12s %s%s" % (g.id, ",".join(g.apis), g.status(), g.meta.get("title", ""), extra))
    print("micro:")
    for sid, s in micro.registry().items():
        benches = micro.list_benches(sid)
        built = "built" if os.path.exists(os.path.join(micro.MICRO, s["dir"], s["bin"])) else "not built"
        print("  micro/%-3s %-3s %-9s %d benchmarks: %s" % (sid, s["api"], built, len(benches), s["title"]))
        if a.verbose:
            for g, n, d in benches:
                print("      %s %-24s %-5s %s" % (g, n, s["groups"].get(g, "?"), d))
    return 0


def cmd_fetch(a):
    ok = True
    for sel in a.selectors:
        for g in _games(sel):
            ok &= games.fetch(g)
    return 0 if ok else 1


def _games(sel):
    sel = sel.rstrip("/")
    if sel in ("games", "game"):
        return games.discover()
    if sel == "calib":
        return [g for g in games.discover(include_calibration=True) if "calibration" in g.tags]
    if sel == "all":
        return games.discover(include_calibration=True)
    return [games.find(sel.split("/", 1)[1] if sel.startswith("games/") else sel)]


def _out_dir(a, tag):
    base = a.out or os.path.join(config.RESULTS, time.strftime("%Y%m%d-%H%M%S") + ("-" + a.tag if a.tag else ""))
    os.makedirs(base, exist_ok=True)
    return base


def _append(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def _env_info(out, a):
    info = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "host": platform.node(), "kernel": platform.release(), "args": sys.argv[1:],
        "host_icd": config.host_icd(), "twilight_gl_lib": config.TWILIGHT_GL_LIB, "twilight_vk": config.TWILIGHT_TARGET,
    }
    for name, p in (("libtwilight", os.path.join(config.TWILIGHT_GL_LIB, "libtwilight.so")),
                    ("libvk_api", os.path.join(config.TWILIGHT_TARGET, "target", "release", "libvk_api.so")),
                    ("libwebgpu_dawn", os.path.join(config.DAWN_DIR, "lib", "libwebgpu_dawn.so"))):
        if os.path.exists(p):
            st = os.stat(p)
            info[name] = {"path": p, "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime)), "size": st.st_size}
    try:
        info["git"] = subprocess.check_output(["git", "-C", config.ROOT, "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        pass
    with open(os.path.join(out, "env.json"), "w") as f:
        json.dump(info, f, indent=1)


def _user_env(a):
    """The KEY=VALUE pairs of --env (Twilight knobs such as TWILIGHT_PIPELINE_LOG, passed to the game's process)."""
    out = {}
    for kv in getattr(a, "env", None) or []:
        k, _, v = kv.partition("=")
        if k:
            out[k] = v
    return out


def _lib_signature():
    """Size and mtime of the libraries a Twilight run loads: a cache primed by other ones may miss."""
    parts = []
    for p in (os.path.join(config.TWILIGHT_GL_LIB, "libtwilight.so"), os.path.join(config.TWILIGHT_TARGET, "target", "release", "libvk_api.so"),
              os.path.join(config.DAWN_DIR, "lib", "libwebgpu_dawn.so")):
        try:
            st = os.stat(p)
            parts.append("%d.%d" % (st.st_size, int(st.st_mtime)))
        except OSError:
            parts.append("0")
    return "-".join(parts)


def _prime(g, t, out, a, extra_env):
    """An untimed run of the scenario that fills Dawn's cache of compiled pipelines. A first run compiles every pipeline of the
    scenario (minutes, with stalls of seconds in the frames); the measured run then starts warm, as a second start of the game does.
    `--prime auto` does it once per game, API, level and set of libraries."""
    if t.name != "twilight" or a.prime == "never":
        return
    marker = os.path.join(dawn_cache_dir(), "twb-primed", "%s-%s-%s-%s" % (g.id, t.api, t.conformance, _lib_signature()))
    if a.prime == "auto" and os.path.exists(marker):
        return
    tmo = 3 * int(a.timeout_game if a.timeout_game is not None else g.meta.get("timeout", 420))
    print("  %-14s %-2s %-18s priming Dawn's pipeline cache (untimed, up to %d s)" % (g.id, t.api, t.label, tmo))
    row = games.run_once(g, t, out, "%s-prime" % t.label, a.frames, a.warmup, tmo, extra_env=extra_env)
    print("  %-14s %-2s %-18s primed: %-8s %s" % (g.id, t.api, t.label, row["status"], _brief(row)))
    if row["status"] == "ok":
        os.makedirs(os.path.dirname(marker), exist_ok=True)
        with open(marker, "w") as f:
            f.write(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")


def cmd_run(a):
    out = _out_dir(a, a.tag)
    _env_info(out, a)
    targets = split(a.targets) or ["native", "twilight"]
    confs = split(a.conformance) or ["full"]
    want_apis = split(a.api)
    gpath, mpath = os.path.join(out, "games.jsonl"), os.path.join(out, "micro.jsonl")
    for sel in a.selectors or ["games"]:
        if sel == "micro" or sel.startswith("micro/"):
            suites = [sel.split("/", 1)[1]] if "/" in sel else list(micro.registry())
            for sid in suites:
                s = micro.registry()[sid]
                if want_apis and s["api"] not in want_apis:
                    continue
                if not micro.build(sid):
                    print("twb: micro/%s did not build" % sid)
                    continue
                for tname in targets:
                    for c in (confs if tname == "twilight" else ["full"]):
                        t = Target(tname, s["api"], c)
                        print("== micro/%s on %s" % (sid, t.label))
                        for row in micro.run_suite(sid, t, out, split(a.filter), a.groups, a.repeat, 2, a.scale, a.cap, a.timeout):
                            _append(mpath, row)
            continue
        for g in _games(sel):
            if not games.fetch(g):
                _append(gpath, {"suite": "games", "bench": g.id, "api": "-", "target": "native", "status": "fail", "reason": "fetch failed"})
                continue
            for api in [x for x in g.apis if not want_apis or x in want_apis]:
                for k in range(a.repeats):
                    for tname in targets:
                        for c in (confs if tname == "twilight" else ["full"]):
                            t = Target(tname, api, c)
                            extra_env = _user_env(a) if tname == "twilight" else None
                            _prime(g, t, out, a, extra_env)
                            row = games.run_once(g, t, out, "%s-%d" % (t.label, k), a.frames, a.warmup, a.timeout_game, extra_env=extra_env)
                            _append(gpath, row)
                            print("  %-14s %-2s %-18s %-8s %s" % (g.id, api, t.label, row["status"], _brief(row)))
    rows = report.load([out])
    text = report.table(rows, md=False)
    print()
    print(text)
    pr = report.problems(rows)
    if pr:
        print("\nnot ok:")
        for p in pr:
            print("  " + p)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("# twb run %s\n\n```\n%s\n```\n" % (os.path.basename(out), text))
        if pr:
            f.write("\nNot ok:\n\n" + "\n".join("* " + p for p in pr) + "\n")
        pc = report.picture_checks(rows)
        if pc:
            f.write("\nPictures:\n\n" + "\n".join("* " + p for p in pc) + "\n")
    print("\nresults in %s" % out)
    return 0


def _brief(row):
    if row["status"] != "ok":
        return row.get("reason", "")[:110]
    ft = row.get("ft_ms", {})
    return "%.1f fps  p50 %.2f p95 %.2f p99 %.2f ms  cpu %.1fs  %s" % (row["fps_avg"], ft.get("p50", 0), ft.get("p95", 0), ft.get("p99", 0), row.get("cpu_s", 0), row.get("device", "")[:40])


def cmd_profile(a):
    if a.selector == "report":
        print(profile.report(a.prefix, a.top, a.focus))
        return 0
    g = _games(a.selector)[0]
    api = a.api or g.apis[0]
    out = _out_dir(a, a.tag or "profile")
    t = Target("twilight", api, a.conformance)
    prefix = os.path.join(out, "raw", "%s-%s-prof" % (g.id, api))
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    extra = {"TWILIGHT_PROFILE": prefix, "TWILIGHT_PROFILE_HZ": str(a.hz), **_user_env(a)}
    if not a.whole:
        extra["TWILIGHT_PROFILE_GATE"] = prefix + ".gate"   # the probe creates it for the measured frames
    wrap = None
    if a.api_time:
        extra["VK_TWILIGHT_API_TIME"] = "1"
    if a.tool:
        wrap = profile.tool_wrapper(a.tool, prefix)
        if wrap is None:
            print("twb: %s is not installed here (the build server has valgrind and perf under ~/hosttools); the sampling profiler needs none" % a.tool)
            return 1
    games.fetch(g)
    profile.snapshot_libs(prefix + ".libs")
    row = games.run_once(g, t, out, "profile", a.frames, a.warmup, a.timeout_game, extra_env=extra, wrap=wrap)
    print("%s %s on twilight: %s %s" % (g.id, api, row["status"], _brief(row)))
    text = profile.report(prefix, a.top, a.focus)
    print(text)
    with open(os.path.join(out, "profile-%s-%s.txt" % (g.id, api)), "w") as f:
        f.write(text + "\n")
    print("results in %s" % out)
    return 0


def cmd_compare(a):
    rows = report.load(a.paths)
    print(report.table(rows, md=a.md))
    for p in report.problems(rows):
        print("not ok: " + p)
    if a.pictures:
        for p in report.picture_checks(rows):
            print(p)
    return 0


def cmd_build(a):
    ok = True
    for sid in micro.registry():
        ok &= micro.build(sid)
    r = subprocess.call(["make", "-C", os.path.join(config.ROOT, "probe")])
    return 0 if ok and r == 0 else 1


def main(argv=None):
    p = argparse.ArgumentParser(prog="twb", description="Twilight benchmarks: native versus Twilight (see bench/README.md)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("list", help="games and micro benchmarks")
    s.add_argument("-v", "--verbose", action="store_true")
    s.set_defaults(fn=cmd_list)

    s = sub.add_parser("fetch", help="download games (games, games/<id>, calib)")
    s.add_argument("selectors", nargs="+")
    s.set_defaults(fn=cmd_fetch)

    s = sub.add_parser("build", help="build the probes and the micro benchmark programs")
    s.set_defaults(fn=cmd_build)

    s = sub.add_parser("run", help="run benchmarks on native and Twilight and print the overhead table")
    s.add_argument("selectors", nargs="*", help="games | games/<id> | calib | micro | micro/<suite> (default: games)")
    s.add_argument("-a", "--api", help="gl,vk (default: every API of each benchmark)")
    s.add_argument("-t", "--targets", help="native,twilight (default: both)")
    s.add_argument("-c", "--conformance", help="full,fast,unsafe: the levels Twilight runs at (default: full)")
    s.add_argument("-n", "--repeats", type=int, default=1, help="games: runs per target")
    s.add_argument("-f", "--filter", help="micro: benchmark names / substrings / globs, comma separated")
    s.add_argument("-g", "--groups", default="ABC", help="micro: groups (A compute, B graphics, C cpu / calls)")
    s.add_argument("-s", "--scale", type=float, default=1.0, help="micro: problem size multiplier")
    s.add_argument("--repeat", type=int, default=15, help="micro: timed iterations")
    s.add_argument("--cap", type=float, default=4, help="micro: seconds of timing per benchmark")
    s.add_argument("--timeout", type=int, default=150, help="micro: seconds per benchmark process")
    s.add_argument("--frames", type=int, help="games: measured frames (default: game.json)")
    s.add_argument("--warmup", type=int, help="games: warm-up frames (default: game.json)")
    s.add_argument("--timeout-game", type=int, dest="timeout_game", help="games: seconds per run (default: game.json)")
    s.add_argument("-o", "--out", help="result directory (default results/<time>[-tag])")
    s.add_argument("--tag", help="name suffix of the result directory")
    s.add_argument("--env", action="append", metavar="KEY=VALUE", help="games: an environment variable for the Twilight run (repeatable)")
    s.add_argument("--prime", choices=("auto", "always", "never"), default="auto",
                   help="games: an untimed run first that fills Dawn's pipeline cache (auto: once per game, API, level and libraries)")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("compare", help="the overhead table of result directories / jsonl files")
    s.add_argument("paths", nargs="+")
    s.add_argument("--md", action="store_true")
    s.add_argument("--pictures", action="store_true", help="also the difference of the pictures of the two targets")
    s.set_defaults(fn=cmd_compare)


    s = sub.add_parser("profile", help="where a game's CPU time goes on Twilight (sampling profiler; no perf needed)")
    s.add_argument("selector", help="games/<id> | calib | report (re-print a profile: give --prefix)")
    s.add_argument("-a", "--api", help="gl | vk")
    s.add_argument("-c", "--conformance", default="full")
    s.add_argument("--hz", type=int, default=500, help="samples per second of CPU time")
    s.add_argument("--top", type=int, default=30)
    s.add_argument("--env", action="append", metavar="KEY=VALUE", help="an environment variable for the run (repeatable)")
    s.add_argument("--focus", help="report: list the callees of this function (substring of its name) with their share of the time in it")
    s.add_argument("--frames", type=int, help="measured frames (default: game.json)")
    s.add_argument("--warmup", type=int)
    s.add_argument("--timeout-game", type=int, dest="timeout_game")
    s.add_argument("--api-time", action="store_true", dest="api_time", help="Vulkan: VK_TWILIGHT_API_TIME (stderr in the run's log)")
    s.add_argument("--tool", choices=["callgrind", "perf"], help="wrap the run in valgrind / perf (where installed)")
    s.add_argument("--whole", action="store_true", help="profile the whole run, start-up included (default: the measured frames)")
    s.add_argument("--prefix", help="report: the profile prefix (.../raw/<game>-<api>-prof)")
    s.add_argument("-o", "--out")
    s.add_argument("--tag")
    s.set_defaults(fn=cmd_profile)

    # CTS and piglit (on the build server)
    s = sub.add_parser("cts", help="Vulkan CTS on the build server: try / sweep / status / fails")
    cs = s.add_subparsers(dest="ctscmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--tree", default=os.environ.get("CTS_TREE", "vk-twb"), help="the server's source copy (~/<tree>; default vk-twb)")
    common.add_argument("--no-sync", action="store_true", help="do not copy the sources to the server first")
    common.add_argument("--no-build", action="store_true", help="do not rebuild the driver there")
    common.add_argument("-c", "--conformance", default="full", choices=["full", "fast", "unsafe"],
                        help="TWILIGHT_CONFORMANCE of the driver (default full: the level a conformance run is about)")
    t = cs.add_parser("try", parents=[common], help="a few cases now: sync, build, run, explain each failure")
    t.add_argument("patterns", nargs="+", help="dEQP case patterns, e.g. 'dEQP-VK.api.smoke.*'")
    t.add_argument("--name", default="twb-try")
    t.add_argument("--run-env", dest="run_env", help="the driver's environment on the server, e.g. 'VK_TWILIGHT_SYNC_ALL=1' (default: VK_TWILIGHT_DEBUG=1)")
    t.set_defaults(fn=conformance.cts_try)
    t = cs.add_parser("sweep", parents=[common], help="a long run in the background (whole mustpass, a share, or a case file)")
    t.add_argument("name")
    t.add_argument("--cases", help="a file on the server with one case per line (default: the mustpass lists)")
    t.add_argument("--group-of", dest="group_of", help="N,M: the test groups numbered N modulo M")
    t.add_argument("--only", help="only cases containing this text")
    t.add_argument("--chunk", type=int, default=300)
    t.add_argument("--idle", type=int, default=600)
    t.add_argument("--resume", action="store_true", help="keep the good results of an earlier run of this name, run the rest")
    t.add_argument("--dry-run", action="store_true")
    t.set_defaults(fn=conformance.cts_sweep)
    t = cs.add_parser("status", help="progress and status counts of a sweep")
    t.add_argument("name")
    t.set_defaults(fn=conformance.cts_status)
    t = cs.add_parser("fails", help="the non-pass cases of a sweep, grouped by test path")
    t.add_argument("name")
    t.add_argument("depths", nargs="*")
    t.add_argument("--list", action="store_true", help="every non-pass case instead of the grouping")
    t.add_argument("--limit", type=int, default=200)
    t.set_defaults(fn=conformance.cts_fails)

    s = sub.add_parser("piglit", help="OpenGL piglit on the build server: run / status / compare")
    ps = s.add_subparsers(dest="pigcmd", required=True)
    t = ps.add_parser("run", help="start a run in the background (suite-fast.sh)")
    t.add_argument("name")
    t.add_argument("--tree", default="fin", help="the server's ~/tw-<tree> (its lib/ is what runs)")
    t.add_argument("--jobs", type=int, default=4)
    t.add_argument("--mem-gb", dest="mem_gb", type=int, default=5)
    t.add_argument("--args", help="piglit arguments, e.g. '-t ^spec@glsl-4.50@' (test names are spec@group@test, lower case)")
    t.add_argument("--isolated", action="store_true",
                   help="Piglit's one process per test (about 100 minutes for everything) instead of the default: the "
                        "shader_runner tests of a directory share a process (about 45-50 minutes, estimated), the verdicts that are not "
                        "a pass and the audit sample run again one process each")
    t.add_argument("--audit", default="1", help="percent of the passes of the shared processes that run again one process "
                   "each, to see that they pass alone too (default 1, at least 100 tests)")
    t.add_argument("--chunk", type=int, default=250, help="a directory of more than this many shader_runner tests is split into "
                   "chunks that run in parallel (arb_vertex_attrib_64bit vs_in has 9,313); 0: one process per directory")
    t.add_argument("--gpu-lock", action="store_true", help="hold the benchmarks' GPU lock (flock) for the whole run")
    t.add_argument("--no-sync", action="store_true", help="do not copy this checkout's run scripts (tools/native/piglit-*, summarize.mjs) into the tree")
    t.add_argument("-c", "--conformance", default="full", choices=["full", "fast", "unsafe"],
                   help="TWILIGHT_CONFORMANCE of the libraries (default full)")
    t.add_argument("--dry-run", action="store_true")
    t.set_defaults(fn=conformance.piglit_run)
    t = ps.add_parser("status")
    t.add_argument("name")
    t.set_defaults(fn=conformance.piglit_status)
    t = ps.add_parser("compare")
    t.add_argument("name")
    t.set_defaults(fn=conformance.piglit_compare)

    a = p.parse_args(argv)
    sys.exit(a.fn(a) or 0)
