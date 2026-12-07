"""Micro benchmarks: the programs under micro/<suite>, run per benchmark on a target, their JSON lines in the twb schema.

A suite is a directory with a C++ program that speaks the vkbench command line (--list, --info, --filter, --json, ...) and one
JSON line per benchmark: `bench`, `group`, `status` (ok / unsupported / fail / crash / timeout), `wall_med` / `wall_min` /
`wall_p95` (ms of one iteration), `gpu_med`, `thr_med` + `unit`, `msg`. micro.json lists the suites and what a group means
(gpu / cpu / mixed bound). The glbench suite also runs examples/drawcalls (`dc_*`).
"""
import fnmatch
import json
import os
import re
import subprocess
import sys
import time

from . import config, runner

MICRO = os.path.join(config.ROOT, "micro")


def registry():
    with open(os.path.join(MICRO, "micro.json")) as f:
        return json.load(f)["suites"]


def build(suite_id, log=print):
    s = registry()[suite_id]
    d = os.path.join(MICRO, s["dir"])
    if not os.path.exists(os.path.join(d, s["bin"])):
        log("twb: building micro/%s" % suite_id)
        env = dict(os.environ)
        if suite_id == "vk":
            # Vulkan headers of 1.4 (vkbench calls vkCmdPushConstants2 and friends); SDL's copy of the headers is older
            for cand in ("/home/agent/vkq/vksdk/include", "/home/agent/hosttools/root/usr/include", "/usr/include"):
                if os.path.exists(os.path.join(cand, "vulkan", "vulkan_core.h")):
                    env.setdefault("VKINC", cand)
                    break
            for cand in ("/home/agent/vkq/glslang/build/StandAlone/glslangValidator", "/home/agent/vkq/glslang/bin/glslangValidator"):
                if os.path.exists(cand):
                    env.setdefault("GLSLANG", cand)
        rc = subprocess.call(s["build"], cwd=d, env=env)
        if rc != 0:
            return False
    dc = s.get("drawcalls")
    if dc and not os.path.exists(os.path.normpath(os.path.join(d, dc["bin"]))):
        subprocess.call(dc["build"], cwd=d)
    return os.path.exists(os.path.join(d, s["bin"]))


def list_benches(suite_id):
    """[(group, name, description)] from `<bin> --list` (no GPU needed), plus the dc_ tests."""
    s = registry()[suite_id]
    d = os.path.join(MICRO, s["dir"])
    exe = os.path.join(d, s["bin"])
    out = []
    if os.path.exists(exe):
        p = subprocess.run([exe, "--list"], capture_output=True, text=True, env={**os.environ, "LD_LIBRARY_PATH": ""})
        for line in p.stdout.splitlines():
            m = re.match(r"^(\S)\s+(\S+)\s+(.*)$", line)
            if m:
                out.append((m.group(1), m.group(2), m.group(3)))
    dc = s.get("drawcalls")
    if dc:
        dcbin = os.path.normpath(os.path.join(d, dc["bin"]))
        if os.path.exists(dcbin):
            p = subprocess.run([dcbin, "-t", "no_such_test"], capture_output=True, text=True)
            m = re.search(r"tests:\n(.*)", p.stderr, re.S)
            for n in (m.group(1).split() if m else []):
                out.append(("C", "dc_" + n, "call overhead (examples/drawcalls)"))
    return out


def _match(name, patterns):
    return not patterns or any(p in name or fnmatch.fnmatch(name, p) for p in patterns)


def _convert(line, suite_id, s, target):
    wall = line.get("wall_med") or 0
    row = {
        "suite": "micro", "bench": "%s/%s" % (suite_id, line.get("bench")), "api": s["api"], "target": target.name,
        "conformance": target.conformance if target.name == "twilight" else "-",
        "status": line.get("status", "fail"), "reason": line.get("msg", ""), "device": line.get("device", ""),
        "group": line.get("group", ""), "bound": s["groups"].get(line.get("group", ""), "mixed") if line.get("bench", "").find("dc_") != 0
        else s.get("drawcalls", {}).get("bound", "cpu"),
        "unit": line.get("unit", ""), "desc": line.get("desc", ""), "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if row["status"] == "ok" and wall > 0:
        row.update({
            "fps_avg": round(1000.0 / wall, 4), "thr": line.get("thr_med"), "wall_med_ms": wall, "wall_p95_ms": line.get("wall_p95"),
            "gpu_med_ms": line.get("gpu_med"), "n": line.get("n"),
            "ft_ms": {"min": line.get("wall_min"), "p50": wall, "p95": line.get("wall_p95")},
        })
    return row


def run_suite(suite_id, target, out_dir, filters=None, groups="ABC", repeat=15, warmup=2, scale=1.0, cap=4, timeout=150, log=print):
    """Runs every selected benchmark of the suite on `target` (one process each, the GPU lock held per benchmark)."""
    s = registry()[suite_id]
    d = os.path.join(MICRO, s["dir"])
    exe = os.path.join(d, s["bin"])
    rows = []
    raw = os.path.join(out_dir, "raw")
    os.makedirs(raw, exist_ok=True)
    benches = [b for b in list_benches(suite_id) if b[0] in groups and _match(b[1], filters)]
    for group, name, desc in benches:
        tag = "%s-%s-%s-%s" % (suite_id, name, target.api, target.label)
        jl = os.path.join(raw, tag + ".jsonl")
        if name.startswith("dc_"):
            continue
        open(jl, "w").close()
        argv = [exe, "--repeat", str(repeat), "--warmup", str(warmup), "--group", group, "--scale", str(scale), "--cap", str(cap),
                "--timeout", str(timeout), "--filter", name, "--json", jl, "--logdir", os.path.join(raw, tag + ".logs")]
        cmd = target.command(argv, None, None)
        res = runner.run(cmd, os.path.join(raw, tag + ".log"), timeout + 60, cwd=d)
        lines = _read_lines(jl)
        if not lines:
            status = "timeout" if res.timed_out else "crash"
            lines = [{"bench": name, "group": group, "status": status, "msg": "no result line (rc %s): %s" % (res.rc, _tail(res.log))}]
        for ln in lines:
            if ln.get("bench") == name:
                rows.append(_convert(ln, suite_id, s, target))
        log("  %-22s %-9s %s" % (name, rows[-1]["status"], ("%.3f ms" % rows[-1]["wall_med_ms"]) if rows[-1].get("wall_med_ms") else rows[-1]["reason"][:70]))
    dc = s.get("drawcalls")
    dcs = [b for b in list_benches(suite_id) if b[1].startswith("dc_") and "C" in groups and _match(b[1], filters)]
    if dc and dcs:
        conv = os.path.join(MICRO, s["dir"], "tools", "drawcalls2jsonl.py")
        dcbin = os.path.normpath(os.path.join(d, dc["bin"]))
        tag = "%s-dc-%s-%s" % (suite_id, target.api, target.label)
        jl = os.path.join(raw, tag + ".jsonl")
        open(jl, "w").close()
        argv = [sys.executable, conv, "--bin", dcbin, "--out", jl, "--filter", ",".join(b[1] for b in dcs) if filters else "", "--rounds", "7"]
        res = runner.run(target.command(argv, None, None), os.path.join(raw, tag + ".log"), 900, cwd=d)
        for ln in _read_lines(jl):
            rows.append(_convert(ln, suite_id, s, target))
            log("  %-22s %-9s %s" % (ln.get("bench"), rows[-1]["status"], ("%.3f ms" % rows[-1]["wall_med_ms"]) if rows[-1].get("wall_med_ms") else rows[-1]["reason"][:70]))
    return rows


def _read_lines(path):
    out = []
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        pass
    except OSError:
        pass
    return out


def _tail(path, n=2):
    try:
        with open(path, "rb") as f:
            lines = f.read().decode("utf-8", "replace").strip().splitlines()
    except OSError:
        return ""
    return " | ".join(l.strip()[:140] for l in lines[-n:])
