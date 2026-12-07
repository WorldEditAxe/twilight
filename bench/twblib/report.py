"""Pairs the native and Twilight lines of a run and prints the overhead table (native fps / Twilight fps)."""
import glob
import json
import math
import os

from . import config, stats

GOAL = 2.0

_META = {}


def _tags(suite, bench, api):
    """The labels a game.json gives its result line: "tags" (every api) and "tags_<api>", e.g. "DI off" for 0 A.D. on Vulkan; "calibration" is not one."""
    if suite != "games":
        return []
    if bench not in _META:
        try:
            with open(os.path.join(config.GAMES_SRC, bench, "game.json")) as f:
                _META[bench] = json.load(f)
        except (OSError, ValueError):
            _META[bench] = {}
    m = _META[bench]
    return [t for t in list(m.get("tags", [])) + list(m.get("tags_" + api, [])) if t != "calibration"]


def load(paths):
    rows = []
    for p in paths:
        files = [p] if os.path.isfile(p) else sorted(glob.glob(os.path.join(p, "*.jsonl")))
        for f in files:
            base = os.path.dirname(f)
            with open(f) as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        r = json.loads(line)
                        r["_dir"] = base
                        rows.append(r)
    return rows


def _key(r):
    return (r.get("suite", "?"), r.get("bench", "?"), r.get("api", "?"))


def _median_row(rows):
    """The median run (by fps; the lower one of an even number) of the runs that are ok, else the first row (a failure is a result)."""
    ok = sorted((r for r in rows if r.get("status") == "ok"), key=lambda r: r.get("fps_avg") or 0)
    return ok[(len(ok) - 1) // 2] if ok else rows[0]


def pair(rows):
    """[(key, native_row_or_None, {conformance: twilight_row})]; repeated runs of one benchmark give their median."""
    groups = {}
    for r in rows:
        g = groups.setdefault(_key(r), {"native": [], "twilight": {}})
        if r.get("target") == "native":
            g["native"].append(r)
        else:
            g["twilight"].setdefault(r.get("conformance", "full"), []).append(r)
    return [(k, _median_row(v["native"]) if v["native"] else None, {c: _median_row(rs) for c, rs in v["twilight"].items()}) for k, v in groups.items()]


def overhead(n, t):
    if not n or not t or n.get("status") != "ok" or t.get("status") != "ok":
        return None
    a, b = n.get("fps_avg"), t.get("fps_avg")
    return a / b if a and b else None


def geomean(vals):
    vals = [v for v in vals if v and v > 0]
    return math.exp(sum(math.log(v) for v in vals) / len(vals)) if vals else None


def _fmt(x, nd=1):
    return "-" if x is None else ("%.*f" % (nd, x))


def table(rows, md=False, conformances=None):
    pairs = pair(rows)
    confs = conformances or sorted({c for _, _, tw in pairs for c in tw}, key=lambda c: ("full", "fast", "unsafe").index(c) if c in ("full", "fast", "unsafe") else 9)
    if not confs:
        confs = ["full"]
    lines = []
    head = ["suite/bench", "api", "native fps", "Twilight fps"] + (["overhead " + c for c in confs])
    with_gpu = any(r and r.get("gpu_busy") is not None for _, n, tw in pairs for r in [n] + list(tw.values()))
    if with_gpu:
        head.append("gpu busy % n/t")
    body = []
    worst = {}
    for (suite, bench, api), n, tw in pairs:
        tags = _tags(suite, bench, api)
        cells = ["%s/%s%s" % (suite, bench, " [%s]" % ", ".join(tags) if tags else ""), api, _fmt(n.get("fps_avg") if n and n.get("status") == "ok" else None, 1)]
        t_first = next((tw[c] for c in confs if c in tw), None)
        cells.append(" / ".join(_fmt(tw[c].get("fps_avg") if c in tw and tw[c].get("status") == "ok" else None, 1) for c in confs))
        ov_vals = []
        for c in confs:
            ov = overhead(n, tw.get(c))
            ov_vals.append(ov)
            cells.append(_fmt(ov, 2) + "x" if ov else _why(n, tw.get(c)))
        if with_gpu:
            busy = lambda r: "-" if not r or r.get("gpu_busy") is None else str(r["gpu_busy"])
            cells.append("%s / %s" % (busy(n), busy(t_first)))
        body.append((max([v for v in ov_vals if v] or [0]), cells))
        worst[(suite, bench, api)] = ov_vals
    body.sort(key=lambda b: -b[0])
    widths = [max(len(head[i]), *(len(b[1][i]) for b in body)) if body else len(head[i]) for i in range(len(head))]

    def fmt(cells):
        if md:
            return "| " + " | ".join(cells) + " |"
        return "  ".join(c.ljust(w) for c, w in zip(cells, widths)).rstrip()

    lines.append(fmt(head))
    lines.append("|" + "|".join("---" for _ in head) + "|" if md else "  ".join("-" * w for w in widths))
    for _, cells in body:
        lines.append(fmt(cells))
    # summary per suite and conformance
    lines.append("")
    for suite in sorted({k[0] for k, _, _ in pairs}):
        for i, c in enumerate(confs):
            vals = [worst[k][i] for k in worst if k[0] == suite]
            ok = [v for v in vals if v]
            if ok:
                lines.append("%s [%s]: %d of %d paired, geometric mean overhead %.2fx, %d under %.1fx, worst %.2fx" %
                             (suite, c, len(ok), len(vals), geomean(ok), sum(1 for v in ok if v < GOAL), GOAL, max(ok)))
    return "\n".join(lines)


def _why(n, t):
    if t is None:
        return "no run"
    if t.get("status") != "ok":
        return t.get("status", "?")
    if n is None:
        return "no native"
    if n.get("status") != "ok":
        return "native " + n.get("status", "?")
    return "-"


def problems(rows):
    out = []
    for (suite, bench, api), n, tw in sorted(pair(rows), key=lambda x: x[0]):
        for who, r in [("native", n)] + [("twilight/" + c, r) for c, r in sorted(tw.items())]:
            if r and r.get("status") not in ("ok", None):
                out.append("%s/%s [%s] %s: %s: %s" % (suite, bench, api, who, r.get("status"), r.get("reason", "")))
    return out


def picture_checks(rows):
    """For each paired bench with pictures on both sides: the blurred difference."""
    out = []
    for (suite, bench, api), n, tw in sorted(pair(rows), key=lambda x: x[0]):
        if not n or not n.get("shot"):
            continue
        for c, t in sorted(tw.items()):
            if t.get("shot"):
                d = stats.picture_diff(os.path.join(n["_dir"], n["shot"]), os.path.join(t["_dir"], t["shot"]))
                out.append("%s/%s [%s] native vs twilight/%s: mean difference %s of 255" % (suite, bench, api, c, "?" if d is None else d))
    return out
