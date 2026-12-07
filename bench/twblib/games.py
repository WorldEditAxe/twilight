"""Games: discovery (games/<id>/game.json), install (fetch.sh), prepare.sh, launch.sh under the probe, one result line per run."""
import json
import os
import re
import shutil
import subprocess
import time

from . import config, runner, stats
from .target import Target

# GPU names of CPU renderers (a run on one is not a measurement of the GPU).
SOFTWARE_RENDERER = re.compile(r"llvmpipe|lavapipe|softpipe|swrast|swiftshader|software rasterizer", re.I)


class Game:
    def __init__(self, path):
        self.dir = path
        with open(os.path.join(path, "game.json")) as f:
            self.meta = json.load(f)
        self.id = self.meta["id"]
        self.apis = self.meta.get("apis", ["gl"])
        self.tags = self.meta.get("tags", [])

    @property
    def dest(self):
        return os.path.join(config.GAMES, self.id)

    def script(self, name):
        p = os.path.join(self.dir, name)
        return p if os.path.exists(p) else None

    def installed(self):
        return os.path.exists(os.path.join(self.dest, ".twb-installed"))

    def status(self):
        return "installed" if self.installed() else "not fetched"


def discover(include_calibration=False):
    out = []
    if not os.path.isdir(config.GAMES_SRC):
        return out
    for name in sorted(os.listdir(config.GAMES_SRC)):
        p = os.path.join(config.GAMES_SRC, name)
        if os.path.exists(os.path.join(p, "game.json")):
            g = Game(p)
            if include_calibration or "calibration" not in g.tags:
                out.append(g)
    return out


def find(game_id):
    p = os.path.join(config.GAMES_SRC, game_id)
    if not os.path.exists(os.path.join(p, "game.json")):
        raise SystemExit("twb: no game %r (bench/games/%s/game.json)" % (game_id, game_id))
    return Game(p)


def fetch(game, log=print):
    """Runs fetch.sh into DEST (when it is not there yet); marks DEST installed."""
    if game.installed():
        return True
    script = game.script("fetch.sh")
    if not script:
        log("twb: %s has no fetch.sh" % game.id)
        return False
    os.makedirs(game.dest, exist_ok=True)
    log("twb: fetching %s into %s" % (game.id, game.dest))
    rc = subprocess.call(["bash", script, game.dest])
    if rc != 0:
        log("twb: fetch of %s failed (%d)" % (game.id, rc))
        return False
    open(os.path.join(game.dest, ".twb-installed"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    return True


def _prepare(game, user_dir, api, log_path):
    script = game.script("prepare.sh")
    if os.path.exists(user_dir):
        shutil.rmtree(user_dir, ignore_errors=True)
    os.makedirs(user_dir, exist_ok=True)
    if not script:
        return 0
    with open(log_path, "ab") as log:
        return subprocess.call(["bash", script, game.dest, user_dir, api], stdout=log, stderr=subprocess.STDOUT)


def run_once(game, target, out_dir, tag, frames=None, warmup=None, timeout=None, log=print, extra_env=None, wrap=None):
    """One run of `game` on `target`; returns the result dict (always: failures are results too). The user directory is rebuilt
    and the game runs under one hold of the GPU lock: queued runs of the same game do not rebuild it under each other."""
    with runner.exclusive():
        return _run_once(game, target, out_dir, tag, frames, warmup, timeout, log, extra_env, wrap)


def _run_once(game, target, out_dir, tag, frames, warmup, timeout, log, extra_env, wrap):
    meta = game.meta
    w, h = meta.get("size", [1280, 720])
    fr = meta.get("frames", {})
    warm = int(warmup if warmup is not None else fr.get("warmup", 120))
    meas = int(frames if frames is not None else fr.get("measure", 600))
    shot = int(meta.get("shot", warm + meas // 2))
    tmo = int(timeout if timeout is not None else meta.get("timeout", 420))
    base = "%s-%s-%s" % (game.id, target.api, tag)
    raw = os.path.join(out_dir, "raw")
    os.makedirs(raw, exist_ok=True)
    prefix = os.path.join(raw, base)
    log_path = prefix + ".log"
    res = {
        "suite": "games", "bench": game.id, "api": target.api, "target": target.name, "conformance": target.conformance
        if target.name == "twilight" else "-", "status": "fail", "reason": "", "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    for ext in (".frames", ".json", ".ppm", ".png"):
        try:
            os.remove(prefix + ext)
        except OSError:
            pass
    user_dir = os.path.join(config.GAMES, game.id + "-user", "%s-%s" % (target.label, target.api))
    if _prepare(game, user_dir, target.api, log_path) != 0:
        res["reason"] = "prepare.sh failed (see %s)" % os.path.relpath(log_path, out_dir)
        return res
    launch = game.script("launch.sh")
    if not launch:
        res["reason"] = "no launch.sh"
        return res
    probe = {"TWB_OUT": prefix, "TWB_WARMUP": warm, "TWB_FRAMES": meas, "TWB_SHOT": shot, "TWB_EXIT": 1}
    extra = dict(meta.get("env", {}))
    extra.update(meta.get("env_" + target.api, {}))
    extra = {k: v.replace("{sdl}", config.SDL_LIB).replace("{dest}", game.dest).replace("{user}", user_dir) for k, v in extra.items()}
    if extra_env:
        extra.update(extra_env)
    # the probe creates this file for the measured frames: the profiler records and the GPU sampler samples only then.
    # (A profile of the whole run, start-up included, asks for TWILIGHT_PROFILE without a gate: nothing would create the file.)
    gate = None
    if "TWILIGHT_PROFILE" not in extra or "TWILIGHT_PROFILE_GATE" in extra:
        gate = extra.setdefault("TWILIGHT_PROFILE_GATE", prefix + ".gate")
    argv = ["bash", launch, game.dest, user_dir, target.api, str(w), str(h)]
    if wrap:
        argv = list(wrap) + argv
    cmd = target.command(argv, extra, probe, headless=meta.get("headless", True))
    r = runner.run(cmd, log_path, tmo, gate=gate)
    res.update(r.gpu)
    res["wall_s"] = round(r.wall_s, 1)
    res["rc"] = r.rc
    pj = stats.read_probe_json(prefix + ".json")
    if r.timed_out and not pj:
        res.update(status="timeout", reason="no %d frames in %d s" % (warm + meas + 1, tmo))
        return res
    if not pj or not os.path.exists(prefix + ".frames"):
        res.update(status="crash", reason="the probe saw no run (rc %s): %s" % (r.rc, _last_lines(log_path)))
        return res
    stamps = stats.read_frames(prefix + ".frames")
    res["device"] = pj.get("renderer", "")
    soft = SOFTWARE_RENDERER.search(res["device"])
    if soft:
        # (A game whose Vulkan or GL setup fails can fall back to the CPU renderer and still draw: the numbers would be the CPU's.)
        res.update(status="fail", reason="ran on a software renderer (%s)" % res["device"])
        return res
    lost = _find_line(log_path, b"Twilight: the GPU device was lost")
    if lost:
        # (Draws do nothing after a device loss, so the game goes on at a high frame rate that means nothing.)
        res.update(status="fail", reason=lost)
        return res
    res["cpu_s"] = round(pj.get("cpu_self_s", 0) + pj.get("cpu_children_s", 0), 2)
    res["rss_mb"] = round(pj.get("rss_kb", 0) / 1024.0)
    st = stats.frame_stats(stamps, warm)
    if st is None or len(stamps) < warm + meas + 1:
        res.update(status="fail", reason="only %d of %d frames before the end (rc %s): %s" % (len(stamps), warm + meas + 1, r.rc, _last_lines(log_path)))
        if st:
            res.update(st)
        return res
    res.update(st)
    if pj.get("shot"):
        pic = stats.picture(pj["shot"], prefix + ".png")
        res["shot"] = os.path.relpath(prefix + ".png", out_dir) if pic else None
        if pic:
            res["picture"] = pic
            if pic["blank"]:
                res.update(status="fail", reason="the picture is blank (%d colours, stddev %.1f)" % (pic["colours"], pic["stddev"]))
                return res
            if pic.get("noise"):
                res.update(status="fail", reason="the picture is noise (roughness %.1f, real scenes stay under %.0f): the device was probably lost" % (pic["roughness"], stats.NOISE_ROUGHNESS))
                return res
    else:
        res["shot"] = None
        res["picture"] = None
    res["status"] = "ok"
    return res


def _find_line(path, needle):
    """The first line of the file that contains `needle` (bytes), decoded and trimmed; None when there is none."""
    try:
        with open(path, "rb") as f:
            for line in f:
                if needle in line:
                    return line.decode("utf-8", "replace").strip()[:240]
    except OSError:
        pass
    return None


def _last_lines(path, n=3):
    try:
        with open(path, "rb") as f:
            lines = f.read().decode("utf-8", "replace").strip().splitlines()
    except OSError:
        return ""
    return " | ".join(l.strip()[:160] for l in lines[-n:])
