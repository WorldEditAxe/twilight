"""Runs one command on the GPU: one run at a time (flock), memory capped (systemd scope), killed at its timeout."""
import contextlib
import fcntl
import glob
import itertools
import os
import shutil
import subprocess
import threading
import time

from . import config

_counter = itertools.count()


class Result:
    def __init__(self, rc, wall_s, timed_out, log, gpu=None):
        self.rc, self.wall_s, self.timed_out, self.log = rc, wall_s, timed_out, log
        self.gpu = gpu or {}


def _gpu_device():
    for card in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
        if os.path.exists(os.path.join(card, "gpu_busy_percent")):
            return card
    return None


class _GpuSampler(threading.Thread):
    """Samples the GPU's utilisation and shader clock (amdgpu's sysfs) every 50 ms while the gate file exists: the gate is
    created by the probe for the measured frames, so start-up and shutdown are not in the means. A GPU that is busy for the
    whole window is the bottleneck; one that is not is waiting for the CPU side or for synchronisation (and, with the
    clock governor, runs slower for it)."""

    def __init__(self, gate):
        super().__init__(daemon=True)
        self.gate, self.dev, self.stop_flag = gate, _gpu_device(), threading.Event()
        self.busy, self.mhz = [], []

    def run(self):
        if not self.dev:
            return
        while not self.stop_flag.wait(0.05):
            if not os.path.exists(self.gate):
                continue
            try:
                with open(os.path.join(self.dev, "gpu_busy_percent")) as f:
                    self.busy.append(int(f.read()))
                with open(os.path.join(self.dev, "pp_dpm_sclk")) as f:
                    for line in f:
                        if line.rstrip().endswith("*"):
                            self.mhz.append(int(line.split(":")[1].strip().lower().replace("mhz", "").split()[0]))
            except (OSError, ValueError, IndexError):
                pass

    def result(self):
        if not self.busy:
            return {}
        return {"gpu_busy": round(sum(self.busy) / len(self.busy)), "gpu_mhz": round(sum(self.mhz) / len(self.mhz)) if self.mhz else None,
                "gpu_samples": len(self.busy)}


def _scope_prefix(unit):
    if shutil.which("systemd-run") is None or not config.MEM_CAP or config.MEM_CAP == "0":
        return []
    return ["systemd-run", "--user", "--scope", "--quiet", "--unit=" + unit, "-p", "MemoryMax=" + config.MEM_CAP, "--"]


_held = 0


@contextlib.contextmanager
def exclusive():
    """Holds the GPU lock around several steps (a game's user directory is rebuilt, then the game runs: another run of the same
    game must not rebuild it in between). Runs inside take no second lock (flock on another descriptor would wait forever)."""
    global _held
    if _held:
        _held += 1
        try:
            yield
        finally:
            _held -= 1
        return
    fd = os.open(config.LOCK, os.O_CREAT | os.O_RDWR, 0o666)
    fcntl.flock(fd, fcntl.LOCK_EX)
    _held = 1
    try:
        yield
    finally:
        _held = 0
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def run(argv, log_path, timeout, cwd=None, lock=True, env=None, gate=None):
    """Runs argv (stdout and stderr to log_path); returns a Result. The lock is held for the whole run."""
    unit = "twb-run-%d-%d" % (os.getpid(), next(_counter))
    full = _scope_prefix(unit) + list(argv)
    lock_fd = None
    if lock and not _held:
        lock_fd = os.open(config.LOCK, os.O_CREAT | os.O_RDWR, 0o666)
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
    t0 = time.time()
    timed_out = False
    sampler = _GpuSampler(gate) if gate else None
    if sampler:
        sampler.start()
    try:
        with open(log_path, "wb") as log:
            proc = subprocess.Popen(full, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=cwd, env=env,
                                    start_new_session=True)
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                _stop(unit, proc)
                rc = proc.wait()
    finally:
        if sampler:
            sampler.stop_flag.set()
        _stop(unit, None)  # whatever the run left behind (the GPU helper of Twilight's GL) dies with its scope
        if lock_fd is not None:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
    return Result(rc, time.time() - t0, timed_out, log_path, sampler.result() if sampler else None)


def _stop(unit, proc):
    """Ends a run: the scope (and with it the game and Twilight's GPU process) is killed; a scope that takes long to stop
    (a process in the middle of a GPU teardown) is killed with SIGKILL and waited for, never left alive or raised on."""
    scope = unit + ".scope"
    if shutil.which("systemctl"):
        def systemctl(*args, wait=10):
            try:
                return subprocess.run(["systemctl", "--user", *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=wait).returncode
            except subprocess.TimeoutExpired:
                return None
        systemctl("kill", "--signal=SIGKILL", scope)
        systemctl("stop", "--no-block", scope)
        deadline = time.time() + 90
        while time.time() < deadline and systemctl("is-active", "--quiet", scope, wait=5) == 0:
            time.sleep(1)
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, 9)
        except OSError:
            pass
