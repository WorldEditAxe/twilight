"""Commands on the build server (ssh with the askpass password; no sudo there)."""
import os
import subprocess

from . import config

SSH_OPTS = ["-o", "PreferredAuthentications=password", "-o", "PubkeyAuthentication=no", "-o", "StrictHostKeyChecking=no"]


def env():
    e = dict(os.environ)
    e["SSH_ASKPASS"] = config.SERVER_ASKPASS
    e["SSH_ASKPASS_REQUIRE"] = "force"
    return e


def ssh(command, stdin=None, timeout=300, check=False):
    """Runs `command` (a shell string) on the server; returns (rc, stdout+stderr)."""
    p = subprocess.run(["ssh"] + SSH_OPTS + [config.SERVER, command], input=stdin, capture_output=True, text=True, env=env(),
                       timeout=timeout, stdin=None if stdin else subprocess.DEVNULL)
    out = p.stdout + p.stderr
    if check and p.returncode != 0:
        raise RuntimeError("ssh failed (%d): %s" % (p.returncode, out[-400:]))
    return p.returncode, out


def detached(command, log):
    """Starts `command` on the server so that it outlives the ssh session (setsid nohup; lingering is on for the user)."""
    return ssh("setsid nohup bash -c %s > %s 2>&1 < /dev/null & echo started" % (_q(command), log))


def _q(s):
    return "'" + s.replace("'", "'\\''") + "'"
