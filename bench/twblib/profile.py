"""Profiling: where a game's CPU time goes on Twilight.

`twb profile games/<id> -a gl|vk` runs the game on Twilight with `TWILIGHT_PROFILE=<prefix>` (the sampling profiler of
crates/gpu/src/profile.rs: no perf, no ptrace) and prints, from the samples of every process of the run (the game, and
Twilight's GPU process): the share per module, the hottest functions (self), the hottest functions including their callees
(inclusive, Twilight's own code), the hottest source files, and the share per thread. Addresses are turned into functions and
lines with llvm-symbolizer (the Twilight libraries are built with line tables).

Other modes: `--api-time` (Vulkan: VK_TWILIGHT_API_TIME, the time the application spends inside the entry points that wait
for the GPU), `--tool callgrind|perf` (valgrind / perf where installed: the build server's ~/hosttools; not on the workstation).
"""
import collections
import glob
import os
import re
import shutil
import struct
import subprocess

from . import config

TWILIGHT_MODULES = ("libtwilight", "libvk_api", "libvulkan_twilight", "twilight-gpu", "libwebgpu_dawn", "libvk_", "twilight")


def find_tool(name):
    p = shutil.which(name)
    if p:
        return p
    cand = os.path.join(os.path.expanduser("~"), "hosttools", "root", "usr", "bin", name)
    return cand if os.path.exists(cand) else None


def parse_maps(path):
    ents = []
    try:
        with open(path) as f:
            for line in f:
                m = re.match(r"([0-9a-f]+)-([0-9a-f]+) (\S+) ([0-9a-f]+) \S+ \d+\s*(.*)", line)
                if m and m.group(5).startswith("/") and not m.group(5).startswith(("/dev/", "/proc/", "/sys/", "/memfd:")):
                    ents.append((int(m.group(1), 16), int(m.group(2), 16), int(m.group(4), 16), m.group(5)))
    except OSError:
        pass
    return sorted(ents)


def read_samples(path):
    """[(thread id, weight in ns of CPU time, return addresses innermost first)]"""
    with open(path, "rb") as f:
        data = f.read()
    out, i, n = [], 0, len(data) // 8
    words = struct.unpack("<%dQ" % n, data[: n * 8])
    while i < n:
        h = words[i]
        tid, cnt = h >> 32, h & 0xFFFFFFFF
        if cnt == 0 or i + 2 + cnt > n:
            break
        out.append((tid, words[i + 1], words[i + 2 + 2: i + 2 + cnt]))  # the handler and the signal trampoline are the two innermost
        i += 2 + cnt
    return out


def read_threads(path):
    names = {}
    try:
        with open(path) as f:
            for line in f:
                p = line.split(None, 1)
                if len(p) == 2 and p[0].isdigit():
                    names[int(p[0])] = p[1].strip()
    except OSError:
        pass
    return names


class Proc:
    def __init__(self, prefix_pid):
        self.base = prefix_pid
        self.samples = read_samples(prefix_pid + ".prof")
        self.maps = parse_maps(prefix_pid + ".maps")
        self.threads = read_threads(prefix_pid + ".threads")
        self.pid = int(prefix_pid.rsplit(".", 1)[1])
        self.bias = {}
        for start, _end, _off, path in self.maps:
            self.bias[path] = min(start, self.bias.get(path, start))
        self.starts = [m[0] for m in self.maps]

    def locate(self, ip):
        """(module path, address inside the module) of an address, or (None, ip)."""
        import bisect
        k = bisect.bisect_right(self.starts, ip) - 1
        if k >= 0 and self.maps[k][0] <= ip < self.maps[k][1]:
            path = self.maps[k][3]
            return path, ip - self.bias[path]
        return None, ip


def snapshot_libs(dest):
    """Keeps the Twilight libraries a profile run loads (hard links, else copies): the libraries are replaced by every build, and
    the addresses of a profile mean nothing against another one."""
    srcs = []
    for d in (config.TWILIGHT_GL_LIB, os.path.join(config.TWILIGHT_TARGET, "target", "release"), os.path.join(config.DAWN_DIR, "lib")):
        try:
            names = os.listdir(d)
        except OSError:
            continue
        srcs += [os.path.join(d, n) for n in names if n.endswith(".so") or n == "twilight-gpu"]
    os.makedirs(dest, exist_ok=True)
    for s in srcs:
        if os.path.islink(s) or not os.path.isfile(s):
            continue
        d = os.path.join(dest, os.path.basename(s))
        if os.path.exists(d):
            continue
        try:
            os.link(s, d)
        except OSError:
            try:
                shutil.copy2(s, d)
            except OSError:
                pass


def symbolize(requests, snap=None):
    """{(module, addr): [(function, file:line), ...]} through llvm-symbolizer, one call per module; the chain starts at the
    innermost (inlined) function and ends at the function the address is physically in. `snap`: a directory of kept libraries
    (see `snapshot_libs`) that stand in for the files of the same names."""
    sym = shutil.which("llvm-symbolizer")
    out = {}
    by_mod = collections.defaultdict(set)
    for mod, addr in requests:
        if mod:
            by_mod[mod].add(addr)
    for mod, addrs in by_mod.items():
        addrs = sorted(addrs)
        key = mod
        kept = os.path.join(snap, os.path.basename(mod)) if snap else ""
        if kept and os.path.isfile(kept):
            mod = kept
        if not sym or not os.path.isfile(mod):
            for a in addrs:
                out[(key, a)] = [("0x%x" % a, "")]
            continue
        p = subprocess.run([sym, "--obj=" + mod, "--demangle", "--functions=short", "--basenames"], input="".join("0x%x\n" % a for a in addrs),
                           capture_output=True, text=True)
        blocks = p.stdout.split("\n\n")
        for a, blk in zip(addrs, blocks):
            lines = [l for l in blk.splitlines() if l]
            chain = []
            for i in range(0, len(lines) - 1, 2):
                fn, loc = lines[i], lines[i + 1]
                chain.append(("0x%x" % a if fn == "??" else fn, "" if loc.startswith("??") else loc))
            out[(key, a)] = chain or [("0x%x" % a, "")]
    return out


def _short(mod):
    return os.path.basename(mod) if mod else "[unmapped]"


def _is_twilight(mod):
    b = _short(mod)
    return any(b.startswith(t) for t in TWILIGHT_MODULES)


def report(prefix, top=30, focus=None):
    """The profile of every process that wrote `<prefix>.<pid>.prof` as text. `focus`: a function name (substring) whose callees
    are listed with their share of the time spent in it (the one level below it in the stacks, inlined functions included), and
    the functions that call it (one level above it)."""
    procs = [Proc(p[: -len(".prof")]) for p in sorted(glob.glob(prefix + ".*.prof"))]
    procs = [p for p in procs if p.samples]
    if not procs:
        return "no samples under %s.*.prof (is TWILIGHT_PROFILE honoured by this build? rebuild the libraries)" % prefix
    lines = []
    # locate every frame once
    located = []  # per proc: list of (tid, weight ns, [(module, addr)])
    need = set()
    for p in procs:
        rows = []
        for tid, w, ips in p.samples:
            # The outer frames are return addresses: the instruction after the call, which can belong to the next statement (a
            # call that ends a scope returns into the drops of that scope). One byte back is inside the call instruction.
            fr = [p.locate(ip if i == 0 else ip - 1) for i, ip in enumerate(ips)]
            rows.append((tid, w, fr))
            need.update(f for f in fr if f[0])
        located.append(rows)
    sy = symbolize(need, prefix + ".libs")

    for p, rows in zip(procs, located):
        total = sum(w for _, w, _ in rows) or 1
        comm = collections.Counter()
        mods = collections.Counter()
        selff = collections.Counter()
        incl = collections.Counter()
        files = collections.Counter()
        thr = collections.Counter()
        children = collections.Counter()
        parents = collections.Counter()
        focus_total = 0
        for tid, w, fr in rows:
            thr[p.threads.get(tid, "tid %d" % tid)] += w
            if not fr:
                continue
            leaf_mod, leaf_addr = fr[0]
            mods[_short(leaf_mod)] += w
            fn, loc = sy.get(fr[0], [("0x%x" % leaf_addr, "")])[0]
            selff[(_short(leaf_mod), fn)] += w
            if loc:
                files[loc.rsplit(":", 2)[0] if loc.count(":") >= 2 else loc] += w
            seen = set()
            chain = []  # (module, function) innermost first, inlined functions included
            for mod, addr in fr:
                if not mod or not _is_twilight(mod):
                    chain.append((_short(mod), "(%s)" % _short(mod)))
                    continue
                for f, _ in sy.get((mod, addr), [("?", "")]):
                    key = (_short(mod), f)
                    chain.append(key)
                    if key not in seen:
                        seen.add(key)
                        incl[key] += w
            if focus:
                at = next((i for i, (_m, f) in enumerate(chain) if focus in f), None)
                if at is not None:
                    focus_total += w
                    children[chain[at - 1] if at > 0 else ("", "(self)")] += w
                    parents[chain[at + 1] if at + 1 < len(chain) else ("", "(thread start)")] += w
        cmd = ""
        try:
            with open("/proc/%d/cmdline" % p.pid, "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode("utf-8", "replace")[:100]
        except OSError:
            pass
        lines.append("=== process %d: %d samples, %.2f s of CPU time%s" % (p.pid, len(rows), total * 1e-9, "  " + cmd if cmd else ""))
        lines.append("-- self time by module")
        for k, v in mods.most_common(12):
            lines.append("  %5.1f%%  %s" % (100.0 * v / total, k))
        lines.append("-- hottest functions (self)")
        for (m, f), v in selff.most_common(top):
            lines.append("  %5.1f%%  %-20s %s" % (100.0 * v / total, m[:20], f[:110]))
        lines.append("-- Twilight functions including their callees (inclusive)")
        for (m, f), v in incl.most_common(top):
            lines.append("  %5.1f%%  %-20s %s" % (100.0 * v / total, m[:20], f[:110]))
        if focus:
            lines.append("-- callees of '%s' (%.1f%% of the process; shares are of that time)" % (focus, 100.0 * focus_total / total))
            for (m, f), v in children.most_common(top):
                lines.append("  %5.1f%%  %-20s %s" % (100.0 * v / max(focus_total, 1), m[:20], f[:110]))
        if focus:
            lines.append("-- callers of '%s' (shares are of that time)" % focus)
            for (m, f), v in parents.most_common(top):
                lines.append("  %5.1f%%  %-20s %s" % (100.0 * v / max(focus_total, 1), m[:20], f[:110]))
        lines.append("-- hottest source lines' files (self)")
        for k, v in files.most_common(12):
            lines.append("  %5.1f%%  %s" % (100.0 * v / total, k))
        lines.append("-- threads")
        for k, v in thr.most_common(8):
            lines.append("  %5.1f%%  %s" % (100.0 * v / total, k))
        lines.append("")
    return "\n".join(lines)


def tool_wrapper(tool, prefix):
    """The command prefix of --tool callgrind|perf, or None when the tool is not installed here."""
    exe = find_tool("valgrind" if tool == "callgrind" else "perf")
    if not exe:
        return None
    if tool == "callgrind":
        return [exe, "--tool=callgrind", "--trace-children=yes", "--callgrind-out-file=%s.%%p.cg" % prefix]
    return [exe, "record", "-F", "999", "-g", "-o", prefix + ".perf.data", "--"]
