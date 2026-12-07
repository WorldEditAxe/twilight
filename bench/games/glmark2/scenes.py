#!/usr/bin/env python3
"""scenes.py RESULT_DIR [RESULT_DIR ...] | scenes.py --prefix RAW_PREFIX [...]: the frame rate of every glmark2 scene of twb runs.

A twb run of games/glmark2 is one continuous run of all the scenes of mod/scenes.txt, and its table row is the aggregate. The
probe's frame times (raw/glmark2-gl-<target>-<k>.frames) and the GLX shim's marks (the same prefix, .marks: glmark2 makes one GLX
context per scene, and the shim writes the swap count at every context creation) cut the run into scenes. Per scene: the frames
from its second to its last (the first one holds the scene's set-up: shaders, textures, models), the average frame rate and the
p99 frame time. With a native and a Twilight run in the directories, the overhead per scene (native fps / Twilight fps).

With several runs of a target in the directories (-n 2), the fps of a scene is the mean over them.

Run it with the system Python (standard library only): python3 -I games/glmark2/scenes.py results/<run>
"""
import glob
import os
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def scene_list():
    names = []
    with open(os.path.join(HERE, "mod", "scenes.txt")) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(":")
            opts = [p for p in parts[1:] if not p.startswith("nframes=")]
            names.append(parts[0] + (" " + ":".join(opts) if opts else ""))
    return names


def read_frames(path):
    with open(path, "rb") as f:
        data = f.read()
    return list(struct.unpack("<%dQ" % (len(data) // 8), data[: len(data) // 8 * 8]))


def read_marks(path):
    marks = []
    try:
        with open(path) as f:
            for line in f:
                p = line.split()
                if len(p) == 3 and p[0] == "ctx":
                    marks.append(int(p[1]))
    except OSError:
        pass
    return marks


def per_scene(prefix, names):
    """[(name, frames, fps, p99_ms)] for the run with the probe's output at `prefix`; None for a scene that has no frames."""
    stamps = read_frames(prefix + ".frames")
    marks = read_marks(prefix + ".marks")
    # one context per scene: the last len(names) context creations are the scenes (glmark2 may make one before them)
    if len(marks) < len(names):
        print("  %s: %d context marks for %d scenes (a scene did not start?)" % (os.path.basename(prefix), len(marks), len(names)), file=sys.stderr)
    starts = marks[-len(names):] if len(marks) >= len(names) else marks
    rows = []
    for i, name in enumerate(names):
        if i >= len(starts):
            rows.append((name, 0, None, None))
            continue
        a = starts[i]
        b = starts[i + 1] if i + 1 < len(starts) else len(stamps)
        b = min(b, len(stamps))
        if b - a < 3:
            rows.append((name, max(0, b - a), None, None))
            continue
        # frames a+1 .. b-1 (frame k took stamps[k] - stamps[k - 1]; frame a includes the scene's set-up)
        ft = [(stamps[k] - stamps[k - 1]) / 1e6 for k in range(a + 1, b)]
        total = sum(ft)
        srt = sorted(ft)
        rows.append((name, len(ft), 1000.0 * len(ft) / total, srt[min(len(srt) - 1, int(len(srt) * 0.99))]))
    return rows


def prefixes(arg):
    if arg.endswith(".frames"):
        return [arg[: -len(".frames")]]
    return sorted(p[: -len(".frames")] for p in glob.glob(os.path.join(arg, "raw", "glmark2-*.frames")) if "-prime" not in p)


def label(prefix):
    m = re.match(r"glmark2-(gl|vk)-(.*)-(\d+)$", os.path.basename(prefix))
    return m.group(2) if m else os.path.basename(prefix)


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    names = scene_list()
    collected = {}
    for arg in argv:
        for p in prefixes(arg):
            collected.setdefault(label(p), []).append(per_scene(p, names))
    # several runs of one target (-n 2): the mean fps of the scene over the runs
    runs = {}
    for l, reps in collected.items():
        rows = []
        for i, name in enumerate(names):
            got = [r[i] for r in reps if r[i][2]]
            if got:
                rows.append((name, got[0][1], sum(g[2] for g in got) / len(got), max(g[3] for g in got)))
            else:
                rows.append((name, 0, None, None))
        runs[l] = rows
        if len(reps) > 1:
            print("%s: mean of %d runs" % (l, len(reps)))
    if not runs:
        print("no glmark2 runs in", argv)
        return 1
    labels = list(runs)
    native = next((l for l in labels if l == "native"), None)
    twl = [l for l in labels if l.startswith("twilight")]
    head = "%-4s %-58s" % ("#", "scene") + "".join("%-20s" % (l + " fps") for l in labels)
    if native and twl:
        head += "".join("%-14s" % ("overhead " + l.replace("twilight-", "tw-")) for l in twl)
    print(head)
    print("-" * len(head))
    for i, name in enumerate(names):
        row = "%-4d %-58s" % (i, name[:58])
        for l in labels:
            fps = runs[l][i][2]
            row += "%-20s" % ("%.1f" % fps if fps else "-")
        if native and twl:
            nf = runs[native][i][2]
            for l in twl:
                tf = runs[l][i][2]
                row += "%-14s" % ("%.2f" % (nf / tf) if nf and tf else "-")
        print(row)
    # aggregate over the scenes that are real ones (not the 'clear' padding scenes): total frames / total time. (Not twb's row: that
    # one is the frames of the whole window over the whole time, with each scene's set-up frame and the context switches inside.)
    print()
    for l in labels:
        fr = t = 0.0
        for (name, n, fps, _), nm in zip(runs[l], names):
            if fps and not nm.startswith("clear"):
                fr += n
                t += n / fps
        print("%-16s aggregate over the scenes: %.1f fps (%d frames)" % (l, fr / t if t else 0, fr))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
