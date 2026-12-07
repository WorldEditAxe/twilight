"""The environment of a run: native driver or Twilight, OpenGL or Vulkan, a conformance level."""
import os
import shlex

from . import config


def dawn_cache_dir():
    """Dawn's cache of compiled pipelines (games that move HOME or XDG_CACHE_HOME into their run's directory would lose it)."""
    return os.environ.get("TWILIGHT_DAWN_CACHE_DIR") or os.path.join(config.HOME, ".cache", "twilight", "dawn")


class Target:
    def __init__(self, name, api, conformance="full"):
        if name not in ("native", "twilight"):
            raise ValueError("target must be native or twilight, not %r" % name)
        if api not in ("gl", "vk"):
            raise ValueError("api must be gl or vk, not %r" % api)
        self.name, self.api, self.conformance = name, api, conformance

    @property
    def label(self):
        # native ignores the conformance level: one native run serves all of them
        return self.name if self.name == "native" else "%s-%s" % (self.name, self.conformance)

    def env(self, probe=None, headless=True):
        """The variables of the run (the probe: dict of TWB_* settings, None for no probe)."""
        e = {
            "XDG_RUNTIME_DIR": "/tmp",
            "SDL_AUDIODRIVER": "dummy",
            "DISPLAY": config.DISPLAY,
            "vblank_mode": "0",
            "TWB_TARGET": self.name,
            "TWB_API": self.api,
            "TWB_CONFORMANCE": self.conformance,
        }
        icd = config.host_icd()
        if self.api == "gl":
            e["SDL_VIDEODRIVER"] = "offscreen"
            if self.name == "twilight":
                # (Libraries built on the build server find Dawn through the rpath of that machine: its directory here is searched too.)
                e["LD_LIBRARY_PATH"] = config.TWILIGHT_GL_LIB + ":" + os.path.join(config.DAWN_DIR, "lib")
                if icd:
                    e["TWILIGHT_VK_HOST_DRIVERS"] = icd
        else:
            if self.name == "native":
                e["VK_DRIVER_FILES"] = e["VK_ICD_FILENAMES"] = icd
            else:
                tw = os.path.join(config.TWILIGHT_TARGET, "twilight_icd.json")
                e["VK_DRIVER_FILES"] = e["VK_ICD_FILENAMES"] = tw
                e["LD_LIBRARY_PATH"] = os.path.join(config.DAWN_DIR, "lib")
                e["VK_TWILIGHT_DESCRIPTOR_INDEXING"] = "1"
                if icd:
                    e["TWILIGHT_VK_HOST_DRIVERS"] = icd
        if self.name == "twilight":
            e["TWILIGHT_CONFORMANCE"] = self.conformance
            e["TWILIGHT_DAWN_CACHE_DIR"] = dawn_cache_dir()
        if config.EXTRA_LD:
            e["LD_LIBRARY_PATH"] = ":".join(x for x in (e.get("LD_LIBRARY_PATH"), os.environ.get("LD_LIBRARY_PATH"), config.EXTRA_LD) if x)
        if probe is not None:
            e.update({k: str(v) for k, v in probe.items()})
            if self.api == "gl":
                e["LD_PRELOAD"] = os.path.join(config.PROBE, "libtwprobe.so")
            else:
                e["VK_LAYER_PATH"] = e["VK_ADD_LAYER_PATH"] = config.PROBE
                e["VK_INSTANCE_LAYERS"] = "VK_LAYER_TWB_probe"
                if headless:
                    e["TWB_HEADLESS"] = "1"
        return e

    @staticmethod
    def gpu_prefix():
        prefix = shlex.split(config.GPU_WRAP) if config.GPU_WRAP else []
        if config.TASKSET:
            prefix += ["taskset", "-c", config.TASKSET]
        return prefix

    def command(self, argv, extra_env=None, probe=None, headless=True):
        """argv wrapped to run on the GPU with this target's environment (env goes after sudo, which resets it)."""
        e = self.env(probe, headless)
        if extra_env:
            e.update(extra_env)
        envargs = ["%s=%s" % (k, v) for k, v in e.items()]
        return self.gpu_prefix() + ["env"] + envargs + list(argv)
