"""Paths and defaults of this machine; every one is an environment variable too."""
import glob
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOME = os.path.expanduser("~")


def env(name, default):
    return os.environ.get(name) or default


GAMES_SRC = os.path.join(ROOT, "games")
RESULTS = env("TWB_RESULTS", os.path.join(ROOT, "results"))
GAMES = env("TWB_GAMES", os.path.join(HOME, "twb-games"))
PROBE = env("TWB_PROBE", os.path.join(ROOT, "probe", "build"))

TWILIGHT_GL_LIB = env("TWILIGHT_GL_LIB", os.path.join(HOME, "gl-local", "lib"))
TWILIGHT_TARGET = env("TWILIGHT_TARGET", os.path.join(HOME, "vk-local"))
DAWN_DIR = env("DAWN_DIR", os.path.join(HOME, "browser-linux-alpine", "build", "scratch-dawn", "install"))
SDL_LIB = env("TWB_SDL_LIB", os.path.join(HOME, "vkq", "sdl2dev", "lib", "libSDL2.so"))

DISPLAY = env("TWB_DISPLAY", ":99")
LOCK = env("TWB_LOCK", "/tmp/twb-gpu.lock")
MEM_CAP = env("TWB_MEM_CAP", "6G")
# the command prefix that gives the process the GPU (the shell is not in the render group); "none" = run directly
GPU_WRAP = env("TWB_GPU_WRAP", "sudo -n -u agent -g render")
if GPU_WRAP == "none":
    GPU_WRAP = ""
# cores the game runs on ("taskset -c" list; "" = any): the build server has cores that mis-execute, see ~/.claude/BUILD-SERVER.md
TASKSET = env("TWB_TASKSET", "")
# directories appended to LD_LIBRARY_PATH of every run (the NVIDIA userspace of the build server)
EXTRA_LD = env("TWB_EXTRA_LD", "")


def host_icd():
    """The host Vulkan driver the native target and Twilight both end on."""
    explicit = os.environ.get("TWB_HOST_ICD")
    if explicit:
        return explicit
    for pat in ("radeon_icd*.json", "nvidia_icd*.json", "intel_icd*.json"):
        found = sorted(glob.glob("/usr/share/vulkan/icd.d/" + pat))
        if found:
            return found[0]
    found = sorted(glob.glob("/usr/share/vulkan/icd.d/*.json"))
    return found[0] if found else ""


CONFORMANCE = ("full", "fast", "unsafe")

# The build server (CTS and piglit run there: 24 cores; the workstation has one GPU and 8 GB)
SERVER = env("CTS_HOST", "agent@192.168.0.5")
SERVER_ASKPASS = env("SSH_ASKPASS", os.path.join(HOME, "fxw-askpass.sh"))
CTS_SCRIPTS = os.path.join(os.path.dirname(ROOT), "vulkan", "cts")
PIGLIT_SCRIPT = env("TWB_PIGLIT_SCRIPT", "~/tw-tools/suite-fast.sh")   # on the server: suite-fast.sh TREE OUT piglit [args]
