# Sourced by piglit-run.sh and piglit-glx.sh for ENGINE=rust: the Rust engine runs in the test process (no pool/server;
# Dawn runs in the library's own GPU process, twilight-gpu, which inherits the test's environment), so the test
# processes need the GPU environment themselves.
# In:  RUST_LIB (directory with the Rust libGL.so.1 / libEGL.so.1 / libOpenGL.so.0 / libGLESv2.so.2), STATS,
#      PIGLIT_UTIL_LIB (optional), GPU_ENV (script to source, optional)
# Out: RUST_ENV, assignments for `env`: LD_LIBRARY_PATH=<RUST_LIB>[:<PIGLIT_UTIL_LIB>][:<the GPU env's own>] (our libraries
#      first: the GPU env's LD_LIBRARY_PATH holds NVIDIA userspace libraries that must not shadow ours), the GPU env's
#      VK_* / __EGL_* variables and TWILIGHT_STATS_DIR=$STATS (engine statistics for summarize.mjs).
[ -n "${RUST_LIB:-}" ] && [ -f "$RUST_LIB/libGL.so.1" ] || { echo "ENGINE=rust needs RUST_LIB=<dir with libGL.so.1>" >&2; exit 2; }
RUST_LIB=$(cd "$RUST_LIB" && pwd)
# Older hand-built library directories may omit GLES1. EGL and every GL API
# must resolve to the same engine; falling through to system GLES1 leaves it
# without a current context and makes Piglit dereference a null version string.
_rust_gles1=""
if [ ! -f "$RUST_LIB/libGLESv1_CM.so.1" ]; then
    _rust_gles1="$STATS/rust-gles1"
    mkdir -p "$_rust_gles1"
    ln -sf "$RUST_LIB/libGL.so.1" "$_rust_gles1/libGLESv1_CM.so.1"
    ln -sf "$RUST_LIB/libGL.so.1" "$_rust_gles1/libGLESv1_CM.so"
fi
_gpu_ld=$( [ -n "${GPU_ENV:-}" ] && . "$GPU_ENV"; printf '%s' "${LD_LIBRARY_PATH:-}")
_gpu_vars=$( [ -n "${GPU_ENV:-}" ] && . "$GPU_ENV"; env | grep -E '^(VK_|__EGL_)' | tr '\n' ' ')
RUST_ENV="LD_LIBRARY_PATH=$RUST_LIB${_rust_gles1:+:$_rust_gles1}${PIGLIT_UTIL_LIB:+:$PIGLIT_UTIL_LIB}${_gpu_ld:+:$_gpu_ld} $_gpu_vars TWILIGHT_STATS_DIR=$STATS"
unset _gpu_ld _gpu_vars _rust_gles1
