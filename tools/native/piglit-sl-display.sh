#!/bin/sh
# Builds <out-dir>/libpiglitutil_{gl,gles1,gles2,gles3}.so.0 for the APIs enabled in an existing Piglit build, with the
# surfaceless EGL platform running tests that require a displayed window (config.requires_displayed_window:
# read-front, drawbuffer-modes, masked-clear, gl30basic, swapbuffers-behavior, front-invalidate-back, fbo-sys-blit,
# ...) the way Piglit's GBM platform does: the display callback runs once and its result is reported. Stock Piglit's
# surfaceless event loop is empty, so these tests abort without running.
#
# Usage: tools/native/piglit-sl-display.sh <out-dir>     (then: PIGLIT_UTIL_LIB=<out-dir> tools/native/piglit-run.sh ...)
# Environment: PIGLIT_SRC [~/piglit/piglit-main], PIGLIT_BUILD [~/piglit/build], WRAP [~/hosttools/enter if present].
# Only piglit_sl_framework.c is recompiled; the library is relinked from the build's other objects (the tests load
# it through LD_LIBRARY_PATH, ahead of their RUNPATH).
#
# It also builds <out-dir>/texelFetch, Piglit's texelFetch test with a fix for multisample samplers at high sample
# counts (piglit-run.sh puts it in place of the build's bin/texelFetch): the test draws one row of (height + 1)
# pixels per sample into its 900x600 window, but checks that the rows fit using `miplevels` before
# compute_miplevel_info() sets it (0 on the first size), so at 32 samples with the default height 32 the probes of
# samples >= 18 land outside the window (arb_texture_multisample texelfetch@32-*). The fixed test checks with the
# sample count and lowers the texture height until every sample row fits (17 at 32 samples); other sample counts
# and samplers are unchanged.
set -e
OUT=$(realpath -m "$1")
PIGLIT_SRC=${PIGLIT_SRC:-$HOME/piglit/piglit-main}
PIGLIT_BUILD=${PIGLIT_BUILD:-$HOME/piglit/build}
[ -z "${WRAP+x}" ] && [ -x "$HOME/hosttools/enter" ] && WRAP=$HOME/hosttools/enter
mkdir -p "$OUT"
SRC=$PIGLIT_SRC/tests/util/piglit-framework-gl/piglit_sl_framework.c
node - "$SRC" "$OUT/piglit_sl_framework.c" <<'EOF'
const fs = require('fs');
const [src, dst] = process.argv.slice(2);
const s = fs.readFileSync(src, 'utf8');
const empty = /enter_event_loop\(struct piglit_winsys_framework \*winsys_fw\)\s*\{\s*\}/;
if (!empty.test(s)) { console.error('piglit_sl_framework.c: empty enter_event_loop not found'); process.exit(1); }
fs.writeFileSync(dst, s.replace(empty, `enter_event_loop(struct piglit_winsys_framework *winsys_fw)
{
	/* twilight: as on GBM, tests requiring a displayed window run once. */
	const struct piglit_gl_test_config *test_config = winsys_fw->wfl_fw.gl_fw.test_config;
	enum piglit_result result = PIGLIT_PASS;
	if (test_config->display)
		result = test_config->display();
	piglit_report_result(result);
}`).replace('#include "piglit_sl_framework.h"', `#include "${src.replace(/[^/]*$/, '')}piglit_sl_framework.h"`));
EOF
cd "$PIGLIT_BUILD"
for api in gl gles1 gles2 gles3; do
LIB=libpiglitutil_$api.so.0
[ -f "lib/$LIB" ] || continue
OBJ=target_api/$api/tests/util/CMakeFiles/piglitutil_$api.dir/piglit-framework-gl/piglit_sl_framework.c.o
PATCH_OBJ=$OUT/piglit_sl_framework_$api.c.o
# Compile command of the original object (compile_commands.json), with our source and object.
CC_CMD=$(node -e '
const [db, obj, src, out] = process.argv.slice(1);
const e = JSON.parse(require("fs").readFileSync(db, "utf8")).find((x) => (x.output ?? "").endsWith(obj));
if (!e) process.exit(1);
console.log(`cd ${e.directory} && ` + e.command.replace(/ -MD\b/g, "").replace(/ -M[TF] \S+/g, "").replace(/ -o \S+/, ` -o ${out}`).replace(e.file, src));
' compile_commands.json "$OBJ" "$OUT/piglit_sl_framework.c" "$PATCH_OBJ")
$WRAP sh -c "$CC_CMD"
# Link command of the library, with our object and output.
LINK=$($WRAP ninja -t commands "lib/$LIB" | tail -1)
LINK=$(printf '%s' "$LINK" | sed -e "s# $OBJ # $PATCH_OBJ #" -e "s# -o lib/$LIB # -o $OUT/$LIB #")
case "$LINK" in *"$PATCH_OBJ"*"$OUT/$LIB"*|*"$OUT/$LIB"*"$PATCH_OBJ"*) ;; *) echo "unexpected link command: $LINK" >&2; exit 1 ;; esac
$WRAP sh -c "$LINK"
ln -sf "$LIB" "$OUT/libpiglitutil_$api.so"
echo "built $OUT/$LIB"
done

# texelFetch with the sample row check fixed (see above).
TF_SRC=$PIGLIT_SRC/tests/texturing/shaders/texelFetch.c
TF_OBJ=target_api/gl/tests/texturing/shaders/CMakeFiles/texelFetch.dir/texelFetch.c.o
node - "$TF_SRC" "$OUT/texelFetch.c" <<'EOF'
const fs = require('fs');
const [src, dst] = process.argv.slice(2);
const dir = src.replace(/[^/]*$/, '');
let s = fs.readFileSync(src, 'utf8');
const check = 'if ((has_samples() && 5 + (y+1) * miplevels >= piglit_height) ||';
const loop = '\tfor (x = minx; x <= maxx; x++) {\n\t\tfor (y = miny; y <= maxy; y++) {';
if (!s.includes(check) || !s.includes(loop)) { console.error('texelFetch.c: sample row check not found'); process.exit(1); }
s = s.replace(check, 'if ((has_samples() && 5 + (y+1) * sample_count >= piglit_height) ||').replace(loop, `\t/* twilight: one row of (height + 1) pixels per sample must fit the window. */
\tif (has_samples() && sample_count > 0 && 5 + (maxy + 1) * sample_count >= piglit_height) {
\t\tmaxy = (piglit_height - 6) / sample_count - 1;
\t\tif (miny > maxy)
\t\t\tminy = maxy;
\t}

${loop}`);
// Includes relative to the original directory.
s = s.replace(/#include "([^"/]*\.h)"/g, (m, h) => (fs.existsSync(dir + h) ? `#include "${dir}${h}"` : m));
fs.writeFileSync(dst, s);
EOF
TF_CMD=$(node -e '
const [db, obj, src, out] = process.argv.slice(1);
const e = JSON.parse(require("fs").readFileSync(db, "utf8")).find((x) => (x.output ?? "").endsWith(obj));
if (!e) process.exit(1);
console.log(`cd ${e.directory} && ` + e.command.replace(/ -MD\b/g, "").replace(/ -M[TF] \S+/g, "").replace(/ -o \S+/, ` -o ${out}`).replace(e.file, src));
' compile_commands.json "$TF_OBJ" "$OUT/texelFetch.c" "$OUT/texelFetch.c.o")
$WRAP sh -c "$TF_CMD"
TF_LINK=$($WRAP ninja -t commands bin/texelFetch | tail -1)
TF_LINK=$(printf '%s' "$TF_LINK" | sed -e "s# $TF_OBJ # $OUT/texelFetch.c.o #" -e "s# -o bin/texelFetch # -o $OUT/texelFetch #")
case "$TF_LINK" in *"$OUT/texelFetch.c.o"*) ;; *) echo "unexpected link command: $TF_LINK" >&2; exit 1 ;; esac
case "$TF_LINK" in *"-o $OUT/texelFetch "*) ;; *) echo "unexpected link command: $TF_LINK" >&2; exit 1 ;; esac
$WRAP sh -c "$TF_LINK"
echo "built $OUT/texelFetch"
