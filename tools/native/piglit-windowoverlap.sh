#!/bin/sh
# Build the corrected GLUT windowoverlap test into PIGLIT_UTIL_LIB's overlay.
# Usage: PIGLIT_BUILD=<build> tools/native/piglit-windowoverlap.sh <out-dir>
set -eu
OUT=$(realpath -m "$1")
PIGLIT_BUILD=${PIGLIT_BUILD:-$HOME/piglit/build}
[ -z "${WRAP+x}" ] && [ -x "$HOME/hosttools/enter" ] && WRAP=$HOME/hosttools/enter
WRAP=${WRAP:-}
BUILD=$(dirname "$(dirname "$(readlink -f "$PIGLIT_BUILD/bin/windowoverlap")")")
mkdir -p "$OUT"
$WRAP python3 - "$BUILD" "$OUT" <<'PY'
import json, pathlib, shlex, subprocess, sys
build, out = map(pathlib.Path, sys.argv[1:])
entry = next(e for e in json.load(open(build / 'compile_commands.json'))
             if e['file'].endswith('/windowoverlap.c'))
source = pathlib.Path(entry['file']).read_text()
old = 'if (argc == 2 && !strcmp(argv[1], "-auto"))\n\t\tAutomatic = 1;'
mode = 'glutInitDisplayMode(PIGLIT_GL_VISUAL_RGB);'
if old not in source or mode not in source:
    raise SystemExit('Unexpected windowoverlap source; review upstream fixes')
source = source.replace(old, 'for (int i = 1; i < argc; i++)\n\t\tif (!strcmp(argv[i], "-auto"))\n\t\t\tAutomatic = 1;')
source = source.replace(mode, 'glutInitDisplayMode(GLUT_RGB);')
patched = out / 'windowoverlap.c'
patched.write_text(source)
obj = out / 'windowoverlap.o'
args = shlex.split(entry['command'])
args[args.index('-o') + 1] = str(obj)
args[args.index('-c') + 1] = str(patched)
subprocess.run(args, cwd=entry['directory'], check=True)
subprocess.run(['cc', str(obj), '-o', str(out / 'windowoverlap'),
                '-L' + str(build / 'lib'), '-Wl,-rpath,' + str(build / 'lib'),
                '-lpiglitutil_gl', '-lpiglitutil', '-lglut', '-lGL', '-lX11',
                '-lm', '-ldl', '-lrt', '-lpng', '-lz'], check=True)
PY
