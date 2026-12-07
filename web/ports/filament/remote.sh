#!/bin/bash
# Runs build.sh on a build server and copies its output back into static/ports/filament/.
#
#   BUILD_HOST=agent@192.168.0.5 ./remote.sh
#
# The server needs git, cmake, clang, python3 and curl. Every heavy command is pinned with PIN (the build server's
# i7-13700KF mis-executes on some of its performance cores: only CPUs 0-1 and 12-23 are trusted) and runs in the
# memory-capped user slice builds.slice. HOST_LIBCXX points at a libc++ for the host tools (Ubuntu's libc++-21-dev
# and libc++abi-21-dev unpacked with dpkg -x, as the server has no libc++ installed).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
HOST=${BUILD_HOST:-agent@192.168.0.5}
REMOTE_DIR=${REMOTE_DIR:-fil}
PIN=${PIN:-taskset -c 0,1,12-23}
HOST_LIBCXX=${HOST_LIBCXX:-\$HOME/fil/libcxx/usr/lib/llvm-21}

tar -C "$HERE/.." --exclude=filament/.work -cf - filament | ssh "$HOST" "mkdir -p $REMOTE_DIR/port && tar -xf - -C $REMOTE_DIR/port"
ssh "$HOST" "cd $REMOTE_DIR && systemd-run --user --scope --slice=builds.slice -q \
  env PIN='$PIN' JOBS=14 HOST_LIBCXX=$HOST_LIBCXX WORK=\$HOME/$REMOTE_DIR/work OUT=\$HOME/$REMOTE_DIR/work/out \
  bash port/filament/build.sh"
OUT=$HERE/../../static/ports/filament
mkdir -p "$OUT"
ssh "$HOST" "tar -C $REMOTE_DIR/work/out -cf - ." | tar -xf - -C "$OUT"
echo "copied into $OUT"
