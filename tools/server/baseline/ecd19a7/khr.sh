#!/bin/bash
# khr.sh <tree> <outdir> <groups> [glcts] [jobs]: KHR-GL46 groups through tools/glcts/run.mjs of <tree>
# (foreground; launch with setsid nohup). Default glcts: ~/baseline/ecd19a7/glcts/glcts.
T=$1; OUT=$2; G=$3; B=${4:-$HOME/baseline/ecd19a7/glcts/glcts}; J=${5:-2}
cd $T || exit 1
. ~/wgpu2ogl-cts/nvenv.sh
rm -rf "$OUT"
systemd-run --user --slice=builds.slice --scope -q ~/wgpu2ogl-cts/bin/node --max-old-space-size=2048 tools/glcts/run.mjs \
  --glcts $B --cts ~/rerun-r2/cts --groups "$G" \
  --out "$OUT" --jobs $J --taskset 0,1,12-23 > "$OUT.log" 2>&1 < /dev/null
echo KHR-DONE >> "$OUT.log"
