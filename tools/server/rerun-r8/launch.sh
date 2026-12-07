#!/bin/sh
# phase 1 (as r7): tools/run-suites.mjs: KHR-GL46 (7 jobs) then Piglit core+compat (pool 6, -j 6); WebGL dEQP-GLES3 + conformance2 (3 jobs) alongside
export TMPDIR=$HOME/rerun-r8/tmp
cd ~/baseline/cb84dcf/repo
exec systemd-run --user --slice=builds.slice --scope -q --setenv=TMPDIR=$TMPDIR taskset -c 0,1,12-23 ~/wgpu2ogl-cts/bin/node tools/run-suites.mjs --out ~/rerun-r8/full --suites khr,piglit,webgl --mem-budget-gb 19 --khr-jobs 7 --glcts ~/baseline/cb84dcf/glcts/glcts --cts ~/rerun-r2/cts --piglit-pool 6 --piglit-jobs 6 --webgl-jobs 3 --shim-lib ~/baseline/cb84dcf/shim
