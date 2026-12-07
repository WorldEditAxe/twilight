#!/bin/bash
cd ~/rr12
echo "== build $(date -u +%FT%TZ)"
timeout 3000 systemd-run --user --scope -q --slice=builds.slice taskset -c 0,1,12-23 bash build.sh > build.log 2>&1 || { echo "== BUILD-FAIL"; exit 1; }
grep -E "^test result|FAILED|panicked" unit-tests.log | grep -v " 0 failed" ; echo "== unit $(grep -c "^test result: ok" unit-tests.log) ok"
bash full.sh
