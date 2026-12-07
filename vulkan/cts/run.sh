#!/usr/bin/env bash
# Runs deqp-vk against the emulator's ICD. Results (TestResults.qpa, deqp.log, summary.txt) go to $CTS_RESULTS/<name>.
#   ./run.sh <name> <case pattern or caselist file> [extra deqp-vk arguments]
#   ./run.sh smoke 'dEQP-VK.api.smoke.*'
#   ./run.sh api-1.2 ~/vkcts/external/vulkancts/mustpass/1.2.*/vk-default/api.txt
set -euo pipefail
. "$(dirname "$0")/env.sh"
name=${1:?name}; cases=${2:?case pattern or file}; shift 2
out=${CTS_RESULTS:-$HOME/vkcts-results}/$name
mkdir -p "$out"
rm -f "$out/TestResults.qpa"
use_icd
if [ -f "$cases" ]; then sel=(--deqp-caselist-file="$cases"); else sel=(--deqp-case="$cases"); fi
cd "$CTS_BUILD/external/vulkancts/modules/vulkan"
capped ./deqp-vk "${sel[@]}" --deqp-log-filename="$out/TestResults.qpa" --deqp-log-images=${LOG_IMAGES:-disable} --deqp-log-shader-sources=${LOG_SHADERS:-disable} \
    --deqp-shadercache=enable --deqp-shadercache-filename="$out/shadercache.bin" "$@" 2>&1 | tee "$out/deqp.log" || true
python3 - "$out/TestResults.qpa" > "$out/summary.txt" <<'PY'
import re, sys, collections
c = collections.Counter(); bad = []
for m in re.finditer(r'<TestCaseResult CasePath="([^"]+)".*?<Result StatusCode="([^"]+)"', open(sys.argv[1], errors="replace").read(), re.S):
    c[m.group(2)] += 1
    if m.group(2) not in ("Pass", "NotSupported", "QualityWarning", "CompatibilityWarning"): bad.append((m.group(2), m.group(1)))
print(dict(c)); [print(*b) for b in bad[:400]]
PY
head -1 "$out/summary.txt"
