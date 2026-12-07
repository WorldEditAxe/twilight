#!/usr/bin/env bash
# Runs on the workstation: syncs the sources, rebuilds the driver on the server and runs the given CTS case patterns,
# printing each case's result and, for failures, deqp's own explanation.
#   SSH_ASKPASS=$HOME/fxw-askpass.sh SSH_ASKPASS_REQUIRE=force ./try.sh 'dEQP-VK.api.buffer_view.*' [more patterns]
# RUN_ENV="A=1 B=2" is the driver's environment (default VK_TWILIGHT_DEBUG=1: the passing cases WebGPU rejected something in are listed after the
# results, see hidden.py; RUN_ENV= turns that off).
# TRY_NAME=<name> keeps another run's results apart (~/vkcts-results/<name>, ~/vkcts-<name>.out); CTS_TREE and VK_LOCAL as in sync.sh.
set -euo pipefail
here=$(dirname "$0")
host=${CTS_HOST:-agent@192.168.0.5}
[ -n "${NO_SYNC:-}" ] || "$here/sync.sh"
cases=$(IFS=,; echo "$*")
name=${TRY_NAME:-try}
ssh -o PreferredAuthentications=password -o PubkeyAuthentication=no "$host" "cd ~/vkcts-scripts && export CTS_TREE=${CTS_TREE:-vk-emulator} && ${NO_BUILD:+:} ./build-icd.sh 2>&1 | grep -E '^(error|warning: unused)|error\\[' -A6 | head -60; env ${RUN_ENV-VK_TWILIGHT_DEBUG=1} LOG_IMAGES=${LOG_IMAGES:-disable} ./run.sh $name '$cases' ${DEQP_ARGS:-} > ~/vkcts-$name.out 2>&1; grep -E '^  (Pass|Fail|NotSupported|QualityWarning|CompatibilityWarning|InternalError|ResourceError|Crash|Timeout)' ~/vkcts-$name.out | sed 's/ (.*//' | sort | uniq -c; python3 - <<'PY'
import re
n=0
cur=None
for line in open('/home/agent/vkcts-results/$name/TestResults.qpa', errors='replace'):
    if line.startswith('#beginTestCaseResult '): cur=line.split()[1]; buf=[]
    elif cur and line.startswith('#endTestCaseResult'):
        txt=''.join(buf)
        m=re.search(r'<Result StatusCode=\"(\\w+)\">(.*?)</Result>', txt, re.S)
        if m and m.group(1) not in ('Pass','NotSupported','QualityWarning'):
            n+=1
            if n<=${SHOW:-8}:
                msgs=re.findall(r'<Text>(.*?)</Text>', txt, re.S)
                print('---', cur.replace('dEQP-VK.',''), m.group(1), m.group(2)[:200])
                for t in msgs[-${LINES:-6}:]: print('   ', t.replace('&amp;','&').replace('&lt;','<').replace('&gt;','>')[:230])
        cur=None
    elif cur: buf.append(line)
PY"
# The cases that passed with a WebGPU error in their log (an invalid shader module makes a test and its reference both draw nothing).
if [ -z "${RUN_ENV+x}" ] || [ -n "${RUN_ENV}" ]; then
    ssh -o PreferredAuthentications=password -o PubkeyAuthentication=no "$host" "python3 -I - ~/vkcts-$name.out ${HIDDEN:-8}" < "$here/hidden.py"
fi
