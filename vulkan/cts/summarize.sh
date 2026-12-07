#!/usr/bin/env bash
# Runs on the workstation: groups the results of the last try.sh run (TestResults.qpa on the server) by the first N
# components of the case name, per status.
#   SSH_ASKPASS=$HOME/fxw-askpass.sh SSH_ASKPASS_REQUIRE=force ./summarize.sh [depth] [skip-prefix-components]
set -euo pipefail
depth=${1:-5}
host=${CTS_HOST:-agent@192.168.0.5}
ssh -o PreferredAuthentications=password -o PubkeyAuthentication=no "$host" "python3 - $depth <<'PY'
import re, sys, collections
depth = int(sys.argv[1])
c = collections.defaultdict(collections.Counter)
cur = None
for line in open('/home/agent/vkcts-results/try/TestResults.qpa', errors='replace'):
    if line.startswith('#beginTestCaseResult '): cur = line.split()[1]; buf = []
    elif cur and line.startswith('#endTestCaseResult'):
        m = re.search(r'<Result StatusCode=\"(\\w+)\"', ''.join(buf))
        c['.'.join(cur.split('.')[2:2 + depth])][m.group(1) if m else '?'] += 1
        cur = None
    elif cur: buf.append(line)
for k, v in sorted(c.items()):
    print(k, dict(v))
PY"
