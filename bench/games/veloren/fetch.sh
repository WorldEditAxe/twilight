#!/bin/bash
# fetch.sh [DEST]: download the Veloren weekly build 2026-10-21 (official release asset of github.com/veloren/veloren, tag "weekly"),
# verify its sha256 (the digest GitHub shows for the asset) and unpack it into DEST. The zip holds veloren-voxygen (client),
# veloren-server-cli and assets/; nothing from the download is run here. The zip is read with python3 -I (zipfile), the executable
# bits are restored from the zip's own attributes. Idempotent: when DEST/.twb-fetched exists nothing is done. The zip is kept in
# DEST.download (resumable) and removed after the unpack unless TWB_KEEP_DOWNLOAD=1.
set -eu
DEST=${1:-${TWB_GAMES:-/home/agent/twb-games}/veloren}
NAME=weekly-linux-x86_64-2026-10-21T11_29.zip
URL=https://github.com/veloren/veloren/releases/download/weekly/$NAME
SHA256=ad6ad879d6f680a06b0c270c74ecbeea74f20dbd49fc84ac2195a0d15916b16e
[ -e "$DEST/.twb-fetched" ] && { echo "fetch: $DEST is already fetched"; exit 0; }
mkdir -p "$(dirname "$DEST")"
dl=$DEST.download; mkdir -p "$dl"; f=$dl/$NAME
check() { [ -s "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$SHA256" ]; }
if ! check; then
  for try in 1 2 3 4 5; do
    curl -fsSL --retry 5 --retry-all-errors --connect-timeout 30 -C - -o "$f" "$URL" && break
    echo "fetch: download failed (try $try)" >&2; sleep 5
  done
  got=$(sha256sum "$f" | cut -d' ' -f1)
  [ "$got" = "$SHA256" ] || { echo "fetch: sha256 mismatch: got $got, want $SHA256" >&2; exit 1; }
fi
rm -rf "$DEST"; mkdir -p "$DEST"
python3 -I - "$f" "$DEST" <<'PY'
import os, sys, zipfile
src, dest = sys.argv[1], os.path.realpath(sys.argv[2])
with zipfile.ZipFile(src) as z:
    for i in z.infolist():
        target = os.path.realpath(os.path.join(dest, i.filename))
        if not target.startswith(dest + os.sep):
            raise SystemExit("unsafe path in the zip: " + i.filename)
        if i.is_dir():
            os.makedirs(target, exist_ok=True)
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with z.open(i) as r, open(target, "wb") as w:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                w.write(b)
        os.chmod(target, 0o755 if (i.external_attr >> 16) & 0o111 else 0o644)
PY
[ -x "$DEST/veloren-voxygen" ] && [ -x "$DEST/veloren-server-cli" ] || { echo "fetch: no veloren-voxygen / veloren-server-cli in the zip" >&2; exit 1; }
[ "${TWB_KEEP_DOWNLOAD:-0}" = 1 ] || rm -rf "$dl"
date -u +%FT%TZ > "$DEST/.twb-fetched"
echo "fetch: Veloren weekly 2026-10-21 unpacked in $DEST"
