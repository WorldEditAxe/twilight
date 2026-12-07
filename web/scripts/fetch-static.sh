#!/usr/bin/env bash
# Fills static/ with the site's statically served files from WorldEditAxe/twilight-data, where they live (this repository
# holds no data): the thumbnails (thumbs/), robots.txt, _headers, the ports' licence texts (ports/<name>/*.txt) and, unless
# --no-stores, the ports' game data (ports/<name>/store/, about 860 MB).
#
#   scripts/fetch-static.sh [--no-stores] [REPO_URL_OR_PATH]
#
# A port rebuilt with ports/<name>/build.sh writes its store into static/ports/<name>/ itself; copy that store into
# twilight-data to publish it.
set -euo pipefail
cd "$(dirname "$0")/.."
STORES=1
if [ "${1:-}" = --no-stores ]; then STORES=0; shift; fi
SRC="${1:-https://github.com/WorldEditAxe/twilight-data.git}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
git clone -q --depth 1 --filter=blob:none --sparse "$SRC" "$TMP/data"
if [ "$STORES" = 1 ]; then
	git -C "$TMP/data" sparse-checkout set --no-cone '/thumbs/' '/robots.txt' '/_headers' '/ports/'
else
	git -C "$TMP/data" sparse-checkout set --no-cone '/thumbs/' '/robots.txt' '/_headers' '/ports/*/*.txt'
fi
mkdir -p static
rsync -a "$TMP/data/thumbs" "$TMP/data/robots.txt" "$TMP/data/_headers" static/
rsync -a "$TMP/data/ports" static/
echo "static/: $(du -sh static | cut -f1)"
