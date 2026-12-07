#!/bin/bash
# fetch.sh DEST: links the vkQuake build and data that exist on this machine (TWB_VKQ, default /home/agent/vkq)
set -eu
dest=$1
q=${TWB_VKQ:-/home/agent/vkq}
bin=$q/src-vkquake/vkQuake-master/Quake/vkquake
[ -x "$bin" ] && [ -d "$q/data/id1" ] || { echo "no vkQuake build / data under $q" >&2; exit 1; }
ln -sfn "$bin" "$dest/vkquake"
ln -sfn "$q/data" "$dest/data"
