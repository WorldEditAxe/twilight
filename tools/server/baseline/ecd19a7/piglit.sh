#!/bin/sh
# piglit.sh <tree> <shimdir> <outdir> [piglit args, e.g. -t 'spec@arb_buffer_storage']: Piglit through the native shim
# of <tree> (pool 2, -j 2, builds.slice). Foreground; launch with setsid nohup. Summary: <outdir>.tsv, <outdir>/summary.txt
T=$1; S=$2; N=$3; shift 3
export PATH=$HOME/wgpu2ogl-cts/bin:$PATH
rm -rf $N $N.stats
cd $T || exit 1
SHIM_LIB=$S POOL_DIR=$HOME/rerun-r9/tmp/pool-$(basename $N)-$$ POOL_SIZE=2 JOBS=2 POOL_ARGS="--recycle-rss-mb 1024" \
  systemd-run --user --slice=builds.slice --scope -q sh tools/native/piglit-run.sh $N "$@" > $N.log 2>&1
node tools/native/summarize.mjs --results $N --stats $N.stats --tsv $N.tsv > /dev/null 2>&1
echo PIGLIT-DONE >> $N.log
