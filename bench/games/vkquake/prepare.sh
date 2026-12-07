#!/bin/bash
# prepare.sh DEST USER API: the timedemo, no vsync, no menu demos (the data directory is shared: runs are serialized by twb)
printf 'vid_vsync 0\ncl_startdemos 0\nvid_fsaa 0\ntimedemo demo1\n' > "$1/data/id1/autoexec.cfg"
