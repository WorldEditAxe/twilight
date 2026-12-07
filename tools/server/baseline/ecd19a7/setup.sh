#!/bin/bash
# ~/baseline/ecd19a7/setup.sh: unpack repo.tar (git archive of master ecd19a7) into repo/, node_modules (reflink copy of
# ~/baseline/cb84dcf/repo/node_modules; package-lock unchanged since cb84dcf), tsc dist/, native shim (shim/: libGL/EGL/GLX,
# libwgpu2ogl-inproc.so, glvnd/; gen regenerated from rerun-r2's gl.xml), displayed-window piglit util (shim/piglit-util),
# gles1/ (libGLESv1_CM.so.1 for deqp-egl), and glcts (glcts/glcts) with this tree's tools/glcts/platform
# (wgpuBridge.cpp + tcuWgpuPlatform.cpp) linked against ~/rerun-r2/build objects, with CTS data symlinks.
set -e
R=$HOME/baseline/ecd19a7; D=$R/repo
export PATH=$HOME/wgpu2ogl-cts/node-v22.22.0-linux-x64/bin:$PATH TMPDIR=$HOME/rerun-r9/tmp
mkdir -p $D $TMPDIR
rm -rf $D/src $D/tools $D/dist
tar -xf $R/repo.tar -C $D
cd $D
cmp $D/package-lock.json $HOME/baseline/cb84dcf/repo/package-lock.json
if [ ! -d node_modules ]; then cp -a --reflink=auto $HOME/baseline/cb84dcf/repo/node_modules $D/node_modules; fi
mkdir -p $D/tools/native/gen
cp $HOME/rerun-r2/repo/tools/native/gen/gl.xml $D/tools/native/gen/gl.xml
rm -f $D/tools/native/gen/glstubs.inc $D/tools/native/gen/commands.json
taskset -c 0,1,12-23 node node_modules/typescript/bin/tsc -p tsconfig.json 2>&1 | tail -3
rm -rf $R/shim
GL_XML=$D/tools/native/gen/gl.xml taskset -c 0,1,12-23 ~/hosttools/enter sh tools/native/build.sh $R/shim 2>&1 | tail -5
taskset -c 0,1,12-23 sh tools/native/piglit-sl-display.sh $R/shim/piglit-util 2>&1 | tail -4
ls -la $R/shim/piglit-util/texelFetch
mkdir -p $R/gles1
ln -sfn $R/shim/libwgpu2ogl-native.so $R/gles1/libGLESv1_CM.so.1
ln -sfn $R/shim/libwgpu2ogl-inproc.so $R/gles1/libwgpu2ogl-inproc.so
ls dist/gl/context.js tools/native/gen $R/shim $R/shim/piglit-util
# glcts
B=~/rerun-r2/build
O=$R/glcts
mkdir -p $O
P=$D/tools/glcts/platform
F=$B/framework/platform/CMakeFiles/tcutil-platform.dir/flags.make
DEFS=$(sed -n 's/^CXX_DEFINES = //p' $F)
INCS=$(sed -n 's/^CXX_INCLUDES = //p' $F)
FLAGS=$(sed -n 's/^CXX_FLAGS = //p' $F)
cd $O
for f in wgpuBridge tcuWgpuPlatform; do
  eval ~/hosttools/enter taskset -c 0,1,12-23 /usr/bin/c++ $DEFS $INCS $FLAGS -c $P/$f.cpp -o $O/$f.cpp.o
done
cp $B/framework/platform/libtcutil-platform.a $O/libtcutil-platform.a
ar r $O/libtcutil-platform.a $O/wgpuBridge.cpp.o $O/tcuWgpuPlatform.cpp.o
L=$(cat $B/external/openglcts/modules/CMakeFiles/glcts.dir/link.txt)
L=${L//..\/..\/..\/framework\/platform\/libtcutil-platform.a/$O\/libtcutil-platform.a}
L=${L// -o glcts / -o $O\/glcts }
cd $B/external/openglcts/modules
eval ~/hosttools/enter taskset -c 0,1,12-23 $L
# glcts opens ./gl_cts/data/... relative to its own directory (run.mjs cwd): link the CTS data dirs
M=$B/external/openglcts/modules
for d in common gl gl_cts gles2 gles3 gles31 gles32 glesext; do [ -e $M/$d ] && ln -sfn $M/$d $O/$d; done
ls -la $O/glcts $O
echo SETUP-DONE
