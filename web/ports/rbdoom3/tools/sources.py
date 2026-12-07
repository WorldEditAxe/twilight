#!/usr/bin/env python3
"""Lists the RBDOOM-3-BFG source files of the browser build, as neo/CMakeLists.txt and neo/idlib/CMakeLists.txt
collect them for a Unix build with Vulkan (NVRHI) and OpenAL, minus the platform files the web layer (../web) replaces:
sys/sdl, sys/posix, idlib/sys/posix (threads) and sys/common/socket_net.cpp; and minus the optional parts the build
leaves out (Optick, Doom Classic, FFmpeg).

    sources.py <neo directory>      prints "<group>\t<path relative to neo>" per file
groups: idlib (compiled with -D__IDLIB__ -D__DOOM_DLL__), engine (-D__DOOM__), nvrhi, c (third-party C sources)
"""
import glob, os, sys

neo = sys.argv[1]
os.chdir(neo)
g = lambda *pats: sorted(f for p in pats for f in glob.glob(p))
out = []
def add(group, files):
    for f in files:
        out.append((group, f))

# idlib/CMakeLists.txt (posix variant of idlib/sys)
add('idlib', g('idlib/*.cpp', 'idlib/bv/*.cpp', 'idlib/containers/*.cpp', 'idlib/geometry/*.cpp', 'idlib/hashing/*.cpp',
               'idlib/math/*.cpp', 'idlib/sys/*.cpp'))

# neo/CMakeLists.txt, RBDOOM3_SOURCES
engine = g('aas/*.cpp', 'cm/*.cpp', 'framework/*.cpp', 'renderer/*.cpp', 'renderer/Color/*.cpp', 'renderer/DXT/*.cpp',
           'renderer/Passes/*.cpp', 'libs/irrxml/src/*.cpp', 'imgui/*.cpp', 'libs/imgui/*.cpp',
           'libs/zlib/minizip/*.cpp', 'libs/libbinkdec/src/*.cpp', 'ui/*.cpp', 'swf/*.cpp', 'sys/common/*.cpp',
           'tools/compilers/aas/*.cpp', 'tools/compilers/dmap/*.cpp', 'tools/imgui/*.cpp', 'tools/imgui/lighteditor/*.cpp',
           'tools/imgui/util/*.cpp', 'tools/imgui/afeditor/*.cpp',
           'd3xp/ai/*.cpp', 'd3xp/anim/*.cpp', 'd3xp/menus/*.cpp', 'd3xp/physics/*.cpp', 'd3xp/script/*.cpp',
           'sys/*.cpp', 'renderer/NVRHI/*.cpp')
engine += [f for f in g('d3xp/*.cpp') if os.path.basename(f) not in ('Game.cpp',)]
engine += ['d3xp/gamesys/' + f for f in ('Class.cpp', 'Event.cpp', 'SaveGame.cpp', 'SysCmds.cpp', 'SysCvar.cpp')]
engine += ['sound/' + f for f in ('OpenAL/AL_SoundHardware.cpp', 'OpenAL/AL_SoundSample.cpp', 'OpenAL/AL_SoundVoice.cpp',
                                  'OpenAL/AL_CinematicAudio.cpp', 'snd_decoder.cpp', 'snd_emitter.cpp', 'snd_shader.cpp', 'snd_system.cpp', 'snd_world.cpp',
                                  'SoundVoice.cpp', 'WaveFile.cpp')]
# The DX12 device manager is Windows only; the networking is web/net_web.cpp.
drop = {'sys/DeviceManager_DX12.cpp', 'framework/precompiled.cpp', 'sys/common/socket_net.cpp'}
add('engine', [f for f in dict.fromkeys(engine) if f not in drop])

c = g('libs/mikktspace/*.c', 'libs/zlib/*.c', 'libs/zlib/minizip/*.c', 'libs/libbinkdec/src/*.c')
c += ['libs/oggvorbis/oggsrc/bitwise.c', 'libs/oggvorbis/oggsrc/framing.c'] + ['libs/oggvorbis/vorbissrc/' + f + '.c' for f in (
    'mdct smallft block envelope windowvb lsp lpc analysis synthesis psy info floor1 floor0 res0 mapping0 registry '
    'codebook sharedbook lookup bitrate vorbisfile').split()]
add('c', c)

# NVRHI (extern/nvrhi/CMakeLists.txt): the common sources, the validation layer and the Vulkan backend
add('nvrhi', [f for f in g('extern/nvrhi/src/common/*.cpp', 'extern/nvrhi/src/validation/*.cpp', 'extern/nvrhi/src/vulkan/*.cpp') if not f.endswith('dxgi-format.cpp')])
# ShaderMake's blob reader (ShaderMakeBlob)
add('engine', g('extern/ShaderMake/src/ShaderBlob.cpp'))

for grp, f in out:
    print(f'{grp}\t{f}')
