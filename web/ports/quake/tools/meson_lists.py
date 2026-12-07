#!/usr/bin/env python3
"""Reads vkQuake's meson.build and prints what build.sh needs, one item per line:

    meson_lists.py meson.build shaders   -> "<source>\t<output name>\t<extra glslang args>" for every SPIR-V module
    meson_lists.py meson.build sources   -> the engine's C files common to every platform (the `srcs` list)

So the web build compiles the same shaders and engine files as upstream's, without Meson.
"""
import re
import sys


def array(text, name):
    m = re.search(r'^' + re.escape(name) + r'\s*=\s*\[', text, re.M)
    if not m:
        sys.exit(f'meson_lists: no `{name} = [` in meson.build')
    depth, i = 1, m.end()
    while depth:
        c = text[i]
        depth += c == '['
        depth -= c == ']'
        i += 1
    return text[m.end():i - 1]


def main():
    text = open(sys.argv[1]).read()
    what = sys.argv[2]
    if what == 'shaders':
        for src in re.findall(r"'([^']+)'", array(text, 'shaders')):
            name = src.split('/')[-1]
            env = '--target-env vulkan1.1' if ('sops' in name or 'ssao_mip' in name or '_fp16' in name) else ''
            print(f'{src}\t{name}\t{env}')
        for src, name, defs in re.findall(r"\[\s*'([^']+)'\s*,\s*'([^']+)'\s*,\s*\[([^\]]*)\]\s*\]", array(text, 'shader_variants')):
            args = ' '.join(re.findall(r"'([^']+)'", defs))
            print(f'{src}\t{name}\t{args}')
    elif what == 'sources':
        for src in re.findall(r"'([^']+\.c)'", array(text, 'srcs')):
            print(src)
    else:
        sys.exit('meson_lists: shaders or sources')


main()
