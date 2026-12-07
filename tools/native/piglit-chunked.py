#!/usr/bin/env python3
# `piglit run` with the big shader_runner groups of a shared-process run (--process-isolation false) split into chunks.
#
# Usage (from the Piglit source tree, like `python3 piglit run ...`):
#   PIGLIT_CHUNK=250 python3 piglit-chunked.py run <the arguments of piglit run>
#
# Why: in a shared-process run Piglit makes one test of all the .shader_test files of a directory, and a test is one process, run by
# one of the -j jobs. Most groups are cheap (a few ms a file) and share the process to save the GPU process's start-up, which
# is the cost that matters. A few directories hold thousands of tests that each build real pipelines (spec/arb_vertex_attrib_64bit
# vs_in: 9,313 files at ~0.13 s each, spec/glsl-4.20 vs_in: 8,705): one process runs them one after the other, for 20 minutes,
# past the per-test timeout, and the other jobs idle. A group of more than PIGLIT_CHUNK files is therefore split into
# chunks of about equal size (at most PIGLIT_CHUNK), each its own test, named <group>#chunk<NNN>, that the jobs run in
# parallel; a chunk is a process, so it still costs one start-up, not one per file. The chunks are spread over the run so
# that the jobs that run them overlap with the start-up bound tests. piglit-reduced.mjs strips the #chunk suffix.
#
# PIGLIT_CHUNK=0 does not split anything. A test-name filter that ends in the group's name ($) does not match the chunks.
import math
import os
import sys

CHUNK = int(os.environ.get('PIGLIT_CHUNK', '250'))
sys.path.insert(0, os.getcwd())

from framework import profile as piglit_profile  # noqa: E402
from framework.test.shader_test import MultiShaderTest  # noqa: E402


def chunks_of(name, test):
    """The chunks of a MultiShaderTest of more than CHUNK files, as (name, test) pairs."""
    n = len(test.files)
    count = math.ceil(n / CHUNK)
    size = math.ceil(n / count)
    for i in range(count):
        lo, hi = i * size, min(n, (i + 1) * size)
        chunk = MultiShaderTest(test.prog, test.files[lo:hi], test.subtests[lo:hi], [])
        chunk.skips = test.skips[lo:hi]
        yield '{}#chunk{:03d}'.format(name, i), chunk


# The profiles of an `all` run are lazy (an XMLProfile makes its tests as it is iterated, a MetaProfile joins the profiles
# of its list), so the chunks are made as the tests are iterated: an XMLProfile replaces a big group by its chunks, and a
# MetaProfile spreads the chunks evenly over the other tests, so that the jobs running them overlap with the start-up bound tests.
_xml_itertests = piglit_profile.XMLProfile._itertests
_meta_itertests = piglit_profile.MetaProfile._itertests


def xml_itertests(self):
    for name, test in _xml_itertests(self):
        if isinstance(test, MultiShaderTest) and len(test.files) > CHUNK:
            yield from chunks_of(name, test)
        else:
            yield name, test


def meta_itertests(self):
    others = []
    chunks = []
    for name, test in _meta_itertests(self):
        (chunks if '#chunk' in name else others).append((name, test))
    if chunks:
        print('piglit-chunked: {} groups of more than {} tests split into {} chunks'.format(len({n.split('#chunk')[0] for n, _ in chunks}), CHUNK, len(chunks)),
              file=sys.stderr)
    at = [round((i + 0.5) * len(others) / len(chunks)) for i in range(len(chunks))]
    j = 0
    for i, item in enumerate(others):
        while j < len(chunks) and at[j] <= i:
            yield chunks[j]
            j += 1
        yield item
    yield from chunks[j:]


if CHUNK > 0:
    piglit_profile.XMLProfile._itertests = xml_itertests
    piglit_profile.MetaProfile._itertests = meta_itertests

import framework.programs.run as run  # noqa: E402

if len(sys.argv) < 2 or sys.argv[1] != 'run':
    print('usage: piglit-chunked.py run <piglit run arguments>', file=sys.stderr)
    sys.exit(2)
sys.exit(run.run(sys.argv[2:]))
