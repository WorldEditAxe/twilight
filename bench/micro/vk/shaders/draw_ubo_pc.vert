#version 450
#extension GL_GOOGLE_include_directive : require
#include "cell_common.glsl"
// cell from a push constant, colour from the bound uniform buffer
layout(set = 0, binding = 0) uniform Palette { uvec4 entry; } pal;
layout(push_constant) uniform P { uint cell; } p;
layout(location = 0) flat out uint vcolor;
void main() {
  gl_Position = cell_position(p.cell, uint(gl_VertexIndex));
  vcolor = pal.entry.x;
}
