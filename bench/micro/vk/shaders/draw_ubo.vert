#version 450
#extension GL_GOOGLE_include_directive : require
#include "cell_common.glsl"
// cell from the instance index, colour from the bound uniform buffer (static or dynamic offset)
layout(set = 0, binding = 0) uniform Palette { uvec4 entry; } pal;
layout(location = 0) flat out uint vcolor;
void main() {
  gl_Position = cell_position(uint(gl_InstanceIndex), uint(gl_VertexIndex));
  vcolor = pal.entry.x;
}
