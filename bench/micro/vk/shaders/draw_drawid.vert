#version 460
#extension GL_GOOGLE_include_directive : require
#include "cell_common.glsl"
layout(location = 0) flat out uint vcolor;
void main() {
  uint cell = uint(gl_DrawID);
  gl_Position = cell_position(cell, uint(gl_VertexIndex));
  vcolor = cell_hash(cell);
}
