#version 450
#extension GL_EXT_multiview : require
// as inst.vert for 4 views: view v moves the rectangle 5v pixels right and adds 64v to the red channel
layout(location = 0) in vec4 rect;
layout(location = 1) in float z;
layout(location = 2) in uint color;
layout(push_constant) uniform P { float w; float h; } p;
layout(location = 0) flat out uint vcolor;
void main() {
  vec2 c = vec2(float(gl_VertexIndex & 1), float((gl_VertexIndex >> 1) & 1));
  vec2 px = rect.xy + c * rect.zw + vec2(5.0 * float(gl_ViewIndex), 0.0);
  gl_Position = vec4(px.x * 2.0 / p.w - 1.0, px.y * 2.0 / p.h - 1.0, z, 1.0);
  vcolor = (color & 0xFFFFFF00u) | ((color + 64u * uint(gl_ViewIndex)) & 255u);
}
