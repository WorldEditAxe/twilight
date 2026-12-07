#version 450
layout(location = 0) flat in uint vcolor;
layout(location = 1) flat in uint vaux;
layout(location = 0) out vec4 o_albedo;
layout(location = 1) out vec4 o_material;
vec4 unpack(uint v) { return vec4(float(v & 255u), float((v >> 8) & 255u), float((v >> 16) & 255u), float(v >> 24)) / 255.0; }
void main() {
  o_albedo = unpack(vcolor);
  o_material = unpack(vaux);
}
