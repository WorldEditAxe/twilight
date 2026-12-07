#version 450
layout(location = 0) flat in uint vcolor;
layout(location = 0) out vec4 o;
const uint MARK = 0x5A5A5A5Au;   // patched in the SPIR-V to make every pipeline different
void main() {
  uint c = ((vcolor ^ MARK) & 0x00FFFFFFu) | 0xFF000000u;
  o = vec4(float(c & 255u), float((c >> 8) & 255u), float((c >> 16) & 255u), 255.0) / 255.0;
}
