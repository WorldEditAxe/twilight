#version 450
layout(location = 0) flat in uint vcolor;
layout(location = 0) out vec4 o;
void main() {
  o = vec4(float(vcolor & 255u), float((vcolor >> 8) & 255u), float((vcolor >> 16) & 255u), float(vcolor >> 24)) / 255.0;
}
