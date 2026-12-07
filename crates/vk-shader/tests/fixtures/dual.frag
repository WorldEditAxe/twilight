#version 450
layout(location=0) in vec2 uv;
layout(location=0, index=0) out vec4 src0;
layout(location=0, index=1) out vec4 src1;
void main() { src0 = vec4(uv, 0.0, 1.0); src1 = vec4(1.0 - uv, 0.0, 1.0); }
