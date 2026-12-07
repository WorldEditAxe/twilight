#version 450
// The two sources of a dual-source blend written a component at a time (both at location 0, told apart by the index).
layout(location=0) in vec4 a;
layout(location=1) in vec4 b;
layout(location=0, component=0, index=0) out float s0x;
layout(location=0, component=1, index=0) out float s0y;
layout(location=0, component=2, index=0) out vec2 s0zw;
layout(location=0, component=0, index=1) out float s1x;
layout(location=0, component=1, index=1) out vec3 s1yzw;
void main() { s0x = a.x; s0y = a.y; s0zw = a.zw; s1x = b.x; s1yzw = b.yzw; }
