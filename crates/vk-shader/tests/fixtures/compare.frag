#version 450
layout(set=0, binding=0) uniform texture2D depth;
layout(set=0, binding=1) uniform samplerShadow cmp;
layout(location=0) in vec2 uv;
layout(location=0) out float lit;
void main() { lit = texture(sampler2DShadow(depth, cmp), vec3(uv, 0.5)); }
