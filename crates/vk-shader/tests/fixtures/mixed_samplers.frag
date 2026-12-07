#version 450
layout(location=0) in vec2 vuv;
layout(location=0) out vec4 color;
layout(set=1, binding=2) uniform sampler2D tex;
layout(set=0, binding=1) uniform texture2D t2;
layout(set=0, binding=3) uniform sampler smp;
void main() { color = texture(tex, vuv) + texture(sampler2D(t2, smp), vuv); }
