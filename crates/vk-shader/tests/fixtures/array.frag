#version 450
layout(set=0, binding=0) uniform sampler2D texs[3];
layout(set=0, binding=1) uniform texture2D imgs[2];
layout(set=0, binding=2) uniform sampler smp;
layout(push_constant) uniform PC { int which; } pc;
layout(location=0) in vec2 uv;
layout(location=0) out vec4 color;
void main() { color = texture(texs[pc.which], uv) + texture(sampler2D(imgs[1], smp), uv) + texture(texs[2], uv); }
