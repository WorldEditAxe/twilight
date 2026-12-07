#version 450
#extension GL_QCOM_image_processing : require
layout(set = 0, binding = 0) uniform texture2D tex;
layout(set = 0, binding = 1) uniform sampler smp;
layout(push_constant, std430) uniform PushConstants { vec2 coord; vec2 box; } pc;
layout(location = 0) out vec4 color;
void main() {
    color = textureBoxFilterQCOM(sampler2D(tex, smp), pc.coord, pc.box);
}
