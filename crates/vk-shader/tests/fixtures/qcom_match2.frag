#version 450
#extension GL_QCOM_image_processing2 : require
layout(set = 0, binding = 0) uniform texture2D target;
layout(set = 0, binding = 1) uniform texture2D reference;
layout(set = 0, binding = 2) uniform sampler smp;
layout(push_constant, std430) uniform PushConstants { uvec2 targetCoord; uvec2 referenceCoord; uvec2 blockSize; } pc;
layout(location = 0) out vec4 color;
void main() {
    vec4 window = textureBlockMatchWindowSADQCOM(sampler2D(target, smp), pc.targetCoord, sampler2D(reference, smp), pc.referenceCoord, pc.blockSize);
    vec4 gather = textureBlockMatchGatherSSDQCOM(sampler2D(target, smp), pc.targetCoord, sampler2D(reference, smp), pc.referenceCoord, pc.blockSize);
    color = window + gather;
}
