#version 450
#extension GL_QCOM_image_processing : require
layout(set = 0, binding = 0) uniform highp texture2D sampledTexture;
layout(set = 0, binding = 1) uniform highp texture1DArray kernelTexture;
layout(set = 0, binding = 2) uniform highp sampler textureSampler;
layout(set = 0, binding = 3) uniform highp sampler kernelSampler;
layout(push_constant, std430) uniform PushConstants { vec2 textureCoord; } pc;
layout(location = 0) out vec4 color;
void main() {
    color = textureWeightedQCOM(sampler2D(sampledTexture, textureSampler), pc.textureCoord, sampler1DArray(kernelTexture, kernelSampler));
}
