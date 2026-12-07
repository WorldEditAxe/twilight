#version 450
#extension GL_EXT_nonuniform_qualifier : require
layout(set = 0, binding = 0) uniform sampler samp;
layout(set = 0, binding = 1) uniform texture2D tex[];
layout(set = 0, binding = 2) buffer Data { uint value[]; } data[];
layout(location = 0) flat in uint index;
layout(location = 0) out vec4 color;
void main() {
    color = texture(sampler2D(tex[nonuniformEXT(index)], samp), vec2(0.5)) + vec4(data[nonuniformEXT(index)].value[0]);
}
