#version 450
#extension GL_EXT_nonuniform_qualifier : require
layout(set = 0, binding = 0) uniform texture2D tex[64];
layout(set = 0, binding = 1) uniform sampler samp;
layout(location = 0) flat in uint vcolor;
layout(location = 1) flat in uint vaux;
layout(location = 0) out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy) & 31;
  o = textureLod(sampler2D(tex[nonuniformEXT(vaux)], samp), (vec2(p) + 0.5) / 32.0, 0.0);
}
