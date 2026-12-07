#version 450
layout(quads, fractional_odd_spacing, cw) in;
layout(location = 0) in vec2 c_uv[];
layout(location = 0) out vec2 e_uv;
layout(set = 0, binding = 1) uniform sampler2D height;
void main() {
    vec2 uv = gl_TessCoord.xy;
    vec4 a = mix(gl_in[0].gl_Position, gl_in[1].gl_Position, uv.x);
    vec4 b = mix(gl_in[3].gl_Position, gl_in[2].gl_Position, uv.x);
    gl_Position = mix(a, b, uv.y);
    e_uv = mix(mix(c_uv[0], c_uv[1], uv.x), mix(c_uv[3], c_uv[2], uv.x), uv.y);
    gl_Position.z += textureLod(height, e_uv, 0.0).r;
}
