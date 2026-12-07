#version 450
layout(isolines, equal_spacing) in;
layout(location = 0) in vec2 c_uv[];
layout(location = 0) out vec2 e_uv;
void main() {
    float t = gl_TessCoord.x;
    gl_Position = mix(gl_in[0].gl_Position, gl_in[1].gl_Position, t) + vec4(0.0, gl_TessCoord.y * 0.1, 0.0, 0.0);
    e_uv = c_uv[0];
}
