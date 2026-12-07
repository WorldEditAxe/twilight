#version 450
layout(vertices = 3) out;
layout(location = 0) in vec4 v_color[];
layout(location = 0) out vec4 c_color[];
layout(location = 1) patch out vec4 p_tint;
layout(push_constant) uniform PC { float inner; float outer; } pc;
void main() {
    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
    c_color[gl_InvocationID] = v_color[gl_InvocationID];
    if (gl_InvocationID == 0) {
        gl_TessLevelInner[0] = pc.inner;
        gl_TessLevelOuter[0] = pc.outer;
        gl_TessLevelOuter[1] = pc.outer;
        gl_TessLevelOuter[2] = pc.outer;
        p_tint = vec4(0.25, 0.5, 0.75, 1.0);
    }
}
