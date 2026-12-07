#version 450
layout(vertices = 4) out;
layout(location = 0) in vec2 v_uv[];
layout(location = 0) out vec2 c_uv[];
layout(set = 0, binding = 0) uniform Levels { vec4 outer; vec2 inner; } lv;
void main() {
    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
    c_uv[gl_InvocationID] = v_uv[gl_InvocationID];
    gl_TessLevelOuter[0] = lv.outer.x; gl_TessLevelOuter[1] = lv.outer.y;
    gl_TessLevelOuter[2] = lv.outer.z; gl_TessLevelOuter[3] = lv.outer.w;
    gl_TessLevelInner[0] = lv.inner.x; gl_TessLevelInner[1] = lv.inner.y;
}
