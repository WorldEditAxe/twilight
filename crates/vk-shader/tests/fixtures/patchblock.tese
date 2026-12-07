#version 450
layout(triangles, equal_spacing) in;
layout(location = 0) patch in TheBlock { float blockFa[3]; float blockF; } teBlock[2];
layout(location = 0) out vec4 v_color;
void main() {
    gl_Position = gl_in[0].gl_Position * gl_TessCoord.x + gl_in[1].gl_Position * gl_TessCoord.y + gl_in[2].gl_Position * gl_TessCoord.z;
    v_color = vec4(teBlock[0].blockFa[0], teBlock[1].blockFa[0], teBlock[1].blockF, teBlock[0].blockFa[2]);
}
