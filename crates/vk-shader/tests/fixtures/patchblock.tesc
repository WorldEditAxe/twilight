#version 450
layout(vertices = 3) out;
layout(location = 0) patch out TheBlock { float blockFa[3]; float blockF; } tcBlock[2];
void main() {
    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
    if (gl_InvocationID == 0) {
        for (int b = 0; b < 2; b++) {
            tcBlock[b].blockFa[0] = 1.0 + float(b);
            tcBlock[b].blockFa[1] = 2.0;
            tcBlock[b].blockFa[2] = 3.0;
            tcBlock[b].blockF = 4.0;
        }
        gl_TessLevelOuter[0] = 2.0; gl_TessLevelOuter[1] = 2.0; gl_TessLevelOuter[2] = 2.0;
        gl_TessLevelInner[0] = 2.0;
    }
}
