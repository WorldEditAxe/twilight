#version 450
layout(location = 0) out vec4 color;
void main() {
    gl_SampleMask[0] = 0xF;
    color = vec4(1.0, 0.5, 0.25, 0.5);
}
