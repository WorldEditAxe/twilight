#version 450
layout(location = 0) in vec4 pos;
layout(location = 1) in float size;
void main() {
    gl_Position = pos;
    gl_PointSize = size + 1.0;
}
