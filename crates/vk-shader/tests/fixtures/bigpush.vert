#version 450
layout(push_constant) uniform PC { vec4 a[17]; } pc;
void main() { gl_Position = pc.a[16]; }
