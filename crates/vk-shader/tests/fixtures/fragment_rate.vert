#version 450
#extension GL_EXT_fragment_shading_rate : require
layout(location = 0) in vec4 pos;
layout(location = 1) in vec2 uv;
layout(location = 0) out vec2 vuv;
void main()
{
    gl_Position = pos;
    vuv = uv;
    // The rate of the primitive: two pixels wide.
    gl_PrimitiveShadingRateEXT = gl_ShadingRateFlag2HorizontalPixelsEXT;
}
