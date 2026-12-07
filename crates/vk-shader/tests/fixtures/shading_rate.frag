#version 450
#extension GL_EXT_fragment_shading_rate : require
layout(location = 0) out uvec4 col;
void main()
{
    // The rate the fragment is shaded at: one pixel, so the width and height flags are not set.
    col = uvec4(gl_ShadingRateEXT, gl_ShadingRateEXT & gl_ShadingRateFlag2HorizontalPixelsEXT, 0, 1);
}
