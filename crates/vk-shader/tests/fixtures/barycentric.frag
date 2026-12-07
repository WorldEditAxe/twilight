#version 450
#extension GL_EXT_fragment_shader_barycentric : require
layout(location = 0) pervertexEXT in vec2 data[];
layout(location = 1) in float smooth_value;
layout(location = 0) out vec4 color;
void main()
{
    // The value interpolated by hand from the three vertices, and the one the pipeline interpolated.
    vec2 mine = data[0] * gl_BaryCoordEXT.x + data[1] * gl_BaryCoordEXT.y + data[2] * gl_BaryCoordEXT.z;
    vec3 linear = gl_BaryCoordNoPerspEXT;
    color = vec4(mine, linear.x + smooth_value, linear.y);
}
