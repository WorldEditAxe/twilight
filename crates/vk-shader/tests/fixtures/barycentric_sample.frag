#version 450
#extension GL_EXT_fragment_shader_barycentric : require
layout(location = 0) pervertexEXT in vec3 in_color[];
layout(location = 0) out vec4 out_color;
void main()
{
    // The weights at the sample being shaded, at the centroid of the covered samples, and at an offset from the pixel's
    // center that depends on where the sample is.
    vec3 at_sample = interpolateAtSample(gl_BaryCoordEXT, gl_SampleID);
    vec3 at_centroid = interpolateAtCentroid(gl_BaryCoordNoPerspEXT);
    vec3 at_offset = interpolateAtOffset(gl_BaryCoordEXT, gl_SamplePosition - vec2(0.5));
    vec3 bc = at_sample + at_centroid + at_offset;
    out_color = vec4(in_color[0] * bc.x + in_color[1] * bc.y + in_color[2] * bc.z, 1.0f);
}
