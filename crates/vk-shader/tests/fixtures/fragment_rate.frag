#version 450
#extension GL_EXT_fragment_shading_rate : require
layout(location = 0) in vec2 vuv;
layout(location = 0) out vec4 col;
layout(set = 0, binding = 0) buffer Counter { uint n; } counter;
layout(set = 0, binding = 1) uniform sampler2D tex;
void main()
{
    // A fragment of several pixels runs once: the counter counts fragments, not pixels.
    atomicAdd(counter.n, 1u);
    if (vuv.x < 0.0) discard;
    vec2 d = dFdx(gl_FragCoord.xy);
    col = texture(tex, vuv) + vec4(d, float(gl_ShadingRateEXT), 0.0);
}
