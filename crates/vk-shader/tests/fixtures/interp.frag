#version 450
layout(location=0) in flat ivec2 vcell;
layout(location=1) in vec3 vcol;
layout(location=2) in noperspective vec2 vlin;
layout(location=3) in centroid vec2 vcen;
layout(location=0) out vec4 color;
layout(location=1) out ivec4 icolor;
layout(set=0, binding=0) uniform sampler2DShadow shadow;
layout(set=0, binding=1) uniform sampler2DArray layers;
void main() {
  float s = texture(shadow, vec3(vlin, vcol.x));
  color = vec4(vcol * s, 1.0) + vec4(vlin, vcen) + texture(layers, vec3(vcen, float(vcell.x)));
  icolor = ivec4(vcell, gl_FragCoord.xy);
  if (!gl_FrontFacing) discard;
}
