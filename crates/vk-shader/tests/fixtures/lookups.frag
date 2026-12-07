#version 450
layout(location=0) in vec2 uv;
layout(location=1) flat in int idx;
layout(location=0) out vec4 c0;
layout(location=1) out uvec2 c1;
layout(set=0,binding=0) uniform sampler2DShadow sh;
layout(set=0,binding=1) uniform samplerCube cube;
layout(set=0,binding=2) uniform sampler2DArray arr;
layout(set=0,binding=4) uniform sampler3D vol;
void main() {
  float s = texture(sh, vec3(uv, 0.5));
  vec4 g = textureGather(arr, vec3(uv, 1.0), 1);
  vec2 sz = vec2(textureSize(arr, 0).xy);
  vec4 t = texture(cube, vec3(uv, 1.0)) + textureGrad(vol, vec3(uv,0.0), vec3(dFdx(uv),0.0), vec3(dFdy(uv),0.0)) + textureOffset(arr, vec3(uv,0.0), ivec2(1,1));
  for (int i = 0; i < idx; i++) { t += vec4(float(i)); if (t.x > 100.0) break; }
  switch (idx) { case 0: t.x = 1.0; break; case 1: t.y = 2.0; break; default: t.z = 3.0; }
  c0 = t * s + g + vec4(sz, 0, 0); c1 = uvec2(idx);
  gl_FragDepth = gl_FragCoord.z * 0.5;
}
