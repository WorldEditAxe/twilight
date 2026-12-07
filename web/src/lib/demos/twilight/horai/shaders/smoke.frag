#version 460 core
// A puff of smoke: a soft disc with a ragged edge, lit by the sky and the sun, premultiplied.
#include "common.glsl"

in vec2 vCorner;
in float vFade;
in vec3 vWorld;
out vec4 fragColor;

void main() {
  float r = length(vCorner);
  float ragged = texture(uNoise, vWorld.xy * 0.31 + vWorld.z * 0.17 + uEye.w * 0.01).r;
  float a = smoothstep(1.0, 0.25, r + (ragged - 0.5) * 0.5) * vFade * 0.2;
  vec3 light = uAmbient.rgb * 1.3 + uSunColor.rgb * 0.16 + uPlanetColor.rgb * 0.1 + vec3(0.003);
  fragColor = vec4(vec3(0.62, 0.61, 0.60) * light * a, a);
}
