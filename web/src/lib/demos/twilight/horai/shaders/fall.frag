#version 460 core
// Falling water: strands that stretch and tear apart on the way down, until only mist is left (particles.vert).
#include "common.glsl"

in vec3 vWorld;
in vec2 vUv;
out vec4 fragColor;

void main() {
  float t = uEye.w;
  float fallen = vUv.y;
  // Strands: noise stretched along the fall, running down faster and faster.
  float run = sqrt(fallen) * 9.0 - t * 1.25;
  float a = texture(uNoise, vec2(vUv.x * 0.22 + 0.1, run * 0.05)).r;
  float b = texture(uNoise, vec2(vUv.x * 0.61, run * 0.13 + 0.4)).g;
  float c = texture(uNoise, vec2(vUv.x * 1.7, run * 0.31)).b;
  float body = a * 0.55 + b * 0.35 + c * 0.25;
  float edge = 1.0 - pow(abs(vUv.x), 2.5);
  float tear = mix(0.18, 0.78, smoothstep(0.02, 0.75, fallen));
  float alpha = smoothstep(tear, tear + 0.22, body * edge + 0.12) * (1.0 - smoothstep(0.55, 1.0, fallen));
  alpha *= mix(0.8, 0.3, fallen);
  vec3 V = normalize(uEye.xyz - vWorld);
  float forward = pow(saturate(dot(-V, uSunDir.xyz)), 3.0);
  vec3 light = uSunColor.rgb * (0.5 + 0.9 * forward) + uAmbient.rgb * 2.2 + uPlanetColor.rgb * 1.2;
  vec3 color = mix(vec3(0.55, 0.72, 0.78), vec3(0.95), smoothstep(0.45, 0.9, body)) * light * 0.62;
  fragColor = vec4(color * alpha, alpha);
}
