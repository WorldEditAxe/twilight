#version 320 es
// The last pass, at the canvas's size: sharpens what the temporal filter softened, adds the bloom, exposes, applies a
// filmic curve, a slight vignette and a breath of grain, and encodes for the display.
#include "frame.glsl"

layout(binding = 0) uniform sampler2D uScene;
layout(binding = 1) uniform sampler2D uBloom;
uniform vec4 uGrade;      // x: fade to black (0..1), y: bloom strength, z: sharpening

in vec2 vUv;
out vec4 outColor;

// The ACES filmic curve (Stephen Hill's fit): input and output transforms around a rational curve.
vec3 filmic(vec3 c) {
  const mat3 inMat = mat3(0.59719, 0.07600, 0.02840, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777);
  const mat3 outMat = mat3(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602);
  c = inMat * c;
  c = (c * (c + 0.0245786) - 0.000090537) / (c * (0.983729 * c + 0.4329510) + 0.238081);
  return clamp(outMat * c, 0.0, 1.0);
}

void main() {
  vec2 texel = 1.0 / vec2(textureSize(uScene, 0));
  vec3 c = texture(uScene, vUv).rgb;
  // Sharpen: push each pixel away from the average of its neighbours, less where contrast is already high.
  vec3 around = (texture(uScene, vUv + vec2(texel.x, 0.0)).rgb + texture(uScene, vUv - vec2(texel.x, 0.0)).rgb +
                 texture(uScene, vUv + vec2(0.0, texel.y)).rgb + texture(uScene, vUv - vec2(0.0, texel.y)).rgb) * 0.25;
  float contrast = luminance(abs(c - around)) / (luminance(c) + 0.05);
  c = max(c + (c - around) * uGrade.z * (1.0 - clamp(contrast * 1.5, 0.0, 1.0)), 0.0);
  c += texture(uBloom, vUv).rgb * uGrade.y;
  c *= uSunColor.w;
  // Vignette.
  vec2 q = vUv - 0.5;
  c *= 1.0 - 0.32 * smoothstep(0.25, 0.85, dot(q, q) * 2.0);
  c = filmic(c * 1.35);
  c = pow(c, vec3(1.0 / 2.2));
  // A slight lift of saturation, as slide film has.
  c = mix(vec3(luminance(c)), c, 1.08);
  c += (hash12(gl_FragCoord.xy + fract(uTime) * 91.7) - 0.5) / 160.0;
  outColor = vec4(c * (1.0 - uGrade.x), 1.0);
}
