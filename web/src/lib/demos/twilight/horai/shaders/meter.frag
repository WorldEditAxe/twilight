#version 460 core
// The light meter for auto-exposure: the scene's average log-luminance, centre-weighted, drawn into a single texel.
// Blending (GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA) with alpha = uRate makes that texel follow the scene over a second
// or so, as an eye adapts; composite.frag reads it. Nothing is read back to the CPU.
layout(binding = 0) uniform sampler2D uScene;
uniform float uRate;
out vec4 fragColor;

void main() {
  float sum = 0.0, weight = 0.0;
  for (int j = 0; j < 8; j++)
    for (int i = 0; i < 8; i++) {
      vec2 uv = (vec2(float(i), float(j)) + 0.5) / 8.0;
      vec3 c = textureLod(uScene, uv, 0.0).rgb;
      // (Lamps and the star's disc are small and very bright: they must not close the iris by themselves.)
      float lum = clamp(dot(c, vec3(0.2126, 0.7152, 0.0722)), 0.003, 4.0);
      vec2 d = uv - 0.5;
      float w = 1.0 - 1.6 * dot(d, d);
      sum += log(lum) * w;
      weight += w;
    }
  fragColor = vec4(vec3(sum / weight), uRate);
}
