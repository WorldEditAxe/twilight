#version 450
// reads the shadow map (depth) with a 3x3 minimum filter and writes the depth in 1/4096 steps as colour
layout(binding = 0) uniform sampler2D shadow;
layout(location = 0) out vec4 o;
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  ivec2 hi = textureSize(shadow, 0) - 1;
  float m = 1.0;
  for (int dy = -1; dy <= 1; dy++)
    for (int dx = -1; dx <= 1; dx++) m = min(m, texelFetch(shadow, clamp(c + ivec2(dx, dy), ivec2(0), hi), 0).r);
  uint k = uint(m * 4096.0 + 0.5);
  o = vec4(float(k & 255u), float((k >> 8) & 255u), 0.0, 255.0) / 255.0;
}
