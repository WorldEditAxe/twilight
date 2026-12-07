#version 460 core
// The occlusion's blur, one axis per pass: a Gaussian that stops at depth edges (a neighbour counts by how close its
// depth is to the centre's), so that the tree's occlusion stays on the tree and the sky behind it stays clean.
layout(binding = 4) uniform sampler2D uSource;   // r: occlusion, g: view depth
uniform vec2 uStep;                              // one texel along the axis being blurred

in vec2 vUv;
out vec4 fragColor;

void main() {
  vec2 centre = textureLod(uSource, vUv, 0.0).rg;
  const float WEIGHTS[5] = float[5](0.20, 0.17, 0.12, 0.07, 0.035);
  float sum = centre.r * WEIGHTS[0], total = WEIGHTS[0];
  float tolerance = 0.03 * centre.g + 0.02;
  for (int i = 1; i < 5; i++) {
    for (int side = -1; side <= 1; side += 2) {
      vec2 tap = textureLod(uSource, vUv + uStep * float(i * side), 0.0).rg;
      float w = WEIGHTS[i] * max(0.0, 1.0 - abs(tap.g - centre.g) / (tolerance * float(i)));
      sum += tap.r * w;
      total += w;
    }
  }
  fragColor = vec4(sum / total, centre.g, 0.0, 1.0);
}
